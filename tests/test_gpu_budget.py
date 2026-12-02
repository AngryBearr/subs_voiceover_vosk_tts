"""Overlapping GPU jobs only when the card has room (gpu.parallel); Demucs falls back to the CPU. Fakes only."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from stt import gpu_budget
from stt import transcribe as tr
from stt.gpu_budget import query_vram

GB = 1024.0


# ---- querying without importing torch into the parent

@pytest.mark.parametrize("available, broken", [(True, False), (False, False), (True, True)])
def test_query_vram_uses_loaded_torch(monkeypatch: pytest.MonkeyPatch, available: bool, broken: bool) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", None)
    run = Mock(side_effect=FileNotFoundError)
    monkeypatch.setattr(gpu_budget.subprocess, "run", run)
    memory = Mock(return_value=(1234 * 2**20, 8192 * 2**20))
    if broken:
        memory.side_effect = RuntimeError("CUDA failed")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_initialized=lambda: True, is_available=lambda: available, mem_get_info=memory)))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert query_vram() == ((8192.0, 1234.0) if available and not broken else None)
    assert run.call_count == 1  # only nvidia-smi: no child when CUDA is already initialized
    if available:
        memory.assert_called_once_with(0)
    else:
        memory.assert_not_called()


def test_query_vram_uses_child_when_torch_imported_but_cuda_uninitialized(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", None)
    memory = Mock(return_value=(1234 * 2**20, 8192 * 2**20))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_initialized=lambda: False, is_available=lambda: True, mem_get_info=memory)))

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "nvidia-smi":
            raise FileNotFoundError
        return subprocess.CompletedProcess(cmd, 0, stdout="16384.0,12000.0\n")

    monkeypatch.setattr(gpu_budget.subprocess, "run", run)
    assert query_vram() == (16384.0, 12000.0)
    memory.assert_not_called()  # parent must not create a CUDA context just to probe VRAM


@pytest.mark.parametrize("reply", [
    "8192.5,1234.25\n", "warning line\n8192.5,1234.25\n", "", "bad output",
    FileNotFoundError(), subprocess.CalledProcessError(1, "torch"),
    subprocess.TimeoutExpired("torch", 15),
])
def test_query_vram_torch_child(monkeypatch: pytest.MonkeyPatch, reply: str | Exception) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", None)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert "torch" not in sys.modules
        if cmd[0] == "nvidia-smi":
            raise FileNotFoundError
        assert cmd[:2] == [sys.executable, "-c"]
        assert "import torch" in cmd[2] and "torch.cuda.is_available()" in cmd[2]
        assert "torch.cuda.mem_get_info(0)" in cmd[2]
        assert kwargs == {"capture_output": True, "text": True, "timeout": 15, "check": True}
        if isinstance(reply, Exception):
            raise reply
        return subprocess.CompletedProcess(cmd, 0, stdout=reply)

    monkeypatch.setattr(gpu_budget.subprocess, "run", run)
    expected = (8192.5, 1234.25) if isinstance(reply, str) and reply.endswith("8192.5,1234.25\n") else None
    assert query_vram() == expected
    assert "torch" not in sys.modules


def test_query_vram_keeps_driver_queries_first(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stdout="8192,1234\n"))
    monkeypatch.setattr(gpu_budget.subprocess, "run", run)
    assert query_vram() == (8192.0, 1234.0)
    run.side_effect = FileNotFoundError
    shutdown = Mock()
    monkeypatch.setitem(sys.modules, "pynvml", SimpleNamespace(
        nvmlInit=lambda: None, nvmlShutdown=shutdown, nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetMemoryInfo=lambda handle: SimpleNamespace(total=8192 * 2**20, free=1234 * 2**20)))
    assert query_vram() == (8192.0, 1234.0)
    shutdown.assert_called_once_with()


def card(monkeypatch: pytest.MonkeyPatch, total_gb: float | None, free_gb: float | None = None) -> None:
    """The card the policy sees: total and free GB, or no card at all."""
    found = None if total_gb is None else (total_gb * GB, (total_gb if free_gb is None else free_gb) * GB)
    monkeypatch.setattr(gpu_budget, "query_vram", lambda: found)
    gpu_budget.reset_cache()


# ---- the policy

@pytest.mark.parametrize("total_gb, expected", [
    (16, {"ocr": True, "mix": True, "compress": True}),
    (12, {"ocr": True, "mix": True, "compress": True}),
    (10, {"ocr": False, "mix": True, "compress": True}),
    (9, {"ocr": False, "mix": False, "compress": True}),
    (8, {"ocr": False, "mix": False, "compress": False}),
    (6, {"ocr": False, "mix": False, "compress": False}),
])
def test_auto_follows_the_size_of_the_card(monkeypatch: pytest.MonkeyPatch, total_gb: int,
                                           expected: dict[str, bool]) -> None:
    card(monkeypatch, total_gb)
    assert {name: gpu_budget.decide(name, "auto").allowed for name in gpu_budget.OVERLAPS} == expected


def test_unknown_card_runs_one_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    card(monkeypatch, None)
    for name in gpu_budget.OVERLAPS:
        decision = gpu_budget.decide(name, "auto")
        assert not decision.allowed and "unknown" in decision.reason


def test_off_never_and_on_always(monkeypatch: pytest.MonkeyPatch) -> None:
    card(monkeypatch, 16)
    assert not any(gpu_budget.decide(name, "off").allowed for name in gpu_budget.OVERLAPS)
    card(monkeypatch, None)
    assert all(gpu_budget.decide(name, "on").allowed for name in gpu_budget.OVERLAPS)
    assert gpu_budget.normalize_mode(None) == "auto" and gpu_budget.normalize_mode("ON") == "on"
    assert gpu_budget.normalize_mode(True) == "on" and gpu_budget.normalize_mode(False) == "off"
    assert gpu_budget.normalize_mode("sometimes") == "auto"


def test_little_free_memory_at_the_start_means_one_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    card(monkeypatch, 16, free_gb=1.0)  # another program holds the card
    for name in gpu_budget.OVERLAPS:
        decision = gpu_budget.decide(name, "auto")
        assert not decision.allowed and "free now" in decision.reason


def test_reason_names_the_card_and_what_happens_instead(monkeypatch: pytest.MonkeyPatch) -> None:
    card(monkeypatch, 8)
    decision = gpu_budget.decide("ocr", "auto")
    assert "8.0 GB GPU" in decision.reason and "OCR after ASR, one at a time" in decision.reason


def test_a_job_that_is_not_on_the_gpu_always_overlaps(monkeypatch: pytest.MonkeyPatch) -> None:
    card(monkeypatch, None)
    assert gpu_budget.decide("compress", "auto", uses_gpu=False).allowed  # a software encoder
    assert not gpu_budget.decide("compress", "off", uses_gpu=False).allowed


def test_total_is_asked_once_free_every_time(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = iter([(8192.0, 8000.0), (16384.0, 1000.0)])
    gpu_budget.reset_cache()
    monkeypatch.setattr(gpu_budget, "query_vram", lambda: next(answers))
    assert gpu_budget.gpu_memory() == (8192.0, 8000.0)
    assert gpu_budget.gpu_memory() == (8192.0, 1000.0)


def test_record_peak_keeps_the_largest(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "vram_peaks.json"
    gpu_budget.record_peak(path, "demucs", 2500.4)
    gpu_budget.record_peak(path, "demucs", 2000)
    gpu_budget.record_peak(path, "nvenc", 700)
    gpu_budget.record_peak(path, "none", None)
    gpu_budget.record_peak(None, "x", 5)
    assert json.loads(path.read_text()) == {"demucs": 2500, "nvenc": 700}


# ---- Demucs: out of memory

def test_oom_waits_retries_once_then_uses_the_cpu() -> None:
    devices: list[str] = []
    sleeps: list[float] = []

    def run(device: str) -> str:
        devices.append(device)
        if device == "cuda":
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return "done on cpu"

    assert gpu_budget.run_with_cpu_fallback(run, "separation", wait_s=7, sleep=sleeps.append) == "done on cpu"
    assert devices == ["cuda", "cuda", "cpu"] and sleeps == [7]


def test_oom_then_success_on_the_retry_stays_on_the_gpu() -> None:
    devices: list[str] = []

    def run(device: str) -> str:
        devices.append(device)
        if len(devices) == 1:
            raise RuntimeError("CUDA error: out of memory")
        return device

    assert gpu_budget.run_with_cpu_fallback(run, "separation", sleep=lambda s: None) == "cuda"
    assert devices == ["cuda", "cuda"]


def test_other_errors_are_not_swallowed() -> None:
    def run(device: str) -> str:
        raise ValueError("bad audio")

    with pytest.raises(ValueError, match="bad audio"):
        gpu_budget.run_with_cpu_fallback(run, "separation", sleep=lambda s: None)


def test_separated_voices_falls_back_to_the_cpu_with_the_same_result(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import stt.separate
    from stt import mix as stt_mix

    created: list[str] = []

    class Separator:
        rate = 44100

        def __init__(self, device: str = "cuda") -> None:
            self.device = device
            created.append(device)

        def separate_long(self, stereo: np.ndarray) -> np.ndarray:
            if self.device == "cuda":
                raise RuntimeError("CUDA out of memory")
            return (stereo * 0.5).astype(np.float32)

    monkeypatch.setattr(stt.separate, "VocalSeparator", Separator)
    monkeypatch.setattr(gpu_budget.time, "sleep", lambda s: None)
    original = np.random.default_rng(0).uniform(-1, 1, (4410, 2)).astype(np.float32)
    voices = stt_mix.separated_voices(original, 44100, tmp_path / "separation" / "v.npy", tmp_path / "peaks.json")
    assert created == ["cuda", "cuda", "cpu"]
    np.testing.assert_allclose(voices, original * 0.5, rtol=0, atol=1 / 32767)  # cached as int16
    assert (tmp_path / "separation" / "v.npy").exists()  # cached as always


# ---- the on-screen text scan in transcribe

class _Stop(Exception):
    pass


def _args(tmp_path: Path, *extra: str) -> argparse.Namespace:
    media = tmp_path / "ep.mkv"
    tmp_path.mkdir(parents=True, exist_ok=True)
    media.write_bytes(b"x")
    captured: list[argparse.Namespace] = []
    real = tr.transcribe
    tr.transcribe = lambda a: captured.append(a) or tmp_path  # type: ignore[assignment]
    try:
        tr.main([str(media), "--out", str(tmp_path / "out"), *extra])
    finally:
        tr.transcribe = real  # type: ignore[assignment]
    return captured[0]


def _data(name: str) -> dict[str, Any]:
    if name == "diarize":
        return {"turns": [], "embeddings": {"a": [0.0]}, "diarize_s": 1.0, "peak_vram_mb": 1}
    if name.startswith("asr."):
        return {"segments": [{"start": 0.0, "end": 1.0, "text": "hi",
                              "words": [{"start": 0.0, "end": 1.0, "text": "hi"}]}], "transcribe_s": 1.0}
    if name == "voice":
        return {"run_s": 1.0, "speakers": {}}
    if name == "ocr":
        return {"captions": [], "events": [], "ocr_s": 0.1, "peak_vram_mb": 500}
    raise AssertionError(name)


def _scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str) -> tuple[list[str], list[Any]]:
    """Order of the stages (with their thread) up to the caption merge, and what the merge was given."""
    import stt.ocr

    events: list[str] = []
    seen: list[Any] = []
    monkeypatch.setattr(tr, "prepare_audio", lambda *a, **k: (60.0, False))

    def run_stage(name: str, env: str, args: list[str], out_path: Path, log_dir: Path, force: bool,
                  *, count_step: bool = True) -> dict[str, Any]:
        events.append(f"{name}:{'bg' if threading.current_thread().name.startswith('stage-') else 'main'}")
        return _data(name)

    def reclassify(data: Any, words: Any) -> Any:
        seen.append(data)
        raise _Stop

    monkeypatch.setattr(tr, "run_stage", run_stage)
    monkeypatch.setattr(stt.ocr, "reclassify", reclassify)
    with pytest.raises(_Stop):
        tr.transcribe(_args(tmp_path, "--asr", "whisper-large-v3", "--refine-speakers", "none", *extra))
    return events, seen


def test_ocr_runs_beside_the_models_on_a_big_card_and_after_them_on_a_small_one(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    card(monkeypatch, 16)
    big, big_seen = _scan(tmp_path / "a", monkeypatch)
    card(monkeypatch, 8)
    small, small_seen = _scan(tmp_path / "b", monkeypatch)
    assert "ocr:bg" in big and "ocr:main" not in big
    assert small == ["diarize:main", "asr.whisper-large-v3:main", "ocr:main", "voice:main"]  # as before the speed-up
    assert sorted(e.split(":")[0] for e in big) == sorted(e.split(":")[0] for e in small)  # the same stages
    assert big_seen == small_seen == [_data("ocr")]  # the same scan reaches the merge


@pytest.mark.parametrize("mode, background", [("off", False), ("on", True), ("auto", False)])
def test_gpu_parallel_option_of_transcribe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
                                           background: bool) -> None:
    card(monkeypatch, 8)
    events, _ = _scan(tmp_path, monkeypatch, "--gpu-parallel", mode)
    assert ("ocr:bg" in events) is background


def test_unknown_card_scans_after_the_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    card(monkeypatch, None)
    events, _ = _scan(tmp_path, monkeypatch)
    assert "ocr:main" in events and "ocr:bg" not in events


def test_a_cached_scan_is_read_in_the_background_whatever_the_card(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    card(monkeypatch, 8)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "ocr.json").write_text("{}", encoding="utf-8")
    events, _ = _scan(tmp_path, monkeypatch)
    assert "ocr:bg" in events


# ---- configuration

def test_config_and_ui_default_to_auto() -> None:
    from ui import settings

    config = json.loads((Path(__file__).resolve().parents[1] / "stt_config.json").read_text(encoding="utf-8"))
    assert config["gpu"] == {"parallel": "auto"}
    assert settings.FALLBACKS[("gpu", "parallel")] == "auto"
    setting = next(s for s in settings.SETTINGS if s.path == ("gpu", "parallel"))
    assert set(setting.choices.values()) == {"auto", "on", "off"} and "по очереди" in setting.info


# ---- RAM of the mix

def test_mix_waits_for_ram_then_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    free = iter([3.0, 5.0, 30.0])
    monkeypatch.setattr(gpu_budget, "available_ram_gb", lambda: next(free))
    monkeypatch.setattr(gpu_budget.time, "sleep", lambda _: None)
    assert gpu_budget.mix_ram_needed(131) == pytest.approx(131 * 0.12 + 3.0)
    assert gpu_budget.wait_for_mix_ram(131, "E13") is True  # 3 and 5 GB are too little, 30 GB is enough


def test_mix_ram_wait_gives_up_and_unknowns_do_not_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_budget, "available_ram_gb", lambda: 1.0)
    monkeypatch.setattr(gpu_budget.time, "sleep", lambda _: None)
    assert gpu_budget.wait_for_mix_ram(60, "E01", max_wait_s=0.0) is False  # starts anyway after the wait
    assert gpu_budget.wait_for_mix_ram(None) is True  # length unknown: nothing to compare
    monkeypatch.setattr(gpu_budget, "available_ram_gb", lambda: None)
    assert gpu_budget.wait_for_mix_ram(60) is True  # RAM unknown (not Linux): no wait


def test_available_ram_reads_meminfo() -> None:
    free = gpu_budget.available_ram_gb()
    assert free is None or free > 0


# ---- observed peaks only raise the static table; stage timings and the run summary

def test_load_peaks_and_effective_peak(tmp_path: Path) -> None:
    peaks = tmp_path / "vram_peaks.json"
    assert gpu_budget.load_peaks(None) == {} and gpu_budget.load_peaks(peaks) == {}
    peaks.write_text("not json", encoding="utf-8")
    assert gpu_budget.load_peaks(peaks) == {}
    peaks.write_text(json.dumps({"demucs": 4000, "f5": 0, "nvenc": 9000, "bad": "x", "voice": 1000}), encoding="utf-8")
    assert gpu_budget.load_peaks(peaks) == {"demucs": 4000, "nvenc": 9000, "voice": 1000}
    assert gpu_budget.effective_peak_mb("demucs", peaks) == 4400  # observed * 1.1, above the static 3000
    assert gpu_budget.effective_peak_mb("demucs", peaks, headroom=1.5) == 6000
    # a short run's small peak never lowers the estimate below the static table
    assert gpu_budget.effective_peak_mb("voice", peaks) == gpu_budget.PEAK_MB["voice"]
    # the encoder runs in a child ffmpeg: the parent's measurement is not used
    assert gpu_budget.effective_peak_mb("nvenc", peaks) == gpu_budget.PEAK_MB["nvenc"]
    assert gpu_budget.effective_peak_mb("f5", peaks) == gpu_budget.PEAK_MB["f5"]  # nothing observed: static
    assert gpu_budget.effective_peak_mb("demucs") == gpu_budget.PEAK_MB["demucs"]


def test_load_peaks_rejects_bools_infinity_and_non_objects(tmp_path: Path) -> None:
    peaks = tmp_path / "vram_peaks.json"
    peaks.write_text('{"demucs": Infinity, "voice": true, "asr": NaN, "ocr": 900, "diarize": -5}', encoding="utf-8")
    assert gpu_budget.load_peaks(peaks) == {"ocr": 900}  # no OverflowError on Infinity, a bool is not 1 MiB
    peaks.write_text("[1, 2]", encoding="utf-8")
    assert gpu_budget.load_peaks(peaks) == {}
    gpu_budget.record_peak(peaks, "demucs", 3500)  # a list on disk: replaced by a fresh object, no crash
    assert json.loads(peaks.read_text(encoding="utf-8")) == {"demucs": 3500}
    gpu_budget.record_peak(peaks, "demucs", float("inf"))  # an infinite peak is ignored
    assert json.loads(peaks.read_text(encoding="utf-8")) == {"demucs": 3500}


def test_peak_aliases_map_stage_names_to_jobs(tmp_path: Path) -> None:
    peaks = tmp_path / "vram_peaks.json"
    peaks.write_text(json.dumps({"voiceover.f5": 7000, "check.f5": 3000, "voiceover.teratts": 2500}),
                     encoding="utf-8")
    loaded = gpu_budget.load_peaks(peaks)
    assert loaded["f5"] == 7000 and loaded["teratts"] == 2500  # the largest of the aliases
    assert gpu_budget.effective_peak_mb("f5", peaks) == 7700
    assert gpu_budget.effective_peak_mb("teratts", peaks) == 2750


def test_decide_uses_observed_peaks_only_to_raise_the_estimate(monkeypatch: pytest.MonkeyPatch,
                                                               tmp_path: Path) -> None:
    # static: f5 5500 + demucs 3000 + margin 1536 = 10036 MB, fits an 11 GB card
    card(monkeypatch, 11.0)
    assert gpu_budget.decide("mix").allowed
    peaks = tmp_path / "vram_peaks.json"
    peaks.write_text(json.dumps({"f5": 1000, "teratts": 500, "demucs": 500}), encoding="utf-8")
    assert gpu_budget.decide("mix", peaks_file=peaks).allowed  # small peaks change nothing
    card(monkeypatch, 9.5)
    assert not gpu_budget.decide("mix", peaks_file=peaks).allowed  # ...and never make a small card look big
    card(monkeypatch, 11.0)
    peaks.write_text(json.dumps({"voiceover.f5": 7000}), encoding="utf-8")
    # observed: 7700 + 3000 + 1536 = 12236 MB > 11 GB: one after another
    assert not gpu_budget.decide("mix", peaks_file=peaks).allowed
    assert not gpu_budget.allow_overlap("mix", peaks_file=peaks)
    assert gpu_budget.decide("mix", peaks_file=tmp_path / "missing.json").allowed  # as before


def test_stage_timings_and_run_summary(tmp_path: Path) -> None:
    timings, peaks = tmp_path / "logs" / "timings.json", tmp_path / "logs" / "vram_peaks.json"
    gpu_budget.record_stage_timing(None, "mix", 1.0)  # no file: nothing happens
    gpu_budget.record_stage_timing(timings, "voiceover", 600.0, engine="f5", peak_mb=4800)
    gpu_budget.record_stage_timing(timings, "voiceover", 400.0, engine="f5", peak_mb=4200)
    gpu_budget.record_stage_timing(timings, "mix", 120.0)
    data = json.loads(timings.read_text(encoding="utf-8"))
    entry = data["stages"]["voiceover.f5"]
    assert isinstance(entry.pop("last_at"), str)
    assert entry == {"stage": "voiceover", "engine": "f5", "runs": 2, "total_s": 1000.0, "last_s": 400.0,
                     "peak_mb": 4800}
    gpu_budget.record_peak(peaks, "demucs", 3500)
    gpu_budget.record_peak(peaks, "voiceover.f5", 6000)
    summary = gpu_budget.build_run_summary(timings, peaks)
    assert summary["total_s"] == 1120.0 and summary["last_total_s"] == 520.0
    assert [row["key"] for row in summary["stages"]] == ["voiceover.f5", "mix"]  # slowest first
    first = summary["stages"][0]
    assert first["share"] == round(1000 / 1120, 3) and first["last_s"] == 400.0 and first["total_s"] == 1000.0
    demucs = next(row for row in summary["vram"] if row["job"] == "demucs")
    assert demucs == {"job": "demucs", "static_mb": 3000, "observed_mb": 3500, "planned_mb": 3850,
                      "over_budget": True}
    f5 = next(row for row in summary["vram"] if row["job"] == "f5")
    assert f5["observed_mb"] == 6000 and f5["observed_as"] == ["voiceover.f5"] and f5["over_budget"]
    assert not any(row["job"] == "voiceover.f5" for row in summary["vram"])  # shown under its job's name
    saved = json.loads((tmp_path / "logs" / "run_summary.json").read_text(encoding="utf-8"))
    assert saved == summary
    assert gpu_budget.build_run_summary(None, None)["stages"] == []


def test_timings_survive_broken_files(tmp_path: Path) -> None:
    timings = tmp_path / "timings.json"
    timings.write_text("[1, 2, 3]", encoding="utf-8")
    gpu_budget.record_stage_timing(timings, "mix", 10.0)
    timings.write_text(json.dumps({"stages": {"mix": {"runs": True, "total_s": "Infinity", "peak_mb": "x"},
                                              "bad": [1]}}), encoding="utf-8")
    gpu_budget.record_stage_timing(timings, "mix", 5.0)
    entry = json.loads(timings.read_text(encoding="utf-8"))["stages"]["mix"]
    assert entry["runs"] == 1 and entry["total_s"] == 5.0 and entry["last_s"] == 5.0 and "peak_mb" not in entry
    summary = gpu_budget.build_run_summary(timings, None, out=tmp_path / "summary.json")
    assert [row["key"] for row in summary["stages"]] == ["mix"]
    timings.write_text('"text"', encoding="utf-8")
    assert gpu_budget.build_run_summary(timings, None, out=tmp_path / "s2.json")["stages"] == []
