"""The F5 worker's direct synthesis path (no thread per line), its reference cache and the compile option.

No F5 model here: a fake ``utils_infer`` module, model, vocoder and torchaudio on CPU torch."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch

from voiceover.f5_worker import DirectF5Synthesizer, compile_transformer, cross_fade

RATE, HOP = 24000, 256


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.transformer = object()

    def sample(self, *, cond: torch.Tensor, text: list[str], duration: int, steps: int, cfg_strength: float,
               sway_sampling_coef: float) -> tuple[torch.Tensor, None]:
        self.calls.append({"cond": cond, "text": text, "duration": duration, "steps": steps, "cfg": cfg_strength,
                           "sway": sway_sampling_coef, "grad": torch.is_grad_enabled()})
        return torch.full((1, duration, 100), float(len(self.calls)), dtype=torch.float16), None


class FakeVocoder:
    def decode(self, mel: torch.Tensor) -> torch.Tensor:
        assert mel.dtype == torch.float32 and mel.shape[1] == 100  # (1, mel channels, frames)
        return torch.full((1, mel.shape[2] * HOP), 0.5) * mel[0, 0, 0]


class FakeTorchaudio:
    def __init__(self, audio: torch.Tensor, rate: int) -> None:
        self.audio, self.rate, self.loads = audio, rate, 0
        self.transforms = SimpleNamespace(Resample=self._resample)

    def load(self, path: str) -> tuple[torch.Tensor, int]:
        self.loads += 1
        return self.audio.clone(), self.rate

    @staticmethod
    def _resample(src: int, dst: int) -> Any:
        return lambda audio: audio[:, ::src // dst] if src > dst else audio


def fake_utils(pieces: list[str] | None = None) -> SimpleNamespace:
    def infer_process(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the direct path must not start F5's threaded infer_process")

    return SimpleNamespace(target_rms=0.1, target_sample_rate=RATE, hop_length=HOP, device="cpu", cfg_strength=2.0,
                           sway_sampling_coef=-1.0, cross_fade_duration=0.15, infer_process=infer_process,
                           convert_char_to_pinyin=lambda texts: [list(t) for t in texts],
                           chunk_text=lambda text, max_chars: list(pieces) if pieces else [text.strip()])


def make(audio: torch.Tensor, rate: int = RATE, pieces: list[str] | None = None
         ) -> tuple[DirectF5Synthesizer, FakeModel, FakeTorchaudio]:
    model, ta = FakeModel(), FakeTorchaudio(audio, rate)
    return DirectF5Synthesizer(model, FakeVocoder(), fake_utils(pieces), torch, ta), model, ta


def test_one_piece_is_one_sample_call_in_this_thread() -> None:
    synth, model, _ = make(torch.full((1, RATE * 2), 0.5))  # 2 s, loud reference
    wave, rate = synth.synthesize("ref.wav", "Hello there.", "— Прив+ет.", 32, 3.5)
    assert rate == RATE and len(model.calls) == 1 and synth.direct_lines == 1 and synth.split_lines == 0
    call = model.calls[0]
    assert call["steps"] == 32 and call["cfg"] == 2.0 and call["sway"] == -1.0 and not call["grad"]
    assert call["duration"] == int(3.5 * RATE / HOP)  # fix_duration as F5 turns it into mel frames
    assert call["text"] == [list("Hello there. — Прив+ет.")]  # F5 adds a space after a one-byte final character
    assert tuple(call["cond"].shape) == (1, RATE * 2)  # the raw reference: model.sample computes its mel
    ref_frames = RATE * 2 // HOP
    assert isinstance(wave, np.ndarray) and len(wave) == (int(3.5 * RATE / HOP) - ref_frames) * HOP  # reference cut
    assert np.allclose(wave, 0.5)  # loud reference: no loudness rescale


def test_reference_is_loaded_once_per_job_and_quiet_ones_are_raised() -> None:
    synth, model, ta = make(torch.full((2, RATE), 0.02), rate=48000)  # stereo, quiet, 48 kHz
    synth.synthesize("ref.wav", "Привет", "— Да.", 16, 2.0)
    synth.synthesize("ref.wav", "Привет", "— Нет.", 16, 2.0)
    assert ta.loads == 1 and len(synth.refs) == 1
    ref = synth.refs[("ref.wav", "Привет")]
    assert tuple(ref.audio.shape) == (1, RATE // 2) and torch.allclose(ref.audio, torch.full_like(ref.audio, 0.1))
    assert ref.ref_text == "Привет"  # last character is two bytes in UTF-8: no space added
    wave, _ = synth.synthesize("ref.wav", "Привет", "— Да.", 16, 2.0)
    assert np.allclose(wave, 0.5 * 3 * 0.02 / 0.1)  # the take brought back to the reference's loudness
    synth.synthesize("other.wav", "Привет", "— Да.", 16, 2.0)
    assert ta.loads == 2  # another clip, another load


def test_long_text_pieces_run_in_order_with_their_share_of_the_length() -> None:
    synth, model, _ = make(torch.full((1, RATE), 0.5), pieces=["Первая часть,", "вторая часть подлиннее."])
    wave, _ = synth.synthesize("ref.wav", "Hello.", "— Первая часть, вторая часть подлиннее.", 32, 6.0)
    assert synth.split_lines == 1 and [c["text"][0][-3:] for c in model.calls] == [list("ть,"), list("ее.")]
    ref_sec = (RATE // HOP) * HOP / RATE
    weights = [len("Первая часть,".encode()), len("вторая часть подлиннее.".encode())]
    allocatable = 6.0 - ref_sec + 0.15
    assert [c["duration"] for c in model.calls] == [int((ref_sec + allocatable * w / sum(weights)) * RATE / HOP)
                                                     for w in weights]
    first = (model.calls[0]["duration"] - RATE // HOP) * HOP
    second = (model.calls[1]["duration"] - RATE // HOP) * HOP
    assert len(wave) == first + second - int(0.15 * RATE)  # cross-faded


def test_cross_fade_matches_f5() -> None:
    a, b = np.ones(10, dtype=np.float32), np.zeros(8, dtype=np.float32)
    out = cross_fade([a, b], 4)
    assert len(out) == 14 and np.allclose(out[6:10], np.linspace(1, 0, 4)) and out[-1] == 0
    assert len(cross_fade([a, b], 0)) == 18  # no overlap: plain concatenation
    assert cross_fade([a], 4) is a


def test_no_text_is_an_error() -> None:
    synth, _, _ = make(torch.full((1, RATE), 0.5))
    synth.utils.chunk_text = lambda text, max_chars: []
    with pytest.raises(ValueError):
        synth.synthesize("ref.wav", "Hello.", "  ", 32, 2.0)


def test_compile_wraps_the_transformer_with_dynamic_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", 8)  # restored after the test
    model = FakeModel()
    seen: list[tuple[Any, dict[str, Any]]] = []
    original = model.transformer
    compile_transformer(model, torch, lambda module, **kw: seen.append((module, kw)) or "compiled")
    assert model.transformer == "compiled" and seen == [(original, {"dynamic": True})]
    assert torch._dynamo.config.cache_size_limit >= 64


def test_compile_option_reaches_the_worker_and_changes_the_cache(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    from voiceover import engine_f5
    from voiceover.engine import PreparedText

    python = tmp_path / "python"
    python.write_text("")
    wav = tmp_path / "ref.wav"
    sf.write(str(wav), np.zeros(RATE, dtype=np.float32), RATE)
    wav.with_suffix(".txt").write_text("Hello there.")
    plain = engine_f5.F5Engine({"voice": str(wav), "python": str(python)})
    compiled = engine_f5.F5Engine({"voice": str(wav), "python": str(python), "compile": True})
    assert not plain.compile and "compile" not in plain.synth_identity()  # existing caches stay valid
    assert compiled.synth_identity()["compile"] is True and compiled.synth_identity() != plain.synth_identity()
    jobs: list[dict[str, Any]] = []

    def fake_run_worker(env: str, args: list[str], log_path: Path, **kwargs: Any) -> None:
        job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        jobs.append(job)
        Path(args[1]).write_text(json.dumps([{"key": i["key"], "error": "skipped"} for i in job["items"]]))

    monkeypatch.setattr(engine_f5, "run_worker", fake_run_worker)
    compiled.synthesize_many([PreparedText("c1", "a", "Прив+ет.", "ok")], tmp_path / "cache")
    assert jobs[0]["compile"] is True


# --- take selection with the acoustic check -----------------------------------------------------------------------

TEXT = "Прив+ет, к+ак дел+а у в+ас сег+одня?"
GOOD, BAD = "привет как дела у вас сегодня", "привет"
TRIM = {"edge_dbfs": -40.0, "edge_pad_ms": 30, "silence_dbfs": -35.0, "threshold_sec": 0.5, "target_sec": 0.2}


def _voice(noise_tail: bool) -> np.ndarray:
    t = np.arange(2 * RATE) / RATE
    envelope = (0.65 + 0.35 * np.sin(2 * np.pi * 3 * t)) * np.minimum(t / 0.08, 1) * np.minimum((2 - t) / 0.12, 1)
    wav = np.concatenate([0.15 * envelope * np.sin(2 * np.pi * 140 * t), np.zeros(RATE // 4)]).astype(np.float32)
    if noise_tail:
        wav[-RATE // 4:] = np.random.default_rng(7).normal(0, 0.006, RATE // 4)
    return wav


def test_take_rank_orders_text_then_sound_then_score() -> None:
    from voiceover.f5_worker import take_rank

    clean, flagged, bad = take_rank(0.5, False, False), take_rank(0.01, False, True), take_rank(0.0, True, False)
    assert clean < flagged < bad
    assert take_rank(0.0, True, True) == take_rank(0.0, True, False)  # sound does not matter among text-bad takes
    assert take_rank(0.2, False, False) < take_rank(0.3, False, False)
    assert take_rank(0.5, False, False, "report") > take_rank(0.01, False, True, "report")  # score alone, as before


def test_take_audio_flags_checks_the_post_processed_take() -> None:
    from voiceover.f5_worker import take_audio_flags

    assert take_audio_flags(_voice(False), RATE, TRIM) == ([], [])
    flags, retry = take_audio_flags(_voice(True), RATE, TRIM)
    assert retry == ["tail_noise"] and "tail_noise" in flags


def _run_job(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, takes: list[tuple[np.ndarray, str]],
             audio_check: str | None = "retry", attempts: int = 3) -> tuple[dict[str, Any], int]:
    """Run ``f5_worker.run`` with fake F5 / GigaAM: take ``i`` is ``takes[i]`` (wave, heard text)."""
    import sys
    import types

    import huggingface_hub

    from voiceover import f5_worker, speech_check

    utils = types.ModuleType("f5_tts.infer.utils_infer")
    utils.load_model = lambda *a, **k: FakeModel()  # type: ignore[attr-defined]
    utils.load_vocoder = lambda *a, **k: FakeVocoder()  # type: ignore[attr-defined]
    model = types.ModuleType("f5_tts.model")
    model.DiT = object  # type: ignore[attr-defined]
    infer = types.ModuleType("f5_tts.infer")
    infer.utils_infer = utils  # type: ignore[attr-defined]
    for name, module in {"f5_tts": types.ModuleType("f5_tts"), "f5_tts.infer": infer,
                         "f5_tts.infer.utils_infer": utils, "f5_tts.model": model}.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name: name)
    made: list[int] = []

    def synthesize(self: Any, ref_wav: str, ref_text: str, gen_text: str, nfe: int, fix: float) -> tuple[Any, int]:
        made.append(1)
        return takes[len(made) - 1][0], RATE

    class Recognizer:
        def __init__(self, device: str) -> None:
            pass

        def __call__(self, audio: np.ndarray, rate: int) -> tuple[str, list[tuple[str, float, float]]]:
            heard = takes[len(made) - 1][1]
            return heard, [(w, 0.3 * i, 0.3 * i + 0.25) for i, w in enumerate(heard.split())]

    monkeypatch.setattr(f5_worker.DirectF5Synthesizer, "synthesize", synthesize)
    monkeypatch.setattr(speech_check, "Recognizer", Recognizer)
    ref = tmp_path / "ref.wav"
    sf.write(str(ref), np.zeros(RATE, dtype=np.float32), RATE)
    job: dict[str, Any] = {"attempts": attempts, "device": "cpu", "trim": TRIM,
                           "items": [{"key": "k1", "text": TEXT, "ref_wav": str(ref), "ref_text": "Hello.",
                                      "duration": 2.0, "out_wav": str(tmp_path / "k1.wav")}]}
    if audio_check is not None:
        job["audio_check"] = audio_check
    [entry] = f5_worker.run(job)
    assert entry["error"] is None, entry
    return entry, len(made)


def test_noise_tail_gets_another_take_and_the_clean_one_wins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    entry, made = _run_job(monkeypatch, tmp_path, [(_voice(True), GOOD), (_voice(False), GOOD), (_voice(False), GOOD)])
    assert made == 2 and entry["takes"] == 2 and entry["audio_flags"] == [] and entry["check"]["flags"] == []
    assert entry["seed"] == 1235


def test_text_good_take_with_noise_is_never_given_up_for_a_text_bad_one(monkeypatch: pytest.MonkeyPatch,
                                                                         tmp_path: Path) -> None:
    entry, made = _run_job(monkeypatch, tmp_path, [(_voice(True), GOOD), (_voice(False), BAD), (_voice(True), BAD)])
    assert made == 3 and entry["takes"] == 1 and entry["audio_flags"] == ["tail_noise"]
    assert entry["check"]["flags"] == []
    written, _ = sf.read(str(tmp_path / "k1.wav"), dtype="float32")
    assert len(written) == len(_voice(True))


def test_text_bad_first_take_is_replaced_by_a_text_good_noisy_one(monkeypatch: pytest.MonkeyPatch,
                                                                   tmp_path: Path) -> None:
    entry, made = _run_job(monkeypatch, tmp_path, [(_voice(False), BAD), (_voice(True), GOOD), (_voice(True), GOOD)])
    assert made == 3 and entry["takes"] == 2 and entry["audio_flags"] == ["tail_noise"]


def test_report_and_off_modes_do_not_retry_for_sound(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    takes = [(_voice(True), GOOD), (_voice(False), GOOD)]
    report, made = _run_job(monkeypatch, tmp_path, takes, "report")
    assert made == 1 and report["takes"] == 1 and report["audio_flags"] == ["tail_noise"]
    off, made = _run_job(monkeypatch, tmp_path, takes, "off")
    assert made == 1 and "audio_flags" not in off
    with pytest.raises(ValueError):
        _run_job(monkeypatch, tmp_path, takes, "always")


def test_default_mode_is_retry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    entry, made = _run_job(monkeypatch, tmp_path, [(_voice(True), GOOD), (_voice(False), GOOD)], None)
    assert made == 2 and entry["audio_flags"] == []


def test_engine_sends_the_audio_check_and_trim_and_keeps_the_cache_identity(tmp_path: Path) -> None:
    from voiceover import engine_f5

    python = tmp_path / "python"
    python.write_text("")
    wav = tmp_path / "ref.wav"
    sf.write(str(wav), np.zeros(RATE, dtype=np.float32), RATE)
    wav.with_suffix(".txt").write_text("Hello there.")
    plain = engine_f5.F5Engine({"voice": str(wav), "python": str(python)})
    report = engine_f5.F5Engine({"voice": str(wav), "python": str(python), "audio_check": "report"})
    assert plain.audio_check == "retry" and report.audio_check == "report"
    assert plain.synth_identity() == report.synth_identity()  # cached takes stay valid
    assert "audio_check" not in plain.synth_identity()
    with pytest.raises(ValueError):
        engine_f5.F5Engine({"voice": str(wav), "python": str(python), "audio_check": "maybe"})


def test_engine_job_carries_the_check_and_the_cache_keeps_audio_flags(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    from voiceover import engine_f5
    from voiceover.engine import PreparedText

    python = tmp_path / "python"
    python.write_text("")
    ref = tmp_path / "ref.wav"
    sf.write(str(ref), np.zeros(RATE, dtype=np.float32), RATE)
    ref.with_suffix(".txt").write_text("Hello there.")
    engine = engine_f5.F5Engine({"voice": str(ref), "python": str(python), "trim": TRIM})
    jobs: list[dict[str, Any]] = []

    def fake_run_worker(env: str, args: list[str], log_path: Path, **kwargs: Any) -> None:
        job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        jobs.append(job)
        for item in job["items"]:
            sf.write(item["out_wav"], _voice(True), RATE)
        Path(args[1]).write_text(json.dumps([{"key": i["key"], "error": None, "seed": 1234, "takes": 3,
                                              "audio_flags": ["tail_noise"]} for i in job["items"]]))

    monkeypatch.setattr(engine_f5, "run_worker", fake_run_worker)
    [result] = engine.synthesize_many([PreparedText("c1", "a", "Прив+ет.", "ok")], tmp_path / "cache")
    assert jobs[0]["audio_check"] == "retry" and jobs[0]["trim"] == TRIM
    meta = json.loads(Path(result.path).with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["audio_flags"] == ["tail_noise"] and meta["takes"] == 3


def test_acoustic_check_exception_does_not_beat_checked_flagged_take(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An unchecked take (acoustic check raised) must never outrank a checked flagged take or stop retries early."""
    from voiceover import f5_worker

    calls = 0
    real_check = f5_worker.take_audio_flags

    def flaky_check(wav: np.ndarray, rate: int, trim: dict[str, Any]) -> tuple[list[str], list[str]]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("boom")
        return real_check(wav, rate, trim)

    monkeypatch.setattr(f5_worker, "take_audio_flags", flaky_check)
    takes = [(_voice(True), GOOD), (_voice(False), GOOD), (_voice(True), GOOD)]
    entry, made = _run_job(monkeypatch, tmp_path, takes, "retry", attempts=3)
    assert made == 3 and calls == 3
    assert entry["takes"] == 1 and entry["audio_flags"] == ["tail_noise"]


def test_single_attempt_runs_acoustic_check_without_extra_takes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    entry, made = _run_job(monkeypatch, tmp_path, [(_voice(True), GOOD), (_voice(False), GOOD)], "retry", attempts=1)
    assert made == 1 and entry["takes"] == 1 and entry["audio_flags"] == ["tail_noise"]
