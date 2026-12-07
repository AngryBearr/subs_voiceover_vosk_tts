"""Milestone 8 Wave 0C track 1 harness: the IndexTTS worker and ``research.exp_m8_w0c_indextts`` (CPU, fakes)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from research import exp_m8_w0b_xvoice as w0b
from research import exp_m8_w0c_indextts as w0c
from research import indextts_exp_worker as worker
from tests.test_exp_m8_w0b import FakeScorer, _episode, _fake_prepare, _tone

REPO = Path(__file__).resolve().parents[1]


# --- the worker -------------------------------------------------------------------------------------------------------
def test_worker_imports_nothing_from_the_repository() -> None:
    tree = ast.parse((REPO / "research" / "indextts_exp_worker.py").read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import"
            roots.add((node.module or "").split(".")[0])
    assert not roots & {"stt", "voiceover", "utils", "ui", "research", "synthesize"}


def _witem(**extra: Any) -> dict[str, Any]:
    return {"id": "a", "spk_audio_prompt": "/x/calm.wav", "text": "Hello there.", "out_wav": "/o/a.wav",
            "seed": 1001, "mode": "emo_vector", "emo_vector": [0.15, 0.65, 0, 0, 0, 0, 0.2, 0], "emo_alpha": 0.55,
            **extra}


def test_item_settings_per_mode() -> None:
    vec = worker.item_settings(_witem())
    assert vec["emo_vector"] == pytest.approx([0.15, 0.65, 0, 0, 0, 0, 0.2, 0]) and vec["emo_alpha"] == 0.55
    assert vec["emo_audio_prompt"] is None and not vec["use_emo_text"] and vec["lang"] == "EN"
    assert vec["use_random"] is False and vec["normalize_emo_vec"] is True
    audio = worker.item_settings(_witem(mode="emo_audio", emo_audio_prompt="/x/expr.wav"))
    assert audio["emo_audio_prompt"] == "/x/expr.wav" and audio["emo_vector"] is None
    text = worker.item_settings(_witem(mode="emo_text", emo_text="furious"))
    assert text["use_emo_text"] and text["emo_text"] == "furious" and text["emo_vector"] is None
    assert worker.item_settings(_witem(mode="emo_text"))["emo_text"] is None  # upstream then uses the text itself


@pytest.mark.parametrize("bad", [
    {"mode": "loud"}, {"emo_vector": [0.5] * 7}, {"emo_vector": [0.0] * 8}, {"emo_vector": [1.5] + [0] * 7},
    {"emo_vector": ["x"] + [0] * 7}, {"emo_alpha": 1.2}, {"emo_alpha": True}, {"emo_alpha": float("nan")},
    {"use_random": "no"}, {"normalize_emo_vec": 1}, {"text": "  "}, {"lang": ""},
    {"mode": "emo_audio"}, {"mode": "emo_text", "emo_text": ""}])
def test_item_settings_rejects_bad_levers(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        worker.item_settings(_witem(**bad))


def test_item_settings_reports_missing_fields() -> None:
    item = _witem()
    del item["seed"], item["mode"]
    with pytest.raises(ValueError, match="seed, mode"):
        worker.item_settings(item)


def test_qwen_emo_is_loaded_only_when_needed() -> None:
    assert not worker.needs_qwen_emo({"use_qwen_emo": True, "items": [_witem(), _witem(mode="emo_audio")]})
    assert worker.needs_qwen_emo({"use_qwen_emo": True, "items": [_witem(), _witem(mode="emo_text")]})
    assert not worker.needs_qwen_emo({"use_qwen_emo": False, "items": [_witem(mode="emo_text")]})


def test_absolute_paths(tmp_path: Path) -> None:
    job = worker.absolute_paths({"indextts_repo": "models/index-tts", "items": [
        _witem(spk_audio_prompt="a/calm.wav", out_wav="o/x.wav", emo_audio_prompt="b/e.wav")]}, tmp_path)
    item = job["items"][0]
    assert job["indextts_repo"] == str(tmp_path / "models" / "index-tts")
    assert item["spk_audio_prompt"] == str(tmp_path / "a" / "calm.wav") and item["out_wav"] == str(tmp_path / "o/x.wav")
    assert item["emo_audio_prompt"] == str(tmp_path / "b" / "e.wav") and item["text"] == "Hello there."


def test_pcm16_output_is_24k_mono_and_atomic(tmp_path: Path) -> None:
    upstream = (np.sin(np.linspace(0, 400, 22050)) * 20000).astype(np.int16)[:, None]  # (n, 1) int16 at 22.05 kHz
    out = tmp_path / "deep" / "take.wav"
    n = worker.write_pcm16_atomic(str(out), upstream, 22050, resampler=worker.resample_linear)
    info = sf.info(str(out))
    assert (info.samplerate, info.channels, info.subtype, info.frames) == (24000, 1, "PCM_16", n)
    assert n == 24000 and not list(out.parent.glob(".*.tmp"))
    data, _ = sf.read(str(out))
    assert 0.55 < float(np.max(np.abs(data))) < 0.65  # 20000 / 32768, not clipped and not rescaled

    def broken(path: str, *args: Any, **kwargs: Any) -> None:
        Path(path).write_bytes(b"half")
        raise OSError("disk full")

    with pytest.raises(OSError):
        worker.write_pcm16_atomic(str(tmp_path / "b.wav"), upstream, 22050, writer=broken,
                                  resampler=worker.resample_linear)
    assert not (tmp_path / "b.wav").exists()


def test_process_items_seeds_per_item_and_records_errors(tmp_path: Path) -> None:
    calm = tmp_path / "calm.wav"
    sf.write(str(calm), np.zeros(2400, dtype=np.float32), 24000)
    seeds: list[int] = []
    written: dict[str, int] = {}
    calls: list[dict[str, Any]] = []

    def infer(item: dict[str, Any], settings: dict[str, Any]) -> tuple[int, Any]:
        calls.append(settings)
        if item["id"] == "boom":
            raise RuntimeError("cuda oom")
        return 22050, np.zeros((100, 1), dtype=np.int16)

    items = [_witem(id="ok", spk_audio_prompt=str(calm)), _witem(id="bad", spk_audio_prompt=str(calm), mode="x"),
             _witem(id="boom", spk_audio_prompt=str(calm), seed=7), _witem(id="nofile")]
    results = worker.process_items(items, infer=infer, seed_all=seeds.append,
                                   write=lambda path, wav, rate: written.__setitem__(path, rate))
    by_id = {r["id"]: r for r in results}
    assert by_id["ok"]["error"] is None and by_id["ok"]["mode"] == "emo_vector" and by_id["ok"]["emo_alpha"] == 0.55
    assert "mode must be" in by_id["bad"]["error"] and "cuda oom" in by_id["boom"]["error"]
    assert "FileNotFoundError" in by_id["nofile"]["error"]
    assert seeds == [1001, 7] and written == {"/o/a.wav": 22050} and len(calls) == 2
    assert all("seconds" in r for r in results)


# --- pickers ----------------------------------------------------------------------------------------------------------
def _en(seed: int, shift: float, cos: float, flags: list[str] | None = None, **extra: Any) -> dict[str, Any]:
    return {"id": f"t{seed}", "seed": seed, "error": None, "f0_shift_vs_calm_st": shift, "cos_to_calm": cos,
            "speech_s": 6.0, "audio_flags": flags or [], **extra}


def test_pick_en_take_prefers_the_f0_guard_over_similarity() -> None:
    pick = w0c.pick_en_take([_en(1, 13.5, 0.9), _en(2, 3.0, 0.6), _en(3, -2.0, 0.7, ["clipping"])])
    assert pick["seed"] == 2 and pick["guard_ok"]
    pick = w0c.pick_en_take([_en(1, 13.5, 0.9), _en(3, -2.0, 0.7, ["clipping"])])
    assert pick["seed"] == 3 and pick["guard_ok"]  # inside the guard beats defect-free
    pick = w0c.pick_en_take([_en(1, 13.5, 0.9), _en(2, 8.0, 0.4)])
    assert pick["seed"] == 2 and not pick["guard_ok"]  # nothing in the guard: the smallest jump, marked
    assert w0c.pick_en_take([_en(1, 1.0, 0.9, speech_s=1.0), {**_en(2, 1.0, 0.9), "error": "x"}]) is None


def _xv(seed: int, arousal: float, shift: float, cos: float = 0.6, **extra: Any) -> dict[str, Any]:
    return {"id": f"x{seed}", "seed": seed, "error": None, "cer": 0.02, "speech_s": 4.5, "cos_to_calm": cos,
            "cos_to_en_ref": 0.5, "arousal": arousal, "f0_shift_vs_calm_ru_st": shift, "audio_flags": [], **extra}


def test_xvoice_pick_never_takes_an_octave_jump() -> None:
    takes = [_xv(1, 0.80, 13.0), _xv(2, 0.62, 4.0), _xv(3, 0.55, 1.0)]
    assert w0c.pick_xvoice_take(takes, 0.80, 0.45, 1)["seed"] == 2  # nearest arousal inside the guard
    assert w0c.pick_xvoice_take([_xv(1, 0.8, 13.0), _xv(2, 0.8, -6.0)], 0.8, 0.45, 1) is None
    assert not w0c.xvoice_floor(_xv(1, 0.6, None))  # an unmeasured pitch is no proof of a clean take


def test_xvoice_floor_identity_rules() -> None:
    assert w0c.xvoice_floor(_xv(1, 0.6, 1.0, cos=0.36))
    assert w0c.xvoice_floor(_xv(1, 0.6, 1.0, cos=0.31, cos_to_en_ref=0.45))  # same-mood identity rescue
    assert not w0c.xvoice_floor(_xv(1, 0.6, 1.0, cos=0.31, cos_to_en_ref=0.35))
    assert not w0c.xvoice_floor(_xv(1, 0.6, 1.0, cos=0.29, cos_to_en_ref=0.9))
    assert not w0c.xvoice_floor(_xv(1, 0.6, 1.0, cer=0.2))


def test_xvoice_pick_direction_defects_and_tie() -> None:
    # soft reference: a take below the calm voice wins over one closer to the target but above the calm voice
    takes = [_xv(1, 0.47, -1.0), _xv(2, 0.40, -2.0)]
    assert w0c.pick_xvoice_take(takes, 0.46, 0.45, -1)["seed"] == 2
    takes = [_xv(1, 0.70, 1.0, audio_flags=["clipping"]), _xv(2, 0.60, 1.0)]
    assert w0c.pick_xvoice_take(takes, 0.70, 0.45, 1)["seed"] == 2  # defect-free first
    takes = [_xv(1, 0.70, 1.0, cos=0.5), _xv(2, 0.69, 1.0, cos=0.7)]
    assert w0c.pick_xvoice_take(takes, 0.70, 0.45, 1)["seed"] == 2  # tied arousal: nearer the calm voice


# --- small pieces -----------------------------------------------------------------------------------------------------
def test_semitones_retention_and_arm_kinds() -> None:
    assert w0c.semitones(220.0, 110.0) == pytest.approx(12.0) and w0c.semitones(None, 110.0) is None
    assert w0c.semitones(0.0, 110.0) is None
    assert w0c.signed_retention(0.2, 0.1, 1) == pytest.approx(0.5)
    assert w0c.signed_retention(-0.2, -0.05, -1) == pytest.approx(0.25)
    assert w0c.signed_retention(-0.2, -0.05, 1) is None  # no rise to retain
    assert w0c.arm_ref_kind("A_vec", "soft") == "A_vec_soft" and w0c.arm_ref_kind("A_vec", "neutral") == "A_vec_expr"
    assert w0c.arm_ref_kind("A_audio", "soft") is None and w0c.arm_ref_kind("A_audio", "expressive") == "A_audio_expr"
    assert w0c.arm_ref_kind("M7_calm", "expressive") is None


def test_scene_window_is_10_to_14_seconds() -> None:
    for span in (1.0, 2.5, 4.0, 6.0):
        start, end = w0c.scene_window(100.0, 100.0 + span, span)
        assert 10.0 <= end - start <= 14.0
    start, end = w0c.scene_window(1.0, 3.0, 2.0)
    assert start == 0.0 and end == pytest.approx(3.0 + 5.0)
    assert w0c.scene_window(50.0, 51.0, 3.0)[1] == pytest.approx(53.0 + 4.5)  # a longer voice extends the window


def test_pick_soft_line_skips_unclean_and_used_lines() -> None:
    character = {"tests": [{"index": 1}], "refs": {"calm_en": {"pieces": [{"index": 2}]}},
                 "speaker_calm_centroid": {"cues": [3]}, "baseline": {"median_arousal": 0.5},
                 "soft_cues": [{"index": 1, "text_en": "a"}, {"index": 4, "text_en": "b"},
                               {"index": 5, "text_en": "c", "delta_arousal": -0.2, "voiced_ratio": 0.3},
                               {"index": 6, "text_en": "d"}]}
    cue = lambda i, clean=True, dur=2.0: {"index": i, "source_index": i, "start_s": 10.0 * i,  # noqa: E731
                                          "end_s": 10.0 * i + dur, "duration_s": dur, "text_ru": "Тише, тише.",
                                          "clean_ru": clean, "text_en": "Quiet."}
    cues = [cue(1), cue(4, clean=False), cue(5), cue(6)]
    soft = w0c.pick_soft_line(character, cues)
    assert soft["index"] == 5 and soft["kind"] == "soft" and soft["arousal"] == pytest.approx(0.3)
    measured = {5: {"arousal": 0.33, "delta_arousal": -0.17, "f0_median_hz": 120.0}}
    assert w0c.pick_soft_line(character, cues, measured)["arousal"] == pytest.approx(0.33)
    assert w0c.pick_soft_line(character, [cue(1), cue(4, False), cue(5, dur=8.0)]) is None


def _hop_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    plan = {"characters": [{"id": "c1", "name": "Ann", "show": "demo",
                            "calm_en": {"arousal": 0.40, "cos_to_calm": 0.80}}]}
    indextts = {"picks": {"c1": {
        "A_vec_expr": {"arousal": 0.60, "delta_arousal_vs_calm": 0.20, "f0_shift_vs_calm_st": 3.0, "cos_to_calm": 0.7,
                       "guard_ok": True},
        "A_audio_expr": {"arousal": 0.50, "delta_arousal_vs_calm": 0.10, "f0_shift_vs_calm_st": 2.0,
                         "cos_to_calm": 0.75, "guard_ok": True},
        "A_vec_soft": {"arousal": 0.30, "delta_arousal_vs_calm": -0.10, "f0_shift_vs_calm_st": -1.0,
                       "cos_to_calm": 0.78, "guard_ok": True}}}}
    xvoice = {"ru_refs": {"c1": {
        "A_vec_expr": {"arousal": 0.55, "delta_arousal_vs_calm_ru": 0.10, "f0_shift_vs_calm_ru_st": 2.5,
                       "cos_to_calm": 0.6},
        "A_audio_expr": None,
        "A_vec_soft": {"arousal": 0.40, "delta_arousal_vs_calm_ru": -0.05, "f0_shift_vs_calm_ru_st": -1.0,
                       "cos_to_calm": 0.62}}}}

    def line(arm: str, kind: str, ref_kind: str | None, ru_delta: float, **extra: Any) -> dict[str, Any]:
        return {"character": "c1", "arm": arm, "kind": kind, "ref_kind": ref_kind, "ru_delta": ru_delta,
                "arousal": 0.5 + ru_delta, "f0_shift_vs_m7_st": 1.0, "cos_to_centroid": 0.55, "error": None,
                "fell_back": False, **extra}

    espeech = {"lines": [line("A_vec", "expressive", "A_vec_expr", 0.06), line("A_vec", "expressive", "A_vec_expr", 0.04),
                         line("A_vec", "neutral", "A_vec_expr", 0.30),  # the control line is not a hop sample
                         line("A_vec", "soft", "A_vec_soft", -0.02),
                         line("A_audio", "expressive", "A_audio_expr", 0.0, fell_back=True)]}
    return plan, indextts, xvoice, espeech


def test_hop_rows_retention_and_timbre_decay() -> None:
    rows = {r["ref_kind"]: r for r in w0c.hop_rows(*_hop_inputs())}
    expr = rows["A_vec_expr"]
    assert expr["espeech_lines"] == 2 and expr["delta"]["espeech_ru"] == pytest.approx(0.05)
    assert expr["retention"]["xvoice"] == pytest.approx(0.5) and expr["retention"]["espeech"] == pytest.approx(0.5)
    assert expr["retention"]["end_to_end"] == pytest.approx(0.25)
    assert [expr["cos_to_calm"][h] for h in ("calm_en", "indextts_en", "xvoice_ru", "espeech_ru")] == \
        pytest.approx([0.80, 0.70, 0.60, 0.55])
    soft = rows["A_vec_soft"]
    assert soft["retention"]["xvoice"] == pytest.approx(0.5) and soft["retention"]["end_to_end"] == pytest.approx(0.2)
    audio = rows["A_audio_expr"]
    assert not audio["has_ru_ref"] and audio["espeech_lines"] == 0 and audio["retention"]["xvoice"] is None
    summary = w0c.summarize_hops(list(rows.values()))
    assert summary["A_vec_expr"]["retention"]["end_to_end"] == pytest.approx(0.25)
    assert summary["A_audio_expr"]["with_ru_ref"] == 0


def test_checks_flag_an_octave_jump() -> None:
    def arm(**extra: Any) -> dict[str, Any]:
        return {"retention": 0.5, "max_abs_f0_shift_st": 2.0, "cer": 0.03, "cos_to_m7": 0.8, "delta_vs_m7": 0.01,
                **extra}

    by_kind = {"expressive": {"M7_calm": arm(cer=0.02), "A_vec": arm(), "A_audio": arm(max_abs_f0_shift_st=13.0)},
               "neutral": {"A_vec": arm(), "A_audio": arm()}, "soft": {"A_vec": arm(delta_vs_m7=-0.04)}}
    found = w0c.checks(by_kind)["arms"]
    assert found["A_vec"]["verdict"] == "pass" and found["A_vec"]["checks"]["soft_goes_down"] is True
    assert found["A_audio"]["verdict"] == "fail" and found["A_audio"]["checks"]["no_octave_jump"] is False
    assert w0c.checks({})["arms"]["A_vec"]["verdict"] == "not measured"


# --- the whole flow on a synthetic episode, with fake models and workers --------------------------------------------
class FakeScorer0C(FakeScorer):
    def audio_flags(self, audio: np.ndarray, rate: int) -> list[str]:
        return []


def _selection(root: Path) -> tuple[Path, w0b.Show, dict[str, Any]]:
    """Wave 0B's selection of the synthetic episode, plus one soft line for Ann (a quiet, low line at 185 s)."""
    show, w0b_dir = _episode(root), root / "w0b"
    selection = w0b.stage_select(w0b_dir, [show], FakeScorer(), prepare=_fake_prepare)
    rows = json.loads((show.path / "dub.ru.f5.json").read_text(encoding="utf-8"))
    ann = next(c for c in selection["characters"] if c["name"] == "Ann")
    rows.append({"index": 50, "source_index": 50, "start": 185000, "end": 187500, "speaker": ann["speaker"],
                 "text": ["Тише, я просто устала."], "text_en": ["Quiet, I am just tired."],
                 "voice": rows[0]["voice"]})
    (show.path / "dub.ru.f5.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    audio, rate = sf.read(str(show.path / "audio.wav"), dtype="float32")
    audio[185 * rate:int(187.5 * rate)] = _tone(2.5, 0.05, rate, 190.0)
    sf.write(str(show.path / "audio.wav"), audio, rate, subtype="PCM_16")
    ann["soft_cues"] = [{"index": 50, "start_s": 185.0, "end_s": 187.5, "text_en": "Quiet, I am just tired.",
                         "delta_arousal": -0.2, "voiced_ratio": 0.3}]
    w0b.save_json(w0b_dir / "selection.json", selection)
    return w0b_dir / "selection.json", show, selection


def _f0(path: str) -> float:
    from stt.ref_quality import measure_speech_manner

    audio, rate = sf.read(path, dtype="float32")
    return float(measure_speech_manner(audio, rate, "")["f0_median_hz"])


def test_full_flow_with_fakes(tmp_path: Path) -> None:
    selection_path, show, selection = _selection(tmp_path)
    ids = [c["id"] for c in selection["characters"]]
    out, scorer = tmp_path / "out", FakeScorer0C()
    source_before = {p: p.stat().st_mtime_ns for p in show.path.rglob("*") if p.is_file()}

    plan = w0c.stage_plan(out, selection_path, ids, scorer, prepare=_fake_prepare)
    assert [c["id"] for c in plan["characters"]] == ids
    ann = next(c for c in plan["characters"] if c["name"] == "Ann")
    bob = next(c for c in plan["characters"] if c["name"] == "Bob")
    assert ann["soft_found"] and [line["kind"] for line in ann["lines"]] == ["expressive", "expressive", "neutral",
                                                                             "soft"]
    assert not bob["soft_found"] and len(bob["lines"]) == 3
    assert ann["m7"]["source"] == "production" and ann["m7"]["f0_median_hz"] == pytest.approx(210.0, rel=0.05)
    assert ann["emo_audio"]["source"] == "raw"  # no defect in the raw clip: the raw clip is the emotion prompt
    with pytest.raises(ValueError, match="not in"):
        w0c.stage_plan(tmp_path / "other", selection_path, ["nobody"], scorer, prepare=_fake_prepare)

    en_jobs: list[list[dict[str, Any]]] = []
    calm_f0 = {c["id"]: _f0(c["calm_en"]["wav"]) for c in plan["characters"]}

    def indextts_runner(items: list[dict[str, Any]], work: Path) -> dict[str, Any]:
        en_jobs.append(items)
        for item in items:
            # seed 1001 of the expressive vector jumps an octave (as Wave 0B's screams); the others stay natural
            factor = {"A_vec_expr": 2.2 if item["seed"] == 1001 else 1.2, "A_audio_expr": 1.15,
                      "A_vec_soft": 0.92}[item["ref_kind"]]
            Path(item["out_wav"]).parent.mkdir(parents=True, exist_ok=True)
            sf.write(item["out_wav"], np.pad(_tone(6.0, 0.1, 24000, calm_f0[item["character"]] * factor), 2400),
                     24000, subtype="PCM_16")
        return {"items": [{"id": i["id"], "error": None, "seconds": 1.0} for i in items], "use_qwen_emo": False,
                "load_seconds": 9.0, "peak_vram_allocated_gb": 5.1, "peak_vram_reserved_gb": 6.0}

    indextts = w0c.stage_indextts(out, plan, scorer, runner=indextts_runner)
    assert len(en_jobs) == 1 and len(en_jobs[0]) == 2 * 3 * 2 and scorer.closed >= 1
    assert all(i["spk_audio_prompt"].endswith("calm_en.wav") and i["lang"] == "EN" for i in en_jobs[0])
    audio_items = [i for i in en_jobs[0] if i["mode"] == "emo_audio"]
    assert audio_items and all(i["emo_audio_prompt"].endswith("expr_en_raw.wav") and i["emo_alpha"] == 0.55
                               for i in audio_items)
    for item in en_jobs[0]:
        worker.item_settings(item)  # every item the harness sends passes the worker's own check
    assert {i["emo_alpha"] for i in en_jobs[0] if i["ref_kind"] == "A_vec_soft"} == {0.60}
    for cid, picks in indextts["picks"].items():
        assert picks["A_vec_expr"]["seed"] == 1002 and picks["A_vec_expr"]["guard_ok"]
        assert abs(picks["A_vec_expr"]["f0_shift_vs_calm_st"]) < w0c.MAX_F0_SHIFT_ST
        assert picks["A_vec_soft"]["arousal"] < picks["A_vec_expr"]["arousal"]  # fake arousal = pitch
    jumped = [t for t in indextts["takes"] if t["ref_kind"] == "A_vec_expr" and t["seed"] == 1001]
    assert all(t["f0_shift_vs_calm_st"] > 12 for t in jumped)

    xv_jobs: list[list[dict[str, Any]]] = []
    m7_f0 = {c["id"]: c["m7"]["f0_median_hz"] for c in plan["characters"]}

    def xvoice_runner(items: list[dict[str, Any]], work: Path) -> list[dict[str, Any]]:
        xv_jobs.append(items)
        for item in items:
            soft = item["ref_kind"] == "A_vec_soft"
            factor = 2.1 if item["seed"] == 3001 else (0.93 if soft else 1.1 + 0.03 * (item["seed"] - 3002))
            Path(item["out_wav"]).parent.mkdir(parents=True, exist_ok=True)
            sf.write(item["out_wav"], np.pad(_tone(5.0, 0.1, 24000, m7_f0[item["character"]] * factor), 2400),
                     24000, subtype="FLOAT")
        return [{"id": i["id"], "error": None, "denoiser_available": None} for i in items]

    xvoice = w0c.stage_xvoice(out, plan, indextts, scorer, runner=xvoice_runner)
    assert len(xv_jobs) == 1 and len(xv_jobs[0]) == 2 * 3 * 4
    assert {(i["denoise_ref"], i["cfg_strength"], i["cfg_strength2"]) for i in xv_jobs[0]} == {(False, 2.5, 4.0)}
    assert {i["text"] for i in xv_jobs[0]} == {w0c.NEUTRAL_TEXT}
    assert all("__en1002__" in i["out_wav"] for i in xv_jobs[0] if i["ref_kind"] == "A_vec_expr")
    for cid, refs in xvoice["ru_refs"].items():
        for kind, ref in refs.items():
            assert ref is not None and ref["seed"] != 3001  # the octave-jumped take is never the reference
            assert abs(ref["f0_shift_vs_calm_ru_st"]) <= w0c.MAX_F0_SHIFT_ST
            assert Path(ref["wav"]).with_suffix(".txt").read_text(encoding="utf-8").strip() == w0c.NEUTRAL_TEXT
            assert sf.info(ref["wav"]).subtype == "PCM_16"
        assert refs["A_vec_soft"]["arousal"] < refs["A_vec_expr"]["arousal"]  # fake arousal = pitch
        assert refs["A_vec_soft"]["f0_shift_vs_calm_ru_st"] < 0 < refs["A_vec_expr"]["f0_shift_vs_calm_ru_st"]

    f5_jobs: list[dict[str, Any]] = []

    def f5_runner(job: dict[str, Any], work: Path) -> list[dict[str, Any]]:
        f5_jobs.append(job)
        results = []
        for item in job["items"]:
            hz = {"M7_calm": 150.0, "A_vec": 105.0 if item["kind"] == "soft" else 180.0, "A_audio": 170.0}[item["arm"]]
            sf.write(item["out_wav"], np.pad(_tone(2.0, 0.1, 24000, hz), 4800), 24000, subtype="PCM_16")
            results.append({"key": item["key"], "error": None, "takes": 1, "attempts_run": 1})
        return results

    espeech = w0c.stage_espeech(out, plan, xvoice, scorer, device="cpu", runner=f5_runner)
    items = [i for job in f5_jobs for i in job["items"]]
    assert all(job["attempts"] == 3 and job["rescue"] and job["rescue_alt_ref"] for job in f5_jobs)
    assert len(items) == 7 * 2 + 6  # 7 lines x (M7 + A_vec) + A_audio on the 6 non-soft lines
    assert not [i for i in items if i["arm"] == "A_audio" and i["kind"] == "soft"]
    soft_item = next(i for i in items if i["arm"] == "A_vec" and i["kind"] == "soft")
    assert soft_item["ref_wav"].endswith("__A_vec_soft.wav") and soft_item["alt_ref_wav"] == ann["m7"]["wav"]
    assert all(i["ref_wav"].endswith("__A_vec_expr.wav") for i in items if i["arm"] == "A_vec" and i["kind"] != "soft")
    assert len(espeech["lines"]) == 20
    for line in espeech["lines"]:
        assert Path(line["wav"]).is_file() and "voice_print" not in line and not line["fell_back"]
        if line["arm"] == "M7_calm":
            assert line["f0_shift_vs_m7_st"] == pytest.approx(0.0) and line["cos_to_m7"] == pytest.approx(1.0)
        elif line["kind"] == "soft":
            assert line["ru_delta"] < 0 and line["retention"] is not None and line["f0_shift_vs_m7_st"] < 0
        else:
            assert line["ru_delta"] > 0 and 0 < line["f0_shift_vs_m7_st"] < w0c.MAX_F0_SHIFT_ST

    rows = w0c.stage_listen(out, plan, indextts, xvoice, espeech, finisher=lambda audio, rate, lufs: (audio, None, 0.0))
    listen = out / "listen"
    index = (listen / "listen_index.md").read_text(encoding="utf-8")
    assert len(rows) == 7
    for row in rows:
        for name in row["files"].values():
            assert (listen / name).is_file() and name in index
        scene = sf.info(str(listen / row["files"]["scene_M7_calm"]))
        assert scene.samplerate == 24000 and 9.0 <= scene.duration <= 14.0
    hops = sorted(p.name for p in (listen / "refs").iterdir())
    assert len(hops) == 2 * (2 + 2 * 3)  # calm EN, M7 RU, and IndexTTS EN + X-Voice RU of every reference kind
    assert all(name in index for name in hops)

    report = w0c.stage_report(out, plan, indextts, xvoice, espeech)
    text = (out / "report_0c_indextts.json").read_text(encoding="utf-8")

    def reject(constant: str) -> None:
        raise AssertionError(constant)

    assert json.loads(text, parse_constant=reject) == report and "voice_print" not in text
    arms = report["arms"]["all"]
    assert set(arms["expressive"]) == set(w0c.ARMS) and set(arms["soft"]) == {"M7_calm", "A_vec"}
    assert arms["expressive"]["A_vec"]["retention"] > 0 and arms["soft"]["A_vec"]["retention"] > 0
    assert report["xvoice"]["takes_octave_jump"] == 6 and report["xvoice"]["takes_total"] == 24
    assert len(report["hops"]) == 2 * 3 and report["indextts"]["worker"]["peak_vram_allocated_gb"] == 5.1
    soft_hops = [r for r in report["hops"] if r["ref_kind"] == "A_vec_soft" and r["espeech_lines"]]
    assert len(soft_hops) == 1 and soft_hops[0]["delta"]["espeech_ru"] < 0
    assert set(soft_hops[0]["retention"]) == {"xvoice", "espeech", "end_to_end"}
    assert report["checks"]["arms"]["A_vec"]["checks"]["no_octave_jump"] is True
    markdown = (out / "report_0c_indextts.md").read_text(encoding="utf-8")
    for heading in ("## 1. Characters", "## 2. IndexTTS-2.5", "## 3. Clean X-Voice", "## 4. ESpeech arms",
                    "## 5. Hop by hop", "## 6. Checks"):
        assert heading in markdown

    # a second run reuses every stage, and the source episode was never written to
    assert w0c.stage_indextts(out, plan, scorer, runner=lambda *a: pytest.fail("redone")) == indextts
    assert w0c.stage_xvoice(out, plan, indextts, scorer, runner=lambda *a: pytest.fail("redone")) == xvoice
    assert w0c.stage_espeech(out, plan, xvoice, scorer, runner=lambda *a: pytest.fail("redone")) == espeech
    assert source_before == {p: p.stat().st_mtime_ns for p in source_before}


def test_dry_run_reads_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    selection_path, show, selection = _selection(tmp_path)
    ids = [c["id"] for c in selection["characters"]]
    out = tmp_path / "out"
    lines = w0c.dry_run(selection_path, [*ids, "ghost"], out)
    assert not out.exists()
    assert any(line.startswith("MISSING: character ghost") for line in lines)
    assert any("soft cue 50" in line for line in lines)
    assert any(line.startswith("plan: 3 characters") for line in lines)
    code = w0c.main(["--dry-run", "--out-dir", str(out), "--selection", str(selection_path), "--characters", *ids])
    printed = capsys.readouterr().out
    assert "IndexTTS 2 x 3 refs x 2 seeds = 12 takes" in printed and not out.exists()
    assert code == (1 if "MISSING" in printed else 0)
