"""Milestone 8 Wave 0B harness: the experimental X-Voice worker and ``research.exp_m8_w0b_xvoice`` (CPU, fakes)."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from research import exp_m8_w0b_xvoice as w0b
from research import xvoice_exp_worker as worker

REPO = Path(__file__).resolve().parents[1]


# --- the worker -------------------------------------------------------------------------------------------------------
def test_worker_imports_nothing_from_the_repository() -> None:
    tree = ast.parse((REPO / "research" / "xvoice_exp_worker.py").read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import"
            roots.add((node.module or "").split(".")[0])
    assert not roots & {"stt", "voiceover", "utils", "ui", "research", "synthesize"}


def _item(n: int, ref: str, **levers: Any) -> dict[str, Any]:
    return {"id": f"take{n}", "ref_wav": ref, "text": "Привет.", "out_wav": f"/out/{n}.wav", "seed": 1000 + n,
            **levers}


def _run(items: list[dict[str, Any]], files: dict[str, bytes] | None = None, **overrides: Any
         ) -> tuple[list[dict[str, Any]], dict[str, list[Any]]]:
    calls: dict[str, list[Any]] = {"preprocess": [], "infer": [], "seed": [], "write": []}
    store = files if files is not None else {}

    def preprocess(ref: str) -> str:
        calls["preprocess"].append(ref)
        store.setdefault(f"clipped:{ref}", b"clean")
        return f"clipped:{ref}"

    def infer(path: str, text: str, settings: dict[str, Any]) -> tuple[Any, int]:
        calls["infer"].append((path, dict(settings)))
        return np.full(4, settings["cfg_strength"] + (10 if settings["denoise_ref"] else 0), np.float32), worker.RATE

    kwargs: dict[str, Any] = dict(preprocess=preprocess, infer=infer, seed_all=calls["seed"].append,
                                  write=lambda path, wav, rate: calls["write"].append((path, float(wav[0]))),
                                  fingerprint=lambda path: store[path].hex(), denoiser_available=lambda: True)
    kwargs.update(overrides)
    return worker.process_items(items, **kwargs), calls


def test_worker_levers_are_per_item_and_do_not_pollute_each_other() -> None:
    items = [_item(1, "a.wav"), _item(2, "a.wav", denoise_ref=False), _item(3, "a.wav", denoise_ref=True),
             _item(4, "a.wav", denoise_ref=False, cfg_strength=3.2), _item(5, "b.wav", cfg_strength2=5)]
    results, calls = _run(items)
    assert calls["preprocess"] == ["a.wav", "b.wav"]  # one clipped copy per reference file
    assert [s["denoise_ref"] for _, s in calls["infer"]] == [True, False, True, False, True]
    assert [s["cfg_strength"] for _, s in calls["infer"]] == [2.5, 2.5, 2.5, 3.2, 2.5]
    assert calls["infer"][4][1]["cfg_strength2"] == 5.0 and calls["infer"][0][1]["cfg_strength2"] == 4.0
    # every item of one reference gets the same never-denoised clipped file
    assert {path for path, _ in calls["infer"][:4]} == {"clipped:a.wav"}
    assert [value for _, value in calls["write"]] == [12.5, 2.5, 12.5, pytest.approx(3.2), 12.5]
    assert calls["seed"] == [1001, 1002, 1003, 1004, 1005]
    assert [r["error"] for r in results] == [None] * 5
    assert [(r["denoise_ref"], r["cfg_strength"]) for r in results][3] == (False, 3.2)
    assert set(results[0]) == {"id", "out_wav", "error", "seconds", "denoise_ref", "cfg_strength", "cfg_strength2",
                               "denoiser_available"}


def test_worker_fails_an_item_whose_prepared_reference_changed() -> None:
    files: dict[str, bytes] = {}
    state = {"n": 0}

    def infer(path: str, text: str, settings: dict[str, Any]) -> tuple[Any, int]:
        state["n"] += 1
        if state["n"] == 1:
            files[path] = b"denoised copy written over the clipped reference"
        return np.zeros(4, np.float32), worker.RATE

    results, _ = _run([_item(1, "a.wav"), _item(2, "a.wav", denoise_ref=False), _item(3, "b.wav")], files, infer=infer)
    assert results[0]["error"] is None and "changed during the job" in results[1]["error"]
    assert results[2]["error"] is None  # the next reference is not affected


@pytest.mark.parametrize("bad", [{"denoise_ref": "false"}, {"cfg_strength": "3.2"}, {"cfg_strength": True}])
def test_worker_rejects_a_lever_of_the_wrong_type(bad: dict[str, Any]) -> None:
    results, calls = _run([_item(1, "a.wav", **bad), _item(2, "a.wav")])
    assert results[0]["error"].startswith("ValueError") and results[1]["error"] is None
    assert len(calls["infer"]) == 1


def test_worker_reports_a_missing_field_and_a_wrong_rate() -> None:
    broken = {k: v for k, v in _item(1, "a.wav").items() if k != "seed"}
    results, _ = _run([broken], infer=lambda *a: (np.zeros(2, np.float32), 16000))
    assert "seed" in results[0]["error"]
    results, calls = _run([_item(1, "a.wav")], infer=lambda *a: (np.zeros(2, np.float32), 16000))
    assert "sample rate" in results[0]["error"] and not calls["write"]


def test_worker_writes_float_wav_atomically(tmp_path: Path) -> None:
    out = tmp_path / "sub" / "take.wav"
    worker.write_wav_atomic(str(out), np.linspace(-0.5, 0.5, 2400, dtype=np.float32), worker.RATE, sf.write)
    info = sf.info(str(out))
    assert (info.samplerate, info.channels, info.subtype) == (24000, 1, "FLOAT")
    assert [p.name for p in out.parent.iterdir()] == ["take.wav"]


# --- selection --------------------------------------------------------------------------------------------------------
def _row(**extra: Any) -> dict[str, Any]:
    return {"index": 1, "start": 1000, "end": 4000, "speaker": "S01", "text": ["Привет, как дела?"],
            "voice": "/x/own_voice/S01.ru.wav#abc", "voice_assignment": {"kind": "own"}, **extra}


def test_cue_exclusion_keeps_only_own_clean_speech() -> None:
    active = {"tags": {"band_limited_radio": {"active": True}}}
    singing = {"tags": {"singing_only": {"active": True}, "band_limited_radio": {"active": False}}}
    assert w0b.cue_exclusion(_row()) is None
    assert w0b.cue_exclusion(_row(voice_assignment={"kind": "bank"})) is None
    assert w0b.cue_exclusion(_row(), active) == "band_limited_radio"
    assert w0b.cue_exclusion(_row(), singing) == "singing_only"
    assert w0b.cue_exclusion(_row(voice_assignment={"kind": "donor_twin"})) == "voice:donor_twin"
    assert w0b.cue_exclusion(_row(voice="teratts:ru_m5", voice_assignment=None)) == "voice:teratts"
    assert w0b.cue_exclusion(_row(voice="/m/espeech_donors/a.wav#1", voice_assignment=None)) == "voice:donor"
    assert w0b.cue_exclusion(_row(voice="/s/Season_50.references/Jeff.ru.wav#1", voice_assignment=None)) is None
    assert w0b.cue_exclusion(_row(end=1900)) == "short"
    assert w0b.cue_exclusion(_row(end=14000)) == "long"
    for key in ("non_speech", "ocr", "overlap", "fill"):
        assert w0b.cue_exclusion(_row(**{key: True})) == key
    assert w0b.cue_exclusion(_row(voice=""), require_voice=False) is None
    assert w0b.cue_exclusion(_row(voice="")) == "voice:none"


def test_clean_ru_text() -> None:
    assert w0b.clean_ru_text("Ты серьёзно это сказал?")
    assert not w0b.clean_ru_text("Это LexCorp, понятно вам?")
    assert not w0b.clean_ru_text("Осталось 3 минуты, быстрее!")
    assert not w0b.clean_ru_text("...и потом мы ушли домой.")
    assert not w0b.clean_ru_text("Да.")


def _cue(index: int, arousal: float, seconds: float = 3.0, speaker: str = "S01", **extra: Any) -> dict[str, Any]:
    return {"index": index, "speaker": speaker, "start_s": 10.0 * index, "end_s": 10.0 * index + seconds,
            "duration_s": seconds, "arousal": arousal, "f0_median_hz": 100.0 + 100 * arousal, "clean_ru": True,
            "calmness_score": 1.0 - arousal, "text_ru": "Привет, как дела?", "text_en": "Hi", "voice": "", **extra}


def _speaker_cues(speaker: str = "S01", hot: float = 0.8, base: int = 0) -> list[dict[str, Any]]:
    arousals = [hot, hot - 0.02, hot - 0.04, hot - 0.06] + [0.30 + 0.005 * n for n in range(12)]
    return [_cue(base + n, a, speaker=speaker) for n, a in enumerate(arousals)]


def test_baselines_are_relative_to_each_speaker() -> None:
    cues = [_cue(1, 0.2), _cue(2, 0.4), _cue(3, 0.9), _cue(4, 0.7, speaker="S02"), _cue(5, 0.8, speaker="S02"),
            _cue(6, 0.9, speaker="S02")]
    base = w0b.add_speaker_baselines(cues)
    assert base["S01"]["median_arousal"] == pytest.approx(0.4) and base["S02"]["median_arousal"] == pytest.approx(0.8)
    assert [round(c["delta_arousal"], 3) for c in cues] == [-0.2, 0.0, 0.5, -0.1, 0.0, 0.1]
    assert cues[2]["delta_f0_st"] == pytest.approx(12 * math.log2(190 / 140))
    assert cues[5]["delta_arousal"] < cues[2]["delta_arousal"]  # the louder speaker's 0.9 is the smaller surprise


def test_plan_keeps_tests_references_and_centroid_disjoint() -> None:
    cues = _speaker_cues()
    w0b.add_speaker_baselines(cues)
    plan = w0b.plan_character(cues)
    assert plan is not None
    tests, expr, calm, centroid = ({c["index"] for c in plan[key]} for key in ("tests", "expr_ref", "calm_ref",
                                                                                "centroid"))
    assert len(tests) == 3 and not (tests & expr or tests & calm or tests & centroid or expr & calm
                                    or expr & centroid or calm & centroid)
    assert [t["kind"] for t in plan["tests"]] == ["expressive", "expressive", "neutral"]
    # the most aroused lines are shared between the tests and the expressive reference in turn
    assert {plan["tests"][0]["index"], plan["tests"][1]["index"]} == {0, 2} and expr == {1}
    assert abs(plan["tests"][2]["delta_arousal"]) < 0.01
    assert w0b.CALM_REF_S[0] <= w0b.stitched_s(plan["calm_ref"]) <= w0b.CALM_REF_S[1]
    assert w0b.EXPR_REF_S[0] <= w0b.stitched_s(plan["expr_ref"]) <= w0b.EXPR_REF_S[1]
    assert all(c["delta_arousal"] <= 0 for c in [*plan["calm_ref"], *plan["centroid"]])
    assert plan["contrast"] > 0.4


def test_plan_stitches_short_expressive_lines_and_respects_test_limits() -> None:
    cues = [_cue(0, 0.9, 1.5), _cue(1, 0.88, 1.1), _cue(2, 0.86, 7.0), _cue(3, 0.84, 1.3), _cue(4, 0.82, 1.4),
            _cue(5, 0.8, 2.0, clean_ru=False)] + [_cue(10 + n, 0.3 + 0.005 * n, 4.0) for n in range(12)]
    w0b.add_speaker_baselines(cues)
    plan = w0b.plan_character(cues)
    assert plan is not None
    tests = [t for t in plan["tests"] if t["kind"] == "expressive"]
    assert all(w0b.EXPR_TEST_S[0] <= t["duration_s"] <= w0b.EXPR_TEST_S[1] and t["clean_ru"] for t in tests)
    assert len(plan["expr_ref"]) >= 2 and plan["expr_ref"] == sorted(plan["expr_ref"], key=lambda c: c["start_s"])
    assert len(plan["calm_ref"]) == 1  # one long calm line is enough


def test_plan_needs_expressive_material() -> None:
    cues = [_cue(n, 0.30 + 0.001 * n) for n in range(16)]  # nobody raises their voice
    w0b.add_speaker_baselines(cues)
    assert w0b.plan_character(cues) is None


def test_pick_characters_balances_gender_and_people() -> None:
    plans = [{"id": "a", "gender": "male", "person": "A", "contrast": 0.5},
             {"id": "b", "gender": "male", "person": "B", "contrast": 0.4},
             {"id": "c", "gender": "female", "person": "C", "contrast": 0.2},
             {"id": "a2", "gender": "male", "person": "A", "contrast": 0.45}]
    assert [p["id"] for p in w0b.pick_characters(plans)] == ["a", "c"]
    assert [p["id"] for p in w0b.pick_characters(plans[:2] + plans[3:])] == ["a", "b"]  # no woman: two men, two people


def test_check_disjoint_raises_on_a_leaked_test_line() -> None:
    character = {"id": "x", "tests": [{"index": 5}], "refs": {"calm_en": {"pieces": [{"index": 5}]}},
                 "speaker_calm_centroid": {"cues": [7]}}
    with pytest.raises(ValueError, match="overlap"):
        w0b.check_disjoint({"characters": [character]})


# --- pickers ----------------------------------------------------------------------------------------------------------
def _take(n: int, arousal: float, cos: float, **extra: Any) -> dict[str, Any]:
    return {"id": f"t{n}", "seed": 1000 + n, "condition": "expr_s2_default", "arousal": arousal, "cer": 0.0,
            "speech_s": 5.0, "cos_to_calm": cos, "manner_sim_to_calm": 0.5, "manner_sim_to_ref": 0.5,
            "audio_flags": [], **extra}


def test_r4_audit_shows_the_production_pick_washing_out_the_arousal() -> None:
    # the calmer a take, the closer it is to the calm voice: the production pick takes the calmest one
    takes = [_take(1, 0.30, 0.80, manner_sim_to_calm=0.9), _take(2, 0.40, 0.74), _take(3, 0.50, 0.70),
             _take(4, 0.60, 0.66), _take(5, 0.70, 0.60), _take(6, 0.80, 0.30)]
    audit = w0b.audit_r4(takes, target_arousal=0.75)
    assert audit["prod_picker"]["id"] == "t1" and audit["median_of_6"] == pytest.approx(0.55)
    assert audit["prod_minus_median"] == pytest.approx(-0.25) and audit["prod_calmer_than_median"] is True
    assert audit["manner_picker"]["id"] == "t5"  # t6 is nearer to the target but is another voice (cos 0.30)
    assert audit["manner_recovers"] == pytest.approx(0.40)
    assert (audit["min_arousal"], audit["max_arousal"]) == (0.30, 0.80)


def test_prod_picker_matches_ru_samples_rank() -> None:
    takes = [_take(1, 0.3, 0.70, manner_sim_to_calm=0.2), _take(2, 0.6, 0.69, manner_sim_to_calm=0.9),
             _take(3, 0.9, 0.95, cer=0.30)]
    assert w0b.prod_picker(takes)["id"] == "t2"  # 0.69 + 0.15 * 0.9 beats 0.70 + 0.15 * 0.2; t3 is garbled
    assert w0b.prod_picker([_take(1, 0.3, 0.2)]) is None  # under the similarity floor
    assert w0b.prod_picker([]) is None


def test_manner_picker_floor_defects_and_continuity_tie() -> None:
    takes = [_take(1, 0.70, 0.50), _take(2, 0.71, 0.65), _take(3, 0.72, 0.90, cer=0.2),
             _take(4, 0.72, 0.90, speech_s=13.0), _take(5, 0.72, 0.44), _take(6, 0.72, 0.9, audio_flags=["clicks_pops"])]
    assert w0b.manner_picker(takes, 0.72)["id"] == "t2"  # t1 and t2 are tied in arousal: the nearer voice wins
    assert w0b.manner_picker(takes[2:], 0.72)["id"] == "t6"  # only a flagged take is over the floor: it is used
    assert w0b.manner_picker(takes[2:5], 0.72) is None
    assert w0b.manner_picker([_take(1, 0.4, 0.6), _take(2, 0.9, 0.6)], None)["id"] == "t2"  # no target: most aroused
    assert w0b.manner_picker([_take(1, 0.2, 0.9), _take(2, 0.6, 0.5)], 0.65)["id"] == "t2"
    # Expressive takes check same-mood identity (cos_to_expr_ref >= 0.35) + continuity guard (cos_to_calm >= 0.25)
    lois_ok = {**_take(10, 0.76, 0.31), "condition": "expr_s2_tuned", "cos_to_expr_ref": 0.44}
    cirie_bad = {**_take(11, 0.77, 0.10), "condition": "expr_s2_tuned", "cos_to_expr_ref": 0.30}
    low_expr = {**_take(12, 0.78, 0.30), "condition": "expr_s2_tuned", "cos_to_expr_ref": 0.32}
    assert w0b.manner_picker([lois_ok, cirie_bad, low_expr], 0.77)["id"] == "t10"
    assert w0b.manner_picker([cirie_bad, low_expr], 0.77) is None


def test_d_best_take_only_among_passing_takes() -> None:
    def take(n: int, arousal: float, **bad: Any) -> dict[str, Any]:
        return {"key": f"d{n}", "error": None, "arousal": arousal, "cer": 0.0, "retry_flags": [], "stress_wrong": 0,
                "audio_flags": [], **bad}

    takes = [take(1, 0.70, retry_flags=["pronunciation"]), take(2, 0.50), take(3, 0.62),
             take(4, 0.69, stress_wrong=1)]
    assert w0b.pick_best_take(takes, 0.70)["key"] == "d3"
    assert w0b.pick_best_take(takes[:2], 0.70)["key"] == "d2"
    failing = [take(1, 0.7, audio_flags=["clipping"]), take(2, 0.7, error="boom"), take(3, None)]
    assert w0b.pick_best_take(failing, 0.70) is None  # the caller falls back to M7_calm
    assert w0b.pick_best_take([take(1, 0.5, cer=0.1), take(2, 0.5, cer=0.0)], 0.6)["key"] == "d2"


def test_retention() -> None:
    assert w0b.retention(0.2, 0.07) == pytest.approx(0.35)
    assert w0b.retention(0.2, -0.02) == pytest.approx(-0.1)
    assert w0b.retention(0.01, 0.07) is None and w0b.retention(None, 0.1) is None
    assert w0b.retention(0.2, float("nan")) is None


# --- scene mix --------------------------------------------------------------------------------------------------------
def test_duck_gain_shape() -> None:
    rate = 24000
    gain = w0b.duck_gain(rate * 10, 3 * rate, 5 * rate, rate)
    low, fade = 10 ** (-12 / 20), int(0.15 * rate)
    assert np.allclose(gain[3 * rate:5 * rate], low)
    assert np.all(gain[:3 * rate - fade] == 1.0) and np.all(gain[5 * rate + fade:] == 1.0)
    ramp_in, ramp_out = gain[3 * rate - fade:3 * rate], gain[5 * rate:5 * rate + fade]
    assert np.all(np.diff(ramp_in) < 0) and np.all(np.diff(ramp_out) > 0)
    assert ramp_in[0] == pytest.approx(1.0) and ramp_out[-1] == pytest.approx(1.0, abs=1e-3)
    assert np.max(np.abs(np.diff(gain))) < 1e-3  # smooth: no step anywhere
    assert ramp_in[fade // 2] == pytest.approx((1 + low) / 2, abs=1e-3)  # raised cosine: half way at the middle
    edge = w0b.duck_gain(rate, 0, rate // 2, rate)  # a voice at the very start: no ramp before it
    assert edge[0] == pytest.approx(low) and edge[-1] == 1.0
    assert np.all(w0b.duck_gain(100, 50, 50, rate) == 1.0)


def test_scene_mix_ducks_only_under_the_voice() -> None:
    rate = 24000
    original = np.full(10 * rate, 0.5, dtype=np.float32)
    voice = np.zeros(2 * rate, dtype=np.float32)  # a silent voice shows the ducking alone
    mixed, (first, last) = w0b.scene_mix(original, voice, 3.0, rate)
    fade = int(0.15 * rate)
    assert len(mixed) == len(original) and (first, last) == (3 * rate, 5 * rate)
    assert np.allclose(mixed[first:last], 0.5 * 10 ** (-12 / 20))
    assert np.allclose(mixed[:first - fade], 0.5) and np.allclose(mixed[last + fade:], 0.5)
    loud = np.full(2 * rate, 0.25, dtype=np.float32)
    mixed, _ = w0b.scene_mix(original, loud, 3.0, rate)
    assert np.allclose(mixed[first:last], 0.5 * 10 ** (-12 / 20) + 0.25)
    late, (a, b) = w0b.scene_mix(original, loud, 9.0, rate)  # the voice runs past the end: cut with a fade
    assert len(late) == len(original) and b == len(original) and late[-1] == pytest.approx(0.5 * 10 ** (-12 / 20))


def test_scene_mix_is_normalized_without_clipping() -> None:
    rate = 24000
    t = np.arange(8 * rate) / rate
    original = (0.9 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    voice = (0.9 * np.sin(2 * np.pi * 330 * t[:2 * rate])).astype(np.float32)
    mixed, _ = w0b.scene_mix(original, voice, 3.0, rate)
    assert np.max(np.abs(mixed)) > 1.0  # the raw sum would clip
    out = w0b.to_loudness(mixed, rate, w0b.SCENE_LUFS)
    assert len(out) == len(mixed) and np.max(np.abs(out)) <= 1.0
    from stt.mix import integrated_loudness

    assert integrated_loudness(out, rate) == pytest.approx(w0b.SCENE_LUFS, abs=0.5)


def test_stitch_reference_gap_rate_and_peak() -> None:
    piece = (0.1 * np.sin(2 * np.pi * 200 * np.arange(16000) / 16000)).astype(np.float32)
    out = w0b.stitch_reference([piece, piece, piece], 16000)
    assert len(out) == pytest.approx((3 + 2 * w0b.STITCH_GAP_S) * 24000, abs=24)
    assert float(np.max(np.abs(out))) == pytest.approx(10 ** (-3 / 20), rel=1e-3)
    gap = out[int(1.05 * 24000):int(1.15 * 24000)]
    assert float(np.max(np.abs(gap))) < 1e-3


# --- the whole flow on a synthetic episode, with fake models and workers --------------------------------------------
RU_LINES = ["Ты серьёзно это сказал прямо сейчас?", "Мы должны уйти отсюда немедленно!", "Я думаю, всё будет хорошо.",
            "Давай просто спокойно поговорим."]


class FakeScorer:
    """Arousal is the pitch of a clip (zero crossings per second: it survives level changes and resampling);
    everything else is constant."""

    def __init__(self) -> None:
        self.closed = 0
        self.embedder = self
        self.recognizer = self

    def batch(self, windows: np.ndarray) -> np.ndarray:
        return np.tile(np.array([1.0, 0.0, 0.0]), (len(windows), 1))

    def __call__(self, audio: np.ndarray, rate: int) -> tuple[str, list[tuple[str, float, float]]]:
        words = w0b.NEUTRAL_TEXT.replace(",", "").replace(".", "").lower().split()
        return " ".join(words), [(word, 0.3 * n, 0.3 * n + 0.25) for n, word in enumerate(words)]

    def emotion(self, audio: np.ndarray, rate: int) -> dict[str, float]:
        crossings = int(np.count_nonzero(np.diff(np.signbit(audio)))) if len(audio) else 0
        return {"arousal": min(1.0, crossings / max(len(audio) / rate, 0.1) / 1000.0), "dominance": 0.5,
                "valence": 0.5}

    def emo_classes(self, audio: np.ndarray, rate: int) -> dict[str, float]:
        return {"angry": 0.1, "sad": 0.1, "neutral": 0.7, "positive": 0.1}

    def voice_print(self, audio: np.ndarray, rate: int) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0])

    def stress(self, audio: np.ndarray, rate: int, marked: str, words: Any) -> dict[str, int]:
        return {"checked": len(words), "wrong": 0, "unaligned": 0}

    def close(self) -> None:
        self.closed += 1


def _tone(seconds: float, amplitude: float, rate: int, hz: float = 150.0) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (amplitude * np.sin(2 * np.pi * hz * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def _episode(root: Path) -> w0b.Show:
    episode = root / "ep"
    refs = root / "Season.references"
    episode.mkdir()
    refs.mkdir()
    rate, rows, english, audio = 16000, [], [], np.zeros(16000 * 200, dtype=np.float32)
    for s, (speaker, name, hz) in enumerate((("S01", "Ann", 210.0), ("S02", "Bob", 110.0))):
        sf.write(str(refs / f"{name}.ru.wav"), _tone(5.0, 0.1, 24000, hz), 24000, subtype="PCM_16")
        (refs / f"{name}.ru.txt").write_text("Сегодня хорошая погода для прогулки.\n", encoding="utf-8")
        pitches = [1.80, 1.78, 1.76, 1.74] + [1.0 + 0.002 * n for n in range(12)]  # 4 aroused lines, 12 usual ones
        for n, pitch in enumerate(pitches):
            index = 1 + 16 * s + n
            start = 6.0 * (index - 1) + 1.0
            audio[int(start * rate):int((start + 4.0) * rate)] = _tone(4.0, 0.1, rate, hz * pitch)
            rows.append({"index": index, "source_index": index, "start": int(start * 1000),
                         "end": int((start + 4.0) * 1000), "speaker": speaker, "text": [RU_LINES[n % 4]],
                         "text_en": ["Are you serious right now?"], "voice": f"{refs / name}.ru.wav#abc"})
            english.append({"index": index, "text": ["Are you serious right now?"]})
    rows.append({"index": 99, "source_index": 99, "start": 195000, "end": 198000, "speaker": "S01",
                 "text": ["Это по радио говорят."], "voice": f"{refs / 'Ann'}.ru.wav#abc"})
    english.append({"index": 99, "text": ["On the radio."]})
    sf.write(str(episode / "audio.wav"), audio, rate, subtype="PCM_16")
    dump = lambda name, data: (episode / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")  # noqa: E731
    dump("dub.ru.f5.json", rows)
    dump("subs.en.json", english)
    dump("speakers.json", [{"id": "S01", "name": "Ann", "gender": "female"},
                           {"id": "S02", "name": "Bob", "gender": "male"}])
    dump("acoustic.json", {"cues": {"99": {"tags": {"band_limited_radio": {"active": True}}}}})
    return w0b.Show("demo", "Demo Show", episode)


def _fake_prepare(show: w0b.Show, lines: list[dict[str, Any]], fallback: Path
                  ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prepared = [{"tts_text": line["text_ru"], "normalization": "ok", "listen": ["сказал"], "f5_duration": 2.5}
                for line in lines]
    return prepared, {"model": "m", "nfe": 32, "prefix": "— ", "slack_s": 0.3, "retry_lost_words": True,
                      "trim": {"edge_enabled": True, "pauses_enabled": False}}


def test_full_flow_with_fakes(tmp_path: Path) -> None:
    show, out, scorer = _episode(tmp_path), tmp_path / "out", FakeScorer()
    source_before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file() and out not in p.parents}

    selection = w0b.stage_select(out, [show], scorer, prepare=_fake_prepare)
    assert [c["gender"] for c in selection["characters"]] and len(selection["characters"]) == 2
    assert selection["shows"]["demo"]["dropped"] == {"band_limited_radio": 1}
    for character in selection["characters"]:
        assert character["en_ref_delta"] > 0.1 and character["m7_ref"]["exists"]
        assert len(character["tests"]) == 3 and all("tts_text" in t for t in character["tests"])
        assert sf.info(character["refs"]["calm_en"]["wav"]).samplerate == 24000
        assert sf.info(character["refs"]["expr_en"]["wav_raw"]).subtype == "PCM_16"
        assert character["speaker_calm_centroid"]["model"] == "resnet293-ft"
        assert all(t["delta_arousal"] > 0.1 for t in character["tests"] if t["kind"] == "expressive")
    w0b.check_disjoint(selection)
    assert w0b.stage_select(out, [show], scorer, prepare=_fake_prepare) == selection  # kept, not redone

    jobs: list[list[dict[str, Any]]] = []

    def xvoice_runner(items: list[dict[str, Any]], work: Path) -> list[dict[str, Any]]:
        jobs.append(items)
        for item in items:
            # higher (more aroused) for the expressive reference, without the denoiser and with later seeds
            hz = 150.0 + (90.0 if "expr" in item["ref_wav"] else 0.0) + (30.0 if not item["denoise_ref"] else 0.0) \
                + 6.0 * (item["seed"] - 1001)
            Path(item["out_wav"]).parent.mkdir(parents=True, exist_ok=True)
            sf.write(item["out_wav"], np.pad(_tone(5.0, 0.1, 24000, hz), 2400), 24000, subtype="FLOAT")
        return [{"id": i["id"], "error": None, "denoiser_available": True} for i in items]

    xvoice = w0b.stage_xvoice(out, selection, scorer, runner=xvoice_runner)
    assert len(jobs) == 1 and len(jobs[0]) == 2 * 4 * 6 and scorer.closed >= 1
    assert {i["text"] for i in jobs[0]} == {w0b.NEUTRAL_TEXT}
    assert {(i["condition"], i["denoise_ref"], i["cfg_strength"]) for i in jobs[0]} == {
        ("calm_default", True, 2.5), ("expr_s2_default", True, 2.5), ("expr_s2_nodenoise", False, 2.5),
        ("expr_s2_tuned", False, 3.2)}
    calm_refs = {i["ref_wav"] for i in jobs[0] if i["condition"] == "calm_default"}
    assert all(ref.endswith("calm_en.wav") for ref in calm_refs)
    assert len(xvoice["takes"]) == 48 and not [t for t in xvoice["takes"] if t["error"]]
    for entry in xvoice["characters"].values():
        conditions = entry["conditions"]
        assert conditions["expr_s2_default"]["delta_arousal_vs_calm"] > 0
        assert conditions["expr_s2_tuned"]["retention"] > conditions["expr_s2_default"]["retention"] > 0
        audit = conditions["expr_s2_default"]["audit"]
        target = audit["target_arousal"]
        assert audit["takes"] == 6 and audit["median_of_6"] is not None
        assert abs(audit["manner_picker"]["arousal"] - target) <= abs(audit["prod_picker"]["arousal"] - target)
        assert entry["ru_refs"]["B_tuned"]["condition"] in ("expr_s2_tuned", "expr_s2_nodenoise")
        for ref in entry["ru_refs"].values():
            assert Path(ref["wav"]).is_file() and Path(ref["wav"]).with_suffix(".txt").read_text(
                encoding="utf-8").strip() == w0b.NEUTRAL_TEXT

    f5_jobs: list[dict[str, Any]] = []

    def f5_runner(job: dict[str, Any], work: Path) -> list[dict[str, Any]]:
        f5_jobs.append(job)
        results = []
        for item in job["items"]:
            hz = 120.0 + (75.0 if "B_" in item["arm"] else 0.0) + 15.0 * (item.get("take_seed", 2001) - 2001)
            sf.write(item["out_wav"], np.pad(_tone(2.0, 0.1, 24000, hz), 4800), 24000, subtype="PCM_16")
            results.append({"key": item["key"], "error": None, "takes": 1, "attempts_run": 1,
                            **({"rescue_step": "alt_ref"} if item["arm"] == "B_default" else {})})
        return results

    espeech = w0b.stage_espeech(out, selection, xvoice, scorer, device="cpu", runner=f5_runner)
    by_attempts = {job["attempts"]: job for job in f5_jobs}
    assert set(by_attempts) == {1, 3}
    assert by_attempts[3]["rescue"] and by_attempts[3]["rescue_alt_ref"] and len(by_attempts[3]["items"]) == 18
    assert not by_attempts[1]["rescue"] and len(by_attempts[1]["items"]) == 24
    assert sorted({i["take_seed"] for i in by_attempts[1]["items"]}) == [2001, 2002, 2003, 2004]
    b_items = [i for i in by_attempts[3]["items"] if i["arm"] == "B_tuned"]
    m7_items = [i for i in by_attempts[3]["items"] if i["arm"] == "M7_calm"]
    assert all(i["alt_ref_wav"].endswith(".ru.wav") and "refs_ru" in i["ref_wav"] for i in b_items)
    assert all("alt_ref_wav" not in i and "Season.references" in i["ref_wav"] for i in m7_items)
    assert all(i["text"] and i["listen"] == ["сказал"] and i["duration"] == 2.5 for i in by_attempts[3]["items"])
    assert len(espeech["lines"]) == 6 * 4 and len(espeech["d_takes"]) == 24
    for line in espeech["lines"]:
        assert Path(line["wav"]).is_file() and "voice_print" not in line
        if line["arm"] == "D_best_take":
            # the fake recognizer hears another sentence: no take passes, the arm falls back to M7_calm
            assert line["d_fallback"] and line["fell_back"] and line["ru_delta"] == pytest.approx(0.0)
        if line["arm"] == "B_default":
            assert line["rescued"] and line["fell_back"]
        if line["arm"] == "B_tuned":
            assert line["ru_delta"] > 0 and not line["fell_back"]
    trimmed = sf.info(espeech["lines"][0]["wav"]).duration
    assert 1.9 < trimmed < 2.2  # the 0.2 s of silence on both sides was trimmed by the production post-chain

    rows = w0b.stage_listen(out, selection, espeech, finisher=lambda audio, rate, lufs: (audio, None, 0.0))
    assert len(rows) == 6
    listen = out / "listen"
    index = (listen / "listen_index.md").read_text(encoding="utf-8")
    starts = {w0b.line_id(c, t): t["start_s"] for c in selection["characters"] for t in c["tests"]}
    assert max(starts.values()) > w0b.SCENE_PAD_S
    for row in rows:
        assert set(row["files"]) == {"orig_en", *w0b.ARMS, *(f"scene_{arm}" for arm in w0b.ARMS)}
        for name in row["files"].values():
            assert (listen / name).is_file() and name in index
        scene = sf.info(str(listen / row["files"]["scene_B_tuned"]))
        lead = min(starts[row["line"]], w0b.SCENE_PAD_S)  # a line at the very start of the episode has less before it
        assert scene.samplerate == 24000 and scene.duration == pytest.approx(lead + 4.0 + w0b.SCENE_PAD_S, abs=0.05)
        assert sf.info(str(listen / row["files"]["orig_en"])).duration == pytest.approx(4.0, abs=0.01)
    assert "demo__S01_Ann__cue" in rows[0]["files"]["scene_M7_calm"]

    report = w0b.stage_report(out, selection, xvoice, espeech)
    text = (out / "report_0b.json").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text

    def reject(constant: str) -> None:
        raise AssertionError(constant)

    assert json.loads(text, parse_constant=reject) == report
    assert len(report["characters"]) == 2 and len(report["xvoice_transfer"]) == 8 and len(report["r4_audit"]) == 8
    arms = report["shoot_out"]["demo"]["expressive"]
    assert set(arms) == set(w0b.ARMS) and arms["B_tuned"]["lines"] == 4
    assert arms["B_tuned"]["retention"] > 0 and arms["M7_calm"]["delta_vs_m7"] == pytest.approx(0.0)
    assert arms["B_default"]["fallback_rate"] == 1.0 and arms["D_best_take"]["fallback_rate"] == 1.0
    assert report["shoot_out"]["demo"]["neutral"]["B_tuned"]["lines"] == 2
    assert report["shoot_out"]["all"]["hops"]["B_tuned"]["retention_end_to_end"] is not None
    assert report["gate_0b"]["verdict"] in ("pass", "fail") and report["gate_0b"]["checks"]["beats_d"] is True
    markdown = (out / "report_0b.md").read_text(encoding="utf-8")
    for heading in ("## 1. Characters and clips", "## 2. X-Voice transfer", "## 3. Selection washout",
                    "## 4. End to end", "### Demo Show", "## 5. Gate 0B"):
        assert heading in markdown
    for name in ("calm_default", "expr_s2_default", "expr_s2_nodenoise", "expr_s2_tuned", *w0b.ARMS):
        assert name in markdown

    # a second run reuses every stage and the source episode was never written to
    assert w0b.stage_xvoice(out, selection, scorer, runner=lambda *a: pytest.fail("redone")) == xvoice
    assert w0b.stage_espeech(out, selection, xvoice, scorer, runner=lambda *a: pytest.fail("redone")) == espeech
    assert source_before == {p: p.stat().st_mtime_ns for p in source_before}


# --- report pieces ----------------------------------------------------------------------------------------------------
def _line(arm: str, en_delta: float, ru_delta: float, **extra: Any) -> dict[str, Any]:
    return {"arm": arm, "error": None, "en_delta": en_delta, "ru_delta": ru_delta, "arousal": 0.5 + ru_delta,
            "cer": 0.01, "cos_to_centroid": 0.7, "cos_to_m7": 0.8, "stress_checked": 2, "stress_wrong": 0,
            "stress_unaligned": 0, "retry_flags": [], "audio_flags": [], "rescued": False, "fell_back": False,
            "f0_shift_st": 1.0, "emo": {"angry": 0.2}, **extra}


def test_summarize_arms_and_gate() -> None:
    lines = [_line("M7_calm", 0.2, 0.0), _line("M7_calm", 0.3, 0.0), _line("D_best_take", 0.2, 0.02),
             _line("D_best_take", 0.3, 0.03), _line("B_default", 0.2, 0.04), _line("B_default", 0.3, 0.06),
             _line("B_tuned", 0.2, 0.08), _line("B_tuned", 0.3, 0.12), _line("B_tuned", 0.3, 0.5, error="boom")]
    arms = w0b.summarize_arms(lines)
    assert arms["B_tuned"]["lines"] == 3 and arms["B_tuned"]["errors"] == 1
    assert arms["B_tuned"]["retention"] == pytest.approx(0.4) and arms["D_best_take"]["retention"] == pytest.approx(0.1)
    assert arms["M7_calm"]["retention"] == pytest.approx(0.0)
    gate = w0b.gate_verdict(arms, arms)
    assert gate["verdict"] == "pass" and all(gate["checks"].values())

    garbled = w0b.summarize_arms([*lines[:6], _line("B_tuned", 0.2, 0.08, cer=0.2), _line("B_tuned", 0.3, 0.12)])
    gate = w0b.gate_verdict(garbled, garbled)
    assert gate["verdict"] == "fail" and gate["checks"]["cer_ok"] is False and gate["checks"]["retention_ok"]

    weak = w0b.summarize_arms([*lines[:6], _line("B_tuned", 0.2, 0.02), _line("B_tuned", 0.3, 0.03)])
    gate = w0b.gate_verdict(weak, weak)
    assert gate["verdict"] == "fail" and gate["checks"]["retention_ok"] is False and gate["checks"]["beats_d"] is False
    assert w0b.gate_verdict({}, {})["verdict"] == "incomplete"


def test_finite_makes_json_safe() -> None:
    data = {"a": float("nan"), "b": np.float32(1.5), "c": [np.int64(2), float("inf")], "d": np.array([1.0, np.nan]),
            "e": (True, np.bool_(False)), 3: Path("/x")}
    assert w0b.finite(data) == {"a": None, "b": 1.5, "c": [2, None], "d": [1.0, None], "e": [True, False], "3": "/x"}
    json.dumps(w0b.finite(data), allow_nan=False)


def test_dry_run_reads_only(tmp_path: Path) -> None:
    show = _episode(tmp_path)
    (show.path / "voiceover.f5.config.json").write_text("{}", encoding="utf-8")
    before = sorted(p.name for p in tmp_path.rglob("*"))
    lines = w0b.dry_run([show], tmp_path / "out")
    assert sorted(p.name for p in tmp_path.rglob("*")) == before
    assert any(line.startswith("ok: demo") and "32 candidate lines" in line for line in lines)
    assert any("2 x 4 conditions x 6 seeds = 48 takes" in line for line in lines)
    missing = w0b.dry_run([w0b.Show("none", "None", tmp_path / "nowhere")], tmp_path / "out")
    assert any(line.startswith("MISSING: none") for line in missing)


def test_cli_dry_run_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
                               ) -> None:
    monkeypatch.setattr(w0b, "SHOWS", (w0b.Show("none", "None", tmp_path / "nowhere"),))
    assert w0b.main(["--out-dir", str(tmp_path / "out"), "--dry-run"]) == 1
    assert "MISSING: none" in capsys.readouterr().out and not (tmp_path / "out").exists()
