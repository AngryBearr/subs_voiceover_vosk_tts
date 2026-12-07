"""Milestone 8 Wave 0C track 2 harness: the Fish S2-Pro worker and ``research.exp_m8_w0c_fish`` (CPU, fakes)."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from research import exp_m8_w0b_xvoice as w0b
from research import exp_m8_w0c_fish as w0c
from research import fish_exp_worker as worker
from tests.test_exp_m8_w0b import FakeScorer, _episode, _tone

REPO = Path(__file__).resolve().parents[1]


# --- the worker -------------------------------------------------------------------------------------------------------
def test_worker_imports_nothing_from_the_repository() -> None:
    tree = ast.parse((REPO / "research" / "fish_exp_worker.py").read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import"
            roots.add((node.module or "").split(".")[0])
    assert not roots & {"stt", "voiceover", "utils", "ui", "research", "synthesize"}
    assert "fish_speech" in roots  # ... and it does use the upstream package


def _item(n: int, ref: str = "/refs/a.wav", **extra: Any) -> dict[str, Any]:
    return {"id": f"take{n}", "ref_wav": ref, "ref_text": "Образец голоса.", "text": "[angry] Привет.",
            "out_wav": f"/out/{n}.wav", "seed": 1000 + n, **extra}


def test_worker_item_settings_defaults_and_overrides() -> None:
    assert worker.item_settings(_item(1)) == {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": 1024,
                                              "repetition_penalty": 1.2, "speaker_tag": False}
    custom = worker.item_settings(_item(1, temperature=0.9, top_p=0.8, top_k=20, max_new_tokens=512,
                                        repetition_penalty=1.1, speaker_tag=True))
    assert custom == {"temperature": 0.9, "top_p": 0.8, "top_k": 20, "max_new_tokens": 512,
                      "repetition_penalty": 1.1, "speaker_tag": True}


@pytest.mark.parametrize("bad", [{"temperature": 0}, {"temperature": 2.0}, {"top_p": 0}, {"top_p": 1.2},
                                 {"top_p": "0.8"}, {"top_k": 0}, {"top_k": 2.5}, {"max_new_tokens": 10.5},
                                 {"seed": "1"}, {"seed": True}, {"text": "  "}, {"ref_text": ""},
                                 {"speaker_tag": "yes"}, {"temperature": True}])
def test_worker_rejects_bad_settings(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        worker.item_settings(_item(1, **bad))


def test_worker_reports_missing_fields() -> None:
    item = _item(1)
    del item["ref_text"], item["seed"]
    with pytest.raises(ValueError, match="ref_text, seed"):
        worker.item_settings(item)


def test_worker_model_text_and_context_length() -> None:
    assert worker.model_text(" [angry] Привет. ", False) == "[angry] Привет."
    assert worker.model_text("[angry] Привет.", True) == "<|speaker:0|>[angry] Привет."
    assert worker.model_text("<|speaker:1|>Привет.", True) == "<|speaker:1|>Привет."
    assert worker.context_length(32768, 8192) == 8192 and worker.context_length(4096, 8192) == 4096
    assert worker.context_length(4096, 0) == 4096 and worker.context_length(4096, None) == 4096


def test_worker_runs_every_item_and_keeps_going_after_a_bad_one() -> None:
    calls: dict[str, list[Any]] = {"encode": [], "generate": [], "seed": [], "write": [], "cleanup": []}

    def generate(codes: Any, ref_text: str, text: str, settings: dict[str, Any]) -> tuple[Any, int, int]:
        calls["generate"].append((codes, ref_text, text, settings["top_p"]))
        if "взрыв" in text:
            raise RuntimeError("CUDA out of memory")
        frames = settings["max_new_tokens"] if "долго" in text else 40
        return np.zeros(0 if "пусто" in text else 44100, np.float32), 44100, frames

    items = [_item(1, top_p=0.8), _item(2, text="взрыв"), _item(3, ref="/refs/b.wav", speaker_tag=True),
             {"id": "take4", "text": "нет полей"}, _item(5, text="долго", max_new_tokens=64), _item(6, text="пусто")]
    results = worker.process_items(
        items, encode_ref=lambda ref: calls["encode"].append(ref) or f"codes:{ref}", generate=generate,
        seed_all=calls["seed"].append, write=lambda path, wav, rate: calls["write"].append((path, len(wav), rate)),
        cleanup=lambda: calls["cleanup"].append(1))
    assert [r["id"] for r in results] == ["take1", "take2", "take3", "take4", "take5", "take6"]
    assert [bool(r["error"]) for r in results] == [False, True, False, True, False, True]
    assert "CUDA out of memory" in results[1]["error"] and "item without" in results[3]["error"]
    assert "no audio" in results[5]["error"]
    assert results[0] == {"id": "take1", "out_wav": "/out/1.wav", "sample_rate": 44100, "seconds": 1.0, "error": None,
                          "frames": 40, "truncated": False, "elapsed_s": results[0]["elapsed_s"]}
    assert results[4]["truncated"] and results[1]["sample_rate"] is None and "elapsed_s" in results[1]
    assert calls["encode"] == ["/refs/a.wav", "/refs/b.wav"]  # one encoding per reference clip
    assert calls["generate"][0] == ("codes:/refs/a.wav", "Образец голоса.", "[angry] Привет.", 0.8)
    assert calls["generate"][2][2] == "<|speaker:0|>[angry] Привет."
    assert calls["seed"] == [1001, 1002, 1003, 1005, 1006] and len(calls["cleanup"]) == 6
    assert [w[0] for w in calls["write"]] == ["/out/1.wav", "/out/3.wav", "/out/5.wav"]


def test_worker_staged_runs_three_isolated_phases_and_keeps_going() -> None:
    events: list[str] = []

    def encode_ref(ref: str) -> str:
        events.append(f"enc:{ref}")
        if "broken" in ref:
            raise RuntimeError("bad wav")
        return f"codes:{ref}"

    def generate_codes(codes: Any, ref_text: str, text: str, settings: dict[str, Any]) -> tuple[str, int]:
        events.append(f"gen:{text}")
        if "oom" in text:
            raise RuntimeError("CUDA out of memory")
        frames = settings["max_new_tokens"] if "long" in text else 40
        return f"out:{text}", frames

    def decode_audio(codes: Any) -> tuple[np.ndarray, int]:
        events.append(f"dec:{codes}")
        return np.zeros(0 if "empty" in str(codes) else 44100, np.float32), 44100

    items = [
        _item(1, ref="/refs/a.wav", text="[angry] Один."),
        _item(2, ref="/refs/broken.wav", text="[angry] Битый."),
        _item(3, ref="/refs/a.wav", text="[angry] oom"),
        {"id": "take4", "text": "нет полей"},
        _item(5, ref="/refs/b.wav", text="[angry] long", max_new_tokens=64),
        _item(6, ref="/refs/b.wav", text="[angry] empty"),
    ]
    written: list[str] = []
    results = worker.process_items_staged(
        items,
        encode_ref=encode_ref,
        after_encode=lambda: events.append("after_encode"),
        before_generate=lambda: events.append("before_generate"),
        generate_codes=generate_codes,
        after_generate=lambda: events.append("after_generate"),
        before_decode=lambda: events.append("before_decode"),
        decode_audio=decode_audio,
        seed_all=lambda s: None,
        write=lambda path, wav, rate: written.append(path),
        cleanup=lambda: None,
    )
    assert [r["id"] for r in results] == ["take1", "take2", "take3", "take4", "take5", "take6"]
    assert [bool(r["error"]) for r in results] == [False, True, True, True, False, True]
    assert "bad wav" in results[1]["error"]
    assert "CUDA out of memory" in results[2]["error"]
    assert "item without" in results[3]["error"]
    assert results[4]["truncated"] is True and results[4]["frames"] == 64
    assert "no audio" in results[5]["error"]
    assert written == ["/out/1.wav", "/out/5.wav"]
    # Verify strict 3-phase VRAM barrier ordering
    assert events.index("after_encode") < events.index("before_generate")
    assert events.index("after_generate") < events.index("before_decode")
    assert all(events.index(e) < events.index("after_encode") for e in events if e.startswith("enc:"))
    assert all(events.index("before_generate") < events.index(e) < events.index("after_generate")
               for e in events if e.startswith("gen:"))
    assert all(events.index("before_decode") < events.index(e) for e in events if e.startswith("dec:"))
    # Verify _short_error keeps the tail of long multi-line errors
    long_err = worker._short_error(RuntimeError("A" * 500 + "TAIL_CAUSE_OOM"), limit=120)
    assert long_err.startswith("RuntimeError: A") and long_err.endswith("TAIL_CAUSE_OOM")


def test_worker_writes_pcm16_atomically(tmp_path: Path) -> None:
    out = tmp_path / "deep" / "take.wav"
    worker.write_wav_atomic(str(out), np.linspace(-0.5, 0.5, 4410, dtype=np.float32), 44100, sf.write)
    info = sf.info(str(out))
    assert info.samplerate == 44100 and info.subtype == "PCM_16" and info.channels == 1
    assert [p.name for p in out.parent.iterdir()] == ["take.wav"]

    def broken(path: str, wav: Any, rate: int, **kwargs: Any) -> None:
        Path(path).write_bytes(b"half")
        raise OSError("disk full")

    with pytest.raises(OSError):
        worker.write_wav_atomic(str(tmp_path / "other.wav"), np.zeros(4, np.float32), 44100, broken)
    assert not (tmp_path / "other.wav").exists()


# --- text, tags and small metrics -------------------------------------------------------------------------------------
def test_fish_text_strips_stress_marks_and_puts_the_tag_in_front() -> None:
    assert w0c.fish_text("Ог+о!  Д+октор М+ёрфи!", "angry") == "[angry] Ого! Доктор Мёрфи!"
    assert w0c.fish_text("Кишк+а тонк+а.") == "Кишка тонка."
    assert "/" not in w0c.fish_text("Т+ише.", "whisper") and w0c.fish_text("Т+ише.", "whisper").startswith("[whisper] ")
    for bad in ("[angry]", "angry]", "", "Angry", "/angry"):
        with pytest.raises(ValueError):
            w0c.fish_text("Привет.", bad)


def test_cue_tag_by_kind_and_valence() -> None:
    assert w0c.cue_tag({"kind": "neutral"}) is None
    assert w0c.cue_tag({"kind": "soft"}, soft_tags=("sad", "whisper")) == "sad"
    assert w0c.cue_tag({"kind": "expressive", "valence": 0.1}) == "excited"  # angry is not allowed by default
    both = ("excited", "angry")
    assert w0c.cue_tag({"kind": "expressive", "valence": 0.1}, both) == "angry"
    assert w0c.cue_tag({"kind": "expressive", "valence": 0.6}, both) == "excited"
    assert w0c.cue_tag({"kind": "expressive"}, both) == "excited"
    assert w0c.ref_kind("expressive") == "expr" and w0c.ref_kind("soft") == "soft" and w0c.ref_kind("neutral") is None


def test_all_stress_words_are_the_marked_ones_with_a_choice() -> None:
    assert w0c.all_stress_words("Ог+о! Д+октор М+ёрфи, т+ы не уш+ёл, а доктор зд+есь? Д+октор!") == ["доктор", "ого"]
    assert w0c.all_stress_words("Привет.") == []


def test_duration_fit_measures_the_overflow() -> None:
    assert w0c.duration_fit(2.0, 2.5) == {"window_s": 2.5, "overflow_s": 0.0, "fill_ratio": 0.8, "overflows": False}
    assert w0c.duration_fit(2.7, 2.5)["overflows"] is False and w0c.duration_fit(2.7, 2.5)["overflow_s"] == 0.2
    over = w0c.duration_fit(3.4, 2.5)
    assert over["overflows"] is True and over["overflow_s"] == pytest.approx(0.9) and over["fill_ratio"] == 1.36
    assert w0c.duration_fit(None, 2.5)["overflows"] is None and w0c.duration_fit(2.0, 0)["overflow_s"] is None


def test_signed_retention_and_semitones() -> None:
    assert w0c.signed_retention(0.3, 0.15) == pytest.approx(0.5)
    assert w0c.signed_retention(-0.2, -0.1) == pytest.approx(0.5)  # a soft line that got softer
    assert w0c.signed_retention(-0.2, 0.1) == pytest.approx(-0.5)  # ... and one that got louder instead
    assert w0c.signed_retention(0.01, 0.2) is None and w0c.signed_retention(None, 0.2) is None
    assert w0c.semitones(220.0, 110.0) == pytest.approx(12.0) and w0c.semitones(None, 110.0) is None
    assert w0c.semitones(0.0, 110.0) is None


# --- picking the reference: the anti-distortion pitch guard ---------------------------------------------------------
def _ref_take(seed: int, arousal: float, shift: float | None, **extra: Any) -> dict[str, Any]:
    return {"id": f"s{seed}", "seed": seed, "error": None, "cer": 0.0, "speech_s": 5.0, "cos_to_m7": 0.7,
            "cos_to_calm": 0.5, "audio_flags": [], "arousal": arousal, "delta_arousal_vs_calm": arousal - 0.5,
            "f0_shift_vs_calm_st": shift, "centroid_floor": 0.25, **extra}


def test_f0_guard() -> None:
    assert w0c.f0_guard_ok(5.5, "expr") and w0c.f0_guard_ok(-5.5, "soft") and not w0c.f0_guard_ok(5.6, "expr")
    assert not w0c.f0_guard_ok(-7.0, "soft") and not w0c.f0_guard_ok(13.0, "expr")
    assert w0c.f0_guard_ok(None, "soft") and not w0c.f0_guard_ok(None, "expr")  # only a whisper may have no pitch


def test_pick_fish_ref_refuses_the_octave_jump_of_wave_0b() -> None:
    takes = [_ref_take(1001, 0.62, 2.0), _ref_take(1002, 0.70, 4.5), _ref_take(1003, 0.90, 13.5)]
    assert w0c.ref_failures(takes[2], "expr") == ["f0_guard"]
    assert w0c.pick_fish_ref(takes, "expr")["id"] == "s1002"  # the most aroused take inside the guard
    assert w0c.pick_fish_ref([takes[2]], "expr") is None
    soft = [_ref_take(1001, 0.40, -1.0), _ref_take(1002, 0.30, -3.0), _ref_take(1003, 0.10, -9.0),
            _ref_take(1004, 0.25, None)]
    assert w0c.pick_fish_ref(soft, "soft")["id"] == "s1004"  # the calmest; a whisper without a pitch is allowed
    assert w0c.pick_fish_ref(soft[:3], "soft")["id"] == "s1002"


def test_pick_fish_ref_floor_defects_direction_and_tie() -> None:
    assert w0c.ref_failures(_ref_take(1, 0.7, 1.0, cer=0.3, speech_s=1.0, cos_to_m7=0.2, cos_to_calm=0.1,
                                      truncated=True), "expr") == ["truncated", "cer", "length", "voice",
                                                                   "voice_centroid"]
    assert w0c.ref_failures({"error": "boom"}, "expr") == ["error"]
    assert w0c.ref_failures(_ref_take(1, 0.7, 1.0, cos_to_calm=None), "expr") == []  # the centroid is a guard only
    flagged = _ref_take(1, 0.80, 3.0, audio_flags=["noise_tail"])
    garbled = _ref_take(2, 0.78, 3.0, cer=0.12)
    wrong_way = _ref_take(3, 0.45, 0.5)
    clean = _ref_take(4, 0.60, 2.0)
    assert w0c.pick_fish_ref([flagged, garbled, wrong_way, clean], "expr")["id"] == "s4"
    assert w0c.pick_fish_ref([flagged, garbled], "expr")["id"] == "s2"  # no defect before a clean text
    assert w0c.pick_fish_ref([flagged], "expr")["id"] == "s1"
    assert w0c.pick_fish_ref([wrong_way], "expr")["id"] == "s3"  # better a calm reference than none
    near = [_ref_take(5, 0.700, 2.0, cos_to_m7=0.60), _ref_take(6, 0.695, 2.0, cos_to_m7=0.80)]
    assert w0c.pick_fish_ref(near, "expr")["id"] == "s6"  # tied in arousal: the one nearest to the calm voice
    assert w0c.centroid_floor(0.6) == 0.25 and w0c.centroid_floor(0.3) == pytest.approx(0.2)
    assert w0c.centroid_floor(None) == 0.25


def _direct(key: str, arousal: float, **extra: Any) -> dict[str, Any]:
    return {"key": key, "error": None, "arousal": arousal, "cer": 0.0, "retry_flags": [], "audio_flags": [],
            "stress_wrong": 0, "stress_all_wrong": 0, "truncated": False, **extra}


def test_pick_direct_take() -> None:
    takes = [_direct("a", 0.55), _direct("b", 0.75, cer=0.05), _direct("c", 0.80, stress_all_wrong=1)]
    assert w0c.pick_direct_take(takes, "expressive", 0.60, 0.9) == (takes[1], True)  # a is calmer than the calm line
    assert w0c.pick_direct_take(takes[:1], "expressive", 0.60, 0.9) == (takes[0], True)
    assert w0c.pick_direct_take(takes, "soft", 0.60, 0.3)[0]["key"] == "a"
    pair = [_direct("a", 0.7, cer=0.04), _direct("b", 0.7, cer=0.0)]
    assert w0c.pick_direct_take(pair, "neutral", 0.6)[0]["key"] == "b"
    assert not w0c.direct_take_passes(takes[2]) and not w0c.direct_take_passes(_direct("t", 0.7, truncated=True))
    bad = [_direct("x", 0.7, retry_flags=["lost_words"], audio_flags=["noise"]), _direct("y", 0.7, stress_all_wrong=1)]
    assert w0c.pick_direct_take(bad, "expressive", 0.6, 0.9) == (bad[1], False)  # heard anyway, marked not clean
    assert w0c.pick_direct_take([{"key": "z", "error": "no take"}], "expressive", 0.6) == (None, False)


def test_find_soft_line_needs_clean_text_and_a_free_cue() -> None:
    cue = lambda i, clean=True, seconds=2.0: {  # noqa: E731
        "index": i, "source_index": i, "start_s": 10.0 * i, "end_s": 10.0 * i + seconds, "duration_s": seconds,
        "text_en": "Easy.", "text_ru": "Тише, тише.", "clean_ru": clean}
    character = {"tests": [{"index": 1}], "refs": {"calm_en": {"pieces": [{"index": 2}]}},
                 "speaker_calm_centroid": {"cues": [7]}, "baseline": {"median_arousal": 0.5},
                 "soft_cues": [{"index": i, "delta_arousal": -0.2, "voiced_ratio": 0.1} for i in (1, 4, 5, 6, 7)]}
    cues = [cue(1), cue(2), cue(4, clean=False), cue(5, seconds=0.9), cue(7)]  # 6 is not in the episode
    line = w0c.find_soft_line(character, cues)
    # 1 is a test line already; 7 is in the calm centroid, which is fine here (no arm clones the English audio)
    assert line is not None and line["index"] == 7 and line["kind"] == "soft"
    assert line["arousal"] == pytest.approx(0.3) and line["text_ru"] == "Тише, тише."
    assert w0c.find_soft_line(character, cues[:4]) is None
    assert w0c.find_soft_line({**character, "soft_cues": []}, cues) is None


# --- the whole flow on a synthetic episode, with fake models and workers --------------------------------------------
def _active_hz(audio: np.ndarray, rate: int) -> float:
    loud = np.flatnonzero(np.abs(audio) > 0.02)
    if len(loud) < 2:
        return 0.0
    part = audio[loud[0]:loud[-1] + 1]
    return float(np.count_nonzero(np.diff(np.signbit(part)))) / (2 * len(part) / rate)


class PitchScorer(FakeScorer):
    """A clip "says" the text registered for its pitch; its arousal is its pitch (300 Hz = 1.0)."""

    def __init__(self) -> None:
        super().__init__()
        self.said: dict[float, str] = {}

    def emotion(self, audio: np.ndarray, rate: int) -> dict[str, float]:
        return {"arousal": _active_hz(np.asarray(audio), rate) / 300.0, "dominance": 0.5, "valence": 0.5}

    def alloc(self, wanted: float, text: str) -> float:
        hz = 2.0 * round(wanted / 2.0)
        while hz in self.said:
            hz += 2.0
        self.said[hz] = text
        return hz

    def __call__(self, audio: np.ndarray, rate: int) -> tuple[str, list[tuple[str, float, float]]]:
        hz = _active_hz(np.asarray(audio), rate)
        text = self.said[min(self.said, key=lambda known: abs(known - hz))] if self.said else ""
        words = re.findall(r"[а-яё-]+", text.lower())
        step = len(audio) / rate / max(len(words), 1)
        return " ".join(words), [(word, step * n, step * (n + 0.9)) for n, word in enumerate(words)]


def _mark(text: str) -> str:
    """A fake engine text: ``+`` before the first vowel of every word with two vowels or more."""
    def one(match: re.Match[str]) -> str:
        word = match.group(0)
        vowels = [i for i, ch in enumerate(word.lower()) if ch in "аеёиоуыэюя"]
        return word if len(vowels) < 2 else word[:vowels[0]] + "+" + word[vowels[0]:]

    return re.sub(r"[А-Яа-яЁё]+", one, text)


def _prepare(show: w0b.Show, lines: list[dict[str, Any]], fallback: Path
             ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prepared = [{"tts_text": _mark(line["text_ru"]), "normalization": "ok", "listen": [], "f5_duration": 2.5}
                for line in lines]
    return prepared, {"model": "m", "nfe": 32, "prefix": "— ", "slack_s": 0.3, "retry_lost_words": True,
                      "trim": {"edge_enabled": True, "pauses_enabled": False}}


CALM_HZ = {"Ann": 210.0, "Bob": 110.0}
REF_FACTORS = {"expr": {1001: 1.10, 1002: 1.25, 1003: 2.0}, "soft": {1001: 0.90, 1002: 0.80, 1003: 0.62}}


def _calm_hz(ref_wav: str) -> float:
    return next(hz for name, hz in CALM_HZ.items() if name in Path(ref_wav).name)


def test_full_flow_with_fakes(tmp_path: Path) -> None:
    show, w0b_dir, out = _episode(tmp_path), tmp_path / "w0b", tmp_path / "w0c_fish"
    selection = w0b.stage_select(w0b_dir, [show], FakeScorer(), prepare=_prepare)
    ann = next(c for c in selection["characters"] if c["name"] == "Ann")
    # a soft line for Ann only: one of her calm centroid lines
    soft_index = ann["speaker_calm_centroid"]["cues"][-1]
    ann["soft_cues"] = [{"index": soft_index, "delta_arousal": -0.2, "voiced_ratio": 0.1}]
    ids = [c["id"] for c in selection["characters"]]
    source_before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    scorer = PitchScorer()
    cfg = w0c.FishConfig(repo=tmp_path / "fish", device="cpu")

    with pytest.raises(SystemExit, match="not in the selection"):
        w0c.stage_plan(out, selection, ["nobody"], prepare=_prepare)
    plan = w0c.stage_plan(out, selection, ids, prepare=_prepare)
    assert plan["soft"][ann["id"]]["line"]["index"] == soft_index and "+" in plan["soft"][ann["id"]]["line"]["tts_text"]
    bob_id = next(i for i in ids if i != ann["id"])
    assert plan["soft"][bob_id] == {"line": None, "note": "no soft line with clean Russian text"}
    assert w0c.stage_plan(out, selection, ids, prepare=lambda *a: pytest.fail("redone")) == plan
    characters = w0c.build_characters(selection, plan)
    assert [len(c["lines"]) for c in characters] == [4 if c["id"] == ann["id"] else 3 for c in characters]
    assert all(c["calm_ref"]["source"] == "production" for c in characters)

    # --- S2-Pro
    items = w0c.fish_items(characters, out, cfg)
    refs = [i for i in items if i["role"] == "ref"]
    direct = [i for i in items if i["role"] == "direct"]
    assert len(refs) == 2 * 2 * 3 and len(direct) == (2 * 2 + 2 + 1) + (2 * 2 + 1)
    assert {i["text"] for i in refs} == {f"[excited] {w0c.REF_TEXTS['expr']}", f"[whisper] {w0c.REF_TEXTS['soft']}"}
    assert all("+" not in i["text"] and "+" not in i["ref_text"] for i in items)
    assert all(i["ref_wav"].endswith(".ru.wav") and i["temperature"] == 0.7 and i["top_p"] == 0.8 for i in items)
    for item in direct:
        tag = {"expressive": "[excited] ", "soft": "[whisper] ", "neutral": ""}[item["kind"]]
        assert item["text"] == tag + item["plain_text"] and not item["plain_text"].startswith("[")
        assert item["seed"] in ((2001,) if item["kind"] == "neutral" else (2001, 2002))
    assert len({i["id"] for i in items}) == len(items) == len({i["out_wav"] for i in items})

    fish_runs: list[list[dict[str, Any]]] = []

    def fish_runner(todo: list[dict[str, Any]], work: Path, config: w0c.FishConfig) -> dict[str, Any]:
        fish_runs.append(todo)
        results = []
        for item in todo:
            calm = _calm_hz(item["ref_wav"])
            if item["role"] == "ref":
                factor, seconds = REF_FACTORS[item["ref_kind"]][item["seed"]], 5.0
            else:
                factor = {"expressive": 1.25, "soft": 0.8, "neutral": 1.0}[item["kind"]]
                seconds = 5.0 if item["kind"] == "soft" else 2.0  # the soft line runs past its 4 s window
            hz = scorer.alloc(calm * factor, item["plain_text"])
            Path(item["out_wav"]).parent.mkdir(parents=True, exist_ok=True)
            sf.write(item["out_wav"], np.pad(_tone(seconds, 0.1, 44100, hz), 4410), 44100, subtype="PCM_16")
            results.append({"id": item["id"], "out_wav": item["out_wav"], "sample_rate": 44100, "seconds": seconds,
                            "error": None, "elapsed_s": 0.5, "frames": 100, "truncated": False})
        return {"items": results, "vram": {"max_memory_allocated": 11 * 2 ** 30, "max_memory_reserved": 12 * 2 ** 30},
                "sample_rate": 44100, "load_s": 20.0, "max_seq_len": config.max_seq_len}

    fish = w0c.stage_fish(out, characters, scorer, cfg, runner=fish_runner)
    assert len(fish_runs) == 1 and len(fish_runs[0]) == len(items) and scorer.closed >= 1  # one model load
    assert fish["worker"]["takes"] == len(items) and fish["worker"]["vram"]["max_memory_allocated"] == 11 * 2 ** 30
    assert len(fish["ref_takes"]) == 12 and len(fish["direct"]) == len(direct)
    for take in fish["ref_takes"]:
        assert take["error"] is None and take["cer"] == 0.0 and take["cos_to_m7"] == pytest.approx(1.0)
        octave = take["seed"] == 1003
        assert (take["rejected"] == ["f0_guard"]) == octave, take
        assert (abs(take["f0_shift_vs_calm_st"]) > w0c.F0_GUARD_ST) == octave
        assert bool(take.get("picked")) == (take["seed"] == 1002)  # the strongest take inside the pitch guard
    for cid, picks in fish["refs"].items():
        assert set(picks) == {"expr_excited", "soft_whisper"}
        assert picks["expr_excited"]["delta_arousal_vs_calm"] > 0 > picks["soft_whisper"]["delta_arousal_vs_calm"]
        for name, pick in picks.items():
            info = sf.info(pick["wav"])
            assert info.samplerate == 24000 and info.subtype == "PCM_16" and abs(pick["f0_shift_vs_calm_st"]) < 5.5
            assert 5.5 < info.duration < 6.5  # 5 s of speech + the 1 s tail of a finished reference
            kind = name.split("_")[0]
            assert Path(pick["wav"]).with_suffix(".txt").read_text(encoding="utf-8").strip() == w0c.REF_TEXTS[kind]
    assert w0c.stage_fish(out, characters, scorer, cfg, runner=lambda *a: pytest.fail("redone")) == fish

    # --- ESpeech: one M7_calm line was already made by Wave 0B from the same reference
    first = characters[0]
    old_key = f"{w0b.line_id(first, first['lines'][0])}__M7_calm"
    old = w0b_dir / "espeech" / "M7_calm" / f"{old_key}.wav"
    old.parent.mkdir(parents=True)
    old_hz = scorer.alloc(_calm_hz(first["calm_ref"]["wav"]), first["lines"][0]["text_ru"])
    sf.write(str(old), np.pad(_tone(2.0, 0.1, 24000, old_hz), 4800), 24000, subtype="PCM_16")
    old.with_suffix(".take.json").write_text(json.dumps({"key": old_key, "error": None, "takes": 2,
                                                         "attempts_run": 2}), encoding="utf-8")
    old.with_suffix(".ref_id").write_text(w0c.ref_identity(first["calm_ref"]["wav"]), encoding="utf-8")

    f5_runs: list[dict[str, Any]] = []

    def f5_runner(job: dict[str, Any], work: Path) -> list[dict[str, Any]]:
        f5_runs.append(job)
        results = []
        for item in job["items"]:
            calm = _calm_hz(item.get("alt_ref_wav") or item["ref_wav"])
            factor = {"expr": 1.2, "soft": 0.85}[item["ref_name"].split("_")[0]] if item.get("ref_name") else 1.0
            hz = scorer.alloc(calm * factor, item["text"].replace("+", ""))
            sf.write(item["out_wav"], np.pad(_tone(2.0, 0.1, 24000, hz), 4800), 24000, subtype="PCM_16")
            result = {"key": item["key"], "error": None, "takes": 1, "attempts_run": 1}
            Path(item["out_wav"]).with_suffix(".take.json").write_text(json.dumps(result), encoding="utf-8")
            results.append(result)
        return results

    espeech = w0c.stage_espeech(out, characters, fish, scorer, cfg, device="cpu", reuse_dir=w0b_dir, runner=f5_runner)
    assert len(f5_runs) == 1 and f5_runs[0]["attempts"] == 3 and f5_runs[0]["rescue"] and f5_runs[0]["rescue_alt_ref"]
    sent = f5_runs[0]["items"]
    assert old_key not in {i["key"] for i in sent}  # reused, not synthesized again
    assert sum(i["arm"] == "M7_calm" for i in sent) == 7 - 1
    assert sum(i["arm"] == "Fish_bypass_ESpeech" for i in sent) == 5
    for item in sent:
        assert "+" in item["text"] and item["duration"] == 2.5 and item["window_s"] == 4.0
        if item["arm"] == "Fish_bypass_ESpeech":
            assert item["kind"] in ("expressive", "soft") and "refs_ru" in item["ref_wav"]
            assert item["ref_name"] == ("soft_whisper" if item["kind"] == "soft" else "expr_excited")
            assert item["alt_ref_wav"].endswith(".ru.wav") and not item["ref_fallback"]
            assert item["ref_text"] == w0c.REF_TEXTS[item["ref_name"].split("_")[0]]
        else:
            assert "alt_ref_wav" not in item and item["ref_wav"].endswith(".ru.wav")
    lines = espeech["lines"]
    assert len(lines) == 7 * 2 + 5 and len(espeech["direct_takes"]) == len(direct)
    by_key = {line["key"]: line for line in lines}
    assert by_key[old_key]["reused_w0b"] and by_key[old_key]["worker_takes"] == 2
    assert str(out) in by_key[old_key]["wav"]  # the final file is ours, Wave 0B's folder is not written to
    for line in lines:
        assert line["error"] is None and Path(line["wav"]).is_file() and "voice_print" not in line
        assert sf.info(line["wav"]).samplerate == 24000 and line["cer"] == 0.0, line
        assert line["stress_all_checked"] > 0 and line["stress_all_wrong"] == 0 and line["window_s"] == 4.0
        assert line["cos_to_m7"] == pytest.approx(1.0) and line["cos_to_centroid"] == pytest.approx(1.0)
        if line["arm"] == "M7_calm":
            assert line["ru_delta"] == pytest.approx(0.0) and line["f0_shift_vs_m7_st"] == pytest.approx(0.0)
            continue
        assert abs(line["f0_shift_vs_m7_st"]) < w0c.F0_GUARD_ST
        if line["kind"] == "expressive":
            assert line["ru_delta"] > 0 and line["f0_shift_vs_m7_st"] > 1.0 and line["retention"] > 0
        if line["kind"] == "soft":
            assert line["ru_delta"] < 0 and line["retention"] > 0  # softer, as the English line
        if line["arm"] == "Fish_direct_RU":
            assert line["direct_take"] in {t["key"] for t in espeech["direct_takes"]}
            assert line["direct_takes"] == (1 if line["kind"] == "neutral" else 2)
            native = sf.info(line["listen_wav"])
            assert native.samplerate == 44100 and native.duration == pytest.approx(line["seconds"], abs=0.05)
            assert line["overflows"] == (line["kind"] == "soft")
            if line["kind"] == "soft":
                assert line["overflow_s"] == pytest.approx(1.0, abs=0.1) and line["tag"] == "whisper"
        else:
            assert not line["overflows"] and 1.9 < line["seconds"] < 2.2 and not line["fell_back"]
    assert not [line for line in lines if line["arm"] == "Fish_bypass_ESpeech" and line["kind"] == "neutral"]
    assert w0c.stage_espeech(out, characters, fish, scorer, cfg, runner=lambda *a: pytest.fail("redone")) == espeech

    # --- listening pack
    rows = w0c.stage_listen(out, characters, fish, espeech, finisher=lambda audio, rate, lufs: (audio, None, 0.0))
    listen = out / "listen"
    index = (listen / "listen_index.md").read_text(encoding="utf-8")
    assert len(rows) == 7
    for row in rows:
        arms = [a for a in w0c.ARMS if not (a == "Fish_bypass_ESpeech" and row["kind"] == "neutral")]
        assert set(row["files"]) == {"orig_en", *arms, *(f"scene_{arm}" for arm in arms)}
        for name in row["files"].values():
            assert (listen / name).is_file() and name in index and sf.info(str(listen / name)).samplerate == 44100
        line = next(x for c in characters for x in c["lines"] if w0b.line_id(c, x) == row["line"])
        lead = min(line["start_s"], w0b.SCENE_PAD_S)
        voice = sf.info(str(listen / row["files"]["Fish_direct_RU"])).duration
        scene = sf.info(str(listen / row["files"]["scene_Fish_direct_RU"]))
        assert scene.duration == pytest.approx(lead + max(4.0, voice) + w0b.SCENE_PAD_S, abs=0.05)
        assert sf.info(str(listen / row["files"]["orig_en"])).duration == pytest.approx(4.0, abs=0.01)
    soft_row = next(r for r in rows if r["kind"] == "soft")
    assert "overflows" in soft_row["notes"]["Fish_direct_RU"] and "[whisper]" in soft_row["notes"]["Fish_direct_RU"]
    for character in characters:
        for name in ("m7_calm", "fish_expr_excited", "fish_soft_whisper"):
            assert (listen / "refs" / f"{character['id']}__{name}.wav").is_file()
            assert f"refs/{character['id']}__{name}.wav" in index
    for heading in ("## References", "## Demo Show", "### Expressive lines", "### Soft lines", "### Neutral lines"):
        assert heading in index
    assert index.index("### Expressive lines") < index.index("### Soft lines") < index.index("### Neutral lines")

    # --- report
    report = w0c.stage_report(out, characters, plan, fish, espeech)
    text = (out / "report_0c_fish.json").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text and "voice_print" not in text

    def reject(constant: str) -> None:
        raise AssertionError(constant)

    assert json.loads(text, parse_constant=reject) == report
    assert set(report["tables"]) == {"demo", "all"} and report["tables"]["demo"]["title"] == "Demo Show"
    expressive = report["tables"]["all"]["expressive"]
    assert set(expressive) == set(w0c.ARMS) and all(arm["lines"] == 4 for arm in expressive.values())
    assert expressive["M7_calm"]["delta_vs_m7"] == pytest.approx(0.0)
    assert expressive["Fish_bypass_ESpeech"]["delta_vs_m7"] > 0 and expressive["Fish_direct_RU"]["delta_vs_m7"] > 0
    assert 1.0 < expressive["Fish_bypass_ESpeech"]["max_abs_f0_shift_st"] < w0c.F0_GUARD_ST
    soft = report["tables"]["all"]["soft"]
    assert soft["Fish_direct_RU"]["overflowing"] == 1 and soft["Fish_bypass_ESpeech"]["overflowing"] == 0
    assert soft["Fish_bypass_ESpeech"]["lines"] == 1 and soft["Fish_bypass_ESpeech"]["delta_vs_m7"] < 0
    assert set(report["tables"]["all"]["neutral"]) == {"M7_calm", "Fish_direct_RU"}
    assert report["checks"]["Fish_bypass_ESpeech"] == {
        "more_aroused_than_m7": True, "pitch_within_guard": True, "cer_ok": True, "stress_ok": True,
        "same_voice": True, "fits_timing": True, "no_fallback": True}
    assert len(report["ref_takes"]) == 12 and len(report["ref_picks"]) == 4 and len(report["characters"]) == 2
    markdown = (out / "report_0c_fish.md").read_text(encoding="utf-8")
    for heading in ("## 1. Characters and lines", "## 2. S2-Pro references", "## 3. The arms", "### Demo Show",
                    "### All shows", "Expressive lines:", "Soft lines:", "Neutral lines:", "## 4. Every line",
                    "## 5. S2-Pro direct takes", "## 6. Readings", "rejected: f0_guard", "PICKED", "11.0 GB",
                    *w0c.ARMS):
        assert heading in markdown, heading

    # the source episode, its references and Wave 0B's folder were never written to
    assert source_before == {p: p.stat().st_mtime_ns for p in source_before}


def test_bypass_falls_back_to_the_calm_reference_without_a_pick() -> None:
    character = {"id": "c", "calm_ref": {"wav": "/calm.ru.wav", "text": "Спокойно.", "source": "production"}}
    cfg = w0c.FishConfig()
    line = {"kind": "expressive", "valence": 0.5}
    assert w0c.bypass_reference(character, line, {"refs": {"c": {"expr_excited": None}}}, cfg) == {
        "wav": "/calm.ru.wav", "text": "Спокойно.", "source": "production", "ref_fallback": True}
    other = {"refs": {"c": {"expr_excited": None, "expr_angry": {"wav": "/a.wav", "text": "Т.", "take": "t1"}}}}
    assert w0c.bypass_reference(character, line, other, cfg)["ref_name"] == "expr_angry"  # another tag of the kind
    assert w0c.bypass_reference(character, {"kind": "soft"}, other, cfg)["ref_fallback"] is True
    with pytest.raises(ValueError, match="no calm Russian reference"):
        w0c.calm_reference({"id": "c", "m7_ref": {"exists": False}})
    assert w0c.calm_reference({"id": "c", "m7_ref": {"exists": False}},
                              {"calm_default": {"wav": "/x.wav", "text": "Т."}})["source"] == "calm_default"


def test_stage_fish_fails_when_every_take_failed(tmp_path: Path) -> None:
    character = {"id": "c", "lines": [], "calm_ref": {"wav": str(tmp_path / "c.ru.wav"), "text": "Т."}}

    def runner(todo: list[dict[str, Any]], work: Path, cfg: w0c.FishConfig) -> dict[str, Any]:
        return {"items": [{"id": i["id"], "error": "OutOfMemoryError: CUDA"} for i in todo], "vram": {}}

    with pytest.raises(RuntimeError, match="all 6 S2-Pro takes failed.*OutOfMemoryError"):
        w0c.stage_fish(tmp_path / "out", [character], PitchScorer(), w0c.FishConfig(), runner=runner)
    assert not (tmp_path / "out" / "fish.json").exists()


# --- report pieces and the CLI ----------------------------------------------------------------------------------------
def _line(arm: str, ru_delta: float, **extra: Any) -> dict[str, Any]:
    return {"arm": arm, "error": None, "en_delta": 0.3, "ru_delta": ru_delta, "arousal": 0.5 + ru_delta, "cer": 0.01,
            "cos_to_centroid": 0.6, "cos_to_m7": 0.8, "stress_checked": 1, "stress_wrong": 0, "stress_unaligned": 0,
            "stress_all_checked": 5, "stress_all_wrong": 0, "stress_all_unaligned": 0, "retry_flags": [],
            "audio_flags": [], "rescued": False, "fell_back": False, "f0_shift_vs_m7_st": 2.0, "overflows": False,
            "overflow_s": 0.0, "fill_ratio": 0.8, "emo": {"angry": 0.2}, **extra}


def test_summarize_arms_and_checks() -> None:
    lines = [_line("M7_calm", 0.0, f0_shift_vs_m7_st=0.0), _line("M7_calm", 0.0, f0_shift_vs_m7_st=0.0),
             _line("Fish_bypass_ESpeech", 0.12), _line("Fish_bypass_ESpeech", 0.06, f0_shift_vs_m7_st=-4.0),
             _line("Fish_direct_RU", 0.2, f0_shift_vs_m7_st=7.0, stress_all_wrong=2, overflows=True, overflow_s=0.8,
                   no_clean_take=True),
             {"arm": "Fish_direct_RU", "error": "no S2-Pro take"}]
    arms = w0c.summarize_arms(lines)
    assert arms["Fish_bypass_ESpeech"]["retention"] == pytest.approx(0.3) and arms["M7_calm"]["retention"] == 0.0
    assert arms["Fish_bypass_ESpeech"]["max_abs_f0_shift_st"] == 4.0
    assert arms["Fish_bypass_ESpeech"]["f0_shift_vs_m7_st"] == pytest.approx(-1.0)
    assert arms["Fish_direct_RU"]["lines"] == 2 and arms["Fish_direct_RU"]["errors"] == 1
    assert arms["Fish_direct_RU"]["overflowing"] == 1 and arms["Fish_direct_RU"]["no_clean_take"] == 1
    assert all(w0c.arm_checks(arms, "Fish_bypass_ESpeech").values())
    direct = w0c.arm_checks(arms, "Fish_direct_RU")
    assert direct["more_aroused_than_m7"] and not direct["pitch_within_guard"] and not direct["stress_ok"]
    assert not direct["fits_timing"] and direct["same_voice"]
    assert set(w0c.arm_checks({}, "Fish_direct_RU").values()) == {None}


def _write_selection(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    show = _episode(tmp_path)
    selection = w0b.stage_select(tmp_path / "w0b", [show], FakeScorer(), prepare=_prepare)
    return tmp_path / "w0b" / "selection.json", selection


def test_dry_run_reads_only_and_names_what_is_missing(tmp_path: Path) -> None:
    path, selection = _write_selection(tmp_path)
    ids = [c["id"] for c in selection["characters"]]
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    cfg = w0c.FishConfig(repo=tmp_path / "no-fish")
    lines = w0c.dry_run(path, [*ids, "ghost"], tmp_path / "out", cfg)
    assert not (tmp_path / "out").exists() and before == {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")
                                                          if p.is_file()}
    text = "\n".join(lines)
    assert "MISSING: S2-Pro codec" in text and "MISSING: Fish Speech python" in text
    assert "MISSING: character ghost" in text and sum(line.startswith(f"ok: {i}") for i in ids for line in lines) == 2
    assert "S2-Pro 12 reference takes + 10 direct takes = 22 items in one model load" in text
    assert "stage file fish.json: to do" in text
    assert w0c.dry_run(tmp_path / "nope.json", ids, tmp_path / "out", cfg)[-1].startswith("MISSING: selection")
    more = w0c.dry_run(path, ids, tmp_path / "out", w0c.FishConfig(repo=tmp_path / "no-fish",
                                                                   expr_tags=("excited", "angry")))
    assert "S2-Pro 18 reference takes" in "\n".join(more)


def test_cli_dry_run_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path, selection = _write_selection(tmp_path)
    fish = tmp_path / "fish"
    (fish / "fish_speech").mkdir(parents=True)
    (fish / ".venv" / "bin").mkdir(parents=True)
    (fish / ".venv" / "bin" / "python").write_text("", encoding="utf-8")
    (fish / "checkpoints" / "s2-pro").mkdir(parents=True)
    args = ["--dry-run", "--selection", str(path), "--out-dir", str(tmp_path / "out"), "--fish-repo", str(fish),
            "--characters", *[c["id"] for c in selection["characters"]]]
    assert w0c.main(args) == 1  # the checkpoint is not there yet
    assert "MISSING: S2-Pro codec" in capsys.readouterr().out
    for name in ("config.json", "codec.pth"):
        (fish / "checkpoints" / "s2-pro" / name).write_text("", encoding="utf-8")
    code = w0c.main(args)
    printed = capsys.readouterr().out
    assert code == (0 if (REPO / "f5_env" / "bin" / "python").exists() else 1)
    assert "MISSING: S2-Pro" not in printed and "plan: 2 characters" in printed
    with pytest.raises(ValueError, match="not a Fish tag"):
        w0c.main([*args, "--expr-tags", "[excited]"])
    assert not (tmp_path / "out").exists()
