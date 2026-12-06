"""stt.voice_audit: voice categories, line-to-voice cosine, gender mismatch, hidden own-voice errors, mixed clusters
and the gender_by_voice diagnosis, on synthetic episodes with a fake embedder (CPU only, no models)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from stt import voice_audit
from stt.acoustic import cues_fingerprint
from stt.voice_audit import (audit_episode, audit_episodes, canonical_teratts_reason, classify_cue_voice,
                             classify_flip, cosine_stats, crowd_counts, gender_mismatch, load_gender_scorer,
                             load_own_voice, mixed_candidates, original_reference, render_markdown, safe_p_female,
                             summarize_rows, voice_gender)

RATE = 16_000
FREQS = (500.0, 800.0, 1000.0, 2000.0, 5000.0)  # "voices": 500 / 800 Hz male, 1000 / 2000 Hz female, 5000 Hz a channel
GENDER_W = np.array([-8.0, -8.0, 8.0, 8.0, 0.0])
BOB, MAN, ANN, EVE, CHANNEL = FREQS


def tone(seconds: float, mix: dict[float, float]) -> np.ndarray:
    t = np.arange(int(round(seconds * RATE))) / RATE
    return sum(amp * np.sin(2 * np.pi * freq * t) for freq, amp in mix.items()).astype(np.float32) * 0.2


class FakeEmbedder:
    """A print is the strength of each known frequency in the audio."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        self.calls += 1
        x = np.asarray(audio, dtype=np.float64)
        t = np.arange(len(x)) / RATE
        return np.array([abs(np.sum(x * np.exp(-2j * np.pi * f * t))) for f in FREQS]) / max(1, len(x))


def gender_scorer(prints: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(np.asarray(prints, dtype=np.float64) @ GENDER_W)))


def _save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _wav(path: Path, audio: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, RATE, subtype="PCM_16")
    return str(path)


class Episode:
    """A synthetic episode folder: every cue is a tone mix placed on the timeline."""

    def __init__(self, root: Path) -> None:
        self.dir = root / "Show" / "Ep 01"
        self.refs = root / "Show" / "Show.references"
        self.dir.mkdir(parents=True)
        self.refs.mkdir(parents=True)
        self.cues: list[dict[str, Any]] = []
        self.words: list[dict[str, Any]] = []
        self.pieces: list[tuple[float, np.ndarray]] = []
        self.cards: list[dict[str, Any]] = []
        self.report: dict[str, dict[str, Any]] = {}
        self.clock = 1.0

    def card(self, sid: str, name: str | None, gender: str, **extra: Any) -> None:
        self.cards.append({"id": sid, "name": name, "gender": gender, **extra})

    def bank(self, name: str, freq: float, ru_freq: float | None = None, original: bool = True) -> str:
        """A bank voice: the Russian sample (another tone) and, unless ``original`` is off, the original clip."""
        if original:
            _wav(self.refs / f"{name}.wav", tone(8.0, {freq: 1.0}))
        return _wav(self.refs / f"{name}.ru.wav", tone(4.0, {ru_freq or MAN: 1.0})) + "#abc123"

    def own(self, sid: str, freq: float, status: str = "built", **entry: Any) -> str:
        self.report[sid] = {"status": status, "reason": None, "dropped_voice_s": 0.0, "total_speech_s": 20.0,
                            **entry}
        if status != "built":
            return ""
        _wav(self.dir / "own_voice" / f"{sid}.wav", tone(7.0, {freq: 1.0}))
        return _wav(self.dir / "own_voice" / f"{sid}.ru.wav", tone(4.0, {MAN: 1.0})) + "#def456"

    def cue(self, speaker: str, mix: dict[float, float], voice: str, gender: str = "male", seconds: float = 2.0,
            at: float | None = None, **extra: Any) -> dict[str, Any]:
        start = self.clock if at is None else at
        self.clock = start + seconds + 1.0
        self.pieces.append((start, tone(seconds, mix)))
        index = len(self.cues) + 1
        cue = {"index": index, "source_index": index + 100, "start": int(round(start * 1000)),
               "end": int(round((start + seconds) * 1000)), "duration": int(round(seconds * 1000)),
               "text": ["Реплика."], "text_en": ["A line."], "gender": gender, "speaker": speaker,
               "speaker_name": speaker, "overlap": False, "ocr": False, "voice": voice, **extra}
        self.cues.append(cue)
        step = 0.5
        for k in range(int(seconds / step)):
            self.words.append({"text": "abcdefgh", "start": round(start + k * step, 3),
                               "end": round(start + (k + 1) * step, 3), "speaker": speaker})
        return cue

    def source_cues(self) -> list[dict[str, Any]]:
        """``subs.en.json``: the lines before the dub renumbered them (their number is the dub's ``source_index``)."""
        return [{**{k: v for k, v in cue.items() if k not in ("voice", "voice_assignment", "source_index")},
                 "index": cue.get("source_index", cue["index"])} for cue in self.cues if "speaker" in cue]

    def write(self, crowd: list[dict[str, Any]] | None = None, standins: dict[str, Any] | None = None,
              acoustic: dict[str, Any] | None = None, offset: float = 0.0, report_sha1: str | None = None,
              subs: bool = True) -> Path:
        """``offset``: ``audio.wav`` starts this many seconds into the media (``source.json``); the cues keep their
        media times. ``report_sha1``: another fingerprint than the subtitles' in ``own_voice/report.json``."""
        total = max(start + len(piece) / RATE for start, piece in self.pieces) + 1.0 - offset
        audio = np.zeros(int(total * RATE), dtype=np.float32)
        for start, piece in self.pieces:
            first = int(round((start - offset) * RATE))
            audio[first:first + len(piece)] = piece
        _wav(self.dir / "audio.wav", audio)
        _save(self.dir / "dub.ru.f5.json", self.cues)
        _save(self.dir / "speakers.json", self.cards)
        _save(self.dir / "words.json", self.words)
        _save(self.dir / "source.json", {"media": "x.mkv", "start": offset})
        fingerprint = cues_fingerprint(self.source_cues())
        if subs:
            _save(self.dir / "subs.en.json", self.source_cues())
        if self.report:
            _save(self.dir / "own_voice" / "report.json", {"cues_sha1": report_sha1 or fingerprint,
                                                           "speakers": self.report})
        if crowd is not None:
            _save(self.dir / "crowd.f5.json", crowd)
        if standins is not None:
            _save(self.refs / "standins.json", standins)
        if acoustic is not None:
            _save(self.dir / "acoustic.json", {"cues_sha1": fingerprint, **acoustic})
        return self.dir


def run(episode_dir: Path, tmp_path: Path, **options: Any) -> dict[str, Any]:
    options.setdefault("embedder", FakeEmbedder())
    return audit_episode(episode_dir, cache_dir=tmp_path / "cache", gender_scorer=gender_scorer, **options)


def _files(folder: Path) -> dict[str, tuple[int, int]]:
    return {str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(folder.rglob("*")) if p.is_file()}


# ---------------------------------------------------------------------------------------------------------------------
# categories


def test_legacy_voice_paths_give_the_category() -> None:
    def kind(voice: str) -> tuple[str, str, bool]:
        got = classify_cue_voice({"voice": voice, "speaker": "S01"})
        return got["category"], got["assignment_kind"], got["is_teratts"]

    assert kind("/s/Show.references/Bob.ru.wav#1a2b") == ("bank", "bank", False)
    assert kind("/s/ep/own_voice/S04.ru.wav#1a2b") == ("own", "own", False)
    assert kind("C:\\s\\ep\\own_voice\\S04@1.ru.wav") == ("subcluster", "subcluster", False)
    assert kind("/s/espeech_donors/f_03.wav") == ("donor_twin", "donor_twin", False)
    assert kind("ref:/anywhere/voice.wav") == ("donor_twin", "donor_twin", False)
    assert kind("/s/fallback_voices/fallback_male_vosk56.wav") == ("generic", "generic", False)
    assert classify_cue_voice({"voice": "/s/ep/own_voice/S04@1.ru.wav#9"})["source_id"] == "S04@1"


def test_legacy_teratts_reasons_follow_the_documented_order() -> None:
    cards = {"S1": {"id": "S1", "name": "Kim", "gender": "female", "person_id": "P006"},
             "S2": {"id": "S2", "name": None, "gender": "unknown"},
             "S3": {"id": "S3", "name": None, "gender": "male"},
             "S4": {"id": "S4", "name": "Guide", "gender": "male"},
             "S5": {"id": "S5", "name": "Joe", "gender": "male"}}
    own = {"S3": {"status": "skipped", "reason": "mixed voices: two voices of 8.5 and 6.7 s"},
           "S4": {"status": "skipped", "reason": "only 0.9 s of clean speech"},
           "S5": {"status": "skipped", "reason": "something else"}}
    standins = {"Kim": {"voice": "teratts:ru_f2", "gender": "female", "person_id": "P006"}}

    def reason(speaker: str, **marks: Any) -> str:
        got = classify_cue_voice({"voice": "teratts:ru_m5", "speaker": speaker, **marks}, cards, own, standins)
        assert got["is_teratts"] and got["assignment_kind"] == "teratts"
        return got["reason"]

    assert reason("S3", gender_changed=True, gender_by_voice={"p_female": 0.9}) == "gender_changed"
    assert reason("S3", gender_by_voice={"p_female": 0.9}, fill=True) == "gender_by_voice"
    assert reason("S3", fill=True) == "neutral"
    assert reason("S3", on_screen=True) == "neutral"
    assert reason("S3") == "mixed_cluster"
    assert reason("S4") == "short_or_noisy"
    assert reason("S5") == "own_voice_skipped"
    assert reason("S2") == "unknown_gender"
    assert reason("S1") == "standin_pool"
    assert reason("S9") == "generic_teratts"
    kim = {"voice": "teratts:ru_f2", "speaker": "S1"}
    # every TeraTTS line is of the category "teratts": the reason tells a stand-in from a neutral line
    assert classify_cue_voice(kim, cards, own, standins)["category"] == "teratts"
    assert classify_cue_voice({**kim, "fill": True}, cards, own, standins)["category"] == "teratts"
    # without a standins file a named speaker on TeraTTS is a stand-in unless the pool says otherwise
    assert classify_cue_voice(kim, cards)["reason"] == "standin_pool"
    assert classify_cue_voice(kim, cards, standin_pool=["teratts:ru_m1"])["reason"] == "generic_teratts"
    assert classify_cue_voice(kim, cards, standin_pool=["teratts:ru_f2"])["reason"] == "standin_pool"


def test_voice_assignment_is_read_directly() -> None:
    cue = {"voice": "/s/ep/own_voice/S04@1.ru.wav", "speaker": "S04",
           "voice_assignment": {"kind": "reassign", "source_id": "S02", "reason": "known_hero"}}
    assert classify_cue_voice(cue) == {"category": "reassign", "is_teratts": False, "assignment_kind": "reassign",
                                       "reason": "known_hero", "source_id": "S02"}
    neutral = classify_cue_voice({"voice": "teratts:ru_m5",
                                  "voice_assignment": {"kind": "neutral", "reason": "neutral"}})
    assert (neutral["category"], neutral["assignment_kind"], neutral["is_teratts"]) == ("teratts", "neutral", True)
    for kind in ("generic", "manual", "standin", "neutral", "host", "bank"):  # whatever the kind says: TeraTTS
        got = classify_cue_voice({"voice": "teratts:ru_m5", "voice_assignment": {"kind": kind, "reason": "x"}})
        assert (got["category"], got["assignment_kind"]) == ("teratts", kind)
    host = classify_cue_voice({"voice": "/s/r/Jeff.ru.wav", "voice_assignment": {"kind": "host", "reason": "host_voice"}})
    assert host["category"] == "host"
    f5_neutral = classify_cue_voice({"voice": "/s/fallback_voices/fallback_male_vosk56.wav",
                                     "voice_assignment": {"kind": "neutral", "reason": "fill_neutral"}})
    assert f5_neutral["category"] == "neutral"
    odd = classify_cue_voice({"voice": "teratts:ru_m5", "voice_assignment": {"kind": "brand_new", "reason": "x"}})
    assert (odd["category"], odd["assignment_kind"]) == ("teratts", "brand_new")
    assert classify_cue_voice({"voice": "/a/b.wav", "voice_assignment": {"kind": "brand_new"}})["category"] == "generic"


def test_crowd_counts() -> None:
    crowd = [{"crowd": False, "voices": ["teratts:ru_m5"]},
             {"crowd": True, "voices": ["/s/own_voice/S01.ru.wav", "teratts:ru_f2", "teratts:ru_m1"]}]
    assert crowd_counts(crowd) == {"groups": 2, "crowd_groups": 1, "voices": 4, "teratts_voices": 3}
    assert crowd_counts(None) == {"groups": 0, "crowd_groups": 0, "voices": 0, "teratts_voices": 0}


def test_category_breakdown_of_an_episode(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.card("S02", "Ann", "female")
    ep.card("S03", None, "male")
    ep.card("S04", None, "unknown")
    ep.card("S05", "Kim", "female", person_id="P006")
    bob, ann = ep.bank("Bob", BOB), ep.own("S02", ANN)
    ep.own("S03", BOB, status="skipped", reason="mixed voices: two voices")
    ep.cue("S01", {BOB: 1}, bob)
    ep.cue("S02", {ANN: 1}, ann, "female")
    ep.cue("S02", {ANN: 1}, str(ep.dir / "own_voice" / "S02@1.ru.wav"), "female")
    ep.cue("S03", {BOB: 1}, "teratts:ru_m5")
    ep.cue("S04", {BOB: 1}, "teratts:ru_m5")
    ep.cue("S05", {ANN: 1}, "teratts:ru_f2", "female")
    ep.cue("S01", {ANN: 1}, "teratts:ru_f1", "female", gender_by_voice={"p_female": 0.95, "speaker_gender": "male"})
    ep.cue("S09", {BOB: 1}, "teratts:ru_m5", fill=True)
    ep.cue("S09", {BOB: 1}, "teratts:ru_m5")
    ep.cue("S01", {BOB: 1}, "ref:/nowhere/donor.wav")
    ep.cue("S01", {BOB: 1}, str(tmp_path / "Show" / "fallback_voices" / "fallback_male_vosk56.wav"))
    ep.cue("S02", {ANN: 1}, bob, "female", voice_assignment={"kind": "reassign", "source_id": "S01", "reason": "hero"})
    ep.cue("S02", {ANN: 1}, "teratts:ru_f2", "female", voice_assignment={"kind": "teratts", "reason": "mixed_cluster"})
    ep.cues.append({"index": 99, "start": 0, "end": 900, "text": [""], "voice": "teratts:ru_m5"})  # nothing to say
    folder = ep.write(crowd=[{"crowd": True, "voices": ["teratts:ru_m5", ann]}],
                      standins={"Kim": {"voice": "teratts:ru_f2", "gender": "female", "person_id": "P006"}})

    report = run(folder, tmp_path)
    assert (report["cues"], report["voiced_cues"]) == (14, 13)
    guard = {k: v["cues"] for k, v in report["categories"]["guardrail"].items()}
    assert guard == {"bank": 1, "own": 1, "subcluster": 1, "reassign": 1, "donor_twin": 1, "teratts": 7, "other": 1}
    assert report["categories"]["guardrail"]["teratts"]["share"] == pytest.approx(7 / 13, abs=1e-4)
    by_category = {k: v["cues"] for k, v in report["categories"]["by_category"].items()}
    assert by_category == {"bank": 1, "own": 1, "subcluster": 1, "teratts": 7, "donor_twin": 1, "generic": 1,
                           "reassign": 1}
    reasons = {k: v["cues"] for k, v in report["categories"]["teratts_by_reason"].items()}
    assert reasons == {"mixed_cluster": 2, "unknown_gender": 1, "gender_by_voice": 1, "gender_changed": 0,
                       "standin_pool": 1, "short_or_noisy": 0, "neutral": 1, "generic_teratts": 1, "other": 0}
    assert report["categories"]["by_reason"]["generic_teratts"]["cues"] == 1
    assert report["categories"]["by_kind"]["teratts"]["cues"] == 7
    assert report["crowd"] == {"groups": 1, "crowd_groups": 1, "voices": 2, "teratts_voices": 1}
    assert "| **total** |" in render_markdown({"episodes": [report], "totals": voice_audit.totals([report])})


# ---------------------------------------------------------------------------------------------------------------------
# cosine


def test_cosine_stats() -> None:
    stats = cosine_stats([0.9, 0.8, 0.7, 0.6, 0.4])
    assert stats == {"cosine_n": 5, "cosine_median": 0.7, "cosine_p10": 0.48, "cosine_below_045_share": 0.2}
    assert cosine_stats([])["cosine_median"] is None


def test_original_clip_is_preferred_to_the_russian_sample(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.card("S02", "Ann", "female")
    ep.card("S03", "Joe", "male")
    bob = ep.bank("Bob", BOB, ru_freq=EVE)  # the Russian sample sounds nothing like Bob
    ann = ep.own("S02", ANN)
    joe = ep.bank("Joe", MAN, ru_freq=MAN, original=False)  # no original clip beside the sample
    assert original_reference(ep.refs / "Bob.ru.wav") == (ep.refs / "Bob.wav", "original")
    assert original_reference(ep.refs / "Joe.ru.wav") == (ep.refs / "Joe.ru.wav", "ru_sample")
    assert original_reference(ep.refs / "Bob.wav") == (ep.refs / "Bob.wav", "self")
    for _ in range(4):
        ep.cue("S01", {BOB: 1}, bob)
    ep.cue("S01", {BOB: 1, ANN: 1}, bob)  # half another voice: cosine 0.707
    ep.cue("S01", {ANN: 1}, bob)  # another person: cosine 0
    ep.cue("S02", {ANN: 1}, ann, "female")
    ep.cue("S02", {ANN: 1}, ann, "female", seconds=9.0)  # embedded on 6 s
    ep.cue("S03", {MAN: 1}, joe)
    ep.cue("S01", {BOB: 1}, bob, seconds=0.3)  # too short for a print
    ep.cue("S01", {BOB: 1}, "teratts:ru_m5")  # no cloned voice to compare with
    report = run(ep.write(), tmp_path)

    bank = report["cosine"]["by_category"]["bank"]
    assert bank["cosine_n"] == 7
    assert bank["cosine_median"] == pytest.approx(1.0, abs=1e-3)
    assert bank["cosine_below_045_share"] == pytest.approx(1 / 7, abs=1e-3)
    own = report["cosine"]["by_category"]["own"]
    assert (own["cosine_n"], own["cosine_p10"]) == (2, pytest.approx(1.0, abs=1e-3))
    overall = report["cosine"]["overall"]
    assert overall["cosine_n"] == 9
    assert overall["cosine_p10"] == pytest.approx(float(np.percentile([1] * 7 + [0.7071, 0.0], 10)), abs=2e-3)
    assert report["cosine"]["centroid_sources"] == {"original": 8, "ru_sample": 1}
    assert report["prints"]["cue_prints"] == 10
    rows = {row["index"]: row for row in report["cues_detail"]}
    assert rows[5]["cos"] == pytest.approx(0.7071, abs=2e-3)
    assert rows[10]["cos"] is None and rows[11]["cos"] is None


# ---------------------------------------------------------------------------------------------------------------------
# gender


def test_voice_gender_and_mismatch_rules() -> None:
    card = {"gender": "male"}
    assert voice_gender({"voice": "teratts:ru_f1+ru_f2", "gender": "male"}, card) == "female"
    assert voice_gender({"voice": "teratts:ru_m5"}, None) == "male"
    assert voice_gender({"voice": "teratts:xx"}, card) is None
    assert voice_gender({"voice": "/s/fallback_voices/fallback_female_vosk49.wav", "gender": "male"}, card) == "female"
    assert voice_gender({"voice": "/s/r/Bob.ru.wav", "gender": "female"}, card) == "male"  # the speaker's own voice
    assert voice_gender({"voice": "/s/r/Bob.ru.wav", "gender": "female"}, {"gender": "unknown"}) == "female"
    assert voice_gender({"voice": "/s/r/Ann.ru.wav", "gender": "female", "gender_by_voice": {"p_female": 1}},
                        card) == "female"
    assert gender_mismatch(0.86, "male", 0.85) and not gender_mismatch(0.86, "male", 0.90)
    assert gender_mismatch(0.14, "female", 0.85) and not gender_mismatch(0.14, "female", 0.90)
    assert gender_mismatch(0.05, "female", 0.90) and not gender_mismatch(0.05, "male", 0.90)
    assert not gender_mismatch(None, "male", 0.85) and not gender_mismatch(0.99, None, 0.85)


def test_gender_mismatch_rate_at_both_thresholds(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.card("S02", "Ann", "female")
    bob, ann = ep.bank("Bob", BOB), ep.bank("Ann", ANN)
    for _ in range(5):
        ep.cue("S01", {BOB: 1}, bob)  # p(female) ~ 0
    ep.cue("S01", {ANN: 1}, bob)  # p ~ 1 on a male voice: both thresholds
    ep.cue("S01", {BOB: 0.72, ANN: 1}, bob, seconds=4.0)  # p ~ 0.86: only the 0.85 threshold
    ep.cue("S02", {ANN: 1}, ann, "female")
    ep.cue("S02", {BOB: 1}, ann, "female")  # p ~ 0 on a female voice: both
    ep.cue("S09", {ANN: 1}, "teratts:ru_m5", fill=True)  # a filled line: not in the non-neutral rate
    report = run(ep.write(), tmp_path)

    middle = next(row for row in report["cues_detail"] if row["index"] == 7)
    assert 0.85 < middle["p_female"] < 0.90
    scored = report["gender"]["non_neutral"]
    assert (scored["cues"], scored["seconds"]) == (9, 20.0)
    assert scored["confident_085"] == {"cues": 3, "seconds": 8.0, "share_cues": round(3 / 9, 4), "share_seconds": 0.4}
    assert scored["strict_090"] == {"cues": 2, "seconds": 4.0, "share_cues": round(2 / 9, 4), "share_seconds": 0.2}
    everything = report["gender"]["all_voiced"]
    assert (everything["cues"], everything["confident_085"]["cues"], everything["strict_090"]["cues"]) == (10, 4, 3)


# ---------------------------------------------------------------------------------------------------------------------
# hidden errors of built own voices


def test_built_own_voice_hiding_another_voice_is_flagged(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S02", "Ann", "female")
    ep.card("S03", "Joe", "male")
    ep.card("S04", "Sam", "male")
    ep.card("S05", "Max", "male")
    ann = ep.own("S02", ANN, dropped_voice_s=0.5, total_speech_s=30.0)  # two lines of a man inside
    joe = ep.own("S03", MAN, dropped_voice_s=6.5, total_speech_s=40.0)  # clean lines, but 6.5 s dropped
    sam = ep.own("S04", BOB, dropped_voice_s=1.0, total_speech_s=10.0)  # fine
    ep.own("S05", BOB, status="skipped", reason="only 0.4 s")  # not built: not checked
    ep.report["S03"]["spans_dropped"] = 7
    for _ in range(3):
        ep.cue("S02", {ANN: 1}, ann, "female")
    ep.cue("S02", {BOB: 1}, ann, "female")
    ep.cue("S02", {BOB: 1}, ann, "female", seconds=3.0)
    ep.cue("S02", {BOB: 1}, "teratts:ru_f2", "female")  # not the own voice: not counted
    for _ in range(2):
        ep.cue("S03", {MAN: 1}, joe)
        ep.cue("S04", {BOB: 1}, sam)
    ep.cue("S04", {ANN: 1}, sam)  # one far line is under the limit of two
    report = run(ep.write(), tmp_path)

    hidden = report["own_voice_hidden"]
    assert hidden["speakers_checked"] == 3
    flagged = {s["speaker"]: s for s in hidden["flagged"]}
    assert sorted(flagged) == ["S02", "S03"]
    assert flagged["S02"] == {"speaker": "S02", "name": "Ann", "gender": "female", "total_speech_s": 30.0,
                              "dropped_voice_s": 0.5, "dropped_share": round(0.5 / 30.0, 4), "spans_dropped": None, "voiced_cues": 5, "voiced_s": 11.0,
                              "low_cos_cues": 2, "low_cos_s": 5.0, "gender_mismatch_cues": 2,
                              "median_cos": pytest.approx(1.0, abs=1e-3), "p10_cos": pytest.approx(0.0, abs=1e-3)}
    assert (flagged["S03"]["dropped_voice_s"], flagged["S03"]["low_cos_cues"], flagged["S03"]["spans_dropped"]) \
        == (6.5, 0, 7)
    assert flagged["S03"]["dropped_share"] == 0.1625
    sam_row = next(s for s in hidden["speakers"] if s["speaker"] == "S04")
    assert (sam_row["low_cos_cues"], sam_row["gender_mismatch_cues"]) == (1, 1)


def test_own_voice_meta_without_a_report_counts_as_built(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S02", "Ann", "female")
    ann = ep.own("S02", ANN)
    ep.report.clear()
    _save(ep.dir / "own_voice" / "S02.json", {"version": 2, "ranges": [[1.0, 3.0]], "reason": None,
                                              "dropped_voice_s": 4.0, "total_speech_s": 12.0, "spans_dropped": 3})
    _save(ep.dir / "own_voice" / "S07.json", {"version": 2, "ranges": [], "reason": "mixed voices"})
    ep.cue("S02", {ANN: 1}, ann, "female")
    hidden = run(ep.write(), tmp_path)["own_voice_hidden"]
    assert [(s["speaker"], s["dropped_voice_s"], s["spans_dropped"]) for s in hidden["flagged"]] == [("S02", 4.0, 3)]


# ---------------------------------------------------------------------------------------------------------------------
# mixed clusters


def test_mixed_clusters_are_checked_in_the_phone_band(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.card("S03", None, "male")
    ep.card("S04", None, "unknown")
    ep.card("S07", "Max", "male")
    ep.card("S08", None, "unknown")
    bob = ep.bank("Bob", BOB)
    ep.own("S03", BOB, status="skipped", reason="mixed voices: two voices of 4.0 and 4.0 s")
    max_voice = ep.own("S07", MAN, dropped_voice_s=5.0)
    ep.cue("S01", {BOB: 1}, bob)
    for mix in ({BOB: 1}, {ANN: 1}, {BOB: 1}, {ANN: 1}):  # a man and a woman under one label
        ep.cue("S03", mix, "teratts:ru_m5")
    for mix in ({MAN: 1}, {MAN: 0.2, CHANNEL: 1}, {MAN: 1}, {MAN: 0.2, CHANNEL: 1}):  # one man, two microphones
        ep.cue("S04", mix, "teratts:ru_m5")
    for mix in ({MAN: 1}, {MAN: 1}, {MAN: 1}, {MAN: 0.9, EVE: 0.45}):  # a built voice with a slightly odd line
        ep.cue("S07", mix, max_voice)
    ep.cue("S08", {BOB: 1}, "teratts:ru_m5")  # one line: nothing to split
    folder = ep.write()

    assert run(folder, tmp_path)["mixed_clusters"] is None  # only on request
    mixed = run(folder, tmp_path, inband_audit=True)["mixed_clusters"]
    by_id = {s["speaker"]: s for s in mixed["speakers"]}
    assert {sid: s["category"] for sid, s in by_id.items()} == {"S03": "mixed_skipped", "S04": "unknown_gender",
                                                               "S07": "hidden_built", "S08": "unknown_gender"}
    two_people = by_id["S03"]
    assert (two_people["half_a_s"], two_people["half_b_s"], two_people["teratts_cues"], two_people["teratts_s"]) \
        == (4.0, 4.0, 4, 8.0)
    assert two_people["fullband_cos"] < 0.1 and two_people["inband_cos"] < 0.1
    assert two_people["passes_inband_055"] and two_people["should_split"]
    assert "opposite_gender_clean" in two_people["signals"] and "known_season_person" in two_people["signals"]
    assert two_people["split"] == "own_voice"

    one_man = by_id["S04"]  # far apart in the full band, the same voice in the phone band
    assert one_man["fullband_cos"] < 0.5 and one_man["inband_cos"] > 0.9
    assert not one_man["passes_inband_055"] and not one_man["should_split"]
    assert one_man["reason"] == "same voice in phone band"

    built = by_id["S07"]  # split_voices sees one voice: the unconstrained split still measures it
    assert built["split"] == "unconstrained" and built["inband_cos"] is not None
    assert (built["half_a_s"], built["half_b_s"], built["teratts_cues"]) == (6.0, 2.0, 0)
    assert not built["should_split"]
    assert by_id["S08"]["inband_cos"] is None and by_id["S08"]["reason"] == "too few clean spans to split"

    assert mixed["candidates"] == {"speakers": 4, "teratts_cues": 9, "teratts_s": 18.0}
    assert mixed["by_category"] == {"mixed_skipped": 1, "unknown_gender": 2, "hidden_built": 1}
    assert mixed["passes_inband_055"] == {"speakers": 1, "teratts_cues": 4, "teratts_s": 8.0}
    assert mixed["should_split"] == {"speakers": 1, "teratts_cues": 4, "teratts_s": 8.0}


# ---------------------------------------------------------------------------------------------------------------------
# gender_by_voice lines


def test_classify_flip_rules() -> None:
    def other(cos: float, scene: bool = False) -> dict[str, Any]:
        return {"cos": cos, "in_scene_90s": scene}

    assert classify_flip(0.6, [], 2.0) == "likely_false_flip_own_speaker"
    assert classify_flip(0.6, [other(0.5)], 2.0) == "likely_false_flip_own_speaker"
    assert classify_flip(0.6, [other(0.75), other(0.3)], 2.0) == "likely_known_hero_insert"
    assert classify_flip(None, [other(0.69, True), other(0.3)], 2.0) == "likely_known_hero_insert"  # scene bonus
    assert classify_flip(None, [other(0.69), other(0.3)], 2.0) == "uncertain_or_cameo"
    assert classify_flip(0.7, [other(0.75), other(0.70)], 2.0) == "uncertain_or_cameo"  # two people as likely
    assert classify_flip(0.7, [other(0.75), other(0.3)], 0.7) == "uncertain_or_cameo"  # too short to be sure
    assert classify_flip(None, [], 2.0) == "uncertain_or_cameo"


def test_gender_by_voice_lines_are_diagnosed(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.card("S02", "Ann", "female")
    ep.card("S03", "Eve", "female")
    ep.card("S04", "Joe", "male")
    bob, ann = ep.bank("Bob", BOB), ep.own("S02", ANN)
    flip = {"gender_by_voice": {"p_female": 0.95, "speaker_gender": "male"}}
    ep.cue("S01", {BOB: 1}, bob)
    ep.cue("S02", {ANN: 1}, ann, "female")
    ep.cue("S01", {BOB: 1}, "teratts:ru_f1", "female", **flip)  # Bob himself: a false flip
    ep.cue("S01", {ANN: 1}, "teratts:ru_f1", "female", **flip)  # Ann speaking inside Bob's line
    ep.cue("S01", {MAN: 1}, "teratts:ru_f1", "female", **flip)  # nobody we know
    ep.cue("S01", {ANN: 1}, "teratts:ru_f1", "female", seconds=0.6, **flip)  # Ann, but too short to be sure
    ep.cue("S01", {ANN: 1}, "teratts:ru_f1", "female", seconds=0.3, **flip)  # no print at all
    ep.cue("S04", {MAN: 1}, "teratts:ru_m5")
    for _ in range(2):  # Eve has no cloned voice: her print is taken from her lines, far from the flipped ones
        ep.cue("S03", {EVE: 1}, "teratts:ru_f2", "female", at=ep.clock + 150.0)
    hero_source = ep.cues[3]["source_index"]
    folder = ep.write(acoustic={"cues": {str(hero_source): {"tags": {
        "scream_cry": {"active": True, "status": "ok", "score": 0.9}}}}})
    audit = run(folder, tmp_path)["gender_by_voice"]

    items = {item["index"]: item for item in audit["cues"]}
    assert sorted(items) == [3, 4, 5, 6, 7]
    assert [items[i]["class"] for i in (3, 4, 5, 6, 7)] == [
        "likely_false_flip_own_speaker", "likely_known_hero_insert", "uncertain_or_cameo", "uncertain_or_cameo",
        "uncertain_or_cameo"]
    assert audit["by_class"] == {"likely_false_flip_own_speaker": 1, "likely_known_hero_insert": 1,
                                 "uncertain_or_cameo": 3}
    hero = items[4]
    assert hero["own_cos"] == pytest.approx(0.0, abs=1e-3) and hero["own_centroid_source"] == "voice"
    assert [(c["speaker"], c["name"], c["in_scene_90s"], c["centroid_source"]) for c in hero["candidates"]] == [
        ("S02", "Ann", True, "voice"), ("S03", "Eve", False, "episode")]
    assert hero["candidates"][0]["cos"] == pytest.approx(1.0, abs=1e-3)
    assert hero["acoustic_flags"] == ["scream_cry"] and items[3]["acoustic_flags"] == []
    assert (hero["speaker_gender"], hero["new_gender"], hero["p_female_pipeline"]) == ("male", "female", 0.95)
    assert hero["p_female"] > 0.9 and hero["text_en"] == "A line." and hero["text_ru"] == "Реплика."
    assert (hero["source_index"], hero["duration_s"], hero["end_ms"] - hero["start_ms"]) == (hero_source, 2.0, 2000)
    assert items[3]["own_cos"] == pytest.approx(1.0, abs=1e-3) and items[3]["p_female"] < 0.1
    assert items[7]["own_cos"] is None and items[7]["candidates"] == [] and items[7]["p_female"] is None
    assert all(c["speaker"] != "S04" for item in audit["cues"] for c in item["candidates"])  # a man is no candidate


# ---------------------------------------------------------------------------------------------------------------------
# cache and CLI


def test_cache_dir_keeps_the_episode_folder_untouched(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.card("S03", None, "unknown")
    bob = ep.bank("Bob", BOB)
    for mix in ({BOB: 1}, {ANN: 1}, {BOB: 1}, {ANN: 1}):
        ep.cue("S01", mix, bob)
        ep.cue("S03", mix, "teratts:ru_m5")
    folder = ep.write()
    before = (_files(folder), _files(ep.refs))

    first = FakeEmbedder()
    report = run(folder, tmp_path, embedder=first, inband_audit=True)
    assert (_files(folder), _files(ep.refs)) == before
    cached = list((tmp_path / "cache").rglob("*.npz"))
    assert [p.name for p in cached] == ["line_prints.audit.resnet293-ft.npz"]  # never the pipeline's own cache
    assert cached[0].parent.parent == tmp_path / "cache" and cached[0].parent.name.startswith("Ep_01.")
    assert report["prints"]["cache"] == str(cached[0].parent)

    second = FakeEmbedder()
    again = run(folder, tmp_path, embedder=second, inband_audit=True)
    assert (_files(folder), _files(ep.refs)) == before
    assert second.calls == first.calls - 8  # the eight line prints come from the cache
    assert again["cosine"] == report["cosine"]


def test_prints_go_to_the_episode_folder_without_a_cache_dir(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.cue("S01", {BOB: 1}, ep.bank("Bob", BOB))
    folder = ep.write()
    audit_episode(folder, embedder=FakeEmbedder(), gender_scorer=gender_scorer)
    assert (folder / "line_prints.audit.resnet293-ft.npz").is_file()


def test_episode_without_audio_still_reports_categories(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.cue("S01", {BOB: 1}, ep.bank("Bob", BOB))
    folder = ep.write()
    (folder / "audio.wav").unlink()
    report = run(folder, tmp_path, inband_audit=True)
    assert report["categories"]["guardrail"]["bank"]["cues"] == 1
    assert report["cosine"]["overall"]["cosine_n"] == 0 and report["mixed_clusters"] is None


def test_cli_writes_json_and_markdown_with_totals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  capsys: pytest.CaptureFixture[str]) -> None:
    folders = []
    for k in range(2):
        ep = Episode(tmp_path / f"season{k}")
        ep.card("S01", "Bob", "male")
        ep.card("S03", None, "unknown")
        bob = ep.bank("Bob", BOB)
        ep.cue("S01", {BOB: 1}, bob)
        ep.cue("S01", {ANN: 1}, bob)
        for mix in ({BOB: 1}, {ANN: 1}, {BOB: 1}, {ANN: 1}):
            ep.cue("S03", mix, "teratts:ru_m5")
        ep.cue("S01", {ANN: 1}, "teratts:ru_f1", "female", gender_by_voice={"p_female": 0.97, "speaker_gender": "male"})
        folders.append(ep.write())
    monkeypatch.setattr(voice_audit, "LazyEmbedder", lambda device="cuda": FakeEmbedder())
    monkeypatch.setattr(voice_audit, "load_gender_scorer", lambda path=None: gender_scorer)
    monkeypatch.setattr(voice_audit, "model_sha256", lambda: "test-weights")
    out, md = tmp_path / "out" / "report.json", tmp_path / "out" / "report.md"
    before = [_files(folder) for folder in folders]
    code = voice_audit.main([*map(str, folders), "--cache-dir", str(tmp_path / "cache"), "--device", "cpu",
                             "--inband-audit", "--out", str(out), "--markdown", str(md)])
    assert code == 0 and [_files(folder) for folder in folders] == before
    assert len(list((tmp_path / "cache").glob("Ep_01.*"))) == 2  # same folder name, two seasons: two caches

    report = json.loads(out.read_text(encoding="utf-8"))
    totals = report["totals"]
    assert (totals["episodes"], totals["voiced_cues"], len(report["episodes"])) == (2, 14, 2)
    assert totals["categories"]["guardrail"]["bank"]["cues"] == 4
    assert totals["categories"]["guardrail"]["teratts"]["cues"] == 10
    assert totals["cosine"]["overall"]["cosine_n"] == 4
    assert totals["cosine"]["overall"]["cosine_below_045_share"] == 0.5
    assert totals["gender"]["non_neutral"]["strict_090"]["cues"] == 6  # per episode: one bank line, two TeraTTS
    assert totals["mixed_clusters"]["candidates"] == {"speakers": 2, "teratts_cues": 8, "teratts_s": 16.0}
    assert totals["mixed_clusters"]["passes_inband_055"]["speakers"] == 2
    assert totals["gender_by_voice"]["cues"] == 2
    assert report["episodes"][0]["prints"]["model_sha256"] == "test-weights"
    text = md.read_text(encoding="utf-8")
    assert text == capsys.readouterr().out
    for heading in ("## Guardrail summary", "## TeraTTS lines by reason", "## Cosine by category",
                    "## Mixed / unknown speakers in the phone band", "## Lines whose gender was taken from the voice"):
        assert heading in text
    assert audit_episodes(folders, cache_dir=tmp_path / "cache", embedder=FakeEmbedder(),
                          gender_scorer=gender_scorer)["totals"]["voiced_cues"] == 14


# ---------------------------------------------------------------------------------------------------------------------
# old and new episodes are counted the same way


def test_canonical_teratts_reason() -> None:
    same = {"fill_neutral": "neutral", "on_screen_neutral": "neutral", "neutral": "neutral",
            "gender_changed_generic": "gender_changed", "gender_changed": "gender_changed",
            "gender_by_voice": "gender_by_voice", "standin_pool": "standin_pool",
            "speaker_voice_teratts": "standin_pool", "unknown_gender": "unknown_gender",
            "no_speaker_voice": "generic_teratts", "own_voice_disabled": "generic_teratts",
            "generic_teratts": "generic_teratts",
            "own_voice_failed:mixed voices: two voices of 8.5 and 6.7 s": "mixed_cluster",
            "own_voice_failed:the two takes do not agree": "mixed_cluster",
            "own_voice_failed:only 0.9 s of clean speech": "short_or_noisy",
            "own_voice_failed:no clean speech": "short_or_noisy",
            "own_voice_failed:no range long enough": "short_or_noisy",
            "own_voice_failed:has only 2 spans": "short_or_noisy",
            "own_voice_failed:separator crashed": "own_voice_skipped",
            "mixed_cluster": "mixed_cluster", "short_or_noisy": "short_or_noisy", "brand_new": "brand_new"}
    for raw, canonical in same.items():
        assert canonical_teratts_reason(raw) == canonical, raw
        assert canonical_teratts_reason("manual_speaker:" + raw) == canonical, raw
    assert canonical_teratts_reason(None) == ""


def test_legacy_and_new_lines_of_one_plan_are_counted_alike() -> None:
    """The same lines read with ``voice_assignment`` (as ``stt.dub.plan`` writes it) and without it (an old episode)
    land in the same categories and the same TeraTTS reasons."""
    from stt import dub

    cards = {"S1": {"id": "S1", "name": "Kim", "gender": "female", "person_id": "P006"},
             "S2": {"id": "S2", "name": None, "gender": "unknown"},
             "S3": {"id": "S3", "name": None, "gender": "male"},
             "S4": {"id": "S4", "name": None, "gender": "male"},
             "S5": {"id": "S5", "name": None, "gender": "male"},
             "S6": {"id": "S6", "name": "Bob", "gender": "male"},
             "S7": {"id": "S7", "name": None, "gender": "female"}}
    own = {"S3": {"status": "skipped", "reason": "mixed voices: two voices of 8.5 and 6.7 s"},
           "S4": {"status": "skipped", "reason": "only 0.9 s of clean speech"}}
    standins = {"Kim": {"voice": "teratts:ru_f2", "gender": "female", "person_id": "P006"}}
    meta = {"S1": {"kind": "standin", "source_id": "teratts:ru_f2", "reason": "standin_pool"},
            "S3": {"assigned": False, "reason": "own_voice_failed:" + own["S3"]["reason"]},
            "S4": {"assigned": False, "reason": "own_voice_failed:" + own["S4"]["reason"]},
            "S5": {"assigned": False, "reason": "own_voice_disabled"},
            "S6": {"kind": "bank", "source_id": "Bob", "reason": "voice_bank_ru"}}
    lines = [("S1", "female", {}), ("S2", "unknown", {}), ("S3", "male", {}), ("S4", "male", {}), ("S5", "male", {}),
             ("S6", "male", {}), ("S7", "female", {}),
             ("S6", "female", {"gender_by_voice": {"p_female": 0.97, "speaker_gender": "male"}}),
             ("S6", "female", {"gender_changed": True}), ("S3", "male", {"fill": True}),
             ("S1", "female", {"fill": True}), ("S6", "male", {"fill": True})]
    records = [{"index": i, "start": i * 3000, "end": i * 3000 + 2000, "text": ["Реплика."], "text_en": ["A line."],
                "gender": gender, "speaker": speaker, **marks} for i, (speaker, gender, marks) in enumerate(lines, 1)]
    voiced, skipped = dub.plan(records, {"male": "teratts:ru_m5", "female": "teratts:ru_f1", "unknown": "teratts:ru_m5"},
                               speaker_voices={"S1": "teratts:ru_f2", "S6": "/s/Show.references/Bob.ru.wav#1a2b3c"},
                               speaker_voice_meta=meta)
    assert len(voiced) == len(records) and not skipped
    assert all(isinstance(cue.get("voice_assignment"), dict) for cue in voiced)

    def rows(with_assignment: bool) -> list[dict[str, Any]]:
        out = []
        for cue in voiced:
            cue = cue if with_assignment else {k: v for k, v in cue.items() if k != "voice_assignment"}
            out.append({**classify_cue_voice(cue, cards, own, standins), "duration_s": 2.0, "cos": None,
                        "centroid_source": None, "p_female": None, "voice_gender": None, "neutral": False})
        return out

    new, old = rows(True), rows(False)
    assert [r["category"] for r in new] == [r["category"] for r in old]
    assert [r["is_teratts"] for r in new] == [r["is_teratts"] for r in old]
    assert [canonical_teratts_reason(r["reason"]) for r in new if r["is_teratts"]] \
        == [canonical_teratts_reason(r["reason"]) for r in old if r["is_teratts"]]
    summary_new, summary_old = summarize_rows(new)["categories"], summarize_rows(old)["categories"]
    assert summary_new["guardrail"] == summary_old["guardrail"]
    assert summary_new["by_category"] == summary_old["by_category"]
    assert summary_new["teratts_by_reason"] == summary_old["teratts_by_reason"]
    assert {k: v["cues"] for k, v in summary_new["teratts_by_reason"].items()} == {
        "mixed_cluster": 1, "unknown_gender": 1, "gender_by_voice": 1, "gender_changed": 1, "standin_pool": 1,
        "short_or_noisy": 1, "neutral": 3, "generic_teratts": 2, "other": 0}
    assert {k: v["cues"] for k, v in summary_new["guardrail"].items() if v["cues"]} == {"bank": 1, "teratts": 11}
    # the raw reasons stay in the rows and in by_reason
    assert "fill_neutral" in summary_new["by_reason"] and "neutral" in summary_old["by_reason"]
    assert any(str(r["reason"]).startswith("own_voice_failed:") for r in new)


def test_neutral_lines_follow_the_assignment_when_there_is_one(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    bob = ep.bank("Bob", BOB)
    ep.cue("S01", {BOB: 1}, bob)
    ep.cue("S01", {BOB: 1}, bob, fill=True)  # an old line: the mark decides
    ep.cue("S01", {BOB: 1}, bob, fill=True, voice_assignment={"kind": "bank", "reason": "speaker_voice"})
    ep.cue("S01", {BOB: 1}, "teratts:ru_m5", voice_assignment={"kind": "neutral", "reason": "fill_neutral"})
    rows = {row["index"]: row for row in run(ep.write(), tmp_path)["cues_detail"]}
    assert [rows[i]["neutral"] for i in (1, 2, 3, 4)] == [False, True, False, True]


# ---------------------------------------------------------------------------------------------------------------------
# cosine: cloned voices only, the clip the line really got


def test_cosine_counts_cloned_voices_only_and_skips_changed_clips(tmp_path: Path) -> None:
    from voiceover.engine_f5 import voice_id

    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.card("S02", "Ann", "female")
    ep.card("S03", "Joe", "male")
    bob = ep.bank("Bob", BOB)
    generic = _wav(tmp_path / "Show" / "fallback_voices" / "fallback_male_vosk56.wav", tone(4.0, {MAN: 1.0}))
    donor = _wav(tmp_path / "Show" / "espeech_donors" / "m_03.wav", tone(4.0, {BOB: 1.0}))
    fresh_wav = Path(_wav(ep.refs / "Ann.wav", tone(5.0, {ANN: 1.0})))
    fresh_wav.with_suffix(".txt").write_text("Привет.", encoding="utf-8")
    fresh = voice_id(fresh_wav)  # the hash of the clip and its transcript, as the dub writes it
    stale_wav = Path(_wav(ep.refs / "Joe.wav", tone(5.0, {MAN: 1.0})))
    stale_wav.with_suffix(".txt").write_text("Пока.", encoding="utf-8")
    stale = f"{stale_wav}#0123456789ab"  # the clip was made again after the line was voiced
    for _ in range(3):
        ep.cue("S01", {BOB: 1}, bob)
    ep.cue("S01", {BOB: 1}, generic)  # nobody's voice: cosine 0 that must not reach the summary
    ep.cue("S01", {BOB: 1}, generic, voice_assignment={"kind": "neutral", "reason": "fill_neutral"})
    ep.cue("S01", {BOB: 1}, donor)
    ep.cue("S02", {ANN: 1}, fresh, "female")
    ep.cue("S03", {MAN: 1}, stale)
    report = run(ep.write(), tmp_path)

    rows = {row["index"]: row for row in report["cues_detail"]}
    assert (rows[4]["category"], rows[4]["cos"]) == ("generic", pytest.approx(0.0, abs=1e-3))
    assert rows[5]["category"] == "neutral" and rows[5]["cos"] is not None
    assert (rows[6]["category"], rows[6]["source_id"], rows[6]["cos"]) == ("donor_twin", "m_03",
                                                                           pytest.approx(1.0, abs=1e-3))
    assert (rows[7]["cos"], rows[7]["centroid_source"]) == (pytest.approx(1.0, abs=1e-3), "self")
    assert (rows[8]["category"], rows[8]["cos"], rows[8]["centroid_source"]) == ("bank", None, "stale")
    cosine = report["cosine"]
    assert cosine["overall"] == {"cosine_n": 5, "cosine_median": pytest.approx(1.0, abs=1e-3),
                                 "cosine_p10": pytest.approx(1.0, abs=1e-3), "cosine_below_045_share": 0.0}
    assert sorted(cosine["by_category"]) == sorted(voice_audit.GUARDRAIL)
    assert {k: v["cosine_n"] for k, v in cosine["by_category"].items()} == {
        "bank": 4, "own": 0, "subcluster": 0, "reassign": 0, "donor_twin": 1}
    assert cosine["centroid_sources"] == {"original": 3, "self": 2, "stale": 1}
    assert "| donor_twin | 1 |" in render_markdown({"episodes": [report], "totals": voice_audit.totals([report])})


def test_voice_hash_check() -> None:
    assert voice_audit.voice_hash("/s/r/Bob.ru.wav#85c869c0a99b") == "85c869c0a99b"
    assert voice_audit.voice_hash("/s/r/Bob.ru.wav") is None
    assert voice_audit.voice_hash("/s/r/Take #2.wav") is None  # not a hash
    assert voice_audit.voice_hash("teratts:ru_m5#abcdef") is None
    assert not voice_audit.voice_is_stale("/nowhere/Bob.ru.wav#85c869c0a99b")  # no clip: nothing to compare


def test_stale_clip_without_a_transcript_cannot_be_told(tmp_path: Path) -> None:
    wav = Path(_wav(tmp_path / "Bob.wav", tone(2.0, {BOB: 1.0})))
    assert not voice_audit.voice_is_stale(f"{wav}#0123456789ab")  # the transcript is a part of the hash
    wav.with_suffix(".txt").write_text("Привет.", encoding="utf-8")
    assert voice_audit.voice_is_stale(f"{wav}#0123456789ab")
    assert voice_audit.VoiceCentroids(FakeEmbedder()).get(f"{wav}#0123456789ab") == (None, "stale")


def test_dotted_names_and_samples_without_an_original(tmp_path: Path) -> None:
    got = classify_cue_voice({"voice": "/s/Show.references/J.T. Thomas.ru.wav#1a2b3c", "speaker": "S01"})
    assert (got["category"], got["source_id"]) == ("bank", "J.T. Thomas")
    assert classify_cue_voice({"voice": "/s/ep/own_voice/S04@1.RU.WAV"})["source_id"] == "S04@1"
    assert classify_cue_voice({"voice": "/s/espeech_donors/Dr. Who.wav"})["source_id"] == "Dr. Who"
    assert classify_cue_voice({"voice": "/s/my_own_voice_notes/own_voice.wav"})["category"] == "bank"  # folders decide
    assert voice_audit.clip_stem("C:\\refs\\J.T. Thomas.ru.wav#1a") == "J.T. Thomas"

    ep = Episode(tmp_path)
    ep.card("S01", "J.T. Thomas", "male")
    ep.cue("S01", {BOB: 1}, ep.bank("J.T. Thomas", BOB, ru_freq=BOB, original=False))
    assert original_reference(ep.refs / "J.T. Thomas.ru.wav") == (ep.refs / "J.T. Thomas.ru.wav", "ru_sample")
    report = run(ep.write(), tmp_path)
    row = report["cues_detail"][0]
    assert (row["source_id"], row["centroid_source"], row["cos"]) == ("J.T. Thomas", "ru_sample",
                                                                      pytest.approx(1.0, abs=1e-3))
    assert report["cosine"]["centroid_sources"] == {"ru_sample": 1}


def test_voice_gender_of_reassigned_and_generic_lines(tmp_path: Path) -> None:
    cards = {"S01": {"gender": "male"}, "S02": {"gender": "female"}, "S03": {"gender": "unknown"}}
    line = {"voice": "/s/r/Ann.ru.wav", "gender": "male", "speaker": "S01"}
    # a reassigned line speaks with the voice of the speaker it was given to, not of its own speaker
    assert voice_gender(line, cards["S01"], speakers_by_id=cards, assignment_kind="reassign", source_id="S02") \
        == "female"
    assert voice_gender(line, cards["S01"], speakers_by_id=cards, assignment_kind="reassign", source_id="S03") == "male"
    assert voice_gender(line, cards["S01"], speakers_by_id=cards, assignment_kind="reassign", source_id=None) == "male"
    assert voice_gender(line, cards["S01"], assignment_kind="bank") == "male"
    # nobody's own voice: the file name, else the line's gender; never the speaker's card
    donor = {"voice": "/s/espeech_donors/f_03.wav", "gender": "male"}
    assert voice_gender(donor, cards["S01"], assignment_kind="donor_twin") == "female"
    assert voice_gender({"voice": "/s/espeech_donors/male-2.wav", "gender": "female"}, cards["S02"],
                        assignment_kind="donor_twin") == "male"
    assert voice_gender({"voice": "ref:/x/Kim.wav", "gender": "female"}, cards["S01"],
                        assignment_kind="donor_twin") == "female"
    assert voice_gender({"voice": "/s/x/neutral.wav", "gender": "female"}, cards["S01"],
                        assignment_kind="neutral") == "female"
    assert voice_gender({"voice": "/s/fallback_voices/fallback_female_vosk49.wav", "gender": "male"}, cards["S01"],
                        assignment_kind="generic") == "female"

    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.card("S02", "Ann", "female")
    ep.bank("Bob", BOB)
    ann = ep.bank("Ann", ANN)
    ep.cue("S01", {ANN: 1}, ann, "male", voice_assignment={"kind": "reassign", "source_id": "S02", "reason": "hero"})
    ep.cue("S01", {ANN: 1}, ann, "male")  # the same voice on an old line: taken for Bob's own, a mismatch
    report = run(ep.write(), tmp_path)
    assert [row["voice_gender"] for row in report["cues_detail"]] == ["female", "male"]
    assert report["gender"]["non_neutral"]["strict_090"]["cues"] == 1
    assert report["cosine"]["by_category"]["reassign"]["cosine_n"] == 1


# ---------------------------------------------------------------------------------------------------------------------
# own voices and mixed candidates


def test_normal_speakers_are_no_mixed_candidates() -> None:
    cards = {"S01": {"id": "S01", "name": "Bob", "gender": "male"},
             "S02": {"id": "S02", "name": "Ann", "gender": "female", "mixed_with": []},
             "S03": {"id": "S03", "name": "Joe", "gender": "male", "mixed_with": None},
             "S04": {"id": "S04", "name": "Kim", "gender": "female", "mixed_with": ["", "  "]},
             "S05": {"id": "S05", "name": "Max", "gender": "male", "mixed_with": ["unidentified contestants"]},
             "S06": {"id": "S06", "name": None, "gender": "unknown", "mixed_with": ["S01"]},
             "S07": {"id": "S07", "name": None},
             "S08": {"id": "S08", "name": "Sam", "gender": "male", "mixed_with": ["S01"]},
             "S09": {"id": "S09", "name": "Eve", "gender": "female"},
             "S10": {"id": "S10", "name": "Lee", "gender": "male"},
             "S11": {"id": "S11", "name": "Rob", "gender": "male", "mixed_with_previous": ["Kim"]},
             "S12": {"id": "S12", "name": "Liz", "gender": "female", "mixed_with": "Kim"}}
    own = {"S01": {"status": "built", "dropped_voice_s": 2.9},
           "S08": {"status": "skipped", "reason": "mixed voices: two voices of 4.0 and 4.0 s"},
           "S09": {"status": "built", "dropped_voice_s": 3.0},
           "S10": {"status": "skipped", "reason": "the halves do not agree"},
           "S02": {"status": "skipped", "reason": "only 0.4 s of clean speech"},
           "S03": {"status": "built", "dropped_voice_s": float("nan")}}
    assert mixed_candidates(cards, own) == {"S08": "mixed_skipped", "S10": "mixed_skipped",
                                            "S06": "unknown_gender", "S07": "unknown_gender",
                                            "S05": "llm_mixed", "S12": "llm_mixed", "S09": "hidden_built"}
    assert mixed_candidates({k: cards[k] for k in ("S01", "S02", "S03", "S04", "S11")}, {}) == {}


def test_stale_own_voice_files_are_not_used(tmp_path: Path) -> None:
    def episode(root: Path) -> Episode:
        ep = Episode(root)
        ep.card("S02", "Ann", "female", person_id="P002")
        ep.card("S03", "Joe", "male")
        ep.card("S04", "Sam", "male")
        ann = ep.own("S02", ANN, dropped_voice_s=5.0, person={"person_id": "P002", "name": "Ann"})
        ep.own("S03", MAN, status="skipped", reason="mixed voices: two voices", person={"name": "Joe"})
        ep.own("S04", BOB, dropped_voice_s=4.0, person={"name": "Somebody Else"})  # S04 was another person then
        ep.cue("S02", {ANN: 1}, ann, "female")
        ep.cue("S03", {MAN: 1}, "teratts:ru_m5")
        ep.cue("S04", {BOB: 1}, "teratts:ru_m5")
        return ep

    ep = episode(tmp_path / "fresh")
    folder = ep.write()
    cards = {c["id"]: c for c in ep.cards}
    fresh = load_own_voice(folder, cards, ep.source_cues())
    assert {sid: e["status"] for sid, e in fresh.items()} == {"S02": "built", "S03": "skipped"}  # S04: another person
    assert mixed_candidates(cards, fresh) == {"S03": "mixed_skipped", "S02": "hidden_built"}
    report = run(folder, tmp_path, standin_pool=[])  # no stand-ins in this show: a named speaker is not one
    assert [s["speaker"] for s in report["own_voice_hidden"]["speakers"]] == ["S02"]
    reasons = {row["speaker"]: row["reason"] for row in report["cues_detail"]}
    assert (reasons["S03"], reasons["S04"]) == ("mixed_cluster", "generic_teratts")

    # the report was made for other subtitles: its Sxx are other people
    old = episode(tmp_path / "old")
    folder = old.write(report_sha1="0123456789ab")
    assert load_own_voice(folder, cards, old.source_cues()) == {}
    report = run(folder, tmp_path, inband_audit=True, standin_pool=[])
    assert report["own_voice_hidden"]["speakers_checked"] == 0
    assert report["mixed_clusters"]["speakers"] == []
    assert {row["speaker"]: row["reason"] for row in report["cues_detail"]}["S03"] == "generic_teratts"

    # ... but a <sid>.json of the same person still counts, and one of another person does not
    _save(folder / "own_voice" / "S02.json", {"version": 2, "ranges": [[1.0, 3.0]], "reason": None,
                                              "dropped_voice_s": 4.0, "person": {"person_id": "P002"}})
    _save(folder / "own_voice" / "S03.json", {"version": 2, "ranges": [], "reason": "mixed voices",
                                              "person": {"name": "Not Joe"}})
    kept = load_own_voice(folder, cards, old.source_cues())
    assert {sid: (e["status"], e["dropped_voice_s"]) for sid, e in kept.items()} == {"S02": ("built", 4.0)}

    # without subs.en.json the fingerprint cannot be checked: the report is taken, the people still are
    legacy = episode(tmp_path / "legacy")
    folder = legacy.write(report_sha1="0123456789ab", subs=False)
    assert sorted(load_own_voice(folder, cards, None)) == ["S02", "S03"]


def test_mixed_cluster_audit_uses_clean_spans_and_ignores_broken_prints(tmp_path: Path) -> None:
    def episode(root: Path, shout: bool) -> tuple[Path, dict[str, Any]]:
        ep = Episode(root)
        ep.card("S01", "Bob", "male")
        ep.card("S03", None, "unknown")
        ep.card("S04", "Max", "male", mixed_with=["unidentified contestants"])  # the LLM saw someone else there
        ep.card("S05", None, "unknown")
        bob = ep.bank("Bob", BOB)
        ep.cue("S01", {BOB: 1}, bob)
        ep.cue("S03", {BOB: 0.0}, "teratts:ru_m5")  # silence: a zero print
        women = []
        for mix in ({BOB: 1}, {ANN: 1}, {BOB: 1}, {ANN: 1}):
            cue = ep.cue("S03", mix, "teratts:ru_m5")
            if ANN in mix:
                women.append(cue["source_index"])
        for mix in ({MAN: 1}, {EVE: 1}, {MAN: 1}, {EVE: 1}):
            ep.cue("S04", mix, "teratts:ru_m5")
        for mix in ({BOB: 1}, {ANN: 1}, {BOB: 1}, {ANN: 1}):  # S05 is half Bob too: no proof for S03
            ep.cue("S05", mix, "teratts:ru_m5")
        tags = {"tags": {"scream_cry": {"active": True, "status": "ok", "score": 0.9}}}
        folder = ep.write(acoustic={"cues": {str(i): tags for i in women}} if shout else None)
        mixed = run(folder, root, inband_audit=True)["mixed_clusters"]
        return folder, {s["speaker"]: s for s in mixed["speakers"]}

    _folder, clean = episode(tmp_path / "clean", shout=False)
    assert {sid: s["category"] for sid, s in clean.items()} == {"S03": "unknown_gender", "S04": "llm_mixed",
                                                                "S05": "unknown_gender"}
    two = clean["S03"]
    assert (two["half_a_s"], two["half_b_s"]) == (4.0, 4.0)  # the silent line is in neither half
    assert sorted(two["half_p_female"]) == [pytest.approx(0.0, abs=0.01), pytest.approx(1.0, abs=0.01)]
    assert two["clean_spans"] == [2, 2]
    assert "opposite_gender_clean" in two["signals"] and "known_season_person" in two["signals"]
    assert clean["S04"]["should_split"] and "llm_mixed_with" in clean["S04"]["signals"]
    # the other candidates are not "known people": only Bob (S01) is matched
    assert all(m is None or m[0] == "Bob" for s in clean.values() for m in s["known_matches"])

    _folder, shouted = episode(tmp_path / "shout", shout=True)
    two = shouted["S03"]
    assert sorted(two["clean_spans"]) == [0, 2]  # the women's lines are shouts: that half has no gender
    assert sorted(two["half_p_female"], key=lambda p: (p is None, p)) == [pytest.approx(0.0, abs=0.01), None]
    assert "opposite_gender_clean" not in two["signals"]


def test_long_spans_are_scored_on_six_seconds(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S04", None, "unknown")
    for _ in range(2):  # a man for six seconds with a loud woman 1.5 s before and after
        ep.cue("S04", {BOB: 1}, "teratts:ru_m5", seconds=9.0)
        start, _piece = ep.pieces[-1]
        ep.pieces[-1] = (start, np.concatenate([tone(1.5, {ANN: 3}), tone(6.0, {BOB: 1}), tone(1.5, {ANN: 3})]))
    for _ in range(2):
        ep.cue("S04", {ANN: 1}, "teratts:ru_m5", seconds=3.0)
    mixed = run(ep.write(), tmp_path, inband_audit=True)["mixed_clusters"]
    (speaker,) = mixed["speakers"]
    assert (speaker["half_a_s"], speaker["half_b_s"]) in ((18.0, 6.0), (6.0, 18.0))
    # on the whole nine seconds the long spans would be "female" (p ~ 0.9); on their middle six they are a man
    assert sorted(speaker["half_p_female"]) == [pytest.approx(0.0, abs=0.01), pytest.approx(1.0, abs=0.01)]


# ---------------------------------------------------------------------------------------------------------------------
# gender_by_voice lines: the rules


def test_classify_flip_needs_a_real_match_with_the_own_speaker() -> None:
    def other(cos: float, scene: bool = False) -> dict[str, Any]:
        return {"cos": cos, "in_scene_90s": scene}

    # unlike its own speaker: not "the speaker's own voice", with or without anybody else to compare with
    assert classify_flip(0.30, [], 2.0) == "uncertain_or_cameo"
    assert classify_flip(0.44, [other(0.10)], 2.0) == "uncertain_or_cameo"
    assert classify_flip(0.45, [], 2.0) == "likely_false_flip_own_speaker"
    assert classify_flip(0.45, [other(0.30)], 2.0) == "likely_false_flip_own_speaker"
    assert classify_flip(float("nan"), [], 2.0) == "uncertain_or_cameo"
    # too short for a print to mean anything
    assert classify_flip(0.9, [], 0.49) == "uncertain_or_cameo"
    assert classify_flip(0.9, [other(0.2)], 0.4) == "uncertain_or_cameo"
    assert classify_flip(0.9, [other(0.2)], 0.5) == "likely_false_flip_own_speaker"
    # the scene bonus puts a less similar candidate first; the most similar one still counts
    assert classify_flip(0.80, [other(0.69, True), other(0.72)], 2.0) == "uncertain_or_cameo"
    assert classify_flip(0.80, [other(0.72), other(0.69, True)], 2.0) == "uncertain_or_cameo"
    assert classify_flip(0.83, [other(0.69, True), other(0.72)], 2.0) == "likely_false_flip_own_speaker"
    assert classify_flip(0.80, [other(0.69, True), other(0.65)], 2.0) == "likely_false_flip_own_speaker"
    # the hero rule ranks by the score with the bonus, in any order of the list
    assert classify_flip(None, [other(0.30), other(0.69, True)], 2.0) == "likely_known_hero_insert"
    assert classify_flip(None, [other(float("nan")), other(0.75)], 2.0) == "likely_known_hero_insert"


def test_one_person_under_two_speaker_ids_is_one_candidate(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.card("S02", "Kamilla Karthigesu", "female")
    ep.card("S05", "kamilla karthigesu ", "female")  # the same person in a second cluster
    ep.card("S06", "Rick", "female", person_id="P009")
    ep.card("S07", "Ricky", "female", person_id="P009")  # the same person id under another spelling
    ep.card("S03", "Eve", "female")
    bob, kamilla = ep.bank("Bob", BOB), ep.bank("Kamilla", ANN)
    flip = {"gender_by_voice": {"p_female": 0.95, "speaker_gender": "male"}}
    ep.cue("S01", {BOB: 1}, bob)
    ep.cue("S02", {ANN: 1}, kamilla, "female")
    ep.cue("S01", {ANN: 1, MAN: 0.3}, "teratts:ru_f1", "female", **flip)
    for sid, mix in (("S05", {ANN: 1, MAN: 0.2}), ("S06", {ANN: 1, EVE: 0.6}), ("S07", {ANN: 1, EVE: 0.7}),
                     ("S03", {EVE: 1})):
        for _ in range(2):
            ep.cue(sid, mix, "teratts:ru_f2", "female")
    audit = run(ep.write(), tmp_path)["gender_by_voice"]
    (item,) = audit["cues"]
    names = [c["name"] for c in item["candidates"]]
    assert names == ["kamilla karthigesu ", "Rick"]  # the better cluster of each person, each person once
    assert [c["speaker"] for c in item["candidates"]] == ["S05", "S06"]
    assert item["candidates"][0]["cos"] > item["candidates"][1]["cos"]
    assert item["class"] == "likely_known_hero_insert"  # the second cluster of Kamilla is no rival of the first


def test_speaker_prints_come_from_the_episode_for_everyone(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.card("S02", "Ann", "female")
    ep.card("S03", "Eve", "female")
    bob, ann = ep.bank("Bob", BOB), ep.bank("Ann", ANN)  # studio clips: no channel tone
    flip = {"gender_by_voice": {"p_female": 0.95, "speaker_gender": "male"}}
    for _ in range(3):
        ep.cue("S01", {BOB: 1, CHANNEL: 1}, bob)  # in the episode everybody is heard through the same channel
    for _ in range(2):
        ep.cue("S02", {ANN: 1, CHANNEL: 1}, ann, "female", at=ep.clock + 300.0)  # far from the flipped line
    shouted = ep.cue("S02", {EVE: 1}, ann, "female")  # a distorted line: not a part of Ann's print
    ep.cue("S03", {EVE: 1}, "teratts:ru_f2", "female", at=ep.clock + 300.0)  # one line and no clip: no print
    ep.clock = 5.0
    ep.cue("S01", {BOB: 1, CHANNEL: 1}, "teratts:ru_f1", "female", at=20.0, **flip)
    ep.cue("S02", {ANN: 1, CHANNEL: 1}, "teratts:ru_f2", "female", at=24.0, fill=True)  # near, but a filled line
    ep.cue("S02", {ANN: 1, CHANNEL: 1}, "teratts:ru_m5", "male", at=28.0,
           gender_by_voice={"p_female": 0.05, "speaker_gender": "female"})  # near, but a flipped line
    tags = {"tags": {"scream_cry": {"active": True, "status": "ok", "score": 0.9}}}
    folder = ep.write(acoustic={"cues": {str(shouted["source_index"]): tags}})
    report = run(folder, tmp_path)
    item = next(i for i in report["gender_by_voice"]["cues"] if i["speaker"] == "S01")
    # against the studio clip the line would be 0.707 like Bob; against his lines of the episode it is him
    assert (item["own_cos"], item["own_centroid_source"]) == (pytest.approx(1.0, abs=1e-3), "episode")
    (ann_row,) = item["candidates"]
    assert (ann_row["speaker"], ann_row["centroid_source"]) == ("S02", "episode")
    assert ann_row["cos"] == pytest.approx(0.5, abs=1e-3)  # the channel alone; the shouted line did not move it
    assert ann_row["in_scene_90s"] is False  # her only near lines are a filled and a flipped one
    assert item["class"] == "likely_false_flip_own_speaker"
    shouted_row = next(r for r in report["cues_detail"] if r["index"] == shouted["index"])
    assert shouted_row["acoustic_flags"] == ["scream_cry"]


# ---------------------------------------------------------------------------------------------------------------------
# broken numbers, empty audio, offsets, the classifier


class PartlyBrokenEmbedder(FakeEmbedder):
    """NaN for audio where the 5 kHz tone is the loudest."""

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        vector = super().__call__(audio)
        return np.full_like(vector, np.nan) if vector.argmax() == len(FREQS) - 1 and vector.max() > 0 else vector


def test_broken_prints_and_gender_scores_never_reach_the_report(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.card("S03", None, "unknown")
    bob = ep.bank("Bob", BOB)
    for _ in range(4):
        ep.cue("S01", {BOB: 1}, bob)
    ep.cue("S01", {BOB: 0.0}, bob)  # silence: a zero print
    ep.cue("S01", {CHANNEL: 1}, bob)  # a NaN print
    for mix in ({BOB: 1}, {ANN: 1}, {CHANNEL: 1}, {BOB: 1}, {ANN: 1}):
        ep.cue("S03", mix, "teratts:ru_m5")
    folder = ep.write()

    def scorer(prints: np.ndarray) -> np.ndarray:
        scores = gender_scorer(prints)
        scores[0], scores[1], scores[2] = np.nan, 1.5, np.inf
        return scores

    report = audit_episode(folder, cache_dir=tmp_path / "cache", embedder=PartlyBrokenEmbedder(), gender_scorer=scorer,
                           inband_audit=True)
    text = json.dumps(report, ensure_ascii=False, allow_nan=False)  # strict JSON: no NaN, no Infinity
    assert "NaN" not in text and "Infinity" not in text
    assert (report["voiced_cues"], report["prints"]["cue_prints"]) == (11, 8)  # two lines of S01, one of S03: no print
    assert report["prints"]["gender_scored"] == 5
    rows = report["cues_detail"]
    assert [row["p_female"] for row in rows[:3]] == [None, None, None]
    assert all(row["p_female"] is None or 0.0 <= row["p_female"] <= 1.0 for row in rows)
    assert (rows[4]["cos"], rows[5]["cos"], rows[4]["p_female"], rows[5]["p_female"]) == (None, None, None, None)
    assert report["gender"]["all_voiced"]["cues"] == 5  # the denominator: validly scored lines only
    assert report["cosine"]["overall"]["cosine_n"] == 4
    (mixed,) = report["mixed_clusters"]["speakers"]
    assert (mixed["half_a_s"], mixed["half_b_s"]) == (4.0, 4.0)  # the NaN span is in neither half
    render_markdown({"episodes": [report], "totals": voice_audit.totals([report])})

    assert safe_p_female(lambda prints: np.array([0.5]), np.zeros((2, 5))) == [None, None]  # another length
    assert safe_p_female(lambda prints: np.array([0.0, 1.0, -0.01, np.nan]), np.zeros((4, 5))) == [0.0, 1.0, None,
                                                                                                    None]
    assert safe_p_female(None, np.zeros((2, 5))) == [None, None]
    assert cosine_stats([0.5, float("nan"), None, float("inf")]) == {
        "cosine_n": 1, "cosine_median": 0.5, "cosine_p10": 0.5, "cosine_below_045_share": 0.0}
    assert voice_audit._r(float("nan")) is None and voice_audit._r(float("-inf")) is None
    assert voice_audit._r(0.123456) == 0.1235


def test_empty_audio_gives_categories_and_loads_no_classifier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.card("S03", None, "unknown")
    ep.cue("S01", {BOB: 1}, ep.bank("Bob", BOB))
    ep.cue("S03", {BOB: 1}, "teratts:ru_m5")
    folder = ep.write()
    sf.write(str(folder / "audio.wav"), np.zeros(0, dtype=np.float32), RATE, subtype="PCM_16")

    def never(path: Path | None = None) -> Any:
        raise AssertionError("nothing to score: the classifier must not be loaded")

    monkeypatch.setattr(voice_audit, "load_gender_scorer", never)
    embedder = FakeEmbedder()
    report = audit_episode(folder, cache_dir=tmp_path / "cache", embedder=embedder, inband_audit=True)
    assert (report["voiced_cues"], report["prints"]["cue_prints"], report["cosine"]["overall"]["cosine_n"]) == (2, 0, 0)
    assert report["gender"]["all_voiced"]["cues"] == 0
    assert report["mixed_clusters"]["speakers"][0]["reason"] == "too few clean spans to split"
    json.dumps(report, allow_nan=False)
    (folder / "audio.wav").unlink()  # no audio at all: the same, and still no classifier
    assert audit_episode(folder, cache_dir=tmp_path / "cache", embedder=embedder)["voiced_cues"] == 2
    whole = audit_episodes([folder], cache_dir=tmp_path / "cache", embedder=embedder)
    assert whole["totals"]["voiced_cues"] == 2


def test_audio_offset_is_applied_and_invalidates_the_cache(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.card("S02", "Ann", "female")
    ep.card("S03", None, "unknown")
    bob, ann = ep.bank("Bob", BOB), ep.bank("Ann", ANN)
    ep.clock = 601.0  # a test piece cut ten minutes into the media: the cues keep their media times
    for _ in range(2):
        ep.cue("S01", {BOB: 1}, bob)
        ep.cue("S02", {ANN: 1}, ann, "female")
    for mix in ({BOB: 1}, {ANN: 1}, {BOB: 1}, {ANN: 1}):
        ep.cue("S03", mix, "teratts:ru_m5")
    folder = ep.write(offset=600.0)

    first = FakeEmbedder()
    report = run(folder, tmp_path, embedder=first, inband_audit=True)
    assert report["prints"]["cue_prints"] == 8
    assert report["cosine"]["overall"] == {"cosine_n": 4, "cosine_median": pytest.approx(1.0, abs=1e-3),
                                           "cosine_p10": pytest.approx(1.0, abs=1e-3), "cosine_below_045_share": 0.0}
    (mixed,) = report["mixed_clusters"]["speakers"]
    assert (mixed["half_a_s"], mixed["half_b_s"], mixed["should_split"]) == (4.0, 4.0, True)

    second = FakeEmbedder()
    run(folder, tmp_path, embedder=second, inband_audit=True)
    assert second.calls == first.calls - 8  # the line prints come from the cache

    # the same file read with another offset: the saved prints are of other audio, all are made again
    _save(folder / "source.json", {"media": "x.mkv", "start": 598.0})
    third = FakeEmbedder()
    moved = run(folder, tmp_path, embedder=third)
    assert third.calls >= 8 and moved["cosine"]["overall"]["cosine_median"] < 0.9


def _classifier(path: Path, **extra: Any) -> Path:
    np.savez(path, w=GENDER_W.astype(np.float32), b=np.float32(0.0), **extra)
    return path


def test_gender_classifier_must_be_paired_with_the_speaker_weights(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = tmp_path / "finetuned.pt"
    checkpoint.write_bytes(b"weights")
    monkeypatch.delenv("STT_GENDER_CLASSIFIER", raising=False)
    monkeypatch.setenv("STT_SPEAKER_CHECKPOINT", str(checkpoint))
    with pytest.raises(ValueError, match="STT_GENDER_CLASSIFIER"):
        load_gender_scorer()
    with pytest.raises(ValueError, match="STT_GENDER_CLASSIFIER"):
        voice_audit.LazyGenderScorer()(np.zeros((1, 5)))  # refused when first used, not when made

    paired = _classifier(tmp_path / "paired.npz", max_s=np.float32(6.0), min_s=np.float32(0.5),
                         bucket_s=np.float32(0.25), embedding_sha256=np.array(voice_audit.model_sha256()))
    monkeypatch.setenv("STT_GENDER_CLASSIFIER", str(paired))
    scorer = load_gender_scorer()
    assert scorer.path == paired and scorer.preprocessing == {"max_s": 6.0, "min_s": 0.5, "bucket_s": 0.25}
    assert scorer(np.eye(5)).round(3).tolist() == [0.0, 0.0, 1.0, 1.0, 0.5]

    other = _classifier(tmp_path / "other.npz", embedding_sha256=np.array("0" * 64))
    monkeypatch.setenv("STT_GENDER_CLASSIFIER", str(other))
    with pytest.raises(ValueError, match="other weights"):
        load_gender_scorer()
    monkeypatch.delenv("STT_GENDER_CLASSIFIER")
    monkeypatch.delenv("STT_SPEAKER_CHECKPOINT")
    with pytest.raises(ValueError, match="other weights"):
        load_gender_scorer(other)  # an explicit file is checked too

    plain = load_gender_scorer(_classifier(tmp_path / "plain.npz"))
    assert plain.preprocessing == {"max_s": None, "min_s": None, "bucket_s": None}
    with np.errstate(over="raise"):  # huge logits are clipped: no overflow, no inf
        scores = plain(np.array([[0, 0, 1e6, 0, 0], [1e6, 0, 0, 0, 0]], dtype=np.float64))
    assert scores.tolist() == [1.0, pytest.approx(0.0, abs=1e-200)] and all(math.isfinite(p) for p in scores)


def test_model_hash_of_missing_weights_is_no_model_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import line_gender

    monkeypatch.delenv("STT_SPEAKER_CHECKPOINT", raising=False)
    monkeypatch.setattr(line_gender, "VOICE_WEIGHTS", tmp_path / "nowhere" / "avg_model.pt")
    assert voice_audit.model_sha256() == "missing:resnet293-ft"
    weights = tmp_path / "avg_model.pt"
    weights.write_bytes(b"weights")
    monkeypatch.setattr(line_gender, "VOICE_WEIGHTS", weights)
    assert len(voice_audit.model_sha256()) == 64


# ---------------------------------------------------------------------------------------------------------------------
# paths, shared prints, the report


def test_cache_folder_is_named_after_the_resolved_episode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.cue("S01", {BOB: 1}, ep.bank("Bob", BOB))
    folder = ep.write()
    monkeypatch.chdir(folder)
    report = audit_episode(Path("."), cache_dir=tmp_path / "cache", embedder=FakeEmbedder(),
                           gender_scorer=gender_scorer)
    assert report["episode"] == "Ep 01"
    assert Path(report["prints"]["cache"]).name.startswith("Ep_01.")
    assert voice_audit.cache_root(Path("."), tmp_path / "cache") == voice_audit.cache_root(folder, tmp_path / "cache")


def test_voice_clip_prints_are_shared_by_the_episodes_of_a_run(tmp_path: Path) -> None:
    first = Episode(tmp_path)
    first.card("S01", "Bob", "male")
    bob = first.bank("Bob", BOB)
    first.cue("S01", {BOB: 1}, bob)
    second = Episode(tmp_path / "again")
    second.card("S01", "Bob", "male")
    second.cue("S01", {BOB: 1}, bob)  # the same season clip
    folders = [first.write(), second.write()]

    apart = FakeEmbedder()
    for folder in folders:
        audit_episode(folder, cache_dir=tmp_path / "cache1", embedder=apart, gender_scorer=gender_scorer)
    together = FakeEmbedder()
    audit_episodes(folders, cache_dir=tmp_path / "cache2", embedder=together, gender_scorer=gender_scorer)
    assert together.calls == apart.calls - 2  # the 8 s clip (two pieces) is embedded once, not once per episode


def test_standins_come_from_the_references_the_episode_uses(tmp_path: Path) -> None:
    kim = {"Kim": {"voice": "teratts:ru_f2", "gender": "female", "person_id": "P006"}}
    ep = Episode(tmp_path)
    ep.card("S01", "Bob", "male")
    ep.card("S05", "Kim", "female", person_id="P006")
    ep.card("S06", "Liz", "female")
    ep.cue("S01", {BOB: 1}, ep.bank("Bob", BOB))
    ep.cue("S05", {ANN: 1}, "teratts:ru_f2", "female")
    ep.cue("S06", {ANN: 1}, "teratts:ru_f1", "female")
    folder = ep.write(standins=kim)
    # another season beside it, first by name, where Liz is a stand-in
    _save(tmp_path / "Show" / "A.references" / "standins.json", {"Liz": {"voice": "teratts:ru_f1", "gender": "female"}})
    assert voice_audit._season_standins(folder, ep.cues) == kim
    reasons = {row["speaker"]: row["reason"] for row in run(folder, tmp_path)["cues_detail"] if row["is_teratts"]}
    assert reasons == {"S05": "standin_pool", "S06": "generic_teratts"}
    (ep.refs / "standins.json").unlink()
    assert voice_audit._season_standins(folder, ep.cues) is None  # its own season has none: not another season's

    only_teratts = [c for c in ep.cues if str(c["voice"]).startswith("teratts:")]
    assert voice_audit._season_standins(folder, only_teratts) is None  # two seasons beside it: which one?
    _save(ep.refs / "standins.json", kim)
    (tmp_path / "Show" / "A.references" / "standins.json").unlink()
    (tmp_path / "Show" / "A.references").rmdir()
    assert voice_audit._season_standins(folder, only_teratts) == kim  # the single one


def test_markdown_cells_are_escaped_and_never_none(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Bob | the builder", "male")
    ep.card("S02", "Ann", "female")
    ep.card("S04", "Odd |\nname", "male")
    bob, ann = ep.bank("Bob", BOB), ep.bank("Ann", ANN)
    built = ep.own("S04", MAN, dropped_voice_s=None, total_speech_s=None)  # an old file without the numbers
    ep.report["S04"]["spans_dropped"] = 9
    ep.cue("S01", {BOB: 1}, bob)
    ep.cue("S02", {ANN: 1}, ann, "female")
    for _ in range(2):
        ep.cue("S04", {ANN: 1}, built)  # far from the prompt: flagged
    ep.cue("S02", {BOB: 1}, "teratts:ru_m5", "male", speaker_name="Ann | A.",
           gender_by_voice={"p_female": 0.1, "speaker_gender": "female"})
    report = run(ep.write(), tmp_path, inband_audit=True)
    flagged = report["own_voice_hidden"]["flagged"]
    assert [(s["speaker"], s["dropped_voice_s"], s["dropped_share"]) for s in flagged] == [("S04", None, None)]
    text = render_markdown({"episodes": [report], "totals": voice_audit.totals([report])})
    assert "None" not in text
    assert "Odd \\| name" in text and "Ann \\| A." in text and "Bob \\| the builder" in text
    tables = [block.splitlines() for block in text.split("\n\n") if block.startswith("|")]
    assert len(tables) >= 5
    for table in tables:  # every row of a table has as many cells as its header
        assert len({line.replace("\\|", "").count("|") for line in table}) == 1, table[0]


# ---------------------------------------------------------------------------------------------------------------------
# split mixed speakers (stt.voice_split)


def test_voice_gender_of_the_parts_of_a_split_speaker() -> None:
    cards = {"S05": {"gender": "male"}, "S02": {"gender": "female", "person_id": "P002", "name": "Ann"},
             "S07": {"gender": "male", "label_ru": "Джефф"}}
    line = {"voice": "/ep/own_voice/S05@1000.ru.wav#1", "gender": "male", "speaker": "S05"}

    def gender(kind: str, source_id: str, **assignment: Any) -> str | None:
        cue = {**line, "voice_assignment": {"kind": kind, "source_id": source_id, **assignment}}
        return voice_gender(cue, cards["S05"], speakers_by_id=cards, assignment_kind=kind, source_id=source_id)

    assert gender("subcluster", "S05@1000", voice_gender="female") == "female"  # recorded by stt.dub
    assert gender("subcluster", "S05@1000") is None  # never the mixed cluster's card
    assert gender("subcluster", "S05@1000", voice_gender="unknown") is None
    assert gender("reassign", "Ann Person", voice_gender="female") == "female"
    assert gender("reassign", "Ann Person", hero_speaker="S02") == "female"
    assert gender("reassign", "P002") == "female" and gender("reassign", "Ann") == "female"
    assert gender("reassign", "Джефф") == "male"
    assert gender("reassign", "Nobody") == "male"  # no lead found: the line's own gender, as before


def test_mixed_cluster_tail_is_a_mixed_cluster_reason() -> None:
    assert canonical_teratts_reason("mixed_cluster_tail") == "mixed_cluster"
    assert canonical_teratts_reason("manual_speaker:mixed_cluster_tail") == "mixed_cluster"


def test_a_split_speaker_is_audited_without_false_gender_mismatches(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S05", None, "male")  # a mixed cluster: the card's gender is one of its voices'
    ep.card("S02", "Ann", "female", person_id="P002")
    ann = ep.bank("Ann", ANN)
    part = _wav(ep.dir / "own_voice" / "S05@1000.ru.wav", tone(4.0, {EVE: 1.0})) + "#abc"
    _wav(ep.dir / "own_voice" / "S05@1000.wav", tone(7.0, {ANN: 1.0}))
    split = {"kind": "subcluster", "source_id": "S05@1000", "reason": "mixed_cluster_split", "scope": "line"}
    ep.cue("S05", {ANN: 1}, part, voice_assignment={**split, "voice_gender": "female"})
    ep.cue("S05", {ANN: 1}, part, voice_assignment=split)  # an older line without the gender: no opinion
    ep.cue("S05", {ANN: 1}, ann, voice_assignment={"kind": "reassign", "source_id": "Ann", "hero_speaker": "S02",
                                                   "reason": "subcluster_hero_reclaim", "scope": "line"})
    ep.cue("S05", {ANN: 1}, ann, voice_assignment={"kind": "reassign", "source_id": "P002",
                                                   "reason": "subcluster_hero_reclaim", "scope": "line"})
    ep.cue("S05", {ANN: 1}, "teratts:ru_f1+ru_f2", gender="female",
           voice_assignment={"kind": "generic", "source_id": "teratts:ru_f1+ru_f2", "reason": "mixed_cluster_tail"})
    folder = ep.write()
    _save(folder / "own_voice" / "split.json", {"version": "v1", "speakers": {"S05": {"accepted": True}}})
    _save(folder / "own_voice" / "S05@1000.json", {"version": 2, "ranges": [[1.0, 3.0]], "reason": None,
                                                    "subcluster": "S05@1000", "speaker": "S05",
                                                    "total_speech_s": 4.0, "dropped_voice_s": 0.0})
    cards = {c["id"]: c for c in ep.cards}
    assert load_own_voice(folder, cards, ep.source_cues()) == {}  # parts and split.json are no speaker's own voice
    report = run(folder, tmp_path)
    rows = report["cues_detail"]
    assert [row["voice_gender"] for row in rows] == ["female", None, "female", "female", "female"]
    assert [row["category"] for row in rows] == ["subcluster", "subcluster", "reassign", "reassign", "teratts"]
    assert report["gender"]["non_neutral"]["strict_090"]["cues"] == 0  # every woman heard has a woman's voice
    assert canonical_teratts_reason(rows[4]["reason"]) == "mixed_cluster"
    assert report["own_voice_hidden"]["speakers_checked"] == 0


def test_voice_gender_of_resolved_gender_by_voice_lines() -> None:
    kim = {"gender": "female"}
    flipped = {"voice": "/refs/Kim.wav#1", "gender": "male", "speaker": "S03", "gender_by_voice": {"p_female": 0.1}}
    retain = {"kind": "bank", "source_id": "Kim", "reason": "gender_by_voice_own_retain", "scope": "line"}
    cue = {**flipped, "voice_assignment": {**retain, "voice_gender": "female"}}
    assert voice_gender(cue, kim, assignment_kind="bank", source_id="Kim") == "female"  # the voice kept, not the flip
    own = {**flipped, "voice_assignment": {**retain, "kind": "own", "voice_gender": "female"}}
    assert voice_gender(own, kim, assignment_kind="own", source_id="S03") == "female"
    older = {**flipped, "voice_assignment": retain}  # nothing recorded: the line's gender, as before
    assert voice_gender(older, kim, assignment_kind="bank", source_id="Kim") == "male"
    hero = {**flipped, "voice": "/refs/Jeff.wav#2", "voice_assignment": {
        "kind": "reassign", "source_id": "Jeff", "reason": "gender_by_voice_hero_reclaim", "scope": "line",
        "voice_gender": "male", "hero_speaker": "S01"}}
    assert voice_gender(hero, kim, assignment_kind="reassign", source_id="Jeff") == "male"


def test_resolved_gender_by_voice_lines_are_audited_with_the_voice_they_got(tmp_path: Path) -> None:
    ep = Episode(tmp_path)
    ep.card("S01", "Jeff", "male")
    ep.card("S03", "Kim", "female")
    ep.card("S04", "Dee", "female")
    jeff, kim, dee = ep.bank("Jeff", BOB), ep.bank("Kim", ANN), ep.bank("Dee", EVE)
    mark = {"p_female": 0.05, "speaker_gender": "female"}
    for _ in range(2):
        ep.cue("S01", {BOB: 1}, jeff)
        ep.cue("S03", {ANN: 1}, kim, gender="female")
        ep.cue("S04", {EVE: 1}, dee, gender="female")
    ep.cue("S03", {ANN: 1}, kim, gender="male", gender_by_voice=mark,  # a false flip: Kim keeps her voice
           voice_assignment={"kind": "bank", "source_id": "Kim", "reason": "gender_by_voice_own_retain",
                             "scope": "line", "voice_gender": "female"})
    ep.cue("S04", {BOB: 1}, jeff, gender="male", gender_by_voice=mark,  # Jeff heard in Dee's cluster
           voice_assignment={"kind": "reassign", "source_id": "Jeff", "reason": "gender_by_voice_hero_reclaim",
                             "scope": "line", "voice_gender": "male", "hero_speaker": "S01"})
    report = run(ep.write(), tmp_path)
    rows = report["cues_detail"][-2:]
    assert [(r["category"], r["voice_gender"], r["flipped"]) for r in rows] == [("bank", "female", True),
                                                                               ("reassign", "male", True)]
    assert report["gender"]["non_neutral"]["strict_090"]["cues"] == 0  # each line's voice is of the gender heard
    flips = {c["index"]: c for c in report["gender_by_voice"]["cues"]}
    assert flips[7]["class"] == "likely_false_flip_own_speaker" and flips[8]["class"] == "likely_known_hero_insert"
