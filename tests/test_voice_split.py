"""stt.voice_split: per-line split of mixed speaker clusters, and the cue_voices rows it gives stt.dub.

CPU only: synthetic tones in a 16 kHz ``audio.wav`` and a spectral stand-in for the voice-print model (each tone is
one "voice"; a field microphone adds a loud 6 kHz hiss that the phone band takes away)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from stt import dub, own_voice, voice_split
from stt.acoustic import cues_fingerprint
from stt.own_voice import Selection
from stt.voice_split import (CueSample, EpisodeSplitter, KnownVoice, agglomerate, check_unknown, merge_by_inband,
                             reclaim_known_hero, smooth_labels, split_speaker)

RATE = 16_000


def _v(*values: float, dim: int = 8) -> np.ndarray:
    v = np.zeros(dim)
    v[:len(values)] = values
    return v / np.linalg.norm(v)


def _e(position: int, noise: float = 0.0, seed: int = 0, dim: int = 8) -> np.ndarray:
    v = np.zeros(dim)
    v[position] = 1.0
    if noise:
        v += np.random.default_rng(seed).normal(0.0, noise, dim)
    return v / np.linalg.norm(v)


# ------------------------------------------------------------------------------------------------- step 2: clustering


def test_agglomerate_finds_two_three_and_four_voices_and_leaves_short_outliers() -> None:
    two = np.stack([_e(0, 0.05, 1), _e(1, 0.05, 2), _e(0, 0.05, 3), _e(1, 0.05, 4)])
    assert agglomerate(two, np.full(4, 2.0)) == ([[0, 2], [1, 3]], [])
    voices = [0, 1, 2, 3, 0, 1, 2, 3, 0, 4]  # four voices and one short line of a fifth
    vectors = np.stack([_e(p, 0.05, i) for i, p in enumerate(voices)])
    weights = np.array([2.0] * 9 + [0.4])
    groups, outliers = agglomerate(vectors, weights)
    assert groups == [[0, 4, 8], [1, 5], [2, 6], [3, 7]] and outliers == [9]
    assert agglomerate(vectors[:7], weights[:7])[0] == [[0, 4], [1, 5], [2, 6], [3]]  # a 2 s single line is a voice


def test_agglomerate_keeps_at_most_five_pure_voices_and_moves_extra_to_outliers() -> None:
    # 7 distinct voices: top 5 by speech duration stay pure; the 2 smallest become outliers instead of force-merging
    vectors = np.stack([_e(p, 0.02, i) for i, p in enumerate([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])])
    weights = np.array([3.0, 3.0, 2.8, 2.8, 2.6, 2.6, 2.4, 2.4, 2.2, 2.2, 1.5, 1.5, 1.2, 1.2])
    groups, outliers = agglomerate(vectors, weights)
    assert len(groups) == voice_split.MAX_SUBCLUSTERS
    assert groups == [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    assert outliers == [10, 11, 12, 13]
    # Death Note E01 S05: two student lines and two harasser lines
    small = np.stack([_v(1.0, 0.2), _v(0.1, 1.0), _v(1.0, 0.1), _v(0.2, 1.0)])
    assert agglomerate(small, np.array([1.5, 1.2, 1.4, 1.1]))[0] == [[0, 2], [1, 3]]
    # Noise-attractor guard: identical noisy prints of confident opposite genders must never merge
    noisy = np.stack([_e(0, 0.01, i) for i in range(4)])
    split_g, split_out = agglomerate(noisy, np.full(4, 2.0), p_female=[0.97, 0.03, 0.95, 0.04])
    assert split_g == [[0, 2], [1, 3]] and not split_out


# ------------------------------------------------------------------------------------------------- step 3: phone band


def test_groups_alike_in_the_phone_band_are_one_voice() -> None:
    calls: list[tuple[int, int]] = []

    def inband(a: list[int], b: list[int]) -> float:
        calls.append((a[0], b[0]))
        return 0.8 if {a[0], b[0]} == {0, 2} else 0.2  # 0 and 2: one host on two microphones

    groups, seen = merge_by_inband([[0, 1], [2, 3], [4, 5]], [1.0] * 6, inband)
    assert groups == [[0, 1, 2, 3], [4, 5]]
    assert {(r["a"], r["b"]): r["merged"] for r in seen}[(0, 2)] is True
    short, _ = merge_by_inband([[0], [1]], [0.4, 2.0], lambda a, b: 0.99)  # too little audio to compare
    assert short == [[0], [1]]


# ------------------------------------------------------------------------------------------------- step 4: smoothing


def _sample(index: int, start: float, duration: float, vector: np.ndarray | None,
            p_female: float | None = None) -> CueSample:
    return CueSample(index, start, start + duration, (int(start * 1000), int((start + duration) * 1000)),
                     spans=[(start, start + duration)] if vector is not None else [], vector=vector,
                     weight=duration if vector is not None else 0.0, p_female=p_female)


def test_a_short_line_inside_a_turn_does_not_flip_to_another_voice() -> None:
    a, b = _e(0), _e(1)
    samples = [_sample(0, 0.0, 2.0, a), _sample(1, 3.0, 2.0, a), _sample(2, 6.0, 0.6, b), _sample(3, 7.5, 2.0, a)]
    assert smooth_labels(samples, [0, 0, 1, 0], [a, b], [None, None]) == [0, 0, 0, 0]
    far = [*samples[:2], _sample(2, 20.0, 0.6, b)]  # nobody sure within 8 s: it keeps its voice
    assert smooth_labels(far, [0, 0, 1], [a, b], [None, None]) == [0, 0, 1]
    she = [*samples[:2], _sample(2, 6.0, 0.6, b, p_female=0.97), samples[3]]  # a sure woman never joins a man
    assert smooth_labels(she, [0, 0, 1, 0], [a, b], ["male", "female"]) == [0, 0, 1, 0]
    unprinted = [*samples[:2], _sample(2, 6.0, 2.0, None)]  # an overlapping line without a print: the neighbour's
    assert smooth_labels(unprinted, [0, 0, -1], [a, b], [None, None]) == [0, 0, 0]
    # a long printed outlier of a distinct 3rd voice (cos 0.0 to voice 0) must stay a tail (-1), not pollute voice 0
    third = _e(2)
    distinct_outlier = [*samples[:2], _sample(2, 6.0, 2.0, third), samples[3]]
    assert smooth_labels(distinct_outlier, [0, 0, -1, 0], [a, b], [None, None]) == [0, 0, -1, 0]
    # a long printed outlier that actually sounds like voice 0 (cos >= 0.40) may still join its neighbour
    similar_outlier = [*samples[:2], _sample(2, 6.0, 2.0, _v(0.7, 0.0, 0.7)), samples[3]]
    assert smooth_labels(similar_outlier, [0, 0, -1, 0], [a, b], [None, None]) == [0, 0, 0, 0]


# ------------------------------------------------------------------------------------------------- step C: reclaim


def test_a_group_is_reclaimed_by_a_known_lead_only_on_strict_evidence() -> None:
    jeff = KnownVoice("S01", "/bank/Jeff.ru.wav#1", "male", _e(0), "Jeff Probst")
    amy = KnownVoice("S02", "/bank/Amy.ru.wav#2", "female", _e(1), "Amy")
    near_jeff = _v(1.0, 0.1)
    hero, info = reclaim_known_hero(near_jeff, 0.1, [jeff, amy])
    assert hero is jeff and info["reason"] == "reclaimed" and info["cos"] >= voice_split.RECLAIM_MIN_COS
    assert reclaim_known_hero(near_jeff, 0.95, [jeff, amy])[0] is None  # a sure woman is never Jeff
    unsure, info = reclaim_known_hero(near_jeff, None, [jeff, amy])  # no clean gender evidence: never reclaimed
    assert unsure is None and info["reason"] == "no clean gender evidence"
    assert reclaim_known_hero(near_jeff, 0.5, [jeff, amy])[0] is None  # an unsure gender is no evidence either
    assert reclaim_known_hero(_v(1.0, 1.0, 1.0), 0.1, [jeff, amy])[0] is None  # like nobody enough
    twin = KnownVoice("S03", "/bank/Twin.wav#3", "male", _v(1.0, 0.05), "Twin")
    assert reclaim_known_hero(near_jeff, 0.1, [jeff, twin])[1]["reason"] == "two leads alike"
    off, info = reclaim_known_hero(near_jeff, 0.1, [jeff], enabled=False)  # merge_identities: false (anime)
    assert off is None and info == {"enabled": False}
    assert reclaim_known_hero(near_jeff, 0.1, [KnownVoice("S9", "v", "male", _e(0, dim=4), "x")])[0] is None


# ------------------------------------------------------------------------------------------------- unknown gender


def test_an_unknown_speaker_of_one_voice_is_unblocked_and_a_mixed_one_is_split() -> None:
    one = Selection(kept=[((0.0, 3.0), 0.9)])
    verdict = check_unknown(one, dropped_voice_s=0.5, p_values=[0.93, 0.91])
    assert (verdict.state, verdict.gender) == ("homogeneous", "female")  # TAR S16 Robert-like: own voice as usual
    assert check_unknown(one, dropped_voice_s=0.0, p_values=[]).gender is None
    assert check_unknown(one, dropped_voice_s=0.0, p_values=[0.95, 0.04]).state == "heterogeneous"
    mixed = Selection(reason="mixed voices: two voices of 5.0 and 4.0 s (cosine 0.20 between them)")
    assert check_unknown(mixed, dropped_voice_s=0.0, p_values=[]).state == "heterogeneous"  # S20E02 S05-like
    assert check_unknown(one, dropped_voice_s=3.5, p_values=[]).state == "heterogeneous"
    assert check_unknown(one, dropped_voice_s=0.0, p_values=[], mixed_with=["Jeff"],
                         mixed_confirmed=True).state == "heterogeneous"
    assert check_unknown(one, dropped_voice_s=0.0, p_values=[], mixed_with=["Jeff"],
                         mixed_confirmed=False).state == "homogeneous"  # the LLM alone proves nothing
    assert check_unknown(Selection(reason="only 0.4 s of clean speech (need 1.0 s)"), dropped_voice_s=0.0,
                         p_values=[]).state == "insufficient"


# ------------------------------------------------------------------------------------------------- one speaker


def _inband_of(prints: dict[int, np.ndarray]) -> Any:
    """A phone-band cosine from per-line prints (as the band-passed audio would give)."""

    def inband(a: list[int], b: list[int]) -> float:
        pa, pb = sum(prints[i] for i in a), sum(prints[i] for i in b)
        return float(pa @ pb / np.linalg.norm(pa) / np.linalg.norm(pb))

    return inband


def test_a_mixed_speaker_is_split_and_one_host_on_two_microphones_is_not() -> None:
    voices = [0, 1, 0, 1, 0, 1]
    samples = [_sample(i, 10.0 * i, 2.0, _e(p, 0.03, i)) for i, p in enumerate(voices)]
    split = split_speaker("S07", samples, trigger=voice_split.TRIGGER_MIXED,
                          inband=_inband_of({i: _e(p) for i, p in enumerate(voices)}))
    assert split.accepted and len(split.groups) == 2 and split.labels == [0, 1, 0, 1, 0, 1]
    assert split.telemetry["decision"]["inband_cos"] == 0.0  # recorded even when not needed
    # the full band hears two channels, the phone band one voice: never split
    field = split_speaker("S10", samples, trigger=voice_split.TRIGGER_MIXED,
                          inband=_inband_of({i: _e(0) for i in range(6)}))
    assert not field.accepted and field.reason == "one voice after the phone-band merge"
    assert field.telemetry["inband"][0]["merged"] is True


def test_three_voices_of_an_unknown_cluster_are_kept_apart() -> None:
    voices = [0, 1, 2, 0, 1, 2, 0, 1, 2]
    samples = [_sample(i, 10.0 * i, 2.0, _e(p, 0.03, i)) for i, p in enumerate(voices)]
    split = split_speaker("S05", samples, trigger=voice_split.TRIGGER_UNKNOWN,
                          inband=_inband_of({i: _e(p) for i, p in enumerate(voices)}))
    assert split.accepted and len(split.groups) == 3 and split.labels == voices


def test_a_built_own_voice_is_split_only_with_a_second_signal() -> None:
    voices = [0, 0, 1, 0, 1, 0, 1, 0]
    samples = [_sample(i, 10.0 * i, 2.0, _e(p, 0.03, i)) for i, p in enumerate(voices)]
    inband = _inband_of({i: _e(p) for i, p in enumerate(voices)})
    own_ranges = [(0.0, 2.0), (10.0, 12.0)]  # the prompt was cut from the main voice
    plain = split_speaker("S15", samples, trigger=voice_split.TRIGGER_HIDDEN, inband=inband, own_ranges=own_ranges)
    assert not plain.accepted and plain.reason == "needs second independent signal"  # never split a working voice
    for i, p in enumerate(voices):
        samples[i].p_female = 0.95 if p == 1 else 0.05  # a woman inside a man's cluster
    split = split_speaker("S15", samples, trigger=voice_split.TRIGGER_HIDDEN, inband=inband, own_ranges=own_ranges)
    assert split.accepted and "opposite_gender_clean" in split.telemetry["decision"]["signals"]
    assert split.groups[split.keeper].members == [0, 1, 3, 5, 7]  # the main voice keeps the own clone


# ------------------------------------------------------------------------------------------------- the episode


class SpectralEmbedder:
    """A voice-print stand-in: the energy of 16 frequency bands (0-8 kHz) of a piece; each tone is one voice."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, piece: np.ndarray) -> np.ndarray:
        self.calls += 1
        spectrum = np.abs(np.fft.rfft(np.asarray(piece, dtype=np.float64))) ** 2
        freqs = np.fft.rfftfreq(len(piece), 1.0 / RATE)
        return np.sqrt(np.histogram(freqs, bins=16, range=(0, 8000), weights=spectrum)[0])


def _tone(seconds: float, hz: float, hiss: float = 0.0, rate: int = RATE) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (0.1 * np.sin(2 * np.pi * hz * t) + hiss * np.sin(2 * np.pi * 6000 * t)).astype(np.float32)


Line = tuple[str, float, float, float]  # speaker, start s, duration s, tone Hz (a negative tone: + field hiss)


def make_episode(folder: Path, lines: list[Line], cards: list[dict[str, Any]],
                 p_female: dict[int, float] | None = None) -> Path:
    """An ``stt.run`` folder: the lines in ``subs.en.json`` / ``subs.ru.json`` (of their speaker's gender), their tones
    in ``audio.wav``, no words (each line is embedded as a whole) and optionally ``line_gender.json``."""
    folder.mkdir(parents=True, exist_ok=True)
    genders = {str(c["id"]): str(c.get("gender") or "unknown") for c in cards}
    end = max(start + duration for _, start, duration, _ in lines) + 1.0
    audio = np.zeros(int(end * RATE), dtype=np.float32)
    cues = []
    for i, (sid, start, duration, hz) in enumerate(lines):
        piece = _tone(duration, abs(hz), hiss=0.4 if hz < 0 else 0.0)
        audio[int(start * RATE):int(start * RATE) + len(piece)] = piece
        cues.append({"index": i + 1, "speaker": sid, "start": int(start * 1000), "end": int((start + duration) * 1000),
                     "text": ["Hello there."], "gender": genders.get(sid, "unknown")})
    sf.write(str(folder / "audio.wav"), audio, RATE, subtype="FLOAT")
    (folder / "words.json").write_text("[]", encoding="utf-8")
    (folder / "source.json").write_text(json.dumps({"media": "m.mkv", "start": 0.0}), encoding="utf-8")
    (folder / "subs.en.json").write_text(json.dumps(cues), encoding="utf-8")
    rows = [{**c, "text": ["Привет."], "text_en": ["Hello there."]} for c in cues]
    (folder / "subs.ru.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    (folder / "speakers.json").write_text(json.dumps(cards), encoding="utf-8")
    if p_female:
        (folder / "line_gender.json").write_text(json.dumps({"cues_sha1": cues_fingerprint(cues), "p_female": {
            str(k): v for k, v in p_female.items()}}), encoding="utf-8")
    return folder


class BuildStub:
    """``own_voice.build_subcluster_voices`` without X-Voice: a sample per part, named as the real one."""

    def __init__(self, fail: set[str] | None = None) -> None:
        self.calls: list[list[tuple[str, list[tuple[float, float]]]]] = []
        self.fail = fail or set()

    def __call__(self, episode_dir: Path, targets: list[tuple[str, list[tuple[float, float]]]],
                 config: dict[str, Any], device: str = "cpu", reasons: dict[str, str] | None = None,
                 **_: Any) -> dict[str, Path]:
        self.calls.append(list(targets))
        out: dict[str, Path] = {}
        for speaker, ranges in targets:
            key = own_voice.subcluster_id(speaker, ranges)
            if key in self.fail:
                if reasons is not None:
                    reasons[key] = "no usable X-Voice take"
                continue
            path = episode_dir / "own_voice" / f"{key}.ru.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(path), _tone(0.5, 200.0, rate=24_000), 24_000)
            out[key] = path
        return out


MIXED = [("S05", 0.0, 2.0, 500.0), ("S05", 3.0, 2.0, 1500.0), ("S05", 6.0, 2.0, 500.0), ("S05", 9.0, 2.0, 1500.0),
         ("S05", 12.0, 2.0, 500.0), ("S05", 15.0, 2.0, 1500.0), ("S05", 40.0, 0.4, 2500.0),
         ("S01", 50.0, 2.0, 3000.0)]


def _splitter(folder: Path, build: BuildStub, **kwargs: Any) -> EpisodeSplitter:
    return EpisodeSplitter(folder, {"enabled": True, "split_mixed": True, "min_s": 1.0}, device="cpu",
                           embedder=SpectralEmbedder(), build_voices=build, **kwargs)


def test_an_episode_split_gives_each_voice_its_own_clone_and_leaves_a_tail(tmp_path: Path) -> None:
    folder = make_episode(tmp_path / "ep", MIXED, [{"id": "S05", "gender": "unknown"}, {"id": "S01", "gender": "male"}],
                          p_female={1: 0.1, 3: 0.12, 2: 0.9})
    build = BuildStub()
    outcome = _splitter(folder, build).run({"S05": voice_split.TRIGGER_MIXED}, heroes={})
    assert build.calls == [[("S05", [(0.0, 2.0), (6.0, 8.0), (12.0, 14.0)]),
                            ("S05", [(3.0, 5.0), (9.0, 11.0), (15.0, 17.0)])]]
    by_start = {r["start"]: r for r in outcome.rows}
    assert set(by_start) == {0, 3000, 6000, 9000, 12000, 15000}
    assert {by_start[s]["source_id"] for s in (0, 6000, 12000)} == {"S05@0"}
    assert {by_start[s]["source_id"] for s in (3000, 9000, 15000)} == {"S05@3000"}
    assert by_start[0]["voice"].split("#")[0].endswith("own_voice/S05@0.ru.wav")
    assert by_start[0] | {"voice": None} == {"start": 0, "end": 2000, "voice": None, "kind": "subcluster",
                                             "source_id": "S05@0", "gender": "male", "speaker": "S05",
                                             "reason": "mixed_cluster_split"}
    assert by_start[3000]["gender"] == "female"  # the lines with a known p(female) decide the group's gender
    assert outcome.tails == {(40000, 40400): {"speaker": "S05", "gender": "unknown", "reason": "mixed_cluster_tail"}}
    assert outcome.handled == {"S05"} and outcome.summary["S05"]["subclusters"] == 2
    report = json.loads((folder / "own_voice" / "split.json").read_text(encoding="utf-8"))
    assert report["speakers"]["S05"]["accepted"] is True and report["cues_sha1"] == cues_fingerprint(
        json.loads((folder / "subs.en.json").read_text(encoding="utf-8")))
    again = _splitter(folder, build).run({"S05": voice_split.TRIGGER_MIXED}, heroes={})
    assert again.rows == outcome.rows  # the same split on a rerun: the same names, nothing invalidated


def test_a_failed_clone_becomes_tails_and_a_speaker_with_nothing_built_stays_as_before(tmp_path: Path) -> None:
    folder = make_episode(tmp_path / "ep", MIXED, [{"id": "S05", "gender": "female"}])
    outcome = _splitter(folder, BuildStub(fail={"S05@3000"})).run({"S05": voice_split.TRIGGER_MIXED}, heroes={})
    assert {r["source_id"] for r in outcome.rows} == {"S05@0"}
    assert set(outcome.tails) == {(3000, 5000), (9000, 11000), (15000, 17000), (40000, 40400)}
    assert {t["gender"] for t in outcome.tails.values()} == {"female"}  # the card's gender when nothing is sure
    none = _splitter(folder, BuildStub(fail={"S05@0", "S05@3000"})).run({"S05": voice_split.TRIGGER_MIXED},
                                                                         heroes={})
    assert not none.rows and not none.tails and not none.handled


def test_one_host_on_a_studio_and_a_field_microphone_is_never_split(tmp_path: Path) -> None:
    lines = [("S10", 3.0 * i, 2.0, 500.0 if i % 2 else -500.0) for i in range(6)]  # every other line with field hiss
    folder = make_episode(tmp_path / "ep", lines, [{"id": "S10", "gender": "male"}])
    build = BuildStub()
    splitter = _splitter(folder, build)
    samples = splitter.samples("S10")
    assert float(samples[0].vector @ samples[1].vector) < voice_split.MERGE_COS  # the full band hears two channels
    outcome = splitter.run({"S10": voice_split.TRIGGER_MIXED}, heroes={})
    assert not outcome.rows and build.calls == []
    report = json.loads((folder / "own_voice" / "split.json").read_text(encoding="utf-8"))["speakers"]["S10"]
    assert report["reason"] == "one voice after the phone-band merge" and report["inband"][0]["merged"] is True


def test_collapsed_subcluster_sample_is_rejected_to_tails(tmp_path: Path) -> None:
    for case, payload, expect in [
        ("collapsed", {"sample": {"manner_similarity": 0.25}}, "collapsed subcluster sample"),
        ("high_cer", {"sample": {"manner_similarity": 0.65, "degraded": True, "degraded_reasons": ["high_cer"]}},
         "degraded subcluster sample (high_cer)"),
        ("too_long", {"sample": {"manner_similarity": 0.65, "degraded": True, "degraded_reasons": ["too_long"]}},
         "degraded subcluster sample (too_long)"),
        ("all_noisy", {"ranges": [[3.0, 4.5], [9.0, 10.5]],
                       "warnings": ["рядом громко звучит музыка или шум (+40 дБ)",
                                    "рядом громко звучит музыка или шум (+45 дБ)"],
                       "sample": {"manner_similarity": 0.55}}, "loud background noise"),
    ]:
        folder_bad = make_episode(tmp_path / f"ep_{case}", MIXED, [{"id": "S05", "gender": "unknown"}],
                                  p_female={1: 0.1, 3: 0.12, 2: 0.9})
        (folder_bad / "own_voice").mkdir(exist_ok=True)
        (folder_bad / "own_voice" / "S05@3000.json").write_text(json.dumps(payload), encoding="utf-8")
        out_bad = _splitter(folder_bad, BuildStub()).run({"S05": voice_split.TRIGGER_MIXED}, heroes={})
        assert {r["source_id"] for r in out_bad.rows} == {"S05@0"}, case
        report_s05 = json.loads((folder_bad / "own_voice" / "split.json").read_text(encoding="utf-8"))["speakers"]["S05"]
        assert expect in report_s05["clone_failed"]["S05@3000"], case
        assert report_s05["tails"] >= 3, case

    # too_short alone with good manner_similarity and clean prompt stays accepted
    folder_short = make_episode(tmp_path / "ep_short_ok", MIXED, [{"id": "S05", "gender": "unknown"}],
                                p_female={1: 0.1, 3: 0.12, 2: 0.9})
    (folder_short / "own_voice").mkdir(exist_ok=True)
    (folder_short / "own_voice" / "S05@3000.json").write_text(
        json.dumps({"ranges": [[3.0, 4.5]], "warnings": [],
                    "sample": {"manner_similarity": 0.67, "degraded": True, "degraded_reasons": ["too_short"]}}),
        encoding="utf-8",
    )
    out_ok = _splitter(folder_short, BuildStub()).run({"S05": voice_split.TRIGGER_MIXED}, heroes={})
    assert {r["source_id"] for r in out_ok.rows} == {"S05@0", "S05@3000"}


def test_hidden_built_does_not_split_single_line_on_llm_hint_alone() -> None:
    a, b = _e(0), _e(1)
    samples = [_sample(i, 3.0 * i, 2.0, a, p_female=0.1) for i in range(6)]
    samples.append(_sample(6, 30.0, 3.5, b, p_female=0.1))  # single 3.5 s line, same gender, only llm_mixed_with
    split = split_speaker("S04", samples, trigger=voice_split.TRIGGER_HIDDEN,
                          inband=lambda x, y: 0.35, own_ranges=[(0.0, 2.0), (3.0, 5.0)], mixed_with=["other"])
    assert not split.accepted and split.reason == "single line needs non-LLM signal"
    # With opposite clean gender, a single 3.5 s line still splits
    samples[-1] = _sample(6, 30.0, 3.5, b, p_female=0.95)
    split_opp = split_speaker("S04", samples, trigger=voice_split.TRIGGER_HIDDEN,
                              inband=lambda x, y: 0.35, own_ranges=[(0.0, 2.0), (3.0, 5.0)], mixed_with=["other"])
    assert split_opp.accepted and len(split_opp.groups) == 2


def test_a_voice_of_a_known_lead_is_reclaimed_unless_the_show_keeps_identities_apart(tmp_path: Path) -> None:
    folder = make_episode(tmp_path / "ep", MIXED, [{"id": "S05", "gender": "unknown"}, {"id": "S01", "gender": "male"}],
                          p_female={2: 0.05, 4: 0.06, 6: 0.04})  # the 1500 Hz voice is surely a man
    jeff = tmp_path / "Jeff.wav"  # the lead's clip: no words in the episode, so the clip is embedded
    sf.write(str(jeff), _tone(2.0, 1500.0, rate=24_000), 24_000)
    from voiceover.engine_f5 import voice_id

    heroes = {"S01": {"voice": voice_id(jeff), "gender": "male", "source_id": "Jeff Probst"}}
    build = BuildStub()
    outcome = _splitter(folder, build).run({"S05": voice_split.TRIGGER_MIXED}, heroes=heroes)
    by_start = {r["start"]: r for r in outcome.rows}
    assert by_start[3000] == {"start": 3000, "end": 5000, "voice": voice_id(jeff), "kind": "reassign",
                              "source_id": "Jeff Probst", "gender": "male", "speaker": "S05",
                              "reason": "subcluster_hero_reclaim", "hero_speaker": "S01"}
    assert by_start[0]["kind"] == "subcluster" and build.calls == [[("S05", [(0.0, 2.0), (6.0, 8.0), (12.0, 14.0)])]]
    anime = _splitter(folder, BuildStub(), merge_identities=False).run({"S05": voice_split.TRIGGER_MIXED},
                                                                       heroes=heroes)
    assert {r["kind"] for r in anime.rows} == {"subcluster"}
    folder2 = make_episode(tmp_path / "ep2", MIXED, [{"id": "S05", "gender": "unknown"}],
                           p_female={2: 0.95, 4: 0.93, 6: 0.97})  # the 1500 Hz voice is a woman: never Jeff
    woman = _splitter(folder2, BuildStub()).run({"S05": voice_split.TRIGGER_MIXED}, heroes=heroes)
    assert {r["kind"] for r in woman.rows} == {"subcluster"}
    assert {r["gender"] for r in woman.rows if r["start"] == 3000} == {"female"}


def test_unknown_speakers_are_judged_by_their_own_audio(tmp_path: Path) -> None:
    lines = [("S16", 0.0, 2.0, 700.0), ("S16", 3.0, 2.0, 700.0), ("S16", 6.0, 3.5, 700.0),
             ("S05", 10.0, 2.0, 500.0), ("S05", 13.0, 2.0, 2000.0), ("S05", 16.0, 2.0, 500.0),
             ("S05", 19.0, 2.0, 2000.0)]
    folder = make_episode(tmp_path / "ep", lines, [{"id": "S16", "gender": "unknown"},
                                                   {"id": "S05", "gender": "unknown"}])
    # spans come from words: one word per line, long enough to count
    words = [{"text": "wonderful" * 3, "start": a, "end": a + d, "speaker": sid} for sid, a, d, _ in lines]
    (folder / "words.json").write_text(json.dumps(words), encoding="utf-8")
    splitter = _splitter(folder, BuildStub())
    assert splitter.judge_unknown("S16").state == "homogeneous"
    assert splitter.judge_unknown("S05").state == "heterogeneous"


def test_a_built_own_voice_keeps_its_main_voice_and_splits_off_a_hidden_one_only_on_evidence(tmp_path: Path) -> None:
    lines = [("S15", 3.0 * i, 2.0, 1500.0 if i in (2, 5, 7) else 500.0) for i in range(9)]  # 6 lines + 3 of another
    cards = [{"id": "S15", "gender": "male"}]

    def episode(name: str, p_female: dict[int, float] | None) -> Path:
        folder = make_episode(tmp_path / name, lines, cards, p_female=p_female)
        (folder / "own_voice").mkdir()
        (folder / "own_voice" / "S15.json").write_text(json.dumps({"ranges": [[0.0, 2.0], [3.0, 5.0]]}),
                                                       encoding="utf-8")
        own_voice.write_report(folder / "own_voice", {"S15": {"status": "built", "dropped_voice_s": 6.0}})
        return folder

    plain = episode("plain", None)
    splitter = _splitter(plain, BuildStub())
    assert splitter.hidden_dropped_s("S15") == 6.0 and splitter.hidden_dropped_s("S99") == 0.0
    kept = splitter.run({"S15": voice_split.TRIGGER_HIDDEN}, heroes={})
    assert not kept.rows and not kept.handled  # no second signal: the working voice is never split
    woman = episode("woman", {3: 0.95, 6: 0.97, 8: 0.96, 1: 0.05, 2: 0.04, 4: 0.06})
    build = BuildStub()
    outcome = _splitter(woman, build).run({"S15": voice_split.TRIGGER_HIDDEN}, heroes={})
    assert build.calls == [[("S15", [(6.0, 8.0), (15.0, 17.0), (21.0, 23.0)])]]  # only the hidden voice is cloned
    assert {r["start"] for r in outcome.rows} == {6000, 15000, 21000} and not outcome.tails
    assert {r["gender"] for r in outcome.rows} == {"female"}
    assert outcome.summary["S15"]["own_kept"] is True


# ------------------------------------------------------------------------------------------------- own_voice names


def test_subcluster_ids_are_stable_by_the_first_cue() -> None:
    assert own_voice.subcluster_id("S23", [(64.0, 66.0), (63.57, 63.9)]) == "S23@63570"
    with pytest.raises(ValueError):
        own_voice.subcluster_id("S23", [])


# ------------------------------------------------------------------------------------------------- stt.dub order


def _records() -> list[dict[str, Any]]:
    base = {"text": ["Привет, как дела?"], "text_en": ["Hello, how are you doing?"], "speaker": "S15"}
    return [{**base, "index": i, "start": i * 1000, "end": i * 1000 + 800, "gender": "female"} for i in range(1, 9)]


CLONE, JEFF, TWIN = "/ep/own_voice/S15@1000.ru.wav#a", "/bank/Jeff.ru.wav#b", "/lib/espeech_donors/f02_alto.wav#c"
OWN = "/ep/own_voice/S15.ru.wav#d"


def _rows() -> dict[tuple[int, int], dict[str, Any]]:
    rows = [{"start": 1000, "end": 1800, "voice": CLONE, "kind": "subcluster", "source_id": "S15@1000",
             "gender": "female", "speaker": "S15", "reason": "mixed_cluster_split"},
            {"start": 2000, "end": 2800, "voice": JEFF, "kind": "reassign", "source_id": "Jeff Probst",
             "gender": "male", "speaker": "S15", "reason": "subcluster_hero_reclaim", "hero_speaker": "S01"},
            {"start": 3000, "end": 3800, "voice": None, "kind": "tail", "source_id": "S15", "gender": "female",
             "speaker": "S15", "reason": "mixed_cluster_tail"},
            {"start": 4000, "end": 4800, "voice": TWIN, "kind": "donor_twin", "source_id": "ref:f02_alto",
             "gender": "female", "speaker": "S15", "reason": "mixed_cluster_tail", "tail": True}]
    rows += [{**rows[1], "start": s, "end": s + 800} for s in (5000, 6000, 7000, 8000)]
    return {(r["start"], r["end"]): r for r in rows}


def test_dub_order_hand_fixes_then_neutral_then_split_rows_then_the_speakers_voice() -> None:
    voices = {"female": "F", "male": "M", "unknown": "M"}
    records = _records()
    records[4]["gender_changed"] = True  # 5: a person changed the gender
    records[5]["fill"] = True  # 6: a fill, neutral voice
    records[7].update(gender="female", gender_by_voice={"p_female": 0.97})  # 8: heard as a woman, Jeff is a man
    kwargs: dict[str, Any] = {"interjections": "keep", "speaker_voices": {"S15": OWN},
                              "speaker_voice_meta": {"S15": {"kind": "own", "source_id": "S15",
                                                             "reason": "own_voice_sample"}}}
    voiced, _ = dub.plan(records, voices, cue_voices=_rows(), corrected={7}, **kwargs)  # 7: speaker fixed by hand
    by_line = {r["source_index"]: r for r in voiced}
    assert by_line[1]["voice"] == CLONE and by_line[1]["voice_assignment"] == {
        "kind": "subcluster", "source_id": "S15@1000", "reason": "mixed_cluster_split", "scope": "line",
        "voice_gender": "female"}
    assert by_line[2]["voice"] == JEFF and by_line[2]["voice_assignment"] == {  # wins over the speaker's own voice
        "kind": "reassign", "source_id": "Jeff Probst", "reason": "subcluster_hero_reclaim", "scope": "line",
        "voice_gender": "male", "hero_speaker": "S01"}
    assert by_line[3]["voice"] == "F" and by_line[3]["voice_assignment"] == {  # a tail never keeps the own voice
        "kind": "generic", "source_id": "F", "reason": "mixed_cluster_tail"}
    assert by_line[4]["voice"] == TWIN and by_line[4]["voice_assignment"] == {
        "kind": "donor_twin", "source_id": "ref:f02_alto", "reason": "mixed_cluster_tail", "scope": "line"}
    assert by_line[5]["voice"] == "F" and by_line[5]["voice_assignment"]["kind"] == "manual"
    assert by_line[6]["voice_assignment"] == {"kind": "neutral", "source_id": "M", "reason": "fill_neutral"}
    assert by_line[7]["voice"] == OWN and by_line[7]["voice_assignment"]["reason"].startswith("manual_speaker:")
    assert by_line[8]["voice"] == "F"  # the woman heard on the line is not given Jeff's voice

    moved = _records()
    moved[1]["speaker"] = "S16"  # the line went to another speaker since the split: its row is not used
    assert dub.plan(moved, voices, cue_voices=_rows(), **kwargs)[0][1]["voice"] == "F"


def test_a_tail_of_unknown_gender_takes_the_gender_heard_on_it() -> None:
    records = [{"index": 1, "start": 3000, "end": 3800, "speaker": "S15", "gender": "unknown",
                "text": ["Да."], "text_en": ["Yes."]}]
    voiced, _ = dub.plan(records, {"female": "F", "male": "M", "unknown": "M"}, interjections="keep",
                         cue_voices=_rows())
    assert voiced[0]["voice"] == "F" and voiced[0]["gender"] == "unknown"


def test_cue_voices_of_other_lines_are_ignored(tmp_path: Path) -> None:
    lines = [{"index": 1, "start": 1000, "end": 1800}, {"index": 2, "start": 2000, "end": 2800}]
    path = tmp_path / "cue_voices.f5.json"
    rows = [{"start": 1000, "end": 1800, "voice": CLONE, "kind": "subcluster", "gender": "unknown"},
            {"start": 2000, "end": 2800, "kind": "tail", "gender": "unknown"},
            {"start": 3000, "end": 3800, "voice": "x.wav#1", "kind": "reassign", "gender": "male"},
            {"start": 4000, "end": 4800, "kind": "subcluster", "gender": "male"}]  # no voice: dropped
    path.write_text(json.dumps({"schema": "cue-voices-v1", "cues_sha1": cues_fingerprint(lines), "cues": rows}),
                    encoding="utf-8")
    loaded = dub.load_cue_voices(path, cues=lines)
    assert loaded is not None and set(loaded) == {(1000, 1800), (2000, 2800), (3000, 3800)}
    assert dub.load_cue_voices(path, cues=[{**lines[0], "start": 1100}, lines[1]]) is None  # stale: ignored
    path.write_text(json.dumps({"cues": rows}), encoding="utf-8")  # Wave 1 file: no fingerprint, still read
    assert dub.load_cue_voices(path, cues=lines) is not None


# ------------------------------------------------------------------------------------------------- wave 2 fix pack A


class BandScorer:
    """A gender head for ``SpectralEmbedder`` prints (16 bands of 500 Hz): a print loudest at 1500-2000 Hz (band 3)
    is a woman, any other a man. ``weights`` has the print's size, as the real classifier's."""

    weights = np.zeros(16)

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, prints: np.ndarray) -> np.ndarray:
        self.calls += 1
        x = np.asarray(prints, dtype=np.float64).reshape(-1, 16)
        return np.where(np.argmax(x, axis=1) == 3, 0.95, 0.05)


def _hidden(folder: Path, lines: list[Line], p_female: dict[int, float] | None = None) -> Path:
    """An episode whose S15 has an own voice cut from its first two lines that dropped 6 s of another voice."""
    make_episode(folder, lines, [{"id": "S15", "gender": "male"}], p_female=p_female)
    (folder / "own_voice").mkdir()
    (folder / "own_voice" / "S15.json").write_text(json.dumps({"ranges": [[0.0, 2.0], [3.0, 5.0]]}), encoding="utf-8")
    own_voice.write_report(folder / "own_voice", {"S15": {"status": "built", "dropped_voice_s": 6.0}})
    return folder


HIDDEN = [("S15", 3.0 * i, 2.0, 1500.0 if i in (2, 5, 7) else 500.0) for i in range(9)]  # 6 lines + 3 of a woman


def test_the_gender_head_scores_lines_line_gender_json_left_out(tmp_path: Path) -> None:
    # stt.line_gender scores only speakers of unknown gender: S15 (male) has no p_female at all
    folder = _hidden(tmp_path / "ep", HIDDEN)
    scorer = BandScorer()
    splitter = _splitter(folder, BuildStub(), gender_scorer=scorer)
    assert [s.p_female for s in splitter.samples("S15")] == [0.05, 0.05, 0.95, 0.05, 0.05, 0.95, 0.05, 0.95, 0.05]
    outcome = splitter.run({"S15": voice_split.TRIGGER_HIDDEN}, heroes={})
    report = json.loads((folder / "own_voice" / "split.json").read_text(encoding="utf-8"))["speakers"]["S15"]
    assert "opposite_gender_clean" in report["decision"]["signals"]
    assert {r["start"] for r in outcome.rows} == {6000, 15000, 21000} and {r["gender"] for r in outcome.rows} == {
        "female"}
    # a print of another size (a stand-in model) is never scored; without a classifier nothing is
    assert splitter._score_vector_p_female(np.ones(4)) is None
    blind = _splitter(folder, BuildStub(), gender_scorer=BandScorer())
    blind._scorer_error, blind._gender_scorer = "missing", None
    assert blind._score_vector_p_female(np.ones(16)) is None


def test_distorted_lines_never_give_a_group_its_gender(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import stt.line_gender

    folder = _hidden(tmp_path / "ep", HIDDEN)
    shouted = {3, 6, 8}  # every line of the woman is a shout: her gender is not known
    monkeypatch.setattr(stt.line_gender, "cue_distortion_flags",
                        lambda data, cue, pos=0: ["scream_cry"] if int(cue["index"]) in shouted else [])
    splitter = _splitter(folder, BuildStub(), gender_scorer=BandScorer())
    splitter._acoustic = {"cues": {}}
    assert [s.distorted for s in splitter.samples("S15")] == [int(i + 1) in shouted for i in range(9)]
    assert all(s.p_female is None for s in splitter.samples("S15") if s.distorted)
    assert splitter.p_values("S15") == [0.05] * 6  # the shouts never count for the speaker's gender
    kept = splitter.run({"S15": voice_split.TRIGGER_HIDDEN}, heroes={})
    assert not kept.rows and not kept.handled  # no clean opposite gender: the working voice is not split


def test_reclaim_takes_one_person_once_and_needs_their_gender(tmp_path: Path) -> None:
    jeff = KnownVoice("S01", "/bank/Jeff.ru.wav#1", "male", _e(0), "Jeff Probst")
    jeff_again = KnownVoice("S12", "/bank/Jeff.ru.wav#1", "male", _v(1.0, 0.05), "Jeff Probst")  # two ids, one man
    hero, info = reclaim_known_hero(_v(1.0, 0.03), 0.05, [jeff, jeff_again])
    assert hero is jeff_again and info["reason"] == "reclaimed"  # the closer id of the one person
    assert reclaim_known_hero(_v(1.0, 0.03), 0.95, [jeff, jeff_again])[1]["reason"].startswith("gender female")
    assert reclaim_known_hero(_v(1.0, 0.03), None, [jeff, jeff_again])[1]["reason"] == "no clean gender evidence"

    folder = make_episode(tmp_path / "ep", MIXED, [{"id": "S05", "gender": "unknown"}, {"id": "S01", "gender": "male"}])
    clip = tmp_path / "Jeff.wav"
    sf.write(str(clip), _tone(2.0, 1500.0, rate=24_000), 24_000)
    from voiceover.engine_f5 import voice_id

    heroes = {"S01": {"voice": voice_id(clip), "gender": "male", "source_id": "Jeff Probst", "hero_speaker": "S01"}}
    unsure = _splitter(folder, BuildStub()).run({"S05": voice_split.TRIGGER_MIXED}, heroes=heroes)
    assert {r["kind"] for r in unsure.rows} == {"subcluster"}  # no sure gender on the 1500 Hz lines: never Jeff
    assert {r["gender"] for r in unsure.rows} == {"unknown"}  # ... and never the cluster card's gender either


def test_hidden_built_keeps_strays_and_confirms_every_other_voice_on_its_own(tmp_path: Path) -> None:
    lines: list[Line] = [("S15", 3.0 * i, 2.0, 500.0) for i in range(6)]  # the main voice, 12 s
    lines += [("S15", 30.0 + 3.0 * i, 2.0, 1500.0) for i in range(3)]  # a woman, 6 s: opposite gender
    lines += [("S15", 60.0 + 3.0 * i, 2.0, 3000.0) for i in range(3)]  # another man, 6 s: no second signal
    lines += [("S15", 100.0, 0.4, 2500.0)]  # a short stray line far from everyone (an outlier)
    folder = _hidden(tmp_path / "ep", lines)
    build = BuildStub()
    splitter = _splitter(folder, build, gender_scorer=BandScorer())
    split = split_speaker("S15", splitter.samples("S15"), trigger=voice_split.TRIGGER_HIDDEN,
                          inband=splitter.inband_for(splitter.samples("S15")), own_ranges=[(0.0, 2.0), (3.0, 5.0)])
    assert split.accepted and len(split.groups) == 2 and split.keeper == 0
    assert split.groups[1].members == [6, 7, 8]  # only the woman is split off
    assert split.groups[0].members == [0, 1, 2, 3, 4, 5, 9, 10, 11, 12]  # the other man and the stray stay
    assert [d["split"] for d in split.telemetry["decisions"]] == [True, False]
    outcome = _splitter(folder, build, gender_scorer=BandScorer()).run({"S15": voice_split.TRIGGER_HIDDEN},
                                                                       heroes={})
    assert {r["start"] for r in outcome.rows} == {30000, 33000, 36000} and not outcome.tails  # the stray: own clone

    failed = _splitter(folder, BuildStub(fail={"S15@30000"}), gender_scorer=BandScorer()).run(
        {"S15": voice_split.TRIGGER_HIDDEN}, heroes={})
    assert not failed.rows and failed.handled == {"S15"}  # the woman never goes back to the man's clone
    assert failed.tails == {(s, s + 2000): {"speaker": "S15", "gender": "female", "reason": "mixed_cluster_tail"}
                            for s in (30000, 33000, 36000)}
    assert failed.summary["S15"]["own_kept"] is True and failed.summary["S15"]["tail_lines"] == 3


def test_check_unknown_rules_of_wave_two() -> None:
    one = Selection(kept=[((0.0, 3.0), 0.9)])
    share = check_unknown(one, dropped_voice_s=1.2, total_speech_s=4.0, p_values=[])
    assert share.state == "heterogeneous" and "another voice" in share.reason  # 30% of the speech is someone else
    assert check_unknown(one, dropped_voice_s=1.2, total_speech_s=8.0, p_values=[]).state == "homogeneous"
    assert check_unknown(one, dropped_voice_s=0.9, total_speech_s=2.0, p_values=[]).state == "homogeneous"
    assert check_unknown(one, dropped_voice_s=0.0, p_values=[], distinct_spans=True).state == "heterogeneous"
    assert check_unknown(one, dropped_voice_s=0.0, p_values=[], doubt="no check").state == "insufficient"
    unchecked = check_unknown(one, dropped_voice_s=0.0, p_values=[], mixed_with=["Jeff"], mixed_confirmed=None)
    assert unchecked.state == "insufficient"  # the LLM saw two people and nothing could check it


def _unknown_episode(folder: Path, lines: list[Line], mixed_with: list[str] | None = None) -> EpisodeSplitter:
    card: dict[str, Any] = {"id": "S20", "gender": "unknown"}
    if mixed_with:
        card["mixed_with"] = mixed_with
    make_episode(folder, lines, [card])
    words = [{"text": "wonderful" * 3, "start": a, "end": a + d, "speaker": sid} for sid, a, d, _ in lines]
    (folder / "words.json").write_text(json.dumps(words), encoding="utf-8")
    return _splitter(folder, BuildStub(), gender_scorer=BandScorer())


def test_a_few_spans_of_two_voices_are_never_one_voice(tmp_path: Path) -> None:
    two = _unknown_episode(tmp_path / "two", [("S20", 0.0, 2.0, 500.0), ("S20", 3.0, 2.0, 2000.0)])
    verdict = two.judge_unknown("S20")
    assert (verdict.state, verdict.reason) == ("heterogeneous", "two unlike voices in a few spans")
    same = _unknown_episode(tmp_path / "same", [("S20", 0.0, 2.0, 500.0), ("S20", 3.0, 2.0, 500.0)])
    assert same.judge_unknown("S20").state == "homogeneous"
    named = _unknown_episode(tmp_path / "named", [("S20", 0.0, 2.0, 500.0), ("S20", 3.0, 2.0, 500.0)],
                             mixed_with=["Jeff Probst"])
    assert named.judge_unknown("S20").state == "insufficient"  # too few spans to check the LLM: not "one voice"


def test_a_small_intruder_named_by_the_llm_is_caught(tmp_path: Path) -> None:
    lines: list[Line] = [("S20", 3.0 * i, 2.0, 500.0) for i in range(4)] + [("S20", 12.0, 2.0, 2000.0)]  # 20%
    assert _unknown_episode(tmp_path / "plain", lines).judge_unknown("S20").state == "homogeneous"
    named = _unknown_episode(tmp_path / "named", lines, mixed_with=["Jeff Probst"]).judge_unknown("S20")
    assert (named.state, named.reason) == ("heterogeneous", "mixed_with confirmed in the phone band")


def test_a_line_retimed_by_hand_keeps_its_split_row(tmp_path: Path) -> None:
    folder = make_episode(tmp_path / "ep", MIXED, [{"id": "S05", "gender": "unknown"}, {"id": "S01", "gender": "male"}],
                          p_female={1: 0.1, 3: 0.12, 2: 0.9})
    (folder / "corrections.json").write_text(json.dumps({"2": {"start": 3100, "end": 5100}}), encoding="utf-8")
    outcome = _splitter(folder, BuildStub()).run({"S05": voice_split.TRIGGER_MIXED}, heroes={})
    by_start = {r["start"]: r for r in outcome.rows}
    assert 3000 not in by_start and by_start[3100]["end"] == 5100 and by_start[3100]["source_id"] == "S05@3000"
    records, skip, corrected = dub.load_records(folder)
    voiced, _ = dub.plan(records, {"female": "F", "male": "M", "unknown": "M"}, interjections="keep",
                         cue_voices={(r["start"], r["end"]): r for r in outcome.rows})
    line = next(r for r in voiced if r["source_index"] == 2)
    assert line["voice"] == by_start[3100]["voice"] and line["voice_assignment"]["kind"] == "subcluster"


def test_known_voices_skip_spans_outside_a_partial_audio(tmp_path: Path) -> None:
    folder = make_episode(tmp_path / "ep", MIXED, [{"id": "S05", "gender": "unknown"}, {"id": "S01", "gender": "male"}])
    words = [{"text": "wonderful" * 3, "start": a, "end": a + d, "speaker": sid} for sid, a, d, _ in MIXED]
    (folder / "words.json").write_text(json.dumps(words), encoding="utf-8")
    (folder / "source.json").write_text(json.dumps({"media": "m.mkv", "start": 500.0}), encoding="utf-8")
    splitter = _splitter(folder, BuildStub())
    assert splitter.known_voices({"S01": {"voice": "", "gender": "male", "source_id": "Jeff"}}) == []  # no crash


def test_close_lets_the_models_and_the_audio_go(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import stt.voice_profile

    freed: list[bool] = []
    monkeypatch.setattr(stt.voice_profile, "free_gpu_memory", lambda: freed.append(True))
    folder = make_episode(tmp_path / "ep", MIXED, [{"id": "S05", "gender": "unknown"}])
    splitter = _splitter(folder, BuildStub(), gender_scorer=BandScorer())
    splitter.samples("S05")
    assert splitter._audio is not None and splitter._print_cache and splitter._samples
    splitter.close()
    assert freed == [True] and splitter.loaded_embedder is None and splitter._gender_scorer is None
    assert splitter._audio is None and not splitter._print_cache and not splitter._samples


def test_models_that_failed_to_load_are_not_tried_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import stt.refine_speakers
    import stt.voice_audit

    tries = {"embedder": 0, "scorer": 0}

    def no_model(*_: Any) -> Any:
        tries["embedder"] += 1
        raise OSError("no weights")

    def no_scorer(*_: Any) -> Any:
        tries["scorer"] += 1
        raise OSError("no classifier")

    monkeypatch.setattr(stt.refine_speakers, "make_embedder", no_model)
    monkeypatch.setattr(stt.voice_audit, "load_gender_scorer", no_scorer)
    folder = make_episode(tmp_path / "ep", MIXED, [{"id": "S05", "gender": "unknown"}])
    splitter = EpisodeSplitter(folder, {"enabled": True, "split_mixed": True}, device="cpu")
    with pytest.raises(OSError):
        _ = splitter.embedder
    with pytest.raises(RuntimeError, match="not loaded"):
        _ = splitter.embedder
    assert splitter.embedder_failed and tries["embedder"] == 1
    assert splitter.gender_scorer is None and splitter.gender_scorer is None and tries["scorer"] == 1


def test_the_phone_band_log_marks_only_the_comparison_that_merged() -> None:
    cosines = {((0,), (1,)): 0.9, ((0,), (2,)): 0.1, ((1,), (2,)): 0.1, ((0, 1), (2,)): 0.8}
    groups, seen = merge_by_inband([[0], [1], [2]], [2.0] * 3, lambda a, b: cosines[(tuple(a), tuple(b))])
    assert groups == [[0, 1, 2]]
    assert [(r["a"], r["b"], r["inband_cos"], r["merged"]) for r in seen] == [
        (0, 1, 0.9, True), (0, 2, 0.1, False), (1, 2, 0.1, False), (0, 2, 0.8, True)]


def test_resolve_line_voice_is_what_plan_gives_every_line(monkeypatch: pytest.MonkeyPatch) -> None:
    voices = {"female": "F", "male": "M", "unknown": "M"}
    records = _records()
    records[4]["gender_changed"] = True
    records[5]["fill"] = True
    kwargs: dict[str, Any] = {"speaker_voices": {"S15": OWN}, "cue_voices": _rows(), "corrected": {7},
                              "speaker_voice_meta": {"S15": {"kind": "own", "source_id": "S15",
                                                             "reason": "own_voice_sample"}}}
    voiced, _ = dub.plan(records, voices, interjections="keep", **kwargs)
    for rec, line in zip(records, voiced):
        assert dub.resolve_line_voice(rec, voices, **kwargs) == (line["voice"], line["voice_assignment"])
    assert dub.split_row is dub._split_row  # the old private name still works

    seen: list[Any] = []
    monkeypatch.setattr(dub, "donor_gender", lambda voice, meta=None, *, donors_dir=None: seen.append(donors_dir))
    dub.resolve_line_voice(records[0], voices, speaker_voices={"S15": TWIN}, donors_dir=Path("/lib/espeech_donors"))
    assert seen == [Path("/lib/espeech_donors")]  # the speaker's donor gender is read from the library in use


def test_wave_one_kinds_get_no_split_audit_fields() -> None:
    voices = {"female": "F", "male": "M", "unknown": "M"}
    twin = {(1000, 1800): {"start": 1000, "end": 1800, "voice": TWIN, "source_id": "ref:f02_alto",
                           "gender": "female", "speaker": "S15", "reason": "no_speaker_voice"}}  # Wave 1 row
    voice, assignment = dub.resolve_line_voice(_records()[0], voices, cue_voices=twin)
    assert voice == TWIN and assignment == {"kind": "donor_twin", "source_id": "ref:f02_alto",
                                            "reason": "no_speaker_voice", "scope": "line"}
