"""Manner-of-speech measures (stt.ref_quality) and the soft reference rank of stt.voice_bank, on synthetic audio."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from stt import voice_bank
from stt.ref_quality import (calmness, count_syllables, is_reunion_episode, manner_similarity, measure_speech_manner,
                             yin_f0)

RATE = 16_000


def _voice(f0: np.ndarray, amplitude: np.ndarray) -> np.ndarray:
    """A voiced, harmonic signal following a pitch track (Hz) and an amplitude track, both per sample."""
    phase = 2 * np.pi * np.cumsum(f0) / RATE
    wave = sum(np.sin(k * phase) / k for k in range(1, 6))
    return (0.2 * amplitude * wave).astype(np.float32)


def calm_speech(seconds: float = 8.0, base: float = 120.0) -> np.ndarray:
    """Even speech: pitch within half a semitone, syllable pulses without silences."""
    t = np.arange(int(seconds * RATE)) / RATE
    f0 = base * 2 ** (0.5 * np.sin(2 * np.pi * 0.3 * t) / 12)
    return _voice(f0, 0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 2 * t)))


def rough_speech(seconds: float = 8.0) -> np.ndarray:
    """Shouts and mumbles: pitch jumping by an octave, loudness jumping by ~20 dB, four torn pauses."""
    t = np.arange(int(seconds * RATE)) / RATE
    step = (t // 0.5).astype(int)
    f0 = np.array([110.0, 260.0, 150.0, 320.0])[step % 4]
    amplitude = np.where(step % 2 == 0, 1.0, 0.1)
    for start in (1.5, 3.2, 5.0, 6.6):
        amplitude[(t >= start) & (t < start + 0.5)] = 0.0
    return _voice(f0, amplitude)


# --- episode kind -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("episode, expected", [
    ("Survivor - S20E15 - Heroes vs. Villains Reunion", True),
    ("Survivor - S01E14 - The Reunion", True),
    ("survivor s45e14 REUNION show", True),
    ("Survivor S40E14 Live Finale", True),
    ("Survivor S41E13 After Show", True),
    ("Survivor - S20E07 - I'm Not a Good Villain", False),
    ("Survivor - S01E13 - Finale", False),  # the game part of a finale is filmed on the island
    ("", False),
    (None, False),
])
def test_is_reunion_episode(episode: str | None, expected: bool) -> None:
    assert is_reunion_episode(episode) is expected


def test_count_syllables_english_and_russian() -> None:
    assert count_syllables("I came here to win") == 5
    assert count_syllables("Survivor") == 3
    assert count_syllables("Я пришёл сюда выиграть") == 8
    assert count_syllables("") == 0


# --- pitch and manner ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("f0", [85.0, 120.0, 210.0, 330.0])
def test_yin_finds_the_pitch(f0: float) -> None:
    track = yin_f0(_voice(np.full(RATE, f0), np.ones(RATE)))
    assert abs(float(np.nanmedian(track)) - f0) < 0.02 * f0


def test_calm_speech_is_calm_and_rough_speech_is_not() -> None:
    calm = measure_speech_manner(calm_speech(), RATE)
    rough = measure_speech_manner(rough_speech(), RATE)
    assert abs(calm["f0_median_hz"] - 120) < 5
    assert calm["f0_iqr_semitones"] < 1.5 < 6.0 < rough["f0_iqr_semitones"]
    assert calm["rms_p90_p10_db"] < rough["rms_p90_p10_db"]
    assert calm["internal_pause_count"] == 0 and rough["internal_pause_count"] == 4
    assert calm["speech_ratio"] > 0.95 > 0.85 > rough["speech_ratio"]
    assert calm["calmness_score"] > 0.9 and rough["calmness_score"] < 0.35


def test_manner_ignores_padding_and_stereo_and_other_rates() -> None:
    base = measure_speech_manner(calm_speech(), RATE)
    padded = np.concatenate([np.zeros(RATE // 2, np.float32), calm_speech(), np.zeros(RATE, np.float32)])
    assert measure_speech_manner(padded, RATE)["internal_pause_count"] == 0
    assert measure_speech_manner(padded, RATE)["calmness_score"] == pytest.approx(base["calmness_score"], abs=0.02)
    stereo = np.stack([calm_speech(), calm_speech()])
    assert measure_speech_manner(stereo, RATE)["f0_median_hz"] == pytest.approx(base["f0_median_hz"], abs=1)
    from scipy.signal import resample_poly

    at_24k = resample_poly(calm_speech(), 3, 2)
    assert measure_speech_manner(at_24k, 24_000)["f0_median_hz"] == pytest.approx(base["f0_median_hz"], abs=2)


def test_tempo_from_text() -> None:
    manner = measure_speech_manner(calm_speech(seconds=4.0), RATE, "one two three four five six seven eight")
    assert manner["speech_s"] == pytest.approx(4.0, abs=0.1)
    assert manner["syllables_per_sec"] == pytest.approx(count_syllables("one two three four five six seven eight") / 4,
                                                        rel=0.05)
    assert math.isnan(measure_speech_manner(calm_speech(seconds=4.0), RATE)["syllables_per_sec"])


@pytest.mark.parametrize("audio", [np.zeros(4 * RATE, np.float32), np.array([], np.float32),
                                   np.full(RATE, np.nan, np.float32)])
def test_silent_or_broken_audio_has_zero_calmness(audio: np.ndarray) -> None:
    manner = measure_speech_manner(audio, RATE, "words")
    assert manner["calmness_score"] == 0.0 and manner["speech_s"] == 0.0
    assert math.isnan(manner["f0_median_hz"])


def test_calmness_of_unknown_parts_is_neutral() -> None:
    assert calmness({}) == pytest.approx(0.5)
    assert 0.0 <= calmness({"f0_iqr_semitones": 20, "rms_p90_p10_db": 40, "speech_ratio": 0.1,
                            "internal_pause_count": 9}) <= 0.01


# --- Selectel manner similarity -----------------------------------------------------------------------------------

def _manner(f0: float = 150.0, iqr: float = 3.0, dynamics: float = 18.0, tempo: float | None = 5.0) -> dict[str, float]:
    return {"f0_median_hz": f0, "f0_iqr_semitones": iqr, "rms_p90_p10_db": dynamics,
            "syllables_per_sec": math.nan if tempo is None else tempo}


def test_manner_similarity_identical_is_one_and_far_is_low() -> None:
    assert manner_similarity(_manner(), _manner()) == 1.0
    far = manner_similarity(_manner(), _manner(f0=300.0, iqr=9.0, dynamics=32.0, tempo=10.0))
    assert far < 0.05


def test_manner_similarity_orders_by_closeness() -> None:
    ref = _manner()
    close = manner_similarity(ref, _manner(f0=160.0, iqr=3.5, tempo=5.5))
    farther = manner_similarity(ref, _manner(f0=200.0, iqr=6.0, tempo=7.5))
    assert 1.0 > close > farther > 0.0
    # pitch counts in semitones: an octave up is as far as an octave down
    up = manner_similarity(ref, _manner(f0=300.0))
    down = manner_similarity(ref, _manner(f0=75.0))
    assert up == pytest.approx(down, abs=1e-3)


def test_manner_similarity_skips_missing_parts() -> None:
    no_tempo = manner_similarity(_manner(tempo=None), _manner(tempo=12.0))
    assert no_tempo == 1.0  # the tempo is unknown on one side, the rest is identical
    assert manner_similarity({}, _manner()) == 0.0
    assert manner_similarity(_manner(), {"f0_median_hz": math.nan}) == 0.0


def test_manner_similarity_on_audio() -> None:
    ref = measure_speech_manner(calm_speech(base=120.0), RATE)
    same = measure_speech_manner(calm_speech(base=125.0), RATE)
    other = measure_speech_manner(rough_speech(), RATE)
    assert manner_similarity(ref, same) > 0.9 > 0.3 > manner_similarity(ref, other)


# --- soft rank of voice_bank --------------------------------------------------------------------------------------

ORDINARY, REUNION = "Survivor - S20E07 - I'm Not a Good Villain", "Survivor - S20E15 - Heroes vs. Villains Reunion"


def _cand(episode: str, score: float, music_db: float, calm: float | None) -> dict[str, Any]:
    return {"episode": episode, "score": score, "music_db": music_db, "calmness": calm}


def test_music_penalty_keeps_clean_first_within_an_episode_kind() -> None:
    assert voice_bank.music_penalty(-30.0) == 0.0
    assert voice_bank.music_penalty(-20.0) == pytest.approx(voice_bank.MUSIC_STEP)
    assert voice_bank.music_penalty(-10.0) > voice_bank.music_penalty(-17.0) > 0
    clean, loud = _cand(ORDINARY, 0.85, -25.0, 0.8), _cand(ORDINARY, 0.88, -12.0, 0.8)
    assert voice_bank.candidate_rank(clean) > voice_bank.candidate_rank(loud)


@pytest.mark.parametrize("music_db", [-17.0, -12.0, -10.0])
def test_calm_ordinary_clip_beats_reunion_hall(music_db: float) -> None:
    """Blind test 29.11: an ordinary-episode clip with -10..-17 dB music won over the echoing reunion hall."""
    ordinary = _cand(ORDINARY, 0.86, music_db, 0.8)
    reunion = _cand(REUNION, 0.88, -40.0, 0.85)
    assert voice_bank.candidate_rank(ordinary) > voice_bank.candidate_rank(reunion)


def test_rough_ordinary_clip_loses_to_calm_reunion() -> None:
    """Richard Hatch (29.11): the game clip without echo but with jumping emotions and pauses lost."""
    rough = _cand(ORDINARY, 0.88, -15.0, 0.4)
    reunion = _cand(REUNION, 0.86, -41.0, 0.8)
    assert voice_bank.candidate_rank(reunion) > voice_bank.candidate_rank(rough)


def test_reunion_is_not_banned() -> None:
    """A reunion clip still wins over an ordinary one whose music is louder than the voice, or a much weaker likeness."""
    reunion = _cand(REUNION, 0.85, -40.0, 0.9)
    assert voice_bank.candidate_rank(reunion) > voice_bank.candidate_rank(_cand(ORDINARY, 0.85, 6.0, 0.9))
    assert voice_bank.candidate_rank(reunion) > voice_bank.candidate_rank(_cand(ORDINARY, 0.62, -25.0, 0.9))


def test_rank_without_calmness_has_no_calm_penalty() -> None:
    assert voice_bank.calm_penalty(None) == 0.0
    assert voice_bank.calm_penalty(voice_bank.CALM_OK) == 0.0
    assert voice_bank.calm_penalty(voice_bank.CALM_OK - 0.1) == pytest.approx(0.1 * voice_bank.CALM_WEIGHT)
    assert voice_bank.candidate_rank(_cand(ORDINARY, 0.8, -30.0, None)) == 0.8


def test_separation_pool_adds_ordinary_clips_when_reunion_leads() -> None:
    pool = [{"episode": REUNION, "score": 0.95 - i / 100} for i in range(10)]
    pool += [{"episode": ORDINARY, "score": 0.80 - i / 100} for i in range(12)]
    first = voice_bank.separation_pool(pool, 8)
    assert first[:8] == pool[:8]
    assert [c["episode"] for c in first[8:]] == [ORDINARY] * 8
    plain = [{"episode": ORDINARY, "score": 0.9 - i / 100} for i in range(12)]
    assert voice_bank.separation_pool(plain, 8) == plain[:8]  # a season without a reunion: as before


def test_is_settled_needs_clean_ordinary() -> None:
    assert voice_bank.is_settled({"episode": ORDINARY, "music_db": -25.0})
    assert voice_bank.is_settled({"episode": ORDINARY, "music_db": -25.0, "calmness": 0.9})
    assert not voice_bank.is_settled({"episode": ORDINARY, "music_db": -25.0, "calmness": 0.3})
    assert not voice_bank.is_settled({"episode": REUNION, "music_db": -40.0})
    assert not voice_bank.is_settled({"episode": ORDINARY, "music_db": -12.0})


# --- export_references end to end (fake models) -------------------------------------------------------------------

@pytest.fixture
def two_episodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[voice_bank.VoiceBank, Path, dict[str, Any]]:
    """One person with a solo stretch in an ordinary episode and one in the reunion; the separator gives each episode
    its own vocals and music level (``state[episode]``)."""
    import stt.separate

    bank = voice_bank.VoiceBank(tmp_path / "Season 20.voices.json")
    state: dict[str, Any] = {}
    for episode in (ORDINARY, REUNION):
        folder = tmp_path / episode
        folder.mkdir()
        sf.write(folder / "audio.wav", calm_speech(seconds=12.0), RATE)
        records = [{"start": 0, "end": 8000, "speaker": "S1", "text": ["I came here to win this game"]}]
        (folder / "subs.en.json").write_text(json.dumps(records), encoding="utf-8")
        (folder / "source.json").write_text(json.dumps({"media": episode}), encoding="utf-8")
        bank.prints.append({"episode": episode, "speaker": "S1", "name": "Rob Mariano",
                            "embedding": [1.0, 0.0], "speech_s": 30.0})
    current = {"episode": ""}

    class Embedder:
        def __call__(self, audio: np.ndarray, rate: int) -> np.ndarray:
            return np.array([1.0, 0.0]) if current["episode"] == REUNION else np.array([0.97, 0.243])

    class Separator:
        rate = RATE

        def __call__(self, stereo: np.ndarray) -> tuple[np.ndarray, float]:
            vocals, music_db = state[current["episode"]]
            return np.stack([vocals, vocals]), music_db

    def read(media: str, *args: Any) -> np.ndarray:
        current["episode"] = media
        return np.stack([calm_speech(), calm_speech()])

    monkeypatch.setattr(voice_bank, "SegmentEmbedder", lambda device: Embedder())
    monkeypatch.setattr(stt.separate, "VocalSeparator", lambda device: Separator())
    monkeypatch.setattr(voice_bank, "_read_media", read)
    monkeypatch.setattr(voice_bank, "_window_scores", lambda *args: [0.9])
    monkeypatch.setattr(voice_bank, "load_transcriber", lambda device: object())
    monkeypatch.setattr(voice_bank, "transcribe_clip", lambda *args: "words")
    return bank, tmp_path / "refs", state


def test_export_prefers_calm_ordinary_clip_over_reunion(
    two_episodes: tuple[voice_bank.VoiceBank, Path, dict[str, Any]],
) -> None:
    bank, refs, state = two_episodes
    state[ORDINARY] = (calm_speech(), -12.0)
    state[REUNION] = (calm_speech(), -41.0)
    trace: list[dict[str, Any]] = []
    index = voice_bank.export_references(bank, refs, "cpu", stitch=False, trace=trace)
    assert index[0]["episode"] == ORDINARY
    assert index[0]["calmness"] > 0.9 and index[0]["rank"] == pytest.approx(voice_bank.candidate_rank(index[0]))
    assert {t["episode"] for t in trace} == {ORDINARY, REUNION} and all(t["out"] is None for t in trace)
    assert next(t for t in trace if t["episode"] == REUNION)["reunion"] is True


def test_export_keeps_calm_reunion_over_rough_game_clip(
    two_episodes: tuple[voice_bank.VoiceBank, Path, dict[str, Any]],
) -> None:
    bank, refs, state = two_episodes
    state[ORDINARY] = (rough_speech(), -15.0)
    state[REUNION] = (calm_speech(), -41.0)
    index = voice_bank.export_references(bank, refs, "cpu", stitch=False)
    assert index[0]["episode"] == REUNION


def test_manner_similarity_keeps_zero_spreads() -> None:
    steady = {"f0_median_hz": 180.0, "f0_iqr_semitones": 0.0, "rms_p90_p10_db": 0.0}
    expressive = {"f0_median_hz": 180.0, "f0_iqr_semitones": 7.0, "rms_p90_p10_db": 18.0}
    assert manner_similarity(steady, steady) == 1.0
    # Zero spread must count as an actual measurement (not missing), lowering similarity well below 1.0.
    assert manner_similarity(steady, expressive) < 0.6
    assert manner_similarity({"f0_iqr_semitones": 0.0}, {"f0_iqr_semitones": 0.0}) == 1.0


def test_int16_pcm_and_edge_inputs_in_measure_speech_manner() -> None:
    f_clip = calm_speech(seconds=4.0)
    i16_clip = np.round(f_clip * 32768.0).astype(np.int16)
    i32_clip = np.round(f_clip * 2147483647.0).astype(np.int32)
    mf = measure_speech_manner(f_clip, RATE, "Hello world")
    mi = measure_speech_manner(i16_clip, RATE, "Hello world")
    mi32 = measure_speech_manner(i32_clip, RATE, "Hello world")
    assert mi["calmness_score"] == pytest.approx(mf["calmness_score"], abs=0.02)
    assert mi["f0_median_hz"] == pytest.approx(mf["f0_median_hz"], abs=1.0)
    assert mi32["calmness_score"] == pytest.approx(mf["calmness_score"], abs=0.02)
    assert mi32["f0_median_hz"] == pytest.approx(mf["f0_median_hz"], abs=1.0)
    # Quiet int16 (~-70 dBFS) must match float32 and be treated as silence, not active speech.
    quiet_f = np.full(RATE, 3e-4, dtype=np.float32)
    quiet_i16 = np.round(quiet_f * 32768.0).astype(np.int16)
    assert measure_speech_manner(quiet_f, RATE)["calmness_score"] == 0.0
    assert measure_speech_manner(quiet_i16, RATE)["calmness_score"] == 0.0
    # Edge inputs: <100 ms, inf, pure white noise (no F0), and sample-major stereo (n, 2).
    assert measure_speech_manner(f_clip[: int(0.05 * RATE)], RATE)["calmness_score"] == 0.0
    bad = f_clip.copy()
    bad[10] = np.inf
    assert measure_speech_manner(bad, RATE)["calmness_score"] == 0.0
    noise = np.random.default_rng(7).normal(0, 0.1, 2 * RATE).astype(np.float32)
    mn = measure_speech_manner(noise, RATE)
    assert np.isnan(mn["f0_median_hz"]) and 0.0 <= mn["calmness_score"] <= 1.0
    stereo_sample_major = np.stack([f_clip, f_clip], axis=1)
    ms = measure_speech_manner(stereo_sample_major, RATE, "Hello world")
    assert ms["calmness_score"] == pytest.approx(mf["calmness_score"], abs=1e-4)


def test_deep_search_does_not_stop_early_on_rough_clean_clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When the first candidate is clean-music ordinary but rough, deep search still inspects calmer candidates."""
    import stt.separate

    bank = voice_bank.VoiceBank(tmp_path / "Season 51.voices.json")
    folder = tmp_path / ORDINARY
    folder.mkdir()
    sf.write(folder / "audio.wav", calm_speech(seconds=40.0), RATE)
    # 3 solo stretches: stretch 0 (top score) is rough, stretch 2 (beyond SEPARATE_TOP=1) is calm.
    records = [
        {"start": 0, "end": 8000, "speaker": "S1", "text": ["Rough clip one"]},
        {"start": 10000, "end": 18000, "speaker": "S1", "text": ["Rough clip two"]},
        {"start": 20000, "end": 28000, "speaker": "S1", "text": ["Calm clip three"]},
    ]
    (folder / "subs.en.json").write_text(json.dumps(records), encoding="utf-8")
    (folder / "source.json").write_text(json.dumps({"media": ORDINARY}), encoding="utf-8")
    bank.prints.append({"episode": ORDINARY, "speaker": "S1", "name": "Test Person",
                        "embedding": [1.0, 0.0], "speech_s": 30.0})

    scores = iter([0.92, 0.90, 0.89])

    class Embedder:
        def __call__(self, audio: np.ndarray, rate: int) -> np.ndarray:
            s = next(scores, 0.85)
            return np.array([s, float(np.sqrt(max(0.0, 1.0 - s * s)))])

    starts_seen: list[float] = []

    def read(media: str, start: float, *args: Any) -> np.ndarray:
        starts_seen.append(start)
        sig = calm_speech() if start >= 19.0 else rough_speech()
        return np.stack([sig, sig])

    class Separator:
        rate = RATE

        def __call__(self, stereo: np.ndarray) -> tuple[np.ndarray, float]:
            return stereo, -30.0  # quiet music for all 3

    monkeypatch.setattr(voice_bank, "SEPARATE_TOP", 1)
    monkeypatch.setattr(voice_bank, "SegmentEmbedder", lambda device: Embedder())
    monkeypatch.setattr(stt.separate, "VocalSeparator", lambda device: Separator())
    monkeypatch.setattr(voice_bank, "_read_media", read)
    monkeypatch.setattr(voice_bank, "_window_scores", lambda *args: [0.9])
    monkeypatch.setattr(voice_bank, "load_transcriber", lambda device: object())
    monkeypatch.setattr(voice_bank, "transcribe_clip", lambda *args: "words")

    index = voice_bank.export_references(bank, tmp_path / "refs", "cpu", stitch=False, search_top=3)
    assert index[0]["start"] == pytest.approx(20.0, abs=0.1)
    assert len(starts_seen) == 3


def test_deep_search_stops_early_when_first_clip_is_calm_and_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the top ordinary candidate is already clean and calm, deeper lower-similarity candidates are skipped."""
    import stt.separate

    bank = voice_bank.VoiceBank(tmp_path / "Season 51.voices.json")
    folder = tmp_path / ORDINARY
    folder.mkdir()
    sf.write(folder / "audio.wav", calm_speech(seconds=40.0), RATE)
    records = [
        {"start": 0, "end": 8000, "speaker": "S1", "text": ["Calm clip one"]},
        {"start": 10000, "end": 18000, "speaker": "S1", "text": ["Calm clip two"]},
        {"start": 20000, "end": 28000, "speaker": "S1", "text": ["Calm clip three"]},
    ]
    (folder / "subs.en.json").write_text(json.dumps(records), encoding="utf-8")
    (folder / "source.json").write_text(json.dumps({"media": ORDINARY}), encoding="utf-8")
    bank.prints.append({"episode": ORDINARY, "speaker": "S1", "name": "Test Person",
                        "embedding": [1.0, 0.0], "speech_s": 30.0})

    scores = iter([0.95, 0.85, 0.80])

    class Embedder:
        def __call__(self, audio: np.ndarray, rate: int) -> np.ndarray:
            s = next(scores, 0.75)
            return np.array([s, float(np.sqrt(max(0.0, 1.0 - s * s)))])

    starts_seen: list[float] = []

    def read(media: str, start: float, *args: Any) -> np.ndarray:
        starts_seen.append(start)
        sig = calm_speech()
        return np.stack([sig, sig])

    class Separator:
        rate = RATE

        def __call__(self, stereo: np.ndarray) -> tuple[np.ndarray, float]:
            return stereo, -30.0

    monkeypatch.setattr(voice_bank, "SEPARATE_TOP", 1)
    monkeypatch.setattr(voice_bank, "SegmentEmbedder", lambda device: Embedder())
    monkeypatch.setattr(stt.separate, "VocalSeparator", lambda device: Separator())
    monkeypatch.setattr(voice_bank, "_read_media", read)
    monkeypatch.setattr(voice_bank, "_window_scores", lambda *args: [0.95])
    monkeypatch.setattr(voice_bank, "load_transcriber", lambda device: object())
    monkeypatch.setattr(voice_bank, "transcribe_clip", lambda *args: "words")

    index = voice_bank.export_references(bank, tmp_path / "refs", "cpu", stitch=False, search_top=3)
    assert index[0]["start"] == pytest.approx(0.0, abs=0.1)
    assert len(starts_seen) == 1
