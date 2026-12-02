"""Safe split of a mixed speaker cluster: band-pass, in-band cosine and the two-signal rule."""

from __future__ import annotations

import numpy as np
import pytest

from stt import cluster_split as cs

RATE = 16_000


def _tone(hz: float, seconds: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return np.sin(2 * np.pi * hz * t).astype(np.float32)


def test_bandpass_keeps_speech_band_and_cuts_the_edges() -> None:
    for hz, keep in ((1000.0, True), (60.0, False), (7000.0, False)):
        out = cs.bandpass_audio(_tone(hz), RATE)
        assert out.dtype == np.float32 and out.shape == (RATE // 2,)
        ratio = float(np.sqrt(np.mean(out ** 2)) / np.sqrt(np.mean(_tone(hz) ** 2)))
        assert (ratio > 0.9) if keep else (ratio < 0.1), (hz, ratio)


def test_bandpass_short_stereo_and_low_rate_signals() -> None:
    short = np.ones(10, dtype=np.float64)
    assert np.array_equal(cs.bandpass_audio(short, RATE), short.astype(np.float32))
    stereo = np.stack([_tone(1000.0), _tone(1000.0)], axis=1)
    assert cs.bandpass_audio(stereo, RATE).shape == (RATE // 2,)
    assert cs.bandpass_audio(_tone(1000.0), 6000) is None  # 3.4 kHz does not fit under 0.98 of a 3 kHz Nyquist
    assert cs.inband_cosine([_tone(1000.0)], [_tone(1000.0)], 6000, _embedder) is None  # no silent full-band check
    out = cs.bandpass_audio(_tone(1000.0), 8000)
    assert out is not None and np.all(np.isfinite(out))


def _embedder(clip: np.ndarray, rate: int) -> np.ndarray:
    """A fake print: the clip's level split into low / high halves of the spectrum."""
    spectrum = np.abs(np.fft.rfft(clip))
    half = len(spectrum) // 8
    return np.array([spectrum[:half].sum(), spectrum[half:].sum(), 0.0])


def test_inband_cosine_is_none_without_clips_and_high_for_one_voice() -> None:
    assert cs.inband_cosine([], [_tone(1000.0)], RATE, _embedder) is None
    assert cs.inband_cosine([_tone(1000.0)], [_tone(1000.0)], RATE, lambda c, r: np.zeros(3)) is None
    same = cs.inband_cosine([_tone(1000.0)], [_tone(1000.0) + 0.3 * _tone(50.0)], RATE, _embedder)
    assert same is not None and same > 0.99  # the hum below the band does not count


def test_inband_filter_hides_the_channel_difference() -> None:
    """The S10 case: one voice, one clip with a strong low hum (field microphone): full band they differ."""
    seen: list[np.ndarray] = []

    def embed(clip: np.ndarray, rate: int) -> np.ndarray:
        seen.append(clip)
        return _embedder(clip, rate)

    studio, field = _tone(1500.0), _tone(1500.0) + 3.0 * _tone(80.0)
    full = _embedder(studio, RATE) @ _embedder(field, RATE)
    assert cs.inband_cosine([studio], [field], RATE, embed) > 0.99 and len(seen) == 2
    assert full / (np.linalg.norm(_embedder(studio, RATE)) * np.linalg.norm(_embedder(field, RATE))) < 0.9


@pytest.mark.parametrize("inband", [0.80, 0.56])
def test_same_voice_in_phone_band_never_splits(inband: float) -> None:
    d = cs.should_split_cluster(inband_cos=inband, sub_durations_s=(20.0, 20.0), clean_gender_probs=(0.95, 0.05),
                                llm_mixed=True)
    assert not d.split and d.reason == "same voice in phone band"


def test_one_signal_is_not_enough() -> None:
    d = cs.should_split_cluster(inband_cos=0.30, sub_durations_s=(20.0, 10.0))
    assert not d.split and d.reason == "needs second independent signal" and d.signals == []


def test_short_or_small_halves_never_split() -> None:
    assert not cs.should_split_cluster(inband_cos=0.2, sub_durations_s=(20.0, 2.5), llm_mixed=True).split
    assert not cs.should_split_cluster(inband_cos=0.2, sub_durations_s=(40.0, 5.0), llm_mixed=True).split  # 11 %
    assert not cs.should_split_cluster(inband_cos=None, sub_durations_s=(20.0, 20.0), llm_mixed=True).split
    assert not cs.should_split_cluster(inband_cos=float("nan"), sub_durations_s=(20.0, 20.0), llm_mixed=True).split


def test_each_second_signal_splits() -> None:
    base = {"inband_cos": 0.40, "sub_durations_s": (12.0, 8.0)}
    cases = [
        ({"clean_gender_probs": (0.9, 0.1)}, "opposite_gender_clean"),
        ({"sdh_labels": ({"JEFF"}, {"sandra"})}, "sdh_labels"),
        ({"llm_mixed_with": ["S09"]}, "llm_mixed_with"),
        ({"llm_mixed": True}, "llm_mixed_with"),
        ({"known_matches": (("Jeff Probst", 0.80), ("", 0.0))}, "known_season_person"),
        ({"known_matches": (("Jeff Probst", 0.80), ("Sandra", 0.75))}, "known_season_person"),
        ({"known_matches": (("Jeff Probst", 0.80), ("Jeff Probst", 0.65))}, "known_season_person"),
    ]
    for extra, signal in cases:
        d = cs.should_split_cluster(**base, **extra)
        assert d.split and d.signals == [signal], (extra, d)


def test_weak_second_signals_do_not_count() -> None:
    base = {"inband_cos": 0.40, "sub_durations_s": (12.0, 8.0)}
    weak = [
        {"clean_gender_probs": (0.8, 0.1)},
        {"clean_gender_probs": (0.9, None)},
        {"sdh_labels": ({"jeff"}, {"JEFF", "sandra"})},
        {"sdh_labels": ({"jeff"}, set())},
        {"llm_mixed_with": ["", "  "]},
        {"known_matches": (("Jeff Probst", 0.70), None)},
        {"known_matches": (("Jeff Probst", 0.80), None)},  # the other half was never scored
        {"known_matches": (("Jeff Probst", 0.80), ("Jeff Probst", 0.75))},
    ]
    for extra in weak:
        assert not cs.should_split_cluster(**base, **extra).split, extra


def test_several_signals_are_all_listed() -> None:
    d = cs.should_split_cluster(inband_cos=0.1, sub_durations_s=(5.0, 5.0), clean_gender_probs=(0.05, 0.95),
                                sdh_labels=({"a"}, {"b"}), llm_mixed_with=["S09"])
    assert d.split and d.signals == ["opposite_gender_clean", "sdh_labels", "llm_mixed_with"]
    assert d.inband_cos == 0.1


@pytest.mark.parametrize("kwargs", [{"order": 0}, {"sample_rate": 0}, {"low_hz": float("nan")},
                                    {"high_hz": float("inf")}, {"low_hz": 0.0}, {"low_hz": 3400.0, "high_hz": 300.0}])
def test_bandpass_rejects_bad_parameters(kwargs: dict) -> None:
    args = {"sample_rate": RATE, **kwargs}
    with pytest.raises(ValueError):
        cs.bandpass_audio(_tone(1000.0), **args)


def test_bandpass_mono_shapes_and_non_finite_samples() -> None:
    tone = _tone(1000.0)
    assert cs.bandpass_audio(np.float32(1.0), RATE).shape == (0,)
    assert cs.bandpass_audio(np.zeros((2, 0)), RATE).shape == (0,)
    channels_first = np.stack([tone, tone])
    assert cs.bandpass_audio(channels_first, RATE).shape == (RATE // 2,)
    assert cs.bandpass_audio(channels_first.T, RATE).shape == (RATE // 2,)
    cube = np.broadcast_to(tone[None, :, None], (2, len(tone), 3)).copy()
    assert cs.bandpass_audio(cube, RATE).shape == (RATE // 2,)
    dirty = tone.copy()
    dirty[::50] = np.nan
    dirty[1::97] = np.inf
    out = cs.bandpass_audio(dirty, RATE)
    assert out is not None and np.all(np.isfinite(out))


def test_inband_cosine_skips_all_nan_clips_and_weights_by_length() -> None:
    nan_clip = np.full(RATE // 2, np.nan, dtype=np.float32)
    assert cs.inband_cosine([nan_clip], [_tone(1000.0)], RATE, _embedder) is None

    def embed(clip: np.ndarray, rate: int) -> np.ndarray:
        return np.array([1.0, 0.0]) if len(clip) > RATE else np.array([0.0, 1.0])

    long_a, short_b = _tone(1000.0, 3.0), _tone(1000.0, 0.5)
    cos = cs.inband_cosine([long_a, short_b], [long_a], RATE, embed)
    # weights 6:1 -> mean (6, 1)/|.|: cosine to (1, 0) is 6/sqrt(37), not 1/sqrt(2) of an unweighted mean
    assert cos == pytest.approx(6 / np.sqrt(37), abs=1e-6)


def test_non_finite_signals_never_split() -> None:
    base = {"inband_cos": 0.40, "sub_durations_s": (12.0, 8.0)}
    assert not cs.should_split_cluster(inband_cos=float("inf"), sub_durations_s=(12.0, 8.0), llm_mixed=True).split
    assert not cs.should_split_cluster(inband_cos=0.4, sub_durations_s=(float("nan"), 8.0), llm_mixed=True).split
    assert not cs.should_split_cluster(inband_cos=0.4, sub_durations_s=(float("inf"), 8.0), llm_mixed=True).split
    for extra in ({"clean_gender_probs": (float("nan"), 0.05)}, {"clean_gender_probs": (0.95, float("nan"))},
                  {"known_matches": (("Jeff", float("nan")), ("", 0.0))},
                  {"known_matches": (("Jeff", 0.9), ("Sandra", float("nan")))},
                  {"known_matches": (("  ", 0.9), ("", 0.0))},
                  {"llm_mixed_with": [None, "", "  "]},
                  {"sdh_labels": ({None}, {"jeff"})}):
        assert not cs.should_split_cluster(**base, **extra).split, extra
    assert cs.should_split_cluster(**base, sdh_labels=({None, "a"}, {"b"})).signals == ["sdh_labels"]
    assert cs.should_split_cluster(**base, llm_mixed_with=[None, "S09"]).signals == ["llm_mixed_with"]
