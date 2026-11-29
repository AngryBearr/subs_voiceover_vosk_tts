"""Opt-in dynamics follows relative English contrast without swallowing a longer Russian line."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from stt import mix as mixer
from stt.episode_media import MediaMixin
from tests.test_stt_mix import _whole_track_mix


RATE = 1000


def _levels() -> tuple[np.ndarray, np.ndarray]:
    voice = np.full(24 * RATE, 0.1, np.float32)
    # Quiet segment at -6 dB below median (0.05 vs 0.1), loud segment at +14 dB (0.5 vs 0.1).
    reference = np.repeat(np.array([0.05, 0.1, 0.5], np.float32), 8 * RATE)
    return voice, reference


def _gain(out: np.ndarray, voice: np.ndarray) -> np.ndarray:
    return 20 * np.log10(out / voice)


def test_quiet_loud_and_hard_bounds() -> None:
    voice, ref = _levels()
    gain = _gain(mixer.match_voice_dynamics(voice, ref, RATE, strength=0.75), voice)
    assert -4.00001 <= gain.min() < -3.9
    assert 2.9 < gain.max() <= 3.00001
    assert abs(gain[12 * RATE]) < 0.01
    # Default strength=0.6 still attenuates a -6 dB whisper strongly (~-3.6 dB) and caps loud boosts at +3 dB.
    default_gain = _gain(mixer.match_voice_dynamics(voice, ref, RATE), voice)
    assert -3.7 <= default_gain.min() <= -3.5
    assert 2.9 < default_gain.max() <= 3.00001
    # Recording-level differences are not a reason to turn the Russian track up or down.
    same_contrast = mixer.match_voice_dynamics(voice, np.full_like(voice, 0.5), RATE)
    np.testing.assert_array_equal(same_contrast, voice)


def test_existing_voice_contrast_is_not_applied_twice() -> None:
    _, ref = _levels()
    voice = ref * 0.3
    np.testing.assert_allclose(mixer.match_voice_dynamics(voice, ref, RATE), voice, atol=1e-7)


def test_reference_dropout_and_short_reference_protect_russian_tail() -> None:
    voice = np.full(20 * RATE, 0.1, np.float32)
    ref = np.full_like(voice, 0.2)
    ref[4 * RATE:7 * RATE] *= 0.5  # -6 dB whisper
    ref[14 * RATE:] = 0
    out = mixer.match_voice_dynamics(voice, ref, RATE)
    assert _gain(out, voice)[6 * RATE] < -3
    np.testing.assert_allclose(out[17 * RATE:], voice[17 * RATE:], atol=2e-6)
    short = mixer.match_voice_dynamics(voice, ref[:14 * RATE], RATE)
    np.testing.assert_allclose(short, out, atol=1e-7)


def test_english_fade_tail_and_long_russian_tail_do_not_swing_gain() -> None:
    """Fading English tail (-10 dB before silence) must not bias the median upward or deeply dip Russian speech."""
    voice = np.full(6 * RATE, 0.1, np.float32)
    ref = np.concatenate([
        np.full(3 * RATE, 0.2, np.float32),
        np.full(1 * RATE, 0.2 * 10 ** (-10.0 / 20.0), np.float32),
        np.zeros(2 * RATE, np.float32),
    ])
    gain = _gain(mixer.match_voice_dynamics(voice, ref, RATE), voice)
    # Normal speech (first 2 s) stays unbiased near 0 dB despite 2 s of trailing English silence.
    assert abs(float(gain[RATE])) < 0.05
    # Fading English tail (-10 dB) causes at most a mild ~1.1 dB dip, never a -3 dB plunge.
    assert gain.min() > -1.2
    assert gain.max() < 0.05


def test_smooth_gain_has_no_steps_at_reference_changes() -> None:
    voice, ref = _levels()
    gain = _gain(mixer.match_voice_dynamics(voice, ref, RATE), voice)
    assert np.max(np.abs(np.diff(gain))) < 0.012  # under 0.012 dB/sample even on this 1 kHz grid
    for seam in (8 * RATE, 16 * RATE):
        assert abs(float(gain[seam] - gain[seam - 1])) < 0.012


@pytest.mark.parametrize("block", [997, 37])
def test_stereo_block_boundaries_and_bounded_scratch(block: int, monkeypatch: pytest.MonkeyPatch) -> None:
    voice, ref = _levels()
    stereo = np.stack([ref * 0.5, ref * 1.5], axis=1)
    want = mixer.match_voice_dynamics(voice, ref, RATE)
    monkeypatch.setattr(mixer, "MIX_BLOCK", block)
    cumsum = np.cumsum
    calls: list[int] = []

    def bounded(data: np.ndarray, *args: Any, **kwargs: Any) -> np.ndarray:
        calls.append(len(data))
        assert len(data) <= block + round(RATE * 0.15) + 1
        return cumsum(data, *args, **kwargs)

    monkeypatch.setattr(np, "cumsum", bounded)
    out = mixer.match_voice_dynamics(voice, stereo, RATE)
    np.testing.assert_allclose(out, want, atol=1e-7)
    work = voice.copy()
    assert mixer.match_voice_dynamics(work, stereo, RATE, inplace=True) is work
    np.testing.assert_array_equal(work, out)
    assert len(calls) > 10


@pytest.mark.parametrize("length", [0, 1, 20, 2000])
def test_empty_and_silent_inputs(length: int) -> None:
    silent = np.zeros(length, np.float32)
    np.testing.assert_array_equal(mixer.match_voice_dynamics(silent, silent, RATE), silent)
    voice = np.full(length, 0.1, np.float32)
    np.testing.assert_array_equal(mixer.match_voice_dynamics(voice, silent, RATE), voice)
    np.testing.assert_array_equal(mixer.match_voice_dynamics(voice, silent[:0], RATE), voice)


def test_input_ownership_and_zero_strength() -> None:
    voice, ref = _levels()
    before, ref_before = voice.copy(), ref.copy()
    out = mixer.match_voice_dynamics(voice, ref, RATE)
    assert not np.shares_memory(voice, out)
    np.testing.assert_array_equal(voice, before)
    np.testing.assert_array_equal(ref, ref_before)
    assert mixer.match_voice_dynamics(voice, ref, RATE, inplace=True) is voice
    np.testing.assert_array_equal(voice, out)
    voice.flags.writeable = False
    copied = mixer.match_voice_dynamics(voice, ref, RATE, inplace=True, strength=0)
    assert copied is not voice
    np.testing.assert_array_equal(copied, voice)


@pytest.mark.parametrize("kwargs", [
    {"sample_rate": 0}, {"sample_rate": 1000.5}, {"min_gain_db": 1}, {"max_gain_db": -1},
    {"strength": -0.1}, {"strength": 1.1}, {"smooth_s": 0}, {"strength": float("nan")},
])
def test_invalid_parameters(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        mixer.match_voice_dynamics(np.ones(20, np.float32), np.ones(20, np.float32),
                                  **{"sample_rate": RATE, **kwargs})


def test_invalid_audio() -> None:
    for voice, ref in [
        (np.ones((20, 1)), np.ones(20)), (np.ones(20), np.ones((20, 3))),
        (np.ones(20, np.int16), np.ones(20)), (np.full(20, np.nan), np.ones(20)),
        (np.ones(20), np.full(20, np.inf)),
    ]:
        with pytest.raises(ValueError):
            mixer.match_voice_dynamics(voice, ref, RATE)


def test_disabled_mix_is_bit_exact_and_enabled_uses_stem(monkeypatch: pytest.MonkeyPatch) -> None:
    voice, ref = _levels()
    original = np.stack([ref, ref], axis=1)
    stem = original * 0.6
    extra = [(voice[:10000] * 0.2, -3.0)]
    monkeypatch.setattr(mixer, "MIX_BLOCK", 997)
    for vocals in (stem, None):
        kwargs = dict(voices=vocals, extra=extra, duck_db=12.0, rest_duck_db=6.0, voice_gain_db=3.0)
        before = _whole_track_mix(original, voice, RATE, vocals, extra, 12.0, 6.0, 3.0)
        np.testing.assert_array_equal(mixer.mix(original, voice, RATE, **kwargs), before)
        np.testing.assert_array_equal(
            mixer.mix(original, voice, RATE, match_dynamics=False, **kwargs), before)
        with patch.object(mixer, "match_voice_dynamics", wraps=mixer.match_voice_dynamics) as match:
            enabled = mixer.mix(original, voice, RATE, match_dynamics=True, **kwargs)
            assert match.call_args.args[1] is (vocals if vocals is not None else original)
        assert not np.array_equal(enabled, before)


@pytest.mark.parametrize("cache_state", ["valid", "missing", "wrong_shape", "unreadable"])
def test_cli_cache_only_reference_never_separates(tmp_path: Path, cache_state: str) -> None:
    import soundfile as sf

    voice, ref = _levels()
    media, dub = tmp_path / "original.wav", tmp_path / "voice.wav"
    sf.write(media, np.stack([ref, ref], axis=1), RATE, subtype="FLOAT")
    sf.write(dub, voice, RATE, subtype="FLOAT")
    cache = mixer.separation_path(tmp_path, media, 0.0, len(voice) / RATE, RATE)
    original = np.stack([ref, ref], axis=1)
    cached = original * 0.5
    if cache_state == "valid":
        np.save(cache, cached)
    elif cache_state == "wrong_shape":
        np.save(cache, cached[:2])
    elif cache_state == "unreadable":
        cache.write_bytes(b"not a numpy array")
    with patch.object(mixer, "load_audio", return_value=original), \
            patch.object(mixer, "separated_voices", side_effect=AssertionError("no separation")), \
            patch.object(mixer, "match_voice_dynamics", wraps=mixer.match_voice_dynamics) as match:
        mixer.main([str(media), str(dub), "--out", str(tmp_path / "out.wav"), "--sample-rate", str(RATE),
                    "--match-dynamics", "--separation-cache", str(tmp_path), "--dynamics-strength", "0.5"])
    np.testing.assert_array_equal(match.call_args.args[1], cached if cache_state == "valid" else original)
    assert match.call_args.kwargs["strength"] == 0.5


def test_episode_propagates_only_enabled_dynamics(tmp_path: Path) -> None:
    episode = MediaMixin()
    episode.out, episode.media, episode.vo_dir = tmp_path, tmp_path / "ep.mkv", tmp_path / "voiceover.f5"
    episode.engine = "f5"
    episode.args = argparse.Namespace(start=0, duration=None)
    episode.config = {"mix": {"duck_db": 12, "duck": "all", "keep_wav": True}}
    episode.episode_minutes = lambda: 1  # type: ignore[method-assign]
    with patch.object(episode, "widened_track", side_effect=lambda p: p), \
            patch("stt.episode_media.gpu_budget.wait_for_mix_ram"), \
            patch.object(mixer, "encode_track"), patch.object(mixer, "main") as main:
        episode.mix()
        assert "--match-dynamics" not in main.call_args.args[0]
        episode.config["mix"].update(match_dynamics=True, dynamics_strength=0.75,
                                     dynamics_min_gain_db=-6, dynamics_max_gain_db=4, dynamics_smooth_s=0.4)
        episode.mix()
    argv = main.call_args.args[0]
    for flag, value in [("--dynamics-strength", "0.75"), ("--dynamics-min-gain-db", "-6"),
                        ("--dynamics-max-gain-db", "4"), ("--dynamics-smooth-s", "0.4")]:
        assert argv[argv.index(flag) + 1] == value
    assert "--match-dynamics" in argv and "--separation-cache" in argv
