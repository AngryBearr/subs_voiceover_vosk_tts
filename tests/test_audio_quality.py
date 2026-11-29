"""Acoustic defect check (voiceover.audio_quality) on synthetic signals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voiceover.audio_quality import RETRY_FLAGS, check_audio_quality, check_audio_quality_file

SR = 24_000


def speech_like(seconds: float = 2.0, silence_s: float = 0.2) -> np.ndarray:
    """A voiced, amplitude-modulated tone with soft edges, then ``silence_s`` of digital silence."""
    t = np.arange(int(SR * seconds)) / SR
    envelope = (0.65 + 0.35 * np.sin(2 * np.pi * 3 * t)) * np.minimum(t / 0.08, 1) * np.minimum((seconds - t) / 0.12, 1)
    voice = 0.15 * envelope * (np.sin(2 * np.pi * 140 * t) + 0.3 * np.sin(2 * np.pi * 280 * t))
    return np.concatenate([voice, np.zeros(int(SR * silence_s))]).astype(np.float32)


def test_clean_speech_has_no_flags() -> None:
    result = check_audio_quality(speech_like(), SR)
    assert result.flags == [] and result.retry_flags == [] and result.ok
    assert result.metrics["level"]["median_active_rms_dbfs"] > -30


def test_noise_tail_after_the_speech_is_a_retry_flag() -> None:
    audio = speech_like()
    rng = np.random.default_rng(1)
    audio[-SR // 5:] = rng.normal(0, 0.005, SR // 5)
    result = check_audio_quality(audio, SR)
    assert "tail_noise" in result.retry_flags and not result.ok
    assert result.metrics["tail_noise"]["flatness"] > 0.15


def test_short_or_quiet_tail_is_not_noise() -> None:
    audio = speech_like(silence_s=0.05)
    audio[-SR // 20:] = np.random.default_rng(2).normal(0, 0.005, SR // 20)  # 50 ms: a breath, not a tail
    assert "tail_noise" not in check_audio_quality(audio, SR).flags
    quiet = speech_like()
    quiet[-SR // 5:] = np.random.default_rng(3).normal(0, 0.0002, SR // 5)  # under -55 dBFS
    assert "tail_noise" not in check_audio_quality(quiet, SR).flags


def test_clipping() -> None:
    result = check_audio_quality(np.clip(speech_like() * 14, -1, 1), SR)
    assert "clipping" in result.retry_flags
    assert result.metrics["clipping"]["count"] >= 3 and result.metrics["clipping"]["max_run"] > 1
    two = speech_like()
    two[1000], two[5000] = 1.0, -1.0  # two samples at the ceiling: not clipping (each is a click though)
    assert "clipping" not in check_audio_quality(two, SR).flags


def test_loud_click_in_the_speech() -> None:
    audio = speech_like()
    audio[SR] += 0.8
    result = check_audio_quality(audio, SR)
    assert "clicks_pops" in result.retry_flags and abs(result.metrics["clicks_pops"]["times_s"][0] - 1.0) < 0.01


def test_soft_click_in_the_tail_after_the_speech() -> None:
    audio = speech_like(silence_s=0.4)
    audio[int(SR * 2.25)] = 0.05  # well under the in-speech click level, alone in the silence after the line
    result = check_audio_quality(audio, SR)
    assert "clicks_pops" in result.retry_flags and result.metrics["clicks_pops"]["in_tail"] == 1


def test_plosive_burst_is_not_a_click() -> None:
    audio = speech_like()
    width = int(0.008 * SR)
    audio[SR:SR + width] += 0.25 * np.random.default_rng(4).normal(size=width) * np.hanning(width)
    assert "clicks_pops" not in check_audio_quality(audio, SR).flags


def test_pause_splice_is_reported_not_flagged() -> None:
    """utils.reduce_silence puts digital zeros in place of a long pause: a step at its edges, information only."""
    first, second = speech_like(0.8, 0.0), speech_like(0.8, 0.0)
    first[-100:], second[:100] = 0.01, 0.01  # the quiet ends of the words next to the cut pause
    audio = np.concatenate([first, np.zeros(int(0.2 * SR), dtype=np.float32), second, np.zeros(SR // 10)])
    result = check_audio_quality(audio, SR)
    assert result.metrics["pause_splices"]["count"] == 1
    assert abs(result.metrics["pause_splices"]["times_s"][0] - 0.8) < 0.01
    assert result.metrics["pause_splices"]["max_edge_dbfs"] == pytest.approx(-40.0, abs=0.5)
    assert "clicks_pops" not in result.flags


def test_silence_nan_and_empty_are_corrupt() -> None:
    silent = check_audio_quality(np.zeros(SR, dtype=np.float32), SR)
    assert silent.retry_flags == ["silent_or_corrupt"] and silent.metrics["silent_or_corrupt"]["reason"] == "silent"
    quiet = check_audio_quality(speech_like() * 0.003, SR)  # about -60 dBFS
    assert "silent_or_corrupt" in quiet.retry_flags
    broken = speech_like()
    broken[100] = np.nan
    nan = check_audio_quality(broken, SR)
    assert nan.flags == ["silent_or_corrupt"] and nan.metrics["silent_or_corrupt"] == {"reason": "nonfinite",
                                                                                      "nonfinite": 1}
    assert check_audio_quality(np.array([], dtype=np.float32), SR).metrics["silent_or_corrupt"]["reason"] == "empty"
    assert check_audio_quality(np.array([np.inf, 0.0]), SR).retry_flags == ["silent_or_corrupt"]


def test_very_short_clips_do_not_crash() -> None:
    for n in (1, 3, 100, 300, int(0.03 * SR)):
        result = check_audio_quality(0.1 * np.sin(np.arange(n) / 3.0), SR)
        assert result.duration_s == pytest.approx(n / SR, abs=1e-4)
        assert set(result.retry_flags) <= set(RETRY_FLAGS)


def test_information_flags_never_ask_for_a_retry() -> None:
    abrupt = check_audio_quality(speech_like(silence_s=0.0)[:int(1.137 * SR)], SR)
    assert "abrupt_end" in abrupt.flags and abrupt.ok
    t = np.arange(len(speech_like())) / SR
    rumble = check_audio_quality(speech_like() + 0.15 * np.sin(2 * np.pi * 30 * t).astype(np.float32), SR)
    assert "sub_rumble" in rumble.flags and "sub_rumble" not in rumble.retry_flags
    edge = check_audio_quality(np.concatenate([np.zeros(int(1.5 * SR), dtype=np.float32), speech_like()]), SR)
    assert "long_edge_silence" in edge.flags and edge.ok
    dc = check_audio_quality(speech_like() + 0.04, SR)
    assert "dc_offset" in dc.flags and "dc_offset" not in dc.retry_flags


def test_channels_and_shapes() -> None:
    mono = speech_like()
    stereo = np.stack([mono, mono], axis=1)
    assert check_audio_quality(stereo, SR).flags == check_audio_quality(mono, SR).flags == []
    assert check_audio_quality(stereo.T, SR).duration_s == check_audio_quality(mono, SR).duration_s  # (channels, n)
    with pytest.raises(ValueError):
        check_audio_quality(np.zeros((2, 2, 2)), SR)
    with pytest.raises(ValueError):
        check_audio_quality(mono, 0)


def test_result_is_json_ready_and_file_api(tmp_path: Path) -> None:
    audio = speech_like()
    audio[-SR // 5:] = np.random.default_rng(5).normal(0, 0.005, SR // 5)
    path = tmp_path / "take.wav"
    sf.write(str(path), audio, SR, subtype="PCM_16")
    result = check_audio_quality_file(path)
    data = json.loads(json.dumps(result.to_dict()))
    assert data["retry_flags"] == ["tail_noise"] and data["sample_rate"] == SR and data["version"] == 1


def test_int16_pcm_matches_float32() -> None:
    clean_f = speech_like()
    clean_i16 = np.round(clean_f * 32768.0).astype(np.int16)
    res_f = check_audio_quality(clean_f, SR)
    res_i16 = check_audio_quality(clean_i16, SR)
    assert res_i16.flags == res_f.flags == []
    assert res_i16.metrics["level"]["p90_frame_rms_dbfs"] == pytest.approx(
        res_f.metrics["level"]["p90_frame_rms_dbfs"], abs=0.05
    )

    # Normal int16 sine with amplitude 3000 (~-20 dBFS) must not trigger clipping.
    t = np.arange(SR) / SR
    sine_i16 = np.round(3000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)
    assert "clipping" not in check_audio_quality(sine_i16, SR).flags

    # Full-scale int16 clipping is still caught.
    clipped_i16 = np.clip(np.round(clean_f * 14 * 32768.0), -32768, 32767).astype(np.int16)
    assert "clipping" in check_audio_quality(clipped_i16, SR).retry_flags

    # Tail noise on int16 matches float32.
    noisy_f = speech_like()
    noisy_f[-SR // 5:] = np.random.default_rng(6).normal(0, 0.005, SR // 5)
    noisy_i16 = np.round(noisy_f * 32768.0).astype(np.int16)
    assert check_audio_quality(noisy_i16, SR).retry_flags == ["tail_noise"]
