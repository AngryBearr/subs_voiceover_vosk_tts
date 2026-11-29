"""utils.reduce_silence: a shortened pause keeps the speech decay and never steps into digital zeros."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from utils.reduce_silence import main, reduce_silence_audio, reduce_silence_file, reduce_silence_in_dir
from voiceover.audio_quality import check_audio_quality

SR = 16000
FRAME = SR // 100  # 10 ms analysis frames


def voice(seconds: float, seed: int = 0) -> np.ndarray:
    """Loud voiced speech (well above the -35 dBFS silence threshold) with a soft start."""
    t = np.arange(int(SR * seconds)) / SR
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 3 * t + seed)
    return (0.25 * env * (np.sin(2 * np.pi * 150 * t) + 0.3 * np.sin(2 * np.pi * 300 * t))).astype(np.float32)


def quiet(seconds: float, dbfs: float, seed: int) -> np.ndarray:
    """Noise with its peak at ``dbfs``: a quiet final consonant, a breath or the noise floor of a pause."""
    x = np.random.default_rng(seed).normal(size=int(SR * seconds))
    return (x / np.max(np.abs(x)) * 10 ** (dbfs / 20)).astype(np.float32)


def line_with_pause(pause_s: float = 0.9) -> tuple[np.ndarray, int, int]:
    """speech | 60 ms quiet consonant + noise floor + 40 ms quiet onset (the pause) | speech; (audio, a, b)."""
    first, second = voice(0.6), voice(0.6, seed=1)
    pause = np.concatenate([quiet(0.06, -45, 1), quiet(pause_s - 0.1, -62, 2), quiet(0.04, -48, 3)])
    audio = np.concatenate([first, pause, second])
    return audio, len(first), len(first) + len(pause)


def max_step(x: np.ndarray, start: int, stop: int) -> float:
    """Largest sample-to-sample jump in ``x[start:stop]``."""
    return float(np.max(np.abs(np.diff(x[max(0, start):stop].astype(np.float64)))))


def test_inner_pause_keeps_exact_length_and_count() -> None:
    audio, a, b = line_with_pause()
    out, reduced = reduce_silence_audio(audio, SR)
    hard, reduced_hard = reduce_silence_audio(audio, SR, hard_zero=True)
    assert reduced == reduced_hard == 1
    assert out.shape == hard.shape == (len(audio) - (b - a) + int(0.2 * SR), 1)
    np.testing.assert_array_equal(out[:a, 0], audio[:a])  # speech before the pause is untouched
    np.testing.assert_array_equal(out[-(len(audio) - b):, 0], audio[b:])  # and after it


def test_quiet_final_consonant_is_kept_in_the_first_100_ms() -> None:
    audio, a, _ = line_with_pause()
    out, _ = reduce_silence_audio(audio, SR)
    hard, _ = reduce_silence_audio(audio, SR, hard_zero=True)
    # the consonant (first 60 ms of the pause) and the decay up to the fade survive sample for sample
    np.testing.assert_array_equal(out[a:a + int(0.09 * SR), 0], audio[a:a + int(0.09 * SR)])
    energy = float(np.sum(out[a:a + SR // 10, 0].astype(np.float64) ** 2))
    original = float(np.sum(audio[a:a + SR // 10].astype(np.float64) ** 2))
    assert energy > 0.9 * original
    assert not hard[a:a + int(0.2 * SR)].any()  # the old splice cut it to digital zeros


def test_lead_in_before_the_next_word_is_kept() -> None:
    audio, a, b = line_with_pause()
    out, _ = reduce_silence_audio(audio, SR)
    end = a + int(0.2 * SR)
    keep = int(0.045 * SR) - int(0.015 * SR)  # the lead-in after its fade-in
    np.testing.assert_array_equal(out[end - keep:end, 0], audio[b - keep:b])


def test_splice_has_no_step_and_no_click() -> None:
    audio, a, _ = line_with_pause()
    out, _ = reduce_silence_audio(audio, SR)
    hard, _ = reduce_silence_audio(audio, SR, hard_zero=True)
    new_q = check_audio_quality(out[:, 0], SR)
    old_q = check_audio_quality(hard[:, 0], SR)
    assert old_q.metrics["pause_splices"]["max_edge_dbfs"] > -50  # the old step into zeros
    assert new_q.metrics["pause_splices"]["max_edge_dbfs"] < -80  # the fade reaches the zeros smoothly
    assert new_q.metrics["clicks_pops"]["count"] == 0
    assert "clicks_pops" not in new_q.flags and "tail_noise" not in new_q.flags
    # within the shortened pause no jump is larger than the quiet sounds it was made of
    assert max_step(out[:, 0], a, a + int(0.2 * SR)) < 2 * 10 ** (-45 / 20)


def test_pause_at_the_start_fades_in_without_a_head() -> None:
    second = voice(0.6)
    audio = np.concatenate([quiet(0.86, -62, 4), quiet(0.04, -48, 5), second])
    out, reduced = reduce_silence_audio(audio, SR)
    assert reduced == 1 and out.shape[0] == int(0.2 * SR) + len(second)
    pause = out[:int(0.2 * SR), 0]
    assert not pause[:int(0.15 * SR)].any()  # no head at the very start: only silence, then the lead-in
    assert pause[-1] != 0.0 and max_step(out[:, 0], 0, int(0.2 * SR) + 10) < 0.05
    np.testing.assert_array_equal(out[int(0.2 * SR):, 0], second)


def test_pause_at_the_end_keeps_the_decay_and_fades_out() -> None:
    first = voice(0.6)
    audio = np.concatenate([first, quiet(0.06, -45, 6), quiet(0.84, -62, 7)])
    out, reduced = reduce_silence_audio(audio, SR)
    assert reduced == 1 and out.shape[0] == len(first) + int(0.2 * SR)
    a = len(first)
    np.testing.assert_array_equal(out[a:a + int(0.09 * SR), 0], audio[a:a + int(0.09 * SR)])
    assert not out[a + int(0.11 * SR):, 0].any()  # no tail at the end of the file: silence after the fade-out
    assert check_audio_quality(out[:, 0], SR).metrics["clicks_pops"]["count"] == 0


def test_zero_target_crossfades_the_edges_and_keeps_length() -> None:
    audio, a, b = line_with_pause()
    out, reduced = reduce_silence_audio(audio, SR, target_sec=0.0)
    hard, _ = reduce_silence_audio(audio, SR, target_sec=0.0, hard_zero=True)
    assert reduced == 1 and out.shape == hard.shape == (len(audio) - (b - a), 1)
    fade = int(0.015 * SR)
    np.testing.assert_array_equal(out[:a - fade, 0], audio[:a - fade])
    np.testing.assert_array_equal(out[a:, 0], audio[b:])
    # the end of the first word fades into the end of the pause, which leads into the next word
    assert max_step(out[:, 0], a - fade - 2, a + 2) <= max_step(audio, 0, a) + 1e-6
    assert out[a - 1, 0] == pytest.approx(audio[b - 1], abs=0.01)


def test_short_target_is_one_crossfade_without_digital_zeros() -> None:
    audio, a, b = line_with_pause()
    out, reduced = reduce_silence_audio(audio, SR, target_sec=0.03)
    new_len = int(0.03 * SR)
    assert reduced == 1 and out.shape[0] == len(audio) - (b - a) + new_len
    assert np.count_nonzero(out[a:a + new_len, 0] == 0.0) == 0
    assert out[a, 0] == pytest.approx(audio[a], abs=1e-3)
    assert out[a + new_len - 1, 0] == pytest.approx(audio[b - 1], abs=1e-3)


def test_short_pause_and_loud_audio_are_left_alone() -> None:
    audio, _, _ = line_with_pause(pause_s=0.4)
    out, reduced = reduce_silence_audio(audio, SR)
    assert reduced == 0
    np.testing.assert_array_equal(out[:, 0], audio)


def test_input_is_not_modified_and_dtype_is_kept() -> None:
    for dtype in (np.float32, np.float64):
        audio = line_with_pause()[0].astype(dtype)
        before = audio.copy()
        out, _ = reduce_silence_audio(audio, SR)
        out_zero, _ = reduce_silence_audio(audio, SR, target_sec=0.0)
        np.testing.assert_array_equal(audio, before)
        assert out.dtype == out_zero.dtype == dtype
        assert not np.shares_memory(out, audio)


def test_stereo_matches_mono_per_channel() -> None:
    mono, _, _ = line_with_pause()
    stereo = np.stack([mono, 0.5 * mono], axis=1)
    out_mono, r_mono = reduce_silence_audio(mono, SR)
    out_stereo, r_stereo = reduce_silence_audio(stereo, SR)
    assert out_mono.ndim == 2 and out_stereo.shape == (out_mono.shape[0], 2) and r_mono == r_stereo == 1
    np.testing.assert_allclose(out_stereo[:, 0], out_mono[:, 0])
    np.testing.assert_allclose(out_stereo[:, 1], 0.5 * out_mono[:, 0], atol=1e-7)


def test_integer_pcm_is_supported() -> None:
    audio = (line_with_pause()[0] * 32767).astype(np.int16)
    # the silence threshold is relative to full scale 1.0: give it in int16 units
    out, reduced = reduce_silence_audio(audio, SR, silence_dbfs=-35.0 + 20 * np.log10(32767))
    assert reduced == 1 and out.dtype == np.int16 and out.shape[0] == len(audio) - int(0.7 * SR)
    for target in (0.0, 0.03):
        assert reduce_silence_audio(audio, SR, silence_dbfs=-35.0 + 20 * np.log10(32767),
                                    target_sec=target)[0].dtype == np.int16


def test_tiny_and_silent_inputs_do_not_crash() -> None:
    for n in (0, 1, 7, FRAME - 1, FRAME + 3):
        out, reduced = reduce_silence_audio(np.full(n, 0.3, dtype=np.float32), SR)
        assert out.shape == (n, 1) and reduced == 0
    silent = np.zeros(SR, dtype=np.float32)
    out, reduced = reduce_silence_audio(silent, SR)
    assert reduced == 1 and out.shape == (int(0.2 * SR), 1) and not out.any()
    out, reduced = reduce_silence_audio(silent, SR, target_sec=0.0)
    assert reduced == 1 and out.shape == (0, 1)


def test_invalid_arguments() -> None:
    audio = np.zeros(10, dtype=np.float32)
    for kwargs in ({"threshold_sec": -1}, {"target_sec": -1}, {"keep_head_sec": -0.1}, {"fade_ms": -1}):
        with pytest.raises(ValueError):
            reduce_silence_audio(audio, SR, **kwargs)
    with pytest.raises(ValueError):
        reduce_silence_audio(audio, 0)


def test_file_dir_and_cli_keep_the_old_interface(tmp_path: Path) -> None:
    audio = line_with_pause()[0]
    src = tmp_path / "in" / "line.wav"
    src.parent.mkdir()
    sf.write(str(src), audio, SR, subtype="FLOAT")
    stats = reduce_silence_file(src, tmp_path / "a.wav", silence_dbfs=-35.0, threshold_sec=0.5, target_sec=0.2,
                                frame_ms=10)
    assert stats.reduced_regions == 1 and stats.new_duration_sec == pytest.approx(stats.old_duration_sec - 0.7, abs=0.02)
    smooth = sf.read(str(tmp_path / "a.wav"), dtype="float32")[0]
    assert main([str(src), "--output", str(tmp_path / "b.wav")]) == 0
    np.testing.assert_array_equal(sf.read(str(tmp_path / "b.wav"), dtype="float32")[0], smooth)
    assert main([str(src), "--output", str(tmp_path / "c.wav"), "--hard-zero"]) == 0
    hard = sf.read(str(tmp_path / "c.wav"), dtype="float32")[0]
    a = int(0.6 * SR)
    assert hard.shape == smooth.shape and not hard[a:a + int(0.2 * SR)].any() and smooth[a:a + 100].any()
    assert main([str(src.parent), "--output", str(tmp_path / "dir"), "--fade-ms", "10", "--keep-head-sec", "0.08",
                 "--keep-tail-sec", "0.04"]) == 0
    assert (tmp_path / "dir" / "line.wav").is_file()
    stats_dir = reduce_silence_in_dir(src.parent, output_dir=tmp_path / "dir2")
    assert [s.reduced_regions for s in stats_dir] == [1]


def test_int16_min_value_does_not_overflow_as_silence() -> None:
    full_neg = np.full(16_000, -32768, dtype=np.int16)
    out, reduced = reduce_silence_audio(full_neg, 16_000, silence_dbfs=-35.0 + 20 * np.log10(32767))
    assert reduced == 0 and out.shape == (16_000, 1) and np.all(out == -32768)


def test_edge_parameters_fade_zero_small_sr_and_independent_stereo() -> None:
    audio, _, _ = line_with_pause()
    out_nofade, r0 = reduce_silence_audio(audio, SR, fade_ms=0.0)
    assert r0 == 1 and out_nofade.shape == (len(audio) - int(0.7 * SR), 1)
    # Small sample rate where frame == 1 sample and target_frames == 1 (new_len == 1).
    tiny_sr = 100  # frame_ms=10 -> 1 sample/frame
    sig = np.concatenate([np.full(20, 0.3, np.float32), np.zeros(80, np.float32), np.full(20, 0.3, np.float32)])
    out_one, r1 = reduce_silence_audio(sig, tiny_sr, threshold_sec=0.5, target_sec=0.01, frame_ms=10)
    assert r1 == 1 and out_one.shape == (41, 1)
    # Independent stereo channels: channel 1 stays active during channel 0's silence -> no cut.
    ch0 = audio
    ch1 = np.full_like(audio, 0.2)
    stereo_indep = np.stack([ch0, ch1], axis=1)
    out_st, r_st = reduce_silence_audio(stereo_indep, SR)
    assert r_st == 0 and out_st.shape == stereo_indep.shape


def test_zero_threshold_reduces_pauses_longer_than_target() -> None:
    audio, a, b = line_with_pause(pause_s=0.9)
    out, reduced = reduce_silence_audio(audio, SR, threshold_sec=0.0, target_sec=0.2)
    assert reduced == 1 and out.shape == (len(audio) - (b - a) + int(0.2 * SR), 1)
    out_zero, reduced_zero = reduce_silence_audio(audio, SR, threshold_sec=0.0, target_sec=0.0)
    assert reduced_zero == 1 and out_zero.shape == (len(audio) - (b - a), 1)
