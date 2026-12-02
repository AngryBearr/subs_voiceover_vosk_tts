from __future__ import annotations

import numpy as np

from stt.mix import mix


def test_voices_only_ducking_keeps_music() -> None:
    rate = 1000
    n = 4 * rate
    music = np.full((n, 2), 0.2, dtype=np.float32)
    voices = np.zeros((n, 2), dtype=np.float32)
    voices[:, :] = 0.2
    voice = np.zeros(n, dtype=np.float32)
    voice[rate:3 * rate] = 0.5  # the Russian voice speaks in the middle
    original = music + voices
    both = mix(original, voice, rate, duck_db=12.0)
    only = mix(original, voice, rate, duck_db=12.0, voices=voices, rest_duck_db=3.0)
    mid = slice(int(1.8 * rate), int(2.2 * rate))  # ducking fully engaged
    background_all = float((both[mid, 0] - voice[mid]).mean())  # original after ducking everything
    background_voices = float((only[mid, 0] - voice[mid]).mean())
    assert abs(background_all - 0.4 * 10 ** (-12 / 20)) < 0.01
    assert abs(background_voices - (0.2 * 10 ** (-3 / 20) + 0.2 * 10 ** (-12 / 20))) < 0.01
    assert np.allclose(only[: rate // 2], original[: rate // 2])  # no voice-over: original untouched


def _whole_track_mix(original: np.ndarray, voice: np.ndarray, rate: int, voices: np.ndarray | None,
                     extra: list[tuple[np.ndarray, float]], duck_db: float, rest_duck_db: float,
                     voice_gain_db: float) -> np.ndarray:
    """The mix as one expression over whole tracks (the formula before it went block by block)."""
    from stt.mix import speech_envelope

    length = max([len(original), len(voice)] + [len(e) for e, _ in extra])
    original = np.pad(original, ((0, length - len(original)), (0, 0)))
    voice = np.pad(voice, (0, length - len(voice)))
    env = speech_envelope(voice, rate)
    duck = 1.0 - (1.0 - 10 ** (-duck_db / 20)) * env
    if voices is not None:
        voices = np.pad(voices[:length], ((0, length - min(length, len(voices))), (0, 0)))
        rest = 1.0 - (1.0 - 10 ** (-rest_duck_db / 20)) * env
        out = (original - voices) * rest[:, None] + voices * duck[:, None]
    else:
        out = original * duck[:, None]
    out = out + (voice * 10 ** (voice_gain_db / 20))[:, None]
    for layer, gain_db in extra:
        out += (np.pad(layer, (0, length - len(layer))) * 10 ** (gain_db / 20))[:, None]
    return out.astype(np.float32)


def test_block_mix_equals_the_whole_track_formula(monkeypatch) -> None:
    """Blocks (here 997 samples, so they straddle every boundary) give bit for bit the whole-track result,
    with tracks of different lengths, a shorter vocal stem and an extra layer."""
    from stt import mix as mix_module

    monkeypatch.setattr(mix_module, "MIX_BLOCK", 997)
    rng = np.random.default_rng(1)
    rate = 1000
    original = (rng.standard_normal((5300, 2)) * 0.3).astype(np.float32)
    voice = (rng.standard_normal(5600) * 0.5).astype(np.float32)
    voice[:2000] = 0.0  # a silent start: the ducking envelope changes inside the track
    voices = (original * 0.5)[:5100].copy()
    extra = [((rng.standard_normal(4000) * 0.2).astype(np.float32), -3.0)]
    for stem in (voices, None):
        got = mix(original, voice, rate, duck_db=12.0, voice_gain_db=1.5, extra=extra, voices=stem, rest_duck_db=3.0)
        want = _whole_track_mix(original, voice, rate, stem, extra, 12.0, 3.0, 1.5)
        assert got.dtype == np.float32 and got.shape == want.shape and np.array_equal(got, want)


def test_limiter_in_place_matches_the_copy(monkeypatch) -> None:
    from stt import mix as mix_module

    monkeypatch.setattr(mix_module, "MIX_BLOCK", 997)
    rng = np.random.default_rng(2)
    audio = (rng.standard_normal((4000, 2)) * 0.6).astype(np.float32)  # peaks well over the ceiling
    copy = mix_module.limit_peaks(audio, 1000)
    assert copy is not audio and float(np.abs(copy).max()) <= 0.97 + 1e-6
    work = audio.copy()
    inplace = mix_module.limit_peaks(work, 1000, inplace=True)
    assert inplace is work and np.array_equal(inplace, copy)
    loud, _, _ = mix_module.finish_mix(audio.copy(), 1000, None, ceiling=0.97, inplace=True)
    assert np.array_equal(loud, copy)


def test_true_peak_limiter_block_seams_and_inplace_history(monkeypatch) -> None:
    """Tiny blocks must match a single block, including peaks immediately around every seam."""
    from scipy import signal

    from stt import mix as mix_module

    rate = 48000
    t = np.arange(12000) / rate
    audio = np.stack([0.8 * np.sin(2 * np.pi * 12000 * t + np.pi / 4),
                      0.3 * np.sin(2 * np.pi * 997 * t)], axis=1).astype(np.float32)
    for seam in range(997, len(audio), 997):
        audio[seam - 1:seam + 2, 1] = [1.7, -1.6, 1.5]
    saved = audio.copy()
    ceiling = 10 ** (-1.15 / 20)
    monkeypatch.setattr(mix_module, "MIX_BLOCK", len(audio))
    reference = mix_module.limit_peaks(audio, rate, ceiling)
    np.testing.assert_array_equal(audio, saved)
    resample = signal.resample_poly
    calls: list[int] = []

    def bounded_resample(data: np.ndarray, *args, **kwargs) -> np.ndarray:
        calls.append(len(data))
        # 5 ms lookahead: two reaches plus FIR support on each side, independent of episode length.
        assert len(data) <= mix_module.MIX_BLOCK + 2 * (2 * 240 + 16)
        return resample(data, *args, **kwargs)

    monkeypatch.setattr(signal, "resample_poly", bounded_resample)
    for block_size in (997, 37):  # also exercise history longer than a block
        monkeypatch.setattr(mix_module, "MIX_BLOCK", block_size)
        work = audio.copy()
        out = mix_module.limit_peaks(work, rate, ceiling, inplace=True)
        assert out is work and out.shape == audio.shape and out.dtype == np.float32
        np.testing.assert_allclose(out, reference, atol=2e-7, rtol=0)
        assert float(np.abs(resample(out, 4, 1, axis=0, window=("kaiser", 8.6))).max()) <= ceiling + 1e-6
    assert len(calls) > 100


# ---- compact separation cache and the block-by-block mix

def _signals(seconds: float, rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic original (stereo), vocal stem and a voice-over that speaks in bursts."""
    rng = np.random.default_rng(7)
    n = int(seconds * rate)
    t = np.arange(n) / rate
    stem = (0.2 * np.sin(2 * np.pi * 180 * t))[:, None].repeat(2, axis=1).astype(np.float32)
    original = (stem + rng.standard_normal((n, 2)) * 0.05).astype(np.float32)
    voice = (0.4 * np.sin(2 * np.pi * 300 * t) * ((t % 3.0) < 1.6)).astype(np.float32)
    return original, stem, voice


def test_mix_chunked_matches_the_whole_track_mix(tmp_path) -> None:
    import soundfile as sf

    from stt.mix import Int16Stem, limit_peaks, mix_chunked

    rate = 8000
    original, stem, voice = _signals(20.0, rate)
    voice = voice[: int(18.5 * rate)]  # shorter voice: the mix runs to the original's end
    extra = [(voice[: 5 * rate] * 0.5, -3.0)]
    quantized = np.round(np.clip(stem, -1, 1) * 32767).astype(np.int16)
    voices = Int16Stem(quantized)
    whole = mix(original, voice, rate, duck_db=12.0, voice_gain_db=3.0, extra=extra, voices=np.asarray(voices),
                rest_duck_db=6.0)
    want = limit_peaks(whole, rate, 10 ** (-1.3 / 20))
    out = tmp_path / "chunked.wav"
    length, measured, gain = mix_chunked(original, voice, rate, out, block_minutes=0.1, duck_db=12.0,
                                         voice_gain_db=3.0, extra=extra, voices=voices, rest_duck_db=6.0,
                                         subtype="FLOAT")
    got, got_rate = sf.read(str(out), dtype="float32", always_2d=True)
    assert (length, measured, gain, got_rate) == (len(original), None, 0.0, rate)
    assert got.shape == want.shape
    assert float(np.abs(got - want).max()) < 1e-2


def test_mix_chunked_reaches_the_loudness_target(tmp_path) -> None:
    import soundfile as sf

    from stt.mix import integrated_loudness, mix_chunked

    rate = 16000
    original, _, voice = _signals(24.0, rate)
    out = tmp_path / "loud.wav"
    _, measured, gain = mix_chunked(original, voice, rate, out, block_minutes=0.1, loudness_lufs=-20.0,
                                    subtype="FLOAT")
    got, _ = sf.read(str(out), dtype="float32", always_2d=True)
    assert measured is not None and gain != 0.0
    assert abs(integrated_loudness(got, rate) - (-20.0)) <= 0.3
    assert len(got) == len(original)


def test_cli_block_minutes_writes_the_same_mix(tmp_path) -> None:
    import soundfile as sf

    from stt import mix as stt_mix

    rate = 8000
    original, _, voice = _signals(15.0, rate)
    media, dub = tmp_path / "ep.wav", tmp_path / "voice.wav"
    sf.write(str(media), original, rate, subtype="FLOAT")
    sf.write(str(dub), voice, rate, subtype="FLOAT")
    common = [str(media), str(dub), "--sample-rate", str(rate), "--full-duration"]
    stt_mix.main([*common, "--out", str(tmp_path / "whole.wav")])
    stt_mix.main([*common, "--out", str(tmp_path / "blocks.wav"), "--block-minutes", "0.05"])
    whole, _ = sf.read(str(tmp_path / "whole.wav"))
    blocks, _ = sf.read(str(tmp_path / "blocks.wav"))
    assert whole.shape == blocks.shape
    assert float(np.abs(whole - blocks).max()) < 1e-2
    assert not list(tmp_path.glob(".mix-original.*"))  # the spilled original is gone


def test_int16_and_float32_stems_both_load(tmp_path) -> None:
    from stt.mix import Int16Stem, load_stem

    stem = np.linspace(-0.9, 0.9, 200, dtype=np.float32).reshape(100, 2)
    np.save(tmp_path / "old.npy", stem)
    np.save(tmp_path / "new.npy", np.round(stem * 32767).astype(np.int16))
    np.save(tmp_path / "odd.npy", stem.astype(np.float64))
    old, new = load_stem(tmp_path / "old.npy", stem.shape), load_stem(tmp_path / "new.npy", stem.shape)
    assert isinstance(old, np.memmap) and old.dtype == np.float32
    assert isinstance(new, Int16Stem) and new.dtype == np.float32 and new.shape == stem.shape and len(new) == 100
    np.testing.assert_allclose(new[10:20], stem[10:20], atol=1 / 32767)
    np.testing.assert_allclose(np.asarray(new), stem, atol=1 / 32767)
    assert load_stem(tmp_path / "new.npy", (5, 2)) is None
    assert load_stem(tmp_path / "odd.npy") is None
    assert load_stem(tmp_path / "missing.npy") is None


def _stem(seconds: float, rate: int = 48000) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (0.3 * np.sin(2 * np.pi * 200 * t))[:, None].repeat(2, axis=1).astype(np.float32)


def test_load_cached_vocals_mono_prefers_the_16k_copy_and_checks_the_duration(tmp_path) -> None:
    import json

    import soundfile as sf

    from stt.mix import VOCALS_16K, VOCALS_16K_META, load_cached_vocals_mono, write_vocals_16k

    rate = 48000
    stem = _stem(10.0)
    np.save(tmp_path / "voices.abc.npy", np.round(stem * 32767).astype(np.int16))
    # no 16 kHz copy yet: the stem itself is read, mixed down and resampled
    from_npy = load_cached_vocals_mono(tmp_path, 16000, 160000)
    assert from_npy is not None and from_npy.shape == (160000,) and from_npy.dtype == np.float32
    assert write_vocals_16k(tmp_path, stem, rate) == tmp_path / VOCALS_16K
    assert sf.info(str(tmp_path / VOCALS_16K)).samplerate == 16000
    meta = json.loads((tmp_path / VOCALS_16K_META).read_text(encoding="utf-8"))
    assert meta["start_s"] == 0.0 and abs(meta["duration_s"] - 10.0) < 0.01 and meta["sample_rate"] == 16000
    before = (tmp_path / VOCALS_16K).stat().st_mtime_ns
    assert write_vocals_16k(tmp_path, stem[:rate], rate) == tmp_path / VOCALS_16K  # a shorter piece: kept
    assert (tmp_path / VOCALS_16K).stat().st_mtime_ns == before
    got = load_cached_vocals_mono(tmp_path, 16000, 160500)  # padded to the length asked for
    assert got is not None and got.shape == (160500,) and not got[160000:].any()
    np.testing.assert_allclose(got[1000:159000], from_npy[1000:159000], atol=2e-3)
    assert load_cached_vocals_mono(tmp_path, 16000, 16000 * 30) is None  # another duration: not this episode
    assert load_cached_vocals_mono(tmp_path / "none", 16000, 160000) is None


def test_vocals_16k_of_another_start_or_source_is_replaced(tmp_path) -> None:
    import json

    import soundfile as sf

    from stt.mix import VOCALS_16K, VOCALS_16K_META, load_cached_vocals_mono, write_vocals_16k

    rate = 48000
    media = tmp_path / "ep.mkv"
    media.write_bytes(b"video one")
    cache = tmp_path / "out" / "separation"
    full = _stem(10.0)
    assert write_vocals_16k(cache, full, rate, media_path=media)
    # a test piece of another interval replaces the copy (WAV and JSON), even though it is shorter
    assert write_vocals_16k(cache, full[: 4 * rate], rate, start_s=300.0, media_path=media)
    meta = json.loads((cache / VOCALS_16K_META).read_text(encoding="utf-8"))
    assert meta["start_s"] == 300.0 and abs(sf.info(str(cache / VOCALS_16K)).duration - 4.0) < 0.01
    assert meta["media_size"] == media.stat().st_size and meta["media_path"] == str(media.resolve())
    assert load_cached_vocals_mono(cache, 16000, 4 * 16000) is None  # asked for start 0: another interval
    assert load_cached_vocals_mono(cache, 16000, 4 * 16000, expected_start_s=300.2) is not None
    # the same interval of a new video: replaced too
    assert write_vocals_16k(cache, full[: 2 * rate], rate, start_s=300.0, media_path=media)
    media.write_bytes(b"another, longer video")
    assert write_vocals_16k(cache, full[: 2 * rate], rate, start_s=300.0, media_path=media)
    assert json.loads((cache / VOCALS_16K_META).read_text(encoding="utf-8"))["media_size"] == media.stat().st_size
    # broken metadata: replaced; force: replaced even by a shorter copy of the same source
    (cache / VOCALS_16K_META).write_text("{broken", encoding="utf-8")
    assert write_vocals_16k(cache, full, rate, media_path=media)
    assert abs(sf.info(str(cache / VOCALS_16K)).duration - 10.0) < 0.01
    assert write_vocals_16k(cache, full[: rate], rate, media_path=media, force=True)
    assert abs(sf.info(str(cache / VOCALS_16K)).duration - 1.0) < 0.01


def test_vocals_16k_is_checked_against_the_episode_audio(tmp_path) -> None:
    import json

    from stt.mix import VOCALS_16K, VOCALS_16K_META, load_cached_vocals_mono, write_vocals_16k

    rate, n = 16000, 16000 * 5
    folder = tmp_path / "ep"
    folder.mkdir()
    audio = folder / "audio.wav"
    audio.write_bytes(b"decoded audio")
    vocals = _stem(5.0, rate).mean(axis=1)
    cache = folder / "separation"
    assert write_vocals_16k(cache, vocals, rate, audio_path=audio)
    assert load_cached_vocals_mono(cache, rate, n, audio_path=audio) is not None
    audio.write_bytes(b"decoded again, other audio")  # a new audio.wav: the copy is of the old one
    assert load_cached_vocals_mono(cache, rate, n, audio_path=audio) is None
    # made from the video: source.json beside audio.wav must name the same size and start
    media = tmp_path / "ep.mkv"
    media.write_bytes(b"video")
    assert write_vocals_16k(cache, vocals, rate, start_s=60.0, media_path=media)
    source = folder / "source.json"
    source.write_text(json.dumps({"media": str(media), "start": 60.0, "size": media.stat().st_size}), encoding="utf-8")
    assert load_cached_vocals_mono(cache, rate, n, expected_start_s=60.0, audio_path=audio) is not None
    source.write_text(json.dumps({"media": str(media), "start": 60.0, "size": 1}), encoding="utf-8")
    assert load_cached_vocals_mono(cache, rate, n, expected_start_s=60.0, audio_path=audio) is None
    source.write_text(json.dumps({"media": str(media), "start": 0.0, "size": media.stat().st_size}),
                      encoding="utf-8")
    assert load_cached_vocals_mono(cache, rate, n, expected_start_s=60.0, audio_path=audio) is None
    # an orphan copy without metadata: only where nothing could tell it apart (start 0, no audio given)
    (cache / VOCALS_16K_META).unlink()
    assert load_cached_vocals_mono(cache, rate, n, expected_start_s=60.0) is None
    assert load_cached_vocals_mono(cache, rate, n, audio_path=audio) is None
    assert load_cached_vocals_mono(cache, rate, n) is not None
    (cache / VOCALS_16K_META).write_text('{"start_s": true}', encoding="utf-8")  # broken: not trusted at all
    assert load_cached_vocals_mono(cache, rate, n) is None
    assert (cache / VOCALS_16K).exists()


def test_vocals_16k_needs_the_same_separation_version(tmp_path, monkeypatch) -> None:
    from stt import mix as mix_module

    vocals = _stem(3.0, 16000).mean(axis=1)
    assert mix_module.write_vocals_16k(tmp_path, vocals, 16000)
    monkeypatch.setattr(mix_module, "SEPARATION_VERSION", mix_module.SEPARATION_VERSION + 1)
    assert mix_module.load_cached_vocals_mono(tmp_path, 16000, 48000) is None


def test_vocals_locks_are_keyed_by_the_resolved_folder(tmp_path) -> None:
    from stt import mix as mix_module

    (tmp_path / "a").mkdir()
    other = tmp_path / "a" / ".." / "a"
    assert mix_module._dir_lock(mix_module._VOCALS_LOCKS, tmp_path / "a") is \
        mix_module._dir_lock(mix_module._VOCALS_LOCKS, other)
    assert mix_module._dir_lock(mix_module._SEPARATION_LOCKS, tmp_path / "a" / "x.npy") is \
        mix_module._dir_lock(mix_module._SEPARATION_LOCKS, other / "x.npy")


def test_npy_fallback_is_read_block_by_block(tmp_path, monkeypatch) -> None:
    from stt import mix as mix_module

    monkeypatch.setattr(mix_module, "MIX_BLOCK", 4800)
    stem = _stem(2.0)
    np.save(tmp_path / "voices.abc.npy", np.round(stem * 32767).astype(np.int16))
    sizes: list[int] = []
    original_getitem = mix_module.Int16Stem.__getitem__

    def spy(self, key):  # type: ignore[no-untyped-def]
        part = original_getitem(self, key)
        sizes.append(len(part))
        return part

    monkeypatch.setattr(mix_module.Int16Stem, "__getitem__", spy)
    got = mix_module.load_cached_vocals_mono(tmp_path, 16000, 32000)
    assert got is not None and got.shape == (32000,)
    assert sizes and max(sizes) <= 4800  # never the whole stem as float32
    np.testing.assert_allclose(got[2000:30000], stem.mean(axis=1)[::3][2000:30000], atol=5e-3)
    np.save(tmp_path / ".mix-original.x.npy", stem)  # a spilled original is not a vocal stem
    for path in tmp_path.glob("voices.*"):
        path.unlink()
    assert mix_module.load_cached_vocals_mono(tmp_path, 16000, 32000) is None


# ---- block-by-block mix: crash safety, the empty track, loudness passes, dynamics and the local limiter

def test_spill_to_disk_cleans_up_on_failure_and_removes_stale_files(tmp_path, monkeypatch) -> None:
    import os
    import time

    import pytest

    from stt import mix as mix_module

    stale = tmp_path / ".mix-original.old.npy"
    stale.write_bytes(b"x")
    old = time.time() - 13 * 3600
    os.utime(stale, (old, old))
    fresh = tmp_path / ".mix-original.fresh.npy"
    fresh.write_bytes(b"x")  # another mix's file, still in use

    def broken_save(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise OSError("disk full")

    monkeypatch.setattr(mix_module.np, "save", broken_save)
    with pytest.raises(OSError, match="disk full"):
        mix_module._spill_to_disk(np.zeros((10, 2), np.float32), tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [fresh.name]  # stale one gone, the failed one too
    monkeypatch.undo()
    data, path = mix_module._spill_to_disk(np.ones((10, 2), np.float32), tmp_path)
    assert path.exists() and float(np.asarray(data).sum()) == 20.0
    del data
    path.unlink()


def test_mix_chunked_empty_track_and_atomic_output(tmp_path, monkeypatch) -> None:
    import pytest
    import soundfile as sf

    from stt import mix as mix_module

    out = tmp_path / "empty.wav"
    length, measured, gain = mix_module.mix_chunked(np.zeros((0, 2), np.float32), np.zeros(0, np.float32), 8000,
                                                    out, block_minutes=0.0)
    assert (length, measured, gain) == (0, None, 0.0) and out.exists()
    # a failure while writing leaves neither a half file nor the partial one; an older result stays as it was
    original, _, voice = _signals(5.0, 8000)
    target = tmp_path / "mix.wav"
    target.write_bytes(b"old result")

    def boom(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("limiter exploded")

    monkeypatch.setattr(mix_module, "limit_peaks", boom)
    with pytest.raises(RuntimeError):
        mix_module.mix_chunked(original, voice * 4, 8000, target, block_minutes=0.05)
    assert target.read_bytes() == b"old result"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["empty.wav", "mix.wav"]
    monkeypatch.undo()
    mix_module.mix_chunked(original, voice, 8000, target, block_minutes=0.05)
    assert sf.info(str(target)).frames == len(original)
    assert not list(tmp_path.glob("*.partial*"))


def test_mix_chunked_stops_when_the_level_stops_moving(tmp_path, monkeypatch) -> None:
    from stt import mix as mix_module

    original, _, voice = _signals(6.0, 8000)
    levels = iter([-30.0, -24.0, -24.02, -24.03])  # first measure, then the written file's: stuck at -24
    monkeypatch.setattr(mix_module, "stream_loudness", lambda blocks, rate, channels: next(levels))
    writes: list[int] = []
    real = mix_module.sf.SoundFile

    def counting(path, mode="r", *args, **kwargs):  # type: ignore[no-untyped-def]
        if mode == "w":
            writes.append(1)
        return real(path, mode, *args, **kwargs)

    monkeypatch.setattr(mix_module.sf, "SoundFile", counting)
    _, measured, gain = mix_module.mix_chunked(original, voice, 8000, tmp_path / "m.wav", block_minutes=0.05,
                                               loudness_lufs=-20.0)
    assert measured == -30.0 and len(writes) == 2  # the second pass did not get closer: no third one
    assert abs(gain - (10.0 + 4.0)) < 1e-9


def test_mix_chunked_tiny_step_ends_the_loop(tmp_path, monkeypatch) -> None:
    from stt import mix as mix_module

    original, _, voice = _signals(6.0, 8000)
    # +10 dB, then +6 dB more reaches the +6 dB cap: the next step would be 0 dB, so no third pass
    levels = iter([-30.0, -26.0, -23.0, -22.0])
    monkeypatch.setattr(mix_module, "stream_loudness", lambda blocks, rate, channels: next(levels))
    writes: list[int] = []
    real = mix_module.sf.SoundFile

    def counting(path, mode="r", *args, **kwargs):  # type: ignore[no-untyped-def]
        if mode == "w":
            writes.append(1)
        return real(path, mode, *args, **kwargs)

    monkeypatch.setattr(mix_module.sf, "SoundFile", counting)
    _, _, gain = mix_module.mix_chunked(original, voice, 8000, tmp_path / "m.wav", block_minutes=0.05,
                                        loudness_lufs=-20.0)
    assert len(writes) == 2 and abs(gain - 16.0) < 1e-9


def test_mix_chunked_dynamics_follow_the_whole_track_mix(tmp_path) -> None:
    """``--match-dynamics`` in blocks: the ducking envelope of the voice before its dynamics, the curve of the whole
    voice, as in ``mix(match_dynamics=True)``."""
    import soundfile as sf

    from stt.mix import mix_chunked, voice_dynamics_curve

    rate = 8000
    original, stem, voice = _signals(20.0, rate)
    voice = voice * np.where(np.arange(len(voice)) < 10 * rate, 1.0, 0.3).astype(np.float32)
    whole = mix(original, voice, rate, voices=stem, match_dynamics=True)
    curve = voice_dynamics_curve(voice, stem, rate)
    assert curve is not None
    out = tmp_path / "dyn.wav"
    mix_chunked(original, voice, rate, out, block_minutes=0.07, voices=stem, dynamics_curve=curve, subtype="FLOAT",
                ceiling=10.0)
    got, _ = sf.read(str(out), dtype="float32", always_2d=True)
    assert float(np.abs(got - whole).max()) < 1e-4


def test_mix_envelope_ignores_matched_dynamics() -> None:
    """The ducking follows the voice as given; only the voice layer gets the dynamics gain."""
    from stt.mix import voice_dynamics_curve

    rate = 1000
    rng = np.random.default_rng(3)
    original = (rng.standard_normal((6000, 2)) * 0.2).astype(np.float32)
    voice = np.zeros(6000, np.float32)
    voice[1000:5000] = (np.sin(np.arange(4000) * 0.3) * 0.05).astype(np.float32)
    from stt.mix import apply_dynamics_curve

    reference = original.copy()
    reference[3000:] *= 0.3  # the reference gets quieter: the voice is turned down there
    curve = voice_dynamics_curve(voice, reference, rate)
    assert curve is not None
    shaped = voice.copy()
    apply_dynamics_curve(shaped, curve)
    assert not np.allclose(shaped, voice)
    plain = mix(original, voice, rate)
    for matched in (mix(original, voice, rate, dynamics_curve=curve),
                    mix(original, voice, rate, match_dynamics=True, dynamics_reference=reference)):
        # the same ducked background as without dynamics: only the voice layer changed
        np.testing.assert_allclose(matched, plain + (shaped - voice)[:, None], atol=1e-6)


def test_local_limiter_has_no_level_jumps_at_block_seams(tmp_path) -> None:
    """A loud burst in one block must not lower the level of the next block (no per-block static correction)."""
    import soundfile as sf

    from stt.mix import mix_chunked

    rate = 8000
    n = 12 * rate
    t = np.arange(n) / rate
    original = np.stack([0.5 * np.sin(2 * np.pi * 2900 * t)] * 2, axis=1).astype(np.float32)
    original[2 * rate:2 * rate + 400] *= 2.6  # a burst far from any seam, in the first block
    voice = np.zeros(n, np.float32)
    out = tmp_path / "lim.wav"
    mix_chunked(original, voice, rate, out, block_minutes=0.05, subtype="FLOAT")  # 3 s blocks
    got, _ = sf.read(str(out), dtype="float32", always_2d=True)
    ceiling = 10 ** (-1.3 / 20)
    assert float(np.abs(got).max()) <= ceiling + 1e-6
    quiet = slice(5 * rate, 11 * rate)  # around the seams at 6 s and 9 s, far from the burst
    np.testing.assert_allclose(got[quiet], np.clip(original[quiet], -ceiling, ceiling), atol=1e-6)


def test_cli_block_minutes_with_match_dynamics_writes_the_same_mix(tmp_path) -> None:
    import soundfile as sf

    from stt import mix as stt_mix

    rate = 8000
    original, _, voice = _signals(15.0, rate)
    voice = voice * np.where(np.arange(len(voice)) < 7 * rate, 1.0, 0.25).astype(np.float32)
    media, dub = tmp_path / "ep.wav", tmp_path / "voice.wav"
    sf.write(str(media), original, rate, subtype="FLOAT")
    sf.write(str(dub), voice, rate, subtype="FLOAT")
    common = [str(media), str(dub), "--sample-rate", str(rate), "--full-duration", "--match-dynamics"]
    stt_mix.main([*common, "--out", str(tmp_path / "whole.wav")])
    stt_mix.main([*common, "--out", str(tmp_path / "blocks.wav"), "--block-minutes", "0.05"])
    whole, _ = sf.read(str(tmp_path / "whole.wav"))
    blocks, _ = sf.read(str(tmp_path / "blocks.wav"))
    assert whole.shape == blocks.shape
    assert float(np.abs(whole - blocks).max()) < 1e-2
