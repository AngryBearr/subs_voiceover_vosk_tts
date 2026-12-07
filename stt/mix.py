"""Mix the Russian voice-over track over the original audio, ducking the original under the voice.

    subs_env/bin/python -m stt.mix EPISODE.mkv VOICE.wav --out ep.ru.wav [--duck-db 12] [--mux ep.ru.mkv --srt ep.ru.srt]

The original stays audible (music, crowd, overlapping voices) and is lowered only while the
voice-over speaks, with a smooth attack/release. `--mux` writes a video copy (video stream is
not re-encoded) with the voice-over mix as the first audio track, the original as the second
and optional Russian subtitles; it needs an `ffmpeg` binary (PATH or `imageio-ffmpeg`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from stt.audio import audio_stream_index, load_audio
from utils.ffmpeg import ffmpeg_exe

log = logging.getLogger("stt.mix")

# Part of the key of a cached vocal stem: change it with the separator, its chunking or the resampling
SEPARATION_VERSION = 1
SEPARATOR_ID = "torchaudio.HDEMUCS_HIGH_MUSDB_PLUS;chunk=30;overlap=1"
_SEPARATION_LOCKS: dict[Path, threading.Lock] = {}
_SEPARATION_GUARD = threading.Lock()
MIX_BLOCK = 48000 * 60  # samples per block of ``mix`` / ``limit_peaks``: their temporaries stay ~minute-sized
_MIX_CEILING = 10 ** (-1.3 / 20)  # measured PCM headroom for the AAC192 -1 dBTP delivery target


def _resample(audio: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return audio
    import torch
    import torchaudio

    tensor = torch.from_numpy(np.ascontiguousarray(audio.T if audio.ndim == 2 else audio[None]))
    out = torchaudio.functional.resample(tensor, src, dst).numpy()
    return out.T if audio.ndim == 2 else out[0]


def speech_envelope(voice: np.ndarray, sample_rate: int, *, threshold_db: float = -45.0,
                    attack_s: float = 0.05, release_s: float = 0.3, hold_s: float = 0.25) -> np.ndarray:
    """0..1 per sample: 1 where the voice-over speaks (with hold), smoothed attack/release."""
    hop = int(sample_rate * 0.01)
    frames = len(voice) // hop + 1
    padded = np.pad(voice, (0, frames * hop - len(voice)))
    rms = np.sqrt(np.mean(padded.reshape(frames, hop) ** 2, axis=1) + 1e-12)
    active = (20 * np.log10(rms) > threshold_db).astype(np.float32)
    hold = int(hold_s / 0.01)
    if hold:  # keep the duck through short gaps between words
        active = (np.convolve(active, np.ones(hold, np.float32))[: len(active)] > 0).astype(np.float32)
    env = np.zeros_like(active)
    up, down = 0.01 / attack_s, 0.01 / release_s
    level = 0.0
    for i, target in enumerate(active):
        level = min(target, level + up) if target > level else max(target, level - down)
        env[i] = level
    return np.repeat(env, hop)[: len(voice)]


def _dynamics_rms(audio: np.ndarray, length: int, hop: int, window: int) -> np.ndarray:
    """Centered window RMS on a fixed frame grid; sample scratch is at most MIX_BLOCK + window."""
    frames = (length + hop - 1) // hop
    rms = np.empty(frames, np.float64)
    step = max(1, MIX_BLOCK // hop)
    for first in range(0, frames, step):
        centers = np.arange(first, min(frames, first + step)) * hop
        starts = np.maximum(0, centers - window // 2)
        stops = np.minimum(length, centers + (window + 1) // 2)
        left, right = int(starts[0]), int(stops[-1])
        power = np.zeros(right - left + 1, np.float64)
        part = audio[left:min(right, len(audio))]
        if not np.isfinite(part).all():
            raise ValueError("Dynamics audio must contain only finite samples")
        mono = part.mean(axis=1, dtype=np.float64) if audio.ndim == 2 else part
        np.square(mono, out=power[1:len(part) + 1])
        np.cumsum(power, out=power)
        rms[first:first + len(centers)] = np.sqrt(
            np.maximum(0.0, power[stops - left] - power[starts - left]) / (stops - starts))
    return rms


DynamicsCurve = tuple[np.ndarray, np.ndarray]  # (sample positions on the voice's timeline, gain in dB there)


def voice_dynamics_curve(voice: np.ndarray, reference: "Stem", sample_rate: int, *,
                         min_gain_db: float = -4.0, max_gain_db: float = 3.0,
                         strength: float = 0.6, smooth_s: float = 0.35) -> DynamicsCurve | None:
    """The smoothed gain curve of ``match_voice_dynamics`` (frame positions in samples, gain in dB), or None when the
    voice is left as it is. Small (one value per 15 ms): a long track can apply it block by block
    (``apply_dynamics_curve``), the curve being the whole track's, not a block's."""
    if voice.ndim != 1 or reference.ndim not in (1, 2) or (
            reference.ndim == 2 and reference.shape[1] not in (1, 2)):
        raise ValueError("Expected mono voice and mono/stereo reference")
    if voice.dtype.kind != "f" or reference.dtype.kind != "f":
        raise ValueError("Dynamics audio must be floating point")
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if not all(np.isfinite(v) for v in (min_gain_db, max_gain_db, strength, smooth_s)) or not (
            min_gain_db <= 0 <= max_gain_db and 0 <= strength <= 1 and smooth_s > 0):
        raise ValueError("Expected finite min_gain_db <= 0 <= max_gain_db, strength in [0, 1], smooth_s > 0")
    if not len(voice):
        return None
    hop = max(1, round(sample_rate * 0.015))
    window = max(1, round(sample_rate * 0.15))
    voice_db = 20 * np.log10(np.maximum(_dynamics_rms(voice, len(voice), hop, window), 1e-6))
    ref_db = 20 * np.log10(np.maximum(_dynamics_rms(reference, len(voice), hop, window), 1e-6))
    active = voice_db > -45.0
    if not active.any() or not strength:
        return None
    ref_active = active & (ref_db > -45.0)
    if not ref_active.any():
        return None  # no usable reference speech; never attenuate Russian speech against silence
    voice_median, ref_median = float(np.median(voice_db[active])), float(np.median(ref_db[ref_active]))
    if ref_median <= -80.0:
        return None
    ref_rel = ref_db - ref_median
    gain = np.clip(strength * (ref_rel - (voice_db - voice_median)),
                   min_gain_db, max_gain_db)
    gain *= np.clip((ref_rel + 12.0) / 6.0, 0.0, 1.0)
    gain[~active] = 0.0
    alpha = -np.expm1(-hop / (sample_rate * smooth_s))
    for indices in (range(len(gain)), range(len(gain) - 1, -1, -1)):
        level = 0.0
        for i in indices:
            level += alpha * (gain[i] - level)
            gain[i] = level
    return np.arange(len(gain)) * hop, gain


def apply_dynamics_curve(audio: np.ndarray, curve: DynamicsCurve, offset: int = 0) -> None:
    """Multiply ``audio`` (in place) by ``curve``; ``audio[0]`` is sample ``offset`` of the curve's timeline."""
    positions, gain = curve
    for start in range(0, len(audio), MIX_BLOCK):
        end = min(len(audio), start + MIX_BLOCK)
        block_gain = np.interp(np.arange(offset + start, offset + end), positions, gain)
        audio[start:end] *= np.power(10.0, block_gain / 20.0).astype(audio.dtype)


def match_voice_dynamics(voice: np.ndarray, reference: "Stem", sample_rate: int, *,
                         min_gain_db: float = -4.0, max_gain_db: float = 3.0,
                         strength: float = 0.6, smooth_s: float = 0.35,
                         inplace: bool = False) -> np.ndarray:
    """Gently match relative speech contrast, not absolute English/Russian recording levels.

    Compare 150 ms RMS windows every 15 ms, with reference median over frames where both Russian
    and original speech are above -45 dBFS (so a longer Russian tail does not pull the median down).
    The bounded correction fades smoothly to zero when the reference drops 6..12 dB below its median
    (protecting translated tails during English fade-outs/pauses). A forward/backward one-pole smoother
    and sample interpolation avoid gain steps. Only the output and small frame curves span the track;
    mono conversion, RMS scratch and gain application stay block-sized. A short reference ends in
    silence. ``reference`` may be an ``Int16Stem``. ``inplace`` reuses writable floating-point input, otherwise
    returns a float32 copy.
    """
    curve = voice_dynamics_curve(voice, reference, sample_rate, min_gain_db=min_gain_db, max_gain_db=max_gain_db,
                                 strength=strength, smooth_s=smooth_s)
    out = voice if inplace and voice.flags.writeable else voice.astype(np.float32, copy=True)
    if curve is not None:
        apply_dynamics_curve(out, curve)
    return out


def mix(original: "Stem", voice: np.ndarray, sample_rate: int, *, duck_db: float = 12.0,
        voice_gain_db: float = 0.0, extra: list[tuple[np.ndarray, float]] | None = None,
        voices: "Stem | None" = None, rest_duck_db: float = 3.0,
        match_dynamics: bool = False, dynamics_strength: float = 0.6,
        dynamics_min_gain_db: float = -4.0, dynamics_max_gain_db: float = 3.0,
        dynamics_smooth_s: float = 0.35, dynamics_reference: "Stem | None" = None,
        dynamics_curve: DynamicsCurve | None = None, dynamics_offset: int = 0) -> np.ndarray:
    """Stereo mix: original * ducking gain + voice (centered) + `extra` layers (not ducking).

    With ``voices`` (the original's vocal stem, same shape) only the voices are ducked by
    ``duck_db``; music and effects (original - voices) only by ``rest_duck_db``.
    ``match_dynamics`` uses ``dynamics_reference``, then ``voices``, then ``original`` as reference;
    ``dynamics_curve`` (``voice_dynamics_curve`` of the whole track, ``voice[0]`` at its sample ``dynamics_offset``)
    is applied instead when given. The ducking envelope always follows the voice before its dynamics are matched.
    """
    length = max([len(original), len(voice)] + [len(e) for e, _ in extra or []])
    env = speech_envelope(np.pad(voice, (0, length - len(voice))) if len(voice) < length else voice, sample_rate)
    if dynamics_curve is not None:
        voice = voice.astype(np.float32, copy=True)
        apply_dynamics_curve(voice, dynamics_curve, dynamics_offset)
    elif match_dynamics:
        voice = match_voice_dynamics(
            voice, dynamics_reference if dynamics_reference is not None else (
                voices if voices is not None else original), sample_rate,
            strength=dynamics_strength, min_gain_db=dynamics_min_gain_db,
            max_gain_db=dynamics_max_gain_db, smooth_s=dynamics_smooth_s)
    # Block by block into one preallocated array: a whole-episode expression made ~6 full-length temporaries
    # (a 131-min episode needed ~20 GB of RAM); the arithmetic per sample is the same, so is the result.
    out = np.empty((length, original.shape[1]), dtype=np.float32)
    for start in range(0, length, MIX_BLOCK):
        end = min(length, start + MIX_BLOCK)
        block_env = env[start:end]
        block = _block(original, start, end)
        duck = 1.0 - (1.0 - 10 ** (-duck_db / 20)) * block_env
        if voices is not None:
            block_voices = _block(voices, start, end)
            duck_rest = 1.0 - (1.0 - 10 ** (-rest_duck_db / 20)) * block_env
            part = (block - block_voices) * duck_rest[:, None] + block_voices * duck[:, None]
        else:
            part = block * duck[:, None]
        part = part + (_block(voice, start, end) * 10 ** (voice_gain_db / 20))[:, None]
        for layer, gain_db in extra or []:
            part += (_block(layer, start, end) * 10 ** (gain_db / 20))[:, None]
        out[start:end] = part  # peaks above 1.0 are handled by ``limit_peaks`` (never by scaling the whole track)
    return out


def _block(audio: "Stem", start: int, end: int) -> np.ndarray:
    """``audio[start:end]`` zero-padded to ``end - start`` samples (a track shorter than the mix ends in silence)."""
    part = audio[start:end]
    if len(part) == end - start:
        return np.asarray(part)
    pad = ((0, end - start - len(part)),) + ((0, 0),) * (audio.ndim - 1)
    return np.pad(part, pad)


LOCAL_LIMIT_PASSES = 3  # limiter passes of ``limit_peaks(local=True)`` before the final sample clip


def limit_peaks(audio: np.ndarray, sample_rate: int, ceiling: float = 0.97, lookahead_s: float = 0.005, *,
                inplace: bool = False, local: bool = False) -> np.ndarray:
    """Linked-channel 4x true-peak lookahead limiter; ``ceiling`` is a linear amplitude.

    Detect and smooth gain at 4x, apply it on the original sample grid, then verify the interpolated
    output and correct any residual overshoot. Quiet audio is returned unchanged. Overlapping blocks
    include the FIR and gain-filter support, retaining unmodified history even with ``inplace=True``.
    Only the optional output is episode-sized; all scratch arrays are bounded by ``MIX_BLOCK``.

    The residual overshoot is corrected by one static gain over the whole input (continuous for a whole track).
    ``local=True`` (pieces of a longer track, ``mix_chunked``) never does that, since each piece would get a gain of
    its own and the level would jump at the seams: the limiter runs again where a peak is left, and a last hard clip
    at ``ceiling`` takes what remains, both depending only on the neighbouring samples.
    """
    if audio.size == 0:
        return audio
    if _true_peak(audio) <= ceiling:
        return audio
    out = _limit_pass(audio, sample_rate, ceiling, lookahead_s, inplace=inplace)
    if local:
        for _ in range(LOCAL_LIMIT_PASSES - 1):
            if _true_peak(out) <= ceiling:
                break
            out = _limit_pass(out, sample_rate, ceiling, lookahead_s, inplace=True)
        for start in range(0, len(out), MIX_BLOCK):
            np.clip(out[start:start + MIX_BLOCK], -ceiling, ceiling, out=out[start:start + MIX_BLOCK])
        return out
    # Gain modulation can introduce a small interpolation overshoot. A linked static correction
    # is continuous across every seam and does not require an episode-sized verification buffer.
    correction = min(1.0, ceiling / max(_true_peak(out), 1e-9))
    if correction < 1.0:
        for start in range(0, len(out), MIX_BLOCK):
            out[start:start + MIX_BLOCK] *= np.float32(correction)
    return out


def _limit_pass(audio: np.ndarray, sample_rate: int, ceiling: float, lookahead_s: float, *,
                inplace: bool) -> np.ndarray:
    """One pass of the lookahead limiter of ``limit_peaks`` (no residual correction)."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    from scipy.signal import resample_poly

    reach = max(1, int(lookahead_s * sample_rate * 4))
    # resample_poly's default FIR has 10 input samples of support on either side.
    overlap = (2 * reach + 3) // 4 + 16
    out = audio if inplace and audio.dtype == np.float32 and audio.flags.writeable else np.empty(audio.shape, np.float32)
    history = audio[:0].copy()
    for start in range(0, len(audio), MIX_BLOCK):
        end = min(len(audio), start + MIX_BLOCK)
        left, right = max(0, start - overlap), min(len(audio), end + overlap)
        block = np.concatenate((history, audio[start:right]))
        # Save the *input* tail before writing; a small MIX_BLOCK may be shorter than the overlap.
        history = block[max(0, end - overlap - left):end - left].copy()
        high = resample_poly(block, 4, 1, axis=0, window=("kaiser", 8.6))
        np.abs(high, out=high)
        peak = high.max(axis=1) if audio.ndim == 2 else high
        gain = np.minimum(1.0, ceiling / np.maximum(peak, 1e-9)).astype(np.float32)
        del high, peak
        minimum_filter1d(gain, 2 * reach + 1, mode="nearest", output=gain)
        uniform_filter1d(gain, reach + 1, mode="nearest", output=gain)
        g = gain[(start - left) * 4:(end - left) * 4:4]
        out[start:end] = block[start - left:end - left] * (g[:, None] if audio.ndim == 2 else g)
        del gain, g, block
    return out


def _true_peak(audio: np.ndarray) -> float:
    """Maximum 4x Kaiser-FIR interpolated amplitude, with exact FIR overlap at block seams."""
    from scipy.signal import resample_poly

    peak = 0.0
    for start in range(0, len(audio), MIX_BLOCK):
        end = min(len(audio), start + MIX_BLOCK)
        left, right = max(0, start - 16), min(len(audio), end + 16)
        high = resample_poly(audio[left:right], 4, 1, axis=0, window=("kaiser", 8.6))
        core = high[(start - left) * 4:(end - left) * 4]
        np.abs(core, out=core)
        peak = max(peak, float(core.max()))
        del high, core
    return peak


def integrated_loudness(audio: np.ndarray, sample_rate: int) -> float:
    """Integrated loudness in LUFS (EBU R128) of (samples, channels) float audio, measured by ffmpeg's
    ``ebur128`` filter fed through a pipe; ``-inf`` for silence."""
    if audio.ndim == 1:
        audio = audio[:, None]
    step = sample_rate * 30
    blocks = (audio[start:start + step] for start in range(0, len(audio), step))
    return stream_loudness(blocks, sample_rate, audio.shape[1])


def stream_loudness(blocks: Iterable[np.ndarray], sample_rate: int, channels: int) -> float:
    """``integrated_loudness`` of audio given as consecutive (samples, channels) blocks: only one block is in RAM."""
    cmd = [ffmpeg_exe(), "-hide_banner", "-nostats", "-f", "f32le", "-ar", str(sample_rate),
           "-ac", str(channels), "-i", "-", "-af", "ebur128=peak=none", "-f", "null", "-"]
    with tempfile.TemporaryFile() as err:  # ebur128 logs a line every 100 ms: a pipe could fill up and stall
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err)
        assert proc.stdin is not None
        try:
            for block in blocks:
                proc.stdin.write(np.ascontiguousarray(block, dtype=np.float32).tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        code = proc.wait()
        err.seek(0)
        text = err.read().decode("utf-8", errors="replace")
    found = re.findall(r"^\s+I:\s+(-?inf|-?[\d.]+) LUFS", text, flags=re.MULTILINE)
    if code != 0 or not found:
        raise RuntimeError(f"ffmpeg ebur128 failed (code {code}): {text[-300:]}")
    return float(found[-1])


def finish_mix(audio: np.ndarray, sample_rate: int, loudness_lufs: float | None,
               ceiling: float = _MIX_CEILING, *, inplace: bool = False) -> tuple[np.ndarray, float | None, float]:
    """Normalize and true-peak limit; default PCM headroom is intended for AAC192 at <= -1 dBTP.

    Recheck loudness after limiting, correcting in bounded passes without retaining the input.
    Unreachable targets are logged, not achieved by raising the ceiling. Returns ``(audio, loudness
    before, cumulative gain applied in dB)``; ``inplace`` may overwrite writable float32 input.
    AAC can create new peaks: headroom is measured engineering margin, not a codec guarantee.
    """
    measured: float | None = None
    gain_db = 0.0
    if loudness_lufs is None:
        return limit_peaks(audio, sample_rate, ceiling, inplace=inplace), measured, gain_db
    measured = integrated_loudness(audio, sample_rate)
    if not np.isfinite(measured):
        return limit_peaks(audio, sample_rate, ceiling, inplace=inplace), measured, gain_db
    if not (inplace and audio.dtype == np.float32 and audio.flags.writeable):
        audio = audio.astype(np.float32, copy=True)
    current = measured
    after = measured
    extra_gain_db = 0.0
    max_extra_gain_db = 6.0
    prev_after: float | None = None
    for _ in range(6):
        adjustment = loudness_lufs - current
        if prev_after is not None and adjustment > 0.0:
            headroom = max_extra_gain_db - extra_gain_db
            if headroom <= 0.05:
                break
            adjustment = min(adjustment, headroom)
            extra_gain_db += adjustment
        gain_db += adjustment
        for start in range(0, len(audio), MIX_BLOCK):
            audio[start:start + MIX_BLOCK] *= np.float32(10 ** (adjustment / 20))
        audio = limit_peaks(audio, sample_rate, ceiling, inplace=True)
        after = integrated_loudness(audio, sample_rate)
        if not np.isfinite(after) or abs(after - loudness_lufs) <= 0.1:
            break
        if prev_after is not None and abs(after - prev_after) < 0.05:
            break
        prev_after = after
        current = after
    if not np.isfinite(after) or abs(after - loudness_lufs) > 0.2:
        log.warning("Mix loudness %.1f LUFS misses target %.1f after limiting", after, loudness_lufs)
    return audio, measured, gain_db


def _hop_floor(value: int, sample_rate: int) -> int:
    """``value`` rounded down to the 10 ms frame grid of ``speech_envelope``."""
    hop = max(1, int(sample_rate * 0.01))
    return value // hop * hop


def mix_chunked(original: "Stem", voice: np.ndarray, sample_rate: int, out_path: Path, *, block_minutes: float,
                overlap_s: float = 2.0, duck_db: float = 12.0, voice_gain_db: float = 0.0,
                extra: list[tuple[np.ndarray, float]] | None = None, voices: "Stem | None" = None,
                rest_duck_db: float = 3.0, loudness_lufs: float | None = None, ceiling: float = _MIX_CEILING,
                subtype: str = "PCM_16", fmt: str = "WAV",
                dynamics_curve: DynamicsCurve | None = None) -> tuple[int, float | None, float]:
    """``mix`` + ``finish_mix`` of a long track block by block, streamed into ``out_path`` (never a whole-track output).

    Each block of ``block_minutes`` is mixed with ``overlap_s`` of context on both sides (the ducking envelope
    settles within the context, the limiter sees its lookahead) and only its core is written. ``original`` and
    ``voices`` may be memory-mapped arrays or ``Int16Stem``: only the sliced blocks are read. With ``loudness_lufs``
    a first pass measures the mix (streamed into ffmpeg), the second applies the gain and the limiter and writes;
    the written file is measured again and corrected (at most two more passes, at most +6 dB above the first gain;
    a step under 0.05 dB or a level that stops getting closer to the target ends it). The limiter is the local one
    (``limit_peaks(local=True)``): no gain of a block's own, so no level jumps at the seams. The file is written as a
    ``.partial`` beside ``out_path`` and appears only when every pass is done. ``block_minutes <= 0`` means one
    block. ``dynamics_curve`` (``voice_dynamics_curve`` of the whole voice: its medians are the track's, not a
    block's) is applied per block after the ducking envelope is taken from the voice as it is, as ``mix`` does.
    Returns ``(length, loudness before, gain applied in dB)``."""
    length = max([len(original), len(voice)] + [len(e) for e, _ in extra or []])
    channels = int(original.shape[1])
    block = max(1, length) if block_minutes <= 0 else max(1, int(block_minutes * 60 * sample_rate))
    overlap = max(0, int(overlap_s * sample_rate))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(f"{out_path.stem}.{os.getpid()}.{threading.get_ident()}.partial{out_path.suffix}")

    def blocks(gain_db: float, limit: bool) -> Iterator[np.ndarray]:
        for start in range(0, length, block):
            end = min(length, start + block)
            left, right = _hop_floor(max(0, start - overlap), sample_rate), min(length, end + overlap)
            part = mix(_block(original, left, right), _block(voice, left, right), sample_rate, duck_db=duck_db,
                       voice_gain_db=voice_gain_db, rest_duck_db=rest_duck_db,
                       voices=None if voices is None else _block(voices, left, right),
                       extra=[(_block(layer, left, right), g) for layer, g in extra or []],
                       dynamics_curve=dynamics_curve, dynamics_offset=left)
            if gain_db:
                part *= np.float32(10 ** (gain_db / 20))
            if limit:
                part = limit_peaks(part, sample_rate, ceiling, inplace=True, local=True)
            yield part[start - left:end - left]

    def write(gain_db: float) -> None:
        with sf.SoundFile(str(partial), "w", samplerate=sample_rate, channels=channels, subtype=subtype,
                          format=fmt) as file:
            for part in blocks(gain_db, True):
                file.write(part)

    def measure_file() -> float:
        def read() -> Iterator[np.ndarray]:
            with sf.SoundFile(str(partial)) as file:
                for part in file.blocks(blocksize=MIX_BLOCK, dtype="float32", always_2d=True):
                    yield part

        return stream_loudness(read(), sample_rate, channels)

    try:
        if loudness_lufs is None:
            write(0.0)
            os.replace(partial, out_path)
            return length, None, 0.0
        measured = stream_loudness(blocks(0.0, False), sample_rate, channels)
        if not np.isfinite(measured):
            write(0.0)
            os.replace(partial, out_path)
            return length, measured, 0.0
        first = gain_db = loudness_lufs - measured
        after = measured
        previous: float | None = None
        for _ in range(3):
            write(gain_db)
            after = measure_file()
            if not np.isfinite(after) or abs(after - loudness_lufs) <= 0.1:
                break
            if previous is not None and abs(after - loudness_lufs) >= abs(previous - loudness_lufs) - 0.05:
                break  # the limiter eats the gain: another pass would not get closer
            step = loudness_lufs - after
            if step > 0:
                step = min(step, first + 6.0 - gain_db)
            if abs(step) < 0.05:
                break
            previous = after
            gain_db += step
        if not np.isfinite(after) or abs(after - loudness_lufs) > 0.2:
            log.warning("Mix loudness %.1f LUFS misses target %.1f after limiting", after, loudness_lufs)
        os.replace(partial, out_path)
        return length, measured, gain_db
    finally:
        partial.unlink(missing_ok=True)


SPILL_PREFIX = ".mix-original."
STALE_SPILL_S = 12 * 3600  # a spilled original this old is left over from a killed mix


def _remove_stale_spills(folder: Path, max_age_s: float = STALE_SPILL_S) -> None:
    """Delete the ``_spill_to_disk`` files of ``folder`` older than ``max_age_s`` (a mix killed before its cleanup)."""
    now = time.time()
    for path in folder.glob(f"{SPILL_PREFIX}*.npy"):
        try:
            if now - path.stat().st_mtime > max_age_s:
                path.unlink(missing_ok=True)
                log.info("Removed a stale spilled original %s", path.name)
        except OSError:
            continue


def _spill_to_disk(audio: np.ndarray, folder: Path) -> tuple[np.ndarray, Path]:
    """``audio`` written to a temporary ``.npy`` in ``folder`` and memory-mapped back (the RAM copy can be freed).
    The file is removed if writing it fails; old ones of killed mixes are removed first."""
    folder.mkdir(parents=True, exist_ok=True)
    _remove_stale_spills(folder)
    handle, name = tempfile.mkstemp(prefix=SPILL_PREFIX, suffix=".npy", dir=folder)
    path = Path(name)
    try:
        os.close(handle)
        np.save(path, np.ascontiguousarray(audio, dtype=np.float32))
        return np.load(path, mmap_mode="r"), path
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def separation_path(cache_dir: Path, media: Path, start: float, duration: float | None, sample_rate: int,
                    media_stream: int = 0) -> Path:
    """File of the cached vocal stem of an interval of ``media`` (decoded at ``sample_rate``): the key holds the media's
    identity (path, size, time), the interval, the rate, the separator and ``SEPARATION_VERSION``, and the audio stream
    when it is not the first (``media_stream``; the first keeps the keys of earlier runs)."""
    media = Path(media).resolve()
    stat = media.stat()
    parts: list[Any] = [str(media), stat.st_size, stat.st_mtime_ns, round(start, 3),
                        None if duration is None else round(duration, 3), sample_rate, SEPARATOR_ID,
                        SEPARATION_VERSION]
    if media_stream:
        parts.append(f"a:{media_stream}")
    key = json.dumps(parts)
    return cache_dir / f"voices.{hashlib.sha1(key.encode('utf-8')).hexdigest()[:16]}.npy"


VOCALS_16K = "vocals.16k.wav"  # compact mono copy of the vocal stem beside the cache (``stt.review`` reuses it)
VOCALS_16K_META = "vocals.16k.json"  # what ``VOCALS_16K`` was made from: the source, the interval, the separator
VOCALS_RATE = 16000
VOCALS_START_TOLERANCE_S = 0.5  # a copy whose start is further off than this is of another interval
_INT16_SCALE = 32767.0


class Int16Stem:
    """Read-only float32 view of a memory-mapped int16 vocal stem: every slice comes back scaled to [-1, 1].

    Behaves like the (samples, channels) float32 array the mix expects (``shape``, ``ndim``, ``dtype``, ``len``,
    slicing, ``np.asarray``) while only the sliced block is ever materialized."""

    def __init__(self, data: np.ndarray) -> None:
        self._data = data
        self.shape: tuple[int, ...] = tuple(data.shape)
        self.ndim: int = data.ndim
        self.dtype = np.dtype(np.float32)

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, key: Any) -> np.ndarray:
        part = np.array(self._data[key], dtype=np.float32)
        part *= np.float32(1.0 / _INT16_SCALE)
        return part

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        whole = self[:]
        return whole if dtype is None else whole.astype(dtype, copy=False)


Stem = np.ndarray | Int16Stem


def load_stem(cache: Path, shape: tuple[int, ...] | None = None) -> Stem | None:
    """A cached vocal stem (``separation_path``), memory-mapped: float32 files (older caches) as they are, int16
    files through ``Int16Stem``; None when missing, unreadable, of another dtype or not of ``shape``."""
    try:
        data = np.load(cache, mmap_mode="r")
    except (OSError, ValueError):
        return None
    if shape is not None and tuple(data.shape) != tuple(shape):
        return None
    if data.dtype == np.float32:
        return data
    if data.dtype == np.int16:
        return Int16Stem(data)
    return None


def _save_int16_stem(voices: np.ndarray, cache: Path) -> None:
    """Write ``voices`` to ``cache`` as int16 (half the size of float32), block by block, whole or not at all."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    partial = cache.with_name(f"{cache.stem}.{os.getpid()}.{threading.get_ident()}.partial")
    try:
        out = np.lib.format.open_memmap(partial, mode="w+", dtype=np.int16, shape=voices.shape)
        for start in range(0, len(voices), MIX_BLOCK):
            block = np.clip(np.asarray(voices[start:start + MIX_BLOCK], dtype=np.float32), -1.0, 1.0)
            out[start:start + MIX_BLOCK] = np.round(block * _INT16_SCALE).astype(np.int16)
        out.flush()
        del out
        partial.replace(cache)
    finally:
        partial.unlink(missing_ok=True)


_VOCALS_LOCKS: dict[Path, threading.Lock] = {}


def _dir_lock(registry: dict[Path, threading.Lock], key: Path) -> threading.Lock:
    """One lock per resolved path: the same folder named two ways is still one folder."""
    with _SEPARATION_GUARD:
        return registry.setdefault(Path(key).resolve(), threading.Lock())


def _identity(path: Path, prefix: str) -> dict[str, Any]:
    stat = Path(path).stat()
    return {f"{prefix}_size": stat.st_size, f"{prefix}_mtime_ns": stat.st_mtime_ns}


def _number(value: Any) -> float | None:
    """A finite int/float (not a bool), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if np.isfinite(value) else None


def _read_vocals_meta(cache_dir: Path) -> dict[str, Any] | None:
    """``vocals.16k.json`` of ``cache_dir`` when it is a readable object with a numeric start and duration."""
    try:
        meta = json.loads((cache_dir / VOCALS_16K_META).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict) or _number(meta.get("start_s")) is None or _number(meta.get("duration_s")) is None:
        return None
    return meta


_SOURCE_KEYS = ("audio_size", "audio_mtime_ns", "media_size", "media_mtime_ns", "media_path", "media_stream")


def _same_source(old: dict[str, Any], new: dict[str, Any]) -> bool:
    """Are two ``vocals.16k.json`` of the same separator, source file and start?"""
    return (old.get("separation_version") == new.get("separation_version")
            and abs(float(old["start_s"]) - float(new["start_s"])) <= 1e-3
            and all(old.get(key) == new.get(key) for key in _SOURCE_KEYS))


def write_vocals_16k(cache_dir: Path, vocals: "Stem", sample_rate: int, *, start_s: float = 0.0,
                     audio_path: Path | None = None, media_path: Path | None = None,
                     force: bool = False, media_stream: int = 0) -> Path | None:
    """``cache_dir/vocals.16k.wav``: mono PCM_16 copy of a vocal stem (mono or (samples, channels), at
    ``sample_rate``, starting ``start_s`` seconds into the source) at 16 kHz, ~30 MB per hour, streamed block by
    block and written whole or not at all, with ``vocals.16k.json`` beside it: ``separation_version``, ``start_s``,
    ``duration_s``, ``sample_rate`` and the identity of the source (``audio_size`` / ``audio_mtime_ns`` of
    ``audio_path``, the separated ``audio.wav``; ``media_size`` / ``media_mtime_ns`` / ``media_path`` of
    ``media_path``, the video the mix separated; ``media_stream``, its audio stream, recorded when not the first).

    A copy of the same source and start that is as long or longer is kept (a test piece must not replace the full
    episode's); a copy of another start or source, one without (readable) metadata, or ``force`` is replaced, the
    WAV and the JSON together (under one lock per folder; the old JSON goes first, so a reader never pairs a new
    WAV with old metadata). Returns the WAV's path when it now holds these vocals (written or kept), None when
    writing failed (a convenience copy: the caller goes on without it)."""
    import soxr

    from utils.atomic_io import write_text_atomic

    cache_dir = Path(cache_dir)
    wav, meta_path = cache_dir / VOCALS_16K, cache_dir / VOCALS_16K_META
    seconds = len(vocals) / sample_rate
    try:
        meta: dict[str, Any] = {"separation_version": SEPARATION_VERSION, "start_s": round(float(start_s), 3),
                                "duration_s": round(seconds, 3), "sample_rate": VOCALS_RATE}
        if audio_path is not None and Path(audio_path).exists():
            meta.update(_identity(Path(audio_path), "audio"))
        if media_path is not None and Path(media_path).exists():
            meta.update(_identity(Path(media_path), "media"))
            meta["media_path"] = str(Path(media_path).resolve())
            if media_stream:
                meta["media_stream"] = int(media_stream)
    except OSError as error:
        log.warning("Could not write %s: %s", wav, error)
        return None
    with _dir_lock(_VOCALS_LOCKS, cache_dir):
        old = _read_vocals_meta(cache_dir)
        if not force and old is not None and wav.exists() and _same_source(old, meta):
            try:
                existing = sf.info(str(wav)).duration
            except (OSError, RuntimeError):
                existing = None
            if existing is not None and abs(existing - float(old["duration_s"])) <= 0.5 \
                    and existing >= seconds - 0.5:
                return wav
        cache_dir.mkdir(parents=True, exist_ok=True)
        partial = wav.with_name(f"{wav.stem}.{os.getpid()}.{threading.get_ident()}.partial.wav")
        try:
            stream = soxr.ResampleStream(sample_rate, VOCALS_RATE, 1, dtype="float32") \
                if sample_rate != VOCALS_RATE else None
            with sf.SoundFile(str(partial), "w", samplerate=VOCALS_RATE, channels=1, subtype="PCM_16",
                              format="WAV") as file:
                for start in range(0, len(vocals), MIX_BLOCK):
                    block = np.asarray(vocals[start:start + MIX_BLOCK], dtype=np.float32)
                    mono = np.ascontiguousarray(block.mean(axis=1) if block.ndim == 2 else block, dtype=np.float32)
                    if stream is not None:
                        mono = stream.resample_chunk(mono, last=start + MIX_BLOCK >= len(vocals))
                    file.write(np.clip(mono, -1.0, 1.0))
            meta["duration_s"] = round(sf.info(str(partial)).duration, 3)
            meta_path.unlink(missing_ok=True)
            os.replace(partial, wav)
            write_text_atomic(meta_path, json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
        except Exception as error:  # noqa: BLE001 - only a convenience copy: the mix goes on without it
            log.warning("Could not write %s: %s", wav, error)
            return None
        finally:
            partial.unlink(missing_ok=True)
    return wav


def _source_matches(meta: dict[str, Any], audio_path: Path | None) -> bool:
    """Does the source recorded in ``meta`` match the episode of ``audio_path`` (its ``audio.wav``)? The audio's
    size and time when the copy was made from it; the size and start of ``source.json`` beside it when the copy was
    made from the video. Nothing to compare (no ``audio_path``, no such fields): a match."""
    if audio_path is None or not Path(audio_path).exists():
        return True
    audio_path = Path(audio_path)
    if "audio_size" in meta and "audio_mtime_ns" in meta:
        stat = audio_path.stat()
        if meta["audio_size"] != stat.st_size or meta["audio_mtime_ns"] != stat.st_mtime_ns:
            return False
    if "media_size" in meta or "media_mtime_ns" in meta:
        source_path = audio_path.parent / "source.json"
        if source_path.exists():
            try:
                source = json.loads(source_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return False
            if not isinstance(source, dict):
                return False
            if "size" in source and source.get("size") != meta.get("media_size"):
                return False
            start = _number(source.get("start") or 0.0)
            if start is None or abs(start - float(meta["start_s"])) > VOCALS_START_TOLERANCE_S:
                return False
            if int(source.get("audio_stream") or 0) != int(meta.get("media_stream") or 0):
                return False  # separated from another audio stream of the video
    return True


def _vocals_wav_trusted(cache_dir: Path, want_s: float, expected_start_s: float, audio_path: Path | None,
                        tolerance_s: float) -> bool:
    """May ``vocals.16k.wav`` of ``cache_dir`` stand for the audio asked for (see ``load_cached_vocals_mono``)?"""
    meta = _read_vocals_meta(cache_dir)
    if meta is None:
        if (cache_dir / VOCALS_16K_META).exists():
            return False  # broken metadata: of unknown audio
        # an older copy without metadata: trusted only where nothing could tell it apart anyway
        return expected_start_s == 0.0 and audio_path is None
    return (meta.get("separation_version") == SEPARATION_VERSION
            and abs(float(meta["start_s"]) - float(expected_start_s)) <= VOCALS_START_TOLERANCE_S
            and abs(float(meta["duration_s"]) - want_s) <= tolerance_s
            and _source_matches(meta, audio_path))


def _mono_resampled(audio: "Stem", rate: int, target_rate: int, n_samples: int) -> np.ndarray:
    """Mono float32 at ``target_rate``, exactly ``n_samples`` long (zero-padded), streamed block by block: only a
    ``MIX_BLOCK`` of ``audio`` (an int16 ``Int16Stem`` too) is ever converted to float32 at a time."""
    import soxr

    out = np.zeros(n_samples, np.float32)
    stream = soxr.ResampleStream(rate, target_rate, 1, dtype="float32") if rate != target_rate else None
    position = 0
    for start in range(0, len(audio), MIX_BLOCK):
        if position >= n_samples:
            break
        block = np.asarray(audio[start:start + MIX_BLOCK], dtype=np.float32)
        mono = np.ascontiguousarray(block.mean(axis=1) if block.ndim == 2 else block, dtype=np.float32)
        del block
        if stream is not None:
            mono = stream.resample_chunk(mono, last=start + MIX_BLOCK >= len(audio))
        take = min(len(mono), n_samples - position)
        out[position:position + take] = mono[:take]
        position += take
    return out


def _verified_npy_names(cache_dir: Path, audio_path: Path | None, expected_start_s: float,
                        npy_rate: int) -> set[str] | None:
    """Names of the ``*.npy`` stems in ``cache_dir`` that may stand for the episode of ``audio_path``.

    None (any stem of the right duration, as before) without ``audio_path`` or without a ``source.json`` beside it.
    With one, only the stems ``separation_path`` names for its video and audio stream (``audio_stream``; full
    episode, at ``expected_start_s`` or the recorded start, at ``npy_rate``): a stem of another audio stream of the
    same length must never pass. An unreadable ``source.json`` or a missing video gives the empty set."""
    if audio_path is None:
        return None
    source_path = Path(audio_path).parent / "source.json"
    if not source_path.exists():
        return None
    try:
        source = json.loads(source_path.read_text(encoding="utf-8"))
        media = Path(str(source["media"]))
        stream = int(source.get("audio_stream") or 0)
        starts = {float(expected_start_s), float(source.get("start") or 0.0)}
        return {separation_path(cache_dir, media, start, None, npy_rate, stream).name for start in starts}
    except (OSError, ValueError, TypeError, KeyError) as error:
        log.info("Cached voices in %s not checked against %s (%s): no .npy stem is used", cache_dir, source_path,
                 error)
        return set()


def load_cached_vocals_mono(cache_dir: Path, target_rate: int, n_samples: int, *, expected_start_s: float = 0.0,
                            audio_path: Path | None = None, npy_rate: int = 48000,
                            tolerance_s: float = 2.0) -> np.ndarray | None:
    """The episode's vocal stem from a mix's ``separation/`` folder as mono float32 at ``target_rate``, exactly
    ``n_samples`` long (trimmed or zero-padded), or None when there is none of this audio.

    ``vocals.16k.wav`` comes first, when its ``vocals.16k.json`` says it is of this separator, starts within
    ``VOCALS_START_TOLERANCE_S`` of ``expected_start_s``, lasts within ``tolerance_s`` of ``n_samples / target_rate``
    and is of the same source as ``audio_path`` (the episode's ``audio.wav``: its size and time, or the size and
    start of the ``source.json`` beside it). A copy without metadata is used only with ``expected_start_s == 0``
    and no ``audio_path``. Otherwise the newest ``*.npy`` stem (assumed at ``npy_rate``, the mix's rate) of the
    right duration, read block by block; with a ``source.json`` beside ``audio_path`` only a stem whose name
    ``separation_path`` gives for its video and audio stream (``_verified_npy_names``: a full-episode separation),
    never one of another audio stream that happens to be as long."""
    cache_dir = Path(cache_dir)
    want = n_samples / target_rate
    wav = cache_dir / VOCALS_16K
    with _dir_lock(_VOCALS_LOCKS, cache_dir):
        if wav.exists() and _vocals_wav_trusted(cache_dir, want, expected_start_s, audio_path, tolerance_s):
            try:
                info = sf.info(str(wav))
                if abs(info.duration - want) <= tolerance_s:
                    frames = min(info.frames, int(np.ceil(n_samples * info.samplerate / target_rate)) + 1)
                    data, rate = sf.read(str(wav), frames=frames, dtype="float32", always_2d=True)
                    return _mono_resampled(data, int(rate), target_rate, n_samples)
            except (OSError, RuntimeError) as error:
                log.warning("Cached vocals %s unreadable: %s", wav, error)
    if not cache_dir.is_dir():
        return None
    allowed = _verified_npy_names(cache_dir, audio_path, expected_start_s, npy_rate)
    for npy in sorted(cache_dir.glob("*.npy"), key=lambda p: p.stat().st_mtime, reverse=True):
        if npy.name.startswith(SPILL_PREFIX):
            continue  # a mix's spilled original, not voices
        if allowed is not None and npy.name not in allowed:
            continue  # of another video, interval or audio stream (or of unknown origin)
        stem = load_stem(npy)
        if stem is None or abs(len(stem) / npy_rate - want) > tolerance_s:
            continue
        return _mono_resampled(stem, npy_rate, target_rate, n_samples)
    return None


def separated_voices(original: np.ndarray, sample_rate: int, cache: Path | None,
                     peaks_file: Path | None = None, *, start_s: float = 0.0,
                     media_path: Path | None = None, media_stream: int = 0) -> Stem:
    """The original's vocal stem (Hybrid Demucs) at ``sample_rate``, same shape as ``original``. With ``cache`` (a file
    from ``separation_path``) it is computed once: engines mixing at the same time wait for the first one and read its
    result; the file is written whole or not at all, as int16 (half the size of float32; older float32 caches are still
    read), and every engine gets the cached copy so their mixes match. Beside it goes ``vocals.16k.wav``, a compact mono
    copy for ``stt.review`` (``write_vocals_16k`` with ``start_s`` and ``media_path``: the interval and the video it
    is of; read by ``load_cached_vocals_mono``). If the card runs out of memory the separation is tried once more and
    then done on the CPU. The peak VRAM goes to ``peaks_file`` (see ``stt.gpu_budget``)."""
    lock = _dir_lock(_SEPARATION_LOCKS, cache) if cache else None
    with lock or nullcontext():
        if cache is not None and cache.exists():
            cached = load_stem(cache, original.shape)
            if cached is not None:
                log.info("Original voices: reused %s", cache.name)
                write_vocals_16k(cache.parent, cached, sample_rate, start_s=start_s, media_path=media_path,
                                 media_stream=media_stream)
                return cached
            log.warning("Cached voices %s unreadable or of another shape: separating again", cache.name)
        from stt import gpu_budget
        from stt.gpu import VramPeak
        from stt.separate import VocalSeparator

        def separate(device: str) -> tuple[int, np.ndarray]:
            separator = VocalSeparator(device=device)
            return separator.rate, separator.separate_long(_resample(original, sample_rate, separator.rate).T)

        started = time.monotonic()
        with VramPeak(interval_s=0.25) as peak:
            rate, stem = gpu_budget.run_with_cpu_fallback(separate, "Voice separation")
        gpu_budget.record_peak(peaks_file, "demucs", peak.peak_mb)
        voices = _resample(stem.T, rate, sample_rate)[: len(original)]
        log.info("Separated the original voices (%.1f min) in %.1f s", len(original) / sample_rate / 60,
                 time.monotonic() - started)
        if cache is not None and voices.shape == original.shape:
            _save_int16_stem(voices, cache)
            del voices, stem
            stored = load_stem(cache, original.shape)
            if stored is None:
                raise RuntimeError(f"Cached voices {cache} could not be read back")
            write_vocals_16k(cache.parent, stored, sample_rate, start_s=start_s, media_path=media_path,
                             media_stream=media_stream)
            return stored
        return voices


def encode_track(wav: Path, out: Path, bitrate: str = "192k") -> None:
    """A mixed WAV as an AAC track (``.m4a``): a tenth of the size, muxed into videos without re-encoding.
    The file appears only when complete (another engine's lane may be muxing the episode's video)."""
    partial = out.with_name(out.stem + ".partial" + out.suffix)
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav), "-c:a", "aac",
                    "-b:a", bitrate, str(partial)], check=True)
    partial.replace(out)


def mux_tracks(video: Path, tracks: list[tuple[Path, str]], out: Path, srt: Path | None, start: float = 0.0,
               duration: float | None = None, srt_title: str = "Русские (озвученный текст)",
               video_source: Path | None = None, original_audio_kbps: int | None = None,
               onscreen_ass: Path | None = None, fonts: list[Path] | None = None,
               onscreen_title: str = "Надписи на экране", source_lang: str | None = None) -> None:
    """Video copy with voice-over mixes as audio tracks (``(file, title)``, the first is the default),
    the original audio after them and optional Russian subtitles. The original is the video's first audio stream, or
    with ``source_lang`` the stream in that language (``stt.audio.select_audio_stream``; a film whose first track is
    a Russian dub keeps its English original); its metadata such as ``language`` is kept, while its ``title`` is set
    to "Original" (``stt.video_compress.keep_streams`` finds it by that) and its disposition is cleared to 0 (the
    first voice-over is the default). WAV tracks are encoded to AAC,
    others copied; a test piece (``start``) is cut and its video re-encoded. The file appears only
    when complete. ``video_source`` (a file with a smaller video, same timeline; not for a test piece) replaces the
    video stream, copied as it is; ``original_audio_kbps`` re-encodes the original audio to stereo AAC at that rate.
    ``onscreen_ass`` (translations of on-screen text) becomes a default+forced subtitle track and the SRT track stops
    being the default; ``fonts`` are attached so players without them still draw the Cyrillic text. The ASS times are
    on the output's timeline: for a test piece write it with ``write_ass(..., offset_s=start)`` (it is not shifted here)."""
    piece = ["-ss", f"{start:.3f}", "-t", f"{duration:.3f}"] if start and duration else []
    # A separate video file keeps its own start time: without -copyts ffmpeg moves each input to zero on its own
    keep_times = ["-copyts"] if video_source and not piece else []
    # AVI (The Amazing Race S1) stores no time stamps for its MP3 packets: matroska refuses them unless ffmpeg makes them
    stamps = ["-fflags", "+genpts"] if video.suffix.lower() == ".avi" else []
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *keep_times, *piece, *stamps, "-i", str(video)]
    for path, _ in tracks:
        cmd += ["-i", str(path)]
    if srt and not piece:  # subtitle times are on the episode timeline
        cmd += ["-i", str(srt)]
    else:
        srt = None
    next_input = len(tracks) + 1
    srt_input = next_input if srt else None
    next_input += 1 if srt else 0
    ass_input = None
    if onscreen_ass:
        cmd += ["-i", str(onscreen_ass)]
        ass_input, next_input = next_input, next_input + 1
    video_input = 0
    if video_source and not piece:
        video_input = next_input
        cmd += ["-i", str(video_source)]
    cmd += ["-map", f"{video_input}:v:0"]
    for n in range(len(tracks)):
        cmd += ["-map", f"{n + 1}:a:0"]
    original_stream = audio_stream_index(video, source_lang) if source_lang else 0
    cmd += ["-map", f"0:a:{original_stream}"]
    sub = 0  # index among the output's subtitle streams
    if srt_input:
        cmd += ["-map", f"{srt_input}:s:0", f"-c:s:{sub}", "srt", f"-metadata:s:s:{sub}", "language=rus",
                f"-metadata:s:s:{sub}", f"title={srt_title}"]
        if ass_input:
            cmd += [f"-disposition:s:{sub}", "0"]
        sub += 1
    if ass_input:
        cmd += ["-map", f"{ass_input}:s:0", f"-c:s:{sub}", "ass", f"-metadata:s:s:{sub}", "language=rus",
                f"-metadata:s:s:{sub}", f"title={onscreen_title}", f"-disposition:s:{sub}", "default+forced"]
    for n, font in enumerate(fonts or []):
        cmd += ["-attach", str(font), f"-metadata:s:t:{n}", "mimetype=application/x-truetype-font"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"] if piece else ["-c:v", "copy"]
    for n, (path, title) in enumerate(tracks):
        cmd += [f"-c:a:{n}", *(["aac", f"-b:a:{n}", "192k"] if path.suffix.lower() == ".wav" else ["copy"]),
                f"-metadata:s:a:{n}", "language=rus", f"-metadata:s:a:{n}", f"title={title}",
                f"-disposition:a:{n}", "default" if n == 0 else "0"]
    original = len(tracks)
    if original_audio_kbps and not piece:
        cmd += [f"-c:a:{original}", "aac", f"-b:a:{original}", f"{original_audio_kbps}k", f"-ac:a:{original}", "2"]
    else:
        cmd += [f"-c:a:{original}", "aac" if piece else "copy"]
    cmd += [f"-metadata:s:a:{original}", "title=Original",
            f"-disposition:a:{original}", "0"]
    partial = out.with_name(out.stem + ".partial" + out.suffix)
    subprocess.run([*cmd, str(partial)], check=True)
    partial.replace(out)


def streams(path: Path) -> list[tuple[str, str]]:
    """``(kind, title)`` of every stream of a media file (kind: video, audio, subtitle), as ffmpeg lists them."""
    info = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    found: list[tuple[str, str]] = []
    for line in info.splitlines():
        kind = re.match(r"\s*Stream #\d+:\d+(?:\[\w+\])?(?:\(\w+\))?: (Video|Audio|Subtitle)", line)
        if kind:
            found.append((kind.group(1).lower(), ""))
        title = re.match(r"\s*title\s*:\s*(.*)$", line)
        if title and found:
            found[-1] = (found[-1][0], title.group(1).strip())
    return found


def mux(video: Path, mixed_wav: Path, out: Path, srt: Path | None, start: float = 0.0,
        duration: float | None = None, onscreen_ass: Path | None = None, fonts: list[Path] | None = None,
        source_lang: str | None = None) -> None:
    """Video copy with the mix as the first audio track; a test piece (``start``) is cut and re-encoded."""
    mux_tracks(video, [(mixed_wav, "Russian voice-over")], out, srt, start, duration, onscreen_ass=onscreen_ass,
               fonts=fonts, source_lang=source_lang)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Mix a voice-over track over the ducked original audio")
    parser.add_argument("media", help="Original video/audio")
    parser.add_argument("voice", help="Voice-over WAV aligned to the media timeline (e.g. voiceover export/track.wav)")
    parser.add_argument("--out", required=True, help="Mixed WAV")
    parser.add_argument("--start", type=float, default=0.0, help="Media start of the voice track, seconds")
    parser.add_argument("--voice-from-zero", action="store_true",
                        help="The voice track is on the media timeline from 0 (a test piece of stt.run): "
                             "its first --start seconds are dropped")
    parser.add_argument("--full-duration", action="store_true",
                        help="Keep the original audio through the end, even after the last dubbed line")
    parser.add_argument("--duck-db", type=float, default=12.0, help="How much to lower the original under speech")
    parser.add_argument("--duck-voices-only", action="store_true",
                        help="Lower only the original voices (Hybrid Demucs), keep music and effects")
    parser.add_argument("--rest-duck-db", type=float, default=3.0,
                        help="With --duck-voices-only: how much music and effects go down under speech")
    parser.add_argument("--separation-cache", default=None, metavar="DIR",
                        help="With --duck-voices-only: keep the separated voices in this folder and reuse them "
                             "(other engines of the same episode, a rerun); --match-dynamics also reuses "
                             "an existing stem without starting separation")
    parser.add_argument("--vram-peaks", default=None, metavar="FILE",
                        help="With --duck-voices-only: JSON file that gets the peak video memory of the separation")
    parser.add_argument("--voice-gain-db", type=float, default=0.0, help="Raise (or lower) the voice-over, dB")
    parser.add_argument("--match-dynamics", action="store_true",
                        help="Gently match voice-over contrast to the vocal stem, or original audio")
    parser.add_argument("--dynamics-strength", type=float, default=0.6)
    parser.add_argument("--dynamics-min-gain-db", type=float, default=-4.0)
    parser.add_argument("--dynamics-max-gain-db", type=float, default=3.0)
    parser.add_argument("--dynamics-smooth-s", type=float, default=0.35)
    parser.add_argument("--loudness-lufs", type=float, default=None,
                        help="Bring the whole mix to this integrated loudness (default: leave the level as mixed)")
    parser.add_argument("--block-minutes", type=float, default=0.0,
                        help="Mix and write long tracks in blocks of this many minutes (e.g. 15 for a film) to keep "
                             "RAM flat; 0 (default): the whole track at once")
    parser.add_argument("--sample-rate", type=int, default=48000)
    parser.add_argument("--mp3", action="store_true", help="Also write an MP3 next to the WAV")
    parser.add_argument("--mux", default=None, help="Write a video copy with the mix as the first audio track")
    parser.add_argument("--srt", default=None, help="Russian subtitles to add when muxing")
    parser.add_argument("--onscreen-ass", default=None,
                        help="ASS with translated on-screen text (stt.onscreen_render.write_ass) to add when muxing; "
                             "for a test piece (--start) it must be written with offset_s=start")
    parser.add_argument("--source-lang", default=None,
                        help="Language of the original speech (show.source_lang, e.g. en): the audio stream in that "
                             "language is mixed and kept as the original (default: the first audio stream)")
    parser.add_argument("--extra", action="append", default=[], metavar="WAV[:GAIN_DB]",
                        help="Another layer on the voice timeline, added after ducking (e.g. stt.crowd)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)

    t0 = time.monotonic()
    voice, voice_sr = sf.read(args.voice, dtype="float32", always_2d=False)
    if voice.ndim == 2:
        voice = voice.mean(axis=1)
    if args.voice_from_zero and args.start:
        voice = voice[int(args.start * voice_sr):]
    voice = _resample(voice, voice_sr, args.sample_rate)
    duration = len(voice) / args.sample_rate
    media_stream = audio_stream_index(args.media, args.source_lang)
    original = load_audio(args.media, start=args.start, duration=None if args.full_duration else duration,
                          sample_rate=args.sample_rate, channels=2, stream=media_stream)
    layers: list[tuple[np.ndarray, float]] = []
    for spec in args.extra:
        path, _, gain = spec.partition(":")
        layer, layer_sr = sf.read(path, dtype="float32", always_2d=False)
        layers.append((_resample(layer.mean(axis=1) if layer.ndim == 2 else layer, layer_sr, args.sample_rate),
                       float(gain or 0.0)))
    t_load = time.monotonic()
    voices = None
    if args.duck_voices_only:
        cache = separation_path(Path(args.separation_cache), Path(args.media), args.start,
                                None if args.full_duration else duration, args.sample_rate, media_stream) \
            if args.separation_cache else None
        voices = separated_voices(original, args.sample_rate, cache,
                                  Path(args.vram_peaks) if args.vram_peaks else None,
                                  start_s=args.start, media_path=Path(args.media), media_stream=media_stream)
    dynamics_reference = None
    if args.match_dynamics and voices is None and args.separation_cache:
        cache = separation_path(Path(args.separation_cache), Path(args.media), args.start,
                                None if args.full_duration else duration, args.sample_rate, media_stream)
        if cache.exists():
            dynamics_reference = load_stem(cache, original.shape)
            if dynamics_reference is None:
                log.warning("Dynamics reference cache unreadable: %s; using original audio", cache)
    t_separated = time.monotonic()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    length = max([len(original), len(voice)] + [len(e) for e, _ in layers])
    if args.block_minutes > 0 and length > args.block_minutes * 60 * args.sample_rate:
        curve = None
        if args.match_dynamics:  # the curve of the whole voice: its medians are the track's, not a block's
            curve = voice_dynamics_curve(
                voice, dynamics_reference if dynamics_reference is not None else (
                    voices if voices is not None else original), args.sample_rate,
                strength=args.dynamics_strength, min_gain_db=args.dynamics_min_gain_db,
                max_gain_db=args.dynamics_max_gain_db, smooth_s=args.dynamics_smooth_s)
        del dynamics_reference
        original, spilled = _spill_to_disk(original, out_path.parent)  # the decoded original leaves RAM
        try:
            _, measured, gain_db = mix_chunked(
                original, voice, args.sample_rate, out_path, block_minutes=args.block_minutes,
                duck_db=args.duck_db, voice_gain_db=args.voice_gain_db, extra=layers, voices=voices,
                rest_duck_db=args.rest_duck_db, loudness_lufs=args.loudness_lufs, dynamics_curve=curve)
        finally:
            del original
            spilled.unlink(missing_ok=True)
        del voice, voices, layers
        t_mixed = t_finished = time.monotonic()  # mixing, loudness and limiter run together, block by block
        if args.mp3:
            with sf.SoundFile(str(out_path)) as src, \
                    sf.SoundFile(str(out_path.with_suffix(".mp3")), "w", samplerate=args.sample_rate,
                                 channels=src.channels, format="MP3") as dst:
                for part in src.blocks(blocksize=MIX_BLOCK, dtype="float32", always_2d=True):
                    dst.write(part)
        mixed_s = sf.info(str(out_path)).duration
    else:
        out = mix(original, voice, args.sample_rate, duck_db=args.duck_db, voice_gain_db=args.voice_gain_db,
                  extra=layers, voices=voices, rest_duck_db=args.rest_duck_db,
                  match_dynamics=args.match_dynamics, dynamics_strength=args.dynamics_strength,
                  dynamics_min_gain_db=args.dynamics_min_gain_db, dynamics_max_gain_db=args.dynamics_max_gain_db,
                  dynamics_smooth_s=args.dynamics_smooth_s, dynamics_reference=dynamics_reference)
        del original, voice, voices, layers, dynamics_reference  # free the episode-sized inputs
        t_mixed = time.monotonic()
        out, measured, gain_db = finish_mix(out, args.sample_rate, args.loudness_lufs, inplace=True)
        t_finished = time.monotonic()
        sf.write(str(out_path), out, args.sample_rate, subtype="PCM_16")
        if args.mp3:
            sf.write(str(out_path.with_suffix(".mp3")), out, args.sample_rate, format="MP3")
        mixed_s = len(out) / args.sample_rate
        del out
    if measured is not None:
        log.info("Loudness %.1f LUFS -> cumulative gain %+.1f dB toward %.1f LUFS (true-peak ceiling %.2f dBTP)",
                 measured, gain_db, args.loudness_lufs, 20 * np.log10(_MIX_CEILING))
    log.info("Mixed %.1f s -> %s", mixed_s, out_path)
    log.info("Mix timing: load %.0f s, separation %.0f s, mixing %.0f s, loudness+limiter %.0f s, wav write %.0f s",
             t_load - t0, t_separated - t_load, t_mixed - t_separated, t_finished - t_mixed,
             time.monotonic() - t_finished)
    if args.mux:
        fonts: list[Path] = []
        if args.onscreen_ass:
            from stt.onscreen_render import font_files

            fonts = list(font_files() or [])
        mux(Path(args.media), out_path, Path(args.mux), Path(args.srt) if args.srt else None,
            args.start, duration if args.start else None,
            onscreen_ass=Path(args.onscreen_ass) if args.onscreen_ass else None, fonts=fonts,
            source_lang=args.source_lang)
        log.info("Muxed -> %s", args.mux)


if __name__ == "__main__":
    main()
