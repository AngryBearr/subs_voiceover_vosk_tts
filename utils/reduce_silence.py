"""Reduce long silent pauses in WAV files.

Purpose:
    After TTS synthesis, pauses may be too long for comfortable listening.
    This utility shortens silent regions longer than a threshold.

Default behavior (per spec):
    - Reduce pauses longer than 0.5 seconds down to 0.2 seconds.

Splice (since 2026-11-29):
    The shortened pause is not a block of digital zeros any more. It keeps the natural decay of the
    speech at the start of the pause (``keep_head_sec``: the quiet final consonant of the word lives
    there) and a short natural lead-in before the speech resumes (``keep_tail_sec``), with a cosine
    fade (``fade_ms``) into and out of the zeros in between, so the level never steps into digital
    silence. A pause too short for that is one cosine crossfade from its start to its end; a pause
    shortened to nothing (``target_sec=0``) is a short crossfade of the speech edges that keeps the
    exact length. ``hard_zero=True`` restores the old splice.

Notes:
    - Works on WAV/any libsndfile-supported formats via `soundfile`.
    - Uses a simple peak-based silence detector on short frames.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import soundfile as sf

# The kept head / tail never take more than these shares of the shortened pause, so some silence stays
HEAD_MAX_SHARE = 0.55
TAIL_MAX_SHARE = 0.25


@dataclass
class ReduceSilenceStats:
    input_path: Path
    output_path: Path
    sr: int
    old_duration_sec: float
    new_duration_sec: float
    reduced_regions: int


def _dbfs_to_amp(dbfs: float) -> float:
    # Full scale assumed 1.0
    return float(10 ** (dbfs / 20.0))


def _fade_out(length: int) -> np.ndarray:
    """Half a Hann window from 1 towards 0 (both ends excluded), shape (length, 1)."""
    t = np.arange(1, length + 1, dtype=np.float64) / (length + 1)
    return (0.5 * (1.0 + np.cos(np.pi * t)))[:, None]


def _silent_frames(data: np.ndarray, frame: int, amp_thr: float) -> np.ndarray:
    """Per analysis frame: True when its peak over all channels is below ``amp_thr``."""
    n = data.shape[0]
    n_frames = int(np.ceil(n / frame))
    # Widen integer PCM before abs() so signed min (e.g. int16(-32768)) does not overflow negative.
    work = data.astype(np.float64, copy=False) if np.issubdtype(data.dtype, np.integer) else data
    peaks = np.abs(work).max(axis=1)
    padded = np.zeros(n_frames * frame, dtype=peaks.dtype)
    padded[:n] = peaks
    return padded.reshape(n_frames, frame).max(axis=1) < amp_thr


def _smooth_pause(data: np.ndarray, a: int, b: int, new_len: int, *, keep_head: int, keep_tail: int,
                  fade: int) -> np.ndarray:
    """The shortened pause ``data[a:b]`` -> ``new_len`` samples (float64) without a step into digital zeros."""
    n, channels = data.shape
    region = data[a:b].astype(np.float64)
    out = np.zeros((new_len, channels), dtype=np.float64)
    head = 0 if a == 0 else min(keep_head, int(HEAD_MAX_SHARE * new_len))
    tail = 0 if b == n else min(keep_tail, int(TAIL_MAX_SHARE * new_len))
    if a == 0 and b == n:
        return out  # the whole clip is silence: nothing to join
    fade_head, fade_tail = min(fade, head), min(fade, tail)
    if a > 0 and b < n and min(head, tail) < max(fade, 1):
        # no room for head + silence + tail: one cosine crossfade from the start of the pause to its end
        w = _fade_out(new_len)
        return region[:new_len] * w + region[-new_len:] * (1.0 - w)
    if head:
        out[:head] = region[:head]
        if fade_head:
            out[head - fade_head:head] *= _fade_out(fade_head)
    if tail:
        out[new_len - tail:] = region[-tail:]
        if fade_tail:
            out[new_len - tail:new_len - tail + fade_tail] *= _fade_out(fade_tail)[::-1]
    return out


def reduce_silence_audio(
    audio: np.ndarray,
    sr: int,
    *,
    silence_dbfs: float = -35.0,
    threshold_sec: float = 0.5,
    target_sec: float = 0.2,
    frame_ms: int = 10,
    keep_head_sec: float = 0.11,
    keep_tail_sec: float = 0.045,
    fade_ms: float = 15.0,
    hard_zero: bool = False,
) -> tuple[np.ndarray, int]:
    """Return audio with long silent regions shortened.

    Args:
        audio: float array, shape (samples, channels) or (samples,); never modified
        sr: sample rate
        silence_dbfs: threshold in dBFS below which a frame is considered silent
        threshold_sec: only silence longer than this is reduced
        target_sec: silence segments above threshold are replaced by this length (rounded to ``frame_ms`` frames)
        frame_ms: analysis frame size
        keep_head_sec: natural decay kept at the start of a shortened pause (at most 55% of it)
        keep_tail_sec: natural lead-in kept at the end of a shortened pause (at most 25% of it)
        fade_ms: cosine fade into / out of the silence in the middle (and the crossfade for ``target_sec=0``)
        hard_zero: the old splice, the whole shortened pause is digital zeros

    Returns:
        (new_audio, reduced_regions_count); new_audio is always (samples, channels)
    """

    if sr <= 0:
        raise ValueError("sr must be > 0")
    if threshold_sec < 0:
        raise ValueError("threshold_sec must be >= 0")
    if target_sec < 0:
        raise ValueError("target_sec must be >= 0")
    if keep_head_sec < 0 or keep_tail_sec < 0 or fade_ms < 0:
        raise ValueError("keep_head_sec, keep_tail_sec and fade_ms must be >= 0")

    data = np.asarray(audio)
    if data.ndim == 1:
        data = data[:, None]

    if data.size == 0:
        return data, 0

    frame = max(1, int(round(sr * (frame_ms / 1000.0))))
    amp_thr = _dbfs_to_amp(silence_dbfs)

    n = data.shape[0]
    silent_frames = _silent_frames(data, frame, amp_thr)
    n_frames = len(silent_frames)

    threshold_frames = int(np.ceil(threshold_sec / (frame_ms / 1000.0))) if threshold_sec > 0 else 0
    target_frames = int(np.round(target_sec / (frame_ms / 1000.0))) if target_sec > 0 else 0
    keep_head = int(round(keep_head_sec * sr))
    keep_tail = int(round(keep_tail_sec * sr))
    fade = int(round(fade_ms / 1000.0 * sr))

    reduced = 0
    out_parts: list[np.ndarray] = []
    out_len = 0
    # zero-length pauses: (position in the output, source end b, crossfade length), blended after concatenation
    joins: list[tuple[int, int, int]] = []

    cur = 0
    while cur < n_frames:
        run_start = cur
        silent = bool(silent_frames[cur])
        while cur < n_frames and bool(silent_frames[cur]) == silent:
            cur += 1
        a = run_start * frame
        b = min(n, cur * frame)
        run_len = cur - run_start

        if silent and threshold_frames and run_len > threshold_frames and target_frames < run_len:
            new_len = min(b - a, target_frames * frame)
            reduced += 1
            if hard_zero:
                part = np.zeros((new_len, data.shape[1]), dtype=data.dtype)
            elif new_len == 0:
                k = min(fade, b - a, out_len)
                if k > 0:
                    joins.append((out_len, b, k))
                part = data[:0]
            else:
                smooth = _smooth_pause(data, a, b, new_len, keep_head=keep_head, keep_tail=keep_tail, fade=fade)
                part = _cast(smooth, data.dtype)
        else:
            part = data[a:b]
        out_parts.append(part)
        out_len += part.shape[0]

    out = np.concatenate(out_parts, axis=0) if out_parts else data[:0, :]
    if out is data or np.shares_memory(out, data):
        out = out.copy()
    for pos, b, k in joins:
        # the end of the speech before the pause fades into the end of the pause, which leads into the next speech
        w = _fade_out(k)
        blended = out[pos - k:pos].astype(np.float64) * w + data[b - k:b].astype(np.float64) * (1.0 - w)
        out[pos - k:pos] = _cast(blended, data.dtype)
    return out, reduced


def _cast(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """float64 work buffer -> the input dtype (rounded and clipped for integer PCM)."""
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(values), info.min, info.max).astype(dtype)
    return values.astype(dtype)


def reduce_silence_file(
    input_path: Path,
    output_path: Path,
    *,
    silence_dbfs: float = -35.0,
    threshold_sec: float = 0.5,
    target_sec: float = 0.2,
    frame_ms: int = 10,
    keep_head_sec: float = 0.11,
    keep_tail_sec: float = 0.045,
    fade_ms: float = 15.0,
    hard_zero: bool = False,
) -> ReduceSilenceStats:
    """Reduce silence in one file."""

    data, sr = sf.read(str(input_path), always_2d=True, dtype="float32")
    old_dur = float(data.shape[0] / sr) if sr else 0.0

    new_data, reduced = reduce_silence_audio(
        data,
        sr,
        silence_dbfs=float(silence_dbfs),
        threshold_sec=float(threshold_sec),
        target_sec=float(target_sec),
        frame_ms=int(frame_ms),
        keep_head_sec=float(keep_head_sec),
        keep_tail_sec=float(keep_tail_sec),
        fade_ms=float(fade_ms),
        hard_zero=bool(hard_zero),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), new_data, sr)

    new_dur = float(new_data.shape[0] / sr) if sr else 0.0
    return ReduceSilenceStats(
        input_path=input_path,
        output_path=output_path,
        sr=int(sr),
        old_duration_sec=old_dur,
        new_duration_sec=new_dur,
        reduced_regions=int(reduced),
    )


def reduce_silence_in_dir(
    input_dir: Path,
    *,
    output_dir: Optional[Path] = None,
    pattern: str = "*.wav",
    in_place: bool = False,
    silence_dbfs: float = -35.0,
    threshold_sec: float = 0.5,
    target_sec: float = 0.2,
    frame_ms: int = 10,
    keep_head_sec: float = 0.11,
    keep_tail_sec: float = 0.045,
    fade_ms: float = 15.0,
    hard_zero: bool = False,
) -> list[ReduceSilenceStats]:
    """Reduce silence for all matching files in a directory."""

    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input dir not found: {input_dir}")

    if in_place:
        out_dir = input_dir
    else:
        out_dir = output_dir or (input_dir / "reduced_silence")

    stats: list[ReduceSilenceStats] = []
    for p in sorted(input_dir.glob(pattern)):
        if not p.is_file():
            continue
        out_path = p if in_place else (out_dir / p.name)
        st = reduce_silence_file(
            p,
            out_path,
            silence_dbfs=silence_dbfs,
            threshold_sec=threshold_sec,
            target_sec=target_sec,
            frame_ms=frame_ms,
            keep_head_sec=keep_head_sec,
            keep_tail_sec=keep_tail_sec,
            fade_ms=fade_ms,
            hard_zero=hard_zero,
        )
        stats.append(st)

    return stats


def _parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reduce long silent pauses in WAV files")
    parser.add_argument("path", help="Input file or folder")
    parser.add_argument("--pattern", default="*.wav", help="Glob pattern for directory mode")
    parser.add_argument("--output", default=None, help="Output file (file mode) or folder (dir mode)")
    parser.add_argument("--in-place", action="store_true", help="Overwrite files in-place (dir mode)")

    parser.add_argument("--threshold-sec", type=float, default=0.5, help="Reduce pauses longer than this")
    parser.add_argument("--target-sec", type=float, default=0.2, help="Replace long pauses with this length")
    parser.add_argument("--silence-dbfs", type=float, default=-35.0, help="Silence threshold (dBFS)")
    parser.add_argument("--frame-ms", type=int, default=10, help="Analysis frame size in ms")
    parser.add_argument("--keep-head-sec", type=float, default=0.11,
                        help="Natural speech decay kept at the start of a shortened pause")
    parser.add_argument("--keep-tail-sec", type=float, default=0.045,
                        help="Natural lead-in kept at the end of a shortened pause")
    parser.add_argument("--fade-ms", type=float, default=15.0, help="Cosine fade into / out of the silence")
    parser.add_argument("--hard-zero", action="store_true",
                        help="Old splice: replace the shortened pause with digital zeros")

    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="[%(levelname)s] %(message)s")

    src = Path(args.path)
    if not src.exists():
        raise FileNotFoundError(f"Path not found: {src}")

    if src.is_file():
        out = Path(args.output) if args.output else (src.parent / f"{src.stem}.reduced{src.suffix}")
        st = reduce_silence_file(
            src,
            out,
            silence_dbfs=args.silence_dbfs,
            threshold_sec=args.threshold_sec,
            target_sec=args.target_sec,
            frame_ms=args.frame_ms,
            keep_head_sec=args.keep_head_sec,
            keep_tail_sec=args.keep_tail_sec,
            fade_ms=args.fade_ms,
            hard_zero=bool(args.hard_zero),
        )
        logging.info(
            "Reduced %s -> %s (%.3fs -> %.3fs, regions=%d)",
            st.input_path.name,
            st.output_path.name,
            st.old_duration_sec,
            st.new_duration_sec,
            st.reduced_regions,
        )
        return 0

    # Directory mode
    out_dir = Path(args.output) if (args.output and not args.in_place) else None
    stats = reduce_silence_in_dir(
        src,
        output_dir=out_dir,
        pattern=args.pattern,
        in_place=bool(args.in_place),
        silence_dbfs=args.silence_dbfs,
        threshold_sec=args.threshold_sec,
        target_sec=args.target_sec,
        frame_ms=args.frame_ms,
        keep_head_sec=args.keep_head_sec,
        keep_tail_sec=args.keep_tail_sec,
        fade_ms=args.fade_ms,
        hard_zero=bool(args.hard_zero),
    )

    total = len(stats)
    reduced = sum(1 for s in stats if s.reduced_regions > 0)
    logging.info("Processed %d files; reduced silence in %d files", total, reduced)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
