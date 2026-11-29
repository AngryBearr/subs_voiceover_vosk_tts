"""Acoustic defect check of one synthesized clip (pure NumPy, CPU, a few ms per clip).

The speech check (``voiceover.speech_check``) hears the words; this one looks at the sound itself:

- ``silent_or_corrupt``: empty audio, NaN/inf samples, or a clip whose loud frames (90th percentile of the 20 ms
  frame RMS) stay under -45 dBFS — nothing usable was synthesized;
- ``tail_noise``: after the last strong frame of speech the clip goes on with a noise-like, unvoiced tail
  (>= 0.10 s, louder than -55 dBFS, 12-35 dB under the speech, spectral flatness > 0.15). Calibrated on the blind
  listening of 25.11 (``04_detected_artifacts``): 5 of the 8 clips it marked had an audible defect (a cut word, a
  click, an echo), the other 3 were clean; it marks ~2-4% of a normal episode's clips;
- ``clipping``: samples at the ceiling (|x| >= 0.995), at least 3 of them;
- ``clicks_pops``: isolated sample-to-sample jumps far above the local derivative background (plosives and
  fricatives are excluded by that background), and smaller such jumps in the quiet part after the speech.

Information only (never a reason to synthesize again: on the same listening they were clean or not fixable by
another take): ``abrupt_end`` (the file stops at full level), ``sub_rumble`` (energy under 60 Hz),
``long_edge_silence`` (> 1.2 s of silence at an edge), ``dc_offset`` and ``pause_splices`` — digital-zero gaps that
``utils.reduce_silence`` puts in place of a long pause, reported with the jump at their edges.

    result = check_audio_quality(audio, sample_rate)
    result.retry_flags  # ["tail_noise"] -> another take is worth a try
    result.to_dict()    # JSON-ready
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

AUDIO_QUALITY_VERSION = 1
FRAME_S = 0.02
ACTIVE_DB = -18.0  # a frame is active within this of the 90th percentile frame level
SILENT_DBFS = -45.0  # p90 frame level under this: nothing was synthesized
STRONG_RATIO = 0.35  # the speech ends at the last frame above this share of the median active level
TAIL_MIN_S = 0.10
TAIL_MIN_DBFS = -55.0
TAIL_REL_DB = (-35.0, -12.0)
TAIL_FLATNESS = 0.15
CLIP_LEVEL = 0.995
CLIP_MIN_SAMPLES = 3
CLICK_DELTA = 0.12  # absolute jump of one sample for a click during speech
QUIET_CLICK_DELTA = 0.02  # ... and in the quiet part after the speech
EDGE_SILENCE_S = 1.2
RUMBLE_FRACTION = 0.08
SPLICE_MIN_S = 0.005
RETRY_FLAGS = ("silent_or_corrupt", "tail_noise", "clipping", "clicks_pops")
INFO_FLAGS = ("abrupt_end", "sub_rumble", "long_edge_silence", "dc_offset")


@dataclass
class AudioQualityResult:
    """Measurements and flags of one clip; ``retry_flags`` are the flags worth another take."""

    duration_s: float
    sample_rate: int
    flags: list[str] = field(default_factory=list)
    retry_flags: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    version: int = AUDIO_QUALITY_VERSION

    @property
    def ok(self) -> bool:
        """No flag worth another take."""
        return not self.retry_flags

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _db(value: float) -> float:
    return float(20.0 * np.log10(max(float(value), 1e-10)))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def _moving_mean(x: np.ndarray, size: int) -> np.ndarray:
    """Centered moving average of ``size`` samples, edges reflected (as ``scipy.ndimage.uniform_filter1d``)."""
    size = max(1, min(size, len(x)))
    left = size // 2
    padded = np.pad(x, (left, size - 1 - left), mode="symmetric")
    cumulative = np.concatenate([[0.0], np.cumsum(padded)])
    return (cumulative[size:] - cumulative[:-size]) / size


def _welch(x: np.ndarray, sample_rate: int, nperseg: int) -> tuple[np.ndarray, np.ndarray]:
    """One-sided Welch power spectrum (Hann window, half overlap, mean removed per segment)."""
    nperseg = max(1, min(nperseg, len(x)))
    hop = max(1, nperseg - nperseg // 2)
    window = np.hanning(nperseg + 2)[1:-1] if nperseg > 2 else np.ones(nperseg)
    starts = range(0, len(x) - nperseg + 1, hop)
    segments = np.stack([x[s:s + nperseg] for s in starts])
    segments = (segments - segments.mean(axis=1, keepdims=True)) * window
    power = np.mean(np.abs(np.fft.rfft(segments, axis=1)) ** 2, axis=0) / (sample_rate * np.sum(window ** 2))
    end = len(power) - 1 if nperseg % 2 == 0 else len(power)
    power[1:end] *= 2.0
    return np.fft.rfftfreq(nperseg, 1.0 / sample_rate), power


def _flatness(power: np.ndarray) -> float:
    p = power[1:]
    if not len(p):
        return 0.0
    return float(np.exp(np.mean(np.log(p + 1e-20))) / max(float(np.mean(p)), 1e-20))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """``(start, end)`` of the True runs of a boolean array."""
    changes = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(changes == 1).tolist(), np.flatnonzero(changes == -1).tolist()))


def _clicks(x: np.ndarray, sample_rate: int, threshold: float, start: int = 0) -> list[int]:
    """Isolated jumps of one sample: far above the local derivative RMS, its median and with a sharp curvature."""
    d = np.diff(x)
    if len(d) < 3:
        return []
    d2 = np.abs(np.diff(x, n=2))
    window = max(3, int(0.01 * sample_rate))
    local = np.sqrt(np.maximum(_moving_mean(d * d, window), 0.0))
    local2 = np.sqrt(np.maximum(_moving_mean(d2 * d2, window), 0.0))
    candidates = np.flatnonzero((np.abs(d) > threshold) & (np.abs(d) > 8 * local))
    candidates = candidates[candidates >= start]
    half = max(1, sample_rate // 200)
    found: list[int] = []
    for i in candidates.tolist():
        background = float(np.median(np.abs(d[max(0, i - half):min(len(d), i + half)])))
        segment = slice(max(0, i - 1), min(len(d2), i + 1))
        curvature = d2[segment]
        isolated = bool(np.any((curvature > threshold * 5 / 3) & (curvature > 8 * local2[segment])))
        if abs(d[i]) > 20 * max(background, 1e-6) and isolated and (not found or i - found[-1] > 0.003 * sample_rate):
            found.append(int(i))
    return found


def _mono(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(mono, channels)`` normalized to float64 in [-1, 1] for integer PCM, or as-is for floating point.

    Accepts 1-D mono or 2-D ``(samples, channels)`` / ``(channels, samples)`` arrays."""
    data = np.asarray(audio)
    if data.ndim == 1:
        channels = data[:, None]
    elif data.ndim == 2:
        channels = data.T if data.shape[0] <= 8 < data.shape[1] else data
    else:
        raise ValueError(f"audio must be 1-D or 2-D, got shape {data.shape}")
    if np.issubdtype(channels.dtype, np.signedinteger):
        scale = float(-np.iinfo(channels.dtype).min)
        channels = channels.astype(np.float64) / scale
    elif np.issubdtype(channels.dtype, np.unsignedinteger):
        mid = (float(np.iinfo(channels.dtype).max) + 1.0) / 2.0
        channels = (channels.astype(np.float64) - mid) / mid
    else:
        channels = channels.astype(np.float64, copy=False)
    return channels.mean(axis=1), channels


def check_audio_quality(audio: np.ndarray, sample_rate: int) -> AudioQualityResult:
    """Acoustic defects of one clip; see the module docstring for the flags and their thresholds."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be > 0")
    x, channels = _mono(audio)
    result = AudioQualityResult(duration_s=round(len(x) / sample_rate, 4), sample_rate=int(sample_rate))
    m = result.metrics
    n = max(1, int(FRAME_S * sample_rate))
    if not len(x) or not np.isfinite(channels).all():
        m["silent_or_corrupt"] = {"reason": "empty" if not len(x) else "nonfinite",
                                  "nonfinite": int((~np.isfinite(channels)).sum()) if len(x) else 0}
        result.flags = result.retry_flags = ["silent_or_corrupt"]
        return result
    padded = np.pad(x, (0, max(0, n - len(x))))
    levels = np.sqrt(np.mean(padded[:len(padded) // n * n].reshape(-1, n) ** 2, axis=1))
    p90 = float(np.percentile(levels, 90))
    active = levels > max(1e-4, p90 * 10 ** (ACTIVE_DB / 20))
    med = float(np.median(levels[active])) if active.any() else 0.0
    m["level"] = {"p90_frame_rms_dbfs": round(_db(p90), 2), "median_active_rms_dbfs": round(_db(med), 2),
                  "peak": round(float(np.max(np.abs(channels))), 5), "active_s": round(float(active.sum()) * FRAME_S, 3)}
    flags: list[str] = []
    if _db(p90) < SILENT_DBFS:
        m["silent_or_corrupt"] = {"reason": "silent", "p90_frame_rms_dbfs": round(_db(p90), 2)}
        flags.append("silent_or_corrupt")

    # tail_noise: what follows the last strong frame of speech
    strong = np.flatnonzero(levels > max(STRONG_RATIO * med, 1e-4))
    speech_end = min(len(x), (int(strong[-1]) + 1) * n) if len(strong) else 0
    tail = x[speech_end:]
    tail_rms = _rms(tail)
    tail_rel = _db(tail_rms / max(med, 1e-10))
    flatness = _flatness(_welch(tail, sample_rate, 1024)[1]) if len(tail) >= 256 and tail_rms > 0 else 0.0
    tail_s = len(tail) / sample_rate
    m["tail_noise"] = {"after_speech_s": round(tail_s, 3), "rms_dbfs": round(_db(tail_rms), 2),
                       "relative_db": round(tail_rel, 2), "flatness": round(flatness, 4)}
    if (tail_s >= TAIL_MIN_S and _db(tail_rms) > TAIL_MIN_DBFS and TAIL_REL_DB[0] < tail_rel < TAIL_REL_DB[1]
            and flatness > TAIL_FLATNESS):
        flags.append("tail_noise")

    # clipping
    clipped = np.abs(channels) >= CLIP_LEVEL
    max_run = max((b - a for ch in clipped.T for a, b in _runs(ch)), default=0)
    m["clipping"] = {"count": int(clipped.sum()), "max_run": int(max_run)}
    if int(clipped.sum()) >= CLIP_MIN_SAMPLES:
        flags.append("clipping")

    # clicks: loud ones anywhere, softer ones in the quiet part after the speech (zero gaps' edges excluded)
    loud = _clicks(x, sample_rate, CLICK_DELTA)
    zero_runs = [(a, b) for a, b in _runs(x == 0.0) if b - a >= int(SPLICE_MIN_S * sample_rate)]
    # a step into / out of a zero gap from a sound that goes on is a pause splice (reported below), an impulse of a
    # few samples alone in the zeros is a click
    sound = _runs(x != 0.0)
    long_sound = [(a, b) for a, b in sound if b - a >= int(0.002 * sample_rate)]
    edges = {e for a, b in long_sound for e in (a - 1, a, b - 1, b)}
    quiet = [i for i in _clicks(x, sample_rate, QUIET_CLICK_DELTA, start=speech_end + n)
             if not any(abs(i - e) <= 2 for e in edges)]
    clicks = sorted(set(loud) | set(quiet))
    m["clicks_pops"] = {"count": len(clicks), "times_s": [round(i / sample_rate, 3) for i in clicks[:20]],
                        "in_tail": len(quiet)}
    if clicks:
        flags.append("clicks_pops")

    # information only
    end_ratio = _rms(x[-n:]) / max(med, 1e-9)
    fade_ratio = _rms(x[-max(1, sample_rate // 1000):]) / max(_rms(x[-2 * n:-n]), 1e-9)
    edge = np.flatnonzero(np.max(np.abs(channels), axis=1) >= max(1e-4, 0.02 * med))
    lead_s = float(edge[0] / sample_rate) if len(edge) else len(x) / sample_rate
    trail_s = float((len(x) - 1 - edge[-1]) / sample_rate) if len(edge) else len(x) / sample_rate
    m["abrupt_end"] = {"last20ms_to_speech_rms": round(end_ratio, 4), "last_sample_abs": round(float(abs(x[-1])), 5)}
    if end_ratio > 0.25 and fade_ratio > 0.5 and abs(x[-1]) > max(0.005, 0.1 * med) and trail_s < 0.005:
        flags.append("abrupt_end")
    if len(x) >= 256:
        freq, power = _welch(x, sample_rate, max(256, sample_rate))
        rumble = float(power[(freq >= 1) & (freq < 60)].sum() / max(float(power[freq >= 1].sum()), 1e-20))
    else:
        rumble = 0.0
    m["sub_rumble"] = {"fraction": round(rumble, 4)}
    if rumble > RUMBLE_FRACTION:
        flags.append("sub_rumble")
    m["edge_silence"] = {"leading_s": round(lead_s, 3), "trailing_s": round(trail_s, 3)}
    if max(lead_s, trail_s) > EDGE_SILENCE_S:
        flags.append("long_edge_silence")
    dc = float(np.max(np.abs(channels.mean(axis=0))))
    m["dc_offset"] = {"max_channel_mean": round(dc, 5)}
    if dc > 0.01:
        flags.append("dc_offset")
    inner = [(a, b) for a, b in zero_runs if 0 < a and b < len(x)]
    jumps = [max(abs(float(x[a - 1])), abs(float(x[b]))) for a, b in inner]
    m["pause_splices"] = {"count": len(inner), "max_edge_dbfs": round(_db(max(jumps)), 1) if jumps else None,
                          "times_s": [round(a / sample_rate, 3) for a, _ in inner[:10]]}

    result.flags = flags
    result.retry_flags = [f for f in flags if f in RETRY_FLAGS]
    return result


def check_audio_quality_file(path: str | Path) -> AudioQualityResult:
    """``check_audio_quality`` of a sound file."""
    import soundfile as sf

    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    return check_audio_quality(audio, int(sample_rate))
