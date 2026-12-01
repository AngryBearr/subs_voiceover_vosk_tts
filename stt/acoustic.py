"""Acoustic hygiene of English speech clips and independent audio tags (M6A).

Every cue gets an ``AcousticProfile`` with five independent multi-label tags:

- ``band_limited_radio``: the voice comes through a TV, radio, telephone or intercom (high and low
  frequencies cut). Judged against the track's own spectrum (``TrackBaseline``) when one is given, so a
  vintage narrowband recording or a dark voice is not mistaken for a radio.
- ``reverb_proxy``: a blind, honest proxy of room reverberation (how slowly speech decays into pauses and
  how full the pauses are). It is NOT a measured C50, DRR or RT60; on a raw mix it is only trusted when
  the pauses actually get quiet, otherwise its status is ``"unknown"``.
- ``scream_cry``: shouting, screaming or crying (rough manner, clipping, high vocal effort, extreme pitch,
  optionally an audio tagger's "scream" probability).
- ``speech_over_music`` and ``singing_only``: from an audio tagger (AudioSet AST) when its scores are
  given; without them DSP never claims ``singing_only`` and only gives a conservative estimate of
  ``speech_over_music``.

``distorted`` is True when ``band_limited_radio``, ``reverb_proxy`` or ``scream_cry`` is active.
Resampling and the speech manner (pitch, calmness) come from ``stt.ref_quality``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from stt.ref_quality import RATE, _to_rate, measure_speech_manner
from utils.atomic_io import write_text_atomic

log = logging.getLogger(__name__)

DEFAULT_TAGGER_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
ACOUSTIC_VERSION = 1

TAG_NAMES = ("band_limited_radio", "reverb_proxy", "scream_cry", "speech_over_music", "singing_only")
DISTORTION_TAGS = ("band_limited_radio", "reverb_proxy", "scream_cry")
ACTIVE_SCORE = 0.55

# active speech frames
FRAME = 320  # 20 ms at 16 kHz
ACTIVE_BELOW_P95_DB = 24.0
ACTIVE_FLOOR_DB = -55.0
MIN_SPEECH_S = 0.3  # less active speech than this -> "insufficient_audio"

# Welch-style PSD
NFFT = 512
HOP = 256

# reverb proxy
ENV_FRAME = 160  # 10 ms
ENV_FPS = RATE / ENV_FRAME
REVERB_BAND = (500.0, 3500.0)
DECAY_MIN_DROP_DB = 18.0
DECAY_MIN_S = 0.05
DECAY_MAX_S = 0.55
DECAY_MIN_SLOPE = -20.0  # dB/s: flatter than this is not a decay
RT60_CLIP = (0.05, 2.5)

# baseline
BASELINE_WINDOW_S = 4.0
NARROWBAND_HIGH_DB = -21.0
NARROWBAND_ROLLOFF_HZ = 2000.0
MIN_BASELINE_SAMPLES = 5

TAGGER_GROUPS: dict[str, tuple[str, ...]] = {
    "speech": ("speech", "narration, monologue", "conversation", "male speech, man speaking",
               "female speech, woman speaking", "child speech, kid speaking"),
    "singing": ("singing", "choir", "rapping", "humming", "chant", "vocal music", "female singing",
                "male singing", "child singing", "synthetic singing"),
    "music": ("music", "musical instrument", "pop music", "rock music", "background music",
              "soundtrack music", "theme music"),
    "radio_tv": ("telephone", "radio", "television"),
    "scream": ("screaming", "shout", "children shouting", "yell", "crying, sobbing", "wail, moan", "groan", "gasp"),
    "crowd": ("applause", "cheering", "crowd", "laughter", "giggle", "chuckle, chortle"),
}
TAGGER_MAX_S = 10.0
TAGGER_MIN_S = 0.2


# ---------------------------------------------------------------------------------------------------------------
# small helpers


def _ramp(value: float | None, zero: float, one: float) -> float:
    """0 at ``zero``, 1 at ``one``, linear between (either direction); 0 for a missing value."""
    if value is None or not math.isfinite(value):
        return 0.0
    return float(np.clip((value - zero) / (one - zero), 0.0, 1.0))


def _finite(value: Any) -> float | None:
    """A finite float or None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _json_safe(value: Any) -> Any:
    """Recursively replace NaN/inf with None and NumPy scalars with Python ones."""
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        out = float(value)
        return round(out, 6) if math.isfinite(out) else None
    return value


def _prepare(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Mono float64 at 16 kHz; non-finite samples become 0."""
    raw = np.asarray(audio)
    if raw.size == 0 or sample_rate <= 0:
        return np.zeros(0)
    if raw.dtype.kind == "f" and not np.isfinite(raw).all():
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    mono = _to_rate(raw, int(sample_rate))
    return np.nan_to_num(np.asarray(mono, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def _frame_db(mono: np.ndarray, size: int) -> np.ndarray:
    n = len(mono) // size
    if n == 0:
        return np.zeros(0)
    frames = mono[:n * size].reshape(n, size)
    return 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)


def _active_frames(db: np.ndarray) -> np.ndarray:
    """Speech frames: within 24 dB of the clip's loud frames (p95) and above -55 dBFS."""
    if db.size == 0:
        return np.zeros(0, dtype=bool)
    p95 = float(np.percentile(db, 95))
    return (db > p95 - ACTIVE_BELOW_P95_DB) & (db > ACTIVE_FLOOR_DB)


def _band_energy(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
    mask = (freqs >= lo) & (freqs < hi)
    return float(psd[mask].sum())


def _ratio_db(num: float, den: float) -> float:
    return 10.0 * math.log10((num + 1e-20) / (den + 1e-20))


def _spectral_features(mono: np.ndarray) -> dict[str, float] | None:
    """Spectral shape of the active speech of a 16 kHz clip; None when there is too little speech.

    STFT windows are taken on the original continuous timeline (never across concatenated pauses) and
    filtered by per-frame energy, with per-window DC removal and linearly interpolated 95% rolloff."""
    db = _frame_db(mono, FRAME)
    active = _active_frames(db)
    speech_s = float(active.sum() * FRAME / RATE)
    if speech_s < MIN_SPEECH_S or mono.size < NFFT:
        return None
    n = 1 + (mono.size - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    chunks = mono[idx]
    chunks = chunks - chunks.mean(axis=1, keepdims=True)  # remove DC offset per window
    win_db = 10.0 * np.log10(np.mean(chunks ** 2, axis=1) + 1e-12)
    win_active = _active_frames(win_db)
    if int(win_active.sum()) >= 3:
        chunks = chunks[win_active]
    window = np.hanning(NFFT)
    spec = np.abs(np.fft.rfft(chunks * window, axis=1)) ** 2
    psd = spec.mean(axis=0)
    freqs = np.fft.rfftfreq(NFFT, 1.0 / RATE)
    mid = _band_energy(freqs, psd, 300.0, 3400.0)
    if mid <= 1e-18:
        return None
    full_mask = (freqs >= 80.0) & (freqs < 7800.0)
    full_psd = psd[full_mask]
    full_freqs = freqs[full_mask]
    full = float(full_psd.sum())
    cumulative = np.cumsum(full_psd)
    target = 0.95 * cumulative[-1]
    roll_idx = min(int(np.searchsorted(cumulative, target)), len(full_freqs) - 1)
    if roll_idx > 0 and full_psd[roll_idx] > 0.0:
        prev = float(cumulative[roll_idx - 1])
        frac = float(np.clip((target - prev) / float(full_psd[roll_idx]), 0.0, 1.0))
        rolloff = float(full_freqs[roll_idx - 1] + frac * (full_freqs[roll_idx] - full_freqs[roll_idx - 1]))
    else:
        rolloff = float(full_freqs[roll_idx])
    return {
        "high_ratio_db": _ratio_db(_band_energy(freqs, psd, 4000.0, 7800.0), mid),
        "high35_ratio_db": _ratio_db(_band_energy(freqs, psd, 3500.0, 7800.0), mid),
        "low_ratio_db": _ratio_db(_band_energy(freqs, psd, 80.0, 250.0), mid),
        "mid_share": mid / max(full, 1e-20),
        "rolloff95_hz": rolloff,
        "effort_ratio_db": _ratio_db(_band_energy(freqs, psd, 2500.0, 6000.0),
                                     _band_energy(freqs, psd, 300.0, 1500.0)),
        "speech_s": speech_s,
    }


# ---------------------------------------------------------------------------------------------------------------
# data classes


@dataclass
class TrackBaseline:
    """Typical speech spectrum of one audio track (medians over speech windows)."""

    median_high_ratio_db: float
    mad_high_ratio_db: float
    median_low_ratio_db: float
    median_rolloff95_hz: float
    median_mid_share: float
    sample_count: int
    narrowband_track: bool

    def to_dict(self) -> dict[str, Any]:
        return _json_safe({
            "median_high_ratio_db": self.median_high_ratio_db,
            "mad_high_ratio_db": self.mad_high_ratio_db,
            "median_low_ratio_db": self.median_low_ratio_db,
            "median_rolloff95_hz": self.median_rolloff95_hz,
            "median_mid_share": self.median_mid_share,
            "sample_count": self.sample_count,
            "narrowband_track": self.narrowband_track,
        })

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrackBaseline":
        default = _default_baseline()

        def num(key: str, fallback: float) -> float:
            value = _finite(data.get(key))
            return fallback if value is None else value

        return cls(
            median_high_ratio_db=num("median_high_ratio_db", default.median_high_ratio_db),
            mad_high_ratio_db=num("mad_high_ratio_db", default.mad_high_ratio_db),
            median_low_ratio_db=num("median_low_ratio_db", default.median_low_ratio_db),
            median_rolloff95_hz=num("median_rolloff95_hz", default.median_rolloff95_hz),
            median_mid_share=num("median_mid_share", default.median_mid_share),
            sample_count=int(num("sample_count", 0)),
            narrowband_track=bool(data.get("narrowband_track", False)),
        )

    @property
    def usable(self) -> bool:
        """Enough speech windows to judge clips against the track."""
        return self.sample_count >= MIN_BASELINE_SAMPLES


def _default_baseline() -> TrackBaseline:
    """A neutral baseline (typical modern TV speech) with no samples: treated as no baseline."""
    return TrackBaseline(median_high_ratio_db=-17.0, mad_high_ratio_db=3.0, median_low_ratio_db=-5.0,
                         median_rolloff95_hz=2300.0, median_mid_share=0.7, sample_count=0,
                         narrowband_track=False)


@dataclass
class TagScore:
    """One independent tag: ``score`` 0..1, ``active`` decision, ``status`` of the measurement."""

    active: bool
    score: float
    status: str = "ok"  # "ok" | "unknown" | "dsp_estimate" | "insufficient_audio"
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        score = _finite(self.score)
        return {"active": bool(self.active), "score": round(score, 4) if score is not None else 0.0,
                "status": self.status, "details": _json_safe(self.details)}


@dataclass
class AcousticProfile:
    """Acoustic tags and raw metrics of one clip."""

    duration_s: float
    speech_s: float
    tags: dict[str, TagScore]
    metrics: dict[str, float | int | None]
    distorted: bool

    def to_dict(self) -> dict[str, Any]:
        dur = _finite(self.duration_s)
        sp = _finite(self.speech_s)
        return {"duration_s": round(dur, 3) if dur is not None else 0.0,
                "speech_s": round(sp, 3) if sp is not None else 0.0,
                "distorted": bool(self.distorted),
                "tags": {name: tag.to_dict() for name, tag in self.tags.items()},
                "metrics": _json_safe(self.metrics)}


def _empty_tag(status: str) -> TagScore:
    return TagScore(active=False, score=0.0, status=status)


# ---------------------------------------------------------------------------------------------------------------
# track baseline


def _evenly(items: list[Any], limit: int) -> list[Any]:
    """At most ``limit`` items, evenly spaced over the list."""
    if len(items) <= limit:
        return items
    picks = np.linspace(0, len(items) - 1, limit).round().astype(int)
    return [items[int(i)] for i in picks]


def _median(values: Sequence[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def estimate_track_baseline(
    audio: np.ndarray,
    sample_rate: int,
    spans: Sequence[tuple[float, float]] | None = None,
    *,
    max_samples: int = 120,
) -> TrackBaseline:
    """Median speech spectrum of a track from ``spans`` (seconds) or evenly spaced 4 s windows.

    Silent windows are skipped. With fewer than 5 speech windows the baseline is returned with its
    ``sample_count`` and ``narrowband_track=False``; ``analyze_clip`` then ignores it."""
    raw = np.asarray(audio)
    if raw.size == 0 or sample_rate <= 0:
        return _default_baseline()
    if raw.dtype.kind == "f" and not np.isfinite(raw).all():
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    track = _to_rate(raw, RATE)  # dtype + channel mix only (no resampling: the rate is "already" RATE)
    total_s = len(track) / float(sample_rate)
    if spans is None:
        count = int(total_s // BASELINE_WINDOW_S)
        if count <= 0:
            windows = [(0.0, total_s)]
        else:
            starts = np.arange(count) * BASELINE_WINDOW_S
            windows = [(float(s), float(s) + BASELINE_WINDOW_S) for s in starts]
    else:
        windows = [(float(a), float(b)) for a, b in spans if _finite(a) is not None and _finite(b) is not None]
    clamped = [(max(0.0, a), min(total_s, b, max(0.0, a) + BASELINE_WINDOW_S * 1.5)) for a, b in windows if b > a]
    windows = [(a, b) for a, b in clamped if b > a]
    windows = _evenly(windows, 3 * max(1, max_samples))  # extra windows: silent ones are skipped
    features: list[dict[str, float]] = []
    for start, end in windows:
        piece = track[int(start * sample_rate):int(end * sample_rate)]
        if piece.size < int(0.3 * sample_rate):
            continue
        feats = _spectral_features(_prepare(piece, sample_rate))
        if feats is not None:
            features.append(feats)
    features = _evenly(features, max(1, max_samples))
    if not features:
        return _default_baseline()
    highs = [f["high_ratio_db"] for f in features]
    med_high = _median(highs)
    med_roll = _median([f["rolloff95_hz"] for f in features])
    count = len(features)
    narrowband = count >= MIN_BASELINE_SAMPLES and (med_high < NARROWBAND_HIGH_DB or med_roll < NARROWBAND_ROLLOFF_HZ)
    return TrackBaseline(
        median_high_ratio_db=round(med_high, 3),
        mad_high_ratio_db=round(_median([abs(h - med_high) for h in highs]), 3),
        median_low_ratio_db=round(_median([f["low_ratio_db"] for f in features]), 3),
        median_rolloff95_hz=round(med_roll, 1),
        median_mid_share=round(_median([f["mid_share"] for f in features]), 4),
        sample_count=count,
        narrowband_track=bool(narrowband),
    )


# ---------------------------------------------------------------------------------------------------------------
# band-limited (TV / radio / telephone) voice


def _band_limited(feats: Mapping[str, float], baseline: TrackBaseline | None) -> TagScore:
    high, high35 = feats["high_ratio_db"], feats["high35_ratio_db"]
    low, mid, roll = feats["low_ratio_db"], feats["mid_share"], feats["rolloff95_hz"]
    details: dict[str, Any] = {}
    if baseline is not None and baseline.usable:
        d_high = high - baseline.median_high_ratio_db
        d_roll = roll - baseline.median_rolloff95_hz
        d_low = low - baseline.median_low_ratio_db
        details.update(delta_high_db=d_high, delta_rolloff95_hz=d_roll, delta_low_db=d_low,
                       narrowband_track=baseline.narrowband_track, mode="relative")
        if baseline.narrowband_track:
            # the whole track is dull: require a clear relative drop in both high end and bass/mid shape
            shape = max(_ramp(d_low, -2.5, -7.0), min(_ramp(mid, 0.85, 0.93), _ramp(high35, -20.0, -26.0)))
            high_cut = max(_ramp(d_high, -4.0, -9.5), _ramp(d_roll, -350.0, -850.0))
        else:
            # bandpass shape: the bass is cut too, or the energy is squeezed into the mid band
            shape = max(_ramp(d_low, -1.5, -5.0), _ramp(low, -7.5, -11.5),
                        min(_ramp(mid, 0.80, 0.90), _ramp(high35, -14.0, -20.0)))
            rel_high = min(_ramp(d_high, -2.0, -8.0), _ramp(high, -15.0, -21.0))
            rel_roll = min(_ramp(d_roll, -300.0, -1100.0), _ramp(roll, 2800.0, 2000.0))
            ceiling = max(_ramp(roll, 2600.0, 2100.0), _ramp(high, -17.0, -21.0))
            high_cut = min(max(rel_high, rel_roll), ceiling)
        score = min(high_cut, shape)
        details.update(high_cut=high_cut, shape=shape)
    else:
        details["mode"] = "absolute"
        shape = max(_ramp(low, -7.0, -11.0), _ramp(mid, 0.82, 0.90))
        high_cut = min(_ramp(high, -20.0, -26.0), _ramp(roll, 2500.0, 1900.0))
        score = min(high_cut, shape)
        details.update(high_cut=high_cut, shape=shape)
    return TagScore(active=score >= ACTIVE_SCORE, score=score, status="ok", details=details)


# ---------------------------------------------------------------------------------------------------------------
# reverberation proxy


def _bandpass_envelope(mono: np.ndarray) -> np.ndarray:
    """10 ms RMS envelope (dB) of the 500-3500 Hz band."""
    from scipy.signal import butter, sosfiltfilt

    if mono.size < 4 * ENV_FRAME:
        return np.zeros(0)
    sos = butter(4, REVERB_BAND, btype="bandpass", fs=RATE, output="sos")
    try:
        band = sosfiltfilt(sos, mono)
    except ValueError:  # too short for the filter padding
        return np.zeros(0)
    return _frame_db(band, ENV_FRAME)


def _find_decays(env: np.ndarray, p95: float) -> list[float]:
    """RT60-like decay times (s) of clean speech-to-pause drops in a dB envelope."""
    decays: list[float] = []
    n = len(env)
    max_len = int(DECAY_MAX_S * ENV_FPS)
    i = 1
    while i < n - 3:
        peak = env[i]
        is_peak = (peak >= p95 - 15.0 and peak >= env[i - 1] and peak > env[i + 1] and env[i + 3] <= peak - 3.0)
        if not is_peak:
            i += 1
            continue
        stop = min(n, i + max_len + 1)
        running_min = peak
        end = i
        for j in range(i + 1, stop):
            if env[j] < running_min:
                running_min, end = env[j], j
            elif peak - running_min >= 10.0 and env[j] > running_min + 6.0:
                break  # a new onset
        drop = peak - running_min
        dur = (end - i) / ENV_FPS
        if drop >= DECAY_MIN_DROP_DB and DECAY_MIN_S <= dur <= DECAY_MAX_S:
            seg = env[i:end + 1]
            low_limit = max(running_min + 2.0, peak - 24.0)
            keep = (seg <= peak - 3.0) & (seg >= low_limit)
            if int(keep.sum()) >= 2:
                t = np.arange(len(seg))[keep] / ENV_FPS
                slope = float(np.polyfit(t, seg[keep], 1)[0])
                if slope < DECAY_MIN_SLOPE:
                    decays.append(float(np.clip(-60.0 / slope, *RT60_CLIP)))
        i = max(end, i + 1)
    return decays


def _reverb_metrics(mono: np.ndarray) -> dict[str, Any]:
    env = _bandpass_envelope(mono)
    out: dict[str, Any] = {"decay_count": 0, "reverb_decay_s": None, "valley_floor_db": None,
                           "tail_frac": None, "inner_speech_s": 0.0}
    if env.size < 10 or float(env.max()) < ACTIVE_FLOOR_DB:
        return out
    p95 = float(np.percentile(env, 95))
    active = (env > p95 - ACTIVE_BELOW_P95_DB) & (env > ACTIVE_FLOOR_DB)
    found = np.flatnonzero(active)
    if found.size == 0:
        return out
    inner = env[int(found[0]):int(found[-1]) + 1]
    rel = inner - p95
    out["inner_speech_s"] = float(active.sum() / ENV_FPS)
    out["valley_floor_db"] = float(np.percentile(rel, 10))
    out["tail_frac"] = float(np.mean((rel >= -32.0) & (rel <= -14.0)))
    decays = _find_decays(env, p95)
    out["decay_count"] = len(decays)
    if len(decays) >= 2:
        out["reverb_decay_s"] = float(np.median(decays))
    return out


def _reverb_tag(rev: Mapping[str, Any], separated_vocals: bool) -> TagScore:
    count = int(rev["decay_count"])
    decay = _finite(rev["reverb_decay_s"])
    valley = _finite(rev["valley_floor_db"])
    details = {"decay_count": count, "reverb_decay_s": decay, "valley_floor_db": valley,
               "tail_frac": _finite(rev["tail_frac"]), "separated_vocals": separated_vocals,
               "note": "blind proxy, not a measured C50/DRR/RT60"}
    if separated_vocals:
        if valley is None:
            return TagScore(False, 0.0, "unknown", details)
        if count >= 2 and decay is not None:
            rt_part = _ramp(decay, 0.28, 0.50)
            valley_part = _ramp(valley, -32.5, -25.0)
            score = 1.0 - (1.0 - rt_part) * (1.0 - valley_part)
            details.update(rt_part=rt_part, valley_part=valley_part)
            return TagScore(score >= ACTIVE_SCORE, score, "ok", details)
        # deep quiet pauses without measurable slow decays -> dry; otherwise (continuous speech / no pauses) unknown
        if valley <= -32.5 and float(rev["inner_speech_s"]) >= 1.5:
            return TagScore(False, 0.0, "ok", details)
        return TagScore(False, 0.0, "unknown", details)
    # raw mix: music or ambience fills pauses, so only clean, quiet decays are trusted
    if count < 3 or decay is None or valley is None or valley > -24.0:
        return TagScore(False, 0.0, "unknown", details)
    score = _ramp(decay, 0.38, 0.70)
    return TagScore(score >= ACTIVE_SCORE, score, "ok", details)


# ---------------------------------------------------------------------------------------------------------------
# scream / cry


def _scream_tag(mono: np.ndarray, feats: Mapping[str, float], manner: Mapping[str, float],
                tagger_scores: Mapping[str, float] | None) -> tuple[TagScore, dict[str, Any]]:
    calm = _finite(manner.get("calmness_score"))
    rough = 1.0 - calm if calm is not None else 0.0
    clip_frac = float(np.mean(np.abs(mono) >= 0.98)) if mono.size else 0.0
    effort_db = feats["effort_ratio_db"]
    f0 = _finite(manner.get("f0_median_hz"))
    f0_iqr = _finite(manner.get("f0_iqr_semitones"))
    spread = _finite(manner.get("rms_p90_p10_db"))
    parts = {
        "rough": rough,
        "clipping": _ramp(clip_frac, 0.001, 0.02),
        "effort": _ramp(effort_db, -10.0, -3.0),
        "pitch": _ramp(f0, 250.0, 340.0) * max(_ramp(f0_iqr, 4.5, 7.5), _ramp(spread, 18.0, 26.0)),
    }
    acoustic = 0.2 * parts["rough"] + 0.3 * parts["effort"] + 0.25 * parts["clipping"] + 0.25 * parts["pitch"]
    # two strong cues together are a shout even if the others are quiet
    strong = sorted(parts.values(), reverse=True)
    acoustic = max(acoustic, 0.6 * min(strong[0], strong[1]) + 0.1 * strong[2])
    score = acoustic
    tag_p = _finite(tagger_scores.get("scream")) if tagger_scores else None
    if tag_p is not None:
        if tag_p >= 0.25:
            score = max(score, min(1.0, 0.5 + 0.3 * _ramp(tag_p, 0.25, 0.6) + 0.4 * acoustic))
        else:
            score = 0.85 * score + 0.15 * _ramp(tag_p, 0.05, 0.25)
    score = float(np.clip(score, 0.0, 1.0))
    details: dict[str, Any] = {**parts, "acoustic": acoustic, "tagger_scream": tag_p}
    metrics = {"clip_frac": clip_frac, "effort_ratio_db": effort_db}
    return TagScore(score >= ACTIVE_SCORE, score, "ok", details), metrics


# ---------------------------------------------------------------------------------------------------------------
# music / singing


def _music_tags(tagger_scores: Mapping[str, float] | None, separated_vocals: bool,
                rev: Mapping[str, Any], speech_s: float) -> tuple[TagScore, TagScore]:
    if tagger_scores:
        sp = _finite(tagger_scores.get("speech")) or 0.0
        mu = _finite(tagger_scores.get("music")) or 0.0
        sg = _finite(tagger_scores.get("singing")) or 0.0
        probs = {"speech": sp, "music": mu, "singing": sg}
        som_active = sp >= 0.25 and mu >= 0.35
        som_score = float(np.clip(min(sp / 0.35, mu / 0.45), 0.0, 1.0))
        som_score = max(som_score, ACTIVE_SCORE) if som_active else min(som_score, ACTIVE_SCORE - 0.01)
        sing_active = sp <= 0.20 and (mu >= 0.45 or sg >= 0.25) and (sg >= 0.05 or mu >= 0.50)
        sing_score = _ramp(sp, 0.30, 0.10) * max(_ramp(mu, 0.30, 0.70), _ramp(sg, 0.05, 0.40))
        sing_score = max(sing_score, ACTIVE_SCORE) if sing_active else min(sing_score, ACTIVE_SCORE - 0.01)
        return (TagScore(som_active, som_score, "ok", dict(probs)),
                TagScore(sing_active, sing_score, "ok", dict(probs)))
    singing = TagScore(False, 0.0, "unknown", {"reason": "no tagger scores"})
    valley = _finite(rev.get("valley_floor_db"))
    if not separated_vocals and valley is not None and valley > -20.0 and speech_s >= 1.0:
        score = 0.7 * _ramp(valley, -20.0, -8.0)
        return TagScore(False, score, "dsp_estimate", {"valley_floor_db": valley}), singing
    return TagScore(False, 0.0, "unknown", {"reason": "no tagger scores"}), singing


# ---------------------------------------------------------------------------------------------------------------
# public analysis


METRIC_KEYS = ("high_ratio_db", "high35_ratio_db", "low_ratio_db", "mid_share", "rolloff95_hz", "effort_ratio_db",
               "clip_frac", "calmness_score", "f0_median_hz", "f0_iqr_semitones", "rms_p90_p10_db",
               "valley_floor_db", "tail_frac", "reverb_decay_s", "decay_count")


def _insufficient(duration_s: float, speech_s: float = 0.0) -> AcousticProfile:
    tags = {name: _empty_tag("insufficient_audio") for name in TAG_NAMES}
    metrics: dict[str, float | int | None] = {key: None for key in METRIC_KEYS}
    metrics["decay_count"] = 0
    return AcousticProfile(duration_s=duration_s, speech_s=speech_s, tags=tags, metrics=metrics, distorted=False)


def analyze_clip(
    audio: np.ndarray,
    sample_rate: int,
    *,
    baseline: TrackBaseline | None = None,
    text: str = "",
    separated_vocals: bool = False,
    tagger_scores: Mapping[str, float] | None = None,
) -> AcousticProfile:
    """Acoustic tags of one speech clip (mono or multichannel, any rate).

    ``baseline`` makes ``band_limited_radio`` track-relative; ``separated_vocals`` says the clip is an
    isolated vocal stem (the reverb proxy is then trusted more); ``tagger_scores`` are ``AudioTagger``
    group probabilities for this clip."""
    try:
        mono = _prepare(audio, sample_rate)
    except (ValueError, TypeError) as exc:
        log.warning("acoustic: cannot read clip: %s", exc)
        return _insufficient(0.0)
    duration_s = len(mono) / float(RATE)
    feats = _spectral_features(mono) if mono.size else None
    if feats is None:
        return _insufficient(duration_s)
    speech_s = feats["speech_s"]
    manner = measure_speech_manner(mono, RATE, text)
    rev = _reverb_metrics(mono)
    tags: dict[str, TagScore] = {}
    tags["band_limited_radio"] = _band_limited(feats, baseline)
    tags["reverb_proxy"] = _reverb_tag(rev, separated_vocals)
    tags["scream_cry"], scream_metrics = _scream_tag(mono, feats, manner, tagger_scores)
    tags["speech_over_music"], tags["singing_only"] = _music_tags(tagger_scores, separated_vocals, rev, speech_s)
    metrics: dict[str, float | int | None] = {
        "high_ratio_db": feats["high_ratio_db"],
        "high35_ratio_db": feats["high35_ratio_db"],
        "low_ratio_db": feats["low_ratio_db"],
        "mid_share": feats["mid_share"],
        "rolloff95_hz": feats["rolloff95_hz"],
        "effort_ratio_db": scream_metrics["effort_ratio_db"],
        "clip_frac": scream_metrics["clip_frac"],
        "calmness_score": _finite(manner.get("calmness_score")),
        "f0_median_hz": _finite(manner.get("f0_median_hz")),
        "f0_iqr_semitones": _finite(manner.get("f0_iqr_semitones")),
        "rms_p90_p10_db": _finite(manner.get("rms_p90_p10_db")),
        "valley_floor_db": _finite(rev["valley_floor_db"]),
        "tail_frac": _finite(rev["tail_frac"]),
        "reverb_decay_s": _finite(rev["reverb_decay_s"]),
        "decay_count": int(rev["decay_count"]),
    }
    if baseline is not None and baseline.usable:
        metrics["delta_high_db"] = feats["high_ratio_db"] - baseline.median_high_ratio_db
        metrics["delta_low_db"] = feats["low_ratio_db"] - baseline.median_low_ratio_db
        metrics["delta_rolloff95_hz"] = feats["rolloff95_hz"] - baseline.median_rolloff95_hz
    distorted = any(tags[name].active for name in DISTORTION_TAGS)
    return AcousticProfile(duration_s=duration_s, speech_s=speech_s, tags=tags,
                           metrics=_json_safe(metrics), distorted=distorted)


def _cue_times(cue: Mapping[str, Any], scale: float) -> tuple[float, float] | None:
    start, end = _finite(cue.get("start")), _finite(cue.get("end"))
    if start is None or end is None or end <= start:
        return None
    return start / scale, end / scale


def _cue_text(cue: Mapping[str, Any]) -> str:
    raw = cue.get("text")
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, Sequence):
        return " ".join(str(part) for part in raw if part).strip()
    return ""


def cues_fingerprint(cues: Sequence[Mapping[str, Any]]) -> str:
    """Short digest of cue indices and spans so callers detect stale ``acoustic.json`` files."""
    parts = [f"{cue.get('index', pos)}:{cue.get('start')}:{cue.get('end')}" for pos, cue in enumerate(cues)]
    return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()[:12]


def analyze_cues(
    audio: np.ndarray,
    sample_rate: int,
    cues: Sequence[Mapping[str, Any]],
    *,
    offset_s: float = 0.0,
    baseline: TrackBaseline | None = None,
    tagger_by_index: Mapping[int, Mapping[str, float]] | None = None,
    time_unit: str = "ms",
) -> dict[str, Any]:
    """Profiles of all cues (``start``/``end`` in milliseconds by default, matching ``subs.en.json``; pass
    ``time_unit="s"`` for seconds; ``audio`` starts at ``offset_s`` seconds).

    The baseline is estimated from the cues themselves when not given. Cues are keyed by their
    ``index`` field (or their position when it is missing)."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if time_unit not in ("ms", "s"):
        raise ValueError(f"time_unit must be 'ms' or 's', got {time_unit!r}")
    scale = 1000.0 if time_unit == "ms" else 1.0
    raw = np.asarray(audio)
    if raw.ndim == 2:
        raw = raw.mean(axis=0, dtype=np.float32) if raw.shape[0] <= 2 < raw.shape[1] else raw.mean(axis=1, dtype=np.float32)
    if raw.dtype.kind == "f" and raw.size and not np.isfinite(raw).all():
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    track = raw if raw.size else np.zeros(0, dtype=np.float32)
    spans: list[tuple[float, float]] = []
    timed: list[tuple[int, tuple[float, float] | None, str]] = []
    for pos, cue in enumerate(cues):
        index_value = cue.get("index", pos)
        try:
            index = int(index_value)
        except (TypeError, ValueError):
            index = pos
        times = _cue_times(cue, scale)
        if times is not None:
            times = (times[0] - offset_s, times[1] - offset_s)
            spans.append(times)
        timed.append((index, times, _cue_text(cue)))
    if baseline is None:
        baseline = estimate_track_baseline(track, sample_rate, spans) if spans and track.size else _default_baseline()
    out: dict[str, Any] = {}
    for index, times, text in timed:
        piece = np.zeros(0, dtype=np.float32)
        if times is not None and track.size:
            a = max(0, int(round(times[0] * sample_rate)))
            b = min(len(track), int(round(times[1] * sample_rate)))
            if b > a:
                piece = track[a:b]
        tagger_scores = tagger_by_index.get(index) if tagger_by_index else None
        if piece.size == 0:
            profile = _insufficient(0.0)
        else:
            profile = analyze_clip(piece, sample_rate, baseline=baseline, text=text, tagger_scores=tagger_scores)
        out[str(index)] = profile.to_dict()
    return {"version": ACOUSTIC_VERSION, "cues_sha1": cues_fingerprint(cues), "cues_count": len(cues),
            "baseline": baseline.to_dict(), "cues": out}


def save_acoustic(path: Path, data: Mapping[str, Any]) -> None:
    """Write analysis results as strict UTF-8 JSON atomically (NaN/inf become null)."""
    write_text_atomic(Path(path), json.dumps(_json_safe(data), ensure_ascii=False, indent=1, allow_nan=False))


def load_acoustic(path: Path, cues: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any] | None:
    """Saved results, or None when missing, unreadable, from another ``ACOUSTIC_VERSION``, or out of sync with ``cues``."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != ACOUSTIC_VERSION:
        return None
    if cues is not None and data.get("cues_sha1") != cues_fingerprint(cues):
        return None
    return data


# ---------------------------------------------------------------------------------------------------------------
# AudioSet tagger


def _is_cuda_oom(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    msg = str(exc).lower()
    return "out of memory" in msg


class AudioTagger:
    """AudioSet AST tagger grouped into speech / singing / music / radio_tv / scream / crowd (0..1).

    ``torch`` and ``transformers`` are imported only in ``load()``. With ``strict=False`` a failed load
    (offline, missing package, no GPU memory) logs one warning and the tagger returns None."""

    def __init__(self, model_id: str = DEFAULT_TAGGER_MODEL, device: str = "cuda", *, strict: bool = False) -> None:
        self.model_id = model_id
        self.device = device
        self.strict = strict
        self._extractor: Any = None
        self._model: Any = None
        self._groups: dict[str, list[int]] = {}
        self._failed = False

    def _load_backend(self) -> tuple[Any, Any, Mapping[int, str]]:
        """(feature extractor, model on ``self.device``, id2label)."""
        import torch
        from transformers import ASTForAudioClassification, AutoFeatureExtractor

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            log.info("acoustic: CUDA unavailable, audio tagger runs on CPU")
            self.device = "cpu"
        extractor = AutoFeatureExtractor.from_pretrained(self.model_id)
        model = ASTForAudioClassification.from_pretrained(self.model_id).to(self.device).eval()
        return extractor, model, dict(model.config.id2label)

    def load(self) -> bool:
        """Load the model once; False (with one warning) when it cannot be loaded and ``strict`` is off."""
        if self._model is not None:
            return True
        if self._failed:
            return False
        try:
            extractor, model, id2label = self._load_backend()
        except (OSError, RuntimeError, ImportError, ValueError) as exc:
            if self.strict or _is_cuda_oom(exc):
                raise
            self._failed = True
            log.warning("acoustic: audio tagger %s unavailable (%s); tagger scores skipped", self.model_id, exc)
            return False
        lookup = {str(name).strip().lower(): int(i) for i, name in id2label.items()}
        self._groups = {group: [lookup[label] for label in labels if label in lookup]
                        for group, labels in TAGGER_GROUPS.items()}
        self._extractor, self._model = extractor, model
        return True

    @staticmethod
    def _zeros() -> dict[str, float]:
        return {group: 0.0 for group in TAGGER_GROUPS}

    @staticmethod
    def _clip(audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Mono 16 kHz float32, centre-cropped to 10 s."""
        mono = _prepare(audio, sample_rate)
        limit = int(TAGGER_MAX_S * RATE)
        if len(mono) > limit:
            start = (len(mono) - limit) // 2
            mono = mono[start:start + limit]
        return mono.astype(np.float32)

    def predict(self, audio: np.ndarray, sample_rate: int = 16_000) -> dict[str, float] | None:
        """Group probabilities of one clip (zeros for a clip shorter than 0.2 s), None when unavailable."""
        result = self.predict_batch([audio], sample_rate, batch_size=1)
        return result[0] if result else None

    def predict_batch(self, clips: Sequence[np.ndarray], sample_rate: int = 16_000,
                      batch_size: int = 16) -> list[dict[str, float]] | None:
        """Group probabilities per clip (same order), None when the tagger is unavailable."""
        if not self.load():
            return None
        import torch

        prepared = [self._clip(clip, sample_rate) for clip in clips]
        results: list[dict[str, float]] = [self._zeros() for _ in prepared]
        todo = [i for i, clip in enumerate(prepared) if len(clip) >= int(TAGGER_MIN_S * RATE)]
        step = max(1, int(batch_size))
        try:
            for begin in range(0, len(todo), step):
                chunk = todo[begin:begin + step]
                inputs = self._extractor([prepared[i] for i in chunk], sampling_rate=RATE, return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                with torch.no_grad():
                    logits = self._model(**inputs).logits
                probs = torch.sigmoid(logits.float()).cpu().numpy()  # AudioSet is multi-label
                for row, i in zip(probs, chunk):
                    results[i] = {group: (float(row[ids].max()) if ids else 0.0)
                                  for group, ids in self._groups.items()}
        except (RuntimeError, ValueError) as exc:
            if self.strict or _is_cuda_oom(exc):
                raise
            log.warning("acoustic: audio tagger failed: %s", exc)
            return None
        return results
