"""Plain NumPy measures of how a voice-cloning reference is spoken: pitch, loudness, pauses, tempo, calmness.

Two users:

* ``stt.voice_bank.export_references`` prefers a calm, even English clip (and one from an ordinary episode over the
  reunion studio, whose room echo the clone copies). A blind test (29.11) showed both sides: ordinary-episode clips won
  overall, but game clips with jumping emotions and random pauses lost to the calm reunion clip.
* ``stt.ru_samples`` ranks the Russian takes also by how close their manner (pitch, expressiveness, dynamics, tempo) is
  to the English clip (idea from the Selectel article on TTS references).

No model and no new dependency: the pitch is a small YIN (de Cheveigné & Kawahara, 2002) over 16 kHz frames, activity
is relative frame loudness. The numbers are proxies, not a learned quality score.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

RATE = 16_000
FRAME_S = 0.02  # loudness / activity frames
PITCH_FRAME = 1024  # YIN frame (64 ms at 16 kHz)
PITCH_HOP = 160  # 10 ms
F0_MIN, F0_MAX = 70.0, 450.0
YIN_THRESHOLD = 0.2
ACTIVE_BELOW_PEAK_DB = 28.0  # a frame is speech when its loudness is within this of the clip's loud frames (p95)
ACTIVE_FLOOR_DB = -60.0  # ... and above this absolute level (dBFS)
PAUSE_S = 0.3  # a silence this long between speech counts as an inner pause
# calmness: each part maps a measure linearly from its "calm" value (1) to its "rough" value (0)
CALM_PITCH_IQR = (3.0, 7.5)  # semitones between the 25th and 75th pitch percentile
CALM_LOUDNESS = (12.0, 26.0)  # dB between the 10th and 90th loudness percentile of speech frames
CALM_SPEECH_RATIO = (0.85, 0.45)  # share of the clip (between its first and last speech) that is speech
CALM_PAUSES = (1.0, 4.0)  # inner pauses in the clip
CALM_WEIGHTS = {"pitch": 0.3, "loudness": 0.25, "continuity": 0.25, "pauses": 0.2}
# manner similarity: tolerance of each difference (a difference of one tolerance scores exp(-1) ~ 0.37)
MANNER_TOLERANCE = {"pitch": 3.0, "expressiveness": 2.0, "dynamics": 6.0, "tempo": 0.3}
MANNER_WEIGHTS = {"pitch": 0.35, "expressiveness": 0.25, "dynamics": 0.2, "tempo": 0.2}

_REUNION = re.compile(r"reunion|live\s*finale|after\s*-?\s*show|aftershow", re.IGNORECASE)
_LATIN_VOWELS = re.compile(r"[aeiouy]+", re.IGNORECASE)
_LATIN_WORD = re.compile(r"[a-z']+", re.IGNORECASE)
_CYRILLIC_VOWELS = set("аеёиоуыэюя")


def is_reunion_episode(episode: str | None) -> bool:
    """True for a reunion / live finale / after-show episode (by its folder name, case ignored).

    Those are filmed in a studio hall: the clips are quiet under music but carry the hall's echo."""
    return bool(episode) and bool(_REUNION.search(str(episode)))


def count_syllables(text: str) -> int:
    """Syllables of an English or Russian text: Russian vowel letters plus English vowel groups per word
    (a silent final ``e`` dropped, at least one per word). A rough count, enough for a tempo."""
    total = sum(1 for ch in text.lower() if ch in _CYRILLIC_VOWELS)
    for word in _LATIN_WORD.findall(text):
        word = word.lower().strip("'")
        if not word:
            continue
        groups = len(_LATIN_VOWELS.findall(word))
        if word.endswith("e") and not word.endswith(("le", "ee")) and groups > 1:
            groups -= 1
        total += max(1, groups)
    return total


def _to_rate(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    raw = np.asarray(audio)
    if np.issubdtype(raw.dtype, np.signedinteger):
        mono = raw.astype(np.float64) / float(-np.iinfo(raw.dtype).min)
    elif np.issubdtype(raw.dtype, np.unsignedinteger):
        mid = (float(np.iinfo(raw.dtype).max) + 1.0) / 2.0
        mono = (raw.astype(np.float64) - mid) / mid
    else:
        mono = raw.astype(np.float64, copy=False)
    if mono.ndim == 2:
        mono = mono.mean(axis=0) if mono.shape[0] <= 2 < mono.shape[1] else mono.mean(axis=1)
    if sample_rate == RATE:
        return mono
    from scipy.signal import resample_poly

    common = math.gcd(int(sample_rate), RATE)
    return resample_poly(mono, RATE // common, int(sample_rate) // common)


def _frame_db(mono: np.ndarray, size: int) -> np.ndarray:
    n = len(mono) // size
    if n == 0:
        return np.zeros(0)
    frames = mono[:n * size].reshape(n, size)
    return 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)


def yin_f0(mono: np.ndarray, rate: int = RATE, frame: int = PITCH_FRAME, hop: int = PITCH_HOP,
           f0_min: float = F0_MIN, f0_max: float = F0_MAX, threshold: float = YIN_THRESHOLD) -> np.ndarray:
    """Pitch in Hz per ``hop`` (NaN where unvoiced) by YIN's cumulative mean normalized difference."""
    tau_min, tau_max = int(rate / f0_max), int(rate / f0_min)
    width = frame - tau_max
    if len(mono) < frame or width <= tau_min:
        return np.full(0, np.nan)
    starts = np.arange(0, len(mono) - frame + 1, hop)
    frames = np.stack([mono[s:s + frame] for s in starts])
    n_fft = 1 << int(math.ceil(math.log2(frame + width)))
    head = frames[:, :width]
    spectrum = np.fft.rfft(frames, n_fft) * np.conj(np.fft.rfft(head, n_fft))
    corr = np.fft.irfft(spectrum, n_fft)[:, :tau_max + 1]  # r(tau) = sum_j x[j] x[j + tau], j < width
    squares = np.cumsum(np.pad(frames ** 2, ((0, 0), (1, 0))), axis=1)
    energy0 = squares[:, width][:, None]
    lags = np.arange(tau_max + 1)
    energy_tau = squares[:, lags + width] - squares[:, lags]
    diff = np.maximum(energy0 + energy_tau - 2 * corr, 0.0)
    diff[:, 0] = 0.0
    cumulative = np.cumsum(diff[:, 1:], axis=1)
    cmnd = np.ones_like(diff)
    cmnd[:, 1:] = diff[:, 1:] * lags[1:] / np.maximum(cumulative, 1e-12)
    f0 = np.full(len(frames), np.nan)
    region = cmnd[:, tau_min:tau_max + 1]
    for i, row in enumerate(region):
        below = np.flatnonzero(row < threshold)
        if below.size == 0:
            continue
        k = int(below[0])
        while k + 1 < len(row) and row[k + 1] < row[k]:  # walk down to the local minimum
            k += 1
        if 0 < k < len(row) - 1:  # parabolic refinement
            a, b, c = row[k - 1], row[k], row[k + 1]
            shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        else:
            shift = 0.0
        f0[i] = rate / (tau_min + k + shift)
    return f0


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of the True runs of a boolean array."""
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _ramp(value: float, good: float, bad: float) -> float:
    """1 at ``good``, 0 at ``bad``, linear between (either direction)."""
    if not math.isfinite(value):
        return 0.5
    return float(np.clip((value - bad) / (good - bad), 0.0, 1.0))


def calmness(manner: dict[str, float]) -> float:
    """0..1 from a manner dict: high for even, connected speech; low for jumping pitch, shouts and torn pauses."""
    parts = {"pitch": _ramp(manner.get("f0_iqr_semitones", math.nan), *CALM_PITCH_IQR),
             "loudness": _ramp(manner.get("rms_p90_p10_db", math.nan), *CALM_LOUDNESS),
             "continuity": _ramp(manner.get("speech_ratio", math.nan), *CALM_SPEECH_RATIO),
             "pauses": _ramp(manner.get("internal_pause_count", math.nan), *CALM_PAUSES)}
    return round(sum(CALM_WEIGHTS[k] * v for k, v in parts.items()), 4)


def measure_speech_manner(audio: np.ndarray, sample_rate: int, text: str = "") -> dict[str, float]:
    """How a clip is spoken. Audio is mono or (channels, n); padding silence at the edges is ignored.

    Returns ``f0_median_hz``, ``f0_iqr_semitones``, ``f0_p90_p10_semitones`` (NaN without voiced frames),
    ``rms_iqr_db``, ``rms_p90_p10_db`` (loudness spread of speech frames), ``speech_ratio`` (speech share between
    the first and last speech frame), ``internal_pause_count`` (silences of ``PAUSE_S`` or more inside),
    ``speech_s``, ``voiced_ratio``, ``syllables_per_sec`` (NaN without ``text``) and ``calmness_score`` (0..1)."""
    mono = _to_rate(audio, sample_rate)
    nan = math.nan
    out: dict[str, float] = {"f0_median_hz": nan, "f0_iqr_semitones": nan, "f0_p90_p10_semitones": nan,
                             "rms_iqr_db": nan, "rms_p90_p10_db": nan, "speech_ratio": 0.0,
                             "internal_pause_count": 0.0, "speech_s": 0.0, "voiced_ratio": 0.0,
                             "syllables_per_sec": nan}
    size = int(FRAME_S * RATE)
    db = _frame_db(mono, size) if mono.size and np.isfinite(mono).all() else np.zeros(0)
    if db.size == 0 or float(db.max()) < ACTIVE_FLOOR_DB:
        out["calmness_score"] = 0.0
        return out
    loud = float(np.percentile(db, 95))
    active = (db > loud - ACTIVE_BELOW_PEAK_DB) & (db > ACTIVE_FLOOR_DB)
    # close tiny gaps (< 60 ms) between speech frames, drop specks (< 60 ms) of speech
    for value, longest in ((False, 3), (True, 3)):
        runs = _runs(active == value)
        for a, b in runs:
            inner = a > 0 and b < len(active)
            if b - a < longest and (inner or value):
                active[a:b] = not value
    found = np.flatnonzero(active)
    if found.size == 0:
        out["calmness_score"] = 0.0
        return out
    first, last = int(found[0]), int(found[-1]) + 1
    span = active[first:last]
    speech_frames = db[first:last][span]
    out["speech_s"] = round(float(span.sum()) * FRAME_S, 3)
    out["speech_ratio"] = round(float(span.mean()), 4)
    pause = int(round(PAUSE_S / FRAME_S))
    out["internal_pause_count"] = float(sum(1 for a, b in _runs(~span) if b - a >= pause))
    p10, p25, p75, p90 = np.percentile(speech_frames, [10, 25, 75, 90])
    out["rms_iqr_db"], out["rms_p90_p10_db"] = round(float(p75 - p25), 3), round(float(p90 - p10), 3)
    f0 = yin_f0(mono[first * size:last * size])
    if f0.size:
        # pitch frames inside speech only
        centre = (np.arange(len(f0)) * PITCH_HOP + PITCH_FRAME // 2) // size
        f0 = np.where(span[np.clip(centre, 0, len(span) - 1)], f0, np.nan)
        voiced = f0[np.isfinite(f0)]
        out["voiced_ratio"] = round(float(voiced.size / max(1, int(span[np.clip(centre, 0, len(span) - 1)].sum()))), 4)
        if voiced.size >= 10:
            semis = 12 * np.log2(voiced / 100.0)
            s10, s25, s50, s75, s90 = np.percentile(semis, [10, 25, 50, 75, 90])
            out["f0_median_hz"] = round(float(100.0 * 2 ** (s50 / 12)), 2)
            out["f0_iqr_semitones"] = round(float(s75 - s25), 3)
            out["f0_p90_p10_semitones"] = round(float(s90 - s10), 3)
    syllable_count = count_syllables(text) if text else 0
    if syllable_count and out["speech_s"] > 0:
        out["syllables_per_sec"] = round(syllable_count / out["speech_s"], 3)
    out["calmness_score"] = calmness(out)
    return out


def manner_similarity(ref_manner: dict[str, Any], cand_manner: dict[str, Any], tempo_ratio: float = 1.0) -> float:
    """0..1: how close a candidate (a Russian take) is spoken to the reference (the English clip).

    Compares pitch (median, in semitones), expressiveness (pitch IQR), dynamics (loudness p90-p10) and tempo
    (log ratio of syllables per second against the expected ``tempo_ratio`` of candidate to reference, when both
    have a tempo); a part missing on either side is left out. 0.0 when no part can be compared."""
    def value(manner: dict[str, Any], key: str, *, allow_zero: bool = False) -> float:
        x = manner.get(key)
        if not isinstance(x, (int, float)) or isinstance(x, bool):
            return math.nan
        val = float(x)
        if not math.isfinite(val):
            return math.nan
        return val if (val >= 0.0 if allow_zero else val > 0.0) else math.nan

    diffs: dict[str, float] = {}
    a, b = value(ref_manner, "f0_median_hz"), value(cand_manner, "f0_median_hz")
    if math.isfinite(a) and math.isfinite(b):
        diffs["pitch"] = abs(12 * math.log2(b / a))
    for part, key in (("expressiveness", "f0_iqr_semitones"), ("dynamics", "rms_p90_p10_db")):
        a, b = value(ref_manner, key, allow_zero=True), value(cand_manner, key, allow_zero=True)
        if math.isfinite(a) and math.isfinite(b):
            diffs[part] = abs(a - b)
    a, b = value(ref_manner, "syllables_per_sec"), value(cand_manner, "syllables_per_sec")
    if math.isfinite(a) and math.isfinite(b):
        diffs["tempo"] = abs(math.log(b / (a * tempo_ratio)))
    if not diffs:
        return 0.0
    total = sum(MANNER_WEIGHTS[k] for k in diffs)
    score = sum(MANNER_WEIGHTS[k] * math.exp(-(d / MANNER_TOLERANCE[k]) ** 2) for k, d in diffs.items()) / total
    return round(float(score), 4)
