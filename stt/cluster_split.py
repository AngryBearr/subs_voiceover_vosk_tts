"""Safe split of a mixed speaker cluster: two halves become two speakers only on two independent signals.

A diarizer cluster that holds two halves far apart in the voice print is not always two people: one host recorded on
a studio microphone and on a field microphone has different channels, and the full-band print tells them apart (the
S10 regression). So the halves are compared again inside the phone band (``BANDPASS_LOW_HZ``-``BANDPASS_HIGH_HZ``),
where the channel matters much less, and a split needs

1. both halves long enough (``MIN_SUBCLUSTER_S``, ``MIN_SUBCLUSTER_SHARE``) and an in-band cosine at most
   ``INBAND_SPLIT_MAX_COS`` (a higher one: the same voice heard through two channels), and
2. at least one independent second signal: opposite clean genders, disjoint SDH labels, the naming LLM calling the
   cluster mixed, or one half matching a known person of the season.

Pure functions: the caller gives the clips, the embedder and the signals.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

BANDPASS_LOW_HZ = 300.0
BANDPASS_HIGH_HZ = 3400.0
INBAND_SPLIT_MAX_COS = 0.55  # halves this similar in the phone band are one voice heard through two channels
MIN_SUBCLUSTER_S = 3.0  # speech each half needs
MIN_SUBCLUSTER_SHARE = 0.15  # ... and its share of the cluster's speech
CLEAN_GENDER_HIGH = 0.85  # p_female of a clearly female half (clean speech)
CLEAN_GENDER_LOW = 0.15  # ... of a clearly male half
KNOWN_PERSON_MIN_COS = 0.72  # a half matches a known person of the season from this cosine
KNOWN_PERSON_MARGIN = 0.10  # ... and the other half is this much less similar to that person (or another person)
MIN_FILTER_SAMPLES = 32  # shorter signals are returned unfiltered (sosfiltfilt needs some padding)


def _to_mono(audio: np.ndarray) -> np.ndarray:
    """1-D float32 mono of ``audio``: 2-D is ``(channels, samples)`` when the first axis is a few channels shorter than
    the second (``shape[0] <= 8``), else ``(samples, channels)``; higher ranks average every axis but the longest."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 0 or x.size == 0:
        return np.zeros(0, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1) if not (x.shape[0] <= 8 and x.shape[0] < x.shape[1]) else x.mean(axis=0)
    elif x.ndim > 2:
        longest = int(np.argmax(x.shape))
        x = x.mean(axis=tuple(a for a in range(x.ndim) if a != longest))
    return np.asarray(x, dtype=np.float32).reshape(-1)


def band_possible(sample_rate: int, low_hz: float = BANDPASS_LOW_HZ, high_hz: float = BANDPASS_HIGH_HZ) -> bool:
    """Whether the band fits under 0.98 of the Nyquist frequency of ``sample_rate``."""
    nyquist = sample_rate / 2.0
    return nyquist * 0.98 >= high_hz and nyquist * 0.98 > low_hz


def bandpass_audio(audio: np.ndarray, sample_rate: int, low_hz: float = BANDPASS_LOW_HZ,
                   high_hz: float = BANDPASS_HIGH_HZ, order: int = 4) -> np.ndarray | None:
    """Mono float32 ``audio`` through a zero-phase Butterworth band-pass (``low_hz``-``high_hz``).

    NaN and infinite samples become silence first; a signal too short to filter is returned as it is (mono float32).
    None when the band does not fit under 0.98 of the Nyquist frequency (a phone band is impossible at that rate:
    a full-band comparison would hide the channel difference again). Raises ValueError on a bad rate, band or order."""
    from scipy.signal import butter, sosfiltfilt

    if int(order) < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    if not sample_rate > 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    low, high = float(low_hz), float(high_hz)
    if not (math.isfinite(low) and math.isfinite(high) and 0.0 < low < high):
        raise ValueError(f"band must satisfy 0 < low < high, got {low_hz}-{high_hz}")
    x = np.nan_to_num(_to_mono(audio), nan=0.0, posinf=0.0, neginf=0.0)
    if not band_possible(sample_rate, low, high):
        return None
    if len(x) < MIN_FILTER_SAMPLES:
        return x.astype(np.float32, copy=True)
    sos = butter(int(order), [low, high], btype="band", fs=sample_rate, output="sos")
    padlen = min(3 * (2 * len(sos) + 1), len(x) - 1)
    return np.asarray(sosfiltfilt(sos, x, padlen=padlen), dtype=np.float32)


def _usable_clip(clip: np.ndarray | None) -> bool:
    """A clip with at least one finite sample (an all-NaN clip is no voice)."""
    if clip is None:
        return False
    x = np.asarray(clip)
    return x.size > 0 and bool(np.isfinite(x).any())


def _mean_unit(clips: Sequence[np.ndarray], sample_rate: int,
               embedder: Callable[[np.ndarray, int], np.ndarray]) -> np.ndarray | None:
    """The normalised mean of the unit embeddings of the band-passed ``clips``, each weighted by its length (None: no
    usable clips, an impossible band or a zero vector)."""
    vectors, weights = [], []
    for clip in clips:
        if not _usable_clip(clip):
            continue
        filtered = bandpass_audio(clip, sample_rate)
        if filtered is None or len(filtered) == 0:
            continue
        v = np.asarray(embedder(filtered, sample_rate), dtype=np.float64).ravel()
        norm = float(np.linalg.norm(v)) if np.all(np.isfinite(v)) else float("nan")
        if norm > 0 and math.isfinite(norm):
            vectors.append(v / norm)
            weights.append(float(len(filtered)))
    if not vectors:
        return None
    mean = np.average(np.stack(vectors), axis=0, weights=np.asarray(weights))
    norm = float(np.linalg.norm(mean))
    return mean / norm if norm > 1e-9 else None


def inband_cosine(clips_a: Sequence[np.ndarray], clips_b: Sequence[np.ndarray], sample_rate: int,
                  embedder: Callable[[np.ndarray, int], np.ndarray]) -> float | None:
    """Cosine between the two halves' mean voice prints in the phone band (None: a half without usable clips, or a
    sample rate too low for the band)."""
    if not sample_rate > 0 or not band_possible(sample_rate):
        return None
    a = _mean_unit(clips_a, sample_rate, embedder)
    b = _mean_unit(clips_b, sample_rate, embedder)
    if a is None or b is None or a.shape != b.shape:
        return None
    return float(np.clip(a @ b, -1.0, 1.0))


@dataclass
class SplitDecision:
    split: bool
    inband_cos: float | None
    signals: list[str] = field(default_factory=list)  # the second signals that fired
    reason: str = ""


def _finite(x: object) -> float | None:
    """``x`` as a finite float, else None."""
    if x is None or isinstance(x, bool):
        return None
    try:
        value = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _opposite_gender(probs: tuple[float | None, float | None]) -> bool:
    a, b = (_finite(p) for p in probs)
    if a is None or b is None:
        return False
    return (a >= CLEAN_GENDER_HIGH and b <= CLEAN_GENDER_LOW) or (b >= CLEAN_GENDER_HIGH and a <= CLEAN_GENDER_LOW)


def _label_set(labels: set[str] | None) -> set[str]:
    return {str(x).strip().lower() for x in (labels or ()) if x is not None and str(x).strip()}


def _disjoint_labels(labels: tuple[set[str] | None, set[str] | None]) -> bool:
    la, lb = (_label_set(x) for x in labels)
    return bool(la) and bool(lb) and not (la & lb)


def _match(match: tuple[str, float] | None) -> tuple[str, float] | None:
    """A known-person match as (normalised name, finite score); ``("", score)`` is a scored half that matched nobody."""
    if match is None:
        return None
    try:
        name, score = match
    except (TypeError, ValueError):
        return None
    value = _finite(score)
    if value is None:
        return None
    return (str(name or "").strip().lower(), value)


def _known_person(matches: tuple[tuple[str, float] | None, tuple[str, float] | None]) -> bool:
    """One half is a known person of the season and the other half was scored too and is someone else, or clearly
    less like them, or matched nobody (``("", low score)``). An unscored other half (None) proves nothing: a host
    heard on a studio and a field microphone matches himself on one half only."""
    a, b = _match(matches[0]), _match(matches[1])
    for mine, other in ((a, b), (b, a)):
        if mine is None or not mine[0] or mine[1] < KNOWN_PERSON_MIN_COS:
            continue
        if other is None:
            continue
        if other[0] and other[0] != mine[0] and other[1] >= KNOWN_PERSON_MIN_COS:
            return True
        if mine[1] - other[1] >= KNOWN_PERSON_MARGIN:
            return True
    return False


def should_split_cluster(*, inband_cos: float | None, sub_durations_s: tuple[float, float],
                         clean_gender_probs: tuple[float | None, float | None] = (None, None),
                         sdh_labels: tuple[set[str] | None, set[str] | None] = (None, None),
                         llm_mixed_with: Sequence[str] | None = None, llm_mixed: bool = False,
                         known_matches: tuple[tuple[str, float] | None, tuple[str, float] | None] = (None, None),
                         max_inband_cos: float = INBAND_SPLIT_MAX_COS, min_subcluster_s: float = MIN_SUBCLUSTER_S,
                         min_subcluster_share: float = MIN_SUBCLUSTER_SHARE) -> SplitDecision:
    """Split a cluster into its two halves only on two independent signals (see the module doc).

    ``known_matches``: per half the best known person of the season and its cosine (None: no match)."""
    durations = [_finite(x) for x in sub_durations_s]
    if any(d is None for d in durations):
        return SplitDecision(False, inband_cos, [], "a half has no valid duration")
    a_s, b_s = (max(0.0, d or 0.0) for d in durations)
    total = a_s + b_s
    if min(a_s, b_s) < min_subcluster_s or total <= 0 or min(a_s, b_s) < min_subcluster_share * total:
        return SplitDecision(False, inband_cos, [], "a half is too short")
    if _finite(inband_cos) is None:
        return SplitDecision(False, inband_cos, [], "no in-band comparison")
    if inband_cos > max_inband_cos:
        return SplitDecision(False, inband_cos, [], "same voice in phone band")
    signals: list[str] = []
    if _opposite_gender(clean_gender_probs):
        signals.append("opposite_gender_clean")
    if _disjoint_labels(sdh_labels):
        signals.append("sdh_labels")
    from stt.speakers import normalize_mixed_with  # lazy: stt.speakers pulls in the LLM client

    if llm_mixed or normalize_mixed_with(list(llm_mixed_with or [])):
        signals.append("llm_mixed_with")
    if _known_person(known_matches):
        signals.append("known_season_person")
    if not signals:
        return SplitDecision(False, inband_cos, [], "needs second independent signal")
    return SplitDecision(True, inband_cos, signals, f"in-band cosine {inband_cos:.2f} + " + ", ".join(signals))
