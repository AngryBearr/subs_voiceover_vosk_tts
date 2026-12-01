"""Plain NumPy measures of how a voice-cloning reference is spoken: pitch, loudness, pauses, tempo, calmness.

Two users:

* ``stt.voice_bank.export_references`` prefers a calm, even English clip (and one from an ordinary episode over the
  reunion studio, whose room echo the clone copies). A blind test (29.11) showed both sides: ordinary-episode clips won
  overall, but game clips with jumping emotions and random pauses lost to the calm reunion clip.
* ``stt.ru_samples`` ranks the Russian takes also by how close their manner (pitch, expressiveness, dynamics, tempo) is
  to the English clip (idea from the Selectel article on TTS references).

* ``stt.voice_bank.export_references`` also scores clips against a robust centroid of the person's prints
  (``clean_cloning_centroid``) and charges radio / reverb / scream tags of ``stt.acoustic`` (``acoustic_penalty``,
  ``span_acoustic_penalty``), so a clip that sounds like a TV, a hall or a shout is not cloned.

No model and no new dependency: the pitch is a small YIN (de Cheveigné & Kawahara, 2002) over 16 kHz frames, activity
is relative frame loudness. The numbers are proxies, not a learned quality score.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Collection, Mapping, Sequence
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


def manner_similarity(ref_manner: dict[str, Any], cand_manner: dict[str, Any],
                      tempo_ratio: float | None = 1.0) -> float:
    """0..1: how close a candidate (a Russian take) is spoken to the reference (the English clip).

    Compares pitch (median, in semitones), expressiveness (pitch IQR), dynamics (loudness p90-p10) and tempo
    (log ratio of syllables per second against the expected ``tempo_ratio`` of candidate to reference, when both
    have a tempo); a part missing on either side is left out. ``tempo_ratio=None`` (a source language whose syllable
    rate says nothing about the Russian one, e.g. Japanese) leaves the tempo out. 0.0 when no part can be compared."""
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
    ratio = float(tempo_ratio) if tempo_ratio is not None else math.nan
    if math.isfinite(a) and math.isfinite(b) and math.isfinite(ratio) and ratio > 0.0:
        diffs["tempo"] = abs(math.log(b / (a * ratio)))
    if not diffs:
        return 0.0
    total = sum(MANNER_WEIGHTS[k] for k in diffs)
    score = sum(MANNER_WEIGHTS[k] * math.exp(-(d / MANNER_TOLERANCE[k]) ** 2) for k, d in diffs.items()) / total
    return round(float(score), 4)


# --- acoustic hygiene of cloning references (M6B) -----------------------------------------------------------------
# A clip that sounds like a TV / radio / phone (band-limited), a hall (reverb) or a scream teaches the voice clone that
# sound. The tags come from ``stt.acoustic`` (an ``AcousticProfile`` or its saved dict); the penalties below are
# subtracted from a candidate's rank (``stt.voice_bank.candidate_rank``) and the Russian sample ranking.

RADIO_PENALTY_WEIGHT = 0.35
REVERB_PENALTY_WEIGHT = 0.18
SCREAM_PENALTY_WEIGHT = 0.22
HARD_RADIO_SCORE = 0.75  # an active band-limited tag this strong: use the clip only when nothing else is left
PENALTY_TAGS = ("band_limited_radio", "reverb_proxy", "scream_cry")
# (penalty key, tag, weight, score where the penalty starts)
_PENALTY_PARTS = (("radio", "band_limited_radio", RADIO_PENALTY_WEIGHT, 0.30),
                  ("reverb", "reverb_proxy", REVERB_PENALTY_WEIGHT, 0.35),
                  ("scream", "scream_cry", SCREAM_PENALTY_WEIGHT, 0.35))
CENTROID_PENALTY_DECAY = 2.0  # weight of a print = exp(-decay * penalty)


def _empty_penalty() -> dict[str, Any]:
    return {"radio": 0.0, "reverb": 0.0, "scream": 0.0, "total": 0.0, "flags": [], "hard_radio": False}


def _tag_view(profile: Any, name: str) -> tuple[bool, float, str] | None:
    """(active, score, status) of one tag of an ``AcousticProfile`` or its dict; None when the tag is absent."""
    tags = profile.get("tags") if isinstance(profile, Mapping) else getattr(profile, "tags", None)
    if not isinstance(tags, Mapping):
        return None
    tag = tags.get(name)
    if tag is None:
        return None
    if isinstance(tag, Mapping):
        active, score, status = tag.get("active"), tag.get("score"), tag.get("status")
    else:
        active, score, status = (getattr(tag, "active", False), getattr(tag, "score", 0.0),
                                 getattr(tag, "status", "unknown"))
    try:
        value = float(score) if score is not None else 0.0
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value):
        value = 0.0
    return bool(active), value, str(status or "unknown")


def acoustic_penalty(profile: Any) -> dict[str, Any]:
    """Compute reference-cloning acoustic penalties from an AcousticProfile or its serialized dict.

    Returns ``{"radio", "reverb", "scream", "total", "flags", "hard_radio"}``: each penalty is its weight times the
    tag score above a start point, scaled to 0..1 (radio from 0.30, reverb and scream from 0.35), only for a tag
    measured with status ``"ok"`` (an ``"unknown"`` reverb proxy costs nothing). ``flags``: the active ``"ok"`` tags
    among ``PENALTY_TAGS``; ``hard_radio``: an active ``"ok"`` band-limited tag of at least ``HARD_RADIO_SCORE``.
    All zeros for None or an empty profile."""
    out = _empty_penalty()
    if not profile:
        return out
    for key, tag, weight, start in _PENALTY_PARTS:
        view = _tag_view(profile, tag)
        if view is None:
            continue
        active, score, status = view
        if status != "ok":  # an unmeasured tag costs nothing and raises no flag
            continue
        out[key] = round(weight * float(np.clip((score - start) / (1.0 - start), 0.0, 1.0)), 4)
        if active:
            out["flags"].append(tag)
        if tag == "band_limited_radio":
            out["hard_radio"] = bool(active and score >= HARD_RADIO_SCORE)
    out["total"] = round(out["radio"] + out["reverb"] + out["scream"], 4)
    return out


def _cap_scene_weights(weights: np.ndarray, scenes: Sequence[str], cap_share: float) -> np.ndarray:
    """Scale the items of each scene so that no scene holds more than ``cap_share`` of the total weight.

    Overweight scenes are brought to exactly ``cap_share`` of the final total (a fixed point: scaling one scene down
    lowers the total, so a scene may need to join the capped ones on the next pass). When the capped scenes alone
    would need the whole weight, every scene gets an equal share instead (``n * cap_share >= 1`` by the caller)."""
    out = weights.astype(np.float64).copy()
    names = sorted(set(scenes))
    members = {s: np.array([i for i, x in enumerate(scenes) if x == s]) for s in names}
    totals = {s: float(out[members[s]].sum()) for s in names}
    capped: set[str] = set()
    for _ in range(len(names) + 1):
        free = sum(totals[s] for s in names if s not in capped)
        room = 1.0 - len(capped) * cap_share
        if free <= 0.0 or room <= 1e-12:
            target_total = None
        else:
            target_total = free / room
        if target_total is None:
            capped = set(names)
            break
        grown = {s for s in names if s not in capped and totals[s] > cap_share * target_total * (1 + 1e-9)}
        if not grown:
            break
        capped |= grown
    free = sum(totals[s] for s in names if s not in capped)
    room = 1.0 - len(capped) * cap_share
    if capped == set(names) or free <= 0.0 or room <= 1e-12:
        for s in names:  # every scene the same share
            if totals[s] > 0:
                out[members[s]] *= 1.0 / totals[s]
        return out
    final_total = free / room
    for s in capped:
        if totals[s] > 0:
            out[members[s]] *= cap_share * final_total / totals[s]
    return out


def clean_cloning_centroid(
    vectors: Sequence[np.ndarray | Sequence[float]],
    weights: Sequence[float] | None = None,
    *,
    scenes: Sequence[str] | None = None,
    penalties: Sequence[float] | None = None,
    outlier_cos: float = 0.45,
    max_scene_share: float = 0.35,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Robust clean cloning centroid (separate from season_voices recognition centroids).

    The voice a reference clip is scored against: one contaminated print (a radio scene, a mislabeled cluster) must not
    pull the choice. Steps: unit vectors; weights (default 1, ``exp(-2 * penalty)`` with ``penalties``); the medoid
    (highest weighted cosine to all); prints under ``outlier_cos`` to the medoid dropped; with ``scenes`` (episodes)
    spanning two or more, no scene holds more than ``max_scene_share`` of the weight (0.60 with only two scenes);
    the unit weighted mean of the rest.

    Returns ``(centroid, {"medoid", "kept", "dropped", "mean_cos", "sha1"})``: ``mean_cos`` is the mean cosine of the
    kept prints to the centroid, ``sha1`` a short digest of the rounded centroid (which voice a clip was chosen for).
    The medoid is chosen on scene-capped weights and without each print's similarity to itself, so one heavy print
    (a long foreign span, a big mislabeled cluster) cannot win it by its own weight; near ties go to the heavier print,
    then the lower index. Vectors with NaN / inf or a zero norm are left out (``medoid``, ``kept`` and ``dropped``
    count the remaining ones by their original index / number).

    Returns ``(centroid, {"medoid", "kept", "dropped", "mean_cos", "sha1"})``: ``mean_cos`` is the mean cosine of the
    kept prints to the centroid, ``sha1`` a short digest of the rounded centroid (which voice a clip was chosen for).
    Raises ``ValueError`` without vectors, without a valid non-zero vector, with ``max_scene_share`` outside (0, 1],
    or with ``weights`` / ``scenes`` / ``penalties`` of another length."""
    if len(vectors) == 0:
        raise ValueError("clean_cloning_centroid: no vectors")
    if not (math.isfinite(float(max_scene_share)) and 0.0 < float(max_scene_share) <= 1.0):
        raise ValueError(f"clean_cloning_centroid: max_scene_share {max_scene_share} not in (0, 1]")
    raw = np.stack([np.asarray(v, dtype=np.float64).reshape(-1) for v in vectors])
    n_all = len(raw)
    for label, seq in (("weights", weights), ("scenes", scenes), ("penalties", penalties)):
        if seq is not None and len(seq) != n_all:
            raise ValueError(f"clean_cloning_centroid: {len(seq)} {label} for {n_all} vectors")
    finite = np.isfinite(raw).all(axis=1)
    norms = np.linalg.norm(np.where(finite[:, None], raw, 0.0), axis=1)
    valid = np.flatnonzero(finite & (norms > 0))
    if valid.size == 0:
        raise ValueError("clean_cloning_centroid: no valid non-zero vectors")
    unit = raw[valid] / norms[valid][:, None]
    n = len(unit)

    def digest(c: np.ndarray) -> str:
        # + 0.0 turns -0.0 into +0.0, so the same voice always gets the same digest
        return hashlib.sha1((np.round(c, 5) + 0.0).astype(np.float32).tobytes()).hexdigest()[:12]

    if n == 1:
        centroid = unit[0]
        return centroid, {"medoid": int(valid[0]), "kept": 1, "dropped": int(n_all - 1), "mean_cos": 1.0,
                          "sha1": digest(centroid)}
    w = np.ones(n) if weights is None else np.asarray([float(weights[i]) for i in valid], dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0), w, 1e-6)
    if penalties is not None:
        pen_raw = [float(penalties[i]) for i in valid]
        pen = np.asarray([max(0.0, x) if math.isfinite(x) else 0.0 for x in pen_raw])
        w = w * np.exp(-CENTROID_PENALTY_DECAY * pen)
    valid_scenes = None if scenes is None else [str(scenes[i]) for i in valid]

    def capped(weights_now: np.ndarray, scene_names: Sequence[str] | None) -> np.ndarray:
        if scene_names is None:
            return weights_now
        n_scenes = len(set(scene_names))
        if n_scenes < 2:
            return weights_now
        cap_share = max_scene_share if n_scenes >= 3 else max(max_scene_share, 0.60)
        return _cap_scene_weights(weights_now, scene_names, cap_share)

    sims = unit @ unit.T
    w_medoid = capped(w, valid_scenes)
    scores = (sims - np.eye(n)) @ w_medoid  # without the diagonal: a print does not vote for itself
    best = float(scores.max())
    tied = np.flatnonzero(scores >= best - 1e-9)
    medoid = int(min(tied, key=lambda i: (-float(w_medoid[i]), int(i))))
    keep = np.flatnonzero(sims[:, medoid] >= outlier_cos)
    if medoid not in keep:
        keep = np.sort(np.append(keep, medoid))
    kept_w = capped(w[keep], None if valid_scenes is None else [valid_scenes[i] for i in keep])
    mean = (unit[keep] * kept_w[:, None]).sum(axis=0)
    norm = float(np.linalg.norm(mean))
    centroid = mean / norm if norm > 0 else unit[medoid]
    mean_cos = float(np.mean(unit[keep] @ centroid))
    return centroid, {"medoid": int(valid[medoid]), "kept": int(len(keep)), "dropped": int(n_all - len(keep)),
                      "mean_cos": round(mean_cos, 4), "sha1": digest(centroid)}


def _cue_profiles(acoustic_data: Mapping[str, Any]) -> Mapping[str, Any]:
    cues = acoustic_data.get("cues")
    return cues if isinstance(cues, Mapping) else {}


def span_acoustic_penalty(
    acoustic_data: Mapping[str, Any] | None,
    cues: Sequence[Mapping[str, Any]],
    start_s: float,
    end_s: float,
    *,
    speaker: str | Collection[str] | None = None,
) -> dict[str, Any]:
    """Aggregate pre-separation acoustic penalty over cues overlapping [start_s, end_s] (seconds).

    ``acoustic_data`` is a loaded ``acoustic.json`` (profiles keyed by the cue's ``index``, else its position);
    ``cues`` are the episode's records (``start`` / ``end`` in ms, as ``subs.en.json``). The radio, reverb and scream
    penalties are averaged over the overlapping cues (of ``speaker`` when given), weighted by overlap; ``flags`` is the
    union of active tags; ``hard_radio`` needs band-limited speech in at least half of that time and a strongest
    band-limited score of ``HARD_RADIO_SCORE``. Same shape as ``acoustic_penalty``; all zeros without data or cues."""
    out = _empty_penalty()
    if not acoustic_data:
        return out
    profiles = _cue_profiles(acoustic_data)
    if not profiles:
        return out
    ids = None if speaker is None else ({speaker} if isinstance(speaker, str) else set(speaker))
    total = 0.0
    sums = {"radio": 0.0, "reverb": 0.0, "scream": 0.0}
    radio_active_s = 0.0
    radio_max = 0.0
    flags: list[str] = []
    for pos, cue in enumerate(cues):
        if ids is not None and cue.get("speaker") not in ids:
            continue
        try:
            a, b = float(cue["start"]) / 1000.0, float(cue["end"]) / 1000.0
        except (KeyError, TypeError, ValueError):
            continue
        overlap = min(b, end_s) - max(a, start_s)
        if overlap <= 0:
            continue
        key = cue.get("index", pos)
        profile = profiles.get(str(key))
        if profile is None:  # keyed exactly as stt.acoustic.analyze_cues writes it: int(index) (5.0 -> "5"), else
            try:  # the position
                norm_key = int(key)
            except (TypeError, ValueError, OverflowError):
                norm_key = pos
            if str(norm_key) != str(key):
                profile = profiles.get(str(norm_key))
        if not profile:
            continue
        pen = acoustic_penalty(profile)
        total += overlap
        for k in sums:
            sums[k] += overlap * pen[k]
        flags += [f for f in pen["flags"] if f not in flags]
        radio = _tag_view(profile, "band_limited_radio")
        if radio is not None and radio[0] and radio[2] == "ok":
            radio_active_s += overlap
            radio_max = max(radio_max, radio[1])
    if total <= 0:
        return out
    for k, value in sums.items():
        out[k] = round(value / total, 4)
    out["total"] = round(out["radio"] + out["reverb"] + out["scream"], 4)
    out["flags"] = [t for t in PENALTY_TAGS if t in flags]
    out["hard_radio"] = bool(radio_active_s / total >= 0.5 and radio_max >= HARD_RADIO_SCORE)
    return out
