"""Per-line split of a mixed speaker cluster: each voice inside it gets its own clone, a known hero's voice or a donor.

A diarizer cluster sometimes holds several people ("camp voices", a host and a contestant, a student and a
harasser). ``stt.own_voice`` then makes no prompt ("mixed voices") and every line of the cluster is voiced by one
fallback voice; a cluster of unknown gender never even gets a try. With ``voiceover.engines.f5.own_voice.split_mixed``
(on in the shared ``stt_config.json``, off in the ``previous`` preset and when the key is absent) such a speaker is
split per line instead:

1. every line of the speaker is embedded (WeSpeaker ``resnet293-ft``, the clean word spans of the line, else the
   whole line when it has less than ``MIN_CUE_SPEECH_S`` of them);
2. the lines are grouped bottom-up (``agglomerate``: centroid linkage on duration-weighted centroids, merged while
   two groups are at least ``MERGE_COS`` alike, at most ``MAX_SUBCLUSTERS`` groups of real speech; a single short
   line far from everyone stays an outlier);
3. groups that are one voice heard through two channels (a studio and a field microphone) are merged back
   (``merge_by_inband``: ``stt.cluster_split.inband_cosine`` in the phone band above ``INBAND_SPLIT_MAX_COS``);
4. short or unsure lines follow a sure neighbour line within ``SMOOTH_GAP_S`` (``smooth_labels``), so a "Yeah!"
   inside one person's turn does not flip to another voice;
5. a group that sounds like a known lead of the episode (``reclaim_known_hero``: cosine, margin and gender) takes
   that lead's voice (``reassign``), never when the show keeps identities apart (``merge_identities: false``);
6. every other group with ``min_s`` of clean speech gets its own Russian sample (``own_voice/<sid>@<first ms>.*``,
   ``subcluster``); the rest ("tails": outliers, groups too short or whose clone failed) get no clone and are left to
   a per-line donor twin (``fallback: "donor"``) or the generic voice of their gender.

A speaker is split when it has no voice for that reason (``mixed_skipped``: the own voice failed as mixed;
``unknown_heterogeneous``: unknown gender and ``check_unknown`` found several voices) and at least two groups survive
the phone-band merge. A speaker that already HAS an own voice but dropped ``HIDDEN_DROPPED_S`` of another voice from
it (``hidden_built``) is split only when ``stt.cluster_split.should_split_cluster`` agrees (phone band plus a second,
independent signal): its main voice keeps the own clone and only the other voices get lines of their own. A
speaker of unknown gender that is ONE voice (``check_unknown``) simply gets its own voice like anybody else.

The result is a list of rows for ``cue_voices.f5.json`` (``stt.episode_vo``; read by ``stt.dub`` and the line
preview) and ``own_voice/split.json`` with what was decided and why. The pure functions take vectors and callables;
``EpisodeSplitter`` reads an episode folder.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from stt import own_voice
from stt.cluster_split import INBAND_SPLIT_MAX_COS, inband_cosine, should_split_cluster
from stt.own_voice import RATE, Span
from utils.atomic_io import write_text_atomic

log = logging.getLogger(__name__)

SPLIT_VERSION = "v1"  # dub_policy_key tag (``|split=v1``): bump when the split's decisions change
MERGE_COS = 0.52  # two groups of lines this alike (centroid cosine) are one voice
MAX_SUBCLUSTERS = 5  # at most this many voices of real speech inside one cluster
MIN_MAJOR_S = 0.5  # a group with less clean speech is an outlier (a tail)
MIN_SINGLETON_S = 1.0  # ... and so is a single line under this
MIN_INBAND_S = 1.0  # each group needs this much audio for the phone-band comparison
MAX_INBAND_CLIPS = 24  # the longest clips of a group that are compared in the phone band
MIN_CUE_SPEECH_S = 0.3  # a line with less clean word speech is embedded as a whole
SHORT_CUE_S = 1.0  # shorter lines follow a sure neighbour ...
LOW_MARGIN = 0.08  # ... and so do lines this close to two voices
SMOOTH_GAP_S = 8.0  # ... within this gap
SMOOTH_MIN_OUTLIER_COS = 0.40  # a printed outlier (>= short_s) joins a neighbour only if it actually sounds like them
RECLAIM_MIN_COS = 0.72  # a group is a known lead from this cosine ...
RECLAIM_MIN_MARGIN = 0.08  # ... clearly ahead of the next lead
GENDER_CONFIDENT = 0.80  # p_female >= this: female, <= 1 - this: male (a group or a line)
CONFLICT_P = 0.90  # an unknown speaker with clean lines of both genders this sure holds two people
HIDDEN_DROPPED_S = 3.0  # an own voice that dropped this much of another voice may hide a second person
DROPPED_SHARE_MIN_S = 1.0  # an unknown speaker who dropped this much of another voice ...
DROPPED_SHARE = 0.25  # ... and this share of their speech holds two people
PAIR_DISTINCT_COS = 0.55  # 2-3 spans of an unknown speaker: two this unlike are two voices (if the phone band agrees)
HERO_MIN_S = 2.0  # a lead's print from the episode needs this much clean speech, else their clip is embedded
MAX_HERO_SPANS = 24  # the longest spans of a lead that make their print
MIN_SUBCLUSTER_MANNER_SIM = 0.30  # reject collapsed / noisy X-Voice subcluster samples -> studio donor tails
BAD_SUBCLUSTER_DEGRADED = frozenset({"high_cer", "too_long"})  # degraded_reasons that sound robotic / hallucinated
SPLIT_REPORT = "split.json"  # own_voice/split.json: what the split decided, per speaker

TRIGGER_MIXED = "mixed_skipped"
TRIGGER_UNKNOWN = "unknown_heterogeneous"
TRIGGER_HIDDEN = "hidden_built"

Embed = Callable[[np.ndarray], np.ndarray]  # 16 kHz mono audio -> a voice print
Inband = Callable[[Sequence[int], Sequence[int]], "float | None"]  # two groups of lines -> phone-band cosine


def split_enabled(own_settings: Mapping[str, Any] | None) -> bool:
    """Whether ``voiceover.engines.f5.own_voice`` asks for the per-line split (``split_mixed``; also needs
    ``enabled``: the parts are cloned like own voices)."""
    settings = own_settings or {}
    return bool(settings.get("enabled")) and bool(settings.get("split_mixed", False))


# ---------------------------------------------------------------------------------------------------------------------
# small helpers


def unit(vector: Any) -> np.ndarray | None:
    """``vector`` scaled to length 1 (float64), None for an empty, broken or zero one."""
    v = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(v)) if v.size and np.all(np.isfinite(v)) else 0.0
    return v / norm if norm > 1e-9 else None


def weighted_centroid(vectors: np.ndarray, weights: np.ndarray, members: Sequence[int]) -> np.ndarray | None:
    """The unit duration-weighted mean of the unit ``vectors`` of ``members``."""
    if not len(members):
        return None
    idx = np.asarray(members, dtype=int)
    return unit((vectors[idx] * np.maximum(weights[idx], 1e-3)[:, None]).sum(0))


def confident_gender(p_female: float | None, threshold: float = GENDER_CONFIDENT) -> str | None:
    """``"female"`` / ``"male"`` for a sure ``p_female``, else None."""
    if p_female is None or not np.isfinite(p_female):
        return None
    return "female" if p_female >= threshold else "male" if p_female <= 1.0 - threshold else None


def median_p(values: Sequence[float | None]) -> float | None:
    """The median of the known values, None without any."""
    known = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.median(known)) if known else None


def _compatible(cue_gender: str | None, group_gender: str | None) -> bool:
    return cue_gender is None or group_gender is None or cue_gender == group_gender


def _pad(piece: np.ndarray, seconds: float = own_voice.MIN_EMBED_S) -> np.ndarray:
    """A piece shorter than ``seconds`` repeated up to it (as ``own_voice.embed_spans`` does)."""
    need = int(seconds * RATE)
    piece = np.asarray(piece, dtype=np.float32)
    if 0 < len(piece) < need:
        piece = np.tile(piece, int(np.ceil(need / len(piece))))[:need]
    return piece


# ---------------------------------------------------------------------------------------------------------------------
# lines


@dataclass
class CueSample:
    """One line of the speaker: its media times, the key of its row in ``cue_voices`` (``(start_ms, end_ms)`` of
    ``subs.ru.json``), the clean spans it was embedded from and the print (None: nothing usable)."""
    index: int
    start: float
    end: float
    key: tuple[int, int]
    spans: list[Span] = field(default_factory=list)
    vector: np.ndarray | None = None
    weight: float = 0.0
    p_female: float | None = None
    plain: bool = True  # not overlapping, filled or on-screen (``own_voice.is_plain_cue``)
    distorted: bool = False  # radio / phone band, a shout or cry, strong echo (``line_gender.cue_distortion_flags``)

    @property
    def clean(self) -> bool:
        """A line whose gender may count for its group: plain and not distorted."""
        return self.plain and not self.distorted

    @property
    def duration(self) -> float:
        return self.end - self.start


# ---------------------------------------------------------------------------------------------------------------------
# step 2: bounded agglomerative clustering


def _has_gender_conflict(probs: Sequence[float | None], conflict_p: float = CONFLICT_P) -> bool:
    """Whether ``probs`` hold both confident female (>= conflict_p) and confident male (<= 1 - conflict_p) lines."""
    clean = [float(p) for p in probs if p is not None and np.isfinite(p)]
    return any(p >= conflict_p for p in clean) and any(p <= 1.0 - conflict_p for p in clean)


def agglomerate(vectors: np.ndarray, weights: np.ndarray, *, merge_cos: float = MERGE_COS,
                max_clusters: int = MAX_SUBCLUSTERS, min_major_s: float = MIN_MAJOR_S,
                min_singleton_s: float = MIN_SINGLETON_S,
                p_female: Sequence[float | None] | None = None,
                conflict_p: float = CONFLICT_P) -> tuple[list[list[int]], list[int]]:
    """``(groups, outliers)`` of the rows of ``vectors`` (unit prints, one per line; ``weights``: seconds).

    Every line starts as its own group; the two groups with the most alike duration-weighted centroids are merged
    while their cosine is at least ``merge_cos`` and merging them does not combine confident opposite-gender lines
    (when ``p_female`` is given). A group of less than ``min_major_s`` seconds, or a single line under
    ``min_singleton_s``, is an outlier. When more than ``max_clusters`` pure groups remain, only the ``max_clusters``
    largest by speech duration are kept and the smaller ones become outliers (tails): unrelated voices below
    ``merge_cos`` are never force-merged, which would poison ``own_voice`` with a mixed cluster. Groups are sorted by
    their first row, rows inside a group ascending."""
    n = len(vectors)
    if n == 0:
        return [], []
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-3)
    probs = list(p_female) if p_female is not None else [None] * n
    groups: list[list[int]] = [[i] for i in range(n)]

    def centres(items: list[list[int]]) -> np.ndarray:
        return np.stack([weighted_centroid(vectors, w, g) for g in items])  # type: ignore[misc]

    def closest(items: list[list[int]]) -> tuple[float, int, int]:
        sims = centres(items) @ centres(items).T
        np.fill_diagonal(sims, -np.inf)
        if p_female is not None:
            has_f = [any(probs[i] is not None and float(probs[i]) >= conflict_p for i in g) for g in items]
            has_m = [any(probs[i] is not None and float(probs[i]) <= 1.0 - conflict_p for i in g) for g in items]
            for a in range(len(items)):
                for b in range(a + 1, len(items)):
                    if (has_f[a] or has_f[b]) and (has_m[a] or has_m[b]):
                        sims[a, b] = sims[b, a] = -np.inf
        a, b = np.unravel_index(int(np.argmax(sims)), sims.shape)
        return float(sims[a, b]), int(min(a, b)), int(max(a, b))

    while len(groups) > 1:
        cos, a, b = closest(groups)
        if cos < merge_cos:
            break
        groups[a] = sorted(groups[a] + groups.pop(b))

    def major(group: list[int]) -> bool:
        seconds = float(w[group].sum())
        return seconds >= min_major_s and (len(group) >= 2 or seconds >= min_singleton_s)

    majors = [g for g in groups if major(g)]
    outliers = sorted(i for g in groups if not major(g) for i in g)
    limit = max(1, max_clusters)
    if len(majors) > limit:
        ranked = sorted(majors, key=lambda g: (-float(w[g].sum()), g[0]))
        majors = ranked[:limit]
        outliers = sorted(outliers + [i for g in ranked[limit:] for i in g])
    return sorted(majors, key=lambda g: g[0]), outliers


# ---------------------------------------------------------------------------------------------------------------------
# step 3: one voice through two channels


def merge_by_inband(groups: list[list[int]], weights: Sequence[float], inband: Inband, *,
                    max_cos: float = INBAND_SPLIT_MAX_COS,
                    min_s: float = MIN_INBAND_S,
                    p_female: Sequence[float | None] | None = None,
                    conflict_p: float = CONFLICT_P) -> tuple[list[list[int]], list[dict[str, Any]]]:
    """``groups`` with every pair that is one voice in the phone band merged: the pair with the highest
    ``inband(a, b)`` above ``max_cos`` is merged and the rest compared again, until no pair is above it. Groups with
    less than ``min_s`` seconds (``weights`` per member) or with confident opposite-gender lines (when ``p_female`` is
    given) are never merged. Returns the groups and the cosines seen (``{"a", "b", "inband_cos", "merged"}``, groups
    named by their first member)."""
    out = [sorted(g) for g in groups]
    seen: dict[tuple[tuple[int, ...], tuple[int, ...]], float | None] = {}
    log_rows: list[dict[str, Any]] = []

    def seconds(group: list[int]) -> float:
        return float(sum(weights[i] for i in group))

    while len(out) > 1:
        best: tuple[float, int, int] | None = None
        for a in range(len(out)):
            for b in range(a + 1, len(out)):
                if seconds(out[a]) < min_s or seconds(out[b]) < min_s:
                    continue
                if p_female is not None and _has_gender_conflict([p_female[i] for i in out[a] + out[b]], conflict_p):
                    continue
                pair = (tuple(out[a]), tuple(out[b]))
                if pair not in seen:
                    seen[pair] = inband(out[a], out[b])
                    log_rows.append({"a": out[a][0], "b": out[b][0], "inband_cos": _round(seen[pair]),
                                     "merged": False})
                cos = seen[pair]
                if cos is not None and cos > max_cos and (best is None or cos > best[0]):
                    best = (cos, a, b)
        if best is None:
            break
        _, a, b = best
        for row in reversed(log_rows):  # the latest comparison of this pair is the one that merged it
            if row["a"] == out[a][0] and row["b"] == out[b][0] and not row["merged"]:
                row["merged"] = True
                break
        out[a] = sorted(out[a] + out.pop(b))
    return sorted(out, key=lambda g: g[0]), log_rows


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None or not np.isfinite(value) else round(float(value), digits)


# ---------------------------------------------------------------------------------------------------------------------
# step 4: hysteresis in time


def smooth_labels(samples: Sequence[CueSample], labels: Sequence[int], centroids: Sequence[np.ndarray],
                  group_genders: Sequence[str | None], *, short_s: float = SHORT_CUE_S,
                  low_margin: float = LOW_MARGIN, gap_s: float = SMOOTH_GAP_S,
                  gender_threshold: float = GENDER_CONFIDENT,
                  min_outlier_cos: float = SMOOTH_MIN_OUTLIER_COS) -> list[int]:
    """Labels (group index per line, -1: none) after the unsure lines followed their sure neighbours.

    A line is sure when it has a group, a print, lasts ``short_s`` or more and its best group is ``low_margin``
    ahead of the second. Any other line looks for the nearest sure line before and after it within ``gap_s``
    (sure lines only; unsure ones in between are passed over) whose group's gender does not contradict the line's
    own sure gender. When its own group is among them it stays; else it takes the group of the neighbour its print
    is nearer to (the nearer one in time without a print), EXCEPT a printed outlier lasting ``short_s`` or more
    (e.g. a distinct extra speaker dropped by ``max_clusters``) only joins a neighbour whose centroid cosine is at
    least ``min_outlier_cos``. Without such a neighbour it keeps its label (an outlier stays -1)."""
    n = len(samples)
    order = sorted(range(n), key=lambda i: (samples[i].start, samples[i].end))
    cosines: list[list[float] | None] = []
    for sample in samples:
        if sample.vector is None or not centroids:
            cosines.append(None)
        else:
            cosines.append([float(sample.vector @ c) for c in centroids])

    def sure(i: int) -> bool:
        cos = cosines[i]
        if labels[i] < 0 or cos is None or samples[i].duration < short_s:
            return False
        ranked = sorted(cos, reverse=True)
        return len(ranked) < 2 or ranked[0] - ranked[1] >= low_margin

    certain = [sure(i) for i in range(n)]
    out = list(labels)
    for pos, i in enumerate(order):
        if certain[i]:
            continue
        mine = confident_gender(samples[i].p_female, gender_threshold)
        near: list[tuple[float, int]] = []  # (gap, neighbour)
        for step in (-1, 1):
            k = pos + step
            while 0 <= k < n:
                j = order[k]
                gap = samples[i].start - samples[j].end if step < 0 else samples[j].start - samples[i].end
                if gap > gap_s:
                    break
                if certain[j]:
                    if _compatible(mine, group_genders[labels[j]]):
                        near.append((max(gap, 0.0), j))
                    break
                k += step
        if not near or labels[i] in {labels[j] for _, j in near}:
            continue
        cos = cosines[i]
        if cos is not None and len(near) > 1:
            pick = max(near, key=lambda item: cos[labels[item[1]]])[1]
        else:
            pick = min(near)[1]
        target = labels[pick]
        if labels[i] < 0 and cos is not None and samples[i].duration >= short_s and cos[target] < min_outlier_cos:
            continue
        out[i] = target
    return out


# ---------------------------------------------------------------------------------------------------------------------
# step C: a known lead


@dataclass
class KnownVoice:
    """A lead of the episode with a real voice (season bank or own clone): their print in the same space.
    ``speaker``: the lead's speaker id in this episode (``hero_speaker`` of a ``reassign`` row); ``source_id``: the
    person behind the voice (one person may be two speaker ids of the episode)."""
    speaker: str
    voice: str
    gender: str | None
    vector: np.ndarray
    source_id: str


def reclaim_known_hero(vector: np.ndarray | None, p_female: float | None, known: Sequence[KnownVoice], *,
                       enabled: bool = True, min_cos: float = RECLAIM_MIN_COS, min_margin: float = RECLAIM_MIN_MARGIN,
                       gender_threshold: float = GENDER_CONFIDENT) -> tuple[KnownVoice | None, dict[str, Any]]:
    """The known lead a group of lines is, or None, and what was measured.

    Strict: the best lead's cosine at least ``min_cos``, ``min_margin`` ahead of the next lead (each person counted
    once: the leads are grouped by ``source_id``, else voice, at their best cosine, so one person under two speaker
    ids of the episode does not block themselves), and the group's gender sure (``p_female`` of its clean lines) and
    the lead's. Without sure gender evidence nothing is reclaimed. Off (``enabled`` False) for shows that keep
    identities apart (``merge_identities: false``): there a voice like a lead's may still be somebody else. Prints of
    another size are not compared."""
    info: dict[str, Any] = {"enabled": enabled}
    if not enabled or vector is None:
        return None, info
    best_of: dict[str, tuple[float, KnownVoice]] = {}
    for k in known:
        if k.vector.shape != vector.shape:
            continue
        cos, person = float(vector @ k.vector), str(k.source_id or k.voice)
        if person not in best_of or cos > best_of[person][0]:
            best_of[person] = (cos, k)
    scored = sorted(best_of.values(), key=lambda item: -item[0])
    if not scored:
        return None, {**info, "reason": "no known voice"}
    best_cos, best = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0
    info.update(best=best.speaker, cos=_round(best_cos), margin=_round(best_cos - second))
    if best_cos < min_cos:
        return None, {**info, "reason": "not like any lead"}
    if best_cos - second < min_margin:
        return None, {**info, "reason": "two leads alike"}
    gender = confident_gender(p_female, gender_threshold)
    if gender is None:
        return None, {**info, "reason": "no clean gender evidence"}
    if best.gender != gender:
        return None, {**info, "reason": f"gender {gender} is not the lead's {best.gender}"}
    return best, {**info, "reason": "reclaimed"}


# ---------------------------------------------------------------------------------------------------------------------
# unknown gender: one voice or several


@dataclass
class UnknownVerdict:
    """What ``check_unknown`` found about a speaker of unknown gender."""
    state: str  # "homogeneous" (one voice: own voice as usual), "heterogeneous" (split), "insufficient" (neither)
    gender: str | None  # the sure gender of the speaker's lines, for the meta and the fallback (never saved)
    reason: str


def check_unknown(selection: own_voice.Selection, *, dropped_voice_s: float, p_values: Sequence[float | None],
                  mixed_with: Sequence[str] = (), mixed_confirmed: bool | None = None, total_speech_s: float = 0.0,
                  distinct_spans: bool = False, doubt: str = "", hidden_dropped_s: float = HIDDEN_DROPPED_S,
                  conflict_p: float = CONFLICT_P, dropped_min_s: float = DROPPED_SHARE_MIN_S,
                  dropped_share: float = DROPPED_SHARE) -> UnknownVerdict:
    """Whether a speaker of unknown gender is one voice (``selection``: ``own_voice.select_spans`` over their spans).

    Several voices: clean lines sure of both genders (``conflict_p``; ``p_values`` of plain, undistorted lines only),
    ``select_spans`` saw mixed voices or spans that do not agree, ``hidden_dropped_s`` or more of the speech dropped as
    another voice (or ``dropped_min_s`` that is ``dropped_share`` of ``total_speech_s``), two of only 2-3 spans
    clearly unlike (``distinct_spans``: ``select_spans`` cannot see two equal voices there), or a ``mixed_with`` of the
    naming LLM confirmed in the phone band (``mixed_confirmed``). One voice: a prompt was selected and none of that.
    Anything else is ``insufficient`` (the speaker stays as before): too little speech, a ``doubt`` the caller could
    not settle, or a ``mixed_with`` whose phone-band check could not run (``mixed_confirmed`` None)."""
    known = [float(p) for p in p_values if p is not None and np.isfinite(p)]
    gender = confident_gender(median_p(known))
    if any(p >= conflict_p for p in known) and any(p <= 1.0 - conflict_p for p in known):
        return UnknownVerdict("heterogeneous", None, "clean lines of both genders")
    reason = str(selection.reason or "")
    if "mixed" in reason or "do not agree" in reason:
        return UnknownVerdict("heterogeneous", gender, reason)
    if dropped_voice_s >= hidden_dropped_s:
        return UnknownVerdict("heterogeneous", gender, f"{dropped_voice_s:.1f} s of another voice")
    if dropped_voice_s >= dropped_min_s and total_speech_s > 0 and dropped_voice_s / total_speech_s >= dropped_share:
        return UnknownVerdict("heterogeneous", gender, f"{dropped_voice_s:.1f} of {total_speech_s:.1f} s of speech "
                                                       "is another voice")
    if distinct_spans:
        return UnknownVerdict("heterogeneous", gender, "two unlike voices in a few spans")
    if mixed_with and mixed_confirmed:
        return UnknownVerdict("heterogeneous", gender, "mixed_with confirmed in the phone band")
    if selection.reason:
        return UnknownVerdict("insufficient", gender, reason)
    if doubt:
        return UnknownVerdict("insufficient", gender, doubt)
    if mixed_with and mixed_confirmed is None:
        return UnknownVerdict("insufficient", gender, "mixed_with not checked: too few spans")
    return UnknownVerdict("homogeneous", gender, "one voice")


# ---------------------------------------------------------------------------------------------------------------------
# steps 2-4 and the decision for one speaker


@dataclass
class SubCluster:
    """One voice inside a split speaker: its lines (positions in the speaker's samples) and print."""
    members: list[int]
    vector: np.ndarray | None
    seconds: float
    p_female: float | None
    gender: str | None


@dataclass
class SpeakerSplit:
    """The split of one speaker: accepted or not, its voices and every line's voice (-1: a tail)."""
    speaker: str
    trigger: str
    accepted: bool
    reason: str
    groups: list[SubCluster] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    keeper: int | None = None  # ``hidden_built``: the group that keeps the speaker's own voice
    telemetry: dict[str, Any] = field(default_factory=dict)


def _subclusters(samples: Sequence[CueSample], labels: Sequence[int], count: int) -> list[SubCluster]:
    out: list[SubCluster] = []
    for g in range(count):
        members = [i for i, label in enumerate(labels) if label == g]
        printed = [i for i in members if samples[i].vector is not None]
        vector = None
        if printed:
            vector = unit(sum(samples[i].vector * max(samples[i].weight, 1e-3) for i in printed))  # type: ignore[misc]
        p = median_p([samples[i].p_female for i in members if samples[i].clean])  # shouts / radio never count
        out.append(SubCluster(members, vector, float(sum(samples[i].weight for i in members)), p,
                              confident_gender(p)))
    return out


def _overlap_s(sample: CueSample, ranges: Sequence[Span]) -> float:
    return float(sum(max(0.0, min(sample.end, b) - max(sample.start, a)) for a, b in ranges))


def split_speaker(speaker: str, samples: Sequence[CueSample], *, trigger: str, inband: Inband,
                  own_ranges: Sequence[Span] = (), mixed_with: Sequence[str] = (),
                  known: Sequence[KnownVoice] = (), merge_cos: float = MERGE_COS,
                  max_clusters: int = MAX_SUBCLUSTERS) -> SpeakerSplit:
    """Split one speaker's lines into voices (steps 2-4) and decide whether the split is taken.

    ``mixed_skipped`` / ``unknown_heterogeneous``: the speaker has no voice anyway, so two or more voices after the
    phone-band merge are enough. ``hidden_built``: the group most of the own prompt was cut from (``own_ranges``)
    keeps that voice, and the rest is split off only when ``should_split_cluster`` agrees (phone-band cosine of the
    main voice against the rest plus a second signal: opposite clean genders, the LLM's ``mixed_with``, or a known
    lead matching one side). ``telemetry`` holds the cosines, the merges and the signals either way."""
    printed = [i for i, s in enumerate(samples) if s.vector is not None]
    result = SpeakerSplit(speaker, trigger, False, "", labels=[-1] * len(samples))
    result.telemetry = {"lines": len(samples), "printed_lines": len(printed),
                        "speech_s": round(float(sum(s.weight for s in samples)), 2)}
    if len(printed) < 2:
        result.reason = "too few lines with a voice print"
        return result
    vectors = np.stack([samples[i].vector for i in printed])  # type: ignore[misc]
    weights = np.array([samples[i].weight for i in printed], dtype=np.float64)
    clean_p = [samples[i].p_female if samples[i].clean else None for i in printed]
    groups, outliers = agglomerate(vectors, weights, merge_cos=merge_cos, max_clusters=max_clusters, p_female=clean_p)
    groups = [[printed[i] for i in g] for g in groups]
    result.telemetry.update(agglomerative=len(groups), outlier_lines=len(outliers))
    all_weights = [s.weight for s in samples]
    all_clean_p = [s.p_female if s.clean else None for s in samples]
    groups, merges = merge_by_inband(groups, all_weights, inband, p_female=all_clean_p)
    result.telemetry["inband"] = merges
    labels = [-1] * len(samples)
    for g, members in enumerate(groups):
        for i in members:
            labels[i] = g
    first = _subclusters(samples, labels, len(groups))
    centroids = [c.vector for c in first if c.vector is not None]
    if len(centroids) == len(first):
        labels = smooth_labels(samples, labels, centroids, [c.gender for c in first])
    groups_now = _subclusters(samples, labels, len(groups))
    keep = [g for g, c in enumerate(groups_now) if c.members]
    remap = {old: new for new, old in enumerate(keep)}
    result.labels = [remap.get(label, -1) for label in labels]
    result.groups = [groups_now[g] for g in keep]
    result.telemetry["groups"] = [{"lines": len(c.members), "speech_s": round(c.seconds, 2),
                                   "p_female": _round(c.p_female)} for c in result.groups]
    if len(result.groups) < 2:
        result.reason = "one voice after the phone-band merge"
        return result

    def best_known(vector: np.ndarray | None) -> tuple[str, float] | None:
        if vector is None:
            return None
        scored = [(k.source_id, float(vector @ k.vector)) for k in known if k.vector.shape == vector.shape]
        return max(scored, key=lambda item: item[1]) if scored else ("", 0.0)

    def decide(side_a: SubCluster, side_b: SubCluster) -> dict[str, Any]:
        decision = should_split_cluster(
            inband_cos=inband(side_a.members, side_b.members), sub_durations_s=(side_a.seconds, side_b.seconds),
            clean_gender_probs=(side_a.p_female, side_b.p_female), llm_mixed_with=list(mixed_with) or None,
            known_matches=(best_known(side_a.vector), best_known(side_b.vector)))
        return {"split": decision.split, "inband_cos": _round(decision.inband_cos),
                "signals": list(decision.signals), "reason": decision.reason}

    if trigger == TRIGGER_HIDDEN:
        return _confirm_hidden(result, samples, own_ranges, decide)
    main = max(range(len(result.groups)), key=lambda g: result.groups[g].seconds)
    rest = {i for g, c in enumerate(result.groups) if g != main for i in c.members}
    side_b = _subclusters(samples, [0 if i in rest else -1 for i in range(len(samples))], 1)[0]
    result.telemetry["decision"] = decide(result.groups[main], side_b)  # recorded only: no voice to keep here
    result.accepted, result.reason = True, f"{len(result.groups)} voices after the phone-band merge"
    return result


def _confirm_hidden(result: SpeakerSplit, samples: Sequence[CueSample], own_ranges: Sequence[Span],
                    decide: Callable[[SubCluster, SubCluster], dict[str, Any]]) -> SpeakerSplit:
    """``hidden_built``: the group most of the own prompt was cut from (``own_ranges``) is the keeper, and every
    other group is confirmed on its own against it (``decide``: ``should_split_cluster``, phone band plus a second
    signal), so a small third group cannot dilute a clear second voice. Unconfirmed groups and the lines of no group
    (noise, overlaps, fills, short lines) stay with the keeper, which keeps its own clone. No confirmed group: the
    speaker is not split."""
    groups = result.groups
    keeper = max(range(len(groups)), key=lambda g: (
        sum(_overlap_s(samples[i], own_ranges) for i in groups[g].members), groups[g].seconds))
    decisions: list[dict[str, Any]] = []
    confirmed: list[int] = []
    for g in range(len(groups)):
        if g == keeper:
            continue
        decision = decide(groups[keeper], groups[g])
        if (decision["split"] and len(groups[g].members) < 2
                and set(decision.get("signals") or ()) <= {"llm_mixed_with"}):
            decision = {**decision, "split": False, "reason": "single line needs non-LLM signal"}
        decisions.append({"lines": len(groups[g].members), "speech_s": round(groups[g].seconds, 2), **decision})
        if decision["split"]:
            confirmed.append(g)
    chosen = next((d for d in decisions if d["split"]), decisions[0])
    result.telemetry["decision"] = {k: chosen[k] for k in ("split", "inband_cos", "signals", "reason")}
    result.telemetry["decisions"] = decisions
    if not confirmed:
        result.reason = str(chosen["reason"])
        return result
    order = {g: n for n, g in enumerate([keeper, *confirmed])}
    labels = [order.get(label, 0) for label in result.labels]  # the keeper (0) takes the rest and the strays
    result.labels = labels
    result.groups = _subclusters(samples, labels, len(order))
    result.keeper = 0
    result.telemetry["kept_groups"] = [{"lines": len(c.members), "speech_s": round(c.seconds, 2),
                                        "p_female": _round(c.p_female)} for c in result.groups]
    result.accepted = True
    result.reason = "; ".join(str(d["reason"]) for d in decisions if d["split"])
    return result


# ---------------------------------------------------------------------------------------------------------------------
# the episode


@dataclass
class SplitOutcome:
    """What the split gives the voice-over: ``rows`` (``subcluster`` / ``reassign`` rows of ``cue_voices``),
    ``tails`` (``{line key: {"speaker", "gender", "reason"}}``: lines on no voice of their own), ``handled`` (the
    speakers whose lines the rows voice: they need no speaker-level donor) and ``summary`` (per speaker, for the
    meta)."""
    rows: list[dict[str, Any]] = field(default_factory=list)
    tails: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    handled: set[str] = field(default_factory=set)
    summary: dict[str, dict[str, Any]] = field(default_factory=dict)

    def tail_rows(self, matched: Collection[tuple[int, int]] = ()) -> list[dict[str, Any]]:
        """``tail`` rows of the tails without a donor twin (``matched``: keys that got one)."""
        return [{"start": key[0], "end": key[1], "voice": None, "kind": "tail", "source_id": info["speaker"],
                 "gender": info["gender"], "speaker": info["speaker"], "reason": info["reason"]}
                for key, info in sorted(self.tails.items()) if key not in matched]


BuildVoices = Callable[..., dict[str, Path]]  # own_voice.build_subcluster_voices


class EpisodeSplitter:
    """The per-line split of an episode folder (``stt.run`` output): reads ``words.json``, ``subs.en.json``,
    ``subs.ru.json`` (with ``corrections.json`` applied, as ``stt.dub`` reads it), ``speakers.json``, ``audio.wav``,
    ``acoustic.json`` and ``line_gender.json`` once, embeds with one ``resnet293-ft`` model (``embedder`` given or
    loaded on first use), scores the gender of lines ``line_gender.json`` has no score for with the gender head of
    those prints (``gender_scorer`` given or ``stt.voice_audit.load_gender_scorer`` on first use) and builds the
    parts' own voices with ``build_voices`` (default ``own_voice.build_subcluster_voices``). A model that failed to
    load is not tried again. ``close`` lets the models and the audio go before the next GPU step."""

    def __init__(self, episode_dir: Path, config: Mapping[str, Any], *, merge_identities: bool = True,
                 device: str = "cuda", source_lang: str = "en", embedder: Any = None,
                 build_voices: BuildVoices | None = None, gender_scorer: Any = None) -> None:
        self.dir = Path(episode_dir)
        self.config = dict(config)
        self.merge_identities = bool(merge_identities)
        self.device = device
        self.source_lang = source_lang
        self._embedder = embedder
        self._embedder_error: str | None = None
        self._gender_scorer = gender_scorer
        self._scorer_error: str | None = None
        self._build = build_voices
        self.words: list[dict[str, Any]] = self._json("words.json", [])
        self.cues: list[dict[str, Any]] = self._json("subs.en.json", [])
        self.ru_keys = self._ru_keys()
        self.cards = {str(c.get("id")): c for c in self._json("speakers.json", []) if isinstance(c, dict)}
        self.p_female = self._line_p_female()
        self._audio: np.ndarray | None = None
        self._offset = 0.0
        self._acoustic: Any = False  # not read yet
        self._samples: dict[str, list[CueSample]] = {}
        self._print_cache: dict[bytes, np.ndarray] = {}

    def close(self) -> None:
        """Let the voice-print model, the gender head, the audio and the prints go (and give the GPU memory back):
        called before the next GPU step of the episode. The splitter is not used afterwards."""
        from stt.voice_profile import free_gpu_memory

        self._embedder = None
        self._gender_scorer = None
        self._audio = None
        self._print_cache.clear()
        self._samples.clear()
        free_gpu_memory()

    # -- inputs

    def _json(self, name: str, default: Any) -> Any:
        path = self.dir / name
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default
        except (OSError, ValueError) as error:
            log.warning("voice split: %s unreadable (%s)", path, error)
            return default

    def _ru_keys(self) -> dict[int, tuple[int, int]]:
        """``{line number: (start_ms, end_ms)}`` of the translated lines as ``stt.dub`` keys them: ``subs.ru.json``
        with ``corrections.json`` applied (a line retimed by hand keeps its row), else the file as it is. The audio of
        a line is still cut at its ``subs.en.json`` times."""
        from stt.dub import cue_key, load_records

        rows: Any = None
        if (self.dir / "subs.ru.json").is_file():
            try:
                rows = load_records(self.dir)[0]
            except Exception as error:  # noqa: BLE001 - a broken corrections.json: the lines as saved
                log.warning("voice split: corrections of %s not applied (%s: %s)", self.dir, type(error).__name__,
                            error)
                rows = self._json("subs.ru.json", [])
        out: dict[int, tuple[int, int]] = {}
        for row in rows if isinstance(rows, list) else []:
            try:
                out[int(row["index"])] = cue_key(row)
            except (KeyError, TypeError, ValueError):
                continue
        return out

    def _line_p_female(self) -> dict[int, float]:
        """p(female) per line index: ``line_gender.json`` (when made for these cues) and the lines' own
        ``gender_by_voice``."""
        from stt.acoustic import cues_fingerprint

        out: dict[int, float] = {}
        data = self._json("line_gender.json", {})
        if isinstance(data, dict) and data.get("cues_sha1") == cues_fingerprint(self.cues):
            for key, value in (data.get("p_female") or {}).items():
                try:
                    out[int(key)] = float(value)
                except (TypeError, ValueError):
                    continue
        for cue in self.cues:
            heard = cue.get("gender_by_voice")
            if isinstance(heard, dict) and heard.get("p_female") is not None and "index" in cue:
                out.setdefault(int(cue["index"]), float(heard["p_female"]))
        return out

    @property
    def embedder(self) -> Any:
        """The ``resnet293-ft`` voice-print model, loaded on first use; a load that failed raises again without
        trying (every speaker would retry it otherwise)."""
        if self._embedder is None:
            if self._embedder_error is not None:
                raise RuntimeError(f"voice-print model not loaded: {self._embedder_error}")
            from stt.refine_speakers import make_embedder

            try:
                self._embedder = make_embedder("resnet293-ft", self.device)
            except Exception as error:
                self._embedder_error = f"{type(error).__name__}: {error}"
                raise
        return self._embedder

    @property
    def gender_scorer(self) -> Any:
        """The gender head of the prints (``stt.voice_audit.load_gender_scorer``), None when it cannot be loaded
        (tried once)."""
        if self._gender_scorer is None and self._scorer_error is None:
            from stt.voice_audit import load_gender_scorer

            try:
                self._gender_scorer = load_gender_scorer()
            except Exception as error:  # noqa: BLE001 - lines without a score keep none
                self._scorer_error = f"{type(error).__name__}: {error}"
                log.warning("voice split: no gender classifier (%s): lines without line_gender.json keep no gender",
                            self._scorer_error)
        return self._gender_scorer

    def _score_vector_p_female(self, vector: np.ndarray | None) -> float | None:
        """p(female) of a line's print by the gender head, None without a scorer, for a print of another size (a
        stand-in model) or an invalid answer."""
        u = unit(vector) if vector is not None else None
        scorer = self.gender_scorer if u is not None else None
        if scorer is None or u is None:
            return None
        weights = getattr(scorer, "weights", None)
        if weights is not None and u.shape[-1] != np.asarray(weights).reshape(-1).shape[0]:
            return None
        from stt.voice_audit import safe_p_female

        try:
            p = safe_p_female(scorer, u[None, :])[0]
        except Exception as error:  # noqa: BLE001 - a broken scorer only loses the score
            log.warning("voice split: gender score failed (%s: %s)", type(error).__name__, error)
            return None
        return float(p) if p is not None and np.isfinite(p) and 0.0 <= p <= 1.0 else None

    @property
    def embedder_failed(self) -> bool:
        """Whether loading the voice-print model failed (it is not tried again)."""
        return self._embedder_error is not None

    @property
    def loaded_embedder(self) -> Any:
        """The embedder if it was given or loaded already, else None (nothing is loaded)."""
        return self._embedder

    @property
    def audio(self) -> np.ndarray:
        if self._audio is None:
            import soundfile as sf

            audio, rate = sf.read(str(self.dir / "audio.wav"), dtype="float32")
            audio = audio.mean(axis=1) if audio.ndim > 1 else audio
            if rate != RATE:
                raise ValueError(f"{self.dir / 'audio.wav'}: expected {RATE} Hz, got {rate}")
            self._audio = np.asarray(audio, dtype=np.float32)
            source = self._json("source.json", {})
            self._offset = float(source.get("start") or 0.0) if isinstance(source, dict) else 0.0
        return self._audio

    @property
    def acoustic(self) -> Any:
        if self._acoustic is False:
            from stt.acoustic import load_acoustic

            path = self.dir / "acoustic.json"
            self._acoustic = load_acoustic(path, cues=self.cues) if path.is_file() else None
        return self._acoustic

    def _embed(self, piece: np.ndarray) -> np.ndarray:
        """A print of a piece, remembered by its content (the phone-band comparisons embed the same clips again)."""
        digest = hashlib.sha1(np.ascontiguousarray(piece, dtype=np.float32).tobytes()).digest()
        if digest not in self._print_cache:
            self._print_cache[digest] = np.asarray(self.embedder(_pad(piece)), dtype=np.float64)
        return self._print_cache[digest]

    def _piece(self, span: Span) -> np.ndarray:
        audio = self.audio
        first = max(0, int(round((span[0] - self._offset) * RATE)))
        last = min(len(audio), int(round((span[1] - self._offset) * RATE)))
        return np.asarray(audio[first:last], dtype=np.float32) if last > first else np.zeros(0, dtype=np.float32)

    def p_values(self, speaker: str) -> list[float]:
        """p(female) of the speaker's plain, undistorted lines (``line_gender.json``, else the gender head)."""
        return [float(s.p_female) for s in self.samples(speaker) if s.clean and s.p_female is not None]

    def mixed_with(self, speaker: str) -> list[str]:
        from stt.speakers import normalize_mixed_with  # lazy: stt.speakers pulls in the LLM client

        return normalize_mixed_with((self.cards.get(speaker) or {}).get("mixed_with"))

    # -- lines

    def samples(self, speaker: str) -> list[CueSample]:
        """Every line of ``speaker`` with its print (plain lines only; others have none), in time order."""
        if speaker in self._samples:
            return self._samples[speaker]
        from stt.line_gender import cue_distortion_flags

        others = own_voice.other_word_spans(self.words, speaker)
        acoustic = self.acoustic
        out: list[CueSample] = []
        mine = [(pos, c) for pos, c in enumerate(self.cues) if c.get("speaker") == speaker]
        for pos, cue in sorted(mine, key=lambda item: float(item[1]["start"])):
            index = int(cue.get("index", len(out)))
            start, end = float(cue["start"]) / 1000, float(cue["end"]) / 1000
            key = self.ru_keys.get(index) or (int(round(float(cue["start"]))), int(round(float(cue["end"]))))
            sample = CueSample(index, start, end, key, p_female=self.p_female.get(index),
                               plain=own_voice.is_plain_cue(cue),
                               distorted=bool(cue_distortion_flags(acoustic, cue, pos)) if acoustic else False)
            out.append(sample)
            if not sample.plain:
                continue
            spans = own_voice.clean_cue_spans(self.words, cue, speaker, others)
            if sum(b - a for a, b in spans) < MIN_CUE_SPEECH_S:
                spans = [(start, end)] if end - start >= MIN_CUE_SPEECH_S else []
            pieces = [(span, self._piece(span)) for span in spans]
            pieces = [(span, piece) for span, piece in pieces if piece.size]
            if not pieces:
                continue
            vectors = [unit(self._embed(piece)) for _, piece in pieces]
            kept = [(span, v) for (span, _), v in zip(pieces, vectors) if v is not None]
            if not kept:
                continue
            sample.spans = [span for span, _ in kept]
            sample.weight = float(sum(b - a for a, b in sample.spans))
            sample.vector = unit(sum(v * (b - a) for (a, b), v in kept))
            if sample.p_female is None and not sample.distorted:  # line_gender.json scores unknown speakers only
                sample.p_female = self._score_vector_p_female(sample.vector)
        self._samples[speaker] = out
        return out

    def inband_for(self, samples: Sequence[CueSample]) -> Inband:
        """``inband(a, b)``: the phone-band cosine of two groups of ``samples`` (their longest clean clips)."""

        def clips(members: Sequence[int]) -> list[np.ndarray]:
            spans = sorted((span for i in members for span in samples[i].spans), key=lambda s: s[0] - s[1])
            return [self._piece(span) for span in spans[:MAX_INBAND_CLIPS]]

        def inband(a: Sequence[int], b: Sequence[int]) -> float | None:
            return inband_cosine(clips(a), clips(b), RATE, lambda clip, _rate: self._embed(clip))

        return inband

    # -- unknown gender

    def _inband(self, a: Sequence[Span], b: Sequence[Span]) -> float | None:
        """The phone-band cosine of two sets of spans of the episode."""
        return inband_cosine([self._piece(s) for s in a], [self._piece(s) for s in b], RATE,
                             lambda clip, _rate: self._embed(clip))

    def judge_unknown(self, speaker: str) -> UnknownVerdict:
        """``check_unknown`` of a speaker of unknown gender over their spans of this episode.

        Besides ``select_spans``: the gender of their clean lines (``p_values``), a ``mixed_with`` of the naming LLM
        checked in the phone band on a two-way split of 4+ spans (``own_voice.split_voices``, unconstrained when the
        default split finds nothing, so a 15-24% intruder is caught too), and with only 2-3 spans the least alike
        pair (``PAIR_DISTINCT_COS``, confirmed in the phone band): two equal voices both sit near their joint
        centroid, so ``select_spans`` alone keeps them as one."""
        spans = own_voice.collect_spans(self.words, self.cues, speaker)
        pieces = [(span, self._piece(span)) for span in spans]
        kept = [(span, unit(self._embed(piece))) for span, piece in pieces if piece.size]
        kept_ok = [(span, v) for span, v in kept if v is not None]
        spans = [span for span, _ in kept_ok]
        vectors = np.stack([v for _, v in kept_ok]) if kept_ok else np.zeros((0, 0))
        marks = own_voice.span_penalties(self.acoustic, self.cues, spans, speaker)
        selection = own_voice.select_spans(
            spans, vectors, min_s=float(self.config.get("min_s", 1.5)), max_s=float(self.config.get("max_s", 10.0)),
            penalties=[float(m.get("total") or 0.0) for m in marks] if marks else None,
            hard_radio=[bool(m.get("hard_radio")) for m in marks] if marks else None)
        dropped = float(sum(b - a for a, b in selection.dropped_voice))
        total = float(sum(b - a for a, b in spans))
        mixed_with = self.mixed_with(speaker)
        confirmed: bool | None = None
        weights = np.array([b - a for a, b in spans], dtype=np.float64)
        if mixed_with and len(spans) >= 4:
            two = own_voice.split_voices(vectors, weights)
            if two is None:  # the default split wants a 25% part: look for a smaller intruder too
                two = own_voice.split_voices(vectors, weights, max_between=1.0 + 1e-6, min_share=0.05)
            if two is not None:
                mask = two[0]
                cos = self._inband([s for s, m in zip(spans, mask) if m], [s for s, m in zip(spans, mask) if not m])
                confirmed = cos is not None and cos <= INBAND_SPLIT_MAX_COS
            else:
                confirmed = False
        distinct, doubt = False, ""
        if 2 <= len(spans) < 4:
            sims = vectors @ vectors.T
            np.fill_diagonal(sims, np.inf)
            i, j = np.unravel_index(int(np.argmin(sims)), sims.shape)
            if float(sims[i, j]) < PAIR_DISTINCT_COS:
                cos = self._inband([spans[i]], [spans[j]])
                if cos is None:
                    doubt = f"two spans far apart (cosine {float(sims[i, j]):.2f}), no phone-band check"
                else:  # far apart in the full band: two voices, unless the phone band hears one through two channels
                    distinct = cos <= INBAND_SPLIT_MAX_COS
                    confirmed = distinct if mixed_with else confirmed
        verdict = check_unknown(selection, dropped_voice_s=dropped, p_values=self.p_values(speaker),
                                mixed_with=mixed_with, mixed_confirmed=confirmed, total_speech_s=total,
                                distinct_spans=distinct, doubt=doubt)
        log.info("voice split: %s (unknown gender) is %s (%s)", speaker, verdict.state, verdict.reason)
        return verdict

    # -- an own voice that hides another

    def hidden_dropped_s(self, speaker: str) -> float:
        """Seconds of another voice the speaker's own prompt dropped (``own_voice/report.json``, else its json)."""
        report = self._json(f"own_voice/{own_voice.REPORT}", {})
        entry = (report.get("speakers") or {}).get(speaker) if isinstance(report, dict) else None
        if not isinstance(entry, dict):
            entry = self._json(f"own_voice/{speaker}.json", {})
        try:
            return float((entry or {}).get("dropped_voice_s") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def own_ranges(self, speaker: str) -> list[Span]:
        meta = self._json(f"own_voice/{speaker}.json", {})
        return [(float(a), float(b)) for a, b in (meta.get("ranges") or [])] if isinstance(meta, dict) else []

    # -- known leads

    def known_voices(self, heroes: Mapping[str, Mapping[str, Any]]) -> list[KnownVoice]:
        """Prints of the leads (``{sid: {"voice", "gender", "source_id", "hero_speaker"?}}``) in this embedder's
        space: the centroid of their longest clean spans in this episode (those inside ``audio.wav``: a partial run
        decodes a part of the media), else their clip (the English one beside a Russian sample)."""
        out: list[KnownVoice] = []
        for sid, hero in heroes.items():
            spans = sorted(own_voice.collect_spans(self.words, self.cues, sid), key=lambda s: s[0] - s[1])
            spans = spans[:MAX_HERO_SPANS]
            vector: np.ndarray | None = None
            if sum(b - a for a, b in spans) >= HERO_MIN_S:
                pieces = [(b - a, self._piece((a, b))) for a, b in spans]
                pairs = [(w, unit(self._embed(piece))) for w, piece in pieces if piece.size]  # inside audio.wav only
                pairs = [(w, v) for w, v in pairs if v is not None]
                vector = unit(sum(v * w for w, v in pairs)) if pairs else None
            if vector is None:
                vector = self._clip_print(str(hero.get("voice") or ""))
            if vector is None:
                continue
            out.append(KnownVoice(str(hero.get("hero_speaker") or sid), str(hero.get("voice")),
                                  hero.get("gender") if hero.get("gender") in ("male", "female") else None, vector,
                                  str(hero.get("source_id") or sid)))
        return out

    def _clip_print(self, voice: str) -> np.ndarray | None:
        from stt.dub import voice_path

        path = voice_path(voice) if voice else None
        if path is None:
            return None
        if path.name.endswith(".ru.wav") and path.with_name(path.name[:-len(".ru.wav")] + ".wav").is_file():
            path = path.with_name(path.name[:-len(".ru.wav")] + ".wav")  # the person's own English speech
        if not path.is_file():
            return None
        try:
            import librosa

            audio, _ = librosa.load(str(path), sr=RATE, mono=True)
        except Exception as error:  # noqa: BLE001 - a broken clip only loses the comparison
            log.warning("voice split: clip %s unreadable (%s)", path, error)
            return None
        return unit(self._embed(np.asarray(audio, dtype=np.float32))) if len(audio) else None

    def _collapsed_sample_reason(self, sub_id: str) -> str | None:
        """Reject degraded/robotic or all-noisy X-Voice subcluster samples so they fall back to clean studio donor
        tails instead of playing broken audio."""
        meta_path = self.dir / "own_voice" / f"{sub_id}.json"
        if not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(meta, dict):
            return None
        sample = meta.get("sample")
        if isinstance(sample, dict):
            bad_reasons = [str(r) for r in (sample.get("degraded_reasons") or []) if str(r) in BAD_SUBCLUSTER_DEGRADED]
            if bad_reasons:
                return f"degraded subcluster sample ({', '.join(bad_reasons)})"
            msim = sample.get("manner_similarity")
            if msim is not None and np.isfinite(float(msim)) and float(msim) < MIN_SUBCLUSTER_MANNER_SIM:
                return f"collapsed subcluster sample (manner_similarity={float(msim):.3f} < {MIN_SUBCLUSTER_MANNER_SIM})"
        ranges = meta.get("ranges")
        warnings = meta.get("warnings")
        if isinstance(ranges, list) and ranges and isinstance(warnings, list):
            noisy = sum(1 for w in warnings if "музыка или шум" in str(w).lower() or "music or noise" in str(w).lower())
            if noisy >= len(ranges):
                return f"all {len(ranges)} prompt spans have loud background noise"
        return None

    # -- the whole step

    def run(self, todo: Mapping[str, str], *, heroes: Mapping[str, Mapping[str, Any]]) -> SplitOutcome:
        """Split the speakers of ``todo`` (``{sid: trigger}``) and build the voices of their parts.

        ``heroes``: the leads with a real voice (``{sid: {"voice", "gender", "source_id", "hero_speaker"?}}``), for
        the reclaim. A part's gender is its clean lines' (``"unknown"`` when they are not sure: never the mixed
        speaker's card). ``hidden_built``: the main voice keeps the own clone; a confirmed other voice whose clone
        failed stays a tail (it must not go back to the main voice). Writes ``own_voice/split.json``."""
        outcome = SplitOutcome()
        if not todo:
            return outcome
        splits: dict[str, SpeakerSplit] = {}
        report: dict[str, Any] = {}
        known: list[KnownVoice] | None = None
        for sid, trigger in todo.items():
            samples = self.samples(sid)
            if known is None:
                known = self.known_voices({k: v for k, v in heroes.items() if k not in todo}) if heroes else []
            split = split_speaker(sid, samples, trigger=trigger, inband=self.inband_for(samples),
                                  own_ranges=self.own_ranges(sid) if trigger == TRIGGER_HIDDEN else (),
                                  mixed_with=self.mixed_with(sid), known=known)
            splits[sid] = split
            report[sid] = {"trigger": trigger, "accepted": split.accepted, "reason": split.reason, **split.telemetry}
            log.info("voice split: %s (%s): %s - %s", sid, trigger, "split" if split.accepted else "kept",
                     split.reason)
        min_s = float(self.config.get("min_s", 1.5))
        targets: list[tuple[str, list[Span]]] = []
        plans: dict[str, list[tuple[int, str, Any]]] = {}  # sid -> (group, "reassign" | "clone" | "tail", detail)
        for sid, split in splits.items():
            if not split.accepted:
                continue
            samples = self.samples(sid)
            plans[sid] = []
            for g, group in enumerate(split.groups):
                if g == split.keeper:
                    continue
                hero, info = reclaim_known_hero(group.vector, group.p_female, known or [],
                                                enabled=self.merge_identities)
                report[sid].setdefault("reclaim", []).append({"group": g, **info})
                if hero is not None:
                    plans[sid].append((g, "reassign", hero))
                elif _has_gender_conflict([samples[i].p_female for i in group.members if samples[i].clean]):
                    plans[sid].append((g, "tail", "clean lines of both genders"))
                elif group.seconds >= min_s:
                    ranges = [(samples[i].start, samples[i].end) for i in group.members]
                    targets.append((sid, ranges))
                    plans[sid].append((g, "clone", own_voice.subcluster_id(sid, ranges)))
                else:
                    plans[sid].append((g, "tail", f"only {group.seconds:.1f} s of clean speech"))
        reasons: dict[str, str] = {}
        voices: dict[str, Path] = {}
        if targets:
            build = self._build or own_voice.build_subcluster_voices
            lang: dict[str, Any] = {"source_lang": self.source_lang} if self.source_lang != "en" else {}
            voices = build(self.dir, targets, self.config, self.device, reasons=reasons, embedder=self.embedder,
                           audio=self.audio, **lang)
            for sub_id in list(voices):
                bad = self._collapsed_sample_reason(sub_id)
                if bad:
                    voices.pop(sub_id, None)
                    reasons[sub_id] = bad
                    log.warning("voice split: rejecting %s (%s); its lines stay tails", sub_id, bad)
        from voiceover.engine_f5 import voice_id

        for sid, plan in plans.items():
            split, samples = splits[sid], self.samples(sid)
            card_gender = (self.cards.get(sid) or {}).get("gender")
            fallback = card_gender if card_gender in ("male", "female") else None
            rows: list[dict[str, Any]] = []
            tails: list[int] = [i for i, label in enumerate(split.labels) if label < 0]
            tail_group: dict[int, SubCluster] = {}
            counts = {"subcluster": 0, "reassign": 0}
            for g, action, detail in plan:
                group = split.groups[g]
                if action == "reassign":
                    hero: KnownVoice = detail
                    counts["reassign"] += 1
                    rows += [{"start": samples[i].key[0], "end": samples[i].key[1], "voice": hero.voice,
                              "kind": "reassign", "source_id": hero.source_id, "gender": hero.gender or "unknown",
                              "speaker": sid, "reason": "subcluster_hero_reclaim", "hero_speaker": hero.speaker}
                             for i in group.members]
                    continue
                if action == "clone" and detail in voices:
                    counts["subcluster"] += 1
                    gender = group.gender or "unknown"  # never the mixed cluster's card
                    rows += [{"start": samples[i].key[0], "end": samples[i].key[1],
                              "voice": voice_id(voices[detail]), "kind": "subcluster", "source_id": detail,
                              "gender": gender, "speaker": sid, "reason": "mixed_cluster_split"}
                             for i in group.members]
                    continue
                if action == "clone":
                    report[sid].setdefault("clone_failed", {})[detail] = reasons.get(detail, "no sample")
                tails += group.members
                tail_group.update({i: group for i in group.members})
            report[sid].update(subclusters=counts["subcluster"], reassigned=counts["reassign"], tails=len(tails))
            if not rows and not (split.trigger == TRIGGER_HIDDEN and tails):
                report[sid]["result"] = "no voice built: the speaker is left as before"  # one fallback voice
                continue
            if not rows:  # hidden_built: the confirmed other voice must not go back to the main voice's clone
                report[sid]["result"] = "no clone of the other voice: its lines are tails"
            outcome.rows += rows
            outcome.handled.add(sid)
            for i in tails:
                sample = samples[i]
                group = tail_group.get(i)
                own = confident_gender(sample.p_female) if sample.clean else None
                gender = own or (group.gender if group else None) or fallback
                outcome.tails[sample.key] = {"speaker": sid, "gender": gender or "unknown",
                                             "reason": "mixed_cluster_tail"}
            outcome.summary[sid] = {"trigger": split.trigger, "subclusters": counts["subcluster"],
                                    "reassigned": counts["reassign"], "tail_lines": len(tails),
                                    "own_kept": split.keeper is not None}
        self._write_report(report)
        return outcome

    def _write_report(self, speakers: dict[str, Any]) -> None:
        from stt.acoustic import cues_fingerprint

        path = self.dir / "own_voice" / SPLIT_REPORT
        data = {"version": SPLIT_VERSION, "cues_sha1": cues_fingerprint(self.cues), "speakers": speakers}
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=1, default=_jsonable) + "\n")


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON: {type(value).__name__}")
