"""Own voices for speakers without a voice-bank clip: a clean prompt, then a Russian sample made from it.

A speaker without a voice-bank clip is voiced by the generic voice of the gender. With
``voiceover.engines.f5.own_voice.enabled`` he gets his own voice the way the people with a clip do: a short clean
English prompt is cut from that speaker's speech in the same episode, X-Voice says the Russian text of those
lines in that voice (a "Russian sample", ``stt.ru_samples``), and ESpeech then clones the sample like any
reference clip. This module makes the prompt and the sample; nothing special happens inside ``voiceover``.

The prompt has to be CLEAN: no laughter, music, silence or other people.

ASR word times are the weak point: the last word of a line is often stretched over the laughter or music that
follows it ("happened?" 624.1-626.9 s, "time." 452.2-459.0 s), so a cue cut by its boundaries is a clip of laughter.
Hence the prompt is built from words, not cues: a word longer than its letters allow is cut short
(``capped_end``), laughter tokens are dropped, words close in time are joined into spans, each span is embedded
(WeSpeaker resnet293-ft) and the spans far from the speaker's centroid (another person, a cry) are dropped. The
best spans (nearest to the centroid) make up to ``max_s`` seconds; the vocal separator of ``stt.manual_clip`` takes
the music away. A speaker whose spans do not agree with one another (a mixed cluster) gets no prompt and stays on
the generic voice.

The prompt also has to sound like the person at home, not like a TV set: with the episode's ``acoustic.json``
(``stt.acoustic``) every span gets an acoustic penalty (radio / phone band, echo, shouting). Spans that sound like a
radio never enter a prompt while the speaker has enough clean speech, the clean calm spans are chosen first, and a
speaker heard only through a radio still gets a prompt, marked ``degraded`` in ``<sid>.json``.

Times: ``words.json``, ``subs.en.json``, ``subs.ru.json`` and ``acoustic.json`` are on the media timeline, while
``audio.wav`` starts at 0 (``source.json["start"]`` seconds into the media, the ``--start`` of a partial run). Spans
and the prompt's ``ranges`` are media times; only the slicing of ``audio.wav`` takes the offset off (``embed_spans``).

Files in ``<episode>/own_voice/``: ``<sid>.wav`` + ``<sid>.json`` (the prompt and what it was cut from; the
``sample`` block describes the Russian sample), ``<sid>.ru.wav`` + ``<sid>.ru.txt`` (the sample and its text).
A part of a mixed speaker (one voice of a cluster that holds several, ``stt.voice_split``) gets the same files under
``<sid>@<first start ms>`` (``build_subcluster_voices``): its spans are the real speaker's inside the part's cues.

A whole speaker rejected on the raw audio only for too little agreeing speech (``only ... s`` / ``spans do not agree``,
never ``mixed voices``) with at least ``RECOVERY_MIN_TOTAL_S`` of speech is tried once more on the episode's vocal stem
(``stt.voice_profile.load_episode_vocals``: the cached separation or Demucs over his spans only), by the same
``select_spans``; a prompt found that way has ``audio_source: "demucs_vocals"`` (``own_voice.demucs_recovery``, on by
default). A Russian sample under the hard quality floor of ``stt.ru_samples`` (``own_voice.min_similarity``) is never
kept: the failure is remembered in the ``sample`` block, so a rerun with the same prompt does not run X-Voice again.

    from stt.own_voice import build_voices
    # returns {sid: <ep>/own_voice/S09.ru.wav}
    voices = build_voices(episode_dir, ["S09"], {"max_s": 10.0, "min_s": 1.5, "takes": 6})
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from stt.acoustic import cues_fingerprint
from stt.ref_quality import acoustic_penalty, clean_cloning_centroid, measure_speech_manner, span_acoustic_penalty
from stt.ru_samples import FLOOR_VERSION, MIN_SIMILARITY
from utils.atomic_io import write_text_atomic

log = logging.getLogger(__name__)

RATE = 16_000  # audio.wav
BASE_S = 0.30  # a word is at least this long (0.15 s + 0.15 s of slack) ...
PER_LETTER_S = 0.11  # ... plus this much per letter: the longest a word may be
MERGE_GAP_S = 0.25  # words closer than this make one span
MIN_SPAN_S = 0.30  # shorter spans are dropped
MIN_COSINE = 0.45  # a span less similar to the speaker's centroid is another voice or a cry
SPLIT_MAX_COSINE = 0.5  # two parts of a speaker's spans less similar than this are two people
SPLIT_MIN_SHARE = 0.25  # ...when the smaller part holds this share of the speech
MAJOR_RATIO = 2.0  # the larger of two voices is taken when it has this many times the speech of the other
MIN_EMBED_S = 1.0  # shorter spans are padded (by repeating them) for the embedder
CUT_PAD_S = 0.05  # context kept around a span when cut from the media
JOIN_GAP_S = 0.5  # chosen spans closer than this are cut as one range
MIN_RANGE_S = 0.5  # the vocal separator skips shorter ranges
PAUSE_S = 0.3  # silence ``make_manual_clip`` puts between pieces
OTHER_OVERLAP_S = 0.1  # a span this long under another speaker's word is not clean
FILE_VERSION = 2  # bump when the prompt's making changes (2: acoustic hygiene, media-time spans, prompt text)
SCENE_BUCKET_S = 60.0  # spans this close in time count as one scene for the clean centroid
REPORT = "report.json"  # own_voice/report.json: every speaker's prompt status, for stt.review
RADIO_DEGRADED = "band_limited_radio"  # ``degraded`` of a prompt cut from radio / TV / phone sound
# tags trusted on a prompt after the vocal separation: the separator cuts the highs and lows of the background, so
# ``band_limited_radio`` fires on clean separated voices (measured on Survivor) and is judged before the separation only
PROMPT_TAGS = ("reverb_proxy", "scream_cry")
# a speaker rejected for too little agreeing speech on the raw audio is tried again on the separated vocals (Demucs)
# when he has at least this much speech: music or crowd under short lines hides the voice from the embedder
RECOVERY_MIN_TOTAL_S = 3.0
DEMUCS_SOURCE = "demucs_vocals"  # ``audio_source`` of a prompt whose spans were chosen on the separated vocals

_WORD = re.compile(r"[^a-z']")
Span = tuple[float, float]


def _token(text: str) -> str:
    return _WORD.sub("", str(text).lower())


def _laughter() -> frozenset[str]:
    from stt.fill import _LAUGHTER

    return _LAUGHTER


def capped_end(word: dict[str, Any]) -> float:
    """End of a word as far as its letters allow: ASR stretches the last word over laughter or music."""
    letters = sum(ch.isalpha() for ch in str(word.get("text", "")))
    start, end = float(word["start"]), float(word["end"])
    return min(end, start + BASE_S + PER_LETTER_S * letters)


def speech_spans(words: list[dict[str, Any]], speaker: str, start: float, end: float, *,
                 laughter: frozenset[str] | None = None) -> list[Span]:
    """Clean speech of ``speaker`` inside the cue ``start``-``end`` (seconds): word spans, nothing else.

    Laughter-only tokens are dropped, each word is cut to what its letters allow (``capped_end``), words closer
    than ``MERGE_GAP_S`` make one span and spans under ``MIN_SPAN_S`` are dropped."""
    stop = laughter if laughter is not None else _laughter()
    spans: list[Span] = []
    for word in sorted((w for w in words if w.get("speaker") == speaker), key=lambda w: float(w["start"])):
        w_start = float(word["start"])
        if not start - 0.05 <= w_start < end or float(word["end"]) <= w_start or _token(word.get("text", "")) in stop:
            continue
        w_end = capped_end(word)
        if spans and w_start - spans[-1][1] < MERGE_GAP_S:
            spans[-1] = (spans[-1][0], max(spans[-1][1], w_end))
        else:
            spans.append((w_start, w_end))
    return [s for s in spans if s[1] - s[0] >= MIN_SPAN_S]


def _under_others(span: Span, others: list[Span]) -> bool:
    return any(min(span[1], b) - max(span[0], a) > OTHER_OVERLAP_S for a, b in others)


def other_word_spans(words: list[dict[str, Any]], speaker: str) -> list[Span]:
    """(start, end) seconds of every word of the other speakers (``clean_cue_spans`` leaves speech under them out)."""
    return [(float(w["start"]), float(w["end"])) for w in words
            if w.get("speaker") != speaker and float(w["end"]) > float(w["start"])]


def is_plain_cue(cue: dict[str, Any]) -> bool:
    """A cue whose audio may stand for its speaker: not overlapping, filled, on-screen or a sound description
    (``non_speech``: "[SCREAMS]", "(laughs)" is no speech to clone)."""
    return not (cue.get("overlap") or cue.get("fill") or cue.get("ocr") or cue.get("non_speech"))


def clean_cue_spans(words: list[dict[str, Any]], cue: dict[str, Any], speaker: str, others: list[Span]) -> list[Span]:
    """The clean speech spans of ``speaker`` inside one cue (``speech_spans``) that are not under another speaker's
    word (``others``: ``other_word_spans``). Cue times are in milliseconds, word times in seconds."""
    return [s for s in speech_spans(words, speaker, float(cue["start"]) / 1000, float(cue["end"]) / 1000)
            if not _under_others(s, others)]


def collect_spans(words: list[dict[str, Any]], cues: list[dict[str, Any]], speaker: str) -> list[Span]:
    """The speaker's spans over the episode: plain cues only (not overlapping, filled or on-screen ones), and not
    under another speaker's word. Cue times are in milliseconds, word times in seconds."""
    others = other_word_spans(words, speaker)
    spans: list[Span] = []
    for cue in cues:
        if cue.get("speaker") != speaker or not is_plain_cue(cue):
            continue
        spans += clean_cue_spans(words, cue, speaker, others)
    return sorted(set(spans))


def subcluster_id(speaker: str, sub_ranges: Sequence[Span]) -> str:
    """The stable name of a part of a speaker's speech: ``<sid>@<first start in ms>`` (``S23@63570``), from the
    earliest of its cue ranges (media seconds). Files of the part are ``own_voice/<sid>@<ms>.*``."""
    if not sub_ranges:
        raise ValueError(f"subcluster of {speaker}: no ranges")
    return f"{speaker}@{int(round(min(float(a) for a, _ in sub_ranges) * 1000))}"


def in_ranges(span: Span, ranges: Sequence[Span]) -> bool:
    """Whether a span lies inside one of the (cue) ranges: its midpoint within the range, with the 50 ms slack of
    ``speech_spans``. The start alone is not enough: a word of the next cue that starts a few ms before the end of
    this one belongs to the next cue."""
    middle = (float(span[0]) + float(span[1])) / 2.0
    return any(float(a) - 0.05 <= middle <= float(b) + 0.05 for a, b in ranges)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x) + 1e-9)


def embed_spans(audio: np.ndarray, spans: list[Span], embed: Callable[[np.ndarray], np.ndarray],
                offset: float = 0.0) -> tuple[list[Span], np.ndarray]:
    """The spans that lie in a 16 kHz signal and their unit embeddings (n, d), in step with each other.

    ``spans`` are on the media timeline and ``audio`` starts ``offset`` seconds into it (``source.json["start"]``), so
    a span is cut at ``span - offset``, clipped to the signal. A span with nothing inside the signal is left out (the
    embedder never gets an empty piece); a piece under ``MIN_EMBED_S`` is repeated to fill it. The returned spans are
    the given ones (media times), not the clipped ones."""
    kept: list[Span] = []
    vectors: list[np.ndarray] = []
    for a, b in spans:
        first, last = max(0, int(round((a - offset) * RATE))), min(len(audio), int(round((b - offset) * RATE)))
        if last <= first:
            continue
        piece = np.asarray(audio[first:last], dtype=np.float32)
        if len(piece) < MIN_EMBED_S * RATE:
            piece = np.tile(piece, int(np.ceil(MIN_EMBED_S * RATE / len(piece))))[:int(MIN_EMBED_S * RATE)]
        kept.append((a, b))
        vectors.append(_unit(np.asarray(embed(piece), dtype=np.float64)))
    return kept, (np.stack(vectors) if vectors else np.zeros((0, 0)))


@dataclass
class Selection:
    kept: list[tuple[Span, float]] = field(default_factory=list)  # (span, cosine), best first
    chosen: list[int] = field(default_factory=list)  # index of every kept span in the given spans (a kept span may
    # be cut to ``max_s``, so its tuple alone does not find its acoustic marks)
    dropped: list[tuple[Span, float]] = field(default_factory=list)  # every span not in the prompt's voice pool
    dropped_radio: list[Span] = field(default_factory=list)  # ... those of ``dropped`` left out as radio / TV sound
    reason: str | None = None  # why there is no prompt (None: there is one)
    degraded: str | None = None  # the prompt is usable but not clean ("band_limited_radio": only radio speech)
    acoustic_flags: list[str] = field(default_factory=list)  # acoustic defects of the chosen spans

    @property
    def seconds(self) -> float:
        return sum(b - a for (a, b), _ in self.kept)

    @property
    def dropped_voice(self) -> list[Span]:
        """The dropped spans that are another voice (or a cry): far from the centroid or the smaller of two voices."""
        radio = set(self.dropped_radio)
        return [span for span, _ in self.dropped if span not in radio]


def _centroid(vectors: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return _unit((vectors[mask] * weights[mask, None]).sum(0))


def split_voices(vectors: np.ndarray, weights: np.ndarray, *, max_between: float = SPLIT_MAX_COSINE,
                 min_share: float = SPLIT_MIN_SHARE) -> tuple[np.ndarray, float] | None:
    """Two voices inside one speaker's spans: a 2-means split (seeded by the least similar pair) whose centroids are
    less similar than ``max_between`` and whose smaller part holds at least ``min_share`` of the speech. Returns
    (mask of the larger part, cosine between the parts), or None for one voice. Two evenly mixed voices both sit
    near the joint centroid, so the centroid test of ``select_spans`` alone does not see them."""
    if len(vectors) < 4:
        return None
    sims = vectors @ vectors.T
    i, j = np.unravel_index(np.argmin(sims), sims.shape)
    centres = np.stack([vectors[i], vectors[j]])
    side = np.zeros(len(vectors), dtype=bool)
    for _ in range(10):
        side = (vectors @ centres[0]) >= (vectors @ centres[1])  # True: nearer the first centre
        if side.all() or not side.any():
            return None
        new = np.stack([_centroid(vectors, weights, side), _centroid(vectors, weights, ~side)])
        if np.allclose(new, centres):
            break
        centres = new
    between = float(centres[0] @ centres[1])
    first_s, second_s = float(weights[side].sum()), float(weights[~side].sum())
    if between >= max_between or min(first_s, second_s) < min_share * (first_s + second_s):
        return None
    return (side if first_s >= second_s else ~side), between


def _clean_centroid(vectors: np.ndarray, weights: np.ndarray, spans: list[Span], penalties: np.ndarray,
                    min_cosine: float, scene_bucket_s: float) -> np.ndarray:
    """The centroid of a voice from its clean speech: ``stt.ref_quality.clean_cloning_centroid`` (penalised spans
    count less, one scene cannot dominate, outliers are left out)."""
    centroid, _ = clean_cloning_centroid(vectors, weights, scenes=[str(int(a // scene_bucket_s)) for a, _ in spans],
                                         penalties=[float(p) for p in penalties], outlier_cos=min_cosine)
    return _unit(np.asarray(centroid, dtype=np.float64))


def _select(spans: list[Span], vectors: np.ndarray, weights: np.ndarray, active: np.ndarray,
            penalties: np.ndarray | None, radio: np.ndarray, *, min_s: float, max_s: float, min_cosine: float,
            scene_bucket_s: float) -> Selection:
    """``select_spans`` over the ``active`` spans; the others only get a cosine and go to ``dropped``."""
    active = active.copy()
    as_radio = ~active & radio  # indices left out as radio sound (the others in ``dropped`` are another voice)

    def centre(mask: np.ndarray) -> np.ndarray:
        """The centroid of the masked spans: the plain weighted one, the clean one with penalties."""
        if penalties is None:
            return _centroid(vectors, weights, mask)
        idx = np.flatnonzero(mask)
        return _clean_centroid(vectors[idx], weights[idx], [spans[i] for i in idx], penalties[idx], min_cosine,
                               scene_bucket_s)

    def done(result: Selection, cosines: np.ndarray, keep: np.ndarray) -> Selection:
        out = np.flatnonzero(~keep)
        result.dropped = [(spans[i], float(cosines[i])) for i in out]
        result.dropped_radio = [spans[i] for i in out if as_radio[i]]
        return result

    nobody = np.zeros(len(spans), dtype=bool)
    result = Selection()
    minor = nobody.copy()  # the smaller of two voices, found before the centroid
    if penalties is None:
        first = vectors @ _centroid(vectors, weights, active)
        keep = (first >= min_cosine) & active
        if not keep.any():
            result.reason = "spans do not agree with each other"
            return done(result, first, nobody)
        cosines = vectors @ _centroid(vectors, weights, keep)
    else:
        # the clean centroid starts from one span (the medoid) and leaves the far ones out, so of two voices it would
        # quietly follow one (a single long line of another person against several short own ones). Two voices are
        # looked for first, over all the active spans
        idx = np.flatnonzero(active)
        two = split_voices(vectors[idx], weights[idx])
        if two is not None:
            major, between = two
            major_s, minor_s = float(weights[idx[major]].sum()), float(weights[idx[~major]].sum())
            if major_s < MAJOR_RATIO * minor_s:
                result.reason = (f"mixed voices: two voices of {major_s:.1f} and {minor_s:.1f} s "
                                 f"(cosine {between:.2f} between them)")
                return done(result, vectors @ _centroid(vectors, weights, active), nobody)
            minor[idx[~major]] = True
            active = active & ~minor
        cosines = vectors @ centre(active)
    keep = (cosines >= min_cosine) & active
    if not keep.any():
        result.reason = "spans do not agree with each other"
        return done(result, cosines, nobody)
    total_s = float(weights[active].sum())
    dropped_s = float(weights[active & ~keep].sum())
    kept_s = float(weights[keep].sum())
    if kept_s < min_s:
        result.reason = (f"only {kept_s:.1f} s of the main voice (need {min_s:.1f} s)" if minor.any() else
                         f"only {kept_s:.1f} s of clean speech (need {min_s:.1f} s)")
        return done(result, cosines, keep)
    if dropped_s > 0.5 * total_s:
        result.reason = f"mixed voices: {dropped_s:.1f} of {total_s:.1f} s are far from the centroid"
        return done(result, cosines, keep)
    two = split_voices(vectors[keep], weights[keep])
    if two is not None:  # two voices that agree with the centroid alike: keep the clearly larger one
        major, between = two
        idx = np.flatnonzero(keep)
        minor_s = float(weights[idx[~major]].sum())
        if float(weights[idx[major]].sum()) < MAJOR_RATIO * minor_s:
            result.reason = (f"mixed voices: two voices of {kept_s - minor_s:.1f} and {minor_s:.1f} s "
                             f"(cosine {between:.2f} between them)")
            return done(result, cosines, keep)
        keep[idx[~major]] = False
        if float(weights[keep].sum()) < min_s:
            result.reason = f"only {float(weights[keep].sum()):.1f} s of the main voice (need {min_s:.1f} s)"
            return done(result, cosines, keep)
        cosines = vectors @ centre(keep)  # the centroid of the main voice alone
    noisy = keep & radio
    if noisy.any() and float(weights[keep & ~radio].sum()) >= min_s:  # enough clean speech: no radio in the prompt
        as_radio = as_radio | noisy
        keep = keep & ~radio
        cosines = vectors @ centre(keep)
    cost = penalties if penalties is not None else np.zeros(len(spans))
    order = sorted(np.flatnonzero(keep), key=lambda i: -(float(cosines[i]) - float(cost[i])))  # clean and near first
    total = 0.0
    for i in order:
        span = spans[i]
        gap = PAUSE_S if result.kept else 0.0
        if total + gap + (span[1] - span[0]) <= max_s:
            result.kept.append((span, float(cosines[i])))
            result.chosen.append(int(i))
            total += gap + span[1] - span[0]
    if not result.kept:  # every span is longer than max_s: the best one, cut to the limit
        a = spans[order[0]][0]
        result.kept.append(((a, a + max_s), float(cosines[order[0]])))
        result.chosen.append(int(order[0]))
    if radio[result.chosen].any():
        result.degraded = RADIO_DEGRADED
    return done(result, cosines, keep)


def select_spans(spans: list[Span], vectors: np.ndarray, *, min_s: float = 1.5, max_s: float = 10.0,
                 min_cosine: float = MIN_COSINE, penalties: Sequence[float] | None = None,
                 hard_radio: Sequence[bool] | None = None, scene_bucket_s: float = SCENE_BUCKET_S) -> Selection:
    """The spans of one voice: the centroid is the duration-weighted mean of the unit embeddings; spans under
    ``min_cosine`` to it are dropped and the centroid is made again from the rest (once). No selection (``reason``)
    when less than ``min_s`` of speech is left or more than half of the speech was dropped (a mixed cluster).
    The nearest spans are taken until ``max_s`` (pauses between pieces counted).

    ``penalties`` (one acoustic penalty per span, 0 = clean; ``stt.ref_quality.span_acoustic_penalty``) make the
    centroid from the clean speech (``clean_cloning_centroid``; spans within ``scene_bucket_s`` are one scene) and
    rank the spans by ``cosine - penalty``, so calm clean lines go before echoing or shouted ones. That centroid
    follows one span and leaves the far ones out, so two voices are looked for first (``split_voices`` over all the
    spans): evenly mixed ones give no prompt, a clearly smaller one is dropped. ``hard_radio``
    marks the spans that sound like a radio / TV / phone: they are left out (``dropped``) whenever the other spans
    hold ``min_s`` of the voice, so a line heard from a TV never enters a prompt next to clean speech. A speaker
    heard only that way still gets a prompt, with ``degraded == "band_limited_radio"``. Without both the selection
    is exactly the plain one. ``Selection.chosen`` are the indices of the kept spans in ``spans``; ``dropped_radio``
    names the dropped spans left out as radio sound (the rest of ``dropped`` is another voice)."""
    if not spans:
        return Selection(reason="no clean speech in the plain cues")
    if penalties is not None and len(penalties) != len(spans):
        raise ValueError(f"penalties: {len(penalties)} values for {len(spans)} spans")
    if hard_radio is not None and len(hard_radio) != len(spans):
        raise ValueError(f"hard_radio: {len(hard_radio)} values for {len(spans)} spans")
    weights = np.array([b - a for a, b in spans])
    everything = np.ones(len(spans), dtype=bool)
    cost = np.clip(np.nan_to_num(np.asarray(penalties, dtype=np.float64)), 0.0, 1.0) if penalties is not None else None
    radio = np.asarray(hard_radio, dtype=bool) if hard_radio is not None else ~everything
    options: dict[str, Any] = {"min_s": min_s, "max_s": max_s, "min_cosine": min_cosine,
                               "scene_bucket_s": scene_bucket_s}
    if radio.any() and not radio.all() and float(weights[~radio].sum()) >= min_s:
        # the clean speech alone first: radio spans of the same person sound like a second voice to the embedder
        clean = _select(spans, vectors, weights, ~radio, cost, radio, **options)
        if clean.reason is None:
            return clean
    return _select(spans, vectors, weights, everything, cost, radio, **options)


def cut_ranges(spans: list[Span]) -> list[Span]:
    """Chosen spans in time order, padded by ``CUT_PAD_S``, those closer than ``JOIN_GAP_S`` joined, ranges
    under ``MIN_RANGE_S`` dropped (the separator skips them)."""
    ranges: list[Span] = []
    for a, b in sorted(spans):
        a, b = max(0.0, a - CUT_PAD_S), b + CUT_PAD_S
        if ranges and a - ranges[-1][1] <= JOIN_GAP_S:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], b))
        else:
            ranges.append((a, b))
    return [(round(a, 3), round(b, 3)) for a, b in ranges if b - a >= MIN_RANGE_S]


def _media_offset(folder: Path) -> tuple[Path, float]:
    source = json.loads((folder / "source.json").read_text(encoding="utf-8"))
    return Path(source["media"]), float(source.get("start") or 0.0)


def _media_stream(folder: Path) -> int:
    """The audio stream ``audio.wav`` was decoded from (``source.json["audio_stream"]``; 0, the first)."""
    try:
        source = json.loads((folder / "source.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    return int(source.get("audio_stream") or 0) if isinstance(source, dict) else 0


def _strip_tail(wav: Path) -> float:
    """Take the 1 s of silence ``make_manual_clip`` leaves at the end off a prompt; the seconds of speech left."""
    import soundfile as sf

    data, rate = sf.read(str(wav), dtype="float32")
    loud = np.flatnonzero(np.abs(data) > 1e-3)
    end = int(loud[-1]) + 1 + int(0.05 * rate) if loud.size else len(data)
    sf.write(str(wav), data[:min(end, len(data))], rate, subtype="PCM_16")
    return min(end, len(data)) / rate


def speaker_person(episode_dir: Path, speaker: str) -> dict[str, str]:
    """Who a local speaker id is now (``speakers.json``): its ``person_id`` / ``name`` / ``identity`` / ``label_ru``.
    The local id alone means nothing across runs: the season voices stage renumbers the speakers."""
    path = episode_dir / "speakers.json"
    try:
        cards = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    except (OSError, ValueError):
        cards = []
    card = next((c for c in cards if c.get("id") == speaker), {})
    return {k: str(card[k]) for k in ("person_id", "name", "identity", "label_ru") if card.get(k)}


def same_person(old: dict[str, Any] | None, now: dict[str, str]) -> bool:
    """Whether a cached prompt's person (``person`` of its json) is the speaker's person now: the ids must agree when
    both have one, else the names, else the identities. A prompt of an older version without ``person`` is judged by
    its source ranges alone (the same stretches of audio are the same voice)."""
    if old is None:
        return True
    for key in ("person_id", "name", "identity"):
        if old.get(key) or now.get(key):
            return old.get(key) == now.get(key)
    return True


def _episode_acoustic(episode_dir: Path, cues: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The episode's ``acoustic.json``, None when missing or made for other cues."""
    from stt.acoustic import load_acoustic

    return load_acoustic(episode_dir / "acoustic.json", cues=cues)


def span_penalties(acoustic_data: dict[str, Any] | None, cues: list[dict[str, Any]], spans: list[Span],
                   speaker: str) -> list[dict[str, Any]]:
    """The acoustic penalty of every span (``stt.ref_quality.span_acoustic_penalty``: ``total``, ``hard_radio``,
    ``flags``), empty when the episode has no ``acoustic.json``. Spans come from ``words.json`` and are on the
    timeline of the cues (media times), so they are looked up as they are."""
    if not acoustic_data or not spans:
        return []
    return [dict(span_acoustic_penalty(acoustic_data, cues, a, b, speaker=speaker)) for a, b in spans]


def _prompt_acoustic(wav: Path) -> dict[str, Any] | None:
    """The acoustic penalty of a cut prompt (``stt.acoustic.analyze_clip`` + ``stt.ref_quality.acoustic_penalty``) by
    the tags that mean something after the vocal separation (``PROMPT_TAGS``: echo, shouting); None when it cannot be
    measured. The radio / phone band is never judged here: the separator itself narrows the band, so a clean separated
    voice would look like a radio. That tag comes only from the episode's ``acoustic.json``, where the raw audio is
    compared with its own track baseline (``Selection.degraded`` / ``acoustic_flags``)."""
    import soundfile as sf

    from stt.acoustic import analyze_clip

    try:
        data, rate = sf.read(str(wav), dtype="float32")
        profile = analyze_clip(data, rate, baseline=None, separated_vocals=True)
        return dict(acoustic_penalty({"tags": {name: profile.tags[name] for name in PROMPT_TAGS
                                               if name in profile.tags}}))
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        log.debug("own-voice prompt %s: acoustic check failed: %s", wav.name, error)
        return None


def _cached(meta: Path) -> dict[str, Any]:
    """The json of a cached prompt, empty when missing or unreadable."""
    try:
        old = json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return old if isinstance(old, dict) else {}


def prompt_text(words: list[dict[str, Any]], speaker: str, spans: list[Span]) -> str:
    """What the speaker says in the spans (media times, as the words): the text of a prompt cut from them, for its
    tempo. Laughter tokens are left out, as in ``speech_spans``."""
    stop = _laughter()
    said = [w for w in words if w.get("speaker") == speaker and _token(w.get("text", "")) not in stop
            and any(a - 0.05 <= float(w["start"]) < b for a, b in spans)]
    return " ".join(str(w.get("text", "")).strip() for w in sorted(said, key=lambda w: float(w["start"]))).strip()


def _reusable(meta: Path, wav: Path, ranges: list[Span], person: dict[str, str] | None = None,
              stream: int = 0) -> bool:
    """Whether the cached prompt was cut from the same ranges of the same audio stream (``audio_stream``, absent
    for the first) for the same person (not just the same local id)."""
    old = _cached(meta)
    try:
        old_stream = int(old.get("audio_stream") or 0)
    except (TypeError, ValueError):
        return False
    return (wav.is_file() and wav.stat().st_size > 44 and old.get("version") == FILE_VERSION
            and [tuple(r) for r in old.get("ranges", [])] == [tuple(r) for r in ranges]
            and old_stream == int(stream or 0)
            and same_person(old.get("person"), person or {}))


def build_prompts(episode_dir: Path, speakers: list[str], config: dict[str, Any], device: str = "cuda",
                  reasons: dict[str, str] | None = None, embedder: Any = None) -> dict[str, Path]:
    """``{speaker id: prompt WAV}`` for the speakers that have a clean prompt, in ``<episode>/own_voice/``.

    ``config`` is ``voiceover.engines.f5.own_voice`` (``min_s``, ``max_s``, ``demucs_recovery``: a speaker rejected
    for too little agreeing speech is tried again on the separated vocals). A speaker without a prompt gets its reason
    in ``reasons`` (when given) and is left out. ``<speaker>.json`` beside a prompt keeps what it was cut from; the
    same ranges later reuse the WAV. Models are loaded once, only when something has to be embedded or cut (an
    ``embedder`` given by the caller is used instead of loading one).

    Spans, acoustic marks and the saved ``ranges`` are media times (as ``words.json``); ``audio.wav`` starts
    ``source.json["start"]`` seconds into the media, which only ``embed_spans`` takes off."""
    targets = [PromptTarget(key=speaker, speaker=speaker) for speaker in speakers]
    return _build_prompt_set(episode_dir, targets, config, device, reasons, embedder)


@dataclass
class PromptTarget:
    """What one prompt is cut from: the whole speech of ``speaker`` (``sub_ranges`` None, the file is ``<sid>.*``) or
    only the cues of a part of it (``sub_ranges``: their (start, end) media seconds; the file is ``key``, a
    ``subcluster_id``). The spans, the person and the Russian text always come from the real speaker id."""
    key: str
    speaker: str
    sub_ranges: list[Span] | None = None


def build_subcluster_prompts(episode_dir: Path, targets: Sequence[tuple[str, Sequence[Span]]],
                             config: dict[str, Any], device: str = "cuda", reasons: dict[str, str] | None = None,
                             embedder: Any = None, audio: np.ndarray | None = None) -> dict[str, Path]:
    """``{subcluster id: prompt WAV}`` for parts of speakers (``(speaker, cue ranges)``: the (start, end) media seconds
    of the cues of one voice inside a mixed cluster, ``stt.voice_split``), made exactly like a speaker's prompt from
    the speaker's spans inside those ranges. Files are ``own_voice/<sid>@<first start ms>.*``; their json also keeps
    ``subcluster`` and ``sub_ranges``, and the same ranges reuse them. ``report.json`` is not touched (it lists whole
    speakers); a part without a prompt gets its reason in ``reasons`` under its subcluster id."""
    items = [PromptTarget(key=subcluster_id(speaker, ranges), speaker=speaker,
                          sub_ranges=[(round(float(a), 3), round(float(b), 3)) for a, b in sorted(ranges)])
             for speaker, ranges in targets if ranges]
    return _build_prompt_set(episode_dir, items, config, device, reasons, embedder, audio=audio)


def _recoverable_rejection(reason: str | None) -> bool:
    """Whether a speaker rejected on the raw audio for ``reason`` may be found on the separated vocals: too
    little agreeing speech (``"only ... s ..."``, ``"spans do not agree with each other"``), never mixed voices or
    no speech."""
    if not reason:
        return False
    return reason.startswith("only ") or reason == "spans do not agree with each other"


def _load_vocals(episode_dir: Path, spans: list[Span], device: str) -> tuple[np.ndarray | None, str]:
    """The episode's vocal stem (16 kHz, aligned with ``audio.wav``) over ``spans`` (``stt.voice_profile
    .load_episode_vocals``: the cached separation, else Demucs over the spans only) and the effective device used
    (``"cpu"`` after a GPU out of memory error, so cutting does not immediately retry CUDA). ``(None, device)`` with a
    warning when the separation fails."""
    from stt import voice_profile

    used_device = device
    try:
        try:
            vocals, rate = voice_profile.load_episode_vocals(episode_dir, spans_s=spans, device=device)
        except Exception as error:  # noqa: BLE001 - only an out of memory error is tried again (below)
            if not voice_profile.is_cuda_oom(error) or str(device).lower().startswith("cpu"):
                raise
            log.warning("own-voice: Demucs ran out of GPU memory, tried again on the CPU")
            voice_profile.release_separator()
            used_device = "cpu"
            vocals, rate = voice_profile.load_episode_vocals(episode_dir, spans_s=spans, device="cpu")
    except Exception as error:  # noqa: BLE001 - a failed recovery keeps the speaker on the generic voice, as before
        log.warning("own-voice: no separated vocals of %s (%s): the speaker stays without a prompt",
                    episode_dir.name, error)
        return None, used_device
    if int(rate) != RATE:
        log.warning("own-voice: separated vocals at %s Hz, expected %d: not used", rate, RATE)
        return None, used_device
    return np.asarray(vocals, dtype=np.float32), used_device


def _release_vocals() -> None:
    from stt import voice_profile

    voice_profile.release_separator()
    voice_profile.free_gpu_memory()


def _build_prompt_set(episode_dir: Path, targets: list[PromptTarget], config: dict[str, Any], device: str,
                      reasons: dict[str, str] | None, embedder: Any, *,
                      audio: np.ndarray | None = None) -> dict[str, Path]:
    """The prompts of ``targets`` (``build_prompts`` / ``build_subcluster_prompts``), keyed by ``PromptTarget.key``.
    The separator of a Demucs recovery (``_load_vocals``) is released before prompt cutting and X-Voice / ESpeech."""
    used_demucs: list[bool] = [False]
    try:
        return _build_prompt_set_inner(episode_dir, targets, config, device, reasons, embedder, audio=audio,
                                       used_demucs=used_demucs)
    finally:
        if used_demucs[0]:
            _release_vocals()


def _build_prompt_set_inner(episode_dir: Path, targets: list[PromptTarget], config: dict[str, Any], device: str,
                            reasons: dict[str, str] | None, embedder: Any, *, audio: np.ndarray | None,
                            used_demucs: list[bool]) -> dict[str, Path]:
    """``_build_prompt_set`` itself; ``used_demucs[0]`` is set once the vocal separation was asked for."""
    import soundfile as sf

    from stt.manual_clip import ClipModels, make_manual_clip
    from stt.refine_speakers import make_embedder

    min_s, max_s = float(config.get("min_s", 1.5)), float(config.get("max_s", 10.0))
    demucs_recovery = bool(config.get("demucs_recovery", True))
    words = json.loads((episode_dir / "words.json").read_text(encoding="utf-8"))
    cues = json.loads((episode_dir / "subs.en.json").read_text(encoding="utf-8"))
    media, offset = _media_offset(episode_dir)
    out_dir = episode_dir / "own_voice"
    acoustic_data = _episode_acoustic(episode_dir, cues)
    cues_sha1 = cues_fingerprint(cues)  # the report belongs to these cues: local ids mean nothing after a new split
    models: Any = None
    prompts: dict[str, Path] = {}
    why = reasons if reasons is not None else {}
    report: dict[str, dict[str, Any]] = {}  # own_voice/report.json: what happened to every speaker (stt.review)

    def choose(found: list[Span], vecs: np.ndarray, found_marks: list[dict[str, Any]]) -> Selection:
        return select_spans(found, vecs, min_s=min_s, max_s=max_s,
                            penalties=[float(m.get("total") or 0.0) for m in found_marks] if found_marks else None,
                            hard_radio=[bool(m.get("hard_radio")) for m in found_marks] if found_marks else None)

    # Pass 1: embed spans on raw audio and select; gather all Demucs-recoverable speakers before loading ClipModels.
    prepared: list[dict[str, Any]] = []
    recoverable: list[dict[str, Any]] = []
    for target in targets:
        key, speaker = target.key, target.speaker
        spans = collect_spans(words, cues, speaker)
        if target.sub_ranges is not None:  # a part of the speaker: only the spans inside its cues
            spans = [s for s in spans if in_ranges(s, target.sub_ranges)]
        if spans and (audio is None or embedder is None):
            if audio is None:
                audio, rate = sf.read(str(episode_dir / "audio.wav"), dtype="float32")
                audio = audio.mean(axis=1) if audio.ndim > 1 else audio
                if rate != RATE:
                    raise ValueError(f"{episode_dir / 'audio.wav'}: expected {RATE} Hz, got {rate}")
            embedder = embedder or make_embedder("resnet293-ft", device)
        vectors = np.zeros((0, 0))
        if spans and audio is not None:  # only the spans inside audio.wav (a partial run decodes a part of the media)
            spans, vectors = embed_spans(audio, spans, embedder, offset=offset)
        marks = span_penalties(acoustic_data, cues, spans, speaker)
        selection = choose(spans, vectors, marks)
        raw_total_s = float(sum(b - a for a, b in spans))
        item: dict[str, Any] = {
            "target": target, "spans": spans, "vectors": vectors, "marks": marks, "selection": selection,
            "audio_source": None, "raw_reason": None, "raw_total_s": raw_total_s,
        }
        prepared.append(item)
        if (demucs_recovery and target.sub_ranges is None and spans and embedder is not None
                and raw_total_s >= RECOVERY_MIN_TOTAL_S and _recoverable_rejection(selection.reason)):
            recoverable.append(item)

    # Batched Demucs recovery (once over the union of recoverable spans, released before ClipModels).
    cut_device = device
    if recoverable:
        union_spans = sorted({s for item in recoverable for s in item["spans"]})
        used_demucs[0] = True
        vocals, cut_device = _load_vocals(episode_dir, union_spans, device)
        if vocals is not None:
            for item in recoverable:
                speaker = item["target"].speaker
                key = item["target"].key
                orig_reason = item["selection"].reason
                vocal_spans, vocal_vectors = embed_spans(vocals, item["spans"], embedder, offset=offset)
                vocal_marks = span_penalties(acoustic_data, cues, vocal_spans, speaker)
                recovered = choose(vocal_spans, vocal_vectors, vocal_marks)
                if recovered.reason is None:
                    item["spans"] = vocal_spans
                    item["vectors"] = vocal_vectors
                    item["marks"] = vocal_marks
                    item["selection"] = recovered
                    item["audio_source"] = DEMUCS_SOURCE
                    item["raw_reason"] = orig_reason
                else:
                    log.info("own-voice prompt %s: not recovered via Demucs vocals either (%s)", key, recovered.reason)
                    # Propagate newly revealed mixed-voice diagnosis so voice_split and stt.review see it
                    if recovered.reason and "mixed voices" in recovered.reason and (
                            not orig_reason or "mixed voices" not in orig_reason):
                        item["spans"] = vocal_spans
                        item["vectors"] = vocal_vectors
                        item["marks"] = vocal_marks
                        item["selection"] = recovered
                        item["raw_reason"] = orig_reason
        _release_vocals()
        used_demucs[0] = False

    # Pass 2: cut prompts (ClipModels loads after Demucs is already off the GPU) and write metadata/report.
    for item in prepared:
        target = item["target"]
        key, speaker = target.key, target.speaker
        spans = item["spans"]
        marks = item["marks"]
        selection = item["selection"]
        audio_source = item["audio_source"]
        raw_reason = item["raw_reason"]
        wav, meta = out_dir / f"{key}.wav", out_dir / f"{key}.json"
        total_speech_s = round(float(sum(b - a for a, b in spans)), 2)
        dropped_voice_s = round(float(sum(b - a for a, b in selection.dropped_voice)), 2)
        person = speaker_person(episode_dir, speaker)
        status: dict[str, Any] = {"status": "skipped", "reason": selection.reason, "dropped_voice_s": dropped_voice_s,
                                  "total_speech_s": total_speech_s, "degraded": selection.degraded,
                                  "acoustic_flags": list(selection.acoustic_flags), "person": person}
        if audio_source:
            status["audio_source"] = audio_source
        if raw_reason:
            status["raw_reason"] = raw_reason
        if target.sub_ranges is None:
            report[speaker] = status
        if selection.reason:
            why[key] = selection.reason
            continue
        if marks:  # by index: a span cut to max_s is no longer the tuple its marks were made for
            selection.acoustic_flags = sorted({str(f) for i in selection.chosen for f in marks[i].get("flags") or []})
        ranges = cut_ranges([s for s, _ in selection.kept])
        if not ranges:
            why[key] = status["reason"] = "no range long enough to cut"
            continue
        media_ranges = ranges  # the spans are media times already (words.json): no offset is added
        info: dict[str, Any] = {"version": FILE_VERSION, "ranges": media_ranges, "speaker": speaker, "person": person,
                                "seconds": round(selection.seconds, 2),
                                "cosines": [round(c, 3) for _, c in selection.kept],
                                "spans_total": len(spans), "spans_chosen": len(selection.kept),
                                "spans_dropped": len(selection.dropped_voice),
                                "spans_dropped_radio": len(selection.dropped_radio),
                                "text": prompt_text(words, speaker, [s for s, _ in selection.kept]),
                                "dropped_cosines": [round(c, 3) for _, c in selection.dropped], "reason": None,
                                "acoustic_flags": list(selection.acoustic_flags), "degraded": selection.degraded,
                                "dropped_voice_s": dropped_voice_s, "total_speech_s": total_speech_s}
        if target.sub_ranges is not None:
            info.update(subcluster=key, sub_ranges=[list(r) for r in target.sub_ranges])
        if audio_source:
            info["audio_source"] = audio_source
        if raw_reason:
            info["raw_reason"] = raw_reason
        stream = _media_stream(episode_dir)  # the stream in the show's language, when not the first
        if stream:
            info["audio_stream"] = stream  # the first stream keeps the metadata of earlier prompts
        fresh = not _reusable(meta, wav, media_ranges, person, stream)
        if fresh:
            models = models or ClipModels(cut_device)
            try:
                clip = make_manual_clip(media, media_ranges, wav, device=cut_device, text="", models=models,
                                        **({"stream": stream} if stream else {}))
            except (ValueError, FileNotFoundError) as error:
                why[key] = status["reason"] = f"the cut failed: {error}"
                continue
            info["seconds"] = round(_strip_tail(wav), 2)
            info["warnings"] = clip.warnings
            if info["seconds"] < min_s:
                why[key] = status["reason"] = (
                    f"only {info['seconds']:.1f} s of speech after the vocal separation (need {min_s:.1f} s)")
                wav.unlink(missing_ok=True)
                continue
            heard = _prompt_acoustic(wav)  # the cut prompt itself: echo and shouting only, never the radio band
            if heard is not None:
                info["acoustic_flags"] = sorted({*info["acoustic_flags"], *(str(f) for f in heard.get("flags") or [])})
            if info["degraded"]:
                log.warning("own-voice prompt %s: degraded (%s): no clean speech of this speaker in the episode",
                            key, info["degraded"])
            write_text_atomic(meta, json.dumps(info, ensure_ascii=False, indent=1) + "\n")
        else:  # the length of the cached prompt (after the vocal separation), not of the spans it was cut from
            cached = _cached(meta)
            info["seconds"] = float(cached.get("seconds") or info["seconds"])
            # what was heard in the cut prompt itself (echo, shouting) is known only from its json
            if isinstance(cached.get("acoustic_flags"), list):
                info["acoustic_flags"] = [str(f) for f in cached["acoustic_flags"]]
            if "degraded" in cached:
                info["degraded"] = cached["degraded"]
            if audio_source and cached.get("audio_source") != audio_source:
                cached["audio_source"] = audio_source
                if raw_reason:
                    cached["raw_reason"] = raw_reason
                write_text_atomic(meta, json.dumps(cached, ensure_ascii=False, indent=1) + "\n")
                info["audio_source"] = audio_source
            elif audio_source:
                info["audio_source"] = str(cached.get("audio_source") or audio_source)
        prompts[key] = wav
        status.update(status="built", reason=None, degraded=info.get("degraded"),
                      acoustic_flags=list(info.get("acoustic_flags") or []))
        via = f" via {info['audio_source']}" if audio_source else ""
        log.info("own-voice prompt %s%s%s: %.1f s from %d of %d spans (%d dropped as another voice, %d left out as "
                 "radio), cosines %.2f-%.2f", key, "" if fresh else " (reused)", via, info["seconds"],
                 len(selection.kept), len(spans), len(selection.dropped_voice), len(selection.dropped_radio),
                 min(c for _, c in selection.kept), max(c for _, c in selection.kept))
    if report:
        write_report(out_dir, report, cues_sha1)
    return prompts


def write_report(out_dir: Path, speakers: dict[str, dict[str, Any]], cues_sha1: str | None = None) -> None:
    """Merge ``speakers`` into ``<out_dir>/report.json`` (``{"cues_sha1", "speakers": {sid: {...}}}``): a run over
    some speakers keeps the entries of the others.

    ``cues_sha1`` (``stt.acoustic.cues_fingerprint`` of the subtitles) ties the report to one set of cues: a report
    with another or no fingerprint was made for other subtitles, where the same ``Sxx`` may be another person, so its
    entries are dropped. An unchanged report is not written again (``stt.run`` redoes ``review.json`` when this file
    is newer)."""
    path = out_dir / REPORT
    old = _cached(path)
    merged: dict[str, Any] = {}
    if isinstance(old.get("speakers"), dict) and (cues_sha1 is None or old.get("cues_sha1") == cues_sha1):
        merged = dict(old["speakers"])
    merged.update(speakers)
    data: dict[str, Any] = {"cues_sha1": cues_sha1 if cues_sha1 is not None else old.get("cues_sha1"),
                            "speakers": merged}
    if data["cues_sha1"] is None:
        del data["cues_sha1"]
    if data == old:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=1) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def russian_sample(episode_dir: Path, speaker: str, prompt_wav: Path, *, takes: int, recognizer: Any, embedder: Any,
                   run_worker: Callable[[list[dict[str, Any]], Path], list[dict[str, Any]]] | None = None,
                   reasons: dict[str, str] | None = None, source_lang: str = "en",
                   key: str | None = None, min_similarity: float | None = MIN_SIMILARITY) -> Path | None:
    """The Russian sample of a speaker's prompt: ``<prompt>.ru.wav`` (+ ``.ru.txt``), None when it cannot be made.

    The text is the Russian translation (``subs.ru.json``) of the lines the prompt was cut from. X-Voice makes
    ``takes`` takes of it in the prompt's voice (``run_worker``, default ``stt.ru_samples.run_worker``); the best one
    (``select_take``: few recognition errors, then the most similar voice) is kept. The ``sample`` block of
    ``<prompt>.json`` holds the text, the take's scores and the prompt's hash: the same prompt and text later reuse the
    sample without running X-Voice. The reason of a failure goes to ``reasons[speaker]`` (when given).
    ``source_lang`` is the language of the prompt (``show.source_lang``, any case): the takes are also ranked by how
    close their manner is to the prompt's (``en_manner`` of ``ru_samples.score_take``), with the tempo only for an
    English prompt; a sample made for another language is made again. A best take outside the clean gates
    (``ru_samples.degraded_reasons``) is still kept, marked ``degraded``. The prompt's ``ranges`` and the rows of
    ``subs.ru.json`` are both media times, so they are compared as they are. ``key``: the name of the prompt in
    ``reasons`` and the log when it is not the whole speaker's (a ``subcluster_id``); the text still comes from the
    real ``speaker``'s lines inside the prompt's ranges.

    Takes under the hard quality floor (``ru_samples.take_floor_failures`` with ``min_similarity``; None leaves the
    similarity unchecked) are never kept. Without a take over it the old sample and its text are removed and the failure
    goes to the ``sample`` block (``failed``, the best rejected take's scores, ``floor_version``, ``min_similarity``):
    the same prompt, text, person, language and floor later fail at once, without running X-Voice. A cached sample
    whose scores are under the floor is made again."""
    import librosa
    import soundfile as sf

    from stt import ru_samples

    run_worker = run_worker or ru_samples.run_worker
    source_lang = ru_samples.normal_lang(source_lang)

    name = key or speaker

    def fail(reason: str) -> None:
        if reasons is not None:
            reasons[name] = reason

    meta_path = prompt_wav.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rows = json.loads((episode_dir / "subs.ru.json").read_text(encoding="utf-8"))  # media times, as the ranges
    person = meta.get("person") or speaker_person(episode_dir, speaker)
    text = ru_samples.russian_text(rows, {"pieces": [(float(a), float(b)) for a, b in meta["ranges"]],
                                          "speaker": speaker, **{k: v for k, v in person.items() if k != "identity"}})
    if not text:
        fail("no Russian text")
        return None
    sample, text_path = prompt_wav.with_suffix(".ru.wav"), prompt_wav.with_suffix(".ru.txt")
    prompt_hash = _sha256(prompt_wav)
    old = meta.get("sample") or {}
    same_input = (old.get("prompt_sha256") == prompt_hash and old.get("text") == text
                  and same_person(old.get("person"), person) and str(old.get("source_lang") or "en") == source_lang)
    if same_input and not old.get("failed") and sample.is_file() and text_path.is_file():
        floor = ru_samples.take_floor_failures(old, min_similarity=min_similarity, require_metrics=False)
        if not floor:
            log.info("own-voice sample %s: reused", name)
            return sample
        sample.unlink(missing_ok=True)
        text_path.unlink(missing_ok=True)
        log.warning("own-voice sample %s: the cached sample is under the quality floor (%s), removed and made again",
                    name, ", ".join(floor))
    if (same_input and old.get("failed") and old.get("floor_version") == ru_samples.FLOOR_VERSION
            and old.get("min_similarity") == min_similarity):
        sample.unlink(missing_ok=True)
        text_path.unlink(missing_ok=True)
        log.info("own-voice sample %s: failed before (%s), X-Voice not run again", name, old["failed"])
        fail(str(old["failed"]))
        return None
    lang: dict[str, Any] = {} if source_lang == "en" else {"source_lang": source_lang}
    with tempfile.TemporaryDirectory(dir=prompt_wav.parent) as tmp_name:
        tmp = Path(tmp_name)
        items = [{"ref_wav": str(prompt_wav.resolve()), "text": text, "out_wav": str(tmp / f"{seed}.wav"), "seed": seed}
                 for seed in range(takes)]
        try:
            for result in run_worker(items, tmp):
                if result.get("error"):
                    log.warning("own-voice sample %s: %s: %s", name, Path(result["out_wav"]).name, result["error"])
        except (SystemExit, RuntimeError) as error:
            fail(f"X-Voice failed: {error}")
            return None
        english, _ = librosa.effects.trim(ru_samples._read_mono(prompt_wav, 16_000), top_db=40)
        reference_print = embedder.batch(ru_samples._windows(english)).mean(axis=0)
        reference_print = reference_print / np.linalg.norm(reference_print)
        # the syllable count is English: a prompt in another language gets no text, hence no tempo
        en_manner = measure_speech_manner(english, 16_000, str(meta.get("text") or "") if source_lang == "en" else "")
        scored: list[dict[str, Any]] = []
        for seed in range(takes):
            path = tmp / f"{seed}.wav"
            if path.exists() and (one := ru_samples.score_take(path, text, recognizer, embedder, reference_print,
                                                               en_manner, **lang)):
                scored.append({"take": seed, **one})
    log.debug("own-voice sample %s takes: %s", name,
              [(t["take"], t["cer"], t["similarity"], t["speech_s"]) for t in scored])
    best = ru_samples.select_take(scored, min_similarity=min_similarity)
    if best is None:  # no take, or none over the quality floor
        sample.unlink(missing_ok=True)  # a sample of another prompt would clone the wrong voice
        text_path.unlink(missing_ok=True)
        reason = ("no usable X-Voice take" if not scored
                  else ru_samples.floor_failure_reason(scored, min_similarity=min_similarity))
        if scored:
            # Cache deterministic floor rejections only; transient worker/OOM errors (scored == []) must retry on rerun
            rejected = ru_samples.best_rejected(scored)
            stats = ru_samples.rejected_stats(rejected, min_similarity=min_similarity)
            meta["sample"] = {"failed": reason, "takes": len(scored), "prompt_sha256": prompt_hash, "person": person,
                              "source_lang": source_lang, "text": text, "floor_version": FLOOR_VERSION,
                              "min_similarity": min_similarity, **stats}
            write_text_atomic(meta_path, json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
        elif "sample" in meta:  # drop stale/below-floor cached sample metadata so next run retries cleanly
            meta.pop("sample", None)
            write_text_atomic(meta_path, json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
        log.warning("own-voice sample %s: %s", name, reason)
        fail(reason)
        return None
    sf.write(str(sample), ru_samples.finish(best.pop("audio")), ru_samples.RATE, subtype="PCM_16")
    write_text_atomic(text_path, text + "\n")
    meta["sample"] = {"text": text, "take": best["take"], "cer": best["cer"], "similarity": best["similarity"],
                      "speech_s": best["speech_s"], "takes": len(scored), "prompt_sha256": prompt_hash,
                      "person": person, "source_lang": source_lang,
                      **({"manner_similarity": best["manner_similarity"]}
                         if best.get("manner_similarity") is not None else {})}
    if weak := ru_samples.degraded_reasons(best, min_similarity=min_similarity):
        meta["sample"].update(degraded=True, degraded_reasons=weak)
        log.warning("own-voice sample %s: degraded take kept (%s)", name, ", ".join(weak))
    write_text_atomic(meta_path, json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    log.info("own-voice sample %s: take %d of %d, CER %.1f%%, similarity %.3f, %.1f s: %s", name, best["take"],
             len(scored), 100 * best["cer"], best["similarity"], best["speech_s"], text)
    return sample


def config_min_similarity(config: dict[str, Any], given: float | None = None) -> float:
    """The similarity floor of the Russian samples: ``given``, else ``own_voice.min_similarity`` of ``config``, else
    ``stt.ru_samples.MIN_SIMILARITY``."""
    if given is not None:
        return float(given)
    value = config.get("min_similarity")
    return float(value) if value is not None else MIN_SIMILARITY


def build_voices(episode_dir: Path, speakers: list[str], config: dict[str, Any], device: str = "cuda",
                 reasons: dict[str, str] | None = None, source_lang: str = "en",
                 embedder: Any = None, min_similarity: float | None = None) -> dict[str, Path]:
    """``{speaker id: Russian sample WAV}`` for the speakers that got a clean prompt and a usable sample.

    ``config`` is ``voiceover.engines.f5.own_voice`` (``min_s``, ``max_s``, ``takes``). The speech recognizer and the
    voice embedder are loaded once, and only when a prompt is there (an ``embedder`` given by the caller is used
    instead). Speakers left out get their reason in ``reasons``. ``source_lang`` is the language of the original
    speech (``show.source_lang``). ``min_similarity``: the samples' similarity floor (default
    ``config["min_similarity"]``, else ``stt.ru_samples.MIN_SIMILARITY``; ``config_min_similarity``)."""
    from stt.refine_speakers import make_embedder
    from voiceover.speech_check import Recognizer

    why = reasons if reasons is not None else {}
    embedder = embedder or make_embedder("resnet293-ft", device)
    prompts = build_prompts(episode_dir, speakers, config, device, why, embedder)
    floor = config_min_similarity(config, min_similarity)
    recognizer: Any = None
    voices: dict[str, Path] = {}
    for speaker, prompt in prompts.items():
        recognizer = recognizer or Recognizer(device)
        sample = russian_sample(episode_dir, speaker, prompt, takes=int(config.get("takes", 6)),
                                recognizer=recognizer, embedder=embedder, reasons=why, source_lang=source_lang,
                                min_similarity=floor)
        if sample is not None:
            voices[speaker] = sample
    return voices


def build_subcluster_voices(episode_dir: Path, targets: Sequence[tuple[str, Sequence[Span]]], config: dict[str, Any],
                            device: str = "cuda", reasons: dict[str, str] | None = None, source_lang: str = "en",
                            embedder: Any = None, audio: np.ndarray | None = None,
                            min_similarity: float | None = None) -> dict[str, Path]:
    """``{subcluster id: Russian sample WAV}`` for parts of mixed speakers (``(real speaker id, cue ranges in media
    seconds)``, ``stt.voice_split``): the prompt of each part is cut like a speaker's (``build_subcluster_prompts``),
    then its Russian sample is made from the real speaker's lines inside the prompt's ranges (``russian_sample``).
    Files: ``own_voice/<sid>@<first start ms>.wav / .json / .ru.wav / .ru.txt``; a rerun with the same ranges reuses
    them. Parts left out get their reason in ``reasons`` under their subcluster id. Models load once, when needed.
    ``min_similarity`` as in ``build_voices``."""
    from voiceover.speech_check import Recognizer

    why = reasons if reasons is not None else {}
    if embedder is None:
        from stt.refine_speakers import make_embedder

        embedder = make_embedder("resnet293-ft", device)
    prompts = build_subcluster_prompts(episode_dir, targets, config, device, why, embedder, audio=audio)
    speaker_of = {subcluster_id(speaker, ranges): speaker for speaker, ranges in targets if ranges}
    floor = config_min_similarity(config, min_similarity)
    recognizer: Any = None
    voices: dict[str, Path] = {}
    for key, prompt in prompts.items():
        recognizer = recognizer or Recognizer(device)
        sample = russian_sample(episode_dir, speaker_of[key], prompt, takes=int(config.get("takes", 6)),
                                recognizer=recognizer, embedder=embedder, reasons=why, source_lang=source_lang,
                                key=key, min_similarity=floor)
        if sample is not None:
            voices[key] = sample
    return voices
