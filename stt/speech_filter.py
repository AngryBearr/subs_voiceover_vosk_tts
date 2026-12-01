"""ASR hallucination/music filtering and speech-onset alignment for unaligned word timestamps.

Two problems show up when a show runs without subtitles or without a forced aligner (anime on
Japanese Whisper, or English ``fast`` mode):

1. ``filter_segments`` drops stock Whisper hallucinations ("Thank you for watching", "by H.",
   "ご視聴ありがとうございました", "それではまた") when they sit in silence, at the episode edges,
   or inside music/singing windows (high diarized vocal activity with almost no recognized words,
   typical of anime OP/ED without chapter markers), plus zero-diarization low-confidence ghosts.
   With audio-tagger scores (``audio_tags``, see ``stt.acoustic.AudioTagger``) sung lines are confirmed by
   the audio itself (``singing_only``) and speech over loud music is protected from the music rule.
2. ``snap_words_to_speech`` tightens raw Whisper cross-attention word timestamps against
   diarization turns and (optionally) audio RMS energy: it repairs words stretched backwards across
   pauses, trims empty tails, and shifts premature leading words forward to the real speech onset so
   the Russian voice-over does not start before the character speaks.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from stt.diarize import Diarization, Turn
from stt.types import Segment, Word

# Known Whisper boilerplate hallucinations across Japanese, English, and Russian.
# Never dropped unconditionally: only when isolated (silence / low speech density / video edge).
_STOCK_PATTERNS = (
    re.compile(r"ご視聴ありがとうございました"),
    re.compile(r"チャンネル登録"),
    re.compile(r"それではまた"),
    re.compile(r"最後までご視聴"),
    re.compile(r"高評価"),
    re.compile(r"お疲れ様でした"),
    re.compile(r"^\s*字幕"),
    re.compile(r"^\s*thanks?\s+(?:you\s+)?for\s+watching\b", re.I),
    re.compile(r"^\s*thank\s+you\s+for\s+watching\b", re.I),
    re.compile(r"^\s*(?:please\s+)?subscribe\b", re.I),
    re.compile(r"^\s*(?:subtitles?|captions?|transcribed)\s+by\b", re.I),
    re.compile(r"^\s*by\s+[a-z]\.?\s*$", re.I),
    re.compile(r"amara\.org", re.I),
    re.compile(r"^\s*mbc\b", re.I),
    re.compile(r"^\s*спасибо\s+за\s+просмотр", re.I),
    re.compile(r"^\s*подписывайтесь\s+на\s+канал", re.I),
)
# Audio-tagger thresholds (AudioSet probabilities of the 6-10 s clip around a segment).
TAG_SPEECH_PROTECT = 0.25  # at least this much speech: never dropped as music (speech over music)
TAG_SPEECH_ABSENT = 0.20  # at most this much speech: a sung line can be confirmed
TAG_MUSIC_MIN = 0.45
TAG_SINGING_MIN = 0.05
MUSIC_CANDIDATE_WPS = 0.75  # recognized words per second of diarized voice below which a segment may be a song

_STRIP_PUNCT = re.compile(r"[\s.!?,。、！？…「」『』\"'()\[\]—–\-]+")


def is_stock_hallucination(text: str) -> bool:
    """Whether ``text`` matches a well-known Whisper boilerplate hallucination phrase."""
    stripped = text.strip()
    if not stripped:
        return False
    compact = _STRIP_PUNCT.sub("", stripped)
    return any(p.search(stripped) or (compact and p.search(compact)) for p in _STOCK_PATTERNS)


def _overlap_duration(turns: list[Turn], starts: list[float], max_len: float, start: float, end: float) -> float:
    """Seconds of ``[start, end]`` covered by at least one turn (``turns`` sorted by start, ``starts`` their starts).

    The union, not the sum: two people talking at once count once, so the result never exceeds ``end - start``.
    """
    if end <= start:
        return 0.0
    lo = bisect.bisect_left(starts, start - max_len)
    hi = bisect.bisect_right(starts, end)
    total = 0.0
    span_start: float | None = None
    span_end = 0.0
    for t in turns[lo:hi]:  # sorted by start, so the clipped spans come sorted too
        if t.end <= start or t.start >= end:
            continue
        s, e = max(start, t.start), min(end, t.end)
        if e <= s:
            continue
        if span_start is None:
            span_start, span_end = s, e
        elif s <= span_end:
            span_end = max(span_end, e)
        else:
            total += span_end - span_start
            span_start, span_end = s, e
    if span_start is not None:
        total += span_end - span_start
    return total


def _local_density(segments: Sequence[Segment], turns: list[Turn], window_s: float,
                   ) -> Callable[[Segment], tuple[float, float]]:
    """Function giving ``(local_diar_s, wps)`` of a segment: seconds of diarized voice within ``window_s`` around it
    and recognized words per such second (``turns`` sorted by start)."""
    t_starts = [t.start for t in turns]
    max_len = max((t.end - t.start for t in turns), default=0.0)
    all_words = sorted((w for s in segments for w in s.words), key=lambda w: w.start)
    w_starts = [w.start for w in all_words]
    w_max_len = max((w.end - w.start for w in all_words), default=0.0)

    def density(seg: Segment) -> tuple[float, float]:
        w0, w1 = max(0.0, seg.start - window_s), seg.end + window_s
        local_diar_s = _overlap_duration(turns, t_starts, max_len, w0, w1)
        lo_w = bisect.bisect_left(w_starts, w0 - w_max_len)
        hi_w = bisect.bisect_right(w_starts, w1)
        local_words = sum(1 for k in range(lo_w, hi_w) if all_words[k].end > w0 and all_words[k].start < w1)
        return local_diar_s, local_words / max(local_diar_s, 1.0)

    return density


def music_candidate_indices(
    segments: Sequence[Segment],
    diarization: Diarization,
    *,
    window_s: float = 15.0,
    min_music_diar_s: float = 8.0,
    max_candidate_wps: float = MUSIC_CANDIDATE_WPS,
) -> list[int]:
    """Positions in ``segments`` that may be singing: a long diarized vocal span with few recognized words.

    These are the only segments worth sending to the audio tagger; ``filter_segments`` measures them the same way.
    """
    turns = sorted(diarization.turns, key=lambda t: t.start)
    if not segments or not turns:
        return []
    density = _local_density(segments, turns, window_s)
    found: list[int] = []
    for idx, seg in enumerate(segments):
        local_diar_s, wps = density(seg)
        if local_diar_s >= min_music_diar_s and wps < max_candidate_wps:
            found.append(idx)
    return found


def filter_segments(
    segments: list[Segment],
    diarization: Diarization,
    duration_s: float,
    *,
    allow_music: bool = True,
    reference_segments: list[Segment] | None = None,
    audio_tags: Mapping[int, Mapping[str, float]] | None = None,
    window_s: float = 15.0,
    min_music_diar_s: float = 8.0,
    max_music_wps: float = 0.45,
    max_music_words: int = 5,
    music_max_score: float = 0.65,
    max_ghost_words: int = 3,
    ghost_score: float = 0.50,
    edge_s: float = 15.0,
) -> tuple[list[Segment], list[dict[str, Any]]]:
    """Drop music/singing fragments and isolated Whisper hallucinations; return ``(kept, dropped_report)``.

    ``music_singing`` only fires when ``allow_music`` is true AND the short fragment inside a long
    diarized vocal span has both very low word density and low ASR word confidence
    (``mean_score < music_max_score``), so genuine slow high-confidence dialogue is never removed.
    When ``segments`` come from forced alignment (no per-word ASR scores), pass ``reference_segments``
    from Whisper so confidence is still measured accurately (allowing safe music/ghost filtering on
    Survivor/TAR ``accurate`` runs too).

    ``audio_tags[i]`` holds the audio-tagger scores of ``segments[i]`` (``speech``, ``music``, ``singing``, ...).
    A tagged segment with ``speech >= 0.25`` is never dropped as music (dialogue over a soundtrack); one without
    speech but with music is dropped as ``singing_only`` even when the ASR was confident about the lyrics. Other
    tagger classes (``radio_tv``, ``scream``, ``crowd``) never drop anything. Untagged segments keep the
    ``music_singing`` heuristic unchanged.
    """
    turns = sorted(diarization.turns, key=lambda t: t.start)
    if not segments:
        return [], []
    if not turns:
        # Without diarization we only drop stock phrases sitting at the very start/end of the media.
        kept_no_diar: list[Segment] = []
        dropped_no_diar: list[dict[str, Any]] = []
        for seg in segments:
            at_edge = seg.start < edge_s or (duration_s > 0 and seg.end > duration_s - edge_s)
            if is_stock_hallucination(seg.text) and at_edge and len(seg.words) <= 6:
                dropped_no_diar.append({"start": seg.start, "end": seg.end, "text": seg.text,
                                        "reason": "stock_hallucination_edge"})
            else:
                kept_no_diar.append(seg)
        return kept_no_diar, dropped_no_diar

    t_starts = [t.start for t in turns]
    max_len = max((t.end - t.start for t in turns), default=0.0)
    density = _local_density(segments, turns, window_s)

    ref_words = sorted(
        (w for s in (reference_segments or ()) for w in s.words if w.score is not None),
        key=lambda w: w.start,
    )
    ref_starts = [w.start for w in ref_words]
    ref_max_len = max((w.end - w.start for w in ref_words), default=0.0)

    kept: list[Segment] = []
    dropped: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments):
        st, en = seg.start, seg.end
        seg_dur = max(en - st, 1e-3)
        ov = _overlap_duration(turns, t_starts, max_len, st, en)
        ov_ratio = ov / seg_dur
        local_diar_s, wps = density(seg)
        scores = [w.score for w in seg.words if w.score is not None]
        if not scores and ref_words:
            lo_r = bisect.bisect_left(ref_starts, st - ref_max_len)
            hi_r = bisect.bisect_right(ref_starts, en)
            scores = [ref_words[k].score for k in range(lo_r, hi_r)
                      if ref_words[k].end > st and ref_words[k].start < en and ref_words[k].score is not None]
        mean_score = float(sum(scores) / len(scores)) if scores else None
        n_words = len(seg.words) if seg.words else len(seg.text.split())
        at_edge = st < edge_s or (duration_s > 0 and en > duration_s - edge_s)

        music_heuristic = (
            allow_music
            and local_diar_s >= min_music_diar_s
            and wps < max_music_wps
            and n_words <= max_music_words
            and mean_score is not None
            and mean_score < music_max_score
        )
        tags = audio_tags.get(idx) if audio_tags and allow_music else None
        tag_report: dict[str, float] = {}
        music_reason: str | None = "music_singing" if music_heuristic else None
        if tags is not None:
            p_speech = float(tags.get("speech") or 0.0)
            p_music = float(tags.get("music") or 0.0)
            p_singing = float(tags.get("singing") or 0.0)
            p_scream = float(tags.get("scream") or 0.0)
            tag_report = {"ast_speech": round(p_speech, 3), "ast_music": round(p_music, 3),
                          "ast_singing": round(p_singing, 3)}
            if p_speech >= TAG_SPEECH_PROTECT:
                music_reason = None  # speech over music: the tagger hears talking, the line stays
            elif (
                local_diar_s >= min_music_diar_s
                and wps < MUSIC_CANDIDATE_WPS
                and p_speech <= TAG_SPEECH_ABSENT
                and p_scream < 0.25
                and ((p_music >= TAG_MUSIC_MIN and p_singing >= TAG_SINGING_MIN) or p_singing >= 0.25)
            ):
                music_reason = "singing_only"
            # otherwise the tagger is unsure or hears no singing: only the unchanged heuristic may drop the line

        reason: str | None = None
        if is_stock_hallucination(seg.text) and (
            ov_ratio < 0.15 or wps < 0.70 or (at_edge and n_words <= 6)
        ):
            reason = "stock_hallucination"
        elif music_reason is not None:
            reason = music_reason
        elif ov_ratio == 0.0 and n_words <= max_ghost_words and mean_score is not None and mean_score < ghost_score:
            reason = "no_diar_low_conf"

        if reason is not None:
            dropped.append({
                "start": round(st, 3),
                "end": round(en, 3),
                "text": seg.text,
                "reason": reason,
                "ov_ratio": round(ov_ratio, 3),
                "local_diar_s": round(local_diar_s, 2),
                "wps": round(wps, 3),
                "mean_score": round(mean_score, 3) if mean_score is not None else None,
                **(tag_report if reason in ("singing_only", "music_singing") else {}),
            })
        else:
            kept.append(seg)
    return kept, dropped


def _energy_onset(audio: np.ndarray, sample_rate: int, start_s: float, end_s: float) -> float:
    """First time in ``[start_s, end_s]`` where 20 ms RMS energy rises above speech floor (with 40 ms pre-pad)."""
    i0 = max(0, int(start_s * sample_rate))
    i1 = min(len(audio), int(end_s * sample_rate))
    win = max(1, int(0.02 * sample_rate))
    n = (i1 - i0) // win
    if n < 2:
        return start_s
    frames = audio[i0 : i0 + n * win].reshape(n, win)
    rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1))
    peak = float(np.percentile(rms, 90))
    if peak < 1e-4:
        return end_s
    floor = max(0.01, peak * 0.15)
    above = np.where(rms >= floor)[0]
    if not len(above):
        return end_s
    return max(start_s, start_s + int(above[0]) * 0.02 - 0.04)


def _overlapping(turns: list[Turn], starts: list[float], max_len: float, start: float, end: float) -> list[Turn]:
    lo = bisect.bisect_left(starts, start - max_len)
    hi = bisect.bisect_right(starts, end)
    return [t for t in turns[lo:hi] if t.end > start and t.start < end]


def snap_words_to_speech(
    words: list[Word],
    diarization: Diarization,
    audio: np.ndarray | None = None,
    *,
    sample_rate: int = 16000,
    phrase_gap_s: float = 0.25,
) -> tuple[list[Word], dict[str, int]]:
    """Tighten unaligned Whisper word timestamps against diarization turns and audio energy.

    Fixes three common Whisper cross-attention errors:
    1. A single word stretched across a silent pause (``start`` glued to the previous utterance).
    2. A trailing word stretched past the end of speech into silence.
    3. 1–3 leading words of an utterance placed before the real speech onset (``diarization`` / RMS).
    """
    turns = sorted(diarization.exclusive or diarization.turns, key=lambda t: t.start)
    stats = {"words_snapped": 0, "tails_trimmed": 0, "phrases_shifted": 0}
    if not words or not turns:
        return list(words), stats

    t_starts = [t.start for t in turns]
    max_len = max((t.end - t.start for t in turns), default=0.0)

    # Pass 1: tighten individual words stretched across diarization boundaries.
    snapped: list[Word] = []
    for w in words:
        if w.source == "ocr":
            snapped.append(w)
            continue
        s, e = w.start, w.end
        ov = _overlapping(turns, t_starts, max_len, s, e)
        if ov:
            if e - s > 0.45:
                tail_turns = [t for t in ov if t.end > e - 0.30]
                if tail_turns and tail_turns[-1].start > s + 0.15:
                    s = min(tail_turns[-1].start, e - 0.05)
                    stats["words_snapped"] += 1
                elif ov[0].start > s + 0.12:
                    s = min(ov[0].start, e - 0.05)
                    stats["words_snapped"] += 1
                if ov[-1].end < e - 0.45 and ov[-1].end > s + 0.02:
                    e = ov[-1].end + 0.08
                    stats["tails_trimmed"] += 1
            elif ov[0].start > s + 0.12 and ov[0].start < e - 0.04:
                s = ov[0].start
                stats["words_snapped"] += 1
        if snapped and s < snapped[-1].end and e > snapped[-1].end:
            s = snapped[-1].end
        snapped.append(replace(w, start=round(s, 3), end=round(max(e, s + 0.02), 3)))

    # Pass 2: shift premature leading words of each phrase forward to real speech onset.
    phrases: list[list[int]] = []
    for idx, w in enumerate(snapped):
        if not phrases or w.source == "ocr" or snapped[phrases[-1][-1]].source == "ocr":
            phrases.append([idx])
        elif w.start - snapped[phrases[-1][-1]].end > phrase_gap_s:
            phrases.append([idx])
        else:
            phrases[-1].append(idx)

    for idxs in phrases:
        first_w = snapped[idxs[0]]
        if first_w.source == "ocr":
            continue
        p_start = first_w.start
        p_end = max(snapped[i].end for i in idxs)
        ov = _overlapping(turns, t_starts, max_len, p_start, p_end)
        if not ov:
            continue
        d0 = min(t.start for t in ov)
        d1 = max(t.end for t in ov)

        target_start = p_start
        if d0 > p_start + 0.12 and d0 < p_end - 0.06:
            # DiariZen separates speech from background music/noise better than raw RMS energy.
            target_start = d0
        if audio is not None and p_end - target_start > 0.25:
            onset = _energy_onset(audio, sample_rate, target_start, min(p_end, target_start + 1.2))
            if onset > target_start + 0.18 and onset < p_end - 0.08:
                target_start = onset

        if target_start > p_start + 0.10:
            # Find how many leading words sit before target_start and compress them into [target_start, anchor].
            lead = [i for i in idxs if snapped[i].start < target_start]
            if lead and len(lead) <= 4:
                anchor = max(snapped[lead[-1]].end, target_start + 0.04 * len(lead))
                next_i = lead[-1] + 1
                if next_i in idxs and snapped[next_i].start >= target_start + 0.04 * len(lead):
                    anchor = snapped[next_i].start
                anchor = min(anchor, p_end)
                if anchor > target_start:
                    step = (anchor - target_start) / len(lead)
                    for k, i in enumerate(lead):
                        ns = round(target_start + k * step, 3)
                        ne = round(max(ns + 0.02, target_start + (k + 1) * step), 3)
                        snapped[i] = replace(snapped[i], start=ns, end=ne)
                    stats["phrases_shifted"] += 1

        # Trim phrase tail if the final word extends far past the last diarization turn.
        last_i = idxs[-1]
        if snapped[last_i].end > d1 + 0.45 and d1 > snapped[last_i].start + 0.02:
            snapped[last_i] = replace(snapped[last_i], end=round(d1 + 0.10, 3))
            stats["tails_trimmed"] += 1

    # Pass 3: contiguous non-overlapping words sitting inside a diarization gap right before a new turn
    # (e.g. speaker switch with 0 ASR gap), shifted forward monotonically onto the turn onset.
    i = 0
    while i < len(snapped):
        if snapped[i].source == "ocr" or _overlapping(turns, t_starts, max_len, snapped[i].start, snapped[i].end):
            i += 1
            continue
        pos = bisect.bisect_left(t_starts, snapped[i].start)
        if pos >= len(turns):
            i += 1
            continue
        nxt = turns[pos]
        j = i
        while (
            j < len(snapped)
            and j - i < 4
            and snapped[j].source != "ocr"
            and snapped[j].end <= nxt.start
            and not _overlapping(turns, t_starts, max_len, snapped[j].start, snapped[j].end)
        ):
            j += 1
        if (
            j > i
            and j < len(snapped)
            and snapped[j].source != "ocr"
            and 0.0 < nxt.start - snapped[i].start <= 0.65
            and snapped[j].end > nxt.start
            and snapped[j].start - snapped[j - 1].end <= phrase_gap_s
        ):
            anchor = max(snapped[j].start, nxt.start + 0.04 * (j - i))
            anchor = min(anchor, snapped[j].end)
            if anchor > nxt.start:
                step = (anchor - nxt.start) / (j - i)
                for k in range(i, j):
                    ns = round(nxt.start + (k - i) * step, 3)
                    ne = round(max(ns + 0.02, nxt.start + (k - i + 1) * step), 3)
                    snapped[k] = replace(snapped[k], start=ns, end=ne)
                if snapped[j].start < snapped[j - 1].end:
                    snapped[j] = replace(
                        snapped[j],
                        start=snapped[j - 1].end,
                        end=max(snapped[j].end, round(snapped[j - 1].end + 0.02, 3)),
                    )
                stats["words_snapped"] += j - i
            i = j
        else:
            i += 1

    # Guarantee non-decreasing starts and valid durations for non-OCR words while leaving OCR times untouched.
    prev_non_ocr: float | None = None
    for idx, word in enumerate(snapped):
        if word.source == "ocr":
            continue
        if prev_non_ocr is not None and word.start < prev_non_ocr:
            ns = prev_non_ocr
            snapped[idx] = replace(word, start=ns, end=max(word.end, round(ns + 0.02, 3)))
        prev_non_ocr = snapped[idx].start

    return snapped, stats
