"""Dubbing script: which translated lines are voiced, and by which TTS voice.

    subs_env/bin/python -m stt.dub output/stt/ep01 [--voices female=49,male=56] [--interjections dense]
    subs_env/bin/python -m stt.dub output/stt/ep01 --voices female=ru_f1,male=ru_m5 --output dub.ru.teratts.json

Simultaneous speech is never voiced simultaneously: the ASR already yields one stream of
words (secondary voices under the main one are mostly not transcribed), cues follow each
other, and the voice-over timeline solver (`voiceover` package) keeps spoken lines from
colliding. This step removes what should not compete for that single stream: short
interjections/backchannels ("Yeah", "Wow", "Go, go!") on top of another speaker (`--interjections overlap`,
the default; `stt.crowd` can say them on a layer of their own) or also inside a rapid exchange (`dense`)
stay audible in the ducked original instead of being dubbed; `keep` voices them all, `all` none.

Lines the second recognition pass added where the first heard nothing (`fill` in the records, `stt.fill`:
shouts under music and crowd noise) are voiced by the generic voice of `--neutral-gender` (`--fill-voice
neutral`, the default: who shouts is a guess) or by their speaker's voice like any line (`--fill-voice speaker`).

Manual fixes from `corrections.json` in the folder (`stt.review` lists lines worth checking)
are applied first: `{"123": {"gender": "female"}, "130": {"speaker": "Julie McGee"},
"140": {"text": "..."}, "141": {"skip": true}}` (line numbers as in `subs.ru.srt`). A gender that differs
from the speaker's (a correction, or `gender_by_voice` from `stt.line_gender`) is voiced by the voice of that
gender, not by the speaker's own voice; a corrected gender wins over `gender_by_voice`.

Lines captioned on screen (`on_screen` in the records, set by `stt.transcribe`) are voiced by the engine's generic
voice of `--neutral-gender` (`--on-screen-voice neutral`), never by a speaker's own or the host's voice: the text
on screen is not the hero's utterance. `--on-screen-voice text` (the default) does not voice them at all: the Russian
on-screen text shows them and the original audio stays audible. `--on-screen-voice hero` voices them like any line.
A manual `speaker` or `gender` fix in `corrections.json` wins over `text` and `neutral`: the person decided.
An ASR line mostly under a caption is compared with the caption's text (`onscreen.ru.json`, `caption_copy`): when it
is the caption's own speech as the ASR heard it (a fragment of the caption's words, a near-verbatim second copy, or a
look-alike of a caption that has no line of its own), `text` mode does not voice it (the caption's Russian text shows
that moment) and `neutral` mode leaves it out when the caption has a line of its own, or says the caption's text
instead of what the ASR heard when it has none ("Should we do like being an angel?" -> "Should we do, like, name and
age and...", `caption_text` in the record). Any other line under a caption is another person talking next to it or
over it ("I appreciate that." after "You struck me as a Ryan.") and is voiced as heard in both modes: the official
subtitles of S48/S49 (which leave burned-in captions out) have 579 of the 925 lines `text` mode used to silence.
When the episode has official subtitles that fit it (`subs.source.en.srt`, `--subtitle-check`, on by default) they
decide instead of the text: a line under a caption that they have is voiced, a line they lack is the caption's
("I don't like being in the snow bathroom" under "I really needed this so badly"); `dub.report.json` says whether
they were used (`subtitles`).

Show profiles (`stt.shows`) add two policies. `--preserve-non-speech`: a line that only describes a sound
("[laughter]", "(applause)", "[DOOMSDAY ROARS]", "♪ ... ♪", or marked `non_speech`) is not voiced and keeps the original
sound (`skip_reason: "non_speech"`; `stt.crowd` never makes a shout of it); inline cues are taken out of the other lines
("[ШЁПОТОМ] Жить надоело?" says "Жить надоело?"). A text a person wrote in `corrections.json` is voiced as written,
also on a line taken for a sound. `--op-ed S-E,...` (seconds) / `--op-ed-file`:
lines mostly inside the opening / ending are not voiced (`skip_reason: "op_ed"`); no time is moved.

Writes `dub.ru.json` (or `--output`; voiced lines only, `voiceover` input format plus `speaker`,
`gender`, `voice` and `voice_assignment`: where the voice came from), `dub.ru.srt` and the report (skipped lines with
reasons, counts of the voice kinds): `--report`, else `dub.report.<engine>.json` for `--output dub.ru.<engine>.json`,
else `dub.report.json`; a per-engine report is also copied to `dub.report.json` for older readers.
"""

from __future__ import annotations

import argparse
import difflib
import logging
import re
import sys
from bisect import bisect_left
from collections import Counter
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any, Sequence

from stt.runner import load_json, save_json

log = logging.getLogger("stt.dub")

# Lexical content of a line made only of these words is an interjection or backchannel.
INTERJECTIONS = {
    "yeah", "yep", "yup", "uh", "um", "umm", "mm", "mmm", "mhm", "hmm", "huh", "oh", "ooh", "ah", "aah",
    "aw", "aww", "wow", "whoa", "woah", "woo", "woohoo", "yay", "yeehaw", "ha", "haha", "hahaha", "hey",
    "go", "come", "on", "lets", "let's", "my", "god", "gosh", "oops", "ugh", "ow", "ouch", "phew",
}  # fmt: skip
_TOKEN = re.compile(r"[a-z']+")
_ENGINE_OUTPUT = re.compile(r"^dub\.ru\.([^./\\]+)\.json$")
_ENGINE_REPORT = re.compile(r"^dub\.report\.([^./\\]+)\.json$")
LEGACY_REPORT = "dub.report.json"
MANUAL_SPEAKER = "manual_speaker:"


def is_interjection(text_en: str, max_words: int = 4) -> bool:
    words = _TOKEN.findall(text_en.lower())
    return 0 < len(words) <= max_words and all(w in INTERJECTIONS for w in words)


def parse_voices(spec: str) -> dict[str, int | str]:
    """'female=49,male=56[,unknown=56]' (Vosk ids) or 'female=ru_f1,male=ru_m5' (TeraTTS names) -> mapping;
    unknown defaults to the male voice."""
    voices: dict[str, int | str] = {k.strip(): int(v) if v.strip().isdigit() else v.strip()
                                    for k, v in (item.split("=") for item in spec.split(",") if item.strip())}
    if not {"female", "male"} <= voices.keys():
        raise ValueError("--voices needs female=<id>,male=<id>")
    voices.setdefault("unknown", voices["male"])
    return voices


CAPTION_PAD_S = 0.4  # a burned-in caption is shown a little before and after its speech
UNDER_CAPTION_SHARE = 0.3  # a line this much under captions on screen is compared with them (`caption_copy`)
# A line under a caption is the caption's own speech as the ASR heard it ("copy") when it is this similar to it
# (character similarity, `_similarity`). Measured on the lines of S48E01-E13 and S49E01-E10 under captions, labelled
# by the official subtitles (which leave burned-in captions out): these thresholds keep 571 of 579 lines the subtitles
# have and still find 89 of the 285 they lack (the rest are mostly backchannels the subtitles skip).
COPY_OF_OWN_SIMILARITY = 0.8  # the caption has a line of its own: only a near-verbatim second copy
COPY_SIMILARITY = 0.6  # the caption has no line of its own (a quieter voice the merge put aside): a look-alike...
COPY_ALIGNED_SIMILARITY = 0.4  # ...or a half look-alike said at the caption's time:
COPY_ALIGNED_IOU = 0.2  # sharing this much of their joint time span
CAPTION_LONGER_WORDS = 2  # an ASR line over twice the caption's words (+2) is other speech over a quiet caption
# The episode's official subtitles (`subs.source.en.srt`) leave the burned-in captions out, so they tell a line under a
# caption apart better than its text: a line they have is someone else's speech, a line they lack is the caption's own
# speech as the ASR heard it ("I don't like being in the snow bathroom" under "I really needed this so badly"), a
# fragment, laughter heard as words, or a backchannel the captioner skipped.
SUBTITLE_FOUND = 0.6  # this share of the line's words in the subtitles around it: they have the line
SUBTITLE_MISSING = 0.34  # below this share they lack it; in between the text decides (`caption_copy`)
# ...except a line of this many words that is unlike every caption it shares time with (character similarity below
# SUBTITLE_KEEP_UNLIKE): broadcast captions skip background talk ("Wes, can you bring that over here when you're done
# with it?", S29E07), so the text decides there too. S29E07 (fresh run, 56 lines under captions, read one by one):
# real lines lost 7 -> 3 (one-word pieces), copies voiced 0 -> 1 of 18; S48/S49: real lost 0 -> 0, lines the
# subtitles lack left out 280 -> 256 of 285 (the user's choice 13.11: a misheard copy now and then rather than lost
# context).
SUBTITLE_KEEP_WORDS = 4
SUBTITLE_KEEP_UNLIKE = 0.35
SUBTITLE_MARGIN_S = 1.5  # around the line, after moving the subtitles onto the recognized words
SUBTITLE_HAS_CAPTIONS = 0.3  # a file that writes out this share of the captions (3+ words) has their text too: S21E01
# archive 85% of them; S01, S02, S10, S48, S49 0-6%. Then a subtitle of 2+ words with SUBTITLE_CAPTION_SHARE of them in
# a caption it overlaps is that caption's text and proves nothing; in the other files such a subtitle is an answer
# that echoes the caption ("Yes, I definitely want to talk you." after "I want to talk to you.") and stays.
SUBTITLE_CAPTION_SHARE = 0.7
SUBTITLE_MIN_FIT = 0.7  # used only when they have this share of the other lines: S48/S49 0.94-0.99, S01 archive
# 0.91-0.99, online 0.87-0.93, subtitles shifted by 20 s still 0.98, another episode's subtitles 0.00.
# S48E01-E13 + S49E01-E10 with them: 0 of the 579 lines the subtitles have left out (text alone: 8), 282 of the 285
# they lack (text alone: 89).


def caption_items(folder: Path) -> list[dict[str, Any]]:
    """The burned-in captions: ``{start, end, text, text_ru}`` (seconds on the episode timeline, like the cues) from
    ``onscreen.ru.json`` (translated by the translate stage) or, without it, ``onscreen.json`` (``text_ru`` None)."""
    path = folder / "onscreen.ru.json"
    if not path.exists():
        path = folder / "onscreen.json"
    if not path.exists():
        return []
    data = load_json(path)
    items = data.get("items", []) if isinstance(data, dict) else data
    return [{"start": float(i["start"]), "end": float(i["end"]), "text": str(i.get("text") or ""),
             "text_ru": i.get("text_ru")} for i in items if i.get("kind") == "caption"]


def caption_spans(folder: Path) -> list[tuple[float, float]]:
    """(start, end) seconds of the burned-in captions (see ``caption_items``)."""
    return [(c["start"], c["end"]) for c in caption_items(folder)]


def _similarity(a: str, b: str) -> float:
    norm = lambda t: " ".join(_TOKEN.findall(t.lower()))  # noqa: E731
    return difflib.SequenceMatcher(None, norm(a), norm(b), autojunk=False).ratio()


def _shared_s(start: float, end: float, item: dict[str, Any]) -> float:
    """Seconds a line (start, end in seconds) shares with a caption shown ±CAPTION_PAD_S."""
    return min(end, item["end"] + CAPTION_PAD_S) - max(start, item["start"] - CAPTION_PAD_S)


def _has_own_line(item: dict[str, Any], captioned: list[tuple[float, float]]) -> bool:
    """Whether a caption has a line of its own: a captioned record (seconds) while it is on screen (±CAPTION_PAD_S)."""
    return any(a < item["end"] + CAPTION_PAD_S and b > item["start"] - CAPTION_PAD_S for a, b in captioned)


def caption_copy(text_en: str, start_ms: float, end_ms: float, items: list[dict[str, Any]],
                 captioned: list[tuple[float, float]], in_subtitles: float | None = None) -> dict[str, Any] | None:
    """The caption (``caption_items``) whose speech an ASR line is, as the ASR heard it; None when it is other speech.

    Only the captions the line shares time with (±CAPTION_PAD_S) count. ``in_subtitles``: the share of the line's
    words the official subtitles have around it (``subtitle_shares``), None without usable subtitles. A line they have
    (``SUBTITLE_FOUND``) is other speech; a line they lack (below ``SUBTITLE_MISSING``) is a copy of the caption it
    looks like or else shares the most time with, unless it is a longer line unlike every caption
    (``SUBTITLE_KEEP_WORDS``, ``SUBTITLE_KEEP_UNLIKE``). Otherwise the text decides: the line is a copy when every word of it
    is a word of those captions (a fragment, "to be" under "But we have to be..."), when it is a near-verbatim copy
    (``COPY_OF_OWN_SIMILARITY``), or, for a caption with no line of its own (``captioned``: seconds of the captioned
    records), when it looks like it (``COPY_SIMILARITY``) or half like it while said at its time
    (``COPY_ALIGNED_SIMILARITY``, ``COPY_ALIGNED_IOU``). Anything else is someone else talking next to the caption or
    over it: an answer ("I appreciate that." after "You struck me as a Ryan."), the host, a confessional."""
    start, end = start_ms / 1000, end_ms / 1000
    touching = sorted((c for c in items if _shared_s(start, end, c) > 0), key=lambda c: -_shared_s(start, end, c))
    words = _TOKEN.findall(text_en.lower())
    if not touching or not words or (in_subtitles is not None and in_subtitles >= SUBTITLE_FOUND):
        return None
    if in_subtitles is not None and in_subtitles < SUBTITLE_MISSING:
        alike = {id(c): _similarity(text_en, str(c["text"])) for c in touching}
        if len(words) < SUBTITLE_KEEP_WORDS or max(alike.values()) >= SUBTITLE_KEEP_UNLIKE:
            return next((c for c in touching if alike[id(c)] >= COPY_ALIGNED_SIMILARITY), touching[0])
    shown = {w for c in touching for w in _TOKEN.findall(str(c["text"]).lower())}
    if all(w in shown for w in words):
        return touching[0]
    for item in touching:
        similarity = _similarity(text_en, str(item["text"]))
        if similarity >= COPY_OF_OWN_SIMILARITY:
            return item
        if _has_own_line(item, captioned):
            continue
        joint = max(end, item["end"]) - min(start, item["start"])
        iou = max(0.0, min(end, item["end"]) - max(start, item["start"])) / max(joint, 1e-3)
        if similarity >= COPY_SIMILARITY or (similarity >= COPY_ALIGNED_SIMILARITY and iou >= COPY_ALIGNED_IOU):
            return item
    return None


_SPOKEN = {"gonna": "going to", "wanna": "want to", "gotta": "got to", "kinda": "kind of", "outta": "out of",
           "'cause": "because", "yup": "yep", "ok": "okay", "'em": "them"}


def spoken_tokens(text: str) -> list[str]:
    """Words as said, to compare a line with the subtitles: numbers spelled out ("100%" -> "one hundred percent"),
    "gonna" -> "going to"."""
    from num2words import num2words

    from stt.subtitles import tokens

    def spell(match: re.Match[str]) -> str:
        number = match.group(0).replace(",", "")
        try:
            return f" {num2words(float(number) if '.' in number else int(number))} "
        except (ValueError, OverflowError, NotImplementedError):
            return f" {number} "

    text = re.sub(r"\d+(?:[.,]\d+)*", spell, text.replace("%", " percent ").replace("’", "'"))
    return [part for word in tokens(text) for part in _SPOKEN.get(word, word).split()]


def subtitle_shares(records: list[dict[str, Any]], path: Path, words: Sequence[Any], offset_s: float = 0.0,
                    captions: Sequence[dict[str, Any]] = ()) -> tuple[dict[int, float], float, int]:
    """Per record index, the share of its English words (``text_en``) that the official subtitles at ``path`` have
    within SUBTITLE_MARGIN_S of it; the fit: the share of the lines of 3+ words, not captions, that they have
    (SUBTITLE_FOUND); and, when the file writes out the burned-in ``captions`` too (``caption_items``;
    SUBTITLE_HAS_CAPTIONS), how many of its subtitles were set aside as their text: only a subtitle that is not a
    caption shows someone else's line. Each subtitle is first moved onto the recognized ``words``
    (``stt.subtitles.local_offsets``: another cut of the episode moves them by a different amount per act);
    ``offset_s``: where the words' audio starts in the video."""
    from stt.subtitles import WordIndex, local_offsets, read_pieces

    pieces = [p for p in read_pieces(path) if p.tokens]
    shifts = local_offsets(pieces, WordIndex(words))
    spans = sorted((p.cue_start + tries[0] + offset_s, p.cue_end + tries[0] + offset_s, set(spoken_tokens(p.text)))
                   for p, tries in zip(pieces, shifts))
    shown = [(c["start"] - SUBTITLE_MARGIN_S, c["end"] + SUBTITLE_MARGIN_S, spoken_tokens(str(c["text"])))
             for c in captions]
    written = [sum(w in set().union(*(t for s, e, t in spans if s < b and e > a)) for w in said) / len(said)
               for a, b, said in shown if len(said) >= 3]  # how much of each caption the file writes out
    dropped = 0
    if written and sum(x >= SUBTITLE_FOUND for x in written) / len(written) >= SUBTITLE_HAS_CAPTIONS:
        # a subtitle may hold two captions at once (rolling broadcast captions: "come on, baby. That didn't work.")
        kept = [(s, e, t) for s, e, t in spans
                if len(t) < 2 or len(t & set().union(*(set(said) for a, b, said in shown if a < e and b > s)))
                < SUBTITLE_CAPTION_SHARE * len(t)]
        dropped, spans = len(spans) - len(kept), kept
    starts = [s for s, _, _ in spans]
    longest = max((e - s for s, e, _ in spans), default=0.0)
    shares: dict[int, float] = {}
    for rec in records:
        line = spoken_tokens(" ".join(rec.get("text_en") or []))
        if not line:
            continue
        lo, hi = rec["start"] / 1000 - SUBTITLE_MARGIN_S, rec["end"] / 1000 + SUBTITLE_MARGIN_S
        pool: set[str] = set().union(*(t for _, e, t in spans[bisect_left(starts, lo - longest):bisect_left(starts, hi)]
                                       if e > lo))
        shares[rec["index"]] = sum(t in pool for t in line) / len(line)
    lines = [r["index"] for r in records
             if not r.get("on_screen") and len(_TOKEN.findall(" ".join(r.get("text_en") or []).lower())) >= 3]
    fit = sum(shares.get(i, 0.0) >= SUBTITLE_FOUND for i in lines) / len(lines) if lines else 0.0
    return shares, fit, dropped


def folder_subtitle_shares(folder: Path, records: list[dict[str, Any]],
                           captions: Sequence[dict[str, Any]] = ()) -> tuple[dict[int, float] | None, dict[str, Any]]:
    """``subtitle_shares`` of an episode folder (``subs.source.en.srt`` on the recognized ``words.json``) and what was
    found for ``dub.report.json``; the shares are None without subtitles or when they do not fit (SUBTITLE_MIN_FIT)."""
    path, words_path = folder / "subs.source.en.srt", folder / "words.json"
    if not path.exists() or not words_path.exists():
        return None, {"used": False, "why": "no subtitles" if not path.exists() else "no words.json"}
    from stt.types import Word

    source = load_json(folder / "source.json") if (folder / "source.json").exists() else {}
    fields = Word.__dataclass_fields__
    words = [Word(**{k: v for k, v in w.items() if k in fields}) for w in load_json(words_path)]
    shares, fit, dropped = subtitle_shares(records, path, words, float(source.get("start") or 0.0), captions)
    info: dict[str, Any] = {"used": fit >= SUBTITLE_MIN_FIT, "fit": round(fit, 3), "caption_subtitles": dropped}
    if not info["used"]:
        info["why"] = f"they have only {fit:.0%} of the lines (another cut or episode?)"
    return (shares if info["used"] else None), info


def under_captions(start_ms: float, end_ms: float, captions: list[tuple[float, float]],
                   share: float = UNDER_CAPTION_SHARE, pad_s: float = CAPTION_PAD_S) -> bool:
    """Whether at least ``share`` of a line falls while a caption is on screen: then it may be the caption's own speech
    as the ASR heard it, which ``caption_copy`` decides. A long line that only touches a caption is never one."""
    start, end = start_ms / 1000, end_ms / 1000
    covered = sum(max(0.0, min(end, ce + pad_s) - max(start, cs - pad_s)) for cs, ce in captions)
    return covered > 0 and covered / max(end - start, 1e-3) >= share


def plan(
    records: list[dict[str, Any]],
    voices: dict[str, int | str],
    *,
    interjections: str = "overlap",
    dense_gap_ms: int = 1000,
    skip: set[int] | frozenset[int] = frozenset(),
    speaker_voices: dict[str, int | str] | None = None,
    on_screen_voice: str = "text",
    neutral_gender: str = "male",
    corrected: set[int] | frozenset[int] = frozenset(),
    captions: list[tuple[float, float]] | None = None,
    fill_voice: str = "neutral",
    caption_texts: list[dict[str, Any]] | None = None,
    subtitle_share: dict[int, float] | None = None,
    non_speech: bool = False,
    op_ed: Sequence[tuple[float, float]] = (),
    speaker_voice_meta: dict[str, dict[str, Any]] | None = None,
    cue_voices: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
    donors_dir: Path | None = None,
    text_corrected: set[int] | frozenset[int] = frozenset(),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (voiced lines, skipped lines with reasons).

    `corrected`: line numbers with a manual speaker/gender fix; these keep the voice that fix implies even
    when the line is captioned on screen. `caption_texts` (``caption_items``: start, end, text, text_ru): the burned-in
    captions; a line mostly under them (`under_captions`) that is a caption's speech as the ASR heard it
    (`caption_copy`) is not voiced in "text" mode (the caption's Russian text shows that moment); in "neutral" mode it
    is left out when the caption has a line of its own, or says the caption's text when it has none (`caption_text`
    set; a line much longer than the caption stays as heard). Other lines under a caption are voiced as heard.
    `captions`: only the (start, end) seconds of the captions, without their text: no line is a copy, all are voiced.
    `subtitle_share` (``folder_subtitle_shares``): per line, the share of its words the official subtitles have; when
    given, they decide which line under a caption is its copy (see `caption_copy`).
    `fill_voice`: lines of the second recognition pass (`fill`) get the neutral voice ("neutral") or their own ("speaker").
    `non_speech`: sound descriptions (`stt.show_events.is_non_speech`, or `non_speech` set) are not voiced, and the
    inline ones are taken out of the voiced text ("[ШЁПОТОМ] Жить надоело?" -> "Жить надоело?",
    `stt.show_events.strip_non_speech_annotations`); a line with nothing else is skipped as non-speech. Lines of
    `text_corrected` (a person wrote their text in `corrections.json`) are voiced as written.
    `op_ed`: (start, end) seconds of the opening / ending; the lines mostly inside are not voiced. Skipped lines keep
    their times (`start`, `end`), so nothing after them moves.
    `speaker_voice_meta` (``speaker_voices.<engine>.meta.json``): per speaker, where their voice came from; it only
    fills each voiced line's `voice_assignment` (kind, source_id, reason) and never changes the voice.
    `cue_voices` (``load_cue_voices``; ``fallback: "donor"`` only): per line, keyed by its ``(start_ms, end_ms)``, a
    donor twin of its own (``stt.donor_cast.assign_line_donors``): a line that would take the generic voice of its
    gender (heard as the other gender, a speaker without a voice of that gender) takes it instead when the donor
    is of the line's gender. Lines with a filled / captioned neutral voice or a gender changed by hand keep theirs.
    Such a line's `voice_assignment` is ``{"kind": "donor_twin", "source_id": "ref:<donor>", "reason": <why the
    line had no voice>, "scope": "line"}``. Without `cue_voices` nothing changes.
    A mixed speaker split per line (``stt.voice_split``, ``own_voice.split_mixed``) adds rows of other kinds
    (``split_row``): ``subcluster`` (the own clone of one voice of the cluster) and ``reassign`` (a known hero's
    voice) win over the speaker's voice, ``tail`` (a line of a voice too short to clone; it may also be a ``donor_twin``
    row marked ``tail``) takes the speaker's voice away, so the line gets its twin or the generic voice of its gender
    (the row's gender for a line of unknown gender). The order: a person's speaker / gender fix, the neutral voice of a
    fill / caption, a ``subcluster`` / ``reassign`` row, the speaker's voice, a ``donor_twin`` row, the generic voice.
    The voice of every voiced line is ``resolve_line_voice`` (the line preview uses the same function).
    `donors_dir`: the donor library whose manifest tells a donor voice's gender (None: the default library).
    """
    from stt.show_events import in_intervals, is_non_speech, strip_non_speech_annotations

    voiced: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    if caption_texts is None:  # times only: no text to compare with, so no line is a caption's copy
        caption_texts = [{"start": s, "end": e, "text": "", "text_ru": None} for s, e in captions or []]
    spans = [(c["start"], c["end"]) for c in caption_texts]
    captioned = [(r["start"] / 1000, r["end"] / 1000) for r in records
                 if r.get("on_screen") and r["index"] not in skip]  # the captions' own lines
    said: set[int] = set()  # captions whose text a line under them already says
    for pos, rec in enumerate(records):
        text_en = " ".join(rec.get("text_en") or [])
        reason = None
        skip_reason = None
        cue_only = False  # the line is nothing but inline sound cues ("[ШЁПОТОМ]")
        if non_speech and rec["index"] not in text_corrected and not rec.get("non_speech"):
            text_ru = " ".join(rec["text"])
            spoken = strip_non_speech_annotations(text_ru)
            if spoken != text_ru:
                if spoken:
                    rec = {**rec, "text": [spoken]}
                else:
                    cue_only = bool(text_ru.strip())
        if rec["index"] in skip:
            reason = "skipped in corrections.json"
        elif op_ed and in_intervals(rec["start"], rec["end"], op_ed):
            reason, skip_reason = "opening / ending: original sound kept", "op_ed"
        elif non_speech and rec["index"] not in text_corrected and (
                cue_only or rec.get("non_speech") or is_non_speech(text_en) or is_non_speech(" ".join(rec["text"]))):
            # a text a person wrote (corrections.json, the UI) always wins: it rescues a line taken for a sound
            reason, skip_reason = "non-speech event: original sound kept", "non_speech"
        elif rec.get("on_screen") and on_screen_voice == "text" and rec["index"] not in corrected:
            reason = "on-screen caption: shown as Russian text"
        elif (on_screen_voice in ("text", "neutral") and not rec.get("on_screen") and rec["index"] not in corrected
              and under_captions(rec["start"], rec["end"], spans)
              and (cap := caption_copy(text_en, rec["start"], rec["end"], caption_texts, captioned,
                                       None if subtitle_share is None else subtitle_share.get(rec["index"])))
              is not None):
            # the caption's own speech as the ASR heard it; other speech next to a caption is voiced as heard
            n_line, n_cap = len(_TOKEN.findall(text_en.lower())), len(_TOKEN.findall(str(cap["text"]).lower()))
            if on_screen_voice == "text":
                reason = "under an on-screen caption: shown as Russian text"
            elif _has_own_line(cap, captioned):
                reason = "under an on-screen caption: the caption's own line is voiced"
            elif id(cap) in said:
                reason = "under an on-screen caption: the caption's text is said by the line before"
            elif cap.get("text_ru") and n_cap and n_line <= CAPTION_LONGER_WORDS * n_cap + 2:
                rec = {**rec, "text": [str(cap["text_ru"])], "text_en": [cap["text"]], "on_screen": True,
                       "caption_text": True}  # the caption's words at the time the ASR heard them
                text_en = cap["text"]
                said.add(id(cap))
        elif not " ".join(rec["text"]).strip():
            reason = "empty"
        elif interjections != "keep" and is_interjection(strip_non_speech_annotations(text_en) if non_speech
                                                         else text_en):
            prev_gap = rec["start"] - records[pos - 1]["end"] if pos > 0 else None
            next_gap = records[pos + 1]["start"] - rec["end"] if pos + 1 < len(records) else None
            dense = any(g is not None and g < dense_gap_ms for g in (prev_gap, next_gap))
            if interjections == "all":
                reason = "interjection"
            elif rec.get("overlap"):
                reason = "interjection over another speaker"
            elif dense and interjections == "dense":
                reason = "interjection in a rapid exchange"
        if reason:
            skipped.append({"index": rec["index"], "start": rec["start"], "end": rec["end"],
                            "speaker": rec.get("speaker"), "gender": rec.get("gender"),
                            "text_en": text_en, "text": rec["text"], "reason": reason,
                            **({"skip_reason": skip_reason} if skip_reason else {})})
            continue
        voice, assignment = resolve_line_voice(
            rec, voices, speaker_voices=speaker_voices, speaker_voice_meta=speaker_voice_meta, cue_voices=cue_voices,
            on_screen_voice=on_screen_voice, fill_voice=fill_voice, neutral_gender=neutral_gender,
            corrected=corrected, donors_dir=donors_dir)
        voiced.append({**rec, "voice": voice, "voice_assignment": assignment})
    for i, rec in enumerate(voiced, start=1):  # contiguous numbering for downstream tools
        rec["source_index"] = rec["index"]
        rec["index"] = i
    return voiced, skipped


def resolve_line_voice(
    rec: Mapping[str, Any],
    voices: Mapping[str, Any],
    *,
    speaker_voices: Mapping[str, Any] | None = None,
    speaker_voice_meta: Mapping[str, Mapping[str, Any]] | None = None,
    cue_voices: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
    on_screen_voice: str = "text",
    fill_voice: str = "neutral",
    neutral_gender: str = "male",
    corrected: Collection[int] = (),
    donors_dir: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """``(voice, voice_assignment)`` of one voiced line, exactly as `plan` picks them (the one source of truth for
    `plan` and the line preview of the UI).

    The order: a person's speaker / gender fix (``corrected``, ``gender_changed``), the neutral voice of a fill /
    caption, a ``subcluster`` / ``reassign`` row of a split mixed speaker (``split_row``), the speaker's voice
    (``speaker_voices``; a donor of the other gender than a gendered line is not used), a ``donor_twin`` row of
    ``cue_voices``, the generic voice of the line's gender (``voices``; a ``tail`` row's gender for a line of unknown
    gender). ``voices`` needs an ``"unknown"`` entry (``parse_voices`` adds it)."""
    gender = rec.get("gender", "unknown")
    speaker = str(rec.get("speaker") or "")
    meta_by_speaker = speaker_voice_meta if isinstance(speaker_voice_meta, Mapping) else {}
    speaker_meta = meta_by_speaker.get(speaker)
    split = split_row(rec, cue_voices, on_screen_voice=on_screen_voice, fill_voice=fill_voice, corrected=corrected)
    tail = split is not None and _row_kind(split) not in SPLIT_KINDS
    heard = split.get("gender") if split is not None and tail else None
    if heard in ("male", "female") and gender not in ("male", "female"):
        gender = str(heard)  # the gender heard on the tail's voice, for its twin / generic voice
    own_voice = None if rec.get("gender_changed") or rec.get("gender_by_voice") or tail \
        else (speaker_voices or {}).get(speaker)  # a changed gender needs that gender's voice
    if own_voice is not None and gender in ("male", "female") and is_donor_voice(own_voice):
        dg = donor_gender(own_voice, speaker_meta, donors_dir=donors_dir)
        if dg is not None and dg != gender:
            own_voice = None  # e.g. an unknown-gender cluster's female line must not use a male donor
    voice = own_voice or voices.get(gender, voices["unknown"])
    if rec.get("on_screen") and on_screen_voice == "neutral" and rec["index"] not in corrected:
        voice = voices.get(neutral_gender, voices["unknown"])
    if rec.get("fill") and fill_voice == "neutral" and rec["index"] not in corrected:
        voice = voices.get(neutral_gender, voices["unknown"])
    assignment: dict[str, Any] = voice_assignment(
        dict(rec), voice, own_voice, gender, on_screen_voice=on_screen_voice, fill_voice=fill_voice,
        corrected=corrected, speaker_voice_meta=dict(meta_by_speaker))
    if split is not None and tail:
        assignment = generic_voice_assignment(voice, str(split.get("reason") or TAIL_REASON))
    cue = None if split is not None and not tail else _cue_voice(
        rec, own_voice, gender, cue_voices, on_screen_voice=on_screen_voice, fill_voice=fill_voice,
        corrected=corrected)
    if split is not None and _row_kind(split) == RETAIN_KIND:  # a false flip: the speaker's own voice stays
        voice = split["voice"]
        own_kind = str(split.get("own_kind") or "own")
        assignment = {"kind": own_kind if own_kind in RETAIN_OWN_KINDS else "own",
                      "source_id": str(split.get("source_id") or speaker),
                      "reason": str(split.get("reason") or "gender_by_voice_own_retain"), "scope": "line"}
        if split.get("gender") in ("male", "female"):  # for the audit: the speaker's gender, not the flipped one
            assignment["voice_gender"] = str(split["gender"])
    elif split is not None and not tail:  # one voice of a mixed cluster: its own clone or a known hero's voice
        voice = split["voice"]
        assignment = {"kind": _row_kind(split), "source_id": str(split.get("source_id") or ""),
                      "reason": str(split.get("reason") or "mixed_cluster_split"), "scope": "line"}
        if split.get("gender") in ("male", "female", "unknown"):  # for the audit: whose gender the voice has
            assignment["voice_gender"] = str(split["gender"])
        if _row_kind(split) == "reassign" and split.get("hero_speaker"):
            assignment["hero_speaker"] = str(split["hero_speaker"])
    elif cue is not None:
        voice = cue["voice"]
        assignment = {"kind": "donor_twin", "source_id": str(cue.get("source_id") or donor_source_id(voice)),
                      "reason": assignment["reason"], "scope": "line"}
    return voice, assignment


def cue_key(rec: Mapping[str, Any]) -> tuple[int, int]:
    """The ``(start_ms, end_ms)`` key of a line (rounded to whole milliseconds)."""
    return int(round(float(rec["start"]))), int(round(float(rec["end"])))


def line_twin_eligible(rec: Mapping[str, Any], *, on_screen_voice: str, fill_voice: str,
                       corrected: Collection[int]) -> bool:
    """Whether a line may take a donor twin of its own (``stt.episode_vo`` profiles exactly these lines): not a
    gender changed by hand (it takes that gender's voice), not a line ``plan`` gives the neutral voice (a fill with
    ``fill_voice="neutral"``, a caption with ``on_screen_voice="neutral"``) and not a caption shown as text, unless a
    person corrected the line's speaker or gender (``corrected``). A fill or caption with the speaker's own voice
    (``"speaker"`` / ``"hero"``) is spoken like any line and may take one."""
    if rec.get("gender_changed"):
        return False
    if rec["index"] in corrected:
        return True
    if rec.get("fill") and fill_voice == "neutral":
        return False
    return not (rec.get("on_screen") and on_screen_voice in ("neutral", "text"))


def _cue_voice(rec: Mapping[str, Any], own_voice: int | str | None, gender: str,
               cue_voices: Mapping[tuple[int, int], Mapping[str, Any]] | None, *, on_screen_voice: str,
               fill_voice: str, corrected: Collection[int]) -> Mapping[str, Any] | None:
    """The line's own donor twin from ``cue_voices`` when the line would take its gender's generic voice (rows of
    other kinds are ``split_row``'s)."""
    if not cue_voices or own_voice is not None or gender not in ("male", "female"):
        return None
    if not line_twin_eligible(rec, on_screen_voice=on_screen_voice, fill_voice=fill_voice, corrected=corrected):
        return None
    try:
        cue = cue_voices.get(cue_key(rec))
    except (KeyError, TypeError, ValueError):
        return None
    if not isinstance(cue, Mapping) or _row_kind(cue) != "donor_twin" or not cue.get("voice") \
            or cue.get("gender") != gender:
        return None
    return cue


RETAIN_KIND = "own_retain"  # a gender_by_voice line that keeps its speaker's own voice (stt.gender_resolve)
SPLIT_KINDS = ("subcluster", "reassign", RETAIN_KIND)  # cue_voices rows of a line's own voice, over the speaker's
RETAIN_OWN_KINDS = ("bank", "own", "host")  # the real voices an ``own_retain`` row may keep
TAIL_KIND = "tail"  # ... a line of that speaker on no voice of its own (too short to clone)
TAIL_REASON = "mixed_cluster_tail"


def _row_kind(row: Mapping[str, Any]) -> str:
    """The kind of a ``cue_voices`` row; rows of Wave 1 have none and are donor twins."""
    return str(row.get("kind") or "donor_twin")


def split_row(rec: Mapping[str, Any], cue_voices: Mapping[tuple[int, int], Mapping[str, Any]] | None, *,
              on_screen_voice: str, fill_voice: str, corrected: Collection[int]) -> Mapping[str, Any] | None:
    """The row of a split mixed speaker (``subcluster`` / ``reassign`` / ``tail``, or a ``donor_twin`` marked
    ``tail``) that applies to the line, else None. Never for a line a person gave a speaker or gender
    (``corrected``: the person decided), a line now of another speaker than the row's, a line ``plan`` gives the
    neutral voice or shows as text, or a gender changed by hand. A ``subcluster`` / ``reassign`` row of the other
    gender than a line whose gender was heard on its own voice (``gender_by_voice``) is not used either. An
    ``own_retain`` row (``stt.gender_resolve``: a ``gender_by_voice`` flip that is the speaker's own voice after all)
    applies only to a ``gender_by_voice`` line of the row's speaker; its gender is the speaker's, not the line's."""
    if not cue_voices:
        return None
    try:
        row = cue_voices.get(cue_key(rec))
    except (KeyError, TypeError, ValueError):
        return None
    if not isinstance(row, Mapping):
        return None
    kind = _row_kind(row)
    if kind not in (*SPLIT_KINDS, TAIL_KIND) and not row.get("tail"):
        return None
    if rec["index"] in corrected or (row.get("speaker") and str(row["speaker"]) != str(rec.get("speaker") or "")):
        return None
    if not line_twin_eligible(rec, on_screen_voice=on_screen_voice, fill_voice=fill_voice, corrected=()):
        return None
    if kind == RETAIN_KIND:
        if not row.get("voice") or not rec.get("gender_by_voice") or rec.get("gender_changed") \
                or not row.get("speaker") or row.get("speaker") != rec.get("speaker"):
            return None
        own_kind = row.get("own_kind")
        if own_kind is not None and str(own_kind) not in ("bank", "own", "host"):
            return None
        return row
    if kind in SPLIT_KINDS:
        if not row.get("voice"):
            return None
        heard, said = rec.get("gender"), row.get("gender")
        if rec.get("gender_by_voice") and heard in ("male", "female") and said in ("male", "female") and heard != said:
            return None
    return row


_split_row = split_row  # the earlier private name


def load_cue_voices(path: Path | None, *,
                    cues: Sequence[Mapping[str, Any]] | None = None) -> dict[tuple[int, int], dict[str, Any]] | None:
    """``cue_voices.<engine>.json`` (``{"schema": "cue-voices-v1", "cues_sha1", "cues": [{"start", "end", "voice",
    "kind", "gender", "source_id", "speaker", "reason", ...}]}``) as ``{(start_ms, end_ms): cue}``; None for no file,
    an unreadable one or one without cues (logged). ``cues``: the translated lines as saved (``subs.ru.json``); a file
    whose ``cues_sha1`` is not their ``stt.acoustic.cues_fingerprint`` was made for other lines and is ignored (a file
    without one, of Wave 1, is still read). Rows kept: ``subcluster`` / ``reassign`` / ``own_retain`` with a voice
    (any gender), ``tail`` (any gender, no voice needed), and donor twins (no ``kind``) with a voice and a male /
    female gender."""
    if path is None or not Path(path).is_file():
        return None
    try:
        data = load_json(Path(path))
        rows = data.get("cues") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            raise ValueError("no cue list")
        sha = data.get("cues_sha1")
        if cues is not None and sha:
            from stt.acoustic import cues_fingerprint

            if str(sha) != cues_fingerprint(cues):
                log.warning("cue voices %s not used: made for other lines (cues_sha1 %s)", path, sha)
                return None
        out: dict[tuple[int, int], dict[str, Any]] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            kind = _row_kind(row)
            if (kind in SPLIT_KINDS and row.get("voice")) or kind == TAIL_KIND \
                    or (row.get("voice") and row.get("gender") in ("male", "female")):
                out[cue_key(row)] = dict(row)
    except (OSError, ValueError, KeyError, TypeError) as error:
        log.warning("cue voices %s not used: %s", path, error)
        return None
    return out or None


def voice_assignment(rec: dict[str, Any], voice: int | str, own_voice: int | str | None, gender: str, *,
                     on_screen_voice: str, fill_voice: str, corrected: Collection[int],
                     speaker_voice_meta: dict[str, dict[str, Any]] | None) -> dict[str, str]:
    """Where the voice of a voiced line came from: ``{"kind", "source_id", "reason"}``, in the order `plan` picks
    the voice (a filled line's neutral voice wins, then a captioned line's, a changed gender, the gender heard, the
    speaker's own voice, the generic voice of the line's gender)."""
    speaker = str(rec.get("speaker") or "")
    meta = (speaker_voice_meta if isinstance(speaker_voice_meta, dict) else {}).get(speaker)
    if not isinstance(meta, dict):  # a malformed entry explains nothing; the voice is chosen without it anyway
        meta = {}
    if rec.get("fill") and fill_voice == "neutral" and rec["index"] not in corrected:
        return {"kind": "neutral", "source_id": str(voice), "reason": "fill_neutral"}
    if rec.get("on_screen") and on_screen_voice == "neutral" and rec["index"] not in corrected:
        return {"kind": "neutral", "source_id": str(voice), "reason": "on_screen_neutral"}
    if rec.get("gender_changed"):
        return {"kind": "manual", "source_id": str(voice), "reason": "gender_changed_generic"}
    if rec.get("gender_by_voice"):
        return generic_voice_assignment(voice, "gender_by_voice")
    if own_voice:
        if meta.get("assigned", True) is not False and isinstance(meta.get("kind"), str) and meta["kind"]:
            reason = str(meta.get("reason") or "speaker_voice")
            if rec["index"] in corrected and not reason.startswith(MANUAL_SPEAKER):
                reason = MANUAL_SPEAKER + reason
            return {"kind": str(meta["kind"]), "source_id": str(meta.get("source_id") or speaker), "reason": reason}
        assignment = inferred_voice_assignment(speaker, own_voice)
        if rec["index"] in corrected:
            assignment["reason"] = MANUAL_SPEAKER + assignment["reason"]
        return assignment
    if meta.get("reason") and (not meta.get("assigned", True) or meta.get("kind") == "donor_twin"):
        reason = str(meta["reason"])
    else:
        reason = "unknown_gender" if gender == "unknown" else "no_speaker_voice"
    return generic_voice_assignment(voice, reason)


def _is_line_twin(assignment: object) -> bool:
    """A line's own donor twin (``kind: donor_twin``, ``scope: line``): what ``line_twins`` of the report counts; the
    voices of a split mixed speaker's parts (``subcluster`` / ``reassign``) are ``line_voices``."""
    return isinstance(assignment, Mapping) and assignment.get("kind") == "donor_twin" \
        and assignment.get("scope") == "line"


def _is_split_voice(assignment: object) -> bool:
    """A line with a voice of its own that is no donor twin (``scope: line``): a part of a split mixed speaker
    (``subcluster`` / ``reassign``) or a ``gender_by_voice`` line resolved by ``stt.gender_resolve`` (its speaker's
    own voice, ``own_retain``, or a known hero's)."""
    return isinstance(assignment, Mapping) and assignment.get("scope") == "line" \
        and assignment.get("kind") != "donor_twin"


def generic_voice_assignment(voice: int | str, reason: str) -> dict[str, str]:
    """A line on the voice of its gender: a donor of the native ESpeech library (``fallback: "donor"``) is a
    ``donor_twin`` named ``ref:<donor>``, any other voice is ``generic``; ``reason`` says why the line has no voice
    of its own either way."""
    if is_donor_voice(voice):
        return {"kind": "donor_twin", "source_id": donor_source_id(voice), "reason": reason}
    return {"kind": "generic", "source_id": str(voice), "reason": reason}


def donor_gender(voice: int | str, meta: Mapping[str, Any] | None = None, *,
                 donors_dir: Path | None = None) -> str | None:
    """``"male"`` or ``"female"`` of a donor voice (from ``speaker_voices.<engine>.meta.json`` when present,
    else from the donor library's manifest); ``None`` when ``voice`` is not a donor or cannot be read."""
    if isinstance(meta, Mapping) and meta.get("gender") in ("male", "female"):
        return str(meta["gender"])
    if not is_donor_voice(voice):
        return None
    text = str(voice)
    try:
        from stt.donor_cast import load_library, parse_ref_id

        if text.startswith("ref:"):
            return load_library(donors_dir).get(parse_ref_id(text)).gender
        path = voice_path(voice)
        if _is_donor_library(str(path.parent)):
            donor = load_library(path.parent).find_by_wav(path)  # a manner clip is the donor too
            if donor is not None:
                return donor.gender
    except (OSError, ValueError, KeyError):  # a broken manifest: leave the decision to the caller
        pass
    return None


def donor_source_id(voice: int | str) -> str:
    """``ref:<donor id>`` of a donor voice: the id the library's manifest gives the clip (a clip's file name may
    differ from its id), else the clip's name."""
    text = str(voice)
    if text.startswith("ref:"):
        return text
    path = voice_path(voice)
    if _is_donor_library(str(path.parent)):
        try:
            from stt.donor_cast import load_library

            spec = load_library(path.parent).spec_of_wav(path)  # ref:<id>, or ref:<id>@<manner> for a manner clip
            if spec is not None:
                return spec
        except (OSError, ValueError, KeyError):  # a broken manifest: the clip's name still says who it is
            pass
    return f"ref:{voice_stem(voice)}"


def voice_path(voice: int | str) -> Path:
    """The clip path of a voice id (``<path>#<hash>``), with Windows separators read as ``/``."""
    return Path(str(voice).split("#", 1)[0].replace("\\", "/"))


def voice_stem(voice: int | str) -> str:
    """The clip name without ``.ru.wav`` / ``.wav`` (``J.T. Thomas.ru.wav`` -> ``J.T. Thomas``)."""
    name = voice_path(voice).name
    for suffix in (".ru.wav", ".wav"):
        if name.lower().endswith(suffix):
            return name[:-len(suffix)]
    return name


def _is_donor_library(folder: str) -> bool:
    """Whether ``folder`` holds a donor library (its ``donors_manifest.json``): a library kept elsewhere than
    ``espeech_donors`` (``voiceover.engines.f5.donors_dir``). Checked on disk every time: a remembered answer goes
    stale in the long-lived UI when a library is built or removed."""
    try:
        return (Path(folder) / "donors_manifest.json").is_file()
    except OSError:
        return False


def is_donor_voice(voice: int | str) -> bool:
    """Another person's clip lent to a speaker: ``ref:<name>``, a WAV under an ``espeech_donors`` folder or one
    beside a donor library's manifest."""
    if isinstance(voice, int):
        return False
    text = str(voice)
    if text.startswith("ref:") or "espeech_donors" in voice_path(voice).parts:
        return True
    return text.lower().split("#", 1)[0].endswith(".wav") and _is_donor_library(str(voice_path(voice).parent))


def inferred_voice_assignment(speaker: str, voice: int | str) -> dict[str, str]:
    """`voice_assignment` of a speaker's own voice when no meta explains it, read from the voice itself."""
    text = str(voice)
    parts = voice_path(voice).parts
    if text.startswith("teratts:"):
        return {"kind": "standin", "source_id": text, "reason": "speaker_voice_teratts"}
    if is_donor_voice(voice):
        return {"kind": "donor_twin", "source_id": text, "reason": "speaker_voice_donor"}
    if "fallback_voices" in parts:
        return {"kind": "generic", "source_id": text, "reason": "speaker_voice_fallback"}
    if "own_voice" in parts:
        return {"kind": "subcluster" if "@" in voice_stem(voice) else "own", "source_id": speaker,
                "reason": "speaker_voice_own"}
    return {"kind": "bank", "source_id": speaker, "reason": "speaker_voice"}


def load_speaker_voice_meta(path: Path | None) -> dict[str, dict[str, Any]] | None:
    """``speaker_voices.<engine>.meta.json``; a missing, unreadable or malformed file (or entry) is left out with a
    warning: the meta only explains voices, it never picks one."""
    if path is None:
        return None
    try:
        data = load_json(path)
    except (OSError, ValueError) as error:
        log.warning("speaker voice meta %s is unreadable (%s): voices are explained from their ids", path, error)
        return None
    if not isinstance(data, dict):
        log.warning("speaker voice meta %s is not an object: voices are explained from their ids", path)
        return None
    return {str(k): v for k, v in data.items() if isinstance(v, dict)}


def engine_of(output: str, report: str | None = None) -> str | None:
    """The engine of ``dub.report.<engine>.json`` (`report`) or ``dub.ru.<engine>.json`` (`output`), else None."""
    if report:
        match = _ENGINE_REPORT.match(Path(report).name)
        if match:
            return match.group(1)
    match = _ENGINE_OUTPUT.match(Path(output).name)
    return match.group(1) if match else None


def report_name(output: str, report: str | None = None) -> str:
    """File name of the report: `report` when given, else ``dub.report.<engine>.json`` for an ``output`` of
    ``dub.ru.<engine>.json``, else ``dub.report.json``."""
    if report:
        return report
    match = _ENGINE_OUTPUT.match(Path(output).name)
    return f"dub.report.{match.group(1)}.json" if match else LEGACY_REPORT


def parse_intervals(spec: str) -> list[tuple[float, float]]:
    """'0-90,1300.5-1390' -> [(0.0, 90.0), (1300.5, 1390.0)]; an empty spec gives none."""
    out = []
    for item in (x.strip() for x in spec.split(",")):
        if item:
            start, end = (float(v) for v in item.split("-", 1))
            if end <= start:
                raise ValueError(f"--op-ed: {item!r} ends before it starts")
            out.append((start, end))
    return out


def load_records(folder: Path, input_name: str = "subs.ru.json") -> tuple[list[dict[str, Any]], set[int], set[int]]:
    """The translated lines of ``folder`` with ``corrections.json`` applied: ``(records, skipped line numbers,
    line numbers a person gave a speaker or gender)``, as the dubbing script sees them."""
    records, skip, corrected, _ = load_corrected_records(folder, input_name)
    return records, skip, corrected


def load_corrected_records(folder: Path, input_name: str = "subs.ru.json",
                           ) -> tuple[list[dict[str, Any]], set[int], set[int], set[int]]:
    """``load_records`` plus the line numbers whose text a person wrote in ``corrections.json``."""
    records = load_json(Path(folder) / input_name)
    skip: set[int] = set()
    corrected: set[int] = set()
    text_corrected: set[int] = set()
    if (Path(folder) / "corrections.json").exists():
        from stt.review import apply_corrections, resolve_corrections

        corrections = load_json(Path(folder) / "corrections.json")
        # the lines a person gave a speaker or gender, by their current number (a "t:<start>-<end>" key or a fix
        # whose "_anchor" moved to another line included); found before the fixes retime anything
        resolved = resolve_corrections(records, corrections)
        corrected = {int(r["index"]) for _, fix, r in resolved
                     if r is not None and ("speaker" in fix or "gender" in fix)}
        text_corrected = {int(r["index"]) for _, fix, r in resolved if r is not None and "text" in fix}
        records, skip = apply_corrections(records, corrections, load_json(Path(folder) / "speakers.json"))
        log.info("corrections.json: %d lines corrected", len(corrections))
    return records, skip, corrected, text_corrected


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare the dubbing script (voiced lines and voices)")
    parser.add_argument("folder", help="Output folder of stt.translate")
    parser.add_argument("--input", default="subs.ru.json", help="Translated subtitles inside the folder")
    parser.add_argument("--voices", default="female=49,male=56",
                        help="TTS voice per gender: female=49,male=56[,unknown=56] (Vosk), female=ru_f1,male=ru_m5 (TeraTTS)")
    parser.add_argument("--output", default="dub.ru.json", help="Dubbing script file name inside the folder")
    parser.add_argument("--single-voice", type=int, default=None, help="One voice for every line")
    parser.add_argument("--speaker-voices", default=None,
                        help="JSON {speaker id: voice} (e.g. cloned voices of the F5 engine); others by gender")
    parser.add_argument("--speaker-voice-meta", default=None,
                        help="JSON {speaker id: {kind, source_id, reason}}: where each speaker's voice came from "
                             "(default: <speaker voices stem>.meta.json next to --speaker-voices, when it exists)")
    parser.add_argument("--report", default=None,
                        help="Report file name inside the folder (default: dub.report.<engine>.json for --output "
                             "dub.ru.<engine>.json, else dub.report.json); a per-engine report is also copied to "
                             "dub.report.json")
    parser.add_argument("--interjections", default="overlap", choices=["overlap", "dense", "all", "keep"],
                        help="Skip interjections over other speech (overlap), also in rapid exchanges (dense), "
                             "always (all), or never (keep)")
    parser.add_argument("--on-screen-voice", default="text", choices=["text", "neutral", "hero"],
                        help="Lines captioned on screen: not voiced, the Russian on-screen text shows them (text), "
                             "the generic voice of --neutral-gender (neutral) or the speaker's usual one (hero)")
    parser.add_argument("--neutral-gender", default="male", choices=["male", "female"],
                        help="Which generic voice (of --voices) speaks the lines captioned on screen and the filled ones")
    parser.add_argument("--fill-voice", default="neutral", choices=["neutral", "speaker"],
                        help="Lines of the second recognition pass (stt.fill): the generic voice of --neutral-gender "
                             "(neutral) or the speaker's own voice (speaker)")
    parser.add_argument("--preserve-non-speech", action=argparse.BooleanOptionalAction, default=False,
                        help="Do not voice sound descriptions ([laughter], (applause), ♪ ... ♪): the original sound "
                             "stays; inline cues ([WHISPERING] ...) are taken out of the voiced text")
    parser.add_argument("--op-ed", default="",
                        help="Opening / ending intervals in seconds on the video, 'start-end,start-end': not voiced")
    parser.add_argument("--cue-voices", default=None,
                        help="JSON {\"cues\": [{start, end, voice, kind, gender, source_id}]}: per-line voices of "
                             "ESpeech: a donor twin for lines that would take the generic voice of their gender "
                             "(fallback='donor'), the own clones / heroes of a split mixed speaker (split_mixed)")
    parser.add_argument("--subtitle-check", action=argparse.BooleanOptionalAction, default=True,
                        help="Tell the lines under a burned-in caption by the official subtitles (subs.source.en.srt, "
                             "which leave captions out): a line they have is voiced, a line they lack is the caption's")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)

    folder = Path(args.folder)
    records, skip, corrected, text_corrected = load_corrected_records(folder, args.input)
    if args.single_voice is not None:
        voices = {"female": args.single_voice, "male": args.single_voice, "unknown": args.single_voice}
    else:
        voices = parse_voices(args.voices)
    speaker_voices = load_json(Path(args.speaker_voices)) if args.speaker_voices else None
    meta_path = Path(args.speaker_voice_meta) if args.speaker_voice_meta else None
    if meta_path is None and args.speaker_voices:
        guess = Path(args.speaker_voices).with_name(f"{Path(args.speaker_voices).stem}.meta.json")
        meta_path = guess if guess.exists() else None
    speaker_voice_meta = load_speaker_voice_meta(meta_path)
    captions = caption_items(folder)
    shares: dict[int, float] | None = None
    subtitles: dict[str, Any] = {"used": False,
                                 "why": "--no-subtitle-check" if not args.subtitle_check else "no captions"}
    if args.subtitle_check and captions:
        shares, subtitles = folder_subtitle_shares(folder, records, captions)
        log.info("official subtitles for the lines under captions: %s", subtitles)
    op_ed = parse_intervals(args.op_ed)
    voiced, skipped = plan(records, voices, interjections=args.interjections, skip=skip, speaker_voices=speaker_voices,
                           on_screen_voice=args.on_screen_voice, neutral_gender=args.neutral_gender,
                           corrected=corrected, caption_texts=captions, fill_voice=args.fill_voice,
                           subtitle_share=shares, non_speech=args.preserve_non_speech, op_ed=op_ed,
                           speaker_voice_meta=speaker_voice_meta, text_corrected=text_corrected,
                           cue_voices=load_cue_voices(Path(args.cue_voices), cues=load_json(folder / args.input))
                           if args.cue_voices else None)
    save_json(folder / args.output, voiced)
    assignments = Counter(str((r.get("voice_assignment") or {}).get("kind")) for r in voiced)
    line_voices = sum(1 for r in voiced if _is_split_voice(r.get("voice_assignment")))
    report = {"voices": voices, "interjections": args.interjections,
              "on_screen_voice": args.on_screen_voice, "neutral_gender": args.neutral_gender,
              "fill_voice": args.fill_voice, "voiced": len(voiced),
              "caption_text": sum(1 for r in voiced if r.get("caption_text")),
              "subtitles": subtitles,
              **({"preserve_non_speech": True} if args.preserve_non_speech else {}),
              **({"op_ed": [list(i) for i in op_ed]} if op_ed else {}),
              "voice_assignments": dict(sorted(assignments.items())),
              "teratts_lines": sum(1 for r in voiced if str(r.get("voice")).startswith("teratts:")),
              **({"line_twins": sum(1 for r in voiced if _is_line_twin(r.get("voice_assignment")))}
                 if args.cue_voices else {}),
              **({"line_voices": line_voices} if line_voices else {}),
              "skipped": skipped}
    engine_name = engine_of(args.output, args.report)
    if engine_name is not None:  # readers of the legacy dub.report.json can tell whose voices it holds
        report["engine"] = engine_name
    name = report_name(args.output, args.report)
    save_json(folder / name, report)
    if name != LEGACY_REPORT:  # older readers (and other tools) still open dub.report.json
        save_json(folder / LEGACY_REPORT, report)
    from stt.transcribe import write_srt

    write_srt(folder / "dub.ru.srt", voiced, with_speaker=False)
    by_voice = Counter(r["voice"] for r in voiced)
    log.info("%d lines voiced (voices %s), %d skipped -> %s", len(voiced), dict(by_voice), len(skipped),
             folder / args.output)


if __name__ == "__main__":
    main()
