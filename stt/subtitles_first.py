"""Existing subtitles as the transcript (``show.subtitles_first``): their text and timing, the ASR's speakers.

For shows with good subtitles of the original language (anime fansubs and official tracks), the subtitles are better
than any recognition: exact text, cut into lines by a person. With ``subtitles_first`` the transcript stage still runs
the ASR and the diarizer (who speaks, voices, genders need them), then ``apply_subtitles_first`` rebuilds
``subs.en.json`` from the subtitles: one record per subtitle line. Its speaker is the one who says most of the
recognized words under the line (``words.json``, the word-level speakers); without words, the speaker of the ASR
record that overlaps it most. Gender and names come from that speaker's ASR record or card (``speakers.json``). The
ASR transcript is kept as ``subs.en.asr.json``; ``subtitles_first.json`` says what was used.

``parse_subtitle_entries`` reads SRT / WebVTT and native ASS / SSA (``[Events]`` with ``Dialogue:`` lines: songs,
signs and drawings are left out, the ``Name`` column is kept as ``actor``). A cue with two people talking
("- Line A" / "- Line B") becomes two lines that share the cue's time by their length.

The subtitles must fit the episode (``check_cues``): at least ``MIN_CUES`` cues, times that go forward, and cover
``MIN_COVERAGE`` of the ASR's speech. Otherwise, and when there are none, the ASR transcript stays (the fallback).
"""

from __future__ import annotations

import bisect
import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from utils.atomic_io import write_text_atomic

log = logging.getLogger(__name__)

MIN_CUES = 10
MIN_COVERAGE = 0.3  # share of the ASR's speech time under some subtitle cue
MIN_PART_S = 0.1  # shortest line of a split two-speaker cue, when the cue is long enough
SIGNIFICANT_OVERLAP = 0.5  # share of the cue or of the ASR record: enough to carry ``gender_by_voice`` over
ASR_COPY = "subs.en.asr.json"
REPORT = "subtitles_first.json"
# a speaker label: "JEFF: ", "- WOMAN 2: ", ">> JEFF: ", "LUTHOR [IN VOICEOVER]: ", "NEWSCASTER (ON TV): ", also after a
# sound tag ("[WHISPERING] LUTHOR: "); headings like "USA:", "WAIT:", "DAY 39:" are guarded by _NOT_LABEL / _NUMBERED
_LINE_LEAD = re.compile(r"^\s*(?:[-–—]\s*|>>+\s*)?")
_LABEL = re.compile(r"^(?P<tag>(?:\[[^\]]{1,40}\]\s*)?)(?P<name>[A-Z][A-Z .'\-]{0,30}?)(?P<num>\s*#?\d{1,2})?"
                    r"(?:\s*[\[(][^\])]{1,40}[\])])?:\s+")
# first words of a heading or of capitalised speech, never a speaker: "DAY 39: FINAL TRIBAL", "I THINK: WE SHOULD GO."
_NOT_LABEL = frozenset({
    "I", "WE", "YOU", "HE", "SHE", "THEY", "IT", "IT'S", "THE", "A", "AN", "THIS", "THAT", "MY", "OUR", "YOUR",
    "WAIT", "LOOK", "LISTEN", "REMEMBER", "OK", "OKAY", "YES", "NO", "NOW", "WELL", "SO", "AND", "BUT", "OR", "THEN",
    "DAY", "NIGHT", "RULE", "RULES", "ROUND", "CHAPTER", "STEP", "PART", "EPISODE", "SEASON", "LEVEL", "ACT", "SCENE",
    "STAGE", "PHASE", "LEG", "NOTE", "WARNING", "TIP", "HINT", "CLUE", "LESSON", "QUESTION", "ANSWER", "TODAY",
    "TONIGHT", "PREVIOUSLY", "NEXT", "UPDATE", "BREAKING", "FINAL", "LOCATION", "TIME", "SCORE", "TASK", "MISSION",
    "PS", "USA", "US", "UK", "EU", "USSR", "FBI", "CIA", "NASA",
})
# a numbered speaker is a generic person: "WOMAN 2", "MAN #3"; "ROUND 2" is a heading
_NUMBERED = frozenset({
    "MAN", "WOMAN", "GUY", "GIRL", "BOY", "KID", "CHILD", "LADY", "PERSON", "VOICE", "ANNOUNCER", "REPORTER",
    "NEWSCASTER", "OFFICER", "SOLDIER", "GUARD", "COP", "AGENT", "DRIVER", "PILOT", "DOCTOR", "NURSE", "STUDENT",
    "WORKER", "FAN", "PLAYER", "CONTESTANT", "RACER", "MEMBER", "SPEAKER", "HOST", "CREWMAN", "PRODUCER",
})
_TAGS = re.compile(r"<[^>]+>|\{\\[^}]*\}")
# a dialogue dash at the start of a line: "- Hi", "– Hi", "— Hi", "-Hi"; not "--", not "-5"
_DASH = re.compile(r"^\s*[-–—](?:\s+|(?=[^\s\d\-–—]))")
_DASH_SPACED = re.compile(r"^\s*[-–—]\s+\S")
_SENTENCE_END = re.compile(r"[.?!…。？！][\"'”’»)\]]*$")
_ASS_TIME = re.compile(r"(\d+):(\d\d):(\d\d)[.,](\d{1,3})")
_ASS_BLOCK = re.compile(r"(\{[^}]*\})")
_ASS_DRAW = re.compile(r"\\p(\d+)")
_ASS_BREAK = re.compile(r"\\[Nn]")
_ASS_FORMAT = ("layer", "start", "end", "style", "name", "marginl", "marginr", "marginv", "effect", "text")
_ASS_EVENTS = re.compile(r"(?mi)^\s*\ufeff?\s*\[Events\]\s*$")
_ASS_DIALOGUE = re.compile(r"(?mi)^\s*Dialogue\s*:")
_STYLE_TOKEN = re.compile(r"[A-Za-z]+")
# style names of things nobody says: songs, signs, titles, translator notes
NON_DIALOGUE_STYLES = frozenset({"op", "ed", "opening", "ending", "sign", "signs", "title", "titles", "karaoke",
                                 "lyrics", "song", "songs", "credit", "credits", "note", "notes"})
# values of the ASS "Name" column that do not name a person
_NOT_ACTOR = NON_DIALOGUE_STYLES | {"default", "main", "text", "caption", "captions", "na", "none"}


@dataclass(frozen=True)
class SubtitleEntry:
    """One subtitle line: times in seconds, the clean text, and what ASS says about it (``actor`` is its Name)."""

    start: float
    end: float
    text: str
    actor: str | None = None
    style: str | None = None

    @property
    def cue(self) -> tuple[float, float, str]:
        return self.start, self.end, self.text


CueLike = tuple[float, float, str] | SubtitleEntry


def _tokens(name: str) -> set[str]:
    return {token.lower() for token in _STYLE_TOKEN.findall(name)}


def is_dialogue_style(style: str) -> bool:
    """False for ASS styles of songs, signs, titles and notes ("OP", "ED-Romaji", "Signs", "Episode Title")."""
    return not _tokens(style) & NON_DIALOGUE_STYLES


def _actor(name: str) -> str | None:
    name = " ".join(name.split())
    if not name or not any(ch.isalpha() for ch in name):
        return None
    return None if _tokens(name) & _NOT_ACTOR else name


def _spread(start: float, end: float, texts: Sequence[str]) -> list[tuple[float, float, str]]:
    """Consecutive spans for ``texts`` inside ``[start, end]``, as long as their share of the characters; each gets
    ``MIN_PART_S`` first when the cue is long enough for that."""
    span = end - start
    weights = [max(1, len(text)) for text in texts]
    floor = MIN_PART_S if span >= MIN_PART_S * len(texts) else 0.0
    free = span - floor * len(texts)
    bounds = [start]
    for weight in weights[:-1]:
        nxt = round(bounds[-1] + floor + free * weight / sum(weights), 3)
        bounds.append(max(bounds[-1], min(end, nxt)))
    bounds.append(end)
    return [(bounds[i], bounds[i + 1], text) for i, text in enumerate(texts)]


def _without_label(line: str) -> str:
    """A subtitle line without its dialogue dash / ">>" and its speaker label (``_LABEL``); a leading sound tag stays
    ("[WHISPERING] LUTHOR: Are you suicidal?" -> "[WHISPERING] Are you suicidal?"). Headings and capitalised speech
    keep their colon ("DAY 39: FINAL TRIBAL", "RULE 1: NEVER LOOK BACK.", "WAIT: don't go!")."""
    line = _LINE_LEAD.sub("", line)
    match = _LABEL.match(line)
    if match is None:
        return line
    words = match["name"].split()
    if not words or words[0] in _NOT_LABEL or (match["num"] and words[-1] not in _NUMBERED):
        return line
    return match["tag"] + line[match.end():]


def _said(lines: Sequence[str]) -> str:
    return " ".join(" ".join(_without_label(line).strip() for line in lines).split())


def _dialogue_parts(lines: Sequence[str]) -> list[list[str]] | None:
    """Lines of a cue grouped by who says them, or None when the cue is one person's.

    Two people: at least two lines start with a dialogue dash ("- A" / "- B"), or the first line has none and a later
    line opens with a spaced dash ("A" / "- B"), except a lowercase mid-sentence continuation ("Wait, I'm" / "- not
    done"). A line without a dash continues the one above.
    """
    if len(lines) < 2:
        return None
    dashed = [bool(_DASH.match(line)) for line in lines]
    if sum(dashed) < 2:
        if dashed[0] or sum(dashed) != 1:
            return None
        idx = dashed.index(True)
        if not _DASH_SPACED.match(lines[idx]):
            return None
        rest = _DASH.sub("", lines[idx], count=1).lstrip()
        first_alpha = next((ch for ch in rest if ch.isalpha()), "")
        if first_alpha.islower() and not _SENTENCE_END.search(lines[idx - 1].rstrip()):
            return None
    parts: list[list[str]] = []
    for line, dash in zip(lines, dashed):
        if dash or not parts:
            parts.append([_DASH.sub("", line, count=1) if dash else line])
        else:
            parts[-1].append(line)
    return parts


def _entries_of(start: float, end: float, lines: Sequence[str], actor: str | None = None,
                style: str | None = None) -> list[SubtitleEntry]:
    """Entries of one cue: one, or one per speaker of a dash-separated dialogue."""
    lines = [clean for clean in (_TAGS.sub("", line).strip() for line in lines) if clean]
    parts = _dialogue_parts(lines) if end > start else None
    if parts:
        texts = [text for text in (_said(part) for part in parts) if text]
        if len(texts) >= 2:  # two speakers: the Name of the cue cannot belong to both
            return [SubtitleEntry(s, e, text, None, style) for s, e, text in _spread(start, end, texts)]
    said = _said(lines)
    return [SubtitleEntry(start, end, said, actor, style)] if said else []


def is_ass(text: str) -> bool:
    """Native ASS / SSA: an ``[Events]`` section and ``Dialogue:`` lines."""
    return bool(_ASS_EVENTS.search(text) and _ASS_DIALOGUE.search(text))


def _ass_time(stamp: str) -> float | None:
    found = _ASS_TIME.search(stamp)
    if not found:
        return None
    h, m, sec, frac = found.groups()
    return int(h) * 3600 + int(m) * 60 + int(sec) + int(frac.ljust(3, "0")) / 1000


def _ass_lines(text: str) -> list[str]:
    """Lines of an ASS ``Text`` field: override tags and vector drawings (``{\\p1}``..``{\\p0}``) taken out."""
    kept: list[str] = []
    drawing = False
    for piece in _ASS_BLOCK.split(text):
        if piece.startswith("{") and piece.endswith("}"):
            modes = _ASS_DRAW.findall(piece)
            if modes:
                drawing = int(modes[-1]) > 0
        elif not drawing:
            kept.append(piece)
    return _ASS_BREAK.sub("\n", "".join(kept).replace("\\h", " ")).split("\n")


def _ass_entries(text: str) -> list[SubtitleEntry]:
    fields: list[str] = list(_ASS_FORMAT)
    in_events = False
    entries: list[SubtitleEntry] = []
    for raw in text.splitlines():
        line = raw.strip().lstrip("\ufeff")
        if line.startswith("["):
            in_events = line.lower() == "[events]"
            continue
        kind, colon, body = line.partition(":")
        if not in_events or not colon:
            continue
        kind = kind.strip().lower()
        if kind == "format":
            fields = [name.strip().lower() for name in body.split(",")]
            continue
        if kind != "dialogue":  # "Comment:" lines are not shown
            continue
        values = body.split(",", len(fields) - 1)
        if len(values) < len(fields):
            continue
        row = dict(zip(fields, (value.strip() for value in values)))
        start, end = _ass_time(row.get("start", "")), _ass_time(row.get("end", ""))
        style = row.get("style", "")
        if start is None or end is None or not is_dialogue_style(style):
            continue
        entries.extend(_entries_of(start, end, _ass_lines(row.get("text", "")),
                                   _actor(row.get("name") or row.get("actor") or ""), style or None))
    entries.sort(key=lambda entry: entry.start)  # ASS events need not be in time order; the sort is stable
    seen: set[tuple[float, float, str]] = set()
    unique: list[SubtitleEntry] = []
    for entry in entries:
        key = (entry.start, entry.end, entry.text)
        if key not in seen:
            seen.add(key)
            unique.append(entry)
    return unique


def parse_subtitle_entries(text: str) -> list[SubtitleEntry]:
    """Subtitle lines of SRT, WebVTT or ASS / SSA text: tags, dialogue dashes and all-caps speaker labels taken off,
    two-speaker cues split, non-dialogue ASS styles (songs, signs) and drawings left out."""
    if is_ass(text):
        return _ass_entries(text)
    from stt.subtitles import parse_cue_text, to_srt_text

    entries: list[SubtitleEntry] = []
    for start, end, lines in parse_cue_text(to_srt_text(text)):
        entries.extend(_entries_of(start, end, lines))
    return entries


def subtitle_cues(text: str) -> list[tuple[float, float, str]]:
    """(start s, end s, text) of each subtitle line (``parse_subtitle_entries`` without the ASS extras)."""
    return [entry.cue for entry in parse_subtitle_entries(text)]


def _window(folder: Path, start: float | None, duration: float | None) -> tuple[float, float | None]:
    """Requested [start, end] span in seconds for a partial run (explicit args, else ``source.json``)."""
    source_start = 0.0
    source_duration: float | None = None
    source_path = folder / "source.json"
    if source_path.exists():
        try:
            meta = json.loads(source_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                source_start = float(meta.get("start") or 0.0)
                if meta.get("duration") is not None:
                    source_duration = float(meta["duration"])
        except (OSError, ValueError, TypeError):
            pass
    win_start = float(start) if start is not None else source_start
    win_dur = float(duration) if duration is not None else source_duration
    win_end = win_start + win_dur if win_dur is not None and win_dur > 0 else None
    return max(0.0, win_start), win_end


def check_cues(cues: list[tuple[float, float, str]], asr: list[dict[str, Any]], *,
               min_cues: int = MIN_CUES) -> str | None:
    """Why the subtitles do not fit the episode, or None when they do."""
    if len(cues) < min_cues:
        return f"only {len(cues)} cues (fewer than {min_cues})"
    if any(end < start for start, end, _ in cues):
        return "a cue ends before it starts"
    backwards = sum(1 for a, b in zip(cues, cues[1:]) if b[0] + 1.0 < a[0])
    if backwards > len(cues) * 0.05:
        return f"{backwards} cues go back in time"
    speech = [(r["start"] / 1000, r["end"] / 1000) for r in asr if r.get("end", 0) > r.get("start", 0)]
    total = sum(e - s for s, e in speech)
    if total > 0:
        covered = sum(max(0.0, min(e, ce) - max(s, cs)) for s, e in speech for cs, ce, _ in cues)
        if covered / total < MIN_COVERAGE:
            return f"they cover {100 * covered / total:.0f}% of the recognized speech (another cut or episode?)"
    return None


class _WordSpeakers:
    """Recognized words with a speaker (``words.json``, times in seconds), for "who says most of this span"."""

    def __init__(self, words: Sequence[Mapping[str, Any]]) -> None:
        rows: list[tuple[float, float, str, bool]] = []
        for word in words:
            speaker = word.get("speaker")
            try:
                start, end = float(word["start"]), float(word["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if speaker and end >= start:
                rows.append((start, end, str(speaker), word.get("source") == "ocr"))
        rows.sort(key=lambda row: row[0])
        self._rows = rows
        self._starts = [row[0] for row in rows]
        self._max_len = max((row[1] - row[0] for row in rows), default=0.0)

    def vote(self, start: float, end: float) -> str | None:
        """The speaker with the most word time inside ``[start, end]``; words read off the screen (OCR) count only
        when no spoken word is there."""
        spoken: dict[str, float] = {}
        ocr: dict[str, float] = {}
        lo = bisect.bisect_left(self._starts, start - self._max_len)
        hi = bisect.bisect_right(self._starts, end)
        for w_start, w_end, speaker, is_ocr in self._rows[lo:hi]:
            overlap = min(end, w_end) - max(start, w_start)
            if overlap < 0 or (overlap == 0 and w_end > w_start):
                continue  # a zero-length word inside the span still counts, a word that only touches it does not
            totals = ocr if is_ocr else spoken
            totals[speaker] = totals.get(speaker, 0.0) + max(overlap, 1e-3)
        totals = spoken or ocr
        return max(totals, key=lambda speaker: totals[speaker]) if totals else None  # ties: the earlier speaker


def _cards(speakers: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]] | None) -> dict[str, Mapping[str, Any]]:
    """``speakers.json`` (a list of cards with ``id``, or a mapping by id) as id -> card."""
    if not speakers:
        return {}
    if isinstance(speakers, Mapping):
        return {str(key): card for key, card in speakers.items() if isinstance(card, Mapping)}
    return {str(card["id"]): card for card in speakers if isinstance(card, Mapping) and card.get("id") is not None}


def _own_gender(record: Mapping[str, Any] | None) -> str | None:
    """Gender of the record's speaker: for a line re-gendered by voice, the one before that."""
    if not record:
        return None
    by_voice = record.get("gender_by_voice")
    if isinstance(by_voice, Mapping) and by_voice.get("speaker_gender"):
        return str(by_voice["speaker_gender"])
    return record.get("gender")


def build_records(cues: Sequence[CueLike], asr: list[dict[str, Any]], preserve_non_speech: bool = False, *,
                  words: Sequence[Mapping[str, Any]] | None = None,
                  speakers: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]] | None = None,
                  ) -> list[dict[str, Any]]:
    """``subs.en.json`` records from subtitle cues (tuples or ``SubtitleEntry``).

    The speaker is the one with the most word time under the cue (``words``, the content of ``words.json``); without
    such words, the speaker of the most overlapping ASR record. Gender, ``speaker_name`` and ``person_id`` come from
    that speaker's most overlapping ASR record, then from the speaker's card (``speakers``, ``speakers.json``).
    ``gender_by_voice`` of that record is carried over when the record and the cue largely cover each other.
    With ``preserve_non_speech`` a cue that only describes a sound ("[DINGS]", "(camera whirs)") is marked
    ``non_speech``, and inline sound cues are taken out of the others ("[WHISPERING] Are you suicidal?").
    """
    from stt.show_events import is_non_speech, strip_non_speech_annotations

    word_speakers = _WordSpeakers(words) if words else None
    cards = _cards(speakers)
    by_speaker: dict[str, dict[str, Any]] = {}  # any record of a speaker, for a cue that overlaps none of them
    for record in asr:
        speaker = record.get("speaker")
        if speaker is not None and (speaker not in by_speaker or (
                by_speaker[speaker].get("gender_by_voice") and not record.get("gender_by_voice"))):
            by_speaker[speaker] = record

    records = []
    for n, cue in enumerate(cues, start=1):
        entry = cue if isinstance(cue, SubtitleEntry) else SubtitleEntry(*cue)
        start, end, said = entry.cue
        voted = word_speakers.vote(start, end) if word_speakers else None
        best, owner = 0.0, None  # the most overlapping ASR record
        best_same, owner_same = 0.0, None  # the same among the records of the voted speaker
        for record in asr:
            overlap = min(end, record["end"] / 1000) - max(start, record["start"] / 1000)
            if overlap > best:
                best, owner = overlap, record
            if voted is not None and overlap > best_same and record.get("speaker") == voted:
                best_same, owner_same = overlap, record
        if voted is None:
            speaker = (owner or {}).get("speaker")
        else:
            speaker, best, owner = voted, best_same, owner_same
        profile = owner or (by_speaker.get(speaker) if speaker is not None else None)
        card = cards.get(str(speaker), {}) if speaker is not None else {}
        gender = _own_gender(profile)
        if gender in (None, "", "unknown") and card.get("gender"):
            gender = card["gender"]
        start_ms, end_ms = int(round(start * 1000)), int(round(end * 1000))
        record = {"index": n, "start": start_ms, "end": end_ms, "duration": end_ms - start_ms, "text": [said],
                  "gender": gender or "unknown", "speaker": speaker,
                  "overlap": False, "ocr": False, "subtitle": True}
        name = (profile or {}).get("speaker_name") or card.get("label_ru") or card.get("name")
        if name:
            record["speaker_name"] = name
        person = (profile or {}).get("person_id") or card.get("person_id")
        if person:
            record["person_id"] = person
        by_voice = (owner or {}).get("gender_by_voice")
        if owner and by_voice:
            owner_s = (owner["end"] - owner["start"]) / 1000
            if best >= SIGNIFICANT_OVERLAP * min(end - start, owner_s):
                record["gender"] = owner.get("gender", record["gender"])
                record["gender_by_voice"] = dict(by_voice) if isinstance(by_voice, Mapping) else by_voice
        if entry.actor:
            record["subtitle_actor"] = entry.actor
        if preserve_non_speech:
            spoken = "" if is_non_speech(said) else strip_non_speech_annotations(said)
            if not spoken:  # the original text stays, so the skipped lines show what was left unvoiced
                record["non_speech"] = True
            elif spoken != said:
                record["text"] = [spoken]
        records.append(record)
    return records


def _load_list(path: Path) -> list[dict[str, Any]] | None:
    """A JSON list of objects from ``path``; None when the file is missing or is not one."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        log.warning("subtitles first: %s is unreadable (%s), ignored", path.name, error)
        return None
    return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else None


def mark_asr_non_speech(records: list[dict[str, Any]]) -> bool:
    """The ASR transcript under ``preserve_non_speech`` (the subtitles-first fallback), as ``build_records`` treats a
    cue: a line that only describes a sound is marked ``non_speech`` (its text stays), inline cues are taken out of the
    others ("[WHISPERING] Are you suicidal?" -> "Are you suicidal?"). True when a record changed."""
    from stt.show_events import strip_non_speech_annotations

    changed = False
    for record in records:
        if record.get("non_speech"):
            continue
        value = record.get("text")
        said = " ".join(value) if isinstance(value, list) else str(value or "")
        spoken = strip_non_speech_annotations(said)
        if not spoken and said.strip():
            record["non_speech"] = changed = True
        elif spoken and spoken != said:
            record["text"], changed = [spoken], True
    return changed


def apply_subtitles_first(folder: Path, srt: Path | None, *, preserve_non_speech: bool = False,
                          start: float | None = None, duration: float | None = None) -> bool:
    """Rebuild ``folder/subs.en.json`` from the subtitles ``srt`` when they fit; True when they were used. Without
    them, or when they do not fit, the ASR transcript stays and the report says why (the fallback). When a partial
    run window (``start`` / ``duration``, or ``source.json``) is active, only cues overlapping that window are kept,
    with their absolute timestamps preserved. Speakers come from ``words.json`` and ``speakers.json`` of the folder
    when they are there (``build_records``)."""
    subs_path = folder / "subs.en.json"
    asr = json.loads(subs_path.read_text(encoding="utf-8")) if subs_path.exists() else []
    win_start, win_end = _window(folder, start, duration)
    bounded = win_start > 0.0 or win_end is not None
    reason: str | None = None
    entries: list[SubtitleEntry] = []
    if srt is None or not srt.is_file():
        reason = "no subtitles found"
    else:
        all_entries = parse_subtitle_entries(srt.read_text(encoding="utf-8", errors="replace"))
        if bounded:
            reason = check_cues([e.cue for e in all_entries], [], min_cues=MIN_CUES)
            if reason is None:
                entries = [e for e in all_entries if e.end > win_start and (win_end is None or e.start < win_end)]
                reason = check_cues([e.cue for e in entries], asr, min_cues=1)
        else:
            entries = all_entries
            reason = check_cues([e.cue for e in entries], asr)
    report: dict[str, Any] = {"used": reason is None, "source": str(srt) if srt else None, "cues": len(entries),
                              "asr_records": len(asr)}
    if reason is not None:
        report["fallback"] = f"ASR transcript kept: {reason}"
        log.info("[%s] subtitles first: %s", folder.name, report["fallback"])
        if preserve_non_speech and asr:
            if mark_asr_non_speech(asr):
                write_text_atomic(subs_path, json.dumps(asr, ensure_ascii=False, indent=1) + "\n")
            report["non_speech"] = sum(1 for r in asr if r.get("non_speech"))
    else:
        write_text_atomic(folder / ASR_COPY, json.dumps(asr, ensure_ascii=False, indent=1) + "\n")
        records = build_records(entries, asr, preserve_non_speech, words=_load_list(folder / "words.json"),
                                speakers=_load_list(folder / "speakers.json"))
        write_text_atomic(subs_path, json.dumps(records, ensure_ascii=False, indent=1) + "\n")
        report["non_speech"] = sum(1 for r in records if r.get("non_speech"))
        log.info("[%s] subtitles first: %d subtitle cues replace %d ASR lines", folder.name, len(records), len(asr))
    write_text_atomic(folder / REPORT, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return reason is None
