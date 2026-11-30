"""Lines that are no dialogue: non-speech events ("[laughter]", "(applause)", "♪ ... ♪") and the opening / ending.

Both are policies of a show profile (``stt.shows``: ``preserve_non_speech``, ``skip_op_ed``). They only mark lines:
``stt.dub`` leaves the marked lines unvoiced (the original sound stays audible under the voice-over) and ``stt.crowd``
never turns them into generated shouts. No time is ever moved: an opening that is skipped keeps every later line at its
absolute time on the video and in the subtitles.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

# A bracketed sound description: the whole line is one, or several ("[laughter] [applause]").
_SOUND_WORDS = (r"laugh\w*|chuckl\w*|giggl\w*|applau\w*|cheer\w*|clap\w*|music\w*|sing\w*|song|humm\w*|whistl\w*|"
                r"scream\w*|gasp\w*|sigh\w*|groan\w*|cry\w*|crying|sob\w*|cough\w*|sniff\w*|grunt\w*|pant\w*|"
                r"crowd\w*|audience|indistinct\w*|inaudible|chatter\w*|murmur\w*|silence|static|beep\w*|"
                r"theme|opening|ending|bell\w*|thunder\w*|explosion\w*|footsteps|door\w*|knock\w*|phone\w*|ring\w*")
_BRACKET = re.compile(r"^\s*(?:[\[(（【][^\])）】]*[\])）】]\s*)+$")
_SOUND = re.compile(rf"\b(?:{_SOUND_WORDS})\b", re.IGNORECASE)
_MUSIC = re.compile(r"^[\s♪♫#~]*$|^\s*[♪♫#].*[♪♫#]\s*$")
_OP_ED_MARK = re.compile(r"^\s*[\[(（【]?\s*(?:op|ed|opening|ending|opening theme|ending theme|theme song|"
                         r"オープニング|エンディング)\s*[\])）】]?\s*$", re.IGNORECASE)
_OP_ED_TITLE = re.compile(r"^(?:op|ed|opening|ending|intro|outro|credits|opening credits|ending credits|"
                          r"opening theme|ending theme|theme song|オープニング|エンディング)\b", re.IGNORECASE)


def _text(record: dict[str, Any], key: str = "text_en") -> str:
    value = record.get(key, record.get("text"))
    return " ".join(value) if isinstance(value, list) else str(value or "")


def is_non_speech(text: str) -> bool:
    """A subtitle line that only describes a sound: "[laughter]", "(applause)", "(LAUGHS)", "[music]", "♪ ... ♪".
    A line with words besides the description ("(laughs) That was close") is dialogue."""
    stripped = text.strip()
    if not stripped:
        return False
    if _MUSIC.match(stripped) and any(c in stripped for c in "♪♫#"):
        return True
    if _BRACKET.match(stripped):
        inner = re.sub(r"[\[\]()（）【】]", " ", stripped)
        return bool(_SOUND.search(inner))  # "[JEFF]" (a label) is no sound
    return False


def mark_non_speech(records: Iterable[dict[str, Any]], key: str = "text_en") -> int:
    """Set ``non_speech: true`` on the records whose text is a sound description; returns how many."""
    count = 0
    for record in records:
        if record.get("non_speech") or is_non_speech(_text(record, key)):
            record["non_speech"] = True
            count += 1
    return count


def chapter_op_ed(chapters: Sequence[dict[str, Any]]) -> list[tuple[float, float]]:
    """Opening / ending intervals (seconds) from the video's chapters (``title``, ``start``, ``end``; as ffprobe or
    ``source.json`` gives them): the chapters titled OP, ED, Opening, Ending, Intro, Outro, Credits."""
    found = []
    for chapter in chapters:
        title = str(chapter.get("title") or (chapter.get("tags") or {}).get("title") or "").strip()
        try:
            start = float(chapter.get("start_time", chapter.get("start")))
            end = float(chapter.get("end_time", chapter.get("end")))
        except (TypeError, ValueError):
            continue
        if title and _OP_ED_TITLE.match(title) and end > start:
            found.append((start, end))
    return found


def marker_op_ed(records: Sequence[dict[str, Any]], key: str = "text_en") -> list[tuple[float, float]]:
    """Intervals (seconds) of the lines marked as the opening / ending in the subtitles ("[OP]", "(Ending)") or by an
    ``op_ed`` field; a song's lyrics right after such a mark are inside its interval only when marked too."""
    return [(r["start"] / 1000, r["end"] / 1000) for r in records
            if r.get("op_ed") or _OP_ED_MARK.match(_text(r, key))]


def op_ed_intervals(policy: Any, records: Sequence[dict[str, Any]] = (),
                    chapters: Sequence[dict[str, Any]] = ()) -> list[tuple[float, float]]:
    """Merged opening / ending intervals of an episode (seconds on the media timeline) under ``policy``
    (``stt.shows.OpEdPolicy``): explicit intervals, chapters (when ``policy.chapters``) and subtitle markers
    (when ``policy.markers``). Empty when the policy is off."""
    if not policy.enabled:
        return []
    spans = list(policy.intervals)
    if policy.chapters:
        spans += chapter_op_ed(chapters)
    if policy.markers:
        spans += marker_op_ed(records)
    merged: list[tuple[float, float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def in_intervals(start_ms: float, end_ms: float, intervals: Sequence[tuple[float, float]], share: float = 0.5) -> bool:
    """Whether at least ``share`` of a line (milliseconds) lies inside the intervals (seconds)."""
    start, end = start_ms / 1000, end_ms / 1000
    inside = sum(max(0.0, min(end, b) - max(start, a)) for a, b in intervals)
    return inside > 0 and inside / max(end - start, 1e-3) >= share


def media_chapters(media: Any, timeout_s: float = 60.0) -> list[dict[str, Any]]:
    """The video's chapters (``title``, ``start``, ``end`` in seconds) read by ffprobe (next to ffmpeg); none when the
    video has no chapters or ffprobe is missing."""
    import json
    import shutil
    import subprocess
    from pathlib import Path

    from utils.ffmpeg import ffmpeg_exe

    try:
        sibling = Path(ffmpeg_exe()).with_name("ffprobe")
        probe = str(sibling) if sibling.exists() else shutil.which("ffprobe")
        if not probe:
            return []
        report = subprocess.run([probe, "-v", "error", "-print_format", "json", "-show_chapters", str(media)],
                                capture_output=True, text=True, timeout=timeout_s)
        chapters = json.loads(report.stdout or "{}").get("chapters") or []
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    return [{"title": (c.get("tags") or {}).get("title", ""), "start": c.get("start_time"), "end": c.get("end_time")}
            for c in chapters]
