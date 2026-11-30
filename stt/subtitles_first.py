"""Existing subtitles as the transcript (``show.subtitles_first``): their text and timing, the ASR's speakers.

For shows with good subtitles of the original language (anime fansubs and official tracks), the subtitles are better
than any recognition: exact text, cut into lines by a person. With ``subtitles_first`` the transcript stage still runs
the ASR and the diarizer (who speaks, voices, genders need them), then ``apply_subtitles_first`` rebuilds
``subs.en.json`` from the subtitles: one record per subtitle cue, its speaker and gender taken from the ASR record that
overlaps it most. The ASR transcript is kept as ``subs.en.asr.json``; ``subtitles_first.json`` says what was used.

The subtitles must fit the episode (``check_cues``): at least ``MIN_CUES`` cues, times that go forward, and cover
``MIN_COVERAGE`` of the ASR's speech. Otherwise, and when there are none, the ASR transcript stays (the fallback).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from utils.atomic_io import write_text_atomic

log = logging.getLogger(__name__)

MIN_CUES = 10
MIN_COVERAGE = 0.3  # share of the ASR's speech time under some subtitle cue
ASR_COPY = "subs.en.asr.json"
REPORT = "subtitles_first.json"
_LABEL = re.compile(r"^\s*(?:-\s*)?(?:[A-Z][A-Z .'\-]{1,30}:\s+)?")
_TAGS = re.compile(r"<[^>]+>|\{\\[^}]*\}")


def subtitle_cues(text: str) -> list[tuple[float, float, str]]:
    """(start s, end s, text) of each cue: formatting tags, dashes and all-caps speaker labels taken off."""
    from stt.subtitles import parse_cue_text, to_srt_text

    cues = []
    for start, end, lines in parse_cue_text(to_srt_text(text)):
        said = " ".join(_LABEL.sub("", _TAGS.sub("", line)).strip() for line in lines)
        said = " ".join(said.split())
        if said:
            cues.append((start, end, said))
    return cues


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


def build_records(cues: list[tuple[float, float, str]], asr: list[dict[str, Any]],
                  preserve_non_speech: bool = False) -> list[dict[str, Any]]:
    """``subs.en.json`` records from subtitle cues; speaker, gender and names from the most overlapping ASR record."""
    from stt.show_events import is_non_speech

    records = []
    for n, (start, end, said) in enumerate(cues, start=1):
        best, owner = 0.0, None
        for record in asr:
            overlap = min(end, record["end"] / 1000) - max(start, record["start"] / 1000)
            if overlap > best:
                best, owner = overlap, record
        start_ms, end_ms = int(round(start * 1000)), int(round(end * 1000))
        record = {"index": n, "start": start_ms, "end": end_ms, "duration": end_ms - start_ms, "text": [said],
                  "gender": (owner or {}).get("gender", "unknown"), "speaker": (owner or {}).get("speaker"),
                  "overlap": False, "ocr": False, "subtitle": True}
        for key in ("speaker_name",):
            if owner and owner.get(key):
                record[key] = owner[key]
        if preserve_non_speech and is_non_speech(said):
            record["non_speech"] = True
        records.append(record)
    return records


def apply_subtitles_first(folder: Path, srt: Path | None, *, preserve_non_speech: bool = False,
                          start: float | None = None, duration: float | None = None) -> bool:
    """Rebuild ``folder/subs.en.json`` from the subtitles ``srt`` when they fit; True when they were used. Without
    them, or when they do not fit, the ASR transcript stays and the report says why (the fallback). When a partial
    run window (``start`` / ``duration``, or ``source.json``) is active, only cues overlapping that window are kept,
    with their absolute timestamps preserved."""
    subs_path = folder / "subs.en.json"
    asr = json.loads(subs_path.read_text(encoding="utf-8")) if subs_path.exists() else []
    win_start, win_end = _window(folder, start, duration)
    bounded = win_start > 0.0 or win_end is not None
    reason: str | None = None
    cues: list[tuple[float, float, str]] = []
    if srt is None or not srt.is_file():
        reason = "no subtitles found"
    else:
        all_cues = subtitle_cues(srt.read_text(encoding="utf-8", errors="replace"))
        if bounded:
            reason = check_cues(all_cues, [], min_cues=MIN_CUES)
            if reason is None:
                cues = [c for c in all_cues if c[1] > win_start and (win_end is None or c[0] < win_end)]
                reason = check_cues(cues, asr, min_cues=1)
        else:
            cues = all_cues
            reason = check_cues(cues, asr)
    report: dict[str, Any] = {"used": reason is None, "source": str(srt) if srt else None, "cues": len(cues),
                              "asr_records": len(asr)}
    if reason is not None:
        report["fallback"] = f"ASR transcript kept: {reason}"
        log.info("[%s] subtitles first: %s", folder.name, report["fallback"])
        if preserve_non_speech and asr:
            from stt.show_events import mark_non_speech

            if mark_non_speech(asr, key="text"):
                write_text_atomic(subs_path, json.dumps(asr, ensure_ascii=False, indent=1) + "\n")
    else:
        write_text_atomic(folder / ASR_COPY, json.dumps(asr, ensure_ascii=False, indent=1) + "\n")
        records = build_records(cues, asr, preserve_non_speech)
        write_text_atomic(subs_path, json.dumps(records, ensure_ascii=False, indent=1) + "\n")
        report["non_speech"] = sum(1 for r in records if r.get("non_speech"))
        log.info("[%s] subtitles first: %d subtitle cues replace %d ASR lines", folder.name, len(records), len(asr))
    write_text_atomic(folder / REPORT, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return reason is None
