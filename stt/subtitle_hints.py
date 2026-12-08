"""Existing subtitles as hints for who speaks (used by ``stt.transcribe --subtitles``).

``labels`` files ("SANDRA: ...") give the words of named lines to a person; ``turns`` files (">>") reward a speaker
change where a new voice starts. Plain files give nothing. The words come from ``stt.subtitles.pin_pieces`` (lines the
audio does not confirm are dropped); the states of the persons and the Viterbi pass are in ``stt.boundaries``.

Labels of a tribe or a group ("KALO:" over a chorus, ``stt.tribes.is_nonperson_name``) give no person when the caller
passes ``nonpersons``. ``short_repair`` (``subtitles.short_hint_repair``, off by default) finds the words of a short
named line again when the ordinary pinning missed them or took other words (``repair_short_lines``).
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stt.boundaries import OWN_STATE, WordHints
from stt.subtitles import (HOST, Piece, PinnedPiece, WordIndex, labelled, names_person, pin_pieces, read_pieces,
                           subtitle_kind, turn_marks, turn_starts)
from stt.types import Word

log = logging.getLogger("stt.subtitle_hints")

MIN_TURN_MARKS = 20  # ">>" marks a file needs to count as marking the changes of voice
MIN_EVIDENCE_LINES = 2  # named lines a state needs before the person is passed on as evidence for its name
MIN_EVIDENCE_SHARE = 0.7  # share of the state's named lines that must name this person
SHORT_LINE_S = 1.5  # ``repair_short_lines``: a named line shorter than this ...
NEIGHBOUR_TOKENS = 5  # ... between two pinned lines of at least this many words ...
NEIGHBOUR_S = 30.0  # ... at most this far away ...
SHIFT_TOLERANCE_S = 0.35  # ... whose shifts agree within this; its words are looked for within this of the cue


@dataclass
class SubtitleInfo:
    """Facts about the subtitle file and its pinning; the report ``subtitle_hints.json`` is built from these and the hints."""

    kind: str
    offset_s: float
    pinned_lines: int  # labelled lines the audio confirmed
    not_confirmed: int  # labelled lines it did not
    line_persons: list[str]  # person of every confirmed labelled line
    blocked: list[str] = field(default_factory=list)  # tribe / group labels that gave no person (``nonpersons``)
    repaired: list[dict[str, Any]] | None = None  # short lines found again (``short_repair``; None: off)


def build_hints(path: Path, words: list[Word], start_s: float = 0.0, *, nonpersons: Collection[str] | None = None,
                cast: dict[str, Any] | None = None, short_repair: bool = False) -> tuple[WordHints, SubtitleInfo]:
    """Hints from a subtitle file for the recognized ``words`` (times from ``start_s`` on the media timeline: the
    subtitles are shifted back by it). A "plain" file gives empty hints. ``nonpersons`` / ``cast``: labels of tribes
    and groups give no person (``stt.tribes``); ``short_repair``: ``repair_short_lines``. The defaults change nothing."""
    pieces = read_pieces(path)
    kind = subtitle_kind(pieces)
    hints = WordHints()
    if kind == "plain":
        return hints, SubtitleInfo(kind, 0.0, 0, 0, [])
    for piece in pieces:
        piece.cue_start -= start_s
        piece.cue_end -= start_s
    pinned, offset = pin_pieces(pieces, words)
    named = labelled(pinned, nonpersons, cast)
    blocked = sorted({p.person for p in pieces
                      if names_person(p.person) and not names_person(p.person, nonpersons, cast)})
    repaired: list[dict[str, Any]] | None = None
    if kind == "labels":
        from stt.subtitles import _exact_block_words

        word_index = WordIndex(words)
        exact_owners: dict[int, set[str]] = defaultdict(set)
        gap_owners: dict[int, set[str]] = defaultdict(set)
        span_words: list[tuple[str, set[int], set[int]]] = []
        for p in named:
            exact = {i for i in _exact_block_words(p, word_index) if words[i].source != "ocr"}
            span = {i for i in range(p.first, p.last + 1) if words[i].source != "ocr"}
            gaps = span - exact
            for i in exact:
                exact_owners[i].add(p.piece.person)
            for i in gaps:
                gap_owners[i].add(p.piece.person)
            span_words.append((p.piece.person, exact, gaps))
        persons: dict[str, set[int]] = defaultdict(set)
        for person, exact, gaps in span_words:
            # Exact matched words win over another piece's unmatched gap words (interleaved dialogue in one cue);
            # a word contested by two different people (exact or gap) stays unpinned rather than picking alphabetically.
            for i in exact:
                if exact_owners[i] == {person}:
                    persons[person].add(i)
            for i in gaps:
                if (not exact_owners.get(i) or exact_owners[i] == {person}) and gap_owners[i] == {person}:
                    persons[person].add(i)
        hints.persons = {person: sorted(idx) for person, idx in persons.items() if idx}
        if short_repair:
            repaired = repair_short_lines(pieces, pinned, words, hints, nonpersons, cast)
        # Broadcast captions name mostly the host ("labels") and mark every other voice with ">>": both count.
        marks = turn_marks(pinned)
        if len(marks) >= MIN_TURN_MARKS:
            hints.turns = set(marks)
    else:
        hints.turns = set(turn_starts(pinned))
    in_file = sum(names_person(p.person, nonpersons, cast) for p in pieces)
    info = SubtitleInfo(kind, round(offset, 2), len(named), in_file - len(named), [p.piece.person for p in named],
                        blocked, repaired)
    log.info("[subtitles] %s: %d lines pinned, %d not confirmed, %d persons, %d turn marks", kind, info.pinned_lines,
             info.not_confirmed, len(hints.persons), len(hints.turns))
    if blocked:
        log.info("[subtitles] labels of no person (tribes, groups): %s", ", ".join(blocked))
    if repaired:
        log.info("[subtitles] %d short named lines found again", len(repaired))
    return hints, info


def _neighbour(pieces: Sequence[Piece], by_piece: dict[int, PinnedPiece]) -> PinnedPiece | None:
    """The first pinned piece of at least ``NEIGHBOUR_TOKENS`` words in ``pieces``."""
    return next((by_piece[id(p)] for p in pieces if len(p.tokens) >= NEIGHBOUR_TOKENS and id(p) in by_piece), None)


def repair_short_lines(pieces: Sequence[Piece], pinned: Sequence[PinnedPiece], words: Sequence[Word], hints: WordHints,
                       nonpersons: Collection[str] | None = None,
                       cast: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Give a short named line (under ``SHORT_LINE_S``) its words when the ordinary pinning missed them or took others.

    Only where it is safe: the nearest long pinned lines before and after it (``NEIGHBOUR_TOKENS`` words, within
    ``NEIGHBOUR_S``) agree on the shift of the subtitles within ``SHIFT_TOLERANCE_S``, and the line's exact words occur
    exactly once within that tolerance of the shifted cue ("yes" twice nearby: nothing is done). Words another label
    already gives to someone else, or where another voice opens inside, are never taken; on-screen captions are no
    candidates (``WordIndex``). The words are added to ``hints.persons``; returns what changed (S51E01-E05: 3 of 905
    lines more right, none worse, all short)."""
    by_piece = {id(p.piece): p for p in pinned}
    index = WordIndex(words)
    owner = {i: person for person, idx in hints.persons.items() for i in idx}
    opens = {p.first for p in pinned if p.piece.opens_turn}
    changes: list[dict[str, Any]] = []
    for j, piece in enumerate(pieces):
        size = len(piece.tokens)
        if (not size or not 0 < piece.cue_end - piece.cue_start < SHORT_LINE_S
                or not names_person(piece.person, nonpersons, cast)):
            continue
        left, right = _neighbour(pieces[j - 1::-1] if j else [], by_piece), _neighbour(pieces[j + 1:], by_piece)
        if (left is None or right is None or piece.cue_start - left.piece.cue_end > NEIGHBOUR_S
                or right.piece.cue_start - piece.cue_end > NEIGHBOUR_S
                or abs(left.offset - right.offset) > SHIFT_TOLERANCE_S):
            continue
        shift = (left.offset + right.offset) / 2
        a, b = index.between(piece.cue_start + shift - SHIFT_TOLERANCE_S, piece.cue_end + shift + SHIFT_TOLERANCE_S)
        found = [k for k in range(a, b - size + 1) if index.toks[k:k + size] == piece.tokens]
        if len(found) != 1:
            continue
        wanted = index.index[found[0]:found[0] + size]
        mine = set(hints.persons.get(piece.person, []))
        if set(wanted) <= mine:
            continue
        if any(owner.get(i, piece.person) != piece.person for i in wanted) or any(i in opens for i in wanted[1:]):
            continue
        hints.persons[piece.person] = sorted(mine | set(wanted))
        owner.update({i: piece.person for i in wanted})
        old = by_piece.get(id(piece))
        changes.append({"label": piece.person, "text": piece.text, "start": round(piece.cue_start, 3),
                        "old": [old.first, old.last] if old else None, "words": [wanted[0], wanted[-1]]})
    return changes


def state_persons(hints: WordHints, info: SubtitleInfo) -> dict[str, tuple[str, int]]:
    """State -> (person, named lines) for the states whose named lines are mostly one person's. A state of a person's own
    ("P:SEAN", made by ``plan_states`` from that person's named words, at least ``WordHints.min_words`` of them) is that
    person's even with a single named line: on S01E01 "P:SEAN" and "P:DIRK" stayed unnamed, so the season voices never
    got them."""
    lines: dict[str, Counter[str]] = defaultdict(Counter)
    for person in info.line_persons:
        state = hints.state_of.get(person)
        if state is not None:
            lines[state][person] += 1
    out = {}
    for state, votes in lines.items():
        person, n = votes.most_common(1)[0]
        own = state == OWN_STATE + person
        if own or (n >= MIN_EVIDENCE_LINES and n / sum(votes.values()) >= MIN_EVIDENCE_SHARE):
            out[state] = (person, n)
    return out


def evidence(hints: WordHints, info: SubtitleInfo) -> dict[str, list[str]]:
    """State -> naming evidence for ``speakers.json`` ``on_screen`` (the naming LLM reads it like an OCR caption label).
    The host gets "host per subtitles", not a name."""
    return {state: [f"host per subtitles x{n}" if person == HOST else f"caption label: {person} x{n}"]
            for state, (person, n) in state_persons(hints, info).items()}


def subtitle_persons(hints: WordHints, info: SubtitleInfo) -> dict[str, str]:
    """State -> the one person (never the host) that the subtitles name for it."""
    return {state: person for state, (person, _) in state_persons(hints, info).items() if person != HOST}


def report(hints: WordHints, info: SubtitleInfo, words: list[Word], own: list[str | None]) -> dict[str, Any]:
    """The content of ``subtitle_hints.json``. ``words``: the final words, ``own``: their diarizer labels before the hints."""
    return {
        "kind": info.kind,
        "offset_s": info.offset_s,
        "pinned_lines": info.pinned_lines,
        "not_confirmed": info.not_confirmed,
        "fixed_words": len(hints.fixed),
        "turns": len(hints.turns),
        "persons": {person: {"label": hints.state_of.get(person), "words": len(idx)}
                    for person, idx in sorted(hints.persons.items())},
        "relabelled": sum(words[i].speaker != own[i] for i in hints.fixed),
        **({"blocked_labels": info.blocked} if info.blocked else {}),
        **({"short_repaired": info.repaired} if info.repaired is not None else {}),
    }
