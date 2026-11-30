"""Which tribe's camp a scene is at, and which tribes a cast member belongs to: a soft prior for who can speak.

Before the merge a scene at one tribe's camp has only that tribe's people in it. Survivor shows where a scene is with a
card ("TAGI TRIBE", "VULA (DAY 4)", a lower third "PAGONG TRIBE"); the season's cast (``<season>.cast.json``, its
``role`` text: "Contestant; Pagong and Rattana tribes; seventh voted out") says which tribes there are and who was in
which. A camp
lasts from its card until another place card or ``HOLD_S``. ``stt.season_voices`` then makes the people of other
tribes a little less likely there (``tribe_penalties``); nobody is ruled out: challenges, Tribal Council and the
"previously on" recap mix the tribes.

The same tribe names also guard who can be a *person*: ``is_nonperson_name`` tells a tribe, a chorus or a group label
("KALO:", "KALO TRIBE", "ALL", "SINGING CHORUS") from a person's name, so such a label never becomes a speaker name, a
subtitle person hint, a voice-bank print or a season voice (S50E04: a tribe's chorus "KALO:" became a person "Kalo"
voiced on 81 lines of the season). Only names are guarded: the words of the lines stay subtitle text.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

import numpy as np

from stt.types import Word

HOLD_S = 180.0  # a camp scene lasts at most this long after its card (the show cuts on without a new card)


def _squash(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def cast_tribes(cast: dict[str, Any]) -> dict[str, set[str]]:
    """Cast name -> its tribes from the role text: "Contestant; Pagong and Rattana tribes; ..." -> {pagong, rattana},
    "Chuay Gahn tribe" -> {chuay gahn}. People whose role names no tribe are left out."""
    out: dict[str, set[str]] = {}
    for person in cast.get("cast") or []:
        if not isinstance(person, dict) or not person.get("name"):
            continue
        found: set[str] = set()
        for clause in re.split(r"[;()]", str(person.get("role") or "")):
            match = re.search(r"([A-Za-z][A-Za-z' ,-]*?)\s+tribes?\b", clause, re.I)
            if not match:
                continue
            for name in re.split(r"\s*(?:,|\band\b|\bthen\b|\blater\b|\bto\b)\s*", match.group(1), flags=re.I):
                name = re.sub(r"^(?:the|original|starting|merged|swapped)\s+", "", name.strip(), flags=re.I).lower()
                if name and name not in ("contestant", "member"):
                    found.add(name)
        if found:
            out[str(person["name"])] = found
    return out


# Words a group label is made of ("SINGING CHORUS", "KALO TRIBE MEMBERS"); with the generic subtitle labels, the place
# words of on-screen cards and the season's tribes they make the vocabulary of ``nonperson_names``.
GROUP_WORDS = frozenset({
    "all", "everyone", "everybody", "crowd", "tribe", "tribes", "chorus", "choir", "singing", "singers", "group",
    "members", "team", "teams", "both", "together", "others", "audience", "castaways", "contestants", "tribal council",
})
_GROUP_EDGES = frozenset({"the", "singing", "tribe", "tribes", "chorus", "choir", "members", "singers", "crowd", "group"})
_SPLIT = re.compile(r"\s*(?:,|&|\+|/|\band\b)\s*")


def _norm(text: str) -> str:
    """Lower case words and single spaces: "KALO  Tribe." -> "kalo tribe"."""
    return " ".join(re.findall(r"[a-z0-9']+", text.lower().replace("’", "'")))


def _strip_group_edges(text: str) -> str:
    words = _norm(text).split()
    while words and words[0] in _GROUP_EDGES:
        words.pop(0)
    while words and words[-1] in _GROUP_EDGES:
        words.pop()
    return " ".join(words)


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def nonperson_names(cast: dict[str, Any] | None, extra: Collection[str] | None = None, *,
                    tribes: bool = True) -> frozenset[str]:
    """Names that are nobody (lower case): the generic subtitle labels ("all", "crowd", "man on tv"), group and place
    words ("chorus", "tribal council"), the season's tribes from the cast's role text ("kalo", "kalo tribe"; only with
    ``tribes``) and ``extra`` (a show's own words, ``nonpersons.extra`` in the config). No tribes without a cast."""
    from stt.assemble import PLACE_WORDS
    from stt.subtitles import GENERIC_LABELS

    out = {_norm(w) for w in (*GENERIC_LABELS, *GROUP_WORDS, *PLACE_WORDS, *(extra or ()))}
    if tribes and cast:
        for names in cast_tribes(cast).values():
            for name in names:
                out |= {_norm(name), _norm(f"{name} tribe")}
    return frozenset(w for w in out if w)


def cast_person(name: str, cast: dict[str, Any] | None) -> dict[str, Any] | None:
    """The cast member whose name, alias or (for a one-word ``name``) one word of them is exactly ``name`` (letters only,
    no fuzzy spelling): a real person of the cast is never a non-person, even when a tribe has the same spelling."""
    key = _key(name)
    if not cast or len(key) < 2:
        return None
    one_word = len(name.split()) == 1
    for person in cast.get("cast") or []:
        if not isinstance(person, dict) or not person.get("name"):
            continue
        spellings = [str(person["name"]), *(str(a) for a in person.get("aliases") or [])]
        if key in {_key(s) for s in spellings} or (one_word and key in {_key(w) for s in spellings for w in s.split()}):
            return person
    return None


def is_nonperson_name(name: str | None, *, cast: dict[str, Any] | None = None,
                      nonpersons: Collection[str] | None = None) -> bool:
    """Whether a speaker name or subtitle label names no person: a tribe, a chorus, a crowd or a place ("KALO",
    "Kalo Tribe", "Singing chorus", "Kalo and Vatu", "ALL"). ``nonpersons``: ``nonperson_names`` (default: those of
    ``cast``). A cast member of that name wins, and so does every name with a word outside the vocabulary ("Dr. Joe",
    "Barry", "Kalo Smith"): only names made of tribe and group words are blocked. The host label is a person."""
    from stt.subtitles import HOST

    if not name or not name.strip() or name == HOST:
        return False
    vocab = nonpersons if nonpersons is not None else nonperson_names(cast)
    if not vocab or cast_person(name, cast) is not None:
        return False
    text = _norm(name)
    if not text:
        return False
    if text in vocab:
        return True
    words = text.split()
    if len(words) > 1 and words[-1] in ("tribe", "tribes"):  # "<any tribe> TRIBE": a group, with or without a cast
        return True
    if not _strip_group_edges(text):  # only group words: "singing chorus", "the tribe"
        return True
    # split raw text before normalizing so composite group separators ("+", "/", ",", "&", "and") are preserved
    parts = [p for p in _SPLIT.split(name.lower().replace("’", "'")) if _norm(p)]
    if not parts:
        return False
    for part in parts:
        norm_part = _norm(part)
        if norm_part in vocab:
            continue
        part_words = norm_part.split()
        if len(part_words) > 1 and part_words[-1] in ("tribe", "tribes"):
            continue
        core = _strip_group_edges(part)
        if core and core not in vocab:
            return False
    return True


@dataclass(frozen=True)
class NonpersonGuard:
    """Which names are nobody (``nonpersons`` in ``stt_config.json``): ``tribes`` adds the season's tribes from the cast
    (Survivor; a show whose cast names no tribes simply has none), ``extra`` a show's own group words."""

    tribes: bool = True
    extra: tuple[str, ...] = ()

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> NonpersonGuard | None:
        """The guard of a config (its ``nonpersons`` section); None when it is switched off."""
        section = (config or {}).get("nonpersons")
        section = section if isinstance(section, dict) else {}
        if not section.get("enabled", True):
            return None
        return cls(tribes=bool(section.get("tribes", True)), extra=tuple(str(w) for w in section.get("extra") or ()))

    def names(self, cast: dict[str, Any] | None) -> frozenset[str]:
        return nonperson_names(cast, self.extra, tribes=self.tribes)

    def argv(self) -> list[str]:
        """The command-line flags of ``stt.transcribe`` and ``stt.speakers`` for this guard."""
        out = ["--nonpersons", "cast" if self.tribes else "generic"]
        return out + (["--nonperson-extra", ",".join(self.extra)] if self.extra else [])

    @classmethod
    def from_args(cls, mode: str, extra: str | None) -> NonpersonGuard | None:
        """The guard of the ``--nonpersons`` / ``--nonperson-extra`` flags (``argv``); None for "off"."""
        if mode == "off":
            return None
        return cls(tribes=mode == "cast", extra=tuple(w.strip() for w in (extra or "").split(",") if w.strip()))


def add_guard_args(parser: Any) -> None:
    """The ``--nonpersons`` / ``--nonperson-extra`` flags of a command line (``NonpersonGuard.argv``)."""
    parser.add_argument("--nonpersons", default="cast", choices=["cast", "generic", "off"],
                        help="Names that are nobody never become a speaker: group words, plus the season's tribes from "
                             "--cast ('cast', default), group words only ('generic') or no guard ('off')")
    parser.add_argument("--nonperson-extra", default=None, help="More comma-separated words that name no person")


def guard_names(mode: str, extra: str | None, cast: dict[str, Any] | None) -> frozenset[str] | None:
    """``nonperson_names`` for the ``add_guard_args`` flags; None when the guard is off."""
    guard = NonpersonGuard.from_args(mode, extra)
    return guard.names(cast) if guard is not None else None


def card_tribe(card: dict[str, Any], tribes: set[str]) -> str | None:
    """The one tribe a place card names ("TAGI TRIBE", "CHUAY GAHNTRIBE", "KUGHA TRIBE" for Kucha, "VULA" + "DAY4");
    None for a person's card ("MITCH" + "CIVA TRIBE": the person's tribe, not a scene), for two tribes or for none.
    The text is compared without spaces and with room for an OCR slip (``tribes``: names from ``cast_tribes``)."""
    text = _squash(re.sub(r"\b(?:tribe|days?|nights?)\b|\d+", " ", str(card.get("text") or ""), flags=re.I))
    text = re.sub(r"tribe$", "", text)
    if len(text) < 3:
        return None
    hits = [t for t in tribes if _squash(t) == text
            or (len(text) >= 4 and difflib.SequenceMatcher(None, _squash(t), text).ratio() >= 0.8)]
    return hits[0] if len(hits) == 1 else None


def camp_spans(cards: list[dict[str, Any]], tribes: set[str], hold_s: float = HOLD_S) -> list[tuple[float, float, str]]:
    """(start, end, tribe) of the camp scenes: from a tribe's place card to the next place card or ``hold_s`` later."""
    from stt.assemble import place_card
    from stt.onscreen import _tribe_words

    seen = _tribe_words([{"text": f"{c.get('text') or ''} {c.get('descriptor') or ''}"} for c in cards])
    places = sorted((c for c in cards if place_card(c, seen) or card_tribe(c, tribes)), key=lambda c: c["start"])
    spans: list[tuple[float, float, str]] = []
    for k, card in enumerate(places):
        tribe = card_tribe(card, tribes)
        if tribe is None:
            continue
        end = card["start"] + hold_s
        later = [c["start"] for c in places[k + 1:] if c["start"] > card["end"] and card_tribe(c, tribes) != tribe]
        if later:
            end = min(end, later[0])
        if spans and spans[-1][2] == tribe and card["start"] <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], end), tribe)  # the same camp shown again: one scene
        else:
            spans.append((float(card["start"]), float(end), tribe))
    return spans


def tribe_penalties(words: list[Word], cards: list[dict[str, Any]], cast: dict[str, Any], people: list[str],
                    penalty: float, hold_s: float = HOLD_S) -> dict[str, np.ndarray]:
    """Person -> per-word score change: ``-penalty`` on the words of a camp scene of a tribe the person was never in.
    ``people``: the cast names of the states (``stt.season_voices`` persons). Empty when the episode shows no camp."""
    if penalty <= 0 or not cast:
        return {}
    of = cast_tribes(cast)
    tribes = set().union(*of.values()) if of else set()
    spans = camp_spans(cards, tribes, hold_s)
    if not spans:
        return {}
    middles = np.array([(w.start + w.end) / 2 for w in words])
    camp: list[str | None] = [None] * len(words)
    for start, end, tribe in spans:
        for i in np.nonzero((middles >= start) & (middles < end))[0]:
            camp[int(i)] = tribe
    out: dict[str, np.ndarray] = {}
    for name in people:
        own = of.get(name)
        if not own:
            continue
        vec = np.array([-penalty if t is not None and t not in own else 0.0 for t in camp])
        if vec.any():
            out[name] = vec
    return out
