"""Season voices: every word is assigned again over the people the pipeline named in the whole season.

The word-level speaker assignment (``stt.boundaries``) compares each word with the average voice of the diarizer's
clusters of one episode, and a cluster often mixes people. After the first pass of every episode (transcript and naming
done) this optional stage

1. sums the word embeddings under each named person over the season (``<season>.season_voices.npz``, beside the voice
   bank; a person needs ``min_words`` words; words of named subtitle lines count for the person too),
2. assigns the words of every episode again with the Viterbi pass of ``stt.boundaries`` over the season's people and the
   episode's clusters that carry no name (a cluster change of the diarizer is a cheap switch), smooths like the first pass,
3. rewrites ``words.json``, ``subs.en.json``, ``subs.en.srt``, ``subs.en.speakers.srt`` and ``speakers.json`` (one speaker
   per person) and writes ``season_voices.json`` (what moved).

The first-pass files are kept once as ``*.before_voices.json``; the stage always starts from them, so a rerun (also with
more episodes in the season) gives the same result as a first run. No LLM and no GPU: the word embeddings of the first
pass are reused (``words.emb.<model>.npz``). A voice without a name that the voice bank gave a season identity
("V03", ``stt.voice_bank``) is a person of the season too, keyed by that id (``"name": null, "identity": "V03"`` on its
card). Off by default (``season_voices`` in ``stt_config.json``).

With a non-person guard (``nonpersons`` in ``stt_config.json``, ``stt.tribes``) a tribe or a group ("Kalo", a chorus
labelled "KALO:") is nobody here: a card with such a name counts as unnamed, such subtitle labels and name cards give no
words, and no season voice or Viterbi state is made of it; a name set in ``speakers.override.json`` is kept.

    subs_env/bin/python -m stt.season_voices output/stt [--episodes "*S51*"] [--dry-run]
"""

from __future__ import annotations

import argparse
import copy
import fnmatch
import hashlib
import json
import logging
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Collection
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from stt.assemble import Cue, CueOptions, assign_speakers, smooth_speakers
from stt.boundaries import OWN_STATE, RelabelParams, WordHints, _centroids, _viterbi, restore_fixed
from stt.diarize import Diarization
from stt.runner import load_json, save_json
from stt.types import Word
from stt.voice_bank import is_identity

log = logging.getLogger("stt.season_voices")

SCHEMA = "season-voices-v3"  # bumped 08.12: cast-safe grouping and per-word SDH hint fixes
STATE_PREFIX = "V:"  # state / ``diarizer_label`` of a person: "V:<name>"
BEFORE = ".before_voices"  # words.before_voices.json, speakers.before_voices.json, subs.en.before_voices.json
REPORT = "season_voices.json"
MIN_WORDS = 20  # words a person needs over the season
SWITCH_PENALTY = 0.3  # the penalties of the first pass (x1.0); the diarizer's cluster change is a cheap switch
TURN_BONUS = 0.15
FILES = ("words", "speakers", "subs.en")  # the files the stage replaces (all .json)
DISSOLVE_REJECT_COS = 0.45  # a word of a dissolved cluster this unlike every known person is a stranger's
DISSOLVE_MIN_WORDS = 5  # stranger words a dissolved cluster needs to stay as a residual state of its own


# ---------------------------------------------------------------- names -> people
def clean_name(name: str) -> str:
    return " ".join(name.split())


def cast_spellings(name: str, cast: dict[str, Any] | None) -> list[str]:
    """Every spelling the cast gives the one member ``name`` refers to (its name and aliases: "Kilby", "Danny Kilby",
    "Danny"); empty without a cast or a clear member."""
    from stt.cast import find_member

    member = find_member(name, cast) if cast else None
    return [str(member["name"]), *(str(a) for a in member.get("aliases") or [])] if member else []


def group_names(counts: dict[str, int], cast: dict[str, Any] | None = None, merge: bool = True) -> dict[str, str]:
    """Raw speaker name (or identity) -> person key. Spellings of one name (``voice_bank.same_person``: "Jon"/"John Misch", "Jeff"/"Jeff
    Probst") are one person, keyed by the spelling with most words (the longer one on a tie); so are names the cast
    lists as one member's name and aliases ("Danny Kilby" / "Kilby", S51). Two names that resolve to different members
    of ``cast`` are never merged. ``merge`` off (``voice_bank.merge_identities``: anime) keeps every spelling apart
    except the cast's own aliases of one member."""
    from stt.cast import distinct_cast_members
    from stt.voice_bank import same_person

    keys: list[str] = []
    out: dict[str, str] = {}
    member_key: dict[str, str] = {}  # cast member -> the key of the first (largest) name that resolved to it
    for name in sorted(counts, key=lambda n: (-counts[n], -len(n), n)):
        if is_identity(name):  # a voice identity is its own person
            out[name] = name
            continue
        spellings = cast_spellings(name, cast)
        key = member_key.get(spellings[0]) if spellings else None
        if key is None:
            key = next((k for k in keys if k == name
                        or (merge and same_person(name, k) and not distinct_cast_members(name, k, cast))), None)
        if key is None:
            keys.append(name)
            key = name
        if spellings:
            member_key.setdefault(spellings[0], key)
        out[name] = key
    return out


@dataclass
class SeasonVoices:
    """The season's people: unit voice vectors, word counts and one speaker card each (``cards``, the largest one)."""

    names: list[str]
    vectors: np.ndarray  # (people, d), unit
    counts: list[int]
    model: str
    episodes: list[str] = field(default_factory=list)
    fingerprint: str = ""
    cards: dict[str, dict[str, Any]] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)  # lower-case alias -> name (the season's cast list)
    cast: dict[str, Any] = field(default_factory=dict)  # the season's cast (``<season>.cast.json``): resolves subtitle labels
    nonpersons: frozenset[str] | None = None  # names that are nobody (``stt.tribes.nonperson_names``); None: no guard
    manual: frozenset[str] = frozenset()  # names preserved by a card-level manual override (never unlocks automatic cards)
    short_hint_repair: bool = False  # ``stt.subtitle_hints.repair_short_lines`` for the subtitle hints
    merge_identities: bool = True  # off (anime): names match exactly (and by the cast's aliases), never by spelling
    core_roles: tuple[str, ...] | None = None  # role words of core people (``show.core_roles``); None: contestant|host

    def __len__(self) -> int:
        return len(self.names)

    def nobody(self, name: str | None) -> bool:
        """Whether a name or label is a tribe or a group under the guard (``stt.tribes.is_nonperson_name``)."""
        if self.nonpersons is None or not name:
            return False
        from stt.tribes import is_nonperson_name

        return is_nonperson_name(name, cast=self.cast or None, nonpersons=self.nonpersons)

    def person_of(self, name: str | None) -> str | None:
        """The person (key) a speaker name or identity belongs to, or None when the season has no such person.
        An identity matches exactly only; two distinct members of ``self.cast`` never match each other."""
        if not name:
            return None
        from stt.cast import distinct_cast_members
        from stt.voice_bank import same_person

        name = clean_name(name)
        if name in self.names:
            return name
        if is_identity(name):
            return None
        if not self.merge_identities:
            same_person = lambda a, b: a.casefold() == b.casefold()  # noqa: E731 - exact names only
        order = sorted(range(len(self.names)), key=lambda j: -(self.counts[j] if self.counts else 0))  # no counts while building
        spellings = cast_spellings(name, self.cast) if self.cast else []
        if spellings:
            # Match by the cast member's own canonical name / aliases first, never crossing into another cast member.
            for spelling in spellings:
                found = next((self.names[j] for j in order if not is_identity(self.names[j])
                              and (self.names[j].casefold() == spelling.casefold()
                                   or (same_person(spelling, self.names[j])
                                       and not distinct_cast_members(spellings[0], self.names[j], self.cast)))), None)
                if found is not None:
                    return found
            return None
        return next((self.names[j] for j in order if not is_identity(self.names[j])
                     and same_person(name, self.names[j])
                     and not distinct_cast_members(name, self.names[j], self.cast)), None)

    def by_first_name(self, label: str) -> str | None:
        """The one person whose first name is ``label``'s (case-insensitive); None when none or several."""
        from stt.cast import distinct_cast_members, member_for_label
        from stt.subtitles import HOST, HOST_LABELS

        member = member_for_label(label, self.cast) if self.cast else None
        if member is not None:  # the cast says who the label is ("B.B" = B.B. Andersen, "_HOST" = the host)
            person = self.person_of(member["name"])
            if person is not None:
                return person
        if label == HOST:
            found = [n for n in self.names if not is_identity(n)
                     and (n.upper() in HOST_LABELS or n.upper().split()[0] in HOST_LABELS)]
        else:
            first = label.lower().split()[0] if label.split() else ""
            found = [n for n in self.names if not is_identity(n) and n.lower().split()[0] == first] if first else []
        if not found and label != HOST:  # subtitles also use surnames and nicknames: "KILBY", "JELLY"
            wanted = label.lower()
            person = self.aliases.get(wanted)
            found = [person] if person in self.names else [n for n in self.names
                                                           if not is_identity(n) and wanted in n.lower().split()]
        if member is not None:
            found = [n for n in found if not distinct_cast_members(member["name"], n, self.cast)]
        return found[0] if len(found) == 1 else None

    def own_member(self, label: str) -> dict[str, Any] | None:
        """The cast member a subtitle label stands for (None without a cast or a clear member)."""
        from stt.cast import member_for_label

        return member_for_label(label, self.cast) if self.cast else None

    def own_name(self, label: str) -> str:
        """Name of a person the subtitles name but the first pass never did: the cast's spelling ("SEAN" -> "Sean Kenniff",
        "_HOST" -> "Jeff Probst"), else the label in title case."""
        member = self.own_member(label)
        return member["name"] if member else label.title()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as handle:
            np.savez(handle, names=np.array(self.names), vectors=self.vectors.astype(np.float32),
                     counts=np.array(self.counts, dtype=np.int64), model=np.array(self.model),
                     episodes=np.array(json.dumps(self.episodes)), fingerprint=np.array(self.fingerprint),
                     cards=np.array(json.dumps(self.cards, ensure_ascii=False)), schema=np.array(SCHEMA))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> SeasonVoices | None:
        try:
            with np.load(path) as data:
                if str(data["schema"]) != SCHEMA:
                    return None
                return cls(names=[str(n) for n in data["names"]], vectors=data["vectors"].astype(np.float64),
                           counts=[int(c) for c in data["counts"]], model=str(data["model"]),
                           episodes=json.loads(str(data["episodes"])), fingerprint=str(data["fingerprint"]),
                           cards=json.loads(str(data["cards"])))
        except (OSError, KeyError, ValueError):
            return None


# ---------------------------------------------------------------- first-pass data of an episode
def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def before_path(folder: Path, name: str) -> Path:
    return folder / f"{name}{BEFORE}.json"


def written_by_stage(folder: Path) -> bool:
    """Whether the transcript files in ``folder`` are still the ones this stage wrote (its report says so)."""
    report, words = folder / REPORT, folder / "words.json"
    if not (report.exists() and words.exists()):
        return False
    try:
        return load_json(report).get("written", {}).get("words") == _sha(words)
    except (OSError, ValueError, AttributeError):
        return False


def restore_first_pass(folder: Path) -> bool:
    """Move the saved first pass (``*.before_voices.json``) back in place of this stage's output, before the naming
    stage runs again: the naming then works on the first-pass speakers (the ids ``speakers.override.json`` uses), and
    this stage starts from the new names instead of the saved old ones. False when there is nothing to restore."""
    saved = {n: before_path(folder, n) for n in FILES}
    if not all(p.exists() for p in saved.values()) or not written_by_stage(folder):
        return False
    for name, path in saved.items():
        path.replace(folder / f"{name}.json")
    return True


def first_pass_ids(folder: Path) -> dict[str, str]:
    """Speaker id in ``speakers.json`` now -> the id of the same speaker in the first pass (the ids the naming stage and
    ``speakers.override.json`` use). The same ids while the files are the first pass. After this stage, a cluster
    without a name keeps its diarizer label, which finds its first-pass card; people (one card per person, made by
    this stage) have no first-pass id and are left out."""
    try:
        current = load_json(folder / "speakers.json")
    except (OSError, ValueError):
        return {}
    if not isinstance(current, list):
        return {}
    saved = before_path(folder, "speakers")
    if not (written_by_stage(folder) and saved.exists()):
        return {c["id"]: c["id"] for c in current if isinstance(c, dict) and c.get("id")}
    by_label: dict[Any, list[str]] = defaultdict(list)
    for card in load_json(saved):
        if isinstance(card, dict) and card.get("id"):
            by_label[card.get("diarizer_label")].append(card["id"])
    mapping: dict[str, str] = {}
    for card in current:
        if not isinstance(card, dict) or not card.get("id"):
            continue
        label = card.get("diarizer_label")
        ids = by_label.get(label) or []
        if label and not str(label).startswith(STATE_PREFIX) and len(ids) == 1:
            mapping[card["id"]] = ids[0]
    return mapping


def first_pass_files(folder: Path) -> tuple[dict[str, Path], bool]:
    """The first-pass files to read (words, speakers, subs.en) and whether they are the saved originals.

    The saved ``*.before_voices.json`` are the first pass as long as the files in the folder are still what this stage wrote;
    otherwise the transcript was made again since (the files in the folder are the new first pass)."""
    current = {n: folder / f"{n}.json" for n in FILES}
    saved = {n: before_path(folder, n) for n in FILES}
    report = folder / REPORT
    if all(p.exists() for p in saved.values()) and report.exists() and current["words"].exists():
        try:
            if load_json(report).get("written", {}).get("words") == _sha(current["words"]):
                return saved, True
        except (OSError, ValueError):
            pass
    return current, False


def _season_card_key(card: dict[str, Any]) -> str | None:
    """Person key of a card for season voices: name, else a print-tier identity (pool-only ``identity_pool`` cards
    serve ``ref_pool`` cloning clips only and never enter SeasonVoices or ``core_people``)."""
    from stt.voice_bank import person_key

    if not card.get("name") and card.get("identity_pool"):
        return None
    return person_key(card)


@dataclass
class EpisodeData:
    folder: Path
    words: list[Word]  # on the audio timeline (the media offset taken off)
    raw_words: list[dict[str, Any]]
    cards: list[dict[str, Any]]
    records: list[dict[str, Any]]
    offset: float
    emb: np.ndarray
    original: bool  # read from the saved ``*.before_voices.json``
    sources: dict[str, Path]

    def card_of(self, speaker_id: str | None) -> dict[str, Any] | None:
        return next((c for c in self.cards if c["id"] == speaker_id), None)

    def word_names(self) -> list[str | None]:
        """The name of the speaker of every word (None: no speaker, or one without a name)."""
        names = {c["id"]: clean_name(c["name"]) for c in self.cards if c.get("name")}
        return [names.get(w.get("speaker")) for w in self.raw_words]

    def word_keys(self) -> list[str | None]:
        """The person key (name, else print-tier identity) of the speaker of every word (None: no speaker, pool-only
        identity, or neither)."""
        keys = {c["id"]: k for c in self.cards if (k := _season_card_key(c))}
        return [keys.get(w.get("speaker")) for w in self.raw_words]


def _offset(folder: Path) -> float:
    source = folder / "source.json"
    try:
        return float(load_json(source).get("start") or 0.0) if source.exists() else 0.0
    except (OSError, ValueError):
        return 0.0


def embedding_path(folder: Path, model: str) -> Path:
    from stt.refine_speakers import model_cache_key

    return folder / f"words.emb.{model_cache_key(model)}.npz"


def load_episode(folder: Path, model: str) -> EpisodeData | None:
    """The first pass of an episode, or None when it is not done (no words, speakers or word embeddings) or the word
    embeddings do not belong to the words."""
    sources, original = first_pass_files(folder)
    emb_path = embedding_path(folder, model)
    missing = [p.name for p in (*sources.values(), emb_path) if not p.exists()]
    if missing:
        log.info("[%s] no first pass yet (missing %s)", folder.name, ", ".join(missing))
        return None
    raw = load_json(sources["words"])
    offset = _offset(folder)
    words = [Word(w["start"] - offset, w["end"] - offset, w["text"], w.get("score"), None, w.get("source"),
                  bool(w.get("caption"))) for w in raw]
    try:
        with np.load(emb_path) as data:
            emb, starts, ends = data["emb"], data["starts"], data["ends"]
    except (OSError, KeyError, ValueError) as error:
        log.warning("[%s] word embeddings unreadable (%s)", folder.name, error)
        return None
    if not _times_match(starts, ends, words) or len(emb) != len(words):
        log.warning("[%s] %s does not belong to words.json (different words); skipped", folder.name, emb_path.name)
        return None
    return EpisodeData(folder, words, raw, load_json(sources["speakers"]), load_json(sources["subs.en"]), offset,
                       emb.astype(np.float64), original, sources)


def _times_match(starts: np.ndarray, ends: np.ndarray, words: list[Word]) -> bool:
    """Whether stored word embeddings (their word start/end times) belong to these words."""
    return (len(starts) == len(words) and len(ends) == len(words)
            and bool(np.allclose(starts, [w.start for w in words], atol=2e-3))
            and bool(np.allclose(ends, [w.end for w in words], atol=2e-3)))


def _stale_embeddings(path: Path, words: list[Word]) -> bool:
    """True when ``path`` holds word embeddings of other words (the transcript was rebuilt since): recompute them."""
    try:
        with np.load(path) as data:
            return not _times_match(data["starts"], data["ends"], words) or len(data["emb"]) != len(words)
    except (OSError, KeyError, ValueError):
        return True


def _diarization_speakers(path: Path) -> set[str] | None:
    """The speakers of the diarization file ``path``; None when it cannot be read."""
    try:
        return set(Diarization.from_dict(load_json(path)).speakers)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def active_diarization_file(episode_dir: Path, labels: Collection[str] | None = None) -> Path | None:
    """The diarization file the episode's speakers were built from, whose speakers cover ``labels`` when given.

    The newest ``voice.*.json`` names it (``"diarization"``, written by ``stt.worker``): that follows ``regroup_turns``
    and ``--refine-speakers none`` even with an older ``.refined.`` file left on disk. Without such a record: the
    refined files, then the raw ones, newest first."""
    wanted = {str(x) for x in labels} if labels else set()

    def covers(path: Path) -> bool:
        speakers = _diarization_speakers(path)
        return speakers is not None and wanted <= speakers

    def newest_first(paths: Any) -> list[Path]:
        found = []
        for path in paths:
            try:
                found.append((path.stat().st_mtime, path))
            except OSError:
                continue
        return [p for _, p in sorted(found, key=lambda x: (-x[0], x[1].name))]

    for voice in newest_first(episode_dir.glob("voice.*.json")):
        try:
            name = load_json(voice).get("diarization")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(name, str) and name and Path(name).name == name:
            path = episode_dir / name
            if path.is_file() and covers(path):
                return path
    refined = newest_first(episode_dir.glob("diarization.*.refined.*.json"))
    raw = newest_first(p for p in episode_dir.glob("diarization.*.json") if ".refined." not in p.name)
    for path in refined + raw:
        if covers(path):
            return path
    return None


def find_diarization(folder: Path, cards: list[dict[str, Any]]) -> Diarization | None:
    """The diarization the first pass used (``active_diarization_file``), whose speakers cover the cards' labels."""
    labels = {str(c["diarizer_label"]) for c in cards
              if c.get("cues") and not str(c["diarizer_label"]).startswith((STATE_PREFIX, OWN_STATE))}  # not clusters of a diarizer
    path = active_diarization_file(folder, labels)
    if path is None:
        return None
    try:
        return Diarization.from_dict(load_json(path))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def subtitle_hints(data: EpisodeData, *, nonpersons: Collection[str] | None = None, cast: dict[str, Any] | None = None,
                   short_repair: bool = False) -> Any:
    """What the episode's named subtitle lines say (``stt.subtitle_hints``): WordHints with ``persons``; None without.
    ``nonpersons`` / ``cast`` / ``short_repair``: see ``stt.subtitle_hints.build_hints``."""
    path = data.folder / "subs.source.en.srt"
    if not path.exists():
        return None
    try:
        from stt.subtitle_hints import build_hints

        hints, _ = build_hints(path, data.words, data.offset, nonpersons=nonpersons, cast=cast, short_repair=short_repair)
    except Exception as error:  # noqa: BLE001 - subtitles are a bonus
        log.warning("[%s] subtitle hints failed: %s", data.folder.name, error)
        return None
    return hints if hints.persons or hints.turns else None


def episode_hints(data: EpisodeData, voices: SeasonVoices) -> Any:
    """``subtitle_hints`` with the season's options; labels of no person are left out of ``persons`` either way."""
    options: dict[str, Any] = {}
    if voices.nonpersons is not None:
        options.update(nonpersons=voices.nonpersons, cast=voices.cast or None)
    if voices.short_hint_repair:
        options["short_repair"] = True
    hints = subtitle_hints(data, **options) if options else subtitle_hints(data)
    if hints is not None and voices.nonpersons is not None:
        hints.persons = {label: idx for label, idx in hints.persons.items() if not voices.nobody(label)}
    return hints


def episode_manual_cards(folder: Path) -> dict[str, str]:
    """Speaker id -> manually overridden clean name from one episode's ``speakers.override.json``."""
    path = folder / "speakers.override.json"
    try:
        overrides = load_json(path) if path.exists() else {}
    except (OSError, ValueError):
        return {}
    if not isinstance(overrides, dict):
        return {}
    return {str(sid): clean_name(str(override["name"])) for sid, override in overrides.items()
            if isinstance(override, dict) and override.get("name")}


def _is_manual_card(card: dict[str, Any], manual_cards: dict[str, str]) -> bool:
    """Whether this specific speaker card was explicitly named by a human override in its own episode."""
    name = card.get("name")
    if not name:
        return False
    if card.get("name_source") == "manual":
        return True
    sid = str(card.get("id") or "")
    return bool(sid and manual_cards.get(sid) == clean_name(str(name)))


def manual_names(folders: Collection[Path]) -> frozenset[str]:
    """All manually overridden names across ``folders`` (used to keep manually authorized prototypes in states)."""
    return frozenset(name for folder in folders for name in episode_manual_cards(folder).values())


def guard_cards(episode: EpisodeData, voices: SeasonVoices) -> list[str]:
    """Cards of ``episode`` named after a tribe or a group (``SeasonVoices.nobody``) count as unnamed from here on (in
    memory; the first-pass files stay): their words give no season voice and their cards no person state. Only the
    specific card explicitly named by ``speakers.override.json`` (or ``name_source == "manual"``) in this episode is
    kept; automatic cards with the same name in this or other episodes are still rejected. Returns the names taken."""
    taken = []
    manual_cards = episode_manual_cards(episode.folder) if voices.nonpersons is not None else {}
    for card in episode.cards:
        if card.get("name") and voices.nobody(card["name"]) and not _is_manual_card(card, manual_cards):
            taken.append(str(card["name"]))
            card.update(name=None, name_source=None, rejected_name=card["name"])
            spelling = russian_names(episode.folder).get(str(card["rejected_name"]).lower())
            if card.get("label_ru") and card["label_ru"] == spelling:  # the name's own spelling, not a description
                card["label_ru"] = None
    if taken:
        log.info("[%s] season voices: not persons (tribes, groups): %s", episode.folder.name, ", ".join(sorted(set(taken))))
    return taken


# ---------------------------------------------------------------- build
def fingerprint(folders: list[Path], model: str, min_words: int, cast: dict[str, Any] | None = None,
                source: str = "all", nonpersons: Collection[str] | None = None, short_repair: bool = False,
                merge_identities: bool = True) -> str:
    """What the voices depend on: the first-pass files, the word embeddings and the subtitles of every episode, the
    season's cast (it turns subtitle labels into people) and, when used, the non-person guard and the short-line repair
    (their defaults leave the fingerprint as it was)."""
    from stt.refine_speakers import model_cache_key

    digest = hashlib.sha256(f"{SCHEMA}|{model_cache_key(model)}|{min_words}{'' if source == 'all' else '|' + source}".encode())
    digest.update(json.dumps(cast or {}, sort_keys=True, ensure_ascii=False).encode())
    if nonpersons is not None:
        digest.update(("|nonpersons:" + json.dumps(sorted(nonpersons), ensure_ascii=False)).encode())
        per_ep_manual = [[folder.name, sorted(episode_manual_cards(folder).items())] for folder in sorted(folders)]
        digest.update(("|manual:" + json.dumps(per_ep_manual, ensure_ascii=False)).encode())
    if short_repair:
        digest.update(b"|short_hint_repair")
    if not merge_identities:
        digest.update(b"|no_merge_identities")
    for folder in sorted(folders):
        sources, _ = first_pass_files(folder)
        parts = [sources["words"], sources["speakers"], embedding_path(folder, model), folder / "subs.source.en.srt",
                 folder / "ocr.json", folder / "onscreen.json"]
        digest.update(folder.name.encode())
        for path in parts:
            digest.update((_sha(path) if path.exists() else "-").encode())
    return digest.hexdigest()


def card_words(episode: EpisodeData, voices: SeasonVoices) -> dict[str, list[int]]:
    """Person -> the words spoken while a name card of that person was on screen (``ocr.json``): an interview card shows
    the person talking. The cards of title rolls and of tribes, days and places are left out (``stt.assemble``); a card
    counts only when the season's cast says whose it is ("SUSAN" -> Susan Hawk), so this needs the cast."""
    from stt.assemble import all_cards, place_card, title_roll_cards
    from stt.onscreen import _tribe_words

    path, screen = episode.folder / "ocr.json", episode.folder / "onscreen.json"
    if not voices.cast or not path.exists():
        return {}
    try:
        items = load_json(screen) if screen.exists() else []
        cards = all_cards(load_json(path), items if isinstance(items, list) else [], episode.offset)
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return {}
    cards = [c for c in cards if c.get("kind") == "name_card" and c.get("text")]
    roll = title_roll_cards(cards, episode.words)
    tribes = _tribe_words([{"text": f"{c.get('text') or ''} {c.get('descriptor') or ''}"} for c in cards])
    middles = [(w.start + w.end) / 2 for w in episode.words]
    out: dict[str, list[int]] = defaultdict(list)
    for k, card in enumerate(cards):
        if k in roll or place_card(card, tribes):
            continue
        text = str(card["text"])
        if voices.nobody(text) or voices.nobody(text.split()[0]):  # "KALO": a tribe's card, nobody talking
            continue
        member = voices.own_member(text) or voices.own_member(text.split()[0])
        if member is None:
            continue
        key = voices.person_of(member["name"]) or clean_name(member["name"])
        out[key] += [i for i, m in enumerate(middles) if card["start"] <= m <= card["end"]
                     and episode.words[i].source != "ocr"]
    return {key: sorted(set(idx)) for key, idx in out.items() if idx}


def build_voices(folders: list[Path], model: str = "resnet293", min_words: int = MIN_WORDS,
                 aliases: dict[str, str] | None = None, cast: dict[str, Any] | None = None, source: str = "all", *,
                 nonpersons: Collection[str] | None = None, short_hint_repair: bool = False,
                 merge_identities: bool = True) -> SeasonVoices:
    """The season's people from the named speakers (and named subtitle lines) of the episodes with a first pass.
    ``source`` "clean": a person with ``min_words`` words under their name cards and on their named subtitle lines gets a
    voice of those words only, not of the whole clusters named after them (S02E05: a 151-cue cluster of several people
    named Kimmi after one card made her voice an average of them all); "all": every word under the person's name.
    ``nonpersons``: tribes and groups are nobody (``SeasonVoices.nobody``); ``short_hint_repair``: subtitle hints with
    ``stt.subtitle_hints.repair_short_lines``."""
    guard = frozenset(nonpersons) if nonpersons is not None else None
    manual = manual_names(folders) if guard is not None else frozenset()
    keys = SeasonVoices([], np.zeros((0, 0)), [], model, cast=cast or {}, nonpersons=guard, manual=manual,
                        short_hint_repair=short_hint_repair, merge_identities=merge_identities)
    episodes = [e for e in (load_episode(f, model) for f in folders) if e is not None]
    for episode in episodes:
        guard_cards(episode, keys)
    totals: Counter[str] = Counter()
    for episode in episodes:
        for name, n in Counter(n for n, w in zip(episode.word_keys(), episode.words) if n and w.source != "ocr").items():
            totals[name] += n
    key_of = group_names(dict(totals), cast, merge_identities)
    keys = SeasonVoices(sorted(set(key_of.values())), np.zeros((0, 0)), [], model, aliases=dict(aliases or {}),
                        cast=cast or {}, nonpersons=guard, manual=manual, short_hint_repair=short_hint_repair,
                        merge_identities=merge_identities)
    sums: dict[str, np.ndarray] = {}
    counts: Counter[str] = Counter()
    card_sums: dict[str, np.ndarray] = {}  # words under name cards: a voice only for people with too few words otherwise
    card_counts: Counter[str] = Counter()
    label_sums: dict[str, np.ndarray] = {}  # words of named subtitle lines (for ``source`` "clean")
    label_counts: Counter[str] = Counter()
    cards: dict[str, tuple[int, dict[str, Any]]] = {}
    person_ids: dict[str, str] = {}  # person key -> the first permanent id (stt.voice_bank) a card of theirs carries
    from stt.speakers import _is_mixed, normalize_mixed_with
    from stt.voice_bank import person_key

    for episode in episodes:
        person: dict[int, str] = {}
        # a card the naming itself calls mixed ("contestant; mixed-speaker cluster", S02E05: 151 cues of several people
        # named Kimmi) keeps its name but gives the person's voice no words: they would pull other people's words to it
        # a card with ``mixed_with`` (another person's voice inside) gives no words either: it would blur the centroid
        mixed = {c["id"] for c in episode.cards if _is_mixed(c) or normalize_mixed_with(c.get("mixed_with"))}
        for i, (name, word, raw) in enumerate(zip(episode.word_keys(), episode.words, episode.raw_words)):
            if name and word.source != "ocr" and raw.get("speaker") not in mixed:
                person[i] = key_of[name]
        hints = episode_hints(episode, keys)
        labelled: dict[int, str] = {}
        for label, idx in (hints.persons.items() if hints else ()):
            key = keys.by_first_name(label)
            if key is None:  # a person only the subtitles name ("DIRK:" on S01E01): a voice of their own when the cast
                member = keys.own_member(label)  # says who it is (labels like "MAN" or "BOTH" are nobody's)
                key = clean_name(member["name"]) if member else None
            if key is None:
                continue
            for i in idx:
                if episode.words[i].source != "ocr":
                    person[i] = labelled[i] = key  # a named subtitle line beats the speaker's name
        for key, idx in _group(person).items():
            sums[key] = sums.get(key, 0.0) + episode.emb[idx].sum(axis=0)
            counts[key] += len(idx)
        for key, idx in card_words(episode, keys).items():
            card_sums[key] = card_sums.get(key, 0.0) + episode.emb[idx].sum(axis=0)
            card_counts[key] += len(idx)
        for key, idx in _group(labelled).items():
            label_sums[key] = label_sums.get(key, 0.0) + episode.emb[idx].sum(axis=0)
            label_counts[key] += len(idx)
        for card in episode.cards:
            key = key_of.get(_season_card_key(card) or "")
            if key and card.get("person_id"):
                person_ids.setdefault(key, card["person_id"])
            weight = (card.get("words") or 0) - (10 ** 9 if card["id"] in mixed else 0)  # a clean card first
            if key and weight > cards.get(key, (-(10 ** 10), {}))[0]:
                cards[key] = (weight, card)
    # People the names and subtitles give too few words (S01E01: Susan's interview fell into a mixed cluster) get a voice
    # from the words under their name cards; the Viterbi pass then decides which words are theirs.
    for key in sorted(set(card_counts) | set(label_counts)):
        if card_counts[key] and counts[key] < min_words <= counts[key] + card_counts[key]:
            sums[key] = sums.get(key, 0.0) + card_sums[key]
            counts[key] += card_counts[key]
            log.info("season voices: %s from name cards (%d words)", key, card_counts[key])
        elif source == "clean" and card_counts[key] + label_counts[key] >= min_words:
            sums[key] = card_sums.get(key, 0.0) + label_sums.get(key, 0.0)
            counts[key] = card_counts[key] + label_counts[key]
            log.info("season voices: %s from name cards and named lines only (%d words)", key, counts[key])
    kept = sorted((k for k in counts if counts[k] >= min_words and (not keys.nobody(k) or k in manual)),
                  key=lambda k: (-counts[k], k))
    vectors = np.stack([sums[k] / (np.linalg.norm(sums[k]) + 1e-9) for k in kept]) if kept else np.zeros((0, 0))
    log.info("season voices: %d people from %d episodes (%d with fewer than %d words left out)", len(kept), len(episodes),
             len(counts) - len(kept), min_words)
    season_cards = {k: {f: v for f, v in cards[k][1].items() if f != "voice_bank"} for k in kept if k in cards}
    for key, card in season_cards.items():  # the largest card may come from a run before the person table
        if not card.get("person_id") and key in person_ids:
            card["person_id"] = person_ids[key]
    return SeasonVoices(kept, vectors, [counts[k] for k in kept], model, [e.folder.name for e in episodes],
                        fingerprint(folders, model, min_words, cast, source, guard, short_hint_repair,
                                    merge_identities),
                        season_cards, aliases=dict(aliases or {}), cast=cast or {}, nonpersons=guard, manual=manual,
                        short_hint_repair=short_hint_repair, merge_identities=merge_identities)


def load_cast(voices_path: Path | None) -> dict[str, Any]:
    """The season's cast (``<season>.cast.json`` beside the voices); empty without one."""
    if voices_path is None:
        return {}
    path = voices_path.with_name(voices_path.name.replace(".season_voices.npz", ".cast.json"))
    if not path.exists():
        return {}
    try:
        cast = load_json(path)
    except (OSError, ValueError):
        return {}
    return cast if isinstance(cast, dict) and isinstance(cast.get("cast"), list) else {}


def cast_aliases(voices_path: Path | None) -> dict[str, str]:
    """Lower-case alias -> full name from the season's cast list (``<season>.cast.json`` beside the voices)."""
    cast = load_cast(voices_path).get("cast") or []
    return {str(a).lower(): str(p["name"]) for p in cast if p.get("name") for a in p.get("aliases") or []}


def _group(person: dict[int, str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = defaultdict(list)
    for i, key in person.items():
        out[key].append(i)
    return out


def ensure_voices(folders: list[Path], path: Path | None, model: str, min_words: int, *, save: bool = True,
                  source: str = "all", nonperson_guard: Any = None, short_hint_repair: bool = False,
                  merge_identities: bool = True) -> SeasonVoices:
    """The saved season voices when they were made from exactly these inputs, else built (and saved to ``path``).
    ``nonperson_guard``: ``stt.tribes.NonpersonGuard`` (None: no guard)."""
    aliases, cast = cast_aliases(path), load_cast(path)
    nonpersons = nonperson_guard.names(cast) if nonperson_guard is not None else None
    wanted = fingerprint(folders, model, min_words, cast, source, nonpersons, short_hint_repair, merge_identities)
    if path is not None and path.exists():
        saved = SeasonVoices.load(path)
        if saved is not None and saved.fingerprint == wanted and saved.model == model:
            log.info("season voices: %s is up to date (%d people)", path.name, len(saved))
            saved.aliases, saved.cast, saved.short_hint_repair = aliases, cast, short_hint_repair
            saved.nonpersons = nonpersons
            saved.manual = manual_names(folders) if nonpersons is not None else frozenset()
            saved.merge_identities = merge_identities
            return saved
    voices = build_voices(folders, model, min_words, aliases, cast, source, nonpersons=nonpersons,
                          short_hint_repair=short_hint_repair, merge_identities=merge_identities)
    voices.aliases, voices.cast = aliases, cast
    if save and path is not None:
        voices.save(path)
        log.info("season voices saved to %s", path)
    return voices


# ---------------------------------------------------------------- apply
def _weighted_embedding(cards: list[dict[str, Any]]) -> list[float] | None:
    """Mean of the cards' voice prints (by words), scaled like the largest card's print."""
    prints = [(max(c.get("words") or 0, 1), np.asarray(c["embedding"], dtype=np.float64)) for c in cards if c.get("embedding")]
    if not prints:
        return None
    units = [(w, p / (np.linalg.norm(p) + 1e-9)) for w, p in prints]
    mean = sum(w * u for w, u in units) / sum(w for w, _ in units)
    scale = float(np.linalg.norm(max(prints, key=lambda wp: wp[0])[1]))
    return [float(x) for x in mean / (np.linalg.norm(mean) + 1e-9) * scale]


def russian_names(folder: Path) -> dict[str, str]:
    """Lower-case English name -> Russian spelling from the episode's glossary (``stt.speakers.russian_names``)."""
    from stt.speakers import russian_names as names

    return names(folder)


def _cast_gender(voices: SeasonVoices, name: str) -> str | None:
    """The cast's gender of a person named only by the subtitles (None when the cast does not say, or for an identity)."""
    if is_identity(name):
        return None
    member = voices.own_member(name)
    gender = member.get("gender") if member else None
    return gender if gender in ("male", "female") else None


def _retire_mixed_with(card: dict[str, Any], *, keep: bool) -> None:
    """Keep ``mixed_with`` (``keep``) or move it to ``mixed_with_previous`` when the card's words changed."""
    if keep:
        return
    if card.get("mixed_with"):
        card["mixed_with_previous"] = card.pop("mixed_with")
    else:
        card.pop("mixed_with", None)


def _card_for(label: str, ids: dict[str, str], cues: list[Cue], old: EpisodeData, voices: SeasonVoices,
              labels_of: dict[str, list[str]], card_person: dict[str, str | None],
              own_labels: dict[str, list[str]] | None = None, *,
              words_unchanged: bool | None = None, residual: bool = False) -> dict[str, Any]:
    """The speaker card of a new speaker (a person "V:<name>" or an unnamed cluster).

    ``mixed_with`` (the naming's note of other voices in the old cluster) stays only while the card holds the same
    words; otherwise it describes words the card may no longer have and moves to ``mixed_with_previous``.
    ``residual``: the label is a dissolved cluster that kept only words unlike every known person
    (``residual_states``); the card says so in ``dissolved_residual``."""
    own = [c for c in cues if c.speaker == label]
    person = label[len(STATE_PREFIX):] if label.startswith(STATE_PREFIX) else None
    if person is not None:
        mine = [c for c in old.cards if card_person[c["id"]] == person]
        base = max(mine, key=lambda c: c.get("words") or 0) if mine else voices.cards.get(person, {"gender": "unknown"})
        card = copy.deepcopy(base)
        identity = is_identity(person)
        card.update({"name": None if identity else person, "diarizer_label": label,
                     "diarizer_labels": labels_of.get(person, []), "season_voice": True})
        if identity:  # a voice without a name: the id is its only key
            card.update(identity=person, label_ru=None, name_source=None)
        if not card.get("person_id"):  # the permanent person (stt.voice_bank) survives the renumbering
            pid = next((c["person_id"] for c in mine if c.get("person_id")), None) \
                or (voices.cards.get(person) or {}).get("person_id")
            if pid:
                card["person_id"] = pid
        if not identity and not mine and person not in voices.cards:  # named only by subtitles or name cards: no speaker card in the season
            gender = _cast_gender(voices, person)
            if gender and card.get("gender") not in ("male", "female"):
                card.update(gender=gender, gender_source="cast")
            card.update(name_source="season_voices", label_ru=russian_names(old.folder).get(person.lower()),
                        name_evidence="a season voice from named subtitle lines or name cards")
        card["on_screen"] = list(dict.fromkeys(s for c in mine for s in c.get("on_screen") or [])) or card.get("on_screen", [])
        embedding = _weighted_embedding(mine)
        if embedding is not None:
            card["embedding"] = embedding
        # the print stays (older readers expect one), but it is of other words when the person's words changed:
        # ``stt.voice_bank.refresh_episode`` computes it again from this card's own lines
        same_words = (words_unchanged if words_unchanged is not None else
                      len(mine) == 1 and len(own) == (mine[0].get("cues") or 0)
                      and sum(len(c.words) for c in own) == (mine[0].get("words") or 0))
        if same_words:
            card.pop("embedding_stale", None)
        else:
            card["embedding_stale"] = True
        _retire_mixed_with(card, keep=bool(same_words))
    else:
        wanted = [label, *((own_labels or {}).get(label[len(OWN_STATE):], []) if label.startswith(OWN_STATE) else [])]
        base = next((c for c in old.cards if c.get("diarizer_label") in wanted), None)
        card = copy.deepcopy(base) if base else {"name": None, "gender": "unknown", "gender_source": None, "on_screen": []}
        card.update({"diarizer_label": label, "diarizer_labels": [label]})
        if label.startswith(OWN_STATE):  # a person only the subtitles name (the name is the cast's spelling when known)
            if not card.get("name"):
                name = label[len(OWN_STATE):]
                card.update(name=name, name_source="subtitles", label_ru=russian_names(old.folder).get(name.lower()),
                            name_evidence="the subtitles name this voice: " + ", ".join(
                                x[len(OWN_STATE):] for x in wanted[1:] or wanted))
            gender = _cast_gender(voices, label[len(OWN_STATE):])
            if gender and card.get("gender") not in ("male", "female"):
                card.update(gender=gender, gender_source="cast")
        if words_unchanged is False and card.get("embedding"):
            card["embedding_stale"] = True
        elif words_unchanged is True:
            card.pop("embedding_stale", None)
        _retire_mixed_with(card, keep=words_unchanged is not False and not residual)
        if residual:
            card["dissolved_residual"] = True
        else:
            card.pop("dissolved_residual", None)
    card.update({
        "id": ids[label], "same_as": None, "cues": len(own), "words": sum(len(c.words) for c in own),
        "first_seen": round(own[0].start + old.offset, 3) if own else None, "sample": own[0].text[:120] if own else None,
    })
    return card


def _tribe_bias(old: EpisodeData, voices: SeasonVoices, prior: float) -> dict[str, np.ndarray]:
    """State -> per-word score change of the season's people at the camps of other tribes (``stt.tribes``)."""
    if prior <= 0 or not voices.cast or not (old.folder / "ocr.json").exists():
        return {}
    from stt.tribes import tribe_penalties

    try:
        cards = list(load_json(old.folder / "ocr.json").get("cards") or [])
    except (OSError, ValueError, AttributeError):
        return {}
    members = {voices.person_of(str(p.get("name"))): str(p.get("name")) for p in voices.cast.get("cast") or [] if p.get("name")}
    people = {members[name]: name for name in voices.names if name in members}  # cast name -> season person
    changes = tribe_penalties(old.words, cards, voices.cast, list(people), prior)
    if changes:
        log.info("[%s] tribe camps: %d people less likely at other tribes' camps", old.folder.name, len(changes))
    return {STATE_PREFIX + people[name]: vec for name, vec in changes.items()}


GENDER_PENALTY = 0.25  # score penalty for moving a confident non-mixed cluster's words to the opposite gender
GENDER_CONF_MIN = 0.92


def _gender_bias(
    old: EpisodeData,
    own: list[str | None],
    states: dict[str, np.ndarray],
    state_gender: dict[str, str | None],
    penalty: float = GENDER_PENALTY,
) -> dict[str, np.ndarray]:
    """Penalize cross-gender Viterbi moves away from confident non-mixed clusters (speaker/loudspeaker protection)."""
    if penalty <= 0 or not own or not states:
        return {}
    from stt.speakers import _is_mixed, normalize_mixed_with

    card_by_lbl: dict[str, dict[str, Any]] = {}
    for card in old.cards:
        lbl = str(card.get("diarizer_label"))
        if lbl not in card_by_lbl or (card.get("words") or 0) > (card_by_lbl[lbl].get("words") or 0):
            card_by_lbl[lbl] = card
    src_gender = {
        lbl: str(card["gender"])
        for lbl, card in card_by_lbl.items()
        if card.get("gender") in ("male", "female")
        and float(card.get("gender_conf") or 0.0) >= GENDER_CONF_MIN
        and not _is_mixed(card)
        and not normalize_mixed_with(card.get("mixed_with"))  # the other voice inside may be of the other gender
    }
    if not src_gender:
        return {}
    word_g = [src_gender.get(str(lbl)) if lbl is not None else None for lbl in own]
    out: dict[str, np.ndarray] = {}
    for st in states:
        tg = state_gender.get(st)
        if not tg:
            continue
        arr = np.array([-penalty if (wg is not None and wg != tg) else 0.0 for wg in word_g], dtype=np.float32)
        if np.any(arr):
            out[st] = arr
    return out


def _merge_bias(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if not b:
        return a
    out = {k: v.copy() for k, v in a.items()}
    for k, v in b.items():
        out[k] = out[k] + v if k in out else v
    return out


def _overlap_s(a: tuple[float, float], b: tuple[float, float]) -> float:
    return min(a[1], b[1]) - max(a[0], b[0])


def _line_genders(records: list[dict[str, Any]], old_records: list[dict[str, Any]], cards: list[dict[str, Any]]) -> None:
    """Cues of a speaker whose gender stays unknown keep the gender ``stt.line_gender`` heard for the old cue there
    (it needs the GPU; the lines are the same audio)."""
    unknown = {c["id"] for c in cards if c.get("gender") not in ("male", "female")}
    heard = [(r["start"], r["end"], r["gender"]) for r in old_records if r.get("gender") in ("male", "female")]
    for record in records:
        if record.get("speaker") not in unknown:
            continue
        best = max(heard, key=lambda h: _overlap_s((record["start"], record["end"]), (h[0], h[1])), default=None)
        if best and _overlap_s((record["start"], record["end"]), (best[0], best[1])) > 0.5 * record["duration"]:
            record["gender"] = best[2]


@dataclass
class Result:
    status: str  # applied | unchanged | skipped
    reason: str = ""
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return self.status == "applied"


def _tally(states: list[str | None], words: list[Word]) -> dict[str, int]:
    count: Counter[str] = Counter(s for s, w in zip(states, words) if s is not None)
    return {(s[len(STATE_PREFIX):] if s.startswith(STATE_PREFIX) else f"cluster {s}"): n for s, n in count.most_common()}


GUESTS = ("everywhere", "home")  # ``season_voices.guests``: where a person who is not core is a candidate
_CORE_ROLE = re.compile(r"\b(contestant|host)\b", re.IGNORECASE)


def core_role_pattern(roles: tuple[str, ...] | list[str] | None) -> re.Pattern[str]:
    """Regex of the role words that make a cast member core (``show.core_roles``); None: contestant or host."""
    if not roles:
        return _CORE_ROLE
    return re.compile(r"\b(" + "|".join(re.escape(r) for r in roles) + r")s?\b", re.IGNORECASE)


def core_people(voices: SeasonVoices) -> set[str] | None:
    """The season's people who are candidates in every episode: the cast members whose role names a contestant or a host
    (every cast member when no member has a role). None when the season has no cast (no rule). A person the cast does not
    list, and a cast member with another role (a guest, a loved one), is not core; a voice identity is always kept."""
    from stt.cast import find_member

    members = [m for m in voices.cast.get("cast") or [] if m.get("name")] if voices.cast else []
    if not members:
        return None
    roleless = not any(str(m.get("role") or "").strip() for m in members)
    pattern = core_role_pattern(voices.core_roles)
    core: set[str] = set()
    for person in voices.names:
        if is_identity(person):
            core.add(person)
            continue
        member = find_member(person, voices.cast)
        if member is not None and (roleless or pattern.search(str(member.get("role") or ""))):
            core.add(person)
    return core


def dropped_candidates(voices: SeasonVoices, evidence: set[str]) -> list[str]:
    """The season's people who are no candidates in an episode: not core and without ``evidence`` there (a first-pass
    card, an on-screen name card or a subtitle label of theirs)."""
    core = core_people(voices)
    if core is None:
        return []
    return [name for name in voices.names if name not in core and name not in evidence]


def residual_states(emb: np.ndarray, own: list[str | None], sources: list[str | None], gone: Collection[str],
                    known: list[np.ndarray], reject: float = DISSOLVE_REJECT_COS,
                    min_words: int = DISSOLVE_MIN_WORDS) -> dict[str, tuple[np.ndarray, int]]:
    """``{label: (unit vector, words)}`` of the dissolved clusters (``gone``) that hold a stranger: at least
    ``min_words`` of their words (on-screen captions and empty or broken embeddings aside) are less similar than
    ``reject`` to every ``known`` person, and the mean of those words is too. Single 1-second word windows are noisy
    (Survivor S51: a known person's words have a median cosine of ~0.40 to their own voice, while the mean of 5+ such
    words reaches ~0.80), so only the centroid tells a stranger (< ``reject``) from a known person's weak words. The
    vector is the mean of the unit-normed rejected words, so the other words of the cluster still go to known people.
    Nothing with ``reject <= 0``, no known people or no dissolved cluster."""
    if reject <= 0 or not gone or not known or len(emb) == 0:
        return {}
    matrix = np.stack([np.asarray(v, dtype=np.float64) for v in known])
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    usable_known = np.isfinite(norms[:, 0]) & (norms[:, 0] > 1e-9)
    if not usable_known.any():
        return {}
    matrix = matrix[usable_known] / norms[usable_known]
    out: dict[str, tuple[np.ndarray, int]] = {}
    for label in sorted(gone):
        idx = [i for i, lbl in enumerate(own) if lbl == label and sources[i] != "ocr"]
        if len(idx) < min_words:
            continue
        words = np.asarray(emb[idx], dtype=np.float64)
        with np.errstate(invalid="ignore", over="ignore"):
            word_norms = np.linalg.norm(words, axis=1)
        good = np.isfinite(word_norms) & (word_norms > 1e-9) & np.all(np.isfinite(words), axis=1)
        if int(good.sum()) < min_words:
            continue
        idx = [i for i, ok in zip(idx, good) if ok]
        words = words[good] / word_norms[good][:, None]
        best = (words @ matrix.T).max(axis=1)
        rejected = best < reject
        if int(rejected.sum()) < min_words:
            continue
        total = words[rejected].mean(axis=0)
        norm = float(np.linalg.norm(total))
        if not math.isfinite(norm) or norm <= 1e-9:
            continue
        residual_vec = total / norm
        if float((residual_vec @ matrix.T).max()) >= reject:  # the weak words still average to a known person
            continue
        out[label] = (residual_vec, int(rejected.sum()))
    return out


def _local_card_for_label(label: str, cards: Sequence[dict[str, Any]], states: Mapping[str, Any],
                          cast: dict[str, Any] | None = None) -> str | None:
    """Unique non-mixed first-pass card in ``states`` matching subtitle ``label`` when the person is not yet in
    ``SeasonVoices`` (e.g. an episodic or first-appearance speaker like Joe in TAR S01E02)."""
    from stt.cast import find_member, member_for_label
    from stt.speakers import _is_mixed
    from stt.subtitles import HOST, HOST_LABELS

    eligible = [c for c in cards if str(c.get("name") or "").strip() and not _is_mixed(c)
                and str(c.get("diarizer_label")) in states]
    if not eligible:
        return None
    member = member_for_label(label, cast) if cast else None
    if member is not None:
        assert cast is not None
        matched = [str(c["diarizer_label"]) for c in eligible
                   if (cm := find_member(str(c["name"]), cast)) is not None and cm["name"] == member["name"]]
        return matched[0] if len(matched) == 1 else None
    if label == HOST:
        matched = [str(c["diarizer_label"]) for c in eligible
                   if str(c["name"]).upper() in HOST_LABELS or str(c["name"]).upper().split()[0] in HOST_LABELS]
        return matched[0] if len(matched) == 1 else None
    wanted = label.strip().casefold()
    if not wanted:
        return None
    first = wanted.split()[0]
    matched = [str(c["diarizer_label"]) for c in eligible
               if str(c["name"]).strip().casefold() == wanted
               or str(c["name"]).strip().casefold().split()[0] == first]
    if not matched:
        matched = [str(c["diarizer_label"]) for c in eligible if wanted in str(c["name"]).casefold().split()]
    return matched[0] if len(matched) == 1 else None


def apply_episode(folder: Path, voices: SeasonVoices, *, model: str = "resnet293", dry_run: bool = False,
                  options: CueOptions | None = None, caption_bonus: float = TURN_BONUS, tribe_prior: float = 0.0,
                  dissolve: str = "none", guests: str = "everywhere",
                  dissolve_reject: float = DISSOLVE_REJECT_COS) -> Result:
    """Assign the words of one episode again over the season's people and rewrite its transcript (see the module doc).
    ``caption_bonus``: the reward of a switch at a ">>" caption mark (a diarizer change gets ``TURN_BONUS``).
    ``tribe_prior``: how much less likely a person is at the camp of a tribe they were never in (``stt.tribes``; 0: off).
    ``dissolve``: unnamed clusters that are no state of their own, so their words go to the season's people: "mixed" (the
    ones the naming calls a mix of voices), "unnamed" (all of them) or "none".
    ``guests``: "home": a person who is not core (``core_people``) is a candidate only in the episodes with first-pass
    evidence of them (a card, a name card on screen, a subtitle label); "everywhere": every person in every episode.
    ``dissolve_reject``: a dissolved cluster whose words include at least ``DISSOLVE_MIN_WORDS`` words less similar
    than this to every known person keeps a residual state (the mean of those words) under its label, so a stranger's
    words are not forced onto a known person; 0 dissolves such clusters whole."""
    from stt.speakers import update_records
    from stt.transcribe import assemble_cues, write_transcript

    options = options or CueOptions()
    if not len(voices):
        return Result("skipped", "no named people in the season")
    old = load_episode(folder, model)
    if old is None:
        return Result("skipped", "no first pass (words, speakers, word embeddings)")
    rejected = guard_cards(old, voices)
    diarization = find_diarization(folder, old.cards)
    if diarization is None:
        return Result("skipped", "no diarization that matches the speaker cards")
    n = len(old.words)
    if n == 0:
        return Result("skipped", "no words")

    # the first pass's state of every word: a person with a voice in the season, else the diarizer cluster
    card_person = {c["id"]: voices.person_of(c.get("name")) or voices.person_of(c.get("identity")) for c in old.cards}
    state_of_card: dict[str, str] = {}
    for c in old.cards:
        person = card_person[c["id"]]
        state_of_card[c["id"]] = STATE_PREFIX + person if person else str(c["diarizer_label"])
    labels_of: dict[str, list[str]] = defaultdict(list)
    named_clusters: set[str] = set()
    for card in old.cards:
        person = card_person[card["id"]]
        if person and card.get("cues"):
            named_clusters.add(str(card["diarizer_label"]))
            labels_of[person].append(str(card["diarizer_label"]))
    old_state: list[str | None] = [state_of_card.get(raw.get("speaker")) for raw in old.raw_words]

    own = [w.speaker for w in assign_speakers(old.words, diarization, options)]
    clusters = _centroids(old.words, own, old.emb, RelabelParams())
    states: dict[str, np.ndarray] = {STATE_PREFIX + name: voices.vectors[j] for j, name in enumerate(voices.names)
                                     if not voices.nobody(name) or name in voices.manual}  # voices built without the guard may hold a tribe
    from stt.speakers import _is_mixed

    gone = {str(c["diarizer_label"]) for c in old.cards if not card_person[c["id"]] and not c.get("name")
            and (dissolve == "unnamed" or (dissolve == "mixed" and _is_mixed(c)))}
    states.update({label: vec for label, vec in clusters.items() if label not in named_clusters and label not in gone})
    fixed: dict[int, str] = {}
    hints = episode_hints(old, voices)
    dropped: list[str] = []
    if guests == "home":
        evidence = {p for c in old.cards if c.get("cues") and (p := card_person[c["id"]])} | set(card_words(old, voices))
        evidence |= {who for label in (hints.persons if hints else ()) if (who := voices.by_first_name(label))}
        dropped = dropped_candidates(voices, evidence)
        for name in dropped:
            states.pop(STATE_PREFIX + name, None)
        if dropped:
            log.info("[%s] season voices: %d people are no candidates here (no card, name card or subtitle label): %s",
                     folder.name, len(dropped), ", ".join(dropped))
    own_lines: dict[str, list[int]] = defaultdict(list)  # a name only the subtitles give -> its words
    own_labels: dict[str, list[str]] = defaultdict(list)  # ... and the first pass's "P:<LABEL>" cards of it
    own_in_cast: set[str] = set()
    for label, idx in (hints.persons.items() if hints else ()):
        who = voices.by_first_name(label)
        usable = [i for i in idx if old.words[i].source != "ocr"]
        if not usable:
            continue
        if who is not None:
            fixed.update({i: STATE_PREFIX + who for i in usable})
        elif (local := _local_card_for_label(label, old.cards, states, voices.cast)) is not None:
            fixed.update({i: local for i in usable})
        else:  # spellings of one person ("SUE", "SUSAN") share the state, named by the cast when it knows them
            member = voices.own_member(label)
            name = member["name"] if member else label.title()
            own_lines[name] += usable
            own_labels[name].append(OWN_STATE + label)
            if member is not None:
                own_in_cast.add(name)
    for name, usable in own_lines.items():
        if len(usable) >= WordHints.min_words:  # the subtitles name someone the first pass never did: they keep their lines
            total = old.emb[usable].sum(axis=0)
            states[OWN_STATE + name] = total / (np.linalg.norm(total) + 1e-9)
            fixed.update({i: OWN_STATE + name for i in usable})
        elif not voices.cast or name in own_in_cast:
            # Known cast member (or uncast episode) with < min_words: pinned-only state (no centroid, steals 0 words).
            fixed.update({i: OWN_STATE + name for i in usable})
    # after the guests were dropped and the subtitle-only people added: a stranger is unlike every person still known
    residuals = residual_states(old.emb, own, [w.source for w in old.words], gone,
                                [vec for st, vec in states.items() if st.startswith((STATE_PREFIX, OWN_STATE))],
                                dissolve_reject)
    for label, (vec, count) in residuals.items():
        states[label] = vec
        log.info("[%s] season voices: dissolved cluster %s keeps %d words unlike every known person as its own voice",
                 folder.name, label, count)
    turns = {i: TURN_BONUS for i in range(1, n) if own[i] and own[i - 1] and own[i] != own[i - 1]}
    for i in (hints.turns if hints else ()):  # the ">>" marks of captions; the larger bonus where both say so
        turns[i] = max(turns.get(i, 0.0), caption_bonus)
    params = RelabelParams(switch_penalty=SWITCH_PENALTY, turn_bonus=TURN_BONUS)

    def gender_of(label: str) -> str:
        person = label[len(STATE_PREFIX):] if label.startswith(STATE_PREFIX) else None
        mine = [c for c in old.cards if person and card_person[c["id"]] == person]
        base = (max(mine, key=lambda c: c.get("words") or 0) if mine
                else voices.cards.get(person or "") or next((c for c in old.cards if c.get("diarizer_label") == label), {}))
        gender = str(base.get("gender") or "unknown")
        if gender not in ("male", "female") and label.startswith(OWN_STATE):  # the cast knows the person's gender
            gender = _cast_gender(voices, label[len(OWN_STATE):]) or gender
        if gender not in ("male", "female") and person:
            gender = _cast_gender(voices, person) or gender
        return gender

    state_g = {st: (g if (g := gender_of(st)) in ("male", "female") else None) for st in states}
    bias = _merge_bias(_tribe_bias(old, voices, tribe_prior), _gender_bias(old, own, states, state_g))
    path = _viterbi(old.words, [None] * n, old.emb, states, params, fixed=fixed, turns=turns, bias=bias)
    for i, word in enumerate(old.words):
        if word.source == "ocr":
            path[i] = old_state[i]  # on-screen captions keep the speaker they had (the viterbi pass leaves them open)
    words = [replace(w, speaker=s) for w, s in zip(old.words, path)]
    words = smooth_speakers(words, options)
    words = restore_fixed(words, fixed)  # smoothing must not undo a named line

    final = [w.speaker for w in words]
    # Exact per-word membership compared to each card's original single cluster (catches equal-count word swaps too).
    old_words_by_card: dict[str, list[int]] = defaultdict(list)
    for i, raw in enumerate(old.raw_words):
        if raw.get("speaker") is not None:
            old_words_by_card[str(raw["speaker"])].append(i)
    new_words_by_label: dict[str, list[int]] = defaultdict(list)
    for i, lbl in enumerate(final):
        if lbl is not None:
            new_words_by_label[lbl].append(i)

    def _unchanged_words(lbl: str) -> bool:
        if lbl.startswith(STATE_PREFIX):
            person = lbl[len(STATE_PREFIX):]
            mine = [c for c in old.cards if card_person[c["id"]] == person]
            return len(mine) == 1 and new_words_by_label.get(lbl, []) == old_words_by_card.get(mine[0]["id"], [])
        wanted = [lbl, *(own_labels.get(lbl[len(OWN_STATE):], []) if lbl.startswith(OWN_STATE) else [])]
        matched = [c for c in old.cards if c.get("diarizer_label") in wanted]
        return len(matched) == 1 and new_words_by_label.get(lbl, []) == old_words_by_card.get(matched[0]["id"], [])

    cues, ids, records = assemble_cues(words, diarization, options, offset=old.offset, gender_of=gender_of)
    cards = [_card_for(label, ids, cues, old, voices, labels_of, card_person, own_labels,
                       words_unchanged=_unchanged_words(label), residual=label in residuals)
             for label, _ in sorted(ids.items(), key=lambda kv: kv[1])]
    update_records(records, cards)
    _line_genders(records, old.records, cards)

    before, after = _tally(old_state, old.words), _tally(final, words)
    old_majority = _old_cue_states(cues, words, old_state)
    report = {
        "schema": SCHEMA,
        "model": model,
        "voices": {"people": len(voices), "episodes": voices.episodes, "fingerprint": voices.fingerprint},
        "words": n,
        "words_moved": sum(a != b for a, b in zip(old_state, final)),
        "cues_before": len(old.records),
        "cues_after": len(records),
        "cues_changed_speaker": sum(a != c.speaker for a, c in zip(old_majority, cues)),
        "speakers_before": len([c for c in old.cards if c.get("cues")]),
        "speakers_after": len(cards),
        "people": sum(c.get("season_voice", False) for c in cards),
        "dropped_candidates": dropped,
        **({"not_persons": sorted(set(rejected))} if rejected else {}),
        "per_person": {name: {"before": before.get(name, 0), "after": after.get(name, 0)} for name in sorted({*before, *after})},
    }
    stage_params = {"dissolve": dissolve, "dissolve_reject": float(dissolve_reject), "guests": guests,
                    "caption_bonus": float(caption_bonus), "tribe_prior": float(tribe_prior)}
    report["params"] = stage_params
    report["output"] = _output_digest(words, ids, records, cards, stage_params)
    if _same_as_current(folder, words, ids, records, cards, stage_params):
        return Result("unchanged", "the transcript is already what the stage gives", report)
    if dry_run:
        return Result("would-apply", report=report)
    result = Result("applied", report=report)
    if (folder / "corrections.json").exists():  # speakers.override.json uses first-pass ids on purpose (naming stage)
        log.warning("[%s] corrections.json refers to the line numbers of the first pass; check it", folder.name)
    if not old.original:  # the files in the folder are the first pass: keep them once
        for name in FILES:
            shutil.copy2(old.sources[name], before_path(folder, name))
    write_transcript(folder, records, words, ids, old.offset)
    save_json(folder / "speakers.json", cards)
    result.report["written"] = {n: _sha(folder / f"{n}.json") for n in FILES}
    save_json(folder / REPORT, result.report)
    return result


def _old_cue_states(cues: list[Cue], words: list[Word], old_state: list[str | None]) -> list[str | None]:
    """For each new cue, the first-pass state most of its words had."""
    out: list[str | None] = []
    position = {id(w): i for i, w in enumerate(words)}
    for cue in cues:
        votes = Counter(old_state[position[id(w)]] for w in cue.words if id(w) in position)
        out.append(votes.most_common(1)[0][0] if votes else None)
    return out


def _output_digest(words: list[Word], ids: dict[str, str], records: list[dict[str, Any]],
                   cards: list[dict[str, Any]], params: dict[str, Any] | None = None) -> str:
    """A fingerprint of what this stage writes (cues, cards, word speakers), kept in its report; ``params`` (the
    stage's settings, e.g. ``dissolve_reject``) join it so a changed setting never counts as the stage's last output."""
    speakers = [ids.get(w.speaker) if w.speaker else None for w in words]
    payload: list[Any] = [records, cards, speakers] + ([params] if params is not None else [])
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clear_output_digest(folder: Path) -> None:
    """Drop the cached ``output`` digest in ``season_voices.json`` (keeping ``written``) so a failed post-step
    (``line_gender`` / ``subtitles_first``) is retried on the next run instead of returning ``unchanged``."""
    path = folder / REPORT
    if not path.exists():
        return
    try:
        report = load_json(path)
    except (OSError, ValueError):
        return
    if isinstance(report, dict) and "output" in report:
        report.pop("output", None)
        save_json(path, report)


def _same_as_current(folder: Path, words: list[Word], ids: dict[str, str], records: list[dict[str, Any]],
                     cards: list[dict[str, Any]], params: dict[str, Any] | None = None) -> bool:
    """Whether the files in the folder already hold exactly this transcript (nothing to write, no marks to touch).

    The stage's own last output counts as current while its words and required outputs are still in place: the steps
    after it (``stt.line_gender``, ``stt.subtitles_first``) change ``subs.en.json`` and ``speakers.json`` on purpose.
    Without that record the files are compared; after ``subtitles_first`` the cues are compared with its ASR copy."""
    try:
        if (written_by_stage(folder) and (folder / "subs.en.json").exists() and (folder / "speakers.json").exists()
                and load_json(folder / REPORT).get("output") == _output_digest(words, ids, records, cards, params)):
            return True
    except (OSError, ValueError, AttributeError):
        pass
    subs = folder / "subs.en.json"
    try:
        asr_copy, first = folder / "subs.en.asr.json", folder / "subtitles_first.json"
        if first.exists() and asr_copy.exists() and load_json(first).get("used"):
            subs = asr_copy  # subs.en.json holds the subtitles' cues, the ASR copy the cues this stage wrote
    except (OSError, ValueError, AttributeError):
        pass
    try:
        return (load_json(subs) == json.loads(json.dumps(records))
                and load_json(folder / "speakers.json") == json.loads(json.dumps(cards))
                and [w.get("speaker") for w in load_json(folder / "words.json")]
                == [ids.get(w.speaker) if w.speaker else None for w in words])
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------- season
def season_folders(root: Path, pattern: str | None = None) -> list[Path]:
    """Episode folders under ``root`` (the ones with a transcript); ``pattern``: a glob of the folder names."""
    found = sorted(p for p in root.iterdir() if p.is_dir() and (p / "words.json").exists() and (p / "speakers.json").exists())
    return [p for p in found if not pattern or fnmatch.fnmatch(p.name, pattern)]


def prepare_embeddings(folders: list[Path], model: str, device: str = "cuda") -> None:
    """Word embeddings of ``model`` for the episodes that lack them (another model than the first pass: uses the GPU,
    30-45 s per episode). The model is loaded only when something is missing."""
    from stt.audio import read_wav
    from stt.boundaries import RelabelParams, _times, embed_windows, word_windows
    from stt.refine_speakers import make_embedder

    embedder: Any = None
    window = RelabelParams().window_s
    for folder in folders:
        sources, _ = first_pass_files(folder)
        path, audio = embedding_path(folder, model), folder / "audio.wav"
        if not sources["words"].exists() or not audio.exists():
            continue
        offset = _offset(folder)
        words = [Word(w["start"] - offset, w["end"] - offset, w["text"]) for w in load_json(sources["words"])]
        if path.exists():
            if not _stale_embeddings(path, words):
                continue
            log.info("[%s] %s belongs to an earlier transcript: computed again", folder.name, path.name)
        embedder = embedder or make_embedder(model, device)
        emb = embed_windows(word_windows(words, read_wav(audio), window), embedder)
        np.savez(path, starts=_times(words, "start"), ends=_times(words, "end"), emb=emb.astype(np.float32),
                 window_s=np.float64(window))
        log.info("[%s] word embeddings of %s written", folder.name, model)


def apply_season(all_folders: list[Path], targets: list[Path], voices_path: Path | None, *, model: str = "resnet293",
                 min_words: int = MIN_WORDS, dry_run: bool = False, caption_bonus: float = TURN_BONUS,
                 tribe_prior: float = 0.0, dissolve: str = "none", voice_source: str = "all",
                 guests: str = "everywhere", nonperson_guard: Any = None,
                 short_hint_repair: bool = False, merge_identities: bool = True,
                 core_roles: tuple[str, ...] | None = None,
                 dissolve_reject: float = DISSOLVE_REJECT_COS) -> dict[str, Result]:
    """Build (or reuse) the season voices from ``all_folders`` and apply them to ``targets``. Returns a Result per folder.
    ``core_roles``: role words of the people who are candidates in every episode (``show.core_roles``).
    A dry run computes no word embeddings (episodes without them are left out) and writes nothing.
    ``nonperson_guard`` / ``short_hint_repair``: see ``ensure_voices``."""
    if not dry_run:
        prepare_embeddings(all_folders, model)
    voices = ensure_voices(all_folders, voices_path, model, min_words, save=not dry_run, source=voice_source,
                           nonperson_guard=nonperson_guard, short_hint_repair=short_hint_repair,
                           merge_identities=merge_identities)
    if voices is not None and core_roles:
        voices.core_roles = tuple(core_roles)
    results: dict[str, Result] = {}
    for folder in targets:
        try:
            results[folder.name] = apply_episode(folder, voices, model=model, dry_run=dry_run, caption_bonus=caption_bonus,
                                                 tribe_prior=tribe_prior, dissolve=dissolve, guests=guests,
                                                 dissolve_reject=dissolve_reject)
        except Exception as error:  # noqa: BLE001 - one episode must not stop the season; the first pass stays
            log.exception("[%s] season voices failed", folder.name)
            results[folder.name] = Result("skipped", f"error: {error}")
    return results


def summary(name: str, result: Result) -> str:
    r = result.report
    if not r:
        return f"{name}: {result.status} ({result.reason})"
    return (f"{name}: {result.status}; {r['words_moved']} of {r['words']} words moved, {r['cues_changed_speaker']} cues changed "
            f"speaker, cues {r['cues_before']} -> {r['cues_after']}, speakers {r['speakers_before']} -> {r['speakers_after']} "
            f"({r['people']} people)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Assign the words of a season again over the season's named people")
    parser.add_argument("root", type=Path, help="Work folder of the season (one sub-folder per episode)")
    parser.add_argument("--episodes", default=None, help="Glob of the episode folder names to rewrite (voices: all)")
    parser.add_argument("--dry-run", action="store_true", help="Print what would move; write nothing")
    parser.add_argument("--model", default="resnet293", help="Word embedding model (words.emb.<model>.npz)")
    parser.add_argument("--min-words", type=int, default=MIN_WORDS, help="Words a person needs over the season")
    parser.add_argument("--caption-bonus", type=float, default=TURN_BONUS,
                        help="Reward of a speaker switch at a '>>' caption mark (a diarizer change gets %(default)s)")
    parser.add_argument("--voice-source", choices=["all", "clean"], default="all",
                        help="clean: a person's voice from the words under their name cards and named lines when enough")
    parser.add_argument("--dissolve", choices=["none", "mixed", "unnamed"], default="none",
                        help="Unnamed clusters whose words go to the season's people: the mixed ones, all, or none")
    parser.add_argument("--dissolve-reject", type=float, default=DISSOLVE_REJECT_COS,
                        help="A dissolved cluster keeps the words less similar than this to every known person as a "
                             "voice of its own (at least %d words); 0: dissolve whole" % DISSOLVE_MIN_WORDS)
    parser.add_argument("--guests", choices=list(GUESTS), default="everywhere",
                        help="home: a person who is no contestant or host of the cast is a candidate only in the episodes "
                             "with a card, name card or subtitle label of them; everywhere: in every episode")
    parser.add_argument("--tribe-prior", type=float, default=0.0,
                        help="How much less likely a person is at another tribe's camp (stt.tribes); 0: off")
    parser.add_argument("--voices", type=Path, default=None, help="Where the season voices are saved (default: <root>/<root name>.season_voices.npz)")
    parser.add_argument("--short-hint-repair", action="store_true",
                        help="Find the words of short named subtitle lines again (stt.subtitle_hints.repair_short_lines)")
    from stt.tribes import NonpersonGuard, add_guard_args

    add_guard_args(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    root = args.root
    if not root.is_dir():
        raise SystemExit(f"Not a folder: {root}")
    everything = season_folders(root)
    targets = season_folders(root, args.episodes)
    if not targets:
        raise SystemExit(f"No episode folders with words.json and speakers.json in {root}")
    path = args.voices or root / f"{root.resolve().name}.season_voices.npz"
    for name, result in apply_season(everything, targets, path, model=args.model, min_words=args.min_words,
                                     dry_run=args.dry_run, caption_bonus=args.caption_bonus,
                                     tribe_prior=args.tribe_prior, dissolve=args.dissolve,
                                     voice_source=args.voice_source, guests=args.guests,
                                     nonperson_guard=NonpersonGuard.from_args(args.nonpersons, args.nonperson_extra),
                                     short_hint_repair=args.short_hint_repair,
                                     dissolve_reject=args.dissolve_reject).items():
        print(summary(name, result))  # CLI output
    if args.dry_run:
        print("dry run: nothing written")


if __name__ == "__main__":
    main()
