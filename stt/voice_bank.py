"""Season voice bank: voice prints of the named people of a season, shared by its episodes.

Each episode adds one print per named speaker cluster: the pyannote (WeSpeaker) embedding of
the cluster with its name, Russian label and gender. A well-heard cluster without a name (not a mix of voices)
gets a voice identity ("V01", "V02", ...) instead: the id is kept across the season's episodes by voice print,
and a print of it is stored like a named one (``"name": null, "identity": "V03"``). A later episode compares its clusters
with the prints of the other episodes:

- the closest names (cosine similarity) go to the speaker-naming LLM as evidence: people
  who never say their name in an episode can still be named; the LLM keeps the last word,
  because a print can carry an earlier naming mistake;
- a cluster the LLM leaves unnamed takes a name that matches strongly and clearly;
- a strong match the LLM contradicts is reported as a conflict (one of the two names is
  wrong, or the cluster holds two voices).

Same person across S29E01/E02: similarity 0.67-0.98 (a host's narration and on-location voice
are two clusters, 0.70-0.82); different people mostly under 0.5, twins 0.67. The bank also
lists, per person, stretches of solo speech (6-12 s). ``export`` picks the cleanest one per
person (no other diarized voice inside, every 3 s window sounding like the person, then by a soft rank: the
least music, an ordinary episode over the reunion studio's echo, calm even speech over shouts and torn pauses;
``stt.ref_quality``) and writes its separated vocals (Hybrid Demucs) as a voice-cloning reference: 24 kHz
mono, 1 s of silence at the end, transcript by Whisper from the clip itself (F5 speaks any
mismatch between clip and transcript into the cloned line).

Once several episodes are in, ``--recheck`` looks for prints whose voice other episodes
know under another name (S29E01's "Jaclyn" cluster is Baylor's voice in most lines) and can
write the fix as ``speakers.override.json`` of that episode (``--write-overrides``); then
``stt.run --force speakers`` redoes its naming and translation.

    uv run -m stt.voice_bank "output/stt_s20/Season 20.voices.json"            # what the bank holds
    uv run -m stt.voice_bank "output/stt_s20/Season 20.voices.json" --export "output/stt_s20/Season 20.references"
    uv run -m stt.voice_bank "output/stt_s20/Season 20.voices.json" --recheck [--write-overrides]

A person without an automatic clip ("no clean reference") can get one made by hand from time ranges of an
episode (``--manual-clip``, see ``stt.manual_clip``); manual clips live in ``manual.json`` next to
``references.json`` and no export ever replaces them. Every export also records, per person left without a
clip, why candidates fell out (``missing.json``).

Reference pool (``ref_pool``): a named (or identified) speaker with ``MIN_REF_SPEECH_S`` .. ``MIN_SPEECH_S`` of speech
gets no print (prints name and identify people, short clusters are unreliable for that) but a pool entry of the same
shape. Pool entries only serve cloning references: a person with ``MIN_POOL_TOTAL_S`` of pooled speech over the season
gets a clip (``reference_people``), stitched across episodes when no single episode has enough. Unnamed voices get
there too: ``resolve_identities`` gives a short unnamed cluster an identity ("V07") and takes the identity of another
episode's pool entry when the voices match at ``POOL_IDENTITY_STRONG`` (stricter than ``STRONG``: short clusters are
noisier), so a recurring unnamed voice adds up over the season under one person id.

Clean cloning voice: clips are scored against one robust centroid of the person's prints and pool entries
(``stt.ref_quality.clean_cloning_centroid``: medoid, outliers dropped, no episode above a share of the weight), not
against the closest single print, so one contaminated print cannot pull the choice. With an episode's
``acoustic.json`` (``stt.acoustic``) band-limited (TV / radio / phone), echoing and screamed clips pay rank penalties
(``stt.ref_quality.acoustic_penalty``) and a hard-radio clip is used only when nothing else is left.

Permanent person ids (``"P001"``, ...): the bank keeps a ``people`` table beside its prints. Every person (a name or
an anonymous ``V<k>``) gets one opaque id once, separate from the display name and the voice identity; naming ``V01``
later, a cast alias ("Kilby" -> "Danny Kilby") or a rename keeps the id, so the person's clip, hand-made clip,
Russian sample and stand-in voice stay bound to it. A bank written before the table existed (v1) is read as it is:
the table is built in memory from its prints (deterministic, in print order, the same grouping as ``people``) and
reaches the disk only through an explicit ``save``. Lookups take a person id, an identity or a name (in that order);
files keep writing the legacy ``name`` / ``identity`` next to ``person_id`` so older readers keep working. With
``merge_identities`` off (anime: two characters may share a voice actor) names never merge by fuzzy spelling and
voices never name or identify a cluster across episodes.
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import re
import subprocess
import sys
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any

import numpy as np

from stt.ref_quality import (acoustic_penalty, clean_cloning_centroid, is_reunion_episode, measure_speech_manner,
                              span_acoustic_penalty)
from utils.atomic_io import write_text_atomic

log = logging.getLogger(__name__)

SCHEMA = "stt-voice-bank-v1"
FIRST_PASS = ".before_voices"  # suffix of the first-pass files that stt.season_voices keeps
EVIDENCE = 0.6  # matches from this similarity on are shown to the LLM
STRONG = 0.75  # an unnamed cluster takes the name from this similarity on ...
MARGIN = 0.1  # ... when the next other name is at least this much lower
MIN_SPEECH_S = 20.0  # clusters with less speech give unreliable prints
MIN_REF_SPEECH_S = 5.0  # ... but from this much on they still go into the reference pool (``ref_pool``) ...
MIN_POOL_TOTAL_S = 10.0  # ... and a person whose pool entries add up to this gets a cloning clip (no print needed)
POOL_IDENTITY_STRONG = 0.78  # an identity match that involves a short cluster or a pool entry needs this much (> STRONG)
MIN_CONFIDENCE = 0.6  # LLM naming confidence needed to add a print
TRUSTED_SOURCES = {"subtitles", "voice_bank", "manual", "voice_bank_recheck", "cast_host"}  # names that need no LLM confidence
MIN_PIECE_S = 1.5  # shortest stretch of a person's cue that goes into a print computed from the audio
PRINT_MAX_S = 90.0  # audio seconds that make a print computed from cues (longest stretches first)
SAMPLE_MIN_S, SAMPLE_MAX_S, SAMPLE_GAP_S = 5.0, 9.0, 0.4  # F5 clips references over 12 s (with 1 s pad): keep them shorter
SAMPLES_PER_EPISODE = 5
CLONE_RATE = 24_000
MIN_SAMPLE_SCORE = 0.6  # a reference clip must sound at least this much like the person's prints
MIN_WINDOW_SCORE = 0.45  # ... and so must each 3 s window of it (another voice inside drops one)
MAX_OTHER_VOICE_S = 0.15  # seconds of another diarized speaker allowed inside a reference stretch
MUSIC_DB = -20.0  # accompaniment below the voice by more than this counts as clean
MIN_VOCAL_RMS_DB = -45.0  # p90 of 50 ms mono RMS frames, before normalization or padding
SEPARATE_TOP = 8  # candidates per person that go through vocal separation
# soft rank of a separated candidate (candidate_rank): similarity minus penalties. A loud-music clip still loses to a
# clean one of the same episode kind, but a reunion / live-finale clip (studio echo, 29.11 blind test: ordinary clips
# won 11 of 12) pays REUNION_PENALTY, more than the music penalty of an ordinary clip at -10 dB; a rough clip (calmness
# under CALM_OK: jumping pitch, shouts, torn pauses) pays CALM_WEIGHT per point, so a calm reunion clip can still win.
MUSIC_STEP = 0.06  # music penalty once the accompaniment is above MUSIC_DB ...
MUSIC_SLOPE = 0.006  # ... plus this per dB above MUSIC_DB
REUNION_PENALTY = 0.2
CALM_OK = 0.85
CALM_WEIGHT = 0.6
REJECT_SEARCH_TOP = 40  # after a rejection: look this deep for a clip with quiet music (MUSIC_DB) if the top ones are loud
MIN_SUPPORT = 2  # a rename needs the voice under the other name in at least this many other episodes
RECHECK_SCORE = 0.85  # ... and this similarity (S29 twins Nadiya/Natalie: 0.80)
DEFAULT_EMBEDDING_MODEL = "pyannote"  # the voice-print space of prints that do not say (older banks)
RUNTIME_EMBEDDING_MODEL = "resnet293-ft"  # STT_SPEAKER_CHECKPOINT: the fine-tuned backbone (stt.refine_speakers)


def _similar(a: str, b: str, threshold: float) -> bool:
    return difflib.SequenceMatcher(a=a, b=b).ratio() >= threshold


def same_person(a: str, b: str) -> bool:
    """Spellings of one name: "Jon Misch" / "John Misch", "Baylor" / "Baylor Wilson" (not "Nadiya" / "Natalie")."""
    ta, tb = re.findall(r"[^\W\d_]+", a.lower()), re.findall(r"[^\W\d_]+", b.lower())
    if not ta or not tb or not _similar(ta[0], tb[0], 0.75):
        return False
    if len(ta) == 1 or len(tb) == 1:
        return True
    return _similar(ta[-1], tb[-1], 0.85)


IDENTITY = re.compile(r"^V\d{2,}$")  # id of a voice without a name
PERSON_ID = re.compile(r"^P\d+$")  # permanent opaque id of a person of the bank
PEOPLE_VERSION = 2  # ``people_version`` of a bank with the person table (a v1 bank has none)


def is_identity(key: str | None) -> bool:
    return bool(key) and IDENTITY.match(str(key)) is not None


def is_person_id(value: Any) -> bool:
    """Whether ``value`` is a permanent person id ("P001")."""
    return isinstance(value, str) and PERSON_ID.match(value) is not None


def clean(name: Any) -> str:
    return " ".join(str(name or "").split())


def person_key(item: dict[str, Any]) -> str | None:
    """The key of a person in a speaker card, print or clip index entry: the cleaned name, else the identity."""
    name = " ".join(str(item.get("name") or "").split())
    if name:
        return name
    identity = item.get("identity")
    return str(identity) if is_identity(identity) else None


def same_key(a: str, b: str, fuzzy: bool = True) -> bool:
    """Keys of one person: identities compare exactly, names by ``same_person`` (exactly, case aside, when ``fuzzy`` is
    off); an identity is never a name."""
    if is_identity(a) or is_identity(b):
        return a == b
    if not fuzzy:
        return bool(a) and clean(a).casefold() == clean(b).casefold()
    return same_person(a, b)


def _entry_keys(entry: dict[str, Any], bank: "VoiceBank | None") -> tuple[str | None, list[str], list[str]]:
    """(canonical person id, its keys compared by spelling, its aliases compared exactly) of a card, print, clip entry
    or person row. An alias is compared exactly: a short one ("Jeff") would match strangers ("Jeff Varner")."""
    pid = entry.get("person_id") if is_person_id(entry.get("person_id")) else None
    key = person_key(entry)
    keys = [key] if key else []
    aliases: list[str] = []
    if bank is not None:
        pid = bank.canonical(pid) if pid else (bank.find_person(key) if key else None)
        person = bank.registry.get(pid or "")
        if person:
            keys += [k for k in (person.get("display_name"), person.get("identity")) if k]
            aliases = [a for a in person.get("aliases", []) if a]
    return pid, list(dict.fromkeys(keys)), aliases


def lookup(items: list[tuple[str | None, dict[str, Any]]], wanted: dict[str, Any] | str,
           bank: "VoiceBank | None" = None) -> int | None:
    """Index of the item of ``wanted``'s person among ``(key, entry)`` pairs, or None.

    ``wanted`` is a card / person dict or a string (person id, identity or name). The person id goes first (through
    the bank's merge redirects); entries without a person id are then matched by identity / name (``same_key``; the
    bank's aliases of the person exactly). An entry with another person id never matches by name: two people of one name
    stay apart."""
    if isinstance(wanted, str):
        wanted = {"person_id": wanted} if is_person_id(wanted) else {"identity": wanted} if is_identity(wanted) \
            else {"name": wanted}
    fuzzy = bank.merge_identities if bank is not None else True
    pid, keys, aliases = _entry_keys(wanted, bank)

    def own_pid(entry: dict[str, Any]) -> str | None:
        value = entry.get("person_id")
        if not is_person_id(value):
            return None
        return bank.canonical(value) if bank is not None else value

    if pid:
        hit = next((i for i, (_, e) in enumerate(items) if own_pid(e) == pid), None)
        if hit is not None:
            return hit
    for i, (key, entry) in enumerate(items):
        if pid and own_pid(entry):
            continue  # another person's entry
        ek = key or person_key(entry)
        if ek and (any(same_key(ek, k, fuzzy) for k in keys) or any(same_key(ek, a, False) for a in aliases)):
            return i
    return None


def find_entry(entries: list[dict[str, Any]], wanted: dict[str, Any] | str,
               bank: "VoiceBank | None" = None) -> dict[str, Any] | None:
    """The clip index (``references.json`` / ``manual.json``) entry of ``wanted``'s person (see ``lookup``)."""
    i = lookup([(None, e) for e in entries], wanted, bank)
    return entries[i] if i is not None else None


def find_standin(standins: dict[str, dict[str, Any]], wanted: dict[str, Any] | str,
                 bank: "VoiceBank | None" = None) -> str | None:
    """The key of ``wanted``'s person in ``standins.json`` (``{person key: {"voice", "gender", "person_id"?}}``)."""
    items = list(standins.items())
    i = lookup(items, wanted, bank)
    return items[i][0] if i is not None else None


def relatives(a: str, b: str) -> bool:
    """Different first names, one surname: family members sound alike (Nadiya/Natalie Anderson)."""
    ta, tb = re.findall(r"[^\W\d_]+", a.lower()), re.findall(r"[^\W\d_]+", b.lower())
    return len(ta) > 1 and len(tb) > 1 and ta[-1] == tb[-1] and not same_person(a, b)


def embedding_model_name(embed: Any = None) -> str:
    """The voice-print space of this process: the fine-tuned backbone when ``STT_SPEAKER_CHECKPOINT`` is set (or
    ``embed`` is a ``SegmentEmbedder`` running it), else pyannote community-1's."""
    from stt.refine_speakers import runtime_checkpoint

    if embed is not None and hasattr(embed, "runtime"):
        return RUNTIME_EMBEDDING_MODEL if embed.runtime is not None else DEFAULT_EMBEDDING_MODEL
    if runtime_checkpoint() is not None:
        return RUNTIME_EMBEDDING_MODEL
    return DEFAULT_EMBEDDING_MODEL


def print_model(item: dict[str, Any]) -> str:
    """The voice-print space of a bank print (``pyannote`` for prints written before it was recorded)."""
    return str(item.get("embedding_model") or DEFAULT_EMBEDDING_MODEL)


_warned_models: set[tuple[str, str]] = set()


def _same_space(prints: list[dict[str, Any]], model: str) -> list[dict[str, Any]]:
    """The prints of ``model``'s space only (two models' prints are not comparable); a warning once per pair."""
    kept = [p for p in prints if print_model(p) == model]
    for other in sorted({print_model(p) for p in prints} - {model}):
        if (model, other) not in _warned_models:
            _warned_models.add((model, other))
            log.warning("voice bank: prints of %s are not compared with %s voice prints (another model)", other, model)
    return kept


def _unit(vector: list[float]) -> np.ndarray:
    v = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else v


def reference_samples(speaker: str | Collection[str], records: list[dict[str, Any]],
                      limit: int | None = SAMPLES_PER_EPISODE) -> list[dict[str, Any]]:
    """Stretches of one speaker's (or one person's several ids') solo speech (consecutive cues, no overlap,
    no burned-in caption)."""
    ids = {speaker} if isinstance(speaker, str) else set(speaker)
    out: list[dict[str, Any]] = []
    run: list[dict[str, Any]] = []

    def close() -> None:
        if run:
            span = (run[-1]["end"] - run[0]["start"]) / 1000
            if SAMPLE_MIN_S <= span <= SAMPLE_MAX_S:
                out.append({"start": run[0]["start"] / 1000, "end": run[-1]["end"] / 1000,
                            "text": " ".join(" ".join(r["text"]) for r in run), "cues": len(run)})
        run.clear()

    for record in records:
        solo = record.get("speaker") in ids and not record.get("overlap") and not record.get("ocr")
        if solo and run and (record["start"] - run[-1]["end"]) / 1000 > SAMPLE_GAP_S:
            close()
        if not solo:
            close()
            continue
        if run and (record["end"] - run[0]["start"]) / 1000 > SAMPLE_MAX_S:
            close()
        run.append(record)
    close()
    # long, few cues (fewer turn edges), early in the list on ties
    out.sort(key=lambda s: (-(s["end"] - s["start"]) + 0.5 * s["cues"], s["start"]))
    return out[:limit] if limit else out


def stitched_sample(speaker: str | Collection[str], records: list[dict[str, Any]], *, min_s: float = SAMPLE_MIN_S,
                    max_s: float = SAMPLE_MAX_S, piece_min_s: float = MIN_PIECE_S,
                    acoustic: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """A clip stitched from several short solo cues of one person (when no single stretch is long enough).

    The longest cues (at least ``piece_min_s``) are taken until the total reaches ``min_s`` (and there are two); a cue that would
    push the total past ``max_s`` is skipped. Needs two pieces at least. Times are seconds, ``pieces`` in time order.

    With ``acoustic`` (the episode's loaded ``acoustic.json``) hard-radio cues
    (``stt.ref_quality.span_acoustic_penalty``) are left out when the others are enough; the sample then carries ``pre_radio`` (duration-weighted radio penalty),
    ``pre_hard_radio`` and ``pre_radio_active`` (any piece hard radio / band-limited)."""
    ids = {speaker} if isinstance(speaker, str) else set(speaker)
    solo = [r for r in records if r.get("speaker") in ids and not r.get("overlap") and not r.get("ocr")
            and (r["end"] - r["start"]) / 1000 >= piece_min_s]
    pre: dict[int, dict[str, Any]] = {}
    if acoustic:
        for r in solo:
            pre[id(r)] = span_acoustic_penalty(acoustic, records, r["start"] / 1000, r["end"] / 1000, speaker=ids)

    def pick(pool: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
        chosen: list[dict[str, Any]] = []
        total = 0.0
        for r in sorted(pool, key=lambda r: (-(r["end"] - r["start"]), r["start"])):
            length = (r["end"] - r["start"]) / 1000
            if total + length > max_s:
                continue
            chosen.append(r)
            total += length
            if total >= min_s and len(chosen) >= 2:
                break
        return chosen if total >= min_s and len(chosen) >= 2 else None

    clean = [r for r in solo if not pre.get(id(r), {}).get("hard_radio")]
    chosen = (pick(clean) if len(clean) < len(solo) else None) or pick(solo)
    if chosen is None:
        return None
    chosen.sort(key=lambda r: r["start"])
    sample: dict[str, Any] = {"start": chosen[0]["start"] / 1000, "end": chosen[-1]["end"] / 1000,
                              "pieces": [[r["start"] / 1000, r["end"] / 1000] for r in chosen],
                              "text": " ".join(" ".join(r["text"]) for r in chosen), "cues": len(chosen),
                              "stitched": True}
    if acoustic:
        lengths = [(r["end"] - r["start"]) / 1000 for r in chosen]
        views = [pre.get(id(r)) or {} for r in chosen]
        sample["pre_radio"] = round(sum(float(v.get("radio") or 0.0) * x for v, x in zip(views, lengths))
                                    / max(sum(lengths), 1e-9), 4)
        sample["pre_hard_radio"] = any(bool(v.get("hard_radio")) for v in views)
        sample["pre_radio_active"] = any("band_limited_radio" in (v.get("flags") or []) for v in views)
    return sample


def cue_speech_s(speaker: str, records: list[dict[str, Any]]) -> float:
    """Seconds of a speaker's cues (burned-in captions left out); for speakers the diarizer gave no talk time
    (people only the subtitles name)."""
    return sum((r["end"] - r["start"]) / 1000 for r in records if r.get("speaker") == speaker and not r.get("ocr"))


def print_speech_s(speaker: dict[str, Any], records: list[dict[str, Any]]) -> float:
    """Speech of a speaker card: the diarizer's talk time, else the length of its cues."""
    return float(speaker.get("speech_s") or cue_speech_s(speaker["id"], records))


def sure_name(speaker: dict[str, Any]) -> bool:
    """Whether a speaker's name is sure enough for a print: given by the subtitles, the bank or a person, a person of
    the season voices, or named by the LLM with at least ``MIN_CONFIDENCE``."""
    return (speaker.get("name_source") in TRUSTED_SOURCES or bool(speaker.get("season_voice"))
            or (speaker.get("llm_confidence") or 0) >= MIN_CONFIDENCE)


def _cast_spellings(name: str | None, cast: dict[str, Any] | None) -> list[str]:
    """The cast's other spellings of the one member ``name`` refers to (empty without a cast, a name or a member)."""
    if not cast or not name:
        return []
    from stt.cast import find_member

    member = find_member(name, cast)
    spellings = [str(member["name"]), *(str(a) for a in member.get("aliases") or [])] if member else []
    return [x for x in spellings if clean(x) and clean(x) != clean(name)]


class VoiceBank:
    """A season's (or a show's) voice prints and its person table; ``merge_identities`` off: no fuzzy name merges and
    no naming / identifying by voice across episodes (anime characters may share an actor)."""

    def __init__(self, path: Path, data: dict[str, Any] | None = None, *, merge_identities: bool = True) -> None:
        self.path = path
        self.data = data or {"schema": SCHEMA, "prints": [], "conflicts": [], "people_version": PEOPLE_VERSION,
                             "people": {}, "next_person_id": 1}
        # short-speech entries for cloning references only (optional: a bank without it stays as it was until saved)
        self.data.setdefault("ref_pool", [])
        self.merge_identities = merge_identities

    @classmethod
    def load(cls, path: Path, *, merge_identities: bool = True) -> "VoiceBank":
        """Read a bank (v1 without a person table, or v2); nothing is written until ``save``."""
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("schema") != SCHEMA:
                raise ValueError(f"{path}: unknown voice bank schema {data.get('schema')!r}")
            return cls(path, data, merge_identities=merge_identities)
        return cls(path, merge_identities=merge_identities)

    # ------------------------------------------------------------ person table
    @property
    def registry(self) -> dict[str, dict[str, Any]]:
        """``{person id: {"person_id", "display_name", "aliases", "identity", "gender", "label_ru", "merged_into"}}``;
        a v1 bank gets it built in memory on first use (see the module doc)."""
        if not isinstance(self.data.get("people"), dict):
            self.data["people"] = {}
            self.data.setdefault("next_person_id", 1)
            self._build_registry()
        self.data["people_version"] = PEOPLE_VERSION
        for p in (*self.prints, *self.ref_pool):  # entries an older program added after the table existed
            if not is_person_id(p.get("person_id")) or p["person_id"] not in self.data["people"]:
                self._print_person(p)
        return self.data["people"]

    def _allocate(self, wanted: str | None = None) -> str:
        people = self.data["people"]
        used = [int(k[1:]) for k in people if is_person_id(k)]
        number = max(int(self.data.get("next_person_id") or 1), max(used, default=0) + 1)
        pid = wanted if wanted and is_person_id(wanted) and wanted not in people else f"P{number:03d}"
        self.data["next_person_id"] = max(number, int(pid[1:])) + 1
        people[pid] = {"person_id": pid, "display_name": None, "aliases": [], "identity": None, "gender": None,
                       "label_ru": None, "merged_into": None}
        return pid

    def _display_key(self, person: dict[str, Any]) -> str | None:
        return person.get("display_name") or person.get("identity")

    def _print_person(self, p: dict[str, Any]) -> str | None:
        """Bind one print to a person, in the grouping ``people`` always had (first person whose key matches, the
        fullest spelling names it); ids are allocated in print order."""
        key = person_key(p)
        if key is None:
            return None
        people = self.data["people"]
        pid = p.get("person_id") if is_person_id(p.get("person_id")) else None
        if pid and pid not in people:  # an id the table lost: keep it
            self._allocate(pid)
        if pid is None:
            pid = next((k for k, x in people.items() if not x.get("merged_into")
                        and (k2 := self._display_key(x)) and same_key(k2, key, self.merge_identities)), None)
        if pid is None:
            pid = self._allocate()
        person = people[self.canonical(pid)]
        name = clean(p.get("name"))
        if name:
            if not person.get("display_name"):
                person.update(display_name=name, label_ru=p.get("label_ru") or person.get("label_ru"))
            elif len(name) > len(person["display_name"]) and not person.get("name_manual"):
                old = person["display_name"]
                person.update(display_name=name, label_ru=p.get("label_ru") or person.get("label_ru"))
                self._alias(person, old)
            elif name != person["display_name"]:
                self._alias(person, name)
        elif is_identity(p.get("identity")) and not person.get("identity"):
            person["identity"] = p["identity"]
        if person.get("gender") is None:
            person["gender"] = p.get("gender")
        if not is_person_id(p.get("person_id")):
            p["person_id"] = person["person_id"]
        return person["person_id"]

    def _build_registry(self) -> None:
        for p in (*self.prints, *self.ref_pool):  # prints first: their ids keep the order they always had
            self._print_person(p)

    @staticmethod
    def _alias(person: dict[str, Any], name: str | None) -> None:
        name = clean(name)
        if name and name != person.get("display_name") and name not in person["aliases"]:
            person["aliases"].append(name)

    def canonical(self, pid: str | None) -> str | None:
        """The person id after the merge redirects (``merged_into``); None for an unknown id."""
        if pid and not isinstance(self.data.get("people"), dict):
            self.registry  # noqa: B018 - build the table of a v1 bank
        people = self.data.get("people") or {}
        seen: set[str] = set()
        while pid in people and people[pid].get("merged_into") and pid not in seen:
            seen.add(pid)
            pid = people[pid]["merged_into"]
        return pid if pid in people else None

    def person(self, value: str | None) -> dict[str, Any] | None:
        """The table entry of a person id, identity or name (``find_person``)."""
        pid = self.find_person(value)
        return self.registry[pid] if pid else None

    def find_person(self, value: str | None, aliases: Collection[str] = (), *,
                    cast: dict[str, Any] | None = None) -> str | None:
        """The person id of a person id, identity or name (also of one of ``aliases``: the cast's other spellings).

        A person id resolves first, then an identity (exactly), then a name: exact display name or alias first, then a
        ``same_person`` spelling of the display name when ``merge_identities`` is on (never across two distinct members
        of ``cast``). Of several people with one name the first is taken (people sharing a name are told apart by their
        ids only)."""
        if not value:
            return None
        value = clean(value)
        people = self.registry
        if is_person_id(value):
            return self.canonical(value)
        live = [(k, x) for k, x in people.items() if not x.get("merged_into")]
        if is_identity(value):
            hit = next((k for k, x in people.items() if x.get("identity") == value), None)
            return self.canonical(hit)
        from stt.cast import distinct_cast_members

        spellings = [value, *(clean(a) for a in aliases if clean(a))]
        for spelling in spellings:
            low = spelling.casefold()
            hit = next((k for k, x in live
                        if ((x.get("display_name") or "").casefold() == low
                            or low in (a.casefold() for a in x.get("aliases", [])))
                        and not (x.get("display_name") and distinct_cast_members(value, x["display_name"], cast))), None)
            if hit:
                return hit
        if self.merge_identities:
            for spelling in spellings:
                # the display name only, as ``people`` always grouped: a short alias ("Jeff") would pull in strangers
                hit = next((k for k, x in live if x.get("display_name") and same_person(spelling, x["display_name"])
                            and not distinct_cast_members(value, x["display_name"], cast)
                            and not distinct_cast_members(spelling, x["display_name"], cast)),
                           None)
                if hit:
                    return hit
        return None

    def register_person(self, name: str | None = None, identity: str | None = None, *, gender: str | None = None,
                        label_ru: str | None = None, aliases: Collection[str] = (), person_id: str | None = None,
                        distinct: bool = False, cast: dict[str, Any] | None = None) -> str:
        """The person id of a named person or an anonymous ``V<k>`` voice, allocated once (``P001``, ...).

        ``person_id`` (a known id) binds to that person: an anonymous one takes ``name`` (the promotion of ``V01`` to
        a name keeps the id), a named one keeps its display name and learns ``name`` as an alias. Without it the person
        is found by identity, then by name or ``aliases`` (``find_person``); ``distinct`` always allocates a new id
        (a second person of the same name: twins, two "Alex")."""
        people = self.registry
        name = clean(name) or None
        identity = identity if is_identity(identity) else None
        pid = self.canonical(person_id) if person_id else None
        if pid is None and person_id and is_person_id(person_id):
            pid = self._allocate(person_id)
        if pid is None and identity and not distinct:
            pid = self.find_person(identity)
        if pid is None and name and not distinct:
            pid = self.find_person(name, aliases, cast=cast)
        if pid is None:
            pid = self._allocate()
        person = people[pid]
        if name:
            from stt.cast import distinct_cast_members

            if not person.get("display_name"):
                person["display_name"] = name
            elif (self.merge_identities and same_person(name, person["display_name"])
                  and not distinct_cast_members(name, person["display_name"], cast)
                  and len(name) > len(person["display_name"]) and not person.get("name_manual")):
                old = person["display_name"]
                person["display_name"] = name
                self._alias(person, old)
            else:
                self._alias(person, name)
        for alias in aliases:
            self._alias(person, alias)
        if identity and not person.get("identity"):
            person["identity"] = identity
        if gender in ("male", "female") and person.get("gender") not in ("male", "female"):
            person["gender"] = gender
        if label_ru and (not person.get("label_ru") or name == person.get("display_name")):
            person["label_ru"] = label_ru
        return pid

    def rename_person(self, value: str, name: str, aliases: Collection[str] = ()) -> str:
        """Give a person (id, identity or name) a new display name by hand; the id stays, the old name becomes an
        alias and the person's prints and ``ref_pool`` entries carry the new name (older readers key by name).
        ``KeyError`` for nobody."""
        pid = self.find_person(value)
        if pid is None:
            raise KeyError(value)
        person = self.registry[pid]
        old = person.get("display_name")
        person.update(display_name=clean(name), name_manual=True)
        person["aliases"] = [a for a in person["aliases"] if a != clean(name)]
        self._alias(person, old)
        for alias in aliases:
            self._alias(person, alias)
        for p in (*self.prints, *self.ref_pool):
            if is_person_id(p.get("person_id")) and self.canonical(p["person_id"]) == pid:
                p["name"] = clean(name)
                if p.get("identity") and not person.get("identity"):
                    person["identity"] = p["identity"]
        return pid

    def merge_people(self, source: str, target: str) -> str:
        """Fold person ``source`` into ``target`` by hand (``merged_into`` redirect; both ids keep resolving to the
        target). Automatic code never calls it."""
        src, dst = self.find_person(source), self.find_person(target)
        if src is None or dst is None:
            raise KeyError(source if src is None else target)
        if src != dst:
            people = self.registry
            people[src]["merged_into"] = dst
            for alias in (people[src].get("display_name"), *people[src].get("aliases", [])):
                self._alias(people[dst], alias)
            if people[src].get("identity") and not people[dst].get("identity"):
                people[dst]["identity"] = people[src]["identity"]
        return dst

    def card_person(self, card: dict[str, Any], earlier: dict[str, Any] | None = None, *, allocate: bool = True,
                    trusted: bool = False, aliases: Collection[str] = (),
                    cast: dict[str, Any] | None = None) -> str | None:
        """The person id of a speaker card (None: no name or identity, or ``allocate`` off and nobody known).

        A ``person_id`` on the card is kept when it fits the card (same identity, a matching name, or an anonymous
        person taking a name nobody else has) or when ``trusted`` (a person set it). ``earlier`` (this card's print of
        the earlier run of the episode) passes its id on the same way: ``V01`` named on a rerun keeps its id.
        ``aliases``: the cast's other spellings of the card's name ("Kilby" for "Danny Kilby")."""
        key = person_key(card)
        if key is None:
            return None
        name = clean(card.get("name")) or None
        identity = None if name else card.get("identity")
        people = self.registry
        from stt.cast import distinct_cast_members

        for hint, trust in ((card.get("person_id"), trusted), ((earlier or {}).get("person_id"), False)):
            pid = self.canonical(hint) if is_person_id(hint) else None
            if pid is None:
                continue
            person = people[pid]
            fits = trust or (identity is not None and person.get("identity") == identity)
            if not fits and name:
                display = person.get("display_name")
                fits = bool(display and same_key(name, display, self.merge_identities)
                            and not distinct_cast_members(name, display, cast)) or any(
                    same_key(name, a, False) for a in person.get("aliases", [])) or (
                    not person.get("display_name") and self.find_person(name, cast=cast) in (None, pid))
            if fits:
                return self.register_person(name, identity, gender=card.get("gender"), label_ru=card.get("label_ru"),
                                            person_id=pid, aliases=aliases, cast=cast) if allocate else pid
        if not allocate:
            return self.find_person(key, aliases, cast=cast)
        return self.register_person(name, identity, gender=card.get("gender"), label_ru=card.get("label_ru"),
                                    aliases=aliases, cast=cast)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    @property
    def prints(self) -> list[dict[str, Any]]:
        return self.data["prints"]

    @property
    def ref_pool(self) -> list[dict[str, Any]]:
        """Entries of speakers with ``MIN_REF_SPEECH_S`` .. ``MIN_SPEECH_S`` of speech (same fields as a print).

        They never name or recheck anybody (``match``, ``recheck`` and ``match_identities`` by default read ``prints``
        only; ``resolve_identities`` asks ``match_identities(include_pool=True)`` to carry an unnamed voice's identity
        over episodes); ``export_references`` pools them per person, so somebody heard briefly in several episodes
        still gets a cloning clip (``reference_people``)."""
        return self.data.setdefault("ref_pool", [])

    def match(self, embedding: list[float], episode: str, embedding_model: str | None = None) -> list[dict[str, Any]]:
        """Names of other episodes' named prints, best similarity first (one entry per person); only prints of the
        probe's model (``embedding_model``, default: this process's, ``embedding_model_name``)."""
        probe = _unit(embedding)
        best: list[dict[str, Any]] = []
        for p in _same_space(self.prints, embedding_model or embedding_model_name()):
            if p["episode"] == episode or not p.get("name"):
                continue
            score = round(float(probe @ _unit(p["embedding"])), 3)
            entry = next((b for b in best if same_key(b["name"], p["name"], self.merge_identities)), None)
            if entry is None:
                best.append({"name": p["name"], "label_ru": p.get("label_ru"), "gender": p.get("gender"),
                             "score": score, "episode": p["episode"], "speaker": p["speaker"],
                             **({"person_id": p["person_id"]} if is_person_id(p.get("person_id")) else {})})
                continue
            if len(p["name"]) > len(entry["name"]):  # the fullest spelling names the person
                entry.update(name=p["name"], label_ru=p.get("label_ru") or entry["label_ru"])
            if score > entry["score"]:
                entry.update(score=score, episode=p["episode"], speaker=p["speaker"])
        return sorted(best, key=lambda m: -m["score"])

    def match_identities(self, embedding: list[float], episode: str, embedding_model: str | None = None, *,
                         include_pool: bool = False, gender: str | None = None,
                         strict_gender: bool = False) -> list[dict[str, Any]]:
        """Identities of other episodes' prints, best similarity first (one entry per identity); only prints of the
        probe's model, like ``match``.

        ``include_pool`` adds the unnamed ``ref_pool`` entries (short clusters, for ``resolve_identities`` only); a
        pool entry of the opposite known ``gender`` is skipped (and with ``strict_gender`` prints of the opposite
        gender are skipped too, e.g. for short probes). ``pool`` of a match is True when the winning score came from a
        ``ref_pool`` entry rather than a print."""
        probe = _unit(embedding)
        model = embedding_model or embedding_model_name()
        known = gender if gender in ("male", "female") else None
        best: dict[str, dict[str, Any]] = {}
        kinds = ((False, self.prints), (True, self.ref_pool)) if include_pool else ((False, self.prints),)
        for pool, items in kinds:
            for p in _same_space(items, model):
                if p["episode"] == episode or p.get("name") or not is_identity(p.get("identity")):
                    continue
                if (pool or strict_gender) and known and p.get("gender") in ("male", "female") and p["gender"] != known:
                    continue
                score = round(float(probe @ _unit(p["embedding"])), 3)
                entry = best.get(p["identity"])
                if entry is None or score > entry["score"]:
                    best[p["identity"]] = {"identity": p["identity"], "score": score, "episode": p["episode"],
                                           "speaker": p["speaker"], "gender": p.get("gender"), "pool": pool}
        return sorted(best.values(), key=lambda m: -m["score"])

    def new_identity(self) -> str:
        """Issue the next identity id ("V01", ...); a bank file without ``next_identity`` continues after its largest."""
        used = [int(p["identity"][1:]) for p in (*self.prints, *self.ref_pool) if is_identity(p.get("identity"))]
        number = max(int(self.data.get("next_identity") or 1), max(used, default=0) + 1)
        self.data["next_identity"] = number + 1
        return f"V{number:02d}"

    def add_episode(self, episode: str, speakers: list[dict[str, Any]], records: list[dict[str, Any]], *,
                    nonpersons: Collection[str] | None = None, cast: dict[str, Any] | None = None,
                    keep: Collection[str] = (), embedding_model: str | None = None) -> int:
        """Replace this episode's prints by its named or identified, well-heard speakers; returns their number.

        A speaker needs a name (or an identity), an embedding and ``MIN_SPEECH_S`` of speech (the card's, else the length
        of its cues). A name counts as sure when the subtitles, the voice bank or a person gave it, when the speaker is
        a person of the season voices, or when the LLM was at least ``MIN_CONFIDENCE`` sure; an identity needs no
        confidence. The ids are the ones in ``speakers`` (the current numbering), so run it with the final cards of
        the episode. With ``nonpersons`` (``stt.tribes.nonperson_names``) a name of a tribe or a group ("Kalo") gets no
        print, except on the cards a person named (``keep``: ids of ``speakers.override.json``). Every print records
        its ``embedding_model`` (default: this process's, ``embedding_model_name``).
        """
        from stt.tribes import is_nonperson_name

        model = embedding_model or embedding_model_name()
        self.registry  # noqa: B018 - a v1 bank gets its person table before this episode's prints go
        earlier = {p["speaker"]: p for p in self.prints if p["episode"] == episode}
        earlier_pool = {p["speaker"]: p for p in self.ref_pool if p["episode"] == episode}
        # a speaker may cross MIN_SPEECH_S between runs (pool <-> print): its earlier entry of either kind passes the id
        earlier_all = {**earlier_pool, **earlier}
        self.data["prints"] = [p for p in self.prints if p["episode"] != episode]
        self.data["ref_pool"] = [p for p in self.ref_pool if p["episode"] != episode]
        self.data["conflicts"] = [c for c in self.data.get("conflicts", []) if c["episode"] != episode]
        added = 0
        pooled: set[str] = set()
        for s in speakers:
            speech_s = print_speech_s(s, records)
            identity = None if s.get("name") else s.get("identity")
            if not s.get("embedding") or speech_s < MIN_REF_SPEECH_S:
                continue
            pool = speech_s < MIN_SPEECH_S
            if identity:
                if not is_identity(identity):
                    continue
            elif not s.get("name") or not sure_name(s):
                continue
            elif (nonpersons is not None and s["id"] not in keep
                  and is_nonperson_name(s["name"], cast=cast, nonpersons=nonpersons)):
                log.info("voice bank: no print of %s %s: a tribe or a group, not a person", s["id"], s["name"])
                continue
            s["person_id"] = self.card_person(s, earlier_all.get(s["id"]),
                                              trusted=s["id"] in keep, aliases=_cast_spellings(s.get("name"), cast),
                                              cast=cast)
            card_model = str(s.get("embedding_model") or model)
            if pool:
                self.ref_pool.append({
                    "episode": episode, "speaker": s["id"], "person_id": s["person_id"],
                    "name": s.get("name") if not identity else None, "identity": identity,
                    "label_ru": s.get("label_ru") if not identity else None, "gender": s.get("gender"),
                    "speech_s": round(speech_s, 2), "embedding": s["embedding"], "embedding_model": card_model,
                    **({"stale": True} if s.get("embedding_stale") else {}),
                    "cues": s.get("cues"), "words": s.get("words"), "samples": reference_samples(s["id"], records),
                })
                pooled.add(s["id"])
                continue
            self.prints.append({
                "episode": episode, "speaker": s["id"], "person_id": s["person_id"],
                "name": s.get("name") if not identity else None,
                "identity": identity, "label_ru": s.get("label_ru") if not identity else None,
                "gender": s.get("gender"), "speech_s": round(speech_s, 2),
                "source": "identity" if identity else s.get("name_source") or "llm",
                "confidence": s.get("llm_confidence"), "embedding": s["embedding"], "embedding_model": card_model,
                **({"stale": True} if s.get("embedding_stale") else {}),
                "cues": s.get("cues"), "words": s.get("words"), "samples": reference_samples(s["id"], records),
            })
            added += 1
        printed = {p["speaker"] for p in self.prints if p["episode"] == episode} | pooled
        for s in speakers:  # cards without a print of their own: the id of a person the bank already knows
            if s["id"] not in printed:
                pid = self.card_person(s, None, allocate=False, aliases=_cast_spellings(s.get("name"), cast),
                                       cast=cast) \
                    if person_key(s) else None
                if pid:
                    s["person_id"] = pid
                else:
                    s.pop("person_id", None)
        for s in speakers:
            if s.get("voice_bank_conflict"):
                self.data["conflicts"].append({"episode": episode, "speaker": s["id"], "name": s.get("name"),
                                               **s["voice_bank_conflict"]})
        return added

    def _gather_people(self, with_pool: bool) -> list[dict[str, Any]]:
        """Per person: episodes, total speech and reference stretches (longest first), from ``prints`` and, with
        ``with_pool``, ``ref_pool`` entries (a pool-only person needs ``MIN_POOL_TOTAL_S`` of pooled speech)."""
        registry = self.registry
        by_id: dict[str, dict[str, Any]] = {}
        printed: set[str] = set()
        pooled_s: dict[str, float] = {}
        kinds = (("print", self.prints), ("pool", self.ref_pool)) if with_pool else (("print", self.prints),)
        for kind, items in kinds:
            for p in items:
                pid = self.canonical(p.get("person_id")) if is_person_id(p.get("person_id")) else None
                if pid is None or pid not in registry or person_key(p) is None:
                    continue
                person = by_id.get(pid)
                if person is None:
                    entry = registry[pid]
                    name = entry.get("display_name")
                    person = {"person_id": pid, "name": name, "identity": None if name else entry.get("identity"),
                              "label_ru": entry.get("label_ru") if name else None, "gender": entry.get("gender"),
                              "episodes": [], "speech_s": 0.0, "samples": []}
                    by_id[pid] = person
                if kind == "print":
                    printed.add(pid)
                else:
                    pooled_s[pid] = pooled_s.get(pid, 0.0) + float(p.get("speech_s") or 0)
                person["episodes"].append(p["episode"])
                person["speech_s"] += p.get("speech_s") or 0
                person["samples"] += [{"episode": p["episode"], **x} for x in p.get("samples", [])]
        people = [x for pid, x in by_id.items() if pid in printed or pooled_s.get(pid, 0.0) >= MIN_POOL_TOTAL_S]
        for person in people:
            person["episodes"] = sorted(set(person["episodes"]))
            person["samples"].sort(key=lambda x: -(x["end"] - x["start"]))
        return sorted(people, key=lambda x: -x["speech_s"])

    def people(self) -> list[dict[str, Any]]:
        """Per person (``person_id``; name, else identity): episodes, total speech and the reference stretches, longest
        first. Prints only (recognition); ``reference_people`` adds the ``ref_pool``."""
        return self._gather_people(with_pool=False)

    def reference_people(self) -> list[dict[str, Any]]:
        """``people`` for cloning references: prints and ``ref_pool`` entries together, per person.

        A person counts with at least one print, or with ``MIN_POOL_TOTAL_S`` of pooled speech over the episodes
        (somebody heard 7 s in two episodes); ``speech_s``, ``episodes`` and ``samples`` cover both kinds."""
        return self._gather_people(with_pool=True)

    def person_entries(self, pid: str | None, key: str) -> list[dict[str, Any]]:
        """A person's prints and ``ref_pool`` entries (by person id, else by name or identity)."""
        items = [*self.prints, *self.ref_pool]
        if pid:
            return [p for p in items if is_person_id(p.get("person_id")) and self.canonical(p["person_id"]) == pid]
        return [p for p in items if same_key(person_key(p) or "", key, self.merge_identities)]


def attach_matches(speakers: list[dict[str, Any]], bank: VoiceBank, episode: str) -> None:
    """Store the evidence-level matches of every cluster in ``voice_bank`` (top 2 names)."""
    for s in speakers:
        if not s.get("embedding"):
            continue
        matches = [m for m in bank.match(s["embedding"], episode) if m["score"] >= EVIDENCE][:2]
        if matches:
            s["voice_bank"] = matches
        else:
            s.pop("voice_bank", None)


def resolve(speakers: list[dict[str, Any]], merge: bool = True) -> list[str]:
    """After LLM naming: fill unnamed clusters from strong matches, flag contradicted ones. ``merge`` off
    (``voice_bank.merge_identities``: anime) names nobody by voice; contradictions are still flagged."""
    notes = []
    for s in speakers:
        matches = s.get("voice_bank") or []
        s.pop("voice_bank_conflict", None)
        if not matches or matches[0]["score"] < STRONG:
            continue
        top = matches[0]
        clear = len(matches) < 2 or top["score"] - matches[1]["score"] >= MARGIN
        if not s.get("name"):
            if clear and merge:
                s.update(name=top["name"], label_ru=top.get("label_ru") or s.get("label_ru"),
                         name_source="voice_bank",
                         name_evidence=f"voice bank: {top['score']:.2f} with {top['speaker']} of {short(top['episode'])}")
                if s.get("gender") not in ("male", "female") and top.get("gender") in ("male", "female"):
                    s.update(gender=top["gender"], gender_source="voice_bank")
                notes.append(f"{s['id']} named {top['name']} by voice ({top['score']:.2f})")
        elif not same_person(s["name"], top["name"]) and clear:
            s["voice_bank_conflict"] = {"bank_name": top["name"], "score": top["score"],
                                        "bank_episode": top["episode"], "bank_speaker": top["speaker"]}
            notes.append(f"{s['id']} is {s['name']} by the transcript but sounds like {top['name']} "
                         f"of {short(top['episode'])} ({top['score']:.2f})")
    return notes


def resolve_identities(speakers: list[dict[str, Any]], bank: VoiceBank, episode: str,
                       records: list[dict[str, Any]], *, pool_short: bool = True) -> list[str]:
    """Give every unnamed, single-voice cluster with enough speech a season identity ("V03"); returns log notes.

    Well-heard clusters (``MIN_SPEECH_S``) go first, longest first, so the main voices keep their numbering; then,
    with ``pool_short`` and ``merge_identities``, the short ones (``MIN_REF_SPEECH_S`` .. ``MIN_SPEECH_S``), whose
    entries land in the ``ref_pool`` and add up over episodes into a cloning clip. With ``merge_identities`` off
    (anime) a short cluster gets no identity: nothing would ever join it to another episode.

    The identity of the closest entry of another episode is taken when the match is strong and clear (like a name in
    ``resolve``); a short cluster, or a match known only from pool entries, needs ``POOL_IDENTITY_STRONG``, and a pool
    entry of the opposite gender never matches. Else the cluster gets the identity this episode's earlier run issued
    for the same voice, else a new one. Two clusters of one episode never share an identity. Earlier ``identity``
    fields are dropped first, on every card, so a rerun starts clean.
    """
    from stt.speakers import _is_mixed

    for s in speakers:
        s.pop("identity", None)
        s.pop("identity_evidence", None)
        s.pop("identity_pool", None)

    def speech(card: dict[str, Any]) -> float:
        return print_speech_s(card, records)

    def _clear_match(matches: list[dict[str, Any]], need: float) -> dict[str, Any] | None:
        if not matches:
            return None
        top = matches[0]
        if top["score"] >= need and (len(matches) < 2 or top["score"] - matches[1]["score"] >= MARGIN):
            return top
        return None

    candidates = [s for s in speakers
                  if s.get("cues") and not s.get("name") and s.get("embedding") and not _is_mixed(s)
                  and not (s.get("same_as") and s["same_as"] != s["id"])]
    with_pool = pool_short and bank.merge_identities
    eligible = sorted((s for s in candidates if speech(s) >= MIN_SPEECH_S), key=lambda c: -speech(c))
    if with_pool:
        eligible += sorted((s for s in candidates if MIN_REF_SPEECH_S <= speech(s) < MIN_SPEECH_S),
                           key=lambda c: -speech(c))
    model = embedding_model_name()
    # this episode's earlier run, prints and pool entries (a cluster may cross MIN_SPEECH_S between runs)
    earlier = [(pool, p) for pool, items in ((False, bank.prints), (True, bank.ref_pool))
               for p in _same_space([p for p in items if p["episode"] == episode and not p.get("name")
                                     and is_identity(p.get("identity"))], model)]
    taken: set[str] = set()
    notes = []
    for s in eligible:
        short_cluster = speech(s) < MIN_SPEECH_S
        gender = s.get("gender")
        known_gender = gender if gender in ("male", "female") else None
        matched: dict[str, Any] | None = None
        if bank.merge_identities:  # merge off: a voice is never another episode's identity by sound
            if not short_cluster:
                # prints first: a short ref_pool entry never breaks MARGIN for an established print identity
                print_matches = [m for m in bank.match_identities(s["embedding"], episode, include_pool=False)
                                 if m["identity"] not in taken]
                matched = _clear_match(print_matches, STRONG)
                if matched is None and pool_short:
                    pool_matches = [m for m in bank.match_identities(s["embedding"], episode, include_pool=True,
                                                                     gender=gender, strict_gender=True)
                                    if m["identity"] not in taken]
                    matched = _clear_match(pool_matches, POOL_IDENTITY_STRONG)
            else:
                pool_matches = [m for m in bank.match_identities(s["embedding"], episode, include_pool=True,
                                                                 gender=gender, strict_gender=True)
                                if m["identity"] not in taken]
                matched = _clear_match(pool_matches, POOL_IDENTITY_STRONG)
        if matched is not None:
            identity = matched["identity"]
            evidence = f"voice bank: {matched['score']:.2f} with {matched['speaker']} of {short(matched['episode'])}"
        else:
            probe = _unit(s["embedding"])
            own: list[tuple[float, str]] = []
            for pool, p in earlier:
                if p["identity"] in taken:
                    continue
                if (short_cluster or pool) and known_gender and p.get("gender") in ("male", "female") \
                        and p["gender"] != known_gender:
                    continue
                score = float(probe @ _unit(p["embedding"]))
                if score >= (POOL_IDENTITY_STRONG if short_cluster or pool else STRONG):
                    own.append((score, p["identity"]))
            if own:  # the same voice as in the last run of this episode: keep its id
                identity = max(own, key=lambda x: x[0])[1]
            else:
                identity = bank.new_identity()
            evidence = "a new voice of the season"
        taken.add(identity)
        s.update(identity=identity, identity_evidence=evidence)
        if short_cluster:
            s["identity_pool"] = True  # pool-only card: kept out of SeasonVoices / core_people
        notes.append(f"{s['id']} is the voice {identity} ({evidence})")
    return notes


def recheck(bank: VoiceBank) -> list[dict[str, Any]]:
    """Prints whose voice more other episodes know under another name (in at least MIN_SUPPORT, with a
    similarity of RECHECK_SCORE or more); relatives with one surname are never renamed into each other."""
    suggestions: list[dict[str, Any]] = []
    if not bank.merge_identities:  # people are never renamed into each other by voice
        return suggestions
    named = [p for p in bank.prints if p.get("name")]  # identities have no name to suggest or to suggest against
    for p in named:
        probe = _unit(p["embedding"])
        groups: list[dict[str, Any]] = []
        for q in named:
            if q["episode"] == p["episode"] or print_model(q) != print_model(p):  # other spaces do not compare
                continue
            score = float(probe @ _unit(q["embedding"]))
            group = next((g for g in groups if same_person(g["name"], q["name"])), None)
            if group is None:
                group = {"name": q["name"], "label_ru": q.get("label_ru"), "episodes": set(), "score": 0.0}
                groups.append(group)
            elif len(q["name"]) > len(group["name"]):
                group.update(name=q["name"], label_ru=q.get("label_ru") or group["label_ru"])
            if score >= STRONG:
                group["episodes"].add(q["episode"])
            group["score"] = max(group["score"], score)
        own = next((len(g["episodes"]) for g in groups if same_person(g["name"], p["name"])), 0)
        others = [g for g in groups if not same_person(g["name"], p["name"])]
        if not others:
            continue
        best = max(others, key=lambda g: (len(g["episodes"]), g["score"]))
        if relatives(p["name"], best["name"]) or best["score"] < RECHECK_SCORE:
            continue
        if len(best["episodes"]) >= MIN_SUPPORT and len(best["episodes"]) > own:
            suggestions.append({"episode": p["episode"], "speaker": p["speaker"], "name": p["name"],
                                "suggested": best["name"], "label_ru": best["label_ru"],
                                "support": len(best["episodes"]), "own_support": own,
                                "score": round(best["score"], 3)})
    return suggestions


def write_overrides(bank: VoiceBank, suggestions: list[dict[str, Any]]) -> list[Path]:
    """Add the renames to each episode's speakers.override.json (manual entries win)."""
    written = []
    for episode in sorted({s["episode"] for s in suggestions}):
        path = bank.path.parent / episode / "speakers.override.json"
        overrides = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        for s in suggestions:
            if s["episode"] == episode and s["speaker"] not in overrides:
                overrides[s["speaker"]] = {"name": s["suggested"], "label_ru": s["label_ru"],
                                           "name_source": "voice_bank_recheck"}
        path.write_text(json.dumps(overrides, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        written.append(path)
    return written


class SegmentEmbedder:
    """WeSpeaker embedding of an audio stretch, in the space of pyannote community-1's cluster prints."""

    def __init__(self, device: str = "cuda") -> None:
        from stt.refine_speakers import WespeakerTorch, runtime_checkpoint

        self.runtime = WespeakerTorch("resnet293-ft", device) if runtime_checkpoint() else None
        if self.runtime is not None:
            return
        import glob as globlib

        import torch
        from pyannote.audio import Inference, Model

        cache = Path.home() / ".cache/huggingface/hub/models--pyannote--speaker-diarization-community-1"
        found = sorted(globlib.glob(str(cache / "snapshots" / "*" / "embedding")))
        if not found:
            raise RuntimeError("pyannote community-1 is not downloaded; run a transcription first")
        self._torch = torch
        self.inference = Inference(Model.from_pretrained(found[-1]), window="whole", device=torch.device(device))

    def __call__(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if self.runtime is not None:
            if sample_rate != 16_000:
                from math import gcd
                from scipy.signal import resample_poly

                common = gcd(sample_rate, 16_000)
                audio = resample_poly(audio, 16_000 // common, sample_rate // common)
            return self.runtime(audio)
        vector = self.inference({"waveform": self._torch.from_numpy(np.ascontiguousarray(audio))[None],
                                 "sample_rate": sample_rate})
        return _unit(list(np.asarray(vector).ravel()))


def solo_stretches(turns: list[dict[str, Any]], min_s: float = 1.5) -> list[tuple[str, float, float]]:
    """(speaker, start, end) of every stretch of a turn that no other speaker's turn overlaps."""
    ordered = sorted(turns, key=lambda t: t["start"])
    longest = max((t["end"] - t["start"] for t in ordered), default=0.0)
    stretches = []
    for i, turn in enumerate(ordered):
        pieces = [(turn["start"], turn["end"])]
        for other in ordered:
            if other["start"] >= turn["end"]:
                break
            if other["speaker"] == turn["speaker"] or other["end"] <= turn["start"] or \
                    other["start"] < turn["start"] - longest:
                continue
            pieces = [part for a, b in pieces for part in ((a, min(b, other["start"])), (max(a, other["end"]), b))
                      if part[1] > part[0]]
        stretches += [(turn["speaker"], a, b) for a, b in pieces if b - a >= min_s]
    return stretches


def cluster_prints(turns: list[dict[str, Any]], audio: np.ndarray, embed: "SegmentEmbedder", rate: int = 16_000,
                   max_piece_s: float = 10.0) -> dict[str, list[float]]:
    """A print per diarized speaker, as pyannote community-1 gives its clusters: the length-weighted
    mean embedding of the speaker's solo stretches (for diarizers without prints, e.g. DiariZen).
    On S29E05 these match pyannote's own prints of the same clusters at 0.99 (median, min 0.88)."""
    sums: dict[str, np.ndarray] = {}
    for speaker, start, end in solo_stretches(turns):
        piece = audio[int(start * rate):int(min(end, start + max_piece_s) * rate)]
        vector = embed(piece, rate) * min(end - start, max_piece_s)
        sums[speaker] = sums.get(speaker, 0) + vector
    return {speaker: [round(float(x), 6) for x in _unit(list(total))] for speaker, total in sums.items()}


def person_embedding(episode_dir: Path, speaker: str, records: list[dict[str, Any]],
                     embed: "Callable[[np.ndarray, int], np.ndarray]") -> list[float] | None:
    """A print for a speaker the diarizer has no cluster for (a person the subtitles name): the length-weighted mean
    embedding of the speaker's longest solo cues (``PRINT_MAX_S`` of audio at most), as ``cluster_prints`` does for
    clusters. None without the episode's audio or a long enough cue."""
    import soundfile as sf

    audio_path = episode_dir / "audio.wav"
    if not audio_path.exists():
        return None
    source = episode_dir / "source.json"  # the audio starts at the media offset of a test piece
    offset = float(json.loads(source.read_text(encoding="utf-8")).get("start") or 0.0) if source.exists() else 0.0
    pieces = sorted(((r["start"] / 1000 - offset, r["end"] / 1000 - offset) for r in records
                     if r.get("speaker") == speaker and not r.get("overlap") and not r.get("ocr")
                     and (r["end"] - r["start"]) / 1000 >= MIN_PIECE_S), key=lambda p: p[0] - p[1])
    if not pieces:
        return None
    audio, rate = sf.read(str(audio_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    total: np.ndarray | float = 0.0
    used = 0.0
    for start, end in pieces:
        end = min(end, start + 10.0)
        if start < 0 or used >= PRINT_MAX_S:
            continue
        total = total + embed(audio[int(start * rate):int(end * rate)], rate) * (end - start)
        used += end - start
    return [round(float(x), 6) for x in _unit(list(total))] if used else None


def refresh_episode(bank_path: Path, episode_dir: Path, device: str = "cuda",
                    embed: "Callable[[np.ndarray, int], np.ndarray] | None" = None, *,
                    merge_identities: bool = True) -> int:
    """Rebuild the bank's prints of one episode from its final ``speakers.json`` / ``subs.en.json`` (after the season
    voices stage, which renumbers the speakers and gives every person one speaker). Returns the number of prints.
    A card marked ``embedding_stale`` (the season voices gave the person other words than its first-pass cluster)
    gets a print from its own cues as well.

    Every named speaker (or speaker with an identity) with enough speech and a sure name gets a print, also the people only the subtitles or the
    season voices name. A speaker without an embedding gets one from its cues' audio (the model loads only then; an
    earlier print of the same name, id and cue count is reused). The episode's earlier prints are replaced, so a
    rerun never doubles them and no print keeps an id of the first pass. ``speakers.json`` is not touched.
    """
    speakers = json.loads((episode_dir / "speakers.json").read_text(encoding="utf-8"))
    records = json.loads((episode_dir / "subs.en.json").read_text(encoding="utf-8"))
    bank = VoiceBank.load(bank_path, merge_identities=merge_identities)
    model = embedding_model_name(embed)
    earlier = [p for p in (*bank.prints, *bank.ref_pool)
               if p["episode"] == episode_dir.name and print_model(p) == model]
    for s in speakers:
        key = person_key(s)
        stale = bool(s.get("embedding_stale"))
        card_model = str(s.get("embedding_model") or DEFAULT_EMBEDDING_MODEL)
        if key is None or not (is_identity(key) or sure_name(s)) or print_speech_s(s, records) < MIN_REF_SPEECH_S:
            continue
        if s.get("embedding") and not stale and card_model == model:
            s.setdefault("embedding_model", card_model)
            continue
        # an earlier print of the same speaker and lines; for a stale card only a fresh one made from these very words
        kept = next((p for p in earlier if not p.get("stale") and p["speaker"] == s["id"]
                     and same_key(person_key(p) or "", key, merge_identities) and p.get("cues") == s.get("cues")
                     and (p.get("words") == s.get("words") if stale else p.get("words") in (None, s.get("words")))),
                    None)
        if kept is not None:
            s["embedding"] = kept["embedding"]
            s["embedding_model"] = model
            s.pop("embedding_stale", None)
            continue
        if embed is None:
            embed = SegmentEmbedder(device)
            model = embedding_model_name(embed)
        fresh = person_embedding(episode_dir, s["id"], records, embed)
        if fresh is not None:
            s["embedding"] = fresh
            s["embedding_model"] = model
            s.pop("embedding_stale", None)
        elif s.get("embedding"):  # stale or another model: keep the old print with its real model so it is not mislabeled
            s["embedding_model"] = card_model
            log.warning("%s: no fresh print for %s (no audio or no long cue); the old one stays", episode_dir.name, key)
        else:
            s["embedding"] = None
            log.warning("%s: no print for %s (no audio or no long cue)", episode_dir.name, key)
    added = bank.add_episode(episode_dir.name, speakers, records, embedding_model=model)
    bank.save()
    log.info("voice bank: %d prints from %s, %d in %s", added, episode_dir.name, len(bank.prints), bank.path)
    return added


def _words(episode_dir: Path, start: float, end: float) -> str | None:
    """Aligned words whose middle falls inside the stretch (exact text for a voice-cloning reference)."""
    path = episode_dir / "words.json"
    if not path.exists():
        return None
    words = json.loads(path.read_text(encoding="utf-8"))
    picked = [w["text"] for w in words if start <= (w["start"] + w["end"]) / 2 <= end]
    return " ".join(picked) or None


def _safe_name(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name).strip("_") or "speaker"


def _episode_media(episode_dir: Path) -> tuple[str, int]:
    """The episode's video and its audio stream (``source.json``: ``media``, ``audio_stream`` when not the first,
    the stream ``stt.transcribe`` decoded for the show's language)."""
    source = json.loads((Path(episode_dir) / "source.json").read_text(encoding="utf-8"))
    return source["media"], int(source.get("audio_stream") or 0)


def _episode_stream(episode_dir: Path) -> int | None:
    """The audio stream the episode's ``audio.wav`` was decoded from (``source.json["audio_stream"]``; 0 when it
    names none), None when there is no readable ``source.json``."""
    try:
        source = json.loads((Path(episode_dir) / "source.json").read_text(encoding="utf-8"))
        return int(source.get("audio_stream") or 0) if isinstance(source, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _reference_streams(root: Path, ref: dict[str, Any]) -> dict[str, int]:
    """``{episode: audio stream}`` of every episode an automatic reference was cut from (its episode, and the
    pieces of a clip stitched across episodes), as the episodes' ``source.json`` say now; an episode without one
    (moved, deleted) is left out: nothing tells its stream."""
    episodes = [str(ref["episode"])] if ref.get("episode") else []
    episodes += [str(p["episode"]) for p in ref.get("piece_sources") or [] if isinstance(p, dict) and p.get("episode")]
    found = {episode: _episode_stream(root / episode) for episode in dict.fromkeys(episodes)}
    return {episode: stream for episode, stream in found.items() if stream is not None}


def _recorded_streams(ref: dict[str, Any]) -> dict[str, int]:
    """``{episode: audio stream}`` a reference recorded when it was cut (``audio_stream`` of its episode,
    ``audio_stream`` of each of its ``piece_sources``); a missing field (a clip of the first stream, or from before
    streams were recorded) is 0."""
    recorded: dict[str, int] = {}
    if ref.get("episode"):
        recorded[str(ref["episode"])] = int(ref.get("audio_stream") or 0)
    for piece in ref.get("piece_sources") or []:
        if isinstance(piece, dict) and piece.get("episode"):
            recorded[str(piece["episode"])] = int(piece.get("audio_stream") or 0)
    return recorded


def reference_stream_change(root: Path, ref: dict[str, Any]) -> str | None:
    """Why an automatic reference no longer matches the audio its episodes are decoded from now (e.g.
    ``"S01E01 a:0 -> a:1"``), else None. Clips made by hand (``source: "manual"``) are never judged here."""
    if ref.get("source") == "manual" or ref.get("manual"):
        return None
    recorded = _recorded_streams(ref)
    changes = [f"{short(episode)} a:{recorded.get(episode, 0)} -> a:{now}"
               for episode, now in _reference_streams(root, ref).items() if recorded.get(episode, 0) != now]
    return ", ".join(changes) or None


def _stream_fields(root: Path, best: dict[str, Any]) -> dict[str, Any]:
    """The audio-stream fields of a new reference: ``audio_stream`` of its episode and of each piece of a clip
    stitched across episodes, written only when not the first (references of single-stream videos stay as before)."""
    fields: dict[str, Any] = {}
    stream = _episode_stream(root / str(best["episode"]))
    if stream:
        fields["audio_stream"] = stream
    if best.get("cross_episode"):
        fields["piece_sources"] = [
            {**piece, **({"audio_stream": n} if (n := _episode_stream(root / str(piece["episode"]))) else {})}
            for piece in best["piece_sources"]]
    return fields


def _read_stream(media: str, stream: int, start: float, duration: float, rate: int, channels: int) -> np.ndarray:
    """``_read_media`` of audio stream ``stream`` (the first stream keeps the old five-argument call)."""
    if stream:
        return _read_media(media, start, duration, rate, channels, stream)
    return _read_media(media, start, duration, rate, channels)


def _read_media(media: str, start: float, duration: float, rate: int, channels: int, stream: int | None = None,
                language: str | None = None) -> np.ndarray:
    """(channels, n) float32 samples of a stretch of the original video's audio: audio stream ``stream``
    (``0:a:<stream>``), else with ``language`` the stream in that language (``stt.audio.select_audio_stream``),
    else the first. An explicit ``stream`` wins over ``language``, as in ``stt.audio.load_audio``."""
    from stt.audio import audio_stream_index
    from utils.ffmpeg import ffmpeg_exe

    if stream is None:
        stream = audio_stream_index(media, language) if language else 0
    raw = subprocess.run([ffmpeg_exe(), "-v", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", media,
                          "-map", f"0:a:{stream}", "-vn", "-ac", str(channels), "-ar", str(rate), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, channels).T


def locate_person(episode_dir: Path, key: str, speaker: str,
                  person_id: str | None = None) -> tuple[set[str], str, str]:
    """Where a person speaks in an episode: (speaker ids, cues file, speakers file).

    A print carries the speaker id of the first pass, but the season voices stage (``stt.season_voices``)
    renumbers the speakers of the current files. So the person is found by ``person_id`` (when given), else by name
    (or identity) among the current cards without another person id; without a card of that person the first-pass
    files (``*.before_voices.json``) are read with the print's id.
    """
    speakers_path = episode_dir / "speakers.json"
    if speakers_path.exists():
        cards = json.loads(speakers_path.read_text(encoding="utf-8"))
        ids = {s["id"] for s in cards if person_id and s.get("person_id") == person_id}
        if not ids:
            ids = {s["id"] for s in cards if person_key(s) and same_key(person_key(s) or "", key)
                   and not (person_id and is_person_id(s.get("person_id")) and s["person_id"] != person_id)}
        if ids:
            return ids, "subs.en.json", "speakers.json"
    first = ("subs.en" + FIRST_PASS + ".json", "speakers" + FIRST_PASS + ".json")
    if all((episode_dir / f).exists() for f in first):
        return {speaker}, first[0], first[1]
    return {speaker}, "subs.en.json", "speakers.json"


def other_voice_seconds(episode_dir: Path, speaker: str | Collection[str], start: float, end: float,
                        speakers_file: str = "speakers.json") -> float:
    """Seconds of other diarized speakers inside the stretch (overlapping speech included), measured on the
    diarization the episode's speakers came from (``stt.season_voices.active_diarization_file``)."""
    from stt.season_voices import active_diarization_file

    speakers_path = episode_dir / speakers_file
    if not speakers_path.exists():
        return 0.0
    # a person made of several clusters (stt.season_voices) lists them in "diarizer_labels"
    labels = {s["id"]: {*(s.get("diarizer_labels") or []), s.get("diarizer_label")}
              for s in json.loads(speakers_path.read_text(encoding="utf-8"))}
    own = {label for sid in ({speaker} if isinstance(speaker, str) else set(speaker))
           for label in labels.get(sid, {None})}
    own_labels = {str(label) for label in own if label is not None}
    found = active_diarization_file(episode_dir, own_labels or None)
    if found is None and own_labels:  # season-voice states ("P:Name") are in no diarization: any active one
        found = active_diarization_file(episode_dir)
    if found is None:
        return 0.0
    turns = json.loads(found.read_text(encoding="utf-8"))["turns"]
    return sum(max(0.0, min(end, t["end"]) - max(start, t["start"])) for t in turns if t["speaker"] not in own)


def _window_scores(embed: "SegmentEmbedder", audio: np.ndarray, rate: int, prints: list[np.ndarray],
                   window: float = 3.0, hop: float = 1.5) -> list[float]:
    size, step = int(window * rate), int(hop * rate)
    starts = range(0, max(1, len(audio) - size + 1), step)
    return [max(float(embed(audio[i:i + size], rate) @ p) for p in prints) for i in starts]


def vocal_rejection(vocals: np.ndarray, rate: int) -> str | None:
    """Reject broken or almost silent vocals before embedding; also checks old exported WAVs.

    Audio is mono or channels-first. A high frame percentile tolerates pauses and the export's
    trailing silence without allowing a few isolated peaks to rescue an otherwise quiet clip.
    """
    if (rate <= 0 or vocals.ndim not in (1, 2) or vocals.size == 0
            or not np.isfinite(vocals).all()):
        return "broken"
    mono = vocals.astype(np.float64)
    if mono.ndim == 2:
        mono = mono.mean(axis=0)
    size = max(1, round(0.05 * rate))
    if len(mono) < size:
        return "broken"
    frames = mono[:len(mono) // size * size].reshape(-1, size)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    if float(np.percentile(rms, 90)) < 10 ** (MIN_VOCAL_RMS_DB / 20):
        return "quiet"
    return None


def load_rejected(out_dir: Path) -> list[dict[str, Any]]:
    path = out_dir / "rejected.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def reject_reference(out_dir: Path, key: str) -> dict[str, Any] | None:
    """Mark a person's current clip as rejected (``rejected.json``); the next export picks another."""
    index = json.loads((out_dir / "references.json").read_text(encoding="utf-8"))
    current = next((r for r in index if person_key(r) == key), None)
    if current is None or current.get("source") == "manual":  # a hand-made clip is removed, not rejected
        return None
    rejected = load_rejected(out_dir)
    marks = [(current["episode"], current["start"])]
    # a cross-episode clip: every piece, so the next export cannot stitch the same pieces again
    marks += [(p["episode"], p["start"]) for p in current.get("piece_sources") or []
              if isinstance(p, dict) and "episode" in p and "start" in p]
    seen: set[tuple[str, float]] = set()
    for episode, start in marks:
        if (episode, round(float(start), 2)) in seen:
            continue
        seen.add((episode, round(float(start), 2)))
        rejected.append({"name": key, "episode": episode, "start": start})
    write_text_atomic(out_dir / "rejected.json", json.dumps(rejected, ensure_ascii=False, indent=1) + "\n")
    return current


def references_dir(bank_path: Path) -> Path:
    """The folder of a season's clips next to its bank (``Season 20.voices.json`` -> ``Season 20.references``)."""
    return bank_path.with_name(bank_path.name.replace(".voices.json", ".references"))


def load_json_list(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def load_manual(out_dir: Path) -> list[dict[str, Any]]:
    """Hand-made clips (``manual.json``): entries of the clip index that no export may replace."""
    return load_json_list(out_dir / "manual.json")


def has_manual(manual: list[dict[str, Any]], key: str, person_id: str | None = None,
               bank: "VoiceBank | None" = None) -> bool:
    """Whether a person (key, and ``person_id`` when known) has a hand-made clip (``find_entry``)."""
    if not key and not person_id:
        return False
    wanted: dict[str, Any] = {"person_id": person_id} if person_id else {}
    if key:
        wanted["identity" if is_identity(key) else "name"] = key
    return find_entry(manual, wanted, bank) is not None


def write_index(out_dir: Path, auto: list[dict[str, Any]], bank: "VoiceBank | None" = None) -> list[dict[str, Any]]:
    """Write ``references.json``: the automatic entries plus the manual ones, which win for their person.

    Always the last file a clip change writes: stt.run compares its time to decide which episodes to voice again.
    """
    manual = load_manual(out_dir)
    index = [r for r in auto if r.get("source") != "manual"
             and not has_manual(manual, person_key(r) or "", r.get("person_id"), bank)]
    index += [{k: v for k, v in m.items() if k != "replaced"} for m in manual]
    index.sort(key=lambda r: (person_key(r) or "", r.get("person_id") or ""))
    write_if_changed(out_dir / "references.json", json.dumps(index, ensure_ascii=False, indent=1) + "\n")
    return index


def clip_stem(key: str, person_id: str | None, existing: list[dict[str, Any]], *,
              suffix: str = "", bank: "VoiceBank | None" = None) -> str:
    """Filename stem for a person's reference clip: ``<safe_name><suffix>`` normally, or
    ``<safe_name>_<person_id><suffix>`` when another person (different ``person_id``) already owns that filename."""
    base = f"{_safe_name(key)}{suffix}"
    if not is_person_id(person_id):
        return base
    canon = bank.canonical(person_id) if bank is not None else person_id

    def _entry_pid(entry: dict[str, Any]) -> str | None:
        raw = entry.get("person_id")
        if not is_person_id(raw):
            return None
        return bank.canonical(raw) if bank is not None else raw

    own = find_entry(existing, {"person_id": canon, "name": key}, bank)
    if own is not None and own.get("wav"):
        own_wav = str(own["wav"])
        own_stem = Path(own_wav).stem
        if (not suffix or own_stem.endswith(suffix)) and not any(
                e is not own and e.get("wav") == own_wav and _entry_pid(e) not in (None, canon) for e in existing):
            return own_stem
    default_wav = f"{base}.wav"
    taken = any(
        e.get("wav") == default_wav and (
            (_entry_pid(e) is not None and _entry_pid(e) != canon)
            or (_entry_pid(e) is None and not same_key(person_key(e) or "", key))
        )
        for e in existing
    )
    return f"{_safe_name(key)}_{canon}{suffix}" if taken else base


def load_missing(out_dir: Path) -> dict[str, dict[str, int]]:
    """``{person: why no clip}`` recorded by the last exports (``missing.json``)."""
    path = out_dir / "missing.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _plural(n: int, one: str, few: str, many: str) -> str:
    if 10 < n % 100 < 15:
        return many
    return one if n % 10 == 1 else few if 2 <= n % 10 <= 4 else many


def reason_text(why: dict[str, int]) -> str:
    """One Russian sentence for a ``missing.json`` entry, e.g. "55 кандидатов: в 40 рядом звучат другие голоса,
    в 15 голос не похож"."""
    stretches = int(why.get("stretches", 0))
    if why.get("wrong_model"):
        return "отпечатки голоса в банке от другой модели (нужно обновить отпечатки эпизодов)"
    if not why.get("episodes"):
        return "в банке нет эпизодов с аудио и репликами этого человека"
    if not stretches:
        n = int(why["episodes"])
        text = (f"нет ни одного отрезка в {SAMPLE_MIN_S:.0f}-{SAMPLE_MAX_S:.0f} секунд, где человек говорит один "
                f"(просмотрено {n} {_plural(n, 'эпизод', 'эпизода', 'эпизодов')})")
        text += ", склейка коротких кусков тоже не прошла" if why.get("stitched_failed") else ""
        details = []
        if why.get("quiet"):
            details.append("после очистки голос слишком тихий или отсутствует")
        if why.get("broken"):
            details.append("аудио повреждено или пустое")
        if details:
            text += ": " + "; ".join(details)
        return text
    parts = []
    if why.get("rejected"):
        parts.append(f"{why['rejected']} отклонено вручную")
    for key, text in (("other_voices", "рядом звучат другие голоса"), ("low_score", "голос не похож на человека"),
                      ("noisy", "после очистки от музыки часть записи не похожа на человека"),
                      ("quiet", "после очистки голос слишком тихий или отсутствует"),
                      ("broken", "аудио повреждено или пустое"),
                      ("unchecked", "не проверено")):
        if why.get(key):
            parts.append(f"в {why[key]} {text}" if key != "unchecked" else f"{why[key]} {text}")
    if why.get("stitched_failed"):
        parts.append("склейка коротких кусков тоже не прошла")
    word = _plural(stretches, "кандидат", "кандидата", "кандидатов")
    return f"{stretches} {word}" + (": " + ", ".join(parts) if parts else "")


def clip_states(bank_path: Path, out_dir: Path | None = None) -> list[dict[str, Any]]:
    """One row per person of the bank (and per person with a hand-made clip outside it) for a table.

    ``state``: "manual" / "auto" / "missing"; clips carry ``wav`` (path), ``text``, ``episode``, ``score``,
    ``music_db``; "missing" rows carry ``reasons`` (counts) and ``reason_ru`` (one sentence). Cheap: reads
    json files only.
    """
    out_dir = out_dir or references_dir(bank_path)
    bank = VoiceBank.load(bank_path)
    index = load_json_list(out_dir / "references.json")
    missing = load_missing(out_dir)
    rows: list[dict[str, Any]] = []
    people = bank.reference_people()  # pool-only people get clips too
    found = [find_entry(index, p, bank) for p in people]
    extra = [r for r in index if not any(r is f for f in found) and person_key(r)
             and find_entry(people, r, bank) is None]
    for person, ref in [*zip(people, found), *(({}, r) for r in extra)]:
        key = person_key(person) or person_key(ref) or ""
        known = ref or person
        pid = person.get("person_id") or (ref or {}).get("person_id")
        row: dict[str, Any] = {"name": None if is_identity(key) else key, "identity": key if is_identity(key) else None,
                               "label_ru": known.get("label_ru"), "gender": known.get("gender"),
                               "speech_s": round(person.get("speech_s", 0.0), 1),
                               **({"person_id": pid} if pid else {})}
        if ref:
            row.update(state="manual" if ref.get("source") == "manual" else "auto", wav=str(out_dir / ref["wav"]),
                       text=ref.get("text"), episode=ref.get("episode"), start=ref.get("start"), score=ref.get("score"),
                       music_db=ref.get("music_db"), duration=ref.get("duration"))
            row.update({k: ref[k] for k in ("degraded", "acoustic_flags", "cross_episode") if ref.get(k)})
        else:
            why = next((v for k, v in missing.items() if same_key(k, key)), None)
            row.update(state="missing", reasons=why, reason_ru=reason_text(why) if why else None)
        rows.append(row)
    return rows


Place = tuple[str, Path, set[str], str, str, list[dict[str, Any]], float]


def _join_probe(parts: list[tuple[np.ndarray, int]]) -> tuple[np.ndarray, int]:
    """Audio pieces (each with its rate) joined with ``SAMPLE_GAP_S`` of silence at the first piece's rate."""
    rate = parts[0][1]
    joined: list[np.ndarray] = []
    for audio, sr in parts:
        if sr != rate:
            import soxr

            audio = soxr.resample(audio, sr, rate).astype(audio.dtype, copy=False)
        joined += [audio, np.zeros(int(SAMPLE_GAP_S * rate), dtype=audio.dtype)]
    return np.concatenate(joined[:-1]), rate


def cross_episode_stitched_sample(places: list[Place], prints: list[np.ndarray], rejected: set[tuple[str, float]],
                                  embed: "Callable[[np.ndarray, int], np.ndarray]",
                                  audio_cache: dict[str, tuple[np.ndarray, int]], *,
                                  acoustic: dict[str, dict[str, Any] | None] | None = None,
                                  min_s: float = SAMPLE_MIN_S, max_s: float = SAMPLE_MAX_S,
                                  piece_min_s: float = MIN_PIECE_S) -> dict[str, Any] | None:
    """A clip stitched from one person's short solo cues of two or more episodes (``None`` if none can be made).

    For somebody heard only briefly per episode (``VoiceBank.ref_pool``). Every cue of ``piece_min_s`` or more
    (solo, no burned-in caption, not rejected, no other diarized voice inside) is scored on its own against
    ``prints`` (the clean cloning centroid) and must reach ``MIN_SAMPLE_SCORE``; hard-radio cues (``acoustic``: the
    episodes' ``acoustic.json``) are left out when the clean ones are enough. The best (likeness minus radio penalty,
    longer first) are taken, one from each of the two best episodes first, until ``min_s``..``max_s`` of speech.

    The candidate has ``episode`` / ``speaker`` of the episode giving the most seconds, ``pieces`` (media seconds),
    ``piece_sources`` (episode, speaker, start, end, text per piece), ``cross_episode`` and ``score``: the likeness of
    the pieces joined."""
    if len(places) < 2:
        return None
    acoustic = acoustic or {}
    found: list[dict[str, Any]] = []
    seen: set[tuple[str, float, float]] = set()
    for order, (episode, episode_dir, ids, _subs, speakers_file, records, offset) in enumerate(places):
        if episode not in audio_cache:
            continue
        audio, sr = audio_cache[episode]
        for r in records:
            if r.get("speaker") not in ids or r.get("overlap") or r.get("ocr"):
                continue
            a, b = r["start"] / 1000, r["end"] / 1000
            if b - a < piece_min_s or (episode, round(a, 2)) in rejected or a - offset < 0:
                continue
            if other_voice_seconds(episode_dir, ids, a - offset, b - offset, speakers_file) > MAX_OTHER_VOICE_S:
                continue
            piece_key = (episode, round(a, 2), round(b, 2))
            if piece_key in seen:  # one episode listed twice (two prints): its cue is one sound, taken once
                continue
            chunk = audio[int((a - offset) * sr):int((b - offset) * sr)]
            if chunk.size < int(piece_min_s * sr):  # cut short by the end of the audio
                continue
            seen.add(piece_key)
            cos = max(float(embed(chunk, sr) @ q) for q in prints)
            if cos < MIN_SAMPLE_SCORE:
                continue
            pre = span_acoustic_penalty(acoustic.get(episode), records, a, b, speaker=ids)
            found.append({"episode": episode, "speaker": str(r["speaker"]), "start": a, "end": b,
                          "text": " ".join(r.get("text") or []), "cos": cos, "pre_radio": pre["radio"],
                          "hard_radio": pre["hard_radio"], "radio_active": "band_limited_radio" in pre["flags"],
                          "order": order, "audio": (chunk, sr)})
    clean = [x for x in found if not x["hard_radio"]]
    if sum(x["end"] - x["start"] for x in clean) >= min_s and len({x["episode"] for x in clean}) >= 2:
        found = clean
    found.sort(key=lambda x: (-(x["cos"] - x["pre_radio"]), -(x["end"] - x["start"]), x["order"], x["start"]))
    chosen: list[dict[str, Any]] = []
    total = 0.0

    def take(x: dict[str, Any]) -> bool:
        nonlocal total
        length = x["end"] - x["start"]
        if total + length > max_s or any(x is y for y in chosen):
            return False
        chosen.append(x)
        total += length
        return True

    for x in found:  # the best piece of the two best episodes first
        if len({y["episode"] for y in chosen}) >= 2:
            break
        if all(x["episode"] != y["episode"] for y in chosen):
            take(x)
    for x in found:
        if total >= min_s and len(chosen) >= 2:
            break
        take(x)
    if total < min_s or len(chosen) < 2 or len({x["episode"] for x in chosen}) < 2:
        return None
    chosen.sort(key=lambda x: (x["order"], x["start"]))
    seconds: dict[str, float] = {}
    for x in chosen:
        seconds[x["episode"]] = seconds.get(x["episode"], 0.0) + x["end"] - x["start"]
    primary = max(seconds, key=lambda ep: (seconds[ep], -next(x["order"] for x in chosen if x["episode"] == ep)))
    probe, rate = _join_probe([x["audio"] for x in chosen])
    score = round(max(float(embed(probe, rate) @ q) for q in prints), 3)
    own = [x for x in chosen if x["episode"] == primary]  # start / end are media times of the primary episode
    return {"episode": primary, "speaker": own[0]["speaker"],
            "start": own[0]["start"], "end": own[-1]["end"],
            "pieces": [[x["start"], x["end"]] for x in chosen],
            "piece_sources": [{"episode": x["episode"], "speaker": x["speaker"], "start": x["start"], "end": x["end"],
                               "text": x["text"]} for x in chosen],
            "text": " ".join(x["text"] for x in chosen), "cues": len(chosen), "stitched": True,
            "cross_episode": True, "score": score,
            "pre_radio": round(sum(x["pre_radio"] * (x["end"] - x["start"]) for x in chosen) / total, 4),
            # clean pieces are taken first, so these are set only when the clean ones could not reach min_s
            "pre_hard_radio": any(x["hard_radio"] for x in chosen),
            "pre_radio_active": any(x["radio_active"] for x in chosen)}


def stitched_best(places: list[Place], prints: list[np.ndarray], rejected: set[tuple[str, float]],
                  embed: "SegmentEmbedder", audio_cache: dict[str, tuple[np.ndarray, int]],
                  choose: Callable[..., tuple[Any, int]], why: dict[str, int], root: Path, rate: int, *,
                  acoustic: dict[str, dict[str, Any] | None] | None = None) -> dict[str, Any] | None:
    """The best clip stitched from a person's short solo cues, one candidate per episode plus, with two or more
    episodes, one across episodes (``cross_episode_stitched_sample``); ``None`` if none passes.

    Every piece must have no other diarized voice inside; the probe audio and the media are the pieces joined with
    ``SAMPLE_GAP_S`` of silence. Failures are counted into ``why["stitched_failed"]``.
    """
    candidates: list[dict[str, Any]] = []
    failed = 0
    acoustic = acoustic or {}
    for episode, episode_dir, ids, subs_file, speakers_file, records, offset in places:
        sample = stitched_sample(ids, records, acoustic=acoustic.get(episode))
        if sample is None:
            continue
        pieces = [(a - offset, b - offset) for a, b in sample["pieces"]]
        if (episode, round(sample["start"], 2)) in rejected or pieces[0][0] < 0 or any(
                other_voice_seconds(episode_dir, ids, a, b, speakers_file) > MAX_OTHER_VOICE_S for a, b in pieces):
            failed += 1
            continue
        audio, sr = audio_cache[episode]
        silence = np.zeros(int(SAMPLE_GAP_S * sr), dtype=audio.dtype)
        probe = np.concatenate([x for a, b in pieces for x in (audio[int(a * sr):int(b * sr)], silence)][:-1])
        vector = embed(probe, sr)
        score = round(max(float(vector @ q) for q in prints), 3)
        if score < MIN_SAMPLE_SCORE:
            failed += 1
            continue
        candidates.append({**sample, "episode": episode, "speaker": min(ids), "score": score})
    if len(places) >= 2:
        cross = cross_episode_stitched_sample(places, prints, rejected, embed, audio_cache, acoustic=acoustic)
        if cross is not None and cross["score"] >= MIN_SAMPLE_SCORE:
            candidates.append(cross)
        elif cross is not None:
            failed += 1
    # clean speech first, like the contiguous candidates of ``export_references``
    candidates.sort(key=lambda c: (bool(c.get("pre_hard_radio")), -(c["score"] - float(c.get("pre_radio") or 0.0))))

    def read(c: dict[str, Any]) -> np.ndarray:
        gap = np.zeros((2, int(SAMPLE_GAP_S * rate)), dtype=np.float32)
        sources = c.get("piece_sources") or [{"episode": c["episode"], "start": a, "end": b} for a, b in c["pieces"]]
        media: dict[str, tuple[str, int]] = {}
        parts: list[np.ndarray] = []
        for piece in sources:
            if piece["episode"] not in media:
                media[piece["episode"]] = _episode_media(root / piece["episode"])
            a, b = piece["start"], piece["end"]
            video, stream = media[piece["episode"]]
            parts += [_read_stream(video, stream, a, b - a, rate, 2), gap]
        return np.concatenate(parts[:-1], axis=1)

    best, noisy = choose(candidates, read)
    if best is None:
        why["stitched_failed"] = failed + len(candidates)
    return best


def music_penalty(music_db: float) -> float:
    """Rank penalty of the accompaniment under the voice: none at ``MUSIC_DB`` or quieter, then a step and a slope."""
    return 0.0 if music_db < MUSIC_DB else MUSIC_STEP + MUSIC_SLOPE * (music_db - MUSIC_DB)


def calm_penalty(calmness: float | None) -> float:
    """Rank penalty of rough speech: ``CALM_WEIGHT`` per point of calmness under ``CALM_OK`` (none when unknown)."""
    return 0.0 if calmness is None else CALM_WEIGHT * max(0.0, CALM_OK - float(calmness))


def candidate_rank(c: dict[str, Any]) -> float:
    """Soft rank of a separated candidate (higher wins): its similarity to the person's voice minus the music,
    echo, roughness, radio and scream penalties. ``c``: ``score``, ``music_db``, ``episode``, ``calmness`` (optional),
    and the acoustic penalties of ``stt.ref_quality.acoustic_penalty`` (optional): ``radio_penalty``,
    ``reverb_penalty``, ``scream_penalty``. The echo penalty is the larger of the reunion hall's and the measured
    reverb (a reunion clip is not charged twice for one echo). Without the acoustic keys the rank is as before."""
    reunion = REUNION_PENALTY if is_reunion_episode(c.get("episode")) else 0.0
    echo = max(reunion, float(c.get("reverb_penalty") or 0.0))
    radio = float(c.get("radio_penalty") or 0.0)
    scream = float(c.get("scream_penalty") or 0.0)
    return round(float(c["score"]) - music_penalty(float(c["music_db"])) - echo - calm_penalty(c.get("calmness"))
                 - radio - scream, 4)


def max_possible_rank(c: dict[str, Any]) -> float:
    """Upper bound on ``candidate_rank(c)`` before separation (zero music, roughness and acoustic penalties; the
    reunion penalty is a floor of the echo penalty, so it stays)."""
    reunion = REUNION_PENALTY if is_reunion_episode(c.get("episode")) else 0.0
    return round(float(c["score"]) - reunion, 4)


def is_settled(c: dict[str, Any]) -> bool:
    """True when ``c`` incurs zero penalties (clean music, ordinary episode, calm speech if measured, no active
    radio / reverb / scream tag and no soft radio / reverb / scream penalty)."""
    calm = c.get("calmness")
    return (c["music_db"] < MUSIC_DB and not is_reunion_episode(c.get("episode"))
            and (calm is None or float(calm) >= CALM_OK) and not c.get("acoustic_flags")
            and not any(float(c.get(k) or 0.0) > 0 for k in ("radio_penalty", "reverb_penalty", "scream_penalty")))


def _beats(c: dict[str, Any], found: dict[str, Any] | None) -> bool:
    """Whether a separated candidate wins over the best so far: a clip that is not hard radio always beats one that
    is (``stt.ref_quality.HARD_RADIO_SCORE``), else the higher rank."""
    if found is None:
        return True
    return (not c.get("hard_radio"), c["rank"]) > (not found.get("hard_radio"), found["rank"])


def separation_pool(candidates: list[dict[str, Any]], top: int) -> list[dict[str, Any]]:
    """The candidates (sorted by score) that always go through vocal separation: the first ``top`` ones plus, when
    reunion clips take places among them, the best ordinary-episode ones up to ``top`` of those (a person seen mostly in
    the reunion still gets ordinary clips checked). A deeper search (``search_top``) goes on with the rest."""
    head = candidates[:top]
    ordinary = [c for c in candidates if not is_reunion_episode(c.get("episode"))][:top]
    return head + [c for c in ordinary if all(c is not h for h in head)]


def _episode_acoustic(episode_dir: Path, subs_file: str, records: list[dict[str, Any]],
                      cache: dict[tuple[str, str], dict[str, Any] | None]) -> dict[str, Any] | None:
    """An episode's ``acoustic.json`` (``stt.acoustic``) when it matches ``records``; read once per episode and file."""
    key = (episode_dir.name, subs_file)
    if key not in cache:
        from stt.acoustic import load_acoustic

        path = episode_dir / "acoustic.json"
        cache[key] = load_acoustic(path, cues=records) if path.exists() else None
    return cache[key]


def _clip_acoustics(c: dict[str, Any], mono16: np.ndarray) -> dict[str, Any]:
    """Acoustic penalties of a separated clip as candidate keys, each measured where it is trustworthy.

    Reverb and scream come from the separated vocals (``mono16``, 16 kHz; ``stt.acoustic.analyze_clip`` without a
    track baseline): they do not depend on the track's sound and read better without the music. Radio comes only from
    the pre-separation tags of the raw ``audio.wav`` (``pre_radio``, ``pre_hard_radio``, ``pre_radio_active`` of the
    candidate, from ``acoustic.json``): vocal separation cuts the highs and lows of any voice, so a band-limited
    measure on separated vocals flags clean voices as radio. Works for every episode; one without an
    ``acoustic.json`` pays no radio penalty (there is nothing to judge it by)."""
    from stt import acoustic

    profile = acoustic.analyze_clip(mono16, 16_000, baseline=None, text=str(c.get("text") or ""),
                                    separated_vocals=True)
    pen = acoustic_penalty(profile)
    flags = [t for t in pen["flags"] if t in ("reverb_proxy", "scream_cry")]
    if c.get("pre_radio_active"):
        flags.append("band_limited_radio")
    order = ("band_limited_radio", "reverb_proxy", "scream_cry")
    return {"radio_penalty": round(float(c.get("pre_radio") or 0.0), 4), "reverb_penalty": pen["reverb"],
            "scream_penalty": pen["scream"], "acoustic_flags": [t for t in order if t in flags],
            "hard_radio": bool(c.get("pre_hard_radio"))}


def _print_acoustic_penalty(bank: VoiceBank, p: dict[str, Any], key: str, pid: str | None,
                            cache: dict[tuple[str, str], dict[str, Any] | None]) -> float:
    """Mean pre-separation acoustic penalty (``total``) of one print's speaker cues in its episode, from the episode's
    ``acoustic.json``; 0.0 without one (or without the episode's files)."""
    episode_dir = bank.path.parent / p["episode"]
    if not (episode_dir / "acoustic.json").exists() or not (episode_dir / "subs.en.json").exists():
        return 0.0
    try:
        ids, subs_file, _speakers_file = locate_person(episode_dir, key, p["speaker"], pid)
        records = json.loads((episode_dir / subs_file).read_text(encoding="utf-8"))
        ac_data = _episode_acoustic(episode_dir, subs_file, records, cache)
    except (OSError, ValueError, KeyError):
        return 0.0
    if ac_data is None:
        return 0.0
    return float(span_acoustic_penalty(ac_data, records, 0.0, float("inf"), speaker=ids)["total"])


def export_references(bank: VoiceBank, out_dir: Path, device: str = "cuda", only: str | None = None,
                      missing: bool = False, stitch: bool = True,
                      search_top: int = SEPARATE_TOP,
                      trace: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Cut the cleanest reference stretch of every person (or only ``only``) into ``out_dir``.

    ``trace`` (a list) gets one entry per separated candidate (person, episode, span, score, music, window score,
    manner of speech, rank, the reason it fell out), for dry runs and reports.

    ``search_top`` above ``SEPARATE_TOP`` (``--reject``): when none of the first ``SEPARATE_TOP`` candidates has quiet
    music, the next ones are separated too, up to ``search_top``, until one has.

    Returns the index (``references.json``; other people's entries are kept when ``only`` is set).
    People with a hand-made clip (``manual.json``) are skipped and their entries stay in the index.
    ``missing`` rechecks old automatic WAVs for quiet/broken audio instead of trusting their index entry.

    Candidates: the person's solo stretches in every episode of the bank, without another
    diarized speaker inside. The closest to the person's prints go through vocal separation;
    vocals must first pass an absolute level/validity check, then every 3 s window must sound like the person. The
    survivors are ranked by ``candidate_rank``: similarity minus penalties for music above -20 dB, a reunion / live
    finale episode and rough speech (``stt.ref_quality``). When reunion clips are among the first candidates, the
    best ordinary-episode ones are separated as well (``separation_pool``). The clip is
    the separated vocals, 24 kHz mono, with 1 s of silence at the end. For a person left without
    a clip the reasons are counted into ``missing.json``. When no single stretch passes and ``stitch`` is on,
    one clip stitched from several short solo cues of the person is tried per episode (same checks), plus one
    across episodes when the person appears in two or more (``cross_episode_stitched_sample``).

    People come from ``VoiceBank.reference_people`` (prints and the reference pool). Likeness is measured against the
    person's clean cloning centroid (``stt.ref_quality.clean_cloning_centroid``; its digest is ``centroid_sha1`` of the
    entry). Episodes with a matching ``acoustic.json`` add acoustic hygiene: stretches are ordered for separation by
    likeness minus their pre-separation radio penalty (hard-radio stretches last) and the prints' centroid weighs
    them by their acoustic penalty. Every separated clip pays reverb / scream penalties measured on its vocals and the
    radio penalty of the raw track (``_clip_acoustics``) in ``candidate_rank``; stretches under ``MIN_SAMPLE_SCORE``
    never take a place in the separation window. A hard-radio clip wins only when no other survives (a clean
    stitched clip is tried against it too) and is marked ``"degraded": "band_limited_radio"`` (with
    ``acoustic_flags``).
    """
    import soundfile as sf
    import soxr

    from stt.separate import VocalSeparator

    embed = SegmentEmbedder(device)
    separate = VocalSeparator(device)
    transcriber: Any = None
    audio_cache: dict[str, tuple[np.ndarray, int]] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "references.json"
    index: list[dict[str, Any]] = []
    if (only or missing) and index_path.exists():  # keep the other people's clips
        index = [r for r in json.loads(index_path.read_text(encoding="utf-8"))
                 if not only or (person_key(r) != only and r.get("person_id") != only)]
    if missing and not only:
        kept: list[dict[str, Any]] = []
        for ref in index:
            if ref.get("source") == "manual" or ref.get("manual"):
                kept.append(ref)
                continue
            changed = reference_stream_change(bank.path.parent, ref)
            if changed:  # cut from another audio track (e.g. the Russian dub before the original was chosen)
                log.warning("%s: old automatic reference was cut from another audio track (%s); searching again",
                            person_key(ref), changed)
                continue
            try:
                audio, sr = sf.read(str(out_dir / ref["wav"]), dtype="float32")
                reason = vocal_rejection(audio.T, sr)
            except (OSError, ValueError, RuntimeError):
                reason = "broken"
            if reason is None:
                kept.append(ref)
            else:
                log.warning("%s: old automatic reference rejected (%s); searching again", person_key(ref), reason)
        index = kept
    manual = load_manual(out_dir)
    why_missing = load_missing(out_dir) if (only or missing) else {}
    rejected = {(r["episode"], round(r["start"], 2)) for r in load_rejected(out_dir)}
    acoustic_cache: dict[tuple[str, str], dict[str, Any] | None] = {}
    for person in bank.reference_people():
        key = person_key(person) or ""
        pid = person.get("person_id")
        existing_ref = find_entry(index, person, bank) if missing else None
        if (only and key != only and pid != only) or existing_ref is not None:
            if existing_ref is not None:
                why_missing.pop(key, None)
            continue
        if has_manual(manual, key, pid, bank):
            log.info("%s: has a clip made by hand, kept (stt.voice_bank --remove-manual returns to automatic)", key)
            why_missing.pop(key, None)
            continue
        mine = bank.person_entries(pid, key)
        embed_model = embedding_model_name(embed)
        compatible = _same_space(mine, embed_model)
        prints = [_unit(p["embedding"]) for p in compatible]
        why = {"episodes": 0, "stretches": 0, "rejected": 0, "other_voices": 0, "low_score": 0, "noisy": 0,
               "quiet": 0, "broken": 0, "unchecked": 0}
        if not prints:
            if mine:
                why["wrong_model"] = len(mine)
                log.warning("%s: no voice prints in %s space (refresh the episode prints first)", key, embed_model)
            why_missing[key] = why
            continue
        # one clean voice to score clips against: a contaminated print (radio scene, wrong cluster) cannot pull it
        centroid, centroid_info = clean_cloning_centroid(
            prints, weights=[max(1.0, float(p.get("speech_s") or 0.0)) for p in compatible],
            scenes=[str(p["episode"]) for p in compatible],
            penalties=[_print_acoustic_penalty(bank, p, key, pid, acoustic_cache) for p in compatible])
        voice = [centroid]
        looked: set[str] = set()
        searched: set[tuple[str, tuple[str, ...], str]] = set()
        candidates = []
        places: list[tuple[str, Path, set[str], str, str, list[dict[str, Any]], float]] = []
        for p in mine:
            episode_dir = bank.path.parent / p["episode"]
            if not (episode_dir / "audio.wav").exists() or not (episode_dir / "subs.en.json").exists():
                continue
            ids, subs_file, speakers_file = locate_person(episode_dir, key, p["speaker"], pid)
            if (p["episode"], tuple(sorted(ids)), subs_file) in searched:  # two prints of one person
                continue
            searched.add((p["episode"], tuple(sorted(ids)), subs_file))
            looked.add(p["episode"])
            records = json.loads((episode_dir / subs_file).read_text(encoding="utf-8"))
            if p["episode"] not in audio_cache:
                audio_cache[p["episode"]] = sf.read(str(episode_dir / "audio.wav"), dtype="float32")
            audio, sr = audio_cache[p["episode"]]
            source = episode_dir / "source.json"  # a test piece's audio and diarization start mid-episode
            offset = float(json.loads(source.read_text(encoding="utf-8")).get("start") or 0.0) if source.exists() else 0.0
            places.append((p["episode"], episode_dir, ids, subs_file, speakers_file, records, offset))
            ac_data = _episode_acoustic(episode_dir, subs_file, records, acoustic_cache)
            for sample in reference_samples(ids, records, limit=None):
                if (p["episode"], round(sample["start"], 2)) in rejected:
                    why["stretches"] += 1
                    why["rejected"] += 1
                    continue
                start, end = sample["start"] - offset, sample["end"] - offset
                if start < 0:
                    continue
                why["stretches"] += 1
                if other_voice_seconds(episode_dir, ids, start, end, speakers_file) > MAX_OTHER_VOICE_S:
                    why["other_voices"] += 1
                    continue
                vector = embed(audio[int(start * sr):int(end * sr)], sr)
                pre = span_acoustic_penalty(ac_data, records, sample["start"], sample["end"], speaker=ids)
                candidates.append({**sample, "episode": p["episode"], "speaker": min(ids),
                                   "score": round(max(float(vector @ q) for q in voice), 3),
                                   "pre_radio": pre["radio"], "pre_hard_radio": pre["hard_radio"],
                                   "pre_radio_active": "band_limited_radio" in pre["flags"]})
        why["episodes"] = len(looked)
        # clean speech first: a TV / radio stretch that sounds very much like the person must not crowd the clean
        # ones out of the stretches that go through separation (SEPARATE_TOP)
        candidates.sort(key=lambda c: (c.get("pre_hard_radio", False), -(c["score"] - c.get("pre_radio", 0.0))))
        why["low_score"] = sum(1 for c in candidates if c["score"] < MIN_SAMPLE_SCORE)
        # stretches that cannot pass leave before the separation window is cut: they must not crowd a passing
        # (radio) stretch out of it
        passing = [c for c in candidates if c["score"] >= MIN_SAMPLE_SCORE]
        def choose(pool: list[dict[str, Any]], read: Callable[[dict[str, Any]], np.ndarray],
                   counts: dict[str, int] | None = None) -> tuple[Any, int]:
            """The best candidate that survives vocal separation, and how many fell out as noisy."""
            target_why = why if counts is None else counts
            found: dict[str, Any] | None = None
            noisy = 0
            first = separation_pool(pool, SEPARATE_TOP)
            ordered = first + [c for c in pool if all(c is not f for f in first)]

            def note(c: dict[str, Any], out: str | None, **extra: Any) -> None:
                if trace is not None:
                    trace.append({"person": key, **{k: c.get(k) for k in ("episode", "start", "end", "score", "text")},
                                  "stitched": bool(c.get("stitched")), "reunion": is_reunion_episode(c.get("episode")),
                                  "out": out, **extra})

            window = ordered[:max(search_top, len(first))]
            for n, c in enumerate(window):
                if c["score"] < MIN_SAMPLE_SCORE:
                    continue
                if n >= len(first) and found is not None and not found.get("hard_radio"):
                    # Branch-and-bound: stop only when no remaining candidate can mathematically beat found["rank"]
                    # (a hard-radio best never stops the search: any clean clip after it wins).
                    remaining_cap = max(max_possible_rank(rem) for rem in window[n:])
                    if found["rank"] >= remaining_cap:
                        break
                try:
                    stereo = read(c)
                except (OSError, ValueError, subprocess.CalledProcessError):
                    target_why["broken"] = target_why.get("broken", 0) + 1
                    note(c, "broken")
                    continue
                if (stereo.ndim != 2 or stereo.shape[0] != 2
                        or vocal_rejection(stereo, separate.rate) == "broken"):
                    target_why["broken"] = target_why.get("broken", 0) + 1
                    note(c, "broken")
                    continue
                vocals, music_db = separate(stereo)
                reason = ("broken" if vocals.ndim != 2 or vocals.shape[0] != 2
                          else vocal_rejection(vocals, separate.rate))
                if reason is None and not np.isfinite(music_db):
                    reason = "broken"
                if reason is not None:
                    target_why[reason] = target_why.get(reason, 0) + 1
                    note(c, reason, music_db=music_db)
                    continue
                mono16 = soxr.resample(vocals.mean(0), separate.rate, 16_000)
                windows = _window_scores(embed, mono16, 16_000, voice)
                manner = measure_speech_manner(mono16, 16_000, str(c.get("text") or ""))
                if min(windows) < MIN_WINDOW_SCORE:
                    noisy += 1
                    note(c, "noisy", music_db=music_db, min_window=round(min(windows), 3), manner=manner)
                    continue
                c = {**c, "music_db": music_db, "min_window": round(min(windows), 3),
                     "calmness": manner["calmness_score"], "_vocals": vocals,
                     **_clip_acoustics(c, mono16)}
                c["rank"] = candidate_rank(c)
                note(c, None, music_db=music_db, min_window=c["min_window"], manner=manner, rank=c["rank"],
                     first_pool=n < len(first), top=n < SEPARATE_TOP,
                     **{k: c[k] for k in ("radio_penalty", "reverb_penalty", "scream_penalty", "acoustic_flags",
                                          "hard_radio") if k in c})
                if _beats(c, found):
                    found = c
            return found, noisy

        def read_contiguous(c: dict[str, Any]) -> np.ndarray:
            video, stream = _episode_media(bank.path.parent / c["episode"])
            return _read_stream(video, stream, c["start"], c["end"] - c["start"], separate.rate, 2)

        best, noisy = choose(passing, read_contiguous)
        why["noisy"] += noisy
        why["unchecked"] = max(0, len(passing) - noisy - why["quiet"] - why["broken"])
        if stitch and (best is None or best.get("hard_radio")):  # a clean stitched clip beats a hard-radio one
            stitched_counts: dict[str, int] = {}
            stitched = stitched_best(places, voice, rejected, embed, audio_cache,
                                     lambda pool, read: choose(pool, read, stitched_counts),
                                     why, bank.path.parent, separate.rate,
                                     acoustic={pl[0]: acoustic_cache.get((pl[0], pl[3])) for pl in places})
            if stitched is not None and _beats(stitched, best):
                best = stitched
            if best is None and why["stretches"] == 0:
                why["quiet"] += stitched_counts.get("quiet", 0)
                why["broken"] += stitched_counts.get("broken", 0)
        reserved = list(index) + [
            {**m["replaced"],
             **({"person_id": m["person_id"]} if m.get("person_id") and not m["replaced"].get("person_id") else {})}
            for m in manual if isinstance(m.get("replaced"), dict)
        ]
        stem = clip_stem(key, pid, reserved, bank=bank)
        if best is None:
            why_missing[key] = why
            log.info("%s: no clean reference among %d candidates (%s)", key, len(candidates), reason_text(why))
            if not any(r.get("wav") == f"{stem}.wav" for r in reserved):
                (out_dir / f"{stem}.wav").unlink(missing_ok=True)
            continue
        why_missing.pop(key, None)
        clip_audio = _finish_voice(soxr.resample(best.pop("_vocals").mean(0), separate.rate, CLONE_RATE))
        sf.write(str(out_dir / f"{stem}.wav"), clip_audio, CLONE_RATE, subtype="PCM_16")
        if transcriber is None:  # what is actually said in the clip: its edges may cut a word of the cue
            transcriber = load_transcriber(device)
        heard = transcribe_clip(transcriber, clip_audio)
        if best.get("cross_episode"):  # its start / end span one episode only: the words of another would not fit
            text = heard or best["text"]
        else:
            text = heard or _words(bank.path.parent / best["episode"], best["start"], best["end"]) or best["text"]
        write_text_atomic(out_dir / f"{stem}.txt", text + "\n")
        index.append({"name": person.get("name"), "identity": person.get("identity"),
                      **({"person_id": pid} if pid else {}),
                      "label_ru": person.get("label_ru"), "gender": person.get("gender"),
                      "wav": f"{stem}.wav", "text": text, "candidates": len(candidates),
                      **{k: best[k] for k in ("episode", "speaker", "start", "end", "score", "min_window", "music_db",
                                              "calmness", "rank")},
                      **({"stitched": True, "pieces": best["pieces"]} if best.get("stitched") else {}),
                      **({"cross_episode": True, "piece_sources": best["piece_sources"]}
                         if best.get("cross_episode") else {}),
                      **_stream_fields(bank.path.parent, best),
                      **({"acoustic_flags": best["acoustic_flags"]} if best.get("acoustic_flags") else {}),
                      **({"degraded": "band_limited_radio"} if best.get("hard_radio") else {}),
                      "centroid_sha1": centroid_info["sha1"]})
        if best.get("stitched"):
            log.info("%s: stitched from %d pieces%s, %s %.1f-%.1fs, score %.2f", key, len(best["pieces"]),
                     " of several episodes" if best.get("cross_episode") else "",
                     short(best["episode"]), best["start"], best["end"], best["score"])
        if best.get("hard_radio"):
            log.warning("%s: only a band-limited (TV / radio / phone) clip was left; the clone may copy that sound",
                        key)
        log.info("%-24s %s %.1f-%.1fs score %.2f, windows >= %.2f, music %+.0f dB, calmness %.2f, rank %.2f "
                 "(%d candidates)", key, short(best["episode"]), best["start"], best["end"], best["score"],
                 best["min_window"], best["music_db"], best["calmness"], best["rank"], len(candidates))
    write_text_atomic(out_dir / "missing.json", json.dumps(dict(sorted(why_missing.items())), ensure_ascii=False,
                                                           indent=1) + "\n")
    return write_index(out_dir, index, bank=bank)


def _finish_voice(voice: np.ndarray) -> np.ndarray:
    """A reference clip's last touches: 50 ms fade in, 100 ms fade out, 1 s of silence at the end."""
    voice = np.array(voice, dtype=np.float32)
    fade = int(0.05 * CLONE_RATE)
    voice[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)[:len(voice)]
    voice[-2 * fade:] *= np.linspace(1, 0, 2 * fade, dtype=np.float32)[-len(voice):]
    return np.concatenate([voice, np.zeros(CLONE_RATE, dtype=np.float32)])


def load_transcriber(device: str) -> Any:
    from stt.asr import create_backend

    transcriber = create_backend("whisper-large-v3", device=device)
    transcriber.load()
    return transcriber


def transcribe_clip(transcriber: Any, voice: np.ndarray) -> str:
    """What is said in a finished clip (24 kHz), by Whisper."""
    import soxr

    return " ".join(seg.text for seg in transcriber.transcribe(
        soxr.resample(voice, CLONE_RATE, 16_000).astype(np.float32), [(0.0, len(voice) / CLONE_RATE)])).strip()


def write_if_changed(path: Path, text: str) -> bool:
    """Write ``text`` unless the file already holds it: an unchanged clip index keeps its time, so
    the episodes voiced with these clips are not voiced again (stt.run compares the times)."""
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    write_text_atomic(path, text)
    return True


def short(episode: str) -> str:
    """S29E01 out of a long episode folder name."""
    found = re.search(r"S\d+E\d+", episode, re.IGNORECASE)
    return found.group(0) if found else episode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show a season voice bank, or export voice-cloning references")
    parser.add_argument("bank", type=Path)
    parser.add_argument("--export", type=Path, default=None, help="Cut one reference clip per person into this folder")
    parser.add_argument("--person", default=None, help="With --export: only this person's clip")
    parser.add_argument("--missing", action="store_true",
                        help="With --export: only people without a clip yet (a person keeps one voice)")
    parser.add_argument("--no-stitch", action="store_true",
                        help="With --export: do not try a clip stitched from short cues when no stretch is long enough")
    parser.add_argument("--reject", action="store_true",
                        help="With --export and --person: reject the current clip and pick another")
    parser.add_argument("--manual-clip", action="store_true",
                        help="Make a person's clip by hand from --media and --range (needs --person)")
    parser.add_argument("--remove-manual", action="store_true", help="Delete the person's hand-made clip")
    parser.add_argument("--media", type=Path, default=None, help="With --manual-clip: the episode's video")
    parser.add_argument("--range", action="append", default=[],
                        help="With --manual-clip: a stretch where only the person speaks, 12:30-12:41 (repeatable)")
    parser.add_argument("--text", default=None, help="With --manual-clip: the clip's transcript (else Whisper)")
    parser.add_argument("--gender", choices=["female", "male"], default=None,
                        help="With --manual-clip: for a person who is not in the bank")
    parser.add_argument("--source-lang", default=None,
                        help="With --manual-clip: language of the original speech (show.source_lang, e.g. en): for a "
                             "video no transcribed episode names, cut from its audio stream in that language "
                             "(default: the stream the episode was transcribed from, else the first)")
    parser.add_argument("--preview", type=Path, default=None,
                        help="With --manual-clip: only write the clip here and show text and warnings")
    parser.add_argument("--json", action="store_true",
                        help="With --manual-clip: print the clip as one JSON line ({wav, duration, text, warnings, "
                             "similarity, pieces}), or {error} on failure (for the UI)")
    parser.add_argument("--refs", type=Path, default=None,
                        help="With --manual-clip/--remove-manual: the clips folder (default: next to the bank)")
    parser.add_argument("--refresh-episode", type=Path, default=None, metavar="EPISODE_DIR",
                        help="Rebuild this episode's prints from its final speakers (people named by the subtitles "
                             "or the season voices get one too)")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--no-merge-identities", action="store_true",
                        help="Never merge people by fuzzy name or by voice (voice_bank.merge_identities: false)")
    parser.add_argument("--recheck", action="store_true", help="List prints other episodes know by another name")
    parser.add_argument("--write-overrides", action="store_true",
                        help="With --recheck: write the renames into the episodes' speakers.override.json")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    if args.refresh_episode:
        if args.no_merge_identities:
            refresh_episode(args.bank, args.refresh_episode, args.device, merge_identities=False)
        else:
            refresh_episode(args.bank, args.refresh_episode, args.device)
        return 0
    bank = VoiceBank.load(args.bank, merge_identities=False) if args.no_merge_identities else VoiceBank.load(args.bank)
    if args.manual_clip or args.remove_manual:
        from stt.manual_clip import run_cli

        return run_cli(args, bank)
    if args.export:
        if args.reject and args.person:
            reject_reference(args.export, args.person)
        export_references(bank, args.export, args.device, only=args.person, missing=args.missing,
                          stitch=not args.no_stitch,
                          search_top=REJECT_SEARCH_TOP if args.reject and args.person else SEPARATE_TOP)
        return 0
    if args.recheck:
        suggestions = recheck(bank)
        for x in suggestions:
            print(f"{short(x['episode'])} {x['speaker']} {x['name']} -> {x['suggested']} "
                  f"(voice in {x['support']} other episodes under that name, {x['own_support']} under its own; "
                  f"best {x['score']:.2f})")
        if not suggestions:
            print("no renames suggested")
        if args.write_overrides and suggestions:
            for path in write_overrides(bank, suggestions):
                print(f"wrote {path}; redo with: stt.run <video> --force speakers")
        return 0
    for person in bank.people():
        best = person["samples"][0] if person["samples"] else None
        sample = f"{short(best['episode'])} {best['start']:.1f}-{best['end']:.1f}s" if best else "-"
        print(f"{person_key(person):24} {person.get('gender') or '?':7} {person['speech_s']:7.0f}s "
              f"{len(person['episodes'])} ep  best sample: {sample}")
    for c in bank.data.get("conflicts", []):
        print(f"conflict: {short(c['episode'])} {c['speaker']} {c['name']} sounds like {c['bank_name']} "
              f"({c['score']:.2f}, {short(c['bank_episode'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
