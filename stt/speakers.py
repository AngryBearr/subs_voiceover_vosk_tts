"""Speaker naming and gender reconciliation with an LLM over the diarized transcript.

    subs_env/bin/python -m stt.speakers output/stt/ep01 [--model anthropic/claude-sonnet-5.5]

Reads `speakers.json` + `subs.en.json` from the transcription folder, asks the LLM for
real names (only when evident), a short Russian label, role and gender (voice estimate
combined with textual evidence), then applies manual corrections from
`speakers.override.json` ({"S03": {"name": "Jeff", "gender": "male"}, ...}) and writes
the results back into `speakers.json` and `subs.en.json` (`gender`, `speaker_name`).

With ``--voice-bank`` the season voice bank (``stt.voice_bank``) adds voice matches with the
other episodes as evidence, names clusters the LLM left unnamed when the match is strong, and
takes this episode's named clusters as new prints.

A name that is nobody (a tribe or a group: "Kalo", "Singing chorus"; ``stt.tribes.is_nonperson_name``, ``--nonpersons``)
is taken off the card whoever gave it (subtitles, the LLM, the voice bank); only a name set in ``speakers.override.json``
stays.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import numbers
import re
import sys
from collections.abc import Collection
from pathlib import Path
from typing import Any

from stt import progress, voice_bank
from stt.llm import DEFAULT_MODEL, OpenRouterClient
from stt.runner import load_json, save_json

log = logging.getLogger("stt.speakers")

# An explicit male/female conflict between the LLM and the acoustic voice estimate goes to the voice only when the
# voice is this sure, heard this long and not a child (see ``reconcile_voice_gender``).
VOICE_RECONCILE_MIN_CONF = 0.95
VOICE_RECONCILE_MIN_CLEAN_S = 5.0
VOICE_RECONCILE_MAX_P_CHILD = 0.5

SYSTEM_PROMPT = """You analyze a diarized English transcript of a TV show / film to identify its speakers.
Speaker IDs (S01, S02, ...) come from automatic voice clustering: usually one ID = one person,
but clustering can split a person into two IDs or merge similar voices.

For EVERY speaker ID return:
- "name": the person's real name ONLY if the transcript makes it evident (self-introduction,
  "my name is", being addressed by name and answering, others clearly referring to them) or the
  speaker's "on_screen" evidence names them: a name card/title shown while they talked or a caption
  label of their line (OCR, may contain misreadings, props or place names), or a strong
  "voice_bank" match does (see below). Else null. Never guess celebrities from style alone.
- "name_evidence": short quote/reason for the name, or null.
- "role": short English role (host, narrator, contestant, interviewer, interviewee, reporter, ...).
- "label_ru": short unique Russian label for display. If the name is known: the name in Russian
  transliteration (e.g. "Джефф"). Otherwise a vivid descriptive nickname from role/traits/content,
  1-3 words (e.g. "Ведущий", "Рассказчик", "Пожилой рыбак", "Девушка-юрист").
- "gender": "male", "female" or "unknown" - the person's gender as needed for Russian grammar.
  Combine the acoustic voice estimate (given with confidence) with textual evidence: pronouns others
  use about them (he/she/him/her), gendered self-references, gendered words (wife, husband, guys),
  the name. Strong textual evidence overrides a low-confidence or conflicting voice estimate.
  Glossary notes, honorifics and titles ("Dr.", "Officer", "Professor") are NOT gender evidence: they
  never override a high-confidence voice estimate. Only pronouns in the dialogue, gendered
  self-references and the cast count as textual evidence against the voice.
- "gender_evidence": short explanation, e.g. "voice 0.97 + 'she' in S04 line 12".
- "same_as": ID of another speaker that is very likely the same person, else null.
- "mixed_with": list of other speaker IDs or names mixed into this cluster (e.g. ["S09"] or ["TV announcer"]),
  or null when it is one person.
- "confidence": 0..1 overall confidence in this card.

"voice_bank" (when present) lists people named in earlier episodes of the same season whose voice
matches this speaker, with cosine similarity 0..1 (0.75 and more: strong, 0.6-0.75: weak). Use
it as evidence for the name, like on_screen. It can repeat an earlier naming mistake and relatives
can sound alike (twins, parent and child): clear transcript evidence for another name wins.

Answer with JSON only: {"speakers": [{"id": "S01", ...}, ...]}"""


TEAM_NOTE = """

Team cards (a show of teams of two): an "on_screen" hint "team_card: ROB & BRENNAN (...)" names a TEAM, not one
person. Never answer a name like "Rob & Brennan" or "Kelly and Jon": name the one member the transcript, the voice
gender or the hint ("-> Rob") shows, else null with the team in "name_evidence"."""


def team_names(speakers: list[dict[str, Any]], cast: dict[str, Any] | None,
               protected: frozenset[str] = frozenset()) -> list[str]:
    """Undo a team named as one person ("Rob & Brennan", ``stt.onscreen.parse_team_card``): the speaker gets the member
    of its gender when the two members' genders (from the cast) differ, else no name and ``team_members`` as the
    candidates. ``protected`` ids (a manual name) stay. Returns notes on what changed."""
    from stt.cast import find_member
    from stt.onscreen import parse_team_card, team_candidates

    genders: dict[str, str] = {}
    for member in (cast or {}).get("cast") or []:
        if member.get("name") and member.get("gender") in ("male", "female"):
            genders[str(member["name"]).lower()] = member["gender"]
    notes = []
    for speaker in speakers:
        team = parse_team_card(str(speaker.get("name") or ""))
        if team is None or speaker.get("id") in protected:
            continue
        full = {}
        for name in team["members"]:
            member = find_member(name, cast) if cast else None
            full[name] = member["name"] if member else name
        member_genders = {m.lower(): genders.get(full[m].lower()) for m in team["members"]}
        found = team_candidates(team["members"], speaker.get("gender"),
                                {k: v for k, v in member_genders.items() if v})
        speaker["team_members"] = [full[m] for m in team["members"]]
        if found["ambiguous"]:
            speaker.update(name=None, name_source=None,
                           name_evidence=f"team card {team['text']}: one of {', '.join(speaker['team_members'])}")
        else:
            speaker.update(name=full[found["candidates"][0]], name_source="team_card",
                           name_evidence=f"team card {team['text']}: the member of the voice's gender")
        notes.append(f"{speaker.get('id')} {team['text']} -> {speaker['name'] or 'unnamed'} (team card)")
    return notes


def _clock(ms: int) -> str:
    seconds = ms // 1000
    return f"{seconds // 3600:d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def build_prompt(
    speakers: list[dict[str, Any]], records: list[dict[str, Any]], max_lines: int = 4000, glossary: str = "",
    cast: str = "",
) -> str:
    table = [
        {
            "id": s["id"],
            "voice_gender": _voice_gender(s),
            "voice_gender_conf": s.get("gender_conf"),
            "voice_age": s.get("age"),
            "child_prob": s.get("p_child"),
            "speech_seconds": s.get("speech_s"),
            "on_screen": s.get("on_screen") or [],
            **({"voice_bank": [f"{m['name']} ({m['score']:.2f})" for m in s["voice_bank"]]}
               if s.get("voice_bank") else {}),
            "lines": s.get("cues"),
        }
        for s in speakers
    ]
    lines = [f"[{_clock(r['start'])}] {r['speaker'] or '??'}: {' '.join(r['text'])}" for r in records[:max_lines]]
    head = f"Show glossary (use these spellings and Russian renderings):\n{glossary}\n\n" if glossary else ""
    if cast:
        head = f"Cast of the season (from the web: names, gender, relations):\n{cast}\n\n" + head
    return (
        head
        + "Speakers (acoustic estimates):\n"
        + json.dumps(table, ensure_ascii=False, indent=1)
        + "\n\nTranscript:\n"
        + "\n".join(lines)
    )


def _voice_gender(speaker: dict[str, Any]) -> Any:
    """The acoustic gender estimate: ``voice_gender`` once ``apply_cards`` preserved it (a rerun, where ``gender`` may
    already be the LLM's or a reconciled answer), else ``gender`` as ``stt.transcribe`` wrote it. A preserved
    ``"unknown"`` stays unknown: falling back to ``gender`` would show the LLM's old answer as the voice."""
    voice = speaker.get("voice_gender")
    return voice if voice is not None else speaker.get("gender")


def _finite(value: Any) -> float | None:
    """``value`` as a finite float, else None (missing, not a number, NaN or infinite)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _cast_confirms(speaker: dict[str, Any], gender: str, cast: dict[str, Any] | None) -> bool:
    """The one cast member the card's character name matches (``stt.cast.find_member``) has ``gender``."""
    if not cast or not speaker.get("name"):
        return False
    from stt.cast import find_member

    member = find_member(str(speaker["name"]), cast)
    return member is not None and member.get("gender") == gender


def reconcile_voice_gender(speakers: list[dict[str, Any]], *, cast: dict[str, Any] | None = None,
                           allow_voice_reconcile: bool = True) -> list[str]:
    """Settle an explicit male/female conflict between the LLM (``llm_gender``) and a sure acoustic estimate
    (``voice_gender``) in favour of the voice. An invented glossary note ("Мужчина, учёный") once made a woman's voice
    male (Superman: Doomsday, S08 Dr. Murphy, voice female 0.981 over 22.8 s).

    The voice wins only when it is male/female, ``gender_conf`` >= ``VOICE_RECONCILE_MIN_CONF``, ``clean_s`` >=
    ``VOICE_RECONCILE_MIN_CLEAN_S`` and ``p_child`` is absent or below ``VOICE_RECONCILE_MAX_P_CHILD`` (NaN in any of
    them: no decision). It never wins over an LLM "unknown", on a mixed cluster (``_is_mixed``; a named card with a
    partial ``mixed_with`` is one person and does count), or when the cast member of the card's name confirms the LLM
    (a man voiced by a woman). The winner gets ``gender_source`` "voice_reconcile" and a ``gender_conflict`` record.
    Returns one note per reconciled card."""
    notes: list[str] = []
    reconciled_ids: set[str] = set()
    reverted_ids: set[str] = set()
    by_id = {s["id"]: s for s in speakers}
    for speaker in speakers:
        speaker.pop("gender_conflict", None)
        if speaker.get("gender_source") in ("manual", "cast", "voice_bank"):
            continue
        llm_gender, voice_gender = speaker.get("llm_gender"), _voice_gender(speaker)
        was_reconciled = speaker.get("gender_source") == "voice_reconcile"
        if was_reconciled and llm_gender in ("male", "female"):
            # Re-evaluate from the LLM's answer so --no-llm reruns stay reversible when a flag/override changes.
            speaker["gender"] = llm_gender
            speaker["gender_source"] = "voice+text" if llm_gender == voice_gender else "text"
            reverted_ids.add(speaker["id"])
        if speaker.get("gender_source") == "same_as":
            target = _same_as_target(speaker, by_id)
            if target is not None and target.get("gender_source") in ("manual", "cast", "voice_bank"):
                continue
        if (not allow_voice_reconcile or llm_gender not in ("male", "female")
                or voice_gender not in ("male", "female") or llm_gender == voice_gender or _is_mixed(speaker)):
            continue
        conf, clean_s = _finite(speaker.get("gender_conf")), _finite(speaker.get("clean_s"))
        p_child_raw = speaker.get("p_child")
        p_child = _finite(p_child_raw)
        if conf is None or conf < VOICE_RECONCILE_MIN_CONF or clean_s is None or clean_s < VOICE_RECONCILE_MIN_CLEAN_S:
            continue
        if p_child_raw is not None and (p_child is None or p_child >= VOICE_RECONCILE_MAX_P_CHILD):
            continue
        if _cast_confirms(speaker, llm_gender, cast):
            continue
        speaker.update({
            "gender": voice_gender, "gender_source": "voice_reconcile",
            "gender_conflict": {"llm": llm_gender, "voice": voice_gender, "conf": conf, "clean_s": clean_s,
                                "p_child": p_child, "resolved": voice_gender, "reason": "high_conf_voice"},
        })
        reconciled_ids.add(speaker["id"])
        reverted_ids.discard(speaker["id"])
        note = (f"{speaker['id']} {speaker.get('name') or '-'}: LLM {llm_gender} vs voice {voice_gender} "
                f"(conf {conf:.3f}, clean {clean_s:.1f}s) -> {voice_gender}")
        log.info("gender reconcile: %s", note)
        notes.append(note)
    # Propagate reconciled or reverted target genders to followers linked via same_as (skip manual/mixed cards).
    changed_targets = reconciled_ids | reverted_ids
    if changed_targets:
        for speaker in speakers:
            if (speaker["id"] in changed_targets or not speaker.get("same_as")
                    or speaker.get("gender_source") == "manual" or _is_mixed(speaker)):
                continue
            target = _same_as_target(speaker, by_id)
            if target is not None and target["id"] in changed_targets and target.get("gender") in ("male", "female"):
                speaker.update({"gender": target["gender"], "gender_source": "same_as"})
                speaker.pop("gender_conflict", None)
    return notes


def apply_cards(speakers: list[dict[str, Any]], cards: list[dict[str, Any]], *, cast: dict[str, Any] | None = None,
                allow_voice_reconcile: bool = True) -> None:
    """Merge LLM cards into speaker dicts, tracking where the final gender came from. The LLM's own answer stays in
    ``llm_gender``; a sure acoustic estimate settles an opposite answer (``reconcile_voice_gender``)."""
    by_id = {c.get("id"): c for c in cards if isinstance(c, dict)}
    carded: list[dict[str, Any]] = []
    for speaker in speakers:
        card = by_id.get(speaker["id"])
        if not card:
            continue
        carded.append(speaker)
        voice_gender = _voice_gender(speaker)
        speaker["voice_gender"] = voice_gender
        llm_gender = card.get("gender") if card.get("gender") in ("male", "female") else "unknown"
        speaker.update(
            {
                "name": card.get("name") or None,
                "name_source": "llm" if card.get("name") else None,
                "name_evidence": card.get("name_evidence"),
                "role": card.get("role"),
                "label_ru": card.get("label_ru"),
                "same_as": card.get("same_as"),
                "llm_confidence": card.get("confidence"),
                "gender_evidence": card.get("gender_evidence"),
                "gender": llm_gender,
                "llm_gender": llm_gender,
                "gender_source": (
                    "unknown" if llm_gender == "unknown"
                    else "voice+text" if llm_gender == voice_gender
                    else "text"
                ),
            }
        )
        mixed_with = normalize_mixed_with(card.get("mixed_with"))
        if mixed_with:
            speaker["mixed_with"] = mixed_with
        else:
            speaker.pop("mixed_with", None)
    reconcile_voice_gender(carded, cast=cast, allow_voice_reconcile=allow_voice_reconcile)


def normalize_mixed_with(value: Any) -> list[str]:
    """The LLM's ``mixed_with`` as a list of non-empty strings (a single string becomes a list of one; else empty)."""
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple)):
        # bool is an int subclass: True/False are no speaker; duplicates keep their first place
        return list(dict.fromkeys(str(x).strip() for x in value
                                  if isinstance(x, (str, int)) and not isinstance(x, bool) and str(x).strip()))
    return []


def russian_names(folder: Path) -> dict[str, str]:
    """Lower-case English name or variant -> Russian spelling, from the episode's glossary (``glossary.json``, people)."""
    path = folder / "glossary.json"
    try:
        entries = load_json(path) if path.exists() else []
    except (OSError, ValueError):
        return {}
    out: dict[str, str] = {}
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or entry.get("type") != "person" or not entry.get("ru") or not entry.get("en"):
            continue
        for spelling in [entry["en"], *(entry.get("variants") or [])]:
            out.setdefault(str(spelling).lower(), str(entry["ru"]))
    return out


def apply_subtitle_names(speakers: list[dict[str, Any]], cast: dict[str, Any] | None = None,
                         ru_names: dict[str, str] | None = None, nonpersons: Collection[str] | None = None) -> None:
    """A speaker whose lines the subtitles mostly name ("SANDRA:", ``subtitle_person`` from stt.transcribe) gets that name
    when the LLM left it open; with the season ``cast`` a first name, nickname or initials ("B.B") become the cast
    member's name. No LLM call: the card's own name, a voice-bank name or an override win. The Russian label becomes
    the name's glossary spelling (``ru_names``, see ``russian_names``); without one it is dropped, so the English name
    shows instead of the LLM's description of an unnamed voice (S01E01: Sean Kenniff shown as «Мастер костра»).
    With ``nonpersons`` a label of a tribe or a group ("KALO", ``stt.tribes``) names nobody."""
    from stt.cast import member_for_label
    from stt.tribes import is_nonperson_name

    for speaker in speakers:
        person = speaker.get("subtitle_person")
        if person and nonpersons is not None and is_nonperson_name(person, cast=cast, nonpersons=nonpersons):
            log.info("subtitles: %s is labelled %s, a tribe or group: no name", speaker["id"], person)
            continue
        if person and not speaker.get("name"):
            member = member_for_label(person, cast) if cast else None
            name = member["name"] if member else person.title()
            known = ru_names or {}
            label_ru = known.get(name.lower()) or known.get(person.lower()) or known.get(name.split()[0].lower())
            speaker.update({"name": name, "name_source": "subtitles", "label_ru": label_ru,
                            "name_evidence": f"the subtitles name this voice: {person}"})


def reject_nonperson_names(speakers: list[dict[str, Any]], cast: dict[str, Any] | None,
                           nonpersons: Collection[str] | None, protected: frozenset[str] = frozenset()) -> list[str]:
    """Take a name that is nobody ("Kalo", a tribe of the season; "Singing chorus") off every card but those a person
    named (``protected``: ``speakers.override.json``): the card stays as an unnamed voice and keeps the name as
    ``rejected_name``; no voice-bank print or season voice is made of it. Voice-bank matches of such names are dropped.
    Returns notes for the log."""
    from stt.tribes import is_nonperson_name

    if nonpersons is None:
        return []
    notes = []
    for speaker in speakers:
        if speaker.get("voice_bank"):
            speaker["voice_bank"] = [m for m in speaker["voice_bank"]
                                     if not is_nonperson_name(m.get("name"), cast=cast, nonpersons=nonpersons)]
            if not speaker["voice_bank"]:
                speaker.pop("voice_bank")
        name = speaker.get("name")
        if not name or speaker["id"] in protected or not is_nonperson_name(name, cast=cast, nonpersons=nonpersons):
            continue
        source = speaker.get("name_source")
        speaker.update(name=None, name_source=None, rejected_name=name,
                       name_evidence=f"'{name}' ({source or 'llm'}) names a tribe or a group, not a person")
        if source in ("subtitles", "voice_bank", "same_as"):  # the Russian label was that name's spelling
            speaker["label_ru"] = None
        notes.append(f"{speaker['id']} {name}: a tribe or a group, not a person; left unnamed")
    return notes


HOST_ROLE = re.compile(r"\b(host|narrator)\b", re.I)
NOT_HOST_ROLE = re.compile(
    r"contestant|guest|reunion|co-?host|former|merged|mixed|multiple|several|background|occasional|voices", re.I)
MIXED_ROLE = re.compile(r"merged|mixed|multiple|several|different|background|crowd|chorus|voices", re.I)


PARTIAL_MIXED_ROLE = re.compile(
    r"\b(?:partially|slightly|minor|briefly|occasionally)\s+(?:merged|mixed)\b"
    r"|\bmostly\s+(?!merged\b|mixed\b)\w+.*?(?:merged|mixed)\b", re.I)  # "mostly mixed" is a mix, not partial
GROUP_ROLE = re.compile(r"\b(?:crowd|chorus|background|multiple|several)\b", re.I)


def is_partially_mixed(speaker: dict[str, Any]) -> bool:
    """One person with a little of another voice in the cluster ("contestant (partially merged with S09)", or a named
    card with ``mixed_with`` whose role is no group of voices): the card still describes that person. A card an
    override marks ``{"mixed": true}`` is never partial, nor is an unnamed card or a group role ("crowd"). A named card
    with ``mixed_with`` whose role itself says mixed ("mixed-speaker cluster", "merged voices") stays a mix."""
    if speaker.get("mixed") or not speaker.get("name"):
        return False
    role = str(speaker.get("role") or "")
    if GROUP_ROLE.search(role):
        return False
    if PARTIAL_MIXED_ROLE.search(role):
        return True
    return bool(normalize_mixed_with(speaker.get("mixed_with"))) and not MIXED_ROLE.search(role)


def _is_mixed(speaker: dict[str, Any]) -> bool:
    """A card whose role the LLM wrote as a group of voices, or that a ``{"mixed": true}`` override marks: no one
    person. A partial mix (``is_partially_mixed``) is one person; an unnamed card with ``mixed_with`` is a mix."""
    if speaker.get("mixed"):
        return True
    if is_partially_mixed(speaker):
        return False
    return (bool(MIXED_ROLE.search(str(speaker.get("role") or "")))
            or (not speaker.get("name") and bool(normalize_mixed_with(speaker.get("mixed_with")))))


def apply_cast_host(speakers: list[dict[str, Any]], cast: dict[str, Any] | None,
                    protected: frozenset[str] = frozenset()) -> None:
    """A card whose role is the show's host or narrator ("host", "host and narrator") and that has no name gets the
    season host from the cast (name and gender). A name already given (LLM, subtitles, a person) stays."""
    from stt.cast import host_member

    host = host_member(cast) if cast else None
    if host is None or not host.get("name"):
        return
    for speaker in speakers:
        # the role's first clause says who it is; a note after it ("Host and narrator; cluster also includes contestant
        # dialogue", S01E01 without subtitle names) left the host unnamed: 168 lines in a generic voice
        role = re.split(r"[;(]", str(speaker.get("role") or ""))[0]
        if (speaker.get("name") or not speaker.get("cues") or speaker["id"] in protected
                or not HOST_ROLE.search(role) or NOT_HOST_ROLE.search(role)):
            continue
        speaker.update({"name": host["name"], "name_source": "cast_host",
                        "name_evidence": f"role '{role}': the season host in the cast"})
        if host.get("gender") in ("male", "female"):
            speaker.update({"gender": host["gender"], "gender_source": "cast"})
            speaker.pop("gender_conflict", None)
        log.info("cast host: %s (%s) is %s", speaker["id"], role, host["name"])


def _same_as_target(speaker: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """The first named card along the ``same_as`` pointers from ``speaker`` (None: a cycle, a dead end or an unknown id)."""
    seen = {speaker["id"]}
    target_id = speaker.get("same_as")
    while target_id and target_id not in seen:
        seen.add(target_id)
        target = by_id.get(target_id)
        if target is None or target.get("name"):
            return target
        target_id = target.get("same_as")
    return None


def apply_same_as(speakers: list[dict[str, Any]], protected: frozenset[str] = frozenset()) -> None:
    """A nameless card the LLM marked ``same_as`` another card takes the name and gender of that card's person (the
    first named card along a chain). A cycle, an unknown id, a group of voices (mixed card) on either side, a name already
    on the card and a gender conflict leave the card as it is."""
    from stt.voice_bank import sure_name

    by_id = {s["id"]: s for s in speakers}
    for speaker in speakers:
        if not speaker.get("same_as") or speaker.get("name") or speaker["id"] in protected or _is_mixed(speaker):
            continue
        target = _same_as_target(speaker, by_id)
        if target is None or _is_mixed(target):
            log.info("same_as: %s -> %s ignored (cycle, unknown id or no named person)", speaker["id"], speaker["same_as"])
            continue
        mine, theirs = speaker.get("gender"), target.get("gender")
        if mine in ("male", "female") and theirs in ("male", "female") and mine != theirs:
            log.info("same_as: %s -> %s ignored (gender %s vs %s)", speaker["id"], target["id"], mine, theirs)
            continue
        speaker.update({"name": target["name"], "name_source": "same_as",
                        "name_evidence": f"the LLM marked this voice as the same person as {target['id']}"})
        if theirs in ("male", "female"):
            src = target.get("gender_source") or "text"
            speaker.update({"gender": theirs, "gender_source": "same_as" if src == "manual" else src})
        if sure_name(target):  # the name is as sure as the card it was copied from
            speaker["llm_confidence"] = max(speaker.get("llm_confidence") or 0, target.get("llm_confidence") or 0, 0.9)
        log.info("same_as: %s merged into %s (%s)", speaker["id"], target["id"], target["name"])


def apply_overrides(speakers: list[dict[str, Any]], overrides: dict[str, dict[str, Any]]) -> None:
    for speaker in speakers:
        override = overrides.get(speaker["id"])
        if override:
            if "gender" in override:
                speaker.setdefault("voice_gender", speaker.get("gender"))
            speaker.update(override)
            if "gender" in override:
                speaker["gender_source"] = "manual"
                speaker.pop("gender_conflict", None)
            elif "mixed" in override:
                speaker.pop("gender_conflict", None)


def update_records(records: list[dict[str, Any]], speakers: list[dict[str, Any]]) -> None:
    by_id = {s["id"]: s for s in speakers}
    for record in records:
        speaker = by_id.get(record.get("speaker"))
        if speaker:
            record["gender"] = speaker.get("gender", "unknown")
            record["speaker_name"] = speaker.get("label_ru") or speaker.get("name")
            if speaker.get("person_id"):  # the permanent person (stt.voice_bank) beside the local id
                record["person_id"] = speaker["person_id"]
            else:
                record.pop("person_id", None)


def name_speakers(
    folder: Path, model: str, *, use_llm: bool = True, reasoning: str | None = None, glossary: str = "",
    bank_path: Path | None = None, cast_path: Path | None = None, saved_llm: bool = False,
    identities: bool = True, nonperson_guard: Any = None, merge_identities: bool = True, team_cards: bool = False,
    allow_voice_reconcile: bool = True,
) -> list[dict[str, Any]]:
    """Name the speakers of ``folder`` (see the module doc). ``nonperson_guard``: ``stt.tribes.NonpersonGuard`` (None: no
    guard, names are taken as given). ``merge_identities`` off (anime): the voice bank names nobody by voice and merges
    no names by spelling. Cards the bank knows carry its permanent ``person_id``. ``team_cards`` (``show.card_kind``
    "team"): the LLM is told about team cards and a team named as one person is undone (``team_names``).
    ``allow_voice_reconcile`` off: the LLM's gender stays even against a sure voice (``reconcile_voice_gender``)."""
    speakers_path, subs_path = folder / "speakers.json", folder / "subs.en.json"
    speakers, records = load_json(speakers_path), load_json(subs_path)
    bank = voice_bank.VoiceBank.load(bank_path, merge_identities=merge_identities) if bank_path else None
    cast = load_json(cast_path) if cast_path and cast_path.exists() else None
    nonpersons = nonperson_guard.names(cast) if nonperson_guard is not None else None
    if bank is not None:
        voice_bank.attach_matches(speakers, bank, folder.name)
        reject_nonperson_names(speakers, cast, nonpersons)  # the LLM is not shown a tribe as a voice match
    saved_path = folder / "speakers.llm.json"
    if saved_llm and saved_path.exists():  # apply the earlier answer again, no request
        apply_cards(speakers, load_json(saved_path).get("cards", []), cast=cast, allow_voice_reconcile=False)
        log.info("LLM naming: the saved answer %s", saved_path.name)
    elif use_llm:
        client = OpenRouterClient(model, reasoning=reasoning)
        from stt.cast import cast_text

        prompt = build_prompt([s for s in speakers if s.get("cues")], records, glossary=glossary,
                              cast=cast_text(cast) if cast else "")
        progress.tick(0, 1, "requests")
        answer = client.chat_json(SYSTEM_PROMPT + (TEAM_NOTE if team_cards else ""), prompt)
        progress.tick(1, 1, "requests")
        cards = answer.get("speakers", []) if isinstance(answer, dict) else answer
        save_json(saved_path, {"model": model, "usage": client.usage.to_dict(), "cards": cards})
        apply_cards(speakers, cards, cast=cast, allow_voice_reconcile=False)
        log.info("LLM naming: %s", client.usage.to_dict())
    override_path = folder / "speakers.override.json"
    overrides = load_json(override_path) if override_path.exists() else {}
    protected = frozenset(i for i, o in overrides.items() if "name" in o)  # a person's name is never replaced
    if team_cards:
        for note in team_names(speakers, cast, protected):
            log.info("names: %s", note)
    for note in reject_nonperson_names(speakers, cast, nonpersons, protected):  # the LLM's names and bank matches
        log.info("names: %s", note)
    apply_subtitle_names(speakers, cast, russian_names(folder), nonpersons)
    if bank is not None:
        for note in voice_bank.resolve(speakers, merge=merge_identities):
            log.info("voice bank: %s", note)
    apply_cast_host(speakers, cast, protected)
    apply_overrides(speakers, overrides)  # before the merge: a card a person named is the one others point to
    apply_same_as(speakers, protected)
    reconcile_voice_gender(speakers, cast=cast, allow_voice_reconcile=allow_voice_reconcile)
    if cast:  # cast spellings; names not in the cast and gender conflicts listed
        from stt.cast import check_speakers

        for note in check_speakers(speakers, cast):
            log.info("cast: %s", note)
    apply_overrides(speakers, overrides)
    for note in reject_nonperson_names(speakers, cast, nonpersons, protected):  # e.g. copied along ``same_as``
        log.info("names: %s", note)
    if bank is not None and identities:  # voices without a name: season identities (V01, ...)
        for note in voice_bank.resolve_identities(speakers, bank, folder.name, records):
            log.info("voice bank: %s", note)
    if bank is not None:
        added = bank.add_episode(folder.name, speakers, records, nonpersons=nonpersons, cast=cast, keep=protected)
        bank.save()
        log.info("voice bank: %d prints from this episode, %d prints and %d pool entries in %s", added,
                 len(bank.prints), len(bank.ref_pool), bank.path)
    update_records(records, speakers)
    save_json(speakers_path, speakers)
    save_json(subs_path, records)
    for s in speakers:
        if s.get("cues"):
            log.info(
                "%s %-22s %-7s (%s) %s",
                s["id"], s.get("label_ru") or "-", s.get("gender"), s.get("gender_source"), s.get("name") or "",
            )
    return speakers


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Name speakers and reconcile gender with an LLM")
    parser.add_argument("folder", help="Output folder of stt.transcribe")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter model id")
    parser.add_argument("--no-llm", action="store_true", help="Only apply speakers.override.json")
    parser.add_argument("--glossary", default=None, help="glossary.txt from stt.glossary (canonical names)")
    parser.add_argument("--voice-bank", type=Path, default=None, help="Season voice bank (stt.voice_bank)")
    parser.add_argument("--cast", type=Path, default=None, help="Season cast from the web (stt.cast)")
    parser.add_argument("--no-identities", action="store_true",
                        help="Do not give unnamed voices season identities (V01, ...) in the voice bank")
    parser.add_argument("--no-merge-identities", action="store_true",
                        help="Never name a voice by the bank's prints or merge names by spelling (anime)")
    parser.add_argument("--team-cards", action="store_true",
                        help="Name cards of two people are teams: never one speaker named \"A & B\" (show.card_kind team)")
    parser.add_argument("--no-voice-gender-reconcile", action="store_true",
                        help="Keep the LLM's gender even when a sure voice estimate says the opposite")
    parser.add_argument("--saved-llm", action="store_true",
                        help="Apply the saved speakers.llm.json instead of asking the LLM again")
    parser.add_argument(
        "--reasoning",
        default="medium",
        choices=["default", "off", "minimal", "low", "medium", "high"],
        help="Reasoning effort; 'off' disables it (some providers ignore effort and think until the token limit)",
    )
    from stt.tribes import NonpersonGuard, add_guard_args

    add_guard_args(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    reasoning = None if args.reasoning == "default" else args.reasoning
    glossary = Path(args.glossary).read_text(encoding="utf-8") if args.glossary else ""
    name_speakers(Path(args.folder), args.model, use_llm=not args.no_llm, reasoning=reasoning, glossary=glossary,
                  bank_path=args.voice_bank, cast_path=args.cast, saved_llm=args.saved_llm,
                  identities=not args.no_identities, merge_identities=not args.no_merge_identities,
                  team_cards=args.team_cards, allow_voice_reconcile=not args.no_voice_gender_reconcile,
                  nonperson_guard=NonpersonGuard.from_args(args.nonpersons, args.nonperson_extra))


if __name__ == "__main__":
    main()
