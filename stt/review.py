"""Lines worth checking by ear: voiced in the wrong gender or as the wrong speaker?

Each voiced line of ``subs.ru.json`` is heard twice:

- the age/gender model (the one that profiles the speakers) on the line's own audio: a
  confident (0.9+) other gender than the voice used, when the line does not clearly sound like
  its own speaker (print similarity under 0.35);
- its WeSpeaker voice print against the episode's speakers: clearly closer (0.15+) to another
  speaker than to its own.

The gender model hears the voices separated from music and effects (Hybrid Demucs, as in the
mix): music under narration made it hear the host as "female" (S29E01-E04: 30 of 72 gender flags
before). Shouts and crowd noise still fool it, so this is a list for a person, not an automatic
fix. Writes:

- every line whose gender ``stt.line_gender`` changed by voice (``gender_by_voice``) is listed whatever the
  signals say, with a Russian ``note`` and a ``fix`` that undoes it (unless a person already set that line's gender);
- ``review.json``: one entry per suspicious line - its number in ``subs.ru.srt``, time,
  speaker, the voice used, what the audio sounds like, English and Russian text, and a
  ready ``fix`` to copy into ``corrections.json``;
- lines ``stt.line_gender`` did not re-gender because the sound is distorted (``voice_override.distorted_hints`` of
  ``line_gender.json``: radio, shouting, echo) get a note and a ``fix`` with the heard gender
  (``distorted_gender_hint``);
- lines its own-speaker guard kept unchanged (``voice_override.own_voice_hints``) get a matching Russian note
  (``own_voice_hint``), not a suggested opposite-gender correction;
- a speaker that looks like a mixed cluster (``own_voice/report.json``: mixed voices or more than
  ``MIXED_DROPPED_SHARE`` of the speech dropped as another voice; a card with ``mixed_with``) gets one entry on its
  longest line (``speaker_check``);
- ``review.srt``: the same lines only (numbers as in ``subs.ru.srt``), for Subtitle Edit next to
  the original video.

``corrections.json`` (``{"123": {"gender": "female"}, "130": {"speaker": "Julie McGee"},
"140": {"text": "..."}, "141": {"skip": true}, "142": {"start": 61000, "end": 63500}}``, times in ms) is
applied by ``stt.dub``; ``stt.run`` redoes the dubbing script and the voice-over when the file is newer than the last dub.

    subs_env/bin/python -m stt.review output/stt/<episode>
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import re
import sys
from pathlib import Path
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np

from stt.runner import load_json, save_json

log = logging.getLogger("stt.review")

GENDER_P = 0.9  # the gender model must be this sure of the other gender
MIN_GENDER_S = 0.7  # lines shorter than this are not judged by gender
MAX_GENDER_S = 10.0  # longer lines: their first seconds are enough
VOICE_MIN = 0.6  # another speaker's print must be at least this close ...
VOICE_MARGIN = 0.15  # ... and this much closer than the line's own speaker
MIN_VOICE_S = 1.0
OWN_VOICE_OK = 0.35  # a line this close to its own speaker's print is not flagged for gender alone
GENDER_RU = {"male": "мужской", "female": "женский"}
MIXED_DROPPED_SHARE = 0.25  # own_voice dropped more than this share of a speaker's speech as another voice
MIXED_REASONS = ("mixed voices", "do not agree")  # own_voice reasons that mean a mixed cluster
# (S29: the host's shouts heard as "female" matched his print at 0.36-0.76; other gender flags under 0.31)


def _clock(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    return f"{ms // 3_600_000:02d}:{ms // 60_000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def suspects(records: list[dict[str, Any]], speakers: list[dict[str, Any]], audio: np.ndarray, rate: int,
             gender_of: Any, embed: Any, skip: set[int] = frozenset(), offset: float = 0.0,
             voices: np.ndarray | None = None, fixed_gender: set[str] = frozenset(),
             line_prints: Mapping[tuple[int, int], np.ndarray] | None = None) -> list[dict[str, Any]]:
    """Suspicious voiced lines; ``gender_of(audio) -> (p_female, p_male)``, ``embed(audio, rate) -> unit vector``.

    ``offset``: media time of the first sample of ``audio`` (a test piece starts mid-episode);
    ``voices``: the audio's separated voices (same rate and length), heard by the gender model;
    ``fixed_gender``: line numbers (as in ``corrections.json``) a person already gave a gender: their
    ``gender_by_voice`` is not listed again; ``line_prints``: prints already made, by ``(start, end)`` of the line in
    ms (``stt.line_prints``), used instead of ``embed``."""
    from stt.voice_bank import _unit

    cards = {s["id"]: s for s in speakers}
    prints = {s["id"]: _unit(s["embedding"]) for s in speakers if s.get("embedding")}
    out = []
    for r in records:
        if r["index"] in skip or not " ".join(r["text"]).strip():
            continue
        start, end = r["start"] / 1000, r["end"] / 1000
        span = slice(max(0, int((start - offset) * rate)), max(0, int((end - offset) * rate)))
        segment = audio[span]
        if len(segment) < rate // 10:  # outside the decoded audio
            continue
        voice_only = voices[span] if voices is not None else segment
        voice = r.get("gender")
        entry: dict[str, Any] = {}
        own = r.get("speaker")
        sims: dict[str, float] = {}
        if _wants_print(r, own, prints):
            saved = line_prints.get((int(r["start"]), int(r["end"]))) if line_prints is not None else None
            vector = saved if saved is not None else embed(segment, rate)
            sims = {sid: float(vector @ p) for sid, p in prints.items()}
        if end - start >= MIN_GENDER_S and voice in ("male", "female") and sims.get(own, 0.0) < OWN_VOICE_OK:
            p_female, p_male = gender_of(voice_only[: int(MAX_GENDER_S * rate)])
            heard, p = ("female", p_female) if p_female > p_male else ("male", p_male)
            if heard != voice and p >= GENDER_P:
                entry.update(heard=f"{heard} ({p:.2f})", fix={"gender": heard})
        if sims:
            best = max(sims, key=lambda sid: sims[sid])
            if best != own and sims[best] >= VOICE_MIN and sims[best] - sims[own] >= VOICE_MARGIN:
                other = cards[best]
                name = other.get("name") or other.get("label_ru") or best
                entry["sounds_like"] = f"{name} ({sims[best]:.2f}; own speaker {sims[own]:.2f})"
                entry["fix"] = {"speaker": name}
        by_voice = r.get("gender_by_voice")
        if by_voice and str(r["index"]) not in fixed_gender:  # always listed, with a fix that undoes it
            theirs = by_voice.get("speaker_gender")
            sure = by_voice["p_female"] if voice == "female" else 1 - by_voice["p_female"]
            who = (cards.get(own) or {}).get("label_ru") or (cards.get(own) or {}).get("name") or own
            entry.update(
                changed_by_voice=f"{voice} ({sure:.2f})", fix={"gender": theirs},
                note=f"Род изменён по голосу: {GENDER_RU.get(voice, voice)} (уверенность {sure:.2f}".replace(".", ",")
                     + f"); герой — {who} ({GENDER_RU.get(theirs, theirs)})")
        if entry:
            card = cards.get(own, {})
            out.append({
                "line": r["index"], "cue_key": stable_cue_key(r), "time": _clock(start), "end_time": _clock(end),
                "speaker": r.get("speaker_name") or card.get("name") or own, "speaker_id": own,
                "voice": voice, **entry, "overlap": bool(r.get("overlap")),
                "both_signals": "heard" in entry and "sounds_like" in entry,
                "text_en": " ".join(r.get("text_en") or []), "text_ru": " ".join(r["text"]),
            })
    return out


def _wants_print(r: Mapping[str, Any], own: Any, prints: Collection[str]) -> bool:
    """Whether ``suspects`` compares line ``r`` with the speakers' prints."""
    return (r["end"] - r["start"]) / 1000 >= MIN_VOICE_S and own in prints and len(prints) > 1


def _segment(audio: np.ndarray, rate: int, r: Mapping[str, Any], offset: float) -> np.ndarray:
    """The audio of line ``r`` (``offset``: media time of the first sample, s)."""
    return audio[max(0, int((r["start"] / 1000 - offset) * rate)):max(0, int((r["end"] / 1000 - offset) * rate))]


def _checkpoint_sha256() -> str:
    """Identity of the voice-print weights ``SegmentEmbedder`` runs: the print space's name plus the content hash of
    the fine-tuned checkpoint (``STT_SPEAKER_CHECKPOINT``) when one is set, so new weights at the same path are not
    mistaken for the old ones."""
    from stt.refine_speakers import runtime_checkpoint
    from stt.voice_bank import embedding_model_name

    name = embedding_model_name()
    path = runtime_checkpoint()
    if path is None:
        return name
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return f"{name}:{digest.hexdigest()}"


def cached_line_prints(folder: Path, records: list[dict[str, Any]], speakers: list[dict[str, Any]],
                       audio: np.ndarray, rate: int, embedder: Any, skip: Collection[int] = frozenset(),
                       offset: float = 0.0) -> dict[tuple[int, int], np.ndarray]:
    """Prints of the lines ``suspects`` compares with the speakers, by ``(start, end)`` ms, kept in
    ``line_prints.review.segment.npz`` (``stt.line_prints``): a rerun or renumbered lines are not embedded again.
    ``embedder()`` returns the ``embed(audio, rate)`` function; it is called only when a line is missing."""
    from stt.line_prints import LinePrintCache

    prints = {s["id"] for s in speakers if s.get("embedding")}
    spans: list[tuple[int, int]] = []
    for r in records:
        if r["index"] in skip or not " ".join(r.get("text") or []).strip():
            continue
        if _wants_print(r, r.get("speaker"), prints) and len(_segment(audio, rate, r, offset)) >= rate // 10:
            spans.append((int(r["start"]), int(r["end"])))
    if not spans:
        return {}
    cache = LinePrintCache.open(folder, "review.segment", audio_path=folder / "audio.wav", offset_ms=offset * 1000.0,
                                model_sha256=_checkpoint_sha256())

    def compute(missing: list[tuple[int, int]]) -> np.ndarray:
        embed = embedder()
        return np.stack([np.asarray(embed(_segment(audio, rate, {"start": s, "end": e}, offset), rate),
                                    dtype=np.float32).reshape(-1) for s, e in missing])

    return cache.get_or_compute(spans, compute)


def _ru_number(value: float) -> str:
    return f"{value:.2f}".replace(".", ",")


def _base_entry(r: dict[str, Any], cards: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """A ``review.json`` entry of line ``r`` with no signal yet (the fields every entry has)."""
    own = r.get("speaker")
    card = cards.get(own, {})
    return {"line": r["index"], "cue_key": stable_cue_key(r), "time": _clock(r["start"] / 1000), "end_time": _clock(r["end"] / 1000),
            "speaker": r.get("speaker_name") or card.get("name") or own, "speaker_id": own, "voice": r.get("gender"),
            "overlap": bool(r.get("overlap")), "both_signals": False,
            "text_en": " ".join(r.get("text_en") or []), "text_ru": " ".join(r.get("text") or [])}


def _confidence(p_female: Any, heard: str) -> float | None:
    """How sure the classifier was of ``heard`` (0..1) from a saved ``p_female``; None when it is not a usable
    number (missing, text, ``NaN``)."""
    if isinstance(p_female, bool) or not isinstance(p_female, (int, float)) or not math.isfinite(p_female):
        return None
    p = min(max(float(p_female), 0.0), 1.0)
    return p if heard == "female" else 1 - p


def _card_person(card: dict[str, Any]) -> dict[str, str]:
    """Who a speaker card is, in the format of ``stt.own_voice.speaker_person``."""
    return {k: str(card[k]) for k in ("person_id", "name", "identity", "label_ru") if card.get(k)}


def _mixed_note(speaker: dict[str, Any], own_voice: dict[str, Any] | None) -> str | None:
    """Why a speaker looks like a mixed cluster (a Russian note), None when it does not."""
    from stt.speakers import is_partially_mixed, normalize_mixed_with

    notes = []
    info = own_voice or {}
    reason = str(info.get("reason") or "")
    total = float(info.get("total_speech_s") or 0.0)
    dropped = float(info.get("dropped_voice_s") or 0.0)
    if any(word in reason for word in MIXED_REASONS):
        notes.append(f"Подозрение на смешанный кластер (own_voice: {reason})")
    elif total > 0 and dropped / total > MIXED_DROPPED_SHARE:
        notes.append(f"Подозрение на смешанный кластер (own_voice отбросил {round(100 * dropped / total)}% речи "
                     "как чужой голос)")
    mixed_with = normalize_mixed_with(speaker.get("mixed_with"))
    if mixed_with:
        notes.append(f"Смешанный кластер (mixed_with: {', '.join(mixed_with)})")
    elif is_partially_mixed(speaker):
        notes.append(f"Частично смешанный кластер ({speaker.get('role')})")
    return "; ".join(notes) or None


def review_hints(records: list[dict[str, Any]], speakers: list[dict[str, Any]], *,
                 distorted_hints: list[dict[str, Any]] | None = None,
                 own_voice_hints: list[dict[str, Any]] | None = None,
                 own_voice_report: dict[str, Any] | None = None, fixed_gender: Collection[str] = frozenset(),
                 skip: Collection[int] = frozenset()) -> list[dict[str, Any]]:
    """Entries for lines whose gender was left alone because the sound is distorted or matches their own speaker
    (``distorted_hints`` / ``own_voice_hints`` of ``line_gender.json``), and for mixed clusters (``own_voice_report``:
    the ``speakers`` of ``own_voice/report.json``; a card's ``mixed_with``). ``fixed_gender``: line numbers a person
    already gave a gender.

    Both sources may be older than the subtitles, so a hint is used only when it still fits the line: the line has
    text, belongs to the speaker the hint names and is not voiced in the heard gender already. An ``own_voice`` entry
    with a ``person`` is used only while its ``Sxx`` is still that person (the season voices stage renumbers the
    speakers)."""
    from stt.own_voice import same_person

    cards = {s["id"]: s for s in speakers}
    by_index = {r["index"]: r for r in records}
    out: dict[int, dict[str, Any]] = {}
    for hint, own_guard in ([(h, False) for h in distorted_hints or []]
                            + [(h, True) for h in own_voice_hints or []]):
        try:
            index = int(hint["index"])
        except (KeyError, TypeError, ValueError):
            continue
        heard = hint.get("heard_gender")
        r = by_index.get(index)
        if r is None or index in skip or str(index) in fixed_gender or heard not in ("male", "female"):
            continue
        if not " ".join(r.get("text") or []).strip():
            continue
        if hint.get("speaker") and hint["speaker"] != r.get("speaker"):  # the line went to another speaker since
            continue
        if r.get("gender") == heard:  # nothing to fix
            continue
        if own_guard and (r.get("gender") not in ("male", "female") or r.get("gender") != hint.get("speaker_gender")):
            continue
        sure = _confidence(hint.get("p_female"), heard)
        if own_guard:
            if index in out and out[index].get("distorted_gender_hint"):
                continue  # keep the distorted-line suggestion intact rather than overwriting its note
            entry = out.setdefault(index, _base_entry(r, cards))
            entry.update(own_voice_hint=True, heard=heard if sure is None else f"{heard} ({sure:.2f})",
                         note="Похоже на своего говорящего, пол оставлен; проверьте вручную")
            continue
        entry = out.setdefault(index, _base_entry(r, cards))
        flags = hint.get("acoustic_flags")
        entry.update(distorted_gender_hint=True, acoustic_flags=list(flags) if isinstance(flags, list) else [],
                     heard=heard if sure is None else f"{heard} ({sure:.2f})", fix={"gender": heard},
                     note=("Пол по голосу не изменён автоматически из-за искажения звука (радио/крик/эхо); похоже на "
                           f"{GENDER_RU[heard]}{'' if sure is None else f' ({_ru_number(sure)})'}, проверьте вручную"))
    speakers_info = (own_voice_report or {}).get("speakers") if isinstance(own_voice_report, dict) else None
    speakers_info = speakers_info if isinstance(speakers_info, dict) else {}
    for speaker in speakers:
        info = speakers_info.get(speaker["id"])
        if not isinstance(info, dict):
            info = None
        elif isinstance(info.get("person"), dict) and not same_person(info["person"], _card_person(speaker)):
            info = None  # the report is about whoever had this id before the speakers were renumbered
        note = _mixed_note(speaker, info)
        if note is None:
            continue
        lines = [r for r in records if r.get("speaker") == speaker["id"] and r["index"] not in skip
                 and " ".join(r.get("text") or []).strip()]
        if not lines:
            continue
        longest = max(lines, key=lambda r: (r["end"] - r["start"], -r["index"]))
        entry = out.setdefault(longest["index"], _base_entry(longest, cards))
        entry["speaker_check"] = True
        entry["note"] = f"{entry['note']}; {note}" if entry.get("note") else note
    return [out[k] for k in sorted(out)]


def merge_review_hints(items: list[dict[str, Any]], hints: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``items`` of ``suspects`` with ``hints`` (``review_hints``) added, one entry per line, ordered by line. A hint
    on a line already listed adds its note and marks; the two ``fix`` are joined, the keys of the existing one win
    (a ``{"speaker": ...}`` fix gets the hint's ``gender`` beside it). Neither list nor its entries are changed."""
    by_line = {item["line"]: dict(item) for item in items}
    for hint in hints:
        item = by_line.get(hint["line"])
        if item is None:
            by_line[hint["line"]] = dict(hint)
            continue
        for key in ("distorted_gender_hint", "own_voice_hint", "acoustic_flags", "speaker_check"):
            if key in hint:
                item[key] = hint[key]
        if "heard" not in item and "heard" in hint:
            item["heard"] = hint["heard"]
        fixes = [dict(f) for f in (hint.get("fix"), item.get("fix")) if isinstance(f, dict)]
        if fixes:
            merged_fix = {k: v for fix in fixes for k, v in fix.items()}
            if hint.get("own_voice_hint") and not item.get("distorted_gender_hint"):
                merged_fix.pop("gender", None)
            if merged_fix:
                item["fix"] = merged_fix
            else:
                item.pop("fix", None)
        else:
            item.pop("fix", None)
        if hint.get("note") and hint["note"] not in str(item.get("note") or ""):
            item["note"] = f"{item['note']}; {hint['note']}" if item.get("note") else hint["note"]
    return [by_line[k] for k in sorted(by_line)]


def load_gender_hints(folder: Path, cues: Sequence[Mapping[str, Any]] | None = None
                      ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read ``distorted_hints`` and ``own_voice_hints`` from ``<folder>/line_gender.json`` in one pass."""
    path = folder / "line_gender.json"
    try:
        data = load_json(path) if path.exists() else {}
    except (OSError, ValueError):
        return [], []
    if isinstance(data, dict) and data.get("cues_sha1") and cues is not None:
        from stt.acoustic import cues_fingerprint

        if data["cues_sha1"] != cues_fingerprint(cues):
            log.warning("review: %s was made for other subtitles; its line-gender hints are skipped", path)
            return [], []
    override = data.get("voice_override") if isinstance(data, dict) else None
    if not isinstance(override, dict):
        return [], []
    distorted = override.get("distorted_hints")
    own_voice = override.get("own_voice_hints")
    return ([h for h in distorted if isinstance(h, dict)] if isinstance(distorted, list) else [],
            [h for h in own_voice if isinstance(h, dict)] if isinstance(own_voice, list) else [])


def load_distorted_hints(folder: Path, cues: Sequence[Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """``voice_override.distorted_hints`` of ``<folder>/line_gender.json`` (empty when missing or unreadable).

    With ``cues`` (the current subtitles) a file whose ``cues_sha1`` (``stt.acoustic.cues_fingerprint``: line numbers
    and times, not the text, so English and Russian subtitles give the same one) is of other subtitles gives no
    hints: its line numbers point at other lines. A file of an older version without ``cues_sha1`` is not checked."""
    return load_gender_hints(folder, cues)[0]


def load_own_voice_hints(folder: Path, cues: Sequence[Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Own-speaker guard hints, with the same subtitle-fingerprint check as distorted hints."""
    return load_gender_hints(folder, cues)[1]


def load_own_voice_report(folder: Path) -> dict[str, Any]:
    """``<folder>/own_voice/report.json``, completed by the ``<sid>.json`` of prompts it does not list (not the
    parts of split speakers: ``split.json``, ``<sid>@<first start ms>.json``)."""
    out_dir = folder / "own_voice"
    report: dict[str, Any] = {"speakers": {}}
    try:
        data = load_json(out_dir / "report.json") if (out_dir / "report.json").exists() else {}
    except (OSError, ValueError):
        data = {}
    if isinstance(data, dict) and isinstance(data.get("speakers"), dict):
        report["speakers"].update(data["speakers"])
    for meta in sorted(out_dir.glob("*.json")) if out_dir.is_dir() else []:
        if meta.name in ("report.json", "split.json") or meta.stem in report["speakers"] or "." in meta.stem \
                or "@" in meta.stem:  # split.json and <sid>@<ms>.json: the parts of a split speaker (stt.voice_split)
            continue
        try:
            info = load_json(meta)
        except (OSError, ValueError):
            continue
        if isinstance(info, dict) and "total_speech_s" in info and info.get("subcluster") is None:
            report["speakers"][meta.stem] = {"status": "built", "reason": info.get("reason"),
                                             "dropped_voice_s": info.get("dropped_voice_s"),
                                             "total_speech_s": info.get("total_speech_s"),
                                             "degraded": info.get("degraded"),
                                             "acoustic_flags": info.get("acoustic_flags") or []}
            if isinstance(info.get("person"), dict):  # lets review_hints drop a prompt of a renumbered speaker
                report["speakers"][meta.stem]["person"] = info["person"]
    return report


def write_review(folder: Path, items: list[dict[str, Any]]) -> None:
    save_json(folder / "review.json", items)
    blocks = []
    sign = {"male": "M", "female": "F"}
    for item in items:
        what = []
        if "heard" in item:
            what.append(f"voice {sign.get(item.get('voice'), '?')}, heard {item['heard']}")
        if "sounds_like" in item:
            what.append(f"sounds like {item['sounds_like']}")
        if "note" in item:
            what.append(item["note"])
        blocks.append(f"{item['line']}\n{item['time']} --> {item['end_time']}\n"
                      f"#{item['line']} {item['speaker']}: {'; '.join(what)}\n{item['text_ru']}\n")
    (folder / "review.srt").write_text("\n".join(blocks), encoding="utf-8")


def separated_voices(audio: np.ndarray, rate: int, device: str = "cuda") -> np.ndarray:
    """The voices of a mono recording without music and effects (same rate and length)."""
    import soxr

    from stt.separate import VocalSeparator

    separator = VocalSeparator(device)
    up = soxr.resample(audio.astype(np.float32), rate, separator.rate)
    vocals = separator.separate_long(np.stack([up, up])).mean(0)
    return soxr.resample(vocals, separator.rate, rate)[: len(audio)].astype(np.float32)


def load_cached_separated_voices(folder: Path, rate: int, n_samples: int, *,
                                 offset_s: float = 0.0) -> np.ndarray | None:
    """The episode's separated voices cached in ``<folder>/separation`` (by the mix or an earlier review) as mono
    float32 at ``rate``, ``n_samples`` long; None when there is none made for this audio. ``offset_s``: media time of
    the audio's first sample. One reader for every stage: ``stt.mix.load_cached_vocals_mono``."""
    from stt.mix import load_cached_vocals_mono

    return load_cached_vocals_mono(Path(folder) / "separation", rate, n_samples, expected_start_s=offset_s,
                                   audio_path=Path(folder) / "audio.wav")


def save_separated_voices(folder: Path, voices: np.ndarray, rate: int, *, offset_s: float = 0.0) -> None:
    """Keep ``voices`` (separated here because the cache was missing or rejected) in ``<folder>/separation``, replacing
    a stale copy: ``stt.mix.write_vocals_16k`` with ``force=True``."""
    from stt.mix import write_vocals_16k

    write_vocals_16k(Path(folder) / "separation", voices, rate, start_s=offset_s,
                     audio_path=Path(folder) / "audio.wav", force=True)


def dub_report(folder: Path) -> Path:
    """The dub report whose skipped lines the review leaves out: ``dub.report.json``, else (only per-engine reports)
    ``dub.report.f5.json``, else any ``dub.report.<engine>.json``; the returned path may not exist."""
    report = folder / "dub.report.json"
    if report.exists():
        return report
    f5 = folder / "dub.report.f5.json"
    if f5.exists():
        return f5
    return next(iter(sorted(folder.glob("dub.report.*.json"))), report)


def review(folder: Path, device: str = "cuda") -> list[dict[str, Any]]:
    import soundfile as sf

    from stt.voice import AgeGenderEstimator
    from stt.voice_bank import SegmentEmbedder

    records, speakers = load_json(folder / "subs.ru.json"), load_json(folder / "speakers.json")
    report = dub_report(folder)
    skip = {s["index"] for s in load_json(report).get("skipped", [])} if report.exists() else set()
    audio, rate = sf.read(str(folder / "audio.wav"), dtype="float32")
    source = folder / "source.json"
    offset = float(load_json(source).get("start") or 0.0) if source.exists() else 0.0
    voices = load_cached_separated_voices(folder, rate, len(audio), offset_s=offset)
    if voices is None:
        voices = separated_voices(audio, rate, device)
        try:
            save_separated_voices(folder, voices, rate, offset_s=offset)
        except Exception as exc:  # a full disk must not lose the review
            log.warning("review: separated voices not cached (%s)", exc)
    estimator = AgeGenderEstimator(device)
    estimator.load()

    def gender_of(segment: np.ndarray) -> tuple[float, float]:
        _, probs = estimator.predict(segment)
        return float(probs[0]), float(probs[1])

    corrections = folder / "corrections.json"
    fixed_gender: set[str] = set()
    if corrections.exists():
        fixes = load_json(corrections)
        fixed_gender = {str(r["index"]) for _, fix, r in resolve_corrections(records, fixes)
                        if r is not None and "gender" in fix}
    embedder: list[Any] = []  # loaded only when a line's print is not cached

    def get_embed() -> Any:
        if not embedder:
            embedder.append(SegmentEmbedder(device))
        return embedder[0]

    line_prints = cached_line_prints(folder, records, speakers, audio, rate, get_embed, skip, offset)
    items = suspects(records, speakers, audio, rate, gender_of, lambda seg, sr: get_embed()(seg, sr), skip, offset,
                     voices, fixed_gender, line_prints=line_prints)
    english = folder / "subs.en.json"  # what stt.line_gender numbered its hints by; the same lines as the Russian
    current = load_json(english) if english.exists() else records
    distorted_hints, own_voice_hints = load_gender_hints(folder, current)
    items = merge_review_hints(items, review_hints(records, speakers,
                                                   distorted_hints=distorted_hints,
                                                   own_voice_hints=own_voice_hints,
                                                   own_voice_report=load_own_voice_report(folder),
                                                   fixed_gender=fixed_gender, skip=skip))
    write_review(folder, items)
    log.info("review: %d of %d lines to check (%d with both signals) -> %s", len(items), len(records),
             sum(i["both_signals"] for i in items), folder / "review.json")
    return items


ANCHOR_IOU = 0.5  # a line still is the corrected one when its time overlaps the anchor this much
_TIME_KEY = re.compile(r"^t:(-?\d+)-(-?\d+)$")


def stable_cue_key(record: Mapping[str, Any]) -> str:
    """A ``corrections.json`` key that survives renumbering: the line's time, ``"t:<start>-<end>"`` (ms)."""
    return f"t:{int(record['start'])}-{int(record['end'])}"


def _text_sha1(record: Mapping[str, Any]) -> str:
    text = " ".join(str(t) for t in (record.get("text_en") or record.get("text") or [])).strip().lower()
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def make_correction_anchor(record: Mapping[str, Any]) -> dict[str, Any]:
    """The ``"_anchor"`` of a fix: the line's time and a hash of its English text, which find the line again when the
    lines are renumbered."""
    return {"start_ms": int(record["start"]), "end_ms": int(record["end"]), "text_en_sha1": _text_sha1(record)}


def _iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = min(a_end, b_end) - max(a_start, b_start)
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if inter > 0 and union > 0 else 0.0


def _find_by_time(records: Sequence[dict[str, Any]], start: int, end: int,
                  sha1: str | None = None) -> dict[str, Any] | None:
    """The line at exactly ``start``-``end``, else the one overlapping it most (IoU >= ``ANCHOR_IOU``), a line with
    the same text hash (``sha1``) first."""
    exact = [r for r in records if int(r["start"]) == start and int(r["end"]) == end]
    if exact:
        return next((r for r in exact if sha1 and _text_sha1(r) == sha1), exact[0])
    best: tuple[bool, float] | None = None
    found = None
    for r in records:
        iou = _iou(start, end, int(r["start"]), int(r["end"]))
        if iou < ANCHOR_IOU:
            continue
        rank = (bool(sha1) and _text_sha1(r) == sha1, iou)
        if best is None or rank > best:
            best, found = rank, r
    return found


def _anchor_of(fix: Mapping[str, Any]) -> tuple[int, int, str | None] | None:
    anchor = fix.get("_anchor")
    if not isinstance(anchor, Mapping):
        return None
    try:
        start, end = int(anchor["start_ms"]), int(anchor["end_ms"])
    except (KeyError, TypeError, ValueError):
        return None
    sha1 = anchor.get("text_en_sha1")
    return start, end, str(sha1) if sha1 else None


def _fits_anchor(record: Mapping[str, Any], anchor: tuple[int, int, str | None]) -> bool:
    """Whether ``record`` still is the anchored line: its time must overlap the anchor (IoU >= ``ANCHOR_IOU``). The
    text hash only breaks ties between overlapping lines (``_find_by_time``): the same short text ("Yeah.") elsewhere
    in the episode is another line."""
    start, end, _sha1 = anchor
    return _iou(start, end, int(record["start"]), int(record["end"])) >= ANCHOR_IOU


def correction_sort_key(key: str) -> tuple[int, int, str]:
    """Order of ``corrections.json`` keys: line numbers by number, then line times (``"t:<start>-<end>"``) by start,
    then anything else; never fails on an odd key."""
    text = str(key).strip()
    try:
        return 0, int(text), text
    except ValueError:
        pass
    match = _TIME_KEY.match(text)
    if match:
        return 1, int(match.group(1)), text
    return 2, 0, text


def resolve_corrections(records: Sequence[dict[str, Any]], corrections: Mapping[str, Mapping[str, Any]],
                        ) -> list[tuple[str, Mapping[str, Any], dict[str, Any] | None]]:
    """``(key, fix, line or None)`` of each correction. A ``"t:<start>-<end>"`` key finds its line by time (exact,
    else the best overlap, the ``_anchor`` text hash first); a number is the line's number, as before, unless the fix
    has an ``_anchor`` the line of that number no longer fits (the lines were renumbered): then the anchor finds it.

    An entry that is not an object, or a key that is neither (``"abc"``, ``"t:1.5-2"``), is logged and left out (a bad
    hand edit must not stop the dubbing); two keys on one line are logged (both are returned, the later one wins)."""
    by_index = {r["index"]: r for r in records}
    out: list[tuple[str, Mapping[str, Any], dict[str, Any] | None]] = []
    targeted: dict[int, str] = {}
    for key, fix in corrections.items():
        if not isinstance(fix, Mapping):
            log.warning("corrections: entry %s is not an object (%r); skipped", key, fix)
            continue
        anchor = _anchor_of(fix)
        text = str(key).strip()
        match = _TIME_KEY.match(text)
        record: dict[str, Any] | None
        if match:
            record = _find_by_time(records, int(match.group(1)), int(match.group(2)), anchor[2] if anchor else None)
            if record is None:
                log.warning("corrections: no line at %s", key)
        else:
            try:
                index = int(text)
            except ValueError:
                log.warning("corrections: key %r is neither a line number nor t:<start>-<end> (ms); skipped", key)
                continue
            record = by_index.get(index)
            if anchor is not None and (record is None or not _fits_anchor(record, anchor)):
                moved = _find_by_time(records, anchor[0], anchor[1], anchor[2])
                if moved is not None:
                    log.info("corrections: line %s is now line %s (found by its time %d-%d ms)", key,
                             moved["index"], anchor[0], anchor[1])
                else:
                    log.warning("corrections: line %s no longer is the line it was made for (%d-%d ms) and that line "
                                "is gone; skipped", key, anchor[0], anchor[1])
                record = moved
            elif record is None:
                log.warning("corrections: no line %s", key)
        if record is not None:
            first = targeted.setdefault(int(record["index"]), str(key))
            if first != str(key):
                log.warning("corrections: multiple keys target line %d (%s, %s)", int(record["index"]), first, key)
        out.append((str(key), fix, record))
    return out


def apply_corrections(records: list[dict[str, Any]], corrections: dict[str, dict[str, Any]],
                      speakers: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], set[int]]:
    """Apply ``corrections.json`` to translated lines: (corrected records, line numbers to skip). Lines given a new
    time (``start`` / ``end`` in ms) are put in order of their start.

    Keys are line numbers (``"42"``) or line times (``"t:<start>-<end>"``, ``stable_cue_key``); a fix may carry an
    ``"_anchor"`` (``make_correction_anchor``) that finds its line after the lines were renumbered
    (``resolve_corrections``). Lines are found before any fix is applied, so a retimed line does not move another
    fix's target."""
    from stt.voice_bank import same_person

    skip: set[int] = set()
    moved = False
    for key, fix, record in resolve_corrections(records, corrections):
        if record is None:
            continue
        if fix.get("skip"):
            skip.add(record["index"])
        if "speaker" in fix:
            wanted = str(fix["speaker"])
            card = next((s for s in speakers if wanted in (s["id"], s.get("label_ru"))
                         or (s.get("name") and same_person(s["name"], wanted))), None)
            if card is None:
                raise ValueError(f"corrections.json line {key}: no speaker {wanted!r} in speakers.json")
            record.update(speaker=card["id"], speaker_name=card.get("label_ru") or card.get("name"),
                          gender=card.get("gender", record.get("gender")))
            record.pop("gender_by_voice", None)  # the new speaker's own gender applies
        if "gender" in fix:
            if fix["gender"] not in ("male", "female"):
                raise ValueError(f"corrections.json line {key}: gender must be male or female")
            record["gender"] = fix["gender"]
            record.pop("gender_by_voice", None)  # a person's gender wins over the voice's
        if "gender" in fix or "speaker" in fix:
            card = next((s for s in speakers if s["id"] == record.get("speaker")), {})
            record["gender_changed"] = card.get("gender") in ("male", "female") and record["gender"] != card["gender"]
        if "text" in fix:
            record["text"] = fix["text"] if isinstance(fix["text"], list) else [str(fix["text"])]
        if "start" in fix or "end" in fix:
            retime(record, fix.get("start"), fix.get("end"), key)
            moved = True
    if moved:  # a line moved past its neighbour takes its place in time (the voice-over expects lines in order)
        records = sorted(records, key=lambda r: (r["start"], r["index"]))
    return records, skip


def _ms(value: Any, what: str, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
        raise ValueError(f"corrections.json line {key}: {what} must be whole milliseconds, got {value!r}")
    return int(value)


def retime(record: dict[str, Any], start: Any = None, end: Any = None, key: str = "?") -> None:
    """Move a line to ``start`` / ``end`` (ms; ``None`` keeps that edge): ``duration`` (ms) follows, and
    ``window_ms`` (the time the voice may take, past the end up to the next line) keeps its extension past the end,
    never shorter than the line itself."""
    new_start = record["start"] if start is None else _ms(start, "start", key)
    new_end = record["end"] if end is None else _ms(end, "end", key)
    if new_start < 0 or new_end <= new_start:
        raise ValueError(f"corrections.json line {key}: time must be 0 <= start < end, got {new_start}-{new_end}")
    old_span = int(record["end"]) - int(record["start"])
    new_span = new_end - new_start
    if "window_ms" in record:
        extension = max(0, int(record.get("window_ms") or old_span) - old_span)
        record["window_ms"] = new_span + extension
    record.update(start=new_start, end=new_end)
    if "duration" in record:
        record["duration"] = new_span


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List voiced lines that may have the wrong gender or speaker")
    parser.add_argument("folder", type=Path, help="Episode folder (after translate)")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    review(args.folder, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
