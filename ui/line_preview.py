"""One edited line voiced at once, for the "Проверка и правка реплик" tab ("▶ Послушать правку").

The UI calls :func:`preview_line`; the line is voiced by the episode's own engine settings
(``voiceover.<engine>.config.json`` and the rate of its ``calibration.json``) in a subprocess, so the UI process never
holds a TTS model or video memory:

    subs_env/bin/python -m ui.line_preview <job.json>

The take goes through the engine's ``prepare`` + ``synthesize_many`` with the shared TTS cache (``output/tts_cache``):
a text and voice voiced before comes back from the cache, and a new one lands there, so the next "Переозвучить
изменённое" takes it ready. A line whose text and voice are those of the voice-over is played from its own take with
no subprocess at all, and so is a preview made before (``output/line_previews/index.json``).

:func:`line_clip` finds the take of a line in the finished voice-over (``schedule1.json`` -> ``durations1.json`` /
``durations0.json``): the line alone, even without ``export/track.wav``.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
PREVIEW_DIR = REPO_ROOT / "output" / "line_previews"
ENGINE_NAMES = ("f5", "teratts", "vosk")
TIMEOUT_S = 900  # first start of an engine: RUAccent, the TTS model (ESpeech: its own environment)
GENDERS = ("male", "female")
Runner = Callable[..., Any]


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _resolve(path: str | Path) -> Path:
    """A take path as the pipeline wrote it (relative to the repository, where it runs)."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def _dub_records(folder: Path, engine: str) -> list[dict[str, Any]]:
    path = folder / f"dub.ru.{engine}.json"
    return _load(path) if path.exists() else []


def _line_records(records: list[dict[str, Any]], index: int) -> list[dict[str, Any]]:
    """The dubbing-script records of subtitle line ``index`` (the script renumbers; ``source_index`` keeps the line)."""
    return [r for r in records if int(r.get("source_index", r["index"])) == int(index)]


# ---------------------------------------------------------------- the take in the finished voice-over

def _resolve_unit_clip(vo: Path, row0: dict[str, Any]) -> tuple[Path | None, dict[str, Any] | None]:
    """(take wav path, schedule1 placement) for one durations0 row."""
    chosen: Any = None
    placement: dict[str, Any] | None = None
    if (vo / "schedule1.json").exists():
        schedule = _load(vo / "schedule1.json")
        placement = next((p for p in schedule.get("placements", []) if p["unit_id"] == row0["unit_id"]), None)
        if placement is not None and placement.get("text_changed"):
            chosen = placement.get("chosen_rung")
        if chosen is None:
            choice = next((c for c in schedule.get("choices", []) if c["unit_id"] == row0["unit_id"]), None)
            chosen = choice.get("chosen_rung") if choice else None
    if chosen is not None and (vo / "durations1.json").exists():
        row1 = next((r for r in _load(vo / "durations1.json")["rows"]
                     if r["unit_id"] == row0["unit_id"] and r["rung"] == chosen), None)
        if row1 and row1.get("path") and _resolve(row1["path"]).is_file():
            return _resolve(row1["path"]), placement
    if row0.get("path") and not row0.get("error") and _resolve(row0["path"]).is_file():
        return _resolve(row0["path"]), placement
    return None, placement


def line_clip(folder: Path, index: int, engine: str) -> Path | None:
    """The WAV this line is voiced with in ``voiceover.<engine>`` (the shortened take if the solver chose one), or
    ``None`` when the voice-over has no standalone take on disk (including merged multi-cue units, which must be cut
    to the chosen line rather than played whole)."""
    vo = folder / f"voiceover.{engine}"
    try:
        lines = _line_records(_dub_records(folder, engine), index)
        if not lines or not (vo / "cues.json").exists() or not (vo / "durations0.json").exists():
            return None
        numbers = {int(r["index"]) for r in lines}
        cue_ids = {c["cue_id"] for c in _load(vo / "cues.json")["cues"] if int(c["index"]) in numbers}
        rows0 = [r for r in _load(vo / "durations0.json")["rows"] if set(r.get("cue_ids") or []) == cue_ids]
        if not rows0:
            return None
        path, _ = _resolve_unit_clip(vo, rows0[0])
        return path
    except (OSError, ValueError, KeyError, TypeError) as error:
        log.warning("line %s: no take in %s (%s)", index, vo, error)
    return None


def merged_line_segment(folder: Path, index: int, engine: str) -> tuple[int, Any] | None:
    """Fallback when a line was merged into a multi-cue unit and ``export/track.wav`` is missing: slice only this
    line's member span out of the merged unit WAV using ``schedule1.json`` member timing."""
    import soundfile as sf

    vo = folder / f"voiceover.{engine}"
    try:
        lines = _line_records(_dub_records(folder, engine), index)
        if not lines or not (vo / "cues.json").exists() or not (vo / "durations0.json").exists():
            return None
        numbers = {int(r["index"]) for r in lines}
        cue_ids = {c["cue_id"] for c in _load(vo / "cues.json")["cues"] if int(c["index"]) in numbers}
        rows0 = [r for r in _load(vo / "durations0.json")["rows"]
                 if cue_ids & set(r.get("cue_ids") or []) and set(r.get("cue_ids") or []) != cue_ids]
        if not rows0:
            return None
        path, placement = _resolve_unit_clip(vo, rows0[0])
        if path is None or placement is None or not placement.get("members"):
            return None
        all_members = placement.get("members") or []
        matched = [i for i, m in enumerate(all_members) if m.get("cue_id") in cue_ids]
        spoken_ms = float(placement.get("spoken_sec") or 0.0) * 1000.0
        if not matched or spoken_ms <= 0:
            return None
        unit_start = float(placement["start_ms"])
        unit_end = unit_start + spoken_ms
        seg_start = float(all_members[matched[0]]["est_start_ms"])
        last = matched[-1]
        seg_end = float(all_members[last + 1]["est_start_ms"]) if last + 1 < len(all_members) else unit_end
        frac0 = max(0.0, min(1.0, (seg_start - unit_start) / spoken_ms))
        frac1 = max(frac0, min(1.0, (seg_end - unit_start) / spoken_ms))
        info = sf.info(str(path))
        if info.frames <= 0:
            return None
        start_frame = min(info.frames - 1, int(round(frac0 * info.frames)))
        stop_frame = min(info.frames, max(start_frame + 1, int(round(frac1 * info.frames))))
        samples, sr = sf.read(str(path), dtype="float32", start=start_frame, stop=stop_frame)
        return sr, samples
    except (OSError, ValueError, KeyError, TypeError) as error:
        log.warning("line %s: no merged segment in %s (%s)", index, vo, error)
    return None


# ---------------------------------------------------------------- the voice of a line

def _season_config() -> dict[str, Any]:
    from stt.config import load_config

    return load_config(REPO_ROOT / "stt_config.json")


def _donors_dir(f5_config: dict[str, Any] | None = None) -> Path | None:
    """The donor library folder of ``voiceover.engines.f5.donors_dir`` (relative to the repository); ``None``: the
    default one (``models/espeech_donors``)."""
    if f5_config is None:
        f5_config = (_season_config().get("voiceover") or {}).get("engines", {}).get("f5") or {}
    raw = f5_config.get("donors_dir")
    return _resolve(str(raw)) if raw else None


def _saved_f5_engine(folder: Path) -> dict[str, Any]:
    """The ``engine`` settings ``stt.run`` saved for this episode's ESpeech track (``voiceover.f5.config.json``);
    empty when the episode was not voiced by ESpeech yet or the file cannot be read."""
    saved = folder / "voiceover.f5.config.json"
    if not saved.is_file():
        return {}
    try:
        engine = _load(saved).get("engine")
    except (OSError, ValueError, AttributeError):
        return {}
    return engine if isinstance(engine, dict) else {}


def _layered_config(folder: Path) -> dict[str, Any]:
    """The settings in effect for the season of ``folder``: the season's own (``season_settings.json`` beside the
    episode folders, ``ui.season_settings``) on top of the global ones, else ``stt_config.json`` with its local
    file."""
    try:
        from ui import season_settings

        if season_settings.has_own(folder.parent):
            return season_settings.effective(season_settings.global_config(), folder.parent)
    except (OSError, ValueError) as error:
        log.warning("season settings of %s not read (%s): the general ones are used", folder.parent, error)
    return _season_config()


def _f5_settings(folder: Path) -> dict[str, Any]:
    """``voiceover.engines.f5`` as this episode uses it. What the episode was voiced with comes first (the saved
    ``voiceover.f5.config.json``: ``strict_native`` says the donor mode, ``donors_dir`` the library), so a preview
    sounds like the episode also after the general setting changed; an episode not voiced yet takes the season's
    settings, then the general ones."""
    f5: dict[str, Any] = dict((_layered_config(folder).get("voiceover") or {}).get("engines", {}).get("f5") or {})
    saved = _saved_f5_engine(folder)
    if not saved:
        return f5
    if saved.get("strict_native") or saved.get("fallback") == "donor":
        f5["fallback"] = "donor"
    elif f5.get("fallback") == "donor":  # voiced before the donor mode was turned on
        f5["fallback"] = "teratts" if saved.get("teratts") else "vosk"
    f5.pop("donors_dir", None)
    if saved.get("donors_dir"):
        f5["donors_dir"] = saved["donors_dir"]
    return f5


def _native(voice: Any, donors_dir: Path | None) -> Any:
    """``ref:<donor_id>`` as the donor's clip (``<wav>#<hash>``); any other voice as is."""
    from stt.donor_cast import is_ref_spec, resolve_voice_spec

    return resolve_voice_spec(voice, donors_dir=donors_dir) if is_ref_spec(voice) else voice


GENERIC_KINDS = ("generic",)  # ``voice_assignment`` kinds of a script line on the generic voice of its own gender


def _is_generic_record(record: dict[str, Any], taken: set[str]) -> bool:
    """Whether a script line is on the generic voice of its gender. A script that says where voices came from
    (``voice_assignment``) is believed: only ``generic`` counts, never a speaker's or a line's own voice (``bank``,
    ``own``, ``subcluster``, ``reassign``, ``donor_twin``, ``standin``, ``host``, ``manual``); a ``neutral`` line is
    left out too, its voice is of the neutral gender and not of the line's. An older script: any voice that is not a
    speaker's (``taken``) and is not a clone (``own_voice`` folder, ``<speaker>@<time>`` clip)."""
    assignment = record.get("voice_assignment")
    if isinstance(assignment, dict):
        return assignment.get("kind") in GENERIC_KINDS
    voice = record["voice"]
    text = str(voice).replace("\\", "/")
    return json.dumps(voice, ensure_ascii=False) not in taken and "@" not in text and "/own_voice/" not in text


def _report_voice(folder: Path, engine: str, gender: str, donors_dir: Path | None) -> Any:
    """The generic voice of ``gender`` the last dubbing script was made with (``voices`` of
    ``dub.report.<engine>.json``: exactly what ``stt.dub`` used, e.g. the donor that sounds like no lead), else
    ``None``."""
    path = folder / f"dub.report.{engine}.json"
    if not path.is_file():
        return None
    try:
        report = _load(path)
        voices = report.get("voices") if isinstance(report, dict) else None
        voice = voices.get(gender) if isinstance(voices, dict) else None
        return None if voice in (None, "", "auto") else _native(voice, donors_dir)
    except (OSError, ValueError, KeyError) as error:
        log.warning("generic voice of %s not read (%s): the script and the settings are used", path, error)
        return None


def _generic_voice(folder: Path, engine: str, gender: str, records: list[dict[str, Any]],
                   own: dict[str, Any]) -> Any:
    """The engine's voice of a gender for people without their own: the one the last dubbing script was made with
    (`_report_voice`), else the one this episode's script gives the lines on a generic voice most
    (`_is_generic_record`), else the setting (``voiceover.engines.<engine>.voices``; F5 "auto": the season's cloned
    Vosk sentence, or with ``fallback: "donor"`` the default donor of the ESpeech library). The ESpeech mode and
    library are the ones of `_f5_settings`: the episode's saved config first."""
    if records:
        donors_dir = _donors_dir(_f5_settings(folder)) if engine == "f5" else None
        reported = _report_voice(folder, engine, gender, donors_dir)
        if reported is not None:
            return reported
    taken = {json.dumps(v, ensure_ascii=False) for v in own.values()}
    counts = Counter(json.dumps(r["voice"], ensure_ascii=False) for r in records
                     if r.get("gender") == gender and r.get("voice") is not None and _is_generic_record(r, taken))
    if counts:
        return json.loads(counts.most_common(1)[0][0])
    layered = (_layered_config(folder).get("voiceover") or {}).get("engines", {})
    voices = (layered.get(engine) or {}).get("voices") or {}
    value = voices.get(gender, voices.get("male"))
    if engine != "f5":
        return int(value) if isinstance(value, str) and value.isdigit() else value
    from stt.donor_cast import is_ref_spec, load_library
    from voiceover.engine_f5 import voice_id

    f5 = _f5_settings(folder)
    if is_ref_spec(value):
        return _native(value, _donors_dir(f5))
    if value and value != "auto":
        return voice_id(value)
    if f5.get("fallback") == "donor":  # never a Vosk sentence or TeraTTS: the library's default donor
        return voice_id(load_library(_donors_dir(f5)).default_voice(gender).wav_path)
    vosk = (layered.get("vosk") or {}).get("voices") or {}
    number = vosk.get(gender, {"female": 49, "male": 56}[gender if gender in GENDERS else "male"])
    clip = folder.parent / "fallback_voices" / f"fallback_{gender}_vosk{int(number)}.wav"
    return voice_id(clip) if clip.is_file() else None


def _generic_voices(folder: Path, engine: str, records: list[dict[str, Any]], own: dict[str, Any]) -> dict[str, Any]:
    """``voices`` of ``stt.dub.resolve_line_voice``: the generic voice per gender (an unknown gender speaks in the
    male one, as ``stt.dub.parse_voices`` sets it). A gender whose voice cannot be found is ``None`` (logged): the
    line may not need it."""
    found: dict[str, Any] = {}
    for gender in GENDERS:
        try:
            found[gender] = _generic_voice(folder, engine, gender, records, own)
        except (OSError, KeyError, ValueError) as error:
            log.warning("no generic %s voice of %s for %s: %s", gender, engine, folder, error)
            found[gender] = None
    return {**found, "unknown": found["male"]}


# Where a line's voice came from (``voice_assignment.kind`` of ``stt.dub``), in the words the UI shows.
VOICE_KIND_RU: dict[str, str] = {
    "bank": "банк", "own": "свой клон", "subcluster": "подкластер", "reassign": "герой (переназнач.)",
    "donor_twin": "донор", "manual": "ручной", "neutral": "нейтральный", "teratts": "TeraTTS", "generic": "общий",
    "standin": "замена", "host": "ведущий",
}
CUE_VOICES = "cue_voices.f5.json"  # per-line voices of the ESpeech track (``stt.episode_vo``)
GBV_OWN_RETAIN = "gender_by_voice_own_retain"  # stt.gender_resolve: a false flip kept the speaker's own voice
GBV_HERO_RECLAIM = "gender_by_voice_hero_reclaim"  # ... a flipped line that is a known lead's voice
GBV_REASONS = (GBV_OWN_RETAIN, GBV_HERO_RECLAIM)
# what the speaker's own voice is, when it is not their clone (``voice_assignment.kind``)
_OWN_VOICE_RU: dict[str, str] = {"standin": "замена", "host": "голос ведущего"}


def _episode_lines(folder: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int]]:
    """(lines of ``subs.ru.json``, the same lines as ``stt.dub`` sees them: ``corrections.json`` applied, line numbers
    a person gave a speaker or gender). No translation: three empty values."""
    path = folder / "subs.ru.json"
    if not path.is_file():
        return [], [], set()
    raw: list[dict[str, Any]] = _load(path)
    try:
        from stt.dub import load_records

        lines, _, corrected = load_records(folder)
    except (OSError, ValueError, KeyError, TypeError) as error:
        log.warning("corrections of %s not applied for the preview (%s)", folder, error)
        return raw, raw, set()
    return raw, lines, set(corrected)


def _cue_clip(entry: Mapping[str, Any], donors_dir: Path | None) -> Any:
    """The voice of a ``cue_voices`` entry when its clip is still on disk, else ``None`` (logged)."""
    voice = entry.get("voice")
    try:
        voice = _native(voice, donors_dir)
    except (OSError, KeyError, ValueError) as error:
        log.warning("cue voice %s not used: %s", entry.get("voice"), error)
        return None
    if isinstance(voice, str) and _resolve(voice.split("#", 1)[0]).is_file():
        return voice
    log.warning("cue voice %s not used: its clip is not on disk", entry.get("voice"))
    return None


def _line_cue_voices(folder: Path, raw: list[dict[str, Any]], lines: list[dict[str, Any]], record: Mapping[str, Any],
                     donors_dir: Path | None) -> dict[tuple[int, int], dict[str, Any]] | None:
    """``cue_voices`` of ``stt.dub.resolve_line_voice`` for one line: its row of ``cue_voices.f5.json``
    (``stt.dub.load_cue_voices``), found by the line's ``(start, end)`` in milliseconds (line numbers change, times
    stay), with its voice as a clip on disk. A file whose ``cues_sha1`` is not the fingerprint of the episode's lines
    (as saved or with the corrections applied) was made for other lines and is ignored. A ``tail`` row needs no voice
    and is kept; a row whose clip is gone is dropped, unless it marks a ``tail``: then it stays as a voiceless
    ``tail``, which still takes the mixed speaker's own voice away from the line."""
    from stt.dub import TAIL_KIND, cue_key, load_cue_voices

    path = folder / CUE_VOICES
    if not path.is_file():
        return None
    try:
        data = _load(path)
        sha = data.get("cues_sha1") if isinstance(data, dict) else None
    except (OSError, ValueError):
        sha = None  # `load_cue_voices` reports the unreadable file
    if sha:
        from stt.acoustic import cues_fingerprint

        if str(sha) not in {cues_fingerprint(raw), cues_fingerprint(lines)}:
            log.warning("%s is stale (made for other lines): per-line voices are not used in the preview", path)
            return None
    try:
        key = cue_key(record)
    except (KeyError, TypeError, ValueError):
        return None
    row = (load_cue_voices(path) or {}).get(key)
    if row is None:
        return None
    if row.get("voice") and row.get("kind") != TAIL_KIND:
        voice = _cue_clip(row, donors_dir)
        if voice is not None:
            row = {**row, "voice": voice}
        elif row.get("tail"):
            row = {**row, "kind": TAIL_KIND, "voice": None}
        else:
            return None
    return {key: row}


def _own_voices(own: dict[str, Any], speaker: str, donors_dir: Path | None) -> dict[str, Any]:
    """``speaker_voices`` with the voice of ``speaker`` as a clip (``ref:<donor_id>`` resolved; the only entry
    ``stt.dub.resolve_line_voice`` reads). A donor that is gone leaves the speaker without a voice (logged)."""
    voice = own.get(speaker)
    if not (isinstance(voice, str) and voice.startswith("ref:")):
        return own
    try:
        return {**own, speaker: _native(voice, donors_dir)}
    except (OSError, KeyError, ValueError) as error:
        log.warning("voice %s of %s not used: %s", voice, speaker, error)
        return {k: v for k, v in own.items() if k != speaker}


def _script_note(record: dict[str, Any]) -> str:
    """The note of a line played with the voice of the dubbing script, with where that voice came from."""
    assignment = record.get("voice_assignment")
    label = VOICE_KIND_RU.get(str(assignment.get("kind")), "") if isinstance(assignment, dict) else ""
    return "голос из озвучки серии" + (f": {label}" if label else "")


def _script_is_current(mine: Mapping[str, Any], record: Mapping[str, Any] | None, corrected: bool,
                       speaker_id: str | None, gender: str) -> bool:
    """Whether the voice of the script line ``mine`` is still the voice of the line as the form shows it: the same
    speaker and gender (the form shows an unknown gender as male), and, for a line a person gave a speaker or gender
    (``corrected``), a script made after that correction: the corrected speaker and gender, and no voice ``stt.dub``
    never gives such a line (a part of a split mixed speaker, its tail, the neutral voice, a ``gender_by_voice``
    voice of ``stt.gender_resolve``)."""
    from stt.dub import SPLIT_KINDS, TAIL_KIND, TAIL_REASON

    was = mine.get("gender")
    if mine.get("speaker") != speaker_id:
        return False
    if record is None:
        return was == gender
    if was != gender and not (was == "unknown" and record.get("gender") == "unknown"
                              and gender in ("male", "unknown")):
        return False
    if not corrected:
        return True
    assignment = mine.get("voice_assignment")
    kind, reason = (assignment.get("kind"), assignment.get("reason")) if isinstance(assignment, dict) else (None, None)
    return (mine.get("speaker") == record.get("speaker") and was == record.get("gender")
            and bool(mine.get("gender_changed")) == bool(record.get("gender_changed"))
            and kind not in (*SPLIT_KINDS, TAIL_KIND, "neutral") and reason not in (TAIL_REASON, *GBV_REASONS))


def _form_record(record: Mapping[str, Any] | None, index: int, speaker_id: str | None, gender: str,
                 card: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """(the line as ``stt.dub`` would see it with the form's speaker and gender saved, whether the form changes
    them). The rules are those of saving the form (``stt.subtitle_edit.changes``, ``stt.review.apply_corrections``):
    a new speaker brings their own gender unless the gender was changed too, the form shows an unknown gender as
    male (so "male" on such a line is no change), and ``gender_changed`` says the gender is not the speaker's. An
    episode without a translation: a line of just this speaker and gender."""
    card_gender = card.get("gender")
    if record is None:
        return {"index": index, "speaker": speaker_id, "gender": gender,
                "gender_changed": card_gender in GENDERS and gender in GENDERS and card_gender != gender}, False
    rec = dict(record)
    shown = "female" if rec.get("gender") == "female" else "male"
    asked = "female" if gender == "female" else "male"
    new_speaker = speaker_id != rec.get("speaker")
    new_gender = asked != shown and not (new_speaker and asked == card_gender)
    if new_speaker:
        rec["speaker"] = speaker_id
        rec["gender"] = card.get("gender", rec.get("gender"))
    if new_gender:
        rec["gender"] = asked
    if new_speaker or new_gender:
        rec.pop("gender_by_voice", None)  # a person's speaker or gender wins over the voice's
        rec["gender_changed"] = card_gender in GENDERS and rec.get("gender") != card_gender
    return rec, new_speaker or new_gender


def _voice_note(assignment: Mapping[str, Any], voice: Any, own_voice: Any, voices: Mapping[str, Any],
                gender: Any) -> str:
    """Where the voice ``stt.dub.resolve_line_voice`` picked came from, in the words the preview shows."""
    from stt.dub import TAIL_REASON

    kind, source = str(assignment.get("kind") or ""), str(assignment.get("source_id") or "").strip()
    if assignment.get("scope") == "line":  # a voice of this line alone (``cue_voices.f5.json``)
        if assignment.get("reason") == GBV_OWN_RETAIN:
            return "свой голос говорящего (ложная смена пола отфильтрована)"
        if assignment.get("reason") == GBV_HERO_RECLAIM:
            return "голос героя" + (f" {source}" if source else "") + ": реплика переназначена по звучанию"
        if kind == "subcluster":
            return "отдельный клон для части реплик этого говорящего" + (f" (подкластер {source})" if source else "")
        if kind == "reassign":
            return "голос героя" + (f" {source}" if source else "") + ": реплика переназначена ему по звучанию"
        return "студийный донор, подобранный для этой реплики"
    if kind == "neutral":
        return "нейтральный голос (титр на экране или дозаполненная реплика)"
    if own_voice is not None and voice == own_voice:
        what = _OWN_VOICE_RU.get(kind)
        return "свой голос говорящего" + (f" ({what})" if what else "")
    female = voice == voices.get("female") and (voice != voices.get("male") or gender == "female")
    note = f"общий {'женский' if female else 'мужской'} голос"
    if assignment.get("reason") == TAIL_REASON:
        note += " (реплика смешанного говорящего, для её голоса нет своего клона)"
    return note


def resolve_voice(folder: Path, engine: str, index: int, speaker_id: str | None, gender: str) -> tuple[Any, str]:
    """(voice, where it comes from) of a line said by ``speaker_id`` in the voice of ``gender``. The voice-over's own
    voice while the script is still current for that speaker and gender (`_script_is_current`); else the voice
    ``stt.dub.resolve_line_voice`` picks (the one function the dubbing script uses too) for the line as it would be
    with the form saved (`_form_record`): a speaker or gender changed in the form is a correction by hand, so the
    per-line voices made for the old ones are not used. The inputs are the episode's own: ``speaker_voices.<engine>``
    (+ its meta), for ESpeech the line's row of ``cue_voices.f5.json``, the generic voices (`_generic_voice`) and the
    ``on_screen`` / ``fill`` settings. A captioned line shown as text (``on_screen.voice`` "text") is not voiced by
    the script at all; the preview says it in the neutral voice."""
    from stt.dub import load_speaker_voice_meta, resolve_line_voice

    records = _dub_records(folder, engine)
    mine = _line_records(records, index)
    raw, lines, corrected = _episode_lines(folder)
    record = next((r for r in lines if int(r["index"]) == int(index)), None)
    if mine and mine[0].get("voice") is not None \
            and _script_is_current(mine[0], record, int(index) in corrected, speaker_id, gender):
        return mine[0]["voice"], _script_note(mine[0])
    path = folder / f"speaker_voices.{engine}.json"
    own: dict[str, Any] = _load(path) if path.exists() else {}
    cards = _load(folder / "speakers.json") if (folder / "speakers.json").exists() else []
    card = next((c for c in cards if c.get("id") == speaker_id), {})
    meta_path = folder / f"speaker_voices.{engine}.meta.json"
    meta = load_speaker_voice_meta(meta_path) if meta_path.exists() else None
    donors_dir = _donors_dir(_f5_settings(folder)) if engine == "f5" else None
    line, edited = _form_record(record, int(index), speaker_id, gender, card)
    if edited:
        corrected = corrected | {int(index)}
    speaker = str(line.get("speaker") or "")
    speaker_voices = _own_voices(own, speaker, donors_dir)
    cue_voices = _line_cue_voices(folder, raw, lines, line, donors_dir) if engine == "f5" and record is not None \
        else None
    config = _layered_config(folder)
    on_screen = config.get("on_screen") or {}
    on_screen_voice = str(on_screen.get("voice", "text"))
    neutral = on_screen.get("neutral_gender", "male")
    voices = _generic_voices(folder, engine, records, own)
    voice, assignment = resolve_line_voice(
        line, voices, speaker_voices=speaker_voices, speaker_voice_meta=meta, cue_voices=cue_voices,
        on_screen_voice="neutral" if on_screen_voice == "text" else on_screen_voice,
        fill_voice=str((config.get("fill") or {}).get("voice", "neutral")),
        neutral_gender=neutral if neutral in GENDERS else "male", corrected=corrected, donors_dir=donors_dir)
    return voice, _voice_note(assignment, voice, speaker_voices.get(speaker), voices, line.get("gender"))


# ---------------------------------------------------------------- the engine settings of the episode

def episode_config(folder: Path, engine: str) -> tuple[dict[str, Any], str]:
    """(voiceover config, note): the one ``stt.run`` saved for this episode, else one built from ``stt_config.json``
    + ``voiceover_config.json`` (and the episode's ``stress.json``), which may differ a little from a real run."""
    saved = folder / f"voiceover.{engine}.config.json"
    if saved.exists():
        return _load(saved), "настройки озвучки серии"
    from stt.config import effective_voiceover_policy

    stt_cfg = _layered_config(folder)
    cfg = stt_cfg.get("voiceover") or {}
    vo_config = _load(REPO_ROOT / cfg.get("config", "voiceover_config.json"))
    settings = {k: v for k, v in (cfg.get("engines", {}).get(engine) or {}).items()
                if k not in ("voices", "fallback", "own_voice", "standin_pool", "reference_language",
                             "resolve_gender_by_voice")}
    settings.pop("sample_rate", None)
    f5 = (cfg.get("engines", {}).get("f5") or {}) if engine == "f5" else {}
    donors_dir = _donors_dir(f5) if engine == "f5" else None
    settings.pop("donors_dir", None)
    if donors_dir is not None:
        settings["donors_dir"] = str(donors_dir)
    if f5.get("fallback") == "donor":  # as stt.run sets it: ESpeech only, the default donor as the engine's voice
        from stt.donor_cast import load_library
        from voiceover.engine_f5 import voice_id

        settings["strict_native"] = True
        settings["voice"] = voice_id(load_library(donors_dir).default_voice("male").wav_path)
    normalization = {**vo_config["engine"].get("normalization", {}), **cfg.get("normalization", {}),
                     **settings.pop("normalization", {})}
    if (folder / "stress.json").exists():
        normalization["stress_dict"] = str((folder / "stress.json").resolve())
    vo_config["engine"] = {**vo_config["engine"], **settings, "name": engine, "normalization": normalization}
    vo_config["policy"] = effective_voiceover_policy(stt_cfg, vo_config)
    return vo_config, "общие настройки (серия ещё не озвучена этим движком)"


# ---------------------------------------------------------------- preview

def _file_digest(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _voice_fingerprint(voice: Any, donors_dir: Path | None = None) -> list[Any]:
    """Live content digest of a file-backed voice clip (+ its transcript) so edits to a clip invalidate cached previews.
    ``ref:<donor_id>`` is the donor's clip in the library of ``donors_dir``."""
    if not isinstance(voice, str) or voice.startswith("teratts:"):
        return [voice]
    if voice.startswith("ref:"):
        from stt.donor_cast import resolve_ref

        try:
            clip = resolve_ref(voice, donors_dir)
        except (OSError, KeyError, ValueError):  # the engine reports the missing donor
            return [voice]
        return [voice, _file_digest(clip), _file_digest(clip.with_suffix(".txt"))]
    clip = Path(voice.split("#", 1)[0])
    resolved = _resolve(clip)
    if not resolved.is_file():
        return [voice]
    return [voice, _file_digest(resolved), _file_digest(resolved.with_suffix(".txt"))]


def _key(config: dict[str, Any], text: str, voice: Any, calibration: Path | None = None) -> str:
    engine_cfg = config.get("engine") or {}
    norm_cfg = engine_cfg.get("normalization") or {}
    stress_raw = norm_cfg.get("stress_dict")
    stress_path = _resolve(stress_raw) if stress_raw else None
    donors_dir = _resolve(str(engine_cfg["donors_dir"])) if engine_cfg.get("donors_dir") else None
    payload = json.dumps([
        engine_cfg,
        _voice_fingerprint(engine_cfg.get("voice"), donors_dir),
        (config.get("policy") or {}).get("base_syl_per_sec"),
        text,
        _voice_fingerprint(voice, donors_dir),
        _file_digest(stress_path),
        _file_digest(calibration),
    ], ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _index_path(root: Path) -> Path:
    return root / "index.json"


def _remembered(root: Path, key: str) -> dict[str, Any] | None:
    try:
        entry = _load(_index_path(root)).get(key)
    except (OSError, ValueError):
        return None
    return entry if entry and _resolve(entry["path"]).is_file() else None


def _remember(root: Path, key: str, entry: dict[str, Any]) -> None:
    from utils.atomic_io import write_text_atomic

    root.mkdir(parents=True, exist_ok=True)
    with (root / "index.lock").open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            try:
                index = _load(_index_path(root)) if _index_path(root).exists() else {}
            except (OSError, ValueError):
                index = {}
            index[key] = entry
            write_text_atomic(_index_path(root), json.dumps(index, ensure_ascii=False, indent=1) + "\n")
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _preserves_non_speech(folder: Path, engine: str) -> bool:
    """Whether the episode's dubbing script takes sound cues out (``stt.dub --preserve-non-speech``): what its report
    says (``dub.report.<engine>.json``, else ``dub.report.json``), before any script the show profile in effect."""
    for name in (f"dub.report.{engine}.json", "dub.report.json"):
        path = folder / name
        if path.is_file():
            try:
                return bool(_load(path).get("preserve_non_speech"))
            except (OSError, ValueError, AttributeError):
                break
    from stt.shows import ShowProfile

    try:
        return ShowProfile.from_config(_layered_config(folder)).preserve_non_speech
    except (OSError, ValueError, TypeError) as error:
        log.warning("show profile of %s not read for the preview (%s)", folder, error)
        return True


def spoken_text(folder: Path, engine: str, index: int, text: str) -> str:
    """``text`` as ``stt.dub`` voices line ``index``: under ``preserve_non_speech`` an unedited line loses its inline
    sound cues ("[ШЁПОТОМ] Жить надоело?" -> "Жить надоело?"), so the preview finds the episode's own take and sounds
    as the dub. A text a person wrote (``corrections.json``) or typed in the form is voiced as written."""
    if not any(ch in text for ch in "[【(（♪♫#") or not _preserves_non_speech(folder, engine):
        return text
    try:
        from stt.dub import load_corrected_records

        records, _, _, text_corrected = load_corrected_records(folder)
    except (OSError, ValueError, KeyError, TypeError) as error:
        log.warning("corrections of %s not read for the preview (%s)", folder, error)
        return text
    current = next((r for r in records if int(r["index"]) == int(index)), None)
    if int(index) in text_corrected or current is None or " ".join(" ".join(current.get("text") or []).split()) != text:
        return text
    from stt.show_events import strip_non_speech_annotations

    return strip_non_speech_annotations(text) or text


def _current_take(folder: Path, engine: str, index: int, text: str, voice: Any) -> Path | None:
    """The voice-over's own take when the text and voice are exactly those it was voiced with."""
    from voiceover.text import join_lines

    mine = _line_records(_dub_records(folder, engine), index)
    if len(mine) != 1 or mine[0].get("voice") != voice or " ".join(join_lines(mine[0].get("text")).split()) != text:
        return None
    vo = folder / f"voiceover.{engine}"
    try:
        cue_ids = {c["cue_id"] for c in _load(vo / "cues.json")["cues"] if int(c["index"]) == int(mine[0]["index"])}
        row = next(r for r in _load(vo / "durations0.json")["rows"] if set(r.get("cue_ids") or []) == cue_ids)
    except (OSError, ValueError, KeyError, StopIteration):
        return None
    path = _resolve(row.get("path") or "")
    return path if not row.get("error") and row.get("path") and path.is_file() else None


def _fit_note(text: str, window_ms: int, speech_sec: float | None) -> str:
    from stt.subtitle_edit import fit

    note = fit(text, window_ms).text
    if speech_sec:
        seconds = window_ms / 1000
        verdict = "влезает" if speech_sec <= seconds else f"длиннее на {speech_sec - seconds:.1f} с"
        note = f"клип {speech_sec:.1f} с при окне {seconds:.1f} с ({verdict}); {note}"
    return note


def _speech_sec(path: Path) -> float | None:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return info.frames / info.samplerate
    except Exception:  # noqa: BLE001 - the length is only shown
        return None


def build_command(job: Path) -> list[str]:
    return [sys.executable, "-m", "ui.line_preview", str(job)]


def preview_line(folder: Path, index: int, text: str, speaker_id: str | None, gender: str, engine: str, *,
                 window_ms: int | None = None, root: Path = PREVIEW_DIR,
                 runner: Runner = subprocess.run) -> tuple[Path | None, str]:
    """(wav, message): ``text`` as line ``index`` would sound in ``engine`` with this speaker and gender."""
    text = " ".join(str(text or "").split())
    if engine not in ENGINE_NAMES:
        return None, f"Неизвестный движок: {engine}."
    if not text:
        return None, "Пустой текст: озвучивать нечего."
    text = spoken_text(folder, engine, index, text)
    gender = gender if gender in GENDERS else "male"
    window = int(window_ms or 0)
    try:
        voice, voice_note = resolve_voice(folder, engine, index, speaker_id, gender)
        config, config_note = episode_config(folder, engine)
    except (OSError, ValueError, KeyError) as error:
        return None, f"Не получилось подготовить озвучку: {error}"
    if voice is None:
        return None, "Не нашёлся голос для этой реплики (нет клипа и общего голоса движка)."
    started = time.time()
    own = _current_take(folder, engine, index, text, voice)
    if own is not None:
        return own, (f"{engine}: так реплика уже звучит в озвучке серии ({voice_note}). "
                     + (_fit_note(text, window, _speech_sec(own)) if window else ""))
    calibration = folder / f"voiceover.{engine}" / "calibration.json"
    cal_path = calibration if calibration.exists() else None
    key = _key(config, text, voice, cal_path)
    known = _remembered(root, key)
    if known is not None:
        return _resolve(known["path"]), (f"{engine}: из кэша ({voice_note}). "
                                         + (_fit_note(text, window, known.get("speech_sec")) if window else ""))
    work = root / "jobs"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work, prefix=f"{key}_") as run_dir:
        run_path = Path(run_dir)
        job = run_path / "job.json"
        result = run_path / "result.json"
        job.write_text(json.dumps({"config": config, "text": text, "voice": voice, "index": int(index),
                                   "calibration": str(cal_path) if cal_path is not None else None,
                                   "result": str(result)}, ensure_ascii=False, indent=1), encoding="utf-8")
        try:
            done = runner(build_command(job), cwd=REPO_ROOT, capture_output=True, text=True, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return None, "Озвучка реплики не успела за отведённое время: попробуйте ещё раз."
        if getattr(done, "returncode", 1) != 0 or not result.exists():
            from ui.voice_preview import _reason

            output = (getattr(done, "stderr", "") or getattr(done, "stdout", "") or "")
            log.warning("line preview %s/%s failed: %s", folder.name, index, output[-1500:])
            return None, f"Не получилось озвучить реплику: {_reason(output)}"
        answer = _load(result)
    if answer.get("error") or not answer.get("path"):
        return None, f"Не получилось озвучить реплику: {answer.get('error') or 'движок не вернул файл'}"
    wav = _resolve(answer["path"])
    _remember(root, key, {"path": answer["path"], "speech_sec": answer.get("speech_sec"),
                          "tts_text": answer.get("tts_text"), "engine": engine})
    how = "взято из кэша озвучки" if answer.get("cached") else f"озвучено за {time.time() - started:.0f} с"
    return wav, (f"{engine}: {how} ({voice_note}; {config_note}). Ударения движка: «{answer.get('tts_text')}». "
                 + (_fit_note(text, window, answer.get("speech_sec")) if window else ""))


# ---------------------------------------------------------------- the subprocess

def _base_rate(config: dict[str, Any], calibration: str | None, cache_dir: Path, work: Path) -> float | None:
    """The engine rate of the episode's calibration (the same one ``voiceover.pipeline`` used), else measured or
    taken from the shared calibration cache by ``stage_calibrate``."""
    if "base_syl_per_sec" not in config.get("policy", {}):
        return None
    from voiceover.pipeline import stage_calibrate

    work.mkdir(parents=True, exist_ok=True)
    if calibration and Path(calibration).exists():
        (work / "calibration.json").write_bytes(Path(calibration).read_bytes())
    result = stage_calibrate(config["engine"], config["policy"], cache_dir, 1, work)
    return result.rate if result is not None else None


def run_job(job: dict[str, Any], engine_factory: Callable[[dict[str, Any]], Any] | None = None) -> dict[str, Any]:
    """Voice one line by the job (see :func:`preview_line`): ``{path, tts_text, speech_sec, cached, error}``."""
    from voiceover.engine import build_engine

    config = job["config"]
    cache_dir = Path(str(config.get("synthesis", {}).get("cache_dir", "output/tts_cache")))
    engine_config = dict(config["engine"])
    rate = _base_rate(config, job.get("calibration"), cache_dir, Path(job["result"]).with_suffix(".calibration"))
    if rate is not None:
        engine_config["base_rate"] = rate
    engine = (engine_factory or build_engine)(engine_config)
    prepared = engine.prepare([{"cue_id": "preview", "index": job.get("index", 0), "text": job["text"],
                                "voice": job.get("voice")}])
    started = time.time()
    result = engine.synthesize_many(prepared, cache_dir, 1)[0]
    path = _resolve(result.path) if result.path else None
    cached = bool(path and path.exists() and path.stat().st_mtime < started)
    return {"path": result.path, "tts_text": prepared[0].tts_text, "speech_sec": result.speech_sec,
            "cached": cached, "error": result.error or prepared[0].error}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Voice one edited line by an episode's engine settings")
    parser.add_argument("job", type=Path, help="Job JSON written by ui.line_preview.preview_line")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    job = _load(args.job)
    answer = run_job(job)
    Path(job["result"]).write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
    return 0  # a failed take is reported in the result


if __name__ == "__main__":
    raise SystemExit(main())
