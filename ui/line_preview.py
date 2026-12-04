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


def _generic_voice(folder: Path, engine: str, gender: str, records: list[dict[str, Any]],
                   own: dict[str, Any]) -> Any:
    """The engine's voice of a gender for people without their own: the one this episode's script gives them most,
    else the setting (``voiceover.engines.<engine>.voices``; F5 "auto": the season's cloned Vosk sentence, or with
    ``fallback: "donor"`` the default donor of the ESpeech library). The ESpeech mode and library are the ones of
    `_f5_settings`: the episode's saved config first."""
    taken = {json.dumps(v, ensure_ascii=False) for v in own.values()}
    counts = Counter(json.dumps(r["voice"], ensure_ascii=False) for r in records
                     if r.get("gender") == gender and r.get("voice") is not None
                     and json.dumps(r["voice"], ensure_ascii=False) not in taken)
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


def resolve_voice(folder: Path, engine: str, index: int, speaker_id: str | None, gender: str) -> tuple[Any, str]:
    """(voice, where it comes from) of a line said by ``speaker_id`` in the voice of ``gender``, by the rules of
    ``stt.dub``: the voice-over's own voice while the speaker and gender are those of the script, else the speaker's
    own voice (``speaker_voices.<engine>.json``) unless the gender differs from the speaker's, else the generic one."""
    records = _dub_records(folder, engine)
    mine = _line_records(records, index)
    if mine and mine[0].get("speaker") == speaker_id and mine[0].get("gender") == gender \
            and mine[0].get("voice") is not None:
        return mine[0]["voice"], "голос из озвучки серии"
    path = folder / f"speaker_voices.{engine}.json"
    own: dict[str, Any] = _load(path) if path.exists() else {}
    cards = _load(folder / "speakers.json") if (folder / "speakers.json").exists() else []
    card = next((c for c in cards if c.get("id") == speaker_id), {})
    meta_path = folder / f"speaker_voices.{engine}.meta.json"
    meta_all: dict[str, Any] = {}
    if meta_path.exists():
        try:
            loaded_meta = _load(meta_path)
            if isinstance(loaded_meta, dict):
                meta_all = loaded_meta
        except (OSError, ValueError):
            pass
    if speaker_id in own and card.get("gender") in (gender, None, "unknown"):
        voice = own[speaker_id]
        donors_dir = _donors_dir(_f5_settings(folder)) if engine == "f5" else None
        resolved_voice = (_native(voice, donors_dir)
                          if isinstance(voice, str) and voice.startswith("ref:") else voice)
        from stt.dub import donor_gender, is_donor_voice

        dg = (donor_gender(resolved_voice, meta_all.get(speaker_id), donors_dir=donors_dir)
              if is_donor_voice(resolved_voice) else None)
        if gender not in GENDERS or dg is None or dg == gender:
            return resolved_voice, "свой голос говорящего"
    voice = _generic_voice(folder, engine, gender if gender in GENDERS else "male", records, own)
    return voice, f"общий {'женский' if gender == 'female' else 'мужской'} голос"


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
                if k not in ("voices", "fallback", "own_voice", "standin_pool", "reference_language")}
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
