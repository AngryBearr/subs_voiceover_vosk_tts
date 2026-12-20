"""Per-cue emotions of an episode (``emotions.json``, schema ``stt-emotions-v1``): read API, freshness, launcher, CLI.

The detector itself (``stt.emotion_detector``) runs in ``emo_det_env`` through ``stt.emotion_worker``. This module is
deliberately light: standard library plus ``stt.runner`` / ``utils.atomic_io`` only, no NumPy, torch or audio
packages, so the dubbing and UI code can read emotions without the ML stack.

Coordinates: ``start_ms`` / ``end_ms`` are the times of ``subs.en.json`` (and of ``dub.ru.<engine>.json``), never
shifted by ``source.json["start"]``.

Usage::

    subs_env/bin/python -m stt.emotions <episode_dir>                    # summary by speaker
    subs_env/bin/python -m stt.emotions <episode_dir> --speaker S03 --emotional-only
    subs_env/bin/python -m stt.emotions <episode_dir> --cue 127 --context 2
    subs_env/bin/python -m stt.emotions <episode_dir> --check            # exit 0 fresh, 1 missing / stale
    subs_env/bin/python -m stt.emotions <episode_dir> --detect [--force] [--debug] [--no-pclm]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import os
import sys
import tempfile
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

log = logging.getLogger(__name__)

SCHEMA_VERSION = "stt-emotions-v1"
DETECTOR_VERSION = "wave10-v1"
EMOTIONS_FILE = "emotions.json"
DEBUG_FILE = "emotions.debug.json"
JOB_PREFIX = ".emotions_job."  # per-launch job files: ``<episode>/.emotions_job.<random>.json``
PROGRESS_STAGE = "emotions"

# Detector settings (``config["emotions"]`` overrides them). The first block is recorded in ``emotions.json``;
# all of them enter ``config_sha256`` and the freshness fingerprint.
DEFAULT_SETTINGS: dict[str, Any] = {
    "profile": DETECTOR_VERSION,
    "seed": 0,
    "pclm_anger_verifier": True,
    "sad_rescue": True,
    "min_duration_s": 1.5,
    "min_confidence": 0.5,
    "sad_rescue_min": 0.2,
    # Stage 1 shortlist thresholds of Wave 9/10 (``research.detect_emotions`` defaults)
    "s1_emo_min": 0.40,
    "s1_uncertain_min": 0.35,
    "ast_event_min": 0.25,
    "z_threshold": 1.8,
    "apply_base_guards": True,
    "use_ast": True,
    "ast_delivery": False,
    "non_speech_filter": True,
    "early_skip_short": True,
    "max_image_side": 336,
    "device": "cuda",
}
# keys that never change the result: kept out of the fingerprint (``engines``: which dub engines run it)
_RUNTIME_KEYS = frozenset({"enabled", "debug", "python", "engines"})
RECORDED_KEYS = ("profile", "seed", "pclm_anger_verifier", "sad_rescue", "min_duration_s", "min_confidence",
                 "sad_rescue_min")
# English cue fields whose change can change a detection (RU text, corrections and dub files never do)
CUE_FINGERPRINT_KEYS = ("index", "start", "end", "start_s", "end_s", "duration", "speaker", "text", "overlap", "ocr",
                        "non_speech")
UNKNOWN_SPEAKER = "?"  # key of cues without a speaker in ``speakers`` and ``by_speaker``
TIMING_TOLERANCE_MS = 1000
MIN_OVERLAP_SHARE = 0.5


class TTSMood(TypedDict):
    tts_mood: str
    strength: int
    whisper: bool
    shout: bool


NEUTRAL_TTS_MOOD: TTSMood = {"tts_mood": "neutral", "strength": 0, "whisper": False, "shout": False}


def neutral_tts_mood() -> TTSMood:
    """A fresh neutral TTS setting (callers may mutate it)."""
    return dict(NEUTRAL_TTS_MOOD)  # type: ignore[return-value]


# ---------------------------------------------------------------------------------------------------------------
# settings and fingerprint


def effective_settings(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """``DEFAULT_SETTINGS`` overlaid with ``config["emotions"]`` (a full stt config, or ``{}`` / None)."""
    section = (config or {}).get("emotions") if isinstance(config, Mapping) else None
    settings = copy.deepcopy(DEFAULT_SETTINGS)
    if isinstance(section, Mapping):
        settings.update({str(k): copy.deepcopy(v) for k, v in section.items()})
    return settings


def _canonical(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_json(data: Any) -> str:
    return hashlib.sha256(_canonical(data)).hexdigest()


def detector_settings(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """The effective settings that can change the output (runtime-only keys removed)."""
    return {k: v for k, v in effective_settings(config).items() if k not in _RUNTIME_KEYS}


def config_sha256(config: Mapping[str, Any] | None) -> str:
    return sha256_json({"detector_version": DETECTOR_VERSION, "settings": detector_settings(config)})


_FILE_HASHES: dict[tuple[str, int, int], str] = {}


def file_sha256(path: Path) -> str:
    """Streaming SHA-256, memoised per (path, size, mtime) within this process."""
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _FILE_HASHES:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        _FILE_HASHES[key] = digest.hexdigest()
    return _FILE_HASHES[key]


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cue_list(data: Any) -> list[dict[str, Any]]:
    """Cues of ``subs.en.json``: a list, or ``{"cues": [...]}``."""
    cues = data.get("cues") if isinstance(data, Mapping) else data
    if not isinstance(cues, list):
        raise ValueError("expected a list of cues or {'cues': [...]}")
    return cues


def cues_sha256(cues: Sequence[Mapping[str, Any]]) -> str:
    """Hash of the English cue fields that matter to the detector (``CUE_FINGERPRINT_KEYS``)."""
    return sha256_json([{k: cue.get(k) for k in CUE_FINGERPRINT_KEYS if k in cue} for cue in cues])


def read_source(episode_dir: Path) -> dict[str, Any]:
    path = Path(episode_dir) / "source.json"
    if not path.is_file():
        return {}
    data = read_json(path)
    return data if isinstance(data, dict) else {}


def audio_offset_s(source: Mapping[str, Any]) -> float:
    value = source.get("start") or 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def audio_stream(source: Mapping[str, Any]) -> int:
    try:
        return int(source.get("audio_stream") or 0)
    except (TypeError, ValueError):
        return 0


def resolve_media(episode_dir: Path, media: Path | None = None,
                  source: Mapping[str, Any] | None = None) -> Path | None:
    """The video: ``media`` when given, else ``source.json["media"]`` (relative to the episode), else None."""
    if media is not None:
        return Path(media).expanduser().resolve()
    value = (source if source is not None else read_source(episode_dir)).get("media")
    if not value:
        return None
    path = Path(str(value)).expanduser()
    return (path if path.is_absolute() else Path(episode_dir) / path).resolve()


def diarization_path(episode_dir: Path) -> Path | None:
    """Speaker turns used for overlap telemetry: ``diarization.json``, the newest refined DiariZen file, or the
    plain DiariZen file (audio clock)."""
    directory = Path(episode_dir)
    plain = directory / "diarization.json"
    if plain.is_file():
        return plain
    refined = sorted(directory.glob("diarization.*.refined.*.json"),
                     key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    for path in (*refined, directory / "diarization.diarizen-v2.json"):
        if path.is_file():
            return path
    return None


def compute_episode_fingerprint(episode_dir: Path, config: Mapping[str, Any], *,
                                media: Path | None = None) -> dict[str, Any]:
    """Everything the detector output depends on, hashed: ``{"fingerprint", "cues_sha256", ...}``.

    Covers the English cues (``CUE_FINGERPRINT_KEYS``), ``audio.wav``, ``source.json`` start / audio stream, the
    diarization file, the video (path, size and mtime; only when ``sad_rescue`` uses it) and the effective
    detector settings plus
    ``DETECTOR_VERSION``. ``subs.ru.json``, ``corrections.json`` and ``dub.ru.*.json`` are never read.
    """
    directory = Path(episode_dir)
    subs, audio = directory / "subs.en.json", directory / "audio.wav"
    for path in (subs, audio):
        if not path.is_file():
            raise FileNotFoundError(f"Missing episode file: {path}")
    settings = effective_settings(config)
    source = read_source(directory)
    video = resolve_media(directory, media, source)
    video_ok = bool(video is not None and video.is_file())
    diar = diarization_path(directory)
    info: dict[str, Any] = {
        "cues_sha256": cues_sha256(cue_list(read_json(subs))),
        "audio_sha256": file_sha256(audio),
        "audio_offset_s": audio_offset_s(source),
        "audio_stream": audio_stream(source),
        "video_available": video_ok,
        "diarization": None if diar is None else {"name": diar.name, "sha256": file_sha256(diar)},
        "config_sha256": config_sha256(config),
    }
    video_key: dict[str, Any] = {"used": bool(settings.get("sad_rescue"))}
    if video_key["used"]:
        stat = video.stat() if video_ok and video is not None else None
        video_key.update(path=str(video) if video is not None else None, available=video_ok,
                         size=stat.st_size if stat is not None else None,
                         mtime_ns=stat.st_mtime_ns if stat is not None else None)
    info["fingerprint"] = sha256_json({
        "schema": SCHEMA_VERSION, "detector_version": DETECTOR_VERSION,
        **{k: info[k] for k in ("cues_sha256", "audio_sha256", "audio_offset_s", "audio_stream", "diarization",
                                "config_sha256")},
        "video": video_key,
    })
    return info


def emotions_path(episode_dir: Path) -> Path:
    return Path(episode_dir) / EMOTIONS_FILE


def is_fresh(episode_dir: Path, config: Mapping[str, Any], *, media: Path | None = None) -> bool:
    """``emotions.json`` exists, has this schema / detector version and matches the current inputs."""
    path = emotions_path(episode_dir)
    if not path.is_file():
        return False
    try:
        data = read_json(path)
        expected = compute_episode_fingerprint(episode_dir, config, media=media)["fingerprint"]
    except (OSError, ValueError) as exc:
        log.warning("%s: cannot check emotions (%s)", episode_dir, exc)
        return False
    return (isinstance(data, dict) and data.get("schema") == SCHEMA_VERSION
            and (data.get("detector") or {}).get("version") == DETECTOR_VERSION
            and (data.get("source") or {}).get("fingerprint") == expected)


# ---------------------------------------------------------------------------------------------------------------
# reading


@dataclass(frozen=True)
class CueEmotion:
    """One cue of ``emotions.json``."""

    index: int
    speaker: str | None
    start_ms: int
    end_ms: int
    core: str
    intensity: int | None
    confidence: float
    delivery: tuple[str, ...] = ()
    guard: tuple[str, ...] = ()
    final: Mapping[str, Any] = field(default_factory=lambda: dict(NEUTRAL_TTS_MOOD))
    acoustics: Mapping[str, Any] = field(default_factory=dict)
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # read-only views of private copies: callers of ``get()`` / ``for_cue()`` cannot change the cached state
        for name in ("final", "acoustics", "evidence"):
            object.__setattr__(self, name, types.MappingProxyType(copy.deepcopy(dict(getattr(self, name)))))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CueEmotion:
        final = data.get("final") if isinstance(data.get("final"), Mapping) else {}
        return cls(
            index=int(data["index"]), speaker=(str(data["speaker"]) if data.get("speaker") else None),
            start_ms=int(data["start_ms"]), end_ms=int(data["end_ms"]), core=str(data.get("core") or "neutral"),
            intensity=None if data.get("intensity") is None else int(data["intensity"]),
            confidence=float(data.get("confidence") or 0.0),
            delivery=tuple(str(t) for t in data.get("delivery") or ()),
            guard=tuple(str(g) for g in data.get("guard") or ()),
            final={"tts_mood": str(final.get("tts_mood") or "neutral"), "strength": int(final.get("strength") or 0),
                   "whisper": bool(final.get("whisper")), "shout": bool(final.get("shout"))},
            acoustics=dict(data.get("acoustics") or {}), evidence=dict(data.get("evidence") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "speaker": self.speaker, "start_ms": self.start_ms, "end_ms": self.end_ms,
                "core": self.core, "intensity": self.intensity, "confidence": self.confidence,
                "delivery": list(self.delivery), "guard": list(self.guard), "final": copy.deepcopy(dict(self.final)),
                "acoustics": copy.deepcopy(dict(self.acoustics)), "evidence": copy.deepcopy(dict(self.evidence))}

    @property
    def mood(self) -> str:
        return str(self.final.get("tts_mood") or "neutral")

    @property
    def strength(self) -> int:
        return int(self.final.get("strength") or 0)

    @property
    def whisper(self) -> bool:
        return bool(self.final.get("whisper"))

    @property
    def shout(self) -> bool:
        return bool(self.final.get("shout"))

    @property
    def is_emotional(self) -> bool:
        return self.strength > 0 and self.mood != "neutral"

    def tts(self) -> TTSMood:
        """Fresh TTS settings; neutral whenever the cue is guarded."""
        if self.guard:
            return neutral_tts_mood()
        return {"tts_mood": self.mood, "strength": self.strength, "whisper": self.whisper, "shout": self.shout}


TIMING_KEYS = ("start", "end", "start_ms", "end_ms", "start_s", "end_s")


def _number(value: Any) -> float | None:
    """A finite int / float (never a bool, string or None)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _cue_interval_ms(cue: Mapping[str, Any]) -> tuple[int, int] | None:
    """``(start_ms, end_ms)`` of a caller's cue, units read per pair; None when absent, partial or invalid.

    First pair present wins: ``start_ms``/``end_ms`` (milliseconds), ``start_s``/``end_s`` (seconds), then
    ``start``/``end``: both ints are milliseconds (``subs.en.json`` / ``dub.ru.<engine>.json``), a float on either
    side makes both seconds (``(10.1, 12.0)`` is 10100-12000 ms). Only one edge, a non-number or ``end < start``
    is invalid.
    """
    for start_key, end_key, unit in (("start_ms", "end_ms", "ms"), ("start_s", "end_s", "s"),
                                     ("start", "end", None)):
        if start_key not in cue and end_key not in cue:
            continue
        start, end = _number(cue.get(start_key)), _number(cue.get(end_key))
        if start is None or end is None:
            return None
        seconds = unit == "s" or (unit is None and (isinstance(cue[start_key], float)
                                                    or isinstance(cue[end_key], float)))
        scale = 1000.0 if seconds else 1.0
        start_ms, end_ms = int(round(start * scale)), int(round(end * scale))
        return (start_ms, end_ms) if end_ms >= start_ms else None
    return None


cue_times_ms = _cue_interval_ms  # public name


def times_match(start_ms: int, end_ms: int, entry: CueEmotion) -> bool:
    """Same cue in time: both edges within ``TIMING_TOLERANCE_MS``, or an overlap of at least half the shorter one."""
    if abs(start_ms - entry.start_ms) <= TIMING_TOLERANCE_MS and abs(end_ms - entry.end_ms) <= TIMING_TOLERANCE_MS:
        return True
    overlap = min(end_ms, entry.end_ms) - max(start_ms, entry.start_ms)
    shorter = min(end_ms - start_ms, entry.end_ms - entry.start_ms)
    return shorter > 0 and overlap >= MIN_OVERLAP_SHARE * shorter


class EpisodeEmotions:
    """The emotions of one episode, indexed by cue and by speaker. ``available`` is False when nothing was read."""

    def __init__(self, *, available: bool = False, schema: str = SCHEMA_VERSION,
                 detector: Mapping[str, Any] | None = None, source: Mapping[str, Any] | None = None,
                 summary: Mapping[str, Any] | None = None, speakers: Mapping[str, Any] | None = None,
                 cues: Sequence[CueEmotion] = ()) -> None:
        self.available = available
        self.schema = schema
        self.detector: dict[str, Any] = dict(detector or {})
        self.source: dict[str, Any] = dict(source or {})
        self.summary: dict[str, Any] = dict(summary or {})
        self.speakers: dict[str, Any] = dict(speakers or {})
        self.cues: tuple[CueEmotion, ...] = tuple(sorted(cues, key=lambda c: (c.start_ms, c.end_ms, c.index)))
        self._by_index = {cue.index: cue for cue in self.cues}
        grouped: dict[str, list[CueEmotion]] = {}
        for cue in self.cues:
            grouped.setdefault(cue.speaker or UNKNOWN_SPEAKER, []).append(cue)
        self._by_speaker = {k: tuple(v) for k, v in grouped.items()}

    @classmethod
    def unavailable(cls) -> EpisodeEmotions:
        return cls(available=False)

    @classmethod
    def from_document(cls, data: Mapping[str, Any]) -> EpisodeEmotions:
        if data.get("schema") != SCHEMA_VERSION:
            raise ValueError(f"unsupported emotions schema {data.get('schema')!r} (expected {SCHEMA_VERSION})")
        return cls(available=True, schema=str(data["schema"]), detector=data.get("detector"),
                   source=data.get("source"), summary=data.get("summary"), speakers=data.get("speakers"),
                   cues=[CueEmotion.from_dict(item) for item in data.get("cues") or []])

    def __len__(self) -> int:
        return len(self.cues)

    def get(self, index: int, *, speaker: str | None = None) -> CueEmotion | None:
        entry = self._by_index.get(int(index))
        if entry is None or (speaker and entry.speaker != speaker):
            return None
        return entry

    def for_cue(self, cue: Mapping[str, Any]) -> CueEmotion | None:
        """The entry of a subtitle / dub cue, or None when its index, speaker or timing no longer matches.

        Index: ``source_index`` when set, else ``index``. When the cue has a ``speaker`` key it must equal the
        detected one (a speaker changed or cleared by hand never inherits an emotion). A valid time interval is
        required (``_cue_interval_ms``) and must still match (``times_match``); for a lookup by index alone use
        ``get(index, speaker=...)``. Only the English cue matters: edits of the Russian text keep the match.
        """
        raw_index = cue.get("source_index")
        if raw_index is None:
            raw_index = cue.get("index")
        try:
            index = int(raw_index)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        entry = self._by_index.get(index)
        if entry is None:
            return None
        if "speaker" in cue and str(cue.get("speaker") or "").strip() != (entry.speaker or ""):
            return None
        times = _cue_interval_ms(cue)
        if times is None or not times_match(times[0], times[1], entry):
            return None
        return entry

    def for_speaker(self, speaker: str, *, emotional_only: bool = False) -> tuple[CueEmotion, ...]:
        cues = self._by_speaker.get(speaker, ())
        return tuple(c for c in cues if c.is_emotional) if emotional_only else cues

    def by_speaker(self, *, emotional_only: bool = False) -> dict[str, tuple[CueEmotion, ...]]:
        result = {speaker: self.for_speaker(speaker, emotional_only=emotional_only)
                  for speaker in sorted(self._by_speaker)}
        return {k: v for k, v in result.items() if v}

    def at(self, speaker: str, time_ms: int) -> CueEmotion | None:
        """The cue of ``speaker`` that contains ``time_ms`` (edges included)."""
        for cue in self._by_speaker.get(speaker, ()):
            if cue.start_ms <= time_ms <= cue.end_ms:
                return cue
        return None

    def neighbors(self, index: int, *, radius: int = 2, include_self: bool = True) -> tuple[CueEmotion, ...]:
        """Up to ``radius`` cues of the same speaker before and after ``index``, in time order."""
        entry = self._by_index.get(int(index))
        if entry is None:
            return ()
        same = self._by_speaker.get(entry.speaker or UNKNOWN_SPEAKER, ())
        position = next(i for i, cue in enumerate(same) if cue.index == entry.index)
        lo, hi = max(0, position - max(0, radius)), position + max(0, radius) + 1
        return tuple(c for c in same[lo:hi] if include_self or c.index != entry.index)

    def tts_for_cue(self, cue: Mapping[str, Any]) -> TTSMood:
        """TTS settings of a cue; a fresh neutral dict when unavailable, missing, mismatched (index, speaker,
        timing; a cue without valid times never matches) or guarded."""
        if not self.available:
            return neutral_tts_mood()
        entry = self.for_cue(cue)
        return neutral_tts_mood() if entry is None else entry.tts()


def load_emotions(episode_dir: Path, *, required: bool = False, check_fresh: bool = False,
                  config: Mapping[str, Any] | None = None, media: Path | None = None) -> EpisodeEmotions:
    """Read ``<episode>/emotions.json``.

    Missing, unreadable or (with ``check_fresh``) stale results give an unavailable ``EpisodeEmotions`` (every
    ``tts_for_cue`` neutral), or raise with ``required=True``.
    """
    path = emotions_path(episode_dir)

    def fail(message: str, exc: type[Exception] = RuntimeError) -> EpisodeEmotions:
        if required:
            raise exc(message)
        log.info("%s", message)
        return EpisodeEmotions.unavailable()

    if not path.is_file():
        return fail(f"{path}: no emotions (run `python -m stt.emotions {episode_dir} --detect`)", FileNotFoundError)
    try:
        data = read_json(path)
        if not isinstance(data, Mapping):
            raise ValueError("not a JSON object")
        emotions = EpisodeEmotions.from_document(data)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return fail(f"{path}: unreadable emotions ({exc})")
    if check_fresh and not is_fresh(episode_dir, config or {}, media=media):
        return fail(f"{path}: emotions are stale (inputs or detector settings changed)")
    return emotions


# ---------------------------------------------------------------------------------------------------------------
# summaries (shared with the detector)


def summarize(cues: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(summary, speakers)`` blocks of a document from its ``cues`` dicts.

    ``counts`` counts every non-neutral core (surprise / disgust included, although TTS plays them neutral);
    ``emotional`` counts cues whose TTS setting is not neutral.
    """
    entries = [CueEmotion.from_dict(item) for item in cues]

    def block(items: Sequence[CueEmotion]) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for item in items:
            if item.core != "neutral":
                counts[item.core] = counts.get(item.core, 0) + 1
        return {"total": len(items), "emotional": sum(c.is_emotional for c in items),
                "guarded": sum(bool(c.guard) for c in items), "counts": dict(sorted(counts.items()))}

    summary = block(entries)
    summary = {"total": summary["total"], "shortlisted": sum(bool(c.evidence.get("shortlisted")) for c in entries),
               "emotional": summary["emotional"], "guarded": summary["guarded"], "counts": summary["counts"]}
    grouped: dict[str, list[CueEmotion]] = {}
    for entry in entries:
        grouped.setdefault(entry.speaker or UNKNOWN_SPEAKER, []).append(entry)
    speakers = {}
    for speaker in sorted(grouped):
        stats = block(grouped[speaker])
        speakers[speaker] = {"total": stats["total"], "emotional": stats["emotional"], "counts": stats["counts"],
                             "guarded": stats["guarded"]}
    return summary, speakers


# ---------------------------------------------------------------------------------------------------------------
# running the detector


def detect_episode(episode_dir: Path, config: Mapping[str, Any], *, media: Path | None = None, force: bool = False,
                   debug: bool = False, log_path: Path | None = None, python: Path | None = None,
                   on_poll: Callable[[], None] | None = None) -> Path:
    """Make ``emotions.json`` fresh: return it when it already is, else run the detector worker in ``emo_det_env``.

    The worker gets its own job file inside the episode folder (``.emotions_job.<random>.json``, removed
    afterwards), ``PYTHONHASHSEED`` / ``CUBLAS_WORKSPACE_CONFIG`` from the start and the rest of this environment
    (``STT_PROGRESS`` of a running ``stt.run`` stage, ``HF_HUB_OFFLINE`` when set). Raises when the worker fails,
    leaves no ``emotions.json`` or one made from other inputs than the current fingerprint.
    """
    from stt.runner import ENV_WORKERS, WorkerSpec, run_worker

    directory = Path(episode_dir).expanduser().resolve()
    out = emotions_path(directory)
    if not force and is_fresh(directory, config, media=media):
        log.info("%s: emotions are fresh", directory.name)
        return out
    settings = effective_settings(config)
    expected = compute_episode_fingerprint(directory, config, media=media)["fingerprint"]
    job = {"episode_dir": str(directory), "config": {"emotions": settings},
           "media": str(Path(media).expanduser().resolve()) if media is not None else None,
           "debug": bool(debug), "output": str(out)}
    spec = ENV_WORKERS.get("emotions") or WorkerSpec("emo_det_env", "stt.emotion_worker", "Emotion detector")
    environ = dict(os.environ)
    environ["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(Path(__file__).resolve().parent.parent), os.environ.get("PYTHONPATH")) if p)
    environ["PYTHONHASHSEED"] = str(int(settings.get("seed") or 0))  # hash randomization is fixed at start-up
    environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    with tempfile.NamedTemporaryFile(dir=directory, prefix=JOB_PREFIX, suffix=".json", delete=False, mode="w",
                                     encoding="utf-8") as handle:
        json.dump(job, handle, ensure_ascii=False, indent=2)
        job_path = Path(handle.name)
    try:
        run_worker(spec, [str(job_path)], log_path, python=python, env=environ, on_poll=on_poll)
    finally:
        job_path.unlink(missing_ok=True)
    label = spec.label or spec.module
    if not out.is_file():
        raise RuntimeError(f"{label} finished without writing {out}")
    try:
        data = read_json(out)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"{label} wrote an unreadable {out} ({exc})") from exc
    written = (data.get("source") or {}).get("fingerprint") if isinstance(data, Mapping) else None
    if written != expected:
        raise RuntimeError(f"{label} wrote {out} for other inputs (fingerprint {written!r}, expected {expected!r}); "
                           "were the episode files changed during the run?")
    return out


# ---------------------------------------------------------------------------------------------------------------
# CLI


def _load_config(path: Path | None) -> dict[str, Any]:
    """``--config`` file, else ``stt_config.json`` + ``stt_config.local.json`` of the repository (if present)."""
    from stt.config import deep_merge

    if path is not None:
        data = read_json(path)
        return data if isinstance(data, dict) else {}
    root = Path(__file__).resolve().parent.parent
    config: dict[str, Any] = {}
    for name in ("stt_config.json", "stt_config.local.json"):
        candidate = root / name
        if candidate.is_file():
            data = read_json(candidate)
            if isinstance(data, dict):
                config = deep_merge(config, data)
    return config


def _describe(cue: CueEmotion) -> str:
    mood = cue.mood + (f"/{cue.strength}" if cue.strength else "")
    flags = "".join(f" +{name}" for name in ("whisper", "shout") if getattr(cue, name))
    guard = f" guard={','.join(cue.guard)}" if cue.guard else ""
    decision = cue.evidence.get("decision")
    return (f"#{cue.index:<5} {cue.speaker or '?':<6} {cue.start_ms / 1000:9.2f}-{cue.end_ms / 1000:<9.2f} "
            f"{cue.core:<9} conf={cue.confidence:.2f} tts={mood}{flags}{guard}"
            + (f" [{decision}]" if decision else ""))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m stt.emotions",
                                     description="Per-cue emotions of an episode (emotions.json).")
    parser.add_argument("episode_dir", type=Path)
    parser.add_argument("--speaker", help="only this speaker's cues")
    parser.add_argument("--emotional-only", action="store_true", help="only cues with a non-neutral TTS mood")
    parser.add_argument("--cue", type=int, help="one cue by index")
    parser.add_argument("--context", type=int, default=0, metavar="R",
                        help="with --cue: R cues of the same speaker before and after")
    parser.add_argument("--at", type=float, metavar="SECONDS", help="with --speaker: the cue at this time")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    parser.add_argument("--check", action="store_true", help="exit 0 when emotions.json is fresh, 1 otherwise")
    parser.add_argument("--detect", action="store_true", help="run the detector (emo_det_env) unless fresh")
    parser.add_argument("--force", action="store_true", help="with --detect: run even when fresh")
    parser.add_argument("--debug", action="store_true", help="with --detect: also write emotions.debug.json")
    parser.add_argument("--video", type=Path, help="video for the sad rescue (default: source.json media)")
    parser.add_argument("--config", type=Path, help="stt config JSON (default: stt_config.json + local)")
    parser.add_argument("--no-pclm", action="store_true", help="with --detect: skip the PCLM anger verifier")
    parser.add_argument("--no-sad-rescue", action="store_true", help="with --detect: skip the audio+video sad rescue")
    return parser


def _cli_config(args: argparse.Namespace) -> dict[str, Any]:
    config = _load_config(args.config)
    section = dict(config.get("emotions") or {}) if isinstance(config.get("emotions"), Mapping) else {}
    if args.no_pclm:
        section["pclm_anger_verifier"] = False
    if args.no_sad_rescue:
        section["sad_rescue"] = False
    return {**config, "emotions": section}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    episode = args.episode_dir.expanduser().resolve()
    if args.check or args.detect:
        config = _cli_config(args)
        if args.check:
            fresh = is_fresh(episode, config, media=args.video)
            print("fresh" if fresh else "missing or stale")
            return 0 if fresh else 1
        path = detect_episode(episode, config, media=args.video, force=args.force, debug=args.debug,
                              log_path=episode / "logs" / "emotions.log")
        print(path)
        return 0
    emotions = load_emotions(episode)
    if not emotions.available:
        print(f"{episode}: no emotions.json", file=sys.stderr)
        return 1
    if args.cue is not None:
        selected: tuple[CueEmotion, ...] = (emotions.neighbors(args.cue, radius=args.context) if args.context
                                            else tuple(filter(None, [emotions.get(args.cue)])))
    elif args.speaker and args.at is not None:
        selected = tuple(filter(None, [emotions.at(args.speaker, int(round(args.at * 1000)))]))
    elif args.speaker:
        selected = emotions.for_speaker(args.speaker, emotional_only=args.emotional_only)
    elif args.emotional_only:
        selected = tuple(c for c in emotions.cues if c.is_emotional)
    else:
        if args.json:
            print(json.dumps({"summary": emotions.summary, "speakers": emotions.speakers}, ensure_ascii=False,
                             indent=2))
            return 0
        summary = emotions.summary
        print(f"{episode.name}: {summary.get('total', 0)} cues, {summary.get('shortlisted', 0)} shortlisted, "
              f"{summary.get('emotional', 0)} emotional, {summary.get('guarded', 0)} guarded "
              f"{summary.get('counts', {})}")
        for speaker, stats in emotions.speakers.items():
            print(f"  {speaker:<8} {stats.get('emotional', 0):>4} / {stats.get('total', 0):<5} "
                  f"guarded={stats.get('guarded', 0):<4} {stats.get('counts', {})}")
        return 0
    if args.json:
        print(json.dumps([c.to_dict() for c in selected], ensure_ascii=False, indent=2))
    else:
        for cue in selected:
            print(_describe(cue))
    return 0 if selected else 1


if __name__ == "__main__":
    raise SystemExit(main())
