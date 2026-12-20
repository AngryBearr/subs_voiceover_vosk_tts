r"""Standalone two-stage audio + video emotion detector for prepared episode folders (Wave 5, track 5A).

Stage 1 scans every selected cue with ``emotion2vec_plus_base`` and an AudioSet tagger (AST, ``--no-ast`` skips
it). Cues that look emotional, uncertain or acoustically unusual are shortlisted; only those go through
``Qwen2.5-Omni-7B`` (audio, plus three keyframes in the audio + video modes; never the transcript). Subtitles that
only describe a sound (``[MEOWS]``, ``(applause)``, ``stt.show_events.is_non_speech``) and cues shorter than
``--min-duration-s`` never reach stage 2 and stay neutral. ``fuse_predictions`` merges both stages into one
canonical prediction per cue. The two stages are never in video memory together.

Episode folders are read only: ``subs.en.json``, ``audio.wav``, ``source.json`` and the optional
``subs.ru.json`` (copied to ``ru_text`` for people, never given to a model). Results go to ``--out`` alone;
an ``--out`` inside any prepared episode folder (recognised by its files) or any ``STT_*`` folder is refused.

Clock: cue times in ``subs.en.json`` are on the clock of the original media. ``start_s`` / ``end_s`` in the output
are positions in ``audio.wav`` (media time minus ``source.start``), as in the Phase 1 pack.

Run it in ``emo_det_env`` (funasr, transformers, bitsandbytes; also needs ``praat-parselmouth``)::

    ~/subs_voiceover_shared/emo_det_env/bin/python -m research.detect_emotions \
        --episode <dir> --sample-cues 60 --stage2-mode audio_logit_sink --out output/exp_emo_det/wave5/emotions.json
    ~/subs_voiceover_shared/emo_det_env/bin/python -m research.detect_emotions \
        --cold-verify output/exp_emo_det/wave5/emotions.json
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import importlib.util
import json
import logging
import math
import os
import random
import re
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby
from pathlib import Path
from typing import Any, NamedTuple

import av
import numpy as np
import soundfile as sf
from av.error import FFmpegError

from research.emotion_bench_run import (
    ARM_REGISTRY, EXTRAPOLATE_CUES, FRAME_KEYS, SAMPLE_RATE, ArmSpec, CachedAcousticAdapter, EmotionAdapter,
    ModelOutput, _cuda_sync, _default_subprocess, _finite, _peak_mb, _peak_reserved_mb, _reset_peak, _versions,
    arm_prompt_sha256, clip_audio_path, compare_runs, enable_determinism, file_sha256, finalize_prediction,
    group_ast_events, load_wav, make_adapter, map_acoustic_emotion, model_revision, move_inputs, resolve_device,
)
from research.emotion_taxonomy import (
    DELIVERY_TAGS, GUARD_REASONS, apply_guards, compute_speaker_baselines, detect_base_guards,
    extract_cue_acoustics,
)
from stt.show_events import is_non_speech
from utils.atomic_io import write_text_atomic

# Do not import research.emotion_bench_build here: it sets CUDA_VISIBLE_DEVICES="" at import time.
RATE = SAMPLE_RATE


def _text(cue: Mapping[str, Any]) -> str:
    value = cue.get("text", [])
    return " ".join(value) if isinstance(value, list) else str(value)

log = logging.getLogger(__name__)

SCHEMA = "emotion_detect/1"
EPISODE_FILES = ("subs.en.json", "audio.wav", "source.json")  # any of these marks a prepared episode folder
STAGE2_MODES = ("fastgen", "logit", "both", "audio_logit", "audio_logit_sink", "av_logit_sink",
                "audio_av_cascade")
SHOW_TYPES = ("live_action", "anime", "animation")
STAGE1_ARM = "emotion2vec_base"
STAGE2_ARMS = {"fastgen": "qwen25_omni_7b_av_fastgen", "logit": "qwen25_omni_7b_av_logit",
               "audio_logit": "qwen25_omni_7b_audio_logit", "audio_logit_sink": "qwen25_omni_7b_audio_logit_sink",
               "av_logit_sink": "qwen25_omni_7b_av_logit_sink",
               "audio_av_cascade": "qwen25_omni_7b_audio_logit_sink"}
# stage 2 modes that never look at the video: no keyframes are extracted for them
AUDIO_ONLY_MODES = ("audio_logit", "audio_logit_sink")
PARALINGUISTIC_EVENTS = ("laugh", "cry", "whisper", "shout", "sigh", "gasp")
AST_DELIVERY_TAGS = ("whisper", "shout", "voice_break", "laugh", "breath")
FRAME_SHARES = dict(zip(FRAME_KEYS, (0.25, 0.50, 0.75)))
# shorter targets are zero-padded to this: the model front-ends cannot frame less than 25 ms
MIN_MODEL_SAMPLES = RATE // 10
# a decoded frame further than this from the wanted time means the seek missed
FRAME_TOLERANCE_S = 0.5
# from this many measurements on, the median (free of the slow first CUDA calls) stands for the per-cue time
MIN_STEADY_SAMPLES = 4
# below this many cues the timing is only a rough guess for a whole episode
SMALL_SAMPLE_CUES = 100
KNOWN_SHOWS = (("survivor", "Survivor"), ("amazing race", "Amazing Race"), ("death note", "Death Note"),
               ("superman doomsday", "Superman Doomsday"))


# ---------------------------------------------------------------------------------------------------------------
# shows and episodes


def _words(text: str) -> str:
    return " ".join(re.sub(r"[\W_]+", " ", str(text)).lower().split())


def detect_show_type(*texts: str) -> str:
    """``anime`` / ``animation`` / ``live_action`` from words in the episode path, media path or show name."""
    words = f" {_words(' / '.join(texts))} "
    if " death note " in words or " anime " in words:
        return "anime"
    if " superman " in words or " cartoon " in words:
        return "animation"
    return "live_action"


def infer_show(episode_dir: str | Path, media: str | Path) -> str:
    """Show name: a known show, else the media name before its episode / year / quality marker.

    The file name is the strongest evidence; the folders around it are only a fallback.
    """

    def known(*texts: str) -> str | None:
        words = [f" {_words(text)} " for text in texts]
        return next((name for text in words for needle, name in KNOWN_SHOWS if f" {needle} " in text), None)

    marker = re.compile(r"\bS\d{1,2}\s?E\d{1,3}\b|\b\d{1,2}x\d{2}\b|\s-\s\d{1,3}\b|\b(?:19|20)\d{2}\b|\b\d{3,4}p\b",
                        re.IGNORECASE)
    generic = re.compile(r"(?:stt|season|s)\s*\d*", re.IGNORECASE)

    def title_of(name: str) -> str | None:
        text = " ".join(re.sub(r"[._]+", " ", name).split())
        title = marker.split(text)[0].strip(" -[(")
        title = re.sub(r"^STT\s+", "", title, flags=re.IGNORECASE)
        return title if title and not generic.fullmatch(title) else None

    names = (Path(media).parent.name, Path(media).parent.parent.name, Path(episode_dir).parent.name,
             Path(episode_dir).name)
    return (known(Path(media).stem, Path(episode_dir).name) or title_of(Path(media).stem)
            or known(str(media), str(episode_dir)) or next(filter(None, map(title_of, names)), Path(media).stem))


def _cue_list(data: Any, path: Path) -> list[dict[str, Any]]:
    cues = data.get("cues") if isinstance(data, Mapping) else data
    if not isinstance(cues, list):
        raise ValueError(f"{path}: expected a list of cues or {{'cues': [...]}}")
    return cues


def _cue_window(cue: Mapping[str, Any], offset_s: float, duration_s: float) -> tuple[float, float] | None:
    """The cue inside ``audio.wav`` in seconds (clipped to its ends), or None when nothing of it is there."""
    try:
        if "start" in cue and "end" in cue:
            start, end = float(cue["start"]) / 1000, float(cue["end"]) / 1000
        else:
            start, end = float(cue["start_s"]), float(cue["end_s"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(start) and math.isfinite(end)):
        return None
    start, end = max(0.0, start - offset_s), min(duration_s, end - offset_s)
    return (start, end) if round(end * RATE) > round(start * RATE) else None


def load_diarization_turns(episode_dir: str | Path) -> list[dict[str, Any]] | None:
    """Read audio-clock turns, preferring refined DiariZen; None means no valid file is available."""
    directory = Path(episode_dir)
    refined = sorted(directory.glob("diarization.*.refined.*.json"),
                     key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    candidates = [*refined, directory / "diarization.diarizen-v2.json"]
    seen_paths: set[Path] = set()
    for path in candidates:
        if path in seen_paths or not path.is_file():
            continue
        seen_paths.add(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            turns = data["turns"]
            if not isinstance(turns, list) or not turns:
                raise ValueError("expected a non-empty list of turns")
            clean: list[dict[str, Any]] = []
            for turn in turns:
                start, end = float(turn["start"]), float(turn["end"])
                speaker = turn["speaker"]
                if not (math.isfinite(start) and math.isfinite(end) and end > start
                        and isinstance(speaker, str) and speaker):
                    raise ValueError("invalid turn")
                clean.append({"start": start, "end": end, "speaker": speaker})
            return clean
        except (OSError, KeyError, TypeError, ValueError) as exc:
            log.warning("%s: cannot read diarization turns (%s)", path, exc)
    return None


def _union_length(intervals: Sequence[tuple[float, float]]) -> float:
    """Total union length of positive intervals (prevents double-counting overlapping turns)."""
    ordered = sorted(intervals)
    total, cur_s, cur_e = 0.0, ordered[0][0], ordered[0][1]
    for s, e in ordered[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + (cur_e - cur_s)


def second_speaker_overlap(turns: Sequence[Mapping[str, Any]] | None, start_s: float,
                           end_s: float) -> tuple[float | None, int | None]:
    """Second-largest per-speaker union overlap and number of speakers inside the cue."""
    if not turns:
        return None, None
    by_speaker: dict[str, list[tuple[float, float]]] = {}
    for turn in turns:
        lo, hi = max(start_s, float(turn["start"])), min(end_s, float(turn["end"]))
        if hi > lo:
            by_speaker.setdefault(str(turn["speaker"]), []).append((lo, hi))
    ranked = sorted((_union_length(spans) for spans in by_speaker.values()), reverse=True)
    return round(ranked[1], 4) if len(ranked) > 1 else 0.0, len(ranked)


def load_episode(directory: str | Path, *, show: str | None = None, show_type: str = "auto",
                 max_second_speaker_s: float | None = None
                 ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """``(episode metadata, rows)`` with acoustics, speaker baselines and base guards over ALL cues.

    Selection happens later, so a sampled cue gets the same speaker z-scores as in a full-episode run.
    """
    directory = Path(directory).expanduser().resolve()
    audio = directory / "audio.wav"
    for path in (directory / "subs.en.json", audio, directory / "source.json"):
        if not path.is_file():
            raise FileNotFoundError(f"Missing episode file: {path}")
    source = json.loads((directory / "source.json").read_text(encoding="utf-8"))
    if not source.get("media"):
        raise ValueError(f"{directory / 'source.json'}: no 'media'")
    media = Path(source["media"]).expanduser()
    media = (media if media.is_absolute() else directory / media).resolve()
    info = sf.info(audio)
    if info.samplerate != RATE or info.channels != 1 or info.subtype != "PCM_16":
        raise ValueError(f"Expected 16 kHz mono PCM16: {audio}")
    subs_path, ru_path = directory / "subs.en.json", directory / "subs.ru.json"
    subtitles = _cue_list(json.loads(subs_path.read_text(encoding="utf-8")), subs_path)
    russian: dict[int, str] = {}
    if ru_path.is_file():
        russian = {int(cue.get("index", i)): _text(cue) for i, cue in
                   enumerate(_cue_list(json.loads(ru_path.read_text(encoding="utf-8")), ru_path))}
    show = show or infer_show(directory, media)
    if show_type == "auto":
        show_type = detect_show_type(show, str(media), str(directory))
    episode = {
        "episode_dir": str(directory), "media": str(media), "show": show, "show_type": show_type,
        "duration_s": float(info.duration), "source": source, "total_cues": len(subtitles),
        "subs_sha256": file_sha256(subs_path), "audio_sha256": file_sha256(audio),
    }
    offset_s = float(source.get("start") or 0)
    samples, _ = sf.read(audio, dtype="float64")  # once: opening the file per cue is slow on some disks
    turns = load_diarization_turns(directory)
    rows: list[dict[str, Any]] = []
    seen: set[int] = set()
    for position, cue in enumerate(subtitles):
        number = int(cue.get("index", position))
        if number in seen:
            raise ValueError(f"{subs_path}: duplicate cue index {number}")
        seen.add(number)
        window = _cue_window(cue, offset_s, episode["duration_s"])
        if window is None:
            log.warning("%s: cue %d has no valid window in audio.wav, skipped", directory.name, number)
            continue
        start_s, end_s = window
        acoustics = extract_cue_acoustics(samples, start_s, end_s)
        second_speaker_s, n_turn_speakers = second_speaker_overlap(turns, start_s, end_s)
        acoustics.update(second_speaker_s=second_speaker_s, n_turn_speakers=n_turn_speakers)
        guards = detect_base_guards(cue, acoustics["snr_db"], acoustics["speech_s"])
        if (max_second_speaker_s is not None and second_speaker_s is not None
                and second_speaker_s >= max_second_speaker_s):
            guards = [g for g in GUARD_REASONS if g in {*guards, "overlap"}]
        text = _text(cue)
        rows.append({
            **cue, "id": str(number), "cue": number, "episode_dir": str(directory), "episode": str(media),
            "show": show, "show_type": show_type, "source": source, "duration_s": episode["duration_s"],
            "start_s": start_s, "end_s": end_s, "text": text, "ru_text": russian.get(number, ""),
            "acoustics": acoustics, "non_speech": bool(cue.get("non_speech")) or is_non_speech(text),
            "base_guards": guards,
        })
    baselines = compute_speaker_baselines(rows)
    for row in rows:
        # the pool's id list grows with the square of the episode length and nobody reads it here
        row["baseline"] = {k: v for k, v in baselines[row["id"]].items() if k != "pool_ids"}
    return episode, rows


def exclusion_paths(value: str | Path | Sequence[str | Path] | None) -> list[str]:
    """``--exclude-clips`` as a plain list of strings: one path, several (repeated flag) or none."""
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [str(value)]
    return [str(item) for item in value]


def _exclusion_entries(data: Any, path: Path) -> list[Mapping[str, Any]]:
    """The clip / cue records of a ``clips.json``, an ``emotion_detect/1`` document or a ``blind_key/1`` key."""
    if isinstance(data, list):
        return data
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: not a clips / emotion_detect / blind_key document")
    if "clips" in data:
        return data["clips"]
    if "cues" in data:
        return data["cues"]
    if "items" in data:
        items = data["items"]
        values = items.values() if isinstance(items, Mapping) else items
        # a blind key keeps the real episode and cue in each item's ``meta``
        return [item.get("meta") or item for item in values]
    raise ValueError(f"{path}: no 'clips', 'cues' or 'items'")


def _exclusion_media(entry: Mapping[str, Any]) -> Path | None:
    """Resolved media of one record; a relative path is looked up next to its episode / source folder."""
    media = (entry.get("source") or {}).get("media") or entry.get("episode")
    if media is None:
        return None
    path = Path(media).expanduser()
    if not path.is_absolute():
        directory = entry.get("episode_dir") or entry.get("source_dir")
        if directory and (candidate := Path(directory).expanduser() / path).exists():
            return candidate.resolve()
    return path.resolve()


def load_exclusions(paths: str | Path | Sequence[str | Path] | None) -> set[tuple[str, int]]:
    """``(resolved media path, cue index)`` pairs to skip, from any number of earlier runs.

    Each file is a Phase 1 style ``clips.json`` (``{"clips": [...]}`` or a raw list), an ``emotion_detect/1``
    document (``cues``) or a ``blind_key/1`` key (``items`` with ``meta``).
    """
    excluded = set()
    for name in exclusion_paths(paths):
        path = Path(name)
        for entry in _exclusion_entries(json.loads(path.read_text(encoding="utf-8")), path):
            media, number = _exclusion_media(entry), entry.get("cue", entry.get("index"))
            if media is None or number is None:
                raise ValueError(f"{path}: a clip has no episode / cue")
            excluded.add((str(media), int(number)))
    return excluded


def select_cues(rows: Sequence[dict[str, Any]], *, excluded: set[tuple[str, int]] | None = None,
                start_cue: int | None = None, max_cues: int | None = None, sample_cues: int | None = None,
                seed: int = 0, cues: Sequence[int] | None = None) -> list[dict[str, Any]]:
    """Choose cues of one episode, in subtitle order.

    ``cues`` is an exact list (used by cold-verify) and overrides everything else. ``sample_cues`` splits the
    eligible cues into N equal runs along the episode and draws one from each; on-screen captions are not eligible,
    as nobody speaks them. ``start_cue`` is a cue index, not a position.
    """
    if cues is not None:
        wanted = {int(c) for c in cues}
        missing = wanted - {row["cue"] for row in rows}
        if missing:
            raise ValueError(f"Cues not found in the episode: {sorted(missing)}")
        return [row for row in rows if row["cue"] in wanted]
    pool = [row for row in rows if (row["episode"], row["cue"]) not in (excluded or set())]
    if sample_cues is not None:
        pool = [row for row in pool if "caption" not in row["base_guards"]]
        count = min(sample_cues, len(pool))
        if not count:
            return []
        rng = random.Random(f"{seed}:{pool[0]['episode']}:{pool[0]['source'].get('start') or 0}")
        return [pool[rng.randrange(k * len(pool) // count, (k + 1) * len(pool) // count)] for k in range(count)]
    if start_cue is not None:
        pool = [row for row in pool if row["cue"] >= start_cue]
    return pool[:max_cues] if max_cues is not None else pool


# ---------------------------------------------------------------------------------------------------------------
# stage 1


class AstEventScanner(EmotionAdapter):
    """AST AudioSet tagger alone (the benchmark's acoustic arm without its arousal / valence model)."""

    max_seconds = 10  # the model's input length; longer targets use their middle, as in the benchmark

    def __init__(self, device: str = "cuda", model_id: str = CachedAcousticAdapter.ast_model_id) -> None:
        super().__init__(ArmSpec("ast_events", model_id, type(self).__name__), device)

    def load(self) -> None:
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self._extractor = AutoFeatureExtractor.from_pretrained(self.spec.model_id)
        self._model = AutoModelForAudioClassification.from_pretrained(self.spec.model_id).to(self.device).eval()

    def predict(self, clip: Mapping[str, Any]) -> ModelOutput:
        """Only ``events``: grouped event probabilities of the clip's target audio."""
        import torch

        audio = load_wav(clip_audio_path(clip, self.spec.audio_mode))
        limit = self.max_seconds * SAMPLE_RATE
        if len(audio) > limit:
            start = (len(audio) - limit) // 2
            audio = audio[start:start + limit]
        inputs = move_inputs(self._extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"), self.device)
        with torch.inference_mode():
            probs = torch.sigmoid(self._model(**inputs).logits.float())[0].cpu().tolist()
        labels = self._model.config.id2label
        return {"events": group_ast_events({str(labels[i]): p for i, p in enumerate(probs)})}


def _snapshot_revision(path: Any) -> str | None:
    """``<rev>`` of a ``.../snapshots/<rev>/...`` path in the Hugging Face cache."""
    parts = Path(str(path or "")).parts
    return next((after for part, after in zip(parts, parts[1:]) if part == "snapshots"), None)


def _cached_revision(model_id: str) -> str | None:
    """The cached snapshot that the default branch of ``model_id`` points to; no network."""
    try:
        from huggingface_hub import try_to_load_from_cache

        found = (try_to_load_from_cache(model_id, name) for name in ("config.json", "config.yaml"))
        return next(filter(None, (_snapshot_revision(path) for path in found if isinstance(path, str))), None)
    except (ImportError, ValueError):  # ValueError: a local path instead of a repository id
        return None


def loaded_revision(adapter: EmotionAdapter) -> str | None:
    """Commit of the weights an adapter has just loaded.

    ``config._commit_hash`` exists only in transformers before 5.27; FunASR keeps the snapshot folder in
    ``model_path``. Otherwise the cache tells: loading by name has just moved its default branch to what was used.
    """
    commit = model_revision(adapter)
    if commit:
        return commit
    for name in ("model", "_model"):
        model = getattr(adapter, name, None)
        for path in (getattr(model, "model_path", None), getattr(model, "name_or_path", None)):
            if isinstance(path, (str, Path)) and (commit := _snapshot_revision(path)):
                return commit
    commit = _snapshot_revision(adapter.spec.model_id) or _cached_revision(adapter.spec.model_id)
    if not commit:
        log.warning("%s: the revision of the loaded weights is unknown", adapter.spec.model_id)
    return commit


def ast_delivery_tags(events: Mapping[str, float], baseline: Mapping[str, Any] | None = None) -> list[str]:
    """Delivery tags heard by AST (same thresholds as the benchmark's acoustic arm)."""
    return list(map_acoustic_emotion(None, None, None, events, baseline)["delivery"])


def build_stage1_prediction(clip: Mapping[str, Any], output: Mapping[str, Any], events: Mapping[str, float], *,
                            min_confidence: float = 0.0, apply_base_guards: bool = False,
                            latency_ms: float = 0.0, ast_delivery: bool = False,
                            non_speech: bool = False) -> dict[str, Any]:
    """emotion2vec's emotion with AST's events as a canonical prediction.

    ``ast_delivery`` also adds the delivery tags AST hears (off by default since Wave 6: AST only feeds the music
    guard and the shortlist). ``non_speech`` (the subtitle only describes a sound) sets the music guard.
    """
    tags = {*(output.get("delivery") or [])}
    if ast_delivery:
        tags |= set(ast_delivery_tags(events, clip.get("baseline")))
    merged = {**output, "events": dict(events), "delivery": [t for t in DELIVERY_TAGS if t in tags]}
    if non_speech:
        merged["nonspeech"] = True
    return finalize_prediction(clip, merged, min_confidence=min_confidence, apply_base_guards=apply_base_guards,
                               latency_ms=latency_ms)


def write_target_wav(audio: sf.SoundFile, start_s: float, end_s: float, out: Path) -> None:
    """Exact target PCM of one cue (zero-padded only below ``MIN_MODEL_SAMPLES``)."""
    start, end = int(round(start_s * RATE)), int(round(end_s * RATE))
    audio.seek(start)
    pcm = audio.read(end - start, dtype="int16")
    if len(pcm) < MIN_MODEL_SAMPLES:
        pcm = np.pad(pcm, (0, MIN_MODEL_SAMPLES - len(pcm)))
    sf.write(out, pcm, RATE, subtype="PCM_16")


# ---------------------------------------------------------------------------------------------------------------
# routing


class ShortlistDecision(NamedTuple):
    shortlisted: bool
    reasons: list[str]
    fusion_reason: str | None  # why the cue stops at stage 1; None when it goes on


def _is_music(prediction: Mapping[str, Any]) -> bool:
    """Music / no speech: there is no voice whose emotion could be judged."""
    return "music" in (prediction.get("guard") or []) or bool(prediction["raw"].get("nonspeech"))


def is_short_cue(start_s: float, end_s: float, min_duration_s: float) -> bool:
    """Shorter than ``min_duration_s`` (0 disables the check; 1 us tolerance avoids float boundary drift)."""
    return min_duration_s > 0 and (end_s - start_s) + 1e-6 < min_duration_s


def should_shortlist(stage1: Mapping[str, Any], baseline: Mapping[str, Any] | None = None, *,
                     apply_base_guards: bool = False, s1_emo_min: float = 0.40, s1_uncertain_min: float = 0.35,
                     ast_event_min: float = 0.25, z_threshold: float = 1.8, non_speech: bool = False,
                     duration_s: float | None = None, min_duration_s: float = 0.0,
                     shortlist_all_eligible: bool = False) -> ShortlistDecision:
    """Does this cue deserve the slow audio + video model?

    A subtitle that only describes a sound (``non_speech``), music / non-speech and a cue shorter than
    ``min_duration_s`` always stop here. With ``apply_base_guards`` any other guarded cue does too, except for
    ``low_confidence``: an unsure first stage is a reason to ask the second one.
    """
    if non_speech:
        return ShortlistDecision(False, [], "non_speech_subtitle")
    if _is_music(stage1):
        return ShortlistDecision(False, [], "stage1_music_guard")
    if duration_s is not None and is_short_cue(0.0, duration_s, min_duration_s):
        return ShortlistDecision(False, [], "short_cue")
    if apply_base_guards and set(stage1.get("guard") or []) - {"low_confidence"}:
        return ShortlistDecision(False, [], "stage1_guard")
    raw = stage1["raw"]
    events = raw.get("events") or {}
    reasons = []
    if raw["core"] != "neutral" and float(stage1["confidence"]) >= s1_emo_min:
        reasons.append("s1_emotion")
    if 1.0 - float(raw["scores"].get("neutral", 1.0)) >= s1_uncertain_min:
        reasons.append("s1_uncertain")
    if any((_finite(events.get(name)) or 0.0) >= ast_event_min for name in PARALINGUISTIC_EVENTS):
        reasons.append("ast_event")
    if any(abs(_finite((baseline or {}).get(name)) or 0.0) >= z_threshold for name in ("z_rms", "z_f0")):
        reasons.append("acoustic_shift")
    if shortlist_all_eligible and not reasons:
        reasons.append("all_eligible")
    return ShortlistDecision(bool(reasons), reasons, None if reasons else "not_shortlisted")


# ---------------------------------------------------------------------------------------------------------------
# keyframes


class KeyframeExtractor:
    """Start / middle / end frames of cues from one media file, through a single open container."""

    def __init__(self, media: str | Path, max_side: int = 336) -> None:
        self.media, self.max_side = str(media), int(max_side)
        self._container: Any = None
        self._stream: Any = None

    def __enter__(self) -> KeyframeExtractor:
        try:
            self._container = av.open(self.media)
            if not self._container.streams.video:
                raise ValueError("no video stream")
            self._stream = self._container.streams.video[0]
            self._stream.thread_type = "AUTO"
        except (FFmpegError, OSError, ValueError) as exc:
            log.warning("%s: no keyframes, video cannot be read (%s)", self.media, exc)
            self.close()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._container is not None:
            self._container.close()
        self._container = self._stream = None

    def _decode(self, targets: Mapping[str, float], seek_s: float, found: dict[str, Any]) -> None:
        """One seek, then decode forward; ``found`` gets the first frame at or after each target time.

        Frames found before a decoding error stay in ``found``.
        """
        # media timestamps are rounded (1 ms in Matroska), so a frame may sit just before its exact time
        pending = [(key, when - 0.001) for key, when in targets.items()]
        previous: tuple[float, Any] | None = None
        self._container.seek(int(seek_s * av.time_base), backward=True)
        for frame in self._container.decode(self._stream):
            stamp = frame.pts if frame.pts is not None else frame.dts
            if stamp is None:
                continue
            now = float(stamp * self._stream.time_base)
            while pending and now >= pending[0][1]:
                if now - pending[0][1] <= FRAME_TOLERANCE_S:
                    found[pending[0][0]] = frame
                pending.pop(0)
            if not pending:
                return
            previous = (now, frame)
        for key, when in pending:  # the video ended first: its last frame still shows the moment
            if previous is not None and when - previous[0] <= FRAME_TOLERANCE_S:
                found[key] = previous[1]

    def extract(self, start_s: float, end_s: float, out_dir: Path, stem: str) -> dict[str, str]:
        """PNG paths by frame name for a window in media time; names whose frame is unavailable are left out."""
        if self._container is None:
            return {}
        targets = {key: start_s + share * (end_s - start_s) for key, share in FRAME_SHARES.items()}
        found: dict[str, Any] = {}
        for seek_s in (targets[FRAME_KEYS[0]], targets[FRAME_KEYS[0]] - 10.0):  # poor indexes overshoot
            missing = {key: when for key, when in targets.items() if key not in found}
            if not missing:
                break
            try:
                self._decode(missing, max(0.0, seek_s), found)
            except (FFmpegError, OSError, ValueError) as exc:
                log.warning("%s at %.2f s: video decoding failed (%s)", self.media, seek_s, exc)
        paths = {}
        for key in FRAME_KEYS:
            if key not in found:
                continue
            image = found[key].to_image()
            image.thumbnail((self.max_side, self.max_side))
            path = out_dir / f"{stem}_{key}.png"
            image.save(path)
            paths[key] = str(path)
        if len(paths) < len(FRAME_KEYS):
            log.warning("%s: only %d of %d keyframes at %.2f-%.2f s", self.media, len(paths), len(FRAME_KEYS),
                        start_s, end_s)
        return paths


# ---------------------------------------------------------------------------------------------------------------
# stage 2


def parse_stage2_mode(mode: str) -> str:
    """Canonical ``--stage2-mode``: ``both`` or one or more distinct ``STAGE2_ARMS`` names, comma separated.

    All named modes run on one loaded model; whitespace around the commas is dropped.
    """
    items = [item.strip() for item in str(mode).split(",")]
    if any(not item for item in items):
        raise ValueError(f"Empty item in stage 2 mode {mode!r}")
    if "both" in items:
        if len(items) > 1:
            raise ValueError(f"'both' cannot be combined with other stage 2 modes: {mode!r}")
        return "both"
    unknown = [item for item in items if item not in STAGE2_ARMS]
    if unknown:
        raise ValueError(f"Unknown stage 2 mode {unknown[0]!r} (known: both, {', '.join(STAGE2_ARMS)})")
    if len(set(items)) != len(items):
        raise ValueError(f"Stage 2 mode named twice: {mode!r}")
    return ",".join(items)


def stage2_modes(mode: str) -> tuple[str, ...]:
    canonical = parse_stage2_mode(mode)
    return ("fastgen", "logit") if canonical == "both" else tuple(canonical.split(","))


def _stage2_mode_arg(value: str) -> str:
    try:
        return parse_stage2_mode(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def needs_frames(mode: str) -> bool:
    """Does any arm need eager keyframes? The cascade extracts its candidates lazily."""
    return any(m not in (*AUDIO_ONLY_MODES, "audio_av_cascade") for m in stage2_modes(mode))


def stage2_spec(mode: str, *, max_image_side: int, with_images: bool = True) -> ArmSpec:
    """The benchmark arm of ``mode`` at this image size; without frames its prompt does not mention images.

    Audio-only arms never get images, whatever ``with_images`` says.
    """
    spec = ARM_REGISTRY[STAGE2_ARMS[mode]]
    if not spec.use_images:
        return spec
    return dataclasses.replace(spec, use_images=with_images,
                               options={**spec.options, "max_image_side": max_image_side})


_AV_KEYFRAME_PREAMBLE = "The images are keyframes of the clip; the speaker may be visible."


def stage2_prompt_sha256(mode: str) -> str | None:
    """Fingerprint all three cascade prompts (plus AV keyframe preamble), leaving legacy hashes unchanged."""
    if mode != "audio_av_cascade":
        return arm_prompt_sha256(ARM_REGISTRY[STAGE2_ARMS[mode]])
    parts = [arm_prompt_sha256(ARM_REGISTRY[STAGE2_ARMS[name]]) or ""
             for name in ("audio_logit_sink", "logit", "av_logit_sink")]
    parts.append(_AV_KEYFRAME_PREAMBLE)
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def model_clip(row: Mapping[str, Any], target: str, frames: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Everything an adapter may see about a cue. No transcript in any language."""
    return {"gid": f"{row['episode_dir']}:{row['cue']}", "cue": row["cue"], "target": target,
            "frames": dict(frames or {}), "baseline": row["baseline"], "base_guards": row["base_guards"]}


# ---------------------------------------------------------------------------------------------------------------
# fusion


def fuse_predictions(stage1: Mapping[str, Any], stage2: Mapping[str, Any] | None, *, show_type: str,
                     min_confidence: float = 0.0, anime_audio_fallback: bool = True,
                     anime_s1_conf_min: float = 0.65) -> tuple[dict[str, Any], str]:
    """``(canonical prediction, fusion_reason)`` of one cue.

    Stage 2 decides the emotion; delivery tags of stage 1 (AST's, with ``--ast-delivery``) are added to it.
    A music / non-speech verdict of either stage silences the cue. Stage 1 stays in charge when stage 2 gave no readable answer, or (anime only) when
    stage 2 hears nothing but emotion2vec is confident of an emotion.
    """
    if stage2 is None and stage1["raw"].get("skipped_stage1"):
        return copy.deepcopy(dict(stage1)), "not_shortlisted"
    base, reason = stage2, "stage2"
    if stage2 is None:
        base, reason = stage1, "not_shortlisted"
    elif stage2["raw"].get("parse_failed") or stage2["raw"]["core"] == "unknown":
        base, reason = stage1, "stage2_parse_fallback"
    elif (anime_audio_fallback and show_type == "anime" and stage2["raw"]["core"] == "neutral"
          and stage2["raw"].get("cascade_action") != "av_anger_vetoed"
          and not stage2["raw"].get("nonspeech") and stage1["raw"]["core"] not in ("neutral", "unknown")
          and float(stage1["confidence"]) >= anime_s1_conf_min):
        base, reason = stage1, "anime_audio_fallback"
    assert base is not None
    raw = copy.deepcopy(dict(base["raw"]))
    heard = [t for t in stage1["raw"].get("delivery") or [] if t in AST_DELIVERY_TAGS]
    tags = {*(raw.get("delivery") or []), *heard}
    raw["delivery"] = [t for t in DELIVERY_TAGS if t in tags]
    guards = set(base.get("guard") or []) - {"low_confidence"}  # apply_guards decides that one again
    if raw.get("nonspeech") or _is_music(stage1):
        guards.add("music")
    # An explicit anger veto already chose neutral with confidence 1-p; don't add a spurious low_confidence guard.
    effective_min_conf = 0.0 if raw.get("cascade_action") == "av_anger_vetoed" else min_confidence
    fused: dict[str, Any] = dict(apply_guards(
        raw["core"], raw.get("intensity"), raw["delivery"], float(base["confidence"]),
        [g for g in GUARD_REASONS if g in guards], effective_min_conf,
        cue=int(base["cue"]), alt=base.get("alt"), scores=raw["scores"]))
    fused["raw"] = {**raw, **fused["raw"]}
    fused["latency_ms"] = round(sum(float(p.get("latency_ms") or 0.0) for p in (stage1, stage2) if p), 3)
    return fused, reason


# ---------------------------------------------------------------------------------------------------------------
# pipeline


def _per_cue_seconds(samples: Sequence[float], *, steady: bool = True) -> float:
    """Typical seconds per call: the median of enough samples, else (or with ``steady=False``) the mean."""
    if not samples:
        return 0.0
    return float(np.median(samples) if steady and len(samples) >= MIN_STEADY_SAMPLES else np.mean(samples))


def _median_ms(samples: Sequence[float]) -> float | None:
    return round(float(np.median(samples)) * 1000, 3) if samples else None


def build_timing(watch: _Stopwatch, modes: Sequence[str], *, episode_load_s: float, total_cues: int, n_cues: int,
                 n_shortlisted: int, stage1_skipped_cues: int = 0) -> dict[str, Any]:
    """Measured totals, per-cue medians and estimates for one episode of ``EXTRAPOLATE_CUES`` cues.

    ``extrapolated_1200_s*`` uses steady per-cue times: scaling the slow first CUDA calls of a short run by 60
    would double the estimate and charge them all to the mode that happens to run first. The same sums from plain
    means, with those calls in, stay next to them as ``raw_extrapolated_1200_s*``. Both include one load of the
    models and the CPU acoustics, which cover all ``total_cues`` subtitles and are scaled from that number.
    """
    per_mode = {mode: watch.get(f"stage2_{mode}_infer") for mode in modes}
    rate = n_shortlisted / n_cues if n_cues else 0.0
    fixed_s = watch.get("stage1_load") + watch.get("stage2_load")
    if total_cues:
        fixed_s += episode_load_s * EXTRAPOLATE_CUES / total_cues

    def estimate(chosen: Sequence[str], steady: bool) -> float:
        if not n_cues:
            return 0.0
        stage1_s = (_per_cue_seconds(watch.samples("stage1_infer"), steady=steady)
                    * (n_cues - stage1_skipped_cues) / n_cues)
        # the raw estimate keeps the time spent opening the videos, which is in no per-cue sample;
        # audio-only modes never need the video, even when an A/V mode of the same run opened it
        frames_s = 0.0
        if any(needs_frames(mode) for mode in chosen):
            frames_s = (_per_cue_seconds(watch.samples("frame_extract_cue")) if steady
                        else watch.get("frame_extract") / max(n_shortlisted, 1))
        elif "audio_av_cascade" in chosen:
            samples = watch.samples("frame_extract_cascade_cue")
            frames_s = (_per_cue_seconds(samples) * len(samples) if steady
                        else watch.get("frame_extract_cascade")) / max(n_shortlisted, 1)
        stage2_s = 0.0
        for mode in chosen:
            if mode == "audio_av_cascade" and steady and watch.samples("cascade_audio_infer"):
                # A median of A+B over all cues would erase B whenever only a minority needs AV.
                av_samples = watch.samples("cascade_av_infer")
                stage2_s += (_per_cue_seconds(watch.samples("cascade_audio_infer"))
                             + _per_cue_seconds(av_samples) * len(av_samples) / max(n_shortlisted, 1))
            else:
                stage2_s += _per_cue_seconds(watch.samples(f"stage2_{mode}_infer"), steady=steady)
        return round(fixed_s + EXTRAPOLATE_CUES * (stage1_s + rate * (frames_s + stage2_s)), 3)

    timing: dict[str, Any] = {
        "episode_load_s": round(episode_load_s, 4),  # CPU acoustics of all cues of all episodes
        "stage1_load_s": round(watch.get("stage1_load"), 4), "stage1_infer_s": round(watch.get("stage1_infer"), 4),
        "frame_extract_s": round(watch.get("frame_extract"), 4), "stage2_load_s": round(watch.get("stage2_load"), 4),
        "stage2_infer_s": round(sum(per_mode.values()), 4),
        **{f"stage2_{mode}_infer_s": round(spent, 4) for mode, spent in per_mode.items()},
        "stage1_median_ms": _median_ms(watch.samples("stage1_infer")),
        "frame_extract_median_ms": _median_ms(watch.samples("frame_extract_cue")),
        **{f"stage2_{mode}_median_ms": _median_ms(watch.samples(f"stage2_{mode}_infer")) for mode in modes},
        "n_cues": n_cues, "n_shortlisted": n_shortlisted, "shortlist_rate": round(rate, 4),
        "stage1_skipped_cues": stage1_skipped_cues,
    }
    if "audio_av_cascade" in modes:
        timing.update(frame_extract_cascade_s=round(watch.get("frame_extract_cascade"), 4),
                      cascade_av_cues=len(watch.samples("frame_extract_cascade_cue")))
    for prefix, steady in (("", True), ("raw_", False)):
        timing[f"{prefix}extrapolated_1200_s"] = estimate(modes, steady)
        timing.update({f"{prefix}extrapolated_1200_s_{mode}": estimate([mode], steady) for mode in modes})
    notes = []
    if n_cues < SMALL_SAMPLE_CUES:
        notes.append(f"Only {n_cues} cues measured ({n_shortlisted} shortlisted): the shortlist rate and the "
                     f"per-cue times are rough. extrapolated_1200_s uses medians (means below "
                     f"{MIN_STEADY_SAMPLES} samples); raw_extrapolated_1200_s also scales the slow first calls.")
    if not n_shortlisted:
        notes.append("No cue was shortlisted: the estimates contain no stage 2 time at all.")
    if notes:
        timing["timing_note"] = " ".join(notes)
    return timing


def _progress(stage: str, done: int, total: int) -> None:
    if done % 100 == 0 or done == total:
        log.info("%s: %d / %d cues", stage, done, total)


class _Stopwatch:
    """Device-synchronised seconds of every call, by name."""

    def __init__(self, device: str, clock: Callable[[], float]) -> None:
        self.device, self.clock = device, clock
        self._samples: dict[str, list[float]] = {}

    def run(self, name: str, function: Callable[..., Any], *args: Any) -> tuple[Any, float]:
        _cuda_sync(self.device)
        started = self.clock()
        value = function(*args)
        _cuda_sync(self.device)
        spent = self.clock() - started
        self._samples.setdefault(name, []).append(spent)
        return value, spent

    def get(self, name: str) -> float:
        return sum(self.samples(name))

    def add(self, name: str, spent: float) -> None:
        """Record a measured duration shared with another timer, without measuring it twice."""
        self._samples.setdefault(name, []).append(spent)

    def samples(self, name: str) -> list[float]:
        return self._samples.get(name, [])


def _scan_cue(row: Mapping[str, Any], audio: sf.SoundFile, target: Path, emotion: EmotionAdapter,
              events: EmotionAdapter | None) -> tuple[dict[str, Any], ModelOutput, ModelOutput]:
    write_target_wav(audio, row["start_s"], row["end_s"], target)
    clip = model_clip(row, str(target))
    return clip, emotion.predict(clip), events.predict(clip) if events is not None else {"events": {}}


def _run_stage1(rows: Sequence[dict[str, Any]], tmp: Path, config: Mapping[str, Any], watch: _Stopwatch
                ) -> tuple[list[str], dict[str, float], dict[str, str]]:
    """Fills ``row['stage1']`` and the shortlist fields; returns target wavs, memory peaks and model revisions."""
    device = watch.device
    enable_determinism(config["seed"])
    _reset_peak(device)
    emotion = make_adapter(STAGE1_ARM, device)
    events = AstEventScanner(device) if config["use_ast"] else None
    loaded = [a for a in (emotion, events) if a is not None]
    targets: list[str] = []
    try:
        def load_all() -> None:
            for adapter in loaded:
                adapter.load()

        watch.run("stage1_load", load_all)
        revisions = {a.spec.model_id: loaded_revision(a) for a in loaded}
        for directory, group in groupby(enumerate(rows), key=lambda item: item[1]["episode_dir"]):
            with sf.SoundFile(Path(directory) / "audio.wav") as audio:
                for number, row in group:
                    short = is_short_cue(row["start_s"], row["end_s"], config["min_duration_s"])
                    non_speech = bool(config.get("non_speech_filter", True) and row.get("non_speech"))
                    if (config.get("early_skip_short", True) and config["apply_base_guards"]
                            and (short or non_speech or row["base_guards"])):
                        targets.append("")
                        guards = [*row["base_guards"], *(["too_short"] if short else []),
                                  *(["music"] if non_speech else [])]
                        row["stage1"] = dict(apply_guards(
                            "neutral", None, [], 0.0, guards, 0.0, cue=row["cue"], scores={}))
                        row["stage1"].update(latency_ms=0.0, raw={
                            "core": "neutral", "intensity": None, "delivery": [], "scores": {}, "events": {},
                            "nonspeech": bool(non_speech), "skipped_stage1": True, "parse_failed": False,
                            "base_guards": list(guards), "raw_output": "skipped_stage1",
                        })
                    else:
                        target = tmp / f"{number:05}.wav"
                        (clip, output, tagged), spent = watch.run("stage1_infer", _scan_cue, row, audio, target,
                                                                  emotion, events)
                        targets.append(str(target))
                        if short:
                            clip = {**clip, "base_guards": [*clip["base_guards"], "too_short"]}
                        row["stage1"] = build_stage1_prediction(
                            clip, output, tagged["events"], min_confidence=config["min_confidence"],
                            apply_base_guards=config["apply_base_guards"], latency_ms=spent * 1000,
                            ast_delivery=config["ast_delivery"], non_speech=non_speech)
                    row["decision"] = should_shortlist(
                        row["stage1"], row["baseline"], apply_base_guards=config["apply_base_guards"],
                        non_speech=non_speech, duration_s=row["end_s"] - row["start_s"],
                        min_duration_s=config["min_duration_s"],
                        shortlist_all_eligible=config.get("shortlist_all_eligible", False),
                        **{k: config[k] for k in ("s1_emo_min", "s1_uncertain_min", "ast_event_min", "z_threshold")})
                    _progress("stage 1", number + 1, len(rows))
        memory = {"stage1_peak_vram_mb": round(_peak_mb(device), 1),
                  "stage1_peak_reserved_mb": round(_peak_reserved_mb(device), 1)}
    finally:
        for adapter in loaded:  # each also collects garbage and empties the CUDA cache
            adapter.close()
    return targets, memory, {k: v for k, v in revisions.items() if v}


def _extract_frames(rows: Sequence[Mapping[str, Any]], tmp: Path, max_side: int, watch: _Stopwatch,
                    numbers: Sequence[int] | None = None
                    ) -> dict[int, dict[str, str]]:
    """Keyframe paths of shortlisted cues by row number; consecutive cues of one episode share a container."""
    frames: dict[int, dict[str, str]] = {}
    by_episode: dict[str, list[int]] = {}
    for number in range(len(rows)) if numbers is None else numbers:
        row = rows[number]
        if row["decision"].shortlisted:
            by_episode.setdefault(row["episode_dir"], []).append(number)
    for ep_numbers in by_episode.values():
        first = rows[ep_numbers[0]]
        offset_s = float(first["source"].get("start") or 0)
        with KeyframeExtractor(first["episode"], max_side) as extractor:
            for number in ep_numbers:
                row = rows[number]
                frames[number], spent = watch.run("frame_extract_cue", extractor.extract, row["start_s"] + offset_s,
                                                  row["end_s"] + offset_s, tmp, f"{number:05}")
                watch.add(f"frame_extract_cue_{number}", spent)
    return frames


def _cascade_candidate(prediction: Mapping[str, Any], config: Mapping[str, Any]) -> str | None:
    """Choose the selective AV question from the finalized audio verdict."""
    raw = prediction["raw"]
    if raw.get("nonspeech") or raw.get("parse_failed"):
        return None
    sad_min = config.get("cascade_sad_audio_min", .20)
    if (prediction["core"] == "neutral" and set(prediction["guard"]) <= {"low_confidence"}
            and sad_min < 1 and float(raw["scores"].get("sad", 0.0)) >= sad_min):
        return "sad"
    if (prediction["core"] == "anger" and not prediction["guard"]
            and config.get("cascade_anger_av_min", .40) > 0):
        return "anger"
    return None


def _cascade_verdict(audio: dict[str, Any], av_prediction: Mapping[str, Any], candidate: str,
                     anger_min: float) -> dict[str, Any]:
    """Keep audio evidence unless a clean AV sadness rescue or an anger veto applies."""
    av_raw = av_prediction["raw"]
    if candidate == "sad":
        if av_prediction["core"] == "sad" and not av_prediction["guard"]:
            result = copy.deepcopy(dict(av_prediction))
            result["raw"].update(cascade_audio_scores=dict(audio["raw"]["scores"]),
                                 cascade_action="av_sad_rescued", cascade_av_mode="logit")
        else:
            result = audio
            result["raw"].update(cascade_action="av_sad_kept_neutral",
                                 cascade_av_sad=float(av_raw["scores"].get("sad", 0.0)))
    else:
        result = audio
        if av_raw.get("nonspeech") or av_raw.get("parse_failed"):
            result["raw"].update(cascade_av_anger=None, cascade_action="av_anger_unverified")
        else:
            p = float(av_raw["scores"].get("anger", 0.0))
            result["raw"].update(cascade_av_anger=p, cascade_action="av_anger_confirmed")
            if p < anger_min:
                raw = result["raw"]
                raw.update(core="neutral", intensity=None, cascade_step1_core="anger",
                           cascade_action="av_anger_vetoed")
                alt = result.get("alt")
                result.update(apply_guards("neutral", None, raw["delivery"], 1 - p, [], 0.0,
                                          cue=result["cue"], alt=alt if alt != "neutral" else None,
                                          scores=raw["scores"]))
                result["raw"] = {**raw, **result["raw"]}
    result["latency_ms"] = round(float(audio["latency_ms"]) + float(av_prediction["latency_ms"]), 3)
    return result


def _run_stage2(rows: Sequence[dict[str, Any]], targets: Sequence[str], frames: dict[int, dict[str, str]],
                config: Mapping[str, Any], watch: _Stopwatch, *, frame_dir: Path | None = None
                ) -> tuple[dict[str, float], dict[str, str]]:
    """Fills ``row['stage2'][mode]`` for shortlisted rows with one loaded model, whatever the mode."""
    device, modes = watch.device, stage2_modes(config["stage2_mode"])
    enable_determinism(config["seed"])
    _reset_peak(device)
    adapter = make_adapter(STAGE2_ARMS["fastgen"], device)
    try:
        watch.run("stage2_load", adapter.load)
        revision = loaded_revision(adapter)
        shortlisted = [number for number, row in enumerate(rows) if row["decision"].shortlisted]
        candidates: dict[int, str] = {}
        cascade_seconds: dict[int, float] = {}

        def predict(number: int, mode: str, shots: Mapping[str, str], timer: str
                    ) -> tuple[dict[str, Any], float]:
            clip = model_clip(rows[number], targets[number], shots)
            adapter.spec = stage2_spec(mode, max_image_side=config["max_image_side"], with_images=bool(shots))
            output, spent = watch.run(timer, adapter.predict, clip)
            return finalize_prediction(
                clip, output, min_confidence=config["min_confidence"],
                apply_base_guards=config["apply_base_guards"], latency_ms=spent * 1000), spent

        for done, number in enumerate(shortlisted, 1):
            row, shots = rows[number], frames.get(number, {})
            step1_audio: tuple[dict[str, Any], float] | None = None
            for mode in modes:
                # an audio-only mode never sees the keyframes an A/V mode of the same run asked for
                mode_shots = shots if mode not in (*AUDIO_ONLY_MODES, "audio_av_cascade") else {}
                timer = f"stage2_{mode}_infer" if mode != "audio_av_cascade" else "cascade_audio_infer"
                if mode in ("audio_logit_sink", "audio_av_cascade") and step1_audio is not None:
                    prediction, spent = copy.deepcopy(step1_audio[0]), step1_audio[1]
                    watch.add(timer, spent)
                else:
                    prediction, spent = predict(number, mode, mode_shots, timer)
                    if mode in ("audio_logit_sink", "audio_av_cascade"):
                        step1_audio = (copy.deepcopy(prediction), spent)
                row["stage2"][mode] = prediction
                if mode == "audio_av_cascade":
                    cascade_seconds[number] = spent
                    prediction["raw"]["cascade_action"] = "audio_only"
                    candidate = _cascade_candidate(prediction, config)
                    if candidate is not None:
                        candidates[number] = candidate
            _progress("stage 2", done, len(shortlisted))

        if candidates:
            eager_s = watch.get("frame_extract")
            eager_cue_s = sum(watch.get(f"frame_extract_cue_{number}") for number in frames)
            eager_eps = len({rows[number]["episode_dir"] for number in frames})
            reused = [number for number in candidates if number in frames]  # {} is a cached failed attempt
            missing = [number for number in candidates if number not in frames]
            if missing:
                tmp = frame_dir if frame_dir is not None else Path(targets[missing[0]]).parent
                extracted, spent = watch.run("frame_extract_cascade", _extract_frames, rows, tmp,
                                             config["max_image_side"], watch, missing)
                frames.update(extracted)
                watch.add("frame_extract", spent)
            # Charge the standalone cascade container-open overhead per qualifying episode, not per cue.
            if reused:
                reused_s = sum(watch.get(f"frame_extract_cue_{number}") for number in reused)
                reused_eps = len({rows[number]["episode_dir"] for number in reused})
                watch.add("frame_extract_cascade",
                          reused_s + max(0.0, eager_s - eager_cue_s) * reused_eps / max(eager_eps, 1))
            for number, candidate in candidates.items():
                watch.add("frame_extract_cascade_cue", watch.get(f"frame_extract_cue_{number}"))
                audio = rows[number]["stage2"]["audio_av_cascade"]
                if not frames[number]:
                    audio["raw"]["cascade_action"] = "av_skipped_no_frames"
                    continue
                mode = "logit" if candidate == "sad" else "av_logit_sink"
                if mode in rows[number]["stage2"]:
                    av_prediction = rows[number]["stage2"][mode]
                    spent = float(av_prediction["latency_ms"]) / 1000.0
                    watch.add("cascade_av_infer", spent)
                else:
                    av_prediction, spent = predict(number, mode, frames[number], "cascade_av_infer")
                cascade_seconds[number] += spent
                rows[number]["stage2"]["audio_av_cascade"] = _cascade_verdict(
                    audio, av_prediction, candidate, config.get("cascade_anger_av_min", .40))
        for spent in cascade_seconds.values():
            watch.add("stage2_audio_av_cascade_infer", spent)
        memory = {"stage2_peak_vram_mb": round(_peak_mb(device), 1),
                  "stage2_peak_reserved_mb": round(_peak_reserved_mb(device), 1)}
    finally:
        adapter.close()
    return memory, {adapter.spec.model_id: revision} if revision else {}


def _cue_record(row: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """One ``cues`` item of the output document."""
    modes, decision = stage2_modes(config["stage2_mode"]), row["decision"]
    variants, reasons = {STAGE1_ARM: row["stage1"]}, {}
    for mode in modes:
        variants[f"hybrid_{mode}"], reason = fuse_predictions(
            row["stage1"], row["stage2"].get(mode), show_type=row["show_type"],
            min_confidence=config["min_confidence"], anime_audio_fallback=config["anime_audio_fallback"],
            anime_s1_conf_min=config["anime_s1_conf_min"])
        reasons[f"hybrid_{mode}"] = decision.fusion_reason or reason
    primary = f"hybrid_{modes[0]}"
    # the Wave 4 keys are always there; a newer mode adds its own ``stage2_<mode>`` key
    stage2 = {f"stage2_{mode}": row["stage2"].get(mode) for mode in ("fastgen", "logit", *modes)}
    copied = ("episode_dir", "episode", "show", "show_type", "source", "duration_s", "cue")
    return {
        **{key: row[key] for key in copied}, "speaker": row.get("speaker"),
        **{key: row[key] for key in ("start_s", "end_s", "text", "ru_text", "acoustics", "baseline",
                                     "base_guards")},
        "shortlisted": decision.shortlisted, "shortlist_reasons": decision.reasons, "stage1": row["stage1"],
        "n_frames": row["n_frames"],  # keyframes given to stage 2; null when it did not run
        **stage2,
        "variants": variants, "primary_variant": primary, "prediction": variants[primary],
        "fusion_reason": reasons[primary], "fusion_reasons": reasons,
    }


def _package_versions(revisions: Mapping[str, str]) -> dict[str, str]:
    versions = _versions()
    for package in ("av", "pillow", "praat-parselmouth", "bitsandbytes"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return {**versions, **{f"model:{name}": commit for name, commit in sorted(revisions.items())}}


def detect(requests: Sequence[Mapping[str, Any]], config: Mapping[str, Any], *, device: str = "cuda",
           clock: Callable[[], float] = time.perf_counter) -> dict[str, Any]:
    """Run both stages over the requested episodes and return the ``emotion_detect/1`` document.

    A request is ``{"episode_dir", "show"?, "show_type"?, "cues"?}``; ``cues`` is an exact list of cue indexes.
    """
    began = clock()
    watch = _Stopwatch(device, clock)
    exclude_clips = exclusion_paths(config.get("exclude_clips"))
    max_second = config.get("max_second_speaker_s")
    if max_second is not None and (not math.isfinite(float(max_second)) or float(max_second) <= 0):
        raise ValueError(f"max_second_speaker_s must be finite and > 0, got {max_second!r}")
    # Plain strings, canonical mode and explicit defaults in the saved document for cold-verify parity.
    config = {
        "early_skip_short": True, "shortlist_all_eligible": False, "max_second_speaker_s": None,
        "cascade_sad_audio_min": .20, "cascade_anger_av_min": .40,
        **config, "exclude_clips": exclude_clips, "stage2_mode": parse_stage2_mode(config["stage2_mode"]),
    }
    excluded = load_exclusions(exclude_clips)
    episodes: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for request in requests:
        episode, all_rows = load_episode(request["episode_dir"], show=request.get("show"),
                                         show_type=request.get("show_type") or "auto",
                                         max_second_speaker_s=config.get("max_second_speaker_s"))
        if any(episode["episode_dir"] == other["episode_dir"] for other in episodes):
            raise ValueError(f"Episode given twice: {episode['episode_dir']}")
        chosen = select_cues(all_rows, excluded=excluded, cues=request.get("cues"), seed=config["seed"],
                             **{k: config[k] for k in ("start_cue", "max_cues", "sample_cues")})
        episode["selected_cues"] = len(chosen)
        log.info("%s: %d of %d cues selected (%s, %s)", Path(episode["episode_dir"]).name, len(chosen),
                 episode["total_cues"], episode["show"], episode["show_type"])
        episodes.append(episode)
        rows.extend({**row, "stage2": {}} for row in chosen)
    episode_load_s = clock() - began

    memory: dict[str, Any] = {"device": device, "stage1_peak_vram_mb": 0.0, "stage2_peak_vram_mb": 0.0}
    revisions: dict[str, str] = {}
    frames: dict[int, dict[str, str]] = {}
    if rows:
        with tempfile.TemporaryDirectory(prefix="emo_detect_") as folder:
            targets, peaks, found = _run_stage1(rows, Path(folder), config, watch)
            memory.update(peaks)
            revisions.update(found)
            if any(row["decision"].shortlisted for row in rows):
                if needs_frames(config["stage2_mode"]):
                    frames, _ = watch.run("frame_extract", _extract_frames, rows, Path(folder),
                                          config["max_image_side"], watch)
                peaks, found = _run_stage2(rows, targets, frames, config, watch, frame_dir=Path(folder))
                memory.update(peaks)
                revisions.update(found)
    modes = stage2_modes(config["stage2_mode"])
    lazy_cascade = "audio_av_cascade" in modes and not needs_frames(config["stage2_mode"])
    for number, row in enumerate(rows):
        if lazy_cascade:
            # None = AV never attempted for this cue; 0 = attempted and failed; 1..3 = keyframes extracted.
            row["n_frames"] = len(frames[number]) if number in frames else None
        else:
            row["n_frames"] = len(frames.get(number, {})) if row["decision"].shortlisted else None
    for episode in episodes:
        mine = [i for i, row in enumerate(rows) if row["episode_dir"] == episode["episode_dir"]]
        episode["shortlisted_cues"] = sum(rows[i]["decision"].shortlisted for i in mine)
        episode["cues_with_missing_frames"] = sum(len(frames[i]) < len(FRAME_KEYS) for i in mine if i in frames)

    n_cues = len(rows)
    timing = build_timing(watch, modes, episode_load_s=episode_load_s, n_cues=n_cues,
                          n_shortlisted=sum(row["decision"].shortlisted for row in rows),
                          stage1_skipped_cues=sum(bool(row["stage1"]["raw"].get("skipped_stage1")) for row in rows),
                          total_cues=sum(episode["total_cues"] for episode in episodes))
    document = {
        "schema": SCHEMA, "stage2_mode": config["stage2_mode"], "episodes": episodes,
        "config": {**config, "device": device, "models": {
            "emotion2vec": ARM_REGISTRY[STAGE1_ARM].model_id,
            "ast": CachedAcousticAdapter.ast_model_id if config["use_ast"] else None,
            "stage2": ARM_REGISTRY[STAGE2_ARMS["fastgen"]].model_id},
            "prompt_sha256": {mode: stage2_prompt_sha256(mode) for mode in modes}},
        "timing": timing, "memory": memory, "versions": _package_versions(revisions),
        "cues": [_cue_record(row, config) for row in rows],
    }
    timing["total_s"] = round(clock() - began, 4)
    return document


# ---------------------------------------------------------------------------------------------------------------
# cold verify


def _json_safe(value: Any) -> Any:
    """NaN / infinity become null: one odd measurement must not lose a finished run."""
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: str | Path, data: Any, *, episode_dirs: Sequence[str | Path] = ()) -> None:
    """Atomic JSON file; raises ValueError for a path ``check_output_path`` refuses."""
    write_text_atomic(check_output_path(path, episode_dirs), json.dumps(
        _json_safe(data), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def compare_documents(saved: Mapping[str, Any], fresh: Mapping[str, Any], tolerance: float = 0.0) -> dict[str, Any]:
    """Every variant of every cue, saved vs fresh; also routing, device, package versions and input files.

    Stage 2's own answers are compared as well: a fallback to stage 1 would hide their drift from the variants.
    """

    def variants(doc: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        return {f"{cue['episode_dir']}:{cue['cue']}#{name}": prediction
                for cue in doc["cues"] for name, prediction in cue["variants"].items()}

    def stage2(doc: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        return {f"{cue['episode_dir']}:{cue['cue']}#{key}": value for cue in doc["cues"]
                for key, value in cue.items() if key.startswith("stage2_") and value is not None}

    def per_cue(doc: Mapping[str, Any], key: str) -> list[Any]:
        return [cue.get(key) for cue in doc["cues"]]

    def routing(doc: Mapping[str, Any]) -> list[tuple[Any, ...]]:
        return [(cue["episode_dir"], cue["cue"], cue["shortlisted"], cue["shortlist_reasons"],
                 cue["primary_variant"], cue["fusion_reason"]) for cue in doc["cues"]]

    def inputs(doc: Mapping[str, Any]) -> list[tuple[Any, ...]]:
        return [(e["episode_dir"], e["media"], e["show_type"], e["subs_sha256"], e["audio_sha256"])
                for e in doc["episodes"]]

    def cascade_evidence(predictions: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        return {gid: {key: value for key, value in prediction["raw"].items() if key.startswith("cascade_")}
                for gid, prediction in predictions.items() if any(
                    key.startswith("cascade_") for key in prediction["raw"])}

    def evidence_matches(before: Any, after: Any) -> bool:
        if isinstance(before, Mapping) and isinstance(after, Mapping):
            return before.keys() == after.keys() and all(
                evidence_matches(value, after[key]) for key, value in before.items())
        if isinstance(before, float) and isinstance(after, (int, float)):
            return abs(before - after) <= tolerance
        return bool(before == after)

    rates = ("exact_label_match_rate", "exact_final_match_rate", "exact_discrete_match_rate")

    def matches(result: Mapping[str, Any]) -> bool:
        delta = result["max_score_delta"]
        return bool(all(result[rate] == 1.0 for rate in rates) and delta is not None and delta <= tolerance
                    and (tolerance > 0 or not result["mismatched_gids"]))

    before, after = variants(saved), variants(fresh)
    report = compare_runs([before, after])
    raw_before, raw_after = stage2(saved), stage2(fresh)
    raw_report = compare_runs([raw_before, raw_after])
    saved_prompts = saved.get("config", {}).get("prompt_sha256")
    fresh_prompts = fresh.get("config", {}).get("prompt_sha256")
    prompt_match = True if saved_prompts is None else (saved_prompts == fresh_prompts)
    report.update({
        "tolerance": tolerance, "n_cues": len(saved["cues"]), "n_variants": len(before),
        "variants_match": set(before) == set(after), "routing_match": routing(saved) == routing(fresh),
        "fusion_reasons_match": per_cue(saved, "fusion_reasons") == per_cue(fresh, "fusion_reasons"),
        "n_frames_match": per_cue(saved, "n_frames") == per_cue(fresh, "n_frames"),
        "n_stage2": len(raw_before), "stage2_max_score_delta": raw_report["max_score_delta"],
        "stage2_mismatched_gids": raw_report["mismatched_gids"],
        "stage2_match": set(raw_before) == set(raw_after) and (not raw_before or matches(raw_report)),
        "inputs_match": inputs(saved) == inputs(fresh),
        "device_match": saved["memory"]["device"] == fresh["memory"]["device"],
        "versions_match": saved["versions"] == fresh["versions"],
        "prompt_match": prompt_match,
        "cascade_match": evidence_matches(cascade_evidence({**before, **raw_before}),
                                          cascade_evidence({**after, **raw_after})),
    })
    report["passed"] = bool(
        before and matches(report)
        and all(report[key] for key in ("variants_match", "routing_match", "fusion_reasons_match", "n_frames_match",
                                        "stage2_match", "inputs_match", "device_match", "versions_match",
                                        "prompt_match", "cascade_match")))
    return report


def _verify_command(saved: Mapping[str, Any], requests: Path, out: Path) -> list[str]:
    """CLI of a fresh run with the saved settings; the exact cues travel in the ``requests`` file."""
    config = saved["config"]
    command = [sys.executable, "-m", "research.detect_emotions", "--episodes-json", str(requests), "--out", str(out),
               "--stage2-mode", saved["stage2_mode"], "--device", str(saved["memory"]["device"])]
    # documents from before Wave 6 have no Wave 6 keys: these values reproduce how they were made
    config = {"min_duration_s": 0.0, "use_ast": True, "ast_delivery": True, "non_speech_filter": False,
              "early_skip_short": False, "shortlist_all_eligible": False,
              "cascade_sad_audio_min": .20, "cascade_anger_av_min": .40, **config}
    for key in ("seed", "min_confidence", "s1_emo_min", "s1_uncertain_min", "ast_event_min", "z_threshold",
                "max_image_side", "anime_s1_conf_min", "min_duration_s",
                "cascade_sad_audio_min", "cascade_anger_av_min"):
        command += [f"--{key.replace('_', '-')}", str(config[key])]
    command.append("--apply-base-guards" if config["apply_base_guards"] else "--no-apply-base-guards")
    command.append("--anime-audio-fallback" if config["anime_audio_fallback"] else "--no-anime-audio-fallback")
    command.append("--use-ast" if config["use_ast"] else "--no-ast")
    command.append("--ast-delivery" if config["ast_delivery"] else "--no-ast-delivery")
    command.append("--non-speech-filter" if config["non_speech_filter"] else "--no-non-speech-filter")
    for key in ("early_skip_short", "shortlist_all_eligible"):
        flag = key.replace("_", "-")
        command.append(f"--{flag}" if config[key] else f"--no-{flag}")
    if config.get("max_second_speaker_s") is not None:
        command += ["--max-second-speaker-s", str(config["max_second_speaker_s"])]
    return command


def cold_verify(saved_path: str | Path, *, report_path: str | Path, tolerance: float = 0.0,
                runner: Callable[[Sequence[str], Mapping[str, str]], int] = _default_subprocess) -> dict[str, Any]:
    """Repeat a saved run in a fresh Python process, compare every variant and write the report."""
    saved = json.loads(Path(saved_path).read_text(encoding="utf-8"))
    if saved.get("schema") != SCHEMA:
        raise ValueError(f"{saved_path}: not an {SCHEMA} document")
    if not saved["cues"]:
        raise ValueError(f"{saved_path}: no cues to verify")
    episode_dirs = [episode["episode_dir"] for episode in saved["episodes"]]
    check_output_path(report_path, episode_dirs)  # before the slow run, not after it
    seed = str(saved["config"]["seed"])
    with tempfile.TemporaryDirectory(prefix="emo_detect_cold_") as folder:
        requests, out = Path(folder) / "episodes.json", Path(folder) / "fresh.json"
        write_json(requests, [
            {**{key: episode[key] for key in ("episode_dir", "show", "show_type")},
             "cues": [cue["cue"] for cue in saved["cues"] if cue["episode_dir"] == episode["episode_dir"]]}
            for episode in saved["episodes"]])
        env = {**os.environ, "PYTHONHASHSEED": seed, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
        code = runner(_verify_command(saved, requests, out), env)
        if code != 0:
            raise RuntimeError(f"cold-verify subprocess failed with exit code {code}")
        fresh = json.loads(out.read_text(encoding="utf-8"))
    report = {"saved": str(saved_path), **compare_documents(saved, fresh, tolerance), "fresh_timing": fresh["timing"]}
    write_json(report_path, report, episode_dirs=episode_dirs)
    return report


# ---------------------------------------------------------------------------------------------------------------
# CLI


def load_requests(episodes: Sequence[str], episodes_json: str | None, *, show: str | None = None,
                  show_type: str = "auto") -> list[dict[str, Any]]:
    """Episodes from ``--episode`` and ``--episodes-json`` (paths, or objects with ``episode_dir``)."""
    items: list[Any] = list(episodes)
    if episodes_json:
        data = json.loads(Path(episodes_json).read_text(encoding="utf-8"))
        items += data["episodes"] if isinstance(data, Mapping) else data
    requests = []
    for item in items:
        item = {"episode_dir": item} if isinstance(item, str) else dict(item)
        item["show"] = show or item.get("show")
        item["show_type"] = show_type if show_type != "auto" else item.get("show_type") or "auto"
        if item["show_type"] not in ("auto", *SHOW_TYPES):
            raise ValueError(f"Unknown show type {item['show_type']!r}")
        requests.append(item)
    return requests


PROTECTED_PACK_FILES = ("blind_pack.json", "key.json", "ratings.json", "results_decoded.json", "results_decoded.md")
PACK_DIR_MARKERS = ("blind_pack.json", "ratings.json", "results_decoded.json", "results_decoded.md")


def check_output_path(path: str | Path, episode_dirs: Sequence[str | Path],
                      protected_inputs: Sequence[str | Path] = ()) -> Path:
    """Refuse to write under an ``STT_*`` folder, an episode folder, a blind-pack folder, or an input file.

    Any folder above the output that holds one of ``EPISODE_FILES`` counts as an episode folder, whatever its name.
    """
    path = Path(path).expanduser()
    resolved = path.resolve()
    # the path as written too: an STT_* folder may be a link to storage with another name
    if any(part.upper().startswith("STT_") for where in (resolved, Path(os.path.abspath(path)))
           for part in where.parent.parts):
        raise ValueError(f"Refusing to write into a production STT_* folder: {resolved}")
    if resolved.name in PROTECTED_PACK_FILES:
        raise ValueError(f"Refusing to overwrite blind-listening file: {resolved}")
    for inp in protected_inputs:
        if resolved == Path(inp).expanduser().resolve():
            raise ValueError(f"Refusing to overwrite input file: {resolved}")
    for directory in episode_dirs:
        episode = Path(directory).expanduser().resolve()
        if resolved.is_relative_to(episode) or episode.is_relative_to(resolved):
            raise ValueError(f"Refusing to write into an episode folder: {resolved}")
    for folder in (resolved, *resolved.parents):
        marker = next((name for name in EPISODE_FILES if (folder / name).exists()), None)
        if marker:
            raise ValueError(f"Refusing to write into an episode folder: {resolved} ({folder} has {marker})")
        pack_marker = next((name for name in PACK_DIR_MARKERS if (folder / name).exists()), None)
        if pack_marker:
            raise ValueError(
                f"Refusing to write into a blind-listening pack folder: {resolved} ({folder} has {pack_marker})"
            )
    return resolved


def check_packages() -> None:
    """The CPU acoustics need Praat; say so before anything slow starts."""
    if importlib.util.find_spec("parselmouth") is None:
        raise RuntimeError(f"praat-parselmouth is missing in {sys.prefix}; install it with "
                           f"`uv pip install --python {sys.executable} praat-parselmouth==0.4.7`")


def _positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and > 0")
    return number


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _share(value: str) -> float:
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("must be within 0..1")
    return number


CONFIG_KEYS = ("stage2_mode", "seed", "min_confidence", "apply_base_guards", "s1_emo_min", "s1_uncertain_min",
               "ast_event_min", "z_threshold", "max_image_side", "anime_audio_fallback", "anime_s1_conf_min",
               "start_cue", "max_cues", "sample_cues", "exclude_clips", "min_duration_s", "use_ast", "ast_delivery",
               "non_speech_filter", "early_skip_short", "shortlist_all_eligible", "max_second_speaker_s",
               "cascade_sad_audio_min", "cascade_anger_av_min")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--episode", action="append", default=[], metavar="DIR", help="episode folder; repeatable")
    parser.add_argument("--episodes-json", metavar="FILE",
                        help='JSON list of folders or {"episode_dir", "show"?, "show_type"?, "cues"?} objects')
    parser.add_argument("--out", metavar="FILE", help="result JSON (never inside an episode or STT_* folder)")
    parser.add_argument("--show", help="show name (default: from the file name)")
    parser.add_argument("--show-type", choices=("auto", *SHOW_TYPES), default="auto")
    parser.add_argument("--exclude-clips", action="append", default=[], metavar="FILE",
                        help="skip cues already in this clips.json / emotion_detect/1 / blind_key/1 file; "
                             "repeatable")
    parser.add_argument("--start-cue", type=int, metavar="N", help="first cue index")
    parser.add_argument("--max-cues", type=_positive, metavar="N", help="at most N cues per episode")
    parser.add_argument("--sample-cues", type=_positive, metavar="N",
                        help="N cues per episode, spread over its whole length")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage2-mode", type=_stage2_mode_arg, default="logit", metavar="MODE[,MODE...]",
                        help=f"one of {', '.join(STAGE2_MODES)}, or several distinct modes with commas "
                             "(one loaded model); audio_logit / audio_logit_sink never see the video")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--min-confidence", type=_share, default=0.50)
    parser.add_argument("--min-duration-s", type=float, default=1.5, metavar="S",
                        help="shorter cues never reach stage 2 and stay neutral when base guards are on (0 disables)")
    parser.add_argument("--non-speech-filter", action=argparse.BooleanOptionalAction, default=True,
                        help="silence pure sound-description subtitles like [MEOWS] (off only for Wave 5 replay)")
    parser.add_argument("--early-skip-short", action=argparse.BooleanOptionalAction, default=True,
                        help="skip stage 1 inference for short / non-speech / base-guarded cues when guards are on")
    parser.add_argument("--shortlist-all-eligible", action=argparse.BooleanOptionalAction, default=False,
                        help="send every cue that passes the hard gates to stage 2")
    parser.add_argument("--max-second-speaker-s", type=_positive_float, default=None, metavar="S",
                        help="add the overlap guard when the second speaker occupies at least S seconds")
    parser.add_argument("--use-ast", "--ast", dest="use_ast", action=argparse.BooleanOptionalAction, default=True,
                        help="AudioSet tagger for the music guard and the shortlist; --no-ast never loads it")
    parser.add_argument("--ast-delivery", action=argparse.BooleanOptionalAction, default=False,
                        help="also add the delivery tags AST hears (whisper / shout / laugh / voice_break / breath)")
    parser.add_argument("--apply-base-guards", action=argparse.BooleanOptionalAction, default=True,
                        help="silence overlap / noise / too short / caption cues and never shortlist them "
                             "(music / non-speech is always silenced)")
    parser.add_argument("--s1-emo-min", type=_share, default=0.40)
    parser.add_argument("--s1-uncertain-min", type=_share, default=0.35)
    parser.add_argument("--ast-event-min", type=_share, default=0.25)
    parser.add_argument("--cascade-sad-audio-min", type=_share, default=.20,
                        help="minimum audio sadness score for AV rescue (1 disables)")
    parser.add_argument("--cascade-anger-av-min", type=_share, default=.40,
                        help="minimum AV anger score to keep audio anger (0 disables the check)")
    parser.add_argument("--z-threshold", type=float, default=1.8)
    parser.add_argument("--max-image-side", type=_positive, default=336)
    parser.add_argument("--anime-audio-fallback", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--anime-s1-conf-min", type=_share, default=0.65)
    parser.add_argument("--cold-verify", metavar="FILE",
                        help="repeat this saved run in a fresh process and compare; writes <out>.cold_verify.json")
    parser.add_argument("--cold-tolerance", type=float, default=0.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.cold_verify:
        base = Path(args.out or args.cold_verify)
        try:
            episodes = json.loads(Path(args.cold_verify).read_text(encoding="utf-8")).get("episodes", [])
            report_path = check_output_path(base.with_name(f"{base.stem}.cold_verify.json"),
                                            [episode["episode_dir"] for episode in episodes])
            report = cold_verify(args.cold_verify, report_path=report_path, tolerance=args.cold_tolerance)
        except (OSError, RuntimeError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(json.dumps({k: report[k] for k in ("passed", "n_cues", "exact_discrete_match_rate", "max_score_delta")}
                         | {"report": str(report_path)}, ensure_ascii=False))
        return 0 if report["passed"] else 1
    if not args.out or not (args.episode or args.episodes_json):
        parser.error("give --out and --episode / --episodes-json, or --cold-verify")
    if args.sample_cues is not None and (args.start_cue is not None or args.max_cues is not None):
        parser.error("--sample-cues cannot be combined with --start-cue / --max-cues")
    try:
        requests = load_requests(args.episode, args.episodes_json, show=args.show, show_type=args.show_type)
        protected = [*args.exclude_clips, *([args.episodes_json] if args.episodes_json else [])]
        out = check_output_path(args.out, [request["episode_dir"] for request in requests],
                                protected_inputs=protected)
        check_packages()
        device = resolve_device(args.device, allow_cpu_fallback=args.allow_cpu_fallback)
    except (OSError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    document = detect(requests, {key: getattr(args, key) for key in CONFIG_KEYS}, device=device)
    write_json(out, document, episode_dirs=[request["episode_dir"] for request in requests])
    timing, memory = document["timing"], document["memory"]
    keys = ["n_cues", "n_shortlisted", "shortlist_rate", "total_s", "extrapolated_1200_s"]
    modes = stage2_modes(args.stage2_mode)
    if len(modes) > 1:
        keys += [f"extrapolated_1200_s_{mode}" for mode in modes]
    print(json.dumps({"out": str(out), **{k: timing[k] for k in keys},
                      **{k: memory[k] for k in ("stage1_peak_vram_mb", "stage2_peak_vram_mb")}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
