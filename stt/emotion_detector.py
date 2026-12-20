"""Three-stage emotion detector of one prepared episode folder (Wave 9/10 profile ``wave10-v1``); runs in emo_det_env.

* Stage 1 (every cue): CPU acoustics and speaker baselines; cues shorter than ``min_duration_s``, sound-description
  subtitles and base-guarded cues stop here as neutral. The rest go through emotion2vec+ base and AST; a shortlist
  (Wave 9/10 thresholds) picks the cues worth the large model.
* Stage 2A (shortlisted cues): Qwen2.5-Omni-7B ``audio_logit_sink``. With ``sad_rescue`` a neutral audio verdict
  with ``P(sad) >= sad_rescue_min`` gets keyframes and one ``av_logit`` pass; a clean A/V ``sad`` replaces it. No
  video or no frames keeps the audio verdict (``av_sad_no_video``). There is no A/V anger veto. The model is unloaded
  before stage 2B.
* Stage 2B (only with ``pclm_anger_verifier`` and at least one unguarded anger): Qwen2-Audio PCLM DPO ``vp_sink``
  hears each anger claim; anger stays only when it answers anger or fear (``pclm_confirmed``), otherwise the cue
  becomes neutral (``pclm_rejected``).

Clock: ``subs.en.json`` times are on the clock of the original media; ``audio.wav`` starts at ``source.json["start"]``.
Audio is cut at ``cue time - start``, keyframes at the cue time itself. ``start_ms`` / ``end_ms`` of the output are
the original subtitle times. Never imports ``research``.
"""

from __future__ import annotations

import copy
import functools
import json
import logging
import math
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import soundfile as sf

from stt import emotions as api
from stt.emotion_models import (
    AST_MODEL, EMOTION2VEC_MODEL, FRAME_KEYS, FROZEN_PROMPT_SHA256, QWEN2_AUDIO_DPO_MODEL, QWEN_OMNI_MODEL,
    SAMPLE_RATE, _finite, ast_delivery_tags, default_model_factory, enable_determinism, finalize_prediction,
    unload_model,
)
from stt.emotion_taxonomy import (
    DELIVERY_TAGS, GUARD_REASONS, apply_guards, compute_speaker_baselines, detect_base_guards,
    extract_cue_acoustics, map_core_to_tts_mood,
)
from stt.show_events import is_non_speech

log = logging.getLogger(__name__)

RATE = SAMPLE_RATE
MIN_MODEL_SAMPLES = RATE // 10  # model front-ends cannot frame less than 25 ms; shorter targets are zero-padded
FRAME_TOLERANCE_S = 0.5
FRAME_SHARES = dict(zip(FRAME_KEYS, (0.25, 0.50, 0.75)))
PARALINGUISTIC_EVENTS = ("laugh", "cry", "whisper", "shout", "sigh", "gasp")
AST_DELIVERY_TAGS = ("whisper", "shout", "voice_break", "laugh", "breath")
PCLM_KEEP_CORES = ("anger", "fear")
DEBUG_SCHEMA = "stt-emotions-debug-v1"

ModelFactory = Callable[[str, str], Any]
Progress = Callable[[str, int, int], None]


# ---------------------------------------------------------------------------------------------------------------
# episode


def _text(cue: Mapping[str, Any]) -> str:
    value = cue.get("text", [])
    return " ".join(str(x) for x in value) if isinstance(value, list) else str(value or "")


def cue_window(cue: Mapping[str, Any], offset_s: float, duration_s: float) -> tuple[float, float] | None:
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


def cue_ms(cue: Mapping[str, Any]) -> tuple[int, int]:
    """Original subtitle times in ms (``start``/``end`` are ms, ``start_s``/``end_s`` seconds); 0 when unreadable."""
    for start_key, end_key, scale in (("start", "end", 1.0), ("start_s", "end_s", 1000.0)):
        if start_key in cue and end_key in cue:
            try:
                start, end = float(cue[start_key]) * scale, float(cue[end_key]) * scale
            except (TypeError, ValueError):
                return 0, 0
            if math.isfinite(start) and math.isfinite(end):
                return int(round(start)), int(round(end))
            return 0, 0
    return 0, 0


def load_turns(path: Path | None) -> list[dict[str, Any]] | None:
    """Audio-clock diarization turns, or None when there is no valid file."""
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        turns = data["turns"] if isinstance(data, Mapping) else data
        if not isinstance(turns, list) or not turns:
            raise ValueError("expected a non-empty list of turns")
        clean = []
        for turn in turns:
            start, end, speaker = float(turn["start"]), float(turn["end"]), turn["speaker"]
            if not (math.isfinite(start) and math.isfinite(end) and end > start and isinstance(speaker, str)
                    and speaker):
                raise ValueError("invalid turn")
            clean.append({"start": start, "end": end, "speaker": speaker})
        return clean
    except (OSError, KeyError, TypeError, ValueError) as exc:
        log.warning("%s: cannot read diarization turns (%s)", path, exc)
        return None


def _union_length(intervals: Sequence[tuple[float, float]]) -> float:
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
                           end_s: float) -> float | None:
    """Second-largest per-speaker overlap with the cue in seconds (0 with one speaker), None without turns."""
    if not turns:
        return None
    by_speaker: dict[str, list[tuple[float, float]]] = {}
    for turn in turns:
        lo, hi = max(start_s, float(turn["start"])), min(end_s, float(turn["end"]))
        if hi > lo:
            by_speaker.setdefault(str(turn["speaker"]), []).append((lo, hi))
    ranked = sorted((_union_length(spans) for spans in by_speaker.values()), reverse=True)
    return round(ranked[1], 4) if len(ranked) > 1 else 0.0


def load_rows(directory: Path, subtitles: Sequence[Mapping[str, Any]], offset_s: float,
              turns: Sequence[Mapping[str, Any]] | None) -> tuple[list[dict[str, Any]], float]:
    """One row per cue (``window`` None when the cue is outside ``audio.wav``), with acoustics and baselines."""
    audio = directory / "audio.wav"
    info = sf.info(audio)
    if info.samplerate != RATE or info.channels != 1:
        raise ValueError(f"Expected 16 kHz mono audio: {audio}")
    samples, _ = sf.read(audio, dtype="float64")
    duration_s = float(len(samples) / RATE)
    rows: list[dict[str, Any]] = []
    measured: list[dict[str, Any]] = []
    seen: set[int] = set()
    for position, cue in enumerate(subtitles):
        number = int(cue.get("index", position))
        if number in seen:
            raise ValueError(f"{directory / 'subs.en.json'}: duplicate cue index {number}")
        seen.add(number)
        start_ms, end_ms = cue_ms(cue)
        text = _text(cue)
        row: dict[str, Any] = {
            "id": str(number), "cue": number, "speaker": cue.get("speaker") or None, "start_ms": start_ms,
            "end_ms": end_ms, "window": None, "non_speech": bool(cue.get("non_speech")) or is_non_speech(text),
            "acoustics": {}, "base_guards": [], "baseline": {},
        }
        window = cue_window(cue, offset_s, duration_s)
        if window is None:
            log.warning("%s: cue %d has no valid window in audio.wav", directory.name, number)
        else:
            row["window"] = window
            row["start_s"], row["end_s"] = window
            acoustics = extract_cue_acoustics(samples, *window)
            acoustics["second_speaker_s"] = second_speaker_overlap(turns, *window)
            row["acoustics"] = acoustics
            row["base_guards"] = detect_base_guards(cue, acoustics["snr_db"], acoustics["speech_s"])
            measured.append({**cue, "id": row["id"], "acoustics": acoustics})
        rows.append(row)
    # same input as the research pipeline: the subtitle cue itself plus its id and acoustics
    baselines = compute_speaker_baselines(measured)
    for row in rows:
        if row["window"] is not None:
            row["baseline"] = {k: v for k, v in baselines[row["id"]].items() if k != "pool_ids"}
    return rows, duration_s


# ---------------------------------------------------------------------------------------------------------------
# routing and fusion (Wave 9/10 rules of research.detect_emotions)


class ShortlistDecision(NamedTuple):
    shortlisted: bool
    reasons: list[str]
    fusion_reason: str | None


def is_short_cue(start_s: float, end_s: float, min_duration_s: float) -> bool:
    return min_duration_s > 0 and (end_s - start_s) + 1e-6 < min_duration_s


def _is_music(prediction: Mapping[str, Any]) -> bool:
    return "music" in (prediction.get("guard") or []) or bool(prediction["raw"].get("nonspeech"))


def should_shortlist(stage1: Mapping[str, Any], baseline: Mapping[str, Any] | None, settings: Mapping[str, Any], *,
                     non_speech: bool, duration_s: float) -> ShortlistDecision:
    if non_speech:
        return ShortlistDecision(False, [], "non_speech_subtitle")
    if _is_music(stage1):
        return ShortlistDecision(False, [], "stage1_music_guard")
    if is_short_cue(0.0, duration_s, float(settings["min_duration_s"])):
        return ShortlistDecision(False, [], "short_cue")
    if settings["apply_base_guards"] and set(stage1.get("guard") or []) - {"low_confidence"}:
        return ShortlistDecision(False, [], "stage1_guard")
    raw = stage1["raw"]
    events = raw.get("events") or {}
    reasons = []
    if raw["core"] != "neutral" and float(stage1["confidence"]) >= float(settings["s1_emo_min"]):
        reasons.append("s1_emotion")
    if 1.0 - float(raw["scores"].get("neutral", 1.0)) >= float(settings["s1_uncertain_min"]):
        reasons.append("s1_uncertain")
    if any((_finite(events.get(name)) or 0.0) >= float(settings["ast_event_min"]) for name in PARALINGUISTIC_EVENTS):
        reasons.append("ast_event")
    if any(abs(_finite((baseline or {}).get(name)) or 0.0) >= float(settings["z_threshold"])
           for name in ("z_rms", "z_f0")):
        reasons.append("acoustic_shift")
    return ShortlistDecision(bool(reasons), reasons, None if reasons else "not_shortlisted")


def skipped_stage1(cue: int, guards: Sequence[str], non_speech: bool) -> dict[str, Any]:
    """Stage 1 record of a cue that never reaches a model (neutral, guarded)."""
    prediction = dict(apply_guards("neutral", None, [], 0.0, list(guards), 0.0, cue=cue, scores={}))
    prediction.update(latency_ms=0.0, raw={
        "core": "neutral", "intensity": None, "delivery": [], "scores": {}, "events": {},
        "nonspeech": bool(non_speech), "skipped_stage1": True, "parse_failed": False,
        "base_guards": list(guards), "raw_output": "skipped_stage1",
    })
    return prediction


def build_stage1_prediction(clip: Mapping[str, Any], output: Mapping[str, Any], events: Mapping[str, float],
                            settings: Mapping[str, Any], *, latency_ms: float, non_speech: bool) -> dict[str, Any]:
    tags = {*(output.get("delivery") or [])}
    if settings["ast_delivery"]:
        tags |= set(ast_delivery_tags(events, clip.get("baseline")))
    merged = {**output, "events": dict(events), "delivery": [t for t in DELIVERY_TAGS if t in tags]}
    if non_speech:
        merged["nonspeech"] = True
    return finalize_prediction(clip, merged, min_confidence=float(settings["min_confidence"]),
                               apply_base_guards=bool(settings["apply_base_guards"]), latency_ms=latency_ms)


def sad_rescue_candidate(prediction: Mapping[str, Any], settings: Mapping[str, Any]) -> bool:
    """A neutral (at most low-confidence) audio verdict whose sadness score reaches ``sad_rescue_min``."""
    raw = prediction["raw"]
    sad_min = float(settings["sad_rescue_min"])
    return bool(settings["sad_rescue"] and not raw.get("nonspeech") and not raw.get("parse_failed")
                and prediction["core"] == "neutral" and set(prediction["guard"]) <= {"low_confidence"}
                and sad_min < 1 and float(raw["scores"].get("sad", 0.0)) >= sad_min)


def sad_verdict(audio: dict[str, Any], av_prediction: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """A clean A/V ``sad`` replaces the audio verdict; anything else keeps it."""
    if av_prediction["core"] == "sad" and not av_prediction["guard"]:
        result = copy.deepcopy(dict(av_prediction))
        result["raw"].update(cascade_audio_scores=dict(audio["raw"]["scores"]), cascade_action="av_sad_rescued")
        action = "av_sad_rescued"
    else:
        result = audio
        result["raw"].update(cascade_action="av_sad_kept_neutral",
                             cascade_av_sad=float(av_prediction["raw"]["scores"].get("sad", 0.0)))
        action = "av_sad_kept_neutral"
    result["latency_ms"] = round(float(audio["latency_ms"]) + float(av_prediction["latency_ms"]), 3)
    return result, action


def fuse_predictions(stage1: Mapping[str, Any], stage2: Mapping[str, Any] | None, *,
                     min_confidence: float) -> tuple[dict[str, Any], str]:
    """Stage 2 decides (stage 1 when it did not run or gave no readable answer); delivery of stage 1 is added."""
    if stage2 is None and stage1["raw"].get("skipped_stage1"):
        return copy.deepcopy(dict(stage1)), "not_shortlisted"
    base, reason = stage2, "stage2"
    if stage2 is None:
        base, reason = stage1, "not_shortlisted"
    elif stage2["raw"].get("parse_failed") or stage2["raw"]["core"] == "unknown":
        base, reason = stage1, "stage2_parse_fallback"
    assert base is not None
    raw = copy.deepcopy(dict(base["raw"]))
    heard = [t for t in stage1["raw"].get("delivery") or [] if t in AST_DELIVERY_TAGS]
    tags = {*(raw.get("delivery") or []), *heard}
    raw["delivery"] = [t for t in DELIVERY_TAGS if t in tags]
    guards = set(base.get("guard") or []) - {"low_confidence"}
    if raw.get("nonspeech") or _is_music(stage1):
        guards.add("music")
    fused: dict[str, Any] = dict(apply_guards(
        raw["core"], raw.get("intensity"), raw["delivery"], float(base["confidence"]),
        [g for g in GUARD_REASONS if g in guards], min_confidence,
        cue=int(base["cue"]), alt=base.get("alt"), scores=raw["scores"]))
    fused["raw"] = {**raw, **fused["raw"]}
    fused["latency_ms"] = round(sum(float(p.get("latency_ms") or 0.0) for p in (stage1, stage2) if p), 3)
    return fused, reason


def pclm_downgrade(fused: dict[str, Any], pclm: Mapping[str, Any]) -> dict[str, Any]:
    """The anger claim the verifier did not confirm, as neutral (delivery whisper / shout flags kept)."""
    scores = pclm.get("scores") or {}
    kept = sum(float(scores.get(core, 0.0)) for core in PCLM_KEEP_CORES)
    result = copy.deepcopy(fused)
    result.update(core="neutral", intensity=None, alt="anger",
                  confidence=round(min(1.0, max(0.0, 1.0 - kept)), 6) if scores else float(fused["confidence"]),
                  final=map_core_to_tts_mood("neutral", None, result.get("delivery") or []))
    return result


# ---------------------------------------------------------------------------------------------------------------
# media


def write_target_wav(audio: sf.SoundFile, start_s: float, end_s: float, out: Path) -> None:
    """Exact target PCM of one cue (zero-padded only below ``MIN_MODEL_SAMPLES``)."""
    start, end = int(round(start_s * RATE)), int(round(end_s * RATE))
    audio.seek(start)
    pcm = audio.read(end - start, dtype="int16")
    if len(pcm) < MIN_MODEL_SAMPLES:
        pcm = np.pad(pcm, (0, MIN_MODEL_SAMPLES - len(pcm)))
    sf.write(out, pcm, RATE, subtype="PCM_16")


class KeyframeExtractor:
    """Start / middle / end frames of cues from one video through a single open container (media time)."""

    def __init__(self, media: str | Path | None, max_side: int = 336) -> None:
        self.media, self.max_side = (str(media) if media is not None else None), int(max_side)
        self._container: Any = None
        self._stream: Any = None

    def __enter__(self) -> KeyframeExtractor:
        if self.media is None or not Path(self.media).is_file():
            return self
        try:
            import av

            self._container = av.open(self.media)
            if not self._container.streams.video:
                raise ValueError("no video stream")
            self._stream = self._container.streams.video[0]
            self._stream.thread_type = "AUTO"
        except Exception as exc:  # noqa: BLE001 - any failure means audio only
            log.warning("%s: no keyframes, video cannot be read (%s)", self.media, exc)
            self.close()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def available(self) -> bool:
        return self._container is not None

    def close(self) -> None:
        if self._container is not None:
            try:
                self._container.close()
            except Exception:  # noqa: BLE001
                pass
        self._container = self._stream = None

    def stream_start_s(self) -> float:
        """Start time of the video stream in seconds (0 for the usual 0-based ``.mp4`` / ``.mkv``).

        Media time (cue times + ``source.json`` start) counts from the first frame, while frame stamps and seeks use
        the container clock; a stream that starts at a non-zero stamp (e.g. some ``.ts`` captures) is shifted.
        """
        stream = self._stream
        start, base = getattr(stream, "start_time", None), getattr(stream, "time_base", None)
        if start is None or base is None:
            return 0.0
        try:
            value = float(start * base)
        except (TypeError, ValueError):
            return 0.0
        return value if math.isfinite(value) and value > 0 else 0.0

    def _decode(self, targets: Mapping[str, float], seek_s: float, found: dict[str, Any]) -> None:
        import av

        pending = [(key, when - 0.001) for key, when in targets.items()]
        previous: tuple[float, Any] | None = None
        base_s = self.stream_start_s()
        self._container.seek(int((seek_s + base_s) * av.time_base), backward=True)
        for frame in self._container.decode(self._stream):
            stamp = frame.pts if frame.pts is not None else frame.dts
            if stamp is None:
                continue
            now = float(stamp * self._stream.time_base) - base_s
            while pending and now >= pending[0][1]:
                if now - pending[0][1] <= FRAME_TOLERANCE_S:
                    found[pending[0][0]] = frame
                pending.pop(0)
            if not pending:
                return
            previous = (now, frame)
        for key, when in pending:
            if previous is not None and when - previous[0] <= FRAME_TOLERANCE_S:
                found[key] = previous[1]

    def extract(self, start_s: float, end_s: float, out_dir: Path, stem: str) -> dict[str, str]:
        """PNG paths by frame name for a window in media time; unavailable frames are left out."""
        if self._container is None:
            return {}
        targets = {key: start_s + share * (end_s - start_s) for key, share in FRAME_SHARES.items()}
        found: dict[str, Any] = {}
        for seek_s in (targets[FRAME_KEYS[0]], targets[FRAME_KEYS[0]] - 10.0):
            missing = {key: when for key, when in targets.items() if key not in found}
            if not missing:
                break
            try:
                self._decode(missing, max(0.0, seek_s), found)
            except Exception as exc:  # noqa: BLE001 - a failed decode leaves the cue audio-only
                log.warning("%s at %.2f s: video decoding failed (%s)", self.media, seek_s, exc)
        paths = {}
        for key in FRAME_KEYS:
            if key not in found:
                continue
            try:
                image = found[key].to_image()
                image.thumbnail((self.max_side, self.max_side))
                path = out_dir / f"{stem}_{key}.png"
                image.save(path)
                paths[key] = str(path)
            except Exception as exc:  # noqa: BLE001
                log.warning("%s: keyframe %s could not be saved (%s)", self.media, key, exc)
        return paths


# ---------------------------------------------------------------------------------------------------------------
# pipeline


def _round(value: Any, digits: int = 4) -> Any:
    number = _finite(value)
    return None if number is None else round(number, digits)


def _acoustics_record(row: Mapping[str, Any]) -> dict[str, Any]:
    measured, baseline = row.get("acoustics") or {}, row.get("baseline") or {}
    pitch = measured.get("pitch_reliable")
    return {
        "f0_median_hz": _round(measured.get("f0_median_hz"), 2), "rms_db": _round(measured.get("rms_db"), 2),
        "z_f0": _round(baseline.get("z_f0"), 3), "z_rms": _round(baseline.get("z_rms"), 3),
        "speech_s": _round(measured.get("speech_s"), 3), "second_speaker_s": _round(measured.get("second_speaker_s")),
        "pitch_reliable": None if pitch is None else bool(pitch),
        "pool_size": None if baseline.get("pool_size") is None else int(baseline["pool_size"]),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, ShortlistDecision):
        return {"shortlisted": value.shortlisted, "reasons": value.reasons, "fusion_reason": value.fusion_reason}
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    return value


class _Timer:
    def __init__(self, clock: Callable[[], float]) -> None:
        self.clock, self.totals = clock, {}

    def add(self, name: str, started: float) -> float:
        spent = self.clock() - started
        self.totals[name] = self.totals.get(name, 0.0) + spent
        return spent


def detect_episode_in_process(episode_dir: Path, config: Mapping[str, Any], *, media: Path | None = None,
                              debug: bool = False, model_factory: ModelFactory | None = None,
                              progress: Progress | None = None, deterministic: bool = True,
                              clock: Callable[[], float] = time.perf_counter
                              ) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run the three stages on one episode; returns ``(emotions document, debug document or None)``.

    ``model_factory(role, device)`` builds the adapters (``emotion2vec``, ``ast``, ``qwen_omni``, ``pclm``); the
    default loads the real models. ``progress(stage, done, total)`` is called as cues are processed.
    """
    began = clock()
    directory = Path(episode_dir).expanduser().resolve()
    settings = api.effective_settings(config)
    device = str(settings.get("device") or "cuda")
    factory = model_factory or functools.partial(default_model_factory,
                                                 max_image_side=int(settings["max_image_side"]))
    report = progress or (lambda stage, done, total: None)
    fingerprint = api.compute_episode_fingerprint(directory, config, media=media)
    source = api.read_source(directory)
    offset_s = api.audio_offset_s(source)
    video = api.resolve_media(directory, media, source)
    subtitles = api.cue_list(api.read_json(directory / "subs.en.json"))
    turns = load_turns(api.diarization_path(directory))
    timer = _Timer(clock)
    rows, _ = load_rows(directory, subtitles, offset_s, turns)
    timer.add("episode_load", began)
    revisions: dict[str, str | None] = {}
    min_conf = float(settings["min_confidence"])
    if deterministic:
        enable_determinism(int(settings["seed"]))

    with tempfile.TemporaryDirectory(prefix="emotions_") as folder:
        tmp = Path(folder)
        # ---- stage 1 ------------------------------------------------------------------------------------------
        emotion = events = None
        try:
            with sf.SoundFile(directory / "audio.wav") as audio:
                for done, row in enumerate(rows, 1):
                    row["stage2"] = row["av"] = row["pclm"] = None
                    if row["window"] is None:
                        row["stage1"] = None
                        row["decision"] = ShortlistDecision(False, [], "no_audio")
                        continue
                    short = is_short_cue(row["start_s"], row["end_s"], float(settings["min_duration_s"]))
                    non_speech = bool(settings["non_speech_filter"] and row["non_speech"])
                    if (settings["early_skip_short"] and settings["apply_base_guards"]
                            and (short or non_speech or row["base_guards"])):
                        guards = [*row["base_guards"], *(["too_short"] if short else []),
                                  *(["music"] if non_speech else [])]
                        row["stage1"] = skipped_stage1(row["cue"], [g for g in GUARD_REASONS if g in guards],
                                                       non_speech)
                    else:
                        if emotion is None:
                            started = clock()
                            emotion = factory("emotion2vec", device)
                            emotion.load()
                            revisions[EMOTION2VEC_MODEL] = emotion.revision()
                            if settings["use_ast"]:
                                events = factory("ast", device)
                                events.load()
                                revisions[AST_MODEL] = events.revision()
                            timer.add("stage1_load", started)
                        started = clock()
                        target = tmp / f"{row['cue']:06}.wav"
                        write_target_wav(audio, row["start_s"], row["end_s"], target)
                        row["target"] = str(target)
                        output = emotion.predict(str(target), row["baseline"])
                        tagged = events.predict(str(target)) if events is not None else {}
                        spent = timer.add("stage1_infer", started)
                        clip = {"cue": row["cue"], "baseline": row["baseline"],
                                "base_guards": [*row["base_guards"], *(["too_short"] if short else [])]}
                        row["stage1"] = build_stage1_prediction(clip, output, tagged, settings,
                                                                latency_ms=spent * 1000, non_speech=non_speech)
                    row["decision"] = should_shortlist(row["stage1"], row["baseline"], settings,
                                                       non_speech=non_speech,
                                                       duration_s=row["end_s"] - row["start_s"])
                    report("stage1", done, len(rows))
        finally:
            unload_model(emotion)
            unload_model(events)

        # ---- stage 2A -----------------------------------------------------------------------------------------
        shortlisted = [row for row in rows if row["decision"].shortlisted]
        sad_candidates: list[dict[str, Any]] = []
        video_available = False
        if shortlisted:
            omni = None
            try:
                started = clock()
                omni = factory("qwen_omni", device)
                omni.load()
                revisions[QWEN_OMNI_MODEL] = omni.revision()
                timer.add("stage2a_load", started)
                for done, row in enumerate(shortlisted, 1):
                    clip = {"cue": row["cue"], "baseline": row["baseline"], "base_guards": row["base_guards"]}
                    started = clock()
                    output, logits = omni.predict(row["target"], "audio_logit_sink", baseline=row["baseline"])
                    spent = timer.add("stage2a_infer", started)
                    row["stage2"] = finalize_prediction(clip, output, min_confidence=min_conf,
                                                        apply_base_guards=bool(settings["apply_base_guards"]),
                                                        latency_ms=spent * 1000)
                    row["audio_logits"] = logits
                    row["audio_stage2"] = copy.deepcopy(row["stage2"])
                    if sad_rescue_candidate(row["stage2"], settings):
                        sad_candidates.append(row)
                    report("stage2a", done, len(shortlisted))
                if sad_candidates:
                    started = clock()
                    with KeyframeExtractor(video, int(settings["max_image_side"])) as extractor:
                        video_available = extractor.available
                        for row in sad_candidates:
                            frames = extractor.extract(row["start_s"] + offset_s, row["end_s"] + offset_s, tmp,
                                                       f"{row['cue']:06}") if extractor.available else {}
                            row["frames"] = len(frames)
                            if not frames:
                                row["stage2"]["raw"]["cascade_action"] = "av_sad_no_video"
                                row["sad_action"] = "av_sad_no_video"
                                continue
                            clip = {"cue": row["cue"], "baseline": row["baseline"],
                                    "base_guards": row["base_guards"]}
                            begun = clock()
                            output, logits = omni.predict(row["target"], "av_logit", frames=frames,
                                                          baseline=row["baseline"])
                            spent = timer.add("stage2a_av_infer", begun)
                            row["av"] = finalize_prediction(clip, output, min_confidence=min_conf,
                                                            apply_base_guards=bool(settings["apply_base_guards"]),
                                                            latency_ms=spent * 1000)
                            row["av_logits"] = logits
                            row["stage2"], row["sad_action"] = sad_verdict(row["stage2"], row["av"])
                    timer.add("sad_rescue", started)
            finally:
                unload_model(omni)

        # ---- fusion -------------------------------------------------------------------------------------------
        for row in rows:
            if row["stage1"] is None:
                row["fused"], row["fusion"] = None, "no_audio"
                continue
            row["fused"], reason = fuse_predictions(row["stage1"], row["stage2"], min_confidence=min_conf)
            row["fusion"] = row["decision"].fusion_reason or reason

        # ---- stage 2B -----------------------------------------------------------------------------------------
        claims = [row for row in rows if row["fused"] is not None and row["fused"]["core"] == "anger"
                  and not row["fused"]["guard"]]
        if settings["pclm_anger_verifier"] and claims:
            pclm = None
            try:
                started = clock()
                pclm = factory("pclm", device)
                pclm.load()
                revisions[QWEN2_AUDIO_DPO_MODEL] = pclm.revision()
                timer.add("stage2b_load", started)
                for done, row in enumerate(claims, 1):
                    target = row.get("target")
                    if not target:  # unverifiable anger (no target audio) is never kept: play it neutral
                        row["pclm_action"] = "pclm_no_audio"
                        row["fused"] = {**pclm_downgrade(row["fused"], {}), "final": api.neutral_tts_mood()}
                        report("stage2b", done, len(claims))
                        continue
                    started = clock()
                    output, logits = pclm.predict(target, baseline=row["baseline"])
                    timer.add("stage2b_infer", started)
                    row["pclm"], row["pclm_logits"] = output, logits
                    if output.get("core") in PCLM_KEEP_CORES and not output.get("parse_failed"):
                        row["pclm_action"] = "pclm_confirmed"
                    else:
                        row["pclm_action"] = "pclm_rejected"
                        row["fused"] = pclm_downgrade(row["fused"], output)
                    report("stage2b", done, len(claims))
            finally:
                unload_model(pclm)

    cues = [_cue_record(row) for row in rows]
    summary, speakers = api.summarize(cues)
    document = {
        "schema": api.SCHEMA_VERSION,
        "detector": {
            "version": api.DETECTOR_VERSION,
            **{key: settings[key] for key in api.RECORDED_KEYS},
            "model_revisions": {k: v for k, v in sorted(revisions.items()) if v},
            "prompt_sha256": dict(FROZEN_PROMPT_SHA256),
            "config_sha256": fingerprint["config_sha256"],
        },
        "source": {
            "fingerprint": fingerprint["fingerprint"], "cues_sha256": fingerprint["cues_sha256"],
            "audio_sha256": fingerprint["audio_sha256"], "audio_offset_s": fingerprint["audio_offset_s"],
            "audio_stream": fingerprint["audio_stream"], "video_available": fingerprint["video_available"],
        },
        "summary": summary,
        "speakers": speakers,
        "cues": cues,
    }
    timings = {name: round(spent, 4) for name, spent in sorted(timer.totals.items())}
    timings["total_s"] = round(clock() - began, 4)
    log.info("%s: %d cues, %d shortlisted, %d sad candidates (video opened: %s), %d anger claims, %.1f s",
             directory.name, len(rows), len(shortlisted), len(sad_candidates), video_available, len(claims),
             timings["total_s"])
    debug_doc = None
    if debug:
        debug_doc = _json_safe({
            "schema": DEBUG_SCHEMA, "fingerprint": fingerprint["fingerprint"], "settings": settings,
            "timing": timings, "video": str(video) if video is not None else None,
            "cues": [{key: row.get(key) for key in (
                "cue", "speaker", "start_ms", "end_ms", "window", "acoustics", "baseline", "base_guards",
                "decision", "stage1", "audio_stage2", "audio_logits", "av", "av_logits", "frames", "sad_action",
                "pclm", "pclm_logits", "pclm_action", "fused", "fusion")} for row in rows],
        })
    return _json_safe(document), debug_doc


def _cue_record(row: Mapping[str, Any]) -> dict[str, Any]:
    """One ``cues`` item of ``stt-emotions-v1``."""
    fused = row.get("fused")
    decision: ShortlistDecision = row["decision"]
    evidence: dict[str, Any] = {"shortlisted": decision.shortlisted}
    if fused is None:
        return {"index": row["cue"], "speaker": row["speaker"], "start_ms": row["start_ms"], "end_ms": row["end_ms"],
                "core": "neutral", "intensity": None, "confidence": 0.0, "delivery": [], "guard": [],
                "final": api.neutral_tts_mood(), "acoustics": _acoustics_record(row),
                "evidence": {**evidence, "decision": "no_audio"}}
    guard = list(fused.get("guard") or [])
    core = str(fused["core"])
    neutral = guard or core == "neutral"
    final = fused.get("final") or api.neutral_tts_mood()
    if guard:
        final = api.neutral_tts_mood()
    final = {"tts_mood": str(final.get("tts_mood") or "neutral"),
             "strength": 0 if neutral else int(final.get("strength") or 0),
             "whisper": bool(final.get("whisper")) and not guard, "shout": bool(final.get("shout")) and not guard}
    if final["tts_mood"] == "neutral":
        final["strength"] = 0
    decision_name = row.get("pclm_action") or row.get("sad_action") or row.get("fusion") or "not_shortlisted"
    if decision.reasons:
        evidence["reasons"] = list(decision.reasons)
    evidence["decision"] = decision_name
    audio = row.get("audio_stage2") or row.get("stage1")
    if audio is not None:
        evidence["audio_core"] = audio["raw"].get("core")
        evidence["audio_confidence"] = _round(audio.get("confidence"))
    if row.get("av") is not None:
        evidence["av_core"] = row["av"]["core"]
    if row.get("pclm") is not None:
        evidence["pclm_core"] = row["pclm"].get("core")
    return {
        "index": row["cue"], "speaker": row["speaker"], "start_ms": row["start_ms"], "end_ms": row["end_ms"],
        "core": "neutral" if neutral else core, "intensity": None if neutral else fused.get("intensity"),
        "confidence": _round(fused.get("confidence")) or 0.0, "delivery": [] if guard else list(fused["delivery"]),
        "guard": guard, "final": final, "acoustics": _acoustics_record(row), "evidence": evidence,
    }
