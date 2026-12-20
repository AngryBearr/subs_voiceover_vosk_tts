"""Deterministic multi-model emotion-detection benchmark runner (Wave 4B).

Runs candidate emotion "arms" over the Phase 1 pack (``output/exp_emo_det/phase1_pack/clips.json``) and
writes one ``emotion_bench_run/1`` JSON per arm into ``output/exp_emo_det/runs/<arm_id>.json``.

Every arm passes ``repeats`` full passes over the clips. Pass 0 is stored; later passes are compared with it
(labels, final TTS settings, numeric scores) to measure run-to-run determinism, and their latencies give the
warm timing. ``--cold-verify <arm>`` re-runs an arm in a fresh Python process and compares with the saved file.

Guard policy: the runner applies only the genuine non-speech guard (``music``: the model says the clip has no
speaking voice, or music is strong while speech is nearly absent) and the low-confidence abstention
(``--min-confidence``, default 0 = never). The pack's ``base_guards`` (``overlap``, ``noise``, ``too_short``)
are copied into ``raw.base_guards`` only, because Phase 1 hard controls still carried real emotions there;
``--apply-base-guards`` restores the old behaviour. ``raw`` always keeps the unguarded model output, so the
evaluator can ablate guard policies afterwards.

Model imports are lazy: each adapter needs only the packages of its own backend (``funasr`` for SenseVoice and
emotion2vec, ``transformers`` for the rest, ``bitsandbytes`` for 4-bit arms, the R1-Omni repo for R1-Omni).
The model arms run in the dedicated ``~/subs_voiceover_shared/emo_det_env`` (funasr 1.4.29, transformers,
bitsandbytes); ``subs_env`` has no funasr / bitsandbytes and is only enough for the unit tests.

``--device cuda`` never falls back to CPU silently: without a visible GPU the run stops unless
``--allow-cpu-fallback`` is given. ``qwen2_audio_dpo`` needs the upstream PCLM modelling code (``PCLM_REPO`` and
``PCLM_MODEL_CLASS``); without it the arm fails instead of running stock Qwen2-Audio under the DPO name.

Usage::

    ~/subs_voiceover_shared/emo_det_env/bin/python -m research.emotion_bench_run --list-arms
    ~/subs_voiceover_shared/emo_det_env/bin/python -m research.emotion_bench_run --arms cached_acoustic --limit 3
    ~/subs_voiceover_shared/emo_det_env/bin/python -m research.emotion_bench_run --cold-verify cached_acoustic
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import logging
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

import numpy as np

from research.emotion_taxonomy import CORE_EMOTIONS, DELIVERY_TAGS, GUARD_REASONS, apply_guards
from utils.atomic_io import write_text_atomic

log = logging.getLogger(__name__)

SCHEMA = "emotion_bench_run/1"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLIPS = Path("output/exp_emo_det/phase1_pack/clips.json")
DEFAULT_OUT_DIR = Path("output/exp_emo_det/runs")
SAMPLE_RATE = 16_000
EXTRAPOLATE_CUES = 1200.0
MAX_NEW_TOKENS = 48
# "none": a text-only probe arm that never opens an audio file
AUDIO_MODES = ("context", "target", "both", "none")

# genuine non-speech guard: music clearly present and the speaking voice nearly absent (e.g. a horn sting)
MUSIC_GUARD_MIN = 0.70
SPEECH_GUARD_MAX = 0.15
# a second-best core is reported as ``alt`` from this score on
ALT_MIN_SCORE = 0.20
# default confidence of a parsed LLM line without ``conf=``
LLM_DEFAULT_CONFIDENCE = 0.5


class ModelOutput(TypedDict, total=False):
    """What an adapter returns for one clip, before guards (all keys optional except ``core``)."""

    core: str
    intensity: int | None
    delivery: list[str]
    confidence: float
    alt: str | None
    scores: dict[str, float]  # per canonical core, 0..1
    native_scores: dict[str, float]  # the model's own label space
    events: dict[str, float]  # acoustic events / AudioSet class probabilities, 0..1
    arousal: float | None
    dominance: float | None
    valence: float | None
    raw_output: str
    parse_failed: bool
    nonspeech: bool
    invalid_tags: list[str]


# ---------------------------------------------------------------------------------------------------------------
# determinism


def enable_determinism(seed: int = 0) -> None:
    """Seed every RNG and force deterministic kernels; call before any model (and ideally CUDA) is touched.

    ``PYTHONHASHSEED`` set at runtime only affects child processes (the cold-verify subprocess); string hashing of
    the current process was fixed at start-up.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # pragma: no cover - every model env has torch
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _torch() -> Any | None:
    try:
        import torch
    except ImportError:  # pragma: no cover
        return None
    return torch


def _cuda_ready(device: str) -> bool:
    torch = _torch()
    return bool(torch is not None and device.startswith("cuda") and torch.cuda.is_available())


def _cuda_sync(device: str) -> None:
    if _cuda_ready(device):
        _torch().cuda.synchronize()


def _reset_peak(device: str) -> None:
    if _cuda_ready(device):
        _torch().cuda.reset_peak_memory_stats()


def _peak_mb(device: str) -> float:
    """Peak allocated CUDA memory (MiB) since the last reset; 0.0 on CPU (``memory.device`` says which)."""
    if _cuda_ready(device):
        return float(_torch().cuda.max_memory_allocated()) / 2**20
    return 0.0


def _peak_reserved_mb(device: str) -> float:
    """Peak memory the CUDA caching allocator reserved (MiB); 0.0 on CPU."""
    if _cuda_ready(device):
        return float(_torch().cuda.max_memory_reserved()) / 2**20
    return 0.0


def resolve_device(device: str, *, allow_cpu_fallback: bool = False) -> str:
    """The requested device; ``cuda`` without a visible GPU raises unless ``allow_cpu_fallback``."""
    if device.startswith("cuda"):
        torch = _torch()
        if torch is None or not torch.cuda.is_available():
            if not allow_cpu_fallback:
                raise RuntimeError("--device cuda requested but CUDA is unavailable "
                                   "(pass --device cpu or --allow-cpu-fallback)")
            log.warning("CUDA unavailable, running on CPU (--allow-cpu-fallback)")
            return "cpu"
    return device


# ---------------------------------------------------------------------------------------------------------------
# clips and media


def load_clips(path: str | Path) -> list[dict[str, Any]]:
    """Clips of an ``emotion_clips/1`` pack; relative media paths resolve against the pack folder."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    clips = data["clips"] if isinstance(data, Mapping) else data
    base = path.resolve().parent

    def fix(value: Any) -> Any:
        if isinstance(value, str) and value and not Path(value).is_absolute():
            return str(base / value)
        return value

    out = []
    for clip in clips:
        clip = dict(clip)
        for key in ("context", "target", "clip_video"):
            if key in clip:
                clip[key] = fix(clip[key])
        if isinstance(clip.get("frames"), Mapping):
            clip["frames"] = {k: fix(v) for k, v in clip["frames"].items()}
        out.append(clip)
    if len({c["gid"] for c in out}) != len(out):
        raise ValueError("Duplicate clip gid in pack")
    return out


def clip_audio_path(clip: Mapping[str, Any], mode: str) -> str:
    """Path of the clip's ``target`` or ``context`` wav."""
    if mode not in ("context", "target"):
        raise ValueError(f"Audio mode {mode!r} has no single file")
    return str(clip[mode])


def load_wav(path: str | Path) -> np.ndarray:
    """Mono float32 at 16 kHz."""
    import soundfile as sf

    audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if int(rate) != SAMPLE_RATE and audio.size:
        import soxr

        audio = soxr.resample(audio, int(rate), SAMPLE_RATE)
    return np.ascontiguousarray(audio, dtype=np.float32)


# Wave 9 "mumbled speech" transforms: deterministic CPU DSP that hides the words but keeps the prosody
AUDIO_TRANSFORMS = ("lp500", "rev80", "rev120")
AUDIO_TRANSFORM_VERSION = "v2"
_TRANSFORM_PEAK = 0.95
_LP500_MAX_GAIN = 4.0
_REVERSAL_FRAME_SEC = {"rev80": 0.080, "rev120": 0.120}


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0


def _finish_transform(src: np.ndarray, out: np.ndarray, *, max_gain: float | None = None) -> np.ndarray:
    """RMS-match ``out`` to ``src`` (capped by ``max_gain`` when given), clip to +-0.95, finite float32."""
    out = np.nan_to_num(np.asarray(out, dtype=np.float64)[: src.size], nan=0.0, posinf=0.0, neginf=0.0)
    src_rms, out_rms = _rms(src), _rms(out)
    if src_rms > 1e-8 and out_rms > 1e-8:
        gain = src_rms / out_rms
        if max_gain is not None:
            gain = min(gain, max_gain)
        out = out * gain
    return np.clip(out, -_TRANSFORM_PEAK, _TRANSFORM_PEAK).astype(np.float32)


def _lowpass_500(x: np.ndarray, sr: int) -> np.ndarray:
    """6th-order zero-phase Butterworth low-pass at 500 Hz ("talking through a wall")."""
    from scipy import signal

    if x.size < 2:
        return x.copy()
    sos = signal.butter(6, 500.0, btype="low", fs=sr, output="sos")
    # scipy's default padlen; shorter clips get the longest pad they allow instead of an error
    default_pad = 3 * (2 * len(sos) + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum())))
    return signal.sosfiltfilt(sos, x, padlen=min(default_pad, x.size - 1))


def _local_reversal(x: np.ndarray, sr: int, frame_sec: float) -> np.ndarray:
    """Saberi & Perrott (1999) locally time-reversed speech: Hann frames, 50 % overlap-add, each frame reversed."""
    win = int(round(sr * frame_sec))
    win += win % 2
    hop = win // 2
    n = x.size
    if n <= win:
        return x[::-1].copy()
    starts = [0]
    while starts[-1] + win < n:
        starts.append(starts[-1] + hop)
    window = np.hanning(win + 1)[:-1]  # periodic Hann: 50 % overlap sums to 1 in the interior
    out = np.zeros(n, dtype=np.float64)
    norm = np.zeros(n, dtype=np.float64)
    for pos in starts:
        seg = x[pos:min(pos + win, n)]
        k = seg.size
        out[pos:pos + k] += seg[::-1] * window[:k]
        norm[pos:pos + k] += window[:k]
    return out / np.maximum(norm, 1e-8)


def apply_audio_transform(wav: np.ndarray, transform: str | None, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Deterministic "mumble" transform of a mono clip: words become unintelligible, prosody stays.

    ``None`` / ``""``: unchanged (float32). ``"lp500"``: 500 Hz low-pass (pitch contour, rhythm, energy).
    ``"rev80"`` / ``"rev120"``: 80 / 120 ms local time reversal (full-band timbre, rhythm, pitch).
    Transformed clips are RMS-matched to the input (lp500 gain capped at 4x so stop-band noise stays quiet)
    and clipped to +-0.95; same length, finite float32.
    """
    src = np.asarray(wav, dtype=np.float32)
    if not transform:
        return src
    if transform not in AUDIO_TRANSFORMS:
        raise ValueError(f"Unknown audio_transform {transform!r}; known: {', '.join(AUDIO_TRANSFORMS)}")
    if src.ndim != 1:
        raise ValueError(f"audio_transform needs mono audio, got shape {src.shape}")
    if src.size == 0:
        return src.copy()
    x = np.nan_to_num(src.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if transform == "lp500":
        return _finish_transform(x, _lowpass_500(x, int(sr)), max_gain=_LP500_MAX_GAIN)
    return _finish_transform(x, _local_reversal(x, int(sr), _REVERSAL_FRAME_SEC[transform]))


FRAME_KEYS = ("start", "mid", "end")


def load_frames(clip: Mapping[str, Any], keys: Sequence[str] = FRAME_KEYS,
                max_side: int | None = None) -> list[Any]:
    """The chosen keyframes (default start / mid / end) as RGB PIL images (missing frames are skipped).

    ``max_side`` shrinks each frame to fit a ``max_side`` x ``max_side`` box (aspect kept, never enlarged).
    """
    if isinstance(keys, str):
        raise TypeError(f"frame keys must be a sequence of frame names, not str ({keys!r})")
    from PIL import Image

    frames = clip.get("frames") or {}
    images = []
    for key in keys:
        path = frames.get(key)
        if path and Path(path).exists():
            with Image.open(path) as image:
                rgb = image.convert("RGB")
            if max_side:
                rgb = rgb.copy()
                rgb.thumbnail((int(max_side), int(max_side)))
            images.append(rgb)
    return images


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def intensity_from_baseline(baseline: Mapping[str, Any] | None, fallback_prob: float | None = None) -> int:
    """Emotional strength 1..3 from speaker-relative loudness / pitch z-scores, else from a class probability.

    Heuristic, not calibrated: louder or higher than the speaker's own usual is stronger.
    """
    zs = [z for z in ((baseline or {}).get("z_rms"), (baseline or {}).get("z_f0")) if _finite(z) is not None]
    if zs:
        level = max(float(z) for z in zs)
        return 1 if level < 1.0 else 2 if level < 2.5 else 3
    prob = _finite(fallback_prob)
    if prob is not None:
        return 1 if prob < 0.6 else 2 if prob < 0.85 else 3
    return 1


# ---------------------------------------------------------------------------------------------------------------
# shared LLM prompt and parser

LLM_SYSTEM_PROMPT = (
    "You are an expert in vocal and audiovisual emotion recognition. Judge the speaker's emotion ONLY from how it "
    "sounds and looks: tone of voice, prosody, breath, pitch, pace, voice quality, and the visible facial expression "
    "when images are given. NEVER rely blindly on literal emotion words in the speech: calm delivery is neutral "
    "even when emotion words are spoken."
)
# audio-only digit scoring: the same rules without any mention of faces or images
LLM_AUDIO_SYSTEM_PROMPT = (
    "You are an expert in vocal emotion recognition. Judge the speaker's emotion ONLY from how it "
    "sounds: tone of voice, prosody, breath, pitch, pace, voice quality. NEVER rely blindly on literal emotion "
    "words in the speech: calm delivery is neutral even when emotion words are spoken."
)

LLM_TASK_PROMPT = (
    "Classify the speaker's emotion in this clip.\n"
    "core: exactly one of neutral, sad, anger, fear, joy, surprise, disgust, amusement, weary.\n"
    "int: 0 if neutral, otherwise 1 = restrained/subtle, 2 = noticeable, 3 = strong/intense. "
    "Intensity is emotional strength, NOT loudness.\n"
    "del: optional delivery tags from exactly this list, comma separated, or none: "
    "whisper, shout, voice_break, laugh, breath, tense, sarcastic, hesitant, pleading, firm, face_only.\n"
    "conf: your confidence 0.0-1.0.\n"
    "If the clip has no speaking voice (only music, instruments or other non-speech), answer exactly: "
    "core=neutral|int=0|del=none|nonspeech=1\n"
    "Answer with ONE line only, no markdown, no explanation:\n"
    "core=<label>|int=<0-3>|del=<comma_tags_or_none>|conf=<0.0-1.0>"
)

# loose synonyms for model outputs that drift from the closed vocabulary
CORE_SYNONYMS: dict[str, str] = {
    **{core: core for core in CORE_EMOTIONS},
    "angry": "anger", "anger": "anger", "annoyed": "anger", "irritated": "anger", "frustrated": "anger",
    "frustration": "anger", "rage": "anger",
    "happy": "joy", "happiness": "joy", "joyful": "joy", "excited": "joy", "excitement": "joy",
    "sadness": "sad", "upset": "sad", "helplessness": "sad", "disappointment": "sad", "disappointed": "sad",
    "fearful": "fear", "scared": "fear", "afraid": "fear", "anxious": "fear", "anxiety": "fear",
    "worried": "fear", "nervous": "fear",
    "surprised": "surprise", "shock": "surprise", "shocked": "surprise",
    "disgusted": "disgust", "contempt": "disgust",
    "amused": "amusement", "laughing": "amusement", "funny": "amusement",
    "tired": "weary", "weariness": "weary", "exhausted": "weary", "relief": "weary", "relieved": "weary",
    "calm": "neutral", "none": "neutral", "other": "neutral", "unknown": "neutral",
}
DELIVERY_SYNONYMS: dict[str, str] = {
    **{tag: tag for tag in DELIVERY_TAGS},
    "whispering": "whisper", "shouting": "shout", "yell": "shout", "yelling": "shout",
    "voicebreak": "voice_break", "voice-break": "voice_break", "breaking": "voice_break",
    "laughter": "laugh", "laughing": "laugh", "sigh": "breath", "breathy": "breath",
    "tension": "tense", "sarcasm": "sarcastic", "hesitation": "hesitant", "faceonly": "face_only",
    "face-only": "face_only",
}
_KEY_ALIASES = {
    "core": "core", "emotion": "core", "label": "core",
    "int": "int", "intensity": "int",
    "del": "del", "delivery": "del", "tags": "del",
    "conf": "conf", "confidence": "conf",
    "nonspeech": "nonspeech", "non_speech": "nonspeech",
}
_KV_RE = re.compile(r"\b(core|emotion|label|intensity|int|delivery|del|tags|confidence|conf|non_speech|nonspeech)"
                    r"\s*[=:]\s*([^|\n;]*)", re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)


def _norm_word(value: str) -> str:
    return re.sub(r"[^a-z_\-]", "", value.strip().lower().replace(" ", "_"))


def normalize_core(value: str) -> str | None:
    """A canonical core for a model word, or None."""
    word = _norm_word(value)
    return CORE_SYNONYMS.get(word) or CORE_SYNONYMS.get(word.replace("_", ""))


def normalize_delivery(value: str) -> tuple[list[str], list[str]]:
    """``(valid tags in canonical order, rejected words)`` of a comma / space separated tag list."""
    words = [w for w in re.split(r"[,\s/+]+", value.strip().lower()) if w]
    tags, invalid = set(), []
    for word in words:
        word = word.strip("\"'`[](){}.")
        if not word or word in ("none", "null", "-", "n/a"):
            continue
        tag = DELIVERY_SYNONYMS.get(word) or DELIVERY_SYNONYMS.get(word.replace("_", ""))
        if tag:
            tags.add(tag)
        else:
            invalid.append(word)
    return [t for t in DELIVERY_TAGS if t in tags], invalid


def _truthy(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "y")


def parse_llm_emotion_response(text: str) -> ModelOutput:
    """Parse ``core=<label>|int=<0-3>|del=<tags|none>|conf=<0-1>`` deterministically.

    Tolerates markdown, ``<think>`` blocks, ``:`` instead of ``=``, extra text and synonyms. A bare
    ``<answer>angry</answer>`` (R1-Omni style) or a sole emotion word is accepted with default intensity.
    Unparseable output gives core ``unknown`` with ``parse_failed=True`` and confidence 0, so the guards abstain
    (``low_confidence``) and the evaluator never counts it as a free neutral.
    """
    raw = text if isinstance(text, str) else str(text)
    cleaned = re.sub(r"<think>.*?</think>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
    cleaned = cleaned.replace("`", " ").replace("*", " ")
    fields: dict[str, str] = {}
    for key, value in _KV_RE.findall(cleaned):
        name = _KEY_ALIASES[key.lower()]
        fields.setdefault(name, value.strip())

    core: str | None = normalize_core(fields["core"]) if "core" in fields else None
    if core is None and "core" not in fields:
        answer = _ANSWER_RE.search(raw)
        candidates = [answer.group(1)] if answer else []
        if fields and "|" in cleaned:
            head = cleaned.split("|", 1)[0].strip()
            if head and "=" not in head and ":" not in head:
                candidates.append(head)
        candidates += re.findall(r"[A-Za-z_]+", cleaned) if len(re.findall(r"[A-Za-z_]+", cleaned)) <= 3 else []
        for candidate in candidates:
            core = normalize_core(candidate)
            if core:
                break
    nonspeech = _truthy(fields.get("nonspeech", "0"))
    if nonspeech:
        core = "neutral"
    if core is None:
        return {"core": "unknown", "intensity": None, "delivery": [], "confidence": 0.0, "raw_output": raw,
                "parse_failed": True, "nonspeech": False, "invalid_tags": []}

    delivery, invalid = normalize_delivery(fields.get("del", ""))
    intensity: int | None
    match = re.search(r"\d+", fields.get("int", ""))
    level = int(match.group()) if match else None
    if core == "neutral":
        intensity = None
    else:
        intensity = min(3, max(1, level)) if level is not None else 1
    conf = _finite(re.sub(r"[^0-9.eE\-]", "", fields.get("conf", "")) or None)
    if conf is not None and conf > 1.0 and conf <= 100.0:
        conf /= 100.0  # "conf=85" means 85 %
    confidence = LLM_DEFAULT_CONFIDENCE if conf is None else min(1.0, max(0.0, conf))
    if nonspeech:
        delivery, intensity = [], None
    return {"core": core, "intensity": intensity, "delivery": delivery, "confidence": confidence,
            "raw_output": raw, "parse_failed": False, "nonspeech": nonspeech, "invalid_tags": invalid}


def build_llm_user_prompt(clip: Mapping[str, Any], *, with_images: bool, with_text: bool) -> str:
    """The task prompt, plus what the images are and the transcript for ``*_text`` arms."""
    parts = []
    if with_images:
        parts.append("The images are the start, middle and end frames of the clip; the speaker may be visible.")
    if with_text:
        lines = [f"Previous line: {clip.get('previous_text') or '-'}",
                 f"Target line: {clip.get('text') or '-'}",
                 f"Next line: {clip.get('next_text') or '-'}"]
        parts.append("Transcript for context only (never infer the emotion from the words):\n" + "\n".join(lines))
    parts.append(LLM_TASK_PROMPT)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------------------------------------------
# single-pass digit scoring (``logit_mode``) and the optional short intensity / delivery step

# digit d is the answer token for LOGIT_DIGIT_LABELS[d]: 0 = no speaking voice, 1..9 = CORE_EMOTIONS in order
LOGIT_DIGIT_LABELS: tuple[str, ...] = ("nonspeech", *CORE_EMOTIONS)
LOGIT_NONSPEECH_MIN = 0.50
LOGIT_TASK_PROMPT = (
    "Classify the speaker's dominant emotion from vocal tone, prosody, and facial expression into ONE digit:\n"
    "0=nonspeech (no speaking voice: only music, instruments, silence or noise)\n"
    "1=neutral (ordinary calm speech, even if emotional words are said)\n"
    "2=sad (sorrow, downcast, regret, choked up)\n"
    "3=anger (irritation, frustration, annoyance, rage, squeezed/tense anger)\n"
    "4=fear (anxiety, panic, worry, nervousness, scared)\n"
    "5=joy (happiness, excitement, delight, triumph)\n"
    "6=surprise (shock, disbelief, startled, amazed)\n"
    "7=disgust (contempt, revulsion, scorn)\n"
    "8=amusement (laughing, joking, playful, sarcastic smirk)\n"
    "9=weary (exhausted, tired, heavy sigh, relieved exhale)\n"
    "Reply with ONLY one digit 0-9."
)
_LOGIT_DEFAULT_DIGITS = LOGIT_TASK_PROMPT.split("\n", 1)[1]
LOGIT_AUDIO_TASK_PROMPT = (
    "Classify the speaker's dominant emotion from vocal tone and prosody ONLY into ONE digit:\n"
    + _LOGIT_DEFAULT_DIGITS.replace("laughing, joking, playful, sarcastic smirk", "laughing, giggling, joking, playful")
)
# "sink" prompts (Wave 6): confusion, questioning, sarcasm and mixed or unclear feelings go to digit 6 (surprise),
# which the TTS plays as neutral, so they stop leaking into anger / amusement. Same digits, same parser.
_LOGIT_SINK_COMMON = (
    "0=nonspeech (no speaking voice: only music, instruments, animal sounds, silence or noise)\n"
    "1=neutral (ordinary calm speech, narration, news reading, matter-of-fact statement, even if emotional words "
    "are spoken)\n"
    "2=sad (clear sorrow, grief, downcast, crying, regret, choked up)\n"
    "3=anger (clear anger, hostility, sharp irritation, rage \u2014 NOT questioning, confusion, urgency, or cheering)\n"
    "4=fear (clear fear, anxiety, panic, dread, terrified)\n"
    "5=joy (clear happiness, excitement, delight, triumph, cheering)\n"
    "6=surprise (shock, disbelief, confusion, puzzlement, questioning, sarcasm, encouragement, or unclear/mixed "
    "emotion)\n"
    "7=disgust (clear contempt, revulsion, scorn)\n"
)
_LOGIT_SINK_TAIL = (
    "9=weary (exhausted, heavy sigh, defeated)\n"
    "Reply with ONLY one digit 0-9."
)
LOGIT_SINK_AUDIO_TASK_PROMPT = (
    "Classify the speaker's dominant emotion from vocal tone and prosody ONLY into ONE digit:\n"
    + _LOGIT_SINK_COMMON
    + "8=amusement (laughing, giggling, joking, playful)\n"
    + _LOGIT_SINK_TAIL
)
LOGIT_SINK_AV_TASK_PROMPT = (
    "Classify the speaker's dominant emotion from vocal tone, prosody, and the active speaker's facial expression "
    "(ignore listeners' faces) into ONE digit:\n"
    + _LOGIT_SINK_COMMON
    + "8=amusement (laughing, giggling, joking, playful \u2014 NOT merely a listener smiling)\n"
    + _LOGIT_SINK_TAIL
)
# "sink_v2" prompts (Wave 8): the sink prompts with a narrower anger (hostility directed at someone) and a wider
# surprise sink for firm commands, dramatic / theatrical delivery and distorted / broadcast voices. Same digits.
_LOGIT_SINK_V2_COMMON = (
    _LOGIT_SINK_COMMON
    .replace("3=anger (clear anger, hostility, sharp irritation, rage \u2014 NOT questioning, confusion, urgency, or "
             "cheering)\n",
             "3=anger (clear audible hostility, aggression, or sharp irritation directed at someone or something "
             "\u2014 NOT firm commands, dramatic or theatrical delivery, distorted/broadcast voices, sarcasm, "
             "questioning, confusion, urgency, or cheering)\n")
    .replace("6=surprise (shock, disbelief, confusion, puzzlement, questioning, sarcasm, encouragement, or "
             "unclear/mixed emotion)\n",
             "6=surprise (shock, disbelief, confusion, puzzlement, questioning, sarcasm, encouragement, urgency, "
             "firm commands, dramatic or theatrical delivery, determination, distorted/broadcast voices, "
             "intense non-hostile speech that fits none of the other digits, or unclear/mixed emotion)\n")
)
LOGIT_SINK_V2_AUDIO_TASK_PROMPT = LOGIT_SINK_AUDIO_TASK_PROMPT.replace(_LOGIT_SINK_COMMON, _LOGIT_SINK_V2_COMMON)
LOGIT_SINK_V2_AV_TASK_PROMPT = LOGIT_SINK_AV_TASK_PROMPT.replace(_LOGIT_SINK_COMMON, _LOGIT_SINK_V2_COMMON)
# "sink_mumble" prompt (Wave 9): the sink digits for audio whose words were hidden on purpose by
# ``apply_audio_transform``; digit 0 must not swallow a muffled / scrambled human voice.
_LOGIT_SINK_MUMBLE_COMMON = _LOGIT_SINK_COMMON.replace(
    "0=nonspeech (no speaking voice: only music, instruments, animal sounds, silence or noise)\n",
    "0=nonspeech (no human voice at all: only music, instruments, animal sounds, silence or noise \u2014 a muffled "
    "or scrambled human voice is NOT nonspeech)\n")
LOGIT_SINK_MUMBLE_AUDIO_TASK_PROMPT = (
    "The speech in this clip has been intentionally muffled or scrambled so the words cannot be understood; the "
    "pitch, rhythm, energy, and vocal tone of the voice are intact. Do not try to make out the words.\n"
    "Classify the speaker's dominant emotion from vocal tone and prosody ONLY into ONE digit:\n"
    + _LOGIT_SINK_MUMBLE_COMMON
    + "8=amusement (laughing, giggling, joking, playful)\n"
    + _LOGIT_SINK_TAIL
)
LOGIT_PROMPTS: dict[tuple[bool, str], str] = {
    (True, "default"): LOGIT_TASK_PROMPT,
    (False, "default"): LOGIT_AUDIO_TASK_PROMPT,
    (True, "sink"): LOGIT_SINK_AV_TASK_PROMPT,
    (False, "sink"): LOGIT_SINK_AUDIO_TASK_PROMPT,
    (True, "sink_v2"): LOGIT_SINK_V2_AV_TASK_PROMPT,
    (False, "sink_v2"): LOGIT_SINK_V2_AUDIO_TASK_PROMPT,
    (False, "sink_mumble"): LOGIT_SINK_MUMBLE_AUDIO_TASK_PROMPT,
}

# text-only lexical bias probe (Wave 8): the same ten digits judged from the words of the line alone, no audio
LOGIT_TEXT_ONLY_SYSTEM_PROMPT = (
    "You are an expert in emotion recognition from dialogue transcripts. Judge the emotion the speaker most likely "
    "expresses from the words of the line alone."
)
LOGIT_TEXT_ONLY_LINE_SLOT = "{text}"
_LOGIT_SINK_TEXT_ONLY_COMMON = (
    _LOGIT_SINK_COMMON
    .replace("0=nonspeech (no speaking voice: only music, instruments, animal sounds, silence or noise)\n",
             "0=nonspeech (pure sound description only, e.g. [MUSIC], [LAUGHTER], [MEOWS], or empty line)\n")
    .replace("1=neutral (ordinary calm speech, narration, news reading, matter-of-fact statement, even if emotional words "
             "are spoken)\n",
             "1=neutral (ordinary, calm, or matter-of-fact wording)\n")
)
LOGIT_SINK_TEXT_ONLY_PROMPT = (
    "Target line: " + LOGIT_TEXT_ONLY_LINE_SLOT + "\n\n"
    "Classify the speaker's dominant emotion from the words of the target line ONLY into ONE digit:\n"
    + _LOGIT_SINK_TEXT_ONLY_COMMON
    + "8=amusement (laughing, giggling, joking, playful)\n"
    + _LOGIT_SINK_TAIL
)


def build_text_only_prompt(clip: Mapping[str, Any]) -> str:
    """``LOGIT_SINK_TEXT_ONLY_PROMPT`` with the clip's target line (``-`` when the line is empty)."""
    raw = clip.get("text")
    line = " ".join(str(x) for x in raw) if isinstance(raw, (list, tuple)) else str(raw or "")
    line = " ".join(line.split()) or "-"
    return LOGIT_SINK_TEXT_ONLY_PROMPT.replace(LOGIT_TEXT_ONLY_LINE_SLOT, line, 1)


# 2nd-pass anger verifiers (Wave 8, ``anger_gate``): one more 1-token forward pass on the same audio, only for a
# confident step-1 anger. "binary" scores digits 0/1, "style" scores a 5-way delivery style 0..4.
ANGER_GATE_BINARY_PROMPT = (
    "Listen to the speaking voice ONLY. Does the vocal delivery itself express clear anger, hostility, or sharp "
    "irritation?\n"
    "0=ordinary, serious, firm, commanding, dramatic, theatrical, distorted/broadcast, frightened, excited, "
    "sarcastic, confused, or insufficient evidence\n"
    "1=unmistakably angry, hostile, or sharply irritated vocal delivery\n"
    "Ignore the topic, threats, violent words, and plot. Reply with ONLY 0 or 1."
)
ANGER_GATE_STYLE_PROMPT = (
    "Listen to the speaking voice ONLY. Classify the speaker's vocal delivery style into ONE digit:\n"
    "0=calm, neutral, matter-of-fact, narration, or distorted/broadcast voice\n"
    "1=angry, hostile, aggressive, or sharply irritated\n"
    "2=serious, firm, commanding, dramatic, theatrical, or determined (not hostile)\n"
    "3=excited, happy, amused, playful, triumphant, or sarcastic\n"
    "4=fearful, anxious, startled, confused, or questioning\n"
    "Ignore the topic, threats, violent words, and plot. Reply with ONLY one digit 0-4."
)
ANGER_GATE_STYLE_LABELS: tuple[str, ...] = ("calm", "angry", "dramatic", "excited", "fearful")
ANGER_GATE_PROMPTS: dict[str, tuple[str, int]] = {
    "binary": (ANGER_GATE_BINARY_PROMPT, 2),
    "style": (ANGER_GATE_STYLE_PROMPT, len(ANGER_GATE_STYLE_LABELS)),
}
ANGER_GATE_DEFAULT_THRESHOLD = {"binary": 0.50, "style": 0.35}
ANGER_GATE_DEFAULT_MIN_CONF = 0.45


def anger_gate_prompt(mode: str) -> tuple[str, int]:
    """``(prompt, number of answer digits)`` of an ``anger_gate`` mode."""
    if mode not in ANGER_GATE_PROMPTS:
        raise ValueError(f"Unknown anger_gate {mode!r}; known: {', '.join(ANGER_GATE_PROMPTS)}")
    return ANGER_GATE_PROMPTS[mode]


def apply_anger_gate(pred: ModelOutput, logits: Sequence[float], mode: str, threshold: float) -> ModelOutput:
    """Accept or reject a step-1 anger from the gate digit logits; step-1 ``scores`` always stay.

    The gate probabilities and the step-1 anger confidence go to ``events`` so an offline sweep can re-apply any
    threshold. A rejected anger becomes neutral with confidence ``1 - p(angry)``. Bad logits keep the anger.
    """
    _, n = anger_gate_prompt(mode)
    values = np.asarray([float(x) for x in logits], dtype=np.float64)
    out: ModelOutput = dict(pred)  # type: ignore[assignment]
    step1_conf = float(pred.get("confidence") or 0.0)
    events = dict(pred.get("events") or {})
    events["step1_anger_conf"] = step1_conf
    raw = str(pred.get("raw_output") or "")
    if values.shape != (n,) or not np.all(np.isfinite(values)):
        events["anger_gate_failed"] = 1.0
        out["events"] = events
        out["raw_output"] = f"{raw}|anger_gate={mode}:bad_logits"
        return out
    probs = _softmax(values)
    if mode == "binary":
        p_angry = float(probs[1])
        events["anger_gate_p0"] = float(probs[0])
        events["anger_gate_p1"] = p_angry
        reject = p_angry < threshold
    else:
        for label, prob in zip(ANGER_GATE_STYLE_LABELS, probs):
            events[f"anger_style_{label}"] = float(prob)
        p_angry = float(probs[1])
        top = int(np.argmax(probs))  # first maximum = lowest digit on ties
        events["anger_gate_p1"] = p_angry
        events["anger_style_top"] = float(top)
        reject = top != 1 or p_angry < threshold
    events["anger_gate_rejected"] = 1.0 if reject else 0.0
    out["events"] = events
    out["raw_output"] = f"{raw}|anger_gate={mode}:p1={p_angry:.4f}:{'reject' if reject else 'keep'}"
    if reject:
        out["core"] = "neutral"
        out["intensity"] = None
        out["alt"] = None  # finalize_prediction re-derives the runner-up (usually anger) from the step-1 scores
        out["confidence"] = float(1.0 - p_angry)
    return out


def logit_prompts(use_images: bool, variant: str = "default") -> tuple[str, str]:
    """``(system prompt, digit task prompt)`` of a ``logit_mode`` arm; audio-only never mentions faces."""
    key = (bool(use_images), str(variant))
    if key not in LOGIT_PROMPTS:
        raise ValueError(f"Unknown logit_prompt {variant!r}; known: default, sink, sink_v2, sink_mumble "
                         "(audio-only)")
    return (LLM_SYSTEM_PROMPT if use_images else LLM_AUDIO_SYSTEM_PROMPT), LOGIT_PROMPTS[key]


# step 2 of ``two_step_delivery``: a short line of strength and delivery for an already chosen core
DELIVERY_STEP_MAX_NEW_TOKENS = 24
# ``stop_on_newline``: one answer line with several delivery tags is ~28-35 tokens; stops at EOS or first newline
STOP_ON_NEWLINE_MAX_NEW_TOKENS = 40


def _first_nonempty_line(text: str) -> str:
    """Only the first non-empty line, so continuation after an unstopped merged newline cannot leak into parsing."""
    for line in str(text).splitlines():
        if line.strip():
            return line.strip()
    return str(text).strip()


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / exp.sum()


def parse_logit_emotion_distribution(logits10: Sequence[float], baseline: Mapping[str, Any] | None = None,
                                     *, nonspeech_min: float = LOGIT_NONSPEECH_MIN) -> ModelOutput:
    """Map the next-token logits of the digits ``0..9`` to a prediction.

    ``probs10`` is the softmax over all ten digits. Digit 0 winning, or ``probs10[0] >= nonspeech_min``, means
    no speaking voice (core neutral, ``nonspeech``). Otherwise the softmax over digits 1..9 is the 9-class
    distribution ``scores``; ties go to the lower digit (``CORE_EMOTIONS`` order), so the result is deterministic.
    ``alt`` is the runner-up core when its probability reaches ``ALT_MIN_SCORE``.
    """
    logits = np.asarray([float(x) for x in logits10], dtype=np.float64)
    if logits.shape != (len(LOGIT_DIGIT_LABELS),) or not np.all(np.isfinite(logits)):
        return {"core": "unknown", "intensity": None, "delivery": [], "confidence": 0.0,
                "raw_output": f"bad_logits={list(logits10)!r}", "parse_failed": True, "nonspeech": False}
    probs10 = _softmax(logits)
    p_nonspeech = float(probs10[0])
    events = {"nonspeech": p_nonspeech, "speech": float(1.0 - p_nonspeech)}
    best10 = int(np.argmax(probs10))  # first maximum = lowest digit on ties
    if best10 == 0 or p_nonspeech >= nonspeech_min:
        return {"core": "neutral", "intensity": None, "delivery": [], "confidence": p_nonspeech,
                "raw_output": f"digit=0|p_nonspeech={p_nonspeech:.4f}", "parse_failed": False,
                "nonspeech": True, "events": events, "scores": {}}
    probs9 = _softmax(logits[1:])
    order = sorted(range(len(CORE_EMOTIONS)), key=lambda i: (-float(probs9[i]), i))
    best, runner = order[0], order[1]
    core = CORE_EMOTIONS[best]
    confidence = float(probs9[best])
    alt = CORE_EMOTIONS[runner] if float(probs9[runner]) >= ALT_MIN_SCORE else None
    intensity = None if core == "neutral" else intensity_from_baseline(baseline, confidence)
    return {"core": core, "alt": alt, "intensity": intensity, "delivery": [], "confidence": confidence,
            "scores": {c: float(p) for c, p in zip(CORE_EMOTIONS, probs9)}, "events": events,
            "raw_output": f"digit={best + 1}|p_nonspeech={p_nonspeech:.4f}", "parse_failed": False,
            "nonspeech": False}


# Wave 10A: VoxParadox-style multiple-choice prompts for IHP-Lab/Qwen2-Audio_PCLM_DPO.
# Source of VP_STEM: IHP-Lab/VoxParadox (`voxparadox.json`, all 200 `emotion_recognition` items share the exact
# question "How does the speaker feel in the recording?"). Upstream `_strip_mcq_options` cuts at "(A)" so the BERT
# PCLM gate sees only that training stem. DPO trains the model to emit "(A): text." where "(A" .. "(J" are each a
# single token (ids 4346..16368), so no artificial "(" prefill is used: we read "(A" .. "(J" directly at position 0.
VP_SYSTEM_PROMPT = "You are a helpful assistant."
VP_STEM = "How does the speaker feel in the recording?"
VP_PREFILL = ""
# vp4: the in-distribution 4-way VoxParadox emotion item; tokens "(A".."(D" -> canonical cores
VP4_OPTIONS: tuple[tuple[str, str, str], ...] = (
    ("A", "neutral", "neutral"), ("B", "joy", "happiness"), ("C", "sad", "sadness"), ("D", "anger", "anger"))
# vp_sink: the same stem with all ten sink classes; keyed by LOGIT_DIGIT_LABELS (letter order follows the text)
VP_SINK_OPTIONS: dict[str, tuple[str, str]] = {
    "nonspeech": ("A", "non-speech, music, or noise only (no human voice)"),
    "neutral": ("B", "neutral, calm, matter-of-fact, serious reporting, or ordinary conversation"),
    "sad": ("C", "sadness, grief, crying, or heartbreak"),
    "anger": ("D", "anger, fury, irritation, or sharp frustration"),
    "fear": ("E", "fear, panic, terror, or acute anxiety"),
    "joy": ("F", "joy, excitement, triumph, or warm happiness"),
    "surprise": ("G", "surprise, shock, confusion, questioning, or sarcasm"),
    "disgust": ("H", "disgust or revulsion"),
    "weary": ("I", "weariness, exhaustion, or resignation"),
    "amusement": ("J", "amusement, light laughter, or playful teasing"),
}


def _mcq_text(options: Sequence[tuple[str, str]]) -> str:
    return VP_STEM + "".join(f" ({letter}): {text}." for letter, text in sorted(options))


VP4_USER_PROMPT = _mcq_text([(letter, text) for letter, _, text in VP4_OPTIONS])
VP_SINK_USER_PROMPT = _mcq_text(list(VP_SINK_OPTIONS.values()))
# answer tokens in the order the parser expects: vp4 = "(A".."(D", vp_sink = LOGIT_DIGIT_LABELS order (I/J swapped
# against the alphabet, because the text lists weariness before amusement while the digits put amusement first)
VP_MCQ_LETTERS: dict[str, tuple[str, ...]] = {
    "vp4": tuple(f"({letter}" for letter, _, _ in VP4_OPTIONS),
    "vp_sink": tuple(f"({VP_SINK_OPTIONS[label][0]}" for label in LOGIT_DIGIT_LABELS),
}
VP_MCQ_USER_PROMPTS: dict[str, str] = {"vp4": VP4_USER_PROMPT, "vp_sink": VP_SINK_USER_PROMPT}


def _vp_mcq_prompts(mode: str) -> tuple[str, str, str, tuple[str, ...]]:
    """``(system prompt, user prompt, assistant prefill, answer letters in parser order)`` of a ``vp_mcq`` mode."""
    if mode not in VP_MCQ_USER_PROMPTS:
        raise ValueError(f"Unknown vp_mcq {mode!r}; known: {', '.join(VP_MCQ_USER_PROMPTS)}")
    return VP_SYSTEM_PROMPT, VP_MCQ_USER_PROMPTS[mode], VP_PREFILL, VP_MCQ_LETTERS[mode]


def parse_vp4_logit_distribution(logits4: Sequence[float], baseline: Mapping[str, Any] | None = None) -> ModelOutput:
    """Map the next-token logits of the letters ``A..D`` (vp4) to a prediction.

    Softmax over the four letters; A=neutral, B=joy, C=sad, D=anger, every other core scores 0. Ties go to the
    earlier letter. Intensity and ``alt`` follow ``parse_logit_emotion_distribution``; vp4 has no non-speech option.
    """
    logits = np.asarray([float(x) for x in logits4], dtype=np.float64)
    if logits.shape != (len(VP4_OPTIONS),) or not np.all(np.isfinite(logits)):
        return {"core": "unknown", "intensity": None, "delivery": [], "confidence": 0.0,
                "raw_output": f"bad_logits={list(logits4)!r}", "parse_failed": True, "nonspeech": False}
    probs = _softmax(logits)
    order = sorted(range(len(VP4_OPTIONS)), key=lambda i: (-float(probs[i]), i))
    best, runner = order[0], order[1]
    core = VP4_OPTIONS[best][1]
    confidence = float(probs[best])
    alt = VP4_OPTIONS[runner][1] if float(probs[runner]) >= ALT_MIN_SCORE else None
    scores = {c: 0.0 for c in CORE_EMOTIONS}
    scores.update({label: float(p) for (_, label, _), p in zip(VP4_OPTIONS, probs)})
    intensity = None if core == "neutral" else intensity_from_baseline(baseline, confidence)
    return {"core": core, "alt": alt, "intensity": intensity, "delivery": [], "confidence": confidence,
            "scores": scores, "events": {},
            "raw_output": f"letter={VP4_OPTIONS[best][0]}|p={confidence:.4f}", "parse_failed": False,
            "nonspeech": False}


def build_delivery_step_prompt(core: str) -> str:
    """Step-2 prompt: only strength and delivery tags for the emotion chosen in step 1."""
    return (
        f"The speaker's dominant emotion in this clip is {core}.\n"
        "int: its emotional strength, 1 = restrained/subtle, 2 = noticeable, 3 = strong/intense "
        "(strength, NOT loudness).\n"
        "del: delivery tags from exactly this list, comma separated, or none: "
        "whisper, shout, voice_break, laugh, breath, tense, sarcastic, hesitant, pleading, firm, face_only.\n"
        "Answer with ONE line only, no markdown, no explanation:\n"
        "int=<1-3>|del=<comma_tags_or_none>"
    )


def parse_delivery_step(text: str) -> tuple[int | None, list[str], list[str]] | None:
    """``(intensity 1..3 or None, delivery tags, rejected words)`` of a step-2 line; None when it is unusable.

    The line counts as parsed when it has a numeric ``int=`` or a ``del=`` field; a missing / non-numeric
    ``int`` gives intensity None (the caller falls back to the baseline estimate).
    """
    cleaned = re.sub(r"<think>.*?</think>", " ", str(text), flags=re.IGNORECASE | re.DOTALL)
    cleaned = _first_nonempty_line(cleaned).replace("`", " ").replace("*", " ")
    fields: dict[str, str] = {}
    for key, value in _KV_RE.findall(cleaned):
        fields.setdefault(_KEY_ALIASES[key.lower()], value.strip())
    match = re.search(r"\d+", fields.get("int", ""))
    if match is None and "del" not in fields:
        return None
    intensity = min(3, max(1, int(match.group()))) if match else None
    delivery, invalid = normalize_delivery(fields.get("del", ""))
    return intensity, delivery, invalid


def apply_delivery_step(out: ModelOutput, text: str, baseline: Mapping[str, Any] | None = None) -> ModelOutput:
    """Merge a step-2 line into a step-1 logit prediction; the core and scores never change.

    A malformed line keeps the baseline intensity and empty delivery, and never sets ``parse_failed``.
    """
    merged: ModelOutput = dict(out)  # type: ignore[assignment]
    parsed = parse_delivery_step(text)
    step = str(text).replace("\n", " ").strip()
    if parsed is None:
        merged["raw_output"] = f"{out.get('raw_output', '')}|step2_failed={step}"
        merged["delivery"] = []
        merged["intensity"] = intensity_from_baseline(baseline, out.get("confidence"))
        return merged
    merged["raw_output"] = f"{out.get('raw_output', '')}|step2={step}"
    intensity, delivery, invalid = parsed
    merged["intensity"] = (intensity if intensity is not None
                           else intensity_from_baseline(baseline, out.get("confidence")))
    merged["delivery"] = delivery
    if invalid:
        merged["invalid_tags"] = invalid
    return merged


# ---------------------------------------------------------------------------------------------------------------
# SenseVoice token parser

SENSEVOICE_EMOTIONS: dict[str, str | None] = {
    "HAPPY": "joy", "SAD": "sad", "ANGRY": "anger", "NEUTRAL": "neutral", "FEARFUL": "fear",
    "DISGUSTED": "disgust", "SURPRISED": "surprise", "EMO_UNKNOWN": None,
}
# FunASR 1.4.29 emits ONE event tag per utterance (``<|BGM|>`` and ``<|Speech|>`` never co-occur) and spells crying
# ``<|Cry|>``; ``Crying`` is accepted as well for older / other exports.
SENSEVOICE_EVENTS = ("Speech", "BGM", "Laughter", "Cry", "Crying", "Applause", "Sneeze", "Cough", "Breath",
                     "Event_UNK")
# native event → the lowercase keys the acoustic arm (AST groups) uses, so hybrid routing reads both alike
SENSEVOICE_EVENT_KEYS: dict[str, str] = {"Laughter": "laugh", "Cry": "cry", "Crying": "cry", "Breath": "sigh"}
SENSEVOICE_CONFIDENCE = 0.7  # SenseVoice emits tokens, not probabilities
SENSEVOICE_UNKNOWN_CONFIDENCE = 0.3
_TOKEN_RE = re.compile(r"<\|([^|>]+)\|>")


def parse_sensevoice_tokens(text: str, baseline: Mapping[str, Any] | None = None) -> ModelOutput:
    """Map raw SenseVoice tags (before ``rich_transcription_postprocess``) to a canonical prediction.

    Several segments vote by count (first wins ties). ``<|Laughter|>`` adds ``laugh`` and turns a neutral voice
    into amusement; ``<|Cry|>`` / ``<|Crying|>`` adds ``voice_break``. The clip is non-speech when SenseVoice says
    ``<|nospeech|>``, or tags ``<|BGM|>`` and no dialogue text remains after stripping the tags (BGM with words is
    speech over music). ``events`` carries both the native tag names and the normalized keys ``laugh``, ``cry``,
    ``sigh``, ``music``, ``speech``.
    """
    tokens = _TOKEN_RE.findall(text or "")
    dialogue_text = _TOKEN_RE.sub(" ", text or "").strip()
    emotion_tokens = [t for t in tokens if t in SENSEVOICE_EMOTIONS]
    event_tokens = {t for t in tokens if t in SENSEVOICE_EVENTS}
    counts = Counter(emotion_tokens)
    known = [t for t in emotion_tokens if SENSEVOICE_EMOTIONS[t] is not None]
    chosen = max(known, key=lambda t: (counts[t], -known.index(t))) if known else None
    core = SENSEVOICE_EMOTIONS[chosen] if chosen else "neutral"
    confidence = SENSEVOICE_CONFIDENCE if chosen else SENSEVOICE_UNKNOWN_CONFIDENCE
    crying = bool({"Cry", "Crying"} & event_tokens)
    delivery: set[str] = set()
    if "Laughter" in event_tokens:
        delivery.add("laugh")
        if core == "neutral":
            core = "amusement"
    if crying:
        delivery.add("voice_break")
    if "Breath" in event_tokens:
        delivery.add("breath")
    nonspeech = "nospeech" in tokens or ("BGM" in event_tokens and not dialogue_text)
    events = {name: (1.0 if name in event_tokens else 0.0) for name in SENSEVOICE_EVENTS}
    for native, key in SENSEVOICE_EVENT_KEYS.items():
        events[key] = max(events.get(key, 0.0), events[native])
    events["music"] = 1.0 if "BGM" in event_tokens else 0.0
    events["speech"] = 0.0 if nonspeech else 1.0
    if nonspeech:
        core, delivery = "neutral", set()
    if core == "neutral":
        intensity = None
    elif core == "amusement" and chosen in (None, "NEUTRAL"):
        intensity = 1
    else:
        intensity = intensity_from_baseline(baseline)
    total = sum(counts.values()) or 1
    native = {token: counts[token] / total for token in SENSEVOICE_EMOTIONS if counts[token]}
    scores = {}
    for token, share in native.items():
        mapped = SENSEVOICE_EMOTIONS[token]
        if mapped:
            scores[mapped] = scores.get(mapped, 0.0) + share
    return {"core": core, "intensity": intensity, "delivery": [t for t in DELIVERY_TAGS if t in delivery],
            "confidence": confidence, "scores": scores, "native_scores": native, "events": events,
            "raw_output": text or "", "parse_failed": not tokens, "nonspeech": nonspeech}


# ---------------------------------------------------------------------------------------------------------------
# emotion2vec score mapper

EMOTION2VEC_MAP = {
    "angry": "anger", "disgusted": "disgust", "fearful": "fear", "happy": "joy", "neutral": "neutral",
    "other": "neutral", "sad": "sad", "surprised": "surprise", "unknown": "neutral", "<unk>": "neutral",
}


def map_emotion2vec_scores(labels: Sequence[str], scores: Sequence[float],
                           baseline: Mapping[str, Any] | None = None) -> ModelOutput:
    """Collapse the 9-class emotion2vec vector into canonical cores (``other``/``unknown`` → neutral).

    Labels may be bilingual (``生气/angry``); the native vector is kept in ``native_scores``.
    """
    if len(labels) != len(scores) or not labels:
        raise ValueError("emotion2vec labels and scores differ in length or are empty")
    native: dict[str, float] = {}
    per_core: dict[str, float] = {}
    for label, score in zip(labels, scores):
        name = str(label).split("/")[-1].strip().lower()
        value = _finite(score) or 0.0
        native[name] = native.get(name, 0.0) + value
        core = EMOTION2VEC_MAP.get(name, "neutral")
        per_core[core] = per_core.get(core, 0.0) + value
    total = sum(per_core.values())
    if total > 0:
        per_core = {k: min(1.0, max(0.0, v / total)) for k, v in per_core.items()}
    ordered = sorted(per_core.items(), key=lambda kv: (-kv[1], CORE_EMOTIONS.index(kv[0])))
    core, top = ordered[0]
    intensity = None if core == "neutral" else intensity_from_baseline(baseline, fallback_prob=top)
    return {"core": core, "intensity": intensity, "delivery": [], "confidence": float(top),
            "scores": dict(sorted(per_core.items())), "native_scores": native, "parse_failed": False}


# ---------------------------------------------------------------------------------------------------------------
# cached acoustic mapping (audeering ADV + AST AudioSet classes)

AST_EVENT_GROUPS: dict[str, tuple[str, ...]] = {
    "whisper": ("Whispering",),
    "shout": ("Shout", "Yell", "Screaming", "Bellow", "Children shouting"),
    "cry": ("Crying, sobbing", "Wail, moan", "Baby cry, infant cry"),
    "laugh": ("Laughter", "Giggle", "Chuckle, chortle", "Snicker", "Belly laugh", "Baby laughter"),
    "sigh": ("Sigh",),
    "gasp": ("Gasp",),
    "groan": ("Groan",),
    "music": ("Music",),
    "speech": ("Speech", "Conversation", "Narration, monologue", "Male speech, man speaking",
               "Female speech, woman speaking"),
    "crowd": ("Crowd", "Cheering", "Applause", "Chatter"),
}
EVENT_TAG_MIN = 0.30
# (arousal, dominance, valence) prototypes of the audeering msp-dim space (about 0..1, neutral near .5).
# Hand-set starting points, not fitted on our data.
ADV_PROTOTYPES: dict[str, tuple[float, float, float]] = {
    "neutral": (0.50, 0.50, 0.50), "sad": (0.32, 0.35, 0.28), "anger": (0.80, 0.70, 0.25),
    "fear": (0.75, 0.38, 0.28), "joy": (0.75, 0.60, 0.72), "surprise": (0.75, 0.50, 0.50),
    "disgust": (0.50, 0.60, 0.28), "amusement": (0.65, 0.55, 0.72), "weary": (0.28, 0.35, 0.42),
}
ADV_TEMPERATURE = 0.02
EVENT_WEIGHT = 0.6


def group_ast_events(class_probs: Mapping[str, float]) -> dict[str, float]:
    """Group maxima (``whisper``, ``shout``, ...) plus every class-level probability as ``ast:<label>``."""
    lookup = {str(k).strip().lower(): float(v) for k, v in class_probs.items()}
    events: dict[str, float] = {}
    for group, labels in AST_EVENT_GROUPS.items():
        values = [lookup[label.lower()] for label in labels if label.lower() in lookup]
        events[group] = max(values) if values else 0.0
        for label in labels:
            if label.lower() in lookup:
                events[f"ast:{label}"] = lookup[label.lower()]
    return events


def map_acoustic_emotion(arousal: float | None, dominance: float | None, valence: float | None,
                         events: Mapping[str, float], baseline: Mapping[str, Any] | None = None) -> ModelOutput:
    """Soft prototype match in ADV space, nudged by AudioSet events (laughter → amusement, crying → sad).

    Uncalibrated baseline arm: it exists to measure how far continuous acoustics alone get.
    """
    a, d, v = (_finite(x) for x in (arousal, dominance, valence))
    delivery: set[str] = set()
    ev = {k: float(events.get(k, 0.0)) for k in AST_EVENT_GROUPS}
    if ev["whisper"] >= EVENT_TAG_MIN:
        delivery.add("whisper")
    if ev["shout"] >= EVENT_TAG_MIN or (_finite((baseline or {}).get("z_rms")) or 0.0) >= 2.5:
        delivery.add("shout")
    if ev["laugh"] >= EVENT_TAG_MIN:
        delivery.add("laugh")
    if ev["cry"] >= EVENT_TAG_MIN:
        delivery.add("voice_break")
    if max(ev["sigh"], ev["gasp"]) >= EVENT_TAG_MIN:
        delivery.add("breath")
    if a is None or d is None or v is None:
        proto = {core: (1.0 if core == "neutral" else 0.0) for core in CORE_EMOTIONS}
    else:
        logits = np.array([-((a - pa) ** 2 + (d - pd) ** 2 + (v - pv) ** 2) / ADV_TEMPERATURE
                           for pa, pd, pv in ADV_PROTOTYPES.values()])
        weights = np.exp(logits - logits.max())
        proto = dict(zip(ADV_PROTOTYPES, (weights / weights.sum()).tolist()))
    boost = {core: 0.0 for core in CORE_EMOTIONS}
    boost["amusement"] = ev["laugh"]
    boost["sad"] = ev["cry"]
    boost["surprise"] = ev["gasp"] * 0.5
    boost["weary"] = ev["sigh"] * 0.5
    strength = min(1.0, max(boost.values()) * EVENT_WEIGHT / 0.6) if max(boost.values()) > 0 else 0.0
    total_boost = sum(boost.values())
    scores = {core: (1 - strength) * proto[core] + (strength * boost[core] / total_boost if total_boost else 0.0)
              for core in CORE_EMOTIONS}
    norm = sum(scores.values()) or 1.0
    scores = {k: min(1.0, max(0.0, s / norm)) for k, s in scores.items()}
    core = max(CORE_EMOTIONS, key=lambda c: (scores[c], -CORE_EMOTIONS.index(c)))
    if core == "neutral":
        intensity = None
    else:
        from_z = intensity_from_baseline(baseline) if baseline else 1
        from_a = 1 if a is None or abs(a - 0.5) < 0.2 else 2 if abs(a - 0.5) < 0.35 else 3
        intensity = max(from_z, from_a)
    return {"core": core, "intensity": intensity, "delivery": [t for t in DELIVERY_TAGS if t in delivery],
            "confidence": float(scores[core]), "scores": scores, "events": dict(events),
            "arousal": a, "dominance": d, "valence": v, "parse_failed": False}


# ---------------------------------------------------------------------------------------------------------------
# prediction finalisation (guards + canonical record)


def is_nonspeech(out: Mapping[str, Any]) -> bool:
    """The model says there is no speaking voice, or music is strong while speech is nearly absent."""
    if out.get("nonspeech"):
        return True
    events = out.get("events") or {}
    music, speech = _finite(events.get("music")), _finite(events.get("speech"))
    return music is not None and speech is not None and music >= MUSIC_GUARD_MIN and speech < SPEECH_GUARD_MAX


def _clean_scores(scores: Mapping[str, Any] | None) -> dict[str, float]:
    clean = {}
    for key, value in (scores or {}).items():
        number = _finite(value)
        if key in CORE_EMOTIONS and number is not None:
            clean[key] = min(1.0, max(0.0, number))
    return clean


def _clean_floats(values: Mapping[str, Any] | None) -> dict[str, float]:
    return {str(k): float(v) for k, v in (values or {}).items() if _finite(v) is not None}


def finalize_prediction(clip: Mapping[str, Any], out: Mapping[str, Any], *, min_confidence: float = 0.0,
                        apply_base_guards: bool = False, latency_ms: float = 0.0) -> dict[str, Any]:
    """Validate an adapter output and pass it through ``apply_guards``; ``raw`` keeps the unguarded output.

    An unparseable output (``parse_failed`` or a core outside the vocabulary) becomes core ``unknown`` with
    confidence 0: ``apply_guards`` then abstains with ``low_confidence`` (final neutral), while ``raw.core`` stays
    ``unknown`` and ``raw.parse_failed`` true, so it is never scored as a correct neutral.
    """
    parse_failed = bool(out.get("parse_failed"))
    core = out.get("core")
    if core not in CORE_EMOTIONS:
        parse_failed = True
    if parse_failed:
        core = "unknown"
    delivery = [t for t in DELIVERY_TAGS if t in set(out.get("delivery") or [])]
    if core in ("neutral", "unknown"):
        intensity = None
    else:
        level = out.get("intensity")
        intensity = min(3, max(1, int(level))) if isinstance(level, (int, float)) and math.isfinite(level) else 1
    confidence = _finite(out.get("confidence"))
    confidence = 0.0 if confidence is None or parse_failed else min(1.0, max(0.0, confidence))
    scores = _clean_scores(out.get("scores"))
    alt = out.get("alt")
    if alt not in CORE_EMOTIONS or alt == core:
        alt = None
    if alt is None and scores:
        ranked = sorted(((s, c) for c, s in scores.items() if c != core), key=lambda sc: (-sc[0], sc[1]))
        if ranked and ranked[0][0] >= ALT_MIN_SCORE:
            alt = ranked[0][1]
    base_guards = [g for g in GUARD_REASONS if g in set(clip.get("base_guards") or [])]
    nonspeech = is_nonspeech(out)
    guards = (["music"] if nonspeech else []) + (base_guards if apply_base_guards else [])
    pred: dict[str, Any] = dict(apply_guards(core, intensity, delivery, confidence, guards, min_confidence,
                                             cue=int(clip.get("cue", 0)), alt=alt, scores=scores))
    pred["raw"] = {
        **pred["raw"],
        "intensity": intensity,
        "delivery": delivery,
        "events": _clean_floats(out.get("events")),
        "native_scores": _clean_floats(out.get("native_scores")),
        "arousal": _finite(out.get("arousal")),
        "dominance": _finite(out.get("dominance")),
        "valence": _finite(out.get("valence")),
        "raw_output": str(out.get("raw_output") or ""),
        "parse_failed": parse_failed,
        "nonspeech": nonspeech,
        "base_guards": base_guards,
    }
    if out.get("invalid_tags"):
        pred["raw"]["invalid_tags"] = list(out["invalid_tags"])
    pred["latency_ms"] = round(float(latency_ms), 3)
    return pred


# ---------------------------------------------------------------------------------------------------------------
# adapters


@dataclass(frozen=True)
class ArmSpec:
    """One benchmark arm: a model plus how it is fed."""

    arm_id: str
    model_id: str
    adapter: str  # class name in ``ADAPTERS``
    modalities: tuple[str, ...] = ("audio",)
    audio_mode: str = "target"
    uses_text: bool = False
    use_images: bool = False
    env: str = "emo_det_env"
    options: Mapping[str, Any] = field(default_factory=dict)


class EmotionAdapter:
    """Base adapter: ``load()`` once, ``predict(clip)`` per clip, ``close()`` to free memory."""

    def __init__(self, spec: ArmSpec, device: str = "cuda") -> None:
        self.spec = spec
        self.device = device

    def load(self) -> None:  # pragma: no cover - overridden
        pass

    def predict(self, clip: Mapping[str, Any]) -> ModelOutput:  # pragma: no cover - overridden
        raise NotImplementedError

    def close(self) -> None:
        for name in ("model", "processor", "_model", "_ast", "_extractor", "_adv"):
            if hasattr(self, name):
                setattr(self, name, None)
        import gc

        gc.collect()
        torch = _torch()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _missing(package: str, hint: str) -> RuntimeError:
    return RuntimeError(f"{package} is not installed in this environment; {hint}")


class CachedAcousticAdapter(EmotionAdapter):
    """audeering wav2vec2 msp-dim (arousal / dominance / valence) + AST AudioSet class probabilities."""

    ast_model_id = "MIT/ast-finetuned-audioset-10-10-0.4593"

    def load(self) -> None:
        import torch
        from transformers import ASTForAudioClassification, AutoFeatureExtractor

        from stt.voice_profile import EmotionEstimator

        self._adv = EmotionEstimator(device=self.device, model_name=self.spec.model_id)
        self._adv.load()
        self._extractor = AutoFeatureExtractor.from_pretrained(self.ast_model_id)
        self._ast = ASTForAudioClassification.from_pretrained(self.ast_model_id).to(self.device).eval()
        id2label = dict(self._ast.config.id2label)
        wanted = {label.lower() for labels in AST_EVENT_GROUPS.values() for label in labels}
        self._indexes = {str(name): int(i) for i, name in id2label.items() if str(name).strip().lower() in wanted}
        self._torch = torch

    def predict(self, clip: Mapping[str, Any]) -> ModelOutput:
        audio = load_wav(clip_audio_path(clip, self.spec.audio_mode))
        arousal, dominance, valence = self._adv.predict(audio, SAMPLE_RATE)
        limit = 10 * SAMPLE_RATE
        if len(audio) > limit:
            start = (len(audio) - limit) // 2
            audio = audio[start:start + limit]
        inputs = self._extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self._torch.inference_mode():
            probs = self._torch.sigmoid(self._ast(**inputs).logits.float())[0].cpu().numpy()
        class_probs = {name: float(probs[i]) for name, i in self._indexes.items()}
        events = group_ast_events(class_probs)
        return map_acoustic_emotion(arousal, dominance, valence, events, clip.get("baseline"))


def _funasr_model(model_id: str, device: str, **kwargs: Any) -> Any:
    try:
        from funasr import AutoModel
    except ImportError as exc:
        raise _missing("funasr", "run `uv pip install funasr` in the arm's env") from exc
    return AutoModel(model=model_id, disable_update=True, device=device, **kwargs)


class SenseVoiceAdapter(EmotionAdapter):
    """FunAudioLLM/SenseVoiceSmall; reads the raw emotion / event tags before rich post-processing."""

    def load(self) -> None:
        self._model = _funasr_model(self.spec.model_id, self.device, hub="hf", trust_remote_code=False)

    def predict(self, clip: Mapping[str, Any]) -> ModelOutput:
        res = self._model.generate(input=clip_audio_path(clip, self.spec.audio_mode), cache={}, language="auto",
                                   use_itn=False, ban_emo_unk=False)
        text = " ".join(str(item.get("text", "")) for item in res)
        return parse_sensevoice_tokens(text, clip.get("baseline"))


class Emotion2VecAdapter(EmotionAdapter):
    """emotion2vec+ (base / large): the full 9-class utterance vector."""

    def load(self) -> None:
        self._model = _funasr_model(self.spec.model_id, self.device, hub="hf")

    def predict(self, clip: Mapping[str, Any]) -> ModelOutput:
        res = self._model.generate(clip_audio_path(clip, self.spec.audio_mode), granularity="utterance",
                                   extract_embedding=False)
        item = res[0]
        scores = [float(x) for x in np.asarray(item["scores"]).reshape(-1)]
        return map_emotion2vec_scores(list(item["labels"]), scores, clip.get("baseline"))


def greedy_config(model: Any, max_new_tokens: int = MAX_NEW_TOKENS) -> Any:
    """A copy of the model's generation config with sampling switched off and sampling knobs cleared."""
    config = copy.deepcopy(model.generation_config)
    config.do_sample = False
    config.num_beams = 1
    config.max_new_tokens = max_new_tokens
    for knob in ("temperature", "top_p", "top_k", "min_p", "typical_p"):
        if hasattr(config, knob):
            setattr(config, knob, None)
    return config


def move_inputs(inputs: Mapping[str, Any], device: str, dtype: Any = None) -> dict[str, Any]:
    """Tensors to ``device``; floating tensors also to ``dtype`` (bf16 models), ids stay integer."""
    moved = {}
    for key, value in inputs.items():
        if hasattr(value, "to"):
            value = value.to(device)
            if dtype is not None and getattr(value, "is_floating_point", lambda: False)():
                value = value.to(dtype)
        moved[key] = value
    return moved


class ChatLLMAdapter(EmotionAdapter):
    """Shared greedy generation + parsing for audio / omni chat LLMs."""

    model: Any = None
    processor: Any = None

    def _encode(self, clip: Mapping[str, Any]) -> dict[str, Any]:  # pragma: no cover - overridden
        raise NotImplementedError

    def _prompt(self, clip: Mapping[str, Any]) -> str:
        return build_llm_user_prompt(clip, with_images=self.spec.use_images, with_text=self.spec.uses_text)

    def _decode(self, ids: Any) -> str:
        decoder = getattr(self.processor, "batch_decode", None) or self.processor.tokenizer.batch_decode
        return str(decoder(ids, skip_special_tokens=True)[0]).strip()

    def predict(self, clip: Mapping[str, Any]) -> ModelOutput:
        import torch

        inputs = move_inputs(self._encode(clip), self._input_device(), getattr(self.model, "dtype", None))
        with torch.inference_mode():
            out = self.model.generate(**inputs, generation_config=greedy_config(self.model))
        new = out[:, inputs["input_ids"].shape[1]:]
        return parse_llm_emotion_response(self._decode(new))

    def _input_device(self) -> str:
        return str(getattr(self.model, "device", self.device))

    def _option(self, name: str, default: Any = None) -> Any:
        return (self.spec.options or {}).get(name, default)

    def _tokenizer(self) -> Any:
        return getattr(self.processor, "tokenizer", self.processor)

    def _single_token_id(self, text: str) -> int:
        ids = list(self._tokenizer().encode(text, add_special_tokens=False))
        if len(ids) != 1:
            raise RuntimeError(f"{self.spec.arm_id}: {text!r} is not a single token ({ids})")
        return int(ids[0])

    # modules kept in full precision under 4-bit NF4: the audio / vision encoders carry the prosody cues
    bnb_skip_modules: tuple[str, ...] = ()

    def _bnb_4bit(self) -> Any:
        import torch
        from transformers import BitsAndBytesConfig

        try:
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise _missing("bitsandbytes", "run `uv pip install bitsandbytes` for 4-bit arms") from exc
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
                                  llm_int8_skip_modules=list(self.bnb_skip_modules) or None)

    def _device_map(self) -> Any:
        return {"": 0} if self.device.startswith("cuda") else {"": "cpu"}


class Gemma4Adapter(ChatLLMAdapter):
    """google/gemma-4-E2B-it: audio, optional 3 keyframes and transcript; thinking disabled."""

    def load(self) -> None:
        import torch
        from transformers import AutoProcessor, Gemma4ForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(self.spec.model_id)
        self.model = Gemma4ForConditionalGeneration.from_pretrained(
            self.spec.model_id, torch_dtype=torch.bfloat16).to(self.device).eval()

    def _encode(self, clip: Mapping[str, Any]) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "audio", "audio": load_wav(clip_audio_path(
            clip, self.spec.audio_mode))}]
        if self.spec.use_images:
            content += [{"type": "image", "image": image} for image in load_frames(clip)]
        content.append({"type": "text", "text": LLM_SYSTEM_PROMPT + "\n\n" + self._prompt(clip)})
        messages = [{"role": "user", "content": content}]
        return dict(self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            enable_thinking=False))


class VoxtralAdapter(ChatLLMAdapter):
    """mistralai/Voxtral-Mini-3B-2507: audio (+ transcript) chat; instructions go into the user turn."""

    def load(self) -> None:
        import torch
        from transformers import AutoProcessor, VoxtralForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(self.spec.model_id)
        self.model = VoxtralForConditionalGeneration.from_pretrained(
            self.spec.model_id, torch_dtype=torch.bfloat16).to(self.device).eval()

    def _encode(self, clip: Mapping[str, Any]) -> dict[str, Any]:
        messages = [{"role": "user", "content": [
            {"type": "audio", "path": clip_audio_path(clip, self.spec.audio_mode)},
            {"type": "text", "text": LLM_SYSTEM_PROMPT + "\n\n" + self._prompt(clip)},
        ]}]
        return dict(self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt"))


class QwenOmniAdapter(ChatLLMAdapter):
    """Qwen/Qwen2.5-Omni-7B Thinker only (no Talker), 4-bit NF4 unless the model id is a GPTQ checkpoint.

    ``spec.options`` (all optional; without them the arm behaves as before):

    * ``max_image_side``: shrink each keyframe to fit this square box (e.g. 336) before encoding;
    * ``frame_keys``: which keyframes to send (default ``("start", "mid", "end")``);
    * ``stop_on_newline``: stop greedy generation at ``<|im_end|>`` or the first newline (the Thinker's own
      ``eos_token_id`` is None, so it otherwise fills all ``MAX_NEW_TOKENS``), with at most
      ``STOP_ON_NEWLINE_MAX_NEW_TOKENS`` new tokens;
    * ``logit_mode``: no generation; one forward pass scores the ten single-token digits ``0..9``
      and ``parse_logit_emotion_distribution`` turns them into a calibrated distribution. The prompt comes from
      ``logit_prompts(spec.use_images, logit_prompt)``: with images ``LOGIT_TASK_PROMPT`` (unchanged), without
      them an audio-only system and task prompt that never mention faces;
    * ``logit_prompt`` (with ``logit_mode``): ``"default"``, ``"sink"`` (unclear / mixed feelings to digit 6) or
      ``"sink_v2"`` (also firm, dramatic and distorted non-hostile speech to digit 6);
    * ``anger_gate`` (with ``logit_mode``): ``"binary"`` or ``"style"``; a step-1 anger with confidence at least
      ``anger_gate_min_conf`` gets one more 1-token forward pass on the same clip (``apply_anger_gate``) and is
      turned into neutral below ``anger_gate_threshold``;
    * ``text_only_probe`` (with ``logit_mode``, ``audio_mode="none"``): no audio and no images, only the target
      line (``LOGIT_SINK_TEXT_ONLY_PROMPT``), to measure how much the words alone push each emotion;
    * ``audio_transform``: ``"lp500"``, ``"rev80"`` or ``"rev120"`` (``apply_audio_transform``) hides the words
      of the loaded clip before encoding; pair it with ``logit_prompt="sink_mumble"``;
    * ``two_step_delivery`` (with ``logit_mode``): for an emotional, speaking clip, a second short greedy line
      ``int=<1-3>|del=<tags>`` given the chosen core; a malformed line keeps the baseline intensity.
    """

    bnb_skip_modules = ("audio_tower", "visual", "multi_modal_projector")

    def load(self) -> None:
        import torch
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(self.spec.model_id)
        kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": self._device_map()}
        if "gptq" not in self.spec.model_id.lower() and self.device.startswith("cuda"):
            kwargs["quantization_config"] = self._bnb_4bit()
        try:
            from transformers import Qwen2_5OmniThinkerForConditionalGeneration

            self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(self.spec.model_id, **kwargs)
        except (ValueError, OSError, KeyError) as exc:  # checkpoint keys prefixed with "thinker."
            log.info("thinker-only load failed (%s); loading the full model and dropping the talker", exc)
            from transformers import Qwen2_5OmniForConditionalGeneration

            full = Qwen2_5OmniForConditionalGeneration.from_pretrained(self.spec.model_id,
                                                                       enable_audio_output=False, **kwargs)
            self.model = full.thinker
        self.model.eval()

    # --- options ---------------------------------------------------------------------------------------------

    def _frames(self, clip: Mapping[str, Any]) -> list[Any]:
        if not self.spec.use_images:
            return []
        raw_keys = self._option("frame_keys")
        if isinstance(raw_keys, str):
            raise TypeError(f"{self.spec.arm_id}: frame_keys must be a sequence, not str ({raw_keys!r})")
        keys = tuple(raw_keys or FRAME_KEYS)
        return load_frames(clip, keys, self._option("max_image_side"))

    def _prompt(self, clip: Mapping[str, Any]) -> str:
        if not self._option("logit_mode"):
            return super()._prompt(clip)
        if self._option("text_only_probe"):
            self._check_text_only()
            return build_text_only_prompt(clip)
        if self.spec.uses_text:
            raise ValueError(f"{self.spec.arm_id}: logit_mode does not support uses_text=True")
        _, task = logit_prompts(bool(self.spec.use_images), self._option("logit_prompt", "default"))
        parts = []
        if self.spec.use_images:
            parts.append("The images are keyframes of the clip; the speaker may be visible.")
        parts.append(task)
        return "\n\n".join(parts)

    def _system_prompt(self) -> str:
        """The audio-only digit arms get a system prompt without faces; every other arm keeps the old one."""
        if self._option("logit_mode"):
            if self._option("text_only_probe"):
                return LOGIT_TEXT_ONLY_SYSTEM_PROMPT
            return logit_prompts(bool(self.spec.use_images), self._option("logit_prompt", "default"))[0]
        return LLM_SYSTEM_PROMPT

    def _check_text_only(self) -> None:
        if not self._option("logit_mode") or self.spec.use_images or self.spec.audio_mode != "none":
            raise ValueError(f"{self.spec.arm_id}: text_only_probe needs logit_mode, audio_mode='none' and no images")

    # --- tokens ----------------------------------------------------------------------------------------------

    def _stop_token_ids(self) -> list[int]:
        """``<|im_end|>``, ``"\\n"``, plus any single-token merged newlines (``"\\n\\n"``, ``" \\n"``)."""
        im_end = self._tokenizer().convert_tokens_to_ids("<|im_end|>")
        if not isinstance(im_end, int) or im_end < 0:
            raise RuntimeError(f"{self.spec.arm_id}: tokenizer has no <|im_end|> token")
        stop_ids = [int(im_end), self._single_token_id("\n")]
        for extra in ("\n\n", " \n"):
            ids = list(self._tokenizer().encode(extra, add_special_tokens=False))
            if len(ids) == 1 and int(ids[0]) not in stop_ids:
                stop_ids.append(int(ids[0]))
        return stop_ids

    def _digit_token_ids(self) -> list[int]:
        return [self._single_token_id(str(d)) for d in range(len(LOGIT_DIGIT_LABELS))]

    def _generation_config(self, max_new_tokens: int | None = None, *, stop_on_newline: bool = False) -> Any:
        if stop_on_newline:
            config = greedy_config(self.model, max_new_tokens or STOP_ON_NEWLINE_MAX_NEW_TOKENS)
            config.eos_token_id = self._stop_token_ids()
            return config
        return greedy_config(self.model, max_new_tokens or MAX_NEW_TOKENS)

    # --- encoding / prediction -------------------------------------------------------------------------------

    def _encode(self, clip: Mapping[str, Any], prompt: str | None = None) -> dict[str, Any]:
        if self._option("text_only_probe"):
            self._check_text_only()
            conversation = [{"role": "system", "content": [{"type": "text", "text": self._system_prompt()}]},
                            {"role": "user", "content": [{"type": "text",
                                                          "text": prompt if prompt is not None
                                                          else self._prompt(clip)}]}]
            text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
            return dict(self.processor(text=text, return_tensors="pt", padding=True))
        path = clip_audio_path(clip, self.spec.audio_mode)
        images = self._frames(clip)
        content: list[dict[str, Any]] = [{"type": "audio", "audio": path}]
        content += [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": prompt if prompt is not None else self._prompt(clip)})
        conversation = [{"role": "system", "content": [{"type": "text", "text": self._system_prompt()}]},
                        {"role": "user", "content": content}]
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        wav = load_wav(path)
        transform = self._option("audio_transform")
        if transform:
            wav = apply_audio_transform(wav, str(transform))
        return dict(self.processor(text=text, audio=[wav], images=images or None,
                                   return_tensors="pt", padding=True))

    def _generate_text(self, clip: Mapping[str, Any], config: Any, prompt: str | None = None) -> str:
        import torch

        inputs = move_inputs(self._encode(clip, prompt), self._input_device(), getattr(self.model, "dtype", None))
        with torch.inference_mode():
            out = self.model.generate(**inputs, generation_config=config)
        return self._decode(out[:, inputs["input_ids"].shape[1]:])

    def _predict_logits(self, clip: Mapping[str, Any]) -> ModelOutput:
        import torch

        digit_ids = self._digit_token_ids()
        inputs = move_inputs(self._encode(clip), self._input_device(), getattr(self.model, "dtype", None))
        with torch.inference_mode():
            out = self.model(**inputs, use_cache=False)
        logits10 = out.logits[0, -1, digit_ids].float().cpu().tolist()
        del out, inputs
        pred = parse_logit_emotion_distribution(logits10, clip.get("baseline"))
        gate = self._option("anger_gate")
        if (gate and not pred.get("parse_failed") and not pred.get("nonspeech") and pred.get("core") == "anger"
                and float(pred.get("confidence") or 0.0) >= float(self._option("anger_gate_min_conf",
                                                                                ANGER_GATE_DEFAULT_MIN_CONF))):
            pred = self._run_anger_gate(clip, pred, str(gate))
        if (self._option("two_step_delivery") and not pred.get("parse_failed") and not pred.get("nonspeech")
                and pred.get("core") != "neutral"):
            config = self._generation_config(DELIVERY_STEP_MAX_NEW_TOKENS, stop_on_newline=True)
            line = self._generate_text(clip, config, build_delivery_step_prompt(str(pred["core"])))
            pred = apply_delivery_step(pred, line, clip.get("baseline"))
        return pred

    def _run_anger_gate(self, clip: Mapping[str, Any], pred: ModelOutput, mode: str) -> ModelOutput:
        """One deterministic 1-token forward pass of the anger verifier on the same clip (no ``generate()``)."""
        import torch

        prompt, n = anger_gate_prompt(mode)
        threshold = float(self._option("anger_gate_threshold", ANGER_GATE_DEFAULT_THRESHOLD[mode]))
        gate_ids = [self._single_token_id(str(d)) for d in range(n)]
        inputs = move_inputs(self._encode(clip, prompt), self._input_device(), getattr(self.model, "dtype", None))
        with torch.inference_mode():
            out = self.model(**inputs, use_cache=False)
        logits = out.logits[0, -1, gate_ids].float().cpu().tolist()
        del out, inputs
        return apply_anger_gate(pred, logits, mode, threshold)

    def predict(self, clip: Mapping[str, Any]) -> ModelOutput:
        if self._option("logit_mode"):
            return self._predict_logits(clip)
        stop = bool(self._option("stop_on_newline"))
        config = self._generation_config(stop_on_newline=stop)
        text = self._generate_text(clip, config)
        return parse_llm_emotion_response(_first_nonempty_line(text) if stop else text)


PCLM_PREFIXES = ("pclm.", "sound_mid_mm_projectors.")
PCLM_HINT = ("IHP-Lab/Qwen2-Audio_PCLM_DPO needs the upstream PCLM modelling code: stock "
             "Qwen2AudioForConditionalGeneration silently drops its pclm.* / sound_mid_mm_projectors.* weights. "
             "Set PCLM_REPO=<repo path> and PCLM_MODEL_CLASS=<module>:<Class> (a from_pretrained model class that "
             "owns those modules), e.g. PCLM_REPO=models/voxparadox "
             "PCLM_MODEL_CLASS=qwen2audio.modeling_qwen2audio:Qwen2AudioForConditionalGeneration")


def has_pclm_weights(parameter_names: Sequence[str]) -> bool:
    """True when the loaded model owns PCLM modules (any name with a ``pclm.`` / ``sound_mid_mm_projectors.`` part)."""
    return any(f".{prefix}" in f".{name}" for name in parameter_names for prefix in PCLM_PREFIXES)


def _load_pclm_class() -> Any:
    """The PCLM model class from ``PCLM_REPO`` + ``PCLM_MODEL_CLASS``; raises (fail closed) when not configured."""
    repo, target = os.environ.get("PCLM_REPO"), os.environ.get("PCLM_MODEL_CLASS")
    if not repo or not target or ":" not in target:
        raise RuntimeError(f"qwen2_audio_dpo refused: {PCLM_HINT}")
    if not Path(repo).is_dir():
        raise RuntimeError(f"qwen2_audio_dpo refused: PCLM_REPO={repo} is not a folder; {PCLM_HINT}")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    module_name, class_name = target.split(":", 1)
    try:
        import importlib

        return getattr(importlib.import_module(module_name), class_name)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(f"qwen2_audio_dpo refused: cannot import {target} from {repo}; {PCLM_HINT}") from exc


PCLM_BNB_SKIP_MODULES = ("audio_tower", "multi_modal_projector", "pclm", "sound_mid_mm_projectors")


def _pclm_compat_class(pclm_class: Any) -> Any:
    """A subclass of the upstream PCLM model class that loads under transformers 5.x.

    * ``Qwen2AudioConfig`` has no ``pad_token_id`` in 5.x, while the upstream ``__init__`` reads it;
    * 5.x calls ``tie_weights(missing_keys=..., recompute_mapping=...)``, the upstream override takes no arguments.
    """

    class PCLMCompat(pclm_class):  # type: ignore[misc, valid-type]
        def __init__(self, config: Any, *args: Any, **kwargs: Any) -> None:
            if not hasattr(config, "pad_token_id"):
                config.pad_token_id = None
            super().__init__(config, *args, **kwargs)

        def tie_weights(self, *args: Any, **kwargs: Any) -> Any:
            return self.language_model.tie_weights(*args, **kwargs)

    PCLMCompat.__name__ = PCLMCompat.__qualname__ = getattr(pclm_class, "__name__", "PCLMCompat")
    return PCLMCompat


class _LoaderProxy:
    """Stands in for ``AutoModel`` / ``AutoTokenizer`` in a module: own ``from_pretrained``, the rest delegated."""

    def __init__(self, target: Any, from_pretrained: Callable[..., Any]) -> None:
        self._target = target
        self.from_pretrained = from_pretrained

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


def _default_device_is_meta() -> bool:
    import torch

    getter = getattr(torch, "get_default_device", None)
    return getter is not None and torch.device(getter()).type == "meta"


@contextlib.contextmanager
def pclm_bert_loader_patch(pclm_class: Any) -> Any:
    """Inside the block, the PCLM module's nested BERT loads work under transformers 5.x; restored on exit.

    ``Qwen2AudioPCLM.__init__`` calls ``AutoModel.from_pretrained("prajjwal1/bert-small")``, which 5.x rejects:
    that ``config.json`` has no ``model_type``, and the outer ``from_pretrained`` runs ``__init__`` on the meta
    device, where a nested ``from_pretrained`` is refused. On meta an empty ``BertModel`` is built instead (the
    checkpoint holds every ``pclm.text_encoder.*`` weight), otherwise ``BertModel.from_pretrained``. The fast
    tokenizer conversion also fails there, so a ``ValueError`` falls back to the slow ``BertTokenizer``.
    """
    from transformers import BertConfig, BertModel, BertTokenizer

    module = sys.modules.get(getattr(pclm_class, "__module__", ""))
    saved = {name: getattr(module, name) for name in ("AutoModel", "AutoTokenizer")
             if module is not None and hasattr(module, name)}

    def model_from_pretrained(name: Any, *args: Any, **kwargs: Any) -> Any:
        if "bert" in str(name).lower():
            if _default_device_is_meta():
                return BertModel(BertConfig.from_pretrained(name))
            return BertModel.from_pretrained(name, *args, **kwargs)
        return saved["AutoModel"].from_pretrained(name, *args, **kwargs)

    def tokenizer_from_pretrained(name: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return saved["AutoTokenizer"].from_pretrained(name, *args, **kwargs)
        except ValueError:
            if "bert" not in str(name).lower():
                raise
            return BertTokenizer.from_pretrained(name, *args, **kwargs)

    try:
        if "AutoModel" in saved:
            setattr(module, "AutoModel", _LoaderProxy(saved["AutoModel"], model_from_pretrained))
        if "AutoTokenizer" in saved:
            setattr(module, "AutoTokenizer", _LoaderProxy(saved["AutoTokenizer"], tokenizer_from_pretrained))
        yield
    finally:
        for name, value in saved.items():
            setattr(module, name, value)


def pclm_meta_parameters(model: Any) -> list[str]:
    """Names of PCLM parameters still on the meta device (never filled from the checkpoint)."""
    return [name for name, param in model.named_parameters()
            if has_pclm_weights([name]) and getattr(getattr(param, "device", None), "type", None) == "meta"]


class Qwen2AudioAdapter(ChatLLMAdapter):
    """Qwen2-Audio-7B-Instruct (stock) or the IHP-Lab PCLM DPO fine-tune (PCLM code only), 4-bit NF4.

    The audio tower and projector stay unquantised (for PCLM arms also ``pclm`` and ``sound_mid_mm_projectors``).
    An arm with ``options["pclm"]`` never falls back to the stock class: it needs the PCLM model class, loads it
    through the transformers 5.x shims (``_pclm_compat_class``, ``pclm_bert_loader_patch``), and checks the loaded
    model really owns the PCLM modules and none of them stayed on the meta device.

    ``spec.options`` (all optional; without them the arm generates one line as before):

    * ``logit_mode`` + ``logit_prompt``: the Qwen-Omni digit prompts (``0..9``) in one forward pass;
    * ``logit_mode`` + ``vp_mcq``: ``"vp4"`` (letters ``A..D``, ``parse_vp4_logit_distribution``) or ``"vp_sink"``
      (letters ``A..J`` in ``LOGIT_DIGIT_LABELS`` order, ``parse_logit_emotion_distribution``), the VoxParadox
      system prompt and an assistant turn prefilled with ``"("``.

    Every logit pass of a model with a PCLM gate also records the gate weights as ``events["pclm_gate_<i>"]``.
    """

    bnb_skip_modules = ("audio_tower", "multi_modal_projector")

    def __init__(self, spec: ArmSpec, device: str = "cuda") -> None:
        super().__init__(spec, device)
        if (spec.options or {}).get("pclm"):
            self.bnb_skip_modules = PCLM_BNB_SKIP_MODULES

    def load(self) -> None:
        pclm_class = _load_pclm_class() if self.spec.options.get("pclm") else None
        import torch
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(self.spec.model_id)
        kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": self._device_map()}
        if self.device.startswith("cuda"):
            kwargs["quantization_config"] = self._bnb_4bit()
        if pclm_class is None:
            self.model = Qwen2AudioForConditionalGeneration.from_pretrained(self.spec.model_id, **kwargs).eval()
        else:
            compat_cls = _pclm_compat_class(pclm_class)
            with pclm_bert_loader_patch(pclm_class):
                try:
                    loaded = compat_cls.from_pretrained(self.spec.model_id, output_loading_info=True, **kwargs)
                except TypeError:
                    loaded = compat_cls.from_pretrained(self.spec.model_id, **kwargs)
            model, loading_info = loaded if isinstance(loaded, tuple) and len(loaded) == 2 else (loaded, None)
            if not has_pclm_weights([name for name, _ in model.named_parameters()]):
                raise RuntimeError(f"qwen2_audio_dpo refused: the loaded model has no PCLM modules; {PCLM_HINT}")
            if isinstance(loading_info, Mapping):
                # Ignore non-persistent BERT buffers (position_ids / token_type_ids) re-created by transformers 5.x.
                missing_pclm = [
                    k for k in (loading_info.get("missing_keys") or [])
                    if has_pclm_weights([k]) and not k.endswith((".position_ids", ".token_type_ids"))
                ]
                mismatched_pclm = [
                    item[0] if isinstance(item, (list, tuple)) else str(item)
                    for item in (loading_info.get("mismatched_keys") or [])
                    if has_pclm_weights([item[0] if isinstance(item, (list, tuple)) else str(item)])
                ]
                if missing_pclm or mismatched_pclm:
                    raise RuntimeError(
                        f"qwen2_audio_dpo refused: checkpoint did not load all PCLM weights "
                        f"(missing={missing_pclm[:3]}, mismatched={mismatched_pclm[:3]})"
                    )
            on_meta = pclm_meta_parameters(model)
            if on_meta:
                raise RuntimeError(f"qwen2_audio_dpo refused: PCLM parameters left on the meta device "
                                   f"({len(on_meta)}, e.g. {on_meta[:3]}); the checkpoint did not fill them")
            self.model = model.eval()
        if hasattr(self.model, "set_llm_tokenizer"):
            self.model.set_llm_tokenizer(self.processor.tokenizer)
        if hasattr(self.model, "validate_pclm_weights"):
            self.model.validate_pclm_weights()

    # --- prompts ---------------------------------------------------------------------------------------------

    def _check_logit_spec(self) -> None:
        if self.spec.uses_text or self.spec.use_images:
            raise ValueError(f"{self.spec.arm_id}: Qwen2-Audio logit_mode is audio-only (no text, no images)")

    def _system_prompt(self) -> str:
        if not self._option("logit_mode"):
            return LLM_SYSTEM_PROMPT
        if self._option("vp_mcq"):
            return _vp_mcq_prompts(str(self._option("vp_mcq")))[0]
        return logit_prompts(False, self._option("logit_prompt", "default"))[0]

    def _prompt(self, clip: Mapping[str, Any]) -> str:
        if not self._option("logit_mode"):
            return super()._prompt(clip)
        self._check_logit_spec()
        if self._option("vp_mcq"):
            return _vp_mcq_prompts(str(self._option("vp_mcq")))[1]
        return logit_prompts(False, self._option("logit_prompt", "default"))[1]

    def _prefill(self) -> str:
        if self._option("logit_mode") and self._option("vp_mcq"):
            return _vp_mcq_prompts(str(self._option("vp_mcq")))[2]
        return ""

    def _answer_tokens(self) -> tuple[str, ...]:
        """The single-token answers read in logit mode, in parser order (letters or digits ``0..9``)."""
        if self._option("vp_mcq"):
            return _vp_mcq_prompts(str(self._option("vp_mcq")))[3]
        return tuple(str(d) for d in range(len(LOGIT_DIGIT_LABELS)))

    # --- encoding / prediction -------------------------------------------------------------------------------

    def _encode(self, clip: Mapping[str, Any]) -> dict[str, Any]:
        path = clip_audio_path(clip, self.spec.audio_mode)
        conversation = [{"role": "system", "content": self._system_prompt()},
                        {"role": "user", "content": [{"type": "audio", "audio_url": path},
                                                     {"type": "text", "text": self._prompt(clip)}]}]
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        text += self._prefill()
        return dict(self.processor(text=text, audio=[load_wav(path)], sampling_rate=SAMPLE_RATE,
                                   return_tensors="pt", padding=True))

    def _pclm_gates(self, inputs: Mapping[str, Any]) -> dict[str, float]:
        """``pclm_gate_<i>`` of the first sample when the model has a PCLM gate (call under inference mode)."""
        pclm = getattr(self.model, "pclm", None)
        audio_token_id = getattr(getattr(self.model, "config", None), "audio_token_id", None)
        if pclm is None or not hasattr(pclm, "get_gates") or audio_token_id is None:
            return {}
        try:
            gates = pclm.get_gates(inputs["input_ids"], audio_token_id, self.processor.tokenizer)
            row = gates[0] if getattr(gates, "ndim", 0) >= 2 else gates
            raw_values = row.float().cpu().tolist()
            if not isinstance(raw_values, list) or not raw_values:
                raise ValueError(f"unexpected gate shape/value: {raw_values!r}")
            values = [float(v) for v in raw_values]
            if not all(math.isfinite(v) for v in values):
                raise ValueError(f"non-finite PCLM gates: {values!r}")
            return {f"pclm_gate_{i}": v for i, v in enumerate(values)}
        except Exception as exc:  # telemetry only: never fail the clip on it
            log.warning("%s: PCLM gate telemetry failed: %s", self.spec.arm_id, exc)
            return {}

    def _predict_logits(self, clip: Mapping[str, Any]) -> ModelOutput:
        import torch

        token_ids = [self._single_token_id(token) for token in self._answer_tokens()]
        inputs = move_inputs(self._encode(clip), self._input_device(), getattr(self.model, "dtype", None))
        with torch.inference_mode():
            out = self.model(**inputs, use_cache=False)
            gates = self._pclm_gates(inputs)
        logits = out.logits[0, -1, token_ids].float().cpu().tolist()
        del out, inputs
        if self._option("vp_mcq") == "vp4":
            pred = parse_vp4_logit_distribution(logits, clip.get("baseline"))
        else:
            pred = parse_logit_emotion_distribution(logits, clip.get("baseline"))
        if gates:
            pred["events"] = {**(pred.get("events") or {}), **gates}
        return pred

    def predict(self, clip: Mapping[str, Any]) -> ModelOutput:
        if self._option("logit_mode"):
            return self._predict_logits(clip)
        return super().predict(clip)


R1_OMNI_PROMPT = ("As an emotional recognition expert; throughout the video, which emotion conveyed by the "
                  "characters is the most obvious to you? Output the thinking process in <think> </think> and "
                  "final emotion in <answer> </answer> tags.")
R1_OMNI_HINT = ("clone https://github.com/HumanMLLM/R1-Omni (its `humanomni` package), install its requirements "
                "and set R1_OMNI_REPO=<repo path>; it also needs the siglip / whisper / bert weights its config "
                "names")


class R1OmniAdapter(EmotionAdapter):
    """StarJiaxing/R1-Omni-0.5B via the upstream HumanOmni loader on the clip video (frames + context audio).

    CUDA only: the HumanOmni loader is not tested on CPU, so the arm stops early instead.
    """

    def load(self) -> None:
        if not self.device.startswith("cuda"):
            raise RuntimeError(f"R1-Omni needs CUDA (device={self.device}); {R1_OMNI_HINT}")
        repo = os.environ.get("R1_OMNI_REPO")
        if repo and repo not in sys.path:
            sys.path.insert(0, repo)
        try:
            from humanomni import model_init, mm_infer
            from transformers import BertTokenizer
        except ImportError as exc:
            raise RuntimeError(f"R1-Omni loader unavailable: {R1_OMNI_HINT}") from exc
        self._mm_infer = mm_infer
        self.model, self.processor, self._tokenizer = model_init(self.spec.model_id, device=self.device)
        self.model.eval()
        self._bert = BertTokenizer.from_pretrained("bert-base-uncased")

    def predict(self, clip: Mapping[str, Any]) -> ModelOutput:
        import torch

        video = str(clip.get("clip_video") or "")
        if not video or not Path(video).exists():
            raise RuntimeError(f"clip {clip.get('gid')} has no clip_video for R1-Omni")
        video_tensor = self.processor["video"](video)
        audio = self.processor["audio"](video)[0]
        with torch.inference_mode():
            text = self._mm_infer(video_tensor, R1_OMNI_PROMPT, model=self.model, tokenizer=self._tokenizer,
                                  modal="video_audio", question=R1_OMNI_PROMPT, bert_tokeni=self._bert,
                                  do_sample=False, audio=audio, max_new_tokens=256)
        return parse_llm_emotion_response(str(text))


MERALION_LABELS = ("Neutral", "Happy", "Sad", "Angry", "Fearful", "Disgusted", "Surprised")  # logits order
MERALION_MAP: dict[str, str] = {"neutral": "neutral", "happy": "joy", "sad": "sad", "angry": "anger",
                                "fearful": "fear", "disgusted": "disgust", "surprised": "surprise"}


def map_meralion_output(logits7: Sequence[float], dims: Sequence[float],
                        baseline: Mapping[str, Any] | None = None) -> ModelOutput:
    """MERaLiON-SER's 7 logits and ``[valence, arousal, dominance]`` (0..1) as a prediction.

    The softmax goes to the canonical cores (``amusement`` and ``weary`` get 0); ``native_scores`` keeps the
    model's own 7 labels. Ties go to the earlier core in ``CORE_EMOTIONS``.
    """
    logits = np.asarray([float(x) for x in logits7], dtype=np.float64)
    values = [float(x) for x in dims]
    if logits.shape != (len(MERALION_LABELS),) or not np.all(np.isfinite(logits)):
        raise ValueError(f"MERaLiON-SER: expected {len(MERALION_LABELS)} finite logits, got {list(logits7)!r}")
    if len(values) != 3:
        raise ValueError(f"MERaLiON-SER: expected 3 dims (valence, arousal, dominance), got {values!r}")
    probs = _softmax(logits)
    native = {label.lower(): float(p) for label, p in zip(MERALION_LABELS, probs)}
    scores = {core: 0.0 for core in CORE_EMOTIONS}
    for label, p in native.items():
        scores[MERALION_MAP[label]] += p
    core = min(CORE_EMOTIONS, key=lambda c: (-scores[c], CORE_EMOTIONS.index(c)))
    confidence = float(scores[core])
    valence, arousal, dominance = values
    intensity = None if core == "neutral" else intensity_from_baseline(baseline, confidence)
    return {"core": core, "intensity": intensity, "delivery": [], "confidence": confidence, "scores": scores,
            "native_scores": native, "valence": valence, "arousal": arousal, "dominance": dominance,
            "raw_output": "|".join(f"{label}={native[label.lower()]:.4f}" for label in MERALION_LABELS),
            "parse_failed": False}


class MeralionSerAdapter(EmotionAdapter):
    """MERaLiON/MERaLiON-SER-v1 (Whisper-medium encoder + ECAPA heads): 7 emotions and valence / arousal /
    dominance. Remote modelling code (``trust_remote_code``); needs ``peft`` and ``omegaconf``."""

    model: Any = None
    processor: Any = None

    def load(self) -> None:
        import functools
        import threading

        import torch
        from transformers import AutoModelForAudioClassification, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(self.spec.model_id)
        # transformers 5 builds models on the meta device; the remote code calls ``.item()`` on a
        # ``torch.logspace`` result there, so that one call is pinned to the CPU under a lock while building
        lock = getattr(MeralionSerAdapter, "_logspace_lock", None)
        if lock is None:
            lock = threading.Lock()
            MeralionSerAdapter._logspace_lock = lock  # type: ignore[attr-defined]
        with lock:
            original = torch.logspace
            torch.logspace = functools.wraps(original)(lambda *a, **k: original(*a, **{**k, "device": "cpu"}))
            try:
                model = AutoModelForAudioClassification.from_pretrained(self.spec.model_id, trust_remote_code=True)
            finally:
                torch.logspace = original
        id2label = getattr(getattr(model, "config", None), "id2label", None)
        if isinstance(id2label, Mapping) and len(id2label) == len(MERALION_LABELS):
            actual = [str(id2label.get(i, id2label.get(str(i), ""))).strip().lower() for i in range(len(MERALION_LABELS))]
            expected = [label.lower() for label in MERALION_LABELS]
            if actual != expected:
                raise RuntimeError(f"MERaLiON id2label order mismatch: got {actual}, expected {expected}")
        self.model = model.to(self.device).eval()

    def predict(self, clip: Mapping[str, Any]) -> ModelOutput:
        import torch

        audio = load_wav(clip_audio_path(clip, self.spec.audio_mode))
        encoded = self.processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True)
        inputs = {key: encoded[key].to(self.device) for key in ("input_features", "attention_mask") if key in encoded}
        with torch.inference_mode():
            out = self.model(**inputs)
        logits = out["logits"][0].float().cpu().numpy()
        dims = out["dims"][0].float().cpu().tolist()
        return map_meralion_output(logits, dims, clip.get("baseline"))


ADAPTERS: dict[str, type[EmotionAdapter]] = {cls.__name__: cls for cls in (
    CachedAcousticAdapter, SenseVoiceAdapter, Emotion2VecAdapter, Gemma4Adapter, VoxtralAdapter,
    QwenOmniAdapter, Qwen2AudioAdapter, R1OmniAdapter, MeralionSerAdapter)}

_GEMMA = "google/gemma-4-E2B-it"
_VOXTRAL = "mistralai/Voxtral-Mini-3B-2507"
_QWEN_OMNI = "Qwen/Qwen2.5-Omni-7B"
_QWEN2_AUDIO_DPO = "IHP-Lab/Qwen2-Audio_PCLM_DPO"
ARM_REGISTRY: dict[str, ArmSpec] = {spec.arm_id: spec for spec in (
    ArmSpec("cached_acoustic", "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim", "CachedAcousticAdapter"),
    ArmSpec("sensevoice_target", "FunAudioLLM/SenseVoiceSmall", "SenseVoiceAdapter"),
    ArmSpec("sensevoice_context", "FunAudioLLM/SenseVoiceSmall", "SenseVoiceAdapter", audio_mode="context"),
    ArmSpec("emotion2vec_large", "emotion2vec/emotion2vec_plus_large", "Emotion2VecAdapter"),
    ArmSpec("emotion2vec_base", "emotion2vec/emotion2vec_plus_base", "Emotion2VecAdapter"),
    ArmSpec("gemma4_e2b_audio", _GEMMA, "Gemma4Adapter"),
    ArmSpec("gemma4_e2b_av", _GEMMA, "Gemma4Adapter", modalities=("audio", "image"), use_images=True),
    ArmSpec("gemma4_e2b_av_text", _GEMMA, "Gemma4Adapter", modalities=("audio", "image", "text"),
            use_images=True, uses_text=True),
    ArmSpec("voxtral_mini_3b_audio", _VOXTRAL, "VoxtralAdapter"),
    ArmSpec("voxtral_mini_3b_audio_text", _VOXTRAL, "VoxtralAdapter", modalities=("audio", "text"),
            uses_text=True),
    ArmSpec("qwen25_omni_7b_audio", _QWEN_OMNI, "QwenOmniAdapter"),
    ArmSpec("qwen25_omni_7b_av", _QWEN_OMNI, "QwenOmniAdapter", modalities=("audio", "image"), use_images=True),
    ArmSpec("qwen25_omni_7b_av_text", _QWEN_OMNI, "QwenOmniAdapter", modalities=("audio", "image", "text"),
            use_images=True, uses_text=True),
    # fast A/V arms: 3 keyframes shrunk to 336 px; one-pass digit scoring, + a short delivery line, or one-line decoding
    ArmSpec("qwen25_omni_7b_av_logit", _QWEN_OMNI, "QwenOmniAdapter", modalities=("audio", "image"),
            use_images=True, options={"max_image_side": 336, "logit_mode": True}),
    ArmSpec("qwen25_omni_7b_av_logit_2step", _QWEN_OMNI, "QwenOmniAdapter", modalities=("audio", "image"),
            use_images=True, options={"max_image_side": 336, "logit_mode": True, "two_step_delivery": True}),
    ArmSpec("qwen25_omni_7b_av_fastgen", _QWEN_OMNI, "QwenOmniAdapter", modalities=("audio", "image"),
            use_images=True, options={"max_image_side": 336, "stop_on_newline": True}),
    # Wave 6: audio-only digit scoring (no faces anywhere in the prompts) and the "sink" digit prompts
    ArmSpec("qwen25_omni_7b_audio_logit", _QWEN_OMNI, "QwenOmniAdapter", options={"logit_mode": True}),
    ArmSpec("qwen25_omni_7b_audio_logit_sink", _QWEN_OMNI, "QwenOmniAdapter",
            options={"logit_mode": True, "logit_prompt": "sink"}),
    ArmSpec("qwen25_omni_7b_av_logit_sink", _QWEN_OMNI, "QwenOmniAdapter", modalities=("audio", "image"),
            use_images=True, options={"max_image_side": 336, "logit_mode": True, "logit_prompt": "sink"}),
    ArmSpec("qwen25_omni_7b_audio_logit_sink_ctx", _QWEN_OMNI, "QwenOmniAdapter", audio_mode="context",
            options={"logit_mode": True, "logit_prompt": "sink"}),
    # Wave 8: sink_v2 digit prompts, 2nd-pass anger verifiers, and a text-only lexical bias probe
    ArmSpec("qwen25_omni_7b_audio_logit_sink_v2", _QWEN_OMNI, "QwenOmniAdapter",
            options={"logit_mode": True, "logit_prompt": "sink_v2"}),
    ArmSpec("qwen25_omni_7b_av_logit_sink_v2", _QWEN_OMNI, "QwenOmniAdapter", modalities=("audio", "image"),
            use_images=True, options={"max_image_side": 336, "logit_mode": True, "logit_prompt": "sink_v2"}),
    ArmSpec("qwen25_omni_7b_audio_anger_gate", _QWEN_OMNI, "QwenOmniAdapter", audio_mode="target",
            use_images=False, options={"logit_mode": True, "logit_prompt": "sink", "anger_gate": "binary",
                                       "anger_gate_min_conf": 0.45, "anger_gate_threshold": 0.50}),
    ArmSpec("qwen25_omni_7b_audio_anger_style", _QWEN_OMNI, "QwenOmniAdapter", audio_mode="target",
            use_images=False, options={"logit_mode": True, "logit_prompt": "sink", "anger_gate": "style",
                                       "anger_gate_min_conf": 0.45, "anger_gate_threshold": 0.35}),
    ArmSpec("qwen25_omni_7b_text_only_sink", _QWEN_OMNI, "QwenOmniAdapter", modalities=("text",),
            audio_mode="none", use_images=False, uses_text=True,
            options={"logit_mode": True, "logit_prompt": "sink", "text_only_probe": True}),
    # Wave 9: "mumbled speech" - the words are hidden by deterministic DSP, the prosody is kept
    ArmSpec("qwen25_omni_7b_audio_mumble_lp500", _QWEN_OMNI, "QwenOmniAdapter", audio_mode="target",
            use_images=False, options={"logit_mode": True, "logit_prompt": "sink_mumble", "audio_transform": "lp500"}),
    ArmSpec("qwen25_omni_7b_audio_mumble_rev80", _QWEN_OMNI, "QwenOmniAdapter", audio_mode="target",
            use_images=False, options={"logit_mode": True, "logit_prompt": "sink_mumble", "audio_transform": "rev80"}),
    ArmSpec("qwen25_omni_7b_audio_mumble_rev120", _QWEN_OMNI, "QwenOmniAdapter", audio_mode="target",
            use_images=False, options={"logit_mode": True, "logit_prompt": "sink_mumble",
                                       "audio_transform": "rev120"}),
    ArmSpec("meralion_ser_v1", "MERaLiON/MERaLiON-SER-v1", "MeralionSerAdapter"),
    ArmSpec("qwen2_audio_dpo", "IHP-Lab/Qwen2-Audio_PCLM_DPO", "Qwen2AudioAdapter", options={"pclm": True}),
    ArmSpec("qwen2_audio_stock", "Qwen/Qwen2-Audio-7B-Instruct", "Qwen2AudioAdapter"),
    # Wave 10A: the PCLM DPO fine-tune scored in one forward pass: the Qwen-Omni sink digits, and VoxParadox MCQs
    ArmSpec("qwen2_audio_dpo_logit_sink", _QWEN2_AUDIO_DPO, "Qwen2AudioAdapter", audio_mode="target",
            use_images=False, options={"pclm": True, "logit_mode": True, "logit_prompt": "sink"}),
    ArmSpec("qwen2_audio_dpo_vp4", _QWEN2_AUDIO_DPO, "Qwen2AudioAdapter", audio_mode="target",
            use_images=False, options={"pclm": True, "logit_mode": True, "vp_mcq": "vp4"}),
    ArmSpec("qwen2_audio_dpo_vp_sink", _QWEN2_AUDIO_DPO, "Qwen2AudioAdapter", audio_mode="target",
            use_images=False, options={"pclm": True, "logit_mode": True, "vp_mcq": "vp_sink"}),
    ArmSpec("r1_omni_05b", "StarJiaxing/R1-Omni-0.5B", "R1OmniAdapter", modalities=("audio", "video"),
            audio_mode="context", env="r1_omni"),
)}


def make_adapter(arm_id: str, device: str) -> EmotionAdapter:
    if arm_id not in ARM_REGISTRY:
        raise KeyError(f"Unknown arm {arm_id!r}; known: {', '.join(ARM_REGISTRY)}")
    spec = ARM_REGISTRY[arm_id]
    return ADAPTERS[spec.adapter](spec, device)


# ---------------------------------------------------------------------------------------------------------------
# repeat harness


def _label_key(pred: Mapping[str, Any]) -> tuple[Any, ...]:
    return (pred.get("core"), pred.get("intensity"), tuple(pred.get("delivery") or ()))


def _discrete_key(pred: Mapping[str, Any]) -> str:
    """Every discrete field of a prediction: labels, alt, guards, final, raw flags and the score key sets."""
    raw = pred.get("raw") or {}
    key = {
        "core": pred.get("core"), "alt": pred.get("alt"), "intensity": pred.get("intensity"),
        "delivery": list(pred.get("delivery") or []), "guard": list(pred.get("guard") or []),
        "final": pred.get("final"), "raw.core": raw.get("core"), "raw.intensity": raw.get("intensity"),
        "raw.delivery": list(raw.get("delivery") or []),
        "raw.nonspeech": bool(raw.get("nonspeech")), "raw.parse_failed": bool(raw.get("parse_failed")),
        **{f"keys.{group}": sorted(raw.get(group) or {}) for group in ("scores", "events", "native_scores")},
    }
    return json.dumps(key, sort_keys=True, ensure_ascii=False, default=str)


def _numeric_values(pred: Mapping[str, Any]) -> dict[str, float]:
    raw = pred.get("raw") or {}
    values: dict[str, float] = {}
    for group in ("scores", "events", "native_scores"):
        for key, value in (raw.get(group) or {}).items():
            if _finite(value) is not None:
                values[f"{group}.{key}"] = float(value)
    for key in ("arousal", "dominance", "valence"):
        if _finite(raw.get(key)) is not None:
            values[key] = float(raw[key])
    if _finite(pred.get("confidence")) is not None:
        values["confidence"] = float(pred["confidence"])
    return values


def compare_runs(runs: Sequence[Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    """Run 0 against every later run, clip by clip (missing clips or keys count as drift)."""
    if not runs:
        raise ValueError("No runs to compare")
    gids = list(runs[0])
    label_ok = final_ok = discrete_ok = 0
    max_delta = 0.0
    mismatched: list[str] = []
    for gid in gids:
        base = runs[0][gid]
        same_label = same_final = same_discrete = True
        drift = False
        for other_run in runs[1:]:
            other = other_run.get(gid)
            if other is None:
                same_label = same_final = same_discrete = False
                max_delta = math.inf
                continue
            same_label &= _label_key(base) == _label_key(other)
            same_final &= base.get("final") == other.get("final")
            same_discrete &= _discrete_key(base) == _discrete_key(other)
            a, b = _numeric_values(base), _numeric_values(other)
            if set(a) != set(b):
                drift = True
            for key in set(a) & set(b):
                max_delta = max(max_delta, abs(a[key] - b[key]))
                if a[key] != b[key]:
                    drift = True
            if (base.get("raw") or {}).get("raw_output") != (other.get("raw") or {}).get("raw_output"):
                drift = True
        label_ok += same_label
        final_ok += same_final
        discrete_ok += same_discrete
        if drift or not same_label or not same_final or not same_discrete:
            mismatched.append(gid)
    n = len(gids) or 1
    return {"runs_compared": len(runs), "exact_label_match_rate": label_ok / n,
            "exact_final_match_rate": final_ok / n, "exact_discrete_match_rate": discrete_ok / n,
            "max_score_delta": max_delta if math.isfinite(max_delta) else None,
            "mismatched_gids": mismatched}


def timing_summary(warm_latencies_ms: Sequence[Sequence[float]], cold_load_s: float) -> dict[str, Any]:
    """Warm passes' per-clip latencies (one list per pass) → mean / p50 / p95 / throughput."""
    pooled = np.array([x for one in warm_latencies_ms for x in one], dtype=float)
    n_clips = len(warm_latencies_ms[0]) if warm_latencies_ms else 0
    total_warm_s = float(np.mean([sum(one) for one in warm_latencies_ms]) / 1000.0) if warm_latencies_ms else 0.0
    return {
        "cold_load_s": round(float(cold_load_s), 4),
        "total_warm_s": round(total_warm_s, 4),
        "n_clips": n_clips,
        "mean_ms": round(float(pooled.mean()), 3) if pooled.size else 0.0,
        "p50_ms": round(float(np.percentile(pooled, 50)), 3) if pooled.size else 0.0,
        "p95_ms": round(float(np.percentile(pooled, 95)), 3) if pooled.size else 0.0,
        "cues_per_s": round(n_clips / total_warm_s, 4) if total_warm_s > 0 else 0.0,
        "extrapolated_1200_s": round(total_warm_s / n_clips * EXTRAPOLATE_CUES, 3) if n_clips else 0.0,
    }


def run_arm_with_repeats(adapter: EmotionAdapter, clips: Sequence[Mapping[str, Any]], repeats: int = 3, *,
                         min_confidence: float = 0.0, apply_base_guards: bool = False,
                         clock: Callable[[], float] = time.perf_counter) -> dict[str, Any]:
    """Load once, run ``repeats`` passes; pass 0 is the result, later passes measure drift and warm timing."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    device = adapter.device
    _reset_peak(device)
    started = clock()
    adapter.load()
    _cuda_sync(device)
    cold_load_s = clock() - started
    peak = _peak_mb(device)
    peak_reserved = _peak_reserved_mb(device)
    runs: list[dict[str, dict[str, Any]]] = []
    latencies: list[list[float]] = []
    for _ in range(repeats):
        run: dict[str, dict[str, Any]] = {}
        lat: list[float] = []
        for clip in clips:
            _reset_peak(device)
            _cuda_sync(device)
            t0 = clock()
            out = adapter.predict(clip)
            _cuda_sync(device)
            ms = (clock() - t0) * 1000.0
            peak = max(peak, _peak_mb(device))
            peak_reserved = max(peak_reserved, _peak_reserved_mb(device))
            lat.append(ms)
            run[str(clip["gid"])] = finalize_prediction(clip, out, min_confidence=min_confidence,
                                                        apply_base_guards=apply_base_guards, latency_ms=ms)
        runs.append(run)
        latencies.append(lat)
    warm = latencies[1:] or latencies
    predictions = runs[0]
    for i, gid in enumerate(predictions):
        predictions[gid]["latency_ms"] = round(float(np.mean([one[i] for one in warm])), 3)
    return {"predictions": predictions, "determinism": compare_runs(runs),
            "timing": timing_summary(warm, cold_load_s),
            "memory": {"peak_vram_mb": round(peak, 1), "peak_vram_reserved_mb": round(peak_reserved, 1),
                       "device": device}}


# ---------------------------------------------------------------------------------------------------------------
# documents


def _versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0], "numpy": np.__version__}
    for name in ("torch", "transformers", "funasr"):
        try:
            module = __import__(name)
        except ImportError:
            continue
        versions[name] = str(getattr(module, "__version__", "?"))
    return versions


def build_run_document(spec: ArmSpec, result: Mapping[str, Any], *, repeats: int,
                       settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The ``emotion_bench_run/1`` document of one arm."""
    return {
        "schema": SCHEMA,
        "arm_id": spec.arm_id,
        "model_id": spec.model_id,
        "modalities": list(spec.modalities),
        "audio_mode": spec.audio_mode,
        "uses_text": spec.uses_text,
        "repeat_runs": repeats,
        "determinism": dict(result["determinism"]),
        "timing": dict(result["timing"]),
        "memory": dict(result["memory"]),
        "settings": dict(settings or {}),
        "versions": _versions(),
        "predictions": dict(result["predictions"]),
    }


_PRED_KEYS = ("cue", "core", "alt", "intensity", "delivery", "confidence", "guard", "final", "raw", "latency_ms")
_RAW_KEYS = ("core", "scores", "events", "arousal", "dominance", "valence", "raw_output")


def validate_run_document(doc: Mapping[str, Any]) -> list[str]:
    """Problems of a run document (empty list = valid ``emotion_bench_run/1``)."""
    errors: list[str] = []
    if doc.get("schema") != SCHEMA:
        errors.append("schema")
    if doc.get("audio_mode") not in AUDIO_MODES:
        errors.append("audio_mode")
    for key in ("arm_id", "model_id", "modalities", "uses_text", "repeat_runs", "determinism", "timing", "memory",
                "predictions"):
        if key not in doc:
            errors.append(f"missing {key}")
    for key in ("runs_compared", "exact_label_match_rate", "exact_final_match_rate", "max_score_delta",
                "mismatched_gids"):
        if key not in (doc.get("determinism") or {}):
            errors.append(f"determinism.{key}")
    for key in ("cold_load_s", "total_warm_s", "n_clips", "mean_ms", "p50_ms", "p95_ms", "cues_per_s",
                "extrapolated_1200_s"):
        if key not in (doc.get("timing") or {}):
            errors.append(f"timing.{key}")
    for gid, pred in (doc.get("predictions") or {}).items():
        missing = [k for k in _PRED_KEYS if k not in pred] + [f"raw.{k}" for k in _RAW_KEYS
                                                              if k not in (pred.get("raw") or {})]
        if missing:
            errors.append(f"{gid}: missing {', '.join(missing)}")
            continue
        try:
            again = apply_guards(pred["raw"]["core"], pred["raw"].get("intensity"), pred["raw"].get("delivery", []),
                                 pred["confidence"], pred["guard"], 0.0, cue=pred["cue"], alt=pred["alt"],
                                 scores=pred["raw"]["scores"])
        except ValueError as exc:
            errors.append(f"{gid}: {exc}")
            continue
        if again["final"] != pred["final"] or again["core"] != pred["core"]:
            errors.append(f"{gid}: final/core inconsistent with guards")
    return errors


# settings that must match before a saved run counts as "this run already done"
RUN_IDENTITY_KEYS = ("device", "repeats", "min_confidence", "apply_base_guards", "seed", "clips_sha256", "gids",
                     "prompt_sha256", "spec_options")


def arm_prompt_sha256(spec: ArmSpec) -> str | None:
    """Hash of the prompt templates used by ``spec`` (None for non-LLM arms), to invalidate stale cached runs."""
    if spec.adapter == "R1OmniAdapter":
        parts = (R1_OMNI_PROMPT,)
    else:
        cls = ADAPTERS.get(spec.adapter)
        if cls is None or not issubclass(cls, ChatLLMAdapter):
            return None
        if spec.options.get("logit_mode") and spec.options.get("vp_mcq"):
            # Wave 10A: VoxParadox MCQ arms hash their own system / user prompt, the prefill and the mode
            mode = str(spec.options["vp_mcq"])
            system, user, prefill, letters = _vp_mcq_prompts(mode)
            parts = (system, user, "prefill=" + prefill, "vp_mcq=" + mode, "letters=" + ",".join(letters))
        elif spec.options.get("logit_mode"):
            step2 = build_delivery_step_prompt("{core}") if spec.options.get("two_step_delivery") else ""
            # the AV default arm hashes exactly as before: (LLM_SYSTEM_PROMPT, LOGIT_TASK_PROMPT, step2)
            system, task = logit_prompts(bool(spec.use_images), spec.options.get("logit_prompt", "default"))
            if spec.options.get("text_only_probe"):
                system, task = LOGIT_TEXT_ONLY_SYSTEM_PROMPT, LOGIT_SINK_TEXT_ONLY_PROMPT
            parts = (system, task, step2)
            # Wave 8 extras are appended only when set, so every older arm keeps its hash
            if spec.options.get("text_only_probe"):
                parts += ("text_only_probe",)
            if spec.options.get("anger_gate"):
                parts += ("anger_gate=" + str(spec.options["anger_gate"]),
                          anger_gate_prompt(str(spec.options["anger_gate"]))[0])
            if spec.options.get("audio_transform"):  # Wave 9: the audio the model hears is part of the "prompt"
                parts += (f"audio_transform={spec.options['audio_transform']}@{AUDIO_TRANSFORM_VERSION}",)
        else:
            parts = (LLM_SYSTEM_PROMPT, LLM_TASK_PROMPT)
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def _json_options(options: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(dict(options), sort_keys=True))


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def existing_run_ok(path: Path, expected_settings: Mapping[str, Any], versions: Mapping[str, Any] | None = None,
                    model_id: str | None = None) -> bool:
    """A saved, valid run made with exactly these settings (``RUN_IDENTITY_KEYS``), package versions and model."""
    if not path.exists():
        return False
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if validate_run_document(doc):
        return False
    saved = doc.get("settings") or {}
    for key in RUN_IDENTITY_KEYS:
        if key not in saved or saved[key] != expected_settings.get(key):
            log.info("%s: saved run differs in %s (%r vs %r)", path.name, key, saved.get(key),
                     expected_settings.get(key))
            return False
    if versions is not None and doc.get("versions") != dict(versions):
        log.info("%s: saved run used other package versions", path.name)
        return False
    if model_id is not None and doc.get("model_id") != model_id:
        return False
    return sorted(doc["predictions"]) == sorted(expected_settings.get("gids") or [])


def compare_run_documents(saved: Mapping[str, Any], fresh: Mapping[str, Any], tolerance: float = 0.0
                          ) -> dict[str, Any]:
    """Cold-verify verdict: saved predictions vs a fresh process's (discrete fields exact, scores within tolerance).

    Also fails when the two runs used another device, other package versions or another clips file.
    """
    report = compare_runs([saved["predictions"], fresh["predictions"]])
    delta = report["max_score_delta"]
    report["tolerance"] = tolerance
    report["device_match"] = (saved.get("memory") or {}).get("device") == (fresh.get("memory") or {}).get("device")
    report["versions_match"] = saved.get("versions") == fresh.get("versions")
    saved_sha = (saved.get("settings") or {}).get("clips_sha256")
    report["clips_match"] = saved_sha is not None and saved_sha == (fresh.get("settings") or {}).get("clips_sha256")
    report["passed"] = (report["exact_label_match_rate"] == 1.0 and report["exact_final_match_rate"] == 1.0
                        and report["exact_discrete_match_rate"] == 1.0
                        and delta is not None and delta <= tolerance
                        and (tolerance > 0 or not report["mismatched_gids"])
                        and report["device_match"] and report["versions_match"] and report["clips_match"])
    return report


def summary_line(doc: Mapping[str, Any]) -> dict[str, Any]:
    det, timing = doc["determinism"], doc["timing"]
    return {"arm_id": doc["arm_id"], "n_clips": timing["n_clips"],
            "label_match": det["exact_label_match_rate"], "final_match": det["exact_final_match_rate"],
            "max_score_delta": det["max_score_delta"], "mismatched": len(det["mismatched_gids"]),
            "p50_ms": timing["p50_ms"], "p95_ms": timing["p95_ms"],
            "extrapolated_1200_s": timing["extrapolated_1200_s"], "cold_load_s": timing["cold_load_s"],
            "peak_vram_mb": doc["memory"]["peak_vram_mb"],
            "peak_vram_reserved_mb": doc["memory"].get("peak_vram_reserved_mb"), "device": doc["memory"]["device"]}


# ---------------------------------------------------------------------------------------------------------------
# CLI


def select_clips(clips: Sequence[dict[str, Any]], gids: Sequence[str] | None, limit: int | None
                 ) -> list[dict[str, Any]]:
    chosen = list(clips)
    if gids:
        by_gid = {c["gid"]: c for c in chosen}
        unknown = [g for g in gids if g not in by_gid]
        if unknown:
            raise ValueError(f"Unknown gids: {unknown}")
        chosen = [by_gid[g] for g in gids]
    if limit is not None:
        chosen = chosen[:limit]
    return chosen


def run_arm(arm_id: str, clips: Sequence[dict[str, Any]], *, out_dir: Path, device: str, repeats: int,
            min_confidence: float, apply_base_guards: bool, overwrite: bool, seed: int,
            clips_path: str) -> dict[str, Any] | None:
    """Run and save one arm; None when a run with the same settings already exists and ``overwrite`` is off.

    The RNGs are re-seeded right before the arm, so the order of arms in one invocation cannot change results.
    """
    path = out_dir / f"{arm_id}.json"
    gids = [str(c["gid"]) for c in clips]
    spec = ARM_REGISTRY[arm_id]
    settings: dict[str, Any] = {
        "clips": clips_path, "clips_sha256": file_sha256(clips_path), "gids": gids, "device": device,
        "repeats": repeats, "min_confidence": min_confidence, "apply_base_guards": apply_base_guards,
        "seed": seed, "max_new_tokens": MAX_NEW_TOKENS, "env": spec.env,
        "prompt_sha256": arm_prompt_sha256(spec), "spec_options": _json_options(spec.options),
        "python_executable": sys.executable, "python_prefix": sys.prefix,
    }
    if not overwrite and existing_run_ok(path, settings, _versions(), spec.model_id):
        log.info("%s: run with the same settings exists, skipped (use --overwrite)", arm_id)
        return None
    enable_determinism(seed)
    adapter = make_adapter(arm_id, device)
    try:
        result = run_arm_with_repeats(adapter, clips, repeats, min_confidence=min_confidence,
                                      apply_base_guards=apply_base_guards)
        settings["model_revision"] = model_revision(adapter)
    finally:
        adapter.close()
    doc = build_run_document(spec, result, repeats=repeats, settings=settings)
    errors = validate_run_document(doc)
    if errors:
        raise RuntimeError(f"{arm_id}: invalid run document: {errors[:5]}")
    write_text_atomic(path, json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    return doc


def model_revision(adapter: EmotionAdapter) -> str | None:
    """The Hub commit of the loaded weights (``config._commit_hash``), when the backend exposes it."""
    for name in ("model", "_model"):
        config = getattr(getattr(adapter, name, None), "config", None)
        commit = getattr(config, "_commit_hash", None)
        if isinstance(commit, str) and commit:
            return commit
    return None


def _default_subprocess(cmd: Sequence[str], env: Mapping[str, str]) -> int:
    return subprocess.run(list(cmd), cwd=str(REPO_ROOT), env=dict(env), check=False).returncode


def cold_verify(arm_id: str, *, out_dir: Path, clips_path: str, device: str | None = None, tolerance: float = 0.0,
                runner: Callable[[Sequence[str], Mapping[str, str]], int] = _default_subprocess) -> dict[str, Any]:
    """Re-run ``arm_id`` (one pass) in a fresh Python process on the saved clips and compare.

    The fresh process uses the saved run's device (``memory.device``) and Python interpreter; ``device`` is only a
    fallback for documents without one.
    """
    saved_path = out_dir / f"{arm_id}.json"
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    settings = saved.get("settings") or {}
    gids = list(settings.get("gids") or saved["predictions"])
    run_device = (saved.get("memory") or {}).get("device") or settings.get("device") or device
    if not run_device:
        raise RuntimeError(f"{saved_path}: no memory.device to cold-verify on")
    python = settings.get("python_executable") or sys.executable
    if not Path(python).exists():
        python = sys.executable
    with tempfile.TemporaryDirectory(prefix="emo_cold_") as tmp:
        cmd = [python, "-m", "research.emotion_bench_run", "--clips", str(settings.get("clips", clips_path)),
               "--arms", arm_id, "--out-dir", tmp, "--repeats", "1", "--device", str(run_device), "--overwrite",
               "--seed", str(settings.get("seed", 0)),
               "--min-confidence", str(settings.get("min_confidence", 0.0)), "--gids", *gids]
        if settings.get("apply_base_guards"):
            cmd.append("--apply-base-guards")
        env = {**os.environ, "PYTHONHASHSEED": str(settings.get("seed", 0)), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
        code = runner(cmd, env)
        if code != 0:
            raise RuntimeError(f"cold-verify subprocess failed with exit code {code}")
        fresh = json.loads((Path(tmp) / f"{arm_id}.json").read_text(encoding="utf-8"))
    report = compare_run_documents(saved, fresh, tolerance)
    report["arm_id"] = arm_id
    write_text_atomic(out_dir / f"{arm_id}.cold_verify.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--clips", default=str(DEFAULT_CLIPS))
    parser.add_argument("--arms", nargs="+", default=[])
    parser.add_argument("--list-arms", action="store_true")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="first N clips only (smoke test)")
    parser.add_argument("--gids", nargs="+", default=None, help="exact clip gids (used by --cold-verify)")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--allow-cpu-fallback", action="store_true",
                        help="run on CPU when --device cuda is asked but no GPU is visible (default: stop)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-confidence", type=float, default=0.0)
    parser.add_argument("--apply-base-guards", action="store_true",
                        help="also guard overlap / noise / too_short clips (default: report only in raw)")
    parser.add_argument("--cold-verify", metavar="ARM_ID", default=None)
    parser.add_argument("--cold-tolerance", type=float, default=0.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.list_arms:
        for spec in ARM_REGISTRY.values():
            print(json.dumps({"arm_id": spec.arm_id, "model_id": spec.model_id, "modalities": list(spec.modalities),
                              "audio_mode": spec.audio_mode, "uses_text": spec.uses_text, "env": spec.env}))
        return 0
    out_dir = Path(args.out_dir)
    if args.cold_verify:
        report = cold_verify(args.cold_verify, out_dir=out_dir, clips_path=args.clips, tolerance=args.cold_tolerance)
        print(json.dumps(report, ensure_ascii=False))
        return 0 if report["passed"] else 1
    if not args.arms:
        print("nothing to do: give --arms, --list-arms or --cold-verify", file=sys.stderr)
        return 2
    unknown = [a for a in args.arms if a not in ARM_REGISTRY]
    if unknown:
        print(f"unknown arms: {unknown}; see --list-arms", file=sys.stderr)
        return 2
    try:
        device = resolve_device(args.device, allow_cpu_fallback=args.allow_cpu_fallback)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    clips = select_clips(load_clips(args.clips), args.gids, args.limit)
    failed = 0
    for arm_id in args.arms:
        try:
            doc = run_arm(arm_id, clips, out_dir=out_dir, device=device, repeats=args.repeats,
                          min_confidence=args.min_confidence, apply_base_guards=args.apply_base_guards,
                          overwrite=args.overwrite, seed=args.seed, clips_path=args.clips)
        except Exception as exc:  # noqa: BLE001 - one broken arm must not stop the others
            failed += 1
            log.exception("%s failed", arm_id)
            print(json.dumps({"arm_id": arm_id, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
            continue
        if doc is None:
            print(json.dumps({"arm_id": arm_id, "skipped": "existing valid run"}))
        else:
            print(json.dumps(summary_line(doc), ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
