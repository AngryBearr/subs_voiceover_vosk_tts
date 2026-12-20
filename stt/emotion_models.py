"""Production model adapters of the emotion detector (Wave 9/10 winners), extracted from ``research.emotion_bench_run``.

Only four models:

* ``emotion2vec/emotion2vec_plus_base`` (FunASR): 9-class utterance emotion, stage 1;
* ``MIT/ast-finetuned-audioset-10-10-0.4593``: AudioSet events (music guard, shortlist), stage 1;
* ``Qwen/Qwen2.5-Omni-7B`` Thinker, 4-bit NF4: one-forward-pass digit scoring, ``audio_logit_sink`` (stage 2A) and
  ``av_logit`` with three keyframes (sad rescue);
* ``IHP-Lab/Qwen2-Audio_PCLM_DPO``, 4-bit NF4 with unquantised ``pclm`` / ``sound_mid_mm_projectors``: the
  VoxParadox ``vp_sink`` multiple-choice item (stage 2B anger verifier), needs the upstream PCLM code
  (``PCLM_REPO``, default ``models/voxparadox``).

The prompts are byte-identical to the research arms; ``FROZEN_PROMPT_SHA256`` pins their hashes. Heavy packages
(torch, transformers, funasr, PIL) are imported inside the adapters; NumPy at module level.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib
import logging
import math
import os
import random
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TypedDict

import numpy as np

from stt.emotion_taxonomy import CORE_EMOTIONS, DELIVERY_TAGS, GUARD_REASONS, apply_guards

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 16_000
FRAME_KEYS = ("start", "mid", "end")
MUSIC_GUARD_MIN = 0.70
SPEECH_GUARD_MAX = 0.15
ALT_MIN_SCORE = 0.20

EMOTION2VEC_MODEL = "emotion2vec/emotion2vec_plus_base"
AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
QWEN_OMNI_MODEL = "Qwen/Qwen2.5-Omni-7B"
QWEN2_AUDIO_DPO_MODEL = "IHP-Lab/Qwen2-Audio_PCLM_DPO"
PCLM_REPO = REPO_ROOT / "models" / "voxparadox"
PCLM_MODEL_CLASS = "qwen2audio.modeling_qwen2audio.Qwen2AudioForConditionalGeneration"


class ModelOutput(TypedDict, total=False):
    core: str
    intensity: int | None
    delivery: list[str]
    confidence: float
    alt: str | None
    scores: dict[str, float]
    native_scores: dict[str, float]
    events: dict[str, float]
    arousal: float | None
    dominance: float | None
    valence: float | None
    raw_output: str
    parse_failed: bool
    nonspeech: bool


# ---------------------------------------------------------------------------------------------------------------
# determinism and memory


def enable_determinism(seed: int = 0) -> None:
    """Seed every RNG and force deterministic kernels (same as the research runner)."""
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


def free_memory() -> None:
    gc.collect()
    try:
        import torch
    except ImportError:  # pragma: no cover
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def unload_model(adapter: Any) -> None:
    """Drop a loaded adapter's weights and give the GPU memory back."""
    if adapter is None:
        return
    unload = getattr(adapter, "unload", None)
    if callable(unload):
        unload()
    free_memory()


# ---------------------------------------------------------------------------------------------------------------
# media


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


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


def load_frames(frames: Mapping[str, str] | None, keys: Sequence[str] = FRAME_KEYS,
                max_side: int | None = None) -> list[Any]:
    """Keyframes (default start / mid / end) as RGB PIL images, shrunk to ``max_side``; missing ones skipped."""
    from PIL import Image

    images = []
    for key in keys:
        path = (frames or {}).get(key)
        if path and Path(path).exists():
            with Image.open(path) as image:
                rgb = image.convert("RGB")
            if max_side:
                rgb = rgb.copy()
                rgb.thumbnail((int(max_side), int(max_side)))
            images.append(rgb)
    return images


# ---------------------------------------------------------------------------------------------------------------
# prompts (byte-identical to research.emotion_bench_run)

LLM_SYSTEM_PROMPT = (
    "You are an expert in vocal and audiovisual emotion recognition. Judge the speaker's emotion ONLY from how it "
    "sounds and looks: tone of voice, prosody, breath, pitch, pace, voice quality, and the visible facial expression "
    "when images are given. NEVER rely blindly on literal emotion words in the speech: calm delivery is neutral "
    "even when emotion words are spoken."
)
LLM_AUDIO_SYSTEM_PROMPT = (
    "You are an expert in vocal emotion recognition. Judge the speaker's emotion ONLY from how it "
    "sounds: tone of voice, prosody, breath, pitch, pace, voice quality. NEVER rely blindly on literal emotion "
    "words in the speech: calm delivery is neutral even when emotion words are spoken."
)
LOGIT_DIGIT_LABELS: tuple[str, ...] = ("nonspeech", *CORE_EMOTIONS)
LOGIT_NONSPEECH_MIN = 0.50
# av_logit (sad rescue): the original A/V digit prompt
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
# audio_logit_sink (stage 2A): unclear / mixed feelings sink into digit 6 (surprise, played neutral)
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
AV_KEYFRAME_PREAMBLE = "The images are keyframes of the clip; the speaker may be visible."

# VoxParadox multiple choice for the PCLM DPO model; "(A".."(J" are single tokens read at position 0, no prefill.
VP_SYSTEM_PROMPT = "You are a helpful assistant."
VP_STEM = "How does the speaker feel in the recording?"
VP_PREFILL = ""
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
VP_SINK_USER_PROMPT = VP_STEM + "".join(f" ({letter}): {text}." for letter, text in sorted(VP_SINK_OPTIONS.values()))
# answer tokens in LOGIT_DIGIT_LABELS order (I/J swapped against the alphabet)
VP_SINK_LETTERS: tuple[str, ...] = tuple(f"({VP_SINK_OPTIONS[label][0]}" for label in LOGIT_DIGIT_LABELS)

QWEN_OMNI_MODES: dict[str, tuple[str, str, bool]] = {
    # mode: (system prompt, task prompt, with images)
    "audio_logit_sink": (LLM_AUDIO_SYSTEM_PROMPT, LOGIT_SINK_AUDIO_TASK_PROMPT, False),
    "av_logit": (LLM_SYSTEM_PROMPT, LOGIT_TASK_PROMPT, True),
}


def prompt_sha256(mode: str) -> str:
    """Hash of a mode's prompts, computed exactly like ``research.emotion_bench_run.arm_prompt_sha256``."""
    if mode == "vp_sink":
        parts: tuple[str, ...] = (VP_SYSTEM_PROMPT, VP_SINK_USER_PROMPT, "prefill=" + VP_PREFILL, "vp_mcq=vp_sink",
                                  "letters=" + ",".join(VP_SINK_LETTERS))
    elif mode in QWEN_OMNI_MODES:
        system, task, _ = QWEN_OMNI_MODES[mode]
        parts = (system, task, "")  # "" = no two-step delivery line
    else:
        raise ValueError(f"Unknown prompt mode {mode!r}")
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


# Frozen Wave 9/10 hashes (arms qwen25_omni_7b_audio_logit_sink, qwen25_omni_7b_av_logit, qwen2_audio_dpo_vp_sink)
FROZEN_PROMPT_SHA256: dict[str, str] = {
    "audio_logit_sink": "ea2057df0a6a9547205885b19a247ce2db8e891c15e27dca851536055482cec7",
    "av_logit": "ff3c4a617f2f511974affb569bdfb85513438efcdadd2ba95af9c49adc2c7196",
    "vp_sink": "6008567e64aa14158782a1ec07859cd91808dedb5bbc6947fad10d9a6138566b",
}


def verify_prompts() -> None:
    """Refuse to run with prompts that drifted from the validated Wave 9/10 ones."""
    for mode, expected in FROZEN_PROMPT_SHA256.items():
        actual = prompt_sha256(mode)
        if actual != expected:
            raise RuntimeError(f"emotion prompt {mode!r} changed: sha256 {actual} != frozen {expected}")


# ---------------------------------------------------------------------------------------------------------------
# parsers


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / exp.sum()


def intensity_from_baseline(baseline: Mapping[str, Any] | None, fallback_prob: float | None = None) -> int:
    """Strength 1..3 from speaker-relative loudness / pitch z-scores, else from a class probability (heuristic)."""
    zs = [z for z in ((baseline or {}).get("z_rms"), (baseline or {}).get("z_f0")) if _finite(z) is not None]
    if zs:
        level = max(float(z) for z in zs)
        return 1 if level < 1.0 else 2 if level < 2.5 else 3
    prob = _finite(fallback_prob)
    if prob is not None:
        return 1 if prob < 0.6 else 2 if prob < 0.85 else 3
    return 1


def parse_logit_emotion_distribution(logits10: Sequence[float], baseline: Mapping[str, Any] | None = None,
                                     *, nonspeech_min: float = LOGIT_NONSPEECH_MIN) -> ModelOutput:
    """Next-token logits of the ten answers (``LOGIT_DIGIT_LABELS`` order) to a prediction (research parser)."""
    logits = np.asarray([float(x) for x in logits10], dtype=np.float64)
    if logits.shape != (len(LOGIT_DIGIT_LABELS),) or not np.all(np.isfinite(logits)):
        return {"core": "unknown", "intensity": None, "delivery": [], "confidence": 0.0,
                "raw_output": f"bad_logits={list(logits10)!r}", "parse_failed": True, "nonspeech": False}
    probs10 = _softmax(logits)
    p_nonspeech = float(probs10[0])
    events = {"nonspeech": p_nonspeech, "speech": float(1.0 - p_nonspeech)}
    best10 = int(np.argmax(probs10))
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


EMOTION2VEC_MAP = {
    "angry": "anger", "disgusted": "disgust", "fearful": "fear", "happy": "joy", "neutral": "neutral",
    "other": "neutral", "sad": "sad", "surprised": "surprise", "unknown": "neutral", "<unk>": "neutral",
}


def map_emotion2vec_scores(labels: Sequence[str], scores: Sequence[float],
                           baseline: Mapping[str, Any] | None = None) -> ModelOutput:
    """Collapse the 9-class emotion2vec vector into canonical cores (``other``/``unknown`` -> neutral)."""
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


def ast_delivery_tags(events: Mapping[str, float], baseline: Mapping[str, Any] | None = None) -> list[str]:
    """Delivery tags heard by AST (thresholds of the research acoustic arm)."""
    ev = {k: float(events.get(k, 0.0)) for k in AST_EVENT_GROUPS}
    found: set[str] = set()
    if ev["whisper"] >= EVENT_TAG_MIN:
        found.add("whisper")
    if ev["shout"] >= EVENT_TAG_MIN or (_finite((baseline or {}).get("z_rms")) or 0.0) >= 2.5:
        found.add("shout")
    if ev["laugh"] >= EVENT_TAG_MIN:
        found.add("laugh")
    if ev["cry"] >= EVENT_TAG_MIN:
        found.add("voice_break")
    if max(ev["sigh"], ev["gasp"]) >= EVENT_TAG_MIN:
        found.add("breath")
    return [t for t in DELIVERY_TAGS if t in found]


# ---------------------------------------------------------------------------------------------------------------
# prediction finalisation (identical to the research runner)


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
    """Validate an adapter output and pass it through ``apply_guards``; ``raw`` keeps the unguarded output."""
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
        "intensity": intensity, "delivery": delivery, "events": _clean_floats(out.get("events")),
        "native_scores": _clean_floats(out.get("native_scores")), "arousal": _finite(out.get("arousal")),
        "dominance": _finite(out.get("dominance")), "valence": _finite(out.get("valence")),
        "raw_output": str(out.get("raw_output") or ""), "parse_failed": parse_failed, "nonspeech": nonspeech,
        "base_guards": base_guards,
    }
    pred["latency_ms"] = round(float(latency_ms), 3)
    return pred


# ---------------------------------------------------------------------------------------------------------------
# adapters


def _missing(package: str, hint: str) -> RuntimeError:
    return RuntimeError(f"{package} is not installed in this environment; {hint}")


def _snapshot_revision(path: Any) -> str | None:
    parts = Path(str(path or "")).parts
    return next((after for part, after in zip(parts, parts[1:]) if part == "snapshots"), None)


def _cached_revision(model_id: str) -> str | None:
    try:
        from huggingface_hub import try_to_load_from_cache

        found = (try_to_load_from_cache(model_id, name) for name in ("config.json", "config.yaml"))
        return next(filter(None, (_snapshot_revision(path) for path in found if isinstance(path, str))), None)
    except (ImportError, ValueError):
        return None


def move_inputs(inputs: Mapping[str, Any], device: str, dtype: Any = None) -> dict[str, Any]:
    """Tensors to ``device``; floating tensors also to ``dtype``; ids stay integer."""
    moved = {}
    for key, value in inputs.items():
        if hasattr(value, "to"):
            value = value.to(device)
            if dtype is not None and getattr(value, "is_floating_point", lambda: False)():
                value = value.to(dtype)
        moved[key] = value
    return moved


class EmotionModel:
    """Base: ``load()`` once, per-clip calls, ``unload()`` to free memory."""

    model_id: str = ""
    _ATTRS: tuple[str, ...] = ("model", "processor", "_model", "_extractor")

    def __init__(self, device: str = "cuda", model_id: str | None = None) -> None:
        self.device = device
        if model_id:
            self.model_id = model_id

    def load(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def unload(self) -> None:
        for name in self._ATTRS:
            if hasattr(self, name):
                setattr(self, name, None)

    def revision(self) -> str | None:
        """Commit of the loaded weights, when known (no network)."""
        for name in ("model", "_model"):
            model = getattr(self, name, None)
            commit = getattr(getattr(model, "config", None), "_commit_hash", None)
            if isinstance(commit, str) and commit:
                return commit
            for path in (getattr(model, "model_path", None), getattr(model, "name_or_path", None)):
                if isinstance(path, (str, Path)) and (commit := _snapshot_revision(path)):
                    return commit
        return _snapshot_revision(self.model_id) or _cached_revision(self.model_id)


class Emotion2VecModel(EmotionModel):
    """emotion2vec+ base: the 9-class utterance vector (FunASR)."""

    model_id = EMOTION2VEC_MODEL

    def load(self) -> None:
        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise _missing("funasr", "install requirements-emo-det.txt in emo_det_env") from exc
        self._model = AutoModel(model=self.model_id, disable_update=True, device=self.device, hub="hf")

    def predict(self, wav_path: str, baseline: Mapping[str, Any] | None = None) -> ModelOutput:
        res = self._model.generate(str(wav_path), granularity="utterance", extract_embedding=False)
        item = res[0]
        scores = [float(x) for x in np.asarray(item["scores"]).reshape(-1)]
        return map_emotion2vec_scores(list(item["labels"]), scores, baseline)


class AstEventModel(EmotionModel):
    """AST AudioSet tagger: grouped event probabilities of the target audio (middle 10 s of longer clips)."""

    model_id = AST_MODEL
    max_seconds = 10

    def load(self) -> None:
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self._extractor = AutoFeatureExtractor.from_pretrained(self.model_id)
        self._model = AutoModelForAudioClassification.from_pretrained(self.model_id).to(self.device).eval()

    def predict(self, wav_path: str) -> dict[str, float]:
        import torch

        audio = load_wav(wav_path)
        limit = self.max_seconds * SAMPLE_RATE
        if len(audio) > limit:
            start = (len(audio) - limit) // 2
            audio = audio[start:start + limit]
        inputs = move_inputs(self._extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"), self.device)
        with torch.inference_mode():
            probs = torch.sigmoid(self._model(**inputs).logits.float())[0].cpu().tolist()
        labels = self._model.config.id2label
        return group_ast_events({str(labels[i]): p for i, p in enumerate(probs)})


class _ChatLogitModel(EmotionModel):
    """Shared 4-bit loading and single-token answer scoring for the chat LLMs."""

    bnb_skip_modules: tuple[str, ...] = ()

    def _tokenizer(self) -> Any:
        return getattr(self.processor, "tokenizer", self.processor)

    def _single_token_id(self, text: str) -> int:
        ids = list(self._tokenizer().encode(text, add_special_tokens=False))
        if len(ids) != 1:
            raise RuntimeError(f"{self.model_id}: {text!r} is not a single token ({ids})")
        return int(ids[0])

    def _bnb_4bit(self) -> Any:
        import torch
        from transformers import BitsAndBytesConfig

        try:
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise _missing("bitsandbytes", "install requirements-emo-det.txt in emo_det_env") from exc
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
                                  llm_int8_skip_modules=list(self.bnb_skip_modules) or None)

    def _device_map(self) -> Any:
        return {"": 0} if self.device.startswith("cuda") else {"": "cpu"}

    def _input_device(self) -> str:
        return str(getattr(self.model, "device", self.device))


class QwenOmniLogitModel(_ChatLogitModel):
    """Qwen2.5-Omni-7B Thinker (no Talker), 4-bit NF4; one forward pass scores the ten digits ``0..9``.

    Modes: ``audio_logit_sink`` (audio only, sink digits) and ``av_logit`` (audio + up to three keyframes).
    """

    model_id = QWEN_OMNI_MODEL
    bnb_skip_modules = ("audio_tower", "visual", "multi_modal_projector")
    max_image_side = 336

    def __init__(self, device: str = "cuda", model_id: str | None = None, max_image_side: int = 336) -> None:
        super().__init__(device, model_id)
        self.max_image_side = int(max_image_side)

    def load(self) -> None:
        import torch
        from transformers import AutoProcessor

        verify_prompts()
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": self._device_map()}
        if "gptq" not in self.model_id.lower() and self.device.startswith("cuda"):
            kwargs["quantization_config"] = self._bnb_4bit()
        try:
            from transformers import Qwen2_5OmniThinkerForConditionalGeneration

            self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(self.model_id, **kwargs)
        except (ValueError, OSError, KeyError) as exc:  # checkpoint keys prefixed with "thinker."
            log.info("thinker-only load failed (%s); loading the full model and dropping the talker", exc)
            from transformers import Qwen2_5OmniForConditionalGeneration

            full = Qwen2_5OmniForConditionalGeneration.from_pretrained(self.model_id, enable_audio_output=False,
                                                                       **kwargs)
            self.model = full.thinker
        self.model.eval()

    @staticmethod
    def user_prompt(mode: str, with_images: bool) -> str:
        _, task, _ = QWEN_OMNI_MODES[mode]
        return "\n\n".join([AV_KEYFRAME_PREAMBLE, task] if with_images else [task])

    def _encode(self, wav_path: str, mode: str, images: Sequence[Any]) -> dict[str, Any]:
        system, _, _ = QWEN_OMNI_MODES[mode]
        content: list[dict[str, Any]] = [{"type": "audio", "audio": str(wav_path)}]
        content += [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": self.user_prompt(mode, bool(images))})
        conversation = [{"role": "system", "content": [{"type": "text", "text": system}]},
                        {"role": "user", "content": content}]
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        return dict(self.processor(text=text, audio=[load_wav(wav_path)], images=list(images) or None,
                                   return_tensors="pt", padding=True))

    def predict(self, wav_path: str, mode: str, *, frames: Mapping[str, str] | None = None,
                baseline: Mapping[str, Any] | None = None) -> tuple[ModelOutput, list[float]]:
        """``(prediction, the ten digit logits)``; ``av_logit`` without readable frames is refused."""
        import torch

        if mode not in QWEN_OMNI_MODES:
            raise ValueError(f"Unknown Qwen-Omni mode {mode!r}")
        images = load_frames(frames, FRAME_KEYS, self.max_image_side) if QWEN_OMNI_MODES[mode][2] else []
        if QWEN_OMNI_MODES[mode][2] and not images:
            raise ValueError("av_logit needs at least one keyframe")
        digit_ids = [self._single_token_id(str(d)) for d in range(len(LOGIT_DIGIT_LABELS))]
        inputs = move_inputs(self._encode(wav_path, mode, images), self._input_device(),
                             getattr(self.model, "dtype", None))
        with torch.inference_mode():
            out = self.model(**inputs, use_cache=False)
        logits10 = out.logits[0, -1, digit_ids].float().cpu().tolist()
        del out, inputs
        return parse_logit_emotion_distribution(logits10, baseline), [float(x) for x in logits10]


# --- Qwen2-Audio PCLM DPO ---------------------------------------------------------------------------------------

PCLM_PREFIXES = ("pclm.", "sound_mid_mm_projectors.")
PCLM_BNB_SKIP_MODULES = ("audio_tower", "multi_modal_projector", "pclm", "sound_mid_mm_projectors")
PCLM_HINT = ("IHP-Lab/Qwen2-Audio_PCLM_DPO needs the upstream PCLM modelling code: stock "
             "Qwen2AudioForConditionalGeneration silently drops its pclm.* / sound_mid_mm_projectors.* weights. "
             f"Clone IHP-Lab/VoxParadox into {PCLM_REPO} or set PCLM_REPO=<repo> and "
             "PCLM_MODEL_CLASS=<module>:<Class> (or <module>.<Class>)")


def has_pclm_weights(parameter_names: Sequence[str]) -> bool:
    return any(f".{prefix}" in f".{name}" for name in parameter_names for prefix in PCLM_PREFIXES)


def pclm_settings() -> tuple[Path, str, str]:
    """``(repo, module, class)`` from ``PCLM_REPO`` / ``PCLM_MODEL_CLASS`` or the defaults."""
    repo = Path(os.environ.get("PCLM_REPO") or PCLM_REPO).expanduser()
    target = os.environ.get("PCLM_MODEL_CLASS") or PCLM_MODEL_CLASS
    if ":" in target:
        module_name, class_name = target.split(":", 1)
    elif "." in target:
        module_name, class_name = target.rsplit(".", 1)
    else:
        raise RuntimeError(f"PCLM_MODEL_CLASS={target!r} names no module; {PCLM_HINT}")
    return repo, module_name, class_name


def load_pclm_class() -> Any:
    """The upstream PCLM model class; raises (fail closed) when the code is missing."""
    repo, module_name, class_name = pclm_settings()
    if not repo.is_dir():
        raise RuntimeError(f"PCLM verifier refused: {repo} is not a folder; {PCLM_HINT}")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    try:
        return getattr(importlib.import_module(module_name), class_name)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(f"PCLM verifier refused: cannot import {module_name}.{class_name} from {repo}; "
                           f"{PCLM_HINT}") from exc


def pclm_compat_class(pclm_class: Any) -> Any:
    """Subclass that loads under transformers 5.x (``pad_token_id`` default, ``tie_weights(*a, **kw)``)."""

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
def pclm_bert_loader_patch(pclm_class: Any) -> Iterator[None]:
    """Inside the block, the PCLM module's nested ``prajjwal1/bert-small`` loads work under transformers 5.x.

    On the meta device an empty ``BertModel`` is built (the checkpoint holds every ``pclm.text_encoder.*``
    weight), otherwise ``BertModel.from_pretrained``; a failing fast tokenizer falls back to ``BertTokenizer``.
    Only the PCLM module's own names are patched, and they are restored on exit.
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
    return [name for name, param in model.named_parameters()
            if has_pclm_weights([name]) and getattr(getattr(param, "device", None), "type", None) == "meta"]


def check_pclm_loading(model: Any, loading_info: Any) -> None:
    """Refuse a model that lost PCLM weights (missing / mismatched keys, or parameters left on meta)."""
    if not has_pclm_weights([name for name, _ in model.named_parameters()]):
        raise RuntimeError(f"PCLM verifier refused: the loaded model has no PCLM modules; {PCLM_HINT}")
    if not isinstance(loading_info, Mapping):
        raise RuntimeError("PCLM verifier refused: transformers returned no loading info "
                           f"(output_loading_info), so the PCLM weights cannot be verified; {PCLM_HINT}")
    # non-persistent BERT buffers (position_ids / token_type_ids) are re-created by transformers 5.x
    missing = [k for k in (loading_info.get("missing_keys") or [])
               if has_pclm_weights([k]) and not k.endswith((".position_ids", ".token_type_ids"))]
    mismatched = [item[0] if isinstance(item, (list, tuple)) else str(item)
                  for item in (loading_info.get("mismatched_keys") or [])
                  if has_pclm_weights([item[0] if isinstance(item, (list, tuple)) else str(item)])]
    if missing or mismatched:
        raise RuntimeError(f"PCLM verifier refused: checkpoint did not load all PCLM weights "
                           f"(missing={missing[:3]}, mismatched={mismatched[:3]})")
    on_meta = pclm_meta_parameters(model)
    if on_meta:
        raise RuntimeError(f"PCLM verifier refused: PCLM parameters left on the meta device "
                           f"({len(on_meta)}, e.g. {on_meta[:3]})")


class PclmVpSinkModel(_ChatLogitModel):
    """IHP-Lab/Qwen2-Audio_PCLM_DPO, 4-bit NF4, scored on the VoxParadox ``vp_sink`` item (no prefill).

    Never falls back to stock Qwen2-Audio. Each call also returns the PCLM gate weights as telemetry.
    """

    model_id = QWEN2_AUDIO_DPO_MODEL
    bnb_skip_modules = PCLM_BNB_SKIP_MODULES

    def load(self) -> None:
        pclm_class = load_pclm_class()
        import torch
        from transformers import AutoProcessor

        verify_prompts()
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": self._device_map()}
        if self.device.startswith("cuda"):
            kwargs["quantization_config"] = self._bnb_4bit()
        compat = pclm_compat_class(pclm_class)
        with pclm_bert_loader_patch(pclm_class):
            # no retry without ``output_loading_info``: unverified PCLM weights are never accepted
            loaded = compat.from_pretrained(self.model_id, output_loading_info=True, **kwargs)
        model, loading_info = loaded if isinstance(loaded, tuple) and len(loaded) == 2 else (loaded, None)
        check_pclm_loading(model, loading_info)
        self.model = model.eval()
        if hasattr(self.model, "set_llm_tokenizer"):
            self.model.set_llm_tokenizer(self.processor.tokenizer)
        if hasattr(self.model, "validate_pclm_weights"):
            self.model.validate_pclm_weights()

    def _encode(self, wav_path: str) -> dict[str, Any]:
        conversation = [{"role": "system", "content": VP_SYSTEM_PROMPT},
                        {"role": "user", "content": [{"type": "audio", "audio_url": str(wav_path)},
                                                     {"type": "text", "text": VP_SINK_USER_PROMPT}]}]
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        text += VP_PREFILL
        return dict(self.processor(text=text, audio=[load_wav(wav_path)], sampling_rate=SAMPLE_RATE,
                                   return_tensors="pt", padding=True))

    def _gates(self, inputs: Mapping[str, Any]) -> dict[str, float]:
        """``pclm_gate_<i>`` of the first sample; telemetry only, never fails the clip."""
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
        except Exception as exc:  # noqa: BLE001 - telemetry only
            log.warning("PCLM gate telemetry failed: %s", exc)
            return {}

    def predict(self, wav_path: str, *, baseline: Mapping[str, Any] | None = None
                ) -> tuple[ModelOutput, list[float]]:
        """``(prediction, the ten answer logits in LOGIT_DIGIT_LABELS order)``."""
        import torch

        token_ids = [self._single_token_id(token) for token in VP_SINK_LETTERS]
        inputs = move_inputs(self._encode(wav_path), self._input_device(), getattr(self.model, "dtype", None))
        with torch.inference_mode():
            out = self.model(**inputs, use_cache=False)
            gates = self._gates(inputs)
        logits = out.logits[0, -1, token_ids].float().cpu().tolist()
        del out, inputs
        pred = parse_logit_emotion_distribution(logits, baseline)
        if gates:
            pred["events"] = {**(pred.get("events") or {}), **gates}
        return pred, [float(x) for x in logits]


def default_model_factory(name: str, device: str, *, max_image_side: int = 336) -> EmotionModel:
    """Production adapters by role: ``emotion2vec``, ``ast``, ``qwen_omni``, ``pclm``.

    ``max_image_side`` (``emotions.max_image_side``) sizes the keyframes Qwen2.5-Omni sees.
    """
    classes: dict[str, type[EmotionModel]] = {"emotion2vec": Emotion2VecModel, "ast": AstEventModel,
                                              "qwen_omni": QwenOmniLogitModel, "pclm": PclmVpSinkModel}
    if name not in classes:
        raise KeyError(f"Unknown emotion model {name!r}")
    if name == "qwen_omni":
        return QwenOmniLogitModel(device, max_image_side=max_image_side)
    return classes[name](device)

