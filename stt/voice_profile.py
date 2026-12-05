"""Perceptual voice profile of a speaker from the clean vocal stem (Voice Twin v2, Milestone 7 wave 2).

The donor matcher (``stt.donor_cast``) compares a person heard in the episode with the donors of the ESpeech library.
Version 1 compared one voice print (``resnet293-ft``), a median pitch measured with ``librosa.yin`` on the mixed
episode audio (music and effects bend it) and an estimated age. Version 2 measures on the *vocal stem* (Hybrid
Demucs, cached by the mix as ``separation/vocals.16k.wav``) and describes the voice the way a listener hears it:

* pitch: SwiftF0 (a small CPU ONNX model, far steadier than ``yin`` under noise): median, 10th / 90th percentile and
  the inter-quartile range in semitones (``PitchStats``);
* apparent vocal tract length: Burg formants F1-F4 (``praat-parselmouth``) on voiced frames, the single-tube formant
  spacing estimate (``estimate_vtl_cm``): a long tract sounds big and dark, a short one small and bright;
* voice quality: a fixed, ordered subset of the eGeMAPS v02 functionals (``opensmile``; ``EGEMAPS_KEYS``):
  formants and bandwidths, harmonics-to-noise ratio, spectral tilt, jitter, shimmer, loudness variation;
* neural timbre: mean + standard deviation pooling of chosen ``microsoft/wavlm-large`` layers (``WAVLM_LAYERS``,
  picked by benchmark B1), L2-normalized;
* identity: the ``resnet293-ft`` voice print (``stt.refine_speakers.make_embedder``);
* manner: arousal / dominance / valence of ``audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`` and a
  ``manner`` tag (``"calm"`` / ``"energetic"``);
* age and gender probabilities (``stt.voice.AgeGenderEstimator``), on the stem too.

Every model loads lazily on first use and ``VoiceProfiler.close()`` releases it (and the GPU memory). Each
extractor is a plain callable, so tests inject stubs. A model that cannot be loaded is switched off for the rest of
the run (one warning), a failed measurement leaves its feature empty; running out of GPU memory is the exception:
it is always raised, so the caller can move to the CPU. A speaker heard in many spans gets one profile from
``aggregate_profiles``: calm, long enough spans are preferred for pitch and timbre, the manner (arousal) is taken
over all spans, values are duration-weighted, and ``is_mixed`` flags a profile whose spans disagree (probably two
people in one cluster).

Weights of the non-commercial research stack (audeering models, X-Voice-era tooling) restrict the use of this module
to non-commercial work, like the rest of the clone-voice pipeline.
"""

from __future__ import annotations

import gc
import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

PROFILE_RATE = 16_000
WAVLM_MODEL = "microsoft/wavlm-large"
# hidden states of WavLM-Large pooled for the timbre vector (0 = the convolutional front end, 1..24 the
# transformer layers). Benchmark B1 (96 EN/JA -> RU pairs, language-centred cosine) swept layers 0-24 and bands:
# layer 3 was best (own Russian voice top-1 0.938 / top-3 0.990, Spearman 0.723 to the same-language ranking;
# layers 2 / 4 / 4-6 0.865-0.948 top-1, layers >= 12 fall to 0.35-0.63: they encode words, not the voice)
WAVLM_LAYERS: tuple[int, ...] = (3,)
EMOTION_MODEL = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
EMBEDDING_MODEL = "resnet293-ft"

# eGeMAPS v02 functionals of the voice quality vector, in this order (``egemaps`` of profiles and manifests)
EGEMAPS_KEYS: tuple[str, ...] = (
    "F1frequency_sma3nz_amean", "F1bandwidth_sma3nz_amean", "F1amplitudeLogRelF0_sma3nz_amean",
    "F2frequency_sma3nz_amean", "F2bandwidth_sma3nz_amean", "F2amplitudeLogRelF0_sma3nz_amean",
    "F3frequency_sma3nz_amean", "F3bandwidth_sma3nz_amean", "F3amplitudeLogRelF0_sma3nz_amean",
    "HNRdBACF_sma3nz_amean", "logRelF0-H1-H2_sma3nz_amean", "logRelF0-H1-A3_sma3nz_amean",
    "alphaRatioV_sma3nz_amean", "hammarbergIndexV_sma3nz_amean",
    "slopeV0-500_sma3nz_amean", "slopeV500-1500_sma3nz_amean",
    "jitterLocal_sma3nz_amean", "shimmerLocaldB_sma3nz_amean",
    "loudness_sma3_stddevNorm", "loudness_sma3_pctlrange0-2",
    "mfcc1V_sma3nz_amean", "mfcc2V_sma3nz_amean", "mfcc3V_sma3nz_amean", "mfcc4V_sma3nz_amean",
)

F0_MIN_HZ = 55.0
F0_MAX_HZ = 600.0
VOICED_CONFIDENCE = 0.5  # SwiftF0's calibrated voicing threshold
MIN_VOICED_FRAMES = 12  # about 0.2 s of voiced speech for a pitch estimate
SPEED_OF_SOUND_CM_S = 35_000.0
VTL_RANGE_CM = (9.0, 22.0)  # plausible adult / adolescent single-tube lengths
MIN_FORMANT_FRAMES = 10
MAX_CLIP_S = 20.0  # longer audio is cut for the neural models (memory; the voice does not change)
MIN_PROFILE_S = 0.5  # voiced speech a span needs to describe a voice at all

# arousal from which a span counts as "energetic" (excited, shouting): the top quarter of the 96 calm reference
# clips of B1 starts at 0.70 (their quartiles 0.52 / 0.62 / 0.70)
ENERGETIC_AROUSAL = 0.70
MIXED_PITCH_IQR_ST = 4.5  # spans of one speaker whose median pitches spread this much: two people?
MIXED_EMBEDDING_COS = 0.50  # mean cosine of span voice prints to their centroid below this: two people?


# --------------------------------------------------------------------------------------------------------------
# profile


def _rounded(value: Any, digits: int = 3) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return round(out, digits) if math.isfinite(out) else None


def _vector(value: Any) -> list[float] | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        return None
    return [round(float(x), 6) for x in arr]


def unit(vector: Any) -> np.ndarray:
    """Float32 unit vector (empty for an empty / zero / non-finite one)."""
    if vector is None:
        return np.zeros(0, dtype=np.float32)
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        return np.zeros(0, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return (arr / norm).astype(np.float32) if norm > 1e-9 else np.zeros(0, dtype=np.float32)


@dataclass
class PitchStats:
    """Pitch distribution of voiced frames (Hz) and its inter-quartile range in semitones."""

    f0_median_hz: float
    f0_p10_hz: float
    f0_p90_hz: float
    f0_iqr_st: float
    voiced_s: float


@dataclass
class VoiceProfile:
    """What a voice sounds like, JSON-serializable (``to_dict`` / ``from_dict``). Every field may be missing
    (None): a short span, a failed model or a v1 donor library."""

    duration_s: float = 0.0
    voiced_s: float = 0.0
    f0_median_hz: float | None = None
    f0_p10_hz: float | None = None
    f0_p90_hz: float | None = None
    f0_iqr_st: float | None = None
    vtl_cm: float | None = None
    egemaps: list[float] | None = None
    wavlm: list[float] | None = None
    embedding: list[float] | None = None
    arousal: float | None = None
    dominance: float | None = None
    valence: float | None = None
    manner: str | None = None
    age: float | None = None
    p_female: float | None = None
    p_child: float | None = None
    spans: int = 1
    is_mixed: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if not out["extra"]:
            out.pop("extra")
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> VoiceProfile:
        """A profile from a dict (unknown keys ignored, bad values dropped)."""
        if isinstance(data, VoiceProfile):
            return data
        data = dict(data or {})
        names = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for name in names:
            if name not in data:
                continue
            value = data[name]
            if name in ("egemaps", "wavlm", "embedding"):
                kwargs[name] = _vector(value)
            elif name in ("manner",):
                kwargs[name] = str(value) if value else None
            elif name == "spans":
                kwargs[name] = int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 1
            elif name == "is_mixed":
                kwargs[name] = bool(value)
            elif name == "extra":
                kwargs[name] = dict(value) if isinstance(value, Mapping) else {}
            elif name in ("duration_s", "voiced_s"):
                kwargs[name] = _rounded(value) or 0.0
            else:
                kwargs[name] = _rounded(value, 4)
        return cls(**kwargs)

    @property
    def has_v2(self) -> bool:
        """Whether the profile holds a Voice Twin v2 measurement (beyond pitch median, print and age)."""
        return bool(self.wavlm or self.egemaps or self.vtl_cm or self.f0_p10_hz)


def manner_of(arousal: float | None) -> str | None:
    """``"energetic"`` from ``ENERGETIC_AROUSAL`` on, else ``"calm"`` (None without arousal)."""
    if arousal is None or not math.isfinite(float(arousal)):
        return None
    return "energetic" if float(arousal) >= ENERGETIC_AROUSAL else "calm"


# --------------------------------------------------------------------------------------------------------------
# acoustic features


def mono16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """``audio`` as mono float32 at ``PROFILE_RATE``."""
    mono = np.asarray(audio, dtype=np.float32)
    if mono.ndim > 1:
        mono = mono.mean(axis=0 if mono.shape[0] < mono.shape[-1] else 1)
    if int(sample_rate) != PROFILE_RATE and mono.size:
        import soxr

        mono = soxr.resample(mono, int(sample_rate), PROFILE_RATE)
    return np.ascontiguousarray(mono, dtype=np.float32)


_SWIFT: Any = None


def _swift_detector() -> Any:
    global _SWIFT
    if _SWIFT is None:
        from swift_f0 import SwiftF0

        _SWIFT = SwiftF0(threads=2)
    return _SWIFT


def pitch_track(audio: np.ndarray, sample_rate: int, *, fmin: float = F0_MIN_HZ, fmax: float = F0_MAX_HZ,
                detector: Any = None) -> np.ndarray:
    """Pitch (Hz) of the voiced 16 ms frames of ``audio`` (SwiftF0; empty when nothing is voiced)."""
    mono = mono16k(audio, sample_rate)
    if mono.size < 2048 or not np.isfinite(mono).all() or float(np.abs(mono).max(initial=0.0)) < 1e-4:
        return np.zeros(0, dtype=np.float64)
    result = (detector or _swift_detector()).detect(mono, PROFILE_RATE, fmin=fmin, fmax=fmax)
    pitch = np.asarray(result.pitch_hz, dtype=np.float64)
    conf = np.asarray(result.confidence, dtype=np.float64)
    keep = (conf >= VOICED_CONFIDENCE) & np.isfinite(pitch) & (pitch >= fmin) & (pitch <= fmax)
    return pitch[keep]


def pitch_stats(frames_hz: np.ndarray, frame_s: float = 0.016) -> PitchStats | None:
    """Distribution of voiced pitch frames (None below ``MIN_VOICED_FRAMES``)."""
    f0 = np.asarray(frames_hz, dtype=np.float64)
    f0 = f0[np.isfinite(f0) & (f0 > 0)]
    if f0.size < MIN_VOICED_FRAMES:
        return None
    st = 12.0 * np.log2(f0)
    q25, q75 = np.percentile(st, [25, 75])
    return PitchStats(f0_median_hz=round(float(np.median(f0)), 2),
                      f0_p10_hz=round(float(np.percentile(f0, 10)), 2),
                      f0_p90_hz=round(float(np.percentile(f0, 90)), 2),
                      f0_iqr_st=round(float(q75 - q25), 3), voiced_s=round(f0.size * frame_s, 3))


def estimate_pitch(audio: np.ndarray, sample_rate: int, *, fmin: float = F0_MIN_HZ, fmax: float = F0_MAX_HZ,
                   detector: Any = None) -> PitchStats | None:
    """``PitchStats`` of ``audio`` with SwiftF0 (None for too short or unvoiced audio)."""
    return pitch_stats(pitch_track(audio, sample_rate, fmin=fmin, fmax=fmax, detector=detector))


def estimate_f0_swift(audio: np.ndarray, sample_rate: int = PROFILE_RATE, *, fmin: float = F0_MIN_HZ,
                      fmax: float = F0_MAX_HZ, detector: Any = None) -> float | None:
    """Median pitch (Hz) of the voiced frames of ``audio`` by SwiftF0, the robust replacement of
    ``stt.donor_cast.estimate_f0_hz`` (``librosa.yin``); None for too short or unvoiced audio."""
    stats = estimate_pitch(audio, sample_rate, fmin=fmin, fmax=fmax, detector=detector)
    return None if stats is None else stats.f0_median_hz


def estimate_vtl_cm(audio: np.ndarray, sample_rate: int, *, f0_hint_hz: float | None = None) -> float | None:
    """Apparent vocal tract length (cm) from the Burg formants F1-F4 of voiced frames.

    Per frame the formant spacing ``dF`` is the least-squares fit of ``F_i = (2i - 1) / 2 * dF`` (a uniform tube
    closed at the glottis), the length ``c / (2 dF)``; the answer is the median over frames, None for fewer than
    ``MIN_FORMANT_FRAMES`` usable frames or an implausible length. The formant ceiling follows the pitch: 5000 Hz
    for low voices, 5500 Hz for high ones."""
    try:
        import parselmouth
    except ImportError:  # pragma: no cover - the research stack is part of subs_env
        return None
    mono = mono16k(audio, sample_rate)
    if mono.size < PROFILE_RATE // 4 or float(np.abs(mono).max(initial=0.0)) < 1e-4:
        return None
    try:
        sound = parselmouth.Sound(mono.astype(np.float64), sampling_frequency=PROFILE_RATE)
        ceiling = 5000.0 if (f0_hint_hz or 0.0) and float(f0_hint_hz) < 160.0 else 5500.0
        formant = sound.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=ceiling,
                                        window_length=0.025, pre_emphasis_from=50.0)
        pitch = sound.to_pitch(time_step=0.01, pitch_floor=F0_MIN_HZ, pitch_ceiling=F0_MAX_HZ)
    except Exception as error:  # noqa: BLE001 - praat refuses odd audio; the feature is optional
        log.debug("formants not measured: %s", error)
        return None
    spacings: list[float] = []
    weights = np.asarray([(2 * i - 1) / 2.0 for i in range(1, 5)])
    for t in formant.ts():
        f0 = pitch.get_value_at_time(t)
        if not f0 or not math.isfinite(f0):
            continue
        values = np.asarray([formant.get_value_at_time(i, t) for i in range(1, 5)], dtype=np.float64)
        if not np.isfinite(values).all() or (np.diff(values) <= 0).any() or values[0] < 150:
            continue
        spacings.append(float(values @ weights / (weights @ weights)))
    if len(spacings) < MIN_FORMANT_FRAMES:
        return None
    vtl = SPEED_OF_SOUND_CM_S / (2.0 * float(np.median(spacings)))
    return round(vtl, 3) if VTL_RANGE_CM[0] <= vtl <= VTL_RANGE_CM[1] else None


_SMILE: Any = None


def _smile() -> Any:
    global _SMILE
    if _SMILE is None:
        import opensmile

        _SMILE = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                 feature_level=opensmile.FeatureLevel.Functionals)
    return _SMILE


def egemaps_vector(audio: np.ndarray, sample_rate: int, *, smile: Any = None) -> list[float] | None:
    """The ``EGEMAPS_KEYS`` functionals of ``audio`` (None for too short audio or a failed measurement)."""
    mono = mono16k(audio, sample_rate)
    if mono.size < PROFILE_RATE // 2 or float(np.abs(mono).max(initial=0.0)) < 1e-4:
        return None
    try:
        frame = (smile or _smile()).process_signal(mono, PROFILE_RATE)
        row = frame.iloc[0]
        values = [float(row[key]) for key in EGEMAPS_KEYS]
    except Exception as error:  # noqa: BLE001 - optional feature
        log.debug("eGeMAPS not measured: %s", error)
        return None
    return [round(v, 6) for v in values] if all(math.isfinite(v) for v in values) else None


# --------------------------------------------------------------------------------------------------------------
# neural models


def _torch_device(device: str) -> str:
    if device.startswith("cuda"):
        try:
            import torch

            if not torch.cuda.is_available():
                return "cpu"
        except ImportError:  # pragma: no cover
            return "cpu"
    return device


def free_gpu_memory() -> None:
    """Collect garbage and give the CUDA cache back (a hint; never fails)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as error:  # noqa: BLE001 - only a memory hint
        log.debug("cuda cache not emptied: %s", error)


class WavLMEncoder:
    """Mean + std pooled hidden states of ``microsoft/wavlm-large`` (lazy; ``close()`` frees the GPU)."""

    def __init__(self, device: str = "cuda", *, layers: Sequence[int] = WAVLM_LAYERS,
                 model_name: str = WAVLM_MODEL) -> None:
        self.device = _torch_device(device)
        self.layers = tuple(int(x) for x in layers)
        self.model_name = model_name
        self._model: Any = None
        self._extractor: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoFeatureExtractor, WavLMModel

        self._extractor = AutoFeatureExtractor.from_pretrained(self.model_name)
        self._model = WavLMModel.from_pretrained(self.model_name).to(self.device).eval()

    def pooled_layers(self, audio: np.ndarray, sample_rate: int = PROFILE_RATE) -> np.ndarray:
        """``(hidden states, 2 * width)``: mean and std over time of every hidden state (front end + layers)."""
        import torch

        self.load()
        mono = mono16k(audio, sample_rate)[: int(MAX_CLIP_S * PROFILE_RATE)]
        values = self._extractor(mono, sampling_rate=PROFILE_RATE, return_tensors="pt")["input_values"]
        with torch.inference_mode():
            out = self._model(values.to(self.device), output_hidden_states=True)
        stacked = torch.stack(out.hidden_states, dim=0)[:, 0]  # (layers, frames, width)
        pooled = torch.cat([stacked.mean(dim=1), stacked.std(dim=1, unbiased=False)], dim=-1)
        return pooled.float().cpu().numpy()

    def __call__(self, audio: np.ndarray, sample_rate: int = PROFILE_RATE) -> np.ndarray:
        """Unit timbre vector: the pooled ``layers`` averaged."""
        pooled = self.pooled_layers(audio, sample_rate)
        return unit(pooled[list(self.layers)].mean(axis=0))

    def close(self) -> None:
        self._model = None
        self._extractor = None
        free_gpu_memory()


class EmotionEstimator:
    """Arousal, dominance and valence (about 0..1) of ``audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim``."""

    def __init__(self, device: str = "cuda", model_name: str = EMOTION_MODEL) -> None:
        self.device = _torch_device(device)
        self.model_name = model_name
        self._model: Any = None
        self._extractor: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from torch import nn
        from transformers import Wav2Vec2FeatureExtractor
        from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

        class RegressionHead(nn.Module):
            def __init__(self, config: Any) -> None:
                super().__init__()
                self.dense = nn.Linear(config.hidden_size, config.hidden_size)
                self.dropout = nn.Dropout(config.final_dropout)
                self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

            def forward(self, x: Any) -> Any:
                return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

        class EmotionModel(Wav2Vec2PreTrainedModel):
            def __init__(self, config: Any) -> None:
                super().__init__(config)
                self.wav2vec2 = Wav2Vec2Model(config)
                self.classifier = RegressionHead(config)
                self.post_init()

            def forward(self, input_values: Any) -> Any:
                hidden = self.wav2vec2(input_values)[0].mean(dim=1)
                return self.classifier(hidden)

        self._torch = torch
        self._extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_name)
        self._model = EmotionModel.from_pretrained(self.model_name).to(self.device).eval()

    def predict(self, audio: np.ndarray, sample_rate: int = PROFILE_RATE) -> tuple[float, float, float]:
        """``(arousal, dominance, valence)`` of a clip."""
        self.load()
        mono = mono16k(audio, sample_rate)[: int(MAX_CLIP_S * PROFILE_RATE)]
        values = self._extractor(mono, sampling_rate=PROFILE_RATE, return_tensors="pt")["input_values"]
        with self._torch.inference_mode():
            out = self._model(values.to(self.device))[0].float().cpu().numpy()
        return float(out[0]), float(out[1]), float(out[2])

    def close(self) -> None:
        self._model = None
        self._extractor = None
        free_gpu_memory()


# --------------------------------------------------------------------------------------------------------------
# profiler


Extractor = Callable[[np.ndarray], Any]

_MODEL_ATTRS = {"embedder": "_embedder", "wavlm": "_wavlm", "emotion": "_emotion", "age": "_age"}


def is_cuda_oom(error: BaseException) -> bool:
    """Whether ``error`` says the GPU ran out of memory (``torch.cuda.OutOfMemoryError`` or a ``RuntimeError``
    with "out of memory" in its text, which is how older torch and some CUDA libraries report it)."""
    if type(error).__name__ == "OutOfMemoryError":
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


class VoiceProfiler:
    """All extractors of a ``VoiceProfile``, loaded on first use.

    ``device`` is used by the neural models (``"cuda"`` falls back to the CPU without a GPU). Any extractor may be
    replaced (tests, or a caller that already holds a model) or disabled with ``False``:
    ``embedder(audio16k) -> vector``, ``wavlm(audio16k) -> unit vector``, ``emotion.predict(audio16k) -> (a, d, v)``,
    ``age_gender.predict(audio16k) -> (age, [p_female, p_male, p_child])``, ``pitch(audio16k, rate) -> PitchStats``,
    ``vtl(audio16k, rate, f0_hint_hz=...) -> cm``, ``egemaps(audio16k, rate) -> list``."""

    def __init__(self, device: str = "cuda", *, embedder: Any = None, wavlm: Any = None, emotion: Any = None,
                 age_gender: Any = None, pitch: Any = None, vtl: Any = None, egemaps: Any = None,
                 wavlm_layers: Sequence[int] = WAVLM_LAYERS) -> None:
        self.device = _torch_device(device)
        self._embedder = embedder
        self._wavlm = wavlm
        self._emotion = emotion
        self._age = age_gender
        self._pitch = pitch if pitch is not None else estimate_pitch
        self._vtl = vtl if vtl is not None else estimate_vtl_cm
        self._egemaps = egemaps if egemaps is not None else egemaps_vector
        self._wavlm_layers = tuple(wavlm_layers)
        self._owned: list[Any] = []
        self._disabled: set[str] = set()  # models that could not be loaded: not tried again

    # lazily built models -------------------------------------------------------------------------------------
    def _load(self, name: str, factory: Callable[[], Any]) -> Any:
        """The model ``name``, built with ``factory`` on first use. A model that cannot be loaded (missing weights,
        a broken package) is logged once and switched off for good: without this the load would be retried, and
        fail, on every clip. Running out of GPU memory is raised instead, so the caller can retry on the CPU."""
        attr = _MODEL_ATTRS[name]
        if getattr(self, attr) is None:
            try:
                model = factory()
                load = getattr(model, "load", None)
                if callable(load):
                    load()  # the weights now, not inside the first measurement
            except Exception as error:  # noqa: BLE001 - one missing model must not stop the episode
                if is_cuda_oom(error):
                    raise
                log.warning("voice profile: %s model not loaded, feature switched off (%s: %s)", name,
                            type(error).__name__, error)
                self._disabled.add(name)
                setattr(self, attr, False)
                return None
            setattr(self, attr, model)
            self._owned.append(name)
        return getattr(self, attr) or None

    def _get_embedder(self) -> Any:
        def make() -> Any:
            from stt.refine_speakers import make_embedder

            return make_embedder(EMBEDDING_MODEL, self.device)

        return self._load("embedder", make)

    def _get_wavlm(self) -> Any:
        return self._load("wavlm", lambda: WavLMEncoder(self.device, layers=self._wavlm_layers))

    def _get_emotion(self) -> Any:
        return self._load("emotion", lambda: EmotionEstimator(self.device))

    def _get_age(self) -> Any:
        def make() -> Any:
            from stt.voice import AgeGenderEstimator

            return AgeGenderEstimator(self.device)

        return self._load("age", make)

    def profile(self, audio: np.ndarray, sample_rate: int = PROFILE_RATE) -> VoiceProfile:
        """Every feature of one clip / span (missing ones stay None; a failed model is logged, not raised, except
        a GPU out of memory error). The neural models hear at most ``MAX_CLIP_S`` of the clip."""
        mono = mono16k(audio, sample_rate)
        clip = mono[: int(MAX_CLIP_S * PROFILE_RATE)]  # attention memory grows with the square of the length
        prof = VoiceProfile(duration_s=round(mono.size / PROFILE_RATE, 3))
        stats = _safe("pitch", lambda: self._pitch(mono, PROFILE_RATE))
        if stats is not None:
            prof.f0_median_hz, prof.f0_p10_hz = stats.f0_median_hz, stats.f0_p10_hz
            prof.f0_p90_hz, prof.f0_iqr_st, prof.voiced_s = stats.f0_p90_hz, stats.f0_iqr_st, stats.voiced_s
        if mono.size < int(MIN_PROFILE_S * PROFILE_RATE):
            return prof
        prof.vtl_cm = _rounded(_safe("vtl", lambda: self._vtl(mono, PROFILE_RATE, f0_hint_hz=prof.f0_median_hz)))
        prof.egemaps = _vector(_safe("egemaps", lambda: self._egemaps(mono, PROFILE_RATE)))
        embedder = self._get_embedder() if self._embedder is not False else None
        if embedder is not None:
            vec = unit(_safe("embedding", lambda: embedder(clip)))
            prof.embedding = _vector(vec) if vec.size else None
        wavlm = self._get_wavlm() if self._wavlm is not False else None
        if wavlm is not None:
            vec = unit(_safe("wavlm", lambda: wavlm(mono)))
            prof.wavlm = _vector(vec) if vec.size else None
        emotion = self._get_emotion() if self._emotion is not False else None
        if emotion is not None:
            adv = _safe("emotion", lambda: emotion.predict(mono))
            if adv is not None:
                prof.arousal, prof.dominance, prof.valence = (_rounded(x, 4) for x in adv)
                prof.manner = manner_of(prof.arousal)
        age = self._get_age() if self._age is not False else None
        if age is not None:
            out = _safe("age", lambda: age.predict(clip))
            if out is not None:
                years, probs = out
                prof.age = _rounded(years, 1)
                probs = np.asarray(probs, dtype=np.float64).reshape(-1)
                if probs.size >= 3:
                    prof.p_female, prof.p_child = _rounded(probs[0]), _rounded(probs[2])
        return prof

    def profile_spans(self, audio: np.ndarray, spans: Sequence[tuple[float, float]], *,
                      sample_rate: int = PROFILE_RATE, offset_s: float = 0.0,
                      prefer_calm: bool = True) -> VoiceProfile | None:
        """One aggregated profile of ``spans`` (seconds in media time; ``offset_s`` is where ``audio`` starts)."""
        pieces = [cut_span(audio, sample_rate, span, offset_s) for span in spans]
        profiles = [self.profile(p, sample_rate) for p in pieces if p.size >= int(MIN_PROFILE_S * sample_rate)]
        return aggregate_profiles(profiles, prefer_calm=prefer_calm)

    def close(self) -> None:
        """Release the models this profiler loaded itself (and the GPU cache)."""
        for name in self._owned:
            attr = _MODEL_ATTRS[name]
            model = getattr(self, attr)
            close = getattr(model, "close", None)
            if callable(close):
                close()
            setattr(self, attr, None)
        self._owned.clear()
        free_gpu_memory()

    def __enter__(self) -> VoiceProfiler:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _safe(name: str, fn: Callable[[], Any]) -> Any:
    """``fn()``, or None with a warning when it fails. A GPU out of memory error is raised: swallowed, it would
    leave every later clip without features instead of letting the caller fall back to the CPU."""
    try:
        return fn()
    except Exception as error:  # noqa: BLE001 - one failed extractor leaves its feature empty
        if is_cuda_oom(error):
            raise
        log.warning("voice profile: %s not measured (%s: %s)", name, type(error).__name__, error)
        return None


def cut_span(audio: np.ndarray, sample_rate: int, span: tuple[float, float], offset_s: float = 0.0) -> np.ndarray:
    """``audio[start:end]`` of a span in media seconds (``offset_s``: media time of ``audio``'s first sample)."""
    n = len(audio)
    lo = min(max(int(round((float(span[0]) - offset_s) * sample_rate)), 0), n)
    hi = min(max(int(round((float(span[1]) - offset_s) * sample_rate)), 0), n)
    return np.asarray(audio[lo:hi], dtype=np.float32) if hi > lo else np.zeros(0, dtype=np.float32)


# --------------------------------------------------------------------------------------------------------------
# aggregation


def _weighted_median(values: Sequence[float], weights: Sequence[float]) -> float:
    order = np.argsort(values)
    v = np.asarray(values, dtype=np.float64)[order]
    w = np.asarray(weights, dtype=np.float64)[order]
    cum = np.cumsum(w)
    return float(v[int(np.searchsorted(cum, 0.5 * cum[-1]))])


def aggregate_profiles(profiles: Sequence[VoiceProfile | Mapping[str, Any]], *,
                       prefer_calm: bool = True, min_voiced_s: float = MIN_PROFILE_S) -> VoiceProfile | None:
    """One profile of a speaker from per-span profiles.

    Spans with at least ``min_voiced_s`` of voiced speech count (all spans when none has that much); with
    ``prefer_calm`` the energetic ones (shouts) are left out when calm spans exist. Pitch values and the tract
    length are duration-weighted medians, vectors duration-weighted means (prints and timbre re-normalized), the
    rest weighted means. Arousal, dominance and valence (and so ``manner``) are the exception: they are averaged
    over all counted spans, the energetic ones too. Taken from the calm subset alone they would call every lively
    speaker calm and pick the calm clip of the donor for them. ``is_mixed`` is set when the spans' median pitches
    spread more than ``MIXED_PITCH_IQR_ST`` semitones (inter-quartile range) or their voice prints sit far from
    their centroid (``MIXED_EMBEDDING_COS``)."""
    profs = [VoiceProfile.from_dict(p) if not isinstance(p, VoiceProfile) else p for p in profiles]
    profs = [p for p in profs if p.duration_s > 0 or p.voiced_s > 0]
    if not profs:
        return None
    usable = [p for p in profs if p.voiced_s >= min_voiced_s] or profs
    voiced = usable  # before the calm filter: how the speaker talks on the whole
    if prefer_calm:
        calm = [p for p in usable if p.manner != "energetic"]
        if calm and len(calm) < len(usable) and any(p.arousal is not None for p in calm):
            usable = calm
    def weight(p: VoiceProfile) -> float:
        return max(p.voiced_s, 0.05 * p.duration_s, 1e-3)

    weights = [weight(p) for p in usable]
    out = VoiceProfile(duration_s=round(sum(p.duration_s for p in usable), 3),
                       voiced_s=round(sum(p.voiced_s for p in usable), 3), spans=len(usable))

    def wmedian(attr: str) -> float | None:
        pairs = [(getattr(p, attr), w) for p, w in zip(usable, weights) if getattr(p, attr) is not None]
        return round(_weighted_median([a for a, _ in pairs], [w for _, w in pairs]), 3) if pairs else None

    def wmean(attr: str, among: Sequence[VoiceProfile] = usable) -> float | None:
        pairs = [(getattr(p, attr), weight(p)) for p in among if getattr(p, attr) is not None]
        return round(float(np.average([a for a, _ in pairs], weights=[w for _, w in pairs])), 4) if pairs else None

    def wvec(attr: str, normalize: bool) -> list[float] | None:
        pairs = [(np.asarray(getattr(p, attr), dtype=np.float64), w) for p, w in zip(usable, weights)
                 if getattr(p, attr)]
        dims = {v.size for v, _ in pairs}
        if not pairs or len(dims) != 1:
            return None
        mean = np.sum([v * w for v, w in pairs], axis=0) / sum(w for _, w in pairs)
        return _vector(unit(mean)) if normalize else _vector(mean)

    for attr in ("f0_median_hz", "f0_p10_hz", "f0_p90_hz", "f0_iqr_st", "vtl_cm"):
        setattr(out, attr, wmedian(attr))
    for attr in ("age", "p_female", "p_child"):
        setattr(out, attr, wmean(attr))
    for attr in ("arousal", "dominance", "valence"):
        setattr(out, attr, wmean(attr, voiced))
    out.manner = manner_of(out.arousal)
    out.egemaps = wvec("egemaps", normalize=False)
    out.wavlm = wvec("wavlm", normalize=True)
    out.embedding = wvec("embedding", normalize=True)
    medians = [12.0 * math.log2(p.f0_median_hz) for p in usable if p.f0_median_hz]
    if len(medians) >= 3:
        q25, q75 = np.percentile(medians, [25, 75])
        if float(q75 - q25) > MIXED_PITCH_IQR_ST:
            out.is_mixed = True
    prints = [unit(p.embedding) for p in usable if p.embedding]
    if len(prints) >= 3 and out.embedding:
        centroid = unit(out.embedding)
        if all(v.size == centroid.size for v in prints):
            if float(np.mean([v @ centroid for v in prints])) < MIXED_EMBEDDING_COS:
                out.is_mixed = True
    if any(p.is_mixed for p in usable):
        out.is_mixed = True
    return out


# --------------------------------------------------------------------------------------------------------------
# episode vocals


def source_offset_s(episode_dir: Path) -> float:
    """Media time of the first sample of the episode's ``audio.wav`` (``source.json["start"]``; 0)."""
    path = Path(episode_dir) / "source.json"
    if not path.is_file():
        return 0.0
    try:
        source = json.loads(path.read_text(encoding="utf-8"))
        value = float(source.get("start") or 0.0) if isinstance(source, dict) else 0.0
    except (OSError, ValueError, TypeError) as error:
        log.warning("%s not read (%s): no offset", path, error)
        return 0.0
    return value if math.isfinite(value) else 0.0


def merge_spans(spans: Sequence[tuple[float, float]], pad_s: float = 0.0,
                gap_s: float = 0.0) -> list[tuple[float, float]]:
    """``spans`` padded by ``pad_s`` and merged where they overlap or are closer than ``gap_s``."""
    out: list[list[float]] = []
    for start, end in sorted((float(a) - pad_s, float(b) + pad_s) for a, b in spans if float(b) > float(a)):
        start = max(start, 0.0)
        if out and start <= out[-1][1] + gap_s:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return [(a, b) for a, b in out]


def load_episode_vocals(episode_dir: Path, spans_s: Sequence[tuple[float, float]] | None = None, *,
                        device: str = "cuda", pad_s: float = 1.0, separator_factory: Any = None,
                        ) -> tuple[np.ndarray, int]:
    """The episode's vocal stem as mono float32 at 16 kHz, aligned with ``audio.wav`` (sample 0 is media time
    ``source_offset_s``), and its rate.

    The mix's cached stem comes first (``separation/vocals.16k.wav`` through ``stt.mix.load_cached_vocals_mono``,
    which checks that it is of this audio and interval). Without one Hybrid Demucs separates only ``spans_s`` (media
    seconds, padded by ``pad_s`` and merged; everything else stays silent) or, with ``spans_s=None``, the whole
    episode (then kept in ``separation/`` for later stages). The separator is released (and the GPU cache emptied)
    before returning, also when the separation fails. ``FileNotFoundError`` without ``audio.wav``."""
    import soundfile as sf

    from stt.mix import load_cached_vocals_mono

    episode_dir = Path(episode_dir)
    audio_path = episode_dir / "audio.wav"
    if not audio_path.is_file():
        raise FileNotFoundError(f"no audio.wav in {episode_dir}")
    info = sf.info(str(audio_path))
    n_samples = int(round(info.frames * PROFILE_RATE / info.samplerate))
    offset = source_offset_s(episode_dir)
    cached = load_cached_vocals_mono(episode_dir / "separation", PROFILE_RATE, n_samples, expected_start_s=offset,
                                     audio_path=audio_path)
    if cached is not None:
        return np.asarray(cached, dtype=np.float32), PROFILE_RATE
    from stt.audio import read_wav

    audio = read_wav(audio_path, PROFILE_RATE).astype(np.float32)
    if spans_s is not None and not len(spans_s):
        return np.zeros(len(audio), dtype=np.float32), PROFILE_RATE
    separate = separator_factory or _demucs_mono
    try:
        if spans_s is None:
            vocals = separate(audio, PROFILE_RATE, device)
        else:
            vocals = np.zeros(len(audio), dtype=np.float32)
            for start, end in merge_spans(spans_s, pad_s=pad_s, gap_s=2.0):
                lo = min(max(int(round((start - offset) * PROFILE_RATE)), 0), len(audio))
                hi = min(max(int(round((end - offset) * PROFILE_RATE)), 0), len(audio))
                if hi - lo < PROFILE_RATE // 10:
                    continue
                vocals[lo:hi] = separate(audio[lo:hi], PROFILE_RATE, device)[: hi - lo]
    finally:
        if separator_factory is None:
            _release_separator()  # also after a failure: the model would stay in GPU memory otherwise
    if spans_s is None:
        try:
            from stt.review import save_separated_voices

            save_separated_voices(episode_dir, vocals, PROFILE_RATE, offset_s=offset)
        except Exception as error:  # noqa: BLE001 - the cache is only a shortcut for later stages
            log.warning("separated voices of %s not cached: %s", episode_dir.name, error)
    return vocals, PROFILE_RATE


_SEPARATOR: dict[str, Any] = {}


def _demucs_mono(audio: np.ndarray, rate: int, device: str) -> np.ndarray:
    """Vocal stem of a mono stretch (Hybrid Demucs at 44.1 kHz, same rate and length back)."""
    import soxr

    from stt.separate import VocalSeparator

    dev = _torch_device(device)
    separator = _SEPARATOR.get(dev)
    if separator is None:
        separator = _SEPARATOR[dev] = VocalSeparator(device=dev)
    up = soxr.resample(np.asarray(audio, dtype=np.float32), rate, separator.rate)
    stereo = np.stack([up, up])
    vocals = (separator.separate_long(stereo) if up.size > 30 * separator.rate else separator(stereo)[0]).mean(0)
    out = soxr.resample(vocals.astype(np.float32), separator.rate, rate)[: len(audio)]
    if out.size < len(audio):
        out = np.pad(out, (0, len(audio) - out.size))
    return out.astype(np.float32)


def _release_separator() -> None:
    _SEPARATOR.clear()
    free_gpu_memory()


def release_separator() -> None:
    """Drop the Hybrid Demucs model ``load_episode_vocals`` keeps between calls, collect garbage and empty the
    CUDA cache. For callers that end a session (a GPU out of memory fallback, the end of an episode)."""
    _release_separator()
