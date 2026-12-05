"""Strict studio quality gate for ESpeech donor clips (reference recordings of the donor voice library).

ESpeech copies the acoustics of its reference clip: a donor recorded in a room, on a cheap microphone or with
noise under the voice gives every line voiced with it the same room, colour and noise. A donor clip therefore has
to pass every gate below, and a failed measurement is a failed gate, never a skipped one:

1. the file reads, has finite non-silent samples and lasts ``min_duration_s`` .. ``max_duration_s``;
2. NISQA (non-intrusive speech quality, ``torchmetrics``): overall MOS, noisiness, coloration, discontinuity;
3. Brouhaha C50 (speech clarity: early to late reflections, dB) over the frames with speech: a dry room;
4. Demucs residual: the level of everything that is not the voice, relative to the voice (the same number
   ``stt.separate.VocalSeparator`` returns as the accompaniment level, ``music_db`` elsewhere);
5. band edge (``stt.widen.band_edge``): a wide-band recording;
6. acoustic tags (``stt.acoustic.analyze_clip``): no reverberation, radio band, screaming or music;
7. signal defects (``voiceover.audio_quality.check_audio_quality``): no flags at all;
8. clip edges: the level of the first and of the last 50 ms relative to the whole clip. A clip cut in the middle
   of a word starts or ends abruptly, and ESpeech repeats that click at the start of every line. Measured on the
   raw input clip, before normalization adds fades that would hide the cut.

The models load once (``DonorQCBundle``) and score many clips; every scorer is a plain callable
``(mono float32, sample_rate) -> measurements``, so tests inject stubs. ``assess_espeech_outputs`` applies the
output side of the gate: NISQA of test phrases synthesized with a donor (``DonorQCBundle.close_gpu()`` frees the
GPU for that synthesis and keeps NISQA, which runs on the CPU).

    subs_env/bin/python -m stt.donor_qc <wavs or folders ...> [--json out.json] [--device cpu|cuda]
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from stt.acoustic import analyze_clip
from stt.widen import band_edge
from utils.atomic_io import write_text_atomic
from voiceover.audio_quality import check_audio_quality

log = logging.getLogger("stt.donor_qc")

DONOR_QC_VERSION = 1
BROUHAHA_REPO = "ylacombe/brouhaha-best"
BROUHAHA_FILE = "best.ckpt"
BROUHAHA_REVISION = "99bf97b13fd4dda2434a6f7c50855933076f2937"  # the weights the thresholds were calibrated on
BROUHAHA_ONSET = 0.78  # speech threshold of the frame-level voice activity (the model's tuned default)
NISQA_RATE = 16_000
SILENT_PEAK = 1e-4  # a clip whose loudest sample is below this (-80 dBFS) holds no speech
ACOUSTIC_GATE_TAGS = ("band_limited_radio", "scream_cry", "speech_over_music")
NISQA_KEYS = ("mos", "noisiness", "discontinuity", "coloration", "loudness")  # the order of the model output

# (metric, weight, value scoring 0, value scoring 1) of the composite ``quality_score``
SCORE_PARTS: tuple[tuple[str, float, float, float], ...] = (
    ("nisqa_mos", 0.30, 3.0, 5.0),
    ("nisqa_coloration", 0.15, 3.0, 5.0),
    ("nisqa_noisiness", 0.15, 3.0, 5.0),
    ("c50_db", 0.25, 30.0, 60.0),
    ("demucs_residual_db", 0.15, -20.0, -50.0),
)

Scorer = Callable[[np.ndarray, int], Any]


class ScorerClosedError(RuntimeError):
    """A scorer was called after ``close()``: a mistake of the caller, never a property of the clip."""


@dataclass(frozen=True)
class DonorQCConfig:
    """Thresholds of the gate, calibrated on studio recordings against Common Voice home recordings."""

    min_nisqa_mos: float = 4.0
    min_nisqa_noi: float = 3.8
    min_nisqa_col: float = 3.8
    min_nisqa_dis: float = 4.0
    min_c50_db: float = 45.0
    # HDemucs leaks crisp >6 kHz sibilants/breath on wideband 24-44.1 kHz studio human speech to -24..-32 dB,
    # whereas background music, jingles and room noise sit above -22 dB (e.g. m_cv21_08: -21.9, m_cv21_04: -17.8).
    max_demucs_residual_db: float = -24.0
    min_band_edge_hz: float = 8500.0
    max_reverb_proxy: float = 0.55
    min_duration_s: float = 4.0
    max_duration_s: float = 12.0
    # Relative RMS (dB) in the first / last 50 ms vs overall clip RMS: rejects mid-word cuts whose abrupt
    # trailing edge causes a stitch artifact at the start of every ESpeech output (e.g. book_0325: -11.0 dB).
    edge_window_ms: float = 50.0
    max_leading_edge_db: float = -20.0
    max_trailing_edge_db: float = -22.0
    min_output_nisqa_mean: float = 4.0
    # 10th percentile across screening takes (>= 10 takes; worst clip on smaller batches): tolerates a single
    # 1-second exclamation outlier where NISQA dips while still rejecting voices whose outputs degrade repeatedly.
    min_output_nisqa_p10: float = 3.0
    # Hard catastrophic-glitch floor on every individual output take.
    min_output_nisqa_min: float = 1.8


@dataclass
class DonorQCResult:
    """Verdict on one donor clip: ``reasons`` name every failed gate ("<code>: <detail>")."""

    path: str
    passed: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    quality_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OutputQCResult:
    """Verdict on the test phrases synthesized with one donor."""

    passed: bool
    reasons: list[str] = field(default_factory=list)
    mean_mos: float | None = None
    min_mos: float | None = None
    clips: list[dict[str, Any]] = field(default_factory=list)
    p10_mos: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------------------------------------------
# helpers


def default_device() -> str:
    """"cuda" when a GPU is visible to torch, else "cpu"."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _rounded(value: Any, digits: int = 3) -> float | None:
    number = _finite(value)
    return round(number, digits) if number is not None else None


def _ramp(value: float | None, zero: float, one: float) -> float:
    """0 at ``zero``, 1 at ``one``, linear between (either direction); 0 for a missing value."""
    if value is None:
        return 0.0
    return float(np.clip((value - zero) / (one - zero), 0.0, 1.0))


def _resample(mono: np.ndarray, sample_rate: int, target: int) -> np.ndarray:
    if sample_rate == target:
        return np.ascontiguousarray(mono, dtype=np.float32)
    import soxr

    return np.asarray(soxr.resample(mono.astype(np.float32), sample_rate, target), dtype=np.float32)


def _mono(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    return audio if audio.ndim == 1 else audio.mean(axis=1 if audio.shape[1] <= audio.shape[0] else 0)


def _close(item: Any) -> None:
    close = getattr(item, "close", None)
    if callable(close):
        close()


def _empty_cuda_cache() -> None:
    """Collect garbage, then give the CUDA cache back (the order matters: the cache only returns memory whose
    tensors are already collected). Does not import torch on its own."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def quality_score(metrics: Mapping[str, Any]) -> float:
    """Composite 0..1: NISQA MOS / coloration / noisiness, C50 dryness and Demucs cleanliness (``SCORE_PARTS``).
    A missing measurement adds nothing, so the cleanest dry voice ranks first."""
    total = sum(weight * _ramp(_finite(metrics.get(key)), zero, one) for key, weight, zero, one in SCORE_PARTS)
    return round(float(np.clip(total, 0.0, 1.0)), 4)


# ---------------------------------------------------------------------------------------------------------------
# scorers (each loads its model once)


class NisqaScorer:
    """NISQA v2 through ``torchmetrics``: MOS, noisiness, discontinuity, coloration, loudness (1..5 each)."""

    def __init__(self, sample_rate: int = NISQA_RATE) -> None:
        from torchmetrics.audio import NonIntrusiveSpeechQualityAssessment

        import torch

        self._torch = torch
        self.sample_rate = sample_rate
        self._metric: Any = NonIntrusiveSpeechQualityAssessment(fs=sample_rate)

    def __call__(self, audio: np.ndarray, sample_rate: int) -> dict[str, float]:
        if self._metric is None:
            raise ScorerClosedError("donor_qc: scorer is closed")
        mono = _resample(_mono(audio), sample_rate, self.sample_rate)
        self._metric.reset()  # the metric averages over calls; one clip at a time here
        values = self._metric(self._torch.from_numpy(mono)).reshape(-1).tolist()
        self._metric.reset()
        return {key: float(value) for key, value in zip(NISQA_KEYS, values)}

    def close(self) -> None:
        self._metric = None


class BrouhahaScorer:
    """Brouhaha (voice activity + SNR + C50 per frame, ``pyannote.audio`` model): medians over the speech frames."""

    rate = 16_000

    def __init__(self, device: str | None = None, *, onset: float = BROUHAHA_ONSET) -> None:
        import torch
        from brouhaha.inference import BrouhahaInference
        from huggingface_hub import hf_hub_download
        from pyannote.audio import Model

        self._torch = torch
        self.device = device or default_device()
        self.onset = onset
        checkpoint = hf_hub_download(BROUHAHA_REPO, BROUHAHA_FILE, revision=BROUHAHA_REVISION)
        model = Model.from_pretrained(checkpoint)
        if model is None:
            raise RuntimeError(f"donor_qc: cannot load the Brouhaha model from {checkpoint}")
        self._inference: Any = BrouhahaInference(model, device=torch.device(self.device))

    def __call__(self, audio: np.ndarray, sample_rate: int) -> dict[str, float | None]:
        if self._inference is None:
            raise ScorerClosedError("donor_qc: scorer is closed")
        mono = _resample(_mono(audio), sample_rate, self.rate)
        waveform = self._torch.from_numpy(mono)[None]
        frames = np.asarray(self._inference({"waveform": waveform, "sample_rate": self.rate}).data, dtype=np.float64)
        speech = frames[:, 0] >= self.onset  # columns: voice activity, SNR (dB), C50 (dB)
        ratio = float(speech.mean()) if len(speech) else 0.0
        if not speech.any():
            return {"c50_db": None, "snr_db": None, "speech_ratio": ratio}
        return {"c50_db": float(np.median(frames[speech, 2])), "snr_db": float(np.median(frames[speech, 1])),
                "speech_ratio": ratio}

    def close(self) -> None:
        self._inference = None
        if self.device.startswith("cuda"):
            _empty_cuda_cache()


class DemucsResidualScorer:
    """Level of everything but the voice relative to the voice (dB): ``VocalSeparator.__call__`` on the clip, so the
    number means the same as the accompaniment level (``music_db``) elsewhere in the pipeline."""

    def __init__(self, device: str | None = None, *, separator: Any = None) -> None:
        if separator is None:
            from stt.separate import VocalSeparator

            separator = VocalSeparator(device=device or default_device())
        self.device = str(getattr(separator, "device", device or "cpu"))
        self._separator: Any = separator

    def __call__(self, audio: np.ndarray, sample_rate: int) -> float:
        if self._separator is None:
            raise ScorerClosedError("donor_qc: the Demucs scorer is closed")
        mono = _resample(_mono(audio), sample_rate, int(self._separator.rate))
        _vocals, level = self._separator(np.stack([mono, mono]))
        return float(level)

    def close(self) -> None:
        self._separator = None
        if self.device.startswith("cuda"):
            _empty_cuda_cache()


# ---------------------------------------------------------------------------------------------------------------
# the gate


def _load_audio(wav_path: Path, config: DonorQCConfig, metrics: dict[str, Any]) -> tuple[np.ndarray, int, list[str]]:
    """(samples (n, channels), rate, reasons of gate 1); the reasons are terminal: nothing else is measured."""
    import soundfile as sf

    empty = np.zeros((0, 1), dtype=np.float32)
    if not wav_path.is_file():
        return empty, 0, [f"missing_file: {wav_path}"]
    try:
        audio, rate = sf.read(str(wav_path), dtype="float32", always_2d=True)
    except Exception as exc:  # soundfile raises its own error types for damaged files
        return empty, 0, [f"unreadable_audio: {exc}"]
    rate = int(rate)
    duration = len(audio) / rate if rate else 0.0
    metrics.update(sample_rate=rate, channels=int(audio.shape[1]), duration_s=round(duration, 3))
    if not len(audio) or not np.isfinite(audio).all():
        return audio, rate, ["non_finite_samples: empty file or NaN/Inf samples"]
    peak = float(np.abs(audio).max())
    metrics["peak"] = round(peak, 5)
    if peak < SILENT_PEAK:
        return audio, rate, [f"silent_audio: peak {peak:.2g} < {SILENT_PEAK:g}"]
    if duration < config.min_duration_s:
        return audio, rate, [f"too_short: {duration:.2f} s < {config.min_duration_s:.2f} s"]
    if duration > config.max_duration_s:
        return audio, rate, [f"too_long: {duration:.2f} s > {config.max_duration_s:.2f} s"]
    return audio, rate, []


def _check_min(reasons: list[str], code: str, value: float | None, limit: float, unit: str = "") -> None:
    if value is None:
        reasons.append(f"{code}: not measured")
    elif value < limit:
        reasons.append(f"{code}: {value:.4g}{unit} < {limit:.4g}{unit}")


def assess_donor_clip(
    wav_path: Path,
    *,
    config: DonorQCConfig = DonorQCConfig(),
    nisqa: Scorer | None = None,
    brouhaha: Scorer | None = None,
    separator: Scorer | None = None,
    tagger: Any = None,
) -> DonorQCResult:
    """Run every gate on one donor clip (see the module docstring).

    ``nisqa`` / ``brouhaha`` / ``separator`` are scorers ``(mono, rate) -> measurements`` (``NisqaScorer``,
    ``BrouhahaScorer``, ``DemucsResidualScorer`` or stubs); a missing one is loaded here and released afterwards,
    which is slow per clip: batches go through ``DonorQCBundle``. ``tagger`` is an optional
    ``stt.acoustic.AudioTagger``: without it ``speech_over_music`` is "unknown" in the acoustic tags and music
    under the voice is caught by the Demucs residual alone."""
    wav_path = Path(wav_path)
    metrics: dict[str, Any] = {"version": DONOR_QC_VERSION, "analyzed": False}
    audio, rate, reasons = _load_audio(wav_path, config, metrics)
    if reasons:
        return DonorQCResult(str(wav_path), False, reasons, metrics, 0.0)
    mono = _mono(audio)
    metrics["analyzed"] = True

    owned: list[Any] = []

    def scorer(given: Scorer | None, factory: Callable[[], Scorer]) -> Scorer:
        if given is not None:
            return given
        made = factory()
        owned.append(made)
        return made

    try:
        # 2. NISQA
        scores = scorer(nisqa, NisqaScorer)(mono, rate)
        for key in NISQA_KEYS:
            metrics[f"nisqa_{key}"] = _rounded(scores.get(key))
        _check_min(reasons, "nisqa_mos_low", metrics["nisqa_mos"], config.min_nisqa_mos)
        _check_min(reasons, "nisqa_noisiness_low", metrics["nisqa_noisiness"], config.min_nisqa_noi)
        _check_min(reasons, "nisqa_coloration_low", metrics["nisqa_coloration"], config.min_nisqa_col)
        _check_min(reasons, "nisqa_discontinuity_low", metrics["nisqa_discontinuity"], config.min_nisqa_dis)

        # 3. Brouhaha C50
        room = scorer(brouhaha, BrouhahaScorer)(mono, rate)
        for key in ("c50_db", "snr_db", "speech_ratio"):
            metrics[key] = _rounded(room.get(key))
        _check_min(reasons, "c50_low", metrics["c50_db"], config.min_c50_db, " dB")

        # 4. Demucs residual
        residual = _rounded(scorer(separator, DemucsResidualScorer)(mono, rate), 1)
        metrics["demucs_residual_db"] = residual
        if residual is None:
            reasons.append("demucs_residual_high: not measured")
        elif residual > config.max_demucs_residual_db:
            reasons.append(f"demucs_residual_high: {residual:.1f} dB > {config.max_demucs_residual_db:.1f} dB")
    finally:
        for made in owned:
            _close(made)

    # 5. bandwidth
    edge = _rounded(band_edge(mono, rate), 0)
    metrics["band_edge_hz"] = edge
    _check_min(reasons, "band_edge_low", edge, config.min_band_edge_hz, " Hz")

    # 6. acoustic tags
    tagger_scores = tagger.predict(mono, rate) if tagger is not None else None
    profile = analyze_clip(mono, rate, separated_vocals=True, tagger_scores=tagger_scores)
    tags = profile.tags
    metrics["acoustic"] = {name: {"active": bool(tag.active), "score": _rounded(tag.score, 4), "status": tag.status}
                           for name, tag in tags.items()}
    reverb = tags.get("reverb_proxy")
    reverb_score = _finite(reverb.score) if reverb is not None else None
    if reverb_score is None:
        reasons.append("reverb_proxy_high: not measured")
    elif reverb_score >= config.max_reverb_proxy:
        reasons.append(f"reverb_proxy_high: {reverb_score:.2f} >= {config.max_reverb_proxy:.2f}")
    for name in ACOUSTIC_GATE_TAGS:
        tag = tags.get(name)
        if tag is None:
            reasons.append(f"{name}: not measured")
        elif tag.active:
            reasons.append(f"{name}: score {float(tag.score):.2f}")

    # 7. signal defects
    defects = check_audio_quality(audio, rate)
    metrics["audio_quality_flags"] = list(defects.flags)
    reasons.extend(f"audio_quality: {flag}" for flag in defects.flags)

    # 8. clean clip edges (abrupt trailing cut leaks a stitch artifact into the start of ESpeech synthesis)
    edge_n = max(1, min(len(mono), int(round(rate * config.edge_window_ms / 1000.0))))
    rms_all = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    lead_db = round(float(20.0 * np.log10(np.sqrt(np.mean(mono[:edge_n] ** 2) + 1e-12) / rms_all)), 1)
    trail_db = round(float(20.0 * np.log10(np.sqrt(np.mean(mono[-edge_n:] ** 2) + 1e-12) / rms_all)), 1)
    metrics["leading_edge_db"] = lead_db
    metrics["trailing_edge_db"] = trail_db
    if lead_db > config.max_leading_edge_db:
        reasons.append(f"leading_edge_abrupt: {lead_db:.1f} dB > {config.max_leading_edge_db:.1f} dB")
    if trail_db > config.max_trailing_edge_db:
        reasons.append(f"trailing_edge_abrupt: {trail_db:.1f} dB > {config.max_trailing_edge_db:.1f} dB")

    return DonorQCResult(str(wav_path), not reasons, reasons, metrics, quality_score(metrics))


def assess_espeech_outputs(
    wav_paths: Sequence[Path],
    *,
    config: DonorQCConfig = DonorQCConfig(),
    nisqa: Scorer | None = None,
) -> OutputQCResult:
    """NISQA of the test phrases ESpeech synthesized with a donor: the mean MOS and the worst clip both have to hold.
    No clips, an unreadable clip or a failed measurement fail the check: NISQA refuses a take that is too short
    or far too long (``RuntimeError`` / ``ValueError``), and that take alone is recorded as unscored. A scorer
    that cannot be built, or one already closed, still raises."""
    if not wav_paths:
        return OutputQCResult(False, ["no_output_clips: nothing to score"])
    import soundfile as sf

    owned = nisqa is None
    score: Scorer = NisqaScorer() if nisqa is None else nisqa
    clips: list[dict[str, Any]] = []
    reasons: list[str] = []
    try:
        for path in wav_paths:
            try:
                audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
            except Exception as exc:
                audio, rate = np.zeros((0, 1), dtype=np.float32), 0
                log.warning("donor_qc: cannot read %s: %s", path, exc)
            usable = bool(len(audio)) and bool(np.isfinite(audio).all()) and float(np.abs(audio).max()) >= SILENT_PEAK
            mos: float | None = None
            if usable:
                try:
                    mos = _rounded(score(_mono(audio), int(rate)).get("mos"))
                except ScorerClosedError:
                    raise
                except (RuntimeError, ValueError) as exc:
                    log.warning("donor_qc: NISQA cannot score %s: %s", path, exc)
            clips.append({"path": str(path), "mos": mos})
            if mos is None:
                reasons.append(f"output_unscored: {Path(path).name}")
    finally:
        if owned:
            score.close()  # type: ignore[attr-defined]
    values = [clip["mos"] for clip in clips if clip["mos"] is not None]
    mean_mos = round(float(np.mean(values)), 3) if values else None
    min_mos = round(float(min(values)), 3) if values else None
    p10_mos = (round(float(np.percentile(values, 10)), 3) if len(values) >= 10 else min_mos) if values else None
    if mean_mos is not None and mean_mos < config.min_output_nisqa_mean:
        reasons.append(f"output_nisqa_mean_low: {mean_mos:.2f} < {config.min_output_nisqa_mean:.2f}")
    if p10_mos is not None and p10_mos < config.min_output_nisqa_p10:
        if len(values) < 10:
            worst = min((c for c in clips if c["mos"] is not None), key=lambda c: c["mos"])
            reasons.append(f"output_nisqa_min_low: {min_mos:.2f} < {config.min_output_nisqa_p10:.2f} "
                           f"({Path(worst['path']).name})")
        else:
            reasons.append(f"output_nisqa_p10_low: {p10_mos:.2f} < {config.min_output_nisqa_p10:.2f}")
    if min_mos is not None and min_mos < config.min_output_nisqa_min:
        worst = min((c for c in clips if c["mos"] is not None), key=lambda c: c["mos"])
        reasons.append(f"output_nisqa_min_low: {min_mos:.2f} < {config.min_output_nisqa_min:.2f} "
                       f"({Path(worst['path']).name})")
    return OutputQCResult(not reasons, reasons, mean_mos, min_mos, clips, p10_mos)


class DonorQCBundle:
    """The three scorers, loaded once for a batch. Missing ones are loaded on ``device``; use as a context manager
    or call ``close()`` to release everything. ``close_gpu()`` releases only the input scorers that sit on the GPU
    (Brouhaha, Demucs) and keeps NISQA for ``assess_outputs``."""

    def __init__(self, *, device: str | None = None, nisqa: Scorer | None = None, brouhaha: Scorer | None = None,
                 separator: Scorer | None = None, tagger: Any = None) -> None:
        built: list[Scorer] = []  # loaded here: released again when a later one cannot be loaded

        def scorer(given: Scorer | None, factory: Callable[[], Scorer]) -> Scorer:
            if given is not None:
                return given
            built.append(factory())
            return built[-1]

        try:
            self.nisqa: Scorer = scorer(nisqa, NisqaScorer)
            self.brouhaha: Scorer = scorer(brouhaha, lambda: BrouhahaScorer(device))
            self.separator: Scorer = scorer(separator, lambda: DemucsResidualScorer(device))
        except BaseException:
            for made in built:
                _close(made)
            raise
        self.tagger = tagger

    def assess(self, wav_path: Path, *, config: DonorQCConfig = DonorQCConfig()) -> DonorQCResult:
        return assess_donor_clip(wav_path, config=config, nisqa=self.nisqa, brouhaha=self.brouhaha,
                                 separator=self.separator, tagger=self.tagger)

    def assess_many(self, paths: Iterable[Path], *, config: DonorQCConfig = DonorQCConfig()) -> list[DonorQCResult]:
        return [self.assess(Path(path), config=config) for path in paths]

    def assess_outputs(self, wav_paths: Sequence[Path], *, config: DonorQCConfig = DonorQCConfig()) -> OutputQCResult:
        return assess_espeech_outputs(wav_paths, config=config, nisqa=self.nisqa)

    def close_gpu(self) -> None:
        """Release the input scorers on the GPU (Brouhaha, Demucs) and the CUDA cache. NISQA runs on the CPU and
        stays open, so ``assess_outputs`` still works; ``assess`` does not after this."""
        for item in (self.brouhaha, self.separator):
            _close(item)
        _empty_cuda_cache()

    def close(self) -> None:
        for item in (self.nisqa, self.brouhaha, self.separator):
            _close(item)

    def __enter__(self) -> "DonorQCBundle":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------------------------------------------
# CLI


def collect_wavs(inputs: Sequence[Path]) -> list[Path]:
    """The WAV files named by ``inputs``: files as given, folders expanded to their ``*.wav`` (sorted, not nested)."""
    found: list[Path] = []
    for item in inputs:
        if item.is_dir():
            found.extend(sorted(p for p in item.iterdir() if p.suffix.lower() == ".wav" and p.is_file()))
        else:
            found.append(item)
    return list(dict.fromkeys(found))


def _cell(value: Any, fmt: str) -> str:
    number = _finite(value)
    return format(number, fmt) if number is not None else "-"


def format_table(results: Sequence[DonorQCResult]) -> str:
    """One line per clip, the best ``quality_score`` first."""
    header = ("clip", "verdict", "score", "MOS", "NOI", "COL", "DIS", "C50", "resid", "edge", "failed gates")
    rows = [header]
    for result in sorted(results, key=lambda r: (-r.quality_score, r.path)):
        m = result.metrics
        rows.append((Path(result.path).stem, "PASS" if result.passed else "FAIL", f"{result.quality_score:.3f}",
                     _cell(m.get("nisqa_mos"), ".2f"), _cell(m.get("nisqa_noisiness"), ".2f"),
                     _cell(m.get("nisqa_coloration"), ".2f"), _cell(m.get("nisqa_discontinuity"), ".2f"),
                     _cell(m.get("c50_db"), ".1f"), _cell(m.get("demucs_residual_db"), ".1f"),
                     _cell(m.get("band_edge_hz"), ".0f"), "; ".join(result.reasons)))
    widths = [max(len(row[i]) for row in rows) for i in range(len(header) - 1)]
    return "\n".join("  ".join([*(cell.ljust(width) for cell, width in zip(row, widths)), row[-1]]).rstrip()
                     for row in rows)


def main(argv: Sequence[str] | None = None, *, bundle: DonorQCBundle | None = None) -> int:
    """Exit code 0 when at least one clip passed, 1 when every clip failed, 2 when there was nothing to check."""
    parser = argparse.ArgumentParser(description="Studio quality gate for ESpeech donor clips")
    parser.add_argument("inputs", nargs="+", type=Path, help="WAV files or folders with WAV files")
    parser.add_argument("--json", type=Path, default=None, help="Write the full report here")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None,
                        help="Device of Brouhaha and Demucs (default: cuda when available)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    paths = collect_wavs(args.inputs)
    if not paths:
        log.error("donor_qc: no WAV files in %s", ", ".join(str(p) for p in args.inputs))
        return 2
    config = DonorQCConfig()
    owned = bundle is None
    active = bundle if bundle is not None else DonorQCBundle(device=args.device)
    try:
        results = active.assess_many(paths, config=config)
    finally:
        if owned:
            active.close()
    passed = sum(result.passed for result in results)
    print(format_table(results))
    print(f"\n{passed} of {len(results)} clips passed")
    if args.json is not None:
        report = {"version": DONOR_QC_VERSION, "config": asdict(config), "passed": passed, "total": len(results),
                  "results": [result.to_dict() for result in results]}
        args.json.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(args.json, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
        log.info("donor_qc: report written to %s", args.json)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
