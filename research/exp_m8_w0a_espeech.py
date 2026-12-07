"""Milestone 8, Wave 0A: the pure Russian -> Russian upper bound of ESpeech emotion transfer.

    subs_env/bin/python -m research.exp_m8_w0a_espeech --out-dir output/exp_m8_w0/w0a [--donors 6] [--dry-run]

Question: when ESpeech (``ESpeech/ESpeech-TTS-1_RL-V2``) clones a Russian studio donor from its ``energetic`` clip
instead of its ``calm`` clip, how much of the extra arousal reaches the synthesised line, and what does it cost in
intelligibility, stress, rescue rate and voice continuity? No cross-lingual hop and no new model: the donors in
``models/espeech_donors`` already have paired ``manner_clips.calm`` / ``manner_clips.energetic``.

Steps:

1. ``select_donor_pairs``: donors with both clips on disk (WAV + transcript), finite clip arousal and
   ``energetic > calm``; the largest arousal gaps, balanced by gender.
2. Two synthesis modes, one ``voiceover.f5_worker`` run each (``f5_env``, one model load):
   ``fixed_seed`` (1 attempt, no rescue, seeds 1001/1002: the raw signal) and ``prod_retry`` (3 attempts + rescue,
   the production selection, seed 1001 first: does selection wash the arousal out? hypothesis H4).
3. Every worker WAV goes through the production post-chain (``voiceover.engine.postprocess_audio`` with the
   ``trim`` of ``voiceover_config.json``), as ``F5Engine`` caches it, and is then measured in ``subs_env``:
   audeering arousal/dominance/valence, GigaAM-Emo, speech manner, resnet293-ft similarity to both references,
   GigaAM CER / missing words / flags, TeraAnaly stress on the checked words, acoustic flags.
4. ``report_0a.json`` / ``report_0a.md`` with transfer ratios, the fixed-vs-retry comparison, guardrails and the
   Gate 0A verdict; ``listen/`` holds loudness-matched clips and calm-then-energetic A/B pairs.

Synthesis resumes: a line whose WAV and ``.take.json`` exist is not synthesised again unless ``--force``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import statistics
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

import numpy as np
import soundfile as sf

from utils.atomic_io import write_text_atomic

log = logging.getLogger("research.exp_m8_w0a_espeech")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DONORS_DIR = Path("models/espeech_donors")
MANIFEST_NAME = "donors_manifest.json"
MANNERS = ("calm", "energetic")
GENDERS = ("male", "female")
FIXED_SEEDS = (1001, 1002)
PROD_SEED = 1001
MODES = ("fixed_seed", "prod_retry")
ESPEECH_REPO = "ESpeech/ESpeech-TTS-1_RL-V2"
EMBED_MODEL = "resnet293-ft"
TARGET_LUFS = -18.0
PEAK_CEILING = 0.92
PAIR_GAP_S = 0.55
CER_BAD = 0.15
MIN_REF_DELTA = 1e-3  # a reference arousal gap below this gives no meaningful transfer ratio
GIGAAM_EMO_LABELS = ("angry", "sad", "neutral", "positive")

# Production synthesis settings shared by both modes (F5Engine defaults / stt_config.json).
COMMON_JOB = {"model": ESPEECH_REPO, "nfe": 32, "prefix": "— ", "slack_s": 0.3, "compile": False}
MODE_SETTINGS: dict[str, dict[str, Any]] = {
    "fixed_seed": {"attempts": 1, "rescue": False, "retry_lost_words": False, "audio_check": "report"},
    "prod_retry": {"attempts": 3, "rescue": True, "retry_lost_words": True, "audio_check": "retry"},
}

# Gate 0A thresholds (stop/go). Transfer is judged on fixed_seed (raw signal), guardrails on prod_retry (what
# production would ship), continuity on fixed_seed.
GATE = {
    "min_direction_accuracy": 0.75,  # share of (donor, line) pairs with energetic output arousal > calm
    "min_median_transfer_ratio": 0.40,  # median out_delta / ref_delta
    "max_stress_wrong_rate_delta": 0.05,  # energetic - calm, wrong / checked listened words
    "max_rescue_rate_delta": 0.15,  # energetic - calm, share of lines won by a rescue step
    "max_cer_bad_rate_delta": 0.10,  # energetic - calm, share of lines with CER > 0.15
    "min_continuity_delta": -0.05,  # mean cos(ener_out, calm_ref) - mean cos(calm_out, calm_ref)
    "min_washout_ratio": 0.70,  # median prod_retry out_delta / median fixed_seed out_delta (H4 if below)
}


# --------------------------------------------------------------------------------------------------------------
# test lines


@dataclass(frozen=True)
class TestLine:
    """A fixed Russian target line: engine text with RUAccent ``+`` marks (before the stressed vowel) and the
    words (folded, no marks) whose spoken stress TeraAnaly checks."""

    __test__ = False  # not a pytest class

    id: str
    text: str
    listen: tuple[str, ...]
    note: str = ""


# Texts are RUAccent (``utils.text_normalizer._load_ruaccent``) output verbatim, as the production engine text looks:
# ``+`` precedes the stressed vowel (``зам+ок`` = the lock, ``з+амок`` = the castle). Durations are not hardcoded:
# ``line_duration`` derives them with the production F5 formula.
TEST_LINES: tuple[TestLine, ...] = (
    TestLine("short_intense", "Н+ет, подожд+и! Останов+ись сейч+ас же!",
             ("подожди", "остановись", "сейчас"), "short imperative, shout-like"),
    TestLine("medium_dramatic", "Я б+ольше не мог+у так рисков+ать, м+ы тер+яем вр+емя!",
             ("больше", "могу", "рисковать", "теряем", "время"), "dramatic, exclamation"),
    TestLine("homograph_question", "Т+ы т+очно закр+ыл зам+ок и пост+авил в+оду на ог+онь?",
             ("точно", "закрыл", "замок", "поставил", "воду", "огонь"), "homographs замок/воду, question"),
    TestLine("neutral_control", "Сег+одня пог+ода спок+ойная, д+умаю, мы усп+еем до темнот+ы.",
             ("сегодня", "погода", "спокойная", "думаю", "успеем", "темноты"), "neutral control"),
)


def load_trim(config_path: Path = REPO_ROOT / "voiceover_config.json") -> dict[str, Any]:
    """The production post-chain settings (``engine.trim`` of ``voiceover_config.json``)."""
    data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    return dict(data.get("engine", {}).get("trim", {}))


def load_target_rate(config_path: Path = REPO_ROOT / "stt_config.json") -> float:
    """``target_syl_per_sec`` of the f5 engine in ``stt_config.json`` (F5Engine's default 5.0 otherwise)."""
    try:
        data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        return float(data["voiceover"]["engines"]["f5"].get("target_syl_per_sec", 5.0))
    except (OSError, ValueError, KeyError, TypeError):
        return 5.0


def line_duration(text: str, target_syl_per_sec: float = 5.0, base_rate: float = 1.0) -> float:
    """Target length of a line, computed by ``F5Engine.duration`` itself (production formula), rounded like the
    engine rounds the job item."""
    from voiceover.engine_f5 import F5Engine

    engine = SimpleNamespace(target_syl_per_sec=target_syl_per_sec, base_rate=base_rate)
    return round(float(F5Engine.duration(engine, text)), 3)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------------------------
# donors


@dataclass
class MannerClip:
    wav: str  # absolute path
    text: str  # transcript (``<wav stem>.txt``)
    clip_arousal: float  # arousal measured on the clip itself (manifest)
    synth_arousal: float | None  # arousal of ESpeech takes cloned from it (manifest ``arousal``)


@dataclass
class DonorPair:
    id: str
    gender: str
    calm: MannerClip
    energetic: MannerClip

    @property
    def clip_delta(self) -> float:
        return self.energetic.clip_arousal - self.calm.clip_arousal

    def clip(self, manner: str) -> MannerClip:
        return self.calm if manner == "calm" else self.energetic


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _manner_clip(entry: Any, donors_dir: Path) -> MannerClip | None:
    """A ``manner_clips`` entry as a clip, or None when its WAV/transcript is missing or its arousal invalid."""
    if not isinstance(entry, dict) or not entry.get("wav") or not _finite(entry.get("clip_arousal")):
        return None
    wav = (donors_dir / str(entry["wav"])).resolve()
    txt = wav.with_suffix(".txt")
    if not wav.is_file() or not txt.is_file():
        return None
    text = txt.read_text(encoding="utf-8").strip()
    if not text:
        return None
    synth = float(entry["arousal"]) if _finite(entry.get("arousal")) else None
    return MannerClip(str(wav), text, float(entry["clip_arousal"]), synth)


def eligible_pairs(manifest: dict[str, Any], donors_dir: Path) -> list[DonorPair]:
    """Every donor with usable calm and energetic clips whose energetic clip is the more aroused one."""
    out: list[DonorPair] = []
    for donor in manifest.get("donors", []):
        clips = donor.get("manner_clips") or {}
        calm, energetic = (_manner_clip(clips.get(m), donors_dir) for m in MANNERS)
        if calm is None or energetic is None or energetic.clip_arousal <= calm.clip_arousal:
            continue
        gender = str(donor.get("gender", ""))
        if gender not in GENDERS:
            continue
        out.append(DonorPair(str(donor["id"]), gender, calm, energetic))
    return out


def select_donor_pairs(donors_dir: Path = DEFAULT_DONORS_DIR, count: int = 6) -> list[DonorPair]:
    """``count`` donors balanced by gender (male first on an odd count), each gender ranked by the arousal gap
    between its energetic and calm clips (largest first, ties by id); a gender short of donors leaves its places
    to the other. Ordered male then female, by gap."""
    donors_dir = Path(donors_dir)
    manifest = json.loads((donors_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    pairs = eligible_pairs(manifest, donors_dir)
    ranked = {g: sorted((p for p in pairs if p.gender == g), key=lambda p: (-p.clip_delta, p.id)) for g in GENDERS}
    want = {"male": (count + 1) // 2, "female": count // 2}
    for gender, other in (("male", "female"), ("female", "male")):
        short = want[gender] - len(ranked[gender])
        if short > 0:
            want[gender] -= short
            want[other] += short
    return [p for g in GENDERS for p in ranked[g][:max(0, want[g])]]


def donor_record(pair: DonorPair) -> dict[str, Any]:
    return {"id": pair.id, "gender": pair.gender, "clip_delta": round(pair.clip_delta, 4),
            **{m: asdict(pair.clip(m)) for m in MANNERS}}


# --------------------------------------------------------------------------------------------------------------
# jobs


def item_key(donor: str, line: str, manner: str, seed: int) -> str:
    return f"{donor}__{line}__{manner}__s{seed}"


def mode_dir(out_dir: Path, mode: str) -> Path:
    return Path(out_dir) / mode


def take_json(wav: Path) -> Path:
    """Where ``voiceover.f5_worker`` writes a finished line's result."""
    return Path(wav).with_suffix(".take.json")


def build_job(mode: str, pairs: Sequence[DonorPair], out_dir: Path, *, trim: dict[str, Any],
              lines: Sequence[TestLine] = TEST_LINES, target_syl_per_sec: float = 5.0,
              device: str = "cuda") -> dict[str, Any]:
    """The ``voiceover.f5_worker`` job of one mode with all its items (``meta`` per item for the report)."""
    if mode not in MODE_SETTINGS:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    raw = mode_dir(out_dir, mode) / "raw"
    seeds = FIXED_SEEDS if mode == "fixed_seed" else (PROD_SEED,)
    items: list[dict[str, Any]] = []
    for pair in pairs:
        for manner in MANNERS:
            clip = pair.clip(manner)
            for line in lines:
                for seed in seeds:
                    key = item_key(pair.id, line.id, manner, seed)
                    item = {"key": key, "text": line.text, "ref_wav": clip.wav, "ref_text": clip.text,
                            "duration": line_duration(line.text, target_syl_per_sec),
                            "out_wav": str((raw / f"{key}.wav").resolve()), "take_seed": seed,
                            "meta": {"mode": mode, "donor": pair.id, "gender": pair.gender, "manner": manner,
                                     "line": line.id, "seed": seed}}
                    if mode == "prod_retry":  # production listens to the checked words; fixed_seed has no listener
                        item["listen"] = list(line.listen)
                    items.append(item)
    return {**COMMON_JOB, **MODE_SETTINGS[mode], "device": device, "trim": dict(trim), "items": items,
            "stats_path": str((mode_dir(out_dir, mode) / "f5_timing.json").resolve())}


def is_done(item: dict[str, Any]) -> bool:
    wav = Path(item["out_wav"])
    return wav.is_file() and take_json(wav).is_file()


def pending_items(job: dict[str, Any], force: bool = False) -> list[dict[str, Any]]:
    """Items still to synthesise: all with ``force``, else those without a finished WAV + take."""
    return list(job["items"]) if force else [i for i in job["items"] if not is_done(i)]


def worker_job(job: dict[str, Any], items: list[dict[str, Any]]) -> dict[str, Any]:
    """The job as the worker reads it: only ``items`` and without the report-only ``meta``."""
    return {**{k: v for k, v in job.items() if k != "items"},
            "items": [{k: v for k, v in i.items() if k != "meta"} for i in items]}


WorkerRunner = Callable[[Path, Path, Path], None]  # (job.json, results.json, log) -> None


def run_f5_worker(job_path: Path, results_path: Path, log_path: Path) -> None:
    """``f5_env/bin/python -m voiceover.f5_worker job results`` via the shared runner."""
    from stt.runner import ENV_WORKERS, run_worker

    run_worker(ENV_WORKERS["f5"], [str(job_path), str(results_path)], log_path, cwd=REPO_ROOT)


def synthesize_mode(job: dict[str, Any], out_dir: Path, mode: str, *, force: bool = False,
                    runner: WorkerRunner = run_f5_worker) -> int:
    """Run the worker once for the pending items of a mode; returns how many items it was given."""
    todo = pending_items(job, force)
    if not todo:
        log.info("%s: all %d lines already synthesised", mode, len(job["items"]))
        return 0
    folder = mode_dir(out_dir, mode)
    (folder / "raw").mkdir(parents=True, exist_ok=True)
    if force:
        for item in todo:
            take_json(Path(item["out_wav"])).unlink(missing_ok=True)
    job_path, results_path = folder / "job.json", folder / "results.json"
    write_text_atomic(job_path, json.dumps(worker_job(job, todo), ensure_ascii=False, indent=1))
    log.info("%s: synthesising %d of %d lines (f5_worker, one model load)", mode, len(todo), len(job["items"]))
    runner(job_path, results_path, folder / "f5_worker.log")
    return len(todo)


def worker_result(item: dict[str, Any]) -> dict[str, Any]:
    """The worker's record of a line (``.take.json``), or an error record."""
    path = take_json(Path(item["out_wav"]))
    if not path.is_file() or not Path(item["out_wav"]).is_file():
        return {"key": item["key"], "error": "not synthesised"}
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        return {"key": item["key"], "error": f"unreadable take: {exc}"}


# --------------------------------------------------------------------------------------------------------------
# audio


def read_audio(path: Path | str) -> tuple[np.ndarray, int]:
    """(samples, channels) float32 and the rate."""
    data, rate = sf.read(str(path), always_2d=True, dtype="float32")
    return np.asarray(data, dtype=np.float32), int(rate)


def to_mono(audio: np.ndarray) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float32)
    return data.mean(axis=1) if data.ndim == 2 else data


def postprocess(raw_wav: Path, out_wav: Path, trim: dict[str, Any]) -> tuple[np.ndarray, int]:
    """The production post-chain (``voiceover.engine.postprocess_audio``) on a worker WAV, saved to ``out_wav``."""
    from voiceover.engine import postprocess_audio

    data, rate = read_audio(raw_wav)
    processed, _, _ = postprocess_audio(data, rate, trim)
    processed = np.asarray(processed, dtype=np.float32)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), processed, rate, subtype="PCM_16", format="WAV")
    return processed, rate


def rms_loudness(audio: np.ndarray, rate: int) -> float:
    """Rough integrated loudness (LUFS-like, unweighted): mean square of the 400 ms blocks above -70 dB,
    ``-0.691 + 10 log10``; ``-inf`` for silence."""
    mono = to_mono(audio).astype(np.float64)
    size = max(1, int(0.4 * rate))
    hop = max(1, size // 4)
    blocks = [mono[s:s + size] for s in range(0, max(1, len(mono) - size + 1), hop)] or [mono]
    power = np.array([float(np.mean(b ** 2)) if b.size else 0.0 for b in blocks])
    loud = power[power > 10 ** (-70 / 10)]
    if loud.size == 0:
        return -math.inf
    return -0.691 + 10.0 * math.log10(float(loud.mean()))


def measure_loudness(audio: np.ndarray, rate: int) -> tuple[float, str]:
    """Integrated loudness and how it was measured: pyloudnorm (BS.1770) if installed, else ffmpeg ``ebur128``
    (``stt.mix.integrated_loudness``), else ``rms_loudness``."""
    data = np.asarray(audio, dtype=np.float32)
    try:
        import pyloudnorm  # type: ignore[import-not-found]

        value = float(pyloudnorm.Meter(rate).integrated_loudness(data if data.ndim == 1 else data))
        if math.isfinite(value):
            return value, "pyloudnorm"
    except Exception:  # noqa: BLE001 - optional meter
        pass
    try:
        from stt.mix import integrated_loudness

        value = float(integrated_loudness(data, rate))
        if math.isfinite(value):
            return value, "ebur128"
    except Exception:  # noqa: BLE001 - ffmpeg missing or clip too short
        pass
    return rms_loudness(data, rate), "rms"


def normalize_loudness(audio: np.ndarray, rate: int, target_lufs: float = TARGET_LUFS,
                       ceiling: float = PEAK_CEILING,
                       meter: Callable[[np.ndarray, int], tuple[float, str]] | None = None
                       ) -> tuple[np.ndarray, dict[str, Any]]:
    """One gain for the whole clip towards ``target_lufs`` (internal dynamics untouched), reduced so the peak stays
    at or under ``ceiling``. Returns the audio and ``{measured_lufs, method, gain_db, peak_limited}``."""
    data = np.asarray(audio, dtype=np.float32)
    measured, method = (meter or measure_loudness)(data, rate)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if not math.isfinite(measured) or peak <= 0.0:
        return data.copy(), {"measured_lufs": None, "method": method, "gain_db": 0.0, "peak_limited": False}
    gain = 10.0 ** ((target_lufs - measured) / 20.0)
    limited = peak * gain > ceiling
    if limited:
        gain = ceiling / peak
    return (data * gain).astype(np.float32), {"measured_lufs": round(measured, 2), "method": method,
                                              "gain_db": round(20.0 * math.log10(gain), 2), "peak_limited": limited}


def stitch_pair(first: np.ndarray, first_rate: int, second: np.ndarray, second_rate: int,
                gap_s: float = PAIR_GAP_S) -> tuple[np.ndarray, int]:
    """``first`` + ``gap_s`` of silence + ``second``, mono, at ``first_rate`` (``second`` resampled if needed)."""
    a, b = to_mono(first), to_mono(second)
    if second_rate != first_rate and b.size:
        import soxr

        b = soxr.resample(b, second_rate, first_rate).astype(np.float32)
    gap = np.zeros(int(round(gap_s * first_rate)), dtype=np.float32)
    return np.concatenate([a, gap, b]).astype(np.float32), first_rate


# --------------------------------------------------------------------------------------------------------------
# scoring


class Scorer(Protocol):
    """Measures one clip; every field it cannot measure is None."""

    def score(self, audio: np.ndarray, rate: int, wav_path: Path, text: str | None,
              listen: Sequence[str]) -> dict[str, Any]: ...

    def embed(self, audio: np.ndarray, rate: int) -> np.ndarray | None: ...


def gigaam_emo_probs(model: Any, mono: np.ndarray, rate: int) -> dict[str, float]:
    """``GigaAMEmo.get_probs`` on audio in memory: the same encoder, time-average pooling, head and softmax, but
    without its file loader (which needs ``ffmpeg`` on PATH); audio resampled to 16 kHz like ``Recognizer``."""
    import soxr
    import torch

    audio = np.asarray(mono, dtype=np.float32)
    if rate != 16_000:
        audio = soxr.resample(audio, rate, 16_000).astype(np.float32)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    wav = torch.from_numpy(np.ascontiguousarray(audio))[None].to(device).to(dtype)
    length = torch.full([1], wav.shape[-1], device=device)
    with torch.inference_mode():
        encoded, _ = model.forward(wav, length)
        pooled = torch.nn.functional.avg_pool1d(encoded, kernel_size=encoded.shape[-1]).squeeze(-1)
        probs = torch.nn.functional.softmax(model.head(pooled)[0].float(), dim=-1).cpu().tolist()
    return {str(model.id2name[i]): float(p) for i, p in enumerate(probs)}


def cosine(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 0 or nb <= 0:
        return None
    return float(np.dot(a, b) / (na * nb))


class ModelScorer:
    """The repository's own measurers, loaded lazily on ``device``; a measurer that fails to load is skipped
    (with a warning) and its fields stay None."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self._loaded: dict[str, Any] = {}
        self._failed: set[str] = set()

    def _get(self, name: str, factory: Callable[[], Any]) -> Any:
        if name in self._failed:
            return None
        if name not in self._loaded:
            try:
                self._loaded[name] = factory()
            except Exception as exc:  # noqa: BLE001 - a missing model must not stop the report
                log.warning("%s unavailable, its metrics are skipped: %s", name, exc)
                self._failed.add(name)
                return None
        return self._loaded[name]

    def _emotion(self) -> Any:
        from stt.voice_profile import EmotionEstimator

        return self._get("audeering", lambda: EmotionEstimator(self.device))

    def _gigaam_emo(self) -> Any:
        def load() -> Any:
            import gigaam

            return gigaam.load_model("emo", device=self.device)

        return self._get("gigaam_emo", load)

    def _recognizer(self) -> Any:
        from voiceover.speech_check import Recognizer

        return self._get("gigaam_asr", lambda: Recognizer(self.device))

    def _listener(self) -> Any:
        from voiceover.stress_listen import StressListener

        return self._get("teraanaly", lambda: StressListener(self.device))

    def _embedder(self) -> Any:
        from stt.refine_speakers import make_embedder

        return self._get(EMBED_MODEL, lambda: make_embedder(EMBED_MODEL, self.device))

    def embed(self, audio: np.ndarray, rate: int) -> np.ndarray | None:
        from stt.voice_profile import mono16k

        embedder = self._embedder()
        if embedder is None:
            return None
        try:
            return np.asarray(embedder(mono16k(to_mono(audio), rate)), dtype=np.float32)
        except Exception as exc:  # noqa: BLE001
            log.warning("embedding failed: %s", exc)
            return None

    def score(self, audio: np.ndarray, rate: int, wav_path: Path, text: str | None,
              listen: Sequence[str]) -> dict[str, Any]:
        from stt.ref_quality import measure_speech_manner

        mono = to_mono(audio)
        out: dict[str, Any] = {"duration_s": round(len(mono) / rate, 3) if rate else None}
        emotion = self._emotion()
        if emotion is not None:
            try:
                out["arousal"], out["dominance"], out["valence"] = emotion.predict(mono, rate)
            except Exception as exc:  # noqa: BLE001
                log.warning("audeering failed on %s: %s", wav_path.name, exc)
        emo = self._gigaam_emo()
        if emo is not None:
            try:
                probs = gigaam_emo_probs(emo, mono, rate)
                out["emo_probs"] = probs
                out["emo_top"] = max(probs, key=probs.get) if probs else None  # type: ignore[arg-type]
            except Exception as exc:  # noqa: BLE001
                log.warning("GigaAM-Emo failed on %s: %s", wav_path.name, exc)
        plain = text.replace("+", "") if text else ""
        manner = measure_speech_manner(mono, rate, plain)
        out["speech_manner"] = {k: manner.get(k) for k in ("f0_median_hz", "f0_iqr_semitones", "f0_p90_p10_semitones",
                                                    "rms_iqr_db", "rms_p90_p10_db", "syllables_per_sec",
                                                    "speech_s", "calmness_score")}
        if text is None:  # a reference clip: emotion and manner only
            return out
        out.update(self._speech(mono, rate, text, wav_path))
        out.update(self._stress(mono, rate, text, listen))
        from voiceover.audio_quality import check_audio_quality

        quality = check_audio_quality(np.asarray(audio, dtype=np.float32), rate)
        out["audio_flags"], out["audio_retry_flags"] = list(quality.flags), list(quality.retry_flags)
        return out

    def _speech(self, mono: np.ndarray, rate: int, text: str, wav_path: Path) -> dict[str, Any]:
        from voiceover.speech_check import RETRY_FLAGS, check_clip, missing_words, plain_words

        recognizer = self._recognizer()
        if recognizer is None:
            return {}
        try:
            heard, words = recognizer(mono, rate)
        except Exception as exc:  # noqa: BLE001
            log.warning("GigaAM ASR failed on %s: %s", wav_path.name, exc)
            return {}
        check = check_clip({"tts_text": text}, heard, words, len(mono) / rate)
        return {"heard": heard, "cer": float(check["cer"]), "speech_flags": list(check["flags"]),
                "speech_retry_flags": [f for f in check["flags"] if f in RETRY_FLAGS],
                "missing_words": missing_words(plain_words(text), plain_words(heard))}

    def _stress(self, mono: np.ndarray, rate: int, text: str, listen: Sequence[str]) -> dict[str, Any]:
        from voiceover.stress_listen import hear, words_in, wrong_words

        wanted = words_in(text, set(listen))
        if not wanted:
            return {"stress_checked": 0, "stress_wrong": 0, "stress_unaligned": 0, "stress_wrong_words": []}
        listener = self._listener()
        if listener is None:
            return {}
        heard = hear(listener, mono, rate, text, set(listen))
        return {"stress_checked": len(heard), "stress_wrong": wrong_words(heard),
                "stress_unaligned": max(0, len(wanted) - len(heard)),
                "stress_wrong_words": [w["word"] for w in heard if w["wrong"]]}


# --------------------------------------------------------------------------------------------------------------
# evaluation


def score_references(pairs: Sequence[DonorPair], scorer: Scorer) -> dict[str, dict[str, Any]]:
    """``{donor: {manner: metrics + "embedding"}}`` of the reference clips."""
    refs: dict[str, dict[str, Any]] = {}
    for pair in pairs:
        refs[pair.id] = {}
        for manner in MANNERS:
            clip = pair.clip(manner)
            audio, rate = read_audio(clip.wav)
            metrics = scorer.score(audio, rate, Path(clip.wav), None, ())
            metrics["clip_arousal_manifest"] = clip.clip_arousal
            metrics["synth_arousal_manifest"] = clip.synth_arousal
            metrics["embedding"] = scorer.embed(audio, rate)
            refs[pair.id][manner] = metrics
    return refs


def evaluate_mode(job: dict[str, Any], out_dir: Path, mode: str, trim: dict[str, Any], scorer: Scorer,
                  refs: dict[str, dict[str, Any]],
                  lines: Sequence[TestLine] = TEST_LINES) -> list[dict[str, Any]]:
    """Post-process and measure every worker output of a mode: one record per item."""
    by_line = {line.id: line for line in lines}
    processed_dir = mode_dir(out_dir, mode) / "processed"
    records: list[dict[str, Any]] = []
    for item in job["items"]:
        meta = dict(item["meta"])
        result = worker_result(item)
        record: dict[str, Any] = {**meta, "key": item["key"], "worker": {
            k: result.get(k) for k in ("seed", "takes", "attempts_run", "rescue_step", "audio_flags", "check",
                                       "stress", "error") if k in result}}
        record["rescued"] = bool(result.get("rescue_step"))
        if result.get("error"):
            record["error"] = result["error"]
            records.append(record)
            continue
        out_wav = processed_dir / f"{item['key']}.wav"
        audio, rate = postprocess(Path(item["out_wav"]), out_wav, trim)
        record["processed_wav"] = str(out_wav)
        metrics = scorer.score(audio, rate, out_wav, item["text"], by_line[meta["line"]].listen)
        embedding = scorer.embed(audio, rate)
        donor_refs = refs.get(meta["donor"], {})
        metrics["cos_calm_ref"] = cosine(embedding, donor_refs.get("calm", {}).get("embedding"))
        metrics["cos_energetic_ref"] = cosine(embedding, donor_refs.get("energetic", {}).get("embedding"))
        record.update({k: v for k, v in metrics.items() if k not in meta})  # identity fields always win
        records.append(record)
    return records


def _vals(values: Iterable[Any]) -> list[float]:
    return [float(v) for v in values if _finite(v)]


def _mean(values: Iterable[Any]) -> float | None:
    vals = _vals(values)
    return statistics.fmean(vals) if vals else None


def _median(values: Iterable[Any]) -> float | None:
    vals = _vals(values)
    return statistics.median(vals) if vals else None


def _rate(flags: Iterable[bool]) -> float | None:
    vals = list(flags)
    return sum(vals) / len(vals) if vals else None


def _sub(a: float | None, b: float | None) -> float | None:
    return a - b if a is not None and b is not None else None


def cell_arousal(records: Sequence[dict[str, Any]], seed: int | None = None) -> dict[tuple[str, str, str], float]:
    """Mean output arousal per ``(donor, line, manner)`` (over seeds, or one ``seed``)."""
    cells: dict[tuple[str, str, str], list[float]] = {}
    for r in records:
        if r.get("error") or not _finite(r.get("arousal")) or (seed is not None and r.get("seed") != seed):
            continue
        cells.setdefault((r["donor"], r["line"], r["manner"]), []).append(float(r["arousal"]))
    return {k: statistics.fmean(v) for k, v in cells.items()}


def ref_deltas(refs: dict[str, dict[str, Any]]) -> dict[str, float]:
    """``{donor: energetic ref arousal - calm ref arousal}`` (measured by the same estimator as the outputs)."""
    out: dict[str, float] = {}
    for donor, manners in refs.items():
        calm, ener = manners.get("calm", {}).get("arousal"), manners.get("energetic", {}).get("arousal")
        if _finite(calm) and _finite(ener):
            out[donor] = float(ener) - float(calm)
    return out


def transfer_pairs(records: Sequence[dict[str, Any]], refs: dict[str, dict[str, Any]],
                   seed: int | None = None) -> list[dict[str, Any]]:
    """One row per ``(donor, line)``: output and reference arousal deltas and their ratio."""
    cells = cell_arousal(records, seed)
    deltas = ref_deltas(refs)
    rows = []
    for donor, line in sorted({(d, ln) for d, ln, _ in cells}):
        calm, ener = cells.get((donor, line, "calm")), cells.get((donor, line, "energetic"))
        if calm is None or ener is None:
            continue
        out_delta = ener - calm
        ref_delta = deltas.get(donor)
        ratio = out_delta / ref_delta if ref_delta is not None and abs(ref_delta) > MIN_REF_DELTA else None
        rows.append({"donor": donor, "line": line, "calm_out_arousal": calm, "ener_out_arousal": ener,
                     "out_delta_arousal": out_delta, "ref_delta_arousal": ref_delta,
                     "arousal_transfer_ratio": ratio, "positive": out_delta > 0})
    return rows


def summarize_transfer(rows: Sequence[dict[str, Any]], group: str | None = None) -> dict[str, Any]:
    """Overall (``group`` None) or per ``donor`` / ``line`` transfer summary."""
    def block(sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {"pairs": len(sub),
                "out_delta_median": _median(r["out_delta_arousal"] for r in sub),
                "out_delta_mean": _mean(r["out_delta_arousal"] for r in sub),
                "ref_delta_mean": _mean(r["ref_delta_arousal"] for r in sub),
                "transfer_ratio_median": _median(r["arousal_transfer_ratio"] for r in sub),
                "transfer_ratio_mean": _mean(r["arousal_transfer_ratio"] for r in sub),
                "direction_accuracy": _rate(r["positive"] for r in sub)}

    if group is None:
        return block(rows)
    keys = sorted({r[group] for r in rows})
    return {k: block([r for r in rows if r[group] == k]) for k in keys}


def quality_by_manner(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Guardrail metrics per manner of the reference (calm vs energetic) and their difference."""
    out: dict[str, dict[str, Any]] = {}
    for manner in MANNERS:
        sub = [r for r in records if r.get("manner") == manner]
        ok = [r for r in sub if not r.get("error")]
        checked = sum(int(r.get("stress_checked") or 0) for r in ok)
        wrong = sum(int(r.get("stress_wrong") or 0) for r in ok)
        emo_names = sorted({k for r in ok for k in (r.get("emo_probs") or {})})
        out[manner] = {
            "lines": len(sub), "errors": len(sub) - len(ok),
            "cer_mean": _mean(r.get("cer") for r in ok),
            "cer_bad_rate": _rate(float(r["cer"]) > CER_BAD for r in ok if _finite(r.get("cer"))),
            "missing_words_mean": _mean(r.get("missing_words") for r in ok),
            "lost_word_rate": _rate(int(r["missing_words"]) > 0 for r in ok if _finite(r.get("missing_words"))),
            "speech_flag_rate": _rate(bool(r.get("speech_retry_flags")) for r in ok if "speech_retry_flags" in r),
            "audio_flag_rate": _rate(bool(r.get("audio_retry_flags")) for r in ok if "audio_retry_flags" in r),
            "stress_checked": checked, "stress_wrong": wrong,
            "stress_unaligned": sum(int(r.get("stress_unaligned") or 0) for r in ok),
            "stress_wrong_rate": wrong / checked if checked else None,
            "rescue_rate": _rate(bool(r.get("rescued")) for r in ok),
            "takes_mean": _mean((r.get("worker") or {}).get("takes") for r in ok),
            "arousal_mean": _mean(r.get("arousal") for r in ok),
            "dominance_mean": _mean(r.get("dominance") for r in ok),
            "valence_mean": _mean(r.get("valence") for r in ok),
            "f0_iqr_st_mean": _mean((r.get("speech_manner") or {}).get("f0_iqr_semitones") for r in ok),
            "rms_iqr_db_mean": _mean((r.get("speech_manner") or {}).get("rms_iqr_db") for r in ok),
            "syl_per_sec_mean": _mean((r.get("speech_manner") or {}).get("syllables_per_sec") for r in ok),
            "cos_calm_ref_mean": _mean(r.get("cos_calm_ref") for r in ok),
            "cos_energetic_ref_mean": _mean(r.get("cos_energetic_ref") for r in ok),
            "emo_probs_mean": {k: _mean((r.get("emo_probs") or {}).get(k) for r in ok) for k in emo_names},
            "emo_top": {k: sum(r.get("emo_top") == k for r in ok) for k in emo_names},
        }
    calm, ener = out["calm"], out["energetic"]
    delta_keys = [k for k, v in calm.items() if k not in ("lines", "errors") and (v is None or _finite(v))]
    out["delta"] = {k: _sub(ener.get(k), calm.get(k)) for k in delta_keys}
    out["delta"]["emo_probs_mean"] = {k: _sub(ener["emo_probs_mean"].get(k), calm["emo_probs_mean"].get(k))
                                      for k in sorted(set(calm["emo_probs_mean"]) | set(ener["emo_probs_mean"]))}
    out["delta"]["continuity"] = _sub(ener.get("cos_calm_ref_mean"), calm.get("cos_calm_ref_mean"))
    return out


def washout(fixed: Sequence[dict[str, Any]], prod: Sequence[dict[str, Any]],
            refs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """H4: does the production retry/rescue selection flatten energetic takes? Compares the out-delta of
    ``prod_retry`` with ``fixed_seed`` (same first seed 1001, and the mean of both seeds)."""
    rows_fixed_s1 = {(r["donor"], r["line"]): r for r in transfer_pairs(fixed, refs, PROD_SEED)}
    rows_fixed = {(r["donor"], r["line"]): r for r in transfer_pairs(fixed, refs)}
    rows_prod = {(r["donor"], r["line"]): r for r in transfer_pairs(prod, refs)}
    common = sorted(set(rows_prod) & set(rows_fixed_s1))
    fixed_cells, prod_cells = cell_arousal(fixed, PROD_SEED), cell_arousal(prod)
    per_manner = {m: _mean(_sub(prod_cells.get((d, ln, m)), fixed_cells.get((d, ln, m))) for d, ln in common)
                  for m in MANNERS}
    fixed_med = _median(rows_fixed_s1[k]["out_delta_arousal"] for k in common)
    prod_med = _median(rows_prod[k]["out_delta_arousal"] for k in common)
    ratio = prod_med / fixed_med if fixed_med is not None and prod_med is not None and abs(fixed_med) > 1e-9 \
        else None
    return {"pairs": len(common),
            "fixed_seed_s1001_out_delta_median": fixed_med,
            "fixed_seed_mean_out_delta_median": _median(rows_fixed[k]["out_delta_arousal"]
                                                        for k in common if k in rows_fixed),
            "prod_retry_out_delta_median": prod_med,
            "washout_ratio": ratio,
            "prod_minus_fixed_arousal_by_manner": per_manner,
            "prod_direction_accuracy": _rate(rows_prod[k]["positive"] for k in common),
            "fixed_s1001_direction_accuracy": _rate(rows_fixed_s1[k]["positive"] for k in common)}


def _check(name: str, value: float | None, threshold: float, higher_is_better: bool) -> dict[str, Any]:
    if value is None:
        return {"name": name, "value": None, "threshold": threshold, "passed": None}
    passed = value >= threshold if higher_is_better else value <= threshold
    return {"name": name, "value": value, "threshold": threshold, "passed": passed}


def evaluate_gate(summary: dict[str, Any], gate: dict[str, float] = GATE) -> dict[str, Any]:
    """Gate 0A: GO when every measured check passes; STOP when one fails; INCOMPLETE when one is unmeasured."""
    modes = summary.get("modes", {})
    fixed = modes.get("fixed_seed", {})
    prod = modes.get("prod_retry", {})
    transfer = fixed.get("transfer", {})
    prod_delta = prod.get("quality", {}).get("delta", {})
    fixed_delta = fixed.get("quality", {}).get("delta", {})
    checks = [
        _check("direction_accuracy (fixed_seed)", transfer.get("direction_accuracy"),
               gate["min_direction_accuracy"], True),
        _check("median_transfer_ratio (fixed_seed)", transfer.get("transfer_ratio_median"),
               gate["min_median_transfer_ratio"], True),
        _check("stress_wrong_rate_delta (prod_retry)", prod_delta.get("stress_wrong_rate"),
               gate["max_stress_wrong_rate_delta"], False),
        _check("rescue_rate_delta (prod_retry)", prod_delta.get("rescue_rate"), gate["max_rescue_rate_delta"], False),
        _check("cer_bad_rate_delta (prod_retry)", prod_delta.get("cer_bad_rate"),
               gate["max_cer_bad_rate_delta"], False),
        _check("continuity_delta (fixed_seed)", fixed_delta.get("continuity"), gate["min_continuity_delta"], True),
        _check("washout_ratio (prod/fixed)", summary.get("washout", {}).get("washout_ratio"),
               gate["min_washout_ratio"], True),
    ]
    failed = [c["name"] for c in checks if c["passed"] is False]
    missing = [c["name"] for c in checks if c["passed"] is None]
    verdict = "STOP" if failed else ("INCOMPLETE" if missing else "GO")
    return {"verdict": verdict, "checks": checks, "failed": failed, "unmeasured": missing, "thresholds": dict(gate)}


def summarize(records_by_mode: dict[str, list[dict[str, Any]]], refs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """All aggregates of the report (without the per-clip records)."""
    modes: dict[str, Any] = {}
    for mode, records in records_by_mode.items():
        rows = transfer_pairs(records, refs)
        modes[mode] = {"items": len(records), "errors": sum(bool(r.get("error")) for r in records),
                       "transfer": summarize_transfer(rows), "by_donor": summarize_transfer(rows, "donor"),
                       "by_line": summarize_transfer(rows, "line"), "pairs": rows,
                       "quality": quality_by_manner(records)}
        if mode == "fixed_seed":
            modes[mode]["seed_agreement"] = {
                str(seed): summarize_transfer(transfer_pairs(records, refs, seed)) for seed in FIXED_SEEDS}
    summary: dict[str, Any] = {"modes": modes}
    if "fixed_seed" in records_by_mode and "prod_retry" in records_by_mode:
        summary["washout"] = washout(records_by_mode["fixed_seed"], records_by_mode["prod_retry"], refs)
    summary["gate"] = evaluate_gate(summary)
    return summary


# --------------------------------------------------------------------------------------------------------------
# listening pack


def write_listen_pack(records_by_mode: dict[str, list[dict[str, Any]]], pairs: Sequence[DonorPair],
                      out_dir: Path, *, meter: Callable[[np.ndarray, int], tuple[float, str]] | None = None
                      ) -> list[dict[str, Any]]:
    """Loudness-matched clips and calm-then-energetic pairs: ``listen/prod_retry/`` (the production take) and
    ``listen/fixed_seed_s1001/``, plus both references of every donor in ``listen/refs/``. Returns the file guide."""
    listen = Path(out_dir) / "listen"
    guide: list[dict[str, Any]] = []
    sets = [("prod_retry", "prod_retry", None), ("fixed_seed_s1001", "fixed_seed", PROD_SEED)]
    for folder_name, mode, seed in sets:
        records = records_by_mode.get(mode) or []
        cells = {(r["donor"], r["line"], r["manner"]): r for r in records
                 if not r.get("error") and r.get("processed_wav") and (seed is None or r.get("seed") == seed)}
        folder = listen / folder_name
        for donor, line in sorted({(d, ln) for d, ln, _ in cells}):
            clips: dict[str, tuple[np.ndarray, int]] = {}
            for manner in MANNERS:
                record = cells.get((donor, line, manner))
                if record is None:
                    continue
                audio, rate = read_audio(record["processed_wav"])
                normed, _ = normalize_loudness(to_mono(audio), rate, meter=meter)
                path = folder / f"{donor}__{line}__{manner}.wav"
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(path), normed, rate, subtype="PCM_16")
                clips[manner] = (normed, rate)
                guide.append({"set": folder_name, "donor": donor, "line": line, "kind": manner,
                              "path": str(path.relative_to(out_dir))})
            if len(clips) == 2:
                pair_audio, pair_rate = stitch_pair(*clips["calm"], *clips["energetic"])
                path = folder / f"{donor}__{line}__pair_calm_then_energetic.wav"
                sf.write(str(path), pair_audio, pair_rate, subtype="PCM_16")
                guide.append({"set": folder_name, "donor": donor, "line": line, "kind": "pair",
                              "path": str(path.relative_to(out_dir))})
    for pair in pairs:
        for manner in MANNERS:
            audio, rate = read_audio(pair.clip(manner).wav)
            normed, _ = normalize_loudness(to_mono(audio), rate, meter=meter)
            path = listen / "refs" / f"{pair.id}__ref_{manner}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(path), normed, rate, subtype="PCM_16")
            guide.append({"set": "refs", "donor": pair.id, "line": None, "kind": f"ref_{manner}",
                          "path": str(path.relative_to(out_dir))})
    return guide


# --------------------------------------------------------------------------------------------------------------
# report


def clean_json(value: Any) -> Any:
    """JSON-safe copy: non-finite floats -> None, numpy scalars/arrays -> Python, tuples -> lists, floats rounded."""
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), 4) if math.isfinite(float(value)) else None
    return value


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}" if math.isfinite(float(value)) else "—"
    return str(value)


def _pct(value: Any) -> str:
    return "—" if value is None else f"{100 * float(value):.0f}%"


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines + [""]


def render_markdown(report: dict[str, Any]) -> str:
    """``report_0a.md``: the Gate 0A verdict first, then the tables behind it."""
    summary = report["summary"]
    gate = summary["gate"]
    md = ["# Wave 0A: ESpeech RU -> RU emotion transfer (calm vs energetic donor refs)", "",
          f"Gate 0A verdict: **{gate['verdict']}**", ""]
    md += _table(["check", "value", "threshold", "passed"],
                 [[c["name"], _fmt(c["value"]), _fmt(c["threshold"], 2), _fmt(c["passed"])] for c in gate["checks"]])
    md += ["## Setup", "",
           f"- donors: {len(report['donors'])}; lines: {', '.join(line['id'] for line in report['lines'])}",
           f"- modes: {', '.join(summary['modes'])}; target_syl_per_sec {report['config']['target_syl_per_sec']}",
           "- transfer ratio = (energetic out arousal - calm out arousal) / (energetic ref arousal - calm ref "
           "arousal), audeering arousal on post-processed takes", ""]
    md += ["## Donors", ""]
    refs = report.get("references", {})
    md += _table(["donor", "gender", "calm ref arousal", "energetic ref arousal", "ref delta", "manifest clip delta"],
                 [[d["id"], d["gender"], _fmt(refs.get(d["id"], {}).get("calm", {}).get("arousal")),
                   _fmt(refs.get(d["id"], {}).get("energetic", {}).get("arousal")),
                   _fmt(_sub(refs.get(d["id"], {}).get("energetic", {}).get("arousal"),
                             refs.get(d["id"], {}).get("calm", {}).get("arousal"))),
                   _fmt(d["clip_delta"])] for d in report["donors"]])
    for mode, data in summary["modes"].items():
        t = data["transfer"]
        md += [f"## Mode `{mode}`", "",
               f"{data['items']} takes, {data['errors']} errors. "
               f"Overall: out delta median {_fmt(t['out_delta_median'])}, "
               f"transfer ratio median {_fmt(t['transfer_ratio_median'])} / mean {_fmt(t['transfer_ratio_mean'])}, "
               f"direction {_pct(t['direction_accuracy'])} of {t['pairs']} pairs.", "", "### Per donor", ""]
        md += _table(["donor", "pairs", "out delta mean", "ref delta", "ratio median", "direction"],
                     [[k, str(v["pairs"]), _fmt(v["out_delta_mean"]), _fmt(v["ref_delta_mean"]),
                       _fmt(v["transfer_ratio_median"]), _pct(v["direction_accuracy"])]
                      for k, v in data["by_donor"].items()])
        md += ["### Per line type", ""]
        md += _table(["line", "pairs", "out delta median", "ratio median", "ratio mean", "direction"],
                     [[k, str(v["pairs"]), _fmt(v["out_delta_median"]), _fmt(v["transfer_ratio_median"]),
                       _fmt(v["transfer_ratio_mean"]), _pct(v["direction_accuracy"])]
                      for k, v in data["by_line"].items()])
        q = data["quality"]
        rows = [("arousal mean", "arousal_mean", _fmt), ("dominance mean", "dominance_mean", _fmt),
                ("valence mean", "valence_mean", _fmt), ("CER mean", "cer_mean", _fmt),
                ("CER > 0.15", "cer_bad_rate", _pct), ("lost-word lines", "lost_word_rate", _pct),
                ("missing words / line", "missing_words_mean", _fmt), ("speech retry flags", "speech_flag_rate", _pct),
                ("audio retry flags", "audio_flag_rate", _pct), ("stress wrong / checked", "stress_wrong_rate", _pct),
                ("stress unaligned words", "stress_unaligned", _fmt), ("rescue rate", "rescue_rate", _pct),
                ("takes (winner #)", "takes_mean", _fmt), ("F0 IQR (st)", "f0_iqr_st_mean", _fmt),
                ("loudness IQR (dB)", "rms_iqr_db_mean", _fmt), ("syllables / s", "syl_per_sec_mean", _fmt),
                ("cos to calm ref", "cos_calm_ref_mean", _fmt),
                ("cos to energetic ref", "cos_energetic_ref_mean", _fmt)]
        md += ["### Guardrails: calm vs energetic reference", ""]
        md += _table(["metric", "calm", "energetic", "delta"],
                     [[name, f(q["calm"].get(key)), f(q["energetic"].get(key)),
                       _fmt(q["delta"].get(key))] for name, key, f in rows])
        emo = q["delta"].get("emo_probs_mean") or {}
        if emo:
            md += ["GigaAM-Emo mean probability shift (energetic - calm): "
                   + ", ".join(f"{k} {_fmt(v)}" for k, v in emo.items()), ""]
        md += [f"Continuity: cos(ener_out, calm_ref) - cos(calm_out, calm_ref) = {_fmt(q['delta'].get('continuity'))}",
               ""]
    if "washout" in summary:
        w = summary["washout"]
        md += ["## Fixed seed vs production retry (H4 selection washout)", ""]
        md += _table(["metric", "value"], [
            ["pairs", str(w["pairs"])],
            ["fixed_seed s1001 out delta median", _fmt(w["fixed_seed_s1001_out_delta_median"])],
            ["fixed_seed (both seeds) out delta median", _fmt(w["fixed_seed_mean_out_delta_median"])],
            ["prod_retry out delta median", _fmt(w["prod_retry_out_delta_median"])],
            ["washout ratio (prod / fixed s1001)", _fmt(w["washout_ratio"])],
            ["prod - fixed arousal, calm refs", _fmt(w["prod_minus_fixed_arousal_by_manner"].get("calm"))],
            ["prod - fixed arousal, energetic refs", _fmt(w["prod_minus_fixed_arousal_by_manner"].get("energetic"))],
            ["direction fixed s1001 / prod", f"{_pct(w['fixed_s1001_direction_accuracy'])} / "
                                             f"{_pct(w['prod_direction_accuracy'])}"]])
    guide = report.get("listen", [])
    if guide:
        md += ["## Listening guide", "",
               "All clips are loudness-matched (-18 LUFS, peak <= 0.92). Start with `listen/prod_retry/*__pair_calm_"
               "then_energetic.wav` (calm take, 0.55 s pause, energetic take); `listen/fixed_seed_s1001/` is the same "
               "without retries; `listen/refs/` holds the donor references.", ""]
        pairs_only = [g for g in guide if g["kind"] == "pair"]
        md += _table(["set", "donor", "line", "file"],
                     [[g["set"], g["donor"], g["line"] or "", f"`{g['path']}`"] for g in pairs_only])
    return "\n".join(md).rstrip() + "\n"


def write_report(out_dir: Path, report: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = clean_json(report)
    json_path, md_path = out_dir / "report_0a.json", out_dir / "report_0a.md"
    write_text_atomic(json_path, json.dumps(clean, ensure_ascii=False, indent=1, allow_nan=False))
    write_text_atomic(md_path, render_markdown(clean))
    return json_path, md_path


def strip_embeddings(refs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {d: {m: {k: v for k, v in metrics.items() if k != "embedding"} for m, metrics in manners.items()}
            for d, manners in refs.items()}


# --------------------------------------------------------------------------------------------------------------
# CLI


def plan_summary(pairs: Sequence[DonorPair], jobs: dict[str, dict[str, Any]], force: bool) -> str:
    lines = [f"Wave 0A plan: {len(pairs)} donors"]
    for pair in pairs:
        lines.append(f"  {pair.id:40s} {pair.gender:6s} calm {pair.calm.clip_arousal:.3f} -> energetic "
                     f"{pair.energetic.clip_arousal:.3f} (gap {pair.clip_delta:+.3f})")
    any_job = next(iter(jobs.values()))
    durations = {i["meta"]["line"]: i["duration"] for i in any_job["items"]}
    for line in TEST_LINES:
        lines.append(f"  line {line.id:20s} {durations.get(line.id, 0):.3f} s  {line.text}")
    for mode, job in jobs.items():
        todo = len(pending_items(job, force))
        lines.append(f"  mode {mode:12s} {len(job['items'])} items, {todo} to synthesise "
                     f"(attempts {job['attempts']}, rescue {job['rescue']}, audio_check {job['audio_check']})")
    return "\n".join(lines)


def run_experiment(out_dir: Path, donors_dir: Path, count: int, *, device: str = "cuda", force: bool = False,
                   dry_run: bool = False, modes: Sequence[str] = MODES, runner: WorkerRunner = run_f5_worker,
                   scorer: Scorer | None = None,
                   meter: Callable[[np.ndarray, int], tuple[float, str]] | None = None) -> dict[str, Any]:
    """The whole wave: select, synthesise (unless ``dry_run``), measure, write the report and listening pack."""
    out_dir = Path(out_dir)
    pairs = select_donor_pairs(donors_dir, count)
    if not pairs:
        raise SystemExit(f"no eligible calm/energetic donor pairs in {donors_dir}")
    trim, rate = load_trim(), load_target_rate()
    jobs = {mode: build_job(mode, pairs, out_dir, trim=trim, target_syl_per_sec=rate, device=device)
            for mode in modes}
    print(plan_summary(pairs, jobs, force))
    if dry_run:
        return {"dry_run": True, "donors": [donor_record(p) for p in pairs],
                "items": {m: len(j["items"]) for m, j in jobs.items()}}
    for mode, job in jobs.items():
        synthesize_mode(job, out_dir, mode, force=force, runner=runner)
    scorer = scorer or ModelScorer(device)
    refs = score_references(pairs, scorer)
    records_by_mode = {mode: evaluate_mode(job, out_dir, mode, trim, scorer, refs) for mode, job in jobs.items()}
    summary = summarize(records_by_mode, refs)
    guide = write_listen_pack(records_by_mode, pairs, out_dir, meter=meter)
    report = {"experiment": "M8 Wave 0A ESpeech RU->RU upper bound",
              "config": {"model": ESPEECH_REPO, "target_syl_per_sec": rate, "trim": trim, "embed_model": EMBED_MODEL,
                         "modes": {m: {k: v for k, v in jobs[m].items() if k not in ("items", "stats_path")}
                                   for m in jobs},
                         "fixed_seeds": list(FIXED_SEEDS), "prod_seed": PROD_SEED, "device": device},
              "lines": [{**asdict(line), "listen": list(line.listen),
                         "duration": line_duration(line.text, rate)} for line in TEST_LINES],
              "donors": [donor_record(p) for p in pairs], "references": strip_embeddings(refs),
              "summary": summary, "records": records_by_mode, "listen": guide}
    json_path, md_path = write_report(out_dir, report)
    print(f"Gate 0A: {summary['gate']['verdict']}\nreport: {json_path}\n        {md_path}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--donors-dir", type=Path, default=DEFAULT_DONORS_DIR)
    parser.add_argument("--donors", type=int, default=6, help="donor count (balanced male/female)")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true", help="synthesise again even when takes exist")
    parser.add_argument("--dry-run", action="store_true", help="select donors and build jobs only")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stderr)
    if args.donors < 2:
        parser.error("--donors must be at least 2")
    run_experiment(args.out_dir, args.donors_dir, args.donors, device=args.device, force=args.force,
                   dry_run=args.dry_run, modes=args.modes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
