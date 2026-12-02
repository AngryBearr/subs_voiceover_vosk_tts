"""How much video memory (VRAM) the card has, and whether two GPU jobs may run at the same time on it.

The speed-ups of the pipeline overlap GPU work: the on-screen text scan beside diarization and recognition, the mix
(voice separation) of one engine beside the voice-over of the next, the video compression beside the voicing. They
were measured on a 16 GB card. ``gpu.parallel`` in the config decides what happens on others:

* ``auto`` (default): an overlap runs only when the card is known and big enough for it with a safety margin, and
  enough memory is free at that moment; otherwise the jobs go one after another (slower, but nothing fails);
* ``on``: always overlap; ``off``: never overlap (the order before the speed-ups).

The sizes below are peaks measured on an RTX 4070 Ti SUPER (``timings.json``), or estimates where marked; the
real peaks of the jobs we had no number for are written to ``logs/vram_peaks.json`` of the episode
(``record_peak``) so that the table can be tuned later.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

log = logging.getLogger(__name__)

T = TypeVar("T")

MODES = ("auto", "on", "off")
MARGIN_MB = 1536  # kept free on top of the jobs' own peaks: the desktop, allocator growth, CUDA contexts

# Peak VRAM of a job in MiB. Measured: diarize, asr (Whisper large-v3; Cohere 6412), voice, ocr.
# Estimates (to be replaced by the numbers of vram_peaks.json): f5 (3.1 GB alone + speech check + stress listener),
# teratts, demucs (Hybrid Demucs, 30 s chunks), nvenc (encoder sessions + CUDA context).
PEAK_MB: dict[str, int] = {"diarize": 4700, "asr": 8600, "voice": 1800, "ocr": 500,
                           "f5": 5500, "teratts": 2000, "demucs": 3000, "nvenc": 1536}


@dataclass(frozen=True)
class Overlap:
    """A job (``own``) that may start beside other GPU jobs (``partners``); ``sequential`` says what happens if not."""

    label: str
    own: str
    partners: tuple[str, ...]
    sequential: str


OVERLAPS: dict[str, Overlap] = {
    "ocr": Overlap("OCR", "ocr", ("diarize", "asr", "voice"), "OCR after ASR, one at a time"),
    "mix": Overlap("mix", "demucs", ("f5", "teratts"), "each mix finishes before the next engine starts"),
    "compress": Overlap("video compression", "nvenc", ("f5", "teratts", "demucs"),
                        "the video is compressed in the final mux, after the voicing"),
}


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


def normalize_mode(value: object) -> str:
    """``auto`` / ``on`` / ``off`` from a config value (also true/false); anything else means ``auto``."""
    if value is True:
        return "on"
    if value is False:
        return "off"
    text = str(value or "auto").strip().lower()
    if text not in MODES:
        log.warning("gpu.parallel %r is not one of %s: using auto", value, ", ".join(MODES))
        return "auto"
    return text


_total_mb: float | None = None
_total_lock = threading.Lock()


def reset_cache() -> None:
    """Forget the cached card size (for tests)."""
    global _total_mb
    with _total_lock:
        _total_mb = None


def _device_index() -> int:
    first = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    return int(first) if first.isdigit() else 0


def query_vram() -> tuple[float, float] | None:
    """(total, free) VRAM in MiB of the first GPU, or None when there is no NVIDIA card or no way to ask."""
    index = _device_index()
    try:
        out = subprocess.run(["nvidia-smi", f"--id={index}", "--query-gpu=memory.total,memory.free",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, check=True)
        total, free = (float(part) for part in out.stdout.strip().splitlines()[0].split(","))
        return total, free
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    try:
        import pynvml as nvml

        nvml.nvmlInit()
        try:
            info = nvml.nvmlDeviceGetMemoryInfo(nvml.nvmlDeviceGetHandleByIndex(index))
            return info.total / 2**20, info.free / 2**20
        finally:
            nvml.nvmlShutdown()
    except Exception as error:  # noqa: BLE001 - no driver, no module: the card is unknown
        log.debug("NVML memory query failed: %s", error)
    try:
        torch = sys.modules.get("torch")
        if torch is not None and bool(getattr(torch.cuda, "is_initialized", lambda: False)()):
            if not torch.cuda.is_available():
                return None
            # PyTorch re-indexes CUDA_VISIBLE_DEVICES from 0, so logical 0 is always the first visible GPU.
            free, total = torch.cuda.mem_get_info(0)
            return total / 2**20, free / 2**20
        # A child releases the CUDA context instead of leaving one in this process.
        code = ("import torch\n"
                "if torch.cuda.is_available():\n"
                "    free, total = torch.cuda.mem_get_info(0)\n"
                "    print(f'{total / 2**20},{free / 2**20}')\n")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=15, check=True)
        lines = [line.strip() for line in out.stdout.splitlines() if line.strip()]
        if not lines:
            return None
        total, free = (float(part) for part in lines[-1].split(","))
        return total, free
    except Exception as error:  # noqa: BLE001 - unavailable CUDA is an unknown card
        log.debug("GPU memory unknown: %s", error)
        return None


def gpu_memory() -> tuple[float, float] | None:
    """(total, free) in MiB; the total is asked once, the free memory every time."""
    global _total_mb
    found = query_vram()
    if found is None:
        return None
    with _total_lock:
        if _total_mb is None:
            _total_mb = found[0]
        return _total_mb, found[1]


def _gb(mb: float) -> str:
    return f"{mb / 1024:.1f} GB"


# RAM of one mix (stt.mix, in this process): the original, the voice-over, the extra layers, the result and the
# ducking envelope at 48 kHz. Measured peak (16.11, real episodes): 17 GB for 131 min, 9 GB for 65 min, ~0.12 GB per
# minute (part of it the memory-mapped vocal stem, which the kernel can drop); MIX_RAM_MARGIN_GB is kept for the
# jobs that start beside it.
MIX_RAM_GB_PER_MIN = 0.12
MIX_RAM_MARGIN_GB = 3.0


def available_ram_gb() -> float | None:
    """``MemAvailable`` of ``/proc/meminfo`` in GB, or None where there is none (not Linux)."""
    try:
        with open("/proc/meminfo", encoding="ascii") as file:
            for line in file:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except (OSError, ValueError, IndexError):
        pass
    return None


MIX_RAM_WAIT_S = 30 * 60  # the longest a mix waits for RAM; then it starts anyway (the swap may still carry it)
MIX_RAM_POLL_S = 10.0


def mix_ram_needed(minutes: float) -> float:
    """GB of free RAM a mix of a ``minutes``-long episode should find before it starts."""
    return minutes * MIX_RAM_GB_PER_MIN + MIX_RAM_MARGIN_GB


def wait_for_mix_ram(minutes: float | None, label: str = "", *, max_wait_s: float = MIX_RAM_WAIT_S,
                     poll_s: float = MIX_RAM_POLL_S) -> bool:
    """Wait until the RAM a mix needs is free (other jobs of the process, e.g. the F5 voicing, finish or shrink).
    True if it is free (or unknown: nothing to wait for), False if ``max_wait_s`` passed without it."""
    if minutes is None:
        return True
    need = mix_ram_needed(minutes)
    deadline = time.monotonic() + max_wait_s
    logged = False
    while True:
        free = available_ram_gb()
        if free is None or free >= need:
            if logged:
                log.info("[%s] %.1f GB of RAM free now: the mix starts", label, free or 0.0)
            return True
        if time.monotonic() >= deadline:
            log.warning("[%s] the mix needs %.1f GB of RAM, %.1f GB free after %.0f min of waiting: starting anyway",
                        label, need, free, max_wait_s / 60)
            return False
        if not logged:
            log.info("[%s] the mix of %.0f min needs %.1f GB of RAM, %.1f GB free: waiting for other jobs",
                     label, minutes, need, free)
            logged = True
        time.sleep(poll_s)


MIN_PEAK_MB = 256  # an observed peak is never trusted below this (a job that barely touched the card)
# Names the peaks are recorded under (``record_peak``: the stage modules' ``<stage>.<engine>``) per key of ``PEAK_MB``;
# the largest of them is the job's observed peak
PEAK_ALIASES: dict[str, tuple[str, ...]] = {"f5": ("f5", "voiceover.f5", "check.f5"),
                                            "teratts": ("teratts", "voiceover.teratts", "check.teratts")}
# Jobs whose observed peak says nothing: the encoder is a child ffmpeg the parent's measurement does not see
UNOBSERVABLE_PEAKS = frozenset({"nvenc"})


def _peak_value(value: object) -> float | None:
    """A positive finite number of MiB (not a bool, not ``Infinity``), else None."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _read_json_dict(path: Path) -> dict[str, Any]:
    """The JSON object of ``path``; {} when missing, unreadable or not an object."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def load_peaks(path: Path | None) -> dict[str, int]:
    """Observed peaks of ``vram_peaks.json`` (``record_peak``) as {job: MiB}; {} when missing or unreadable.
    Besides the names as recorded, every key of ``PEAK_ALIASES`` gets the largest peak of its aliases."""
    if path is None:
        return {}
    peaks: dict[str, int] = {}
    for name, value in _read_json_dict(Path(path)).items():
        number = _peak_value(value)
        if number is not None:
            peaks[str(name)] = round(number)
    for job, aliases in PEAK_ALIASES.items():
        seen = [peaks[alias] for alias in aliases if alias in peaks]
        if seen:
            peaks[job] = max(seen)
    return peaks


def effective_peak_mb(name: str, peaks_file: Path | None = None, *, headroom: float = 1.1,
                      peaks: dict[str, int] | None = None) -> int:
    """Peak VRAM of job ``name`` to plan with: the static ``PEAK_MB``, raised to the observed peak of ``peaks_file``
    times ``headroom`` when that is higher. A short test run never lowers the estimate below the static table, and
    the jobs of ``UNOBSERVABLE_PEAKS`` keep it as it is. ``peaks`` saves re-reading the file."""
    static = PEAK_MB.get(name, MIN_PEAK_MB)
    if name in UNOBSERVABLE_PEAKS:
        return static
    observed = (load_peaks(peaks_file) if peaks is None else peaks).get(name, 0)
    if observed > 0:
        return max(static, MIN_PEAK_MB, round(observed * headroom))
    return static


def decide(name: str, mode: object = "auto", *, uses_gpu: bool = True, peaks_file: Path | None = None) -> Decision:
    """May overlap ``name`` (a key of ``OVERLAPS``) start now? Static rule: the card must hold the heaviest partner,
    the job itself and ``MARGIN_MB``; and what is free at this moment must hold the job and the margin. With
    ``peaks_file`` the jobs' peaks observed on this machine (``effective_peak_mb``) replace the static table."""
    spec = OVERLAPS[name]
    mode = normalize_mode(mode)
    if mode == "on":
        return Decision(True, "gpu.parallel is on")
    if mode == "off":
        return Decision(False, f"gpu.parallel is off: {spec.sequential}")
    if not uses_gpu:
        return Decision(True, f"{spec.label} does not use the GPU")
    memory = gpu_memory()
    if memory is None:
        return Decision(False, f"GPU memory unknown: {spec.sequential}")
    total, free = memory
    peaks = load_peaks(peaks_file)
    own = effective_peak_mb(spec.own, peaks=peaks)
    required = max(effective_peak_mb(p, peaks=peaks) for p in spec.partners) + own + MARGIN_MB
    if total < required:
        return Decision(False, f"{_gb(total)} GPU, {spec.label} beside the other jobs needs {_gb(required)}: "
                               f"{spec.sequential}")
    if free < own + MARGIN_MB:
        return Decision(False, f"{_gb(free)} of GPU memory free now, {spec.label} needs {_gb(own + MARGIN_MB)}: "
                               f"{spec.sequential}")
    return Decision(True, f"{_gb(total)} GPU ({_gb(free)} free): {spec.label} runs beside the other jobs")


def allow_overlap(name: str, mode: object = "auto", *, uses_gpu: bool = True, peaks_file: Path | None = None) -> bool:
    """``decide`` with the reason in the log; True if the overlap may start."""
    decision = decide(name, mode, uses_gpu=uses_gpu, peaks_file=peaks_file)
    log.info("GPU overlap '%s': %s", name, decision.reason)
    return decision.allowed


_peaks_lock = threading.Lock()


def record_peak(path: Path | None, name: str, peak_mb: float | None) -> None:
    """Keep the peak VRAM of a job (MiB, the larger of the old and the new value) in the JSON file ``path``."""
    if path is None or not peak_mb:
        return
    from utils.atomic_io import write_text_atomic

    new = _peak_value(peak_mb)
    if new is None:
        return
    with _peaks_lock:
        data = _read_json_dict(path)
        data[name] = round(max(_peak_value(data.get(name)) or 0.0, new))
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True))
    log.info("peak VRAM of %s: %d MB", name, data[name])


_timings_lock = threading.Lock()


def _seconds(value: object) -> float:
    """A finite non-negative number of seconds, else 0."""
    if isinstance(value, bool):
        return 0.0
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return number if math.isfinite(number) and number >= 0 else 0.0


def record_stage_timing(path: Path | None, stage: str, seconds: float, *, engine: str | None = None,
                        peak_mb: float | None = None) -> None:
    """Add one run of ``stage`` (``engine``'s, if any) to the JSON file ``path``: its count, the total seconds of all
    runs (``total_s``), the seconds and time of the last run (``last_s``, ``last_at``) and the largest VRAM peak seen.
    Written atomically; nothing happens without ``path``."""
    if path is None:
        return
    from utils.atomic_io import write_text_atomic

    key = f"{stage}.{engine}" if engine else stage
    with _timings_lock:
        data = _read_json_dict(Path(path))
        stages = data.get("stages") if isinstance(data.get("stages"), dict) else {}
        old = stages.get(key) if isinstance(stages.get(key), dict) else {}
        runs = old.get("runs")
        runs = runs if isinstance(runs, int) and not isinstance(runs, bool) and runs >= 0 else 0
        entry: dict[str, Any] = {"stage": stage, **({"engine": engine} if engine else {}),
                                 "runs": runs + 1,
                                 "total_s": round(_seconds(old.get("total_s")) + _seconds(seconds), 2),
                                 "last_s": round(_seconds(seconds), 2),
                                 "last_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        peak = max(_peak_value(old.get("peak_mb")) or 0.0, _peak_value(peak_mb) or 0.0)
        if peak:
            entry["peak_mb"] = round(peak)
        stages[key] = entry
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(Path(path), json.dumps({"schema": "stage-timings-v1", "stages": stages},
                                                 ensure_ascii=False, indent=1, sort_keys=True) + "\n")


def build_run_summary(timings_path: Path | None, peaks_path: Path | None, *,
                      out: Path | None = None) -> dict[str, Any]:
    """Summary of a run: the stages' times (``record_stage_timing``) slowest first, each with its last run
    (``last_s``) and all its runs together (``total_s``), the total, and the observed VRAM peaks (``record_peak``,
    the stage names mapped to the jobs of ``PEAK_MB`` by ``PEAK_ALIASES``) next to the static budget. Saved
    atomically as ``run_summary.json`` beside ``timings_path`` (or to ``out``) when there is anything to say."""
    from utils.atomic_io import write_text_atomic

    stages: dict[str, Any] = {}
    if timings_path is not None:
        found = _read_json_dict(Path(timings_path)).get("stages")
        stages = found if isinstance(found, dict) else {}
    rows = []
    for key, entry in stages.items():
        if not isinstance(entry, dict):
            continue
        total_s = _seconds(entry.get("total_s"))
        last_s = _seconds(entry.get("last_s")) if "last_s" in entry else total_s
        rows.append({**entry, "key": str(key), "total_s": round(total_s, 2), "last_s": round(last_s, 2)})
    rows.sort(key=lambda row: -row["total_s"])
    total = round(sum(row["total_s"] for row in rows), 2)
    last_total = round(sum(row["last_s"] for row in rows), 2)
    for row in rows:
        row["share"] = round(row["total_s"] / total, 3) if total else 0.0
    observed = load_peaks(peaks_path)
    recorded = set(_read_json_dict(Path(peaks_path))) if peaks_path is not None else set()
    aliases = {alias for names in PEAK_ALIASES.values() for alias in names if alias not in PEAK_ALIASES}
    vram = []
    for name in sorted(set(PEAK_MB) | (set(observed) - aliases)):
        static = PEAK_MB.get(name)
        seen = observed.get(name)
        vram.append({"job": name, "static_mb": static, "observed_mb": seen,
                     "planned_mb": effective_peak_mb(name, peaks=observed) if static or seen else None,
                     "over_budget": bool(seen and static and seen > static),
                     **({"observed_as": [a for a in PEAK_ALIASES[name] if a in recorded and a in observed]}
                        if name in PEAK_ALIASES else {})})
    summary: dict[str, Any] = {"schema": "run-summary-v1", "total_s": total, "last_total_s": last_total,
                               "stages": rows, "vram": vram}
    target = out if out is not None else (Path(timings_path).with_name("run_summary.json") if timings_path else None)
    if target is not None and (rows or observed):
        target.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(target, json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    return summary


def is_gpu_oom(error: BaseException) -> bool:
    from stt.worker import gpu_out_of_memory

    return gpu_out_of_memory(f"{type(error).__name__}: {error}") or "out of memory" in str(error).lower()


def free_gpu_memory() -> None:
    """Hand the cached but unused video memory of this process back (best effort)."""
    gc.collect()
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as error:  # noqa: BLE001
        log.debug("could not empty the CUDA cache: %s", error)


def run_with_cpu_fallback(run: Callable[[str], T], what: str, *, wait_s: float = 30.0,
                          sleep: Callable[[float], None] = time.sleep) -> T:
    """``run("cuda")``; if the card is out of memory, wait ``wait_s`` and try once more, then ``run("cpu")``
    (slower, same result). Other errors are raised as they are."""
    reason = ""
    for attempt in (1, 2):
        try:
            return run("cuda")
        except Exception as error:  # noqa: BLE001
            if not is_gpu_oom(error):
                raise
            reason = f"{type(error).__name__}: {str(error)[:200]}"
        free_gpu_memory()  # outside the except block: the failed model is released first
        if attempt == 1:
            log.warning("%s ran out of GPU memory (%s); trying again in %.0f s", what, reason, wait_s)
            sleep(wait_s)
    log.warning("%s ran out of GPU memory again (%s); doing it on the CPU (slower)", what, reason)
    return run("cpu")
