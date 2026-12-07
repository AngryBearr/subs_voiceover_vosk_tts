"""Experimental IndexTTS-2.5 job for Milestone 8 Wave 0C (track 1): studio-clean emotional English references.

    models/index-tts/.venv/bin/python -I research/indextts_exp_worker.py job.json results.json

Runs inside the IndexTTS virtual environment (``models/index-tts/.venv``) and imports nothing from this repository:
that environment has none of ``subs_env``'s packages. The job:

    {"indextts_repo": "/abs/models/index-tts", "model_dir": "/abs/models/index-tts/checkpoints",
     "use_bf16": true, "use_qwen_emo": true,
     "items": [{"id", "spk_audio_prompt", "text", "lang": "EN", "out_wav", "seed",
                "mode": "emo_vector" | "emo_audio" | "emo_text",
                "emo_vector": [8 numbers], "emo_audio_prompt": "...", "emo_text": "...",
                "emo_alpha": 0.55, "use_random": false, "normalize_emo_vec": true}, ...]}

Upstream API (``indextts/infer_v2_5.py``): ``IndexTTS2(cfg_path, model_dir, use_bf16, ..., use_qwen_emo)`` and
``tts.infer(spk_audio_prompt, text, output_path, lang, emo_audio_prompt=None, emo_alpha=1.0, emo_vector=None,
use_emo_text=False, emo_text=None, use_random=False, ...)``. With ``output_path=None`` it returns
``(22050, int16 array of shape (n, 1))``. Notes taken from that code:

- an ``emo_vector`` (order: happy, angry, sad, afraid, disgusted, melancholic, surprised, calm) is scaled by
  ``emo_alpha`` inside ``infer``; ``normalize_emo_vec`` (the bias the upstream web UI applies, sum capped at 0.8) is
  applied here first unless the item sets ``normalize_emo_vec: false``;
- ``emo_audio_prompt`` is ignored by upstream when a vector or emotion text is given, so the modes are exclusive;
- ``use_emo_text`` needs QwenEmotion, loaded at init only with ``use_qwen_emo=True``: this worker loads it only when
  the job asks for it **and** some item has ``mode == "emo_text"`` (it costs video memory);
- the module sets ``HF_HUB_CACHE=./checkpoints/hf_cache`` relative to the working directory at import, so the job
  works from ``indextts_repo`` (every path in the job is made absolute first).

The model is loaded once per job. Every take is written as a 24 kHz mono PCM_16 WAV (``pydub`` inside X-Voice reads
that without ``ffprobe``), whole or not at all. The results are ``{"items": [{"id", "out_wav", "error", "seconds",
"mode", "emo_alpha", "seed"}, ...], "peak_vram_allocated_gb", "peak_vram_reserved_gb", "use_qwen_emo",
"load_seconds"}``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("research.indextts_exp_worker")

OUT_RATE = 24000
EMO_DIM = 8
MODES = ("emo_vector", "emo_audio", "emo_text")
REQUIRED = ("id", "spk_audio_prompt", "text", "out_wav", "seed", "mode")
PATH_KEYS = ("spk_audio_prompt", "emo_audio_prompt", "out_wav")


def _number(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{key} must be a finite number, got {value!r}")
    return float(value)


def item_settings(item: dict[str, Any]) -> dict[str, Any]:
    """The ``tts.infer`` keyword arguments of one item (besides the speaker prompt, text and output path), checked.

    A missing field, an unknown mode, a vector that is not 8 numbers in 0..1, an ``emo_alpha`` outside 0..1 or a
    non-boolean flag is an error: a silently defaulted lever would spoil the comparison."""
    missing = [key for key in REQUIRED if key not in item]
    if missing:
        raise ValueError(f"item without {', '.join(missing)}")
    mode = item["mode"]
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, got {mode!r}")
    if not isinstance(item["text"], str) or not item["text"].strip():
        raise ValueError("text must be a non-empty string")
    alpha = _number(item.get("emo_alpha", 1.0), "emo_alpha")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"emo_alpha must be within 0..1, got {alpha}")
    flags = {key: item.get(key, default) for key, default in (("use_random", False), ("normalize_emo_vec", True))}
    for key, value in flags.items():
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be true or false, got {value!r}")
    lang = item.get("lang", "EN")
    if not isinstance(lang, str) or not lang:
        raise ValueError(f"lang must be a language code, got {lang!r}")
    out: dict[str, Any] = {"lang": lang, "emo_alpha": alpha, "use_random": flags["use_random"],
                           "emo_audio_prompt": None, "emo_vector": None, "use_emo_text": False, "emo_text": None,
                           "normalize_emo_vec": flags["normalize_emo_vec"]}
    if mode == "emo_vector":
        vector = item.get("emo_vector")
        if not isinstance(vector, list) or len(vector) != EMO_DIM:
            raise ValueError(f"emo_vector must be a list of {EMO_DIM} numbers")
        values = [_number(v, "emo_vector") for v in vector]
        if any(v < 0.0 or v > 1.0 for v in values) or sum(values) <= 0.0:
            raise ValueError("emo_vector values must be within 0..1 and not all zero")
        out["emo_vector"] = values
    elif mode == "emo_audio":
        prompt = item.get("emo_audio_prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("emo_audio mode needs emo_audio_prompt")
        out["emo_audio_prompt"] = prompt
    else:
        text = item.get("emo_text")
        if text is not None and (not isinstance(text, str) or not text.strip()):
            raise ValueError("emo_text must be a non-empty string when given")
        out.update(use_emo_text=True, emo_text=text)
    return out


def needs_qwen_emo(job: dict[str, Any]) -> bool:
    """Load QwenEmotion only when the job allows it and some item needs it (``mode == "emo_text"``)."""
    return bool(job.get("use_qwen_emo")) and any(item.get("mode") == "emo_text" for item in job.get("items", []))


def absolute_paths(job: dict[str, Any], base: Path) -> dict[str, Any]:
    """The job with every file path resolved against ``base`` (the worker later works from the IndexTTS folder)."""
    def resolve(value: Any) -> Any:
        return str((base / value).resolve()) if isinstance(value, str) and value else value

    out = {**job, **{key: resolve(job.get(key)) for key in ("indextts_repo", "model_dir") if job.get(key)}}
    out["items"] = [{**item, **{key: resolve(item[key]) for key in PATH_KEYS if item.get(key)}}
                    for item in job.get("items", [])]
    return out


def to_mono_float(wav: Any) -> Any:
    """Mono float32 in -1..1 from the upstream int16 ``(n, channels)`` array (or a float array)."""
    import numpy as np

    data = np.asarray(wav)
    scale = 32768.0 if np.issubdtype(data.dtype, np.integer) else 1.0
    data = data.astype(np.float32) / scale
    if data.ndim == 2:
        data = data.mean(axis=1) if data.shape[1] <= data.shape[0] else data.mean(axis=0)
    return np.clip(data.reshape(-1), -1.0, 1.0).astype(np.float32)


def resample_linear(audio: Any, src: int, dst: int) -> Any:
    """Plain resampling for the tests and as a fallback when ``librosa`` is missing."""
    import numpy as np

    if src == dst or len(audio) == 0:
        return np.asarray(audio, dtype=np.float32)
    n = max(1, int(round(len(audio) * dst / src)))
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def resample(audio: Any, src: int, dst: int) -> Any:
    try:
        import librosa
    except ImportError:  # pragma: no cover - librosa is an IndexTTS dependency
        return resample_linear(audio, src, dst)
    import numpy as np

    if src == dst:
        return np.asarray(audio, dtype=np.float32)
    return np.asarray(librosa.resample(np.asarray(audio, dtype=np.float32), orig_sr=src, target_sr=dst),
                      dtype=np.float32)


def write_pcm16_atomic(path: str, wav: Any, rate: int, writer: Callable[..., Any] | None = None,
                       out_rate: int = OUT_RATE, resampler: Callable[[Any, int, int], Any] = resample) -> int:
    """Write a 24 kHz mono PCM_16 WAV through ``.<name>.tmp`` and a rename: a stopped job never leaves half a take.
    Returns the number of samples written."""
    if writer is None:
        import soundfile as sf

        writer = sf.write
    audio = resampler(to_mono_float(wav), rate, out_rate)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    writer(str(tmp), audio, out_rate, subtype="PCM_16", format="WAV")
    os.replace(tmp, out)
    return len(audio)


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def process_items(items: list[dict[str, Any]], *, infer: Callable[[dict[str, Any], dict[str, Any]], tuple[int, Any]],
                  seed_all: Callable[[int], None], write: Callable[[str, Any, int], Any]) -> list[dict[str, Any]]:
    """Run the items one by one; the model code comes in as callables so the loop is testable without it.

    ``infer(item, settings)`` returns ``(rate, wav)``; a failure is recorded on the item and the job goes on."""
    results: list[dict[str, Any]] = []
    for n, item in enumerate(items, 1):
        started = time.time()
        entry: dict[str, Any] = {"id": item.get("id"), "out_wav": item.get("out_wav"), "error": None,
                                 "mode": item.get("mode"), "emo_alpha": item.get("emo_alpha"),
                                 "seed": item.get("seed")}
        try:
            settings = item_settings(item)
            entry["emo_alpha"] = settings["emo_alpha"]
            if not Path(str(item["spk_audio_prompt"])).is_file():
                raise FileNotFoundError(f"speaker prompt {item['spk_audio_prompt']} not found")
            if settings["emo_audio_prompt"] and not Path(settings["emo_audio_prompt"]).is_file():
                raise FileNotFoundError(f"emotion prompt {settings['emo_audio_prompt']} not found")
            seed_all(int(item["seed"]))
            result = infer(item, settings)
            if not isinstance(result, tuple) or len(result) != 2:
                raise RuntimeError(f"IndexTTS returned no audio ({type(result).__name__})")
            rate, wav = result
            write(str(item["out_wav"]), wav, int(rate))
        except Exception as exc:  # noqa: BLE001 - recorded per item, never hidden
            entry["error"] = f"{type(exc).__name__}: {exc}"[:500]
        entry["seconds"] = round(time.time() - started, 1)
        results.append(entry)
        log.info("indextts exp: %d/%d %s (%.1f s)%s", n, len(items), entry["id"], entry["seconds"],
                 f" ERROR {entry['error']}" if entry["error"] else "")
    return results


def run(job: dict[str, Any], base: Path | None = None) -> dict[str, Any]:
    """Load ``IndexTTS2`` once and synthesize every item of the job."""
    job = absolute_paths(job, base or Path.cwd())
    repo = Path(job["indextts_repo"])
    model_dir = Path(job.get("model_dir") or repo / "checkpoints")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))  # -I drops the script folder and the working directory from sys.path
    os.chdir(repo)  # upstream sets HF_HUB_CACHE relative to the working directory at import

    import torch
    from indextts.infer_v2_5 import IndexTTS2

    qwen = needs_qwen_emo(job)
    started = time.time()
    tts = IndexTTS2(cfg_path=str(model_dir / "config.yaml"), model_dir=str(model_dir),
                    use_bf16=bool(job.get("use_bf16", True)), use_qwen_emo=qwen)
    load_seconds = round(time.time() - started, 1)
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    def infer(item: dict[str, Any], settings: dict[str, Any]) -> tuple[int, Any]:
        vector = settings["emo_vector"]
        if vector is not None and settings["normalize_emo_vec"]:
            vector = tts.normalize_emo_vec(list(vector), apply_bias=True)
        return tts.infer(spk_audio_prompt=str(item["spk_audio_prompt"]), text=str(item["text"]), output_path=None,
                         lang=settings["lang"], emo_audio_prompt=settings["emo_audio_prompt"],
                         emo_alpha=settings["emo_alpha"], emo_vector=vector, use_emo_text=settings["use_emo_text"],
                         emo_text=settings["emo_text"], use_random=settings["use_random"], verbose=False)

    items = process_items(job["items"], infer=infer, seed_all=seed_everything,
                          write=lambda path, wav, rate: write_pcm16_atomic(path, wav, rate))
    gib = 1024 ** 3
    return {"items": items, "use_qwen_emo": qwen, "load_seconds": load_seconds,
            "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / gib, 2) if cuda else None,
            "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / gib, 2) if cuda else None}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    job_path, out = Path(args[0]).resolve(), Path(args[1]).resolve()
    job = json.loads(job_path.read_text(encoding="utf-8"))
    results = run(job, base=Path.cwd())
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
