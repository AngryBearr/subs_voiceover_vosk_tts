"""Experimental Fish Audio S2-Pro job for Milestone 8 Wave 0C: clone a Russian reference and say tagged lines.

    models/fish-speech/.venv/bin/python -I research/fish_exp_worker.py job.json results.json

Runs inside the Fish Speech environment and imports nothing from this repository (that environment has none of
``subs_env``'s packages); ``job["fish_repo"]`` is put on ``sys.path`` inside ``run``. The job:

    {"fish_repo": "/abs/models/fish-speech", "checkpoint_dir": "/abs/models/fish-speech/checkpoints/s2-pro",
     "device": "cuda", "precision": "bfloat16", "codec_precision": "float32", "max_seq_len": 8192,
     "items": [{"id", "ref_wav", "ref_text", "text": "[angry] ...", "out_wav", "seed", "temperature": 0.7,
                "top_p": 0.8, "top_k": 30, "repetition_penalty": 1.1, "max_new_tokens": 1024,
                "speaker_tag": false}, ...]}

The results: ``{"items": [{"id", "out_wav", "sample_rate", "seconds", "error", "elapsed_s", "frames",
"truncated"}, ...], "vram": {"max_memory_allocated", "max_memory_reserved"}, "sample_rate", "load_s", "max_seq_len"}``.
Each take is a mono ``PCM_16`` WAV at the codec's own rate (44.1 kHz), written whole or not at all; the caller
resamples it. A bad item gets an ``error`` and the job goes on.

How this follows upstream (``models/fish-speech`` at 0f8a12e):

- One process, one load, no queue thread: the calls of ``fish_speech/models/text2semantic/inference.py:main`` in
  the same order (``DualARTransformer.from_pretrained`` -> ``setup_caches`` -> ``load_codec_model`` -> reference
  codes -> ``generate_long`` -> ``decode_to_audio``). ``torch.compile`` is never used.
- ``max_seq_len`` goes to ``from_pretrained(max_length=...)``, the upstream way to shorten the context (never above
  the checkpoint's own). The KV cache and the causal mask are allocated for the whole context, so the full context
  of the checkpoint costs gigabytes a short line never uses; ``generate_long`` needs the prompt to be at most
  ``max_seq_len - 2048`` tokens. 0 or null keeps the checkpoint's context.
- The reference is given as upstream gives it: its transcript tagged ``<|speaker:0|>`` (``generate_long`` adds the
  tag itself) and its codes in the system message. The text is sent as it is, as the API server does;
  ``speaker_tag: true`` prefixes ``<|speaker:0|>`` to it (the form of the upstream CLI default text).
- Emotion tags are inline and have no closing tag: ``[angry] text`` (README: ``[whisper]``, ``[angry]``,
  ``[excited]``, ``[pause]``, ``[laughing]``).
- ``repetition_penalty`` is accepted and recorded, but S2-Pro ignores it (repetition-aware sampling instead).
- The codec is loaded in float32 by default (``codec_precision``): the reference is encoded and the take decoded
  without the bfloat16 rounding; it is small next to the 4B language model.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("research.fish_exp_worker")

REQUIRED = ("id", "ref_wav", "ref_text", "text", "out_wav", "seed")
# upstream fish_speech/models/text2semantic/sampling.py (the official SDK defaults)
DEFAULTS: dict[str, Any] = {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "repetition_penalty": 1.2,
                            "max_new_tokens": 1024, "speaker_tag": False}
PRECISIONS = ("bfloat16", "float16", "float32")
SPEAKER_TAG = "<|speaker:0|>"
_SPEAKER_TAG = re.compile(r"<\|speaker:\d+\|>")


def _number(item: dict[str, Any], key: str) -> float:
    value = item.get(key, DEFAULTS[key])
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number, got {value!r}")
    return float(value)


def item_settings(item: dict[str, Any]) -> dict[str, Any]:
    """The sampling settings of an item with the upstream defaults filled in. A missing required field, an empty
    text or reference text, or a setting outside what ``generate_long`` accepts is an error."""
    missing = [key for key in REQUIRED if key not in item]
    if missing:
        raise ValueError(f"item without {', '.join(missing)}")
    for key in ("text", "ref_text", "ref_wav", "out_wav"):
        if not isinstance(item[key], str) or not item[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    if isinstance(item["seed"], bool) or not isinstance(item["seed"], int):
        raise ValueError(f"seed must be an integer, got {item['seed']!r}")
    temperature, top_p = _number(item, "temperature"), _number(item, "top_p")
    if not 0.0 < temperature < 2.0:
        raise ValueError(f"temperature must be in (0, 2), got {temperature}")
    if not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    top_k, max_new_tokens = _number(item, "top_k"), _number(item, "max_new_tokens")
    if top_k != int(top_k) or top_k < 1:
        raise ValueError(f"top_k must be an integer of at least 1, got {top_k}")
    if max_new_tokens != int(max_new_tokens):
        raise ValueError(f"max_new_tokens must be an integer, got {max_new_tokens}")
    speaker_tag = item.get("speaker_tag", DEFAULTS["speaker_tag"])
    if not isinstance(speaker_tag, bool):
        raise ValueError(f"speaker_tag must be true or false, got {speaker_tag!r}")
    return {"temperature": temperature, "top_p": top_p, "top_k": int(top_k), "max_new_tokens": int(max_new_tokens),
            "repetition_penalty": _number(item, "repetition_penalty"), "speaker_tag": speaker_tag}


def model_text(text: str, speaker_tag: bool) -> str:
    """The text as the model gets it: unchanged, or with ``<|speaker:0|>`` in front when asked for and the text has
    no speaker tag of its own."""
    text = text.strip()
    return f"{SPEAKER_TAG}{text}" if speaker_tag and not _SPEAKER_TAG.search(text) else text


def write_wav_atomic(path: str, wav: Any, rate: int, writer: Callable[..., Any]) -> None:
    """Write a ``PCM_16`` WAV through ``.<name>.tmp`` and rename: a stopped job never leaves half a take."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    writer(str(tmp), wav, rate, subtype="PCM_16", format="WAV")
    os.replace(tmp, out)


def process_items(items: list[dict[str, Any]], *, encode_ref: Callable[[str], Any],
                  generate: Callable[[Any, str, str, dict[str, Any]], tuple[Any, int, int]],
                  seed_all: Callable[[int], None], write: Callable[[str, Any, int], None],
                  cleanup: Callable[[], None] = lambda: None) -> list[dict[str, Any]]:
    """Run the items one by one; the model code comes in as callables so this loop is testable without it.

    ``encode_ref(ref_wav)`` gives the reference codes (kept here per ``ref_wav``: every take of a character clones
    the same clip); ``generate(codes, ref_text, text, settings)`` returns ``(mono float audio, rate, frames)``.
    ``cleanup`` runs after every item, failed or not (frees the cached video memory). A take that used all of
    ``max_new_tokens`` is marked ``truncated``: the model did not finish the line."""
    refs: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    for n, item in enumerate(items, 1):
        started = time.time()
        entry: dict[str, Any] = {"id": item.get("id"), "out_wav": item.get("out_wav"), "sample_rate": None,
                                 "seconds": None, "error": None}
        try:
            settings = item_settings(item)
            ref_wav = str(item["ref_wav"])
            if ref_wav not in refs:
                refs[ref_wav] = encode_ref(ref_wav)
            seed_all(int(item["seed"]))
            text = model_text(str(item["text"]), settings["speaker_tag"])
            wav, rate, frames = generate(refs[ref_wav], str(item["ref_text"]).strip(), text, settings)
            if len(wav) == 0:
                raise RuntimeError("no audio generated")
            write(str(item["out_wav"]), wav, int(rate))
            entry.update(sample_rate=int(rate), seconds=round(len(wav) / rate, 3), frames=int(frames),
                         truncated=bool(0 < settings["max_new_tokens"] <= frames))
        except Exception as exc:  # noqa: BLE001 - recorded per item, never hidden
            entry["error"] = f"{type(exc).__name__}: {exc}"[:500]
        finally:
            cleanup()
        entry["elapsed_s"] = round(time.time() - started, 2)
        results.append(entry)
        log.info("fish exp: %d/%d %s (%.1f s)%s", n, len(items), entry["id"], entry["elapsed_s"],
                 f" ERROR {entry['error']}" if entry["error"] else "")
    return results


def context_length(own: int, wanted: Any) -> int:
    """The context to load the model with: ``wanted`` when it is a positive number below the checkpoint's own."""
    if isinstance(wanted, bool) or not isinstance(wanted, int) or wanted <= 0:
        return own
    return min(own, wanted)


def run(job: dict[str, Any]) -> dict[str, Any]:
    repo = str(Path(job["fish_repo"]).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)

    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from fish_speech.models.text2semantic.inference import (decode_one_token_ar, decode_to_audio, generate_long,
                                                            load_codec_model, resolve_codec_path)
    from fish_speech.models.text2semantic.llama import BaseModelArgs, DualARTransformer
    from fish_speech.utils import set_seed

    for key in ("precision", "codec_precision"):
        if job.get(key, PRECISIONS[0]) not in PRECISIONS:
            raise ValueError(f"{key} must be one of {', '.join(PRECISIONS)}")
    precision = getattr(torch, job.get("precision", "bfloat16"))
    codec_precision = getattr(torch, job.get("codec_precision", "float32"))
    device = str(job.get("device", "cuda"))
    checkpoint = Path(job["checkpoint_dir"])
    cuda = device.startswith("cuda") and torch.cuda.is_available()

    started = time.time()
    own_length = int(BaseModelArgs.from_pretrained(str(checkpoint)).max_seq_len)
    max_seq_len = context_length(own_length, job.get("max_seq_len"))
    # fish_speech.models.text2semantic.inference.init_model for S2-Pro, plus the upstream context override
    model = DualARTransformer.from_pretrained(str(checkpoint), load_weights=True,
                                              max_length=max_seq_len if max_seq_len != own_length else None)
    if not isinstance(model, DualARTransformer):
        raise ValueError(f"{checkpoint} is not an S2-Pro (dual_ar) checkpoint")
    model = model.to(device=device, dtype=precision).eval()
    model._cache_setup_done = False
    with torch.device(device):
        model.setup_caches(max_batch_size=1, max_seq_len=model.config.max_seq_len,
                           dtype=next(model.parameters()).dtype)
    codec = load_codec_model(resolve_codec_path(checkpoint, job.get("codec_path")), device, codec_precision)
    rate = int(codec.sample_rate)
    load_s = round(time.time() - started, 1)
    log.info("fish exp: S2-Pro loaded in %.1f s (context %d of %d, %s; codec %s, %d Hz)", load_s, max_seq_len,
             own_length, job.get("precision", "bfloat16"), job.get("codec_precision", "float32"), rate)
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    @torch.inference_mode()
    def encode_ref(ref_wav: str) -> Any:
        # fish_speech.models.text2semantic.inference.encode_audio, read with soundfile
        data, source_rate = sf.read(ref_wav, dtype="float32", always_2d=True)
        wav = torch.from_numpy(np.ascontiguousarray(data.mean(axis=1))).to(device)
        wav = torchaudio.functional.resample(wav, source_rate, rate)
        audios = wav[None, None].to(dtype=next(codec.parameters()).dtype)
        lengths = torch.tensor([wav.shape[-1]], device=device, dtype=torch.long)
        indices, feature_lengths = codec.encode(audios, lengths)
        return indices[0, :, : feature_lengths[0]].cpu()

    @torch.inference_mode()
    def generate(codes: Any, ref_text: str, text: str, settings: dict[str, Any]) -> tuple[Any, int, int]:
        pieces = []
        for response in generate_long(model=model, device=device, decode_one_token=decode_one_token_ar, text=text,
                                      num_samples=1, max_new_tokens=settings["max_new_tokens"],
                                      top_p=settings["top_p"], top_k=settings["top_k"],
                                      repetition_penalty=settings["repetition_penalty"],
                                      temperature=settings["temperature"], compile=False, prompt_text=[ref_text],
                                      prompt_tokens=[codes]):
            if response.action == "sample" and response.codes is not None:
                pieces.append(response.codes)
        if not pieces:
            raise RuntimeError("the model produced no audio frames")
        merged = torch.cat(pieces, dim=1)
        audio = decode_to_audio(merged.to(device), codec)
        return np.clip(audio.float().cpu().numpy(), -1.0, 1.0), rate, int(merged.shape[1])

    def cleanup() -> None:
        if cuda:
            torch.cuda.empty_cache()

    items = process_items(job["items"], encode_ref=encode_ref, generate=generate, seed_all=set_seed,
                          write=lambda path, wav, wav_rate: write_wav_atomic(path, wav, wav_rate, sf.write),
                          cleanup=cleanup)
    vram = {"max_memory_allocated": int(torch.cuda.max_memory_allocated()) if cuda else None,
            "max_memory_reserved": int(torch.cuda.max_memory_reserved()) if cuda else None}
    return {"items": items, "vram": vram, "sample_rate": rate, "load_s": load_s, "max_seq_len": max_seq_len,
            "precision": job.get("precision", "bfloat16"), "codec_precision": job.get("codec_precision", "float32")}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    results = run(job)
    out = Path(args[1])
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
