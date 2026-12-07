"""Experimental X-Voice job for Milestone 8 Wave 0B: per-item ``denoise_ref`` and guidance strengths.

    xvoice_env/bin/python -I research/xvoice_exp_worker.py job.json results.json

Runs inside ``xvoice_env`` and mirrors ``voiceover/xvoice_worker.py`` (X-Voice Stage 2 in drop-text mode, the speed
predictor sets the length); it imports nothing from this repository, because ``xvoice_env`` has none of ``subs_env``'s
packages. The production worker hard-codes ``denoise_ref=True`` and ``cfg_strength=2.5``; here every item sets them:

    {"xvoice_repo": "/abs/models/X-Voice",
     "items": [{"id", "ref_wav", "text", "out_wav", "seed", "denoise_ref": true, "cfg_strength": 2.5,
                "cfg_strength2": 4.0, "loudness_norm": true, "post_processing": true}, ...]}

The model, the speed predictor and Vocos are loaded once per job (Stage 2 weights only; the vocabulary file is the
one small Stage 1 file the production worker reads too). The results are
``[{"id", "out_wav", "error", "seconds", "denoise_ref", "cfg_strength", "cfg_strength2", "denoiser_available"}, ...]``;
each take is a 24 kHz mono float WAV, written whole or not at all.

Reference cache and ``denoise_ref``: ``preprocess_ref_audio_text`` only clips long silences and caches the *path* of
that clipped copy by the hash of the file; it never denoises. The denoiser runs later, inside
``infer_xvoice_droptext_process`` -> ``prepare_ref_audio_tensor``, which reads that path again on every call and
returns a new tensor. So one clipped copy per ``ref_wav`` is safe to share between ``denoise_ref=True`` and ``False``
items: nothing denoised is ever stored. ``ref_fingerprint`` checks this on every item (the clipped copy must not
change while the job runs) instead of trusting it. ``denoiser_available`` says whether DeepFilterNet is installed:
without it X-Voice skips the denoising with a warning only, and both settings would give the same audio.

Weights: XRXRX/X-Voice (CC-BY-NC: non-commercial use only).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("research.xvoice_exp_worker")

REPO_ID = "XRXRX/X-Voice"
LANG = "ru"
RATE = 24000
DEFAULTS: dict[str, Any] = {"denoise_ref": True, "cfg_strength": 2.5, "cfg_strength2": 4.0, "loudness_norm": True,
                            "post_processing": True}
REQUIRED = ("id", "ref_wav", "text", "out_wav", "seed")


def item_settings(item: dict[str, Any]) -> dict[str, Any]:
    """The per-item levers with the production defaults filled in: ``denoise_ref``, ``cfg_strength``,
    ``cfg_strength2``, ``loudness_norm``, ``post_processing``. A missing required field or a non-boolean /
    non-number lever is an error (a silently defaulted lever would spoil the ablation)."""
    missing = [key for key in REQUIRED if key not in item]
    if missing:
        raise ValueError(f"item without {', '.join(missing)}")
    out = {key: item.get(key, default) for key, default in DEFAULTS.items()}
    for key in ("denoise_ref", "loudness_norm", "post_processing"):
        if not isinstance(out[key], bool):
            raise ValueError(f"{key} must be true or false, got {out[key]!r}")
    for key in ("cfg_strength", "cfg_strength2"):
        if isinstance(out[key], bool) or not isinstance(out[key], (int, float)):
            raise ValueError(f"{key} must be a number, got {out[key]!r}")
        out[key] = float(out[key])
    return out


def ref_fingerprint(path: str) -> str:
    """Hash of a (clipped) reference file, to notice a reference changed under the job."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def write_wav_atomic(path: str, wav: Any, rate: int, writer: Callable[..., Any]) -> None:
    """Write through ``<name>.tmp`` and rename: a stopped job never leaves half a take."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    writer(str(tmp), wav, rate, subtype="FLOAT", format="WAV")
    os.replace(tmp, out)


def process_items(items: list[dict[str, Any]], *, preprocess: Callable[[str], str],
                  infer: Callable[[str, str, dict[str, Any]], tuple[Any, int]], seed_all: Callable[[int], None],
                  write: Callable[[str, Any, int], None], fingerprint: Callable[[str], str] = ref_fingerprint,
                  denoiser_available: Callable[[], bool | None] = lambda: None) -> list[dict[str, Any]]:
    """Run the items one by one; the model code comes in as callables so this loop is testable without it.

    ``preprocess(ref_wav)`` gives the clipped reference path (cached here per ``ref_wav``: it does not depend on any
    lever); ``infer(ref_path, text, settings)`` gets the item's own settings on every call and returns
    ``(wav, rate)``. The clipped reference is fingerprinted when first made and before every later use: a changed
    file (something wrote a denoised copy over it) fails the item instead of polluting the other setting."""
    refs: dict[str, tuple[str, str]] = {}  # ref_wav -> (clipped path, its fingerprint)
    results: list[dict[str, Any]] = []
    for n, item in enumerate(items, 1):
        started = time.time()
        entry: dict[str, Any] = {"id": item.get("id"), "out_wav": item.get("out_wav"), "error": None}
        try:
            settings = item_settings(item)
            entry.update(denoise_ref=settings["denoise_ref"], cfg_strength=settings["cfg_strength"],
                         cfg_strength2=settings["cfg_strength2"])
            ref_wav = str(item["ref_wav"])
            if ref_wav not in refs:
                clipped = preprocess(ref_wav)
                refs[ref_wav] = (clipped, fingerprint(clipped))
            clipped, digest = refs[ref_wav]
            if fingerprint(clipped) != digest:
                raise RuntimeError(f"the prepared reference {clipped} changed during the job")
            seed_all(int(item["seed"]))
            wav, rate = infer(clipped, str(item["text"]), settings)
            if rate != RATE:
                raise RuntimeError(f"unexpected sample rate {rate}")
            write(str(item["out_wav"]), wav, rate)
            entry["denoiser_available"] = denoiser_available()
        except Exception as exc:  # noqa: BLE001 - recorded per item, never hidden
            entry["error"] = f"{type(exc).__name__}: {exc}"[:500]
        entry["seconds"] = round(time.time() - started, 1)
        results.append(entry)
        log.info("xvoice exp: %d/%d %s (%.1f s)%s", n, len(items), entry["id"], entry["seconds"],
                 f" ERROR {entry['error']}" if entry["error"] else "")
    return results


def run(job: dict[str, Any]) -> list[dict[str, Any]]:
    import numpy as np
    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download
    from hydra.utils import get_class
    from importlib.resources import files
    from omegaconf import OmegaConf
    from x_voice.infer import utils_infer
    from x_voice.infer.utils_infer import (device, get_ipa_tokenizer_cache, infer_xvoice_droptext_process,
                                           load_model_sft, load_srp_model, load_vocoder, normalize_text_for_lang,
                                           preprocess_ref_audio_text)

    repo = Path(job["xvoice_repo"])
    ckpt = hf_hub_download(REPO_ID, "XVoice_Base_Stage2/model_70000.safetensors")
    srp_ckpt = hf_hub_download(REPO_ID, "SpeedPredictor/model_28000.safetensors")
    vocab = hf_hub_download(REPO_ID, "XVoice_Base_Stage1/vocab.txt")  # the vocabulary only, no Stage 1 weights
    cfg = OmegaConf.load(repo / "src/x_voice/configs/XVoice_Base_Stage2.yaml")
    model_cls = get_class(f"x_voice.model.{cfg.model.backbone}")
    model_arc = OmegaConf.to_container(cfg.model.arch, resolve=True)
    tokenizer = cfg.model.tokenizer
    vocoder = load_vocoder("vocos", is_local=False, device=device)
    model = load_model_sft(model_cls, model_arc, ckpt, mel_spec_type="vocos", vocab_file=vocab, device=device,
                           use_total_text=False, tokenizer=tokenizer,
                           tokenizer_path=cfg.model.get("tokenizer_path", None), dataset_name=cfg.datasets.name,
                           mel_spec_kwargs=OmegaConf.to_container(cfg.model.mel_spec, resolve=True))
    lang_to_id = getattr(model.transformer, "lang_to_id", {})
    ipa_getter = get_ipa_tokenizer_cache(tokenizer, bool(cfg.model.get("stress", True)))
    srp = load_srp_model(str(files("rate_pred").joinpath("configs/SpeedPredict_Multilingual.yaml")), srp_ckpt, device)
    norm_cache: dict[str, str] = {}

    def preprocess(ref_wav: str) -> str:
        return str(preprocess_ref_audio_text(ref_wav, "Drop-text mode ignores reference text.")[0])

    def infer(ref_path: str, raw_text: str, settings: dict[str, Any]) -> tuple[Any, int]:
        text = normalize_text_for_lang(raw_text, LANG, norm_cache)
        segments, rate, _ = infer_xvoice_droptext_process(
            ref_path, [text], [[(LANG, text)]], tokenizer, ipa_getter, model, vocoder, lang_to_id, srp,
            mel_spec_type_value="vocos", target_rms_value=0.1, cross_fade_duration_value=0.15, nfe_step_value=32,
            cfg_strength_value=settings["cfg_strength"], layered=True, cfg_strength2_value=settings["cfg_strength2"],
            cfg_schedule_value="square", cfg_decay_time_value=0.6, sway_sampling_coef_value=-1.0, local_speed=1.0,
            fix_duration_value=None, reverse=False, denoise_ref=settings["denoise_ref"],
            loudness_norm=settings["loudness_norm"], post_processing=settings["post_processing"], device_name=device)
        wav = np.concatenate(segments if isinstance(segments, list) else [segments]).astype(np.float32)
        return wav, int(rate)

    def seed_all(seed: int) -> None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def denoiser_available() -> bool | None:
        state = getattr(utils_infer, "_REF_WAV_DENOISER", None)
        if not isinstance(state, dict) or not state.get("initialized"):
            return None  # never asked for in this job so far
        return bool(state.get("available"))

    return process_items(job["items"], preprocess=preprocess, infer=infer, seed_all=seed_all,
                         write=lambda path, wav, rate: write_wav_atomic(path, wav, rate, sf.write),
                         denoiser_available=denoiser_available)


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
