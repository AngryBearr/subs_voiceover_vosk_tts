"""Milestone 8, Wave 0H worker: EmoSteer-TTS activation steering inside ESpeech (runs in ``f5_env``).

    f5_env/bin/python -m research.w0h_steer_worker extract    job.json results.json
    f5_env/bin/python -m research.w0h_steer_worker search     job.json results.json
    f5_env/bin/python -m research.w0h_steer_worker synthesize job.json results.json

Research only (arXiv:2508.03543, Listing 1); ``voiceover.f5_worker`` is imported, never changed. The model is loaded
exactly as production loads it (``MODEL_CFG``, ``DirectF5Synthesizer``, the job's ``model`` / ``checkpoint``); every
take uses the production length rule (``fix_duration = ref seconds + duration + slack_s``, ``prefix`` before the
text, ``torch.manual_seed(seed)`` before the take).

Hooks: a forward pre-hook on ``model.transformer`` counts the ODE steps (the DiT is called ``nfe`` times per piece:
``step = calls % nfe``); forward pre-hooks on ``transformer_blocks[b]`` for ``b`` in ``blocks`` see the block input
``x`` of shape ``(2B, seq, dim)``: ``x[:B]`` is the conditional branch (reference audio kept), ``x[B:]`` the
unconditional one. Only the conditional branch and only its reference-audio tokens ``x[:B, :ref_len]`` are read
(``extract``) or changed (``steer``); ``ref_len = ref audio samples // hop_length`` as ``DirectF5Synthesizer._piece``
slices it. Steering adds ``alpha * v[block, step]`` to every reference token and rescales that slice back to its
own L2 norm (the generated tokens are never touched or rescaled).

Modes:

* ``extract``: for every pair (emotional and neutral clip of the same speaker, identically formatted) one probe take
  per side (fixed text, fixed seed); the conditional reference tokens at every hooked block and step are linearly
  resampled to ``tokens`` positions -> ``(blocks, nfe, tokens, dim)``; the mean paired difference per emotion is
  ``u_tokens``, its mean over the token axis ``v_mean``; both saved to ``<vectors_dir>/<emotion>_tokens.pt``.
* ``search`` / ``synthesize``: one take per item, optionally steered by ``steer = {path, field, token, alpha}``:
  ``field`` is ``u_tokens`` (with ``token``: one candidate token of Emotional Token Searching), ``v_mean`` or
  ``s_hat`` (``(blocks, nfe, dim)``). ``search`` is ``synthesize`` under another name (separate logs).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from utils.atomic_io import write_text_atomic

log = logging.getLogger("research.w0h_steer_worker")

MODES: tuple[str, ...] = ("extract", "search", "synthesize")
DEFAULT_BLOCKS: tuple[int, ...] = (1, 6, 11, 16, 21)
DEFAULT_TOKENS = 64
DEFAULT_NFE = 32
EXPECTED_DEPTH = 22
NORM_EPS = 1e-8


class Steerer:
    """The step counter and the block hooks (capture or steer the conditional reference tokens)."""

    def __init__(self, model: Any, blocks: tuple[int, ...], nfe: int, torch_module: Any) -> None:
        self.torch = torch_module
        self.blocks = tuple(int(b) for b in blocks)
        self.nfe = int(nfe)
        dit = model.transformer
        depth = len(dit.transformer_blocks)
        if max(self.blocks) >= depth:
            raise ValueError(f"blocks {self.blocks} do not fit a DiT of depth {depth}")
        self.depth = depth
        self.mode: str | None = None  # None | "capture" | "steer"
        self.ref_len = 0
        self.calls = 0
        self.alpha = 0.0
        self.vector: Any = None  # (blocks, nfe, dim) on the model device
        self.capture: Any = None  # (blocks, nfe, tokens, dim) float32
        self.tokens = DEFAULT_TOKENS
        self.stats: dict[str, Any] = {}
        self.handles = [dit.register_forward_pre_hook(self._on_dit)]
        for slot, block in enumerate(self.blocks):
            self.handles.append(dit.transformer_blocks[block].register_forward_pre_hook(self._block_hook(slot)))

    def reset(self, mode: str | None, ref_len: int) -> None:
        self.mode, self.ref_len, self.calls = mode, int(ref_len), 0
        self.stats = {"block_calls": 0, "skipped_steps": 0, "batch": None, "ratio_sum": 0.0, "ratio_n": 0}

    def _on_dit(self, _module: Any, _args: Any) -> None:
        self.calls += 1

    @property
    def step(self) -> int:
        return (self.calls - 1) % self.nfe  # a long line split into pieces runs nfe calls per piece

    def _block_hook(self, slot: int) -> Any:
        def hook(_module: Any, args: tuple[Any, ...]) -> Any:
            if self.mode is None or self.ref_len <= 0 or not args:
                return None
            x = args[0]
            if x.shape[0] % 2:
                raise RuntimeError(f"block input batch {x.shape[0]} is not cond + uncond packed (cfg_infer)")
            batch = x.shape[0] // 2
            self.stats["batch"] = batch
            self.stats["block_calls"] += 1
            step = self.step
            ref_len = min(self.ref_len, x.shape[1])
            if self.mode == "capture":
                ref = x[:batch, :ref_len, :].float().permute(0, 2, 1)  # (B, dim, ref_len)
                resampled = self.torch.nn.functional.interpolate(ref, size=self.tokens, mode="linear",
                                                                 align_corners=False)
                self.capture[slot, step] += resampled[0].permute(1, 0)  # (tokens, dim)
                return None
            if step >= self.vector.shape[1]:
                self.stats["skipped_steps"] += 1
                return None
            vec = self.vector[slot, step].to(x.dtype)
            xc = x.clone()
            r = xc[:batch, :ref_len, :]
            orig_norm = r.float().norm(p=2, dim=(1, 2), keepdim=True)
            r = r + self.alpha * vec.view(1, 1, -1)
            new_norm = r.float().norm(p=2, dim=(1, 2), keepdim=True)
            r = (r.float() * (orig_norm / (new_norm + NORM_EPS))).to(x.dtype)
            xc[:batch, :ref_len, :] = r
            token_norm = float(orig_norm.mean()) / max(ref_len, 1) ** 0.5  # RMS L2 norm of one reference token
            self.stats["ratio_sum"] += abs(self.alpha) * float(vec.float().norm()) / (token_norm + NORM_EPS)
            self.stats["ratio_n"] += 1
            return (xc, *args[1:])

        return hook

    def summary(self) -> dict[str, Any]:
        n = self.stats.get("ratio_n") or 0
        return {"dit_calls": self.calls, "block_calls": self.stats.get("block_calls"),
                "batch": self.stats.get("batch"), "skipped_steps": self.stats.get("skipped_steps"),
                "mean_shift_to_token_norm": (self.stats["ratio_sum"] / n) if n else None}

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


class Engine:
    """ESpeech loaded once (production loader), its direct synthesizer and the steering hooks."""

    def __init__(self, job: dict[str, Any]) -> None:
        import torch
        import torchaudio
        from f5_tts.infer import utils_infer
        from f5_tts.infer.utils_infer import load_model, load_vocoder
        from f5_tts.model import DiT
        from huggingface_hub import hf_hub_download

        from voiceover.f5_worker import MODEL_CFG, DirectF5Synthesizer

        started = time.time()
        self.torch, self.utils = torch, utils_infer
        device = str(job.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        utils_infer.device = device
        repo = job.get("model", "ESpeech/ESpeech-TTS-1_RL-V2")
        self.model = load_model(DiT, MODEL_CFG, hf_hub_download(repo, job.get("checkpoint", "espeech_tts_rlv2.pt")),
                                vocab_file=hf_hub_download(repo, "vocab.txt"), device=device)
        self.vocoder = load_vocoder(device=device)
        self.synth = DirectF5Synthesizer(self.model, self.vocoder, utils_infer, torch, torchaudio)
        self.nfe = int(job.get("nfe", DEFAULT_NFE))
        self.blocks = tuple(int(b) for b in job.get("blocks") or DEFAULT_BLOCKS)
        self.steerer = Steerer(self.model, self.blocks, self.nfe, torch)
        self.prefix, self.slack = str(job.get("prefix", "")), float(job.get("slack_s", 0.0))
        self.ref_seconds: dict[str, float] = {}
        self.vectors: dict[tuple[str, str], Any] = {}
        self.files: dict[str, dict[str, Any]] = {}  # loaded vector files (u_tokens is read once per job)
        param = next(self.model.parameters())
        self.info: dict[str, Any] = {"model": repo, "checkpoint": job.get("checkpoint", "espeech_tts_rlv2.pt"),
                                     "model_cfg": dict(MODEL_CFG), "depth": self.steerer.depth,
                                     "expected_depth": EXPECTED_DEPTH, "blocks": list(self.blocks), "nfe": self.nfe,
                                     "dtype": str(param.dtype), "device": str(param.device),
                                     "hop_length": int(utils_infer.hop_length),
                                     "target_sample_rate": int(utils_infer.target_sample_rate),
                                     "cfg_strength": float(utils_infer.cfg_strength),
                                     "torch": torch.__version__, "cuda": torch.cuda.is_available()}
        if self.steerer.depth != EXPECTED_DEPTH:
            log.warning("DiT depth %d, expected %d", self.steerer.depth, EXPECTED_DEPTH)
        self.info["load_s"] = round(time.time() - started, 1)

    def ref_len(self, ref_wav: str, ref_text: str) -> int:
        return int(self.synth.prepare(ref_wav, ref_text).audio.shape[-1] // self.utils.hop_length)

    def take(self, item: dict[str, Any], mode: str | None) -> tuple[np.ndarray, int, int]:
        """One take (production length rule) with the steerer in ``mode``; ``(wave, rate, ref_len)``."""
        ref, ref_text = str(item["ref_wav"]), str(item["ref_text"])
        if ref not in self.ref_seconds:
            self.ref_seconds[ref] = sf.info(ref).duration
        prefix = str(item.get("prefix", self.prefix))
        slack = float(item.get("slack_s", self.slack))
        ref_len = self.ref_len(ref, ref_text)
        self.steerer.reset(mode, ref_len)
        try:
            self.torch.manual_seed(int(item["seed"]))
            wave, rate = self.synth.synthesize(ref, ref_text, prefix + str(item["text"]), self.nfe,
                                               self.ref_seconds[ref] + float(item["duration"]) + slack)
        finally:
            self.steerer.mode = None
        return np.asarray(wave, dtype=np.float32), int(rate), ref_len

    def vector(self, steer: dict[str, Any]) -> Any:
        """The ``(blocks, nfe, dim)`` steering tensor of a ``steer`` spec, on the model device."""
        path, field = str(steer["path"]), str(steer.get("field", "s_hat"))
        token = steer.get("token")
        key = (path, field if token is None else f"{field}[{int(token)}]")
        if key in self.vectors:
            return self.vectors[key]
        if path not in self.files:
            self.files[path] = self.torch.load(path, map_location="cpu", weights_only=True)
        data = self.files[path]
        tensor = data[field]
        if token is not None:
            tensor = tensor[:, :, int(token), :]
        if tensor.ndim != 3:
            raise ValueError(f"{path}:{field} has shape {tuple(tensor.shape)}, expected (blocks, nfe, dim)")
        blocks = [int(b) for b in data.get("blocks") or self.blocks]
        if tuple(blocks) != self.blocks or tensor.shape[0] != len(self.blocks):
            raise ValueError(f"{path}: blocks {blocks} differ from the job's {list(self.blocks)}")
        param = next(self.model.parameters())
        self.vectors[key] = tensor.to(param.device, dtype=self.torch.float32).contiguous()
        return self.vectors[key]


def write_wav(path: Path, wave: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        sf.write(str(tmp), wave, rate, subtype="PCM_16", format="WAV")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def run_synthesize(job: dict[str, Any], engine: Engine) -> dict[str, Any]:
    out: list[dict[str, Any]] = []
    started = time.time()
    for n, item in enumerate(job["items"], 1):
        rec: dict[str, Any] = {"key": item["key"], "error": None}
        t0 = time.time()
        try:
            steer = item.get("steer")
            if steer:
                engine.steerer.vector = engine.vector(steer)
                engine.steerer.alpha = float(steer["alpha"])
            wave, rate, ref_len = engine.take(item, "steer" if steer else None)
            write_wav(Path(item["out_wav"]), wave, rate)
            rec.update(seconds=round(len(wave) / rate, 3), rate=rate, ref_len=ref_len,
                       hooks=engine.steerer.summary() if steer else None,
                       peak=round(float(np.max(np.abs(wave))), 4) if wave.size else 0.0)
        except Exception as exc:  # noqa: BLE001 - one bad item never stops the batch; it is recorded
            rec["error"] = f"{type(exc).__name__}: {exc}"[:500]
            rec["trace"] = traceback.format_exc()[-1500:]
            log.error("%s failed: %s", item["key"], rec["error"])
        rec["elapsed_s"] = round(time.time() - t0, 2)
        out.append(rec)
        if n % 25 == 0:
            log.info("%d/%d takes (%.0f s)", n, len(job["items"]), time.time() - started)
    return {"items": out, "total_s": round(time.time() - started, 1),
            "split_lines": engine.synth.split_lines}


def run_extract(job: dict[str, Any], engine: Engine) -> dict[str, Any]:
    torch = engine.torch
    tokens = int(job.get("tokens", DEFAULT_TOKENS))
    engine.steerer.tokens = tokens
    probe = job["probe"]
    dim = int(engine.info["model_cfg"]["dim"])
    device = next(engine.model.parameters()).device
    shape = (len(engine.blocks), engine.nfe, tokens, dim)
    sums: dict[str, Any] = {}
    counts: dict[str, int] = {}
    pair_ids: dict[str, list[str]] = {}
    pairs_out: list[dict[str, Any]] = []
    started = time.time()

    def capture(side: dict[str, Any]) -> tuple[Any, int]:
        engine.steerer.capture = torch.zeros(shape, dtype=torch.float32, device=device)
        item = {"ref_wav": side["wav"], "ref_text": side["text"], "text": probe["text"],
                "duration": probe["duration"], "seed": job.get("seed", 1001)}
        _, _, ref_len = engine.take(item, "capture")
        calls = engine.steerer.summary()
        if calls["dit_calls"] != engine.nfe:
            raise RuntimeError(f"probe ran {calls['dit_calls']} DiT calls, expected {engine.nfe} (split line?)")
        got, engine.steerer.capture = engine.steerer.capture, None
        return got, ref_len

    for pair in job["pairs"]:
        rec: dict[str, Any] = {"pair_id": pair["pair_id"], "emotion": pair["emotion"], "error": None}
        t0 = time.time()
        try:
            emo, emo_len = capture(pair["emo"])
            neu, neu_len = capture(pair["neu"])
            diff = emo - neu
            emotion = str(pair["emotion"])
            if emotion not in sums:
                sums[emotion] = torch.zeros(shape, dtype=torch.float32, device=device)
                counts[emotion] = 0
                pair_ids[emotion] = []
            sums[emotion] += diff
            counts[emotion] += 1
            pair_ids[emotion].append(str(pair["pair_id"]))
            per_block = diff.mean(dim=2)  # (blocks, nfe, dim)
            rec.update(ref_len_emo=emo_len, ref_len_neu=neu_len,
                       diff_mean_norm_by_block=[round(float(v), 4) for v in per_block.norm(dim=-1).mean(dim=1)],
                       neu_token_norm_by_block=[round(float(v), 4) for v in neu.norm(dim=-1).mean(dim=(1, 2))],
                       emo_token_norm_by_block=[round(float(v), 4) for v in emo.norm(dim=-1).mean(dim=(1, 2))])
            del emo, neu, diff
        except Exception as exc:  # noqa: BLE001 - recorded; the pair is left out of the mean
            rec["error"] = f"{type(exc).__name__}: {exc}"[:500]
            rec["trace"] = traceback.format_exc()[-1500:]
            log.error("pair %s failed: %s", pair["pair_id"], rec["error"])
        rec["elapsed_s"] = round(time.time() - t0, 2)
        pairs_out.append(rec)
    vectors: dict[str, Any] = {}
    vectors_dir = Path(job["vectors_dir"])
    vectors_dir.mkdir(parents=True, exist_ok=True)
    for emotion, total in sums.items():
        u_tokens = (total / counts[emotion]).cpu()
        v_mean = u_tokens.mean(dim=2)
        path = vectors_dir / f"{emotion}_tokens.pt"
        tmp = path.with_name(f".{path.name}.tmp")
        torch.save({"u_tokens": u_tokens, "v_mean": v_mean, "n_pairs": counts[emotion],
                    "pair_ids": pair_ids[emotion], "blocks": list(engine.blocks), "nfe_step": engine.nfe,
                    "tokens": tokens, "probe": dict(probe), "seed": int(job.get("seed", 1001))}, str(tmp))
        os.replace(tmp, path)
        vectors[emotion] = {"path": str(path), "n_pairs": counts[emotion], "shape": list(u_tokens.shape),
                            "v_mean_norm_by_block": [round(float(v), 4) for v in v_mean.norm(dim=-1).mean(dim=1)],
                            "u_token_norm_by_block": [round(float(v), 4)
                                                      for v in u_tokens.norm(dim=-1).mean(dim=(1, 2))]}
        log.info("%s: %d pairs -> %s", emotion, counts[emotion], path)
    return {"pairs": pairs_out, "vectors": vectors, "total_s": round(time.time() - started, 1)}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3 or args[0] not in MODES:
        print(f"usage: python -m research.w0h_steer_worker {{{'|'.join(MODES)}}} job.json results.json",
              file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    mode, job_path, results_path = args
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    engine = Engine(job)
    log.info("model loaded in %.1f s (depth %d, blocks %s)", engine.info["load_s"], engine.steerer.depth,
             list(engine.blocks))
    try:
        result = run_extract(job, engine) if mode == "extract" else run_synthesize(job, engine)
    finally:
        engine.steerer.close()
    torch = engine.torch
    if torch.cuda.is_available():
        engine.info["max_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    write_text_atomic(Path(results_path), json.dumps({"mode": mode, "info": engine.info, **result},
                                                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
