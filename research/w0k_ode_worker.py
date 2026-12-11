"""Milestone 8, Wave 0K worker: FlowEdit 2.0 and native F5 climax inpainting inside ESpeech (runs in ``f5_env``).

    f5_env/bin/python -m research.w0k_ode_worker job.json results.json

Research only. The model, the references, the sway grid, ``cache=False``, the noise and the decoding are Wave 0I's
(``research.w0i_flowedit_worker.Engine``, subclassed here, so ``model.eval()`` / ``vocoder.eval()`` and the hand-written
Euler loop proven by ``equiv_check`` are the same). Item modes:

* ``equiv_check`` / ``standard`` (with ``save_mel_pt`` or ``out_mel_pt``): Wave 0I's, unchanged (delegated).
* ``flowedit_v2``: FlowEdit from the saved source suffix ``x_src`` (``src_mel_pt``) between ``t_start`` and
  ``t_stop``: ``z += dt * mean_m(V_tar(z + z_s - x_src) - V_src(z_s))``, ``z_s = (1 - t) eps_m + t x_src``, averaged
  over ``n_avg`` noises on the first ``n_avg_steps`` steps (1 after); from ``t_stop`` on only the hero (target)
  branch integrates ``z`` (FlowEdit's ``n_min`` refinement), its prefix put on its straight path at the switch.
* ``espeech_inpaint``: F5's ``edit_mask`` layout on a finished take (``source_wav``): the condition is
  ``[ref mel | take mel]`` with the take zeroed on ``[a, b)`` only, the text the reference text + the line. One
  generated body ``x_gen`` (the take's length) is shared by the hero branch and, while ``w(t) > 0``, an emotion
  branch; inside the span (soft mask ``m``) the body velocity is ``v_h + m w(t) (v_e - v_h)``. At ``t = 1`` the
  take's mel is kept outside the span (``(1 - m) take + m x_gen``) and the whole mel is decoded once by Vocos.
  ``weight = 0`` is the matched control (hero-only re-inpaint + vocoder round trip).
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from research import w0i_flowedit_worker as w0i
from utils.atomic_io import write_text_atomic

log = logging.getLogger("research.w0k_ode_worker")

NEW_MODES: tuple[str, ...] = ("flowedit_v2", "espeech_inpaint")
MODES: tuple[str, ...] = (*w0i.MODES, *NEW_MODES)
PREFIX_SEED_OFFSET = 500_009
HERO_NOISE_OFFSET = 7_919


# --- pure helpers (CPU-testable) -------------------------------------------------------------------------------------
def nearest_index(grid: torch.Tensor, t: float) -> int:
    """``argmin |grid[k] - t|`` over the step starts (at most the second last index: one step at least)."""
    values = [float(v) for v in grid[:-1]]
    return int(min(range(len(values)), key=lambda k: (abs(values[k] - t), k)))


def soft_span_mask(total: int, a: int, b: int, feather: int) -> torch.Tensor:
    """``(total,)`` float32: 1 on ``[a, b)``, a raised-cosine ramp over the first / last ``feather`` frames of the
    span (inside it: the model was trained to infill only the masked frames), 0 outside."""
    m = torch.zeros(total, dtype=torch.float32)
    m[a:b] = 1.0
    f = max(0, min(int(feather), (b - a) // 2))
    for j in range(f):
        w = 0.5 - 0.5 * math.cos(math.pi * (j + 1) / (f + 1))
        m[a + j] = w
        m[b - 1 - j] = w
    return m


def decay_weight(t: float, weight: float, t_start: float, t_end: float) -> float:
    """``weight`` up to ``t_start``, linear down to 0 at ``t_end``, 0 after."""
    if weight <= 0 or t >= t_end:
        return 0.0
    if t <= t_start:
        return float(weight)
    return float(weight) * (t_end - t) / max(1e-9, t_end - t_start)


def span_to_frames(start_s: float, end_s: float, total: int, frame_rate: float) -> tuple[int, int]:
    """``[a, b)`` mel frames covering ``[start_s, end_s]`` (outward), kept inside ``[1, total - 1]``."""
    a = min(max(1, int(math.floor(start_s * frame_rate))), total - 2)
    b = min(max(a + 1, int(math.ceil(end_s * frame_rate))), total - 1)
    return a, b


# --- the engine ------------------------------------------------------------------------------------------------------
class OdeEngine(w0i.Engine):
    """Wave 0I's engine plus the two Wave 0K samplers."""

    def mel_of(self, wav: str) -> tuple[torch.Tensor, np.ndarray, float]:
        """``(mel (1, T, 100) model dtype, the 24 kHz mono samples, gain back)``: the take raised to ``target_rms``
        when quieter (as ``DirectF5Synthesizer.prepare`` treats a reference), the gain undoing it after decoding."""
        import torchaudio

        data, rate = sf.read(str(wav), dtype="float32", always_2d=True)
        audio = torch.from_numpy(np.ascontiguousarray(data.mean(axis=1)))[None]
        if rate != self.sr:
            audio = torchaudio.functional.resample(audio, rate, self.sr)
        samples = audio[0].numpy().copy()
        rms = float(torch.sqrt(torch.mean(audio ** 2)))
        target = float(self.utils.target_rms)
        gain = 1.0
        if 0 < rms < target:
            audio, gain = audio * target / rms, rms / target
        with torch.no_grad():
            mel = self.model.mel_spec(audio.to(self.dev)).permute(0, 2, 1).to(self.dtype)
        return mel, samples, gain

    def cond_branch(self, ref_wav: str, ref_text: str, item: dict[str, Any], body: torch.Tensor) -> w0i.Branch:
        """A branch whose condition is ``[ref mel | body]`` (``body`` (1, T, 100), zeros where generated)."""
        mel, lm, ral, rms = self.ref_mel(ref_wav, ref_text)
        ids = self.text_ids(ref_wav, ref_text, self.gen_text(item))
        if lm + body.shape[1] < ids.shape[-1] + 1:
            raise RuntimeError(f"{ref_wav}: Lm {lm} + body {body.shape[1]} < text {ids.shape[-1]} + 1")
        cond = torch.cat([mel, body.to(mel.dtype)], dim=1)
        return w0i.Branch(Path(ref_wav).name, mel, lm, ral, ids, rms, cond)

    def run_flowedit_v2(self, src: w0i.Branch, tar: w0i.Branch, x_src: torch.Tensor, seed: int, t_start: float,
                        t_stop: float, n_avg: int, n_avg_steps: int, cfg_src: float, cfg_tar: float
                        ) -> tuple[torch.Tensor, dict[str, Any]]:
        gen_len = x_src.shape[1]
        k0 = nearest_index(self.grid, t_start)
        z = x_src.clone()
        x_ref: torch.Tensor | None = None
        norms: list[float] = []
        fe_steps = hero_steps = evals = 0
        for k in range(k0, len(self.grid) - 1):
            tau, dt = self.grid[k], self.grid[k + 1] - self.grid[k]
            if float(tau) < t_stop:
                n = max(1, int(n_avg)) if (k - k0) < int(n_avg_steps) else 1
                acc = torch.zeros_like(z, dtype=torch.float32)
                for m in range(n):
                    base = int(seed) + k * 97 + m * 13
                    eps = self.gen_noise((1, gen_len, w0i.N_MELS), base)
                    # one prefix draw for both branches: same reference on both sides gives exactly zero
                    n_rs = self.gen_noise((1, src.lm, w0i.N_MELS), base + PREFIX_SEED_OFFSET)
                    n_rt = self.gen_noise((1, tar.lm, w0i.N_MELS), base + PREFIX_SEED_OFFSET)
                    z_s = (1 - tau) * eps + tau * x_src
                    z_t = z + z_s - x_src
                    with torch.no_grad():
                        v_s = self.velocity(src, torch.cat([(1 - tau) * n_rs + tau * src.mel, z_s], 1), tau, cfg_src)
                        v_t = self.velocity(tar, torch.cat([(1 - tau) * n_rt + tau * tar.mel, z_t], 1), tau, cfg_tar)
                    acc += (v_t[:, tar.lm:] - v_s[:, src.lm:]).float()
                    evals += 2
                delta = acc / n
                norms.append(round(float(delta.norm()), 3))
                z = z + (dt.float() * delta).to(z.dtype)
                fe_steps += 1
                continue
            if x_ref is None:  # enter hero ODE on the straight path at tau (both prefix and FlowEdit clean body)
                eps_ref = self.gen_noise((1, tar.lm, w0i.N_MELS), int(seed) + HERO_NOISE_OFFSET)
                eps_gen = self.gen_noise((1, gen_len, w0i.N_MELS), int(seed) + HERO_NOISE_OFFSET + 1)
                x_ref = (1 - tau) * eps_ref + tau * tar.mel
                z = (1 - tau) * eps_gen + tau * z
            with torch.no_grad():
                v = self.velocity(tar, torch.cat([x_ref, z], 1), tau, cfg_tar)
            x_ref = x_ref + dt * v[:, :tar.lm]
            z = z + dt * v[:, tar.lm:]
            hero_steps += 1
            evals += 1
        return z, {"k0": k0, "t0": round(float(self.grid[k0]), 4), "fe_steps": fe_steps, "hero_steps": hero_steps,
                   "dit_evals": evals, "delta_norms": norms}

    def run_inpaint(self, item: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        seed, cfg = int(item["seed"]), float(item.get("cfg", 2.0))
        weight = float(item.get("weight", 0.85))
        t0, t1 = float(item.get("t_decay_start", 0.55)), float(item.get("t_decay_end", 0.85))
        take, samples, gain = self.mel_of(str(item["source_wav"]))
        total = int(take.shape[1])
        a, b = span_to_frames(float(item["span_start_s"]), float(item["span_end_s"]), total, self.sr / self.hop)
        soft = soft_span_mask(total, a, b, int(item.get("feather_frames", 3))).to(self.dev)
        keep = torch.ones(total, device=self.dev, dtype=take.dtype)
        keep[a:b] = 0.0
        body = take * keep[None, :, None]
        hero = self.cond_branch(str(item["hero_ref_wav"]), str(item["hero_ref_text"]), item, body)
        emo = (self.cond_branch(str(item["emo_ref_wav"]), str(item["emo_ref_text"]), item, body)
               if weight > 0 else None)
        x_gen = self.gen_noise((1, total, w0i.N_MELS), seed)
        x_rh = self.gen_noise((1, hero.lm, w0i.N_MELS), seed + PREFIX_SEED_OFFSET)
        x_re = (self.gen_noise((1, emo.lm, w0i.N_MELS), seed + PREFIX_SEED_OFFSET) if emo is not None else None)
        m = soft[None, :, None]
        emo_steps = 0
        for k in range(len(self.grid) - 1):
            tau, dt = self.grid[k], self.grid[k + 1] - self.grid[k]
            with torch.no_grad():
                v_h = self.velocity(hero, torch.cat([x_rh, x_gen], 1), tau, cfg)
            v_gen = v_h[:, hero.lm:]
            w_t = decay_weight(float(tau), weight, t0, t1)
            if emo is not None and x_re is not None and w_t > 0:
                with torch.no_grad():
                    v_e = self.velocity(emo, torch.cat([x_re, x_gen], 1), tau, cfg)
                mix = v_gen.float() + m * w_t * (v_e[:, emo.lm:].float() - v_gen.float())
                v_gen = mix.to(v_h.dtype)
                x_re = x_re + dt * v_e[:, :emo.lm]
                emo_steps += 1
            x_rh = x_rh + dt * v_h[:, :hero.lm]
            x_gen = x_gen + dt * v_gen
        mel_out = (1.0 - m) * take.float() + m * x_gen.float()
        with torch.no_grad():
            wave = self.vocoder.decode(mel_out.permute(0, 2, 1)) * gain
            plain = self.vocoder.decode(take.float().permute(0, 2, 1)) * gain  # vocoder-only round trip
        out = fit_length(wave.squeeze().cpu().numpy().astype(np.float32), len(samples))
        trip = fit_length(plain.squeeze().cpu().numpy().astype(np.float32), len(samples))
        lo, hi = max(0, (a - 2) * self.hop), min(len(samples), (b + 2) * self.hop)
        outside = np.concatenate([np.arange(0, lo), np.arange(hi, len(samples))])
        info = {"frames_total": total, "span_frames": [a, b], "span_s": [round(a * self.hop / self.sr, 4),
                                                                         round(b * self.hop / self.sr, 4)],
                "weight": weight, "t_decay": [t0, t1], "emo_steps": emo_steps, "cfg": cfg,
                "gain_back": round(gain, 5), "source_samples": len(samples),
                "outside_max_abs_diff_vs_source": float(np.max(np.abs(out[outside] - samples[outside])))
                if outside.size else None,
                "vocoder_roundtrip_rms_diff": float(np.sqrt(np.mean((trip - samples) ** 2))) if samples.size else None}
        return out, info


def fit_length(wave: np.ndarray, n: int) -> np.ndarray:
    return wave[:n] if len(wave) >= n else np.concatenate([wave, np.zeros(n - len(wave), dtype=np.float32)])


# --- modes -----------------------------------------------------------------------------------------------------------
def do_item(engine: OdeEngine, item: dict[str, Any]) -> dict[str, Any]:
    mode = str(item["mode"])
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if mode not in NEW_MODES:
        if item.get("out_mel_pt") and not item.get("save_mel_pt"):
            item = {**item, "save_mel_pt": item["out_mel_pt"]}
        return w0i.do_item(engine, item)
    out_wav = Path(item["out_wav"])
    rec: dict[str, Any] = {}
    if mode == "flowedit_v2":
        gen_len = engine.gen_len(item)
        src = engine.branch(str(item["src_ref_wav"]), str(item["src_ref_text"]), item, gen_len)
        tar = engine.branch(str(item["tgt_ref_wav"]), str(item["tgt_ref_text"]), item, gen_len)
        x_src = w0i.load_mel(str(item["src_mel_pt"]), gen_len, engine.dev, engine.dtype)
        z, info = engine.run_flowedit_v2(
            src, tar, x_src, int(item["seed"]), float(item.get("t_start", 0.05)), float(item.get("t_stop", 0.85)),
            int(item.get("n_avg", 2)), int(item.get("n_avg_steps", 8)), float(item.get("cfg_src", 2.0)),
            float(item.get("cfg_tar", 2.0)))
        w0i.write_wav(out_wav, engine.decode(tar, z), engine.sr)
        rec.update(info, gen_len=gen_len)
    else:
        wave, info = engine.run_inpaint(item)
        w0i.write_wav(out_wav, wave, engine.sr)
        rec.update(info)
    data, rate = sf.read(str(out_wav), dtype="float32")
    rec.update(seconds=round(len(data) / rate, 3), rate=rate,
               peak=round(float(np.max(np.abs(data))), 4) if data.size else 0.0,
               finite=bool(np.all(np.isfinite(data))))
    return rec


def run(job: dict[str, Any], engine: OdeEngine) -> dict[str, Any]:
    out: list[dict[str, Any]] = []
    started = time.time()
    for n, item in enumerate(job["items"], 1):
        rec: dict[str, Any] = {"key": item["key"], "mode": item.get("mode"), "error": None}
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            rec.update(do_item(engine, item))
        except Exception as exc:  # noqa: BLE001 - one bad item never stops the batch; it is recorded
            rec["error"] = f"{type(exc).__name__}: {exc}"[:500]
            rec["trace"] = traceback.format_exc()[-1500:]
            log.error("%s failed: %s", item["key"], rec["error"])
        rec["elapsed_s"] = round(time.time() - t0, 2)
        rec["max_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None
        out.append(rec)
        log.info("%d/%d %s: %s (%.1f s)", n, len(job["items"]), item["key"], rec["error"] or "ok", rec["elapsed_s"])
    return {"items": out, "total_s": round(time.time() - started, 1)}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("usage: python -m research.w0k_ode_worker job.json results.json", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    engine = OdeEngine(job)
    log.info("model loaded in %.1f s (%s, %s)", engine.info["load_s"], engine.info["dtype"], engine.info["device"])
    result = run(job, engine)
    write_text_atomic(Path(args[1]), json.dumps({"info": engine.info, **result}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
