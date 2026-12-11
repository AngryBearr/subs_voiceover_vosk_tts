"""Milestone 8, Wave 0I worker: zero-training ODE surgery inside ESpeech (runs in ``f5_env``).

    f5_env/bin/python -m research.w0i_flowedit_worker job.json results.json

Research only; ``voiceover.f5_worker`` is imported, never changed. The model is loaded as production loads it
(``MODEL_CFG``, ``load_model`` / ``load_vocoder`` on the job's ``device``, references prepared by
``DirectF5Synthesizer.prepare``), and the sampler below is F5's ``CFM.sample`` written out step by step so that the
velocity of several branches can be mixed inside one Euler step. Every item carries its own ``mode``:

* ``equiv_check``: one line through the native ``DirectF5Synthesizer._piece`` and through ``standard`` (same seed,
  same total length): ``max_abs_wav_diff`` / ``rms_diff`` prove the hand-written loop before anything else runs.
* ``standard``: F5's sampler (``nfe`` Euler steps, CFG, sway schedule); optionally saves the generated suffix mel
  ``(gen_len, 100)`` as an FP32 CPU ``.pt`` (``save_mel_pt``).
* ``flowedit``: calm-anchored FlowEdit from ``t_start``: the source suffix ``x_src`` (saved by ``standard`` with the
  energetic donor) is edited toward the hero branch by ``Z += dt * mean_a(V_tar(z_t) - V_src(z_s))``.
* ``contrastive_vel``: the hero ODE plus ``lam * sin^2(pi t) * (v_energetic - v_calm)`` of the same donor
  (conditional velocities), its L2 norm capped at ``cap_ratio * |v_hero|``.
* ``inverse_prosody``: the hero ODE where, for ``t_lo <= t <= t_hi``, the suffix velocity is nudged by the
  normalized gradient of a 4-curve loss (F0 harmonic comb, voicing, energy, spectral tilt) on the one-step data
  estimate ``x1_hat = x + (1 - t) v`` (no backprop through the DiT).
* ``sketch_polish``: the hero's envelope (DCT coefficients ``1:cep_k`` of the DTW-aligned hero take) pasted into the
  source suffix, then the hero ODE from ``t_start`` (SDEdit-style polish).
* ``ref_swap``: donor-energetic reference for ``t < t_swap``, hero reference after (control).

F5 details that the loop reproduces (``f5_tts/model/cfm.py``):

* the reference mel has ``samples // hop + 1`` frames (``center=True``): the prefix in the sequence is ``Lm`` frames,
  but production decodes from frame ``samples // hop = Lm - 1`` (one reference frame before the suffix);
* ``CFM.sample`` defaults to ``use_epss=True``, which for ``nfe=32`` (not in the EPSS table) is ``linspace(0, 1, 33)``;
  then the sway warp ``t + s (cos(pi/2 t) - 1 + t)`` with ``s = -1``; the grid is in the model dtype (fp16 on CUDA);
* the noise is one ``randn(N, 100)`` over the whole sequence (prefix and suffix) after ``torch.manual_seed(seed)``;
* the DiT caches the text embedding without keying it on the text (``dit.py`` ``get_input_embed``): every call here
  passes ``cache=False``.

Length: one shared suffix ``gen_len = round((duration + slack_s) * sr / hop)`` per line for every branch, raised to
``text_len - Lm + 1`` of every reference the line uses (``len_refs``), so that all branches of a line (and the saved
``x_src`` / ``x_m7``) have exactly the same suffix length. Gain: production's ``rms < target_rms`` restore with the
rms of the reference whose voice is decoded (the hero; the donor for ``standard`` on a donor reference).
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import soundfile as sf
import torch

from utils.atomic_io import write_text_atomic

log = logging.getLogger("research.w0i_flowedit_worker")

MODES: tuple[str, ...] = ("equiv_check", "standard", "flowedit", "contrastive_vel", "inverse_prosody",
                          "sketch_polish", "ref_swap")
DEFAULT_NFE = 32
N_MELS = 100
NORM_EPS = 1e-8

# --- inverse prosody (mel-bin harmonic comb) ---
COMB_BINS = 35  # low mel bins where harmonics of a speaking F0 are resolved (HTK, 100 bins up to 12 kHz)
COMB_LIFTER = 12  # DCT coefficients 0..11 (the vocal-tract envelope) removed before comparing with the comb
COMB_SIGMA_HZ = 0.12  # harmonic peak width as a fraction of F0 (Gaussian sigma)
COMB_HARMONICS_HZ = 1400.0  # harmonics drawn up to this frequency (covers bins 0..34)
UNVOICED_PENALTY = 0.25
TILT_HIGH = (45, 75)
TILT_LOW = (3, 30)
LOSS_WEIGHTS: dict[str, float] = {"energy": 1.0, "tilt": 1.0, "f0": 1.0}

# --- sketch ---
DTW_BAND = 0.25


# --- pure tensor helpers (no model; unit-tested on CPU) ---------------------------------------------------------------
def dct_matrix(n: int, device: Any = None, dtype: Any = torch.float32) -> torch.Tensor:
    """Orthonormal DCT-II matrix ``D`` (``coeffs = x @ D.T``, ``x = coeffs @ D``)."""
    k = torch.arange(n, dtype=torch.float64).unsqueeze(1)
    i = torch.arange(n, dtype=torch.float64).unsqueeze(0)
    mat = torch.cos(math.pi / n * (i + 0.5) * k) * math.sqrt(2.0 / n)
    mat[0] /= math.sqrt(2.0)
    return mat.to(device=device, dtype=dtype)


def cep_flatten(mel: torch.Tensor, lifter: int = COMB_LIFTER, dct: torch.Tensor | None = None) -> torch.Tensor:
    """Remove DCT coefficients ``0..lifter-1`` along the last (mel) axis: what is left is the fine structure
    (harmonic comb) without the spectral envelope (formants, level). Differentiable."""
    d = dct if dct is not None else dct_matrix(mel.shape[-1], mel.device, mel.dtype)
    coeffs = mel @ d.T
    mask = torch.ones(mel.shape[-1], device=mel.device, dtype=mel.dtype)
    mask[:lifter] = 0.0
    return (coeffs * mask) @ d


def mel_filterbank(n_fft: int = 1024, n_mels: int = N_MELS, sample_rate: int = 24_000) -> torch.Tensor:
    """Vocos' mel filterbank ``(n_fft // 2 + 1, n_mels)``: torchaudio ``MelSpectrogram`` defaults (HTK scale,
    0 Hz .. sr / 2, no norm), as ``f5_tts.model.modules.get_vocos_mel_spectrogram`` builds it."""
    import torchaudio

    return torchaudio.functional.melscale_fbanks(n_fft // 2 + 1, 0.0, sample_rate / 2.0, n_mels, sample_rate,
                                                 norm=None, mel_scale="htk")


def fill_unvoiced(f0: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    """F0 with the unvoiced frames linearly interpolated from the voiced ones (constant at the edges)."""
    f0 = np.asarray(f0, dtype=np.float64)
    ok = np.asarray(voiced, dtype=bool) & (f0 > 0)
    if not ok.any():
        return np.full_like(f0, 150.0)
    idx = np.arange(len(f0))
    return np.interp(idx, idx[ok], f0[ok])


def comb_templates(f0_hz: np.ndarray, voiced: np.ndarray, fb: torch.Tensor, sample_rate: int = 24_000,
                   n_fft: int = 1024, bins: int = COMB_BINS, lifter: int = COMB_LIFTER) -> torch.Tensor:
    """Per frame the cepstrum-flattened log-mel of an ideal harmonic comb at that frame's F0 (unvoiced frames use the
    interpolated F0): ``(frames, bins)``, each row unit-norm."""
    f0 = torch.tensor(fill_unvoiced(f0_hz, voiced), dtype=torch.float32)
    freqs = torch.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)  # (F,)
    n_h = int(math.ceil(COMB_HARMONICS_HZ / max(float(f0.min()), 40.0))) + 1
    h = torch.arange(1, n_h + 1, dtype=torch.float32)  # (H,)
    centers = f0[:, None] * h[None, :]  # (T, H)
    sigma = (COMB_SIGMA_HZ * f0)[:, None, None]
    spec = torch.exp(-0.5 * ((freqs[None, None, :] - centers[:, :, None]) / sigma) ** 2).sum(dim=1)  # (T, F)
    spec = spec * (freqs[None, :] <= COMB_HARMONICS_HZ * 1.5)
    mel = torch.log(torch.clamp(spec @ fb.to(torch.float32), min=1e-5))  # (T, n_mels)
    flat = cep_flatten(mel, lifter)[:, :bins]
    return flat / (flat.norm(dim=-1, keepdim=True) + NORM_EPS)


def prosody_loss(x1_hat: torch.Tensor, curves: dict[str, torch.Tensor], templates: torch.Tensor,
                 dct: torch.Tensor, weights: dict[str, float] | None = None) -> tuple[torch.Tensor, dict[str, float]]:
    """The 4-curve loss on a suffix data estimate ``x1_hat`` ``(1, T, 100)`` (float32): energy and tilt MSE (scaled
    by the target variance), the negative cosine with the F0 comb on voiced frames and a small penalty on comb
    likeness where the target is unvoiced."""
    w = {**LOSS_WEIGHTS, **(weights or {})}
    x = x1_hat[0]
    energy = x.mean(-1)
    tilt = x[:, TILT_HIGH[0]:TILT_HIGH[1]].mean(-1) - x[:, TILT_LOW[0]:TILT_LOW[1]].mean(-1)
    te, tt = curves["target_energy"], curves["target_tilt"]
    l_energy = ((energy - te) ** 2).mean() / (te.var() + 1e-3)
    l_tilt = ((tilt - tt) ** 2).mean() / (tt.var() + 1e-3)
    flat = cep_flatten(x, COMB_LIFTER, dct)[:, :templates.shape[1]]
    cos = (flat * templates).sum(-1) / (flat.norm(dim=-1) + NORM_EPS)
    voiced = curves["voiced_mask"] > 0.5
    zero = x.new_zeros(())
    l_f0 = -cos[voiced].mean() if voiced.any() else zero
    l_uv = torch.relu(cos[~voiced]).mean() * UNVOICED_PENALTY if (~voiced).any() else zero
    total = w["energy"] * l_energy + w["tilt"] * l_tilt + w["f0"] * (l_f0 + l_uv)
    parts = {k: float(v.detach()) for k, v in (("energy", l_energy), ("tilt", l_tilt), ("f0", l_f0), ("uv", l_uv))}
    return total, parts


def dtw_path(src: np.ndarray, ref: np.ndarray, band: float = DTW_BAND) -> list[tuple[int, int]]:
    """Monotonic DTW on cosine distance between frame features ``src`` ``(n, d)`` and ``ref`` ``(m, d)`` inside a
    Sakoe-Chiba band of ``band`` x the longer length (widened to cover the length difference)."""
    n, m = len(src), len(ref)
    a = src / (np.linalg.norm(src, axis=1, keepdims=True) + NORM_EPS)
    b = ref / (np.linalg.norm(ref, axis=1, keepdims=True) + NORM_EPS)
    cost = 1.0 - a @ b.T
    width = max(int(band * max(n, m)), abs(n - m) + 1)
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        center = int(round(i * m / n))
        lo, hi = max(1, center - width), min(m, center + width)
        row_prev, row = acc[i - 1], acc[i]
        for j in range(lo, hi + 1):
            best = min(row_prev[j - 1], row_prev[j], row[j - 1])
            row[j] = cost[i - 1, j - 1] + best
    path = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        steps = ((acc[i - 1, j - 1], i - 1, j - 1), (acc[i - 1, j], i - 1, j), (acc[i, j - 1], i, j - 1))
        _, i, j = min(steps, key=lambda s: s[0])
    path.reverse()
    return path


def sketch_mel(x_src: torch.Tensor, x_m7: torch.Tensor, cep_k: int = 14, band: float = DTW_BAND
               ) -> tuple[torch.Tensor, dict[str, Any]]:
    """The envelope swap: ``x_m7`` aligned to ``x_src`` by DTW on DCT coefficients ``1:cep_k``, then the source's
    coefficients ``1:cep_k`` replaced by the aligned hero's (coefficient 0 = frame level and ``cep_k:`` = fine
    structure stay the source's). ``(T, 100)`` in, ``(T, 100)`` out (float32, CPU)."""
    src = x_src.detach().to(torch.float32).cpu()
    hero = x_m7.detach().to(torch.float32).cpu()
    d = dct_matrix(src.shape[-1])
    c_src, c_hero = src @ d.T, hero @ d.T
    feat_src = c_src[:, 1:cep_k].numpy()
    feat_hero = c_hero[:, 1:cep_k].numpy()
    feat_src = feat_src - feat_src.mean(0, keepdims=True)
    feat_hero = feat_hero - feat_hero.mean(0, keepdims=True)
    path = dtw_path(feat_src, feat_hero, band)
    aligned = torch.zeros(len(src), c_hero.shape[1])
    counts = torch.zeros(len(src), 1)
    for i, j in path:
        aligned[i] += c_hero[j]
        counts[i] += 1
    aligned = aligned / counts.clamp(min=1)
    coeffs = c_src.clone()
    coeffs[:, 1:cep_k] = aligned[:, 1:cep_k]
    out = coeffs @ d
    info = {"path_len": len(path), "mean_abs_offset": round(float(np.mean([abs(i - j) for i, j in path])), 2)}
    return out, info


def sway_grid(nfe: int, sway: float | None, device: Any, dtype: Any) -> torch.Tensor:
    """F5's time grid (``CFM.sample`` with ``use_epss=True`` from ``t=0``, then the sway warp), in the model dtype."""
    from f5_tts.model.utils import get_epss_timesteps

    t = get_epss_timesteps(nfe, device=device, dtype=dtype)
    if sway is not None:
        t = t + sway * (torch.cos(torch.pi / 2 * t) - 1 + t)
    return t


def first_index(grid: torch.Tensor, t_start: float) -> int:
    """First grid index ``k`` with ``grid[k] >= t_start`` (at most the second last: one step at least)."""
    values = [float(v) for v in grid]
    for k, v in enumerate(values[:-1]):
        if v >= t_start:
            return k
    return len(values) - 2


def cap_norm(nudge: torch.Tensor, reference: torch.Tensor, ratio: float) -> tuple[torch.Tensor, bool]:
    """``nudge`` scaled down so its L2 norm is at most ``ratio * |reference|`` (``ratio <= 0``: unchanged)."""
    if ratio <= 0:
        return nudge, False
    limit = ratio * float(reference.float().norm())
    norm = float(nudge.float().norm())
    if norm > limit > 0:
        return nudge * (limit / norm), True
    return nudge, False


# --- the model ---------------------------------------------------------------------------------------------------------
@dataclass
class Branch:
    """One reference (prepared as production prepares it) and the line text: the conditioning of a DiT call."""

    key: str
    mel: torch.Tensor  # (1, Lm, 100), model dtype
    lm: int  # mel frames of the reference (samples // hop + 1)
    ref_audio_len: int  # samples // hop (production's slice point)
    text_ids: torch.Tensor  # (1, nt)
    rms: float
    cond: torch.Tensor | None = None  # (1, Lm + gen_len, 100)


class Engine:
    """ESpeech + Vocos loaded once (production loader), the references and the hand-written sampler."""

    def __init__(self, job: dict[str, Any]) -> None:
        import torchaudio
        from f5_tts.infer import utils_infer
        from f5_tts.infer.utils_infer import load_model, load_vocoder
        from f5_tts.model import DiT
        from huggingface_hub import hf_hub_download

        from voiceover.f5_worker import MODEL_CFG, DirectF5Synthesizer

        started = time.time()
        self.utils = utils_infer
        self.device = str(job.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        utils_infer.device = self.device
        repo = job.get("model", "ESpeech/ESpeech-TTS-1_RL-V2")
        ckpt = job.get("checkpoint", "espeech_tts_rlv2.pt")
        self.model = load_model(DiT, MODEL_CFG, hf_hub_download(repo, ckpt),
                                vocab_file=hf_hub_download(repo, "vocab.txt"), device=self.device)
        self.model.eval()
        self.vocoder = load_vocoder(device=self.device)
        if hasattr(self.vocoder, "eval"):
            self.vocoder.eval()
        self.synth = DirectF5Synthesizer(self.model, self.vocoder, utils_infer, torch, torchaudio)
        self.nfe = int(job.get("nfe", DEFAULT_NFE))
        self.cfg = float(job.get("cfg_strength", utils_infer.cfg_strength))
        self.sway = utils_infer.sway_sampling_coef if job.get("sway") is None else float(job["sway"])
        self.prefix, self.slack = str(job.get("prefix", "")), float(job.get("slack_s", 0.0))
        self.hop, self.sr = int(utils_infer.hop_length), int(utils_infer.target_sample_rate)
        param = next(self.model.parameters())
        self.dtype, self.dev = param.dtype, param.device
        self.grid = sway_grid(self.nfe, self.sway, self.dev, self.dtype)
        self.branches: dict[tuple[str, str, str], Branch] = {}
        self.mels: dict[tuple[str, str], tuple[torch.Tensor, int, int, float]] = {}
        self.dct = dct_matrix(N_MELS, self.dev, torch.float32)
        self.fb: torch.Tensor | None = None
        self.info: dict[str, Any] = {
            "model": repo, "checkpoint": ckpt, "model_cfg": dict(MODEL_CFG), "nfe": self.nfe, "cfg_strength": self.cfg,
            "sway_sampling_coef": self.sway, "use_epss": True, "grid": [round(float(v), 6) for v in self.grid],
            "dtype": str(self.dtype), "device": str(self.dev), "hop_length": self.hop, "target_sample_rate": self.sr,
            "target_rms": float(utils_infer.target_rms), "torch": torch.__version__,
            "cuda": torch.cuda.is_available()}
        self.info["load_s"] = round(time.time() - started, 1)

    # --- references and lengths ---
    def ref_mel(self, ref_wav: str, ref_text: str) -> tuple[torch.Tensor, int, int, float]:
        """``(mel (1, Lm, 100) in the model dtype, Lm, samples // hop, rms)`` of a reference prepared by
        ``DirectF5Synthesizer.prepare`` (mono, loudness raised to ``target_rms``, 24 kHz, on the device)."""
        key = (ref_wav, ref_text)
        if key not in self.mels:
            ref = self.synth.prepare(ref_wav, ref_text)
            with torch.no_grad():
                mel = self.model.mel_spec(ref.audio).permute(0, 2, 1).to(self.dtype)
            self.mels[key] = (mel, int(mel.shape[1]), int(ref.audio.shape[-1] // self.hop), float(ref.rms))
        return self.mels[key]

    def text_ids(self, ref_wav: str, ref_text: str, gen_text: str) -> torch.Tensor:
        from f5_tts.model.utils import list_str_to_idx

        ref = self.synth.prepare(ref_wav, ref_text)
        text = self.utils.convert_char_to_pinyin([ref.ref_text + gen_text])
        return list_str_to_idx(text, self.model.vocab_char_map).to(self.dev)

    def gen_text(self, item: dict[str, Any]) -> str:
        return str(item.get("prefix", self.prefix)) + str(item["text"])

    def gen_len(self, item: dict[str, Any]) -> int:
        """The line's shared suffix length: ``round((duration + slack) * sr / hop)``, raised so that every reference
        in ``len_refs`` gets ``Lm + gen_len >= text_len + 1`` (``CFM.sample``'s floor), i.e. no branch is clamped."""
        slack = float(item.get("slack_s", self.slack))
        n = max(1, int(round((float(item["duration"]) + slack) * self.sr / self.hop)))
        text = self.gen_text(item)
        for ref_wav, ref_text in item.get("len_refs") or []:
            _, lm, _, _ = self.ref_mel(str(ref_wav), str(ref_text))
            nt = int(self.text_ids(str(ref_wav), str(ref_text), text).shape[-1])
            n = max(n, nt + 1 - lm)
        return n

    def branch(self, ref_wav: str, ref_text: str, item: dict[str, Any], gen_len: int) -> Branch:
        mel, lm, ral, rms = self.ref_mel(ref_wav, ref_text)
        ids = self.text_ids(ref_wav, ref_text, self.gen_text(item))
        if lm + gen_len < ids.shape[-1] + 1:
            raise RuntimeError(f"{ref_wav}: Lm {lm} + gen_len {gen_len} < text {ids.shape[-1]} + 1 (add it to "
                               "len_refs)")
        cond = torch.nn.functional.pad(mel, (0, 0, 0, gen_len), value=0.0)
        return Branch(Path(ref_wav).name, mel, lm, ral, ids, rms, cond)

    # --- the DiT ---
    def velocity(self, br: Branch, x: torch.Tensor, t: torch.Tensor, cfg: float) -> torch.Tensor:
        """``CFM.sample``'s ``fn``: conditional velocity (``cfg < 1e-5``) or CFG ``pred + (pred - null) * cfg``;
        ``cache=False`` always (the DiT's text cache is not keyed on the text)."""
        tr = self.model.transformer
        if cfg < 1e-5:
            return tr(x=x, cond=br.cond, text=br.text_ids, time=t, mask=None, drop_audio_cond=False,
                      drop_text=False, cache=False)
        pred_cfg = tr(x=x, cond=br.cond, text=br.text_ids, time=t, mask=None, cfg_infer=True, cache=False)
        pred, null = torch.chunk(pred_cfg, 2, dim=0)
        return pred + (pred - null) * cfg

    def noise(self, n: int, seed: int) -> torch.Tensor:
        """F5's noise: ``torch.manual_seed(seed)`` then one ``randn(n, 100)`` on the device in the model dtype."""
        torch.manual_seed(int(seed))
        return torch.randn(n, N_MELS, device=self.dev, dtype=self.dtype).unsqueeze(0)

    def gen_noise(self, shape: Sequence[int], seed: int) -> torch.Tensor:
        """Extra noise from its own generator (leaves the global RNG alone)."""
        g = torch.Generator(device=self.dev)
        g.manual_seed(int(seed) % (2**63 - 1))
        return torch.randn(*shape, device=self.dev, dtype=self.dtype, generator=g)

    # --- decoding ---
    def decode(self, br: Branch, gen: torch.Tensor) -> np.ndarray:
        """Production's tail: ``[ref mel | suffix]`` cut at ``samples // hop`` (one reference frame kept, as
        ``DirectF5Synthesizer._piece`` slices it), Vocos, and the ``rms < target_rms`` gain restore."""
        full = torch.cat([br.mel, gen.to(br.mel.dtype)], dim=1).to(torch.float32)
        with torch.no_grad():
            wave = self.vocoder.decode(full[:, br.ref_audio_len:, :].permute(0, 2, 1))
        if br.rms < self.utils.target_rms:
            wave = wave * br.rms / self.utils.target_rms
        return wave.squeeze().cpu().numpy().astype(np.float32)

    # --- samplers ---
    def run_standard(self, br: Branch, gen_len: int, seed: int, cfg: float,
                     hook: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
                     start: tuple[int, torch.Tensor] | None = None) -> torch.Tensor:
        """F5's Euler loop on one branch; returns the suffix ``(1, gen_len, 100)``. ``hook(k, t, x_suffix, v_suffix)``
        may replace the suffix velocity; ``start = (k0, x_full)`` starts from step ``k0`` with that state."""
        n = br.lm + gen_len
        if start is None:
            k0, y = 0, self.noise(n, seed)
        else:
            k0, y = start
        for k in range(k0, len(self.grid) - 1):
            t, dt = self.grid[k], self.grid[k + 1] - self.grid[k]
            with torch.no_grad():
                v = self.velocity(br, y, t, cfg)
            if hook is not None:
                v = v.clone()
                v[:, br.lm:] = hook(k, t, y[:, br.lm:], v[:, br.lm:]).to(v.dtype)
            y = y + dt * v
        return y[:, br.lm:]

    def run_flowedit(self, src: Branch, tar: Branch, x_src: torch.Tensor, t_start: float, cfg_src: float,
                     cfg_tar: float, n_avg: int, seed: int) -> tuple[torch.Tensor, dict[str, Any]]:
        gen_len = x_src.shape[1]
        k0 = first_index(self.grid, t_start)
        z = x_src.clone()
        diffs = []
        for k in range(k0, len(self.grid) - 1):
            tau, dt = self.grid[k], self.grid[k + 1] - self.grid[k]
            acc = torch.zeros_like(z, dtype=torch.float32)
            for a in range(n_avg):
                base = int(seed) * 1_000_003 + k * 1_009 + a * 17
                n_g = self.gen_noise((1, gen_len, N_MELS), base)
                # one prefix draw for both branches (the first min(Lm) frames are the same noise): with the same
                # reference on both sides the difference is exactly zero
                n_rs = self.gen_noise((1, src.lm, N_MELS), base + 1)
                n_rt = self.gen_noise((1, tar.lm, N_MELS), base + 1)
                zs = (1 - tau) * n_g + tau * x_src
                zt = z + zs - x_src
                xs = torch.cat([(1 - tau) * n_rs + tau * src.mel, zs], dim=1)
                xt = torch.cat([(1 - tau) * n_rt + tau * tar.mel, zt], dim=1)
                with torch.no_grad():
                    vs = self.velocity(src, xs, tau, cfg_src)[:, src.lm:]
                    vt = self.velocity(tar, xt, tau, cfg_tar)[:, tar.lm:]
                acc += (vt - vs).float()
            delta = acc / n_avg
            diffs.append(round(float(delta.norm()), 3))
            z = z + (dt.float() * delta).to(z.dtype)
        return z, {"k0": k0, "t0": round(float(self.grid[k0]), 4), "steps": len(diffs), "delta_norms": diffs}

    def run_contrastive(self, hero: Branch, ener: Branch, calm: Branch, gen_len: int, seed: int, lam: float,
                        cap_ratio: float, cfg_hero: float) -> tuple[torch.Tensor, dict[str, Any]]:
        """Three branches on one suffix ``x_g``: the hero's noise is F5's native draw (prefix + suffix, so ``lam=0``
        is exactly ``standard``), the donors' prefixes get their own noise and their own prefix ODE."""
        y = self.noise(hero.lm + gen_len, seed)
        x_rh, x_g = y[:, :hero.lm], y[:, hero.lm:]
        # the two donor prefixes start from one draw, so v_e - v_c measures the clips, not their noise
        x_re = self.gen_noise((1, ener.lm, N_MELS), int(seed) * 7919 + 1)
        x_rc = self.gen_noise((1, calm.lm, N_MELS), int(seed) * 7919 + 1)
        capped, ratios = 0, []
        for k in range(len(self.grid) - 1):
            tau, dt = self.grid[k], self.grid[k + 1] - self.grid[k]
            with torch.no_grad():
                v_h = self.velocity(hero, torch.cat([x_rh, x_g], dim=1), tau, cfg_hero)
                v_e = self.velocity(ener, torch.cat([x_re, x_g], dim=1), tau, 0.0)
                v_c = self.velocity(calm, torch.cat([x_rc, x_g], dim=1), tau, 0.0)
            vh_s = v_h[:, hero.lm:]
            delta = v_e[:, ener.lm:].float() - v_c[:, calm.lm:].float()
            w_t = float(lam) * math.sin(math.pi * float(tau)) ** 2
            nudge, was_capped = cap_norm(w_t * delta, vh_s, cap_ratio)
            capped += int(was_capped)
            ratios.append(round(float(nudge.norm()) / (float(vh_s.float().norm()) + NORM_EPS), 4))
            step = (vh_s.float() + nudge).to(vh_s.dtype) if lam != 0 else vh_s
            x_g = x_g + dt * step
            x_rh = x_rh + dt * v_h[:, :hero.lm]
            x_re = x_re + dt * v_e[:, :ener.lm]
            x_rc = x_rc + dt * v_c[:, :calm.lm]
        return x_g, {"capped_steps": capped, "nudge_to_hero_ratio": ratios}

    def run_inverse(self, hero: Branch, gen_len: int, seed: int, curves: dict[str, torch.Tensor],
                    templates: torch.Tensor, rho: float, t_lo: float, t_hi: float, cfg: float,
                    weights: dict[str, float] | None) -> tuple[torch.Tensor, dict[str, Any]]:
        log_steps: list[dict[str, Any]] = []

        def hook(k: int, t: torch.Tensor, x_s: torch.Tensor, v_s: torch.Tensor) -> torch.Tensor:
            tau = float(t)
            if not t_lo <= tau <= t_hi:
                return v_s
            with torch.enable_grad():
                x1_hat = (x_s + (1 - t) * v_s).detach().float().clone().requires_grad_(True)
                loss, parts = prosody_loss(x1_hat, curves, templates, self.dct, weights)
                grad = torch.autograd.grad(loss, x1_hat)[0]
            g_norm = float(grad.norm())
            if not math.isfinite(g_norm) or g_norm == 0.0:
                log_steps.append({"k": k, "t": round(tau, 4), "skipped": True})
                return v_s
            v32 = v_s.float()
            new = v32 - float(rho) * float(v32.norm()) * grad / (g_norm + NORM_EPS)
            log_steps.append({"k": k, "t": round(tau, 4), "loss": round(float(loss), 4),
                              **{key: round(val, 4) for key, val in parts.items()}})
            return new.to(v_s.dtype)

        gen = self.run_standard(hero, gen_len, seed, cfg, hook=hook)
        return gen, {"guided_steps": len(log_steps), "steps": log_steps}

    def run_sketch(self, hero: Branch, sketch: torch.Tensor, gen_len: int, seed: int, t_start: float,
                   cfg: float) -> tuple[torch.Tensor, dict[str, Any]]:
        k0 = first_index(self.grid, t_start)
        tau0 = self.grid[k0]
        y = self.noise(hero.lm + gen_len, seed)
        x_r = (1 - tau0) * y[:, :hero.lm] + tau0 * hero.mel
        x_g = (1 - tau0) * y[:, hero.lm:] + tau0 * sketch.to(self.dev, self.dtype)
        gen = self.run_standard(hero, gen_len, seed, cfg, start=(k0, torch.cat([x_r, x_g], dim=1)))
        return gen, {"k0": k0, "t0": round(float(tau0), 4)}

    def run_swap(self, donor: Branch, hero: Branch, gen_len: int, seed: int, t_swap: float, cfg: float
                 ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Donor reference while ``t < t_swap``, the hero's after; the shared suffix starts from the hero's native
        noise; the hero prefix (not integrated while the donor drives) is put on its straight path
        ``(1 - t) n + t mel`` at the switch, the donor prefix gets its own noise and ODE."""
        y = self.noise(hero.lm + gen_len, seed)
        n_rh, x_g = y[:, :hero.lm], y[:, hero.lm:]
        x_rd = self.gen_noise((1, donor.lm, N_MELS), int(seed) * 7919 + 1)
        x_rh: torch.Tensor | None = None
        switched_at = None
        for k in range(len(self.grid) - 1):
            tau, dt = self.grid[k], self.grid[k + 1] - self.grid[k]
            if float(tau) < t_swap:
                with torch.no_grad():
                    v = self.velocity(donor, torch.cat([x_rd, x_g], dim=1), tau, cfg)
                x_rd = x_rd + dt * v[:, :donor.lm]
                x_g = x_g + dt * v[:, donor.lm:]
                continue
            if x_rh is None:
                x_rh = (1 - tau) * n_rh + tau * hero.mel
                switched_at = k
            with torch.no_grad():
                v = self.velocity(hero, torch.cat([x_rh, x_g], dim=1), tau, cfg)
            x_rh = x_rh + dt * v[:, :hero.lm]
            x_g = x_g + dt * v[:, hero.lm:]
        return x_g, {"switched_at_k": switched_at,
                     "t_switch": None if switched_at is None else round(float(self.grid[switched_at]), 4)}


# --- files -------------------------------------------------------------------------------------------------------------
def write_wav(path: Path, wave: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        sf.write(str(tmp), wave, rate, subtype="PCM_16", format="WAV")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_mel(path: Path, gen: torch.Tensor) -> None:
    """The suffix ``(gen_len, 100)`` as an FP32 CPU tensor, atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(gen[0].detach().to(torch.float32).cpu().contiguous(), str(tmp))
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_mel(path: str, gen_len: int, device: Any, dtype: Any) -> torch.Tensor:
    mel = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(mel.shape) != (gen_len, N_MELS):
        raise ValueError(f"{path}: shape {tuple(mel.shape)}, expected ({gen_len}, {N_MELS}) (gen_len differs?)")
    return mel.to(device=device, dtype=dtype).unsqueeze(0)


def load_curves(path: str, gen_len: int, device: Any) -> dict[str, torch.Tensor]:
    data = np.load(path)
    out = {}
    for key in ("target_f0_hz", "voiced_mask", "target_energy", "target_tilt"):
        arr = np.asarray(data[key], dtype=np.float32)
        if arr.shape != (gen_len,):
            raise ValueError(f"{path}:{key} has shape {arr.shape}, expected ({gen_len},)")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{path}:{key} has non-finite values")
        out[key] = torch.tensor(arr, device=device)
    return out


# --- modes -------------------------------------------------------------------------------------------------------------
def do_item(engine: Engine, item: dict[str, Any]) -> dict[str, Any]:
    mode = str(item["mode"])
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    seed = int(item["seed"])
    gen_len = engine.gen_len(item)
    rec: dict[str, Any] = {"gen_len": gen_len}
    out_wav = Path(item["out_wav"])

    def ref(prefix: str) -> Branch:
        return engine.branch(str(item[f"{prefix}_wav"]), str(item[f"{prefix}_text"]), item, gen_len)

    if mode in ("standard", "equiv_check"):
        br = ref("ref")
        cfg = float(item.get("cfg", engine.cfg))
        gen = engine.run_standard(br, gen_len, seed, cfg)
        wave = engine.decode(br, gen)
        rec.update(ref_lm=br.lm, cfg=cfg)
        if item.get("save_mel_pt"):
            save_mel(Path(item["save_mel_pt"]), gen)
            rec["mel_pt"] = str(item["save_mel_pt"])
        if mode == "equiv_check":
            fix = (br.lm + gen_len + 0.5) * engine.hop / engine.sr  # int(fix * sr / hop) == Lm + gen_len
            ref_p = engine.synth.prepare(str(item["ref_wav"]), str(item["ref_text"]))
            torch.manual_seed(seed)
            native = engine.synth._piece(ref_p, engine.gen_text(item), engine.nfe, fix, cfg)
            native = np.asarray(native, dtype=np.float32)
            n = min(len(native), len(wave))
            pieces = engine.utils.chunk_text(engine.gen_text(item), max_chars=ref_p.max_chars)
            rec.update(native_samples=len(native), custom_samples=len(wave),
                       max_abs_wav_diff=float(np.max(np.abs(native[:n] - wave[:n]))) if n else None,
                       rms_native=float(np.sqrt(np.mean(native ** 2))), rms_custom=float(np.sqrt(np.mean(wave ** 2))),
                       production_pieces=len(pieces))
            rec["rms_diff"] = abs(rec["rms_native"] - rec["rms_custom"])
            if item.get("native_wav"):
                write_wav(Path(item["native_wav"]), native, engine.sr)
        write_wav(out_wav, wave, engine.sr)
    elif mode == "flowedit":
        src, tar = ref("src_ref"), ref("tar_ref")
        x_src = load_mel(str(item["src_mel_pt"]), gen_len, engine.dev, engine.dtype)
        gen, info = engine.run_flowedit(src, tar, x_src, float(item["t_start"]), float(item.get("cfg_src", 1.0)),
                                        float(item.get("cfg_tar", 2.0)), int(item.get("n_avg", 1)), seed)
        write_wav(out_wav, engine.decode(tar, gen), engine.sr)
        rec.update(info)
    elif mode == "contrastive_vel":
        hero, ener, calm = ref("hero_ref"), ref("donor_ener"), ref("donor_calm")
        gen, info = engine.run_contrastive(hero, ener, calm, gen_len, seed, float(item["lam"]),
                                           float(item.get("cap_ratio", 0.25)), float(item.get("cfg_hero", 2.0)))
        write_wav(out_wav, engine.decode(hero, gen), engine.sr)
        rec.update(info)
    elif mode == "inverse_prosody":
        hero = ref("hero_ref")
        curves = load_curves(str(item["target_curves_npz"]), gen_len, engine.dev)
        if engine.fb is None:
            engine.fb = mel_filterbank(sample_rate=engine.sr)
        templates = comb_templates(curves["target_f0_hz"].cpu().numpy(), curves["voiced_mask"].cpu().numpy() > 0.5,
                                   engine.fb, engine.sr).to(engine.dev)
        gen, info = engine.run_inverse(hero, gen_len, seed, curves, templates, float(item["rho"]),
                                       float(item.get("t_lo", 0.05)), float(item.get("t_hi", 0.70)),
                                       float(item.get("cfg", engine.cfg)), item.get("loss_weights"))
        write_wav(out_wav, engine.decode(hero, gen), engine.sr)
        rec.update(info)
    elif mode == "sketch_polish":
        hero = ref("hero_ref")
        x_src = load_mel(str(item["src_mel_pt"]), gen_len, "cpu", torch.float32)[0]
        x_m7 = load_mel(str(item["m7_mel_pt"]), gen_len, "cpu", torch.float32)[0]
        sketch, sk_info = sketch_mel(x_src, x_m7, int(item.get("cep_k", 14)))
        if not torch.isfinite(sketch).all():
            raise RuntimeError("the sketch mel has non-finite values")
        gen, info = engine.run_sketch(hero, sketch.unsqueeze(0), gen_len, seed, float(item["t_start"]),
                                      float(item.get("cfg_tar", 2.0)))
        write_wav(out_wav, engine.decode(hero, gen), engine.sr)
        rec.update(info, sketch=sk_info)
    elif mode == "ref_swap":
        donor, hero = ref("donor_ener"), ref("hero_ref")
        gen, info = engine.run_swap(donor, hero, gen_len, seed, float(item.get("t_swap", 0.30)),
                                    float(item.get("cfg", engine.cfg)))
        write_wav(out_wav, engine.decode(hero, gen), engine.sr)
        rec.update(info)
    if not out_wav.is_file():
        raise RuntimeError("no WAV written")
    data, rate = sf.read(str(out_wav), dtype="float32")
    rec.update(seconds=round(len(data) / rate, 3), rate=rate,
               peak=round(float(np.max(np.abs(data))), 4) if data.size else 0.0,
               finite=bool(np.all(np.isfinite(data))))
    return rec


def run(job: dict[str, Any], engine: Engine) -> dict[str, Any]:
    out: list[dict[str, Any]] = []
    started = time.time()
    for n, item in enumerate(job["items"], 1):
        rec: dict[str, Any] = {"key": item["key"], "mode": item.get("mode"), "error": None}
        t0 = time.time()
        try:
            rec.update(do_item(engine, item))
        except Exception as exc:  # noqa: BLE001 - one bad item never stops the batch; it is recorded
            rec["error"] = f"{type(exc).__name__}: {exc}"[:500]
            rec["trace"] = traceback.format_exc()[-1500:]
            log.error("%s failed: %s", item["key"], rec["error"])
        rec["elapsed_s"] = round(time.time() - t0, 2)
        out.append(rec)
        if n % 10 == 0:
            log.info("%d/%d items (%.0f s)", n, len(job["items"]), time.time() - started)
    return {"items": out, "total_s": round(time.time() - started, 1)}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("usage: python -m research.w0i_flowedit_worker job.json results.json", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    job_path, results_path = args
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    engine = Engine(job)
    log.info("model loaded in %.1f s (%s, %s)", engine.info["load_s"], engine.info["dtype"], engine.info["device"])
    result = run(job, engine)
    if torch.cuda.is_available():
        engine.info["max_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    write_text_atomic(Path(results_path), json.dumps({"info": engine.info, **result}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
