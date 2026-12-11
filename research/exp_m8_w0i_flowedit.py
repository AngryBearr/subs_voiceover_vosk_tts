"""Milestone 8, Wave 0I: zero-training ODE surgery inside ESpeech (FlowEdit, contrastive velocity, inverse prosody).

    subs_env/bin/python -m research.exp_m8_w0i_flowedit
        [--selection output/exp_m8_w0/w0d_blind/scenes_selection.json]
        [--out-dir output/exp_m8_w0/w0i_flowedit]
        [--w0d-dir output/exp_m8_w0/w0d_blind] [--w0g-dir output/exp_m8_w0/w0g_ref_factory]
        [--device cuda] [--seed 42] [--stop-after donors|source|probe|full|score|pack] [--dry-run] [--force]

Question: keep the hero's calm Russian reference (identity at ``M7_calm`` level) and move the *trajectory* of the
flow-matching ODE toward an energetic take of a pitch-matched studio donor, without training anything. The model work
runs in ``f5_env`` (``research.w0i_flowedit_worker``: one model load per stage, every branch of a line shares one
suffix length ``gen_len`` and one noise draw); scoring runs here with one scorer (``Scorer0C``) that is closed
before every worker run.

Arms (the worker's modes): ``0A_src`` (the donor's energetic reference: upper bound) and ``M7_seed`` (the hero's calm
reference with the same sampler, seed and ``gen_len``: the matched zero-strength control), ``FE_calm`` (FlowEdit
from ``0A_src`` with the donor's *calm* clip as the source condition), ``FE_ener_ctrl`` (the same with the energetic
clip as the source condition: falsification control, probe only), ``CV_sub`` (hero ODE + ``lam`` x the donor's
energetic-minus-calm velocity), ``INV_4c`` (hero ODE guided toward 0A's F0 / voicing / energy / tilt curves),
``SKETCH`` (0A's mel with the hero's envelope, polished by the hero ODE from ``t_start``), ``SWAP_t03`` (donor
reference until ``t = 0.30``, hero after: control).

Stages (each kept when its file is there; ``--force`` redoes them):

1. ``donors.json``: per hero the same-sex local studio pair (``models/espeech_donors``, calm + ``.energetic``) whose
   calm F0 (manifest ``f0_hz``) is within 3 semitones of the hero's calm F0 with the largest manifest arousal gap
   (else the nearest in pitch); transcripts from the ``.txt`` sidecars (the manifest has no text fields); F0 of both
   clips measured (parselmouth).
2. ``source.json``: ``equiv_check`` first (native ``DirectF5Synthesizer`` vs the hand-written loop; the run stops
   when ``max_abs_wav_diff >= 1e-2``), then ``0A_src`` + ``M7_seed`` with their suffix mels (``.pt``) on all 17 lines,
   trimmed and scored (``w0cf.score_arm_line``), and per line the 4 target curves (``curves/<line>.npz``) for
   ``INV_4c``: 0A's F0 scaled by hero calm F0 / donor calm F0 on the suffix frame grid, 0A's voicing, and 0A's
   frame energy / spectral tilt contours re-centred on the ``M7_seed`` mean plus half of the 0A - M7 shift.
3. ``probe.json``: the 6 probe lines x 12 configs (one worker run, 72 takes), trimmed, scored, ``f0_corr_vs_0a``
   (Pearson r of log F0 on the shared frame grid of the raw takes); per family the winning config by the
   rule in ``SELECTION_RULE``.
4. ``full.json``: the 4 winners on the 11 other lines (44 new takes; the probe takes are reused).
5. ``score.json`` + ``report_0i.json`` / ``report_0i.md``: ``M7_calm`` (0D / 0G), ``M7_seed``, ``0A_src`` and the 4
   winners on all 17 lines, scored once more with one scorer (no second trim), against both ``M7_calm`` and
   ``M7_seed``; ``FE_calm`` vs ``FE_ener_ctrl`` on the probe lines.
6. ``pack.json`` + ``blind_pack/`` (an older pack is renamed, never overwritten): 8 scenes, ``M7_calm`` + the 2-3
   best non-broken Wave 0I arms. Viewer: ``subs_env/bin/python -m ui.blind_listen output/exp_m8_w0/w0i_flowedit/
   blind_pack``.

``--dry-run`` only reads the inputs and prints the plan: no model is loaded, nothing is written.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from research import exp_m8_w0b_xvoice as w0b
from research import exp_m8_w0c_fish as w0cf
from research import exp_m8_w0c_indextts as w0ci
from research import exp_m8_w0d_blind as w0d
from research import exp_m8_w0f_whisper as w0f
from research import exp_m8_w0g_ref_factory as w0g
from research import exp_m8_w0h_steer as w0h
from stt.runner import REPO_ROOT, WorkerSpec, load_json, run_worker
from utils.atomic_io import write_text_atomic

log = logging.getLogger("research.exp_m8_w0i_flowedit")

STAGES: tuple[str, ...] = ("donors", "source", "probe", "full", "score", "pack")
DEFAULT_OUT = REPO_ROOT / "output" / "exp_m8_w0" / "w0i_flowedit"
W0G_DIR = REPO_ROOT / "output" / "exp_m8_w0" / "w0g_ref_factory"
LOCAL_DONORS_DIR = w0g.LOCAL_DONORS_DIR
MANIFEST = LOCAL_DONORS_DIR / "donors_manifest.json"
WORKER = WorkerSpec("f5_env", "research.w0i_flowedit_worker", "0I flowedit worker")
WORKER_FILE = REPO_ROOT / "research" / "w0i_flowedit_worker.py"

HERO_SCENES = w0g.HERO_SCENES
HOMOGRAPH_ID = w0g.HOMOGRAPH_ID
SEXES = w0g.SEXES
SEED = w0g.ESPEECH_SEED  # 1001: one noise draw shared by every arm of a line
NFE = 32
HOP, RATE = 256, 24_000

# --- arms ---
M7_ARM = w0g.M7_ARM  # "M7_calm" (0D / 0G production take)
SEED_ARM = "M7_seed"
SRC_ARM = "0A_src"
FAMILIES: tuple[str, ...] = ("FE_calm", "CV_sub", "INV_4c", "SKETCH")
CONTROL_FAMILIES: tuple[str, ...] = ("FE_ener_ctrl", "SWAP_t03")
EQUIV_MAX_ABS = 1e-2

# --- donors ---
MAX_DELTA_ST = 3.0

# --- probe ---
PROBE_LINES: tuple[str, ...] = ("g04_superman_perry_angry_c291", "g16_survivor_rick_angry_c784",
                                "g08_tar_leslie_angry_c800", "g13_survivor_genevieve_sad_c15",
                                "g17_survivor_rick_excited_c869", "g18_survivor_rick_neutral_c387")
SEL_MAX_CER = 0.05
SEL_MIN_COS = 0.42
SEL_F0_WEIGHT = 0.3
MIN_TRANSFER_DEN = w0g.MIN_TRANSFER_DEN  # 0.05
SELECTION_RULE = (f"per family over the {len(PROBE_LINES)} probe lines: tier 0 = every take made, 0 acoustic "
                  f"defects, median CER <= {SEL_MAX_CER}, median cos_centroid >= {SEL_MIN_COS}; tier 1 = every take "
                  f"made and median CER <= {SEL_MAX_CER}; tier 2 = anything made. Lowest tier first, then the "
                  f"highest median arousal_transfer + {SEL_F0_WEIGHT} x median f0_corr_vs_0a (missing counts as -1 / "
                  "0), then the config order. arousal_transfer = (arousal - M7_seed) / (0A_src - M7_seed), only "
                  f"when the denominator > {MIN_TRANSFER_DEN}.")
INV_T_LO, INV_T_HI = 0.05, 0.70
TILT_SHIFT_FRAC = 0.5  # share of 0A's mean energy / tilt shift (vs M7_seed) put into the INV_4c targets

# --- score / pack ---
OVERFLOW_TOL_S = w0cf.OVERFLOW_TOL_S
PACK_SCENES: tuple[tuple[str, str], ...] = (
    ("g04_superman_perry_angry_c291", "angry"), ("g16_survivor_rick_angry_c784", "angry"),
    ("g08_tar_leslie_angry_c800", "angry"), ("g17_survivor_rick_excited_c869", "excited"),
    ("g10_tar_leslie_excited_c687", "excited"), ("g13_survivor_genevieve_sad_c15", "sad"),
    ("g11_tar_leslie_sad_c851", "sad"), ("g18_survivor_rick_neutral_c387", "neutral"))
PACK_MAX_ARMS = 3
PACK_MAX_DEFECT_LINES = 1
PACK_MIN_COS = 0.35
PACK_MIN_TRANSFER = 0.20
ARM_DESCRIPTIONS: dict[str, str] = {
    M7_ARM: "production: calm Russian reference -> ESpeech",
    "FE_calm": "FlowEdit: the energetic donor take edited toward the hero (donor calm clip as source condition)",
    "CV_sub": "hero ODE + lambda x (donor energetic - donor calm) conditional velocity, norm-capped",
    "INV_4c": "hero ODE guided toward the donor take's F0 / voicing / energy / tilt curves",
    "SKETCH": "donor take with the hero's mel envelope, polished by the hero ODE from t_start",
}
EXTRA_LEAK_WORDS: tuple[str, ...] = ("0I", "FlowEdit", "FE_calm", "FE_ener_ctrl", "CV_sub", "INV_4c", "SKETCH",
                                     "SWAP_t03", "M7_seed", "0A_src", "donor", "contrastive", "sketch", "Dialogs")
PACK_TITLE = w0g.PACK_TITLE
PACK_TAGS = w0g.PACK_TAGS
PACK_DESCRIPTION = w0g.PACK_DESCRIPTION
PACK_INFO_KEYS = w0g.PACK_INFO_KEYS

Runner = Callable[[Mapping[str, Any], Path], dict[str, Any]]


# --- configs ---------------------------------------------------------------------------------------------------------
def probe_configs() -> list[dict[str, Any]]:
    """The 17 probe configs in a fixed order (the order breaks ties)."""
    out: list[dict[str, Any]] = []
    for t_start, cfg in ((0.12, 2.0), (0.25, 2.0), (0.40, 2.0), (0.55, 2.0), (0.40, 1.5)):
        out.append({"id": f"FE_calm__t{t_start:g}__cfg{cfg:g}", "family": "FE_calm", "mode": "flowedit",
                    "params": {"t_start": t_start, "cfg_tar": cfg, "cfg_src": 1.0, "n_avg": 1}})
    out.append({"id": "FE_ener_ctrl__t0.4__cfg2", "family": "FE_ener_ctrl", "mode": "flowedit",
                "params": {"t_start": 0.40, "cfg_tar": 2.0, "cfg_src": 1.0, "n_avg": 1}})
    for lam in (0.35, 0.65):
        out.append({"id": f"CV_sub__lam{lam:g}", "family": "CV_sub", "mode": "contrastive_vel",
                    "params": {"lam": lam, "cap_ratio": 0.25, "cfg_hero": 2.0}})
    for rho in (0.08, 0.15, 0.22, 0.30):
        out.append({"id": f"INV_4c__rho{rho:g}", "family": "INV_4c", "mode": "inverse_prosody",
                    "params": {"rho": rho, "t_lo": INV_T_LO, "t_hi": INV_T_HI}})
    for t_start in (0.35, 0.45, 0.55, 0.70):
        out.append({"id": f"SKETCH__t{t_start:g}", "family": "SKETCH", "mode": "sketch_polish",
                    "params": {"t_start": t_start, "cep_k": 14, "cfg_tar": 2.0}})
    out.append({"id": "SWAP_t03", "family": "SWAP_t03", "mode": "ref_swap", "params": {"t_swap": 0.30}})
    return out


def config_by_id(config_id: str) -> dict[str, Any]:
    for cfg in probe_configs():
        if cfg["id"] == config_id:
            return cfg
    raise KeyError(config_id)


# --- small helpers ---------------------------------------------------------------------------------------------------
def save_json(path: Path, data: Any) -> None:
    w0b.save_json(path, data)  # finite numbers, UTF-8, ensure_ascii=False, atomic


num = w0b.num
med = w0b.median


def semitones(f0: Any, base: Any) -> float | None:
    a, b = num(f0), num(base)
    return None if not a or not b or a <= 0 or b <= 0 else 12.0 * math.log2(a / b)


def overlaps(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def run_flowedit_worker(job: Mapping[str, Any], work: Path) -> dict[str, Any]:
    """``f5_env/bin/python -m research.w0i_flowedit_worker job.json results.json`` (one model load)."""
    work.mkdir(parents=True, exist_ok=True)
    job_path, results = work / "job.json", work / "results.json"
    write_text_atomic(job_path, json.dumps(job, ensure_ascii=False, indent=1))
    if results.is_file():
        results.unlink()
    started = time.monotonic()
    run_worker(WORKER, [str(job_path), str(results)], work / "worker.log", cwd=REPO_ROOT)
    log.info("worker done in %.0f s (%s)", time.monotonic() - started, work.name)
    return dict(load_json(results))


def base_job(characters: Mapping[str, Mapping[str, Any]], device: str) -> dict[str, Any]:
    """Model, steps, prefix and slack: production settings of the heroes' shows (one model for every hero)."""
    settings = {json.dumps({k: c["f5"].get(k) for k in ("model", "checkpoint", "nfe", "prefix", "slack_s")},
                           sort_keys=True) for c in (characters[h] for h in HERO_SCENES)}
    if len(settings) != 1:
        raise RuntimeError(f"the heroes' shows use different ESpeech settings: {sorted(settings)}")
    f5 = characters[next(iter(HERO_SCENES))]["f5"]
    nfe = int(f5.get("nfe", NFE))
    job = {"model": f5.get("model", "ESpeech/ESpeech-TTS-1_RL-V2"), "nfe": nfe, "prefix": f5.get("prefix", ""),
           "slack_s": float(f5.get("slack_s", 0.0)), "device": device}
    if f5.get("checkpoint"):
        job["checkpoint"] = f5["checkpoint"]
    return job


PATH_FIELDS = ("ref_wav", "src_ref_wav", "tar_ref_wav", "hero_ref_wav", "donor_ener_wav", "donor_calm_wav",
               "src_mel_pt", "m7_mel_pt", "target_curves_npz")


def take_tag(item: Mapping[str, Any], job: Mapping[str, Any]) -> str:
    """What a cached take depends on: every input file's identity (path, time, size), the texts, length, seed,
    mode parameters, the production settings and the worker file itself."""
    skip = {"out_wav", "save_mel_pt", "native_wav", "key"}
    data = {k: v for k, v in item.items() if k not in skip}
    files = {k: w0cf.ref_identity(str(item[k])) for k in PATH_FIELDS if item.get(k)}
    files["len_refs"] = [w0cf.ref_identity(str(w)) for w, _ in item.get("len_refs") or []]
    files["worker"] = w0cf.ref_identity(str(WORKER_FILE))
    return json.dumps({"item": data, "files": files, "job": {k: job.get(k) for k in ("model", "checkpoint", "nfe",
                                                                                   "prefix", "slack_s")}},
                      ensure_ascii=False, sort_keys=True)


def synth_batch(job: Mapping[str, Any], items: Sequence[Mapping[str, Any]], work: Path, force: bool,
                runner: Runner = run_flowedit_worker) -> dict[str, dict[str, Any]]:
    """The worker on the items whose WAV (and mel) is missing or was made from other inputs; results of all."""
    results: dict[str, dict[str, Any]] = {}
    todo = []
    for item in items:
        wav = Path(item["out_wav"])
        tag, meta = wav.with_suffix(".tag"), wav.with_suffix(".take.json")
        same = tag.is_file() and tag.read_text(encoding="utf-8") == take_tag(item, job)
        mel_ok = not item.get("save_mel_pt") or Path(item["save_mel_pt"]).is_file()
        if not force and wav.is_file() and meta.is_file() and same and mel_ok:
            results[item["key"]] = dict(load_json(meta))
        else:
            todo.append(item)
    if not todo:
        log.info("%s: all %d takes cached", work.name, len(items))
        return results
    log.info("%s: %d takes to make (%d cached), one worker run", work.name, len(todo), len(items) - len(todo))
    made = runner({**job, "items": list(todo)}, work)
    by_key = {r["key"]: r for r in made.get("items") or []}
    for item in todo:
        rec = by_key.get(item["key"]) or {"key": item["key"], "error": "no result from the worker"}
        wav = Path(item["out_wav"])
        if not rec.get("error") and wav.is_file():
            save_json(wav.with_suffix(".take.json"), rec)
            write_text_atomic(wav.with_suffix(".tag"), take_tag(item, job))
        results[item["key"]] = rec
    save_json(work / "info.json", {"info": made.get("info"), "total_s": made.get("total_s"), "todo": len(todo)})
    return results


# --- F0 on the shared frame grid -------------------------------------------------------------------------------------
def f0_frames(wav: Path, frames: int, offset: int = 1) -> np.ndarray:
    """F0 (Hz, 0 = unvoiced; parselmouth autocorrelation) of a raw worker take at the suffix frames: the take starts
    one reference frame before the suffix (production's slice), so suffix frame ``i`` is at ``(i + 1) * hop / sr``."""
    import parselmouth

    audio, rate = w0b.read_span(wav, 0.0, 1e9)
    if rate != RATE:
        audio, rate = w0b.resample(audio, rate, RATE), RATE
    step = HOP / RATE
    out = np.zeros(frames, dtype=np.float64)
    if audio.size < int(0.1 * rate):
        return out
    pitch = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=rate).to_pitch_ac(
        time_step=step, pitch_floor=60.0, pitch_ceiling=700.0)
    xs = np.asarray(pitch.xs())
    freq = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    if xs.size == 0:
        return out
    times = (np.arange(frames) + offset) * step
    idx = np.clip(np.searchsorted(xs, times), 0, len(xs) - 1)
    prev = np.clip(idx - 1, 0, len(xs) - 1)
    near = np.where(np.abs(xs[prev] - times) < np.abs(xs[idx] - times), prev, idx)
    out = freq[near].copy()
    out[np.abs(xs[near] - times) > step] = 0.0
    out[~np.isfinite(out)] = 0.0
    return out


def f0_median(wav: Path) -> float | None:
    """Median F0 of the voiced frames of a whole clip."""
    info = w0b.read_span(wav, 0.0, 1e9)
    frames = max(1, int(len(info[0]) / info[1] * RATE / HOP))
    f0 = f0_frames(wav, frames, offset=0)
    voiced = f0[f0 > 0]
    return round(float(np.median(voiced)), 2) if voiced.size else None


def f0_corr(a: np.ndarray, b: np.ndarray, min_frames: int = 10) -> float | None:
    """Pearson r of log F0 over the frames voiced in both tracks."""
    n = min(len(a), len(b))
    both = (a[:n] > 0) & (b[:n] > 0)
    if int(both.sum()) < min_frames:
        return None
    la, lb = np.log(a[:n][both]), np.log(b[:n][both])
    if la.std() < 1e-6 or lb.std() < 1e-6:
        return None
    return round(float(np.corrcoef(la, lb)[0, 1]), 4)


# --- stage 1: donors -------------------------------------------------------------------------------------------------
def donor_candidates(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """``w0h.manifest_pairs`` (calm + energetic clip and both ``.txt`` on disk, arousal gap) with the manifest's
    calm F0 and the transcripts (manifest ``text`` / ``energetic_text`` when present, else the sidecars)."""
    by_id = {d["id"]: d for d in manifest.get("donors") or []}
    out = []
    for pair in w0h.manifest_pairs(manifest):
        donor = by_id[pair["id"]]
        calm, energetic = Path(pair["calm"]), Path(pair["energetic"])
        out.append({**pair, "f0_calm_manifest": num(donor.get("f0_hz")),
                    "calm_text": str(donor.get("text") or read_text(calm.with_suffix(".txt"))),
                    "energetic_text": str(donor.get("energetic_text") or read_text(energetic.with_suffix(".txt")))})
    return out


def pick_donor(cands: Sequence[Mapping[str, Any]], sex: str, hero_f0: float | None) -> dict[str, Any]:
    """Same sex; within ``MAX_DELTA_ST`` of the hero's calm F0 with a positive gap: the largest gap; else the nearest
    in pitch (positive gap first)."""
    mine = [dict(c) for c in cands if c["sex"] == sex and c["calm_text"] and c["energetic_text"]]
    if not mine:
        raise RuntimeError(f"no local {sex} donor pair with both transcripts")
    for c in mine:
        c["delta_st"] = semitones(c["f0_calm_manifest"], hero_f0)
    close = [c for c in mine if c["delta_st"] is not None and abs(c["delta_st"]) <= MAX_DELTA_ST
             and (c["manifest_gap"] or 0.0) > 0]
    if close:
        best = max(close, key=lambda c: (c["manifest_gap"], c["id"]))
        best["rule"] = f"|dst| <= {MAX_DELTA_ST}, largest manifest gap"
        return best
    best = min(mine, key=lambda c: ((c["manifest_gap"] or 0.0) <= 0, abs(c["delta_st"] or 99.0), c["id"]))
    best["rule"] = f"fallback: none within {MAX_DELTA_ST} st, nearest pitch (positive gap first)"
    return best


def plan_donors(characters: Mapping[str, Mapping[str, Any]], manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    cands = donor_candidates(manifest)
    out = {}
    for hero in HERO_SCENES:
        character = characters[hero]
        hero_f0 = num((character.get("m7") or {}).get("f0_median_hz"))
        pick = pick_donor(cands, w0g.hero_sex(character), hero_f0)
        out[hero] = {"hero": hero, "sex": w0g.hero_sex(character), "hero_f0_hz": hero_f0,
                     "hero_ref_wav": character["calm_ru_wav"], "hero_ref_text": character["calm_ru_text"],
                     "donor_id": pick["id"], "delta_st": pick["delta_st"], "rule": pick["rule"],
                     "manifest_gap": pick["manifest_gap"], "donor_f0_calm_manifest": pick["f0_calm_manifest"],
                     "manifest_arousal_calm": pick["manifest_arousal_calm"],
                     "manifest_arousal_energetic": pick["manifest_arousal_energetic"],
                     "donor_calm_wav": pick["calm"], "donor_calm_text": pick["calm_text"],
                     "donor_ener_wav": pick["energetic"], "donor_ener_text": pick["energetic_text"]}
    return out


def stage_donors(out_dir: Path, characters: Mapping[str, Mapping[str, Any]], force: bool = False) -> dict[str, Any]:
    path = out_dir / "donors.json"
    if path.is_file() and not force:
        log.info("donors: %s exists, kept", path)
        return load_json(path)
    heroes = plan_donors(characters, load_json(MANIFEST))
    for rec in heroes.values():
        rec["donor_f0_calm_hz"] = f0_median(Path(rec["donor_calm_wav"]))
        rec["donor_f0_energetic_hz"] = f0_median(Path(rec["donor_ener_wav"]))
        rec["energetic_shift_st"] = semitones(rec["donor_f0_energetic_hz"], rec["donor_f0_calm_hz"])
        rec["delta_st_measured"] = semitones(rec["donor_f0_calm_hz"], rec["hero_f0_hz"])
        log.info("donors: %s <- %s (dst %.2f, gap %s, %s)", rec["hero"], rec["donor_id"], rec["delta_st"] or 0.0,
                 rec["manifest_gap"], rec["rule"])
    save_json(path, {"max_delta_st": MAX_DELTA_ST, "manifest": str(MANIFEST), "heroes": heroes})
    return load_json(path)


# --- items -----------------------------------------------------------------------------------------------------------
def line_common(line: Mapping[str, Any], donor: Mapping[str, Any], job: Mapping[str, Any]) -> dict[str, Any]:
    """What every item of a line shares; ``len_refs`` = the three references, so the worker gives every branch of the
    line the same ``gen_len``."""
    return {"line_key": line["line_key"], "hero": line["hero"], "text": line["text"],
            "duration": float(line["duration"]), "seed": SEED, "prefix": job["prefix"], "slack_s": job["slack_s"],
            "len_refs": [[donor["donor_ener_wav"], donor["donor_ener_text"]],
                         [donor["donor_calm_wav"], donor["donor_calm_text"]],
                         [donor["hero_ref_wav"], donor["hero_ref_text"]]]}


def src_paths(out_dir: Path, lk: str, arm: str) -> tuple[Path, Path, Path]:
    """Raw WAV, suffix mel and final (trimmed) WAV of a source arm."""
    base = out_dir / "source"
    return base / "raw" / f"{lk}__{arm}.wav", base / "mel" / f"{lk}__{arm}.pt", base / "final" / f"{lk}__{arm}.wav"


def curves_path(out_dir: Path, lk: str) -> Path:
    return out_dir / "source" / "curves" / f"{lk}.npz"


def source_items(out_dir: Path, lines: Sequence[Mapping[str, Any]], donors: Mapping[str, Any],
                 job: Mapping[str, Any]) -> list[dict[str, Any]]:
    items = []
    first = lines[0]
    d0 = donors["heroes"][first["hero"]]
    items.append({**line_common(first, d0, job), "key": f"equiv__{first['line_key']}", "mode": "equiv_check",
                  "ref_wav": d0["hero_ref_wav"], "ref_text": d0["hero_ref_text"],
                  "out_wav": str(out_dir / "source" / "equiv" / "custom.wav"),
                  "native_wav": str(out_dir / "source" / "equiv" / "native.wav")})
    for line in lines:
        donor = donors["heroes"][line["hero"]]
        common = line_common(line, donor, job)
        for arm, ref, text in ((SRC_ARM, donor["donor_ener_wav"], donor["donor_ener_text"]),
                               (SEED_ARM, donor["hero_ref_wav"], donor["hero_ref_text"])):
            raw, mel, _ = src_paths(out_dir, line["line_key"], arm)
            items.append({**common, "key": f"{line['line_key']}__{arm}", "arm": arm, "mode": "standard",
                          "ref_wav": ref, "ref_text": text, "out_wav": str(raw), "save_mel_pt": str(mel)})
    return items


def take_item(out_dir: Path, line: Mapping[str, Any], donor: Mapping[str, Any], job: Mapping[str, Any],
              config: Mapping[str, Any]) -> dict[str, Any]:
    lk = line["line_key"]
    key = f"{lk}__{config['id']}"
    item: dict[str, Any] = {**line_common(line, donor, job), **config["params"], "key": key, "mode": config["mode"],
                            "config": config["id"], "family": config["family"],
                            "out_wav": str(out_dir / "takes" / "raw" / f"{key}.wav")}
    hero = {"hero_ref_wav": donor["hero_ref_wav"], "hero_ref_text": donor["hero_ref_text"]}
    src_mel = str(src_paths(out_dir, lk, SRC_ARM)[1])
    family = config["family"]
    if family in ("FE_calm", "FE_ener_ctrl"):
        kind = "calm" if family == "FE_calm" else "ener"
        item.update(src_mel_pt=src_mel, src_ref_wav=donor[f"donor_{kind}_wav"], src_ref_text=donor[f"donor_{kind}_text"],
                    tar_ref_wav=donor["hero_ref_wav"], tar_ref_text=donor["hero_ref_text"])
    elif family == "CV_sub":
        item.update(**hero, donor_ener_wav=donor["donor_ener_wav"], donor_ener_text=donor["donor_ener_text"],
                    donor_calm_wav=donor["donor_calm_wav"], donor_calm_text=donor["donor_calm_text"])
    elif family == "INV_4c":
        item.update(**hero, target_curves_npz=str(curves_path(out_dir, lk)))
    elif family == "SKETCH":
        item.update(**hero, src_mel_pt=src_mel, m7_mel_pt=str(src_paths(out_dir, lk, SEED_ARM)[1]))
    elif family == "SWAP_t03":
        item.update(**hero, donor_ener_wav=donor["donor_ener_wav"], donor_ener_text=donor["donor_ener_text"])
    else:
        raise KeyError(family)
    return item


# --- stage 2: source -------------------------------------------------------------------------------------------------
def score_raw(raw: Path, line: Mapping[str, Any], character: Mapping[str, Any], scorer: Any, final: Path
              ) -> dict[str, Any]:
    """Production trim + ``w0cf.score_arm_line``; the voice print is dropped."""
    item = {"text": line["text"], "listen": list(line.get("listen") or []), "window_s": line["window_s"]}
    entry = w0cf.score_arm_line(raw, item, character, scorer, final)
    entry.pop("voice_print", None)
    entry["stress_errors"] = w0f.stress_errors(entry)
    entry["defects"] = list(entry.get("audio_flags") or [])
    entry["cos_centroid"] = entry.get("cos_to_centroid")
    return entry


def mel_curves(x_src: np.ndarray, x_m7: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Energy / tilt targets: 0A's contours re-centred on the ``M7_seed`` mean plus ``TILT_SHIFT_FRAC`` of the mean
    0A - M7 shift (the donor's own timbre offset is not copied, its effort shift partly is)."""
    def contours(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return x.mean(-1), x[:, 45:75].mean(-1) - x[:, 3:30].mean(-1)

    e_src, t_src = contours(x_src)
    e_m7, t_m7 = contours(x_m7)
    de, dt = float(e_src.mean() - e_m7.mean()), float(t_src.mean() - t_m7.mean())
    energy = e_src - e_src.mean() + e_m7.mean() + TILT_SHIFT_FRAC * de
    tilt = t_src - t_src.mean() + t_m7.mean() + TILT_SHIFT_FRAC * dt
    return energy.astype(np.float32), tilt.astype(np.float32), {"energy_shift": round(de, 4),
                                                                "tilt_shift": round(dt, 4)}


def save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        with tmp.open("wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def build_curves(out_dir: Path, line: Mapping[str, Any], donor: Mapping[str, Any]) -> dict[str, Any]:
    """``curves/<line>.npz`` for ``INV_4c`` from 0A's raw take and both suffix mels."""
    import torch

    lk = line["line_key"]
    raw_src, mel_src, _ = src_paths(out_dir, lk, SRC_ARM)
    _, mel_m7, _ = src_paths(out_dir, lk, SEED_ARM)
    x_src = torch.load(str(mel_src), map_location="cpu", weights_only=True).numpy().astype(np.float64)
    x_m7 = torch.load(str(mel_m7), map_location="cpu", weights_only=True).numpy().astype(np.float64)
    if x_src.shape != x_m7.shape:
        raise RuntimeError(f"{lk}: 0A mel {x_src.shape} and M7_seed mel {x_m7.shape} differ (gen_len not shared)")
    frames = x_src.shape[0]
    f0 = f0_frames(raw_src, frames)
    voiced = f0 > 0
    hero_f0, donor_f0 = num(donor.get("hero_f0_hz")), num(donor.get("donor_f0_calm_hz"))
    ratio = hero_f0 / donor_f0 if hero_f0 and donor_f0 else 1.0
    energy, tilt, shifts = mel_curves(x_src, x_m7)
    path = curves_path(out_dir, lk)
    save_npz(path, target_f0_hz=(f0 * ratio).astype(np.float32), voiced_mask=voiced.astype(np.float32),
             target_energy=energy, target_tilt=tilt)
    return {"npz": str(path), "frames": frames, "voiced_share": round(float(voiced.mean()), 4),
            "f0_ratio": round(ratio, 4), "target_f0_median": round(float(np.median(f0[voiced] * ratio)), 2)
            if voiced.any() else None, **shifts}


def stage_source(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                 donors: Mapping[str, Any], scorer: Any, device: str = "cuda", force: bool = False,
                 runner: Runner = run_flowedit_worker) -> dict[str, Any]:
    path = out_dir / "source.json"
    if path.is_file() and not force:
        log.info("source: %s exists, kept", path)
        return load_json(path)
    job = base_job(characters, device)
    items = source_items(out_dir, lines, donors, job)
    scorer.close()
    results = synth_batch(job, items, out_dir / "source" / "work", force, runner)
    equiv = results.get(items[0]["key"]) or {"error": "no result"}
    diff = num(equiv.get("max_abs_wav_diff"))
    equiv_ok = not equiv.get("error") and diff is not None and diff < EQUIV_MAX_ABS
    save_json(out_dir / "source" / "equiv_check.json", {"ok": equiv_ok, "threshold": EQUIV_MAX_ABS, **equiv})
    if not equiv_ok:
        raise RuntimeError(f"equiv_check FAILED: max_abs_wav_diff {diff} (threshold {EQUIV_MAX_ABS}), error "
                           f"{equiv.get('error')}: the hand-written loop does not reproduce DirectF5Synthesizer; see "
                           f"{out_dir / 'source' / 'equiv_check.json'}")
    log.info("source: equiv_check ok (max |diff| %.2e, rms diff %.2e)", diff, num(equiv.get("rms_diff")) or 0.0)
    out_lines: dict[str, Any] = {}
    for line in lines:
        lk = line["line_key"]
        donor = donors["heroes"][line["hero"]]
        entry: dict[str, Any] = {"hero": line["hero"], "arms": {}}
        tracks: dict[str, np.ndarray] = {}
        for arm in (SRC_ARM, SEED_ARM):
            rec = results.get(f"{lk}__{arm}") or {"error": "no result"}
            raw, mel, final = src_paths(out_dir, lk, arm)
            arm_entry: dict[str, Any] = {"error": rec.get("error"), "gen_len": rec.get("gen_len"), "raw": str(raw),
                                         "mel": str(mel)}
            if not rec.get("error") and raw.is_file():
                try:
                    arm_entry.update(score_raw(raw, line, characters[line["hero"]], scorer, final))
                    tracks[arm] = f0_frames(raw, int(rec["gen_len"]))
                    arm_entry["raw_level"] = w0f.loudness(raw)
                except Exception as exc:  # noqa: BLE001 - recorded, the arm counts as missing
                    arm_entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
            entry["arms"][arm] = arm_entry
        if SRC_ARM in tracks and SEED_ARM in tracks:
            entry["arms"][SEED_ARM]["f0_corr_vs_0a"] = f0_corr(tracks[SEED_ARM], tracks[SRC_ARM])
            entry["arms"][SRC_ARM]["f0_corr_vs_0a"] = 1.0
        if all(not entry["arms"][a].get("error") for a in (SRC_ARM, SEED_ARM)):
            try:
                entry["curves"] = build_curves(out_dir, line, donor)
            except Exception as exc:  # noqa: BLE001 - INV_4c of this line fails in the worker; recorded
                entry["curves"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        out_lines[lk] = entry
    save_json(path, {"seed": SEED, "job": job, "equiv": {"ok": equiv_ok, **equiv}, "lines": out_lines})
    return load_json(path)


# --- stage 3 / 4: probe and full -------------------------------------------------------------------------------------
def transfer(arousal: Any, seed_arousal: Any, src_arousal: Any) -> float | None:
    a, s, d = num(arousal), num(seed_arousal), num(src_arousal)
    if a is None or s is None or d is None or d - s <= MIN_TRANSFER_DEN:
        return None
    return round((a - s) / (d - s), 4)


def score_takes(out_dir: Path, items: Sequence[Mapping[str, Any]], results: Mapping[str, Mapping[str, Any]],
                lines_by_key: Mapping[str, Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                source: Mapping[str, Any], scorer: Any, reuse: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Every take trimmed and scored, plus ``f0_corr_vs_0a`` (raw takes, shared frame grid) and the transfer."""
    takes: dict[str, Any] = {}
    for n, item in enumerate(items, 1):
        key = item["key"]
        rec = results.get(key) or {"error": "no result from the worker"}
        raw = Path(item["out_wav"])
        old = (reuse or {}).get(key)
        tag = raw.with_suffix(".tag")
        if old and not old.get("error") and old.get("tag") == (read_text(tag) if tag.is_file() else None):
            takes[key] = old
            continue
        line = lines_by_key[item["line_key"]]
        src = (source["lines"].get(item["line_key"]) or {}).get("arms") or {}
        entry: dict[str, Any] = {"key": key, "line_key": item["line_key"], "hero": item["hero"],
                                 "config": item["config"], "family": item["family"], "error": rec.get("error"),
                                 "worker": {k: v for k, v in rec.items() if k not in ("key", "trace")}}
        if not entry["error"] and raw.is_file():
            final = out_dir / "takes" / "final" / f"{key}.wav"
            try:
                entry.update(score_raw(raw, line, characters[item["hero"]], scorer, final))
                entry["raw_level"] = w0f.loudness(raw)
                src_raw = Path((src.get(SRC_ARM) or {}).get("raw") or "")
                if src_raw.is_file() and rec.get("gen_len"):
                    frames = int(rec["gen_len"])
                    entry["f0_corr_vs_0a"] = f0_corr(f0_frames(raw, frames), f0_frames(src_raw, frames))
                entry["arousal_transfer"] = transfer(entry.get("arousal"), (src.get(SEED_ARM) or {}).get("arousal"),
                                                     (src.get(SRC_ARM) or {}).get("arousal"))
                entry["tag"] = read_text(tag) if tag.is_file() else None
            except Exception as exc:  # noqa: BLE001 - recorded, the take counts as missing
                entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
        elif not entry["error"]:
            entry["error"] = "no take"
        takes[key] = entry
        if n % 20 == 0:
            log.info("scored %d/%d takes", n, len(items))
    return takes


def config_summary(rows: Sequence[Mapping[str, Any]], n_lines: int) -> dict[str, Any]:
    made = [r for r in rows if not r.get("error")]
    transfer_m = med(r.get("arousal_transfer") for r in made)
    f0c = med(r.get("f0_corr_vs_0a") for r in made)
    out = {"lines": n_lines, "made": len(made),
           "defect_takes": sum(bool(r.get("defects")) for r in made),
           **{f"median_{k}": med(r.get(k) for r in made)
              for k in ("cer", "cos_centroid", "arousal", "arousal_transfer", "f0_corr_vs_0a", "voiced_ratio",
                        "seconds", "f0_median_hz")},
           "stress_errors_total": sum(int(r.get("stress_errors") or 0) for r in made)}
    out["selection_score"] = round((transfer_m if transfer_m is not None else -1.0)
                                   + SEL_F0_WEIGHT * (f0c if f0c is not None else 0.0), 4)
    cer, cos = num(out["median_cer"]), num(out["median_cos_centroid"])
    all_made = out["made"] == n_lines
    if all_made and out["defect_takes"] == 0 and cer is not None and cer <= SEL_MAX_CER and cos is not None \
            and cos >= SEL_MIN_COS:
        out["tier"] = 0
    elif all_made and cer is not None and cer <= SEL_MAX_CER:
        out["tier"] = 1
    else:
        out["tier"] = 2 if made else 3
    return out


def select_winners(summary: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    order = {c["id"]: n for n, c in enumerate(probe_configs())}
    out = {}
    for family in FAMILIES:
        ids = [c["id"] for c in probe_configs() if c["family"] == family]
        best = min(ids, key=lambda i: (summary[i]["tier"], -summary[i]["selection_score"], order[i]))
        out[family] = {"config": best, "tier": summary[best]["tier"],
                       "selection_score": summary[best]["selection_score"],
                       "fallback": summary[best]["tier"] > 0}
    return out


def stage_probe(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                donors: Mapping[str, Any], source: Mapping[str, Any], scorer: Any, device: str = "cuda",
                force: bool = False, runner: Runner = run_flowedit_worker) -> dict[str, Any]:
    path = out_dir / "probe.json"
    if path.is_file() and not force:
        log.info("probe: %s exists, kept", path)
        return load_json(path)
    job = base_job(characters, device)
    by_key = {line["line_key"]: line for line in lines}
    probe_lines = [by_key[lk] for lk in PROBE_LINES]
    items = [take_item(out_dir, line, donors["heroes"][line["hero"]], job, cfg)
             for line in probe_lines for cfg in probe_configs()]
    scorer.close()
    results = synth_batch(job, items, out_dir / "takes" / "work_probe", force, runner)
    takes = score_takes(out_dir, items, results, by_key, characters, source, scorer)
    summary = {cfg["id"]: {"family": cfg["family"], "params": cfg["params"],
                           **config_summary([takes[f"{lk}__{cfg['id']}"] for lk in PROBE_LINES], len(PROBE_LINES))}
               for cfg in probe_configs()}
    winners = select_winners(summary)
    save_json(path, {"probe_lines": list(PROBE_LINES), "configs": probe_configs(), "rule": SELECTION_RULE,
                     "summary": summary, "winners": winners, "takes": takes})
    return load_json(path)


def stage_full(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
               donors: Mapping[str, Any], source: Mapping[str, Any], probe: Mapping[str, Any], scorer: Any,
               device: str = "cuda", force: bool = False, runner: Runner = run_flowedit_worker) -> dict[str, Any]:
    path = out_dir / "full.json"
    winners = {f: w["config"] for f, w in probe["winners"].items()}
    if path.is_file() and not force:
        old = load_json(path)
        if old.get("winners") == winners:
            log.info("full: %s exists, kept", path)
            return old
        log.info("full: winners changed, recomputing")
    job = base_job(characters, device)
    by_key = {line["line_key"]: line for line in lines}
    items = [take_item(out_dir, line, donors["heroes"][line["hero"]], job, config_by_id(winners[f]))
             for line in lines for f in FAMILIES]
    scorer.close()
    results = synth_batch(job, items, out_dir / "takes" / "work_full", force, runner)
    new = sum(1 for i in items if i["line_key"] not in PROBE_LINES)
    takes = score_takes(out_dir, items, results, by_key, characters, source, scorer, reuse=probe.get("takes"))
    save_json(path, {"winners": winners, "new_takes": new, "takes": takes})
    return load_json(path)


# --- stage 5: score --------------------------------------------------------------------------------------------------
SCORE_ARMS: tuple[str, ...] = (M7_ARM, SEED_ARM, SRC_ARM, *FAMILIES)


def stage_score(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                w0d_dir: Path, w0g_dir: Path, source: Mapping[str, Any], full: Mapping[str, Any], scorer: Any,
                force: bool = False) -> dict[str, Any]:
    path = out_dir / "score.json"
    if path.is_file() and not force:
        old = load_json(path)
        if old.get("winners") == full.get("winners"):
            log.info("score: %s exists, kept", path)
            return old
    winners = full["winners"]
    out_lines: dict[str, Any] = {}
    for line in lines:
        lk, hero = line["line_key"], line["hero"]
        character = characters[hero]
        item = {"text": line["text"], "listen": list(line.get("listen") or []), "window_s": line["window_s"]}
        src_arms = (source["lines"].get(lk) or {}).get("arms") or {}
        sources: dict[str, tuple[Path | None, Mapping[str, Any]]] = {
            M7_ARM: (w0h.m7_source(line, w0d_dir, w0g_dir, {}), {})}
        for arm in (SEED_ARM, SRC_ARM):
            e = src_arms.get(arm) or {}
            sources[arm] = (Path(e["wav"]) if not e.get("error") and e.get("wav") else None, e)
        for family in FAMILIES:
            e = (full.get("takes") or {}).get(f"{lk}__{winners[family]}") or {}
            sources[family] = (Path(e["wav"]) if not e.get("error") and e.get("wav") else None, e)
        takes: dict[str, Any] = {}
        prints: dict[str, Any] = {}
        for arm, (src, made) in sources.items():
            if src is None or not src.is_file():
                takes[arm] = {"arm": arm, "error": made.get("error") or "missing", "source_wav": str(src) if src
                              else None}
                continue
            entry = w0f.score_take(src, item, character, scorer, out_dir / "score_audio" / arm / f"{lk}.wav")
            prints[arm] = entry.pop("voice_print", None)
            entry.update(arm=arm, error=None, config=made.get("config"), f0_corr_vs_0a=made.get("f0_corr_vs_0a"),
                         raw_rms_dbfs=(made.get("raw_level") or {}).get("rms_dbfs"))
            takes[arm] = entry
        for arm, entry in takes.items():
            if entry.get("error"):
                continue
            budget = max(float(line["window_s"]), float(line["duration"]))
            entry["overflow_budget"] = bool(num(entry.get("seconds")) is not None
                                            and float(entry["seconds"]) > budget + OVERFLOW_TOL_S)
            entry["budget_s"] = round(budget, 3)
            for base in (M7_ARM, SEED_ARM):
                ref = takes.get(base) or {}
                tag = "m7" if base == M7_ARM else "seed"
                entry[f"cos_{tag}"] = w0b.cosine(prints.get(arm), prints.get(base))
                entry[f"continuity_delta_vs_{tag}"] = w0ci.diff(entry.get("cos_centroid"), ref.get("cos_centroid"))
                for key in ("arousal", "rms_dbfs", "lufs", "voiced_ratio", "f0_median_hz", "seconds", "cer"):
                    entry[f"delta_{key}_vs_{tag}"] = w0ci.diff(entry.get(key), ref.get(key))
                entry[f"f0_shift_st_vs_{tag}"] = w0ci.semitones(entry.get("f0_median_hz"), ref.get("f0_median_hz"))
                for cls in ("angry", "sad", "neutral"):
                    entry[f"delta_gigaam_{cls}_vs_{tag}"] = w0ci.diff(w0h.emo_prob(entry, cls),
                                                                      w0h.emo_prob(ref, cls))
            entry["arousal_transfer"] = transfer(entry.get("arousal"), (takes.get(SEED_ARM) or {}).get("arousal"),
                                                 (takes.get(SRC_ARM) or {}).get("arousal"))
        out_lines[lk] = {"hero": hero, "scene": line["scene"], "line_emotion": line["line_emotion"],
                         "window_s": line["window_s"], "takes": takes}
    report = {"winners": winners, "lines": out_lines, "summary": summarize(out_lines)}
    save_json(path, report)
    return load_json(path)


SUMMARY_KEYS: tuple[str, ...] = (
    "cos_centroid", "cos_m7", "cos_seed", "continuity_delta_vs_m7", "continuity_delta_vs_seed", "arousal",
    "delta_arousal_vs_m7", "delta_arousal_vs_seed", "arousal_transfer", "f0_corr_vs_0a", "delta_gigaam_angry_vs_m7",
    "delta_gigaam_angry_vs_seed", "voiced_ratio", "delta_voiced_ratio_vs_seed", "rms_dbfs", "delta_rms_dbfs_vs_seed",
    "lufs", "f0_median_hz", "f0_shift_st_vs_seed", "cer", "seconds")


def arm_stats(rows: Sequence[tuple[str, Mapping[str, Any]]]) -> dict[str, Any]:
    made = [(lk, r) for lk, r in rows if not r.get("error")]
    takes = [r for _, r in made]
    deltas = [d for d in (num(r.get("delta_arousal_vs_seed")) for r in takes) if d is not None]
    homograph = [r for lk, r in made if lk.endswith(f"__{HOMOGRAPH_ID}")]
    return {"lines": len(rows), "made": len(made), "missing": [lk for lk, r in rows if r.get("error")],
            **{f"median_{k}": med(r.get(k) for r in takes) for k in SUMMARY_KEYS},
            "positive_arousal_vs_seed_share": (sum(d > 0 for d in deltas) / len(deltas)) if deltas else None,
            "homograph_stress_errors": sum(int(r.get("stress_errors") or 0) for r in homograph),
            "homograph_made": len(homograph),
            "stress_errors_total": sum(int(r.get("stress_errors") or 0) for r in takes),
            "defect_takes": {lk: r.get("defects") for lk, r in made if r.get("defects")},
            "overflow_takes": [lk for lk, r in made if r.get("overflow_budget")]}


def summarize(lines: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in SCORE_ARMS:
        rows = [(lk, line["takes"].get(arm) or {"error": "missing"}) for lk, line in lines.items()]
        out[arm] = {**arm_stats(rows),
                    "by_hero": {hero: arm_stats([(lk, r) for lk, r in rows if lines[lk]["hero"] == hero])
                                for hero in HERO_SCENES}}
    return out


def falsification(probe: Mapping[str, Any]) -> dict[str, Any]:
    """``FE_calm`` (the config matched to the control, and the family winner) vs ``FE_ener_ctrl`` on the probe lines:
    if the energetic-source control moves the take as much as the calm-source edit, the edit is not doing what
    FlowEdit claims (the difference of the two source conditions)."""
    summary = probe.get("summary") or {}
    ctrl = "FE_ener_ctrl__t0.4__cfg2"
    matched = "FE_calm__t0.4__cfg2"
    winner = ((probe.get("winners") or {}).get("FE_calm") or {}).get("config")
    keys = ("made", "tier", "selection_score", "median_arousal", "median_arousal_transfer", "median_f0_corr_vs_0a",
            "median_cos_centroid", "median_cer", "defect_takes")
    rows = {name: {k: (summary.get(cid) or {}).get(k) for k in keys} | {"config": cid}
            for name, cid in (("FE_calm_matched", matched), ("FE_calm_winner", winner), ("FE_ener_ctrl", ctrl)) if cid}
    per_line = {}
    takes = probe.get("takes") or {}
    for lk in PROBE_LINES:
        a, b = takes.get(f"{lk}__{matched}") or {}, takes.get(f"{lk}__{ctrl}") or {}
        per_line[lk] = {"FE_calm_arousal": a.get("arousal"), "FE_ener_ctrl_arousal": b.get("arousal"),
                        "FE_calm_f0_corr": a.get("f0_corr_vs_0a"), "FE_ener_ctrl_f0_corr": b.get("f0_corr_vs_0a"),
                        "FE_calm_cos": a.get("cos_centroid"), "FE_ener_ctrl_cos": b.get("cos_centroid")}
    return {"arms": rows, "per_line": per_line}


# --- report ----------------------------------------------------------------------------------------------------------
def _f(value: Any, digits: int = 3) -> str:
    v = num(value)
    return "—" if v is None else f"{v:.{digits}f}"


def _pct(value: Any) -> str:
    v = num(value)
    return "—" if v is None else f"{100 * v:.0f}%"


def build_report(donors: Mapping[str, Any], source: Mapping[str, Any], probe: Mapping[str, Any],
                 full: Mapping[str, Any], score: Mapping[str, Any], pack: Mapping[str, Any] | None) -> dict[str, Any]:
    return {"wave": "0I", "seed": SEED, "donors": donors.get("heroes"), "equiv": source.get("equiv"),
            "selection_rule": SELECTION_RULE, "probe_summary": probe.get("summary"), "winners": probe.get("winners"),
            "full_new_takes": full.get("new_takes"), "summary": score.get("summary"),
            "falsification": falsification(probe),
            "lines": {lk: {arm: {k: t.get(k) for k in ("error", "config", "seconds", "cer", "arousal",
                                                       "arousal_transfer", "f0_corr_vs_0a", "cos_centroid", "cos_m7",
                                                       "cos_seed", "delta_arousal_vs_m7", "delta_arousal_vs_seed",
                                                       "delta_gigaam_angry_vs_m7", "delta_gigaam_angry_vs_seed",
                                                       "voiced_ratio", "rms_dbfs", "stress_errors", "defects",
                                                       "overflow_budget", "source_wav")}
                           for arm, t in line["takes"].items()}
                      for lk, line in (score.get("lines") or {}).items()},
            "pack": pack}


def render_markdown(report: Mapping[str, Any]) -> str:
    out = ["# Wave 0I: zero-training ODE surgery inside ESpeech", ""]
    eq = report.get("equiv") or {}
    out += ["## Sampler check", "",
            f"`equiv_check` (native `DirectF5Synthesizer` vs the hand-written loop, same seed and length): "
            f"max |wave diff| {_f(eq.get('max_abs_wav_diff'), 6)}, RMS diff {_f(eq.get('rms_diff'), 6)} -> "
            f"{'OK' if eq.get('ok') else 'FAILED'}.", ""]
    out += ["## Donors", "", "| hero | sex | hero F0 | donor | dst (manifest) | dst (measured) | energetic shift st | "
            "gap | rule |", "|---|---|---|---|---|---|---|---|---|"]
    for hero, d in (report.get("donors") or {}).items():
        out.append(f"| {hero} | {d['sex']} | {_f(d['hero_f0_hz'], 1)} | {d['donor_id']} | {_f(d['delta_st'], 2)} | "
                   f"{_f(d.get('delta_st_measured'), 2)} | {_f(d.get('energetic_shift_st'), 2)} | "
                   f"{_f(d['manifest_gap'])} | {d['rule']} |")
    out += ["", "## Probe (6 lines x 12 configs)", "", report.get("selection_rule", ""), "",
            "| config | made | tier | score | transfer | f0 corr | arousal | cos | CER | defects |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for cid, s in (report.get("probe_summary") or {}).items():
        out.append(f"| {cid} | {s['made']}/{s['lines']} | {s['tier']} | {_f(s['selection_score'])} | "
                   f"{_f(s['median_arousal_transfer'])} | {_f(s['median_f0_corr_vs_0a'])} | {_f(s['median_arousal'])} |"
                   f" {_f(s['median_cos_centroid'])} | {_f(s['median_cer'])} | {s['defect_takes']} |")
    out += ["", "Winners: " + ", ".join(f"{f} = `{w['config']}` (tier {w['tier']}{', fallback' if w['fallback'] else ''})"
                                         for f, w in (report.get("winners") or {}).items()), ""]
    out += ["## All 17 lines", "",
            "| arm | made | cos | cos M7 | cos seed | arousal | d vs M7 | d vs seed | transfer | f0 corr | GigaAM angry d "
            "M7 / seed | voiced | RMS | CER | stress (homograph) | defects | overflows |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, s in (report.get("summary") or {}).items():
        out.append(f"| {arm} | {s['made']}/{s['lines']} | {_f(s['median_cos_centroid'])} | {_f(s['median_cos_m7'])} | "
                   f"{_f(s['median_cos_seed'])} | {_f(s['median_arousal'])} | {_f(s['median_delta_arousal_vs_m7'])} | "
                   f"{_f(s['median_delta_arousal_vs_seed'])} | {_f(s['median_arousal_transfer'])} | "
                   f"{_f(s['median_f0_corr_vs_0a'])} | {_f(s['median_delta_gigaam_angry_vs_m7'])} / "
                   f"{_f(s['median_delta_gigaam_angry_vs_seed'])} | {_f(s['median_voiced_ratio'])} | "
                   f"{_f(s['median_rms_dbfs'], 1)} | {_f(s['median_cer'])} | {s['stress_errors_total']} "
                   f"({s['homograph_stress_errors']}/{s['homograph_made']}) | {len(s['defect_takes'])} | "
                   f"{len(s['overflow_takes'])} |")
    out += ["", "## Per hero (median arousal / transfer / cos / CER)", ""]
    arms = list((report.get("summary") or {}).keys())
    out += ["| hero | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for hero in HERO_SCENES:
        cells = []
        for arm in arms:
            s = ((report["summary"][arm].get("by_hero") or {}).get(hero)) or {}
            cells.append(f"{_f(s.get('median_arousal'), 2)} / {_f(s.get('median_arousal_transfer'), 2)} / "
                         f"{_f(s.get('median_cos_centroid'), 2)} / {_f(s.get('median_cer'), 2)}")
        out.append(f"| {hero} | " + " | ".join(cells) + " |")
    fals = report.get("falsification") or {}
    out += ["", "## Falsification: FE_calm vs FE_ener_ctrl (probe lines)", "",
            "| arm | config | transfer | f0 corr | arousal | cos | CER |", "|---|---|---|---|---|---|---|"]
    for name, s in (fals.get("arms") or {}).items():
        out.append(f"| {name} | {s.get('config')} | {_f(s.get('median_arousal_transfer'))} | "
                   f"{_f(s.get('median_f0_corr_vs_0a'))} | {_f(s.get('median_arousal'))} | "
                   f"{_f(s.get('median_cos_centroid'))} | {_f(s.get('median_cer'))} |")
    pack = report.get("pack") or {}
    out += ["", "## Blind pack", ""]
    if pack.get("built"):
        out += [f"Arms: {', '.join(pack.get('arms') or [])}; groups: {len(pack.get('groups') or {})}.",
                f"Viewer: `{pack.get('viewer')}`"]
    else:
        out.append(f"Not built: {pack.get('reason') or 'pack stage not run'}")
    return "\n".join(out) + "\n"


def write_report(out_dir: Path, donors: Mapping[str, Any], source: Mapping[str, Any], probe: Mapping[str, Any],
                 full: Mapping[str, Any], score: Mapping[str, Any], pack: Mapping[str, Any] | None
                 ) -> dict[str, Any]:
    report = build_report(donors, source, probe, full, score, pack)
    save_json(out_dir / "report_0i.json", report)
    write_text_atomic(out_dir / "report_0i.md", render_markdown(report))
    return report


# --- stage 6: pack ---------------------------------------------------------------------------------------------------
def pack_arms(score: Mapping[str, Any], probe: Mapping[str, Any]) -> tuple[list[str], dict[str, str], bool]:
    """Up to ``PACK_MAX_ARMS`` non-broken families (every take made, median CER <= 0.05, at most one defect line,
    median cos_centroid >= 0.42) by the probe's selection score; with none, the best two (``fallback``)."""
    summary = score.get("summary") or {}
    winners = probe.get("winners") or {}
    ranked = sorted(FAMILIES, key=lambda f: -(num((winners.get(f) or {}).get("selection_score")) or -9.0))
    why: dict[str, str] = {}
    good = []
    for fam in ranked:
        s = summary.get(fam) or {}
        problems = []
        if s.get("made") != s.get("lines"):
            problems.append(f"made {s.get('made')}/{s.get('lines')}")
        cer, cos = num(s.get("median_cer")), num(s.get("median_cos_centroid"))
        if cer is None or cer > SEL_MAX_CER:
            problems.append(f"median CER {cer}")
        if len(s.get("defect_takes") or {}) > PACK_MAX_DEFECT_LINES:
            problems.append(f"{len(s['defect_takes'])} defect lines")
        if cos is None or cos < PACK_MIN_COS:
            problems.append(f"median cos {cos}")
        xfer = num(s.get("median_arousal_transfer"))
        if xfer is not None and xfer < PACK_MIN_TRANSFER:
            problems.append(f"median transfer {xfer} < {PACK_MIN_TRANSFER}")
        if problems:
            why[fam] = "; ".join(problems)
        else:
            good.append(fam)
    if good:
        return good[:PACK_MAX_ARMS], why, False
    return ranked[:2], why, True


def extra_leaks(pack_dir: Path, public_texts: Iterable[str]) -> list[str]:
    found = w0d.find_leaks(pack_dir, public_texts)
    pattern = re.compile("|".join(rf"(?<![A-Za-z0-9]){re.escape(w)}(?![A-Za-z0-9])"
                                  for w in sorted(EXTRA_LEAK_WORDS, key=len, reverse=True)), re.IGNORECASE)
    blob = json.dumps(json.loads((pack_dir / "blind_pack.json").read_text(encoding="utf-8")), ensure_ascii=False)
    for public in sorted({t for t in public_texts if t}, key=len, reverse=True):
        blob = blob.replace(json.dumps(public, ensure_ascii=False)[1:-1], " ")
    found += [f"blind_pack.json: {m.group(0)}" for m in pattern.finditer(blob)]
    for path in pack_dir.rglob("*"):
        if path.name != "key.json":
            rel = path.relative_to(pack_dir).as_posix()
            found += [f"file {rel}: {m.group(0)}" for m in pattern.finditer(rel)]
    return found


def stage_pack(out_dir: Path, selection: Mapping[str, Any], prep: Mapping[str, Any],
               characters: Mapping[str, Mapping[str, Any]], w0d_dir: Path, score: Mapping[str, Any],
               probe: Mapping[str, Any], seed: int = 42, force: bool = False,
               finisher: Callable[..., Any] | None = None,
               video_cutter: Callable[[Path, float, float, Path], None] = w0d.cut_video) -> dict[str, Any]:
    """``pack.json`` + ``blind_pack/`` built as 0D / 0H build theirs (the voice at -18 LUFS over the original ducked,
    the scene at -16 LUFS, 0D ``orig.wav`` / ``scene.mp4`` reused); leaks and duplicates checked."""
    from ui.blind_listen import ManifestGroup, ManifestVariant, check_duplicates, write_pack_manifest

    pack_dir, src_dir, path = out_dir / "blind_pack", out_dir / "pack_src", out_dir / "pack.json"
    if path.is_file() and (pack_dir / "blind_pack.json").is_file() and not force:
        log.info("pack: %s exists, kept", pack_dir)
        return load_json(path)
    if pack_dir.exists():
        backup = out_dir / f"blind_pack_backup_{time.strftime('%Y%m%d_%H%M%S')}"
        pack_dir.rename(backup)
        log.warning("pack: existing blind_pack preserved in %s", backup)
    arms, why, fallback = pack_arms(score, probe)
    if fallback:
        log.warning("pack: no Wave 0I arm passes the non-broken filter (%s); packing the best two anyway", why)
    by_id = {s["id"]: s for s in selection["scenes"]}
    skipped: dict[str, str] = {}
    groups: list[Any] = []
    group_map: dict[str, Any] = {}
    public: set[str] = set()
    for scene in w0d.mixed_order([by_id[sid] for sid, _ in PACK_SCENES], seed):
        sid = scene["id"]
        takes = score["lines"][sid]["takes"]
        voices: dict[str, Path] = {}
        infos: dict[str, Mapping[str, Any]] = {}
        for arm in (M7_ARM, *arms):
            entry = takes.get(arm) or {}
            if entry.get("error") or not entry.get("source_wav") or not Path(entry["source_wav"]).is_file():
                continue
            if arm != M7_ARM and entry.get("defects"):
                skipped[f"{sid}:{arm}"] = f"defects {entry['defects']}"
                continue
            voices[arm], infos[arm] = Path(entry["source_wav"]), entry
        if M7_ARM not in voices or len(voices) < 2:
            skipped[sid] = f"only {list(voices)} usable"
            continue
        character = characters[scene["character_id"]]
        line = prep["scenes"][sid]
        show = prep["shows"][scene["show"]]
        win_start, win_end = float(line["win_start"]), float(line["win_end"])
        folder, old = src_dir / sid, w0d_dir / "pack_src" / sid
        episode_audio = Path(show["episode"]) / "audio.wav"
        if episode_audio.is_file():
            bed, bed_rate = w0b.read_span(episode_audio, win_start, win_end)
            bed_note = "episode audio.wav"
        else:
            bed, bed_rate = w0b.read_span(old / "orig.wav", 0.0, 1e9)
            bed_note = "0D orig.wav (episode audio missing)"
        bed = w0b.resample(bed, bed_rate, w0d.PACK_RATE)
        original = old / "orig.wav"
        if not original.is_file():
            original = folder / "orig.wav"
            w0b.write_wav(original, w0b.to_loudness(bed, w0d.PACK_RATE, w0d.ORIG_LUFS, finisher), w0d.PACK_RATE,
                          "PCM_16")
        variants = []
        for arm, wav in voices.items():
            voice, rate = w0b.read_span(wav, 0.0, 1e9)
            voice = w0b.to_loudness(w0b.resample(voice, rate, w0d.PACK_RATE), w0d.PACK_RATE, w0d.VOICE_LUFS, finisher)
            mixed, _ = w0b.scene_mix(bed, voice, float(line["onset_s"]), w0d.PACK_RATE)
            mix = folder / f"{w0b.slug(arm)}.wav"
            w0b.write_wav(mix, w0b.to_loudness(mixed, w0d.PACK_RATE, w0d.SCENE_LUFS, finisher), w0d.PACK_RATE,
                          "PCM_16")
            info = {k: infos[arm].get(k) for k in PACK_INFO_KEYS if k in infos[arm]}
            variants.append(ManifestVariant(name=arm, file=mix, description=ARM_DESCRIPTIONS[arm],
                                            facets={"arm": arm}, info=w0b.finite(info)))
        video = old / "scene.mp4"
        if not video.is_file():
            source_video = Path(str(show.get("video") or ""))
            video = folder / "scene.mp4"
            if show.get("video") and source_video.is_file():
                video_cutter(source_video, win_start, win_end - win_start, video)
        group_id = f"g{len(groups) + 1:02d}"
        title, text = w0d.scene_caption(scene, character)
        public.update({scene["text_en"], w0d.plain_ru(scene["text_ru"]), str(scene.get("scene_note") or ""),
                       character["name"], character["show_title"], title, text})
        groups.append(ManifestGroup(id=group_id, variants=variants, title=title, text=text,
                                    references=[("Оригинал (английский)", original)],
                                    video=video if video.is_file() else None,
                                    facets={"show": scene["show"], "emotion": scene["emotion"],
                                            "character": character["name"]}, sync=True))
        group_map[group_id] = {"scene": sid, "emotion": scene["emotion"], "show": scene["show"],
                               "character": scene["character_id"], "arms": list(voices),
                               "configs": {a: infos[a].get("config") for a in voices if a != M7_ARM},
                               "window": [win_start, win_end], "video": video.is_file(), "bed": bed_note}
    if not groups:
        raise RuntimeError("no scene has two usable variants: nothing to listen to")
    write_pack_manifest(pack_dir, PACK_TITLE, groups, description=PACK_DESCRIPTION, mode="comparison",
                        tags=list(PACK_TAGS), seed=seed, copy_files=True, allow_duplicates=False)
    write_text_atomic(pack_dir / "README.txt", w0g.readme_text(len(groups)))
    leaks = extra_leaks(pack_dir, public)
    if leaks:
        raise RuntimeError("the blind pack leaks variant names: " + "; ".join(leaks[:10]))
    duplicates = check_duplicates(pack_dir, decode_audio=True)
    if not duplicates["ok"]:
        raise RuntimeError(f"the blind pack has duplicate variants: {json.dumps(duplicates, ensure_ascii=False)}")
    rel = pack_dir.relative_to(REPO_ROOT) if pack_dir.is_relative_to(REPO_ROOT) else pack_dir
    report = {"built": True, "pack_dir": str(pack_dir), "seed": seed, "arms": arms, "arms_fallback": fallback,
              "arms_rejected": why, "groups": group_map, "skipped": skipped, "duplicates_ok": True, "leaks": [],
              "viewer": f"subs_env/bin/python -m ui.blind_listen {rel}"}
    save_json(path, report)
    return load_json(path)


# --- dry run and CLI -------------------------------------------------------------------------------------------------
def dry_run(selection_path: Path, out_dir: Path, w0d_dir: Path, w0g_dir: Path) -> list[str]:
    """What a run would do, from the files only (no model, nothing written); problems start with ``MISSING``."""
    lines = [f"out dir: {out_dir} ({'exists' if out_dir.exists() else 'will be created'})"]

    def check(name: str, path: Path, missing: str = "MISSING") -> bool:
        lines.append(f"{'ok' if path.exists() else missing}: {name} ({path})")
        return path.exists()

    check("f5_env python", REPO_ROOT / "f5_env" / "bin" / "python")
    check("0I worker", WORKER_FILE)
    try:
        import parselmouth  # noqa: F401

        lines.append("ok: parselmouth importable (F0 curves)")
    except ImportError:
        lines.append("MISSING: parselmouth (praat-parselmouth) in subs_env")
    check("local donor manifest", MANIFEST)
    for name in ("prepare", "calm"):
        check(f"0D {name}.json", w0d_dir / f"{name}.json")
    check("0G espeech.json (homograph M7_calm takes)", w0g_dir / "espeech.json", "note (homograph M7_calm missing)")
    if not selection_path.is_file():
        return [*lines, f"MISSING: selection {selection_path}"]
    if not MANIFEST.is_file() or not all((w0d_dir / f"{n}.json").is_file() for n in ("prepare", "calm")):
        return lines
    try:
        selection = w0d.validate_selection(load_json(selection_path))
        prep, calm = load_json(w0d_dir / "prepare.json"), load_json(w0d_dir / "calm.json")
        characters = w0d.build_characters(selection, prep, calm)
        lines_ = w0g.hero_lines(prep, selection)
        job = base_job(characters, "cuda")
        lines.append(f"ok: job model {job['model']}, nfe {job['nfe']}, prefix {job['prefix']!r}, slack "
                     f"{job['slack_s']} s, seed {SEED}")
        donors = plan_donors(characters, load_json(MANIFEST))
    except (w0d.SelectionError, SystemExit, KeyError, RuntimeError) as exc:
        return [*lines, f"MISSING: {exc}"]
    for hero, d in donors.items():
        check(f"{hero} calm_ru_wav", Path(d["hero_ref_wav"]))
        lines.append(f"{'ok' if d['hero_ref_text'] else 'MISSING'}: {hero} calm_ru_text")
        lines.append(f"ok: {hero} ({d['sex']}, F0 {_f(d['hero_f0_hz'], 1)} Hz) <- donor {d['donor_id']} "
                     f"(calm F0 {_f(d['donor_f0_calm_manifest'], 1)} Hz, dst {_f(d['delta_st'], 2)}, gap "
                     f"{_f(d['manifest_gap'])}; {d['rule']})")
        for kind in ("calm", "ener"):
            wav = Path(d[f"donor_{kind}_wav"])
            check(f"  donor {kind} wav", wav)
            txt = wav.with_suffix(".txt")
            ok = bool(d[f"donor_{kind}_text"]) and txt.is_file()
            lines.append(f"{'ok' if ok else 'MISSING'}: donor {kind} transcript ({txt.name}: "
                         f"{d[f'donor_{kind}_text'][:60]!r})")
    by_key = {line["line_key"]: line for line in lines_}
    for lk in PROBE_LINES:
        lines.append(f"{'ok' if lk in by_key else 'MISSING'}: probe line {lk}")
    for line in lines_:
        src = w0h.m7_source(line, w0d_dir, w0g_dir, {})
        if src is not None and src.is_file():
            lines.append(f"ok: {line['line_key']} M7_calm ({src})")
        else:
            lines.append(f"{'MISSING' if line['scene'] else 'note'}: {line['line_key']} M7_calm "
                         f"({src or 'no 0G take'})")
    for sid, _ in PACK_SCENES:
        lines.append(f"{'ok' if sid in by_key else 'MISSING'}: pack scene {sid}")
        check(f"pack {sid} 0D scene.mp4", w0d_dir / "pack_src" / sid / "scene.mp4", "note (re-cut or no video)")
    n = len(lines_)
    lines.append(f"plan: donors (4 pairs, F0 measured); source (1 equiv_check + {2 * n} takes: 0A_src + M7_seed with "
                 f"mels, {n} curve files, one worker run); probe ({len(PROBE_LINES)} lines x {len(probe_configs())} "
                 f"configs = {len(PROBE_LINES) * len(probe_configs())} takes, one worker run); full "
                 f"({len(FAMILIES)} winners x {n - len(PROBE_LINES)} lines = {len(FAMILIES) * (n - len(PROBE_LINES))}"
                 f" new takes); score ({n} lines x {len(SCORE_ARMS)} arms); blind pack of {len(PACK_SCENES)} scenes "
                 f"(M7_calm + up to {PACK_MAX_ARMS} arms)")
    for name in ("donors.json", "source.json", "probe.json", "full.json", "score.json", "report_0i.json",
                 "pack.json"):
        lines.append(f"stage file {name}: {'exists (kept unless --force)' if (out_dir / name).is_file() else 'to do'}")
    return lines


def run(out_dir: Path, selection: Mapping[str, Any], *, scorer: Any, w0d_dir: Path, w0g_dir: Path,
        device: str = "cuda", seed: int = 42, stop_after: str | None = None, force: bool = False) -> dict[str, Any]:
    """Every stage in order (each kept when its file is there). Returns the stage results reached."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prep, calm = load_json(w0d_dir / "prepare.json"), load_json(w0d_dir / "calm.json")
    characters = w0d.build_characters(selection, prep, calm)
    lines = w0g.hero_lines(prep, selection)
    done: dict[str, Any] = {}
    try:
        done["donors"] = stage_donors(out_dir, characters, force)
        if stop_after == "donors":
            return done
        done["source"] = stage_source(out_dir, lines, characters, done["donors"], scorer, device, force)
        if stop_after == "source":
            return done
        done["probe"] = stage_probe(out_dir, lines, characters, done["donors"], done["source"], scorer, device, force)
        if stop_after == "probe":
            return done
        done["full"] = stage_full(out_dir, lines, characters, done["donors"], done["source"], done["probe"], scorer,
                                  device, force)
        if stop_after == "full":
            return done
        done["score"] = stage_score(out_dir, lines, characters, w0d_dir, w0g_dir, done["source"], done["full"],
                                    scorer, force)
    finally:
        scorer.close()
    old_pack = load_json(out_dir / "pack.json") if (out_dir / "pack.json").is_file() and not force else None
    done["report"] = write_report(out_dir, done["donors"], done["source"], done["probe"], done["full"], done["score"],
                                  old_pack)
    if stop_after == "score":
        return done
    done["pack"] = stage_pack(out_dir, selection, prep, characters, w0d_dir, done["score"], done["probe"], seed, force)
    done["report"] = write_report(out_dir, done["donors"], done["source"], done["probe"], done["full"], done["score"],
                                  done["pack"])
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selection", type=Path, default=w0g.DEFAULT_SELECTION, help="0D scene selection")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--w0d-dir", type=Path, default=w0g.W0D_DIR, help="the Wave 0D results (read only)")
    parser.add_argument("--w0g-dir", type=Path, default=W0G_DIR, help="the Wave 0G results (read only)")
    parser.add_argument("--device", default="cuda", help="device of the scorer and ESpeech")
    parser.add_argument("--seed", type=int, default=42, help="order and letters of the blind pack")
    parser.add_argument("--stop-after", choices=STAGES, help="stop after this stage")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs and print the plan, write nothing")
    parser.add_argument("--force", action="store_true", help="redo the stages whose results exist")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out_dir, selection_path = args.out_dir.expanduser().resolve(), args.selection.expanduser().resolve()
    w0d_dir, w0g_dir = args.w0d_dir.expanduser().resolve(), args.w0g_dir.expanduser().resolve()
    for name, inp in (("--w0d-dir", w0d_dir), ("--w0g-dir", w0g_dir), ("donor library", LOCAL_DONORS_DIR.resolve()),
                      ("--selection", selection_path.parent)):
        if overlaps(out_dir, inp):
            parser.error(f"--out-dir ({out_dir}) must not overlap {name} ({inp})")
    if args.dry_run:
        lines = dry_run(selection_path, out_dir, w0d_dir, w0g_dir)
        print("\n".join(lines))
        return 1 if any(line.startswith("MISSING") for line in lines) else 0
    selection = w0d.load_selection(selection_path)
    done = run(out_dir, selection, scorer=w0ci.Scorer0C(args.device), w0d_dir=w0d_dir, w0g_dir=w0g_dir,
               device=args.device, seed=args.seed, stop_after=args.stop_after, force=args.force)
    if "report" in done:
        log.info("report: %s", out_dir / "report_0i.md")
    if "pack" in done:
        log.info("pack: %s", done["pack"].get("viewer") or done["pack"].get("reason"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
