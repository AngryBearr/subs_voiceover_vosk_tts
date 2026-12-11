"""Milestone 8, Wave 0M: expressive voice conversion of the final Wave 0L takes into the hero's own timbre.

    subs_env/bin/python -m research.exp_m8_w0m_final_vc
        [--w0l-dir ~/subs_voiceover_shared/output/exp_m8_w0l_multimood]
        [--out-dir ~/subs_voiceover_shared/output/exp_m8_w0m_final_vc]
        [--arms VC_SeedF0,VC_SeedV1,VC_OpenVoice] [--pack-arms ...] [--device cuda] [--seed 42]
        [--stop-after convert|score|pack] [--force] [--dry-run]

Question: Wave 0L's ``Actor_multimood`` takes (ESpeech cloning a real Russian studio actor's emotional clip) carry
the emotion but speak in the actor's voice. Can a voice converter, run on the FINISHED take with the hero's calm
Russian clone (``calm_ru_wav``) as the target, put the hero's timbre back while keeping the acting? Three converters,
each in its own pinned environment (one subprocess per arm, one GPU, run one after the other):

- ``VC_SeedF0``: Seed-VC 44.1 kHz F0-conditioned DiT (singing / expressive model), 35 steps, cfg 0.7, fp16, no
  automatic F0 adjust; a per-hero ``semi_tone_shift`` from the register gap (hero calm F0 vs actor neutral F0),
  with one documented override (Rick: +4 instead of +8, see ``SHIFT_OVERRIDES``).
- ``VC_SeedV1``: Seed-VC v1 22.05 kHz speech DiT, no F0 conditioning, 25 steps, cfg 0.7, fp16.
- ``VC_OpenVoice``: OpenVoice v2 ``ToneColorConverter`` (normalizing flow, ``tau`` 0.3); the source tone colour from
  the source clip itself, the target from the hero's ``calm_ru_wav``.

``M7_calm`` and ``Actor_multimood`` are the anchors: their Wave 0L scores and scene mixes are reused as they are
(Wave 0L's folder is only read, never written). Stages (each result kept in ``--out-dir``; ``--force`` redoes):

1. ``convert`` -> ``vc.json``: the 14 Wave 0L source takes prepared once (``vc_in/``: 24 kHz mono, -3 dBFS peak,
   10 ms fades), converted per arm (``vc/raw/<arm>/``, per-clip cache by source + target + params + shift), then
   resampled to 24 kHz, trimmed by the production post-chain (whispers with Wave 0L's soft -55 dBFS edges and no
   pause cutting), drift-checked, and fitted into the line's window with ``atempo`` (cap 1.35) as the last step
   (``vc/final/<arm>/``). Final WAVs are not loudness-normalized.
2. ``score`` -> ``score.json`` + ``report_0m.json`` / ``report_0m.md``: every VC clip scored with Wave 0L's scorer
   (``Scorer0C`` + ``w0f.score_take``), identity cosines (hero / actor / the line's ``M7_calm`` take), emotion and
   pitch deltas against ``M7_calm`` and the source, F0-contour correlation to the source, and the pre-registered
   gates on the 9 emotional scenes (+ 4 homograph lines for stress); the neutral ``g18`` is a separate control.
3. ``pack`` -> ``pack.json`` + ``blind_pack/``: the 9 emotional scenes, ``M7_calm`` + ``Actor_multimood`` (Wave 0L
   mixes) + every usable VC arm mixed the same way (-18 LUFS voice over the episode ducked 12 dB, -16 LUFS scene).
   An existing ``blind_pack`` is renamed to a backup, never deleted. Viewer:
   ``subs_env/bin/python -m ui.blind_listen <out>/blind_pack``.

``--dry-run`` only checks the inputs and prints the register shifts and the plan: no model is loaded, nothing is
downloaded, no file or folder is written.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from research import exp_m8_w0a_espeech as w0a
from research import exp_m8_w0b_xvoice as w0b
from research import exp_m8_w0c_fish as w0cf
from research import exp_m8_w0c_indextts as w0ci
from research import exp_m8_w0d_blind as w0d
from research import exp_m8_w0f_whisper as w0f
from research import exp_m8_w0g_ref_factory as w0g
from research import exp_m8_w0k_showdown as w0k
from research import exp_m8_w0l_multimood as w0l
from stt.runner import REPO_ROOT, load_json
from utils.atomic_io import write_text_atomic

log = logging.getLogger("research.exp_m8_w0m_final_vc")

STAGES: tuple[str, ...] = ("convert", "score", "pack")
SHARED = w0g.SHARED
DEFAULT_W0L = SHARED / "output" / "exp_m8_w0l_multimood"
DEFAULT_OUT = SHARED / "output" / "exp_m8_w0m_final_vc"
SEEDVC_DIR = SHARED / "tmp_seedvc"
OPENVOICE_DIR = SHARED / "tmp_openvoice"
DEFAULT_SEEDVC_PYTHON = SEEDVC_DIR / "venv" / "bin" / "python"
DEFAULT_SEEDVC_REPO = SEEDVC_DIR / "repo"
DEFAULT_OPENVOICE_PYTHON = OPENVOICE_DIR / "venv" / "bin" / "python"
DEFAULT_OPENVOICE_REPO = OPENVOICE_DIR / "repo"
SEEDVC_SHA = "51383efd921027683c89e5348211d93ff12ac2a8"  # the commit verified in the smoke tests
OPENVOICE_SHA = "74a1d147b17a8c3092dd5430504bd83ef6c7eb23"  # the commit verified in the smoke tests
OPENVOICE_CONVERTER_DIR = OPENVOICE_DIR / "checkpoints_v2" / "converter"
OPENVOICE_HF_CACHE = OPENVOICE_DIR / "hf_cache"

# --- arms -------------------------------------------------------------------------------------------------------------
ANCHORS: tuple[str, ...] = ("M7_calm", "Actor_multimood")
VC_ARMS: tuple[str, ...] = ("VC_SeedF0", "VC_SeedV1", "VC_OpenVoice")
ARM_ENGINE: dict[str, str] = {"VC_SeedF0": "seedvc", "VC_SeedV1": "seedvc", "VC_OpenVoice": "openvoice"}
ARM_PARAMS: dict[str, dict[str, Any]] = {
    "VC_SeedF0": {**w0g.SEEDVC_PARAMS["seedvc_v1"], "f0_condition": True, "auto_f0_adjust": False,
                  "diffusion_steps": 35, "inference_cfg_rate": 0.7, "fp16": True},
    "VC_SeedV1": {**w0g.SEEDVC_PARAMS["seedvc_v1"], "f0_condition": False, "auto_f0_adjust": False,
                  "semi_tone_shift": 0, "diffusion_steps": 25, "inference_cfg_rate": 0.7, "fp16": True},
    "VC_OpenVoice": {"tau": 0.3, "src_se": "the source clip itself", "tgt_se": "the hero's calm_ru_wav",
                     "message": None},
}
SHIFT_ARMS: frozenset[str] = frozenset({"VC_SeedF0"})  # the only arm that takes a semi_tone_shift
ARM_DESCRIPTIONS: dict[str, str] = {
    "M7_calm": w0l.ARM_DESCRIPTIONS["M7_calm"],
    "Actor_multimood": w0l.ARM_DESCRIPTIONS["Actor_multimood"],
    "VC_SeedF0": "Actor_multimood take -> Seed-VC 44.1 kHz F0-conditioned DiT (35 steps, per-hero semitone shift) "
                 "into the hero's calm_ru_wav timbre",
    "VC_SeedV1": "Actor_multimood take -> Seed-VC v1 22.05 kHz speech DiT (25 steps) into the hero's calm_ru_wav "
                 "timbre",
    "VC_OpenVoice": "Actor_multimood take -> OpenVoice v2 ToneColorConverter (tau 0.3, source SE from the clip) "
                    "into the hero's calm_ru_wav timbre",
}
VC_SEED = 1001
VC_RATE = w0g.SEEDVC_RATE  # 24 kHz: the source prep and the post-VC rate (the production take rate)
# Rick: the calm_ru_wav register gap says +7.59 st (+8), which would push the angry g16 take to ~331 Hz falsetto;
# Rick's own M7_calm takes speak at a median +4 st above the actor's Actor_calm takes, so +4 is used instead.
SHIFT_OVERRIDES: dict[str, dict[str, Any]] = {
    "survivor__S13": {"shift": 4, "expected_raw": 8,
                      "reason": "calm_ru_wav gap +7.59 st (+8) would push angry g16 to ~331 Hz falsetto; Rick's "
                                "M7_calm takes speak at a median +4 st above Actor_calm"},
}

# --- lines, scenes ----------------------------------------------------------------------------------------------------
EMOTIONAL_SCENES: tuple[str, ...] = tuple(s.id for s in w0l.SCENES if s.mood != "neutral")
CONTROL_SCENES: tuple[str, ...] = tuple(s.id for s in w0l.SCENES if s.mood == "neutral")  # g18
WHISPER_SCENES: tuple[str, ...] = tuple(s.id for s in w0l.SCENES if s.mood == "whisper")
VOICED_SCENES: tuple[str, ...] = tuple(s for s in EMOTIONAL_SCENES if s not in WHISPER_SCENES)
ANGRY_SCENES: tuple[str, ...] = tuple(s.id for s in w0l.SCENES if s.mood == "angry")
EXPECTED_LINES = len(w0l.SCENES) + len(w0l.HOMOGRAPHS)  # 14

# --- post-VC checks ---
DRIFT_ABS_S, DRIFT_REL = 0.08, 0.03
WHISPER_OVERTRIM = 0.5  # a whisper losing more than this share of its raw length to the trim
F0_JUMP_ST = 7.0
F0_CORR_MIN_FRAMES = 20
F0_RATE = 16_000

# --- gates (pre-registered) ---
GATE_CER_MARGIN = 0.02
GATE_SCENE_CER = 0.10
GATE_COS_MEAN, GATE_COS_MIN = 0.55, 0.45
GATE_AROUSAL = -0.05
GATE_GIGA_ANGRY = 0.70
GATE_F0_CORR = 0.70
GATE_WHISPER_VOICED = 0.05
PACK_MAX_CER = 0.25

# --- blind pack ---
PACK_TITLE = "Эмоции в озвучке: слепое сравнение (голос героя поверх актёра)"
PACK_LEAK_WORDS: tuple[str, ...] = w0l.EXTRA_LEAK_WORDS + ("0M", "VC", "seedvc", "seed-vc", "openvoice", "v1", "v2",
                                                           "f0", "convert", "timbre")
EXTRA_KEYS: tuple[str, ...] = ("cos_m7", "delta_arousal_vs_src", "delta_voiced_vs_src", "f0_shift_st_vs_src",
                               "f0_corr", "voicing_agreement", "f0_common_frames", "semi_tone_shift", "src_s", "raw_s",
                               "pre_fit_s", "raw_drift_s", "drift_s", "fitted", "fit_tempo", "audio_defects")
REPORT_KEYS: tuple[str, ...] = w0l.REPORT_KEYS + EXTRA_KEYS


def save_json(path: Path, data: Any) -> None:
    w0l.save_json(path, data)


def _num(value: Any) -> float | None:
    return w0b.num(value)


# --- inputs from Wave 0L ----------------------------------------------------------------------------------------------
def load_w0l(w0l_dir: Path) -> dict[str, Any]:
    """Wave 0L's ``synth.json``, ``score.json`` and ``pack.json`` (read only)."""
    return {name: load_json(w0l_dir / f"{name}.json") for name in ("synth", "score", "pack")}


def actor_neutral_wav(w0l_dir: Path, actor: str) -> Path:
    return w0l_dir / "refs" / f"{actor}_neutral.wav"


def build_lines(w0l_data: Mapping[str, Any], heroes: Mapping[str, Mapping[str, Any]], w0l_dir: Path
                ) -> list[dict[str, Any]]:
    """The 14 lines with their source (the Wave 0L ``Actor_multimood`` final take, ``Actor_calm`` for the neutral
    control by Wave 0L's passthrough), the line's ``M7_calm`` take and the target (the hero's ``calm_ru_wav``)."""
    takes = w0l_data["synth"]["takes"]
    lines = []
    for line in w0l_data["synth"]["lines"]:
        lk = line["line_key"]
        src = takes.get(f"{lk}__Actor_multimood") or {}
        m7 = takes.get(f"{lk}__M7_calm") or {}
        lines.append({k: line.get(k) for k in ("line_key", "kind", "scene", "hero", "actor", "mood", "text",
                                               "listen", "duration", "window_s")}
                     | {"src_wav": src.get("wav"), "src_arm": src.get("passthrough") or "Actor_multimood",
                        "src_error": src.get("error"), "m7_wav": m7.get("wav"),
                        "tgt_wav": heroes[line["hero"]]["calm_ru_wav"],
                        "actor_neutral_wav": str(actor_neutral_wav(w0l_dir, line["actor"]))})
    return lines


def f0_median(wav: Path) -> float | None:
    """Median F0 of a clip's speech (``stt.ref_quality.measure_speech_manner``, YIN at 16 kHz)."""
    from stt.ref_quality import measure_speech_manner

    audio, rate = w0b.read_span(wav, 0.0, 1e9)
    return _num(measure_speech_manner(audio, rate).get("f0_median_hz"))


def register_shifts(heroes: Mapping[str, Mapping[str, Any]], w0l_dir: Path) -> dict[str, dict[str, Any]]:
    """Per hero: the hero's calm F0, the cast actor's neutral F0, the exact gap in semitones, the rounded shift and
    the shift used (``SHIFT_OVERRIDES``)."""
    out: dict[str, dict[str, Any]] = {}
    for hid, hero in heroes.items():
        hero_f0 = f0_median(Path(hero["calm_ru_wav"]))
        actor_f0 = f0_median(actor_neutral_wav(w0l_dir, hero["actor"]))
        exact = None if not hero_f0 or not actor_f0 else 12 * math.log2(hero_f0 / actor_f0)
        raw = None if exact is None else int(round(exact))
        entry = {"hero": hid, "name": hero["name"], "actor": hero["actor"], "hero_calm_f0": hero_f0,
                 "actor_neutral_f0": actor_f0, "exact_st": None if exact is None else round(exact, 2),
                 "raw_shift": raw, "shift": raw, "override_reason": None}
        override = SHIFT_OVERRIDES.get(hid)
        if override:
            if raw != override["expected_raw"]:
                log.warning("register: %s raw shift %s differs from the documented %+d", hid, raw,
                            override["expected_raw"])
            entry.update(shift=override["shift"], override_reason=override["reason"])
        out[hid] = entry
    return out


def shift_for(arm: str, line: Mapping[str, Any], register: Mapping[str, Mapping[str, Any]]) -> int:
    if arm not in SHIFT_ARMS:
        return 0
    shift = register[line["hero"]]["shift"]
    if shift is None:
        raise RuntimeError(f"{line['line_key']}: no register shift for {line['hero']} (F0 not measured)")
    return int(shift)


# --- isolated workers -------------------------------------------------------------------------------------------------
# Seed-VC (cwd = the pinned repo): the structure of ``w0g.SEEDVC_CODE`` for its v1 branch, extended with per-item
# params (the F0 arm's semi_tone_shift changes per hero) and timing / VRAM. The model family (F0 44.1 kHz or v1
# 22.05 kHz) follows ``f0_condition`` at load time and is loaded once. The upstream file name
# (``vc_{src}_{tgt}_{length_adjust}_{steps}_{cfg}.wav``) carries neither F0 mode nor shift, so every clip is
# written into its own fresh temp folder and its single WAV moved into place.
SEEDVC_WORKER_CODE = r'''
import argparse, glob, json, os, random, shutil, sys, tempfile, time, traceback
repo = os.getcwd()
sys.path.insert(0, repo)
job = json.load(open(sys.argv[1], encoding="utf-8"))
dev = str(job.get("device") or "cuda")
if dev == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import soundfile as sf
import torch

if dev == "cpu" and torch.cuda.is_available():
    raise RuntimeError("CUDA unexpectedly visible with --device cpu")
if dev.startswith("cuda") and not torch.cuda.is_available():
    raise RuntimeError(f"CUDA unavailable for requested device {dev!r}")

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

started = time.time()
import inference as m  # sets HF_HUB_CACHE = ./checkpoints/hf_cache (cwd = repo)
base = dict(job["params"])
if dev == "cpu":
    base["fp16"] = False
args = argparse.Namespace(source=None, target=None, output=None, **base)
cached = m.load_models(args)
m.load_models = lambda _args: cached  # main() runs the upstream loop with the models loaded once
info = {"engine": "seedvc", "cuda": torch.cuda.is_available(), "torch": torch.__version__,
        "hf_hub_cache": os.environ.get("HF_HUB_CACHE"), "load_s": round(time.time() - started, 1)}
out = []
for item in job["items"]:
    rec = {"key": item["key"], "error": None}
    t0 = time.time()
    work = None
    try:
        seed_all(int(job["seed"]))
        os.makedirs(os.path.dirname(item["out_wav"]), exist_ok=True)
        work = tempfile.mkdtemp(prefix=".vc_", dir=os.path.dirname(item["out_wav"]))
        a = argparse.Namespace(**{**base, **item.get("params", {}), "source": item["source"],
                                  "target": item["target"], "output": work})
        sync(); t0 = time.time()
        m.main(a)
        sync()
        made = glob.glob(os.path.join(work, "*.wav"))
        if len(made) != 1:
            raise RuntimeError(f"expected one output WAV, got {len(made)}")
        rec["upstream_name"] = os.path.basename(made[0])
        os.replace(made[0], item["out_wav"])
        back = sf.info(item["out_wav"])
        rec.update(rate=int(back.samplerate), seconds=round(back.frames / back.samplerate, 3))
    except Exception as exc:
        rec["error"] = (type(exc).__name__ + ": " + str(exc))[:500]
        rec["trace"] = traceback.format_exc()[-1500:]
    finally:
        if work:
            shutil.rmtree(work, ignore_errors=True)
    rec["elapsed_s"] = round(time.time() - t0, 3)
    out.append(rec)
info["total_s"] = round(time.time() - started, 1)
if torch.cuda.is_available():
    info["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
tmp = sys.argv[2] + ".tmp"
json.dump({"info": info, "items": out}, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
os.replace(tmp, sys.argv[2])
'''

# OpenVoice v2 converter only (cwd = the repo), with minimal module stubs:
# the TTS text frontend is unused, and upstream ToneColorConverter forwards ``enable_watermark`` to a base
# ``__init__`` that rejects it, so a stub ``wavmark`` whose model is None makes ``add_watermark`` a no-op.
OPENVOICE_WORKER_CODE = r'''
import json, os, random, sys, time, traceback, types
repo = os.getcwd()
sys.path.insert(0, repo)
stub = types.ModuleType("openvoice.text"); stub.text_to_sequence = None
sys.modules["openvoice.text"] = stub
wm = types.ModuleType("wavmark"); wm.load_model = lambda: types.SimpleNamespace(to=lambda _d: None)
sys.modules["wavmark"] = wm
import numpy as np
import soundfile as sf
import torch
from openvoice.api import ToneColorConverter
job = json.load(open(sys.argv[1], encoding="utf-8"))

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

started = time.time()
conv = ToneColorConverter(job["config"], device=job["device"])
conv.load_ckpt(job["ckpt"])
assert conv.watermark_model is None
info = {"engine": "openvoice", "cuda": torch.cuda.is_available(), "torch": torch.__version__,
        "version": conv.version, "rate": conv.hps.data.sampling_rate,
        "hf_hub_cache": os.environ.get("HF_HUB_CACHE"), "load_s": round(time.time() - started, 1)}
targets = {}
out = []
for item in job["items"]:
    rec = {"key": item["key"], "error": None}
    t0 = time.time()
    tmp = item["out_wav"][:-4] + ".tmp.wav"
    try:
        seed_all(int(item.get("seed", job["seed"])))
        os.makedirs(os.path.dirname(item["out_wav"]), exist_ok=True)
        sync(); t0 = time.time()
        src_se = conv.extract_se([item["source"]])
        if item["target"] not in targets:
            targets[item["target"]] = conv.extract_se([item["target"]])
        conv.convert(item["source"], src_se, targets[item["target"]], output_path=tmp, tau=float(job["tau"]),
                     message=None)
        sync()
        os.replace(tmp, item["out_wav"])
        rec["src_tgt_se_cos"] = round(float(torch.nn.functional.cosine_similarity(
            src_se.flatten(), targets[item["target"]].flatten(), dim=0)), 4)
        back = sf.info(item["out_wav"])
        rec.update(rate=int(back.samplerate), seconds=round(back.frames / back.samplerate, 3))
    except Exception as exc:
        rec["error"] = (type(exc).__name__ + ": " + str(exc))[:500]
        rec["trace"] = traceback.format_exc()[-1500:]
        if os.path.exists(tmp):
            os.remove(tmp)
    rec["elapsed_s"] = round(time.time() - t0, 3)
    out.append(rec)
info["total_s"] = round(time.time() - started, 1)
if torch.cuda.is_available():
    info["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
tmp = sys.argv[2] + ".tmp"
json.dump({"info": info, "items": out}, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
os.replace(tmp, sys.argv[2])
'''


def worker_env(engine: str, repo: Path, device: str = "cuda") -> dict[str, str]:
    """``w0g.seedvc_env``: ``subs_env/bin`` first on ``PATH``, no ``PYTHONPATH``, Hugging Face downloads under the
    pinned tool folder (OpenVoice: ``tmp_openvoice/hf_cache``)."""
    env = w0g.seedvc_env(repo)
    if engine == "openvoice":
        env["HF_HUB_CACHE"] = str(OPENVOICE_HF_CACHE)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def run_worker(engine: str, job: Mapping[str, Any], work: Path, python: Path, repo: Path) -> dict[str, Any]:
    """One arm in its own isolated process (``python -I -c <code> job.json results.json``, cwd = the tool repo);
    the process exits afterwards, which frees all of its video memory."""
    code = SEEDVC_WORKER_CODE if engine == "seedvc" else OPENVOICE_WORKER_CODE
    work.mkdir(parents=True, exist_ok=True)
    job_path, out = work / "job.json", work / "results.json"
    write_text_atomic(job_path, json.dumps(job, ensure_ascii=False, indent=1))
    if out.is_file():
        out.unlink()
    dev = str(job.get("device") or "cuda")
    with (work / "worker.log").open("w", encoding="utf-8") as log_file:
        proc = subprocess.run([str(python), "-I", "-c", code, str(job_path), str(out)], cwd=str(repo),
                              env=worker_env(engine, repo, dev), stdout=log_file, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0 or not out.is_file():
        tail = (work / "worker.log").read_text(encoding="utf-8", errors="replace")[-800:]
        raise RuntimeError(f"{engine} worker failed ({proc.returncode}): {tail}")
    return dict(load_json(out))


# --- stage 1: convert -------------------------------------------------------------------------------------------------
def clip_key(line_key: str, arm: str) -> str:
    return f"{line_key}__{arm}"


def clip_identity(arm: str, line: Mapping[str, Any], shift: int) -> str:
    """What makes a converted clip: source, target, the arm's params and the semitone shift."""
    return json.dumps({"src": w0cf.ref_identity(str(line["src_wav"])), "tgt": w0cf.ref_identity(str(line["tgt_wav"])),
                       "params": ARM_PARAMS[arm], "semi_tone_shift": shift, "seed": VC_SEED},
                      ensure_ascii=False, sort_keys=True)


def seconds_of(path: Path) -> float:
    return round(float(w0d.audio_seconds(path) or 0.0), 3)


def finish_clip(arm: str, line: Mapping[str, Any], raw: Path, out_dir: Path, trim: Mapping[str, Any]
                ) -> dict[str, Any]:
    """The post-VC chain of one clip: 24 kHz, the production trim (``w0l.trim_for`` as for ``Actor_multimood``),
    drift check, window fit with ``atempo`` (last), levels of raw and final (no normalization)."""
    lk = line["line_key"]
    raw24 = out_dir / "vc" / "raw24" / arm / f"{lk}.wav"
    pre_fit = out_dir / "vc" / "pre_fit" / arm / f"{lk}.wav"
    final = out_dir / "vc" / "final" / arm / f"{lk}.wav"
    audio, rate = w0b.read_span(raw, 0.0, 1e9)
    w0b.write_wav(raw24, w0b.resample(audio, rate, VC_RATE), VC_RATE, subtype="FLOAT")
    arm_trim = w0l.trim_for("Actor_multimood", line, trim)
    w0a.postprocess(raw24, pre_fit, arm_trim)
    src_s, raw_s, pre_fit_s = seconds_of(Path(line["src_wav"])), seconds_of(raw24), seconds_of(pre_fit)
    defects: list[str] = []
    trim_removed = round(raw_s - pre_fit_s, 3)
    if line["mood"] == "whisper" and raw_s > 0 and trim_removed > WHISPER_OVERTRIM * raw_s:
        defects.append("whisper_overtrimmed")
    raw_drift, drift = round(raw_s - src_s, 3), round(pre_fit_s - src_s, 3)
    if abs(raw_drift) > max(DRIFT_ABS_S, DRIFT_REL * src_s):
        defects.append("duration_drift")
    limit = float(line["window_s"]) + w0cf.OVERFLOW_TOL_S
    tempo, over = 1.0, False
    if pre_fit_s > limit:
        tempo, over = w0f.atempo_plan(pre_fit_s, limit)
        w0f.apply_atempo(pre_fit, tempo, final)
    else:
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = final.with_name(f".{final.name}.tmp")
        shutil.copyfile(pre_fit, tmp)
        tmp.replace(final)
    raw_level, final_level = w0f.loudness(raw), w0f.loudness(final)
    return {"raw24_wav": str(raw24), "pre_fit_wav": str(pre_fit), "wav": str(final), "edge_dbfs":
            arm_trim.get("edge_dbfs"), "pauses_enabled": arm_trim.get("pauses_enabled"), "src_s": src_s,
            "raw_s": raw_s, "pre_fit_s": pre_fit_s, "trim_removed_s": trim_removed, "raw_drift_s": raw_drift,
            "drift_s": drift, "fitted": tempo != 1.0, "fit_tempo": tempo, "overflows": bool(over),
            "final_s": final_level["seconds"], "raw_level": raw_level, "final_level": final_level,
            "stage1_defects": defects}


def arm_tool(arm: str, tools: Mapping[str, Path]) -> tuple[Path, Path]:
    engine = ARM_ENGINE[arm]
    return tools[f"{engine}_python"], tools[f"{engine}_repo"]


def arm_job(arm: str, items: Sequence[Mapping[str, Any]], device: str) -> dict[str, Any]:
    if ARM_ENGINE[arm] == "seedvc":
        params = {k: v for k, v in ARM_PARAMS[arm].items()}
        return {"arm": arm, "device": device, "seed": VC_SEED, "params": params, "items": list(items)}
    ov_device = "cuda:0" if device == "cuda" else device
    return {"arm": arm, "seed": VC_SEED, "device": ov_device, "tau": ARM_PARAMS[arm]["tau"],
            "config": str(OPENVOICE_CONVERTER_DIR / "config.json"),
            "ckpt": str(OPENVOICE_CONVERTER_DIR / "checkpoint.pth"), "items": list(items)}


def stage_convert(out_dir: Path, w0l_dir: Path, lines: Sequence[Mapping[str, Any]],
                  heroes: Mapping[str, Mapping[str, Any]], arms: Sequence[str], tools: Mapping[str, Path],
                  device: str = "cuda", force: bool = False,
                  runner: Callable[[str, Mapping[str, Any], Path, Path, Path], dict[str, Any]] = run_worker
                  ) -> dict[str, Any]:
    """Stage 1: ``vc.json``. Kept when it is there with every requested arm (``--force`` redoes); otherwise the
    clips not cached are converted, one isolated process per arm, one after the other, and every clip goes through
    ``finish_clip``."""
    path = out_dir / "vc.json"
    if path.is_file() and not force:
        old = load_json(path)
        if set(arms) <= set(old.get("arms") or {}):
            log.info("convert: %s exists, kept", path)
            return old
    previous = load_json(path) if path.is_file() else {}
    register = register_shifts(heroes, w0l_dir)
    trim = w0a.load_trim()
    bad = [ln["line_key"] for ln in lines if ln.get("src_error") or not Path(str(ln.get("src_wav"))).is_file()]
    if bad:
        raise RuntimeError(f"Wave 0L source take missing for: {', '.join(bad)}")
    prepared: dict[str, dict[str, Any]] = {}

    def vc_input(line: Mapping[str, Any]) -> str:
        lk = line["line_key"]
        if lk not in prepared:
            prepared[lk] = w0g.write_seedvc_input(Path(line["src_wav"]), out_dir / "vc_in" / f"{lk}.wav")
        return prepared[lk]["wav"]

    # arms converted earlier but not requested now are kept as they were
    arm_info: dict[str, Any] = {a: v for a, v in (previous.get("arms") or {}).items() if a not in arms}
    clips: dict[str, Any] = {k: v for k, v in (previous.get("clips") or {}).items() if v.get("arm") not in arms}
    for arm in arms:
        python, repo = arm_tool(arm, tools)
        todo, cached = [], []
        for line in lines:
            shift = shift_for(arm, line, register)
            raw = out_dir / "vc" / "raw" / arm / f"{line['line_key']}.wav"
            tag = raw.with_suffix(".vc_id")
            ident = clip_identity(arm, line, shift)
            same = tag.is_file() and tag.read_text(encoding="utf-8").strip() == ident
            item = {"key": clip_key(line["line_key"], arm), "line_key": line["line_key"], "source": "",
                    "target": str(line["tgt_wav"]), "out_wav": str(raw), "shift": shift,
                    **({"params": {"semi_tone_shift": shift}} if ARM_ENGINE[arm] == "seedvc" else {})}
            (cached if (same and raw.is_file() and not force) else todo).append(item)
        results: dict[str, dict[str, Any]] = {}
        info: dict[str, Any] = {"engine": ARM_ENGINE[arm], "params": ARM_PARAMS[arm], "python": str(python),
                                "repo": str(repo), "repo_sha": w0g.git_sha(repo), "todo": len(todo),
                                "cached": len(cached), "error": None, "process": None}
        if todo:
            for item in todo:
                item["source"] = vc_input(next(ln for ln in lines if ln["line_key"] == item["line_key"]))
                Path(item["out_wav"]).with_suffix(".vc_id").unlink(missing_ok=True)
            log.info("convert: %s on %d clips (%d cached), one %s process", arm, len(todo), len(cached),
                     ARM_ENGINE[arm])
            started = time.monotonic()
            try:
                got = runner(ARM_ENGINE[arm], arm_job(arm, todo, device), out_dir / "vc" / "job" / arm, python, repo)
                proc = dict(got.get("info") or {})
                elapsed = [r.get("elapsed_s") for r in got.get("items") or [] if not r.get("error")]
                proc["per_clip_s"] = w0b.mean(elapsed)
                proc["wall_s"] = round(time.monotonic() - started, 1)
                info["process"] = proc
                for rec in got.get("items") or []:
                    results[rec["key"]] = rec
            except RuntimeError as exc:
                log.error("convert: %s failed: %s", arm, exc)
                info["error"] = str(exc)[-800:]
            for item in todo:
                rec = results.get(item["key"]) or {}
                if not rec.get("error") and not info["error"] and Path(item["out_wav"]).is_file():
                    line = next(ln for ln in lines if ln["line_key"] == item["line_key"])
                    write_text_atomic(Path(item["out_wav"]).with_suffix(".vc_id"),
                                      clip_identity(arm, line, item["shift"]))
        else:
            info["process"] = ((previous.get("arms") or {}).get(arm) or {}).get("process")
            log.info("convert: %s all %d clips cached", arm, len(cached))
        old_clips = previous.get("clips") or {}
        for item in cached:
            results[item["key"]] = {k: v for k, v in (old_clips.get(item["key"]) or {}).get("worker", {}).items()} \
                or {"key": item["key"], "error": None, "cached": True}
        for line in lines:
            key = clip_key(line["line_key"], arm)
            raw = out_dir / "vc" / "raw" / arm / f"{line['line_key']}.wav"
            rec = results.get(key) or {"error": info["error"] or "no result from the worker"}
            entry: dict[str, Any] = {"key": key, "line_key": line["line_key"], "arm": arm,
                                     "src_wav": line["src_wav"], "src_arm": line["src_arm"],
                                     "tgt_wav": line["tgt_wav"], "semi_tone_shift": shift_for(arm, line, register),
                                     "raw_wav": str(raw), "error": rec.get("error"),
                                     "worker": {k: v for k, v in rec.items() if k != "trace"}}
            if not entry["error"] and raw.is_file():
                try:
                    entry.update(finish_clip(arm, line, raw, out_dir, trim))
                except Exception as exc:  # noqa: BLE001 - one broken clip must not lose the others
                    log.exception("convert: post-VC chain failed for %s", key)
                    entry["error"] = f"post-VC: {type(exc).__name__}: {exc}"[:500]
            elif not entry["error"]:
                entry["error"] = "no converted WAV"
            clips[key] = entry
        info["completed"] = sum(not clips[clip_key(ln["line_key"], arm)].get("error") for ln in lines)
        arm_info[arm] = info
    report = {"schema": "m8_w0m_vc/1", "w0l_dir": str(w0l_dir), "seed": VC_SEED, "vc_rate": VC_RATE,
              "trim": trim, "whisper_edge_dbfs": w0l.WHISPER_EDGE_DBFS, "overflow_tol_s": w0cf.OVERFLOW_TOL_S,
              "atempo_cap": w0f.ATEMPO_CAP, "register": register, "arms": arm_info,
              "inputs": {lk: {k: v for k, v in p.items()} for lk, p in prepared.items()},
              "lines": [dict(ln) for ln in lines], "clips": clips}
    save_json(path, report)
    return load_json(path)


# --- stage 2: score ---------------------------------------------------------------------------------------------------
def f0_track(wav: Path) -> np.ndarray:
    """YIN F0 at 16 kHz, 10 ms hop (NaN where unvoiced)."""
    from stt.ref_quality import yin_f0

    audio, rate = w0b.read_span(wav, 0.0, 1e9)
    return yin_f0(np.asarray(w0b.resample(audio, rate, F0_RATE), dtype=np.float64), F0_RATE)


def f0_corr(vc_wav: Path, src_wav: Path) -> dict[str, Any]:
    """How closely the converted take follows the source's melody: the VC contour linearly resampled to the source
    contour's length, Pearson r of ``log2 F0`` over the frames voiced in both (None under ``F0_CORR_MIN_FRAMES``),
    and ``voicing_agreement`` (share of frames whose voiced / unvoiced state matches)."""
    a, b = f0_track(vc_wav), f0_track(src_wav)
    if not a.size or not b.size:
        return {"f0_corr": None, "voicing_agreement": None, "f0_common_frames": 0}
    pos = np.linspace(0.0, len(a) - 1, len(b)) if len(a) > 1 else np.zeros(len(b))
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(a) - 1)
    frac = pos - lo
    voiced_a = np.isfinite(a)
    near = voiced_a[np.clip(np.rint(pos).astype(int), 0, len(a) - 1)]
    both_ends = voiced_a[lo] & voiced_a[hi]
    log_a = np.full(len(a), np.nan)
    log_a[voiced_a] = np.log2(a[voiced_a])
    va = np.where(both_ends, log_a[lo] * (1 - frac) + log_a[hi] * frac, np.nan)
    voiced_b = np.isfinite(b)
    joint = np.isfinite(va) & voiced_b
    agreement = round(float(np.mean(near == voiced_b)), 4)
    n = int(joint.sum())
    corr = None
    if n >= F0_CORR_MIN_FRAMES:
        x, y = va[joint], np.log2(b[joint])
        if x.std() > 1e-9 and y.std() > 1e-9:
            corr = round(float(np.corrcoef(x, y)[0, 1]), 4)
    return {"f0_corr": corr, "voicing_agreement": agreement, "f0_common_frames": n}


def stage_score(out_dir: Path, lines: Sequence[Mapping[str, Any]], heroes: Mapping[str, Mapping[str, Any]],
                w0l_score: Mapping[str, Any], vc: Mapping[str, Any], arms: Sequence[str], scorer: Any,
                force: bool = False) -> dict[str, Any]:
    """Stage 2: ``score.json``. ``M7_calm`` / ``Actor_multimood`` copied from Wave 0L's ``score.json``; every VC
    clip scored on its final WAV (``w0f.score_take``) plus identity, emotion, pitch and melody comparisons."""
    path = out_dir / "score.json"
    if path.is_file() and not force:
        old = load_json(path)
        first = next(iter((old.get("lines") or {}).values()), {})
        if set(arms) <= set(first.get("arms") or {}):
            log.info("score: %s exists, kept", path)
            return old

    def print_of(wav: str) -> np.ndarray:
        audio, rate = w0b.read_span(Path(wav), 0.0, 1e9)
        return scorer.voice_print(audio, rate)

    hero_prints = {h: print_of(info["calm_ru_wav"]) for h, info in heroes.items()}
    actor_prints = {a: print_of(str(next(ln["actor_neutral_wav"] for ln in lines if ln["actor"] == a)))
                    for a in sorted({ln["actor"] for ln in lines})}
    out: dict[str, Any] = {}
    for line in lines:
        lk = line["line_key"]
        old_arms = (w0l_score["lines"].get(lk) or {}).get("arms") or {}
        m7 = dict(old_arms.get("M7_calm") or {"error": "missing in Wave 0L"})
        src = dict(old_arms.get("Actor_multimood") or {"error": "missing in Wave 0L"})
        arms_out: dict[str, Any] = {"M7_calm": {**m7, "arm": "M7_calm", "from_w0l": True},
                                    "Actor_multimood": {**src, "arm": "Actor_multimood", "from_w0l": True}}
        m7_print = print_of(str(line["m7_wav"])) if line.get("m7_wav") and Path(str(line["m7_wav"])).is_file() \
            else None
        item = {"text": line["text"], "listen": line.get("listen") or [], "window_s": line["window_s"]}
        character = {"f5": {"trim": {}}, "speaker_calm_centroid": {"vector": hero_prints[line["hero"]]}}
        for arm in arms:
            clip = (vc.get("clips") or {}).get(clip_key(lk, arm)) or {"error": "not converted"}
            if clip.get("error") or not Path(str(clip.get("wav"))).is_file():
                arms_out[arm] = {"arm": arm, "error": clip.get("error") or "no final WAV"}
                continue
            entry = w0f.score_take(Path(clip["wav"]), item, character, scorer,
                                   out_dir / "score_audio" / arm / f"{lk}.wav")
            voice_print = entry.pop("voice_print", None)
            emo = entry.get("emo") or {}
            audio_defects = list(entry.get("defects") or [])
            defects = audio_defects + list(clip.get("stage1_defects") or [])
            entry.update(arm=arm, error=None, cos_hero=entry.get("cos_to_centroid"),
                         cos_actor=w0b.cosine(voice_print, actor_prints[line["actor"]]),
                         cos_m7=None if m7_print is None else w0b.cosine(voice_print, m7_print),
                         giga_angry=_num(emo.get("angry")), giga_sad=_num(emo.get("sad")),
                         audio_defects=audio_defects,
                         overflows=bool(entry.get("overflows")) or bool(clip.get("overflows")),
                         **{k: clip.get(k) for k in ("semi_tone_shift", "src_s", "raw_s", "pre_fit_s",
                                                      "trim_removed_s", "raw_drift_s", "drift_s", "fitted",
                                                      "fit_tempo", "edge_dbfs")},
                         **f0_corr(Path(clip["pre_fit_wav"]), Path(str(line["src_wav"]))))
            entry["delta_arousal_vs_m7"] = w0ci.diff(entry.get("arousal"), m7.get("arousal"))
            entry["delta_arousal_vs_src"] = w0ci.diff(entry.get("arousal"), src.get("arousal"))
            entry["delta_voiced_vs_m7"] = w0ci.diff(entry.get("voiced_ratio"), m7.get("voiced_ratio"))
            entry["delta_voiced_vs_src"] = w0ci.diff(entry.get("voiced_ratio"), src.get("voiced_ratio"))
            entry["f0_shift_st_vs_m7"] = w0ci.semitones(entry.get("f0_median_hz"), m7.get("f0_median_hz"))
            entry["f0_shift_st_vs_src"] = w0ci.semitones(entry.get("f0_median_hz"), src.get("f0_median_hz"))
            jump = _num(entry["f0_shift_st_vs_m7"])
            if line["mood"] != "whisper" and jump is not None and abs(jump) > F0_JUMP_ST:
                defects.append("f0_jump")
            entry["defects"] = defects
            arms_out[arm] = entry
        out[lk] = {k: line[k] for k in ("kind", "scene", "hero", "actor", "mood", "window_s")} | \
            {"src_arm": line["src_arm"], "arms": arms_out}
    save_json(path, {"schema": "m8_w0m_score/1", "arms": list(arms), "lines": out,
                     "f0_corr": {"method": "YIN 16 kHz / 10 ms; VC contour (pre-fit) linearly resampled to the "
                                           "source contour; Pearson r of log2 F0 over jointly voiced frames",
                                 "min_frames": F0_CORR_MIN_FRAMES}})
    return load_json(path)


def vc_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """``w0l.arm_stats`` plus the 0M means (identity to the M7 take, emotion vs the source, melody)."""
    made = [r for r in rows if r and not r.get("error")]

    def mean(key: str) -> float | None:
        return w0b.mean(r.get(key) for r in made)

    return {**w0l.arm_stats(rows), "cos_m7": mean("cos_m7"), "d_arousal_vs_src": mean("delta_arousal_vs_src"),
            "d_voiced_vs_src": mean("delta_voiced_vs_src"), "f0_corr": mean("f0_corr"),
            "voicing_agreement": mean("voicing_agreement"), "f0_shift_st_vs_m7": mean("f0_shift_st_vs_m7"),
            "fit_tempo_max": max((float(r.get("fit_tempo") or 1.0) for r in made), default=None)}


def _rows(lines: Mapping[str, Any], keys: Sequence[str], arm: str) -> list[dict[str, Any]]:
    return [(lines.get(k) or {}).get("arms", {}).get(arm) or {"error": "missing"} for k in keys]


def evaluate_gates(score: Mapping[str, Any], arm: str) -> dict[str, Any]:
    """The pre-registered 0M gates of one VC arm (9 emotional scenes; the 4 homographs count for completion and
    stress only; ``g18`` is not part of them)."""
    lines = score["lines"]
    homographs = sorted(k for k, v in lines.items() if v["kind"] == "homograph")
    gated = list(EMOTIONAL_SCENES) + homographs
    rows = dict(zip(gated, _rows(lines, gated, arm)))
    src = dict(zip(gated, _rows(lines, gated, "Actor_multimood")))
    m7 = dict(zip(gated, _rows(lines, gated, "M7_calm")))
    made = {k: r for k, r in rows.items() if not r.get("error")}
    emo = {k: rows[k] for k in EMOTIONAL_SCENES}
    voiced = {k: rows[k] for k in VOICED_SCENES}
    checks: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    def add(name: str, ok: bool | None, value: Any, rule: str) -> None:
        checks[name] = {"pass": ok, "value": value, "rule": rule}

    add("completed", len(made) == len(gated), f"{len(made)}/{len(gated)}", "every gated line converted and scored")
    vc_cer = w0b.mean(r.get("cer") for r in emo.values() if not r.get("error"))
    m7_cer = w0b.mean(m7[k].get("cer") for k in EMOTIONAL_SCENES)
    add("text_mean_cer", None if vc_cer is None or m7_cer is None else vc_cer <= m7_cer + GATE_CER_MARGIN,
        {"vc": vc_cer, "m7": m7_cer}, f"mean CER <= M7 mean CER + {GATE_CER_MARGIN}")
    loud_bad = [k for k in VOICED_SCENES if (_num(rows[k].get("cer")) or 0.0) > GATE_SCENE_CER]
    add("text_scene_cer", not loud_bad, loud_bad, f"no non-whisper scene CER > {GATE_SCENE_CER}")
    warnings += [f"{k}: whisper CER {_num(rows[k].get('cer')):.3f} > {w0f.CER_WARN} (listen)" for k in WHISPER_SCENES
                 if (_num(rows[k].get("cer")) or 0.0) > w0f.CER_WARN]
    cos_mean = w0b.mean(r.get("cos_hero") for r in voiced.values() if not r.get("error"))
    add("identity_mean_cos", None if cos_mean is None else cos_mean >= GATE_COS_MEAN, cos_mean,
        f"mean cos_hero on the {len(VOICED_SCENES)} voiced scenes >= {GATE_COS_MEAN}")
    weak = [k for k, r in voiced.items() if r.get("error") or (_num(r.get("cos_hero")) or -1.0) < GATE_COS_MIN
            or not (_num(r.get("cos_hero")) or -1.0) > (_num(r.get("cos_actor")) or 1.0)]
    add("identity_each", not weak, weak, f"every voiced scene cos_hero >= {GATE_COS_MIN} and > cos_actor")
    d_ar = w0b.mean(r.get("delta_arousal_vs_src") for r in voiced.values() if not r.get("error"))
    add("emotion_arousal", None if d_ar is None else d_ar >= GATE_AROUSAL, d_ar,
        f"mean delta_arousal_vs_src on voiced scenes >= {GATE_AROUSAL}")
    angry = w0b.mean(rows[k].get("giga_angry") for k in ANGRY_SCENES if not rows[k].get("error"))
    add("emotion_angry", None if angry is None else angry >= GATE_GIGA_ANGRY, angry,
        f"mean GigaAM angry on the {len(ANGRY_SCENES)} angry scenes >= {GATE_GIGA_ANGRY}")
    corr = w0b.mean(r.get("f0_corr") for r in voiced.values() if not r.get("error"))
    add("emotion_f0_corr", None if corr is None else corr >= GATE_F0_CORR, corr,
        f"mean f0_corr to the source on voiced scenes >= {GATE_F0_CORR}")
    whisper_rows = {}
    for k in WHISPER_SCENES:
        r, s = rows[k], src[k]
        vr, base = _num(r.get("voiced_ratio")), _num(s.get("voiced_ratio"))
        whisper_rows[k] = {"voiced": vr, "voiced_src": base, "voiced_m7": _num(m7[k].get("voiced_ratio")),
                           "ok": None if vr is None or base is None else vr <= base + GATE_WHISPER_VOICED,
                           "clearly_lower_than_m7": None if r.get("error") else w0f.voiced_clearly_lower(r, m7[k])}
    add("whisper_preserved", all(w["ok"] for w in whisper_rows.values()) if whisper_rows else None, whisper_rows,
        f"whisper voiced_ratio <= source + {GATE_WHISPER_VOICED}")
    jumps = [k for k in VOICED_SCENES if "f0_jump" in (rows[k].get("defects") or [])]
    add("pitch_stable", not jumps, jumps, f"no voiced scene more than {F0_JUMP_ST} st from M7")
    stress = {k: int(w0f.stress_errors(r)) for k, r in made.items() if w0f.stress_errors(r)}
    add("stress", not stress and len(made) == len(gated), stress, "0 stress errors on the homographs and the scenes")
    vc_defect = sum(bool(r.get("audio_defects")) for r in made.values())
    src_defect = sum(bool(s.get("defects")) for s in src.values() if not s.get("error"))
    drift = [k for k, r in made.items() if "duration_drift" in (r.get("defects") or [])]
    over = [k for k, r in made.items() if r.get("overflows")]
    tempo = max((float(r.get("fit_tempo") or 1.0) for r in made.values()), default=1.0)
    add("defects", vc_defect <= src_defect, {"vc": vc_defect, "source": src_defect},
        "no more lines with acoustic defects than the source")
    add("duration_drift", not drift, drift, "no line with duration_drift")
    add("overflows", not over, over, "0 overflows after the atempo fit")
    add("fit_tempo", tempo <= w0f.ATEMPO_CAP + 1e-9, tempo, f"fit tempo <= {w0f.ATEMPO_CAP}")
    overtrim = [k for k, r in made.items() if "whisper_overtrimmed" in (r.get("defects") or [])]
    if overtrim:
        warnings.append("whisper_overtrimmed: " + ", ".join(overtrim))
    return {"pass": all(c["pass"] is True for c in checks.values()), "checks": checks, "warnings": warnings}


def summarize(score: Mapping[str, Any], arms: Sequence[str]) -> dict[str, Any]:
    lines = score["lines"]
    all_arms = list(ANCHORS) + list(arms)
    homographs = sorted(k for k, v in lines.items() if v["kind"] == "homograph")
    moods = sorted({lines[k]["mood"] for k in EMOTIONAL_SCENES if k in lines}, key=w0d.EMOTIONS.index)
    return {"overall": {a: vc_stats(_rows(lines, EMOTIONAL_SCENES, a)) for a in all_arms},
            "by_mood": {m: {a: vc_stats(_rows(lines, [k for k in EMOTIONAL_SCENES if lines[k]["mood"] == m], a))
                            for a in all_arms} for m in moods},
            "homograph": {a: vc_stats(_rows(lines, homographs, a)) for a in all_arms},
            "control_g18": {a: vc_stats(_rows(lines, CONTROL_SCENES, a)) for a in all_arms}}


def usable_pack_arms(summary: Mapping[str, Any], gates: Mapping[str, Any], arms: Sequence[str]) -> list[str]:
    """VC arms without a catastrophic breakdown: every gated line made, mean CER on the scenes <= 0.25."""
    out = []
    for arm in arms:
        cer = _num(summary["overall"][arm].get("cer"))
        if gates[arm]["checks"]["completed"]["pass"] and cer is not None and cer <= PACK_MAX_CER:
            out.append(arm)
    return out


def build_report(vc: Mapping[str, Any], score: Mapping[str, Any], arms: Sequence[str],
                 pack: Mapping[str, Any] | None) -> dict[str, Any]:
    gates = {a: evaluate_gates(score, a) for a in arms}
    summary = summarize(score, arms)
    lines = {lk: {**{k: v for k, v in s.items() if k != "arms"},
                  "arms": {a: ({k: e.get(k) for k in REPORT_KEYS if k in e} if not e.get("error")
                               else {"error": e.get("error")}) for a, e in s["arms"].items()}}
             for lk, s in score["lines"].items()}
    whisper = {k: {a: {f: ((score["lines"].get(k) or {}).get("arms", {}).get(a) or {}).get(f)
                       for f in ("voiced_ratio", "cer", "arousal", "lufs", "trim_removed_s", "edge_dbfs", "seconds",
                                 "cos_hero", "error")}
                   for a in list(ANCHORS) + list(arms)} for k in WHISPER_SCENES}
    arm_runs = {a: {k: v for k, v in ((vc.get("arms") or {}).get(a) or {}).items() if k != "params"}
                for a in arms}
    return {"schema": "m8_w0m_report/1",
            "question": "does voice conversion of the final Actor_multimood takes into the hero's calm_ru_wav "
                        "timbre keep the acting and restore the hero's voice?",
            "arms": {a: ARM_DESCRIPTIONS[a] for a in list(ANCHORS) + list(arms)},
            "params": {a: ARM_PARAMS[a] for a in arms}, "register": vc.get("register"), "runs": arm_runs,
            "post_vc": {"vc_rate": vc.get("vc_rate"), "trim": vc.get("trim"),
                        "whisper_edge_dbfs": vc.get("whisper_edge_dbfs"), "overflow_tol_s": vc.get("overflow_tol_s"),
                        "atempo_cap": vc.get("atempo_cap"), "drift_rule": f"|raw - src| > max({DRIFT_ABS_S}, "
                                                                           f"{DRIFT_REL} * src)"},
            "gates": gates, "pack_arms_default": usable_pack_arms(summary, gates, arms), "summary": summary,
            "whisper": whisper, "control_g18": {k: lines.get(k) for k in CONTROL_SCENES}, "lines": lines,
            "pack": None if pack is None else {k: pack.get(k) for k in ("pack_dir", "groups", "skipped", "seed",
                                                                         "arms", "duplicates_ok", "leaks",
                                                                         "backup", "viewer", "mix")}}


def _f(value: Any, digits: int = 3) -> str:
    return w0l._f(value, digits)


STATS_HEAD = ["вариант", "готово", "CER", "cos герой", "cos актёр", "cos M7", "arousal", "Δar к M7",
              "Δar к источнику", "Giga angry", "Giga sad", "voiced", "f0 corr", "LUFS", "ударения✗", "дефекты",
              "вылеты"]


def _stats_row(arm: str, s: Mapping[str, Any]) -> list[str]:
    return [arm, f"{s['made']}/{s['lines']}", _f(s["cer"]), _f(s["cos_hero"], 2), _f(s["cos_actor"], 2),
            _f(s["cos_m7"], 2), _f(s["arousal"]), _f(s["d_arousal_vs_m7"]), _f(s["d_arousal_vs_src"]),
            _f(s["giga_angry"], 2), _f(s["giga_sad"], 2), _f(s["voiced"], 2), _f(s["f0_corr"], 2),
            _f(s["lufs"], 1), str(s["stress_error_lines"]), str(s["defect_lines"]), str(s["overflow_lines"])]


def render_markdown(report: Mapping[str, Any]) -> str:
    table = w0b._table
    out = ["# Milestone 8, волна 0M: перенос голоса героя на готовые эмоциональные дубли", "",
           "Вопрос: если готовый дубль `Actor_multimood` (ESpeech по эмоциональному клипу живого актёра) "
           "прогнать через конвертер голоса с целевым `calm_ru_wav` героя, сохранится ли игра и вернётся ли "
           "голос героя?", "",
           "Варианты: " + "; ".join(f"`{a}`: {d}" for a, d in report["arms"].items()) + ".", "",
           "## 1. Сдвиг регистра (только `VC_SeedF0`)", ""]
    out += table(["герой", "имя", "актёр", "F0 героя, Гц", "F0 актёра, Гц", "точно, пт", "округлено", "взято",
                  "причина замены"],
                 [[h, str(r.get("name")), str(r.get("actor")), _f(r.get("hero_calm_f0"), 1),
                   _f(r.get("actor_neutral_f0"), 1), _f(r.get("exact_st"), 2), _f(r.get("raw_shift")),
                   _f(r.get("shift")), str(r.get("override_reason") or "-")]
                  for h, r in (report.get("register") or {}).items()])
    runs = report.get("runs") or {}
    out += ["Запуски конвертеров (по одному процессу на вариант):", ""]
    out += table(["вариант", "коммит", "загрузка, с", "всего, с", "на клип, с", "пик VRAM, ГБ", "новых", "из кэша",
                  "готово", "ошибка"],
                 [[a, str(r.get("repo_sha") or "-")[:10], _f((r.get("process") or {}).get("load_s"), 1),
                   _f((r.get("process") or {}).get("total_s"), 1), _f((r.get("process") or {}).get("per_clip_s"), 2),
                   _f((r.get("process") or {}).get("peak_vram_gb"), 2), _f(r.get("todo")), _f(r.get("cached")),
                   _f(r.get("completed")), str(r.get("error") or "-")[:120]] for a, r in runs.items()])
    summary = report["summary"]
    out += ["## 2. Итог по 9 эмоциональным сценам", ""]
    out += table(STATS_HEAD, [_stats_row(a, s) for a, s in summary["overall"].items()])
    out += ["Омографы (4 героя), строки с ошибкой ударения: " + ", ".join(
        f"`{a}` {s['stress_error_lines']}/{s['made']}" for a, s in summary["homograph"].items()) + ".", ""]
    out += ["## 3. По эмоциям", ""]
    for mood, arms in summary["by_mood"].items():
        out += [f"### {mood}", ""] + table(STATS_HEAD, [_stats_row(a, s) for a, s in arms.items()])
    out += ["## 4. Шёпот", ""]
    rows = []
    for sid, arms in report["whisper"].items():
        for arm, e in arms.items():
            rows.append([sid, arm, str(e.get("error") or "-"), _f(e.get("voiced_ratio"), 3), _f(e.get("cer")),
                         _f(e.get("arousal")), _f(e.get("lufs"), 1), _f(e.get("seconds"), 2),
                         _f(e.get("trim_removed_s"), 2), _f(e.get("edge_dbfs"), 0), _f(e.get("cos_hero"), 2)])
    out += table(["сцена", "вариант", "ошибка", "voiced", "CER", "arousal", "LUFS", "с", "срезано, с", "край, dBFS",
                  "cos герой"], rows)
    out += ["## 5. Пороги (заранее заданные)", ""]
    gates = report["gates"]
    names = list(next(iter(gates.values()))["checks"]) if gates else []
    out += table(["проверка", "правило", *gates.keys()],
                 [[n, str(next(iter(gates.values()))["checks"][n]["rule"]),
                   *[("✓ " if g["checks"][n]["pass"] else "✗ " if g["checks"][n]["pass"] is False else "? ")
                     + _gate_value(g["checks"][n]["value"]) for g in gates.values()]] for n in names])
    out += ["Итог: " + ", ".join(f"`{a}` {'ПРОШЁЛ' if g['pass'] else 'не прошёл'}" for a, g in gates.items()) + ".",
            ""]
    for arm, g in gates.items():
        if g["warnings"]:
            out += [f"Предупреждения `{arm}`: " + "; ".join(g["warnings"]), ""]
    out += [f"Варианты для слепого пакета по умолчанию: {', '.join(report.get('pack_arms_default') or []) or 'нет'}",
            ""]
    out += ["## 6. По репликам", ""]
    head = ["вариант", "с / окно", "темп", "вылет", "CER", "не слышно", "ударения✗", "дефекты", "arousal (Δ ист.)",
            "Giga a/s", "voiced (Δ ист.)", "F0 Гц (Δ M7 пт)", "f0 corr", "cos герой/актёр/M7", "сдвиг", "дрейф с"]
    for lk, line in report["lines"].items():
        if lk in CONTROL_SCENES:
            continue
        out += [f"### {lk} ({line['mood']}, актёр {line['actor']})", ""]
        out += table(head, [_line_row(a, e, head) for a, e in line["arms"].items()])
    out += ["## 7. Контроль: нейтральная сцена g18 (не входит в средние и пороги)", ""]
    for lk, line in (report.get("control_g18") or {}).items():
        if line:
            out += [f"### {lk} (источник = `Actor_calm`)", ""]
            out += table(head, [_line_row(a, e, head) for a, e in line["arms"].items()])
    out += ["## 8. Слепой пакет", ""]
    pack = report.get("pack")
    if not pack:
        out += ["Ещё не собран.", ""]
    else:
        out += [f"`{pack['pack_dir']}`: {len(pack['groups'])} сцен (seed {pack['seed']}), варианты: "
                f"{', '.join(pack.get('arms') or [])}; дубликатов нет: {pack.get('duplicates_ok')}, утечек: "
                f"{len(pack.get('leaks') or [])}. Микс: {pack.get('mix')}.", "",
                f"Просмотр: `{pack.get('viewer')}`", ""]
        if pack.get("backup"):
            out += [f"Прежний пакет сохранён в `{pack['backup']}`.", ""]
        out += table(["группа", "сцена", "эмоция", "варианты"],
                     [[g, v["scene"], v["mood"], ", ".join(v["arms"])] for g, v in pack["groups"].items()])
        if pack.get("skipped"):
            out += ["Пропущено: " + ", ".join(f"{k} ({v})" for k, v in pack["skipped"].items()), ""]
    return "\n".join(out) + "\n"


def _gate_value(value: Any) -> str:
    if isinstance(value, float):
        return _f(value)
    if isinstance(value, Mapping):
        if all(isinstance(v, Mapping) for v in value.values()):
            return "; ".join(f"{k.split('_')[0]}: {_f(v.get('voiced'))}≤{_f(v.get('voiced_src'))}+"
                             f"{GATE_WHISPER_VOICED}" for k, v in value.items())
        return ", ".join(f"{k} {_f(v)}" for k, v in value.items())
    if isinstance(value, list):
        return ", ".join(x.split("_")[0] if isinstance(x, str) else str(x) for x in value) or "—"
    return str(value)


def _line_row(arm: str, e: Mapping[str, Any], head: Sequence[str]) -> list[str]:
    if e.get("error"):
        return [arm, str(e["error"])[:80], *["-"] * (len(head) - 2)]
    return [arm, f"{_f(e.get('seconds'), 2)} / {_f(e.get('window_s'), 2)}", _f(e.get("fit_tempo"), 3),
            _f(e.get("overflows")), _f(e.get("cer")), ", ".join(e.get("missing_words") or []) or "-",
            str(e.get("stress_errors", "-")), ", ".join(e.get("defects") or []) or "-",
            f"{_f(e.get('arousal'))} ({_f(e.get('delta_arousal_vs_src'))})",
            f"{_f(e.get('giga_angry'), 2)}/{_f(e.get('giga_sad'), 2)}",
            f"{_f(e.get('voiced_ratio'), 2)} ({_f(e.get('delta_voiced_vs_src'), 2)})",
            f"{_f(e.get('f0_median_hz'), 0)} ({_f(e.get('f0_shift_st_vs_m7'), 1)})", _f(e.get("f0_corr"), 2),
            f"{_f(e.get('cos_hero'), 2)}/{_f(e.get('cos_actor'), 2)}/{_f(e.get('cos_m7'), 2)}",
            _f(e.get("semi_tone_shift")), _f(e.get("raw_drift_s"), 2)]


def write_report(out_dir: Path, vc: Mapping[str, Any], score: Mapping[str, Any], arms: Sequence[str],
                 pack: Mapping[str, Any] | None) -> dict[str, Any]:
    report = build_report(vc, score, arms, pack)
    save_json(out_dir / "report_0m.json", report)
    write_text_atomic(out_dir / "report_0m.md", render_markdown(report))
    return load_json(out_dir / "report_0m.json")


# --- stage 3: blind pack ----------------------------------------------------------------------------------------------
def readme_text(groups: int) -> str:
    return w0l.readme_text(groups).replace(w0l.PACK_TITLE, PACK_TITLE, 1)


def w0l_pack_groups(w0l_pack: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {g["scene"]: g for g in (w0l_pack.get("groups") or {}).values()}


def stage_pack(out_dir: Path, w0l_dir: Path, w0l_data: Mapping[str, Any], scenes: Mapping[str, Mapping[str, Any]],
               heroes: Mapping[str, Mapping[str, Any]], vc: Mapping[str, Any], score: Mapping[str, Any],
               pack_arms: Sequence[str], seed: int = 42, force: bool = False,
               finisher: Callable[..., Any] | None = None) -> dict[str, Any]:
    """Stage 3: ``blind_pack/`` over the 9 emotional scenes (``g18`` left out: no ``M7_calm`` duplicate). The
    anchors are Wave 0L's own scene mixes (read only); every VC arm's final WAV at -18 LUFS over the episode window
    (``W0L/pack.json``) ducked 12 dB, the scene at -16 LUFS, 44.1 kHz PCM 16."""
    from ui.blind_listen import ManifestGroup, ManifestVariant, check_duplicates, write_pack_manifest

    pack_dir, src_dir, path = out_dir / "blind_pack", out_dir / "pack_src", out_dir / "pack.json"
    if path.is_file() and (pack_dir / "blind_pack.json").is_file() and not force:
        old = load_json(path)
        if list(old.get("arms") or []) == list(ANCHORS) + list(pack_arms):
            log.info("pack: %s exists, kept", pack_dir)
            return old
    backup = None
    if pack_dir.exists():
        backup = out_dir / f"blind_pack_backup_{time.strftime('%Y%m%d_%H%M%S')}"
        pack_dir.rename(backup)
        log.warning("pack: existing blind_pack preserved in %s", backup)
    windows = w0l_pack_groups(w0l_data["pack"])
    groups: list[Any] = []
    group_map: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    public: set[str] = set()
    order = w0d.mixed_order([{**scenes[sid], "emotion": scenes[sid]["mood"]} for sid in EMOTIONAL_SCENES], seed)
    for scene in order:
        sid = scene["id"]
        line = score["lines"][sid]
        w0l_src = w0l_dir / "pack_src" / sid
        win = windows.get(sid)
        if win is None:
            skipped[sid] = "no window in Wave 0L pack.json"
            continue
        win_start, win_end = float(win["window"][0]), float(win["window"][1])
        onset = float(win["onset_s"])
        voices: dict[str, Path] = {a: w0l_src / f"{a}.wav" for a in ANCHORS if (w0l_src / f"{a}.wav").is_file()}
        episode = w0l.SHOWS[scene["show"]].path
        bed = None
        for arm in pack_arms:
            clip = (vc.get("clips") or {}).get(clip_key(sid, arm)) or {}
            if clip.get("error") or (line["arms"].get(arm) or {}).get("error") or \
                    not Path(str(clip.get("wav"))).is_file():
                continue
            if bed is None:
                audio, rate = w0b.read_span(episode / "audio.wav", win_start, win_end)
                bed = w0b.resample(audio, rate, w0d.PACK_RATE)
            voice, rate = w0b.read_span(Path(clip["wav"]), 0.0, 1e9)
            voice = w0b.to_loudness(w0b.resample(voice, rate, w0d.PACK_RATE), w0d.PACK_RATE, w0d.VOICE_LUFS, finisher)
            mixed, _ = w0b.scene_mix(bed, voice, onset, w0d.PACK_RATE)
            mix = src_dir / sid / f"{arm}.wav"
            w0b.write_wav(mix, w0b.to_loudness(mixed, w0d.PACK_RATE, w0d.SCENE_LUFS, finisher), w0d.PACK_RATE,
                          "PCM_16")
            voices[arm] = mix
        if len(voices) < 2:
            skipped[sid] = f"only {len(voices)} usable variant(s)"
            continue
        variants = []
        for arm, wav in voices.items():
            entry = line["arms"].get(arm) or {}
            info = {k: entry.get(k) for k in REPORT_KEYS if k in entry and k != "heard"}
            variants.append(ManifestVariant(name=arm, file=wav, description=ARM_DESCRIPTIONS[arm],
                                            facets={"arm": arm}, info=w0b.finite(info)))
        hero = heroes[scene["hero"]]
        video = w0l_src / "scene.mp4"
        title = f"{hero['show_title']} · {hero['name']} · {w0d.EMOTION_LABELS_RU[scene['mood']]}"
        text = f"EN: {scene['text_en']}\nRU: {scene['text_ru']}"
        public.update({scene["text_en"], scene["text_ru"], hero["name"], hero["show_title"], title, text})
        group_id = f"g{len(groups) + 1:02d}"
        groups.append(ManifestGroup(id=group_id, variants=variants, title=title, text=text,
                                    references=[("Оригинал (английский)", w0l_src / "orig.wav")],
                                    video=video if video.is_file() else None,
                                    facets={"show": scene["show"], "emotion": scene["mood"], "character": hero["name"]},
                                    sync=True))
        group_map[group_id] = {"scene": sid, "mood": scene["mood"], "show": scene["show"], "hero": scene["hero"],
                               "arms": list(voices), "window": [win_start, win_end], "onset_s": round(onset, 3),
                               "video": video.is_file()}
    if not groups:
        raise RuntimeError("no scene has two usable variants: nothing to listen to")
    write_pack_manifest(pack_dir, PACK_TITLE, groups, description=w0l.PACK_DESCRIPTION, mode="comparison",
                        tags=list(w0l.PACK_TAGS), seed=seed, copy_files=True, allow_duplicates=False)
    write_text_atomic(pack_dir / "README.txt", readme_text(len(groups)))
    leaks = w0k.find_extra_leaks(pack_dir, public, PACK_LEAK_WORDS)
    if leaks:
        raise RuntimeError("the blind pack leaks variant names: " + "; ".join(leaks[:10]))
    duplicates = check_duplicates(pack_dir, decode_audio=True)
    if not duplicates["ok"]:
        raise RuntimeError(f"the blind pack has duplicate variants: {json.dumps(duplicates, ensure_ascii=False)}")
    rel = pack_dir.relative_to(REPO_ROOT) if pack_dir.is_relative_to(REPO_ROOT) else pack_dir
    report = {"pack_dir": str(pack_dir), "seed": seed, "arms": list(ANCHORS) + list(pack_arms), "groups": group_map,
              "skipped": skipped, "duplicates_ok": True, "leaks": [], "backup": None if backup is None else str(backup),
              "mix": {"voice_lufs": w0d.VOICE_LUFS, "duck_db": w0b.DUCK_DB, "scene_lufs": w0d.SCENE_LUFS,
                      "rate": w0d.PACK_RATE, "anchors": "Wave 0L scene mixes reused as they are"},
              "viewer": f"subs_env/bin/python -m ui.blind_listen {rel}"}
    save_json(path, report)
    return load_json(path)


# --- dry run, run, CLI ------------------------------------------------------------------------------------------------
def tools_of(args: argparse.Namespace) -> dict[str, Path]:
    return {"seedvc_python": args.seedvc_python.expanduser(), "seedvc_repo": args.seedvc_repo.expanduser().resolve(),
            "openvoice_python": args.openvoice_python.expanduser(),
            "openvoice_repo": args.openvoice_repo.expanduser().resolve()}


def dry_run(out_dir: Path, w0l_dir: Path, tools: Mapping[str, Path], arms: Sequence[str],
            pack_arms: Sequence[str] | None) -> list[str]:
    """What a run would do, from the files only (no model, no download, nothing written); problems start with
    ``MISSING``."""
    lines = [f"out dir: {out_dir} ({'exists' if out_dir.exists() else 'will be created'})",
             f"w0l dir: {w0l_dir} (read only)"]

    def check(name: str, path: Path | str | None) -> bool:
        ok = bool(path) and Path(str(path)).exists()
        lines.append(f"{'ok' if ok else 'MISSING'}: {name} ({path})")
        return ok

    try:
        from utils.ffmpeg import ffmpeg_exe

        lines.append(f"ok: ffmpeg ({ffmpeg_exe()})")
    except Exception as exc:  # noqa: BLE001
        lines.append(f"MISSING: ffmpeg ({exc})")
    engines = {ARM_ENGINE[a] for a in arms}
    for engine in sorted(engines):
        check(f"{engine} python", tools[f"{engine}_python"])
        if check(f"{engine} repo", tools[f"{engine}_repo"]):
            sha = w0g.git_sha(tools[f"{engine}_repo"])
            if engine == "seedvc":
                lines.append(f"{'ok' if sha == SEEDVC_SHA else 'MISSING'}: seedvc repo sha {sha} "
                             f"(expected {SEEDVC_SHA})")
                check("seedvc HF cache (repo/checkpoints/hf_cache)", tools["seedvc_repo"] / "checkpoints" / "hf_cache")
            else:
                lines.append(f"{'ok' if sha else 'MISSING'}: openvoice repo sha {sha}")
    if "openvoice" in engines:
        check("openvoice converter config", OPENVOICE_CONVERTER_DIR / "config.json")
        check("openvoice converter checkpoint", OPENVOICE_CONVERTER_DIR / "checkpoint.pth")
        check("openvoice HF cache", OPENVOICE_HF_CACHE)
    for name in ("synth", "score", "pack"):
        check(f"W0L {name}.json", w0l_dir / f"{name}.json")
    for key, show in w0l.SHOWS.items():
        check(f"{key} episode audio.wav", show.path / "audio.wav")
    try:
        scenes, heroes = w0l.load_heroes()
        data = load_w0l(w0l_dir)
        lines_in = build_lines(data, heroes, w0l_dir)
    except (SystemExit, OSError, KeyError, ValueError) as exc:
        return [*lines, f"MISSING: {exc}"]
    lines.append(f"{'ok' if len(lines_in) == EXPECTED_LINES else 'MISSING'}: {len(lines_in)} W0L lines "
                 f"(expected {EXPECTED_LINES})")
    for line in lines_in:
        check(f"{line['line_key']} source {line['src_arm']}", line["src_wav"])
        check(f"{line['line_key']} M7_calm", line["m7_wav"])
        if line["line_key"] not in data["score"]["lines"]:
            lines.append(f"MISSING: {line['line_key']} in W0L score.json")
    for hid, hero in heroes.items():
        check(f"hero {hid} ({hero['name']}) calm_ru_wav", hero["calm_ru_wav"])
    for actor in sorted({h["actor"] for h in heroes.values()}):
        check(f"actor {actor} neutral", actor_neutral_wav(w0l_dir, actor))
    windows = w0l_pack_groups(data["pack"])
    for sid in EMOTIONAL_SCENES:
        if sid not in windows:
            lines.append(f"MISSING: {sid} window in W0L pack.json")
        for name in ("scene.mp4", "orig.wav", "M7_calm.wav", "Actor_multimood.wav"):
            check(f"W0L pack_src {sid} {name}", w0l_dir / "pack_src" / sid / name)
    try:
        register = register_shifts(heroes, w0l_dir)
    except Exception as exc:  # noqa: BLE001
        return [*lines, f"MISSING: register shifts ({exc})"]
    lines.append("register shifts (VC_SeedF0 semi_tone_shift):")
    for hid, r in register.items():
        if r["shift"] is None:
            lines.append(f"MISSING: register shift of {hid} (F0 not measured)")
            continue
        lines.append(f"  {hid:16s} {r['name']} <- {r['actor']}: hero {r['hero_calm_f0']} Hz, actor "
                     f"{r['actor_neutral_f0']} Hz, exact {r['exact_st']:+.2f} st, raw {r['raw_shift']:+d}, "
                     f"used {r['shift']:+d}" + (f" (override: {r['override_reason']})" if r["override_reason"]
                                                 else ""))
    clips = len(lines_in) * len(arms)
    lines.append(f"plan: convert {len(lines_in)} lines x {len(arms)} arms = {clips} clips "
                 f"({', '.join(arms)}; one isolated process per arm, sequential, seed {VC_SEED}); post-VC 24 kHz -> "
                 f"production trim (whispers {w0l.WHISPER_EDGE_DBFS} dBFS, no pause cut) -> drift check -> atempo "
                 f"fit (window + {w0cf.OVERFLOW_TOL_S} s, cap {w0f.ATEMPO_CAP})")
    lines.append(f"plan: score {clips} VC clips (anchors M7_calm / Actor_multimood reused from W0L score.json); "
                 f"gates on {len(EMOTIONAL_SCENES)} emotional scenes + {len(w0l.HOMOGRAPHS)} homographs; control "
                 f"{', '.join(CONTROL_SCENES)}")
    lines.append(f"plan: blind pack of {len(EMOTIONAL_SCENES)} scenes: {', '.join(ANCHORS)} + "
                 + (", ".join(pack_arms) if pack_arms is not None else "every completed VC arm with mean CER <= "
                    f"{PACK_MAX_CER}"))
    for name in ("vc.json", "score.json", "report_0m.json", "pack.json"):
        lines.append(f"stage file {name}: {'exists (kept unless --force)' if (out_dir / name).is_file() else 'to do'}")
    return lines


def run(out_dir: Path, w0l_dir: Path, tools: Mapping[str, Path], arms: Sequence[str],
        pack_arms: Sequence[str] | None, *, scorer_factory: Callable[[str], Any] = w0ci.Scorer0C,
        device: str = "cuda", seed: int = 42, stop_after: str | None = None, force: bool = False
        ) -> dict[str, Any]:
    """Every stage in order (each kept when its file is there). The scorer is made only after every VC process has
    exited (one GPU)."""
    scenes, heroes = w0l.load_heroes()
    data = load_w0l(w0l_dir)
    lines = build_lines(data, heroes, w0l_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done: dict[str, Any] = {"vc": stage_convert(out_dir, w0l_dir, lines, heroes, arms, tools, device, force)}
    if stop_after == "convert":
        return done
    scorer = scorer_factory(device)
    try:
        done["score"] = stage_score(out_dir, lines, heroes, data["score"], done["vc"], arms, scorer, force)
    finally:
        scorer.close()
    old_pack = load_json(out_dir / "pack.json") if (out_dir / "pack.json").is_file() and not force else None
    done["report"] = write_report(out_dir, done["vc"], done["score"], arms, old_pack)
    if stop_after == "score":
        return done
    chosen = list(pack_arms) if pack_arms is not None else list(done["report"]["pack_arms_default"])
    done["pack"] = stage_pack(out_dir, w0l_dir, data, scenes, heroes, done["vc"], done["score"], chosen, seed, force)
    done["report"] = write_report(out_dir, done["vc"], done["score"], arms, done["pack"])
    return done


def parse_arms(text: str, parser: argparse.ArgumentParser, flag: str) -> list[str]:
    arms = [a.strip() for a in text.split(",") if a.strip()]
    unknown = [a for a in arms if a not in VC_ARMS]
    if unknown or len(set(arms)) != len(arms):
        parser.error(f"{flag}: unknown or repeated arm(s) {unknown or arms}; choose from {', '.join(VC_ARMS)}")
    return arms


def input_dirs(w0l_dir: Path, tools: Mapping[str, Path]) -> list[Path]:
    """Folders the output must stay out of (``w0l.overlaps`` both ways)."""
    dirs = [w0l_dir, SEEDVC_DIR.resolve(), OPENVOICE_DIR.resolve(), tools["seedvc_repo"], tools["openvoice_repo"],
            *(s.path.resolve() for s in w0l.SHOWS.values()), (REPO_ROOT / "models").resolve(),
            (REPO_ROOT / "output" / "tts_cache").resolve(), REPO_ROOT.resolve()]
    try:
        _, heroes = w0l.load_heroes()
        dirs += [Path(h["calm_ru_wav"]).parent.resolve() for h in heroes.values()]
    except (SystemExit, OSError, KeyError, ValueError) as exc:
        log.warning("overlap guard: hero folders not read (%s)", exc)
    return list(dict.fromkeys(dirs))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--w0l-dir", type=Path, default=DEFAULT_W0L, help="Wave 0L output folder (read only)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seedvc-python", type=Path, default=DEFAULT_SEEDVC_PYTHON)
    parser.add_argument("--seedvc-repo", type=Path, default=DEFAULT_SEEDVC_REPO)
    parser.add_argument("--openvoice-python", type=Path, default=DEFAULT_OPENVOICE_PYTHON)
    parser.add_argument("--openvoice-repo", type=Path, default=DEFAULT_OPENVOICE_REPO)
    parser.add_argument("--arms", default=",".join(VC_ARMS), help="comma-separated VC arms to convert and score")
    parser.add_argument("--pack-arms", default=None,
                        help="comma-separated VC arms for the blind pack (default: every completed arm with mean "
                             f"CER <= {PACK_MAX_CER})")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42, help="order of the scenes and letters of the blind pack")
    parser.add_argument("--stop-after", choices=STAGES, help="stop after this stage")
    parser.add_argument("--force", action="store_true", help="redo the stages and clips whose results exist")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs and print the plan, write nothing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    arms = parse_arms(args.arms, parser, "--arms")
    pack_arms = None if args.pack_arms is None else parse_arms(args.pack_arms, parser, "--pack-arms")
    if pack_arms is not None and not set(pack_arms) <= set(arms):
        parser.error(f"--pack-arms {pack_arms} must be among --arms {arms}")
    out_dir = args.out_dir.expanduser().resolve()
    w0l_dir = args.w0l_dir.expanduser().resolve()
    tools = tools_of(args)
    clash = [d for d in input_dirs(w0l_dir, tools) if w0l.overlaps(out_dir, d)]
    if clash:
        parser.error(f"--out-dir ({out_dir}) overlaps input folder(s): {', '.join(map(str, clash))}")
    if args.dry_run:
        lines = dry_run(out_dir, w0l_dir, tools, arms, pack_arms)
        print("\n".join(lines))
        return 1 if any(line.startswith("MISSING") for line in lines) else 0
    done = run(out_dir, w0l_dir, tools, arms, pack_arms, device=args.device, seed=args.seed,
               stop_after=args.stop_after, force=args.force)
    if "report" in done:
        log.info("report: %s", out_dir / "report_0m.md")
    if "pack" in done:
        log.info("blind pack: %s", done["pack"].get("viewer"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
