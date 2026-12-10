"""Milestone 8, Wave 0G: an audio-to-audio "emotional reference factory" (Seed-VC v1 / v2 -> ESpeech).

    subs_env/bin/python -m research.exp_m8_w0g_ref_factory
        --selection output/exp_m8_w0/w0d_blind/scenes_selection.json
        --donors-dir ~/subs_voiceover_shared/models/dialogs_ru_raw
        --seedvc-python ~/subs_voiceover_shared/tmp_seedvc/env/bin/python
        --out-dir output/exp_m8_w0/w0g_ref_factory
        [--seedvc-repo ~/subs_voiceover_shared/tmp_seedvc/repo]
        [--w0d-dir output/exp_m8_w0/w0d_blind] [--w0f-dir output/exp_m8_w0/w0f_whisper]
        [--device cuda] [--seed 42]
        [--stop-after donors|convert|refcheck|espeech|score|pack] [--dry-run] [--force]

Question: Wave 0A showed ESpeech copies emotion from a clean studio Russian reference but takes the donor's
timbre with it. Does converting the emotional donor clip into the hero's timbre first (Seed-VC, target = the hero's
calm Russian reference that ``M7_calm`` clones) keep the emotion and the hero's voice? Plan:
``docs/m8_emotions_wave0fg_plan.md``, section 3. Four heroes (2 M / 2 F), their 0D lines plus the 0A
``homograph_question`` line (17 lines), three emotions (``whisper``, ``angry``, ``sad``), two converters
(``seedvc_v1``: Whisper content features; ``seedvc_v2``: CFM + AR with ``convert_style=False``, timbre only).

Every stage keeps its result in ``--out-dir`` and is skipped when it is there (``--force`` redoes them):

1. ``donors.json``: Dialogs (``langswap/dialogs-ru-emotional-conversations``, OpenRAIL) candidates per sex x
   emotion, downloaded one by one (never the whole dataset), checked, scored (audeering arousal), up to 3 kept per
   sex x emotion (``angry`` also keeps the local paired ``.energetic.wav`` donor); each written as the Seed-VC
   input (24 kHz mono, -3 dBFS peak, no trailing silence).
2. ``convert.json``: every hero x emotion x donor through Seed-VC v1 (one subprocess, one model load), then v2
   (another subprocess); each in the temporary Seed-VC environment with ``cwd`` = the pinned repo. Cached per WAV.
3. ``refcheck.json``: the converted clips scored (hero similarity, arousal, voicing, CER on the donor transcript,
   defects); the best per hero x emotion x converter picked by an explicit order and written as the ESpeech
   reference (``stt.ru_samples.finish``).
4. ``espeech.json``: one ``voiceover.f5_worker`` run: 17 lines x 3 emotions x 2 converters (102 takes, seed
   1001, production ``nfe`` / ``prefix`` / ``slack``) plus 4 new ``M7_calm`` takes of the homograph line; every
   take through the production trim (``w0cf.score_arm_line``) with raw / final levels kept.
5. ``score.json`` + ``report_0g.json`` / ``report_0g.md``: every take and every ``M7_calm`` baseline scored with
   one scorer (``Scorer0C``, no second trim); the pre-registered gate per converter x emotion, the GO decision and
   the Wave 0H escalation check, written before any pack.
6. ``pack.json`` (+ ``blind_pack/`` only when the gate passed on ``angry`` or ``whisper``): the video-synced blind
   pack (0D machinery: -12 dB ducking, -16 LUFS). Viewer:
   ``subs_env/bin/python -m ui.blind_listen output/exp_m8_w0/w0g_ref_factory/blind_pack``.

``--dry-run`` only checks the inputs and prints the plan: no model is loaded, nothing is downloaded or written.
Downloaded dataset files are only read as audio / CSV; nothing is ever executed from ``--donors-dir``. Seed-VC is
never imported into ``subs_env``: it runs as ``<seedvc-python> -I -c SEEDVC_CODE`` with the pinned repo as ``cwd``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from research import exp_m8_w0a_espeech as w0a
from research import exp_m8_w0b_xvoice as w0b
from research import exp_m8_w0c_fish as w0cf
from research import exp_m8_w0c_indextts as w0ci
from research import exp_m8_w0d_blind as w0d
from research import exp_m8_w0f_whisper as w0f
from stt.runner import REPO_ROOT, load_json
from utils.atomic_io import write_text_atomic

log = logging.getLogger("research.exp_m8_w0g_ref_factory")

STAGES: tuple[str, ...] = ("donors", "convert", "refcheck", "espeech", "score", "pack")
SHARED = Path("~/subs_voiceover_shared").expanduser()
W0D_DIR = REPO_ROOT / "output" / "exp_m8_w0" / "w0d_blind"
W0F_DIR = REPO_ROOT / "output" / "exp_m8_w0" / "w0f_whisper"
DEFAULT_SELECTION = W0D_DIR / "scenes_selection.json"
DEFAULT_OUT = REPO_ROOT / "output" / "exp_m8_w0" / "w0g_ref_factory"
DEFAULT_DONORS_DIR = SHARED / "models" / "dialogs_ru_raw"
DEFAULT_SEEDVC_PYTHON = SHARED / "tmp_seedvc" / "env" / "bin" / "python"
DEFAULT_SEEDVC_REPO = SHARED / "tmp_seedvc" / "repo"
LOCAL_DONORS_DIR = REPO_ROOT / "models" / "espeech_donors"

# --- heroes and lines (plan section 3, test matrix) ---
HERO_SCENES: dict[str, tuple[str, ...]] = {
    "superman__S02_Perry_White": ("g04_superman_perry_angry_c291", "g05_superman_perry_whisper_c213",
                                  "g06_superman_perry_whisper_c292"),
    "survivor__S13_Rick_Devens": ("g16_survivor_rick_angry_c784", "g17_survivor_rick_excited_c869",
                                  "g18_survivor_rick_neutral_c387"),
    "tar__S03_Leslie": ("g08_tar_leslie_angry_c800", "g10_tar_leslie_excited_c687", "g11_tar_leslie_sad_c851",
                        "g12_tar_leslie_neutral_c782"),
    "survivor__S04_Genevieve_Mushaluk": ("g13_survivor_genevieve_sad_c15", "g14_survivor_genevieve_sad_c18",
                                         "g15_survivor_genevieve_whisper_c298"),
}
HOMOGRAPH_ID = "homograph_question"
EMOTIONS: tuple[str, ...] = ("whisper", "angry", "sad")
CONVERTERS: tuple[str, ...] = ("seedvc_v1", "seedvc_v2")
SEXES: tuple[str, ...] = ("male", "female")
ESPEECH_SEED = 1001
M7_ARM = "M7_calm"

# --- donors (Dialogs, OpenRAIL) ---
DONOR_SPEAKERS: dict[str, str] = w0f.DONOR_SPEAKERS  # male: D, female: M
LOCAL_ENERGETIC: dict[str, str] = {"male": "dialogs_D_neutral", "female": "dialogs_masha"}
DONOR_SECONDS: dict[str, tuple[float, float]] = {"whisper": (4.0, 9.5), "angry": (5.0, 9.0), "sad": (5.0, 9.0)}
DOWNLOAD_CAP: dict[str, int] = {"whisper": 15, "angry": 10, "sad": 10}  # candidates looked at per sex x emotion
DONORS_PER_CELL = 3
ANGRY_DIALOGS_KEEP = 2  # + the local .energetic.wav donor = 3
MIN_RMS_DBFS: dict[str, float] = {"whisper": -56.0, "angry": w0f.MIN_DONOR_RMS_DBFS, "sad": w0f.MIN_DONOR_RMS_DBFS}
WHISPER_MAX_VOICED = w0f.WHISPER_MAX_VOICED  # 0.20
DONOR_TARGET_S = 7.0
SEEDVC_RATE = 24_000

# --- Seed-VC (pinned upstream defaults; checked in inference.py / inference_v2.py of the pinned repo) ---
SEEDVC_PARAMS: dict[str, dict[str, Any]] = {
    "seedvc_v1": {"diffusion_steps": 30, "length_adjust": 1.0, "inference_cfg_rate": 0.7, "f0_condition": False,
                  "auto_f0_adjust": False, "semi_tone_shift": 0, "fp16": True, "checkpoint": None, "config": None},
    "seedvc_v2": {"diffusion_steps": 30, "length_adjust": 1.0, "intelligebility_cfg_rate": 0.7,
                  "similarity_cfg_rate": 0.7, "top_p": 0.9, "temperature": 1.0, "repetition_penalty": 1.0,
                  "convert_style": False, "anonymization_only": False, "compile": False,
                  "ar_checkpoint_path": None, "cfm_checkpoint_path": None},
}

# The conversion, run with ``<seedvc-python> -I -c SEEDVC_CODE job.json results.json`` and cwd = the pinned repo
# (``configs/v2/vc_wrapper.yaml`` and ``./checkpoints`` resolve there). One converter per process: the process ends
# after its batch, which frees all of its video memory.
SEEDVC_CODE = r'''
import argparse, glob, json, os, random, shutil, sys, tempfile, time, traceback
repo = os.getcwd()
sys.path.insert(0, repo)
job = json.load(open(sys.argv[1], encoding="utf-8"))
import numpy as np
import soundfile as sf
import torch
import yaml

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

conv, p = job["converter"], job["params"]
info = {"converter": conv, "cuda": torch.cuda.is_available(), "torch": torch.__version__, "models": {}}
out = []
started = time.time()
if conv == "seedvc_v1":
    import inference as m  # sets HF_HUB_CACHE = ./checkpoints/hf_cache (cwd = repo)
    from hf_utils import load_custom_model_from_hf
    args = argparse.Namespace(source=None, target=None, output=None, **p)
    cached = m.load_models(args)
    m.load_models = lambda _args: cached  # main() runs the upstream loop with the models loaded once
    ckpt, cfg_path = load_custom_model_from_hf("Plachta/Seed-VC",
                                               "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
                                               "config_dit_mel_seed_uvit_whisper_small_wavenet.yml")
    mp = yaml.safe_load(open(cfg_path, encoding="utf-8"))["model_params"]
    info["models"] = {"dit": "Plachta/Seed-VC/DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
                      "config": "Plachta/Seed-VC/config_dit_mel_seed_uvit_whisper_small_wavenet.yml",
                      "vocoder": (mp.get("vocoder") or {}).get("name"),
                      "speech_tokenizer": (mp.get("speech_tokenizer") or {}).get("name"),
                      "style_encoder": "funasr/campplus/campplus_cn_common.bin"}
else:
    import inference_v2 as m
    import modules.v2.vc_wrapper as vw
    args = argparse.Namespace(**p)
    wrapper = m.load_v2_models(args)
    cfg = yaml.safe_load(open("configs/v2/vc_wrapper.yaml", encoding="utf-8"))
    info["models"] = {"cfm": f"{vw.DEFAULT_REPO_ID}/{vw.DEFAULT_CFM_CHECKPOINT}",
                      "ar": f"{vw.DEFAULT_REPO_ID}/{vw.DEFAULT_AR_CHECKPOINT}",
                      "content_narrow": f"{vw.DEFAULT_CE_REPO_ID}/{vw.DEFAULT_CE_NARROW_CHECKPOINT}",
                      "content_wide": f"{vw.DEFAULT_CE_REPO_ID}/{vw.DEFAULT_CE_WIDE_CHECKPOINT}",
                      "style_encoder": f"{vw.DEFAULT_SE_REPO_ID}/{vw.DEFAULT_SE_CHECKPOINT}",
                      "vocoder": (cfg.get("vocoder") or {}).get("pretrained_model_name_or_path"),
                      "tokenizer": (cfg.get("content_extractor_narrow") or {}).get("tokenizer_name"),
                      "ssl_model": (cfg.get("content_extractor_narrow") or {}).get("ssl_model_name")}
info["load_s"] = round(time.time() - started, 1)
for item in job["items"]:
    rec = {"key": item["key"], "error": None}
    t0 = time.time()
    try:
        seed_all(int(job["seed"]))
        os.makedirs(os.path.dirname(item["out_wav"]), exist_ok=True)
        tmp = item["out_wav"] + ".tmp.wav"
        if conv == "seedvc_v1":
            work = tempfile.mkdtemp(dir=os.path.dirname(item["out_wav"]))
            try:
                args.source, args.target, args.output = item["source"], item["target"], work
                m.main(args)
                made = glob.glob(os.path.join(work, "*.wav"))
                if len(made) != 1:
                    raise RuntimeError(f"expected one output WAV, got {len(made)}")
                shutil.move(made[0], tmp)
            finally:
                shutil.rmtree(work, ignore_errors=True)
        else:
            full = None
            for _mp3, audio in wrapper.convert_voice_with_streaming(
                    source_audio_path=item["source"], target_audio_path=item["target"],
                    diffusion_steps=p["diffusion_steps"], length_adjust=p["length_adjust"],
                    intelligebility_cfg_rate=p["intelligebility_cfg_rate"],
                    similarity_cfg_rate=p["similarity_cfg_rate"], top_p=p["top_p"], temperature=p["temperature"],
                    repetition_penalty=p["repetition_penalty"], convert_style=p["convert_style"],
                    anonymization_only=p["anonymization_only"], device=m.device, dtype=m.dtype,
                    stream_output=True):
                if audio is not None:
                    full = audio
            if full is None:
                raise RuntimeError("Seed-VC v2 returned no audio")
            sr, wave = full
            sf.write(tmp, np.asarray(wave, dtype=np.float32), int(sr), subtype="FLOAT", format="WAV")
        os.replace(tmp, item["out_wav"])
        back = sf.info(item["out_wav"])
        rec.update(rate=int(back.samplerate), seconds=round(back.frames / back.samplerate, 3))
    except Exception as exc:
        rec["error"] = (type(exc).__name__ + ": " + str(exc))[:500]
        rec["trace"] = traceback.format_exc()[-1500:]
    rec["elapsed_s"] = round(time.time() - t0, 2)
    out.append(rec)
info["total_s"] = round(time.time() - started, 1)
if torch.cuda.is_available():
    info["max_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
json.dump({"info": info, "items": out}, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
'''

# --- reference check (stage 3) ---
REF_MAX_CER: dict[str, float] = {"whisper": 0.60, "angry": 0.35, "sad": 0.35}
REF_MIN_COS = 0.40
REF_RULES: dict[str, str] = {
    "filter": "no error, no audio flags, CER on the donor transcript <= REF_MAX_CER (whisper 0.60, angry/sad 0.35); "
              "if nothing passes, the least bad clip is kept with a warning",
    "angry": "cos_centroid >= 0.40 first, then the highest arousal + cos_centroid - CER",
    "whisper": "voiced_ratio <= 0.20 first, then the highest cos_centroid - CER - voiced_ratio",
    "sad": "cos_centroid >= 0.40 first, then arousal below the hero's calm_ru arousal, then the highest "
           "cos_centroid - arousal - CER",
}

# --- gate (pre-registered, plan section 3) ---
GATE_COS = 0.45
GATE_CONTINUITY = -0.05
GATE_TRANSFER = 0.40
MIN_TRANSFER_DEN = 0.05
GATE_CER = 0.01
WHISPER_CER_WARN = w0f.CER_WARN  # 0.10
VOICED_ABS, VOICED_REL = w0f.VOICED_ABS, w0f.VOICED_REL
GO_EMOTIONS: tuple[str, ...] = ("angry", "whisper")

# --- blind pack ---
PACK_SCENES: dict[str, tuple[str, ...]] = {
    "whisper": ("g05_superman_perry_whisper_c213", "g06_superman_perry_whisper_c292",
                "g15_survivor_genevieve_whisper_c298"),
    "angry": ("g04_superman_perry_angry_c291", "g08_tar_leslie_angry_c800", "g16_survivor_rick_angry_c784"),
    "sad": ("g11_tar_leslie_sad_c851", "g13_survivor_genevieve_sad_c15", "g14_survivor_genevieve_sad_c18"),
    "neutral": ("g12_tar_leslie_neutral_c782", "g18_survivor_rick_neutral_c387"),
}
PACK_REF: dict[str, str] = {"whisper": "whisper", "angry": "angry", "sad": "sad", "neutral": "angry"}
F2_ARM = w0f.F2_ARM  # "0F-2"
ARM_DESCRIPTIONS: dict[str, str] = {
    M7_ARM: "production: calm Russian reference -> ESpeech",
    "seedvc_v1": "Dialogs emotional donor converted into the hero's timbre by Seed-VC v1 -> ESpeech",
    "seedvc_v2": "Dialogs emotional donor converted into the hero's timbre by Seed-VC v2 (convert_style off) "
                 "-> ESpeech",
    F2_ARM: "Wave 0F: WORLD vocoder whisper over the M7_calm take (tilt_high)",
}
PACK_TITLE = "Эмоции в озвучке: слепое сравнение (голос героя)"
PACK_TAGS: tuple[str, ...] = ("Попал в эмоцию", "Ровно / нет эмоции", "Настоящий шёпот", "Чужой голос",
                              "Неразборчиво", "Искажение / брак", "Вылез за тайминг")
PACK_DESCRIPTION = ("Сцены из фильма и шоу. В каждой сцене несколько вариантов русской озвучки одной и той же "
                    "реплики, под буквами в случайном порядке. Оцените, какой вариант лучше передаёт манеру "
                    "оригинала, звучит разборчиво, чисто и тем же голосом героя.")
EXTRA_LEAK_WORDS: tuple[str, ...] = ("0G", "seedvc", "seed-vc", "v1", "v2", "0F-2", "0F", "WORLD", "Dialogs",
                                     "factory", "donor")
PACK_INFO_KEYS: tuple[str, ...] = ("seconds", "window_s", "overflow_s", "overflows", "rms_dbfs", "lufs",
                                   "voiced_ratio", "f0_median_hz", "arousal", "cer", "stress_errors",
                                   "cos_centroid", "cos_m7", "continuity_delta")


# --- small helpers ----------------------------------------------------------------------------------------------------
def save_json(path: Path, data: Any) -> None:
    w0b.save_json(path, data)  # finite numbers, UTF-8, ensure_ascii=False, atomic


def arm_key(converter: str, emotion: str) -> str:
    return f"{converter}__{emotion}"


def git_sha(repo: Path) -> str | None:
    try:
        proc = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True)
        return proc.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def homograph_line() -> dict[str, Any]:
    """The 0A ``homograph_question`` line with 0A's duration rule (its window is its duration)."""
    test = next(t for t in w0a.TEST_LINES if t.id == HOMOGRAPH_ID)
    duration = w0a.line_duration(test.text, w0a.load_target_rate())
    return {"text": test.text, "listen": list(test.listen), "f5_duration": duration, "window_s": duration}


def hero_lines(prep: Mapping[str, Any], selection: Mapping[str, Any],
               homograph: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """The 17 test lines: per hero its 0D scenes (``tts_text``, ``f5_duration``, ``window_s`` from ``prepare.json``)
    plus the 0A homograph line."""
    scenes = {s["id"]: s for s in selection["scenes"]}
    homograph = homograph or homograph_line()
    lines = []
    for hero, sids in HERO_SCENES.items():
        for sid in sids:
            if sid not in scenes or sid not in prep["scenes"]:
                raise SystemExit(f"scene {sid} is missing from the selection or prepare.json")
            if scenes[sid]["character_id"] != hero:
                raise SystemExit(f"scene {sid} belongs to {scenes[sid]['character_id']}, not {hero}")
            line = prep["scenes"][sid]
            lines.append({"line_key": sid, "hero": hero, "scene": sid, "line_emotion": scenes[sid]["emotion"],
                          "text": line["tts_text"], "duration": line["f5_duration"], "window_s": line["window_s"],
                          "listen": list(line.get("listen") or [])})
        lines.append({"line_key": f"{hero}__{HOMOGRAPH_ID}", "hero": hero, "scene": None,
                      "line_emotion": "homograph", "text": homograph["text"], "duration": homograph["f5_duration"],
                      "window_s": homograph["window_s"], "listen": list(homograph["listen"])})
    return lines


def hero_sex(character: Mapping[str, Any]) -> str:
    sex = str(character.get("sex") or "")
    if sex not in SEXES:
        raise RuntimeError(f"{character.get('id')}: unknown sex {sex!r}")
    return sex


# --- stage 1: donors --------------------------------------------------------------------------------------------------
def cell_candidates(rows: Sequence[Mapping[str, Any]], sex: str, emotion: str) -> list[dict[str, Any]]:
    """Dialogs rows of the sex's speaker and the emotion in the cell's length window, nearest to 7 s first, capped
    at ``DOWNLOAD_CAP`` (a deterministic order: no dataset-wide download)."""
    lo, hi = DONOR_SECONDS[emotion]
    speaker = DONOR_SPEAKERS[sex]
    found = [dict(r) for r in rows if r.get("emotion") == emotion and r.get("speaker_id") == speaker
             and lo <= float(r["duration"]) <= hi]
    found.sort(key=lambda r: (abs(float(r["duration"]) - DONOR_TARGET_S), str(r["audio_path"])))
    return found[:DOWNLOAD_CAP[emotion]]


def donor_problems(acoustic: Mapping[str, Any], emotion: str) -> list[str]:
    """``w0f.inspect_donor`` problems with the 0G thresholds: the level floor per emotion (whispers are quiet and
    get peak-normalized before Seed-VC) and the voicing ceiling only for whispers."""
    base = [p for p in acoustic.get("problems") or [] if p not in ("too_quiet", "not_whisper")]
    rms, voiced = w0b.num(acoustic.get("rms_dbfs")), w0b.num(acoustic.get("voiced_ratio"))
    if rms is None or rms < MIN_RMS_DBFS[emotion]:
        base.append("too_quiet")
    if emotion == "whisper" and (voiced is None or voiced > WHISPER_MAX_VOICED):
        base.append("not_whisper")
    return base


def check_donor(wav: Path, text: str, emotion: str, scorer: Any) -> dict[str, Any]:
    acoustic = w0f.inspect_donor(wav, text)
    acoustic["problems"] = donor_problems(acoustic, emotion)
    audio, rate = w0b.read_span(wav, 0.0, 1e9)
    emo = w0b.describe(audio, rate, scorer, text)
    return {"acoustic": acoustic, "arousal": w0b.num(emo.get("arousal")), "valence": w0b.num(emo.get("valence")),
            "emo": emo.get("emo")}


def pick_cell(cands: Sequence[Mapping[str, Any]], emotion: str) -> list[Mapping[str, Any]]:
    """The kept Dialogs donors of a cell: whisper by the least voicing then length nearest to 7 s; angry by the
    highest arousal (``ANGRY_DIALOGS_KEEP``); sad by the lowest arousal."""
    clean = [c for c in cands if not c.get("error") and not c["acoustic"]["problems"]
             and w0b.num(c.get("arousal")) is not None]
    if emotion == "whisper":
        clean.sort(key=lambda c: (
            (v if (v := w0b.num(c["acoustic"].get("voiced_ratio"))) is not None else 1.0),
            abs(float(c["acoustic"]["seconds"]) - DONOR_TARGET_S),
        ))
        return clean[:DONORS_PER_CELL]
    if emotion == "angry":
        clean.sort(key=lambda c: -float(c["arousal"]))
        return clean[:ANGRY_DIALOGS_KEEP]
    clean.sort(key=lambda c: float(c["arousal"]))
    return clean[:DONORS_PER_CELL]


def write_seedvc_input(src: Path, out: Path) -> dict[str, Any]:
    """The Seed-VC source clip: 24 kHz mono, short edge fades, -3 dBFS peak (``w0b.stitch_reference``); no trailing
    silence (Seed-VC should convert speech, not a second of silence)."""
    audio, rate = w0b.read_span(src, 0.0, 1e9)
    w0b.write_wav(out, w0b.stitch_reference([audio], rate, SEEDVC_RATE), SEEDVC_RATE, subtype="PCM_16")
    return {"wav": str(out), **w0f.loudness(out)}


def donor_record(cand: Mapping[str, Any], sex: str, emotion: str, source: str, out_dir: Path) -> dict[str, Any]:
    stem = Path(str(cand["audio_path"])).stem
    donor_id = f"{sex}_{emotion}_{source}_{w0b.slug(stem)}"
    seedvc = write_seedvc_input(Path(cand["wav"]), out_dir / "donors" / "seedvc_in" / f"{donor_id}.wav")
    acoustic = cand["acoustic"]
    return {"donor_id": donor_id, "sex": sex, "emotion": emotion, "source": source,
            "speaker_id": cand.get("speaker_id"), "audio_path": cand["audio_path"], "source_wav": cand["wav"],
            "seedvc_wav": seedvc["wav"], "seedvc_level": seedvc, "text": str(cand.get("text") or "").strip(),
            "accent_text": cand.get("accent_text"), "duration": acoustic.get("seconds"),
            "voiced_ratio": acoustic.get("voiced_ratio"), "rms_dbfs": acoustic.get("rms_dbfs"),
            "arousal": cand.get("arousal"), "valence": cand.get("valence"), "emo": cand.get("emo"),
            "problems": list(acoustic.get("problems") or []), "acoustic": acoustic}


def stage_donors(out_dir: Path, donors_dir: Path, scorer: Any, force: bool = False,
                 fetch: Callable[[str, Path], Path] = w0f.hf_fetch) -> dict[str, Any]:
    """Stage 1: ``donors.json``: per sex x emotion every looked-at candidate with its checks and arousal, up to 3
    kept (``angry``: the local ``.energetic.wav`` donor + 2 Dialogs clips), each written as the Seed-VC input."""
    path = out_dir / "donors.json"
    if path.is_file() and not force:
        log.info("donors: %s exists, kept", path)
        return load_json(path)
    meta = donors_dir / "metadata.csv"
    if not meta.is_file():
        meta = fetch("metadata.csv", donors_dir)
    rows = w0f.read_metadata(meta)
    candidates: dict[str, list[dict[str, Any]]] = {}
    picked: dict[str, dict[str, list[dict[str, Any]]]] = {sex: {} for sex in SEXES}
    warnings: list[str] = []
    for sex in SEXES:
        for emotion in EMOTIONS:
            cell = f"{sex}/{emotion}"
            cands = cell_candidates(rows, sex, emotion)
            log.info("donors: %s: %d candidates to check", cell, len(cands))
            for cand in cands:
                try:
                    wav = fetch(str(cand["audio_path"]), donors_dir)
                    cand["wav"] = str(wav)
                    cand.update(check_donor(wav, str(cand.get("text") or ""), emotion, scorer))
                    cand["error"] = None
                except Exception as exc:  # noqa: BLE001 - one bad file never stops the stage; it is recorded
                    cand["error"] = f"{type(exc).__name__}: {exc}"[:300]
                    cand["acoustic"] = {"problems": ["error"]}
            kept: list[dict[str, Any]] = []
            if emotion == "angry":
                local = LOCAL_DONORS_DIR / f"{LOCAL_ENERGETIC[sex]}.energetic.wav"
                if local.is_file():
                    text = local.with_suffix(".txt").read_text(encoding="utf-8").strip() \
                        if local.with_suffix(".txt").is_file() else ""
                    entry: dict[str, Any] = {"audio_path": local.name, "speaker_id": LOCAL_ENERGETIC[sex],
                                             "wav": str(local), "text": text, "accent_text": None, "error": None,
                                             **check_donor(local, text, emotion, scorer)}
                    kept.append(donor_record(entry, sex, emotion, "local_energetic", out_dir))
                    if entry["acoustic"]["problems"]:
                        warnings.append(f"{cell}: local energetic donor has problems "
                                        f"{entry['acoustic']['problems']} (kept anyway)")
                else:
                    warnings.append(f"{cell}: local energetic donor {local} is missing")
            best = pick_cell(cands, emotion)
            for cand in cands:
                cand["picked"] = any(cand is b for b in best)
            kept += [donor_record(c, sex, emotion, "dialogs", out_dir) for c in best]
            if len(kept) < DONORS_PER_CELL:
                warnings.append(f"{cell}: only {len(kept)} donor(s) kept")
            picked[sex][emotion] = kept
            candidates[cell] = cands
    for warning in warnings:
        log.warning("donors: %s", warning)
    report = {"dataset": w0f.DATASET_REPO, "license": w0f.DATASET_LICENSE, "metadata": str(meta),
              "speakers": DONOR_SPEAKERS, "local_energetic": LOCAL_ENERGETIC,
              "rules": {"seconds": {k: list(v) for k, v in DONOR_SECONDS.items()}, "download_cap": DOWNLOAD_CAP,
                        "min_rms_dbfs": MIN_RMS_DBFS, "whisper_max_voiced": WHISPER_MAX_VOICED,
                        "pick": {"whisper": "least voicing, then length nearest to 7 s",
                                 "angry": f"local .energetic.wav + {ANGRY_DIALOGS_KEEP} highest arousal",
                                 "sad": "lowest arousal"},
                        "seedvc_input": "24 kHz mono, -3 dBFS peak, 10 ms fades, no trailing silence"},
              "candidates": candidates, "picked": picked, "warnings": warnings}
    save_json(path, report)
    return load_json(path)


def donor_index(donors: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {d["donor_id"]: d for cells in (donors.get("picked") or {}).values() for ds in cells.values() for d in ds}


# --- stage 2: Seed-VC conversion --------------------------------------------------------------------------------------
def convert_items(characters: Mapping[str, Mapping[str, Any]], donors: Mapping[str, Any], out_dir: Path,
                  converter: str) -> list[dict[str, Any]]:
    """Every hero x emotion x same-sex donor; the target timbre is always the hero's calm Russian reference."""
    items = []
    for hero in HERO_SCENES:
        character = characters[hero]
        sex = hero_sex(character)
        for emotion in EMOTIONS:
            for donor in ((donors.get("picked") or {}).get(sex) or {}).get(emotion) or []:
                key = f"{hero}__{emotion}__{donor['donor_id']}__{converter}"
                items.append({"key": key, "hero": hero, "emotion": emotion, "donor_id": donor["donor_id"],
                              "converter": converter, "source": donor["seedvc_wav"],
                              "target": character["calm_ru_wav"],
                              "out_wav": str(out_dir / "convert" / converter / f"{key}.wav")})
    return items


def seedvc_env(repo: Path) -> dict[str, str]:
    """The environment of the Seed-VC process: ``subs_env/bin`` first on ``PATH`` (its ``ffmpeg`` for pydub) and
    every Hugging Face download of both converters in ``<repo>/checkpoints/hf_cache`` (v1 sets the same path
    itself), so the cleanup after the verdict is one folder."""
    env = dict(os.environ)
    env["PATH"] = str(REPO_ROOT / "subs_env" / "bin") + os.pathsep + env.get("PATH", "")
    env["HF_HUB_CACHE"] = str(repo / "checkpoints" / "hf_cache")
    env.pop("PYTHONPATH", None)
    return env


def run_seedvc(job: Mapping[str, Any], work: Path, python: Path, repo: Path) -> dict[str, Any]:
    """One Seed-VC batch in its own process (``python -I -c SEEDVC_CODE``, cwd = the pinned repo); the process
    exits afterwards, which frees all of its video memory."""
    work.mkdir(parents=True, exist_ok=True)
    job_path, out = work / "job.json", work / "results.json"
    write_text_atomic(job_path, json.dumps(job, ensure_ascii=False, indent=1))
    if out.is_file():
        out.unlink()
    with (work / "seedvc.log").open("w", encoding="utf-8") as log_file:
        proc = subprocess.run([str(python), "-I", "-c", SEEDVC_CODE, str(job_path), str(out)], cwd=str(repo),
                              env=seedvc_env(repo), stdout=log_file, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0 or not out.is_file():
        tail = (work / "seedvc.log").read_text(encoding="utf-8", errors="replace")[-800:]
        raise RuntimeError(f"Seed-VC {job['converter']} subprocess failed ({proc.returncode}): {tail}")
    return dict(load_json(out))


def stage_convert(out_dir: Path, characters: Mapping[str, Mapping[str, Any]], donors: Mapping[str, Any],
                  seedvc_python: Path, seedvc_repo: Path, scorer: Any, seed: int = 42, force: bool = False,
                  runner: Callable[[Mapping[str, Any], Path, Path, Path], dict[str, Any]] = run_seedvc
                  ) -> dict[str, Any]:
    """Stage 2: ``convert.json``. The scorer is closed first; then one subprocess per converter (v1, then v2), each
    only for the WAVs that are not there yet (``--force`` redoes them)."""
    path = out_dir / "convert.json"
    if path.is_file() and not force:
        log.info("convert: %s exists, kept", path)
        return load_json(path)
    scorer.close()  # the video memory goes to Seed-VC
    sha = git_sha(seedvc_repo)
    runs: dict[str, Any] = {}
    entries: list[dict[str, Any]] = []
    for converter in CONVERTERS:
        items = convert_items(characters, donors, out_dir, converter)
        todo = [i for i in items if force or not Path(i["out_wav"]).is_file()]
        results: dict[str, dict[str, Any]] = {}
        run_info: dict[str, Any] = {"items": len(items), "todo": len(todo), "error": None}
        if todo:
            log.info("convert: %s on %d clips (one subprocess)", converter, len(todo))
            started = time.monotonic()
            job = {"converter": converter, "params": SEEDVC_PARAMS[converter], "seed": seed, "items": todo}
            try:
                made = runner(job, out_dir / "convert" / f"work_{converter}", seedvc_python, seedvc_repo)
                results = {r["key"]: r for r in made.get("items") or []}
                run_info["info"] = made.get("info")
            except Exception as exc:  # noqa: BLE001 - recorded; the other converter still runs
                run_info["error"] = f"{type(exc).__name__}: {exc}"[:1000]
                log.error("convert: %s failed: %s", converter, run_info["error"])
            run_info["elapsed_s"] = round(time.monotonic() - started, 1)
        else:
            log.info("convert: %s: all %d clips cached", converter, len(items))
            old = out_dir / "convert" / f"work_{converter}" / "results.json"
            if old.is_file():
                run_info["info"] = load_json(old).get("info")
        runs[converter] = run_info
        for item in items:
            entry = {k: item[k] for k in ("key", "hero", "emotion", "donor_id", "converter", "source", "target")}
            wav = Path(item["out_wav"])
            if item in todo:
                result = results.get(item["key"]) or {"error": run_info["error"] or "no result from Seed-VC"}
                entry.update(status="error" if result.get("error") or not wav.is_file() else "made",
                             error=result.get("error") or (None if wav.is_file() else "no WAV"),
                             elapsed_s=result.get("elapsed_s"))
            else:
                entry.update(status="cached", error=None, elapsed_s=None)
            if entry["status"] != "error":
                entry.update(wav=str(wav), level=w0f.loudness(wav))
            entries.append(entry)
    if not any(e["status"] != "error" for e in entries):
        save_json(out_dir / "convert_failed.json", {"runs": runs, "items": entries})
        raise RuntimeError(f"Seed-VC produced no clip: see {out_dir / 'convert_failed.json'}")
    report = {"seedvc_repo": str(seedvc_repo), "seedvc_sha": sha, "seedvc_python": str(seedvc_python),
              "seed": seed, "params": SEEDVC_PARAMS, "models": {c: ((runs[c].get("info") or {}).get("models"))
                                                                for c in CONVERTERS},
              "target": "the hero's calm_ru_wav (what M7_calm clones), never the English clip",
              "runs": runs, "items": entries}
    save_json(path, report)
    return load_json(path)


# --- stage 3: reference check -----------------------------------------------------------------------------------------
def hero_baseline(character: Mapping[str, Any], scorer: Any) -> tuple[dict[str, Any], np.ndarray]:
    """Arousal, voicing, level and voice print of the hero's calm Russian reference."""
    audio, rate = w0b.read_span(Path(character["calm_ru_wav"]), 0.0, 1e9)
    voice_print = scorer.voice_print(audio, rate)
    desc = w0b.describe(audio, rate, scorer, str(character.get("calm_ru_text") or ""))
    return ({"wav": character["calm_ru_wav"], **{k: desc.get(k) for k in ("arousal", "valence", "voiced_ratio",
                                                                          "f0_median_hz", "emo")},
             **w0f.loudness(Path(character["calm_ru_wav"])),
             "cos_centroid": w0b.cosine(voice_print, character["speaker_calm_centroid"]["vector"])}, voice_print)


def score_converted(wav: Path, donor: Mapping[str, Any], character: Mapping[str, Any], calm_print: Any,
                    scorer: Any) -> dict[str, Any]:
    from voiceover.speech_check import check_audio

    audio, rate = w0b.read_span(wav, 0.0, 1e9)
    voice_print = scorer.voice_print(audio, rate)
    desc = w0b.describe(audio, rate, scorer, donor["text"])
    check = check_audio(scorer.recognizer, donor["text"], audio, rate)
    level = w0f.loudness(wav)
    return {"cos_centroid": w0b.cosine(voice_print, character["speaker_calm_centroid"]["vector"]),
            "cos_calm_ru": w0b.cosine(voice_print, calm_print), "arousal": w0b.num(desc.get("arousal")),
            "valence": w0b.num(desc.get("valence")), "voiced_ratio": w0b.num(desc.get("voiced_ratio")),
            "f0_median_hz": w0b.num(desc.get("f0_median_hz")), "rms_dbfs": level["rms_dbfs"], "lufs": level["lufs"],
            "seconds": level["seconds"], "cer": w0b.num(check.get("cer")), "heard": check.get("heard"),
            "check_flags": check.get("flags"), "audio_flags": list(scorer.audio_flags(audio, rate))}


def _n(value: Any, default: float = 0.0) -> float:
    number = w0b.num(value)
    return default if number is None else number


def ref_rank(clip: Mapping[str, Any], emotion: str, calm_arousal: float | None) -> tuple[Any, ...]:
    """The explicit order of ``REF_RULES`` (smaller is better)."""
    cos, cer, arousal, voiced = _n(clip.get("cos_centroid")), _n(clip.get("cer"), 1.0), _n(clip.get("arousal")), \
        _n(clip.get("voiced_ratio"), 1.0)
    if emotion == "angry":
        return (cos < REF_MIN_COS, -(arousal + cos - cer))
    if emotion == "whisper":
        return (voiced > WHISPER_MAX_VOICED, -(cos - cer - voiced))
    below = calm_arousal is not None and arousal < calm_arousal
    return (cos < REF_MIN_COS, not below, -(cos - arousal - cer))


def ref_usable(clip: Mapping[str, Any], emotion: str) -> bool:
    cer = w0b.num(clip.get("cer"))
    return not clip.get("error") and not clip.get("audio_flags") and cer is not None and cer <= REF_MAX_CER[emotion]


def pick_ref(clips: Sequence[Mapping[str, Any]], emotion: str, calm_arousal: float | None
             ) -> tuple[Mapping[str, Any] | None, str | None]:
    """The best clip of a hero x emotion x converter and a warning when it had to fall back."""
    made = [c for c in clips if not c.get("error")]
    if not made:
        return None, "no converted clip"
    usable = [c for c in made if ref_usable(c, emotion)]
    if usable:
        return min(usable, key=lambda c: ref_rank(c, emotion, calm_arousal)), None
    best = min(made, key=lambda c: (len(c.get("audio_flags") or []), _n(c.get("cer"), 1.0),
                                    ref_rank(c, emotion, calm_arousal)))
    return best, (f"no clip passed the filter (flags / CER > {REF_MAX_CER[emotion]}); kept the least bad: "
                  f"CER {best.get('cer')}, flags {best.get('audio_flags')}")


def stage_refcheck(out_dir: Path, characters: Mapping[str, Mapping[str, Any]], donors: Mapping[str, Any],
                   convert: Mapping[str, Any], scorer: Any, force: bool = False) -> dict[str, Any]:
    """Stage 3: ``refcheck.json``: the hero baselines, every converted clip scored, one picked per hero x emotion x
    converter and written as the ESpeech reference (24 kHz, -3 dBFS peak, ``stt.ru_samples.finish``)."""
    path = out_dir / "refcheck.json"
    if path.is_file() and not force:
        log.info("refcheck: %s exists, kept", path)
        return load_json(path)
    index = donor_index(donors)
    heroes: dict[str, Any] = {}
    prints: dict[str, Any] = {}
    for hero in HERO_SCENES:
        heroes[hero], prints[hero] = hero_baseline(characters[hero], scorer)
    clips: list[dict[str, Any]] = []
    for item in convert.get("items") or []:
        donor = index[item["donor_id"]]
        entry: dict[str, Any] = {k: item.get(k) for k in ("key", "hero", "emotion", "donor_id", "converter", "wav")}
        entry.update(donor_source=donor["source"], donor_text=donor["text"], donor_arousal=donor.get("arousal"),
                     donor_voiced_ratio=donor.get("voiced_ratio"), error=item.get("error"))
        if not entry["error"]:
            try:
                entry.update(score_converted(Path(item["wav"]), donor, characters[item["hero"]], prints[item["hero"]],
                                             scorer))
            except Exception as exc:  # noqa: BLE001 - recorded, the clip is not picked
                entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
        clips.append(entry)
    picks: dict[str, dict[str, dict[str, Any]]] = {}
    warnings: list[str] = []
    for hero in HERO_SCENES:
        calm_arousal = w0b.num(heroes[hero].get("arousal"))
        for emotion in EMOTIONS:
            for converter in CONVERTERS:
                mine = [c for c in clips if c["hero"] == hero and c["emotion"] == emotion
                        and c["converter"] == converter]
                best, warning = pick_ref(mine, emotion, calm_arousal)
                for clip in mine:
                    clip.setdefault("picked", False)
                    if best is not None and clip["key"] == best["key"]:
                        clip["picked"] = True
                if warning:
                    warnings.append(f"{hero} {emotion} {converter}: {warning}")
                if best is None:
                    picks.setdefault(hero, {}).setdefault(emotion, {})[converter] = None
                    continue
                ref_path = out_dir / "refs" / converter / f"{hero}__{emotion}.wav"
                ref = w0f.write_donor_ref(Path(str(best["wav"])), str(best["donor_text"]), ref_path)
                picks.setdefault(hero, {}).setdefault(emotion, {})[converter] = {
                    "key": best["key"], "donor_id": best["donor_id"], "donor_source": best["donor_source"],
                    "converted_wav": best["wav"], "ref_wav": ref["wav"], "ref_text": ref["text"],
                    "donor_arousal": best.get("donor_arousal"), "ref_arousal": best.get("arousal"),
                    **{k: best.get(k) for k in ("cos_centroid", "cos_calm_ru", "voiced_ratio", "f0_median_hz",
                                                "rms_dbfs", "lufs", "seconds", "cer", "audio_flags")},
                    "ref_level": {k: ref.get(k) for k in ("seconds", "rms_dbfs", "lufs", "peak")},
                    "warning": warning}
    for warning in warnings:
        log.warning("refcheck: %s", warning)
    report = {"rules": REF_RULES, "max_cer": REF_MAX_CER, "min_cos": REF_MIN_COS, "heroes": heroes,
              "clips": clips, "picks": picks, "warnings": warnings}
    save_json(path, report)
    return load_json(path)


# --- stage 4: ESpeech -------------------------------------------------------------------------------------------------
def espeech_jobs(lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                 refcheck: Mapping[str, Any], out_dir: Path, device: str
                 ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The ``voiceover.f5_worker`` jobs (one per show settings group; the three shows share one): production
    ``model`` / ``nfe`` / ``prefix`` / ``slack_s`` with one fixed seed (``attempts`` 1, no rescue); every line x
    emotion x converter with the picked converted reference, plus ``M7_calm`` on the homograph lines. Also the
    takes that cannot be made (no reference)."""
    jobs: dict[str, dict[str, Any]] = {}
    missing: list[dict[str, Any]] = []
    picks = refcheck.get("picks") or {}
    for line in lines:
        character = characters[line["hero"]]
        settings = {**character["f5"], "device": device, "attempts": 1, "rescue": False,
                    "retry_lost_words": False, "audio_check": "report"}
        job = jobs.setdefault(json.dumps(settings, ensure_ascii=False, sort_keys=True), {**settings, "items": []})
        common = {"line_key": line["line_key"], "hero": line["hero"], "scene": line["scene"],
                  "character": line["hero"], "seed": ESPEECH_SEED, "take_seed": ESPEECH_SEED, "text": line["text"],
                  "duration": line["duration"], "window_s": line["window_s"],
                  **({"listen": list(line["listen"])} if line.get("listen") else {})}
        if line["scene"] is None:
            key = f"{line['line_key']}__{M7_ARM}"
            job["items"].append({**common, "key": key, "arm": M7_ARM, "emotion": None, "converter": None,
                                 "ref_wav": character["calm_ru_wav"], "ref_text": character["calm_ru_text"],
                                 "out_wav": str(out_dir / "espeech" / "raw" / f"{key}.wav")})
        for emotion in EMOTIONS:
            for converter in CONVERTERS:
                key = f"{line['line_key']}__{arm_key(converter, emotion)}"
                pick = ((picks.get(line["hero"]) or {}).get(emotion) or {}).get(converter)
                if not pick:
                    missing.append({**common, "key": key, "arm": arm_key(converter, emotion), "emotion": emotion,
                                    "converter": converter})
                    continue
                job["items"].append({**common, "key": key, "arm": arm_key(converter, emotion), "emotion": emotion,
                                     "converter": converter, "ref_wav": pick["ref_wav"], "ref_text": pick["ref_text"],
                                     "out_wav": str(out_dir / "espeech" / "raw" / f"{key}.wav")})
    return [j for j in jobs.values() if j["items"]], missing


ITEM_FIELDS = ("key", "line_key", "hero", "scene", "arm", "emotion", "converter", "seed", "text", "window_s")


def stage_espeech(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                  refcheck: Mapping[str, Any], scorer: Any, device: str = "cuda", force: bool = False,
                  runner: Callable[[Path, Path, Path], None] = w0a.run_f5_worker) -> dict[str, Any]:
    """Stage 4: ``espeech.json``. The scorer is closed first; one worker run; every take through the production
    trim (``w0cf.score_arm_line``, the scorer is loaded again for it) with raw / final level and the trimmed
    seconds kept (0F found the trim can eat soft whisper)."""
    path = out_dir / "espeech.json"
    if path.is_file() and not force:
        log.info("espeech: %s exists, kept", path)
        return load_json(path)
    jobs, missing = espeech_jobs(lines, characters, refcheck, out_dir, device)
    results: dict[str, dict[str, Any]] = {}
    items: list[dict[str, Any]] = []
    scorer.close()  # the video memory goes to the F5 worker
    for n, job in enumerate(jobs):
        items += job["items"]
        todo = []
        for item in job["items"]:
            wav = Path(item["out_wav"])
            take, tag = wav.with_suffix(".take.json"), wav.with_suffix(".ref_id")
            same = tag.is_file() and tag.read_text(encoding="utf-8").strip() == w0cf.ref_identity(item["ref_wav"])
            if not force and wav.is_file() and take.is_file() and same:
                results[item["key"]] = load_json(take)
            else:
                todo.append(item)
        if not todo:
            continue
        work = out_dir / "espeech" / f"job{n}"
        work.mkdir(parents=True, exist_ok=True)
        (out_dir / "espeech" / "raw").mkdir(parents=True, exist_ok=True)
        job_path, results_path = work / "job.json", work / "results.json"
        write_text_atomic(job_path, json.dumps({**job, "items": todo}, ensure_ascii=False, indent=1))
        log.info("espeech: ESpeech on %d takes (one f5_worker run)", len(todo))
        started = time.monotonic()
        runner(job_path, results_path, work / "f5_worker.log")
        log.info("espeech: worker done in %.0f s", time.monotonic() - started)
        made = {r["key"]: r for r in load_json(results_path)}
        results.update(made)
        for item in todo:
            result = made.get(item["key"]) or {}
            if not result.get("error") and Path(item["out_wav"]).is_file():
                save_json(Path(item["out_wav"]).with_suffix(".take.json"), result)
                write_text_atomic(Path(item["out_wav"]).with_suffix(".ref_id"), w0cf.ref_identity(item["ref_wav"]))
    takes: list[dict[str, Any]] = []
    for item in items:
        result = results.get(item["key"]) or {"error": "no result from the F5 worker"}
        entry: dict[str, Any] = {k: item.get(k) for k in ITEM_FIELDS}
        entry.update(ref_wav=item["ref_wav"], ref_text=item["ref_text"], error=result.get("error"),
                     worker_seed=result.get("seed"), worker_check=result.get("check"))
        raw = Path(item["out_wav"])
        if not entry["error"] and raw.is_file():
            final = out_dir / "espeech" / "final" / f"{item['key']}.wav"
            scored = w0cf.score_arm_line(raw, item, characters[item["hero"]], scorer, final)
            entry.update({k: v for k, v in scored.items() if k != "voice_print"})
            entry["raw_level"] = w0f.loudness(raw)
            entry["final_level"] = w0f.loudness(final)
            entry["trim_removed_s"] = round(entry["raw_level"]["seconds"] - entry["final_level"]["seconds"], 3)
        elif not entry["error"]:
            entry["error"] = "no take"
        takes.append(entry)
    takes += [{**{k: m.get(k) for k in ITEM_FIELDS}, "error": "no converted reference"} for m in missing]
    report = {"seed": ESPEECH_SEED, "jobs": [{k: v for k, v in j.items() if k != "items"} for j in jobs],
              "takes": takes, "missing": len(missing)}
    save_json(path, report)
    return load_json(path)


# --- stage 5: scores and the gate -------------------------------------------------------------------------------------
def transfer(out: Any, base: Any, ref: Any, calm: Any) -> float | None:
    """0A's arousal transfer ``(out_emo - out_m7) / (ref_emo - hero_calm)``; None when the reference gap is not
    above ``MIN_TRANSFER_DEN``."""
    o, b, r, c = (w0b.num(v) for v in (out, base, ref, calm))
    if None in (o, b, r, c) or r - c <= MIN_TRANSFER_DEN:  # type: ignore[operator]
        return None
    return (o - b) / (r - c)  # type: ignore[operator]


def stage_score(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                w0d_dir: Path, espeech: Mapping[str, Any], refcheck: Mapping[str, Any], scorer: Any,
                force: bool = False) -> dict[str, Any]:
    """Stage 5: ``score.json``: every take and its line's ``M7_calm`` scored with one scorer (``w0f.score_take``:
    no second trim), the identity / emotion numbers against M7, the summary and the gate."""
    path = out_dir / "score.json"
    if path.is_file() and not force:
        log.info("score: %s exists, kept", path)
        return load_json(path)
    by_key = {t["key"]: t for t in espeech.get("takes") or []}
    picks = refcheck.get("picks") or {}
    heroes = refcheck.get("heroes") or {}
    out_lines: dict[str, Any] = {}
    for line in lines:
        lk, hero = line["line_key"], line["hero"]
        character = characters[hero]
        item = {"text": line["text"], "listen": list(line.get("listen") or []), "window_s": line["window_s"]}
        sources: dict[str, Path | None] = {}
        if line["scene"]:
            sources[M7_ARM] = w0f.m7_wav(w0d_dir, line["scene"])
        else:
            m7 = by_key.get(f"{lk}__{M7_ARM}") or {}
            sources[M7_ARM] = Path(m7["wav"]) if not m7.get("error") and m7.get("wav") else None
        for emotion in EMOTIONS:
            for converter in CONVERTERS:
                take = by_key.get(f"{lk}__{arm_key(converter, emotion)}") or {}
                sources[arm_key(converter, emotion)] = Path(take["wav"]) if not take.get("error") and take.get("wav") \
                    else None
        takes: dict[str, Any] = {}
        prints: dict[str, Any] = {}
        for arm, src in sources.items():
            if src is None or not src.is_file():
                why = (by_key.get(f"{lk}__{arm}") or {}).get("error") or "missing"
                takes[arm] = {"arm": arm, "error": why, "source_wav": str(src) if src else None}
                continue
            entry = w0f.score_take(src, item, character, scorer, out_dir / "score_audio" / arm / f"{lk}.wav")
            prints[arm] = entry.pop("voice_print", None)
            takes[arm] = {"arm": arm, "error": None, **entry}
        m7 = takes.get(M7_ARM) or {}
        calm_arousal = (heroes.get(hero) or {}).get("arousal")
        for arm, entry in takes.items():
            if entry.get("error"):
                continue
            entry["overflow_budget"] = bool(
                w0b.num(entry.get("seconds")) is not None
                and float(entry["seconds"]) > max(float(line["window_s"]), float(line["duration"])) + w0cf.OVERFLOW_TOL_S
            )
            entry["budget_s"] = round(max(float(line["window_s"]), float(line["duration"])), 3)
            entry["f5_duration"] = round(float(line["duration"]), 3)
            entry["cos_m7"] = w0b.cosine(prints.get(arm), prints.get(M7_ARM))
            entry["continuity_delta"] = w0ci.diff(entry.get("cos_centroid"), m7.get("cos_centroid"))
            for key in ("arousal", "rms_dbfs", "lufs", "voiced_ratio", "f0_median_hz", "seconds", "cer"):
                entry[f"delta_{key}_vs_m7"] = w0ci.diff(entry.get(key), m7.get(key))
            entry["f0_shift_st_vs_m7"] = w0ci.semitones(entry.get("f0_median_hz"), m7.get("f0_median_hz"))
            if arm == M7_ARM:
                continue
            converter, emotion = arm.split("__")
            pick = ((picks.get(hero) or {}).get(emotion) or {}).get(converter) or {}
            espeech_take = by_key.get(f"{lk}__{arm}") or {}
            entry.update(converter=converter, emotion=emotion, ref_donor_id=pick.get("donor_id"),
                         donor_arousal=pick.get("donor_arousal"), ref_arousal=pick.get("ref_arousal"),
                         hero_calm_arousal=calm_arousal,
                         trim_removed_s=espeech_take.get("trim_removed_s"),
                         raw_rms_dbfs=(espeech_take.get("raw_level") or {}).get("rms_dbfs"),
                         arousal_transfer=transfer(entry.get("arousal"), m7.get("arousal"), pick.get("donor_arousal"),
                                                   calm_arousal),
                         arousal_transfer_ref=transfer(entry.get("arousal"), m7.get("arousal"),
                                                       pick.get("ref_arousal"), calm_arousal))
        out_lines[lk] = {"hero": hero, "scene": line["scene"], "line_emotion": line["line_emotion"],
                         "window_s": line["window_s"], "takes": takes}
    summary = summarize(out_lines)
    gate = evaluate_gate(summary)
    report = {"lines": out_lines, "summary": summary, "gate": gate["per_arm"], "go": gate["go"],
              "go_reasons": gate["go_reasons"], "wave_0h": gate["wave_0h"], "gate_rules": gate_rules()}
    save_json(path, report)
    return load_json(path)


def summarize(lines: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Per converter x emotion over all 17 lines: medians of the take and of the same lines' M7 takes, counts."""
    med = w0b.median
    out: dict[str, dict[str, Any]] = {}
    for converter in CONVERTERS:
        for emotion in EMOTIONS:
            arm = arm_key(converter, emotion)
            rows = [(lk, line["takes"].get(arm) or {"error": "missing"}, line["takes"].get(M7_ARM) or {})
                    for lk, line in lines.items()]
            made = [(lk, r, m) for lk, r, m in rows if not r.get("error")]
            takes = [r for _, r, _ in made]
            m7s = [m for _, _, m in made if not m.get("error")]
            homograph = [r for lk, r, _ in made if lk.endswith(f"__{HOMOGRAPH_ID}")]
            out.setdefault(converter, {})[emotion] = {
                "lines": len(rows), "made": len(made), "missing": [lk for lk, r, _ in rows if r.get("error")],
                **{f"median_{k}": med(r.get(k) for r in takes)
                   for k in ("cos_centroid", "cos_m7", "continuity_delta", "arousal", "voiced_ratio", "rms_dbfs",
                             "lufs", "f0_median_hz", "cer", "arousal_transfer", "arousal_transfer_ref",
                             "trim_removed_s", "seconds")},
                **{f"m7_median_{k}": med(m.get(k) for m in m7s)
                   for k in ("cos_centroid", "arousal", "voiced_ratio", "rms_dbfs", "lufs", "cer")},
                "transfer_n": sum(w0b.num(r.get("arousal_transfer")) is not None for r in takes),
                "transfer_ref_n": sum(w0b.num(r.get("arousal_transfer_ref")) is not None for r in takes),
                "homograph_stress_errors": sum(int(r.get("stress_errors") or 0) for r in homograph),
                "homograph_made": len(homograph),
                "stress_errors_total": sum(int(r.get("stress_errors") or 0) for r in takes),
                "defect_takes": {lk: r.get("defects") for lk, r, _ in made if r.get("defects")},
                "overflow_takes": [lk for lk, r, _ in made if r.get("overflow_budget")],
                "overflow_window_takes": [lk for lk, r, _ in made if r.get("overflows")],
                "overflow_strict_takes": [lk for lk, r, _ in made if r.get("overflow_strict")]}
    return out


def _ge(value: Any, floor: float) -> bool:
    number = w0b.num(value)
    return number is not None and number >= floor


def _lt(value: Any, ceiling: Any) -> bool:
    a, b = w0b.num(value), w0b.num(ceiling)
    return a is not None and b is not None and a < b


def emotion_checks(s: Mapping[str, Any], emotion: str) -> dict[str, bool]:
    if emotion == "angry":
        return {"arousal_transfer_ge_40": _ge(s.get("median_arousal_transfer"), GATE_TRANSFER)}
    if emotion == "whisper":
        base = w0b.num(s.get("m7_median_voiced_ratio"))
        voiced = w0b.num(s.get("median_voiced_ratio"))
        return {"voiced_clearly_lower": voiced is not None and voiced <= max(VOICED_ABS, VOICED_REL * (base or 0.0)),
                "rms_lower_than_m7": _lt(s.get("median_rms_dbfs"), s.get("m7_median_rms_dbfs")),
                "lufs_lower_than_m7": _lt(s.get("median_lufs"), s.get("m7_median_lufs"))}
    return {"arousal_lower_than_m7": _lt(s.get("median_arousal"), s.get("m7_median_arousal"))}


def evaluate_gate(summary: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The pre-registered objective gate per converter x emotion (identity, emotion, clean Russian), the GO decision
    (a converter passes all three on ``angry`` or ``whisper``) and the Wave 0H trigger (``angry`` transfer >= 40 %
    but identity failed)."""
    per_arm: dict[str, dict[str, Any]] = {}
    go_reasons: list[str] = []
    trigger: list[str] = []
    for converter in CONVERTERS:
        for emotion in EMOTIONS:
            s = summary[converter][emotion]
            identity = {"cos_centroid_ge_45": _ge(s.get("median_cos_centroid"), GATE_COS),
                        "cos_m7_ge_45": _ge(s.get("median_cos_m7"), GATE_COS),
                        "continuity_ge_minus_05": _ge(s.get("median_continuity_delta"), GATE_CONTINUITY)}
            emo = emotion_checks(s, emotion)
            cer = w0b.num(s.get("median_cer"))
            cer_limit = WHISPER_CER_WARN if emotion == "whisper" else GATE_CER
            clean = {"made_all": s["made"] == s["lines"],
                     "cer_ok": cer is not None and (cer <= cer_limit if emotion == "whisper" else cer < cer_limit),
                     "homograph_stress_0": s["homograph_made"] > 0 and s["homograph_stress_errors"] == 0,
                     "defects_0": not s["defect_takes"], "overflows_0": not s["overflow_takes"]}
            warnings = []
            if emotion == "whisper" and cer is not None and GATE_CER <= cer <= WHISPER_CER_WARN:
                warnings.append(f"whisper median CER {cer:.3f} >= {GATE_CER}: listen (not a fail up to "
                                f"{WHISPER_CER_WARN})")
            verdict = {"identity": identity, "emotion": emo, "clean": clean,
                       "identity_pass": all(identity.values()), "emotion_pass": all(emo.values()),
                       "clean_pass": all(clean.values()), "warnings": warnings}
            verdict["passes"] = verdict["identity_pass"] and verdict["emotion_pass"] and verdict["clean_pass"]
            per_arm.setdefault(converter, {})[emotion] = verdict
            if verdict["passes"] and emotion in GO_EMOTIONS:
                go_reasons.append(f"{converter} passes on {emotion}")
            if emotion == "angry" and verdict["emotion_pass"] and not verdict["identity_pass"]:
                trigger.append(f"{converter}: angry transfer {s.get('median_arousal_transfer')} >= {GATE_TRANSFER} "
                               f"but identity failed ({[k for k, v in identity.items() if not v]})")
    angry_passed = any(((per_arm.get(c) or {}).get("angry") or {}).get("passes") for c in CONVERTERS)
    return {"per_arm": per_arm, "go": bool(go_reasons), "go_reasons": go_reasons,
            "wave_0h": {"triggered": bool(trigger) and not angry_passed,
                        "partial_notes": trigger if angry_passed else [],
                        "reasons": [] if angry_passed else trigger,
                        "rule": f"no converter passes angry objectively, and at least one reaches angry arousal "
                                f"transfer >= {GATE_TRANSFER} while failing speaker identity (or user rejects the "
                                f"passing converter by ear for timbre shift)"}}


def gate_rules() -> dict[str, Any]:
    return {"scope": "per converter x emotion, medians over all 17 lines (takes with that emotion's reference)",
            "identity": f"median cos_centroid >= {GATE_COS}, median cos_m7 >= {GATE_COS}, median continuity_delta "
                        f"(cos_centroid - M7 cos_centroid) >= {GATE_CONTINUITY}",
            "emotion": {"angry": f"median arousal transfer (donor-referenced, 0A formula, denominator > "
                                 f"{MIN_TRANSFER_DEN}) >= {GATE_TRANSFER}",
                        "whisper": f"median voiced_ratio <= max({VOICED_ABS}, {VOICED_REL} x M7 median) and median "
                                   "RMS dBFS and LUFS below the M7 medians",
                        "sad": "median arousal below the M7 median (sanity only)"},
            "clean": f"median CER < {GATE_CER} (whisper: <= {WHISPER_CER_WARN}, warning from {GATE_CER}), 0 stress "
                     "errors on the homograph line (TeraAnaly), 0 acoustic defects, 0 overflows past "
                     f"max(window_s, f5_duration) + {w0cf.OVERFLOW_TOL_S} s (matching M7_calm's duration budget; "
                     "window-only overflows also reported), every take made",
            "go": "at least one converter passes identity + emotion + clean on angry or whisper; otherwise NO-GO "
                  "(no blind pack)",
            "blind_half": ">= 60% of emotional scenes won over M7_calm, <= 15% lost, no regression on neutral "
                          "controls (from the listening, not here)"}


# --- report -----------------------------------------------------------------------------------------------------------
LINE_KEYS = ("seconds", "window_s", "f5_duration", "budget_s", "overflow_s", "overflow_budget",
             "overflow_strict", "overflows", "rms_dbfs", "lufs",
             "voiced_ratio", "f0_median_hz", "arousal", "cer", "heard", "missing_words", "stress_errors",
             "defects", "cos_centroid", "cos_m7", "continuity_delta", "delta_arousal_vs_m7",
             "delta_rms_dbfs_vs_m7", "delta_lufs_vs_m7", "delta_voiced_ratio_vs_m7", "f0_shift_st_vs_m7",
             "arousal_transfer", "arousal_transfer_ref", "trim_removed_s", "ref_donor_id", "source_wav")


def build_report(donors: Mapping[str, Any], convert: Mapping[str, Any], refcheck: Mapping[str, Any],
                 espeech: Mapping[str, Any], score: Mapping[str, Any], pack: Mapping[str, Any] | None
                 ) -> dict[str, Any]:
    picked = {sex: {emo: [{k: d.get(k) for k in ("donor_id", "source", "audio_path", "text", "duration",
                                                 "voiced_ratio", "rms_dbfs", "arousal")} for d in ds]
                    for emo, ds in cells.items()} for sex, cells in (donors.get("picked") or {}).items()}
    refs = {f"{hero}|{emo}|{conv}": p for hero, emos in (refcheck.get("picks") or {}).items()
            for emo, convs in emos.items() for conv, p in convs.items()}
    lines = {lk: {"hero": line["hero"], "scene": line["scene"], "line_emotion": line["line_emotion"],
                  "takes": {arm: ({k: e.get(k) for k in LINE_KEYS if k in e} if not e.get("error")
                                  else {"error": e.get("error")}) for arm, e in line["takes"].items()}}
             for lk, line in (score.get("lines") or {}).items()}
    trims = {t["key"]: {k: t.get(k) for k in ("trim_removed_s",)} | {
        "raw_rms_dbfs": (t.get("raw_level") or {}).get("rms_dbfs"),
        "final_rms_dbfs": (t.get("final_level") or {}).get("rms_dbfs")}
        for t in espeech.get("takes") or [] if not t.get("error")}
    return {"schema": "m8_w0g_report/1", "plan": "docs/m8_emotions_wave0fg_plan.md#3",
            "heroes": {h: list(s) for h, s in HERO_SCENES.items()}, "emotions": list(EMOTIONS),
            "converters": list(CONVERTERS),
            "seedvc": {"repo": convert.get("seedvc_repo"), "sha": convert.get("seedvc_sha"),
                       "params": convert.get("params"), "models": convert.get("models"),
                       "runs": {c: {k: (r or {}).get(k) for k in ("items", "todo", "elapsed_s", "error")}
                                | {"load_s": ((r or {}).get("info") or {}).get("load_s"),
                                   "max_vram_gb": ((r or {}).get("info") or {}).get("max_vram_gb")}
                                for c, r in (convert.get("runs") or {}).items()}},
            "donors": picked, "donor_warnings": donors.get("warnings"),
            "hero_baselines": refcheck.get("heroes"), "refs": refs, "ref_rules": refcheck.get("rules"),
            "ref_warnings": refcheck.get("warnings"), "trim": trims,
            "summary": score.get("summary"), "gate_rules": score.get("gate_rules"), "gate": score.get("gate"),
            "go": score.get("go"), "go_reasons": score.get("go_reasons"), "wave_0h": score.get("wave_0h"),
            "lines": lines, "pack": None if pack is None else dict(pack)}


def _f(value: Any, digits: int = 3) -> str:
    return w0a._fmt(value, digits)


def _pct(value: Any) -> str:
    number = w0b.num(value)
    return "—" if number is None else f"{100 * number:.0f}%"


def render_markdown(report: Mapping[str, Any]) -> str:
    seedvc = report.get("seedvc") or {}
    out = ["# Milestone 8 Wave 0G: emotional reference factory (Seed-VC -> ESpeech)", "",
           f"Seed-VC repo `{seedvc.get('repo')}` at `{seedvc.get('sha')}`.", ""]
    for conv, models in (seedvc.get("models") or {}).items():
        out.append(f"- `{conv}` models: " + (", ".join(f"{k} `{v}`" for k, v in (models or {}).items()) or "—"))
    out.append("")
    out += w0b._table(["converter", "clips", "converted now", "load s", "total s", "max VRAM GB", "error"],
                      [[c, str(r.get("items")), str(r.get("todo")), _f(r.get("load_s"), 1), _f(r.get("elapsed_s"), 1),
                        _f(r.get("max_vram_gb"), 2), str(r.get("error") or "—")[:120]]
                       for c, r in (seedvc.get("runs") or {}).items()])
    go = report.get("go")
    h = report.get("wave_0h") or {}
    out += ["## Verdict", "",
            f"**Objective gate: {'GO' if go else 'NO-GO'}**"
            + (f" ({'; '.join(report.get('go_reasons') or [])})." if go else
               " (no converter passes identity + emotion + clean Russian on angry or whisper; no blind pack)."), "",
            f"**Wave 0H escalation: {'TRIGGERED' if h.get('triggered') else 'NOT triggered'}**"
            + (": " + "; ".join(h.get("reasons") or []) if h.get("triggered") else
               (" (partial note: " + "; ".join(h.get("partial_notes") or []) + "; revisit 0H only if user rejects "
                "the passing converter by ear)" if h.get("partial_notes") else ""))
            + f" (rule: {h.get('rule')}).",
            "", "## Gate rules (pre-registered)", ""]
    out += [f"- {k}: {v}" for k, v in (report.get("gate_rules") or {}).items()] + [""]
    out += ["## Converter x emotion summary", ""]
    rows = []
    for conv, emos in (report.get("summary") or {}).items():
        for emo, s in emos.items():
            verdict = ((report.get("gate") or {}).get(conv) or {}).get(emo) or {}
            rows.append([conv, emo, f"{s['made']}/{s['lines']}", _f(s.get("median_cos_centroid"), 3),
                         _f(s.get("median_cos_m7"), 3), _f(s.get("median_continuity_delta"), 3),
                         f"{_f(s.get('median_arousal'), 3)} ({_f(s.get('m7_median_arousal'), 3)})",
                         f"{_pct(s.get('median_arousal_transfer'))} / {_pct(s.get('median_arousal_transfer_ref'))}",
                         f"{_f(s.get('median_voiced_ratio'), 2)} ({_f(s.get('m7_median_voiced_ratio'), 2)})",
                         f"{_f(s.get('median_rms_dbfs'), 1)} ({_f(s.get('m7_median_rms_dbfs'), 1)})",
                         f"{_f(s.get('median_lufs'), 1)} ({_f(s.get('m7_median_lufs'), 1)})",
                         _f(s.get("median_cer"), 3), str(s.get("homograph_stress_errors")),
                         str(len(s.get("defect_takes") or {})), str(len(s.get("overflow_takes") or [])),
                         "/".join("P" if verdict.get(k) else "F" for k in ("identity_pass", "emotion_pass",
                                                                          "clean_pass")),
                         "**PASS**" if verdict.get("passes") else "FAIL"])
    out += w0b._table(["converter", "emotion", "made", "cos hero", "cos M7", "continuity", "arousal (M7)",
                       "transfer donor / ref", "voiced (M7)", "RMS dBFS (M7)", "LUFS (M7)", "CER",
                       "homograph stress✗", "defects", "overflows", "id/emo/clean", "gate"], rows)
    failed = []
    for conv, emos in (report.get("gate") or {}).items():
        for emo, v in emos.items():
            bad = [k for part in ("identity", "emotion", "clean") for k, ok in v[part].items() if not ok]
            failed.append([conv, emo, ", ".join(bad) or "—", "; ".join(v.get("warnings") or []) or "—"])
    out += w0b._table(["converter", "emotion", "failed checks", "warnings"], failed)
    out += ["Transfer: primary = `(out - M7) / (donor arousal - hero calm_ru arousal)`, secondary = the same with the "
            "converted reference's arousal; when the secondary is much higher than the primary, the emotion was lost "
            "in Seed-VC, when both are low the loss is in ESpeech.", "", "## Hero baselines (calm_ru)", ""]
    out += w0b._table(["hero", "arousal", "voiced", "F0 Hz", "RMS dBFS", "cos hero"],
                      [[hero, _f(b.get("arousal")), _f(b.get("voiced_ratio"), 2), _f(b.get("f0_median_hz"), 0),
                        _f(b.get("rms_dbfs"), 1), _f(b.get("cos_centroid"))]
                       for hero, b in (report.get("hero_baselines") or {}).items()])
    out += ["## Donors", ""]
    out += w0b._table(["sex", "emotion", "donor", "source", "s", "voiced", "RMS dBFS", "arousal", "text"],
                      [[sex, emo, d["donor_id"], d["source"], _f(d.get("duration"), 2), _f(d.get("voiced_ratio"), 2),
                        _f(d.get("rms_dbfs"), 1), _f(d.get("arousal")), str(d.get("text") or "")[:60]]
                       for sex, cells in (report.get("donors") or {}).items() for emo, ds in cells.items()
                       for d in ds])
    if report.get("donor_warnings"):
        out += ["Donor warnings: " + "; ".join(report["donor_warnings"]), ""]
    out += ["## Converted references (picked)", ""]
    out += w0b._table(["hero", "emotion", "converter", "donor", "cos hero", "cos calm_ru", "arousal (donor)",
                       "voiced", "CER", "flags", "warning"],
                      [[*key.split("|"), (p or {}).get("donor_id") or "—", _f((p or {}).get("cos_centroid")),
                        _f((p or {}).get("cos_calm_ru")),
                        f"{_f((p or {}).get('ref_arousal'))} ({_f((p or {}).get('donor_arousal'))})",
                        _f((p or {}).get("voiced_ratio"), 2), _f((p or {}).get("cer")),
                        ", ".join((p or {}).get("audio_flags") or []) or "—", (p or {}).get("warning") or "—"]
                       for key, p in (report.get("refs") or {}).items()])
    if report.get("ref_warnings"):
        out += ["Reference warnings: " + "; ".join(report["ref_warnings"]), ""]
    out += ["## Per line", ""]
    head = ["take", "s / window", "over", "RMS dBFS", "LUFS", "voiced", "arousal", "transfer", "CER", "stress✗",
            "flags", "cos hero", "cos M7", "Δ cont.", "trim s"]
    for lk, line in (report.get("lines") or {}).items():
        out += [f"### {lk} ({line['hero']}, {line['line_emotion']})", ""]
        body = []
        for arm, e in line["takes"].items():
            if e.get("error"):
                body.append([arm, str(e["error"])[:60], *["-"] * (len(head) - 2)])
                continue
            body.append([arm, f"{_f(e.get('seconds'), 2)} / {_f(e.get('window_s'), 2)}",
                         "YES" if e.get("overflow_budget") else (
                             "win" if e.get("overflows") else ("slack" if e.get("overflow_strict") else "no")),
                         _f(e.get("rms_dbfs"), 1), _f(e.get("lufs"), 1), _f(e.get("voiced_ratio"), 2),
                         _f(e.get("arousal")), _pct(e.get("arousal_transfer")), _f(e.get("cer")),
                         str(e.get("stress_errors", "-")), ", ".join(e.get("defects") or []) or "-",
                         _f(e.get("cos_centroid"), 2), _f(e.get("cos_m7"), 2), _f(e.get("continuity_delta"), 3),
                         _f(e.get("trim_removed_s"), 2)])
        out += w0b._table(head, body)
    pack = report.get("pack")
    out += ["## Blind pack", ""]
    if not pack:
        out += ["Not built yet (the gate above is written first, per the plan).", ""]
    elif not pack.get("built"):
        out += [f"Not built: {pack.get('reason')}", ""]
    else:
        out += [f"`{pack['pack_dir']}`: {len(pack['groups'])} groups (seed {pack['seed']}), duplicates ok: "
                f"{pack.get('duplicates_ok')}, leaks: {len(pack.get('leaks') or [])}.", "",
                f"Viewer: `{pack.get('viewer')}`", ""]
        out += w0b._table(["group", "scene", "emotion", "reference", "arms"],
                          [[g, v["scene"], v["emotion"], v["ref_emotion"], ", ".join(v["arms"])]
                           for g, v in pack["groups"].items()])
        if pack.get("skipped"):
            out += ["Skipped: " + ", ".join(f"{k} ({v})" for k, v in pack["skipped"].items()), ""]
    return "\n".join(out) + "\n"


def write_report(out_dir: Path, donors: Mapping[str, Any], convert: Mapping[str, Any], refcheck: Mapping[str, Any],
                 espeech: Mapping[str, Any], score: Mapping[str, Any], pack: Mapping[str, Any] | None
                 ) -> dict[str, Any]:
    report = build_report(donors, convert, refcheck, espeech, score, pack)
    save_json(out_dir / "report_0g.json", report)
    write_text_atomic(out_dir / "report_0g.md", render_markdown(report))
    return load_json(out_dir / "report_0g.json")


# --- stage 6: blind pack (only after a GO) ----------------------------------------------------------------------------
def extra_leaks(pack_dir: Path, public_texts: Iterable[str]) -> list[str]:
    """``w0d.find_leaks`` plus the 0G words (``EXTRA_LEAK_WORDS``) in ``blind_pack.json`` and file names."""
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


def readme_text(groups: int) -> str:
    return "\n".join([
        PACK_TITLE, "",
        f"Сцен: {groups}. В каждой сцене одна реплика персонажа озвучена несколькими способами.",
        "Варианты подписаны буквами A, B, C ... в случайном порядке — по букве нельзя понять, как сделан вариант.",
        "", "Как слушать:",
        "1. Включите «Оригинал (английский)» и посмотрите видео — так звучит реплика в оригинале.",
        "2. Переключайте варианты: все дорожки идут синхронно с видео, переключение мгновенное.",
        "3. Поставьте оценку каждому варианту: манера (эмоция или шёпот, как в оригинале), разборчивость, тот же "
        "голос героя, чистота.",
        "4. Отмечайте метки: " + ", ".join(f"«{t}»" for t in PACK_TAGS) + ".",
        "", "Ключ к вариантам раскрывается только после оценки всех сцен.", ""])


def pack_converters(gate: Mapping[str, Any], group: str) -> list[str]:
    """Converters shown in a group: on whisper / angry scenes the ones that passed that emotion; on the sad sanity
    scenes and the neutral controls the ones that passed overall (angry or whisper)."""
    passed = [c for c in CONVERTERS if any(((gate.get(c) or {}).get(e) or {}).get("passes") for e in GO_EMOTIONS)]
    if group in GO_EMOTIONS:
        return [c for c in passed if ((gate.get(c) or {}).get(group) or {}).get("passes")]
    return passed


def w0f_arm(w0f_dir: Path, sid: str) -> Path | None:
    """The ``0F-2`` take of a whisper scene when 0F's objective gate passed it (else None)."""
    report, score = w0f_dir / "report_0f.json", w0f_dir / "score.json"
    if not report.is_file() or not score.is_file():
        return None
    if not (((load_json(report).get("gate") or {}).get(F2_ARM) or {}).get("passes")):
        return None
    entry = (((load_json(score).get("scenes") or {}).get(sid) or {}).get("arms") or {}).get(F2_ARM) or {}
    src = entry.get("source_wav")
    return Path(src) if not entry.get("error") and src and Path(src).is_file() else None


def stage_pack(out_dir: Path, selection: Mapping[str, Any], prep: Mapping[str, Any],
               characters: Mapping[str, Mapping[str, Any]], w0d_dir: Path, w0f_dir: Path, score: Mapping[str, Any],
               seed: int = 42, force: bool = False, finisher: Callable[..., Any] | None = None,
               video_cutter: Callable[[Path, float, float, Path], None] = w0d.cut_video) -> dict[str, Any]:
    """Stage 6: ``pack.json``; ``blind_pack/`` only when the objective gate gave GO. Built as 0D / 0F build theirs
    (same window, the voice at -18 LUFS over the original ducked 12 dB, the scene at -16 LUFS, 0D ``orig.wav`` /
    ``scene.mp4`` reused); leaks and duplicates checked."""
    from ui.blind_listen import ManifestGroup, ManifestVariant, check_duplicates, write_pack_manifest

    pack_dir, src_dir, path = out_dir / "blind_pack", out_dir / "pack_src", out_dir / "pack.json"
    if not score.get("go"):
        reason = "objective gate FAILED (no converter passes on angry or whisper); skipping blind_pack per plan"
        log.warning("pack: %s", reason)
        report = {"built": False, "reason": reason}
        save_json(path, report)
        return load_json(path)
    if path.is_file() and (pack_dir / "blind_pack.json").is_file() and not force:
        log.info("pack: %s exists, kept", pack_dir)
        return load_json(path)
    if pack_dir.exists():
        backup = out_dir / f"blind_pack_backup_{time.strftime('%Y%m%d_%H%M%S')}"
        pack_dir.rename(backup)
        log.warning("pack: existing blind_pack preserved in %s", backup)
    by_id = {s["id"]: s for s in selection["scenes"]}
    group_of = {sid: g for g, sids in PACK_SCENES.items() for sid in sids}
    gate = score.get("gate") or {}
    groups: list[Any] = []
    group_map: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    public: set[str] = set()
    for scene in w0d.mixed_order([by_id[sid] for sid in group_of], seed):
        sid = scene["id"]
        group, ref_emotion = group_of[sid], PACK_REF[group_of[sid]]
        takes = score["lines"][sid]["takes"]
        voices: dict[str, Path] = {}
        infos: dict[str, Mapping[str, Any]] = {}
        for arm, take_key in [(M7_ARM, M7_ARM)] + [(c, arm_key(c, ref_emotion)) for c in pack_converters(gate, group)]:
            entry = takes.get(take_key) or {}
            if not entry.get("error") and entry.get("source_wav") and Path(entry["source_wav"]).is_file():
                voices[arm], infos[arm] = Path(entry["source_wav"]), entry
        if group == "whisper":
            f2 = w0f_arm(w0f_dir, sid)
            if f2 is not None:
                voices[F2_ARM], infos[F2_ARM] = f2, {}
        if len(voices) < 2:
            skipped[sid] = f"only {len(voices)} usable variant(s)"
            continue
        character = characters[scene["character_id"]]
        line = prep["scenes"][sid]
        show = prep["shows"][scene["show"]]
        win_start, win_end = float(line["win_start"]), float(line["win_end"])
        folder, old = src_dir / sid, w0d_dir / "pack_src" / sid
        episode_audio = Path(show["episode"]) / "audio.wav"
        if episode_audio.is_file():  # 0D mixes over the raw episode span (not the normalized orig.wav)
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
            mix = folder / f"{arm}.wav"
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
        group_map[group_id] = {"scene": sid, "emotion": scene["emotion"], "ref_emotion": ref_emotion,
                               "show": scene["show"], "character": scene["character_id"], "arms": list(voices),
                               "window": [win_start, win_end], "video": video.is_file(), "bed": bed_note}
    if not groups:
        raise RuntimeError("no scene has two usable variants: nothing to listen to")
    write_pack_manifest(pack_dir, PACK_TITLE, groups, description=PACK_DESCRIPTION, mode="comparison",
                        tags=list(PACK_TAGS), seed=seed, copy_files=True, allow_duplicates=False)
    write_text_atomic(pack_dir / "README.txt", readme_text(len(groups)))
    leaks = extra_leaks(pack_dir, public)
    if leaks:
        raise RuntimeError("the blind pack leaks variant names: " + "; ".join(leaks[:10]))
    duplicates = check_duplicates(pack_dir, decode_audio=True)
    if not duplicates["ok"]:
        raise RuntimeError(f"the blind pack has duplicate variants: {json.dumps(duplicates, ensure_ascii=False)}")
    rel = pack_dir.relative_to(REPO_ROOT) if pack_dir.is_relative_to(REPO_ROOT) else pack_dir
    report = {"built": True, "pack_dir": str(pack_dir), "seed": seed, "groups": group_map, "skipped": skipped,
              "duplicates_ok": True, "leaks": [], "viewer": f"subs_env/bin/python -m ui.blind_listen {rel}"}
    save_json(path, report)
    return load_json(path)


# --- dry run and CLI --------------------------------------------------------------------------------------------------
def dry_run(selection_path: Path, out_dir: Path, donors_dir: Path, seedvc_python: Path, seedvc_repo: Path,
            w0d_dir: Path = W0D_DIR, w0f_dir: Path = W0F_DIR) -> list[str]:
    """What a run would do, from the files only (no model, no download, nothing written); problems start with
    ``MISSING``."""
    lines = [f"out dir: {out_dir} ({'exists' if out_dir.exists() else 'will be created'})"]

    def check(name: str, path: Path, missing: str = "MISSING") -> bool:
        lines.append(f"{'ok' if path.exists() else missing}: {name} ({path})")
        return path.exists()

    check("f5_env", REPO_ROOT / "f5_env" / "bin" / "python")
    check("subs_env ffmpeg (prepended to PATH for Seed-VC)", REPO_ROOT / "subs_env" / "bin" / "ffmpeg", "note")
    check("Seed-VC python", seedvc_python)
    if check("Seed-VC repo", seedvc_repo):
        for name in ("inference.py", "inference_v2.py", "configs/v2/vc_wrapper.yaml", "modules/v2/vc_wrapper.py"):
            check(f"Seed-VC {name}", seedvc_repo / name)
        lines.append(f"{'ok' if git_sha(seedvc_repo) else 'MISSING'}: Seed-VC pinned SHA {git_sha(seedvc_repo)}")
    try:
        import huggingface_hub  # noqa: F401

        lines.append("ok: huggingface_hub importable")
    except ImportError:
        lines.append("MISSING: huggingface_hub in subs_env")
    if check("dataset metadata.csv", donors_dir / "metadata.csv", "note (will be downloaded)"):
        rows = w0f.read_metadata(donors_dir / "metadata.csv")
        for sex in SEXES:
            for emotion in EMOTIONS:
                cands = cell_candidates(rows, sex, emotion)
                here = sum((donors_dir / str(c["audio_path"])).is_file() for c in cands)
                lo, hi = DONOR_SECONDS[emotion]
                lines.append(f"{'ok' if cands else 'MISSING'}: {sex}/{emotion}: {len(cands)} candidates "
                             f"({DONOR_SPEAKERS[sex]}, {lo}-{hi} s, cap {DOWNLOAD_CAP[emotion]}), {here} already "
                             "downloaded")
    for sex, donor in LOCAL_ENERGETIC.items():
        check(f"local energetic donor ({sex})", LOCAL_DONORS_DIR / f"{donor}.energetic.wav", "note (angry: 2 donors)")
    for name in ("prepare", "calm"):
        check(f"0D {name}.json", w0d_dir / f"{name}.json")
    check("0F report_0f.json (0F-2 arm for whisper scenes)", w0f_dir / "report_0f.json", "note (no 0F-2 arm)")
    if not selection_path.is_file():
        return [*lines, f"MISSING: selection {selection_path}"]
    if not all((w0d_dir / f"{n}.json").is_file() for n in ("prepare", "calm")):
        return lines
    try:
        selection = w0d.validate_selection(load_json(selection_path))
        prep, calm = load_json(w0d_dir / "prepare.json"), load_json(w0d_dir / "calm.json")
        characters = w0d.build_characters(selection, prep, calm)
        lines_ = hero_lines(prep, selection)
    except (w0d.SelectionError, SystemExit, KeyError) as exc:
        return [*lines, f"MISSING: {exc}"]
    for hero in HERO_SCENES:
        character = characters.get(hero)
        if character is None:
            lines.append(f"MISSING: hero {hero} in the selection")
            continue
        lines.append(f"{'ok' if character.get('sex') in SEXES else 'MISSING'}: {hero} sex {character.get('sex')}")
        check(f"{hero} calm_ru_wav (Seed-VC target, M7 reference)", Path(character["calm_ru_wav"]))
        lines.append(f"{'ok' if character.get('f5') else 'MISSING'}: {hero} show F5 settings")
    for line in lines_:
        if line["scene"]:
            check(f"{line['line_key']} M7_calm", w0f.m7_wav(w0d_dir, line["scene"]))
    for group, sids in PACK_SCENES.items():
        for sid in sids:
            check(f"pack {group} {sid} 0D scene.mp4", w0d_dir / "pack_src" / sid / "scene.mp4",
                  "note (re-cut or no video)")
    homograph = next(line for line in lines_ if line["scene"] is None)
    lines.append(f"ok: homograph line {homograph['text']!r} duration {homograph['duration']} s")
    n_lines = len(lines_)
    heroes, arms = len(HERO_SCENES), len(EMOTIONS) * len(CONVERTERS)
    lines.append(f"plan: donors (<= {sum(DOWNLOAD_CAP.values()) * len(SEXES)} filtered clips looked at, <= "
                 f"{DONORS_PER_CELL} kept per sex x emotion); Seed-VC v1 then v2 (one subprocess each, "
                 f"<= {heroes * len(EMOTIONS) * DONORS_PER_CELL} clips each); {heroes * arms} picked references; "
                 f"ESpeech {n_lines * arms} takes + {heroes} new M7_calm (one f5_worker run); scoring "
                 f"{n_lines * (1 + arms)} takes (one scorer); blind pack of "
                 f"{sum(len(s) for s in PACK_SCENES.values())} groups only on GO")
    for name in ("donors.json", "convert.json", "refcheck.json", "espeech.json", "score.json", "report_0g.json",
                 "pack.json"):
        lines.append(f"stage file {name}: {'exists (kept unless --force)' if (out_dir / name).is_file() else 'to do'}")
    return lines


def run(out_dir: Path, selection: Mapping[str, Any], *, scorer: Any, donors_dir: Path, seedvc_python: Path,
        seedvc_repo: Path, w0d_dir: Path = W0D_DIR, w0f_dir: Path = W0F_DIR, device: str = "cuda", seed: int = 42,
        stop_after: str | None = None, force: bool = False) -> dict[str, Any]:
    """Every stage in order (each kept when its file is there). Returns the stage results reached."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prep, calm = load_json(w0d_dir / "prepare.json"), load_json(w0d_dir / "calm.json")
    characters = w0d.build_characters(selection, prep, calm)
    lines = hero_lines(prep, selection)
    done: dict[str, Any] = {}
    try:
        done["donors"] = stage_donors(out_dir, donors_dir, scorer, force)
        if stop_after == "donors":
            return done
        done["convert"] = stage_convert(out_dir, characters, done["donors"], seedvc_python, seedvc_repo, scorer,
                                        seed, force)
        if stop_after == "convert":
            return done
        done["refcheck"] = stage_refcheck(out_dir, characters, done["donors"], done["convert"], scorer, force)
        if stop_after == "refcheck":
            return done
        done["espeech"] = stage_espeech(out_dir, lines, characters, done["refcheck"], scorer, device, force)
        if stop_after == "espeech":
            return done
        done["score"] = stage_score(out_dir, lines, characters, w0d_dir, done["espeech"], done["refcheck"], scorer,
                                    force)
    finally:
        scorer.close()
    old_pack = load_json(out_dir / "pack.json") if (out_dir / "pack.json").is_file() and not force else None
    done["report"] = write_report(out_dir, done["donors"], done["convert"], done["refcheck"], done["espeech"],
                                  done["score"], old_pack)  # the gate is written down before the pack
    if stop_after == "score":
        return done
    done["pack"] = stage_pack(out_dir, selection, prep, characters, w0d_dir, w0f_dir, done["score"], seed, force)
    done["report"] = write_report(out_dir, done["donors"], done["convert"], done["refcheck"], done["espeech"],
                                  done["score"], done["pack"])
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION, help="0D scene selection")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--donors-dir", type=Path, default=DEFAULT_DONORS_DIR,
                        help="where the Dialogs metadata and clips are (downloaded) - data only")
    parser.add_argument("--seedvc-python", type=Path, default=DEFAULT_SEEDVC_PYTHON,
                        help="python of the temporary Seed-VC environment (never subs_env)")
    parser.add_argument("--seedvc-repo", type=Path, default=DEFAULT_SEEDVC_REPO, help="the pinned Seed-VC checkout")
    parser.add_argument("--w0d-dir", type=Path, default=W0D_DIR, help="the Wave 0D results (read only)")
    parser.add_argument("--w0f-dir", type=Path, default=W0F_DIR, help="the Wave 0F results (read only)")
    parser.add_argument("--device", default="cuda", help="device of the scorer and ESpeech (Seed-VC picks CUDA "
                                                         "itself when it is there)")
    parser.add_argument("--seed", type=int, default=42, help="Seed-VC seed; order and letters of the blind pack")
    parser.add_argument("--stop-after", choices=STAGES, help="stop after this stage")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs and print the plan, write nothing")
    parser.add_argument("--force", action="store_true", help="redo the stages whose results exist")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out_dir, selection_path = args.out_dir.expanduser().resolve(), args.selection.expanduser().resolve()
    donors_dir = args.donors_dir.expanduser().resolve()
    seedvc_python, seedvc_repo = args.seedvc_python.expanduser(), args.seedvc_repo.expanduser().resolve()
    w0d_dir, w0f_dir = args.w0d_dir.expanduser().resolve(), args.w0f_dir.expanduser().resolve()
    if out_dir in (w0d_dir, w0f_dir, donors_dir, seedvc_repo):
        parser.error(f"--out-dir ({out_dir}) must not overlap input directories")
    if args.dry_run:
        lines = dry_run(selection_path, out_dir, donors_dir, seedvc_python, seedvc_repo, w0d_dir, w0f_dir)
        print("\n".join(lines))
        return 1 if any(line.startswith("MISSING") for line in lines) else 0
    selection = w0d.load_selection(selection_path)
    done = run(out_dir, selection, scorer=w0ci.Scorer0C(args.device), donors_dir=donors_dir,
               seedvc_python=seedvc_python, seedvc_repo=seedvc_repo, w0d_dir=w0d_dir, w0f_dir=w0f_dir,
               device=args.device, seed=args.seed, stop_after=args.stop_after, force=args.force)
    if "report" in done:
        log.info("report: %s", out_dir / "report_0g.md")
    if "pack" in done:
        log.info("pack: %s", done["pack"].get("viewer") or done["pack"].get("reason"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
