"""Milestone 8, Wave 0H: EmoSteer-TTS activation steering inside ESpeech (arXiv:2508.03543).

    subs_env/bin/python -m research.exp_m8_w0h_steer
        --selection output/exp_m8_w0/w0d_blind/scenes_selection.json
        --out-dir output/exp_m8_w0/w0h_steer
        [--donors-dir ~/subs_voiceover_shared/models/dialogs_ru_raw]
        [--w0d-dir output/exp_m8_w0/w0d_blind] [--w0f-dir output/exp_m8_w0/w0f_whisper]
        [--w0g-dir output/exp_m8_w0/w0g_ref_factory]
        [--top-k 16] [--tokens 64] [--device cuda] [--seed 42]
        [--stop-after pairs|extract|search|sweep|score|pack] [--dry-run] [--force]

Question (plan ``docs/m8_emotions_wave0fg_plan.md``, section 4): keep the hero's calm Russian reference untouched
(identity stays at ``M7_calm`` level) and push the emotion inside the model: steering vectors added to the
conditional reference-audio tokens of DiT blocks ``(1, 6, 11, 16, 21)`` at every ODE step, rescaled back to their
own norm. The model work runs in ``f5_env`` (``research.w0h_steer_worker``, one model load per stage); scoring runs
here with one scorer (``Scorer0C``) that is closed before every worker run.

Every stage keeps its result in ``--out-dir`` and is skipped when it is there (``--force`` redoes them):

1. ``pairs.json``: same-speaker, identically formatted (24 kHz mono, -3 dBFS peak, ``stt.ru_samples.finish``,
   ``w0f.write_donor_ref``) emotional / neutral pairs: ``angry`` = the top local ``calm`` / ``.energetic`` studio
   pairs of ``models/espeech_donors`` (8 M + 8 F by the manifest's arousal gap) + Dialogs ``angry`` vs Dialogs
   ``neutral`` (6 M + 6 F, speakers D / M); ``sad`` = Dialogs ``sad`` vs ``neutral`` (6 + 6); ``whisper`` = the
   Wave 0G Dialogs whispers (3 + 3) vs ``neutral``. Two held-out validation voices (``book_vladimir_shevyakov`` M,
   ``book_valeriya_egorova`` F; never in a pair, never a test hero). Both sides of every pair measured.
2. ``extract.json`` + ``vectors/<emotion>_tokens.pt``: per pair one probe take per side (seed 1001); the
   conditional reference tokens at every hooked block x step, resampled to ``--tokens`` positions; the mean paired
   difference ``u_tokens`` ``(5, 32, T, 1024)`` and its token mean ``v_mean`` ``(5, 32, 1024)``.
3. ``search.json`` + ``vectors/<emotion>_steered.pt``: Emotional Token Searching (paper Eq. 2-7): every token
   ``i`` steers both validation voices on a short neutral probe; destructive tokens (acoustic flags, CER > 0.15)
   are dropped; the clean ones are scored per emotion; the top ``--top-k`` get softmax weights over z-scored
   scores, ``s_hat = sum w_i u_tokens[:, :, i]``. ``s_hat`` vs ``v_mean`` vs the best single token on the validation
   voices is the ablation.
4. ``sweep.json``: 4 heroes x 17 lines (0G's matrix) x the alpha sweep of every emotion with ``s_hat``, the hero's
   untouched ``calm_ru`` reference; the production trim for ``angry`` / ``sad``, a whisper-safe edge trim
   (``edge_dbfs`` -55) for ``whisper``; raw / final level and trimmed seconds kept.
5. ``score.json`` + ``report_0h.json`` / ``report_0h.md``: every take and its line's ``M7_calm`` scored once more
   (no second trim); 0G's metrics and the pre-registered gate per emotion x alpha; best passing alpha per emotion;
   written before any pack.
6. ``pack.json`` (+ ``blind_pack/`` only on GO: ``angry`` or ``whisper`` passes): 0G's 11 scenes, ``M7_calm`` vs
   ``0H_steer`` (+ ``0F-1`` on whisper scenes). Viewer:
   ``subs_env/bin/python -m ui.blind_listen output/exp_m8_w0/w0h_steer/blind_pack``.

``--dry-run`` only checks the inputs and prints the plan: no model is loaded, nothing is downloaded or written.
Downloaded dataset files are only read as audio / CSV.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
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
from research import exp_m8_w0g_ref_factory as w0g
from stt.runner import REPO_ROOT, WorkerSpec, load_json, run_worker
from utils.atomic_io import write_text_atomic

log = logging.getLogger("research.exp_m8_w0h_steer")

STAGES: tuple[str, ...] = ("pairs", "extract", "search", "sweep", "score", "pack")
DEFAULT_OUT = REPO_ROOT / "output" / "exp_m8_w0" / "w0h_steer"
W0G_DIR = REPO_ROOT / "output" / "exp_m8_w0" / "w0g_ref_factory"
LOCAL_DONORS_DIR = w0g.LOCAL_DONORS_DIR
MANIFEST = LOCAL_DONORS_DIR / "donors_manifest.json"
STEER_WORKER = WorkerSpec("f5_env", "research.w0h_steer_worker", "0H steer worker")
WORKER_FILE = REPO_ROOT / "research" / "w0h_steer_worker.py"

# --- matrix ---
EMOTIONS: tuple[str, ...] = ("angry", "whisper", "sad")
SEXES: tuple[str, ...] = w0g.SEXES
HERO_SCENES = w0g.HERO_SCENES
HOMOGRAPH_ID = w0g.HOMOGRAPH_ID
M7_ARM = w0g.M7_ARM
ESPEECH_SEED = w0g.ESPEECH_SEED  # 1001
ALPHAS: dict[str, tuple[float, ...]] = {"angry": (0.5, 1.0, 1.5, 2.0), "whisper": (0.25, 0.5, 1.0, 1.5, 2.0),
                                        "sad": (0.5, 1.0, 1.5, 2.0)}

# --- steering (verified: 22-block DiT, dim 1024, nfe 32) ---
BLOCKS: tuple[int, ...] = (1, 6, 11, 16, 21)
NFE = 32
DIM = 1024
DEFAULT_TOKENS = 64
DEFAULT_TOP_K = 16
SOFTMAX_TEMP = 1.0
ALPHA_SEARCH: dict[str, float] = {"angry": 1.0, "whisper": 0.5, "sad": 1.0}
SEARCH_MAX_CER = 0.15
MIN_CLEAN_TOKENS = 4  # fewer clean tokens than this: the filter is relaxed (with a warning)
RELAXED_MAX_CER = 0.30
ANGRY_MIN_VOICED = 0.25  # an "angry" token below this voicing is unvoiced hiss, not anger
ANGRY_VOICING_PENALTY = 1.0
WHISPER_RMS_SLACK_DB = 2.0
EMO_CLASS: dict[str, str | None] = {"angry": "angry", "sad": "sad", "whisper": None}
PROBE_EXTRACT = "Я уж+е всё сказ+ал, и б+ольше повтор+ять не б+уду."
PROBE_SEARCH = "Сег+одня мы по+едем дом+ой."

# --- pairs ---
VALIDATION: dict[str, str] = {"male": "book_vladimir_shevyakov", "female": "book_valeriya_egorova"}
LOCAL_PAIRS_PER_SEX = 8
DIALOGS_PER_SEX: dict[str, int] = {"angry": 6, "sad": 6, "whisper": 3}
DIALOGS_SECONDS: dict[str, tuple[float, float]] = {"angry": (5.0, 9.0), "sad": (5.0, 9.0), "whisper": (4.0, 9.5),
                                                   "neutral": (5.0, 9.0)}
DIALOGS_CAP: dict[str, int] = {"angry": 15, "sad": 15, "whisper": 15, "neutral": 20}
NEUTRAL_PER_SEX = 6
NEUTRAL_MIN_VOICED = 0.35
NEUTRAL_LABEL = "neutral"

# --- trim ---
WHISPER_EDGE_DBFS = -55.0

# --- gate (0G's, pre-registered) ---
GATE_COS, GATE_CONTINUITY, GATE_TRANSFER = w0g.GATE_COS, w0g.GATE_CONTINUITY, w0g.GATE_TRANSFER
MIN_TRANSFER_DEN = w0g.MIN_TRANSFER_DEN
GATE_CER, WHISPER_CER_WARN = w0g.GATE_CER, w0g.WHISPER_CER_WARN
VOICED_ABS, VOICED_REL = w0g.VOICED_ABS, w0g.VOICED_REL
WHISPER_RMS_TOL_DB = 1.0
GO_EMOTIONS: tuple[str, ...] = ("angry", "whisper")

# --- blind pack ---
PACK_SCENES = w0g.PACK_SCENES
STEER_ARM = "0H_steer"
F1_ARM = w0f.F1_ARM  # "0F-1"
ARM_DESCRIPTIONS: dict[str, str] = {
    M7_ARM: "production: calm Russian reference -> ESpeech",
    STEER_ARM: "calm Russian reference -> ESpeech with EmoSteer activation steering (token-searched vector)",
    F1_ARM: "Wave 0F: ESpeech cloning a Dialogs whisper donor (ear winner of 0F)",
}
EXTRA_LEAK_WORDS: tuple[str, ...] = ("0H", "steer", "emosteer", "alpha", "0F-1", "0F", "Dialogs", "token")
PACK_TITLE = w0g.PACK_TITLE
PACK_TAGS = w0g.PACK_TAGS
PACK_DESCRIPTION = w0g.PACK_DESCRIPTION
PACK_INFO_KEYS = w0g.PACK_INFO_KEYS

Runner = Callable[[str, Mapping[str, Any], Path], dict[str, Any]]


# --- small helpers ----------------------------------------------------------------------------------------------------
def save_json(path: Path, data: Any) -> None:
    w0b.save_json(path, data)  # finite numbers, UTF-8, ensure_ascii=False, atomic


def arm_key(emotion: str, alpha: float) -> str:
    return f"0H__{emotion}__a{alpha:g}"


def num(value: Any) -> float | None:
    return w0b.num(value)


def whisper_trim(trim: Mapping[str, Any]) -> dict[str, Any]:
    """The production trim with a lower edge threshold: 0F found the -40 dBFS edge trim eats soft whispered
    beginnings (e.g. g15 «Как стыдно»)."""
    return {**dict(trim), "edge_dbfs": WHISPER_EDGE_DBFS}


def trim_for(emotion: str | None, trim: Mapping[str, Any]) -> dict[str, Any]:
    return whisper_trim(trim) if emotion == "whisper" else dict(trim)


def emo_prob(entry: Mapping[str, Any], cls: str | None) -> float | None:
    if not cls:
        return None
    return num((entry.get("emo") or {}).get(cls))


def run_steer_worker(mode: str, job: Mapping[str, Any], work: Path) -> dict[str, Any]:
    """``f5_env/bin/python -m research.w0h_steer_worker <mode> job.json results.json`` (one model load)."""
    work.mkdir(parents=True, exist_ok=True)
    job_path, results = work / "job.json", work / "results.json"
    write_text_atomic(job_path, json.dumps(job, ensure_ascii=False, indent=1))
    if results.is_file():
        results.unlink()
    started = time.monotonic()
    run_worker(STEER_WORKER, [mode, str(job_path), str(results)], work / "worker.log", cwd=REPO_ROOT)
    log.info("%s: worker done in %.0f s", mode, time.monotonic() - started)
    return dict(load_json(results))


def base_job(characters: Mapping[str, Mapping[str, Any]], device: str) -> dict[str, Any]:
    """Model, steps, blocks, prefix and slack of the steering jobs: production settings of the heroes' shows
    (every hero must share model and steps: one model load)."""
    settings = {json.dumps({k: c["f5"].get(k) for k in ("model", "checkpoint", "nfe")}, sort_keys=True)
                for c in (characters[h] for h in HERO_SCENES)}
    if len(settings) != 1:
        raise RuntimeError(f"the heroes' shows use different ESpeech models / steps: {sorted(settings)}")
    f5 = characters[next(iter(HERO_SCENES))]["f5"]
    nfe = int(f5.get("nfe", NFE))
    if nfe != NFE:
        raise RuntimeError(f"production nfe {nfe} != {NFE}: the steering vectors are per ODE step")
    job = {"model": f5.get("model", "ESpeech/ESpeech-TTS-1_RL-V2"), "nfe": nfe, "prefix": f5.get("prefix", ""),
           "slack_s": float(f5.get("slack_s", 0.0)), "blocks": list(BLOCKS), "device": device}
    if f5.get("checkpoint"):
        job["checkpoint"] = f5["checkpoint"]
    return job


def production_trim(characters: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return dict(characters[next(iter(HERO_SCENES))]["f5"]["trim"])


def take_tag(item: Mapping[str, Any], job: Mapping[str, Any]) -> str:
    """What a cached take depends on: reference (path, time, size), texts, length, seed, prefix / slack and the
    steering spec with its vector file's identity."""
    steer = item.get("steer")
    return json.dumps({"ref": w0cf.ref_identity(str(item["ref_wav"])), "ref_text": item["ref_text"],
                       "text": item["text"], "duration": item["duration"], "seed": item["seed"],
                       "prefix": item.get("prefix", job.get("prefix")), "slack_s": item.get("slack_s",
                                                                                             job.get("slack_s")),
                       "model": job.get("model"), "nfe": job.get("nfe"), "blocks": job.get("blocks"),
                       "steer": None if not steer else {**steer, "file": w0cf.ref_identity(str(steer["path"]))}},
                      ensure_ascii=False, sort_keys=True)


def synth_batch(mode: str, job: Mapping[str, Any], items: Sequence[Mapping[str, Any]], work: Path, force: bool,
                runner: Runner = run_steer_worker) -> dict[str, dict[str, Any]]:
    """The worker on the items whose WAV is missing or was made from other inputs; results of all items."""
    results: dict[str, dict[str, Any]] = {}
    todo = []
    for item in items:
        wav = Path(item["out_wav"])
        tag, meta = wav.with_suffix(".tag"), wav.with_suffix(".take.json")
        same = tag.is_file() and tag.read_text(encoding="utf-8") == take_tag(item, job)
        if not force and wav.is_file() and meta.is_file() and same:
            results[item["key"]] = dict(load_json(meta))
        else:
            todo.append(item)
    if not todo:
        log.info("%s: all %d takes cached", mode, len(items))
        return results
    log.info("%s: %d takes to make (%d cached), one worker run", mode, len(todo), len(items) - len(todo))
    made = runner(mode, {**job, "items": list(todo)}, work)
    by_key = {r["key"]: r for r in made.get("items") or []}
    for item in todo:
        rec = by_key.get(item["key"]) or {"key": item["key"], "error": "no result from the worker"}
        wav = Path(item["out_wav"])
        if not rec.get("error") and wav.is_file():
            save_json(wav.with_suffix(".take.json"), rec)
            write_text_atomic(wav.with_suffix(".tag"), take_tag(item, job))
        results[item["key"]] = rec
    save_json(work / "info.json", {"info": made.get("info"), "total_s": made.get("total_s"),
                                   "split_lines": made.get("split_lines"), "todo": len(todo)})
    return results


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def measure_clip(wav: Path, text: str, scorer: Any) -> dict[str, Any]:
    """Emotion (audeering arousal, GigaAM-Emo), voicing and level of a prepared clip."""
    audio, rate = w0b.read_span(wav, 0.0, 1e9)
    desc = w0b.describe(audio, rate, scorer, text)
    return {**{k: desc.get(k) for k in ("arousal", "valence", "emo", "voiced_ratio", "f0_median_hz")},
            **w0f.loudness(wav)}


# --- stage 1: pairs ---------------------------------------------------------------------------------------------------
def manifest_pairs(manifest: Mapping[str, Any], exclude: Iterable[str] = ()) -> list[dict[str, Any]]:
    """Local studio donors with both a calm and an ``.energetic`` clip (and transcripts) on disk, the manifest's
    clip arousal gap ``energetic - calm`` beside them, largest first."""
    skip = set(exclude)
    out = []
    for donor in manifest.get("donors") or []:
        if donor["id"] in skip or donor.get("gender") not in SEXES:
            continue
        calm = LOCAL_DONORS_DIR / str(donor["wav"])
        energetic = calm.with_name(calm.stem + ".energetic.wav")
        if not (calm.is_file() and energetic.is_file() and calm.with_suffix(".txt").is_file()
                and energetic.with_suffix(".txt").is_file()):
            continue
        clips = donor.get("manner_clips") or {}
        a_calm = num((clips.get("calm") or {}).get("clip_arousal"))
        a_en = num((clips.get("energetic") or {}).get("clip_arousal"))
        gap = None if a_calm is None or a_en is None else a_en - a_calm
        out.append({"id": donor["id"], "sex": donor["gender"], "calm": str(calm), "energetic": str(energetic),
                    "manifest_arousal_calm": a_calm, "manifest_arousal_energetic": a_en, "manifest_gap": gap})
    out.sort(key=lambda d: (-(d["manifest_gap"] if d["manifest_gap"] is not None else -9.0), d["id"]))
    return out


def pick_local(pairs: Sequence[Mapping[str, Any]], per_sex: int = LOCAL_PAIRS_PER_SEX) -> list[Mapping[str, Any]]:
    """The ``per_sex`` largest positive arousal gaps of each sex (balanced)."""
    out: list[Mapping[str, Any]] = []
    for sex in SEXES:
        out += [p for p in pairs if p["sex"] == sex and (p["manifest_gap"] or 0.0) > 0][:per_sex]
    return out


def pick_validation(manifest_rows: Sequence[Mapping[str, Any]], used: Iterable[str]) -> dict[str, dict[str, Any]]:
    """The held-out voices: ``VALIDATION`` when on disk, else the first other local ``book_*`` donor of that sex
    outside the pairs."""
    taken = set(used)
    out: dict[str, dict[str, Any]] = {}
    for sex, name in VALIDATION.items():
        wav = LOCAL_DONORS_DIR / f"{name}.wav"
        if wav.is_file() and wav.with_suffix(".txt").is_file() and name not in taken:
            out[sex] = {"id": name, "src": str(wav), "text": read_text(wav.with_suffix(".txt")), "fallback": False}
            continue
        alt = next((r for r in manifest_rows if r["sex"] == sex and r["id"] not in taken
                    and r["id"].startswith("book_")), None)
        if alt is None:
            raise RuntimeError(f"no held-out validation voice for {sex}")
        out[sex] = {"id": alt["id"], "src": alt["calm"], "text": read_text(Path(alt["calm"]).with_suffix(".txt")),
                    "fallback": True}
    return out


def dialogs_rows(rows: Sequence[Mapping[str, Any]], sex: str, emotion: str) -> list[dict[str, Any]]:
    """Dialogs rows of the sex's speaker (D / M) with the label and the length window, nearest to 7 s first, capped
    (deterministic, never the whole dataset)."""
    lo, hi = DIALOGS_SECONDS[emotion]
    speaker = w0g.DONOR_SPEAKERS[sex]
    found = [dict(r) for r in rows if r.get("emotion") == emotion and r.get("speaker_id") == speaker
             and lo <= float(r["duration"]) <= hi]
    found.sort(key=lambda r: (abs(float(r["duration"]) - w0g.DONOR_TARGET_S), str(r["audio_path"])))
    return found[:DIALOGS_CAP[emotion]]


def check_neutral(wav: Path, text: str, scorer: Any) -> dict[str, Any]:
    """``w0f.inspect_donor`` without the whisper check, plus a voicing floor (a neutral clip is clearly voiced)."""
    acoustic = w0f.inspect_donor(wav, text)
    problems = [p for p in acoustic.get("problems") or [] if p != "not_whisper"]
    voiced = num(acoustic.get("voiced_ratio"))
    if voiced is None or voiced < NEUTRAL_MIN_VOICED:
        problems.append("low_voicing")
    acoustic["problems"] = problems
    audio, rate = w0b.read_span(wav, 0.0, 1e9)
    emo = w0b.describe(audio, rate, scorer, text)
    return {"acoustic": acoustic, "arousal": num(emo.get("arousal")), "valence": num(emo.get("valence")),
            "emo": emo.get("emo")}


def fetch_and_check(cand: dict[str, Any], donors_dir: Path, emotion: str, scorer: Any,
                    fetch: Callable[[str, Path], Path]) -> dict[str, Any]:
    try:
        wav = fetch(str(cand["audio_path"]), donors_dir)
        cand["wav"] = str(wav)
        text = str(cand.get("text") or "")
        cand.update(check_neutral(wav, text, scorer) if emotion == NEUTRAL_LABEL
                    else w0g.check_donor(wav, text, emotion, scorer))
        cand["error"] = None
    except Exception as exc:  # noqa: BLE001 - one bad file never stops the stage; it is recorded
        cand["error"] = f"{type(exc).__name__}: {exc}"[:300]
        cand["acoustic"] = {"problems": ["error"]}
    return cand


def clean(cands: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [c for c in cands if not c.get("error") and not (c.get("acoustic") or {}).get("problems")
            and num(c.get("arousal")) is not None]


def w0g_whispers(w0g_dir: Path, sex: str) -> list[dict[str, Any]]:
    """The Dialogs whisper donors Wave 0G picked for a sex (source clip on disk)."""
    path = w0g_dir / "donors.json"
    if not path.is_file():
        return []
    picked = ((load_json(path).get("picked") or {}).get(sex) or {}).get("whisper") or []
    return [{"audio_path": d["audio_path"], "wav": d["source_wav"], "text": d["text"], "speaker_id": d["speaker_id"],
             "arousal": d.get("arousal"), "acoustic": d.get("acoustic"), "error": None, "from": "w0g"}
            for d in picked if d.get("source") == "dialogs" and Path(str(d.get("source_wav"))).is_file()]


def prepare_side(src: Path, text: str, out: Path, scorer: Any) -> dict[str, Any]:
    """One side of a pair (or a validation voice) through the 0B/0D reference formatting, then measured."""
    ref = w0f.write_donor_ref(src, text, out)
    return {"wav": ref["wav"], "text": text, "src": str(src), **measure_clip(Path(ref["wav"]), text, scorer)}


def pair_summary(pairs: Sequence[Mapping[str, Any]], emotion: str) -> dict[str, Any]:
    cls = EMO_CLASS[emotion]
    emo = [p["emo"] for p in pairs]
    neu = [p["neu"] for p in pairs]
    out = {"n_pairs": len(pairs), "by_source": {s: sum(p["source"] == s for p in pairs)
                                                for s in sorted({p["source"] for p in pairs})},
           "by_sex": {s: sum(p["sex"] == s for p in pairs) for s in SEXES},
           "mean_arousal_emo": w0b.mean(e.get("arousal") for e in emo),
           "mean_arousal_neu": w0b.mean(n.get("arousal") for n in neu),
           "mean_delta_arousal": w0b.mean(p.get("delta_arousal") for p in pairs),
           "mean_voiced_emo": w0b.mean(e.get("voiced_ratio") for e in emo),
           "mean_voiced_neu": w0b.mean(n.get("voiced_ratio") for n in neu),
           "mean_rms_emo": w0b.mean(e.get("rms_dbfs") for e in emo),
           "mean_rms_neu": w0b.mean(n.get("rms_dbfs") for n in neu)}
    if cls:
        out[f"mean_delta_gigaam_{cls}"] = w0b.mean(w0ci.diff(emo_prob(p["emo"], cls), emo_prob(p["neu"], cls))
                                                   for p in pairs)
    return out


def stage_pairs(out_dir: Path, donors_dir: Path, w0g_dir: Path, scorer: Any, force: bool = False,
                fetch: Callable[[str, Path], Path] = w0f.hf_fetch) -> dict[str, Any]:
    """Stage 1: ``pairs.json`` (see the module docstring)."""
    path = out_dir / "pairs.json"
    if path.is_file() and not force:
        log.info("pairs: %s exists, kept", path)
        return load_json(path)
    refs = out_dir / "pair_refs"
    warnings: list[str] = []
    manifest_rows = manifest_pairs(load_json(MANIFEST), exclude=VALIDATION.values())
    local = pick_local(manifest_rows)
    for sex in SEXES:
        n = sum(p["sex"] == sex for p in local)
        if n < LOCAL_PAIRS_PER_SEX:
            warnings.append(f"local {sex}: only {n} calm/.energetic pairs with a positive arousal gap")
    validation_src = pick_validation(manifest_rows, [p["id"] for p in local])
    meta = donors_dir / "metadata.csv"
    if not meta.is_file():
        meta = fetch("metadata.csv", donors_dir)
    rows = w0f.read_metadata(meta)
    candidates: dict[str, list[dict[str, Any]]] = {}
    chosen: dict[str, dict[str, list[Mapping[str, Any]]]] = {sex: {} for sex in SEXES}
    for sex in SEXES:
        # neutral: checked in order until NEUTRAL_PER_SEX clean ones are found
        cands: list[dict[str, Any]] = []
        for cand in dialogs_rows(rows, sex, NEUTRAL_LABEL):
            cands.append(fetch_and_check(cand, donors_dir, NEUTRAL_LABEL, scorer, fetch))
            if len(clean(cands)) >= NEUTRAL_PER_SEX:
                break
        candidates[f"{sex}/{NEUTRAL_LABEL}"] = cands
        chosen[sex][NEUTRAL_LABEL] = clean(cands)[:NEUTRAL_PER_SEX]
        for emotion in EMOTIONS:
            want = DIALOGS_PER_SEX[emotion]
            if emotion == "whisper":
                found = w0g_whispers(w0g_dir, sex)
                if len(found) >= want:
                    chosen[sex][emotion] = found[:want]
                    candidates[f"{sex}/{emotion}"] = found
                    continue
                warnings.append(f"{sex}/whisper: Wave 0G donors missing, picked again from the dataset")
            cands = [fetch_and_check(c, donors_dir, emotion, scorer, fetch) for c in dialogs_rows(rows, sex, emotion)]
            candidates[f"{sex}/{emotion}"] = cands
            ok = clean(cands)
            if emotion == "whisper":
                ok = list(w0g.pick_cell(cands, "whisper"))
            elif emotion == "angry":
                ok = sorted(ok, key=lambda c: -float(c["arousal"]))
            else:
                ok = sorted(ok, key=lambda c: float(c["arousal"]))
            chosen[sex][emotion] = ok[:want]
        for label, picked in chosen[sex].items():
            want = NEUTRAL_PER_SEX if label == NEUTRAL_LABEL else DIALOGS_PER_SEX[label]
            if len(picked) < want:
                warnings.append(f"{sex}/{label}: only {len(picked)} of {want} clean Dialogs clips")
    pairs: dict[str, list[dict[str, Any]]] = {e: [] for e in EMOTIONS}
    neutral_refs: dict[str, list[dict[str, Any]]] = {}
    for sex in SEXES:
        neutral_refs[sex] = []
        for cand in chosen[sex][NEUTRAL_LABEL]:
            stem = w0b.slug(Path(str(cand["audio_path"])).stem)
            side = prepare_side(Path(str(cand["wav"])), str(cand.get("text") or "").strip(),
                                refs / "dialogs_neutral" / f"{sex}__{stem}.wav", scorer)
            neutral_refs[sex].append({**side, "audio_path": cand["audio_path"], "stem": stem})
        if not neutral_refs[sex]:
            warnings.append(f"{sex}: no clean Dialogs neutral clip; no Dialogs pair for this sex")
            continue
        for emotion in EMOTIONS:
            for k, cand in enumerate(chosen[sex][emotion]):
                neu = neutral_refs[sex][k % len(neutral_refs[sex])]
                stem = w0b.slug(Path(str(cand["audio_path"])).stem)
                emo = prepare_side(Path(str(cand["wav"])), str(cand.get("text") or "").strip(),
                                   refs / emotion / f"{sex}__dialogs__{stem}.wav", scorer)
                pairs[emotion].append({"pair_id": f"{emotion}__{sex}__dialogs__{stem}__vs__{neu['stem']}",
                                       "emotion": emotion, "sex": sex, "source": "dialogs",
                                       "speaker_id": w0g.DONOR_SPEAKERS[sex], "emo": emo,
                                       "neu": {k2: v for k2, v in neu.items() if k2 != "stem"}})
    for donor in local:
        calm, energetic = Path(donor["calm"]), Path(donor["energetic"])
        emo = prepare_side(energetic, read_text(energetic.with_suffix(".txt")),
                           refs / "angry" / f"{donor['sex']}__local__{donor['id']}__energetic.wav", scorer)
        neu = prepare_side(calm, read_text(calm.with_suffix(".txt")),
                           refs / "angry" / f"{donor['sex']}__local__{donor['id']}__calm.wav", scorer)
        pairs["angry"].append({"pair_id": f"angry__{donor['sex']}__local__{donor['id']}", "emotion": "angry",
                               "sex": donor["sex"], "source": "local", "speaker_id": donor["id"],
                               "manifest_gap": donor["manifest_gap"], "emo": emo, "neu": neu})
    for emotion, items in pairs.items():
        for pair in items:
            pair["delta_arousal"] = w0ci.diff(pair["emo"].get("arousal"), pair["neu"].get("arousal"))
            pair["delta_voiced"] = w0ci.diff(pair["emo"].get("voiced_ratio"), pair["neu"].get("voiced_ratio"))
            cls = EMO_CLASS[emotion]
            if cls:
                pair[f"delta_gigaam_{cls}"] = w0ci.diff(emo_prob(pair["emo"], cls), emo_prob(pair["neu"], cls))
        if not items:
            raise RuntimeError(f"no {emotion} pair could be built: see the warnings {warnings}")
    validation = {sex: {"id": v["id"], "fallback": v["fallback"],
                        **prepare_side(Path(v["src"]), v["text"], refs / "validation" / f"{v['id']}.wav", scorer)}
                  for sex, v in validation_src.items()}
    leak = {v["id"] for v in validation.values()} & {p["speaker_id"] for ps in pairs.values() for p in ps}
    if leak:
        raise RuntimeError(f"validation voices also in the pairs: {sorted(leak)}")
    for warning in warnings:
        log.warning("pairs: %s", warning)
    report = {"dataset": w0f.DATASET_REPO, "license": w0f.DATASET_LICENSE, "metadata": str(meta),
              "rules": {"local": f"top {LOCAL_PAIRS_PER_SEX} per sex by the manifest clip arousal gap "
                                 "(energetic - calm > 0), validation voices excluded",
                        "dialogs": {e: f"{DIALOGS_PER_SEX[e]} per sex, {DIALOGS_SECONDS[e]} s" for e in EMOTIONS},
                        "neutral": f"{NEUTRAL_PER_SEX} per sex, {DIALOGS_SECONDS['neutral']} s, voiced >= "
                                   f"{NEUTRAL_MIN_VOICED}, no clipping / cut-off / dirty text / too quiet",
                        "pairing": "the k-th emotional Dialogs clip of a speaker with that speaker's k-th neutral "
                                   "clip (cycled); local pairs are the donor's own calm / .energetic clips",
                        "format": "both sides through w0f.write_donor_ref: 24 kHz mono, -3 dBFS peak, "
                                  "stt.ru_samples.finish (fades + 1 s silence)"},
              "manifest_ranking": manifest_rows, "candidates": candidates, "neutral": neutral_refs,
              "pairs": pairs, "summary": {e: pair_summary(pairs[e], e) for e in EMOTIONS},
              "validation": validation, "warnings": warnings}
    save_json(path, report)
    return load_json(path)


# --- stage 2: extract -------------------------------------------------------------------------------------------------
def vector_path(out_dir: Path, emotion: str, kind: str) -> Path:
    return out_dir / "vectors" / f"{emotion}_{kind}.pt"


def probe(text: str) -> dict[str, Any]:
    return {"text": text, "duration": w0a.line_duration(text, w0a.load_target_rate())}


def stage_extract(out_dir: Path, pairs: Mapping[str, Any], characters: Mapping[str, Mapping[str, Any]], scorer: Any,
                  tokens: int = DEFAULT_TOKENS, device: str = "cuda", force: bool = False,
                  runner: Runner = run_steer_worker) -> dict[str, Any]:
    """Stage 2: ``extract.json`` + ``vectors/<emotion>_tokens.pt`` (one worker run for all pairs)."""
    path = out_dir / "extract.json"
    have = all(vector_path(out_dir, e, "tokens").is_file() for e in EMOTIONS)
    if path.is_file() and have and not force and load_json(path).get("tokens") == tokens:
        log.info("extract: %s exists, kept", path)
        return load_json(path)
    scorer.close()  # the video memory goes to the worker
    job = {**base_job(characters, device), "seed": ESPEECH_SEED, "tokens": tokens, "probe": probe(PROBE_EXTRACT),
           "vectors_dir": str(out_dir / "vectors"),
           "pairs": [{"pair_id": p["pair_id"], "emotion": e, "emo": {"wav": p["emo"]["wav"], "text": p["emo"]["text"]},
                      "neu": {"wav": p["neu"]["wav"], "text": p["neu"]["text"]}}
                     for e in EMOTIONS for p in (pairs.get("pairs") or {}).get(e) or []]}
    log.info("extract: %d pairs, one worker run", len(job["pairs"]))
    made = runner("extract", job, out_dir / "extract_work")
    failed = [p for p in made.get("pairs") or [] if p.get("error")]
    missing = [e for e in EMOTIONS if e not in (made.get("vectors") or {})]
    if missing:
        raise RuntimeError(f"extract: no vector for {missing}; failed pairs: {[p['pair_id'] for p in failed]}")
    report = {"tokens": tokens, "blocks": list(BLOCKS), "nfe": NFE, "seed": ESPEECH_SEED, "probe": job["probe"],
              "info": made.get("info"), "total_s": made.get("total_s"), "vectors": made.get("vectors"),
              "pairs": made.get("pairs"), "failed": [p["pair_id"] for p in failed]}
    save_json(path, report)
    return load_json(path)


# --- stage 3: Emotional Token Searching -------------------------------------------------------------------------------
def search_items(out_dir: Path, pairs: Mapping[str, Any], tokens: int) -> list[dict[str, Any]]:
    """Per validation voice: the unsteered probe, then every emotion x token ``i`` (``u_tokens[:, :, i]``) and the
    ``v_mean`` ablation, at ``ALPHA_SEARCH``."""
    line = probe(PROBE_SEARCH)
    items: list[dict[str, Any]] = []
    for sex, voice in (pairs.get("validation") or {}).items():
        common = {"ref_wav": voice["wav"], "ref_text": voice["text"], "text": line["text"],
                  "duration": line["duration"], "seed": ESPEECH_SEED, "voice": voice["id"], "sex": sex}
        raw = out_dir / "search" / "raw"
        items.append({**common, "key": f"{sex}__base", "emotion": None, "variant": "base", "token": None,
                      "steer": None, "out_wav": str(raw / f"{sex}__base.wav")})
        for emotion in EMOTIONS:
            vec = str(vector_path(out_dir, emotion, "tokens"))
            alpha = ALPHA_SEARCH[emotion]
            for i in range(tokens):
                key = f"{sex}__{emotion}__t{i:02d}"
                items.append({**common, "key": key, "emotion": emotion, "variant": "token", "token": i,
                              "steer": {"path": vec, "field": "u_tokens", "token": i, "alpha": alpha},
                              "out_wav": str(raw / f"{key}.wav")})
            key = f"{sex}__{emotion}__v_mean"
            items.append({**common, "key": key, "emotion": emotion, "variant": "v_mean", "token": None,
                          "steer": {"path": vec, "field": "v_mean", "token": None, "alpha": alpha},
                          "out_wav": str(raw / f"{key}.wav")})
    return items


def score_probe(raw: Path, text: str, trim: Mapping[str, Any], scorer: Any, final: Path) -> dict[str, Any]:
    """A short search take through the trim, then arousal, GigaAM-Emo, voicing, level, CER and acoustic flags."""
    from voiceover.engine import postprocess_audio
    from voiceover.speech_check import check_audio

    audio, rate = w0b.read_span(raw, 0.0, 1e9)
    processed, _, _ = postprocess_audio(audio[:, None], rate, dict(trim))
    speech = np.asarray(processed, dtype=np.float32)[:, 0]
    w0b.write_wav(final, speech, rate, subtype="PCM_16")
    if not speech.size:
        return {"error": "empty after trim", "audio_flags": ["silence"], "cer": 1.0}
    desc = w0b.describe(speech, rate, scorer, text.replace("+", ""))
    check = check_audio(scorer.recognizer, text, speech, rate)
    level = w0f.loudness(final)
    return {"error": None, "arousal": num(desc.get("arousal")), "emo": desc.get("emo"),
            "voiced_ratio": num(desc.get("voiced_ratio")), "f0_median_hz": num(desc.get("f0_median_hz")),
            "rms_dbfs": level["rms_dbfs"], "lufs": level["lufs"], "seconds": level["seconds"],
            "cer": num(check.get("cer")), "heard": check.get("heard"), "check_flags": check.get("flags"),
            "audio_flags": list(scorer.audio_flags(speech, rate))}


def score_search_takes(items: Sequence[Mapping[str, Any]], results: Mapping[str, Mapping[str, Any]],
                       trim: Mapping[str, Any], scorer: Any, final_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for n, item in enumerate(items, 1):
        rec = results.get(item["key"]) or {"error": "no result"}
        if rec.get("error") or not Path(item["out_wav"]).is_file():
            out[item["key"]] = {"error": rec.get("error") or "no take"}
            continue
        try:
            out[item["key"]] = score_probe(Path(item["out_wav"]), str(item["text"]), trim_for(item["emotion"], trim),
                                           scorer, final_dir / f"{item['key']}.wav")
        except Exception as exc:  # noqa: BLE001 - recorded; the token counts as not clean
            out[item["key"]] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if n % 50 == 0:
            log.info("search: scored %d/%d", n, len(items))
    return out


def take_clean(m: Mapping[str, Any], max_cer: float = SEARCH_MAX_CER) -> bool:
    cer = num(m.get("cer"))
    return not m.get("error") and not m.get("audio_flags") and cer is not None and cer <= max_cer


def token_score(emotion: str, m: Mapping[str, Any], base: Mapping[str, Any]) -> float | None:
    """The per-voice search score of a steered take against the same voice's unsteered take."""
    if m.get("error") or base.get("error"):
        return None
    arousal, b_arousal = num(m.get("arousal")), num(base.get("arousal"))
    voiced, b_voiced = num(m.get("voiced_ratio")), num(base.get("voiced_ratio"))
    if emotion == "angry":
        if arousal is None or b_arousal is None:
            return None
        gig = w0ci.diff(emo_prob(m, "angry"), emo_prob(base, "angry")) or 0.0
        penalty = ANGRY_VOICING_PENALTY if voiced is None or voiced < ANGRY_MIN_VOICED else 0.0
        return (arousal - b_arousal) + 0.5 * gig - penalty
    if emotion == "whisper":
        rms, b_rms, cer = num(m.get("rms_dbfs")), num(base.get("rms_dbfs")), num(m.get("cer"))
        if voiced is None or b_voiced is None or rms is None or b_rms is None:
            return None
        return (b_voiced - voiced) - 0.05 * max(0.0, rms - (b_rms + WHISPER_RMS_SLACK_DB)) - 0.5 * (cer or 0.0)
    if arousal is None or b_arousal is None:
        return None
    gig = w0ci.diff(emo_prob(m, "sad"), emo_prob(base, "sad")) or 0.0
    return (b_arousal - arousal) + 0.5 * gig


def variant_row(emotion: str, keys: Mapping[str, str], scores: Mapping[str, Mapping[str, Any]],
                bases: Mapping[str, Mapping[str, Any]], max_cer: float = SEARCH_MAX_CER) -> dict[str, Any]:
    """One steering variant (a token, ``v_mean`` or ``s_hat``) over the validation voices: per voice metrics and
    score, clean on every voice, mean score."""
    per: dict[str, Any] = {}
    for sex, key in keys.items():
        m = scores.get(key) or {"error": "missing"}
        per[sex] = {k: m.get(k) for k in ("error", "arousal", "voiced_ratio", "rms_dbfs", "cer", "audio_flags",
                                          "heard")}
        per[sex]["gigaam"] = m.get("emo")
        per[sex]["score"] = token_score(emotion, m, bases.get(sex) or {"error": "no base"})
        per[sex]["clean"] = take_clean(m, max_cer)
    values = [v["score"] for v in per.values()]
    return {"voices": per, "clean": all(v["clean"] for v in per.values()),
            "flags": sum(len(v.get("audio_flags") or []) + (1 if v.get("error") else 0) for v in per.values()),
            "mean_cer": w0b.mean(v.get("cer") for v in per.values()),
            "score": None if any(s is None for s in values) else float(np.mean(values))}


def softmax_weights(scores: Sequence[float], temp: float = SOFTMAX_TEMP) -> list[float]:
    """Softmax over z-scored scores (well-calibrated across metrics of different scale)."""
    arr = np.asarray(scores, dtype=np.float64)
    std = float(arr.std())
    z = (arr - arr.mean()) / std if std > 1e-12 else np.zeros_like(arr)
    e = np.exp((z - z.max()) / temp)
    return [float(x) for x in e / e.sum()]


def select_tokens(rows: Mapping[int, Mapping[str, Any]], top_k: int) -> dict[str, Any]:
    """Clean tokens (no flags, CER <= 0.15 on both voices) ranked by score; relaxed with a warning when fewer than
    ``MIN_CLEAN_TOKENS`` survive (CER <= 0.30 and no clipping, then any scored token)."""
    warnings: list[str] = []
    scored = {i: r for i, r in rows.items() if r.get("score") is not None}
    pool = {i: r for i, r in scored.items() if r["clean"]}
    rule = f"clean (no flags, CER <= {SEARCH_MAX_CER})"
    if len(pool) < top_k:
        warnings.append(f"only {len(pool)} clean tokens of {len(rows)} (top-k {top_k})")
    if len(pool) < MIN_CLEAN_TOKENS:
        pool = {i: r for i, r in scored.items()
                if num(r.get("mean_cer")) is not None and float(r["mean_cer"]) <= RELAXED_MAX_CER
                and not any("clipping" in (v.get("audio_flags") or []) for v in r["voices"].values())}
        rule = f"relaxed (CER <= {RELAXED_MAX_CER}, no clipping)"
        warnings.append(f"fewer than {MIN_CLEAN_TOKENS} clean tokens: filter relaxed to {rule} -> {len(pool)}")
        if len(pool) < MIN_CLEAN_TOKENS:
            pool = dict(scored)
            rule = "any scored token (nothing passed the relaxed filter)"
            warnings.append(f"relaxed filter left {len(pool)} tokens: {rule}")
    if not pool:
        raise RuntimeError("no token could be scored")
    top = sorted(pool, key=lambda i: (-float(pool[i]["score"]), i))[:top_k]
    weights = softmax_weights([float(pool[i]["score"]) for i in top])
    return {"top_k_indices": top, "weights": weights, "scores": [float(pool[i]["score"]) for i in top],
            "n_clean": sum(1 for r in scored.values() if r["clean"]), "n_scored": len(scored), "pool_rule": rule,
            "warnings": warnings}


def build_steered(tokens_pt: Path, steered_pt: Path, selection: Mapping[str, Any], emotion: str) -> dict[str, Any]:
    """``s_hat = sum w_i u_tokens[:, :, i]`` saved with ``v_mean`` and the search provenance."""
    import torch

    data = torch.load(str(tokens_pt), map_location="cpu", weights_only=True)
    u = data["u_tokens"].float()
    idx = torch.tensor(selection["top_k_indices"], dtype=torch.long)
    w = torch.tensor(selection["weights"], dtype=torch.float32)
    s_hat = (u[:, :, idx, :] * w.view(1, 1, -1, 1)).sum(dim=2)
    steered_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp = steered_pt.with_name(f".{steered_pt.name}.tmp")
    torch.save({"s_hat": s_hat.contiguous(), "v_mean": data["v_mean"].float().contiguous(),
                "top_k_indices": list(selection["top_k_indices"]), "weights": list(selection["weights"]),
                "scores": list(selection["scores"]), "blocks": list(data.get("blocks") or BLOCKS),
                "nfe_step": int(data.get("nfe_step") or NFE), "tokens": int(data.get("tokens") or u.shape[2]),
                "n_pairs": int(data.get("n_pairs") or 0), "emotion": emotion,
                "alpha_search": ALPHA_SEARCH[emotion]}, str(tmp))
    tmp.replace(steered_pt)
    return {"path": str(steered_pt), "s_hat_norm_by_block": [round(float(v), 4)
                                                             for v in s_hat.norm(dim=-1).mean(dim=1)],
            "v_mean_norm_by_block": [round(float(v), 4) for v in data["v_mean"].float().norm(dim=-1).mean(dim=1)],
            "cos_s_hat_v_mean": round(float(torch.nn.functional.cosine_similarity(
                s_hat.flatten(), data["v_mean"].float().flatten(), dim=0)), 4)}


def stage_search(out_dir: Path, pairs: Mapping[str, Any], characters: Mapping[str, Mapping[str, Any]], scorer: Any,
                 tokens: int = DEFAULT_TOKENS, top_k: int = DEFAULT_TOP_K, device: str = "cuda", force: bool = False,
                 runner: Runner = run_steer_worker) -> dict[str, Any]:
    """Stage 3: ``search.json`` + ``vectors/<emotion>_steered.pt``. Two worker runs: the candidates (+ baseline,
    ``v_mean``), then ``s_hat`` on the validation voices for the ablation; the scorer is closed before each."""
    path = out_dir / "search.json"
    have = all(vector_path(out_dir, e, "steered").is_file() for e in EMOTIONS)
    if path.is_file() and have and not force:
        old = load_json(path)
        if old.get("tokens") == tokens and old.get("top_k") == top_k:
            log.info("search: %s exists, kept", path)
            return old
    job = base_job(characters, device)
    trim = production_trim(characters)
    items = search_items(out_dir, pairs, tokens)
    scorer.close()
    results = synth_batch("search", job, items, out_dir / "search" / "work_candidates", force, runner)
    scores = score_search_takes(items, results, trim, scorer, out_dir / "search" / "final")
    sexes = list((pairs.get("validation") or {}).keys())
    # the unsteered take once more through the whisper-safe trim: whisper tokens are compared like for like
    base_items = [{**i, "key": f"{i['key']}_whisper_trim", "emotion": "whisper"} for i in items
                  if i["variant"] == "base"]
    scores.update(score_search_takes(base_items, {b["key"]: results.get(b["key"][:-len("_whisper_trim")]) or {}
                                                  for b in base_items}, trim, scorer, out_dir / "search" / "final"))
    bases_by: dict[str, dict[str, Mapping[str, Any]]] = {
        e: {sex: scores.get(f"{sex}__base{'_whisper_trim' if e == 'whisper' else ''}") or {"error": "missing"}
            for sex in sexes} for e in EMOTIONS}
    token_rows: dict[str, dict[int, dict[str, Any]]] = {}
    selections: dict[str, dict[str, Any]] = {}
    vectors: dict[str, Any] = {}
    for emotion in EMOTIONS:
        bases = bases_by[emotion]
        token_rows[emotion] = {i: {"token": i, **variant_row(emotion, {s: f"{s}__{emotion}__t{i:02d}" for s in sexes},
                                                              scores, bases)} for i in range(tokens)}
        selections[emotion] = select_tokens(token_rows[emotion], top_k)
        for warning in selections[emotion]["warnings"]:
            log.warning("search: %s: %s", emotion, warning)
        vectors[emotion] = build_steered(vector_path(out_dir, emotion, "tokens"),
                                         vector_path(out_dir, emotion, "steered"), selections[emotion], emotion)
    # ablation: s_hat on the validation voices (same probe, seed and alpha as the candidates)
    line = probe(PROBE_SEARCH)
    abl_items = []
    for sex, voice in (pairs.get("validation") or {}).items():
        for emotion in EMOTIONS:
            key = f"{sex}__{emotion}__s_hat"
            abl_items.append({"key": key, "ref_wav": voice["wav"], "ref_text": voice["text"], "text": line["text"],
                              "duration": line["duration"], "seed": ESPEECH_SEED, "emotion": emotion,
                              "steer": {"path": str(vector_path(out_dir, emotion, "steered")), "field": "s_hat",
                                        "token": None, "alpha": ALPHA_SEARCH[emotion]},
                              "out_wav": str(out_dir / "search" / "raw" / f"{key}.wav")})
    scorer.close()
    abl_results = synth_batch("synthesize", job, abl_items, out_dir / "search" / "work_ablation", force, runner)
    scores.update(score_search_takes(abl_items, abl_results, trim, scorer, out_dir / "search" / "final"))
    ablation: dict[str, Any] = {}
    for emotion in EMOTIONS:
        bases = bases_by[emotion]
        best_i = max((i for i, r in token_rows[emotion].items() if r.get("score") is not None and r["clean"]),
                     key=lambda i: float(token_rows[emotion][i]["score"]), default=None)
        ablation[emotion] = {
            "alpha": ALPHA_SEARCH[emotion],
            "s_hat": variant_row(emotion, {s: f"{s}__{emotion}__s_hat" for s in sexes}, scores, bases),
            "v_mean": variant_row(emotion, {s: f"{s}__{emotion}__v_mean" for s in sexes}, scores, bases),
            "best_token": None if best_i is None else {"token": best_i, **token_rows[emotion][best_i]}}
    report = {"tokens": tokens, "top_k": top_k, "temp": SOFTMAX_TEMP, "alpha_search": ALPHA_SEARCH,
              "probe": line, "validation": {s: v["id"] for s, v in (pairs.get("validation") or {}).items()},
              "trim": {"angry/sad": trim, "whisper": whisper_trim(trim)},
              "rules": {"clean": f"no acoustic flag and CER <= {SEARCH_MAX_CER} on every validation voice",
                        "angry": f"delta arousal + 0.5 x delta GigaAM angry - {ANGRY_VOICING_PENALTY} if voiced < "
                                 f"{ANGRY_MIN_VOICED}",
                        "whisper": f"(base voiced - voiced) - 0.05 x max(0, RMS - (base RMS + "
                                   f"{WHISPER_RMS_SLACK_DB})) - 0.5 x CER",
                        "sad": "(base arousal - arousal) + 0.5 x delta GigaAM sad",
                        "weights": f"softmax(z-scored top-k scores / {SOFTMAX_TEMP})"},
              "baseline": bases_by, "tokens_table": {e: [token_rows[e][i] for i in range(tokens)] for e in EMOTIONS},
              "selection": selections, "vectors": vectors, "ablation": ablation,
              "worker": {"candidates": len(items), "ablation": len(abl_items)}}
    save_json(path, report)
    return load_json(path)


# --- stage 4: sweep ---------------------------------------------------------------------------------------------------
def w0g_m7(w0g_dir: Path) -> dict[str, Path]:
    """Wave 0G's ``M7_calm`` takes of the homograph line per line key (final WAV on disk)."""
    path = w0g_dir / "espeech.json"
    if not path.is_file():
        return {}
    out = {}
    for take in load_json(path).get("takes") or []:
        if take.get("arm") == M7_ARM and not take.get("error") and take.get("wav") and Path(take["wav"]).is_file():
            out[str(take["line_key"])] = Path(take["wav"])
    return out


def sweep_items(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                w0g_dir: Path) -> list[dict[str, Any]]:
    """Every line x emotion x alpha with ``s_hat`` and the hero's untouched calm reference, plus a new ``M7_calm``
    of a homograph line when Wave 0G has none."""
    have_m7 = w0g_m7(w0g_dir)
    items = []
    raw = out_dir / "sweep" / "raw"
    for line in lines:
        character = characters[line["hero"]]
        f5 = character["f5"]
        common = {"line_key": line["line_key"], "hero": line["hero"], "scene": line["scene"], "text": line["text"],
                  "duration": line["duration"], "window_s": line["window_s"], "seed": ESPEECH_SEED,
                  "ref_wav": character["calm_ru_wav"], "ref_text": character["calm_ru_text"],
                  "prefix": f5.get("prefix", ""), "slack_s": float(f5.get("slack_s", 0.0)),
                  **({"listen": list(line["listen"])} if line.get("listen") else {})}
        if line["scene"] is None and line["line_key"] not in have_m7:
            key = f"{line['line_key']}__{M7_ARM}"
            items.append({**common, "key": key, "arm": M7_ARM, "emotion": None, "alpha": None, "steer": None,
                          "out_wav": str(raw / f"{key}.wav")})
        for emotion in EMOTIONS:
            for alpha in ALPHAS[emotion]:
                arm = arm_key(emotion, alpha)
                key = f"{line['line_key']}__{arm}"
                items.append({**common, "key": key, "arm": arm, "emotion": emotion, "alpha": alpha,
                              "steer": {"path": str(vector_path(out_dir, emotion, "steered")), "field": "s_hat",
                                        "token": None, "alpha": alpha},
                              "out_wav": str(raw / f"{key}.wav")})
    return items


SWEEP_FIELDS = ("key", "line_key", "hero", "scene", "arm", "emotion", "alpha", "seed", "text", "window_s")


def stage_sweep(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                w0g_dir: Path, scorer: Any, device: str = "cuda", force: bool = False,
                runner: Runner = run_steer_worker, tokens: int = DEFAULT_TOKENS,
                top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
    """Stage 4: ``sweep.json``: one worker run for every take; each take trimmed (production for angry / sad /
    M7, ``edge_dbfs`` -55 for whisper) and scored (``w0cf.score_arm_line``) with raw / final levels."""
    path = out_dir / "sweep.json"
    if path.is_file() and not force:
        old = load_json(path)
        if old.get("tokens", DEFAULT_TOKENS) == tokens and old.get("top_k", DEFAULT_TOP_K) == top_k:
            log.info("sweep: %s exists, kept", path)
            return old
        log.info("sweep: tokens/top_k changed (%s/%s -> %s/%s), recomputing",
                 old.get("tokens", DEFAULT_TOKENS), old.get("top_k", DEFAULT_TOP_K), tokens, top_k)
    job = base_job(characters, device)
    items = sweep_items(out_dir, lines, characters, w0g_dir)
    scorer.close()
    results = synth_batch("synthesize", job, items, out_dir / "sweep" / "work", force, runner)
    takes = []
    for n, item in enumerate(items, 1):
        rec = results.get(item["key"]) or {"error": "no result from the worker"}
        entry: dict[str, Any] = {k: item.get(k) for k in SWEEP_FIELDS}
        entry.update(error=rec.get("error"), hooks=rec.get("hooks"), worker_seconds=rec.get("seconds"))
        raw = Path(item["out_wav"])
        if not entry["error"] and raw.is_file():
            character = characters[item["hero"]]
            trim = trim_for(item["emotion"], character["f5"]["trim"])
            trimmed = {**character, "f5": {**character["f5"], "trim": trim}}
            final = out_dir / "sweep" / "final" / f"{item['key']}.wav"
            try:
                scored = w0cf.score_arm_line(raw, item, trimmed, scorer, final)
                entry.update({k: v for k, v in scored.items() if k != "voice_print"})
                entry["trim"] = trim
                entry["raw_level"] = w0f.loudness(raw)
                entry["final_level"] = w0f.loudness(final)
                entry["trim_removed_s"] = round(entry["raw_level"]["seconds"] - entry["final_level"]["seconds"], 3)
            except Exception as exc:  # noqa: BLE001 - recorded, the take counts as missing
                entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
        elif not entry["error"]:
            entry["error"] = "no take"
        takes.append(entry)
        if n % 25 == 0:
            log.info("sweep: trimmed and scored %d/%d", n, len(items))
    report = {"seed": ESPEECH_SEED, "tokens": tokens, "top_k": top_k, "job": job,
              "alphas": {e: list(a) for e, a in ALPHAS.items()},
              "whisper_edge_dbfs": WHISPER_EDGE_DBFS, "takes": takes}
    save_json(path, report)
    return load_json(path)


# --- stage 5: scores and the gate -------------------------------------------------------------------------------------
def all_arms() -> list[tuple[str, str, float]]:
    return [(arm_key(e, a), e, a) for e in EMOTIONS for a in ALPHAS[e]]


def m7_source(line: Mapping[str, Any], w0d_dir: Path, w0g_dir: Path, sweep_by_key: Mapping[str, Any]
              ) -> Path | None:
    if line["scene"]:
        return w0f.m7_wav(w0d_dir, line["scene"])
    found = w0g_m7(w0g_dir).get(line["line_key"])
    if found is not None:
        return found
    own = sweep_by_key.get(f"{line['line_key']}__{M7_ARM}") or {}
    return Path(own["wav"]) if not own.get("error") and own.get("wav") else None


def transfer(out: Any, base: Any, ref_delta: Any) -> float | None:
    """0A's transfer ``(out - M7) / (mean paired donor arousal_emo - arousal_neu)``; None when the donor gap is not
    above ``MIN_TRANSFER_DEN``."""
    o, b, d = num(out), num(base), num(ref_delta)
    if o is None or b is None or d is None or d <= MIN_TRANSFER_DEN:
        return None
    return (o - b) / d


def stage_score(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                w0d_dir: Path, w0g_dir: Path, sweep: Mapping[str, Any], pairs: Mapping[str, Any], scorer: Any,
                force: bool = False, tokens: int = DEFAULT_TOKENS, top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
    """Stage 5: ``score.json``: every take and its line's ``M7_calm`` scored with one scorer (``w0f.score_take``, no
    second trim); identity / emotion numbers against M7; the summary per emotion x alpha and the gate."""
    path = out_dir / "score.json"
    if path.is_file() and not force:
        old = load_json(path)
        if old.get("tokens", DEFAULT_TOKENS) == tokens and old.get("top_k", DEFAULT_TOP_K) == top_k:
            log.info("score: %s exists, kept", path)
            return old
        log.info("score: tokens/top_k changed (%s/%s -> %s/%s), recomputing",
                 old.get("tokens", DEFAULT_TOKENS), old.get("top_k", DEFAULT_TOP_K), tokens, top_k)
    by_key = {t["key"]: t for t in sweep.get("takes") or []}
    summary_pairs = pairs.get("summary") or {}
    out_lines: dict[str, Any] = {}
    for line in lines:
        lk, hero = line["line_key"], line["hero"]
        character = characters[hero]
        item = {"text": line["text"], "listen": list(line.get("listen") or []), "window_s": line["window_s"]}
        sources: dict[str, Path | None] = {M7_ARM: m7_source(line, w0d_dir, w0g_dir, by_key)}
        for arm, _, _ in all_arms():
            take = by_key.get(f"{lk}__{arm}") or {}
            sources[arm] = Path(take["wav"]) if not take.get("error") and take.get("wav") else None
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
        for arm, entry in takes.items():
            if entry.get("error"):
                continue
            budget = max(float(line["window_s"]), float(line["duration"]))
            entry["overflow_budget"] = bool(num(entry.get("seconds")) is not None
                                            and float(entry["seconds"]) > budget + w0cf.OVERFLOW_TOL_S)
            entry["budget_s"] = round(budget, 3)
            entry["f5_duration"] = round(float(line["duration"]), 3)
            entry["cos_m7"] = w0b.cosine(prints.get(arm), prints.get(M7_ARM))
            entry["continuity_delta"] = w0ci.diff(entry.get("cos_centroid"), m7.get("cos_centroid"))
            for key in ("arousal", "rms_dbfs", "lufs", "voiced_ratio", "f0_median_hz", "seconds", "cer"):
                entry[f"delta_{key}_vs_m7"] = w0ci.diff(entry.get(key), m7.get(key))
            entry["f0_shift_st_vs_m7"] = w0ci.semitones(entry.get("f0_median_hz"), m7.get("f0_median_hz"))
            for cls in ("angry", "sad", "neutral"):
                entry[f"delta_gigaam_{cls}_vs_m7"] = w0ci.diff(emo_prob(entry, cls), emo_prob(m7, cls))
            if arm == M7_ARM:
                continue
            _, emotion, alpha_s = arm.split("__")
            sweep_take = by_key.get(f"{lk}__{arm}") or {}
            ref_delta = (summary_pairs.get(emotion) or {}).get("mean_delta_arousal")
            entry.update(emotion=emotion, alpha=float(alpha_s[1:]), donor_delta_arousal=ref_delta,
                         trim_removed_s=sweep_take.get("trim_removed_s"),
                         raw_rms_dbfs=(sweep_take.get("raw_level") or {}).get("rms_dbfs"),
                         hooks=sweep_take.get("hooks"),
                         arousal_transfer=transfer(entry.get("arousal"), m7.get("arousal"), ref_delta))
        out_lines[lk] = {"hero": hero, "scene": line["scene"], "line_emotion": line["line_emotion"],
                         "window_s": line["window_s"], "takes": takes}
    summary = summarize(out_lines)
    gate = evaluate_gate(summary)
    report = {"tokens": tokens, "top_k": top_k, "lines": out_lines, "summary": summary, "gate": gate["per_arm"],
              "go": gate["go"], "go_reasons": gate["go_reasons"], "best": gate["best"], "gate_rules": gate_rules()}
    save_json(path, report)
    return load_json(path)


def summarize(lines: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Per emotion x alpha over all 17 lines: medians of the takes and of the same lines' M7 takes, counts."""
    med = w0b.median
    out: dict[str, dict[str, Any]] = {}
    for arm, emotion, alpha in all_arms():
        rows = [(lk, line["takes"].get(arm) or {"error": "missing"}, line["takes"].get(M7_ARM) or {})
                for lk, line in lines.items()]
        made = [(lk, r, m) for lk, r, m in rows if not r.get("error")]
        takes = [r for _, r, _ in made]
        m7s = [m for _, _, m in made if not m.get("error")]
        homograph = [r for lk, r, _ in made if lk.endswith(f"__{HOMOGRAPH_ID}")]
        deltas = [num(r.get("delta_arousal_vs_m7")) for r in takes]
        deltas = [d for d in deltas if d is not None]
        cls = EMO_CLASS[emotion]
        by_hero: dict[str, Any] = {}
        for hero in HERO_SCENES:
            mine = [r for lk, r, _ in made if lines[lk]["hero"] == hero]
            by_hero[hero] = {"made": len(mine), **{f"median_{k}": med(r.get(k) for r in mine)
                                                   for k in ("cos_centroid", "cos_m7", "arousal", "voiced_ratio",
                                                             "rms_dbfs", "cer", "arousal_transfer",
                                                             "delta_arousal_vs_m7")}}
        out.setdefault(emotion, {})[f"{alpha:g}"] = {
            "arm": arm, "alpha": alpha, "lines": len(rows), "made": len(made),
            "missing": [lk for lk, r, _ in rows if r.get("error")],
            **{f"median_{k}": med(r.get(k) for r in takes)
               for k in ("cos_centroid", "cos_m7", "continuity_delta", "arousal", "delta_arousal_vs_m7",
                         "arousal_transfer", "voiced_ratio", "rms_dbfs", "lufs", "f0_median_hz", "f0_shift_st_vs_m7",
                         "cer", "trim_removed_s", "seconds")},
            **{f"m7_median_{k}": med(m.get(k) for m in m7s)
               for k in ("cos_centroid", "arousal", "voiced_ratio", "rms_dbfs", "lufs", "cer")},
            "median_delta_gigaam_vs_m7": med(r.get(f"delta_gigaam_{cls}_vs_m7") for r in takes) if cls else None,
            "gigaam_class": cls,
            "positive_arousal_share": (sum(d > 0 for d in deltas) / len(deltas)) if deltas else None,
            "transfer_n": sum(num(r.get("arousal_transfer")) is not None for r in takes),
            "homograph_stress_errors": sum(int(r.get("stress_errors") or 0) for r in homograph),
            "homograph_made": len(homograph),
            "stress_errors_total": sum(int(r.get("stress_errors") or 0) for r in takes),
            "defect_takes": {lk: r.get("defects") for lk, r, _ in made if r.get("defects")},
            "overflow_takes": [lk for lk, r, _ in made if r.get("overflow_budget")],
            "overflow_window_takes": [lk for lk, r, _ in made if r.get("overflows")],
            "by_hero": by_hero}
    return out


def emotion_checks(s: Mapping[str, Any], emotion: str) -> dict[str, bool]:
    if emotion == "angry":
        return {"arousal_transfer_ge_40": w0g._ge(s.get("median_arousal_transfer"), GATE_TRANSFER)}
    if emotion == "whisper":
        base = num(s.get("m7_median_voiced_ratio"))
        voiced = num(s.get("median_voiced_ratio"))
        rms, m7_rms = num(s.get("median_rms_dbfs")), num(s.get("m7_median_rms_dbfs"))
        return {"voiced_clearly_lower": voiced is not None and voiced <= max(VOICED_ABS, VOICED_REL * (base or 0.0)),
                "rms_not_above_m7_plus_1db": rms is not None and m7_rms is not None
                and rms <= m7_rms + WHISPER_RMS_TOL_DB}
    return {"arousal_lower_than_m7": w0g._lt(s.get("median_arousal"), s.get("m7_median_arousal"))}


def strength(s: Mapping[str, Any], emotion: str) -> float:
    """How strong the emotion is (larger is stronger), to pick among passing alphas."""
    if emotion == "angry":
        return num(s.get("median_arousal_transfer")) or -9.0
    if emotion == "whisper":
        return -(num(s.get("median_voiced_ratio")) or 9.0)
    return -(num(s.get("median_arousal")) or 9.0)


def evaluate_gate(summary: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """0G's pre-registered gate per emotion x alpha (identity, emotion, clean Russian); GO when an alpha passes on
    ``angry`` or ``whisper``; the best passing alpha per emotion (strongest emotion, then the smaller alpha) and, for
    the sad sanity scenes, the best alpha that passes identity + clean."""
    per_arm: dict[str, dict[str, Any]] = {}
    go_reasons: list[str] = []
    best: dict[str, Any] = {}
    for emotion in EMOTIONS:
        for alpha_s, s in summary[emotion].items():
            identity = {"cos_centroid_ge_45": w0g._ge(s.get("median_cos_centroid"), GATE_COS),
                        "cos_m7_ge_45": w0g._ge(s.get("median_cos_m7"), GATE_COS),
                        "continuity_ge_minus_05": w0g._ge(s.get("median_continuity_delta"), GATE_CONTINUITY)}
            emo = emotion_checks(s, emotion)
            cer = num(s.get("median_cer"))
            cer_limit = WHISPER_CER_WARN if emotion == "whisper" else GATE_CER
            clean_ = {"made_all": s["made"] == s["lines"],
                      "cer_ok": cer is not None and (cer <= cer_limit if emotion == "whisper" else cer < cer_limit),
                      "homograph_stress_0": s["homograph_made"] > 0 and s["homograph_stress_errors"] == 0,
                      "defects_0": not s["defect_takes"], "overflows_0": not s["overflow_takes"]}
            warnings = []
            if emotion == "whisper" and cer is not None and GATE_CER <= cer <= WHISPER_CER_WARN:
                warnings.append(f"whisper median CER {cer:.3f} >= {GATE_CER}: listen (not a fail up to "
                                f"{WHISPER_CER_WARN})")
            verdict = {"identity": identity, "emotion": emo, "clean": clean_,
                       "identity_pass": all(identity.values()), "emotion_pass": all(emo.values()),
                       "clean_pass": all(clean_.values()), "warnings": warnings}
            verdict["passes"] = verdict["identity_pass"] and verdict["emotion_pass"] and verdict["clean_pass"]
            per_arm.setdefault(emotion, {})[alpha_s] = verdict
            if verdict["passes"] and emotion in GO_EMOTIONS:
                go_reasons.append(f"{emotion} passes at alpha {alpha_s}")
        verdicts = per_arm[emotion]

        def pick(keys: list[str]) -> str | None:
            return max(keys, key=lambda a: (strength(summary[emotion][a], emotion), -float(a)), default=None)

        passing = pick([a for a, v in verdicts.items() if v["passes"]])
        clean_alpha = pick([a for a, v in verdicts.items() if v["identity_pass"] and v["clean_pass"]])
        best[emotion] = {"passing_alpha": passing, "clean_alpha": clean_alpha}
    return {"per_arm": per_arm, "go": bool(go_reasons), "go_reasons": go_reasons, "best": best}


def gate_rules() -> dict[str, Any]:
    return {"scope": "per emotion x alpha, medians over all 17 lines (the hero's calm_ru reference, s_hat steering)",
            "identity": f"median cos_centroid >= {GATE_COS}, median cos_m7 >= {GATE_COS}, median continuity_delta "
                        f"(cos_centroid - M7 cos_centroid) >= {GATE_CONTINUITY}",
            "emotion": {"angry": f"median arousal transfer >= {GATE_TRANSFER} (out - M7) / mean paired donor "
                                 f"arousal gap (emo - neutral, denominator > {MIN_TRANSFER_DEN}); paired delta, "
                                 "GigaAM shift and % positive lines reported",
                        "whisper": f"median voiced_ratio <= max({VOICED_ABS}, {VOICED_REL} x M7 median) and median "
                                   f"RMS dBFS <= M7 median + {WHISPER_RMS_TOL_DB} dB (no loud static), 0 defects",
                        "sad": "median arousal below the M7 median (sanity only)"},
            "clean": f"median CER < {GATE_CER} (whisper: <= {WHISPER_CER_WARN}, warning from {GATE_CER}), 0 stress "
                     "errors on the homograph line, 0 acoustic defects, 0 overflows past max(window_s, f5_duration) "
                     f"+ {w0cf.OVERFLOW_TOL_S} s, every take made",
            "go": "at least one alpha passes identity + emotion + clean on angry or whisper; otherwise NO-GO "
                  "(no blind pack)",
            "best_alpha": "among passing alphas the strongest emotion (angry: transfer, whisper: lowest voicing, "
                          "sad: lowest arousal), then the smaller alpha",
            "blind_half": ">= 60% of emotional scenes won over M7_calm, <= 15% lost, no regression on neutral "
                          "controls (from the listening, not here)"}


# --- report -----------------------------------------------------------------------------------------------------------
LINE_KEYS = w0g.LINE_KEYS + ("delta_gigaam_angry_vs_m7", "delta_gigaam_sad_vs_m7", "alpha", "emotion")


def build_report(pairs: Mapping[str, Any], extract: Mapping[str, Any], search: Mapping[str, Any],
                 sweep: Mapping[str, Any], score: Mapping[str, Any], pack: Mapping[str, Any] | None
                 ) -> dict[str, Any]:
    lines = {lk: {"hero": line["hero"], "scene": line["scene"], "line_emotion": line["line_emotion"],
                  "takes": {arm: ({k: e.get(k) for k in LINE_KEYS if k in e} if not e.get("error")
                                  else {"error": e.get("error")}) for arm, e in line["takes"].items()}}
             for lk, line in (score.get("lines") or {}).items()}
    trims = {t["key"]: {"trim_removed_s": t.get("trim_removed_s"),
                        "raw_rms_dbfs": (t.get("raw_level") or {}).get("rms_dbfs"),
                        "final_rms_dbfs": (t.get("final_level") or {}).get("rms_dbfs")}
             for t in sweep.get("takes") or [] if not t.get("error")}
    return {"schema": "m8_w0h_report/1", "plan": "docs/m8_emotions_wave0fg_plan.md#4", "paper": "arXiv:2508.03543",
            "heroes": {h: list(s) for h, s in HERO_SCENES.items()}, "emotions": list(EMOTIONS),
            "alphas": {e: list(a) for e, a in ALPHAS.items()}, "blocks": list(BLOCKS), "nfe": NFE,
            "pairs_summary": pairs.get("summary"), "pair_warnings": pairs.get("warnings"),
            "validation": {s: v.get("id") for s, v in (pairs.get("validation") or {}).items()},
            "extract": {k: extract.get(k) for k in ("tokens", "probe", "total_s", "vectors", "failed")}
            | {"load_s": (extract.get("info") or {}).get("load_s"),
               "max_vram_gb": (extract.get("info") or {}).get("max_vram_gb"),
               "depth": (extract.get("info") or {}).get("depth")},
            "search": {k: search.get(k) for k in ("tokens", "top_k", "temp", "alpha_search", "probe", "rules",
                                                  "baseline", "vectors", "ablation")}
            | {"selection": {e: {k: v for k, v in s.items()} for e, s in (search.get("selection") or {}).items()}},
            "trim": trims, "summary": score.get("summary"), "gate_rules": score.get("gate_rules"),
            "gate": score.get("gate"), "go": score.get("go"), "go_reasons": score.get("go_reasons"),
            "best": score.get("best"), "lines": lines, "pack": None if pack is None else dict(pack)}


def _f(value: Any, digits: int = 3) -> str:
    return w0a._fmt(value, digits)


def _pct(value: Any) -> str:
    number = num(value)
    return "—" if number is None else f"{100 * number:.0f}%"


def _variant_cells(row: Mapping[str, Any] | None) -> list[str]:
    if not row:
        return ["—"] * 5
    voices = row.get("voices") or {}
    return [_f(row.get("score")), "yes" if row.get("clean") else "no", _f(row.get("mean_cer")),
            ", ".join(f"{s}: {_f(v.get('arousal'))}" for s, v in voices.items()),
            ", ".join(f"{s}: {_f(v.get('voiced_ratio'), 2)}" for s, v in voices.items())]


def render_markdown(report: Mapping[str, Any]) -> str:
    ex = report.get("extract") or {}
    out = ["# Milestone 8 Wave 0H: EmoSteer-TTS activation steering in ESpeech", "",
           f"Blocks {report.get('blocks')} of a {ex.get('depth')}-block DiT, {report.get('nfe')} ODE steps, "
           f"{ex.get('tokens')} reference-token positions; steering on the conditional branch's reference tokens "
           "only, slice norm preserved. Validation voices (held out): "
           + ", ".join(f"{s} `{v}`" for s, v in (report.get("validation") or {}).items()) + ".", ""]
    go = report.get("go")
    best = report.get("best") or {}
    out += ["## Verdict", "",
            f"**Objective gate: {'GO' if go else 'NO-GO'}**"
            + (f" ({'; '.join(report.get('go_reasons') or [])})." if go else
               " (no alpha passes identity + emotion + clean Russian on angry or whisper; no blind pack)."), "",
            "Best alpha per emotion: " + ", ".join(f"{e}: passing {b.get('passing_alpha') or '—'}, clean "
                                                   f"{b.get('clean_alpha') or '—'}" for e, b in best.items()) + ".",
            "", "## Gate rules (pre-registered, 0G's)", ""]
    out += [f"- {k}: {v}" for k, v in (report.get("gate_rules") or {}).items()] + [""]
    out += ["## Emotion x alpha sweep", ""]
    rows = []
    for emotion, alphas in (report.get("summary") or {}).items():
        for alpha_s, s in alphas.items():
            verdict = ((report.get("gate") or {}).get(emotion) or {}).get(alpha_s) or {}
            rows.append([emotion, alpha_s, f"{s['made']}/{s['lines']}", _f(s.get("median_cos_centroid")),
                         _f(s.get("median_cos_m7")), _f(s.get("median_continuity_delta")),
                         f"{_f(s.get('median_arousal'))} ({_f(s.get('m7_median_arousal'))})",
                         _f(s.get("median_delta_arousal_vs_m7")), _pct(s.get("median_arousal_transfer")),
                         _pct(s.get("positive_arousal_share")),
                         f"{_f(s.get('median_delta_gigaam_vs_m7'))} ({s.get('gigaam_class') or '—'})",
                         f"{_f(s.get('median_voiced_ratio'), 2)} ({_f(s.get('m7_median_voiced_ratio'), 2)})",
                         f"{_f(s.get('median_rms_dbfs'), 1)} ({_f(s.get('m7_median_rms_dbfs'), 1)})",
                         f"{_f(s.get('median_lufs'), 1)} ({_f(s.get('m7_median_lufs'), 1)})",
                         _f(s.get("median_f0_shift_st_vs_m7"), 2), _f(s.get("median_cer")),
                         str(s.get("homograph_stress_errors")), str(len(s.get("defect_takes") or {})),
                         str(len(s.get("overflow_takes") or [])),
                         "/".join("P" if verdict.get(k) else "F" for k in ("identity_pass", "emotion_pass",
                                                                          "clean_pass")),
                         "**PASS**" if verdict.get("passes") else "FAIL"])
    out += w0b._table(["emotion", "alpha", "made", "cos hero", "cos M7", "continuity", "arousal (M7)", "Δ arousal",
                       "transfer", "% Δ>0", "Δ GigaAM", "voiced (M7)", "RMS dBFS (M7)", "LUFS (M7)", "F0 st",
                       "CER", "homograph stress✗", "defects", "overflows", "id/emo/clean", "gate"], rows)
    failed = []
    for emotion, alphas in (report.get("gate") or {}).items():
        for alpha_s, v in alphas.items():
            bad = [k for part in ("identity", "emotion", "clean") for k, ok in v[part].items() if not ok]
            failed.append([emotion, alpha_s, ", ".join(bad) or "—", "; ".join(v.get("warnings") or []) or "—"])
    out += w0b._table(["emotion", "alpha", "failed checks", "warnings"], failed)
    out += ["Transfer = `(out - M7) / mean paired donor gap (arousal emo - arousal neutral)`.", "",
            "## Paired donors", ""]
    out += w0b._table(["emotion", "pairs", "by source", "by sex", "arousal emo / neu", "Δ arousal", "Δ GigaAM",
                       "voiced emo / neu", "RMS emo / neu"],
                      [[e, str(s.get("n_pairs")), json.dumps(s.get("by_source"), ensure_ascii=False),
                        json.dumps(s.get("by_sex"), ensure_ascii=False),
                        f"{_f(s.get('mean_arousal_emo'))} / {_f(s.get('mean_arousal_neu'))}",
                        _f(s.get("mean_delta_arousal")),
                        _f(s.get(f"mean_delta_gigaam_{EMO_CLASS[e]}")) if EMO_CLASS[e] else "—",
                        f"{_f(s.get('mean_voiced_emo'), 2)} / {_f(s.get('mean_voiced_neu'), 2)}",
                        f"{_f(s.get('mean_rms_emo'), 1)} / {_f(s.get('mean_rms_neu'), 1)}"]
                       for e, s in (report.get("pairs_summary") or {}).items()])
    if report.get("pair_warnings"):
        out += ["Pair warnings: " + "; ".join(report["pair_warnings"]), ""]
    vectors = ex.get("vectors") or {}
    out += [f"Extract: {ex.get('total_s')} s, model load {ex.get('load_s')} s, max VRAM {ex.get('max_vram_gb')} GB; "
            f"failed pairs: {', '.join(ex.get('failed') or []) or 'none'}.", ""]
    out += w0b._table(["emotion", "pairs", "|v_mean| per block", "|u token| per block"],
                      [[e, str(v.get("n_pairs")), str(v.get("v_mean_norm_by_block")),
                        str(v.get("u_token_norm_by_block"))] for e, v in vectors.items()])
    search = report.get("search") or {}
    out += ["## Emotional Token Searching", "",
            f"Probe `{(search.get('probe') or {}).get('text')}`, alpha {search.get('alpha_search')}, top-k "
            f"{search.get('top_k')} of {search.get('tokens')}, softmax temperature {search.get('temp')}.", ""]
    out += [f"- {k}: {v}" for k, v in (search.get("rules") or {}).items()] + [""]
    out += w0b._table(["emotion", "clean / scored", "pool", "top-k tokens", "max weight", "cos(s_hat, v_mean)",
                       "warnings"],
                      [[e, f"{s.get('n_clean')} / {s.get('n_scored')}", str(s.get("pool_rule")),
                        ", ".join(str(i) for i in s.get("top_k_indices") or []),
                        _f(max(s.get("weights") or [0.0]), 3),
                        _f(((search.get("vectors") or {}).get(e) or {}).get("cos_s_hat_v_mean")),
                        "; ".join(s.get("warnings") or []) or "—"]
                       for e, s in (search.get("selection") or {}).items()])
    out += ["Ablation on the validation voices (same probe, seed, alpha):", ""]
    abl_rows = []
    for e, a in (search.get("ablation") or {}).items():
        for name in ("s_hat", "v_mean", "best_token"):
            row = a.get(name)
            label = name if name != "best_token" or not row else f"token {row.get('token')}"
            abl_rows.append([e, label, *_variant_cells(row)])
    out += w0b._table(["emotion", "vector", "score", "clean", "mean CER", "arousal", "voiced"], abl_rows)
    out += ["## Per hero (median over the hero's lines)", ""]
    hero_rows = []
    for emotion, alphas in (report.get("summary") or {}).items():
        for alpha_s, s in alphas.items():
            for hero, h in (s.get("by_hero") or {}).items():
                hero_rows.append([emotion, alpha_s, hero, str(h.get("made")), _f(h.get("median_cos_centroid")),
                                  _f(h.get("median_cos_m7")), _f(h.get("median_delta_arousal_vs_m7")),
                                  _pct(h.get("median_arousal_transfer")), _f(h.get("median_voiced_ratio"), 2),
                                  _f(h.get("median_rms_dbfs"), 1), _f(h.get("median_cer"))])
    out += w0b._table(["emotion", "alpha", "hero", "made", "cos hero", "cos M7", "Δ arousal", "transfer", "voiced",
                       "RMS dBFS", "CER"], hero_rows)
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
        out += w0b._table(["group", "scene", "emotion", "steering", "arms"],
                          [[g, v["scene"], v["emotion"], f"{v.get('steer_emotion')} a{v.get('alpha')}",
                            ", ".join(v["arms"])] for g, v in pack["groups"].items()])
        if pack.get("skipped"):
            out += ["Skipped: " + ", ".join(f"{k} ({v})" for k, v in pack["skipped"].items()), ""]
    return "\n".join(out) + "\n"


def write_report(out_dir: Path, pairs: Mapping[str, Any], extract: Mapping[str, Any], search: Mapping[str, Any],
                 sweep: Mapping[str, Any], score: Mapping[str, Any], pack: Mapping[str, Any] | None) -> dict[str, Any]:
    report = build_report(pairs, extract, search, sweep, score, pack)
    save_json(out_dir / "report_0h.json", report)
    write_text_atomic(out_dir / "report_0h.md", render_markdown(report))
    return load_json(out_dir / "report_0h.json")


# --- stage 6: blind pack (only after a GO) ----------------------------------------------------------------------------
def extra_leaks(pack_dir: Path, public_texts: Iterable[str]) -> list[str]:
    """``w0d.find_leaks`` plus the 0H words (``EXTRA_LEAK_WORDS``) in ``blind_pack.json`` and file names."""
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


def pack_plan(score: Mapping[str, Any]) -> tuple[dict[str, tuple[str, str] | None], dict[str, str]]:
    """Per pack group the steering ``(emotion, alpha)`` shown as ``0H_steer`` (None: group skipped) and why."""
    best = score.get("best") or {}
    passing = {e: (best.get(e) or {}).get("passing_alpha") for e in EMOTIONS}
    plan: dict[str, tuple[str, str] | None] = {}
    why: dict[str, str] = {}
    for group in ("angry", "whisper"):
        plan[group] = (group, passing[group]) if passing[group] else None
        if not passing[group]:
            why[group] = f"{group} did not pass the objective gate"
    sad = passing["sad"] or (best.get("sad") or {}).get("clean_alpha")
    plan["sad"] = ("sad", sad) if sad else None
    if not sad:
        why["sad"] = "no sad alpha passes identity + clean"
    neutral = next((e for e in GO_EMOTIONS if passing[e]), None)
    plan["neutral"] = (neutral, passing[neutral]) if neutral else None
    if not neutral:
        why["neutral"] = "no passing angry / whisper alpha"
    return plan, why


def w0f_f1(w0f_dir: Path, sid: str) -> Path | None:
    """The ``0F-1`` take of a whisper scene (0F's ear winner)."""
    path = w0f_dir / "score.json"
    if not path.is_file():
        return None
    entry = (((load_json(path).get("scenes") or {}).get(sid) or {}).get("arms") or {}).get(F1_ARM) or {}
    src = entry.get("source_wav")
    return Path(src) if not entry.get("error") and src and Path(src).is_file() else None


def stage_pack(out_dir: Path, selection: Mapping[str, Any], prep: Mapping[str, Any],
               characters: Mapping[str, Mapping[str, Any]], w0d_dir: Path, w0f_dir: Path, score: Mapping[str, Any],
               seed: int = 42, force: bool = False, finisher: Callable[..., Any] | None = None,
               video_cutter: Callable[[Path, float, float, Path], None] = w0d.cut_video) -> dict[str, Any]:
    """Stage 6: ``pack.json``; ``blind_pack/`` only on GO. Built as 0D / 0G build theirs (same window, the voice at
    -18 LUFS over the original ducked 12 dB, the scene at -16 LUFS, 0D ``orig.wav`` / ``scene.mp4`` reused); leaks
    and duplicates checked."""
    from ui.blind_listen import ManifestGroup, ManifestVariant, check_duplicates, write_pack_manifest

    pack_dir, src_dir, path = out_dir / "blind_pack", out_dir / "pack_src", out_dir / "pack.json"
    if not score.get("go"):
        reason = "objective gate FAILED (no alpha passes on angry or whisper); skipping blind_pack per plan"
        log.warning("pack: %s", reason)
        save_json(path, {"built": False, "reason": reason})
        return load_json(path)
    if path.is_file() and (pack_dir / "blind_pack.json").is_file() and not force:
        log.info("pack: %s exists, kept", pack_dir)
        return load_json(path)
    if pack_dir.exists():
        backup = out_dir / f"blind_pack_backup_{time.strftime('%Y%m%d_%H%M%S')}"
        pack_dir.rename(backup)
        log.warning("pack: existing blind_pack preserved in %s", backup)
    plan, why = pack_plan(score)
    by_id = {s["id"]: s for s in selection["scenes"]}
    group_of = {sid: g for g, sids in PACK_SCENES.items() for sid in sids if plan.get(g)}
    skipped: dict[str, str] = {sid: why.get(g, "skipped") for g, sids in PACK_SCENES.items() for sid in sids
                               if not plan.get(g)}
    groups: list[Any] = []
    group_map: dict[str, Any] = {}
    public: set[str] = set()
    for scene in w0d.mixed_order([by_id[sid] for sid in group_of], seed):
        sid = scene["id"]
        group = group_of[sid]
        steer_emotion, alpha_s = plan[group]  # type: ignore[misc]
        takes = score["lines"][sid]["takes"]
        voices: dict[str, Path] = {}
        infos: dict[str, Mapping[str, Any]] = {}
        for arm, take_key in ((M7_ARM, M7_ARM), (STEER_ARM, arm_key(steer_emotion, float(alpha_s)))):
            entry = takes.get(take_key) or {}
            if not entry.get("error") and entry.get("source_wav") and Path(entry["source_wav"]).is_file():
                voices[arm], infos[arm] = Path(entry["source_wav"]), entry
        if group == "whisper":
            f1 = w0f_f1(w0f_dir, sid)
            if f1 is not None:
                voices[F1_ARM], infos[F1_ARM] = f1, {}
        if STEER_ARM not in voices or len(voices) < 2:
            skipped[sid] = f"only {list(voices)} usable"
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
        group_map[group_id] = {"scene": sid, "emotion": scene["emotion"], "group": group,
                               "steer_emotion": steer_emotion, "alpha": alpha_s, "show": scene["show"],
                               "character": scene["character_id"], "arms": list(voices),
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
    report = {"built": True, "pack_dir": str(pack_dir), "seed": seed, "groups": group_map, "skipped": skipped,
              "plan": {g: (list(p) if p else None) for g, p in plan.items()}, "duplicates_ok": True, "leaks": [],
              "viewer": f"subs_env/bin/python -m ui.blind_listen {rel}"}
    save_json(path, report)
    return load_json(path)


# --- dry run and CLI --------------------------------------------------------------------------------------------------
def dry_run(selection_path: Path, out_dir: Path, donors_dir: Path, w0d_dir: Path, w0f_dir: Path, w0g_dir: Path,
            tokens: int = DEFAULT_TOKENS, top_k: int = DEFAULT_TOP_K) -> list[str]:
    """What a run would do, from the files only (no model, no download, nothing written); problems start with
    ``MISSING``."""
    lines = [f"out dir: {out_dir} ({'exists' if out_dir.exists() else 'will be created'})"]

    def check(name: str, path: Path, missing: str = "MISSING") -> bool:
        lines.append(f"{'ok' if path.exists() else missing}: {name} ({path})")
        return path.exists()

    check("f5_env python", REPO_ROOT / "f5_env" / "bin" / "python")
    check("steering worker", WORKER_FILE)
    if not 1 <= top_k <= tokens:
        lines.append(f"MISSING: --top-k {top_k} must be within 1..--tokens {tokens}")
    if check("local donor manifest", MANIFEST):
        rows = manifest_pairs(load_json(MANIFEST), exclude=VALIDATION.values())
        local = pick_local(rows)
        for sex in SEXES:
            mine = [p for p in local if p["sex"] == sex]
            lines.append(f"{'ok' if len(mine) == LOCAL_PAIRS_PER_SEX else 'note'}: local angry pairs {sex}: "
                         f"{len(mine)} (gaps {', '.join(_f(p['manifest_gap'], 3) for p in mine)})")
        try:
            val = pick_validation(rows, [p["id"] for p in local])
            for sex, v in val.items():
                lines.append(f"ok: validation {sex}: {v['id']}{' (fallback)' if v['fallback'] else ''}")
        except RuntimeError as exc:
            lines.append(f"MISSING: {exc}")
    if check("dataset metadata.csv", donors_dir / "metadata.csv", "note (will be downloaded)"):
        meta_rows = w0f.read_metadata(donors_dir / "metadata.csv")
        for sex in SEXES:
            for label in (NEUTRAL_LABEL, *EMOTIONS):
                cands = dialogs_rows(meta_rows, sex, label)
                here = sum((donors_dir / str(c["audio_path"])).is_file() for c in cands)
                want = NEUTRAL_PER_SEX if label == NEUTRAL_LABEL else DIALOGS_PER_SEX[label]
                lines.append(f"{'ok' if len(cands) >= want else 'MISSING'}: Dialogs {sex}/{label}: {len(cands)} "
                             f"candidates (cap {DIALOGS_CAP[label]}, need {want}), {here} already downloaded")
    for sex in SEXES:
        n = len(w0g_whispers(w0g_dir, sex))
        lines.append(f"{'ok' if n >= DIALOGS_PER_SEX['whisper'] else 'note'}: 0G whisper donors {sex}: {n} "
                     "(else picked again)")
    for name in ("prepare", "calm"):
        check(f"0D {name}.json", w0d_dir / f"{name}.json")
    check("0G espeech.json (homograph M7_calm takes)", w0g_dir / "espeech.json", "note (made in sweep)")
    check("0F score.json (0F-1 on whisper scenes)", w0f_dir / "score.json", "note (no 0F-1 arm)")
    if not selection_path.is_file():
        return [*lines, f"MISSING: selection {selection_path}"]
    if not all((w0d_dir / f"{n}.json").is_file() for n in ("prepare", "calm")):
        return lines
    try:
        selection = w0d.validate_selection(load_json(selection_path))
        prep, calm = load_json(w0d_dir / "prepare.json"), load_json(w0d_dir / "calm.json")
        characters = w0d.build_characters(selection, prep, calm)
        lines_ = w0g.hero_lines(prep, selection)
        job = base_job(characters, "cuda")
        lines.append(f"ok: steering job model {job['model']}, nfe {job['nfe']}, prefix {job['prefix']!r}, slack "
                     f"{job['slack_s']} s, blocks {job['blocks']}")
    except (w0d.SelectionError, SystemExit, KeyError, RuntimeError) as exc:
        return [*lines, f"MISSING: {exc}"]
    for hero in HERO_SCENES:
        character = characters.get(hero)
        if character is None:
            lines.append(f"MISSING: hero {hero} in the selection")
            continue
        check(f"{hero} calm_ru_wav (reference of every take)", Path(character["calm_ru_wav"]))
    have_m7 = w0g_m7(w0g_dir)
    new_m7 = 0
    for line in lines_:
        if line["scene"]:
            check(f"{line['line_key']} M7_calm", w0f.m7_wav(w0d_dir, line["scene"]))
        elif line["line_key"] in have_m7:
            lines.append(f"ok: {line['line_key']} M7_calm from 0G")
        else:
            new_m7 += 1
            lines.append(f"note: {line['line_key']} M7_calm made in sweep")
    for group, sids in PACK_SCENES.items():
        for sid in sids:
            check(f"pack {group} {sid} 0D scene.mp4", w0d_dir / "pack_src" / sid / "scene.mp4",
                  "note (re-cut or no video)")
    n_lines = len(lines_)
    sweep_takes = n_lines * sum(len(a) for a in ALPHAS.values())
    search_takes = 2 * (1 + len(EMOTIONS) * (tokens + 1))
    lines.append(f"probes: extract {probe(PROBE_EXTRACT)}, search {probe(PROBE_SEARCH)}")
    lines.append(f"plan: pairs (angry {2 * LOCAL_PAIRS_PER_SEX} local + {2 * DIALOGS_PER_SEX['angry']} Dialogs, sad "
                 f"{2 * DIALOGS_PER_SEX['sad']}, whisper {2 * DIALOGS_PER_SEX['whisper']}; "
                 f"{2 * NEUTRAL_PER_SEX} Dialogs neutral); extract (one worker run, 2 probes per pair, "
                 f"{len(BLOCKS)} x {NFE} x {tokens} x {DIM} per emotion); search ({search_takes} takes + "
                 f"{2 * len(EMOTIONS)} s_hat ablation, two worker runs, top-k {top_k}); sweep ({sweep_takes} takes"
                 f" + {new_m7} new M7_calm, one worker run); score ({n_lines * (1 + len(all_arms()))} takes, one "
                 f"scorer); blind pack of up to {sum(len(s) for s in PACK_SCENES.values())} groups only on GO")
    for name in ("pairs.json", "extract.json", "search.json", "sweep.json", "score.json", "report_0h.json",
                 "pack.json"):
        lines.append(f"stage file {name}: {'exists (kept unless --force)' if (out_dir / name).is_file() else 'to do'}")
    return lines


def run(out_dir: Path, selection: Mapping[str, Any], *, scorer: Any, donors_dir: Path, w0d_dir: Path, w0f_dir: Path,
        w0g_dir: Path, tokens: int = DEFAULT_TOKENS, top_k: int = DEFAULT_TOP_K, device: str = "cuda",
        seed: int = 42, stop_after: str | None = None, force: bool = False) -> dict[str, Any]:
    """Every stage in order (each kept when its file is there). Returns the stage results reached."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prep, calm = load_json(w0d_dir / "prepare.json"), load_json(w0d_dir / "calm.json")
    characters = w0d.build_characters(selection, prep, calm)
    lines = w0g.hero_lines(prep, selection)
    done: dict[str, Any] = {}
    try:
        done["pairs"] = stage_pairs(out_dir, donors_dir, w0g_dir, scorer, force)
        if stop_after == "pairs":
            return done
        done["extract"] = stage_extract(out_dir, done["pairs"], characters, scorer, tokens, device, force)
        if stop_after == "extract":
            return done
        done["search"] = stage_search(out_dir, done["pairs"], characters, scorer, tokens, top_k, device, force)
        if stop_after == "search":
            return done
        done["sweep"] = stage_sweep(out_dir, lines, characters, w0g_dir, scorer, device, force,
                                    tokens=tokens, top_k=top_k)
        if stop_after == "sweep":
            return done
        done["score"] = stage_score(out_dir, lines, characters, w0d_dir, w0g_dir, done["sweep"], done["pairs"],
                                    scorer, force, tokens=tokens, top_k=top_k)
    finally:
        scorer.close()
    old_pack = load_json(out_dir / "pack.json") if (out_dir / "pack.json").is_file() and not force else None
    done["report"] = write_report(out_dir, done["pairs"], done["extract"], done["search"], done["sweep"],
                                  done["score"], old_pack)  # the gate is written down before the pack
    if stop_after == "score":
        return done
    done["pack"] = stage_pack(out_dir, selection, prep, characters, w0d_dir, w0f_dir, done["score"], seed, force)
    done["report"] = write_report(out_dir, done["pairs"], done["extract"], done["search"], done["sweep"],
                                  done["score"], done["pack"])
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selection", type=Path, default=w0g.DEFAULT_SELECTION, help="0D scene selection")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--donors-dir", type=Path, default=w0g.DEFAULT_DONORS_DIR,
                        help="where the Dialogs metadata and clips are (downloaded) - data only")
    parser.add_argument("--w0d-dir", type=Path, default=w0g.W0D_DIR, help="the Wave 0D results (read only)")
    parser.add_argument("--w0f-dir", type=Path, default=w0g.W0F_DIR, help="the Wave 0F results (read only)")
    parser.add_argument("--w0g-dir", type=Path, default=W0G_DIR, help="the Wave 0G results (read only)")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="tokens kept by the token search")
    parser.add_argument("--tokens", type=int, default=DEFAULT_TOKENS,
                        help="reference-token positions the activations are resampled to")
    parser.add_argument("--device", default="cuda", help="device of the scorer and ESpeech")
    parser.add_argument("--seed", type=int, default=42, help="order and letters of the blind pack")
    parser.add_argument("--stop-after", choices=STAGES, help="stop after this stage")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs and print the plan, write nothing")
    parser.add_argument("--force", action="store_true", help="redo the stages whose results exist")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out_dir, selection_path = args.out_dir.expanduser().resolve(), args.selection.expanduser().resolve()
    donors_dir = args.donors_dir.expanduser().resolve()
    w0d_dir, w0f_dir = args.w0d_dir.expanduser().resolve(), args.w0f_dir.expanduser().resolve()
    w0g_dir = args.w0g_dir.expanduser().resolve()
    if out_dir in (w0d_dir, w0f_dir, w0g_dir, donors_dir):
        parser.error(f"--out-dir ({out_dir}) must not overlap input directories")
    if args.dry_run:
        lines = dry_run(selection_path, out_dir, donors_dir, w0d_dir, w0f_dir, w0g_dir, args.tokens, args.top_k)
        print("\n".join(lines))
        return 1 if any(line.startswith("MISSING") for line in lines) else 0
    if not 1 <= args.top_k <= args.tokens:
        parser.error("--top-k must be within 1..--tokens")
    selection = w0d.load_selection(selection_path)
    done = run(out_dir, selection, scorer=w0ci.Scorer0C(args.device), donors_dir=donors_dir, w0d_dir=w0d_dir,
               w0f_dir=w0f_dir, w0g_dir=w0g_dir, tokens=args.tokens, top_k=args.top_k, device=args.device,
               seed=args.seed, stop_after=args.stop_after, force=args.force)
    if "report" in done:
        log.info("report: %s", out_dir / "report_0h.md")
    if "pack" in done:
        log.info("pack: %s", done["pack"].get("viewer") or done["pack"].get("reason"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
