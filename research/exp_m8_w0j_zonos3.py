"""Milestone 8, Wave 0J: ZONOS3-Mini as a director (hero-voiced acted references), direct Russian performer and
reverse-dubbing surgeon (a steered speech edit of the climax inside the production take).

    subs_env/bin/python -m research.exp_m8_w0j_zonos3
        [--selection output/exp_m8_w0/w0d_blind/scenes_selection.json]
        [--out-dir output/exp_m8_w0/w0j_zonos3]
        [--w0d-dir output/exp_m8_w0/w0d_blind] [--w0g-dir output/exp_m8_w0/w0g_ref_factory]
        [--zonos3-repo ~/subs_voiceover_shared/tmp_zonos3/repo]
        [--zonos3-python ~/subs_voiceover_shared/tmp_zonos3/repo/.venv/bin/python]
        [--device cuda] [--seed 42] [--stop-after refs|espeech|direct|patch|score|pack] [--dry-run] [--force]

ZONOS3-Mini runs in its own venv through ``research/w0j_zonos3_worker.py`` (``-I``, no ``PYTHONPATH``, weights in
``<zonos3 root>/hf_cache``; one model load per stage). Its emotion controls are hidden-space directions of the studio
steering bundle (``emotions.*``, ``mood.*``, ``delivery.*``, ``expressive.*``: ``attnres_source``, source 19), so
they steer a take cloned from the hero's raw calm Russian clip. ESpeech runs in ``f5_env`` (``voiceover.f5_worker``,
production settings). Scoring runs here with one ``Scorer0C`` that is closed before every worker run.

Twelve lines: the 8 video-synced pack scenes of Wave 0I and the homograph line of each of the 4 heroes.

Stages (each kept when its file is there; ``--force`` redoes them):

1. ``refs.json``: per hero ZONOS3-Mini says one theatrical Russian script in the hero's voice (from ``calm_ru_wav``)
   with 5 control styles (``neu`` / ``angry_m`` / ``angry_s`` / ``sad`` x seeds 1001, 1002; ``whisper`` 1001 only,
   diagnostic); every clip scored (CER, cosine to the hero, arousal, GigaAM-Emo, voicing, defects) and finished as a
   24 kHz ESpeech reference; per hero the ``neu``, ``angry`` and ``sad`` references picked by ``REF_RULES``.
2. ``espeech.json``: ESpeech (seed 1001, ``+`` stress marks, the line's fixed duration, 1 attempt, no rescue) on the
   12 lines with the hero's ZONOS3 ``neu`` reference (``Z3_ESpeech_neu``: the matched cascade control) and with the
   emotion reference of the line (``Z3_ESpeech_emo``: angry on angry / excited / homograph, sad on sad, neu on
   neutral).
3. ``direct.json``: ZONOS3-Mini says each line itself (seed 1001, ``+`` marks stripped, ``calm_ru_wav`` clone, controls
   ``angry_m`` on angry / excited, ``sad`` on sad, none on neutral / homograph), production trim, and a tempo fit
   (``ffmpeg atempo``) when the take overruns its window by more than 0.3 s and needs at most x1.25.
4. ``patch.json``: on the 5 high-drama scenes a 0.65-0.90 s climax span of ``M7_calm`` (loudest 0.75 s of speech,
   edges snapped to local RMS minima within 80 ms) is regenerated with the speech-edit LoRA: ``Z3_patch`` with the
   ``angry_m`` controls on the fill frames, ``Z3_patch_ctrl`` with none (same span, same seed); only the edited
   stretch is transplanted into the original take (25 ms crossfades).
5. ``score.json`` + ``report_0j.{json,md}``: ``M7_calm``, both cascades, ``Z3_direct``, both patches scored once more
   with one scorer (``w0f.score_take``: no second trim); the report separates factory quality, cascade retention,
   direct Russian quality and the surgical patch.
6. ``pack.json`` + ``blind_pack/`` (an older pack is renamed, never overwritten): 8 video-synced scenes, ``M7_calm``
   + the non-broken Wave 0J arms among ``Z3_ESpeech_emo``, ``Z3_direct``, ``Z3_patch``. Viewer:
   ``subs_env/bin/python -m ui.blind_listen output/exp_m8_w0/w0j_zonos3/blind_pack``.

``--dry-run`` only reads the inputs and prints the plan: no model is loaded, nothing is written.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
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
from research import exp_m8_w0g_ref_factory as w0g
from research import exp_m8_w0h_steer as w0h
from stt.runner import REPO_ROOT, WorkerSpec, load_json, run_worker
from utils.atomic_io import write_text_atomic

log = logging.getLogger("research.exp_m8_w0j_zonos3")

STAGES: tuple[str, ...] = ("refs", "espeech", "direct", "patch", "score", "pack")
DEFAULT_OUT = REPO_ROOT / "output" / "exp_m8_w0" / "w0j_zonos3"
W0G_DIR = REPO_ROOT / "output" / "exp_m8_w0" / "w0g_ref_factory"
ZONOS3_ROOT = w0g.SHARED / "tmp_zonos3"
DEFAULT_ZONOS3_REPO = ZONOS3_ROOT / "repo"
DEFAULT_ZONOS3_PYTHON = DEFAULT_ZONOS3_REPO / ".venv" / "bin" / "python"
WORKER = WorkerSpec("zonos3_venv", "research.w0j_zonos3_worker", "0J ZONOS3 worker", isolated=True)
WORKER_FILE = REPO_ROOT / "research" / "w0j_zonos3_worker.py"
Z3_MODEL = "hf://Zyphra/ZONOS3-Mini/lm/zonos3_mini"
BUNDLE_REL = "assets/steering/studio_bundle_mect60k_x10.json"
UPSTREAM_FILES: tuple[str, ...] = (
    "model/src/zonos3/reference/__main__.py", "model/src/zonos3/reference/synth.py",
    "model/src/zonos3/reference/edit.py", "model/src/zonos3/tts/edit.py", "model/src/zonos3/tts/steering.py",
    "model/src/zonos3/tts/edit_runtime.py", "model/src/zonos3/registries/languages.json", BUNDLE_REL)

HERO_SCENES = w0g.HERO_SCENES
HOMOGRAPH_ID = w0g.HOMOGRAPH_ID
SEED = w0g.ESPEECH_SEED  # 1001
M7_ARM = w0g.M7_ARM  # "M7_calm"

# --- stage 1: the reference factory ---
REF_SCRIPT_PLAIN = "Я же просил... Не трогай! Положи обратно, сейчас же!"
REF_SCRIPT_STRESSED = "Я же прос+ил... Не тр+огай! Полож+и обр+атно, сейч+ас же!"
REF_SEEDS: tuple[int, ...] = (1001, 1002)
STYLES: dict[str, dict[str, float]] = {
    "neu": {},
    "angry_m": {"emotions.angry": 2.0, "mood.arousal": 1.5, "expressive.expressive": 1.5},
    "angry_s": {"emotions.angry": 3.0, "mood.arousal": 2.5, "delivery.loud": 1.5},
    "sad": {"emotions.sad": 2.5, "mood.arousal": -1.5},
    "whisper": {"delivery.whisper": 2.5},
}
STYLE_SEEDS: dict[str, tuple[int, ...]] = {"neu": REF_SEEDS, "angry_m": REF_SEEDS, "angry_s": REF_SEEDS,
                                           "sad": REF_SEEDS, "whisper": (1001,)}
REF_MAX_CER = 0.20
REF_MIN_COS = 0.40
REF_MAX_S = 12.0  # a longer clip ran on (a hallucinated tail): a defect
REF_RULES: dict[str, str] = {
    "usable": (f"no error, no acoustic defect, CER <= {REF_MAX_CER}, cos_hero >= {REF_MIN_COS}, "
               f"seconds <= {REF_MAX_S}"),
    "neu": "of the neu clips: usable first, then the lowest CER, then the highest cos_hero, then the key",
    "angry": ("of the angry_m / angry_s clips (2 seeds each): usable first, then the highest arousal_gap + "
              "giga_angry_gap (both against the hero's picked neu clip), then the key"),
    "sad": "of the sad clips: usable first, then the lowest arousal, then the lowest CER, then the key",
    "fallback": "with no usable clip the least bad one is kept (fewest defects, lowest CER) and a warning written",
}

# --- stage 2 / 3: lines and styles ---
LINE_REF: dict[str, str] = {"angry": "angry", "excited": "angry", "homograph": "angry", "sad": "sad",
                            "neutral": "neu"}
DIRECT_STYLE: dict[str, str] = {"angry": "angry_m", "excited": "angry_m", "sad": "sad", "neutral": "neu",
                                "homograph": "neu"}
CASCADE_NEU, CASCADE_EMO = "Z3_ESpeech_neu", "Z3_ESpeech_emo"
DIRECT_ARM = "Z3_direct"
FIT_SLACK_S = 0.3  # the production slack: a take this much over its window gets a tempo fit
FIT_MAX_RATIO = 1.25

# --- stage 4: the surgical patch ---
PATCH_ARM, PATCH_CTRL = "Z3_patch", "Z3_patch_ctrl"
PATCH_SCENES: tuple[str, ...] = ("g04_superman_perry_angry_c291", "g16_survivor_rick_angry_c784",
                                 "g08_tar_leslie_angry_c800", "g17_survivor_rick_excited_c869",
                                 "g10_tar_leslie_excited_c687")
PATCH_STYLE = "angry_m"
SPAN_WIN_S = 0.75
SPAN_MIN_S, SPAN_MAX_S = 0.65, 0.90
SPAN_SNAP_S = 0.08
SPAN_HEAD_S = 0.15  # the span starts at least this far from 0 (left context for the edit LoRA and crossfade)
SPAN_TAIL_S = 0.15  # the span ends at least this far from the take's end (context for the edit and the crossfade)
SPEECH_FLOOR_DB = 30.0  # speech frames: within this many dB of the loudest 10 ms frame

# --- stage 5 / 6 ---
ARMS: tuple[str, ...] = (M7_ARM, CASCADE_NEU, CASCADE_EMO, DIRECT_ARM, PATCH_ARM, PATCH_CTRL)
OVERFLOW_TOL_S = w0cf.OVERFLOW_TOL_S
MIN_TRANSFER_DEN = w0g.MIN_TRANSFER_DEN  # 0.05
PACK_SCENES: tuple[tuple[str, str], ...] = (
    ("g04_superman_perry_angry_c291", "angry"), ("g16_survivor_rick_angry_c784", "angry"),
    ("g08_tar_leslie_angry_c800", "angry"), ("g17_survivor_rick_excited_c869", "excited"),
    ("g10_tar_leslie_excited_c687", "excited"), ("g13_survivor_genevieve_sad_c15", "sad"),
    ("g11_tar_leslie_sad_c851", "sad"), ("g18_survivor_rick_neutral_c387", "neutral"))
PACK_CANDIDATES: tuple[str, ...] = (CASCADE_EMO, DIRECT_ARM, PATCH_ARM)
PACK_MAX_CER = 0.10
PACK_MAX_DEFECT_LINES = 1
PACK_MIN_COS = 0.25
ARM_DESCRIPTIONS: dict[str, str] = {
    M7_ARM: "production: calm Russian reference -> ESpeech",
    CASCADE_EMO: "ZONOS3-Mini acted reference in the hero's voice (emotion of the line) -> ESpeech",
    DIRECT_ARM: "ZONOS3-Mini says the Russian line itself (hero clone + emotion controls), tempo-fitted",
    PATCH_ARM: "production take with its climax re-performed by a steered ZONOS3-Mini speech edit",
}
EXTRA_LEAK_WORDS: tuple[str, ...] = ("0J", "ZONOS", "ZONOS3", "ZONOS3-Mini", "Z3", "Zyphra", "steer", "steered")
PACK_TITLE = w0g.PACK_TITLE
PACK_TAGS = w0g.PACK_TAGS
PACK_DESCRIPTION = w0g.PACK_DESCRIPTION
PACK_INFO_KEYS = w0g.PACK_INFO_KEYS

Runner = Callable[[Mapping[str, Any], Path], dict[str, Any]]


# --- small helpers ---------------------------------------------------------------------------------------------------
def save_json(path: Path, data: Any) -> None:
    w0b.save_json(path, data)  # finite numbers, UTF-8, ensure_ascii=False, atomic


num = w0b.num
med = w0b.median


def overlaps(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def plain(text: str) -> str:
    """A line for ZONOS3-Mini: the ``+`` stress marks dropped (``ё`` and punctuation kept)."""
    return re.sub(r"\s+", " ", text.replace("+", "")).strip()


def test_lines(prep: Mapping[str, Any], selection: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The 12 lines: the 8 pack scenes and the 4 homograph lines (0G's 17 lines filtered, in their order)."""
    keep = {sid for sid, _ in PACK_SCENES}
    return [line for line in w0g.hero_lines(prep, selection)
            if line["scene"] in keep or line["line_key"].endswith(f"__{HOMOGRAPH_ID}")]


class Zonos3Env:
    """Where ZONOS3-Mini lives: the pinned checkout, its venv interpreter and the HF cache beside them."""

    def __init__(self, repo: Path, python: Path) -> None:
        self.repo, self.python = repo, python
        self.root = repo.parent
        self.hf_cache = self.root / "hf_cache"

    def env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
        subs_bin = str(REPO_ROOT / "subs_env" / "bin")
        cur_path = env.get("PATH", "")
        env["PATH"] = f"{subs_bin}{os.pathsep}{cur_path}" if cur_path else subs_bin
        env["HF_HUB_CACHE"] = str(self.hf_cache)
        return env

    def base_job(self, device: str, load_edit_lora: bool = False) -> dict[str, Any]:
        return {"zonos3_repo": str(self.repo), "zonos3_root": str(self.root), "hf_cache": str(self.hf_cache),
                "device": device, "dtype": "bf16", "model": Z3_MODEL, "load_edit_lora": load_edit_lora}

    def runner(self) -> Runner:
        def run(job: Mapping[str, Any], work: Path) -> dict[str, Any]:
            """``<venv python> -I research/w0j_zonos3_worker.py job.json results.json`` (one model load)."""
            work.mkdir(parents=True, exist_ok=True)
            job_path, results = work / "job.json", work / "results.json"
            write_text_atomic(job_path, json.dumps(job, ensure_ascii=False, indent=1))
            if results.is_file():
                results.unlink()
            started = time.monotonic()
            run_worker(WORKER, [str(job_path), str(results)], work / "worker.log", python=self.python,
                       cwd=REPO_ROOT, env=self.env(), combine_output=True)
            log.info("ZONOS3 worker done in %.0f s (%s)", time.monotonic() - started, work.name)
            return dict(load_json(results))

        return run


JOB_TAG_KEYS = ("model", "dtype", "load_edit_lora", "zonos3_repo")
PATH_FIELDS = ("ref_wav", "source_wav")


def take_tag(item: Mapping[str, Any], job: Mapping[str, Any]) -> str:
    """What a cached take depends on: every input file's identity, the item fields and the worker file."""
    skip = {"out_wav", "full_edit_wav", "key"}
    data = {k: v for k, v in item.items() if k not in skip}
    files = {k: w0cf.ref_identity(str(item[k])) for k in PATH_FIELDS if item.get(k)}
    files["worker"] = w0cf.ref_identity(str(WORKER_FILE))
    return json.dumps({"item": data, "files": files, "job": {k: job.get(k) for k in JOB_TAG_KEYS}},
                      ensure_ascii=False, sort_keys=True)


def synth_batch(job: Mapping[str, Any], items: Sequence[Mapping[str, Any]], work: Path, force: bool,
                runner: Runner) -> dict[str, dict[str, Any]]:
    """The worker on the items whose WAV is missing or was made from other inputs; results of all."""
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


def worker_view(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if k not in ("key", "trace")}


# --- stage 1: refs ---------------------------------------------------------------------------------------------------
def ref_items(out_dir: Path, characters: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for hero in HERO_SCENES:
        for style, controls in STYLES.items():
            for seed in STYLE_SEEDS[style]:
                key = f"{hero}__{style}__s{seed}"
                items.append({"key": key, "mode": "generate", "hero": hero, "style": style, "seed": seed,
                              "text": REF_SCRIPT_PLAIN, "language": "ru", "controls": dict(controls),
                              "ref_wav": str(characters[hero]["calm_ru_wav"]),
                              "out_wav": str(out_dir / "refs" / "raw" / f"{key}.wav")})
    return items


def score_clip(wav: Path, text: str, character: Mapping[str, Any], calm_print: Any, scorer: Any) -> dict[str, Any]:
    """A ZONOS3 clip as a reference candidate: speech check, cosine to the hero, emotion (audeering + GigaAM-Emo),
    voicing, level and acoustic defects."""
    from voiceover.speech_check import check_audio

    audio, rate = w0b.read_span(wav, 0.0, 1e9)
    voice_print = scorer.voice_print(audio, rate)
    desc = w0b.describe(audio, rate, scorer, text)
    check = check_audio(scorer.recognizer, text, audio, rate)
    level = w0f.loudness(wav)
    flags = list(scorer.audio_flags(audio, rate))
    if (num(level.get("seconds")) or 0.0) > REF_MAX_S:
        flags.append("too_long")
    emo = desc.get("emo") or {}
    return {"cos_hero": w0b.cosine(voice_print, character["speaker_calm_centroid"]["vector"]),
            "cos_calm_ru": w0b.cosine(voice_print, calm_print), "arousal": num(desc.get("arousal")),
            "valence": num(desc.get("valence")), "dominance": num(desc.get("dominance")),
            "voiced_ratio": num(desc.get("voiced_ratio")), "f0_median_hz": num(desc.get("f0_median_hz")),
            "emo": emo, "giga_angry": num(emo.get("angry")), "giga_sad": num(emo.get("sad")),
            "rms_dbfs": level["rms_dbfs"], "lufs": level["lufs"], "seconds": level["seconds"],
            "cer": num(check.get("cer")), "heard": check.get("heard"), "check_flags": check.get("flags"),
            "audio_flags": flags}


def _n(value: Any, default: float) -> float:
    v = num(value)
    return default if v is None else v


def ref_usable(clip: Mapping[str, Any]) -> bool:
    cer, cos = num(clip.get("cer")), num(clip.get("cos_hero"))
    return (not clip.get("error") and not clip.get("audio_flags") and cer is not None and cer <= REF_MAX_CER
            and cos is not None and cos >= REF_MIN_COS)


def pick(clips: Sequence[Mapping[str, Any]], rank: Callable[[Mapping[str, Any]], tuple[Any, ...]]
         ) -> tuple[Mapping[str, Any] | None, str | None]:
    """The best clip by ``rank`` among the usable ones; else the least bad made one, with a warning."""
    made = [c for c in clips if not c.get("error")]
    if not made:
        return None, "no clip made"
    usable = [c for c in made if ref_usable(c)]
    if usable:
        return min(usable, key=rank), None
    best = min(made, key=lambda c: (len(c.get("audio_flags") or []), _n(c.get("cer"), 1.0), *rank(c)))
    return best, (f"no usable clip ({REF_RULES['usable']}); kept the least bad: CER {best.get('cer')}, cos "
                  f"{best.get('cos_hero')}, flags {best.get('audio_flags')}")


def pick_refs(clips: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """The neu, angry and sad picks of one hero (``REF_RULES``) with the angry candidates' gaps filled in."""
    picks: dict[str, Any] = {}
    warnings: list[str] = []
    by_style = {s: [c for c in clips if c["style"] == s] for s in STYLES}
    neu, warning = pick(by_style["neu"], lambda c: (_n(c.get("cer"), 1.0), -_n(c.get("cos_hero"), -1.0), c["key"]))
    picks["neu"] = neu
    if warning:
        warnings.append(f"neu: {warning}")
    base_ar = num((neu or {}).get("arousal"))
    base_angry = num((neu or {}).get("giga_angry"))
    angry_clips = by_style["angry_m"] + by_style["angry_s"]
    for clip in angry_clips:
        gap = None if base_ar is None or num(clip.get("arousal")) is None else clip["arousal"] - base_ar
        giga = None if base_angry is None or num(clip.get("giga_angry")) is None else clip["giga_angry"] - base_angry
        clip["arousal_gap"] = None if gap is None else round(gap, 4)
        clip["giga_angry_gap"] = None if giga is None else round(giga, 4)
        clip["angry_score"] = None if gap is None or giga is None else round(gap + giga, 4)
    picks["angry"], warning = pick(angry_clips, lambda c: (-_n(c.get("angry_score"), -9.0), c["key"]))
    if warning:
        warnings.append(f"angry: {warning}")
    picks["sad"], warning = pick(by_style["sad"], lambda c: (_n(c.get("arousal"), 9.0), _n(c.get("cer"), 1.0),
                                                             c["key"]))
    if warning:
        warnings.append(f"sad: {warning}")
    return picks, warnings


REF_KEYS = ("key", "style", "seed", "controls", "cos_hero", "cos_calm_ru", "arousal", "valence", "voiced_ratio",
            "f0_median_hz", "giga_angry", "giga_sad", "emo", "rms_dbfs", "lufs", "seconds", "cer", "heard",
            "audio_flags", "arousal_gap", "giga_angry_gap", "angry_score")


def stage_refs(out_dir: Path, characters: Mapping[str, Mapping[str, Any]], z3: Zonos3Env, scorer: Any,
               device: str = "cuda", force: bool = False, runner: Runner | None = None) -> dict[str, Any]:
    path = out_dir / "refs.json"
    if path.is_file() and not force:
        log.info("refs: %s exists, kept", path)
        return load_json(path)
    job = z3.base_job(device)
    items = ref_items(out_dir, characters)
    scorer.close()  # the video memory goes to ZONOS3
    results = synth_batch(job, items, out_dir / "refs" / "work", force, runner or z3.runner())
    heroes: dict[str, Any] = {}
    prints: dict[str, Any] = {}
    for hero in HERO_SCENES:
        heroes[hero], prints[hero] = w0g.hero_baseline(characters[hero], scorer)
    clips: list[dict[str, Any]] = []
    for item in items:
        rec = results.get(item["key"]) or {"error": "no result from the worker"}
        clip: dict[str, Any] = {k: item[k] for k in ("key", "hero", "style", "seed", "controls")}
        clip.update(raw=item["out_wav"], error=rec.get("error"), worker=worker_view(rec))
        raw = Path(item["out_wav"])
        if not clip["error"] and raw.is_file():
            try:
                clip.update(score_clip(raw, REF_SCRIPT_PLAIN, characters[item["hero"]], prints[item["hero"]], scorer))
                ref = w0f.write_donor_ref(raw, REF_SCRIPT_PLAIN, out_dir / "refs" / "espeech" / f"{item['key']}.wav")
                clip.update(ref_wav=ref["wav"], ref_text=ref["text"],
                            ref_level={k: ref.get(k) for k in ("seconds", "rms_dbfs", "lufs", "peak")})
            except Exception as exc:  # noqa: BLE001 - recorded, the clip is not picked
                clip["error"] = f"{type(exc).__name__}: {exc}"[:300]
        elif not clip["error"]:
            clip["error"] = "no take"
        clips.append(clip)
    picks: dict[str, Any] = {}
    warnings: list[str] = []
    for hero in HERO_SCENES:
        mine = [c for c in clips if c["hero"] == hero]
        hero_picks, hero_warnings = pick_refs(mine)
        warnings += [f"{hero} {w}" for w in hero_warnings]
        picks[hero] = {}
        for emotion, best in hero_picks.items():
            for clip in mine:
                if best is not None and clip["key"] == best["key"]:
                    clip.setdefault("picked_as", []).append(emotion)
            picks[hero][emotion] = None if best is None else {
                **{k: best.get(k) for k in REF_KEYS}, "ref_wav": best.get("ref_wav"), "ref_text": best.get("ref_text"),
                "usable": ref_usable(best)}
        whisper = [c for c in mine if c["style"] == "whisper" and not c.get("error")]
        picks[hero]["whisper_diagnostic"] = {k: whisper[0].get(k) for k in REF_KEYS} if whisper else None
    for warning in warnings:
        log.warning("refs: %s", warning)
    report = {"script": REF_SCRIPT_PLAIN, "script_stressed": REF_SCRIPT_STRESSED, "styles": STYLES,
              "style_seeds": STYLE_SEEDS, "rules": REF_RULES, "heroes": heroes, "clips": clips, "picks": picks,
              "warnings": warnings, "zonos3_sha": w0g.git_sha(z3.repo)}
    save_json(path, report)
    return load_json(path)


# --- stage 2: ESpeech cascade ----------------------------------------------------------------------------------------
ITEM_FIELDS = ("key", "line_key", "hero", "scene", "arm", "ref_emotion", "seed", "text", "window_s")


def espeech_jobs(lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                 refs: Mapping[str, Any], out_dir: Path, device: str
                 ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``voiceover.f5_worker`` jobs (one per show settings group): production settings, one seed, 1 attempt, no
    rescue; every line x {neu, emotion} ZONOS3 reference. Also the takes that cannot be made (no reference)."""
    jobs: dict[str, dict[str, Any]] = {}
    missing: list[dict[str, Any]] = []
    for line in lines:
        character = characters[line["hero"]]
        settings = {**character["f5"], "device": device, "attempts": 1, "rescue": False,
                    "retry_lost_words": False, "audio_check": "report"}
        job = jobs.setdefault(json.dumps(settings, ensure_ascii=False, sort_keys=True), {**settings, "items": []})
        common = {"line_key": line["line_key"], "hero": line["hero"], "scene": line["scene"],
                  "character": line["hero"], "seed": SEED, "take_seed": SEED, "text": line["text"],
                  "duration": line["duration"], "window_s": line["window_s"],
                  **({"listen": list(line["listen"])} if line.get("listen") else {})}
        for arm, emotion in ((CASCADE_NEU, "neu"), (CASCADE_EMO, LINE_REF[line["line_emotion"]])):
            key = f"{line['line_key']}__{arm}"
            ref = ((refs.get("picks") or {}).get(line["hero"]) or {}).get(emotion)
            if not ref or not ref.get("ref_wav"):
                missing.append({**common, "key": key, "arm": arm, "ref_emotion": emotion})
                continue
            job["items"].append({**common, "key": key, "arm": arm, "ref_emotion": emotion, "ref_key": ref["key"],
                                 "ref_wav": ref["ref_wav"], "ref_text": ref["ref_text"],
                                 "out_wav": str(out_dir / "espeech" / "raw" / f"{key}.wav")})
    return [j for j in jobs.values() if j["items"]], missing


def stage_espeech(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                  refs: Mapping[str, Any], scorer: Any, device: str = "cuda", force: bool = False,
                  runner: Callable[[Path, Path, Path], None] = w0a.run_f5_worker) -> dict[str, Any]:
    """``espeech.json``: one f5_worker run per settings group (the scorer closed first), every take through the
    production trim (``w0cf.score_arm_line``)."""
    path = out_dir / "espeech.json"
    if path.is_file() and not force:
        log.info("espeech: %s exists, kept", path)
        return load_json(path)
    jobs, missing = espeech_jobs(lines, characters, refs, out_dir, device)
    results: dict[str, dict[str, Any]] = {}
    items: list[dict[str, Any]] = []
    scorer.close()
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
    takes: dict[str, Any] = {}
    for item in items:
        result = results.get(item["key"]) or {"error": "no result from the F5 worker"}
        entry: dict[str, Any] = {k: item.get(k) for k in ITEM_FIELDS}
        entry.update(ref_key=item["ref_key"], ref_wav=item["ref_wav"], ref_text=item["ref_text"],
                     error=result.get("error"), worker_seed=result.get("seed"), worker_check=result.get("check"))
        raw = Path(item["out_wav"])
        if not entry["error"] and raw.is_file():
            final = out_dir / "espeech" / "final" / f"{item['key']}.wav"
            try:
                scored = w0cf.score_arm_line(raw, item, characters[item["hero"]], scorer, final)
                entry.update({k: v for k, v in scored.items() if k != "voice_print"})
                entry["raw_level"] = w0f.loudness(raw)
            except Exception as exc:  # noqa: BLE001 - recorded, the take counts as missing
                entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
        elif not entry["error"]:
            entry["error"] = "no take"
        takes[item["key"]] = entry
    for m in missing:
        takes[m["key"]] = {**{k: m.get(k) for k in ITEM_FIELDS}, "error": "no ZONOS3 reference"}
    report = {"seed": SEED, "jobs": [{k: v for k, v in j.items() if k != "items"} for j in jobs], "takes": takes,
              "missing": len(missing)}
    save_json(path, report)
    return load_json(path)


# --- stage 3: direct Russian -----------------------------------------------------------------------------------------
def direct_items(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]]
                 ) -> list[dict[str, Any]]:
    items = []
    for line in lines:
        style = DIRECT_STYLE[line["line_emotion"]]
        key = f"{line['line_key']}__{DIRECT_ARM}"
        items.append({"key": key, "mode": "generate", "line_key": line["line_key"], "hero": line["hero"],
                      "style": style, "seed": SEED, "text": plain(line["text"]), "language": "ru",
                      "controls": dict(STYLES[style]), "ref_wav": str(characters[line["hero"]]["calm_ru_wav"]),
                      "out_wav": str(out_dir / "direct" / "raw" / f"{key}.wav")})
    return items


def fit_plan(seconds: float, window_s: float) -> tuple[float, str]:
    """``(tempo, verdict)``: 1.0 when the take is within ``FIT_SLACK_S`` of its window; else the tempo bringing it
    just under the window when that needs at most ``FIT_MAX_RATIO``; else 1.0 and ``overflow``."""
    if seconds <= window_s + FIT_SLACK_S:
        return 1.0, "fits"
    ratio = seconds / max(1e-3, window_s)
    if ratio > FIT_MAX_RATIO:
        return 1.0, "overflow"
    return round(min(FIT_MAX_RATIO, seconds / max(1e-3, window_s - w0f.FIT_MARGIN_S)), 4), "fitted"


def stage_direct(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                 z3: Zonos3Env, scorer: Any, device: str = "cuda", force: bool = False,
                 runner: Runner | None = None) -> dict[str, Any]:
    path = out_dir / "direct.json"
    if path.is_file() and not force:
        log.info("direct: %s exists, kept", path)
        return load_json(path)
    job = z3.base_job(device)
    items = direct_items(out_dir, lines, characters)
    scorer.close()
    results = synth_batch(job, items, out_dir / "direct" / "work", force, runner or z3.runner())
    by_key = {line["line_key"]: line for line in lines}
    takes: dict[str, Any] = {}
    for item in items:
        rec = results.get(item["key"]) or {"error": "no result from the worker"}
        line = by_key[item["line_key"]]
        entry: dict[str, Any] = {"key": item["key"], "line_key": item["line_key"], "hero": item["hero"],
                                 "style": item["style"], "controls": item["controls"], "text_sent": item["text"],
                                 "error": rec.get("error"), "worker": worker_view(rec)}
        raw = Path(item["out_wav"])
        if not entry["error"] and raw.is_file():
            score_item = {"text": line["text"], "listen": list(line.get("listen") or []),
                          "window_s": line["window_s"]}
            trimmed = out_dir / "direct" / "final" / f"{item['key']}.wav"
            try:
                scored = w0cf.score_arm_line(raw, score_item, characters[item["hero"]], scorer, trimmed)
                scored.pop("voice_print", None)
                entry.update(scored)
                entry["raw_seconds"] = w0f.loudness(raw)["seconds"]
                entry["trimmed_seconds"] = entry.get("seconds")
                tempo, verdict = fit_plan(float(entry["seconds"]), float(line["window_s"]))
                entry.update(tempo=tempo, fit=verdict, source_wav=str(trimmed))
                if verdict == "fitted":
                    fitted = out_dir / "direct" / "fitted" / f"{item['key']}.wav"
                    w0f.apply_atempo(trimmed, tempo, fitted)
                    refit = w0f.score_take(fitted, score_item, characters[item["hero"]], scorer,
                                           out_dir / "direct" / "scratch" / f"{item['key']}.wav")
                    refit.pop("voice_print", None)
                    entry["fitted"] = {k: refit.get(k) for k in ("seconds", "cer", "arousal", "cos_centroid",
                                                                 "stress_errors", "defects")}
                    entry["fitted_seconds"] = refit.get("seconds")
                    entry["source_wav"] = str(fitted)
            except Exception as exc:  # noqa: BLE001 - recorded, the take counts as missing
                entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
        elif not entry["error"]:
            entry["error"] = "no take"
        takes[item["key"]] = entry
    save_json(path, {"seed": SEED, "styles": {k: STYLES[v] for k, v in DIRECT_STYLE.items()},
                     "fit_rule": {"slack_s": FIT_SLACK_S, "max_ratio": FIT_MAX_RATIO,
                                  "margin_s": w0f.FIT_MARGIN_S}, "takes": takes})
    return load_json(path)


# --- stage 4: reverse-dubbing patch ----------------------------------------------------------------------------------
def frame_rms_db(audio: np.ndarray, rate: int, hop_s: float = 0.010) -> np.ndarray:
    hop = max(1, int(round(hop_s * rate)))
    frames = len(audio) // hop
    if frames == 0:
        return np.zeros(0)
    x = np.asarray(audio[:frames * hop], dtype=np.float64).reshape(frames, hop)
    return 20 * np.log10(np.sqrt(np.mean(x * x, axis=1)) + 1e-9)


def locate_climax(wav: Path) -> dict[str, Any]:
    """The climax span of a take on a 10 ms grid: the loudest ``SPAN_WIN_S`` of speech (mean energy), each edge
    snapped to the quietest frame within ``SPAN_SNAP_S``, the length held to ``SPAN_MIN_S``-``SPAN_MAX_S`` and the end
    kept ``SPAN_TAIL_S`` before the take's end."""
    audio, rate = w0b.read_span(wav, 0.0, 1e9)
    db = frame_rms_db(audio, rate)
    step = 0.010
    n = len(db)
    if n == 0:
        raise ValueError(f"{wav}: empty take")
    speech = np.flatnonzero(db > float(db.max()) - SPEECH_FLOOR_DB)
    first, last = int(speech[0]), int(speech[-1]) + 1
    head = max(first, int(round(SPAN_HEAD_S / step)))
    limit = n - int(round(SPAN_TAIL_S / step))
    win, lo_n, hi_n = (int(round(s / step)) for s in (SPAN_WIN_S, SPAN_MIN_S, SPAN_MAX_S))
    snap = int(round(SPAN_SNAP_S / step))
    if min(last, limit) - head < lo_n:
        raise ValueError(f"{wav}: speech too short for a {SPAN_MIN_S} s span")
    energy = np.power(10.0, db / 10.0)
    csum = np.concatenate([[0.0], np.cumsum(energy)])
    stop = max(head, min(last, limit) - win)
    best = max(range(head, stop + 1), key=lambda s: (csum[min(s + win, n)] - csum[s], -s))
    end = min(best + win, limit)

    def quietest(centre: int, lo: int, hi: int) -> int:
        lo, hi = max(lo, centre - snap), min(hi, centre + snap)
        if hi <= lo:
            return centre
        return int(lo + np.argmin(db[lo:hi + 1]))

    start = quietest(best, head, n - 1)
    end = quietest(end, start + lo_n, min(limit, start + hi_n))
    end = max(start + lo_n, min(end, start + hi_n, limit))
    if end - start < lo_n:
        start = max(head, end - lo_n)
    return {"start_s": round(start * step, 3), "end_s": round(end * step, 3),
            "seconds": round((end - start) * step, 3), "peak_window_start_s": round(best * step, 3),
            "window_rms_dbfs": round(10 * math.log10(max(1e-12, (csum[min(best + win, n)] - csum[best]) / win)), 2),
            "take_peak_dbfs": round(float(db.max()), 2), "speech_start_s": round(first * step, 3),
            "speech_end_s": round(last * step, 3), "take_seconds": round(len(audio) / rate, 3), "rate": rate}


def patch_items(out_dir: Path, lines: Sequence[Mapping[str, Any]], w0d_dir: Path, w0g_dir: Path
                ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    items: list[dict[str, Any]] = []
    spans: dict[str, Any] = {}
    by_key = {line["line_key"]: line for line in lines}
    for sid in PATCH_SCENES:
        line = by_key[sid]
        m7 = w0h.m7_source(line, w0d_dir, w0g_dir, {})
        if m7 is None or not m7.is_file():
            spans[sid] = {"error": f"no M7_calm take ({m7})"}
            continue
        try:
            span = locate_climax(m7)
        except Exception as exc:  # noqa: BLE001 - recorded, the scene gets no patch
            spans[sid] = {"error": f"{type(exc).__name__}: {exc}"[:300], "m7": str(m7)}
            continue
        spans[sid] = {**span, "m7": str(m7)}
        for arm, controls in ((PATCH_ARM, STYLES[PATCH_STYLE]), (PATCH_CTRL, {})):
            key = f"{sid}__{arm}"
            items.append({"key": key, "mode": "edit_patch", "line_key": sid, "hero": line["hero"], "arm": arm,
                          "source_wav": str(m7), "transcript": plain(line["text"]), "language": "ru",
                          "span_start_s": span["start_s"], "span_end_s": span["end_s"], "controls": dict(controls),
                          "seed": SEED, "out_wav": str(out_dir / "patch" / "out" / f"{key}.wav"),
                          "full_edit_wav": str(out_dir / "patch" / "full" / f"{key}.wav")})
    return items, spans


def stage_patch(out_dir: Path, lines: Sequence[Mapping[str, Any]], z3: Zonos3Env, scorer: Any, w0d_dir: Path,
                w0g_dir: Path, device: str = "cuda", force: bool = False, runner: Runner | None = None
                ) -> dict[str, Any]:
    path = out_dir / "patch.json"
    if path.is_file() and not force:
        log.info("patch: %s exists, kept", path)
        return load_json(path)
    items, spans = patch_items(out_dir, lines, w0d_dir, w0g_dir)
    takes: dict[str, Any] = {}
    if items:
        scorer.close()
        results = synth_batch(z3.base_job(device, load_edit_lora=True), items, out_dir / "patch" / "work", force,
                              runner or z3.runner())
        for item in items:
            rec = results.get(item["key"]) or {"error": "no result from the worker"}
            ok = not rec.get("error") and Path(item["out_wav"]).is_file()
            takes[item["key"]] = {"key": item["key"], "line_key": item["line_key"], "hero": item["hero"],
                                  "arm": item["arm"], "controls": item["controls"],
                                  "error": rec.get("error") or (None if ok else "no take"),
                                  "source_wav": item["out_wav"] if ok else None,
                                  "full_edit_wav": item["full_edit_wav"], "worker": worker_view(rec)}
    save_json(path, {"seed": SEED, "style": PATCH_STYLE, "controls": STYLES[PATCH_STYLE],
                     "span_rule": {"window_s": SPAN_WIN_S, "min_s": SPAN_MIN_S, "max_s": SPAN_MAX_S,
                                   "snap_s": SPAN_SNAP_S, "head_s": SPAN_HEAD_S, "tail_s": SPAN_TAIL_S,
                                   "speech_floor_db": SPEECH_FLOOR_DB},
                     "spans": spans, "takes": takes})
    return load_json(path)


# --- stage 5: score --------------------------------------------------------------------------------------------------
def arm_sources(line: Mapping[str, Any], w0d_dir: Path, w0g_dir: Path, espeech: Mapping[str, Any],
                direct: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, tuple[Path | None, dict[str, Any]]]:
    lk = line["line_key"]
    out: dict[str, tuple[Path | None, dict[str, Any]]] = {M7_ARM: (w0h.m7_source(line, w0d_dir, w0g_dir, {}), {})}
    for arm in (CASCADE_NEU, CASCADE_EMO):
        e = (espeech.get("takes") or {}).get(f"{lk}__{arm}") or {"error": "missing"}
        out[arm] = (Path(e["wav"]) if not e.get("error") and e.get("wav") else None, e)
    e = (direct.get("takes") or {}).get(f"{lk}__{DIRECT_ARM}") or {"error": "missing"}
    out[DIRECT_ARM] = (Path(e["source_wav"]) if not e.get("error") and e.get("source_wav") else None, e)
    if lk in PATCH_SCENES:
        for arm in (PATCH_ARM, PATCH_CTRL):
            e = (patch.get("takes") or {}).get(f"{lk}__{arm}") or {"error": "missing"}
            out[arm] = (Path(e["source_wav"]) if not e.get("error") and e.get("source_wav") else None, e)
    return out


def retention(emo: Any, neu: Any, ref_emo: Any, ref_neu: Any) -> float | None:
    """Cascade retention ``(ESpeech_emo - ESpeech_neu) / (ref_emo - ref_neu)`` on arousal; None when the reference gap
    is not above ``MIN_TRANSFER_DEN``."""
    a, b, c, d = num(emo), num(neu), num(ref_emo), num(ref_neu)
    if None in (a, b, c, d) or c - d <= MIN_TRANSFER_DEN:  # type: ignore[operator]
        return None
    return round((a - b) / (c - d), 4)  # type: ignore[operator]


def stage_score(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                w0d_dir: Path, w0g_dir: Path, refs: Mapping[str, Any], espeech: Mapping[str, Any],
                direct: Mapping[str, Any], patch: Mapping[str, Any], scorer: Any, force: bool = False
                ) -> dict[str, Any]:
    path = out_dir / "score.json"
    if path.is_file() and not force:
        log.info("score: %s exists, kept", path)
        return load_json(path)
    out_lines: dict[str, Any] = {}
    for line in lines:
        lk, hero = line["line_key"], line["hero"]
        item = {"text": line["text"], "listen": list(line.get("listen") or []), "window_s": line["window_s"]}
        takes: dict[str, Any] = {}
        prints: dict[str, Any] = {}
        for arm, (src, made) in arm_sources(line, w0d_dir, w0g_dir, espeech, direct, patch).items():
            if src is None or not src.is_file():
                takes[arm] = {"arm": arm, "error": made.get("error") or "missing",
                              "source_wav": str(src) if src else None}
                continue
            try:
                entry = w0f.score_take(src, item, characters[hero], scorer, out_dir / "score_audio" / arm / f"{lk}.wav")
            except Exception as exc:  # noqa: BLE001 - recorded, the take counts as missing
                takes[arm] = {"arm": arm, "error": f"{type(exc).__name__}: {exc}"[:300], "source_wav": str(src)}
                continue
            prints[arm] = entry.pop("voice_print", None)
            entry.update(arm=arm, error=None, ref_key=made.get("ref_key"), tempo=made.get("tempo"),
                         fit=made.get("fit"), raw_seconds=made.get("raw_seconds"),
                         trimmed_seconds=made.get("trimmed_seconds"),
                         patch=(made.get("worker") if arm in (PATCH_ARM, PATCH_CTRL) else None))
            takes[arm] = entry
        m7 = takes.get(M7_ARM) or {}
        for arm, entry in takes.items():
            if entry.get("error"):
                continue
            budget = max(float(line["window_s"]), float(line["duration"]))
            entry["overflow_budget"] = bool(num(entry.get("seconds")) is not None
                                            and float(entry["seconds"]) > budget + OVERFLOW_TOL_S)
            entry["budget_s"] = round(budget, 3)
            entry["cos_m7"] = w0b.cosine(prints.get(arm), prints.get(M7_ARM))
            entry["continuity_delta"] = w0ci.diff(entry.get("cos_centroid"), m7.get("cos_centroid"))
            for key in ("arousal", "rms_dbfs", "lufs", "voiced_ratio", "seconds", "cer"):
                entry[f"delta_{key}_vs_m7"] = w0ci.diff(entry.get(key), m7.get(key))
            entry["f0_shift_st_vs_m7"] = w0ci.semitones(entry.get("f0_median_hz"), m7.get("f0_median_hz"))
            for cls in ("angry", "sad", "neutral"):
                entry[f"delta_gigaam_{cls}_vs_m7"] = w0ci.diff(w0h.emo_prob(entry, cls), w0h.emo_prob(m7, cls))
        ctrl = takes.get(PATCH_CTRL) or {}
        if not (takes.get(PATCH_ARM) or {}).get("error") and PATCH_ARM in takes and not ctrl.get("error") and ctrl:
            p = takes[PATCH_ARM]
            p["delta_arousal_vs_ctrl"] = w0ci.diff(p.get("arousal"), ctrl.get("arousal"))
            p["delta_gigaam_angry_vs_ctrl"] = w0ci.diff(w0h.emo_prob(p, "angry"), w0h.emo_prob(ctrl, "angry"))
            p["delta_rms_dbfs_vs_ctrl"] = w0ci.diff(p.get("rms_dbfs"), ctrl.get("rms_dbfs"))
            p["cos_ctrl"] = w0b.cosine(prints.get(PATCH_ARM), prints.get(PATCH_CTRL))
        emo_ref = LINE_REF[line["line_emotion"]]
        hero_picks = (refs.get("picks") or {}).get(hero) or {}
        neu_t, emo_t = takes.get(CASCADE_NEU) or {}, takes.get(CASCADE_EMO) or {}
        if not neu_t.get("error") and not emo_t.get("error") and neu_t and emo_t:
            emo_t["delta_arousal_vs_neu"] = w0ci.diff(emo_t.get("arousal"), neu_t.get("arousal"))
            emo_t["delta_gigaam_angry_vs_neu"] = w0ci.diff(w0h.emo_prob(emo_t, "angry"), w0h.emo_prob(neu_t, "angry"))
            emo_t["retention"] = retention(emo_t.get("arousal"), neu_t.get("arousal"),
                                           (hero_picks.get(emo_ref) or {}).get("arousal"),
                                           (hero_picks.get("neu") or {}).get("arousal"))
        out_lines[lk] = {"hero": hero, "scene": line["scene"], "line_emotion": line["line_emotion"],
                         "ref_emotion": emo_ref, "window_s": line["window_s"], "takes": takes}
    report = {"lines": out_lines, "summary": summarize(out_lines)}
    save_json(path, report)
    return load_json(path)


SUMMARY_KEYS: tuple[str, ...] = (
    "cos_centroid", "cos_m7", "continuity_delta", "arousal", "delta_arousal_vs_m7", "delta_gigaam_angry_vs_m7",
    "delta_gigaam_sad_vs_m7", "voiced_ratio", "rms_dbfs", "delta_rms_dbfs_vs_m7", "lufs", "f0_median_hz",
    "f0_shift_st_vs_m7", "cer", "seconds", "delta_seconds_vs_m7", "delta_arousal_vs_neu", "delta_gigaam_angry_vs_neu",
    "retention", "delta_arousal_vs_ctrl", "delta_gigaam_angry_vs_ctrl", "cos_ctrl", "tempo")


def arm_stats(rows: Sequence[tuple[str, Mapping[str, Any]]]) -> dict[str, Any]:
    made = [(lk, r) for lk, r in rows if not r.get("error")]
    takes = [r for _, r in made]
    deltas = [d for d in (num(r.get("delta_arousal_vs_m7")) for r in takes) if d is not None]
    homograph = [r for lk, r in made if lk.endswith(f"__{HOMOGRAPH_ID}")]
    return {"lines": len(rows), "made": len(made), "missing": [lk for lk, r in rows if r.get("error")],
            **{f"median_{k}": med(r.get(k) for r in takes) for k in SUMMARY_KEYS},
            "positive_arousal_vs_m7_share": (sum(d > 0 for d in deltas) / len(deltas)) if deltas else None,
            "homograph_stress_errors": sum(int(r.get("stress_errors") or 0) for r in homograph),
            "homograph_made": len(homograph),
            "stress_errors_total": sum(int(r.get("stress_errors") or 0) for r in takes),
            "defect_takes": {lk: r.get("defects") for lk, r in made if r.get("defects")},
            "overflow_takes": [lk for lk, r in made if r.get("overflow_budget")],
            "fitted_takes": [lk for lk, r in made if r.get("fit") == "fitted"]}


def summarize(lines: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in ARMS:
        rows = [(lk, line["takes"][arm]) for lk, line in lines.items() if arm in line["takes"]]
        out[arm] = {**arm_stats(rows),
                    "by_hero": {hero: arm_stats([(lk, r) for lk, r in rows if lines[lk]["hero"] == hero])
                                for hero in HERO_SCENES}}
    return out


# --- report ----------------------------------------------------------------------------------------------------------
def _f(value: Any, digits: int = 3) -> str:
    v = num(value)
    return "—" if v is None else f"{v:.{digits}f}"


def factory_section(refs: Mapping[str, Any]) -> dict[str, Any]:
    """Per hero: the neu / angry / sad picks and the whisper diagnostic against the neu pick."""
    out: dict[str, Any] = {}
    for hero, p in (refs.get("picks") or {}).items():
        neu = p.get("neu") or {}
        row: dict[str, Any] = {"baseline_calm_ru": {k: ((refs.get("heroes") or {}).get(hero) or {}).get(k)
                                                    for k in ("arousal", "voiced_ratio", "cos_centroid")}}
        for emotion in ("neu", "angry", "sad", "whisper_diagnostic"):
            clip = p.get(emotion) or {}
            row[emotion] = {k: clip.get(k) for k in ("key", "usable", "cer", "cos_hero", "arousal", "giga_angry",
                                                     "giga_sad", "voiced_ratio", "seconds", "audio_flags")}
            row[emotion]["arousal_vs_neu"] = w0ci.diff(clip.get("arousal"), neu.get("arousal"))
            row[emotion]["voiced_vs_neu"] = w0ci.diff(clip.get("voiced_ratio"), neu.get("voiced_ratio"))
        out[hero] = row
    clips = [c for c in refs.get("clips") or [] if not c.get("error")]
    by_style = {s: {"made": sum(c["style"] == s for c in clips),
                    "usable": sum(c["style"] == s and ref_usable(c) for c in clips),
                    "median_cer": med(c.get("cer") for c in clips if c["style"] == s),
                    "median_cos_hero": med(c.get("cos_hero") for c in clips if c["style"] == s),
                    "median_arousal": med(c.get("arousal") for c in clips if c["style"] == s),
                    "median_giga_angry": med(c.get("giga_angry") for c in clips if c["style"] == s),
                    "median_voiced_ratio": med(c.get("voiced_ratio") for c in clips if c["style"] == s)}
                for s in STYLES}
    return {"heroes": out, "by_style": by_style, "warnings": refs.get("warnings")}


def build_report(refs: Mapping[str, Any], espeech: Mapping[str, Any], direct: Mapping[str, Any],
                 patch: Mapping[str, Any], score: Mapping[str, Any], pack: Mapping[str, Any] | None
                 ) -> dict[str, Any]:
    summary = score.get("summary") or {}
    keep = ("error", "seconds", "window_s", "cer", "arousal", "cos_centroid", "cos_m7", "delta_arousal_vs_m7",
            "delta_gigaam_angry_vs_m7", "delta_arousal_vs_neu", "retention", "delta_arousal_vs_ctrl",
            "delta_gigaam_angry_vs_ctrl", "voiced_ratio", "rms_dbfs", "stress_errors", "defects", "overflow_budget",
            "tempo", "fit", "source_wav")
    return {"wave": "0J", "seed": SEED, "model": Z3_MODEL, "zonos3_sha": refs.get("zonos3_sha"),
            "factory": factory_section(refs),
            "cascade": {arm: summary.get(arm) for arm in (M7_ARM, CASCADE_NEU, CASCADE_EMO)},
            "direct": {"summary": summary.get(DIRECT_ARM),
                       "fits": {k: {f: t.get(f) for f in ("fit", "tempo", "raw_seconds", "trimmed_seconds",
                                                           "fitted_seconds", "cer", "stress_errors", "error")}
                                for k, t in (direct.get("takes") or {}).items()}},
            "patch": {"summary": {arm: summary.get(arm) for arm in (PATCH_ARM, PATCH_CTRL)},
                      "spans": patch.get("spans"),
                      "edits": {k: {f: (t.get("worker") or {}).get(f) for f in (
                          "start_frame", "length_frames", "fill_frames", "fill_ended_on_span_end",
                          "duration_delta_s", "level_match_db", "prefix_max_abs_diff", "suffix_max_abs_diff")}
                          | {"error": t.get("error")} for k, t in (patch.get("takes") or {}).items()}},
            "summary": summary,
            "lines": {lk: {arm: {k: t.get(k) for k in keep} for arm, t in line["takes"].items()}
                      for lk, line in (score.get("lines") or {}).items()},
            "espeech_missing": espeech.get("missing"), "pack": pack}


def _arm_row(arm: str, s: Mapping[str, Any]) -> str:
    return (f"| {arm} | {s.get('made')}/{s.get('lines')} | {_f(s.get('median_cer'))} | "
            f"{_f(s.get('median_cos_centroid'))} | {_f(s.get('median_cos_m7'))} | {_f(s.get('median_arousal'))} | "
            f"{_f(s.get('median_delta_arousal_vs_m7'))} | {_f(s.get('median_delta_gigaam_angry_vs_m7'))} | "
            f"{_f(s.get('median_voiced_ratio'))} | {_f(s.get('median_rms_dbfs'), 1)} | "
            f"{s.get('stress_errors_total')} ({s.get('homograph_stress_errors')}/{s.get('homograph_made')}) | "
            f"{len(s.get('defect_takes') or {})} | {len(s.get('overflow_takes') or [])} |")


ARM_HEADER = ["| arm | made | CER | cos | cos M7 | arousal | d arousal vs M7 | d GigaAM angry vs M7 | voiced | RMS | "
              "stress (homograph) | defects | overflows |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]


def render_markdown(report: Mapping[str, Any]) -> str:
    out = ["# Wave 0J: ZONOS3-Mini director factory, direct Russian and reverse-dubbing patch", "",
           f"Model `{report.get('model')}` (checkout {report.get('zonos3_sha') or 'unknown'}), seed {report['seed']}.",
           ""]
    fac = report.get("factory") or {}
    out += ["## 1. Factory quality (ZONOS3-Mini acted references in the hero's voice)", "",
            "| style | made | usable | CER | cos hero | arousal | GigaAM angry | voiced |",
            "|---|---|---|---|---|---|---|---|"]
    for style, s in (fac.get("by_style") or {}).items():
        out.append(f"| {style} | {s['made']} | {s['usable']} | {_f(s['median_cer'])} | {_f(s['median_cos_hero'])} | "
                   f"{_f(s['median_arousal'])} | {_f(s['median_giga_angry'])} | {_f(s['median_voiced_ratio'])} |")
    out += ["", "| hero | pick | key | usable | CER | cos hero | arousal (vs neu) | GigaAM angry | voiced (vs neu) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for hero, row in (fac.get("heroes") or {}).items():
        for emotion in ("neu", "angry", "sad", "whisper_diagnostic"):
            c = row.get(emotion) or {}
            out.append(f"| {hero} | {emotion} | {c.get('key') or '—'} | {c.get('usable')} | {_f(c.get('cer'))} | "
                       f"{_f(c.get('cos_hero'))} | {_f(c.get('arousal'))} ({_f(c.get('arousal_vs_neu'))}) | "
                       f"{_f(c.get('giga_angry'))} | {_f(c.get('voiced_ratio'))} ({_f(c.get('voiced_vs_neu'))}) |")
    for warning in fac.get("warnings") or []:
        out.append(f"- warning: {warning}")
    out += ["", "## 2. Cascade retention (ZONOS3 reference -> ESpeech)", "", *ARM_HEADER]
    for arm, s in (report.get("cascade") or {}).items():
        if s:
            out.append(_arm_row(arm, s))
    emo = (report.get("cascade") or {}).get(CASCADE_EMO) or {}
    out += ["", f"`{CASCADE_EMO}` vs `{CASCADE_NEU}`: median d arousal {_f(emo.get('median_delta_arousal_vs_neu'))}, "
            f"d GigaAM angry {_f(emo.get('median_delta_gigaam_angry_vs_neu'))}, retention (share of the reference "
            f"arousal gap kept) {_f(emo.get('median_retention'))}.", ""]
    d = (report.get("direct") or {}).get("summary") or {}
    out += ["## 3. Direct Russian (ZONOS3-Mini says the line)", "", *ARM_HEADER]
    if d:
        out.append(_arm_row(DIRECT_ARM, d))
    out += ["", "| line | fit | tempo | raw s | trimmed s | fitted s | CER | stress errors |",
            "|---|---|---|---|---|---|---|---|"]
    for key, f in ((report.get("direct") or {}).get("fits") or {}).items():
        out.append(f"| {key} | {f.get('fit') or f.get('error')} | {_f(f.get('tempo'), 3)} | "
                   f"{_f(f.get('raw_seconds'), 2)} | {_f(f.get('trimmed_seconds'), 2)} | "
                   f"{_f(f.get('fitted_seconds'), 2)} | {_f(f.get('cer'))} | "
                   f"{f.get('stress_errors')} |")
    p = report.get("patch") or {}
    out += ["", "## 4. Reverse-dubbing surgical patch (inside M7_calm)", "", *ARM_HEADER]
    m7 = (report.get("summary") or {}).get(M7_ARM)
    if m7:
        out.append(_arm_row(M7_ARM + " (all lines)", m7))
    for arm, s in (p.get("summary") or {}).items():
        if s:
            out.append(_arm_row(arm, s))
    pa = (p.get("summary") or {}).get(PATCH_ARM) or {}
    out += ["", f"`{PATCH_ARM}` vs `{PATCH_CTRL}` (same span, same seed, controls only on the fill): median d arousal "
            f"{_f(pa.get('median_delta_arousal_vs_ctrl'))}, d GigaAM angry "
            f"{_f(pa.get('median_delta_gigaam_angry_vs_ctrl'))}, cos to control {_f(pa.get('median_cos_ctrl'))}.", "",
            "| edit | span frames | fill frames | ended | d duration s | level match dB | prefix / suffix diff | "
            "error |",
            "|---|---|---|---|---|---|---|---|"]
    for key, e in (p.get("edits") or {}).items():
        out.append(f"| {key} | {e.get('start_frame')}+{e.get('length_frames')} | {e.get('fill_frames')} | "
                   f"{e.get('fill_ended_on_span_end')} | {_f(e.get('duration_delta_s'))} | "
                   f"{_f(e.get('level_match_db'), 2)} | {_f(e.get('prefix_max_abs_diff'), 6)} / "
                   f"{_f(e.get('suffix_max_abs_diff'), 6)} | "
                   f"{e.get('error') or ''} |")
    out += ["", "## Per hero (median arousal / CER / cos)", ""]
    arms = list((report.get("summary") or {}).keys())
    out += ["| hero | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for hero in HERO_SCENES:
        cells = []
        for arm in arms:
            s = ((report["summary"][arm].get("by_hero") or {}).get(hero)) or {}
            cells.append(f"{_f(s.get('median_arousal'), 2)} / {_f(s.get('median_cer'), 2)} / "
                         f"{_f(s.get('median_cos_centroid'), 2)}")
        out.append(f"| {hero} | " + " | ".join(cells) + " |")
    pack = report.get("pack") or {}
    out += ["", "## Blind pack", ""]
    if pack.get("built"):
        out += [f"Arms: {', '.join(pack.get('arms') or [])}{' (fallback)' if pack.get('arms_fallback') else ''}; "
                f"groups: {len(pack.get('groups') or {})}.", f"Viewer: `{pack.get('viewer')}`"]
    else:
        out.append(f"Not built: {pack.get('reason') or 'pack stage not run'}")
    return "\n".join(out) + "\n"


def write_report(out_dir: Path, refs: Mapping[str, Any], espeech: Mapping[str, Any], direct: Mapping[str, Any],
                 patch: Mapping[str, Any], score: Mapping[str, Any], pack: Mapping[str, Any] | None
                 ) -> dict[str, Any]:
    report = build_report(refs, espeech, direct, patch, score, pack)
    save_json(out_dir / "report_0j.json", report)
    write_text_atomic(out_dir / "report_0j.md", render_markdown(report))
    return report


# --- stage 6: pack ---------------------------------------------------------------------------------------------------
def pack_arms(score: Mapping[str, Any]) -> tuple[list[str], dict[str, str], bool]:
    """The non-broken candidates over the pack scenes (made at least once, median CER <= ``PACK_MAX_CER``, at most
    ``PACK_MAX_DEFECT_LINES`` defect lines, median cos >= ``PACK_MIN_COS``); with none, every made one
    (``fallback``)."""
    lines = score.get("lines") or {}
    why: dict[str, str] = {}
    good, made_any = [], []
    for arm in PACK_CANDIDATES:
        rows = [lines[sid]["takes"][arm] for sid, _ in PACK_SCENES if arm in (lines.get(sid) or {}).get("takes", {})]
        made = [r for r in rows if not r.get("error")]
        problems = []
        if not made:
            problems.append("no take made")
        else:
            made_any.append(arm)
        cer, cos = med(r.get("cer") for r in made), med(r.get("cos_centroid") for r in made)
        if cer is None or cer > PACK_MAX_CER:
            problems.append(f"median CER {cer}")
        defects = sum(bool(r.get("defects")) for r in made)
        if defects > PACK_MAX_DEFECT_LINES:
            problems.append(f"{defects} defect lines")
        if cos is None or cos < PACK_MIN_COS:
            problems.append(f"median cos {cos}")
        if problems:
            why[arm] = "; ".join(problems)
        else:
            good.append(arm)
    if good:
        return good, why, False
    return made_any, why, True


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
               seed: int = 42, force: bool = False, finisher: Callable[..., Any] | None = None,
               video_cutter: Callable[[Path, float, float, Path], None] = w0d.cut_video) -> dict[str, Any]:
    """``pack.json`` + ``blind_pack/`` built as 0D / 0I build theirs (the voice at -18 LUFS over the original ducked,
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
    arms, why, fallback = pack_arms(score)
    if fallback:
        log.warning("pack: no Wave 0J arm passes the non-broken filter (%s); packing every made one", why)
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
def bundle_problems(repo: Path) -> list[str]:
    """Every control id of ``STYLES`` checked against the bundle's set manifests (named and hidden-space)."""
    path = repo / BUNDLE_REL
    spec = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    for cid in sorted({c for controls in STYLES.values() for c in controls}):
        set_name, _, direction = cid.partition(".")
        rel = (spec.get("sets") or {}).get(set_name)
        if rel is None:
            problems.append(f"{cid}: no set {set_name!r} in the bundle")
            continue
        manifest = path.parent / rel / "manifest.json"
        if not manifest.is_file():
            problems.append(f"{cid}: no manifest {manifest}")
            continue
        m = json.loads(manifest.read_text(encoding="utf-8"))
        if direction not in (m.get("directions") or {}):
            problems.append(f"{cid}: no direction {direction!r} in {rel}")
        elif m.get("space") != "attnres_source":
            problems.append(f"{cid}: space {m.get('space')!r} is not hidden (attnres_source)")
    return problems


def venv_probe(z3: Zonos3Env) -> str:
    """Whether the ZONOS3 venv imports torch, torchaudio, soundfile and zonos3 (read only, a few seconds)."""
    code = ("import sys; sys.path.append(sys.argv[1]); import torch, torchaudio, soundfile, zonos3; "
            "print(torch.__version__, torch.cuda.is_available())")
    try:
        done = subprocess.run([str(z3.python), "-I", "-B", "-c", code, str(z3.repo / "model" / "src")],
                              capture_output=True, text=True, timeout=120, env=z3.env(), cwd=str(z3.root))
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"note: ZONOS3 venv probe failed ({exc})"
    if done.returncode == 0:
        return f"ok: ZONOS3 venv imports torch / torchaudio / soundfile / zonos3 ({done.stdout.strip()})"
    last = (done.stderr.strip().splitlines() or ["?"])[-1]
    return f"note: ZONOS3 venv not ready yet ({last}); finish `uv sync` in {z3.repo} before the first stage"


def dry_run(selection_path: Path, out_dir: Path, w0d_dir: Path, w0g_dir: Path, z3: Zonos3Env) -> list[str]:
    """What a run would do, from the files only (no model, nothing written); problems start with ``MISSING``."""
    lines = [f"out dir: {out_dir} ({'exists' if out_dir.exists() else 'will be created'})"]

    def check(name: str, path: Path, missing: str = "MISSING") -> bool:
        lines.append(f"{'ok' if path.exists() else missing}: {name} ({path})")
        return path.exists()

    check("f5_env python", REPO_ROOT / "f5_env" / "bin" / "python")
    check("0J worker", WORKER_FILE)
    check("ZONOS3 checkout", z3.repo)
    for rel in UPSTREAM_FILES:
        check(f"  upstream {rel}", z3.repo / rel)
    check("ZONOS3 venv python", z3.python)
    if z3.python.exists():
        lines.append(venv_probe(z3))
    lines.append(f"{'ok' if z3.hf_cache.is_dir() else 'note'}: HF cache {z3.hf_cache} "
                 f"({'exists' if z3.hf_cache.is_dir() else 'created by the first worker run'})")
    edit = z3.root / "edit_adapter" / "edit.pt"
    lines.append(f"{'ok' if edit.is_file() else 'note'}: speech-edit LoRA {edit} "
                 f"({'there' if edit.is_file() else 'fetched by the patch stage'})")
    if (z3.repo / BUNDLE_REL).is_file():
        problems = bundle_problems(z3.repo)
        lines += [f"MISSING: control {p}" for p in problems] or [
            f"ok: all {len({c for s in STYLES.values() for c in s})} control ids are hidden-space directions of the "
            "bundle"]
    langs = z3.repo / "model/src/zonos3/registries/languages.json"
    if langs.is_file():
        has_ru = '"ru"' in langs.read_text(encoding="utf-8")
        lines.append(f"{'ok' if has_ru else 'MISSING'}: language code 'ru' in the ZONOS3 language registry")
    for name in ("prepare", "calm"):
        check(f"0D {name}.json", w0d_dir / f"{name}.json")
    check("0G espeech.json (homograph M7_calm takes)", w0g_dir / "espeech.json", "note (homograph M7_calm missing)")
    if not selection_path.is_file():
        return [*lines, f"MISSING: selection {selection_path}"]
    if not all((w0d_dir / f"{n}.json").is_file() for n in ("prepare", "calm")):
        return lines
    try:
        selection = w0d.validate_selection(load_json(selection_path))
        prep, calm = load_json(w0d_dir / "prepare.json"), load_json(w0d_dir / "calm.json")
        characters = w0d.build_characters(selection, prep, calm)
        lines_ = test_lines(prep, selection)
    except (w0d.SelectionError, SystemExit, KeyError, RuntimeError) as exc:
        return [*lines, f"MISSING: {exc}"]
    for hero in HERO_SCENES:
        check(f"{hero} calm_ru_wav", Path(characters[hero]["calm_ru_wav"]))
        f5 = characters[hero]["f5"]
        lines.append(f"ok: {hero} ({characters[hero].get('sex')}) ESpeech {f5.get('model')}, nfe {f5.get('nfe')}, "
                     f"prefix {f5.get('prefix')!r}")
    by_key = {line["line_key"]: line for line in lines_}
    lines.append(f"{'ok' if len(lines_) == 12 else 'MISSING'}: {len(lines_)} test lines (expected 12)")
    for line in lines_:
        src = w0h.m7_source(line, w0d_dir, w0g_dir, {})
        ok = src is not None and src.is_file()
        lines.append(f"{'ok' if ok else ('MISSING' if line['scene'] else 'note')}: {line['line_key']} "
                     f"({line['line_emotion']}, window {line['window_s']} s) M7_calm {src or 'no 0G take'}; "
                     f"direct style {DIRECT_STYLE[line['line_emotion']]}, cascade ref {LINE_REF[line['line_emotion']]}")
        if ok and line["line_key"] in PATCH_SCENES:
            try:
                span = locate_climax(src)
                lines.append(f"ok:   climax span {span['start_s']:.2f}-{span['end_s']:.2f} s ({span['seconds']:.2f} s"
                             f" of {span['take_seconds']:.2f} s, window {span['window_rms_dbfs']:.1f} dBFS)")
            except Exception as exc:  # noqa: BLE001 - reported
                lines.append(f"MISSING:   climax span: {exc}")
    for sid, _ in PACK_SCENES:
        lines.append(f"{'ok' if sid in by_key else 'MISSING'}: pack scene {sid}")
        check(f"pack {sid} 0D scene.mp4", w0d_dir / "pack_src" / sid / "scene.mp4", "note (re-cut or no video)")
    n_refs = sum(len(STYLE_SEEDS[s]) for s in STYLES) * len(HERO_SCENES)
    n_patch = sum(1 for sid in PATCH_SCENES if sid in by_key)
    lines.append(f"plan: refs ({n_refs} ZONOS3 clips: {len(HERO_SCENES)} heroes x {sum(map(len, STYLE_SEEDS.values()))}"
                 f" style-seeds, one worker run); espeech ({2 * len(lines_)} ESpeech takes, one f5_worker run); "
                 f"direct ({len(lines_)} ZONOS3 takes, one worker run); patch ({2 * n_patch} speech edits on "
                 f"{n_patch} scenes, one worker run with the edit LoRA); score ({len(lines_)} lines x up to "
                 f"{len(ARMS)} arms); blind pack of {len(PACK_SCENES)} scenes (M7_calm + up to "
                 f"{len(PACK_CANDIDATES)} arms)")
    for name in ("refs.json", "espeech.json", "direct.json", "patch.json", "score.json", "report_0j.json",
                 "pack.json"):
        lines.append(f"stage file {name}: {'exists (kept unless --force)' if (out_dir / name).is_file() else 'to do'}")
    return lines


def run(out_dir: Path, selection: Mapping[str, Any], *, scorer: Any, w0d_dir: Path, w0g_dir: Path, z3: Zonos3Env,
        device: str = "cuda", seed: int = 42, stop_after: str | None = None, force: bool = False) -> dict[str, Any]:
    """Every stage in order (each kept when its file is there). Returns the stage results reached."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prep, calm = load_json(w0d_dir / "prepare.json"), load_json(w0d_dir / "calm.json")
    characters = w0d.build_characters(selection, prep, calm)
    lines = test_lines(prep, selection)
    done: dict[str, Any] = {}
    try:
        done["refs"] = stage_refs(out_dir, characters, z3, scorer, device, force)
        if stop_after == "refs":
            return done
        done["espeech"] = stage_espeech(out_dir, lines, characters, done["refs"], scorer, device, force)
        if stop_after == "espeech":
            return done
        done["direct"] = stage_direct(out_dir, lines, characters, z3, scorer, device, force)
        if stop_after == "direct":
            return done
        done["patch"] = stage_patch(out_dir, lines, z3, scorer, w0d_dir, w0g_dir, device, force)
        if stop_after == "patch":
            return done
        done["score"] = stage_score(out_dir, lines, characters, w0d_dir, w0g_dir, done["refs"], done["espeech"],
                                    done["direct"], done["patch"], scorer, force)
    finally:
        scorer.close()
    old_pack = load_json(out_dir / "pack.json") if (out_dir / "pack.json").is_file() and not force else None
    stages = (done["refs"], done["espeech"], done["direct"], done["patch"], done["score"])
    done["report"] = write_report(out_dir, *stages, old_pack)
    if stop_after == "score":
        return done
    done["pack"] = stage_pack(out_dir, selection, prep, characters, w0d_dir, done["score"], seed, force)
    done["report"] = write_report(out_dir, *stages, done["pack"])
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selection", type=Path, default=w0g.DEFAULT_SELECTION, help="0D scene selection")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--w0d-dir", type=Path, default=w0g.W0D_DIR, help="the Wave 0D results (read only)")
    parser.add_argument("--w0g-dir", type=Path, default=W0G_DIR, help="the Wave 0G results (read only)")
    parser.add_argument("--zonos3-repo", type=Path, default=DEFAULT_ZONOS3_REPO, help="pinned ZONOS3 checkout")
    parser.add_argument("--zonos3-python", type=Path, default=DEFAULT_ZONOS3_PYTHON, help="its venv interpreter")
    parser.add_argument("--device", default="cuda", help="device of the scorer, ESpeech and ZONOS3")
    parser.add_argument("--seed", type=int, default=42, help="order and letters of the blind pack")
    parser.add_argument("--stop-after", choices=STAGES, help="stop after this stage")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs and print the plan, write nothing")
    parser.add_argument("--force", action="store_true", help="redo the stages whose results exist")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out_dir, selection_path = args.out_dir.expanduser().resolve(), args.selection.expanduser().resolve()
    w0d_dir, w0g_dir = args.w0d_dir.expanduser().resolve(), args.w0g_dir.expanduser().resolve()
    # the interpreter path is kept as given: the venv's bin/python is a symlink to the system Python
    z3 = Zonos3Env(args.zonos3_repo.expanduser().resolve(), args.zonos3_python.expanduser().absolute())
    for name, inp in (("--w0d-dir", w0d_dir), ("--w0g-dir", w0g_dir), ("--zonos3-repo", z3.repo),
                      ("--selection", selection_path.parent)):
        if overlaps(out_dir, inp):
            parser.error(f"--out-dir ({out_dir}) must not overlap {name} ({inp})")
    if args.dry_run:
        lines = dry_run(selection_path, out_dir, w0d_dir, w0g_dir, z3)
        print("\n".join(lines))
        return 1 if any(line.startswith("MISSING") for line in lines) else 0
    selection = w0d.load_selection(selection_path)
    done = run(out_dir, selection, scorer=w0ci.Scorer0C(args.device), w0d_dir=w0d_dir, w0g_dir=w0g_dir, z3=z3,
               device=args.device, seed=args.seed, stop_after=args.stop_after, force=args.force)
    if "report" in done:
        log.info("report: %s", out_dir / "report_0j.md")
    if "pack" in done:
        log.info("pack: %s", done["pack"].get("viewer") or done["pack"].get("reason"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
