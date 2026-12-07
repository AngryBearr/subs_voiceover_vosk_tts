"""Milestone 8, Wave 0C track 1: studio-clean emotional English refs from IndexTTS-2.5 -> clean X-Voice -> ESpeech.

    subs_env/bin/python -m research.exp_m8_w0c_indextts --out-dir output/exp_m8_w0/w0c_indextts
                        [--selection output/exp_m8_w0/w0b/selection.json] [--characters ID ...]
                        [--stop-after plan|indextts|xvoice|espeech] [--dry-run] [--force] [--device cuda]

Why: the user heard Wave 0B ``B_tuned`` (real Demucs field screams -> X-Voice ``denoise_ref=False``,
``cfg_strength=3.2`` -> ESpeech) as "emotion appeared, but the sound is heavily distorted". The picked screams had
the male voice an octave up (+13..+15 semitones) and the strong guidance amplified the field noise. Here the
emotion comes from IndexTTS-2.5 instead: it re-reads a neutral English script in the character's own **calm** clip
with a moderate emotion (``emo_alpha`` 0.55-0.60), so the reference is studio-clean and keeps a natural pitch. X-Voice
then runs with its normal guidance (``cfg_strength=2.5``) and without its denoiser (nothing to clean).

Nothing in the episodes is scanned again: the characters, their clips and test lines come from Wave 0B's
``selection.json`` (the episode folders are only read, for the soft test line and the listening pack). Every stage
keeps its result in ``--out-dir`` and is skipped when it is there (``--force`` redoes it):

0. ``plan.json``: the chosen characters (default 4: two men, two women, film + TAR + Survivor), their references and
   held-out lines: 2 expressive + 1 neutral control from 0B, plus 1 soft line (0B's ``soft_cues`` with a clean
   Russian text, prepared like production; skipped when there is none).
1. ``indextts.json`` + ``indextts_en/``: ``research/indextts_exp_worker.py`` in ``models/index-tts/.venv`` makes 3
   English references per character x 2 seeds: ``A_vec_expr`` (emotion vector, assertive), ``A_audio_expr`` (the
   real expressive scene clip as ``emo_audio_prompt`` on the calm speaker timbre), ``A_vec_soft`` (emotion vector,
   subdued). Every take is scored (``audeering``, F0 shift from the calm clip, ``resnet293-ft`` cosine, audio
   defects) and the cleanest seed of each kind is picked (``pick_en_take``: |F0 shift| <= 5.5 st first).
2. ``xvoice.json`` + ``xvoice_ru/`` + ``refs_ru/``: X-Voice (``research/xvoice_exp_worker.py`` in ``xvoice_env``)
   says Wave 0B's neutral Russian sentence from every picked English reference, 4 seeds, clean settings. The pick
   (``pick_xvoice_take``) never takes a take more than 5.5 st off the calm Russian voice.
3. ``espeech.json``: the test lines in 3 arms through ``voiceover.f5_worker``: ``M7_calm`` (today's reference),
   ``A_vec`` (``A_vec_expr`` on expressive / neutral lines, ``A_vec_soft`` on the soft line) and ``A_audio``
   (``A_audio_expr``; not on the soft line); production trim; scored as in 0B plus the F0 shift and cosine to
   ``M7_calm`` on the same line.
4. ``listen/``: per line the original, every arm solo (-18 LUFS) and a 10-14 s scene mix (-16 LUFS, the original
   ducked 12 dB); ``listen/refs/`` holds every hop of every reference (calm EN, IndexTTS EN, X-Voice RU, M7 RU).
5. ``report_0c_indextts.json`` / ``.md``: the tables, the hop-by-hop retention and timbre decay, the checks.

``--dry-run`` only checks the inputs and prints the plan: no model is loaded and nothing is written.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from research.exp_m8_w0b_xvoice import (DUCK_DB, MANNER_TIE, NEUTRAL_TEXT, SCENE_LUFS, SOLO_LUFS, XVOICE_EXP, Scorer,
                                        Show, _fmt, _table, cosine, describe, finite, load_cues, manner_of, mean,
                                        num, production_lines, read_span, resample, retention, run_f5, run_xvoice,
                                        save_json, scene_mix, score_line, to_loudness, write_wav)
from stt.ru_samples import HARD_MAX_CER, HARD_MAX_SPEECH_S, HARD_MIN_SPEECH_S, RATE, finish, score_take
from stt.runner import REPO_ROOT, WorkerSpec, load_json, run_worker
from utils.atomic_io import write_text_atomic

log = logging.getLogger("research.exp_m8_w0c_indextts")

DEFAULT_SELECTION = REPO_ROOT / "output" / "exp_m8_w0" / "w0b" / "selection.json"
DEFAULT_CHARACTERS: tuple[str, ...] = ("superman__S02_Perry_White", "superman__S03_Lois_Lane", "tar__S15_Lenny",
                                       "survivor__S16_Christian_Hubicki")
INDEXTTS_REPO = REPO_ROOT / "models" / "index-tts"
INDEXTTS_PYTHON = INDEXTTS_REPO / ".venv" / "bin" / "python"
INDEXTTS_EXP = WorkerSpec("index-tts/.venv", "research.indextts_exp_worker", "IndexTTS experiment worker",
                          isolated=True)

# neutral English scripts (~6-8 s read naturally): the words carry no emotion, so it comes from the levers only
EXPR_SCRIPT = ("Listen to me carefully, we do not have much time left and we need to figure out our next move "
               "before everything falls apart.")
SOFT_SCRIPT = "Hold on, keep your voice down, I just need a quiet moment to tell you what happened earlier today."
# emotion vector order (IndexTTS2): happy, angry, sad, afraid, disgusted, melancholic, surprised, calm
REF_KINDS: dict[str, dict[str, Any]] = {
    "A_vec_expr": {"mode": "emo_vector", "emo_vector": [0.15, 0.65, 0.0, 0.0, 0.0, 0.0, 0.20, 0.0],
                   "emo_alpha": 0.55, "script": EXPR_SCRIPT, "direction": 1},
    "A_audio_expr": {"mode": "emo_audio", "emo_alpha": 0.55, "script": EXPR_SCRIPT, "direction": 1},
    "A_vec_soft": {"mode": "emo_vector", "emo_vector": [0.0, 0.0, 0.45, 0.0, 0.0, 0.35, 0.0, 0.20],
                   "emo_alpha": 0.60, "script": SOFT_SCRIPT, "direction": -1},
}
EN_SEEDS: tuple[int, ...] = (1001, 1002)
XV_SEEDS: tuple[int, ...] = (3001, 3002, 3003, 3004)
XV_SETTINGS: dict[str, Any] = {"denoise_ref": False, "cfg_strength": 2.5, "cfg_strength2": 4.0,
                               "loudness_norm": True, "post_processing": True}
ARMS: tuple[str, ...] = ("M7_calm", "A_vec", "A_audio")
KINDS: tuple[str, ...] = ("expressive", "neutral", "soft")

MAX_F0_SHIFT_ST = 5.5  # the distortion guard: 0B's broken refs were +13..+15 st
MIN_EN_SPEECH_S = 2.0
XV_MIN_COS_CALM = 0.35
XV_MIN_COS_EN, XV_MIN_COS_CALM_WITH_EN = 0.40, 0.30
SOFT_TEST_S = (1.0, 6.0)
SCENE_TARGET_S, SCENE_PAD_RANGE = 12.0, (2.0, 5.0)  # scene mixes of 10-14 s
GATE_RETENTION = 0.30
GATE_MAX_CER_LOSS = 0.05
GATE_MIN_COS_M7 = 0.60
GATE_NEUTRAL_SHIFT = 0.05


# --- small helpers ----------------------------------------------------------------------------------------------------
def semitones(f0: Any, base: Any) -> float | None:
    """Pitch difference in semitones (``12 log2(f0 / base)``), None when either is missing."""
    a, b = num(f0), num(base)
    return 12 * math.log2(a / b) if a and b and a > 0 and b > 0 else None


def signed_retention(source_delta: Any, target_delta: Any, direction: int) -> float | None:
    """``retention`` for a hop whose intended change goes ``direction`` (+1 up, -1 down in arousal)."""
    s, t = num(source_delta), num(target_delta)
    return None if s is None or t is None else retention(direction * s, direction * t)


def diff(a: Any, b: Any) -> float | None:
    x, y = num(a), num(b)
    return None if x is None or y is None else x - y


def arm_ref_kind(arm: str, kind: str) -> str | None:
    """The reference kind an arm clones on a line kind (None: the arm does not run there; ``M7_calm`` is calm)."""
    if arm == "A_vec":
        return "A_vec_soft" if kind == "soft" else "A_vec_expr"
    if arm == "A_audio":
        return None if kind == "soft" else "A_audio_expr"
    return None


def ref_direction(kind: str) -> int:
    return int(REF_KINDS[kind]["direction"])


# --- stage 0: plan ----------------------------------------------------------------------------------------------------
def pick_soft_line(character: Mapping[str, Any], cues: Sequence[Mapping[str, Any]],
                   measured: Mapping[int, Mapping[str, Any]] | None = None) -> dict[str, Any] | None:
    """The soft test line of a character: the first of 0B's ``soft_cues`` whose Russian text is clean, of
    ``SOFT_TEST_S`` length and not part of a test line, a reference or the calm centroid. Its English arousal comes
    from 0B's measurement cache when there, else from the speaker's median plus the stored delta."""
    by_index = {int(c["index"]): c for c in cues}
    used = {int(t["index"]) for t in character["tests"]}
    used |= {int(p["index"]) for ref in character["refs"].values() for p in ref.get("pieces") or []}
    used |= {int(i) for i in character["speaker_calm_centroid"].get("cues") or []}
    for soft in character.get("soft_cues") or []:
        cue = by_index.get(int(soft["index"]))
        if cue is None or int(soft["index"]) in used or not cue.get("clean_ru"):
            continue
        if not SOFT_TEST_S[0] <= float(cue["duration_s"]) <= SOFT_TEST_S[1]:
            continue
        seen = (measured or {}).get(int(soft["index"])) or {}
        base = num((character.get("baseline") or {}).get("median_arousal"))
        delta = num(seen.get("delta_arousal")) if seen else num(soft.get("delta_arousal"))
        arousal = num(seen.get("arousal")) if seen else (None if base is None or delta is None else base + delta)
        return {"index": int(cue["index"]), "source_index": cue.get("source_index"), "start_s": cue["start_s"],
                "end_s": cue["end_s"], "duration_s": cue["duration_s"], "text_en": cue.get("text_en") or soft["text_en"],
                "text_ru": cue["text_ru"], "arousal": arousal, "delta_arousal": delta,
                "f0_median_hz": num(seen.get("f0_median_hz")), "voiced_ratio": soft.get("voiced_ratio"),
                "kind": "soft"}
    return None


def emo_audio_choice(expr: Mapping[str, Any], flags: Callable[[Path], list[str]]) -> dict[str, Any]:
    """The expressive scene clip for ``A_audio_expr``: the raw clip when it has no audio defect (no separation
    artifacts), else the separated vocals."""
    raw, vocals = expr.get("wav_raw"), expr.get("wav_vocals")
    raw_flags = flags(Path(raw)) if raw and Path(raw).is_file() else ["missing"]
    if not raw_flags or not vocals:
        return {"wav": raw, "source": "raw", "raw_flags": raw_flags}
    return {"wav": vocals, "source": "vocals", "raw_flags": raw_flags}


def m7_calm_ref(character: Mapping[str, Any], xvoice_0b: Mapping[str, Any] | None) -> dict[str, Any]:
    """The ``M7_calm`` Russian reference: the production clip, else Wave 0B's calm X-Voice pick."""
    m7 = character.get("m7_ref") or {}
    if m7.get("exists") and Path(str(m7.get("wav"))).is_file():
        return {"wav": m7["wav"], "text": m7["text"], "source": "production"}
    calm = (((xvoice_0b or {}).get("characters") or {}).get(character["id"]) or {}).get("ru_refs", {}) \
        .get("calm_default")
    if calm and Path(calm["wav"]).is_file():
        return {"wav": calm["wav"], "text": calm["text"], "source": "w0b_calm_default"}
    raise ValueError(f"{character['id']}: no calm Russian reference (no production clip, no 0B calm pick)")


def stage_plan(out_dir: Path, selection_path: Path, character_ids: Sequence[str], scorer: Any, force: bool = False,
               prepare: Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]] = production_lines
               ) -> dict[str, Any]:
    """Stage 0: the characters of 0B's selection with their references and test lines (+ a soft line)."""
    path = out_dir / "plan.json"
    if path.is_file() and not force:
        log.info("plan: %s exists, kept", path)
        return load_json(path)
    selection = load_json(selection_path)
    xv0b_path = selection_path.parent / "xvoice.json"
    xvoice_0b = load_json(xv0b_path) if xv0b_path.is_file() else None
    found = {c["id"]: c for c in selection["characters"]}
    missing = [cid for cid in character_ids if cid not in found]
    if missing:
        raise ValueError(f"not in {selection_path}: {', '.join(missing)}")
    plan: dict[str, Any] = {"selection": str(selection_path), "neutral_text": selection["neutral_text"],
                            "characters": []}
    for cid in character_ids:
        character = found[cid]
        show = Show(character["show"], character["show_title"], Path(character["episode"]))
        cues, _ = load_cues(show.path)
        cache = selection_path.parent / f"measure_{show.key}.json"
        measured = {int(c["index"]): c for c in load_json(cache)} if cache.is_file() else {}
        soft = pick_soft_line(character, cues, measured)
        lines = [dict(t) for t in character["tests"]]
        if soft is not None:
            prepared, _ = prepare(show, [soft], Path(character["refs"]["calm_en"]["wav"]))
            lines.append({**soft, **prepared[0]})
        calm_en = character["refs"]["calm_en"]
        calm_audio, calm_rate = read_span(Path(calm_en["wav"]), 0.0, 1e9)
        emo_audio = emo_audio_choice(character["refs"]["expr_en"], lambda p: scorer.audio_flags(*read_span(p, 0, 1e9)))
        m7 = m7_calm_ref(character, xvoice_0b)
        m7_audio, m7_rate = read_span(Path(m7["wav"]), 0.0, 1e9)
        m7_stats = describe(m7_audio, m7_rate, scorer, m7["text"] or "")
        plan["characters"].append({
            **{k: character[k] for k in ("id", "show", "show_title", "episode", "speaker", "name", "gender",
                                         "baseline", "f5", "speaker_calm_centroid")},
            "calm_en": {"wav": calm_en["wav"], "text_en": calm_en.get("text_en"), "arousal": calm_en.get("arousal"),
                        "f0_median_hz": calm_en.get("f0_median_hz"),
                        "cos_to_calm": cosine(scorer.voice_print(calm_audio, calm_rate),
                                              character["speaker_calm_centroid"]["vector"])},
            "expr_en": {k: character["refs"]["expr_en"].get(k) for k in ("wav", "wav_raw", "wav_vocals", "arousal",
                                                                          "f0_median_hz")},
            "emo_audio": emo_audio, "m7": {**m7, **{k: m7_stats.get(k) for k in ("arousal", "f0_median_hz")}},
            "soft_found": soft is not None, "lines": lines})
    save_json(path, finite(plan))
    return load_json(path)


# --- stage 1: IndexTTS English references -----------------------------------------------------------------------------
def indextts_items(plan: Mapping[str, Any], out_dir: Path) -> list[dict[str, Any]]:
    """Every take of stage 1: characters x ``REF_KINDS`` x ``EN_SEEDS``, all from the character's calm clip."""
    items = []
    for character in plan["characters"]:
        for kind, spec in REF_KINDS.items():
            for seed in EN_SEEDS:
                item: dict[str, Any] = {
                    "id": f"{character['id']}__{kind}__s{seed}", "character": character["id"], "ref_kind": kind,
                    "spk_audio_prompt": character["calm_en"]["wav"], "text": spec["script"], "lang": "EN",
                    "out_wav": str(out_dir / "indextts_en" / character["id"] / f"{kind}__s{seed}.wav"),
                    "seed": seed, "mode": spec["mode"], "emo_alpha": spec["emo_alpha"], "use_random": False}
                if spec["mode"] == "emo_vector":
                    item["emo_vector"] = list(spec["emo_vector"])
                elif spec["mode"] == "emo_audio":
                    item["emo_audio_prompt"] = character["emo_audio"]["wav"]
                items.append(item)
    return items


def run_indextts(items: list[dict[str, Any]], work: Path) -> dict[str, Any]:
    """Run ``research/indextts_exp_worker.py`` in the IndexTTS environment (one model load); its results."""
    if not INDEXTTS_PYTHON.exists() or not (INDEXTTS_REPO / "checkpoints" / "config.yaml").is_file():
        raise SystemExit("models/index-tts/.venv or its checkpoints are missing: set up IndexTTS-2.5 first")
    work.mkdir(parents=True, exist_ok=True)
    job, out = work / "job.json", work / "results.json"
    payload = {"indextts_repo": str(INDEXTTS_REPO.resolve()),
               "model_dir": str((INDEXTTS_REPO / "checkpoints").resolve()), "use_bf16": True,
               "use_qwen_emo": True, "items": items}  # the worker loads QwenEmotion only for emo_text items
    job.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    run_worker(INDEXTTS_EXP, [str(job), str(out)], work / "worker.log", python=INDEXTTS_PYTHON,
               cwd=INDEXTTS_REPO.resolve(), combine_output=True)
    return load_json(out)


def trim_speech(audio: np.ndarray) -> np.ndarray:
    import librosa

    speech, _ = librosa.effects.trim(np.asarray(audio, dtype=np.float32), top_db=40)
    return speech


def score_en_take(item: Mapping[str, Any], character: Mapping[str, Any], scorer: Any) -> dict[str, Any]:
    """One IndexTTS English take: emotion, F0 and its shift from the calm clip (the distortion guard), cosine to
    the calm centroid and to the calm clip, audio defects."""
    entry: dict[str, Any] = {k: item[k] for k in ("id", "character", "ref_kind", "seed", "mode", "emo_alpha")}
    path = Path(item["out_wav"])
    entry["wav"] = str(path)
    if not path.is_file():
        return {**entry, "error": "no take"}
    audio, rate = read_span(path, 0.0, 1e9)
    if not np.isfinite(audio).all():
        return {**entry, "error": "non-finite audio"}
    speech = trim_speech(resample(audio, rate, RATE))
    if len(speech) < RATE // 2:
        return {**entry, "error": "no speech"}
    info = describe(speech, RATE, scorer, str(item["text"]))
    voice = scorer.voice_print(speech, RATE)
    return {**entry, "error": None, "speech_s": round(len(speech) / RATE, 2), **info,
            "f0_shift_vs_calm_st": semitones(info.get("f0_median_hz"), character["calm_en"].get("f0_median_hz")),
            "delta_arousal_vs_calm": diff(info.get("arousal"), character["calm_en"].get("arousal")),
            "cos_to_calm": cosine(voice, character["speaker_calm_centroid"]["vector"]),
            "audio_flags": scorer.audio_flags(speech, RATE), "voice_print": voice}


def pick_en_take(takes: Sequence[Mapping[str, Any]], max_shift: float = MAX_F0_SHIFT_ST) -> dict[str, Any] | None:
    """The cleanest English take of one ``(character, ref_kind)``: usable takes (no error, measured pitch,
    ``MIN_EN_SPEECH_S`` of speech) ranked by tier, then the highest ``cos_to_calm``:
    within the F0 guard and defect-free > within the guard > the smallest |F0 shift| (``guard_ok`` False)."""
    usable = [t for t in takes if not t.get("error") and num(t.get("f0_shift_vs_calm_st")) is not None
              and (num(t.get("speech_s")) or 0.0) >= MIN_EN_SPEECH_S]
    if not usable:
        return None
    guarded = [t for t in usable if abs(t["f0_shift_vs_calm_st"]) <= max_shift]
    for tier in ([t for t in guarded if not t.get("audio_flags")], guarded):
        if tier:
            return {**max(tier, key=lambda t: num(t.get("cos_to_calm")) or -1.0), "guard_ok": True}
    return {**min(usable, key=lambda t: abs(t["f0_shift_vs_calm_st"])), "guard_ok": False}


def stage_indextts(out_dir: Path, plan: Mapping[str, Any], scorer: Any, force: bool = False,
                   runner: Callable[[list[dict[str, Any]], Path], dict[str, Any]] = run_indextts) -> dict[str, Any]:
    """Stage 1: the IndexTTS English references, their scores and the pick per ``(character, ref_kind)``."""
    path = out_dir / "indextts.json"
    if path.is_file() and not force:
        log.info("indextts: %s exists, kept", path)
        return load_json(path)
    items = indextts_items(plan, out_dir)
    todo = [i for i in items if force or not Path(i["out_wav"]).is_file()]
    worker: dict[str, Any] = {"items": []}
    seconds = None
    if todo:
        scorer.close()  # the video memory goes to the IndexTTS worker
        started = time.monotonic()
        worker = runner(todo, out_dir / "indextts_en")
        seconds = round(time.monotonic() - started, 1)
        errors = [r["error"] for r in worker["items"] if r.get("error")]
        if len(errors) == len(todo):
            raise RuntimeError(f"all {len(todo)} IndexTTS takes failed; first error: {errors[0]}")
    results = {r["id"]: r for r in worker["items"]}
    characters = {c["id"]: c for c in plan["characters"]}
    takes = []
    for item in items:
        take = score_en_take(item, characters[item["character"]], scorer)
        if (results.get(item["id"]) or {}).get("error"):
            take["error"] = results[item["id"]]["error"]
        take["worker_seconds"] = (results.get(item["id"]) or {}).get("seconds")
        takes.append(take)
    picks: dict[str, dict[str, Any]] = {}
    for cid in characters:
        picks[cid] = {}
        for kind in REF_KINDS:
            pick = pick_en_take([t for t in takes if t["character"] == cid and t["ref_kind"] == kind])
            picks[cid][kind] = None if pick is None else {k: v for k, v in pick.items() if k != "voice_print"}
            if pick is not None:
                picks[cid][kind]["voice_print"] = pick["voice_print"]
    report = {"scripts": {"expr": EXPR_SCRIPT, "soft": SOFT_SCRIPT}, "ref_kinds": REF_KINDS, "seeds": list(EN_SEEDS),
              "worker": {k: worker.get(k) for k in ("use_qwen_emo", "load_seconds", "peak_vram_allocated_gb",
                                                     "peak_vram_reserved_gb")},
              "wall_seconds": seconds, "takes": [{k: v for k, v in t.items() if k != "voice_print"} for t in takes],
              "picks": picks}
    save_json(path, finite(report))
    return load_json(path)


# --- stage 2: X-Voice Russian references ------------------------------------------------------------------------------
def xvoice_items(plan: Mapping[str, Any], indextts: Mapping[str, Any], out_dir: Path) -> list[dict[str, Any]]:
    """Every take of stage 2: each picked English reference x ``XV_SEEDS``, all saying ``NEUTRAL_TEXT``. The file
    name carries the English seed, so a changed English pick never reuses a stale take."""
    items = []
    for character in plan["characters"]:
        for kind in REF_KINDS:
            pick = indextts["picks"][character["id"]].get(kind)
            if pick is None:
                continue
            for seed in XV_SEEDS:
                name = f"{kind}__en{pick['seed']}__s{seed}"
                items.append({"id": f"{character['id']}__{name}", "character": character["id"], "ref_kind": kind,
                              "condition": kind, "ref_wav": pick["wav"], "text": NEUTRAL_TEXT, "seed": seed,
                              "out_wav": str(out_dir / "xvoice_ru" / character["id"] / f"{name}.wav"),
                              **XV_SETTINGS})
    return items


def score_xvoice_take(item: Mapping[str, Any], character: Mapping[str, Any], en_pick: Mapping[str, Any],
                      scorer: Any) -> dict[str, Any]:
    """One X-Voice take scored as ``stt.ru_samples`` does it (trim, GigaAM CER, cosine to the calm centroid, audio
    defects) plus emotion, the cosine to its English reference and the F0 shift from the calm Russian voice."""
    entry: dict[str, Any] = {k: item[k] for k in ("id", "character", "ref_kind", "seed")}
    path = Path(item["out_wav"])
    entry["wav"] = str(path)
    centroid = np.asarray(character["speaker_calm_centroid"]["vector"], dtype=np.float64)
    one = score_take(path, NEUTRAL_TEXT, scorer.recognizer, scorer.embedder, centroid, manner_of(en_pick)) \
        if path.is_file() else None
    if one is None:
        return {**entry, "error": "no usable take"}
    speech = one.pop("audio")
    trim = path.with_suffix(".trim.wav")
    write_wav(trim, speech, RATE)
    info = describe(speech, RATE, scorer, NEUTRAL_TEXT)
    voice = scorer.voice_print(speech, RATE)
    return {**entry, "error": None, "trim_wav": str(trim), "cer": one["cer"], "speech_s": one["speech_s"],
            "cos_to_calm": one["similarity"], "cos_to_en_ref": cosine(voice, en_pick.get("voice_print")),
            "audio_flags": one["audio_flags"], **info,
            "f0_shift_vs_calm_ru_st": semitones(info.get("f0_median_hz"), character["m7"].get("f0_median_hz")),
            "delta_arousal_vs_calm_ru": diff(info.get("arousal"), character["m7"].get("arousal")),
            "voice_print": voice}


def xvoice_floor(take: Mapping[str, Any], max_shift: float = MAX_F0_SHIFT_ST) -> bool:
    """Understood, of sane length, still the person's voice, and **never** an octave-jumped take."""
    cer, speech = num(take.get("cer")), num(take.get("speech_s"))
    cos_calm, cos_en = num(take.get("cos_to_calm")), num(take.get("cos_to_en_ref"))
    shift = num(take.get("f0_shift_vs_calm_ru_st"))
    if take.get("error") or cer is None or cer > HARD_MAX_CER or speech is None \
            or not HARD_MIN_SPEECH_S <= speech <= HARD_MAX_SPEECH_S or cos_calm is None \
            or num(take.get("arousal")) is None or shift is None or abs(shift) > max_shift:
        return False
    return cos_calm >= XV_MIN_COS_CALM or (cos_en is not None and cos_en >= XV_MIN_COS_EN
                                           and cos_calm >= XV_MIN_COS_CALM_WITH_EN)


def pick_xvoice_take(takes: Sequence[Mapping[str, Any]], target_arousal: float | None, calm_arousal: float | None,
                     direction: int) -> dict[str, Any] | None:
    """Of the takes over ``xvoice_floor`` (defect-free ones first, then those moved from the calm Russian voice in
    the intended ``direction``) the one whose arousal is nearest to ``target_arousal`` (the English reference's);
    takes within ``MANNER_TIE`` are tied and the one nearest to the calm voice wins. None: no take passes."""
    usable = [dict(t) for t in takes if xvoice_floor(t)]
    usable = [t for t in usable if not t.get("audio_flags")] or usable
    if calm_arousal is not None:
        usable = [t for t in usable if direction * (t["arousal"] - calm_arousal) > 0] or usable
    if not usable:
        return None

    def distance(take: Mapping[str, Any]) -> float:
        return abs(take["arousal"] - target_arousal) if target_arousal is not None \
            else -direction * float(take["arousal"])

    best = min(distance(t) for t in usable)
    return max((t for t in usable if distance(t) <= best + MANNER_TIE), key=lambda t: t["cos_to_calm"])


def stage_xvoice(out_dir: Path, plan: Mapping[str, Any], indextts: Mapping[str, Any], scorer: Any,
                 force: bool = False, runner: Callable[[list[dict[str, Any]], Path], list[dict[str, Any]]] = run_xvoice
                 ) -> dict[str, Any]:
    """Stage 2: clean X-Voice takes from the IndexTTS references, their scores and the Russian references."""
    path = out_dir / "xvoice.json"
    if path.is_file() and not force:
        log.info("xvoice: %s exists, kept", path)
        return load_json(path)
    items = xvoice_items(plan, indextts, out_dir)
    todo = [i for i in items if force or not Path(i["out_wav"]).is_file()]
    worker: dict[str, dict[str, Any]] = {}
    seconds = None
    if todo:
        scorer.close()  # the video memory goes to the X-Voice worker
        started = time.monotonic()
        worker = {r["id"]: r for r in runner(todo, out_dir / "xvoice_ru")}
        seconds = round(time.monotonic() - started, 1)
        errors = [r["error"] for r in worker.values() if r.get("error")]
        if len(errors) == len(todo):
            raise RuntimeError(f"all {len(todo)} X-Voice takes failed; first error: {errors[0]}")
    characters = {c["id"]: c for c in plan["characters"]}
    takes = []
    for item in items:
        en_pick = indextts["picks"][item["character"]][item["ref_kind"]]
        take = score_xvoice_take(item, characters[item["character"]], en_pick, scorer)
        if (worker.get(item["id"]) or {}).get("error"):
            take["error"] = worker[item["id"]]["error"]
        takes.append(take)
    refs: dict[str, dict[str, Any]] = {}
    for cid, character in characters.items():
        refs[cid] = {}
        for kind in REF_KINDS:
            en_pick = indextts["picks"][cid].get(kind)
            mine = [t for t in takes if t["character"] == cid and t["ref_kind"] == kind]
            pick = pick_xvoice_take(mine, num((en_pick or {}).get("arousal")), num(character["m7"].get("arousal")),
                                    ref_direction(kind)) if en_pick else None
            if pick is None:
                refs[cid][kind] = None
                continue
            wav = out_dir / "refs_ru" / f"{cid}__{kind}.wav"
            write_wav(wav, finish(read_span(Path(pick["trim_wav"]), 0.0, 1e9)[0]), RATE, subtype="PCM_16")
            write_text_atomic(wav.with_suffix(".txt"), NEUTRAL_TEXT + "\n")
            refs[cid][kind] = {"wav": str(wav), "text": NEUTRAL_TEXT, "take": pick["id"], "seed": pick["seed"],
                               **{k: pick.get(k) for k in ("arousal", "cer", "cos_to_calm", "cos_to_en_ref",
                                                           "f0_median_hz", "f0_shift_vs_calm_ru_st",
                                                           "delta_arousal_vs_calm_ru", "audio_flags",
                                                           "voice_print")}}
    report = {"neutral_text": NEUTRAL_TEXT, "settings": XV_SETTINGS, "seeds": list(XV_SEEDS), "wall_seconds": seconds,
              "takes": [{k: v for k, v in t.items() if k != "voice_print"} for t in takes], "ru_refs": refs}
    save_json(path, finite(report))
    return load_json(path)


# --- stage 3: ESpeech -------------------------------------------------------------------------------------------------
def line_id(character: Mapping[str, Any], line: Mapping[str, Any]) -> str:
    return f"{character['id']}__cue{line['index']}__{line['kind']}"


def f5_jobs(plan: Mapping[str, Any], xvoice: Mapping[str, Any], out_dir: Path, device: str) -> list[dict[str, Any]]:
    """One worker job per settings group: every arm with production attempts and the rescue ladder (``M7_calm`` as
    ``alt_ref`` of the ``A`` arms). An ``A`` arm without a Russian pick falls back to ``M7_calm``
    (``ref_fallback``)."""
    jobs: dict[str, dict[str, Any]] = {}
    for character in plan["characters"]:
        calm = character["m7"]
        settings = {**character["f5"], "device": device, "audio_check": "retry", "attempts": 3, "rescue": True,
                    "rescue_alt_ref": True}
        key = json.dumps(settings, ensure_ascii=False, sort_keys=True)
        job = jobs.setdefault(key, {**settings, "items": []})
        for line in character["lines"]:
            base = line_id(character, line)
            common = {"text": line["tts_text"], "duration": line["f5_duration"], "line": base,
                      "character": character["id"], "cue": line["index"], "kind": line["kind"],
                      **({"listen": line["listen"]} if line.get("listen") else {})}
            for arm in ARMS:
                kind = arm_ref_kind(arm, line["kind"])
                if arm != "M7_calm" and kind is None:
                    continue
                pick = (xvoice["ru_refs"].get(character["id"]) or {}).get(kind) if kind else None
                ref = pick or calm
                alt = {} if arm == "M7_calm" else {"alt_ref_wav": calm["wav"], "alt_ref_text": calm["text"]}
                item_key = f"{base}__{arm}"
                job["items"].append({**common, **alt, "key": item_key, "arm": arm, "ref_kind": kind,
                                     "ref_wav": ref["wav"], "ref_text": ref["text"],
                                     "ref_fallback": arm != "M7_calm" and pick is None,
                                     "out_wav": str(out_dir / "espeech" / arm / f"{item_key}.wav")})
    return list(jobs.values())


def ref_tag(path: str) -> str:
    p = Path(path)
    return f"{p}|{p.stat().st_mtime_ns}|{p.stat().st_size}" if p.is_file() else str(p)


def line_metrics(entry: Mapping[str, Any], m7: Mapping[str, Any], line: Mapping[str, Any]) -> dict[str, Any]:
    """The comparison of one arm's line with ``M7_calm`` on the same line, and the retention of the English one."""
    direction = -1 if line["kind"] == "soft" else 1
    ru_delta = diff(entry.get("arousal"), m7.get("arousal"))
    return {"en_arousal": line.get("arousal"), "en_delta": line.get("delta_arousal"), "ru_delta": ru_delta,
            "retention": signed_retention(line.get("delta_arousal"), ru_delta, direction),
            "f0_shift_vs_m7_st": semitones(entry.get("f0_median_hz"), m7.get("f0_median_hz")),
            "cos_to_m7": cosine(entry.get("voice_print"), m7.get("voice_print")),
            "rescued": bool(entry.get("rescue_step")),
            "fell_back": bool(entry.get("rescue_step") == "alt_ref" or entry.get("ref_fallback"))}


def stage_espeech(out_dir: Path, plan: Mapping[str, Any], xvoice: Mapping[str, Any], scorer: Any,
                  device: str = "cuda", force: bool = False,
                  runner: Callable[[dict[str, Any], Path], list[dict[str, Any]]] = run_f5) -> dict[str, Any]:
    """Stage 3: the arms on the test lines, post-processed and scored; ``espeech.json``."""
    path = out_dir / "espeech.json"
    if path.is_file() and not force:
        log.info("espeech: %s exists, kept", path)
        return load_json(path)
    characters = {c["id"]: c for c in plan["characters"]}
    results: dict[str, dict[str, Any]] = {}
    items: list[dict[str, Any]] = []
    scorer.close()  # the video memory goes to the F5 worker
    started = time.monotonic()
    for n, job in enumerate(f5_jobs(plan, xvoice, out_dir, device)):
        items += job["items"]
        todo = []
        for item in job["items"]:
            out = Path(item["out_wav"])
            out.parent.mkdir(parents=True, exist_ok=True)
            tag = out.with_suffix(".ref_id")
            same = tag.is_file() and tag.read_text(encoding="utf-8").strip() == ref_tag(item["ref_wav"])
            if not force and out.with_suffix(".take.json").is_file() and out.is_file() and same:
                results[item["key"]] = load_json(out.with_suffix(".take.json"))
            else:
                todo.append(item)
        if todo:
            done = {r["key"]: r for r in runner({**job, "items": todo}, out_dir / "espeech" / f"job{n}")}
            results.update(done)
            for item in todo:
                out = Path(item["out_wav"])
                if not (done.get(item["key"]) or {}).get("error") and out.is_file():
                    out.with_suffix(".ref_id").write_text(ref_tag(item["ref_wav"]), encoding="utf-8")
    seconds = round(time.monotonic() - started, 1)
    scored: dict[str, dict[str, Any]] = {}
    for item in items:
        result = results.get(item["key"]) or {"error": "no result from the F5 worker"}
        entry: dict[str, Any] = {k: item.get(k) for k in ("key", "line", "character", "cue", "kind", "arm",
                                                          "ref_kind", "ref_wav", "ref_fallback")}
        entry.update(error=result.get("error"), worker_takes=result.get("takes"),
                     attempts_run=result.get("attempts_run"), rescue_step=result.get("rescue_step"))
        if not entry["error"] and Path(item["out_wav"]).is_file():
            character = characters[item["character"]]
            final = out_dir / "espeech_final" / item["arm"] / f"{item['key']}.wav"
            entry.update(score_line(Path(item["out_wav"]), item, character, scorer, character["f5"]["trim"], final))
        scored[item["key"]] = entry
    lines: list[dict[str, Any]] = []
    for character in plan["characters"]:
        for line in character["lines"]:
            base = line_id(character, line)
            m7 = scored[f"{base}__M7_calm"]
            for arm in ARMS:
                entry = scored.get(f"{base}__{arm}")
                if entry is None:
                    continue
                lines.append({**{k: v for k, v in entry.items() if k != "voice_print"}, "show": character["show"],
                              **line_metrics(entry, m7, line)})
    report = {"arms": list(ARMS), "wall_seconds": seconds, "lines": lines}
    save_json(path, finite(report))
    return load_json(path)


# --- stage 4: listening pack ------------------------------------------------------------------------------------------
def scene_window(start_s: float, end_s: float, voice_s: float, target_s: float = SCENE_TARGET_S,
                 pad_range: tuple[float, float] = SCENE_PAD_RANGE) -> tuple[float, float]:
    """The ``(start, end)`` of a scene mix around a line: as much scene on both sides as makes about ``target_s``
    (the pad kept within ``pad_range``), never before the episode start."""
    span = max(end_s, start_s + voice_s) - start_s
    pad = min(pad_range[1], max(pad_range[0], (target_s - span) / 2))
    return max(0.0, start_s - pad), start_s + span + pad


def _loud_copy(src: Path, dst: Path, lufs: float, finisher: Callable[..., Any] | None, force: bool) -> bool:
    if not src.is_file():
        return False
    if force or not dst.is_file():
        audio, rate = read_span(src, 0.0, 1e9)
        write_wav(dst, to_loudness(resample(audio, rate, RATE), RATE, lufs, finisher), RATE, "PCM_16")
    return True


def stage_listen(out_dir: Path, plan: Mapping[str, Any], indextts: Mapping[str, Any], xvoice: Mapping[str, Any],
                 espeech: Mapping[str, Any], force: bool = False, finisher: Callable[..., Any] | None = None
                 ) -> list[dict[str, Any]]:
    """Stage 4: ``listen/`` (original, arms solo, scene mixes) and ``listen/refs/`` (every hop of every reference);
    writes ``listen_index.md`` and returns the index rows."""
    folder, refs_dir = out_dir / "listen", out_dir / "listen" / "refs"
    by_line: dict[str, dict[str, Any]] = {}
    for line in espeech["lines"]:
        by_line.setdefault(line["line"], {})[line["arm"]] = line
    text = ["# Wave 0C track 1 listening pack (IndexTTS-2.5 -> clean X-Voice -> ESpeech)", "",
            "Per line: the original, every arm solo (-18 LUFS) and a 10-14 s scene mix per arm (-16 LUFS, the "
            "original ducked 12 dB under the Russian line). `M7_calm` is today's voice; `A_vec` clones a Russian "
            "reference made from an IndexTTS emotion-vector reading (expressive or soft by the line); `A_audio` one "
            "made from an IndexTTS reading with the real scene clip as the emotion prompt.", "",
            "Every hop of every reference is in `refs/`: `calm_en` (the character's calm clip) -> `<kind>__indextts_en` "
            "-> `<kind>__xvoice_ru`, and `m7_ru` (today's Russian reference).", ""]
    rows: list[dict[str, Any]] = []
    for character in plan["characters"]:
        cid = character["id"]
        hops = [f"## {character['show_title']} - {character['name']}", "", "References:"]
        if _loud_copy(Path(character["calm_en"]["wav"]), refs_dir / f"{cid}__calm_en.wav", SOLO_LUFS, finisher, force):
            hops.append(f"- calm EN: `refs/{cid}__calm_en.wav`")
        if _loud_copy(Path(character["m7"]["wav"]), refs_dir / f"{cid}__m7_ru.wav", SOLO_LUFS, finisher, force):
            hops.append(f"- M7 RU: `refs/{cid}__m7_ru.wav`")
        for kind in REF_KINDS:
            en = indextts["picks"][cid].get(kind)
            ru = xvoice["ru_refs"].get(cid, {}).get(kind)
            parts = []
            if en and _loud_copy(Path(en["wav"]), refs_dir / f"{cid}__{kind}__indextts_en.wav", SOLO_LUFS, finisher,
                                 force):
                guard = "" if en.get("guard_ok", True) else ", F0 guard FAILED"
                parts.append(f"IndexTTS EN `refs/{cid}__{kind}__indextts_en.wav` "
                             f"(F0 {_fmt(en.get('f0_shift_vs_calm_st'), 1)} st{guard})")
            if ru and _loud_copy(Path(ru["wav"]), refs_dir / f"{cid}__{kind}__xvoice_ru.wav", SOLO_LUFS, finisher,
                                 force):
                parts.append(f"X-Voice RU `refs/{cid}__{kind}__xvoice_ru.wav` "
                             f"(F0 {_fmt(ru.get('f0_shift_vs_calm_ru_st'), 1)} st)")
            hops.append(f"- {kind}: " + (" -> ".join(parts) if parts else "no usable reference"))
        text += [*hops, ""]
        episode_audio = Path(character["episode"]) / "audio.wav"
        for line in character["lines"]:
            base = line_id(character, line)
            row: dict[str, Any] = {"line": base, "show": character["show_title"], "name": character["name"],
                                   "kind": line["kind"], "text_en": line["text_en"], "text_ru": line["text_ru"],
                                   "en_delta": line.get("delta_arousal"), "files": {}}
            original = folder / f"{base}__orig_en.wav"
            if force or not original.is_file():
                audio, rate = read_span(episode_audio, line["start_s"], line["end_s"])
                write_wav(original, to_loudness(resample(audio, rate, RATE), RATE, SOLO_LUFS, finisher), RATE,
                          "PCM_16")
            row["files"]["orig_en"] = original.name
            for arm in ARMS:
                entry = by_line.get(base, {}).get(arm) or {}
                if not entry.get("wav") or not Path(entry["wav"]).is_file():
                    continue
                solo, scene = folder / f"{base}__{arm}.wav", folder / f"{base}__scene_{arm}.wav"
                if force or not (solo.is_file() and scene.is_file()):
                    voice, rate = read_span(Path(entry["wav"]), 0.0, 1e9)
                    voice = to_loudness(resample(voice, rate, RATE), RATE, SOLO_LUFS, finisher)
                    write_wav(solo, voice, RATE, "PCM_16")
                    start, end = scene_window(line["start_s"], line["end_s"], len(voice) / RATE)
                    bed, bed_rate = read_span(episode_audio, start, end)
                    mixed, _ = scene_mix(resample(bed, bed_rate, RATE), voice, line["start_s"] - start, RATE,
                                         duck_db=DUCK_DB)
                    write_wav(scene, to_loudness(mixed, RATE, SCENE_LUFS, finisher), RATE, "PCM_16")
                row["files"][arm] = solo.name
                row["files"][f"scene_{arm}"] = scene.name
                row[f"{arm}_note"] = "fallback to M7" if entry.get("fell_back") else ""
            rows.append(row)
            text += [f"### {row['kind']} (`{base}`)", "", f"- EN: {row['text_en']}", f"- RU: {row['text_ru']}",
                     f"- arousal vs the speaker's usual: {_fmt(row['en_delta'], 3)}",
                     f"- original: `{row['files']['orig_en']}`"]
            for arm in ARMS:
                if arm in row["files"]:
                    note = f" ({row[f'{arm}_note']})" if row.get(f"{arm}_note") else ""
                    text.append(f"- {arm}{note}: scene `{row['files'][f'scene_{arm}']}`, solo `{row['files'][arm]}`")
            text.append("")
    folder.mkdir(parents=True, exist_ok=True)
    write_text_atomic(folder / "listen_index.md", "\n".join(text) + "\n")
    return rows


# --- stage 5: report --------------------------------------------------------------------------------------------------
def summarize_arms(lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per arm on a group of lines: arousal and its difference from ``M7_calm``, retention (sum of Russian over sum
    of English differences, signed by the line kind), F0 shift and cosine to ``M7_calm``, CER, stress, defects."""
    out: dict[str, Any] = {}
    for arm in ARMS:
        mine = [line for line in lines if line["arm"] == arm]
        good = [line for line in mine if not line.get("error")]
        if not mine:
            continue
        direction = -1 if all(line.get("kind") == "soft" for line in mine) else 1
        pairs = [(line["en_delta"], line["ru_delta"]) for line in good
                 if num(line.get("en_delta")) is not None and num(line.get("ru_delta")) is not None]
        shifts = [abs(s) for s in (num(g.get("f0_shift_vs_m7_st")) for g in good) if s is not None]
        out[arm] = {
            "lines": len(mine), "errors": len(mine) - len(good), "arousal": mean(g.get("arousal") for g in good),
            "delta_vs_m7": mean(g.get("ru_delta") for g in good), "en_delta": mean(g.get("en_delta") for g in good),
            "retention": signed_retention(sum(a for a, _ in pairs), sum(b for _, b in pairs), direction)
            if pairs else None,
            "f0_shift_vs_m7_st": mean(g.get("f0_shift_vs_m7_st") for g in good),
            "max_abs_f0_shift_st": max(shifts) if shifts else None,
            "cos_to_centroid": mean(g.get("cos_to_centroid") for g in good),
            "cos_to_m7": mean(g.get("cos_to_m7") for g in good), "cer": mean(g.get("cer") for g in good),
            "stress_checked": sum(int(g.get("stress_checked") or 0) for g in good),
            "stress_wrong": sum(int(g.get("stress_wrong") or 0) for g in good),
            "stress_unaligned": sum(int(g.get("stress_unaligned") or 0) for g in good),
            "text_flagged": sum(bool(g.get("retry_flags")) for g in good),
            "audio_flagged": sum(bool(g.get("audio_flags")) for g in good),
            "rescue_rate": mean(float(bool(g.get("rescued"))) for g in good),
            "fallback_rate": mean(float(bool(g.get("fell_back"))) for g in good)}
    return out


def hop_rows(plan: Mapping[str, Any], indextts: Mapping[str, Any], xvoice: Mapping[str, Any],
             espeech: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Per ``(character, ref_kind)`` the four hops ``calm_en -> IndexTTS EN -> X-Voice RU -> ESpeech RU``: the
    arousal difference from the calm voice at each hop (calm EN clip; the M7 Russian reference; ``M7_calm`` on the
    same lines), the share kept from hop to hop, the F0 shift and the cosine to the calm centroid (timbre decay)."""
    rows: list[dict[str, Any]] = []
    for character in plan["characters"]:
        cid = character["id"]
        for kind in REF_KINDS:
            direction = ref_direction(kind)
            en = indextts["picks"][cid].get(kind) or {}
            ru = (xvoice["ru_refs"].get(cid) or {}).get(kind) or {}
            mine = [line for line in espeech["lines"] if line["character"] == cid and line.get("ref_kind") == kind
                    and not line.get("error") and not line.get("fell_back")
                    and line["kind"] in (("soft",) if direction < 0 else ("expressive",))]
            en_delta = en.get("delta_arousal_vs_calm")
            ru_delta = ru.get("delta_arousal_vs_calm_ru")
            es_delta = mean(line.get("ru_delta") for line in mine)
            rows.append({
                "character": cid, "name": character["name"], "show": character["show"], "ref_kind": kind,
                "direction": direction, "espeech_lines": len(mine),
                "arousal": {"calm_en": character["calm_en"].get("arousal"), "indextts_en": en.get("arousal"),
                            "xvoice_ru": ru.get("arousal"), "espeech_ru": mean(line.get("arousal") for line in mine)},
                "delta": {"indextts_en": en_delta, "xvoice_ru": ru_delta, "espeech_ru": es_delta},
                "retention": {"xvoice": signed_retention(en_delta, ru_delta, direction),
                              "espeech": signed_retention(ru_delta, es_delta, direction),
                              "end_to_end": signed_retention(en_delta, es_delta, direction)},
                "f0_shift_st": {"indextts_en": en.get("f0_shift_vs_calm_st"),
                                "xvoice_ru": ru.get("f0_shift_vs_calm_ru_st"),
                                "espeech_ru": mean(line.get("f0_shift_vs_m7_st") for line in mine)},
                "cos_to_calm": {"calm_en": character["calm_en"].get("cos_to_calm"), "indextts_en": en.get("cos_to_calm"),
                                "xvoice_ru": ru.get("cos_to_calm"),
                                "espeech_ru": mean(line.get("cos_to_centroid") for line in mine)},
                "en_guard_ok": en.get("guard_ok") if en else None, "has_ru_ref": bool(ru)})
    return rows


def summarize_hops(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The hop table averaged per reference kind (over characters)."""
    out: dict[str, Any] = {}
    for kind in REF_KINDS:
        mine = [r for r in rows if r["ref_kind"] == kind]
        if not mine:
            continue
        out[kind] = {group: {hop: mean(r[group].get(hop) for r in mine) for hop in mine[0][group]}
                     for group in ("arousal", "delta", "retention", "f0_shift_st", "cos_to_calm")}
        out[kind]["characters"] = len(mine)
        out[kind]["with_ru_ref"] = sum(bool(r["has_ru_ref"]) for r in mine)
    return out


def checks(by_kind: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Indicative checks per ``A`` arm (the ear decides): retention on expressive lines, no octave jump, CER not
    worse than ``M7_calm`` by more than ``GATE_MAX_CER_LOSS``, timbre close to ``M7_calm``, neutral lines barely
    shifted; and on the soft line that ``A_vec`` goes down in arousal."""
    expressive, neutral, soft = (by_kind.get(k) or {} for k in KINDS)
    m7_cer = num((expressive.get("M7_calm") or {}).get("cer"))
    out: dict[str, Any] = {}
    for arm in ("A_vec", "A_audio"):
        e, n = expressive.get(arm) or {}, neutral.get(arm) or {}
        cer = num(e.get("cer"))
        found = {"retention": e.get("retention"), "max_abs_f0_shift_st": e.get("max_abs_f0_shift_st"),
                 "cer": cer, "cos_to_m7": e.get("cos_to_m7"), "neutral_shift": n.get("delta_vs_m7")}
        tests = {
            "retention_ok": None if num(e.get("retention")) is None else e["retention"] >= GATE_RETENTION,
            "no_octave_jump": None if num(e.get("max_abs_f0_shift_st")) is None
            else e["max_abs_f0_shift_st"] <= MAX_F0_SHIFT_ST,
            "cer_ok": None if cer is None or m7_cer is None else cer <= m7_cer + GATE_MAX_CER_LOSS,
            "timbre_ok": None if num(e.get("cos_to_m7")) is None else e["cos_to_m7"] >= GATE_MIN_COS_M7,
            "neutral_ok": None if num(n.get("delta_vs_m7")) is None else abs(n["delta_vs_m7"]) <= GATE_NEUTRAL_SHIFT}
        if arm == "A_vec":
            delta = num((soft.get(arm) or {}).get("delta_vs_m7"))
            tests["soft_goes_down"] = None if delta is None else delta < 0
        verdict = "not measured" if all(v is None for v in tests.values()) else \
            "pass" if all(v is not False for v in tests.values()) else "fail"
        out[arm] = {**found, "checks": tests, "verdict": verdict}
    return {"arms": out, "thresholds": {"retention": GATE_RETENTION, "max_f0_shift_st": MAX_F0_SHIFT_ST,
                                        "cer_loss": GATE_MAX_CER_LOSS, "cos_to_m7": GATE_MIN_COS_M7,
                                        "neutral_shift": GATE_NEUTRAL_SHIFT}}


def build_report(plan: Mapping[str, Any], indextts: Mapping[str, Any], xvoice: Mapping[str, Any],
                 espeech: Mapping[str, Any]) -> dict[str, Any]:
    lines = espeech["lines"]
    by_kind = {kind: summarize_arms([line for line in lines if line["kind"] == kind]) for kind in KINDS}
    shows: dict[str, Any] = {}
    for show in sorted({c["show"] for c in plan["characters"]}):
        mine = [line for line in lines if line["show"] == show]
        shows[show] = {kind: summarize_arms([line for line in mine if line["kind"] == kind]) for kind in KINDS}
    rows = hop_rows(plan, indextts, xvoice, espeech)
    strip = lambda d: {k: v for k, v in d.items() if k != "voice_print"} if d else d  # noqa: E731
    return {"neutral_text": plan["neutral_text"], "scripts": indextts.get("scripts"), "ref_kinds": REF_KINDS,
            "xvoice_settings": XV_SETTINGS,
            "characters": [{"id": c["id"], "name": c["name"], "show": c["show_title"], "gender": c["gender"],
                            "calm_en": c["calm_en"], "m7": c["m7"], "emo_audio": c["emo_audio"],
                            "soft_found": c["soft_found"],
                            "lines": [{k: line.get(k) for k in ("index", "kind", "start_s", "end_s", "text_en",
                                                                "text_ru", "arousal", "delta_arousal")}
                                      for line in c["lines"]]} for c in plan["characters"]],
            "indextts": {"worker": indextts.get("worker"), "wall_seconds": indextts.get("wall_seconds"),
                         "picks": {cid: {k: strip(v) for k, v in picks.items()}
                                   for cid, picks in indextts["picks"].items()},
                         "takes": indextts["takes"]},
            "xvoice": {"wall_seconds": xvoice.get("wall_seconds"),
                       "ru_refs": {cid: {k: strip(v) for k, v in refs.items()} for cid, refs in xvoice["ru_refs"].items()},
                       "takes_total": len(xvoice["takes"]),
                       "takes_usable": sum(not t.get("error") for t in xvoice["takes"]),
                       "takes_over_floor": sum(xvoice_floor(t) for t in xvoice["takes"]),
                       "takes_octave_jump": sum(abs(num(t.get("f0_shift_vs_calm_ru_st")) or 0.0) > MAX_F0_SHIFT_ST
                                                for t in xvoice["takes"])},
            "espeech_wall_seconds": espeech.get("wall_seconds"),
            "arms": {"all": by_kind, **shows}, "hops": rows, "hops_by_kind": summarize_hops(rows),
            "checks": checks(by_kind)}


def render_markdown(report: Mapping[str, Any]) -> str:
    """``report_0c_indextts.md``: the tables."""
    yes = {True: "yes", False: "NO", None: "-"}
    out = ["# M8 Wave 0C track 1: IndexTTS-2.5 -> clean X-Voice -> ESpeech", "",
           f"X-Voice text in every take: \"{report['neutral_text']}\"; X-Voice settings: "
           + ", ".join(f"{k}={v}" for k, v in report["xvoice_settings"].items()) + ".", "",
           "Arousal is `audeering` (about 0..1). F0 shifts are in semitones (12 = one octave; Wave 0B's broken "
           f"references were +13..+15). The distortion guard is |shift| <= {MAX_F0_SHIFT_ST} st.", "",
           "## 1. Characters and lines", ""]
    out += _table(["show", "character", "sex", "calm EN arousal", "calm EN F0", "M7 RU F0", "emotion clip", "soft line"],
                  ([c["show"], c["name"], c["gender"] or "-", _fmt(c["calm_en"].get("arousal"), 3),
                    _fmt(c["calm_en"].get("f0_median_hz"), 0), _fmt(c["m7"].get("f0_median_hz"), 0),
                    c["emo_audio"]["source"], yes[c["soft_found"]]] for c in report["characters"]))
    out += _table(["character", "kind", "span, s", "delta", "EN", "RU"],
                  ([c["name"], line["kind"], f"{line['start_s']:.1f}-{line['end_s']:.1f}",
                    _fmt(line["delta_arousal"], 3), line["text_en"], line["text_ru"]]
                   for c in report["characters"] for line in c["lines"]))
    worker = report["indextts"].get("worker") or {}
    out += ["## 2. IndexTTS-2.5 English references (picked seed)", "",
            f"Peak video memory: {_fmt(worker.get('peak_vram_allocated_gb'), 2)} GB allocated, "
            f"{_fmt(worker.get('peak_vram_reserved_gb'), 2)} GB reserved; model load "
            f"{_fmt(worker.get('load_seconds'), 0)} s; stage {_fmt(report['indextts'].get('wall_seconds'), 0)} s.", ""]
    names = {c["id"]: c["name"] for c in report["characters"]}
    out += _table(["character", "kind", "seed", "arousal", "delta vs calm", "F0 shift", "guard", "cos calm",
                   "defects"],
                  ([names.get(cid, cid), kind, str((p or {}).get("seed", "-")), _fmt((p or {}).get("arousal"), 3),
                    _fmt((p or {}).get("delta_arousal_vs_calm"), 3), _fmt((p or {}).get("f0_shift_vs_calm_st"), 1),
                    yes[(p or {}).get("guard_ok")], _fmt((p or {}).get("cos_to_calm"), 2),
                    ", ".join((p or {}).get("audio_flags") or []) or "-"]
                   for cid, picks in report["indextts"]["picks"].items() for kind, p in picks.items()))
    xv = report["xvoice"]
    out += ["## 3. Clean X-Voice Russian references", "",
            f"{xv['takes_total']} takes, {xv['takes_usable']} usable, {xv['takes_over_floor']} over the floor, "
            f"{xv['takes_octave_jump']} beyond the F0 guard; stage {_fmt(xv.get('wall_seconds'), 0)} s.", ""]
    out += _table(["character", "kind", "arousal", "delta vs M7 ref", "F0 shift vs M7 ref", "CER", "cos calm",
                   "cos EN ref"],
                  ([names.get(cid, cid), kind, _fmt((r or {}).get("arousal"), 3),
                    _fmt((r or {}).get("delta_arousal_vs_calm_ru"), 3), _fmt((r or {}).get("f0_shift_vs_calm_ru_st"), 1),
                    _fmt((r or {}).get("cer"), 3), _fmt((r or {}).get("cos_to_calm"), 2),
                    _fmt((r or {}).get("cos_to_en_ref"), 2)] if r else [names.get(cid, cid), kind, "no pick", "-",
                                                                        "-", "-", "-", "-"]
                   for cid, refs in xv["ru_refs"].items() for kind, r in refs.items()))
    out += ["## 4. ESpeech arms on the held-out lines", ""]
    for show, kinds in report["arms"].items():
        out += [f"### {show}", ""]
        for kind in KINDS:
            arms = kinds.get(kind) or {}
            if not arms:
                continue
            out += [f"{kind.capitalize()} lines:", ""]
            out += _table(["arm", "lines", "arousal", "delta vs M7", "retention", "F0 vs M7, st", "max abs F0",
                           "cos M7", "cos centroid", "CER", "stress wrong/checked", "unaligned", "text flags",
                           "defects", "rescue", "fallback"],
                          ([arm, str(a["lines"]), _fmt(a["arousal"], 3), _fmt(a["delta_vs_m7"], 3),
                            _fmt(a["retention"], percent=True), _fmt(a["f0_shift_vs_m7_st"], 1),
                            _fmt(a["max_abs_f0_shift_st"], 1), _fmt(a["cos_to_m7"], 2), _fmt(a["cos_to_centroid"], 2),
                            _fmt(a["cer"], 3), f"{a['stress_wrong']}/{a['stress_checked']}", str(a["stress_unaligned"]),
                            str(a["text_flagged"]), str(a["audio_flagged"]), _fmt(a["rescue_rate"], percent=True),
                            _fmt(a["fallback_rate"], percent=True)] for arm, a in arms.items()))
    out += ["## 5. Hop by hop: calm EN -> IndexTTS EN -> X-Voice RU -> ESpeech RU", "",
            "Delta: arousal difference from the calm voice at that hop. Kept: share of the previous hop's difference "
            "(soft references count a drop as kept). Cos: cosine to the calm voice centroid (timbre decay).", ""]
    out += _table(["character", "kind", "delta EN", "delta X-Voice", "delta ESpeech", "kept X-Voice", "kept ESpeech",
                   "kept end to end", "F0 EN/XV/ES, st", "cos calm EN/IdxEN/XV/ES"],
                  ([r["name"], r["ref_kind"], _fmt(r["delta"]["indextts_en"], 3), _fmt(r["delta"]["xvoice_ru"], 3),
                    _fmt(r["delta"]["espeech_ru"], 3), _fmt(r["retention"]["xvoice"], percent=True),
                    _fmt(r["retention"]["espeech"], percent=True), _fmt(r["retention"]["end_to_end"], percent=True),
                    "/".join(_fmt(r["f0_shift_st"][h], 1) for h in ("indextts_en", "xvoice_ru", "espeech_ru")),
                    "/".join(_fmt(r["cos_to_calm"][h], 2) for h in ("calm_en", "indextts_en", "xvoice_ru",
                                                                     "espeech_ru"))]
                   for r in report["hops"]))
    out += ["Averaged per reference kind:", ""]
    out += _table(["kind", "characters", "with RU ref", "kept X-Voice", "kept ESpeech", "kept end to end",
                   "F0 EN/XV/ES, st", "cos calm EN/IdxEN/XV/ES"],
                  ([kind, str(h["characters"]), str(h["with_ru_ref"]), _fmt(h["retention"]["xvoice"], percent=True),
                    _fmt(h["retention"]["espeech"], percent=True), _fmt(h["retention"]["end_to_end"], percent=True),
                    "/".join(_fmt(h["f0_shift_st"][x], 1) for x in ("indextts_en", "xvoice_ru", "espeech_ru")),
                    "/".join(_fmt(h["cos_to_calm"][x], 2) for x in ("calm_en", "indextts_en", "xvoice_ru",
                                                                     "espeech_ru"))]
                   for kind, h in report["hops_by_kind"].items()))
    out += ["## 6. Checks (indicative; the listening decides)", ""]
    for arm, found in report["checks"]["arms"].items():
        out += [f"- `{arm}`: **{found['verdict']}** - retention {_fmt(found['retention'], percent=True)}, max |F0| "
                f"{_fmt(found['max_abs_f0_shift_st'], 1)} st, CER {_fmt(found['cer'], 3)}, cos M7 "
                f"{_fmt(found['cos_to_m7'], 2)}, neutral shift {_fmt(found['neutral_shift'], 3)}; "
                + ", ".join(f"{name} {yes[value]}" for name, value in found["checks"].items())]
    return "\n".join(out) + "\n"


def stage_report(out_dir: Path, plan: Mapping[str, Any], indextts: Mapping[str, Any], xvoice: Mapping[str, Any],
                 espeech: Mapping[str, Any]) -> dict[str, Any]:
    report = finite(build_report(plan, indextts, xvoice, espeech))
    save_json(out_dir / "report_0c_indextts.json", report)
    write_text_atomic(out_dir / "report_0c_indextts.md", render_markdown(report))
    return report


# --- CLI --------------------------------------------------------------------------------------------------------------
def dry_run(selection_path: Path, character_ids: Sequence[str], out_dir: Path) -> list[str]:
    """What a run would do, from the files only (no model, nothing written); problems start with ``MISSING``."""
    lines = [f"out dir: {out_dir} ({'exists' if out_dir.exists() else 'will be created'})"]
    checks_ = [(INDEXTTS_PYTHON, "models/index-tts/.venv"),
               (INDEXTTS_REPO / "checkpoints" / "config.yaml", "models/index-tts/checkpoints/config.yaml"),
               (REPO_ROOT / XVOICE_EXP.env / "bin" / "python", XVOICE_EXP.env),
               (REPO_ROOT / "f5_env" / "bin" / "python", "f5_env"), (REPO_ROOT / "models" / "X-Voice", "models/X-Voice")]
    lines += [f"{'ok' if path.exists() else 'MISSING'}: {name}" for path, name in checks_]
    if not selection_path.is_file():
        return [*lines, f"MISSING: {selection_path}"]
    selection = load_json(selection_path)
    found = {c["id"]: c for c in selection["characters"]}
    xv0b = selection_path.parent / "xvoice.json"
    xvoice_0b = load_json(xv0b) if xv0b.is_file() else None
    lines.append(f"ok: {selection_path} ({len(found)} characters)")
    lines_total = 0
    for cid in character_ids:
        character = found.get(cid)
        if character is None:
            lines.append(f"MISSING: character {cid} not in the selection")
            continue
        expr = character["refs"]["expr_en"]
        wanted = {"calm_en": character["refs"]["calm_en"]["wav"], "expr_en_raw": expr.get("wav_raw"),
                  "expr_en_vocals": expr.get("wav_vocals"),
                  "episode audio": str(Path(character["episode"]) / "audio.wav")}
        gone = [name for name, p in wanted.items() if not p or not Path(p).is_file()]
        if "expr_en_raw" in gone and "expr_en_vocals" not in gone:
            gone.remove("expr_en_raw")
        elif "expr_en_vocals" in gone and "expr_en_raw" not in gone:
            gone.remove("expr_en_vocals")
        try:
            m7 = m7_calm_ref(character, xvoice_0b)
            m7_note = m7["source"]
        except ValueError:
            gone.append("M7 calm reference")
            m7_note = "-"
        soft = None
        if Path(character["episode"]).is_dir():
            cues, _ = load_cues(Path(character["episode"]))
            soft = pick_soft_line(character, cues)
        tests = len(character["tests"]) + (soft is not None)
        lines_total += tests
        status = f"MISSING: {cid}: {', '.join(gone)}" if gone else f"ok: {cid}"
        lines.append(f"{status} ({character['gender']}, M7 ref {m7_note}; {len(character['tests'])} test lines + "
                     + (f"soft cue {soft['index']} \"{soft['text_ru']}\"" if soft else "no clean soft line") + ")")
    people = len(character_ids)
    en = people * len(REF_KINDS) * len(EN_SEEDS)
    xv = people * len(REF_KINDS) * len(XV_SEEDS)
    lines.append(f"plan: {people} characters; IndexTTS {people} x {len(REF_KINDS)} refs x {len(EN_SEEDS)} seeds = "
                 f"{en} takes; X-Voice {xv} takes (denoise_ref=False, cfg_strength=2.5); ESpeech {lines_total} lines "
                 f"x up to {len(ARMS)} arms (A_audio skips the soft line)")
    for name in ("plan.json", "indextts.json", "xvoice.json", "espeech.json", "report_0c_indextts.json"):
        lines.append(f"stage file {name}: {'exists (kept unless --force)' if (out_dir / name).is_file() else 'to do'}")
    return lines


class Scorer0C(Scorer):
    """Wave 0B's scorer plus the production acoustic defect check."""

    def audio_flags(self, audio: np.ndarray, rate: int) -> list[str]:
        from voiceover.audio_quality import check_audio_quality

        return list(check_audio_quality(np.asarray(audio, dtype=np.float32), rate).retry_flags)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "output" / "exp_m8_w0" / "w0c_indextts")
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--characters", nargs="+", default=list(DEFAULT_CHARACTERS))
    parser.add_argument("--stop-after", choices=("plan", "indextts", "xvoice", "espeech"), help="stop after this stage")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs and print the plan, write nothing")
    parser.add_argument("--force", action="store_true", help="redo the stages whose results exist")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out_dir, selection = args.out_dir.resolve(), args.selection.resolve()
    if args.dry_run:
        lines = dry_run(selection, args.characters, out_dir)
        print("\n".join(lines))
        return 1 if any(line.startswith("MISSING") for line in lines) else 0
    scorer = Scorer0C(args.device)
    try:
        plan = stage_plan(out_dir, selection, args.characters, scorer, args.force)
        if args.stop_after == "plan":
            return 0
        indextts = stage_indextts(out_dir, plan, scorer, args.force)
        if args.stop_after == "indextts":
            return 0
        xvoice = stage_xvoice(out_dir, plan, indextts, scorer, args.force)
        if args.stop_after == "xvoice":
            return 0
        espeech = stage_espeech(out_dir, plan, xvoice, scorer, args.device, args.force)
        if args.stop_after == "espeech":
            return 0
    finally:
        scorer.close()
    stage_listen(out_dir, plan, indextts, xvoice, espeech, args.force)
    report = stage_report(out_dir, plan, indextts, xvoice, espeech)
    log.info("checks: %s; report %s, listening pack %s",
             {arm: found["verdict"] for arm, found in report["checks"]["arms"].items()},
             out_dir / "report_0c_indextts.md", out_dir / "listen" / "listen_index.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
