"""Milestone 8, Wave 0K: fixed rematch and hybrid showdown (every proven 0I / 0J failure fixed, 4 clean arms).

    subs_env/bin/python -m research.exp_m8_w0k_showdown
        [--selection output/exp_m8_w0/w0d_blind/scenes_selection.json]
        [--out-dir output/exp_m8_w0/w0k_showdown]
        [--w0d-dir output/exp_m8_w0/w0d_blind] [--w0g-dir output/exp_m8_w0/w0g_ref_factory]
        [--zonos3-repo ~/subs_voiceover_shared/tmp_zonos3/repo]
        [--zonos3-python ~/subs_voiceover_shared/tmp_zonos3/repo/.venv/bin/python]
        [--device cuda] [--seed 42] [--stop-after refs|probe|full|score|pack] [--dry-run] [--force]

Arms against ``M7_calm`` on Wave 0J's 12 lines (8 pack scenes + 4 homograph lines):

* ``K1`` (``K1_Z3_ESpeech_v2``): ESpeech from a calibrated ZONOS3-Mini reference in the hero's voice (single-axis
  controls, speaker CFG 1.35, emotion-matched scripts, a strict usable gate with an F0 limit, -23 LUFS; no usable
  clip = ``M7_calm`` passthrough, never a broken fallback).
* ``K2``: the probe winner of ``K2a_FE_psola`` (FlowEdit 2.0 from a PSOLA pitch-matched studio donor take) and
  ``K2b_FE_samehero`` (FlowEdit 2.0 from ``K1``'s take, ZONOS3 ``neu`` as the source condition).
* ``K3``: the probe winner of ``K3a_ESpeech_inpaint`` (F5 ``edit_mask`` inpainting of a pause-bounded climax span
  inside ``M7_calm``; ``K3a_roundtrip_ctrl`` = weight 0) and ``K3b_Z3_patch_v2`` (ZONOS3 speech edit of the same span,
  crossfades centred in the pauses); only on the 5 angry / excited scenes.
* ``K4`` (``K4_M7_pause_dyn``, CPU): the raw ``M7_calm`` take with its natural pauses (edge trim only) and the
  production voice-dynamics curve against the scene's original audio.

The neutral scene is an explicit ``M7_calm`` passthrough on K1-K3 (``passthrough: true``). ESpeech runs in
``f5_env`` (``research.w0k_ode_worker``), ZONOS3-Mini in its venv (``research.w0j_zonos3_worker``); scoring here with
one ``Scorer0C`` closed before every worker run.

Stages (each kept when its file is there; ``--force`` redoes them): ``refs.json`` (ZONOS3 factory + PSOLA donors),
``probe.json`` (3 signal scenes, winners), ``full.json`` (12 lines), ``score.json`` + ``report_0k.{json,md}``,
``pack.json`` + ``blind_pack/`` (an older pack is renamed, never removed). ``--dry-run`` reads the inputs and prints
the plan: no model is loaded, nothing is written.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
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
from research import exp_m8_w0i_flowedit as w0i
from research import exp_m8_w0j_zonos3 as w0j
from stt.runner import REPO_ROOT, WorkerSpec, load_json, run_worker
from utils.atomic_io import write_text_atomic

log = logging.getLogger("research.exp_m8_w0k_showdown")

STAGES: tuple[str, ...] = ("refs", "probe", "full", "score", "pack")
DEFAULT_OUT = REPO_ROOT / "output" / "exp_m8_w0" / "w0k_showdown"
ODE_WORKER = WorkerSpec("f5_env", "research.w0k_ode_worker", "0K ODE worker")
ODE_WORKER_FILE = REPO_ROOT / "research" / "w0k_ode_worker.py"
DIALOGS_DIR = w0g.DEFAULT_DONORS_DIR  # models/dialogs_ru_raw (metadata.csv + wavs/)
SEED = w0g.ESPEECH_SEED  # 1001
M7_ARM = w0g.M7_ARM
HOMOGRAPH_ID = w0g.HOMOGRAPH_ID

# --- lines ---
HERO_EMOTIONS: dict[str, tuple[str, ...]] = {
    "superman__S02_Perry_White": ("angry",), "survivor__S13_Rick_Devens": ("angry", "excited"),
    "tar__S03_Leslie": ("angry", "excited", "sad"), "survivor__S04_Genevieve_Mushaluk": ("sad",)}
LOUD = ("angry", "excited")
PROBE_SCENES: tuple[str, ...] = ("g08_tar_leslie_angry_c800", "g17_survivor_rick_excited_c869",
                                 "g13_survivor_genevieve_sad_c15")
K3_SCENES: tuple[str, ...] = ("g04_superman_perry_angry_c291", "g16_survivor_rick_angry_c784",
                              "g08_tar_leslie_angry_c800", "g17_survivor_rick_excited_c869",
                              "g10_tar_leslie_excited_c687")
PACK_SCENES = w0j.PACK_SCENES

# --- stage 1: calibrated ZONOS3 factory ---
STYLES: dict[str, tuple[str, dict[str, float]]] = {
    "neu": ("neu", {}),
    "angry_12": ("angry", {"emotions.angry": 1.2}), "angry_16": ("angry", {"emotions.angry": 1.6}),
    "excited_10": ("excited", {"mood.arousal": 1.0}), "excited_14": ("excited", {"mood.arousal": 1.4}),
    "sad_20": ("sad", {"emotions.sad": 2.0, "mood.arousal": -1.0}),
    "sad_25": ("sad", {"emotions.sad": 2.5, "mood.arousal": -1.5})}
REF_SEEDS: tuple[int, ...] = (1001, 1002)
REF_STEER: dict[str, float] = {"steer_onset_seconds": 1.5, "steer_ramp_seconds": 1.0, "steer_hold": 0.35}
REF_REQUEST_EXTRA: dict[str, float] = {"speaker_cfg_scale": 1.35}
SCRIPTS: dict[str, str] = {
    "neu": "Вчера вечером мы долго разговаривали о дороге, планах на неделю и спокойной работе.",
    "angry": "Хватит уже спорить! Ты прекрасно знаешь, что сделал, и сейчас всё исправишь.",
    "excited": "Да ладно, неужели получилось! Смотри быстрее, это просто невероятный шанс!",
    "sad": "Мне так жаль, что всё вышло именно так... Иногда просто нет сил идти дальше."}
REF_LUFS = -23.0
REF_MAX_CER, REF_MIN_COS, REF_MAX_S = 0.15, 0.40, w0j.REF_MAX_S  # 12 s
F0_LIMITS: dict[str, tuple[float | None, float | None]] = {
    "angry": (None, 4.0), "excited": (None, 4.0), "sad": (-4.0, 3.0), "neu": (-4.0, 3.0)}
GAP_WEIGHT, GAP_CAP = 0.5, 0.4
REF_RULES: dict[str, str] = {
    "usable": (f"no error, no acoustic defect, CER <= {REF_MAX_CER}, cos_hero >= {REF_MIN_COS}, seconds <= "
               f"{REF_MAX_S}, F0 shift vs the hero's calm_ru_wav (parselmouth median) within {F0_LIMITS}"),
    "neu": "usable, highest cos_hero",
    "angry/excited": (f"usable, highest cos_hero + {GAP_WEIGHT} x clamp(arousal - neu arousal, 0, {GAP_CAP}) "
                      "(neu = the picked neu clip, else the hero's calm_ru_wav)"),
    "sad": "usable, lowest arousal",
    "fallback": "no usable clip: picked None, fallback M7_calm (the line is a passthrough), rejections recorded"}

# --- stage 1: PSOLA donors ---
PSOLA_MAX_ST = 8.0
PSOLA_FLOOR, PSOLA_CEIL = 75.0, 600.0
SAD_SPEAKER: dict[str, str] = {"male": "D", "female": "M"}
SAD_SECONDS = (4.0, 9.5)
SAD_CANDIDATES = 6

# --- arms ---
K1 = "K1_Z3_ESpeech_v2"
K2A_SRC = "K2a_src_psola"  # intermediate: ESpeech from the PSOLA donor take (FlowEdit source, upper bound)
K2A, K2B = "K2a_FE_psola", "K2b_FE_samehero"
K3A, K3A_CTRL, K3B = "K3a_ESpeech_inpaint", "K3a_roundtrip_ctrl", "K3b_Z3_patch_v2"
K4 = "K4_M7_pause_dyn"
TRIMMED_ARMS: tuple[str, ...] = (K1, K2A_SRC, K2A, K2B)  # raw ESpeech takes: production trim before scoring
PROBE_ARMS: tuple[str, ...] = (K1, K2A_SRC, K2A, K2B, K3A, K3A_CTRL, K3B, K4)
FINAL_ARMS: tuple[str, ...] = ("K1", "K2", "K3", "K4")
FE_PARAMS: dict[str, Any] = {"t_start": 0.05, "t_stop": 0.85, "n_avg": 2, "n_avg_steps": 8, "cfg_src": 2.0,
                             "cfg_tar": 2.0}
INPAINT_PARAMS: dict[str, Any] = {"weight": 0.85, "t_decay_start": 0.55, "t_decay_end": 0.85, "feather_frames": 3,
                                  "cfg": 2.0}
PATCH_CONTROLS: dict[str, dict[str, float]] = {"angry": {"emotions.angry": 1.5}, "excited": {"mood.arousal": 1.2}}
PATCH_STEER: dict[str, float] = {"steer_onset_seconds": 0.45, "steer_ramp_seconds": 0.35, "steer_hold": 0.25}

# --- pause-pair detector ---
PAUSE_DB = 25.0
PAUSE_MIN_S = 0.030
PAUSE_MARGIN_S = 0.15
SPAN_RANGE_S = (0.35, 1.35)
EDGE_WIN_S = 0.10

# --- K4 ---
K4_SLACK_S = 0.3
K4_DYNAMICS: dict[str, float] = {"min_gain_db": -2.0, "max_gain_db": 2.0, "strength": 0.6, "smooth_s": 0.30}

# --- selection ---
SEL_MAX_CER = 0.05
SEL_MIN_SHIFT = 0.02  # audible, non-trivial arousal move toward the line's emotion (vs M7_calm)
SEL_MIN_COS_M7 = 0.80
SELECTION_RULES: dict[str, str] = {
    "K2": (f"K2a vs K2b over {list(PROBE_SCENES)}: tier 0 = every take made, 0 defects, median CER <= {SEL_MAX_CER}, "
           f"median emotion shift >= {SEL_MIN_SHIFT} (arousal vs M7, sign flipped on sad); then highest median "
           "cos_hero; then K2a first"),
    "K3": (f"K3a vs K3b over the loud probe scenes: tier 0 = every take made, 0 defects, median CER <= {SEL_MAX_CER}, "
           f"median cos_M7 >= {SEL_MIN_COS_M7}, median arousal gain vs M7 > 0; then smallest median "
           "edge_f0_jump_st; then K3a first")}

# --- score / pack ---
OVERFLOW_TOL_S = w0cf.OVERFLOW_TOL_S
PACK_MAX_CER, PACK_MAX_DEFECT_LINES, PACK_MIN_COS = 0.10, 1, 0.25
ARM_DESCRIPTIONS: dict[str, str] = {
    M7_ARM: "production: calm Russian reference -> ESpeech",
    "K1": "ESpeech from a calibrated ZONOS3-Mini acted reference in the hero's voice",
    "K2": "FlowEdit 2.0: an emotional ESpeech take edited toward the hero's calm reference",
    "K3": "production take with its pause-bounded climax re-performed (inpaint or speech edit)",
    "K4": "production take with natural pauses and the original's loudness contour",
}
EXTRA_LEAK_WORDS: tuple[str, ...] = ("0K", "K1", "K2", "K3", "K4", "K2a", "K2b", "K3a", "K3b", "PSOLA", "inpaint",
                                     "ZONOS", "ZONOS3", "Z3", "Zyphra", "FlowEdit", "pause_dyn", "steer", "donor")

Runner = Callable[[Mapping[str, Any], Path], dict[str, Any]]
save_json = w0j.save_json
num = w0b.num
med = w0b.median
semitones = w0ci.semitones
diff = w0ci.diff


def overlaps(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def line_emotion(line: Mapping[str, Any]) -> str | None:
    """The emotion a line is acted with: the scene's (angry / excited / sad), the hero's first for the homograph
    line, None for a neutral scene (passthrough)."""
    emotion = str(line["line_emotion"])
    if emotion == "homograph":
        return HERO_EMOTIONS[line["hero"]][0]
    return emotion if emotion in ("angry", "excited", "sad") else None


def hero_styles(hero: str) -> list[str]:
    return [s for s, (emo, _) in STYLES.items() if emo == "neu" or emo in HERO_EMOTIONS[hero]]


def line_item(line: Mapping[str, Any]) -> dict[str, Any]:
    return {"text": line["text"], "listen": list(line.get("listen") or []), "window_s": line["window_s"]}


# --- audio helpers ---------------------------------------------------------------------------------------------------
def write_ref(audio: np.ndarray, rate: int, text: str, out: Path, finisher: Callable[..., Any] | None = None
              ) -> dict[str, Any]:
    """An ESpeech reference: 24 kHz mono at ``REF_LUFS`` (production finishing), fades + 1 s of silence
    (``stt.ru_samples.finish``), the plain script beside it."""
    from stt.ru_samples import RATE, finish

    ref = finish(w0b.to_loudness(w0b.resample(audio, rate, RATE), RATE, REF_LUFS, finisher), RATE)
    w0b.write_wav(out, ref, RATE, subtype="PCM_16")
    write_text_atomic(out.with_suffix(".txt"), text + "\n")
    return {"wav": str(out), "text": text, **w0f.loudness(out)}


def praat_median_f0(snd: Any) -> float | None:
    from parselmouth.praat import call

    pitch = call(snd, "To Pitch", 0.0, PSOLA_FLOOR, PSOLA_CEIL)
    value = call(pitch, "Get quantile", 0.0, 0.0, 0.5, "Hertz")
    return float(value) if value and math.isfinite(value) and value > 0 else None


def psola_shift(audio: np.ndarray, rate: int, delta_st: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Formant-preserving PSOLA (Praat ``Change gender``: formant ratio 1, pitch range 1, duration 1): the median F0
    moved by ``delta_st``."""
    import parselmouth
    from parselmouth.praat import call

    snd = parselmouth.Sound(np.asarray(audio, dtype=np.float64), sampling_frequency=rate)
    src_f0 = praat_median_f0(snd)
    if src_f0 is None:
        raise ValueError("no voiced frames for PSOLA")
    target = src_f0 * 2 ** (delta_st / 12)
    out = call(snd, "Change gender", PSOLA_FLOOR, PSOLA_CEIL, 1.0, target, 1.0, 1.0)
    shifted = np.asarray(out.values, dtype=np.float64).mean(axis=0).astype(np.float32)
    return shifted, {"src_f0_hz": round(src_f0, 2), "target_f0_hz": round(target, 2), "delta_st": round(delta_st, 3),
                     "src_samples": len(audio), "out_samples": len(shifted)}


def psola_ref(src: Path, text: str, delta_st: float, out: Path, finisher: Callable[..., Any] | None
              ) -> dict[str, Any]:
    """A PSOLA-shifted reference written as ``write_ref``; its median F0 measured again (accuracy)."""
    audio, rate = w0b.read_span(src, 0.0, 1e9)
    shifted, info = psola_shift(audio, rate, delta_st)
    ref = write_ref(shifted, rate, text, out, finisher)
    post = w0i.f0_median(out)
    return {"source": str(src), **info, **ref, "post_f0_hz": post,
            "post_error_st": semitones(post, info["target_f0_hz"])}


def frame_db(audio: np.ndarray, rate: int) -> np.ndarray:
    return w0j.frame_rms_db(audio, rate)


def locate_pause_climax(wav: Path) -> dict[str, Any]:
    """The climax span bounded by two silence pauses of a take (10 ms frames): pauses = runs of frames below
    ``peak - PAUSE_DB`` lasting >= ``PAUSE_MIN_S`` whose centre is >= ``PAUSE_MARGIN_S`` from either end; the span
    joins two pause centres, lasts ``SPAN_RANGE_S`` and has the highest mean speech energy. Without such a pair:
    Wave 0J's loudest window snapped to local dips (``edges_in_silence`` false)."""
    audio, rate = w0b.read_span(wav, 0.0, 1e9)
    db = frame_db(audio, rate)
    step, n = 0.010, len(db)
    if n == 0:
        raise ValueError(f"{wav}: empty take")
    silent = db < float(db.max()) - PAUSE_DB
    pauses: list[dict[str, float]] = []
    k = 0
    while k < n:
        if not silent[k]:
            k += 1
            continue
        j = k
        while j < n and silent[j]:
            j += 1
        start, end = k * step, j * step
        centre = (start + end) / 2
        if end - start >= PAUSE_MIN_S - 1e-9 and PAUSE_MARGIN_S <= centre <= n * step - PAUSE_MARGIN_S:
            pauses.append({"start_s": round(start, 3), "end_s": round(end, 3), "centre_s": round(centre, 3)})
        k = j
    energy = np.power(10.0, db / 10.0)
    best: tuple[float, int, int] | None = None
    for i, p in enumerate(pauses):
        for q in pauses[i + 1:]:
            seconds = q["centre_s"] - p["centre_s"]
            if not SPAN_RANGE_S[0] <= seconds <= SPAN_RANGE_S[1]:
                continue
            lo, hi = int(round(p["centre_s"] / step)), int(round(q["centre_s"] / step))
            score = float(energy[lo:hi].mean())
            if best is None or score > best[0]:
                best = (score, lo, hi)
    take_s = round(len(audio) / rate, 3)
    if best is None:
        span = w0j.locate_climax(wav)
        log.warning("pause span: no pause pair in %s; Wave 0J loudest-window fallback %.2f-%.2f s", wav.name,
                    span["start_s"], span["end_s"])
        return {"start_s": span["start_s"], "end_s": span["end_s"], "seconds": span["seconds"],
                "edges_in_silence": False, "method": "fallback_local_dip", "pauses": pauses, "take_seconds": take_s}
    score, lo, hi = best
    return {"start_s": round(lo * step, 3), "end_s": round(hi * step, 3), "seconds": round((hi - lo) * step, 3),
            "edges_in_silence": True, "method": "pause_pair", "mean_db": round(10 * math.log10(max(score, 1e-12)), 2),
            "take_peak_db": round(float(db.max()), 2), "pauses": pauses, "take_seconds": take_s}


def edge_f0_jumps(wav: Path, edges: Sequence[float], win: float = EDGE_WIN_S) -> list[float | None]:
    """Per splice edge: median F0 of the ``win`` after minus the ``win`` before, in semitones (None when either
    side is unvoiced)."""
    import parselmouth

    audio, rate = w0b.read_span(wav, 0.0, 1e9)
    pitch = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=rate).to_pitch_ac(
        time_step=0.01, pitch_floor=60.0, pitch_ceiling=700.0)
    xs, f0 = np.asarray(pitch.xs()), np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    out: list[float | None] = []
    for e in edges:
        before = f0[(xs >= e - win) & (xs < e) & (f0 > 0)]
        after = f0[(xs > e) & (xs <= e + win) & (f0 > 0)]
        out.append(round(12 * math.log2(float(np.median(after)) / float(np.median(before))), 3)
                   if before.size and after.size else None)
    return out


def max_abs(values: Iterable[Any]) -> float | None:
    vals = [abs(v) for v in (num(x) for x in values) if v is not None]
    return round(max(vals), 3) if vals else None


def audio_digest(path: Path) -> str:
    audio, rate = w0b.read_span(path, 0.0, 1e9)
    return hashlib.sha1(np.round(audio, 4).astype(np.float32).tobytes() + str(rate).encode()).hexdigest()


# --- K4: natural pauses + dynamics (CPU) -----------------------------------------------------------------------------
def m7_raw(line: Mapping[str, Any], w0d_dir: Path, w0g_dir: Path) -> Path | None:
    """The untrimmed ``M7_calm`` take of a line: 0D's ``espeech/M7_calm`` for a scene, 0G's for a homograph line."""
    lk = line["line_key"]
    name = f"{lk}__{M7_ARM}.wav"
    cands = ([w0d_dir / "espeech" / M7_ARM / name] if line["scene"]
             else [w0g_dir / "espeech" / name, w0g_dir / "espeech" / "raw" / name])
    return next((p for p in cands if p.is_file()), None)


def dynamics_reference(line: Mapping[str, Any], character: Mapping[str, Any], prep: Mapping[str, Any],
                       w0d_dir: Path, seconds: float, rate: int) -> tuple[np.ndarray | None, str]:
    """The original audio under the line (episode ``audio.wav`` at the window onset; 0D ``orig.wav`` otherwise)."""
    if not line["scene"]:
        return None, "no scene (homograph line)"
    scene = prep["scenes"][line["scene"]]
    onset = float(scene["win_start"]) + float(scene["onset_s"])
    episode = Path(str(character.get("episode") or "")) / "audio.wav"
    if episode.is_file():
        ref, ref_rate = w0b.read_span(episode, onset, onset + seconds)
        note = "episode audio.wav"
    else:
        orig = w0d_dir / "pack_src" / line["scene"] / "orig.wav"
        if not orig.is_file():
            return None, "no original audio"
        ref, ref_rate = w0b.read_span(orig, float(scene["onset_s"]), float(scene["onset_s"]) + seconds)
        note = "0D orig.wav"
    return w0b.resample(ref, ref_rate, rate), note


def make_k4(line: Mapping[str, Any], character: Mapping[str, Any], prep: Mapping[str, Any], w0d_dir: Path,
            w0g_dir: Path, out: Path) -> dict[str, Any]:
    """``K4_M7_pause_dyn``: edge trim only on the raw take (natural pauses kept; the trimmed take when the raw one
    overruns ``window_s + K4_SLACK_S``), then ``stt.mix.voice_dynamics_curve`` against the original."""
    from stt.mix import apply_dynamics_curve, voice_dynamics_curve
    from voiceover.engine import trim_edges

    final = w0h.m7_source(line, w0d_dir, w0g_dir, {})
    raw = m7_raw(line, w0d_dir, w0g_dir)
    trim = character["f5"].get("trim") or {}
    rec: dict[str, Any] = {"raw": str(raw) if raw else None, "m7": str(final) if final else None}
    voice: np.ndarray | None = None
    if raw is not None:
        audio, rate = w0b.read_span(raw, 0.0, 1e9)
        data, edge_ms = trim_edges(audio[:, None], rate, dbfs=float(trim.get("edge_dbfs", -40.0)),
                                   pad_ms=int(trim.get("edge_pad_ms", 30)))
        voice = np.ascontiguousarray(data[:, 0], dtype=np.float32)
        rec.update(source="raw_edge_trim", edge_trimmed_ms=edge_ms, raw_seconds=round(len(voice) / rate, 3))
        if len(voice) / rate > float(line["window_s"]) + K4_SLACK_S:
            voice = None
            rec["overflow_fallback"] = True
    if voice is None:
        if final is None or not final.is_file():
            raise FileNotFoundError(f"{line['line_key']}: no M7_calm take")
        voice, rate = w0b.read_span(final, 0.0, 1e9)
        rec["source"] = "m7_final"
    ref, note = dynamics_reference(line, character, prep, w0d_dir, len(voice) / rate, rate)
    curve = voice_dynamics_curve(voice, ref, rate, **K4_DYNAMICS) if ref is not None and ref.size else None
    out_audio = voice.copy()
    if curve is not None:
        apply_dynamics_curve(out_audio, curve)
    gains = curve[1] if curve is not None else np.zeros(1)
    rec["dynamics"] = {"reference": note, "applied": curve is not None, **K4_DYNAMICS,
                       "gain_db_min": round(float(gains.min()), 2), "gain_db_max": round(float(gains.max()), 2),
                       "gain_db_median": round(float(np.median(gains)), 2)}
    w0b.write_wav(out, out_audio, rate, subtype="FLOAT")
    rec.update(wav=str(out), seconds=round(len(out_audio) / rate, 3),
               identical_to_m7=bool(final and final.is_file() and audio_digest(out) == audio_digest(final)))
    return rec


# --- stage 1: refs ---------------------------------------------------------------------------------------------------
def ref_items(out_dir: Path, characters: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for hero in HERO_EMOTIONS:
        for style in hero_styles(hero):
            emotion, controls = STYLES[style]
            for seed in REF_SEEDS:
                key = f"{hero}__{style}__s{seed}"
                items.append({"key": key, "mode": "generate", "hero": hero, "style": style, "emotion": emotion,
                              "seed": seed, "text": SCRIPTS[emotion], "language": "ru", "controls": dict(controls),
                              **(REF_STEER if controls else {}), "request_extra": dict(REF_REQUEST_EXTRA),
                              "ref_wav": str(characters[hero]["calm_ru_wav"]),
                              "out_wav": str(out_dir / "refs" / "raw" / f"{key}.wav")})
    return items


def ref_problems(clip: Mapping[str, Any]) -> list[str]:
    """Why a clip is not usable (empty = usable)."""
    if clip.get("error"):
        return [f"error: {clip['error']}"]
    out = []
    if clip.get("audio_flags"):
        out.append(f"defects {clip['audio_flags']}")
    cer, cos, sec, shift = (num(clip.get(k)) for k in ("cer", "cos_hero", "seconds", "f0_shift_st"))
    if cer is None or cer > REF_MAX_CER:
        out.append(f"CER {cer} > {REF_MAX_CER}")
    if cos is None or cos < REF_MIN_COS:
        out.append(f"cos_hero {cos} < {REF_MIN_COS}")
    if sec is None or sec > REF_MAX_S:
        out.append(f"seconds {sec} > {REF_MAX_S}")
    lo, hi = F0_LIMITS[clip["emotion"]]
    if shift is None:
        out.append("no F0")
    elif (lo is not None and shift < lo) or (hi is not None and shift > hi):
        out.append(f"F0 shift {shift:+.2f} st outside [{lo}, {hi}]")
    return out


def pick_hero_refs(clips: Sequence[dict[str, Any]], hero: str, base_arousal: float | None) -> dict[str, Any]:
    """Per emotion of the hero (and ``neu``) the best usable clip by ``REF_RULES``, or ``picked: None``."""
    def rank_list(cands: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{"key": c["key"], "usable": c["usable"], "problems": c["problems"], "score": c.get("pick_score")}
                for c in cands]

    picks: dict[str, Any] = {}
    neu_cands = [c for c in clips if c["emotion"] == "neu"]
    for c in neu_cands:
        c["pick_score"] = num(c.get("cos_hero"))
    usable = [c for c in neu_cands if c["usable"]]
    neu = max(usable, key=lambda c: (c["pick_score"] or -9.0, c["key"])) if usable else None
    picks["neu"] = (neu, rank_list(neu_cands))
    neu_arousal = num((neu or {}).get("arousal")) if neu else base_arousal
    for emotion in HERO_EMOTIONS[hero]:
        cands = [c for c in clips if c["emotion"] == emotion]
        for c in cands:
            gap = diff(c.get("arousal"), neu_arousal)
            c["arousal_gap"] = None if gap is None else round(gap, 4)
            if emotion == "sad":
                c["pick_score"] = None if num(c.get("arousal")) is None else -float(c["arousal"])
            else:
                c["pick_score"] = round((num(c.get("cos_hero")) or 0.0)
                                        + GAP_WEIGHT * min(max(gap or 0.0, 0.0), GAP_CAP), 4)
        usable = [c for c in cands if c["usable"]]
        best = max(usable, key=lambda c: (c["pick_score"] if c["pick_score"] is not None else -9.0, c["key"])) \
            if usable else None
        picks[emotion] = (best, rank_list(cands))
    return picks


PICK_KEYS = ("key", "style", "seed", "controls", "cer", "cos_hero", "arousal", "arousal_gap", "giga_angry",
             "giga_sad", "voiced_ratio", "f0_pm_hz", "f0_shift_st", "seconds", "audio_flags", "lufs")


def sad_candidates(sex: str, dialogs_dir: Path = DIALOGS_DIR) -> list[dict[str, Any]]:
    """Clean studio ``sad`` clips of the sex's Dialogs speaker present on disk (``metadata.csv``)."""
    meta = dialogs_dir / "metadata.csv"
    if not meta.is_file():
        return []
    out = []
    with meta.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="|", quoting=csv.QUOTE_NONE):
            wav = dialogs_dir / str(row.get("audio_path") or "")
            try:
                seconds: float | None = float(row.get("duration") or "")
            except ValueError:
                seconds = None
            if (row.get("emotion") == "sad" and row.get("speaker_id") == SAD_SPEAKER[sex] and wav.is_file()
                    and seconds is not None and SAD_SECONDS[0] <= seconds <= SAD_SECONDS[1]):
                out.append({"wav": str(wav), "text": str(row.get("text") or "").strip(), "seconds": seconds})
    return sorted(out, key=lambda r: r["wav"])[:SAD_CANDIDATES]


def build_psola(out_dir: Path, characters: Mapping[str, Mapping[str, Any]], scorer: Any,
                finisher: Callable[..., Any] | None = None) -> dict[str, Any]:
    """Per hero Wave 0I's donor pair (``w0i.plan_donors``), calm and energetic clips shifted by one
    ``delta_st = 12 log2(hero_f0 / donor_calm_f0)`` (clamped to +-``PSOLA_MAX_ST``); for heroes with sad lines the
    calmest clean Dialogs ``sad`` clip and its speaker's calm clip shifted the same way."""
    folder = out_dir / "refs" / "psola"
    plan = w0i.plan_donors(characters, load_json(w0i.MANIFEST))
    out: dict[str, Any] = {}
    for hero, pair in plan.items():
        rec: dict[str, Any] = {k: pair.get(k) for k in ("donor_id", "sex", "hero_f0_hz", "rule", "manifest_gap",
                                                        "donor_calm_wav", "donor_ener_wav")}
        try:
            hero_f0 = num(pair.get("hero_f0_hz")) or w0i.f0_median(Path(characters[hero]["calm_ru_wav"]))
            donor_f0 = w0i.f0_median(Path(pair["donor_calm_wav"]))
            raw_delta = semitones(hero_f0, donor_f0) or 0.0
            delta = max(-PSOLA_MAX_ST, min(PSOLA_MAX_ST, raw_delta))
            rec.update(hero_f0_hz=hero_f0, donor_f0_calm_hz=donor_f0, delta_raw_st=round(raw_delta, 3),
                       delta_st=round(delta, 3), clamped=abs(raw_delta) > PSOLA_MAX_ST)
            rec["calm"] = psola_ref(Path(pair["donor_calm_wav"]), pair["donor_calm_text"], delta,
                                    folder / f"{hero}__calm.wav", finisher)
            rec["calm"]["post_vs_hero_st"] = semitones(rec["calm"]["post_f0_hz"], hero_f0)
            rec["ener"] = psola_ref(Path(pair["donor_ener_wav"]), pair["donor_ener_text"], delta,
                                    folder / f"{hero}__ener.wav", finisher)
            if "sad" in HERO_EMOTIONS[hero]:
                rec["sad"] = build_sad(hero, str(pair["sex"]), hero_f0, folder, scorer, finisher)
        except Exception as exc:  # noqa: BLE001 - recorded; the hero's K2a lines become passthroughs
            rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
            log.warning("psola: %s failed: %s", hero, rec["error"])
        out[hero] = rec
    return out


def build_sad(hero: str, sex: str, hero_f0: float | None, folder: Path, scorer: Any,
              finisher: Callable[..., Any] | None) -> dict[str, Any]:
    cands = sad_candidates(sex)
    calm_id = w0g.LOCAL_ENERGETIC[sex]
    calm_wav = w0g.LOCAL_DONORS_DIR / f"{calm_id}.wav"
    calm_text = w0i.read_text(calm_wav.with_suffix(".txt"))
    if not cands or not calm_wav.is_file() or not calm_text:
        return {"error": f"no clean sad clip of speaker {SAD_SPEAKER[sex]} or no calm clip {calm_wav}"}
    for c in cands:
        audio, rate = w0b.read_span(Path(c["wav"]), 0.0, 1e9)
        c["arousal"] = num(w0b.describe(audio, rate, scorer, c["text"]).get("arousal"))
    best = min(cands, key=lambda c: (c["arousal"] if c["arousal"] is not None else 9.0, c["wav"]))
    speaker_f0 = w0i.f0_median(calm_wav)
    raw_delta = semitones(hero_f0, speaker_f0) or 0.0
    delta = max(-PSOLA_MAX_ST, min(PSOLA_MAX_ST, raw_delta))
    clip = psola_ref(Path(best["wav"]), best["text"], delta, folder / f"{hero}__sad.wav", finisher)
    calm = psola_ref(calm_wav, calm_text, delta, folder / f"{hero}__sad_calm.wav", finisher)
    calm["post_vs_hero_st"] = semitones(calm["post_f0_hz"], hero_f0)
    return {"speaker": SAD_SPEAKER[sex], "calm_id": calm_id, "speaker_f0_calm_hz": speaker_f0,
            "delta_raw_st": round(raw_delta, 3), "delta_st": round(delta, 3), "clip": clip, "calm": calm,
            "candidates": cands}


def stage_refs(out_dir: Path, characters: Mapping[str, Mapping[str, Any]], z3: w0j.Zonos3Env, scorer: Any,
               device: str = "cuda", force: bool = False, runner: Runner | None = None,
               finisher: Callable[..., Any] | None = None) -> dict[str, Any]:
    path = out_dir / "refs.json"
    if path.is_file() and not force:
        log.info("refs: %s exists, kept", path)
        return load_json(path)
    items = ref_items(out_dir, characters)
    scorer.close()  # the video memory goes to ZONOS3
    results = w0j.synth_batch(z3.base_job(device), items, out_dir / "refs" / "work", force, runner or z3.runner())
    heroes: dict[str, Any] = {}
    prints: dict[str, Any] = {}
    for hero in HERO_EMOTIONS:
        heroes[hero], prints[hero] = w0g.hero_baseline(characters[hero], scorer)
        heroes[hero]["f0_pm_hz"] = w0i.f0_median(Path(characters[hero]["calm_ru_wav"]))
    clips: list[dict[str, Any]] = []
    for item in items:
        rec = results.get(item["key"]) or {"error": "no result from the worker"}
        clip: dict[str, Any] = {k: item[k] for k in ("key", "hero", "style", "emotion", "seed", "controls")}
        clip.update(raw=item["out_wav"], error=rec.get("error"), worker=w0j.worker_view(rec))
        raw = Path(item["out_wav"])
        if not clip["error"] and raw.is_file():
            try:
                hero = item["hero"]
                clip.update(w0j.score_clip(raw, SCRIPTS[item["emotion"]], characters[hero], prints[hero], scorer))
                clip["f0_pm_hz"] = w0i.f0_median(raw)
                clip["f0_shift_st"] = semitones(clip["f0_pm_hz"], heroes[hero]["f0_pm_hz"])
            except Exception as exc:  # noqa: BLE001 - recorded, the clip is not picked
                clip["error"] = f"{type(exc).__name__}: {exc}"[:300]
        elif not clip["error"]:
            clip["error"] = "no take"
        clip["problems"] = ref_problems(clip)
        clip["usable"] = not clip["problems"]
        clips.append(clip)
    picks: dict[str, Any] = {}
    for hero in HERO_EMOTIONS:
        mine = [c for c in clips if c["hero"] == hero]
        picks[hero] = {}
        for emotion, (best, cands) in pick_hero_refs(mine, hero, num(heroes[hero].get("arousal"))).items():
            if best is None:
                picks[hero][emotion] = {"picked": None, "fallback": M7_ARM, "candidates": cands}
                log.warning("refs: %s %s: no usable clip, M7_calm fallback", hero, emotion)
                continue
            ref = write_ref(*w0b.read_span(Path(best["raw"]), 0.0, 1e9), SCRIPTS[emotion],
                            out_dir / "refs" / "espeech" / f"{best['key']}.wav", finisher)
            best["picked_as"] = emotion
            picks[hero][emotion] = {"picked": best["key"], "fallback": None, "candidates": cands,
                                    **{k: best.get(k) for k in PICK_KEYS}, "ref_wav": ref["wav"],
                                    "ref_text": ref["text"],
                                    "ref_level": {k: ref.get(k) for k in ("seconds", "rms_dbfs", "lufs", "peak")}}
    psola = build_psola(out_dir, characters, scorer, finisher)
    save_json(path, {"styles": {s: {"emotion": e, "controls": c} for s, (e, c) in STYLES.items()},
                     "seeds": REF_SEEDS, "steer": REF_STEER, "request_extra": REF_REQUEST_EXTRA, "scripts": SCRIPTS,
                     "ref_lufs": REF_LUFS, "rules": REF_RULES, "heroes": heroes, "clips": clips, "picks": picks,
                     "psola": psola, "zonos3_sha": w0g.git_sha(z3.repo)})
    return load_json(path)


# --- takes: planning -------------------------------------------------------------------------------------------------
RefPair = tuple[str, str]


def line_refs(line: Mapping[str, Any], characters: Mapping[str, Mapping[str, Any]], refs: Mapping[str, Any]
              ) -> dict[str, RefPair | None]:
    """The references a line can use: hero calm, ZONOS3 emotion / neu picks, PSOLA source and its calm condition."""
    hero, emotion = line["hero"], line_emotion(line)
    character = characters[hero]
    picks = (refs.get("picks") or {}).get(hero) or {}

    def pick(emo: str | None) -> RefPair | None:
        p = (picks.get(emo) or {}) if emo else {}
        return (p["ref_wav"], p["ref_text"]) if p.get("picked") and p.get("ref_wav") else None

    ps = (refs.get("psola") or {}).get(hero) or {}
    src = calm = None
    if not ps.get("error") and emotion in LOUD and ps.get("ener") and ps.get("calm"):
        src, calm = (ps["ener"]["wav"], ps["ener"]["text"]), (ps["calm"]["wav"], ps["calm"]["text"])
    elif not ps.get("error") and emotion == "sad" and not (ps.get("sad") or {}).get("error") and ps.get("sad"):
        src = (ps["sad"]["clip"]["wav"], ps["sad"]["clip"]["text"])
        calm = (ps["sad"]["calm"]["wav"], ps["sad"]["calm"]["text"])
    return {"hero": (str(character["calm_ru_wav"]), str(character["calm_ru_text"])), "z3_emo": pick(emotion),
            "z3_neu": pick("neu"), "psola_src": src, "psola_calm": calm}


def take_paths(out_dir: Path, lk: str, arm: str) -> dict[str, Path]:
    base = out_dir / "takes"
    return {"raw": base / "raw" / f"{lk}__{arm}.wav", "mel": base / "mel" / f"{lk}__{arm}.pt",
            "final": base / "final" / f"{lk}__{arm}.wav", "full": base / "full_edit" / f"{lk}__{arm}.wav"}


def plan_line(out_dir: Path, line: Mapping[str, Any], characters: Mapping[str, Mapping[str, Any]],
              refs: Mapping[str, Any], job: Mapping[str, Any], arms: Sequence[str], m7: Path | None,
              span: Mapping[str, Any] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """``(ODE worker items, ZONOS3 items, passthrough reasons)`` of one line for the requested arms."""
    lk, emotion = line["line_key"], line_emotion(line)
    r = line_refs(line, characters, refs)
    len_refs = [list(p) for p in r.values() if p is not None]
    common = {"line_key": lk, "hero": line["hero"], "text": line["text"], "duration": float(line["duration"]),
              "seed": SEED, "prefix": job["prefix"], "slack_s": job["slack_s"], "len_refs": len_refs}
    ode: dict[str, dict[str, Any]] = {}
    z3: list[dict[str, Any]] = []
    passthrough: dict[str, str] = {}

    def standard(arm: str, ref: RefPair) -> None:
        p = take_paths(out_dir, lk, arm)
        ode[arm] = {**common, "key": f"{lk}__{arm}", "arm": arm, "mode": "standard", "ref_wav": ref[0],
                    "ref_text": ref[1], "out_wav": str(p["raw"]), "save_mel_pt": str(p["mel"])}

    def flowedit(arm: str, src_arm: str, src_ref: RefPair) -> None:
        ode[arm] = {**common, **FE_PARAMS, "key": f"{lk}__{arm}", "arm": arm, "mode": "flowedit_v2",
                    "src_mel_pt": str(take_paths(out_dir, lk, src_arm)["mel"]), "src_ref_wav": src_ref[0],
                    "src_ref_text": src_ref[1], "tgt_ref_wav": r["hero"][0], "tgt_ref_text": r["hero"][1],
                    "out_wav": str(take_paths(out_dir, lk, arm)["raw"])}

    if emotion is None:
        return [], [], {arm: "neutral line: M7_calm passthrough" for arm in arms if arm != K4}
    if K1 in arms or K2B in arms:
        if r["z3_emo"]:
            standard(K1, r["z3_emo"])
        else:
            passthrough[K1] = f"no usable ZONOS3 {emotion} reference: M7_calm fallback"
    if K2A in arms:
        if r["psola_src"] and r["psola_calm"]:
            standard(K2A_SRC, r["psola_src"])
            flowedit(K2A, K2A_SRC, r["psola_calm"])
        else:
            passthrough[K2A] = f"no PSOLA {emotion} donor"
    if K2B in arms:
        if r["z3_emo"] and r["z3_neu"]:
            flowedit(K2B, K1, r["z3_neu"])
        else:
            passthrough[K2B] = "no usable ZONOS3 emotion and neu references"
    k3_arms = [a for a in (K3A, K3A_CTRL, K3B) if a in arms]
    k3_ok = emotion in LOUD and lk in K3_SCENES and m7 is not None and span is not None
    for arm in k3_arms:
        if not k3_ok:
            passthrough[arm] = "K3 runs on the angry / excited scenes only"
            continue
        assert m7 is not None and span is not None
        p = take_paths(out_dir, lk, arm)
        if arm == K3B:
            z3.append({"key": f"{lk}__{arm}", "mode": "edit_patch", "line_key": lk, "hero": line["hero"],
                       "arm": arm, "source_wav": str(m7), "transcript": w0j.plain(line["text"]), "language": "ru",
                       "span_start_s": span["start_s"], "span_end_s": span["end_s"],
                       "xfade_start_s": span["start_s"], "xfade_orig_end_s": span["end_s"],
                       "controls": dict(PATCH_CONTROLS[emotion]), **PATCH_STEER, "seed": SEED,
                       "out_wav": str(p["raw"]), "full_edit_wav": str(p["full"])})
            continue
        emo_ref = r["z3_emo"] or r["psola_src"]
        if emo_ref is None and arm == K3A:
            passthrough[arm] = "no emotion reference (ZONOS3 or PSOLA)"
            continue
        emo_ref = emo_ref or r["hero"]
        params = {**INPAINT_PARAMS, **({"weight": 0.0} if arm == K3A_CTRL else {})}
        ode[arm] = {**common, **params, "key": f"{lk}__{arm}", "arm": arm, "mode": "espeech_inpaint",
                    "source_wav": str(m7), "span_start_s": span["start_s"], "span_end_s": span["end_s"],
                    "hero_ref_wav": r["hero"][0], "hero_ref_text": r["hero"][1], "emo_ref_wav": emo_ref[0],
                    "emo_ref_text": emo_ref[1], "emo_ref_kind": "z3" if r["z3_emo"] else "psola",
                    "out_wav": str(p["raw"])}
    order = sorted(ode.values(), key=lambda it: it["mode"] != "standard")  # mels before the edits that read them
    return order, z3, passthrough


# --- takes: making ---------------------------------------------------------------------------------------------------
OUTPUT_FIELDS = {"out_wav", "save_mel_pt", "out_mel_pt", "native_wav", "full_edit_wav", "key"}


def ode_tag(item: Mapping[str, Any], job: Mapping[str, Any]) -> str:
    """What a cached ODE take depends on: every input file (path, time, size), the fields and both worker files."""
    data = {k: v for k, v in item.items() if k not in OUTPUT_FIELDS}
    files = {k: w0cf.ref_identity(str(v)) for k, v in item.items()
             if k not in OUTPUT_FIELDS and isinstance(v, str) and (k.endswith("_wav") or k.endswith("_pt"))}
    files["len_refs"] = [w0cf.ref_identity(str(w)) for w, _ in item.get("len_refs") or []]
    files["workers"] = [w0cf.ref_identity(str(p)) for p in (ODE_WORKER_FILE, w0i.WORKER_FILE)]
    return json.dumps({"item": data, "files": files, "job": {k: job.get(k) for k in ("model", "checkpoint", "nfe",
                                                                                   "prefix", "slack_s")}},
                      ensure_ascii=False, sort_keys=True)


def run_ode_worker(job: Mapping[str, Any], work: Path) -> dict[str, Any]:
    """``f5_env/bin/python -m research.w0k_ode_worker job.json results.json`` (one model load)."""
    work.mkdir(parents=True, exist_ok=True)
    job_path, results = work / "job.json", work / "results.json"
    write_text_atomic(job_path, json.dumps(job, ensure_ascii=False, indent=1))
    if results.is_file():
        results.unlink()
    started = time.monotonic()
    run_worker(ODE_WORKER, [str(job_path), str(results)], work / "worker.log", cwd=REPO_ROOT)
    log.info("ODE worker done in %.0f s (%s)", time.monotonic() - started, work.name)
    return dict(load_json(results))


def ode_batch(job: Mapping[str, Any], items: Sequence[Mapping[str, Any]], work: Path, force: bool,
              runner: Runner = run_ode_worker) -> dict[str, dict[str, Any]]:
    """The worker on the items whose take is missing or stale; an edit whose source mel is remade is remade too."""
    results: dict[str, dict[str, Any]] = {}
    todo: list[Mapping[str, Any]] = []
    for item in items:
        wav = Path(item["out_wav"])
        tag, meta = wav.with_suffix(".tag"), wav.with_suffix(".take.json")
        same = tag.is_file() and tag.read_text(encoding="utf-8") == ode_tag(item, job)
        mel_ok = not item.get("save_mel_pt") or Path(item["save_mel_pt"]).is_file()
        if not force and wav.is_file() and meta.is_file() and same and mel_ok:
            results[item["key"]] = dict(load_json(meta))
        else:
            todo.append(item)
    remade = {str(it["save_mel_pt"]) for it in todo if it.get("save_mel_pt")}
    todo += [it for it in items if it not in todo and str(it.get("src_mel_pt") or "") in remade]
    todo = [it for it in items if it in todo]  # the planned order (mels first)
    if not todo:
        log.info("%s: all %d takes cached", work.name, len(items))
        return results
    log.info("%s: %d takes to make (%d cached), one worker run", work.name, len(todo), len(items) - len(todo))
    made = runner({**job, "items": [dict(it) for it in todo]}, work)
    by_key = {r["key"]: r for r in made.get("items") or []}
    for item in todo:
        rec = by_key.get(item["key"]) or {"key": item["key"], "error": "no result from the worker"}
        wav = Path(item["out_wav"])
        if not rec.get("error") and wav.is_file():
            save_json(wav.with_suffix(".take.json"), rec)
            write_text_atomic(wav.with_suffix(".tag"), ode_tag(item, job))
        results[item["key"]] = rec
    save_json(work / "info.json", {"info": made.get("info"), "total_s": made.get("total_s"), "todo": len(todo)})
    return results


def finalize(arm: str, raw: Path, character: Mapping[str, Any], final: Path) -> Path:
    """Raw ESpeech takes go through the production post-chain (edge trim + pause reduction); takes built on the
    finished ``M7_calm`` (K3, K4) are already final."""
    if arm not in TRIMMED_ARMS:
        return raw
    import soundfile as sf

    from voiceover.engine import postprocess_audio

    data, rate = sf.read(str(raw), always_2d=True, dtype="float32")
    data, _, _ = postprocess_audio(data, rate, dict(character["f5"].get("trim") or {}))
    w0b.write_wav(final, data.mean(axis=1), rate, subtype="PCM_16")
    return final


def make_takes(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
               refs: Mapping[str, Any], prep: Mapping[str, Any], arms: Sequence[str], *, z3: w0j.Zonos3Env,
               w0d_dir: Path, w0g_dir: Path, device: str, force: bool, tag: str,
               ode_runner: Runner = run_ode_worker, z3_runner: Runner | None = None
               ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Every requested arm of every line: ``({line: {arm: take}}, {line: span})``; one ODE and (when needed) one
    ZONOS3 run, K4 on the CPU. A take is ``{error, passthrough, reason, wav, worker, ...}``."""
    job = w0i.base_job(characters, device)
    ode_items: list[dict[str, Any]] = []
    z3_items: list[dict[str, Any]] = []
    takes: dict[str, dict[str, Any]] = {}
    spans: dict[str, Any] = {}
    for line in lines:
        lk = line["line_key"]
        m7 = w0h.m7_source(line, w0d_dir, w0g_dir, {})
        m7 = m7 if m7 is not None and m7.is_file() else None
        span = None
        if lk in K3_SCENES and any(a in arms for a in (K3A, K3A_CTRL, K3B)) and m7 is not None:
            try:
                span = locate_pause_climax(m7)
            except Exception as exc:  # noqa: BLE001 - recorded, K3 of the line is a passthrough
                spans[lk] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if span is not None:
            spans[lk] = {**span, "m7": str(m7)}
        o, z, passthrough = plan_line(out_dir, line, characters, refs, job, arms, m7, span)
        ode_items += o
        z3_items += z
        takes[lk] = {arm: {"arm": arm, "passthrough": True, "reason": why, "error": None,
                           "wav": str(m7) if m7 else None} for arm, why in passthrough.items()}
        for item in (*o, *z):
            takes[lk][item["arm"]] = {"arm": item["arm"], "passthrough": False, "item": {
                k: v for k, v in item.items() if k not in ("len_refs", "text")}}
    results: dict[str, dict[str, Any]] = {}
    if ode_items:
        results.update(ode_batch(job, ode_items, out_dir / "takes" / f"work_ode_{tag}", force, ode_runner))
    if z3_items:
        results.update(w0j.synth_batch(z3.base_job(device, load_edit_lora=True), z3_items,
                                       out_dir / "takes" / f"work_z3_{tag}", force, z3_runner or z3.runner()))
    for item in (*ode_items, *z3_items):
        lk, arm = item["line_key"], item["arm"]
        rec = results.get(item["key"]) or {"error": "no result from the worker"}
        raw = Path(item["out_wav"])
        entry = takes[lk][arm]
        entry.update(error=rec.get("error") or (None if raw.is_file() else "no take"), raw=str(raw),
                     worker=w0j.worker_view(rec))
        if not entry["error"]:
            try:
                entry["wav"] = str(finalize(arm, raw, characters[item["hero"]], take_paths(out_dir, lk, arm)["final"]))
            except Exception as exc:  # noqa: BLE001 - recorded, the take counts as missing
                entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
    if K4 in arms:
        for line in lines:
            lk = line["line_key"]
            try:
                rec = make_k4(line, characters[line["hero"]], prep, w0d_dir, w0g_dir, out_dir / "k4" / f"{lk}.wav")
                takes[lk][K4] = {"arm": K4, "passthrough": bool(rec["identical_to_m7"]), "error": None,
                                 "reason": "identical to M7_calm" if rec["identical_to_m7"] else None, **rec}
            except Exception as exc:  # noqa: BLE001 - recorded
                takes[lk][K4] = {"arm": K4, "passthrough": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    return takes, spans


# --- scoring helpers -------------------------------------------------------------------------------------------------
def score_wav(wav: Path, line: Mapping[str, Any], character: Mapping[str, Any], scorer: Any, scratch: Path
              ) -> tuple[dict[str, Any], Any]:
    entry = w0f.score_take(wav, line_item(line), character, scorer, scratch)
    return entry, entry.pop("voice_print", None)


def compare_to_m7(entry: dict[str, Any], m7: Mapping[str, Any], vp: Any, m7_vp: Any, line: Mapping[str, Any]
                  ) -> None:
    """Identity / emotion / level numbers of a take against the line's ``M7_calm``."""
    emotion = line_emotion(line)
    budget = max(float(line["window_s"]), float(line["duration"]))
    entry["overflow_budget"] = bool(num(entry.get("seconds")) is not None
                                    and float(entry["seconds"]) > budget + OVERFLOW_TOL_S)
    entry["cos_m7"] = w0b.cosine(vp, m7_vp) if vp is not None else entry.get("cos_m7")
    entry["delta_arousal_vs_m7"] = diff(entry.get("arousal"), m7.get("arousal"))
    entry["emotion_shift"] = (None if entry["delta_arousal_vs_m7"] is None or emotion is None
                              else round(entry["delta_arousal_vs_m7"] * (-1 if emotion == "sad" else 1), 4))
    entry["f0_shift_st_vs_m7"] = semitones(entry.get("f0_median_hz"), m7.get("f0_median_hz"))
    for cls in ("angry", "sad"):
        entry[f"gigaam_{cls}"] = w0h.emo_prob(entry, cls)
        entry[f"delta_gigaam_{cls}_vs_m7"] = diff(w0h.emo_prob(entry, cls), w0h.emo_prob(m7, cls))
    for key in ("rms_dbfs", "voiced_ratio", "seconds", "cer"):
        entry[f"delta_{key}_vs_m7"] = diff(entry.get(key), m7.get(key))


def splice_edges(arm: str, take: Mapping[str, Any], span: Mapping[str, Any]) -> list[float]:
    """The two joints of a K3 take on its own timeline."""
    if arm == K3B:
        w = take.get("worker") or {}
        return [float(w.get("xfade_start_s", span["start_s"])), float(w.get("xfade_edit_end_s", span["end_s"]))]
    return [float(span["start_s"]), float(span["end_s"])]


def score_lines(out_dir: Path, lines: Sequence[Mapping[str, Any]], takes: Mapping[str, Mapping[str, Any]],
                spans: Mapping[str, Any], characters: Mapping[str, Mapping[str, Any]], w0d_dir: Path, w0g_dir: Path,
                scorer: Any, arms: Sequence[str], folder: str) -> dict[str, Any]:
    """``{line: {M7_calm: entry, arm: entry}}``; passthroughs copy the M7 entry (``passthrough: true``)."""
    out: dict[str, Any] = {}
    for line in lines:
        lk, character = line["line_key"], characters[line["hero"]]
        m7_path = w0h.m7_source(line, w0d_dir, w0g_dir, {})
        row: dict[str, Any] = {}
        m7_vp = None
        if m7_path is not None and m7_path.is_file():
            row[M7_ARM], m7_vp = score_wav(m7_path, line, character, scorer, out_dir / folder / M7_ARM / f"{lk}.wav")
            row[M7_ARM].update(arm=M7_ARM, error=None)
        else:
            row[M7_ARM] = {"arm": M7_ARM, "error": f"no M7_calm take ({m7_path})"}
        m7 = row[M7_ARM]
        for arm in arms:
            take = (takes.get(lk) or {}).get(arm)
            if take is None:
                continue
            base = {k: take.get(k) for k in ("arm", "passthrough", "reason", "variant")}
            if take.get("passthrough"):
                row[arm] = {**{k: v for k, v in m7.items() if k != "arm"}, **base, "source_wav": m7.get("source_wav")}
                continue
            if take.get("error") or not take.get("wav") or not Path(take["wav"]).is_file():
                row[arm] = {**base, "error": take.get("error") or "missing"}
                continue
            try:
                entry, vp = score_wav(Path(take["wav"]), line, character, scorer, out_dir / folder / arm / f"{lk}.wav")
            except Exception as exc:  # noqa: BLE001 - recorded, the take counts as missing
                row[arm] = {**base, "error": f"{type(exc).__name__}: {exc}"[:300]}
                continue
            entry.update(base, error=None, worker=take.get("worker"))
            compare_to_m7(entry, m7, vp, m7_vp, line)
            span = spans.get(lk)
            if arm in (K3A, K3A_CTRL, K3B) and span and not span.get("error"):
                edges = splice_edges(arm, take, span)
                entry["edges_in_silence"] = span.get("edges_in_silence")
                entry["edge_f0_jumps_st"] = edge_f0_jumps(Path(take["wav"]), edges)
                entry["edge_f0_jump_st"] = max_abs(entry["edge_f0_jumps_st"])
                if m7_path is not None:
                    entry["m7_edge_f0_jump_st"] = max_abs(edge_f0_jumps(m7_path, [span["start_s"], span["end_s"]]))
            if arm == K4:
                entry["k4"] = {k: take.get(k) for k in ("source", "overflow_fallback", "dynamics", "raw_seconds")}
            row[arm] = entry
        out[lk] = row
    return out


# --- stage 2: probe --------------------------------------------------------------------------------------------------
def arm_rows(scored: Mapping[str, Any], arm: str, scenes: Sequence[str]) -> list[Mapping[str, Any]]:
    return [(scored.get(sid) or {}).get(arm) or {"error": "missing"} for sid in scenes]


def candidate_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    made = [r for r in rows if not r.get("error") and not r.get("passthrough")]
    out = {"lines": len(rows), "made": len(made), "defect_takes": sum(bool(r.get("defects")) for r in made),
           **{f"median_{k}": med(r.get(k) for r in made)
              for k in ("cer", "cos_centroid", "cos_m7", "arousal", "delta_arousal_vs_m7", "emotion_shift",
                        "edge_f0_jump_st", "m7_edge_f0_jump_st", "f0_shift_st_vs_m7", "voiced_ratio")}}
    out["all_made"] = out["made"] == len(rows) and len(rows) > 0
    return out


def select(cands: Mapping[str, Mapping[str, Any]], tier0: Callable[[Mapping[str, Any]], bool],
           rank: Callable[[Mapping[str, Any]], float]) -> dict[str, Any]:
    order = list(cands)
    best = min(order, key=lambda a: (0 if tier0(cands[a]) else 1 if cands[a]["made"] else 2, rank(cands[a]),
                                     order.index(a)))
    return {"arm": best, "tier0": tier0(cands[best]), "fallback": not tier0(cands[best]),
            "stats": {a: dict(s) for a, s in cands.items()}}


def k2_tier0(s: Mapping[str, Any]) -> bool:
    cer, shift = num(s.get("median_cer")), num(s.get("median_emotion_shift"))
    return bool(s["all_made"] and s["defect_takes"] == 0 and cer is not None and cer <= SEL_MAX_CER
                and shift is not None and shift >= SEL_MIN_SHIFT)


def k3_tier0(s: Mapping[str, Any]) -> bool:
    cer, cos, gain = (num(s.get(k)) for k in ("median_cer", "median_cos_m7", "median_delta_arousal_vs_m7"))
    return bool(s["all_made"] and s["defect_takes"] == 0 and cer is not None and cer <= SEL_MAX_CER
                and cos is not None and cos >= SEL_MIN_COS_M7 and gain is not None and gain > 0)


def scene_ok(r: Mapping[str, Any]) -> bool:
    cer, shift = num(r.get("cer")), num(r.get("emotion_shift"))
    return (not r.get("error") and not r.get("passthrough") and not r.get("defects") and cer is not None
            and cer <= SEL_MAX_CER and shift is not None and shift > 0)


def select_winners(scored: Mapping[str, Any], lines_by_key: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    k2 = select({a: candidate_stats(arm_rows(scored, a, PROBE_SCENES)) for a in (K2A, K2B)}, k2_tier0,
                lambda s: -(num(s.get("median_cos_centroid")) or -9.0))
    per_scene: dict[str, Any] = {}
    for sid in PROBE_SCENES:
        rows = {a: (scored.get(sid) or {}).get(a) or {} for a in (K2A, K2B)}
        ok = [a for a in rows if scene_ok(rows[a])]
        per_scene[sid] = {"emotion": line_emotion(lines_by_key[sid]),
                          "better": max(ok, key=lambda a: num(rows[a].get("cos_centroid")) or -9.0) if ok else None,
                          **{a: {k: rows[a].get(k) for k in ("cer", "cos_centroid", "emotion_shift", "defects",
                                                             "passthrough", "error")} for a in rows}}
    by_class = {cls: {per_scene[s]["better"] for s in per_scene
                      if (per_scene[s]["emotion"] in LOUD) == (cls == "loud") and per_scene[s]["better"]}
                for cls in ("loud", "sad")}
    k2["per_scene"] = per_scene
    k2["complementary"] = (len(by_class["loud"]) == 1 and len(by_class["sad"]) == 1
                           and by_class["loud"] != by_class["sad"])
    loud = [s for s in PROBE_SCENES if s in K3_SCENES]
    k3 = select({a: candidate_stats(arm_rows(scored, a, loud)) for a in (K3A, K3B)}, k3_tier0,
                lambda s: num(s.get("median_edge_f0_jump_st")) if num(s.get("median_edge_f0_jump_st")) is not None
                else 99.0)
    k3["roundtrip_ctrl"] = candidate_stats(arm_rows(scored, K3A_CTRL, loud))
    return {"K2": k2, "K3": k3, "rules": SELECTION_RULES}


def stage_probe(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                refs: Mapping[str, Any], prep: Mapping[str, Any], z3: w0j.Zonos3Env, scorer: Any, w0d_dir: Path,
                w0g_dir: Path, device: str = "cuda", force: bool = False, ode_runner: Runner = run_ode_worker,
                z3_runner: Runner | None = None) -> dict[str, Any]:
    path = out_dir / "probe.json"
    if path.is_file() and not force:
        log.info("probe: %s exists, kept", path)
        return load_json(path)
    by_key = {line["line_key"]: line for line in lines}
    probe_lines = [by_key[sid] for sid in PROBE_SCENES]
    scorer.close()
    takes, spans = make_takes(out_dir, probe_lines, characters, refs, prep, PROBE_ARMS, z3=z3, w0d_dir=w0d_dir,
                              w0g_dir=w0g_dir, device=device, force=force, tag="probe", ode_runner=ode_runner,
                              z3_runner=z3_runner)
    scored = score_lines(out_dir, probe_lines, takes, spans, characters, w0d_dir, w0g_dir, scorer, PROBE_ARMS,
                         "probe_audio")
    winners = select_winners(scored, by_key)
    for name in ("K2", "K3"):
        w = winners[name]
        log.info("probe: %s winner %s%s", name, w["arm"], " (fallback: no tier-0 candidate)" if w["fallback"] else "")
    save_json(path, {"probe_scenes": list(PROBE_SCENES), "spans": spans, "takes": takes, "scored": scored,
                     "winners": winners, "fe_params": FE_PARAMS, "inpaint_params": INPAINT_PARAMS,
                     "patch_controls": PATCH_CONTROLS, "patch_steer": PATCH_STEER})
    return load_json(path)


# --- stage 3: full ---------------------------------------------------------------------------------------------------
def final_variants(probe: Mapping[str, Any]) -> dict[str, str]:
    w = probe.get("winners") or {}
    return {"K1": K1, "K2": (w.get("K2") or {}).get("arm") or K2A, "K3": (w.get("K3") or {}).get("arm") or K3A,
            "K4": K4}


def stage_full(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
               refs: Mapping[str, Any], prep: Mapping[str, Any], probe: Mapping[str, Any], z3: w0j.Zonos3Env,
               scorer: Any, w0d_dir: Path, w0g_dir: Path, device: str = "cuda", force: bool = False,
               ode_runner: Runner = run_ode_worker, z3_runner: Runner | None = None) -> dict[str, Any]:
    path = out_dir / "full.json"
    variants = final_variants(probe)
    if path.is_file() and not force:
        old = load_json(path)
        if old.get("variants") == variants:
            log.info("full: %s exists, kept", path)
            return old
        log.info("full: winners changed, recomputing")
    scorer.close()
    takes, spans = make_takes(out_dir, lines, characters, refs, prep, list(variants.values()), z3=z3,
                              w0d_dir=w0d_dir, w0g_dir=w0g_dir, device=device, force=force, tag="full",
                              ode_runner=ode_runner, z3_runner=z3_runner)
    final: dict[str, Any] = {}
    for lk, row in takes.items():
        final[lk] = {}
        for name, variant in variants.items():
            take = row.get(variant) or {"arm": variant, "passthrough": True, "error": None,
                                        "reason": "not planned for this line: M7_calm passthrough"}
            final[lk][name] = {**take, "variant": variant}
    save_json(path, {"variants": variants, "spans": spans, "takes": final})
    return load_json(path)


# --- stage 4: score + report -----------------------------------------------------------------------------------------
SUMMARY_KEYS: tuple[str, ...] = (
    "cer", "cos_centroid", "cos_m7", "arousal", "delta_arousal_vs_m7", "emotion_shift", "gigaam_angry",
    "gigaam_sad", "delta_gigaam_angry_vs_m7", "delta_gigaam_sad_vs_m7", "f0_shift_st_vs_m7", "voiced_ratio",
    "rms_dbfs", "lufs", "seconds", "edge_f0_jump_st")


def arm_stats(rows: Sequence[tuple[str, Mapping[str, Any]]]) -> dict[str, Any]:
    made = [(lk, r) for lk, r in rows if not r.get("error")]
    own = [r for _, r in made if not r.get("passthrough")]
    homograph = [r for lk, r in made if lk.endswith(f"__{HOMOGRAPH_ID}")]
    return {"lines": len(rows), "made": len(made), "own_takes": len(own),
            "passthroughs": [lk for lk, r in made if r.get("passthrough")],
            "missing": [lk for lk, r in rows if r.get("error")],
            **{f"median_{k}": med(r.get(k) for r in own) for k in SUMMARY_KEYS},
            "homograph_stress_errors": sum(int(r.get("stress_errors") or 0) for r in homograph),
            "homograph_made": len(homograph),
            "stress_errors_total": sum(int(r.get("stress_errors") or 0) for _, r in made),
            "defect_takes": {lk: r.get("defects") for lk, r in made if r.get("defects")},
            "overflow_takes": [lk for lk, r in made if r.get("overflow_budget")]}


def summarize(lines: Mapping[str, Any], meta: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in (M7_ARM, *FINAL_ARMS):
        rows = [(lk, row[arm]) for lk, row in lines.items() if arm in row]
        out[arm] = {**arm_stats(rows),
                    "by_hero": {h: arm_stats([(lk, r) for lk, r in rows if meta[lk]["hero"] == h])
                                for h in HERO_EMOTIONS},
                    "by_emotion": {e: arm_stats([(lk, r) for lk, r in rows if meta[lk]["line_emotion"] == e])
                                   for e in ("angry", "excited", "sad", "neutral", "homograph")}}
    return out


def stage_score(out_dir: Path, lines: Sequence[Mapping[str, Any]], characters: Mapping[str, Mapping[str, Any]],
                full: Mapping[str, Any], scorer: Any, w0d_dir: Path, w0g_dir: Path, force: bool = False
                ) -> dict[str, Any]:
    path = out_dir / "score.json"
    if path.is_file() and not force:
        log.info("score: %s exists, kept", path)
        return load_json(path)
    scored = score_lines(out_dir, lines, full["takes"], full.get("spans") or {}, characters, w0d_dir, w0g_dir,
                         scorer, FINAL_ARMS, "score_audio")
    meta = {line["line_key"]: {"hero": line["hero"], "line_emotion": line["line_emotion"],
                               "window_s": line["window_s"]} for line in lines}
    report = {"variants": full.get("variants"), "lines": {lk: {**meta[lk], "takes": row} for lk, row in scored.items()},
              "summary": summarize(scored, meta)}
    save_json(path, report)
    return load_json(path)


def _f(value: Any, digits: int = 3) -> str:
    v = num(value)
    return "—" if v is None else f"{v:.{digits}f}"


def factory_section(refs: Mapping[str, Any]) -> dict[str, Any]:
    clips = refs.get("clips") or []
    by_style = {}
    for style in STYLES:
        mine = [c for c in clips if c["style"] == style]
        made = [c for c in mine if not c.get("error")]
        by_style[style] = {"clips": len(mine), "made": len(made), "usable": sum(bool(c.get("usable")) for c in mine),
                           **{f"median_{k}": med(c.get(k) for c in made)
                              for k in ("cer", "cos_hero", "arousal", "f0_shift_st", "lufs")}}
    psola = {}
    for hero, p in (refs.get("psola") or {}).items():
        sad = p.get("sad") or {}
        psola[hero] = {"donor": p.get("donor_id"), "error": p.get("error"), "delta_st": p.get("delta_st"),
                       "clamped": p.get("clamped"), "hero_f0_hz": p.get("hero_f0_hz"),
                       "calm_post_vs_hero_st": (p.get("calm") or {}).get("post_vs_hero_st"),
                       "calm_post_error_st": (p.get("calm") or {}).get("post_error_st"),
                       "ener_post_error_st": (p.get("ener") or {}).get("post_error_st"),
                       "sad": None if not sad else {"error": sad.get("error"), "delta_st": sad.get("delta_st"),
                                                    "clip_post_error_st": (sad.get("clip") or {}).get("post_error_st"),
                                                    "calm_post_vs_hero_st": (sad.get("calm") or {}).get(
                                                        "post_vs_hero_st")}}
    return {"by_style": by_style, "picks": refs.get("picks"), "psola": psola}


def build_report(refs: Mapping[str, Any], probe: Mapping[str, Any], full: Mapping[str, Any],
                 score: Mapping[str, Any], pack: Mapping[str, Any] | None) -> dict[str, Any]:
    keep = ("error", "passthrough", "reason", "variant", "seconds", "window_s", "cer", "cos_centroid", "cos_m7",
            "arousal", "delta_arousal_vs_m7", "emotion_shift", "gigaam_angry", "gigaam_sad", "f0_shift_st_vs_m7",
            "voiced_ratio", "rms_dbfs", "stress_errors", "defects", "overflow_budget", "edge_f0_jump_st",
            "source_wav")
    probe_rows = {sid: {arm: {k: (t or {}).get(k) for k in (*keep, "edges_in_silence", "m7_edge_f0_jump_st")}
                        for arm, t in row.items()} for sid, row in (probe.get("scored") or {}).items()}
    return {"wave": "0K", "seed": SEED, "zonos3_sha": refs.get("zonos3_sha"), "factory": factory_section(refs),
            "probe": {"spans": probe.get("spans"), "winners": probe.get("winners"), "rows": probe_rows},
            "variants": full.get("variants"), "summary": score.get("summary"),
            "lines": {lk: {arm: {k: t.get(k) for k in keep} for arm, t in line["takes"].items()}
                      for lk, line in (score.get("lines") or {}).items()}, "pack": pack}


ARM_HEADER = ["| arm | made (own / pass) | CER | cos hero | cos M7 | arousal | d arousal | GigaAM angry | GigaAM sad | "
              "F0 shift st | voiced | RMS | stress (homograph) | defects | overflows |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]


def _arm_row(arm: str, s: Mapping[str, Any]) -> str:
    return (f"| {arm} | {s.get('made')}/{s.get('lines')} ({s.get('own_takes')} / {len(s.get('passthroughs') or [])}) "
            f"| {_f(s.get('median_cer'))} | {_f(s.get('median_cos_centroid'))} | {_f(s.get('median_cos_m7'))} | "
            f"{_f(s.get('median_arousal'))} | {_f(s.get('median_delta_arousal_vs_m7'))} | "
            f"{_f(s.get('median_gigaam_angry'))} | {_f(s.get('median_gigaam_sad'))} | "
            f"{_f(s.get('median_f0_shift_st_vs_m7'), 2)} | {_f(s.get('median_voiced_ratio'))} | "
            f"{_f(s.get('median_rms_dbfs'), 1)} | {s.get('stress_errors_total')} ({s.get('homograph_stress_errors')}/"
            f"{s.get('homograph_made')}) | {len(s.get('defect_takes') or {})} | {len(s.get('overflow_takes') or [])} |")


def render_markdown(report: Mapping[str, Any]) -> str:
    out = ["# Wave 0K: fixed rematch and hybrid showdown", "",
           f"Seed {report['seed']}, ZONOS3 checkout {report.get('zonos3_sha') or 'unknown'}. Final variants: "
           f"{report.get('variants')}.", ""]
    fac = report.get("factory") or {}
    out += ["## 1. Calibrated ZONOS3 factory and PSOLA donors", "",
            "| style | clips | made | usable | CER | cos hero | arousal | F0 shift st | LUFS |",
            "|---|---|---|---|---|---|---|---|---|"]
    for style, s in (fac.get("by_style") or {}).items():
        out.append(f"| {style} | {s['clips']} | {s['made']} | {s['usable']} | {_f(s['median_cer'])} | "
                   f"{_f(s['median_cos_hero'])} | {_f(s['median_arousal'])} | {_f(s['median_f0_shift_st'], 2)} | "
                   f"{_f(s['median_lufs'], 1)} |")
    out += ["", "| hero | emotion | picked | cos hero | arousal (gap) | F0 shift st | CER | rejections |",
            "|---|---|---|---|---|---|---|---|"]
    for hero, picks in (fac.get("picks") or {}).items():
        for emotion, p in picks.items():
            rejected = "; ".join(f"{c['key'].split('__', 1)[-1]}: {', '.join(c['problems'])}"
                                 for c in p.get("candidates") or [] if not c.get("usable"))
            out.append(f"| {hero} | {emotion} | {p.get('picked') or 'None -> ' + str(p.get('fallback'))} | "
                       f"{_f(p.get('cos_hero'))} | {_f(p.get('arousal'))} ({_f(p.get('arousal_gap'))}) | "
                       f"{_f(p.get('f0_shift_st'), 2)} | {_f(p.get('cer'))} | {rejected or '—'} |")
    out += ["", "| hero | donor | delta st (clamped) | calm after PSOLA vs hero st | calm / ener PSOLA error st | "
            "sad |", "|---|---|---|---|---|---|"]
    for hero, p in (fac.get("psola") or {}).items():
        sad = p.get("sad")
        sad_txt = "—" if not sad else (sad.get("error") or f"dst {_f(sad.get('delta_st'), 2)}, err "
                                                           f"{_f(sad.get('clip_post_error_st'), 2)}")
        out.append(f"| {hero} | {p.get('donor')} | {_f(p.get('delta_st'), 2)} ({p.get('clamped')}) | "
                   f"{_f(p.get('calm_post_vs_hero_st'), 2)} | {_f(p.get('calm_post_error_st'), 2)} / "
                   f"{_f(p.get('ener_post_error_st'), 2)} | {sad_txt}"
                   f"{' ERROR ' + p['error'] if p.get('error') else ''} |")
    probe = report.get("probe") or {}
    winners = probe.get("winners") or {}
    out += ["", "## 2. Probe (3 signal scenes)", ""]
    for name in ("K2", "K3"):
        w = winners.get(name) or {}
        fallback = " (fallback: no tier-0 candidate)" if w.get("fallback") else ""
        out.append(f"- {name} winner: **{w.get('arm')}**{fallback} — rule: {(winners.get('rules') or {}).get(name)}")
    if (winners.get("K2") or {}).get("complementary"):
        out.append("- K2a and K2b are complementary (one wins the loud scenes, the other the sad one): see the table")
    out += ["", "| scene | arm | CER | cos hero | cos M7 | d arousal | shift | edge F0 jump st (M7) | in silence | "
            "defects | note |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for sid, row in (probe.get("rows") or {}).items():
        for arm, r in row.items():
            span = (probe.get("spans") or {}).get(sid) or {}
            note = r.get("error") or (f"passthrough: {r.get('reason')}" if r.get("passthrough") else "")
            out.append(f"| {sid} | {arm} | {_f(r.get('cer'))} | {_f(r.get('cos_centroid'))} | {_f(r.get('cos_m7'))} | "
                       f"{_f(r.get('delta_arousal_vs_m7'))} | {_f(r.get('emotion_shift'))} | "
                       f"{_f(r.get('edge_f0_jump_st'), 2)} ({_f(r.get('m7_edge_f0_jump_st'), 2)}) | "
                       f"{r.get('edges_in_silence', span.get('edges_in_silence', '—'))} | "
                       f"{r.get('defects') or ''} | {note} |")
    out += ["", "## 3. Full 12-line summary", "", *ARM_HEADER]
    summary = report.get("summary") or {}
    for arm, s in summary.items():
        out.append(_arm_row(arm, s))
    out += ["", "| line | " + " | ".join(FINAL_ARMS) + " |", "|---|" + "---|" * len(FINAL_ARMS)]
    for lk, row in (report.get("lines") or {}).items():
        cells = []
        for arm in FINAL_ARMS:
            t = row.get(arm) or {}
            cells.append("passthrough" if t.get("passthrough") else (t.get("error") or
                         f"CER {_f(t.get('cer'), 2)}, cos {_f(t.get('cos_centroid'), 2)}, "
                         f"d ar {_f(t.get('delta_arousal_vs_m7'), 2)}"))
        out.append(f"| {lk} | " + " | ".join(cells) + " |")
    out += ["", "## 4. Per hero and per emotion (median d arousal vs M7 / CER / cos hero)", ""]
    for group, keys in (("by_hero", list(HERO_EMOTIONS)), ("by_emotion", ["angry", "excited", "sad", "neutral",
                                                                          "homograph"])):
        out += ["| " + group[3:] + " | " + " | ".join(summary) + " |", "|---|" + "---|" * len(summary)]
        for key in keys:
            cells = []
            for arm in summary:
                s = (summary[arm].get(group) or {}).get(key) or {}
                cells.append(f"{_f(s.get('median_delta_arousal_vs_m7'), 2)} / {_f(s.get('median_cer'), 2)} / "
                             f"{_f(s.get('median_cos_centroid'), 2)} ({len(s.get('passthroughs') or [])} pass)")
            out.append(f"| {key} | " + " | ".join(cells) + " |")
        out.append("")
    pack = report.get("pack") or {}
    out += ["## Blind pack", ""]
    if pack.get("built"):
        out += [f"Arms: {', '.join(pack.get('arms') or [])}{' (fallback)' if pack.get('arms_fallback') else ''}; "
                f"groups: {len(pack.get('groups') or {})}; skipped: {len(pack.get('skipped') or {})}.",
                f"Viewer: `{pack.get('viewer')}`"]
    else:
        out.append(f"Not built: {pack.get('reason') or 'pack stage not run'}")
    return "\n".join(out) + "\n"


def write_report(out_dir: Path, refs: Mapping[str, Any], probe: Mapping[str, Any], full: Mapping[str, Any],
                 score: Mapping[str, Any], pack: Mapping[str, Any] | None) -> dict[str, Any]:
    report = build_report(refs, probe, full, score, pack)
    save_json(out_dir / "report_0k.json", report)
    write_text_atomic(out_dir / "report_0k.md", render_markdown(report))
    return report


# --- stage 5: pack ---------------------------------------------------------------------------------------------------
def pack_arms(score: Mapping[str, Any]) -> tuple[list[str], dict[str, str], bool]:
    """K1-K4 that are not broken over the pack scenes (own takes: made, median CER <= ``PACK_MAX_CER``, at most
    ``PACK_MAX_DEFECT_LINES`` defect lines, median cos >= ``PACK_MIN_COS``); none: every arm with an own take."""
    lines = score.get("lines") or {}
    why: dict[str, str] = {}
    good, made_any = [], []
    for arm in FINAL_ARMS:
        rows = [((lines.get(sid) or {}).get("takes") or {}).get(arm) or {} for sid, _ in PACK_SCENES]
        own = [r for r in rows if r and not r.get("error") and not r.get("passthrough")]
        problems = [] if own else ["no own take"]
        if own:
            made_any.append(arm)
        cer, cos = med(r.get("cer") for r in own), med(r.get("cos_centroid") for r in own)
        if cer is None or cer > PACK_MAX_CER:
            problems.append(f"median CER {cer}")
        if sum(bool(r.get("defects")) for r in own) > PACK_MAX_DEFECT_LINES:
            problems.append("defect lines")
        if cos is None or cos < PACK_MIN_COS:
            problems.append(f"median cos {cos}")
        if problems:
            why[arm] = "; ".join(problems)
        else:
            good.append(arm)
    return (good, why, False) if good else (made_any, why, True)


def find_extra_leaks(pack_dir: Path, public_texts: Iterable[str], words: Sequence[str] = EXTRA_LEAK_WORDS
                     ) -> list[str]:
    found = w0d.find_leaks(pack_dir, public_texts)
    pattern = re.compile("|".join(rf"(?<![A-Za-z0-9]){re.escape(w)}(?![A-Za-z0-9])"
                                  for w in sorted(words, key=len, reverse=True)), re.IGNORECASE)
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
    """``pack.json`` + ``blind_pack/`` as 0J builds it (voice at -18 LUFS over the ducked original, scene at
    -16 LUFS, 0D ``orig.wav`` / ``scene.mp4`` reused); passthrough and duplicate variants skipped per scene."""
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
        log.warning("pack: no Wave 0K arm passes the non-broken filter (%s); packing every made one", why)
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
        digests: dict[str, str] = {}
        for arm in (M7_ARM, *arms):
            entry = takes.get(arm) or {}
            if entry.get("passthrough"):
                skipped[f"{sid}:{arm}"] = f"passthrough ({entry.get('reason')})"
                continue
            if entry.get("error") or not entry.get("source_wav") or not Path(entry["source_wav"]).is_file():
                continue
            if arm != M7_ARM and entry.get("defects"):
                skipped[f"{sid}:{arm}"] = f"defects {entry['defects']}"
                continue
            digest = audio_digest(Path(entry["source_wav"]))
            twin = next((a for a, d in digests.items() if d == digest), None)
            if twin is not None:
                skipped[f"{sid}:{arm}"] = f"same audio as {twin}"
                continue
            voices[arm], infos[arm], digests[arm] = Path(entry["source_wav"]), entry, digest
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
            info = {k: infos[arm].get(k) for k in w0g.PACK_INFO_KEYS if k in infos[arm]}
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
                               "variants": {a: takes[a].get("variant") for a in voices if a != M7_ARM},
                               "window": [win_start, win_end], "video": video.is_file(), "bed": bed_note}
    if not groups:
        raise RuntimeError("no scene has two usable variants: nothing to listen to")
    write_pack_manifest(pack_dir, w0g.PACK_TITLE, groups, description=w0g.PACK_DESCRIPTION, mode="comparison",
                        tags=list(w0g.PACK_TAGS), seed=seed, copy_files=True, allow_duplicates=False)
    write_text_atomic(pack_dir / "README.txt", w0g.readme_text(len(groups)))
    leaks = find_extra_leaks(pack_dir, public)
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
def bundle_problems(repo: Path, controls: Iterable[str]) -> list[str]:
    """Every control id checked against the steering bundle's set manifests (hidden-space directions)."""
    path = repo / w0j.BUNDLE_REL
    spec = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    for cid in sorted(set(controls)):
        set_name, _, direction = cid.partition(".")
        rel = (spec.get("sets") or {}).get(set_name)
        manifest = path.parent / str(rel) / "manifest.json" if rel is not None else None
        if manifest is None or not manifest.is_file():
            problems.append(f"{cid}: no set / manifest {set_name!r}")
            continue
        m = json.loads(manifest.read_text(encoding="utf-8"))
        if direction not in (m.get("directions") or {}) or m.get("space") != "attnres_source":
            problems.append(f"{cid}: not a hidden-space direction of {rel}")
    return problems


def all_controls() -> set[str]:
    return {c for _, ctl in STYLES.values() for c in ctl} | {c for ctl in PATCH_CONTROLS.values() for c in ctl}


def dry_run(selection_path: Path, out_dir: Path, w0d_dir: Path, w0g_dir: Path, z3: w0j.Zonos3Env) -> list[str]:
    """What a run would do, from the files only (no model, nothing written); problems start with ``MISSING``."""
    lines = [f"out dir: {out_dir} ({'exists' if out_dir.exists() else 'will be created'})"]

    def check(name: str, path: Path, missing: str = "MISSING") -> bool:
        lines.append(f"{'ok' if path.exists() else missing}: {name} ({path})")
        return path.exists()

    check("f5_env python", REPO_ROOT / "f5_env" / "bin" / "python")
    for worker in (ODE_WORKER_FILE, w0i.WORKER_FILE, w0j.WORKER_FILE):
        check(f"worker {worker.name}", worker)
    check("ZONOS3 checkout", z3.repo)
    for rel in w0j.UPSTREAM_FILES:
        check(f"  upstream {rel}", z3.repo / rel)
    check("ZONOS3 venv python", z3.python)
    if z3.python.exists():
        lines.append(w0j.venv_probe(z3))
    edit = z3.root / "edit_adapter" / "edit.pt"
    lines.append(f"{'ok' if edit.is_file() else 'note'}: speech-edit LoRA {edit}")
    if (z3.repo / w0j.BUNDLE_REL).is_file():
        lines += [f"MISSING: control {p}" for p in bundle_problems(z3.repo, all_controls())] or [
            f"ok: all {len(all_controls())} control ids are hidden-space directions of the bundle"]
    plan_py = z3.repo / "model/src/zonos3/tts/plan.py"
    if plan_py.is_file():
        text = plan_py.read_text(encoding="utf-8")
        for key in (*REF_REQUEST_EXTRA, *REF_STEER):
            lines.append(f"{'ok' if chr(34) + key + chr(34) in text else 'MISSING'}: GenerateRequest field {key!r}")
    try:
        import parselmouth  # noqa: F401

        lines.append("ok: parselmouth (PSOLA, F0)")
    except ImportError:
        lines.append("MISSING: parselmouth in subs_env")
    for name in ("prepare", "calm"):
        check(f"0D {name}.json", w0d_dir / f"{name}.json")
    check("0G espeech.json (homograph M7_calm)", w0g_dir / "espeech.json", "note")
    check("0I donors manifest", w0i.MANIFEST)
    if not selection_path.is_file():
        return [*lines, f"MISSING: selection {selection_path}"]
    if not all((w0d_dir / f"{n}.json").is_file() for n in ("prepare", "calm")):
        return lines
    try:
        selection = w0d.validate_selection(load_json(selection_path))
        prep, calm = load_json(w0d_dir / "prepare.json"), load_json(w0d_dir / "calm.json")
        characters = w0d.build_characters(selection, prep, calm)
        test = w0j.test_lines(prep, selection)
    except (w0d.SelectionError, SystemExit, KeyError, RuntimeError) as exc:
        return [*lines, f"MISSING: {exc}"]
    for hero in HERO_EMOTIONS:
        check(f"{hero} calm_ru_wav", Path(characters[hero]["calm_ru_wav"]))
    try:
        donors = w0i.plan_donors(characters, load_json(w0i.MANIFEST)) if w0i.MANIFEST.is_file() else {}
        for hero, d in donors.items():
            raw = semitones(d.get("hero_f0_hz"), d.get("donor_f0_calm_manifest"))
            lines.append(f"ok: PSOLA {hero} <- {d['donor_id']} (manifest dst {_f(raw, 2)}, clamp +-{PSOLA_MAX_ST})")
            for kind in ("calm", "ener"):
                check(f"  donor {kind}", Path(d[f"donor_{kind}_wav"]))
    except RuntimeError as exc:
        lines.append(f"MISSING: PSOLA donor pairing ({exc})")
    for sex in sorted({w0g.hero_sex(characters[h]) for h, e in HERO_EMOTIONS.items() if "sad" in e}):
        n = len(sad_candidates(sex))
        lines.append(f"{'ok' if n else 'note'}: {n} clean Dialogs sad clips of speaker {SAD_SPEAKER[sex]} ({sex}); "
                     f"{'' if n else 'K2a falls back on sad lines'}")
        check("  sad speaker calm clip", w0g.LOCAL_DONORS_DIR / f"{w0g.LOCAL_ENERGETIC[sex]}.wav", "note")
    lines.append(f"{'ok' if len(test) == 12 else 'MISSING'}: {len(test)} test lines (expected 12)")
    for line in test:
        lk, emotion = line["line_key"], line_emotion(line)
        m7 = w0h.m7_source(line, w0d_dir, w0g_dir, {})
        ok = m7 is not None and m7.is_file()
        raw = m7_raw(line, w0d_dir, w0g_dir)
        lines.append(f"{'ok' if ok else 'MISSING'}: {lk} ({line['line_emotion']} -> "
                     f"{emotion or 'passthrough K1-K3'}, window {line['window_s']} s) M7_calm {m7}; K4 raw "
                     f"{raw or 'missing (falls back on the trimmed take)'}")
        if ok and lk in K3_SCENES:
            try:
                span = locate_pause_climax(m7)  # type: ignore[arg-type]
                lines.append(f"ok:   K3 span {span['start_s']:.2f}-{span['end_s']:.2f} s ({span['seconds']:.2f} s of "
                             f"{span['take_seconds']:.2f} s, {span['method']}, edges in silence "
                             f"{span['edges_in_silence']}, {len(span['pauses'])} pauses)")
            except Exception as exc:  # noqa: BLE001 - reported
                lines.append(f"MISSING:   K3 span: {exc}")
        if line["scene"]:
            ep = Path(str(characters[line["hero"]].get("episode") or "")) / "audio.wav"
            lines.append(f"{'ok' if ep.is_file() else 'note'}:   K4 dynamics reference "
                         f"{ep if ep.is_file() else '0D orig.wav fallback'}")
    keys = {line["line_key"] for line in test}
    for sid, _ in PACK_SCENES:
        lines.append(f"{'ok' if sid in keys else 'MISSING'}: pack scene {sid}")
        check(f"pack {sid} 0D scene.mp4", w0d_dir / "pack_src" / sid / "scene.mp4", "note (re-cut or no video)")
    for sid in PROBE_SCENES:
        lines.append(f"{'ok' if sid in keys else 'MISSING'}: probe scene {sid}")
    n_refs = sum(len(hero_styles(h)) * len(REF_SEEDS) for h in HERO_EMOTIONS)
    lines.append(f"plan: refs ({n_refs} ZONOS3 clips, one worker run, + PSOLA donors on the CPU); probe "
                 f"({len(PROBE_SCENES)} scenes x {len(PROBE_ARMS)} arms: one ODE run + one ZONOS3 edit run, K4 on the "
                 f"CPU); full (12 lines x K1 / K2 winner / K3 winner on {len(K3_SCENES)} scenes / K4, probe takes "
                 f"reused); score (12 lines x {1 + len(FINAL_ARMS)} arms); blind pack of {len(PACK_SCENES)} scenes")
    for name in ("refs.json", "probe.json", "full.json", "score.json", "report_0k.json", "pack.json"):
        lines.append(f"stage file {name}: {'exists (kept unless --force)' if (out_dir / name).is_file() else 'to do'}")
    return lines


def run(out_dir: Path, selection: Mapping[str, Any], *, scorer: Any, w0d_dir: Path, w0g_dir: Path,
        z3: w0j.Zonos3Env, device: str = "cuda", seed: int = 42, stop_after: str | None = None,
        force: bool = False) -> dict[str, Any]:
    """Every stage in order (each kept when its file is there). Returns the stage results reached."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prep, calm = load_json(w0d_dir / "prepare.json"), load_json(w0d_dir / "calm.json")
    characters = w0d.build_characters(selection, prep, calm)
    lines = w0j.test_lines(prep, selection)
    done: dict[str, Any] = {}
    try:
        done["refs"] = stage_refs(out_dir, characters, z3, scorer, device, force)
        if stop_after == "refs":
            return done
        done["probe"] = stage_probe(out_dir, lines, characters, done["refs"], prep, z3, scorer, w0d_dir, w0g_dir,
                                    device, force)
        if stop_after == "probe":
            return done
        done["full"] = stage_full(out_dir, lines, characters, done["refs"], prep, done["probe"], z3, scorer,
                                  w0d_dir, w0g_dir, device, force)
        if stop_after == "full":
            return done
        done["score"] = stage_score(out_dir, lines, characters, done["full"], scorer, w0d_dir, w0g_dir, force)
    finally:
        scorer.close()
    old_pack = load_json(out_dir / "pack.json") if (out_dir / "pack.json").is_file() and not force else None
    stages = (done["refs"], done["probe"], done["full"], done["score"])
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
    parser.add_argument("--w0g-dir", type=Path, default=w0j.W0G_DIR, help="the Wave 0G results (read only)")
    parser.add_argument("--zonos3-repo", type=Path, default=w0j.DEFAULT_ZONOS3_REPO, help="pinned ZONOS3 checkout")
    parser.add_argument("--zonos3-python", type=Path, default=w0j.DEFAULT_ZONOS3_PYTHON, help="its venv interpreter")
    parser.add_argument("--device", default="cuda", help="device of the scorer, ESpeech and ZONOS3")
    parser.add_argument("--seed", type=int, default=42, help="order and letters of the blind pack")
    parser.add_argument("--stop-after", choices=STAGES, help="stop after this stage")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs and print the plan, write nothing")
    parser.add_argument("--force", action="store_true", help="redo the stages whose results exist")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out_dir, selection_path = args.out_dir.expanduser().resolve(), args.selection.expanduser().resolve()
    w0d_dir, w0g_dir = args.w0d_dir.expanduser().resolve(), args.w0g_dir.expanduser().resolve()
    z3 = w0j.Zonos3Env(args.zonos3_repo.expanduser().resolve(), args.zonos3_python.expanduser().absolute())
    inputs = (("--w0d-dir", w0d_dir), ("--w0g-dir", w0g_dir), ("--zonos3-repo", z3.repo),
              ("donors", w0g.LOCAL_DONORS_DIR.resolve()), ("dialogs", DIALOGS_DIR.resolve()),
              ("--selection", selection_path.parent))
    for name, inp in inputs:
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
        log.info("report: %s", out_dir / "report_0k.md")
    if "pack" in done:
        log.info("pack: %s", done["pack"].get("viewer") or done["pack"].get("reason"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
