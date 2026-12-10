"""Milestone 8, Wave 0F: a fast whisper suite on the 0D whisper scenes (no production code, no new weights).

    subs_env/bin/python -m research.exp_m8_w0f_whisper
        --selection output/exp_m8_w0/w0d_blind/scenes_selection.json
        --out-dir output/exp_m8_w0/w0f_whisper
        [--donors-dir ~/subs_voiceover_shared/models/dialogs_ru_raw]
        [--world-python ~/subs_voiceover_shared/tmp_world_env/bin/python]
        [--device cuda] [--seed 42]
        [--stop-after donors|f1|f2|f3|score|pack] [--dry-run] [--force]

Question: can a whisper line really be whispered while keeping the exact text, ``+`` stress and timing of today's
ESpeech line (``M7_calm``)? Plan: ``docs/m8_emotions_wave0fg_plan.md``, section 2. Six scenes of Wave 0D: four
whisper scenes and two neutral controls. Three arms:

- ``0F-1``: a Russian studio whisper clip (``langswap/dialogs-ru-emotional-conversations``, label ``whisper``,
  speaker ``D`` for men, ``M`` for women) is the ESpeech reference; the scene's ``tts_text`` with
  ``fix_duration = f5_duration``, the production ``prefix`` / ``nfe`` / ``slack``, 2 fixed seeds, production trim;
  the cleaner seed is kept (CER, then flags, stress, overflow).
- ``0F-2``: the ``M7_calm`` take turned into a whisper by the WORLD vocoder (``pyworld`` in a separate temporary
  environment, CPU only): no pitch (``f0 = 0``), fully aperiodic (``ap = 1``), the spectral envelope kept with a
  high-frequency lift and a low-end cut (``tilt_low`` / ``tilt_high``), the same sample count, about 10 dB quieter.
- ``0F-3``: the ``Fish_direct_RU`` take 0D chose, fitted into the line's window with ``ffmpeg atempo`` (cap 1.35).

Every stage keeps its result in ``--out-dir`` and is skipped when it is there (``--force`` redoes them):

1. ``donors.json``: the Dialogs whisper candidates (5-9 s, speakers ``D`` / ``M``) downloaded one by one (never the
   whole dataset), checked (clipping, level, voicing, clean ending, clean transcript), one per sex picked and
   written as an ESpeech reference (24 kHz, -3 dBFS peak, the production reference finish).
2. ``f1.json``: one ``voiceover.f5_worker`` run (6 scenes x 2 seeds), every take trimmed and scored, one picked.
3. ``f2.json``: one WORLD subprocess for 6 scenes x 2 variants.
4. ``f3.json``: the 0D Fish takes fitted with ``atempo``.
5. ``score.json`` + ``report_0f.json`` / ``report_0f.md``: every arm of every scene scored with one scorer
   (``Scorer0C``), the ``0F-2`` variant picked, the pre-registered objective gate written down (before the pack).
6. ``blind_pack/`` + ``pack.json``: the video-synced blind pack (0D machinery: -12 dB ducking, -16 LUFS), the arm
   names only in ``key.json``; the report is updated with it. Viewer:
   ``subs_env/bin/python -m ui.blind_listen output/exp_m8_w0/w0f_whisper/blind_pack``.

``--dry-run`` only checks the inputs and prints the plan: no model is loaded, nothing is downloaded or written.
Downloaded dataset files are only read as audio / CSV; nothing is ever executed from ``--donors-dir``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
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
from stt.runner import REPO_ROOT, load_json
from utils.atomic_io import write_text_atomic

log = logging.getLogger("research.exp_m8_w0f_whisper")

STAGES: tuple[str, ...] = ("donors", "f1", "f2", "f3", "score", "pack")
W0D_DIR = REPO_ROOT / "output" / "exp_m8_w0" / "w0d_blind"
DEFAULT_SELECTION = W0D_DIR / "scenes_selection.json"
DEFAULT_OUT = REPO_ROOT / "output" / "exp_m8_w0" / "w0f_whisper"
SHARED = Path("~/subs_voiceover_shared").expanduser()
DEFAULT_DONORS_DIR = SHARED / "models" / "dialogs_ru_raw"
DEFAULT_WORLD_PYTHON = SHARED / "tmp_world_env" / "bin" / "python"

WHISPER_SCENES: tuple[str, ...] = ("g05_superman_perry_whisper_c213", "g06_superman_perry_whisper_c292",
                                   "g07_superman_lex_whisper_c532", "g15_survivor_genevieve_whisper_c298")
CONTROL_SCENES: tuple[str, ...] = ("g12_tar_leslie_neutral_c782", "g18_survivor_rick_neutral_c387")
SCENES: tuple[str, ...] = WHISPER_SCENES + CONTROL_SCENES

# --- donors (Dialogs, OpenRAIL) ---
DATASET_REPO = "langswap/dialogs-ru-emotional-conversations"
DATASET_LICENSE = "OpenRAIL"
WHISPER_LABEL = "whisper"  # the dataset's own label (not "whispered")
DONOR_SPEAKERS: dict[str, str] = {"male": "D", "female": "M"}  # Dima / Masha, the local dialogs_D_neutral / masha
DONOR_SECONDS = (5.0, 9.0)
CLIP_LEVEL = 0.999  # a sample this loud counts as clipped
MAX_CLIPPED_SHARE = 1e-4
MIN_DONOR_RMS_DBFS = -45.0  # quieter than this is too faint to clone
WHISPER_MAX_VOICED = 0.20  # a real whisper has (almost) no voiced frames
END_TAIL_S = 0.03  # the last 30 ms ...
END_MAX_TAIL_DB = -20.0  # ... must be this much quieter than the clip's speech (else the clip is cut off)

# --- arm 0F-1 ---
F1_ARM = "0F-1"
F1_SEEDS: tuple[int, ...] = (1001, 1002)

# --- arm 0F-2 (WORLD vocoder) ---
F2_ARM = "0F-2"
F2_VARIANTS: dict[str, dict[str, float]] = {
    "tilt_low": {"high_hz": 2000.0, "high_db": 3.0, "low_hz": 300.0, "low_db": -6.0},
    "tilt_high": {"high_hz": 2000.0, "high_db": 6.0, "low_hz": 350.0, "low_db": -10.0},
}
F2_TILT_WIDTH_OCT = 0.5  # the shelves turn over about half an octave
F2_LEVEL_DROP_DB = 10.0  # RMS below the M7 take ...
F2_LEVEL_RANGE_DB = (8.0, 12.0)  # ... and the accepted band
F2_PEAK = 0.98

# --- arm 0F-3 (atempo) ---
F3_ARM = "0F-3"
ATEMPO_CAP = 1.35
FIT_MARGIN_S = 0.02  # aim a little under the window: atempo's output length is not sample exact
MATERIAL_TEMPO = 1.02  # a fitted take at or below this tempo is not audibly different from the 0D take

# --- scoring and the gate (pre-registered in docs/m8_emotions_wave0fg_plan.md, section 2) ---
STRICT_TOL_S = 0.005
CER_WARN = 0.10  # ASR is weak on whispers: above this a warning to listen, not a fail
VOICED_REL = 0.5  # "clearly lower voicing": at most half of the M7 take's voiced ratio ...
VOICED_ABS = 0.10  # ... or at most this, whichever is larger
GATE_ARMS: tuple[str, ...] = (F1_ARM, F2_ARM, F3_ARM)

# --- blind pack ---
PACK_ARMS: tuple[str, ...] = ("M7_calm", F1_ARM, F2_ARM, F3_ARM, "Fish_direct_RU")
ARM_DESCRIPTIONS: dict[str, str] = {
    "M7_calm": "production: calm Russian reference -> ESpeech",
    F1_ARM: "Dialogs studio whisper clip (same sex) as the ESpeech reference",
    F2_ARM: "WORLD vocoder whisper over the M7_calm take (f0 = 0, ap = 1, spectral tilt)",
    F3_ARM: "Fish S2-Pro direct take fitted into the window with ffmpeg atempo",
    "Fish_direct_RU": "Fish S2-Pro direct take as chosen in 0D (no fitting)",
}
PACK_TITLE = "Шёпот в озвучке: слепое сравнение"
PACK_TAGS: tuple[str, ...] = ("Настоящий шёпот", "Не шёпот", "Чужой голос", "Неразборчиво",
                              "Искажение / брак", "Вылез за тайминг")
PACK_DESCRIPTION = ("Сцены из фильма и шоу. В каждой сцене несколько вариантов русской озвучки одной и той же "
                    "реплики, под буквами в случайном порядке. Оцените, какой вариант лучше передаёт манеру "
                    "оригинала (шёпот или спокойная речь), звучит разборчиво, чисто и тем же голосом.")
EXTRA_LEAK_WORDS: tuple[str, ...] = ("0F-1", "0F-2", "0F-3", "0F", "WORLD", "pyworld", "tilt_low", "tilt_high",
                                     "atempo", "Dialogs", "donor")

# The WORLD conversion, run with ``--world-python -I -c`` (never imported in subs_env). argv: job.json results.json
WORLD_CODE = r'''
import json, math, sys
import numpy as np
import pyworld
import soundfile as sf

def tilt_db(freqs, v, width):
    k = 4.0 / width
    f = np.maximum(freqs, 1.0)
    high = 1.0 / (1.0 + np.exp(-k * np.log2(f / v["high_hz"])))
    low = 1.0 / (1.0 + np.exp(k * np.log2(f / v["low_hz"])))
    return v["high_db"] * high + v["low_db"] * low

def rms_db(x):
    return 20 * math.log10(float(np.sqrt(np.mean(np.square(x)))) + 1e-12) if x.size else -240.0

job = json.load(open(sys.argv[1], encoding="utf-8"))
out = []
for item in job["items"]:
    rec = {"key": item["key"], "error": None}
    try:
        x, fs = sf.read(item["in_wav"], dtype="float64", always_2d=True)
        x = np.ascontiguousarray(x.mean(axis=1))
        f0, sp, ap = pyworld.wav2world(x, fs)
        f0 = np.zeros_like(f0)
        ap = np.ones_like(ap)
        fft = (sp.shape[1] - 1) * 2
        freqs = np.arange(sp.shape[1]) * fs / fft
        gain = 10.0 ** (tilt_db(freqs, item["variant"], job["width_oct"]) / 10.0)  # power domain
        y = pyworld.synthesize(np.ascontiguousarray(f0), np.ascontiguousarray(sp * gain[None, :]),
                               np.ascontiguousarray(ap), fs)
        bad = int((~np.isfinite(y)).sum())
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        synth_len = int(len(y))
        y = y[:len(x)] if len(y) >= len(x) else np.concatenate([y, np.zeros(len(x) - len(y))])
        m7_db, raw_db = rms_db(x), rms_db(y)
        target = m7_db - job["drop_db"]
        g = 10 ** ((target - raw_db) / 20.0) if raw_db > -200 else 1.0
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        limited = peak * g > job["peak"]
        if limited and peak > 0:
            g = job["peak"] / peak
        y = (y * g).astype(np.float32)
        sf.write(item["out_wav"] + ".tmp.wav", y, fs, subtype="PCM_16", format="WAV")
        import os
        os.replace(item["out_wav"] + ".tmp.wav", item["out_wav"])
        back, _ = sf.read(item["out_wav"], dtype="float32")
        rec.update(rate=int(fs), in_samples=int(len(x)), synth_samples=synth_len, out_samples=int(len(back)),
                   samples_equal=bool(len(back) == len(x)), nonfinite=bad, m7_rms_dbfs=round(m7_db, 2),
                   raw_rms_dbfs=round(raw_db, 2), out_rms_dbfs=round(rms_db(back.astype(np.float64)), 2),
                   gain_db=round(20 * math.log10(g), 2) if g > 0 else None, peak_limited=bool(limited),
                   out_peak=round(float(np.max(np.abs(back))) if back.size else 0.0, 4))
    except Exception as exc:
        rec["error"] = (type(exc).__name__ + ": " + str(exc))[:500]
    out.append(rec)
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
'''


# --- small helpers ----------------------------------------------------------------------------------------------------
def save_json(path: Path, data: Any) -> None:
    w0b.save_json(path, data)  # finite numbers, UTF-8, ensure_ascii=False, atomic


def loudness(path: Path) -> dict[str, Any]:
    """Level of a WAV before any mix normalization: RMS dBFS, integrated LUFS (``w0a.measure_loudness``), peak."""
    audio, rate = w0b.read_span(path, 0.0, 1e9)
    lufs, method = w0a.measure_loudness(audio, rate) if audio.size else (None, "empty")
    return {"seconds": round(len(audio) / rate, 3) if rate else None, "rate": rate,
            "rms_dbfs": round(w0b.rms_db(audio), 2), "lufs": w0b.num(lufs) and round(float(lufs), 2),
            "lufs_method": method, "peak": round(float(np.max(np.abs(audio))), 4) if audio.size else 0.0}


def scene_list(selection: Mapping[str, Any]) -> list[dict[str, Any]]:
    by_id = {s["id"]: s for s in selection["scenes"]}
    missing = [sid for sid in SCENES if sid not in by_id]
    if missing:
        raise SystemExit(f"the selection has no scene(s) {', '.join(missing)}")
    return [by_id[sid] for sid in SCENES]


def load_w0d(w0d_dir: Path) -> dict[str, Any]:
    """The 0D stage files 0F builds on (read only)."""
    return {name: load_json(w0d_dir / f"{name}.json") for name in ("prepare", "calm", "espeech", "fish")}


def m7_wav(w0d_dir: Path, sid: str) -> Path:
    return w0d_dir / "espeech_final" / "M7_calm" / f"{sid}__M7_calm.wav"


def fish_direct_wav(w0d_dir: Path, fish: Mapping[str, Any], espeech: Mapping[str, Any], sid: str) -> Path | None:
    """The line-level ``Fish_direct_RU`` take 0D chose and played: ``fish_final/<take>.native.wav`` (S2-Pro's own
    rate, already through the production trim by ``w0cf.native_listen_copy``; the ``.wav`` beside it is the same
    take trimmed at 24 kHz). Never trimmed again here."""
    arm = (((espeech.get("scenes") or {}).get(sid) or {}).get("arms") or {}).get("Fish_direct_RU") or {}
    if arm.get("listen_wav"):
        return Path(arm["listen_wav"])
    pick = (fish.get("direct_picks") or {}).get(sid)
    return None if not pick else w0d_dir / "fish_final" / f"{pick['take']}.native.wav"


# --- stage 1: donors --------------------------------------------------------------------------------------------------
def read_metadata(path: Path) -> list[dict[str, Any]]:
    """``metadata.csv`` of the dataset (``|``-separated) as rows with a float ``duration``."""
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="|"):
            try:
                row["duration"] = float(row.get("duration") or "nan")
            except ValueError:
                row["duration"] = math.nan
            rows.append(dict(row))
    return rows


def donor_candidates(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    lo, hi = DONOR_SECONDS
    speakers = set(DONOR_SPEAKERS.values())
    return [dict(r) for r in rows if r.get("emotion") == WHISPER_LABEL and r.get("speaker_id") in speakers
            and lo <= float(r["duration"]) <= hi]


def hf_fetch(filename: str, donors_dir: Path) -> Path:
    """One dataset file into ``donors_dir`` (kept when it is there already)."""
    target = donors_dir / filename
    if target.is_file():
        return target
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=DATASET_REPO, filename=filename, repo_type="dataset",
                                local_dir=str(donors_dir)))


def inspect_donor(path: Path, text: str) -> dict[str, Any]:
    """Acoustic checks of one candidate: clipping, level, voicing (``stt.ref_quality.measure_speech_manner``),
    a clean ending (the last 30 ms well under the speech level) and a clean transcript (``w0b.clean_ru_text``)."""
    import soundfile as sf

    from stt.ref_quality import measure_speech_manner

    info = sf.info(str(path))
    audio, rate = w0b.read_span(path, 0.0, 1e9)
    manner = measure_speech_manner(audio, rate, text)
    clipped = float(np.mean(np.abs(audio) >= CLIP_LEVEL)) if audio.size else 0.0
    rms = w0b.rms_db(audio)
    tail = audio[-max(1, int(END_TAIL_S * rate)):]
    tail_db = w0b.rms_db(tail) - rms
    lufs, method = w0a.measure_loudness(audio, rate)
    voiced = w0b.num(manner.get("voiced_ratio"))
    checks = {"clipping": clipped > MAX_CLIPPED_SHARE, "too_quiet": rms < MIN_DONOR_RMS_DBFS,
              "not_whisper": voiced is None or voiced > WHISPER_MAX_VOICED, "cut_off": tail_db > END_MAX_TAIL_DB,
              "dirty_text": not w0b.clean_ru_text(text)}
    return {"rate": rate, "channels": info.channels, "seconds": round(len(audio) / rate, 3),
            "peak": round(float(np.max(np.abs(audio))), 4) if audio.size else 0.0, "clipped_share": clipped,
            "rms_dbfs": round(rms, 2), "lufs": w0b.num(lufs) and round(float(lufs), 2), "lufs_method": method,
            "voiced_ratio": voiced, "f0_median_hz": w0b.num(manner.get("f0_median_hz")),
            "speech_s": w0b.num(manner.get("speech_s")), "tail_db_vs_rms": round(tail_db, 2),
            "problems": [k for k, bad in checks.items() if bad]}


def pick_donor(candidates: Sequence[Mapping[str, Any]], speaker: str) -> dict[str, Any] | None:
    """The speaker's whisper clip: no problem first, then the least voicing, then the length nearest to 7 s."""
    mine = [c for c in candidates if c["speaker_id"] == speaker and not c.get("error")]
    clean = [c for c in mine if not c["acoustic"]["problems"]]
    if not clean:
        return None
    return min(clean, key=lambda c: (c["acoustic"]["voiced_ratio"] if c["acoustic"]["voiced_ratio"] is not None
                                     else 1.0, abs(c["acoustic"]["seconds"] - 7.0)))


def write_donor_ref(src: Path, text: str, out: Path) -> dict[str, Any]:
    """The ESpeech reference of a donor clip as 0B/0D write theirs: 24 kHz mono, -3 dBFS peak
    (``w0b.stitch_reference``), the production reference finish (fades + 1 s of silence, ``stt.ru_samples.finish``);
    the plain transcript beside it."""
    from stt.ru_samples import RATE, finish

    audio, rate = w0b.read_span(src, 0.0, 1e9)
    ref = finish(w0b.stitch_reference([audio], rate, RATE), RATE)
    w0b.write_wav(out, ref, RATE, subtype="PCM_16")
    write_text_atomic(out.with_suffix(".txt"), text + "\n")
    return {"wav": str(out), "text": text, **loudness(out)}


def stage_donors(out_dir: Path, donors_dir: Path, force: bool = False,
                 fetch: Callable[[str, Path], Path] = hf_fetch) -> dict[str, Any]:
    """Stage 1: ``donors.json``: every candidate with its checks, one picked per sex, its reference written."""
    path = out_dir / "donors.json"
    if path.is_file() and not force:
        log.info("donors: %s exists, kept", path)
        return load_json(path)
    meta = donors_dir / "metadata.csv"
    if not meta.is_file():
        meta = fetch("metadata.csv", donors_dir)
    candidates = donor_candidates(read_metadata(meta))
    if not candidates:
        raise RuntimeError(f"no {WHISPER_LABEL!r} clips of speakers {sorted(DONOR_SPEAKERS.values())} in "
                           f"{DONOR_SECONDS[0]}-{DONOR_SECONDS[1]} s in {meta}")
    log.info("donors: %d whisper candidates to check", len(candidates))
    table = out_dir / "donors_candidates.json"  # kept even when no clip passes, to see why
    for cand in candidates:
        try:
            wav = fetch(str(cand["audio_path"]), donors_dir)
            cand["wav"] = str(wav)
            cand["acoustic"] = inspect_donor(wav, str(cand.get("text") or ""))
            cand["error"] = None
        except Exception as exc:  # noqa: BLE001 - one bad file never stops the stage; it is recorded
            cand["error"] = f"{type(exc).__name__}: {exc}"[:300]
            cand["acoustic"] = {"problems": ["error"]}
    save_json(table, candidates)
    picked: dict[str, Any] = {}
    for sex, speaker in DONOR_SPEAKERS.items():
        best = pick_donor(candidates, speaker)
        if best is None:
            raise RuntimeError(f"no clean whisper clip of speaker {speaker} ({sex}): see {table}")
        ref = write_donor_ref(Path(best["wav"]), str(best["text"]).strip(), out_dir / "donor_refs" / f"{sex}.wav")
        picked[sex] = {"speaker_id": speaker, "audio_path": best["audio_path"], "source_wav": best["wav"],
                       "text": best["text"], "accent_text": best.get("accent_text"),
                       "duration": best["duration"], "acoustic": best["acoustic"], "ref": ref}
        for cand in candidates:
            cand.setdefault("picked_as", None)
            if cand is best:
                cand["picked_as"] = sex
    report = {"dataset": DATASET_REPO, "license": DATASET_LICENSE, "label": WHISPER_LABEL,
              "seconds": list(DONOR_SECONDS), "speakers": DONOR_SPEAKERS, "metadata": str(meta),
              "checks": {"clip_level": CLIP_LEVEL, "max_clipped_share": MAX_CLIPPED_SHARE,
                         "min_rms_dbfs": MIN_DONOR_RMS_DBFS, "whisper_max_voiced": WHISPER_MAX_VOICED,
                         "end_tail_s": END_TAIL_S, "end_max_tail_db": END_MAX_TAIL_DB},
              "candidates": candidates, "picked": picked}
    save_json(path, report)
    return load_json(path)


# --- stage 2: arm 0F-1 ------------------------------------------------------------------------------------------------
def f1_jobs(scenes: Sequence[Mapping[str, Any]], prep: Mapping[str, Any], characters: Mapping[str, Mapping[str, Any]],
            donors: Mapping[str, Any], out_dir: Path, device: str) -> list[dict[str, Any]]:
    """The ``voiceover.f5_worker`` jobs (one per show settings group; the three shows share one): the show's
    production settings (``model``, ``nfe``, ``prefix``, ``slack_s``) with fixed seeds (``attempts`` 1, no rescue),
    every scene x ``F1_SEEDS``, the same-sex donor as the reference."""
    jobs: dict[str, dict[str, Any]] = {}
    for scene in scenes:
        character = characters[scene["character_id"]]
        sex = str(character.get("sex") or "")
        donor = (donors.get("picked") or {}).get(sex)
        if donor is None:
            raise RuntimeError(f"no whisper donor for {character['id']} (sex {sex!r})")
        line = prep["scenes"][scene["id"]]
        settings = {**character["f5"], "device": device, "attempts": 1,
                    "rescue": False, "retry_lost_words": False, "audio_check": "report"}
        job = jobs.setdefault(json.dumps(settings, ensure_ascii=False, sort_keys=True), {**settings, "items": []})
        for seed in F1_SEEDS:
            key = f"{scene['id']}__{F1_ARM}__s{seed}"
            job["items"].append({"key": key, "scene": scene["id"], "character": character["id"], "seed": seed,
                                 "take_seed": seed, "text": line["tts_text"], "duration": line["f5_duration"],
                                 "window_s": line["window_s"],
                                 **({"listen": line["listen"]} if line.get("listen") else {}),
                                 "ref_wav": donor["ref"]["wav"], "ref_text": donor["ref"]["text"],
                                 "out_wav": str(out_dir / "f1" / "raw" / f"{key}.wav")})
    return [j for j in jobs.values() if j["items"]]


def stress_errors(entry: Mapping[str, Any]) -> int:
    """Wrong stresses of a take: the listened words or every marked word, whichever found more."""
    return max(int(entry.get("stress_wrong") or 0), int(entry.get("stress_all_wrong") or 0))


def overflow_strict(entry: Mapping[str, Any]) -> bool | None:
    seconds, window = w0b.num(entry.get("seconds")), w0b.num(entry.get("window_s"))
    return None if seconds is None or window is None else seconds > window + STRICT_TOL_S


def f1_rank(entry: Mapping[str, Any]) -> tuple[Any, ...]:
    """0D's order for a cleaner take: made, then CER, then flags, then stress, then overflow."""
    return (bool(entry.get("error")), w0b.num(entry.get("cer")) if w0b.num(entry.get("cer")) is not None else 9.0,
            len(entry.get("audio_flags") or []) + len(entry.get("retry_flags") or []), stress_errors(entry),
            bool(overflow_strict(entry)), w0b.num(entry.get("overflow_s")) or 0.0)


def stage_f1(out_dir: Path, scenes: Sequence[Mapping[str, Any]], prep: Mapping[str, Any],
             characters: Mapping[str, Mapping[str, Any]], donors: Mapping[str, Any], scorer: Any,
             device: str = "cuda", force: bool = False,
             runner: Callable[[Path, Path, Path], None] = w0a.run_f5_worker) -> dict[str, Any]:
    """Stage 2: ``f1.json``. One worker run, then every take through the production trim (``w0cf.score_arm_line``,
    as 0D's ESpeech arms) and scored; raw and trimmed levels kept (nothing is loudness-normalized here: 0D
    normalizes only inside the pack mix); per scene the cleaner seed."""
    path = out_dir / "f1.json"
    if path.is_file() and not force:
        log.info("f1: %s exists, kept", path)
        return load_json(path)
    jobs = f1_jobs(scenes, prep, characters, donors, out_dir, device)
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
        work = out_dir / "f1" / f"job{n}"
        work.mkdir(parents=True, exist_ok=True)
        (out_dir / "f1" / "raw").mkdir(parents=True, exist_ok=True)
        job_path, results_path = work / "job.json", work / "results.json"
        write_text_atomic(job_path, json.dumps({**job, "items": todo}, ensure_ascii=False, indent=1))
        log.info("f1: ESpeech on %d takes (one f5_worker run)", len(todo))
        started = time.monotonic()
        runner(job_path, results_path, work / "f5_worker.log")
        log.info("f1: worker done in %.0f s", time.monotonic() - started)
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
        entry: dict[str, Any] = {k: item[k] for k in ("key", "scene", "character", "seed", "ref_wav", "ref_text")}
        entry.update(error=result.get("error"), worker_seed=result.get("seed"), worker_check=result.get("check"))
        raw = Path(item["out_wav"])
        if not entry["error"] and raw.is_file():
            final = out_dir / "f1" / "final" / f"{item['key']}.wav"
            scored = w0cf.score_arm_line(raw, item, characters[item["character"]], scorer, final)
            entry.update({k: v for k, v in scored.items() if k != "voice_print"})
            entry["raw_level"] = loudness(raw)
            entry["final_level"] = loudness(final)
            entry["trim_removed_s"] = round(entry["raw_level"]["seconds"] - entry["final_level"]["seconds"], 3)
            entry["overflow_strict"] = overflow_strict(entry)
            entry["stress_errors"] = stress_errors(entry)
        elif not entry["error"]:
            entry["error"] = "no take"
        takes.append(entry)
    picks: dict[str, Any] = {}
    for scene in scenes:
        mine = [t for t in takes if t["scene"] == scene["id"]]
        made = [t for t in mine if not t.get("error")]
        best = min(made, key=f1_rank) if made else None
        for take in mine:
            take["picked"] = best is not None and take["key"] == best["key"]
        picks[scene["id"]] = None if best is None else {"key": best["key"], "seed": best["seed"], "wav": best["wav"]}
    report = {"arm": F1_ARM, "seeds": list(F1_SEEDS), "jobs": [{k: v for k, v in j.items() if k != "items"}
                                                              for j in jobs],
              "pick_order": "made, CER, flags, stress errors, strict overflow", "takes": takes, "picks": picks}
    save_json(path, report)
    return load_json(path)


# --- stage 3: arm 0F-2 (WORLD) ----------------------------------------------------------------------------------------
def run_world(job: Mapping[str, Any], work: Path, world_python: Path) -> list[dict[str, Any]]:
    """The WORLD conversion in its own environment (``python -I -c WORLD_CODE``, CPU)."""
    work.mkdir(parents=True, exist_ok=True)
    job_path, out = work / "job.json", work / "results.json"
    write_text_atomic(job_path, json.dumps(job, ensure_ascii=False, indent=1))
    proc = subprocess.run([str(world_python), "-I", "-c", WORLD_CODE, str(job_path), str(out)], cwd=str(work),
                          capture_output=True, text=True)
    write_text_atomic(work / "world.log", proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"WORLD subprocess failed ({proc.returncode}): {proc.stderr[-800:]}")
    return list(load_json(out))


def stage_f2(out_dir: Path, scenes: Sequence[Mapping[str, Any]], w0d_dir: Path, world_python: Path,
             force: bool = False, runner: Callable[[Mapping[str, Any], Path, Path], list[dict[str, Any]]] = run_world
             ) -> dict[str, Any]:
    """Stage 3: ``f2.json``: every ``M7_calm`` take in both tilt variants, the same sample count, the level
    ``F2_LEVEL_DROP_DB`` under the M7 take (peak at most ``F2_PEAK``); levels before and after measured."""
    path = out_dir / "f2.json"
    if path.is_file() and not force:
        log.info("f2: %s exists, kept", path)
        return load_json(path)
    items = []
    for scene in scenes:
        for name, variant in F2_VARIANTS.items():
            key = f"{scene['id']}__{F2_ARM}_{name}"
            items.append({"key": key, "scene": scene["id"], "variant_name": name, "variant": variant,
                          "in_wav": str(m7_wav(w0d_dir, scene["id"])),
                          "out_wav": str(out_dir / "f2" / name / f"{key}.wav")})
    for name in F2_VARIANTS:
        (out_dir / "f2" / name).mkdir(parents=True, exist_ok=True)
    job = {"width_oct": F2_TILT_WIDTH_OCT, "drop_db": F2_LEVEL_DROP_DB, "peak": F2_PEAK, "items": items}
    started = time.monotonic()
    results = {r["key"]: r for r in runner(job, out_dir / "f2" / "work", world_python)}
    seconds = round(time.monotonic() - started, 1)
    takes = []
    lo, hi = F2_LEVEL_RANGE_DB
    for item in items:
        result = results.get(item["key"]) or {"error": "no result from the WORLD subprocess"}
        entry = {**{k: item[k] for k in ("key", "scene", "variant_name", "variant", "in_wav")}, **result}
        if not result.get("error") and Path(item["out_wav"]).is_file():
            entry["wav"] = item["out_wav"]
            entry["m7_level"] = loudness(Path(item["in_wav"]))
            entry["level"] = loudness(Path(item["out_wav"]))
            drop = float(entry["m7_level"]["rms_dbfs"]) - float(entry["level"]["rms_dbfs"])
            entry["drop_vs_m7_db"] = round(drop, 2)
            entry["level_ok"] = lo <= drop <= hi and entry["level"]["peak"] <= F2_PEAK + 1e-3
        takes.append(entry)
    report = {"arm": F2_ARM, "variants": F2_VARIANTS, "width_oct": F2_TILT_WIDTH_OCT,
              "level_drop_db": F2_LEVEL_DROP_DB, "level_range_db": list(F2_LEVEL_RANGE_DB), "peak": F2_PEAK,
              "world_python": str(world_python), "wall_seconds": seconds, "takes": takes}
    save_json(path, report)
    return load_json(path)


# --- stage 4: arm 0F-3 (atempo) ---------------------------------------------------------------------------------------
def atempo_plan(seconds: float, window_s: float) -> tuple[float, bool]:
    """``(tempo, overflow)``: 1.0 when the take fits; else the tempo to fit ``window_s`` (gently aiming
    ``FIT_MARGIN_S`` under when ``seconds / window_s <= ATEMPO_CAP``), capped at ``ATEMPO_CAP`` (``overflow`` is
    True when ``seconds / window_s > ATEMPO_CAP``)."""
    if seconds <= window_s:
        return 1.0, False
    raw_ratio = seconds / max(1e-3, window_s)
    if raw_ratio > ATEMPO_CAP:
        return ATEMPO_CAP, True
    tempo = min(ATEMPO_CAP, seconds / max(1e-3, window_s - FIT_MARGIN_S))
    return round(tempo, 4), False


def apply_atempo(src: Path, tempo: float, out: Path) -> None:
    from utils.ffmpeg import ffmpeg_exe

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.tmp.wav")
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-af",
                    f"atempo={tempo:.4f}", "-c:a", "pcm_s16le", str(tmp)], check=True, capture_output=True)
    tmp.replace(out)


def stage_f3(out_dir: Path, scenes: Sequence[Mapping[str, Any]], prep: Mapping[str, Any], w0d_dir: Path,
             d0: Mapping[str, Any], force: bool = False,
             tempo_fn: Callable[[Path, float, Path], None] = apply_atempo) -> dict[str, Any]:
    """Stage 4: ``f3.json``. Source: the 0D ``Fish_direct_RU`` pick (``.native.wav``: already through the show's
    production trim, so it is not trimmed twice); fitted with ``atempo`` when longer than the window."""
    path = out_dir / "f3.json"
    if path.is_file() and not force:
        log.info("f3: %s exists, kept", path)
        return load_json(path)
    takes = []
    for scene in scenes:
        sid = scene["id"]
        src = fish_direct_wav(w0d_dir, d0["fish"], d0["espeech"], sid)
        entry: dict[str, Any] = {"scene": sid, "source_take": ((d0["fish"].get("direct_picks") or {}).get(sid)
                                                               or {}).get("take"),
                                 "source_wav": str(src) if src else None,
                                 "trim": "already applied by 0D (native_listen_copy, show trim "
                                         f"{json.dumps(prep['shows'][scene['show']]['f5'].get('trim'))})"}
        if src is None or not src.is_file():
            takes.append({**entry, "error": "no 0D Fish_direct_RU take"})
            continue
        window = float(prep["scenes"][sid]["window_s"])
        before = loudness(src)
        tempo, capped = atempo_plan(float(before["seconds"]), window)
        out = out_dir / "f3" / f"{sid}__{F3_ARM}.wav"
        if tempo == 1.0:
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out)
        else:
            tempo_fn(src, tempo, out)
        after = loudness(out)
        takes.append({**entry, "error": None, "wav": str(out), "window_s": window, "source_level": before,
                      "level": after, "atempo": tempo, "changed": tempo != 1.0, "capped": capped,
                      "overflow": capped or after["seconds"] > window + STRICT_TOL_S,
                      "material": tempo > MATERIAL_TEMPO})
    report = {"arm": F3_ARM, "atempo_cap": ATEMPO_CAP, "fit_margin_s": FIT_MARGIN_S, "material_tempo": MATERIAL_TEMPO,
              "takes": takes}
    save_json(path, report)
    return load_json(path)


# --- stage 5: scores, the 0F-2 pick and the gate ----------------------------------------------------------------------
def arm_sources(scene: Mapping[str, Any], w0d_dir: Path, d0: Mapping[str, Any], f1: Mapping[str, Any],
                f2: Mapping[str, Any], f3: Mapping[str, Any]) -> dict[str, Path | None]:
    """Every take of a scene to score: ``M7_calm``, both ``0F-1`` seeds, both ``0F-2`` variants, ``0F-3`` and the
    0D ``Fish_direct_RU`` baseline (None when it is missing)."""
    sid = scene["id"]
    out: dict[str, Path | None] = {"M7_calm": m7_wav(w0d_dir, sid)}
    for take in f1.get("takes") or []:
        if take["scene"] == sid:
            out[f"{F1_ARM}_s{take['seed']}"] = None if take.get("error") else Path(take["wav"])
    for take in f2.get("takes") or []:
        if take["scene"] == sid:
            out[f"{F2_ARM}_{take['variant_name']}"] = None if take.get("error") else Path(take["wav"])
    for take in f3.get("takes") or []:
        if take["scene"] == sid:
            out[F3_ARM] = None if take.get("error") else Path(take["wav"])
    out["Fish_direct_RU"] = fish_direct_wav(w0d_dir, d0["fish"], d0["espeech"], sid)
    return out


def score_take(src: Path, item: Mapping[str, Any], character: Mapping[str, Any], scorer: Any, scratch: Path
               ) -> dict[str, Any]:
    """One finished take scored like 0D's arms (``w0cf.score_arm_line``) without another trim: a 24 kHz copy in
    ``scratch`` goes through the scorer with the trim switched off, so timing and level stay the take's own. The
    level (RMS, LUFS, peak) is measured on the take itself."""
    audio, rate = w0b.read_span(src, 0.0, 1e9)
    from stt.ru_samples import RATE

    w0b.write_wav(scratch, w0b.resample(audio, rate, RATE), RATE, subtype="FLOAT")
    no_trim = {**character, "f5": {**character["f5"], "trim": {"edge_enabled": False, "pauses_enabled": False}}}
    entry = w0cf.score_arm_line(scratch, item, no_trim, scorer, scratch)
    level = loudness(src)
    entry.update(source_wav=str(src), level=level, rms_dbfs=level["rms_dbfs"], lufs=level["lufs"])
    entry["overflow_strict"] = overflow_strict(entry)
    entry["stress_errors"] = stress_errors(entry)
    entry["cos_centroid"] = entry.get("cos_to_centroid")
    entry["defects"] = list(entry.get("audio_flags") or [])
    entry["missing_words"] = missing_words(item["text"], str(entry.get("heard") or ""))
    return entry


def missing_words(marked: str, heard: str) -> list[str]:
    """Words of the line the recognizer did not hear (letters only, ё = е)."""
    def words(text: str) -> list[str]:
        return re.findall(r"[а-я]+", text.lower().replace("ё", "е").replace("+", ""))

    got = set(words(heard))
    return [w for w in words(marked) if w not in got]


def pick_f2_variant(scenes_out: Mapping[str, Any]) -> dict[str, Any]:
    """The ``0F-2`` variant for the pack, over the whisper scenes: fewest acoustic flags, then the lowest mean CER,
    then the lowest mean voiced ratio."""
    table = {}
    for name in F2_VARIANTS:
        rows = [scenes_out[sid]["arms"].get(f"{F2_ARM}_{name}") or {"error": "missing"} for sid in WHISPER_SCENES]
        made = [r for r in rows if not r.get("error")]
        table[name] = {"made": len(made), "flag_scenes": sum(bool(r.get("defects")) for r in made),
                       "mean_cer": w0b.mean(r.get("cer") for r in made),
                       "mean_voiced_ratio": w0b.mean(r.get("voiced_ratio") for r in made)}
    best = min(table, key=lambda n: (-table[n]["made"], table[n]["flag_scenes"],
                                     table[n]["mean_cer"] if table[n]["mean_cer"] is not None else 9.0,
                                     table[n]["mean_voiced_ratio"] if table[n]["mean_voiced_ratio"] is not None
                                     else 9.0))
    return {"picked": best, "order": "made, flag scenes, mean CER, mean voiced ratio (whisper scenes)",
            "table": table}


def voiced_clearly_lower(entry: Mapping[str, Any], m7: Mapping[str, Any]) -> bool:
    vr, base = w0b.num(entry.get("voiced_ratio")), w0b.num(m7.get("voiced_ratio"))
    if vr is None:
        return False
    return vr <= max(VOICED_ABS, VOICED_REL * (base if base is not None else 0.0))


def evaluate_gate(scenes_out: Mapping[str, Any], f3: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The objective half of the pre-registered gate, per arm over the 4 whisper scenes: 0 overflow (0D production
    ``overflows`` with ``OVERFLOW_TOL_S`` slack, plus ``f3`` ``atempo`` cap overflow for ``0F-3``), voicing clearly
    lower than M7 on all 4, 0 acoustic flags, and for ``0F-1`` 0 stress errors. Strict ``> window_s + 5ms`` counts
    are also recorded for transparency. CER over ``CER_WARN`` is a warning to listen, not a fail."""
    f3_by_scene = {t["scene"]: t for t in (f3 or {}).get("takes") or []}
    out: dict[str, Any] = {}
    for arm in GATE_ARMS:
        rows = {sid: scenes_out[sid]["arms"].get(arm) or {"error": "missing"} for sid in WHISPER_SCENES}
        made = {sid: r for sid, r in rows.items() if not r.get("error")}
        m7 = {sid: scenes_out[sid]["arms"].get("M7_calm") or {} for sid in WHISPER_SCENES}
        def _is_overflow(sid: str, r: Mapping[str, Any]) -> bool:
            if arm == F3_ARM:
                return bool(r.get("overflows") or (f3_by_scene.get(sid) or {}).get("overflow"))
            return bool(r.get("overflows"))

        checks = {
            "made_all": len(made) == len(WHISPER_SCENES),
            "overflow_0": all(not _is_overflow(sid, r) for sid, r in made.items()),
            "voiced_clearly_lower_all": all(voiced_clearly_lower(r, m7[sid]) for sid, r in made.items()),
            "acoustic_flags_0": all(not r.get("defects") for r in made.values()),
        }
        if arm == F1_ARM:
            checks["stress_errors_0"] = all(int(r.get("stress_errors") or 0) == 0 for r in made.values())
        out[arm] = {"checks": checks, "passes": all(checks.values()),
                    "overflow_scenes": [s for s, r in made.items() if _is_overflow(s, r)],
                    "overflow_strict_scenes": [s for s, r in made.items() if r.get("overflow_strict")],
                    "voiced_not_lower": [s for s, r in made.items() if not voiced_clearly_lower(r, m7[s])],
                    "flag_scenes": {s: r.get("defects") for s, r in made.items() if r.get("defects")},
                    "stress_error_scenes": [s for s, r in made.items() if int(r.get("stress_errors") or 0)],
                    "cer_warnings": {s: r.get("cer") for s, r in made.items()
                                     if (w0b.num(r.get("cer")) or 0.0) > CER_WARN},
                    "missing": [s for s, r in rows.items() if r.get("error")]}
    return out


def stage_score(out_dir: Path, scenes: Sequence[Mapping[str, Any]], prep: Mapping[str, Any],
                characters: Mapping[str, Mapping[str, Any]], w0d_dir: Path, d0: Mapping[str, Any],
                f1: Mapping[str, Any], f2: Mapping[str, Any], f3: Mapping[str, Any], scorer: Any,
                force: bool = False) -> dict[str, Any]:
    """Stage 5: ``score.json``: every take of every scene scored by one scorer, deltas against the scene's M7 take,
    the ``0F-1`` winner and the picked ``0F-2`` variant under their arm names, and the gate."""
    path = out_dir / "score.json"
    if path.is_file() and not force:
        log.info("score: %s exists, kept", path)
        return load_json(path)
    scenes_out: dict[str, Any] = {}
    for scene in scenes:
        sid = scene["id"]
        character = characters[scene["character_id"]]
        line = prep["scenes"][sid]
        item = {"text": line["tts_text"], "listen": line.get("listen") or [], "window_s": line["window_s"]}
        arms: dict[str, Any] = {}
        prints: dict[str, Any] = {}
        for arm, src in arm_sources(scene, w0d_dir, d0, f1, f2, f3).items():
            if src is None or not src.is_file():
                arms[arm] = {"arm": arm, "error": "missing", "source_wav": str(src) if src else None}
                continue
            entry = score_take(src, item, character, scorer, out_dir / "score_audio" / arm / f"{sid}.wav")
            prints[arm] = entry.pop("voice_print", None)
            arms[arm] = {"arm": arm, "error": None, **entry}
        m7 = arms.get("M7_calm") or {}
        for arm, entry in arms.items():
            if entry.get("error"):
                continue
            entry["cos_m7"] = w0b.cosine(prints.get(arm), prints.get("M7_calm"))
            for key in ("rms_dbfs", "lufs", "voiced_ratio", "f0_median_hz", "seconds"):
                entry[f"delta_{key}_vs_m7"] = w0ci.diff(entry.get(key), m7.get(key))
            entry["f0_shift_st_vs_m7"] = w0ci.semitones(entry.get("f0_median_hz"), m7.get("f0_median_hz"))
        pick = (f1.get("picks") or {}).get(sid)
        if pick and arms.get(f"{F1_ARM}_s{pick['seed']}"):
            arms[F1_ARM] = {**arms[f"{F1_ARM}_s{pick['seed']}"], "arm": F1_ARM, "seed": pick["seed"]}
        scenes_out[sid] = {"emotion": scene["emotion"], "show": scene["show"], "character": scene["character_id"],
                           "window_s": line["window_s"], "arms": arms}
    f2_pick = pick_f2_variant(scenes_out)
    for sid in SCENES:
        chosen = scenes_out[sid]["arms"].get(f"{F2_ARM}_{f2_pick['picked']}")
        if chosen:
            scenes_out[sid]["arms"][F2_ARM] = {**chosen, "arm": F2_ARM, "variant": f2_pick["picked"]}
    report = {"scenes": scenes_out, "f2_pick": f2_pick, "gate": evaluate_gate(scenes_out, f3),
              "gate_rules": gate_rules()}
    save_json(path, report)
    return load_json(path)


def gate_rules() -> dict[str, Any]:
    return {"scenes": list(WHISPER_SCENES), "controls": list(CONTROL_SCENES),
            "overflow": (f"0D production slack (overflow_s > {w0cf.OVERFLOW_TOL_S} s) for 0F-1/0F-2; "
                         f"strict > window_s + {STRICT_TOL_S} s or atempo > {ATEMPO_CAP} for 0F-3"),
            "voiced_clearly_lower":
            f"voiced_ratio <= max({VOICED_ABS}, {VOICED_REL} x M7 voiced_ratio) on all whisper scenes",
            "acoustic_flags": "0 (voiceover.audio_quality retry flags)", "stress": f"{F1_ARM} only: 0 errors",
            "cer_warning": CER_WARN, "blind_half": "wins/ties vs M7_calm on >= 3/4 whisper scenes, loses <= 1/4, "
            "whisper-group score >= 90%; controls clearly worse or equal (from the listening, not here)"}


# --- report -----------------------------------------------------------------------------------------------------------
REPORT_ARMS: tuple[str, ...] = ("M7_calm", f"{F1_ARM}_s1001", f"{F1_ARM}_s1002", F1_ARM, f"{F2_ARM}_tilt_low",
                                f"{F2_ARM}_tilt_high", F2_ARM, F3_ARM, "Fish_direct_RU")
LINE_KEYS = ("seconds", "window_s", "overflow_s", "overflow_strict", "overflows", "rms_dbfs", "lufs",
             "delta_rms_dbfs_vs_m7", "delta_lufs_vs_m7", "voiced_ratio", "delta_voiced_ratio_vs_m7", "f0_median_hz",
             "delta_f0_median_hz_vs_m7", "cer", "heard", "missing_words", "stress_checked", "stress_wrong",
             "stress_all_checked", "stress_all_wrong", "stress_errors", "audio_flags", "defects", "cos_centroid",
             "cos_m7", "arousal", "variant", "seed", "source_wav")


def build_report(donors: Mapping[str, Any], f1: Mapping[str, Any], f2: Mapping[str, Any], f3: Mapping[str, Any],
                 score: Mapping[str, Any], pack: Mapping[str, Any] | None) -> dict[str, Any]:
    lines = {sid: {arm: ({k: e.get(k) for k in LINE_KEYS if k in e} if not e.get("error")
                         else {"error": e.get("error")})
                   for arm, e in s["arms"].items()} for sid, s in score["scenes"].items()}
    picked = {sex: {k: d.get(k) for k in ("speaker_id", "audio_path", "text", "duration")} |
              {"voiced_ratio": d["acoustic"].get("voiced_ratio"), "rms_dbfs": d["acoustic"].get("rms_dbfs")}
              for sex, d in (donors.get("picked") or {}).items()}
    return {"schema": "m8_w0f_report/1", "plan": "docs/m8_emotions_wave0fg_plan.md#2",
            "scenes": {"whisper": list(WHISPER_SCENES), "controls": list(CONTROL_SCENES)},
            "arms": ARM_DESCRIPTIONS, "donors": picked,
            "f1_picks": f1.get("picks"), "f2_pick": score.get("f2_pick"),
            "f2_levels": {t["key"]: {k: t.get(k) for k in ("drop_vs_m7_db", "level_ok", "samples_equal",
                                                            "nonfinite", "peak_limited")}
                          for t in f2.get("takes") or []},
            "f3_fit": {t["scene"]: {k: t.get(k) for k in ("atempo", "changed", "capped", "overflow", "material")}
                       for t in f3.get("takes") or []},
            "gate_rules": score.get("gate_rules"), "gate": score.get("gate"), "lines": lines,
            "pack": None if pack is None else {k: pack.get(k) for k in (
                "pack_dir", "groups", "skipped", "dropped_baseline", "seed", "duplicates_ok", "leaks", "viewer")}}


def _f(value: Any, digits: int = 3) -> str:
    return w0a._fmt(value, digits)


def render_markdown(report: Mapping[str, Any]) -> str:
    out = ["# Milestone 8 Wave 0F: whisper suite", "",
           "Scenes: whisper " + ", ".join(f"`{s}`" for s in WHISPER_SCENES) + "; controls "
           + ", ".join(f"`{s}`" for s in CONTROL_SCENES) + ".", "",
           "Arms: " + "; ".join(f"`{a}`: {d}" for a, d in report["arms"].items()) + ".", "", "## Donors (0F-1)", ""]
    out += w0b._table(["sex", "speaker", "file", "text", "s", "voiced", "RMS dBFS"],
                      [[sex, d["speaker_id"], d["audio_path"], d["text"], _f(d["duration"], 2), _f(d["voiced_ratio"]),
                        _f(d["rms_dbfs"], 1)] for sex, d in report["donors"].items()])
    pick = report.get("f2_pick") or {}
    out += ["## 0F-2 variant", "", f"Picked: `{pick.get('picked')}` ({pick.get('order')}).", ""]
    out += w0b._table(["variant", "made", "flag scenes", "mean CER", "mean voiced"],
                      [[n, str(t["made"]), str(t["flag_scenes"]), _f(t["mean_cer"]), _f(t["mean_voiced_ratio"])]
                       for n, t in (pick.get("table") or {}).items()])
    out += ["## Objective gate (pre-registered, whisper scenes only)", ""]
    rules = report.get("gate_rules") or {}
    out += [f"- {k}: {v}" for k, v in rules.items() if k not in ("scenes", "controls")] + [""]
    rows = []
    for arm, verdict in (report.get("gate") or {}).items():
        c = verdict["checks"]
        rows.append([arm, "PASS" if verdict["passes"] else "FAIL", *("yes" if c.get(k) else "no" if k in c else "-"
                     for k in ("made_all", "overflow_0", "voiced_clearly_lower_all", "acoustic_flags_0",
                               "stress_errors_0")),
                     ", ".join(f"{s.split('_')[0]} {_f(v)}" for s, v in verdict["cer_warnings"].items()) or "-"])
    out += w0b._table(["arm", "objective", "made", "0 overflow", "voicing lower", "0 flags", "0 stress err",
                       "CER warnings"], rows)
    out += ["The blind half of the gate (wins/ties vs M7 on >= 3/4 whisper scenes, >= 90%) needs the listening.", "",
            "## Per scene", ""]
    head = ["arm", "s / window", "over", "RMS dBFS (Δ M7)", "LUFS (Δ M7)", "voiced (Δ)", "F0 Hz", "CER", "missing",
            "stress✗", "flags", "cos M7", "cos hero"]
    for sid, arms in report["lines"].items():
        out += [f"### {sid}", ""]
        body = []
        for arm in REPORT_ARMS:
            e = arms.get(arm)
            if e is None:
                continue
            if e.get("error"):
                body.append([arm, e["error"], *["-"] * (len(head) - 2)])
                continue
            body.append([arm, f"{_f(e.get('seconds'), 2)} / {_f(e.get('window_s'), 2)}",
                         "YES" if e.get("overflows") else ("slack" if e.get("overflow_strict") else "no"),
                         f"{_f(e.get('rms_dbfs'), 1)} ({_f(e.get('delta_rms_dbfs_vs_m7'), 1)})",
                         f"{_f(e.get('lufs'), 1)} ({_f(e.get('delta_lufs_vs_m7'), 1)})",
                         f"{_f(e.get('voiced_ratio'), 2)} ({_f(e.get('delta_voiced_ratio_vs_m7'), 2)})",
                         _f(e.get("f0_median_hz"), 0), _f(e.get("cer")), ", ".join(e.get("missing_words") or []) or "-",
                         str(e.get("stress_errors", "-")), ", ".join(e.get("defects") or []) or "-",
                         _f(e.get("cos_m7"), 2), _f(e.get("cos_centroid"), 2)])
        out += w0b._table(head, body)
    out += ["## 0F-3 fitting", ""]
    out += w0b._table(["scene", "atempo", "changed", "capped", "overflow", "material"],
                      [[s, _f(v.get("atempo"), 3), str(v.get("changed")), str(v.get("capped")), str(v.get("overflow")),
                        str(v.get("material"))] for s, v in (report.get("f3_fit") or {}).items()])
    pack = report.get("pack")
    out += ["## Blind pack", ""]
    if not pack:
        out += ["Not built yet (the gate above is written first, per the plan).", ""]
    else:
        out += [f"`{pack['pack_dir']}`: {len(pack['groups'])} groups (seed {pack['seed']}), duplicates ok: "
                f"{pack.get('duplicates_ok')}, leaks: {len(pack.get('leaks') or [])}.", "",
                f"Viewer: `{pack.get('viewer')}`", ""]
        out += w0b._table(["group", "scene", "emotion", "arms", "Fish_direct_RU baseline"],
                          [[g, v["scene"], v["emotion"], ", ".join(v["arms"]),
                            (pack.get("dropped_baseline") or {}).get(v["scene"]) or "kept"]
                           for g, v in pack["groups"].items()])
        if pack.get("skipped"):
            out += ["Skipped: " + ", ".join(f"{k} ({v})" for k, v in pack["skipped"].items()), ""]
    return "\n".join(out) + "\n"


def write_report(out_dir: Path, donors: Mapping[str, Any], f1: Mapping[str, Any], f2: Mapping[str, Any],
                 f3: Mapping[str, Any], score: Mapping[str, Any], pack: Mapping[str, Any] | None) -> dict[str, Any]:
    report = build_report(donors, f1, f2, f3, score, pack)
    save_json(out_dir / "report_0f.json", report)
    write_text_atomic(out_dir / "report_0f.md", render_markdown(report))
    return load_json(out_dir / "report_0f.json")


# --- stage 6: blind pack ----------------------------------------------------------------------------------------------
def extra_leaks(pack_dir: Path, public_texts: Iterable[str]) -> list[str]:
    """``w0d.find_leaks`` plus the 0F arm words (``EXTRA_LEAK_WORDS``), the same way."""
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
        "3. Поставьте оценку каждому варианту: манера (шёпот там, где шепчут), разборчивость, тот же голос, чистота.",
        "4. Отмечайте метки: " + ", ".join(f"«{t}»" for t in PACK_TAGS) + ".",
        "", "Ключ к вариантам раскрывается только после оценки всех сцен.", ""])


def pack_arms(sid: str, score: Mapping[str, Any], f3: Mapping[str, Any]) -> tuple[dict[str, Path], str | None]:
    """The line WAVs of a group (``PACK_ARMS`` that were made) and why the ``Fish_direct_RU`` baseline was dropped
    (None when kept): it goes when ``0F-3`` did not change the take materially (tempo <= ``MATERIAL_TEMPO``)."""
    arms = score["scenes"][sid]["arms"]
    out: dict[str, Path] = {}
    for arm in PACK_ARMS:
        entry = arms.get(arm) or {}
        if not entry.get("error") and entry.get("source_wav") and Path(entry["source_wav"]).is_file():
            out[arm] = Path(entry["source_wav"])
    fit = next((t for t in f3.get("takes") or [] if t["scene"] == sid), None)
    dropped = None
    if F3_ARM in out and "Fish_direct_RU" in out and fit and not fit.get("material"):
        dropped = (f"{F3_ARM} did not change the 0D take materially (atempo {fit.get('atempo')} <= "
                   f"{MATERIAL_TEMPO}): the baseline would be a duplicate")
        out.pop("Fish_direct_RU")
    return out, dropped


def stage_pack(out_dir: Path, selection: Mapping[str, Any], scenes: Sequence[Mapping[str, Any]],
               prep: Mapping[str, Any], characters: Mapping[str, Mapping[str, Any]], w0d_dir: Path,
               score: Mapping[str, Any], f3: Mapping[str, Any], seed: int = 42, force: bool = False,
               finisher: Callable[..., Any] | None = None,
               video_cutter: Callable[[Path, float, float, Path], None] = w0d.cut_video) -> dict[str, Any]:
    """Stage 6: ``blind_pack/`` built as 0D's ``stage_pack`` builds it (same window, the voice at -18 LUFS over the
    original ducked 12 dB, the scene mix at -16 LUFS, the 0D ``orig.wav`` / ``scene.mp4`` reused), with the 0F arms;
    leaks and duplicates checked."""
    from ui.blind_listen import ManifestGroup, ManifestVariant, check_duplicates, write_pack_manifest

    pack_dir, src_dir, path = out_dir / "blind_pack", out_dir / "pack_src", out_dir / "pack.json"
    if path.is_file() and (pack_dir / "blind_pack.json").is_file() and not force:
        log.info("pack: %s exists, kept", pack_dir)
        return load_json(path)
    if pack_dir.exists():
        backup = out_dir / f"blind_pack_backup_{time.strftime('%Y%m%d_%H%M%S')}"
        pack_dir.rename(backup)
        log.warning("pack: existing blind_pack preserved in %s", backup)
    groups: list[Any] = []
    group_map: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    dropped: dict[str, str] = {}
    public: set[str] = set()
    for scene in w0d.mixed_order(scenes, seed):
        sid = scene["id"]
        voices, why = pack_arms(sid, score, f3)
        if why:
            dropped[sid] = why
        if len(voices) < 2:
            skipped[sid] = f"only {len(voices)} usable variant(s)"
            continue
        character = characters[scene["character_id"]]
        line = prep["scenes"][sid]
        show = prep["shows"][scene["show"]]
        win_start, win_end = float(line["win_start"]), float(line["win_end"])
        folder = src_dir / sid
        old = w0d_dir / "pack_src" / sid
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
            entry = score["scenes"][sid]["arms"].get(arm) or {}
            info = {k: entry.get(k) for k in LINE_KEYS if k in entry and k not in ("heard", "source_wav")}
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
    write_text_atomic(pack_dir / "README.txt", readme_text(len(groups)))
    leaks = extra_leaks(pack_dir, public)
    if leaks:
        raise RuntimeError("the blind pack leaks variant names: " + "; ".join(leaks[:10]))
    duplicates = check_duplicates(pack_dir, decode_audio=True)
    if not duplicates["ok"]:
        raise RuntimeError(f"the blind pack has duplicate variants: {json.dumps(duplicates, ensure_ascii=False)}")
    rel = pack_dir.relative_to(REPO_ROOT) if pack_dir.is_relative_to(REPO_ROOT) else pack_dir
    report = {"pack_dir": str(pack_dir), "seed": seed, "groups": group_map, "skipped": skipped,
              "dropped_baseline": dropped, "duplicates_ok": True, "leaks": [],
              "viewer": f"subs_env/bin/python -m ui.blind_listen {rel}"}
    save_json(path, report)
    return load_json(path)


# --- dry run and CLI --------------------------------------------------------------------------------------------------
def dry_run(selection_path: Path, out_dir: Path, donors_dir: Path, world_python: Path,
            w0d_dir: Path = W0D_DIR) -> list[str]:
    """What a run would do, from the files only (no model, no download, nothing written); problems start with
    ``MISSING``."""
    lines = [f"out dir: {out_dir} ({'exists' if out_dir.exists() else 'will be created'})"]

    def check(name: str, path: Path, missing: str = "MISSING") -> None:
        lines.append(f"{'ok' if path.exists() else missing}: {name} ({path})")

    check("f5_env", REPO_ROOT / "f5_env" / "bin" / "python")
    check("WORLD python (pyworld)", world_python)
    try:
        import huggingface_hub  # noqa: F401

        lines.append("ok: huggingface_hub importable")
    except ImportError:
        lines.append("MISSING: huggingface_hub in subs_env")
    check("dataset metadata.csv", donors_dir / "metadata.csv", "note (will be downloaded)")
    if (donors_dir / "metadata.csv").is_file():
        cands = donor_candidates(read_metadata(donors_dir / "metadata.csv"))
        for sex, speaker in DONOR_SPEAKERS.items():
            mine = [c for c in cands if c["speaker_id"] == speaker]
            here = sum((donors_dir / str(c["audio_path"])).is_file() for c in mine)
            lines.append(f"{'ok' if mine else 'MISSING'}: {len(mine)} {WHISPER_LABEL} candidates of {speaker} "
                         f"({sex}), {here} already downloaded")
    for name in ("prepare", "calm", "espeech", "fish"):
        check(f"0D {name}.json", w0d_dir / f"{name}.json")
    if not selection_path.is_file():
        return [*lines, f"MISSING: selection {selection_path}"]
    try:
        selection = w0d.validate_selection(load_json(selection_path))
        scenes = scene_list(selection)
    except (w0d.SelectionError, SystemExit) as exc:
        return [*lines, f"MISSING: {exc}"]
    chars = {c["id"]: c for c in selection["characters"]}
    d0 = load_w0d(w0d_dir) if all((w0d_dir / f"{n}.json").is_file() for n in ("prepare", "calm", "espeech",
                                                                               "fish")) else None
    for scene in scenes:
        sid = scene["id"]
        sex = chars[scene["character_id"]].get("sex")
        lines.append(f"{'ok' if sex in DONOR_SPEAKERS else 'MISSING'}: {sid} ({scene['emotion']}, {sex})")
        check(f"{sid} M7_calm", m7_wav(w0d_dir, sid))
        check(f"{sid} 0D scene.mp4", w0d_dir / "pack_src" / sid / "scene.mp4", "note (re-cut or no video)")
        check(f"{sid} 0D orig.wav", w0d_dir / "pack_src" / sid / "orig.wav", "note (rebuilt)")
        if d0 is not None:
            if sid not in d0["prepare"]["scenes"]:
                lines.append(f"MISSING: {sid} in 0D prepare.json")
            fish = fish_direct_wav(w0d_dir, d0["fish"], d0["espeech"], sid)
            lines.append(f"{'ok' if fish and fish.is_file() else 'MISSING'}: {sid} Fish_direct_RU take ({fish})")
    if d0 is not None:
        for key, show in d0["prepare"]["shows"].items():
            check(f"{key} episode audio.wav", Path(show["episode"]) / "audio.wav", "note (0D orig.wav as the bed)")
    lines.append(f"plan: donors (only the filtered {WHISPER_LABEL} clips of {'/'.join(DONOR_SPEAKERS.values())}, "
                 f"{DONOR_SECONDS[0]}-{DONOR_SECONDS[1]} s); ESpeech {len(SCENES) * len(F1_SEEDS)} takes (one f5_worker "
                 f"run); WORLD {len(SCENES) * len(F2_VARIANTS)} takes (CPU); atempo {len(SCENES)} takes; scoring "
                 f"~{len(SCENES) * len(REPORT_ARMS)} takes (one scorer); blind pack of {len(SCENES)} groups")
    for name in ("donors.json", "f1.json", "f2.json", "f3.json", "score.json", "report_0f.json", "pack.json"):
        lines.append(f"stage file {name}: {'exists (kept unless --force)' if (out_dir / name).is_file() else 'to do'}")
    return lines


def run(out_dir: Path, selection: Mapping[str, Any], *, scorer: Any, donors_dir: Path, world_python: Path,
        w0d_dir: Path = W0D_DIR, device: str = "cuda", seed: int = 42, stop_after: str | None = None,
        force: bool = False) -> dict[str, Any]:
    """Every stage in order (each kept when its file is there). Returns the stage results reached."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = scene_list(selection)
    d0 = load_w0d(w0d_dir)
    prep = d0["prepare"]
    characters = w0d.build_characters(selection, prep, d0["calm"])
    done: dict[str, Any] = {"donors": stage_donors(out_dir, donors_dir, force)}
    if stop_after == "donors":
        return done
    try:
        done["f1"] = stage_f1(out_dir, scenes, prep, characters, done["donors"], scorer, device, force)
        if stop_after == "f1":
            return done
        done["f2"] = stage_f2(out_dir, scenes, w0d_dir, world_python, force)
        if stop_after == "f2":
            return done
        done["f3"] = stage_f3(out_dir, scenes, prep, w0d_dir, d0, force)
        if stop_after == "f3":
            return done
        done["score"] = stage_score(out_dir, scenes, prep, characters, w0d_dir, d0, done["f1"], done["f2"],
                                    done["f3"], scorer, force)
    finally:
        scorer.close()
    old_pack = load_json(out_dir / "pack.json") if (out_dir / "pack.json").is_file() and not force else None
    done["report"] = write_report(out_dir, done["donors"], done["f1"], done["f2"], done["f3"], done["score"],
                                  old_pack)  # the gate is written down before the pack
    if stop_after == "score":
        return done
    done["pack"] = stage_pack(out_dir, selection, scenes, prep, characters, w0d_dir, done["score"], done["f3"], seed,
                              force)
    done["report"] = write_report(out_dir, done["donors"], done["f1"], done["f2"], done["f3"], done["score"],
                                  done["pack"])
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION, help="0D scene selection")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--donors-dir", type=Path, default=DEFAULT_DONORS_DIR,
                        help="where the Dialogs metadata and whisper clips are (downloaded) - data only")
    parser.add_argument("--world-python", type=Path, default=DEFAULT_WORLD_PYTHON,
                        help="python of the temporary environment with pyworld (never subs_env)")
    parser.add_argument("--w0d-dir", type=Path, default=W0D_DIR, help="the Wave 0D results (read only)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42, help="order of the scenes and letters of the blind pack")
    parser.add_argument("--stop-after", choices=STAGES, help="stop after this stage")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs and print the plan, write nothing")
    parser.add_argument("--force", action="store_true", help="redo the stages whose results exist")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out_dir, selection_path = args.out_dir.expanduser().resolve(), args.selection.expanduser().resolve()
    donors_dir, world_python = args.donors_dir.expanduser().resolve(), args.world_python.expanduser()
    w0d_dir = args.w0d_dir.expanduser().resolve()
    if out_dir in (w0d_dir, donors_dir):
        parser.error(f"--out-dir ({out_dir}) must not overlap input directories")
    if args.dry_run:
        lines = dry_run(selection_path, out_dir, donors_dir, world_python, w0d_dir)
        print("\n".join(lines))
        return 1 if any(line.startswith("MISSING") for line in lines) else 0
    selection = w0d.load_selection(selection_path)
    done = run(out_dir, selection, scorer=w0ci.Scorer0C(args.device), donors_dir=donors_dir,
               world_python=world_python, w0d_dir=w0d_dir, device=args.device, seed=args.seed,
               stop_after=args.stop_after, force=args.force)
    if "report" in done:
        log.info("report: %s", out_dir / "report_0f.md")
    if "pack" in done:
        log.info("blind pack: %s", done["pack"].get("viewer"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
