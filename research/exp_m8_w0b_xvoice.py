"""Milestone 8, Wave 0B: does a real English emotional clip survive ``EN -> X-Voice -> ESpeech``? No new models.

    subs_env/bin/python -m research.exp_m8_w0b_xvoice --out-dir output/exp_m8_w0/w0b
                        [--select-only] [--stop-after xvoice|espeech] [--dry-run] [--force] [--device cuda]

Short, speech-rich clips of 6 real characters (2 per show: an acted film and two reality shows). The source episode
folders are only read. Every stage keeps its result in ``--out-dir`` and is skipped when it is there (``--force``
redoes them):

1. ``selection.json`` + ``refs_en/``: per show the 2 characters with the largest real contrast between calm and
   aroused lines (``audeering`` arousal relative to the speaker's own median), each with a calm English reference, an
   expressive one (1-3 aroused lines stitched), 3 held-out test lines (2 expressive + 1 neutral control; never part of
   a reference) and a calm voice centroid (``resnet293-ft``) that shares no line with the references or the tests.
2. ``xvoice.json``: X-Voice says one and the same neutral Russian sentence from every reference in 4 conditions x 6
   seeds (``research/xvoice_exp_worker.py`` in ``xvoice_env``): the calm control, the expressive reference with the
   production settings, with ``denoise_ref`` off, and with ``denoise_ref`` off + a stronger acoustic guidance. Every
   take is scored, and three ways of picking one of the 6 takes are compared (the "selection washout" audit: does the
   production pick prefer the calmest take?).
3. ``espeech.json``: the 18 test lines in 4 arms through ``voiceover.f5_worker`` in ``f5_env``: ``M7_calm`` (today's
   calm Russian reference), ``D_best_take`` (same reference, the take of 4 whose arousal is nearest to the English
   line), ``B_default`` and ``B_tuned`` (expressive Russian references from stage 2).
4. ``listen/``: per test line the original, every arm solo at -18 LUFS and a short scene mix at -16 LUFS (the Russian
   line over the ducked original, 3 s of scene on both sides), with ``listen_index.md``.
5. ``report_0b.json`` / ``report_0b.md``: the tables and the Gate 0B verdict.

``--dry-run`` only checks the inputs and prints the plan: no model is loaded and nothing is written.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from stt.ref_quality import manner_similarity, measure_speech_manner
from stt.ru_samples import (HARD_MAX_CER, HARD_MAX_SPEECH_S, HARD_MIN_SPEECH_S, RATE, RU_TEMPO_RATIO,
                            SIMILARITY_MODEL, _windows, finish, score_take, select_take)
from stt.runner import ENV_WORKERS, REPO_ROOT, WorkerSpec, load_json, run_worker
from utils.atomic_io import write_text_atomic
from voiceover.text import join_lines, syllables

log = logging.getLogger("research.exp_m8_w0b")


@dataclass(frozen=True)
class Show:
    """A source episode: read-only folder of a finished ``stt.run``."""

    key: str
    title: str
    path: Path


_M7 = "/media/angrybear/new_large_storage/exp_m7_wave5_verify"
SHOWS: tuple[Show, ...] = (
    Show("superman", "Superman: Doomsday", Path(f"{_M7}/Superman_Doomsday_2007/movie.Superman.Doomsday.2007")),
    Show("tar", "TAR S01E02", Path(f"{_M7}/Amazing_Race_S01/The.Amazing.Race.S01E02 - Divide.and.Conquer")),
    Show("survivor", "Survivor S50E02", Path(
        "/media/angrybear/new_large_storage/STT_listen_2026-12-02_m6/Survivor_S50/"
        "Survivor.S50E02.Therapy.Carousel.720p.PMTP.WEB-DL.DDP5.1.H.264-RAWR")),
)
REQUIRED_FILES = ("audio.wav", "subs.en.json", "speakers.json", "voiceover.f5.config.json")

# one neutral sentence for every X-Voice condition (no homographs, ~30 syllables): the text never differs, so a
# difference between the takes comes from the reference audio and the levers only
NEUTRAL_TEXT = "Сегодня нам нужно спокойно всё обдумать и решить, что делать дальше с командой."
XV_SEEDS: tuple[int, ...] = tuple(range(1001, 1007))
D_SEEDS: tuple[int, ...] = tuple(range(2001, 2005))
CONDITIONS: dict[str, dict[str, Any]] = {
    "calm_default": {"ref": "calm", "denoise_ref": True, "cfg_strength": 2.5},
    "expr_s2_default": {"ref": "expr", "denoise_ref": True, "cfg_strength": 2.5},
    "expr_s2_nodenoise": {"ref": "expr", "denoise_ref": False, "cfg_strength": 2.5},
    "expr_s2_tuned": {"ref": "expr", "denoise_ref": False, "cfg_strength": 3.2},
}
ARMS: tuple[str, ...] = ("M7_calm", "D_best_take", "B_default", "B_tuned")
XVOICE_EXP = WorkerSpec("xvoice_env", "research.xvoice_exp_worker", "X-Voice experiment worker", isolated=True)

MIN_CUE_S, MAX_CUE_S = 1.0, 12.0
MIN_SPEAKER_CUES = 8
MAX_SPEAKERS = 12  # speakers measured per show, the ones with the most usable lines
OWN_KINDS = frozenset({"own", "bank"})  # the person's own cloned voice (episode sample or season bank)
CALM_REF_S = (3.5, 9.0)
EXPR_REF_S = (2.5, 9.0)
EXPR_TEST_S = (1.2, 6.0)
NEUTRAL_TEST_S = (1.5, 5.0)
STITCH_GAP_S = 0.20
MIN_EXPR_DELTA = 0.03  # arousal above the speaker's median for a line to count as expressive
CENTROID_CUES = 12
SOFT_DELTA, SOFT_VOICED = -0.08, 0.45  # a soft / whispered line: low arousal and little voicing
VOCALS_MIN_DB = -12.0  # separated vocals this much quieter than the raw clip lost the speech: the raw clip is used
MANNER_MIN_COS = 0.45
MANNER_MIN_EXPR_COS = 0.35  # same-mood identity floor (matches stt.ru_samples.MIN_SIMILARITY)
MANNER_MIN_CALM_COS = 0.25  # cross-mood continuity guard (rejects leaked wrong speakers like cos 0.10)
MANNER_TIE = 0.02  # takes this close in arousal distance are tied; the one nearest to the calm voice wins
REF_PEAK = 10 ** (-3.0 / 20)
SOLO_LUFS, SCENE_LUFS = -18.0, -16.0
SCENE_PAD_S, DUCK_DB, DUCK_FADE_S = 3.0, 12.0, 0.15
GATE_RETENTION, GATE_STRONG = 0.30, 0.35
MIN_SOURCE_DELTA = 0.02  # a smaller English arousal difference is no contrast to retain
_CYRILLIC_WORD = re.compile(r"[а-яё]{2,}", re.IGNORECASE)
_NOT_CLEAN = re.compile(r"[a-z0-9\[\]()<>♪#*]", re.IGNORECASE)


# --- small helpers ----------------------------------------------------------------------------------------------------
def finite(value: Any) -> Any:
    """``value`` ready for JSON: numpy types as Python ones, NaN / inf as None, arrays and tuples as lists."""
    if isinstance(value, Mapping):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [finite(v) for v in value]
    if isinstance(value, np.ndarray):
        return [finite(v) for v in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, json.dumps(finite(data), ensure_ascii=False, indent=1, allow_nan=False) + "\n")


def num(value: Any) -> float | None:
    """A finite float or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def mean(values: Iterable[Any]) -> float | None:
    found = [v for v in (num(x) for x in values) if v is not None]
    return float(statistics.fmean(found)) if found else None


def median(values: Iterable[Any]) -> float | None:
    found = [v for v in (num(x) for x in values) if v is not None]
    return float(statistics.median(found)) if found else None


def retention(source_delta: Any, target_delta: Any, min_source: float = MIN_SOURCE_DELTA) -> float | None:
    """Share of an arousal difference that survived a hop (``target / source``); None when there was no real
    difference at the source or a number is missing."""
    source, target = num(source_delta), num(target_delta)
    if source is None or target is None or source < min_source:
        return None
    return target / source


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_") or "x"


def unit(vector: Any) -> np.ndarray:
    out = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(out))
    return out / norm if norm > 0 and np.isfinite(out).all() else out


def cosine(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    value = float(unit(a) @ unit(b))
    return value if math.isfinite(value) else None


# --- stage 1: cues, baselines, characters -----------------------------------------------------------------------------
def voice_kind(row: Mapping[str, Any]) -> str:
    """Whose voice says a dubbed line: ``own`` / ``bank`` (the person's own clone), the pipeline's other kinds
    (``donor_twin``, ``subcluster``, ``reassign``...), ``teratts``, ``donor`` (by the clip's folder, for files
    without ``voice_assignment``), ``other`` or ``none``."""
    voice = str(row.get("voice") or "")
    if not voice:
        return "none"
    if voice.startswith("teratts:"):
        return "teratts"
    kind = (row.get("voice_assignment") or {}).get("kind")
    if kind:
        return str(kind)
    path = voice.split("#", 1)[0]
    if "espeech_donors" in path or "fallback_voices" in path:
        return "donor"
    if "/own_voice/" in path:
        return "own"
    return "bank" if ".references/" in path else "other"


def tag_active(acoustic_cue: Mapping[str, Any] | None, tag: str) -> bool:
    return bool((((acoustic_cue or {}).get("tags") or {}).get(tag) or {}).get("active"))


def cue_exclusion(row: Mapping[str, Any], acoustic_cue: Mapping[str, Any] | None = None, *,
                  require_voice: bool = True) -> str | None:
    """Why a dubbed line is not a candidate (None: it is): not speech, on-screen text, overlapping or shout-fill
    lines, no speaker, outside ``MIN_CUE_S``-``MAX_CUE_S``, a voice that is not the person's own clone (donor,
    TeraTTS, crowd), radio-like or sung audio. ``require_voice`` is off for a file without voices (``subs.ru.json``)."""
    for key in ("non_speech", "ocr", "overlap", "fill"):
        if row.get(key):
            return key
    if not row.get("speaker"):
        return "no_speaker"
    seconds = (float(row["end"]) - float(row["start"])) / 1000.0
    if seconds < MIN_CUE_S:
        return "short"
    if seconds > MAX_CUE_S:
        return "long"
    if require_voice and voice_kind(row) not in OWN_KINDS:
        return f"voice:{voice_kind(row)}"
    if tag_active(acoustic_cue, "band_limited_radio"):
        return "band_limited_radio"
    if tag_active(acoustic_cue, "singing_only"):
        return "singing_only"
    return None


def clean_ru_text(text: str) -> bool:
    """A Russian line fit for a test: Cyrillic words only (no Latin, digits, brackets or music marks), 4+ syllables,
    not the continuation of a sentence begun in the line before ("...and then")."""
    return bool(text) and not _NOT_CLEAN.search(text) and len(_CYRILLIC_WORD.findall(text)) >= 2 \
        and syllables(text) >= 4 and not text.lstrip("«\"— ").startswith(("...", "…"))


def load_cues(episode: Path) -> tuple[list[dict[str, Any]], Counter[str]]:
    """The candidate lines of an episode (``dub.ru.f5.json``, else ``subs.ru.json``) and why the others were left
    out. A cue: ``index``, ``source_index`` (its ``subs.en.json`` / ``acoustic.json`` number), ``start_s``, ``end_s``,
    ``duration_s``, ``speaker``, ``text_ru``, ``text_en``, ``clean_ru``, ``voice``, ``voice_kind``,
    ``reverb``."""
    dub = episode / "dub.ru.f5.json"
    rows = load_json(dub if dub.is_file() else episode / "subs.ru.json")
    require_voice = any(row.get("voice") for row in rows)
    acoustic_path = episode / "acoustic.json"
    acoustic = (load_json(acoustic_path).get("cues") or {}) if acoustic_path.is_file() else {}
    english = {int(r["index"]): join_lines(r.get("text")) for r in load_json(episode / "subs.en.json")}
    cues: list[dict[str, Any]] = []
    dropped: Counter[str] = Counter()
    for row in rows:
        source_index = int(row.get("source_index") or row["index"])
        profile = acoustic.get(str(source_index))
        reason = cue_exclusion(row, profile, require_voice=require_voice)
        if reason:
            dropped[reason] += 1
            continue
        text = join_lines(row.get("text")).replace("+", "").strip()
        cues.append({"index": int(row["index"]), "source_index": source_index,
                     "start_s": float(row["start"]) / 1000.0, "end_s": float(row["end"]) / 1000.0,
                     "duration_s": round((float(row["end"]) - float(row["start"])) / 1000.0, 3),
                     "speaker": str(row["speaker"]), "text_ru": text, "clean_ru": clean_ru_text(text),
                     "text_en": join_lines(row.get("text_en")) or english.get(source_index, ""),
                     "voice": str(row.get("voice") or ""), "voice_kind": voice_kind(row),
                     "reverb": tag_active(profile, "reverb_proxy")})
    return cues, dropped


def add_speaker_baselines(cues: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per speaker the median arousal and pitch of their measured lines; every measured cue gets
    ``delta_arousal`` (its arousal minus the speaker's median) and ``delta_f0_st`` (semitones from the median)."""
    baselines: dict[str, dict[str, Any]] = {}
    for speaker in sorted({c["speaker"] for c in cues}):
        mine = [c for c in cues if c["speaker"] == speaker and num(c.get("arousal")) is not None]
        if not mine:
            continue
        base_arousal = median(c["arousal"] for c in mine)
        base_f0 = median(c.get("f0_median_hz") for c in mine)
        spread = sorted(float(c["arousal"]) for c in mine)
        baselines[speaker] = {"cues": len(mine), "median_arousal": base_arousal, "median_f0_hz": base_f0,
                              "arousal_p10": spread[int(0.1 * (len(spread) - 1))],
                              "arousal_p90": spread[int(round(0.9 * (len(spread) - 1)))]}
        for cue in mine:
            cue["delta_arousal"] = float(cue["arousal"]) - float(base_arousal)  # type: ignore[arg-type]
            f0 = num(cue.get("f0_median_hz"))
            cue["delta_f0_st"] = 12 * math.log2(f0 / base_f0) if f0 and base_f0 else None
    return baselines


def stitched_s(pieces: Sequence[Mapping[str, Any]]) -> float:
    return sum(float(p["duration_s"]) for p in pieces) + STITCH_GAP_S * max(0, len(pieces) - 1)


def build_ref(candidates: Sequence[dict[str, Any]], bounds: tuple[float, float], max_pieces: int = 3
              ) -> list[dict[str, Any]] | None:
    """1-``max_pieces`` cues of ``candidates`` (best first) that give ``bounds`` seconds when stitched with
    ``STITCH_GAP_S`` of silence, in time order; None when they do not reach the lower bound."""
    pieces: list[dict[str, Any]] = []
    for cue in candidates:
        if stitched_s(pieces) >= bounds[0] or len(pieces) >= max_pieces:
            break
        if stitched_s([*pieces, cue]) <= bounds[1]:
            pieces.append(cue)
    if not pieces or stitched_s(pieces) < bounds[0]:
        return None
    return sorted(pieces, key=lambda c: c["start_s"])


def plan_character(cues: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """References and held-out tests of one speaker from their measured cues, or None when something is missing.

    The most aroused lines go to the 2 expressive tests and the expressive reference in turn (so both are equally
    strong); the neutral test is the unused line nearest to the speaker's median; the calm reference is built from
    the unused lines at or below the median (the evenest first); the centroid lines are other calm lines again. No
    cue is used twice: ``{"tests", "expr_ref", "calm_ref", "centroid", "contrast"}`` hold disjoint cues."""
    pool = [c for c in cues if num(c.get("delta_arousal")) is not None]
    tests: list[dict[str, Any]] = []
    expr: list[dict[str, Any]] = []
    for cue in sorted(pool, key=lambda c: -c["delta_arousal"]):
        if cue["delta_arousal"] < MIN_EXPR_DELTA or (len(tests) == 2 and stitched_s(expr) >= EXPR_REF_S[0]):
            break
        fits_test = len(tests) < 2 and cue["clean_ru"] and EXPR_TEST_S[0] <= cue["duration_s"] <= EXPR_TEST_S[1]
        fits_ref = stitched_s(expr) < EXPR_REF_S[0] and len(expr) < 3 and stitched_s([*expr, cue]) <= EXPR_REF_S[1]
        if fits_test and (len(tests) <= len(expr) or not fits_ref):
            tests.append(cue)
        elif fits_ref:
            expr.append(cue)
    if len(tests) < 2 or stitched_s(expr) < EXPR_REF_S[0]:
        return None
    used = {c["index"] for c in [*tests, *expr]}
    neutral = min((c for c in pool if c["index"] not in used and c["clean_ru"]
                   and NEUTRAL_TEST_S[0] <= c["duration_s"] <= NEUTRAL_TEST_S[1]),
                  key=lambda c: abs(c["delta_arousal"]), default=None)
    if neutral is None:
        return None
    used.add(neutral["index"])
    calm_pool = sorted((c for c in pool if c["index"] not in used and c["delta_arousal"] <= 0.0),
                       key=lambda c: (not CALM_REF_S[0] <= c["duration_s"] <= CALM_REF_S[1], bool(c.get("reverb")),
                                      -(num(c.get("calmness_score")) or 0.0), c["delta_arousal"]))
    calm = build_ref(calm_pool, CALM_REF_S)
    if calm is None:
        return None
    used.update(c["index"] for c in calm)
    centroid = sorted((c for c in pool if c["index"] not in used and c["delta_arousal"] <= 0.0),
                      key=lambda c: -c["duration_s"])[:CENTROID_CUES]
    if len(centroid) < 2:
        return None
    hot, cold = mean(c["delta_arousal"] for c in [*tests, *expr]), mean(c["delta_arousal"] for c in calm)
    return {"tests": [{**c, "kind": "expressive"} for c in tests] + [{**neutral, "kind": "neutral"}],
            "expr_ref": sorted(expr, key=lambda c: c["start_s"]), "calm_ref": calm, "centroid": centroid,
            "contrast": float(hot - cold)}  # type: ignore[operator]


def soft_cues(cues: Sequence[Mapping[str, Any]], limit: int = 3) -> list[dict[str, Any]]:
    """Soft / whisper-like lines of a speaker (low arousal, little voicing), the least voiced first. The episodes
    have no audio tagger scores, so this is the acoustic guess only."""
    found = [c for c in cues if (num(c.get("delta_arousal")) or 0.0) <= SOFT_DELTA
             and num(c.get("voiced_ratio")) is not None and c["voiced_ratio"] <= SOFT_VOICED]
    return [{k: c.get(k) for k in ("index", "start_s", "end_s", "text_en", "delta_arousal", "voiced_ratio")}
            for c in sorted(found, key=lambda c: c["voiced_ratio"])[:limit]]


def pick_characters(plans: Sequence[dict[str, Any]], per_show: int = 2) -> list[dict[str, Any]]:
    """``per_show`` plans with the largest contrast, one man and one woman first where both exist; one person
    (``person``: name or permanent id) is never taken twice."""
    chosen: list[dict[str, Any]] = []
    ranked = sorted(plans, key=lambda p: -p["contrast"])
    for gender in ("female", "male"):
        best = next((p for p in ranked if p.get("gender") == gender), None)
        if best is not None and len(chosen) < per_show and best["person"] not in {c["person"] for c in chosen}:
            chosen.append(best)
    for plan in ranked:
        if len(chosen) >= per_show:
            break
        if plan["person"] not in {c["person"] for c in chosen}:
            chosen.append(plan)
    return sorted(chosen, key=lambda p: -p["contrast"])


# --- audio ------------------------------------------------------------------------------------------------------------
def read_span(path: Path, start_s: float, end_s: float) -> tuple[np.ndarray, int]:
    """Mono float32 audio of ``[start_s, end_s]`` of a WAV (only that part is read) and its rate."""
    import soundfile as sf

    with sf.SoundFile(str(path)) as handle:
        rate = handle.samplerate
        first = max(0, min(handle.frames, int(round(start_s * rate))))
        last = max(first, min(handle.frames, int(round(end_s * rate))))
        handle.seek(first)
        data = handle.read(last - first, dtype="float32", always_2d=True)
    return data.mean(axis=1), rate


def resample(audio: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return np.asarray(audio, dtype=np.float32)
    import soxr

    return np.asarray(soxr.resample(np.asarray(audio, dtype=np.float32), src, dst), dtype=np.float32)


def write_wav(path: Path, audio: np.ndarray, rate: int, subtype: str = "FLOAT") -> None:
    """Write a WAV whole or not at all."""
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    sf.write(str(tmp), np.asarray(audio, dtype=np.float32), rate, subtype=subtype, format="WAV")
    os.replace(tmp, path)


def edge_fade(audio: np.ndarray, rate: int, seconds: float = 0.01) -> np.ndarray:
    out = np.array(audio, dtype=np.float32)
    n = min(int(seconds * rate), len(out) // 2)
    if n:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        out[:n] *= ramp
        out[-n:] *= ramp[::-1]
    return out


def stitch_reference(pieces: Sequence[np.ndarray], rate: int, target_rate: int = RATE) -> np.ndarray:
    """Reference clip from its pieces: short fades on each, ``STITCH_GAP_S`` of silence between them, resampled to
    ``target_rate`` and scaled to a -3 dBFS peak (quiet clips up, loud ones down; never clipped)."""
    gap = np.zeros(int(STITCH_GAP_S * rate), dtype=np.float32)
    parts: list[np.ndarray] = []
    for n, piece in enumerate(pieces):
        parts += ([gap] if n else []) + [edge_fade(piece, rate)]
    audio = resample(np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32), rate, target_rate)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    return (audio * (REF_PEAK / peak)).astype(np.float32) if peak > 1e-6 else audio


def rms_db(audio: np.ndarray) -> float:
    return 20 * math.log10(float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) + 1e-12) if audio.size \
        else -240.0


def duck_gain(length: int, start: int, end: int, rate: int, duck_db: float = DUCK_DB,
              fade_s: float = DUCK_FADE_S) -> np.ndarray:
    """Gain of the original under a voice-over at samples ``[start, end)``: ``-duck_db`` over the whole span, a
    raised-cosine ramp of ``fade_s`` before and after it, 1 elsewhere."""
    gain = np.ones(length, dtype=np.float32)
    start, end = max(0, min(length, start)), max(0, min(length, end))
    if end <= start:
        return gain
    low = 10 ** (-duck_db / 20)
    fade = max(1, int(round(fade_s * rate)))
    down = low + (1 - low) * 0.5 * (1 + np.cos(np.linspace(0.0, np.pi, fade, endpoint=False)))  # 1 -> low
    gain[start:end] = low
    left, right = max(0, start - fade), min(length, end + fade)
    gain[left:start] = down[fade - (start - left):]
    gain[end:right] = down[::-1][:right - end]
    return gain


def scene_mix(original: np.ndarray, voice: np.ndarray, onset_s: float, rate: int, *, duck_db: float = DUCK_DB,
              fade_s: float = DUCK_FADE_S) -> tuple[np.ndarray, tuple[int, int]]:
    """The Russian line over the ducked original (both mono at ``rate``): ``(mix, (first, last) voice samples)``.
    The mix is as long as the original; a voice running past its end is faded out there."""
    first = max(0, int(round(onset_s * rate)))
    part = np.asarray(voice, dtype=np.float32)[:max(0, len(original) - first)]
    if len(part) < len(voice) and len(part):
        tail = min(len(part), int(0.02 * rate))
        part = part.copy()
        part[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)
    last = first + len(part)
    out = np.asarray(original, dtype=np.float32) * duck_gain(len(original), first, last, rate, duck_db, fade_s)
    out[first:last] += part
    return out, (first, last)


def to_loudness(audio: np.ndarray, rate: int, lufs: float, finisher: Callable[..., Any] | None = None) -> np.ndarray:
    """Mono audio at ``lufs`` with its peaks limited (``stt.mix.finish_mix``, the production finishing)."""
    if finisher is None:
        from stt.mix import finish_mix as finisher
    out, _, _ = finisher(np.array(audio, dtype=np.float32)[:, None], rate, lufs)
    return np.asarray(out, dtype=np.float32)[:, 0]


# --- pickers (the selection washout audit) and the D arm --------------------------------------------------------------
def prod_picker(takes: Sequence[dict[str, Any]], manner_key: str = "manner_sim_to_calm") -> dict[str, Any] | None:
    """Today's pick of ``stt.ru_samples.select_take``: inside the clean gates the take most like the calm voice
    (``cos_to_calm`` + 0.15 x ``manner_key``), else the fewest errors; None when no take passes the hard floor."""
    views = [{**t, "similarity": t.get("cos_to_calm"), "manner_similarity": t.get(manner_key)} for t in takes]
    best = select_take(views)
    return None if best is None else next(t for t in takes if t["id"] == best["id"])


def manner_floor(take: Mapping[str, Any]) -> bool:
    """The quality floor of the manner pick: understood, of sane length, still the person's voice.

    For expressive takes with a measured same-mood cosine (``cos_to_expr_ref``), require same-mood identity
    (``>= MANNER_MIN_EXPR_COS``) plus a cross-mood continuity guard against the calm centroid
    (``>= MANNER_MIN_CALM_COS``), because emotional speech shifts speaker embeddings (Risk R2). Otherwise fall
    back to ``cos_to_calm >= MANNER_MIN_COS``."""
    cer, speech, cos_calm = num(take.get("cer")), num(take.get("speech_s")), num(take.get("cos_to_calm"))
    if (cer is None or cer > HARD_MAX_CER or speech is None
            or not (HARD_MIN_SPEECH_S <= speech <= HARD_MAX_SPEECH_S)
            or cos_calm is None or num(take.get("arousal")) is None):
        return False
    cos_expr = num(take.get("cos_to_expr_ref"))
    if cos_expr is not None and str(take.get("condition") or "").startswith("expr"):
        return cos_expr >= MANNER_MIN_EXPR_COS and cos_calm >= MANNER_MIN_CALM_COS
    return cos_calm >= MANNER_MIN_COS


def manner_picker(takes: Sequence[dict[str, Any]], target_arousal: float | None) -> dict[str, Any] | None:
    """Of the takes over ``manner_floor`` (without an acoustic defect when such a take exists) the one whose arousal
    is nearest to ``target_arousal`` (the English expressive reference; the most aroused take without a target);
    takes within ``MANNER_TIE`` of the best are tied and the one nearest to the calm voice wins (continuity)."""
    usable = [t for t in takes if manner_floor(t)]
    usable = [t for t in usable if not t.get("audio_flags")] or usable
    if not usable:
        return None

    def distance(take: Mapping[str, Any]) -> float:
        return abs(take["arousal"] - target_arousal) if target_arousal is not None else -float(take["arousal"])

    best = min(distance(t) for t in usable)
    return max((t for t in usable if distance(t) <= best + MANNER_TIE), key=lambda t: t["cos_to_calm"])


def audit_r4(takes: Sequence[dict[str, Any]], target_arousal: float | None) -> dict[str, Any]:
    """The three picks on the same takes: ``prod_picker``, the median take arousal, ``manner_picker`` (plus the
    production pick with the manner compared to the cloned reference itself). ``prod_minus_median`` below zero means
    the production pick took a calmer take than a typical one; ``manner_recovers`` is the arousal the manner pick
    has over the production one."""
    def view(take: Mapping[str, Any] | None) -> dict[str, Any] | None:
        return None if take is None else {k: take.get(k) for k in ("id", "seed", "condition", "arousal", "cer",
                                                                   "cos_to_calm", "manner_sim_to_calm", "speech_s")}

    prod, manner = prod_picker(takes), manner_picker(takes, target_arousal)
    prod_ref = prod_picker(takes, "manner_sim_to_ref")
    typical = median(t.get("arousal") for t in takes)
    prod_a, manner_a = num((prod or {}).get("arousal")), num((manner or {}).get("arousal"))
    return {"takes": len(takes), "target_arousal": target_arousal, "median_of_6": typical,
            "min_arousal": min((a for a in (num(t.get("arousal")) for t in takes) if a is not None), default=None),
            "max_arousal": max((a for a in (num(t.get("arousal")) for t in takes) if a is not None), default=None),
            "prod_picker": view(prod), "prod_picker_ref_manner": view(prod_ref), "manner_picker": view(manner),
            "prod_minus_median": None if prod_a is None or typical is None else prod_a - typical,
            "prod_calmer_than_median": None if prod_a is None or typical is None else prod_a < typical,
            "manner_recovers": None if prod_a is None or manner_a is None else manner_a - prod_a}


def take_passes(take: Mapping[str, Any]) -> bool:
    """A D-arm take fit to be kept: no speech-check flag worth a retry, no wrong stress, no acoustic defect."""
    return (not take.get("error") and num(take.get("arousal")) is not None and not take.get("retry_flags")
            and not take.get("stress_wrong") and not take.get("audio_flags"))


def pick_best_take(takes: Sequence[dict[str, Any]], target_arousal: float | None) -> dict[str, Any] | None:
    """``D_best_take``: of the passing takes the one whose arousal is nearest to the English line's (fewer character
    errors first among equals); None when no take passes (the caller falls back to ``M7_calm``)."""
    passing = [t for t in takes if take_passes(t)]
    if not passing or target_arousal is None:
        return passing[0] if passing else None
    return min(passing, key=lambda t: (round(abs(t["arousal"] - target_arousal), 4), num(t.get("cer")) or 0.0))


# --- models -----------------------------------------------------------------------------------------------------------
class Scorer:
    """The measuring models of ``subs_env``, each loaded when first used and dropped by ``close`` (before a worker
    of another environment needs the video memory)."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self._emotion: Any = None
        self._emo: Any = None
        self._embedder: Any = None
        self._recognizer: Any = None
        self._listener: Any = None

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            from stt.refine_speakers import make_embedder

            self._embedder = make_embedder(SIMILARITY_MODEL, self.device)
        return self._embedder

    @property
    def recognizer(self) -> Any:
        if self._recognizer is None:
            from voiceover.speech_check import Recognizer

            self._recognizer = Recognizer(self.device)
        return self._recognizer

    def emotion(self, audio: np.ndarray, rate: int) -> dict[str, float]:
        """``audeering`` arousal, dominance and valence (about 0..1)."""
        if self._emotion is None:
            from stt.voice_profile import EmotionEstimator

            self._emotion = EmotionEstimator(self.device)
        arousal, dominance, valence = self._emotion.predict(audio, rate)
        return {"arousal": arousal, "dominance": dominance, "valence": valence}

    def emo_classes(self, audio: np.ndarray, rate: int) -> dict[str, float]:
        """GigaAM-Emo probabilities (``angry``, ``sad``, ``neutral``, ``positive``)."""
        import torch

        if self._emo is None:
            import gigaam

            self._emo = gigaam.load_model("emo", device=self.device)
        model = self._emo
        wav = torch.from_numpy(resample(audio, rate, 16_000)).to(model._device).to(model._dtype).unsqueeze(0)
        length = torch.full([1], wav.shape[-1], device=model._device)
        with torch.inference_mode():
            encoded, _ = model.forward(wav, length)
            pooled = torch.nn.functional.avg_pool1d(encoded, kernel_size=encoded.shape[-1]).squeeze(-1)
            probs = torch.softmax(model.head(pooled)[0].float(), dim=-1).tolist()
        return {str(model.id2name[i]): round(float(p), 4) for i, p in enumerate(probs)}

    def voice_print(self, audio: np.ndarray, rate: int) -> np.ndarray:
        """Unit ``resnet293-ft`` print of a clip (mean over 1 s windows, as ``stt.ru_samples``)."""
        return unit(self.embedder.batch(_windows(resample(audio, rate, 16_000))).mean(axis=0))

    def stress(self, audio: np.ndarray, rate: int, marked: str, words: Sequence[str]) -> dict[str, int]:
        """TeraAnaly on the listened words of a line: how many were checked, said wrong, or not found in the audio."""
        if not words:
            return {"checked": 0, "wrong": 0, "unaligned": 0}
        from voiceover.stress_listen import StressListener, hear, wrong_words

        if self._listener is None:
            self._listener = StressListener(self.device)
        heard = hear(self._listener, audio, rate, marked, set(words))
        return {"checked": len(heard), "wrong": wrong_words(heard),
                "unaligned": max(0, len(set(words)) - len({w["word"] for w in heard}))}

    def close(self) -> None:
        self._emotion = self._emo = self._embedder = self._recognizer = self._listener = None
        from stt.voice_profile import free_gpu_memory

        free_gpu_memory()


def describe(audio: np.ndarray, rate: int, scorer: Any, text: str = "") -> dict[str, Any]:
    """Emotion and manner of a clip: arousal / dominance / valence, GigaAM-Emo classes and the manner numbers."""
    audio16 = resample(audio, rate, 16_000)
    manner = measure_speech_manner(audio16, 16_000, text)
    return {**scorer.emotion(audio16, 16_000), "emo": scorer.emo_classes(audio16, 16_000),
            **{key: manner.get(key) for key in ("f0_median_hz", "f0_iqr_semitones", "rms_p90_p10_db",
                                                "syllables_per_sec", "speech_s", "voiced_ratio", "calmness_score")}}


def manner_of(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {key: entry.get(key) for key in ("f0_median_hz", "f0_iqr_semitones", "rms_p90_p10_db",
                                            "syllables_per_sec")}


# --- stage 1 ----------------------------------------------------------------------------------------------------------
def measure_show(show: Show, scorer: Any, cache: Path, force: bool = False) -> tuple[list[dict[str, Any]], Counter[str]]:
    """The measured candidate cues of a show's busiest speakers (kept in ``cache``): on the separated vocals when
    they are there and still hold the speech (``measured_on``), the raw arousal beside it (``arousal_raw``)."""
    cues, dropped = load_cues(show.path)
    counts = Counter(c["speaker"] for c in cues)
    busy = {s for s, n in counts.most_common(MAX_SPEAKERS) if n >= MIN_SPEAKER_CUES}
    cues = [c for c in cues if c["speaker"] in busy]
    done: dict[str, dict[str, Any]] = {}
    if cache.is_file() and not force:
        done = {str(c["index"]): c for c in load_json(cache)}
    vocals = show.path / "separation" / "vocals.16k.wav"
    for n, cue in enumerate(cues, 1):
        old = done.get(str(cue["index"]))
        if old and old.get("start_s") == cue["start_s"] and old.get("end_s") == cue["end_s"]:
            cue.update({k: v for k, v in old.items() if k not in cue})
            continue
        raw, rate = read_span(show.path / "audio.wav", cue["start_s"], cue["end_s"])
        clean, clean_rate, source = raw, rate, "raw"
        if vocals.is_file():
            sep, sep_rate = read_span(vocals, cue["start_s"], cue["end_s"])
            if sep.size and rms_db(sep) - rms_db(raw) >= VOCALS_MIN_DB:
                clean, clean_rate, source = sep, sep_rate, "vocals"
        if clean.size < clean_rate // 2:
            continue
        manner = measure_speech_manner(clean, clean_rate, cue["text_en"])
        cue.update(scorer.emotion(clean, clean_rate))
        cue.update({key: manner.get(key) for key in ("f0_median_hz", "f0_iqr_semitones", "rms_p90_p10_db",
                                                     "voiced_ratio", "calmness_score", "syllables_per_sec")})
        cue["measured_on"] = source
        cue["arousal_raw"] = cue["arousal"] if source == "raw" else scorer.emotion(raw, rate)["arousal"]
        if n % 100 == 0:
            log.info("%s: %d/%d cues measured", show.key, n, len(cues))
    save_json(cache, cues)
    return [c for c in cues if num(c.get("arousal")) is not None], dropped


def m7_reference(cues: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The production Russian reference of a speaker: the clip most of their lines were dubbed with, and its text."""
    voices = Counter(c["voice"].split("#", 1)[0] for c in cues if c.get("voice"))
    if not voices:
        return {"wav": None, "txt": None, "text": None, "exists": False}
    wav = Path(voices.most_common(1)[0][0])
    txt = wav.with_suffix(".txt")
    exists = wav.is_file() and txt.is_file()
    return {"wav": str(wav), "txt": str(txt), "exists": exists,
            "text": txt.read_text(encoding="utf-8").strip() if exists else None}


def export_reference(show: Show, pieces: Sequence[Mapping[str, Any]], source: str, path: Path) -> np.ndarray:
    """Cut the pieces from the episode's raw audio or separated vocals and write the stitched 24 kHz clip."""
    wav = show.path / ("separation/vocals.16k.wav" if source == "vocals" else "audio.wav")
    parts = [read_span(wav, float(p["start_s"]), float(p["end_s"])) for p in pieces]
    audio = stitch_reference([a for a, _ in parts], parts[0][1])
    write_wav(path, audio, RATE, subtype="PCM_16")  # pydub in X-Voice reads PCM_16 natively without ffprobe
    return audio


def production_lines(show: Show, lines: Sequence[dict[str, Any]], fallback_voice: Path
                     ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Engine text of the test lines exactly as production makes it (``F5Engine`` with the episode's own settings:
    number expansion, RUAccent, the episode's stress dictionary): per line ``tts_text`` (``+`` stress marks),
    ``listen`` (words whose stress is heard) and ``f5_duration``; plus the job settings of the worker."""
    from voiceover.engine_f5 import F5Engine

    config = dict(load_json(show.path / "voiceover.f5.config.json")["engine"])
    config.pop("python", None)
    voice = str(config.get("voice") or "")
    if not voice.startswith("teratts:") and not Path(voice.split("#", 1)[0]).is_file():
        config.update(voice=str(fallback_voice), strict_native=False)  # only the text preparation is used here
    engine = F5Engine(config)
    prepared = engine.prepare([{"cue_id": str(line["index"]), "index": line["index"], "text": [line["text_ru"]]}
                               for line in lines])
    out = [{"tts_text": row.tts_text, "normalization": row.normalization, "listen": engine._listen_here(row.tts_text),
            "f5_duration": round(engine.duration(row.tts_text), 3)} for row in prepared]
    settings = {"model": engine.repo, "nfe": engine.nfe, "prefix": engine.prefix, "slack_s": engine.slack_s,
                "retry_lost_words": engine.retry_lost_words, "trim": dict(engine.trim)}
    return out, settings


def stage_select(out_dir: Path, shows: Sequence[Show], scorer: Any, force: bool = False,
                 prepare: Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]] = production_lines
                 ) -> dict[str, Any]:
    """Stage 1: measure, choose the characters, export the English references, write ``selection.json``."""
    path = out_dir / "selection.json"
    if path.is_file() and not force:
        log.info("selection: %s exists, kept", path)
        return load_json(path)
    cue_keys = ("index", "source_index", "start_s", "end_s", "duration_s", "text_en", "text_ru", "arousal",
                "arousal_raw", "delta_arousal", "dominance", "valence", "f0_median_hz", "delta_f0_st",
                "calmness_score", "voiced_ratio", "measured_on", "reverb")
    selection: dict[str, Any] = {"neutral_text": NEUTRAL_TEXT, "shows": {}, "characters": []}
    for show in shows:
        cues, dropped = measure_show(show, scorer, out_dir / f"measure_{show.key}.json", force)
        baselines = add_speaker_baselines(cues)
        people = {str(s["id"]): s for s in load_json(show.path / "speakers.json")}
        plans: list[dict[str, Any]] = []
        for speaker, base in baselines.items():
            mine = [c for c in cues if c["speaker"] == speaker]
            plan = plan_character(mine) if len(mine) >= MIN_SPEAKER_CUES else None
            if plan is None:
                continue
            who = people.get(speaker, {})
            name = str(who.get("name") or speaker)
            plans.append({**plan, "speaker": speaker, "name": name, "gender": who.get("gender"),
                          "person": str(who.get("person_id") or who.get("name") or speaker), "baseline": base,
                          "soft_cues": soft_cues(mine), "m7_ref": m7_reference(mine),
                          "id": f"{show.key}__{speaker}_{slug(name)}"})
        chosen = pick_characters(plans)
        selection["shows"][show.key] = {
            "title": show.title, "episode": str(show.path), "candidate_cues": len(cues), "dropped": dict(dropped),
            "speakers_measured": len(baselines), "speakers_plannable": len(plans),
            "ranking": [{"id": p["id"], "gender": p["gender"], "contrast": p["contrast"]}
                        for p in sorted(plans, key=lambda p: -p["contrast"])]}
        if len(chosen) < 2:
            log.warning("%s: only %d characters with a calm and an expressive reference", show.key, len(chosen))
        for plan in chosen:
            refs_dir = out_dir / "refs_en" / plan["id"]
            raw = export_reference(show, plan["expr_ref"], "raw", refs_dir / "expr_en_raw.wav")
            has_vocals = (show.path / "separation" / "vocals.16k.wav").is_file()
            source = "raw"
            if has_vocals:
                # compare before the peak scaling: the exported clips are both at -3 dBFS
                spans = [(p["start_s"], p["end_s"]) for p in plan["expr_ref"]]
                level = [rms_db(np.concatenate([read_span(show.path / name, a, b)[0] for a, b in spans]))
                         for name in ("separation/vocals.16k.wav", "audio.wav")]
                export_reference(show, plan["expr_ref"], "vocals", refs_dir / "expr_en_vocals.wav")
                source = "vocals" if level[0] - level[1] >= VOCALS_MIN_DB else "raw"
            # the calm reference comes from the same kind of audio as the expressive one, so the two conditions
            # differ in the manner of speech only, not in the separation
            calm = export_reference(show, plan["calm_ref"], source, refs_dir / "calm_en.wav")
            expr = raw if source == "raw" else read_span(refs_dir / "expr_en_vocals.wav", 0.0, 1e9)[0]
            centroid_prints = []
            for cue in plan["centroid"]:
                audio, rate = read_span(show.path / ("separation/vocals.16k.wav" if source == "vocals"
                                                     else "audio.wav"), cue["start_s"], cue["end_s"])
                centroid_prints.append(scorer.voice_print(audio, rate) * float(cue["duration_s"]))
            calm_text = " ".join(c["text_en"] for c in plan["calm_ref"])
            expr_text = " ".join(c["text_en"] for c in plan["expr_ref"])
            calm_stats, expr_stats = describe(calm, RATE, scorer, calm_text), describe(expr, RATE, scorer, expr_text)
            prepared, f5 = prepare(show, plan["tests"], refs_dir / "calm_en.wav")
            selection["characters"].append({
                "id": plan["id"], "show": show.key, "show_title": show.title, "episode": str(show.path),
                "speaker": plan["speaker"], "name": plan["name"], "gender": plan["gender"],
                "baseline": plan["baseline"], "contrast": plan["contrast"], "ref_source": source,
                "m7_ref": plan["m7_ref"], "f5": f5,
                "refs": {"calm_en": {"wav": str(refs_dir / "calm_en.wav"), "text_en": calm_text, **calm_stats,
                                     "pieces": [{k: c.get(k) for k in cue_keys} for c in plan["calm_ref"]]},
                         "expr_en": {"wav": str(refs_dir / f"expr_en_{source}.wav"), "text_en": expr_text,
                                     "wav_raw": str(refs_dir / "expr_en_raw.wav"),
                                     "wav_vocals": str(refs_dir / "expr_en_vocals.wav") if has_vocals else None,
                                     **expr_stats, "voice_print": scorer.voice_print(expr, RATE),
                                     "pieces": [{k: c.get(k) for k in cue_keys} for c in plan["expr_ref"]]}},
                "en_ref_delta": expr_stats["arousal"] - calm_stats["arousal"],
                "speaker_calm_centroid": {"model": SIMILARITY_MODEL, "vector": unit(np.sum(centroid_prints, axis=0)),
                                          "cues": [c["index"] for c in plan["centroid"]]},
                "tests": [{**{k: c.get(k) for k in cue_keys}, "kind": c["kind"], **extra}
                          for c, extra in zip(plan["tests"], prepared)],
                "soft_cues": plan["soft_cues"]})
    check_disjoint(selection)
    save_json(path, selection)
    return load_json(path)


def check_disjoint(selection: Mapping[str, Any]) -> None:
    """Fail when a held-out test line is also part of a reference or of the calm centroid of its character."""
    for character in selection["characters"]:
        tests = {t["index"] for t in character["tests"]}
        refs = {p["index"] for ref in character["refs"].values() for p in ref["pieces"]}
        centroid = set(character["speaker_calm_centroid"]["cues"])
        if tests & refs or tests & centroid or refs & centroid:
            raise ValueError(f"{character['id']}: test, reference and centroid lines overlap")


# --- stage 2 ----------------------------------------------------------------------------------------------------------
def xvoice_items(selection: Mapping[str, Any], out_dir: Path) -> list[dict[str, Any]]:
    """Every take of stage 2: characters x ``CONDITIONS`` x ``XV_SEEDS``, all saying ``NEUTRAL_TEXT``."""
    items = []
    for character in selection["characters"]:
        for name, cond in CONDITIONS.items():
            for seed in XV_SEEDS:
                take_id = f"{character['id']}__{name}__s{seed}"
                items.append({"id": take_id, "character": character["id"], "condition": name,
                              "ref_wav": character["refs"][f"{cond['ref']}_en"]["wav"], "text": NEUTRAL_TEXT,
                              "out_wav": str(out_dir / "xvoice" / character["id"] / f"{name}__s{seed}.wav"),
                              "seed": seed, "denoise_ref": cond["denoise_ref"], "cfg_strength": cond["cfg_strength"],
                              "cfg_strength2": 4.0, "loudness_norm": True, "post_processing": True})
    return items


def run_xvoice(items: list[dict[str, Any]], work: Path) -> list[dict[str, Any]]:
    """Run ``research/xvoice_exp_worker.py`` in ``xvoice_env`` (one model load); its per-item results."""
    python = REPO_ROOT / XVOICE_EXP.env / "bin" / "python"
    repo = (REPO_ROOT / "models" / "X-Voice").resolve()
    if not python.exists() or not repo.is_dir():
        raise SystemExit("xvoice_env or models/X-Voice missing: create them with `bash scripts/setup_envs.sh xvoice`")
    work.mkdir(parents=True, exist_ok=True)
    job, out = work / "job.json", work / "results.json"
    job.write_text(json.dumps({"xvoice_repo": str(repo), "items": items}, ensure_ascii=False), encoding="utf-8")
    run_worker(XVOICE_EXP, [str(job), str(out)], work / "worker.log", python=python, cwd=repo)
    return load_json(out)


def score_xvoice_take(item: Mapping[str, Any], character: Mapping[str, Any], scorer: Any) -> dict[str, Any]:
    """One X-Voice take scored as ``stt.ru_samples`` does it (trim, GigaAM CER, cosine to the independent calm
    centroid, acoustic defects, manner) plus emotion and the cosine to the expressive English reference. The
    trimmed speech is kept beside the take (``<take>.trim.wav``)."""
    entry: dict[str, Any] = {k: item[k] for k in ("id", "character", "condition", "seed", "denoise_ref",
                                                  "cfg_strength")}
    path = Path(item["out_wav"])
    entry["wav"] = str(path)
    calm, expr = character["refs"]["calm_en"], character["refs"]["expr_en"]
    centroid = np.asarray(character["speaker_calm_centroid"]["vector"], dtype=np.float64)
    one = score_take(path, NEUTRAL_TEXT, scorer.recognizer, scorer.embedder, centroid, manner_of(calm)) \
        if path.is_file() else None
    if one is None:
        return {**entry, "error": "no usable take"}
    speech = one.pop("audio")
    trim = path.with_suffix(".trim.wav")
    write_wav(trim, speech, RATE)
    cond_ref = calm if CONDITIONS[item["condition"]]["ref"] == "calm" else expr
    info = describe(speech, RATE, scorer, NEUTRAL_TEXT)
    return {**entry, "error": None, "trim_wav": str(trim), "cer": one["cer"], "speech_s": one["speech_s"],
            "cut_s": one["cut_s"], "cos_to_calm": one["similarity"],
            "cos_to_expr_ref": cosine(scorer.voice_print(speech, RATE), expr["voice_print"]),
            "manner_sim_to_calm": one["manner_similarity"],
            "manner_sim_to_ref": manner_similarity(manner_of(cond_ref), one["manner"], RU_TEMPO_RATIO),
            "audio_flags": one["audio_flags"], **info}


def summarize_condition(takes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    good = [t for t in takes if not t.get("error")]
    return {"takes": len(takes), "usable": len(good), **{f"median_{key}": median(t.get(key) for t in good)
            for key in ("arousal", "dominance", "valence", "cer", "cos_to_calm", "cos_to_expr_ref", "f0_median_hz",
                        "f0_iqr_semitones", "rms_p90_p10_db", "syllables_per_sec", "speech_s")},
            "audio_flagged": sum(bool(t.get("audio_flags")) for t in good)}


def choose_ru_refs(character: Mapping[str, Any], takes: Sequence[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    """The Russian references stage 3 clones, written to ``refs_ru/`` (finished like the production samples, text
    beside): ``calm_default`` and ``B_default`` by ``prod_picker``, ``B_tuned`` by ``manner_picker`` over the takes
    of both expressive conditions without the denoiser. A pick may be missing (no take over the floor)."""
    by_cond = {name: [t for t in takes if t["condition"] == name and not t.get("error")] for name in CONDITIONS}
    target = num(character["refs"]["expr_en"].get("arousal"))
    picks = {"calm_default": prod_picker(by_cond["calm_default"]),
             "B_default": prod_picker(by_cond["expr_s2_default"]),
             "B_tuned": manner_picker([*by_cond["expr_s2_tuned"], *by_cond["expr_s2_nodenoise"]], target)}
    out: dict[str, Any] = {}
    for name, take in picks.items():
        if take is None:
            out[name] = None
            continue
        wav = out_dir / "refs_ru" / f"{character['id']}__{name}.wav"
        write_wav(wav, finish(read_span(Path(take["trim_wav"]), 0.0, 1e9)[0]), RATE, subtype="PCM_16")
        write_text_atomic(wav.with_suffix(".txt"), NEUTRAL_TEXT + "\n")
        out[name] = {"wav": str(wav), "text": NEUTRAL_TEXT, "take": take["id"], "condition": take["condition"],
                     **{k: take.get(k) for k in ("arousal", "cer", "cos_to_calm", "f0_median_hz")}}
    return out


def stage_xvoice(out_dir: Path, selection: Mapping[str, Any], scorer: Any, force: bool = False,
                 runner: Callable[[list[dict[str, Any]], Path], list[dict[str, Any]]] = run_xvoice) -> dict[str, Any]:
    """Stage 2: the identical-text X-Voice takes, their scores, the washout audit and the Russian references."""
    path = out_dir / "xvoice.json"
    if path.is_file() and not force:
        log.info("xvoice: %s exists, kept", path)
        return load_json(path)
    items = xvoice_items(selection, out_dir)
    todo = [i for i in items if force or not Path(i["out_wav"]).is_file()]
    worker: dict[str, dict[str, Any]] = {}
    if todo:
        scorer.close()  # the video memory goes to the X-Voice worker
        started = time.monotonic()
        worker = {r["id"]: r for r in runner(todo, out_dir / "xvoice")}
        log.info("xvoice: %d takes in %d s", len(todo), round(time.monotonic() - started))
        errors = [r["error"] for r in worker.values() if r.get("error")]
        if len(errors) == len(todo):
            raise RuntimeError(f"all {len(todo)} X-Voice takes failed; first error: {errors[0]}")
    characters = {c["id"]: c for c in selection["characters"]}
    takes = []
    for item in items:
        take = score_xvoice_take(item, characters[item["character"]], scorer)
        result = worker.get(item["id"]) or {}
        if result.get("error"):
            take["error"] = result["error"]
        take["denoiser_available"] = result.get("denoiser_available")
        takes.append(take)
    report: dict[str, Any] = {"neutral_text": NEUTRAL_TEXT, "conditions": CONDITIONS, "seeds": list(XV_SEEDS),
                              "takes": takes, "characters": {}}
    for cid, character in characters.items():
        mine = [t for t in takes if t["character"] == cid]
        target = num(character["refs"]["expr_en"].get("arousal"))
        conditions: dict[str, Any] = {}
        for name in CONDITIONS:
            good = [t for t in mine if t["condition"] == name and not t.get("error")]
            conditions[name] = {**summarize_condition([t for t in mine if t["condition"] == name]),
                                "audit": audit_r4(good, target)}
        calm_median = conditions["calm_default"]["median_arousal"]
        for name, cond in conditions.items():
            delta = None if cond["median_arousal"] is None or calm_median is None \
                else cond["median_arousal"] - calm_median
            cond["delta_arousal_vs_calm"] = delta
            cond["retention"] = retention(character["en_ref_delta"], delta) if name != "calm_default" else None
        report["characters"][cid] = {"show": character["show"], "en_ref_delta": character["en_ref_delta"],
                                     "target_arousal": target, "conditions": conditions,
                                     "ru_refs": choose_ru_refs(character, mine, out_dir)}
    save_json(path, report)
    return load_json(path)


# --- stage 3 ----------------------------------------------------------------------------------------------------------
def line_id(character: Mapping[str, Any], test: Mapping[str, Any]) -> str:
    return f"{character['id']}__cue{test['index']}__{test['kind']}"


def arm_references(character: Mapping[str, Any], ru_refs: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Reference clip and text of every arm. ``M7_calm`` / ``D_best_take``: the production Russian reference, else
    the calm X-Voice pick. A ``B`` arm without a pick falls back to the calm reference (``ref_fallback``)."""
    m7 = character["m7_ref"]
    if m7.get("exists"):
        calm = {"wav": m7["wav"], "text": m7["text"], "source": "production"}
    elif ru_refs.get("calm_default"):
        calm = {"wav": ru_refs["calm_default"]["wav"], "text": ru_refs["calm_default"]["text"],
                "source": "calm_default"}
    else:
        raise ValueError(f"{character['id']}: no calm Russian reference (no production clip, no X-Voice pick)")
    out = {"M7_calm": calm, "D_best_take": calm}
    for arm in ("B_default", "B_tuned"):
        pick = ru_refs.get(arm)
        out[arm] = {"wav": pick["wav"], "text": pick["text"], "source": pick["take"]} if pick \
            else {**calm, "ref_fallback": True}
    return out


def f5_jobs(selection: Mapping[str, Any], xvoice: Mapping[str, Any], out_dir: Path, device: str
            ) -> list[dict[str, Any]]:
    """The worker jobs of stage 3, lines with the same settings together: the three reference arms with production
    attempts and the rescue ladder (the calm reference as ``alt_ref`` of the ``B`` arms), and the 4 single takes of
    ``D_best_take`` (``attempts=1``: no retry, the seed is the take). Items also carry ``arm``, ``line``, ``kind``."""
    jobs: dict[str, dict[str, Any]] = {}
    for character in selection["characters"]:
        refs = arm_references(character, xvoice["characters"][character["id"]]["ru_refs"])
        base = {**character["f5"], "device": device, "audio_check": "retry"}
        for test in character["tests"]:
            common = {"text": test["tts_text"], "duration": test["f5_duration"], "line": line_id(character, test),
                      "character": character["id"], "cue": test["index"], "kind": test["kind"],
                      **({"listen": test["listen"]} if test.get("listen") else {})}

            def add(settings: dict[str, Any], item: dict[str, Any]) -> None:
                key = json.dumps(settings, ensure_ascii=False, sort_keys=True)
                jobs.setdefault(key, {**settings, "items": []})["items"].append(item)

            for arm in ("M7_calm", "B_default", "B_tuned"):
                key = f"{common['line']}__{arm}"
                alt = {} if arm == "M7_calm" else {"alt_ref_wav": refs["M7_calm"]["wav"],
                                                   "alt_ref_text": refs["M7_calm"]["text"]}
                add({**base, "attempts": 3, "rescue": True, "rescue_alt_ref": True},
                    {**common, **alt, "key": key, "arm": arm, "ref_wav": refs[arm]["wav"],
                     "ref_text": refs[arm]["text"], "ref_fallback": bool(refs[arm].get("ref_fallback")),
                     "out_wav": str(out_dir / "espeech" / arm / f"{key}.wav")})
            for seed in D_SEEDS:
                key = f"{common['line']}__D__s{seed}"
                add({**base, "attempts": 1, "rescue": False},
                    {**common, "key": key, "arm": "D_take", "take_seed": seed, "ref_wav": refs["D_best_take"]["wav"],
                     "ref_text": refs["D_best_take"]["text"],
                     "out_wav": str(out_dir / "espeech" / "D_takes" / f"{key}.wav")})
    return list(jobs.values())


def run_f5(job: dict[str, Any], work: Path) -> list[dict[str, Any]]:
    """Run ``voiceover.f5_worker`` in ``f5_env`` on one job; its per-line results."""
    work.mkdir(parents=True, exist_ok=True)
    job_path, out = work / "job.json", work / "results.json"
    job_path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    run_worker(ENV_WORKERS["f5"], [str(job_path), str(out)], work / "f5_worker.log", cwd=REPO_ROOT)
    return load_json(out)


def score_line(wav: Path, item: Mapping[str, Any], character: Mapping[str, Any], scorer: Any,
               trim: Mapping[str, Any], final: Path) -> dict[str, Any]:
    """Post-process a synthesized line as production does (``postprocess_audio`` with the episode's ``trim``), write
    it to ``final`` and score it: speech check (CER, flags), stress, acoustic defects, emotion, manner, cosine to
    the calm centroid; ``voice_print`` is kept for the continuity cosine."""
    from voiceover.audio_quality import check_audio_quality
    from voiceover.engine import postprocess_audio
    from voiceover.speech_check import RETRY_FLAGS, check_audio

    audio, rate = read_span(wav, 0.0, 1e9)
    processed, _, _ = postprocess_audio(audio[:, None], rate, dict(trim))
    speech = np.asarray(processed, dtype=np.float32)[:, 0]
    write_wav(final, speech, rate, subtype="PCM_16")
    check = check_audio(scorer.recognizer, item["text"], speech, rate)
    quality = check_audio_quality(speech, rate)
    stress = scorer.stress(speech, rate, item["text"], item.get("listen") or [])
    voice_print = scorer.voice_print(speech, rate)
    return {"wav": str(final), "seconds": round(len(speech) / rate, 3), "cer": check["cer"],
            "check_flags": check["flags"], "retry_flags": sorted(set(RETRY_FLAGS) & set(check["flags"])),
            "heard": check["heard"], "stress_checked": stress["checked"], "stress_wrong": stress["wrong"],
            "stress_unaligned": stress["unaligned"], "audio_flags": quality.retry_flags,
            "audio_info_flags": [f for f in quality.flags if f not in quality.retry_flags],
            **describe(speech, rate, scorer, item["text"].replace("+", "")),
            "cos_to_centroid": cosine(voice_print, character["speaker_calm_centroid"]["vector"]),
            "voice_print": voice_print}


def stage_espeech(out_dir: Path, selection: Mapping[str, Any], xvoice: Mapping[str, Any], scorer: Any,
                  device: str = "cuda", force: bool = False,
                  runner: Callable[[dict[str, Any], Path], list[dict[str, Any]]] = run_f5) -> dict[str, Any]:
    """Stage 3: the 4 arms on the held-out lines, post-processed and scored; ``espeech.json``."""
    path = out_dir / "espeech.json"
    if path.is_file() and not force:
        log.info("espeech: %s exists, kept", path)
        return load_json(path)
    characters = {c["id"]: c for c in selection["characters"]}
    results: dict[str, dict[str, Any]] = {}
    items: list[dict[str, Any]] = []
    scorer.close()  # the video memory goes to the F5 worker
    for n, job in enumerate(f5_jobs(selection, xvoice, out_dir, device)):
        items += job["items"]
        todo = []
        for item in job["items"]:
            Path(item["out_wav"]).parent.mkdir(parents=True, exist_ok=True)
            take = Path(item["out_wav"]).with_suffix(".take.json")
            ref_tag = Path(item["out_wav"]).with_suffix(".ref_id")
            ref_p = Path(item["ref_wav"])
            expected_ref = f"{ref_p}|{ref_p.stat().st_mtime_ns}|{ref_p.stat().st_size}" if ref_p.is_file() else str(ref_p)
            same_ref = ref_tag.is_file() and ref_tag.read_text(encoding="utf-8").strip() == expected_ref
            if not force and take.is_file() and Path(item["out_wav"]).is_file() and same_ref:
                results[item["key"]] = load_json(take)  # finished by an interrupted run with the same ref
            else:
                todo.append(item)
        if todo:
            done_map = {r["key"]: r for r in runner({**job, "items": todo}, out_dir / "espeech" / f"job{n}")}
            results.update(done_map)
            for item in todo:
                if not (done_map.get(item["key"]) or {}).get("error") and Path(item["out_wav"]).is_file():
                    ref_p = Path(item["ref_wav"])
                    expected_ref = f"{ref_p}|{ref_p.stat().st_mtime_ns}|{ref_p.stat().st_size}" if ref_p.is_file() else str(ref_p)
                    Path(item["out_wav"]).with_suffix(".ref_id").write_text(expected_ref, encoding="utf-8")
    scored: dict[str, dict[str, Any]] = {}
    for item in items:
        result = results.get(item["key"]) or {"error": "no result from the F5 worker"}
        entry: dict[str, Any] = {k: item.get(k) for k in ("key", "line", "character", "cue", "kind", "arm",
                                                          "ref_wav", "take_seed", "ref_fallback")}
        entry.update(error=result.get("error"), worker_takes=result.get("takes"),
                     attempts_run=result.get("attempts_run"), rescue_step=result.get("rescue_step"))
        if not entry["error"] and Path(item["out_wav"]).is_file():
            character = characters[item["character"]]
            final = out_dir / "espeech_final" / Path(item["out_wav"]).parent.name / f"{item['key']}.wav"
            entry.update(score_line(Path(item["out_wav"]), item, character, scorer, character["f5"]["trim"], final))
        scored[item["key"]] = entry
    lines: list[dict[str, Any]] = []
    for character in selection["characters"]:
        for test in character["tests"]:
            base = line_id(character, test)
            m7 = scored[f"{base}__M7_calm"]
            d_takes = [scored[f"{base}__D__s{seed}"] for seed in D_SEEDS]
            best = pick_best_take(d_takes, num(test.get("arousal")))
            d_arm = {**(best or m7), "arm": "D_best_take", "key": f"{base}__D_best_take",
                     "d_fallback": best is None, "d_take": (best or {}).get("key"),
                     "d_passing": sum(take_passes(t) for t in d_takes),
                     "d_take_arousals": [t.get("arousal") for t in d_takes]}
            for entry in (m7, d_arm, scored[f"{base}__B_default"], scored[f"{base}__B_tuned"]):
                ru_delta = None if num(entry.get("arousal")) is None or num(m7.get("arousal")) is None \
                    else entry["arousal"] - m7["arousal"]
                f0, f0_m7 = num(entry.get("f0_median_hz")), num(m7.get("f0_median_hz"))
                lines.append({**{k: v for k, v in entry.items() if k != "voice_print"}, "show": character["show"],
                              "en_arousal": test.get("arousal"), "en_delta": test.get("delta_arousal"),
                              "ru_delta": ru_delta, "retention": retention(test.get("delta_arousal"), ru_delta),
                              "f0_shift_st": 12 * math.log2(f0 / f0_m7) if f0 and f0_m7 else None,
                              "cos_to_m7": cosine(entry.get("voice_print"), m7.get("voice_print")),
                              "rescued": bool(entry.get("rescue_step")),
                              "fell_back": bool(entry.get("rescue_step") == "alt_ref" or entry.get("ref_fallback")
                                                or entry.get("d_fallback"))})
    report = {"arms": list(ARMS), "d_seeds": list(D_SEEDS), "lines": lines,
              "d_takes": [{k: v for k, v in e.items() if k != "voice_print"} for e in scored.values()
                          if e["arm"] == "D_take"]}
    save_json(path, report)
    return load_json(path)


# --- stage 4: listening pack ------------------------------------------------------------------------------------------
def stage_listen(out_dir: Path, selection: Mapping[str, Any], espeech: Mapping[str, Any], force: bool = False,
                 finisher: Callable[..., Any] | None = None) -> list[dict[str, Any]]:
    """Stage 4: ``listen/`` with, per test line, the original English line, every arm solo (``SOLO_LUFS``) and a
    short scene mix per arm (``SCENE_LUFS``): the original from ``SCENE_PAD_S`` before the line to ``SCENE_PAD_S``
    after it, ducked by ``DUCK_DB`` under the Russian line placed at the line's own start. Returns the index rows
    and writes ``listen_index.md``."""
    folder = out_dir / "listen"
    by_line: dict[str, dict[str, Any]] = {}
    for line in espeech["lines"]:
        by_line.setdefault(line["line"], {})[line["arm"]] = line
    rows: list[dict[str, Any]] = []
    for character in selection["characters"]:
        episode_audio = Path(character["episode"]) / "audio.wav"
        for test in character["tests"]:
            base = line_id(character, test)
            row: dict[str, Any] = {"line": base, "show": character["show_title"], "name": character["name"],
                                   "kind": test["kind"], "text_en": test["text_en"], "text_ru": test["text_ru"],
                                   "en_delta": test.get("delta_arousal"), "files": {}}
            original = folder / f"{base}__orig_en.wav"
            if force or not original.is_file():
                audio, rate = read_span(episode_audio, test["start_s"], test["end_s"])
                write_wav(original, to_loudness(resample(audio, rate, RATE), RATE, SOLO_LUFS, finisher), RATE, "PCM_16")
            row["files"]["orig_en"] = original.name
            for arm in ARMS:
                line = by_line.get(base, {}).get(arm) or {}
                if not line.get("wav") or not Path(line["wav"]).is_file():
                    continue
                solo, scene = folder / f"{base}__{arm}.wav", folder / f"{base}__scene_{arm}.wav"
                if force or not (solo.is_file() and scene.is_file()):
                    voice, rate = read_span(Path(line["wav"]), 0.0, 1e9)
                    voice = to_loudness(resample(voice, rate, RATE), RATE, SOLO_LUFS, finisher)
                    write_wav(solo, voice, RATE, "PCM_16")
                    start = max(0.0, test["start_s"] - SCENE_PAD_S)
                    end = max(test["end_s"], test["start_s"] + len(voice) / RATE) + SCENE_PAD_S
                    bed, bed_rate = read_span(episode_audio, start, end)
                    mixed, _ = scene_mix(resample(bed, bed_rate, RATE), voice, test["start_s"] - start, RATE)
                    write_wav(scene, to_loudness(mixed, RATE, SCENE_LUFS, finisher), RATE, "PCM_16")
                row["files"][arm] = solo.name
                row["files"][f"scene_{arm}"] = scene.name
                row[f"{arm}_note"] = ("fallback" if line.get("fell_back") else "") or ""
            rows.append(row)
    text = ["# Wave 0B listening pack", "",
            "Per line: the original, every arm solo (-18 LUFS), and a short scene mix per arm (-16 LUFS, the "
            "original ducked 12 dB under the Russian line). `M7_calm` is today's voice; `D_best_take` is the same "
            "reference with the most fitting of 4 takes; `B_default` / `B_tuned` use an expressive Russian "
            "reference made by X-Voice.", ""]
    for row in rows:
        text += [f"## {row['show']} - {row['name']} - {row['kind']} (`{row['line']}`)", "",
                 f"- EN: {row['text_en']}", f"- RU: {row['text_ru']}",
                 f"- arousal above the speaker's usual: {_fmt(row['en_delta'], 3)}",
                 f"- original: `{row['files'].get('orig_en')}`"]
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
    """The arms of a group of lines: counts, mean arousal and its difference from ``M7_calm`` on the same lines,
    arousal retention (sum of Russian differences over the sum of English ones), CER, stress, similarity, defects."""
    out: dict[str, Any] = {}
    for arm in ARMS:
        mine = [line for line in lines if line["arm"] == arm]
        good = [line for line in mine if not line.get("error")]
        if not mine:
            continue
        pairs = [(line["en_delta"], line["ru_delta"]) for line in good
                 if num(line.get("en_delta")) is not None and num(line.get("ru_delta")) is not None]
        out[arm] = {
            "lines": len(mine), "errors": len(mine) - len(good), "arousal": mean(g.get("arousal") for g in good),
            "delta_vs_m7": mean(g.get("ru_delta") for g in good), "en_delta": mean(g.get("en_delta") for g in good),
            "retention": retention(sum(a for a, _ in pairs), sum(b for _, b in pairs)) if pairs else None,
            "cer": mean(g.get("cer") for g in good), "f0_shift_st": mean(g.get("f0_shift_st") for g in good),
            "cos_to_centroid": mean(g.get("cos_to_centroid") for g in good),
            "cos_to_m7": mean(g.get("cos_to_m7") for g in good),
            "stress_checked": sum(int(g.get("stress_checked") or 0) for g in good),
            "stress_wrong": sum(int(g.get("stress_wrong") or 0) for g in good),
            "stress_unaligned": sum(int(g.get("stress_unaligned") or 0) for g in good),
            "text_flagged": sum(bool(g.get("retry_flags")) for g in good),
            "audio_flagged": sum(bool(g.get("audio_flags")) for g in good),
            "rescue_rate": mean(float(bool(g.get("rescued"))) for g in good),
            "fallback_rate": mean(float(bool(g.get("fell_back"))) for g in good),
            "emo": {name: mean((g.get("emo") or {}).get(name) for g in good)
                    for name in ("angry", "sad", "neutral", "positive")}}
    return out


def gate_verdict(expressive: Mapping[str, Any], neutral: Mapping[str, Any]) -> dict[str, Any]:
    """Gate 0B from the expressive lines of all shows: does ``B_tuned`` keep ``GATE_RETENTION`` of the English
    arousal difference, beat ``D_best_take`` and ``M7_calm``, and leave text, stress and the voice intact?"""
    tuned, d_arm, m7 = expressive.get("B_tuned") or {}, expressive.get("D_best_take") or {}, \
        expressive.get("M7_calm") or {}
    kept, d_kept = num(tuned.get("retention")), num(d_arm.get("retention"))
    shift, d_shift = num(tuned.get("delta_vs_m7")), num(d_arm.get("delta_vs_m7"))

    def no_worse(key: str, slack: float, higher_is_worse: bool = True) -> bool | None:
        a, b = num(tuned.get(key)), num(m7.get(key))
        if a is None or b is None:
            return None
        return a <= b + slack if higher_is_worse else a >= b - slack

    checks = {"retention_ok": None if kept is None else kept >= GATE_RETENTION,
              "retention_strong": None if kept is None else kept >= GATE_STRONG,
              "beats_m7": None if shift is None else shift > 0.0,
              "beats_d": None if shift is None or d_shift is None else shift > d_shift,
              "cer_ok": no_worse("cer", 0.02), "stress_ok": no_worse("stress_wrong", 0.0),
              "continuity_ok": no_worse("cos_to_centroid", 0.05, higher_is_worse=False)}
    needed = ("retention_ok", "beats_m7", "beats_d", "cer_ok", "stress_ok", "continuity_ok")
    if any(checks[k] is None for k in needed):
        verdict = "incomplete"
    else:
        verdict = "pass" if all(checks[k] for k in needed) else "fail"
    return {"verdict": verdict, "retention_B_tuned": kept, "retention_D_best_take": d_kept,
            "threshold": GATE_RETENTION, "strong_threshold": GATE_STRONG, "checks": checks,
            "neutral_shift_B_tuned": num((neutral.get("B_tuned") or {}).get("delta_vs_m7")),
            "note": "automatic metrics only; the listening pack decides whether the difference is audible and pleasant"}


def build_report(selection: Mapping[str, Any], xvoice: Mapping[str, Any], espeech: Mapping[str, Any]
                 ) -> dict[str, Any]:
    """Everything of ``report_0b.json`` from the three stage files."""
    characters = []
    for c in selection["characters"]:
        characters.append({
            "id": c["id"], "show": c["show"], "show_title": c["show_title"], "name": c["name"], "gender": c["gender"],
            "cues": c["baseline"]["cues"], "median_arousal": c["baseline"]["median_arousal"],
            "median_f0_hz": c["baseline"]["median_f0_hz"], "contrast": c["contrast"], "ref_source": c["ref_source"],
            "calm_ref_arousal": c["refs"]["calm_en"]["arousal"], "expr_ref_arousal": c["refs"]["expr_en"]["arousal"],
            "en_ref_delta": c["en_ref_delta"], "m7_ref": c["m7_ref"]["wav"] if c["m7_ref"]["exists"] else None,
            "tests": [{k: t.get(k) for k in ("index", "kind", "start_s", "end_s", "delta_arousal", "text_en",
                                             "text_ru", "tts_text")} for t in c["tests"]],
            "soft_cues": c.get("soft_cues") or []})
    transfer, audit, hops = [], [], []
    for cid, entry in xvoice["characters"].items():
        calm = entry["conditions"]["calm_default"]
        for name, cond in entry["conditions"].items():
            f0, f0_calm = num(cond.get("median_f0_hz")), num(calm.get("median_f0_hz"))
            transfer.append({"character": cid, "show": entry["show"], "condition": name,
                             "en_ref_delta": entry["en_ref_delta"], "median_arousal": cond["median_arousal"],
                             "delta_arousal_vs_calm": cond["delta_arousal_vs_calm"], "retention": cond["retention"],
                             "f0_shift_st": 12 * math.log2(f0 / f0_calm) if f0 and f0_calm else None,
                             "f0_iqr_semitones": cond.get("median_f0_iqr_semitones"), "cer": cond["median_cer"],
                             "cos_to_calm": cond["median_cos_to_calm"],
                             "cos_to_expr_ref": cond["median_cos_to_expr_ref"], "usable": cond["usable"],
                             "audio_flagged": cond["audio_flagged"]})
            audit.append({"character": cid, "show": entry["show"], "condition": name, **cond["audit"]})
        calm_ref = num((entry["ru_refs"].get("calm_default") or {}).get("arousal"))
        for arm in ("B_default", "B_tuned"):
            ref = num((entry["ru_refs"].get(arm) or {}).get("arousal"))
            lines = [line for line in espeech["lines"] if line["character"] == cid and line["arm"] == arm
                     and line["kind"] == "expressive" and not line.get("error")]
            xv_delta = None if ref is None or calm_ref is None else ref - calm_ref
            es_delta = mean(line.get("ru_delta") for line in lines)
            hops.append({"character": cid, "show": entry["show"], "arm": arm, "en_ref_delta": entry["en_ref_delta"],
                         "xvoice_ru_delta": xv_delta, "espeech_ru_delta": es_delta,
                         "retention_xvoice": retention(entry["en_ref_delta"], xv_delta),
                         "retention_end_to_end": retention(entry["en_ref_delta"], es_delta)})
    shows = list(dict.fromkeys(c["show"] for c in selection["characters"]))
    titles = {c["show"]: c["show_title"] for c in selection["characters"]}
    shoot_out: dict[str, Any] = {}
    for show in [*shows, "all"]:
        mine = [line for line in espeech["lines"] if show in ("all", line["show"])]
        shoot_out[show] = {"title": titles.get(show, "All shows"),
                           **{kind: summarize_arms([line for line in mine if line["kind"] == kind])
                              for kind in ("expressive", "neutral")},
                           "hops": {arm: {key: mean(h[key] for h in hops if h["arm"] == arm
                                                    and show in ("all", h["show"]))
                                          for key in ("en_ref_delta", "xvoice_ru_delta", "espeech_ru_delta",
                                                      "retention_xvoice", "retention_end_to_end")}
                                    for arm in ("B_default", "B_tuned")}}
    return {"neutral_text": selection["neutral_text"], "characters": characters, "xvoice_transfer": transfer,
            "r4_audit": audit, "hops": hops, "shoot_out": shoot_out,
            "gate_0b": gate_verdict(shoot_out["all"]["expressive"], shoot_out["all"]["neutral"])}


def _fmt(value: Any, digits: int = 2, percent: bool = False) -> str:
    number = num(value)
    if number is None:
        return "-" if value is None or isinstance(value, float) else str(value)
    return f"{100 * number:.0f}%" if percent else f"{number:.{digits}f}"


def _table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *("| " + " | ".join(str(cell).replace("|", "/") for cell in row) + " |" for row in rows), ""]


def render_markdown(report: Mapping[str, Any]) -> str:
    """``report_0b.md``: the five tables."""
    out = ["# M8 Wave 0B: EN -> X-Voice -> ESpeech emotion transfer", "",
           f"Identical X-Voice text in every condition: \"{report['neutral_text']}\"", "",
           "Arousal is the `audeering` model's (about 0..1); a delta is a difference of arousal. Retention is the "
           "share of the English difference that is still there in Russian.", "",
           "## 1. Characters and clips", ""]
    out += _table(["show", "character", "sex", "lines", "median arousal", "median F0, Hz", "calm ref", "expr ref",
                   "EN ref delta", "contrast", "source"],
                  ([c["show_title"], c["name"], c["gender"] or "-", str(c["cues"]), _fmt(c["median_arousal"], 3),
                    _fmt(c["median_f0_hz"], 0), _fmt(c["calm_ref_arousal"], 3), _fmt(c["expr_ref_arousal"], 3),
                    _fmt(c["en_ref_delta"], 3), _fmt(c["contrast"], 3), c["ref_source"]]
                   for c in report["characters"]))
    out += _table(["character", "kind", "span, s", "delta", "EN", "RU"],
                  ([c["name"], t["kind"], f"{t['start_s']:.1f}-{t['end_s']:.1f}", _fmt(t["delta_arousal"], 3),
                    t["text_en"], t["text_ru"]] for c in report["characters"] for t in c["tests"]))
    soft = [(c["name"], s) for c in report["characters"] for s in c["soft_cues"]]
    if soft:
        out += ["Soft / whisper-like lines found (acoustic guess, not used in the arms):", ""]
        out += _table(["character", "span, s", "delta", "voiced share", "EN"],
                      ([name, f"{s['start_s']:.1f}-{s['end_s']:.1f}", _fmt(s["delta_arousal"], 3),
                        _fmt(s["voiced_ratio"], 2), s["text_en"]] for name, s in soft))
    out += ["## 2. X-Voice transfer and levers (medians of 6 takes)", ""]
    out += _table(["character", "condition", "arousal", "delta vs calm", "retention", "F0 shift, st", "F0 IQR, st",
                   "CER", "cos calm", "cos expr ref", "usable", "defects"],
                  ([r["character"], r["condition"], _fmt(r["median_arousal"], 3),
                    _fmt(r["delta_arousal_vs_calm"], 3), _fmt(r["retention"], percent=True),
                    _fmt(r["f0_shift_st"], 1), _fmt(r["f0_iqr_semitones"], 1), _fmt(r["cer"], 3),
                    _fmt(r["cos_to_calm"], 2), _fmt(r["cos_to_expr_ref"], 2), str(r["usable"]),
                    str(r["audio_flagged"])] for r in report["xvoice_transfer"]))
    out += ["## 3. Selection washout (R4): which of the same 6 takes each picker takes", ""]
    out += _table(["character", "condition", "target", "min..max", "median of 6", "prod pick", "prod - median",
                   "prod calmer?", "manner pick", "manner recovers"],
                  ([r["character"], r["condition"], _fmt(r["target_arousal"], 3),
                    f"{_fmt(r['min_arousal'], 3)}..{_fmt(r['max_arousal'], 3)}", _fmt(r["median_of_6"], 3),
                    _fmt((r["prod_picker"] or {}).get("arousal"), 3), _fmt(r["prod_minus_median"], 3),
                    {True: "yes", False: "no", None: "-"}[r["prod_calmer_than_median"]],
                    _fmt((r["manner_picker"] or {}).get("arousal"), 3), _fmt(r["manner_recovers"], 3)]
                   for r in report["r4_audit"]))
    out += ["## 4. End to end: 4 arms on the held-out lines", ""]
    for key, show in report["shoot_out"].items():
        out += [f"### {show['title']}", ""]
        for kind in ("expressive", "neutral"):
            arms = show[kind]
            if not arms:
                continue
            out += [f"{kind.capitalize()} lines:", ""]
            out += _table(["arm", "lines", "arousal", "delta vs M7", "retention", "CER", "stress wrong/checked",
                           "unaligned", "cos centroid", "cos M7", "F0 shift, st", "text flags", "defects", "rescue",
                           "fallback"],
                          ([arm, str(a["lines"]), _fmt(a["arousal"], 3), _fmt(a["delta_vs_m7"], 3),
                            _fmt(a["retention"], percent=True), _fmt(a["cer"], 3),
                            f"{a['stress_wrong']}/{a['stress_checked']}", str(a["stress_unaligned"]),
                            _fmt(a["cos_to_centroid"], 2), _fmt(a["cos_to_m7"], 2), _fmt(a["f0_shift_st"], 1),
                            str(a["text_flagged"]), str(a["audio_flagged"]), _fmt(a["rescue_rate"], percent=True),
                            _fmt(a["fallback_rate"], percent=True)] for arm, a in arms.items()))
        out += ["Arousal difference hop by hop (expressive lines):", ""]
        out += _table(["arm", "EN ref", "X-Voice RU ref", "ESpeech RU", "kept after X-Voice", "kept end to end"],
                      ([arm, _fmt(h["en_ref_delta"], 3), _fmt(h["xvoice_ru_delta"], 3), _fmt(h["espeech_ru_delta"], 3),
                        _fmt(h["retention_xvoice"], percent=True), _fmt(h["retention_end_to_end"], percent=True)]
                       for arm, h in show["hops"].items()))
    gate = report["gate_0b"]
    out += ["## 5. Gate 0B", "", f"Verdict: **{gate['verdict']}** ({gate['note']}).", "",
            f"- `B_tuned` keeps {_fmt(gate['retention_B_tuned'], percent=True)} of the English arousal difference on "
            f"expressive lines (needed: {_fmt(gate['threshold'], percent=True)}, strong: "
            f"{_fmt(gate['strong_threshold'], percent=True)}); `D_best_take` keeps "
            f"{_fmt(gate['retention_D_best_take'], percent=True)}.",
            f"- shift of `B_tuned` on neutral control lines: {_fmt(gate['neutral_shift_B_tuned'], 3)} (should stay "
            "near 0)."]
    out += [f"- {name}: {({True: 'yes', False: 'no', None: 'not measured'})[value]}"
            for name, value in gate["checks"].items()]
    return "\n".join(out) + "\n"


def stage_report(out_dir: Path, selection: Mapping[str, Any], xvoice: Mapping[str, Any],
                 espeech: Mapping[str, Any]) -> dict[str, Any]:
    report = finite(build_report(selection, xvoice, espeech))
    save_json(out_dir / "report_0b.json", report)
    write_text_atomic(out_dir / "report_0b.md", render_markdown(report))
    return report


# --- CLI --------------------------------------------------------------------------------------------------------------
def dry_run(shows: Sequence[Show], out_dir: Path) -> list[str]:
    """What a run would do, from the files only (no model, nothing written); problems start with ``MISSING``."""
    lines = [f"out dir: {out_dir} ({'exists' if out_dir.exists() else 'will be created'})"]
    for env in ("xvoice_env", "f5_env"):
        ok = (REPO_ROOT / env / "bin" / "python").exists()
        lines.append(f"{'ok' if ok else 'MISSING'}: {env}")
    lines.append(f"{'ok' if (REPO_ROOT / 'models' / 'X-Voice').is_dir() else 'MISSING'}: models/X-Voice")
    for show in shows:
        missing = [name for name in REQUIRED_FILES if not (show.path / name).is_file()]
        if not any((show.path / name).is_file() for name in ("dub.ru.f5.json", "subs.ru.json")):
            missing.append("dub.ru.f5.json / subs.ru.json")
        if missing:
            lines.append(f"MISSING: {show.key}: {', '.join(missing)} in {show.path}")
            continue
        cues, dropped = load_cues(show.path)
        counts = Counter(c["speaker"] for c in cues)
        busy = [s for s, n in counts.most_common(MAX_SPEAKERS) if n >= MIN_SPEAKER_CUES]
        vocals = (show.path / "separation" / "vocals.16k.wav").is_file()
        lines.append(f"ok: {show.key} ({show.title}): {len(cues)} candidate lines, {len(busy)} speakers with "
                     f"{MIN_SPEAKER_CUES}+ lines to measure ({sum(counts[s] for s in busy)} lines), separated vocals "
                     f"{'found' if vocals else 'not found (raw audio is used)'}; left out: "
                     + (", ".join(f"{k} {v}" for k, v in dropped.most_common()) or "none"))
    people = 2 * len(shows)
    lines.append(f"plan: {people} characters; X-Voice {people} x {len(CONDITIONS)} conditions x {len(XV_SEEDS)} "
                 f"seeds = {people * len(CONDITIONS) * len(XV_SEEDS)} takes; ESpeech {people * 3} test lines x "
                 f"(3 reference arms + {len(D_SEEDS)} D takes) = {people * 3 * (3 + len(D_SEEDS))} lines; "
                 f"listening pack {people * 3} lines x {len(ARMS)} arms")
    for name in ("selection.json", "xvoice.json", "espeech.json", "report_0b.json"):
        lines.append(f"stage file {name}: {'exists (kept unless --force)' if (out_dir / name).is_file() else 'to do'}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "output" / "exp_m8_w0" / "w0b")
    parser.add_argument("--select-only", action="store_true", help="stop after the selection (selection.json)")
    parser.add_argument("--stop-after", choices=("select", "xvoice", "espeech"), help="stop after this stage")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs and print the plan, write nothing")
    parser.add_argument("--force", action="store_true", help="redo the stages whose results exist")
    parser.add_argument("--shows", nargs="+", choices=[s.key for s in SHOWS], help="only these shows")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    shows = [s for s in SHOWS if not args.shows or s.key in args.shows]
    out_dir = args.out_dir.resolve()
    if args.dry_run:
        lines = dry_run(shows, out_dir)
        print("\n".join(lines))
        return 1 if any(line.startswith("MISSING") for line in lines) else 0
    stop = "select" if args.select_only else args.stop_after
    scorer = Scorer(args.device)
    try:
        selection = stage_select(out_dir, shows, scorer, args.force)
        log.info("selection: %d characters -> %s", len(selection["characters"]), out_dir / "selection.json")
        if stop == "select":
            return 0
        xvoice = stage_xvoice(out_dir, selection, scorer, args.force)
        if stop == "xvoice":
            return 0
        espeech = stage_espeech(out_dir, selection, xvoice, scorer, args.device, args.force)
        if stop == "espeech":
            return 0
    finally:
        scorer.close()
    stage_listen(out_dir, selection, espeech, args.force)
    report = stage_report(out_dir, selection, xvoice, espeech)
    log.info("Gate 0B: %s; report %s, listening pack %s", report["gate_0b"]["verdict"], out_dir / "report_0b.md",
             out_dir / "listen" / "listen_index.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
