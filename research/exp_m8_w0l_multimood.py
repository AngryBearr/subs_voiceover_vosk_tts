"""Milestone 8, Wave 0L: a real multi-mood Russian voice actor as the ESpeech reference, against ``M7_calm``.

    subs_env/bin/python -m research.exp_m8_w0l_multimood
        [--out-dir output/exp_m8_w0l_multimood] [--device cuda] [--seed 42]
        [--stop-after donors|synth|score|pack] [--dry-run] [--force]

Question: does genuine human Russian acting (one studio actor of ``langswap/dialogs-ru-emotional-conversations``
with real ``neutral`` / ``angry`` / ``happy|surprise`` / ``sad`` / ``whisper`` recordings of the SAME person), fed
straight into the untouched production ESpeech, beat today's ``M7_calm`` (the hero's calm Russian clone) and the
same actor's calm-only control in video-synced -12 dB scene mixes? Three arms on 10 real scenes + 4 homograph
lines, using production ``ESpeech`` retry settings (``prod_retry``: ``attempts=3``, ``rescue=True``):

- ``M7_calm``: the hero's production ``calm_ru_wav`` (the episode's ``dub.ru.f5.json`` ``voice``) + its ``.txt``.
- ``Actor_calm``: the cast actor's picked ``neutral`` clip.
- ``Actor_multimood``: the cast actor's clip of the scene's mood (the neutral scene reuses ``Actor_calm``).

Self-contained: the three episodes are read straight from their production folders (``dub.ru.f5.json``,
``audio.wav``, ``source.json``); nothing of the deleted ``output/exp_m8_w0`` is needed. Every stage keeps its result
in ``--out-dir`` and is skipped when it is there (``--force`` redoes them):

1. ``donors.json``: per ``(actor, mood)`` bucket (11) up to 8 evenly spaced Dialogs candidates downloaded one by one
   (never the whole dataset) into ``<out>/dialogs_cache``, checked (clipping, level, clean ending, ASR CER) and
   measured (arousal, GigaAM-Emo, voicing, ``resnet293-ft`` cosine to the actor's picked neutral clip); one picked
   per bucket and finished to ``refs/<actor>_<mood>.wav`` (24 kHz; -23 LUFS, whispers -3 dBFS peak as 0F-1) + ``.txt``.
2. ``synth.json``: the lines prepared by the production ``F5Engine`` (numbers, RUAccent per cue, stress
   dictionary); ONE ``voiceover.f5_worker`` run; every take through the production trim (soft -55 dBFS edge only
   for the whispered ``Actor_multimood`` takes).
3. ``score.json`` + ``report_0l.json`` / ``report_0l.md``: every take scored by one scorer (``Scorer0C``).
4. ``blind_pack/`` + ``pack.json``: the 10-scene video-synced blind pack (``ui.blind_listen``); arm names only in
   ``key.json``. Viewer: ``subs_env/bin/python -m ui.blind_listen output/exp_m8_w0l_multimood/blind_pack``.

``--dry-run`` only checks the inputs and prints the plan: no model is loaded, nothing is downloaded or written.
Downloaded dataset files are only read as audio / CSV; nothing is ever executed from them.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import time
from dataclasses import dataclass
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
from stt.runner import REPO_ROOT, load_json
from utils.atomic_io import write_text_atomic
from voiceover.text import join_lines

log = logging.getLogger("research.exp_m8_w0l_multimood")

STAGES: tuple[str, ...] = ("donors", "synth", "score", "pack")
DEFAULT_OUT = REPO_ROOT / "output" / "exp_m8_w0l_multimood"
LOCAL_DONORS_DIR = REPO_ROOT / "models" / "espeech_donors"
SHOWS: dict[str, w0b.Show] = {s.key: s for s in w0b.SHOWS}  # superman / tar / survivor (the verified episodes)


# --- scenes, heroes, cast ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Scene:
    id: str
    show: str
    cue: int
    mood: str
    actor: str  # Dialogs speaker_id cast for the hero (D male; M, S female)


SCENES: tuple[Scene, ...] = (
    Scene("g04_superman_perry_angry_c291", "superman", 291, "angry", "D"),
    Scene("g05_superman_perry_whisper_c213", "superman", 213, "whisper", "D"),
    Scene("g08_tar_leslie_angry_c800", "tar", 800, "angry", "M"),
    Scene("g10_tar_leslie_excited_c687", "tar", 687, "excited", "M"),
    Scene("g11_tar_leslie_sad_c851", "tar", 851, "sad", "M"),
    Scene("g13_survivor_genevieve_sad_c15", "survivor", 15, "sad", "S"),
    Scene("g15_survivor_genevieve_whisper_c298", "survivor", 298, "whisper", "S"),
    Scene("g16_survivor_rick_angry_c784", "survivor", 784, "angry", "D"),
    Scene("g17_survivor_rick_excited_c869", "survivor", 869, "excited", "D"),
    Scene("g18_survivor_rick_neutral_c387", "survivor", 387, "neutral", "D"),
)
# the homograph line once per hero: (a scene of the hero, the mood whose actor clip voices it)
HOMOGRAPHS: tuple[tuple[str, str], ...] = (("g04_superman_perry_angry_c291", "angry"),
                                           ("g16_survivor_rick_angry_c784", "angry"),
                                           ("g08_tar_leslie_angry_c800", "angry"),
                                           ("g13_survivor_genevieve_sad_c15", "sad"))
ACTOR_GENDER: dict[str, str] = {"D": "male", "M": "female", "S": "female"}

# --- donors (Dialogs, OpenRAIL) ---
DATASET_REPO = w0f.DATASET_REPO
BUCKETS: dict[str, tuple[str, ...]] = {"D": ("neutral", "angry", "excited", "whisper"),
                                       "M": ("neutral", "angry", "excited", "sad"),
                                       "S": ("neutral", "sad", "whisper")}
MOOD_LABELS: dict[str, frozenset[str]] = {"neutral": frozenset({"neutral"}), "angry": frozenset({"angry"}),
                                          "excited": frozenset({"happy", "surprise"}), "sad": frozenset({"sad"}),
                                          "whisper": frozenset({"whisper"})}
SECONDS, SECONDS_FALLBACK, MIN_POOL = (4.5, 8.5), (3.5, 9.5), 3
CANDIDATES_PER_BUCKET = 8
MIN_TEXT_CHARS = 20
WHISPER_FIRST = "part11_"  # the dataset's true unvoiced whisper session (0F)
MAX_CLIPPED_SHARE = w0f.MAX_CLIPPED_SHARE
MIN_RMS_DBFS: dict[str, float] = {"whisper": w0g.MIN_RMS_DBFS["whisper"]}  # -56 for whispers (0G), else -45
DEFAULT_MIN_RMS_DBFS = w0f.MIN_DONOR_RMS_DBFS
END_MAX_TAIL_DB = w0f.END_MAX_TAIL_DB
CER_MAX: dict[str, float] = {"whisper": 0.25}  # ASR is weak on unvoiced whisper
DEFAULT_CER_MAX = 0.12
NEUTRAL_MIN_VOICED = 0.35
MIN_COS_TO_NEUTRAL = 0.55
WHISPER_VOICED, WHISPER_VOICED_FALLBACK = 0.15, 0.25
WHISPER_TARGET_S = 7.0
REF_LUFS = -23.0

# --- synthesis (production ESpeech, prod_retry: attempts=3, rescue=True) ---
ARMS: tuple[str, ...] = ("M7_calm", "Actor_calm", "Actor_multimood")
ARM_DESCRIPTIONS: dict[str, str] = {
    "M7_calm": "production: the hero's calm Russian clone (calm_ru_wav) -> ESpeech",
    "Actor_calm": "the cast Dialogs actor's neutral studio clip -> ESpeech",
    "Actor_multimood": "the cast Dialogs actor's studio clip of the scene's mood -> ESpeech",
}
SEED = 1001
JOB_SETTINGS: dict[str, Any] = {**w0a.COMMON_JOB, **w0a.MODE_SETTINGS["prod_retry"]}
WHISPER_EDGE_DBFS = -55.0  # soft edge for real whispers (0F-1's -40 cut the start of "Как стыдно")

# --- blind pack ---
HALF_WINDOW_S = 6.0
PACK_TITLE = "Эмоции в озвучке: слепое сравнение (живой актёр)"
PACK_TAGS: tuple[str, ...] = w0d.PACK_TAGS
PACK_DESCRIPTION = w0d.PACK_DESCRIPTION
EXTRA_LEAK_WORDS: tuple[str, ...] = ("0L", "Actor", "Donor", "Dialogs", "multimood", "Dima", "Masha", "Sveta",
                                     "M7", "calm")
REPORT_KEYS = ("seconds", "window_s", "overflow_s", "overflows", "cer", "heard", "missing_words", "stress_checked",
               "stress_wrong", "stress_all_wrong", "stress_errors", "defects", "arousal", "valence", "giga_angry",
               "giga_sad", "voiced_ratio", "rms_dbfs", "lufs", "f0_median_hz", "cos_hero", "cos_actor",
               "delta_arousal_vs_m7", "delta_arousal_vs_actor_calm", "delta_voiced_vs_m7", "f0_shift_st_vs_m7",
               "passthrough", "trim_removed_s", "edge_dbfs")


# --- small helpers ----------------------------------------------------------------------------------------------------
def save_json(path: Path, data: Any) -> None:
    w0b.save_json(path, data)  # finite numbers, UTF-8, ensure_ascii=False, atomic


def overlaps(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def scene_by_id(sid: str) -> Scene:
    return next(s for s in SCENES if s.id == sid)


def voice_path(cue: Mapping[str, Any]) -> Path:
    """The hero's production reference: ``voice`` of the cue without its ``#<hash>`` suffix."""
    return Path(str(cue.get("voice") or "").split("#", 1)[0])


def load_cues(show: str) -> dict[int, dict[str, Any]]:
    return {int(c["index"]): c for c in load_json(SHOWS[show].path / "dub.ru.f5.json") if "index" in c}


def load_heroes() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """``(scenes, heroes)``: per scene id its cue facts; per hero (``<show>__<speaker>``) its name, gender and calm
    reference. Raises ``SystemExit`` on any inconsistency (cue missing, the same hero with two voices...)."""
    scenes: dict[str, dict[str, Any]] = {}
    heroes: dict[str, dict[str, Any]] = {}
    cues = {show: load_cues(show) for show in sorted({s.show for s in SCENES})}
    for scene in SCENES:
        cue = cues[scene.show].get(scene.cue)
        if cue is None:
            raise SystemExit(f"{scene.id}: cue {scene.cue} is not in {SHOWS[scene.show].path / 'dub.ru.f5.json'}")
        hero = f"{scene.show}__{cue['speaker']}"
        voice = voice_path(cue)
        info = {"id": hero, "show": scene.show, "show_title": SHOWS[scene.show].title, "speaker": cue["speaker"],
                "name": str(cue.get("speaker_name") or cue["speaker"]), "gender": cue.get("gender"),
                "calm_ru_wav": str(voice), "calm_ru_txt": str(voice.with_suffix(".txt")), "actor": scene.actor}
        old = heroes.setdefault(hero, info)
        if (old["calm_ru_wav"], old["actor"]) != (info["calm_ru_wav"], info["actor"]):
            raise SystemExit(f"{scene.id}: hero {hero} has another voice or actor than in an earlier scene")
        if ACTOR_GENDER[scene.actor] != cue.get("gender"):
            raise SystemExit(f"{scene.id}: actor {scene.actor} ({ACTOR_GENDER[scene.actor]}) cast for a "
                             f"{cue.get('gender')} hero")
        start, end = float(cue["start"]) / 1000.0, float(cue["end"]) / 1000.0
        scenes[scene.id] = {"id": scene.id, "show": scene.show, "cue": scene.cue, "mood": scene.mood,
                            "actor": scene.actor, "hero": hero, "start_s": start, "end_s": end,
                            "window_s": round(float(cue.get("window_ms") or cue["duration"]) / 1000.0, 3),
                            "text_ru": w0d.plain_ru(join_lines(cue.get("text"))),
                            "text_en": join_lines(cue.get("text_en"))}
    return scenes, heroes


def needed_buckets() -> set[tuple[str, str]]:
    """Every ``(actor, mood)`` reference the arms use (the neutral one always)."""
    out = {(s.actor, s.mood) for s in SCENES} | {(s.actor, "neutral") for s in SCENES}
    return out | {(scene_by_id(sid).actor, mood) for sid, mood in HOMOGRAPHS}


# --- stage 1: donors --------------------------------------------------------------------------------------------------
def read_metadata(path: Path) -> list[dict[str, Any]]:
    """``metadata.csv`` (``|``-separated, no quoting: texts may hold quote marks) with a float ``duration``."""
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="|", quoting=csv.QUOTE_NONE):
            try:
                row["duration"] = float(row.get("duration") or "nan")
            except ValueError:
                row["duration"] = math.nan
            rows.append(dict(row))
    return rows


def clean_text(text: str) -> bool:
    text = text.strip()
    return len(text) >= MIN_TEXT_CHARS and "[" not in text and "]" not in text and w0b.clean_ru_text(text)


def evenly(items: Sequence[Any], k: int) -> list[Any]:
    if k <= 0:
        return []
    if len(items) <= k:
        return list(items)
    picks = sorted({round(i * (len(items) - 1) / (k - 1)) for i in range(k)}) if k > 1 else [len(items) // 2]
    return [items[i] for i in picks]


def bucket_candidates(rows: Sequence[Mapping[str, Any]], actor: str, mood: str) -> tuple[list[dict[str, Any]], str]:
    """Up to ``CANDIDATES_PER_BUCKET`` rows of the bucket (deterministic): clean text, 4.5-8.5 s (3.5-9.5 s when
    fewer than ``MIN_POOL``), evenly spaced over the sorted pool; whispers take ``part11_`` clips first."""
    def pool(bounds: tuple[float, float]) -> list[dict[str, Any]]:
        return sorted((dict(r) for r in rows if r.get("speaker_id") == actor and r.get("emotion") in MOOD_LABELS[mood]
                       and bounds[0] <= float(r["duration"]) <= bounds[1] and clean_text(str(r.get("text") or ""))),
                      key=lambda r: str(r["audio_path"]))

    found, used = pool(SECONDS), f"{SECONDS[0]}-{SECONDS[1]} s"
    if len(found) < MIN_POOL:
        found, used = pool(SECONDS_FALLBACK), f"{SECONDS_FALLBACK[0]}-{SECONDS_FALLBACK[1]} s (fallback)"
    if mood != "whisper":
        return evenly(found, CANDIDATES_PER_BUCKET), used
    first = [r for r in found if WHISPER_FIRST in str(r["audio_path"])][:CANDIDATES_PER_BUCKET]
    rest = [r for r in found if WHISPER_FIRST not in str(r["audio_path"])]
    return first + evenly(rest, CANDIDATES_PER_BUCKET - len(first)), used


def hf_metadata() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(DATASET_REPO, "metadata.csv", repo_type="dataset"))


def hf_fetch(filename: str, cache: Path) -> Path:
    """One dataset WAV into ``cache`` (kept when it is there already)."""
    target = cache / filename
    if target.is_file():
        return target
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(DATASET_REPO, filename, repo_type="dataset", local_dir=str(cache)))


def inspect_clip(wav: Path, text: str, mood: str, scorer: Any) -> tuple[dict[str, Any], np.ndarray]:
    """Acoustic checks (``w0f.inspect_donor``: clipping, level, clean ending, voicing), the ASR CER, arousal and
    GigaAM-Emo; the problems with the 0L thresholds. Also the clip's voice print."""
    from voiceover.speech_check import check_audio

    acoustic = w0f.inspect_donor(wav, text)
    audio, rate = w0b.read_span(wav, 0.0, 1e9)
    emo = w0b.describe(audio, rate, scorer, text)
    cer = w0b.num(check_audio(scorer.recognizer, text, audio, rate).get("cer"))
    rms, tail = w0b.num(acoustic.get("rms_dbfs")), w0b.num(acoustic.get("tail_db_vs_rms"))
    checks = {"clipping": float(acoustic.get("clipped_share") or 0.0) > MAX_CLIPPED_SHARE,
              "too_quiet": rms is None or rms < MIN_RMS_DBFS.get(mood, DEFAULT_MIN_RMS_DBFS),
              "cut_off": tail is None or tail > END_MAX_TAIL_DB,
              "bad_asr": cer is None or cer > CER_MAX.get(mood, DEFAULT_CER_MAX)}
    giga = emo.get("emo") or {}
    info = {"seconds": acoustic.get("seconds"), "rms_dbfs": rms, "lufs": acoustic.get("lufs"),
            "peak": acoustic.get("peak"), "clipped_share": acoustic.get("clipped_share"), "tail_db_vs_rms": tail,
            "voiced_ratio": w0b.num(acoustic.get("voiced_ratio")), "f0_median_hz": acoustic.get("f0_median_hz"),
            "cer": cer, "arousal": w0b.num(emo.get("arousal")), "valence": w0b.num(emo.get("valence")),
            "giga_angry": w0b.num(giga.get("angry")), "giga_sad": w0b.num(giga.get("sad")), "emo": giga,
            "problems": [k for k, bad in checks.items() if bad]}
    return info, scorer.voice_print(audio, rate)


def _n(value: Any, default: float = 0.0) -> float:
    number = w0b.num(value)
    return default if number is None else number


def pick_neutral(cands: Sequence[Mapping[str, Any]]) -> tuple[Mapping[str, Any] | None, str]:
    """The cleanest neutral clip with ``voiced_ratio >= 0.35`` whose arousal is nearest to the median of them."""
    ok = [c for c in cands if not c["problems"] and _n(c.get("voiced_ratio")) >= NEUTRAL_MIN_VOICED
          and w0b.num(c.get("arousal")) is not None]
    if not ok:
        return None, "no clean voiced neutral clip"
    mid = w0b.median(c["arousal"] for c in ok) or 0.0
    best = min(ok, key=lambda c: (abs(c["arousal"] - mid), _n(c.get("cer"), 9.0), str(c["audio_path"])))
    return best, f"arousal nearest to the median {mid:.3f} of {len(ok)} clean neutral clips"


def mood_score(c: Mapping[str, Any], mood: str) -> float:
    if mood == "angry":
        return _n(c.get("arousal")) + _n(c.get("giga_angry"))
    if mood == "excited":
        return _n(c.get("arousal"))
    return -_n(c.get("arousal")) + 0.5 * _n(c.get("giga_sad"))  # sad


def pick_mood(cands: Sequence[Mapping[str, Any]], mood: str, neutral_arousal: float | None
              ) -> tuple[Mapping[str, Any] | None, str]:
    """The bucket's clip (rules in the module plan): whisper by the least voicing then length nearest to 7 s (no
    cosine floor: whisper lowers the embedder cosine); the others among ``cos_to_actor_neutral >= MIN_COS_TO_NEUTRAL``
    (0.55) by the mood score, else the highest cosine among the clips that moved the right way from the neutral clip."""
    ok = [c for c in cands if not c["problems"] and w0b.num(c.get("arousal")) is not None]
    if mood == "whisper":
        for cap in (WHISPER_VOICED, WHISPER_VOICED_FALLBACK):
            quiet = [c for c in ok if _n(c.get("voiced_ratio"), 1.0) <= cap]
            if quiet:
                best = min(quiet, key=lambda c: (_n(c.get("voiced_ratio"), 1.0),
                                                 abs(_n(c.get("seconds")) - WHISPER_TARGET_S)))
                return best, f"least voicing (voiced <= {cap}), then length nearest {WHISPER_TARGET_S} s"
        return None, f"no clean whisper with voiced <= {WHISPER_VOICED_FALLBACK}"
    strong = [c for c in ok if _n(c.get("cos_to_actor_neutral"), -1.0) >= MIN_COS_TO_NEUTRAL]
    if strong:
        return max(strong, key=lambda c: mood_score(c, mood)), f"cos >= {MIN_COS_TO_NEUTRAL}, best {mood} score"
    sign = -1.0 if mood == "sad" else 1.0
    right = [c for c in ok if neutral_arousal is not None and sign * (c["arousal"] - neutral_arousal) > 0]
    pool = right or ok
    if not pool:
        return None, "no clean clip"
    best = max(pool, key=lambda c: _n(c.get("cos_to_actor_neutral"), -1.0))
    return best, ("fallback: highest cos " + ("with the right arousal gap" if right else "(no clip moved the right way)"))


def write_ref(src: Path, text: str, mood: str, out: Path) -> dict[str, Any]:
    """``refs/<actor>_<mood>.wav`` + ``.txt`` (plain text). Whispers exactly as 0F-1 (``w0f.write_donor_ref``:
    24 kHz mono, -3 dBFS peak, the production reference finish); the others the same 24 kHz finish brought to
    ``REF_LUFS`` (one level across moods)."""
    if mood == "whisper":
        return {**w0f.write_donor_ref(src, text, out), "finish": "0F-1: -3 dBFS peak + reference finish"}
    from stt.ru_samples import RATE, finish

    audio, rate = w0b.read_span(src, 0.0, 1e9)
    ref, norm = w0a.normalize_loudness(finish(w0b.stitch_reference([audio], rate, RATE), RATE), RATE, REF_LUFS)
    w0b.write_wav(out, ref, RATE, subtype="PCM_16")
    write_text_atomic(out.with_suffix(".txt"), text + "\n")
    return {"wav": str(out), "text": text, **w0f.loudness(out), "finish": f"reference finish, {REF_LUFS} LUFS",
            "normalize": norm}


def stage_donors(out_dir: Path, scorer: Any, force: bool = False,
                 metadata: Callable[[], Path] = hf_metadata,
                 fetch: Callable[[str, Path], Path] = hf_fetch) -> dict[str, Any]:
    """Stage 1: ``donors.json``: every candidate with its checks; neutral picked first per actor (its print is the
    actor's anchor), then the other moods against it; the 11 references written."""
    path = out_dir / "donors.json"
    if path.is_file() and not force:
        log.info("donors: %s exists, kept", path)
        return load_json(path)
    rows = read_metadata(metadata())
    cache = out_dir / "dialogs_cache"
    table: dict[str, Any] = {}
    picks: dict[str, Any] = {}
    for actor, moods in BUCKETS.items():
        prints: dict[str, np.ndarray] = {}
        cands_by_mood: dict[str, list[dict[str, Any]]] = {}
        for mood in moods:
            rows_here, bounds = bucket_candidates(rows, actor, mood)
            cands = []
            for row in rows_here:
                cand: dict[str, Any] = {"audio_path": row["audio_path"], "label": row.get("emotion"),
                                        "text": str(row.get("text") or "").strip(), "duration": row["duration"]}
                try:
                    wav = fetch(str(row["audio_path"]), cache)
                    info, prints[str(row["audio_path"])] = inspect_clip(wav, cand["text"], mood, scorer)
                    cand.update(wav=str(wav), error=None, **info)
                except Exception as exc:  # noqa: BLE001 - one bad file never stops the stage; it is recorded
                    cand.update(error=f"{type(exc).__name__}: {exc}"[:300], problems=["error"])
                cands.append(cand)
            cands_by_mood[mood] = cands
            table[f"{actor}_{mood}"] = {"bounds": bounds, "candidates": cands}
            log.info("donors: %s_%s %d candidates, %d clean", actor, mood, len(cands),
                     sum(not c["problems"] for c in cands))
        neutral, why = pick_neutral(cands_by_mood["neutral"])
        if neutral is None:
            raise RuntimeError(f"actor {actor}: {why} (see {path})")
        anchor = prints[str(neutral["audio_path"])]
        for mood in moods:
            for cand in cands_by_mood[mood]:
                vp = prints.get(str(cand["audio_path"]))
                cand["cos_to_actor_neutral"] = None if vp is None else w0b.cosine(vp, anchor)
        for mood in moods:
            best, rule = (neutral, why) if mood == "neutral" else \
                pick_mood(cands_by_mood[mood], mood, w0b.num(neutral.get("arousal")))
            if best is None:
                save_json(out_dir / "donors_candidates.json", table)
                raise RuntimeError(f"bucket {actor}_{mood}: {rule} (see {out_dir / 'donors_candidates.json'})")
            for cand in cands_by_mood[mood]:
                cand["picked"] = cand is best
            ref = write_ref(Path(best["wav"]), best["text"], mood, out_dir / "refs" / f"{actor}_{mood}.wav")
            picks[f"{actor}_{mood}"] = {"actor": actor, "mood": mood, "rule": rule,
                                        **{k: best.get(k) for k in ("audio_path", "label", "text", "duration", "cer",
                                                                    "arousal", "giga_angry", "giga_sad",
                                                                    "voiced_ratio", "f0_median_hz",
                                                                    "cos_to_actor_neutral", "lufs", "rms_dbfs")},
                                        "ref": ref}
    report = {"dataset": DATASET_REPO, "license": w0f.DATASET_LICENSE, "buckets": {a: list(m) for a, m in
                                                                                   BUCKETS.items()},
              "rules": {"seconds": SECONDS, "seconds_fallback": SECONDS_FALLBACK, "per_bucket": CANDIDATES_PER_BUCKET,
                        "max_clipped_share": MAX_CLIPPED_SHARE, "min_rms_dbfs": DEFAULT_MIN_RMS_DBFS,
                        "min_rms_dbfs_whisper": MIN_RMS_DBFS["whisper"], "end_max_tail_db": END_MAX_TAIL_DB,
                        "cer_max": DEFAULT_CER_MAX, "cer_max_whisper": CER_MAX["whisper"],
                        "neutral_min_voiced": NEUTRAL_MIN_VOICED, "min_cos_to_neutral": MIN_COS_TO_NEUTRAL,
                        "whisper_voiced": [WHISPER_VOICED, WHISPER_VOICED_FALLBACK], "ref_lufs": REF_LUFS},
              "candidates": table, "picks": picks}
    save_json(path, report)
    return load_json(path)


# --- stage 2: synthesis -----------------------------------------------------------------------------------------------
def prepare_lines(scenes: Mapping[str, Mapping[str, Any]], heroes: Mapping[str, Mapping[str, Any]]
                  ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The 14 test lines: the 10 scenes prepared per show by the production ``F5Engine`` (``w0b.production_lines``:
    numbers, RUAccent per cue, the episode's stress dictionary, ``+`` marks kept, listened words, duration), and
    the 0A / 0G homograph line (``w0g.homograph_line``) once per hero; plus each show's engine settings."""
    lines: list[dict[str, Any]] = []
    settings: dict[str, Any] = {}
    for show in sorted({s["show"] for s in scenes.values()}):
        mine = [s for s in scenes.values() if s["show"] == show]
        fallback = Path(heroes[mine[0]["hero"]]["calm_ru_wav"])
        prepared, settings[show] = w0b.production_lines(
            SHOWS[show], [{"index": n, "text_ru": s["text_ru"]} for n, s in enumerate(mine)], fallback)
        for scene, row in zip(mine, prepared):
            lines.append({"line_key": scene["id"], "kind": "scene", "scene": scene["id"], "hero": scene["hero"],
                          "actor": scene["actor"], "mood": scene["mood"], "text": row["tts_text"],
                          "listen": list(row.get("listen") or []), "duration": row["f5_duration"],
                          "window_s": scene["window_s"]})
    homograph = w0g.homograph_line()
    for sid, mood in HOMOGRAPHS:
        scene = scenes[sid]
        lines.append({"line_key": f"homograph__{scene['hero']}", "kind": "homograph", "scene": None,
                      "hero": scene["hero"], "actor": scene["actor"], "mood": mood, "text": homograph["text"],
                      "listen": list(homograph["listen"]), "duration": homograph["f5_duration"],
                      "window_s": homograph["window_s"]})
    order = {s.id: n for n, s in enumerate(SCENES)}
    lines.sort(key=lambda ln: (ln["kind"] != "scene", order.get(ln["scene"] or "", 99), ln["line_key"]))
    return lines, settings


def arm_ref(arm: str, line: Mapping[str, Any], heroes: Mapping[str, Mapping[str, Any]], out_dir: Path
            ) -> tuple[str, str] | None:
    """``(ref_wav, ref_text)`` of an arm on a line; None for the passthrough (``Actor_multimood`` on neutral)."""
    if arm == "M7_calm":
        hero = heroes[line["hero"]]
        return hero["calm_ru_wav"], read_text(Path(hero["calm_ru_txt"]))
    mood = "neutral" if arm == "Actor_calm" else line["mood"]
    if arm == "Actor_multimood" and mood == "neutral":
        return None
    ref = out_dir / "refs" / f"{line['actor']}_{mood}.wav"
    return str(ref), read_text(ref.with_suffix(".txt"))


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def trim_for(arm: str, line: Mapping[str, Any], trim: Mapping[str, Any]) -> dict[str, Any]:
    """The production trim; whispered ``Actor_multimood`` takes keep soft edges and skip -35 dBFS pause cutting."""
    if arm == "Actor_multimood" and line["mood"] == "whisper":
        return {**trim, "edge_dbfs": WHISPER_EDGE_DBFS, "pauses_enabled": False}
    return dict(trim)


def synth_items(lines: Sequence[Mapping[str, Any]], heroes: Mapping[str, Mapping[str, Any]], out_dir: Path
                ) -> list[dict[str, Any]]:
    items = []
    for line in lines:
        for arm in ARMS:
            ref = arm_ref(arm, line, heroes, out_dir)
            if ref is None:
                continue
            key = f"{line['line_key']}__{arm}"
            items.append({"key": key, "line_key": line["line_key"], "arm": arm, "seed": SEED, "take_seed": SEED,
                          "text": line["text"], "duration": line["duration"], "window_s": line["window_s"],
                          **({"listen": list(line["listen"])} if line.get("listen") else {}),
                          "ref_wav": ref[0], "ref_text": ref[1],
                          "out_wav": str(out_dir / "synth" / "raw" / f"{key}.wav")})
    return items


def stage_synth(out_dir: Path, scenes: Mapping[str, Mapping[str, Any]], heroes: Mapping[str, Mapping[str, Any]],
                scorer: Any, device: str = "cuda", force: bool = False,
                runner: Callable[[Path, Path, Path], None] = w0a.run_f5_worker) -> dict[str, Any]:
    """Stage 2: ``synth.json``. The lines prepared, the scorer closed, ONE worker run for every take not already
    made from the same reference, every take through the production post-chain (``w0a.postprocess``)."""
    path = out_dir / "synth.json"
    if path.is_file() and not force:
        log.info("synth: %s exists, kept", path)
        return load_json(path)
    lines, show_settings = prepare_lines(scenes, heroes)
    trim = w0a.load_trim()
    job = {**JOB_SETTINGS, "device": device, "trim": trim}
    for show, got in show_settings.items():
        differs = {k: (got.get(k), job[k]) for k in ("model", "nfe", "prefix", "slack_s") if got.get(k) != job[k]}
        if differs:
            log.warning("synth: %s production settings differ from the job: %s", show, differs)
    items = synth_items(lines, heroes, out_dir)
    results: dict[str, dict[str, Any]] = {}
    todo = []
    for item in items:
        wav = Path(item["out_wav"])
        take, tag = wav.with_suffix(".take.json"), wav.with_suffix(".ref_id")
        same = tag.is_file() and tag.read_text(encoding="utf-8").strip() == w0cf.ref_identity(item["ref_wav"])
        if not force and wav.is_file() and take.is_file() and same:
            results[item["key"]] = load_json(take)
        else:
            todo.append(item)
    if todo:
        scorer.close()  # the video memory goes to the F5 worker
        work = out_dir / "synth" / "job"
        work.mkdir(parents=True, exist_ok=True)
        (out_dir / "synth" / "raw").mkdir(parents=True, exist_ok=True)
        job_path, results_path = work / "job.json", work / "results.json"
        write_text_atomic(job_path, json.dumps({**job, "items": todo}, ensure_ascii=False, indent=1))
        log.info("synth: ESpeech on %d takes (one f5_worker run)", len(todo))
        started = time.monotonic()
        runner(job_path, results_path, work / "f5_worker.log")
        log.info("synth: worker done in %.0f s", time.monotonic() - started)
        made = {r["key"]: r for r in load_json(results_path)}
        results.update(made)
        for item in todo:
            result = made.get(item["key"]) or {}
            if not result.get("error") and Path(item["out_wav"]).is_file():
                save_json(Path(item["out_wav"]).with_suffix(".take.json"), result)
                write_text_atomic(Path(item["out_wav"]).with_suffix(".ref_id"), w0cf.ref_identity(item["ref_wav"]))
    by_line = {ln["line_key"]: ln for ln in lines}
    takes: dict[str, Any] = {}
    for item in items:
        line = by_line[item["line_key"]]
        result = results.get(item["key"]) or {"error": "no result from the F5 worker"}
        entry: dict[str, Any] = {k: item[k] for k in ("key", "line_key", "arm", "seed", "ref_wav", "ref_text")}
        entry.update(error=result.get("error"), worker_check=result.get("check"))
        raw = Path(item["out_wav"])
        if not entry["error"] and raw.is_file():
            final = out_dir / "synth" / "final" / f"{item['key']}.wav"
            arm_trim = trim_for(item["arm"], line, trim)
            w0a.postprocess(raw, final, arm_trim)
            raw_level, final_level = w0f.loudness(raw), w0f.loudness(final)
            entry.update(wav=str(final), edge_dbfs=arm_trim.get("edge_dbfs"), raw_level=raw_level,
                         final_level=final_level,
                         trim_removed_s=round(raw_level["seconds"] - final_level["seconds"], 3))
        elif not entry["error"]:
            entry["error"] = "no take"
        takes[item["key"]] = entry
    for line in lines:  # the neutral scene: Actor_multimood IS Actor_calm (same reference)
        if line["mood"] == "neutral":
            calm = takes.get(f"{line['line_key']}__Actor_calm") or {"error": "missing"}
            takes[f"{line['line_key']}__Actor_multimood"] = {**calm, "key": f"{line['line_key']}__Actor_multimood",
                                                             "arm": "Actor_multimood", "passthrough": "Actor_calm"}
    report = {"job": {k: v for k, v in job.items() if k != "trim"}, "trim": trim,
              "whisper_edge_dbfs": WHISPER_EDGE_DBFS, "show_settings": show_settings, "lines": lines,
              "takes": takes}
    save_json(path, report)
    return load_json(path)


# --- stage 3: scores and the report -----------------------------------------------------------------------------------
def stage_score(out_dir: Path, heroes: Mapping[str, Mapping[str, Any]], synth: Mapping[str, Any], scorer: Any,
                force: bool = False) -> dict[str, Any]:
    """Stage 3: ``score.json``: every take scored without another trim (``w0f.score_take``: CER, listened and
    all-marked stress, defects, overflow, arousal, GigaAM, voicing, level, pitch), ``cos_hero`` (to the hero's
    calm reference), ``cos_actor`` (to the actor's neutral reference) and deltas against ``M7_calm`` /
    ``Actor_calm`` of the same line."""
    path = out_dir / "score.json"
    if path.is_file() and not force:
        log.info("score: %s exists, kept", path)
        return load_json(path)

    def print_of(wav: str) -> np.ndarray:
        audio, rate = w0b.read_span(Path(wav), 0.0, 1e9)
        return scorer.voice_print(audio, rate)

    hero_prints = {h: print_of(info["calm_ru_wav"]) for h, info in heroes.items()}
    actor_prints = {a: print_of(str(out_dir / "refs" / f"{a}_neutral.wav")) for a in BUCKETS}
    out: dict[str, Any] = {}
    for line in synth["lines"]:
        item = {"text": line["text"], "listen": line.get("listen") or [], "window_s": line["window_s"]}
        character = {"f5": {"trim": {}}, "speaker_calm_centroid": {"vector": hero_prints[line["hero"]]}}
        arms: dict[str, Any] = {}
        for arm in ARMS:
            take = synth["takes"].get(f"{line['line_key']}__{arm}") or {"error": "missing"}
            if take.get("passthrough"):
                continue
            if take.get("error") or not Path(str(take.get("wav"))).is_file():
                arms[arm] = {"arm": arm, "error": take.get("error") or "no take"}
                continue
            entry = w0f.score_take(Path(take["wav"]), item, character, scorer,
                                   out_dir / "score_audio" / arm / f"{line['line_key']}.wav")
            voice_print = entry.pop("voice_print", None)
            emo = entry.get("emo") or {}
            entry.update(arm=arm, error=None, cos_hero=entry.get("cos_to_centroid"),
                         cos_actor=w0b.cosine(voice_print, actor_prints[line["actor"]]),
                         giga_angry=w0b.num(emo.get("angry")), giga_sad=w0b.num(emo.get("sad")),
                         trim_removed_s=take.get("trim_removed_s"), edge_dbfs=take.get("edge_dbfs"))
            arms[arm] = entry
        for arm, take in ((a, synth["takes"].get(f"{line['line_key']}__{a}") or {}) for a in ARMS):
            if take.get("passthrough") and arms.get(take["passthrough"]):
                arms[arm] = {**arms[take["passthrough"]], "arm": arm, "passthrough": take["passthrough"]}
        m7, calm = arms.get("M7_calm") or {}, arms.get("Actor_calm") or {}
        for entry in arms.values():
            if entry.get("error"):
                continue
            entry["delta_arousal_vs_m7"] = w0ci.diff(entry.get("arousal"), m7.get("arousal"))
            entry["delta_arousal_vs_actor_calm"] = w0ci.diff(entry.get("arousal"), calm.get("arousal"))
            entry["delta_voiced_vs_m7"] = w0ci.diff(entry.get("voiced_ratio"), m7.get("voiced_ratio"))
            entry["f0_shift_st_vs_m7"] = w0ci.semitones(entry.get("f0_median_hz"), m7.get("f0_median_hz"))
        out[line["line_key"]] = {k: line[k] for k in ("kind", "scene", "hero", "actor", "mood", "window_s")} | \
            {"arms": arms}
    save_json(path, {"lines": out})
    return load_json(path)


def arm_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    made = [r for r in rows if r and not r.get("error")]

    def mean(key: str) -> float | None:
        return w0b.mean(r.get(key) for r in made)

    return {"lines": len(rows), "made": len(made), "cer": mean("cer"), "cos_hero": mean("cos_hero"),
            "cos_actor": mean("cos_actor"), "arousal": mean("arousal"), "giga_angry": mean("giga_angry"),
            "giga_sad": mean("giga_sad"), "voiced": mean("voiced_ratio"), "lufs": mean("lufs"),
            "d_arousal_vs_m7": mean("delta_arousal_vs_m7"), "d_arousal_vs_calm": mean("delta_arousal_vs_actor_calm"),
            "d_voiced_vs_m7": mean("delta_voiced_vs_m7"),
            "stress_error_lines": sum(int(r.get("stress_errors") or 0) > 0 for r in made),
            "defect_lines": sum(bool(r.get("defects")) for r in made),
            "overflow_lines": sum(bool(r.get("overflows")) for r in made)}


def summarize(score: Mapping[str, Any]) -> dict[str, Any]:
    lines = score["lines"]
    scenes = [v for v in lines.values() if v["kind"] == "scene"]
    homographs = [v for v in lines.values() if v["kind"] == "homograph"]
    moods = sorted({v["mood"] for v in scenes}, key=lambda m: w0d.EMOTIONS.index(m))
    return {"overall": {a: arm_stats([v["arms"].get(a) or {"error": "missing"} for v in scenes]) for a in ARMS},
            "by_mood": {m: {a: arm_stats([v["arms"].get(a) or {"error": "missing"} for v in scenes
                                          if v["mood"] == m]) for a in ARMS} for m in moods},
            "homograph": {a: arm_stats([v["arms"].get(a) or {"error": "missing"} for v in homographs]) for a in ARMS}}


def build_report(donors: Mapping[str, Any], synth: Mapping[str, Any], score: Mapping[str, Any],
                 pack: Mapping[str, Any] | None) -> dict[str, Any]:
    lines = {lk: {**{k: v for k, v in s.items() if k != "arms"},
                  "arms": {a: ({k: e.get(k) for k in REPORT_KEYS if k in e} if not e.get("error")
                               else {"error": e.get("error")}) for a, e in s["arms"].items()}}
             for lk, s in score["lines"].items()}
    bank = {k: {f: p.get(f) for f in ("actor", "mood", "label", "audio_path", "text", "duration", "cer", "arousal",
                                      "giga_angry", "giga_sad", "voiced_ratio", "cos_to_actor_neutral", "rule")}
            | {"ref_lufs": (p.get("ref") or {}).get("lufs"), "ref_peak": (p.get("ref") or {}).get("peak")}
            for k, p in (donors.get("picks") or {}).items()}
    return {"schema": "m8_w0l_report/1", "question": "real multi-mood actor refs vs M7_calm vs the actor's calm",
            "arms": ARM_DESCRIPTIONS, "job": synth.get("job"), "whisper_edge_dbfs": synth.get("whisper_edge_dbfs"),
            "bank": bank, "summary": summarize(score), "lines": lines,
            "pack": None if pack is None else {k: pack.get(k) for k in ("pack_dir", "groups", "skipped", "seed",
                                                                         "duplicates_ok", "leaks", "viewer",
                                                                         "mix")}}


def _f(value: Any, digits: int = 3) -> str:
    return w0a._fmt(value, digits)


def _stats_row(arm: str, s: Mapping[str, Any]) -> list[str]:
    return [arm, f"{s['made']}/{s['lines']}", _f(s["cer"]), _f(s["cos_hero"], 2), _f(s["cos_actor"], 2),
            _f(s["arousal"]), _f(s["d_arousal_vs_m7"]), _f(s["d_arousal_vs_calm"]), _f(s["giga_angry"], 2),
            _f(s["giga_sad"], 2), _f(s["voiced"], 2), _f(s["lufs"], 1), str(s["stress_error_lines"]),
            str(s["defect_lines"]), str(s["overflow_lines"])]


STATS_HEAD = ["arm", "made", "CER", "cos hero", "cos actor", "arousal", "Δar vs M7", "Δar vs calm", "Giga angry",
              "Giga sad", "voiced", "LUFS", "stress✗ lines", "defect lines", "overflow lines"]


def render_markdown(report: Mapping[str, Any]) -> str:
    out = ["# Milestone 8 Wave 0L: a real multi-mood Russian actor vs M7_calm", "",
           "Arms: " + "; ".join(f"`{a}`: {d}" for a, d in report["arms"].items()) + ".", "",
           f"ESpeech job: `{json.dumps(report.get('job'), ensure_ascii=False)}`; whispered `Actor_multimood` takes "
           f"trimmed at {report.get('whisper_edge_dbfs')} dBFS edges, everything else at the production trim.", "",
           "## 1. Donor bank (11 picks)", ""]
    out += w0b._table(["bucket", "label", "file", "s", "CER", "arousal", "Giga angry", "Giga sad", "voiced",
                       "cos→neutral", "ref LUFS", "rule"],
                      [[k, str(b.get("label")), str(b.get("audio_path")), _f(b.get("duration"), 2), _f(b.get("cer")),
                        _f(b.get("arousal")), _f(b.get("giga_angry"), 2), _f(b.get("giga_sad"), 2),
                        _f(b.get("voiced_ratio"), 2), _f(b.get("cos_to_actor_neutral"), 2), _f(b.get("ref_lufs"), 1),
                        str(b.get("rule"))] for k, b in report["bank"].items()])
    summary = report["summary"]
    out += ["## 2. Overall (10 scenes)", ""] + w0b._table(STATS_HEAD, [_stats_row(a, s) for a, s in
                                                                       summary["overall"].items()])
    out += ["Homograph line (4 heroes): lines with a stress error per arm: " + ", ".join(
        f"`{a}` {s['stress_error_lines']}/{s['made']}" for a, s in summary["homograph"].items()) + ".", ""]
    out += w0b._table(STATS_HEAD, [_stats_row(a, s) for a, s in summary["homograph"].items()])
    out += ["## 3. Per emotion", ""]
    for mood, arms in summary["by_mood"].items():
        out += [f"### {mood}", ""] + w0b._table(STATS_HEAD, [_stats_row(a, s) for a, s in arms.items()])
    out += ["## 4. Per line", ""]
    head = ["arm", "s / window", "over", "CER", "missing", "stress✗", "defects", "arousal (Δ M7)", "Giga a/s",
            "voiced (Δ M7)", "LUFS", "F0 Hz", "cos hero", "cos actor", "trim cut s"]
    for lk, line in report["lines"].items():
        out += [f"### {lk} ({line['mood']}, actor {line['actor']})", ""]
        body = []
        for arm in ARMS:
            e = line["arms"].get(arm)
            if e is None:
                continue
            if e.get("error"):
                body.append([arm, e["error"], *["-"] * (len(head) - 2)])
                continue
            body.append([arm + (" (= calm)" if e.get("passthrough") else ""),
                         f"{_f(e.get('seconds'), 2)} / {_f(e.get('window_s'), 2)}", _f(e.get("overflows")),
                         _f(e.get("cer")), ", ".join(e.get("missing_words") or []) or "-",
                         str(e.get("stress_errors", "-")), ", ".join(e.get("defects") or []) or "-",
                         f"{_f(e.get('arousal'))} ({_f(e.get('delta_arousal_vs_m7'))})",
                         f"{_f(e.get('giga_angry'), 2)}/{_f(e.get('giga_sad'), 2)}",
                         f"{_f(e.get('voiced_ratio'), 2)} ({_f(e.get('delta_voiced_vs_m7'), 2)})",
                         _f(e.get("lufs"), 1), _f(e.get("f0_median_hz"), 0), _f(e.get("cos_hero"), 2),
                         _f(e.get("cos_actor"), 2), _f(e.get("trim_removed_s"), 2)])
        out += w0b._table(head, body)
    pack = report.get("pack")
    out += ["## Blind pack", ""]
    if not pack:
        out += ["Not built yet.", ""]
    else:
        out += [f"`{pack['pack_dir']}`: {len(pack['groups'])} groups (seed {pack['seed']}), duplicates ok: "
                f"{pack.get('duplicates_ok')}, leaks: {len(pack.get('leaks') or [])}. Mix: {pack.get('mix')}.", "",
                f"Viewer: `{pack.get('viewer')}`", ""]
        out += w0b._table(["group", "scene", "mood", "arms"],
                          [[g, v["scene"], v["mood"], ", ".join(v["arms"])] for g, v in pack["groups"].items()])
        if pack.get("skipped"):
            out += ["Skipped: " + ", ".join(f"{k} ({v})" for k, v in pack["skipped"].items()), ""]
    return "\n".join(out) + "\n"


def write_report(out_dir: Path, donors: Mapping[str, Any], synth: Mapping[str, Any], score: Mapping[str, Any],
                 pack: Mapping[str, Any] | None) -> dict[str, Any]:
    report = build_report(donors, synth, score, pack)
    save_json(out_dir / "report_0l.json", report)
    write_text_atomic(out_dir / "report_0l.md", render_markdown(report))
    return load_json(out_dir / "report_0l.json")


# --- stage 4: blind pack ----------------------------------------------------------------------------------------------
def pack_window(start_s: float, end_s: float, audio_s: float | None) -> tuple[float, float]:
    """12 s centred on the line (``[max(0, mid - 6), mid + 6]``), cut at the end of the episode audio."""
    mid = (start_s + end_s) / 2
    first, last = max(0.0, mid - HALF_WINDOW_S), mid + HALF_WINDOW_S
    return round(first, 3), round(last if audio_s is None else min(audio_s, last), 3)


def readme_text(groups: int) -> str:
    return w0d.readme_text(groups).replace(w0d.PACK_TITLE, PACK_TITLE, 1)


def stage_pack(out_dir: Path, scenes: Mapping[str, Mapping[str, Any]], heroes: Mapping[str, Mapping[str, Any]],
               synth: Mapping[str, Any], score: Mapping[str, Any], seed: int = 42, force: bool = False,
               finisher: Callable[..., Any] | None = None,
               video_cutter: Callable[[Path, float, float, Path], None] = w0d.cut_video) -> dict[str, Any]:
    """Stage 4: ``blind_pack/`` as 0D / 0F build theirs: the raw episode span as the bed, ``orig.wav`` at -16 LUFS,
    every arm's line at -18 LUFS (0F mixed its whispers at the same -18 LUFS) over the bed ducked 12 dB, the scene
    mix at -16 LUFS, a muted 480p ``scene.mp4`` cut from ``source.json`` ``media``; leaks and duplicates checked.
    An existing pack is renamed to a backup, never deleted."""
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
    public: set[str] = set()
    order = w0d.mixed_order([{**s, "emotion": s["mood"]} for s in scenes.values()], seed)
    for scene in order:
        sid = scene["id"]
        line = score["lines"][sid]
        voices: dict[str, Path] = {}
        for arm in ARMS:
            take = synth["takes"].get(f"{sid}__{arm}") or {}
            if take.get("passthrough") or take.get("error") or (line["arms"].get(arm) or {}).get("error"):
                continue
            if take.get("wav") and Path(take["wav"]).is_file():
                voices[arm] = Path(take["wav"])
        if len(voices) < 2:
            skipped[sid] = f"only {len(voices)} usable variant(s)"
            continue
        hero = heroes[scene["hero"]]
        episode = SHOWS[scene["show"]].path
        win_start, win_end = pack_window(scene["start_s"], scene["end_s"], w0d.audio_seconds(episode / "audio.wav"))
        onset = scene["start_s"] - win_start
        folder = src_dir / sid
        bed, bed_rate = w0b.read_span(episode / "audio.wav", win_start, win_end)
        bed = w0b.resample(bed, bed_rate, w0d.PACK_RATE)
        original = folder / "orig.wav"
        w0b.write_wav(original, w0b.to_loudness(bed, w0d.PACK_RATE, w0d.ORIG_LUFS, finisher), w0d.PACK_RATE,
                      "PCM_16")
        variants = []
        for arm, wav in voices.items():
            voice, rate = w0b.read_span(wav, 0.0, 1e9)
            voice = w0b.to_loudness(w0b.resample(voice, rate, w0d.PACK_RATE), w0d.PACK_RATE, w0d.VOICE_LUFS, finisher)
            mixed, _ = w0b.scene_mix(bed, voice, onset, w0d.PACK_RATE)
            mix = folder / f"{arm}.wav"
            w0b.write_wav(mix, w0b.to_loudness(mixed, w0d.PACK_RATE, w0d.SCENE_LUFS, finisher), w0d.PACK_RATE,
                          "PCM_16")
            entry = line["arms"].get(arm) or {}
            info = {k: entry.get(k) for k in REPORT_KEYS if k in entry and k != "heard"}
            variants.append(ManifestVariant(name=arm, file=mix, description=ARM_DESCRIPTIONS[arm],
                                            facets={"arm": arm}, info=w0b.finite(info)))
        video = folder / "scene.mp4"
        media = Path(str(load_json(episode / "source.json").get("media") or ""))
        if (force or not video.is_file()) and media.is_file():
            video_cutter(media, win_start, win_end - win_start, video)
        title = f"{hero['show_title']} · {hero['name']} · {w0d.EMOTION_LABELS_RU[scene['mood']]}"
        text = f"EN: {scene['text_en']}\nRU: {scene['text_ru']}"
        public.update({scene["text_en"], scene["text_ru"], hero["name"], hero["show_title"], title, text})
        group_id = f"g{len(groups) + 1:02d}"
        groups.append(ManifestGroup(id=group_id, variants=variants, title=title, text=text,
                                    references=[("Оригинал (английский)", original)],
                                    video=video if video.is_file() else None,
                                    facets={"show": scene["show"], "emotion": scene["mood"], "character": hero["name"]},
                                    sync=True))
        group_map[group_id] = {"scene": sid, "mood": scene["mood"], "show": scene["show"], "hero": scene["hero"],
                               "actor": scene["actor"], "arms": list(voices), "window": [win_start, win_end],
                               "onset_s": round(onset, 3), "video": video.is_file()}
    if not groups:
        raise RuntimeError("no scene has two usable variants: nothing to listen to")
    write_pack_manifest(pack_dir, PACK_TITLE, groups, description=PACK_DESCRIPTION, mode="comparison",
                        tags=list(PACK_TAGS), seed=seed, copy_files=True, allow_duplicates=False)
    write_text_atomic(pack_dir / "README.txt", readme_text(len(groups)))
    leaks = w0k.find_extra_leaks(pack_dir, public, EXTRA_LEAK_WORDS)
    if leaks:
        raise RuntimeError("the blind pack leaks variant names: " + "; ".join(leaks[:10]))
    duplicates = check_duplicates(pack_dir, decode_audio=True)
    if not duplicates["ok"]:
        raise RuntimeError(f"the blind pack has duplicate variants: {json.dumps(duplicates, ensure_ascii=False)}")
    rel = pack_dir.relative_to(REPO_ROOT) if pack_dir.is_relative_to(REPO_ROOT) else pack_dir
    report = {"pack_dir": str(pack_dir), "seed": seed, "groups": group_map, "skipped": skipped,
              "duplicates_ok": True, "leaks": [],
              "mix": {"voice_lufs": w0d.VOICE_LUFS, "duck_db": w0b.DUCK_DB, "scene_lufs": w0d.SCENE_LUFS,
                      "orig_lufs": w0d.ORIG_LUFS, "whisper_voice_lufs": w0d.VOICE_LUFS,
                      "note": "whispers at the same -18 LUFS as every arm, as 0F mixed its 0F-1 whispers"},
              "viewer": f"subs_env/bin/python -m ui.blind_listen {rel}"}
    save_json(path, report)
    return load_json(path)


# --- dry run, run, CLI ------------------------------------------------------------------------------------------------
def input_dirs() -> list[Path]:
    dirs: list[Path] = [
        *[s.path.resolve() for s in SHOWS.values()],
        LOCAL_DONORS_DIR.resolve(),
        (REPO_ROOT / "models").resolve(),
        (REPO_ROOT / "output" / "tts_cache").resolve(),
    ]
    try:
        _, heroes = load_heroes()
        for hero in heroes.values():
            dirs.append(Path(hero["calm_ru_wav"]).resolve().parent)
    except Exception:  # noqa: BLE001 - best-effort hero ref guard when media drive is absent
        pass
    seen: set[Path] = set()
    return [d for d in dirs if not (d in seen or seen.add(d))]


def cached_metadata() -> Path | None:
    try:
        from huggingface_hub import try_to_load_from_cache

        found = try_to_load_from_cache(DATASET_REPO, "metadata.csv", repo_type="dataset")
        return Path(found) if isinstance(found, str) else None
    except Exception:  # noqa: BLE001 - only a note in the dry run
        return None


def dry_run(out_dir: Path) -> list[str]:
    """What a run would do, from the files only (no model, no download, nothing written); problems start with
    ``MISSING``."""
    lines = [f"out dir: {out_dir} ({'exists' if out_dir.exists() else 'will be created'})"]

    def check(name: str, path: Path, missing: str = "MISSING") -> None:
        lines.append(f"{'ok' if path.exists() else missing}: {name} ({path})")

    check("f5_env", REPO_ROOT / "f5_env" / "bin" / "python")
    try:
        import huggingface_hub  # noqa: F401

        lines.append("ok: huggingface_hub importable")
    except ImportError:
        lines.append("MISSING: huggingface_hub in subs_env")
    try:
        from utils.ffmpeg import ffmpeg_exe

        lines.append(f"ok: ffmpeg ({ffmpeg_exe()})")
    except Exception as exc:  # noqa: BLE001
        lines.append(f"MISSING: ffmpeg ({exc})")
    for key, show in SHOWS.items():
        for name in ("dub.ru.f5.json", "audio.wav", "source.json", "voiceover.f5.config.json"):
            check(f"{key} {name}", show.path / name)
        if (show.path / "source.json").is_file():
            check(f"{key} source video", Path(str(load_json(show.path / "source.json").get("media") or "")))
    try:
        scenes, heroes = load_heroes()
    except (SystemExit, OSError, KeyError, ValueError) as exc:
        return [*lines, f"MISSING: {exc}"]
    for sid, s in scenes.items():
        hero = heroes[s["hero"]]
        lines.append(f"ok: {sid}: cue {s['cue']} {s['start_s']:.2f}-{s['end_s']:.2f} s (window {s['window_s']} s), "
                     f"{hero['name']} -> actor {s['actor']} {s['mood']}: {s['text_ru']}")
    for hid, hero in heroes.items():
        check(f"hero {hid} ({hero['name']}) calm_ru_wav", Path(hero["calm_ru_wav"]))
        check(f"hero {hid} calm_ru_txt", Path(hero["calm_ru_txt"]))
    missing_buckets = needed_buckets() - {(a, m) for a, ms in BUCKETS.items() for m in ms}
    lines.append(f"{'MISSING' if missing_buckets else 'ok'}: every arm reference has a bucket "
                 f"({sorted(missing_buckets) or 'all 11 covered'})")
    meta = cached_metadata()
    if meta is None:
        lines.append(f"note: {DATASET_REPO} metadata.csv not cached (downloaded in the donors stage)")
    else:
        rows = read_metadata(meta)
        for actor, moods in BUCKETS.items():
            for mood in moods:
                cands, bounds = bucket_candidates(rows, actor, mood)
                extra = f", {sum(WHISPER_FIRST in str(c['audio_path']) for c in cands)} {WHISPER_FIRST}" \
                    if mood == "whisper" else ""
                lines.append(f"{'ok' if cands else 'MISSING'}: bucket {actor}_{mood}: {len(cands)} candidates "
                             f"({bounds}{extra})")
    takes = len(SCENES) * len(ARMS) - sum(s.mood == "neutral" for s in SCENES) + len(HOMOGRAPHS) * len(ARMS)
    lines.append(f"plan: donors (11 buckets x <= {CANDIDATES_PER_BUCKET} Dialogs clips); ESpeech {takes} takes "
                 f"(one f5_worker run, seed {SEED}, prod_retry attempts={JOB_SETTINGS['attempts']} "
                 f"rescue={JOB_SETTINGS['rescue']}); scoring {takes} takes; blind pack of {len(SCENES)} "
                 f"groups (9 x 3 variants, neutral x 2)")
    for name in ("donors.json", "synth.json", "score.json", "report_0l.json", "pack.json"):
        lines.append(f"stage file {name}: {'exists (kept unless --force)' if (out_dir / name).is_file() else 'to do'}")
    return lines


def run(out_dir: Path, *, scorer: Any, device: str = "cuda", seed: int = 42, stop_after: str | None = None,
        force: bool = False) -> dict[str, Any]:
    """Every stage in order (each kept when its file is there). Returns the stage results reached."""
    scenes, heroes = load_heroes()
    out_dir.mkdir(parents=True, exist_ok=True)
    done: dict[str, Any] = {}
    try:
        done["donors"] = stage_donors(out_dir, scorer, force)
        if stop_after == "donors":
            return done
        done["synth"] = stage_synth(out_dir, scenes, heroes, scorer, device, force)
        if stop_after == "synth":
            return done
        done["score"] = stage_score(out_dir, heroes, done["synth"], scorer, force)
    finally:
        scorer.close()
    old_pack = load_json(out_dir / "pack.json") if (out_dir / "pack.json").is_file() and not force else None
    done["report"] = write_report(out_dir, done["donors"], done["synth"], done["score"], old_pack)
    if stop_after == "score":
        return done
    done["pack"] = stage_pack(out_dir, scenes, heroes, done["synth"], done["score"], seed, force)
    done["report"] = write_report(out_dir, done["donors"], done["synth"], done["score"], done["pack"])
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42, help="order of the scenes and letters of the blind pack")
    parser.add_argument("--stop-after", choices=STAGES, help="stop after this stage")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs and print the plan, write nothing")
    parser.add_argument("--force", action="store_true", help="redo the stages whose results exist")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out_dir = args.out_dir.expanduser().resolve()
    repo_root = REPO_ROOT.resolve()
    if out_dir == repo_root or out_dir in repo_root.parents:
        parser.error(f"--out-dir ({out_dir}) must not be the repository root or its parent")
    clash = [d for d in input_dirs() if overlaps(out_dir, d)]
    if clash:
        parser.error(f"--out-dir ({out_dir}) overlaps input folder(s): {', '.join(map(str, clash))}")
    if args.dry_run:
        lines = dry_run(out_dir)
        print("\n".join(lines))
        return 1 if any(line.startswith("MISSING") for line in lines) else 0
    done = run(out_dir, scorer=w0ci.Scorer0C(args.device), device=args.device, seed=args.seed,
               stop_after=args.stop_after, force=args.force)
    if "report" in done:
        log.info("report: %s", out_dir / "report_0l.md")
    if "pack" in done:
        log.info("blind pack: %s", done["pack"].get("viewer"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
