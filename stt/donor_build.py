"""Build and screen the native ESpeech donor library (``models/espeech_donors``, read by ``stt.donor_cast``).

Input: a JSON list of candidate clips ``{"id", "gender", "wav", "text", "source", "license", "name"?}``
(Russian speech, a clean 5-12 s sentence each). For every candidate the builder

1. refuses people of the benchmark seasons (``BENCHMARK_IDENTITY_DENYLIST``): a donor must never be the real
   voice of somebody the dubbing is judged on;
2. normalizes the clip as ESpeech wants it (24 kHz mono, edges and long pauses trimmed, level set, 1 s of
   silence at the end; ``normalize_donor_clip``);
3. measures the voice: ``resnet293-ft`` voice print, median pitch, estimated age, speaking manner;
4. screens it (``screen_candidate``): ESpeech says 20 control phrases in the donor's voice in a single take
   each (no retries, no rescue: the donor's own reliability), GigaAM hears every take; a donor passes with no
   failed take, no lost word, a mean character error of 5% or less and at most 10% of takes with an acoustic
   flag;
5. keeps up to ``--per-gender`` passing donors per gender that sound as different from one another as possible
   (``select_diverse_donors``), the cleanest pitch-typical one as the gender's default fallback;

and writes ``<id>.wav`` + ``<id>.txt``, ``donors_manifest.json`` and ``screening_report.json``.

Publishing is all or nothing: the library is staged in a temporary folder beside ``--out-dir`` and validated
(``DonorLibrary.load``) before anything is installed. Nothing is published when the selection misses a gender
or a gender's default fallback (only ``screening_report.json`` is written, into ``--work-dir``), or when an
existing library would lose a donor or have a donor's clip / transcript changed (season ``standins.json`` files
name donors by id) unless ``--allow-replace`` is given.

    subs_env/bin/python -m stt.donor_build --candidates-json output/exp_m7_w1/candidates.json \\
        --work-dir output/exp_m7_w1/screen_cache [--out-dir models/espeech_donors] [--per-gender 8]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from stt.donor_cast import (
    DEFAULT_DONORS_DIR,
    EMBEDDING_MODEL,
    GENDERS,
    MANIFEST_NAME,
    SCHEMA,
    DonorLibrary,
    _unit,
    embedding_weights_path,
    estimate_f0_hz,
    sha256_file,
)
from utils.atomic_io import write_text_atomic

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DONOR_RATE = 24_000
TRAIL_SILENCE_S = 1.0
TRIM_TOP_DB = 40.0
MAX_PAUSE_S = 0.5  # inner pauses longer than this are cut down to KEEP_PAUSE_S
KEEP_PAUSE_S = 0.3
TARGET_RMS_DBFS = -20.0
PEAK_DBFS = -3.0
REPORT_NAME = "screening_report.json"

CONTROL_PHRASES: tuple[str, ...] = (
    # short conversational lines and interjections
    "Давай, быстрее!",
    "Нет, подожди секунду.",
    "Вот это да!",
    "Ну всё, хватит уже.",
    # rapid natural TV dialogue
    "Я вообще не понимаю, зачем мы это делаем прямо сейчас.",
    "Слушай, у нас осталась буквально одна минута.",
    "Честно говоря, я думал, что они проголосуют против меня.",
    # homographs and stress-sensitive words (user stress marks, as the dubbing script writes them)
    "Закр+ой зам+ок, пок+а он не вернулся в з+амок.",
    "Я ст+ою на берегу, и это ст+оит того.",
    "Это была настоящая м+ука, а не мук+а для блинов.",
    # numbers and times, spelled as the normalizer writes them
    "У нас тридцать пять минут до заката.",
    "В две тысячи двадцать четвёртом году всё изменилось.",
    "Осталось семь человек и всего три дня.",
    # questions and exclamations
    "Ты серьёзно думаешь, что сможешь выиграть?",
    "Кто из вас нашёл идола неприкосновенности?",
    "Невероятно, мы победили!",
    # long flowing sentences
    "Когда солнце садится над островом, становится понятно, кто готов бороться до конца, а кто уже сдался.",
    "Мне кажется, что союз, который мы построили в самом начале, наконец начинает приносить свои плоды.",
    # sibilants and consonant clusters
    "Шесть шустрых шакалов шли через широкое шоссе.",
    "Вождь племени взглянул на всех участников и встал.",
)

BENCHMARK_IDENTITY_DENYLIST: frozenset[str] = frozenset({
    "colby donaldson", "jerri manthey", "jeff probst", "bryant gumbel", "rudy boesch", "rudy",
    "sandra diaz-twine", "boston rob", "rob mariano", "parvati shallow", "russell hantz", "cirie fields",
    "stephenie lagrossa", "stephenie lagrossa kendrick", "coach wade", "benjamin wade", "ozzy lusth",
    "aubry bracco", "chrissy hofbeck", "christian hubicki", "mike white", "angelina keeley", "charlie davis",
    "q burdette", "genevieve mushaluk", "dee valladares", "emily flippen", "rick devens", "jonathan young",
    "kamilla karthigesu", "joe hunter", "savannah louie", "rizo velovic", "phil keoghan",
})

DEFAULT_THRESHOLDS: dict[str, float] = {"max_word_loss_rate": 0.0, "max_mean_cer": 0.05, "max_flagged_rate": 0.10}

# fields the builder measures itself: a candidate list must not pre-fill them (e.g. a fake "passed")
MEASURED_FIELDS: tuple[str, ...] = ("passed", "quality", "default_fallback", "embedding", "f0_hz", "age", "manner")
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


# --------------------------------------------------------------------------------------------------------------
# denylist


_CAMEL = re.compile(r"(?<=[a-zа-яё0-9])(?=[A-ZА-ЯЁ])|(?<=[A-ZА-ЯЁ])(?=[A-ZА-ЯЁ][a-zа-яё])")
_NON_ALNUM = re.compile(r"[^0-9a-zа-яё]+")


def normalize_name(name: Any, *, split_camel: bool = True) -> str:
    """Words of a name, id or source in lower case: camelCase split ("JeffProbst" -> "jeff probst") unless
    ``split_camel`` is False, every non-alphanumeric character (``-``, ``_``, ``.``, ...) a space, spaces
    collapsed."""
    text = str(name or "")
    if split_camel:
        text = _CAMEL.sub(" ", text)
    return " ".join(_NON_ALNUM.sub(" ", text.casefold()).split())


_DENY_ORDER: tuple[tuple[str, str], ...] = tuple(
    (normalize_name(entry, split_camel=False), entry)
    for entry in sorted(BENCHMARK_IDENTITY_DENYLIST, key=lambda e: (-len(e), e)))


def denied_identity(candidate: Mapping[str, Any]) -> str | None:
    """The benchmark person a candidate is (by its ``name``, ``speaker``, ``person``, ``id`` or ``source``), else
    None.

    Both sides are normalized the same way (``normalize_name``) and an entry matches as a whole-word sequence
    ("Rob Mariano Jr" is denied, "Robert" is not); entries are tried longest first, so the answer is stable.
    A value is tried with and without the camelCase split ("JeffProbst" and "LaGrossa" both match)."""
    for field in ("name", "speaker", "person", "id", "source"):
        value = candidate.get(field)
        variants = {normalize_name(value), normalize_name(value, split_camel=False)} - {""}
        for normalized, entry in _DENY_ORDER:
            if normalized and any(f" {normalized} " in f" {text} " for text in variants):
                return entry
    return None


# --------------------------------------------------------------------------------------------------------------
# clip normalization


def _read_mono(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32), int(rate)


def _shorten_pauses(audio: np.ndarray, rate: int) -> np.ndarray:
    import librosa

    intervals = librosa.effects.split(audio, top_db=TRIM_TOP_DB)
    if len(intervals) <= 1:
        return audio
    keep = int(KEEP_PAUSE_S * rate)
    parts: list[np.ndarray] = []
    for i, (start, end) in enumerate(intervals):
        if i:
            gap_start = int(intervals[i - 1][1])
            gap = int(start) - gap_start
            parts.append(audio[gap_start:int(start)] if gap <= int(MAX_PAUSE_S * rate)
                         else np.zeros(keep, dtype=np.float32))
        parts.append(audio[int(start):int(end)])
    return np.concatenate(parts).astype(np.float32)


def normalize_donor_clip(src_wav: Path, dst_wav: Path, text: str, *, min_s: float = 0.5,
                         max_s: float = 12.0) -> float:
    """Write ``src_wav`` as an ESpeech reference at ``dst_wav`` (+ transcript ``.txt``); returns speech seconds.

    24 kHz mono, edges trimmed (``top_db=40``) and inner pauses over 0.5 s cut to 0.3 s, gain to an RMS of
    about -20 dBFS but never a peak above -3 dBFS, 50/100 ms fades and 1 s of trailing silence, 16-bit PCM.
    ``ValueError`` when the trimmed speech is shorter than ``min_s`` or longer than ``max_s``."""
    import librosa
    import soundfile as sf
    import soxr

    from stt.ru_samples import finish

    text = " ".join(str(text or "").split())
    if not text:
        raise ValueError(f"{src_wav}: empty transcript")
    audio, rate = _read_mono(Path(src_wav))
    if not np.isfinite(audio).all():
        raise ValueError(f"{src_wav}: audio has non-finite samples")
    if rate != DONOR_RATE:
        audio = soxr.resample(audio, rate, DONOR_RATE).astype(np.float32)
    trimmed, _ = librosa.effects.trim(audio, top_db=TRIM_TOP_DB)
    if trimmed.size < max(int(min_s * DONOR_RATE), 1):
        raise ValueError(f"{src_wav}: less than {min_s:g} s of speech")
    speech = _shorten_pauses(trimmed, DONOR_RATE)
    if speech.size < int(min_s * DONOR_RATE):
        raise ValueError(f"{src_wav}: less than {min_s:g} s of speech")
    if speech.size > int(max_s * DONOR_RATE):
        raise ValueError(f"{src_wav}: {speech.size / DONOR_RATE:.1f} s of speech, more than {max_s:g} s")
    rms = float(np.sqrt(np.mean(np.square(speech, dtype=np.float64))))
    peak = float(np.abs(speech).max())
    if rms <= 1e-6 or peak <= 1e-6:
        raise ValueError(f"{src_wav}: silent clip")
    gain = min(10 ** (TARGET_RMS_DBFS / 20) / rms, 10 ** (PEAK_DBFS / 20) / peak)
    speech = np.clip(speech * gain, -1.0, 1.0).astype(np.float32)
    out = finish(speech, DONOR_RATE)
    dst_wav = Path(dst_wav)
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav), out, DONOR_RATE, subtype="PCM_16")
    write_text_atomic(dst_wav.with_suffix(".txt"), text + "\n")
    return round(speech.size / DONOR_RATE, 3)


# --------------------------------------------------------------------------------------------------------------
# screening


def _make_engine(config: dict[str, Any]) -> Any:
    from voiceover.engine_f5 import F5Engine

    return F5Engine(config)


def _make_recognizer(device: str) -> Any:
    from voiceover.speech_check import Recognizer

    return Recognizer(device)


def screen_config(ref_wav: Path, f5_config: Mapping[str, Any] | None = None, device: str = "cuda") -> dict[str, Any]:
    """F5 settings of a screening run: the donor as the voice, one take per phrase, no retry, no rescue."""
    return {"name": "f5", "nfe": 32, "target_syl_per_sec": 5.0, "sample_rate": DONOR_RATE, "device": device,
            **dict(f5_config or {}),
            "voice": str(ref_wav), "verify": {"enabled": False, "attempts": 1}, "audio_check": "report",
            "rescue": False, "listen_stress": False, "retry_lost_words": False}


def _score_screen_results(
    items: Sequence[dict[str, Any]],
    phrases: Sequence[str],
    by_cue: Mapping[str, Any],
    recognizer: Any,
    limits: Mapping[str, float],
) -> dict[str, Any]:
    """Score synthesized screening takes for one donor with GigaAM and acoustic quality checks."""
    import soundfile as sf

    from voiceover.audio_quality import check_audio_quality
    from voiceover.speech_check import char_error_rate, missing_words, plain_words

    lines: list[dict[str, Any]] = []
    for item, phrase in zip(items, phrases):
        cue = item["cue_id"]
        result = by_cue.get(cue)
        row: dict[str, Any] = {"cue_id": cue, "text": phrase}
        if result is None or result.error or not result.path or not Path(result.path).is_file():
            row["error"] = (result.error if result is not None and result.error else "no audio")
            lines.append(row)
            continue
        try:
            audio, rate = sf.read(str(result.path), dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            heard, _words = recognizer(audio, int(rate))
        except Exception as error:  # noqa: BLE001 - one broken take fails the donor, not the run
            row["error"] = f"{type(error).__name__}: {error}"
            lines.append(row)
            continue
        said_words, heard_words = plain_words(phrase), plain_words(heard)
        lost = missing_words(said_words, heard_words)
        cer = char_error_rate(" ".join(said_words), " ".join(heard_words))
        quality = check_audio_quality(np.asarray(audio, dtype=np.float32), int(rate))
        row.update(heard=heard, missing_words=lost, cer=round(float(cer), 4), audio_flags=list(quality.flags),
                   flagged=not quality.ok)
        lines.append(row)
    tested = len(lines)
    errors = sum(1 for r in lines if r.get("error"))
    heard_rows = [r for r in lines if not r.get("error")]
    loss_lines = sum(1 for r in heard_rows if r["missing_words"] > 0)
    flagged = sum(1 for r in heard_rows if r["flagged"])
    cers = [float(r["cer"]) for r in heard_rows]
    report: dict[str, Any] = {
        "phrases_tested": tested, "errors": errors, "word_loss_lines": loss_lines,
        "word_loss_rate": round(loss_lines / tested, 4) if tested else 1.0,
        "mean_cer": round(float(np.mean(cers)), 4) if cers else 1.0,
        "max_cer": round(float(np.max(cers)), 4) if cers else 1.0,
        "flagged_lines": flagged, "flagged_rate": round(flagged / tested, 4) if tested else 1.0,
        "thresholds": dict(limits), "lines": lines}
    report["passed"] = bool(tested and errors == 0 and report["word_loss_rate"] <= limits["max_word_loss_rate"]
                            and report["mean_cer"] <= limits["max_mean_cer"]
                            and report["flagged_rate"] <= limits["max_flagged_rate"])
    return report


def screen_candidate(
    ref_wav: Path,
    *,
    phrases: Sequence[str] = CONTROL_PHRASES,
    f5_config: Mapping[str, Any] | None = None,
    recognizer: Any = None,
    cache_dir: Path,
    engine: Any = None,
    device: str = "cuda",
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Synthesize ``phrases`` in the voice of ``ref_wav`` (one take each) and hear them back.

    Returns counts and rates (``errors``, ``word_loss_lines``, ``word_loss_rate``, ``mean_cer``, ``max_cer``,
    ``flagged_lines``, ``flagged_rate``), per-phrase ``lines`` and ``passed`` against ``thresholds``
    (``DEFAULT_THRESHOLDS``)."""
    limits = {**DEFAULT_THRESHOLDS, **dict(thresholds or {})}
    engine = engine if engine is not None else _make_engine(screen_config(ref_wav, f5_config, device))
    recognizer = recognizer if recognizer is not None else _make_recognizer(device)
    items = [{"cue_id": f"p{i:02d}", "text": [phrase]} for i, phrase in enumerate(phrases, 1)]
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    prepared = engine.prepare(items)
    results = engine.synthesize_many(prepared, cache_dir, 1)
    by_cue = {r.cue_id: r for r in results}
    return _score_screen_results(items, phrases, by_cue, recognizer, limits)


def screen_candidates_batch(
    ref_wavs: Mapping[str, Path],
    *,
    phrases: Sequence[str] = CONTROL_PHRASES,
    f5_config: Mapping[str, Any] | None = None,
    recognizer: Any = None,
    cache_dir: Path,
    device: str = "cuda",
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Screen many donor WAVs in ONE F5 worker launch and ONE text-prep pass, then score with one GigaAM instance."""
    from dataclasses import replace

    if not ref_wavs:
        return {}
    limits = {**DEFAULT_THRESHOLDS, **dict(thresholds or {})}
    first_wav = next(iter(ref_wavs.values()))
    engine = _make_engine(screen_config(first_wav, f5_config, device))
    base_items = [{"cue_id": f"p{i:02d}", "text": [phrase]} for i, phrase in enumerate(phrases, 1)]
    base_prepared = engine.prepare(base_items)
    all_prepared = []
    per_donor_items: dict[str, list[dict[str, Any]]] = {}
    for cid, wav in ref_wavs.items():
        donor_items: list[dict[str, Any]] = []
        for item, prep in zip(base_items, base_prepared):
            cue_id = f"{cid}__{item['cue_id']}"
            donor_items.append({"cue_id": cue_id, "text": item["text"]})
            all_prepared.append(replace(prep, cue_id=cue_id, voice=str(wav)))
        per_donor_items[cid] = donor_items
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    results = engine.synthesize_many(all_prepared, cache_dir, 1)
    by_cue = {r.cue_id: r for r in results}
    rec = recognizer if recognizer is not None else _make_recognizer(device)
    return {cid: _score_screen_results(donor_items, phrases, by_cue, rec, limits)
            for cid, donor_items in per_donor_items.items()}


# --------------------------------------------------------------------------------------------------------------
# selection


def _passed(candidate: Mapping[str, Any]) -> bool:
    """The screening verdict (``quality["passed"]``; unscreened counts as passed). A top-level ``passed`` is
    ignored: only the screening writes the verdict."""
    return dict(candidate.get("quality") or {}).get("passed", True) is True


def _clean(candidate: Mapping[str, Any]) -> float:
    q = dict(candidate.get("quality") or {})
    loss = float(q.get("word_loss_rate") or 0.0)
    cer = float(q.get("mean_cer") or 0.0)
    flagged = float(q.get("flagged_rate") or 0.0)
    return max(0.0, 1.0 - min(1.0, 5.0 * loss + 5.0 * cer + flagged))


def _f0(candidate: Mapping[str, Any]) -> float | None:
    if isinstance(candidate.get("f0_hz"), bool):
        return None
    try:
        value = float(candidate.get("f0_hz"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _age(candidate: Mapping[str, Any]) -> float | None:
    value = candidate.get("age")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(float(value)) else None


def select_diverse_donors(candidates: Sequence[Mapping[str, Any]], *, per_gender: int = 8,
                          min_speaker_dist: float = 0.30) -> list[dict[str, Any]]:
    """Up to ``per_gender`` passing candidates per gender that sound unlike one another.

    The first is the cleanest pitch-typical candidate (``default_fallback=True``); each next one maximizes voice
    print distance (``1 - max cos``) + pitch spread (octaves x 2) + age spread (/40) to the donors already taken,
    and is only taken when its cosine to every one of them is at most ``1 - min_speaker_dist``."""
    max_cos = 1.0 - min_speaker_dist
    picked: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    unique: list[dict[str, Any]] = []
    for cand in candidates:
        cid = str(cand.get("id") or "")
        if not cid or cid in seen_ids or not _passed(cand):
            continue
        seen_ids.add(cid)
        unique.append(dict(cand))
    for gender in GENDERS:
        pool = sorted((c for c in unique if c.get("gender") == gender), key=lambda c: str(c["id"]))
        if not pool or per_gender <= 0:
            continue
        f0s = [f for f in (_f0(c) for c in pool) if f]
        median_f0 = float(np.median(f0s)) if f0s else None

        def typical(c: Mapping[str, Any], median_f0: float | None = median_f0) -> float:
            f0 = _f0(c)
            return abs(math.log2(f0 / median_f0)) if f0 and median_f0 else 0.5

        first = min(pool, key=lambda c: (-(_clean(c) - typical(c)), str(c["id"])))
        chosen: list[dict[str, Any]] = [{**first, "default_fallback": True}]
        vectors = {str(c["id"]): _unit(c.get("embedding")) for c in pool}
        rest = [c for c in pool if c["id"] != first["id"]]
        while rest and len(chosen) < per_gender:
            best: tuple[float, float, str] | None = None
            best_c: dict[str, Any] | None = None
            for cand in rest:
                v = vectors[str(cand["id"])]
                coss = [float(v @ vectors[str(c["id"])]) for c in chosen
                        if v.size and vectors[str(c["id"])].size == v.size]
                top = max(coss) if coss else 0.5  # no comparable print: unknown, not "maximally different"
                if top > max_cos:
                    continue
                f0 = _f0(cand)
                f0_gaps = [abs(math.log2(f0 / g)) for g in (_f0(c) for c in chosen) if f0 and g]
                ages = [abs(a - b) for a, b in ((_age(cand), _age(c)) for c in chosen)
                        if a is not None and b is not None]
                diversity = (1.0 - top) + 2.0 * (min(f0_gaps) if f0_gaps else 0.0) + (min(ages) / 40.0 if ages else 0.0)
                key = (round(diversity, 9), round(_clean(cand), 9), str(cand["id"]))
                if best is None or key[:2] > best[:2] or (key[:2] == best[:2] and key[2] < best[2]):
                    best, best_c = key, cand
            if best_c is None:
                break
            chosen.append({**best_c, "default_fallback": False})
            rest = [c for c in rest if c["id"] != best_c["id"]]
        picked.extend(chosen)
    return picked


# --------------------------------------------------------------------------------------------------------------
# features and CLI


_sha256_file = sha256_file  # the old private name; ``embedding_weights_path`` now lives in ``stt.donor_cast``


def measure_candidate(wav: Path, text: str, *, embedder: Callable[[np.ndarray], np.ndarray] | None = None,
                      age_estimator: Any = None) -> dict[str, Any]:
    """``{"f0_hz", "age", "embedding", "manner"}`` of a normalized donor clip (models optional)."""
    import librosa
    import soxr

    from stt.ref_quality import measure_speech_manner

    audio, rate = _read_mono(wav)
    trimmed, _ = librosa.effects.trim(audio, top_db=TRIM_TOP_DB)
    manner = {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
              for k, v in measure_speech_manner(trimmed, rate, text).items()}
    f0 = estimate_f0_hz(trimmed, rate)
    audio16 = soxr.resample(trimmed, rate, 16_000).astype(np.float32) if rate != 16_000 else trimmed
    embedding = _unit(embedder(audio16)) if embedder is not None else np.zeros(0, dtype=np.float32)
    age = None
    if age_estimator is not None:
        age = round(float(age_estimator.predict(audio16)[0]), 1)
    return {"f0_hz": f0, "age": age, "embedding": [round(float(x), 6) for x in embedding], "manner": manner}


def library_version(donors: Sequence[Mapping[str, Any]], wav_dir: Path) -> str:
    digest = hashlib.sha256()
    for donor in sorted(donors, key=lambda d: str(d["id"])):
        digest.update(str(donor["id"]).encode("utf-8"))
        wav = wav_dir / f"{donor['id']}.wav"
        if wav.is_file():
            digest.update(_sha256_file(wav).encode("ascii"))
    return f"{datetime.now(UTC):%Y%m%d}-{digest.hexdigest()[:8]}"


def write_library(selected: Sequence[Mapping[str, Any]], norm_dir: Path, out_dir: Path, *,
                  embedding_model: str = EMBEDDING_MODEL, embedding_sha256: str = "") -> dict[str, Any]:
    """Copy the selected donors' normalized clips into ``out_dir`` and write ``donors_manifest.json`` there
    (``build_library`` calls it on a staging folder, then validates and installs it)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for cand in selected:
        cid = str(cand["id"])
        for suffix in (".wav", ".txt"):
            src, dst = norm_dir / f"{cid}{suffix}", out_dir / f"{cid}{suffix}"
            if src.resolve() != dst.resolve():
                shutil.copyfile(src, dst)
        rows.append({"id": cid, "gender": cand["gender"], "wav": f"{cid}.wav", "f0_hz": cand.get("f0_hz"),
                     "age": cand.get("age"), "embedding": list(cand.get("embedding") or []),
                     "manner": dict(cand.get("manner") or {}), "source": str(cand.get("source") or ""),
                     "license": str(cand.get("license") or ""),
                     "default_fallback": bool(cand.get("default_fallback", False)),
                     "quality": {k: v for k, v in dict(cand.get("quality") or {}).items() if k != "lines"}})
    manifest = {"schema": SCHEMA, "library_version": library_version(rows, out_dir),
                "embedding_model": embedding_model, "embedding_sha256": embedding_sha256,
                "created": datetime.now(UTC).isoformat(timespec="seconds"), "donors": rows}
    write_text_atomic(out_dir / MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return manifest


def selection_problems(selected: Sequence[Mapping[str, Any]]) -> list[str]:
    """Why a selection is not a complete library: no donors, a gender without donors or without a default."""
    if not selected:
        return ["no donor selected"]
    problems: list[str] = []
    for gender in GENDERS:
        mine = [c for c in selected if c.get("gender") == gender]
        if not mine:
            problems.append(f"no {gender} donor")
        elif not any(c.get("default_fallback") is True for c in mine):
            problems.append(f"no {gender} default fallback")
    return problems


def replace_problems(staging: Path, out_dir: Path) -> list[str]:
    """What publishing ``staging`` over the library in ``out_dir`` would break: a donor removed, or a donor's
    clip / transcript changed (both change the voice of every line that names it)."""
    manifest = out_dir / MANIFEST_NAME
    if not manifest.is_file():
        return []
    try:
        old = json.loads(manifest.read_text(encoding="utf-8"))
        old_rows = old.get("donors") if isinstance(old, dict) else None
        if not isinstance(old_rows, list):
            raise ValueError("no donor list")
    except (OSError, ValueError) as error:
        return [f"the existing manifest {manifest} is not readable ({error})"]
    new = json.loads((staging / MANIFEST_NAME).read_text(encoding="utf-8"))
    new_rows = {str(r["id"]): r for r in new["donors"]}
    problems: list[str] = []
    for row in old_rows:
        if not isinstance(row, dict):
            continue
        did = str(row.get("id") or "")
        if did not in new_rows:
            problems.append(f"donor {did} would be removed")
            continue
        old_wav = out_dir / str(row.get("wav") or f"{did}.wav")
        new_wav = staging / str(new_rows[did]["wav"])
        for old_file, new_file in ((old_wav, new_wav), (old_wav.with_suffix(".txt"), new_wav.with_suffix(".txt"))):
            if not old_file.is_file():
                problems.append(f"donor {did}: {old_file.name} of the existing library is missing")
            elif sha256_file(old_file) != sha256_file(new_file):
                problems.append(f"donor {did}: {new_file.name} would change")
    return problems


def _install_file(src: Path, dst: Path) -> None:
    """Copy ``src`` to ``dst`` through a temporary file in ``dst``'s folder and an atomic rename."""
    fd, tmp = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
    os.close(fd)
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def publish_staged(staging: Path, out_dir: Path) -> None:
    """Install a validated staging folder into ``out_dir``: clips, transcripts and the report first, the manifest
    last (atomically), so readers see either the old library or the complete new one."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(staging.iterdir()):
        if path.is_file() and path.name != MANIFEST_NAME:
            _install_file(path, out_dir / path.name)
    _install_file(staging / MANIFEST_NAME, out_dir / MANIFEST_NAME)


def _free_gpu_memory(device: str) -> None:
    """Release the measuring models' leftovers before the screening loads ESpeech and GigaAM."""
    gc.collect()
    if device != "cuda":
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as error:  # noqa: BLE001 - only a memory hint
        log.debug("cuda cache not emptied: %s", error)


def _refuse(report: dict[str, Any], work_dir: Path, problems: Sequence[str]) -> dict[str, Any]:
    """Record a refused publish: the report goes to ``work_dir`` only, the library stays untouched."""
    report.update(published=False, error="; ".join(problems))
    for problem in problems:
        log.error("donor library not published: %s", problem)
    work_dir.mkdir(parents=True, exist_ok=True)
    write_text_atomic(work_dir / REPORT_NAME, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    report["report_path"] = str(work_dir / REPORT_NAME)
    return report


def build_library(candidates: Sequence[Mapping[str, Any]], *, out_dir: Path, work_dir: Path, per_gender: int = 8,
                  device: str = "cuda", skip_screen: bool = False,
                  embedder: Callable[[np.ndarray], np.ndarray] | None = None, age_estimator: Any = None,
                  f5_config: Mapping[str, Any] | None = None, recognizer: Any = None,
                  engine_factory: Callable[[dict[str, Any]], Any] | None = None,
                  base_dir: Path | None = None, allow_replace: bool = False, min_clip_s: float = 0.5,
                  max_clip_s: float = 12.0) -> dict[str, Any]:
    """The whole build: denylist, normalize, measure, screen, select, stage, validate, publish.

    Returns the screening report; ``report["published"]`` says whether ``out_dir`` got the new library (see the
    module doc for when it does not; ``report["error"]`` says why)."""
    out_dir, work_dir = Path(out_dir), Path(work_dir)
    norm_dir = work_dir / "normalized"
    report: dict[str, Any] = {"created": datetime.now(UTC).isoformat(timespec="seconds"),
                              "skip_screen": skip_screen, "published": False, "candidates": []}
    measured: list[dict[str, Any]] = []
    pending_rows: list[tuple[dict[str, Any], dict[str, Any], Path, float]] = []
    seen_ids: set[str] = set()
    for raw in candidates:
        cand = {k: v for k, v in dict(raw).items() if k not in MEASURED_FIELDS}
        cid = str(cand.get("id") or "")
        row: dict[str, Any] = {"id": cid, "gender": cand.get("gender"), "source": cand.get("source")}
        report["candidates"].append(row)
        if cid and cid in seen_ids:
            row["status"] = "duplicate"
            log.warning("candidate %s listed twice: only the first is used", cid)
            continue
        if cid:
            seen_ids.add(cid)
        denied = denied_identity(cand)
        if denied:
            row["status"] = f"denied:{denied}"
            log.warning("candidate %s refused: benchmark person %r", cid, denied)
            continue
        if not _SAFE_ID.fullmatch(cid) or cand.get("gender") not in GENDERS:
            row["status"] = "invalid"
            continue
        src = Path(str(cand.get("wav") or ""))
        if not src.is_absolute() and base_dir is not None:
            src = base_dir / src
        try:
            dst = norm_dir / f"{cid}.wav"
            speech_s = normalize_donor_clip(src, dst, str(cand.get("text") or ""), min_s=min_clip_s,
                                            max_s=max_clip_s)
            cand.update(measure_candidate(dst, str(cand.get("text") or ""), embedder=embedder,
                                          age_estimator=age_estimator))
        except (OSError, ValueError, RuntimeError) as error:
            row["status"] = f"normalize_failed: {error}"
            continue
        pending_rows.append((cand, row, dst, speech_s))
    _free_gpu_memory(device)

    screens: dict[str, dict[str, Any]] = {}
    if not skip_screen and pending_rows:
        if engine_factory is None:
            screens = screen_candidates_batch(
                {str(c["id"]): dst for c, _, dst, _ in pending_rows},
                f5_config=f5_config, recognizer=recognizer, cache_dir=work_dir / "screen", device=device,
            )
        else:
            if recognizer is None:
                recognizer = _make_recognizer(device)
            for cand, _, dst, _ in pending_rows:
                cid = str(cand["id"])
                engine = engine_factory(screen_config(dst, f5_config, device))
                screens[cid] = screen_candidate(dst, f5_config=f5_config, recognizer=recognizer, engine=engine,
                                                cache_dir=work_dir / "screen" / cid, device=device)

    for cand, row, _, speech_s in pending_rows:
        cid = str(cand["id"])
        quality: dict[str, Any] = {"speech_s": speech_s}
        if cid in screens:
            quality.update(screens[cid])
        elif not skip_screen:
            quality["passed"] = False  # screening was due but gave no verdict
        cand["quality"] = quality
        row.update(status="measured", f0_hz=cand.get("f0_hz"), age=cand.get("age"),
                   quality={k: v for k, v in quality.items() if k != "lines"}, passed=_passed(cand))
        measured.append(cand)
    selected = select_diverse_donors(measured, per_gender=per_gender)
    chosen = {str(c["id"]) for c in selected}
    for row in report["candidates"]:
        if row.get("status") == "measured":
            row["status"] = "selected" if row["id"] in chosen else ("failed_screen" if not row["passed"] else
                                                                    "not_diverse")
    report["selected"] = [{"id": c["id"], "gender": c["gender"], "default_fallback": c["default_fallback"]}
                          for c in selected]
    problems = selection_problems(selected)
    if problems:
        return _refuse(report, work_dir, problems)

    weights = embedding_weights_path()
    sha = sha256_file(weights) if weights is not None and embedder is not None else ""
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.staging-", dir=out_dir.parent))
    try:
        manifest = write_library(selected, norm_dir, staging, embedding_sha256=sha)
        report["library_version"] = manifest["library_version"]
        try:
            DonorLibrary.load(staging)
        except (OSError, ValueError) as error:
            return _refuse(report, work_dir, [f"the staged library is not valid: {error}"])
        if not allow_replace:
            clashes = replace_problems(staging, out_dir)
            if clashes:
                return _refuse(report, work_dir, [*clashes, "rerun with --allow-replace to replace donors"])
        report["published"] = True
        write_text_atomic(staging / REPORT_NAME, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
        publish_staged(staging, out_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--candidates-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DONORS_DIR)
    parser.add_argument("--per-gender", type=int, default=8)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--skip-screen", action="store_true", help="no ESpeech screening (offline / tests only)")
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "output" / "exp_m7_w1" / "screen_cache")
    parser.add_argument("--no-models", action="store_true",
                        help="no voice print / age model (features left empty; tests only)")
    parser.add_argument("--allow-replace", action="store_true",
                        help="allow removing donors of the existing library or changing their clips "
                             "(season standins.json files name donors by id)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not args.candidates_json.is_file():
        parser.error(f"candidates file not found: {args.candidates_json}")
    candidates = json.loads(args.candidates_json.read_text(encoding="utf-8"))
    if not isinstance(candidates, list):
        parser.error("--candidates-json must hold a JSON list")
    embedder = age = None
    f5_config: dict[str, Any] = {}
    if not args.no_models:
        from stt.refine_speakers import make_embedder
        from stt.voice import AgeGenderEstimator

        embedder = make_embedder(EMBEDDING_MODEL, args.device)
        age = AgeGenderEstimator(args.device)
        age.load()
    config_path = REPO_ROOT / "stt_config.json"
    if config_path.is_file():
        settings = json.loads(config_path.read_text(encoding="utf-8"))
        f5_all = settings.get("voiceover", {}).get("engines", {}).get("f5", {})
        f5_config = {k: f5_all[k] for k in ("nfe", "target_syl_per_sec", "sample_rate", "model") if k in f5_all}
    report = build_library(candidates, out_dir=args.out_dir, work_dir=args.work_dir, per_gender=args.per_gender,
                           device=args.device, skip_screen=args.skip_screen, embedder=embedder, age_estimator=age,
                           f5_config=f5_config, base_dir=args.candidates_json.parent,
                           allow_replace=args.allow_replace, min_clip_s=0.5 if args.no_models else 3.0)
    del embedder, age
    _free_gpu_memory(args.device)
    selected = report.get("selected", [])
    if not report.get("published"):
        print(f"library NOT published: {report.get('error')} (report: {report.get('report_path')})")
        return 1
    print(f"library {report.get('library_version')}: {len(selected)} donors "
          f"({sum(1 for s in selected if s['gender'] == 'male')} male, "
          f"{sum(1 for s in selected if s['gender'] == 'female')} female) -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
