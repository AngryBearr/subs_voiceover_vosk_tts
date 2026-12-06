"""Russian reference samples of the season's people, for ESpeech to clone instead of the English clips.

ESpeech clones a person from ``<Stem>.wav`` (+ ``.txt``) of ``<Season>.references/`` (``stt.voice_bank --export``),
an English clip. A blind listening test (19.11) preferred a cloning from a Russian sample of the same person: X-Voice
(``voiceover.xvoice_worker`` in ``xvoice_env``, cross-lingual cloning) says the Russian translation of what the person
said in the clip, in the person's voice. This module makes those samples:

    subs_env/bin/python -m stt.ru_samples <season>.references [--takes 6] [--only Name ...] [--force]
                                        [--season-dir PATH] [--source-lang ja]

Per person: the Russian text is taken from the episode's ``subs.ru.json`` (rows over the clip's span, trimmed to about
40 syllables, extended with the person's neighbouring rows when it is too short); X-Voice makes ``--takes`` takes in one
run; each take is trimmed of silence, heard by GigaAM (character errors against the text; a leaked end of the English
reference before the line is cut off when that checks better) and compared with the English clip by the speaker
embedder of the pipeline, and its sound is checked for acoustic defects (``voiceover.audio_quality``: noise tail,
click, clipping, silence). The pick is the take within the character-error and length gates with the best similarity
plus a small bonus for speaking like the English clip (``stt.ref_quality.manner_similarity``: pitch, expressiveness,
dynamics, tempo; ``MANNER_WEIGHT``), among those without an acoustic defect when there is one (else the fewest errors). ``<Stem>.ru.wav`` (finished like voice_bank's clips) and ``<Stem>.ru.txt`` are written beside
the English clip and ``ru_samples.json`` lists them; ``references.json`` is not touched (``stt.run`` watches its time).
A person without a usable take or Russian text is remembered in the index (``failed``) and skipped on later runs
until ``--force`` / ``--only`` or a changed English clip (``clip``: episode, span, hash of the wav).
A clip stitched from several episodes (``piece_sources`` of its reference) takes its text from each of them
(``russian_text_for_ref``); its identity also lists the episodes translated so far (``text_episodes``), so the sample
is made again when another of them gets its translation, and while some are not translated a missing text is not
remembered as a failure. A best take outside the clean gates is still written, marked ``degraded`` with its
``degraded_reasons`` in the index. Under the hard quality floor (``MIN_SIMILARITY``, ``HARD_MAX_CER``,
``HARD_MIN_SPEECH_S``-``HARD_MAX_SPEECH_S``: another voice, garbled, collapsed or looping) a take is never kept: with
no take over it the person fails (the reason names the best rejected take) and an old sample is removed; a kept sample
whose index scores are under the floor is made again.
``--source-lang`` (``show.source_lang``) other than ``en`` leaves the tempo out
of the manner comparison: the syllable rate of e.g. Japanese says nothing about the Russian one.
With the season's voice bank beside the folder (``<Season>.voices.json``) the takes are compared with the person's clean
centroid (``stt.ref_quality.clean_cloning_centroid`` over the person's prints, the voice the English clip was chosen
for: ``centroid_sha1``), else with the English clip itself.
The engine takes them with the setting ``voiceover.engines.f5.reference_language: "ru"``.
X-Voice weights are CC-BY-NC: non-commercial use only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from stt.ref_quality import clean_cloning_centroid, manner_similarity, measure_speech_manner
from stt.runner import ENV_WORKERS, REPO_ROOT, load_json, run_worker as launch_worker
from utils.atomic_io import write_text_atomic
from voiceover.text import syllables

log = logging.getLogger("stt.ru_samples")

MAX_SYLLABLES = 40  # a longer text is cut to whole sentences / rows below this
MIN_SYLLABLES = 8  # a shorter text is extended with the person's neighbouring rows
EXTEND_SYLLABLES = 20  # ... up to at least this many
MAX_CER = 0.05
MIN_SPEECH_S, MAX_SPEECH_S = 3.5, 11.0
# hard quality floor: a take outside it is never a sample (not even a degraded one). Calibrated on the 80 samples of
# m6 (wave 4 bench): every good season sample has similarity >= 0.52 and every good own-voice one >= 0.45, the one
# broken sample (another voice) 0.30; CER up to 0.06 and 1.7-9.9 s of speech occur in usable samples
MIN_SIMILARITY: float = 0.35  # voice identity: under it the take is another voice
HARD_MAX_CER: float = 0.15  # intelligibility: over it the take is garbled or hallucinated
HARD_MIN_SPEECH_S: float = 1.0  # a shorter take has collapsed
HARD_MAX_SPEECH_S: float = 12.0  # a longer take loops (F5 clips references over 12 s anyway)
FLOOR_VERSION: int = 1  # bump when the floor changes: failures remembered under another floor are tried again
RATE = 24_000
SIMILARITY_MODEL = "resnet293-ft"
# weight of the manner similarity (0..1) next to the voice similarity (r3) in the pick: small, so a take of another
# voice never wins by its tempo, but of takes with close voices the one spoken like the English clip goes first
MANNER_WEIGHT = 0.15
RU_TEMPO_RATIO = 1.15  # Russian takes say ~15% more syllables per second than the English clip (45 pairs, 29.11)
INDEX = "ru_samples.json"
_SENTENCE = re.compile(r"(?<=[.!?…])\s+")


def _clean(rows: list[dict[str, Any]]) -> str:
    texts = (" ".join(str(t) for t in r.get("text") or []).replace("+", "") for r in rows)
    return " ".join(" ".join(t.split()) for t in texts).strip()


def _spans(ref: dict[str, Any]) -> list[tuple[float, float]]:
    """The clip's source spans in seconds: its pieces when stitched, else ``[start, end]``."""
    pieces = ref.get("pieces") or [[ref["start"], ref["end"]]]
    return [(float(a), float(b)) for a, b in pieces]


def _overlapping(rows: list[dict[str, Any]], spans: list[tuple[float, float]]) -> list[dict[str, Any]]:
    """Rows (times in ms) that overlap any span (seconds), in the order of the rows."""
    return [r for r in rows if any(r["start"] < b * 1000 and r["end"] > a * 1000 for a, b in spans)]


def cut_sentences(text: str, limit: int = MAX_SYLLABLES) -> str:
    """The text's first whole sentences up to ``limit`` syllables (the first sentence stays even when it is longer)."""
    kept: list[str] = []
    total = 0
    for sentence in _SENTENCE.split(text):
        n = syllables(sentence)
        if kept and total + n > limit:
            break
        kept.append(sentence)
        total += n
    return " ".join(kept)


def person_rows(rows: list[dict[str, Any]], ref: dict[str, Any]) -> list[dict[str, Any]]:
    """The rows of the clip's person: by ``person_id`` first, then by ``speaker_name`` (the clip's ``name`` or
    ``label_ru``), then by the local ``speaker`` id when those rows do not name another person. The local id is
    renumbered by every season voices run, so a clip whose person matches no row gets no rows at all (never every
    person's rows); only when the rows carry none of the clip's keys (old files) every row is kept, as before."""
    pid = ref.get("person_id")
    names = {str(n) for n in (ref.get("name"), ref.get("label_ru")) if n}
    speaker = ref.get("speaker")
    if pid and (found := [r for r in rows if r.get("person_id") == pid]):
        return found
    if names and (found := [r for r in rows if r.get("speaker_name") in names
                            and not (pid and r.get("person_id") and r["person_id"] != pid)]):
        return found
    if speaker:
        found = [r for r in rows if r.get("speaker") == speaker
                 and not (pid and r.get("person_id") and r["person_id"] != pid)
                 and not (names and r.get("speaker_name") and r["speaker_name"] not in names)]
        if found:
            return found
    comparable = any((pid and r.get("person_id")) or (names and r.get("speaker_name")) or (speaker and r.get("speaker"))
                     for r in rows)  # the clip names its person in a way these rows could have matched
    return [] if comparable else rows


def russian_text(rows: list[dict[str, Any]], ref: dict[str, Any]) -> str:
    """Russian text of a reference clip: the translated rows over its span, without stress marks.

    ``rows`` are ``subs.ru.json`` rows (``start`` / ``end`` in ms, ``text`` a list of strings, ``speaker``,
    ``speaker_name``, ``person_id``), the clip's ``start`` / ``end`` / ``pieces`` are seconds. Only the clip
    person's rows count (``person_rows``). Over ``MAX_SYLLABLES`` the text is cut to whole sentences; under
    ``MIN_SYLLABLES`` it is extended with the person's nearest other rows (by time) until ``EXTEND_SYLLABLES``. Empty
    when the episode has no such rows."""
    spans = _spans(ref)
    own = person_rows(rows, ref)
    chosen = _overlapping(own, spans)
    if syllables(_clean(chosen)) < MIN_SYLLABLES and own:
        middle = 1000 * sum(a + b for a, b in spans) / (2 * len(spans))
        for row in sorted((r for r in own if r not in chosen), key=lambda r: abs((r["start"] + r["end"]) / 2 - middle)):
            if syllables(_clean(chosen)) >= EXTEND_SYLLABLES:
                break
            chosen.append(row)
        chosen.sort(key=lambda r: r["start"])
    return cut_sentences(_clean(chosen))


def ref_episodes(ref: Mapping[str, Any]) -> list[str]:
    """The episodes a reference clip was cut from: its own, then those of its ``piece_sources``, each once."""
    names = [ref.get("episode"), *(p.get("episode") for p in ref.get("piece_sources") or [] if isinstance(p, dict))]
    return list(dict.fromkeys(str(n) for n in names if n))


def russian_text_for_ref(season_dir: Path, ref: dict[str, Any],
                         cache: dict[str, list[dict[str, Any]] | None] | None = None) -> str:
    """Russian text of a reference clip from the season's ``<episode>/subs.ru.json`` files.

    A plain clip is read from its own episode (``russian_text``). A clip stitched across episodes names where each
    piece came from in ``piece_sources`` (``{"episode", "start", "end", "speaker"?}``): the person's rows over each
    piece are taken from that piece's episode, in the order of the pieces; then it is cut to ``MAX_SYLLABLES``.
    Under ``MIN_SYLLABLES`` the text of one episode is extended with the person's neighbouring rows there: the
    clip's own episode when it is translated, else the first translated one of the pieces. The longer text stands
    where that episode's pieces stood (after the others when the episode gave no piece), around its own pieces, or
    around the middle of the person's rows when it has none (the clip's ``start`` / ``end`` may be another
    episode's). Episodes not translated yet are left out; empty when nothing is found. ``cache`` keeps the loaded
    files between calls."""
    loaded = cache if cache is not None else {}

    def rows_of(episode: Any) -> list[dict[str, Any]] | None:
        name = str(episode or "")
        if name not in loaded:
            path = season_dir / name / "subs.ru.json"
            loaded[name] = load_json(path) if name and path.is_file() else None
        return loaded[name]

    primary = str(ref.get("episode") or "")
    sources = [p for p in ref.get("piece_sources") or [] if isinstance(p, dict) and p.get("episode")]
    if not sources:
        rows = rows_of(primary)
        return russian_text(rows, ref) if rows else ""
    chunks: list[tuple[str, str]] = []  # (episode, text) in the order of the pieces
    seen: set[tuple[str, int]] = set()
    timed = [p for p in sources if p.get("start") is not None and p.get("end") is not None]
    for piece in sources:
        episode, rows = str(piece["episode"]), rows_of(piece["episode"])
        if not rows or piece.get("start") is None or piece.get("end") is None:
            continue
        own = person_rows(rows, {**ref, "speaker": piece.get("speaker") or ref.get("speaker")})
        found = [r for r in _overlapping(own, [(float(piece["start"]), float(piece["end"]))])
                 if (episode, id(r)) not in seen]
        seen.update((episode, id(r)) for r in found)
        if text := _clean(found):
            chunks.append((episode, text))
    if syllables(" ".join(text for _, text in chunks)) < MIN_SYLLABLES:
        # too short: one translated episode gives its pieces again, extended with the person's neighbouring rows
        target = primary if rows_of(primary) else next((str(p["episode"]) for p in sources if rows_of(p["episode"])), "")
        rows = rows_of(target) if target else None
        if rows:
            mine = [p for p in timed if str(p["episode"]) == target]
            speaker = next((p["speaker"] for p in mine if p.get("speaker")),
                           ref.get("speaker") if target == primary else None)
            local = {k: v for k, v in ref.items() if k not in ("pieces", "piece_sources", "speaker", "start", "end")}
            local.update({"speaker": speaker} if speaker else {})
            spans = [[float(p["start"]), float(p["end"])] for p in mine]
            if not spans and (own := person_rows(rows, local)):  # no piece here: around the middle of the person's rows
                middle = sorted(own, key=lambda r: r["start"])[len(own) // 2]
                spans = [[middle["start"] / 1000, middle["end"] / 1000]]
            extended = russian_text(rows, {**local, "pieces": spans}) if spans else ""
            if extended:
                first = {str(p["episode"]): i for i, p in reversed(list(enumerate(sources)))}  # episode -> first piece
                place = next((i for i, c in enumerate(chunks) if c[0] == target),  # where its pieces stood, else
                             sum(first[c[0]] < first[target] for c in chunks) if target in first else len(chunks))
                chunks = chunks[:place] + [(target, extended)] + [c for c in chunks[place:] if c[0] != target]
    return cut_sentences(" ".join(text for _, text in chunks))


def degraded_reasons(take: Mapping[str, Any], *, min_similarity: float | None = MIN_SIMILARITY) -> list[str]:
    """Why a take is not a clean sample: ``"high_cer"`` (over ``MAX_CER``), ``"too_short"`` / ``"too_long"`` (outside
    ``MIN_SPEECH_S``-``MAX_SPEECH_S``), ``"low_similarity"`` (under ``min_similarity``) and ``"audio:<flag>"`` per
    acoustic defect; empty for a clean take."""
    reasons: list[str] = []
    error, speech_s, similarity = _metric(take, "cer"), _metric(take, "speech_s"), _metric(take, "similarity")
    if error is not None and error > MAX_CER:
        reasons.append("high_cer")
    if speech_s is not None and speech_s < MIN_SPEECH_S:
        reasons.append("too_short")
    if speech_s is not None and speech_s > MAX_SPEECH_S:
        reasons.append("too_long")
    if min_similarity is not None and similarity is not None and similarity < min_similarity:
        reasons.append("low_similarity")
    return reasons + [f"audio:{flag}" for flag in take.get("audio_flags") or []]


def _metric(take: Mapping[str, Any], key: str) -> float | None:
    """A take's metric as a finite float; None when missing, NaN / inf or not a real number."""
    value = take.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def take_floor_failures(take: Mapping[str, Any], *, min_similarity: float | None = MIN_SIMILARITY,
                        max_cer: float | None = HARD_MAX_CER, min_speech_s: float | None = HARD_MIN_SPEECH_S,
                        max_speech_s: float | None = HARD_MAX_SPEECH_S, require_metrics: bool = True) -> list[str]:
    """Why a take is under the hard quality floor (empty: it passes): ``"low_similarity"``, ``"high_cer"``,
    ``"too_short"``, ``"too_long"`` for a breached bound (a None bound is not checked), ``"invalid_<metric>"`` for a
    ``similarity`` / ``cer`` / ``speech_s`` that is NaN, infinite or not a number, and ``"missing_<metric>"`` for a
    missing one when ``require_metrics`` (a scored take always has them; a cached index or ``sample`` entry of an older
    version may not, so it is checked with ``require_metrics=False``: only the metrics present count)."""
    failures: list[str] = []
    values: dict[str, float] = {}
    for key in ("similarity", "cer", "speech_s"):
        if take.get(key) is None:
            if require_metrics:
                failures.append(f"missing_{key}")
            continue
        value = _metric(take, key)
        if value is None:
            failures.append(f"invalid_{key}")
        else:
            values[key] = value
    if min_similarity is not None and "similarity" in values and values["similarity"] < min_similarity:
        failures.append("low_similarity")
    if max_cer is not None and "cer" in values and values["cer"] > max_cer:
        failures.append("high_cer")
    if min_speech_s is not None and "speech_s" in values and values["speech_s"] < min_speech_s:
        failures.append("too_short")
    if max_speech_s is not None and "speech_s" in values and values["speech_s"] > max_speech_s:
        failures.append("too_long")
    return failures


def passes_floor(take: Mapping[str, Any], *, min_similarity: float | None = MIN_SIMILARITY,
                 max_cer: float | None = HARD_MAX_CER, min_speech_s: float | None = HARD_MIN_SPEECH_S,
                 max_speech_s: float | None = HARD_MAX_SPEECH_S, require_metrics: bool = True) -> bool:
    """Whether a take passes the hard quality floor (``take_floor_failures`` is empty)."""
    return not take_floor_failures(take, min_similarity=min_similarity, max_cer=max_cer, min_speech_s=min_speech_s,
                                   max_speech_s=max_speech_s, require_metrics=require_metrics)


def best_rejected(takes: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The take that came closest to the floor, for the failure report: the most similar of those with a finite
    similarity (fewer errors first among equals), else the first; None for no takes."""
    if not takes:
        return None
    rated = [t for t in takes if _metric(t, "similarity") is not None]
    if not rated:
        return takes[0]

    def _key(t: dict[str, Any]) -> tuple[float, float]:
        cer_val = _metric(t, "cer")
        return (float(t["similarity"]), -(cer_val if cer_val is not None else float("inf")))

    return max(rated, key=_key)


def floor_failure_reason(takes: list[dict[str, Any]], *, min_similarity: float | None = MIN_SIMILARITY,
                         max_cer: float | None = HARD_MAX_CER, min_speech_s: float | None = HARD_MIN_SPEECH_S,
                         max_speech_s: float | None = HARD_MAX_SPEECH_S) -> str:
    """The reason of a person without a sample: ``"no usable take"`` for no scored takes, else ``"no take met quality
    floor (best similarity=0.28, cer=0.02, speech_s=4.1: low_similarity)"`` from ``best_rejected``."""
    best = best_rejected(takes)
    if best is None:
        return "no usable take"

    def shown(key: str, digits: int) -> str:
        value = _metric(best, key)
        return f"{value:.{digits}f}" if value is not None else str(best.get(key))

    why = take_floor_failures(best, min_similarity=min_similarity, max_cer=max_cer, min_speech_s=min_speech_s,
                              max_speech_s=max_speech_s)
    return (f"no take met quality floor (best similarity={shown('similarity', 2)}, cer={shown('cer', 2)}, "
            f"speech_s={shown('speech_s', 1)}{': ' + ', '.join(why) if why else ''})")


def rejected_stats(take: Mapping[str, Any] | None, *, min_similarity: float | None = MIN_SIMILARITY,
                   max_cer: float | None = HARD_MAX_CER, min_speech_s: float | None = HARD_MIN_SPEECH_S,
                   max_speech_s: float | None = HARD_MAX_SPEECH_S) -> dict[str, Any]:
    """The scores of a rejected take for a failure entry (``best_rejected``): ``{"best_similarity", "best_cer",
    "best_speech_s", "floor_failures"}`` (only the finite ones), empty for None."""
    if take is None:
        return {}
    stats = {f"best_{key}": value for key in ("similarity", "cer", "speech_s")
             if (value := _metric(take, key)) is not None}
    return {**stats, "floor_failures": take_floor_failures(take, min_similarity=min_similarity, max_cer=max_cer,
                                                           min_speech_s=min_speech_s, max_speech_s=max_speech_s)}


def take_rank(take: dict[str, Any], manner_weight: float = MANNER_WEIGHT, use_manner: bool = True) -> float:
    """Rank of a take inside the gates: ``similarity + manner_weight * manner_similarity`` (only the similarity
    when ``use_manner`` is off or the take has no ``manner_similarity``)."""
    bonus = take.get("manner_similarity") if use_manner else None
    return float(take["similarity"]) + (manner_weight * float(bonus) if bonus is not None else 0.0)


def _best_ranked(takes: list[dict[str, Any]], manner_weight: float) -> dict[str, Any]:
    """Of ``takes`` (not empty) the best by ``take_rank``, the ones without ``audio_flags`` first; the manner bonus
    counts only when every take of that group has ``manner_similarity``."""
    group = [t for t in takes if not t.get("audio_flags")] or takes
    use_manner = all(t.get("manner_similarity") is not None for t in group)
    return max(group, key=lambda t: take_rank(t, manner_weight, use_manner))


def select_take(takes: list[dict[str, Any]], manner_weight: float = MANNER_WEIGHT, *,
                min_similarity: float | None = MIN_SIMILARITY, max_cer: float | None = HARD_MAX_CER,
                min_speech_s: float | None = HARD_MIN_SPEECH_S,
                max_speech_s: float | None = HARD_MAX_SPEECH_S) -> dict[str, Any] | None:
    """The best take: within the error and length gates with the best rank (``take_rank``), else the fewest errors.

    A take is ``{"cer", "speech_s", "similarity", "audio_flags"?, "manner_similarity"?, ...}``. Takes under the hard
    quality floor (``take_floor_failures``: another voice, garbled, collapsed or looping) are never picked: None when
    no take passes it (or there are none). Inside the gates the takes without ``audio_flags`` (acoustic defects worth
    avoiding) go first, a flagged one is taken only when all are flagged. The manner bonus counts only when every take
    of that group has ``manner_similarity`` (else the pick is by similarity alone, as before). Without a take inside
    the gates: a take within ``MAX_CER`` (only its length is outside the clean gates, e.g. a short prompt's 2 s) by the
    same ranking, else the fewest errors, a take without defects, then the most similar."""
    usable = [t for t in takes if not take_floor_failures(t, min_similarity=min_similarity, max_cer=max_cer,
                                                          min_speech_s=min_speech_s, max_speech_s=max_speech_s)]
    if not usable:
        return None
    ok = [t for t in usable if t["cer"] <= MAX_CER and MIN_SPEECH_S <= t["speech_s"] <= MAX_SPEECH_S]
    if ok:
        return _best_ranked(ok, manner_weight)
    accurate = [t for t in usable if t["cer"] <= MAX_CER]
    if accurate:
        return _best_ranked(accurate, manner_weight)
    return min(usable, key=lambda t: (t["cer"], bool(t.get("audio_flags")), -t["similarity"]))


def finish(wav: np.ndarray, rate: int = RATE) -> np.ndarray:
    """A reference clip's last touches (as voice_bank): 50 ms fade in, 100 ms fade out, 1 s of silence at the end."""
    wav = np.array(wav, dtype=np.float32)
    fade = int(0.05 * rate)
    wav[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)[:len(wav)]
    wav[-2 * fade:] *= np.linspace(1, 0, 2 * fade, dtype=np.float32)[-len(wav):]
    return np.concatenate([wav, np.zeros(rate, dtype=np.float32)])


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[а-яё]+", text.lower().replace("ё", "е")))


def cer(reference: str, heard: str) -> float:
    """Character error rate of the heard text against the reference (letters only, ё = е)."""
    a, b = _norm(reference), _norm(heard)
    row = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return float(row[len(b)] / max(len(a), 1))


def _windows(audio: np.ndarray, size: int = 16_000, hop: int = 8_000) -> np.ndarray:
    if len(audio) < size:
        audio = np.pad(audio, (0, size - len(audio)))
    return np.stack([audio[i:i + size] for i in range(0, len(audio) - size + 1, hop)])


def _read_mono(path: Path, rate: int) -> np.ndarray:
    import librosa
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32")
    wav = wav.mean(axis=1) if wav.ndim > 1 else wav
    return librosa.resample(wav, orig_sr=sr, target_sr=rate) if sr != rate else wav


def run_worker(items: list[dict[str, Any]], tmp: Path) -> list[dict[str, Any]]:
    """Make the takes in ``xvoice_env`` (``voiceover.xvoice_worker``, one model load); return its per-item results."""
    python = REPO_ROOT / ENV_WORKERS["xvoice"].env / "bin" / "python"
    repo = (REPO_ROOT / "models" / "X-Voice").resolve()
    if not python.exists() or not repo.is_dir():
        raise SystemExit("xvoice_env or models/X-Voice missing: create them with `bash scripts/setup_envs.sh xvoice`")
    job, out, log_path = tmp / "job.json", tmp / "results.json", tmp / "worker.log"
    job.write_text(json.dumps({"xvoice_repo": str(repo), "items": items}, ensure_ascii=False), encoding="utf-8")
    launch_worker(ENV_WORKERS["xvoice"], [str(job), str(out)], log_path, python=python, cwd=repo)
    return json.loads(out.read_text(encoding="utf-8"))


def score_take(path: Path, text: str, recognizer: Any, embed: Any, reference_print: np.ndarray,
               en_manner: dict[str, float] | None = None, source_lang: str = "en") -> dict[str, Any] | None:
    """Trim, hear and compare one take; ``{"cer", "speech_s", "similarity", "audio" (24 kHz speech), "cut_s",
    "audio_flags", "manner"}`` (``audio_flags``: the acoustic defects worth avoiding found in the trimmed speech;
    ``manner``: ``stt.ref_quality.measure_speech_manner`` of it). With ``en_manner`` (the English clip's manner) also
    ``manner_similarity`` (0..1); its tempo part assumes ``RU_TEMPO_RATIO``, measured on English clips, so for another
    ``source_lang`` (any case, ``"EN"`` is English) the tempo is left out."""
    import librosa

    from voiceover.audio_quality import check_audio_quality
    from voiceover.speech_check import leading_extra

    source_lang = normal_lang(source_lang)
    wav = _read_mono(path, RATE)
    if not np.isfinite(wav).all():  # a broken take (NaN from the model) is dropped, not trimmed
        return None
    speech, _ = librosa.effects.trim(wav, top_db=40)
    if len(speech) < RATE // 2:
        return None
    heard, words = recognizer(speech, RATE)
    error, cut = cer(text, heard), 0.0
    start = leading_extra(text, words)
    if start is not None and start > 0.15:  # the end of the English reference spoken before the line
        trial = speech[int(max(0.0, start - 0.05) * RATE):]
        trial_error = cer(text, recognizer(trial, RATE)[0])
        if trial_error < error:
            speech, error, cut = trial, trial_error, max(0.0, start - 0.05)
    speech16 = librosa.resample(speech, orig_sr=RATE, target_sr=16_000)
    vector = embed.batch(_windows(speech16)).mean(axis=0)
    manner = measure_speech_manner(speech16, 16_000, text)
    tempo_ratio = RU_TEMPO_RATIO if source_lang == "en" else None
    return {"cer": round(error, 4), "speech_s": round(len(speech) / RATE, 2), "cut_s": round(cut, 2),
            "similarity": round(float(vector @ reference_print / np.linalg.norm(vector)), 4), "audio": speech,
            "audio_flags": check_audio_quality(speech, RATE).retry_flags, "manner": manner,
            **({"manner_similarity": manner_similarity(en_manner, manner, tempo_ratio)}
               if en_manner is not None else {})}


def normal_lang(source_lang: str | None) -> str:
    """A source language as the code compares it: lower case, no spaces, ``"en"`` when not given."""
    return (source_lang or "en").strip().lower() or "en"


def translated_episodes(season_dir: Path, ref: Mapping[str, Any]) -> list[str]:
    """The episodes of a reference clip (``ref_episodes``) that have a ``subs.ru.json`` in the season, sorted."""
    return sorted(name for name in ref_episodes(ref) if (season_dir / name / "subs.ru.json").is_file())


def clip_id(wav: Path, ref: dict[str, Any], source_lang: str = "en", season_dir: Path | None = None) -> dict[str, Any]:
    """Identity of an English clip: its episode and span plus a hash of the wav (voice_bank may replace it in place).
    Also the person's clean centroid (``centroid_sha1`` of the reference, when it has one) and a non-English
    ``source_lang``: a sample made for another centroid or scored as English speech is stale. For a clip stitched
    across episodes (``piece_sources``) with ``season_dir`` also ``text_episodes``, its episodes translated so far: the
    sample's text grows when another one is translated. Without them the identity is the same as before."""
    digest = hashlib.sha256(wav.read_bytes()).hexdigest()[:12] if wav.is_file() else ""
    source_lang = normal_lang(source_lang)
    return {"episode": ref.get("episode"), "start": ref.get("start"), "end": ref.get("end"), "sha": digest,
            **({"centroid_sha1": ref["centroid_sha1"]} if ref.get("centroid_sha1") else {}),
            **({"source_lang": source_lang} if source_lang != "en" else {}),
            **({"text_episodes": translated_episodes(season_dir, ref)}
               if season_dir is not None and ref.get("piece_sources") else {})}


def season_bank(references: Path) -> Any:
    """The season's voice bank beside its references folder (``<Season>.voices.json`` next to
    ``<Season>.references``), None when the folder is named otherwise or the bank is missing or unreadable."""
    from stt.voice_bank import VoiceBank

    if not references.name.endswith(".references"):
        return None
    path = references.parent / f"{references.name.removesuffix('.references')}.voices.json"
    if not path.is_file():
        return None
    try:
        return VoiceBank.load(path)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        log.warning("%s: not read (%s): the takes are compared with the English clips", path.name, error)
        return None


def bank_centroid(bank: Any, ref: Mapping[str, Any], model: str = SIMILARITY_MODEL) -> np.ndarray | None:
    """The clean cloning centroid of a reference's person from the bank's prints of ``model``'s space (as
    ``stt.voice_bank.export_references`` makes it: weights by speech, one scene per episode); None without a bank
    or such prints."""
    from stt.voice_bank import print_model

    if bank is None:
        return None
    try:
        key = str(ref.get("name") or ref.get("identity") or "")
        mine = [p for p in bank.person_entries(ref.get("person_id"), key)
                if print_model(p) == model and p.get("embedding")]
        if not mine:
            return None
        centroid, _ = clean_cloning_centroid(
            [np.asarray(p["embedding"], dtype=np.float64) for p in mine],
            weights=[max(1.0, float(p.get("speech_s") or 0.0)) for p in mine],
            scenes=[str(p.get("episode") or "") for p in mine])
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        log.warning("%s: no centroid from the voice bank (%s)", ref.get("name") or ref.get("wav"), error)
        return None
    centroid = np.asarray(centroid, dtype=np.float64)
    norm = float(np.linalg.norm(centroid))
    return centroid / norm if np.isfinite(centroid).all() and norm > 0 else None


def make_samples(references: Path, takes: int = 6, only: list[str] | None = None, force: bool = False,
                 device: str = "cuda", season_dir: Path | None = None, source_lang: str = "en") -> dict[str, Any]:
    """Make the Russian samples of the references folder; return (and write) the ``ru_samples.json`` content.

    ``season_dir`` holds the episode folders with ``subs.ru.json`` (default: the parent of ``references``); the
    outputs always go next to ``references``. ``source_lang`` is the language of the clips (``show.source_lang``,
    any case). The takes are compared with the person's clean centroid from the season's voice bank when it is there
    (``season_bank``, ``bank_centroid``), else with the English clip."""
    import librosa
    import soundfile as sf

    source_lang = normal_lang(source_lang)
    season = (season_dir or references.resolve().parent)
    refs = load_json(references / "references.json")
    index_path = references / INDEX
    index: dict[str, Any] = load_json(index_path) if index_path.exists() else {}
    wanted = {n.lower() for n in only or []}
    changed = False  # the index is rewritten only then: the dub stage watches its time

    def save() -> None:
        write_text_atomic(index_path, json.dumps(index, ensure_ascii=False, indent=1) + "\n")

    def unlink_sample(stem: str) -> None:
        for old in (references / f"{stem}.ru.wav", references / f"{stem}.ru.txt"):
            old.unlink(missing_ok=True)

    def fail(stem: str, clip: dict[str, Any], reason: str, **extra: Any) -> None:
        nonlocal changed
        unlink_sample(stem)  # never leave an invalid/stale .ru.wav behind when failed (episode_vo checks file existence)
        index[stem] = {"failed": reason, "clip": clip, "tried_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       **({"person_id": person[stem]} if person.get(stem) else {}), **extra}
        changed = True
        log.warning("%s: %s, remembered (--force or --only tries again)", stem, reason)

    todo: list[tuple[dict[str, Any], str, str, dict[str, Any]]] = []  # (reference, stem, text, clip id)
    person: dict[str, str] = {}  # stem -> the clip's permanent person id (stt.voice_bank), when it has one
    subs_cache: dict[str, list[dict[str, Any]] | None] = {}  # episode -> its subs.ru.json rows
    lang: dict[str, Any] = {} if source_lang == "en" else {"source_lang": source_lang}
    for ref in refs:
        stem = Path(ref["wav"]).stem
        if ref.get("person_id"):
            person[stem] = str(ref["person_id"])
        if wanted and not wanted & {str(ref.get("name") or "").lower(), stem.lower(),
                                    str(ref.get("person_id") or "").lower(), str(ref.get("identity") or "").lower()}:
            continue
        clip = clip_id(references / ref["wav"], ref, source_lang, season)  # a stitched clip: + translated episodes
        entry = index.get(stem) or {}
        explicit = force or bool(wanted)
        sample = references / f"{stem}.ru.wav"
        if not explicit:
            if entry.get("failed") and entry.get("clip") == clip \
                    and entry.get("floor_version", FLOOR_VERSION) == FLOOR_VERSION:  # another floor: tried again
                unlink_sample(stem)
                log.info("%s: failed before (%s), skipped", stem, entry["failed"])
                continue
            current = not entry.get("clip") or entry["clip"] == clip  # an entry without a clip id is taken as current
            floor = take_floor_failures(entry, require_metrics=False)  # only the scores the entry has are checked
            if sample.exists() and not entry.get("failed") and current and not floor:
                log.info("%s: the Russian sample exists, kept", stem)
                continue
            if sample.exists() and not entry.get("failed") and current:
                unlink_sample(stem)  # drop known below-floor audio immediately so early returns cannot leave it usable
                log.warning("%s: the Russian sample is under the quality floor (%s), removed and made again", stem,
                            ", ".join(floor))
            elif sample.exists():
                log.info("%s: the English clip changed, the sample is made again", stem)
        here = [name for name in ref_episodes(ref) if (season / name).is_dir()]  # a stitched clip has several
        if not here:
            fail(stem, clip, "clip from another season")
            continue
        if not any((season / name / "subs.ru.json").exists() for name in here):
            log.warning("%s: no %s, skipped", stem, season / here[0] / "subs.ru.json")
            continue
        text = russian_text_for_ref(season, ref, subs_cache)
        if not text:
            waiting = [name for name in here if not (season / name / "subs.ru.json").is_file()]
            if ref.get("piece_sources") and waiting:  # the text may come with the translation of the other episodes
                log.warning("%s: no Russian rows yet, %s not translated: skipped until then", stem, ", ".join(waiting))
                continue
            fail(stem, clip, f"no Russian rows over the clip {ref['start']:.1f}-{ref['end']:.1f} s")
            continue
        todo.append((ref, stem, text, clip))
    if changed:
        save()
    if not todo:
        log.info("nothing to make")
        return index
    started = time.monotonic()
    made = 0
    with tempfile.TemporaryDirectory(dir=references) as tmp_name:
        tmp = Path(tmp_name)
        items = [{"ref_wav": str((references / ref["wav"]).resolve()), "text": text,
                  "out_wav": str(tmp / f"{stem}_{seed}.wav"), "seed": seed}
                 for ref, stem, text, _ in todo for seed in range(takes)]
        for result in run_worker(items, tmp):
            if result.get("error"):
                log.warning("%s: %s", Path(result["out_wav"]).name, result["error"])
        from stt.refine_speakers import make_embedder
        from voiceover.speech_check import Recognizer

        recognizer, embed = Recognizer(device), make_embedder(SIMILARITY_MODEL, device)
        bank = season_bank(references.resolve())  # read once; None: the English clip is the voice to compare with
        for ref, stem, text, clip in todo:
            english, _ = librosa.effects.trim(_read_mono(references / ref["wav"], 16_000), top_db=40)
            reference_print = bank_centroid(bank, ref)  # the voice the English clip itself was chosen for
            if reference_print is None:
                reference_print = embed.batch(_windows(english)).mean(axis=0)
                reference_print = reference_print / np.linalg.norm(reference_print)
            # the syllable count is English: another language gets no text, hence no tempo
            en_manner = measure_speech_manner(english, 16_000, str(ref.get("text") or "") if source_lang == "en" else "")
            scored: list[dict[str, Any]] = []
            for seed in range(takes):
                path = tmp / f"{stem}_{seed}.wav"
                if path.exists() and (one := score_take(path, text, recognizer, embed, reference_print, en_manner,
                                                           **lang)):
                    scored.append({"take": seed, **one})
            best = select_take(scored)
            if best is None:  # no take, or none over the quality floor
                for old in (references / f"{stem}.ru.wav", references / f"{stem}.ru.txt"):
                    old.unlink(missing_ok=True)  # a sample of another clip would clone the wrong person
                fail(stem, clip, floor_failure_reason(scored), takes=len(scored), floor_version=FLOOR_VERSION,
                     **rejected_stats(best_rejected(scored)))
                save()
                continue
            weak = degraded_reasons(best)
            sf.write(str(references / f"{stem}.ru.wav"), finish(best.pop("audio")), RATE, subtype="PCM_16")
            write_text_atomic(references / f"{stem}.ru.txt", text + "\n")
            index[stem] = {"text": text, "take": best["take"], "cer": best["cer"], "similarity": best["similarity"],
                           "speech_s": best["speech_s"], "episode": ref.get("episode"), "clip": clip,
                           **({"person_id": ref["person_id"]} if ref.get("person_id") else {}),
                           "made_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                           **({"manner_similarity": best["manner_similarity"]}
                              if best.get("manner_similarity") is not None else {}),
                           **({"audio_flags": best["audio_flags"]} if best.get("audio_flags") else {}),
                           **({"degraded": True, "degraded_reasons": weak} if weak else {})}
            if weak:
                log.warning("%s: no clean take, a degraded one is kept (%s)", stem, ", ".join(weak))
            made += 1
            log.info("%s: take %d, CER %.1f%%, similarity %.3f, %.1f s: %s", stem, best["take"], 100 * best["cer"],
                     best["similarity"], best["speech_s"], text)
            # after every person: a crash later in the run must not leave samples without their entry
            save()
    log.info("%d samples made in %d s", made, round(time.monotonic() - started))
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("references", type=Path, help="the season's <Season>.references folder")
    parser.add_argument("--takes", type=int, default=6, help="takes per person (seeds 0..n-1)")
    parser.add_argument("--only", nargs="+",
                        help="make only these people (name, person id, identity or file stem); remakes existing ones")
    parser.add_argument("--force", action="store_true", help="make samples that exist again")
    parser.add_argument("--season-dir", type=Path, help="folder of the episode folders with subs.ru.json "
                        "(default: the parent of the references folder)")
    parser.add_argument("--source-lang", default="en", type=normal_lang,
                        help="language of the original speech (show.source_lang; any case)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    make_samples(args.references, args.takes, args.only, args.force, args.device, args.season_dir, args.source_lang)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
