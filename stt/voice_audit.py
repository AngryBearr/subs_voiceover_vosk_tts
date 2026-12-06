"""Voice-quality guardrail of a dubbed episode: which voice every line got and how well it fits the speaker.

A read-only evaluator over ``dub.ru.f5.json`` of an episode folder (old episodes without ``voice_assignment`` and
new ones with it). One voice-print space is used for everything, ``resnet293-ft`` (``stt.line_prints``):

1. **Categories**: every voiced line is a bank clone, the episode's own voice, a sub-cluster, a reassigned line, a
   donor twin, a stand-in, ... or a TeraTTS voice (with the reason it fell back to TeraTTS; old and new lines are
   counted the same way: ``canonical_teratts_reason``).
2. **Cosine**: similarity of a line's print to the print of the cloned voice it was given. For an X-Voice Russian sample
   (``<stem>.ru.wav``) the original-language clip beside it (``<stem>.wav``) is embedded: both sides of the cosine
   are then the person's real voice.
3. **Gender**: p(female) of the line (the logistic classifier of ``stt.line_gender`` on the same prints) against the
   gender of the chosen voice.
4. **Hidden errors of built own voices**: speakers whose prompt was built but a part of their speech was dropped as
   another voice, or whose lines are far from the prompt.
5. **Mixed clusters** (``inband_audit``): the phone-band cosine of the two halves of a mixed / unknown speaker
   (``stt.cluster_split``).
6. **gender_by_voice lines**: whose voice a flipped line most likely is (a preview of the planned reassignment).

Nothing is written into the episode folder when ``cache_dir`` is given: the line prints then live in
``<cache_dir>/<episode name>.<path hash>/`` (``line_prints.audit.resnet293-ft.npz``: the audit's own cache).

    subs_env/bin/python -m stt.voice_audit <episode dir> [...] [--cache-dir DIR] [--device cuda|cpu]
        [--inband-audit] [--out report.json] [--markdown report.md]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from stt.line_prints import LinePrintCache, cache_model_key
from stt.runner import load_json
from utils.atomic_io import write_text_atomic

log = logging.getLogger("stt.voice_audit")

MODEL = "resnet293-ft"
CACHE_KEY = "audit." + MODEL  # the audit's own line-print cache: its crop settings are not the pipeline's
RATE = 16_000  # audio.wav
MAX_S = 6.0  # a line is embedded on at most this much audio (centre crop, as the gender classifier was trained)
MIN_S = 0.5  # shorter lines get no print
PAD_S = 1.0  # a shorter piece is repeated up to this length for the embedder
LOW_COS = 0.45  # a line less similar to its voice than this is likely another person (own_voice.MIN_COSINE)
TERATTS = "teratts:"
CATEGORIES = ("bank", "own", "subcluster", "reassign", "donor_twin", "host", "standin", "manual", "neutral",
              "generic", "teratts")
GUARDRAIL = ("bank", "own", "subcluster", "reassign", "donor_twin")  # cloned voices the cosine is reported for
TERATTS_REASONS = ("mixed_cluster", "unknown_gender", "gender_by_voice", "gender_changed", "standin_pool",
                   "short_or_noisy", "neutral", "generic_teratts")
MANUAL_SPEAKER = "manual_speaker:"  # stt.dub: prefix of the reason of a line whose speaker was fixed by hand
OWN_VOICE_FAILED = "own_voice_failed:"  # stt.episode_vo: prefix of "no own voice, because <own_voice reason>"
_CANONICAL_REASONS = {
    "fill_neutral": "neutral", "on_screen_neutral": "neutral", "neutral": "neutral",
    "gender_changed_generic": "gender_changed", "gender_changed": "gender_changed",
    "gender_by_voice": "gender_by_voice",
    "standin_pool": "standin_pool", "speaker_voice_teratts": "standin_pool",
    "unknown_gender": "unknown_gender",
    "no_speaker_voice": "generic_teratts", "own_voice_disabled": "generic_teratts",
    "generic_teratts": "generic_teratts",
    "mixed_cluster_tail": "mixed_cluster",  # stt.voice_split: a line of a split speaker's voice too short to clone
}
GENDER_THRESHOLDS = {"confident_085": 0.85, "strict_090": 0.90}
HIDDEN_DROPPED_S = 2.0  # a built own voice with this much speech dropped as another voice is listed
HIDDEN_LOW_COS_CUES = 2  # ... or with this many lines far from the prompt
MIXED_BUILT_DROPPED_S = 3.0  # a built own voice is a mixed-cluster candidate from this much dropped speech
INBAND_PASS = 0.55  # cluster_split.INBAND_SPLIT_MAX_COS
SCENE_S = 90.0  # a speaker with another line this close is "in the scene"
SCENE_BONUS = 0.04
FALSE_FLIP_MARGIN = 0.10
FALSE_FLIP_MIN_COS = 0.45  # a flipped line is "the speaker's own voice" only when it is at least this like them
FALSE_FLIP_MIN_S = 0.5  # ... and long enough for its print to mean something
CENTROID_MIN_CUES = 2  # a speaker's print is taken from their lines of the episode from this many clean lines
HERO_MIN_COS = 0.72
HERO_MARGIN = 0.08
HERO_MIN_S = 0.8

Embed = Callable[[np.ndarray], np.ndarray]  # 16 kHz mono audio -> a voice print
GenderScorer = Callable[[np.ndarray], np.ndarray]  # unit prints (n, d) -> p(female) (n,)
_HASH = re.compile(r"[0-9a-fA-F]{6,64}")
_FEMALE_NAME = re.compile(r"(?:^|[^a-z])(?:female|f)(?:[^a-z]|$)")
_MALE_NAME = re.compile(r"(?:^|[^a-z])(?:male|m)(?:[^a-z]|$)")


# ---------------------------------------------------------------------------------------------------------------------
# small helpers


def voice_path(voice: object) -> str:
    """The file path of a line voice with forward slashes: no ``ref:`` prefix, no ``#<hash>`` tail."""
    text = str(voice or "").replace("\\", "/")
    if text.startswith("ref:"):
        text = text[4:]
    return text.split("#", 1)[0]


def voice_hash(voice: object) -> str | None:
    """The ``#<hash>`` tail of a line voice (``voiceover.engine_f5.voice_id``), None when it has none."""
    text = str(voice or "")
    if "#" not in text or text.startswith(TERATTS):
        return None
    tail = text.rsplit("#", 1)[1].strip()
    return tail.lower() if _HASH.fullmatch(tail) else None


def clip_stem(path: object) -> str:
    """A clip's file name without ``.ru.wav`` / ``.wav``: ``"J.T. Thomas.ru.wav"`` -> ``"J.T. Thomas"``."""
    name = PurePosixPath(voice_path(path)).name
    lower = name.lower()
    for tail in (".ru.wav", ".wav"):
        if lower.endswith(tail):
            return name[:-len(tail)]
    return PurePosixPath(name).stem


def _duration_ms(cue: Mapping[str, Any]) -> int:
    try:
        return max(0, int(cue["end"]) - int(cue["start"]))
    except (KeyError, TypeError, ValueError):
        return 0


def _is_voiced(cue: Mapping[str, Any]) -> bool:
    text = cue.get("text")
    joined = " ".join(text) if isinstance(text, list) else str(text or "")
    return bool(str(cue.get("voice") or "").strip()) and bool(joined.strip())


def _is_neutral(cue: Mapping[str, Any]) -> bool:
    """Filled, on-screen and caption lines: nobody's own voice is expected there. A line with ``voice_assignment``
    says so itself (``kind == "neutral"``: a filled line voiced as its speaker is not neutral); the marks of the
    line decide only for old lines without it."""
    assignment = cue.get("voice_assignment")
    if isinstance(assignment, Mapping) and assignment.get("kind"):
        return str(assignment["kind"]) == "neutral"
    return bool(cue.get("fill") or cue.get("on_screen") or cue.get("ocr"))


def _unit(vector: np.ndarray) -> np.ndarray | None:
    v = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(v)) if v.size and np.all(np.isfinite(v)) else 0.0
    return v / norm if norm > 1e-9 else None


def _cos(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None or a.shape != b.shape:
        return None
    return float(np.clip(a @ b, -1.0, 1.0))


def _r(value: float | None, digits: int = 4) -> float | None:
    """``value`` rounded for the report; None for a missing or non-finite one (JSON has no NaN / Infinity)."""
    if value is None:
        return None
    number = float(value)
    return round(number, digits) if math.isfinite(number) else None


def _finite(value: object) -> float | None:
    """``value`` as a finite float, else None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def person_now(card: Mapping[str, Any] | None) -> dict[str, str]:
    """Who a speaker is now, as ``own_voice.speaker_person`` reads it from the card."""
    return {k: str(card[k]) for k in ("person_id", "name", "identity", "label_ru") if card and card.get(k)}


def person_key(sid: str, card: Mapping[str, Any] | None) -> str:
    """One key per person: the person id, else the lower-case name, else the local speaker id."""
    card = card or {}
    return str(card.get("person_id") or "").strip() or str(card.get("name") or "").strip().lower() or sid


def _share(part: float, whole: float) -> float | None:
    return round(part / whole, 4) if whole > 0 else None


def _optional_json(path: Path) -> Any:
    try:
        return load_json(path) if path.is_file() else None
    except (OSError, ValueError) as exc:
        log.warning("%s is unreadable (%s)", path, exc)
        return None


def _pad(piece: np.ndarray) -> np.ndarray:
    """A piece shorter than ``PAD_S`` repeated up to it (``own_voice.embed_spans`` does the same)."""
    need = int(PAD_S * RATE)
    piece = np.asarray(piece, dtype=np.float32)
    if 0 < len(piece) < need:
        piece = np.tile(piece, int(np.ceil(need / len(piece))))[:need]
    return piece


# ---------------------------------------------------------------------------------------------------------------------
# 1. categories


def _skip_reason(text: object) -> str:
    """``own_voice/report.json`` reason of a skipped speaker as a TeraTTS reason."""
    reason = str(text or "").strip().lower()
    if "mixed" in reason or "do not agree" in reason:
        return "mixed_cluster"
    if reason.startswith("only") or "only " in reason or "no clean speech" in reason \
            or "no range long enough" in reason:
        return "short_or_noisy"
    return "own_voice_skipped"


def canonical_teratts_reason(reason: object) -> str:
    """One name per cause of a TeraTTS line, whichever way the line was written: the reasons of ``voice_assignment``
    (``stt.dub``, ``stt.episode_vo``) and the ones inferred for old lines land on the same ``TERATTS_REASONS``.
    An unknown reason is returned as it is."""
    text = str(reason or "").strip()
    if text.startswith(MANUAL_SPEAKER):
        text = text[len(MANUAL_SPEAKER):].strip()
    if text.startswith(OWN_VOICE_FAILED):
        return _skip_reason(text[len(OWN_VOICE_FAILED):])
    return _CANONICAL_REASONS.get(text, text)


def _in_standins(card: Mapping[str, Any] | None, standins: Mapping[str, Any] | None) -> bool:
    if not card or not standins:
        return False
    from stt.voice_bank import find_standin

    try:
        return find_standin({str(k): dict(v) for k, v in standins.items() if isinstance(v, Mapping)}, dict(card)) \
            is not None
    except Exception as exc:  # a malformed standins.json must not stop the audit
        log.debug("standins lookup failed: %s", exc)
        return False


def classify_cue_voice(cue: Mapping[str, Any], speakers_by_id: Mapping[str, Mapping[str, Any]] | None = None,
                       own_voice_report: Mapping[str, Mapping[str, Any]] | None = None,
                       standins: Mapping[str, Any] | None = None,
                       standin_pool: Collection[str] | None = None) -> dict[str, Any]:
    """What kind of voice a line got: ``{"category", "is_teratts", "assignment_kind", "reason", "source_id"}``.

    ``category`` is one of ``CATEGORIES``. A line with ``voice_assignment`` (new episodes) is read from it; an old
    line is inferred from its voice path, its marks, the speaker's card (``speakers_by_id``), the speakers of
    ``own_voice/report.json`` (``own_voice_report``) and the season's ``standins.json`` (``standins``).
    ``standin_pool``: the configured pool's voices, when known. Every TeraTTS line is of the category ``"teratts"``
    (old and new lines alike; ``assignment_kind`` keeps the kind that was written), and ``reason`` is the raw reason:
    ``canonical_teratts_reason`` brings both spellings to one."""
    voice = str(cue.get("voice") or "")
    is_teratts = voice.startswith(TERATTS)
    speaker = str(cue.get("speaker") or "")
    assignment = cue.get("voice_assignment")
    if isinstance(assignment, Mapping) and assignment.get("kind"):
        kind = str(assignment["kind"])
        reason = assignment.get("reason")
        category = "teratts" if is_teratts else kind if kind in CATEGORIES else "generic"
        return {"category": category, "is_teratts": is_teratts, "assignment_kind": kind,
                "reason": None if reason is None else str(reason), "source_id": assignment.get("source_id")}

    card = (speakers_by_id or {}).get(speaker)
    if is_teratts:
        own = (own_voice_report or {}).get(speaker)
        named = bool(str((card or {}).get("name") or "").strip())
        if cue.get("gender_changed"):
            reason = "gender_changed"
        elif cue.get("gender_by_voice"):
            reason = "gender_by_voice"
        elif _is_neutral(cue):
            reason = "neutral"
        elif isinstance(own, Mapping) and own.get("status") == "skipped":
            reason = _skip_reason(own.get("reason"))
        elif card is not None and card.get("gender") == "unknown":
            reason = "unknown_gender"
        elif _in_standins(card, standins) or (named and (voice in standin_pool if standin_pool is not None
                                                         else standins is None)):
            reason = "standin_pool"
        else:
            reason = "generic_teratts"
        return {"category": "teratts", "is_teratts": True, "assignment_kind": "teratts", "reason": reason,
                "source_id": speaker or None}

    parts = PurePosixPath(voice_path(voice)).parts[:-1]  # the folders: a clip named "own_voice.wav" is a bank clip
    stem = clip_stem(voice)
    if "own_voice" in parts:
        kind = "subcluster" if "@" in stem else "own"
        source: str | None = stem
    elif "espeech_donors" in parts or voice.startswith("ref:"):
        kind, source = "donor_twin", stem
    elif "fallback_voices" in parts:
        kind, source = "generic", None
    else:
        kind, source = "bank", stem or None
    return {"category": kind, "is_teratts": False, "assignment_kind": kind, "reason": None, "source_id": source}


def crowd_counts(crowd: object) -> dict[str, int]:
    """Groups, voices and TeraTTS voices of ``crowd.f5.json``."""
    groups = [g for g in crowd if isinstance(g, Mapping)] if isinstance(crowd, list) else []
    voices = [str(v) for g in groups for v in (g.get("voices") or [])]
    return {"groups": len(groups), "crowd_groups": sum(1 for g in groups if g.get("crowd")), "voices": len(voices),
            "teratts_voices": sum(1 for v in voices if v.startswith(TERATTS))}


def _filename_gender(voice: str) -> str | None:
    """The gender a clip's file name states (``fallback_female_vosk49``, ``f_03``, ``male-2``), None when none."""
    stem = clip_stem(voice).lower()
    if _FEMALE_NAME.search(stem):
        return "female"
    return "male" if _MALE_NAME.search(stem) else None


def voice_gender(cue: Mapping[str, Any], card: Mapping[str, Any] | None = None, *,
                 speakers_by_id: Mapping[str, Mapping[str, Any]] | None = None, assignment_kind: str | None = None,
                 source_id: object = None) -> str | None:
    """The gender of the voice a line is spoken with (``"female"``, ``"male"`` or None when unknown).

    ``card``: the card of the line's speaker. ``assignment_kind`` / ``source_id`` (``classify_cue_voice``) say whose
    voice it is: a ``voice_gender`` the line's ``voice_assignment`` records comes first (a part of a split mixed
    speaker, ``subcluster`` / ``reassign`` of ``stt.voice_split``, and a ``gender_by_voice`` line that kept its
    speaker's own voice or took a lead's, ``stt.gender_resolve``: not the flipped gender of the line); a reassigned
    line has the voice of the lead ``hero_speaker`` / ``source_id`` (a speaker id of ``speakers_by_id``, else a
    card's ``person_id``, ``name`` or ``label_ru``), a ``subcluster`` line the own clone of one voice of a mixed cluster (never the cluster card's
    gender: None when not recorded), a neutral, generic or donor clip is nobody's own voice (its file name, else the
    line's gender, tells), any other clip is the speaker's own unless the line's gender was changed."""
    assignment = cue.get("voice_assignment")
    assignment = assignment if isinstance(assignment, Mapping) else {}
    if assignment.get("voice_gender") in ("female", "male"):
        return str(assignment["voice_gender"])
    voice = str(cue.get("voice") or "")
    if voice.startswith(TERATTS):
        return "female" if "ru_f" in voice else "male" if "ru_m" in voice else None
    if "fallback_female" in voice:
        return "female"
    if "fallback_male" in voice:
        return "male"
    own_gender = cue.get("gender") if cue.get("gender") in ("female", "male") else None
    if assignment_kind == "subcluster":
        return None  # the clone of one voice of a mixed cluster: the cluster's card says nothing about it
    if assignment_kind == "reassign":
        target = _lead_gender(speakers_by_id or {}, assignment.get("hero_speaker"), source_id)
        return target if target in ("female", "male") else own_gender
    if assignment_kind in ("neutral", "generic", "donor_twin"):
        return _filename_gender(voice) or own_gender
    if voice and not cue.get("gender_by_voice") and not cue.get("gender_changed"):  # the speaker's own voice
        speaker_gender = (card or {}).get("gender")
        return speaker_gender if speaker_gender in ("female", "male") else own_gender
    return own_gender


def _lead_gender(speakers_by_id: Mapping[str, Mapping[str, Any]], hero_speaker: object,
                 source_id: object) -> str | None:
    """The card gender of the lead whose voice a reassigned line has: by ``hero_speaker`` (their speaker id), else
    ``source_id`` as a speaker id, a ``person_id``, a ``name`` or a ``label_ru``; None when no card is found."""
    for sid in (hero_speaker, source_id):
        card = speakers_by_id.get(str(sid or "")) if sid else None
        if isinstance(card, Mapping):
            return card.get("gender") if card.get("gender") in ("female", "male") else None
    wanted = str(source_id or "").strip()
    if wanted:
        for card in speakers_by_id.values():
            if isinstance(card, Mapping) and any(str(card.get(k) or "").strip() == wanted
                                                 for k in ("person_id", "name", "label_ru")):
                return card.get("gender") if card.get("gender") in ("female", "male") else None
    return None


# ---------------------------------------------------------------------------------------------------------------------
# 2. prints


def model_sha256() -> str:
    """Content hash of the ``resnet293-ft`` weights this process runs (``STT_SPEAKER_CHECKPOINT`` when set);
    ``"missing:resnet293-ft"`` when the weights are not on disk (never the name of a real set of weights)."""
    from stt.line_gender import VOICE_WEIGHTS
    from stt.refine_speakers import runtime_checkpoint

    path = runtime_checkpoint() or VOICE_WEIGHTS
    if not Path(path).is_file():
        return "missing:" + MODEL
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class LazyEmbedder:
    """``resnet293-ft`` loaded on the first call: an episode whose prints are all cached and that has no reference
    clips to embed does not load the model."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self._embed: Embed | None = None

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        if self._embed is None:
            from stt.refine_speakers import make_embedder

            self._embed = make_embedder(MODEL, self.device)
        return self._embed(audio)


class GenderClassifier:
    """p(female) of ``resnet293-ft`` prints: a logistic classifier (``w``, ``b``) with the settings its training
    prints were made with (``preprocessing``: ``max_s`` / ``min_s`` / ``bucket_s``, None when the file has none)."""

    def __init__(self, weights: np.ndarray, bias: float, preprocessing: Mapping[str, float | None],
                 path: Path | None = None) -> None:
        self.weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        self.bias = float(bias)
        self.preprocessing = dict(preprocessing)
        self.path = path

    def __call__(self, prints: np.ndarray) -> np.ndarray:
        x = np.asarray(prints, dtype=np.float64).reshape(-1, self.weights.shape[0])
        logits = np.clip(x @ self.weights + self.bias, -500.0, 500.0)  # exp never overflows; NaN stays NaN
        return 1.0 / (1.0 + np.exp(-logits))


def load_gender_scorer(path: Path | None = None) -> GenderClassifier:
    """The gender classifier of the prints this process makes.

    ``path`` given: that file. Else ``STT_GENDER_CLASSIFIER`` (the classifier paired with
    ``STT_SPEAKER_CHECKPOINT``), else the local pair of ``stt.line_gender``
    (``models/gender/resnet293-ft-gender.npz``, trained on prints of ``models/speaker/resnet293-ft``). A fine-tuned
    checkpoint without its own classifier is refused: the local classifier knows nothing about its prints. A file
    with ``embedding_sha256`` must name the weights in use."""
    from stt.line_gender import CLASSIFIER, runtime_classifier
    from stt.refine_speakers import runtime_checkpoint

    if path is None:
        if os.environ.get("STT_GENDER_CLASSIFIER"):
            path = runtime_classifier()
        elif runtime_checkpoint() is not None:
            raise ValueError("STT_SPEAKER_CHECKPOINT requires a paired STT_GENDER_CLASSIFIER for the voice audit")
        else:
            path = CLASSIFIER
    with np.load(path, allow_pickle=False) as data:
        weights, bias = np.asarray(data["w"], dtype=np.float64), float(data["b"])
        expected = str(data["embedding_sha256"]) if "embedding_sha256" in data.files else ""
        preprocessing = {key: _finite(float(data[key])) if key in data.files else None
                         for key in ("max_s", "min_s", "bucket_s")}
    if expected:
        actual = model_sha256()
        if expected.strip().lower() != actual.lower():
            raise ValueError(f"gender classifier {path} was trained on prints of other weights "
                             f"(embedding_sha256 {expected[:12]}, the speaker model in use is {actual[:12]})")
    if not np.all(np.isfinite(weights)) or not math.isfinite(bias):
        raise ValueError(f"gender classifier {path} has non-finite weights")
    for key, mine in (("max_s", MAX_S), ("min_s", MIN_S)):
        theirs = preprocessing[key]
        if theirs is not None and abs(theirs - mine) > 1e-6:
            log.warning("gender classifier %s was trained with %s=%s, the audit embeds lines with %s", path, key,
                        theirs, mine)
    return GenderClassifier(weights, bias, preprocessing, Path(path))


class LazyGenderScorer:
    """The gender classifier loaded on the first call: an episode with nothing to score never loads (or checks) it."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._scorer: GenderScorer | None = None

    @property
    def preprocessing(self) -> dict[str, float | None] | None:
        return getattr(self._scorer, "preprocessing", None)

    def __call__(self, prints: np.ndarray) -> np.ndarray:
        if self._scorer is None:
            self._scorer = load_gender_scorer(self.path)
        return self._scorer(prints)


def safe_p_female(scorer: GenderScorer | None, prints: np.ndarray | Sequence[np.ndarray]) -> list[float | None]:
    """p(female) of every print, None for the ones the scorer has no valid answer for (not finite, outside 0..1, or
    a result of another length than the input: then nothing is trusted)."""
    rows = np.asarray(prints, dtype=np.float64)
    count = int(rows.shape[0]) if rows.ndim >= 1 else 0
    if scorer is None or count == 0:
        return [None] * count
    scores = np.asarray(scorer(rows), dtype=np.float64).reshape(-1)
    if len(scores) != count:
        log.warning("gender scorer returned %d values for %d prints: none is used", len(scores), count)
        return [None] * count
    return [float(p) if math.isfinite(p) and 0.0 <= p <= 1.0 else None for p in scores.tolist()]


def read_mono_16k(path: Path) -> np.ndarray:
    """A WAV as 16 kHz mono float32."""
    import soundfile as sf

    audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != RATE:
        import librosa

        audio = librosa.resample(audio, orig_sr=rate, target_sr=RATE)
    return np.ascontiguousarray(audio, dtype=np.float32)


def cache_root(episode_dir: Path, cache_dir: Path | None) -> Path:
    """Where the line prints of an episode live: its folder, or its own folder under ``cache_dir`` (the episode
    folder is then never written to)."""
    if cache_dir is None:
        return episode_dir
    resolved = Path(episode_dir).resolve()  # "." and "ep/" have a real name only when resolved
    tag = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:8]
    return Path(cache_dir) / f"{cache_model_key(resolved.name or 'episode')}.{tag}"


def _cue_clip(audio: np.ndarray, start_ms: int, end_ms: int, offset: float) -> np.ndarray:
    first = max(0, int(round((start_ms / 1000.0 - offset) * RATE)))
    last = min(len(audio), int(round((end_ms / 1000.0 - offset) * RATE)))
    return np.asarray(audio[first:last], dtype=np.float32) if last > first else np.zeros(0, dtype=np.float32)


def cue_prints(cues: Sequence[Mapping[str, Any]], audio: np.ndarray, embedder: Embed, cache: LinePrintCache,
               offset: float = 0.0) -> dict[tuple[int, int], np.ndarray]:
    """Unit prints of the voiced lines of ``MIN_S`` or longer, by ``(start_ms, end_ms)``; new ones are saved in
    ``cache``. A line is cut from ``audio`` (which starts ``offset`` seconds into the media), centre-cropped to
    ``MAX_S`` and repeated up to ``PAD_S`` when shorter."""
    spans = [(int(cue["start"]), int(cue["end"])) for cue in cues
             if _is_voiced(cue) and _duration_ms(cue) >= MIN_S * 1000]
    return span_prints(spans, audio, embedder, cache, offset)


def span_prints(spans: Sequence[tuple[int, int]], audio: np.ndarray, embedder: Embed, cache: LinePrintCache,
                offset: float = 0.0) -> dict[tuple[int, int], np.ndarray]:
    """Unit prints of media-time spans ``(start_ms, end_ms)`` of ``MIN_S`` or longer, cut, cropped and padded as
    ``cue_prints`` does (the same cache serves both); new ones are saved in ``cache``."""
    from stt.line_gender import crop

    clips: dict[tuple[int, int], np.ndarray] = {}
    for start, end in spans:
        key = (int(start), int(end))
        if key in clips or key[1] - key[0] < MIN_S * 1000:
            continue
        clip = _cue_clip(audio, key[0], key[1], offset)
        if len(clip) >= int(MIN_S * RATE):
            clips[key] = clip
    if not clips:
        return {}
    limit = int(MAX_S * RATE)

    def compute(missing: list[tuple[int, int]]) -> np.ndarray:
        rows = [np.asarray(embedder(_pad(crop(clips[key], limit) if len(clips[key]) > limit else clips[key])),
                           dtype=np.float32).reshape(-1) for key in missing]
        return np.stack(rows)

    return cache.get_or_compute(list(clips), compute)


def original_reference(path: Path) -> tuple[Path, str]:
    """The clip to embed for a line voice: the original-language ``<stem>.wav`` beside an X-Voice ``<stem>.ru.wav``
    when it exists (source ``"original"``), else the file itself (``"ru_sample"`` or ``"self"``)."""
    if path.name.lower().endswith(".ru.wav"):
        sibling = path.with_name(path.name[:-len(".ru.wav")] + ".wav")
        return (sibling, "original") if sibling.is_file() else (path, "ru_sample")
    return path, "self"


def reference_centroid(path: Path, embedder: Embed) -> np.ndarray | None:
    """Unit print of a reference clip: consecutive pieces of at most ``MAX_S`` (as the lines are embedded), averaged
    by their length. A tail shorter than ``PAD_S`` is left out unless it is the whole clip."""
    audio = read_mono_16k(path)
    size = int(MAX_S * RATE)
    pieces = [audio[i:i + size] for i in range(0, len(audio), size)]
    pieces = [p for i, p in enumerate(pieces) if len(p) >= int(PAD_S * RATE) or (i == 0 and len(p) > 0)]
    vectors, weights = [], []
    for piece in pieces:
        unit = _unit(np.asarray(embedder(_pad(piece))))
        if unit is not None:
            vectors.append(unit)
            weights.append(float(len(piece)))
    if not vectors:
        return None
    return _unit(np.average(np.stack(vectors), axis=0, weights=np.asarray(weights)))


def voice_is_stale(voice: object) -> bool:
    """A line voice whose ``#<hash>`` is not the hash of the clip on disk now (``voiceover.engine_f5.voice_id``: the
    clip and its transcript): the clip was made again after the line was voiced, so it is not the voice the line
    got. A voice without a hash, a missing clip, or a clip without its ``.txt`` that does not match (the transcript
    is a part of the hash: nothing can be said) is not stale."""
    expected = voice_hash(voice)
    if expected is None:
        return False
    clip = Path(voice_path(voice))
    if not clip.is_file():
        return False
    from voiceover.engine_f5 import voice_id

    try:
        actual = voice_id(clip).rsplit("#", 1)[1].lower()
    except (OSError, ValueError) as exc:
        log.warning("voice %s could not be hashed (%s)", clip, exc)
        return False
    if actual == expected or actual.startswith(expected):
        return False
    return clip.with_suffix(".txt").is_file()


class VoiceCentroids:
    """Prints of the reference clips of line voices, embedded once per run (keyed by the resolved clip); one
    instance serves all episodes of a run."""

    def __init__(self, embedder: Embed) -> None:
        self.embedder = embedder
        self._by_clip: dict[str, np.ndarray | None] = {}
        self._stale: dict[str, bool] = {}

    def get(self, voice: object) -> tuple[np.ndarray | None, str | None]:
        """(unit print, what was embedded) of a line voice; ``(None, None)`` for TeraTTS or a missing file,
        ``(None, "stale")`` for a clip made again since the line was voiced (``voice_is_stale``)."""
        text = str(voice or "")
        if not text or text.startswith(TERATTS):
            return None, None
        clip, source = original_reference(Path(voice_path(text)))
        if not clip.is_file():
            return None, None
        if text not in self._stale:
            self._stale[text] = voice_is_stale(text)
        if self._stale[text]:
            return None, "stale"
        key = str(clip.resolve())
        if key not in self._by_clip:
            try:
                self._by_clip[key] = reference_centroid(clip, self.embedder)
            except Exception as exc:  # an unreadable clip is one missing cosine, not a failed audit
                log.warning("reference %s could not be embedded (%s)", clip, exc)
                self._by_clip[key] = None
        return self._by_clip[key], source


# ---------------------------------------------------------------------------------------------------------------------
# 2-3. per-line rows and their summaries


def cosine_stats(values: Sequence[float | None]) -> dict[str, Any]:
    """``cosine_n`` / ``cosine_median`` / ``cosine_p10`` / ``cosine_below_045_share`` of line-to-voice cosines
    (missing and non-finite values are left out)."""
    x = np.asarray([v for v in (_finite(value) for value in values) if v is not None], dtype=np.float64)
    if not len(x):
        return {"cosine_n": 0, "cosine_median": None, "cosine_p10": None, "cosine_below_045_share": None}
    return {"cosine_n": int(len(x)), "cosine_median": _r(float(np.median(x))),
            "cosine_p10": _r(float(np.percentile(x, 10))),
            "cosine_below_045_share": _r(float(np.mean(x < LOW_COS)))}


def gender_mismatch(p_female: float | None, gender: str | None, threshold: float) -> bool:
    """The line is confidently (``threshold``) of the other gender than its voice."""
    if p_female is None or gender not in ("female", "male"):
        return False
    return (p_female >= threshold and gender == "male") or (p_female <= 1.0 - threshold and gender == "female")


def _mismatch_block(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if r["p_female"] is not None and r["voice_gender"] is not None]
    seconds = sum(r["duration_s"] for r in scored)
    block: dict[str, Any] = {"cues": len(scored), "seconds": round(seconds, 2)}
    for name, threshold in GENDER_THRESHOLDS.items():
        bad = [r for r in scored if gender_mismatch(r["p_female"], r["voice_gender"], threshold)]
        bad_s = sum(r["duration_s"] for r in bad)
        block[name] = {"cues": len(bad), "seconds": round(bad_s, 2), "share_cues": _share(len(bad), len(scored)),
                       "share_seconds": _share(bad_s, seconds)}
    return block


def _count_block(rows: Sequence[Mapping[str, Any]], key: Callable[[Mapping[str, Any]], str | None],
                 names: Sequence[str] = ()) -> dict[str, dict[str, Any]]:
    total = len(rows)
    out: dict[str, dict[str, Any]] = {name: {"cues": 0, "seconds": 0.0} for name in names}
    for row in rows:
        name = key(row)
        if name is None:
            continue
        slot = out.setdefault(name, {"cues": 0, "seconds": 0.0})
        slot["cues"] += 1
        slot["seconds"] += row["duration_s"]
    for slot in out.values():
        slot["seconds"] = round(slot["seconds"], 2)
        slot["share"] = _share(slot["cues"], total)
    return out


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Categories, cosine and gender summaries of per-line rows (of one episode or of several pooled).

    ``by_reason`` counts the reasons as they were written, ``teratts_by_reason`` the TeraTTS lines by their canonical
    reason (``canonical_teratts_reason``). The cosine is summed up only over the cloned voices of ``GUARDRAIL``: a
    generic or neutral clip is nobody's voice, and its cosine would only pull the numbers down."""

    def guardrail(row: Mapping[str, Any]) -> str:
        return "teratts" if row["is_teratts"] else row["category"] if row["category"] in GUARDRAIL else "other"

    def teratts_reason(row: Mapping[str, Any]) -> str | None:
        if not row["is_teratts"]:
            return None
        reason = canonical_teratts_reason(row["reason"])
        return reason if reason in TERATTS_REASONS else "other"

    guarded = [r for r in rows if not r["is_teratts"] and r["category"] in GUARDRAIL]
    cloned = [r for r in guarded if _finite(r["cos"]) is not None]
    return {
        "voiced_cues": len(rows),
        "voiced_s": round(sum(r["duration_s"] for r in rows), 2),
        "categories": {
            "guardrail": _count_block(rows, guardrail, (*GUARDRAIL, "teratts", "other")),
            "by_category": _count_block(rows, lambda r: r["category"]),
            "by_kind": _count_block(rows, lambda r: r["assignment_kind"]),
            "by_reason": _count_block(rows, lambda r: r["reason"]),
            "teratts_by_reason": _count_block(rows, teratts_reason, (*TERATTS_REASONS, "other")),
        },
        "cosine": {
            "overall": cosine_stats([r["cos"] for r in cloned]),
            "by_category": {name: cosine_stats([r["cos"] for r in cloned if r["category"] == name])
                            for name in GUARDRAIL},
            "centroid_sources": dict(Counter(str(r["centroid_source"]) for r in guarded
                                             if r["centroid_source"] is not None
                                             and (r["centroid_source"] == "stale" or _finite(r["cos"]) is not None))),
        },
        "gender": {
            "p_female_model": "resnet293-ft-gender logistic classifier on the resnet293-ft line prints",
            "all_voiced": _mismatch_block(rows),
            "non_neutral": _mismatch_block([r for r in rows if not r["neutral"]]),
        },
    }


# ---------------------------------------------------------------------------------------------------------------------
# 4. hidden errors of built own voices


def load_own_voice(episode_dir: Path, speakers_by_id: Mapping[str, Mapping[str, Any]],
                   source_cues: Sequence[Mapping[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """``{speaker: entry}`` of the episode's own voices that still belong to its speakers: an entry of
    ``own_voice/report.json`` merged with ``own_voice/<sid>.json`` (which alone counts too: ``status`` is then
    ``"built"`` when it has ranges and no ``reason``, ``"skipped"`` when it has a ``reason``).

    The local id ``Sxx`` means nothing across runs, so stale files are left out: a report whose ``cues_sha1`` is not
    the fingerprint of ``source_cues`` (``subs.en.json``; not checked when the episode has none), and any entry or
    ``<sid>.json`` whose ``person`` is not the speaker's person now (``own_voice.same_person``; not checked when the
    episode has no ``speakers.json``)."""
    from stt import own_voice
    from stt.acoustic import cues_fingerprint

    folder = Path(episode_dir) / "own_voice"
    raw = _optional_json(folder / own_voice.REPORT)
    report: Mapping[str, Any] = {}
    if isinstance(raw, dict) and isinstance(raw.get("speakers"), dict):
        if source_cues is None or raw.get("cues_sha1") == cues_fingerprint(source_cues):
            report = raw["speakers"]
        else:
            log.info("%s was made for other subtitles: not used", folder / own_voice.REPORT)

    def mine(sid: str, data: Mapping[str, Any]) -> bool:
        person = data.get("person")
        if not speakers_by_id:
            return True
        return own_voice.same_person(dict(person) if isinstance(person, Mapping) else None,
                                     person_now(speakers_by_id.get(sid)))

    ids = {str(sid) for sid in report if "@" not in str(sid)} | (
        {p.stem for p in folder.glob("*.json") if _speaker_file(p)} if folder.is_dir() else set())
    entries: dict[str, dict[str, Any]] = {}
    for sid in sorted(ids):
        meta = _optional_json(folder / f"{sid}.json")
        if isinstance(meta, dict) and meta.get("subcluster") is not None:
            continue  # a part of a split speaker (stt.voice_split), not a speaker's own voice
        meta = dict(meta) if isinstance(meta, dict) and mine(sid, meta) else {}
        entry = report.get(sid)
        if isinstance(entry, Mapping) and mine(sid, entry):
            entries[sid] = {**meta, **dict(entry)}
        elif meta.get("reason") is not None:
            entries[sid] = {**meta, "status": "skipped"}
        elif "ranges" in meta:
            entries[sid] = {**meta, "status": "built"}
    return entries


def _speaker_file(path: Path) -> bool:
    """``own_voice/<sid>.json`` of a whole speaker: not ``report.json`` or ``split.json`` and not a part of a split
    speaker (``<sid>@<first start ms>.json``, ``stt.voice_split``)."""
    from stt import own_voice
    from stt.voice_split import SPLIT_REPORT

    return path.name not in (own_voice.REPORT, SPLIT_REPORT) and "@" not in path.stem


def audit_own_voice(rows: Sequence[Mapping[str, Any]], entries: Mapping[str, Mapping[str, Any]],
                    speakers_by_id: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Built own voices (``load_own_voice`` entries with ``status == "built"``) that hide another voice: speech
    dropped as another voice (the larger of two voices was taken) or lines far from the prompt. ``flagged`` lists the
    speakers past ``HIDDEN_DROPPED_S`` or ``HIDDEN_LOW_COS_CUES``."""
    speakers: list[dict[str, Any]] = []
    for sid, entry in entries.items():
        if entry.get("status") != "built":
            continue
        mine = [r for r in rows if r["speaker"] == sid and r["category"] in ("own", "subcluster")]
        cosines = [r["cos"] for r in mine if r["cos"] is not None]
        low = [r for r in mine if r["cos"] is not None and r["cos"] < LOW_COS]
        stats = cosine_stats(cosines)
        card = speakers_by_id.get(sid) or {}
        person = entry.get("person")
        dropped, total = _finite(entry.get("dropped_voice_s")), _finite(entry.get("total_speech_s"))
        speakers.append({
            "speaker": sid, "name": card.get("name") or (person.get("name") if isinstance(person, Mapping) else None),
            "gender": card.get("gender"),
            "total_speech_s": total, "dropped_voice_s": dropped,
            "dropped_share": _share(dropped, total) if dropped is not None and total is not None else None,
            "spans_dropped": entry.get("spans_dropped"),
            "voiced_cues": len(mine), "voiced_s": round(sum(r["duration_s"] for r in mine), 2),
            "low_cos_cues": len(low), "low_cos_s": round(sum(r["duration_s"] for r in low), 2),
            "gender_mismatch_cues": sum(1 for r in mine if gender_mismatch(r["p_female"], r["voice_gender"],
                                                                           GENDER_THRESHOLDS["confident_085"])),
            "median_cos": stats["cosine_median"], "p10_cos": stats["cosine_p10"],
        })
    flagged = [s for s in speakers if float(s["dropped_voice_s"] or 0.0) >= HIDDEN_DROPPED_S
               or s["low_cos_cues"] >= HIDDEN_LOW_COS_CUES]
    return {"speakers_checked": len(speakers), "flagged": flagged, "speakers": speakers}


# ---------------------------------------------------------------------------------------------------------------------
# 5. mixed clusters


def mixed_candidates(speakers_by_id: Mapping[str, Mapping[str, Any]],
                     entries: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """``{speaker: category}`` of speakers that may hold two people, the first that applies:

    - ``mixed_skipped``: the own voice was skipped as mixed (``entries``: ``load_own_voice``);
    - ``unknown_gender``: the card's gender is neither male nor female;
    - ``llm_mixed``: the LLM named other people in the cluster (the card's ``mixed_with``);
    - ``hidden_built``: a built own voice with ``MIXED_BUILT_DROPPED_S`` of speech dropped as another voice.

    A speaker of a known gender with nothing of the above is not a candidate."""
    from stt.speakers import normalize_mixed_with  # lazy: stt.speakers pulls in the LLM client

    out: dict[str, str] = {}
    for sid, entry in entries.items():
        reason = str(entry.get("reason") or "").lower()
        if entry.get("status") == "skipped" and ("mixed" in reason or "do not agree" in reason):
            out[sid] = "mixed_skipped"
    for sid, card in speakers_by_id.items():
        if sid not in out and card.get("gender") not in ("male", "female"):
            out[sid] = "unknown_gender"
    for sid, card in speakers_by_id.items():
        mixed_with = card.get("mixed_with")
        if sid not in out and normalize_mixed_with(mixed_with if isinstance(mixed_with, str)
                                                   else list(mixed_with or [])
                                                   if isinstance(mixed_with, (list, tuple)) else None):
            out[sid] = "llm_mixed"
    for sid, entry in entries.items():
        if sid not in out and entry.get("status") == "built" \
                and (_finite(entry.get("dropped_voice_s")) or 0.0) >= MIXED_BUILT_DROPPED_S:
            out[sid] = "hidden_built"
    return out


def _best_match(vector: np.ndarray | None, known: Mapping[str, tuple[str, np.ndarray]],
                skip: str) -> tuple[str, float] | None:
    scored = [(name, c) for sid, (name, v) in known.items() if sid != skip and (c := _cos(vector, v)) is not None]
    return max(scored, key=lambda item: item[1]) if scored else None


def acoustic_index_cues(cues: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Lines of ``dub.ru.f5.json`` numbered as ``acoustic.json`` knows them: by their ``source_index`` (the line's
    number in ``subs.en.json``; the dub renumbers the voiced lines)."""
    return [{**cue, "index": cue["source_index"]} if cue.get("source_index") is not None else dict(cue)
            for cue in cues]


def _distorted_spans(acoustic: Mapping[str, Any] | None, cues: Sequence[Mapping[str, Any]],
                     spans: Sequence[tuple[float, float]], speaker: str) -> list[bool]:
    """Per span: its sound distorts the voice (radio / phone band, a shout or cry, an echoing room)."""
    if not acoustic or not spans:
        return [False] * len(spans)
    from stt.ref_quality import span_acoustic_penalty

    out: list[bool] = []
    for a, b in spans:
        penalty = span_acoustic_penalty(acoustic, cues, a, b, speaker=speaker)
        flags = set(penalty.get("flags") or [])
        out.append(bool(penalty.get("hard_radio")) or bool(flags & {"scream_cry", "reverb_proxy"}))
    return out


def _half_gender(scores: Sequence[float | None], half: np.ndarray, clean: Sequence[bool]) -> float | None:
    """Median p(female) of the clean, validly scored spans of one half; None (no opinion) when it has none."""
    values = [p for p, mine, ok in zip(scores, half.tolist(), clean) if mine and ok and p is not None]
    return float(np.median(values)) if values else None


def audit_mixed_clusters(cues: Sequence[Mapping[str, Any]], words: Sequence[Mapping[str, Any]], audio: np.ndarray,
                         embedder: Embed, gender_scorer: GenderScorer | None,
                         speakers_by_id: Mapping[str, Mapping[str, Any]], entries: Mapping[str, Mapping[str, Any]],
                         rows: Sequence[Mapping[str, Any]],
                         known_centroids: Mapping[str, tuple[str, np.ndarray]] | None = None,
                         offset: float = 0.0, *, acoustic: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Phone-band check of every mixed / unknown speaker (``mixed_candidates``): its spans are split in two
    (``own_voice.split_voices``, an unconstrained 2-means split when the default one finds nothing) and the halves
    compared in the 300-3400 Hz band (``cluster_split.inband_cosine``); ``should_split`` is
    ``cluster_split.should_split_cluster`` on that cosine plus the halves' gender, the card's ``mixed_with`` and their
    match with the known speakers of the episode.

    ``cues``: the lines the spans are collected from, numbered as ``acoustic`` knows them (``subs.en.json``, else
    ``acoustic_index_cues`` of the dub). The gender of a half is the median over its clean spans only (``acoustic``:
    no radio band, shout or echo), each embedded on at most ``MAX_S`` as the classifier was trained; a half without a
    clean span has no gender. The other candidates are not "known speakers": two mixed clusters prove nothing about
    each other."""
    from stt import cluster_split, own_voice
    from stt.line_gender import crop

    candidates = mixed_candidates(speakers_by_id, entries)
    known = {sid: value for sid, value in (known_centroids or {}).items() if sid not in candidates}
    span_cues = [dict(c) for c in cues]
    limit = int(MAX_S * RATE)
    results: list[dict[str, Any]] = []
    for sid, category in candidates.items():
        mine = [r for r in rows if r["speaker"] == sid]
        teratts = [r for r in mine if r["is_teratts"]]
        result: dict[str, Any] = {
            "speaker": sid, "name": (speakers_by_id.get(sid) or {}).get("name"), "category": category,
            "voiced_cues": len(mine), "teratts_cues": len(teratts),
            "teratts_s": round(sum(r["duration_s"] for r in teratts), 2),
            "half_a_s": None, "half_b_s": None, "fullband_cos": None, "inband_cos": None,
            "passes_inband_055": False, "should_split": False, "signals": [], "reason": "",
        }
        results.append(result)
        spans = own_voice.collect_spans(list(words), span_cues, sid)
        spans, raw = own_voice.embed_spans(audio, spans, embedder, offset)
        units = [_unit(v) for v in raw]  # a silent or broken piece has no print: it must not reach the split
        spans = [span for span, unit in zip(spans, units) if unit is not None]
        if len(spans) < 4:
            result["reason"] = "too few clean spans to split"
            continue
        vectors = np.stack([unit for unit in units if unit is not None])
        weights = np.array([b - a for a, b in spans], dtype=np.float64)
        split = own_voice.split_voices(vectors, weights)
        constrained = split is not None
        if split is None:
            split = own_voice.split_voices(vectors, weights, max_between=1.0 + 1e-6, min_share=0.05)
        if split is None:
            result["reason"] = "no two-way split of the spans"
            continue
        mask, between = split
        halves = (mask, ~mask)
        pieces = [_cue_clip(audio, int(round(a * 1000)), int(round(b * 1000)), offset) for a, b in spans]
        clips = tuple([piece for piece, keep in zip(pieces, half) if keep] for half in halves)
        inband = cluster_split.inband_cosine(clips[0], clips[1], RATE, lambda clip, _rate: embedder(_pad(clip)))
        durations = (float(weights[halves[0]].sum()), float(weights[halves[1]].sum()))
        probs: tuple[float | None, float | None] = (None, None)
        clean = [not bad for bad in _distorted_spans(acoustic, span_cues, spans, sid)]
        if gender_scorer is not None and any(clean):
            for_gender = np.stack([
                vector if len(piece) <= limit or (short := _unit(np.asarray(embedder(crop(piece, limit))))) is None
                else short for vector, piece in zip(vectors, pieces)])
            scores = safe_p_female(gender_scorer, for_gender)
            probs = (_half_gender(scores, halves[0], clean), _half_gender(scores, halves[1], clean))
        centroids = [_unit((vectors[half] * weights[half, None]).sum(0)) for half in halves]
        matches = (_best_match(centroids[0], known, sid), _best_match(centroids[1], known, sid))
        mixed_with = (speakers_by_id.get(sid) or {}).get("mixed_with")
        decision = cluster_split.should_split_cluster(
            inband_cos=inband, sub_durations_s=durations, clean_gender_probs=probs,
            llm_mixed_with=[str(x) for x in mixed_with] if isinstance(mixed_with, list) else None,
            known_matches=matches)
        result.update({
            "half_a_s": round(durations[0], 2), "half_b_s": round(durations[1], 2),
            "fullband_cos": _r(between), "inband_cos": _r(inband),
            "passes_inband_055": _finite(inband) is not None and inband <= INBAND_PASS,
            "should_split": bool(decision.split), "signals": list(decision.signals), "reason": decision.reason,
            "split": "own_voice" if constrained else "unconstrained",
            "clean_spans": [int(sum(1 for keep, ok in zip(half.tolist(), clean) if keep and ok)) for half in halves],
            "half_p_female": [_r(p, 3) for p in probs],
            "known_matches": [None if m is None else [m[0], _r(m[1], 3)] for m in matches],
        })
    return {"speakers": results, **mixed_totals(results)}


def mixed_totals(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """TeraTTS lines and seconds of the mixed / unknown speakers, and of those that pass each check."""

    def total(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {"speakers": len(items), "teratts_cues": sum(int(r["teratts_cues"]) for r in items),
                "teratts_s": round(sum(float(r["teratts_s"]) for r in items), 2)}

    return {"candidates": total(results),
            "by_category": dict(Counter(str(r["category"]) for r in results)),
            "passes_inband_055": total([r for r in results if r["passes_inband_055"]]),
            "should_split": total([r for r in results if r["should_split"]])}


# ---------------------------------------------------------------------------------------------------------------------
# 6. gender_by_voice lines


def speaker_centroids(rows: Sequence[Mapping[str, Any]], prints: Mapping[tuple[int, int], np.ndarray],
                      centroids: VoiceCentroids, voices: Mapping[int, object]) -> dict[str, tuple[np.ndarray, str]]:
    """``{speaker: (unit print, source)}``, made the same way for everyone: the mean print of the speaker's clean
    lines of this episode (``"episode"``: ``CENTROID_MIN_CUES`` or more lines that are not flipped, not neutral and
    not acoustically distorted), so a line is compared with every speaker through the same sound channel. Only a
    speaker with fewer such lines gets the print of their usual cloned voice (``"voice"``: the clip most of their
    unflipped lines use)."""
    out: dict[str, tuple[np.ndarray, str]] = {}
    for sid in sorted({str(r["speaker"]) for r in rows if r["speaker"]}):
        mine = [r for r in rows if r["speaker"] == sid and not r["flipped"] and not r["neutral"]]
        vectors = [prints[r["span"]] for r in mine if r["span"] in prints and not r.get("acoustic_flags")]
        mean = _unit(np.mean(np.stack(vectors), axis=0)) if len(vectors) >= CENTROID_MIN_CUES else None
        if mean is not None:
            out[sid] = (mean, "episode")
            continue
        own = Counter(str(voices[r["row"]]) for r in mine
                      if not r["is_teratts"] and r["category"] in ("bank", "own", "subcluster"))
        for voice, _ in own.most_common():
            vector, _source = centroids.get(voice)
            if vector is not None:
                out[sid] = (vector, "voice")
                break
    return out


def _flip_score(candidate: Mapping[str, Any]) -> float:
    return float(candidate["cos"]) + (SCENE_BONUS if candidate.get("in_scene_90s") else 0.0)


def classify_flip(own_cos: float | None, candidates: Sequence[Mapping[str, Any]], duration_s: float) -> str:
    """Diagnostic class of a ``gender_by_voice`` line (``candidates``: other people of the new gender, each with
    ``cos`` and ``in_scene_90s``, one entry per person).

    ``likely_false_flip_own_speaker``: the line is like its own speaker (``FALSE_FLIP_MIN_COS``), long enough
    (``FALSE_FLIP_MIN_S``) and ``FALSE_FLIP_MARGIN`` more like them than like *any* candidate: the plain cosines are
    compared, so the scene bonus of one candidate never hides a more similar one. ``likely_known_hero_insert``: the
    best candidate (with the scene bonus) is clearly someone we know and clearly ahead of the next."""
    scored = [c for c in candidates if _finite(c.get("cos")) is not None]
    own = _finite(own_cos)
    top_cos = max((float(c["cos"]) for c in scored), default=None)
    if own is not None and own >= FALSE_FLIP_MIN_COS - 1e-9 and duration_s >= FALSE_FLIP_MIN_S \
            and (top_cos is None or own - top_cos >= FALSE_FLIP_MARGIN - 1e-9):
        return "likely_false_flip_own_speaker"
    ranked = sorted(scored, key=lambda c: -_flip_score(c))
    if ranked:
        score = _flip_score(ranked[0])
        second_score = _flip_score(ranked[1]) if len(ranked) > 1 else None
        if score >= HERO_MIN_COS - 1e-9 and (second_score is None or score - second_score >= HERO_MARGIN - 1e-9) \
                and duration_s >= HERO_MIN_S:
            return "likely_known_hero_insert"
    return "uncertain_or_cameo"


def audit_gender_by_voice(cues: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]],
                          prints: Mapping[tuple[int, int], np.ndarray],
                          by_speaker: Mapping[str, tuple[np.ndarray, str]],
                          speakers_by_id: Mapping[str, Mapping[str, Any]],
                          acoustic: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Every voiced line whose gender was taken from its voice: how like its own speaker it sounds, the two most
    similar other people of the new gender, and the diagnostic class (``classify_flip``).

    A person with several speaker ids (two clusters of one name or person id) is one candidate, the best of their
    clusters. A candidate is "in the scene" by their ordinary lines only: flipped and neutral lines are not theirs for
    sure."""
    from stt.line_gender import cue_distortion_flags

    spans_of: dict[str, list[tuple[int, int]]] = {}
    for row in rows:
        if row["speaker"] and not row["flipped"] and not row["neutral"]:
            spans_of.setdefault(str(row["speaker"]), []).append(tuple(row["span"]))
    items: list[dict[str, Any]] = []
    for row in rows:
        cue = cues[row["row"]]
        mark = cue.get("gender_by_voice")
        if not mark:
            continue
        span = row["span"]
        vector = prints.get(span)
        sid = str(cue.get("speaker") or "")
        card = speakers_by_id.get(sid) or {}
        new_gender = cue.get("gender")
        own = by_speaker.get(sid)
        own_cos = _cos(vector, own[0]) if own is not None else None
        own_person = person_key(sid, card)
        by_person: dict[str, dict[str, Any]] = {}
        for other, (other_vector, source) in by_speaker.items():
            cos = _finite(_cos(vector, other_vector))
            other_card = speakers_by_id.get(other) or {}
            person = person_key(other, other_card)
            if other == sid or person == own_person or cos is None or other_card.get("gender") != new_gender:
                continue
            near = any(s != span and s[0] - span[1] <= SCENE_S * 1000 and span[0] - s[1] <= SCENE_S * 1000
                       for s in spans_of.get(other, []))
            candidate = {"speaker": other, "name": other_card.get("name"), "cos": _r(cos), "in_scene_90s": near,
                         "centroid_source": source}
            if person not in by_person or _flip_score(candidate) > _flip_score(by_person[person]):
                by_person[person] = candidate
        candidates = sorted(by_person.values(), key=lambda c: -_flip_score(c))
        source_cue = {"index": cue["source_index"]} if cue.get("source_index") is not None else cue
        items.append({
            "index": cue.get("index"), "source_index": cue.get("source_index"),
            "start_ms": span[0], "end_ms": span[1], "duration_s": row["duration_s"],
            "speaker": sid, "speaker_name": cue.get("speaker_name") or card.get("name"),
            "speaker_gender": (mark.get("speaker_gender") if isinstance(mark, Mapping) else None) or card.get("gender"),
            "new_gender": new_gender,
            "p_female_pipeline": _finite(mark.get("p_female")) if isinstance(mark, Mapping) else None,
            "p_female": row["p_female"],
            "acoustic_flags": cue_distortion_flags(acoustic, source_cue, row["row"]) if acoustic else [],
            "text_en": " ".join(cue.get("text_en") or []) if isinstance(cue.get("text_en"), list)
            else str(cue.get("text_en") or ""),
            "text_ru": " ".join(cue.get("text") or []) if isinstance(cue.get("text"), list)
            else str(cue.get("text") or ""),
            "voice": str(cue.get("voice") or ""),
            "own_cos": _r(own_cos), "own_centroid_source": own[1] if own is not None else None,
            "candidates": candidates[:2],
            "class": classify_flip(own_cos, candidates, row["duration_s"]),
        })
    return {"cues": items, "by_class": dict(Counter(item["class"] for item in items))}


# ---------------------------------------------------------------------------------------------------------------------
# an episode


def _references_folders(cues: Sequence[Mapping[str, Any]]) -> list[Path]:
    """The ``*.references`` folders the lines' cloned voices live in, the most used first."""
    seen: Counter[str] = Counter()
    for cue in cues:
        voice = str(cue.get("voice") or "")
        if not voice or voice.startswith(TERATTS):
            continue
        parts = PurePosixPath(voice_path(voice)).parts
        for i, part in enumerate(parts[:-1]):
            if part.endswith(".references"):
                seen[str(PurePosixPath(*parts[:i + 1]))] += 1
                break
    return [Path(folder) for folder, _ in seen.most_common()]


def _season_standins(episode_dir: Path, cues: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """``standins.json`` of the episode's season: of the references folder its bank voices point to. Only an episode
    whose lines point to no references folder looks beside itself, and takes a ``*.references`` folder only when it
    is the single one there: with several seasons in one place none of them is this episode's for sure."""
    used = _references_folders(cues)
    folders = used
    if not used:
        beside = sorted(p for p in Path(episode_dir).resolve().parent.glob("*.references") if p.is_dir())
        folders = beside if len(beside) == 1 else []
    for folder in folders:
        data = _optional_json(folder / "standins.json")
        if isinstance(data, dict):
            return data
    return None


def _cue_list(data: object) -> list[dict[str, Any]] | None:
    """The cues of a subtitles JSON (a list, or ``{"cues": [...]}``), None when it is neither."""
    if isinstance(data, dict):
        data = data.get("cues")
    return [c for c in data if isinstance(c, dict)] if isinstance(data, list) else None


def audit_episode(episode_dir: Path, *, cache_dir: Path | None = None, embedder: Embed | None = None,
                  gender_scorer: GenderScorer | None = None, device: str = "cuda", inband_audit: bool = False,
                  weights_sha256: str | None = None, standins: Mapping[str, Any] | None = None,
                  standin_pool: Collection[str] | None = None,
                  centroids: VoiceCentroids | None = None) -> dict[str, Any]:
    """The audit of one episode folder (see the module doc) as a JSON-ready dict.

    ``embedder`` (16 kHz audio -> print) and ``gender_scorer`` (prints -> p(female)) default to ``resnet293-ft`` and
    its gender classifier (loaded only when there is a line to score); tests pass their own. With ``cache_dir``
    nothing is written into ``episode_dir``. ``weights_sha256`` names the embedder's weights in the print cache
    (default: the hash of the model's file, or the model's name with a custom ``embedder``). ``centroids``: the
    prints of the voice clips, shared by the episodes of one run."""
    episode_dir = Path(episode_dir)
    cues = _cue_list(load_json(episode_dir / "dub.ru.f5.json")) or []
    cards = _optional_json(episode_dir / "speakers.json")
    speakers_by_id = {str(c["id"]): c for c in cards if isinstance(c, dict) and c.get("id")} \
        if isinstance(cards, list) else {}
    source_cues = _cue_list(_optional_json(episode_dir / "subs.en.json"))  # what own_voice and acoustic were made for
    own_entries = load_own_voice(episode_dir, speakers_by_id, source_cues)
    if standins is None:
        standins = _season_standins(episode_dir, cues)
    source = _optional_json(episode_dir / "source.json")
    offset = (_finite(source.get("start")) or 0.0) if isinstance(source, dict) else 0.0
    acoustic = _optional_json(episode_dir / "acoustic.json")
    if isinstance(acoustic, dict) and source_cues is not None:
        from stt.acoustic import cues_fingerprint

        if acoustic.get("cues_sha1") != cues_fingerprint(source_cues):
            log.info("%s was made for other subtitles: not used", episode_dir / "acoustic.json")
            acoustic = None
    acoustic = acoustic if isinstance(acoustic, dict) else None

    if weights_sha256 is None:
        weights_sha256 = MODEL if embedder is not None else model_sha256()
    if embedder is None:
        embedder = LazyEmbedder(device)
    if gender_scorer is None:
        gender_scorer = LazyGenderScorer()

    audio_path = episode_dir / "audio.wav"
    audio = read_mono_16k(audio_path) if audio_path.is_file() else None
    root = cache_root(episode_dir, cache_dir)
    prints: dict[tuple[int, int], np.ndarray] = {}
    if audio is not None:
        cache = LinePrintCache.open(root, CACHE_KEY, audio_path=audio_path, offset_ms=offset * 1000.0,
                                    model_sha256=weights_sha256, max_s=MAX_S, min_s=MIN_S)
        prints = {span: unit for span, vector in cue_prints(cues, audio, embedder, cache, offset).items()
                  if (unit := _unit(vector)) is not None}
    else:
        log.warning("%s has no audio.wav: categories only", episode_dir)

    spans = list(prints)
    p_by_span: dict[tuple[int, int], float | None] = {}
    if spans:
        p_by_span = dict(zip(spans, safe_p_female(gender_scorer, np.stack([prints[s] for s in spans]))))

    if centroids is None:
        centroids = VoiceCentroids(embedder)
    from stt.line_gender import cue_distortion_flags

    rows: list[dict[str, Any]] = []
    for i, cue in enumerate(cues):
        if not _is_voiced(cue):
            continue
        kind = classify_cue_voice(cue, speakers_by_id, own_entries, standins, standin_pool)
        span = (int(cue["start"]), int(cue["end"]))
        vector = prints.get(span)
        centroid, centroid_source = (None, None) if vector is None else centroids.get(cue.get("voice"))
        source_cue = {"index": cue["source_index"]} if cue.get("source_index") is not None else cue
        rows.append({
            "row": i, "index": cue.get("index"), "span": span, "speaker": cue.get("speaker"),
            "duration_s": round(_duration_ms(cue) / 1000.0, 3), **kind,
            "neutral": _is_neutral(cue),
            "flipped": bool(cue.get("gender_by_voice") or cue.get("gender_changed")),
            "acoustic_flags": cue_distortion_flags(acoustic, source_cue, i) if acoustic else [],
            "cos": _r(_cos(vector, centroid)),
            "centroid_source": centroid_source if centroid is not None or centroid_source == "stale" else None,
            "p_female": _r(p_by_span.get(span)),
            "voice_gender": voice_gender(cue, speakers_by_id.get(str(cue.get("speaker"))),
                                         speakers_by_id=speakers_by_id, assignment_kind=kind["assignment_kind"],
                                         source_id=kind["source_id"]),
        })

    result: dict[str, Any] = {"episode": episode_dir.resolve().name, "path": str(episode_dir), "cues": len(cues),
                              **summarize_rows(rows)}
    result["crowd"] = crowd_counts(_optional_json(episode_dir / "crowd.f5.json"))
    result["prints"] = {"model": MODEL, "cache_key": CACHE_KEY, "model_sha256": weights_sha256, "cache": str(root),
                        "cue_prints": len(prints), "max_s": MAX_S, "min_s": MIN_S,
                        "gender_scored": sum(1 for p in p_by_span.values() if p is not None),
                        "gender_classifier": getattr(gender_scorer, "preprocessing", None)}
    result["own_voice_hidden"] = audit_own_voice(rows, own_entries, speakers_by_id)

    by_speaker = speaker_centroids(rows, prints, centroids, {r["row"]: cues[r["row"]].get("voice") for r in rows})
    result["gender_by_voice"] = audit_gender_by_voice(cues, rows, prints, by_speaker, speakers_by_id, acoustic)
    result["mixed_clusters"] = None
    if inband_audit and audio is not None:
        words = _optional_json(episode_dir / "words.json")
        known = {sid: (str((speakers_by_id.get(sid) or {}).get("name") or sid), vector)
                 for sid, (vector, _source) in by_speaker.items()}
        result["mixed_clusters"] = audit_mixed_clusters(
            source_cues if source_cues is not None else acoustic_index_cues(cues),
            words if isinstance(words, list) else [], audio, embedder, gender_scorer, speakers_by_id, own_entries,
            rows, known, offset, acoustic=acoustic)
    result["cues_detail"] = [{k: (list(v) if k == "span" else v) for k, v in row.items() if k != "row"}
                             for row in rows]
    return result


def audit_episodes(episode_dirs: Sequence[Path], **options: Any) -> dict[str, Any]:
    """``{"episodes": [...], "totals": {...}}``: ``audit_episode`` of every folder (one embedder, one gender
    classifier and one set of voice-clip prints for all) and the same summaries over all their lines."""
    if options.get("embedder") is None:
        options["weights_sha256"] = options.get("weights_sha256") or model_sha256()
        options["embedder"] = LazyEmbedder(str(options.get("device") or "cuda"))
    if options.get("gender_scorer") is None:
        options["gender_scorer"] = LazyGenderScorer()
    if options.get("centroids") is None:
        options["centroids"] = VoiceCentroids(options["embedder"])
    episodes = [audit_episode(Path(folder), **options) for folder in episode_dirs]
    return {"episodes": episodes, "totals": totals(episodes)}


def totals(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summaries over the lines of all ``episodes`` (medians and shares are recomputed, not averaged)."""
    rows = [row for ep in episodes for row in ep["cues_detail"]]
    out: dict[str, Any] = {"episodes": len(episodes), "cues": sum(int(ep["cues"]) for ep in episodes),
                           **summarize_rows(rows)}
    crowd = Counter()
    for ep in episodes:
        crowd.update(ep["crowd"])
    out["crowd"] = dict(crowd)
    flagged = [{"episode": ep["episode"], **s} for ep in episodes for s in ep["own_voice_hidden"]["flagged"]]
    out["own_voice_hidden"] = {"speakers_checked": sum(ep["own_voice_hidden"]["speakers_checked"] for ep in episodes),
                               "flagged": flagged}
    flips = Counter()
    for ep in episodes:
        flips.update(ep["gender_by_voice"]["by_class"])
    out["gender_by_voice"] = {"cues": sum(len(ep["gender_by_voice"]["cues"]) for ep in episodes),
                              "by_class": dict(flips)}
    mixed = [{"episode": ep["episode"], **s} for ep in episodes if ep.get("mixed_clusters")
             for s in ep["mixed_clusters"]["speakers"]]
    out["mixed_clusters"] = mixed_totals(mixed) if any(ep.get("mixed_clusters") for ep in episodes) else None
    return out


# ---------------------------------------------------------------------------------------------------------------------
# output


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100.0 * value:.1f}%"


def _num(value: float | None) -> str:
    number = _finite(value)
    return "-" if number is None else f"{number:.3f}"


def _cell(value: object) -> str:
    """A value as one Markdown table cell: ``-`` for a missing one, ``|`` escaped, line breaks as spaces."""
    if value is None or value == "":
        return "-"
    return " ".join(str(value).split()).replace("|", "\\|") or "-"


def _summary_row(name: str, block: Mapping[str, Any]) -> str:
    guard = block["categories"]["guardrail"]
    cos = block["cosine"]["overall"]
    gender = block["gender"]["non_neutral"]
    cells = [_cell(name), str(block["voiced_cues"]), *(str(guard[k]["cues"]) for k in (*GUARDRAIL, "other")),
             f"{guard['teratts']['cues']} ({_pct(guard['teratts']['share'])})",
             str(cos["cosine_n"]), _num(cos["cosine_median"]), _num(cos["cosine_p10"]),
             _pct(cos["cosine_below_045_share"]),
             f"{gender['confident_085']['cues']} ({_pct(gender['confident_085']['share_cues'])})",
             f"{gender['strict_090']['cues']} ({_pct(gender['strict_090']['share_cues'])})"]
    return "| " + " | ".join(cells) + " |"


def render_markdown(report: Mapping[str, Any]) -> str:
    """A human-readable summary of ``audit_episodes``: per-episode and total tables, then the detail lists."""
    episodes: Sequence[Mapping[str, Any]] = report["episodes"]
    head = ["episode", "voiced", "bank", "own", "subcluster", "reassign", "donor_twin", "other", "TeraTTS",
            "cos n", "cos median", "cos p10", "cos < 0.45", "gender mismatch 0.85", "gender mismatch 0.90"]
    lines = ["# Voice audit", "", "## Guardrail summary", "", "| " + " | ".join(head) + " |",
             "|" + "---|" * len(head)]
    lines += [_summary_row(str(ep["episode"]), ep) for ep in episodes]
    lines += [_summary_row("**total**", report["totals"]), ""]
    lines += ["Cosine: a line's resnet293-ft print against the print of the voice it was given (the original-language "
              "clip beside a `.ru.wav` sample), over the cloned voices only (bank, own, subcluster, reassign, "
              "donor_twin); a clip made again since the line was voiced is left out. Gender mismatch: lines confidently of the other gender than their "
              "voice, filled and on-screen lines left out.", ""]

    reasons = (*TERATTS_REASONS, "other")
    lines += ["## TeraTTS lines by reason", "", "| episode | " + " | ".join(reasons) + " | crowd voices (TeraTTS) |",
              "|" + "---|" * (len(reasons) + 2)]
    for name, block in [*((str(ep["episode"]), ep) for ep in episodes), ("**total**", report["totals"])]:
        by_reason = block["categories"]["teratts_by_reason"]
        crowd = block["crowd"]
        lines.append(f"| {_cell(name)} | " + " | ".join(str(by_reason[r]["cues"]) for r in reasons)
                     + f" | {crowd.get('voices', 0)} ({crowd.get('teratts_voices', 0)}) |")
    lines.append("")

    lines += ["## Cosine by category", "", "| episode | category | n | median | p10 | < 0.45 |", "|---|---|---|---|---|---|"]
    for name, block in [*((str(ep["episode"]), ep) for ep in episodes), ("**total**", report["totals"])]:
        for category, stats in block["cosine"]["by_category"].items():
            if stats["cosine_n"]:
                lines.append(f"| {_cell(name)} | {category} | {stats['cosine_n']} | {_num(stats['cosine_median'])} | "
                             f"{_num(stats['cosine_p10'])} | {_pct(stats['cosine_below_045_share'])} |")
    lines.append("")

    flagged = report["totals"]["own_voice_hidden"]["flagged"]
    lines += ["## Built own voices that may hide another voice", ""]
    if flagged:
        lines += ["| episode | speaker | name | gender | speech s | dropped s | dropped | lines | low-cos lines | "
                  "low-cos s | gender mismatch | median cos | p10 cos |", "|" + "---|" * 13]
        lines += [f"| {_cell(s['episode'])} | {_cell(s['speaker'])} | {_cell(s['name'])} | {_cell(s['gender'])} | "
                  f"{_cell(s['total_speech_s'])} | {_cell(s['dropped_voice_s'])} | {_pct(s.get('dropped_share'))} | "
                  f"{s['voiced_cues']} | {s['low_cos_cues']} | {s['low_cos_s']} | {s['gender_mismatch_cues']} | {_num(s['median_cos'])} | {_num(s['p10_cos'])} |"
                  for s in flagged]
    else:
        lines.append("None.")
    lines.append("")

    if report["totals"].get("mixed_clusters"):
        mixed = report["totals"]["mixed_clusters"]
        lines += ["## Mixed / unknown speakers in the phone band", "",
                  "| episode | speaker | category | lines | TeraTTS lines | TeraTTS s | halves s | full-band cos | "
                  "in-band cos | <= 0.55 | should split | signals / reason |", "|" + "---|" * 12]
        for ep in episodes:
            for s in (ep.get("mixed_clusters") or {}).get("speakers", []):
                halves = "-" if s["half_a_s"] is None else f"{s['half_a_s']} / {s['half_b_s']}"
                lines.append(f"| {_cell(ep['episode'])} | {_cell(s['speaker'])} | {s['category']} | "
                             f"{s['voiced_cues']} | "
                             f"{s['teratts_cues']} | {s['teratts_s']} | {halves} | {_num(s['fullband_cos'])} | "
                             f"{_num(s['inband_cos'])} | {'yes' if s['passes_inband_055'] else 'no'} | "
                             f"{'yes' if s['should_split'] else 'no'} | {_cell(', '.join(s['signals']) or s['reason'])} |")
        lines += ["", f"Candidates: {mixed['candidates']['speakers']} speakers, "
                      f"{mixed['candidates']['teratts_cues']} TeraTTS lines ({mixed['candidates']['teratts_s']} s); "
                      f"in-band cosine <= 0.55: {mixed['passes_inband_055']['speakers']} speakers, "
                      f"{mixed['passes_inband_055']['teratts_cues']} lines ({mixed['passes_inband_055']['teratts_s']} s); "
                      f"should split: {mixed['should_split']['speakers']} speakers, "
                      f"{mixed['should_split']['teratts_cues']} lines ({mixed['should_split']['teratts_s']} s).", ""]

    flips = [(ep["episode"], item) for ep in episodes for item in ep["gender_by_voice"]["cues"]]
    lines += ["## Lines whose gender was taken from the voice", ""]
    if flips:
        by_class = report["totals"]["gender_by_voice"]["by_class"]
        lines += [", ".join(f"{name}: {count}" for name, count in sorted(by_class.items())), "",
                  "| episode | line | s | speaker | new gender | p(female) | own cos | best other | 2nd other | class |",
                  "|" + "---|" * 10]
        for episode, item in flips:
            others = [_cell(f"{c['name'] or c['speaker']} {_num(c['cos'])}{' (scene)' if c['in_scene_90s'] else ''}")
                      for c in item["candidates"]] + ["-", "-"]
            lines.append(f"| {_cell(episode)} | {_cell(item['index'])} | {item['duration_s']} | "
                         f"{_cell(item['speaker_name'] or item['speaker'])} | {_cell(item['new_gender'])} | "
                         f"{_num(item['p_female'])} | "
                         f"{_num(item['own_cos'])} | {others[0]} | {others[1]} | {item['class']} |")
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stt.voice_audit", description=__doc__.split("\n\n")[0])
    parser.add_argument("episodes", nargs="+", type=Path, help="episode folders with dub.ru.f5.json")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="keep the line prints here instead of the episode folders (they are then not written to)")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--inband-audit", action="store_true",
                        help="also split mixed / unknown speakers and compare the halves in the phone band")
    parser.add_argument("--out", type=Path, default=None, help="write the full report as JSON")
    parser.add_argument("--markdown", type=Path, default=None, help="write the summary as Markdown")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", stream=sys.stderr)
    missing = [str(folder) for folder in args.episodes if not (folder / "dub.ru.f5.json").is_file()]
    if missing:
        parser.error("no dub.ru.f5.json in: " + ", ".join(missing))
    report = audit_episodes(args.episodes, cache_dir=args.cache_dir, device=args.device,
                            inband_audit=args.inband_audit)
    markdown = render_markdown(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(args.out, json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + "\n")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(args.markdown, markdown)
    sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
