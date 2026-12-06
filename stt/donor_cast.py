"""Native ESpeech donor library and the voice-twin matcher (Milestone 7, "Zero-TeraTTS").

A person without a clip of their own (a cameo, a crowd voice, somebody heard for a few seconds) used to get a
TeraTTS stand-in voice. Here they get a *donor*: a short Russian reference clip that ESpeech clones well, picked
from a small screened library (``models/espeech_donors``, built by ``stt.donor_build``). The donor is chosen as
the person's "voice twin": close in voice print (``resnet293-ft``), pitch (F0) and estimated age, but never
close to one of the episode's leads (two people must not sound like one) and, where possible, not the voice of
somebody else in the same scene.

A line voice that names a donor is written ``ref:<donor_id>`` (``is_ref_spec``); ``resolve_ref`` turns it into the
donor's WAV path and ``resolve_voice_spec`` into an F5 voice (``voiceover.engine_f5.voice_id``: path plus content
hash, so a re-recorded donor clip re-voices its lines).

Library layout (``donors_manifest.json`` next to the clips)::

    {"schema": "espeech-donors-v1", "library_version": "2026-12-04.1",
     "embedding_model": "resnet293-ft", "embedding_sha256": "<sha of the embedding weights>",
     "donors": [{"id": "m01_keith", "gender": "male", "wav": "m01_keith.wav", "f0_hz": 118.0, "age": 41.0,
                 "embedding": [...], "manner": {...}, "source": "...", "license": "...",
                 "default_fallback": true, "quality": {...}}, ...]}

Every ``<stem>.wav`` has its transcript in ``<stem>.txt`` beside it (as ESpeech wants).

Season stability: a named person's donor is stored in the season's ``standins.json`` (``{"voice": "ref:<id>",
"library_version": ...}``) and kept as is on every later run, even after the library grows; a legacy
``teratts:*`` stand-in is migrated once to a matched donor (``migrated_from`` records the old voice). Unnamed
speakers get a donor per episode and never enter ``standins.json``.

Voice Twin v2 (schema ``espeech-donors-v2``; a v1 manifest still loads and is matched as before). Each donor also
carries the perceptual profile of ``stt.voice_profile`` measured on its clip (pitch distribution, apparent vocal
tract length, eGeMAPS voice quality, WavLM-Large timbre, arousal) and, closed loop, on the ESpeech takes made with
it during screening (``synth_profile``: what the dubbing will actually sound like; preferred over the clip's own
values). The manifest adds the WavLM model and layers, the eGeMAPS key order, the pool's eGeMAPS mean / std
(z-scoring) and per-language mean vectors (``language_means``: the Russian donors' mean, and English / Japanese
means where known) used to take the language out of the timbre and identity vectors before comparing an English
or Japanese speaker with Russian donors. Optional ``manner_clips`` (``calm`` / ``energetic``) let a donor speak in
the manner of the person (``ref:<id>@<manner>``).

The v2 matcher (``DonorLibrary.pick_donor``): hard gates first (gender; no donor sounding like a lead; the scene
tier; median pitch within ``PITCH_GATE_ST`` semitones, widened by ``PITCH_GATE_STEP_ST`` until
``PITCH_GATE_MIN_CANDIDATES`` remain; age within ``AGE_GATE_Y`` years when the pool is large), then a weighted soft
score (``TWIN_WEIGHTS``, learned on benchmark B1 by cross-validated pairwise logistic regression and checked by the
leave-one-person-out regret of B2): language-centred WavLM cosine, standardized eGeMAPS similarity, pitch
distribution distance, VTL similarity, language-centred voice print cosine and age, minus the scene and episode
reuse penalties. ``assign_line_donors`` gives single lines without a voice of their own (heard as the other gender,
a cluster of unknown gender) their own twin, grouping a speaker's neighbouring lines so the voice does not flicker.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import math
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

REF_PREFIX = "ref:"
MANNER_SEP = "@"
MANIFEST_NAME = "donors_manifest.json"
MISSING_LIBRARY_HINT = ("link the shared models: bash scripts/link_shared.sh; or build it: "
                        "python -m stt.donor_build; or set voiceover.engines.f5.fallback to \"teratts\" "
                        "and crowd.f5_native to false")
SCHEMA_V1 = "espeech-donors-v1"
SCHEMA_V2 = "espeech-donors-v2"
SCHEMA = SCHEMA_V2  # what stt.donor_build writes
SCHEMAS = (SCHEMA_V1, SCHEMA_V2)  # what DonorLibrary.load reads
DEFAULT_DONORS_DIR = Path(__file__).resolve().parents[1] / "models" / "espeech_donors"
HERO_COLLISION_COS = 0.50  # a donor this close to a lead's voice print would sound like the lead
SCENE_WINDOW_S = 60.0  # speakers with cues this close in time share a scene

EMBEDDING_MODEL = "resnet293-ft"
GENDERS = ("male", "female")

# twin score weights (normalized over the features the target has)
W_COS, W_F0, W_AGE = 0.50, 0.35, 0.15
F0_OCTAVE_SCALE = 0.25  # exp(-|log2 ratio| / scale): a quarter octave apart -> 0.37
AGE_SPAN_Y = 40.0
SCENE_PENALTY = 0.35
EPISODE_REUSE_PENALTY = 0.06

# Voice Twin v2 weights (benchmarks B1 / B2 on 96 real EN/JA -> RU pairs, exp_m7_w2_bench/REPORT.md). A
# non-negative pairwise logistic regression (leave-one-show-out folds, all six folds within +-0.03 of each other)
# set the proportions of the timbre / voice-quality / tract / print / age terms; the pitch share was then raised
# to 0.35, the smallest value meeting B1's cross-lingual stability target (Spearman 0.859 >= 0.85; top-1 0.979,
# top-3 1.000). B2 with the pitch gate: the pick's mean percentile under three independent judges 0.178 (v1 matcher
# 0.249, random 0.383), median-pitch regret 0.92 semitones.
TWIN_WEIGHTS: dict[str, float] = {"wavlm": 0.151, "egemaps": 0.094, "pitch": 0.350, "vtl": 0.016,
                                  "embedding": 0.371, "age": 0.018}
PITCH_SCALE_ST = 3.0  # exp(-d / scale) of the mean |difference| of pitch median / p10 / p90 in semitones
VTL_SCALE_CM = 1.5
EGEMAPS_SCALE = 1.0  # exp(-rms z difference / scale)
EGEMAPS_STD_REL = 0.05  # the std of a z-score is at least this share of |mean| ...
EGEMAPS_STD_MIN = 1e-3  # ... and at least this
EGEMAPS_Z_CLIP = 5.0  # one wild feature moves the rms by at most this many stds
PITCH_GATE_ST = 3.0
PITCH_GATE_STEP_ST = 1.0
PITCH_GATE_MAX_ST = 24.0
PITCH_GATE_MIN_CANDIDATES = 5
AGE_GATE_Y = 12.0
AGE_GATE_MIN_POOL = 10  # the age gate applies only to a (pitch-gated) pool at least this large
LINE_GROUP_GAP_S = 15.0  # a speaker's twin lines closer than this share a donor (no flicker)
LINE_GROUP_MAX_PITCH_ST = 4.0  # ... unless their median pitches differ more than this
_SAFE_MANNER = re.compile(r"^[a-z][a-z0-9_]{0,15}$")

FEATURE_RATE = 16_000
MAX_FEATURE_SPAN_S = 6.0  # a span longer than this is cut for embedding / age
MAX_FEATURE_TOTAL_S = 18.0  # clean speech per speaker for features
MIN_FEATURE_SPAN_S = 1.0
HERO_MIN_SPEECH_S = 20.0

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


# --------------------------------------------------------------------------------------------------------------
# small helpers


def _unit(vector: Any) -> np.ndarray:
    """Float32 unit vector (empty for an empty / zero / non-finite one)."""
    if vector is None:
        return np.zeros(0, dtype=np.float32)
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        return np.zeros(0, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-9:
        return np.zeros(0, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def _is_number(value: Any) -> bool:
    """A real int / float (``bool`` is not a number here, although ``isinstance(True, int)``)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_or_none(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) and out > 0 else None


def _max_hero_cos(embedding: np.ndarray, heroes: Sequence[np.ndarray]) -> float:
    """Largest cosine of ``embedding`` to a lead print of the same dimension (-1.0 when none compares)."""
    best = -1.0
    if embedding.size == 0:
        return best
    for hero in heroes:
        if hero.size == embedding.size:
            best = max(best, float(embedding @ hero))
    return best


def _hero_units(hero_embeddings: Sequence[Any]) -> list[np.ndarray]:
    return [u for u in (_unit(h) for h in hero_embeddings) if u.size]


def quality_score(donor: Donor) -> float:
    """0..1 from the screening stats: fewer lost words, characters wrong and acoustic flags is better
    (0.5 for a donor without stats)."""
    q = donor.quality or {}
    if not q:
        return 0.5
    loss = float(q.get("word_loss_rate") or 0.0)
    cer = float(q.get("mean_cer") or 0.0)
    flagged = float(q.get("flagged_rate") or 0.0)
    return max(0.0, 1.0 - min(1.0, 5.0 * loss + 5.0 * cer + flagged))


def f0_score(donor_f0: float | None, target_f0: float | None) -> float | None:
    if not donor_f0 or not target_f0:
        return None
    return float(math.exp(-abs(math.log2(donor_f0 / target_f0)) / F0_OCTAVE_SCALE))


def age_score(donor_age: float | None, target_age: float | None) -> float | None:
    if donor_age is None or target_age is None:
        return None
    return max(0.0, 1.0 - abs(donor_age - target_age) / AGE_SPAN_Y)


# --------------------------------------------------------------------------------------------------------------
# ref specs


def is_ref_spec(spec: Any) -> bool:
    """Whether ``spec`` names a donor (``ref:<donor_id>``)."""
    return isinstance(spec, str) and spec.startswith(REF_PREFIX) and len(spec) > len(REF_PREFIX)


def parse_ref(spec: str) -> tuple[str, str | None]:
    """``(donor id, manner or None)`` of ``ref:<donor_id>[@<manner>]`` (``ValueError`` for anything else, an unsafe
    id or manner)."""
    if not is_ref_spec(spec):
        raise ValueError(f"not a donor voice spec: {spec!r}")
    raw = spec[len(REF_PREFIX):]
    if raw != raw.strip():
        raise ValueError(f"donor id with surrounding whitespace in {spec!r}")
    donor_id, sep, manner = raw.partition(MANNER_SEP)
    if not _SAFE_ID.fullmatch(donor_id):
        raise ValueError(f"invalid donor id in {spec!r}")
    if sep and not _SAFE_MANNER.fullmatch(manner):
        raise ValueError(f"invalid donor manner in {spec!r}")
    return donor_id, (manner if sep else None)


def parse_ref_id(spec: str) -> str:
    """The donor id of ``ref:<donor_id>[@<manner>]`` (``ValueError`` for anything else or an unsafe id)."""
    return parse_ref(spec)[0]


def ref_spec(donor_id: str, manner: str | None = None) -> str:
    """``ref:<donor_id>`` or, for one of the donor's manner clips, ``ref:<donor_id>@<manner>``."""
    return f"{REF_PREFIX}{donor_id}" + (f"{MANNER_SEP}{manner}" if manner else "")


# --------------------------------------------------------------------------------------------------------------
# embedding weights


def embedding_weights_path(model: str = EMBEDDING_MODEL) -> Path | None:
    """The checkpoint file of ``model``'s voice prints (runtime override first, then the local copy), or None."""
    from stt.refine_speakers import runtime_checkpoint

    if model == EMBEDDING_MODEL:
        selected = runtime_checkpoint()
        if selected is not None:
            return selected
        local = Path(__file__).resolve().parents[1] / "models" / "speaker" / "resnet293-ft" / "avg_model.pt"
        return local if local.is_file() else None
    return None


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


_WEIGHTS_SHA: dict[tuple[str, int, int], str] = {}


def active_embedding_sha256(model: str = EMBEDDING_MODEL) -> str:
    """SHA-256 of the voice-print weights this process would use ("" when there are none)."""
    path = embedding_weights_path(model)
    if path is None:
        return ""
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _WEIGHTS_SHA:
        _WEIGHTS_SHA.clear()
        _WEIGHTS_SHA[key] = sha256_file(path)
    return _WEIGHTS_SHA[key]


# --------------------------------------------------------------------------------------------------------------
# library


@dataclass(frozen=True, eq=False)
class MannerClip:
    """One manner clip of a donor (``manner_clips`` of a v2 manifest): the donor speaking calmly or energetically."""

    name: str
    wav: str
    wav_path: Path
    text_path: Path
    arousal: float | None = None


@dataclass(frozen=True, eq=False)
class Donor:
    """One donor voice of the library (the v2 fields stay empty for a v1 manifest)."""

    id: str
    gender: str
    wav: str
    wav_path: Path
    text_path: Path
    f0_hz: float | None
    age: float | None
    embedding: np.ndarray
    manner: dict[str, Any]
    source: str
    license: str
    default_fallback: bool = False
    quality: dict[str, Any] = field(default_factory=dict)
    f0_p10_hz: float | None = None
    f0_p90_hz: float | None = None
    f0_iqr_st: float | None = None
    vtl_cm: float | None = None
    arousal: float | None = None
    egemaps: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    wavlm: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    qc_score: float | None = None
    out_nisqa_mean: float | None = None
    manner_clips: dict[str, MannerClip] = field(default_factory=dict)
    synth_profile: dict[str, Any] = field(default_factory=dict)

    @property
    def spec(self) -> str:
        return f"{REF_PREFIX}{self.id}"

    def clip_path(self, manner: str | None = None) -> Path:
        """The clip of ``manner`` (the main clip for None or a manner the donor does not have)."""
        if manner and manner in self.manner_clips:
            return self.manner_clips[manner].wav_path
        return self.wav_path


_CACHE: dict[tuple[str, int, int], DonorLibrary] = {}


def _inside(path: Path, folder: Path) -> bool:
    try:
        return path.resolve().is_relative_to(folder.resolve())
    except (OSError, ValueError):
        return False


def _contained_pair(lexical_wav: Path, folder: Path) -> tuple[Path | None, Path | None]:
    """``(wav, txt)`` resolved (symlinks followed), or ``(None, None)`` when either escapes ``folder``.

    The transcript is looked up both beside the clip's lexical path and beside the clip it resolves to (ESpeech
    reads the one beside the real clip): both must stay inside ``folder`` and be the same transcript (one file, or
    two files with the same bytes). So an alias ``alias.wav -> real.wav`` whose ``real.txt`` escapes the library or
    says something else than ``alias.txt`` is refused, as is a ``.txt`` symlink pointing out of the library."""
    try:
        root = folder.resolve()
        wav = lexical_wav.resolve()
        text = lexical_wav.with_suffix(".txt").resolve()
        real_text = wav.with_suffix(".txt").resolve()
    except (OSError, ValueError):
        return None, None
    if not all(p.is_relative_to(root) for p in (wav, text, real_text)):
        return None, None
    if real_text != text:
        try:
            same = text.is_file() and real_text.is_file() and text.read_bytes() == real_text.read_bytes()
        except OSError:
            same = False
        if not same:
            return None, None
    return wav, text


def _manifest_embedding(value: Any, where: str) -> np.ndarray:
    """A manifest voice print as a unit vector (empty when absent); ``ValueError`` for a bad one."""
    if value is None or (isinstance(value, list) and not value):
        return np.zeros(0, dtype=np.float32)
    if not isinstance(value, list) or any(not _is_number(x) for x in value):
        raise ValueError(f"{where}: embedding must be a list of numbers")
    arr = np.asarray(value, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{where}: embedding has non-finite values")
    if float(np.linalg.norm(arr)) <= 1e-9:
        raise ValueError(f"{where}: embedding is a zero vector")
    return _unit(arr)


def _manifest_vector(value: Any, where: str) -> np.ndarray:
    """A plain (not normalized) manifest vector, empty when absent; ``ValueError`` for a bad one."""
    if value is None or (isinstance(value, list) and not value):
        return np.zeros(0, dtype=np.float32)
    if not isinstance(value, list) or any(not _is_number(x) for x in value):
        raise ValueError(f"{where}: must be a list of numbers")
    arr = np.asarray(value, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"{where}: has non-finite values")
    return arr


def _number(value: Any, where: str, *, positive: bool = False) -> float | None:
    """A finite manifest number or None; ``ValueError`` for a bool or a non-number."""
    if value is None:
        return None
    if isinstance(value, bool) or not _is_number(value):
        raise ValueError(f"{where} must be a number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or (positive and out <= 0):
        return None
    return out


_SYNTH_POSITIVE = ("f0_median_hz", "f0_hz", "f0_p10_hz", "f0_p90_hz", "vtl_cm")
_SYNTH_FINITE = ("f0_iqr_st", "arousal", "age", "voiced_s")
_SYNTH_VECTORS = ("embedding", "wavlm", "egemaps")


def _check_synth_profile(synth: Mapping[str, Any], where: str, check_dim: Callable[[str, np.ndarray], None]) -> None:
    """``ValueError`` for a closed-loop profile (``synth_profile``) the matcher could not use: a pitch or tract
    length that is not a finite positive number, another scalar that is not finite, a vector that is not a list of
    finite numbers (or a zero voice print), a vector of another size than the donors' ones."""
    for name in _SYNTH_POSITIVE:
        if synth.get(name) is not None and _number(synth[name], f"{where}.{name}") is None:
            raise ValueError(f"{where}.{name} must be a finite number above zero, got {synth[name]!r}")
        if synth.get(name) is not None and float(synth[name]) <= 0:
            raise ValueError(f"{where}.{name} must be above zero, got {synth[name]!r}")
    for name in _SYNTH_FINITE:
        if synth.get(name) is not None and _number(synth[name], f"{where}.{name}") is None:
            raise ValueError(f"{where}.{name} must be a finite number, got {synth[name]!r}")
    if synth.get("takes") is not None and (isinstance(synth["takes"], bool) or not isinstance(synth["takes"], int)):
        raise ValueError(f"{where}.takes must be an integer, got {synth['takes']!r}")
    for kind in _SYNTH_VECTORS:
        if kind not in synth or synth[kind] is None:
            continue
        vector = (_manifest_vector(synth[kind], f"{where}.{kind}") if kind == "egemaps"
                  else _manifest_embedding(synth[kind], f"{where}.{kind}"))
        check_dim(kind, vector)


def _language_means(raw: Any, where: str) -> dict[str, dict[str, np.ndarray]]:
    """``{language: {"wavlm": vector, "embedding": vector}}`` of a v2 manifest (bad entries refused)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: language_means must be an object")
    out: dict[str, dict[str, np.ndarray]] = {}
    for lang, vectors in raw.items():
        if not isinstance(vectors, dict):
            raise ValueError(f"{where}: language_means[{lang!r}] must be an object")
        out[str(lang)] = {str(k): _manifest_vector(v, f"{where}: language_means[{lang!r}][{k!r}]")
                          for k, v in vectors.items()}
    return out


def _load_manner_clips(raw: Any, folder: Path, where: str) -> dict[str, MannerClip]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: manner_clips must be an object")
    clips: dict[str, MannerClip] = {}
    for name, entry in raw.items():
        if not _SAFE_MANNER.fullmatch(str(name)):
            raise ValueError(f"{where}: invalid manner name {name!r}")
        if not isinstance(entry, dict) or not isinstance(entry.get("wav"), str):
            raise ValueError(f"{where}: manner clip {name!r} needs a wav")
        lexical = folder / entry["wav"]
        if lexical.suffix.lower() != ".wav":
            raise ValueError(f"{where}: manner clip {name!r} is not a .wav file")
        wav_path, text_path = _contained_pair(lexical, folder)
        if wav_path is None or text_path is None:
            raise ValueError(f"{where}: manner clip {name!r} or its transcript escapes the library folder")
        if not wav_path.is_file() or not text_path.is_file():
            raise FileNotFoundError(f"{where}: manner clip {name!r} or its transcript is missing: {wav_path}")
        clips[str(name)] = MannerClip(name=str(name), wav=entry["wav"], wav_path=wav_path, text_path=text_path,
                                      arousal=_number(entry.get("arousal"), f"{where}: manner clip {name} arousal"))
    return clips


@dataclass(frozen=True, eq=False)
class DonorLibrary:
    """The donor clips with their voice features (``donors_manifest.json``)."""

    donors_dir: Path
    library_version: str
    embedding_model: str
    embedding_sha256: str
    donors: tuple[Donor, ...]
    schema: str = SCHEMA_V1
    wavlm_model: str = ""
    wavlm_layers: tuple[int, ...] = ()
    egemaps_keys: tuple[str, ...] = ()
    language_means: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    egemaps_stats: dict[str, np.ndarray] = field(default_factory=dict)

    # ---- loading

    @classmethod
    def load(cls, donors_dir: Path | None = None) -> DonorLibrary:
        """Read and validate ``<donors_dir>/donors_manifest.json`` (``FileNotFoundError`` / ``ValueError``)."""
        folder = Path(donors_dir or DEFAULT_DONORS_DIR).resolve()
        manifest = folder / MANIFEST_NAME
        if not manifest.is_file():
            raise FileNotFoundError(f"donor library manifest not found: {manifest} "
                                    f"({MISSING_LIBRARY_HINT})")
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"{manifest}: not valid JSON ({error})") from error
        if not isinstance(data, dict) or data.get("schema") not in SCHEMAS:
            found = data.get("schema") if isinstance(data, dict) else None
            raise ValueError(f"{manifest}: schema must be one of {SCHEMAS}, got {found!r}")
        schema = str(data["schema"])
        version = data.get("library_version")
        if not isinstance(version, str) or not version.strip():
            raise ValueError(f"{manifest}: library_version must be a non-empty string, got {version!r}")
        if data.get("embedding_model") != EMBEDDING_MODEL:
            raise ValueError(f"{manifest}: embedding_model must be {EMBEDDING_MODEL!r}, "
                             f"got {data.get('embedding_model')!r}")
        sha = data.get("embedding_sha256") or ""
        if not isinstance(sha, str):
            raise ValueError(f"{manifest}: embedding_sha256 must be a string, got {sha!r}")
        rows = data.get("donors")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{manifest}: the library has no donors")
        egemaps_keys = data.get("egemaps_keys") or []
        if not isinstance(egemaps_keys, list) or any(not isinstance(k, str) for k in egemaps_keys):
            raise ValueError(f"{manifest}: egemaps_keys must be a list of names")
        layers = data.get("wavlm_layers") or []
        if not isinstance(layers, list) or any(isinstance(x, bool) or not isinstance(x, int) for x in layers):
            raise ValueError(f"{manifest}: wavlm_layers must be a list of integers")
        donors: list[Donor] = []
        seen: set[str] = set()
        dims: dict[str, set[int]] = {"embedding": set(), "wavlm": set(), "egemaps": set()}

        def check_dim(kind: str, vector: np.ndarray) -> None:
            if vector.size:
                dims[kind].add(int(vector.size))
                if len(dims[kind]) > 1:
                    label = "embeddings" if kind == "embedding" else f"{kind} vectors"
                    raise ValueError(f"{manifest}: donor {label} have different sizes {sorted(dims[kind])}")

        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"{manifest}: a donor entry is not an object: {row!r}")
            donor_id = str(row.get("id") or "")
            if not _SAFE_ID.fullmatch(donor_id):
                raise ValueError(f"{manifest}: invalid donor id {donor_id!r}")
            if donor_id in seen:
                raise ValueError(f"{manifest}: duplicate donor id {donor_id!r}")
            seen.add(donor_id)
            where = f"{manifest}: donor {donor_id}"
            gender = str(row.get("gender") or "")
            if gender not in GENDERS:
                raise ValueError(f"{where}: gender must be male or female, got {gender!r}")
            wav_name = str(row.get("wav") or f"{donor_id}.wav")
            lexical = folder / wav_name
            if lexical.suffix.lower() != ".wav":
                raise ValueError(f"{where}: wav {wav_name!r} is not a .wav file")
            wav_path, text_path = _contained_pair(lexical, folder)
            if wav_path is None or text_path is None:
                raise ValueError(f"{where}: wav {wav_name!r} or its transcript escapes the library folder")
            if not wav_path.is_file():
                raise FileNotFoundError(f"donor {donor_id}: clip missing: {wav_path}")
            if not text_path.is_file():
                raise FileNotFoundError(f"donor {donor_id}: transcript missing: {text_path}")
            for name in ("f0_hz", "age"):
                if isinstance(row.get(name), bool):
                    raise ValueError(f"{where}: {name} must be a number, not a bool")
            age = row.get("age")
            embedding = _manifest_embedding(row.get("embedding"), where)
            check_dim("embedding", embedding)
            quality = row.get("quality") or {}
            if not isinstance(quality, dict):
                raise ValueError(f"{where}: quality must be an object")
            bad_q = [k for k, v in quality.items() if isinstance(v, bool) and k != "passed"]
            if bad_q:
                raise ValueError(f"{where}: quality values {bad_q} must be numbers, not bools")
            wavlm = (_manifest_embedding(row["wavlm"], f"{where} wavlm")
                     if "wavlm" in row and row["wavlm"] is not None else np.zeros(0, dtype=np.float32))
            check_dim("wavlm", wavlm)
            egemaps = _manifest_vector(row.get("egemaps"), f"{where}: egemaps")
            check_dim("egemaps", egemaps)
            if row.get("manner") is not None and not isinstance(row.get("manner"), dict):
                raise ValueError(f"{where}: manner must be an object")
            synth = row.get("synth_profile")
            synth = {} if synth is None else synth
            if not isinstance(synth, dict):
                raise ValueError(f"{where}: synth_profile must be an object")
            _check_synth_profile(synth, f"{where}: synth_profile", check_dim)
            donors.append(Donor(
                id=donor_id, gender=gender, wav=wav_name, wav_path=wav_path, text_path=text_path,
                f0_hz=_finite_or_none(row.get("f0_hz")),
                age=float(age) if _is_number(age) and math.isfinite(float(age)) else None,
                embedding=embedding, manner=dict(row.get("manner") or {}),
                source=str(row.get("source") or ""), license=str(row.get("license") or ""),
                default_fallback=bool(row.get("default_fallback", False)), quality=dict(quality),
                f0_p10_hz=_number(row.get("f0_p10_hz"), f"{where}: f0_p10_hz", positive=True),
                f0_p90_hz=_number(row.get("f0_p90_hz"), f"{where}: f0_p90_hz", positive=True),
                f0_iqr_st=_number(row.get("f0_iqr_st"), f"{where}: f0_iqr_st"),
                vtl_cm=_number(row.get("vtl_cm"), f"{where}: vtl_cm", positive=True),
                arousal=_number(row.get("arousal"), f"{where}: arousal"),
                egemaps=egemaps, wavlm=wavlm,
                qc_score=_number(row.get("qc_score"), f"{where}: qc_score"),
                out_nisqa_mean=_number(row.get("out_nisqa_mean"), f"{where}: out_nisqa_mean"),
                manner_clips=_load_manner_clips(row.get("manner_clips"), folder, where),
                synth_profile=dict(synth)))
        missing = [g for g in GENDERS if not any(d.gender == g for d in donors)]
        if missing:
            raise ValueError(f"{manifest}: no donors of gender {', '.join(missing)}")
        means = _language_means(data.get("language_means"), str(manifest))
        stats_raw = data.get("egemaps_stats") or {}
        if not isinstance(stats_raw, dict):
            raise ValueError(f"{manifest}: egemaps_stats must be an object")
        stats = {k: _manifest_vector(stats_raw.get(k), f"{manifest}: egemaps_stats[{k}]") for k in ("mean", "std")
                 if stats_raw.get(k) is not None}
        stats = {k: v for k, v in stats.items() if v.size}  # an empty vector is no statistic
        if len(stats) == 2 and stats["mean"].size != stats["std"].size:
            raise ValueError(f"{manifest}: egemaps_stats mean and std have different sizes")
        if len(stats) != 2:
            stats = {}
        if stats and dims["egemaps"] and stats["mean"].size not in dims["egemaps"]:
            raise ValueError(f"{manifest}: egemaps_stats do not match the donors' eGeMAPS size")
        for lang, vectors in means.items():
            for kind, vector in vectors.items():
                if kind in dims and vector.size and dims[kind] and vector.size not in dims[kind]:
                    raise ValueError(f"{manifest}: language_means[{lang!r}][{kind!r}] has {vector.size} values, "
                                     f"the donors' vectors {sorted(dims[kind])}")
        wavlm_model = str(data.get("wavlm_model") or "")
        library = cls(donors_dir=folder, library_version=version, embedding_model=EMBEDDING_MODEL,
                      embedding_sha256=sha, donors=tuple(donors), schema=schema,
                      wavlm_model=wavlm_model, wavlm_layers=tuple(int(x) for x in layers),
                      egemaps_keys=tuple(egemaps_keys), language_means=means, egemaps_stats=stats)
        return library._without_foreign_features(str(manifest))._with_derived_stats()

    def _without_foreign_features(self, where: str) -> DonorLibrary:
        """The library without the WavLM / eGeMAPS features measured differently from this code
        (``stt.voice_profile``: ``WAVLM_MODEL`` + ``WAVLM_LAYERS``, ``EGEMAPS_KEYS``): comparing them with a
        speaker's profile would compare different spaces, so the feature is switched off (one warning) and the
        rest of the match still works. A manifest that does not state them (v1, hand-made) is trusted."""
        try:
            from stt.voice_profile import EGEMAPS_KEYS, WAVLM_LAYERS, WAVLM_MODEL
        except ImportError:  # pragma: no cover - the profile module ships with this one
            return self
        drop: list[str] = []
        if (self.wavlm_model and self.wavlm_model != WAVLM_MODEL) or \
                (self.wavlm_layers and tuple(self.wavlm_layers) != tuple(WAVLM_LAYERS)):
            drop.append("wavlm")
        if self.egemaps_keys and tuple(self.egemaps_keys) != tuple(EGEMAPS_KEYS):
            drop.append("egemaps")
        if not drop:
            return self
        log.warning("%s: the donors' %s features were measured differently from this code (%s): not compared",
                    where, " / ".join(drop), "; ".join(
                        f"wavlm {self.wavlm_model} layers {list(self.wavlm_layers)} vs {WAVLM_MODEL} "
                        f"{list(WAVLM_LAYERS)}" if k == "wavlm" else "egemaps keys differ" for k in drop))
        empty = np.zeros(0, dtype=np.float32)
        donors = tuple(replace(d, **{k: empty for k in drop},
                               synth_profile={k: v for k, v in d.synth_profile.items() if k not in drop})
                       for d in self.donors)
        means = {lang: {k: v for k, v in vectors.items() if k not in drop}
                 for lang, vectors in self.language_means.items()}
        stats = {} if "egemaps" in drop else dict(self.egemaps_stats)
        return replace(self, donors=donors, language_means=means, egemaps_stats=stats)

    def _with_derived_stats(self) -> DonorLibrary:
        """The Russian mean vectors and the eGeMAPS mean / std of the pool, computed from the donors when the
        manifest does not state them (v2 data of a hand-made or older manifest)."""
        means = {lang: dict(v) for lang, v in self.language_means.items()}
        ru = means.setdefault("ru", {})
        for kind in ("wavlm", "embedding"):
            if kind not in ru or not ru[kind].size:
                vectors = [_donor_vector(d, kind) for d in self.donors]
                vectors = [v for v in vectors if v.size]
                if len(vectors) >= 2 and len({v.size for v in vectors}) == 1:
                    ru[kind] = np.mean(vectors, axis=0).astype(np.float32)
        if not ru:
            means.pop("ru")
        stats = dict(self.egemaps_stats)
        if "mean" not in stats or "std" not in stats:
            rows = [_donor_vector(d, "egemaps") for d in self.donors]
            rows = [r for r in rows if r.size]
            if len(rows) >= 2 and len({r.size for r in rows}) == 1:
                arr = np.stack(rows)
                stats = {"mean": arr.mean(axis=0).astype(np.float32),
                         "std": np.maximum(arr.std(axis=0), 1e-6).astype(np.float32)}
        object.__setattr__(self, "language_means", means)
        object.__setattr__(self, "egemaps_stats", stats)
        return self

    @classmethod
    def cached(cls, donors_dir: Path | None = None) -> DonorLibrary:
        """``load`` once per manifest version (path, mtime, size)."""
        folder = Path(donors_dir or DEFAULT_DONORS_DIR).resolve()
        manifest = folder / MANIFEST_NAME
        try:
            stat = manifest.stat()
        except FileNotFoundError:
            raise FileNotFoundError(f"donor library manifest not found: {manifest} "
                                    f"({MISSING_LIBRARY_HINT})") from None
        key = (str(folder), stat.st_mtime_ns, stat.st_size)
        library = _CACHE.get(key)
        if library is None:
            library = cls.load(folder)
            _CACHE.clear()
            _CACHE[key] = library
        return library

    # ---- lookups

    def get(self, donor_id: str) -> Donor:
        for donor in self.donors:
            if donor.id == donor_id:
                return donor
        raise KeyError(f"unknown donor {donor_id!r} in library {self.library_version}")

    def has(self, donor_id: str) -> bool:
        return any(d.id == donor_id for d in self.donors)

    def find_by_wav(self, wav_path: Path) -> Donor | None:
        """The donor whose clip is ``wav_path`` (resolved; a ``#hash`` voice-id suffix is ignored), else None."""
        try:
            wanted = Path(str(wav_path).split("#", 1)[0]).resolve()
        except (OSError, ValueError):
            return None
        for donor in self.donors:
            if donor.wav_path == wanted or any(c.wav_path == wanted for c in donor.manner_clips.values()):
                return donor
        return None

    def spec_of_wav(self, wav_path: Path) -> str | None:
        """``ref:<id>`` (``ref:<id>@<manner>`` for a manner clip) of a donor clip path, else None."""
        try:
            wanted = Path(str(wav_path).split("#", 1)[0]).resolve()
        except (OSError, ValueError):
            return None
        for donor in self.donors:
            if donor.wav_path == wanted:
                return donor.spec
            for clip in donor.manner_clips.values():
                if clip.wav_path == wanted:
                    return ref_spec(donor.id, clip.name)
        return None

    def has_embeddings(self) -> bool:
        return any(d.embedding.size for d in self.donors)

    def embeddings_compatible(self, active_sha: str | None = None) -> bool:
        """Whether the donors' voice prints are in the same space as this process's prints.

        ``active_sha`` defaults to the SHA-256 of the ``resnet293-ft`` weights in use (``""`` without weights, as in
        offline tests). Not compatible when both hashes are known and differ, or when the library does not record
        its hash while the active weights are known (prints of unknown origin)."""
        active = active_embedding_sha256() if active_sha is None else str(active_sha or "")
        own = self.embedding_sha256 or ""
        if own and active:
            return own == active
        return not active  # a library of unknown print origin only fits when no weights are known either

    def by_gender(self, gender: str) -> list[Donor]:
        """Donors of ``gender``; any other value than "female" (``unknown``) takes the male donors."""
        wanted = "female" if gender == "female" else "male"
        pool = [d for d in self.donors if d.gender == wanted]
        return pool or list(self.donors)

    # ---- choices

    def default_voice(self, gender: str, hero_embeddings: Sequence[np.ndarray] = (), *,
                      collision_cos: float = HERO_COLLISION_COS) -> Donor:
        """The gender's default donor unless it sounds like a lead; then the best-screened donor that does not."""
        heroes = _hero_units(hero_embeddings)
        pool = self.by_gender(gender)
        hero_cos = {d.id: _max_hero_cos(_donor_vector(d, "embedding"), heroes) for d in pool}
        defaults = sorted((d for d in pool if d.default_fallback), key=lambda d: d.id)
        for donor in defaults:
            if hero_cos[donor.id] < collision_cos:
                return donor
        free = [d for d in pool if hero_cos[d.id] < collision_cos]
        if free:
            return min(free, key=lambda d: (-quality_score(d), hero_cos[d.id], d.id))
        log.warning("every %s donor sounds like a lead (cos >= %.2f): the least similar one is used",
                    gender, collision_cos)
        return min(pool, key=lambda d: (hero_cos[d.id], -quality_score(d), d.id))

    def crowd_voices(self, gender: str, count: int, *, first_id: str | None = None,
                     hero_embeddings: Sequence[np.ndarray] = (),
                     collision_cos: float = HERO_COLLISION_COS) -> list[Donor]:
        """Up to ``count`` distinct donors of ``gender`` for a crowd: ``first_id`` first, then donors far from the
        leads, spread in pitch (each next one the farthest in F0 from the ones taken)."""
        if count <= 0:
            return []
        heroes = _hero_units(hero_embeddings)
        pool = self.by_gender(gender)
        hero_cos = {d.id: _max_hero_cos(_donor_vector(d, "embedding"), heroes) for d in pool}
        chosen: list[Donor] = []
        if first_id is not None:
            first = next((d for d in pool if d.id == first_id), None)
            if first is not None:
                chosen.append(first)
        rest = sorted((d for d in pool if all(d.id != c.id for c in chosen)), key=lambda d: d.id)
        free = [d for d in rest if hero_cos[d.id] < collision_cos]
        colliding = sorted((d for d in rest if hero_cos[d.id] >= collision_cos), key=lambda d: (hero_cos[d.id], d.id))

        def spread(candidate: Donor) -> float:
            mine = _donor_value(candidate, "f0_median_hz")
            if not mine or mine <= 0:
                return 0.0
            gaps = [abs(math.log2(mine / other)) for other in (_donor_value(c, "f0_median_hz") for c in chosen)
                    if other and other > 0]
            return min(gaps) if gaps else 0.0

        while free and len(chosen) < count:
            if chosen:
                nxt = max(free, key=lambda d: (round(spread(d), 6), quality_score(d)))  # ties: smallest id
            else:
                nxt = min(free, key=lambda d: (not d.default_fallback, -quality_score(d), d.id))
            chosen.append(nxt)
            free.remove(nxt)
        for donor in colliding:
            if len(chosen) >= count:
                break
            chosen.append(donor)
        return chosen[:count]

    def has_vectors(self, kind: str) -> bool:
        """Whether any donor has a ``wavlm`` / ``embedding`` / ``egemaps`` vector (clip or closed loop)."""
        return any(_donor_vector(d, kind).size for d in self.donors)

    def has_twin_features(self) -> bool:
        """Whether any donor carries Voice Twin v2 features (timbre, voice quality, tract length, pitch spread)."""
        return any(_donor_vector(d, "wavlm").size or _donor_vector(d, "egemaps").size
                   or _donor_value(d, "vtl_cm") is not None or _donor_value(d, "f0_p10_hz") is not None
                   for d in self.donors)

    def source_means(self, language: str | None,
                     explicit: Mapping[str, Any] | None = None) -> dict[str, np.ndarray]:
        """Mean vectors of the target's language: the manifest's ``language_means[language]`` (measured on many
        speakers), else ``explicit`` (e.g. the mean over the episode's profiled speakers); empty without any."""
        out: dict[str, np.ndarray] = {}
        for source in (dict(self.language_means.get(str(language or ""), {})), dict(explicit or {})):
            for kind, vector in source.items():
                if str(kind) in out or kind not in ("wavlm", "embedding"):
                    continue
                arr = np.asarray(vector, dtype=np.float32).reshape(-1)
                if arr.size and np.isfinite(arr).all():
                    out[str(kind)] = arr
        return out

    def pick_donor(self, gender: str, *, target_embedding: np.ndarray | None = None,
                   target_f0_hz: float | None = None, target_age: float | None = None,
                   hero_embeddings: Sequence[np.ndarray] = (), scene_used: Collection[str] = (),
                   episode_counts: Mapping[str, int] | None = None,
                   collision_cos: float = HERO_COLLISION_COS,
                   strict_collision: bool = False,
                   target_profile: Any = None, target_language: str | None = None,
                   target_means: Mapping[str, Any] | None = None) -> tuple[Donor, dict[str, Any]]:
        """The voice twin of a speaker among the donors of ``gender`` and why (``match_info``).

        Eligibility tiers, strictest first: donors that do not sound like a lead (``collision_cos``), and among
        them donors nobody else in the scene uses (``scene_used``); a scene donor is reused only when no unused
        lead-safe donor is left. When every donor sounds like a lead the least similar ones are preferred
        (``hero_collision_fallback``), or ``ValueError`` with ``strict_collision``. Then the pitch gate
        (``pitch_gate``) and, in a large pool, the age gate.

        ``target_profile`` (an ``stt.voice_profile.VoiceProfile`` or its dict) brings the v2 features; with them and
        a library that has them the soft score is ``twin_score`` (``TWIN_WEIGHTS``), else the v1 score (voice
        print, median pitch, age). ``target_language`` / ``target_means`` centre the timbre and print vectors
        (``source_means``). ``match_info["spec"]`` is the voice to use: ``ref:<id>`` or, when the donor has manner
        clips and the target's arousal is known, ``ref:<id>@<manner>`` (``select_manner``)."""
        heroes = _hero_units(hero_embeddings)
        pool = self.by_gender(gender)
        target = TwinTarget.build(target_profile, embedding=target_embedding, f0_hz=target_f0_hz, age=target_age)
        counts = dict(episode_counts or {})
        used = set(scene_used)
        hero_cos = {d.id: _max_hero_cos(_donor_vector(d, "embedding"), heroes) for d in pool}
        hero_safe = [d for d in pool if hero_cos[d.id] < collision_cos]
        fallback = not hero_safe
        if fallback:
            if strict_collision:
                raise ValueError(f"every {gender} donor sounds like a lead (cos >= {collision_cos:.2f})")
            log.warning("every %s donor sounds like a lead (cos >= %.2f): the least similar ones are preferred",
                        gender, collision_cos)
            hero_safe = list(pool)
        unused = [d for d in hero_safe if d.id not in used]
        eligible = unused or hero_safe
        v2_library = self.schema == SCHEMA_V2
        gated, gate_st = pitch_gate(eligible, target.f0_median_hz) if v2_library else (list(eligible), None)
        excluded_by_age = 0
        if v2_library and target.age is not None and len(gated) >= AGE_GATE_MIN_POOL:
            aged = [d for d in gated
                    if (a := _donor_value(d, "age")) is None or abs(a - target.age) <= AGE_GATE_Y]
            if len(aged) >= PITCH_GATE_MIN_CANDIDATES:
                excluded_by_age = len(gated) - len(aged)
                gated = aged
        v2 = v2_library and target.has_v2 and self.has_twin_features()
        src_means = self.source_means(target_language, target_means) if v2 else {}
        centred = sorted(_centred_kinds(target, self, src_means)) if v2 else []
        has_target = bool(target.embedding.size) or target.f0_median_hz is not None or target.age is not None
        scored: list[tuple[float, float, str, Donor, dict[str, Any]]] = []
        for donor in gated:
            donor_print = _donor_vector(donor, "embedding")
            cos = (float(donor_print @ target.embedding)
                   if target.embedding.size and donor_print.size == target.embedding.size else None)
            f0s = f0_score(_donor_value(donor, "f0_median_hz"), target.f0_median_hz)
            ages = age_score(_donor_value(donor, "age"), target.age)
            components: dict[str, float] = {}
            if v2:
                components = twin_components(target, donor, self, src_means)
                weights = {k: TWIN_WEIGHTS[k] for k in components if TWIN_WEIGHTS.get(k, 0.0) > 0}
                base = (sum(weights[k] * components[k] for k in weights) / sum(weights.values())
                        if weights else 0.5)
            elif has_target:
                parts: list[tuple[float, float]] = []
                if target.embedding.size:
                    parts.append((W_COS, (cos + 1.0) / 2.0 if cos is not None else 0.5))
                if target.f0_median_hz is not None:
                    parts.append((W_F0, f0s if f0s is not None else 0.5))
                if target.age is not None:
                    parts.append((W_AGE, ages if ages is not None else 0.5))
                base = sum(w * v for w, v in parts) / sum(w for w, _ in parts)
            else:
                base = 0.5 * float(donor.default_fallback) + 0.5 * quality_score(donor)
            score = base
            conflict = donor.id in used
            if conflict:
                score -= SCENE_PENALTY
            score -= EPISODE_REUSE_PENALTY * int(counts.get(donor.id, 0))
            if fallback:
                score -= max(0.0, hero_cos[donor.id])
            info = {"donor": donor.id, "library_version": self.library_version, "score": round(score, 4),
                    "base_score": round(base, 4), "cos": None if cos is None else round(cos, 4),
                    "f0_score": None if f0s is None else round(f0s, 4),
                    "age_score": None if ages is None else round(ages, 4),
                    "max_hero_cos": round(hero_cos[donor.id], 4), "hero_collision_fallback": fallback,
                    "scene_conflict": conflict, "candidates": len(gated),
                    "excluded_by_heroes": 0 if fallback else len(pool) - len(hero_safe),
                    "excluded_by_scene": len(hero_safe) - len(eligible),
                    "excluded_by_pitch": len(eligible) - len(gated) - excluded_by_age,
                    "excluded_by_age": excluded_by_age,
                    "pitch_gate_st": gate_st, "twin": "v2" if v2 else "v1",
                    **({"components": {k: round(v, 4) for k, v in components.items()}} if components else {}),
                    **({"centred": centred} if centred else {})}
            scored.append((-round(score, 9), round(hero_cos[donor.id], 9), donor.id, donor, info))
        scored.sort(key=lambda row: (row[0], row[1], row[2]))
        _, _, _, best, info = scored[0]
        manner = select_manner(best, target.arousal)
        info = {**info, "spec": ref_spec(best.id, manner), **({"manner": manner} if manner else {})}
        return best, info


# --------------------------------------------------------------------------------------------------------------
# Voice Twin v2 features and score


_PROFILE_ALIASES = {"f0_median_hz": "f0_hz"}


def _donor_value(donor: Donor, name: str) -> float | None:
    """A scalar feature of the donor: what ESpeech produced with it (``synth_profile``) first, else its clip."""
    synth = donor.synth_profile or {}
    value = synth.get(name)
    if value is None and name == "f0_median_hz":
        value = synth.get("f0_hz")
    if _is_number(value) and math.isfinite(float(value)):
        return float(value)
    own = getattr(donor, _PROFILE_ALIASES.get(name, name), None)
    return float(own) if _is_number(own) and math.isfinite(float(own)) else None


def _donor_vector(donor: Donor, kind: str) -> np.ndarray:
    """``wavlm`` / ``embedding`` (unit) or ``egemaps`` (raw) of the donor, ``synth_profile`` first."""
    synth = (donor.synth_profile or {}).get(kind)
    if isinstance(synth, (list, tuple)) and synth and all(_is_number(x) for x in synth):
        arr = np.asarray(synth, dtype=np.float32)
        if np.isfinite(arr).all():
            return arr if kind == "egemaps" else _unit(arr)
    own = getattr(donor, kind, None)
    if own is None:
        return np.zeros(0, dtype=np.float32)
    return np.asarray(own, dtype=np.float32)


@dataclass
class TwinTarget:
    """The features of the person a donor is matched to (any may be missing)."""

    embedding: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    f0_median_hz: float | None = None
    f0_p10_hz: float | None = None
    f0_p90_hz: float | None = None
    vtl_cm: float | None = None
    age: float | None = None
    arousal: float | None = None
    egemaps: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    wavlm: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))

    @property
    def has_v2(self) -> bool:
        return bool(self.wavlm.size or self.egemaps.size or self.vtl_cm is not None or self.f0_p10_hz is not None)

    @classmethod
    def build(cls, profile: Any = None, *, embedding: Any = None, f0_hz: Any = None, age: Any = None) -> TwinTarget:
        """From a ``VoiceProfile`` (or its dict) and / or the v1 values. The profile (measured on the vocal stem)
        wins: an explicit value (the mixed episode audio, the speaker card) only fills what the profile lacks."""
        if profile is not None and not isinstance(profile, Mapping):
            to_dict = getattr(profile, "to_dict", None)
            profile = to_dict() if callable(to_dict) else vars(profile)
        prof: Mapping[str, Any] = profile or {}

        def num(value: Any, positive: bool = False) -> float | None:
            if not _is_number(value) or not math.isfinite(float(value)):
                return None
            return None if positive and float(value) <= 0 else float(value)

        vector = _unit(prof.get("embedding"))
        if not vector.size and embedding is not None:
            vector = _unit(embedding)
        f0 = _finite_or_none(prof.get("f0_median_hz"))
        if f0 is None:
            f0 = _finite_or_none(prof.get("f0_hz"))
        if f0 is None:
            f0 = _finite_or_none(f0_hz)
        age_value = num(prof.get("age"))
        if age_value is None:
            age_value = num(age)
        egemaps = prof.get("egemaps")
        ege = (np.asarray(egemaps, dtype=np.float32) if isinstance(egemaps, (list, tuple, np.ndarray))
               and len(egemaps) else np.zeros(0, dtype=np.float32))
        if ege.size and not np.isfinite(ege).all():
            ege = np.zeros(0, dtype=np.float32)
        return cls(embedding=vector, f0_median_hz=f0, f0_p10_hz=num(prof.get("f0_p10_hz"), True),
                   f0_p90_hz=num(prof.get("f0_p90_hz"), True), vtl_cm=num(prof.get("vtl_cm"), True),
                   age=age_value, arousal=num(prof.get("arousal")), egemaps=ege, wavlm=_unit(prof.get("wavlm")))


def _semitones(a: float | None, b: float | None) -> float | None:
    if not a or not b or a <= 0 or b <= 0:
        return None
    return abs(12.0 * math.log2(a / b))


def pitch_gate(donors: Sequence[Donor], target_f0_hz: float | None, *, width_st: float = PITCH_GATE_ST,
               step_st: float = PITCH_GATE_STEP_ST, min_candidates: int = PITCH_GATE_MIN_CANDIDATES,
               max_st: float = PITCH_GATE_MAX_ST) -> tuple[list[Donor], float | None]:
    """The donors whose median pitch is within ``width_st`` semitones of the target's, the window widened by
    ``step_st`` until ``min_candidates`` (or every donor) remain; donors without a pitch always pass. Returns
    ``(donors, final width)``; without a target pitch every donor passes (width None)."""
    pool = list(donors)
    if target_f0_hz is None or not pool:
        return pool, None
    need = min(min_candidates, len(pool))
    width = width_st
    while True:
        kept = [d for d in pool
                if (gap := _semitones(_donor_value(d, "f0_median_hz"), target_f0_hz)) is None or gap <= width]
        if len(kept) >= need or width >= max_st:
            return (kept or pool), round(width, 2)
        width += step_st


def _centred_cos(target: np.ndarray, donor: np.ndarray, target_mean: np.ndarray | None,
                 donor_mean: np.ndarray | None) -> float | None:
    if not target.size or donor.size != target.size:
        return None
    if (target_mean is not None and donor_mean is not None and target_mean.size == target.size
            and donor_mean.size == donor.size):
        t, d = _unit(target - target_mean), _unit(donor - donor_mean)
        if t.size and d.size:
            return float(t @ d)
    return float(_unit(target) @ _unit(donor))


def twin_components(target: TwinTarget, donor: Donor, library: DonorLibrary,
                    src_means: Mapping[str, np.ndarray] | None = None) -> dict[str, float]:
    """The soft-score similarities (0..1, 1 = the same) of a donor to the target, for the features the target has
    (a donor lacking one scores the neutral 0.5): ``wavlm`` and ``embedding`` (language-centred cosine when both
    language means are known), ``egemaps`` (z-scored by the pool), ``pitch`` (median, p10, p90), ``vtl``, ``age``."""
    src = dict(src_means or {})
    ru = library.language_means.get("ru", {})
    out: dict[str, float] = {}
    for kind in ("wavlm", "embedding"):
        vector = target.wavlm if kind == "wavlm" else target.embedding
        if not vector.size or not library.has_vectors(kind):  # a feature no donor has (or switched off): no term
            continue
        cos = _centred_cos(vector, _donor_vector(donor, kind), src.get(kind), ru.get(kind))
        out[kind] = 0.5 if cos is None else (cos + 1.0) / 2.0
    if target.egemaps.size and library.has_vectors("egemaps"):
        dv = _donor_vector(donor, "egemaps")
        mean, std = library.egemaps_stats.get("mean"), library.egemaps_stats.get("std")
        if dv.size == target.egemaps.size:
            if mean is not None and std is not None and mean.size == dv.size and std.size == dv.size:
                diff = (target.egemaps - dv) / egemaps_scale(mean, std)
            else:
                diff = (target.egemaps - dv) / np.maximum(np.abs(dv) + np.abs(target.egemaps), 1e-6)
            diff = np.clip(diff.astype(np.float64), -EGEMAPS_Z_CLIP, EGEMAPS_Z_CLIP)
            out["egemaps"] = float(math.exp(-float(np.sqrt(np.mean(diff ** 2))) / EGEMAPS_SCALE))
        else:
            out["egemaps"] = 0.5
    if target.f0_median_hz is not None:
        gaps = [g for g in (_semitones(_donor_value(donor, n), v) for n, v in
                            (("f0_median_hz", target.f0_median_hz), ("f0_p10_hz", target.f0_p10_hz),
                             ("f0_p90_hz", target.f0_p90_hz))) if g is not None]
        out["pitch"] = float(math.exp(-float(np.mean(gaps)) / PITCH_SCALE_ST)) if gaps else 0.5
    if target.vtl_cm is not None:
        dv_vtl = _donor_value(donor, "vtl_cm")
        out["vtl"] = 0.5 if dv_vtl is None else float(math.exp(-abs(dv_vtl - target.vtl_cm) / VTL_SCALE_CM))
    if target.age is not None:
        ages = age_score(_donor_value(donor, "age"), target.age)
        out["age"] = 0.5 if ages is None else ages
    return out


def egemaps_scale(mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """The pool's eGeMAPS std, floored at ``EGEMAPS_STD_REL`` of the mean's size and ``EGEMAPS_STD_MIN``: a
    feature (nearly) constant over a small pool must not blow its z-difference up."""
    std64, mean64 = np.asarray(std, dtype=np.float64), np.asarray(mean, dtype=np.float64)
    return np.maximum(np.maximum(std64, EGEMAPS_STD_REL * np.abs(mean64)), EGEMAPS_STD_MIN)


def _centred_kinds(target: TwinTarget, library: DonorLibrary, src_means: Mapping[str, np.ndarray]) -> set[str]:
    """The vectors (``wavlm`` / ``embedding``) of the target that are compared language-centred: both the source
    language's and the Russian donors' mean are known, of the target vector's size."""
    ru = library.language_means.get("ru", {})
    out: set[str] = set()
    for kind in ("wavlm", "embedding"):
        vector = target.wavlm if kind == "wavlm" else target.embedding
        src, own = src_means.get(kind), ru.get(kind)
        if vector.size and src is not None and own is not None and src.size == own.size == vector.size:
            out.add(kind)
    return out


def select_manner(donor: Donor, target_arousal: float | None) -> str | None:
    """The donor's manner clip closest in arousal to the target's (None: the main clip). Needs two or more manner
    clips with a known arousal and a target arousal; ties go to ``calm``."""
    if target_arousal is None or len(donor.manner_clips) < 2:
        return None
    rated = [c for c in donor.manner_clips.values() if c.arousal is not None]
    if len(rated) < 2:
        return None
    best = min(rated, key=lambda c: (abs(float(c.arousal) - float(target_arousal)), c.name != "calm", c.name))
    return best.name


def load_library(donors_dir: Path | None = None) -> DonorLibrary:
    """The (cached) donor library of ``donors_dir`` (default ``models/espeech_donors``)."""
    return DonorLibrary.cached(donors_dir)


def resolve_ref(spec: str, donors_dir: Path | None = None) -> Path:
    """The donor clip of ``ref:<donor_id>`` (``KeyError`` for an unknown donor, ``FileNotFoundError`` when its WAV
    or transcript is gone)."""
    donor_id, manner = parse_ref(spec)
    library = load_library(donors_dir)
    donor = library.get(donor_id)
    wav_name, wav_path, text_path = donor.wav, donor.wav_path, donor.text_path
    if manner is not None:
        clip = donor.manner_clips.get(manner)
        if clip is None:  # a manner the library no longer has: the donor's main clip is still the donor
            log.warning("donor %s has no %r clip in library %s: its main clip is used", donor_id, manner,
                        library.library_version)
        else:
            wav_name, wav_path, text_path = clip.wav, clip.wav_path, clip.text_path
    wav, text = _contained_pair(library.donors_dir / wav_name, library.donors_dir)
    if wav is None or text is None or wav != wav_path or text != text_path:
        raise ValueError(f"donor {donor_id}: clip or transcript outside the library folder: {wav_path}")
    if not wav_path.is_file():
        raise FileNotFoundError(f"donor {donor_id}: clip missing: {wav_path}")
    if not text_path.is_file():
        raise FileNotFoundError(f"donor {donor_id}: transcript missing: {text_path}")
    return wav_path


def resolve_voice_spec(spec: str, donors_dir: Path | None = None) -> str:
    """``ref:<donor_id>`` as an F5 line voice (``<wav path>#<content hash>``)."""
    if not is_ref_spec(spec):
        raise ValueError(f"not a donor voice spec: {spec!r}")
    from voiceover.engine_f5 import voice_id

    return voice_id(resolve_ref(spec, donors_dir))


# --------------------------------------------------------------------------------------------------------------
# features


def estimate_f0_hz(audio: np.ndarray, sample_rate: int = 16_000, *, fmin: float = 65.0,
                   fmax: float = 400.0) -> float | None:
    """Median pitch (Hz) of the voiced, loud frames of ``audio``; None for too short or unvoiced audio."""
    import librosa

    mono = np.asarray(audio, dtype=np.float32)
    if mono.ndim > 1:
        mono = mono.mean(axis=0 if mono.shape[0] < mono.shape[-1] else 1)
    frame = 2048 if sample_rate >= 22_050 else 1024
    hop = frame // 4
    if mono.size < frame * 2 or not np.isfinite(mono).all() or float(np.abs(mono).max(initial=0.0)) < 1e-4:
        return None
    f0 = librosa.yin(mono, fmin=fmin, fmax=fmax, sr=sample_rate, frame_length=frame, hop_length=hop)
    rms = librosa.feature.rms(y=mono, frame_length=frame, hop_length=hop)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    if n == 0:
        return None
    db = 20 * np.log10(np.maximum(rms, 1e-9))
    active = db > max(float(np.percentile(db, 95)) - 30.0, -60.0)
    keep = np.isfinite(f0) & (f0 > fmin * 1.05) & (f0 < fmax * 0.95) & active
    if int(keep.sum()) < 5:
        return None
    return round(float(np.median(f0[keep])), 2)


def robust_f0_hz(audio: np.ndarray, sample_rate: int = 16_000) -> float | None:
    """Median pitch by SwiftF0 (``stt.voice_profile.estimate_f0_swift``: under episode music and effects at 5 dB
    its median error is 0.34 semitones against 1.04 for ``librosa.yin``, benchmark B4), ``estimate_f0_hz`` when
    SwiftF0 is unavailable or hears nothing voiced."""
    try:
        from stt.voice_profile import estimate_f0_swift

        value = estimate_f0_swift(audio, sample_rate)
    except Exception as error:  # noqa: BLE001 - the ONNX model may be missing: the old estimate still works
        log.debug("SwiftF0 unavailable (%s): librosa.yin", error)
        value = None
    return value if value is not None else estimate_f0_hz(audio, sample_rate)


def _cue_span_s(cue: Mapping[str, Any]) -> tuple[float, float] | None:
    """A cue's (start, end) in seconds (cue times are milliseconds)."""
    try:
        start, end = float(cue["start"]) / 1000.0, float(cue["end"]) / 1000.0
    except (KeyError, TypeError, ValueError):
        return None
    return (start, end) if end > start else None


def _speaker_spans(subs: Sequence[Mapping[str, Any]]) -> dict[str, list[tuple[float, float]]]:
    spans: dict[str, list[tuple[float, float]]] = {}
    for cue in subs:
        span = _cue_span_s(cue)
        sid = cue.get("speaker")
        if span and sid:
            spans.setdefault(str(sid), []).append(span)
    for value in spans.values():
        value.sort()
    return spans


def _subtract(span: tuple[float, float], others: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    pieces = [span]
    for o_start, o_end in others:
        nxt: list[tuple[float, float]] = []
        for start, end in pieces:
            if o_end <= start or o_start >= end:
                nxt.append((start, end))
                continue
            if o_start > start:
                nxt.append((start, o_start))
            if o_end < end:
                nxt.append((o_end, end))
        pieces = nxt
    return pieces


def clean_spans(speaker: str, spans_by_speaker: Mapping[str, Sequence[tuple[float, float]]], *,
                min_s: float = MIN_FEATURE_SPAN_S, max_s: float = MAX_FEATURE_SPAN_S,
                total_s: float = MAX_FEATURE_TOTAL_S) -> list[tuple[float, float]]:
    """The speaker's cue spans without anybody else's cues, longest first, each cut to ``max_s``, up to
    ``total_s`` in all."""
    others = [s for sid, spans in spans_by_speaker.items() if sid != speaker for s in spans]
    pieces = [p for span in spans_by_speaker.get(speaker, []) for p in _subtract(span, others)
              if p[1] - p[0] >= min_s]
    pieces.sort(key=lambda p: (-(p[1] - p[0]), p[0]))
    picked: list[tuple[float, float]] = []
    total = 0.0
    for start, end in pieces:
        if total >= total_s:
            break
        end = min(end, start + max_s, start + (total_s - total))
        if end - start < min_s:
            continue
        picked.append((start, end))
        total += end - start
    return picked


def _source_offset_s(episode_dir: Path) -> float:
    """Where the episode's ``audio.wav`` starts in the source video (``source.json["start"]``, seconds; 0)."""
    path = episode_dir / "source.json"
    if not path.is_file():
        return 0.0
    try:
        source = json.loads(path.read_text(encoding="utf-8"))
        value = float(source.get("start") or 0.0) if isinstance(source, dict) else 0.0
    except (OSError, ValueError, TypeError) as error:
        log.warning("speaker features: %s not read (%s): no offset", path, error)
        return 0.0
    return value if math.isfinite(value) else 0.0


def _card_embedding(card: Mapping[str, Any], model: str) -> np.ndarray:
    """A card's voice print, only when it states it is in ``model``'s space (pyannote prints have the same size)."""
    if card.get("embedding") is None or str(card.get("embedding_model") or "") != model:
        return np.zeros(0, dtype=np.float32)
    return _unit(card["embedding"])


def extract_speaker_features(
    episode_dir: Path,
    speaker_ids: Collection[str],
    *,
    cards: Sequence[Mapping[str, Any]],
    subs: Sequence[Mapping[str, Any]],
    audio_path: Path | None = None,
    embedder: Callable[[np.ndarray], np.ndarray] | None = None,
    age_estimator: Any = None,
    embedding_model: str = EMBEDDING_MODEL,
) -> dict[str, dict[str, Any]]:
    """``{sid: {"embedding", "f0_hz", "age", "clean_s"}}`` of the speakers, from their clean cue spans in the
    episode's 16 kHz ``audio.wav`` (``embedder``: audio -> unit print in ``embedding_model``'s space,
    ``age_estimator.predict(audio) -> (age, probs)``). Without audio (or without a model) the card's age and a
    print the card records in the same space are used."""
    by_id = {str(c.get("id")): c for c in cards}
    out: dict[str, dict[str, Any]] = {}
    for sid in speaker_ids:
        card = by_id.get(str(sid), {})
        age = card.get("age")
        out[str(sid)] = {"embedding": _card_embedding(card, embedding_model),
                         "f0_hz": _finite_or_none(card.get("f0_hz")),
                         "age": float(age) if _is_number(age) and math.isfinite(float(age)) else None,
                         "clean_s": 0.0}
    path = Path(audio_path) if audio_path is not None else Path(episode_dir) / "audio.wav"
    if not path.is_file():
        return out
    from stt.audio import read_wav

    try:
        audio = read_wav(path, FEATURE_RATE)
    except (OSError, ValueError, RuntimeError) as error:
        log.warning("speaker features: %s not read (%s): card values used", path, error)
        return out
    offset_s = _source_offset_s(Path(episode_dir))
    spans_by_speaker = _speaker_spans(subs)
    n_samples = int(len(audio))
    for sid in speaker_ids:
        spans = clean_spans(str(sid), spans_by_speaker)
        pieces: list[np.ndarray] = []
        for s, e in spans:
            lo = min(max(round((s - offset_s) * FEATURE_RATE), 0), n_samples)
            hi = min(max(round((e - offset_s) * FEATURE_RATE), 0), n_samples)
            if hi > lo:
                pieces.append(audio[lo:hi])
        pieces = [p for p in pieces if p.size >= int(MIN_FEATURE_SPAN_S * FEATURE_RATE)]
        if not pieces:
            continue
        feats = out[str(sid)]
        weights = np.asarray([p.size for p in pieces], dtype=np.float64)
        feats["clean_s"] = round(float(weights.sum()) / FEATURE_RATE, 2)
        joined = np.concatenate(pieces)
        f0 = robust_f0_hz(joined, FEATURE_RATE)
        if f0 is not None:
            feats["f0_hz"] = f0
        if embedder is not None:
            vectors = [_unit(embedder(p)) for p in pieces]
            good = [(v, w) for v, w in zip(vectors, weights) if v.size]
            if good:
                mean = np.sum([v * w for v, w in good], axis=0)
                feats["embedding"] = _unit(mean)
        if age_estimator is not None:
            pairs: list[tuple[float, float]] = []
            for piece, weight in zip(pieces, weights):
                try:
                    value = float(age_estimator.predict(piece)[0])
                except Exception as error:  # noqa: BLE001 - age is optional
                    log.debug("age estimate failed for %s: %s", sid, error)
                    continue
                if math.isfinite(value):
                    pairs.append((value, float(weight)))
            if pairs:
                feats["age"] = round(float(np.average([a for a, _ in pairs], weights=[w for _, w in pairs])), 1)
    return out


def _read_mono(path: Path, rate: int) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != rate:
        import soxr

        audio = soxr.resample(audio, sr, rate)
    return np.ascontiguousarray(audio, dtype=np.float32)


def embed_clip(path: Path, embedder: Callable[[np.ndarray], np.ndarray], *, max_s: float = 12.0) -> np.ndarray:
    """Unit print of a reference clip (16 kHz, trailing silence trimmed, at most ``max_s``)."""
    import librosa

    audio = _read_mono(path, FEATURE_RATE)
    trimmed, _ = librosa.effects.trim(audio, top_db=40)
    trimmed = trimmed[: int(max_s * FEATURE_RATE)]
    return _unit(embedder(trimmed)) if trimmed.size >= FEATURE_RATE // 2 else np.zeros(0, dtype=np.float32)


def collect_hero_embeddings(
    cards: Sequence[Mapping[str, Any]],
    speaker_voices: Mapping[str, str],
    *,
    bank: Any = None,
    references_dir: Path | None = None,
    embedder: Callable[[np.ndarray], np.ndarray] | None = None,
    embedding_model: str = EMBEDDING_MODEL,
    min_speech_s: float = HERO_MIN_SPEECH_S,
    exclude_speakers: Collection[str] = (),
) -> list[np.ndarray]:
    """Voice prints (``embedding_model`` space) of the episode's leads: speakers with their own clip
    (``speaker_voices``, not a donor) and speakers with ``min_speech_s`` of speech or more. Speakers in
    ``exclude_speakers`` (the ones now getting a donor) are never leads, so nobody collides with themselves.

    Sources per lead, first that gives a print: the season bank's prints of the person in this space, the lead's
    own clip embedded by ``embedder``, the card's print (if it states the same space)."""
    from stt.voice_bank import lookup, person_key, print_model

    excluded = {str(s) for s in exclude_speakers}
    heroes: list[np.ndarray] = []
    for card in cards:
        sid = str(card.get("id") or "")
        if sid in excluded:
            continue
        voice = speaker_voices.get(sid)
        own_clip = bool(voice) and not is_ref_spec(voice) and not str(voice).startswith(("teratts:", "vosk:"))
        speech = float(card.get("speech_s") or 0.0)
        if not own_clip and speech < min_speech_s:
            continue
        vector = np.zeros(0, dtype=np.float32)
        if bank is not None and person_key(dict(card)):
            prints = [p for p in getattr(bank, "prints", [])
                      if print_model(p) == embedding_model and p.get("embedding")]
            hits: list[np.ndarray] = []
            pool = list(prints)
            while pool:
                i = lookup([(None, p) for p in pool], dict(card), bank)
                if i is None:
                    break
                hits.append(_unit(pool.pop(i)["embedding"]))
            hits = [h for h in hits if h.size]
            if hits:
                vector = _unit(np.mean(hits, axis=0))
        if not vector.size and own_clip and embedder is not None:
            clip = Path(str(voice).split("#", 1)[0])
            if not clip.is_absolute() and references_dir is not None:
                clip = Path(references_dir) / clip
            if clip.is_file():
                try:
                    vector = embed_clip(clip, embedder)
                except (OSError, ValueError, RuntimeError) as error:
                    log.warning("lead print of %s not made from %s: %s", sid, clip, error)
        if not vector.size:
            vector = _card_embedding(card, embedding_model)
        if vector.size:
            heroes.append(vector)
    return heroes


# --------------------------------------------------------------------------------------------------------------
# assignment


def _scene_neighbours(spans_by_speaker: Mapping[str, Sequence[tuple[float, float]]],
                      window_s: float = SCENE_WINDOW_S) -> dict[str, set[str]]:
    """Speakers that have a cue within ``window_s`` of one of each speaker's cues.

    Two cues are close when ``sb < ea + window`` and ``sa < eb + window``: the intervals ``[s, e + window)``
    overlap. One sweep over them sorted by start, with a heap of the open ones (``O(C log C)`` plus the pairs)."""
    near: dict[str, set[str]] = {sid: set() for sid in spans_by_speaker}
    events = sorted((float(s), float(e) + window_s, sid) for sid, spans in spans_by_speaker.items()
                    for s, e in spans)
    heap: list[tuple[float, str]] = []
    open_count: dict[str, int] = {}
    for start, end, sid in events:
        while heap and heap[0][0] <= start:
            _, gone = heapq.heappop(heap)
            open_count[gone] -= 1
            if not open_count[gone]:
                del open_count[gone]
        for other in open_count:
            if other != sid:
                near[sid].add(other)
                near[other].add(sid)
        heapq.heappush(heap, (end, sid))
        open_count[sid] = open_count.get(sid, 0) + 1
    return near


def assign_episode_donors(
    episode_dir: Path,
    speakers: Mapping[str, str],
    *,
    library: DonorLibrary,
    standins: dict[str, dict[str, Any]],
    cards: Sequence[dict[str, Any]],
    subs: Sequence[dict[str, Any]],
    bank: Any = None,
    hero_embeddings: Sequence[np.ndarray] = (),
    speaker_features: Mapping[str, Mapping[str, Any]] | None = None,
    persist_keys: Collection[str] | None = None,
    speaker_profiles: Mapping[str, Any] | None = None,
    target_language: str | None = None,
    target_means: Mapping[str, Any] | None = None,
) -> tuple[dict[str, str], dict[str, dict[str, Any]], bool]:
    """A donor (``ref:<donor_id>``) for every speaker of ``speakers`` (``{sid: gender}``).

    Returns ``(sid -> ref spec, sid -> match info, whether standins changed)``. People with a season key (a name,
    an identity, a person id; or a sid listed in ``persist_keys``) keep their donor in ``standins`` (edited in
    place; the caller writes the file): a valid ``ref:`` entry is kept as is, a legacy or unknown one is migrated to
    a matched donor, a new person gets one. Unnamed speakers get a donor for this episode only. Speakers in one
    scene (cues within ``SCENE_WINDOW_S``) get different donors where the library allows.

    ``speaker_profiles`` (``{sid: VoiceProfile or dict}``, measured on the vocal stem) bring the Voice Twin v2
    features; ``target_language`` / ``target_means`` centre them (``DonorLibrary.pick_donor``). A matched donor with
    manner clips is given as ``ref:<id>@<manner>``, and a season person keeps that exact voice."""
    from stt.voice_bank import find_standin, person_key

    persist = set(persist_keys or ())
    by_id = {str(c.get("id")): c for c in cards}
    spans_by_speaker = _speaker_spans(subs)
    neighbours = _scene_neighbours({sid: spans_by_speaker.get(sid, []) for sid in speakers})
    feats = dict(speaker_features or {})
    profiles = dict(speaker_profiles or {})
    episode = Path(episode_dir).name
    before = json.dumps(standins, sort_keys=True, ensure_ascii=False)

    def first_seen(sid: str) -> float:
        spans = spans_by_speaker.get(sid)
        return spans[0][0] if spans else math.inf

    mapping: dict[str, str] = {}
    info: dict[str, dict[str, Any]] = {}
    counts: dict[str, int] = {}

    def season_key(sid: str) -> str | None:
        card = by_id.get(sid, {})
        key = person_key(dict(card)) if card else None
        if key:
            return key
        pid = card.get("person_id")
        if pid:
            return str(pid)
        return sid if sid in persist else None

    def wanted(sid: str) -> dict[str, Any] | str:
        card = by_id.get(sid)
        if card and (person_key(dict(card)) or card.get("person_id")):
            return dict(card)
        return season_key(sid) or sid

    def choose(sid: str, gender: str) -> tuple[Donor, dict[str, Any]]:
        card = by_id.get(sid, {})
        feat = feats.get(sid, {})
        target = feat.get("embedding")
        if target is None or not _unit(target).size:
            target = _card_embedding(card, library.embedding_model)
        f0 = feat.get("f0_hz", card.get("f0_hz"))
        age = feat.get("age", card.get("age"))
        used = {parse_ref_id(mapping[n]) for n in neighbours.get(sid, ()) if n in mapping}
        return library.pick_donor(gender, target_embedding=target, target_f0_hz=f0,
                                  target_age=age if _is_number(age) else None,
                                  hero_embeddings=hero_embeddings, scene_used=used, episode_counts=counts,
                                  target_profile=profiles.get(sid), target_language=target_language,
                                  target_means=target_means)

    def gender_fits(donor_id: str, sid: str) -> bool:
        """A stored donor still fits when the speaker's gender is unknown or the donor's own."""
        gender = str(speakers.get(sid) or "unknown")
        return gender not in GENDERS or library.get(donor_id).gender == gender

    def stored_ref(known: str | None) -> str:
        """The stored ``ref:`` stand-in of a library donor ("" for none / legacy / unknown donor); a manner the
        library no longer has falls back to the donor's main clip."""
        voice = standins[known].get("voice") if known is not None else None
        if not is_ref_spec(voice):
            return ""
        try:
            donor_id, manner = parse_ref(str(voice))
        except ValueError:
            return ""
        if not library.has(donor_id):
            return ""
        return ref_spec(donor_id, manner if manner in library.get(donor_id).manner_clips else None)

    def take(sid: str, spec: str, match: dict[str, Any]) -> None:
        donor_id = parse_ref_id(spec)
        mapping[sid] = spec
        info[sid] = match
        counts[donor_id] = counts.get(donor_id, 0) + 1

    order = sorted(speakers, key=lambda s: (first_seen(s), s))
    # 1) season people whose stored donor stays: known before anybody is matched (they fix the scene's voices)
    pending: list[str] = []
    for sid in order:
        key = season_key(sid)
        if key is None:
            pending.append(sid)
            continue
        known = find_standin(standins, wanted(sid), bank)
        stored = stored_ref(known)
        # a stored donor of the other gender (the speaker's gender became known) is migrated in pass 2
        if known is not None and stored and gender_fits(parse_ref_id(stored), sid):
            take(sid, stored, {"donor": parse_ref_id(stored), "kind": "standin_kept", "standin_key": known,
                               "library_version": standins[known].get("library_version")})
            continue
        pending.append(sid)
    # 2) the rest in order of appearance
    for sid in pending:
        gender = str(speakers[sid] or "unknown")
        key = season_key(sid)
        if key is not None:
            # another cluster of the same person may have stored a fitting donor earlier in this pass: share it
            known = find_standin(standins, wanted(sid), bank)
            stored = stored_ref(known)
            if known is not None and stored and gender_fits(parse_ref_id(stored), sid):
                take(sid, stored, {"donor": parse_ref_id(stored), "kind": "standin_kept", "standin_key": known,
                                   "library_version": standins[known].get("library_version")})
                continue
        donor, match = choose(sid, gender)
        spec = str(match.get("spec") or donor.spec)
        if key is None:
            take(sid, spec, {**match, "kind": "episode_cameo"})
            continue
        card = by_id.get(sid, {})
        known = find_standin(standins, wanted(sid), bank)
        if known is not None:
            old = standins[known].get("voice")
            entry = standins[known]
            entry.update(voice=spec, library_version=library.library_version,
                         gender=gender if gender in GENDERS else donor.gender)
            if old != spec:
                entry["migrated_from"] = old
            take(sid, spec, {**match, "kind": "standin_migrated", "standin_key": known, "migrated_from": old})
            continue
        pid = card.get("person_id") or (bank.find_person(key) if bank is not None and hasattr(bank, "find_person")
                                        else None)
        store_key = key if key not in standins or not pid else str(pid)  # two people of one name: keyed by id
        standins[store_key] = {"voice": spec, "gender": gender, "episode": episode,
                               "library_version": library.library_version,
                               **({"person_id": pid} if pid else {})}
        take(sid, spec, {**match, "kind": "standin_new", "standin_key": store_key})
    changed = json.dumps(standins, sort_keys=True, ensure_ascii=False) != before
    return mapping, info, changed


# --------------------------------------------------------------------------------------------------------------
# Voice Twin v2: profiles from the vocal stem and per-line twins


def extract_speaker_profiles(
    vocals: np.ndarray,
    sample_rate: int,
    speaker_ids: Collection[str],
    *,
    subs: Sequence[Mapping[str, Any]],
    profiler: Any,
    offset_s: float = 0.0,
) -> dict[str, Any]:
    """``{sid: VoiceProfile}`` of the speakers from their clean cue spans (``clean_spans``: nobody else talking,
    longest first, up to ``MAX_FEATURE_TOTAL_S``) in the episode's vocal stem (``offset_s``: media time of its first
    sample). Calm spans are preferred (``stt.voice_profile.aggregate_profiles``); a speaker without a usable span is
    left out."""
    spans_by_speaker = _speaker_spans(subs)
    out: dict[str, Any] = {}
    for sid in speaker_ids:
        spans = clean_spans(str(sid), spans_by_speaker)
        if not spans:
            continue
        profile = profiler.profile_spans(vocals, spans, sample_rate=sample_rate, offset_s=offset_s)
        if profile is not None:
            out[str(sid)] = profile
    return out


def episode_language_means(profiles: Sequence[Any], *, min_speakers: int = 6) -> dict[str, np.ndarray]:
    """Mean ``wavlm`` / ``embedding`` vectors over an episode's profiled speakers (centring when the library knows no
    mean of the episode's language); empty below ``min_speakers`` profiles with the vector."""
    out: dict[str, np.ndarray] = {}
    for kind in ("wavlm", "embedding"):
        vectors = []
        for prof in profiles:
            value = prof.get(kind) if isinstance(prof, Mapping) else getattr(prof, kind, None)
            vec = _unit(value)
            if vec.size:
                vectors.append(vec)
        if len(vectors) >= min_speakers and len({v.size for v in vectors}) == 1:
            out[kind] = np.mean(vectors, axis=0).astype(np.float32)
    return out


@dataclass
class LineTarget:
    """A line that needs a donor of its own: ``key`` is ``(start_ms, end_ms)`` of the line, ``reason`` why it has no
    voice (``gender_by_voice``, ``unknown_gender``, ``no_speaker_voice``, ...), ``profile`` its vocal-stem profile."""

    key: tuple[int, int]
    gender: str
    speaker: str = ""
    reason: str = "no_speaker_voice"
    profile: Any = None


def _profile_f0(profile: Any) -> float | None:
    if profile is None:
        return None
    value = profile.get("f0_median_hz") if isinstance(profile, Mapping) else getattr(profile, "f0_median_hz", None)
    return _finite_or_none(value)


def group_line_targets(lines: Sequence[LineTarget], *, gap_s: float = LINE_GROUP_GAP_S,
                       max_pitch_st: float = LINE_GROUP_MAX_PITCH_ST) -> list[list[LineTarget]]:
    """Neighbouring lines of one speaker and gender, at most ``gap_s`` apart, whose pitches do not differ more than
    ``max_pitch_st`` semitones, in one group (one donor: the voice does not flicker between a person's lines).
    Other people's lines in between do not break a group (``A B A`` within ``gap_s``: A's two lines are one group).
    Lines without a speaker stay alone. Groups come in the order of their first line."""
    groups: list[list[LineTarget]] = []
    open_groups: dict[tuple[str, str], list[LineTarget]] = {}  # the latest group of each speaker and gender
    for line in sorted(lines, key=lambda x: (x.key[0], x.key[1])):
        who = (line.speaker, line.gender)
        last = open_groups.get(who) if line.speaker else None
        if last is not None and line.key[0] - max(x.key[1] for x in last) <= gap_s * 1000:
            pitches = [f for f in (_profile_f0(x.profile) for x in last) if f]
            mine = _profile_f0(line.profile)
            if not pitches or mine is None or (_semitones(float(np.median(pitches)), mine) or 0.0) <= max_pitch_st:
                last.append(line)
                continue
        group = [line]
        groups.append(group)
        if line.speaker:
            open_groups[who] = group
    groups.sort(key=lambda g: (g[0].key[0], g[0].key[1]))
    return groups


def assign_line_donors(
    lines: Sequence[LineTarget | Mapping[str, Any]],
    *,
    library: DonorLibrary,
    hero_embeddings: Sequence[np.ndarray] = (),
    speaker_donors: Mapping[str, str] | None = None,
    subs: Sequence[Mapping[str, Any]] = (),
    episode_counts: Mapping[str, int] | None = None,
    target_language: str | None = None,
    target_means: Mapping[str, Any] | None = None,
    gap_s: float = LINE_GROUP_GAP_S,
    max_pitch_st: float = LINE_GROUP_MAX_PITCH_ST,
) -> tuple[dict[tuple[int, int], str], dict[tuple[int, int], dict[str, Any]]]:
    """A donor twin (``ref:<id>[@<manner>]``) for single lines without a voice of their own.

    The lines are grouped (``group_line_targets``); each group's profiles are aggregated (calm spans preferred) and
    matched with ``DonorLibrary.pick_donor`` among the donors of the group's gender, away from the leads
    (``hero_embeddings``) and, where the library allows, from the donors of the other speakers (``speaker_donors``:
    ``{sid: voice spec}``) and other people's line groups talking within ``SCENE_WINDOW_S``. A speaker's own
    earlier groups never count as the scene's other voices: a later group of the same speaker and gender within
    ``SCENE_WINDOW_S`` whose pitch fits (``max_pitch_st``) keeps that group's donor (``reused_group``), so one
    person does not change voice between nearby lines. A group without any profile gets no donor (its lines keep
    the gender's default voice). Returns ``({line key: spec}, {line key: match info})``."""
    from stt.voice_profile import aggregate_profiles

    targets = [x if isinstance(x, LineTarget) else LineTarget(
        key=(int(x["key"][0]), int(x["key"][1])), gender=str(x.get("gender") or ""), speaker=str(x.get("speaker") or ""),
        reason=str(x.get("reason") or "no_speaker_voice"), profile=x.get("profile")) for x in lines]
    targets = [t for t in targets if t.gender in GENDERS]
    spans_by_speaker = _speaker_spans(subs)
    window_ms = SCENE_WINDOW_S * 1000.0
    counts: dict[str, int] = dict(episode_counts or {})
    speaker_refs: dict[str, str] = {}
    for sid, spec in (speaker_donors or {}).items():
        try:
            speaker_refs[str(sid)] = parse_ref_id(str(spec))
        except ValueError:
            continue
    assigned: list[_AssignedGroup] = []  # the line groups matched so far
    refs: dict[tuple[int, int], str] = {}
    infos: dict[tuple[int, int], dict[str, Any]] = {}
    for group in group_line_targets(targets, gap_s=gap_s, max_pitch_st=max_pitch_st):
        profiles = [t.profile for t in group if t.profile is not None]
        if not profiles:
            continue
        profile = aggregate_profiles(profiles)
        if profile is None:
            continue
        start, end = float(group[0].key[0]), float(max(t.key[1] for t in group))
        speaker, gender = group[0].speaker, group[0].gender
        f0 = _profile_f0(profile)
        own = None
        if speaker:  # the speaker's latest group of this gender nearby, when the pitch fits: the same voice
            mine = [a for a in assigned if a.speaker == speaker and a.gender == gender
                    and start - a.end <= window_ms]
            if mine:
                last = max(mine, key=lambda a: a.end)
                gap = _semitones(last.f0, f0) if last.f0 and f0 else None
                if gap is None or gap <= max_pitch_st:
                    own = last
        if own is not None:
            donor_id, spec, match = own.donor_id, own.spec, {**own.match, "reused_group": True}
        else:
            used = {donor for sid, donor in speaker_refs.items() if sid != speaker
                    and any(s * 1000 < end + window_ms and start < e * 1000 + window_ms
                            for s, e in spans_by_speaker.get(sid, []))}
            used.update(a.donor_id for a in assigned if (not speaker or a.speaker != speaker)
                        and a.start < end + window_ms and start < a.end + window_ms)
            donor, match = library.pick_donor(gender, target_profile=profile, hero_embeddings=hero_embeddings,
                                              scene_used=used, episode_counts=counts,
                                              target_language=target_language, target_means=target_means)
            donor_id, spec = donor.id, str(match.get("spec") or donor.spec)
        counts[donor_id] = counts.get(donor_id, 0) + 1
        assigned.append(_AssignedGroup(start=start, end=end, donor_id=donor_id, spec=spec, speaker=speaker,
                                       gender=gender, f0=f0, match=match))
        for t in group:
            refs[t.key] = spec
            infos[t.key] = {**match, "kind": "line_twin", "reason": t.reason, "group_lines": len(group),
                            "group_profiled": len(profiles), "is_mixed": bool(profile.is_mixed)}
    return refs, infos


@dataclass
class _AssignedGroup:
    """A line group already matched by ``assign_line_donors`` (times in milliseconds)."""

    start: float
    end: float
    donor_id: str
    spec: str
    speaker: str
    gender: str
    f0: float | None
    match: dict[str, Any]
