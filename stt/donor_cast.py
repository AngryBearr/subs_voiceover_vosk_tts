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
"""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import math
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

REF_PREFIX = "ref:"
MANIFEST_NAME = "donors_manifest.json"
SCHEMA = "espeech-donors-v1"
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


def parse_ref_id(spec: str) -> str:
    """The donor id of ``ref:<donor_id>`` (``ValueError`` for anything else or an unsafe id)."""
    if not is_ref_spec(spec):
        raise ValueError(f"not a donor voice spec: {spec!r}")
    raw = spec[len(REF_PREFIX):]
    if raw != raw.strip():
        raise ValueError(f"donor id with surrounding whitespace in {spec!r}")
    donor_id = raw
    if not _SAFE_ID.fullmatch(donor_id):
        raise ValueError(f"invalid donor id in {spec!r}")
    return donor_id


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
class Donor:
    """One donor voice of the library."""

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

    @property
    def spec(self) -> str:
        return f"{REF_PREFIX}{self.id}"


_CACHE: dict[tuple[str, int, int], DonorLibrary] = {}


def _inside(path: Path, folder: Path) -> bool:
    try:
        return path.resolve().is_relative_to(folder.resolve())
    except (OSError, ValueError):
        return False


def _contained_pair(lexical_wav: Path, folder: Path) -> tuple[Path | None, Path | None]:
    """``(wav, txt)`` resolved (symlinks followed), or ``(None, None)`` when either escapes ``folder``.

    The transcript is looked up beside the clip's lexical path *and* checked after resolving, so a ``.txt``
    symlink pointing out of the library is refused as well as a ``.wav`` one."""
    try:
        root = folder.resolve()
        wav = lexical_wav.resolve()
        text = lexical_wav.with_suffix(".txt").resolve()
    except (OSError, ValueError):
        return None, None
    if not wav.is_relative_to(root) or not text.is_relative_to(root):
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


@dataclass(frozen=True, eq=False)
class DonorLibrary:
    """The donor clips with their voice features (``donors_manifest.json``)."""

    donors_dir: Path
    library_version: str
    embedding_model: str
    embedding_sha256: str
    donors: tuple[Donor, ...]

    # ---- loading

    @classmethod
    def load(cls, donors_dir: Path | None = None) -> DonorLibrary:
        """Read and validate ``<donors_dir>/donors_manifest.json`` (``FileNotFoundError`` / ``ValueError``)."""
        folder = Path(donors_dir or DEFAULT_DONORS_DIR).resolve()
        manifest = folder / MANIFEST_NAME
        if not manifest.is_file():
            raise FileNotFoundError(f"donor library manifest not found: {manifest} "
                                    "(build it: python -m stt.donor_build)")
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"{manifest}: not valid JSON ({error})") from error
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            found = data.get("schema") if isinstance(data, dict) else None
            raise ValueError(f"{manifest}: schema must be {SCHEMA!r}, got {found!r}")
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
        donors: list[Donor] = []
        seen: set[str] = set()
        dims: set[int] = set()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"{manifest}: a donor entry is not an object: {row!r}")
            donor_id = str(row.get("id") or "")
            if not _SAFE_ID.fullmatch(donor_id):
                raise ValueError(f"{manifest}: invalid donor id {donor_id!r}")
            if donor_id in seen:
                raise ValueError(f"{manifest}: duplicate donor id {donor_id!r}")
            seen.add(donor_id)
            gender = str(row.get("gender") or "")
            if gender not in GENDERS:
                raise ValueError(f"{manifest}: donor {donor_id}: gender must be male or female, got {gender!r}")
            wav_name = str(row.get("wav") or f"{donor_id}.wav")
            lexical = folder / wav_name
            if lexical.suffix.lower() != ".wav":
                raise ValueError(f"{manifest}: donor {donor_id}: wav {wav_name!r} is not a .wav file")
            wav_path, text_path = _contained_pair(lexical, folder)
            if wav_path is None or text_path is None:
                raise ValueError(f"{manifest}: donor {donor_id}: wav {wav_name!r} or its transcript escapes "
                                 "the library folder")
            if not wav_path.is_file():
                raise FileNotFoundError(f"donor {donor_id}: clip missing: {wav_path}")
            if not text_path.is_file():
                raise FileNotFoundError(f"donor {donor_id}: transcript missing: {text_path}")
            for name in ("f0_hz", "age"):
                if isinstance(row.get(name), bool):
                    raise ValueError(f"{manifest}: donor {donor_id}: {name} must be a number, not a bool")
            age = row.get("age")
            embedding = _manifest_embedding(row.get("embedding"), f"{manifest}: donor {donor_id}")
            if embedding.size:
                dims.add(int(embedding.size))
                if len(dims) > 1:
                    raise ValueError(f"{manifest}: donor embeddings have different sizes {sorted(dims)}")
            quality = row.get("quality") or {}
            if not isinstance(quality, dict):
                raise ValueError(f"{manifest}: donor {donor_id}: quality must be an object")
            bad_q = [k for k, v in quality.items() if isinstance(v, bool) and k != "passed"]
            if bad_q:
                raise ValueError(f"{manifest}: donor {donor_id}: quality values {bad_q} must be numbers, not bools")
            donors.append(Donor(
                id=donor_id, gender=gender, wav=wav_name, wav_path=wav_path, text_path=text_path,
                f0_hz=_finite_or_none(row.get("f0_hz")),
                age=float(age) if _is_number(age) and math.isfinite(float(age)) else None,
                embedding=embedding, manner=dict(row.get("manner") or {}),
                source=str(row.get("source") or ""), license=str(row.get("license") or ""),
                default_fallback=bool(row.get("default_fallback", False)), quality=dict(quality)))
        missing = [g for g in GENDERS if not any(d.gender == g for d in donors)]
        if missing:
            raise ValueError(f"{manifest}: no donors of gender {', '.join(missing)}")
        return cls(donors_dir=folder, library_version=version, embedding_model=EMBEDDING_MODEL,
                   embedding_sha256=sha, donors=tuple(donors))

    @classmethod
    def cached(cls, donors_dir: Path | None = None) -> DonorLibrary:
        """``load`` once per manifest version (path, mtime, size)."""
        folder = Path(donors_dir or DEFAULT_DONORS_DIR).resolve()
        manifest = folder / MANIFEST_NAME
        try:
            stat = manifest.stat()
        except FileNotFoundError:
            raise FileNotFoundError(f"donor library manifest not found: {manifest}") from None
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
            if donor.wav_path == wanted:
                return donor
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
        hero_cos = {d.id: _max_hero_cos(d.embedding, heroes) for d in pool}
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
        hero_cos = {d.id: _max_hero_cos(d.embedding, heroes) for d in pool}
        chosen: list[Donor] = []
        if first_id is not None:
            first = next((d for d in pool if d.id == first_id), None)
            if first is not None:
                chosen.append(first)
        rest = sorted((d for d in pool if all(d.id != c.id for c in chosen)), key=lambda d: d.id)
        free = [d for d in rest if hero_cos[d.id] < collision_cos]
        colliding = sorted((d for d in rest if hero_cos[d.id] >= collision_cos), key=lambda d: (hero_cos[d.id], d.id))

        def spread(candidate: Donor) -> float:
            if candidate.f0_hz is None:
                return 0.0
            gaps = [abs(math.log2(candidate.f0_hz / c.f0_hz)) for c in chosen if c.f0_hz]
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

    def pick_donor(self, gender: str, *, target_embedding: np.ndarray | None = None,
                   target_f0_hz: float | None = None, target_age: float | None = None,
                   hero_embeddings: Sequence[np.ndarray] = (), scene_used: Collection[str] = (),
                   episode_counts: Mapping[str, int] | None = None,
                   collision_cos: float = HERO_COLLISION_COS,
                   strict_collision: bool = False) -> tuple[Donor, dict[str, Any]]:
        """The voice twin of a speaker among the donors of ``gender`` and why (``match_info``).

        Eligibility tiers, strictest first: donors that do not sound like a lead (``collision_cos``), and among
        them donors nobody else in the scene uses (``scene_used``); a scene donor is reused only when no unused
        lead-safe donor is left. When every donor sounds like a lead the least similar ones are preferred
        (``hero_collision_fallback``), or ``ValueError`` with ``strict_collision``."""
        heroes = _hero_units(hero_embeddings)
        pool = self.by_gender(gender)
        target = _unit(target_embedding)
        target_f0 = _finite_or_none(target_f0_hz)
        age_target = float(target_age) if _is_number(target_age) and math.isfinite(float(target_age)) else None
        counts = dict(episode_counts or {})
        used = set(scene_used)
        hero_cos = {d.id: _max_hero_cos(d.embedding, heroes) for d in pool}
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
        has_target = bool(target.size) or target_f0 is not None or age_target is not None
        scored: list[tuple[float, float, str, Donor, dict[str, Any]]] = []
        for donor in eligible:
            cos = float(donor.embedding @ target) if target.size and donor.embedding.size == target.size else None
            f0s = f0_score(donor.f0_hz, target_f0)
            ages = age_score(donor.age, age_target)
            if has_target:
                parts: list[tuple[float, float]] = []
                if target.size:
                    parts.append((W_COS, (cos + 1.0) / 2.0 if cos is not None else 0.5))
                if target_f0 is not None:
                    parts.append((W_F0, f0s if f0s is not None else 0.5))
                if age_target is not None:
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
                    "scene_conflict": conflict, "candidates": len(eligible),
                    "excluded_by_heroes": 0 if fallback else len(pool) - len(hero_safe),
                    "excluded_by_scene": len(hero_safe) - len(eligible)}
            scored.append((-round(score, 9), round(hero_cos[donor.id], 9), donor.id, donor, info))
        scored.sort(key=lambda row: (row[0], row[1], row[2]))
        _, _, _, best, info = scored[0]
        return best, info


def load_library(donors_dir: Path | None = None) -> DonorLibrary:
    """The (cached) donor library of ``donors_dir`` (default ``models/espeech_donors``)."""
    return DonorLibrary.cached(donors_dir)


def resolve_ref(spec: str, donors_dir: Path | None = None) -> Path:
    """The donor clip of ``ref:<donor_id>`` (``KeyError`` for an unknown donor, ``FileNotFoundError`` when its WAV
    or transcript is gone)."""
    donor_id = parse_ref_id(spec)
    library = load_library(donors_dir)
    donor = library.get(donor_id)
    wav, text = _contained_pair(library.donors_dir / donor.wav, library.donors_dir)
    if wav is None or text is None or wav != donor.wav_path or text != donor.text_path:
        raise ValueError(f"donor {donor_id}: clip or transcript outside the library folder: {donor.wav_path}")
    if not donor.wav_path.is_file():
        raise FileNotFoundError(f"donor {donor_id}: clip missing: {donor.wav_path}")
    if not donor.text_path.is_file():
        raise FileNotFoundError(f"donor {donor_id}: transcript missing: {donor.text_path}")
    return donor.wav_path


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
        f0 = estimate_f0_hz(joined, FEATURE_RATE)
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
) -> tuple[dict[str, str], dict[str, dict[str, Any]], bool]:
    """A donor (``ref:<donor_id>``) for every speaker of ``speakers`` (``{sid: gender}``).

    Returns ``(sid -> ref spec, sid -> match info, whether standins changed)``. People with a season key (a name,
    an identity, a person id; or a sid listed in ``persist_keys``) keep their donor in ``standins`` (edited in
    place; the caller writes the file): a valid ``ref:`` entry is kept as is, a legacy or unknown one is migrated to
    a matched donor, a new person gets one. Unnamed speakers get a donor for this episode only. Speakers in one
    scene (cues within ``SCENE_WINDOW_S``) get different donors where the library allows."""
    from stt.voice_bank import find_standin, person_key

    persist = set(persist_keys or ())
    by_id = {str(c.get("id")): c for c in cards}
    spans_by_speaker = _speaker_spans(subs)
    neighbours = _scene_neighbours({sid: spans_by_speaker.get(sid, []) for sid in speakers})
    feats = dict(speaker_features or {})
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
                                  hero_embeddings=hero_embeddings, scene_used=used, episode_counts=counts)

    def gender_fits(donor_id: str, sid: str) -> bool:
        """A stored donor still fits when the speaker's gender is unknown or the donor's own."""
        gender = str(speakers.get(sid) or "unknown")
        return gender not in GENDERS or library.get(donor_id).gender == gender

    def stored_ref(known: str | None) -> str:
        """The library donor id of a stored ``ref:`` stand-in ("" for none / legacy / unknown donor)."""
        voice = standins[known].get("voice") if known is not None else None
        if not is_ref_spec(voice):
            return ""
        try:
            donor_id = parse_ref_id(str(voice))
        except ValueError:
            return ""
        return donor_id if library.has(donor_id) else ""

    def take(sid: str, donor_id: str, match: dict[str, Any]) -> None:
        mapping[sid] = f"{REF_PREFIX}{donor_id}"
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
        donor_id = stored_ref(known)
        # a stored donor of the other gender (the speaker's gender became known) is migrated in pass 2
        if known is not None and donor_id and gender_fits(donor_id, sid):
            take(sid, donor_id, {"donor": donor_id, "kind": "standin_kept", "standin_key": known,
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
            donor_id = stored_ref(known)
            if known is not None and donor_id and gender_fits(donor_id, sid):
                take(sid, donor_id, {"donor": donor_id, "kind": "standin_kept", "standin_key": known,
                                     "library_version": standins[known].get("library_version")})
                continue
        donor, match = choose(sid, gender)
        if key is None:
            take(sid, donor.id, {**match, "kind": "episode_cameo"})
            continue
        card = by_id.get(sid, {})
        known = find_standin(standins, wanted(sid), bank)
        if known is not None:
            old = standins[known].get("voice")
            entry = standins[known]
            entry.update(voice=donor.spec, library_version=library.library_version)
            if old != donor.spec:
                entry["migrated_from"] = old
            take(sid, donor.id, {**match, "kind": "standin_migrated", "standin_key": known, "migrated_from": old})
            continue
        pid = card.get("person_id") or (bank.find_person(key) if bank is not None and hasattr(bank, "find_person")
                                        else None)
        store_key = key if key not in standins or not pid else str(pid)  # two people of one name: keyed by id
        standins[store_key] = {"voice": donor.spec, "gender": gender, "episode": episode,
                               "library_version": library.library_version,
                               **({"person_id": pid} if pid else {})}
        take(sid, donor.id, {**match, "kind": "standin_new", "standin_key": store_key})
    changed = json.dumps(standins, sort_keys=True, ensure_ascii=False) != before
    return mapping, info, changed
