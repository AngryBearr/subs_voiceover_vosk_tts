"""Smart handling of ``gender_by_voice`` lines: keep the speaker's own voice on a false flip, give a known lead's voice
to a lead's line in another cluster, leave the rest to a donor twin (ESpeech only).

``stt.line_gender`` flips a line to the other gender when its voice sounds like it (``gender_by_voice``). Such a line
used to lose its speaker's voice every time and took a donor twin or the generic voice of the new gender. With
``voiceover.engines.f5.resolve_gender_by_voice`` (on in the shared ``stt_config.json``, off in the ``previous``
preset and when the key is absent; never for anime / Japanese originals / shows that
keep identities apart / ``line_gender.override: false``: ``resolve_enabled``) each eligible flipped line is compared
with its own speaker and with the other people of the new gender who have a real voice (season clip, own-voice sample,
host), on ``resnet293-ft`` prints of the same kind the audit makes (``stt.voice_audit``: one shared cache,
``line_prints.audit.resnet293-ft.npz``), and gets one of three answers (``resolve_flip``):

1. ``own_retain``: the line clearly sounds like its own speaker (cosine ``FALSE_FLIP_MIN_COS``, ``FALSE_FLIP_MARGIN``
   ahead of every other person on the plain cosines, ``FALSE_FLIP_MIN_S`` long) and the speaker has a real voice: the
   flip was wrong and the line keeps the speaker's voice;
2. ``reassign``: the line clearly sounds like one known lead of the new gender (``HERO_MIN_COS`` with a small bonus
   for a lead heard within ``SCENE_S``, ``HERO_MARGIN`` ahead of the next lead and of the own speaker, ``HERO_MIN_S``
   long): it takes that lead's voice;
3. ``fallback``: anything else (a cameo, an unsure line): no row, so the donor twin of Wave 1 (or the generic voice)
   stays.

A line a person gave a speaker or gender (``corrections.json``) or whose gender was changed by hand is never touched.
The rows go to ``cue_voices.f5.json`` (keyed by the line's ``(start_ms, end_ms)`` after the corrections, as
``stt.dub`` reads it; the audio is cut at the ``subs.en.json`` times of the same line number), the decisions to
``<episode>/gender_resolve.json``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from stt.voice_audit import (CACHE_KEY, CENTROID_MIN_CUES, FALSE_FLIP_MARGIN, FALSE_FLIP_MIN_COS, FALSE_FLIP_MIN_S,
                             HERO_MARGIN, HERO_MIN_COS, HERO_MIN_S, MAX_S, MIN_S, MODEL, PAD_S, SCENE_BONUS, SCENE_S)
from utils.atomic_io import write_text_atomic

log = logging.getLogger("stt.gender_resolve")

RESOLVE_VERSION = "v1"  # dub_policy_key tag (``|gbv=v1``): bump when the decisions change
REPORT_FILE = "gender_resolve.json"
MAX_CENTROID_LINES = 24  # the longest clean lines of a speaker that make their print
REAL_KINDS = ("bank", "own", "host")  # a real voice of a person (never a donor, stand-in or generic voice)
OWN_RETAIN = "own_retain"
REASSIGN = "reassign"
FALLBACK = "fallback"
OWN_RETAIN_REASON = "gender_by_voice_own_retain"
HERO_REASON = "gender_by_voice_hero_reclaim"
_EPS = 1e-9
__all__ = ["CENTROID_MIN_CUES", "FALSE_FLIP_MARGIN", "FALSE_FLIP_MIN_COS", "FALSE_FLIP_MIN_S", "HERO_MARGIN",
           "HERO_MIN_COS", "HERO_MIN_S", "MAX_S", "MIN_S", "PAD_S", "SCENE_BONUS", "SCENE_S", "FlipDecision",
           "GenderResolver", "ResolveOutcome", "resolve_enabled", "resolve_flip"]


def resolve_enabled(config: Mapping[str, Any] | None) -> bool:
    """Whether ``gender_by_voice`` lines are resolved: ``voiceover.engines.f5.resolve_gender_by_voice`` is on and the
    show is not one where a voice says little about the person (anime, a Japanese original, identities kept apart)
    and ``stt.line_gender`` may flip lines at all (``line_gender.override``)."""
    config = config if isinstance(config, Mapping) else {}
    voiceover = config.get("voiceover") if isinstance(config.get("voiceover"), Mapping) else {}
    engines = voiceover.get("engines") if isinstance(voiceover.get("engines"), Mapping) else {}
    f5 = engines.get("f5") if isinstance(engines.get("f5"), Mapping) else {}
    if not f5.get("resolve_gender_by_voice"):
        return False
    show = config.get("show") if isinstance(config.get("show"), Mapping) else {}
    bank = config.get("voice_bank") if isinstance(config.get("voice_bank"), Mapping) else {}
    raw_lg = config.get("line_gender")
    if raw_lg is False:
        return False
    line_gender = raw_lg if isinstance(raw_lg, Mapping) else {}
    if show.get("cast_kind") == "anime" or str(show.get("source_lang") or "").strip().lower() == "ja":
        return False
    if bank.get("merge_identities") is False or show.get("merge_identities") is False:
        return False
    if line_gender.get("enabled") is False or line_gender.get("override") is False:
        return False
    vo_thr = _finite(line_gender.get("voice_override"))
    if vo_thr is not None and vo_thr <= 0.0:
        return False
    return True


# ------------------------------------------------------------------------------------------------- the decision


def _finite(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _score(candidate: Mapping[str, Any]) -> float:
    """A candidate's cosine with the scene bonus (``SCENE_BONUS`` for a lead heard within ``SCENE_S``)."""
    return float(candidate["cos"]) + (SCENE_BONUS if candidate.get("in_scene_90s") else 0.0)


def best_per_person(candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One candidate per person (``person``, else ``speaker``): the one of the highest score; best first."""
    by_person: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        if _finite(candidate.get("cos")) is None:
            continue
        person = str(candidate.get("person") or candidate.get("speaker") or "")
        if person not in by_person or _score(candidate) > _score(by_person[person]):
            by_person[person] = dict(candidate)
    return sorted(by_person.values(), key=lambda c: -_score(c))


@dataclass(frozen=True)
class FlipDecision:
    """What a ``gender_by_voice`` line gets: ``case`` (``own_retain`` / ``reassign`` / ``fallback``), the lead of a
    ``reassign`` (``best``), the numbers it was decided on and a short ``why``."""
    case: str
    why: str
    own_cos: float | None = None
    top_other_cos: float | None = None
    best: dict[str, Any] | None = None
    best_score: float | None = None
    second_score: float | None = None


def resolve_flip(own_cos: float | None, candidates: Sequence[Mapping[str, Any]], duration_s: float, *,
                 own_real: bool, distorted: bool = False) -> FlipDecision:
    """The case of one ``gender_by_voice`` line.

    ``own_cos``: the line's cosine with its own speaker; ``candidates``: every other speaker of the new gender with a
    centroid (``{"speaker", "person"?, "cos", "in_scene_90s", "reassignable"?, ...}``; speakers without a real voice
    have ``reassignable=False`` and still compete in both margins); ``own_real``: whether the speaker has a real voice
    to keep; ``distorted``: an acoustically distorted line (radio/shout/echo) is never reassigned to another lead.

    ``own_retain`` needs that real voice, ``own_cos >= FALSE_FLIP_MIN_COS``, ``FALSE_FLIP_MIN_S`` of line and a lead of
    ``FALSE_FLIP_MARGIN`` over the best *plain* cosine across all raw candidates (a scene bonus never hides a closer
    cluster of the same or another person). ``reassign`` needs a clean (non-distorted) line of ``HERO_MIN_S``, a
    reassignable best lead with score (cosine + scene bonus) of ``HERO_MIN_COS`` that is ``HERO_MARGIN`` ahead of the
    next person (real or cameo) and of ``own_cos``. Anything else is ``fallback``."""
    own = _finite(own_cos)
    top_cos = max((v for c in candidates if (v := _finite(c.get("cos"))) is not None), default=None)
    ranked = best_per_person(candidates)
    numbers: dict[str, Any] = {"own_cos": own, "top_other_cos": top_cos}
    if own_real and own is not None and own >= FALSE_FLIP_MIN_COS - _EPS and duration_s >= FALSE_FLIP_MIN_S - _EPS \
            and (top_cos is None or own - top_cos >= FALSE_FLIP_MARGIN - _EPS):
        return FlipDecision(OWN_RETAIN, "sounds like its own speaker", **numbers)
    if not ranked:
        return FlipDecision(FALLBACK, _own_miss(own, own_real, duration_s, top_cos) or "no known lead of this gender",
                            **numbers)
    best = ranked[0]
    score = _score(best)
    second = _score(ranked[1]) if len(ranked) > 1 else None
    lead = {**numbers, "best": best, "best_score": score, "second_score": second}
    if distorted:
        why = "distorted line is not reassigned"
    elif not best.get("reassignable", True):
        why = f"closest speaker {best.get('speaker')} has no real voice"
    elif duration_s < HERO_MIN_S - _EPS:
        why = f"too short for a lead ({duration_s:.2f} s)"
    elif score < HERO_MIN_COS - _EPS:
        why = f"like no lead enough ({score:.3f})"
    elif second is not None and score - second < HERO_MARGIN - _EPS:
        why = f"two leads alike ({score:.3f} / {second:.3f})"
    elif own is not None and score - own < HERO_MARGIN - _EPS:
        why = f"almost as like its own speaker ({score:.3f} / {own:.3f})"
    else:
        return FlipDecision(REASSIGN, f"sounds like {best.get('speaker')}", **lead)
    return FlipDecision(FALLBACK, why, **lead)


def _own_miss(own: float | None, own_real: bool, duration_s: float, top_cos: float | None) -> str:
    if not own_real:
        return "the speaker has no real voice"
    if own is None:
        return "no print of the speaker"
    if own < FALSE_FLIP_MIN_COS:
        return f"unlike its own speaker ({own:.3f})"
    if duration_s < FALSE_FLIP_MIN_S:
        return f"too short ({duration_s:.2f} s)"
    return f"another person is as like ({own:.3f} / {top_cos:.3f})" if top_cos is not None else ""


# ------------------------------------------------------------------------------------------------- an episode


@dataclass
class ResolveOutcome:
    """``rows`` (``own_retain`` / ``reassign`` rows of ``cue_voices``, keyed by the corrected line times) and the
    ``summary`` written to ``gender_resolve.json``."""
    rows: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


def _unit(vector: Any) -> np.ndarray | None:
    v = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(v)) if v.size and np.all(np.isfinite(v)) else 0.0
    return v / norm if norm > 1e-9 else None


def _cos(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None or a.shape != b.shape:
        return None
    return float(np.clip(a @ b, -1.0, 1.0))


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None or not np.isfinite(value) else round(float(value), digits)


def _neutral(rec: Mapping[str, Any]) -> bool:
    return bool(rec.get("fill") or rec.get("on_screen") or rec.get("ocr"))


def _flipped(rec: Mapping[str, Any]) -> bool:
    return bool(rec.get("gender_by_voice") or rec.get("gender_changed"))


Span = tuple[int, int]


class GenderResolver:
    """The ``gender_by_voice`` lines of one episode folder (``stt.run`` output).

    Reads ``subs.ru.json`` with ``corrections.json`` applied (``stt.dub.load_records``: the lines as ``stt.dub`` sees
    them), ``subs.en.json`` (the audio times of each line number), ``speakers.json``, ``acoustic.json`` and
    ``source.json``. ``embedder`` (16 kHz audio -> print, ``resnet293-ft``) is borrowed when given (the split's) and
    loaded on first use otherwise; ``weights_sha256`` names its weights in the print cache (default: the hash of the
    weights file, as the audit names them). Nothing is loaded when no line needs a print. ``close`` lets the model
    and the audio go before the next GPU step."""

    def __init__(self, episode_dir: Path, *, device: str = "cuda", embedder: Any = None,
                 weights_sha256: str | None = None, on_screen_voice: str = "text",
                 fill_voice: str = "neutral") -> None:
        from stt.dub import load_records

        self.dir = Path(episode_dir)
        self.device = device
        self._embedder = embedder
        self._owns_embedder = embedder is None
        self._weights_sha256 = weights_sha256
        self.on_screen_voice = on_screen_voice
        self.fill_voice = fill_voice
        self.records, self.skip, self.corrected = load_records(self.dir)
        cues = self._json("subs.en.json", [])
        self.cues: list[dict[str, Any]] = [c for c in cues if isinstance(c, dict)] if isinstance(cues, list) else []
        self._en: dict[int, tuple[int, dict[str, Any]]] = {}
        for pos, cue in enumerate(self.cues):
            try:
                self._en.setdefault(int(cue["index"]), (pos, cue))
            except (KeyError, TypeError, ValueError):
                continue
        cards = self._json("speakers.json", [])
        self.cards = {str(c.get("id")): c for c in cards if isinstance(c, dict)} if isinstance(cards, list) else {}
        self._acoustic: Any = False  # not read yet
        self._audio: np.ndarray | None = None
        self._offset_s = 0.0
        source = self._json("source.json", {})
        if isinstance(source, dict):
            self._offset_s = _finite(source.get("start")) or 0.0
        self.embedded = 0  # prints computed by this resolver (not from a cache)

    # -- inputs

    def _json(self, name: str, default: Any) -> Any:
        path = self.dir / name
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default
        except (OSError, ValueError) as error:
            log.warning("gender resolve: %s unreadable (%s)", path, error)
            return default

    @property
    def acoustic(self) -> Any:
        if self._acoustic is False:
            from stt.acoustic import load_acoustic

            path = self.dir / "acoustic.json"
            self._acoustic = load_acoustic(path, cues=self.cues) if path.is_file() else None
        return self._acoustic

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            from stt.voice_audit import LazyEmbedder

            self._embedder = LazyEmbedder(self.device)
            self._owns_embedder = True
        return self._embedder

    @property
    def audio(self) -> np.ndarray:
        if self._audio is None:
            from stt.voice_audit import read_mono_16k

            self._audio = read_mono_16k(self.dir / "audio.wav")
        return self._audio

    def weights_sha256(self) -> str:
        if self._weights_sha256 is None:
            from stt.voice_audit import model_sha256

            self._weights_sha256 = model_sha256()
        return self._weights_sha256

    def close(self) -> None:
        """Let the voice-print model (only one this resolver loaded: a borrowed one is its owner's to close) and the
        audio go, and give the GPU memory back."""
        from stt.voice_profile import free_gpu_memory

        if self._owns_embedder and self._embedder is not None and callable(getattr(self._embedder, "close", None)):
            self._embedder.close()
        self._embedder = None
        self._audio = None
        free_gpu_memory()

    def en_span(self, rec: Mapping[str, Any]) -> Span | None:
        """The audio span (``subs.en.json`` times, ms) of a line, by its number; None when the line has none."""
        try:
            found = self._en.get(int(rec["index"]))
        except (KeyError, TypeError, ValueError):
            return None
        if found is None:
            return None
        cue = found[1]
        try:
            return int(round(float(cue["start"]))), int(round(float(cue["end"])))
        except (KeyError, TypeError, ValueError):
            return None

    def distortion_flags(self, rec: Mapping[str, Any]) -> list[str]:
        acoustic = self.acoustic
        if not acoustic:
            return []
        from stt.line_gender import cue_distortion_flags

        try:
            idx = int(rec["index"])
        except (KeyError, TypeError, ValueError):
            return []
        found = self._en.get(idx)
        return list(cue_distortion_flags(acoustic, found[1], found[0])) if found else []

    def distorted(self, rec: Mapping[str, Any]) -> bool:
        return bool(self.distortion_flags(rec))

    # -- lines

    def eligible(self, claimed: Collection[Span] = ()) -> list[dict[str, Any]]:
        """The ``gender_by_voice`` lines Wave 3 may resolve: flipped by the voice only (never by a person's speaker or
        gender, nor ``gender_changed``), voiced by ``stt.dub`` with a voice of their own (not skipped, not a neutral
        fill / caption), of a known new gender and speaker, not claimed by a split row (``claimed``), and with a unique
        ``(start, end)`` key (colliding keys are skipped so ``cue_voices`` never holds two rows for one span)."""
        from stt.dub import cue_key, line_twin_eligible

        candidates: list[tuple[Span, dict[str, Any]]] = []
        counts: dict[Span, int] = {}
        for rec in self.records:
            if not rec.get("gender_by_voice") or rec.get("gender_changed") or rec["index"] in self.corrected \
                    or rec["index"] in self.skip or rec.get("gender") not in ("male", "female") \
                    or not str(rec.get("speaker") or "") or not " ".join(rec.get("text") or []).strip():
                continue
            if not line_twin_eligible(rec, on_screen_voice=self.on_screen_voice, fill_voice=self.fill_voice,
                                      corrected=self.corrected):
                continue
            try:
                key = cue_key(rec)
            except (KeyError, TypeError, ValueError):
                continue
            if key not in claimed:
                candidates.append((key, rec))
                counts[key] = counts.get(key, 0) + 1
        return [rec for key, rec in candidates if counts[key] == 1]

    def centroid_spans(self, speaker: str) -> list[Span]:
        """The ``MAX_CENTROID_LINES`` longest clean lines of ``speaker`` (not skipped, not flipped, not neutral, not
        distorted, ``MIN_S`` or longer), as audio spans."""
        spans = []
        for rec in self.records:
            if str(rec.get("speaker") or "") != speaker or rec.get("index") in self.skip \
                    or _flipped(rec) or _neutral(rec) or self.distorted(rec):
                continue
            span = self.en_span(rec)
            if span is not None and span[1] - span[0] >= MIN_S * 1000:
                spans.append(span)
        spans = sorted(dict.fromkeys(spans), key=lambda s: (s[0] - s[1], s[0]))
        return spans[:MAX_CENTROID_LINES]

    def scene_spans(self, speaker: str) -> list[Span]:
        """Every clean, unflipped, non-neutral, non-skipped line of ``speaker`` (audio spans): where they are
        "in the scene"."""
        return [span for rec in self.records
                if str(rec.get("speaker") or "") == speaker and rec.get("index") not in self.skip
                and not _flipped(rec) and not _neutral(rec) and not self.distorted(rec)
                and (span := self.en_span(rec)) is not None]

    # -- prints

    def prints(self, spans: Sequence[Span]) -> dict[Span, np.ndarray]:
        """Unit prints of ``spans`` (``MIN_S`` or longer): the audit's cache first, the rest embedded and saved in the
        audit's cache. The audio and the model are used only for what is missing."""
        from stt.line_prints import LinePrintCache
        from stt.voice_audit import span_prints

        wanted = [s for s in dict.fromkeys(spans) if s[1] - s[0] >= MIN_S * 1000]
        if not wanted:
            return {}
        audio_path = self.dir / "audio.wav"
        settings: dict[str, Any] = {"audio_path": audio_path, "offset_ms": self._offset_s * 1000.0,
                                    "model_sha256": self.weights_sha256(), "max_s": MAX_S, "min_s": MIN_S}
        cache = LinePrintCache.open(self.dir, CACHE_KEY, **settings)
        missing = [s for s in wanted if cache.get(*s) is None]
        if not missing:
            return {s: v for s in wanted if (v := cache.get(*s)) is not None}
        if not audio_path.is_file():
            log.warning("gender resolve: %s has no audio.wav: %d lines get no print", self.dir, len(missing))
            return {s: v for s in wanted if (v := cache.get(*s)) is not None}
        before = len(cache)
        found = span_prints(wanted, self.audio, self.embedder, cache, self._offset_s)
        self.embedded += max(0, len(cache) - before)
        return {span: unit for span, vector in found.items() if (unit := _unit(vector)) is not None}

    def _available_s(self, span: Span | None) -> float:
        """Duration (s) of ``span`` actually inside ``audio.wav`` when loaded (so a truncated partial-run boundary
        cannot bypass ``HERO_MIN_S`` / ``FALSE_FLIP_MIN_S``)."""
        if span is None:
            return 0.0
        nominal = max(0.0, (span[1] - span[0]) / 1000.0)
        if self._audio is None:
            return nominal
        from stt.voice_audit import RATE

        audio_start = self._offset_s
        audio_end = self._offset_s + len(self._audio) / RATE
        lo = max(span[0] / 1000.0, audio_start)
        hi = min(span[1] / 1000.0, audio_end)
        return max(0.0, min(nominal, hi - lo))

    def clip_print(self, voice: str) -> np.ndarray | None:
        """The print of a voice's original-language clip (the ``.wav`` beside an X-Voice ``.ru.wav``, or the clip
        itself when it is no Russian sample); None when there is none or it cannot be read."""
        from stt.dub import voice_path
        from stt.voice_audit import original_reference, reference_centroid

        if not voice:
            return None
        clip, source = original_reference(voice_path(voice))
        if source == "ru_sample" or not clip.is_file():
            return None
        try:
            return _unit(reference_centroid(clip, self.embedder)) if clip.stat().st_size else None
        except Exception as error:  # noqa: BLE001 - a broken clip only loses the comparison
            log.warning("gender resolve: clip %s not embedded (%s: %s)", clip, type(error).__name__, error)
            return None

    # -- the whole step

    def run(self, voices: Mapping[str, Mapping[str, Any]], *, claimed: Collection[Span] = ()) -> ResolveOutcome:
        """Resolve the eligible lines (``eligible``). ``voices``: the speakers with a real voice, ``{sid: {"voice",
        "kind", "source_id", "gender"}}`` (other kinds are ignored). Writes ``gender_resolve.json``."""
        from stt.dub import cue_key
        from stt.voice_audit import person_key

        real = {str(sid): dict(info) for sid, info in voices.items()
                if isinstance(info, Mapping) and info.get("voice") and info.get("kind") in REAL_KINDS}
        lines = self.eligible(claimed)
        items: list[dict[str, Any]] = []
        rows: list[dict[str, Any]] = []
        counts = {OWN_RETAIN: 0, REASSIGN: 0, FALLBACK: 0}
        if lines:
            genders = {str(rec["gender"]) for rec in lines}
            line_spans = {id(rec): self.en_span(rec) for rec in lines}
            printable = [s for s in line_spans.values() if s is not None and s[1] - s[0] >= MIN_S * 1000]
            target_prints = self.prints(printable) if printable else {}
            centroids: dict[str, tuple[np.ndarray, str]] = {}
            scenes: dict[str, list[Span]] = {}
            prints: dict[Span, np.ndarray] = dict(target_prints)
            if target_prints:
                # Every speaker of a needed gender (with or without a real voice) competes in the margins;
                # only real-voiced speakers can be chosen as reassign targets (or embedded from a voice clip).
                competitors = list(dict.fromkeys(
                    [sid for sid, info in real.items() if info.get("gender") in genders]
                    + [sid for sid, card in self.cards.items() if card.get("gender") in genders]
                ))
                speakers = list(dict.fromkeys([str(rec["speaker"]) for rec in lines] + competitors))
                centroid_spans = {sid: self.centroid_spans(sid) for sid in speakers}
                extra = [s for spans in centroid_spans.values() for s in spans if s not in prints]
                if extra:
                    prints.update(self.prints(extra))
                for sid in speakers:
                    vectors = [prints[s] for s in centroid_spans[sid] if s in prints]
                    mean = _unit(np.mean(np.stack(vectors), axis=0)) if len(vectors) >= CENTROID_MIN_CUES else None
                    if mean is None and sid in real:
                        mean = self.clip_print(str(real[sid]["voice"]))
                        if mean is not None:
                            centroids[sid] = (mean, "voice")
                    elif mean is not None:
                        centroids[sid] = (mean, "episode")
                scenes = {sid: self.scene_spans(sid) for sid in competitors}
            for rec in lines:
                item, row = self._resolve_line(rec, line_spans[id(rec)], prints, centroids, scenes, real,
                                               person_key, cue_key(rec))
                counts[item["case"]] += 1
                items.append(item)
                if row is not None:
                    rows.append(row)
        summary = {"eligible": len(lines), **counts, "embedded": self.embedded}
        self._write_report(summary, items)
        log.info("gender resolve: %d gender_by_voice lines: %d keep their speaker's voice, %d take a lead's, %d left "
                 "to a donor twin", len(lines), counts[OWN_RETAIN], counts[REASSIGN], counts[FALLBACK])
        return ResolveOutcome(rows, summary)

    def _resolve_line(self, rec: Mapping[str, Any], span: Span | None, prints: Mapping[Span, np.ndarray],
                      centroids: Mapping[str, tuple[np.ndarray, str]], scenes: Mapping[str, list[Span]],
                      real: Mapping[str, Mapping[str, Any]], person_key: Any,
                      key: Span) -> tuple[dict[str, Any], dict[str, Any] | None]:
        sid = str(rec["speaker"])
        new_gender = str(rec["gender"])
        card = self.cards.get(sid) or {}
        own_person = person_key(sid, card)
        vector = prints.get(span) if span is not None else None
        duration_s = self._available_s(span)
        flags = self.distortion_flags(rec)
        own = centroids.get(sid)
        own_cos = _cos(vector, own[0]) if own is not None and vector is not None else None
        candidates: list[dict[str, Any]] = []
        for other, (other_vec, source) in centroids.items():
            other_card = self.cards.get(other) or {}
            other_gender = ((real.get(other) or {}).get("gender")
                            if (real.get(other) or {}).get("gender") in ("male", "female")
                            else other_card.get("gender"))
            person = person_key(other, other_card)
            if other == sid or person == own_person or other_gender != new_gender:
                continue
            cos = _cos(vector, other_vec) if vector is not None else None
            if cos is None:
                continue
            near = span is not None and any(
                s != span and s[0] - span[1] <= SCENE_S * 1000 and span[0] - s[1] <= SCENE_S * 1000
                for s in scenes.get(other, []))
            candidates.append({"speaker": other, "person": person, "cos": cos, "in_scene_90s": near,
                               "centroid_source": source, "reassignable": other in real})
        if vector is None:
            decision = FlipDecision(FALLBACK, "no print of the line")
        else:
            decision = resolve_flip(own_cos, candidates, duration_s, own_real=sid in real, distorted=bool(flags))
        mark = rec.get("gender_by_voice")
        speaker_gender = next(
            (g for g in (
                (real.get(sid) or {}).get("gender"),
                mark.get("speaker_gender") if isinstance(mark, Mapping) else None,
                card.get("gender"),
            ) if g in ("male", "female")),
            "unknown",
        )
        item: dict[str, Any] = {
            "index": rec.get("index"), "start_ms": key[0], "end_ms": key[1],
            "audio_span": list(span) if span is not None else None, "duration_s": round(duration_s, 3),
            "speaker": sid, "speaker_gender": speaker_gender, "new_gender": new_gender,
            "acoustic_flags": flags,
            "own_cos": _round(own_cos),
            "own_centroid_source": own[1] if own is not None else None,
            "top_other_cos": _round(decision.top_other_cos),
            "candidates": [{**{k: v for k, v in c.items() if k != "cos"}, "cos": _round(float(c["cos"]))}
                           for c in best_per_person(candidates)[:2]],
            "case": decision.case, "why": decision.why}
        row: dict[str, Any] | None = None
        if decision.case == OWN_RETAIN:
            info = real[sid]
            row = {"start": key[0], "end": key[1], "voice": info["voice"], "kind": OWN_RETAIN,
                   "own_kind": str(info["kind"]), "source_id": str(info.get("source_id") or sid),
                   "gender": speaker_gender if speaker_gender in ("male", "female") else "unknown", "speaker": sid,
                   "reason": OWN_RETAIN_REASON}
        elif decision.case == REASSIGN and decision.best is not None:
            hero = str(decision.best["speaker"])
            info = real[hero]
            row = {"start": key[0], "end": key[1], "voice": info["voice"], "kind": REASSIGN,
                   "source_id": str(info.get("source_id") or hero), "gender": str(info.get("gender") or new_gender),
                   "speaker": sid, "reason": HERO_REASON, "hero_speaker": hero}
            item["hero_speaker"] = hero
        return item, row

    def _write_report(self, summary: Mapping[str, Any], items: list[dict[str, Any]]) -> None:
        from stt.acoustic import cues_fingerprint

        data = {"version": RESOLVE_VERSION, "cues_sha1": cues_fingerprint(self.cues), "summary": dict(summary),
                "cues": items}
        write_text_atomic(self.dir / REPORT_FILE, json.dumps(data, ensure_ascii=False, indent=1) + "\n")
