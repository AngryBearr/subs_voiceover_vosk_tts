"""Voice-over side of an ``stt.run`` episode: the engine's settings and the voice of every speaker (own clip, season
stand-in, own-voice sample, the host's voice), the ``voiceover_config.json`` of the run, and the stages ``dub``,
``stress``, ``voiceover`` and ``check``.

Split out of ``stt/run.py`` as a mixin of ``stt.run.Episode``; its log lines keep the ``stt.run`` logger.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

from stt.config import F5_FALLBACKS, effective_voiceover_policy
from stt.runner import save_json
from stt.stage_runner import run_module

if TYPE_CHECKING:
    from stt.voice_split import EpisodeSplitter, SplitOutcome

log = logging.getLogger("stt.run")


def _repo_root() -> Path:
    """``stt.run.REPO_ROOT`` when called (tests point it at a temporary folder)."""
    return Path(run_module().REPO_ROOT)


def _load_json(path: Path) -> Any:
    """``stt.run.load_json`` when called (tests replace it)."""
    return run_module().load_json(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _same_cues(cues_path: Path, dub_path: Path) -> bool:
    """Whether the voice-over folder's ``cues.json`` was made from this dubbing script: the same file, or the same
    cues as ``voiceover.pipeline.parse_input`` reads them (text, timing, voice). Fields the synthesis does not read
    (``voice_assignment``, ``speaker`` and the like) may change without starting the folder afresh."""
    existing = _load_json(cues_path)
    if not isinstance(existing, dict):
        return False
    try:
        if existing.get("source_sha256") == _sha256(dub_path):
            return True
        from voiceover.pipeline import parse_input

        return parse_input(dub_path, existing.get("limit")) == existing.get("cues")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _standin_kind(spec: str) -> str:
    """A stand-in pool entry is a donor twin when it is another person's clip (``ref:<name>`` or a WAV under an
    ``espeech_donors`` folder), else a stand-in voice."""
    from stt.dub import is_donor_voice

    return "donor_twin" if is_donor_voice(spec) else "standin"


def _own_kind(sid: str, voice: str) -> str:
    """An own-voice sample of a sub-cluster (``S04@2``: a part of a speaker's speech) or of the whole speaker."""
    from stt.dub import voice_stem

    return "subcluster" if "@" in voice_stem(voice) or "@" in sid else "own"


# what speaker_voices.f5.meta.json keeps of a donor match (stt.donor_cast.pick_donor / assign_episode_donors)
DONOR_MATCH_KEYS = ("kind", "library_version", "score", "cos", "f0_score", "age_score", "max_hero_cos",
                    "hero_collision_fallback", "scene_conflict", "standin_key", "migrated_from", "twin", "manner",
                    "pitch_gate_st", "components")


_STANDINS_GUARD = threading.Lock()  # one writer of a season's standins.json at a time inside this process


def _write_standins(path: Path, before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]],
                    lock: Any = None) -> bool:
    """Save the stand-ins this episode added or changed (``after`` against ``before``, the file as this episode read
    it) into ``standins.json``. The file is read again right before the write and only this episode's keys are put
    on top, so the entries another episode wrote meanwhile stay. ``lock``: the episode's lock (the other lane of the
    same video). Returns whether the file was written."""
    from utils.atomic_io import write_text_atomic

    mine = {key: value for key, value in after.items() if before.get(key) != value}
    if not mine:
        return False
    with lock or nullcontext(), _STANDINS_GUARD:
        try:
            current: Any = _load_json(path) if path.exists() else {}
        except (OSError, ValueError):
            current = {}
        merged: dict[str, dict[str, Any]] = dict(current) if isinstance(current, dict) else {}
        merged.update(mine)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, json.dumps(merged, ensure_ascii=False, indent=1) + "\n")
    return True


def _standin_settled(card: dict[str, Any] | None, gender: str, standins: dict[str, dict[str, Any]], bank: Any,
                     library: Any) -> bool:
    """Whether a season person already has a donor in ``standins.json`` that this library still has, of the person's
    gender (``unknown`` counts as male, as everywhere): such a speaker needs no voice print to be matched."""
    from stt.donor_cast import is_ref_spec, parse_ref_id
    from stt.voice_bank import find_standin, person_key

    if not card or not (person_key(dict(card)) or card.get("person_id")):
        return False
    known = find_standin(standins, dict(card), bank)
    voice = standins[known].get("voice") if known is not None else None
    if not is_ref_spec(voice):
        return False
    try:
        donor_id = parse_ref_id(str(voice))
    except ValueError:
        return False
    return bool(library.has(donor_id)) and library.get(donor_id).gender == ("female" if gender == "female" else "male")


def _embeddings_compatible(library: Any) -> bool:
    """Whether the library's voice prints can be compared with prints made now (the same ``resnet293-ft`` weights);
    a library that cannot tell is trusted."""
    check = getattr(library, "embeddings_compatible", None)
    if check is None:
        return True
    try:
        return bool(check())
    except (OSError, ValueError) as error:
        log.warning("donor library: the voice-print weights could not be compared (%s)", error)
        return True


def f5_donors_dir(f5_config: dict[str, Any]) -> Path | None:
    """The donor library folder of ``voiceover.engines.f5.donors_dir`` (relative to the repository), or ``None`` for
    the default one (``models/espeech_donors``)."""
    raw = f5_config.get("donors_dir")
    if not raw:
        return None
    path = Path(str(raw))
    return path if path.is_absolute() else _repo_root() / path


REVIEW_SOURCES = ("subs.ru.json", "line_gender.json", "own_voice/report.json")  # what review.json is made from


def _review_is_stale(folder: Path) -> bool:
    """Whether ``review.json`` is missing or older than the translation or the hints it lists (the distorted lines
    of ``line_gender.json``, the mixed speakers of ``own_voice/report.json``; the last two may be absent)."""
    review = folder / "review.json"
    if not review.exists():
        return True
    made = review.stat().st_mtime
    for name in REVIEW_SOURCES:
        source = folder / name
        if name == "subs.ru.json" or source.exists():
            if made < source.stat().st_mtime:
                return True
    return False


def _make_twin_profiler(device: str) -> Any:
    """The voice profiler of the donor twins (``stt.voice_profile.VoiceProfiler``; tests replace it)."""
    from stt.voice_profile import VoiceProfiler

    return VoiceProfiler(device)


def _load_twin_vocals(folder: Path, spans_s: list[tuple[float, float]] | None, device: str) -> tuple[Any, int]:
    """The episode's vocal stem (``stt.voice_profile.load_episode_vocals``; tests replace it)."""
    from stt.voice_profile import load_episode_vocals

    return load_episode_vocals(folder, spans_s, device=device)


def _twin_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover
        return "cpu"


class _SplitterEmbedder:
    """The voice-print model of a ``split_mixed`` splitter, loaded only when first used: the own voices of the male /
    female speakers (``stt.own_voice.build_voices``) and the split then share one ``resnet293-ft`` model."""

    def __init__(self, splitter: EpisodeSplitter) -> None:
        self._splitter = splitter

    def __call__(self, audio: Any) -> Any:
        return self._splitter.embedder(audio)

    def __getattr__(self, name: str) -> Any:  # ``batch`` and the like of the real model
        return getattr(self._splitter.embedder, name)


def _shared_embedder(splitter: EpisodeSplitter) -> Any:
    """The splitter's voice-print model for ``_own_voice_mapping``: the model itself when loaded, a lazy stand-in
    when not, None when its load failed (``build_voices`` then tries its own, as without the split)."""
    if splitter.embedder_failed:
        return None
    return splitter.loaded_embedder or _SplitterEmbedder(splitter)


class _TwinSession:
    """Voice profiles on the episode's vocal stem for the donor twins of one ``dub`` stage (``fallback: "donor"``).

    The profiler's models load on first use, on the GPU when there is one (out of memory: once more on the CPU), and
    ``close()`` releases them (and the Demucs separator) before ESpeech runs. The vocal stem is loaded once per
    session: the speakers' spans first, then only the line spans it does not cover yet are separated and added
    (``vocals``), so Demucs never runs twice over the same stretch. Any failure leaves the profiles empty: the
    matcher then uses the speaker cards' values (speakers) or the gender's default donor (lines)."""

    PAD_S = 1.0  # what ``load_episode_vocals`` separates around each span (merged closer than GAP_S)
    GAP_S = 2.0

    def __init__(self, episode: Any) -> None:
        self.episode = episode
        self.device = _twin_device()
        self._profiler: Any = None
        self.means: dict[str, Any] = {}
        self._vocals: tuple[Any, int] | None = None
        self._covered: list[tuple[float, float]] = []  # media seconds of the stem already separated
        self._no_stem: FileNotFoundError | None = None

    def vocals(self, spans: list[tuple[float, float]]) -> tuple[Any, int]:
        """The episode's vocal stem with ``spans`` (media seconds) separated, reusing what this session has."""
        import numpy as np

        from stt.voice_profile import merge_spans, source_offset_s

        if self._no_stem is not None:
            raise self._no_stem
        missing = [s for s in spans if not any(lo <= s[0] and s[1] <= hi for lo, hi in self._covered)]
        if self._vocals is not None and not missing:
            return self._vocals
        try:
            audio, rate = _load_twin_vocals(self.episode.out, missing, self.device)
        except FileNotFoundError as error:
            self._no_stem = error
            raise
        audio = np.asarray(audio, dtype=np.float32)
        regions = merge_spans(missing, pad_s=self.PAD_S, gap_s=self.GAP_S)
        if self._vocals is None or self._vocals[1] != rate or len(self._vocals[0]) != len(audio):
            self._vocals, self._covered = (audio, rate), regions
            return self._vocals
        stem, _ = self._vocals
        offset = source_offset_s(self.episode.out)
        for start, end in regions:  # only the newly separated stretches are taken over
            lo = min(max(int(round((start - offset) * rate)), 0), len(stem))
            hi = min(max(int(round((end - offset) * rate)), 0), len(stem))
            stem[lo:hi] = audio[lo:hi]
        self._covered = merge_spans([*self._covered, *regions])
        return self._vocals

    @property
    def profiler(self) -> Any:
        if self._profiler is None:
            self._profiler = _make_twin_profiler(self.device)
        return self._profiler

    def _run(self, what: str, fn: Any) -> Any:
        try:
            return fn()
        except FileNotFoundError as error:
            log.info("[%s] %s: no vocal profiles (%s)", self.episode.media.stem, what, error)
        except RuntimeError as error:
            if self.device != "cpu" and "out of memory" in str(error).lower():
                log.warning("[%s] %s: out of video memory, profiling on the CPU", self.episode.media.stem, what)
                self._release_models()  # the stem separated so far is kept
                self.device = "cpu"
                try:
                    return fn()
                except Exception as again:  # noqa: BLE001 - profiles are optional
                    log.warning("[%s] %s failed on the CPU too: %s", self.episode.media.stem, what, again)
            else:
                log.warning("[%s] %s failed: %s", self.episode.media.stem, what, error)
        except Exception as error:  # noqa: BLE001 - profiles are optional
            log.warning("[%s] %s failed (%s: %s)", self.episode.media.stem, what, type(error).__name__, error)
        return None

    def speaker_profiles(self, speaker_ids: list[str], subs: list[dict[str, Any]], *,
                         keep_embedding: bool = True) -> dict[str, Any]:
        """``{sid: VoiceProfile}`` of the speakers from their clean spans of the vocal stem."""
        from stt.donor_cast import _speaker_spans, clean_spans, extract_speaker_profiles
        from stt.voice_profile import source_offset_s

        by_speaker = _speaker_spans(subs)
        spans = [span for sid in speaker_ids for span in clean_spans(str(sid), by_speaker)]
        if not spans:
            return {}

        def work() -> dict[str, Any]:
            vocals, rate = self.vocals(spans)
            return extract_speaker_profiles(vocals, rate, speaker_ids, subs=subs, profiler=self.profiler,
                                            offset_s=source_offset_s(self.episode.out))

        profiles = self._run("speaker voice profiles", work) or {}
        if not keep_embedding:  # prints of other weights than the library's: not comparable
            for prof in profiles.values():
                prof.embedding = None
        return profiles

    def line_profiles(self, spans: list[tuple[float, float]]) -> list[Any]:
        """A ``VoiceProfile`` (or None) per line span (media seconds) of the vocal stem."""
        from stt.voice_profile import cut_span, source_offset_s

        def work() -> list[Any]:
            vocals, rate = self.vocals(spans)
            offset = source_offset_s(self.episode.out)
            out: list[Any] = []
            for span in spans:
                piece = cut_span(vocals, rate, span, offset)
                out.append(self.profiler.profile(piece, rate) if piece.size >= rate // 4 else None)
            return out

        return self._run("line voice profiles", work) or [None] * len(spans)

    def episode_means(self, profiles: dict[str, Any] | list[Any]) -> dict[str, Any]:
        """Language means over the episode's profiled speakers (kept for the line twins)."""
        from stt.donor_cast import episode_language_means

        values = list(profiles.values()) if isinstance(profiles, dict) else list(profiles)
        means = episode_language_means(values)
        if means:
            self.means = means
        return self.means

    def _release_models(self) -> None:
        """The profiler's models and the Demucs separator leave the GPU (they load again on use)."""
        from stt import voice_profile

        if self._profiler is not None:
            close = getattr(self._profiler, "close", None)
            if callable(close):
                close()
            self._profiler = None
        release = getattr(voice_profile, "release_separator", None)
        if callable(release):
            release()
        voice_profile.free_gpu_memory()

    def close(self) -> None:
        """End of the session: the models leave the GPU and the cached vocal stem is dropped."""
        self._release_models()
        self._vocals, self._covered = None, []


CUE_VOICES = "cue_voices.f5.json"  # per-line voices: donor twins (donor mode), parts of split speakers (split_mixed)


def _with_rows(split: SplitOutcome | None, rows: list[dict[str, Any]]) -> SplitOutcome | None:
    """``split`` with ``rows`` (``stt.gender_resolve``) added to its per-line rows, as a new outcome (the split's own
    is not changed); ``split`` itself when there is no row."""
    if not rows:
        return split
    from stt.voice_split import SplitOutcome

    if split is None:
        return SplitOutcome(rows=list(rows))
    return SplitOutcome(rows=[*split.rows, *rows], tails=dict(split.tails), handled=set(split.handled),
                        summary=dict(split.summary))


class VoiceoverMixin:
    """``Episode`` methods of the voice-over: voices, engine settings and the stages after the translation."""

    media: Path
    out: Path
    args: Any
    config: dict[str, Any]
    engine: str
    vo_dir: Path
    voice_bank: Path
    season_stress: Path
    lock: Any

    if TYPE_CHECKING:
        @property
        def cast(self) -> Path: ...

        def llm(self, stage: str) -> Any: ...

        def on_screen(self) -> dict[str, Any]: ...

        def _module(self, name: str, module: str, args: list[str], *, oom_retries: int = 2,
                    oom_wait_s: float = 60.0) -> None: ...

    def _engine(self) -> dict[str, Any]:
        cfg = self.config["voiceover"]
        engine = dict(cfg.get("engines", {}).get(self.engine, {}))
        if "voices" not in engine:
            raise SystemExit(f"voiceover.engines.{self.engine}.voices missing in the config")
        engine.setdefault("listen_stress", bool(cfg.get("listen_stress", True)))  # takes heard for checked stress
        host = cfg.get("host_voice")
        if host and self.engine == "vosk":  # the host's lines in a TeraTTS voice inside the Vosk track
            tera = {k: v for k, v in cfg.get("engines", {}).get("teratts", {}).items() if k not in ("voices", "sample_rate")}
            engine["teratts"] = {"listen_stress": engine["listen_stress"], **tera, "voice": host}
        if self.engine == "f5":  # speakers without a clip: TeraTTS voices, a Vosk voice cloned by F5, or donors
            from voiceover.engine_f5 import TERATTS, fallback_references, voice_id

            fallback = str(engine.get("fallback", "vosk"))
            if fallback not in F5_FALLBACKS:
                raise ValueError(f"unknown f5 fallback mode: {fallback!r}")
            donors_dir = f5_donors_dir(engine)
            engine.pop("donors_dir", None)
            if fallback == "donor":  # 0 % TeraTTS: ESpeech clones a donor of the library, nothing is made by Vosk
                from stt.donor_cast import is_ref_spec, load_library, resolve_voice_spec

                engine.pop("fallback")
                engine.pop("teratts", None)  # no TeraTTS settings may reach voiceover.f5.config.json in this mode
                lib = load_library(donors_dir)
                engine["strict_native"] = True
                if donors_dir is not None:
                    engine["donors_dir"] = str(donors_dir)
                male = voice_id(lib.default_voice("male").wav_path)
                native = {"female": voice_id(lib.default_voice("female").wav_path), "male": male, "unknown": male}
                engine["voice"] = male  # the default voice F5 clones (calibration probes it)
                voices: dict[str, Any] = {}
                for gender, voice in engine["voices"].items():
                    if voice == "auto":
                        voices[gender] = native.get(gender, male)
                    elif is_ref_spec(voice):
                        voices[gender] = resolve_voice_spec(voice, donors_dir=donors_dir)
                    elif str(voice).startswith(TERATTS):
                        raise ValueError(f"f5 fallback='donor' rejects TeraTTS voice {voice!r} for {gender}")
                    else:
                        voices[gender] = voice_id(voice)
                engine["voices"] = voices
                return engine
            vo = _load_json(_repo_root() / cfg.get("config", "voiceover_config.json"))
            vosk = cfg.get("engines", {}).get("vosk", {}).get("voices", {"female": 49, "male": 56})
            refs = fallback_references(self.references.parent / "fallback_voices",
                                       _repo_root() / vo["engine"]["model_path"], {g: int(v) for g, v in vosk.items()})
            auto = {g: voice_id(refs[g]) for g in refs}
            if engine.pop("fallback", "vosk") == "teratts":
                tera = {k: v for k, v in cfg.get("engines", {}).get("teratts", {}).items() if k != "sample_rate"}
                voices = tera.pop("voices", {"female": "ru_f1+ru_f2", "male": "ru_m5"})
                engine["teratts"] = {"listen_stress": engine["listen_stress"], **tera, "voice": voices["male"]}
                engine["voice"] = auto["male"]  # the default voice F5 clones (calibration probes it)
                auto = {g: TERATTS + str(voices.get(g, voices["male"])) for g in engine["voices"]}
            engine["voices"] = {g: auto[g] if v == "auto" else voice_id(v) for g, v in engine["voices"].items()}
        return engine

    @property
    def references(self) -> Path:
        """Voice-cloning clips of the season's people (stt.voice_bank --export)."""
        return self.voice_bank.with_name(self.voice_bank.name.replace(".voices.json", ".references"))

    def _reference_clip(self, ref: dict[str, Any], language: str, warned: set[str]) -> Path:
        """A person's clip for F5: with ``reference_language: "ru"`` the Russian sample (``<stem>.ru.wav`` + ``.ru.txt``,
        made by ``stt.ru_samples``) when both exist, else (logged once per person in ``warned``) the English clip."""
        english = (self.references / ref["wav"]).resolve()
        if language != "ru":
            return english
        russian = english.with_suffix(".ru.wav")
        if russian.is_file() and russian.with_suffix(".txt").is_file():
            return russian
        if english.name not in warned:
            warned.add(english.name)
            log.warning("[%s] no Russian sample for %s (stt.ru_samples): the English clip is used", self.media.stem,
                        ref.get("name") or english.stem)
        return english

    def _source_lang(self) -> str:
        """Language of the original speech: ``stt.episode_media.MediaMixin.original_language`` (one helper)."""
        from stt.episode_media import MediaMixin

        return MediaMixin.original_language(self)  # type: ignore[arg-type]

    def _speaker_voices(self) -> Path:
        """{speaker id: voice} of this episode's people (F5 engine): their own clip, else a season stand-in."""
        from stt.shows import ShowProfile
        from stt.voice_bank import VoiceBank, find_entry, find_standin, person_key
        from voiceover.engine_f5 import standin_voice, voice_id

        merge = (self.profile.merge_identities if hasattr(self, "profile")
                 else ShowProfile.from_config(self.config).merge_identities)
        season_bank = bool((self.config.get("voice_bank") or {}).get("enabled", True))
        index = self.references / "references.json"
        if season_bank and self.voice_bank.exists():  # people new in this episode get a clip; others keep theirs
            # prints for everyone the final speakers name (subtitles, season voices), not only the LLM-sure first pass
            self._module("voices_refresh", "stt.voice_bank", [str(self.voice_bank), "--refresh-episode", str(self.out)]
                         + ([] if merge else ["--no-merge-identities"]))
            export = [str(self.voice_bank), "--export", str(self.references), "--missing"]
            if not (self.config.get("voice_bank") or {}).get("stitch", False):
                export.append("--no-stitch")
            if not merge:
                export.append("--no-merge-identities")
            self._module("voices", "stt.voice_bank", export)
        language = str(self.config["voiceover"].get("engines", {}).get("f5", {}).get("reference_language", "en"))
        if language == "ru" and not season_bank and not index.is_file():
            # no season voice bank (a movie profile) and no clips made by hand: no clips to make Russian samples of;
            # the people's own Russian samples come from ``stt.own_voice`` (``_own_voice_mapping``). Clips made by
            # hand (``references.json``) still get theirs below.
            log.info("[%s] season voice bank off: no Russian samples of season clips (stt.ru_samples skipped)",
                     self.media.stem)
        elif language == "ru" and not (_repo_root() / "xvoice_env" / "bin" / "python").exists():
            log.warning("[%s] xvoice_env is missing (bash scripts/setup_envs.sh xvoice): no Russian samples are made",
                        self.media.stem)
        elif language == "ru":  # makes only the missing / stale samples; a failure leaves English clips for those
            try:
                source_lang = self._source_lang()  # English keeps the bare call (and its samples' cache)
                self._module("ru_samples", "stt.ru_samples", [str(self.references)]
                             + (["--source-lang", source_lang] if source_lang != "en" else []))
            except (Exception, SystemExit) as error:  # noqa: BLE001 - the episode goes on with the English clips
                log.warning("[%s] Russian samples not made (%s), see logs/ru_samples.log: English clips are used "
                            "for the missing ones", self.media.stem, error)
        refs = _load_json(index) if index.exists() else []
        # read only: the person table resolves person ids, identities and renamed people (a v1 bank is not rewritten)
        bank = VoiceBank.load(self.voice_bank, merge_identities=merge) if self.voice_bank.exists() else None
        cards = _load_json(self.out / "speakers.json")
        subs = self.out / "subs.en.json"
        spoken = {c.get("speaker") for c in _load_json(subs)} if subs.exists() else None  # None: do not filter
        f5_cfg: dict[str, Any] = self.config["voiceover"].get("engines", {}).get("f5", {})
        pool: dict[str, list[str]] = f5_cfg.get("standin_pool") or {}
        donor_mode = str(f5_cfg.get("fallback", "vosk")) == "donor"  # people without a clip: donors, never TeraTTS
        donors_dir = f5_donors_dir(f5_cfg)
        donor_kw: dict[str, Any] = {"donors_dir": donors_dir} if donors_dir is not None else {}
        standins_path = self.references / "standins.json"
        # no season voice bank (a movie profile): the folder may hold unrelated films whose same-named people
        # ("John", "Sarah") must never share a donor, so the season file is neither read nor written
        season_standins = bool((self.config.get("voice_bank") or {}).get("enabled", True))
        standins: dict[str, dict[str, Any]] = (_load_json(standins_path)
                                               if season_standins and standins_path.exists() else {})
        before: dict[str, dict[str, Any]] = json.loads(json.dumps(standins))  # the file as this episode read it
        mapping: dict[str, str] = {}
        meta: dict[str, dict[str, Any]] = {}  # speaker id -> where the voice came from (speaker_voices.f5.meta.json)
        own = stand = generic = 0
        bare: dict[str, str] = {}  # speaker id -> gender of the people left on the generic voice
        pending: list[dict[str, Any]] = []  # known people without a clip: own-voice sample first, else a stand-in
        warned: set[str] = set()
        for card in cards:
            key = person_key(card)
            if spoken is not None and card["id"] not in spoken:
                continue
            ref = find_entry(refs, card, bank) if key else None
            if ref:
                clip = self._reference_clip(ref, language, warned)
                mapping[card["id"]] = voice_id(clip)
                meta[card["id"]] = {"kind": "bank",
                                    "source_id": str(card.get("person_id") or key or Path(ref["wav"]).stem),
                                    "reason": "voice_bank_ru" if clip.name.endswith(".ru.wav") else "voice_bank_en"}
                own += 1
                continue
            gender = card.get("gender") if card.get("gender") in pool else "male"
            if not key or not pool.get(gender):
                generic += 1
                bare[card["id"]] = str(card.get("gender"))
                continue
            pending.append(card)
        own_settings = self.config["voiceover"].get("engines", {}).get("f5", {}).get("own_voice") or {}
        # a person (named, an identity "V01" or a person id) without a 5 s clip gets an own-voice sample of their
        # speech in this episode when one can be made; the season stand-in is the fallback (The Amazing Race racers)
        offered = {c["id"]: str(c.get("gender")) for c in pending} if own_settings.get("enabled") else {}
        own_reasons: dict[str, str] = {}
        # split_mixed: speakers of unknown gender that are one voice get an own voice too; mixed ones are split per
        # line after the own voices (stt.voice_split). Off: nothing of this runs
        splitter = self._voice_splitter(own_settings, merge)
        unknown_ok: dict[str, str | None] = {}  # one voice of unknown gender -> its sure gender (meta only)
        split_todo: dict[str, str] = {}
        split: SplitOutcome | None = None
        gbv_rows: list[dict[str, Any]] = []  # resolve_gender_by_voice: per-line voices of flipped lines
        from stt.gender_resolve import REPORT_FILE, resolve_enabled

        resolve = resolve_enabled(self.config)
        if not resolve:
            (self.out / REPORT_FILE).unlink(missing_ok=True)  # a report of an earlier run with the option on
        try:
            if splitter is not None:
                unknown_ok, split_todo = self._judge_unknown(splitter, {**bare, **offered})
            converted = self._own_voice_mapping(
                {**bare, **offered}, reasons_out=own_reasons, also=set(unknown_ok),
                embedder=_shared_embedder(splitter) if splitter is not None else None)
            if splitter is not None:
                split = self._split_mixed(splitter, split_todo, own_reasons=own_reasons, converted=converted,
                                          bank_voices=mapping, bank_meta=meta, cards=cards, unknown_ok=unknown_ok)
            if resolve:  # its model leaves the GPU inside, the split's below: both before the donor profiling
                gbv_rows = self._resolve_gender_by_voice(splitter, bank_voices=mapping, bank_meta=meta,
                                                         converted=converted, cards=cards, unknown_ok=unknown_ok,
                                                         split=split)
        finally:
            if splitter is not None:
                splitter.close()  # its models leave the GPU before the donor profiling and ESpeech
        handled = split.handled if split is not None else set()
        line_split = _with_rows(split, gbv_rows)  # the rows of stt.dub per line: the split's and the resolved ones
        for card in pending:
            if card["id"] in converted or card["id"] in handled or donor_mode:
                continue  # donor mode: a pool or standins.json voice is never used as is; a split speaker's lines
                # have voices of their own
            key = person_key(card)
            gender = card.get("gender") if card.get("gender") in pool else "male"
            known = find_standin(standins, card, bank)
            pid = card.get("person_id") or (bank.find_person(key) if bank is not None else None)
            if known is None:  # the pool voice of this gender that the fewest people have so far
                taken = [v["voice"] for v in standins.values() if v.get("gender") == gender]
                spec = min(pool[gender], key=lambda x: taken.count(x))
                known = key if key not in standins or not pid else pid  # two people of one name: keyed by id
                standins[known] = {"voice": spec, "gender": gender, "episode": self.out.name,
                                   **({"person_id": pid} if pid else {})}
            spec = standins[known]["voice"]
            model = _repo_root() / _load_json(_repo_root() / self.config["voiceover"].get(
                "config", "voiceover_config.json"))["engine"]["model_path"] if spec.startswith("vosk:") else Path()
            mapping[card["id"]] = standin_voice(spec, self.references.parent / "fallback_voices", model, **donor_kw)
            meta[card["id"]] = {"kind": _standin_kind(str(spec)), "source_id": str(spec), "reason": "standin_pool"}
            stand += 1
        donors: dict[str, str] = {}
        donor_meta: dict[str, dict[str, Any]] = {}
        self._donor_generic: dict[str, str] = {}  # donor mode: the voice of a gender that sounds like no lead
        self._cue_voices: Path | None = None  # donor mode: a donor twin per line (cue_voices.f5.json)
        self._twin = _TwinSession(self) if donor_mode else None
        try:
            if donor_mode:  # everybody still without a voice: a matched donor of the library (season people keep theirs)
                unassigned = {c["id"]: str(c.get("gender")) for c in pending if c["id"] not in converted}
                unassigned.update({sid: gender for sid, gender in bare.items() if sid not in converted})
                for sid in handled:  # its lines have voices of their own; the tails get a donor twin per line
                    unassigned.pop(sid, None)
                donors, donor_meta = self._donor_voices(
                    unassigned, own={**mapping, **converted}, cards=cards, bank=bank, standins=standins,
                    donors_dir=donors_dir, own_reasons=own_reasons, pending_ids={c["id"] for c in pending})
                voices_now = {**mapping, **converted, **donors}
                self._cue_voices = self._line_twins(voices_now, donor_meta, donors_dir=donors_dir,
                                                    split=line_split)
            else:  # the parts of split speakers, or no file at all (a stale one of an earlier run is removed)
                self._cue_voices = self._save_cue_voices([], line_split)
        finally:
            if self._twin is not None:
                self._twin.close()  # the profiling models leave the GPU before ESpeech
            self._twin = None
        if season_standins:
            _write_standins(standins_path, before, standins, getattr(self, "lock", None))
        mapping.update(converted)
        for sid, voice in converted.items():
            meta[sid] = {"kind": _own_kind(sid, voice), "source_id": sid, "reason": "own_voice_sample"}
            if unknown_ok.get(sid):
                meta[sid]["inferred_gender"] = unknown_ok[sid]  # of the lines' voices; speakers.json keeps unknown
        mapping.update(donors)
        meta.update(donor_meta)
        for sid, gender in bare.items():
            if sid in converted or sid in donors:
                continue
            if sid in own_reasons:
                why = f"own_voice_failed:{own_reasons[sid]}"
            elif gender not in ("male", "female"):
                why = "unknown_gender"
            elif not own_settings.get("enabled"):
                why = "own_voice_disabled"
            else:
                why = "no_speaker_voice"
            meta[sid] = {"assigned": False, "reason": why}
        for sid, info in (split.summary.items() if split is not None else ()):
            entry = dict(meta.get(sid) or {"assigned": False, "reason": f"own_voice_failed:{own_reasons[sid]}"
                                           if sid in own_reasons else "mixed_cluster_split"})
            meta[sid] = {**entry, "split": info}
        path = self.out / "speaker_voices.f5.json"
        save_json(path, mapping)  # schema {speaker id: voice} stays: widen, the UI and line previews read it
        save_json(self.out / "speaker_voices.f5.meta.json", meta)
        log.info("[%s] F5 voices: %d speakers with their own clip, %d stand-ins from the pool, %d with an own-voice "
                 "sample (X-Voice), %d on the generic voice", self.media.stem, own, stand, len(converted),
                 generic - sum(1 for sid in converted if sid in bare) - sum(1 for sid in donors if sid in bare))
        if donor_mode:
            log.info("[%s] F5 voices: %d speakers on a donor of the ESpeech library (no TeraTTS)", self.media.stem,
                     len(donors))
        return path

    def _donor_voices(self, unassigned: dict[str, str], *, own: dict[str, str], cards: list[dict[str, Any]],
                      bank: Any, standins: dict[str, dict[str, Any]], donors_dir: Path | None,
                      own_reasons: dict[str, str], pending_ids: set[str],
                      ) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
        """``({speaker id: donor clip as a voice id}, {speaker id: meta})`` for the speakers of ``unassigned``
        (``{speaker id: gender}``) with ``fallback: "donor"``: the donor of the ESpeech library closest to each
        speaker's voice (``stt.donor_cast.assign_episode_donors``), away from the voices of the people who have
        their own clip (``own``). ``standins`` is edited in place (season people keep their donor; TeraTTS entries
        are migrated); the caller writes it. Also sets ``self._donor_generic``: the library's voice of each gender
        that sounds like none of the leads (``dub`` gives it to the lines without a speaker's voice).

        Voice prints are made on the CPU (a few short pieces per speaker: about a second, and no video memory is
        taken from the separation, the encoder or ESpeech), and only when somebody has to be matched: a season
        person with a valid donor in ``standins`` needs none. Without the episode's ``audio.wav`` or the model the
        values of the speaker cards are used. A library whose prints were made with other weights is not compared
        by voice at all (pitch and age still are); the meta then says ``embedding_sha_mismatch``."""
        import inspect

        from stt.donor_cast import (assign_episode_donors, collect_hero_embeddings, extract_speaker_features,
                                    load_library, parse_ref_id, resolve_voice_spec)
        from voiceover.engine_f5 import voice_id

        lib = load_library(donors_dir)  # a missing library stops the run: no silent TeraTTS
        compatible = _embeddings_compatible(lib)
        if not compatible:
            log.warning("[%s] the donor library's voice prints were made with other %s weights than the ones here: "
                        "donors are matched by pitch and age only, the leads' voices are not compared (rebuild the "
                        "library: python -m stt.donor_build)", self.media.stem, lib.embedding_model)
        by_id = {str(c.get("id")): c for c in cards}
        todo = [sid for sid, gender in unassigned.items()
                if not _standin_settled(by_id.get(sid), gender, standins, bank, lib)]
        subs_path = self.out / "subs.en.json"
        subs_rows: list[dict[str, Any]] = _load_json(subs_path) if subs_path.exists() else []
        embedder: Any = None
        if compatible and todo and (self.out / "audio.wav").is_file():
            try:
                from stt.refine_speakers import make_embedder

                embedder = make_embedder(lib.embedding_model, "cpu")
            except Exception as error:  # noqa: BLE001 - donors are still matched by the cards' values
                log.warning("[%s] voice-print model for the donor match not loaded (%s): the speaker cards' values "
                            "are used", self.media.stem, error)
        # the people who get a donor now are never leads: nobody is kept away from their own voice
        lead_cards = [c for c in cards if str(c.get("id")) not in unassigned]
        hero_kw: dict[str, Any] = {"bank": bank, "references_dir": self.references,
                                   "embedding_model": lib.embedding_model}
        if "exclude_speakers" in inspect.signature(collect_hero_embeddings).parameters:
            hero_kw["exclude_speakers"] = set(unassigned)
        # an incompatible library: the cards' prints are in another space too, so they are left out of the match
        match_cards = cards if compatible else [{k: v for k, v in c.items() if k != "embedding"} for c in cards]
        heroes: list[Any] = []
        features: dict[str, dict[str, Any]] | None = None
        try:
            if compatible:
                heroes = list(collect_hero_embeddings(lead_cards, own, embedder=embedder, **hero_kw))
            if todo:
                features = extract_speaker_features(self.out, todo, cards=match_cards, subs=subs_rows,
                                                    embedder=embedder, embedding_model=lib.embedding_model)
        except RuntimeError as error:  # the model failed on the audio: matched by the speaker cards' values
            log.warning("[%s] voice prints for the donor match failed (%s): the speaker cards' values are used",
                        self.media.stem, error)
            heroes = list(collect_hero_embeddings(lead_cards, own, embedder=None, **hero_kw)) if compatible else []
            features = None
        finally:
            embedder = None
        self._donor_generic = {gender: voice_id(lib.default_voice(gender, hero_embeddings=heroes).wav_path)
                               for gender in ("female", "male")}
        self._donor_heroes = list(heroes)
        if not unassigned:
            return {}, {}
        twin = getattr(self, "_twin", None)
        profiles: dict[str, Any] = {}
        if twin is not None and todo and lib.has_twin_features():
            profiles = twin.speaker_profiles(todo, subs_rows, keep_embedding=compatible)
        refs, match, _changed = assign_episode_donors(
            self.out, unassigned, library=lib, standins=standins, cards=match_cards, subs=subs_rows, bank=bank,
            hero_embeddings=heroes, speaker_features=features, speaker_profiles=profiles,
            target_language=self._source_lang() if profiles else None,
            target_means=twin.episode_means(profiles) if twin is not None and profiles else None)
        voices: dict[str, str] = {}
        meta: dict[str, dict[str, Any]] = {}
        for sid, ref_spec in refs.items():
            # a real clip path with its content hash: widen, line previews and the audit read it like any clip
            voices[sid] = resolve_voice_spec(ref_spec, donors_dir=donors_dir)
            if sid in own_reasons:
                why = f"own_voice_failed:{own_reasons[sid]}"
            elif sid in pending_ids:
                why = "donor_standin"  # a season person without a clip: their donor is kept in standins.json
            elif unassigned[sid] not in ("male", "female"):
                why = "unknown_gender"
            else:
                why = "donor_fallback"
            info = {k: v for k, v in (match.get(sid) or {}).items() if k in DONOR_MATCH_KEYS and v is not None}
            if sid in profiles:
                info["profile"] = "vocal_stem"
            donor_gender = lib.get(parse_ref_id(ref_spec)).gender
            meta[sid] = {"kind": "donor_twin", "source_id": ref_spec, "gender": donor_gender, "reason": why,
                         **({"match": info} if info else {}),
                         **({} if compatible else {"embedding_sha_mismatch": True})}
        return voices, meta

    def _line_twins(self, voices: dict[str, str], donor_meta: dict[str, dict[str, Any]], *,
                    donors_dir: Path | None, split: SplitOutcome | None = None) -> Path | None:
        """``cue_voices.f5.json``: a donor twin for each line that would otherwise take the generic voice of its
        gender (``fallback: "donor"``): lines heard as the other gender (``gender_by_voice``), lines of a speaker
        without a voice, and gendered lines of an unknown-gender cluster whose donor is of the other gender. Each
        line is profiled on the vocal stem; neighbouring lines of one speaker share a donor
        (``stt.donor_cast.assign_line_donors``). Returns the file, or None (and no stale file) when no line has
        one. Lines with a filled / captioned / hand-set voice are left to ``stt.dub``.

        ``split`` (``stt.voice_split.SplitOutcome``, ``split_mixed``): the lines of split speakers' parts keep their
        rows (no twin) when ``stt.dub`` will use them (``dub.split_row``: not for a line a person fixed, moved to
        another speaker or heard as the other gender), their tails get a twin even when the speaker has a voice
        (reason ``mixed_cluster_tail``, the row marked ``tail``; a tail of unknown gender is matched by the gender
        heard on it), and all of them are saved together (``_save_cue_voices``; a part's row a twin replaced is
        left out, so no line has two rows)."""
        from stt import dub as dub_script
        from stt.donor_cast import LineTarget, assign_line_donors, load_library, parse_ref_id, resolve_voice_spec

        twin = getattr(self, "_twin", None)
        if twin is None or not (self.out / "subs.ru.json").exists():
            return self._save_cue_voices([], split)
        records, skip, corrected = dub_script.load_records(self.out)
        on_screen_voice = str(self.on_screen()["voice"])
        fill_voice = str((self.config.get("fill") or {}).get("voice", "neutral"))
        rows_of_split: dict[tuple[int, int], dict[str, Any]] = {}
        if split is not None:
            rows_of_split = {(int(r["start"]), int(r["end"])): r for r in [*split.rows, *split.tail_rows()]}
        tails: dict[tuple[int, int], dict[str, Any]] = split.tails if split is not None else {}
        targets: list[LineTarget] = []
        tail_keys: set[tuple[int, int]] = set()
        for rec in records:
            gender = rec.get("gender")
            key = dub_script.cue_key(rec)
            row = dub_script.split_row(rec, rows_of_split, on_screen_voice=on_screen_voice, fill_voice=fill_voice,
                                       corrected=corrected) if rows_of_split else None
            if row is not None and str(row.get("kind")) in dub_script.SPLIT_KINDS:
                continue  # a part of a split speaker that stt.dub voices: its own clone or a lead's voice
            tail = tails.get(key) if row is not None else None  # a tail stt.dub takes as one
            if tail is not None and gender not in ("male", "female") and tail.get("gender") in ("male", "female"):
                gender = tail["gender"]
            if rec["index"] in skip or gender not in ("male", "female") or not " ".join(rec.get("text") or []).strip():
                continue
            if not dub_script.line_twin_eligible(rec, on_screen_voice=on_screen_voice, fill_voice=fill_voice,
                                                 corrected=corrected):
                continue  # the same lines stt.dub would never give a line twin
            sid = str(rec.get("speaker") or "")
            own = voices.get(sid)
            if tail is not None:
                reason = str(tail.get("reason") or "mixed_cluster_tail")
                tail_keys.add(key)
            elif rec.get("gender_by_voice"):
                reason = "gender_by_voice"
            elif own is None:
                reason = "no_speaker_voice"
            elif sid in donor_meta and donor_meta[sid].get("gender") not in (None, gender):
                reason = "unknown_gender"  # a cluster of unknown gender: its donor is of the other gender
            else:
                continue
            targets.append(LineTarget(key=key, gender=str(gender), speaker=sid, reason=reason))
        if not targets:
            return self._save_cue_voices([], split)
        lib = load_library(donors_dir)
        compatible = _embeddings_compatible(lib)
        profiles = twin.line_profiles([(t.key[0] / 1000.0, t.key[1] / 1000.0) for t in targets])
        for target, profile in zip(targets, profiles):
            if profile is not None and not compatible:  # prints of other weights than the library's
                profile.embedding = None
            target.profile = profile
        subs_path = self.out / "subs.en.json"
        subs_rows: list[dict[str, Any]] = _load_json(subs_path) if subs_path.exists() else []
        speaker_donors = {sid: str(m["source_id"]) for sid, m in donor_meta.items() if m.get("kind") == "donor_twin"}
        refs, infos = assign_line_donors(targets, library=lib, hero_embeddings=getattr(self, "_donor_heroes", []),
                                         speaker_donors=speaker_donors, subs=subs_rows,
                                         target_language=self._source_lang(), target_means=twin.means or None)
        if not refs:
            return self._save_cue_voices([], split)
        by_key = {t.key: t for t in targets}
        rows = []
        for key, spec in sorted(refs.items()):
            info = infos.get(key) or {}
            rows.append({"start": key[0], "end": key[1], "voice": resolve_voice_spec(spec, donors_dir=donors_dir),
                         "kind": "donor_twin", "source_id": spec, "gender": lib.get(parse_ref_id(spec)).gender,
                         "speaker": by_key[key].speaker, "reason": by_key[key].reason,
                         **({"tail": True} if key in tail_keys else {}),
                         "match": {k: v for k, v in info.items() if (k in DONOR_MATCH_KEYS or k in (
                             "group_lines", "group_profiled", "is_mixed")) and v is not None}})
        log.info("[%s] F5 voices: %d of %d lines without a voice of their own got a donor twin of their own",
                 self.media.stem, len(rows), len(targets))
        return self._save_cue_voices(rows, split, library_version=lib.library_version)

    def _save_cue_voices(self, rows: list[dict[str, Any]], split: SplitOutcome | None = None, *,
                         library_version: str | None = None) -> Path | None:
        """Write ``cue_voices.f5.json`` (``{"schema": "cue-voices-v1", "cues_sha1", "library_version"?, "cues"}``):
        the donor twins ``rows`` plus the rows of the split speakers (``split``: their parts, except a part's line a
        twin replaced, then ``tail`` rows for the tails that got no twin): one row per line. ``cues_sha1`` is
        ``stt.acoustic.cues_fingerprint`` of ``subs.ru.json``: a file made for other lines is ignored by ``stt.dub``
        and the line preview. No row: no file (a stale one is removed) and None."""
        from stt.acoustic import cues_fingerprint

        path = self.out / CUE_VOICES
        matched = {(int(r["start"]), int(r["end"])) for r in rows}
        parts = [r for r in split.rows if (int(r["start"]), int(r["end"])) not in matched] if split is not None else []
        merged = list(rows) + (parts + split.tail_rows(matched) if split is not None else [])
        if not merged:
            path.unlink(missing_ok=True)
            return None
        subs_ru = self.out / "subs.ru.json"
        data: dict[str, Any] = {"schema": "cue-voices-v1"}
        if subs_ru.exists():
            data["cues_sha1"] = cues_fingerprint(_load_json(subs_ru))
        if library_version is not None:
            data["library_version"] = library_version
        data["cues"] = sorted(merged, key=lambda r: (int(r["start"]), int(r["end"])))
        save_json(path, data)
        return path

    def _voice_splitter(self, own_settings: dict[str, Any], merge_identities: bool) -> EpisodeSplitter | None:
        """The per-line splitter of mixed speakers (``stt.voice_split.EpisodeSplitter``) when
        ``voiceover.engines.f5.own_voice.split_mixed`` (with ``enabled``) is on and the episode has its audio and
        words, else None: nothing of the split runs and nothing changes. Called on the ESpeech path only; a splitter
        that cannot read the episode (a broken ``subs.ru.json``) is logged and None."""
        if not (own_settings.get("enabled") and own_settings.get("split_mixed")):
            return None  # off: stt.voice_split is not even imported
        from stt.voice_split import EpisodeSplitter
        if not all((self.out / name).is_file() for name in ("audio.wav", "words.json", "subs.en.json")):
            log.warning("[%s] split_mixed: no audio.wav / words.json / subs.en.json: mixed speakers are not split",
                        self.media.stem)
            return None
        source_lang = self._source_lang()
        try:
            return EpisodeSplitter(self.out, own_settings, merge_identities=merge_identities, device=_twin_device(),
                                   source_lang=source_lang)
        except Exception as error:  # noqa: BLE001 - the split is optional: the speakers stay as before
            log.warning("[%s] split_mixed: the episode is not readable (%s: %s): mixed speakers are not split",
                        self.media.stem, type(error).__name__, error)
            return None

    def _judge_unknown(self, splitter: EpisodeSplitter,
                       speakers: dict[str, str]) -> tuple[dict[str, str | None], dict[str, str]]:
        """``({sid: sure gender or None}, {sid: trigger})``: the speakers of unknown gender that are one voice (they
        get an own voice like anybody) and those that hold several (split per line)."""
        from stt.voice_split import TRIGGER_UNKNOWN

        one: dict[str, str | None] = {}
        several: dict[str, str] = {}
        for sid, gender in speakers.items():
            if gender in ("male", "female"):
                continue
            try:
                verdict = splitter.judge_unknown(sid)
            except Exception as error:  # noqa: BLE001 - the speaker stays as before
                log.warning("[%s] split_mixed: %s not judged (%s: %s)", self.media.stem, sid,
                            type(error).__name__, error)
                continue
            if verdict.state == "homogeneous":
                one[sid] = verdict.gender
            elif verdict.state == "heterogeneous":
                several[sid] = TRIGGER_UNKNOWN
        return one, several

    def _split_mixed(self, splitter: EpisodeSplitter, todo: dict[str, str], *, own_reasons: dict[str, str],
                     converted: dict[str, str], bank_voices: dict[str, str], bank_meta: dict[str, dict[str, Any]],
                     cards: list[dict[str, Any]], unknown_ok: dict[str, str | None]) -> SplitOutcome | None:
        """``stt.voice_split.SplitOutcome`` of the mixed speakers: own voice failed as mixed, unknown gender with
        several voices (``todo``), and own voices that dropped ``HIDDEN_DROPPED_S`` of another voice. The leads a
        part may be reclaimed by: the speakers with a season clip (``bank_voices``) or an own voice. A failure
        leaves every speaker as before (None)."""
        from stt.voice_split import HIDDEN_DROPPED_S, TRIGGER_HIDDEN, TRIGGER_MIXED

        todo = dict(todo)
        for sid, reason in own_reasons.items():
            if sid not in converted and ("mixed voices" in reason or "do not agree" in reason):
                todo.setdefault(sid, TRIGGER_MIXED)
        try:
            for sid in converted:
                if splitter.hidden_dropped_s(sid) >= HIDDEN_DROPPED_S:
                    todo.setdefault(sid, TRIGGER_HIDDEN)
            if not todo:
                return None
            by_id = {str(c.get("id")): c for c in cards}
            heroes = {sid: {"voice": voice, "gender": (by_id.get(sid) or {}).get("gender"),
                            "source_id": str((bank_meta.get(sid) or {}).get("source_id") or sid), "hero_speaker": sid}
                      for sid, voice in bank_voices.items() if (bank_meta.get(sid) or {}).get("kind") == "bank"}
            heroes.update({sid: {"voice": voice, "source_id": sid, "hero_speaker": sid,
                                 "gender": unknown_ok.get(sid) or (by_id.get(sid) or {}).get("gender")}
                           for sid, voice in converted.items()})
            outcome = splitter.run(todo, heroes=heroes)
        except Exception as error:  # noqa: BLE001 - the split is optional: the speakers stay as before
            log.warning("[%s] split_mixed failed (%s: %s): mixed speakers are left as before", self.media.stem,
                        type(error).__name__, error)
            return None
        log.info("[%s] split_mixed: %d speakers split per line (%d lines with a voice of their own, %d tails)",
                 self.media.stem, len(outcome.handled), len(outcome.rows), len(outcome.tails))
        return outcome

    def _resolve_gender_by_voice(self, splitter: EpisodeSplitter | None, *, bank_voices: dict[str, str],
                                 bank_meta: dict[str, dict[str, Any]], converted: dict[str, str],
                                 cards: list[dict[str, Any]], unknown_ok: dict[str, str | None],
                                 split: SplitOutcome | None) -> list[dict[str, Any]]:
        """``own_retain`` / ``reassign`` rows of ``cue_voices`` for the ``gender_by_voice`` lines
        (``stt.gender_resolve``, ``resolve_gender_by_voice``). The people with a real voice: a season clip
        (``bank_voices`` / ``bank_meta``) or an own-voice sample of the whole speaker (``converted``). Lines a split
        row already voices or takes off their voice are left alone. The split's voice-print model is shared when there
        is one; a model loaded here leaves the GPU before this returns. A failure gives no rows (the lines keep their
        donor twin or generic voice)."""
        from stt.gender_resolve import REAL_KINDS, GenderResolver

        by_id = {str(c.get("id")): c for c in cards}

        def gender(sid: str) -> Any:
            card_gender = (by_id.get(sid) or {}).get("gender")
            return card_gender if card_gender in ("male", "female") else unknown_ok.get(sid) or card_gender

        voices: dict[str, dict[str, Any]] = {}
        for sid, voice in bank_voices.items():
            kind = (bank_meta.get(sid) or {}).get("kind")
            if kind in REAL_KINDS:
                voices[sid] = {"voice": voice, "kind": kind, "gender": gender(sid),
                               "source_id": str((bank_meta.get(sid) or {}).get("source_id") or sid)}
        for sid, voice in converted.items():
            if _own_kind(sid, voice) in REAL_KINDS:
                voices[sid] = {"voice": voice, "kind": _own_kind(sid, voice), "source_id": sid, "gender": gender(sid)}
        claimed: set[tuple[int, int]] = set()
        if split is not None:
            claimed = {(int(r["start"]), int(r["end"])) for r in split.rows} | set(split.tails)
        resolver: Any = None
        try:
            resolver = GenderResolver(
                self.out, device=_twin_device(), embedder=_shared_embedder(splitter) if splitter is not None else None,
                on_screen_voice=str(self.on_screen()["voice"]),
                fill_voice=str((self.config.get("fill") or {}).get("voice", "neutral")))
            outcome = resolver.run(voices, claimed=claimed)
        except Exception as error:  # noqa: BLE001 - optional: the lines keep their donor twin / generic voice
            from stt.gender_resolve import REPORT_FILE

            (self.out / REPORT_FILE).unlink(missing_ok=True)
            log.warning("[%s] resolve_gender_by_voice failed (%s: %s): flipped lines are left as before",
                        self.media.stem, type(error).__name__, error)
            return []
        finally:
            if resolver is not None:
                resolver.close()
        return outcome.rows

    def _own_voice_mapping(self, bare: dict[str, str], *, reasons_out: dict[str, str] | None = None,
                           also: set[str] | frozenset[str] = frozenset(), embedder: Any = None) -> dict[str, str]:
        """``{speaker id: voice id of a Russian sample}`` for the male / female speakers left on the generic voice
        when ``voiceover.engines.f5.own_voice.enabled``: X-Voice says their Russian lines in the voice of a clean
        prompt of their speech in this episode (``stt.own_voice``) and ESpeech clones that sample like any clip.
        Speakers without a prompt or sample stay as they are; the reasons are logged (and copied to ``reasons_out``).
        ``also``: speakers of unknown gender found to be one voice (``split_mixed``), offered too; ``embedder``: a
        voice-print model already loaded (by the split), used instead of loading another."""
        settings = self.config["voiceover"].get("engines", {}).get("f5", {}).get("own_voice") or {}
        todo = [sid for sid, gender in bare.items() if gender in ("male", "female") or sid in also]
        if not settings.get("enabled") or not todo:
            return {}
        from stt.own_voice import build_voices
        from voiceover.engine_f5 import voice_id

        reasons: dict[str, str] = {}
        source_lang = self._source_lang()
        lang: dict[str, Any] = {"source_lang": source_lang} if source_lang != "en" else {}
        if embedder is not None:
            lang["embedder"] = embedder
        samples = build_voices(self.out, todo, settings, reasons=reasons, **lang)
        for sid, reason in reasons.items():
            log.info("[%s] no own-voice sample for %s (%s): the generic voice stays", self.media.stem, sid, reason)
        if reasons_out is not None:
            reasons_out.update({sid: str(reason) for sid, reason in reasons.items() if sid not in samples})
        return {sid: voice_id(wav) for sid, wav in samples.items()}

    def _host_speakers(self) -> list[str]:
        """Speaker ids of the show's host: people of the season cast with a "host" role (else the
        speaker cards' own role)."""
        from stt.voice_bank import same_person

        cards = _load_json(self.out / "speakers.json")
        cast = _load_json(self.cast).get("cast", []) if self.cast.exists() else []
        hosts = [p["name"] for p in cast if "host" in str(p.get("role", "")).lower()]
        if hosts:
            return [c["id"] for c in cards if c.get("name") and any(same_person(c["name"], h) for h in hosts)]
        return [c["id"] for c in cards if re.search(r"\bhost\b", str(c.get("role", "")).lower())]

    def _host_voices(self) -> Path | None:
        """{speaker id: voice} giving the host ``voiceover.host_voice`` (TeraTTS) in the Vosk / TeraTTS track."""
        host = self.config["voiceover"].get("host_voice")
        if not host or self.engine not in ("vosk", "teratts"):
            return None
        voice = f"teratts:{host}" if self.engine == "vosk" else str(host)
        mapping = {sid: voice for sid in self._host_speakers()}
        path = self.out / f"speaker_voices.{self.engine}.json"
        save_json(path, mapping)
        save_json(self.out / f"speaker_voices.{self.engine}.meta.json",
                  {sid: {"kind": "host", "source_id": str(host), "reason": "host_voice"} for sid in mapping})
        log.info("[%s] host voice %s for %s", self.media.stem, host, ", ".join(mapping) or "nobody (no host found)")
        return path

    def dub(self) -> None:
        from stt import dub

        generic: dict[str, Any] = dict(self._engine()["voices"])
        speaker_voices = self._speaker_voices() if self.engine == "f5" else self._host_voices()
        if self.engine == "f5":
            generic = self._hero_safe_voices(generic)
        voices = ",".join(f"{k}={v}" for k, v in generic.items())
        argv = [str(self.out), "--voices", voices, "--interjections", self.config["dub"].get("interjections", "overlap"),
                "--output", f"dub.ru.{self.engine}.json",
                "--fill-voice", str((self.config.get("fill") or {}).get("voice", "neutral"))]
        if speaker_voices is not None:
            argv += ["--speaker-voices", str(speaker_voices)]
            meta = speaker_voices.with_name(f"{speaker_voices.stem}.meta.json")
            if meta.exists():
                argv += ["--speaker-voice-meta", str(meta)]
        cue_voices = getattr(self, "_cue_voices", None) if self.engine == "f5" else None
        if cue_voices is not None and Path(cue_voices).is_file():  # fallback: "donor" or split_mixed
            argv += ["--cue-voices", str(cue_voices)]
        argv += ["--report", f"dub.report.{self.engine}.json"]
        on_screen = self.on_screen()
        argv += ["--on-screen-voice", str(on_screen["voice"]), "--neutral-gender", str(on_screen["neutral_gender"])]
        argv += self._show_dub_argv()
        dub.main(argv)
        policy = self.dub_policy_stamp
        policy.parent.mkdir(parents=True, exist_ok=True)
        policy.write_text(self.dub_policy_key() + "\n", encoding="utf-8")

    def _hero_safe_voices(self, voices: dict[str, Any]) -> dict[str, Any]:
        """``voices`` (the engine's voice per gender) for the dubbing script. With ``fallback: "donor"`` every
        gender left on ``"auto"`` takes the donor ``_speaker_voices`` found to sound like none of the episode's
        leads, so the lines without a speaker's voice (heard as another gender, fills, corrected by hand) do not
        speak in a lead's voice either. A voice named in the settings is kept; so is everything in other modes."""
        safe: dict[str, str] = getattr(self, "_donor_generic", None) or {}
        f5_cfg: dict[str, Any] = (self.config.get("voiceover") or {}).get("engines", {}).get("f5", {})
        if not safe or str(f5_cfg.get("fallback", "vosk")) != "donor":
            return voices
        out = dict(voices)
        for gender, named in (f5_cfg.get("voices") or {}).items():
            if named == "auto" and gender in out:
                out[gender] = safe["female" if gender == "female" else "male"]
        return out

    def dub_policy_key(self) -> str:
        """What the dubbing script depends on beside its inputs: the show policies
        (``stt.shows.ShowProfile.dub_key``) and, only for ESpeech with ``fallback: "donor"``, that mode with the
        donor library's version and the twin matcher (``twins=v2``: the line twins and the v2 voice match), and,
        only for ESpeech with ``own_voice.split_mixed`` on, the per-line split of mixed speakers (``split=v1``), and,
        only for ESpeech with ``resolve_gender_by_voice`` on (``stt.gender_resolve.resolve_enabled``), the resolved
        ``gender_by_voice`` lines (``gbv=v1``). The other modes add nothing, so their episodes' stamps stay valid."""
        key = str(self.profile.dub_key())
        if self.engine != "f5":
            return key
        f5_cfg: dict[str, Any] = (self.config.get("voiceover") or {}).get("engines", {}).get("f5", {})
        split = ""
        own_settings = f5_cfg.get("own_voice") or {}
        if own_settings.get("split_mixed"):
            from stt.voice_split import SPLIT_VERSION, split_enabled

            split = f"|split={SPLIT_VERSION}" if split_enabled(own_settings) else ""
        if f5_cfg.get("resolve_gender_by_voice"):
            from stt.gender_resolve import RESOLVE_VERSION, resolve_enabled

            split += f"|gbv={RESOLVE_VERSION}" if resolve_enabled(self.config) else ""
        if str(f5_cfg.get("fallback", "vosk")) != "donor":
            return key + split
        from stt.donor_cast import load_library

        try:
            version = load_library(f5_donors_dir(f5_cfg)).library_version
        except (OSError, ValueError):  # the dub stage itself reports the missing library
            version = "missing"
        return f"{key}|f5_fallback=donor:{version}|twins=v2{split}"

    @property
    def dub_policy_stamp(self) -> Path:
        """What the last dubbing script was made with (``dub_policy_key``)."""
        return self.out / ".stages" / f"dub.{self.engine}.policy"

    def dub_policy_changed(self) -> bool:
        """Whether the show's dub policies, the donor mode of ESpeech or its library's version differ from the last
        dubbing script's (a script made before the policies existed counts as made with the defaults)."""
        stamp = self.dub_policy_stamp
        used = stamp.read_text(encoding="utf-8").strip() if stamp.exists() else ""
        return used != self.dub_policy_key()

    def _show_dub_argv(self) -> list[str]:
        """``stt.dub`` flags of the show profile: sound descriptions kept as sound, the opening / ending not voiced."""
        argv: list[str] = []
        if self.profile.preserve_non_speech:
            argv.append("--preserve-non-speech")
        policy = self.profile.skip_op_ed
        if policy.enabled:
            from stt.show_events import media_chapters, op_ed_intervals

            source = _load_json(self.out / "source.json") if (self.out / "source.json").exists() else {}
            chapters = source.get("chapters") if isinstance(source.get("chapters"), list) else None
            if chapters is None and policy.chapters:
                chapters = media_chapters(self.media)
            records = _load_json(self.out / "subs.ru.json") if (self.out / "subs.ru.json").exists() else []
            spans = op_ed_intervals(policy, records, chapters or [])
            if spans:
                argv += ["--op-ed", ",".join(f"{a:.3f}-{b:.3f}" for a, b in spans)]
            log.info("[%s] opening / ending not voiced: %s", self.media.stem,
                     ", ".join(f"{a:.1f}-{b:.1f} s" for a, b in spans) or "none found")
        return argv

    def _voiceover_config(self) -> Path:
        """voiceover_config.json with this run's engine, voices, text preparation and timing; saved per engine."""
        cfg = self.config["voiceover"]
        vo_config = _load_json(_repo_root() / cfg.get("config", "voiceover_config.json"))
        engine = {k: v for k, v in self._engine().items() if k != "voices"}
        if "sample_rate" in engine:  # export rate of the track (TeraTTS speaks at 44.1 kHz)
            vo_config["export"] = {**vo_config.get("export", {}), "sample_rate": int(engine.pop("sample_rate"))}
        normalization = {**vo_config["engine"].get("normalization", {}), **cfg.get("normalization", {}),
                         **engine.pop("normalization", {})}
        if (self.out / "stress.json").exists():
            normalization["stress_dict"] = str((self.out / "stress.json").resolve())
        vo_config["engine"] = {**vo_config["engine"], **engine, "name": self.engine, "normalization": normalization,
                               "voice": engine.get("voice") or self._engine()["voices"]["male"]}
        vo_config["policy"] = effective_voiceover_policy(self.config, vo_config)
        vo_config["units"] = {**vo_config.get("units", {}), **cfg.get("units", {})}
        openrouter = {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1",
                      "api_key_env": "OPENROUTER_API_KEY", "reasoning": "default", "max_tokens": 8192}
        vo_config["llm"] = {**vo_config.get("llm", {}), **openrouter, "model": self.llm("voiceover")}  # shortening
        vo_config["verify"] = {**vo_config.get("verify", {}),
                               "llm": {**vo_config.get("verify", {}).get("llm", {}), **openrouter,
                                       "model": self.llm("voiceover")}}  # meaning check of shortened lines
        config_path = self.out / f"voiceover.{self.engine}.config.json"
        save_json(config_path, vo_config)
        return config_path

    def _stress_input_unchanged(self) -> bool:
        """The stress check was made on exactly the lines of this engine's dubbing script."""
        from voiceover.stress_check import lines_sha256

        dub, result = self.out / f"dub.ru.{self.engine}.json", self.out / "stress.json"
        try:
            recorded = _load_json(result).get("lines_sha256")
            return bool(recorded) and dub.exists() and recorded == lines_sha256(_load_json(dub))
        except (OSError, ValueError):
            return False

    def stress(self) -> None:
        cfg = self.config["voiceover"]
        if not cfg.get("stress_check", True):
            save_json(self.out / "stress.json", {"schema": "voiceover-stress-v3", "skipped": True})
            return
        models = self.llm("stress")
        screen = self.llm("stress_screen") if (self.config.get("llm") or {}).get("stages", {}).get("stress_screen") \
            else None
        args = [str((self.out / f"dub.ru.{self.engine}.json").resolve()), "--out", str((self.out / "stress.json").resolve()),
                "--config", str(self._voiceover_config().resolve()),  # the texts exactly as this engine prepares them
                "--models", ",".join(models if isinstance(models, list) else [models])]
        if (self.out / "glossary.json").exists():  # the show's names, checked in every case form
            args += ["--names", str((self.out / "glossary.json").resolve())]
        if cfg.get("season_stress", True):  # one stress per name for the whole season
            args += ["--season", str(self.season_stress.resolve())]
        if cfg.get("stress_proofread", False):  # sol reads every line; its proposals go to the vote
            proofreader = self.llm("stress_proofread")
            args += ["--proofread", proofreader[0] if isinstance(proofreader, list) else proofreader,
                     "--proofread-passes", str(int(cfg.get("stress_proofread_passes", 2)))]
        self._module("stress", "voiceover.stress_check", args + (["--screen", screen] if screen else ["--no-screen"]))

    def voiceover(self) -> None:
        config_path = self._voiceover_config()
        self._reset_voiceover_dir()
        self._module(f"voiceover.{self.engine}", "voiceover.pipeline", [
            "run", str((self.out / f"dub.ru.{self.engine}.json").resolve()), "--out", str(self.vo_dir.resolve()),
            "--config", str(config_path.resolve())])

    # Kept when the voice-over folder starts afresh: manual overrides, and the first measurement of every line
    # (``voiceover.pipeline.stage_synth0`` takes over its rows for unchanged texts, so a time shift needs no synthesis),
    # and the speech check (``voiceover.speech_check`` reuses the results of clips whose audio and text did not change,
    # keyed by their sha: after an edit of ``corrections.json`` only the changed clips are heard again).
    KEPT_ON_RESET = ("overrides.json", "durations0.json", "speech_check.json")

    def _reset_voiceover_dir(self) -> None:
        """A new dubbing script needs a fresh voice-over folder; the files of ``KEPT_ON_RESET`` are kept."""
        cues = self.vo_dir / "cues.json"
        if not cues.exists() or _same_cues(cues, self.out / f"dub.ru.{self.engine}.json"):
            return
        kept = {name: (self.vo_dir / name).read_bytes() for name in self.KEPT_ON_RESET if (self.vo_dir / name).exists()}
        shutil.rmtree(self.vo_dir)
        if kept:
            self.vo_dir.mkdir(parents=True)
            for name, data in kept.items():
                (self.vo_dir / name).write_bytes(data)
        log.info("[%s] voiceover: dubbing script changed, started a fresh %s", self.media.stem, self.vo_dir.name)

    def _user_forces(self, stage: str) -> bool:
        """Did the user's ``--force`` (a stage name) ask for ``stage`` to be done again (it or an earlier stage)?"""
        from stt.stage_runner import STAGES

        forced = getattr(self.args, "user_force", None) or getattr(self.args, "force", None)
        return isinstance(forced, str) and forced in STAGES and STAGES.index(forced) <= STAGES.index(stage)

    def check(self) -> None:
        if not self.config["voiceover"].get("speech_check", True):
            save_json(self.vo_dir / "speech_check.json", {"schema": "voiceover-speech-check-v1", "skipped": True})
            return
        argv = [str(self.vo_dir.resolve()), "--root", str(_repo_root())]
        if self._user_forces("check"):  # the user asked for this stage again: every clip is heard again
            argv.append("--force")
        self._module(f"check.{self.engine}", "voiceover.speech_check", argv)
        review = self.out / "review.json"
        with self.lock or nullcontext():  # the other lane may be writing it
            if self.config.get("review", True) and _review_is_stale(self.out):
                try:  # lines to check by ear: a help for a person, never a reason to stop the episode
                    self._module("review", "stt.review", [str(self.out.resolve())])
                except SystemExit as error:
                    log.warning("[%s] %s", self.media.stem, error)
