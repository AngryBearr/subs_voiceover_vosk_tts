"""Declarative show profile: what a show needs beyond Survivor, read from the merged config.

The profile lives in the existing ``shows`` overlay (``stt.config.apply_show``): a show's ``settings.show`` block
becomes ``config["show"]`` after the overlay, and ``ShowProfile.from_config`` reads it. Every key is optional; a
config without ``show`` (Survivor, the implicit base, or ``--show none``) gets the defaults below:

- ``subtitles_first`` (false): verified existing subtitles give the text and timing of the transcript; the ASR stays
  the fallback when they are missing or do not fit (``stt.subtitles_first``).
- ``source_lang`` ("en"): language of the original speech; it reaches the ASR, the subtitle search and its cache, the
  translation and proofreading prompts. Backends that only know English stop the run at its start (``language_problems``).
- ``cast_scope`` ("season" | "show"): one ``<season>.cast.json`` beside the voice bank, or one ``<show>.cast.json`` for
  every season of the show.
- ``merge_identities``: the ``voice_bank.merge_identities`` switch (true; anime: false, one voice actor never merges
  two characters). Either key may be set; they must agree.
- ``preserve_non_speech`` (true, every show): "[laughter]", "(applause)", "[DOOMSDAY ROARS]", "♪ ... ♪" lines are
  marked ``non_speech``: not voiced, not turned into crowd shouts; the original sound stays (``stt.dub``,
  ``stt.crowd``); inline cues ("[WHISPERING] Are you suicidal?") are taken out of the voiced text. ``false`` voices
  every line as written.
- ``skip_op_ed`` (false | true | {"intervals": [[s, e], ...], "chapters": true, "markers": true}): lines inside the
  opening / ending are not voiced; times are never shifted.
- ``cast_kind`` ("survivor" | "teams" | "anime" | "generic"), ``card_kind`` ("single" | "team"), ``core_roles``
  (["contestant", "host"]): how the cast is asked for, how name cards are read and who is a candidate everywhere.

Profiles shipped in ``stt_config.json``: ``amazing race`` (teams), ``anime`` (Japanese audio) and ``movie`` (one
feature-length video: subtitles first, a generic cast, no season voices and no voice bank, the mix in 15-minute blocks).
A profile is chosen by its key occurring in the video's path, or by ``--show``.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CAST_KINDS = ("survivor", "teams", "anime", "generic")
CARD_KINDS = ("single", "team")
CAST_SCOPES = ("season", "show")
DEFAULT_CORE_ROLES = ("contestant", "host")
KEYS = frozenset({"subtitles_first", "source_lang", "cast_scope", "merge_identities", "preserve_non_speech",
                  "skip_op_ed", "cast_kind", "card_kind", "core_roles"})
OP_ED_KEYS = frozenset({"enabled", "intervals", "chapters", "markers"})
_LANG = re.compile(r"^[a-z]{2,3}$")

# ASR models called with English hard-coded (stt.asr: Cohere / Qwen get "en" / "English"); Whisper takes any language.
ENGLISH_ONLY_ASR = frozenset({"cohere-transcribe", "qwen3-asr-1.7b"})


class ShowProfileError(ValueError):
    """A ``show`` block that cannot be used; the message says which key and what is allowed."""


@dataclass(frozen=True)
class OpEdPolicy:
    """Where the opening and ending are: explicit intervals (seconds on the media timeline), chapters, cue markers."""

    enabled: bool = False
    intervals: tuple[tuple[float, float], ...] = ()
    chapters: bool = True
    markers: bool = True


@dataclass(frozen=True)
class ShowProfile:
    """The validated ``show`` block of a merged config (see the module doc)."""

    name: str | None = None
    subtitles_first: bool = False
    source_lang: str = "en"
    cast_scope: str = "season"
    merge_identities: bool = True
    preserve_non_speech: bool = True
    skip_op_ed: OpEdPolicy = OpEdPolicy()
    cast_kind: str = "survivor"
    card_kind: str = "single"
    core_roles: tuple[str, ...] = DEFAULT_CORE_ROLES

    @classmethod
    def from_config(cls, config: dict[str, Any], name: str | None = None) -> ShowProfile:
        """Read and check ``config["show"]`` (never changes the config). Raises ``ShowProfileError``."""
        block = config.get("show")
        if block is None:
            block = {}
        if not isinstance(block, dict):
            raise ShowProfileError(f"show: expected an object, got {type(block).__name__}")
        unknown = sorted(set(block) - KEYS)
        if unknown:
            raise ShowProfileError(f"show: unknown keys {unknown}; allowed: {sorted(KEYS)}")
        bank = config.get("voice_bank") or {}
        merge = _flag(block, "merge_identities", bool(bank.get("merge_identities", True)))
        if "merge_identities" in block and "merge_identities" in bank and bool(bank["merge_identities"]) != merge:
            raise ShowProfileError("show.merge_identities and voice_bank.merge_identities disagree; set one of them")
        lang = str(block.get("source_lang", "en")).strip().lower()
        if not _LANG.match(lang):
            raise ShowProfileError(f"show.source_lang: {lang!r} is not a language code like 'en' or 'ja'")
        roles = block.get("core_roles")
        if roles is None:
            core = DEFAULT_CORE_ROLES
        elif isinstance(roles, list) and roles and all(isinstance(r, str) and r.strip() for r in roles):
            core = tuple(dict.fromkeys(r.strip().lower() for r in roles))
        else:
            raise ShowProfileError("show.core_roles: expected a non-empty list of role words")
        return cls(
            name=name,
            subtitles_first=_flag(block, "subtitles_first", False),
            source_lang=lang,
            cast_scope=_choice(block, "cast_scope", CAST_SCOPES),
            merge_identities=merge,
            preserve_non_speech=_flag(block, "preserve_non_speech", True),
            skip_op_ed=_op_ed(block.get("skip_op_ed", False)),
            cast_kind=_choice(block, "cast_kind", CAST_KINDS),
            card_kind=_choice(block, "card_kind", CARD_KINDS),
            core_roles=core,
        )

    @property
    def english(self) -> bool:
        return self.source_lang == "en"

    def transcribe_key(self) -> str:
        """Part of the transcript's stamp (``Episode.subtitle_key``): empty for the defaults, so old stamps stay valid.
        ``preserve_non_speech`` changes the transcript only through ``subtitles_first`` (sound descriptions marked,
        inline cues taken out), so it counts there: turning it off makes a stripped transcript again."""
        values: dict[str, Any] = {"subtitles_first": self.subtitles_first, "source_lang": self.source_lang}
        defaults: dict[str, Any] = {"subtitles_first": False, "source_lang": "en"}
        if self.subtitles_first:
            values["preserve_non_speech"], defaults["preserve_non_speech"] = self.preserve_non_speech, True
        return _digest("tr", values, defaults)

    def dub_key(self) -> str:
        """Part of the dubbing script's stamp: empty for the defaults."""
        op_ed = self.skip_op_ed
        return _digest("dub", {"preserve_non_speech": self.preserve_non_speech, "skip_op_ed": [
            op_ed.enabled, [list(i) for i in op_ed.intervals], op_ed.chapters, op_ed.markers]},
            {"preserve_non_speech": True, "skip_op_ed": [False, [], True, True]})


def _flag(block: dict[str, Any], key: str, default: bool) -> bool:
    value = block.get(key, default)
    if not isinstance(value, bool):
        raise ShowProfileError(f"show.{key}: expected true or false, got {value!r}")
    return value


def _choice(block: dict[str, Any], key: str, allowed: tuple[str, ...]) -> str:
    value = block.get(key, allowed[0])
    if value not in allowed:
        raise ShowProfileError(f"show.{key}: {value!r} is not one of {list(allowed)}")
    return str(value)


def _op_ed(value: Any) -> OpEdPolicy:
    if isinstance(value, bool):
        return OpEdPolicy(enabled=value)
    if not isinstance(value, dict):
        raise ShowProfileError(f"show.skip_op_ed: expected true, false or an object, got {value!r}")
    unknown = sorted(set(value) - OP_ED_KEYS)
    if unknown:
        raise ShowProfileError(f"show.skip_op_ed: unknown keys {unknown}; allowed: {sorted(OP_ED_KEYS)}")
    intervals: list[tuple[float, float]] = []
    for item in value.get("intervals") or []:
        try:
            start, end = (float(x) for x in item)
        except (TypeError, ValueError):
            raise ShowProfileError(f"show.skip_op_ed.intervals: {item!r} is not [start, end] in seconds") from None
        if not 0 <= start < end:
            raise ShowProfileError(f"show.skip_op_ed.intervals: {item!r} needs 0 <= start < end")
        intervals.append((start, end))
    return OpEdPolicy(enabled=_flag(value, "enabled", True), intervals=tuple(sorted(intervals)),
                      chapters=_flag(value, "chapters", True), markers=_flag(value, "markers", True))


def _digest(prefix: str, values: dict[str, Any], defaults: dict[str, Any]) -> str:
    if values == defaults:
        return ""
    payload = json.dumps(values, sort_keys=True, ensure_ascii=False)
    return f":{prefix}=" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


def profile_of(config: dict[str, Any], name: str | None = None) -> ShowProfile:
    """``ShowProfile.from_config`` as a run error: a broken profile stops the run with the key that is wrong."""
    try:
        return ShowProfile.from_config(config, name)
    except ShowProfileError as error:
        raise SystemExit(f"Show profile {name or '(base)'}: {error}") from None


def language_problems(config: dict[str, Any], mode: str | None = None) -> list[str]:
    """Settings that cannot handle a non-English ``show.source_lang``; empty when everything fits (or the source is
    English). Checked before the run starts: a wrong pairing would silently transcribe Japanese as English."""
    profile = ShowProfile.from_config(config)
    if profile.english:
        return []
    name = mode or str(config.get("mode") or "")
    spec = (config.get("modes") or {}).get(name) or {}
    problems: list[str] = []
    asr = str(spec.get("asr") or "")
    if asr in ENGLISH_ONLY_ASR:
        problems.append(f"modes.{name}.asr = {asr!r} only transcribes English here; use 'whisper-large-v3'")
    if spec.get("fuse"):  # the fusion prompt and the CTC aligner that times its text are English-only
        problems.append(f"modes.{name}.fuse = {spec.get('fuse')!r}: fusion and its English CTC aligner are "
                        "English-only; set \"fuse\": []")
    if not problems:
        return []
    return [f"show.source_lang = {profile.source_lang!r}: " + p for p in problems]


def season_stem(media: Path, show: str | None) -> str:
    """Stem of a season's files (``<stem>.glossary.json``, ``.voices.json``, ``.cast.json``): the video's folder name;
    a show profile prefixes its key when the folder does not name the show ("Season 1" of two shows stays apart)."""
    from stt.subtitles import path_words

    folder = media.parent.name
    if not show or path_words(show) in path_words(folder):
        return folder
    return f"{slug(show)}.{folder}"


def episode_name(media: Path, show: str | None) -> str:
    """Name of an episode's output folder: the video's stem; a show profile prefixes its key when the stem itself does
    not name the show (so ``/v/anime/S01E01.mkv`` and ``/v/other show/S01E01.mkv`` never collide in ``out_root``)."""
    from stt.subtitles import path_words

    if not show or path_words(show) in path_words(media.stem):
        return media.stem
    return f"{slug(show)}.{media.stem}"


def slug(show: str) -> str:
    """File-name form of a show key: "amazing race" -> "amazing_race"."""
    return re.sub(r"[^\w]+", "_", show.strip().lower()).strip("_") or "show"


def episode_folder(out_root: Path, media: Path, config: dict[str, Any], forced: str | None = None) -> Path:
    """``out_root / episode_name``: the output folder ``stt.run`` uses for a video under this config (the UI too)."""
    from stt.config import show_of

    try:
        show = show_of(config, media, forced)
    except SystemExit:  # an unknown forced show: the run would not start, the plain name is the only guess
        show = None
    return out_root / episode_name(media, show)
