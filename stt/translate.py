"""EN -> RU subtitle translation for voice-over with an LLM (speaker-, gender- and timing-aware).

    subs_env/bin/python -m stt.translate output/stt/ep01 [--model ...] [--cps 14 | --tts-profile p.json]

Reads `subs.en.json` + `speakers.json` (after `stt.speakers`), writes `subs.ru.json`
in the project subtitle schema (ready for utils.text_normalizer -> TTS) and `subs.ru.srt`.

Timing: every cue gets a character budget for its time window (cue start until the next cue,
at most `--extend` seconds past its own end). The budget comes either from a flat
characters-per-second rate or from a linear TTS duration profile
(`seconds = intercept + slope * chars`, e.g. the Vosk calibration of the shortening branch).
Lines still over budget after translation get up to `--shorten-rounds` shortening passes.

With `--proofread-model` a last pass reads the Russian lines for real errors (non-words, grammar, meaning,
names); accepted and rejected proposals are written to `subs.ru.proofread.json`.

`--incremental` (set by `stt.run` unless the stage is forced): when the English text and timing are the ones the
existing translation was made from (`input_signature` in `subs.ru.usage.json`), nothing is translated again. A renamed
speaker only updates the speaker fields (no LLM request); a line whose own gender changed is re-checked for its
first-person forms (`try_incremental_update`). An active speaker card that flipped between male and female means the
whole translation again: other people's lines speak about or to that person. Another glossary, model, style card,
duration budget, `--extend` or source language means the whole translation again.

Optional character style cards (the season's file given with `--styles`, `character_styles.json` in the episode
folder, or a `style` object on a card of `speakers.json`: register, ты/вы address, honorifics, notes) are added to
the speaker cards.
"""

from __future__ import annotations

import argparse
import bisect
import contextvars
import hashlib
import json
import logging
import math
import re
import statistics
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stt import progress
from stt.llm import DEFAULT_MODEL, OpenRouterClient
from stt.runner import REPO_ROOT, load_json, save_json
from utils.llm_route import LLMStop

log = logging.getLogger("stt.translate")

MIN_BUDGET = 8  # characters; short interjections always fit

# A calibration.json of the voice-over gives a speed in syllables per second; a Russian syllable is ~2.45 letters,
# and a spoken line has a short fixed start-up, so: seconds = CALIBRATION_INTERCEPT_S + chars / (syl_per_sec * 2.45).
CHARS_PER_SYLLABLE = 2.45
CALIBRATION_INTERCEPT_S = 0.12
CALIBRATION_NAME = "calibration.json"

STYLES_NAME = "character_styles.json"
STYLE_KEYS = ("register", "address", "honorifics", "notes")
STYLE_NOTE = 'Respect speaker "style" cards when present: register, ты/вы address, honorifics.'

# First-person past tense right after "я": "я устал" (male) / "я устала" (female).
_ADVERBS = (r"(?:не|уже|так|просто|тоже|ведь|даже|бы|еще|ещё|всегда|никогда|сразу|правда|реально|точно|сам|сама|"
            r"и|вот|наконец|только|честно|лично)")
_FIRST_PERSON_PAST = re.compile(rf"\bя(?:\s+{_ADVERBS})*\s+([а-яё]{{2,}}?)(лась|лся|ла|л)\b", re.IGNORECASE)

SYSTEM_PROMPT = """You translate English TV subtitles into Russian for a voice-over dub.

Rules:
- Natural, idiomatic spoken Russian; keep the meaning, tone, humor and register of each line.
- Gender agreement is essential. Use the speaker card: a female speaker says "я устала", "я была
  готова"; a male speaker - "я устал", "я был готов". When a line addresses or describes another
  person, infer who it is from context and the speaker cards and agree with THEIR gender
  ("ты сделала" to a woman). Plural "you" to a group -> "вы".
- Gender precedence: a line's "g" (when present) is the gender of ITS speaker for first-person forms;
  the speaker cards give the gender of everyone else the line talks to or about. The glossary is for
  names and terms only: a glossary note never changes a speaker's or a line's gender.
- Names: transliterate consistently (use "label_ru" when it is a name). Keep show-specific terms
  from the glossary.
- Write numbers (ranges too: "три-четыре года"), units and symbols in words as they should be spoken,
  in the right case ("сто десять килограммов", "с восемнадцатью участниками"); write "ё" where it is said.
- Timing: the dub must fit the original timing. Each line has "max" = maximum number of Russian
  characters that fit its time window. Stay within it by rephrasing concisely: drop filler words,
  repetitions and redundant phrases first, never essential meaning. Very short interjections may
  stay short ("Да!", "Что?"). Never cut a set phrase or break grammar to save characters
  ("Добро в Саут-Бич!" is wrong for "Welcome to South Beach"): use another natural short phrase
  ("Это Саут-Бич!"), or go a little over "max" when nothing natural fits. A fragment of a
  sentence split across lines stays a natural fragment of the Russian sentence.
- One output line per input line, same "i". Do not merge or split lines, do not add notes.
- Lines marked "ctx" are already translated context - do not output them.

Answer with JSON only: {"items": [{"i": <index>, "ru": "<Russian text>"}, ...]}"""

SHORTEN_PROMPT = """You shorten Russian voice-over lines so they fit their time windows.

Each line has the English original ("en"), the current Russian translation ("ru"), the speaker
card id ("s") and "max" = maximum number of characters. Rewrite "ru" to at most "max" characters:
keep the meaning, tone and gender agreement of the current translation; remove fillers,
repetitions and secondary details; prefer shorter synonyms and simpler syntax. If the essential
meaning cannot fit, return the shortest natural version you can. Lines marked "ctx" are context.

Answer with JSON only: {"items": [{"i": <index>, "ru": "<shorter Russian text>"}, ...]}"""


GENDER_FIX_PROMPT = """You fix grammatical gender in Russian voice-over lines.
Each line is spoken by a speaker of the given gender ("g"), but some first-person forms
(past tense verbs, short adjectives: "я устал/устала", "я готов/готова") do not agree with it.
Rewrite the line so that every form referring to the speaker agrees with "g". Change nothing else:
same meaning, words, punctuation and length. Forms about other people stay as they are.

Answer with JSON only: {"items": [{"i": <index>, "ru": "<corrected Russian text>"}, ...]}"""


PROOFREAD_PROMPT = """You proofread Russian voice-over lines that were translated from English.
Each line has the English original ("en"), the Russian translation ("ru"), the speaker card id ("s"), the
speaker gender ("g") and "max" = the characters that fit its time window. Lines marked "ctx" are context only.

Report ONLY lines with a real error:
- a word that does not exist in Russian or is misspelt ("познаться" instead of "познакомиться");
- broken grammar or agreement: gender, case, number, tense; first-person forms must agree with "g", and
  references to other characters follow the speaker cards ("gender"), never a contradictory glossary note;
- wrong meaning: a mistranslation, a lost negation, mixed-up people or numbers;
- English left untranslated by mistake (names and terms of the glossary may stay as the glossary writes them);
- a name written differently from the glossary or the speaker cards ("label_ru").
Never rewrite for style, never change a correct line, never make a line longer than needed (keep it within "max"
when you can). Change as little as possible: the corrected line must keep everything that was right.
When a line is fine, leave it out. When nothing is wrong, answer {"items": []}.

Answer with JSON only: {"items": [{"i": <index>, "ru": "<corrected Russian text>", "why": "<the error, a few words>"}]}"""


def gender_mismatches(text: str, gender: str) -> list[str]:
    """First-person past-tense forms after "я" whose ending disagrees with the speaker gender."""
    if gender not in ("male", "female"):
        return []
    wrong = []
    for match in _FIRST_PERSON_PAST.finditer(text):
        feminine = match.group(2).lower() in ("ла", "лась")
        if feminine != (gender == "female"):
            wrong.append(match.group(0))
    return wrong


@dataclass(frozen=True)
class DurationModel:
    """Spoken duration of a Russian line: `intercept + slope * chars` seconds."""

    intercept: float = 0.0
    slope: float = 1.0 / 14.0

    @classmethod
    def from_cps(cls, cps: float) -> DurationModel:
        return cls(0.0, 1.0 / cps)

    @classmethod
    def from_profile(cls, path: Path) -> DurationModel:
        """JSON with `intercept` and `slope` (seconds, seconds per character), or a `calibration.json` of the
        voice-over (`voiceover/calibrate.py`): its speed in syllables per second becomes the line
        `CALIBRATION_INTERCEPT_S + chars / (syl_per_sec * CHARS_PER_SYLLABLE)`. Raises `ValueError` for other files."""
        data = load_json(path)
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a JSON object with intercept/slope or a voice-over calibration")
        if "intercept" in data and "slope" in data:
            intercept, slope = _number(data["intercept"]), _number(data["slope"])
            if intercept is None or slope is None or slope <= 0:
                raise ValueError(f"{path}: intercept must be a finite number and slope a finite number above zero")
            return cls(intercept, slope)
        speed = calibration_syl_per_sec(data)
        if speed is None:
            raise ValueError(f"{path}: neither intercept/slope nor a usable speed (target_syl_per_sec, voices, samples)")
        return cls(CALIBRATION_INTERCEPT_S, 1.0 / (speed * CHARS_PER_SYLLABLE))

    def max_chars(self, window_s: float) -> int:
        return max(MIN_BUDGET, math.floor((window_s - self.intercept) / self.slope))


def _number(value: Any) -> float | None:
    """A finite number (never a bool), else None."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _speed(value: Any) -> float | None:
    """A finite positive number of syllables per second (never a bool), else None."""
    speed = _number(value)
    return speed if speed is not None and speed > 0 else None


def calibration_syl_per_sec(data: Mapping[str, Any]) -> float | None:
    """Speech speed of a voice-over calibration: `target_syl_per_sec`, else the median `syl_per_sec` of its `voices`
    (a list or a map of entries) or `samples`. The file of an episode keeps these under `calibration`."""
    inner = data.get("calibration")
    if isinstance(inner, Mapping):
        data = inner
    if "target_syl_per_sec" in data:
        return _speed(data["target_syl_per_sec"])  # a broken target is an error, never silently replaced
    for key in ("voices", "samples"):
        rows = data.get(key)
        rows = list(rows.values()) if isinstance(rows, Mapping) else rows
        if not isinstance(rows, list):
            continue
        speeds = [s for s in (_speed(row.get("syl_per_sec")) for row in rows if isinstance(row, Mapping))
                  if s is not None]
        if speeds:
            return float(statistics.median(speeds))
    return None


def find_calibration_profile(episode_dir: Path, config: Mapping[str, Any], *,
                             engine: str | None = None) -> Path | None:
    """The TTS duration profile of the translation, by `translate.tts_profile` of the config:

    - not set (the default): None, the flat `cps` rate; a calibration lying around never changes the budgets;
    - a path (relative to the repo): that file, as it is (a broken one fails loudly when it is read);
    - "auto": the first usable `calibration.json` of the episode's voice-over (`voiceover.<engine>/`: the given
      `engine` first, then the config's engines in their order), of `voiceover.calibration` in the config, or of the
      season folder (`paths.season`; without it there is no season folder to look in). A file that is not a valid
      profile is skipped with a warning; None when nothing usable is found.
    """
    explicit = (config.get("translate") or {}).get("tts_profile")
    if explicit is None or (isinstance(explicit, str) and not explicit.strip()):
        return None
    if str(explicit).strip().lower() != "auto":
        path = Path(str(explicit)).expanduser()
        return path if path.is_absolute() else REPO_ROOT / path
    voiceover = config.get("voiceover") or {}
    engines = [e.strip() for e in str(voiceover.get("engine") or "vosk").split(",") if e.strip()]
    if engine:
        engines = [engine, *(e for e in engines if e != engine)]
    candidates = [episode_dir / f"voiceover.{name}" / CALIBRATION_NAME for name in engines]
    if voiceover.get("calibration"):
        named = Path(str(voiceover["calibration"])).expanduser()
        candidates.append(named if named.is_absolute() else REPO_ROOT / named)
    season = (config.get("paths") or {}).get("season")
    if season:
        candidates.append(Path(str(season)).expanduser() / CALIBRATION_NAME)
    for path in candidates:
        if not path.is_file():
            continue
        try:
            DurationModel.from_profile(path)
        except (OSError, ValueError, TypeError) as error:
            log.warning("TTS duration profile %s is skipped: %s", path, error)
            continue
        return path
    return None


def _digest(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def translation_input_signature(records: Sequence[Mapping[str, Any]], speakers: Sequence[Mapping[str, Any]], *,
                                glossary: str = "", styles: Mapping[str, Any] | None = None, model: str = "",
                                duration_model: DurationModel | None = None, extend_s: float | None = None,
                                source_lang: str = "en") -> dict[str, Any]:
    """What a translation was made from. `text_sha1` changes only with the English text or the timing; `gender_sha1`
    only with a speaker's or a line's gender; `context_sha1` with the conditions of the translation: the glossary,
    the style cards of the speakers (by speaker id), the model, the duration budget, `extend_s` and the source
    language. Names and labels are in none of them: a renamed speaker changes nothing."""
    speaker_genders = {str(s["id"]): str(s.get("gender") or "unknown") for s in speakers}
    cue_genders = {str(r["index"]): str(r.get("gender") or "unknown") for r in records}
    by_id = {sid: dict(styles[sid]) for sid in speaker_genders
             if styles and isinstance(styles.get(sid), Mapping) and styles[sid]}
    budget = None if duration_model is None else [duration_model.intercept, duration_model.slope]
    return {
        "text_sha1": _digest([[r["index"], r["start"], r["end"], r.get("text") or []] for r in records]),
        "speaker_genders": speaker_genders,
        "cue_genders": cue_genders,
        "gender_sha1": _digest([speaker_genders, cue_genders]),
        "context_sha1": _digest({"glossary": glossary, "styles": by_id, "model": model, "duration_model": budget,
                                 "extend_s": None if extend_s is None else float(extend_s),
                                 "source_lang": source_lang}),
    }


def _style(value: Any) -> dict[str, str]:
    """The known, non-empty text fields of a style card (a value that is not text is not a style)."""
    if not isinstance(value, Mapping):
        return {}
    return {key: value[key].strip() for key in STYLE_KEYS if isinstance(value.get(key), str) and value[key].strip()}


def _style_file(path: Path) -> dict[str, dict[str, str]]:
    """Style cards of a file by lower-case key; `ValueError` when it is not a JSON object."""
    data = load_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected an object of style cards by speaker id or name")
    cards: dict[str, dict[str, str]] = {}
    for key, value in data.items():
        style = _style(value)
        if style:
            low = str(key).strip().lower()
            cards[low] = {**cards.get(low, {}), **style}
    return cards


def load_character_styles(folder: Path, speakers: Sequence[Mapping[str, Any]],
                          extra_path: Path | None = None) -> dict[str, dict[str, str]]:
    """Style cards of the speakers, by speaker id and by name. Layers, later ones win field by field:

    1. the season's file `extra_path` (`--styles`): matched by `name` / `label_ru` only (any case); a speaker id like
       `S01` belongs to one episode and is ignored there. A missing file is a `FileNotFoundError`, a broken one a
       `ValueError`;
    2. the episode's `character_styles.json` in `folder`: by `label_ru`, `name`, then the speaker id; a broken file is
       skipped with a warning;
    3. the `style` object of the speaker's card of `speakers.json`.

    A file maps a key to {"register": "formal|casual|slang", "address": "вы|ты", "honorifics": "keep|drop|-сан",
    "notes": "..."}. Empty when nobody has a style."""
    season: dict[str, dict[str, str]] = {}
    if extra_path is not None:
        if not extra_path.is_file():
            raise FileNotFoundError(f"Character style cards not found: {extra_path}")
        season = _style_file(extra_path)
    episode: dict[str, dict[str, str]] = {}
    own = folder / STYLES_NAME
    if own.is_file():
        try:
            episode = _style_file(own)
        except (OSError, ValueError) as error:
            log.warning("Character style cards %s are skipped: %s", own, error)

    def low(value: Any) -> str:
        return str(value or "").strip().lower()

    styles: dict[str, dict[str, str]] = {}
    for speaker in speakers:
        merged: dict[str, str] = {}
        for key in (speaker.get("label_ru"), speaker.get("name")):
            merged.update(season.get(low(key), {}))
        for key in (speaker.get("label_ru"), speaker.get("name"), speaker.get("id")):  # the id is the most exact
            merged.update(episode.get(low(key), {}))
        merged.update(_style(speaker.get("style")))
        if merged:
            styles[str(speaker["id"])] = merged
            if speaker.get("name"):
                styles.setdefault(str(speaker["name"]), merged)
    return styles


def cue_windows(records: list[dict[str, Any]], extend_s: float) -> list[float]:
    """Seconds available for each cue: until the next cue starts, at most `extend_s` past its end. A ``non_speech``
    cue ("[CRASHING]") is never said, so it does not cut the line before it short; every cue still gets its window."""
    starts = sorted(r["start"] for r in records if not r.get("non_speech"))
    windows = []
    for r in records:
        pos = bisect.bisect_right(starts, r["start"])
        limit = r["end"] + extend_s * 1000
        if pos < len(starts):  # never cut the cue itself, only the extension
            limit = min(limit, max(starts[pos], r["end"]))
        windows.append((limit - r["start"]) / 1000)
    return windows


def speaker_cards(speakers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id": s["id"],
            "name": s.get("name"),
            "label_ru": s.get("label_ru"),
            "role": s.get("role"),
            "gender": s.get("gender", "unknown"),
        }
        for s in speakers
        if s.get("cues")
    ]


def build_prompt(cards: list[dict[str, Any]], glossary: str, lines: list[dict[str, Any]],
                 styles: Mapping[str, Mapping[str, str]] | None = None) -> str:
    """The request text: speaker cards, glossary, lines. With `styles`, the cards of the speakers of these lines get
    their "style" and one line asks to respect it; without a style for any of them the text is exactly as before."""
    present = {x.get("s") for x in lines}
    styled = {c["id"]: styles[str(c["id"])] for c in cards
              if styles and c["id"] in present and styles.get(str(c["id"]))}
    parts: list[str] = []
    if styled:
        cards = [{**c, "style": dict(styled[c["id"]])} if c["id"] in styled else c for c in cards]
        parts.append(STYLE_NOTE)
    parts += ["Speaker cards:", json.dumps(cards, ensure_ascii=False)]
    if glossary:
        parts += ["Glossary:", glossary]
    parts += ["Lines:", "\n".join(json.dumps(x, ensure_ascii=False) for x in lines)]
    return "\n".join(parts)


_prompt = build_prompt  # the name used before the style cards


def _ask(client: OpenRouterClient, system: str, prompt: str, wanted: set[int]) -> dict[int, str]:
    answer = client.chat_json(system, prompt)
    items = answer.get("items", []) if isinstance(answer, dict) else answer
    return {
        item["i"]: str(item["ru"]).strip()
        for item in items
        if isinstance(item, dict) and item.get("i") in wanted and str(item.get("ru", "")).strip()
    }


LANGUAGE_NAMES = {"en": "English", "ja": "Japanese", "ko": "Korean", "zh": "Chinese", "es": "Spanish", "fr": "French",
                  "de": "German", "it": "Italian", "pt": "Portuguese"}


def for_source(prompt: str, source_lang: str = "en") -> str:
    """A prompt for originals in ``source_lang`` (``show.source_lang``): "English" becomes that language and a note
    says the "en" field holds the original (the payload keeps its field names). English returns the prompt as it is."""
    if source_lang == "en":
        return prompt
    language = LANGUAGE_NAMES.get(source_lang, source_lang)
    return (prompt.replace("English", language)
            + f'\n\nThe field "en" holds the {language} original (the field keeps its name); translate from {language}.')


def _cue_gender(record: Mapping[str, Any]) -> dict[str, str]:
    """``{"g": gender}`` of a line whose own gender is known (male/female), else nothing. Sent with every such line,
    not only when it differs from its speaker card: the line's gender is what its first-person forms follow, and the
    payload stays the same whatever card the speaker has."""
    gender = record.get("gender")
    return {"g": gender} if gender in ("male", "female") else {}


def translate_records(
    records: list[dict[str, Any]],
    speakers: list[dict[str, Any]],
    client: OpenRouterClient,
    *,
    budgets: dict[int, int],
    batch_size: int,
    context_size: int,
    glossary: str = "",
    on_lines: Callable[[int], None] | None = None,
    source_lang: str = "en",
    styles: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[int, str]:
    """Translate in batches with preceding translated lines as context; retries missing lines.

    ``on_lines`` is called with the number of lines each finished batch added (progress reporting);
    ``styles`` are the character style cards (``load_character_styles``)."""
    cards = speaker_cards(speakers)
    translated: dict[int, str] = {}
    done: list[dict[str, Any]] = []
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        pending = batch
        for _attempt in range(3):
            lines = [{"ctx": True, "s": c["speaker"], "en": " ".join(c["text"]), "ru": c["ru"]}
                     for c in done[-context_size:]]
            lines += [
                {"i": r["index"], "s": r.get("speaker"), **_cue_gender(r), "en": " ".join(r["text"]),
                 "max": budgets[r["index"]]}
                for r in pending
            ]
            translated.update(_ask(client, for_source(SYSTEM_PROMPT, source_lang),
                                   build_prompt(cards, glossary, lines, styles), {r["index"] for r in pending}))
            pending = [r for r in pending if r["index"] not in translated]
            if not pending:
                break
            log.warning("Batch at %d: %d lines missing, retrying", i, len(pending))
        if pending:
            raise RuntimeError(f"Lines not translated: {[r['index'] for r in pending]}")
        done.extend({**r, "ru": translated[r["index"]]} for r in batch)
        if on_lines is not None:
            on_lines(len(batch))
        log.info("Translated %d/%d lines of a part (cost so far $%.4f)", len(translated), len(records),
                 client.usage.cost)
    return translated


def split_parts(records: list[dict[str, Any]], parts: int, min_size: int = 120) -> list[list[dict[str, Any]]]:
    """Split chronological records into up to `parts` contiguous runs at the longest pauses."""
    parts = max(1, min(parts, len(records) // min_size))
    if parts == 1:
        return [records]
    gaps = sorted(
        range(1, len(records)), key=lambda i: records[i]["start"] - records[i - 1]["end"], reverse=True
    )
    target = len(records) / parts
    cuts: list[int] = []
    for i in gaps:  # longest pauses first, keeping parts reasonably balanced
        if all(abs(i - c) >= target * 0.5 for c in cuts) and target * 0.5 <= i <= len(records) - target * 0.5:
            cuts.append(i)
        if len(cuts) == parts - 1:
            break
    bounds = [0, *sorted(cuts), len(records)]
    return [records[a:b] for a, b in zip(bounds, bounds[1:])]


def over_budget(translated: dict[int, str], budgets: dict[int, int], tolerance: float) -> list[int]:
    return [i for i, text in translated.items() if len(text) > budgets[i] * tolerance]


def shorten_pass(
    records: list[dict[str, Any]],
    speakers: list[dict[str, Any]],
    translated: dict[int, str],
    client: OpenRouterClient,
    *,
    budgets: dict[int, int],
    tolerance: float,
    batch_size: int = 40,
    styles: Mapping[str, Mapping[str, str]] | None = None,
) -> int:
    """Ask for shorter versions of over-budget lines; keeps a new version only if it is shorter. ``styles`` are the
    character style cards: a shorter line keeps its ты/вы address and honorifics."""
    cards = speaker_cards(speakers)
    by_index = {r["index"]: (pos, r) for pos, r in enumerate(records)}
    targets = over_budget(translated, budgets, tolerance)
    improved = 0
    for i in range(0, len(targets), batch_size):
        lines: list[dict[str, Any]] = []
        for idx in targets[i : i + batch_size]:
            pos, rec = by_index[idx]
            if pos > 0:  # previous line as context for pronouns and addressees
                prev = records[pos - 1]
                lines.append({"ctx": True, "s": prev.get("speaker"), "ru": translated[prev["index"]]})
            lines.append({"i": idx, "s": rec.get("speaker"), **_cue_gender(rec), "en": " ".join(rec["text"]),
                          "ru": translated[idx], "max": budgets[idx]})
        answers = _ask(client, SHORTEN_PROMPT, build_prompt(cards, "", lines, styles), set(targets[i : i + batch_size]))
        for idx, text in answers.items():
            if len(text) < len(translated[idx]):
                translated[idx] = text
                improved += 1
    return improved


def gender_fix_pass(
    records: list[dict[str, Any]], translated: dict[int, str], client: OpenRouterClient,
    force_indices: Collection[int] | None = None,
) -> tuple[int, int]:
    """Re-ask the LLM for lines whose first-person forms disagree with the speaker gender.

    ``force_indices``: lines asked about even when the pattern finds nothing in them (their gender changed, and
    forms like "я готова" or "устала" are outside the pattern); only those with a known gender are sent.
    Returns (flagged, fixed); a correction is kept only if the mismatch is gone.
    """
    forced = set(force_indices or ())

    def gender(record: dict[str, Any]) -> str:
        return str(record.get("gender") or "unknown")

    flagged = [r for r in records if gender_mismatches(translated[r["index"]], gender(r))
               or (r["index"] in forced and gender(r) in ("male", "female"))]
    if not flagged:
        return 0, 0
    lines = [{"i": r["index"], "g": gender(r), "en": " ".join(r["text"]), "ru": translated[r["index"]],
              "wrong": gender_mismatches(translated[r["index"]], gender(r))} for r in flagged]
    answers = _ask(client, GENDER_FIX_PROMPT, "Lines:\n" + "\n".join(json.dumps(x, ensure_ascii=False) for x in lines),
                   {r["index"] for r in flagged})
    fixed = 0
    by_index = {r["index"]: r for r in flagged}
    for idx, text in answers.items():
        if text != translated[idx] and not gender_mismatches(text, gender(by_index[idx])):
            translated[idx] = text
            fixed += 1
    return len(flagged), fixed


def _check_fix(record: dict[str, Any], before: str, after: str, budget: int, tolerance: float) -> str | None:
    """Why a proposed correction is not taken (None: it is taken)."""
    if after == before:
        return "unchanged"
    if len(after) > max(budget * tolerance, len(before)):  # a line that was over budget may not get longer
        return "over budget"
    if gender_mismatches(after, record.get("gender", "unknown")):
        return "gender mismatch"
    return None


def _proofread_batch(
    records: list[dict[str, Any]], start: int, stop: int, translated: dict[int, str], client: OpenRouterClient,
    cards: list[dict[str, Any]], glossary: str, context: int, source_lang: str = "en",
    styles: Mapping[str, Mapping[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Proposed corrections for `records[start:stop]` (raw answers of the model, not checked yet)."""
    def line(r: dict[str, Any], **extra: Any) -> dict[str, Any]:
        return {"s": r.get("speaker"), "g": r.get("gender", "unknown"), "en": " ".join(r["text"]),
                "ru": translated[r["index"]], **extra}

    lines = [{"ctx": True, **line(r)} for r in records[max(0, start - context) : start]]
    lines += [line(r, i=r["index"]) for r in records[start:stop]]
    lines += [{"ctx": True, **line(r)} for r in records[stop : stop + context]]
    answer = client.chat_json(for_source(PROOFREAD_PROMPT, source_lang), build_prompt(cards, glossary, lines, styles))
    rows = answer.get("items", []) if isinstance(answer, dict) else answer
    wanted = {r["index"] for r in records[start:stop]}
    return [row for row in rows if isinstance(row, dict) and row.get("i") in wanted
            and str(row.get("ru", "")).strip()]


def proofread_pass(
    records: list[dict[str, Any]],
    translated: dict[int, str],
    client: OpenRouterClient,
    *,
    budgets: dict[int, int],
    tolerance: float,
    batch_size: int = 40,
    context: int = 3,
    speakers: list[dict[str, Any]] | None = None,
    glossary: str = "",
    parallel: int = 4,
    source_lang: str = "en",
    styles: Mapping[str, Mapping[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Ask a second reader for real errors of the Russian lines (non-words, grammar, meaning, names).

    Lines go in batches of contiguous cues with a few lines of context; the model answers only the lines it
    would change. A correction is taken (written into `translated`) only if it differs, is not over
    budget x `tolerance` (unless the line already was) and agrees with the speaker gender.
    Returns every proposal as {index, before, after, why, status: "accepted" | "rejected", reason}.
    """
    cards = speaker_cards(speakers or [])
    by_index = {r["index"]: r for r in records}
    before_all = dict(translated)  # the context of every batch is the translation as it was before this pass
    spans = [(i, min(i + batch_size, len(records))) for i in range(0, len(records), batch_size)]

    def run(span: tuple[int, int]) -> list[dict[str, Any]]:
        try:
            return _proofread_batch(records, span[0], span[1], before_all, client, cards, glossary, context,
                                    source_lang, styles)
        except LLMStop:
            raise  # the subscription does not answer (or paying is not allowed): the run stops
        except Exception as error:  # noqa: BLE001 - the proofreading is a bonus: the translation stays as it is
            log.warning("Proofreading of lines %d-%d failed (%s): left as translated", span[0] + 1, span[1], error)
            return []

    with ThreadPoolExecutor(max_workers=max(1, min(parallel, len(spans) or 1))) as pool:
        answers = list(pool.map(run, spans))
    report: list[dict[str, Any]] = []
    for row in (row for rows in answers for row in rows):
        idx, before, after = row["i"], before_all[row["i"]], str(row["ru"]).strip()
        reason = _check_fix(by_index[idx], before, after, budgets[idx], tolerance)
        report.append({"index": idx, "before": before, "after": after, "why": str(row.get("why", "")).strip(),
                       "status": "rejected" if reason else "accepted", "reason": reason})
        if reason:
            log.info("Proofread line %d not changed (%s): %s -> %s", idx, reason, before, after)
        else:
            translated[idx] = after
            log.info("Proofread line %d: %s -> %s (%s)", idx, before, after, report[-1]["why"])
    return report


def spoken_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The lines to translate: all but those marked ``non_speech`` (sound descriptions, ``stt.show_events``)."""
    return [r for r in records if not r.get("non_speech")]


def said_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translated rows with a text to show: a ``non_speech`` row (empty text) is left out of ``subs.ru.srt``."""
    return [r for r in rows if " ".join(r.get("text") or []).strip()]


def try_incremental_update(folder: Path, records: list[dict[str, Any]], speakers: list[dict[str, Any]],
                           client_factory: Callable[[], Any], *, suffix: str = "",
                           signature: Mapping[str, Any] | None = None) -> str | None:
    """Bring an existing translation up to date without translating again, when its English text, timing and
    conditions (glossary, styles, model, duration budget, extend, source language: `context_sha1`) are unchanged
    (`input_signature` of `subs.ru<suffix>.usage.json`). `signature` is the one of this run
    (`translation_input_signature` with its conditions; without it the conditions are the function's defaults). Returns

    - "metadata_only": no gender changed (a speaker was renamed, or lines moved to another speaker of the same gender):
      the Russian lines are rebuilt from the fresh English lines with their old text, no LLM request;
    - "gender_fix_only": some lines changed gender (or a speaker card changed to/from "unknown"): the lines whose own
      gender changed are all re-checked (`gender_fix_pass`), the other lines of a changed speaker only when a
      first-person form looks wrong;
    - None: there is no translation of this very text under these conditions, or an active speaker card flipped between
      male and female (mapped by where the majority of that speaker's lines went, so speaker-ID renumbering alone does
      not trigger it while a real male<->female recast does, even across renumbering, because other people's lines
      speak to or about that person); the whole translation has to run.

    A line is always built from the fresh English line: only the translation itself (`text`, `budget_chars`,
    `window_ms`) comes from the old file, so no stale field of the old line survives.
    """
    name = f"subs.ru{suffix}"
    ru_path, usage_path = folder / f"{name}.json", folder / f"{name}.usage.json"
    if not ru_path.is_file() or not usage_path.is_file():
        return None
    try:
        existing, usage = load_json(ru_path), load_json(usage_path)
    except (OSError, ValueError):
        return None
    old = usage.get("input_signature") if isinstance(usage, dict) else None
    new = dict(signature) if signature is not None else translation_input_signature(records, speakers)
    if not isinstance(old, dict) or not old.get("text_sha1") or old["text_sha1"] != new["text_sha1"]:
        return None
    if old.get("context_sha1") != new.get("context_sha1"):
        return None  # another glossary, style, model, budget, extend or language: translate again
    if not isinstance(existing, list) or len(existing) != len(records):
        return None
    for e, r in zip(existing, records):
        text = e.get("text") if isinstance(e, dict) else None
        if not isinstance(e, dict) or e.get("index") != r["index"] or not isinstance(text, list) or not text \
                or not all(isinstance(part, str) for part in text):
            return None
        if not r.get("non_speech") and not " ".join(text).strip():
            return None  # a spoken line without a translation (a sound description before): translate again

    translated: dict[int, str] = {r["index"]: " ".join(e["text"]) for e, r in zip(existing, records)}
    mode, details = "metadata_only", {}
    if old.get("gender_sha1") != new["gender_sha1"]:
        mode = "gender_fix_only"
        old_cues, old_speakers = old.get("cue_genders"), old.get("speaker_genders")
        if not isinstance(old_cues, dict) or not isinstance(old_speakers, dict):
            return None
        new_cues, new_speakers = new["cue_genders"], new["speaker_genders"]
        # Map each active old speaker (with known male/female card gender) to the new speaker holding >50% of its
        # spoken cues: pure ID renumbering keeps the same gender, unknown->known ("Who is this?") stays incremental,
        # 0-cue cards are ignored, and a real male<->female recast triggers full translation even across renumbering.
        flows: dict[str, Counter[str]] = {}
        for e, r in zip(existing, records):
            if r.get("non_speech"):
                continue
            old_sid, new_sid = e.get("speaker"), r.get("speaker")
            if isinstance(old_sid, str) and isinstance(new_sid, str) \
                    and old_speakers.get(old_sid) in ("male", "female"):
                flows.setdefault(old_sid, Counter())[new_sid] += 1
        recast: list[str] = []
        for old_sid, counts in sorted(flows.items()):
            new_sid, top_n = counts.most_common(1)[0]
            if top_n * 2 <= sum(counts.values()):
                continue
            old_g, new_g = old_speakers[old_sid], new_speakers.get(new_sid)
            if new_g in ("male", "female") and new_g != old_g:
                tag = old_sid if old_sid == new_sid else f"{old_sid}->{new_sid}"
                recast.append(f"{tag} {old_g}->{new_g}")
        if recast:
            log.info("Speaker card gender flipped (%s): the whole translation runs again for references to them",
                     ", ".join(recast))
            return None
        moved = {key for key in set(old_speakers) | set(new_speakers) if old_speakers.get(key) != new_speakers.get(key)}
        own = {r["index"] for r in records if old_cues.get(str(r["index"])) != new_cues[str(r["index"])]}
        changed = [r for e, r in zip(existing, records) if not r.get("non_speech")
                   and (r["index"] in own or str(r.get("speaker")) in moved or str(e.get("speaker")) in moved)]
        # the pattern misses "я готова", "устала", "я тебе сказал": a line whose own gender changed is always asked
        force = {r["index"] for r in changed if r["index"] in own and r.get("gender") in ("male", "female")}
        flagged = fixed = 0
        cost: dict[str, Any] = {}
        if force or any(gender_mismatches(translated[r["index"]], str(r.get("gender") or "unknown")) for r in changed):
            client = client_factory()
            flagged, fixed = gender_fix_pass(changed, translated, client, force_indices=force)
            cost = client.usage.to_dict()
        details = {"changed": [r["index"] for r in changed], "gender_flagged": flagged, "gender_fixed": fixed,
                   "usage": cost}
        log.info("Gender changed for %d lines: %d checked for first-person forms of the wrong gender, %d fixed",
                 len(changed), flagged, fixed)

    non_speech_changed = any(bool(r.get("non_speech")) != bool(e.get("non_speech"))
                             for e, r in zip(existing, records))
    fresh_windows: list[float] | None = None
    fresh_duration: DurationModel | None = None
    if non_speech_changed:
        extend_s = _number(usage.get("extend_s")) if isinstance(usage, dict) else None
        fresh_windows = cue_windows(records, extend_s=0.6 if extend_s is None else extend_s)
        dm = usage.get("duration_model") if isinstance(usage, dict) else None
        if isinstance(dm, dict):
            intercept, slope = _number(dm.get("intercept")), _number(dm.get("slope"))
            if intercept is not None and slope is not None and slope > 0:
                fresh_duration = DurationModel(intercept, slope)
    out_records: list[dict[str, Any]] = []
    for pos, (e, r) in enumerate(zip(existing, records)):  # fresh English line + reused Russian text
        row = {**r, "text": ["" if r.get("non_speech") else translated[r["index"]]], "text_en": r["text"]}
        if fresh_windows is not None:
            row["window_ms"] = round(fresh_windows[pos] * 1000)
            if fresh_duration is not None:
                row["budget_chars"] = fresh_duration.max_chars(fresh_windows[pos])
            elif "budget_chars" in e:
                row["budget_chars"] = e["budget_chars"]
        else:
            for key in ("budget_chars", "window_ms"):
                if key in e:
                    row[key] = e[key]
        out_records.append(row)
    save_json(ru_path, out_records)

    from stt.transcribe import write_srt

    write_srt(folder / f"{name}.srt", said_rows(out_records), with_speaker=False)
    save_json(usage_path, {**usage, "input_signature": new, "incremental": {"mode": mode, **details}})
    return mode


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Translate speaker-attributed subtitles EN -> RU for voice-over")
    parser.add_argument("folder", help="Output folder of stt.transcribe (+ stt.speakers)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter model id")
    parser.add_argument("--cps", type=float, default=14.0, help="Russian characters per second (flat rate)")
    parser.add_argument("--tts-profile", default=None,
                        help="TTS duration profile: JSON {intercept, slope} or a voice-over calibration.json; "
                             "overrides --cps")
    parser.add_argument("--extend", type=float, default=0.6,
                        help="Seconds a line may run past its cue end into a following pause")
    parser.add_argument("--shorten-rounds", type=int, default=2, help="Shortening passes for over-budget lines")
    parser.add_argument("--tolerance", type=float, default=1.15, help="Over-budget threshold (x budget)")
    parser.add_argument("--batch-size", type=int, default=60)
    parser.add_argument("--proofread-model", default=None,
                        help="LLM id (with its route) that proofreads the Russian lines for errors; default: no pass")
    parser.add_argument("--proofread-batch", type=int, default=40, help="Lines per proofreading request")
    parser.add_argument("--parallel", type=int, default=4,
                        help="Translate this many contiguous parts of the episode concurrently (split at pauses)")
    parser.add_argument("--context", type=int, default=12, help="Previously translated lines sent as context")
    parser.add_argument("--glossary", default=None, help="Text file with show-specific terms/names")
    parser.add_argument("--source-lang", default="en",
                        help="Language of the original lines (ISO 639-1, show.source_lang); their field stays \"en\"")
    parser.add_argument("--suffix", default="", help="Output name suffix, e.g. a model tag for comparisons")
    parser.add_argument("--incremental", action="store_true",
                        help="Keep the existing translation when the English text and timing did not change: a renamed "
                             "speaker costs no LLM request, a changed gender re-checks only its lines")
    parser.add_argument("--styles", default=None,
                        help="Season file of character style cards, matched by character name (the episode's own "
                             "character_styles.json and the speakers.json cards are read too and win over it)")
    parser.add_argument(
        "--reasoning",
        default="medium",
        choices=["default", "off", "minimal", "low", "medium", "high"],
        help="Reasoning effort; 'off' disables it (some providers ignore effort and think until the token limit)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)

    folder = Path(args.folder)
    records, speakers = load_json(folder / "subs.en.json"), load_json(folder / "speakers.json")
    reasoning = None if args.reasoning == "default" else args.reasoning
    glossary = Path(args.glossary).read_text(encoding="utf-8") if args.glossary else ""
    styles = load_character_styles(folder, speakers, Path(args.styles) if args.styles else None)
    if styles:
        log.info("Character style cards: %d speakers", sum(1 for s in speakers if styles.get(str(s["id"]))))
    if args.tts_profile:
        duration = DurationModel.from_profile(Path(args.tts_profile))
    else:
        duration = DurationModel.from_cps(args.cps)
    signature = translation_input_signature(records, speakers, glossary=glossary, styles=styles, model=args.model,
                                            duration_model=duration, extend_s=args.extend,
                                            source_lang=args.source_lang)
    if args.incremental:
        done = try_incremental_update(folder, records, speakers,
                                      lambda: OpenRouterClient(args.model, reasoning=reasoning), suffix=args.suffix,
                                      signature=signature)
        if done is not None:
            log.info("The English text, timing and translation settings did not change: the translation is kept (%s)",
                     "speaker fields updated, no LLM request" if done == "metadata_only"
                     else "only the lines whose gender changed were checked")
            return
    windows = cue_windows(records, args.extend)
    budgets = {r["index"]: duration.max_chars(w) for r, w in zip(records, windows)}

    client = OpenRouterClient(args.model, reasoning=reasoning)
    t0 = time.perf_counter()
    # sound descriptions ("[DINGS]", "(applause)") are never said: no model sees them, their Russian text stays empty
    work = spoken_records(records)
    translated: dict[int, str] = {r["index"]: "" for r in records if r.get("non_speech")}
    if len(work) < len(records):
        log.info("%d non-speech lines are not translated", len(records) - len(work))
    chunks = split_parts(work, args.parallel) if work else []
    counted, lock = [0], threading.Lock()
    progress.tick(0, len(work), "lines")

    def lines_done(n: int) -> None:
        with lock:
            counted[0] += n
            progress.tick(counted[0], len(work), "lines")

    with ThreadPoolExecutor(max_workers=max(1, len(chunks))) as pool:  # independent runs, each with its own context
        futures = [  # the copied context carries the stage's progress file and answer cache into the thread
            pool.submit(contextvars.copy_context().run, translate_records, part, speakers, client, budgets=budgets,
                        batch_size=args.batch_size, context_size=args.context, glossary=glossary,
                        on_lines=lines_done, source_lang=args.source_lang, styles=styles)
            for part in chunks
        ]
        for future in futures:
            translated.update(future.result())
    over_initial = len(over_budget(translated, budgets, args.tolerance))
    for round_no in range(args.shorten_rounds):
        if not over_budget(translated, budgets, args.tolerance):
            break
        improved = shorten_pass(work, speakers, translated, client, budgets=budgets, tolerance=args.tolerance,
                                styles=styles)
        log.info("Shortening round %d: %d lines shortened, %d still over budget", round_no + 1, improved,
                 len(over_budget(translated, budgets, args.tolerance)))
    over_final = over_budget(translated, budgets, args.tolerance)
    gender_flagged, gender_fixed = gender_fix_pass(work, translated, client)
    if gender_flagged:
        log.info("Gender check: %d lines with first-person forms of the wrong gender, %d fixed",
                 gender_flagged, gender_fixed)

    proofread: list[dict[str, Any]] | None = None
    proofread_client: OpenRouterClient | None = None
    if args.proofread_model:
        proofread_client = OpenRouterClient(args.proofread_model,
                                            reasoning=None if args.reasoning == "default" else args.reasoning)
        proofread = proofread_pass(work, translated, proofread_client, budgets=budgets, tolerance=args.tolerance,
                                   batch_size=args.proofread_batch, speakers=speakers, glossary=glossary,
                                   parallel=args.parallel, source_lang=args.source_lang, styles=styles)
        log.info("Proofreading: %d lines changed, %d proposals rejected, usage %s",
                 sum(p["status"] == "accepted" for p in proofread), sum(p["status"] == "rejected" for p in proofread),
                 proofread_client.usage.to_dict())

    out_records = [
        {**r, "text": [translated[r["index"]]], "text_en": r["text"], "budget_chars": budgets[r["index"]],
         "window_ms": round(w * 1000)}
        for r, w in zip(records, windows)
    ]
    name = f"subs.ru{args.suffix}"
    save_json(folder / f"{name}.json", out_records)
    if proofread is not None:
        save_json(folder / f"{name}.proofread.json", proofread)

    from stt.transcribe import write_srt

    write_srt(folder / f"{name}.srt", said_rows(out_records), with_speaker=False)
    usage = client.usage.to_dict()
    save_json(
        folder / f"{name}.usage.json",
        {
            "model": args.model,
            "reasoning": args.reasoning,
            "duration_model": {"intercept": duration.intercept, "slope": duration.slope},
            "extend_s": args.extend,
            "tolerance": args.tolerance,
            "usage": usage,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "over_budget_initial": over_initial,
            "over_budget": len(over_final),
            "gender_flagged": gender_flagged,
            "gender_fixed": gender_fixed,
            "input_signature": signature,
            **({"proofread": {"model": args.proofread_model,
                              "changed": sum(p["status"] == "accepted" for p in proofread),
                              "rejected": sum(p["status"] == "rejected" for p in proofread),
                              "usage": proofread_client.usage.to_dict()}}
               if proofread is not None and proofread_client is not None else {}),
        },
    )
    log.info("Wrote %s (%d lines; over budget x%.2f: %d after translation, %d after shortening), usage %s",
             folder / f"{name}.json", len(out_records), args.tolerance, over_initial, len(over_final), usage)


if __name__ == "__main__":
    main()
