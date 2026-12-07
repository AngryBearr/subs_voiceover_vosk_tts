"""Milestone 8, Wave 0D: a rich multi-emotion shoot-out and the blind listening pack built from it.

    subs_env/bin/python -m research.exp_m8_w0d_blind
        --selection output/exp_m8_w0/w0d_blind/scenes_selection.json
        --out-dir output/exp_m8_w0/w0d_blind
        [--device cuda] [--seed 42] [--skip-video]
        [--stop-after prepare|indextts|xvoice|fish|espeech|pack] [--dry-run] [--force]

The input is a scene selection (schema ``m8_w0d_scenes/1``): shows, characters (each with a clean calm Russian
reference and a calm English clip) and real scenes of one emotion each (``angry``, ``excited``, ``sad``,
``whisper`` or ``neutral``). Every emotional scene is voiced in four ways ("arms"):

- ``M7_calm``: today's production voice, the calm Russian reference -> ESpeech (``voiceover.f5_worker``).
- ``IndexTTS_vec``: IndexTTS-2.5 says an emotion-matched English sentence from the calm English clip with a strong
  emotion vector (best of 3 seeds inside a pitch guard) -> X-Voice turns it into a Russian reference (best of 4
  seeds) -> ESpeech says the line from that reference.
- ``Fish_bypass_ESpeech``: Fish S2-Pro clones the calm Russian reference saying an emotion-matched Russian sentence
  with an inline emotion tag (2 tags x 2 seeds, the best inside the pitch guard) -> ESpeech says the line from it.
- ``Fish_direct_RU``: S2-Pro says the line itself with the tag (2 takes, the cleanest one is kept).

A neutral scene is a control: ``M7_calm`` against an untagged ``Fish_direct_RU``. The emotional arms get no
``alt_ref`` (no silent fallback to the calm voice): what is heard is what each arm really made.

Every model is loaded once (one worker run per model), every stage keeps its result in ``--out-dir`` and is
skipped when it is there (``--force`` redoes them):

1. ``prepare.json``: every scene's Russian line prepared by the production ``F5Engine`` (stress marks, numbers,
   duration) and its shared 10-14 s scene window.
2. ``calm.json`` + ``indextts.json``: the calm voices measured; IndexTTS-2.5 English references per
   ``(character, emotion)`` x 3 seeds, scored and picked.
3. ``xvoice.json``: X-Voice Russian references from the picked English ones x 4 seeds, scored and picked.
4. ``fish.json``: one S2-Pro run with every reference take and every direct take; the best reference per
   ``(character, emotion)`` and the best direct take per scene.
5. ``espeech.json``: one ESpeech run for the three ESpeech arms; every arm of every scene scored.
6. ``blind_pack/``: the blind listening pack (``ui.blind_listen``): per scene a muted video, the English original
   and one time-aligned Russian scene mix per arm under neutral letters. The arm names live only in ``key.json``.
7. ``report_0d.json`` / ``report_0d.md``: objective metrics per emotion and per show (outside the pack).

``--dry-run`` only checks the inputs and prints the plan: no model is loaded and nothing is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from research import exp_m8_w0b_xvoice as w0b
from research import exp_m8_w0c_fish as w0cf
from research import exp_m8_w0c_indextts as w0ci
from stt.ru_samples import HARD_MAX_CER, HARD_MAX_SPEECH_S, MAX_CER, MIN_SIMILARITY, RATE, finish, score_take
from stt.runner import REPO_ROOT, load_json
from utils.atomic_io import write_text_atomic

log = logging.getLogger("research.exp_m8_w0d_blind")

SCHEMA = "m8_w0d_scenes/1"
DEFAULT_OUT = REPO_ROOT / "output" / "exp_m8_w0" / "w0d_blind"
DEFAULT_SELECTION = DEFAULT_OUT / "scenes_selection.json"
STAGES: tuple[str, ...] = ("prepare", "indextts", "xvoice", "fish", "espeech", "pack")

EMOTIONS: tuple[str, ...] = ("angry", "excited", "sad", "whisper", "neutral")
EMOTIONAL: tuple[str, ...] = ("angry", "excited", "sad", "whisper")
LOUD: frozenset[str] = frozenset({"angry", "excited"})
SOFT: frozenset[str] = frozenset({"sad", "whisper"})
EMOTION_LABELS_RU: dict[str, str] = {"angry": "Злость / резкость", "excited": "Восторг / возбуждение",
                                     "sad": "Грусть", "whisper": "Шёпот / тихо", "neutral": "Спокойно / нейтрально"}

ARMS: tuple[str, ...] = ("M7_calm", "IndexTTS_vec", "Fish_bypass_ESpeech", "Fish_direct_RU")
NEUTRAL_ARMS: tuple[str, ...] = ("M7_calm", "Fish_direct_RU")
ESPEECH_ARMS: tuple[str, ...] = ("M7_calm", "IndexTTS_vec", "Fish_bypass_ESpeech")
ARM_DESCRIPTIONS: dict[str, str] = {
    "M7_calm": "production: calm Russian reference -> ESpeech",
    "IndexTTS_vec": "IndexTTS-2.5 emotion vector (EN) -> X-Voice (RU reference) -> ESpeech",
    "Fish_bypass_ESpeech": "Fish S2-Pro tagged RU reference -> ESpeech",
    "Fish_direct_RU": "Fish S2-Pro says the line itself (inline tag)",
}

# IndexTTS-2.5 emotion vectors, order: happy, angry, sad, afraid, disgusted, melancholic, surprised, calm
EMO_VECTORS: dict[str, list[float]] = {
    "angry": [0.0, 0.85, 0.0, 0.0, 0.15, 0.0, 0.0, 0.0],
    "excited": [0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45, 0.0],
    "sad": [0.0, 0.0, 0.80, 0.0, 0.0, 0.30, 0.0, 0.0],
    "whisper": [0.0, 0.0, 0.15, 0.25, 0.0, 0.15, 0.0, 0.55],
}
EMO_ALPHA = 0.80
NORMALIZE_EMO_VEC = False
EN_SEEDS: tuple[int, ...] = (1001, 1002, 1003)
XV_SEEDS: tuple[int, ...] = (3001, 3002, 3003, 3004)
XV_SETTINGS: dict[str, Any] = dict(w0ci.XV_SETTINGS)  # denoise off, cfg 2.5 / 4.0, loudness norm, post-processing

# the sentences the references say: the mood is in the words too (English for IndexTTS; Russian for X-Voice and
# S2-Pro, no homographs, 25-35 syllables)
EN_SCRIPTS: dict[str, str] = {
    "angry": "Enough! I am done listening to your lies, you answer me right now or we are finished!",
    "excited": "This is unbelievable! We actually did it, I still cannot believe how lucky we are today!",
    "sad": "I am so sorry, we tried so hard, but now there is nothing left that we can fix.",
    "whisper": "Quiet, keep your voice down, they must not hear us, just follow me and stay close.",
}
RU_SCRIPTS: dict[str, str] = {
    "angry": "Хватит! Я больше не собираюсь терпеть это враньё, немедленно отвечай мне прямо сейчас!",
    "excited": "Невероятно! Мы правда победили, я до сих пор не могу поверить в такую удачу!",
    "sad": "Мне очень жаль, мы так старались, но теперь ничего нельзя исправить, и от этого тяжело.",
    "whisper": "Тише, говори шёпотом, нас не должны услышать, просто иди за мной и не шуми.",
}

# Fish S2-Pro: the reference pool (2 tags x 2 seeds) and the direct takes (tag, seed) per emotion
FISH_REF_TAGS: dict[str, tuple[str, str]] = {"angry": ("shouting", "angry"), "excited": ("excited", "surprised"),
                                             "sad": ("sad", "sigh"), "whisper": ("whisper", "low voice")}
FISH_REF_SEEDS: tuple[int, ...] = (1001, 1002)
FISH_DIRECT: dict[str, tuple[tuple[str | None, int], ...]] = {
    "angry": (("angry", 2001), ("shouting", 2002)),
    "excited": (("excited", 2001), ("surprised", 2002)),
    "sad": (("sad", 2001), ("sigh", 2002)),
    "whisper": (("whisper", 2001), ("whisper", 2002)),
    "neutral": ((None, 2001), (None, 2002)),
}
F0_GUARD_ST: dict[str, float] = {"angry": 5.5, "excited": 5.5, "sad": 4.5, "whisper": 4.5}
FISH_REF_MIN_SPEECH_S = 2.2

SCENE_TARGET_S, SCENE_MIN_S, SCENE_MAX_S, SCENE_MIN_PAD_S = 12.0, 10.0, 14.0, 1.0
PACK_RATE = 44_100
ORIG_LUFS = SCENE_LUFS = -16.0
VOICE_LUFS = -18.0
VIDEO_MAX_HEIGHT = 480
PACK_TITLE = "Эмоции в озвучке: слепое сравнение"
PACK_TAGS: tuple[str, ...] = ("Попал в эмоцию", "Ровно / нет эмоции", "Переиграно", "Чужой голос",
                              "Искажение / брак", "Вылез за тайминг")
PACK_DESCRIPTION = ("Сцены из фильма и шоу. В каждой сцене несколько вариантов русской озвучки одной и той же "
                    "реплики, под буквами в случайном порядке. Оцените, какой вариант лучше передаёт эмоцию "
                    "оригинала и при этом звучит чисто и тем же голосом.")
# words that must never reach the listener (case-insensitive): arm, model and pipeline names
LEAK_WORDS: tuple[str, ...] = ("M7_calm", "M7", "IndexTTS", "Index-TTS", "Fish", "S2-Pro", "ESpeech", "X-Voice",
                               "XVoice", "xvoice", "F5", "bypass", "Fish_direct", "calm_ru", "calm_en")

SceneRunner = Callable[..., Any]


# --- selection --------------------------------------------------------------------------------------------------------
class SelectionError(ValueError):
    """The scene selection does not follow ``m8_w0d_scenes/1``."""


CHARACTER_FIELDS = ("id", "show", "name", "calm_ru_wav", "calm_ru_text", "calm_en_wav")
SCENE_FIELDS = ("id", "character_id", "show", "emotion", "start_s", "end_s", "text_en", "text_ru")


def validate_selection(data: Mapping[str, Any]) -> dict[str, Any]:
    """The selection checked and normalized: required fields there, emotions known, ids unique, every scene's
    character and show known (and the same show), ``start_s < end_s``; ``emotion_label_ru`` filled from
    ``EMOTION_LABELS_RU`` when missing. Raises ``SelectionError`` with every problem found."""
    problems: list[str] = []
    schema = data.get("schema")
    if schema is not None and schema != SCHEMA:
        problems.append(f"schema {schema!r} is not {SCHEMA!r}")
    shows = data.get("shows")
    if not isinstance(shows, Mapping) or not shows:
        problems.append("no shows")
        shows = {}
    for key, show in shows.items():
        if not isinstance(show, Mapping) or not show.get("title") or not show.get("episode"):
            problems.append(f"show {key}: needs title and episode")
    characters: dict[str, dict[str, Any]] = {}
    for n, raw in enumerate(data.get("characters") or []):
        missing = [f for f in CHARACTER_FIELDS if raw.get(f) in (None, "")]
        if missing:
            problems.append(f"character #{n}: missing {', '.join(missing)}")
            continue
        if raw["id"] in characters:
            problems.append(f"character {raw['id']}: duplicate id")
        if raw["show"] not in shows:
            problems.append(f"character {raw['id']}: unknown show {raw['show']!r}")
        characters[str(raw["id"])] = dict(raw)
    if not characters:
        problems.append("no characters")
    scenes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for n, raw in enumerate(data.get("scenes") or []):
        missing = [f for f in SCENE_FIELDS if raw.get(f) in (None, "")]
        if missing:
            problems.append(f"scene #{n}: missing {', '.join(missing)}")
            continue
        sid = str(raw["id"])
        if sid in seen:
            problems.append(f"scene {sid}: duplicate id")
        seen.add(sid)
        if raw["emotion"] not in EMOTIONS:
            problems.append(f"scene {sid}: emotion {raw['emotion']!r} is not one of {', '.join(EMOTIONS)}")
        character = characters.get(str(raw["character_id"]))
        if character is None:
            problems.append(f"scene {sid}: unknown character {raw['character_id']!r}")
        elif character["show"] != raw["show"]:
            problems.append(f"scene {sid}: show {raw['show']!r} is not its character's {character['show']!r}")
        if raw["show"] not in shows:
            problems.append(f"scene {sid}: unknown show {raw['show']!r}")
        start, end = w0b.num(raw.get("start_s")), w0b.num(raw.get("end_s"))
        if start is None or end is None or start < 0 or end <= start:
            problems.append(f"scene {sid}: bad time {raw.get('start_s')!r}..{raw.get('end_s')!r}")
        scenes.append({**raw, "id": sid, "character_id": str(raw["character_id"]),
                       "emotion_label_ru": raw.get("emotion_label_ru") or EMOTION_LABELS_RU.get(raw["emotion"], "")})
    if not scenes:
        problems.append("no scenes")
    if problems:
        raise SelectionError("bad scene selection: " + "; ".join(problems))
    return {"schema": SCHEMA, "shows": {k: dict(v) for k, v in shows.items()},
            "characters": list(characters.values()), "scenes": scenes}


def load_selection(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"{path} missing: build the scene selection first")
    return validate_selection(load_json(path))


def selection_digest(selection: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(selection, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def unique_pairs(selection: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The ``(character, emotion)`` pairs that need an emotional reference (neutral scenes need none), in order."""
    return list(dict.fromkeys((s["character_id"], s["emotion"]) for s in selection["scenes"]
                              if s["emotion"] in EMOTIONAL))


def arms_for(emotion: str) -> tuple[str, ...]:
    return NEUTRAL_ARMS if emotion == "neutral" else ARMS


def direction(emotion: str) -> int:
    """+1 when the emotion should raise arousal against the calm voice, -1 when it should lower it, 0 neutral."""
    return 1 if emotion in LOUD else -1 if emotion in SOFT else 0


def line_kind(emotion: str) -> str:
    """The Wave 0C kind of line an emotion is (for the reused pickers)."""
    return "expressive" if emotion in LOUD else "soft" if emotion in SOFT else "neutral"


def f0_guard_ok(shift_st: Any, emotion: str) -> bool:
    """The anti-distortion guard: |pitch shift from the calm voice| within ``F0_GUARD_ST`` of the emotion (5.5 st
    loud, 4.5 st soft). A take without a measured pitch passes only as a whisper (a real whisper has none)."""
    if w0b.num(shift_st) is None:
        return emotion == "whisper"
    return w0cf.f0_guard_ok(shift_st, "soft" if emotion in SOFT else "expressive", F0_GUARD_ST.get(emotion, 5.5))


def plain_ru(text: str) -> str:
    return " ".join(str(text).replace("+", "").split())


# --- stage 1: prepare -------------------------------------------------------------------------------------------------
def scene_window(start_s: float, end_s: float, audio_s: float | None = None) -> tuple[float, float]:
    """The shared ``[start, end]`` of a scene: about ``SCENE_TARGET_S`` centred on the line, 10-14 s, at least
    ``SCENE_MIN_PAD_S`` on both sides of a long line; inside ``[0, audio_s]`` where possible."""
    span = end_s - start_s
    length = max(SCENE_MIN_S, min(SCENE_MAX_S, max(SCENE_TARGET_S, span + 2 * SCENE_MIN_PAD_S)))
    length = max(length, span + 2 * SCENE_MIN_PAD_S)
    first = max(0.0, (start_s + end_s) / 2 - length / 2)
    if audio_s is not None and first + length > audio_s:
        first = max(0.0, audio_s - length)
    last = first + length if audio_s is None else min(audio_s, first + length)
    return round(first, 3), round(last, 3)


def audio_seconds(path: Path) -> float | None:
    import soundfile as sf

    return float(sf.info(str(path)).duration) if path.is_file() else None


def stage_prepare(out_dir: Path, selection: Mapping[str, Any], force: bool = False,
                  prepare: Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]] = w0b.production_lines
                  ) -> dict[str, Any]:
    """Stage 1: ``prepare.json``: per scene the engine text (``tts_text`` with ``+`` marks, ``listen`` words,
    ``f5_duration``) exactly as production makes it, its window and the shared scene window; per show the ESpeech
    job settings (``f5``)."""
    path = out_dir / "prepare.json"
    digest = selection_digest(selection)
    if path.is_file() and not force:
        kept = load_json(path)
        if kept.get("selection_digest") != digest:
            raise SystemExit(f"{path} was made from another selection: rerun with --force")
        log.info("prepare: %s exists, kept", path)
        return kept
    by_char = {c["id"]: c for c in selection["characters"]}
    shows: dict[str, Any] = {}
    scenes: dict[str, Any] = {}
    for key, show in selection["shows"].items():
        mine = [s for s in selection["scenes"] if s["show"] == key]
        if not mine:
            continue
        episode = Path(show["episode"])
        lines = [{"index": n, "text_ru": plain_ru(s["text_ru"])} for n, s in enumerate(mine)]
        fallback = Path(by_char[mine[0]["character_id"]]["calm_ru_wav"])
        prepared, settings = prepare(w0b.Show(key, show["title"], episode), lines, fallback)
        audio_s = audio_seconds(episode / "audio.wav")
        shows[key] = {"title": show["title"], "episode": str(episode), "video": show.get("video"),
                      "audio_s": audio_s, "f5": settings}
        for scene, row in zip(mine, prepared):
            start, end = float(scene["start_s"]), float(scene["end_s"])
            win_start, win_end = scene_window(start, end, audio_s)
            scenes[scene["id"]] = {"tts_text": row["tts_text"], "normalization": row.get("normalization"),
                                   "listen": list(row.get("listen") or []), "f5_duration": row["f5_duration"],
                                   "window_s": round(end - start, 3), "win_start": win_start, "win_end": win_end,
                                   "onset_s": round(start - win_start, 3)}
    w0b.save_json(path, {"selection_digest": digest, "shows": shows, "scenes": scenes})
    return load_json(path)


# --- calm voices ------------------------------------------------------------------------------------------------------
def _rows_with_times(episode: Path) -> dict[int, tuple[float, float]]:
    for name in ("dub.ru.f5.json", "subs.ru.json", "subs.en.json"):
        path = episode / name
        if not path.is_file():
            continue
        rows = {int(r["index"]): (float(r["start"]) / 1000.0, float(r["end"]) / 1000.0)
                for r in load_json(path) if "start" in r and "end" in r and "index" in r}
        if rows:
            return rows
    return {}


def centroid_spans(episode: Path, cues: Sequence[Any]) -> list[tuple[float, float]]:
    """The ``(start, end)`` seconds of a character's calm centroid cues: ``{"start_s", "end_s"}`` entries as they
    are, cue numbers (or ``{"index"}``) looked up in the episode's subtitles."""
    spans: list[tuple[float, float]] = []
    rows: dict[int, tuple[float, float]] | None = None
    for cue in cues or []:
        if isinstance(cue, Mapping) and w0b.num(cue.get("start_s")) is not None and w0b.num(cue.get("end_s")):
            spans.append((float(cue["start_s"]), float(cue["end_s"])))
            continue
        index = cue.get("index") if isinstance(cue, Mapping) else cue
        if isinstance(index, (int, str)) and str(index).lstrip("-").isdigit():
            rows = _rows_with_times(episode) if rows is None else rows
            if int(index) in rows:
                spans.append(rows[int(index)])
    return [(a, b) for a, b in spans if b > a]


def stage_calm(out_dir: Path, selection: Mapping[str, Any], scorer: Any, force: bool = False) -> dict[str, Any]:
    """``calm.json``: per character the calm voice centroid (``resnet293-ft`` over the centroid cues, else the calm
    English clip), the calm English clip's arousal / pitch (the selection's numbers, measured when missing) and the
    calm Russian reference measured (arousal, pitch, voice print: what the guards and continuity compare with)."""
    path = out_dir / "calm.json"
    if path.is_file() and not force:
        return load_json(path)
    out: dict[str, Any] = {}
    for character in selection["characters"]:
        episode = Path(selection["shows"][character["show"]]["episode"])
        prints = []
        for start, end in centroid_spans(episode, character.get("centroid_cues") or []):
            audio, rate = w0b.read_span(episode / "audio.wav", start, end)
            if len(audio) >= rate // 2:
                prints.append(scorer.voice_print(audio, rate))
        en_audio, en_rate = w0b.read_span(Path(character["calm_en_wav"]), 0.0, 1e9)
        en_print = scorer.voice_print(en_audio, en_rate)
        centroid = w0b.unit(np.mean(prints, axis=0)) if prints else en_print
        calm_en = {"arousal": w0b.num(character.get("calm_en_arousal")),
                   "valence": w0b.num(character.get("calm_en_valence")),
                   "f0_median_hz": w0b.num(character.get("calm_en_f0_hz"))}
        if calm_en["arousal"] is None or calm_en["f0_median_hz"] is None:
            info = w0b.describe(en_audio, en_rate, scorer, str(character.get("calm_en_text") or ""))
            calm_en = {k: calm_en[k] if calm_en[k] is not None else info.get(k) for k in calm_en}
        context = {"id": character["id"], "calm_ref": {"wav": character["calm_ru_wav"],
                                                       "text": character["calm_ru_text"]},
                   "speaker_calm_centroid": {"vector": centroid}}
        out[character["id"]] = {"centroid": centroid, "centroid_source": "cues" if prints else "calm_en",
                                "centroid_cues_used": len(prints), "calm_en": calm_en,
                                "calm_ru": w0cf.measure_calm(context, scorer)}
    w0b.save_json(path, out)
    return load_json(path)


def build_characters(selection: Mapping[str, Any], prep: Mapping[str, Any], calm: Mapping[str, Any]
                     ) -> dict[str, dict[str, Any]]:
    """Per character the context the reused Wave 0B / 0C scorers expect (``calm_ref``, ``calm_en``, ``m7``,
    ``speaker_calm_centroid``, ``f5``, ``episode``)."""
    out = {}
    for character in selection["characters"]:
        show = selection["shows"][character["show"]]
        measured = calm[character["id"]]
        out[character["id"]] = {
            **character, "show_title": show["title"], "episode": show["episode"],
            "calm_ref": {"wav": character["calm_ru_wav"], "text": character["calm_ru_text"], "source": "production"},
            "calm_en": {"wav": character["calm_en_wav"], "text": character.get("calm_en_text"),
                        **measured["calm_en"]},
            "m7": measured["calm_ru"], "speaker_calm_centroid": {"vector": measured["centroid"]},
            "f5": (prep["shows"].get(character["show"]) or {}).get("f5") or {}}
    return out


# --- stage 2: IndexTTS-2.5 English references -------------------------------------------------------------------------
def indextts_items(pairs: Sequence[tuple[str, str]], characters: Mapping[str, Mapping[str, Any]], out_dir: Path
                   ) -> list[dict[str, Any]]:
    """Every IndexTTS take: pairs x ``EN_SEEDS``, the calm English clip as the voice, the emotion's vector at
    ``EMO_ALPHA`` without the upstream normalization, the emotion-matched English script."""
    items = []
    for cid, emotion in pairs:
        for seed in EN_SEEDS:
            items.append({"id": f"{cid}__{emotion}__en__s{seed}", "character": cid, "ref_kind": emotion,
                          "emotion": emotion, "spk_audio_prompt": characters[cid]["calm_en_wav"],
                          "text": EN_SCRIPTS[emotion], "lang": "EN", "seed": seed, "mode": "emo_vector",
                          "emo_vector": list(EMO_VECTORS[emotion]), "emo_alpha": EMO_ALPHA,
                          "normalize_emo_vec": NORMALIZE_EMO_VEC, "use_random": False,
                          "out_wav": str(out_dir / "indextts_en" / cid / f"{emotion}__s{seed}.wav")})
    return items


def stage_indextts(out_dir: Path, pairs: Sequence[tuple[str, str]], characters: Mapping[str, Mapping[str, Any]],
                   scorer: Any, force: bool = False,
                   runner: Callable[[list[dict[str, Any]], Path], dict[str, Any]] = w0ci.run_indextts
                   ) -> dict[str, Any]:
    """Stage 2: one IndexTTS run, every take scored (``w0ci.score_en_take``) and the best per pair picked inside
    the emotion's pitch guard (``w0ci.pick_en_take``)."""
    path = out_dir / "indextts.json"
    if path.is_file() and not force:
        log.info("indextts: %s exists, kept", path)
        return load_json(path)
    items = indextts_items(pairs, characters, out_dir)
    todo = [i for i in items if force or not Path(i["out_wav"]).is_file()]
    worker: dict[str, Any] = {"items": []}
    seconds = None
    if todo:
        scorer.close()  # the video memory goes to IndexTTS
        started = time.monotonic()
        worker = runner(todo, out_dir / "indextts_en")
        seconds = round(time.monotonic() - started, 1)
        errors = [r["error"] for r in worker["items"] if r.get("error")]
        if len(errors) == len(todo):
            raise RuntimeError(f"all {len(todo)} IndexTTS takes failed; first error: {errors[0]}")
    results = {r["id"]: r for r in worker.get("items") or []}
    takes = []
    for item in items:
        take = w0ci.score_en_take(item, characters[item["character"]], scorer)
        take["emotion"] = item["emotion"]
        if (results.get(item["id"]) or {}).get("error"):
            take["error"] = results[item["id"]]["error"]
        take["guard_ok"] = not take.get("error") and f0_guard_ok(take.get("f0_shift_vs_calm_st"), item["emotion"])
        takes.append(take)
    picks: dict[str, dict[str, Any]] = {}
    for cid, emotion in pairs:
        mine = [t for t in takes if t["character"] == cid and t["emotion"] == emotion]
        pick = w0ci.pick_en_take(mine, F0_GUARD_ST[emotion])
        if pick is not None and not pick.get("guard_ok"):
            pick = None  # outside the pitch guard: no reference rather than a distorted one
        picks.setdefault(cid, {})[emotion] = pick
        for take in mine:
            take["picked"] = pick is not None and take["id"] == pick["id"]
    report = {"scripts": EN_SCRIPTS, "vectors": EMO_VECTORS, "emo_alpha": EMO_ALPHA,
              "normalize_emo_vec": NORMALIZE_EMO_VEC, "seeds": list(EN_SEEDS), "f0_guard_st": F0_GUARD_ST,
              "worker": {k: worker.get(k) for k in ("load_seconds", "peak_vram_allocated_gb", "peak_vram_reserved_gb")},
              "wall_seconds": seconds, "takes": [{k: v for k, v in t.items() if k != "voice_print"} for t in takes],
              "picks": picks}
    w0b.save_json(path, report)
    return load_json(path)


# --- stage 3: X-Voice Russian references ------------------------------------------------------------------------------
def xvoice_items(pairs: Sequence[tuple[str, str]], indextts: Mapping[str, Any], out_dir: Path) -> list[dict[str, Any]]:
    """Every X-Voice take: each picked English reference x ``XV_SEEDS``, saying the emotion's Russian script (the
    file name carries the English seed, so a changed English pick never reuses a stale take)."""
    items = []
    for cid, emotion in pairs:
        pick = ((indextts.get("picks") or {}).get(cid) or {}).get(emotion)
        if not pick:
            continue
        for seed in XV_SEEDS:
            name = f"{emotion}__en{pick['seed']}__s{seed}"
            items.append({"id": f"{cid}__{name}", "character": cid, "emotion": emotion, "ref_kind": emotion,
                          "condition": emotion, "ref_wav": pick["wav"], "text": RU_SCRIPTS[emotion], "seed": seed,
                          "out_wav": str(out_dir / "xvoice_ru" / cid / f"{name}.wav"), **XV_SETTINGS})
    return items


def score_xvoice_take(item: Mapping[str, Any], character: Mapping[str, Any], en_pick: Mapping[str, Any],
                      scorer: Any) -> dict[str, Any]:
    """One X-Voice take scored as ``stt.ru_samples`` does it (trim, CER, cosine to the calm centroid, defects) plus
    emotion, the cosine to its English reference and the pitch shift from the calm Russian voice (the fields
    ``w0ci.xvoice_floor`` / ``w0ci.pick_xvoice_take`` read)."""
    entry: dict[str, Any] = {k: item[k] for k in ("id", "character", "emotion", "ref_kind", "seed")}
    path = Path(item["out_wav"])
    entry["wav"] = str(path)
    centroid = np.asarray(character["speaker_calm_centroid"]["vector"], dtype=np.float64)
    one = score_take(path, item["text"], scorer.recognizer, scorer.embedder, centroid, w0b.manner_of(en_pick)) \
        if path.is_file() else None
    if one is None:
        return {**entry, "error": "no usable take"}
    speech = one.pop("audio")
    trim = path.with_suffix(".trim.wav")
    w0b.write_wav(trim, speech, RATE)
    info = w0b.describe(speech, RATE, scorer, item["text"])
    voice = scorer.voice_print(speech, RATE)
    return {**entry, "error": None, "trim_wav": str(trim), "cer": one["cer"], "speech_s": one["speech_s"],
            "cos_to_calm": one["similarity"], "cos_to_en_ref": w0b.cosine(voice, en_pick.get("voice_print")),
            "cos_to_m7": w0b.cosine(voice, character["m7"].get("voice_print")), "audio_flags": one["audio_flags"],
            **info,
            "f0_shift_vs_calm_ru_st": w0ci.semitones(info.get("f0_median_hz"), character["m7"].get("f0_median_hz")),
            "delta_arousal_vs_calm_ru": w0ci.diff(info.get("arousal"), character["m7"].get("arousal"))}


def stage_xvoice(out_dir: Path, pairs: Sequence[tuple[str, str]], characters: Mapping[str, Mapping[str, Any]],
                 indextts: Mapping[str, Any], scorer: Any, force: bool = False,
                 runner: Callable[[list[dict[str, Any]], Path], list[dict[str, Any]]] = w0b.run_xvoice
                 ) -> dict[str, Any]:
    """Stage 3: one X-Voice run, every take scored, and per pair the reference ESpeech clones: the takes inside
    the emotion's pitch guard, then ``w0ci.pick_xvoice_take`` (floor, defect-free, the intended direction from the
    calm Russian voice, the arousal nearest to the English pick). Written to ``refs_ru/`` like production samples."""
    path = out_dir / "xvoice.json"
    if path.is_file() and not force:
        log.info("xvoice: %s exists, kept", path)
        return load_json(path)
    items = xvoice_items(pairs, indextts, out_dir)
    todo = [i for i in items if force or not Path(i["out_wav"]).is_file()]
    worker: dict[str, dict[str, Any]] = {}
    seconds = None
    if todo:
        scorer.close()  # the video memory goes to X-Voice
        started = time.monotonic()
        worker = {r["id"]: r for r in runner(todo, out_dir / "xvoice_ru")}
        seconds = round(time.monotonic() - started, 1)
        errors = [r["error"] for r in worker.values() if r.get("error")]
        if len(errors) == len(todo):
            raise RuntimeError(f"all {len(todo)} X-Voice takes failed; first error: {errors[0]}")
    takes = []
    for item in items:
        en_pick = indextts["picks"][item["character"]][item["emotion"]]
        take = score_xvoice_take(item, characters[item["character"]], en_pick, scorer)
        if (worker.get(item["id"]) or {}).get("error"):
            take["error"] = worker[item["id"]]["error"]
        take["guard_ok"] = not take.get("error") and f0_guard_ok(take.get("f0_shift_vs_calm_ru_st"), item["emotion"])
        takes.append(take)
    refs: dict[str, dict[str, Any]] = {}
    for cid, emotion in pairs:
        en_pick = ((indextts.get("picks") or {}).get(cid) or {}).get(emotion)
        mine = [t for t in takes if t["character"] == cid and t["emotion"] == emotion]
        guarded = [t for t in mine if t["guard_ok"] and w0ci.xvoice_floor(t, F0_GUARD_ST[emotion])]
        pick = w0ci.pick_xvoice_take(guarded, w0b.num((en_pick or {}).get("arousal")),
                                     w0b.num(characters[cid]["m7"].get("arousal")), direction(emotion)) \
            if en_pick and guarded else None
        for take in mine:
            take["picked"] = pick is not None and take["id"] == pick["id"]
        if pick is None:
            refs.setdefault(cid, {})[emotion] = None
            continue
        wav = out_dir / "refs_ru" / f"{cid}__{emotion}__xv.wav"
        w0b.write_wav(wav, finish(w0b.read_span(Path(pick["trim_wav"]), 0.0, 1e9)[0]), RATE, subtype="PCM_16")
        write_text_atomic(wav.with_suffix(".txt"), RU_SCRIPTS[emotion] + "\n")
        refs.setdefault(cid, {})[emotion] = {
            "wav": str(wav), "text": RU_SCRIPTS[emotion], "take": pick["id"], "seed": pick["seed"],
            "en_take": en_pick["id"], **{k: pick.get(k) for k in (
                "arousal", "valence", "cer", "cos_to_calm", "cos_to_en_ref", "cos_to_m7", "f0_median_hz",
                "f0_shift_vs_calm_ru_st", "delta_arousal_vs_calm_ru", "audio_flags", "speech_s")}}
    report = {"scripts": RU_SCRIPTS, "settings": XV_SETTINGS, "seeds": list(XV_SEEDS), "wall_seconds": seconds,
              "takes": takes, "ru_refs": refs}
    w0b.save_json(path, report)
    return load_json(path)


# --- stage 4: Fish S2-Pro ---------------------------------------------------------------------------------------------
def fish_items(pairs: Sequence[tuple[str, str]], scenes: Sequence[Mapping[str, Any]],
               characters: Mapping[str, Mapping[str, Any]], out_dir: Path, cfg: w0cf.FishConfig
               ) -> list[dict[str, Any]]:
    """Every S2-Pro take of the run, all cloning the calm Russian reference: the reference takes (``role: "ref"``,
    pairs x 2 tags x ``FISH_REF_SEEDS``, the emotion's Russian script) and the direct takes (``role: "direct"``,
    2 per scene from ``FISH_DIRECT``, the scene's plain line)."""
    items: list[dict[str, Any]] = []
    for cid, emotion in pairs:
        calm = characters[cid]["calm_ref"]
        for tag in FISH_REF_TAGS[emotion]:
            for seed in FISH_REF_SEEDS:
                take = f"{cid}__{emotion}__ref_{tag.replace(' ', '_')}__s{seed}"
                items.append({"character": cid, "ref_wav": calm["wav"], "ref_text": calm["text"], **cfg.sampling(),
                              "id": take, "role": "ref", "emotion": emotion, "ref_kind": emotion, "tag": tag,
                              "seed": seed, "plain_text": RU_SCRIPTS[emotion],
                              "text": w0cf.fish_text(RU_SCRIPTS[emotion], tag),
                              "out_wav": str(out_dir / "fish_out" / "refs" / f"{take}.wav")})
    for scene in scenes:
        cid = scene["character_id"]
        calm = characters[cid]["calm_ref"]
        for tag, seed in FISH_DIRECT[scene["emotion"]]:
            take = f"{scene['id']}__direct_{(tag or 'plain').replace(' ', '_')}__s{seed}"
            items.append({"character": cid, "ref_wav": calm["wav"], "ref_text": calm["text"], **cfg.sampling(),
                          "id": take, "role": "direct", "scene": scene["id"], "emotion": scene["emotion"],
                          "tag": tag, "seed": seed, "plain_text": w0cf.fish_text(scene["text_ru"]),
                          "text": w0cf.fish_text(scene["text_ru"], tag),
                          "out_wav": str(out_dir / "fish_out" / "direct" / f"{take}.wav")})
    return items


def fish_ref_failures(take: Mapping[str, Any], emotion: str) -> list[str]:
    """Why a reference take cannot be a reference (empty: it can): not made or cut off, garbled, under
    ``FISH_REF_MIN_SPEECH_S`` of speech or looping, another voice, or outside the emotion's pitch guard."""
    if take.get("error"):
        return ["error"]
    out = []
    cer, speech = w0b.num(take.get("cer")), w0b.num(take.get("speech_s"))
    if take.get("truncated"):
        out.append("truncated")
    if cer is None or cer > HARD_MAX_CER:
        out.append("cer")
    if speech is None or not FISH_REF_MIN_SPEECH_S <= speech <= HARD_MAX_SPEECH_S:
        out.append("length")
    cos_m7, cos_calm = w0b.num(take.get("cos_to_m7")), w0b.num(take.get("cos_to_calm"))
    if cos_m7 is None or cos_m7 < MIN_SIMILARITY:
        out.append("voice")
    if cos_calm is not None and cos_calm < float(take.get("centroid_floor", w0b.MANNER_MIN_CALM_COS)):
        out.append("voice_centroid")
    if not f0_guard_ok(take.get("f0_shift_vs_calm_st"), emotion):
        out.append("f0_guard")
    if w0b.num(take.get("arousal")) is None:
        out.append("arousal")
    return out


def pick_fish_ref(takes: Sequence[dict[str, Any]], emotion: str) -> dict[str, Any] | None:
    """The reference of a ``(character, emotion)`` among its 4 takes: no ``fish_ref_failures``; then defect-free,
    then cleanly understood (CER up to ``MAX_CER``), then moved the right way from the calm voice; of what is left
    the biggest arousal gain (``angry`` / ``excited``) or drop (``sad`` / ``whisper``) wins, and of takes within
    ``MANNER_TIE`` of it the one nearest to the calm voice."""
    usable = [t for t in takes if not fish_ref_failures(t, emotion)]
    usable = [t for t in usable if not t.get("audio_flags")] or usable
    usable = [t for t in usable if t["cer"] <= MAX_CER] or usable
    sign = direction(emotion)
    usable = [t for t in usable if sign * (w0b.num(t.get("delta_arousal_vs_calm")) or 0.0) > 0] or usable
    if not usable:
        return None
    best = max(sign * t["arousal"] for t in usable)
    return max((t for t in usable if sign * t["arousal"] >= best - w0b.MANNER_TIE),
               key=lambda t: w0b.num(t.get("cos_to_m7")) or -1.0)


def stage_fish(out_dir: Path, pairs: Sequence[tuple[str, str]], selection: Mapping[str, Any],
               prep: Mapping[str, Any], characters: Mapping[str, Mapping[str, Any]], scorer: Any,
               cfg: w0cf.FishConfig, force: bool = False,
               runner: Callable[[list[dict[str, Any]], Path, w0cf.FishConfig], dict[str, Any]] = w0cf.run_fish
               ) -> dict[str, Any]:
    """Stage 4: all S2-Pro takes in one worker run (one model load). The reference takes are scored
    (``w0cf.score_fish_ref``) and one per pair is picked (``pick_fish_ref``) into ``refs_ru/``; the direct takes
    are post-processed with the production trim, scored like an ESpeech line (``w0cf.score_arm_line``) and one per
    scene is picked (``w0cf.pick_direct_take``: clean first, the intended direction, the fewest errors)."""
    path = out_dir / "fish.json"
    if path.is_file() and not force:
        log.info("fish: %s exists, kept", path)
        return load_json(path)
    scenes = selection["scenes"]
    items = fish_items(pairs, scenes, characters, out_dir, cfg)
    todo = [i for i in items if force or not Path(i["out_wav"]).is_file()]
    done: dict[str, dict[str, Any]] = {}
    worker: dict[str, Any] = {}
    results_path = out_dir / "fish_out" / "results.json"
    if results_path.is_file() and not force:  # an interrupted run: keep what the worker said about the old takes
        done = {r["id"]: r for r in load_json(results_path).get("items", [])}
    if todo:
        scorer.close()  # the video memory goes to S2-Pro
        started = time.monotonic()
        result = runner(todo, out_dir / "fish_out", cfg)
        worker = {k: v for k, v in result.items() if k != "items"}
        worker.update(takes=len(todo), seconds=round(time.monotonic() - started, 1))
        done.update({r["id"]: r for r in result["items"]})
        errors = [r["error"] for r in result["items"] if r.get("error")]
        if len(errors) == len(todo):
            raise RuntimeError(f"all {len(todo)} S2-Pro takes failed; first error: {errors[0]}")
    by_scene = {s["id"]: s for s in scenes}
    ref_takes: list[dict[str, Any]] = []
    direct: list[dict[str, Any]] = []
    for item in items:
        result = done.get(item["id"]) or {}
        extra = {"worker_error": result.get("error"), "truncated": bool(result.get("truncated")),
                 "native_rate": result.get("sample_rate"), "elapsed_s": result.get("elapsed_s")}
        character = characters[item["character"]]
        if item["role"] == "ref":
            take = w0cf.score_fish_ref(item, character, scorer, character["m7"])
            take.update(extra, text=item["text"], emotion=item["emotion"])
            if result.get("error"):
                take["error"] = result["error"]
            ref_takes.append(take)
            continue
        scene = by_scene[item["scene"]]
        entry: dict[str, Any] = {**{k: item.get(k) for k in ("id", "character", "scene", "emotion", "tag", "seed",
                                                             "text")}, **extra, "key": item["id"],
                                 "error": result.get("error")}
        raw = Path(item["out_wav"])
        if not entry["error"] and raw.is_file():
            audio, rate = w0b.read_span(raw, 0.0, 1e9)
            resampled = out_dir / "fish_out" / "direct24k" / f"{item['id']}.wav"
            w0b.write_wav(resampled, w0b.resample(audio, rate, RATE), RATE, subtype="PCM_16")
            line = prep["scenes"][scene["id"]]
            final = out_dir / "fish_final" / f"{item['id']}.wav"
            scored = w0cf.score_arm_line(resampled, {"text": line["tts_text"], "listen": line["listen"],
                                                     "window_s": line["window_s"]}, character, scorer, final)
            entry.update({k: v for k, v in scored.items() if k != "voice_print"})
            native = final.with_suffix(".native.wav")
            w0cf.native_listen_copy(raw, character["f5"].get("trim") or {}, native)
            entry["listen_wav"] = str(native)
        elif not entry["error"]:
            entry["error"] = "no take"
        direct.append(entry)
    refs: dict[str, dict[str, Any]] = {}
    for cid, emotion in pairs:
        mine = [t for t in ref_takes if t["character"] == cid and t["emotion"] == emotion]
        for take in mine:
            take["rejected"] = fish_ref_failures(take, emotion)
        pick = pick_fish_ref(mine, emotion)
        for take in mine:
            take["picked"] = pick is not None and take["id"] == pick["id"]
        if pick is None:
            refs.setdefault(cid, {})[emotion] = None
            continue
        wav = out_dir / "refs_ru" / f"{cid}__{emotion}__fish.wav"
        w0b.write_wav(wav, finish(w0b.read_span(Path(pick["trim_wav"]), 0.0, 1e9)[0]), RATE, subtype="PCM_16")
        write_text_atomic(wav.with_suffix(".txt"), RU_SCRIPTS[emotion] + "\n")
        refs.setdefault(cid, {})[emotion] = {
            "wav": str(wav), "text": RU_SCRIPTS[emotion], "take": pick["id"], "tag": pick["tag"],
            **{k: pick.get(k) for k in ("seed", "arousal", "valence", "delta_arousal_vs_calm", "f0_median_hz",
                                        "f0_shift_vs_calm_st", "cer", "cos_to_m7", "cos_to_calm", "speech_s",
                                        "audio_flags")}}
    direct_picks: dict[str, Any] = {}
    for scene in scenes:
        takes = [t for t in direct if t["scene"] == scene["id"]]
        calm_arousal = w0b.num(characters[scene["character_id"]]["m7"].get("arousal"))
        best, clean = w0cf.pick_direct_take(takes, line_kind(scene["emotion"]), calm_arousal, None)
        for take in takes:
            take["picked"] = best is not None and take["id"] == best["id"]
        direct_picks[scene["id"]] = None if best is None else {
            "take": best["id"], "tag": best.get("tag"), "clean": clean,
            "passing": sum(w0cf.direct_take_passes(t) for t in takes), "takes": len(takes)}
    report = {"settings": {**cfg.record(), "ref_tags": FISH_REF_TAGS, "ref_seeds": list(FISH_REF_SEEDS),
                           "direct": {k: [list(x) for x in v] for k, v in FISH_DIRECT.items()},
                           "ref_scripts": RU_SCRIPTS, "f0_guard_st": F0_GUARD_ST,
                           "ref_min_speech_s": FISH_REF_MIN_SPEECH_S},
              "worker": worker, "ref_takes": ref_takes, "refs": refs, "direct": direct, "direct_picks": direct_picks}
    w0b.save_json(path, report)
    return load_json(path)


# --- stage 5: ESpeech and the scores of every arm ---------------------------------------------------------------------
def arm_reference(arm: str, scene: Mapping[str, Any], characters: Mapping[str, Mapping[str, Any]],
                  xvoice: Mapping[str, Any], fish: Mapping[str, Any]) -> dict[str, Any] | None:
    """The reference ESpeech clones for an arm on a scene, or None when that arm has no reference that passed its
    guards (then the arm is honestly missing on the scene: never the calm voice in disguise)."""
    cid, emotion = scene["character_id"], scene["emotion"]
    if arm == "M7_calm":
        return dict(characters[cid]["calm_ref"])
    if emotion not in EMOTIONAL:
        return None
    source = (xvoice.get("ru_refs") if arm == "IndexTTS_vec" else fish.get("refs")) or {}
    pick = (source.get(cid) or {}).get(emotion)
    return None if not pick else {"wav": pick["wav"], "text": pick["text"], "source": pick["take"]}


def f5_jobs(selection: Mapping[str, Any], prep: Mapping[str, Any], characters: Mapping[str, Mapping[str, Any]],
            xvoice: Mapping[str, Any], fish: Mapping[str, Any], out_dir: Path, device: str
            ) -> tuple[list[dict[str, Any]], dict[tuple[str, str], str]]:
    """The ``voiceover.f5_worker`` jobs (scenes of the same show settings together; production attempts and rescue
    ladder, **no** ``alt_ref``), and the ``(scene, arm)`` pairs left out with the reason."""
    jobs: dict[str, dict[str, Any]] = {}
    missing: dict[tuple[str, str], str] = {}
    for scene in selection["scenes"]:
        character = characters[scene["character_id"]]
        line = prep["scenes"][scene["id"]]
        settings = {**character["f5"], "device": device, "audio_check": "retry", "attempts": 3, "rescue": True,
                    "rescue_alt_ref": False}
        job = jobs.setdefault(json.dumps(settings, ensure_ascii=False, sort_keys=True), {**settings, "items": []})
        for arm in ESPEECH_ARMS:
            if arm not in arms_for(scene["emotion"]):
                continue
            ref = arm_reference(arm, scene, characters, xvoice, fish)
            if ref is None:
                missing[(scene["id"], arm)] = "no reference passed the guards"
                continue
            key = f"{scene['id']}__{arm}"
            job["items"].append({"key": key, "arm": arm, "scene": scene["id"], "character": character["id"],
                                 "emotion": scene["emotion"], "text": line["tts_text"],
                                 "duration": line["f5_duration"], "window_s": line["window_s"],
                                 **({"listen": line["listen"]} if line.get("listen") else {}),
                                 "ref_wav": ref["wav"], "ref_text": ref["text"],
                                 "out_wav": str(out_dir / "espeech" / arm / f"{key}.wav")})
    return [job for job in jobs.values() if job["items"]], missing


def stage_espeech(out_dir: Path, selection: Mapping[str, Any], prep: Mapping[str, Any],
                  characters: Mapping[str, Mapping[str, Any]], xvoice: Mapping[str, Any], fish: Mapping[str, Any],
                  scorer: Any, device: str = "cuda", force: bool = False,
                  runner: Callable[[dict[str, Any], Path], list[dict[str, Any]]] = w0b.run_f5) -> dict[str, Any]:
    """Stage 5: the three ESpeech arms in one worker run per settings group, then every arm of every scene
    post-processed (production trim) and scored: ``arousal``, ``valence``, ``delta_vs_m7``, ``retention``,
    ``f0_shift_st``, ``cos_m7``, ``cos_centroid``, ``cer``, ``stress_wrong``, ``defects``, ``overflow_s``."""
    path = out_dir / "espeech.json"
    if path.is_file() and not force:
        log.info("espeech: %s exists, kept", path)
        return load_json(path)
    jobs, missing = f5_jobs(selection, prep, characters, xvoice, fish, out_dir, device)
    results: dict[str, dict[str, Any]] = {}
    items: list[dict[str, Any]] = []
    scorer.close()  # the video memory goes to the F5 worker
    for n, job in enumerate(jobs):
        items += job["items"]
        todo = []
        for item in job["items"]:
            out_wav = Path(item["out_wav"])
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            take, tag = out_wav.with_suffix(".take.json"), out_wav.with_suffix(".ref_id")
            same_ref = tag.is_file() and tag.read_text(encoding="utf-8").strip() == w0cf.ref_identity(item["ref_wav"])
            if not force and take.is_file() and out_wav.is_file() and same_ref:
                results[item["key"]] = load_json(take)  # finished by an interrupted run with the same reference
            else:
                todo.append(item)
        if todo:
            made = {r["key"]: r for r in runner({**job, "items": todo}, out_dir / "espeech" / f"job{n}")}
            results.update(made)
            for item in todo:
                result = made.get(item["key"]) or {}
                if not result.get("error") and Path(item["out_wav"]).is_file():
                    w0b.save_json(Path(item["out_wav"]).with_suffix(".take.json"), result)
                    Path(item["out_wav"]).with_suffix(".ref_id").write_text(w0cf.ref_identity(item["ref_wav"]),
                                                                            encoding="utf-8")
    raw: dict[tuple[str, str], dict[str, Any]] = {}
    for item in items:
        result = results.get(item["key"]) or {"error": "no result from the F5 worker"}
        entry: dict[str, Any] = {k: item.get(k) for k in ("key", "arm", "scene", "character", "emotion", "ref_wav")}
        entry.update(error=result.get("error"), worker_takes=result.get("takes"),
                     attempts_run=result.get("attempts_run"), rescue_step=result.get("rescue_step"))
        if not entry["error"] and Path(item["out_wav"]).is_file():
            final = out_dir / "espeech_final" / item["arm"] / f"{item['key']}.wav"
            entry.update(w0cf.score_arm_line(Path(item["out_wav"]), item, characters[item["character"]], scorer,
                                             final))
            entry["listen_wav"] = entry["wav"]
        elif not entry["error"]:
            entry["error"] = "no take"
        raw[(item["scene"], item["arm"])] = entry
    direct_by_id = {t["id"]: t for t in fish.get("direct") or []}
    scenes_out: dict[str, Any] = {}
    for scene in selection["scenes"]:
        sid, emotion = scene["id"], scene["emotion"]
        pick = (fish.get("direct_picks") or {}).get(sid)
        if pick and direct_by_id.get(pick["take"]):
            take = direct_by_id[pick["take"]]
            raw[(sid, "Fish_direct_RU")] = {**take, "key": f"{sid}__Fish_direct_RU", "arm": "Fish_direct_RU",
                                            "direct_take": take["id"], "no_clean_take": not pick["clean"],
                                            "direct_passing": pick["passing"], "direct_takes": pick["takes"],
                                            "ref_wav": characters[scene["character_id"]]["calm_ref"]["wav"]}
        else:
            missing[(sid, "Fish_direct_RU")] = "S2-Pro made no usable direct take"
        for arm in arms_for(emotion):
            entry = raw.get((sid, arm))
            if entry is not None and not entry.get("error") and entry.get("wav") and Path(entry["wav"]).is_file():
                audio, rate = w0b.read_span(Path(entry["wav"]), 0.0, 1e9)
                entry["voice_print"] = scorer.voice_print(audio, rate)
        m7 = raw.get((sid, "M7_calm")) or {}
        arms: dict[str, Any] = {}
        for arm in arms_for(emotion):
            entry = raw.get((sid, arm))
            if entry is None:
                arms[arm] = {"arm": arm, "missing": missing.get((sid, arm), "not made"), "error": "missing"}
                continue
            ru_delta = w0ci.diff(entry.get("arousal"), m7.get("arousal"))
            arms[arm] = {
                **{k: v for k, v in entry.items() if k != "voice_print"},
                "delta_vs_m7": ru_delta,
                "retention": w0cf.signed_retention(scene.get("arousal_delta"), ru_delta) if emotion != "neutral"
                else None,
                "f0_shift_st": w0ci.semitones(entry.get("f0_median_hz"), m7.get("f0_median_hz")),
                "cos_m7": w0b.cosine(entry.get("voice_print"), m7.get("voice_print")),
                "cos_centroid": entry.get("cos_to_centroid"),
                "defects": list(entry.get("audio_flags") or []),
                "stress": {"checked": entry.get("stress_checked"), "wrong": entry.get("stress_wrong"),
                           "all_wrong": entry.get("stress_all_wrong")},
                "fell_back": bool(entry.get("rescue_step") == "alt_ref")}
        scenes_out[sid] = {"emotion": emotion, "show": scene["show"], "character": scene["character_id"],
                           "en_arousal": scene.get("arousal"), "en_delta": scene.get("arousal_delta"), "arms": arms}
    report = {"arms": list(ARMS), "scenes": scenes_out}
    w0b.save_json(path, report)
    return load_json(path)


def usable_arm(entry: Mapping[str, Any] | None) -> bool:
    return bool(entry) and not entry.get("error") and bool(entry.get("listen_wav") or entry.get("wav")) \
        and Path(str(entry.get("listen_wav") or entry.get("wav"))).is_file()


# --- stage 6: the blind pack ------------------------------------------------------------------------------------------
def mixed_order(scenes: Sequence[Mapping[str, Any]], seed: int) -> list[Mapping[str, Any]]:
    """The scenes in a repeatable random order where consecutive scenes differ in emotion whenever the counts
    allow it: each step takes a scene of the emotion with the most scenes left that is not the previous one."""
    rng = random.Random(seed)
    buckets: dict[str, list[Mapping[str, Any]]] = {}
    for scene in scenes:
        buckets.setdefault(scene["emotion"], []).append(scene)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    order: list[Mapping[str, Any]] = []
    previous: str | None = None
    while any(buckets.values()):
        left = [e for e, b in buckets.items() if b]
        choices = [e for e in left if e != previous] or left
        most = max(len(buckets[e]) for e in choices)
        emotion = rng.choice(sorted(e for e in choices if len(buckets[e]) == most))
        order.append(buckets[emotion].pop())
        previous = emotion
    return order


def cut_video(video: Path, start_s: float, seconds: float, out: Path) -> None:
    """A muted, browser-friendly H.264 clip of ``[start_s, start_s + seconds]`` (at most 480 lines high)."""
    from utils.ffmpeg import ffmpeg_exe

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.tmp{out.suffix}")
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start_s:.3f}", "-t", f"{seconds:.3f}",
           "-i", str(video), "-an", "-vf", f"scale=-2:'min({VIDEO_MAX_HEIGHT},ih)'", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    subprocess.run(cmd, check=True, capture_output=True)
    tmp.replace(out)


def scene_caption(scene: Mapping[str, Any], character: Mapping[str, Any]) -> tuple[str, str]:
    """The group title and text the listener sees: show, character, emotion; the English and Russian line and the
    scene note. Nothing about how a variant was made."""
    title = f"{character['show_title']} · {character['name']} · {scene['emotion_label_ru']}"
    lines = [f"EN: {scene['text_en']}", f"RU: {plain_ru(scene['text_ru'])}"]
    if scene.get("scene_note"):
        lines.append(f"Сцена: {scene['scene_note']}")
    return title, "\n".join(lines)


KEY_METRICS = ("arousal", "valence", "delta_vs_m7", "retention", "f0_shift_st", "cos_m7", "cos_centroid", "cer",
               "stress", "defects", "overflow_s", "overflows", "seconds", "tag", "direct_take", "no_clean_take",
               "rescue_step", "fell_back")


def find_leaks(pack_dir: Path, public_texts: Iterable[str] = ()) -> list[str]:
    """Arm or model names a listener could see: in ``blind_pack.json`` (without the scene texts that come from the
    selection) or in any file or folder name of the pack except ``key.json``."""
    pattern = re.compile("|".join(rf"(?<![A-Za-z0-9]){re.escape(w)}(?![A-Za-z0-9])"
                                  for w in sorted(LEAK_WORDS, key=len, reverse=True)), re.IGNORECASE)
    text = (pack_dir / "blind_pack.json").read_text(encoding="utf-8")
    data = json.loads(text)
    blob = json.dumps(data, ensure_ascii=False)
    for public in sorted({t for t in public_texts if t}, key=len, reverse=True):
        blob = blob.replace(json.dumps(public, ensure_ascii=False)[1:-1], " ")
    found = [f"blind_pack.json: {m.group(0)}" for m in pattern.finditer(blob)]
    for path in pack_dir.rglob("*"):
        if path.name == "key.json":
            continue
        rel = path.relative_to(pack_dir).as_posix()
        found += [f"file {rel}: {m.group(0)}" for m in pattern.finditer(rel)]
    return found


def readme_text(groups: int) -> str:
    return "\n".join([
        PACK_TITLE, "",
        f"Сцен: {groups}. В каждой сцене одна реплика персонажа озвучена несколькими способами.",
        "Варианты подписаны буквами A, B, C ... в случайном порядке — по букве нельзя понять, как сделан вариант.",
        "", "Как слушать:",
        "1. Включите «Оригинал (английский)» и посмотрите видео — так звучит эмоция в оригинале.",
        "2. Переключайте варианты: все дорожки идут синхронно с видео, переключение мгновенное.",
        "3. Поставьте оценку каждому варианту: насколько он передаёт эмоцию, звучит тем же голосом и чисто.",
        "4. Отмечайте метки: «Попал в эмоцию», «Ровно / нет эмоции», «Переиграно», «Чужой голос»,",
        "   «Искажение / брак», «Вылез за тайминг».",
        "", "Ключ к вариантам раскрывается только после оценки всех сцен.", ""])


def stage_pack(out_dir: Path, selection: Mapping[str, Any], prep: Mapping[str, Any],
               characters: Mapping[str, Mapping[str, Any]], espeech: Mapping[str, Any], seed: int = 42,
               skip_video: bool = False, force: bool = False, finisher: Callable[..., Any] | None = None,
               video_cutter: Callable[[Path, float, float, Path], None] = cut_video) -> dict[str, Any]:
    """Stage 6: ``blind_pack/`` via ``ui.blind_listen.write_pack_manifest``. Per scene (gNN, emotions mixed) one
    shared 10-14 s window: the muted video, the English original at -16 LUFS and per arm the Russian line over the
    original ducked 12 dB, at -16 LUFS, all exactly as long as the window. Sources are built in ``pack_src/``
    (outside the pack); the pack is checked for leaked names and duplicate variants. ``pack.json`` keeps the
    group map (outside the pack)."""
    from ui.blind_listen import ManifestGroup, ManifestVariant, check_duplicates, write_pack_manifest

    pack_dir, src_dir, path = out_dir / "blind_pack", out_dir / "pack_src", out_dir / "pack.json"
    if path.is_file() and (pack_dir / "blind_pack.json").is_file() and not force:
        log.info("pack: %s exists, kept", pack_dir)
        return load_json(path)
    if pack_dir.exists():
        ratings = pack_dir / "ratings.json"
        if ratings.is_file():
            backup = out_dir / f"ratings_backup_{time.strftime('%Y%m%d_%H%M%S')}.json"
            shutil.copy2(ratings, backup)
            log.warning("pack: old ratings kept in %s", backup)
        shutil.rmtree(pack_dir)
    groups: list[Any] = []
    group_map: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    public: set[str] = set()
    for scene in mixed_order(selection["scenes"], seed):
        sid = scene["id"]
        arms = (espeech["scenes"].get(sid) or {}).get("arms") or {}
        usable = [arm for arm in arms_for(scene["emotion"]) if usable_arm(arms.get(arm))]
        if len(usable) < 2:
            skipped[sid] = f"only {len(usable)} usable variant(s)"
            continue
        character = characters[scene["character_id"]]
        line = prep["scenes"][sid]
        show = prep["shows"][scene["show"]]
        episode_audio = Path(show["episode"]) / "audio.wav"
        win_start, win_end = float(line["win_start"]), float(line["win_end"])
        folder = src_dir / sid
        bed, bed_rate = w0b.read_span(episode_audio, win_start, win_end)
        bed = w0b.resample(bed, bed_rate, PACK_RATE)
        original = folder / "orig.wav"
        w0b.write_wav(original, w0b.to_loudness(bed, PACK_RATE, ORIG_LUFS, finisher), PACK_RATE, "PCM_16")
        variants = []
        for arm in usable:
            entry = arms[arm]
            voice, rate = w0b.read_span(Path(entry.get("listen_wav") or entry["wav"]), 0.0, 1e9)
            voice = w0b.to_loudness(w0b.resample(voice, rate, PACK_RATE), PACK_RATE, VOICE_LUFS, finisher)
            mixed, _ = w0b.scene_mix(bed, voice, float(line["onset_s"]), PACK_RATE)
            mix = folder / f"{arm}.wav"
            w0b.write_wav(mix, w0b.to_loudness(mixed, PACK_RATE, SCENE_LUFS, finisher), PACK_RATE, "PCM_16")
            info = {k: entry.get(k) for k in KEY_METRICS if k in entry}
            variants.append(ManifestVariant(name=arm, file=mix, description=ARM_DESCRIPTIONS[arm],
                                            facets={"arm": arm}, info=w0b.finite(info)))
        video = None
        source_video = Path(str(show.get("video") or ""))
        if not skip_video and show.get("video") and source_video.is_file():
            video = folder / "scene.mp4"
            if force or not video.is_file():
                video_cutter(source_video, win_start, win_end - win_start, video)
        group_id = f"g{len(groups) + 1:02d}"
        title, text = scene_caption(scene, character)
        public.update({scene["text_en"], plain_ru(scene["text_ru"]), str(scene.get("scene_note") or ""),
                       character["name"], character["show_title"], title, text})
        groups.append(ManifestGroup(id=group_id, variants=variants, title=title, text=text,
                                    references=[("Оригинал (английский)", original)], video=video,
                                    facets={"show": scene["show"], "emotion": scene["emotion"],
                                            "character": character["name"]}, sync=True))
        group_map[group_id] = {"scene": sid, "emotion": scene["emotion"], "show": scene["show"],
                               "character": scene["character_id"], "arms": usable, "window": [win_start, win_end],
                               "video": video is not None}
    if not groups:
        raise RuntimeError("no scene has two usable variants: nothing to listen to")
    write_pack_manifest(pack_dir, PACK_TITLE, groups, description=PACK_DESCRIPTION, mode="comparison",
                        tags=list(PACK_TAGS), seed=seed, copy_files=True, allow_duplicates=False)
    write_text_atomic(pack_dir / "README.txt", readme_text(len(groups)))
    leaks = find_leaks(pack_dir, public)
    if leaks:
        raise RuntimeError("the blind pack leaks variant names: " + "; ".join(leaks[:10]))
    duplicates = check_duplicates(pack_dir, decode_audio=True)
    if not duplicates["ok"]:
        raise RuntimeError(f"the blind pack has duplicate variants: {json.dumps(duplicates, ensure_ascii=False)}")
    report = {"pack_dir": str(pack_dir), "seed": seed, "groups": group_map, "skipped": skipped,
              "duplicates_ok": True, "leaks": [], "video": not skip_video}
    w0b.save_json(path, report)
    return load_json(path)


# --- stage 7: report --------------------------------------------------------------------------------------------------
def summarize(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One arm over a group of scenes: counts and the means / worst values of the objective metrics."""
    made = [e for e in entries if not e.get("error")]
    shifts = [abs(v) for v in (w0b.num(e.get("f0_shift_st")) for e in made) if v is not None]
    return {"scenes": len(entries), "made": len(made), "missing": sum(bool(e.get("missing")) for e in entries),
            "errors": sum(bool(e.get("error")) and not e.get("missing") for e in entries),
            "mean_arousal": w0b.mean(e.get("arousal") for e in made),
            "mean_valence": w0b.mean(e.get("valence") for e in made),
            "mean_delta_vs_m7": w0b.mean(e.get("delta_vs_m7") for e in made),
            "median_retention": w0b.median(e.get("retention") for e in made),
            "max_abs_f0_shift_st": max(shifts) if shifts else None,
            "mean_cer": w0b.mean(e.get("cer") for e in made),
            "stress_wrong_scenes": sum(bool(e.get("stress_wrong")) for e in made),
            "defect_scenes": sum(bool(e.get("defects")) for e in made),
            "mean_cos_m7": w0b.mean(e.get("cos_m7") for e in made),
            "mean_cos_centroid": w0b.mean(e.get("cos_centroid") for e in made),
            "overflowing": sum(bool(e.get("overflows")) for e in made),
            "max_overflow_s": max((w0b.num(e.get("overflow_s")) or 0.0 for e in made), default=None)}


def build_report(selection: Mapping[str, Any], indextts: Mapping[str, Any], xvoice: Mapping[str, Any],
                 fish: Mapping[str, Any], espeech: Mapping[str, Any], pack: Mapping[str, Any] | None
                 ) -> dict[str, Any]:
    rows = [{**entry, "scene": sid, "emotion": scene["emotion"], "show": scene["show"]}
            for sid, scene in espeech["scenes"].items() for entry in scene["arms"].values()]

    def table(key: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for value in dict.fromkeys(r[key] for r in rows):
            out[value] = {arm: summarize([r for r in rows if r[key] == value and r["arm"] == arm])
                          for arm in ARMS if any(r[key] == value and r["arm"] == arm for r in rows)}
        return out

    picks = []
    for cid, emotion in unique_pairs(selection):
        en = ((indextts.get("picks") or {}).get(cid) or {}).get(emotion)
        xv = ((xvoice.get("ru_refs") or {}).get(cid) or {}).get(emotion)
        fr = ((fish.get("refs") or {}).get(cid) or {}).get(emotion)
        picks.append({"character": cid, "emotion": emotion,
                      "indextts_en": None if not en else {k: en.get(k) for k in (
                          "id", "seed", "arousal", "f0_shift_vs_calm_st", "delta_arousal_vs_calm", "audio_flags")},
                      "xvoice_ru": None if not xv else {k: xv.get(k) for k in (
                          "take", "seed", "arousal", "f0_shift_vs_calm_ru_st", "delta_arousal_vs_calm_ru", "cer",
                          "cos_to_calm")},
                      "fish_ref": None if not fr else {k: fr.get(k) for k in (
                          "take", "tag", "seed", "arousal", "f0_shift_vs_calm_st", "delta_arousal_vs_calm", "cer",
                          "cos_to_m7")}})
    return {"schema": "m8_w0d_report/1", "arms": list(ARMS), "emotions": list(EMOTIONS),
            "scenes": len(selection["scenes"]), "pairs": len(unique_pairs(selection)),
            "by_emotion": table("emotion"), "by_show": table("show"), "all": table_all(rows),
            "reference_picks": picks, "fish_direct_picks": fish.get("direct_picks") or {},
            "pack": None if pack is None else {k: pack.get(k) for k in ("pack_dir", "groups", "skipped", "seed")},
            "lines": rows}


def table_all(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {arm: summarize([r for r in rows if r["arm"] == arm]) for arm in ARMS if any(r["arm"] == arm for r in rows)}


def _summary_table(by_arm: Mapping[str, Mapping[str, Any]]) -> list[str]:
    head = ["arm", "made/scenes", "arousal", "Δ vs M7", "retention", "max |F0| st", "CER", "stress✗", "defects",
            "cos M7", "overflow"]
    body = [[arm, f"{s['made']}/{s['scenes']}", w0b._fmt(s["mean_arousal"], 3), w0b._fmt(s["mean_delta_vs_m7"], 3),
             w0b._fmt(s["median_retention"]), w0b._fmt(s["max_abs_f0_shift_st"], 1), w0b._fmt(s["mean_cer"], 3),
             str(s["stress_wrong_scenes"]), str(s["defect_scenes"]), w0b._fmt(s["mean_cos_m7"]),
             str(s["overflowing"])] for arm, s in by_arm.items()]
    return w0b._table(head, body)


def render_markdown(report: Mapping[str, Any]) -> str:
    out = ["# Milestone 8 Wave 0D: multi-emotion shoot-out", "",
           f"{report['scenes']} scenes, {report['pairs']} (character, emotion) references. Arms: "
           + ", ".join(f"`{a}` ({ARM_DESCRIPTIONS[a]})" for a in ARMS) + ".", "",
           "Δ vs M7: arousal difference from today's calm voice on the same scene; retention: share of the English "
           "arousal difference the Russian line kept (signed: positive = the same direction); max |F0|: the biggest "
           "pitch shift from the M7 line in semitones.", "", "## All scenes", "",
           *_summary_table(report["all"]), "", "## By emotion", ""]
    for emotion in EMOTIONS:
        if emotion in report["by_emotion"]:
            out += [f"### {emotion}", "", *_summary_table(report["by_emotion"][emotion]), ""]
    out += ["## By show", ""]
    for show, table in report["by_show"].items():
        out += [f"### {show}", "", *_summary_table(table), ""]
    out += ["## Emotional references", ""]
    rows = []
    for pick in report["reference_picks"]:
        en, xv, fr = pick["indextts_en"] or {}, pick["xvoice_ru"] or {}, pick["fish_ref"] or {}
        rows.append([pick["character"], pick["emotion"],
                     "-" if not en else f"s{en.get('seed')} {w0b._fmt(en.get('f0_shift_vs_calm_st'), 1)} st",
                     "-" if not xv else f"s{xv.get('seed')} Δ{w0b._fmt(xv.get('delta_arousal_vs_calm_ru'), 3)}",
                     "-" if not fr else f"[{fr.get('tag')}] s{fr.get('seed')} "
                     f"Δ{w0b._fmt(fr.get('delta_arousal_vs_calm'), 3)} {w0b._fmt(fr.get('f0_shift_vs_calm_st'), 1)} st"])
    out += w0b._table(["character", "emotion", "IndexTTS EN", "X-Voice RU", "Fish ref"], rows) + [""]
    pack = report.get("pack")
    if pack:
        out += ["## Blind pack", "", f"`{pack['pack_dir']}`: {len(pack['groups'])} groups (seed {pack['seed']}).", ""]
        if pack.get("skipped"):
            out += ["Skipped scenes: " + ", ".join(f"{k} ({v})" for k, v in pack["skipped"].items()), ""]
        out += w0b._table(["group", "scene", "emotion", "show", "arms"],
                          [[g, v["scene"], v["emotion"], v["show"], ", ".join(v["arms"])]
                           for g, v in pack["groups"].items()]) + [""]
    return "\n".join(out) + "\n"


def stage_report(out_dir: Path, selection: Mapping[str, Any], indextts: Mapping[str, Any], xvoice: Mapping[str, Any],
                 fish: Mapping[str, Any], espeech: Mapping[str, Any], pack: Mapping[str, Any] | None
                 ) -> dict[str, Any]:
    """Stage 7: ``report_0d.json`` / ``report_0d.md`` (outside ``blind_pack/``: the blind server never serves them)."""
    report = build_report(selection, indextts, xvoice, fish, espeech, pack)
    w0b.save_json(out_dir / "report_0d.json", report)
    write_text_atomic(out_dir / "report_0d.md", render_markdown(report))
    return load_json(out_dir / "report_0d.json")


# --- dry run and CLI --------------------------------------------------------------------------------------------------
def dry_run(selection_path: Path, out_dir: Path, cfg: w0cf.FishConfig, skip_video: bool = False) -> list[str]:
    """What a run would do, from the files only (no model, nothing written); problems start with ``MISSING``."""
    lines = [f"out dir: {out_dir} ({'exists' if out_dir.exists() else 'will be created'})"]
    checks: Iterable[tuple[str, Path]] = (
        ("f5_env", REPO_ROOT / "f5_env" / "bin" / "python"),
        ("xvoice_env", REPO_ROOT / "xvoice_env" / "bin" / "python"),
        ("X-Voice code", REPO_ROOT / "models" / "X-Voice"), ("IndexTTS python", w0ci.INDEXTTS_PYTHON),
        ("IndexTTS config", w0ci.INDEXTTS_REPO / "checkpoints" / "config.yaml"),
        ("Fish Speech python", cfg.interpreter), ("S2-Pro codec", cfg.checkpoint_dir / "codec.pth"))
    for name, path in checks:
        lines.append(f"{'ok' if path.exists() else 'MISSING'}: {name} ({path})")
    if not selection_path.is_file():
        return [*lines, f"MISSING: selection {selection_path}"]
    try:
        selection = validate_selection(load_json(selection_path))
    except SelectionError as exc:
        return [*lines, f"MISSING: {exc}"]
    for key, show in selection["shows"].items():
        episode = Path(show["episode"])
        for name in ("audio.wav", "voiceover.f5.config.json"):
            lines.append(f"{'ok' if (episode / name).is_file() else 'MISSING'}: {key} {name} ({episode / name})")
        video = Path(str(show.get("video") or ""))
        if not skip_video:
            lines.append(f"{'ok' if show.get('video') and video.is_file() else 'note'}: {key} video "
                         f"({show.get('video') or 'none'}{'' if video.is_file() else ': the pack goes without it'})")
    for character in selection["characters"]:
        gone = [k for k in ("calm_ru_wav", "calm_en_wav") if not Path(character[k]).is_file()]
        lines.append(f"{'MISSING' if gone else 'ok'}: {character['id']}"
                     + (f": {', '.join(gone)}" if gone else f" ({character['name']})"))
    pairs = unique_pairs(selection)
    scenes = selection["scenes"]
    emotional = [s for s in scenes if s["emotion"] in EMOTIONAL]
    counts = {e: sum(s["emotion"] == e for s in scenes) for e in EMOTIONS}
    lines.append("scenes: " + ", ".join(f"{e} {n}" for e, n in counts.items()))
    lines.append(f"plan: {len(pairs)} (character, emotion) pairs; IndexTTS {len(pairs) * len(EN_SEEDS)} takes; "
                 f"X-Voice up to {len(pairs) * len(XV_SEEDS)} takes; S2-Pro {len(pairs) * 2 * len(FISH_REF_SEEDS)} "
                 f"reference + {2 * len(scenes)} direct takes (one load each); ESpeech "
                 f"{len(scenes) + 2 * len(emotional)} lines; blind pack of up to {len(scenes)} groups")
    for name in ("prepare.json", "calm.json", "indextts.json", "xvoice.json", "fish.json", "espeech.json",
                 "pack.json", "report_0d.json"):
        lines.append(f"stage file {name}: {'exists (kept unless --force)' if (out_dir / name).is_file() else 'to do'}")
    return lines


def run(out_dir: Path, selection: Mapping[str, Any], *, scorer: Any, cfg: w0cf.FishConfig, device: str = "cuda",
        seed: int = 42, skip_video: bool = False, stop_after: str | None = None, force: bool = False,
        prepare: Callable[..., Any] = w0b.production_lines, runners: Mapping[str, Callable[..., Any]] | None = None,
        finisher: Callable[..., Any] | None = None,
        video_cutter: Callable[[Path, float, float, Path], None] = cut_video) -> dict[str, Any]:
    """Every stage in order (each kept when its file is there); ``runners`` replaces the worker runs by name
    (``indextts``, ``xvoice``, ``fish``, ``f5``). Returns the stage results reached."""
    runners = dict(runners or {})
    out_dir.mkdir(parents=True, exist_ok=True)
    done: dict[str, Any] = {"prepare": stage_prepare(out_dir, selection, force, prepare)}
    if stop_after == "prepare":
        return done
    pairs = unique_pairs(selection)
    try:
        calm = stage_calm(out_dir, selection, scorer, force)
        characters = build_characters(selection, done["prepare"], calm)
        done["indextts"] = stage_indextts(out_dir, pairs, characters, scorer, force,
                                          runners.get("indextts", w0ci.run_indextts))
        if stop_after == "indextts":
            return done
        done["xvoice"] = stage_xvoice(out_dir, pairs, characters, done["indextts"], scorer, force,
                                      runners.get("xvoice", w0b.run_xvoice))
        if stop_after == "xvoice":
            return done
        done["fish"] = stage_fish(out_dir, pairs, selection, done["prepare"], characters, scorer, cfg, force,
                                  runners.get("fish", w0cf.run_fish))
        if stop_after == "fish":
            return done
        done["espeech"] = stage_espeech(out_dir, selection, done["prepare"], characters, done["xvoice"],
                                        done["fish"], scorer, device, force, runners.get("f5", w0b.run_f5))
        if stop_after == "espeech":
            return done
    finally:
        scorer.close()
    done["pack"] = stage_pack(out_dir, selection, done["prepare"], characters, done["espeech"], seed, skip_video,
                              force, finisher, video_cutter)
    if stop_after == "pack":
        return done
    done["report"] = stage_report(out_dir, selection, done["indextts"], done["xvoice"], done["fish"], done["espeech"],
                                  done["pack"])
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION, help="scene selection (m8_w0d_scenes/1)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42, help="order of the scenes and letters of the blind pack")
    parser.add_argument("--skip-video", action="store_true", help="build the blind pack without scene videos")
    parser.add_argument("--stop-after", choices=STAGES, help="stop after this stage")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs and print the plan, write nothing")
    parser.add_argument("--force", action="store_true", help="redo the stages whose results exist")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = w0cf.FishConfig(device=args.device)
    out_dir, selection_path = args.out_dir.resolve(), args.selection.resolve()
    if args.dry_run:
        lines = dry_run(selection_path, out_dir, cfg, args.skip_video)
        print("\n".join(lines))
        return 1 if any(line.startswith("MISSING") for line in lines) else 0
    selection = load_selection(selection_path)
    done = run(out_dir, selection, scorer=w0ci.Scorer0C(args.device), cfg=cfg, device=args.device, seed=args.seed,
               skip_video=args.skip_video, stop_after=args.stop_after, force=args.force)
    if "pack" in done:
        log.info("blind pack: %s (python -m ui.blind_listen %s)", out_dir / "blind_pack", out_dir / "blind_pack")
    if "report" in done:
        log.info("report: %s", out_dir / "report_0d.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
