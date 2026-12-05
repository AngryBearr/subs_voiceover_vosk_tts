"""Shout layer: interjections the voice-over left out, said on a layer of their own.

ASR follows one voice at a time, so a team shouting "Go, go, go!" arrives as a short line of one
speaker, and `stt.dub` leaves such interjections out of the voice-over when they sit on other
speech (or, with `--interjections dense`, in a rapid exchange): one voice-over track cannot say them all.
Here they come back as an ambient layer: skipped interjections less than `group_gap_s` apart form a group,
whose longest Russian line is said by TTS and added to the mix after the ducking (`stt.mix --extra`), quieter
than the voice-over, so the original is not lowered for it. By default (`--solo`) every group is said, by one
voice: the engine's generic voice of the group's gender, or of `--neutral-gender` when nobody's gender is
known; a lone backchannel ("Да.", "Ага.", "Мм": one person agreeing under another's line, no exclamation
mark) is not a shout and stays in the original only. Without `--solo` only crowds are said (two or more
speakers, or a chant: a repeated word), and
`--voices 3` says them by three voices at once with small offsets. The voices come from `dub.report.json`
(the engine's own generic voices: Vosk ids, TeraTTS names, the ESpeech track's TeraTTS fallback) plus
`EXTRA_VOICES` for the second and third voice. `--f5-native` (ESpeech track, `crowd.f5_native`): the shouts are said
by ESpeech itself in donor voices of the library (`stt.donor_cast`, `--donors-dir`), never by TeraTTS; without it the
ESpeech track's shouts stay TeraTTS, also when its speech runs with `fallback: "donor"` (`--teratts-config`: the
episode's TeraTTS settings for them).

    subs_env/bin/python -m stt.crowd output/stt/ep01 --engine vosk [--solo] [--voices 1]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import re

import numpy as np
import soundfile as sf

from stt.runner import REPO_ROOT, load_json, save_json

log = logging.getLogger("stt.crowd")

# Second and third voice per gender and engine for a group said by several voices; the first voice is the
# dub's own generic voice of that gender (``voices`` of dub.report.json), so every engine works without a table.
EXTRA_VOICES: dict[str, dict[str, list[int | str]]] = {
    "vosk": {"female": [38, 15], "male": [12, 27]},
    "teratts": {"female": ["ru_f2"], "male": ["ru_m1"]},
    "f5": {"female": ["teratts:ru_f2"], "male": ["teratts:ru_m1"]},
}
GENDERS = ("female", "male")


def _native_donor(voice: Any, library: Any, gender: str | None = None) -> Any:
    """The donor of ``library`` a voice names (``ref:<donor_id>`` or the donor's clip, with or without its hash)
    when its clip is on disk and, with ``gender``, it is a donor of that gender; else None (a deleted clip, a
    clip of another library or another engine's voice)."""
    from stt.donor_cast import is_ref_spec, parse_ref_id

    if not isinstance(voice, str) or voice.startswith("teratts:"):
        return None
    if is_ref_spec(voice):
        try:
            donor_id = parse_ref_id(voice)
        except ValueError:
            return None
        donor = library.get(donor_id) if library.has(donor_id) else None
    else:
        find = getattr(library, "find_by_wav", None)  # a donor's main clip or one of its manner clips
        if callable(find):
            donor = find(Path(voice.split("#", 1)[0]))
        else:
            try:
                wanted = Path(voice.split("#", 1)[0]).resolve()
            except (OSError, ValueError):
                return None
            donor = next((d for d in library.donors if d.wav_path == wanted
                          or any(c.wav_path == wanted for c in getattr(d, "manner_clips", {}).values())), None)
    if donor is None or not donor.wav_path.is_file() or (gender is not None and donor.gender != gender):
        return None
    return donor


def _shout_wav(donor: Any) -> Path:
    """Screened ``energetic`` manner clip when present (shouts are high-energy), else the donor's main clip."""
    manner = getattr(donor, "manner_clips", None) or {}
    energetic = manner.get("energetic")
    if energetic is not None and getattr(energetic, "wav_path", None) and energetic.wav_path.is_file():
        return energetic.wav_path
    return donor.wav_path


def native_voice_pool(dub_voices: dict[str, Any], count: int = 3, donors_dir: Path | None = None, *,
                      hero_embeddings: Sequence[Any] = ()) -> dict[str, list[int | str]]:
    """{gender: donor clips as voice ids} of the ESpeech donor library: the dub's generic voice of the gender first
    when it is a donor of this library and of that gender whose clip exists (a clip of the library or
    ``ref:<donor_id>``), then other donors spread in pitch and, with ``hero_embeddings`` (the leads' voice prints),
    away from the leads where the library allows; ``max(count, 3)`` in all where the library has them. Prefers each
    donor's screened ``energetic`` manner clip when available. Never a ``teratts:`` voice."""
    from stt.donor_cast import load_library
    from voiceover.engine_f5 import voice_id

    lib = load_library(donors_dir)
    pool: dict[str, list[int | str]] = {}
    for gender in GENDERS:
        first = _native_donor(dub_voices.get(gender), lib, gender)
        voices: list[int | str] = [] if first is None else [voice_id(_shout_wav(first))]
        taken = set() if first is None else {first.id}
        for donor in lib.crowd_voices(gender, max(count, 3), first_id=None if first is None else first.id,
                                      hero_embeddings=hero_embeddings):
            if donor.id not in taken:
                taken.add(donor.id)
                voices.append(voice_id(_shout_wav(donor)))
        pool[gender] = voices
    return pool


def lead_embeddings(folder: Path, donors_dir: Path | None = None) -> list[Any]:
    """Voice prints of the episode's leads for the native shouts, read from the speaker cards only (no model is
    loaded): the people with a clip of their own in ``speaker_voices.f5.json`` (not a donor) and the ones who speak
    a lot. Empty when the cards hold no prints in the library's space or the library's prints were made with other
    weights."""
    from stt.donor_cast import collect_hero_embeddings, load_library
    from stt.dub import is_donor_voice

    try:
        lib = load_library(donors_dir)
        check = getattr(lib, "embeddings_compatible", None)
        if check is not None and not check():
            return []
        cards = load_json(folder / "speakers.json")
        voices_path = folder / "speaker_voices.f5.json"
        voices = load_json(voices_path) if voices_path.exists() else {}
        own = {str(sid): str(v) for sid, v in voices.items() if isinstance(v, str) and not is_donor_voice(v)}
        return list(collect_hero_embeddings(cards, own, embedder=None, embedding_model=lib.embedding_model))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        log.debug("shout layer: the leads' voice prints not read (%s)", error)
        return []


def voice_pool(engine_name: str, dub_voices: dict[str, Any], *, f5_native: bool = False,
               donors_dir: Path | None = None, count: int = 3,
               hero_embeddings: Sequence[Any] = ()) -> dict[str, list[int | str]]:
    """{gender: [the dub's generic voice, extra voices...]} for an engine; with ``f5_native`` (ESpeech only) the
    donor voices of `native_voice_pool`."""
    if engine_name == "f5" and f5_native:
        return native_voice_pool(dub_voices, count, donors_dir, hero_embeddings=hero_embeddings)
    extras = EXTRA_VOICES.get(engine_name, {})
    pool = {g: [dub_voices[g]] + [v for v in extras.get(g, []) if v != dub_voices[g]] for g in GENDERS if g in dub_voices}
    if not pool:
        raise ValueError(f"dub.report.json has no generic voices for {engine_name}: {dub_voices}")
    return pool


def groups(skipped: list[dict[str, Any]], group_gap_s: float = 2.0) -> list[dict[str, Any]]:
    """Skipped interjections close in time -> [{start, end, text, genders, lines}] (times in ms).
    Other skipped lines (captions shown as text, corrections, empty lines) are not interjections and stay out; neither
    are sound descriptions and the opening / ending (``skip_reason``: the original audio keeps them, ``stt.dub``)."""
    out: list[dict[str, Any]] = []
    interjections = [x for x in skipped if str(x.get("reason", "")).startswith("interjection")
                     and x.get("skip_reason") not in ("non_speech", "op_ed") and not x.get("non_speech")]
    for line in sorted(interjections, key=lambda x: x["start"]):
        text = " ".join(line["text"]) if isinstance(line["text"], list) else str(line["text"])
        end = int(line.get("end", line["start"] + 800))
        if out and line["start"] - out[-1]["end"] <= group_gap_s * 1000:
            group = out[-1]
            group["end"] = max(group["end"], end)
            group["lines"].append(text)
        else:
            group = {"start": int(line["start"]), "end": end, "lines": [text], "genders": []}
            out.append(group)
        if line.get("gender") in ("female", "male"):
            group["genders"].append(line["gender"])
        group.setdefault("speakers", set()).add(line.get("speaker"))
    for group in out:  # the longest line speaks for the group ("Вперёд! Вперёд!" over "Да!")
        group["text"] = max(group["lines"], key=len)
        group["speakers"] = sorted(str(x) for x in group["speakers"] if x)
        group["crowd"] = len(group["speakers"]) >= 2 or is_chant(" ".join(group["lines"]))
    return out


# Repeated backchannels ("Да, да, да", "Ага, ага") are one person agreeing, not a crowd.
_BACKCHANNEL = {"да", "ага", "угу", "нет", "ну", "ой", "ох", "ах", "ай", "мм", "хм", "так", "yes", "yeah", "no", "oh"}


def is_backchannel(text: str) -> bool:
    """One person agreeing or hesitating ("Да.", "Ага, ага", "Мм"): backchannel words only, no exclamation mark."""
    words = re.findall(r"\w+", text.lower())
    return bool(words) and "!" not in text and all(w in _BACKCHANNEL for w in words)


def is_chant(text: str) -> bool:
    """A repeated word that is not a backchannel: "Go, go, go!", "Давай, давай!", "Вперёд, вперёд!"."""
    words = re.findall(r"\w+", text.lower())
    return any(words.count(w) >= 2 for w in set(words) if len(w) >= 2 and w not in _BACKCHANNEL)


def pick_voices(genders: list[str], pool: dict[str, list[int | str]], count: int = 3,
                neutral_gender: str = "male") -> list[int | str]:
    """Voices for a group: the genders heard first (`neutral_gender` when nobody's is known), then the other one,
    `count` in total."""
    order = sorted(GENDERS, key=lambda g: (-genders.count(g), g != neutral_gender))
    picked: list[int | str] = []
    for k in range(max(len(v) for v in pool.values())):
        for gender in order:
            if k < len(pool.get(gender, ())) and len(picked) < count:
                picked.append(pool[gender][k])
    return picked


def render(groups_: list[dict[str, Any]], clips: dict[tuple[int, int | str], np.ndarray], sample_rate: int,
           length_s: float, *, offset_ms: int = 70, gain_db: float = -3.0) -> np.ndarray:
    """Sum the voices of every group with small offsets into one mono track."""
    track = np.zeros(int(length_s * sample_rate) + sample_rate, dtype=np.float32)
    gain = 10 ** (gain_db / 20)
    for n, group in enumerate(groups_):
        for k, voice in enumerate(group["voices"]):
            clip = clips.get((n, voice))
            if clip is None:
                continue
            at = int((group["start"] + k * offset_ms) / 1000 * sample_rate)
            end = min(len(track), at + len(clip))
            track[at:end] += gain * clip[: end - at]
    return track


def dub_report_path(folder: Path, engine_name: str | None = None) -> Path:
    """The dub report of `engine_name` (``dub.report.<engine>.json``) when it exists, else ``dub.report.json`` (the
    last engine's report, or one written before reports were kept per engine)."""
    if engine_name:
        own = folder / f"dub.report.{engine_name}.json"
        if own.exists():
            return own
    return folder / "dub.report.json"


def crowd_voice_assignment(voice: int | str, *, f5_native: bool = False) -> dict[str, str]:
    """Where a shout voice came from: always a generic voice (or a donor's clip), never a speaker's own. A donor is
    named ``ref:<donor id>``, not by the path of its clip. ``f5_native``: a donor of the ESpeech library picked for
    the shouts."""
    from stt.dub import donor_source_id, is_donor_voice

    text = str(voice)
    if f5_native:
        return {"kind": "donor_twin", "source_id": donor_source_id(voice), "reason": "crowd_donor_native"}
    if is_donor_voice(text):
        return {"kind": "donor_twin", "source_id": donor_source_id(voice), "reason": "crowd_generic"}
    return {"kind": "generic", "source_id": text,
            "reason": "crowd_teratts_fallback" if text.startswith("teratts:") else "crowd_generic"}


def teratts_engine_settings(teratts: dict[str, Any], listen_stress: bool = True) -> dict[str, Any]:
    """The ``teratts`` settings of an ESpeech engine as ``stt.run`` writes them with ``fallback: "teratts"``, from a
    ``voiceover.engines.teratts`` section (its ``voices`` become the default ``voice``, ``sample_rate`` is the
    track's and is left out). A ``listen_stress`` key inside the section wins over the argument."""
    tera = {k: v for k, v in teratts.items() if k != "sample_rate"}
    voices = tera.pop("voices", None) or {"male": "ru_m5"}
    return {"listen_stress": bool(listen_stress), **tera, "voice": voices.get("male", "ru_m5")}


def _legacy_teratts_settings() -> dict[str, Any]:
    """`teratts_engine_settings` of ``stt_config.json``; empty (the engine's own defaults) when the config cannot be
    read. Used only when the caller gave no settings of the episode (``--teratts-config``)."""
    from stt.config import load_config

    try:
        cfg = load_config(REPO_ROOT / "stt_config.json").get("voiceover") or {}
    except (OSError, ValueError) as error:
        log.warning("stt_config.json not read (%s): TeraTTS shouts use the engine's defaults", error)
        return {}
    return teratts_engine_settings(cfg.get("engines", {}).get("teratts") or {}, bool(cfg.get("listen_stress", True)))


def f5_engine_config(engine_cfg: dict[str, Any], picked: list[int | str], pool: dict[str, list[int | str]], *,
                     f5_native: bool = False, donors_dir: Path | None = None,
                     teratts_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """The ESpeech engine settings of the shout layer (a copy of the episode's). ``f5_native``: strict native
    synthesis, no TeraTTS settings, and the default voice is always a donor of the library: the episode's own when
    it is one, else the first of ``pool`` (an episode voiced before the donor mode has a cloned Vosk sentence
    there). Otherwise, when a picked voice is ``teratts:``, the strict mode of a ``fallback: "donor"`` episode is
    lifted for this layer only and the TeraTTS settings are added: ``teratts_config`` (the episode's
    ``voiceover.engines.teratts`` section) when given, else the episode's own, else those of ``stt_config.json``."""
    cfg = dict(engine_cfg)
    if f5_native:
        from stt.donor_cast import load_library
        from voiceover.engine_f5 import voice_id

        cfg.pop("teratts", None)
        cfg.pop("fallback", None)
        cfg["strict_native"] = True
        if donors_dir is not None:
            cfg["donors_dir"] = str(donors_dir)
        own = _native_donor(cfg.get("voice"), load_library(donors_dir))
        if own is not None:
            cfg["voice"] = voice_id(own.wav_path)
        else:
            first = next((v for g in ("male", "female") for v in pool.get(g, ())), None)
            if first is None:
                raise ValueError("the donor library gave no voice for the native shouts")
            cfg["voice"] = first
        return cfg
    strict = bool(cfg.get("strict_native")) or cfg.get("fallback") == "donor"
    if strict and any(str(v).startswith("teratts:") for v in picked):
        cfg["strict_native"] = False
        if cfg.get("fallback") == "donor":
            cfg.pop("fallback")
        if teratts_config is not None:
            cfg["teratts"] = teratts_engine_settings(teratts_config)
        elif not cfg.get("teratts"):
            cfg["teratts"] = _legacy_teratts_settings()
    return cfg


def build(folder: Path, engine_name: str, count: int = 1, *, solo: bool = True, neutral_gender: str = "male",
          generic_voices: dict[str, Any] | None = None, f5_native: bool = False,
          donors_dir: Path | None = None,
          teratts_config: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], np.ndarray, int]:
    """`generic_voices`: the engine's voice per gender; without it the ones of this engine's dub report
    (`dub_report_path`). Each group records its voices' `voice_assignment(s)` and the engine that said them
    (`synth_provenance`). `f5_native` (ESpeech only): donor voices of the library in `donors_dir`, no TeraTTS,
    away from the leads' voices when the speaker cards hold their prints. `teratts_config`: the episode's
    ``voiceover.engines.teratts`` section for TeraTTS shouts of a ``fallback: "donor"`` episode."""
    f5_native = f5_native and engine_name == "f5"
    from voiceover.engine import build_engine
    from voiceover.render import stretch_clip

    report_path = dub_report_path(folder, engine_name)
    report = load_json(report_path)
    if generic_voices is None and report.get("engine") and report["engine"] != engine_name:
        raise ValueError(f"{report_path} holds the voices of engine {report['engine']!r}, not {engine_name!r}: "
                         f"run the dub of {engine_name!r} or pass generic_voices")
    groups_ = [g for g in groups(report.get("skipped", []))
               if g["crowd"] or (solo and not all(is_backchannel(line) for line in g["lines"]))]
    pool = voice_pool(engine_name, generic_voices or report.get("voices") or {}, f5_native=f5_native,
                      donors_dir=donors_dir, count=count,
                      hero_embeddings=lead_embeddings(folder, donors_dir) if f5_native else ())
    for group in groups_:
        group["voices"] = pick_voices(group["genders"], pool, count, neutral_gender)
        group["voice_assignments"] = [crowd_voice_assignment(v, f5_native=f5_native) for v in group["voices"]]
        if group["voices"]:
            group["voice_assignment"] = group["voice_assignments"][0]
    vo_dir = folder / f"voiceover.{engine_name}"
    config = load_json(folder / f"voiceover.{engine_name}.config.json")
    calibration = load_json(vo_dir / "calibration.json")["calibration"]
    engine_cfg = {**config["engine"], "base_rate": calibration["rate"]}
    if engine_name == "f5":
        engine_cfg = f5_engine_config(engine_cfg, [v for g in groups_ for v in g["voices"]], pool,
                                      f5_native=f5_native, donors_dir=donors_dir, teratts_config=teratts_config)
    engine = build_engine(engine_cfg)
    items = [{"cue_id": f"{n}|{voice}", "index": n, "text": group["text"], "voice": voice}
             for n, group in enumerate(groups_) for voice in group["voices"]]
    prepared = engine.prepare(items)
    cache = REPO_ROOT / config.get("synthesis", {}).get("cache_dir", "output/tts_cache")
    results = engine.synthesize_many(prepared, cache, int(config.get("synthesis", {}).get("workers", 1)))
    sample_rate = int(config.get("export", {}).get("sample_rate", 22050))
    clips: dict[tuple[int, int | str], np.ndarray] = {}
    for item, result in zip(items, results):
        groups_[int(item["index"])].setdefault("synth_provenance", []).append(
            {"voice": item["voice"], "backend": getattr(result, "synth_backend", None),
             "synth_voice": getattr(result, "synth_voice", None), "error": getattr(result, "error", None)})
        if not result.error:
            path = Path(result.path) if Path(result.path).is_absolute() else REPO_ROOT / result.path
            clips[(int(item["index"]), item["voice"])] = stretch_clip(path, 1.0, sample_rate)
    length = sf.info(str(vo_dir / "export" / "track.wav")).duration
    return groups_, render(groups_, clips, sample_rate, length), sample_rate


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Shout layer: skipped interjections said on a layer of their own")
    parser.add_argument("folder", help="Episode folder of stt.run (after the voiceover stage)")
    parser.add_argument("--engine", default="vosk", choices=sorted(EXTRA_VOICES))
    parser.add_argument("--voices", type=int, default=1, help="Voices per group")
    parser.add_argument("--solo", action="store_true",
                        help="Say every group, not only crowds (two or more speakers, or a chant)")
    parser.add_argument("--neutral-gender", default="male", choices=list(GENDERS),
                        help="The generic voice of a group whose speakers' gender is unknown")
    parser.add_argument("--generic-voices", default=None,
                        help="The engine's voice per gender, female=<voice>,male=<voice> (as stt.dub --voices); "
                             "by default the voices of dub.report.json")
    parser.add_argument("--f5-native", action="store_true", default=False,
                        help="ESpeech track: say the shouts by ESpeech in donor voices of the library, not by TeraTTS")
    parser.add_argument("--donors-dir", default=None,
                        help="The donor library of --f5-native (default models/espeech_donors)")
    parser.add_argument("--teratts-config", default=None,
                        help="ESpeech track with fallback donor and TeraTTS shouts: the episode's "
                             "voiceover.engines.teratts settings as JSON (or a JSON file); by default stt_config.json")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    from stt.dub import parse_voices

    folder = Path(args.folder)
    generic = parse_voices(args.generic_voices) if args.generic_voices else None
    teratts_config: dict[str, Any] | None = None
    if args.teratts_config:
        raw = args.teratts_config
        loaded = json.loads(raw) if raw.lstrip().startswith("{") else load_json(Path(raw))
        if not isinstance(loaded, dict):
            parser.error("--teratts-config must be a JSON object")
        teratts_config = loaded
    groups_, track, sample_rate = build(folder, args.engine, args.voices, solo=args.solo,
                                        neutral_gender=args.neutral_gender, generic_voices=generic,
                                        f5_native=args.f5_native,
                                        donors_dir=Path(args.donors_dir) if args.donors_dir else None,
                                        teratts_config=teratts_config)
    out = folder / f"crowd.{args.engine}.wav"
    sf.write(str(out), track, sample_rate, subtype="PCM_16")
    save_json(folder / f"crowd.{args.engine}.json", groups_)
    log.info("shout layer: %d groups from %d skipped lines (%d crowds) -> %s", len(groups_),
             sum(len(g["lines"]) for g in groups_), sum(1 for g in groups_ if g["crowd"]), out)


if __name__ == "__main__":
    main()
