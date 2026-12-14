"""Build a CPU-only, source-auditable 40+5 blind emotion annotation benchmark.

Dry runs read short windows only and print a summary; they never create files.
Buckets describe selection proxies, NOT gold emotion labels. Infeasible exact
constraints fail closed, without generating a partial pack.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shlex
import shutil
import subprocess
import time
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from av.error import FFmpegError

# CPU-only tooling, including child processes and ffmpeg subprocesses.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from research.emotion_taxonomy import (
    build_phase1_label_config,
    compute_speaker_baselines,
    detect_base_guards,
    extract_cue_acoustics,
)
from utils.atomic_io import write_text_atomic
from utils.ffmpeg import ffmpeg_exe
from stt.audio import normalize_lang

RATE = 16_000
BUCKET_COUNTS = {
    "clear_covered": 10, "keyword_free": 6, "false_friends": 5,
    "same_words_pairs": 6, "extra_cues": 7, "hard_controls": 6,
}
REPEAT_BUCKETS = ("clear_covered", "keyword_free", "false_friends", "extra_cues", "hard_controls")
SOURCE_TARGETS = {"survivor_dev": 13, "survivor_eval": 10, "race": 9, "death_note": 5, "superman": 3}
PHRASES = ("oh my god", "come on", "i can't believe", "what", "no way", "stop",
           "are you kidding", "thank you", "okay", "wait")
EMOTION_WORDS = frozenset((
    "angry furious mad scared afraid terrified sad happy excited cry crying cries "
    "hate love panic sob sobbing whisper whispers whispering shout shouts shouting "
    "yell yells yelling laugh laughs laughing chuckle chuckles chuckling "
    "sigh sighs gasp gasps groan groans scoff scoffs sniffle sniffles "
    "sarcastic sarcasm disgust disgusting gross surprise surprised fear fearful anger joy "
    "amusement weary sadness neutral tense hesitant pleading sobs sniffles"
).split())
FALSE_FRIEND_WORDS = frozenset(
    "angry furious mad scared afraid terrified sad happy excited cry hate love panic".split(),
)
COVERED_SDH = re.compile(
    r"\[(?:crying|sobbing|whispers?|whispering|shouts?|shouting|yells?|yelling|voice breaking)\]",
    re.I,
)
EXTRA = re.compile(
    r"\b(?:laugh\w*|chuckl\w*|sigh\w*|gasp\w*|groan\w*|scoff\w*|cry|crying|sniffl\w*|"
    r"seriously|disgusting|gross|unbelievable|wow)\b", re.I,
)
TIME_LINE = re.compile(
    r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)",
)


def dialogue_text(text: str) -> str:
    """Remove SDH, HTML and explicit speaker prefixes, retaining actual dialogue."""
    text = re.sub(r"<[^>]*>", "", text)
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"\([^)]*\)", lambda match: "" if (
        has_emotion_sdh(match.group())
        or re.search(r"\b(?:voice breaking|in voiceover|music|inaudible|indistinct|"
                     r"speaking \w+|(?:breath|cough|sigh|gasp|groan|scoff|sniffl|chuckl|"
                     r"sob|laugh|whisper|shout|yell|cry)\w*)\b", match.group(), re.I)
    ) else match.group(), text)
    text = re.sub(r"(?m)^\s*(?:>>\s*)?(?:[A-ZА-ЯЁ][A-ZА-ЯЁ .'\-]{1,50}:\s*)", "", text)
    return " ".join(text.replace("♪", "").split())


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower().replace("’", "'")))


def phrase_key(text: str) -> str | None:
    normalized = " ".join(re.findall(r"[a-z]+(?:'[a-z]+)?", dialogue_text(text).lower().replace("’", "'")))
    return normalized if normalized in PHRASES else None


def has_emotion_sdh(text: str) -> bool:
    """Only bracketed descriptions count here, not the surrounding dialogue."""
    descriptions = re.findall(r"\[([^\]]*)\]|\(([^)]*)\)", text)
    return any(tokens(" ".join(parts)) & EMOTION_WORDS
               or "voice breaking" in " ".join(parts).lower() for parts in descriptions)


def descriptor_text(text: str) -> str:
    """Keep SDH descriptors only, never another subtitle's spoken dialogue."""
    return " ".join(re.findall(r"\[[^\]]*\]|\([^)]*\)", text))


def parse_srt(path: Path) -> list[dict[str, Any]]:
    """Read timestamped source SDH; no subtitle/model package dependency."""
    if not path.is_file():
        return []
    rows = []
    for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig").replace("\r", "")):
        lines = block.splitlines()
        for pos, line in enumerate(lines):
            match = TIME_LINE.search(line)
            if match:
                numbers = [int(v) for v in match.groups()]

                def seconds(values: list[int]) -> float:
                    h, m, s, ms = values
                    return h * 3600 + m * 60 + s + ms / 1000

                rows.append({"start_s": seconds(numbers[:4]), "end_s": seconds(numbers[4:]),
                             "text": "\n".join(lines[pos + 1:])})
                break
    return rows


def _text(cue: Mapping[str, Any]) -> str:
    value = cue.get("text", [])
    return " ".join(value) if isinstance(value, list) else str(value)


def _recorded_speaker_names(location: Path) -> dict[tuple[str, str], str]:
    """Use existing identity strings only; never compute/compare embeddings or load a model."""
    aliases: dict[str, str] = {}
    for path in sorted(location.glob("*.cast.json")):
        for person in json.loads(path.read_text(encoding="utf-8")).get("cast", []):
            name = str(person.get("name") or "").strip()
            if name:
                for alias in (name, *person.get("aliases", [])):
                    aliases[str(alias).casefold()] = name
    names: dict[tuple[str, str], str] = {}
    for path in sorted(location.glob("*.voices.json")):
        for record in json.loads(path.read_text(encoding="utf-8")).get("prints", []):
            name = str(record.get("name") or "").strip()
            if name and not re.fullmatch(r"S\d+|unknown|speaker.*", name, re.I):
                names[(str(record.get("episode")), str(record.get("speaker")))] = \
                    aliases.get(name.casefold(), name)
    return names


def video_bounds(media: str | Path) -> dict[str, Any]:
    """Presentation bounds from the selected video stream, in its actual timebase."""
    import av

    with av.open(str(media)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream: {media}")
        stream = container.streams.video[0]
        start = float((stream.start_time or 0) * stream.time_base)
        duration = float(stream.duration * stream.time_base) if stream.duration is not None else None
        evidence = "stream_duration"
        if duration is None:
            stamp = stream.metadata.get("DURATION") or stream.metadata.get("DURATION-eng")
            if stamp and re.fullmatch(r"\d+:\d+:\d+(?:\.\d+)?", stamp):
                hours, minutes, seconds = stamp.split(":")
                duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
                evidence = "stream_duration_tag"
        if duration is None:
            # Inspect only the tail's packets, not a full decode or guessed audio duration.
            if container.duration is None:
                raise ValueError(f"Unknown video bounds: {media}")
            tail_s = 5.0
            ends: list[float] = []
            while not ends:
                position = max(0, int(container.duration - tail_s * av.time_base))
                try:
                    container.seek(position, backward=True)
                    ends = [float((packet.pts + (packet.duration or 0)) * packet.time_base)
                            for packet in container.demux(stream) if packet.pts is not None]
                except FFmpegError:
                    if position == 0:
                        raise
                    ends = []
                if position == 0:
                    break
                tail_s *= 2
            if not ends:
                raise ValueError(f"No timed tail video packets: {media}")
            duration = max(ends) - start
            evidence = "tail_packet_timestamps"
        if not math.isfinite(start) or not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid video bounds: {media}")
        return {"video_start_s": start, "video_end_s": start + duration,
                "video_time_base": str(stream.time_base), "video_bound_evidence": evidence}


def discover_episodes(
    root: Path, episodes_per_season: int = 0, seed: int = 20261214,
) -> list[dict[str, Any]]:
    """Prefer prepared verification runs; deduplicate original media+time window."""
    locations: list[tuple[Path, str, str, str, str]] = []
    for season in (47, 48, 50, 51, 1, 2, 20, 49):
        names = {47: "STT_Survivor.S47.1080p", 49: "STT_Survivor.S49.1080p.WEB.x264-LOL",
                 48: "STT_Season_48", 50: "STT_Season_50", 51: "STT_Season_51"}
        folder = names.get(season, f"STT_Season {season}")
        split = "dev" if season in (47, 48, 50, 51) else "eval"
        locations.append((root / "Survivor" / folder, "Survivor", split,
                          f"survivor_{split}", f"S{season:02}"))
    for folder, show, family in (
        ("Amazing_Race_S01", "Amazing Race", "race"),
        ("Death_Note", "Death Note", "death_note"),
        ("Superman_Doomsday_2007", "Superman Doomsday", "superman"),
    ):
        for run in ("exp_m7_wave5_verify", "STT_listen_2026-12-02_m6"):
            locations.append((root / run / folder, show, "eval", family, "S01" if family != "superman" else "2007"))
    seen: set[tuple[str, float, Any]] = set()
    seen_episodes: set[tuple[str, str, str]] = set()
    episodes = []
    for location, show, split, family, season in locations:
        recorded_names = _recorded_speaker_names(location)
        for path in sorted(location.glob("*/subs.en.json")):
            episode = path.parent
            if not (episode / "source.json").is_file() or not (episode / "audio.wav").is_file():
                continue
            source = json.loads((episode / "source.json").read_text(encoding="utf-8"))
            media = Path(source["media"])
            identity = (str(media.resolve()), float(source.get("start") or 0), source.get("duration"))
            if identity in seen or not media.is_file():
                continue
            episode_match = re.search(r"S\d{1,2}E(\d{1,3})", media.name, re.I)
            if family == "death_note":
                episode_match = re.search(r" - (\d{2})\b", media.name)
            episode_number = episode_match.group(1).lstrip("0") if episode_match else media.stem.casefold()
            semantic_identity = (show, season, episode_number)
            if semantic_identity in seen_episodes:
                continue
            if family == "death_note" and not re.search(r" - 0[12]\b", episode.name):
                continue
            info = sf.info(episode / "audio.wav")
            if info.samplerate != RATE or info.channels != 1 or info.subtype != "PCM_16":
                raise ValueError(f"Expected 16 kHz mono PCM16: {episode / 'audio.wav'}")
            seen.add(identity)
            seen_episodes.add(semantic_identity)
            episodes.append({
                "path": str(episode), "episode": str(media.resolve()), "show": show,
                "split": split, "family": family, "season": season, "source": source,
                "duration_s": info.duration, "sample_rate": info.samplerate, "channels": info.channels,
                "recorded_speaker_names": {speaker: name for (ep, speaker), name in recorded_names.items()
                                           if ep == episode.name},
            })
    if episodes_per_season < 0:
        raise ValueError("episodes_per_season must be nonnegative")
    if episodes_per_season:
        seasons: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for episode in episodes:
            seasons[(episode["show"], episode["season"])].append(episode)
        sampled = []
        for identity, pool in seasons.items():
            pool.sort(key=lambda ep: ep["episode"])
            count = min(episodes_per_season, len(pool))
            rng = random.Random(f"{seed}:{identity}")
            sampled.extend(pool[rng.randrange(k * len(pool) // count, (k + 1) * len(pool) // count)]
                           for k in range(count))
        return sampled
    return episodes


def speaker_identity(cue: Mapping[str, Any], episode: Mapping[str, Any]) -> str:
    """Named identities span episodes; person IDs span a season; anonymous IDs do not."""
    recorded = episode.get("recorded_speaker_names", {}).get(str(cue.get("speaker")))
    if recorded:
        return f"name:{str(recorded).casefold()}"
    name = str(cue.get("speaker_name") or "").strip()
    if name and not re.fullmatch(r"(?:S\d+|unknown|speaker.*|неизвестн.*)", name, re.I):
        return f"name:{name.casefold()}"
    if cue.get("person_id"):
        return f"person:{episode['season']}:{cue['person_id']}"
    return f"episode:{episode['episode']}:{cue.get('speaker') or 'missing'}"


def _sdh_descriptions(
    subtitles: Sequence[Mapping[str, Any]], eligible: Sequence[int], sdh: Sequence[Mapping[str, Any]],
) -> dict[int, str]:
    """Bisect start/prefix-max-end indexes; retain nested intervals and SRT order."""
    ordered = sorted(enumerate(sdh), key=lambda pair: (pair[1]["start_s"], pair[0]))
    starts = [row["start_s"] for _, row in ordered]
    max_ends = list(np.maximum.accumulate([row["end_s"] for _, row in ordered]))
    descriptions = {}
    for i in eligible:
        start, end = subtitles[i]["start"] / 1000, subtitles[i]["end"] / 1000
        lo, hi = bisect_right(max_ends, start), bisect_left(starts, end)
        matches = sorted((index, row) for index, row in ordered[lo:hi] if row["end_s"] > start)
        descriptions[i] = " ".join(descriptor_text(row["text"]) for _, row in matches)
    return descriptions


def _collect_task(task: tuple[Mapping[str, Any], int, int]) -> list[dict[str, Any]]:
    episode, seed, per_episode = task
    return _collect_candidates_serial([episode], seed, per_episode=per_episode)


def collect_candidates(
    episodes: Sequence[Mapping[str, Any]], seed: int, *, per_episode: int = 100,
    jobs: int = min(8, os.cpu_count() or 1),
) -> list[dict[str, Any]]:
    """Parallel episode-local CPU measurements with fixed input-order aggregation."""
    if jobs < 1 or per_episode < 1:
        raise ValueError("jobs and per_episode must be positive")
    tasks = [(episode, seed, per_episode) for episode in episodes]
    if jobs == 1:
        return [row for task in tasks for row in _collect_task(task)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return [row for rows in pool.map(_collect_task, tasks) for row in rows]


def _collect_candidates_serial(
    episodes: Sequence[Mapping[str, Any]], seed: int, *, per_episode: int = 100,
) -> list[dict[str, Any]]:
    """Measure bounded short snippets, plus at most eight reference cues per speaker.

    No full-episode signal analysis: uniform snippets and text/SDH candidates
    are measured with short seeks. Baselines include OTHER snippets of the same
    episode only. Japanese text is left intact, not translated or keyword-guessed.
    """
    all_rows: list[dict[str, Any]] = []
    for episode in episodes:
        rng = random.Random(f"{seed}:{episode['episode']}:{episode['source'].get('start') or 0}")
        directory = Path(str(episode["path"]))
        source = episode["source"]
        offset = float(source.get("start") or 0)
        subtitles = json.loads((directory / "subs.en.json").read_text(encoding="utf-8"))
        translated = {int(c["index"]): _text(c) for c in
                      json.loads((directory / "subs.ru.json").read_text(encoding="utf-8"))} \
            if (directory / "subs.ru.json").is_file() else {}
        sdh = parse_srt(directory / "subs.source.en.srt")
        eligible = [i for i, cue in enumerate(subtitles)
                    if cue.get("speaker") and not cue.get("ocr")
                    and 0.12 <= (cue["end"] - cue["start"]) / 1000 <= 12
                    and cue["start"] / 1000 >= offset
                    and cue["end"] / 1000 - offset <= episode["duration_s"]]
        descriptions = _sdh_descriptions(subtitles, eligible, sdh)
        special = [i for i in eligible if phrase_key(_text(subtitles[i]))
                   or COVERED_SDH.search(descriptions[i]) or EXTRA.search(descriptions[i])
                   or tokens(_text(subtitles[i])) & FALSE_FRIEND_WORDS]
        rng.shuffle(special)
        # Include every exact short-phrase/covered SDH candidate, not just a text-biased head.
        mandatory = {i for i in eligible if phrase_key(_text(subtitles[i]))
                     or COVERED_SDH.search(descriptions[i])}
        sampled = set(rng.sample(eligible, min(per_episode, len(eligible))))
        sampled.update(special[:per_episode])
        sampled.update(mandatory)
        by_speaker: dict[str, list[int]] = defaultdict(list)
        for i in eligible:
            if not subtitles[i].get("overlap"):
                by_speaker[str(subtitles[i]["speaker"])].append(i)
        baseline_ids: set[int] = set()
        for speaker in sorted({str(subtitles[i]["speaker"]) for i in sampled}):
            pool = by_speaker[speaker]
            baseline_ids.update(pool[round(k * (len(pool) - 1) / 7)] for k in range(8) if pool)
        for i in sorted(sampled | baseline_ids):
            cue = subtitles[i]
            start_s, end_s = cue["start"] / 1000 - offset, cue["end"] / 1000 - offset
            identifier = f"{episode['episode']}@{offset}:{cue['index']}"
            acoustics = extract_cue_acoustics(directory / "audio.wav", start_s, end_s)
            row = {
                **cue, "id": identifier, "cue": int(cue["index"]), "show": episode["show"],
                "split": episode["split"], "family": episode["family"], "season": episode["season"],
                "episode": episode["episode"], "source_dir": str(directory), "source": dict(source),
                "start_s": start_s, "end_s": end_s, "duration_s": episode["duration_s"],
                "text": _text(cue), "text_ru": translated.get(int(cue["index"]), ""),
                "sdh": descriptions[i], "acoustics": acoustics,
                "base_guards": detect_base_guards(cue, acoustics["snr_db"], acoustics["speech_s"]),
                "speaker_identity": speaker_identity(cue, episode),
                "previous_text": _text(subtitles[i - 1]) if i else "",
                "next_text": _text(subtitles[i + 1]) if i + 1 < len(subtitles) else "",
                "candidate": i in sampled,
            }
            all_rows.append(row)
    baselines = compute_speaker_baselines(all_rows)
    for row in all_rows:
        row["baseline"] = baselines[row["id"]]
    return [row for row in all_rows if row["candidate"]]


def _z(row: Mapping[str, Any], name: str) -> float | None:
    value = row["baseline"].get(name)
    return float(value) if value is not None and math.isfinite(float(value)) else None


def is_calm(row: Mapping[str, Any]) -> bool:
    """Close to the speaker baseline, NOT a claim of emotionally neutral speech."""
    zs = [_z(row, name) for name in ("z_f0", "z_rms", "z_tilt")]
    return (not row["base_guards"] and all(v is not None and abs(v) <= 0.8 for v in zs)
            and row["acoustics"].get("pitch_reliable")
            and row["acoustics"].get("pitch_range_st") is not None
            and row["acoustics"]["pitch_range_st"] <= 6
            and not has_emotion_sdh(row["sdh"]) and not EXTRA.search(descriptor_text(row["sdh"])))


def pair_calm(row: Mapping[str, Any]) -> bool:
    """Positive low-arousal delivery evidence, not the stricter false-friend rule.

    Require >=.18 s covered speech / 12 energy frames, RMS within .8 robust
    standard deviations, no noise/overlap/caption, no emotion SDH, and no measured
    wide pitch (>6 st). Use close reliable F0 (<=1 z) when available. Without
    usable F0, require BOTH close measured brightness (<=.8 z) and voicing
    (<=1 z), with at least five voiced frames. Missing signals never pass alone.
    A generic too_short guard remains reported but is not a pair veto.
    """
    a = row["acoustics"]
    zr, zf = _z(row, "z_rms"), _z(row, "z_f0")
    if (set(row["base_guards"]) - {"too_short"} or a.get("snr_db", 0) < 6
            or a.get("rms_db") is None
            or zr is None or abs(zr) > 0.8
            or a.get("speech_s", 0) < 0.18 or a.get("active_frames", 0) < 12
            or has_emotion_sdh(row["sdh"]) or EXTRA.search(descriptor_text(row["sdh"]))
            or (a.get("pitch_range_st") is not None and a["pitch_range_st"] > 6)):
        return False
    if a.get("pitch_reliable") and (a.get("f0_median_hz") or 0) > 0:
        if zf is not None:
            return abs(zf) <= 1.0
        reference = row["baseline"].get("features", {}).get("f0_median_st")
        if reference and reference["scale"] <= 4:
            # A rejected octave-sized shift is contrary evidence, not "missing
            # pitch" that can be replaced by a quiet spectral measurement.
            st = 12 * math.log2(a["f0_median_hz"] / 100)
            return abs(st - reference["median"]) <= reference["scale"]
    zt, zv = _z(row, "z_tilt"), _z(row, "z_voiced")
    return (a.get("tilt_db") is not None and a.get("voicing_fraction") is not None
            and zt is not None and abs(zt) <= 0.8 and zv is not None and abs(zv) <= 1
            and a.get("voiced_frames", 0) >= 5)


def pair_high(row: Mapping[str, Any]) -> bool:
    """Measured expressive contrast, allowing sufficiently evidenced short words."""
    a = row["acoustics"]
    return (not (set(row["base_guards"]) - {"too_short"})
            and a.get("snr_db", 0) >= 6
            and a.get("rms_db") is not None
            and a.get("speech_s", 0) >= 0.18 and a.get("active_frames", 0) >= 12
            and (any(v is not None and v >= 1.8 for v in (_z(row, "z_f0"), _z(row, "z_rms")))
                 or (a.get("pitch_reliable") and (a.get("pitch_range_st") or 0) >= 8)))


def control_subtypes(row: Mapping[str, Any]) -> list[str]:
    """Evidence labels, not asserted neutral emotions or inferred scene types."""
    found = [g for g in ("overlap", "noise", "too_short") if g in row["base_guards"]]
    if is_calm(row):
        found.append("calm_baseline")
        if row.get("confessional") or row.get("scene_type") == "confessional":
            found.append("confessional")
        if (re.search(r"voiceover|narrat", descriptor_text(row["sdh"]), re.I)
                or row.get("scene_type") == "narration"):
            found.append("narration")
    # A descriptor establishes distance, not emotion. Raised RMS + close F0,
    # narrow measured range and clean signal support a neutral+shout PROXY.
    a = row["acoustics"]
    if (not row["base_guards"] and re.search(
            r"\b(?:calling from afar|calling in distance|distant shouting|calling out)\b",
            descriptor_text(row["sdh"]), re.I)
            and _z(row, "z_rms") is not None and _z(row, "z_rms") >= 1.8
            and _z(row, "z_f0") is not None and abs(_z(row, "z_f0")) <= 1
            and a.get("pitch_reliable") and a.get("pitch_range_st") is not None
            and a["pitch_range_st"] <= 6
            and not (tokens(row["text"] + " " + row["sdh"])
                     & (EMOTION_WORDS - {"shout", "shouts", "shouting"}))):
        found.append("distant_callout_neutral_shout_proxy")
    return found


def is_high(row: Mapping[str, Any]) -> bool:
    """Strong speaker-relative level/pitch or wide reliable pitch range."""
    a = row["acoustics"]
    return (not row["base_guards"] and (
        any(v is not None and abs(v) >= 1.8 for v in (_z(row, "z_f0"), _z(row, "z_rms")))
        or (a.get("pitch_reliable") and float(a.get("pitch_range_st") or 0) >= 8)
    ))


def bucket_eligibility(row: Mapping[str, Any]) -> list[str]:
    """Fixed auditable predicates; do not relax these to fill quotas."""
    zf, zr = _z(row, "z_f0"), _z(row, "z_rms")
    zt, zv = _z(row, "z_tilt"), _z(row, "z_voiced")
    a = row["acoustics"]
    rise = zf is not None and zr is not None and zf >= 1.3 and max(zr, zt or 0) >= 0.8
    hush = zr is not None and zr <= -1.3 and min(zt or 0, zv or 0) <= -0.8 and a["snr_db"] >= 12
    clean = not row["base_guards"]
    word_set = tokens(row["text"] + " " + row["sdh"])
    buckets = []
    if clean and (rise or hush or COVERED_SDH.search(row["sdh"])):
        buckets.append("clear_covered")
    if is_high(row) and not (word_set & EMOTION_WORDS) and not has_emotion_sdh(row["sdh"]):
        buckets.append("keyword_free")
    if is_calm(row) and tokens(row["text"]) & FALSE_FRIEND_WORDS:
        buckets.append("false_friends")
    if clean and (EXTRA.search(row["sdh"] + " " + row["text"])
                  or (row["family"] == "death_note" and is_high(row))):
        buckets.append("extra_cues")
    if control_subtypes(row):
        buckets.append("hard_controls")
    return buckets


class InfeasibleSelection(ValueError):
    """Exact benchmark requirements could not all be satisfied."""


def select_clips(
    candidates: Sequence[dict[str, Any]], seed: int, *, stats: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Exact binary selection with scipy's CPU HiGHS solver, seed-based tie breaks.

    Three pair variables each consume a calm/high pair of the SAME whole phrase;
    pair contexts must differ (episode, speaker or >=30 seconds). No clip can
    enter twice. Show balance is optimized jointly, never by relaxing a bucket,
    the two-per-real-speaker cap, or two controls per available show.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    if len({r["id"] for r in candidates}) != len(candidates):
        raise ValueError("Duplicate candidate source cue")
    rng = random.Random(seed)
    rows = sorted(candidates, key=lambda r: r["id"])
    options: list[tuple[str, tuple[int, ...]]] = []
    for i, row in enumerate(rows):
        options.extend((bucket, (i,)) for bucket in bucket_eligibility(row))
    by_phrase: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        phrase = phrase_key(row["text"])
        if phrase:
            by_phrase[phrase].append(i)
    for phrase in sorted(by_phrase):
        ids = by_phrase[phrase]
        calm = [i for i in ids if pair_calm(rows[i])]
        high = [i for i in ids if pair_high(rows[i])]
        pairs = [(a, b) for a in calm for b in high if a != b and (
            rows[a]["episode"] != rows[b]["episode"]
            or rows[a]["speaker_identity"] != rows[b]["speaker_identity"]
            or abs(rows[a]["start_s"] - rows[b]["start_s"]) >= 30)]
        rng.shuffle(pairs)
        options.extend(("same_words_pairs", pair) for pair in pairs)
    availability = Counter(bucket for bucket, _ in options)
    if stats is not None:
        stats.update(solver_options=len(options), solver_bucket_options=dict(availability))
    if any(availability[bucket] < (3 if bucket == "same_words_pairs" else count)
           for bucket, count in BUCKET_COUNTS.items()):
        raise InfeasibleSelection(f"Insufficient strict bucket candidates: {dict(availability)}")
    # Sparse linear constraints indexed by semantic keys.
    coefficients: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
    for j, (bucket, ids) in enumerate(options):
        coefficients[("bucket", bucket)][j] = len(ids)
        for i in ids:
            row = rows[i]
            for key in (("cue", row["id"]), ("speaker", f"{row['show']}:{row['speaker_identity']}"),
                        ("family", row["family"]), ("show", row["show"])):
                coefficients[key][j] = coefficients[key].get(j, 0) + 1
            if control_subtypes(row):
                key = ("control", row["show"])
                coefficients[key][j] = coefficients[key].get(j, 0) + 1
    shows = sorted({row["show"] for row in rows})
    for show in shows:
        coefficients[("control", show)]  # An empty impossible row must not disappear.
    for family in SOURCE_TARGETS:
        coefficients[("family", family)]
    n = len(options)
    objectives = [
        rng.random() * 0.001 + (sum("too_short" in rows[i]["base_guards"] for i in ids) * 0.005
                                if bucket == "same_words_pairs" else 0)
        for bucket, ids in options
    ]
    # Small rewards prefer distinct phrases and diverse hard-control subtypes,
    # without making diversity an extra feasibility condition.
    preferences: dict[tuple[str, str], list[int]] = defaultdict(list)
    for j, (bucket, ids) in enumerate(options):
        if bucket == "same_words_pairs":
            preferences[("preference", f"phrase:{phrase_key(rows[ids[0]]['text'])}")].append(j)
        if bucket == "hard_controls":
            for subtype in control_subtypes(rows[ids[0]]):
                preferences[("preference", f"control:{subtype}")].append(j)
    for key, indexes in preferences.items():
        column = len(objectives)
        objectives.append(-0.02)
        coefficients[key] = {**{j: -1 for j in indexes}, column: 1}
    lower: list[float] = []
    upper: list[float] = []
    matrix_rows: list[int] = []
    matrix_cols: list[int] = []
    matrix_values: list[float] = []
    for key, entries in coefficients.items():
        kind, label = key
        index = len(lower)
        lo, hi = -np.inf, np.inf
        if kind == "bucket":
            lo = hi = BUCKET_COUNTS[label]
        elif kind in ("cue", "speaker"):
            hi = 1 if kind == "cue" else 2
        elif kind == "control":
            # Require two whenever at least two distinct qualifying cues exist.
            available = {i for i, row in enumerate(rows)
                         if row["show"] == label and control_subtypes(row)}
            lo = min(2, len(available))
        elif kind == "show":
            lo = 1
        elif kind == "preference":
            hi = 0
        elif kind == "family":
            lo = hi = SOURCE_TARGETS[label]
            # Penalized signed slack: exact targets if jointly feasible, nearest otherwise.
            for sign in (-1, 1):
                column = len(objectives)
                objectives.append(1.0)
                entries[column] = sign
        for column, value in entries.items():
            matrix_rows.append(index)
            matrix_cols.append(column)
            matrix_values.append(value)
        lower.append(lo)
        upper.append(hi)
    matrix = coo_matrix((matrix_values, (matrix_rows, matrix_cols)),
                        shape=(len(lower), len(objectives))).tocsc()
    if stats is not None:
        stats.update(solver_variables=len(objectives), solver_constraints=len(lower))
    result = milp(
        np.asarray(objectives), integrality=np.ones(len(objectives)),
        bounds=Bounds(np.zeros(len(objectives)),
                      np.r_[np.ones(n + len(preferences)), np.full(len(objectives) - n - len(preferences), 40)]),
        constraints=LinearConstraint(matrix, lower, upper), options={"time_limit": 60},
    )
    if not result.success:
        raise InfeasibleSelection(
            f"Exact bucket/cap/control/pair constraints infeasible or unproven: {result.message}; "
            f"availability={dict(availability)}",
        )
    selected = []
    pair_number = 0
    for j, (bucket, ids) in enumerate(options):
        if result.x[j] > 0.5:
            if len(ids) == 2:
                pair_number += 1
            for i in ids:
                selected.append({**rows[i], "bucket": bucket,
                                 "pair_id": f"p{pair_number}" if len(ids) == 2 else None})
    validate_selection(selected, candidates=rows)
    return selected


def validate_selection(
    rows: Sequence[Mapping[str, Any]], *, candidates: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Independent post-solver checks: errors cannot be certified as a pack."""
    if len(rows) != 40 or len({r["id"] for r in rows}) != 40:
        raise InfeasibleSelection("Need exactly 40 unique source cues")
    if Counter(r["bucket"] for r in rows) != Counter(BUCKET_COUNTS):
        raise InfeasibleSelection("Wrong bucket counts")
    caps = Counter((r["show"], r["speaker_identity"]) for r in rows)
    if max(caps.values()) > 2:
        raise InfeasibleSelection("Speaker cap exceeded")
    pair_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["bucket"] == "same_words_pairs":
            pair_rows[str(row["pair_id"])].append(row)
        elif row["bucket"] not in bucket_eligibility(row):
            raise InfeasibleSelection("Bucket predicate violated")
        if row.get("historical_reference") and row["split"] != "dev":
            raise InfeasibleSelection("Historical references must be dev-only")
    if len(pair_rows) != 3:
        raise InfeasibleSelection("Need three whole-phrase pairs")
    for pair in pair_rows.values():
        if (len(pair) != 2 or not phrase_key(pair[0]["text"])
                or phrase_key(pair[0]["text"]) != phrase_key(pair[1]["text"])
                or not any(pair_calm(r) for r in pair) or not any(pair_high(r) for r in pair)
                or (pair[0]["episode"] == pair[1]["episode"]
                    and pair[0]["speaker_identity"] == pair[1]["speaker_identity"]
                    and abs(pair[0]["start_s"] - pair[1]["start_s"]) < 30)):
            raise InfeasibleSelection("Invalid calm/high whole-phrase pair")
    if candidates is not None:
        for show in {r["show"] for r in candidates}:
            available = {r["id"] for r in candidates if r["show"] == show and control_subtypes(r)}
            actual = sum(r["show"] == show and bool(control_subtypes(r)) for r in rows)
            if actual < min(2, len(available)):
                raise InfeasibleSelection(f"Control minimum not met for {show}")
            if any(r["show"] == show and bucket_eligibility(r) for r in candidates) \
                    and not any(r["show"] == show for r in rows):
                raise InfeasibleSelection(f"Available show omitted: {show}")


def add_repeats(selected: Sequence[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Fresh public IDs and paths even for repeats; linkage is private key-only."""
    validate_selection(selected)
    rng = random.Random(seed)
    ordered = sorted(selected, key=lambda row: row["id"])
    entries = [{"row": row, "repeat_source": None} for row in ordered]
    for bucket in REPEAT_BUCKETS:
        row = rng.choice([r for r in ordered if r["bucket"] == bucket])
        entries.append({"row": row, "repeat_source": row["id"]})
    for _ in range(1000):
        rng.shuffle(entries)
        positions = {entry["row"]["id"]: i for i, entry in enumerate(entries)
                     if entry["repeat_source"] is None}
        if all(abs(i - positions[entry["repeat_source"]]) >= 8
               for i, entry in enumerate(entries) if entry["repeat_source"] is not None):
            break
    else:
        raise InfeasibleSelection("Could not place all repeats at least 8 positions apart")
    original_ids = {entry["row"]["id"]: f"c{i:02}" for i, entry in enumerate(entries, 1)
                    if entry["repeat_source"] is None}
    result = [{"gid": f"c{i:02}", "row": entry["row"],
               "repeat_of": original_ids[entry["repeat_source"]] if entry["repeat_source"] else None}
              for i, entry in enumerate(entries, 1)]
    verify_key_spacing(result)
    return result


def verify_key_spacing(entries_or_key: Sequence[Mapping[str, Any]] | Mapping[str, Any]) -> None:
    """Validate every repeat pair by actual list/key order, not lexical ID distance."""
    entries = ([{"gid": gid, **item} for gid, item in entries_or_key["items"].items()]
               if isinstance(entries_or_key, Mapping) else list(entries_or_key))
    positions = {entry["gid"]: i for i, entry in enumerate(entries)}
    if len(positions) != len(entries):
        raise ValueError("Duplicate repeat IDs")
    linked: dict[str, list[int]] = defaultdict(list)
    for i, entry in enumerate(entries):
        original = entry.get("repeat_of")
        if original is None:
            continue
        if original not in positions or entries[positions[original]].get("repeat_of") is not None:
            raise ValueError("Repeat must reference an existing original")
        linked[original].append(i)
    for original, repeats in linked.items():
        positions_for_source = sorted([positions[original], *repeats])
        if any(b - a < 8 for a, b in zip(positions_for_source, positions_for_source[1:])):
            raise ValueError(f"Repeat spacing must be at least 8 positions: {original}")


def sample_windows(row: Mapping[str, Any]) -> dict[str, Any]:
    start, end = (int(round(float(row[k]) * RATE)) for k in ("start_s", "end_s"))
    length = int(round(float(row["duration_s"]) * RATE))
    if not 0 <= start < end <= length:
        raise ValueError("Invalid exact sample window")
    origin = float(row.get("source", {}).get("start") or 0)
    earliest = max(0, math.ceil((float(row.get("video_start_s", origin)) - origin) * RATE - 1e-8))
    latest = min(length, math.floor((float(row.get("video_end_s", origin + length / RATE))
                                    - origin) * RATE + 1e-8))
    if start < earliest or end > latest:
        raise ValueError("Target exceeds available video presentation bounds")
    lo, hi = max(earliest, start - 27_200), min(latest, end + 27_200)
    return {"context_samples": [lo, hi], "target_samples": [start, end],
            "target_window": {"start_s": (start - lo) / RATE, "end_s": (end - lo) / RATE}}


def _fractional_pcm_alignment(actual: np.ndarray, expected: np.ndarray) -> tuple[float, float]:
    """Resolve seek-reset resampler phase at 1/16 sample within the same 10 ms bound.

    For 22050->16000 Hz, restarting on an AAC frame can change fractional phase
    versus full-episode decoding. Band-limited interpolation aligns clocks; it
    does not change the .97 provenance threshold or permit larger offsets.
    """
    from scipy.signal import correlate, correlation_lags, resample_poly

    x, y = resample_poly(actual, 16, 1), resample_poly(expected, 16, 1)
    cross = correlate(x - x.mean(), y - y.mean(), mode="full", method="fft")
    lags = correlation_lags(len(x), len(y))
    allowed = np.flatnonzero(abs(lags) <= 160 * 16)
    lag = int(lags[allowed[np.argmax(cross[allowed])]])
    a = x[max(0, lag):min(len(x), len(x) + lag)]
    b = y[max(0, -lag):min(len(y), len(y) - lag)]
    return float(np.corrcoef(a, b)[0, 1]), lag / 16


def verify_source_audio(row: Mapping[str, Any]) -> dict[str, Any]:
    """Identify the episode WAV's track by a short PCM comparison, never by default.

    Only audio is decoded, on CPU. A <=10 ms lag allows decoder seek rounding.
    Correlation >=.97 is a provenance check, not a guarantee about every sample
    or subtitle accuracy. Multiple matching tracks remain explicitly ambiguous.
    The eventual mux ALWAYS uses episode WAV, not any of these container tracks.
    """
    import av
    from scipy.signal import correlate, correlation_lags

    source = row["source"]
    with av.open(str(source["media"])) as container:
        streams = [{"position": pos, "index": stream.index,
                    "language": stream.metadata.get("language", "und"),
                    "codec": stream.codec_context.name, "sample_rate": stream.codec_context.sample_rate}
                   for pos, stream in enumerate(container.streams.audio)]
    if not streams:
        raise ValueError(f"No source audio streams: {source['media']}")
    probe_start = max(0.0, float(row["start_s"]) - 0.1)
    duration = min(2.0, float(row["duration_s"]) - probe_start)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid source audio probe duration")
    requested_samples = int(round(duration * RATE))
    with sf.SoundFile(Path(row["source_dir"]) / "audio.wav") as handle:
        handle.seek(int(round(probe_start * RATE)))
        expected = handle.read(requested_samples, dtype="float32")
    matches = []
    comparisons = []
    for stream in streams:
        # Explicitly evaluate the recorded stream, or ALL streams if it was not recorded.
        if source.get("audio_stream") is not None and stream["position"] != int(source["audio_stream"]):
            continue
        # Matroska often indexes video, not DTS audio: audio-stream seek can
        # scan/decode from episode start. Global seek uses the video index,
        # while decoding ONLY audio. Keep the first frame's presentation clock
        # plus continuous resampler samples; per-packet millisecond timestamps
        # are too coarse to place individual 16 kHz samples.
        first = int(round((float(source.get("start") or 0) + probe_start) * RATE))
        parts = []
        decoded = 0
        origin = None
        with av.open(str(source["media"])) as container:
            container.seek(int(max(0, first / RATE - 0.5) * av.time_base), backward=True)
            audio_stream = container.streams.audio[stream["position"]]
            resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
            for frame in container.decode(audio_stream):
                if origin is None:
                    origin = int(round((frame.time or 0) * RATE))
                for converted in resampler.resample(frame):
                    parts.append(converted.to_ndarray().reshape(-1))
                    decoded += converted.samples
                if origin + decoded >= first + len(expected):
                    break
                if decoded > 30 * RATE:
                    raise ValueError(f"Source probe seek exceeded 30 seconds: {source['media']}")
            for converted in resampler.resample(None):
                parts.append(converted.to_ndarray().reshape(-1))
        if origin is None or origin > first or not parts:
            comparisons.append({**stream, "failure_reasons": ["insufficient_data"],
                                "samples": 0, "requested_samples": requested_samples,
                                "detail": "No decoded samples covering the requested probe start"})
            continue
        actual = np.concatenate(parts)[first - origin:first - origin + len(expected)]
        n = min(len(actual), len(expected))
        x, y = actual[:n].astype(float), expected[:n].astype(float)
        minimum_samples = max(1600, math.ceil(requested_samples / 2))
        if n < minimum_samples:
            comparisons.append({**stream, "failure_reasons": ["insufficient_data"], "samples": n,
                                "requested_samples": requested_samples, "minimum_samples": minimum_samples})
            continue
        if min(float(np.std(x)), float(np.std(y))) < 1e-5:
            comparisons.append({**stream, "failure_reasons": ["insufficient_data"], "samples": n,
                                "requested_samples": requested_samples, "detail": "Near-silent probe"})
            continue
        correlation = correlate(x - x.mean(), y - y.mean(), mode="full", method="fft")
        lags = correlation_lags(n, n)
        allowed = np.flatnonzero(abs(lags) <= 8000)
        lag = int(lags[allowed[np.argmax(correlation[allowed])]])
        a = x[max(0, lag):min(n, n + lag)]
        b = y[max(0, -lag):min(n, n - lag)]
        score = float(np.corrcoef(a, b)[0, 1])
        integer_score = score
        alignment = "integer_sample"
        if math.isfinite(score) and score < 0.97 and abs(lag) <= 160:
            fractional_score, fractional_lag = _fractional_pcm_alignment(x, y)
            if math.isfinite(fractional_score) and fractional_score > score:
                score, lag = fractional_score, fractional_lag
                alignment = "fractional_1/16_sample_resampler_phase"
        half_lags = []
        for begin, finish in ((0, n // 2), (n // 2, n)):
            xx, yy = x[begin:finish], y[begin:finish]
            local = correlate(xx - xx.mean(), yy - yy.mean(), mode="full", method="fft")
            local_lags = correlation_lags(len(xx), len(yy))
            allowed_local = np.flatnonzero(abs(local_lags) <= 8000)
            half_lags.append(int(local_lags[allowed_local[np.argmax(local[allowed_local])]]))
        drift = half_lags[1] - half_lags[0]
        failures = []
        if abs(lag) > 160:
            failures.append("excessive_delay")
        if not math.isfinite(score) or score < 0.97:
            failures.append("poor_correlation")
        if len(a) < math.ceil(requested_samples / 2):
            failures.append("insufficient_data")
        comparisons.append({**stream, "pcm_correlation": score if math.isfinite(score) else None,
                               "lag_samples": lag, "samples": len(a), "half_lags_samples": half_lags,
                               "drift_samples": drift, "integer_pcm_correlation": integer_score,
                               "alignment": alignment, "failure_reasons": failures})
        if (math.isfinite(score) and score >= 0.97 and abs(lag) <= 160
                and len(a) >= math.ceil(requested_samples / 2)):
            matches.append({**stream, "pcm_correlation": score, "lag_samples": lag,
                              "samples": len(a), "half_lags_samples": half_lags, "drift_samples": drift,
                              "integer_pcm_correlation": integer_score, "alignment": alignment,
                             "decoded_from_s": origin / RATE, "decoded_samples": decoded,
                            "seek": "global_video_index_audio_decode_only"})
    if not matches:
        raise ValueError(
            f"Episode WAV does not verify against recorded/source audio tracks: {row['source_dir']}; "
            f"required correlation >=0.97, allowed absolute lag <=160 samples / 10 ms, "
            f"decoded samples >=1600 and aligned samples >=50% of requested probe ({requested_samples} samples); "
            f"probe={probe_start:.6f}s, comparisons={comparisons}",
        )
    expected_languages = {"ja"} if row["family"] == "death_note" else {"en"}
    known = {normalize_lang(str(match["language"])) for match in matches} - {"und", "", "unk", None}
    if known and not known <= expected_languages:
        raise ValueError(f"Unexpected source language for {row['family']}: {sorted(known)}")
    return {"probe_start_s": probe_start, "probe_duration_s": len(expected) / RATE, "matches": matches,
            "language_limit": "Unknown language tags are not inferred from PCM; existing subtitles remain unverified"}


def build_manifests(
    selected: Sequence[dict[str, Any]], seed: int, *, episodes_per_season: int = 0, per_episode: int = 100,
) -> tuple[dict[str, Any], dict[str, Any]]:
    public: dict[str, Any] = {
        "schema": "blind_pack/1", "mode": "label", "label_config": build_phase1_label_config(), "groups": [],
    }
    key: dict[str, Any] = {
        "schema": "blind_key/1", "decode_mode": "gold", "seed": seed,
        "episodes_per_season": episodes_per_season, "per_episode": per_episode, "items": {},
    }
    for number, entry in enumerate(add_repeats(selected, seed), 1):
        gid, row = entry["gid"], entry["row"]
        window = (row.get("clip_windows") or sample_windows(row))["target_window"]
        public["groups"].append({
            "id": gid, "title": f"Клип {number:02}",
            "hidden_text": {"orig": dialogue_text(row["text"]), "ru": dialogue_text(row.get("text_ru", ""))},
            "target_window": window,
            "video": f"media/{gid}/clip.mp4",
        })
        key["items"][gid] = {"name": row["id"], "bucket": row["bucket"], "show": row["show"],
                             "meta": dict(row)}
        if entry["repeat_of"]:
            key["items"][gid]["repeat_of"] = entry["repeat_of"]
    verify_no_leaks(public, key=key)
    return public, key


def verify_no_leaks(
    manifest: Mapping[str, Any], pack_dir: Path | None = None, *, key: Mapping[str, Any] | None = None,
) -> None:
    """Strict recursive allowlist: no source, bucket, repeat or context metadata.

    Dialogue can intrinsically identify a scene; stripping actual dialogue would
    destroy the annotation task. Hidden dialogue is the ONLY free-text field.
    Files must be fresh canonical paths, not symlinks or shared public URLs.
    """
    if set(manifest) != {"schema", "mode", "label_config", "groups"}:
        raise ValueError("Unexpected public root fields")
    if manifest["schema"] != "blind_pack/1" or manifest["mode"] != "label":
        raise ValueError("Wrong public schema/mode")
    if manifest["label_config"] != build_phase1_label_config():
        raise ValueError("Noncanonical label configuration")
    items = manifest["groups"]
    if not isinstance(items, list) or len(items) != 45:
        raise ValueError("Need 45 public items")
    used: set[str] = set()
    for number, item in enumerate(items, 1):
        gid = f"c{number:02}"
        if not isinstance(item, dict) or set(item) != {
            "id", "title", "hidden_text", "target_window", "video",
        }:
            raise ValueError("Unexpected public item fields")
        if item["id"] != gid or item["title"] != f"Клип {number:02}":
            raise ValueError("Noncanonical blind ID/label")
        hidden = item["hidden_text"]
        if (not isinstance(hidden, dict) or set(hidden) != {"orig", "ru"}
                or any(not isinstance(value, str) or dialogue_text(value) != value or has_emotion_sdh(value)
                       for value in hidden.values())):
            raise ValueError("Hidden text contains SDH or speaker metadata")
        window = item["target_window"]
        if (not isinstance(window, dict) or set(window) != {"start_s", "end_s"}
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in window.values())
                or not 0 <= window["start_s"] < window["end_s"]):
            raise ValueError("Invalid relative target window")
        for field, basename in (("video", "clip.mp4"),):
            expected = f"media/{gid}/{basename}"
            if item[field] != expected or expected in used:
                raise ValueError("Noncanonical/shared public media path")
            used.add(expected)
            if pack_dir is not None:
                path = pack_dir / expected
                if not path.is_file() or path.is_symlink() or any(
                    (pack_dir / parent).is_symlink() for parent in path.relative_to(pack_dir).parents
                    if parent != Path(".")
                ):
                    raise ValueError(f"Missing or aliased public media: {expected}")
                if not path.resolve().is_relative_to(pack_dir.resolve()):
                    raise ValueError("Public media escapes pack")
    if key is not None:
        if list(key["items"]) != [item["id"] for item in items]:
            raise ValueError("Public/key order mismatch")
        verify_key_spacing(key)


def _run_ffmpeg(arguments: Sequence[str]) -> None:
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *arguments],
                   check=True, capture_output=True)


def render_clip(row: Mapping[str, Any], directory: Path) -> dict[str, Any]:
    """Slice exact episode PCM; take ONLY video stream 0 from the original media."""
    windows = row.get("clip_windows") or sample_windows({**row, **video_bounds(row["source"]["media"])})
    directory.mkdir(parents=True, exist_ok=False)
    lo, hi = windows["context_samples"]
    start, end = windows["target_samples"]
    with sf.SoundFile(Path(row["source_dir"]) / "audio.wav") as handle:
        if handle.samplerate != RATE or handle.channels != 1 or handle.subtype != "PCM_16":
            raise ValueError("Expected verified episode PCM16 mono")
        handle.seek(lo)
        pcm = handle.read(hi - lo, dtype="int16")
    sf.write(directory / "clip_context.wav", pcm, RATE, subtype="PCM_16")
    sf.write(directory / "clip_target.wav", pcm[start - lo:end - lo], RATE, subtype="PCM_16")
    source = row["source"]
    origin = float(source.get("start") or 0)
    scale = "scale=w='trunc(iw*min(1,540/ih)/2)*2':h='trunc(ih*min(1,540/ih)/2)*2'"
    _run_ffmpeg([
        "-seek_timestamp", "1", "-ss", str(origin + lo / RATE), "-i", str(source["media"]),
        "-i", str(directory / "clip_context.wav"), "-map", "0:v:0", "-map", "1:a:0",
        "-t", str((hi - lo) / RATE), "-vf", scale, "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "23", "-pix_fmt", "yuv420p", "-threads", "2", "-c:a", "aac", "-ar", "48000",
        "-map_metadata", "-1", "-map_chapters", "-1", "-movflags", "+faststart",
        str(directory / "clip.mp4"),
    ])
    frames = {}
    for name, share in (("start", 0.25), ("mid", 0.5), ("end", 0.75)):
        filename = f"frame_{name}.jpg"
        _run_ffmpeg([
            "-seek_timestamp", "1", "-ss", str(origin + (start + share * (end - start)) / RATE),
            "-i", str(source["media"]), "-map", "0:v:0", "-frames:v", "1",
            "-vf", scale, "-threads", "1", "-map_metadata", "-1", str(directory / filename),
        ])
        frames[name] = str(directory / filename)
    return {**windows, "context": str(directory / "clip_context.wav"),
            "target": str(directory / "clip_target.wav"), "clip_video": str(directory / "clip.mp4"),
            "frames": frames}


def write_pack(
    selected: Sequence[dict[str, Any]], out: Path, seed: int, *,
    episodes_per_season: int = 0, per_episode: int = 100,
) -> None:
    """Future explicit real build only; refuse existing output rather than overwrite."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Output already exists: {out}")
    bounds: dict[str, dict[str, Any]] = {}
    prepared = []
    for row in selected:
        media = str(row["source"]["media"])
        if media not in bounds:
            bounds[media] = video_bounds(media)
        bounded = {**row, **bounds[media]}
        prepared.append({**bounded, "clip_windows": sample_windows(bounded)})
    public, key = build_manifests(prepared, seed, episodes_per_season=episodes_per_season, per_episode=per_episode)
    partial = out.with_name(f".{out.name}.partial-{os.getpid()}")
    partial.mkdir(parents=True, exist_ok=False)
    try:
        rendered: dict[str, Path] = {}
        clips = []
        for entry in add_repeats(prepared, seed):
            gid, row = entry["gid"], entry["row"]
            destination = partial / "media" / gid
            if row["id"] not in rendered:
                render_clip(row, destination)
                rendered[row["id"]] = destination
            else:
                shutil.copytree(rendered[row["id"]], destination)
            final = out.resolve() / "media" / gid
            if not entry["repeat_of"]:
                clips.append({
                    **row, **row["clip_windows"], "gid": gid,
                    "context": str(final / "clip_context.wav"), "target": str(final / "clip_target.wav"),
                    "clip_video": str(final / "clip.mp4"),
                    "frames": {name: str(final / f"frame_{name}.jpg") for name in ("start", "mid", "end")},
                })
        verify_no_leaks(public, partial, key=key)
        for filename, data in (("blind_pack.json", public), ("key.json", key),
                               ("clips.json", {"schema": "emotion_clips/1", "clips": clips})):
            write_text_atomic(partial / filename, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        root = Path(__file__).resolve().parents[1]
        script = (f"#!/bin/sh\nset -eu\ncd {shlex.quote(str(root))}\n"
                  f"exec {shlex.quote(str(root / 'subs_env/bin/python'))} -m ui.blind_listen "
                  f"{shlex.quote(str(out.resolve()))} --port 7880 \"$@\"\n")
        write_text_atomic(partial / "listen.sh", script)
        (partial / "listen.sh").chmod(0o755)
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Output appeared during build: {out}")
        partial.rename(out)
    except BaseException:
        shutil.rmtree(partial)
        raise


def selection_summary(
    selected: Sequence[dict[str, Any]], candidates: Sequence[dict[str, Any]], seed: int,
) -> dict[str, Any]:
    entries = add_repeats(selected, seed)
    controls = [r for r in selected if control_subtypes(r)]
    caps = Counter((r["show"], r["speaker_identity"]) for r in selected)
    return {
        "status": "exact_selection", "unique": len(selected), "total_with_repeats": len(entries),
        "buckets": dict(Counter(r["bucket"] for r in selected)),
        "shows": dict(Counter(r["show"] for r in selected)),
        "families": dict(Counter(r["family"] for r in selected)),
        "buckets_with_repeats": dict(Counter(e["row"]["bucket"] for e in entries)),
        "shows_with_repeats": dict(Counter(e["row"]["show"] for e in entries)),
        "splits": dict(Counter(r["split"] for r in selected)),
        "sources": dict(Counter(
            f"{r['show']} | {r['split']} | {Path(r['episode']).name}" for r in selected)),
        "bucket_show_split": dict(Counter(f"{r['bucket']} | {r['show']} | {r['split']}" for r in selected)),
        "controls_by_show": dict(Counter(r["show"] for r in controls)),
        "control_proxy_reasons": dict(Counter(
            reason for r in controls for reason in control_subtypes(r))),
        "hard_control_subtypes_selected": dict(Counter(
            reason for r in selected if r["bucket"] == "hard_controls" for reason in control_subtypes(r))),
        "hard_control_subtypes_available": dict(Counter(
            subtype for r in candidates for subtype in control_subtypes(r))),
        "hard_control_subtypes_missing": sorted(
            {"narration", "confessional", "distant_callout_neutral_shout_proxy"}
            - {subtype for r in candidates for subtype in control_subtypes(r)}),
        "max_unique_per_speaker": max(caps.values()),
        "speaker_identity_limits": (
            "Existing voice-bank/cast canonical names, then subtitle names/person IDs; anonymous IDs episode-local. "
            "Recorded identities/aliases and diarization can be wrong; not a recognition guarantee."
        ),
        "baseline_pool_sizes": dict(Counter(str(r["baseline"]["pool_size"]) for r in selected)),
        "clear_covered_evidence": dict(Counter(
            "source_sdh" if COVERED_SDH.search(r["sdh"]) else "speaker_relative_acoustic_proxy"
            for r in selected if r["bucket"] == "clear_covered")),
        "historical_references_used": sum(bool(r.get("historical_reference")) for r in selected),
        "distinct_pair_phrases": len({phrase_key(r["text"]) for r in selected if r["pair_id"]}),
        "pairs": [{"pair_id": r["pair_id"], "phrase": phrase_key(r["text"]), "show": r["show"],
                   "episode": Path(r["episode"]).name, "speaker": r["speaker_identity"],
                   "calm": pair_calm(r), "high": pair_high(r), "base_guards": r["base_guards"],
                   "z_f0": _z(r, "z_f0"), "z_rms": _z(r, "z_rms"),
                   "pitch_range_st": r["acoustics"].get("pitch_range_st")}
                  for r in selected if r["pair_id"]],
        "repeats": [{"gid": e["gid"], "repeat_of": e["repeat_of"], "bucket": e["row"]["bucket"]}
                    for e in entries if e["repeat_of"]],
        "strict_candidate_availability": dict(Counter(b for r in candidates for b in bucket_eligibility(r))),
        "no_leaks": "Canonical recursive manifest allowlist required by build_manifests; no public repeat linkage",
        "emotion_labels": "Not asserted; buckets and calm/high controls are heuristic proxies pending blind annotation",
    }


def candidate_diagnostics(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Explain feasibility using observed pools, never claiming unseen cues do not exist."""
    phrases = {}
    for phrase in PHRASES:
        pool = [r for r in candidates if phrase_key(r["text"]) == phrase]
        failures: Counter[str] = Counter()
        for row in pool:
            failures.update(row["base_guards"])
            zs = [_z(row, name) for name in ("z_f0", "z_rms", "z_tilt")]
            if any(value is None for value in zs):
                failures["missing_baseline_feature"] += 1
            if any(value is not None and abs(value) > 0.8 for value in zs):
                failures["outside_calm_baseline"] += 1
            if not row["acoustics"].get("pitch_reliable"):
                failures["unreliable_pitch"] += 1
            if (row["acoustics"].get("pitch_range_st") is None
                    or row["acoustics"]["pitch_range_st"] > 6):
                failures["missing_or_wide_pitch_range"] += 1
            if has_emotion_sdh(row["sdh"]) or EXTRA.search(descriptor_text(row["sdh"])):
                failures["emotion_or_reaction_hint"] += 1
        phrases[phrase] = {"total": len(pool), "calm": sum(pair_calm(r) for r in pool),
                           "high": sum(pair_high(r) for r in pool),
                           "old_strict_calm": sum(is_calm(r) for r in pool),
                           "unguarded_calm": sum(pair_calm(r) and not r["base_guards"] for r in pool),
                           "unguarded_high": sum(pair_high(r) and not r["base_guards"] for r in pool),
                           "possible_context_pairs": sum(
                               1 for a in pool if pair_calm(a) for b in pool if pair_high(b)
                               and a["id"] != b["id"] and (
                                   a["episode"] != b["episode"]
                                   or a["speaker_identity"] != b["speaker_identity"]
                                   or abs(a["start_s"] - b["start_s"]) >= 30)),
                           "old_strict_rejection_reasons_nonexclusive": dict(failures)}
    return {
        "phrases": phrases,
        "candidates_by_show_split": dict(Counter(f"{r['show']} | {r['split']}" for r in candidates)),
        "candidate_sources_by_family": {
            family: len({r["episode"] for r in candidates if r["family"] == family})
            for family in SOURCE_TARGETS
        },
        "controls_available_by_show": dict(Counter(
            r["show"] for r in candidates if "hard_controls" in bucket_eligibility(r))),
        "scope_limit": "Bounded short cue samples and all exact phrase/covered SDH cues, not exhaustive audio analysis",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=Path("/media/angrybear/new_large_storage"))
    parser.add_argument("--out", type=Path, default=Path("output/exp_emo_det/phase1_pack"))
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--episodes-per-season", type=int, default=0, help="0: all; otherwise seeded stratified sample")
    parser.add_argument("--per-episode", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true", help="Read-only summary; no pack/media writes")
    parser.add_argument("--verify-no-leaks", action="store_true", help="Verify existing manifest without corpus reads")
    args = parser.parse_args(argv)
    started = time.monotonic()
    timings = dict.fromkeys(("discover_s", "collect_s", "select_s", "verify_s", "render_s"), 0.0)
    settings = {"seed": args.seed, "episodes_per_season": args.episodes_per_season,
                "per_episode": args.per_episode, "jobs": args.jobs}
    episodes: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    solver_stats: dict[str, Any] = {}
    stage = "discover_s"
    stage_start = started
    try:
        if args.jobs < 1 or args.per_episode < 1 or args.episodes_per_season < 0:
            raise ValueError("jobs/per_episode must be positive; episodes_per_season must be nonnegative")
        if args.verify_no_leaks:
            manifest = json.loads((args.out / "blind_pack.json").read_text(encoding="utf-8"))
            key_path = args.out / "key.json"
            key = json.loads(key_path.read_text(encoding="utf-8")) if key_path.is_file() else None
            verify_no_leaks(manifest, args.out, key=key)
            print(json.dumps({"no_leaks": True}, ensure_ascii=False))
            return 0
        episodes = discover_episodes(args.root, args.episodes_per_season, args.seed)
        timings[stage] = time.monotonic() - stage_start
        stage, stage_start = "collect_s", time.monotonic()
        candidates = collect_candidates(episodes, args.seed, per_episode=args.per_episode, jobs=args.jobs)
        timings[stage] = time.monotonic() - stage_start
        stage, stage_start = "select_s", time.monotonic()
        selected = select_clips(candidates, args.seed, stats=solver_stats)
        timings[stage] = time.monotonic() - stage_start
        stage, stage_start = "verify_s", time.monotonic()
        source_checks = {}
        for row in sorted(selected, key=lambda r: -(r["end_s"] - r["start_s"])):
            if row["source_dir"] not in source_checks:
                source_checks[row["source_dir"]] = verify_source_audio(row)
        for row in selected:
            row["source_audio_verification"] = source_checks[row["source_dir"]]
        if args.dry_run:
            # Real builds do this once inside write_pack, before its manifests.
            bounds: dict[str, dict[str, Any]] = {}
            for row in selected:
                media = str(row["source"]["media"])
                if media not in bounds:
                    bounds[media] = video_bounds(media)
                row.update(bounds[media])
                row["clip_windows"] = sample_windows(row)
            public, key = build_manifests(selected, args.seed, episodes_per_season=args.episodes_per_season,
                                          per_episode=args.per_episode)
            verify_no_leaks(public, key=key)
        timings[stage] = time.monotonic() - stage_start
        stage, stage_start = "render_s", time.monotonic()
        if not args.dry_run:
            write_pack(selected, args.out, args.seed, episodes_per_season=args.episodes_per_season,
                       per_episode=args.per_episode)
            timings[stage] = time.monotonic() - stage_start
    except (ValueError, OSError, FFmpegError) as error:
        timings[stage] = time.monotonic() - stage_start
        report = {
            "status": ("infeasible" if isinstance(error, InfeasibleSelection)
                       else "source_verification_failed" if stage == "verify_s" else "failed"),
            "reason": str(error), "episodes": len(episodes), "candidates": len(candidates),
            "diagnostics": candidate_diagnostics(candidates), "writes": False,
            "runtime_s": round(time.monotonic() - started, 2), **settings, **timings, **solver_stats,
        }
        if selected:
            report["selection"] = selection_summary(selected, candidates, args.seed)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 2
    summary = selection_summary(selected, candidates, args.seed)
    summary["diagnostics"] = candidate_diagnostics(candidates)
    summary["source_audio_verification"] = source_checks
    summary.update(episodes=len(episodes), candidates=len(candidates),
                   runtime_s=round(time.monotonic() - started, 2), writes=not args.dry_run,
                   **settings, **timings, **solver_stats)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
