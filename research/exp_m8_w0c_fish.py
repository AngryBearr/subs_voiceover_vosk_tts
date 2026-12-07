"""Milestone 8, Wave 0C track 2: Fish Audio S2-Pro from the clean Russian reference, without X-Voice.

    subs_env/bin/python -m research.exp_m8_w0c_fish --out-dir output/exp_m8_w0/w0c_fish
                        [--selection output/exp_m8_w0/w0b/selection.json] [--characters ID ...]
                        [--stop-after plan|fish|espeech] [--dry-run] [--force] [--device cuda]

Wave 0B cloned real field screams (pitch a whole octave up) through X-Voice: the emotion came through, the sound
was distorted. Here nothing noisy is cloned. The start is the character's clean production Russian reference
(``<Stem>.ru.wav`` + ``.txt``, normal pitch, no accent), and S2-Pro gets an inline emotion tag. Two ways are compared
with today's voice on the same held-out lines as Wave 0B (the source episode folders are only read):

- ``M7_calm``: the production reference -> ESpeech (today's result; the Wave 0B take is reused when it is there).
- ``Fish_bypass_ESpeech`` (2 hops): S2-Pro says a fixed Russian sentence with ``[excited]`` / ``[whisper]`` in the
  character's voice; the best take becomes an emotional Russian reference for ESpeech, which says the line as in
  production (``+`` stress marks, fixed duration, speech and stress checks, the calm reference as ``alt_ref``).
- ``Fish_direct_RU`` (1 hop): S2-Pro says the line itself with the tag (plain text: it does not read ``+``).

Stages, each kept in ``--out-dir`` and skipped when its file is there (``--force`` redoes them):

1. ``plan.json``: per character one soft / whisper-like line more (from the selection's ``soft_cues``, when the
   episode has clean Russian text for one), prepared by the production ``F5Engine``.
2. ``fish.json`` + ``fish_out/`` + ``refs_ru/``: one S2-Pro load (``research/fish_exp_worker.py`` in
   ``models/fish-speech/.venv``) makes the reference takes (2 kinds x 3 seeds) and the direct takes (2 seeds per
   expressive / soft line, 1 for the neutral control). The reference takes are scored and one per kind is picked
   under an anti-distortion pitch guard (median pitch within ``F0_GUARD_ST`` semitones of the calm reference).
3. ``espeech.json``: ``voiceover.f5_worker`` in ``f5_env`` for the two ESpeech arms; every arm is post-processed
   with the production trim and scored (arousal, pitch shift, voice similarity, CER, stress, defects, timing).
4. ``listen/``: per line the original, every arm solo (-18 LUFS) and in a short scene mix (-16 LUFS, the original
   ducked 12 dB), the references in ``listen/refs/``, and ``listen_index.md``.
5. ``report_0c_fish.json`` / ``report_0c_fish.md``: the tables per show and per kind of line.

``--dry-run`` only checks the inputs and prints the plan: no model is loaded and nothing is written.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from research import exp_m8_w0b_xvoice as w0b
from stt.ru_samples import HARD_MAX_CER, HARD_MAX_SPEECH_S, MAX_CER, MIN_SIMILARITY, RATE, finish, score_take
from stt.runner import REPO_ROOT, WorkerSpec, load_json, run_worker
from utils.atomic_io import write_text_atomic
from voiceover.stress_listen import VOWELS, fold

log = logging.getLogger("research.exp_m8_w0c_fish")

ARMS: tuple[str, ...] = ("M7_calm", "Fish_bypass_ESpeech", "Fish_direct_RU")
KINDS: tuple[str, ...] = ("expressive", "soft", "neutral")
DEFAULT_CHARACTERS: tuple[str, ...] = ("superman__S02_Perry_White", "superman__S03_Lois_Lane", "tar__S15_Lenny",
                                       "survivor__S16_Christian_Hubicki")
# what S2-Pro says for a reference: one sentence per kind, no homographs, 25-35 syllables, the mood in the words too
REF_TEXTS: dict[str, str] = {
    "expr": "Послушай меня внимательно, у нас почти не осталось времени, нужно действовать прямо сейчас!",
    "soft": "Тише, говори спокойнее, я просто хочу объяснить тебе, что на самом деле случилось.",
}
EXPR_TAGS: tuple[str, ...] = ("excited",)
SOFT_TAGS: tuple[str, ...] = ("whisper",)
REF_SEEDS: tuple[int, ...] = (1001, 1002, 1003)
DIRECT_SEEDS: tuple[int, ...] = (2001, 2002)
NEUTRAL_SEEDS: tuple[int, ...] = (2001,)
ANGRY_BELOW_VALENCE = 0.30  # an expressive English line this low in valence gets [angry] when that tag is allowed
F0_GUARD_ST = 5.5  # a reference further than this from the calm one in median pitch is the Wave 0B distortion
REF_MIN_SPEECH_S = 2.5  # ESpeech needs a few seconds of reference
OVERFLOW_TOL_S = 0.3  # a line this much longer than its window overflows (the production slack)
SOFT_LINE_S = (1.2, 6.0)
LISTEN_RATE = 44_100  # the listening pack keeps S2-Pro's own band; the 24 kHz arms lose nothing by it
FISH_EXP = WorkerSpec("fish_env", "research.fish_exp_worker", "Fish S2-Pro experiment worker", isolated=True)
_MARKED_WORD = re.compile(r"[А-Яа-яЁё+]+")
_TAG = re.compile(r"^[a-z][a-z ]*$")


@dataclass(frozen=True)
class FishConfig:
    """Where S2-Pro lives and how it samples (the same for every item of the run)."""

    repo: Path = REPO_ROOT / "models" / "fish-speech"
    checkpoint: Path | None = None
    python: Path | None = None
    device: str = "cuda"
    precision: str = "bfloat16"
    max_seq_len: int = 8192
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 30
    repetition_penalty: float = 1.1  # recorded only: S2-Pro uses repetition-aware sampling instead
    max_new_tokens: int = 1024
    speaker_tag: bool = False
    expr_tags: tuple[str, ...] = EXPR_TAGS
    soft_tags: tuple[str, ...] = SOFT_TAGS

    @property
    def checkpoint_dir(self) -> Path:
        return self.checkpoint or self.repo / "checkpoints" / "s2-pro"

    @property
    def interpreter(self) -> Path:
        return self.python or self.repo / ".venv" / "bin" / "python"

    def sampling(self) -> dict[str, Any]:
        return {"temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k,
                "repetition_penalty": self.repetition_penalty, "max_new_tokens": self.max_new_tokens,
                "speaker_tag": self.speaker_tag}

    def record(self) -> dict[str, Any]:
        return {**{k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()},
                "checkpoint": str(self.checkpoint_dir), "python": str(self.interpreter)}


# --- text and small metrics -------------------------------------------------------------------------------------------
def fish_text(text: str, tag: str | None = None) -> str:
    """A line as S2-Pro gets it: without ``+`` stress marks (it reads them aloud or stumbles), single spaces, the
    inline tag in front (``[angry] text``: S2-Pro tags have no closing tag)."""
    plain = " ".join(text.replace("+", "").split())
    if tag is None:
        return plain
    if not _TAG.match(tag):
        raise ValueError(f"not a Fish tag: {tag!r}")
    return f"[{tag}] {plain}"


def ref_kind(kind: str) -> str | None:
    """Which emotional reference a line of this kind uses (None: the neutral control uses the calm one)."""
    return {"expressive": "expr", "soft": "soft"}.get(kind)


def cue_tag(line: Mapping[str, Any], expr_tags: Sequence[str] = EXPR_TAGS, soft_tags: Sequence[str] = SOFT_TAGS
            ) -> str | None:
    """The inline tag of a line: none for the neutral control, the first soft tag for a soft line; an expressive
    line gets ``angry`` when it is allowed and the English line sounds unpleasant, else the first allowed tag."""
    if line["kind"] == "soft":
        return soft_tags[0]
    if line["kind"] != "expressive":
        return None
    valence = w0b.num(line.get("valence"))
    if "angry" in expr_tags and valence is not None and valence < ANGRY_BELOW_VALENCE:
        return "angry"
    return expr_tags[0]


def all_stress_words(marked: str) -> list[str]:
    """Every word of an engine text whose stress can be heard: marked with ``+``, 2+ vowels, no "ё"."""
    found = {fold(word) for word in _MARKED_WORD.findall(marked)
             if "+" in word and "ё" not in word.lower() and sum(ch in VOWELS for ch in fold(word)) >= 2}
    return sorted(found)


def duration_fit(seconds: Any, window_s: Any, tolerance: float = OVERFLOW_TOL_S) -> dict[str, Any]:
    """How a spoken line fits the time of the original one: ``overflow_s`` (seconds past the window, 0 when it
    fits), ``fill_ratio`` (speech / window) and ``overflows`` (past the window by more than ``tolerance``)."""
    spoken, window = w0b.num(seconds), w0b.num(window_s)
    if spoken is None or window is None or window <= 0:
        return {"window_s": window, "overflow_s": None, "fill_ratio": None, "overflows": None}
    over = max(0.0, spoken - window)
    return {"window_s": round(window, 3), "overflow_s": round(over, 3), "fill_ratio": round(spoken / window, 3),
            "overflows": over > tolerance}


def semitones(f0: Any, base: Any) -> float | None:
    a, b = w0b.num(f0), w0b.num(base)
    return 12 * math.log2(a / b) if a and b and a > 0 and b > 0 else None


def signed_retention(source_delta: Any, target_delta: Any, min_source: float = w0b.MIN_SOURCE_DELTA) -> float | None:
    """Share of the English arousal difference that the Russian line has, for a rise (expressive) or a fall (soft):
    positive when the Russian line moved the same way. None when the English difference is too small."""
    source, target = w0b.num(source_delta), w0b.num(target_delta)
    if source is None or target is None or abs(source) < min_source:
        return None
    return target / source


def direction(kind: str) -> int:
    """Where the arousal of a line of this kind should go against the calm voice: +1, -1 or 0."""
    return {"expressive": 1, "expr": 1, "soft": -1}.get(kind, 0)


# --- stage 1: the characters and the soft line ------------------------------------------------------------------------
def calm_reference(character: Mapping[str, Any], xvoice_refs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The clean calm Russian reference of a character: the production clip, else Wave 0B's calm X-Voice pick."""
    m7 = character.get("m7_ref") or {}
    if m7.get("exists") and m7.get("wav") and m7.get("text"):
        return {"wav": m7["wav"], "text": m7["text"], "source": "production"}
    pick = (xvoice_refs or {}).get("calm_default")
    if pick:
        return {"wav": pick["wav"], "text": pick["text"], "source": "calm_default"}
    raise ValueError(f"{character['id']}: no calm Russian reference (no production clip, no Wave 0B calm pick)")


def find_soft_line(character: Mapping[str, Any], cues: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The first of the character's ``soft_cues`` (the least voiced first) that has clean Russian text in the
    episode, fits ``SOFT_LINE_S`` and is not one of the test lines already; shaped like a test line.

    Unlike in Wave 0B the line may be one of the English reference or calm centroid lines: nothing here clones
    the English audio (every arm starts from the Russian reference), so no arm can copy the line it is judged on.
    Most soft lines of a speaker are in that centroid, which is made of their calm lines."""
    by_index = {int(c["index"]): c for c in cues}
    taken = {int(t["index"]) for t in character["tests"]}
    base = w0b.num(character["baseline"].get("median_arousal"))
    for soft in character.get("soft_cues") or []:
        cue = by_index.get(int(soft["index"]))
        if cue is None or int(cue["index"]) in taken or not cue.get("clean_ru"):
            continue
        if not SOFT_LINE_S[0] <= float(cue["duration_s"]) <= SOFT_LINE_S[1]:
            continue
        delta = w0b.num(soft.get("delta_arousal"))
        return {**{k: cue.get(k) for k in ("index", "source_index", "start_s", "end_s", "duration_s", "text_en",
                                           "text_ru")},
                "kind": "soft", "delta_arousal": delta, "voiced_ratio": soft.get("voiced_ratio"),
                "arousal": None if base is None or delta is None else base + delta}
    return None


def stage_plan(out_dir: Path, selection: Mapping[str, Any], character_ids: Sequence[str], force: bool = False,
               prepare: Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]] = w0b.production_lines,
               load_cues: Callable[[Path], tuple[list[dict[str, Any]], Any]] = w0b.load_cues) -> dict[str, Any]:
    """Stage 1: ``plan.json`` with the soft line of every chosen character (or why there is none)."""
    path = out_dir / "plan.json"
    if path.is_file() and not force:
        plan = load_json(path)
        if plan.get("characters_order") == list(character_ids):
            log.info("plan: %s exists, kept", path)
            return plan
    by_id = {c["id"]: c for c in selection["characters"]}
    unknown = [cid for cid in character_ids if cid not in by_id]
    if unknown:
        raise SystemExit(f"not in the selection: {', '.join(unknown)} (it has: {', '.join(by_id)})")
    plan: dict[str, Any] = {"characters_order": list(character_ids), "soft": {}}
    for cid in character_ids:
        character = by_id[cid]
        cues, _ = load_cues(Path(character["episode"]))
        line = find_soft_line(character, cues)
        if line is None:
            plan["soft"][cid] = {"line": None, "note": "no soft line with clean Russian text"}
            continue
        show = w0b.Show(character["show"], character["show_title"], Path(character["episode"]))
        prepared, _ = prepare(show, [line], Path(calm_reference(character)["wav"]))
        plan["soft"][cid] = {"line": {**line, **prepared[0]}, "note": ""}
    w0b.save_json(path, plan)
    return load_json(path)


def build_characters(selection: Mapping[str, Any], plan: Mapping[str, Any],
                     xvoice: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """The chosen characters with ``lines`` (the Wave 0B tests + the soft line) and ``calm_ref``."""
    by_id = {c["id"]: c for c in selection["characters"]}
    out = []
    for cid in plan["characters_order"]:
        character = dict(by_id[cid])
        soft = (plan["soft"].get(cid) or {}).get("line")
        character["lines"] = [*character["tests"], *([soft] if soft else [])]
        refs = (((xvoice or {}).get("characters") or {}).get(cid) or {}).get("ru_refs")
        character["calm_ref"] = calm_reference(character, refs)
        out.append(character)
    return out


# --- stage 2: S2-Pro --------------------------------------------------------------------------------------------------
def fish_items(characters: Sequence[Mapping[str, Any]], out_dir: Path, cfg: FishConfig) -> list[dict[str, Any]]:
    """Every S2-Pro take of the run, all cloning the calm Russian reference: per character the reference takes
    (``role: "ref"``: kinds x tags x ``REF_SEEDS``, a fixed sentence) and the direct takes (``role: "direct"``:
    the lines themselves; ``DIRECT_SEEDS`` for an expressive or soft line, ``NEUTRAL_SEEDS`` untagged for the
    neutral control)."""
    items: list[dict[str, Any]] = []
    for character in characters:
        cid, calm = character["id"], character["calm_ref"]
        common = {"character": cid, "ref_wav": calm["wav"], "ref_text": calm["text"], **cfg.sampling()}
        for kind, tags in (("expr", cfg.expr_tags), ("soft", cfg.soft_tags)):
            for tag in tags:
                for seed in REF_SEEDS:
                    take = f"{cid}__ref_{kind}_{tag.replace(' ', '_')}__s{seed}"
                    items.append({**common, "id": take, "role": "ref", "ref_kind": kind, "tag": tag, "seed": seed,
                                  "plain_text": REF_TEXTS[kind], "text": fish_text(REF_TEXTS[kind], tag),
                                  "out_wav": str(out_dir / "fish_out" / "refs" / f"{take}.wav")})
        for line in character["lines"]:
            tag = cue_tag(line, cfg.expr_tags, cfg.soft_tags)
            base = w0b.line_id(character, line)
            for seed in (NEUTRAL_SEEDS if line["kind"] == "neutral" else DIRECT_SEEDS):
                take = f"{base}__Fish_direct__s{seed}"
                items.append({**common, "id": take, "role": "direct", "line": base, "cue": line["index"],
                              "kind": line["kind"], "tag": tag, "seed": seed, "plain_text": fish_text(line["text_ru"]),
                              "text": fish_text(line["text_ru"], tag),
                              "out_wav": str(out_dir / "fish_out" / "direct" / f"{take}.wav")})
    return items


def run_fish(items: list[dict[str, Any]], work: Path, cfg: FishConfig) -> dict[str, Any]:
    """Run ``research/fish_exp_worker.py`` in the Fish Speech environment (one model load); its results."""
    repo = cfg.repo.resolve()
    missing = [str(p) for p in (cfg.interpreter, repo / "fish_speech", cfg.checkpoint_dir / "codec.pth")
               if not p.exists()]
    if missing:
        raise SystemExit("Fish S2-Pro is not set up: missing " + ", ".join(missing))
    work.mkdir(parents=True, exist_ok=True)
    job, out = work / "job.json", work / "results.json"
    job.write_text(json.dumps({"fish_repo": str(repo), "checkpoint_dir": str(cfg.checkpoint_dir.resolve()),
                               "device": cfg.device, "precision": cfg.precision, "max_seq_len": cfg.max_seq_len,
                               "items": items}, ensure_ascii=False), encoding="utf-8")
    run_worker(FISH_EXP, [str(job), str(out)], work / "worker.log", python=cfg.interpreter, cwd=repo)
    return load_json(out)


def measure_calm(character: Mapping[str, Any], scorer: Any) -> dict[str, Any]:
    """Arousal, pitch and voice print of the calm Russian reference (what the pitch guard compares with)."""
    calm = character["calm_ref"]
    audio, rate = w0b.read_span(Path(calm["wav"]), 0.0, 1e9)
    voice_print = scorer.voice_print(audio, rate)
    return {**w0b.describe(audio, rate, scorer, calm["text"]), "voice_print": voice_print,
            "cos_to_centroid": w0b.cosine(voice_print, character["speaker_calm_centroid"]["vector"])}


def score_fish_ref(item: Mapping[str, Any], character: Mapping[str, Any], scorer: Any, calm: Mapping[str, Any]
                   ) -> dict[str, Any]:
    """One reference take scored as ``stt.ru_samples`` does it (trim, GigaAM CER, cosine to the independent calm
    centroid, acoustic defects) plus emotion, the cosine to the calm reference it cloned and the pitch shift from
    it in semitones. The trimmed 24 kHz speech is kept beside the take (``<take>.trim.wav``)."""
    entry: dict[str, Any] = {k: item[k] for k in ("id", "character", "ref_kind", "tag", "seed")}
    path = Path(item["out_wav"])
    entry["wav"] = str(path)
    centroid = np.asarray(character["speaker_calm_centroid"]["vector"], dtype=np.float64)
    one = score_take(path, item["plain_text"], scorer.recognizer, scorer.embedder, centroid, None, "ru") \
        if path.is_file() else None
    if one is None:
        return {**entry, "error": "no usable take"}
    speech = one.pop("audio")
    trim = path.with_suffix(".trim.wav")
    w0b.write_wav(trim, speech, RATE)
    info = w0b.describe(speech, RATE, scorer, item["plain_text"])
    calm_arousal = w0b.num(calm.get("arousal"))
    return {**entry, "error": None, "trim_wav": str(trim), "cer": one["cer"], "speech_s": one["speech_s"],
            "cut_s": one["cut_s"], "cos_to_calm": one["similarity"],
            "cos_to_m7": w0b.cosine(scorer.voice_print(speech, RATE), calm["voice_print"]),
            "audio_flags": one["audio_flags"], **info,
            "f0_shift_vs_calm_st": semitones(info.get("f0_median_hz"), calm.get("f0_median_hz")),
            "delta_arousal_vs_calm": None if calm_arousal is None or w0b.num(info.get("arousal")) is None
            else info["arousal"] - calm_arousal,
            "centroid_floor": centroid_floor(calm.get("cos_to_centroid"))}


def centroid_floor(calm_cos: Any) -> float:
    """The lowest cosine to the speaker's own (English) calm centroid a reference take may have: the usual
    cross-mood guard, loosened for a character whose calm Russian reference is itself far from that centroid."""
    own = w0b.num(calm_cos)
    return w0b.MANNER_MIN_CALM_COS if own is None else min(w0b.MANNER_MIN_CALM_COS, own - 0.10)


def f0_guard_ok(shift_st: Any, kind: str, limit: float = F0_GUARD_ST) -> bool:
    """The anti-distortion guard: the take's median pitch is within ``limit`` semitones of the calm reference. A
    take without a measurable pitch passes only as a soft one (a real whisper has none)."""
    shift = w0b.num(shift_st)
    return kind == "soft" if shift is None else abs(shift) <= limit


def ref_failures(take: Mapping[str, Any], kind: str) -> list[str]:
    """Why a reference take cannot be a reference (empty: it can): not made or cut off, garbled, too short or
    looping, another voice, or pitched too far from the calm reference."""
    if take.get("error"):
        return ["error"]
    out = []
    cer, speech = w0b.num(take.get("cer")), w0b.num(take.get("speech_s"))
    if take.get("truncated"):
        out.append("truncated")
    if cer is None or cer > HARD_MAX_CER:
        out.append("cer")
    if speech is None or not REF_MIN_SPEECH_S <= speech <= HARD_MAX_SPEECH_S:
        out.append("length")
    cos_m7, cos_calm = w0b.num(take.get("cos_to_m7")), w0b.num(take.get("cos_to_calm"))
    if cos_m7 is None or cos_m7 < MIN_SIMILARITY:
        out.append("voice")
    if cos_calm is not None and cos_calm < float(take.get("centroid_floor", w0b.MANNER_MIN_CALM_COS)):
        out.append("voice_centroid")
    if not f0_guard_ok(take.get("f0_shift_vs_calm_st"), kind):
        out.append("f0_guard")
    if w0b.num(take.get("arousal")) is None:
        out.append("arousal")
    return out


def pick_fish_ref(takes: Sequence[dict[str, Any]], kind: str) -> dict[str, Any] | None:
    """The reference of a kind (``expr`` / ``soft``) among its takes: only takes without ``ref_failures``; of
    them the ones without an acoustic defect, then the cleanly understood ones (CER up to ``MAX_CER``), then the
    ones that moved the right way from the calm reference; of what is left the most aroused (``expr``) or the
    calmest (``soft``) wins, and of takes within ``MANNER_TIE`` of it the one nearest to the calm voice."""
    usable = [t for t in takes if not ref_failures(t, kind)]
    usable = [t for t in usable if not t.get("audio_flags")] or usable
    usable = [t for t in usable if t["cer"] <= MAX_CER] or usable
    sign = direction(kind)
    usable = [t for t in usable if sign * (w0b.num(t.get("delta_arousal_vs_calm")) or 0.0) > 0] or usable
    if not usable:
        return None
    best = max(sign * t["arousal"] for t in usable)
    return max((t for t in usable if sign * t["arousal"] >= best - w0b.MANNER_TIE), key=lambda t: t["cos_to_m7"])


def stage_fish(out_dir: Path, characters: Sequence[Mapping[str, Any]], scorer: Any, cfg: FishConfig,
               force: bool = False,
               runner: Callable[[list[dict[str, Any]], Path, FishConfig], dict[str, Any]] = run_fish
               ) -> dict[str, Any]:
    """Stage 2: all S2-Pro takes in one worker run, the scored reference takes, the picked Russian references
    (``refs_ru/``, finished like the production samples, text beside) and the list of direct takes."""
    path = out_dir / "fish.json"
    if path.is_file() and not force:
        log.info("fish: %s exists, kept", path)
        return load_json(path)
    items = fish_items(characters, out_dir, cfg)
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
        log.info("fish: %d takes in %.0f s, %d errors", len(todo), worker["seconds"], len(errors))
        if len(errors) == len(todo):
            raise RuntimeError(f"all {len(todo)} S2-Pro takes failed; first error: {errors[0]}")
    by_id = {c["id"]: c for c in characters}
    calm = {cid: measure_calm(c, scorer) for cid, c in by_id.items()}
    ref_takes, direct = [], []
    for item in items:
        result = done.get(item["id"]) or {}
        extra = {"worker_error": result.get("error"), "truncated": bool(result.get("truncated")),
                 "native_rate": result.get("sample_rate"), "elapsed_s": result.get("elapsed_s")}
        if item["role"] == "direct":
            direct.append({**{k: item[k] for k in ("id", "character", "line", "cue", "kind", "tag", "seed", "text")},
                           "wav": item["out_wav"], **extra,
                           "error": result.get("error") or (None if Path(item["out_wav"]).is_file() else "no take")})
            continue
        take = score_fish_ref(item, by_id[item["character"]], scorer, calm[item["character"]])
        take.update(extra, text=item["text"])
        if result.get("error"):
            take["error"] = result["error"]
        ref_takes.append(take)
    refs: dict[str, dict[str, Any]] = {}
    for cid in by_id:
        refs[cid] = {}
        for kind, tags in (("expr", cfg.expr_tags), ("soft", cfg.soft_tags)):
            for tag in tags:
                mine = [t for t in ref_takes if t["character"] == cid and t["ref_kind"] == kind and t["tag"] == tag]
                for take in mine:
                    take["rejected"] = ref_failures(take, kind)
                pick = pick_fish_ref(mine, kind)
                name = f"{kind}_{tag.replace(' ', '_')}"
                if pick is None:
                    refs[cid][name] = None
                    continue
                pick["picked"] = True
                wav = out_dir / "refs_ru" / f"{cid}__fish_{name}.wav"
                w0b.write_wav(wav, finish(w0b.read_span(Path(pick["trim_wav"]), 0.0, 1e9)[0]), RATE, subtype="PCM_16")
                write_text_atomic(wav.with_suffix(".txt"), REF_TEXTS[kind] + "\n")
                refs[cid][name] = {"wav": str(wav), "text": REF_TEXTS[kind], "take": pick["id"], "kind": kind,
                                   "tag": tag, **{k: pick.get(k) for k in (
                                       "arousal", "delta_arousal_vs_calm", "f0_median_hz", "f0_shift_vs_calm_st",
                                       "cer", "cos_to_m7", "cos_to_calm", "speech_s")}}
    report = {"settings": {**cfg.record(), "ref_texts": REF_TEXTS, "ref_seeds": list(REF_SEEDS),
                           "direct_seeds": list(DIRECT_SEEDS), "neutral_seeds": list(NEUTRAL_SEEDS),
                           "f0_guard_st": F0_GUARD_ST},
              "worker": worker, "calm": {cid: {k: v for k, v in c.items() if k != "voice_print"}
                                         for cid, c in calm.items()},
              "calm_refs": {cid: c["calm_ref"] for cid, c in by_id.items()},
              "ref_takes": ref_takes, "refs": refs, "direct": direct}
    w0b.save_json(path, report)
    return load_json(path)


# --- stage 3: ESpeech and the scores ----------------------------------------------------------------------------------
def bypass_reference(character: Mapping[str, Any], line: Mapping[str, Any], fish: Mapping[str, Any], cfg: FishConfig
                     ) -> dict[str, Any]:
    """The reference of the ``Fish_bypass_ESpeech`` arm for a line: the S2-Pro reference of the line's kind and
    tag, else another tag of that kind, else the calm reference itself (``ref_fallback``)."""
    kind = ref_kind(line["kind"])
    picks = (fish.get("refs") or {}).get(character["id"]) or {}
    tag = cue_tag(line, cfg.expr_tags, cfg.soft_tags)
    names = [f"{kind}_{str(tag).replace(' ', '_')}", *(n for n in picks if n.startswith(f"{kind}_"))]
    for name in names:
        if picks.get(name):
            return {"wav": picks[name]["wav"], "text": picks[name]["text"], "source": picks[name]["take"],
                    "ref_name": name}
    return {**character["calm_ref"], "ref_fallback": True}


def ref_identity(ref_wav: str) -> str:
    """Path, time and size of a reference clip: a take made from another clip is not reused."""
    path = Path(ref_wav)
    return f"{path}|{path.stat().st_mtime_ns}|{path.stat().st_size}" if path.is_file() else str(path)


def f5_jobs(characters: Sequence[Mapping[str, Any]], fish: Mapping[str, Any], out_dir: Path, device: str,
            cfg: FishConfig, reuse_dir: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """The ``voiceover.f5_worker`` jobs of the two ESpeech arms (lines with the same settings together; production
    attempts and rescue ladder, the calm reference as ``alt_ref`` of the bypass arm), and the ``M7_calm`` lines
    Wave 0B already made from the same reference (``reused``: key -> worker result with ``out_wav``). The neutral
    control has no bypass line: its reference would be the calm one."""
    jobs: dict[str, dict[str, Any]] = {}
    reused: dict[str, dict[str, Any]] = {}
    for character in characters:
        calm = character["calm_ref"]
        settings = {**character["f5"], "device": device, "audio_check": "retry", "attempts": 3, "rescue": True,
                    "rescue_alt_ref": True}
        job = jobs.setdefault(json.dumps(settings, ensure_ascii=False, sort_keys=True), {**settings, "items": []})
        for line in character["lines"]:
            base = w0b.line_id(character, line)
            common = {"text": line["tts_text"], "duration": line["f5_duration"], "line": base,
                      "character": character["id"], "cue": line["index"], "kind": line["kind"],
                      "window_s": line["duration_s"], **({"listen": line["listen"]} if line.get("listen") else {})}
            key = f"{base}__M7_calm"
            item = {**common, "key": key, "arm": "M7_calm", "ref_wav": calm["wav"], "ref_text": calm["text"],
                    "out_wav": str(out_dir / "espeech" / "M7_calm" / f"{key}.wav")}
            old = None if reuse_dir is None else reuse_dir / "espeech" / "M7_calm" / f"{key}.wav"
            if old is not None and old.is_file() and old.with_suffix(".take.json").is_file() \
                    and old.with_suffix(".ref_id").is_file() \
                    and old.with_suffix(".ref_id").read_text(encoding="utf-8").strip() == ref_identity(calm["wav"]):
                reused[key] = {**load_json(old.with_suffix(".take.json")), "item": {**item, "out_wav": str(old)}}
            else:
                job["items"].append(item)
            if ref_kind(line["kind"]) is None:
                continue
            ref = bypass_reference(character, line, fish, cfg)
            key = f"{base}__Fish_bypass_ESpeech"
            job["items"].append({**common, "key": key, "arm": "Fish_bypass_ESpeech", "ref_wav": ref["wav"],
                                 "ref_text": ref["text"], "ref_name": ref.get("ref_name"),
                                 "ref_fallback": bool(ref.get("ref_fallback")), "alt_ref_wav": calm["wav"],
                                 "alt_ref_text": calm["text"],
                                 "out_wav": str(out_dir / "espeech" / "Fish_bypass_ESpeech" / f"{key}.wav")})
    return [job for job in jobs.values() if job["items"]], reused


def score_arm_line(raw: Path, item: Mapping[str, Any], character: Mapping[str, Any], scorer: Any, final: Path
                   ) -> dict[str, Any]:
    """``w0b.score_line`` (the production trim, speech check, listened stress, defects, emotion, manner, cosine
    to the calm centroid) plus the stress of every marked word of the line (``stress_all_*``: S2-Pro gets no marks,
    so all of its stresses are its own guess) and the fit into the original line's time."""
    entry = w0b.score_line(raw, item, character, scorer, character["f5"]["trim"], final)
    speech, rate = w0b.read_span(final, 0.0, 1e9)
    heard = scorer.stress(speech, rate, item["text"], all_stress_words(item["text"]))
    entry.update(stress_all_checked=heard["checked"], stress_all_wrong=heard["wrong"],
                 stress_all_unaligned=heard["unaligned"], **duration_fit(entry["seconds"], item.get("window_s")))
    return entry


def direct_take_passes(take: Mapping[str, Any]) -> bool:
    """A direct S2-Pro take fit to be kept: made whole, no speech-check flag worth a retry, no wrong stress on
    any marked word, no acoustic defect."""
    return (not take.get("error") and not take.get("truncated") and w0b.num(take.get("arousal")) is not None
            and not take.get("retry_flags") and not take.get("stress_wrong") and not take.get("stress_all_wrong")
            and not take.get("audio_flags"))


def pick_direct_take(takes: Sequence[dict[str, Any]], kind: str, calm_arousal: float | None,
                     target_arousal: float | None = None) -> tuple[dict[str, Any] | None, bool]:
    """``Fish_direct_RU`` of a line among its seeds: ``(take, clean)``. Of the passing takes the ones that moved
    the right way from the calm line first, then the fewest character errors, then the arousal nearest to the
    English line. When no take passes the least bad one is still given (``clean`` False), so that it can be heard;
    None when S2-Pro made nothing."""
    made = [t for t in takes if not t.get("error") and w0b.num(t.get("arousal")) is not None]
    if not made:
        return None, False
    sign = direction(kind)

    def off_way(take: Mapping[str, Any]) -> bool:
        return bool(sign) and calm_arousal is not None and sign * (take["arousal"] - calm_arousal) <= 0

    def rank(take: Mapping[str, Any]) -> tuple[Any, ...]:
        distance = abs(take["arousal"] - target_arousal) if target_arousal is not None else 0.0
        return (off_way(take), w0b.num(take.get("cer")) or 0.0, round(distance, 4))

    passing = [t for t in made if direct_take_passes(t)]
    if passing:
        return min(passing, key=rank), True

    def badness(take: Mapping[str, Any]) -> tuple[Any, ...]:
        return (bool(take.get("truncated")), len(take.get("retry_flags") or []) + len(take.get("audio_flags") or []),
                int(take.get("stress_wrong") or 0) + int(take.get("stress_all_wrong") or 0), *rank(take))

    return min(made, key=badness), False


def native_listen_copy(raw: Path, trim: Mapping[str, Any], path: Path) -> None:
    """The take at S2-Pro's own sample rate with the production trim, for the listening pack only."""
    from voiceover.engine import postprocess_audio

    audio, rate = w0b.read_span(raw, 0.0, 1e9)
    processed, _, _ = postprocess_audio(audio[:, None], rate, dict(trim))
    w0b.write_wav(path, np.asarray(processed, dtype=np.float32)[:, 0], rate, subtype="PCM_16")


def stage_espeech(out_dir: Path, characters: Sequence[Mapping[str, Any]], fish: Mapping[str, Any], scorer: Any,
                  cfg: FishConfig, device: str = "cuda", force: bool = False, reuse_dir: Path | None = None,
                  runner: Callable[[dict[str, Any], Path], list[dict[str, Any]]] = w0b.run_f5) -> dict[str, Any]:
    """Stage 3: the ESpeech arms, then all three arms post-processed and scored; ``espeech.json``."""
    path = out_dir / "espeech.json"
    if path.is_file() and not force:
        log.info("espeech: %s exists, kept", path)
        return load_json(path)
    by_id = {c["id"]: c for c in characters}
    jobs, reused = f5_jobs(characters, fish, out_dir, device, cfg, reuse_dir)
    results: dict[str, dict[str, Any]] = {key: {k: v for k, v in r.items() if k != "item"} for key, r in reused.items()}
    items: list[dict[str, Any]] = [{**r["item"], "reused_w0b": True} for r in reused.values()]
    scorer.close()  # the video memory goes to the F5 worker
    for n, job in enumerate(jobs):
        items += job["items"]
        todo = []
        for item in job["items"]:
            out_wav = Path(item["out_wav"])
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            take, tag = out_wav.with_suffix(".take.json"), out_wav.with_suffix(".ref_id")
            same_ref = tag.is_file() and tag.read_text(encoding="utf-8").strip() == ref_identity(item["ref_wav"])
            if not force and take.is_file() and out_wav.is_file() and same_ref:
                results[item["key"]] = load_json(take)  # finished by an interrupted run with the same reference
            else:
                todo.append(item)
        if todo:
            made = {r["key"]: r for r in runner({**job, "items": todo}, out_dir / "espeech" / f"job{n}")}
            results.update(made)
            for item in todo:
                if not (made.get(item["key"]) or {}).get("error") and Path(item["out_wav"]).is_file():
                    Path(item["out_wav"]).with_suffix(".ref_id").write_text(ref_identity(item["ref_wav"]),
                                                                            encoding="utf-8")
    scored: dict[str, dict[str, Any]] = {}
    for item in items:
        result = results.get(item["key"]) or {"error": "no result from the F5 worker"}
        entry: dict[str, Any] = {k: item.get(k) for k in ("key", "line", "character", "cue", "kind", "arm", "ref_wav",
                                                          "ref_name", "ref_fallback", "reused_w0b")}
        entry.update(error=result.get("error"), worker_takes=result.get("takes"),
                     attempts_run=result.get("attempts_run"), rescue_step=result.get("rescue_step"))
        if not entry["error"] and Path(item["out_wav"]).is_file():
            final = out_dir / "espeech_final" / item["arm"] / f"{item['key']}.wav"
            entry.update(score_arm_line(Path(item["out_wav"]), item, by_id[item["character"]], scorer, final))
        scored[item["key"]] = entry
    direct_by_line: dict[str, list[dict[str, Any]]] = {}
    for take in fish["direct"]:
        character = by_id[take["character"]]
        line = next(x for x in character["lines"] if w0b.line_id(character, x) == take["line"])
        entry = {**{k: take.get(k) for k in ("line", "character", "cue", "kind", "tag", "seed", "truncated")},
                 "key": take["id"], "arm": "Fish_direct_take", "fish_text": take["text"], "error": take.get("error"),
                 "ref_wav": character["calm_ref"]["wav"]}
        raw = Path(take["wav"])
        if not entry["error"] and raw.is_file():
            audio, rate = w0b.read_span(raw, 0.0, 1e9)
            resampled = out_dir / "espeech" / "Fish_direct_RU" / f"{take['id']}.wav"
            w0b.write_wav(resampled, w0b.resample(audio, rate, RATE), RATE, subtype="PCM_16")
            item = {"text": line["tts_text"], "listen": line.get("listen") or [], "window_s": line["duration_s"]}
            final = out_dir / "espeech_final" / "Fish_direct_RU" / f"{take['id']}.wav"
            entry.update(score_arm_line(resampled, item, character, scorer, final))
            native = final.with_suffix(".native.wav")
            native_listen_copy(raw, character["f5"]["trim"], native)
            entry["listen_wav"] = str(native)
        direct_by_line.setdefault(take["line"], []).append(entry)
    lines: list[dict[str, Any]] = []
    for character in characters:
        for line in character["lines"]:
            base = w0b.line_id(character, line)
            m7 = scored[f"{base}__M7_calm"]
            takes = direct_by_line.get(base, [])
            best, clean = pick_direct_take(takes, line["kind"], w0b.num(m7.get("arousal")),
                                           w0b.num(line.get("arousal")))
            arms = [m7, scored.get(f"{base}__Fish_bypass_ESpeech")]
            arms.append({**(best or {"line": base, "character": character["id"], "cue": line["index"],
                                     "kind": line["kind"], "error": "no S2-Pro take"}),
                         "arm": "Fish_direct_RU", "key": f"{base}__Fish_direct_RU",
                         "direct_take": (best or {}).get("key"),
                         "no_clean_take": best is not None and not clean,
                         "direct_passing": sum(direct_take_passes(t) for t in takes), "direct_takes": len(takes)})
            for entry in (a for a in arms if a is not None):
                ru_delta = None if w0b.num(entry.get("arousal")) is None or w0b.num(m7.get("arousal")) is None \
                    else entry["arousal"] - m7["arousal"]
                lines.append({**{k: v for k, v in entry.items() if k != "voice_print"}, "show": character["show"],
                              "en_arousal": line.get("arousal"), "en_delta": line.get("delta_arousal"),
                              "ru_delta": ru_delta, "retention": signed_retention(line.get("delta_arousal"), ru_delta),
                              "f0_shift_vs_m7_st": semitones(entry.get("f0_median_hz"), m7.get("f0_median_hz")),
                              "cos_to_m7": w0b.cosine(entry.get("voice_print"), m7.get("voice_print")),
                              "rescued": bool(entry.get("rescue_step")),
                              "fell_back": bool(entry.get("rescue_step") == "alt_ref" or entry.get("ref_fallback"))})
    report = {"arms": list(ARMS), "lines": lines,
              "direct_takes": [{k: v for k, v in t.items() if k != "voice_print"}
                               for takes in direct_by_line.values() for t in takes]}
    w0b.save_json(path, report)
    return load_json(path)


# --- stage 4: listening pack ------------------------------------------------------------------------------------------
def stage_listen(out_dir: Path, characters: Sequence[Mapping[str, Any]], fish: Mapping[str, Any],
                 espeech: Mapping[str, Any], force: bool = False, finisher: Callable[..., Any] | None = None
                 ) -> list[dict[str, Any]]:
    """Stage 4: ``listen/`` with, per line, the original English line, every arm solo (-18 LUFS) and in a short
    scene mix (-16 LUFS: the original from 3 s before the line to 3 s after it, ducked 12 dB under the Russian
    line placed at the line's own start); ``listen/refs/`` with the calm and the S2-Pro references; and
    ``listen_index.md`` by show and kind of line. Returns the index rows."""
    folder = out_dir / "listen"
    (folder / "refs").mkdir(parents=True, exist_ok=True)
    by_line: dict[str, dict[str, Any]] = {}
    for line in espeech["lines"]:
        by_line.setdefault(line["line"], {})[line["arm"]] = line
    rows: list[dict[str, Any]] = []
    ref_files: dict[str, dict[str, str]] = {}
    for character in characters:
        cid = character["id"]
        ref_files[cid] = {}
        sources = {"m7_calm": character["calm_ref"]["wav"],
                   **{f"fish_{name}": pick["wav"] for name, pick in ((fish.get("refs") or {}).get(cid) or {}).items()
                      if pick}}
        for name, source in sources.items():
            target = folder / "refs" / f"{cid}__{name}.wav"
            if Path(source).is_file() and (force or not target.is_file()):
                shutil.copyfile(source, target)
            if target.is_file():
                ref_files[cid][name] = f"refs/{target.name}"
        episode_audio = Path(character["episode"]) / "audio.wav"
        for line in character["lines"]:
            base = w0b.line_id(character, line)
            row: dict[str, Any] = {"line": base, "character": cid, "show": character["show"],
                                   "show_title": character["show_title"], "name": character["name"],
                                   "kind": line["kind"], "text_en": line["text_en"], "text_ru": line["text_ru"],
                                   "en_delta": line.get("delta_arousal"), "files": {}, "notes": {}}
            original = folder / f"{base}__orig_en.wav"
            if force or not original.is_file():
                audio, rate = w0b.read_span(episode_audio, line["start_s"], line["end_s"])
                w0b.write_wav(original, w0b.to_loudness(w0b.resample(audio, rate, LISTEN_RATE), LISTEN_RATE,
                                                        w0b.SOLO_LUFS, finisher), LISTEN_RATE, "PCM_16")
            row["files"]["orig_en"] = original.name
            for arm in ARMS:
                entry = by_line.get(base, {}).get(arm) or {}
                source = entry.get("listen_wav") or entry.get("wav")
                if not source or not Path(source).is_file():
                    continue
                solo, scene = folder / f"{base}__{arm}.wav", folder / f"{base}__scene_{arm}.wav"
                if force or not (solo.is_file() and scene.is_file()):
                    voice, rate = w0b.read_span(Path(source), 0.0, 1e9)
                    voice = w0b.to_loudness(w0b.resample(voice, rate, LISTEN_RATE), LISTEN_RATE, w0b.SOLO_LUFS,
                                            finisher)
                    w0b.write_wav(solo, voice, LISTEN_RATE, "PCM_16")
                    start = max(0.0, line["start_s"] - w0b.SCENE_PAD_S)
                    end = max(line["end_s"], line["start_s"] + len(voice) / LISTEN_RATE) + w0b.SCENE_PAD_S
                    bed, bed_rate = w0b.read_span(episode_audio, start, end)
                    mixed, _ = w0b.scene_mix(w0b.resample(bed, bed_rate, LISTEN_RATE), voice,
                                             line["start_s"] - start, LISTEN_RATE)
                    w0b.write_wav(scene, w0b.to_loudness(mixed, LISTEN_RATE, w0b.SCENE_LUFS, finisher), LISTEN_RATE,
                                  "PCM_16")
                row["files"][arm] = solo.name
                row["files"][f"scene_{arm}"] = scene.name
                notes = [text for flag, text in (("fell_back", "fell back to the calm reference"),
                                                 ("no_clean_take", "no clean take"), ("overflows", "overflows"))
                         if entry.get(flag)]
                if entry.get("tag"):
                    notes.insert(0, f"[{entry['tag']}]")
                row["notes"][arm] = ", ".join(notes)
            rows.append(row)
    text = ["# Wave 0C (Fish S2-Pro) listening pack", "",
            "Per line: the original, every arm solo (-18 LUFS) and a short scene mix per arm (-16 LUFS, the original "
            "ducked 12 dB under the Russian line). `M7_calm` is today's voice. `Fish_bypass_ESpeech` is ESpeech with "
            "an emotional Russian reference that S2-Pro made from the calm one. `Fish_direct_RU` is S2-Pro saying "
            "the line itself. The line names are the ones of Wave 0B and of the IndexTTS track.", "",
            "## References (`refs/`)", ""]
    for character in characters:
        files = ref_files[character["id"]]
        text.append(f"- {character['show_title']} - {character['name']}: "
                    + ", ".join(f"{name} `{file}`" for name, file in files.items()))
    text.append("")
    shows = list(dict.fromkeys((r["show"], r["show_title"]) for r in rows))
    for show, title in shows:
        text += [f"## {title}", ""]
        for kind in KINDS:
            mine = [r for r in rows if r["show"] == show and r["kind"] == kind]
            if not mine:
                continue
            text += [f"### {kind.capitalize()} lines", ""]
            for row in mine:
                text += [f"#### {row['name']} (`{row['line']}`)", "", f"- EN: {row['text_en']}",
                         f"- RU: {row['text_ru']}",
                         f"- arousal against the speaker's usual: {w0b._fmt(row['en_delta'], 3)}",
                         f"- original: `{row['files'].get('orig_en')}`"]
                for arm in ARMS:
                    if arm in row["files"]:
                        note = f" ({row['notes'][arm]})" if row["notes"].get(arm) else ""
                        text.append(f"- {arm}{note}: scene `{row['files'][f'scene_{arm}']}`, "
                                    f"solo `{row['files'][arm]}`")
                text.append("")
    write_text_atomic(folder / "listen_index.md", "\n".join(text) + "\n")
    return rows


# --- stage 5: report --------------------------------------------------------------------------------------------------
def summarize_arms(lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The arms of a group of lines: counts, mean arousal and its difference from ``M7_calm`` on the same lines,
    retention of the English difference, pitch shift (mean and the largest in either direction), similarity, CER,
    stress (the words production listens to, and every marked word), defects, timing, rescue and fallback."""
    out: dict[str, Any] = {}
    for arm in ARMS:
        mine = [line for line in lines if line["arm"] == arm]
        good = [line for line in mine if not line.get("error")]
        if not mine:
            continue
        pairs = [(line["en_delta"], line["ru_delta"]) for line in good
                 if w0b.num(line.get("en_delta")) is not None and w0b.num(line.get("ru_delta")) is not None]
        shifts = [abs(s) for s in (w0b.num(g.get("f0_shift_vs_m7_st")) for g in good) if s is not None]
        total = lambda key: sum(int(g.get(key) or 0) for g in good)  # noqa: E731
        out[arm] = {
            "lines": len(mine), "errors": len(mine) - len(good), "arousal": w0b.mean(g.get("arousal") for g in good),
            "delta_vs_m7": w0b.mean(g.get("ru_delta") for g in good),
            "en_delta": w0b.mean(g.get("en_delta") for g in good),
            "retention": signed_retention(sum(a for a, _ in pairs), sum(b for _, b in pairs)) if pairs else None,
            "f0_shift_vs_m7_st": w0b.mean(g.get("f0_shift_vs_m7_st") for g in good),
            "max_abs_f0_shift_st": max(shifts) if shifts else None,
            "cos_to_centroid": w0b.mean(g.get("cos_to_centroid") for g in good),
            "cos_to_m7": w0b.mean(g.get("cos_to_m7") for g in good), "cer": w0b.mean(g.get("cer") for g in good),
            "stress_checked": total("stress_checked"), "stress_wrong": total("stress_wrong"),
            "stress_unaligned": total("stress_unaligned"), "stress_all_checked": total("stress_all_checked"),
            "stress_all_wrong": total("stress_all_wrong"), "stress_all_unaligned": total("stress_all_unaligned"),
            "text_flagged": sum(bool(g.get("retry_flags")) for g in good),
            "audio_flagged": sum(bool(g.get("audio_flags")) for g in good),
            "overflowing": sum(bool(g.get("overflows")) for g in good),
            "overflow_s": w0b.mean(g.get("overflow_s") for g in good),
            "fill_ratio": w0b.mean(g.get("fill_ratio") for g in good),
            "rescue_rate": w0b.mean(float(bool(g.get("rescued"))) for g in good),
            "fallback_rate": w0b.mean(float(bool(g.get("fell_back"))) for g in good),
            "no_clean_take": sum(bool(g.get("no_clean_take")) for g in good),
            "emo": {name: w0b.mean((g.get("emo") or {}).get(name) for g in good)
                    for name in ("angry", "sad", "neutral", "positive")}}
    return out


def arm_checks(expressive: Mapping[str, Any], arm: str) -> dict[str, Any]:
    """Simple yes / no readings of an arm on the expressive lines against ``M7_calm`` (None: not measured). They
    are automatic numbers only; whether the result is pleasant is decided by ear."""
    mine, m7 = expressive.get(arm) or {}, expressive.get("M7_calm") or {}

    def compare(key: str, test: Callable[[float, float], bool]) -> bool | None:
        a, b = w0b.num(mine.get(key)), w0b.num(m7.get(key))
        return None if a is None or b is None else test(a, b)

    shift, top = w0b.num(mine.get("delta_vs_m7")), w0b.num(mine.get("max_abs_f0_shift_st"))
    return {"more_aroused_than_m7": None if shift is None else shift > 0.0,
            "pitch_within_guard": None if top is None else top <= F0_GUARD_ST,
            "cer_ok": compare("cer", lambda a, b: a <= b + 0.02),
            "stress_ok": compare("stress_all_wrong", lambda a, b: a <= b),
            "same_voice": None if w0b.num(mine.get("cos_to_m7")) is None else mine["cos_to_m7"] >= MIN_SIMILARITY,
            "fits_timing": None if not mine else mine.get("overflowing") == 0,
            "no_fallback": None if w0b.num(mine.get("fallback_rate")) is None else mine["fallback_rate"] == 0.0}


def build_report(characters: Sequence[Mapping[str, Any]], plan: Mapping[str, Any], fish: Mapping[str, Any],
                 espeech: Mapping[str, Any]) -> dict[str, Any]:
    """Everything of ``report_0c_fish.json`` from the stage files."""
    people = []
    for c in characters:
        calm = (fish.get("calm") or {}).get(c["id"]) or {}
        people.append({"id": c["id"], "show": c["show"], "show_title": c["show_title"], "name": c["name"],
                       "gender": c["gender"], "calm_ref": c["calm_ref"]["wav"],
                       "calm_ref_source": c["calm_ref"]["source"], "calm_ref_text": c["calm_ref"]["text"],
                       "calm_arousal": calm.get("arousal"), "calm_f0_hz": calm.get("f0_median_hz"),
                       "calm_cos_to_centroid": calm.get("cos_to_centroid"),
                       "soft_note": (plan["soft"].get(c["id"]) or {}).get("note") or "",
                       "lines": [{k: t.get(k) for k in ("index", "kind", "start_s", "end_s", "duration_s",
                                                        "delta_arousal", "text_en", "text_ru", "tts_text")}
                                 for t in c["lines"]]})
    ref_keys = ("id", "character", "ref_kind", "tag", "seed", "error", "arousal", "delta_arousal_vs_calm",
                "f0_median_hz", "f0_shift_vs_calm_st", "cer", "speech_s", "cos_to_m7", "cos_to_calm", "audio_flags",
                "truncated", "rejected", "picked", "emo")
    titles = {c["show"]: c["show_title"] for c in characters}
    tables: dict[str, Any] = {}
    for show in [*titles, "all"]:
        mine = [line for line in espeech["lines"] if show in ("all", line["show"])]
        tables[show] = {"title": titles.get(show, "All shows"),
                        **{kind: summarize_arms([line for line in mine if line["kind"] == kind]) for kind in KINDS}}
    expressive = tables["all"]["expressive"]
    line_keys = ("key", "line", "character", "show", "kind", "arm", "error", "tag", "seed", "direct_take",
                 "no_clean_take", "direct_passing", "direct_takes", "ref_name", "ref_fallback", "reused_w0b", "wav",
                 "listen_wav", "seconds", "window_s", "overflow_s", "fill_ratio", "overflows", "cer", "heard",
                 "retry_flags", "audio_flags", "stress_checked", "stress_wrong", "stress_unaligned",
                 "stress_all_checked", "stress_all_wrong", "stress_all_unaligned", "arousal", "en_arousal",
                 "en_delta", "ru_delta", "retention", "f0_median_hz", "f0_shift_vs_m7_st", "cos_to_centroid",
                 "cos_to_m7", "emo", "rescued", "fell_back", "rescue_step", "attempts_run")
    return {"settings": fish.get("settings"), "worker": fish.get("worker"), "characters": people,
            "ref_takes": [{k: t.get(k) for k in ref_keys} for t in fish["ref_takes"]],
            "ref_picks": [{"character": cid, "name": name, **(pick or {"take": None})}
                          for cid, picks in fish["refs"].items() for name, pick in picks.items()],
            "tables": tables,
            "checks": {arm: arm_checks(expressive, arm) for arm in ARMS[1:]},
            "lines": [{k: line.get(k) for k in line_keys} for line in espeech["lines"]],
            "direct_takes": [{k: t.get(k) for k in line_keys} for t in espeech["direct_takes"]],
            "note": "automatic metrics only; the listening pack decides whether the emotion is audible and clean"}


def _gb(value: Any) -> str:
    number = w0b.num(value)
    return "-" if number is None else f"{number / 2 ** 30:.1f} GB"


def render_markdown(report: Mapping[str, Any]) -> str:
    """``report_0c_fish.md``: characters, S2-Pro references, the arms per show and kind, the direct takes."""
    fmt, table = w0b._fmt, w0b._table
    settings, worker = report.get("settings") or {}, report.get("worker") or {}
    vram = worker.get("vram") or {}
    out = ["# M8 Wave 0C track 2: Fish S2-Pro from the clean Russian reference", "",
           "No X-Voice and no field screams: S2-Pro clones the calm production Russian reference and gets an inline "
           "emotion tag. `Fish_bypass_ESpeech` uses the tagged take as a reference for ESpeech; `Fish_direct_RU` is "
           "S2-Pro saying the line itself. Arousal is the `audeering` model's (about 0..1). Pitch shifts are in "
           f"semitones; the anti-distortion guard is {fmt(settings.get('f0_guard_st'), 1)} st (Wave 0B's distorted "
           "references were 13-15 st up).", "",
           f"S2-Pro run: {worker.get('takes', '-')} takes in {fmt(worker.get('seconds'), 0)} s (load "
           f"{fmt(worker.get('load_s'), 0)} s), peak video memory allocated {_gb(vram.get('max_memory_allocated'))}, "
           f"reserved {_gb(vram.get('max_memory_reserved'))}; context {worker.get('max_seq_len', '-')}, "
           f"temperature {settings.get('temperature')}, top_p {settings.get('top_p')}, top_k {settings.get('top_k')}.",
           "", "## 1. Characters and lines", ""]
    out += table(["show", "character", "sex", "calm reference", "arousal", "F0, Hz", "cos to centroid", "note"],
                 ([c["show_title"], c["name"], c["gender"] or "-", c["calm_ref_source"], fmt(c["calm_arousal"], 3),
                   fmt(c["calm_f0_hz"], 0), fmt(c["calm_cos_to_centroid"], 2), c["soft_note"]]
                  for c in report["characters"]))
    out += table(["character", "kind", "span, s", "EN delta", "EN", "RU"],
                 ([c["name"], t["kind"], f"{t['start_s']:.1f}-{t['end_s']:.1f}", fmt(t["delta_arousal"], 3),
                   t["text_en"], t["text_ru"]] for c in report["characters"] for t in c["lines"]))
    out += ["## 2. S2-Pro references (the calm reference + a tag, a fixed sentence)", ""]
    out += [f"- {kind}: \"{text}\"" for kind, text in (settings.get("ref_texts") or {}).items()] + [""]
    out += table(["take", "arousal", "delta vs calm", "F0, Hz", "F0 shift, st", "CER", "speech, s", "cos calm ref",
                  "cos centroid", "defects", "result"],
                 ([t["id"], fmt(t["arousal"], 3), fmt(t["delta_arousal_vs_calm"], 3), fmt(t["f0_median_hz"], 0),
                   fmt(t["f0_shift_vs_calm_st"], 1), fmt(t["cer"], 3), fmt(t["speech_s"], 1), fmt(t["cos_to_m7"], 2),
                   fmt(t["cos_to_calm"], 2), ", ".join(t.get("audio_flags") or []) or "-",
                   "PICKED" if t.get("picked") else ("rejected: " + ", ".join(t["rejected"]) if t.get("rejected")
                                                     else (t.get("error") or "ok"))]
                  for t in report["ref_takes"]))
    missing = [f"{p['character']} {p['name']}" for p in report["ref_picks"] if not p.get("take")]
    if missing:
        out += ["No take passed for: " + ", ".join(missing) + " (the bypass arm used the calm reference there).", ""]
    out += ["## 3. The arms on the held-out lines", ""]
    for show in report["tables"].values():
        out += [f"### {show['title']}", ""]
        for kind in KINDS:
            arms = show.get(kind) or {}
            if not arms:
                continue
            out += [f"{kind.capitalize()} lines:", ""]
            out += table(["arm", "lines", "arousal", "delta vs M7", "retention", "F0 shift, st", "max |F0 shift|",
                          "cos M7", "cos centroid", "CER", "stress wrong/checked", "all words wrong/checked",
                          "unaligned", "text flags", "defects", "overflow", "fill", "rescue", "fallback",
                          "no clean take"],
                         ([arm, str(a["lines"]), fmt(a["arousal"], 3), fmt(a["delta_vs_m7"], 3),
                           fmt(a["retention"], percent=True), fmt(a["f0_shift_vs_m7_st"], 1),
                           fmt(a["max_abs_f0_shift_st"], 1), fmt(a["cos_to_m7"], 2), fmt(a["cos_to_centroid"], 2),
                           fmt(a["cer"], 3), f"{a['stress_wrong']}/{a['stress_checked']}",
                           f"{a['stress_all_wrong']}/{a['stress_all_checked']}", str(a["stress_all_unaligned"]),
                           str(a["text_flagged"]), str(a["audio_flagged"]),
                           f"{a['overflowing']} ({fmt(a['overflow_s'], 2)} s)", fmt(a["fill_ratio"], 2),
                           fmt(a["rescue_rate"], percent=True), fmt(a["fallback_rate"], percent=True),
                           str(a["no_clean_take"])] for arm, a in arms.items()))
    out += ["## 4. Every line", ""]
    out += table(["line", "arm", "arousal", "delta vs M7", "F0 shift, st", "cos M7", "CER", "all words wrong/checked",
                  "speech / window, s", "flags"],
                 ([line["line"], line["arm"], fmt(line["arousal"], 3), fmt(line["ru_delta"], 3),
                   fmt(line["f0_shift_vs_m7_st"], 1), fmt(line["cos_to_m7"], 2), fmt(line["cer"], 3),
                   f"{line.get('stress_all_wrong') or 0}/{line.get('stress_all_checked') or 0}",
                   f"{fmt(line['seconds'], 2)} / {fmt(line['window_s'], 2)}",
                   ", ".join([*(line.get("retry_flags") or []), *(line.get("audio_flags") or []),
                              *(name for name in ("overflows", "fell_back", "no_clean_take") if line.get(name)),
                              *([line["error"]] if line.get("error") else [])]) or "-"]
                  for line in report["lines"]))
    out += ["## 5. S2-Pro direct takes (all seeds)", ""]
    out += table(["take", "tag", "arousal", "CER", "all words wrong/checked", "speech / window, s", "flags", "heard"],
                 ([t["key"], t.get("tag") or "-", fmt(t["arousal"], 3), fmt(t["cer"], 3),
                   f"{t.get('stress_all_wrong') or 0}/{t.get('stress_all_checked') or 0}",
                   f"{fmt(t['seconds'], 2)} / {fmt(t['window_s'], 2)}",
                   ", ".join([*(t.get("retry_flags") or []), *(t.get("audio_flags") or []),
                              *([t["error"]] if t.get("error") else [])]) or "-", t.get("heard") or ""]
                  for t in report["direct_takes"]))
    out += ["## 6. Readings on the expressive lines of all shows", "", f"{report['note'].capitalize()}.", ""]
    for arm, checks in report["checks"].items():
        out.append(f"- `{arm}`: " + ", ".join(
            f"{name} {({True: 'yes', False: 'no', None: 'not measured'})[value]}" for name, value in checks.items()))
    return "\n".join(out) + "\n"


def stage_report(out_dir: Path, characters: Sequence[Mapping[str, Any]], plan: Mapping[str, Any],
                 fish: Mapping[str, Any], espeech: Mapping[str, Any]) -> dict[str, Any]:
    report = w0b.finite(build_report(characters, plan, fish, espeech))
    w0b.save_json(out_dir / "report_0c_fish.json", report)
    write_text_atomic(out_dir / "report_0c_fish.md", render_markdown(report))
    return report


# --- CLI --------------------------------------------------------------------------------------------------------------
def dry_run(selection_path: Path, character_ids: Sequence[str], out_dir: Path, cfg: FishConfig,
            load_cues: Callable[[Path], tuple[list[dict[str, Any]], Any]] = w0b.load_cues) -> list[str]:
    """What a run would do, from the files only (no model, nothing written); problems start with ``MISSING``."""
    lines = [f"out dir: {out_dir} ({'exists' if out_dir.exists() else 'will be created'})"]
    checks: Iterable[tuple[str, Path]] = (
        ("f5_env", REPO_ROOT / "f5_env" / "bin" / "python"), ("Fish Speech python", cfg.interpreter),
        ("Fish Speech code", cfg.repo / "fish_speech"), ("S2-Pro config", cfg.checkpoint_dir / "config.json"),
        ("S2-Pro codec", cfg.checkpoint_dir / "codec.pth"))
    for name, path in checks:
        lines.append(f"{'ok' if path.exists() else 'MISSING'}: {name} ({path})")
    if not selection_path.is_file():
        return [*lines, f"MISSING: selection {selection_path} (run research.exp_m8_w0b_xvoice --select-only)"]
    selection = load_json(selection_path)
    by_id = {c["id"]: c for c in selection["characters"]}
    xvoice_path = selection_path.parent / "xvoice.json"
    xvoice = load_json(xvoice_path) if xvoice_path.is_file() else {}
    refs = direct = people = soft_lines = reusable = 0
    for cid in character_ids:
        character = by_id.get(cid)
        if character is None:
            lines.append(f"MISSING: character {cid} is not in the selection (it has: {', '.join(by_id)})")
            continue
        try:
            calm = calm_reference(character, ((xvoice.get("characters") or {}).get(cid) or {}).get("ru_refs"))
        except ValueError as exc:
            lines.append(f"MISSING: {exc}")
            continue
        episode = Path(character["episode"])
        gone = [str(p) for p in (Path(calm["wav"]), episode / "audio.wav") if not p.is_file()]
        if gone:
            lines.append(f"MISSING: {cid}: {', '.join(gone)}")
            continue
        soft = None
        if (episode / "subs.en.json").is_file() and any((episode / n).is_file()
                                                        for n in ("dub.ru.f5.json", "subs.ru.json")):
            soft = find_soft_line(character, load_cues(episode)[0])
        tests = character["tests"]
        tagged = sum(t["kind"] != "neutral" for t in tests) + (soft is not None)
        people += 1
        soft_lines += soft is not None
        refs += (len(cfg.expr_tags) + len(cfg.soft_tags)) * len(REF_SEEDS)
        direct += tagged * len(DIRECT_SEEDS) + (len(tests) - tagged + (soft is not None)) * len(NEUTRAL_SEEDS)
        reusable += sum((selection_path.parent / "espeech" / "M7_calm"
                         / f"{w0b.line_id(character, t)}__M7_calm.wav").is_file() for t in tests)
        lines.append(f"ok: {cid}: calm reference {calm['source']} ({Path(calm['wav']).name}), "
                     f"{len(tests)} Wave 0B lines, soft line: "
                     + (f"cue {soft['index']} \"{soft['text_ru']}\"" if soft else "none with clean Russian text"))
    lines.append(f"plan: {people} characters; S2-Pro {refs} reference takes + {direct} direct takes = "
                 f"{refs + direct} items in one model load (tags: {', '.join(cfg.expr_tags)} / "
                 f"{', '.join(cfg.soft_tags)}; context {cfg.max_seq_len}, {cfg.precision}); ESpeech: M7_calm "
                 f"({reusable} lines reusable from Wave 0B) + Fish_bypass_ESpeech; {soft_lines} soft lines; "
                 f"listening pack at {LISTEN_RATE} Hz")
    for name in ("plan.json", "fish.json", "espeech.json", "report_0c_fish.json"):
        lines.append(f"stage file {name}: {'exists (kept unless --force)' if (out_dir / name).is_file() else 'to do'}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "output" / "exp_m8_w0" / "w0c_fish")
    parser.add_argument("--selection", type=Path, default=REPO_ROOT / "output" / "exp_m8_w0" / "w0b" / "selection.json",
                        help="Wave 0B selection.json (its folder also gives xvoice.json and the M7_calm takes)")
    parser.add_argument("--characters", nargs="+", default=list(DEFAULT_CHARACTERS), help="character ids to run")
    parser.add_argument("--stop-after", choices=("plan", "fish", "espeech"), help="stop after this stage")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs and print the plan, write nothing")
    parser.add_argument("--force", action="store_true", help="redo the stages whose results exist")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fish-repo", type=Path, default=FishConfig.repo)
    parser.add_argument("--fish-checkpoint", type=Path, help="default: <fish repo>/checkpoints/s2-pro")
    parser.add_argument("--fish-python", type=Path, help="default: <fish repo>/.venv/bin/python")
    parser.add_argument("--fish-max-seq-len", type=int, default=FishConfig.max_seq_len,
                        help="context S2-Pro is loaded with (0: the checkpoint's own; it costs video memory)")
    parser.add_argument("--fish-precision", choices=("bfloat16", "float16"), default=FishConfig.precision)
    parser.add_argument("--temperature", type=float, default=FishConfig.temperature)
    parser.add_argument("--top-p", type=float, default=FishConfig.top_p)
    parser.add_argument("--expr-tags", nargs="+", default=list(EXPR_TAGS),
                        help="tags of the expressive reference, e.g. excited angry (3 takes each)")
    parser.add_argument("--soft-tags", nargs="+", default=list(SOFT_TAGS), help="e.g. whisper sad")
    parser.add_argument("--speaker-tag", action="store_true", help="prefix <|speaker:0|> to the text S2-Pro gets")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = FishConfig(repo=args.fish_repo, checkpoint=args.fish_checkpoint, python=args.fish_python,
                     device=args.device, precision=args.fish_precision, max_seq_len=args.fish_max_seq_len,
                     temperature=args.temperature, top_p=args.top_p, speaker_tag=args.speaker_tag,
                     expr_tags=tuple(args.expr_tags), soft_tags=tuple(args.soft_tags))
    for tag in (*cfg.expr_tags, *cfg.soft_tags):
        fish_text("", tag)  # a malformed tag stops the run here, not inside the worker
    out_dir, selection_path = args.out_dir.resolve(), args.selection.resolve()
    if args.dry_run:
        lines = dry_run(selection_path, args.characters, out_dir, cfg)
        print("\n".join(lines))
        return 1 if any(line.startswith("MISSING") for line in lines) else 0
    if not selection_path.is_file():
        raise SystemExit(f"{selection_path} missing: run research.exp_m8_w0b_xvoice first")
    selection = load_json(selection_path)
    xvoice_path = selection_path.parent / "xvoice.json"
    plan = stage_plan(out_dir, selection, args.characters, args.force)
    characters = build_characters(selection, plan, load_json(xvoice_path) if xvoice_path.is_file() else None)
    log.info("plan: %d characters, %d lines -> %s", len(characters), sum(len(c["lines"]) for c in characters),
             out_dir / "plan.json")
    if args.stop_after == "plan":
        return 0
    scorer = w0b.Scorer(args.device)
    try:
        fish = stage_fish(out_dir, characters, scorer, cfg, args.force)
        if args.stop_after == "fish":
            return 0
        espeech = stage_espeech(out_dir, characters, fish, scorer, cfg, args.device, args.force,
                                reuse_dir=selection_path.parent)
        if args.stop_after == "espeech":
            return 0
    finally:
        scorer.close()
    stage_listen(out_dir, characters, fish, espeech, args.force)
    stage_report(out_dir, characters, plan, fish, espeech)
    log.info("report %s, listening pack %s", out_dir / "report_0c_fish.md", out_dir / "listen" / "listen_index.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
