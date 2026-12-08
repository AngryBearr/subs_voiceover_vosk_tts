"""Read-only replay of saved gender flips; writes only output/exp_m9_gender/replay_report.md.

No audio inference or source-cache writes. Saved ensemble probabilities are available only for saved
flips/hints: clean-line agreement uses the audit's cached ResNet gender scores, explicitly reported as
a proxy, not an exact re-run of the ensemble. Audit similarity classes are not human truth labels.

    subs_env/bin/python -m research.line_gender_guard_replay
"""
from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

from stt import line_gender, voice_audit
from stt.acoustic import load_acoustic
from stt.line_prints import LinePrintCache
from stt.reference import clean_caption_line
from stt.sdh_eval import _GENERIC, _LABEL
from utils.srt_to_json import parse_srt_file

STORAGE = Path("/media/angrybear/new_large_storage")
ROOTS = (STORAGE / "exp_m7_wave5_verify", STORAGE / "STT_listen_2026-12-02_m6")
SURVIVOR = STORAGE / "Survivor"
REPORT = Path("output/exp_m9_gender/replay_report.md")


def read_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def cached_prints(folder: Path, cues: list[dict[str, Any]], sha: str) -> dict[int, np.ndarray]:
    """Only cache.get: missing/stale evidence is never inferred or saved."""
    offset = float(read_json(folder / "source.json", {}).get("start") or 0) * 1000
    out: dict[int, np.ndarray] = {}
    locations = (folder, voice_audit.cache_root(folder, Path("output/exp_m7_w0/cache")))
    for location in locations:
        cache = LinePrintCache.open(location, voice_audit.CACHE_KEY, audio_path=folder / "audio.wav",
                                    offset_ms=offset, model_sha256=sha,
                                    max_s=voice_audit.MAX_S, min_s=voice_audit.MIN_S)
        out.update({c["index"]: vector for c in cues
                    if (vector := cache.get(int(c["start"]), int(c["end"]))) is not None})
    return out


def replay(folder: Path, audit: Mapping[str, Any], sha: str) -> dict[str, Any]:
    cues = read_json(folder / "subs.en.json")
    speakers = read_json(folder / "speakers.json")
    saved = read_json(folder / "line_gender.json", {}).get("voice_override", {})
    by_span = {tuple(row["span"]): row["p_female"] for row in audit.get("cues_detail", [])
               if row.get("p_female") is not None}
    # Keep only saved override candidates. Audit-only clean scores supply their side of .5 without
    # creating new .9 candidates from a different classifier.
    p = {c["index"]: min(0.899, max(0.101, by_span[(c["start"], c["end"])]))
         for c in cues if (c["start"], c["end"]) in by_span}
    candidates = saved.get("cues", []) + saved.get("distorted_hints", []) + saved.get("own_voice_hints", [])
    p.update({c["index"]: c["p_female"] for c in candidates})
    prints = cached_prints(folder, cues, sha)
    acoustic = load_acoustic(folder / "acoustic.json", cues=cues) if (folder / "acoustic.json").is_file() else None
    options = {"threshold": saved.get("threshold") or 2., "skip_speakers": set(saved.get("hosts", [])),
               "acoustic_data": acoustic}
    before = line_gender.override(copy.deepcopy(cues), speakers, p, **options)
    hints: list[dict[str, Any]] = []
    after = line_gender.override(copy.deepcopy(cues), speakers, p, line_prints=prints, own_hints_out=hints, **options)
    names = {s["id"]: s.get("name") or s.get("label_ru") or s["id"] for s in speakers}
    return {"folder": folder, "cues": cues, "speakers": speakers, "saved": len(candidates),
            "raw": line_gender.raw_flips(cues, speakers, p, **options), "before": before, "after": after,
            "hints": hints, "prints": len(prints), "scored": len(p), "audit": bool(by_span), "names": names}


def sdh_truth(folder: Path, cues: list[dict[str, Any]]) -> tuple[dict[int, str], str]:
    """Conservative text-and-time matches to SDH person labels; gender from the separate season cast."""
    cast_path = next(iter(sorted(folder.parent.glob("*.cast.json"))), None)
    if cast_path is None:
        return {}, "no season cast with label genders"
    genders: dict[str, set[str]] = {}
    for person in read_json(cast_path, {}).get("cast", []):
        if person.get("gender") not in ("male", "female"):
            continue
        name = person.get("name") or ""
        for alias in [name, name.split(" ")[0], *person.get("aliases", [])]:
            genders.setdefault(alias.upper().strip(), set()).add(person["gender"])
    source = folder / "subs.source.en.srt"
    if not source.is_file():
        code = re.search(r"(S(?:10|51))[ ._-]?(E\d+)", folder.name, re.I)
        source = (SURVIVOR / "training_data_sdh/subs_train" / code[1].upper()
                  / f"{code[1].upper()}{code[2].upper()}.sdh.srt") if code else source
    if not source.is_file():
        return {}, "no SDH source"
    truth: dict[int, set[str]] = {}
    for item in parse_srt_file(str(source)):
        text = " ".join(item["text"])
        plain = re.sub(r"<[^>]+>", "", text)
        match = _LABEL.match(plain)
        if not match or match[1].strip() in _GENERIC:
            continue
        choices = genders.get(match[1].strip(), set())
        if len(choices) != 1:
            continue
        expected = next(iter(choices))
        spoken = clean_caption_line(plain).lower()
        if not spoken.strip():
            continue
        for cue in cues:
            overlap = min(item["end"], cue["end"]) - max(item["start"], cue["start"])
            if overlap < 0.5 * max(1, cue["end"] - cue["start"]):
                continue
            actual = clean_caption_line(" ".join(cue.get("text") or [])).lower()
            if SequenceMatcher(None, spoken, actual, autojunk=False).ratio() >= 0.6:
                truth.setdefault(cue["index"], set()).add(expected)
    return {idx: next(iter(values)) for idx, values in truth.items() if len(values) == 1}, str(source)


def main() -> int:
    audits: dict[str, dict[str, Any]] = {}
    audit_files = [Path("output/exp_m7_w0/baseline_audit.json"), *sorted(ROOTS[0].glob("*audit.json"))]
    for path in audit_files:
        for entry in read_json(path, {}).get("episodes", []):
            audits[entry["path"]] = entry
    sha = voice_audit.model_sha256()
    episodes = sorted({p.parent for root in ROOTS for p in root.rglob("subs.en.json")
                       if (p.parent / "speakers.json").is_file() and (p.parent / "audio.wav").is_file()})
    rows = [replay(folder, audits.get(str(folder), {}), sha) for folder in episodes]
    before_n = sum(len(row["before"]) for row in rows)
    after_n = sum(len(row["after"]) for row in rows)
    report = [
        "# Own-voice gender guard: saved-episode replay", "",
        "## Method and limitations", "",
        "- Read-only: existing JSON and matching `audit.resnet293-ft` caches only; no inference, downloads, "
        "audio decoding, cache saves, or source mutations.",
        "- Saved ensemble probabilities reproduce saved flips and distorted hints. Probabilities of all other "
        "lines were not saved: their side of 0.5 comes from the audit's ResNet classifier. This is a saved-candidate "
        "replay with proxy clean-line agreement, not a complete ensemble re-run. Previously smoothed raw candidates "
        "not saved in metadata cannot be reconstructed.",
        "- Audit `likely_*` similarity classes are not ground truth. No per-cue human label file establishing the "
        "earlier 58 true / 5 false split was found in these inputs. Only the explicitly supplied Frank/Murphy "
        "diagnoses and separately matched SDH labels are treated as labelled evidence.",
        f"- Model SHA256: `{sha}`.", "",
        "## Saved episodes", "",
        "| Episode | Saved flips + hints | Current baseline | Guarded | Guard hints | Cached prints | Scored lines |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        report.append(f"| {row['folder'].name} | {row['saved']} | {len(row['before'])} | {len(row['after'])} | "
                      f"{len(row['hints'])} | {row['prints']} | {row['scored']} |")
    report += ["", f"Total saved candidates: **{sum(r['saved'] for r in rows)}**; current baseline "
               f"**{before_n}** -> guarded **{after_n}**; cancelled "
               f"**{sum(len(r['hints']) for r in rows)}**.", "",
               "The historical 63-candidate audit and earlier 55/60 baseline are not interchangeable denominators. "
               "The table reports the available saved inputs and current distortion/smoothing decisions; "
               "the earlier 55/60 result was not reproduced.", "",
               "### Cancelled candidates", "",
               "| Episode / line | Speaker | Own cosine | Best opposite cosine | Card agreement |",
               "|---|---|---:|---:|---:|"]
    for row in rows:
        for hint in row["hints"]:
            other = hint["best_new_cos"]
            report.append(f"| {row['folder'].name} #{hint['index']} | {row['names'][hint['speaker']]} | "
                          f"{hint['own_cos']:.4f} | {other if other is None else f'{other:.4f}'} | "
                          f"{hint['agree_share']:.4f} ({hint['agree_n']} lines) |")
    frank = next((r for r in rows if "Race.S01E02" in r["folder"].name), None)
    frank_ok = frank is not None and any(h["index"] == 109 for h in frank["hints"]) \
        and 109 not in {c["index"] for c in frank["after"]}
    report += ["", f"Frank TAR S01E02 #109: **{'cancelled' if frank_ok else 'NOT validated'}** "
               "(false flip identified in the assignment and documented in `docs/history.md`)."]
    murphy = next((r for r in rows if "Superman" in r["folder"].name), None)
    if murphy:
        before = {c["index"] for c in murphy["before"] if "Murphy" in murphy["names"][c["speaker"]]}
        after = {c["index"] for c in murphy["after"] if "Murphy" in murphy["names"][c["speaker"]]}
        report += [f"Dr. Murphy wrong-card flips: **{len(before)} -> {len(after)}**, "
                   f"lost **{len(before - after)}**; retained indices `{sorted(after)}`.",
                   "Murphy is female despite the saved male card; these preserved flips are the required "
                   "known-true counterexample. The other cancelled lines need independent listening/labels; "
                   "zero true flips lost across the entire audit is **not established** by these files."]
    report += ["", "## S51 / S10 SDH discovery", "",
               "SDH matches require a unique cast gender, >=50% cue-time overlap and >=0.6 text similarity. "
               "The season cast is a separate label-to-gender source, not the predicted speaker card. "
               "Missing prints are not inferred: an unchanged result without candidate prints is not validation "
               "of the guard's sensitivity.", "",
               "| Episode | SDH-labelled matched cues | Baseline labelled flips (true / false) | Guarded "
               "labelled flips (true / false) | Cached prints | Label source |",
               "|---|---:|---:|---:|---:|---|"]
    sdh_folders = sorted({p.parent for p in SURVIVOR.rglob("subs.en.json")
                          if re.search(r"S(?:51|10)[ ._-]?E\d+", p.parent.name, re.I)
                          and (p.parent / "speakers.json").is_file() and (p.parent / "audio.wav").is_file()})
    for folder in sdh_folders:
        row = replay(folder, audits.get(str(folder), {}), sha)
        truth, source = sdh_truth(folder, row["cues"])
        stats = []
        for changes in (row["before"], row["after"]):
            matched = [c for c in changes if c["index"] in truth]
            good = sum(c["gender"] == truth[c["index"]] for c in matched)
            stats.append(f"{good} / {len(matched) - good}")
        report.append(f"| {folder.name} | {len(truth)} | {stats[0]} | {stats[1]} | {row['prints']} | {source} |")
    s10 = sum(bool(re.search(r"S10[ ._-]?E", f.name, re.I)) for f in sdh_folders)
    report += ["", f"Found {len(sdh_folders)} complete S51/S10 episode folders; S10: {s10}. "
               "S10 subtitle archives alone do not supply saved episode audio/cards/prints.", "",
               "## Input provenance", "",
               *[f"- Episode root: `{root}`" for root in ROOTS],
               f"- SDH search root: `{SURVIVOR}`",
               *[f"- Audit: `{path}`" for path in audit_files if path.is_file()], ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(f"{REPORT}: {before_n} -> {after_n} flips; Frank cancelled={frank_ok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
