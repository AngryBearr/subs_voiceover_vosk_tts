"""CPU-only scoring of saved emotion_bench_run/1 results.

Run: subs_env/bin/python -m research.emotion_bench_eval --pack PACK --runs-dir RUNS --out REPORT.md

Soft F1 deterministically replaces the primary gold label with the alternative only
when that alternative matches the prediction (after mapping for five-class scores).
Macro F1 averages ALL fixed 5/9 classes; absent classes contribute zero. Empty
slices return None, not a perfect score. Binary metrics and neutral FAR use strict
primary cores, not lossy TTS moods or alternatives. Unknown predictions never earn
neutral credit. All rates include their numerator/denominator in the JSON report.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from research.emotion_taxonomy import (
    CORE_EMOTIONS,
    DELIVERY_TAGS,
    GUARD_REASONS,
    map_core_to_tts_mood,
)
from utils.atomic_io import write_text_atomic

Row = dict[str, Any]
MOODS = ("neutral", "sad", "angry", "fearful", "happy")
EXTRA = ("surprise", "disgust", "amusement", "weary")
SCORED_TAGS = (
    "whisper", "shout", "voice_break", "laugh", "breath", "tense",
    "sarcastic", "hesitant", "pleading", "face_only",
)
GATE_ORDER = (
    "gate_determinism", "gate_vram", "gate_speed", "gate_neutral_far", "gate_nonspeech_c14",
)
SEMANTICS = (
    "Strict accuracy/F1 use primary gold; soft uses matching alternative as effective gold. "
    "Macro averages fixed 5/9 classes (absent=0); empty slices=N/A. "
    "Binary emotion, extra recalls and neutral FAR use strict primary cores; "
    "keyword-free reports both exact-soft and binary emotion recall. "
    "Intensity MAE includes only pairs with both cores emotional. Delivery micro-F1 "
    "uses exactly ten declared tags (not firm); zero-positive F1=0, empty=N/A. "
    "Pairs require every member labeled, strict core+intensity correctness and predicted contrast; "
    "split summaries exclude cross-split pairs. Neutral intensity None and 0 are equivalent. "
    "Unknown predictions get no neutral or emotional credit: neutral gold counts a false alarm, "
    "emotional gold counts a miss; parse_failed is scored as unknown without changing decisions. "
    "Primary ranking: ordered all-pack gates (neutral FAR on all), then held-out eval soft "
    "5/9 F1, eval FAR, all-pack time, arm ID. Hybrid selection and tau fitting use dev only "
    "(including latency); other hybrids are exploratory, excluded from primary ranking. "
    "Pair metrics are diagnostic only; cross-split pairs are excluded from dev/eval. "
    "Neutral samples are small (benchmark n=4 per split); actual n is reported, not a guarantee. "
    "VRAM/speed gates apply only to CUDA (otherwise literal n/a); sequential_max_mb does not "
    "prove co-residency. Dev gates exclude whole-pack-only VRAM/determinism evidence. "
    "Hybrid timing_by_split summarizes frozen final predictions without rerouting. "
    "Top-level parse failures use all saved predictions (parse_failed_n); metrics use scored slice n. "
    "Missing annotation complete is incomplete."
)


def _number(
    value: Any, name: str, *, maximum: float | None = None, nonnegative: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: expected a number")
    value = float(value)
    if not math.isfinite(value) or (nonnegative and value < 0) or (maximum is not None and value > maximum):
        kind = "nonnegative" if nonnegative else "numeric"
        raise ValueError(f"{name}: invalid finite {kind} value")
    return value


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def _nonspeech(item: Mapping[str, Any], clip: Mapping[str, Any]) -> bool:
    # c14 was manually identified as an instrument-only annotation error.
    return clip["gid"] == "c14" or any(
        row.get("non_speech") is True or row.get("nonspeech") is True
        or row.get("speech") is False or row.get("bucket") in ("nonspeech", "non_speech")
        for row in (item, clip, item.get("meta", {}))
    )


def _dedupe_gold(items: Sequence[Mapping[str, Any]]) -> list[Row]:
    unique: dict[str, Row] = {}
    keys = ("core", "alt", "intensity", "delivery", "complete", "unclear")
    for item in items:
        gid = item.get("gid", item.get("group"))
        if not isinstance(gid, str) or not gid:
            raise ValueError("Gold item has no group/gid")
        row = {**item, "gid": gid}
        if gid in unique and any(unique[gid].get(k) != row.get(k) for k in keys):
            raise ValueError(f"Conflicting duplicate annotation: {gid}")
        unique.setdefault(gid, row)
    return list(unique.values())


def _validate_label(row: Mapping[str, Any], name: str, *, prediction: bool = False) -> None:
    core = row.get("core")
    allowed = (*CORE_EMOTIONS, "unknown") if prediction else CORE_EMOTIONS
    if core not in allowed:
        raise ValueError(f"{name}: invalid core {core!r}")
    tags = row.get("delivery")
    if not isinstance(tags, list) or any(tag not in DELIVERY_TAGS for tag in tags):
        raise ValueError(f"{name}: invalid delivery")
    try:
        map_core_to_tts_mood(core, row.get("intensity"), tags)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc
    alt = row.get("alt")
    # Guards may replace the predicted core with neutral while retaining the
    # original alternative (including neutral); taxonomy.apply_guards permits it.
    if alt is not None and (alt not in CORE_EMOTIONS or (alt == core and not prediction)):
        raise ValueError(f"{name}: invalid alternative")


def _exclusion_reason(item: Mapping[str, Any] | None, clip: Mapping[str, Any]) -> str | None:
    if _nonspeech(item or {}, clip):
        return "non_speech:c14" if clip["gid"] == "c14" else "non_speech"
    if item is None:
        return "unrated"
    if item.get("excluded") or clip.get("excluded"):
        return clip.get("exclusion_reason") or "excluded"
    if item.get("unclear"):
        return "unclear"
    return "incomplete" if not item.get("complete", False) else None


def _scored_gold(items: Sequence[Mapping[str, Any]], clips: Mapping[str, Row]) -> list[Row]:
    """Apply the same quality subset before label validation in evaluation and fitting."""
    valid = []
    for item in _dedupe_gold(items):
        gid = item["gid"]
        if gid not in clips:
            raise ValueError(f"Gold has unknown gid: {gid}")
        if _exclusion_reason(item, clips[gid]) is not None:
            continue
        _validate_label(item, f"gold {gid}")
        valid.append(item)
    return valid


def load_gold_and_clips(pack_dir: str | Path) -> tuple[list[Row], dict[str, Row]]:
    """Return (unique valid gold rows, ALL clips keyed by gid).

    Gold ``items[].group`` joins ``clips[].gid``; ``repeats`` are consistency
    checks, never extra examples. Copies of clips retain original metadata and
    add ``excluded``, ``exclusion_reason``, ``non_speech`` and ``gold_item``.
    Returned gold rows materialize split/bucket/show/pair_id from the authoritative
    clip, falling back to annotation meta then top-level metadata if absent there.
    c14/explicit non-speech is excluded from quality but retained for guard tests.
    Ordinary unclear/incomplete/unrated speech is NOT inferred to be non-speech.
    Identical duplicate annotations/clips are counted once; conflicts raise.
    """
    pack = Path(pack_dir)
    gold = json.loads((pack / "gold.json").read_text(encoding="utf-8"))
    manifest = json.loads((pack / "clips.json").read_text(encoding="utf-8"))
    if not isinstance(gold, dict) or not isinstance(gold.get("items"), list):
        raise ValueError("gold.json: expected object with items list")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("clips"), list):
        raise ValueError("clips.json: expected object with clips list")
    clips: dict[str, Row] = {}
    for original in manifest["clips"]:
        gid = original.get("gid")
        if not isinstance(gid, str) or not gid:
            raise ValueError("Clip has no gid")
        if gid in clips and clips[gid] != original:
            raise ValueError(f"Conflicting duplicate clip: {gid}")
        clips[gid] = copy.deepcopy(original)
    annotations = {item["gid"]: item for item in _dedupe_gold(gold["items"])}
    if annotations.keys() - clips.keys():
        raise ValueError(f"Gold has unknown gids: {sorted(annotations.keys() - clips.keys())}")
    valid = []
    for gid, clip in clips.items():
        item = annotations.get(gid)
        if item is not None:
            metadata = {key: clip.get(key, item.get("meta", {}).get(key, item.get(key)))
                        for key in ("split", "bucket", "show", "pair_id")}
            clip.update(metadata)
            item = {**item, **metadata}
        nonspeech = _nonspeech(item or {}, clip)
        reason = _exclusion_reason(item, clip)
        if reason is None:
            _validate_label(item, f"gold {gid}")
            valid.append(copy.deepcopy(item))
        clip.update(excluded=reason is not None, exclusion_reason=reason,
                    non_speech=nonspeech, gold_item=copy.deepcopy(item))
    return valid, clips


def _validate_run(run: Mapping[str, Any], clips: Mapping[str, Row]) -> None:
    if run.get("schema") != "emotion_bench_run/1":
        raise ValueError("Expected schema emotion_bench_run/1")
    for key in ("arm_id", "model_id", "audio_mode"):
        if not isinstance(run.get(key), str) or not run[key]:
            raise ValueError(f"Run: missing/invalid {key}")
    if not isinstance(run.get("modalities"), list) or not run["modalities"] \
            or any(not isinstance(v, str) for v in run["modalities"]):
        raise ValueError("Run: invalid modalities")
    if type(run.get("uses_text")) is not bool:
        raise ValueError("Run: invalid uses_text")
    if type(run.get("repeat_runs")) is not int or run["repeat_runs"] < 1:
        raise ValueError("Run: invalid repeat_runs")
    predictions = run.get("predictions")
    if not isinstance(predictions, dict):
        raise ValueError("Run: predictions must be keyed by gid")
    missing = clips.keys() - predictions.keys()
    if missing:
        raise ValueError(f"{run['arm_id']}: missing predictions: {', '.join(sorted(missing))}")
    for gid in clips:
        pred = predictions[gid]
        if not isinstance(pred, dict):
            raise ValueError(f"{gid}: prediction must be an object")
        required = {"cue", "core", "alt", "intensity", "delivery", "confidence",
                    "guard", "final", "raw", "latency_ms"}
        if required - pred.keys():
            raise ValueError(f"{gid}: missing prediction fields: {sorted(required - pred.keys())}")
        _validate_label(pred, f"prediction {gid}", prediction=True)
        if type(pred.get("cue")) is not int:
            raise ValueError(f"{gid}: invalid cue")
        _number(pred.get("confidence"), f"{gid}.confidence", maximum=1)
        _number(pred.get("latency_ms"), f"{gid}.latency_ms")
        if not isinstance(pred.get("guard"), list) \
                or any(g not in GUARD_REASONS for g in pred["guard"]):
            raise ValueError(f"{gid}: invalid guard")
        final = pred.get("final")
        if not isinstance(final, dict) or final.get("tts_mood") not in MOODS \
                or type(final.get("strength")) is not int or final["strength"] not in range(4) \
                or any(type(final.get(k)) is not bool for k in ("whisper", "shout")):
            raise ValueError(f"{gid}: invalid final")
        raw = pred.get("raw")
        if not isinstance(raw, dict) or raw.get("core") not in (*CORE_EMOTIONS, "unknown"):
            raise ValueError(f"{gid}: invalid raw core")
        raw_required = {"core", "scores", "events", "arousal", "dominance", "valence", "raw_output"}
        if raw_required - raw.keys():
            raise ValueError(f"{gid}: missing raw fields: {sorted(raw_required - raw.keys())}")
        for key in ("scores", "events"):
            values = raw[key]
            if not isinstance(values, dict):
                raise ValueError(f"{gid}: invalid raw.{key}")
            for label, value in values.items():
                if key == "scores" and label not in (*CORE_EMOTIONS, "unknown"):
                    raise ValueError(f"{gid}: invalid raw score label {label!r}")
                _number(value, f"{gid}.raw.{key}.{label}", maximum=1)
        for key in ("arousal", "dominance", "valence"):
            if raw.get(key) is not None:
                _number(raw[key], f"{gid}.raw.{key}", nonnegative=False)
    for section, fields in {
        "determinism": ("runs_compared", "exact_label_match_rate", "exact_final_match_rate", "max_score_delta"),
        "timing": ("cold_load_s", "total_warm_s", "n_clips", "mean_ms", "p50_ms", "p95_ms",
                   "cues_per_s", "extrapolated_1200_s"),
        "memory": ("peak_vram_mb",),
    }.items():
        if not isinstance(run.get(section), dict):
            raise ValueError(f"Run: missing {section}")
        for field in fields:
            if (section == "determinism" and field != "runs_compared"
                    and run.get("model_family") == "hybrid"
                    and run[section].get("joint_repeats_measured") is False
                    and run[section].get(field) is None):
                continue
            maximum = 1 if field.endswith("match_rate") else None
            _number(run[section].get(field), f"{section}.{field}", maximum=maximum)
    if not isinstance(run["determinism"].get("mismatched_gids"), list):
        raise ValueError("Run: missing determinism.mismatched_gids")
    if any(not isinstance(gid, str) for gid in run["determinism"]["mismatched_gids"]):
        raise ValueError("Run: invalid determinism.mismatched_gids")
    if type(run["determinism"]["runs_compared"]) is not int:
        raise ValueError("Run: runs_compared must be an integer")
    if run["determinism"]["runs_compared"] > run["repeat_runs"]:
        raise ValueError("Run: runs_compared exceeds repeat_runs")
    if not isinstance(run["memory"].get("device"), str):
        raise ValueError("Run: missing memory.device")
    if type(run["timing"]["n_clips"]) is not int:
        raise ValueError("Run: timing.n_clips must be an integer")
    if run["timing"]["n_clips"] < len(clips):
        raise ValueError("Run: timing.n_clips does not cover pack")


def model_family(run: Mapping[str, Any]) -> str:
    """Identify known model IDs, not uses_text; unknown IDs need explicit family.

    ``model_family`` may explicitly be fast/llm. Unknown models remain unknown
    and are scored, but not silently inserted into hybrid cross-products.
    """
    if run.get("model_family") in ("fast", "llm", "hybrid"):
        return str(run["model_family"])
    model = str(run.get("model_id", "")).lower()
    if any(token in model for token in (
        "qwen", "meralion", "ultravox", "phi-4-multimodal", "gemma-3n", "gemma-4", "r1-omni",
        "kimi-audio", "step-audio", "audio-flamingo", "voxtral", "salmonn",
    )):
        return "llm"
    if any(token in model for token in (
        "emotion2vec", "wav2vec2", "wavlm", "hubert", "gigaam", "ast-finetuned",
        "speechbrain", "emotion-recognition", "sensevoice",
    )):
        return "fast"
    return "unknown"


def _mood(row: Mapping[str, Any], core: str | None = None) -> str:
    core = core or row["core"]
    if core == "unknown":
        return "unknown"
    # An alternative may be emotional even when the primary was neutral.
    intensity = None if core == "neutral" else row.get("intensity") or 1
    return map_core_to_tts_mood(core, intensity, row.get("delivery", []))["tts_mood"]


def _classification_counts(
    labels: list[tuple[str, str]], classes: Sequence[str],
) -> Row:
    """Count one fixed class space; used identically for strict and soft targets."""
    counts: dict[str, Counter[str]] = {label: Counter() for label in classes}
    correct = 0
    for target, predicted in labels:
        correct += predicted == target
        for label in classes:
            counts[label]["tp"] += predicted == target == label
            counts[label]["fp"] += predicted == label and target != label
            counts[label]["fn"] += target == label and predicted != label
            counts[label]["support"] += target == label
    per_class = {}
    for label, count in counts.items():
        tp, fp, fn = count["tp"], count["fp"], count["fn"]
        per_class[label] = {**count, "precision": _ratio(tp, tp + fp),
                            "recall": _ratio(tp, tp + fn),
                            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0}
    return {"correct": correct, "accuracy": _ratio(correct, len(labels)),
            "macro_f1": sum(c["f1"] for c in per_class.values()) / len(classes) if labels else None,
            "per_class": per_class}


def _classification(rows: list[tuple[Row, Row]], classes: Sequence[str], *, moods: bool) -> Row:
    strict_labels, soft_labels = [], []
    for gold, pred in rows:
        primary = _mood(gold) if moods else gold["core"]
        predicted = _mood(pred) if moods else pred["core"]
        alt = (_mood(gold, gold["alt"]) if moods else gold["alt"]) if gold.get("alt") else None
        strict_labels.append((primary, predicted))
        soft_labels.append((alt if predicted == alt else primary, predicted))
    strict = _classification_counts(strict_labels, classes)
    soft = _classification_counts(soft_labels, classes)
    return {"n": len(rows), "correct": soft["correct"], "accuracy": soft["accuracy"],
            "strict_correct": strict["correct"], "soft_correct": soft["correct"],
            "strict_accuracy": strict["accuracy"], "strict_macro_f1": strict["macro_f1"],
            "soft_accuracy": soft["accuracy"], "soft_macro_f1": soft["macro_f1"],
            "strict_per_class": strict["per_class"], "soft_per_class": soft["per_class"],
            "per_class": soft["per_class"]}


def _neutral(rows: list[tuple[Row, Row]]) -> Row:
    neutral = [(g, p) for g, p in rows if g["core"] == "neutral"]
    fa = sum(p["core"] != "neutral" for _, p in neutral)
    return {"n": len(neutral), "false_alarms": fa, "far": _ratio(fa, len(neutral)),
            "specificity": _ratio(len(neutral) - fa, len(neutral))}


def _recall(rows: list[tuple[Row, Row]], labels: Sequence[str], *, soft: bool = False) -> Row:
    selected = [(g, p) for g, p in rows if g["core"] in labels]
    correct = sum(p["core"] == g["core"] or (soft and p["core"] != "neutral"
                                           and p["core"] == g.get("alt"))
                  for g, p in selected)
    return {"n": len(selected), "correct": correct, "recall": _ratio(correct, len(selected))}


def _metrics(gold: list[Row], predictions: Mapping[str, Row], clips: Mapping[str, Row]) -> Row:
    rows = [(g, _quality_prediction(predictions[g["gid"]])) for g in gold]
    tp = sum(g["core"] != "neutral" and p["core"] in CORE_EMOTIONS[1:] for g, p in rows)
    fp = sum(g["core"] == "neutral" and p["core"] != "neutral" for g, p in rows)
    fn = sum(g["core"] != "neutral" and p["core"] not in CORE_EMOTIONS[1:] for g, p in rows)
    emotional = [(g, p) for g, p in rows if g["core"] != "neutral"
                 and p["core"] not in ("neutral", "unknown")]
    tag_tp = sum(len(set(g["delivery"]) & set(p["delivery"]) & set(SCORED_TAGS)) for g, p in rows)
    tag_fp = sum(len((set(p["delivery"]) - set(g["delivery"])) & set(SCORED_TAGS)) for g, p in rows)
    tag_fn = sum(len((set(g["delivery"]) - set(p["delivery"])) & set(SCORED_TAGS)) for g, p in rows)
    keyword = [(g, p) for g, p in rows if clips[g["gid"]].get("bucket") == "keyword_free"]
    keyword_emotional = [(g, p) for g, p in keyword if g["core"] != "neutral"]
    friends = [(g, p) for g, p in rows if clips[g["gid"]].get("bucket") == "false_friends"]
    quiet = [(g, p) for g, p in rows if g["core"] == "anger" and "shout" not in g["delivery"]]
    loud = [(g, p) for g, p in rows if g["core"] == "anger" and "shout" in g["delivery"]]
    return {
        "n": len(rows),
        "parse_failed_count": sum(bool(p["raw"].get("parse_failed")) for _, p in rows),
        "parse_failed_rate": _ratio(sum(bool(p["raw"].get("parse_failed")) for _, p in rows), len(rows)),
        "five_class": _classification(rows, MOODS, moods=True),
        "nine_class": _classification(rows, CORE_EMOTIONS, moods=False),
        "neutral": _neutral(rows), "false_friends": _neutral(friends),
        "binary_emotion": {"tp": tp, "fp": fp, "fn": fn, "n": len(rows),
                           "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
                           "f1": _ratio(2 * tp, 2 * tp + fp + fn) if rows else None,
                           "far": _neutral(rows)["far"],
                           "unknown": sum(p["core"] == "unknown" for _, p in rows),
                           "unknown_on_emotional": sum(g["core"] != "neutral" and p["core"] == "unknown"
                                                       for g, p in rows),
                           "unknown_on_neutral": sum(g["core"] == "neutral" and p["core"] == "unknown"
                                                     for g, p in rows)},
        "extra_recall": {**{c: _recall(rows, [c]) for c in EXTRA},
                         "pooled": _recall(rows, EXTRA)},
        "keyword_free": {
            "n": len(keyword), "exact_soft": _recall(keyword, CORE_EMOTIONS[1:], soft=True),
            "binary": {"n": len(keyword_emotional),
                       "detected": sum(p["core"] in CORE_EMOTIONS[1:] for _, p in keyword_emotional),
                       "recall": _ratio(sum(p["core"] in CORE_EMOTIONS[1:] for _, p in keyword_emotional),
                                        len(keyword_emotional))},
        },
        "intensity": {"n": len(emotional), "mae": _ratio(
            sum(abs(g["intensity"] - p["intensity"]) for g, p in emotional), len(emotional))},
        "delivery": {"n": len(rows), "tags": list(SCORED_TAGS), "tp": tag_tp,
                     "fp": tag_fp, "fn": tag_fn,
                     "micro_f1": (2 * tag_tp / (2 * tag_tp + tag_fp + tag_fn)
                                  if tag_tp + tag_fp + tag_fn else 0.0) if rows else None},
        "anger_shout": {
            "quiet_n": len(quiet), "quiet_pred_shout": sum("shout" in p["delivery"] for _, p in quiet),
            "quiet_pred_not_anger": sum(p["core"] != "anger" for _, p in quiet),
            "loud_n": len(loud), "loud_pred_not_shout": sum("shout" not in p["delivery"] for _, p in loud),
            "loud_pred_not_anger": sum(p["core"] != "anger" for _, p in loud),
            "definition": "quiet=gold anger without shout; loud=gold anger with shout",
        },
    }


def _quality_prediction(pred: Mapping[str, Any]) -> Row:
    """Keep saved decisions intact; failed parsing cannot earn quality credit."""
    if pred["raw"].get("parse_failed"):
        return {**pred, "core": "unknown", "intensity": None, "delivery": []}
    return dict(pred)


def _guard_test(pred: Mapping[str, Any]) -> bool:
    return (pred["core"] == "neutral" or "music" in pred["guard"]) \
        and not pred["final"]["whisper"] and not pred["final"]["shout"] \
        and not pred["raw"].get("parse_failed", False)


def _deterministic(run: Mapping[str, Any]) -> bool:
    det = run["determinism"]
    return det.get("runs_compared", 0) >= 2 \
        and det.get("exact_label_match_rate") == 1.0 \
        and det.get("exact_final_match_rate") == 1.0 \
        and not det.get("mismatched_gids", ["missing"]) \
        and det.get("max_score_delta") is not None and det["max_score_delta"] < 1e-4 \
        and run.get("cold_verify", {}).get("passed") is not False


def _cold_evidence(run: Mapping[str, Any]) -> Row:
    evidence = copy.deepcopy(run.get("cold_verify", {}))
    passed = evidence.get("passed")
    return {**evidence, "passed": passed,
            "status": "pass" if passed is True else "fail" if passed is False else "n/a"}


def _gates(
    run: Mapping[str, Any], metrics: Row, clips: Mapping[str, Row], *, scope: str = "all",
) -> Row:
    timing, memory = run["timing"], run["memory"]
    controls = [gid for gid, clip in clips.items() if clip.get("non_speech") or gid == "c14"]
    failed = [gid for gid in controls if not _guard_test(run["predictions"][gid])]
    neutral = metrics["neutral"]
    cuda = memory["device"].lower().startswith("cuda")
    sequential = "sequential_max_mb" in memory
    return {
        "gate_determinism": _deterministic(run) if scope != "dev" else "n/a",
        "gate_vram": memory["peak_vram_mb"] <= 12288 if cuda and scope != "dev" else "n/a",
        "fits_6gb_coresident": memory["peak_vram_mb"] <= 6144
        if cuda and not sequential and scope != "dev" else None,
        "gate_speed": timing["extrapolated_1200_s"] <= 300 if cuda else "n/a",
        "under_240s": timing["extrapolated_1200_s"] < 240 if cuda else None,
        "scope": scope,
        "unavailable_for_dev": ["gate_determinism", "gate_vram"] if scope == "dev" else [],
        "gate_neutral_far": (neutral["false_alarms"] <= 1 or neutral["far"] <= 0.15)
        if neutral["n"] else None,
        "gate_nonspeech_c14": not failed if controls else None,
        "c14_music_evidence": {
            gid: {"music_probability": run["predictions"][gid]["raw"].get("events", {}).get("music"),
                  "music_guard": "music" in run["predictions"][gid]["guard"]}
            for gid in controls if gid == "c14"
        },
        "nonspeech": {"n": len(controls), "passed": len(controls) - len(failed),
                      "gids": controls, "failed_gids": failed},
    }


def _show(clip: Mapping[str, Any]) -> str:
    show = clip.get("show", "unknown")
    if show == "Survivor":
        return f"Survivor [{clip.get('split', 'unknown')}]"
    return "Death Note [JA]" if show == "Death Note" else str(show)


def _core_intensity(row: Mapping[str, Any]) -> tuple[str, int | None]:
    return row["core"], 0 if row["core"] == "neutral" else row["intensity"]


def _pairs(
    gold: list[Row], predictions: Mapping[str, Row], clips: Mapping[str, Row],
    *, split: str | None = None,
) -> Row:
    groups: dict[str, list[str]] = defaultdict(list)
    labeled = {g["gid"]: g for g in gold}
    for gid, clip in clips.items():
        if clip.get("bucket") == "same_words_pairs" and clip.get("pair_id"):
            groups[str(clip["pair_id"])].append(gid)
    details, cross_split = [], []
    for pair, gids in sorted(groups.items()):
        if split is not None and any(clips[gid].get("split") != split for gid in gids):
            if len({clips[gid].get("split") for gid in gids}) > 1:
                cross_split.append(pair)
            continue
        complete = len(gids) >= 2 and all(gid in labeled for gid in gids)
        contrast = complete and len({_core_intensity(labeled[g]) for g in gids}) > 1
        predicted_contrast = len({_core_intensity(_quality_prediction(predictions[g])) for g in gids}) > 1
        matched = contrast and predicted_contrast and all(
            _core_intensity(_quality_prediction(predictions[g])) == _core_intensity(labeled[g]) for g in gids
        )
        details.append({"pair_id": pair, "gids": gids, "fully_labeled": complete,
                        "gold_contrast": contrast, "predicted_contrast": predicted_contrast,
                        "matched": matched})
    eligible = [d for d in details if d["gold_contrast"]]
    matched_n = sum(d["matched"] for d in eligible)
    return {"n": len(eligible), "diagnostic_only": True, "cross_split_excluded": cross_split,
            "scope_note": "Cross-split pairs are excluded from dev/eval, so split n may be zero.",
            "fully_labeled": sum(d["fully_labeled"] for d in details),
            "matched": matched_n, "accuracy": _ratio(matched_n, len(eligible)), "details": details}


def evaluate_arm(
    run: Mapping[str, Any], gold_items: Sequence[Mapping[str, Any]], clips_by_gid: Mapping[str, Row],
) -> Row:
    """Score one complete saved run; missing/malformed predictions raise ValueError.

    Return metrics for all/dev/eval, per-show slices, ordered gates, pair/clip
    diagnostics and resource measurements. No models are loaded; inputs are not mutated.
    """
    _validate_run(run, clips_by_gid)
    gold = _scored_gold(gold_items, clips_by_gid)
    predictions = run["predictions"]
    splits = {split: _metrics(
        gold if split == "all" else [g for g in gold if clips_by_gid[g["gid"]].get("split") == split],
        predictions, clips_by_gid,
    ) for split in ("all", "dev", "eval")}
    for split, metrics in splits.items():
        metrics["same_words_pairs"] = _pairs(
            gold, predictions, clips_by_gid, split=None if split == "all" else split,
        )
    shows = set(_show(c) for c in clips_by_gid.values()) | {
        "Survivor [dev]", "Survivor [eval]", "Amazing Race", "Death Note [JA]", "Superman Doomsday",
    }
    per_clip = []
    labeled = {g["gid"]: g for g in gold}
    for gid, clip in sorted(clips_by_gid.items()):
        g, decision = labeled.get(gid), predictions[gid]
        p = _quality_prediction(decision)
        errors = []
        if g:
            if p["core"] != g["core"]:
                errors.append("core_strict")
            if p["core"] not in (g["core"], g.get("alt")):
                errors.append("core_soft")
            if _core_intensity(g)[1] != _core_intensity(p)[1]:
                errors.append("intensity")
            if set(g["delivery"]) != set(p["delivery"]):
                errors.append("delivery")
        elif (clip.get("non_speech") or gid == "c14") and not _guard_test(p):
            errors.append("nonspeech")
        per_clip.append({
            "gid": gid, "gold": {k: g.get(k) for k in ("core", "alt", "intensity", "delivery")} if g else None,
            "prediction": {k: decision.get(k) for k in ("core", "alt", "intensity", "delivery", "guard")},
            "quality_core": p["core"], "parse_failed": bool(p["raw"].get("parse_failed")),
            "bucket": clip.get("bucket"), "show": _show(clip), "split": clip.get("split"),
            "excluded": gid not in labeled,
            "exclusion_reason": clip.get("exclusion_reason"), "errors": errors,
        })
    c11 = next((row for row in per_clip if row["gid"] == "c11"), None)
    return {
        "arm_id": run["arm_id"], "model_id": run["model_id"], "model_family": model_family(run),
        "metrics": splits, "gates": _gates(run, splits["all"], clips_by_gid),
        "per_show": {show: _metrics([g for g in gold if _show(clips_by_gid[g["gid"]]) == show],
                                    predictions, clips_by_gid) for show in sorted(shows)},
        "same_words_pairs": splits["all"]["same_words_pairs"], "per_clip": per_clip,
        "c11_face_only": {"present": c11 is not None,
                         "gold": "face_only" in (c11["gold"] or {}).get("delivery", []) if c11 else None,
                         "predicted": "face_only" in c11["prediction"]["delivery"] if c11 else None},
        "coverage": {"pack": len(clips_by_gid), "scored": len(gold), "missing": [],
                     "excluded": {gid: c.get("exclusion_reason") for gid, c in clips_by_gid.items()
                                  if c.get("excluded")}},
        "timing": copy.deepcopy(run["timing"]), "memory": copy.deepcopy(run["memory"]),
        "parse_failed_count": sum(bool(p["raw"].get("parse_failed")) for p in predictions.values()),
        "parse_failed_rate": _ratio(sum(bool(p["raw"].get("parse_failed"))
                                       for p in predictions.values()), len(predictions)),
        "parse_failed_n": len(predictions),
        "cold_verify": _cold_evidence(run)["status"],
        "cold_verify_evidence": _cold_evidence(run),
        "determinism": copy.deepcopy(run["determinism"]), "semantics": SEMANTICS,
    }


def _high_guard(pred: Mapping[str, Any]) -> bool:
    """Lock music only with independent non-speech evidence, never emotion confidence."""
    events = pred["raw"].get("events", {})
    return "music" in pred["guard"] and (
        bool(pred["raw"].get("nonspeech"))
        or (events.get("music", 0) >= .70 and events.get("speech", 1) < .15)
    )


def _routing(pred: Mapping[str, Any], clip: Mapping[str, Any], tau: float) -> list[str]:
    if _high_guard(pred):
        return []
    reasons = []
    if pred["core"] != "neutral":
        reasons.append("non_neutral")
    if pred["confidence"] < tau:
        reasons.append("low_confidence")
    if pred["core"] == "neutral":
        baseline, acoustics = clip.get("baseline", {}), clip.get("acoustics", {})
        if any(abs(baseline.get(k) or 0) >= 1.3 for k in ("z_f0", "z_rms")) \
                or (acoustics.get("pitch_range_st") or 0) >= 8:
            reasons.append("acoustic_disagreement")
        if any(pred["raw"].get("events", {}).get(k, 0) >= 0.15
               for k in ("laugh", "cry", "whisper", "shout", "sigh", "gasp",
                         "Laughter", "Cry", "Crying", "Breath")):
            reasons.append("ast_event")
    return reasons


def _neutral_prediction(pred: Mapping[str, Any]) -> Row:
    result = copy.deepcopy(dict(pred))
    result.update(core="neutral", alt=None, intensity=None, delivery=[])
    result["final"] = map_core_to_tts_mood("neutral", None, [])
    return result


def _fuse(first: Row, second: Row, mode: str) -> Row:
    if mode == "agreement" and first["core"] != second["core"]:
        return _neutral_prediction(second)
    return copy.deepcopy(second)


def _hybrid_predictions(
    first: Mapping[str, Any], second: Mapping[str, Any], clips: Mapping[str, Row],
    tau: float, mode: str,
) -> tuple[dict[str, Row], dict[str, list[str]]]:
    predictions, diagnostics = {}, {}
    for gid, clip in clips.items():
        p = first["predictions"][gid]
        reasons = _routing(p, clip, tau)
        diagnostics[gid] = reasons
        if reasons:
            chosen = _fuse(p, second["predictions"][gid], mode)
        elif _high_guard(p):
            chosen = _neutral_prediction(p)
        else:
            chosen = copy.deepcopy(p)
        chosen["latency_ms"] = p["latency_ms"] + (second["predictions"][gid]["latency_ms"] if reasons else 0)
        predictions[gid] = chosen
    return predictions, diagnostics


def _joint_determinism(first: Mapping[str, Any], second: Mapping[str, Any]) -> Row:
    a, b = first["determinism"], second["determinism"]
    exact = all(_deterministic(run) for run in (first, second))
    label_bound = max(0.0, a["exact_label_match_rate"] + b["exact_label_match_rate"] - 1)
    return {
        "runs_compared": 0, "joint_repeats_measured": False,
        "exact_label_match_rate": None, "exact_final_match_rate": None, "max_score_delta": None,
        "upstream_runs_compared": min(a["runs_compared"], b["runs_compared"]),
        "upstream_prerequisites_exact": exact,
        "upstream_label_match_lower_bound": label_bound,
        "upstream_final_match_lower_bound": max(
            0.0, a["exact_final_match_rate"] + b["exact_final_match_rate"] - 1,
        ),
        "conditional_label_match_rate": 1.0 if exact else None,
        "conditional_final_match_rate": 1.0 if exact else None,
        "simulation_assumption": "Guard decisions and routing are frozen across repeats.",
        "gate_basis": "observed_joint_repeats_required",
        "constituents": {
            run["arm_id"]: {"gate_determinism": _deterministic(run),
                            "cold_verify": _cold_evidence(run)["status"],
                            "cold_verify_evidence": _cold_evidence(run)}
            for run in (first, second)
        },
        "mismatched_gids": sorted(set(a["mismatched_gids"]) | set(b["mismatched_gids"])),
        "basis": "conditional simulation; observed joint repeats unavailable, upstream summaries only",
        "limitation": "Per-repeat guard/routing records are not supplied. Exact upstream prerequisites "
        "support conditional stability only, never pass the measured gate. "
        "This is not measured joint stability. Upstream bounds are not hybrid match rates.",
    }


def _hybrid_run(
    first: Mapping[str, Any], second: Mapping[str, Any], clips: Mapping[str, Row],
    tau: float, mode: str,
) -> tuple[Row, Row]:
    predictions, diagnostics = _hybrid_predictions(first, second, clips, tau, mode)
    # JSON tuple encoding makes (a+b,c) different from (a,b+c).
    arm = "hybrid:" + json.dumps([first["arm_id"], second["arm_id"], mode], ensure_ascii=False, separators=(",", ":"))
    sequential_max = max(first["memory"]["peak_vram_mb"], second["memory"]["peak_vram_mb"])
    devices = [r["memory"]["device"] for r in (first, second)]
    run = {
        "schema": "emotion_bench_run/1", "arm_id": arm,
        "model_id": f"{first['model_id']} -> {second['model_id']}", "model_family": "hybrid",
        "modalities": sorted(set(first["modalities"]) | set(second["modalities"])),
        "audio_mode": "sequential_simulation", "uses_text": first["uses_text"] or second["uses_text"],
        "repeat_runs": min(first["repeat_runs"], second["repeat_runs"]),
        "predictions": predictions, "determinism": _joint_determinism(first, second),
        "memory": {"peak_vram_mb": sequential_max, "sequential_max_mb": sequential_max,
                   "device": "cuda" if all(d.lower().startswith("cuda") for d in devices) else "non-cuda/mixed",
                   "constituent_devices": devices},
        "timing": _latency_timing(predictions,
                                  first["timing"]["cold_load_s"] + second["timing"]["cold_load_s"]),
    }
    reserved = [r["memory"].get("peak_vram_reserved_mb") for r in (first, second)]
    run["memory"]["peak_vram_reserved_mb_by_stage"] = {
        r["arm_id"]: value for r, value in zip((first, second), reserved)
    }
    run["memory"]["reserved_vram_evidence"] = (
        "complete" if all(v is not None for v in reserved)
        else "partial" if any(v is not None for v in reserved) else "n/a"
    )
    if all(v is not None for v in reserved):
        run["memory"]["peak_vram_reserved_mb"] = max(reserved)
    routing = {}
    for split in ("all", "dev", "eval"):
        gids = [gid for gid, c in clips.items() if split == "all" or c.get("split") == split]
        n = sum(bool(diagnostics[g]) for g in gids)
        routing[split] = {"n": len(gids), "routed": n, "fraction": _ratio(n, len(gids))}
    return run, {"tau": tau, "mode": mode, "routing": routing, "reasons_by_gid": diagnostics,
                  "reason_counts": dict(Counter(r for reasons in diagnostics.values() for r in reasons)),
                  "cost_basis": "mean saved per-clip stage1 + routed stage2 latency in this split * 1200",
                  "limitations": "Offline estimate; ignores unload/reload/transfer overhead. VRAM is sequential max, "
                  "not co-resident proof. All timing uses saved per-clip latencies in the stated split."}


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    index = (len(values) - 1) * fraction
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def _latency_timing(predictions: Mapping[str, Row], cold_load_s: float) -> Row:
    """Summarize saved final latencies without making routing decisions."""
    latencies = sorted(p["latency_ms"] for p in predictions.values())
    mean = sum(latencies) / len(latencies) if latencies else 0.0
    return {"cold_load_s": cold_load_s, "total_warm_s": sum(latencies) / 1000,
            "n_clips": len(latencies), "mean_ms": mean,
            "p50_ms": _percentile(latencies, .5), "p95_ms": _percentile(latencies, .95),
            "cues_per_s": 1000 / mean if mean else 0, "extrapolated_1200_s": mean * 1.2}


def _gate_key(gates: Mapping[str, Any]) -> tuple[int, ...]:
    # Unknown evidence ranks below a pass, above an observed failure.
    return tuple(0 if gates[g] is True else 1 if gates[g] in (None, "n/a") else 2
                 for g in GATE_ORDER)


def _quality_key(metrics: Row) -> tuple[float, float, float]:
    five = metrics["five_class"]["soft_macro_f1"]
    nine = metrics["nine_class"]["soft_macro_f1"]
    far = metrics["neutral"]["far"]
    return (-(five if five is not None else -1), -(nine if nine is not None else -1),
            far if far is not None else 1.0)


def simulate_hybrid(
    stage1_run: Mapping[str, Any], stage2_run: Mapping[str, Any],
    gold_items: Sequence[Mapping[str, Any]], clips_by_gid: Mapping[str, Row],
    *, mode: str = "refine",
) -> Row:
    """Fit on dev only, freeze tau, then evaluate all/held-out clips."""
    fit = _fit_hybrid(stage1_run, stage2_run, gold_items, clips_by_gid, mode)
    return _evaluate_hybrid(stage1_run, stage2_run, gold_items, clips_by_gid, fit)


def _fit_hybrid(
    stage1_run: Mapping[str, Any], stage2_run: Mapping[str, Any],
    gold_items: Sequence[Mapping[str, Any]], clips_by_gid: Mapping[str, Row], mode: str,
) -> Row:
    if mode not in ("refine", "agreement"):
        raise ValueError("mode must be refine or agreement")
    _validate_run(stage1_run, clips_by_gid)
    _validate_run(stage2_run, clips_by_gid)
    gold = _scored_gold(gold_items, clips_by_gid)
    dev_clips = {gid: c for gid, c in clips_by_gid.items() if c.get("split") == "dev"}
    dev_gold = [g for g in gold if g["gid"] in dev_clips]
    tau, candidates = 0.5, []
    if dev_gold:
        candidates = sorted({0.0, 1.0, *(min(1.0, math.nextafter(
            stage1_run["predictions"][gid]["confidence"], math.inf)) for gid in dev_clips)})
        choices = []
        for candidate in candidates:
            run, routing = _hybrid_run(stage1_run, stage2_run, dev_clips, candidate, mode)
            metrics = _metrics(dev_gold, run["predictions"], dev_clips)
            gates = _gates(run, metrics, dev_clips, scope="dev")
            choices.append((_gate_key(gates) + _quality_key(metrics)
                            + (routing["routing"]["all"]["routed"], candidate), candidate))
        tau = min(choices)[1]
    dev_run, _ = _hybrid_run(stage1_run, stage2_run, dev_clips, tau, mode)
    metrics = _metrics(dev_gold, dev_run["predictions"], dev_clips)
    gates = _gates(dev_run, metrics, dev_clips, scope="dev")
    return {"tau": tau, "mode": mode, "fit_split": "dev", "fit_n": len(dev_gold),
            "fit_order": "dev gates, dev soft 5/9 F1, dev FAR, dev routed count, smaller tau",
            "candidates": candidates, "fallback": None if dev_gold else "no labeled dev; tau=0.5",
            "stage1": stage1_run["arm_id"], "stage2": stage2_run["arm_id"],
            "dev_metrics": metrics, "dev_gates": gates, "dev_timing": dev_run["timing"],
            "selection_key": list(_gate_key(gates) + _quality_key(metrics)
                                  + (dev_run["timing"]["extrapolated_1200_s"], dev_run["arm_id"]))}


def _evaluate_hybrid(
    first: Mapping[str, Any], second: Mapping[str, Any],
    gold: Sequence[Mapping[str, Any]], clips: Mapping[str, Row], fit: Row,
) -> Row:
    run, hybrid = _hybrid_run(first, second, clips, fit["tau"], fit["mode"])
    result = evaluate_arm(run, gold, clips)
    hybrid.update(fit)
    result["timing_by_split"] = {
        split: _latency_timing(
            {gid: p for gid, p in run["predictions"].items()
             if split == "all" or clips[gid].get("split") == split},
            run["timing"]["cold_load_s"],
        ) for split in ("all", "dev", "eval")
    }
    result["hybrid"] = hybrid
    return result


def rank_results(results: Sequence[Row]) -> list[Row]:
    """Ordered gates, held-out eval 5/9 soft F1, FAR, speed, stable arm ID."""
    return sorted((r for r in results if r.get("selection_status") != "exploratory"),
                  key=lambda r: _gate_key(r["gates"]) + _quality_key(r["metrics"]["eval"])
                  + (r["timing"]["extrapolated_1200_s"], r["arm_id"]))


def _cell(value: Any) -> str:
    if value is None:
        return "Н/Д"
    if isinstance(value, bool):
        return "да" if value else "нет"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _fmt(value: float | None) -> str:
    return "Н/Д" if value is None else f"{value:.3f}"


def render_report(results: Sequence[Row], skipped: Sequence[str] = ()) -> str:
    """Render readable Russian comparison tables plus every per-clip error."""
    lines = ["# Сравнение детекторов эмоций", "",
             "Основной рейтинг: проверки по порядку на all (включая FAR all) → "
             "eval soft F1 (5, 9 классов) → eval FAR → время all → arm_id.",
             "Один гибрид dev-selected выбирается до оценки eval/all: проверки dev → "
             "soft F1 dev (5, 9) → FAR dev → время dev → arm_id. Остальные exploratory "
              "не входят в основной рейтинг. τ тоже подбирается только на dev, включая задержки. "
              "Проверки VRAM и детерминизма недоступны для dev (n/a): сводки всей выборки "
              "не используются в dev-ключе выбора.",
             "Нейтральная выборка мала: в benchmark n=4 на split; фактические n приведены ниже. "
             "Пары — только диагностика; пересекающие dev/eval пары исключены из обоих срезов "
             "(поэтому n=0 не означает отсутствие пар во всей выборке).",
              "Н/Д означает отсутствие примеров/данных, а не успешную проверку.",
               "Для non-cuda проверки VRAM и скорости неприменимы (n/a). "
              "Подбор τ: проверки dev → soft F1 dev (5, 9) → FAR dev → "
              "меньше вызовов второго этапа на dev → меньшее τ.",
             "Soft F1: совпавшая альтернатива заменяет основную метку; иначе основная. "
             "Строгие точность и F1 сравнивают только с основной меткой. "
             "Среднее по всем 5/9 классам, отсутствующий класс даёт 0. "
             "Бинарные метрики и FAR — по строгой основной эмоции, не по TTS. "
             "Интенсивность — только когда обе метки эмоциональные. "
             "Пустые срезы — Н/Д; F1 без положительных меток — 0. "
              "Unknown не получает зачёт эмоции: пропуск на эмоциональном эталоне, "
              "ложная тревога на нейтральном. parse_failed оценивается как unknown, "
              "но сохранённое решение не меняется. core_strict — не совпала основная метка; "
             "core_soft — не совпала даже допустимая альтернатива.", "",
             "| Место | Вариант | Проверки D/V/S/N/C14 | eval n | F1-5 | F1-9 | FAR | 1200 реплик, с |",
             "|---|---|---|---|---|---|---|---|"]
    for index, result in enumerate(rank_results(results), 1):
        metrics = result["metrics"]["eval"]
        gates = "/".join(_cell(result["gates"][g]) for g in GATE_ORDER)
        lines.append(f"| {index} | {_cell(result['arm_id'])} | {gates} | {metrics['n']} | "
                     f"{_fmt(metrics['five_class']['soft_macro_f1'])} | "
                     f"{_fmt(metrics['nine_class']['soft_macro_f1'])} | "
                     f"{_fmt(metrics['neutral']['far'])} | "
                     f"{result['timing']['extrapolated_1200_s']:.2f} |")
    exploratory = sorted((r for r in results if r.get("selection_status") == "exploratory"),
                         key=lambda r: r["arm_id"])
    lines.extend(["", "Ошибки разбора по всему сохранённому прогону, включая исключённые клипы; "
                  "знаменатель — число сохранённых прогнозов, не число оценённых gold.",
                  "", "| Вариант | Статус | Прогнозов (знаменатель) | parse_failed_count | parse_failed_rate |",
                  "|---|---|---|---|---|"])
    for result in [*rank_results(results), *exploratory]:
        lines.append(f"| {_cell(result['arm_id'])} | {result.get('selection_status', 'standalone')} | "
                     f"{result['parse_failed_n']} | {result['parse_failed_count']} | "
                     f"{_fmt(result['parse_failed_rate'])} |")
    for result in [*rank_results(results), *exploratory]:
        lines.extend(["", f"## {_cell(result['arm_id'])}", "",
                      f"Статус: {result.get('selection_status', 'standalone')}.",
                       f"cold_verify: {result['cold_verify']}.",
                      "| Срез | Классы | n | Строгая точность | Строгий macro-F1 | "
                      "Мягкая точность | Мягкий macro-F1 |", "|---|---|---|---|---|---|---|"])
        slices = {**result["metrics"], **result["per_show"]}
        for name, metrics in slices.items():
            for classes, key in ((5, "five_class"), (9, "nine_class")):
                classification = metrics[key]
                values = " | ".join(_fmt(classification[field]) for field in (
                    "strict_accuracy", "strict_macro_f1", "soft_accuracy", "soft_macro_f1",
                ))
                lines.append(f"| {_cell(name)} | {classes} | {metrics['n']} | {values} |")
        lines.extend(["", "| Срез | Оценённых n (знаменатель) | parse_failed_count / parse_failed_rate | "
                      "Нейтральные n / FA / FAR | Эмоции P/R/F1 / unknown | "
                      "Интенсивность n / MAE | Подача micro-F1 |", "|---|---|---|---|---|---|---|"])
        for name, metrics in slices.items():
            neutral, binary = metrics["neutral"], metrics["binary_emotion"]
            lines.append(f"| {_cell(name)} | {metrics['n']} | "
                         f"{metrics['parse_failed_count']} / {_fmt(metrics['parse_failed_rate'])} | "
                         f"{neutral['n']} / {neutral['false_alarms']} / {_fmt(neutral['far'])} | "
                         f"{'/'.join(_fmt(binary[k]) for k in ('precision', 'recall', 'f1'))} / "
                         f"{binary['unknown']} | "
                         f"{metrics['intensity']['n']} / {_fmt(metrics['intensity']['mae'])} | "
                         f"{_fmt(metrics['delivery']['micro_f1'])} |")
        all_metrics = result["metrics"]["all"]
        lines.extend(["", "| Дополнительный срез (all) | Верно / n | Доля |",
                      "|---|---|---|"])
        for name, recall in all_metrics["extra_recall"].items():
            lines.append(f"| {name} | {recall['correct']} / {recall['n']} | {_fmt(recall['recall'])} |")
        keyword = all_metrics["keyword_free"]
        exact, binary = keyword["exact_soft"], keyword["binary"]
        lines.append(f"| Без ключевых слов: точная эмоция (с альтернативой) | "
                     f"{exact['correct']} / {exact['n']} | {_fmt(exact['recall'])} |")
        lines.append(f"| Без ключевых слов: любая эмоция | {binary['detected']} / {binary['n']} | "
                     f"{_fmt(binary['recall'])} |")
        friends = all_metrics["false_friends"]
        lines.append(f"| Ложные друзья: нейтральная речь без ложной тревоги | "
                     f"{friends['n'] - friends['false_alarms']} / {friends['n']} | "
                     f"{_fmt(friends['specificity'])} (FAR {_fmt(friends['far'])}) |")
        for split in ("all", "dev", "eval"):
            pairs = result["metrics"][split]["same_words_pairs"]
            lines.append(f"| Пары одинаковых слов [{split}]: строгая эмоция + сила и контраст | "
                         f"{pairs['matched']} / {pairs['n']} | {_fmt(pairs['accuracy'])} |")
        control = result["gates"]["nonspeech"]
        lines.append(f"| Неречевая запись (включая c14) | {control['passed']} / {control['n']} | "
                     f"{_cell(result['gates']['gate_nonspeech_c14'])} |")
        lines.extend(["", "c14_music_evidence (не самостоятельный проход проверки): "
                      + _cell(result["gates"]["c14_music_evidence"])])
        face, anger = result["c11_face_only"], all_metrics["anger_shout"]
        lines.extend(["",
                      f"c11 face_only: эталон {_cell(face['gold'])}, прогноз {_cell(face['predicted'])}.",
                      f"Тихая злость (без gold shout): n={anger['quiet_n']}, "
                      f"ошибочный shout={anger['quiet_pred_shout']}, другая эмоция={anger['quiet_pred_not_anger']}.",
                      f"Громкая злость (с gold shout): n={anger['loud_n']}, "
                      f"пропущенный shout={anger['loud_pred_not_shout']}, "
                      f"другая эмоция={anger['loud_pred_not_anger']}.",
                       f"Пик VRAM: {result['memory']['peak_vram_mb']:.1f} MiB; "
                       f"sequential_max_mb: {_cell(result['memory'].get('sequential_max_mb'))}; "
                       f"peak_vram_reserved_mb: {_cell(result['memory'].get('peak_vram_reserved_mb'))}; "
                      f"помещается в 6 GiB: {_cell(result['gates']['fits_6gb_coresident'])}; "
                      f"быстрее 240 с: {_cell(result['gates']['under_240s'])}.",
                      f"Наблюдаемых повторов: {result['determinism']['runs_compared']}; "
                      f"совпадение меток {_fmt(result['determinism']['exact_label_match_rate'])}, "
                      f"финальных настроек {_fmt(result['determinism']['exact_final_match_rate'])}; "
                      "максимальная разница оценок "
                       + ("Н/Д" if result["determinism"]["max_score_delta"] is None else
                          f"{result['determinism']['max_score_delta']:.6g}") + "."])
        if "peak_vram_reserved_mb_by_stage" in result["memory"]:
            lines.append("peak_vram_reserved_mb_by_stage: "
                         + _cell(result["memory"]["peak_vram_reserved_mb_by_stage"])
                         + "; reserved_vram_evidence: " + result["memory"]["reserved_vram_evidence"]
                         + ". Максимум указан только при наличии обоих измерений.")
        if result.get("hybrid"):
            hybrid = result["hybrid"]
            det = result["determinism"]
            conditional = " / ".join(
                "Н/Д" if det[key] is None else f"{det[key]:.0%}"
                for key in ("conditional_label_match_rate", "conditional_final_match_rate")
            )
            lines.extend(["", f"Гибрид {hybrid['mode']}: τ={hybrid['tau']:.8g}; "
                          f"подбор только dev, n={hybrid['fit_n']}. "
                          f"Резерв без dev: {_cell(hybrid['fallback'])}.",
                          f"Условный детерминизм симуляции (метки / финальные настройки): {conditional}; "
                          f"повторов этапов (минимум): {det['upstream_runs_compared']}; "
                           f"измеренная проверка пройдена: {_cell(result['gates']['gate_determinism'])}.",
                           "Стоимость = средняя сохранённая задержка первого этапа + вызванного "
                           "второго по клипам данного среза × 1200. VRAM — sequential_max_mb, "
                           "не доказательство совместного размещения; загрузка и передача не учтены. "
                           "Совместных повторов нет: условные оценки при замороженных guards "
                           "не проходят измеренную проверку детерминизма. Music блокируется только "
                           "с независимым неречевым подтверждением, не уверенностью в эмоции.",
                           "Этапы (включая cold_verify): " + _cell(det["constituents"]),
                          "| Маршрутизация | На второй этап / всего | Доля |", "|---|---|---|"])
            for split, routing in hybrid["routing"].items():
                lines.append(f"| {split} | {routing['routed']} / {routing['n']} | "
                             f"{_fmt(routing['fraction'])} |")
            lines.extend(["", "Причины маршрутизации: " + _cell(hybrid["reason_counts"]),
                          "", "Время по финальным замороженным прогнозам, без повторной маршрутизации; "
                          "включает все клипы соответствующего среза, не только оценённые gold.",
                          "", "| Срез времени | Клипов | mean_ms | p50_ms | p95_ms | total_warm_s | "
                          "extrapolated_1200_s |", "|---|---|---|---|---|---|---|"])
            for split, timing in result["timing_by_split"].items():
                lines.append(f"| {split} | {timing['n_clips']} | "
                             + " | ".join(_fmt(timing[k]) for k in (
                                 "mean_ms", "p50_ms", "p95_ms", "total_warm_s", "extrapolated_1200_s"))
                             + " |")
        lines.extend(["", "| Клип | Срез / шоу | Эталон core (alt) / сила / подача | "
                      "Прогноз core / сила / подача | Ошибки / исключение |", "|---|---|---|---|---|"])
        for row in result["per_clip"]:
            def label_text(label: Row | None) -> str:
                if label is None:
                    return "Н/Д"
                return (f"{label['core']} (alt: {label.get('alt') or '—'}) / "
                        f"{label['intensity']} / {','.join(label['delivery'])}")
            lines.append(f"| {row['gid']} | {_cell(row['bucket'])} / {_cell(row['show'])} | "
                         f"{_cell(label_text(row['gold']))} | {_cell(label_text(row['prediction']))} | "
                         f"{_cell(', '.join(row['errors']) or row['exclusion_reason'] or '—')} |")
    if skipped:
        lines.extend(["", "## Пропущенные файлы", "", *[f"- {_cell(s)}" for s in skipped]])
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU-only оценка сохранённых детекторов эмоций")
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Markdown report")
    args = parser.parse_args(argv)
    try:
        gold, clips = load_gold_and_clips(args.pack)
        if not args.runs_dir.is_dir():
            raise ValueError(f"Нет папки прогонов: {args.runs_dir}")
        runs, results, skipped = [], [], []
        arm_ids: set[str] = set()
        partial_count = 0
        for path in sorted(args.runs_dir.glob("*.json")):
            if path.name.endswith(".cold_verify.json"):
                continue
            run = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(run, dict) or run.get("schema") != "emotion_bench_run/1":
                skipped.append(f"{path.name}: не emotion_bench_run/1")
                continue
            if isinstance(run.get("predictions"), dict):
                missing = clips.keys() - run["predictions"].keys()
                if missing:
                    partial_count += 1
                    skipped.append(f"{path.name}: partial run; missing predictions: {', '.join(sorted(missing))}")
                    continue
            cold_path = args.runs_dir / f"{run['arm_id']}.cold_verify.json"
            if cold_path.is_file():
                cold = json.loads(cold_path.read_text(encoding="utf-8"))
                if not isinstance(cold, dict) or type(cold.get("passed")) is not bool:
                    raise ValueError(f"{cold_path.name}: expected boolean passed")
                run["cold_verify"] = {**cold, "status": "pass" if cold["passed"] else "fail"}
            else:
                run["cold_verify"] = {"passed": None, "status": "n/a"}
            result = evaluate_arm(run, gold, clips)
            if run["arm_id"] in arm_ids:
                raise ValueError(f"Повтор arm_id: {run['arm_id']}")
            arm_ids.add(run["arm_id"])
            runs.append(run)
            results.append(result)
            if model_family(run) == "unknown":
                skipped.append(f"{path.name}: неизвестное семейство; без гибридов "
                               "(укажите model_family=fast/llm)")
        if not runs and not partial_count:
            raise ValueError("Не найдены прогоны emotion_bench_run/1")
        candidates = []
        for first in runs:
            for second in runs:
                if model_family(first) == "fast" and model_family(second) == "llm":
                    for mode in ("refine", "agreement"):
                        fit = _fit_hybrid(first, second, gold, clips, mode)
                        candidates.append((first, second, fit))
        # Freeze the entire Stage1 x Stage2 x mode decision BEFORE any hybrid eval/all scoring.
        selected = min(candidates, key=lambda c: c[2]["selection_key"]) if candidates else None
        for candidate in candidates:
            first, second, fit = candidate
            hybrid = _evaluate_hybrid(first, second, gold, clips, fit)
            hybrid["selection_status"] = "dev-selected" if candidate is selected else "exploratory"
            if hybrid["arm_id"] in arm_ids:
                raise ValueError(f"Коллизия arm_id: {hybrid['arm_id']}")
            arm_ids.add(hybrid["arm_id"])
            results.append(hybrid)
        results = [*rank_results(results),
                   *sorted((r for r in results if r.get("selection_status") == "exploratory"),
                           key=lambda r: r["arm_id"])]
        summary = {"schema": "emotion_bench_summary/1", "semantics": SEMANTICS,
                   "ranking": [r["arm_id"] for r in rank_results(results)],
                   "hybrid_selection": {"split": "dev", "selected": next(
                       (r["arm_id"] for r in results if r.get("selection_status") == "dev-selected"), None),
                       "order": "dev gates, dev soft 5/9 F1, dev FAR, dev time, arm_id"},
                   "results": results, "skipped": skipped}
        if args.out.name == "benchmark_summary.json":
            raise ValueError("--out должен отличаться от benchmark_summary.json")
        write_text_atomic(args.out.with_name("benchmark_summary.json"),
                          json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        write_text_atomic(args.out, render_report(results, skipped))
        print(f"Оценено вариантов: {len(results)}; эталонных реплик: {len(gold)}; отчёт: {args.out}")
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f"Ошибка оценки: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
