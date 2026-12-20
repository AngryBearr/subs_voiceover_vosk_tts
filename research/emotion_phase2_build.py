"""Build a seeded blind verification pack from emotion_detect/1 predictions.

Balance targets are preferences, not claims of statistical representativeness.
Selection uses bounded greedy restarts, never a model or a full-episode decode.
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
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from research.emotion_bench_build import (
    RATE,
    dialogue_text,
    render_clip,
    sample_windows,
    verify_no_leaks,
    verify_source_audio,
    video_bounds,
)
from research.emotion_taxonomy import (
    CORE_EMOTIONS,
    CORE_LABELS_RU,
    DELIVERY_LABELS_RU,
    DELIVERY_TAGS,
    build_phase1_label_config,
)
from ui.blind_listen import (
    KEY_NAME,
    MANIFEST_NAME,
    LabelItem,
    discover,
    write_label_manifest,
)
from utils.atomic_io import write_text_atomic

DEFAULT_SEED = 20261217
BASE = "emotion2vec_base"
FAST = "hybrid_fastgen"
LOGIT = "hybrid_logit"
AV_SINK = "hybrid_av_logit_sink"
AUDIO_SINK = "hybrid_audio_logit_sink"
AUDIO_LOGIT = "hybrid_audio_logit"
CASCADE = "hybrid_audio_av_cascade"
PREFERENCE = (CASCADE, AV_SINK, AUDIO_SINK, FAST, LOGIT, AUDIO_LOGIT, BASE)
CATEGORIES = ("agreement", "disagreement_only_llm", "disagreement_only_s1", "unique_mode", "fallback_only")
TITLE = "Проверка утверждений об эмоциях"
DESCRIPTION = "Посмотрите и послушайте выделенную реплику, затем оцените утверждение."
VERIFY_LABEL_CONFIG: dict[str, Any] = {
    "primary_label": "Совпадает ли утверждение с тем, что вы слышите и видите?",
    "choices": [
        {"id": value, "label": label, "key": str(i), "skip_intensity": True}
        for i, (value, label) in enumerate((
            ("confirmed", "Да, так и есть"), ("wrong_emotion", "Другая эмоция"),
            ("false_alarm", "Обычная речь (ложная тревога)"), ("unclear", "Не разобрать"),
        ), 1)
    ],
    "intensity_label": "", "delivery_label": "",
    "intensity_choices": [], "delivery_tags": [],
    "allow_alt": False, "allow_unclear": False, "hide_text_by_default": True,
}
AV_VARIANTS = frozenset({AV_SINK, LOGIT, FAST})
AUDIO_VARIANTS = frozenset({AUDIO_SINK, AUDIO_LOGIT, CASCADE})
MODEL_WORDS = (
    r"emotion2vec|qwen|fastgen|av_logit|audio_logit|audio_av_cascade|logit_sink|logit|meralion|"
    r"hybrid|sensevoice|gemma|voxtral|stage1|stage2"
)
FORBIDDEN = re.compile(MODEL_WORDS + r"|sink|trap|ловушк", re.I)
HIDDEN_FORBIDDEN = re.compile(r"(?<![^\W_])(?:" + MODEL_WORDS + r")(?![^\W_])", re.I)


def format_claim_ru(
    core: str, intensity: int | None = None, delivery: Sequence[str] = (), *,
    include_details: bool = False,
) -> str:
    """Use identical wording for every claim, regardless of its private origin."""
    if core not in CORE_EMOTIONS or core == "neutral":
        raise ValueError(f"A claim needs an emotional taxonomy core: {core}")
    if intensity is not None and (type(intensity) is not int or intensity not in (1, 2, 3)):
        raise ValueError("Claim intensity must be None or 1..3")
    if isinstance(delivery, str) or set(delivery) - set(DELIVERY_TAGS):
        raise ValueError("Unknown claim delivery")
    result = f"Утверждение: {CORE_LABELS_RU[core]}"
    if include_details and intensity is not None:
        result += f" — {('сдержанно', 'заметно', 'сильно')[intensity - 1]}"
    tags = list(dict.fromkeys(delivery))[:2]
    if include_details and tags:
        result += " (подача: " + ", ".join(DELIVERY_LABELS_RU[tag] for tag in tags) + ")"
    return result


def _media_path(row: Mapping[str, Any], media: str | Path | None = None) -> Path:
    path = Path(media if media is not None else row.get("source", {}).get("media", row["episode"])).expanduser()
    if not path.is_absolute():
        directory = row.get("episode_dir") or row.get("source_dir")
        if directory and (candidate := Path(directory).expanduser() / path).exists():
            return candidate.resolve()
    return path.resolve()


def cue_identity(row: Mapping[str, Any]) -> tuple[str, int]:
    """Phase 1 exclusion deliberately ignores run directories and source offsets."""
    number = row["cue"] if "cue" in row else row["index"]
    return str(_media_path(row)), int(number)


def _without_latency(value: Any) -> Any:
    """Compare inference evidence, not the runtime of an otherwise identical run."""
    if isinstance(value, Mapping):
        return {key: _without_latency(item) for key, item in value.items() if key != "latency_ms"}
    if isinstance(value, list):
        return [_without_latency(item) for item in value]
    return value


def _fusion_reasons(row: Mapping[str, Any]) -> dict[str, str]:
    if "fusion_reasons" in row:
        reasons = row["fusion_reasons"]
        if not isinstance(reasons, dict) or any(
            model not in PREFERENCE or not isinstance(reason, str) for model, reason in reasons.items()
        ):
            raise ValueError("Invalid fusion_reasons")
        return dict(reasons)
    primary, reason = row.get("primary_variant"), row.get("fusion_reason")
    return {primary: reason} if primary in PREFERENCE and isinstance(reason, str) else {}


def _absolute_window(row: Mapping[str, Any]) -> tuple[float, float]:
    origin = float(row.get("source", {}).get("start") or 0)
    return origin + float(row["start_s"]), origin + float(row["end_s"])


def load_cues(
    inputs: Sequence[Path], exclude_clips: Sequence[Path] = (),
) -> list[dict[str, Any]]:
    """Merge modes by media/cue, reject conflicting records, hard-exclude Phase 1."""
    excluded: set[tuple[str, int]] = set()
    excluded_windows: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for path in exclude_clips:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            rows = data
        elif not isinstance(data, Mapping):
            raise ValueError(f"Unsupported exclusion document: {path}")
        elif data.get("schema") == "emotion_detect/1" or "cues" in data:
            rows = data["cues"]
        elif data.get("schema") == "blind_key/1" or "items" in data:
            items = data["items"]
            values = items.values() if isinstance(items, Mapping) else items
            rows = [item.get("meta") or item for item in values]
        else:
            rows = data["clips"]
        excluded.update(cue_identity(row) for row in rows)
        for row in rows:
            if "start_s" in row and "end_s" in row:
                excluded_windows[str(_media_path(row))].append(_absolute_window(row))
    merged: dict[tuple[str, int], dict[str, Any]] = {}
    for path in inputs:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "emotion_detect/1" or not isinstance(data.get("cues"), list):
            raise ValueError(f"Expected emotion_detect/1 cues: {path}")
        for original in data["cues"]:
            identity = cue_identity(original)
            if identity in excluded:
                continue
            if excluded_windows[identity[0]]:
                start, end = _absolute_window(original)
                if any(max(start, lo) + .2 < min(end, hi)
                       for lo, hi in excluded_windows[identity[0]]):
                    continue
            row = dict(original)
            row["episode"], row["cue"] = identity
            row["source"] = dict(row["source"])
            row["source"]["media"] = str(_media_path(original))
            if str(_media_path(original, original["episode"])) != row["episode"]:
                raise ValueError(f"Episode/source media mismatch: {identity}")
            row["source_dir"] = str(Path(row["episode_dir"]).expanduser().resolve())
            row["fusion_reasons"] = _fusion_reasons(row)
            if not isinstance(row.get("variants"), dict) or not row["variants"]:
                raise ValueError(f"Missing variants: {identity}")
            if set(row["variants"]) - set(PREFERENCE):
                raise ValueError(f"Unknown variants: {sorted(row['variants'])}")
            for prediction in row["variants"].values():
                if prediction.get("core") not in (*CORE_EMOTIONS, "unknown"):
                    raise ValueError(f"Unknown prediction core: {identity}")
                if not isinstance(prediction.get("guard"), list):
                    raise ValueError(f"Missing prediction guards: {identity}")
                if prediction["core"] not in ("neutral", "unknown"):
                    format_claim_ru(prediction["core"], prediction.get("intensity"),
                                    prediction.get("delivery", []))
            if identity in merged:
                previous = merged[identity]
                for field in ("source", "source_dir", "show", "show_type", "speaker", "start_s", "end_s",
                              "duration_s", "base_guards", "text", "ru_text", "baseline", "acoustics",
                              "ocr", "non_speech", "is_speech", "speech"):
                    if previous.get(field) != row.get(field):
                        raise ValueError(f"Conflicting {field} for cue {identity}")
                for model, prediction in row["variants"].items():
                    if (model in previous["variants"]
                            and _without_latency(previous["variants"][model]) != _without_latency(prediction)):
                        raise ValueError(f"Conflicting {model} prediction for cue {identity}")
                    previous["variants"].setdefault(model, prediction)
                for model, reason in row["fusion_reasons"].items():
                    if model in previous["fusion_reasons"] and previous["fusion_reasons"][model] != reason:
                        raise ValueError(f"Conflicting {model} fusion reason for cue {identity}")
                    previous["fusion_reasons"][model] = reason
                for field in row:
                    if field != "stage1" and not field.startswith("stage2_"):
                        continue
                    if row.get(field) is not None:
                        if (previous.get(field) is not None
                                and _without_latency(previous[field]) != _without_latency(row[field])):
                            raise ValueError(f"Conflicting {field} for cue {identity}")
                        previous[field] = row[field]
                if row.get("n_frames") is not None:
                    prev_frames = previous.get("n_frames")
                    previous["n_frames"] = (row["n_frames"] if prev_frames is None
                                            else max(prev_frames, row["n_frames"]))
            else:
                row["variants"] = dict(row["variants"])
                merged[identity] = row
    return [merged[identity] for identity in sorted(merged)]


def prevalidate_cues(cues: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Probe each available media once and omit targets outside presentation bounds."""
    bounds: dict[str, dict[str, Any]] = {}
    fields = ("video_start_s", "video_end_s", "video_time_base", "video_bound_evidence")
    result = []
    for row in cues:
        media = str(_media_path(row))
        row["source"] = {**row["source"], "media": media}
        if Path(media).is_file():
            if media not in bounds:
                bounds[media] = ({field: row[field] for field in fields if field in row}
                                 if all(field in row for field in fields[:2]) else video_bounds(media))
            row.update(bounds[media])
        try:
            row["clip_windows"] = sample_windows(row)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        result.append(row)
    return result


def _eligible(row: Mapping[str, Any], min_duration_s: float = 0.0) -> bool:
    """Invalid windows and explicit non-speech never enter either selection pool."""
    try:
        times = [float(row[field]) for field in ("start_s", "end_s", "duration_s")]
        if not all(math.isfinite(value) for value in times):
            return False
        if min_duration_s > 0 and times[1] - times[0] + 1e-6 < min_duration_s:
            return False
        sample_windows(row)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    acoustics = row.get("acoustics") or {}
    predictions = [*row.get("variants", {}).values(), row.get("stage1") or {}]
    if any("music" in (pred.get("guard") or [])
           or (pred.get("raw") or {}).get("nonspeech") is True
           or pred.get("nonspeech") is True for pred in predictions):
        return False
    return (isinstance(row.get("base_guards"), list) and not row["base_guards"]
            and bool(row.get("speaker")) and not row.get("ocr")
            and not row.get("non_speech")
            and row.get("is_speech") is not False
            and row.get("speech") is not False
            and (acoustics.get("speech_s") is None or acoustics["speech_s"] > 0))


def _cascade_action(row: Mapping[str, Any]) -> str | None:
    """Cascade action recorded on the cascade stage2 output or variant prediction, if any."""
    for holder in (row.get("stage2_audio_av_cascade"), (row.get("variants") or {}).get(CASCADE)):
        action = ((holder or {}).get("raw") or {}).get("cascade_action")
        if isinstance(action, str):
            return action
    return None


def _independent_source(row: Mapping[str, Any], model: str, source: str) -> str:
    """Deduplicate cascade votes against the identical underlying arm that produced them."""
    if model == CASCADE and source == "stage2_audio_av_cascade":
        return "stage2_logit" if _cascade_action(row) == "av_sad_rescued" else "stage2_audio_logit_sink"
    return source


def claim_candidates(
    cues: Sequence[dict[str, Any]], variants: Sequence[str] | None = None,
    cores: Sequence[str] | None = None, min_duration_s: float = 0.0,
) -> list[dict[str, Any]]:
    """One option per cue/core; voting never includes guarded predictions.

    Precedence: agreement (>=2) first; then unique_mode for a singleton hybrid
    when hybrids have different allowed emotional cores; then base-only; then
    hybrid-only (including a neutral/different S1). Thus hybrid-vs-neutral can
    be LLM-only, while a genuine emotional hybrid conflict is unique_mode.
    Categories and agreement use only the requested claim variants.
    """
    _check_duration(min_duration_s)
    allowed = set(CORE_EMOTIONS) - {"neutral"} if cores is None else set(cores)
    if not allowed or allowed - (set(CORE_EMOTIONS) - {"neutral"}):
        raise ValueError("--cores must contain nonneutral CORE_EMOTIONS only")
    available = sorted({model for row in cues for model in row["variants"]})
    requested = available if variants is None else sorted(set(variants))
    if variants is not None and (
        not requested or set(requested) - set(available if cues else PREFERENCE)
    ):
        raise ValueError(f"Unknown/empty --variants; available={available}, requested={requested}")
    candidates = []
    for row in prevalidate_cues(cues):
        if not _eligible(row, min_duration_s):
            continue
        reasons = _fusion_reasons(row)
        paired_audio = bool(AUDIO_VARIANTS & set(requested))
        missing_av = paired_audio and row.get("n_frames") == 0
        predictions = {
            model: pred for model, pred in row["variants"].items()
            if model in requested and not pred["guard"]
            and not (missing_av and model in AV_VARIANTS and reasons.get(model) in ("stage2", "stage2_av"))
        }
        by_core: dict[str, list[str]] = defaultdict(list)
        for model, prediction in sorted(predictions.items()):
            if prediction["core"] in allowed:
                by_core[prediction["core"]].append(model)
        hybrid_cores = {
            pred["core"] for model, pred in predictions.items()
            if model != BASE and pred["core"] in allowed and reasons.get(model) in ("stage2", "stage2_av")
        }
        conflict = len(hybrid_cores) >= 2
        for core, models in sorted(by_core.items()):
            preferred = next(model for model in PREFERENCE if model in models)
            prediction = predictions[preferred]
            sources = {}
            for model in models:
                reason = reasons.get(model)
                sources[model] = (
                    "stage1" if model == BASE or reason in (
                        "anime_audio_fallback", "stage2_parse_fallback", "not_shortlisted"
                    ) else f"stage2_{model.removeprefix('hybrid_')}"
                    if model.startswith("hybrid_") and reason in ("stage2", "stage2_av") else None
                )
            independent = sorted({
                _independent_source(row, model, source)
                for model, source in sources.items() if source is not None
            })
            stage2 = any(source.startswith("stage2_") for source in independent)
            category = ("agreement" if len(independent) >= 2 else
                        "unique_mode" if conflict and stage2 else
                        "disagreement_only_s1" if not stage2 and BASE in models else
                        "disagreement_only_llm" if stage2 else "fallback_only")
            candidates.append({
                **row, "claimed_core": core, "claimed_intensity": prediction.get("intensity"),
                "claimed_delivery": list(dict.fromkeys(prediction.get("delivery", [])))[:2],
                "models": sorted(models), "bucket": category, "is_trap": False,
                "fusion_reasons": reasons, "independent_sources": independent, "model_sources": sources,
                "model_claims": {
                    model: {field: predictions[model].get(field) for field in ("core", "intensity", "delivery")}
                    for model in models
                },
            })
    return candidates


def _calm_rank(row: Mapping[str, Any]) -> tuple[int, float] | None:
    values = []
    for key in ("z_rms", "z_f0"):
        value = row.get("baseline", {}).get(key)
        try:
            values.append(abs(float(value)) if value is not None and math.isfinite(float(value)) else None)
        except (TypeError, ValueError):
            values.append(None)
    if all(value is not None for value in values) and any(value >= 1 for value in values):
        return None
    # Complete calm evidence precedes missing-feature fallbacks; no metrics ranks last.
    return (sum(value is None for value in values), sum(value for value in values if value is not None))


def trap_candidates(
    cues: Sequence[dict[str, Any]], min_duration_s: float = 0.0,
) -> list[dict[str, Any]]:
    """A filter on claims must never turn an emotional omitted mode into a trap."""
    _check_duration(min_duration_s)
    available = {model for row in cues for model in row["variants"]}
    return [row for row in prevalidate_cues(cues)
            if _eligible(row, min_duration_s) and set(row["variants"]) == available
            and not any(reason == "stage2_parse_fallback" for reason in _fusion_reasons(row).values())
            and _cascade_action(row) != "av_anger_vetoed"
            and all(pred["core"] == "neutral" and not pred["guard"]
                    and not pred.get("delivery") and not (pred.get("raw") or {}).get("delivery")
                    for pred in row["variants"].values())
            and not (row.get("stage1") or {}).get("delivery")
            and not (row.get("stage1") or {}).get("guard")
            and not ((row.get("stage1") or {}).get("raw") or {}).get("delivery")
            and _calm_events(row)
            and _calm_rank(row) is not None]


def _calm_events(row: Mapping[str, Any]) -> bool:
    raw = (row.get("stage1") or {}).get("raw") or {}
    if "events" not in raw:
        return True
    events = raw["events"]
    if not isinstance(events, Mapping):
        return False
    try:
        values = {tag: float(events.get(tag, 1.0 if tag == "speech" else 0.0)) for tag in
                  ("speech", "music", "laugh", "cry", "whisper", "shout", "sigh", "gasp")}
        return (all(math.isfinite(value) and 0 <= value <= 1 for value in values.values())
                and values["speech"] >= .35 and values["music"] < .25
                and max(values[tag] for tag in values if tag not in ("speech", "music")) < .20)
    except (TypeError, ValueError):
        return False


def _spaced(row: Mapping[str, Any], selected: Sequence[Mapping[str, Any]], minimum: float) -> bool:
    """Space absolute target starts, including clips from different prepared windows."""
    return all(row["source"]["media"] != other["source"]["media"]
               or abs(_absolute_window(row)[0] - _absolute_window(other)[0]) >= minimum
               for other in selected)


def _check_spacing(minimum: float) -> None:
    if not math.isfinite(minimum) or minimum < 0:
        raise ValueError("min_spacing_s must be finite and nonnegative")


def _check_duration(minimum: float) -> None:
    if not math.isfinite(minimum) or minimum < 0:
        raise ValueError("min_duration_s must be finite and nonnegative")


def _fair_targets(counts: Mapping[str, int], total: int) -> dict[str, int]:
    """Water-fill minorities first, stopping at the observed per-facet availability."""
    targets = {key: 0 for key in sorted(counts)}
    for _ in range(total):
        eligible = [key for key in targets if targets[key] < counts[key]]
        if not eligible:
            break
        key = min(eligible, key=lambda value: (targets[value], value))
        targets[key] += 1
    return targets


def _counts(rows: Sequence[Mapping[str, Any]], field: str) -> Counter[str]:
    return Counter(str(row[field]) for row in rows)


def select_claims(
    candidates: Sequence[dict[str, Any]], n: int, seed: int, *, allow_fewer: bool = False,
    min_spacing_s: float = 15.0,
) -> list[dict[str, Any]]:
    """Aim at 37.5% agreement, fair shows/cores and similar model exposure.

    ponytail: bounded greedy restarts give preferences, not a proof of globally
    feasible balance; a solver is warranted only if real pools need exact quotas.
    """
    if n < 0:
        raise ValueError("n_claims must be nonnegative")
    _check_spacing(min_spacing_s)
    identities = {id(row): cue_identity(row) for row in candidates}
    unique = len(set(identities.values()))
    if unique < n and not allow_fewer:
        raise ValueError(f"Claim shortage: requested {n}, available {unique} unique cues; use --allow-fewer")
    n = min(n, unique)
    if not n:
        return []
    availability = {
        category: len({identities[id(row)] for row in candidates if row["bucket"] == category})
        for category in CATEGORIES
    }
    agreement = min(round(n * .375), availability["agreement"])
    quotas = _fair_targets({cat: availability[cat] for cat in CATEGORIES[1:]}, n - agreement)
    quotas["agreement"] = agreement
    # A pool with few disagreements may necessarily exceed the agreement target.
    while sum(quotas.values()) < n:
        eligible = [cat for cat in CATEGORIES if quotas[cat] < availability[cat]]
        if not eligible:
            break
        quotas[min(eligible, key=lambda cat: quotas[cat])] += 1
    shows = _fair_targets({
        show: len({identities[id(row)] for row in candidates if row["show"] == show})
        for show in sorted({row["show"] for row in candidates})
    }, n)
    cores = _fair_targets({
        core: len({identities[id(row)] for row in candidates if row["claimed_core"] == core})
        for core in sorted({row["claimed_core"] for row in candidates})
    }, n)
    models = sorted({model for row in candidates for model in row["models"]})
    memberships = sum(quotas[cat] * (
        sum(len(row["models"]) for row in candidates if row["bucket"] == cat)
        / max(1, sum(row["bucket"] == cat for row in candidates))
    ) for cat in CATEGORIES)
    model_target = memberships / len(models)
    ordered = sorted(candidates, key=lambda row: (*identities[id(row)], row["claimed_core"]))
    best: list[dict[str, Any]] = []
    best_score = math.inf
    rng = random.Random(seed)
    for _ in range(24):
        schedule = [cat for cat in CATEGORIES for _ in range(quotas[cat])]
        rng.shuffle(schedule)
        chosen: list[dict[str, Any]] = []
        used: set[tuple[str, int]] = set()
        sc: Counter[str] = Counter()
        cc: Counter[str] = Counter()
        mc: Counter[str] = Counter()
        ic: Counter[Any] = Counter()
        dc: Counter[tuple[str, ...]] = Counter()
        for cat in schedule:
            remaining = [row for row in ordered if identities[id(row)] not in used
                         and _spaced(row, chosen, min_spacing_s)]
            pool = [row for row in remaining if row["bucket"] == cat]
            if not pool:
                pool = remaining
            if not pool:
                break

            def cost(row: Mapping[str, Any]) -> float:
                show, core = row["show"], row["claimed_core"]
                # Marginal squared deficits reward minority representation from the first pick.
                return (
                    4 * (2 * (sc[show] - shows[show]) + 1)
                    + 3 * (2 * (cc[core] - cores[core]) + 1)
                    + sum(2 * (mc[model] - model_target) + 1 for model in row["models"])
                    + 25 * max(0, sc[show] + 1 - math.ceil(n * .5))
                    + 25 * max(0, cc[core] + 1 - math.ceil(n * .35))
                    + .2 * ic[row["claimed_intensity"]]
                    + .1 * dc[tuple(row["claimed_delivery"])]
                )

            row = min(((cost(row) + rng.random() * .05, row) for row in pool), key=lambda pair: pair[0])[1]
            chosen.append(row)
            used.add(identities[id(row)])
            sc[row["show"]] += 1
            cc[row["claimed_core"]] += 1
            mc.update(row["models"])
            ic[row["claimed_intensity"]] += 1
            dc[tuple(row["claimed_delivery"])] += 1
        categories = _counts(chosen, "bucket")
        score = (1000 * (n - len(chosen))
                 + 10 * sum((categories[cat] - quotas[cat]) ** 2 for cat in CATEGORIES)
                 + 4 * sum((sc[show] - target) ** 2 for show, target in shows.items())
                 + 3 * sum((cc[core] - target) ** 2 for core, target in cores.items())
                 + sum((mc[model] - model_target) ** 2 for model in models)
                 + .2 * sum(value ** 2 for value in ic.values())
                 + .1 * sum(value ** 2 for value in dc.values()))
        if score < best_score:
            best, best_score = chosen, score
    if len(best) != n and not allow_fewer:
        raise ValueError(f"Claim selection shortage with spacing: requested {n}, selected {len(best)}")
    return best


def select_traps(
    cues: Sequence[dict[str, Any]], claims: Sequence[dict[str, Any]], n: int, seed: int,
    *, allow_fewer: bool = False, min_spacing_s: float = 15.0, min_duration_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Spread calm controls across shows; borrow plausible claims, never model labels."""
    if n < 0:
        raise ValueError("n_traps must be nonnegative")
    _check_spacing(min_spacing_s)
    used = {cue_identity(row) for row in claims}
    pool = sorted((row for row in trap_candidates(cues, min_duration_s) if cue_identity(row) not in used
                   and _spaced(row, claims, min_spacing_s)),
                  key=cue_identity)
    if len(pool) < n and not allow_fewer:
        raise ValueError(f"Calm trap shortage: requested {n}, available {len(pool)}; use --allow-fewer")
    n = min(n, len(pool))
    if n and not claims:
        if allow_fewer:
            return []
        raise ValueError("Cannot generate plausible false claims without real claims")
    rng = random.Random(seed + 1)
    show_counts: Counter[str] = Counter()
    calm = []
    for _ in range(n):
        pool = [row for row in pool if _spaced(row, calm, min_spacing_s)]
        if not pool:
            if allow_fewer:
                break
            raise ValueError(f"Calm trap shortage with spacing: requested {n}, selected {len(calm)}")
        row = min(pool, key=lambda item: (show_counts[item["show"]], *_calm_rank(item), rng.random()))
        pool.remove(row)
        calm.append(row)
        show_counts[row["show"]] += 1
    n = len(calm)
    # Largest remainders minimize core-count rounding error without inventing cores.
    templates = sorted(claims, key=lambda row: (
        row["claimed_core"], row["claimed_intensity"] or 0, tuple(row["claimed_delivery"]),
    ))
    core_counts = _counts(claims, "claimed_core")
    allocation = {core: n * count // max(1, len(claims)) for core, count in core_counts.items()}
    remainder_order = sorted(core_counts, key=lambda core: (
        -(n * core_counts[core] % len(claims)), core,
    ))
    for core in remainder_order[:n - sum(allocation.values())]:
        allocation[core] += 1
    assigned = [core for core in sorted(allocation) for _ in range(allocation[core])]
    tag_templates = [row["claimed_delivery"] for row in templates if row["claimed_delivery"]]
    n_delivery = round(n * len(tag_templates) / max(1, len(claims)))
    delivery_positions = set(rng.sample(range(n), n_delivery))
    chosen = []
    for i, row in enumerate(calm):
        matches = [template for template in templates if template["claimed_core"] == assigned[i]]
        template = matches[i % len(matches)]
        chosen.append({
            **row, "claimed_core": template["claimed_core"],
            "claimed_intensity": template["claimed_intensity"],
            "claimed_delivery": [rng.choice(rng.choice(tag_templates))] if i in delivery_positions else [],
            "models": [], "is_trap": True, "bucket": "calm_control",
        })
    return chosen


def selection_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    claims = [row for row in rows if not row["is_trap"]]
    return {
        "claims": len(claims), "traps": len(rows) - len(claims), "total": len(rows),
        "by_model": dict(sorted(Counter(model for row in claims for model in row["models"]).items())),
        "by_category": dict(sorted(_counts(claims, "bucket").items())),
        "by_show": dict(sorted(_counts(rows, "show").items())),
        "by_core": dict(sorted(_counts(claims, "claimed_core").items())),
    }


def _json_strings(value: Any) -> Iterator[str]:
    """Walk decoded JSON strings, including keys, without serialization escapes."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _json_strings(key)
            yield from _json_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _json_strings(item)


def verify_phase2_no_leaks(
    manifest: Mapping[str, Any], pack_dir: Path | None = None, *, key: Mapping[str, Any],
) -> None:
    """Keep visible metadata blind while permitting ordinary hidden dialogue."""
    if (set(manifest) != {"schema", "title", "description", "mode", "label_config", "key_file", "groups"}
            or manifest["schema"] != "blind_pack/1" or manifest["mode"] != "label"
            or manifest["title"] != TITLE or manifest["description"] != DESCRIPTION
            or manifest["key_file"] != KEY_NAME or manifest["label_config"] != VERIFY_LABEL_CONFIG):
        raise ValueError("Noncanonical Phase 2 public configuration")
    groups = manifest["groups"]
    if (not isinstance(groups, list) or not groups or key.get("decode_mode") != "verify"
            or list(key["items"]) != [group["id"] for group in groups]):
        raise ValueError("Public/key count, order or verify mode mismatch")
    visible = {**manifest, "groups": [
        {field: value for field, value in group.items() if field != "hidden_text"} for group in groups
    ]}
    public_strings = tuple(value.casefold() for value in _json_strings(visible))
    if any(FORBIDDEN.search(value) for value in public_strings):
        raise ValueError("Public model/trap information leak")
    for entry in key["items"].values():
        episode = Path(entry["meta"]["episode"])
        tokens = [episode.name]
        if len(episode.stem) > 3:
            tokens.append(episode.stem)
        for token in tokens:
            if any(token.casefold() in value for value in public_strings):
                raise ValueError(f"Public source episode filename leak: {token}")
    width = max(2, len(str(len(groups))))
    identities = set()
    for i, group in enumerate(groups, 1):
        gid = f"c{i:0{width}d}"
        if (set(group) != {"id", "title", "text", "claim", "hidden_text", "target_window",
                           "video", "audio", "variants", "references"}
                or group["id"] != gid or group["title"] != f"Клип {i}"
                or group["text"] != "" or group["variants"] != [] or group["references"] != []):
            raise ValueError("Unexpected public item fields or title")
        entry = key["items"][gid]
        meta = entry["meta"]
        identity = cue_identity(meta)
        if identity in identities:
            raise ValueError("Duplicate cue across claims/controls")
        identities.add(identity)
        if group["claim"] != format_claim_ru(meta["claimed_core"], meta["claimed_intensity"],
                                             meta["claimed_delivery"]):
            raise ValueError("Noncanonical claim")
        if bool(entry["is_trap"]) != (entry["models"] == []):
            raise ValueError("Invalid private model/control attribution")
        hidden = group["hidden_text"]
        if hidden is not None and (
            not isinstance(hidden, dict) or not set(hidden) <= {"orig", "ru"}
            or any(not isinstance(text, str) or dialogue_text(text) != text for text in hidden.values())
        ):
            raise ValueError("Hidden text contains speaker/SDH metadata")
        if any(HIDDEN_FORBIDDEN.search(text) for text in (hidden or {}).values()):
            raise ValueError("Hidden model information leak")
        window = group["target_window"]
        if (not isinstance(window, dict) or set(window) != {"start_s", "end_s"}
                or any(type(value) not in (float, int) or not math.isfinite(value) for value in window.values())
                or not 0 <= window["start_s"] < window["end_s"]):
            raise ValueError("Invalid public target window")
        for field, filename in (("video", "clip.mp4"), ("audio", "clip_context.wav")):
            relative = f"media/{gid}/{filename}"
            if group[field] != relative:
                raise ValueError("Noncanonical public media path")
            if pack_dir is not None:
                path = pack_dir / relative
                if (not path.is_file() or path.is_symlink()
                        or any((pack_dir / parent).is_symlink()
                               for parent in path.relative_to(pack_dir).parents if parent != Path("."))
                        or not path.resolve().is_relative_to(pack_dir.resolve())):
                    raise ValueError(f"Missing or aliased public media: {relative}")
    # Phase 1's verifier has a fixed 45-item/config contract. Reuse its compatible
    # video/hidden-text/window checks through a canonical projection at that size.
    if len(groups) == 45:
        projection = {
            "schema": "blind_pack/1", "mode": "label", "label_config": build_phase1_label_config(),
            "groups": [{
                "id": group["id"], "title": f"Клип {i:02}",
                "hidden_text": {"orig": "", "ru": "", **(group["hidden_text"] or {})},
                "target_window": group["target_window"], "video": group["video"],
            } for i, group in enumerate(groups, 1)],
        }
        verify_no_leaks(projection, pack_dir)
    if pack_dir is not None:
        collection = discover(pack_dir)
        if (len(collection.packs) != 1 or collection.packs[0].mode != "label"
                or len(collection.packs[0].groups) != len(groups)):
                raise ValueError("discover did not load every selected label clip")


def _check_listener_results(directory: Path) -> None:
    """Protect listener state anywhere in a pack without following directory aliases."""
    for path in directory.iterdir():
        if path.name in ("ratings.json", "results_decoded.json", "results_decoded.md"):
            raise ValueError(f"Refusing to overwrite listener results: {path}")
        if not path.is_symlink() and path.is_dir():
            _check_listener_results(path)


def check_output_path(out: Path, episode_dirs: Sequence[Path], *, overwrite: bool) -> Path:
    """Refuse source trees, unrecognized outputs and any existing listener results."""
    original = out.expanduser().absolute()
    resolved = original.resolve()
    # Inspect lexical and resolved prefixes: an alias must not conceal an STT tree.
    paths = (original, resolved, *(parent.resolve() for parent in original.parents))
    if any(part.upper().startswith("STT_") for path in paths for part in path.parts):
        raise ValueError(f"Output must not be in an STT_* tree: {out}")
    for directory in episode_dirs:
        episode = directory.expanduser().resolve()
        if resolved.is_relative_to(episode) or episode.is_relative_to(resolved):
            raise ValueError(f"Output overlaps input episode directory: {directory}")
    for directory in (resolved, *resolved.parents):
        if any((directory / marker).exists() or (directory / marker).is_symlink()
               for marker in ("subs.en.json", "audio.wav", "source.json")):
            raise ValueError(f"Output is in a prepared episode directory: {directory}")
    if original.is_symlink():
        raise ValueError(f"Output itself must not be a symlink: {out}")
    if resolved.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {resolved}; use --overwrite")
        if not resolved.is_dir():
            raise ValueError(f"Output is not a Phase 2 pack directory: {resolved}")
        _check_listener_results(resolved)
        for name, field, expected in ((MANIFEST_NAME, "mode", "label"), (KEY_NAME, "decode_mode", "verify")):
            path = resolved / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Missing regular Phase 2 pack marker: {path}")
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise ValueError(f"Invalid Phase 2 pack marker: {path}") from error
            if not isinstance(data, dict) or data.get(field) != expected:
                raise ValueError(f"Invalid Phase 2 pack marker: {path}")
    return resolved


def pool_summary(
    cues: Sequence[dict[str, Any]], candidates: Sequence[dict[str, Any]], selected: Sequence[dict[str, Any]],
    *, min_duration_s: float = 0.0,
) -> dict[str, Any]:
    return {
        "total_eligible_cues": sum(_eligible(row, min_duration_s) for row in cues),
        "full_pool": selection_summary(candidates),
        "selected": selection_summary(selected),
        "trap_core_allocation": {
            "method": "largest_remainder; alphabetical ties; exact proportions when divisible",
            "counts": dict(sorted(_counts([row for row in selected if row["is_trap"]], "claimed_core").items())),
        },
    }


def write_pack(
    rows: Sequence[dict[str, Any]], out: Path, seed: int = DEFAULT_SEED, *,
    overwrite: bool = False, verify_all_audio: bool = False, port: int = 7881,
    episode_dirs: Sequence[Path] = (), selection_pool_summary: Mapping[str, Any] | None = None,
) -> None:
    """Validate a fresh partial pack before replacing any previous output."""
    directories = [*episode_dirs, *(Path(row["episode_dir"]) for row in rows)]
    out = check_output_path(out, directories, overwrite=overwrite)
    if not rows:
        raise ValueError("Cannot build an empty pack: no selected clips")
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    partial = out.with_name(f".{out.name}.partial-{os.getpid()}")
    backup = out.with_name(f".{out.name}.previous-{os.getpid()}")
    if backup.exists() or backup.is_symlink():
        raise FileExistsError(f"Backup already exists: {backup}")
    partial.mkdir(parents=True, exist_ok=False)
    try:
        order = list(rows)
        random.Random(seed).shuffle(order)
        bounds: dict[str, dict[str, Any]] = {}
        verified: dict[tuple[str, str, float, Any], dict[str, Any]] = {}
        items = []
        width = max(2, len(str(len(order))))
        # Verify every selected source before rendering any media.
        prepared = []
        for row in order:
            media = row["source"]["media"]
            if media not in bounds:
                bounds[media] = (
                    {field: row[field] for field in (
                        "video_start_s", "video_end_s", "video_time_base", "video_bound_evidence"
                    ) if field in row}
                    if "video_start_s" in row and "video_end_s" in row else video_bounds(media)
                )
            bounded = {**row, **bounds[media]}
            bounded["clip_windows"] = sample_windows(bounded)
            if not _eligible(bounded):
                raise ValueError("Selected guarded/non-speech/invalid cue")
            source_id = (row["source_dir"], media, float(row["source"].get("start") or 0),
                         row["source"].get("audio_stream"))
            if verify_all_audio or source_id not in verified:
                family = ("death_note" if row.get("show_type") == "anime"
                          or "death note" in str(row.get("show", "")).casefold().replace("_", " ")
                          else row.get("show_type", ""))
                verified[source_id] = verify_source_audio({**bounded, "family": family})
            bounded["audio_alignment"] = verified[source_id]
            prepared.append(bounded)
        for i, row in enumerate(prepared, 1):
            gid = f"c{i:0{width}d}"
            directory = partial / "media" / gid
            window = row["clip_windows"]["target_window"]
            hidden = {}
            for source_field, public_field in (("text", "orig"), ("ru_text", "ru")):
                value = row.get(source_field)
                if value:
                    hidden[public_field] = dialogue_text(" ".join(value) if isinstance(value, list) else value)
            items.append(LabelItem(
                name=f"{row['episode']}:{row['cue']}",
                video=directory / "clip.mp4", audio=directory / "clip_context.wav",
                hidden_text=hidden or None, target_window=(window["start_s"], window["end_s"]),
                claim=format_claim_ru(row["claimed_core"], row["claimed_intensity"], row["claimed_delivery"]),
                bucket=row["bucket"], show=row["show"], models=row["models"], is_trap=row["is_trap"],
                meta={**row, "all_variant_predictions": row["variants"]},
            ))
        write_label_manifest(partial, TITLE, items, VERIFY_LABEL_CONFIG, decode_mode="verify",
                              description=DESCRIPTION, seed=seed, copy_files=False, shuffle=False)
        public = json.loads((partial / MANIFEST_NAME).read_text(encoding="utf-8"))
        key = json.loads((partial / KEY_NAME).read_text(encoding="utf-8"))
        # Validate the writer's actual public payload before the first media render.
        verify_phase2_no_leaks(public, key=key)
        for i, row in enumerate(prepared, 1):
            render_clip(row, partial / "media" / f"c{i:0{width}d}")
        root = Path(__file__).resolve().parents[1]
        script = (f"#!/bin/sh\nset -eu\ncd {shlex.quote(str(root))}\n"
                  f"exec {shlex.quote(str(root / 'subs_env/bin/python'))} -m ui.blind_listen "
                  f"{shlex.quote(str(out))} --port {port} \"$@\"\n")
        write_text_atomic(partial / "listen.sh", script)
        (partial / "listen.sh").chmod(0o755)
        key["selection_pool_summary"] = dict(selection_pool_summary) if selection_pool_summary is not None else (
            pool_summary(rows, [row for row in rows if not row["is_trap"]], rows)
        )
        # Private source paths must remain useful after the partial directory is renamed.
        for entry in key["items"].values():
            for field in ("video_source", "audio_source"):
                entry[field] = str(out / Path(entry[field]).relative_to(partial))
        write_text_atomic(partial / KEY_NAME, json.dumps(key, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        verify_phase2_no_leaks(public, partial, key=key)
        check_output_path(out, directories, overwrite=overwrite)
        if out.exists():
            out.rename(backup)
        try:
            if backup.exists():
                _check_listener_results(backup)
            partial.rename(out)
        except BaseException:
            if backup.exists():
                backup.rename(out)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        if partial.exists():
            shutil.rmtree(partial)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, action="append", default=[])
    parser.add_argument("--exclude-clips", type=Path, action="append", default=[])
    parser.add_argument("--variants", nargs="+", help="Claim variants only; traps always check every mode")
    parser.add_argument("--cores", action="append", help="Claim cores, repeatable or comma-separated; never neutral")
    parser.add_argument("--out", type=Path, default=Path("output/exp_emo_det/phase2_pack"))
    parser.add_argument("--n-claims", type=int, default=40)
    parser.add_argument("--n-traps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--min-spacing-s", type=float, default=15.0)
    parser.add_argument("--min-duration-s", type=float, default=0.0)
    parser.add_argument("--port", type=int, default=7881)
    parser.add_argument("--allow-fewer", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-all-audio", action="store_true")
    parser.add_argument("--verify-no-leaks", type=Path, metavar="PACK")
    args = parser.parse_args(argv)
    try:
        if args.verify_no_leaks:
            pack = args.verify_no_leaks
            verify_phase2_no_leaks(
                json.loads((pack / MANIFEST_NAME).read_text(encoding="utf-8")), pack,
                key=json.loads((pack / KEY_NAME).read_text(encoding="utf-8")),
            )
            print(json.dumps({"no_leaks": True}, ensure_ascii=False))
            return 0
        if not args.input:
            raise ValueError("At least one --input emotion_detect/1 JSON is required")
        cues = load_cues(args.input, args.exclude_clips)
        # Excluded cues still identify source directories that must never be replaced.
        directories = [
            Path(row["episode_dir"]) for path in args.input
            for row in json.loads(path.read_text(encoding="utf-8"))["cues"]
        ]
        out = check_output_path(args.out, directories, overwrite=args.overwrite)
        cues = prevalidate_cues(cues)
        variants = [name for value in args.variants for name in value.split(",")] if args.variants else None
        cores = [name.strip() for value in args.cores for name in value.split(",")] if args.cores else None
        candidates = claim_candidates(cues, variants, cores, args.min_duration_s)
        claims = select_claims(candidates, args.n_claims, args.seed,
                               allow_fewer=args.allow_fewer, min_spacing_s=args.min_spacing_s)
        traps = select_traps(cues, claims, args.n_traps, args.seed, allow_fewer=args.allow_fewer,
                             min_spacing_s=args.min_spacing_s, min_duration_s=args.min_duration_s)
        rows = [*claims, *traps]
        if not args.dry_run:
            write_pack(rows, out, args.seed, overwrite=args.overwrite,
                       verify_all_audio=args.verify_all_audio, port=args.port, episode_dirs=directories,
                        selection_pool_summary=pool_summary(
                            cues, candidates, rows, min_duration_s=args.min_duration_s))
        print(json.dumps({"dry_run": args.dry_run, **selection_summary(rows)}, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
