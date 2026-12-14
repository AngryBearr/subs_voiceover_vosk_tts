"""Decoding of a blind listening pack: read its key, join it with the ratings, aggregate, write the results.

This is the only module that reads ``key.json``; :mod:`ui.blind_listen` imports it only for an explicit decode
(``POST /api/decode`` with confirmation, or ``--analyze``). Supported key layouts:

* ``scenes`` - ``[{"file", "scene": {episode, era, scene_type, ...}, "mapping": {letter: {"variant_id", ...}}}]``
  (multitrack video packs);
* ``groups`` list - ``[{"folder", episode, kind, ..., "variants": {letter: {"variant", ...}}}]`` with an optional
  ``variants_legend`` (WAV group packs);
* ``clips`` - ``[{"file", "status", "reasons": [...]}]`` (single clips checked against a detector);
* ``blind_key/1`` - the universal key written by :func:`ui.blind_listen.write_pack_manifest`.

Results: ``results_decoded.json`` (machine readable) and ``results_decoded.md`` (Russian summary for the chat).

Label packs (``"mode": "label"``) use their own key::

    {"schema": "blind_key/1", "decode_mode": "gold" | "verify",
     "items": {"c01": {"name": "...", "bucket": "...", "show": "...", "repeat_of": "c07" | null,
                       "is_trap": false, "models": ["model-a", {"name": "model-b", ...}], ...}}}

(``"groups"`` instead of ``"items"``, or a list of entries with ``"id"``, is accepted too). ``gold`` (Phase 1,
ground-truth labels) also writes ``gold.json`` and measures the listener's self-consistency on hidden repeats;
``verify`` (Phase 2, blind audit of model claims) aggregates the verdicts per model and checks trap clips.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ui.blind_listen import (
    RESULTS_JSON,
    RESULTS_MD,
    Group,
    Pack,
    label_complete,
    natural_key,
    pack_progress,
    sanitized_label_state,
)
from utils.atomic_io import write_text_atomic

FACET_KEYS = ("season", "episode", "era", "scene_type", "kind", "category", "type")
FACET_TITLES_RU: dict[str, str] = {
    "season": "Сезон", "episode": "Серия", "era": "Эпоха / качество исходника", "scene_type": "Тип сцены",
    "kind": "Тип реплики", "category": "Категория", "type": "Тип", "status": "Пометка в ключе",
    "reason": "Причина пометки", "speaker": "Спикер",
}
CLEAN_TAG = "Чисто"
VERDICT_TITLES_RU = {"defect": "Слышен брак", "clean": "Чисто на слух", "unsure": "Не уверен(а)",
                     "not_rated": "Не оценено"}
GOLD_JSON = "gold.json"
DECODE_MODES = ("gold", "verify")
CLAIM_VERDICTS = ("confirmed", "wrong_emotion", "false_alarm", "unclear")
CLAIM_VERDICT_TITLES_RU = {"confirmed": "Подтверждено", "wrong_emotion": "Не та эмоция",
                           "false_alarm": "Ложная тревога (нейтрально)", "unclear": "Не разобрать",
                           "other": "Другое", "not_rated": "Не оценено"}
CLAIM_VERDICT_ALIASES = {
    "confirmed": "confirmed", "confirm": "confirmed", "yes": "confirmed", "correct": "confirmed",
    "wrong_emotion": "wrong_emotion", "wrong": "wrong_emotion", "other_emotion": "wrong_emotion",
    "false_alarm": "false_alarm", "false_alarm_neutral": "false_alarm", "neutral": "false_alarm",
    "unclear": "unclear", "unsure": "unclear",
}
TRAP_WARN_SHARE = 0.4  # 2 of 5 trap clips confirmed = the listener follows the claim, not the ear
TRAP_DECISIVE_SHARE = 0.5  # the check passes only when at least half of the traps got a decisive answer


@dataclass
class KeyVariant:
    """Real identity of one blind variant."""

    name: str
    description: str = ""
    facets: dict[str, str | list[str]] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class KeyGroup:
    """Real identity of a group's variants plus the group's own facets (episode, scene type ...)."""

    facets: dict[str, str] = field(default_factory=dict)
    variants: dict[str, KeyVariant] = field(default_factory=dict)


@dataclass
class NormalizedKey:
    """Any supported key layout, reduced to groups → blind id → real variant."""

    schema: str
    groups: dict[str, KeyGroup]
    legend: dict[str, str] = field(default_factory=dict)


# --------------------------------------------------------------------------------------------- key loading


def key_path(pack: Pack) -> Path:
    """Where the pack's key lives."""
    path = Path(pack.key_file)
    return path if path.is_absolute() else pack.dir / path


def load_key(pack: Pack) -> NormalizedKey:
    """Read and normalise the pack's key (raises ``FileNotFoundError`` / ``ValueError``)."""
    path = key_path(pack)
    if not path.is_file():
        raise FileNotFoundError(f"Нет файла ключа: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Непонятный формат ключа: {path}")
    return normalize_key(raw, pack)


def _scalar(value: Any) -> str | None:
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return str(value)
    return None


def _variant_name(entry: dict[str, Any], fallback: str) -> str:
    for name in ("name", "variant_id", "variant", "model", "label", "id"):
        text = _scalar(entry.get(name))
        if text:
            return text
    return fallback


def _variant_description(entry: dict[str, Any], name: str, legend: dict[str, str]) -> str:
    text = _scalar(entry.get("description")) or legend.get(name, "")
    if not text and _scalar(entry.get("nfe")):
        text = f"{entry['nfe']} шагов синтеза"
    return text


def _group_facets(entry: dict[str, Any]) -> dict[str, str]:
    facets: dict[str, str] = {}
    for name in FACET_KEYS:
        text = _scalar(entry.get(name))
        if text:
            facets[name] = text
    return facets


def _key_variants(mapping: Any, legend: dict[str, str]) -> dict[str, KeyVariant]:
    variants: dict[str, KeyVariant] = {}
    if not isinstance(mapping, dict):
        return variants
    for blind_id, entry in mapping.items():
        if isinstance(entry, dict):
            name = _variant_name(entry, str(blind_id))
            facets = {k: v for k, v in (entry.get("facets") or {}).items() if isinstance(v, (str, list))}
            info = {k: v for k, v in entry.items() if k not in ("facets",)}
            variants[str(blind_id)] = KeyVariant(name, _variant_description(entry, name, legend), facets, info)
        elif _scalar(entry):
            name = str(entry)
            variants[str(blind_id)] = KeyVariant(name, legend.get(name, ""))
    return variants


def normalize_key(raw: dict[str, Any], pack: Pack) -> NormalizedKey:
    """Reduce any supported key layout to :class:`NormalizedKey`."""
    legend = {str(k): str(v) for k, v in (raw.get("legend") or raw.get("variants_legend") or {}).items()}
    groups: dict[str, KeyGroup] = {}
    raw_groups = raw.get("groups")
    if raw.get("schema") == "blind_key/1" or isinstance(raw_groups, dict):
        for group_id, entry in (raw_groups or {}).items():
            entry = entry if isinstance(entry, dict) else {}
            facets = {k: str(v) for k, v in (entry.get("facets") or {}).items() if _scalar(v)}
            groups[str(group_id)] = KeyGroup(facets, _key_variants(entry.get("variants"), legend))
        return NormalizedKey("blind_key/1", groups, legend)
    if isinstance(raw.get("scenes"), list):
        for entry in raw["scenes"]:
            if not isinstance(entry, dict):
                continue
            scene: dict[str, Any] = entry["scene"] if isinstance(entry.get("scene"), dict) else {}
            group_id = str(entry.get("file") or scene.get("id") or "")
            groups[group_id] = KeyGroup(_group_facets(scene), _key_variants(entry.get("mapping"), legend))
        return NormalizedKey("scenes", groups, legend)
    if isinstance(raw.get("clips"), list):
        return NormalizedKey("clips", _clips_key(raw["clips"], pack), legend)
    if isinstance(raw_groups, list):
        for entry in raw_groups:
            if not isinstance(entry, dict):
                continue
            group_id = next((str(entry[k]) for k in ("folder", "id", "group", "file") if _scalar(entry.get(k))), "")
            groups[group_id] = KeyGroup(_group_facets(entry),
                                        _key_variants(entry.get("variants") or entry.get("mapping"), legend))
        return NormalizedKey("groups", groups, legend)
    raise ValueError("Непонятный формат ключа: нет scenes / groups / clips")


def _clips_key(clips: list[Any], pack: Pack) -> dict[str, KeyGroup]:
    """Clip keys name files; find the group (usually "all") holding each clip."""
    owner: dict[str, str] = {}
    for group in pack.groups:
        for item in group.variants:
            owner[item.id] = group.id
            if item.path is not None:
                owner[item.path.name] = group.id
    groups: dict[str, KeyGroup] = {}
    for entry in clips:
        if not isinstance(entry, dict) or not _scalar(entry.get("file")):
            continue
        file_name = str(entry["file"])
        stem = Path(file_name).stem
        group_id = owner.get(stem) or owner.get(file_name) or "all"
        reasons = [str(r) for r in entry.get("reasons") or [] if _scalar(r)]
        status = _scalar(entry.get("status")) or _variant_name(entry, "?")
        variant = KeyVariant(status, ", ".join(reasons),
                             {"status": status, "reason": reasons or ["нет"]},
                             {k: v for k, v in entry.items() if k in ("status", "reasons", "file")})
        groups.setdefault(group_id, KeyGroup()).variants[stem] = variant
    return groups


# --------------------------------------------------------------------------------------------- analysis


def _ranks(scores: dict[str, int]) -> dict[str, int]:
    """Competition ranks (1 = best; equal scores share a rank)."""
    return {item: 1 + sum(1 for other in scores.values() if other > value) for item, value in scores.items()}


def ear_verdict(score: int | None, tags: list[str]) -> str:
    """What the listener heard in a single clip: defect / clean / unsure / not_rated."""
    defect_tags = [t for t in tags if t != CLEAN_TAG]
    if score is None and not tags:
        return "not_rated"
    if defect_tags or (score is not None and score <= 2):
        return "defect"
    if (score is not None and score >= 4) or CLEAN_TAG in tags:
        return "clean"
    return "unsure"


def _group_rows(pack: Pack, group: Group, state: dict[str, Any], key_group: KeyGroup | None) -> dict[str, Any]:
    scores: dict[str, int] = {k: v for k, v in (state.get("scores") or {}).items() if isinstance(v, int)}
    notes: dict[str, str] = state.get("notes") or {}
    tags: dict[str, list[str]] = state.get("tags") or {}
    listened = set(state.get("listened") or [])
    span = group.scale_max - group.scale_min
    comparison = pack.mode == "comparison"
    ranks = _ranks(scores) if comparison else {}
    best = max(scores.values()) if scores else None
    worst = min(scores.values()) if scores else None
    rows: list[dict[str, Any]] = []
    for item in group.variants:
        variant = key_group.variants.get(item.id) if key_group else None
        score = scores.get(item.id)
        row: dict[str, Any] = {
            "blind": item.id, "label": item.label,
            "name": variant.name if variant else f"нет в ключе ({item.id})",
            "description": variant.description if variant else "",
            "facets": dict(variant.facets) if variant else {},
            "score": score,
            "norm": round((score - group.scale_min) / span, 4) if score is not None and span > 0 else None,
            "note": notes.get(item.id, ""), "tags": list(tags.get(item.id, [])), "listened": item.id in listened,
        }
        if comparison:
            row["rank"] = ranks.get(item.id)
            row["is_top"] = score is not None and score == best and len(scores) >= 2
            row["is_last"] = score is not None and score == worst and best != worst
        else:
            row["verdict"] = ear_verdict(score, row["tags"])
        rows.append(row)
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0), natural_key(r["blind"])))
    references = [{"label": ref.label, "listened": ref.id in listened, "note": notes.get(ref.id, "")}
                  for ref in group.references]
    return {
        "group": group.id, "title": group.title, "caption": group.caption,
        "facets": dict(key_group.facets) if key_group else {},
        "scale": {"min": group.scale_min, "max": group.scale_max},
        "n_variants": len(group.variants), "n_rated": len(scores),
        "complete": all(v.id in scores for v in group.variants), "comment": state.get("comment", ""),
        "variants": rows, "winners": [r["name"] for r in rows if r.get("is_top")], "references": references,
    }


def _stats(name: str, description: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [r["score"] for r in rows if r["score"] is not None]
    norms = [r["norm"] for r in rows if r["norm"] is not None]
    ranks = [r["rank"] for r in rows if r.get("rank") is not None]
    return {
        "name": name, "description": description, "n": len(scores), "groups_seen": len(rows),
        "mean": round(statistics.fmean(scores), 3) if scores else None,
        "median": statistics.median(scores) if scores else None,
        "mean_norm": round(statistics.fmean(norms), 4) if norms else None,
        "top_1_count": sum(1 for r in rows if r.get("is_top")),
        "last_count": sum(1 for r in rows if r.get("is_last")),
        "mean_rank": round(statistics.fmean(ranks), 3) if ranks else None,
    }


def _sorted_stats(stats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(stats, key=lambda s: (s["mean_norm"] is None, -(s["mean_norm"] or 0), -s["top_1_count"],
                                        -(s["mean"] or 0), natural_key(s["name"])))


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    descriptions: dict[str, str] = {}
    for row in rows:
        by_name[row["name"]].append(row)
        descriptions.setdefault(row["name"], row["description"])
    return _sorted_stats([_stats(name, descriptions[name], items) for name, items in by_name.items()])


def _single_stats(value: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    stat = _stats(value, "", rows)
    for verdict in VERDICT_TITLES_RU:
        stat[verdict] = sum(1 for r in rows if r.get("verdict") == verdict)
    return stat


def _facet_values(group_row: dict[str, Any], row: dict[str, Any]) -> dict[str, list[str]]:
    values: dict[str, list[str]] = {}
    for source in (group_row["facets"], row["facets"]):
        for facet, value in source.items():
            values[facet] = [str(v) for v in value] if isinstance(value, list) else [str(value)]
    return values


def analyze_ratings(pack: Pack, ratings: dict[str, Any], key: NormalizedKey) -> dict[str, Any]:
    """Join ratings with the key and aggregate them (pure function, writes nothing)."""
    saved = ratings.get("groups") or {}
    groups = [_group_rows(pack, group, saved.get(group.id) or {}, key.groups.get(group.id)) for group in pack.groups]
    all_rows = [row for group in groups for row in group["variants"]]
    by_facet: dict[str, dict[str, list[dict[str, Any]]]] = {}
    buckets: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for group in groups:
        for row in group["variants"]:
            for facet, facet_values in _facet_values(group, row).items():
                for value in facet_values:
                    buckets[facet][value].append(row)
    for facet, by_value in buckets.items():
        if facet == "status" or (pack.mode == "comparison" and len(by_value) < 2):
            continue  # status is already the variant name; one value = nothing to compare
        ordered = sorted(by_value.items(), key=lambda kv: natural_key(kv[0]))
        if pack.mode == "single":  # one line per value: how the clips with it were rated
            by_facet[facet] = {value: [_single_stats(value, rows)] for value, rows in ordered}
        else:
            by_facet[facet] = {value: _aggregate(rows) for value, rows in ordered}
    summary: dict[str, Any] = {"by_variant": _aggregate(all_rows), "by_facet": by_facet}
    if pack.mode == "single":
        crosstab: dict[str, dict[str, int]] = {}
        for row in all_rows:
            cell = crosstab.setdefault(row["name"], {v: 0 for v in VERDICT_TITLES_RU})
            cell[row["verdict"]] += 1
        summary["ear_vs_key"] = crosstab
    comments = [{"group": g["group"], "title": g["title"], "comment": g["comment"]} for g in groups if g["comment"]]
    notes = [{"group": g["group"], "blind": r["blind"], "name": r["name"], "note": r["note"]}
             for g in groups for r in g["variants"] if r["note"]]
    notes += [{"group": g["group"], "blind": "ориентир", "name": ref["label"], "note": ref["note"]}
              for g in groups for ref in g["references"] if ref["note"]]
    return {
        "schema": "blind_listen.results/1", "pack": pack.rel_id or pack.dir.name, "title": pack.title,
        "mode": pack.mode, "kind": pack.kind, "key_schema": key.schema, "legend": key.legend,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "decoded_at": ratings.get("decoded_at"),
        "unique_ranks": bool(ratings.get("unique_ranks")), "progress": pack_progress(pack, ratings),
        "scale_labels": pack.scale_labels, "groups": groups, "summary": summary, "comments": comments,
        "notes": notes,
    }


def decode_pack(pack: Pack, ratings: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Read the key, aggregate and write ``results_decoded.json`` / ``results_decoded.md`` into ``out_dir``.

    Label packs in ``gold`` mode also get ``gold.json``.
    """
    if pack.mode == "label":
        results = analyze_label(pack, ratings, load_label_key(pack))
        if results["decode_mode"] == "gold":
            gold = build_gold(results)
            write_text_atomic(out_dir / GOLD_JSON, json.dumps(gold, ensure_ascii=False, indent=2) + "\n")
    else:
        results = analyze_ratings(pack, ratings, load_key(pack))
    write_text_atomic(out_dir / RESULTS_JSON, json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    write_text_atomic(out_dir / RESULTS_MD, render_markdown(results))
    return results


# --------------------------------------------------------------------------------------------- label packs


@dataclass
class LabelKey:
    """Key of a label pack: how to decode it and what each clip really is."""

    decode_mode: str
    items: dict[str, dict[str, Any]]


def load_label_key(pack: Pack) -> LabelKey:
    """Read and validate the key of a label pack (raises ``FileNotFoundError`` / ``ValueError``)."""
    path = key_path(pack)
    if not path.is_file():
        raise FileNotFoundError(f"Нет файла ключа: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Непонятный формат ключа: {path}")
    key = normalize_label_key(raw)
    validate_label_key(key, pack)
    return key


def normalize_label_key(raw: dict[str, Any]) -> LabelKey:
    """``decode_mode`` and clip entries keyed by group id.

    A missing ``decode_mode`` means ``gold`` only in a ``blind_key/1`` key; any other key must state it.
    """
    mode = raw.get("decode_mode")
    if mode is None:
        if raw.get("schema") != "blind_key/1":
            raise ValueError("В ключе нет decode_mode (нужно gold или verify)")
        mode = "gold"
    if mode not in DECODE_MODES:
        raise ValueError(f"Неизвестный decode_mode в ключе: {mode!r} (нужно gold или verify)")
    source = raw.get("items") if raw.get("items") is not None else raw.get("groups")
    items: dict[str, dict[str, Any]] = {}
    if isinstance(source, dict):
        items = {str(k): v for k, v in source.items() if isinstance(v, dict)}
    elif isinstance(source, list):
        for entry in source:
            if isinstance(entry, dict):
                item_id = next((str(entry[k]) for k in ("id", "group") if _scalar(entry.get(k))), "")
                if item_id:
                    items[item_id] = entry
    return LabelKey(str(mode), items)


def validate_label_key(key: LabelKey, pack: Pack) -> None:
    """Strict checks of a label key against its pack; raises ``ValueError`` with every problem found.

    Every clip of the pack needs a key entry; ``repeat_of`` must name another clip of the pack that is itself
    an original (no self, orphan, chained or cyclic repeats); in ``verify`` mode every non-trap clip needs
    ``models``. Missing *ratings* are fine (unrated clips) - only missing *key data* is an error.
    """
    group_ids = [g.id for g in pack.groups]
    known = set(group_ids)
    problems: list[str] = []
    missing = [gid for gid in group_ids if gid not in key.items]
    if missing:
        problems.append(f"клипов нет в ключе: {', '.join(missing)}")
    for gid in group_ids:
        entry = key.items.get(gid)
        if entry is None:
            continue
        raw_repeat = entry.get("repeat_of")
        if raw_repeat is not None:
            target = _scalar(raw_repeat)
            if not target:
                problems.append(f"{gid}: непонятный repeat_of {raw_repeat!r}")
            elif target == gid:
                problems.append(f"{gid}: repeat_of указывает на сам клип")
            elif target not in known or target not in key.items:
                problems.append(f"{gid}: repeat_of указывает на неизвестный клип {target}")
            elif key.items[target].get("repeat_of") is not None:
                problems.append(f"{gid}: repeat_of {target} сам является повтором (цепочка или цикл)")
        if key.decode_mode == "verify" and not entry.get("is_trap") and not _model_names(entry):
            problems.append(f"{gid}: нет models у утверждения (verify)")
    if problems:
        raise ValueError("Ключ не прошёл проверку: " + "; ".join(problems))


def _model_names(entry: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for model in entry.get("models") or []:
        name = _scalar(model) if not isinstance(model, dict) else _variant_name(model, "")
        if name and name not in names:
            names.append(name)
    return names


def _choice_title(config: dict[str, Any], kind: str, value: Any) -> str:
    if value is None:
        return ""
    for choice in config.get(kind) or []:
        if choice["id"] == value:
            return str(choice["label"])
    return str(value)


def claim_verdict(state: dict[str, Any], complete: bool) -> str:
    """Phase 2 verdict of one clip: confirmed / wrong_emotion / false_alarm / unclear / other / not_rated."""
    if not complete:
        return "not_rated"
    if state.get("unclear") is True:
        return "unclear"
    return CLAIM_VERDICT_ALIASES.get(str(state.get("core")), "other")


def _label_rows(pack: Pack, ratings: dict[str, Any], key: LabelKey) -> list[dict[str, Any]]:
    saved = ratings.get("groups") or {}
    config = pack.label_config
    rows: list[dict[str, Any]] = []
    for group in pack.groups:
        raw_state = saved.get(group.id)
        # re-check the saved rating against the config: an invalid unclear/alt/core never counts
        state = sanitized_label_state(pack, group, raw_state) if isinstance(raw_state, dict) else {}
        entry = key.items.get(group.id)
        complete = label_complete(config, state)
        repeat_of = _scalar((entry or {}).get("repeat_of"))
        row: dict[str, Any] = {
            "group": group.id, "title": group.title, "caption": group.caption, "claim": group.claim,
            "in_key": entry is not None,
            "name": _variant_name(entry, group.id) if entry else f"нет в ключе ({group.id})",
            "bucket": _scalar((entry or {}).get("bucket")) or "", "show": _scalar((entry or {}).get("show")) or "",
            "repeat_of": repeat_of if repeat_of and repeat_of != group.id else None,
            "is_trap": bool((entry or {}).get("is_trap")), "models": _model_names(entry or {}),
            "complete": complete,
            "core": state.get("core"), "alt": state.get("alt"), "intensity": state.get("intensity"),
            "delivery": list(state.get("delivery") or []), "unclear": state.get("unclear") is True,
            "text_shown": state.get("text_shown") is True, "note": str(state.get("note") or ""),
            "listened": state.get("listened") is True, "plays": state.get("plays") or 0,
            "key": {k: v for k, v in (entry or {}).items() if k not in ("models",)},
        }
        row["core_title"] = _choice_title(config, "choices", row["core"])
        row["alt_title"] = _choice_title(config, "choices", row["alt"])
        row["intensity_title"] = _choice_title(config, "intensity_choices", row["intensity"])
        if key.decode_mode == "verify":
            row["verdict"] = claim_verdict(state, complete)
        rows.append(row)
    return rows


def _share(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def _rate_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rated = [r for r in rows if r["complete"]]
    return {"n": len(rows), "rated": len(rated),
            "unclear": sum(1 for r in rated if r["unclear"]),
            "text_shown": sum(1 for r in rated if r["text_shown"]),
            "unclear_rate": _share(sum(1 for r in rated if r["unclear"]), len(rated)),
            "text_shown_rate": _share(sum(1 for r in rated if r["text_shown"]), len(rated))}


UNCLEAR_PAIR_POLICY = ("pairs where both answers are 'unclear' are left out of the agreement shares; "
                       "a pair with 'unclear' on only one side counts as a disagreement")


def _consistency(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Self-consistency counts of repeat pairs (see :data:`UNCLEAR_PAIR_POLICY`)."""
    judged = [p for p in pairs if p["rated"] and p["exact"] is not None and not p["both_unclear"]]
    core_pairs = [p for p in judged if p["soft"] is not None]
    intensity_pairs = [p for p in pairs if p["intensity_same"] is not None]
    return {
        "pairs": len(pairs), "pairs_rated": sum(1 for p in pairs if p["rated"]),
        "both_unclear": sum(1 for p in pairs if p["both_unclear"]),
        "judged": len(judged),
        "exact_agree": sum(1 for p in judged if p["exact"]),
        "exact_rate": _share(sum(1 for p in judged if p["exact"]), len(judged)),
        "soft_agree": sum(1 for p in core_pairs if p["soft"]),
        "soft_rate": _share(sum(1 for p in core_pairs if p["soft"]), len(core_pairs)),
        "intensity_judged": len(intensity_pairs),
        "intensity_agree": sum(1 for p in intensity_pairs if p["intensity_same"]),
        "intensity_rate": _share(sum(1 for p in intensity_pairs if p["intensity_same"]), len(intensity_pairs)),
    }


def _gold_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {r["group"]: r for r in rows}
    pairs: list[dict[str, Any]] = []
    missing = 0
    for row in rows:
        if row["repeat_of"] is None:
            continue
        original = by_id.get(row["repeat_of"])
        if original is None:
            missing += 1
            continue
        pair: dict[str, Any] = {"original": original["group"], "repeat": row["group"], "name": original["name"],
                                "rated": original["complete"] and row["complete"],
                                "first": original["core"], "second": row["core"],
                                "text_shown": original["text_shown"] or row["text_shown"]}
        both_core = pair["rated"] and not original["unclear"] and not row["unclear"]
        pair["both_unclear"] = pair["rated"] and original["unclear"] and row["unclear"]
        pair["exact"] = both_core and original["core"] == row["core"] if pair["rated"] else None
        if pair["rated"] and both_core:
            first = {original["core"], original["alt"]} - {None}
            second = {row["core"], row["alt"]} - {None}
            pair["soft"] = bool(first & second)
        else:
            pair["soft"] = None if not pair["rated"] else False
        if pair["exact"] and original["intensity"] is not None and row["intensity"] is not None:
            pair["intensity_same"] = original["intensity"] == row["intensity"]
        else:
            pair["intensity_same"] = None
        pairs.append(pair)
    consistency = _consistency(pairs)
    consistency["missing_originals"] = missing
    consistency["no_text"] = _consistency([p for p in pairs if not p["text_shown"]])
    consistency["unclear_policy"] = UNCLEAR_PAIR_POLICY
    consistency["details"] = pairs
    originals = [r for r in rows if r["repeat_of"] is None]
    by_bucket: dict[str, dict[str, Any]] = {}
    by_show: dict[str, dict[str, Any]] = {}
    for facet, target in (("bucket", by_bucket), ("show", by_show)):
        values: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in originals:
            values[row[facet] or "—"].append(row)
        for value in sorted(values, key=natural_key):
            block = _rate_block(values[value])
            cores: dict[str, int] = defaultdict(int)
            for row in values[value]:
                if row["complete"] and not row["unclear"]:
                    cores[str(row["core"])] += 1
            block["core_counts"] = dict(sorted(cores.items(), key=lambda kv: (-kv[1], kv[0])))
            target[value] = block
    core_counts: dict[str, int] = defaultdict(int)
    for row in originals:
        if row["complete"] and not row["unclear"]:
            core_counts[str(row["core"])] += 1
    return {"overall": _rate_block(rows), "originals": _rate_block(originals),
            "core_counts": dict(sorted(core_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "self_consistency": consistency, "by_bucket": by_bucket, "by_show": by_show}


def _verdict_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rated = [r for r in rows if r["verdict"] != "not_rated"]
    block: dict[str, Any] = {"n": len(rows), "rated": len(rated), "not_rated": len(rows) - len(rated)}
    for verdict in (*CLAIM_VERDICTS, "other"):
        count = sum(1 for r in rated if r["verdict"] == verdict)
        block[verdict] = count
        block[f"{verdict}_rate"] = _share(count, len(rated))
    return block


def _verify_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    claims = [r for r in rows if not r["is_trap"]]
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in claims:
        for model in row["models"] or ["(модель не указана)"]:
            by_model[model].append(row)
    models = [{"name": name, **_verdict_block(items)} for name, items in by_model.items()]
    models.sort(key=lambda m: (m["confirmed_rate"] is None, -(m["confirmed_rate"] or 0), natural_key(m["name"])))
    return {"overall": _verdict_block(claims), "by_model": models, "trap_check": trap_check(rows),
            "text_shown": _rate_block(rows)}


def trap_check(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Phase 2 trap check: ``warning`` / ``pass`` / ``insufficient_evidence``.

    ``warning`` - at least ``ceil(0.4 * traps)`` traps confirmed (2 of 5: the listener follows the claim);
    ``pass`` - fewer confirmed and at least ``ceil(0.5 * traps)`` decisive answers (rated, not "unclear");
    ``insufficient_evidence`` - no traps, or too few decisive answers to tell.
    """
    traps = [r for r in rows if r["is_trap"]]
    total = len(traps)
    traps_rated = [r for r in traps if r["verdict"] != "not_rated"]
    decisive = sum(1 for r in traps_rated if r["verdict"] != "unclear")
    confirmed = sum(1 for r in traps_rated if r["verdict"] == "confirmed")
    threshold = max(1, math.ceil(TRAP_WARN_SHARE * total - 1e-9)) if total else 0
    decisive_needed = max(1, math.ceil(TRAP_DECISIVE_SHARE * total - 1e-9)) if total else 0
    if total and confirmed >= threshold:
        status = "warning"
    elif total and decisive >= decisive_needed:
        status = "pass"
    else:
        status = "insufficient_evidence"
    return {"status": status, "traps": total, "rated": len(traps_rated), "decisive": decisive,
            "decisive_needed": decisive_needed, "confirmed": confirmed, "threshold": threshold,
            "warn": status == "warning", "groups": [r["group"] for r in traps if r["verdict"] == "confirmed"]}




def analyze_label(pack: Pack, ratings: dict[str, Any], key: LabelKey) -> dict[str, Any]:
    """Join label ratings with the key: ``gold`` (ground truth + self-consistency) or ``verify`` (claim audit)."""
    validate_label_key(key, pack)
    rows = _label_rows(pack, ratings, key)
    summary = _gold_summary(rows) if key.decode_mode == "gold" else _verify_summary(rows)
    notes = [{"group": r["group"], "blind": r["title"], "name": r["name"], "note": r["note"]}
             for r in rows if r["note"]]
    return {
        "schema": "blind_listen.results/1", "pack": pack.rel_id or pack.dir.name, "title": pack.title,
        "mode": "label", "decode_mode": key.decode_mode, "kind": pack.kind, "key_schema": "label",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "decoded_at": ratings.get("decoded_at"),
        "progress": pack_progress(pack, ratings), "label_config": pack.label_config,
        "not_in_key": [r["group"] for r in rows if not r["in_key"]],
        "groups": rows, "summary": summary, "comments": [], "notes": notes,
    }


def _gold_meta(key_item: dict[str, Any]) -> dict[str, Any]:
    """Flat ``meta`` of a gold item: the key's extra fields, with a ``meta`` dict merged in (never nested)."""
    meta = {k: v for k, v in key_item.items() if k not in ("repeat_of", "name", "bucket", "show", "meta")}
    inner = key_item.get("meta")
    if isinstance(inner, dict):
        meta.update(inner)
    elif inner is not None:
        meta["meta"] = inner
    return meta


def build_gold(results: dict[str, Any]) -> dict[str, Any]:
    """Ground-truth labels (one per original clip; the hidden repeat's label is attached to its original)."""
    rows = results.get("groups") or []
    repeats: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["repeat_of"] is not None:
            repeats[row["repeat_of"]].append(row)
    items = []
    for row in rows:
        if row["repeat_of"] is not None:
            continue
        record = {k: row[k] for k in ("group", "name", "bucket", "show", "complete", "core", "alt", "intensity",
                                      "delivery", "unclear", "text_shown", "note", "plays")}
        record["meta"] = _gold_meta(row["key"])
        record["repeats"] = [{k: rep[k] for k in ("group", "complete", "core", "alt", "intensity", "unclear",
                                                  "text_shown")} for rep in repeats.get(row["group"], [])]
        items.append(record)
    return {"schema": "blind_listen.gold/1", "pack": results.get("pack"), "title": results.get("title"),
            "generated_at": results.get("generated_at"), "label_config": results.get("label_config"),
            "self_consistency": {k: v for k, v in results["summary"]["self_consistency"].items() if k != "details"},
            "items": items}


# --------------------------------------------------------------------------------------------- markdown


def _cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _num(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return text.replace(".", ",")


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{round(value * 100)}"


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return lines


def render_markdown(results: dict[str, Any], heading_level: int = 1) -> str:
    """Russian summary of decoded results, ready to paste into a chat."""
    h = "#" * heading_level
    if results.get("mode") == "label":
        return _label_markdown(results, h)
    progress = results.get("progress") or {}
    single = results.get("mode") == "single"
    lines = [f"{h} Итоги слепого прослушивания: {results.get('title', '')}", ""]
    unit = "клипов" if single else "групп полностью"
    lines.append(f"Расшифровано {results.get('generated_at', '')}. Оценено {unit}: "
                 f"{progress.get('done', 0)} из {progress.get('total', 0)}.")
    lines.append("")
    if single:
        lines += _single_markdown(results, h)
    else:
        lines += _comparison_markdown(results, h)
    comments = results.get("comments") or []
    if comments:
        lines += ["", f"{h}# Комментарии к группам", ""]
        lines += [f"- **{_cell(c['title'])}**: {_cell(c['comment'])}" for c in comments]
    notes = results.get("notes") or []
    if notes:
        lines += ["", f"{h}# Заметки к вариантам", ""]
        lines += [f"- **{_cell(n['group'])}**, {_cell(n['blind'])} = {_cell(n['name'])}: {_cell(n['note'])}"
                  for n in notes]
    return "\n".join(lines).rstrip() + "\n"


def _comparison_markdown(results: dict[str, Any], h: str) -> list[str]:
    summary = results.get("summary") or {}
    lines = ["Шкала в каждой группе 1..N, где N — число вариантов: 1 — хуже всех, N — лучше всех. "
             "«Балл, %» — оценка, приведённая к 0–100 (100 — лучший в группе), чтобы сравнивать группы "
             "с разным числом вариантов.", "", f"{h}# Общий рейтинг вариантов", ""]
    rows = []
    for place, stat in enumerate(summary.get("by_variant") or [], start=1):
        rows.append([place, f"**{stat['name']}**", stat["description"], _pct(stat["mean_norm"]),
                     _num(stat["mean"]), _num(stat["median"], 1), stat["top_1_count"], stat["last_count"],
                     f"{stat['n']} из {stat['groups_seen']}"])
    lines += _table(["Место", "Вариант", "Что это", "Балл, %", "Средняя", "Медиана", "1-х мест", "Последних",
                     "Оценок"], rows)
    for facet, values in (summary.get("by_facet") or {}).items():
        lines += ["", f"{h}# По категории «{FACET_TITLES_RU.get(facet, facet)}»", ""]
        facet_rows = []
        for value, stats in values.items():
            order = " · ".join(f"{s['name']} {_pct(s['mean_norm'])}" for s in stats if s["n"])
            leader = stats[0]["name"] if stats and stats[0]["n"] else "—"
            facet_rows.append([value, f"**{leader}**", order or "нет оценок"])
        lines += _table(["Значение", "Лидер", "Порядок (балл, %)"], facet_rows)
    lines += ["", f"{h}# По группам", ""]
    group_rows = []
    for group in results.get("groups") or []:
        rated = [r for r in group["variants"] if r["score"] is not None]
        order = " → ".join(f"{r['blind']}={r['name']} ({r['score']})" for r in rated) or "не оценено"
        missing = [r["blind"] for r in group["variants"] if r["score"] is None]
        if rated and missing:
            order += f" · без оценки: {', '.join(missing)}"
        group_rows.append([group["title"], order, group["comment"]])
    lines += _table(["Группа", "Лучший → худший (оценка)", "Комментарий"], group_rows)
    return lines


def _single_markdown(results: dict[str, Any], h: str) -> list[str]:
    summary = results.get("summary") or {}
    labels = results.get("scale_labels") or {}
    label_text = ", ".join(f"{k} — {v}" for k, v in sorted(labels.items(), key=lambda kv: natural_key(kv[0])))
    lines = [f"Каждый клип оценён отдельно{f' ({label_text})' if label_text else ''}. «Слышен брак» — оценка 1–2 "
             f"или тег дефекта; «Чисто на слух» — оценка 4–5 или тег «{CLEAN_TAG}».", "",
             f"{h}# Сводка по ключу", ""]
    crosstab = summary.get("ear_vs_key") or {}
    rows = []
    for stat in summary.get("by_variant") or []:
        cell = crosstab.get(stat["name"], {})
        rows.append([f"**{stat['name']}**", stat["groups_seen"], stat["n"], _num(stat["mean"]),
                     _num(stat["median"], 1), cell.get("defect", 0), cell.get("clean", 0), cell.get("unsure", 0)])
    lines += _table(["В ключе", "Клипов", "Оценено", "Средняя", "Медиана", "Слышен брак", "Чисто на слух",
                     "Не уверен(а)"], rows)
    for facet, values in (summary.get("by_facet") or {}).items():
        lines += ["", f"{h}# По категории «{FACET_TITLES_RU.get(facet, facet)}»", ""]
        facet_rows = [[value, stat["groups_seen"], stat["n"], _num(stat["mean"]), stat.get("defect", 0),
                       stat.get("clean", 0), stat.get("unsure", 0)]
                      for value, stats in values.items() for stat in stats[:1]]
        lines += _table(["Значение", "Клипов", "Оценено", "Средняя", "Слышен брак", "Чисто на слух",
                         "Не уверен(а)"], facet_rows)
    lines += ["", f"{h}# Клипы", ""]
    clip_rows = []
    for group in results.get("groups") or []:
        for row in sorted(group["variants"], key=lambda r: natural_key(r["blind"])):
            clip_rows.append([row["blind"], row["score"] if row["score"] is not None else "—",
                              ", ".join(row["tags"]), VERDICT_TITLES_RU.get(row.get("verdict", ""), ""),
                              row["name"], row["description"], row["note"]])
    lines += _table(["Клип", "Оценка", "Теги", "На слух", "По ключу", "Причины", "Заметка"], clip_rows)
    return lines


def _rate_cell(count: int, rate: float | None) -> str:
    return f"{count} ({_pct(rate)}%)" if rate is not None else str(count)


def _label_markdown(results: dict[str, Any], h: str) -> str:
    progress = results.get("progress") or {}
    gold = results.get("decode_mode") == "gold"
    kind = "разметка эмоций (эталон)" if gold else "слепая проверка утверждений моделей"
    lines = [f"{h} Итоги слепого прослушивания: {results.get('title', '')}", "",
             f"Режим: {kind}. Расшифровано {results.get('generated_at', '')}. Размечено клипов: "
             f"{progress.get('done', 0)} из {progress.get('total', 0)}.", ""]
    missing = results.get("not_in_key") or []
    if missing:
        lines += [f"⚠ Нет в ключе: {', '.join(missing)}.", ""]
    lines += _gold_markdown(results, h) if gold else _verify_markdown(results, h)
    notes = results.get("notes") or []
    if notes:
        lines += ["", f"{h}# Заметки к клипам", ""]
        lines += [f"- **{_cell(n['group'])}** = {_cell(n['name'])}: {_cell(n['note'])}" for n in notes]
    return "\n".join(lines).rstrip() + "\n"


def _label_text(row: dict[str, Any]) -> str:
    if not row["complete"]:
        return "не размечено"
    if row["unclear"]:
        return "не разобрать"
    text = row["core_title"] or str(row["core"])
    if row["alt"] is not None:
        text += f" / {row['alt_title'] or row['alt']}"
    if row["intensity"] is not None:
        text += f", сила {row['intensity_title'] or row['intensity']}"
    return text


def _gold_markdown(results: dict[str, Any], h: str) -> list[str]:
    summary = results.get("summary") or {}
    overall = summary.get("overall") or {}
    cons = summary.get("self_consistency") or {}
    lines = [f"{h}# Общее", ""]
    lines += _table(["Показатель", "Значение"], [
        ["Клипов размечено (с повторами)", f"{overall.get('rated', 0)} из {overall.get('n', 0)}"],
        ["«Не разобрать»", _rate_cell(overall.get("unclear", 0), overall.get("unclear_rate"))],
        ["Открывали текст реплики", _rate_cell(overall.get("text_shown", 0), overall.get("text_shown_rate"))],
    ])
    lines += ["", f"{h}# Согласие с самим собой на скрытых повторах", "",
              "Точное — одна и та же основная эмоция; мягкое — совпадает основная или запасная («либо так, либо "
              "так»); сила — одинаковая сила при точном совпадении эмоции.", ""]
    lines += _table(["Показатель", "Значение"], [
        ["Пар повторов", f"{cons.get('pairs', 0)} (размечено обе: {cons.get('pairs_rated', 0)})"],
        ["Точное совпадение", f"{cons.get('exact_agree', 0)} из {cons.get('judged', 0)} "
                              f"({_pct(cons.get('exact_rate'))}%)"],
        ["Мягкое совпадение", f"{cons.get('soft_agree', 0)} из {cons.get('judged', 0)} "
                              f"({_pct(cons.get('soft_rate'))}%)"],
        ["Совпадение силы", f"{cons.get('intensity_agree', 0)} из {cons.get('intensity_judged', 0)} "
                            f"({_pct(cons.get('intensity_rate'))}%)"],
        ["Оба раза «не разобрать»", cons.get("both_unclear", 0)],
    ])
    no_text = cons.get("no_text") or {}
    lines += ["", "Без открытого текста (ни в оригинале, ни в повторе не открывали текст реплики): "
              f"точное {no_text.get('exact_agree', 0)} из {no_text.get('judged', 0)} "
              f"({_pct(no_text.get('exact_rate'))}%), мягкое {no_text.get('soft_agree', 0)} из "
              f"{no_text.get('judged', 0)} ({_pct(no_text.get('soft_rate'))}%).",
              "", "Правило для «не разобрать»: пары, где оба раза «не разобрать», в доли согласия не входят; "
              "пара, где «не разобрать» только один раз, считается расхождением."]
    differing = [p for p in cons.get("details") or [] if p["rated"] and p["exact"] is False]
    if differing:
        lines += ["", "Расхождения: " + "; ".join(f"{p['original']}↔{p['repeat']} ({p['name']}): "
                                                   f"{p['first'] or 'не разобрать'} / {p['second'] or 'не разобрать'}"
                                                   for p in differing)]
    counts = summary.get("core_counts") or {}
    if counts:
        lines += ["", f"{h}# Основные эмоции (без повторов)", ""]
        titles = {str(c["id"]): c["label"] for c in (results.get("label_config") or {}).get("choices") or []}
        lines += _table(["Эмоция", "Клипов"], [[titles.get(k, k), v] for k, v in counts.items()])
    for facet, title in (("by_bucket", "По корзинам"), ("by_show", "По шоу")):
        values = summary.get(facet) or {}
        if not values:
            continue
        lines += ["", f"{h}# {title}", ""]
        rows = [[value, f"{b['rated']} из {b['n']}", _rate_cell(b["unclear"], b["unclear_rate"]),
                 _rate_cell(b["text_shown"], b["text_shown_rate"]),
                 ", ".join(f"{k} {v}" for k, v in b["core_counts"].items()) or "—"] for value, b in values.items()]
        lines += _table(["Значение", "Размечено", "Не разобрать", "Открывали текст", "Эмоции"], rows)
    lines += ["", f"{h}# Клипы", ""]
    rows = [[r["group"], r["name"], r["bucket"], r["show"], _label_text(r), ", ".join(r["delivery"]),
             "да" if r["text_shown"] else "", r["repeat_of"] or "", r["note"]] for r in results.get("groups") or []]
    lines += _table(["Клип", "По ключу", "Корзина", "Шоу", "Разметка", "Подача", "Текст", "Повтор клипа",
                     "Заметка"], rows)
    return lines


def _verify_markdown(results: dict[str, Any], h: str) -> list[str]:
    summary = results.get("summary") or {}
    trap = summary.get("trap_check") or {}
    lines: list[str] = []
    status = trap.get("status") or ("warning" if trap.get("warn") else "pass")
    counts = (f"подтверждено {trap.get('confirmed', 0)} из {trap.get('traps', 0)}, решительных ответов "
              f"{trap.get('decisive', 0)} из {trap.get('traps', 0)}")
    if status == "warning":
        lines += [f"⚠ **Ловушки: {counts}** (порог {trap.get('threshold')}). "
                  "Слушатель, похоже, соглашается с утверждением, а не с ухом — итогам ниже верить осторожно.", ""]
    elif status == "pass":
        lines += [f"Ловушки: {counts} — проверка пройдена.", ""]
    else:
        lines += [f"⚠ **Ловушки: недостаточно данных** ({counts}; нужно решительных ответов не меньше "
                  f"{trap.get('decisive_needed', 0)}). Проверить, не следует ли слушатель утверждению, нельзя.", ""]
    lines += ["Доли считаются от размеченных клипов модели (ловушки не входят).", "", f"{h}# По моделям", ""]
    header = ["Модель", "Размечено", "Подтверждено", "Не та эмоция", "Ложная тревога", "Не разобрать"]

    def verdict_row(name: str, block: dict[str, Any]) -> list[Any]:
        return [name, f"{block['rated']} из {block['n']}",
                *(_rate_cell(block[v], block[f"{v}_rate"]) for v in CLAIM_VERDICTS)]

    lines += _table(header, [verdict_row(f"**{m['name']}**", m) for m in summary.get("by_model") or []])
    overall = summary.get("overall")
    if overall:
        lines += ["", f"{h}# Все утверждения вместе", ""]
        lines += _table(header, [verdict_row("все", overall)])
    shown = summary.get("text_shown") or {}
    if shown.get("rated"):
        lines += ["", f"Открывали текст реплики: {_rate_cell(shown['text_shown'], shown['text_shown_rate'])}."]
    lines += ["", f"{h}# Клипы", ""]
    rows = [[r["group"], r["claim"] or "", CLAIM_VERDICT_TITLES_RU.get(r["verdict"], r["verdict"]),
             ", ".join(r["models"]), "да" if r["is_trap"] else "", r["name"], r["note"]]
            for r in results.get("groups") or []]
    lines += _table(["Клип", "Утверждение", "Вердикт", "Модели", "Ловушка", "По ключу", "Заметка"], rows)
    return lines
