"""Build the existing-media Wave 6 manifest and evaluate saved benchmark runs; no model calls.

Usage: ``python -m research.emotion_wave6_eval {build-manifest,evaluate} --help``.
Phase 2 verifies claims, not replacement labels: free-text notes never become gold.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from research.emotion_bench_run import file_sha256
from research.emotion_taxonomy import CORE_EMOTIONS, DELIVERY_TAGS, GUARD_REASONS, map_core_to_tts_mood
from stt.show_events import is_non_speech
from utils.atomic_io import write_text_atomic

Row = dict[str, Any]
ROOT = Path("output/exp_emo_det")
DEFAULT_MANIFEST = ROOT / "wave6/clips_85.json"
THRESHOLDS = (0.45, 0.50, 0.55, 0.60, 0.65)
DURATIONS = (0.0, 1.0, 1.5)
VETO_MODES = ("none", "same_mood", "any_emotion", "no_polarity_conflict")
MOODS = ("neutral", "sad", "angry", "fearful", "happy")
REACTION_GIDS = ("p2_c03", "p2_c08", "p2_c40", "p2_c33")
WARNING = (
    "Все 85 клипов — dev/диагностика, не независимая проверка. Перед production нужна свежая "
    "слепая Phase 3 на невиденных эпизодах. Gold Phase 1 и аудит Phase 2 не объединяются в оценку."
)
POLICY = (
    "TTS: только sad→sad, anger→angry, fear→fearful, joy→happy; остальные → neutral, "
    "но исходный core остаётся для семантического F1 и проверки неверного утверждения. "
    "Soft F1: если предсказание совпало с альтернативой, она становится целью; "
    "macro по фиксированным 9/5 классам, отсутствующий класс=0. Для 5 классов используется "
    "эта же консервативная карта; unknown не получает балла за neutral. "
    "Recall: только первичные sad/anger/fear/joy (числитель из того же подмножества); "
    "neutral FAR: доля выразительных TTS среди первичных neutral. "
    "guard из сохранённого предсказания действует, raw.base_guards и прочие диагностики — нет; "
    "low_confidence пересчитывается по текущему порогу из raw.core. "
    "Порядок блокировок: non_speech, short_cue, low_confidence, guard, veto. "
    "Veto влияет только на выразительный TTS. same_mood требует совпадения выразительного настроения; "
    "any_emotion — известного ненейтрального core; no_polarity_conflict блокирует при confidence≥0.80 "
    "и neutral либо конфликте joy с anger/sad/fear; unknown не считается эмоцией. "
    "Phase 2: notes не gold; clean/avoided не означает правильную новую эмоцию. "
    "Confirmed hits требуют выразительного TTS с совпавшим настроением; confirmed без "
    "выразительного соответствия учитываются отдельно и не дают hits за neutral. "
    "Confirmed emitted считает все выразительные выходы на confirmed, включая ошибочные. "
    "3 из 5 ловушек признаны слабо эмоциональными: traps_clean — диагностика, не точность."
)


def _read(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: str | Path, data: Any) -> None:
    write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _index(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, Row]:
    indexed: dict[str, Row] = {}
    for row in rows:
        gid = str(row[key])
        if gid in indexed:
            if indexed[gid] != row:
                raise ValueError(f"Conflicting duplicate {key}: {gid}")
            continue
        indexed[gid] = dict(row)
    return indexed


def _text(value: Any) -> str:
    return " ".join(value) if isinstance(value, list) else str(value or "")


def _source_nonspeech(*rows: Mapping[str, Any]) -> bool:
    return any(
        row.get("non_speech") is True or row.get("nonspeech") is True
        or row.get("speech") is False or row.get("bucket") in ("non_speech", "nonspeech")
        for row in rows
    )


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name}: expected finite number, got {value!r}")
    return float(value)


def _clip(meta: Mapping[str, Any], pack: Path, gid: str, phase: str) -> Row:
    start, end = (_finite(meta[k], f"{phase}_{gid}.{k}") for k in ("start_s", "end_s"))
    if start < 0 or end <= start:
        raise ValueError(f"{phase}_{gid}: invalid time window")
    cue = meta["cue"]
    if type(cue) is not int:
        raise ValueError(f"{phase}_{gid}: cue must be int")
    media = pack.resolve() / "media" / gid
    return {
        "gid": f"{phase}_{gid}", "cue": cue, "show": meta["show"], "episode": meta["episode"],
        "start_s": start, "end_s": end, "duration_s": end - start,
        "text": _text(meta.get("text")), "previous_text": _text(meta.get("previous_text")),
        "next_text": _text(meta.get("next_text")), "target": str(media / "clip_target.wav"),
        "context": str(media / "clip_context.wav"), "clip_video": str(media / "clip.mp4"),
        "frames": {key: str(media / f"frame_{key}.jpg") for key in ("start", "mid", "end")},
        "baseline": meta.get("baseline") or {}, "base_guards": meta.get("base_guards") or [],
        "non_speech": _source_nonspeech(meta, meta.get("source") or {})
        or is_non_speech(_text(meta.get("text"))),
    }


def build_manifest(
    phase1_clips: str | Path = ROOT / "phase1_pack/clips.json",
    phase1_gold: str | Path = ROOT / "phase1_pack/gold.json",
    phase2_pack: str | Path = ROOT / "phase2_pack",
    phase2_detect: str | Path = ROOT / "wave5/emotions_320.json",
    *, check_files: bool = True,
) -> Row:
    """Join original pack schemas and reference their existing media, without rendering."""
    phase1_clips, phase2_pack = Path(phase1_clips), Path(phase2_pack)
    gold = _index(_read(phase1_gold)["items"], "group")
    clips: list[Row] = []
    for gid, source in _index(_read(phase1_clips)["clips"], "gid").items():
        item = gold.get(gid, {})
        clip = _clip(source, phase1_clips.parent, gid, "p1")
        clip["non_speech"] |= gid == "c14" or _source_nonspeech(item, item.get("meta") or {})
        if not clip["non_speech"] and (
            not item.get("complete") or item.get("unclear") or item.get("core") not in CORE_EMOTIONS
        ):
            raise ValueError(f"p1_{gid}: missing complete, clear gold annotation")
        if item.get("alt") is not None and item["alt"] not in CORE_EMOTIONS:
            raise ValueError(f"p1_{gid}: invalid gold alternative")
        if any(tag not in DELIVERY_TAGS for tag in item.get("delivery", [])):
            raise ValueError(f"p1_{gid}: invalid gold delivery")
        clip.update(
            eval_role="phase1_nonspeech" if clip["non_speech"] else "phase1_gold",
            gold_core=item.get("core"), gold_alt=item.get("alt"),
            gold_intensity=item.get("intensity"), gold_delivery=item.get("delivery", []),
            bucket=source.get("bucket", item.get("bucket", "")), split=source.get("split", ""),
        )
        clips.append(clip)

    groups = _index(_read(phase2_pack / "blind_pack.json")["groups"], "id")
    keys = _read(phase2_pack / "key.json")["items"]
    results = _index(_read(phase2_pack / "results_decoded.json")["groups"], "group")
    detected: dict[tuple[str, int], Row] = {}
    for row in _read(phase2_detect)["cues"]:
        identity = (row["episode"], row["cue"])
        if identity in detected:
            raise ValueError(f"Duplicate detection identity: {identity}")
        detected[identity] = row
    if set(groups) != set(keys) or set(groups) != set(results):
        raise ValueError("Phase 2 blind_pack, key and results_decoded gids must match")
    for gid in groups:
        key, result = keys[gid], results[gid]
        meta = key["meta"]
        source = {**detected.get((meta["episode"], meta["cue"]), {}), **meta}
        clip = _clip(source, phase2_pack, gid, "p2")
        clip["non_speech"] |= _source_nonspeech(key, result, meta.get("source") or {})
        claim, verdict = meta["claimed_core"], result["core"]
        if claim not in CORE_EMOTIONS or verdict not in (
            "confirmed", "wrong_emotion", "false_alarm", "unclear",
        ) or not result.get("complete"):
            raise ValueError(f"p2_{gid}: invalid claim or incomplete verdict")
        trap = bool(key["is_trap"])
        clip.update(
            eval_role="phase2_trap" if trap else "phase2_claim", claimed_core=claim,
            verdict=verdict, note=result.get("note", ""), models=key.get("models", []),
            bucket=key.get("bucket", ""), is_trap=trap,
        )
        clips.append(clip)
    if check_files:
        for clip in clips:
            for path in (clip["target"], clip["context"], *clip["frames"].values()):
                if not Path(path).is_file():
                    raise FileNotFoundError(f"{clip['gid']}: missing media {path}; use --no-check-files to inspect")
    return {"schema": "emotion_wave6_manifest/1", "clips": clips}


def conservative_tts_mood(core: str) -> str:
    """Only the four faithful expressive mappings; retain other cores outside this function."""
    return {"sad": "sad", "anger": "angry", "fear": "fearful", "joy": "happy"}.get(core, "neutral")


def _pred_core(pred: Mapping[str, Any]) -> str:
    raw = pred.get("raw") or {}
    core = raw.get("core", pred.get("core", "unknown"))
    return "unknown" if raw.get("parse_failed") or pred.get("parse_failed") else str(core)


def apply_decision_rule(
    pred: Mapping[str, Any], clip: Mapping[str, Any], *, min_confidence: float,
    min_duration_s: float, filter_non_speech: bool, veto_pred: Mapping[str, Any] | None = None,
    veto_mode: str = "none",
) -> Row:
    """Replay raw core with adjustable thresholds, retaining genuine saved guards."""
    if veto_mode not in VETO_MODES:
        raise ValueError(f"Unknown veto mode: {veto_mode}")
    if not 0 <= _finite(min_confidence, "min_confidence") <= 1:
        raise ValueError("min_confidence must be in 0..1")
    if _finite(min_duration_s, "min_duration_s") < 0:
        raise ValueError("min_duration_s must be nonnegative")
    if veto_mode != "none" and veto_pred is None:
        raise ValueError(f"{veto_mode}: a veto prediction is required")
    core = _pred_core(pred)
    confidence = _finite(pred.get("confidence", 0), "prediction confidence")
    if not 0 <= confidence <= 1:
        raise ValueError("prediction confidence must be in 0..1")
    raw = pred.get("raw") or {}
    guards = set(pred.get("guard") or []) & set(GUARD_REASONS)
    events = raw.get("events") or pred.get("events") or {}
    nonspeech = (
        clip.get("non_speech") or _source_nonspeech(pred, raw)
        or (events.get("music", 0) >= 0.70 and events.get("speech", 1) < 0.15)
    )
    blocked: str | None = None
    if filter_non_speech and nonspeech:
        blocked = "non_speech"
    elif _finite(clip["duration_s"], "duration_s") < min_duration_s:
        blocked = "short_cue"
    elif confidence < min_confidence:
        blocked = "low_confidence"
    elif guards - {"low_confidence"} or core not in CORE_EMOTIONS:
        blocked = "guard"
    mood = conservative_tts_mood(core)
    if not blocked and mood != "neutral" and veto_mode != "none":
        assert veto_pred is not None
        veto = apply_decision_rule(
            veto_pred, {"duration_s": 0}, min_confidence=0, min_duration_s=0, filter_non_speech=True,
        )
        other = veto["core"]
        if veto_mode == "same_mood":
            allowed = veto["emitted"] and veto["tts_mood"] == mood
        elif veto_mode == "any_emotion":
            allowed = other in CORE_EMOTIONS and other != "neutral"
        else:
            negative = {"anger", "sad", "fear"}
            # Guarded abstentions (e.g. anger blocked by noise) must not count as confident genuine neutral.
            genuine = veto["blocked_by"] is None and other in CORE_EMOTIONS
            conflict = genuine and (
                other == "neutral" or (core == "joy" and other in negative)
                or (core in negative and other == "joy")
            )
            allowed = not (_finite(veto_pred.get("confidence", 0), "veto confidence") >= 0.80 and conflict)
        if not allowed:
            blocked = "veto"
    # Failed parsing must not acquire free semantic neutral credit.
    effective = ("unknown" if core not in CORE_EMOTIONS else "neutral") if blocked else core
    mood = conservative_tts_mood(effective)
    return {"core": effective, "tts_mood": mood, "emitted": mood != "neutral", "blocked_by": blocked}


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _count_outcomes(rows: Sequence[Row], decisions: Mapping[str, Row]) -> Row:
    emitting = sum(decisions[c["gid"]]["emitted"] for c in rows)
    return {"n": len(rows), "still_emitting": emitting, "clean": len(rows) - emitting}


def _soft_f1(clips: Sequence[Row], decisions: Mapping[str, Row], *, moods: bool) -> Row:
    classes = MOODS if moods else CORE_EMOTIONS
    labels = []
    for clip in clips:
        primary, alt, pred = clip["gold_core"], clip.get("gold_alt"), decisions[clip["gid"]]["core"]
        if moods:
            primary = conservative_tts_mood(primary)
            alt = conservative_tts_mood(alt) if alt else None
            pred = conservative_tts_mood(pred) if pred in CORE_EMOTIONS else "unknown"
        labels.append((alt if pred == alt else primary, pred))
    per_class = {}
    for label in classes:
        tp = sum(t == p == label for t, p in labels)
        fp = sum(p == label and t != label for t, p in labels)
        fn = sum(t == label and p != label for t, p in labels)
        per_class[label] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return {
        "n": len(labels), "soft_macro_f1": sum(per_class.values()) / len(classes) if labels else None,
        "per_class_f1": per_class,
    }


def score_decisions(clips: Sequence[Row], predictions: Mapping[str, Row], decisions: Mapping[str, Row]) -> Row:
    """Separate primary gold metrics from claim-audit diagnostics; coverage is required."""
    gold = [c for c in clips if c["eval_role"] == "phase1_gold"]
    expressive = [c for c in gold if conservative_tts_mood(c["gold_core"]) != "neutral"]
    neutral = [c for c in gold if c["gold_core"] == "neutral"]

    def right(clip: Row) -> bool:
        decision = decisions[clip["gid"]]
        return decision["emitted"] and decision["tts_mood"] in {
            conservative_tts_mood(clip["gold_core"]), conservative_tts_mood(clip.get("gold_alt")),
        }

    emitted = sum(decisions[c["gid"]]["emitted"] for c in gold)
    correct = sum(right(c) for c in gold)
    legacy_emitted = sum(
        map_core_to_tts_mood(decisions[c["gid"]]["core"], 1 if decisions[c["gid"]]["core"] != "neutral" else None,
                             ())["tts_mood"] != "neutral"
        for c in gold if decisions[c["gid"]]["core"] in CORE_EMOTIONS
    )
    recall_hits = sum(right(c) for c in expressive)
    neutral_fa = sum(decisions[c["gid"]]["emitted"] for c in neutral)
    c14 = [c for c in clips if c["gid"] == "p1_c14"]
    claims = [c for c in clips if c["eval_role"] == "phase2_claim"]
    confirmed = [c for c in claims if c["verdict"] == "confirmed"]
    nonexpressive_confirmed = [c["gid"] for c in confirmed if conservative_tts_mood(c["claimed_core"]) == "neutral"]
    confirmed_emitted = sum(decisions[c["gid"]]["emitted"] for c in confirmed)
    confirmed_hits = sum(
        decisions[c["gid"]]["emitted"]
        and decisions[c["gid"]]["tts_mood"] == conservative_tts_mood(c["claimed_core"])
        for c in confirmed
    )
    false_or_nonspeech = [c for c in claims if c["verdict"] == "false_alarm" or c["non_speech"]]
    wrong = [c for c in claims if c["verdict"] == "wrong_emotion"]
    avoided = sum(decisions[c["gid"]]["core"] != c["claimed_core"] for c in wrong)

    def diagnostic(clip: Row) -> Row:
        gid = clip["gid"]
        return {
            "verdict": clip.get("verdict"), "claimed_core": clip.get("claimed_core"),
            "prediction": {"core": _pred_core(predictions[gid]), "confidence": predictions[gid].get("confidence")},
            "decision": decisions[gid], "claim_repeated": decisions[gid]["core"] == clip["claimed_core"],
            "tts_emitted": decisions[gid]["emitted"],
            "status": "still_emitting" if decisions[gid]["emitted"] else "clean",
            "note": clip.get("note", ""),
        }

    traps = [c for c in clips if c["eval_role"] == "phase2_trap"]
    return {
        "phase1": {
            "n": len(gold), "tts_emitted": emitted, "legacy_tts_emitted": legacy_emitted,
            "tts_right": correct, "tts_harmful": emitted - correct,
            "tts_precision": _ratio(correct, emitted), "recall_hits": recall_hits,
            "recall_n": len(expressive), "tts_recall": _ratio(recall_hits, len(expressive)),
            "neutral_n": len(neutral), "neutral_false_alarms": neutral_fa,
            "neutral_far": _ratio(neutral_fa, len(neutral)),
            "nonspeech_c14_clean": not decisions["p1_c14"]["emitted"] if c14 else None,
            "nonspeech_c14_details": _count_outcomes(c14, decisions),
            "nine_class": _soft_f1(gold, decisions, moods=False),
            "five_class": _soft_f1(gold, decisions, moods=True),
        },
        "phase2": {
            "n_claims": len(claims), "confirmed_n": len(confirmed), "confirmed_hits": confirmed_hits,
            "confirmed_emitted": confirmed_emitted, "confirmed_precision": _ratio(confirmed_hits, confirmed_emitted),
            "confirmed_expressive_n": len(confirmed) - len(nonexpressive_confirmed),
            "confirmed_nonexpressive_gids": nonexpressive_confirmed,
            "fa_and_nonspeech_clean": _count_outcomes(false_or_nonspeech, decisions),
            "wrong_claim_n": len(wrong), "wrong_claim_avoided": avoided,
            "reaction_shot_check": {c["gid"]: diagnostic(c) for c in claims if c["gid"] in REACTION_GIDS},
            "reaction_shot_missing": [gid for gid in REACTION_GIDS if gid not in decisions],
            "traps_clean": {**_count_outcomes(traps, decisions),
                            "outcomes": {c["gid"]: diagnostic(c) for c in traps},
                            "caution": "3 из 5 ловушек признаны слабо эмоциональными; это не gold neutral."},
        },
        "anger_emissions": {
            "n": len(clips), "count": sum(d["tts_mood"] == "angry" for d in decisions.values()),
        },
    }


def _load_runs(runs_dir: str | Path, gids: set[str], *, manifest_sha256: str | None = None) -> dict[str, Row]:
    runs: dict[str, Row] = {}
    for path in sorted(Path(runs_dir).glob("*.json")):
        if path.name.endswith(".cold_verify.json"):
            continue
        run = _read(path)
        if not isinstance(run, dict) or run.get("schema") != "emotion_bench_run/1":
            continue
        arm = run["arm_id"]
        if arm in runs:
            raise ValueError(f"Duplicate arm_id: {arm}")
        settings = run.get("settings") or {}
        if manifest_sha256 and settings.get("clips_sha256") and settings["clips_sha256"] != manifest_sha256:
            raise ValueError(
                f"{path}: arm {arm} was run on another manifest (clips_sha256 {settings['clips_sha256'][:12]} != "
                f"{manifest_sha256[:12]})"
            )
        predictions = run.get("predictions")
        if not isinstance(predictions, dict):
            raise ValueError(f"{path}: predictions must be keyed by gid")
        missing = sorted(gids - predictions.keys())
        extra = sorted(predictions.keys() - gids)
        if missing:
            raise ValueError(
                f"{path}: incomplete arm {arm}, missing {len(missing)}/{len(gids)} gids: "
                f"{', '.join(missing[:8])}; rerun this arm with the Wave 6 --clips manifest"
            )
        if extra:
            raise ValueError(
                f"{path}: arm {arm} has {len(extra)} unexpected gids outside manifest ({', '.join(extra[:8])})"
            )
        runs[arm] = run
    if not runs:
        raise ValueError(f"No emotion_bench_run/1 JSON runs in {runs_dir}")
    return runs


def _performance(run: Mapping[str, Any]) -> Row:
    timing = run.get("timing") or {}
    return {
        **{key: timing.get(key) for key in ("mean_ms", "p50_ms", "extrapolated_1200_s")},
        "peak_vram_mb": (run.get("memory") or {}).get("peak_vram_mb"),
        "exact_label_match_rate": (run.get("determinism") or {}).get("exact_label_match_rate"),
    }


def evaluate(
    manifest: str | Path = DEFAULT_MANIFEST, runs_dir: str | Path = ROOT / "wave6/runs",
    *, veto_arms: Sequence[str] = (),
) -> Row:
    """Score complete gid-paired arms and every requested distinct primary/veto combination."""
    document = _read(manifest)
    if document.get("schema") != "emotion_wave6_manifest/1":
        raise ValueError("Expected emotion_wave6_manifest/1 manifest")
    clips = document["clips"]
    indexed = _index(clips, "gid")
    if not clips or len(indexed) != len(clips):
        raise ValueError("Manifest must contain nonempty, unique clips")
    manifest_path = Path(manifest)
    runs = _load_runs(runs_dir, set(indexed), manifest_sha256=file_sha256(manifest_path))
    missing_veto = set(veto_arms) - runs.keys()
    if missing_veto:
        raise ValueError(f"Requested veto arms absent: {', '.join(sorted(missing_veto))}; add their complete runs")
    report: Row = {
        "schema": "emotion_wave6_eval/1", "warning": WARNING, "policy": POLICY,
        "manifest": str(Path(manifest).resolve()), "n_clips": len(clips),
        "role_counts": dict(Counter(c["eval_role"] for c in clips)), "arms": {}, "hybrids": [],
        "timing_assumptions": (
            "Проекция на 1200 реплик: 0.29 × время полного первичного прогона — только стоимость "
            "второго этапа. С акустическим veto: полный проход выбранного акустического arm + "
            "0.29 × первичный arm. Это расчёт, а не замер совместного запуска; доля 29% фиксирована, "
            "отбор не моделируется; загрузка моделей, рендер кадров, I/O и совместная VRAM не учтены. "
            "Veto в метриках проверен на всех клипах, а не на смоделированном shortlist."
        ),
    }

    def scenario(primary: Row, threshold: float, duration: float, nonspeech: bool,
                 veto: Row | None = None, mode: str = "none") -> Row:
        predictions = primary["predictions"]
        decisions = {
            c["gid"]: apply_decision_rule(
                predictions[c["gid"]], c, min_confidence=threshold, min_duration_s=duration,
                filter_non_speech=nonspeech,
                veto_pred=veto["predictions"][c["gid"]] if veto else None, veto_mode=mode,
            ) for c in clips
        }
        return {
            "rule": {"min_confidence": threshold, "min_duration_s": duration,
                     "filter_non_speech": nonspeech, "veto_mode": mode},
            **score_decisions(clips, predictions, decisions), "decisions": decisions,
        }

    for arm, run in runs.items():
        performance = _performance(run)
        direct_s = performance["extrapolated_1200_s"]
        stage_s = direct_s * 0.29 if direct_s is not None else None
        report["arms"][arm] = {
            "coverage": {"predicted": len(indexed), "required": len(indexed),
                         "extra_gids": sorted(set(run["predictions"]) - indexed.keys())},
            "performance": performance,
            "hybrid_projection": {"stage2_only_1200_s": stage_s, "total_1200_s": None,
                                  "first_pass_arm": None},
            "raw": scenario(run, 0, 0, False), "filtered": scenario(run, 0.50, 1.5, True),
            "filtered_no_dur": scenario(run, 0.50, 0.0, True),
            "sweep": {f"{threshold:.2f}": scenario(run, threshold, 1.5, True) for threshold in THRESHOLDS},
            "duration_sweep": {f"{dur:.1f}s": scenario(run, 0.50, dur, True) for dur in DURATIONS},
            "settings": {k: (run.get("settings") or {}).get(k) for k in ("apply_base_guards", "min_confidence",
                                                                          "clips_sha256")},
        }
        for veto_arm in dict.fromkeys(veto_arms):
            if veto_arm == arm:
                continue
            veto = runs[veto_arm]
            acoustic_s = _performance(veto)["extrapolated_1200_s"]
            report["hybrids"].append({
                "primary_arm": arm, "veto_arm": veto_arm,
                "projection": {
                    "acoustic_all_1200_s": acoustic_s, "primary_29pct_1200_s": stage_s,
                    "total_1200_s": (
                        acoustic_s + stage_s if acoustic_s is not None and stage_s is not None else None
                    ),
                },
                "modes": {mode: {
                    f"{threshold:.2f}": scenario(run, threshold, 1.5, True, veto, mode)
                    for threshold in THRESHOLDS
                } for mode in VETO_MODES[1:]},
            })
    return report


def render_markdown(report: Mapping[str, Any]) -> str:
    """Concise Russian report; full decisions and denominators remain in the JSON companion."""
    def fmt(value: Any) -> str:
        return "н/д" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)

    lines = [
        "# Wave 6: проверка правил эмоций", "", report["warning"], "",
        f"Клипов: {report['n_clips']}; роли: {report['role_counts']}.", "",
        report["policy"], "", "## Phase 1: только gold", "",
        "| Arm / правило | n | TTS | Верно | Вредно | Precision | Recall (попадания/n) "
        "| FAR (ошибки/n) | F1 9/5 | c14 чисто/n |",
        "|---|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    scenarios = [
        (f"{arm}/{name}", data[name])
        for arm, data in report["arms"].items() for name in ("raw", "filtered")
    ]
    scenarios += [
        (f"{h['primary_arm']}+{h['veto_arm']}/{mode}/τ=0.50", grid["0.50"])
        for h in report["hybrids"] for mode, grid in h["modes"].items()
    ]
    for name, score in scenarios:
        p = score["phase1"]
        c14 = p["nonspeech_c14_details"]
        lines.append(
            f"| {name} | {p['n']} | {p['tts_emitted']} | {p['tts_right']} | {p['tts_harmful']} | "
            f"{fmt(p['tts_precision'])} | {fmt(p['tts_recall'])} ({p['recall_hits']}/{p['recall_n']}) | "
            f"{fmt(p['neutral_far'])} ({p['neutral_false_alarms']}/{p['neutral_n']}) | "
            f"{fmt(p['nine_class']['soft_macro_f1'])}/{fmt(p['five_class']['soft_macro_f1'])} | "
            f"{c14['clean']}/{c14['n']} |"
        )
    lines += [
        "", "## Phase 2: аудит, не gold", "",
        "«Ещё TTS» — число всё ещё выразительных выходов; меньше не обязательно правильнее.", "",
        "| Arm / правило | Подтверждено: hits/emitted (n) | FA∪non-speech: ещё TTS/n "
        "| Неверная claim устранена/n | Ловушки: ещё TTS/n | Злость / все |",
        "|---|---|---|---|---|---|",
    ]
    for name, score in scenarios:
        p = score["phase2"]
        fa, trap, anger = p["fa_and_nonspeech_clean"], p["traps_clean"], score["anger_emissions"]
        lines.append(
            f"| {name} | {p['confirmed_hits']}/{p['confirmed_emitted']} ({p['confirmed_n']}) | "
            f"{fa['still_emitting']}/{fa['n']} | {p['wrong_claim_avoided']}/{p['wrong_claim_n']} | "
            f"{trap['still_emitting']}/{trap['n']} | {anger['count']}/{anger['n']} |"
        )
    lines += [
        "", "Полный sweep τ=0.45/0.50/0.55/0.60/0.65 и решения всех veto сохранены в JSON.",
        "3/5 ловушек признаны слабо эмоциональными. Заметки не превращаются в новые метки.",
    ]
    for arm, data in report["arms"].items():
        p = data["raw"]["phase2"]
        lines.append(
            f"- {arm}: confirmed {p['confirmed_n']}, выразительных соответствий "
            f"{p['confirmed_expressive_n']}; без соответствия: "
            f"{', '.join(p['confirmed_nonexpressive_gids']) or 'нет'}."
        )
    lines += [
        "", "## Контроль кадров реакции, лексического смещения и ловушек", "",
        "c03/c08/c40 — кадры реакции (эмоция собеседника, не обязательно говорящего); "
        "c33 — ведущий новостей, проверка лексического смещения. Это не новые gold-метки.",
        "Пары значений: raw → filtered; изменение фильтрами не приписывается акустическому arm. "
        "«Claim повторена» сравнивает эффективный core, «TTS» — выразительный выход.",
        "",
        "| Arm | gid / проверка | Вердикт / claim | Предсказание | Core raw → filtered "
        "| Claim повторена raw → filtered | TTS raw → filtered | Статус raw → filtered | Блок raw → filtered |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def yes_no(value: bool) -> str:
        return "да" if value else "нет"

    for arm, data in report["arms"].items():
        p = data["raw"]["phase2"]
        filtered = data["filtered"]["phase2"]
        raw_items = {**p["reaction_shot_check"], **p["traps_clean"]["outcomes"]}
        filtered_items = {**filtered["reaction_shot_check"], **filtered["traps_clean"]["outcomes"]}
        for gid, item in raw_items.items():
            other = filtered_items[gid]
            raw_decision, filtered_decision = item["decision"], other["decision"]
            kind = (
                "ловушка" if gid in p["traps_clean"]["outcomes"]
                else "ведущий новостей: лексическое смещение" if gid == "p2_c33" else "кадр реакции"
            )
            statuses = ["ещё TTS" if row["tts_emitted"] else "чисто" for row in (item, other)]
            lines.append(
                f"| {arm} | {gid} / {kind} | {item['verdict']} / {item['claimed_core']} | "
                f"{item['prediction']['core']} | {raw_decision['core']} → {filtered_decision['core']} | "
                f"{yes_no(item['claim_repeated'])} → {yes_no(other['claim_repeated'])} | "
                f"{yes_no(item['tts_emitted'])} → {yes_no(other['tts_emitted'])} | "
                f"{statuses[0]} → {statuses[1]} | "
                f"{raw_decision['blocked_by'] or '—'} → {filtered_decision['blocked_by'] or '—'} |"
            )
        if p["reaction_shot_missing"]:
            lines.append(f"- {arm}: отсутствуют контрольные gid: {p['reaction_shot_missing']}.")
    lines += [
        "", "## Скорость и воспроизводимость", "", report["timing_assumptions"], "",
        "| Arm | mean_ms | p50_ms | 1200, с | VRAM, MiB | exact label match | Только 29%, с |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, data in report["arms"].items():
        p = data["performance"]
        values = [p[k] for k in ("mean_ms", "p50_ms", "extrapolated_1200_s",
                                 "peak_vram_mb", "exact_label_match_rate")]
        lines.append(f"| {arm} | " + " | ".join(map(fmt, values))
                     + f" | {fmt(data['hybrid_projection']['stage2_only_1200_s'])} |")
    for hybrid in report["hybrids"]:
        p = hybrid["projection"]
        lines.append(
            f"- {hybrid['primary_arm']} + {hybrid['veto_arm']}: полный акустический проход "
            f"{fmt(p['acoustic_all_1200_s'])} с + 29% первичного {fmt(p['primary_29pct_1200_s'])} с "
            f"= {fmt(p['total_1200_s'])} с (проекция)."
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point with atomic UTF-8 JSON and Markdown outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-manifest", help="Reference existing Phase 1/2 media")
    build.add_argument("--phase1-clips", type=Path, default=ROOT / "phase1_pack/clips.json")
    build.add_argument("--phase1-gold", type=Path, default=ROOT / "phase1_pack/gold.json")
    build.add_argument("--phase2-pack", type=Path, default=ROOT / "phase2_pack")
    build.add_argument("--phase2-detect", type=Path, default=ROOT / "wave5/emotions_320.json")
    build.add_argument("--out", type=Path, default=DEFAULT_MANIFEST)
    build.add_argument("--check-files", action=argparse.BooleanOptionalAction, default=True)
    score = commands.add_parser("evaluate", help="Evaluate saved, complete benchmark arms")
    score.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    score.add_argument("--runs-dir", type=Path, default=ROOT / "wave6/runs")
    score.add_argument("--veto-arms", nargs="+", default=[])
    score.add_argument("--out-md", type=Path, default=ROOT / "wave6/evaluation.md")
    score.add_argument("--out-json", type=Path, default=ROOT / "wave6/evaluation.json")
    args = parser.parse_args(argv)
    try:
        if args.command == "build-manifest":
            result = build_manifest(
                args.phase1_clips, args.phase1_gold, args.phase2_pack, args.phase2_detect,
                check_files=args.check_files,
            )
            _write_json(args.out, result)
            counts = dict(Counter(c["eval_role"] for c in result["clips"]))
            print(f"{args.out}: {len(result['clips'])} clips, {counts}")
        else:
            result = evaluate(args.manifest, args.runs_dir, veto_arms=args.veto_arms)
            markdown = render_markdown(result)
            _write_json(args.out_json, result)
            write_text_atomic(args.out_md, markdown)
            print(f"{args.out_json}\n{args.out_md}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
