"""Build an existing-media Wave 8 manifest and evaluate saved runs on CPU only.

Run ``python -m research.emotion_wave8_eval --build-manifest`` or ``--eval``.
Claim verification is not multiclass gold: a different prediction is unverified,
even when a listener's free-text note appears to suggest it.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

from research import emotion_wave6_eval as w6
from research.detect_emotions import check_output_path
from research.emotion_taxonomy import CORE_EMOTIONS
from utils.atomic_io import write_text_atomic

Row = dict[str, Any]
ROOT = w6.ROOT
DEFAULT_MANIFEST = ROOT / "wave8/clips_130.json"
ANGER_THRESHOLDS = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70)
VERDICTS = ("confirmed", "wrong_emotion", "false_alarm", "unclear")
AUDIO_ARM = "qwen25_omni_7b_audio_logit_sink"
AV_ARMS = ("qwen25_omni_7b_av_logit", "qwen25_omni_7b_av_logit_sink")
TEXT_ARM = "qwen25_omni_7b_text_only_sink"
LEGACY_PHASES = ("phase1", "phase2", "phase3", "phase3b")
BLIND_PACK_PREFIXES = {"phase3": "p3", "phase3b": "p3b", "phase4": "p4"}
POLICY = (
    "Phase 1 gold, Phase 2 audit, Phase 3 blind and optional Phase 3B remain separate; "
    "no pooled accuracy. A confirmed hit requires the exact rated claim. Repeating a rejected "
    "claim is matched_rejected, not a hit; any other emotional label is new_unverified_emotion. "
    "Notes never become replacement gold. Unrated clips never earn confirmed hits. "
    "Saved effective cores and all saved guards are retained; non-speech abstains. "
    "No common confidence floor is added. Anger restoration respects the source run's "
    "min_confidence; an explicit low_confidence guard cannot be reopened without that setting "
    "and sufficient saved step-1 confidence. Confirmed hits / total TTS emitted is a confirmed "
    "share lower bound, not precision: unverified emissions remain in the denominator. "
    "TTS uses only anger/sad/fear/joy; F1 uses Wave 6 fixed 5/9 classes and soft alternatives. "
    "Phase 3 has already been inspected: layer sweeps are retrospective diagnostics, not fresh validation."
)


def _phase(clip: Mapping[str, Any]) -> str:
    return str(clip["eval_role"]).split("_", 1)[0]


def _phases(clips: Sequence[Row]) -> tuple[str, ...]:
    return (*LEGACY_PHASES, "phase4") if any(_phase(c) == "phase4" for c in clips) else LEGACY_PHASES


def _source_cue(row: Mapping[str, Any]) -> tuple[str, int]:
    return str(Path(row["episode"]).expanduser().resolve()), int(row["cue"])


def _ratings(pack: Path) -> dict[str, Row]:
    """Prefer current ratings over a possibly stale decoded export."""
    decoded = pack / "results_decoded.json"
    rows = w6._index(w6._read(decoded)["groups"], "group") if decoded.is_file() else {}
    ratings = pack / "ratings.json"
    if ratings.is_file():
        for gid, rating in w6._read(ratings)["groups"].items():
            rows[gid] = {**rows.get(gid, {}), **rating,
                         "complete": rating.get("core") in VERDICTS}
    return rows


def _enrich(clip: Row, meta: Mapping[str, Any], turns_cache: dict[str, Any]) -> None:
    """Retain source telemetry; load only existing DiariZen files, never models."""
    show = str(clip["show"])
    saved_acoustics = clip.get("acoustics") or {}
    clip.update(
        show_type=meta.get("show_type") or (
            "anime" if show == "Death Note" else "animation" if show == "Superman Doomsday"
            else "live_action"
        ),
        ru_text=w6._text(meta.get("ru_text", meta.get("text_ru", clip.get("ru_text")))),
        acoustics=meta.get("acoustics") or clip.get("acoustics") or {},
        baseline=meta.get("baseline") or clip.get("baseline") or {},
        claimed_core=clip.get("claimed_core"), is_trap=bool(clip.get("is_trap", False)),
        models=clip.get("models") or [], verdict=clip.get("verdict"), note=clip.get("note", ""),
        stage1=meta.get("stage1") or clip.get("stage1"),
        source=meta.get("source") or clip.get("source") or {},
    )
    start = w6._finite(clip["start_s"], f"{clip['gid']}.start_s")
    end = w6._finite(clip["end_s"], f"{clip['gid']}.end_s")
    if start < 0 or end <= start:
        raise ValueError(f"{clip['gid']}: invalid time window")
    clip["duration_s"] = end - start
    episode_dir = meta.get("episode_dir") or meta.get("source_dir") or clip.get("episode_dir")
    clip["episode_dir"] = str(episode_dir) if episode_dir else None
    clip["second_speaker_s"] = next((value for value in (
        meta.get("second_speaker_s"), clip.get("second_speaker_s"),
        clip["acoustics"].get("second_speaker_s"), saved_acoustics.get("second_speaker_s"),
    ) if value is not None), None)
    clip["speaker_count"] = next((value for value in (
        meta.get("speaker_count"), clip.get("speaker_count"),
        meta.get("n_turn_speakers"), clip.get("n_turn_speakers"),
        clip["acoustics"].get("n_turn_speakers"), saved_acoustics.get("n_turn_speakers"),
    ) if value is not None), None)
    if clip["second_speaker_s"] is not None:
        clip["second_speaker_status"] = "saved"
    elif episode_dir:
        # Lazy import allows independent evaluator tests before the detector worker lands.
        from research.detect_emotions import load_diarization_turns, second_speaker_overlap

        key = str(episode_dir)
        if key not in turns_cache:
            turns_cache[key] = load_diarization_turns(Path(episode_dir))
        seconds, count = second_speaker_overlap(turns_cache[key], start, end)
        clip.update(second_speaker_s=seconds, speaker_count=count,
                    second_speaker_status="measured" if seconds is not None else "unavailable")
    else:
        clip["second_speaker_status"] = "unavailable"


def build_manifest(
    wave6_manifest: str | Path = ROOT / "wave6/clips_85.json",
    phase3_pack: str | Path = ROOT / "phase3_pack",
    *, phase3b_pack: str | Path | None = None,
    phase4_pack: Path | None = None,
    phase1_clips: str | Path | None = None,
    phase2_pack: str | Path | None = None,
    check_files: bool = True,
) -> Row:
    """Extend all Wave 6 clips; paths reference the exact already-rendered media."""
    base = w6._read(wave6_manifest)
    if base.get("schema") != "emotion_wave6_manifest/1":
        raise ValueError("Expected emotion_wave6_manifest/1")
    clips = [dict(c) for c in base["clips"]]
    root = Path(wave6_manifest).parent.parent
    phase1_clips = Path(phase1_clips) if phase1_clips is not None else root / "phase1_pack/clips.json"
    phase2_pack = Path(phase2_pack) if phase2_pack is not None else root / "phase2_pack"
    metadata: dict[str, Row] = {}
    if Path(phase1_clips).is_file():
        metadata.update({f"p1_{c['gid']}": c for c in w6._read(phase1_clips)["clips"]})
    key_path = Path(phase2_pack) / "key.json"
    if key_path.is_file():
        metadata.update({f"p2_{gid}": key["meta"]
                         for gid, key in w6._read(key_path)["items"].items()})
    cache: dict[str, Any] = {}
    for clip in clips:
        _enrich(clip, metadata.get(clip["gid"], {}), cache)
    # Enforce cross-phase source-cue uniqueness across all included phases (including Phase 1 vs Phase 2).
    seen_sources: dict[tuple[str, int], str] = {}
    if phase4_pack is not None:
        for clip in clips:
            src_id = _source_cue(clip)
            if src_id in seen_sources:
                raise ValueError(f"{clip['gid']}: duplicate source cue with {seen_sources[src_id]}: {src_id}")
            seen_sources[src_id] = clip["gid"]
    packs = (("phase3", phase3_pack), ("phase3b", phase3b_pack), ("phase4", phase4_pack))
    for phase, pack_arg in packs:
        if pack_arg is None:
            continue
        pack = Path(pack_arg)
        groups = w6._index(w6._read(pack / "blind_pack.json")["groups"], "id")
        keys = w6._read(pack / "key.json")["items"]
        ratings = _ratings(pack)
        if set(groups) != set(keys) or ratings.keys() - keys.keys():
            raise ValueError(f"{phase}: blind pack, key and ratings gids do not match")
        for gid, group in groups.items():
            key, rating = keys[gid], ratings.get(gid, {})
            meta = key["meta"]
            src_id = _source_cue(meta)
            if src_id in seen_sources:
                raise ValueError(
                    f"{phase}_{gid}: duplicate source cue across blind phases "
                    f"(conflicts with {seen_sources[src_id]}): {src_id}"
                )
            seen_sources[src_id] = f"{phase}_{gid}"
            claim = meta["claimed_core"]
            if claim not in CORE_EMOTIONS:
                raise ValueError(f"{phase}_{gid}: invalid claimed_core")
            verdict = rating.get("core") if rating.get("complete") else None
            if verdict is not None and verdict not in VERDICTS:
                raise ValueError(f"{phase}_{gid}: invalid verdict")
            clip = w6._clip(meta, pack, gid, BLIND_PACK_PREFIXES[phase])
            trap = bool(key.get("is_trap", False))
            clip.update(
                eval_role=f"{phase}_{'trap' if trap else 'claim'}",
                claimed_core=claim, is_trap=trap, models=key.get("models", []),
                verdict=verdict, note=rating.get("note", ""), bucket=key.get("bucket", ""),
                ru_text=(group.get("hidden_text") or {}).get("ru", ""),
            )
            _enrich(clip, meta, cache)
            clips.append(clip)
    indexed = w6._index(clips, "gid")
    if len(indexed) != len(clips) or not clips:
        raise ValueError("Manifest must contain nonempty, unique clips")
    if check_files:
        for clip in clips:
            for path in (clip["target"], clip["context"], clip["clip_video"], *clip["frames"].values()):
                if not Path(path).is_file():
                    raise FileNotFoundError(f"{clip['gid']}: missing existing media {path}")
    return {"schema": "emotion_wave8_manifest/1", "clips": clips}


def saved_decision(pred: Mapping[str, Any], clip: Mapping[str, Any]) -> Row:
    """Keep effective cores/guards and non-speech protection, without a new confidence floor."""
    raw = {**(pred.get("raw") or {}), "core": pred.get("core", "unknown")}
    decision = w6.apply_decision_rule(
        {**pred, "raw": raw}, clip, min_confidence=0, min_duration_s=0,
        filter_non_speech=True,
    )
    # Wave 6 recalculates this guard from its chosen threshold; here it is saved
    # evidence and must remain active even when the source threshold is unknown.
    if "low_confidence" in (pred.get("guard") or []) and decision["blocked_by"] is None:
        return _abstain(decision, "low_confidence")
    return decision


def _abstain(decision: Mapping[str, Any], reason: str) -> Row:
    return {**decision, "core": "neutral", "tts_mood": "neutral", "emitted": False,
            "blocked_by": reason}


def _emotional(decision: Mapping[str, Any]) -> bool:
    return decision["core"] in CORE_EMOTIONS and decision["core"] != "neutral"


def claim_metrics(clips: Sequence[Row], decisions: Mapping[str, Row]) -> Row:
    """Count claim matches and unverified substitutions, not invented multiclass accuracy."""
    confirmed = [c for c in clips if c.get("verdict") == "confirmed"]
    rejected = [c for c in clips if c.get("verdict") in ("wrong_emotion", "false_alarm")]

    def matched(c: Row) -> bool:
        return decisions[c["gid"]]["core"] == c.get("claimed_core")

    outcomes = {
        c["gid"]: {
            "claimed_core": c.get("claimed_core"), "verdict": c.get("verdict"),
            "core": decisions[c["gid"]]["core"],
            "matched_confirmed": matched(c) and c.get("verdict") == "confirmed",
            "matched_rejected": matched(c) and c.get("verdict") in ("wrong_emotion", "false_alarm"),
            "new_unverified_emotion": _emotional(decisions[c["gid"]]) and (
                not matched(c) or c.get("verdict") not in ("confirmed", "wrong_emotion", "false_alarm")
            ),
        } for c in clips
    }
    fa = [c for c in clips if c.get("verdict") == "false_alarm" or c.get("non_speech")]
    wrong = [c for c in clips if c.get("verdict") == "wrong_emotion"]
    traps = [c for c in clips if c.get("is_trap")]
    hits = sum(decisions[c["gid"]]["emitted"] and matched(c) for c in confirmed)
    emitted = sum(decisions[c["gid"]]["emitted"] for c in clips)
    rated_n = sum(c.get("verdict") is not None for c in clips)
    return {
        "n": len(clips), "rated_n": rated_n,
        "unrated_n": sum(c.get("verdict") is None for c in clips),
        "confirmed_n": len(confirmed), "rejected_n": len(rejected),
        **{field: sum(o[field] for o in outcomes.values()) for field in
           ("matched_confirmed", "matched_rejected", "new_unverified_emotion")},
        "confirmed_hits": hits,
        "tts_emitted": emitted, "confirmed_share_lower_bound": w6._ratio(hits, emitted) if rated_n > 0 else None,
        "confirmed_expressive_n": sum(w6.conservative_tts_mood(c.get("claimed_core")) != "neutral"
                                     for c in confirmed),
        "confirmed_emitted": sum(decisions[c["gid"]]["emitted"] for c in confirmed),
        "fa_and_nonspeech": w6._count_outcomes(fa, decisions),
        "wrong_claim_n": len(wrong), "wrong_claim_avoided": sum(not matched(c) for c in wrong),
        "traps": {**w6._count_outcomes(traps, decisions), "rated_n": sum(
            c.get("verdict") is not None for c in traps
        )},
        "outcomes": outcomes,
    }


def score_phases(clips: Sequence[Row], predictions: Mapping[str, Row],
                 decisions: Mapping[str, Row]) -> Row:
    """Only score covered clips; always expose the missing denominator per phase."""
    available = [c for c in clips if c["gid"] in decisions]
    legacy = [c for c in available if _phase(c) in ("phase1", "phase2")]
    scores = w6.score_decisions(legacy, predictions, decisions)
    result: Row = {"phase1": scores["phase1"]}
    for phase in _phases(clips):
        required = [c for c in clips if _phase(c) == phase]
        covered = [c for c in available if _phase(c) == phase]
        if phase != "phase1":
            result[phase] = claim_metrics(covered, decisions)
        result[phase]["coverage"] = {
            "required": len(required), "predicted": len(covered),
            "missing_gids": [c["gid"] for c in required if c["gid"] not in decisions],
        }
        if phase in BLIND_PACK_PREFIXES:
            result[phase]["slices"] = {
                "en_non_anime": claim_metrics(
                    [c for c in covered if c.get("show_type") != "anime" and c["show"] != "Death Note"],
                    decisions,
                ),
                "death_note_ja": claim_metrics([c for c in covered if c["show"] == "Death Note"], decisions),
            }
            result[phase]["per_emotion"] = {
                core: claim_metrics([c for c in covered if c.get("claimed_core") == core], decisions)
                for core in ("anger", "sad", "fear", "joy")
            }
    return result


def _probability(value: Any, name: str) -> float | None:
    if value is None:
        return None
    value = w6._finite(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in 0..1")
    return value


def anger_gate_sweep(
    clips: Sequence[Row], predictions: Mapping[str, Row], *,
    min_confidence_by_gid: Mapping[str, float] | None = None,
) -> Row:
    """Replay observed verifier scores; restore rejected anger only with saved step-1 evidence."""
    base = {c["gid"]: saved_decision(predictions[c["gid"]], c)
            for c in clips if c["gid"] in predictions}
    censored = [c["gid"] for c in clips if c["gid"] in base
                and (predictions[c["gid"]].get("raw") or {}).get("events", {}).get("anger_gate_rejected")]
    grid: Row = {}
    for threshold in ANGER_THRESHOLDS:
        decisions = dict(base)
        suppressed, restored, missing, style_rejected = [], [], [], []
        for clip in clips:
            gid = clip["gid"]
            if gid not in base:
                continue
            pred = predictions[gid]
            raw = pred.get("raw") or {}
            events = raw.get("events") or {}
            was_rejected = events.get("anger_gate_rejected") == 1
            if base[gid]["core"] != "anger" and not was_rejected:
                continue
            probability = _probability(events.get("anger_gate_p1"), "anger_gate_p1")
            step1_conf = _probability(events.get("step1_anger_conf"), "step1_anger_conf")
            if step1_conf is None and (raw.get("core") == "anger" or was_rejected):
                step1_conf = _probability((raw.get("scores") or {}).get("anger"), "step1 anger score")
            if probability is None:
                missing.append(gid)
                continue
            # The gate only ever runs on step-1 anger. A rejected neutral does not
            # reveal that original confidence unless explicit telemetry survived.
            if was_rejected:
                if step1_conf is None:
                    missing.append(gid)
                    continue
                source_min = (min_confidence_by_gid or {}).get(gid)
                if source_min is None and "low_confidence" in (pred.get("guard") or []):
                    missing.append(gid)
                    continue
                source_min = _probability(source_min, "source min_confidence")
                if step1_conf < (source_min or 0):
                    continue
                original = saved_decision({
                    **pred, "core": "anger", "confidence": step1_conf,
                    "raw": {**raw, "core": "anger"},
                    "guard": [g for g in pred.get("guard") or [] if g != "low_confidence"],
                }, clip)
            else:
                original = base[gid]
            style_block = events.get("anger_style_top") is not None and events["anger_style_top"] != 1
            if style_block:
                style_rejected.append(gid)
            if probability < threshold or style_block:
                decisions[gid] = _abstain(base[gid], "anger_gate")
                if base[gid]["core"] == "anger":
                    suppressed.append(gid)
            elif original["core"] == "anger":
                decisions[gid] = original
                if base[gid]["core"] != "anger":
                    restored.append(gid)
        grid[f"{threshold:.2f}"] = {
            "suppressed_gids": suppressed, "restored_gids": restored,
            "style_rejected_gids": style_rejected, "missing_evidence_gids": missing,
            "phases": score_phases(clips, predictions, decisions),
        }
    return {
        "basis": "Observed raw.events.anger_gate_p1; retained step1_anger_conf/raw.scores.anger. "
        "Style additionally requires anger_style_top==1 at every threshold.",
        "limitation": "No gate probability is inferred from emotion2vec or a multiclass anger score. "
        "Only explicitly gate-rejected anger with saved step-1 evidence can be restored; "
        "missing gate evidence remains unavailable. Source min_confidence and hard guards remain active; "
        "a saved low_confidence guard requires a known source threshold before reopening.",
        "saved_gated_gids": censored, "thresholds": grid,
    }


def av_sadness_recovery(clips: Sequence[Row], audio: Mapping[str, Row],
                        av: Mapping[str, Row]) -> Row:
    """Asymmetric rescue; no AV replacement of an audio emotion or hard-guarded abstention."""
    shared = [c for c in clips if c["gid"] in audio and c["gid"] in av]
    decisions = {c["gid"]: saved_decision(audio[c["gid"]], c) for c in shared}
    before = score_phases(clips, audio, decisions)
    rescued = []
    for clip in shared:
        gid = clip["gid"]
        a, v = audio[gid], av[gid]
        other = saved_decision(v, clip)
        audio_sad = ((a.get("raw") or {}).get("scores") or {}).get("sad")
        av_sad = ((v.get("raw") or {}).get("scores") or {}).get("sad")
        if (
            decisions[gid]["core"] == "neutral"
            and decisions[gid]["blocked_by"] in (None, "low_confidence")
            and not (a.get("raw") or {}).get("parse_failed")
            and audio_sad is not None and w6._finite(audio_sad, "audio sad") >= 0.20
            and other["core"] == "sad"
            and av_sad is not None and w6._finite(av_sad, "AV sad") >= 0.50
        ):
            decisions[gid] = {**other, "recovered_by": "av_sadness"}
            rescued.append(gid)
    return {
        "shared_n": len(shared), "rescued_gids": rescued,
        "rule": "audio abstains, P_audio(sad)>=.20; AV predicts sad, P_AV(sad)>=.50; no hard guards",
        "before": before, "after": score_phases(clips, audio, decisions),
    }


def lexical_comparison(clips: Sequence[Row], audio: Mapping[str, Row],
                       text: Mapping[str, Row]) -> Row:
    """Paired label agreement is diagnostic, never proof of lexical causation."""
    shared = [c for c in clips if c["gid"] in audio and c["gid"] in text]
    a = {c["gid"]: saved_decision(audio[c["gid"]], c) for c in shared}
    t = {c["gid"]: saved_decision(text[c["gid"]], c) for c in shared}

    def agreement(rows: Sequence[Row]) -> Row:
        emotional = [c for c in rows if _emotional(a[c["gid"]])]
        exact = sum(a[c["gid"]]["core"] == t[c["gid"]]["core"] for c in rows)
        agrees = sum(a[c["gid"]]["core"] == t[c["gid"]]["core"] for c in emotional)
        return {
            "shared_n": len(rows), "exact_label_agreement_n": exact,
            "exact_label_agreement_rate": w6._ratio(exact, len(rows)),
            "audio_emotional_n": len(emotional), "emotional_agreement_n": agrees,
            "emotional_agreement_rate": w6._ratio(agrees, len(emotional)),
            "outcomes": {c["gid"]: {
                "audio_core": a[c["gid"]]["core"], "text_core": t[c["gid"]]["core"],
                "verdict": c.get("verdict"), "claimed_core": c.get("claimed_core"),
                "same_core": a[c["gid"]]["core"] == t[c["gid"]]["core"],
                "same_rejected_claim": c.get("verdict") in ("wrong_emotion", "false_alarm")
                and a[c["gid"]]["core"] == t[c["gid"]]["core"] == c.get("claimed_core"),
            } for c in rows},
        }

    phases = {}
    for phase in _phases(clips):
        rows = [c for c in shared if _phase(c) == phase]
        phases[phase] = {
            "overall": agreement(rows),
            "confirmed": agreement([c for c in rows if c.get("verdict") == "confirmed"]),
            "rejected": agreement([c for c in rows if c.get("verdict") in ("wrong_emotion", "false_alarm")]),
            "death_note_ja": agreement([c for c in rows if c["show"] == "Death Note"]),
            "death_note_confirmed": agreement([
                c for c in rows if c["show"] == "Death Note" and c.get("verdict") == "confirmed"
            ]),
            "death_note_rejected": agreement([
                c for c in rows if c["show"] == "Death Note"
                and c.get("verdict") in ("wrong_emotion", "false_alarm")
            ]),
            "c20_c31": agreement([c for c in rows if c["gid"].endswith(("_c20", "_c31"))]),
        }
    return {"status": "paired" if shared else "unavailable", "shared_n": len(shared),
            "limitation": "Agreement does not establish lexical causation or validate a different claim.",
            "phases": phases}


def _provenance(run: Mapping[str, Any]) -> tuple[Any, ...]:
    settings = run.get("settings") or {}
    return (
        settings.get("prompt_sha256"),
        settings.get("apply_base_guards"),
        run.get("model_id"),
    )


def _shard_provenance(run: Mapping[str, Any]) -> tuple[Any, ...]:
    settings = run.get("settings") or {}
    return (
        *_provenance(run),
        settings.get("min_confidence"),
        settings.get("seed"),
        json.dumps(settings.get("spec_options") or {}, sort_keys=True),
    )


def _norm_path(value: Any) -> str | None:
    return str(Path(value).expanduser().resolve()) if value else None


def _verify_run_clips(run: Mapping[str, Any], clips_by_gid: Mapping[str, Row],
                      manifest_sha: str | None, selected_gids: set[str], path: Path) -> None:
    settings = run.get("settings") or {}
    run_gids = settings.get("gids")
    if isinstance(run_gids, list):
        unknown = selected_gids - set(run_gids)
        if unknown:
            raise ValueError(f"{path}: selected gids not in settings.gids ({sorted(unknown)[:3]})")
    run_sha = settings.get("clips_sha256")
    if run_sha is not None and manifest_sha is not None and run_sha == manifest_sha:
        return
    src_clips_path = settings.get("clips")
    if not src_clips_path:
        if run_sha is not None and manifest_sha is not None:
            raise ValueError(f"{path}: clips_sha256 mismatch with manifest ({run_sha} != {manifest_sha})")
        return
    if not Path(src_clips_path).is_file():
        raise ValueError(f"{path}: source clips manifest not found for identity check: {src_clips_path}")
    src_doc = w6._read(src_clips_path)
    src_by_gid = w6._index(src_doc.get("clips") or [], "gid")
    for gid in sorted(selected_gids):
        if gid not in src_by_gid:
            raise ValueError(f"{path}: reused gid {gid} missing from source manifest {src_clips_path}")
        if gid in clips_by_gid:
            a, b = src_by_gid[gid], clips_by_gid[gid]
            if (a.get("cue") != b.get("cue")
                    or _norm_path(a.get("episode")) != _norm_path(b.get("episode"))
                    or (a.get("start_s") is not None and b.get("start_s") is not None
                        and abs(float(a["start_s"]) - float(b["start_s"])) > 1e-3)
                    or (a.get("end_s") is not None and b.get("end_s") is not None
                        and abs(float(a["end_s"]) - float(b["end_s"])) > 1e-3)
                    or (a.get("target") and b.get("target")
                        and _norm_path(a.get("target")) != _norm_path(b.get("target")))
                    or (a.get("context") and b.get("context")
                        and _norm_path(a.get("context")) != _norm_path(b.get("context")))):
                raise ValueError(f"{path}: clip identity mismatch for {gid}")


def _load_runs(runs_dir: str | Path, fallback_dir: str | Path | None,
               clips_by_gid: Mapping[str, Row], *, manifest_sha: str | None = None,
               extra_runs_dirs: Sequence[str | Path] = ()) -> dict[str, Row]:
    gids = set(clips_by_gid)
    runs: dict[str, Row] = {}
    primary_dirs = (runs_dir, *extra_runs_dirs)
    # Pre-scan primary directories so fallback runs never block on or clobber gids already covered by primary.
    primary_gids: dict[str, set[str]] = {}
    for directory in primary_dirs:
        for path in sorted(Path(directory).glob("*.json")):
            if path.name.endswith(".cold_verify.json"):
                continue
            run = w6._read(path)
            if not isinstance(run, dict) or run.get("schema") != "emotion_bench_run/1":
                continue
            preds = run.get("predictions")
            if isinstance(preds, dict):
                primary_gids.setdefault(run["arm_id"], set()).update(gid for gid in preds if gid in gids)
    directories = [(fallback_dir, True), *((d, False) for d in primary_dirs)]
    for directory, fallback in directories:
        if directory is None:
            continue
        seen: set[str] = set()
        for path in sorted(Path(directory).glob("*.json")):
            if path.name.endswith(".cold_verify.json"):
                continue
            run = w6._read(path)
            if not isinstance(run, dict) or run.get("schema") != "emotion_bench_run/1":
                continue
            arm = run["arm_id"]
            if arm in seen:
                raise ValueError(f"{directory}: duplicate arm_id {arm}")
            seen.add(arm)
            predictions = run.get("predictions")
            if not isinstance(predictions, dict):
                raise ValueError(f"{path}: predictions must be keyed by gid")
            if fallback:
                covered = primary_gids.get(arm, set())
                allowed = {gid for gid in gids if gid.startswith(("p1_", "p2_")) and gid not in covered}
            else:
                allowed = gids
            selected = {gid: p for gid, p in predictions.items() if gid in allowed}
            if not selected:
                continue
            _verify_run_clips(run, clips_by_gid, manifest_sha, set(selected), path)
            previous = runs.get(arm, {})
            if previous:
                prev_primary = any(not s["fallback"] for s in previous.get("sources", []))
                if not fallback and prev_primary:
                    overlap = sorted(set(selected) & set(previous.get("predictions", {})))
                    if overlap:
                        raise ValueError(
                            f"{path}: overlapping gids for arm {arm} across --runs-dir "
                            f"({len(overlap)} gids, e.g. {overlap[:3]})"
                        )
                    if _shard_provenance(previous) != _shard_provenance(run):
                        raise ValueError(
                            f"{path}: settings mismatch when merging shards of arm {arm} "
                            f"({_shard_provenance(previous)} != {_shard_provenance(run)})"
                        )
                elif _provenance(previous) != _provenance(run):
                    raise ValueError(
                        f"{path}: provenance mismatch when merging arm {arm} "
                        f"({_provenance(previous)} != {_provenance(run)})"
                    )
            raw_min = (run.get("settings") or {}).get("min_confidence")
            source_min = _probability(raw_min, "source min_confidence") if raw_min is not None else None
            runs[arm] = {
                **run, "predictions": {**previous.get("predictions", {}), **selected},
                "min_confidence_by_gid": {
                    **previous.get("min_confidence_by_gid", {}), **dict.fromkeys(selected, source_min),
                },
                "sources": [*previous.get("sources", []), {
                    "path": str(path.resolve()), "fallback": fallback, "n_predictions": len(selected),
                    "performance": _performance(run), "min_confidence": source_min,
                }],
            }
    if not runs:
        locations = " or ".join(str(d) for d, _ in directories[1:] + directories[:1])
        raise ValueError(f"No saved benchmark predictions in {locations}")
    return runs


def _performance(run: Mapping[str, Any]) -> Row:
    determinism = run.get("determinism") or {}
    repeated = determinism.get("runs_compared", 0) >= 2 \
        and determinism.get("joint_repeats_measured") is not False
    values = {
        "mean_ms": (run.get("timing") or {}).get("mean_ms"),
        "p50_ms": (run.get("timing") or {}).get("p50_ms"),
        "peak_vram_mb": (run.get("memory") or {}).get("peak_vram_mb"),
        "exact_label_match_rate": determinism.get("exact_label_match_rate") if repeated else None,
        "max_score_delta": determinism.get("max_score_delta") if repeated else None,
    }
    return {
        **values, "status": {k: "measured" if v is not None else "unavailable" for k, v in values.items()},
        "runs_compared": determinism.get("runs_compared"),
        "timing_n_clips": (run.get("timing") or {}).get("n_clips"),
        "limitation": "Saved source-run measurements only; not measured combined or layer latency/VRAM.",
    }


def evaluate(manifest: str | Path = DEFAULT_MANIFEST,
             runs_dir: str | Path = ROOT / "wave8/runs",
             *, wave6_runs_dir: str | Path | None = ROOT / "wave6/runs",
             extra_runs_dirs: Sequence[str | Path] = ()) -> Row:
    """Evaluate saved partial or complete arms with explicit per-phase coverage."""
    document = w6._read(manifest)
    if document.get("schema") != "emotion_wave8_manifest/1":
        raise ValueError("Expected emotion_wave8_manifest/1")
    clips = document["clips"]
    clips_by_gid = w6._index(clips, "gid")
    if not clips or len(clips_by_gid) != len(clips):
        raise ValueError("Manifest must contain nonempty, unique clips")
    from research.emotion_bench_run import file_sha256

    runs = _load_runs(runs_dir, wave6_runs_dir, clips_by_gid, manifest_sha=file_sha256(manifest),
                      extra_runs_dirs=extra_runs_dirs)
    report: Row = {
        "schema": "emotion_wave8_eval/1", "policy": POLICY,
        "manifest": str(Path(manifest).resolve()), "n_clips": len(clips),
        "role_counts": dict(Counter(c["eval_role"] for c in clips)),
        "arms": {}, "av_sadness_recovery": {}, "lexical_bias": {},
    }
    if "phase4" in _phases(clips):
        traps = [c for c in clips if _phase(c) == "phase4" and c.get("is_trap")]
        report["policy"] = POLICY.replace("and optional Phase 3B remain", "and optional Phases 3B and 4 remain")
        report["phase4_trap_ratings"] = {
            "n": len(traps),
            "rated_n": sum(c.get("verdict") is not None for c in traps),
            "confirmed_n": sum(c.get("verdict") == "confirmed" for c in traps),
        }
    for arm, run in runs.items():
        predictions = run["predictions"]
        decisions = {c["gid"]: saved_decision(predictions[c["gid"]], c)
                     for c in clips if c["gid"] in predictions}
        filtered = {
            c["gid"]: _abstain(decisions[c["gid"]], "second_speaker")
            if _emotional(decisions[c["gid"]])
            and c.get("second_speaker_s") is not None and c["second_speaker_s"] >= .5
            else decisions[c["gid"]]
            for c in clips if c["gid"] in decisions
        }
        telemetry = {}
        for phase in _phases(clips):
            rows = [c for c in clips if _phase(c) == phase and c["gid"] in decisions]
            telemetry[phase] = {
                "n": len(rows), "known_n": sum(c.get("second_speaker_s") is not None for c in rows),
                "filtered_gids": [c["gid"] for c in rows if filtered[c["gid"]] != decisions[c["gid"]]],
            }
        report["arms"][arm] = {
            "sources": run["sources"], "performance": _performance(run),
            "phases": score_phases(clips, predictions, decisions),
            "anger_gate": anger_gate_sweep(
                clips, predictions, min_confidence_by_gid=run["min_confidence_by_gid"],
            ),
            "second_speaker_filter": {
                "threshold_s": .5, "telemetry": telemetry,
                "limitation": "Missing DiariZen telemetry is unavailable, not a clean single-speaker measurement.",
                "phases": score_phases(clips, predictions, filtered),
            },
        }
    if AUDIO_ARM in runs:
        audio = runs[AUDIO_ARM]["predictions"]
        for arm in AV_ARMS:
            if arm in runs:
                report["av_sadness_recovery"][arm] = av_sadness_recovery(clips, audio, runs[arm]["predictions"])
    if not report["av_sadness_recovery"]:
        report["av_sadness_recovery"] = {"status": "unavailable", "reason": "Missing paired audio/AV runs"}
    if TEXT_ARM in runs:
        for arm, run in runs.items():
            modalities = run.get("modalities", [])
            if arm != TEXT_ARM and "text" not in modalities and ("audio" in modalities or arm == AUDIO_ARM):
                report["lexical_bias"][arm] = lexical_comparison(
                    clips, run["predictions"], runs[TEXT_ARM]["predictions"],
                )
    if not report["lexical_bias"]:
        report["lexical_bias"] = {"status": "unavailable", "reason": "Missing paired text-only/audio runs"}
    return report


def render_markdown(report: Mapping[str, Any]) -> str:
    """Expose phase denominators in Markdown; JSON retains clip-level layer evidence."""
    def fmt(value: Any) -> str:
        return "Н/Д" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)

    lines = [
        "# Wave 8: проверка эмоций", "", report["policy"], "",
        f"Клипов: {report['n_clips']}; роли: {report['role_counts']}.",
        "Н/Д — отсутствующее измерение, не успешная проверка. Полные решения и срезы — в JSON.", "",
    ]
    scenarios = [(arm, data["phases"]) for arm, data in report["arms"].items()]
    for arm, data in report["arms"].items():
        scenarios.append((f"{arm}/second_speaker≥0.5s", data["second_speaker_filter"]["phases"]))
        # Only print anger-gate threshold sweeps for arms that actually recorded gate telemetry.
        gate_thresholds = data["anger_gate"]["thresholds"]
        has_gate = any(
            row.get("gated_count", 0) > 0 or row.get("restored_gids") or row.get("suppressed_gids")
            for row in gate_thresholds.values()
        )
        if has_gate:
            scenarios.extend((f"{arm}/anger≥{tau}", row["phases"])
                             for tau, row in gate_thresholds.items())
    for arm, row in report["av_sadness_recovery"].items():
        if isinstance(row, dict) and "after" in row:
            scenarios.append((f"audio+{arm}/sad rescue", row["after"]))
    lines += ["## Phase 1: gold", "",
              "| Arm / правило | Gold n | Покрытие | TTS precision | Recall | Neutral FAR | F1-5 / F1-9 |",
              "|---|---:|---|---:|---:|---:|---|"]
    for name, phases in scenarios:
        p = phases["phase1"]
        cv = p["coverage"]
        lines.append(f"| {name} | {p['n']} | {cv['predicted']}/{cv['required']} | "
                     f"{fmt(p['tts_precision'])} | {fmt(p['tts_recall'])} | {fmt(p['neutral_far'])} | "
                     f"{fmt(p['five_class']['soft_macro_f1'])} / {fmt(p['nine_class']['soft_macro_f1'])} |")
    trap_ratings = report.get("phase4_trap_ratings")
    phases_in_report = (*LEGACY_PHASES, "phase4") if trap_ratings is not None else LEGACY_PHASES
    for phase in phases_in_report[1:]:
        lines += ["", f"## {phase}: аудит утверждений (не multiclass gold)", ""]
        if phase == "phase4" and trap_ratings["confirmed_n"] >= 2:
            lines += [f"Слушатели подтвердили заявленную эмоцию в {trap_ratings['confirmed_n']} "
                      f"из {trap_ratings['rated_n']} оценённых ловушек Phase 4.", ""]
        lines += ["| Arm / срез | n (rated) | Покрытие | confirmed match/n | rejected match/n | "
                  "Новая непроверенная | TTS hits / total emitted (confirmed share lower bound) | "
                  "FA∪non-speech TTS/n | wrong avoided/n | traps TTS/n |",
                  "|---|---|---|---|---|---:|---:|---|---|---|"]
        for name, phases in scenarios:
            p = phases[phase]
            slices = {"overall": p, **p.get("slices", {}), **p.get("per_emotion", {})}
            for label, row in slices.items():
                fa, traps = row["fa_and_nonspeech"], row["traps"]
                cv = row.get("coverage")
                coverage = f"{cv['predicted']}/{cv['required']}" if cv is not None else "—"
                lines.append(
                    f"| {name}/{label} | {row['n']} ({row['rated_n']}) | "
                    f"{coverage} | {row['matched_confirmed']}/{row['confirmed_n']} | "
                    f"{row['matched_rejected']}/{row['rejected_n']} | {row['new_unverified_emotion']} | "
                    f"{row['confirmed_hits']}/{row['tts_emitted']} "
                    f"({fmt(row['confirmed_share_lower_bound'])}) | {fa['still_emitting']}/{fa['n']} | "
                    f"{row['wrong_claim_avoided']}/{row['wrong_claim_n']} | {traps['still_emitting']}/{traps['n']} |"
                )
    lines += ["", "## Ограничения слоёв", "",
              "- Anger gate: пороги .20/.30/.40/.50/.60/.70 по наблюдаемому anger_gate_p1. Style "
              "всегда требует top digit=1. Восстановление возможно только для явно отклонённой gate "
              "злости с сохранённым step-1 evidence; неизвестные gate logits не выдумываем.",
              "- AV sadness rescue: audio abstains и P_audio(sad)≥.20; AV predicts sad и P_AV(sad)≥.50. "
              "Два AV arm оцениваются отдельно; новые эмоции не получают зачёт чужой claim.",
              "- DiariZen: second_speaker_s≥.5; отсутствующие данные не считаются single-speaker.",
              "- Layer latency/VRAM и совместная повторяемость не измерялись.", "",
              "## Лексическое совпадение (не доказательство причины)", ""]
    if report["lexical_bias"].get("status") == "unavailable":
        lines.append(report["lexical_bias"]["reason"])
    else:
        lines += ["| Arm | Phase / срез | shared n | audio emotional n | same emotion n | "
                  "emotional_agreement_rate |",
                  "|---|---|---:|---:|---:|---:|"]
        for arm, data in report["lexical_bias"].items():
            for phase, slices in data["phases"].items():
                for label, row in slices.items():
                    lines.append(f"| {arm} | {phase}/{label} | {row['shared_n']} | "
                                 f"{row['audio_emotional_n']} | {row['emotional_agreement_n']} | "
                                 f"{fmt(row['emotional_agreement_rate'])} |")
    lines += ["", "## Сохранённые измерения", "",
              "| Arm / source | n | mean_ms | p50_ms | VRAM MiB | exact_label_match_rate | max_score_delta |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, data in report["arms"].items():
        for source in data["sources"]:
            p = source["performance"]
            lines.append(f"| {arm} / {source['path']} | {fmt(p['timing_n_clips'])} | "
                         + " | ".join(fmt(p[k]) for k in (
                             "mean_ms", "p50_ms", "peak_vram_mb", "exact_label_match_rate", "max_score_delta",
                         )) + " |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--build-manifest", action="store_true")
    actions.add_argument("--eval", action="store_true")
    parser.add_argument("--wave6-manifest", type=Path, default=ROOT / "wave6/clips_85.json")
    parser.add_argument("--phase1-clips", type=Path)
    parser.add_argument("--phase2-pack", type=Path)
    parser.add_argument("--phase3-pack", type=Path, default=ROOT / "phase3_pack")
    parser.add_argument("--phase3b-pack", type=Path)
    parser.add_argument("--phase4-pack", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, help="Manifest destination")
    parser.add_argument("--runs-dir", type=Path, action="append",
                        help="Saved run directory. Repeat to add runs (default: wave8/runs).")
    parser.add_argument("--wave6-runs-dir", type=Path, default=ROOT / "wave6/runs")
    parser.add_argument("--no-wave6-runs", action="store_true")
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--check-files", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    try:
        if args.build_manifest:
            document = build_manifest(
                args.wave6_manifest, args.phase3_pack, phase3b_pack=args.phase3b_pack, phase4_pack=args.phase4_pack,
                phase1_clips=args.phase1_clips, phase2_pack=args.phase2_pack, check_files=args.check_files,
            )
            out = args.out or ROOT / f"wave8/clips_{len(document['clips'])}.json"
            protected = [p for p in (args.wave6_manifest, args.phase1_clips, args.phase2_pack,
                                     args.phase3_pack, args.phase3b_pack, args.phase4_pack) if p is not None]
            check_output_path(out, [], protected_inputs=protected)
            w6._write_json(out, document)
            print(f"{out}: {len(document['clips'])} clips")
        else:
            if args.phase4_pack is not None and args.manifest is None:
                raise ValueError("--eval with --phase4-pack requires an explicit --manifest path")
            default_size = 130 + (37 if args.phase3b_pack else 0)
            manifest = args.manifest or DEFAULT_MANIFEST.with_name(f"clips_{default_size}.json")
            default_stem = (ROOT / "wave8/wave8_report"
                            if args.phase4_pack is None and manifest.name in ("clips_130.json", "clips_167.json")
                            else manifest.with_name(f"{manifest.stem}_report"))
            out_json = args.out_json or default_stem.with_suffix(".json")
            out_md = args.out_md or default_stem.with_suffix(".md")
            if out_json.expanduser().resolve() == out_md.expanduser().resolve():
                raise ValueError("--out-json and --out-md must be different paths")
            runs_dirs = args.runs_dir or [ROOT / "wave8/runs"]
            wave6_dir = None if args.no_wave6_runs else args.wave6_runs_dir
            run_files = [
                p for d in (*runs_dirs, *([wave6_dir] if wave6_dir is not None else []))
                if Path(d).is_dir() for p in Path(d).glob("*.json")
            ]
            protected = [p for p in (manifest, args.wave6_manifest, args.phase3_pack, args.phase3b_pack,
                                     args.phase4_pack, *run_files)
                         if p is not None]
            check_output_path(out_json, [], protected_inputs=protected)
            check_output_path(out_md, [], protected_inputs=protected)
            runs_dir, *extra_runs_dirs = runs_dirs
            report = evaluate(manifest, runs_dir, extra_runs_dirs=extra_runs_dirs,
                              wave6_runs_dir=wave6_dir)
            w6._write_json(out_json, report)
            write_text_atomic(out_md, render_markdown(report))
            print(f"{out_json}\n{out_md}")
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
