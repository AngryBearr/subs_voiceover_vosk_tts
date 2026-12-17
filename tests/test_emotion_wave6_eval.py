"""Offline Wave 6 pack, decision-policy and CLI regression tests."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from research.emotion_bench_run import load_clips
from research.emotion_wave6_eval import (
    CORE_EMOTIONS,
    THRESHOLDS,
    apply_decision_rule,
    build_manifest,
    conservative_tts_mood,
    evaluate,
    main,
    score_decisions,
)

Row = dict[str, Any]


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def prediction(core: str, confidence: float = 0.9, **extra: Any) -> Row:
    return {"core": core, "confidence": confidence, "guard": [], "raw": {"core": core}, **extra}


def decide(core: str = "anger", *, clip: Row | None = None, pred: Row | None = None, **kwargs: Any) -> Row:
    return apply_decision_rule(
        pred or prediction(core), clip or {"duration_s": 1.5},
        **{"min_confidence": 0.5, "min_duration_s": 1.5, "filter_non_speech": True, **kwargs},
    )


@pytest.fixture
def packs(tmp_path: Path) -> Row:
    """Use the real object/array joins, episode-length bug and shuffled trap IDs."""
    p1, p2 = tmp_path / "phase1", tmp_path / "phase2"
    cores = (
        ["neutral"] * 8 + ["sad"] * 3 + ["anger"] * 3 + ["fear"] * 3 + ["joy"] * 3
        + ["surprise"] * 8 + ["amusement"] * 4 + ["weary"] * 6 + ["disgust"]
    )
    clips, gold = [], []
    for n in range(1, 41):
        gid = f"c{n:02d}"
        core = "joy" if n == 14 else cores.pop(0)
        meta = {
            "gid": gid, "cue": n, "show": "Шоу", "episode": "one.mkv",
            "start_s": n * 3.0, "end_s": n * 3.0 + (1 if n == 11 else 2),
            "duration_s": 5000, "text": "Thank you." if n == 14 else "Hello.",
            "previous_text": "Before", "next_text": "After", "baseline": {"z_rms": 0.1},
            "base_guards": ["overlap", "noise"], "bucket": "test", "split": "eval",
        }
        clips.append(meta)
        gold.append({
            "group": gid, "core": core, "alt": "joy" if n == 1 else None,
            "intensity": None if core == "neutral" else 1, "delivery": ["firm"],
            "complete": n != 14, "unclear": n == 14, "meta": meta,
        })
    traps = {12, 16, 23, 26, 35}
    confirmed = {4, 6, 7, 10, 27, 31, 32, 34, 37, 45}
    false_alarms = {2, 18, 30, 33}
    blind, keys, results, detects = [], {}, [], []
    for n in range(1, 46):
        gid = f"c{n:02d}"
        claim = {1: "surprise", 3: "surprise", 8: "disgust", 33: "joy", 40: "fear"}.get(n, "anger")
        verdict = (
            "confirmed" if n in confirmed else "false_alarm" if n in false_alarms or n in {16, 26}
            else "unclear" if n in {9, 15} else "wrong_emotion"
        )
        meta = {
            "cue": n, "show": "Шоу", "episode": "two.mkv", "start_s": n * 3.0,
            "end_s": n * 3.0 + (1 if n == 23 else 2), "duration_s": 9000,
            "text": "[MEOWS]" if n == 15 else "Is that allowed?",
            "claimed_core": claim, "baseline": {}, "base_guards": [],
        }
        blind.append({"id": gid, "hidden_text": {"orig": meta["text"]},
                      "audio": f"media/{gid}/clip_context.wav"})
        keys[gid] = {"meta": meta, "is_trap": n in traps, "models": ["old_model"], "bucket": "audit"}
        results.append({"group": gid, "core": verdict, "note": "Скорее грусть — не gold",
                        "complete": True, "is_trap": n in traps})
        detects.append({**meta, "previous_text": "Detected previous"} if n == 1 else meta)
    write_json(p1 / "clips.json", {"schema": "emotion_clips/1", "clips": clips})
    write_json(p1 / "gold.json", {"items": gold})
    write_json(p2 / "blind_pack.json", {"groups": blind})
    write_json(p2 / "key.json", {"items": keys})
    write_json(p2 / "results_decoded.json", {"groups": results})
    detection_path = tmp_path / "detect.json"
    write_json(detection_path, {"cues": detects})
    for pack, ids in ((p1, [c["gid"] for c in clips]), (p2, list(keys))):
        for gid in ids:
            folder = pack / "media" / gid
            folder.mkdir(parents=True)
            for name in ("clip_target.wav", "clip_context.wav", "frame_start.jpg", "frame_mid.jpg", "frame_end.jpg"):
                (folder / name).touch()
    return {"phase1_clips": p1 / "clips.json", "phase1_gold": p1 / "gold.json",
            "phase2_pack": p2, "phase2_detect": detection_path}


def test_manifest_real_schema_roles_paths_and_bench_compatibility(packs: Row, tmp_path: Path) -> None:
    manifest = build_manifest(**packs)
    assert manifest["schema"] == "emotion_wave6_manifest/1"
    assert Counter(c["eval_role"] for c in manifest["clips"]) == {
        "phase1_gold": 39, "phase1_nonspeech": 1, "phase2_claim": 40, "phase2_trap": 5,
    }
    assert all("eval_role" in clip and "role" not in clip for clip in manifest["clips"])
    path = tmp_path / "manifest.json"
    write_json(path, manifest)
    clips = {c["gid"]: c for c in load_clips(path)}
    assert len(clips) == 85
    assert clips["p1_c14"]["non_speech"]
    assert not clips["p2_c14"]["non_speech"]
    assert clips["p2_c15"]["non_speech"]
    assert clips["p1_c01"]["duration_s"] == 2  # Never use source's episode duration.
    assert clips["p2_c01"]["previous_text"] == "Detected previous"
    assert clips["p2_c02"]["previous_text"] == clips["p2_c02"]["next_text"] == ""
    assert clips["p1_c01"]["gold_delivery"] == ["firm"]
    assert clips["p2_c01"]["models"] == ["old_model"]
    for clip in clips.values():
        assert type(clip["cue"]) is int
        assert clip["duration_s"] == clip["end_s"] - clip["start_s"]
        for media in (clip["target"], clip["context"], *clip["frames"].values()):
            assert Path(media).is_absolute() and Path(media).is_file()
    missing = Path(clips["p2_c45"]["frames"]["end"])
    missing.unlink()
    with pytest.raises(FileNotFoundError, match="p2_c45.*frame_end.jpg"):
        build_manifest(**packs)
    assert len(build_manifest(**packs, check_files=False)["clips"]) == 85


def test_source_nonspeech_flags_and_pack_validation(packs: Row) -> None:
    path = packs["phase2_detect"]
    data = json.loads(path.read_text())
    data["cues"][13]["non_speech"] = True
    write_json(path, data)
    assert next(c for c in build_manifest(**packs)["clips"] if c["gid"] == "p2_c14")["non_speech"]
    path = packs["phase1_gold"]
    data = json.loads(path.read_text())
    data["items"][0]["complete"] = False
    write_json(path, data)
    with pytest.raises(ValueError, match="p1_c01.*gold"):
        build_manifest(**packs)


@pytest.mark.parametrize("core,mood", [
    ("sad", "sad"), ("anger", "angry"), ("fear", "fearful"), ("joy", "happy"),
    ("neutral", "neutral"), ("surprise", "neutral"), ("disgust", "neutral"),
    ("amusement", "neutral"), ("weary", "neutral"), ("unknown", "neutral"), ("alien", "neutral"),
])
def test_conservative_mapping(core: str, mood: str) -> None:
    assert conservative_tts_mood(core) == mood
    if core in CORE_EMOTIONS:
        result = decide(core)
        assert result == {"core": core, "tts_mood": mood, "emitted": mood != "neutral", "blocked_by": None}


@pytest.mark.parametrize("change,expected", [
    ({"clip": {"duration_s": 1.5, "non_speech": True}}, "non_speech"),
    ({"clip": {"duration_s": 1.4999}}, "short_cue"),
    ({"pred": prediction("anger", 0.4999)}, "low_confidence"),
    ({"pred": prediction("anger", guard=["music"])}, "guard"),
    ({"pred": prediction("anger", guard=["noise"])}, "guard"),
    ({"pred": prediction("anger", guard=["caption"])}, "guard"),
])
def test_filters_and_active_guards(change: Row, expected: str) -> None:
    assert decide(**change) == {"core": "neutral", "tts_mood": "neutral", "emitted": False, "blocked_by": expected}


def test_threshold_boundaries_diagnostic_guards_raw_replay_and_parse_failure() -> None:
    assert decide(pred=prediction("anger", 0.5))["emitted"]
    pred = prediction("neutral", 0.6, guard=["low_confidence"])
    pred["raw"] = {"core": "anger", "base_guards": ["overlap", "noise", "too_short"]}
    assert decide(pred=pred)["core"] == "anger"
    assert decide(pred=prediction("anger", guard=["diagnostic_only"]))["emitted"]
    assert decide(clip={"duration_s": 2, "base_guards": ["noise"]})["emitted"]
    assert decide(clip={"duration_s": 0.1, "non_speech": True}, min_duration_s=0,
                  min_confidence=0, filter_non_speech=False)["emitted"]
    failed = decide(pred=prediction("neutral", raw={"core": "unknown", "parse_failed": True}))
    assert failed["core"] == "unknown" and failed["blocked_by"] == "guard"
    assert decide(pred=prediction("anger", raw={"core": "anger", "nonspeech": True}))["blocked_by"] == "non_speech"
    assert decide(pred=prediction("anger", raw={"core": "anger", "events": {"music": 0.7, "speech": 0.149}}))[
        "blocked_by"] == "non_speech"
    assert decide(pred=prediction("anger", raw={"core": "anger", "events": {"music": 0.7, "speech": 0.15}}))["emitted"]


@pytest.mark.parametrize("core,veto,mode,emitted", [
    ("anger", "anger", "same_mood", True), ("anger", "sad", "same_mood", False),
    ("anger", "amusement", "same_mood", False), ("anger", "neutral", "any_emotion", False),
    ("anger", "unknown", "any_emotion", False), ("anger", "surprise", "any_emotion", True),
    ("anger", "disgust", "any_emotion", True), ("anger", "sad", "any_emotion", True),
    ("anger", "joy", "no_polarity_conflict", False), ("joy", "fear", "no_polarity_conflict", False),
    ("sad", "neutral", "no_polarity_conflict", False), ("fear", "anger", "no_polarity_conflict", True),
    ("joy", "surprise", "no_polarity_conflict", True), ("joy", "unknown", "no_polarity_conflict", True),
    ("anger", "neutral", "none", True),
])
def test_veto_modes(core: str, veto: str, mode: str, emitted: bool) -> None:
    result = decide(core, veto_pred=prediction(veto, 0.8), veto_mode=mode)
    assert result["emitted"] == emitted
    assert result["blocked_by"] == (None if emitted else "veto")


def test_veto_confidence_boundary_and_nonexpressive_semantics() -> None:
    assert decide("joy", veto_pred=prediction("sad", 0.79999), veto_mode="no_polarity_conflict")["emitted"]
    assert not decide("joy", veto_pred=prediction("sad", 0.8), veto_mode="no_polarity_conflict")["emitted"]
    for mode in ("same_mood", "any_emotion", "no_polarity_conflict"):
        result = decide("surprise", veto_pred=prediction("neutral"), veto_mode=mode)
        assert result["core"] == "surprise" and result["blocked_by"] is None
    assert not decide(veto_pred=prediction("anger", guard=["music"]), veto_mode="same_mood")["emitted"]
    with pytest.raises(ValueError, match="required"):
        decide(veto_mode="same_mood")
    with pytest.raises(ValueError, match="Unknown veto"):
        decide(veto_mode="typo")
    with pytest.raises(ValueError, match="confidence"):
        decide(pred=prediction("anger", float("nan")))


@pytest.mark.parametrize("negative", ["anger", "sad", "fear"])
def test_polarity_conflicts_in_both_directions_at_exact_threshold(negative: str) -> None:
    for core, veto in (("joy", negative), (negative, "joy")):
        assert decide(core, veto_pred=prediction(veto, 0.8), veto_mode="no_polarity_conflict")[
            "blocked_by"] == "veto"
        assert decide(core, veto_pred=prediction(veto, 0.7999), veto_mode="no_polarity_conflict")["emitted"]


def make_runs(tmp_path: Path, clips: list[Row]) -> Path:
    runs_dir = tmp_path / "runs"
    predictions = {
        c["gid"]: prediction(c["gold_core"] if c["eval_role"] == "phase1_gold" else "neutral")
        for c in clips
    }
    overrides = {
        "p1_c01": "joy", "p1_c02": "anger", "p1_c03": "unknown",
        "p1_c09": "neutral", "p1_c14": "anger",
        "p2_c02": "anger", "p2_c03": "surprise", "p2_c04": "anger",
        "p2_c06": "sad", "p2_c08": "disgust", "p2_c12": "anger",
        "p2_c15": "anger", "p2_c16": "joy", "p2_c23": "fear",
        "p2_c26": "amusement", "p2_c33": "joy", "p2_c40": "anger",
    }
    predictions.update({gid: prediction(core) for gid, core in overrides.items()})
    predictions["p1_c10"]["confidence"] = predictions["p2_c16"]["confidence"] = 0.49
    run = {
        "schema": "emotion_bench_run/1", "arm_id": "primary", "predictions": predictions,
        "timing": {"mean_ms": 100, "p50_ms": 90, "extrapolated_1200_s": 120},
        "memory": {"peak_vram_mb": 300}, "determinism": {"exact_label_match_rate": 1.0},
    }
    write_json(runs_dir / "primary.json", run)
    write_json(runs_dir / "primary.cold_verify.json", run)  # Would cause duplicate-arm failure if loaded.
    write_json(runs_dir / "irrelevant.json", {"schema": "other"})
    acoustic = {**run, "arm_id": "acoustic",
                "predictions": {c["gid"]: prediction("anger") for c in clips},
                "timing": {"mean_ms": 10, "p50_ms": 9, "extrapolated_1200_s": 12}}
    write_json(runs_dir / "acoustic.json", acoustic)
    return runs_dir


def independent_soft_f1(clips: list[Row], decisions: Row, moods: bool) -> float:
    """Reference a confusion matrix, independently of the evaluator's tp/fp/fn loops."""
    classes = ["neutral", "sad", "angry", "fearful", "happy"] if moods else list(CORE_EMOTIONS)
    matrix: Counter[tuple[str, str]] = Counter()
    for clip in clips:
        if clip["eval_role"] != "phase1_gold":
            continue
        gold, alt, pred = clip["gold_core"], clip["gold_alt"], decisions[clip["gid"]]["core"]
        if moods:
            gold = conservative_tts_mood(gold)
            alt = conservative_tts_mood(alt) if alt else None
            pred = conservative_tts_mood(pred) if pred in CORE_EMOTIONS else "unknown"
        matrix[(alt if pred == alt else gold, pred)] += 1
    scores = []
    for label in classes:
        denominator = sum(n for (g, _), n in matrix.items() if g == label)
        denominator += sum(n for (_, p), n in matrix.items() if p == label)
        scores.append(2 * matrix[label, label] / denominator if denominator else 0)
    return sum(scores) / len(scores)


def test_cli_end_to_end_exact_metrics_diagnostics_and_projections(packs: Row, tmp_path: Path) -> None:
    manifest = tmp_path / "clips.json"
    args = ["build-manifest"]
    for key, value in packs.items():
        args += ["--" + key.replace("_", "-"), str(value)]
    assert main(args + ["--out", str(manifest)]) == 0
    clips = load_clips(manifest)
    runs = make_runs(tmp_path, clips)
    md, js = tmp_path / "result.md", tmp_path / "result.json"
    assert main(["evaluate", "--manifest", str(manifest), "--runs-dir", str(runs),
                 "--veto-arms", "acoustic", "primary", "--out-md", str(md), "--out-json", str(js)]) == 0
    report = json.loads(js.read_text(encoding="utf-8"))
    assert report["n_clips"] == 85
    assert set(report["arms"]) == {"primary", "acoustic"}
    arm = report["arms"]["primary"]
    raw, filtered = arm["raw"], arm["filtered"]
    p = raw["phase1"]
    assert {"tts_right", "tts_harmful", "tts_precision", "tts_recall", "nonspeech_c14_clean"} <= p.keys()
    assert not {"right", "harmful", "precision", "recall"} & p.keys()
    assert (p["n"], p["tts_emitted"], p["tts_right"], p["tts_harmful"]) == (39, 13, 12, 1)
    assert p["tts_precision"] == pytest.approx(12 / 13)
    assert (p["recall_hits"], p["recall_n"], p["tts_recall"]) == (11, 12, 11 / 12)
    assert (p["neutral_n"], p["neutral_false_alarms"], p["neutral_far"]) == (8, 2, 0.25)
    assert p["nonspeech_c14_clean"] is False
    assert p["nonspeech_c14_details"] == {"n": 1, "clean": 0, "still_emitting": 1}
    p = filtered["phase1"]
    assert (p["tts_emitted"], p["tts_right"], p["tts_harmful"]) == (11, 10, 1)
    assert p["tts_precision"] == pytest.approx(10 / 11)
    assert p["tts_recall"] == 9 / 12  # Alternate right on primary neutral must not inflate recall.
    assert p["nonspeech_c14_clean"] is True
    assert p["nonspeech_c14_details"] == {"n": 1, "clean": 1, "still_emitting": 0}
    for scenario in (raw, filtered):
        for key, moods in (("nine_class", False), ("five_class", True)):
            assert scenario["phase1"][key]["soft_macro_f1"] == pytest.approx(
                independent_soft_f1(clips, scenario["decisions"], moods))
        phase2 = scenario["phase2"]
        assert phase2["n_claims"] == 40
        assert (phase2["confirmed_hits"], phase2["confirmed_emitted"], phase2["confirmed_n"]) == (1, 2, 10)
        assert phase2["confirmed_precision"] == 0.5
        assert phase2["confirmed_expressive_n"] == 10
        assert phase2["confirmed_nonexpressive_gids"] == []
        assert (phase2["wrong_claim_n"], phase2["wrong_claim_avoided"]) == (24, 22)
        assert set(phase2["reaction_shot_check"]) == {"p2_c03", "p2_c08", "p2_c40", "p2_c33"}
        assert phase2["reaction_shot_missing"] == []
        assert phase2["reaction_shot_check"]["p2_c03"]["decision"]["core"] == "surprise"
        assert phase2["reaction_shot_check"]["p2_c08"]["decision"]["core"] == "disgust"
        assert phase2["reaction_shot_check"]["p2_c03"]["claim_repeated"] is True
        assert phase2["reaction_shot_check"]["p2_c03"]["tts_emitted"] is False
        assert phase2["reaction_shot_check"]["p2_c40"]["claim_repeated"] is False
        assert phase2["reaction_shot_check"]["p2_c40"]["tts_emitted"] is True
        assert phase2["traps_clean"]["outcomes"]["p2_c12"]["status"] == "still_emitting"
        assert len(phase2["traps_clean"]["outcomes"]) == 5
    assert raw["phase2"]["fa_and_nonspeech_clean"] == {"n": 5, "still_emitting": 3, "clean": 2}
    assert filtered["phase2"]["fa_and_nonspeech_clean"] == {"n": 5, "still_emitting": 2, "clean": 3}
    assert raw["phase2"]["traps_clean"]["still_emitting"] == 3
    assert filtered["phase2"]["traps_clean"]["still_emitting"] == 1
    assert raw["anger_emissions"] == {"n": 85, "count": 10}
    assert filtered["anger_emissions"] == {"n": 85, "count": 8}
    assert set(arm["sweep"]) == {f"{t:.2f}" for t in THRESHOLDS}
    assert arm["performance"] == {"mean_ms": 100, "p50_ms": 90, "extrapolated_1200_s": 120,
                                   "peak_vram_mb": 300, "exact_label_match_rate": 1.0}
    assert arm["hybrid_projection"]["stage2_only_1200_s"] == pytest.approx(34.8)
    assert arm["hybrid_projection"]["total_1200_s"] is None
    assert len(report["hybrids"]) == 2
    for hybrid in report["hybrids"]:
        assert hybrid["primary_arm"] != hybrid["veto_arm"]
        assert set(hybrid["modes"]) == {"same_mood", "any_emotion", "no_polarity_conflict"}
        assert all(len(grid) == 5 for grid in hybrid["modes"].values())
    hybrid = next(h for h in report["hybrids"] if h["primary_arm"] == "primary")
    assert hybrid["projection"]["total_1200_s"] == pytest.approx(46.8)
    markdown = md.read_text(encoding="utf-8")
    assert "Phase 3" in markdown and "невиденных" in markdown
    assert "3/5" in markdown and "p2_c03" in markdown and "p2_c12" in markdown
    assert "c03/c08/c40 — кадры реакции" in markdown
    assert "c33 — ведущий новостей, проверка лексического смещения" in markdown
    assert "| Claim повторена raw → filtered | TTS raw → filtered |" in markdown
    assert "| primary | p2_c03 / кадр реакции | wrong_emotion / surprise | surprise | surprise → surprise " in markdown
    assert "| primary | p2_c33 / ведущий новостей: лексическое смещение | false_alarm / joy |" in markdown
    trap_row = next(line for line in markdown.splitlines() if line.startswith("| primary | p2_c16 / ловушка"))
    assert "| да → нет | ещё TTS → чисто | — → low_confidence |" in trap_row
    assert "primary+acoustic/same_mood/τ=0.50" in markdown
    assert "/τ=0.45" not in markdown and "/τ=0.65" not in markdown
    assert "Полный sweep τ=0.45/0.50/0.55/0.60/0.65" in markdown
    assert "Шоу" in manifest.read_text(encoding="utf-8")  # UTF-8, not escaped JSON.


def test_nullable_c14_boolean_when_small_pack_has_no_c14() -> None:
    phase1 = score_decisions([], {}, {})["phase1"]
    assert phase1["nonspeech_c14_clean"] is None
    assert phase1["nonspeech_c14_details"] == {"n": 0, "still_emitting": 0, "clean": 0}


def test_confirmed_nonexpressive_claims_never_get_neutral_emission_credit() -> None:
    clips = [
        {"gid": f"p2_c{n:02d}", "eval_role": "phase2_claim", "verdict": "confirmed",
         "claimed_core": core, "non_speech": False}
        for n, core in enumerate(("surprise", "disgust", "anger"), 1)
    ]
    predictions = {c["gid"]: prediction(c["claimed_core"]) for c in clips}
    decisions = {gid: decide(pred=pred) for gid, pred in predictions.items()}
    phase2 = score_decisions(clips, predictions, decisions)["phase2"]
    assert phase2["confirmed_n"] == 3 and phase2["confirmed_expressive_n"] == 1
    assert phase2["confirmed_nonexpressive_gids"] == ["p2_c01", "p2_c02"]
    assert (phase2["confirmed_hits"], phase2["confirmed_emitted"]) == (1, 1)
    predictions["p2_c01"] = prediction("joy")  # Wrong expressive TTS on an unmapped confirmed claim.
    decisions["p2_c01"] = decide("joy")
    phase2 = score_decisions(clips, predictions, decisions)["phase2"]
    assert (phase2["confirmed_hits"], phase2["confirmed_emitted"]) == (1, 2)
    assert phase2["confirmed_precision"] == 0.5


def test_missing_primary_or_explicit_veto_is_actionable(packs: Row, tmp_path: Path) -> None:
    manifest = tmp_path / "clips.json"
    data = build_manifest(**packs)
    write_json(manifest, data)
    runs = make_runs(tmp_path, data["clips"])
    with pytest.raises(ValueError, match="Requested veto arms absent: absent"):
        evaluate(manifest, runs, veto_arms=["absent"])
    path = runs / "primary.json"
    run = json.loads(path.read_text())
    del run["predictions"]["p2_c15"]
    write_json(path, run)
    with pytest.raises(ValueError, match="incomplete arm primary.*p2_c15.*--clips"):
        evaluate(manifest, runs)


def test_module_cli_help_works_without_model_imports() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "research.emotion_wave6_eval", "build-manifest", "--help"],
        check=True, capture_output=True, text=True,
    )
    assert "--no-check-files" in completed.stdout


def test_no_polarity_conflict_ignores_guarded_abstention() -> None:
    clip = {"duration_s": 2.0, "non_speech": False}
    primary = {"core": "anger", "confidence": 0.80, "guard": [], "raw": {"core": "anger"}}
    guarded_veto = {"core": "neutral", "confidence": 0.95, "guard": ["noise"], "raw": {"core": "anger"}}
    out = apply_decision_rule(primary, clip, min_confidence=0.50, min_duration_s=1.5, filter_non_speech=True,
                              veto_pred=guarded_veto, veto_mode="no_polarity_conflict")
    assert out["emitted"] is True and out["tts_mood"] == "angry" and out["blocked_by"] is None
    genuine_neutral = {"core": "neutral", "confidence": 0.95, "guard": [], "raw": {"core": "neutral"}}
    blocked = apply_decision_rule(primary, clip, min_confidence=0.50, min_duration_s=1.5, filter_non_speech=True,
                                  veto_pred=genuine_neutral, veto_mode="no_polarity_conflict")
    assert blocked["emitted"] is False and blocked["blocked_by"] == "veto"
