"""CPU-only regressions for existing media, separated roles and honest offline layers."""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from research import emotion_wave8_eval as w8
from research.emotion_bench_run import load_clips

Row = dict[str, Any]


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def prediction(core: str, confidence: float = .9, *, scores: Row | None = None,
               events: Row | None = None, **extra: Any) -> Row:
    return {
        "core": core, "confidence": confidence, "guard": [],
        "raw": {"core": core, "scores": scores or {}, "events": events or {}}, **extra,
    }


def clip(gid: str, claim: str = "sad", verdict: str | None = "confirmed", **extra: Any) -> Row:
    prefix = gid.split("_", 1)[0]
    return {
        "gid": gid, "eval_role": f"phase{prefix[1:]}_claim", "duration_s": 2,
        "show": "Survivor", "show_type": "live_action", "non_speech": False,
        "claimed_core": claim, "verdict": verdict, "is_trap": False,
        **extra,
    }


def make_pack(root: Path, episode: Path, name: str, count: int, rated: bool) -> Path:
    pack = root / name
    keys, groups, ratings = {}, [], []
    for number in range(1, count + 1):
        gid = f"c{number:02d}"
        meta = {
            "cue": number, "show": "Death Note" if number % 3 == 0 else "Survivor",
            "show_type": "anime" if number % 3 == 0 else "live_action",
            "episode": f"{name}.mkv", "episode_dir": str(episode), "duration_s": 5000,
            "start_s": 1., "end_s": 3., "text": "No!", "ru_text": "Нет!",
            "claimed_core": "sad", "acoustics": {"snr_db": 20},
            "stage1": prediction("anger", scores={"anger": .3}),
        }
        keys[gid] = {"meta": meta, "is_trap": number <= 5, "models": ["old_arm"]}
        groups.append({"id": gid, "hidden_text": {"ru": "Нет!"}})
        ratings.append({"group": gid, "complete": True, "core": "confirmed", "note": "Не gold"})
        for file in ("clip_target.wav", "clip_context.wav", "clip.mp4",
                     "frame_start.jpg", "frame_mid.jpg", "frame_end.jpg"):
            path = pack / "media" / gid / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    write_json(pack / "key.json", {"items": keys})
    write_json(pack / "blind_pack.json", {"groups": groups})
    if rated:
        write_json(pack / "results_decoded.json", {"groups": ratings})
    return pack

@pytest.fixture
def packs(tmp_path: Path) -> Row:
    root = tmp_path / "experiment"
    base = []
    original = []
    p2_keys: Row = {}
    episode = tmp_path / "episode"
    write_json(episode / "diarization.diarizen-v2.json", {"turns": [
        {"start": 0, "end": 10, "speaker": "A"},
        {"start": 1.5, "end": 2.5, "speaker": "B"},
    ]})
    for phase, n in (("p1", 40), ("p2", 45)):
        for number in range(1, n + 1):
            gid = f"c{number:02d}"
            media = root / f"phase{phase[1:]}_pack/media" / gid
            for name in ("clip_target.wav", "clip_context.wav", "clip.mp4",
                         "frame_start.jpg", "frame_mid.jpg", "frame_end.jpg"):
                media.mkdir(parents=True, exist_ok=True)
                (media / name).touch()
            row = {
                **clip(f"{phase}_{gid}", "anger", "wrong_emotion"),
                "cue": number, "episode": f"{phase}.mkv", "start_s": 1, "end_s": 3,
                "duration_s": 9999, "text": ["Hello"], "target": str(media / "clip_target.wav"),
                "context": str(media / "clip_context.wav"), "clip_video": str(media / "clip.mp4"),
                "frames": {k: str(media / f"frame_{k}.jpg") for k in ("start", "mid", "end")},
            }
            if phase == "p1":
                row.update(eval_role="phase1_nonspeech" if number == 14 else "phase1_gold",
                           non_speech=number == 14, gold_core="anger", gold_alt=None)
                original.append({
                    "gid": gid, "source_dir": str(episode), "text_ru": ["Привет"],
                    "acoustics": {"snr_db": 15}, "baseline": {"z_rms": .3},
                })
            else:
                row.update(eval_role="phase2_trap" if number <= 5 else "phase2_claim",
                           is_trap=number <= 5)
                p2_keys[gid] = {"meta": {"episode_dir": str(episode), "ru_text": "Аудит"}}
            base.append(row)
    wave6 = root / "wave6/clips_85.json"
    write_json(wave6, {"schema": "emotion_wave6_manifest/1", "clips": base})
    write_json(root / "phase1_pack/clips.json", {"clips": original})
    write_json(root / "phase2_pack/key.json", {"items": p2_keys})

    p3 = make_pack(root, episode, "phase3_pack", 45, True)
    p3b = make_pack(root, episode, "phase3b_tail_pack", 37, False)
    return {"wave6_manifest": wave6, "phase3_pack": p3, "phase3b_pack": p3b}


def test_manifest_all_roles_exact_media_source_joins_and_bench_compatible(packs: Row, tmp_path: Path) -> None:
    manifest = w8.build_manifest(**packs)
    assert manifest["schema"] == "emotion_wave8_manifest/1"
    clips = {c["gid"]: c for c in manifest["clips"]}
    assert len(clips) == 167
    assert Counter(c["eval_role"] for c in clips.values()) == {
        "phase1_gold": 39, "phase1_nonspeech": 1, "phase2_claim": 40, "phase2_trap": 5,
        "phase3_claim": 40, "phase3_trap": 5, "phase3b_claim": 32, "phase3b_trap": 5,
    }
    assert clips["p1_c01"]["ru_text"] == "Привет"
    assert clips["p1_c01"]["acoustics"] == {"snr_db": 15}
    assert clips["p2_c01"]["ru_text"] == "Аудит"
    assert clips["p3_c01"]["verdict"] == "confirmed"
    assert clips["p3b_c01"]["verdict"] is None
    for c in clips.values():
        assert c["duration_s"] == c["end_s"] - c["start_s"] == 2
        assert c["second_speaker_s"] == 1.
        assert c["speaker_count"] == 2
        assert c["frames"]["start"].endswith("frame_start.jpg")
        assert {"show_type", "non_speech", "text", "ru_text", "baseline", "acoustics",
                "claimed_core", "models", "verdict", "note", "is_trap"} <= c.keys()
    path = tmp_path / "clips.json"
    write_json(path, manifest)
    assert len(load_clips(path)) == 167
    without = w8.build_manifest(**{k: v for k, v in packs.items() if k != "phase3b_pack"})
    assert len(without["clips"]) == 130
    Path(clips["p3_c01"]["frames"]["mid"]).unlink()
    with pytest.raises(FileNotFoundError, match="p3_c01.*frame_mid.jpg"):
        w8.build_manifest(**packs)


def test_optional_sources_absent_and_current_ratings_override_decoded(packs: Row) -> None:
    root = packs["wave6_manifest"].parent.parent
    (root / "phase1_pack/clips.json").unlink()
    (root / "phase2_pack/key.json").unlink()
    write_json(packs["phase3_pack"] / "ratings.json", {"groups": {
        "c01": {"core": "wrong_emotion", "note": "Actually tense"},
    }})
    write_json(packs["phase3b_pack"] / "ratings.json", {"groups": {
        "c01": {"core": "false_alarm", "note": "No emotion"},
        "c02": {"core": "confirmed"},
    }})
    clips = {c["gid"]: c for c in w8.build_manifest(**packs)["clips"]}
    assert clips["p1_c01"]["second_speaker_s"] is None
    assert clips["p2_c01"]["second_speaker_status"] == "unavailable"
    assert clips["p3_c01"]["verdict"] == "wrong_emotion"
    assert clips["p3b_c01"]["verdict"] == "false_alarm"
    assert clips["p3b_c02"]["verdict"] == "confirmed"
    assert clips["p3b_c03"]["verdict"] is None
    assert clips["p3_c01"]["note"] == "Actually tense"
    predictions = {gid: prediction("sad") for gid in clips}
    decisions = {gid: w8.saved_decision(predictions[gid], c) for gid, c in clips.items()}
    scores = w8.score_phases(list(clips.values()), predictions, decisions)
    assert scores["phase3"]["n"] == 45
    assert scores["phase3"]["confirmed_n"] == 44
    assert scores["phase3b"]["n"] == 37
    assert scores["phase3b"]["rated_n"] == 2
    assert scores["phase3b"]["matched_confirmed"] == 1
    assert scores["phase3b"]["unrated_n"] == 35


@pytest.mark.parametrize("location", ["clip", "meta"])
@pytest.mark.parametrize("seconds,count", [(0., 1), (.75, 2)])
def test_enrich_reuses_saved_acoustic_overlap_without_episode_source(
    location: str, seconds: float, count: int,
) -> None:
    row = clip("p3_c01", start_s=1., end_s=3.)
    meta: Row = {}
    destination = row if location == "clip" else meta
    destination["acoustics"] = {"second_speaker_s": seconds, "n_turn_speakers": count}
    if location == "clip":
        meta["acoustics"] = {"snr_db": 10}
    w8._enrich(row, meta, {})
    assert row["second_speaker_s"] == seconds
    assert row["speaker_count"] == count
    assert row["second_speaker_status"] == "saved"


@pytest.mark.parametrize("confidence", [0., .25, .49])
def test_saved_expressive_below_half_is_not_silently_filtered(confidence: float) -> None:
    row = clip("p3_c01", "anger")
    pred = prediction("anger", confidence)
    assert w8.saved_decision(pred, row) == {
        "core": "anger", "tts_mood": "angry", "emitted": True, "blocked_by": None,
    }
    guarded = w8.saved_decision({**pred, "guard": ["low_confidence"]}, row)
    assert guarded["core"] == "neutral"
    assert guarded["blocked_by"] == "low_confidence"
    assert not w8.saved_decision(pred, {**row, "non_speech": True})["emitted"]
    neutral = prediction("neutral", confidence, raw={"core": "anger"})
    assert w8.saved_decision(neutral, row)["core"] == "neutral"


def test_phase_separation_blind_claim_matches_unverified_and_unrated() -> None:
    clips = [
        clip("p1_c01", eval_role="phase1_gold", gold_core="anger", gold_alt=None),
        clip("p1_c14", eval_role="phase1_nonspeech", non_speech=True),
        clip("p2_c01", "anger", "confirmed"),
        clip("p2_c02", "sad", "wrong_emotion", is_trap=True),
        clip("p3_c20", "anger", "confirmed"),
        clip("p3_c31", "sad", "wrong_emotion", show="Death Note", show_type="anime"),
        clip("p3_c03", "fear", "false_alarm", is_trap=True),
        clip("p3_c04", "sad", "confirmed", note="Sounds angry — never a replacement gold"),
        clip("p3b_c01", "joy", None),
    ]
    cores = ["anger", "anger", "anger", "sad", "anger", "sad", "fear", "anger", "joy"]
    predictions = {c["gid"]: prediction(core) for c, core in zip(clips, cores)}
    decisions = {c["gid"]: w8.saved_decision(predictions[c["gid"]], c) for c in clips}
    result = w8.score_phases(clips, predictions, decisions)
    assert result["phase1"]["n"] == 1
    assert result["phase1"]["tts_precision"] == 1.
    assert result["phase1"]["nonspeech_c14_clean"]
    assert result["phase2"]["n"] == 2  # Audit includes traps, not just the 40 non-traps.
    assert result["phase2"]["matched_confirmed"] == 1
    assert result["phase3"]["n"] == 4
    assert result["phase3"]["matched_confirmed"] == 1
    assert result["phase3"]["matched_rejected"] == 2
    assert result["phase3"]["new_unverified_emotion"] == 1
    assert result["phase3"]["confirmed_hits"] == 1
    assert result["phase3"]["tts_emitted"] == 4
    assert result["phase3"]["confirmed_share_lower_bound"] == .25
    assert result["phase3"]["per_emotion"]["sad"]["matched_confirmed"] == 0
    assert result["phase3"]["per_emotion"]["sad"]["tts_emitted"] == 2
    assert result["phase3"]["per_emotion"]["sad"]["confirmed_share_lower_bound"] == 0.
    assert result["phase3"]["slices"]["death_note_ja"]["matched_rejected"] == 1
    assert result["phase3"]["slices"]["en_non_anime"]["n"] == 3
    assert result["phase3b"]["unrated_n"] == 1
    assert result["phase3b"]["matched_confirmed"] == 0
    assert result["phase3b"]["new_unverified_emotion"] == 1
    assert result["phase3b"]["tts_emitted"] == 1
    assert result["phase3b"]["confirmed_share_lower_bound"] is None
    assert w8.claim_metrics([], {})["confirmed_share_lower_bound"] is None
    assert "accuracy" not in result


def test_anger_sweep_observed_gate_restoration_and_fixed_style_constraint() -> None:
    clips = [
        clip("p3_c01", "anger", stage1=prediction("neutral", scores={"anger": .4})),
        clip("p3_c02", "anger"),
        clip("p3_c03", "anger", stage1=prediction("anger", scores={"anger": .9})),
        clip("p3_c04", "anger"),
        clip("p3_c05", "anger", stage1=prediction("anger", scores={"anger": 1.})),
        clip("p3_c06", "anger"), clip("p3_c07", "anger"), clip("p3_c08", "anger"),
    ]
    preds = {
        "p3_c01": prediction("anger", scores={"anger": .9}, events={"anger_gate_p1": .4}),
        "p3_c02": prediction("anger", events={"anger_gate_p1": .2}),
        "p3_c03": prediction("neutral"),
        "p3_c04": prediction("anger"),  # No evidence: never pretend this was gated.
        "p3_c05": prediction("neutral", raw={
            "core": "neutral", "scores": {"anger": .8},
            "events": {"anger_gate_p1": .3, "anger_gate_rejected": 1., "step1_anger_conf": .8},
        }),
        "p3_c06": prediction("neutral", events={
            "anger_gate_p1": .4, "anger_style_top": 2., "anger_gate_rejected": 1.,
            "step1_anger_conf": .9,
        }),
        "p3_c07": prediction("neutral", events={
            "anger_gate_p1": .4, "anger_style_top": 1., "anger_gate_rejected": 1.,
            "step1_anger_conf": .9,
        }),
        "p3_c08": prediction("neutral", events={"anger_gate_p1": .3, "anger_gate_rejected": 1.}),
    }
    frozen = copy.deepcopy(preds)
    source_thresholds = {c["gid"]: .5 for c in clips}
    sweep = w8.anger_gate_sweep(clips, preds, min_confidence_by_gid=source_thresholds)
    assert set(sweep["thresholds"]) == {"0.20", "0.30", "0.40", "0.50", "0.60", "0.70"}
    assert sweep["thresholds"]["0.20"]["suppressed_gids"] == []
    assert sweep["thresholds"]["0.30"]["suppressed_gids"] == ["p3_c02"]
    assert sweep["thresholds"]["0.40"]["suppressed_gids"] == ["p3_c02"]
    assert sweep["thresholds"]["0.50"]["suppressed_gids"] == ["p3_c01", "p3_c02"]
    assert sweep["thresholds"]["0.70"]["missing_evidence_gids"] == ["p3_c04", "p3_c08"]
    assert sweep["thresholds"]["0.20"]["restored_gids"] == ["p3_c05", "p3_c07"]
    assert sweep["thresholds"]["0.40"]["restored_gids"] == ["p3_c07"]
    assert sweep["thresholds"]["0.50"]["restored_gids"] == []
    assert sweep["thresholds"]["0.20"]["style_rejected_gids"] == ["p3_c06"]
    assert sweep["thresholds"]["0.20"]["phases"]["phase3"]["matched_confirmed"] == 5
    assert sweep["saved_gated_gids"] == ["p3_c05", "p3_c06", "p3_c07", "p3_c08"]
    assert preds == frozen


def test_anger_restoration_preserves_hard_guards_and_confidence_threshold() -> None:
    clips = [clip("p3_c01", "anger"), clip("p3_c02", "anger"), clip("p3_c03", "anger", non_speech=True)]
    events = {"anger_gate_p1": .3, "anger_gate_rejected": 1., "step1_anger_conf": .9}
    preds = {c["gid"]: prediction("neutral", events=events.copy()) for c in clips}
    preds["p3_c01"]["guard"] = ["noise"]
    preds["p3_c02"]["raw"]["events"]["step1_anger_conf"] = .49
    source_thresholds = {c["gid"]: .5 for c in clips}
    sweep = w8.anger_gate_sweep(clips, preds, min_confidence_by_gid=source_thresholds)
    assert sweep["thresholds"]["0.20"]["restored_gids"] == []
    preds["p3_c01"]["guard"] = []
    preds["p3_c01"]["raw"]["scores"] = {"anger": .8, "neutral": .2}
    del preds["p3_c01"]["raw"]["events"]["step1_anger_conf"]
    assert w8.anger_gate_sweep(
        clips, preds, min_confidence_by_gid=source_thresholds,
    )["thresholds"]["0.20"]["restored_gids"] == ["p3_c01"]


def test_explicit_low_confidence_guard_requires_known_original_threshold_to_restore() -> None:
    clips = [clip("p3_c01", "anger")]
    preds = {"p3_c01": prediction("neutral", guard=["low_confidence"], events={
        "anger_gate_p1": .3, "anger_gate_rejected": 1., "step1_anger_conf": .4,
    })}
    unknown = w8.anger_gate_sweep(clips, preds)["thresholds"]["0.20"]
    assert unknown["restored_gids"] == []
    assert unknown["missing_evidence_gids"] == ["p3_c01"]
    for source_min, expected in ((0., ["p3_c01"]), (.4, ["p3_c01"]), (.5, [])):
        sweep = w8.anger_gate_sweep(clips, preds, min_confidence_by_gid={"p3_c01": source_min})
        assert sweep["thresholds"]["0.20"]["restored_gids"] == expected


@pytest.mark.parametrize("audio_core,audio_sad,av_core,av_sad,guard,expected", [
    ("neutral", .20, "sad", .50, [], True),
    ("neutral", .199, "sad", .90, [], False),
    ("neutral", .30, "sad", .499, [], False),
    ("anger", .30, "sad", .90, [], False),
    ("surprise", .30, "sad", .90, [], False),
    ("neutral", .30, "anger", .90, [], False),
    ("unknown", .30, "sad", .90, [], False),
    ("neutral", .30, "sad", .90, ["noise"], False),
    ("neutral", .30, "sad", .90, ["overlap"], False),
])
def test_asymmetric_av_rescue(audio_core: str, audio_sad: float, av_core: str,
                              av_sad: float, guard: list[str], expected: bool) -> None:
    clips = [clip("p3_c01", "anger", "wrong_emotion")]
    audio = {"p3_c01": prediction(audio_core, scores={"sad": audio_sad}, guard=guard)}
    av = {"p3_c01": prediction(av_core, scores={"sad": av_sad})}
    result = w8.av_sadness_recovery(clips, audio, av)
    assert result["rescued_gids"] == (["p3_c01"] if expected else [])
    if expected:
        after = result["after"]["phase3"]
        assert after["matched_confirmed"] == 0
        assert after["new_unverified_emotion"] == 1
        assert after["wrong_claim_avoided"] == 1


def test_av_rescue_requires_shared_evidence_no_parse_or_nonspeech_rescue() -> None:
    clips = [clip("p3_c01"), clip("p3_c02", non_speech=True), clip("p3_c03")]
    audio = {c["gid"]: prediction("neutral", scores={"sad": .3}) for c in clips}
    audio["p3_c01"]["raw"]["parse_failed"] = True
    av = {c["gid"]: prediction("sad", scores={"sad": .9}) for c in clips[:2]}
    assert w8.av_sadness_recovery(clips, audio, av)["rescued_gids"] == []


def test_lexical_shared_agreement_confirmed_rejected_c20_c31_death_note() -> None:
    clips = [
        clip("p3_c20", "anger", "confirmed"),
        clip("p3_c31", "anger", "wrong_emotion", show="Death Note", show_type="anime"),
        clip("p3_c03", "sad", "false_alarm"),
        clip("p3_c04", "joy", "confirmed"),
        clip("p3b_c20", "fear", None),
    ]
    audio = {c["gid"]: prediction(core) for c, core in zip(clips, ["anger", "anger", "joy", "joy", "fear"])}
    text = {c["gid"]: prediction(core) for c, core in zip(clips[:3], ["anger", "anger", "sad"])}
    result = w8.lexical_comparison(clips, audio, text)
    p = result["phases"]["phase3"]
    assert result["shared_n"] == 3
    assert p["confirmed"]["emotional_agreement_n"] == 1
    assert p["rejected"]["shared_n"] == 2
    assert p["rejected"]["emotional_agreement_n"] == 1
    assert p["death_note_ja"]["outcomes"]["p3_c31"]["same_rejected_claim"]
    assert p["c20_c31"]["shared_n"] == 2
    assert result["phases"]["phase3b"]["overall"]["shared_n"] == 0


def run(arm: str, predictions: Row, *, repeats: int = 2) -> Row:
    return {
        "schema": "emotion_bench_run/1", "arm_id": arm, "predictions": predictions,
        "modalities": ["text"] if arm == w8.TEXT_ARM else ["audio"],
        "timing": {"mean_ms": 12., "p50_ms": 11., "n_clips": len(predictions)},
        "memory": {"peak_vram_mb": 42.}, "determinism": {
            "runs_compared": repeats, "exact_label_match_rate": 1., "max_score_delta": 0.,
        },
    }


def test_evaluate_fallback_coverage_layers_performance_and_separate_av(tmp_path: Path) -> None:
    clips = [
        clip("p1_c01", eval_role="phase1_gold", gold_core="anger", gold_alt=None),
        clip("p2_c01", "sad", "false_alarm", second_speaker_s=.5),
        clip("p3_c01", "sad", "confirmed", second_speaker_s=.499),
        clip("p3b_c01", "sad", None),
    ]
    manifest = tmp_path / "clips.json"
    write_json(manifest, {"schema": "emotion_wave8_manifest/1", "clips": clips})
    fallback, current = tmp_path / "wave6", tmp_path / "wave8"
    write_json(fallback / "audio.json", run(w8.AUDIO_ARM, {
        "p1_c01": prediction("anger", scores={"anger": .9}, events={"anger_gate_p1": .3}),
        "p2_c01": prediction("sad"),
    }))
    write_json(fallback / "first_pass.json", run("emotion2vec_base", {
        "p1_c01": prediction("anger", scores={"anger": .3}),
    }))
    audio = {"p3_c01": prediction("neutral", scores={"sad": .3})}
    write_json(current / "audio.json", run(w8.AUDIO_ARM, audio))
    for arm in w8.AV_ARMS:
        write_json(current / f"{arm}.json", run(arm, {
            "p3_c01": prediction("sad", scores={"sad": .8}),
        }, repeats=1))
    write_json(current / f"{w8.TEXT_ARM}.json", run(w8.TEXT_ARM, {
        "p2_c01": prediction("sad"), "p3_c01": prediction("anger"),
    }))
    report = w8.evaluate(manifest, current, wave6_runs_dir=fallback)
    data = report["arms"][w8.AUDIO_ARM]
    assert data["phases"]["phase1"]["n"] == 1
    assert data["phases"]["phase3"]["n"] == 1
    assert data["phases"]["phase3b"]["coverage"] == {
        "required": 1, "predicted": 0, "missing_gids": ["p3b_c01"],
    }
    assert len(data["sources"]) == 2
    assert data["anger_gate"]["thresholds"]["0.40"]["suppressed_gids"] == ["p1_c01"]
    filtered = data["second_speaker_filter"]
    assert filtered["telemetry"]["phase1"]["known_n"] == 0
    assert filtered["telemetry"]["phase2"]["filtered_gids"] == ["p2_c01"]
    assert filtered["telemetry"]["phase3"]["filtered_gids"] == []
    assert filtered["phases"]["phase2"]["fa_and_nonspeech"]["still_emitting"] == 0
    assert set(report["av_sadness_recovery"]) == set(w8.AV_ARMS)
    for arm in w8.AV_ARMS:
        assert report["av_sadness_recovery"][arm]["rescued_gids"] == ["p3_c01"]
        perf = report["arms"][arm]["performance"]
        assert perf["exact_label_match_rate"] is None  # One pass is not repeat evidence.
        assert perf["max_score_delta"] is None
        assert perf["status"]["max_score_delta"] == "unavailable"
    assert data["performance"]["max_score_delta"] == 0.
    assert data["performance"]["status"]["mean_ms"] == "measured"
    assert report["lexical_bias"][w8.AUDIO_ARM]["shared_n"] == 2
    md = w8.render_markdown(report)
    for needle in ("Phase 1", "phase2", "phase3", "phase3b", "anger≥0.70",
                   "death_note_ja", "c20_c31", "max_score_delta", "Н/Д",
                   "confirmed share lower bound", "emotional_agreement_rate"):
        assert needle in md
    overall = next(line for line in md.splitlines() if line.startswith(f"| {w8.AUDIO_ARM}/overall | 1 (1)"))
    assert "0/1 (0.000)" in overall  # Rejected emission stays in the denominator.
    slice_rows = [line for line in md.splitlines() if line.startswith(f"| {w8.AUDIO_ARM}/en_non_anime |")]
    assert slice_rows and all(line.split("|")[3].strip() == "—" for line in slice_rows)
    assert " | phase2/overall | 1 | 1 | 1 | 1.000 |" in md
    json.dumps(report, allow_nan=False)


def test_anger_restoration_uses_each_merged_source_runs_confidence_setting(tmp_path: Path) -> None:
    clips = [
        clip("p1_c01", "anger", eval_role="phase1_gold", gold_core="anger", gold_alt=None),
        clip("p3_c01", "anger"),
    ]
    manifest = tmp_path / "clips.json"
    write_json(manifest, {"schema": "emotion_wave8_manifest/1", "clips": clips})
    fallback, current = tmp_path / "old", tmp_path / "current"
    gated = {"anger_gate_p1": .3, "anger_gate_rejected": 1.}
    old = run(w8.AUDIO_ARM, {
        "p1_c01": prediction("neutral", guard=["low_confidence"],
                            events={**gated, "step1_anger_conf": .6}),
    })
    old["settings"] = {"min_confidence": .7}
    new = run(w8.AUDIO_ARM, {
        "p3_c01": prediction("neutral", events={**gated, "step1_anger_conf": .4}),
    })
    new["settings"] = {"min_confidence": 0.}
    write_json(fallback / "audio.json", old)
    write_json(current / "audio.json", new)
    report = w8.evaluate(manifest, current, wave6_runs_dir=fallback)
    data = report["arms"][w8.AUDIO_ARM]
    assert [s["min_confidence"] for s in data["sources"]] == [.7, 0.]
    sweep = data["anger_gate"]["thresholds"]["0.20"]
    assert sweep["restored_gids"] == ["p3_c01"]
    assert sweep["phases"]["phase1"]["tts_emitted"] == 0
    assert sweep["phases"]["phase3"]["tts_emitted"] == 1


def test_cli_temp_outputs_only(packs: Row, tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    assert w8.main([
        "--build-manifest", "--wave6-manifest", str(packs["wave6_manifest"]),
        "--phase3-pack", str(packs["phase3_pack"]), "--out", str(manifest),
    ]) == 0
    clips = json.loads(manifest.read_text())["clips"]
    runs = tmp_path / "runs"
    write_json(runs / "audio.json", run(w8.AUDIO_ARM, {
        c["gid"]: prediction("neutral") for c in clips
    }))
    out_json, out_md = tmp_path / "report.json", tmp_path / "report.md"
    assert w8.main([
        "--eval", "--manifest", str(manifest), "--runs-dir", str(runs), "--no-wave6-runs",
        "--out-json", str(out_json), "--out-md", str(out_md),
    ]) == 0
    report = json.loads(out_json.read_text())
    assert report["n_clips"] == 130
    assert report["av_sadness_recovery"]["status"] == "unavailable"
    assert report["lexical_bias"]["status"] == "unavailable"
    assert out_md.read_text().startswith("# Wave 8")


@pytest.fixture
def phase4_pack(packs: Row, tmp_path: Path) -> Path:
    return make_pack(packs["phase3_pack"].parent, tmp_path / "episode", "phase4_pack", 58, False)


@pytest.fixture
def phase4_build_args(packs: Row, phase4_pack: Path) -> list[str]:
    return [
        "--build-manifest", "--wave6-manifest", str(packs["wave6_manifest"]),
        "--phase3-pack", str(packs["phase3_pack"]), "--phase3b-pack", str(packs["phase3b_pack"]),
        "--phase4-pack", str(phase4_pack),
    ]


def test_phase4_manifest_uses_existing_media(
    phase4_build_args: list[str], phase4_pack: Path, tmp_path: Path,
) -> None:
    manifest = tmp_path / "clips_225.json"
    assert w8.main([*phase4_build_args, "--out", str(manifest)]) == 0
    clips = load_clips(manifest)
    assert len(clips) == 225
    phase4 = [c for c in clips if c["eval_role"].startswith("phase4_")]
    assert Counter(c["eval_role"] for c in phase4) == {"phase4_claim": 53, "phase4_trap": 5}
    assert [c["gid"] for c in phase4] == [f"p4_c{i:02d}" for i in range(1, 59)]
    for c in phase4:
        assert Path(c["target"]).parent == phase4_pack / "media" / c["gid"].removeprefix("p4_")


@pytest.mark.parametrize("phase", ["phase1", "phase2", "phase3", "phase3b"])
def test_phase4_rejects_duplicate_source_cues(
    packs: Row, phase4_pack: Path, phase: str, tmp_path: Path,
) -> None:
    if phase in ("phase1", "phase2"):
        earlier = json.loads(packs["wave6_manifest"].read_text())["clips"]
        source = next(c for c in earlier if c["eval_role"].startswith(phase))
    else:
        earlier = json.loads((packs[f"{phase}_pack"] / "key.json").read_text())["items"]
        source = earlier["c01"]["meta"]
    alias = tmp_path / "alias.mkv"
    alias.symlink_to(Path(source["episode"]).resolve())
    key = phase4_pack / "key.json"
    data = json.loads(key.read_text())
    data["items"]["c01"]["meta"].update(episode=str(alias), cue=source["cue"])
    write_json(key, data)

    with pytest.raises(ValueError, match="phase4_c01: duplicate source cue"):
        w8.build_manifest(**packs, phase4_pack=phase4_pack)


def test_phase4_saved_runs_report_separate_claims_and_sparse_vp4(tmp_path: Path) -> None:
    rows = [
        clip("p1_c01", "anger", eval_role="phase1_gold", gold_core="anger"),
        clip("p2_c01"), clip("p3_c01"), clip("p3b_c01"),
        clip("p4_c01", "sad", is_trap=True, eval_role="phase4_trap"),
        clip("p4_c02", "fear", show="Death Note", show_type="anime",
             is_trap=True, eval_role="phase4_trap"),
        clip("p4_c03", "joy", "false_alarm"),
    ]
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"schema": "emotion_wave8_manifest/1", "clips": rows})
    wave8, wave10 = tmp_path / "wave8", tmp_path / "wave10"
    write_json(wave8 / "audio.json", run(w8.AUDIO_ARM, {
        row["gid"]: prediction("sad") for row in rows[:4]
    }))
    vp4 = "qwen2_audio_dpo_vp4"
    scores = {"sad": .8, "neutral": .1, "anger": .05, "joy": .05, "fear": 0., "surprise": 0.}
    write_json(wave10 / "vp4.json", run(vp4, {
        row["gid"]: prediction("sad", scores=scores) for row in rows
    }))
    out_json, out_md = tmp_path / "report.json", tmp_path / "report.md"
    assert w8.main([
        "--eval", "--manifest", str(manifest), "--runs-dir", str(wave8), "--runs-dir", str(wave10),
        "--no-wave6-runs", "--out-json", str(out_json), "--out-md", str(out_md),
    ]) == 0

    report = json.loads(out_json.read_text())
    assert report["phase4_trap_ratings"] == {"n": 2, "rated_n": 2, "confirmed_n": 2}
    baseline = report["arms"][w8.AUDIO_ARM]["phases"]
    assert baseline["phase4"]["coverage"] == {
        "required": 3, "predicted": 0, "missing_gids": ["p4_c01", "p4_c02", "p4_c03"],
    }
    phases = report["arms"][vp4]["phases"]
    assert list(phases) == ["phase1", "phase2", "phase3", "phase3b", "phase4"]
    assert [p["n"] for p in phases.values()] == [1, 1, 1, 1, 3]
    phase4 = phases["phase4"]
    assert phase4["confirmed_hits"] == 1
    assert phase4["new_unverified_emotion"] == 2
    assert phase4["traps"]["still_emitting"] == phase4["traps"]["n"] == 2
    assert phase4["slices"]["en_non_anime"]["n"] == 2
    assert phase4["slices"]["death_note_ja"]["new_unverified_emotion"] == 1
    assert phase4["per_emotion"]["fear"]["confirmed_hits"] == 0
    assert set(phase4["per_emotion"]) == {"anger", "sad", "fear", "joy"}

    md = out_md.read_text()
    assert md.index("## phase3:") < md.index("## phase3b:") < md.index("## phase4:")
    section = md.split("## phase4:", 1)[1].split("\n## ", 1)[0]
    assert f"| {w8.AUDIO_ARM}/overall | 0 (0) | 0/3 |" in section
    assert f"| {vp4}/overall | 3 (3) | 3/3 |" in section
    assert f"| {vp4}/en_non_anime |" in section
    assert f"| {vp4}/death_note_ja |" in section
    assert "traps TTS/n" in section
    assert "2 из 2 оценённых ловушек Phase 4" in section


def test_phase4_cli_protects_pack_inputs(
    phase4_build_args: list[str], phase4_pack: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    media_input = phase4_pack / "media/c01/clip_target.wav"
    before = media_input.read_bytes()
    with pytest.raises(SystemExit, match="2"):
        w8.main([*phase4_build_args, "--out", str(media_input)])
    assert "blind-listening pack folder" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="2"):
        w8.main([
            "--eval", "--manifest", str(tmp_path / "unused.json"), "--phase4-pack", str(phase4_pack),
            "--out-json", str(tmp_path / "report.json"), "--out-md", str(media_input),
        ])
    assert "blind-listening pack folder" in capsys.readouterr().err
    assert media_input.read_bytes() == before


def test_wave10_review_guards_overlap_fallback_identity_and_run_protection(tmp_path: Path) -> None:
    rows = [
        clip("p1_c01", "anger", eval_role="phase1_gold", gold_core="anger"),
        clip("p3_c01", "sad", "confirmed"),
        clip("p4_c01", "joy", "confirmed", eval_role="phase4_claim"),
    ]
    manifest = tmp_path / "clips_225.json"
    write_json(manifest, {"schema": "emotion_wave8_manifest/1", "clips": rows})

    # 1. Overlapping gids for the same arm across two explicit --runs-dir raises ValueError.
    d1, d2 = tmp_path / "r1", tmp_path / "r2"
    write_json(d1 / "vp4.json", run("qwen2_audio_dpo_vp4", {"p3_c01": prediction("sad")}))
    write_json(d2 / "vp4.json", run("qwen2_audio_dpo_vp4", {"p3_c01": prediction("joy")}))
    with pytest.raises(ValueError, match="overlapping gids"):
        w8.evaluate(manifest, d1, extra_runs_dirs=[d2], wave6_runs_dir=None)

    # 1b. Non-overlapping shards with matching settings merge cleanly across --runs-dir.
    s1, s2 = tmp_path / "s1", tmp_path / "s2"
    r_a = run("qwen2_audio_dpo_vp4", {"p1_c01": prediction("anger")})
    r_a["settings"] = {"prompt_sha256": "h1", "apply_base_guards": True, "min_confidence": 0.5, "seed": 42}
    r_b = run("qwen2_audio_dpo_vp4", {"p3_c01": prediction("sad")})
    r_b["settings"] = {"prompt_sha256": "h1", "apply_base_guards": True, "min_confidence": 0.5, "seed": 42}
    write_json(s1 / "vp4.json", r_a)
    write_json(s2 / "vp4.json", r_b)
    merged = w8.evaluate(manifest, s1, extra_runs_dirs=[s2], wave6_runs_dir=None)
    assert len(merged["arms"]["qwen2_audio_dpo_vp4"]["sources"]) == 2

    # 2. Wave 6 fallback with mismatched apply_base_guards does NOT block when primary covers p1/p2.
    w6_dir, w8_dir = tmp_path / "w6", tmp_path / "w8"
    w6_run = run(w8.AUDIO_ARM, {"p1_c01": prediction("anger")})
    w6_run["settings"] = {"apply_base_guards": False, "prompt_sha256": "abc"}
    w8_run = run(w8.AUDIO_ARM, {"p1_c01": prediction("anger"), "p3_c01": prediction("sad")})
    w8_run["settings"] = {"apply_base_guards": True, "prompt_sha256": "abc"}
    write_json(w6_dir / "audio.json", w6_run)
    write_json(w8_dir / "audio.json", w8_run)
    rep = w8.evaluate(manifest, w8_dir, wave6_runs_dir=w6_dir)
    assert len(rep["arms"][w8.AUDIO_ARM]["sources"]) == 1  # wave6 skipped cleanly

    # 3. Missing source clips manifest on clips_sha256 mismatch is rejected.
    bad_dir = tmp_path / "bad"
    bad_run = run("qwen2_audio_dpo_vp4", {"p3_c01": prediction("sad")})
    bad_run["settings"] = {"clips_sha256": "0" * 64, "clips": str(tmp_path / "missing.json")}
    write_json(bad_dir / "vp4.json", bad_run)
    with pytest.raises(ValueError, match="source clips manifest not found"):
        w8.evaluate(manifest, bad_dir, wave6_runs_dir=None)

    # 4. --out-json cannot overwrite a read run file.
    run_file = w8_dir / "audio.json"
    with pytest.raises(SystemExit, match="2"):
        w8.main(["--eval", "--manifest", str(manifest), "--runs-dir", str(w8_dir),
                 "--no-wave6-runs", "--out-json", str(run_file), "--out-md", str(tmp_path / "out.md")])
