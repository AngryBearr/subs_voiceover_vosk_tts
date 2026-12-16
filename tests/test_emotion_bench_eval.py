"""CPU-only synthetic benchmark checks; no model imports or inference."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

import pytest

from research.emotion_bench_eval import (
    CORE_EMOTIONS,
    SCORED_TAGS,
    _gates,
    _routing,
    evaluate_arm,
    load_gold_and_clips,
    main,
    model_family,
    rank_results,
    render_report,
    simulate_hybrid,
)
from research.emotion_taxonomy import apply_guards

Row = dict[str, Any]


def label(core: str, *, intensity: int = 2, tags: list[str] | None = None) -> Row:
    result: Row = dict(apply_guards(
        core, None if core in ("neutral", "unknown") else intensity, tags or [], .9, [], 0,
    ))
    result["latency_ms"] = 10.0
    result["raw"].update(events={}, arousal=None, dominance=None, valence=None, raw_output="")
    if core == "unknown":
        result["core"] = "unknown"
    return result


def gold_row(gid: str, core: str, **changes: Any) -> Row:
    row = {"group": gid, "gid": gid, "complete": True, "unclear": False, "core": core,
           "alt": None, "intensity": None if core == "neutral" else 2, "delivery": [],
           "text_shown": False, "note": "", "meta": {}, "repeats": []}
    row.update(changes)
    return row


def clip(gid: str, split: str = "eval", **changes: Any) -> Row:
    row = {"gid": gid, "split": split, "show": "Survivor", "bucket": "clear_covered",
           "pair_id": None, "baseline": {}, "acoustics": {},
           "excluded": False, "exclusion_reason": None, "non_speech": False}
    row.update(changes)
    return row


def run_for(gold: list[Row], clips: dict[str, Row], arm: str = "fast") -> Row:
    predictions = {gid: label("neutral") for gid in clips}
    for g in gold:
        predictions[g["gid"]] = label(g["core"], intensity=g["intensity"] or 2, tags=g["delivery"])
    return {
        "schema": "emotion_bench_run/1", "arm_id": arm,
        "model_id": "iic/emotion2vec_plus_large" if arm == "fast" else "Qwen/Qwen2-Audio-7B-Instruct",
        "modalities": ["audio"], "audio_mode": "target", "uses_text": False, "repeat_runs": 2,
        "determinism": {"runs_compared": 2, "exact_label_match_rate": 1.0,
                        "exact_final_match_rate": 1.0, "max_score_delta": 0.0, "mismatched_gids": []},
        "timing": {"cold_load_s": 1.0, "total_warm_s": .01 * len(clips), "n_clips": len(clips),
                   "mean_ms": 10.0, "p50_ms": 10.0, "p95_ms": 10.0, "cues_per_s": 100.0,
                   "extrapolated_1200_s": 12.0},
        "memory": {"peak_vram_mb": 1000.0, "device": "cuda (synthetic)"}, "predictions": predictions,
    }


@pytest.fixture
def full_pack() -> tuple[list[Row], dict[str, Row]]:
    gold, clips = [], {}
    for split in ("dev", "eval"):
        for i, core in enumerate(CORE_EMOTIONS):
            gid = f"{split}_{i}"
            gold.append(gold_row(gid, core))
            clips[gid] = clip(gid, split)
    clips["c14"] = clip("c14", excluded=True, exclusion_reason="non_speech:c14", non_speech=True)
    return gold, clips


def write_pack(path: Path, gold: list[Row], clips: dict[str, Row]) -> None:
    path.mkdir()
    (path / "gold.json").write_text(json.dumps({
        "schema": "blind_listen.gold/1", "label_config": {}, "items": gold,
    }), encoding="utf-8")
    (path / "clips.json").write_text(json.dumps({
        "schema": "emotion_clips/1", "clips": list(clips.values()),
    }), encoding="utf-8")


def test_loader_real_shape_exclusions_and_duplicates(tmp_path: Path) -> None:
    gold = [
        gold_row("c01", "sad", repeats=[{"group": "repeat", "core": "sad"}]),
        {**gold_row("c14", "neutral", complete=False), "core": None},
        gold_row("unclear", "fear", unclear=True),
        gold_row("incomplete", "anger", complete=False),
        gold_row("instrument", "neutral", non_speech=True),
    ]
    # Real gold uses group, not gid. Repeats must not enter the scored set.
    for row in gold:
        del row["gid"]
    gold.append(copy.deepcopy(gold[0]))
    clips = {gid: clip(gid) for gid in ("c01", "c14", "unclear", "incomplete", "instrument", "unrated")}
    gold[0]["meta"] = {"split": "dev", "bucket": "stale", "show": "stale", "pair_id": "meta_pair"}
    gold[-1]["meta"] = copy.deepcopy(gold[0]["meta"])
    # No direct metadata on gold. The clip is authoritative; meta is the fallback.
    del clips["c01"]["pair_id"]
    write_pack(tmp_path / "pack", gold, clips)
    loaded, by_gid = load_gold_and_clips(tmp_path / "pack")
    assert [g["gid"] for g in loaded] == ["c01"]
    assert len(by_gid) == 6
    assert by_gid["c14"]["exclusion_reason"] == "non_speech:c14"
    assert by_gid["instrument"]["non_speech"] is True
    for gid in ("unclear", "incomplete", "unrated"):
        assert by_gid[gid]["exclusion_reason"] == gid
        assert by_gid[gid]["non_speech"] is False
    assert by_gid["c01"]["gold_item"]["repeats"][0]["group"] == "repeat"
    assert by_gid["c14"]["gold_item"]["core"] is None
    assert {key: loaded[0][key] for key in ("split", "bucket", "show", "pair_id")} == {
        "split": "eval", "bucket": "clear_covered", "show": "Survivor", "pair_id": "meta_pair",
    }
    assert loaded[0]["text_shown"] is False and loaded[0]["note"] == ""
    assert by_gid["c01"]["gold_item"]["split"] == "eval"


def test_loader_duplicate_clip_and_conflicting_gold(tmp_path: Path) -> None:
    path = tmp_path / "pack"
    g = gold_row("one", "sad")
    write_pack(path, [g], {"one": clip("one")})
    data = json.loads((path / "clips.json").read_text())
    data["clips"].append(copy.deepcopy(data["clips"][0]))
    (path / "clips.json").write_text(json.dumps(data))
    assert len(load_gold_and_clips(path)[1]) == 1
    (path / "gold.json").write_text(json.dumps({"items": [g, {**g, "core": "fear"}]}))
    with pytest.raises(ValueError, match="Conflicting duplicate annotation"):
        load_gold_and_clips(path)


def test_perfect_random_noisy_and_no_mutation(full_pack: tuple[list[Row], dict[str, Row]]) -> None:
    gold, clips = full_pack
    perfect = run_for(gold, clips)
    before = copy.deepcopy((perfect, gold, clips))
    result = evaluate_arm(perfect, gold + [gold[0]], clips)
    assert result["metrics"]["all"]["n"] == 18
    assert result["metrics"]["eval"]["five_class"]["soft_macro_f1"] == 1
    assert result["metrics"]["eval"]["nine_class"]["soft_macro_f1"] == 1
    for split in ("all", "dev", "eval"):
        for key in ("five_class", "nine_class"):
            metrics = result["metrics"][split][key]
            assert metrics["strict_accuracy"] == metrics["soft_accuracy"] == 1
            assert metrics["strict_macro_f1"] == metrics["soft_macro_f1"] == 1
            assert metrics["strict_per_class"] == metrics["soft_per_class"]
    assert all(result["gates"][name] for name in (
        "gate_determinism", "gate_speed", "gate_vram", "gate_neutral_far", "gate_nonspeech_c14",
    ))
    rng = random.Random(42)
    random_run = copy.deepcopy(perfect)
    for gid in clips:
        random_run["predictions"][gid] = label(rng.choice(CORE_EMOTIONS))
    noisy = copy.deepcopy(perfect)
    noisy["predictions"]["eval_1"] = label("fear")
    noisy_result = evaluate_arm(noisy, gold, clips)
    random_result = evaluate_arm(random_run, gold, clips)
    assert result["metrics"]["eval"]["nine_class"]["soft_macro_f1"] > \
        noisy_result["metrics"]["eval"]["nine_class"]["soft_macro_f1"] > \
        random_result["metrics"]["eval"]["nine_class"]["soft_macro_f1"]
    assert rank_results([random_result, noisy_result, result])[0] == result
    assert (perfect, gold, clips) == before


def test_soft_alternative_is_effective_gold_not_partial_credit() -> None:
    gold = [gold_row("one", "surprise", alt="fear")]
    clips = {"one": clip("one")}
    run = run_for(gold, clips)
    run["predictions"]["one"] = label("fear")
    # Deliberately wrong saved final: scores must map core, never trust final.
    run["predictions"]["one"]["final"]["tts_mood"] = "happy"
    result = evaluate_arm(run, gold, clips)["metrics"]["all"]
    assert result["five_class"]["accuracy"] == 1
    assert result["nine_class"]["accuracy"] == 1
    assert result["nine_class"]["per_class"]["fear"]["tp"] == 1
    assert result["nine_class"]["per_class"]["surprise"]["fn"] == 0
    assert result["nine_class"]["soft_macro_f1"] == pytest.approx(1 / 9)
    # Neutral primary with emotional alternative needs valid synthetic alt intensity.
    gold = [gold_row("one", "neutral", alt="anger")]
    run["predictions"]["one"] = label("anger")
    assert evaluate_arm(run, gold, clips)["metrics"]["all"]["five_class"]["accuracy"] == 1
    assert evaluate_arm(run, gold, clips)["metrics"]["all"]["neutral"]["false_alarms"] == 1
    run["predictions"]["one"] = label("unknown")
    assert evaluate_arm(run, gold, clips)["metrics"]["all"]["five_class"]["accuracy"] == 0


def test_strict_and_soft_all_dev_eval_and_clip_errors(full_pack: tuple[list[Row], dict[str, Row]]) -> None:
    gold, clips = full_pack
    run = run_for(gold, clips)
    for g in gold:
        if g["core"] == "surprise":
            g["alt"] = "fear"
            run["predictions"][g["gid"]] = label("fear")
    result = evaluate_arm(run, gold, clips)
    for split in ("all", "dev", "eval"):
        for key in ("five_class", "nine_class"):
            metrics = result["metrics"][split][key]
            assert metrics["strict_accuracy"] < metrics["soft_accuracy"] == 1
            assert metrics["strict_macro_f1"] < metrics["soft_macro_f1"]
            assert metrics["accuracy"] == metrics["soft_accuracy"]
            assert metrics["per_class"] == metrics["soft_per_class"]
    row = next(r for r in result["per_clip"] if r["gid"] == "eval_5")
    assert row["gold"]["alt"] == "fear"
    assert row["errors"] == ["core_strict"]
    text = render_report([result])
    assert "surprise (alt: fear)" in text
    for heading in ("Строгая точность", "Строгий macro-F1", "Мягкая точность", "Мягкий macro-F1"):
        assert heading in text
    run["predictions"]["eval_5"] = label("anger")
    wrong = evaluate_arm(run, gold, clips)
    assert next(r for r in wrong["per_clip"] if r["gid"] == "eval_5")["errors"] == [
        "core_strict", "core_soft",
    ]


@pytest.mark.parametrize(("section", "key", "value", "gate", "expected"), [
    ("determinism", "max_score_delta", 0.00009999, "gate_determinism", True),
    ("determinism", "max_score_delta", 0.0001, "gate_determinism", False),
    ("determinism", "runs_compared", 1, "gate_determinism", False),
    ("determinism", "exact_label_match_rate", .99, "gate_determinism", False),
    ("determinism", "exact_final_match_rate", .99, "gate_determinism", False),
    ("memory", "peak_vram_mb", 12288, "gate_vram", True),
    ("memory", "peak_vram_mb", 12288.1, "gate_vram", False),
    ("memory", "peak_vram_mb", 6144, "fits_6gb_coresident", True),
    ("memory", "peak_vram_mb", 6144.1, "fits_6gb_coresident", False),
    ("timing", "extrapolated_1200_s", 300, "gate_speed", True),
    ("timing", "extrapolated_1200_s", 300.1, "gate_speed", False),
    ("timing", "extrapolated_1200_s", 240, "under_240s", False),
])
def test_gate_boundaries(full_pack: tuple[list[Row], dict[str, Row]], section: str, key: str,
                         value: float, gate: str, expected: bool) -> None:
    gold, clips = full_pack
    run = run_for(gold, clips)
    run[section][key] = value
    assert evaluate_arm(run, gold, clips)["gates"][gate] is expected


def test_neutral_gate_count_or_rate_and_strict_primary() -> None:
    gold = [gold_row(str(i), "neutral") for i in range(20)]
    clips = {g["gid"]: clip(g["gid"], bucket="false_friends") for g in gold}
    run = run_for(gold, clips)
    for i in range(3):
        run["predictions"][str(i)] = label("surprise")  # TTS mood neutral, core is NOT.
    result = evaluate_arm(run, gold, clips)
    assert result["gates"]["gate_neutral_far"] is True
    assert result["metrics"]["all"]["neutral"] == {
        "n": 20, "false_alarms": 3, "far": .15, "specificity": .85,
    }
    assert result["metrics"]["all"]["false_friends"]["far"] == .15
    run["predictions"]["3"] = label("anger")
    assert evaluate_arm(run, gold, clips)["gates"]["gate_neutral_far"] is False
    assert evaluate_arm(run, gold[:1], clips)["gates"]["gate_neutral_far"] is True


@pytest.mark.parametrize(("core", "guard", "music", "passes"), [
    ("neutral", [], 0, True), ("anger", ["music"], 0, True),
    ("anger", [], .99, False), ("anger", [], .34999, False),
])
def test_c14_guard(core: str, guard: list[str], music: float, passes: bool) -> None:
    clips = {"c14": clip("c14", non_speech=True, excluded=True)}
    run = run_for([], clips)
    run["predictions"]["c14"] = label(core)
    run["predictions"]["c14"]["guard"] = guard
    run["predictions"]["c14"]["raw"]["events"] = {"music": music}
    result = evaluate_arm(run, [], clips)
    assert result["gates"]["gate_nonspeech_c14"] is passes
    assert result["gates"]["c14_music_evidence"]["c14"]["music_probability"] == music
    assert result["metrics"]["all"]["n"] == 0
    assert result["metrics"]["all"]["five_class"]["soft_macro_f1"] is None
    del run["predictions"]["c14"]
    with pytest.raises(ValueError, match="missing predictions: c14"):
        evaluate_arm(run, [], clips)


def test_absent_control_and_undefined_slices_are_not_success() -> None:
    gold, clips = [gold_row("a", "sad")], {"a": clip("a")}
    result = evaluate_arm(run_for(gold, clips), gold, clips)
    assert result["gates"]["gate_nonspeech_c14"] is None
    assert result["gates"]["gate_neutral_far"] is None
    assert result["metrics"]["dev"]["n"] == 0
    assert result["metrics"]["dev"]["delivery"]["micro_f1"] is None
    assert result["per_show"]["Death Note [JA]"]["n"] == 0


def test_guarded_prediction_retains_original_neutral_alternative() -> None:
    gold, clips = [gold_row("one", "neutral")], {"one": clip("one")}
    run = run_for(gold, clips)
    pred = run["predictions"]["one"]
    pred.update(apply_guards("fear", 2, [], .9, ["music"], 0, alt="neutral"))
    pred["raw"].update(events={}, arousal=None, dominance=None, valence=None, raw_output="")
    assert pred["alt"] == pred["core"] == "neutral"
    assert evaluate_arm(run, gold, clips)["metrics"]["all"]["nine_class"]["accuracy"] == 1


@pytest.mark.parametrize(("change", "match"), [
    (lambda r: r["predictions"].pop("eval_0"), "missing predictions"),
    (lambda r: r["predictions"]["eval_0"].update(core="bogus"), "invalid core"),
    (lambda r: r["predictions"]["eval_0"].update(confidence=float("nan")), "finite"),
    (lambda r: r["predictions"]["eval_0"].update(delivery=["unlisted"]), "delivery"),
    (lambda r: r["predictions"]["eval_1"].update(intensity=None), "intensity"),
    (lambda r: r["predictions"]["eval_0"].update(final={}), "final"),
    (lambda r: r["predictions"]["eval_0"].pop("alt"), "missing prediction fields"),
    (lambda r: r["predictions"]["eval_0"]["raw"].pop("events"), "missing raw fields"),
    (lambda r: r["predictions"]["eval_0"]["raw"]["scores"].update(bogus=.2), "raw score label"),
    (lambda r: r["predictions"]["eval_0"]["raw"]["events"].update(music=1.1), "nonnegative"),
    (lambda r: r["determinism"].pop("runs_compared"), "expected a number"),
    (lambda r: r["memory"].update(peak_vram_mb=-1), "nonnegative"),
    (lambda r: r["timing"].update(n_clips=0), "cover pack"),
])
def test_malformed_predictions_are_errors(full_pack: tuple[list[Row], dict[str, Row]],
                                         change: Any, match: str) -> None:
    gold, clips = full_pack
    run = run_for(gold, clips)
    change(run)
    with pytest.raises(ValueError, match=match):
        evaluate_arm(run, gold, clips)


def test_delivery_intensity_extra_pairs_c11_and_show_slices() -> None:
    gold = [
        gold_row("c11", "anger", intensity=1, delivery=["face_only", "firm"]),
        gold_row("loud", "anger", intensity=3, delivery=["shout"]),
        gold_row("sad", "sad", delivery=["voice_break"]),
        gold_row("rare", "weary"),
        gold_row("neutral", "neutral"),
    ]
    clips = {g["gid"]: clip(g["gid"], bucket="keyword_free") for g in gold}
    clips["c11"].update(bucket="same_words_pairs", pair_id="p")
    clips["loud"].update(bucket="same_words_pairs", pair_id="p", show="Death Note")
    run = run_for(gold, clips)
    run["predictions"]["c11"] = label("anger", intensity=2, tags=["shout"])
    run["predictions"]["loud"] = label("anger", intensity=3)
    run["predictions"]["sad"] = label("neutral")
    result = evaluate_arm(run, gold, clips)
    metrics = result["metrics"]["all"]
    assert metrics["intensity"]["n"] == 3
    assert metrics["intensity"]["mae"] == pytest.approx(1 / 3)
    assert metrics["delivery"]["tags"] == list(SCORED_TAGS)
    assert metrics["delivery"]["tp"] == 0
    assert metrics["delivery"]["fp"] == 1 and metrics["delivery"]["fn"] == 3
    assert metrics["anger_shout"]["quiet_pred_shout"] == 1
    assert metrics["anger_shout"]["loud_pred_not_shout"] == 1
    assert metrics["extra_recall"]["pooled"]["recall"] == 1
    assert metrics["keyword_free"]["exact_soft"]["n"] == 2
    assert metrics["keyword_free"]["binary"]["recall"] == .5
    assert result["c11_face_only"] == {"present": True, "gold": True, "predicted": False}
    assert result["same_words_pairs"]["n"] == 1 and result["same_words_pairs"]["matched"] == 0
    assert result["per_show"]["Death Note [JA]"]["n"] == 1
    assert next(r for r in result["per_clip"] if r["gid"] == "c11")["errors"] == ["intensity", "delivery"]
    run["predictions"]["c11"] = label("anger", intensity=1)
    assert evaluate_arm(run, gold, clips)["same_words_pairs"]["matched"] == 1
    clips["loud"]["excluded"] = True
    assert evaluate_arm(run, gold, clips)["same_words_pairs"]["n"] == 0


def test_pairs_all_dev_eval_exclude_whole_cross_split_groups() -> None:
    gold, clips = [], {}
    for pair, splits in (("dev_pair", ["dev", "dev"]), ("eval_pair", ["eval", "eval"]),
                         ("cross", ["dev", "dev", "eval"])):
        for i, split in enumerate(splits):
            gid = f"{pair}_{i}"
            gold.append(gold_row(gid, "neutral" if i == 0 else "anger"))
            clips[gid] = clip(gid, split, bucket="same_words_pairs", pair_id=pair)
    result = evaluate_arm(run_for(gold, clips), gold, clips)
    for split, n in (("all", 3), ("dev", 1), ("eval", 1)):
        pairs = result["metrics"][split]["same_words_pairs"]
        assert pairs["n"] == pairs["fully_labeled"] == pairs["matched"] == n
        if split != "all":
            assert all(clips[g]["split"] == split for p in pairs["details"] for g in p["gids"])
    assert result["same_words_pairs"] == result["metrics"]["all"]["same_words_pairs"]
    assert "Пары одинаковых слов [dev]" in render_report([result])


def test_neutral_intensity_none_zero_equivalent_in_pairs_and_errors() -> None:
    gold = [gold_row("a", "neutral"), gold_row("b", "anger"),
            gold_row("c", "neutral"), gold_row("d", "neutral", intensity=0)]
    clips = {g["gid"]: clip(g["gid"], bucket="same_words_pairs", pair_id="p" if i < 2 else "q")
             for i, g in enumerate(gold)}
    run = run_for(gold, clips)
    run["predictions"]["a"]["intensity"] = 0
    run["predictions"]["c"]["intensity"] = 0
    result = evaluate_arm(run, gold, clips)
    assert result["same_words_pairs"]["n"] == result["same_words_pairs"]["matched"] == 1
    assert all(not row["errors"] for row in result["per_clip"])
    q = next(p for p in result["same_words_pairs"]["details"] if p["pair_id"] == "q")
    assert q["gold_contrast"] is False and q["predicted_contrast"] is False


def test_unknown_is_not_a_binary_emotion_true_positive() -> None:
    gold = [gold_row("emotion", "sad"), gold_row("neutral", "neutral")]
    clips = {g["gid"]: clip(g["gid"], bucket="keyword_free") for g in gold}
    run = run_for(gold, clips)
    for gid in clips:
        run["predictions"][gid] = label("unknown")
    metrics = evaluate_arm(run, gold, clips)["metrics"]["all"]
    binary = metrics["binary_emotion"]
    assert (binary["tp"], binary["fp"], binary["fn"]) == (0, 1, 1)
    assert binary["unknown"] == 2
    assert binary["unknown_on_emotional"] == binary["unknown_on_neutral"] == 1
    assert binary["recall"] == binary["precision"] == binary["f1"] == 0
    assert metrics["keyword_free"]["binary"]["recall"] == 0
    assert metrics["nine_class"]["strict_accuracy"] == metrics["nine_class"]["soft_accuracy"] == 0
    assert metrics["neutral"]["false_alarms"] == 1


def test_direct_null_unscored_gold_and_hybrid_fit_use_identical_subset() -> None:
    valid = gold_row("valid", "sad")
    gold = [valid, {**gold_row("incomplete", "neutral"), "complete": False, "core": None},
            {**gold_row("unclear", "neutral"), "unclear": True, "core": None},
            {**gold_row("explicit", "neutral"), "non_speech": True, "core": None},
            {**gold_row("clip_nonspeech", "neutral"), "core": None},
            {**gold_row("c14", "neutral"), "complete": False, "core": None}]
    clips = {g["gid"]: clip(g["gid"], "dev") for g in gold}
    clips["clip_nonspeech"]["non_speech"] = True
    first, second = run_for([valid], clips), run_for([valid], clips, "llm")
    before = copy.deepcopy(gold)
    result = evaluate_arm(first, gold, clips)
    assert result["metrics"]["all"]["n"] == result["metrics"]["dev"]["n"] == 1
    assert sum(not row["excluded"] for row in result["per_clip"]) == 1
    hybrid = simulate_hybrid(first, second, gold, clips)
    assert hybrid["hybrid"]["fit_n"] == hybrid["metrics"]["dev"]["n"] == 1
    assert gold == before


def test_producer_finalize_signed_native_adv_and_extra_raw_fields() -> None:
    # Read-only producer compatibility: pure CPU math/finalisation, no adapters/models.
    from research.emotion_bench_run import finalize_prediction, map_acoustic_emotion

    gold, clips = [gold_row("one", "sad")], {"one": clip("one")}
    output = map_acoustic_emotion(-.25, 1.5, 2.25, {"speech": 1.0})
    output["native_scores"] = {"native_signed": -4.0, "native_scale": 10.0}
    prediction = finalize_prediction(clips["one"], output, latency_ms=3.0)
    prediction["raw"]["model_specific"] = {"arbitrary": [-10, 12]}
    assert tuple(prediction["raw"][k] for k in ("arousal", "dominance", "valence")) == (-.25, 1.5, 2.25)
    run = run_for(gold, clips)
    # Exercise the serialized producer contract rather than numpy values.
    run["predictions"]["one"] = json.loads(json.dumps(prediction))
    before = copy.deepcopy(run)
    assert evaluate_arm(run, gold, clips)["metrics"]["all"]["n"] == 1
    assert run == before
    run["predictions"]["one"]["raw"]["valence"] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        evaluate_arm(run, gold, clips)


def test_model_family_uses_ids_not_text_modality() -> None:
    assert model_family({"model_id": "Qwen/Qwen2-Audio-7B-Instruct", "uses_text": False}) == "llm"
    assert model_family({"model_id": "MERaLiON/MERaLiON-2-3B", "uses_text": False}) == "llm"
    assert model_family({"model_id": "iic/emotion2vec_plus_large", "uses_text": True}) == "fast"
    assert model_family({"model_id": "unknown", "uses_text": True}) == "unknown"
    assert model_family({"model_id": "unknown", "model_family": "llm"}) == "llm"
    assert model_family({"model_id": "google/gemma-4-E2B-it"}) == "llm"
    assert model_family({"model_id": "StarJiaxing/R1-Omni-0.5B"}) == "llm"
    assert model_family({"model_id": "FunAudioLLM/SenseVoiceSmall"}) == "fast"


def test_hybrid_dev_only_threshold_no_eval_leakage() -> None:
    gold = [gold_row("dev", "sad"), gold_row("dev_neutral", "neutral"), gold_row("eval", "anger")]
    clips = {"dev": clip("dev", "dev"), "dev_neutral": clip("dev_neutral", "dev"), "eval": clip("eval")}
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    first["predictions"]["dev"] = label("neutral")
    first["predictions"]["dev"]["confidence"] = .4
    first["predictions"]["dev_neutral"]["confidence"] = .8
    first["predictions"]["eval"] = label("neutral")
    first["predictions"]["eval"]["confidence"] = .95
    before = copy.deepcopy((first, second, gold, clips))
    result = simulate_hybrid(first, second, gold, clips)
    assert result["hybrid"]["tau"] == math_next(.4)
    assert result["hybrid"]["routing"]["dev"] == {"n": 2, "routed": 1, "fraction": .5}
    assert result["hybrid"]["routing"]["eval"]["routed"] == 0
    assert result["hybrid"]["candidates"] == [0, math_next(.4), math_next(.8), 1]
    assert (first, second, gold, clips) == before
    gold[-1]["core"] = "joy"
    first["predictions"]["eval"]["confidence"] = .01
    second["predictions"]["eval"] = label("disgust")
    changed = simulate_hybrid(first, second, gold, clips)
    assert changed["hybrid"]["tau"] == result["hybrid"]["tau"]
    assert changed["hybrid"]["candidates"] == result["hybrid"]["candidates"]
    assert changed["hybrid"]["routing"]["eval"]["routed"] == 1
    assert changed["metrics"]["eval"]["nine_class"]["accuracy"] == 0


def math_next(value: float) -> float:
    import math
    return math.nextafter(value, math.inf)


def test_hybrid_routing_acoustics_ast_guards_cost_and_agreement() -> None:
    gids = ("strong", "uncertain", "zf0", "zrms", "pitch", "ast", "music", "noise", "stable", "unrated")
    gold = [gold_row(gid, "sad") for gid in gids if gid != "unrated"]
    clips = {gid: clip(gid) for gid in gids}
    clips["unrated"].update(excluded=True, exclusion_reason="unrated")
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    for gid in gids:
        first["predictions"][gid] = label("neutral")
    first["predictions"]["strong"] = label("anger")
    first["predictions"]["uncertain"]["confidence"] = .499
    clips["zf0"]["baseline"] = {"z_f0": -1.3}
    clips["zrms"]["baseline"] = {"z_rms": 1.3}
    clips["pitch"]["acoustics"] = {"pitch_range_st": 8}
    first["predictions"]["ast"]["raw"]["events"] = {"laugh": .15}
    first["predictions"]["unrated"]["raw"]["events"] = {"sigh": .2}
    for gid in ("music", "noise"):
        first["predictions"][gid] = label("anger")
        first["predictions"][gid]["guard"] = [gid]
        first["predictions"][gid]["raw"]["events"] = {"cry": 1}
    first["predictions"]["music"]["raw"]["nonspeech"] = True
    first["timing"]["extrapolated_1200_s"] = 100
    second["timing"]["extrapolated_1200_s"] = 200
    first["memory"]["peak_vram_mb"], second["memory"]["peak_vram_mb"] = 4000, 6000
    result = simulate_hybrid(first, second, gold, clips)
    hybrid = result["hybrid"]
    assert hybrid["tau"] == .5 and hybrid["fallback"]
    assert hybrid["routing"]["all"] == {"n": 10, "routed": 8, "fraction": .8}
    assert hybrid["routing"]["dev"]["fraction"] is None
    assert hybrid["reasons_by_gid"]["zf0"] == ["acoustic_disagreement"]
    assert hybrid["reasons_by_gid"]["ast"] == ["ast_event"]
    assert hybrid["reasons_by_gid"]["music"] == []
    assert result["timing"]["extrapolated_1200_s"] == pytest.approx(21.6)
    assert result["timing"]["mean_ms"] == 18
    assert result["memory"]["peak_vram_mb"] == 6000
    assert result["memory"]["sequential_max_mb"] == 6000
    assert result["gates"]["fits_6gb_coresident"] is None
    assert result["gates"]["gate_determinism"] is False
    assert result["determinism"]["exact_label_match_rate"] is None
    assert result["determinism"]["exact_final_match_rate"] is None
    assert result["determinism"]["conditional_label_match_rate"] == 1
    assert result["determinism"]["conditional_final_match_rate"] == 1
    assert result["determinism"]["joint_repeats_measured"] is False
    assert result["determinism"]["runs_compared"] == 0
    assert result["determinism"]["upstream_runs_compared"] == 2
    assert result["determinism"]["gate_basis"] == "observed_joint_repeats_required"
    assert "frozen" in result["determinism"]["simulation_assumption"]
    rows = {r["gid"]: r for r in result["per_clip"]}
    assert rows["music"]["prediction"]["core"] == "neutral"
    assert rows["strong"]["prediction"]["core"] == "sad"
    agreement = simulate_hybrid(first, second, gold, clips, mode="agreement")
    assert agreement["arm_id"] != result["arm_id"]
    assert next(r for r in agreement["per_clip"] if r["gid"] == "strong")["prediction"]["core"] == "neutral"
    # Agreement still accepts matching emotional cores.
    first["predictions"]["strong"] = label("sad")
    agreement = simulate_hybrid(first, second, gold, clips, mode="agreement")
    assert next(r for r in agreement["per_clip"] if r["gid"] == "strong")["prediction"]["core"] == "sad"


@pytest.mark.parametrize("event", ["laugh", "cry", "whisper", "shout", "sigh", "gasp",
                                  "Laughter", "Cry", "Crying", "Breath"])
def test_each_ast_event_threshold_and_low_confidence_guard(event: str) -> None:
    gold, clips = [gold_row("one", "sad")], {"one": clip("one")}
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    first["predictions"]["one"] = label("neutral")
    first["predictions"]["one"]["raw"]["events"] = {event: .149999}
    assert simulate_hybrid(first, second, gold, clips)["hybrid"]["routing"]["all"]["routed"] == 0
    first["predictions"]["one"]["raw"]["events"][event] = .15
    assert simulate_hybrid(first, second, gold, clips)["hybrid"]["routing"]["all"]["routed"] == 1
    first["predictions"]["one"]["guard"] = ["music"]
    first["predictions"]["one"]["confidence"] = .49
    assert simulate_hybrid(first, second, gold, clips)["hybrid"]["routing"]["all"]["routed"] == 1


@pytest.mark.parametrize("confidence", [0.0, .499999, .5, .9])
@pytest.mark.parametrize("tau", [0.0, .5, 1.0])
@pytest.mark.parametrize("guard", ["music", "noise"])
def test_fixed_high_guard_boundary_independent_of_tau_split(
    confidence: float, tau: float, guard: str,
) -> None:
    pred = label("anger")
    pred.update(confidence=confidence, guard=[guard])
    pred["raw"]["events"] = {"music": .70, "speech": .149999}
    dev = _routing(pred, clip("one", "dev"), tau)
    evaluation = _routing(pred, clip("one", "eval"), tau)
    assert dev == evaluation
    assert bool(dev) is (guard != "music")
    if guard != "music":
        assert "non_neutral" in dev


def test_ast_disagreement_is_neutral_only_and_high_guard_neutralizes() -> None:
    pred = label("anger")
    pred["raw"]["events"] = {"cry": 1.0}
    assert _routing(pred, clip("one"), .5) == ["non_neutral"]
    pred = label("neutral")
    pred["raw"]["events"] = {"cry": 1.0}
    assert _routing(pred, clip("one"), .5) == ["ast_event"]
    gold, clips = [gold_row("one", "neutral")], {"one": clip("one")}
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    first["predictions"]["one"] = label("anger")
    first["predictions"]["one"].update(confidence=.5, guard=["music"])
    first["predictions"]["one"]["raw"]["nonspeech"] = True
    result = simulate_hybrid(first, second, gold, clips)
    assert result["hybrid"]["routing"]["all"]["routed"] == 0
    assert result["per_clip"][0]["prediction"]["core"] == "neutral"


@pytest.mark.parametrize(("key", "value"), [
    ("exact_label_match_rate", .9), ("max_score_delta", 1e-4), ("runs_compared", 1),
    ("exact_final_match_rate", .9), ("mismatched_gids", ["dev_1"]),
])
def test_hybrid_cannot_pass_from_nondeterministic_stages(
    full_pack: tuple[list[Row], dict[str, Row]], key: str, value: Any,
) -> None:
    gold, clips = full_pack
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    second["determinism"][key] = value
    result = simulate_hybrid(first, second, gold, clips)
    assert result["gates"]["gate_determinism"] is False
    assert "unavailable" in result["determinism"]["basis"]
    assert result["determinism"]["upstream_prerequisites_exact"] is False
    assert result["determinism"]["conditional_label_match_rate"] is None
    assert result["determinism"]["exact_label_match_rate"] is None


def test_hybrid_ids_do_not_collide() -> None:
    gold, clips = [gold_row("one", "sad")], {"one": clip("one")}
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    first["arm_id"], second["arm_id"] = "a+b", "c"
    a = simulate_hybrid(first, second, gold, clips)
    first["arm_id"], second["arm_id"] = "a", "b+c"
    b = simulate_hybrid(first, second, gold, clips)
    assert a["arm_id"] != b["arm_id"]


def test_ranking_held_out_and_ordered_gates(full_pack: tuple[list[Row], dict[str, Row]]) -> None:
    gold, clips = full_pack
    first = evaluate_arm(run_for(gold, clips), gold, clips)
    second = copy.deepcopy(first)
    second["arm_id"] = "other"
    second["metrics"]["dev"]["five_class"]["soft_macro_f1"] = 0
    second["metrics"]["all"]["five_class"]["soft_macro_f1"] = 0
    second["timing"]["extrapolated_1200_s"] = 10
    assert rank_results([first, second])[0]["arm_id"] == "other"
    second["gates"]["gate_determinism"] = False
    assert rank_results([second, first])[0]["arm_id"] == "fast"
    first["gates"]["gate_vram"] = False
    assert rank_results([second, first])[0]["arm_id"] == "fast"


def test_conditional_stability_cannot_replace_measured_joint_repeats() -> None:
    gold = [gold_row("emotion", "sad"), gold_row("neutral", "neutral")]
    clips = {g["gid"]: clip(g["gid"]) for g in gold}
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    first["predictions"]["emotion"] = label("anger")
    standalone = evaluate_arm(first, gold, clips)
    hybrid = simulate_hybrid(first, second, gold, clips)
    assert standalone["gates"]["gate_determinism"] is True
    assert hybrid["gates"]["gate_determinism"] is False
    assert rank_results([standalone, hybrid])[0]["arm_id"] == standalone["arm_id"]
    assert hybrid["determinism"]["exact_label_match_rate"] is None
    assert hybrid["determinism"]["exact_final_match_rate"] is None
    assert hybrid["determinism"]["conditional_label_match_rate"] == 1
    assert hybrid["determinism"]["conditional_final_match_rate"] == 1
    # Absent prerequisite evidence must not pass the conditional gate.
    missing = copy.deepcopy(first)
    missing["determinism"] = copy.deepcopy(hybrid["determinism"])
    missing["determinism"].pop("upstream_prerequisites_exact")
    assert _gates(missing, hybrid["metrics"]["all"], clips)["gate_determinism"] is False


def test_cli_reports_and_skips_non_runs(tmp_path: Path, capsys: Any) -> None:
    gold = [gold_row("one", "anger", delivery=["tense"])]
    clips = {"one": clip("one"), "c14": clip("c14", non_speech=True, excluded=True)}
    write_pack(tmp_path / "pack", gold, clips)
    runs = tmp_path / "runs"
    runs.mkdir()
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    first["predictions"]["one"] = label("neutral")
    for name, data in (("fast", first), ("llm", second), ("not_run", {"schema": "other/1"})):
        (runs / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    report = tmp_path / "reports" / "compare.md"
    assert main(["--pack", str(tmp_path / "pack"), "--runs-dir", str(runs), "--out", str(report)]) == 0
    assert "Оценено вариантов: 4" in capsys.readouterr().out
    summary = json.loads(report.with_name("benchmark_summary.json").read_text())
    assert len(summary["results"]) == 4
    assert summary["skipped"] == ["not_run.json: не emotion_bench_run/1"]
    hybrids = [result for result in summary["results"] if result["model_family"] == "hybrid"]
    assert len(hybrids) == 2
    for result in hybrids:
        assert result["gates"]["gate_determinism"] is False
        det = result["determinism"]
        assert det["joint_repeats_measured"] is False and det["runs_compared"] == 0
        assert det["exact_label_match_rate"] is det["exact_final_match_rate"] is None
        assert det["conditional_label_match_rate"] == det["conditional_final_match_rate"] == 1
        assert det["upstream_runs_compared"] == 2
        assert det["gate_basis"] == "observed_joint_repeats_required"
    text = report.read_text()
    for expected in ("Сравнение", "Ошибки", "core", "intensity", "delivery", "c14", "Survivor [eval]"):
        assert expected in text
    assert not list(report.parent.glob("*.tmp"))
    assert render_report(summary["results"], summary["skipped"]) == text
    assert "Условный детерминизм симуляции (метки / финальные настройки): 100% / 100%" in text
    assert "повторов этапов (минимум): 2; измеренная проверка пройдена: нет" in text
    assert "Наблюдаемых повторов: 0; совпадение меток Н/Д, финальных настроек Н/Д" in text
    assert "замороженных guards" in text
    second["determinism"]["exact_final_match_rate"] = .9
    (runs / "llm.json").write_text(json.dumps(second), encoding="utf-8")
    assert main(["--pack", str(tmp_path / "pack"), "--runs-dir", str(runs), "--out", str(report)]) == 0
    unstable = json.loads(report.with_name("benchmark_summary.json").read_text())
    for result in unstable["results"]:
        if result["model_family"] == "hybrid":
            assert result["gates"]["gate_determinism"] is False
            assert result["determinism"]["conditional_label_match_rate"] is None
            assert result["determinism"]["exact_label_match_rate"] is None
            assert result["determinism"]["joint_repeats_measured"] is False
    assert "Условный детерминизм симуляции (метки / финальные настройки): Н/Д / Н/Д" in report.read_text()
    del first["predictions"]["c14"]
    (runs / "fast.json").write_text(json.dumps(first))
    assert main(["--pack", str(tmp_path / "pack"), "--runs-dir", str(runs), "--out", str(report)]) == 0
    partial = json.loads(report.with_name("benchmark_summary.json").read_text())
    assert len(partial["results"]) == 1
    assert any("missing predictions: c14" in reason for reason in partial["skipped"])


@pytest.mark.parametrize("mode", ["standalone", "refine", "agreement"])
def test_parse_failed_quality_unknown_preserves_decision(mode: str) -> None:
    gold = [gold_row("neutral", "neutral"), gold_row("emotion", "sad")]
    clips = {g["gid"]: clip(g["gid"], "dev", bucket="false_friends") for g in gold}
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    for run in (first, second):
        for gid in clips:
            run["predictions"][gid] = label("neutral")
            run["predictions"][gid]["confidence"] = .1
            run["predictions"][gid]["raw"]["parse_failed"] = True
    result = (evaluate_arm(first, gold, clips) if mode == "standalone"
              else simulate_hybrid(first, second, gold, clips, mode=mode))
    assert result["parse_failed_count"] == 2
    assert result["parse_failed_rate"] == 1
    metrics = result["metrics"]["all"]
    assert metrics["parse_failed_count"] == 2 and metrics["parse_failed_rate"] == 1
    assert metrics["nine_class"]["strict_correct"] == metrics["nine_class"]["soft_correct"] == 0
    assert metrics["neutral"]["specificity"] == metrics["false_friends"]["specificity"] == 0
    assert metrics["binary_emotion"]["unknown"] == 2
    assert all(row["prediction"]["core"] == "neutral" and row["quality_core"] == "unknown"
               for row in result["per_clip"])
    text = render_report([result])
    assert "| parse_failed_count | parse_failed_rate |" in text
    assert f"| {result['arm_id']} | standalone | 2 | 2 | 1.000 |" in text


@pytest.mark.parametrize("failed_stage", ["stage1", "stage2"])
def test_only_final_chosen_hybrid_parse_failure_counts(failed_stage: str) -> None:
    gold, clips = [gold_row("one", "sad")], {"one": clip("one")}
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    chosen = first if failed_stage == "stage1" else second
    chosen["predictions"]["one"]["raw"]["parse_failed"] = True
    result = simulate_hybrid(first, second, gold, clips)
    assert result["hybrid"]["routing"]["all"]["routed"] == 1
    assert result["parse_failed_count"] == (failed_stage == "stage2")
    assert result["metrics"]["all"]["nine_class"]["strict_correct"] == (failed_stage == "stage1")


@pytest.mark.parametrize("flag", ["whisper", "shout", "parse_failed"])
@pytest.mark.parametrize("core,guard", [("neutral", []), ("anger", ["music"])])
def test_c14_rejects_delivery_and_parse_failures(flag: str, core: str, guard: list[str]) -> None:
    clips = {"c14": clip("c14", non_speech=True, excluded=True)}
    run = run_for([], clips)
    pred = run["predictions"]["c14"] = label(core)
    pred["guard"] = guard
    pred["raw"]["events"] = {"music": 1}
    pred["raw" if flag == "parse_failed" else "final"][flag] = True
    result = evaluate_arm(run, [], clips)
    assert result["gates"]["gate_nonspeech_c14"] is False
    assert result["gates"]["c14_music_evidence"]["c14"]["music_probability"] == 1
    assert "c14_music_evidence" in render_report([result])


def test_tau_invariant_to_adversarial_eval_and_global_latency() -> None:
    gold = [gold_row("dev", "sad"), gold_row("neutral", "neutral"), gold_row("eval", "anger")]
    clips = {"dev": clip("dev", "dev"), "neutral": clip("neutral", "dev"), "eval": clip("eval")}
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    first["predictions"]["dev"] = label("neutral")
    first["predictions"]["dev"]["confidence"] = .4
    first["predictions"]["neutral"]["confidence"] = .8
    for gid in clips:
        second["predictions"][gid]["latency_ms"] = 100
    original = simulate_hybrid(first, second, gold, clips)
    for run in (first, second):
        run["predictions"]["eval"]["latency_ms"] = 1e9
    # Old whole-pack Stage2 cost would make every routed candidate fail speed,
    # incorrectly selecting tau=0 despite better dev quality at nextafter(.4).
    second["timing"].update(extrapolated_1200_s=1e12, mean_ms=1e12)
    changed = simulate_hybrid(first, second, gold, clips)
    assert original["hybrid"]["tau"] == changed["hybrid"]["tau"] == math_next(.4)
    assert original["hybrid"]["selection_key"] == changed["hybrid"]["selection_key"]
    assert original["hybrid"]["dev_timing"] == changed["hybrid"]["dev_timing"]
    assert changed["hybrid"]["dev_timing"]["extrapolated_1200_s"] == 72
    assert original["gates"]["gate_speed"] is True
    assert changed["gates"]["gate_speed"] is False
    assert original["timing"] != changed["timing"]


@pytest.mark.parametrize("music,speech,nonspeech,locked", [
    (.69999, 0, False, False), (.70, .14999, False, True),
    (1, .15, False, False), (0, 1, True, True),
])
@pytest.mark.parametrize("confidence", [0, 1])
def test_music_lock_uses_nonspeech_evidence_not_emotion_confidence(
    music: float, speech: float, nonspeech: bool, locked: bool, confidence: float,
) -> None:
    pred = label("anger")
    pred.update(confidence=confidence, guard=["music"])
    pred["raw"].update(events={"music": music, "speech": speech}, nonspeech=nonspeech)
    assert (_routing(pred, clip("one"), .5) == []) is locked
    pred["guard"] = []
    assert "non_neutral" in _routing(pred, clip("one"), .5)


def test_sensevoice_native_cry_and_bgm_fixture_routes_or_locks() -> None:
    from research.emotion_bench_run import finalize_prediction, parse_sensevoice_tokens

    clips = {"cry": clip("cry"), "bgm": clip("bgm")}
    gold = [gold_row(gid, "sad") for gid in clips]
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    for gid, text in (
        ("cry", "<|en|><|NEUTRAL|><|Speech|><|Cry|>"),
        ("bgm", "<|en|><|NEUTRAL|><|Cry|><|BGM|>"),
    ):
        output = parse_sensevoice_tokens(text)
        first["predictions"][gid] = finalize_prediction(clips[gid], output, latency_ms=10)
        assert first["predictions"][gid]["raw"]["events"]["Cry"] == 1
    result = simulate_hybrid(first, second, gold, clips)
    assert "ast_event" in result["hybrid"]["reasons_by_gid"]["cry"]
    assert result["hybrid"]["reasons_by_gid"]["bgm"] == []
    assert next(row for row in result["per_clip"] if row["gid"] == "bgm")["prediction"]["core"] == "neutral"


@pytest.mark.parametrize("delta,passes", [(0, True), (0.00009999, True), (.0001, False)])
def test_shared_determinism_tolerance_and_mismatch_veto(delta: float, passes: bool) -> None:
    gold, clips = [gold_row("one", "sad")], {"one": clip("one")}
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    second["determinism"]["max_score_delta"] = delta
    assert evaluate_arm(second, gold, clips)["gates"]["gate_determinism"] is passes
    hybrid = simulate_hybrid(first, second, gold, clips)
    assert hybrid["determinism"]["upstream_prerequisites_exact"] is passes
    assert hybrid["gates"]["gate_determinism"] is False  # no observed joint repeats
    second["determinism"]["mismatched_gids"] = ["one"]
    assert evaluate_arm(second, gold, clips)["gates"]["gate_determinism"] is False
    assert simulate_hybrid(first, second, gold, clips)["determinism"]["upstream_prerequisites_exact"] is False


@pytest.mark.parametrize("passed", [True, False, None])
def test_cli_cold_verify_evidence_and_constituents(tmp_path: Path, passed: bool | None) -> None:
    gold, clips = [gold_row("one", "sad")], {"one": clip("one", "dev")}
    write_pack(tmp_path / "pack", gold, clips)
    runs = tmp_path / "runs"
    runs.mkdir()
    for arm in ("fast", "llm"):
        (runs / f"{arm}.json").write_text(json.dumps(run_for(gold, clips, arm)))
    if passed is not None:
        (runs / "llm.cold_verify.json").write_text(json.dumps({"passed": passed, "schema": "cold/1"}))
    report = tmp_path / "report.md"
    assert main(["--pack", str(tmp_path / "pack"), "--runs-dir", str(runs), "--out", str(report)]) == 0
    summary = json.loads(report.with_name("benchmark_summary.json").read_text())
    llm = next(r for r in summary["results"] if r["arm_id"] == "llm")
    status = "pass" if passed is True else "fail" if passed is False else "n/a"
    assert llm["cold_verify"] == status
    assert llm["cold_verify_evidence"]["passed"] is passed
    assert llm["gates"]["gate_determinism"] is (passed is not False)
    for hybrid in (r for r in summary["results"] if r.get("hybrid")):
        evidence = hybrid["determinism"]["constituents"]["llm"]
        assert evidence["cold_verify"] == status
        assert evidence["cold_verify_evidence"]["passed"] is passed
        assert evidence["gate_determinism"] is (passed is not False)
        assert hybrid["gates"]["gate_determinism"] is False
    assert f"cold_verify: {status}" in report.read_text()
    assert not summary["skipped"]


def test_cpu_resource_gates_and_reserved_sequential_memory() -> None:
    gold, clips = [gold_row("one", "sad")], {"one": clip("one")}
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    for run, peak in ((first, 3000), (second, 4000)):
        run["memory"].update(device="cpu", peak_vram_reserved_mb=peak)
    result = evaluate_arm(first, gold, clips)
    for gate in ("gate_vram", "gate_speed"):
        assert result["gates"][gate] == "n/a"
    for gate in ("under_240s", "fits_6gb_coresident"):
        assert result["gates"][gate] is None
    hybrid = simulate_hybrid(first, second, gold, clips)
    assert hybrid["memory"]["sequential_max_mb"] == 1000
    assert hybrid["memory"]["peak_vram_reserved_mb"] == 4000
    assert hybrid["gates"]["gate_vram"] == hybrid["gates"]["gate_speed"] == "n/a"
    text = render_report([result, hybrid])
    assert "sequential_max_mb: 1000.0" in text
    assert "peak_vram_reserved_mb: 4000" in text
    assert "/n/a/n/a/" in text
    from research.emotion_bench_eval import _gate_key
    unavailable = {**result["gates"], "gate_vram": None, "gate_speed": None}
    assert _gate_key(result["gates"]) == _gate_key(unavailable)
    assert _gate_key(result["gates"]) < _gate_key({**result["gates"], "gate_vram": False})


@pytest.mark.parametrize("complete,expected_n", [("absent", 0), (False, 0), (True, 1), (None, 0)])
def test_complete_handling_identical_in_loader_evaluator_fit(
    tmp_path: Path, complete: bool | str | None, expected_n: int,
) -> None:
    gold, clips = [gold_row("one", "sad")], {"one": clip("one", "dev")}
    if complete == "absent":
        del gold[0]["complete"]
    else:
        gold[0]["complete"] = complete
    write_pack(tmp_path / "pack", gold, clips)
    loaded, loaded_clips = load_gold_and_clips(tmp_path / "pack")
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    assert len(loaded) == expected_n
    assert evaluate_arm(first, gold, clips)["metrics"]["all"]["n"] == expected_n
    assert evaluate_arm(first, loaded, loaded_clips)["metrics"]["all"]["n"] == expected_n
    assert simulate_hybrid(first, second, gold, clips)["hybrid"]["fit_n"] == expected_n


def test_soft_recall_cannot_credit_neutral_alt_for_emotional_gold_and_pairs_diagnostic() -> None:
    gold = [gold_row("a", "sad", alt="neutral"), gold_row("b", "anger")]
    clips = {gid: clip(gid, split, bucket="same_words_pairs", pair_id="pair")
             for gid, split in (("a", "dev"), ("b", "eval"))}
    run = run_for(gold, clips)
    run["predictions"]["a"] = label("neutral")
    # Move a to the keyword-free slice for the soft recall check.
    keyword_clips = copy.deepcopy(clips)
    keyword_clips["a"]["bucket"] = "keyword_free"
    assert evaluate_arm(run, gold, keyword_clips)["metrics"]["all"]["keyword_free"]["exact_soft"]["recall"] == 0
    result = evaluate_arm(run, gold, clips)
    for split in ("dev", "eval"):
        pairs = result["metrics"][split]["same_words_pairs"]
        assert pairs["n"] == 0 and pairs["cross_split_excluded"] == ["pair"]
        assert pairs["diagnostic_only"] is True
        assert "Cross-split" in pairs["scope_note"]
    assert result["same_words_pairs"]["diagnostic_only"] is True
    assert "Пары — только диагностика" in render_report([result])


def test_cli_selects_one_hybrid_on_dev_before_eval_and_labels_exploration(
    tmp_path: Path, monkeypatch: Any,
) -> None:
    import research.emotion_bench_eval as evaluator

    gold = [gold_row("dev", "sad"), gold_row("eval", "anger")]
    clips = {"dev": clip("dev", "dev"), "eval": clip("eval")}
    write_pack(tmp_path / "pack", gold, clips)
    runs = tmp_path / "runs"
    runs.mkdir()
    first = run_for(gold, clips)
    for gid in clips:
        first["predictions"][gid] = label("anger")
    dev_best, eval_best = run_for(gold, clips, "dev_best"), run_for(gold, clips, "eval_best")
    dev_best["predictions"]["eval"] = label("sad")
    eval_best["predictions"]["dev"] = label("anger")
    for run in (first, dev_best, eval_best):
        (runs / f"{run['arm_id']}.json").write_text(json.dumps(run))
    partial = copy.deepcopy(first)
    partial["arm_id"] = "partial"
    del partial["predictions"]["dev"]
    (runs / "partial.json").write_text(json.dumps(partial))
    fitted = []
    fit_original, eval_original = evaluator._fit_hybrid, evaluator._evaluate_hybrid

    def fit_spy(*args: Any, **kwargs: Any) -> Row:
        fit = fit_original(*args, **kwargs)
        fitted.append(fit)
        return fit

    def eval_spy(*args: Any, **kwargs: Any) -> Row:
        assert len(fitted) == 4  # both modes x both Stage2 arms fitted before held-out scoring
        return eval_original(*args, **kwargs)

    monkeypatch.setattr(evaluator, "_fit_hybrid", fit_spy)
    monkeypatch.setattr(evaluator, "_evaluate_hybrid", eval_spy)
    report = tmp_path / "report.md"
    args = ["--pack", str(tmp_path / "pack"), "--runs-dir", str(runs), "--out", str(report)]
    assert main(args) == 0
    summary = json.loads(report.with_name("benchmark_summary.json").read_text())
    hybrids = [r for r in summary["results"] if r.get("hybrid")]
    selected = [r for r in hybrids if r["selection_status"] == "dev-selected"]
    assert len(selected) == 1
    assert selected[0]["hybrid"]["stage2"] == "dev_best"
    assert selected[0]["hybrid"]["mode"] == "refine"
    assert selected[0]["metrics"]["eval"]["nine_class"]["soft_accuracy"] == 0
    exploratory = [r for r in hybrids if r["selection_status"] == "exploratory"]
    assert len(exploratory) == 3
    assert any(r["metrics"]["eval"]["nine_class"]["soft_accuracy"] == 1 for r in exploratory)
    assert all(r["arm_id"] not in summary["ranking"] for r in exploratory)
    assert summary["hybrid_selection"]["selected"] == selected[0]["arm_id"]
    assert any("partial.json: partial run; missing predictions: dev" == s for s in summary["skipped"])
    text = report.read_text()
    assert "Статус: dev-selected." in text and text.count("Статус: exploratory.") == 3
    assert "FAR all" in text and "eval soft F1" in text and "n=4" in text
    # Reversing held-out quality and huge held-out timings must not change the chosen configuration.
    fitted.clear()
    dev_best["predictions"]["eval"] = label("anger")
    eval_best["predictions"]["eval"] = label("sad")
    dev_best["predictions"]["eval"]["latency_ms"] = 1e9
    for run in (dev_best, eval_best):
        (runs / f"{run['arm_id']}.json").write_text(json.dumps(run))
    assert main(args) == 0
    changed = json.loads(report.with_name("benchmark_summary.json").read_text())
    assert changed["hybrid_selection"]["selected"] == summary["hybrid_selection"]["selected"]
    # Aggregate VRAM/determinism may include eval evidence, so neither can enter the dev key.
    fitted.clear()
    old_keys = {r["arm_id"]: r["hybrid"]["selection_key"] for r in changed["results"] if r.get("hybrid")}
    dev_best["memory"]["peak_vram_mb"] = 1e9
    dev_best["determinism"]["exact_final_match_rate"] = .5
    eval_best["memory"]["peak_vram_mb"] = 1
    for run in (dev_best, eval_best):
        (runs / f"{run['arm_id']}.json").write_text(json.dumps(run))
    assert main(args) == 0
    resources_changed = json.loads(report.with_name("benchmark_summary.json").read_text())
    assert resources_changed["hybrid_selection"]["selected"] == summary["hybrid_selection"]["selected"]
    for result in (r for r in resources_changed["results"] if r.get("hybrid")):
        assert result["hybrid"]["selection_key"] == old_keys[result["arm_id"]]
        assert result["hybrid"]["dev_gates"]["gate_vram"] == "n/a"
        assert result["hybrid"]["dev_gates"]["gate_determinism"] == "n/a"
    assert "не используются в dev-ключе выбора" in report.read_text()


@pytest.mark.parametrize("nonspeech,locked", [(None, False), (False, False), (1, True), ("yes", True)])
def test_music_missing_speech_does_not_lock_without_truthy_nonspeech(
    nonspeech: Any, locked: bool,
) -> None:
    pred = label("anger")
    pred["guard"] = ["music"]
    pred["raw"].update(events={"music": 1}, nonspeech=nonspeech)
    assert (_routing(pred, clip("one"), .5) == []) is locked


def test_eval_timing_summarizes_frozen_predictions_without_rerouting(monkeypatch: Any) -> None:
    import research.emotion_bench_eval as evaluator

    gold = [gold_row("dev", "sad"), gold_row("eval", "anger"), gold_row("eval_neutral", "neutral")]
    clips = {g["gid"]: clip(g["gid"], "dev" if g["gid"] == "dev" else "eval") for g in gold}
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    for gid, confidence, latency in (("dev", .4, 10), ("eval", .1, 20), ("eval_neutral", .9, 30)):
        first["predictions"][gid] = label("neutral")
        first["predictions"][gid].update(confidence=confidence, latency_ms=latency)
        second["predictions"][gid]["latency_ms"] = latency * 10
    fit = evaluator._fit_hybrid(first, second, gold, clips, "refine")
    calls = []
    routing = evaluator._routing

    def routing_spy(pred: Row, item: Row, tau: float) -> list[str]:
        calls.append(item["gid"])
        return routing(pred, item, tau)

    monkeypatch.setattr(evaluator, "_routing", routing_spy)
    result = evaluator._evaluate_hybrid(first, second, gold, clips, fit)
    assert sorted(calls) == sorted(clips)  # exactly one final routing pass, no split rerouting
    assert result["timing_by_split"]["dev"] == fit["dev_timing"]
    assert result["timing_by_split"]["all"] == result["timing"]
    timing = result["timing_by_split"]["eval"]
    assert timing["n_clips"] == 2
    assert timing["mean_ms"] == timing["p50_ms"] == 125
    assert timing["p95_ms"] == pytest.approx(210.5)
    assert timing["total_warm_s"] == .25 and timing["extrapolated_1200_s"] == 150
    assert result["timing"]["extrapolated_1200_s"] == 144
    text = render_report([result])
    assert "| eval | 2 | 125.000 | 125.000 | 210.500 | 0.250 | 150.000 |" in text
    assert "без повторной маршрутизации" in text


@pytest.mark.parametrize("known_stage", ["fast", "llm"])
def test_partial_reserved_vram_reports_known_stage_not_complete_max(known_stage: str) -> None:
    gold, clips = [gold_row("one", "sad")], {"one": clip("one")}
    first, second = run_for(gold, clips), run_for(gold, clips, "llm")
    known = first if known_stage == "fast" else second
    known["memory"]["peak_vram_reserved_mb"] = 2345
    result = simulate_hybrid(first, second, gold, clips)
    memory = result["memory"]
    assert "peak_vram_reserved_mb" not in memory
    assert memory["reserved_vram_evidence"] == "partial"
    assert memory["peak_vram_reserved_mb_by_stage"][known_stage] == 2345
    assert list(memory["peak_vram_reserved_mb_by_stage"].values()).count(None) == 1
    text = render_report([result])
    assert f"'{known_stage}': 2345" in text
    assert "reserved_vram_evidence: partial" in text
    assert "Максимум указан только при наличии обоих измерений" in text


def test_parse_failure_markdown_table_covers_exploratory_and_distinguishes_denominators() -> None:
    gold = [gold_row("one", "sad")]
    clips = {"one": clip("one"), "c14": clip("c14", non_speech=True, excluded=True)}
    run = run_for(gold, clips)
    run["predictions"]["c14"]["raw"]["parse_failed"] = True
    result = evaluate_arm(run, gold, clips)
    exploratory = copy.deepcopy(result)
    exploratory.update(arm_id="exploratory", selection_status="exploratory")
    text = render_report([result, exploratory])
    assert "| fast | standalone | 2 | 1 | 0.500 |" in text
    assert "| exploratory | exploratory | 2 | 1 | 0.500 |" in text
    assert result["parse_failed_n"] == 2 and result["metrics"]["all"]["n"] == 1
    assert result["metrics"]["all"]["parse_failed_count"] == 0
    assert "| all | 1 | 0 / 0.000 |" in text
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("| Неречевая запись"):
            assert lines[index - 1].startswith("| Пары одинаковых слов [eval]")
            assert lines[index + 1] == ""
            assert lines[index + 2].startswith("c14_music_evidence")


def test_cli_only_partial_runs_still_writes_skipped_summary(tmp_path: Path) -> None:
    gold, clips = [gold_row("one", "sad")], {"one": clip("one")}
    write_pack(tmp_path / "pack", gold, clips)
    runs = tmp_path / "runs"
    runs.mkdir()
    for arm in ("fast", "llm"):
        run = run_for(gold, clips, arm)
        del run["predictions"]["one"]
        (runs / f"{arm}.json").write_text(json.dumps(run))
    report = tmp_path / "report.md"
    assert main(["--pack", str(tmp_path / "pack"), "--runs-dir", str(runs), "--out", str(report)]) == 0
    summary = json.loads(report.with_name("benchmark_summary.json").read_text())
    assert summary["results"] == summary["ranking"] == []
    assert summary["hybrid_selection"]["selected"] is None
    assert summary["skipped"] == [
        "fast.json: partial run; missing predictions: one",
        "llm.json: partial run; missing predictions: one",
    ]
    assert "## Пропущенные файлы" in report.read_text()
    assert all(reason in report.read_text() for reason in summary["skipped"])
