"""Parsers, mappers, guard policy, determinism harness and the run document contract (no models loaded)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from research import emotion_bench_run as ebr
from research.emotion_taxonomy import CORE_EMOTIONS, DELIVERY_TAGS

RATE = 16_000

_REAL_ENABLE = ebr.enable_determinism


# ---------------------------------------------------------------------------------------------------------------
# fixtures


@pytest.fixture(autouse=True)
def _no_global_determinism(monkeypatch: pytest.MonkeyPatch) -> None:
    """``main`` would switch torch to deterministic kernels for the whole test session."""
    monkeypatch.setattr(ebr, "enable_determinism", lambda seed=0: None)


def _clip(gid: str, cue: int = 1, **extra: Any) -> dict[str, Any]:
    clip = {"gid": gid, "cue": cue, "text": "Okay, fine.", "previous_text": "Prev.", "next_text": "Next.",
            "base_guards": [], "baseline": {"z_rms": 0.5, "z_f0": None}, "show": "Survivor", "family": "survivor",
            "target": f"/nonexistent/{gid}/clip_target.wav", "context": f"/nonexistent/{gid}/clip_context.wav",
            "frames": {"start": "", "mid": "", "end": ""}, "target_window": {"start_s": 1.0, "end_s": 2.0}}
    clip.update(extra)
    return clip


class FakeAdapter(ebr.EmotionAdapter):
    """Deterministic table of outputs; ``flaky`` changes chosen clips after the first pass."""

    def __init__(self, outputs: Mapping[str, ebr.ModelOutput], flaky: Mapping[str, ebr.ModelOutput] | None = None
                 ) -> None:
        super().__init__(ebr.ArmSpec("fake", "fake/model", "FakeAdapter"), device="cpu")
        self.outputs, self.flaky = outputs, flaky or {}
        self.calls: dict[str, int] = {}
        self.loaded = 0

    def load(self) -> None:
        self.loaded += 1

    def predict(self, clip: Mapping[str, Any]) -> ebr.ModelOutput:
        gid = clip["gid"]
        self.calls[gid] = self.calls.get(gid, 0) + 1
        if self.calls[gid] > 1 and gid in self.flaky:
            return dict(self.flaky[gid])  # type: ignore[return-value]
        return dict(self.outputs[gid])  # type: ignore[return-value]


OUTPUTS: dict[str, ebr.ModelOutput] = {
    "c01": {"core": "anger", "intensity": 2, "delivery": ["tense", "shout"], "confidence": 0.8,
            "scores": {"anger": 0.8, "fear": 0.15, "neutral": 0.05}, "raw_output": "core=anger|int=2"},
    "c02": {"core": "neutral", "intensity": None, "delivery": [], "confidence": 0.9,
            "scores": {"neutral": 0.9, "sad": 0.1}},
    "c03": {"core": "joy", "intensity": 1, "delivery": ["laugh"], "confidence": 0.6,
            "events": {"music": 0.9, "speech": 0.05}},
}


def _fake_clock() -> Any:
    state = {"t": 0.0}

    def clock() -> float:
        state["t"] += 0.01
        return state["t"]

    return clock


# ---------------------------------------------------------------------------------------------------------------
# LLM parser


def test_parse_valid_line() -> None:
    out = ebr.parse_llm_emotion_response("core=anger|int=1|del=tense|conf=0.85")
    assert out["core"] == "anger" and out["intensity"] == 1 and out["delivery"] == ["tense"]
    assert out["confidence"] == pytest.approx(0.85) and not out["parse_failed"] and not out["nonspeech"]


def test_parse_multi_tags_canonical_order_and_synonyms() -> None:
    out = ebr.parse_llm_emotion_response("core=fear|int=3|del=shouting, voice_break,whisper|conf=0.7")
    assert out["delivery"] == ["whisper", "shout", "voice_break"]


def test_parse_neutral_zero_intensity() -> None:
    out = ebr.parse_llm_emotion_response("core=neutral|int=0|del=none|conf=0.9")
    assert out["core"] == "neutral" and out["intensity"] is None and out["delivery"] == []


def test_parse_nonspeech_flag() -> None:
    out = ebr.parse_llm_emotion_response("core=neutral|int=0|del=none|nonspeech=1")
    assert out["nonspeech"] is True and out["core"] == "neutral" and not out["parse_failed"]
    assert out["confidence"] == ebr.LLM_DEFAULT_CONFIDENCE


def test_parse_noisy_text_markdown_and_think() -> None:
    text = ("<think>The voice is trembling...</think>\nSure! Here is the answer:\n"
            "```\n**core: Sadness | intensity: 2 | delivery: voice_break | confidence: 72**\n```\nHope that helps.")
    out = ebr.parse_llm_emotion_response(text)
    assert out["core"] == "sad" and out["intensity"] == 2 and out["delivery"] == ["voice_break"]
    assert out["confidence"] == pytest.approx(0.72)
    assert out["raw_output"] == text


def test_parse_invalid_tags_filtered() -> None:
    out = ebr.parse_llm_emotion_response("core=joy|int=2|del=laugh,giddy,sarcastic|conf=0.5")
    assert out["delivery"] == ["laugh", "sarcastic"] and out["invalid_tags"] == ["giddy"]


def test_parse_emotional_core_clamps_intensity() -> None:
    assert ebr.parse_llm_emotion_response("core=anger|int=0|del=none")["intensity"] == 1
    assert ebr.parse_llm_emotion_response("core=anger|int=7|del=none")["intensity"] == 3
    assert ebr.parse_llm_emotion_response("core=anger|del=none")["intensity"] == 1
    assert ebr.parse_llm_emotion_response("core=anger|int=2|conf=1.7")["confidence"] == pytest.approx(0.017)


@pytest.mark.parametrize("text", ["", "I cannot determine that.", "core=banana|int=2", "the emotion is mixed and"
                                  " depends on the context of the scene"])
def test_parse_malformed_falls_back(text: str) -> None:
    out = ebr.parse_llm_emotion_response(text)
    assert out["core"] == "unknown" and out["parse_failed"] is True and out["confidence"] == 0.0
    pred = ebr.finalize_prediction(_clip("x"), out)
    assert pred["guard"] == ["low_confidence"] and pred["core"] == "neutral" and pred["confidence"] == 0.0
    assert pred["raw"]["core"] == "unknown" and pred["raw"]["parse_failed"] is True
    assert pred["final"]["tts_mood"] == "neutral"


def test_parse_failed_flag_overrides_a_valid_core() -> None:
    """An adapter that says parse_failed never gets credit for the core it fell back to."""
    out: ebr.ModelOutput = {"core": "neutral", "confidence": 0.9, "parse_failed": True, "scores": {"sad": 0.4}}
    pred = ebr.finalize_prediction(_clip("x"), out)
    assert pred["raw"]["core"] == "unknown" and pred["raw"]["parse_failed"] is True
    assert pred["guard"] == ["low_confidence"] and pred["confidence"] == 0.0 and pred["alt"] == "sad"
    doc_pred = {"x": pred}
    assert ebr.validate_run_document({"schema": ebr.SCHEMA, "audio_mode": "target", "arm_id": "a",
                                      "model_id": "m", "modalities": ["audio"], "uses_text": False,
                                      "repeat_runs": 1, "memory": {}, "predictions": doc_pred,
                                      "determinism": ebr.compare_runs([doc_pred]),
                                      "timing": ebr.timing_summary([[1.0]], 0.0)}) == []


def test_parse_r1_omni_answer_tag() -> None:
    out = ebr.parse_llm_emotion_response("<think>frowning, loud</think><answer>angry</answer>")
    assert out["core"] == "anger" and out["intensity"] == 1 and not out["parse_failed"]


def test_prompt_contains_rules_and_optional_transcript() -> None:
    clip = _clip("c01")
    bare = ebr.build_llm_user_prompt(clip, with_images=False, with_text=False)
    assert "core=<label>|int=<0-3>|del=<comma_tags_or_none>|conf=<0.0-1.0>" in bare
    assert "nonspeech=1" in bare and "Okay, fine." not in bare
    for core in CORE_EMOTIONS:
        assert core in bare
    for tag in DELIVERY_TAGS:
        assert tag in bare
    full = ebr.build_llm_user_prompt(clip, with_images=True, with_text=True)
    assert "Okay, fine." in full and "frames" in full and "never infer" in full
    assert "NEVER" in ebr.LLM_SYSTEM_PROMPT


# ---------------------------------------------------------------------------------------------------------------
# SenseVoice / emotion2vec / acoustic mappers


def test_sensevoice_angry_over_bgm_is_speech() -> None:
    """FunASR 1.4.29: one event per utterance, so dialogue over music comes as <|BGM|> plus words."""
    out = ebr.parse_sensevoice_tokens("<|en|><|ANGRY|><|BGM|><|woitn|>I am so mad", {"z_rms": 1.5})
    assert out["core"] == "anger" and out["intensity"] == 2 and out["delivery"] == []
    assert not out["nonspeech"] and out["events"]["speech"] == 1.0 and out["events"]["music"] == 1.0
    assert out["events"]["BGM"] == 1.0
    pred = ebr.finalize_prediction(_clip("c01"), out)
    assert pred["guard"] == [] and pred["core"] == "anger"


def test_sensevoice_speech_event() -> None:
    out = ebr.parse_sensevoice_tokens("<|en|><|ANGRY|><|Speech|><|woitn|>get out", {"z_rms": 1.5})
    assert out["core"] == "anger" and out["events"]["speech"] == 1.0 and out["events"]["music"] == 0.0
    assert not out["nonspeech"]


def test_sensevoice_laughter_neutral_is_amusement() -> None:
    out = ebr.parse_sensevoice_tokens("<|en|><|NEUTRAL|><|Laughter|><|woitn|>ha ha")
    assert out["core"] == "amusement" and out["intensity"] == 1 and out["delivery"] == ["laugh"]
    assert out["events"]["laugh"] == 1.0 and out["events"]["Laughter"] == 1.0


def test_sensevoice_happy_laughter_stays_joy() -> None:
    out = ebr.parse_sensevoice_tokens("<|en|><|HAPPY|><|Laughter|><|woitn|>yes")
    assert out["core"] == "joy" and out["delivery"] == ["laugh"]


@pytest.mark.parametrize("tag", ["Cry", "Crying"])
def test_sensevoice_cry_voice_break(tag: str) -> None:
    out = ebr.parse_sensevoice_tokens(f"<|en|><|SAD|><|{tag}|><|woitn|>why would you do that")
    assert out["core"] == "sad" and out["delivery"] == ["voice_break"]
    assert out["events"]["cry"] == 1.0 and out["events"][tag] == 1.0 and out["events"]["speech"] == 1.0
    assert not out["nonspeech"]


def test_sensevoice_breath_is_sigh_key() -> None:
    out = ebr.parse_sensevoice_tokens("<|en|><|NEUTRAL|><|Breath|><|woitn|>okay")
    assert out["events"]["sigh"] == 1.0 and out["events"]["Breath"] == 1.0 and out["delivery"] == ["breath"]


def test_sensevoice_event_keys_match_acoustic_arm() -> None:
    out = ebr.parse_sensevoice_tokens("<|en|><|NEUTRAL|><|Speech|><|woitn|>hi")
    for key in ("laugh", "cry", "sigh", "music", "speech"):
        assert key in out["events"] and key in ebr.AST_EVENT_GROUPS


def test_sensevoice_nospeech_bgm_is_nonspeech_and_guarded() -> None:
    out = ebr.parse_sensevoice_tokens("<|nospeech|><|EMO_UNKNOWN|><|BGM|><|woitn|>")
    assert out["nonspeech"] and out["events"]["music"] == 1.0 and out["events"]["speech"] == 0.0
    pred = ebr.finalize_prediction(_clip("c14"), out)
    assert pred["guard"] == ["music"] and pred["final"]["tts_mood"] == "neutral"
    assert pred["raw"]["nonspeech"] is True and pred["raw"]["parse_failed"] is False


def test_sensevoice_bgm_without_words_is_nonspeech() -> None:
    out = ebr.parse_sensevoice_tokens("<|en|><|NEUTRAL|><|BGM|><|woitn|>  ")
    assert out["nonspeech"] and out["events"]["speech"] == 0.0
    assert ebr.finalize_prediction(_clip("c16"), out)["guard"] == ["music"]


def test_sensevoice_nospeech_without_bgm_is_nonspeech() -> None:
    out = ebr.parse_sensevoice_tokens("<|nospeech|><|EMO_UNKNOWN|><|Event_UNK|><|woitn|>")
    assert out["nonspeech"] and out["events"]["speech"] == 0.0 and out["events"]["music"] == 0.0
    assert ebr.finalize_prediction(_clip("c17"), out)["guard"] == ["music"]


def test_sensevoice_emo_unknown_and_vote() -> None:
    unknown = ebr.parse_sensevoice_tokens("<|en|><|EMO_UNKNOWN|><|Speech|><|woitn|>hm")
    assert unknown["core"] == "neutral" and unknown["confidence"] == ebr.SENSEVOICE_UNKNOWN_CONFIDENCE
    vote = ebr.parse_sensevoice_tokens("<|SAD|><|Speech|>a <|ANGRY|><|Speech|>b <|ANGRY|><|Speech|>c")
    assert vote["core"] == "anger" and vote["scores"]["anger"] == pytest.approx(2 / 3)
    assert ebr.parse_sensevoice_tokens("plain text")["parse_failed"] is True


def test_emotion2vec_mapping() -> None:
    labels = ["生气/angry", "厌恶/disgusted", "恐惧/fearful", "开心/happy", "中立/neutral", "其他/other",
              "难过/sad", "吃惊/surprised", "<unk>"]
    scores = [0.05, 0.0, 0.02, 0.6, 0.2, 0.05, 0.03, 0.03, 0.02]
    out = ebr.map_emotion2vec_scores(labels, scores, baseline={})
    assert out["core"] == "joy" and out["confidence"] == pytest.approx(0.6)
    assert out["intensity"] == 2  # no z-scores: from probability
    assert out["scores"]["neutral"] == pytest.approx(0.27)
    assert set(out["native_scores"]) == {"angry", "disgusted", "fearful", "happy", "neutral", "other", "sad",
                                         "surprised", "<unk>"}
    other = ebr.map_emotion2vec_scores(labels, [0, 0, 0, 0, 0.1, 0.8, 0.05, 0.05, 0])
    assert other["core"] == "neutral" and other["intensity"] is None
    with pytest.raises(ValueError):
        ebr.map_emotion2vec_scores(["angry"], [0.1, 0.2])


def test_ast_grouping_keeps_class_level() -> None:
    events = ebr.group_ast_events({"Whispering": 0.4, "Yell": 0.2, "Screaming": 0.7, "Music": 0.1, "Speech": 0.9})
    assert events["whisper"] == 0.4 and events["shout"] == 0.7 and events["ast:Yell"] == 0.2
    assert events["ast:Screaming"] == 0.7 and events["laugh"] == 0.0 and "ast:Laughter" not in events


def test_acoustic_mapping() -> None:
    quiet = {k: 0.0 for k in ebr.AST_EVENT_GROUPS}
    angry = ebr.map_acoustic_emotion(0.85, 0.75, 0.2, quiet, {"z_rms": 3.0})
    assert angry["core"] == "anger" and angry["intensity"] == 3 and "shout" in angry["delivery"]
    calm = ebr.map_acoustic_emotion(0.5, 0.5, 0.5, quiet)
    assert calm["core"] == "neutral" and calm["intensity"] is None
    laugh = ebr.map_acoustic_emotion(0.5, 0.5, 0.5, {**quiet, "laugh": 0.9})
    assert laugh["core"] == "amusement" and laugh["delivery"] == ["laugh"]
    assert sum(laugh["scores"].values()) == pytest.approx(1.0)
    assert ebr.map_acoustic_emotion(None, None, None, quiet)["core"] == "neutral"


def test_intensity_from_baseline() -> None:
    assert ebr.intensity_from_baseline({"z_rms": 0.2, "z_f0": None}) == 1
    assert ebr.intensity_from_baseline({"z_rms": 0.2, "z_f0": 2.0}) == 2
    assert ebr.intensity_from_baseline({"z_rms": 4.0}) == 3
    assert ebr.intensity_from_baseline(None, fallback_prob=0.95) == 3
    assert ebr.intensity_from_baseline(None) == 1


# ---------------------------------------------------------------------------------------------------------------
# guard policy


def test_finalize_keeps_base_guards_in_raw_only() -> None:
    clip = _clip("c02", base_guards=["overlap", "too_short"])
    pred = ebr.finalize_prediction(clip, OUTPUTS["c01"])
    assert pred["core"] == "anger" and pred["guard"] == [] and pred["final"]["tts_mood"] == "angry"
    assert pred["raw"]["base_guards"] == ["overlap", "too_short"] and pred["alt"] is None  # fear .15 < .20
    guarded = ebr.finalize_prediction(clip, OUTPUTS["c01"], apply_base_guards=True)
    assert guarded["guard"] == ["overlap", "too_short"] and guarded["core"] == "neutral"
    assert guarded["raw"]["core"] == "anger" and guarded["raw"]["intensity"] == 2


def test_finalize_low_confidence_and_music() -> None:
    low = ebr.finalize_prediction(_clip("x"), OUTPUTS["c03"] | {"events": {}}, min_confidence=0.7)
    assert low["guard"] == ["low_confidence"] and low["final"]["tts_mood"] == "neutral"
    music = ebr.finalize_prediction(_clip("x"), OUTPUTS["c03"])
    assert music["guard"] == ["music"] and music["raw"]["core"] == "joy" and music["raw"]["nonspeech"]


def test_finalize_sanitizes_bad_output() -> None:
    pred = ebr.finalize_prediction(_clip("x"), {"core": "rage", "intensity": 9, "delivery": ["bogus", "firm"],
                                                "confidence": math.nan, "scores": {"bogus": 2.0, "sad": 1.5}})
    assert pred["core"] == "neutral" and pred["raw"]["parse_failed"] and pred["confidence"] == 0.0
    assert pred["raw"]["core"] == "unknown" and pred["guard"] == ["low_confidence"]
    assert pred["raw"]["delivery"] == ["firm"] and pred["delivery"] == []
    assert pred["raw"]["scores"] == {"sad": 1.0} and pred["alt"] == "sad"
    emo = ebr.finalize_prediction(_clip("x"), {"core": "sad", "intensity": 9, "confidence": 2})
    assert emo["intensity"] == 3 and emo["confidence"] == 1.0


# ---------------------------------------------------------------------------------------------------------------
# repeat harness


def test_repeats_deterministic() -> None:
    clips = [_clip(g, cue=i) for i, g in enumerate(OUTPUTS)]
    adapter = FakeAdapter(OUTPUTS)
    result = ebr.run_arm_with_repeats(adapter, clips, repeats=3, clock=_fake_clock())
    det = result["determinism"]
    assert det == {"runs_compared": 3, "exact_label_match_rate": 1.0, "exact_final_match_rate": 1.0,
                   "exact_discrete_match_rate": 1.0, "max_score_delta": 0.0, "mismatched_gids": []}
    assert adapter.loaded == 1 and all(n == 3 for n in adapter.calls.values())
    timing = result["timing"]
    assert timing["n_clips"] == 3 and timing["mean_ms"] == pytest.approx(10.0)
    assert timing["total_warm_s"] == pytest.approx(0.03)
    assert timing["extrapolated_1200_s"] == pytest.approx(12.0) and timing["cues_per_s"] == pytest.approx(100.0)
    assert timing["cold_load_s"] == pytest.approx(0.01)
    assert result["memory"] == {"peak_vram_mb": 0.0, "peak_vram_reserved_mb": 0.0, "device": "cpu"}
    assert result["predictions"]["c01"]["latency_ms"] == pytest.approx(10.0)


def test_repeats_flaky_score_drift_only() -> None:
    drift = dict(OUTPUTS["c01"]) | {"scores": {"anger": 0.75, "fear": 0.2, "neutral": 0.05}}
    adapter = FakeAdapter(OUTPUTS, flaky={"c01": drift})
    det = ebr.run_arm_with_repeats(adapter, [_clip(g) for g in OUTPUTS], repeats=3,
                                   clock=_fake_clock())["determinism"]
    assert det["exact_label_match_rate"] == 1.0 and det["exact_final_match_rate"] == 1.0
    assert det["max_score_delta"] == pytest.approx(0.05) and det["mismatched_gids"] == ["c01"]


def test_repeats_flaky_label_drift() -> None:
    flip = {"core": "sad", "intensity": 1, "delivery": [], "confidence": 0.9, "scores": {"neutral": 0.1, "sad": 0.9}}
    adapter = FakeAdapter(OUTPUTS, flaky={"c02": flip})
    det = ebr.run_arm_with_repeats(adapter, [_clip(g) for g in OUTPUTS], repeats=2,
                                   clock=_fake_clock())["determinism"]
    assert det["runs_compared"] == 2 and det["mismatched_gids"] == ["c02"]
    assert det["exact_label_match_rate"] == pytest.approx(2 / 3)
    assert det["exact_final_match_rate"] == pytest.approx(2 / 3)
    assert det["max_score_delta"] == pytest.approx(0.8)


_BASE_C04: ebr.ModelOutput = {"core": "sad", "intensity": 2, "delivery": [], "confidence": 0.8,
                               "scores": {"sad": 0.6, "fear": 0.3, "neutral": 0.1}}


@pytest.mark.parametrize("flip", [
    {"confidence": 0.3},  # guard drift: low_confidence only on the later pass (min_confidence 0.5)
    {"scores": {"sad": 0.6, "weary": 0.3, "neutral": 0.1}},  # alt drift with the same values
    {"events": {"music": 0.9, "speech": 0.05}, "confidence": 0.8},  # nonspeech drift
    {"scores": {"sad": 0.6, "fear": 0.3, "neutral": 0.1, "joy": 0.0}},  # score key set drift
    {"parse_failed": True},  # parse failure drift
], ids=["guard", "alt", "nonspeech", "score_keys", "parse_failed"])
def test_repeats_catch_discrete_drift(flip: dict[str, Any]) -> None:
    flaky = dict(_BASE_C04) | flip
    adapter = FakeAdapter({"c04": _BASE_C04}, flaky={"c04": flaky})  # type: ignore[dict-item]
    det = ebr.run_arm_with_repeats(adapter, [_clip("c04")], repeats=2, min_confidence=0.5,
                                   clock=_fake_clock())["determinism"]
    assert det["mismatched_gids"] == ["c04"] and det["exact_discrete_match_rate"] == 0.0


def test_repeats_single_pass_uses_it_for_timing() -> None:
    result = ebr.run_arm_with_repeats(FakeAdapter(OUTPUTS), [_clip("c01")], repeats=1, clock=_fake_clock())
    assert result["determinism"]["runs_compared"] == 1 and result["timing"]["n_clips"] == 1
    with pytest.raises(ValueError):
        ebr.run_arm_with_repeats(FakeAdapter(OUTPUTS), [_clip("c01")], repeats=0)


def test_compare_runs_missing_clip() -> None:
    pred = ebr.finalize_prediction(_clip("a"), OUTPUTS["c01"])
    report = ebr.compare_runs([{"a": pred}, {}])
    assert report["mismatched_gids"] == ["a"] and report["max_score_delta"] is None


# ---------------------------------------------------------------------------------------------------------------
# registry, documents, CLI


def test_registry_specs() -> None:
    expected = {"cached_acoustic", "sensevoice_target", "sensevoice_context", "emotion2vec_large",
                "emotion2vec_base", "gemma4_e2b_audio", "gemma4_e2b_av", "gemma4_e2b_av_text",
                "voxtral_mini_3b_audio", "voxtral_mini_3b_audio_text", "qwen25_omni_7b_audio", "qwen25_omni_7b_av",
                "qwen25_omni_7b_av_text", "qwen25_omni_7b_av_logit", "qwen25_omni_7b_av_logit_2step",
                "qwen25_omni_7b_av_fastgen", "qwen2_audio_dpo", "qwen2_audio_stock", "r1_omni_05b",
                "qwen25_omni_7b_audio_logit", "qwen25_omni_7b_audio_logit_sink", "qwen25_omni_7b_av_logit_sink",
                "qwen25_omni_7b_audio_logit_sink_ctx", "meralion_ser_v1", *WAVE8_ARMS, *WAVE9_ARMS,
                *WAVE10A_ARMS}
    assert set(ebr.ARM_REGISTRY) == expected
    for spec in ebr.ARM_REGISTRY.values():
        assert spec.adapter in ebr.ADAPTERS and spec.audio_mode in ebr.AUDIO_MODES
        assert spec.uses_text == ("text" in spec.modalities)
        assert isinstance(ebr.make_adapter(spec.arm_id, "cpu"), ebr.ADAPTERS[spec.adapter])
    assert ebr.ARM_REGISTRY["sensevoice_context"].audio_mode == "context"
    assert ebr.ARM_REGISTRY["r1_omni_05b"].audio_mode == "context"  # reads clip_video, which has context audio
    assert ebr.ARM_REGISTRY["qwen2_audio_dpo"].options.get("pclm") is True
    assert not ebr.ARM_REGISTRY["qwen2_audio_stock"].options.get("pclm")
    logit = ebr.ARM_REGISTRY["qwen25_omni_7b_av_logit"].options
    assert logit["logit_mode"] is True and logit["max_image_side"] == 336 and not logit.get("two_step_delivery")
    assert ebr.ARM_REGISTRY["qwen25_omni_7b_av_logit_2step"].options["two_step_delivery"] is True
    fastgen = ebr.ARM_REGISTRY["qwen25_omni_7b_av_fastgen"].options
    assert fastgen["stop_on_newline"] is True and fastgen["max_image_side"] == 336 and not fastgen.get("logit_mode")
    for arm in ("qwen25_omni_7b_audio", "qwen25_omni_7b_av", "qwen25_omni_7b_av_text"):
        assert not ebr.ARM_REGISTRY[arm].options  # the original Qwen-Omni arms keep their old behaviour
    with pytest.raises(KeyError):
        ebr.make_adapter("nope", "cpu")


def test_enable_determinism_sets_env(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setenv("PYTHONHASHSEED", "x")
    before = torch.are_deterministic_algorithms_enabled()
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", torch.backends.cudnn.deterministic)
    try:
        _REAL_ENABLE(7)
        assert os.environ["PYTHONHASHSEED"] == "7"
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
        assert torch.are_deterministic_algorithms_enabled()
        first = np.random.rand()
        _REAL_ENABLE(7)
        assert np.random.rand() == first
    finally:
        torch.use_deterministic_algorithms(before)


def test_greedy_config_clears_sampling() -> None:
    class Cfg:
        do_sample, temperature, top_p, top_k, num_beams, max_new_tokens = True, 0.7, 0.9, 50, 4, 512

    class Model:
        generation_config = Cfg()

    cfg = ebr.greedy_config(Model())
    assert (cfg.do_sample, cfg.temperature, cfg.top_p, cfg.top_k, cfg.num_beams, cfg.max_new_tokens) == (
        False, None, None, None, 1, 48)
    assert Model.generation_config.temperature == 0.7  # copy, not mutated


def test_r1_omni_needs_cuda_and_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("R1_OMNI_REPO", raising=False)
    monkeypatch.setitem(__import__("sys").modules, "humanomni", None)
    with pytest.raises(RuntimeError, match="R1-Omni needs CUDA"):
        ebr.make_adapter("r1_omni_05b", "cpu").load()
    with pytest.raises(RuntimeError, match="R1-Omni loader unavailable"):
        ebr.make_adapter("r1_omni_05b", "cuda").load()


def test_qwen2_audio_dpo_fails_closed_without_pclm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The DPO arm must never load stock Qwen2AudioForConditionalGeneration (it drops the PCLM weights)."""
    monkeypatch.delenv("PCLM_REPO", raising=False)
    monkeypatch.delenv("PCLM_MODEL_CLASS", raising=False)
    with pytest.raises(RuntimeError, match="PCLM"):
        ebr.make_adapter("qwen2_audio_dpo", "cuda").load()
    monkeypatch.setenv("PCLM_REPO", str(tmp_path / "missing"))
    monkeypatch.setenv("PCLM_MODEL_CLASS", "pclm_model:PCLM")
    with pytest.raises(RuntimeError, match="not a folder"):
        ebr.make_adapter("qwen2_audio_dpo", "cuda").load()
    monkeypatch.setenv("PCLM_REPO", str(tmp_path))
    monkeypatch.setenv("PCLM_MODEL_CLASS", "no_such_pclm_module_xyz:PCLM")
    with pytest.raises(RuntimeError, match="cannot import"):
        ebr.make_adapter("qwen2_audio_dpo", "cuda").load()


def test_pclm_weight_check() -> None:
    assert ebr.has_pclm_weights(["model.layers.0.w", "pclm.encoder.weight"])
    assert ebr.has_pclm_weights(["thinker.sound_mid_mm_projectors.0.weight"])
    assert not ebr.has_pclm_weights(["audio_tower.layers.0.w", "language_model.foo_pclm.w"])


def test_4bit_keeps_encoders_full_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ebr.Qwen2AudioAdapter.bnb_skip_modules == ("audio_tower", "multi_modal_projector")
    assert ebr.QwenOmniAdapter.bnb_skip_modules == ("audio_tower", "visual", "multi_modal_projector")
    transformers = pytest.importorskip("transformers")
    seen: dict[str, Any] = {}

    class FakeBnb:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

    monkeypatch.setattr(transformers, "BitsAndBytesConfig", FakeBnb)
    monkeypatch.setitem(__import__("sys").modules, "bitsandbytes", object())
    ebr.make_adapter("qwen2_audio_stock", "cuda")._bnb_4bit()
    assert seen["llm_int8_skip_modules"] == ["audio_tower", "multi_modal_projector"] and seen["load_in_4bit"]
    ebr.make_adapter("qwen25_omni_7b_av", "cuda")._bnb_4bit()
    assert seen["llm_int8_skip_modules"] == ["audio_tower", "visual", "multi_modal_projector"]


def test_resolve_device_never_falls_back_silently(monkeypatch: pytest.MonkeyPatch) -> None:
    class NoCuda:
        class cuda:  # noqa: N801 - mimics torch.cuda
            @staticmethod
            def is_available() -> bool:
                return False

    monkeypatch.setattr(ebr, "_torch", lambda: NoCuda)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        ebr.resolve_device("cuda")
    assert ebr.resolve_device("cuda", allow_cpu_fallback=True) == "cpu"
    assert ebr.resolve_device("cpu") == "cpu"
    assert ebr.main(["--arms", "cached_acoustic", "--device", "cuda"]) == 2


def test_model_revision() -> None:
    adapter = FakeAdapter(OUTPUTS)
    assert ebr.model_revision(adapter) is None

    class Cfg:
        _commit_hash = "abc123"

    class M:
        config = Cfg()

    adapter._model = M()  # type: ignore[attr-defined]
    assert ebr.model_revision(adapter) == "abc123"


def _write_pack(tmp_path: Path, n: int = 3) -> Path:
    clips = []
    rng = np.random.default_rng(0)
    for i in range(n):
        gid = f"c{i + 1:02d}"
        media = tmp_path / "media" / gid
        media.mkdir(parents=True)
        sf.write(media / "clip_target.wav", (rng.standard_normal(16000) * 0.01).astype(np.float32), 16000)
        clips.append(_clip(gid, cue=100 + i, target=f"media/{gid}/clip_target.wav",
                           context=f"media/{gid}/clip_context.wav",
                           base_guards=["too_short"] if i == 0 else []))
    path = tmp_path / "clips.json"
    path.write_text(json.dumps({"schema": "emotion_clips/1", "clips": clips}), encoding="utf-8")
    return path


def test_load_clips_resolves_relative_and_wav(tmp_path: Path) -> None:
    clips = ebr.load_clips(_write_pack(tmp_path))
    assert Path(clips[0]["target"]).is_absolute() and Path(clips[0]["target"]).exists()
    audio = ebr.load_wav(ebr.clip_audio_path(clips[0], "target"))
    assert audio.dtype == np.float32 and audio.shape == (16000,)
    with pytest.raises(ValueError):
        ebr.clip_audio_path(clips[0], "both")
    assert [c["gid"] for c in ebr.select_clips(clips, ["c03", "c01"], None)] == ["c03", "c01"]
    assert len(ebr.select_clips(clips, None, 2)) == 2


def _register_fake(monkeypatch: pytest.MonkeyPatch) -> None:
    class PackFake(FakeAdapter):
        def __init__(self, spec: ebr.ArmSpec, device: str) -> None:
            super().__init__({"c01": OUTPUTS["c01"], "c02": OUTPUTS["c02"], "c03": OUTPUTS["c03"]})
            self.spec, self.device = spec, device

        def predict(self, clip: Mapping[str, Any]) -> ebr.ModelOutput:
            assert ebr.load_wav(ebr.clip_audio_path(clip, self.spec.audio_mode)).size == 16000
            return super().predict(clip)

    monkeypatch.setitem(ebr.ADAPTERS, "PackFake", PackFake)
    monkeypatch.setitem(ebr.ARM_REGISTRY, "fake_arm", ebr.ArmSpec("fake_arm", "fake/model", "PackFake"))


def test_end_to_end_document(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                             capsys: pytest.CaptureFixture[str]) -> None:
    _register_fake(monkeypatch)
    clips_path = _write_pack(tmp_path)
    out_dir = tmp_path / "runs"
    code = ebr.main(["--clips", str(clips_path), "--arms", "fake_arm", "--out-dir", str(out_dir), "--repeats", "3",
                     "--device", "cpu"])
    assert code == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["arm_id"] == "fake_arm" and summary["label_match"] == 1.0 and summary["n_clips"] == 3
    doc = json.loads((out_dir / "fake_arm.json").read_text(encoding="utf-8"))
    assert ebr.validate_run_document(doc) == []
    assert doc["schema"] == "emotion_bench_run/1" and doc["repeat_runs"] == 3
    assert doc["modalities"] == ["audio"] and doc["audio_mode"] == "target" and doc["uses_text"] is False
    assert set(doc["predictions"]) == {"c01", "c02", "c03"}
    first = doc["predictions"]["c01"]
    assert first["cue"] == 100 and first["core"] == "anger" and first["guard"] == []
    assert first["raw"]["base_guards"] == ["too_short"]
    assert set(first["final"]) == {"tts_mood", "strength", "whisper", "shout"}
    for key in ("core", "scores", "events", "arousal", "dominance", "valence", "raw_output"):
        assert key in first["raw"]
    assert doc["predictions"]["c03"]["guard"] == ["music"]
    settings = doc["settings"]
    assert settings["gids"] == ["c01", "c02", "c03"]
    assert settings["clips_sha256"] == ebr.file_sha256(clips_path) and len(settings["clips_sha256"]) == 64
    assert settings["python_executable"] == __import__("sys").executable
    assert settings["python_prefix"] == __import__("sys").prefix
    assert (settings["device"], settings["repeats"], settings["min_confidence"], settings["apply_base_guards"],
            settings["seed"]) == ("cpu", 3, 0.0, False, 0)
    assert "model_revision" in settings and settings["env"] == "emo_det_env"
    assert doc["memory"]["device"] == "cpu" and doc["memory"]["peak_vram_reserved_mb"] == 0.0

    # existing valid run is skipped, --overwrite reruns
    mtime = (out_dir / "fake_arm.json").stat().st_mtime_ns
    assert ebr.main(["--clips", str(clips_path), "--arms", "fake_arm", "--out-dir", str(out_dir),
                     "--device", "cpu", "--repeats", "3"]) == 0
    assert "skipped" in capsys.readouterr().out and (out_dir / "fake_arm.json").stat().st_mtime_ns == mtime
    # a different clip selection is not "the same run"
    assert ebr.main(["--clips", str(clips_path), "--arms", "fake_arm", "--out-dir", str(out_dir), "--limit", "2",
                     "--device", "cpu", "--repeats", "1"]) == 0
    assert len(json.loads((out_dir / "fake_arm.json").read_text())["predictions"]) == 2


def _saved_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any]]:
    _register_fake(monkeypatch)
    clips_path = _write_pack(tmp_path)
    clips = ebr.load_clips(clips_path)
    doc = ebr.run_arm("fake_arm", clips, out_dir=tmp_path / "runs", device="cpu", repeats=2, min_confidence=0.0,
                      apply_base_guards=False, overwrite=True, seed=0, clips_path=str(clips_path))
    assert doc is not None
    return tmp_path / "runs" / "fake_arm.json", dict(doc["settings"])


@pytest.mark.parametrize("change", [
    {"apply_base_guards": True}, {"repeats": 3}, {"seed": 1}, {"device": "cuda"}, {"min_confidence": 0.4},
    {"clips_sha256": "0" * 64}, {"gids": ["c01", "c02"]}, {"prompt_sha256": "a" * 64},
    {"spec_options": {"max_image_side": 336}},
], ids=["guards", "repeats", "seed", "device", "min_confidence", "clips_sha", "gids", "prompt_sha", "spec_options"])
def test_existing_run_rejects_changed_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               change: dict[str, Any]) -> None:
    path, settings = _saved_settings(tmp_path, monkeypatch)
    versions = ebr._versions()
    assert ebr.existing_run_ok(path, settings, versions, "fake/model")
    assert not ebr.existing_run_ok(path, settings | change, versions, "fake/model")


def test_existing_run_rejects_other_versions_and_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, settings = _saved_settings(tmp_path, monkeypatch)
    assert not ebr.existing_run_ok(path, settings, ebr._versions() | {"torch": "0.0"}, "fake/model")
    assert not ebr.existing_run_ok(path, settings, ebr._versions(), "other/model")
    doc = json.loads(path.read_text())
    del doc["settings"]["clips_sha256"]  # an old document without the new settings is never reused
    path.write_text(json.dumps(doc))
    assert not ebr.existing_run_ok(path, settings, ebr._versions(), "fake/model")


def test_main_reruns_on_changed_guard_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    _register_fake(monkeypatch)
    clips_path = _write_pack(tmp_path)
    base = ["--clips", str(clips_path), "--arms", "fake_arm", "--out-dir", str(tmp_path / "runs"), "--device",
            "cpu", "--repeats", "1"]
    assert ebr.main(base) == 0
    capsys.readouterr()
    assert ebr.main(base + ["--apply-base-guards"]) == 0
    assert "skipped" not in capsys.readouterr().out
    doc = json.loads((tmp_path / "runs" / "fake_arm.json").read_text())
    assert doc["settings"]["apply_base_guards"] is True and doc["predictions"]["c01"]["guard"] == ["too_short"]


def test_seed_reset_before_each_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _register_fake(monkeypatch)
    monkeypatch.setitem(ebr.ARM_REGISTRY, "fake_arm2", ebr.ArmSpec("fake_arm2", "fake/model", "PackFake"))
    calls: list[tuple[str, int]] = []
    real_make = ebr.make_adapter
    monkeypatch.setattr(ebr, "enable_determinism", lambda seed=0: calls.append(("seed", seed)))
    monkeypatch.setattr(ebr, "make_adapter", lambda arm, dev: (calls.append(("make", 0)), real_make(arm, dev))[1])
    assert ebr.main(["--clips", str(_write_pack(tmp_path)), "--arms", "fake_arm", "fake_arm2", "--out-dir",
                     str(tmp_path / "runs"), "--device", "cpu", "--repeats", "1", "--seed", "5"]) == 0
    assert calls == [("seed", 5), ("make", 0), ("seed", 5), ("make", 0)]


def test_validate_detects_broken_document(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _register_fake(monkeypatch)
    clips_path = _write_pack(tmp_path)
    clips = ebr.load_clips(clips_path)
    doc = ebr.run_arm("fake_arm", clips, out_dir=tmp_path / "runs", device="cpu", repeats=1, min_confidence=0.0,
                      apply_base_guards=False, overwrite=True, seed=0, clips_path=str(clips_path))
    assert doc is not None and ebr.validate_run_document(doc) == []
    broken = json.loads(json.dumps(doc))
    broken["predictions"]["c01"]["final"]["tts_mood"] = "happy"
    del broken["predictions"]["c02"]["raw"]["events"]
    broken["timing"].pop("p95_ms")
    errors = ebr.validate_run_document(broken)
    assert "timing.p95_ms" in errors
    assert any(e.startswith("c01:") for e in errors) and any(e.startswith("c02:") for e in errors)


def test_main_rejects_unknown_arm_and_lists(capsys: pytest.CaptureFixture[str]) -> None:
    assert ebr.main(["--arms", "nope"]) == 2
    assert ebr.main(["--list-arms"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert {line["arm_id"] for line in lines} == set(ebr.ARM_REGISTRY)


def test_main_reports_failed_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                 capsys: pytest.CaptureFixture[str]) -> None:
    class Broken(ebr.EmotionAdapter):
        def load(self) -> None:
            raise RuntimeError("no weights")

    monkeypatch.setitem(ebr.ADAPTERS, "Broken", Broken)
    monkeypatch.setitem(ebr.ARM_REGISTRY, "broken", ebr.ArmSpec("broken", "x/y", "Broken"))
    code = ebr.main(["--clips", str(_write_pack(tmp_path)), "--arms", "broken", "--out-dir", str(tmp_path / "r"),
                     "--device", "cpu"])
    assert code == 1 and "no weights" in capsys.readouterr().out
    assert not (tmp_path / "r" / "broken.json").exists()


def test_cold_verify_with_injected_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _register_fake(monkeypatch)
    clips_path = _write_pack(tmp_path)
    out_dir = tmp_path / "runs"
    assert ebr.main(["--clips", str(clips_path), "--arms", "fake_arm", "--out-dir", str(out_dir), "--device",
                     "cpu", "--repeats", "2"]) == 0
    seen: dict[str, Any] = {}

    def runner(cmd: list[str], env: Mapping[str, str]) -> int:
        seen["cmd"], seen["env"] = cmd, env
        args = cmd[cmd.index("research.emotion_bench_run") + 1:]
        return ebr.main(args)  # same process stands in for the fresh one

    report = ebr.cold_verify("fake_arm", out_dir=out_dir, clips_path=str(clips_path), runner=runner)
    assert report["passed"] and report["mismatched_gids"] == [] and report["max_score_delta"] == 0.0
    assert report["device_match"] and report["versions_match"] and report["clips_match"]
    assert "--gids" in seen["cmd"] and seen["env"]["PYTHONHASHSEED"] == "0"
    assert seen["cmd"][seen["cmd"].index("--device") + 1] == "cpu"  # from the saved memory.device
    assert seen["cmd"][0] == __import__("sys").executable
    assert (out_dir / "fake_arm.cold_verify.json").exists()

    def drifting(cmd: list[str], env: Mapping[str, str]) -> int:
        code = runner(cmd, env)
        out = Path(cmd[cmd.index("--out-dir") + 1]) / "fake_arm.json"
        doc = json.loads(out.read_text())
        doc["predictions"]["c02"]["raw"]["scores"]["neutral"] = 0.8
        out.write_text(json.dumps(doc))
        return code

    bad = ebr.cold_verify("fake_arm", out_dir=out_dir, clips_path=str(clips_path), runner=drifting)
    assert not bad["passed"] and bad["mismatched_gids"] == ["c02"]
    assert bad["max_score_delta"] == pytest.approx(0.1)


def test_cold_verify_uses_saved_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _register_fake(monkeypatch)
    clips_path = _write_pack(tmp_path)
    out_dir = tmp_path / "runs"
    assert ebr.main(["--clips", str(clips_path), "--arms", "fake_arm", "--out-dir", str(out_dir), "--device",
                     "cpu", "--repeats", "1"]) == 0
    path = out_dir / "fake_arm.json"
    doc = json.loads(path.read_text())
    doc["memory"]["device"] = "cuda"
    path.write_text(json.dumps(doc))
    seen: list[str] = []

    def runner(cmd: list[str], env: Mapping[str, str]) -> int:
        seen.extend(cmd)
        return 1

    with pytest.raises(RuntimeError, match="exit code 1"):
        ebr.cold_verify("fake_arm", out_dir=out_dir, clips_path=str(clips_path), device="cpu", runner=runner)
    assert seen[seen.index("--device") + 1] == "cuda"


@pytest.mark.parametrize("field", ["device", "versions", "clips_sha256"])
def test_compare_run_documents_fails_on_environment_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           field: str) -> None:
    path, _ = _saved_settings(tmp_path, monkeypatch)
    saved = json.loads(path.read_text())
    assert ebr.compare_run_documents(saved, saved)["passed"]
    fresh = json.loads(json.dumps(saved))
    if field == "device":
        fresh["memory"]["device"] = "cuda"
    elif field == "versions":
        fresh["versions"]["torch"] = "0.0"
    else:
        fresh["settings"]["clips_sha256"] = "f" * 64
    report = ebr.compare_run_documents(saved, fresh)
    assert not report["passed"] and report["mismatched_gids"] == []


def test_real_pack_schema_if_present() -> None:
    path = ebr.REPO_ROOT / ebr.DEFAULT_CLIPS
    if not path.exists():
        pytest.skip("phase1 pack not present")
    clips = ebr.load_clips(path)
    assert clips and all({"gid", "cue", "target", "context", "frames", "baseline", "base_guards"} <= set(c)
                         for c in clips)
    pred = ebr.finalize_prediction(clips[0], OUTPUTS["c01"])
    assert pred["cue"] == int(clips[0]["cue"]) and pred["raw"]["base_guards"] == clips[0]["base_guards"]


# ---------------------------------------------------------------------------------------------------------------
# Qwen2.5-Omni fast arms: digit logit scoring, one-line stop, two-step delivery


def _digit_logits(**by_digit: float) -> list[float]:
    """Ten logits, 0.0 except the given ``d<digit>=value`` entries."""
    logits = [0.0] * 10
    for key, value in by_digit.items():
        logits[int(key[1:])] = value
    return logits


def test_logit_digits_cover_nonspeech_and_cores() -> None:
    assert ebr.LOGIT_DIGIT_LABELS == ("nonspeech", *CORE_EMOTIONS)
    for digit, label in enumerate(ebr.LOGIT_DIGIT_LABELS):
        assert f"{digit}={label} " in ebr.LOGIT_TASK_PROMPT
    assert ebr.LOGIT_TASK_PROMPT.endswith("Reply with ONLY one digit 0-9.")


def test_logit_distribution_emotion() -> None:
    baseline = {"z_rms": 2.5}
    out = ebr.parse_logit_emotion_distribution(_digit_logits(d3=6.0, d1=4.0), baseline)
    assert out["core"] == "anger" and not out["nonspeech"] and not out["parse_failed"]
    assert set(out["scores"]) == set(CORE_EMOTIONS)
    assert math.isclose(sum(out["scores"].values()), 1.0, rel_tol=1e-9)
    assert out["confidence"] == pytest.approx(max(out["scores"].values()))
    assert out["intensity"] == 3 and out["intensity"] == ebr.intensity_from_baseline(baseline, out["confidence"])
    assert out["raw_output"].startswith("digit=3|p_nonspeech=")
    assert "music" not in out["events"]
    assert out["events"]["nonspeech"] + out["events"]["speech"] == pytest.approx(1.0)
    pred = ebr.finalize_prediction({"cue": 1}, out)
    assert pred["raw"]["core"] == "anger" and not pred["raw"]["parse_failed"] and not pred["raw"]["nonspeech"]


def test_logit_distribution_neutral_has_no_intensity() -> None:
    out = ebr.parse_logit_emotion_distribution(_digit_logits(d1=5.0))
    assert out["core"] == "neutral" and out["intensity"] is None and not out["nonspeech"]
    assert out["raw_output"].startswith("digit=1|")


def test_logit_distribution_nonspeech_digit_zero() -> None:
    out = ebr.parse_logit_emotion_distribution(_digit_logits(d0=8.0, d5=1.0))
    assert out["nonspeech"] is True and out["core"] == "neutral" and out["intensity"] is None
    assert "music" not in out["events"]
    assert out["scores"] == {} and out["confidence"] == pytest.approx(out["events"]["nonspeech"])
    assert out["raw_output"].startswith("digit=0|p_nonspeech=")
    pred = ebr.finalize_prediction({"cue": 1}, out)
    assert pred["guard"] == ["music"] and pred["raw"]["nonspeech"]


def test_logit_distribution_nonspeech_threshold_without_argmax() -> None:
    # p0 ~= 0.40 while joy (p5 ~= 0.44) is the argmax: a lower threshold still calls it non-speech
    out = ebr.parse_logit_emotion_distribution(_digit_logits(d0=3.0, d5=3.1), nonspeech_min=0.35)
    assert out["nonspeech"] is True
    assert ebr.parse_logit_emotion_distribution(_digit_logits(d0=3.0, d5=3.1))["core"] == "joy"
    out = ebr.parse_logit_emotion_distribution(_digit_logits(d0=4.0, d5=5.0))
    assert out["core"] == "joy" and not out["nonspeech"]


def test_logit_distribution_alt_runner_up() -> None:
    out = ebr.parse_logit_emotion_distribution(_digit_logits(d5=3.0, d6=2.8))
    assert out["core"] == "joy" and out["alt"] == "surprise"
    assert ebr.finalize_prediction({"cue": 1}, out)["alt"] == "surprise"
    clear = ebr.parse_logit_emotion_distribution(_digit_logits(d5=9.0))
    assert clear["alt"] is None  # runner-up below ALT_MIN_SCORE


def test_logit_distribution_tie_break_is_lowest_digit() -> None:
    out = ebr.parse_logit_emotion_distribution(_digit_logits(d2=4.0, d4=4.0))
    assert out["core"] == "sad" and out["alt"] == "fear"
    again = ebr.parse_logit_emotion_distribution(_digit_logits(d4=4.0, d2=4.0))
    assert again == out


@pytest.mark.parametrize("logits", [[1.0] * 9, [0.0] * 9 + [float("nan")]])
def test_logit_distribution_bad_input_fails_parse(logits: list[float]) -> None:
    out = ebr.parse_logit_emotion_distribution(logits)
    assert out["parse_failed"] and out["core"] == "unknown"


def test_parse_delivery_step() -> None:
    assert ebr.parse_delivery_step("int=3|del=shout, tense") == (3, ["shout", "tense"], [])
    assert ebr.parse_delivery_step("int=5|del=none") == (3, [], [])
    assert ebr.parse_delivery_step("del=whisper") == (None, ["whisper"], [])
    assert ebr.parse_delivery_step("int=2\ndel=shout") == (2, [], [])  # ignores extra lines after newline
    assert ebr.parse_delivery_step("I think the speaker is angry") is None


def test_load_frames_keys_and_resize(tmp_path: Path) -> None:
    image_mod = pytest.importorskip("PIL.Image")
    paths = {}
    for key in ("start", "mid", "end"):
        paths[key] = str(tmp_path / f"{key}.png")
        image_mod.new("RGB", (1280, 720)).save(paths[key])
    clip = {"frames": paths}
    full = ebr.load_frames(clip)
    assert len(full) == 3 and full[0].size == (1280, 720)
    small = ebr.load_frames(clip, ("mid",), 336)
    assert len(small) == 1 and small[0].size == (336, 189)
    with pytest.raises(TypeError, match="not str"):
        ebr.load_frames(clip, "mid")


class _FakeTokenizer:
    VOCAB = {"<|im_end|>": 151645, "\n": 198, "\n\n": 271, " \n": 715, **{str(d): 15 + d for d in range(10)}}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.VOCAB[text]] if text in self.VOCAB else [1, 2]

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.VOCAB.get(token, -1)


class _FakeProcessor:
    def __init__(self, lines: list[str]) -> None:
        self.tokenizer = _FakeTokenizer()
        self.lines = lines

    def batch_decode(self, ids: Any, skip_special_tokens: bool = True) -> list[str]:
        return [self.lines.pop(0)]


def _fake_qwen(arm_id: str, monkeypatch: pytest.MonkeyPatch, *, lines: list[str] | None = None,
               logits10: list[float] | None = None) -> tuple[ebr.QwenOmniAdapter, list[Any], list[str | None]]:
    """A QwenOmniAdapter with a fake model: records generation configs and the prompts it was encoded with."""
    torch = pytest.importorskip("torch")
    configs: list[Any] = []
    prompts: list[str | None] = []

    class Cfg:
        do_sample, temperature, top_p, top_k, num_beams, max_new_tokens, eos_token_id = True, 0.7, 0.9, 5, 1, 8, None

    class Model:
        generation_config = Cfg()
        dtype = None
        device = "cpu"
        forward_kwargs: list[dict[str, Any]] = []

        def __init__(self) -> None:
            self.forward_kwargs = []

        def generate(self, input_ids: Any, generation_config: Any, **_: Any) -> Any:
            configs.append(generation_config)
            return torch.cat([input_ids, torch.tensor([[7, 8]])], dim=1)

        def __call__(self, input_ids: Any, **kwargs: Any) -> Any:
            self.forward_kwargs.append(dict(kwargs))
            logits = torch.zeros((1, input_ids.shape[1], 200))
            for digit, value in enumerate(logits10 or [0.0] * 10):
                logits[0, -1, 15 + digit] = value
            return type("Out", (), {"logits": logits})()

    adapter = ebr.make_adapter(arm_id, "cpu")
    assert isinstance(adapter, ebr.QwenOmniAdapter)
    adapter.model, adapter.processor = Model(), _FakeProcessor(list(lines or []))

    def encode(clip: Mapping[str, Any], prompt: str | None = None) -> dict[str, Any]:
        prompts.append(prompt)
        return {"input_ids": torch.tensor([[1, 2, 3]])}

    monkeypatch.setattr(adapter, "_encode", encode)
    return adapter, configs, prompts


def test_stop_on_newline_sets_eos_and_short_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, configs, _ = _fake_qwen("qwen25_omni_7b_av_fastgen", monkeypatch,
                                     lines=["core=anger|int=2|del=tense|conf=0.8\n\ncore=joy|int=3|del=shout"])
    out = adapter.predict({"cue": 1})
    assert out["core"] == "anger" and out["intensity"] == 2 and out["delivery"] == ["tense"]
    (cfg,) = configs
    assert cfg.eos_token_id == [151645, 198, 271, 715]
    assert cfg.max_new_tokens == ebr.STOP_ON_NEWLINE_MAX_NEW_TOKENS == 40
    assert cfg.do_sample is False and cfg.temperature is None
    assert adapter.model.generation_config.eos_token_id is None  # a copy, the model is untouched


def test_default_qwen_arm_keeps_old_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, configs, _ = _fake_qwen("qwen25_omni_7b_av", monkeypatch, lines=["core=joy|int=1|del=none|conf=0.6"])
    assert adapter.predict({"cue": 1})["core"] == "joy"
    assert configs[0].eos_token_id is None and configs[0].max_new_tokens == ebr.MAX_NEW_TOKENS
    assert "core=<label>" in adapter._prompt({"cue": 1})


def test_logit_mode_single_forward_no_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, configs, _ = _fake_qwen("qwen25_omni_7b_av_logit", monkeypatch, logits10=_digit_logits(d7=6.0))
    out = adapter.predict({"cue": 1})
    assert out["core"] == "disgust" and configs == []
    assert adapter.model.forward_kwargs == [{"use_cache": False}]
    assert ebr.LOGIT_TASK_PROMPT in adapter._prompt({"cue": 1})


def test_logit_mode_rejects_uses_text() -> None:
    spec = ebr.ArmSpec("bad_logit", "Qwen/Qwen2.5-Omni-7B", "QwenOmniAdapter", uses_text=True,
                       options={"logit_mode": True})
    with pytest.raises(ValueError, match="uses_text"):
        ebr.QwenOmniAdapter(spec, "cpu")._prompt({"cue": 1})


def test_two_step_delivery_parses_second_line(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, configs, prompts = _fake_qwen("qwen25_omni_7b_av_logit_2step", monkeypatch,
                                           lines=["int=3|del=shout"], logits10=_digit_logits(d3=6.0))
    out = adapter.predict({"cue": 1})
    assert out["core"] == "anger" and out["intensity"] == 3 and out["delivery"] == ["shout"]
    (cfg,) = configs
    assert cfg.max_new_tokens == ebr.DELIVERY_STEP_MAX_NEW_TOKENS == 24
    assert cfg.eos_token_id == [151645, 198, 271, 715]
    assert prompts[1] is not None and "dominant emotion in this clip is anger" in prompts[1]


def test_two_step_delivery_malformed_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    baseline = {"z_rms": 2.5}
    logits = _digit_logits(d3=6.0, d1=4.0)
    step1 = ebr.parse_logit_emotion_distribution(logits, baseline)
    assert step1["intensity"] == 3  # proves z_rms baseline drove intensity, not confidence fallback
    adapter, _, _ = _fake_qwen("qwen25_omni_7b_av_logit_2step", monkeypatch,
                               lines=["the speaker sounds really upset"], logits10=logits)
    out = adapter.predict({"cue": 1, "baseline": baseline})
    assert out["core"] == "anger" and out["parse_failed"] is False
    assert out["scores"] == step1["scores"] and out["confidence"] == step1["confidence"]
    assert out["delivery"] == [] and out["intensity"] == 3
    assert "step2_failed=" in out["raw_output"]
    pred = ebr.finalize_prediction({"cue": 1}, out)
    assert pred["raw"]["parse_failed"] is False and pred["raw"]["core"] == "anger"


@pytest.mark.parametrize("logits", [_digit_logits(d1=6.0), _digit_logits(d0=6.0)])
def test_two_step_skips_neutral_and_nonspeech(monkeypatch: pytest.MonkeyPatch, logits: list[float]) -> None:
    adapter, configs, _ = _fake_qwen("qwen25_omni_7b_av_logit_2step", monkeypatch, logits10=logits)
    assert adapter.predict({"cue": 1})["core"] == "neutral"
    assert configs == []  # no second decoding for neutral / non-speech clips


def test_arm_prompt_sha256_tracks_llm_and_logit_arms() -> None:
    assert ebr.arm_prompt_sha256(ebr.ARM_REGISTRY["emotion2vec_base"]) is None
    gen = ebr.arm_prompt_sha256(ebr.ARM_REGISTRY["qwen25_omni_7b_av"])
    logit = ebr.arm_prompt_sha256(ebr.ARM_REGISTRY["qwen25_omni_7b_av_logit"])
    two = ebr.arm_prompt_sha256(ebr.ARM_REGISTRY["qwen25_omni_7b_av_logit_2step"])
    assert gen and logit and two and len({gen, logit, two}) == 3


def test_parse_llm_pipe_head_without_core_prefix() -> None:
    out = ebr.parse_llm_emotion_response("neutral|int=0|del=none|conf=0.8")
    assert out["core"] == "neutral" and out["parse_failed"] is False and out["confidence"] == pytest.approx(0.8)
    bad = ebr.parse_llm_emotion_response("The speaker sounds angry and tense about this")
    assert bad["parse_failed"] is True


def test_gemma_and_voxtral_encode_messages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"")
    clip = {"cue": 1, "target": str(audio), "frames": {}}
    monkeypatch.setattr(ebr, "load_wav", lambda _: np.zeros(160, dtype=np.float32))
    seen: list[tuple[Any, dict[str, Any]]] = []

    class Proc:
        def apply_chat_template(self, messages: Any, **kwargs: Any) -> dict[str, Any]:
            seen.append((messages, kwargs))
            return {"input_ids": [[1, 2]]}

    gemma = ebr.make_adapter("gemma4_e2b_audio", "cpu")
    assert isinstance(gemma, ebr.Gemma4Adapter)
    gemma.processor = Proc()
    gemma._encode(clip)
    g_msgs, g_kw = seen.pop()
    assert len(g_msgs) == 1 and g_msgs[0]["role"] == "user"
    assert [c["type"] for c in g_msgs[0]["content"]] == ["audio", "text"]
    assert ebr.LLM_SYSTEM_PROMPT in g_msgs[0]["content"][1]["text"]
    assert g_kw["enable_thinking"] is False and g_kw["tokenize"] is True and g_kw["return_dict"] is True

    vox = ebr.make_adapter("voxtral_mini_3b_audio", "cpu")
    assert isinstance(vox, ebr.VoxtralAdapter)
    vox.processor = Proc()
    vox._encode(clip)
    v_msgs, v_kw = seen.pop()
    assert len(v_msgs) == 1 and v_msgs[0]["role"] == "user"
    assert v_msgs[0]["content"][0] == {"type": "audio", "path": str(audio)}
    assert ebr.LLM_SYSTEM_PROMPT in v_msgs[0]["content"][1]["text"]
    assert v_kw["tokenize"] is True and v_kw["return_dict"] is True


# ---------------------------------------------------------------------------------------------------------------
# Wave 6: audio-only and "sink" digit prompts, MERaLiON-SER


WAVE6_LOGIT_ARMS = {
    "qwen25_omni_7b_audio_logit": (False, "default", "target"),
    "qwen25_omni_7b_audio_logit_sink": (False, "sink", "target"),
    "qwen25_omni_7b_av_logit_sink": (True, "sink", "target"),
    "qwen25_omni_7b_audio_logit_sink_ctx": (False, "sink", "context"),
}


def test_wave6_registry_specs() -> None:
    for arm, (images, variant, audio_mode) in WAVE6_LOGIT_ARMS.items():
        spec = ebr.ARM_REGISTRY[arm]
        assert (spec.model_id, spec.adapter, spec.use_images, spec.audio_mode) == (
            "Qwen/Qwen2.5-Omni-7B", "QwenOmniAdapter", images, audio_mode)
        assert spec.modalities == (("audio", "image") if images else ("audio",))
        assert spec.options["logit_mode"] is True and spec.options.get("logit_prompt", "default") == variant
        assert ("max_image_side" in spec.options) is images
    meralion = ebr.ARM_REGISTRY["meralion_ser_v1"]
    assert (meralion.model_id, meralion.adapter, meralion.modalities) == (
        "MERaLiON/MERaLiON-SER-v1", "MeralionSerAdapter", ("audio",))
    assert ebr.ADAPTERS["MeralionSerAdapter"] is ebr.MeralionSerAdapter


@pytest.mark.parametrize("prompt", ["LOGIT_TASK_PROMPT", "LOGIT_AUDIO_TASK_PROMPT", "LOGIT_SINK_AUDIO_TASK_PROMPT",
                                    "LOGIT_SINK_AV_TASK_PROMPT"])
def test_every_digit_prompt_keeps_the_digit_order(prompt: str) -> None:
    text = getattr(ebr, prompt)
    lines = text.splitlines()
    assert len(lines) == 12 and lines[-1] == "Reply with ONLY one digit 0-9."
    for digit, label in enumerate(ebr.LOGIT_DIGIT_LABELS):
        assert lines[digit + 1].startswith(f"{digit}={label} (")


def test_audio_prompts_never_mention_faces() -> None:
    forbidden = {"face", "facial", "image", "visible", "look", "smirk", "smiling"}
    for text in (ebr.LOGIT_AUDIO_TASK_PROMPT, ebr.LOGIT_SINK_AUDIO_TASK_PROMPT, ebr.LLM_AUDIO_SYSTEM_PROMPT):
        assert not forbidden & set(re.findall(r"[a-z]+", text.lower()))
    assert "from vocal tone and prosody ONLY into ONE digit:" in ebr.LOGIT_AUDIO_TASK_PROMPT
    assert "active speaker's facial expression (ignore listeners' faces)" in ebr.LOGIT_SINK_AV_TASK_PROMPT
    assert "listener smiling" in ebr.LOGIT_SINK_AV_TASK_PROMPT
    assert "breathing/sighing" not in ebr.LOGIT_SINK_AUDIO_TASK_PROMPT
    assert "breathing/sighing" not in ebr.LOGIT_SINK_AV_TASK_PROMPT
    sink = ebr.LOGIT_SINK_AV_TASK_PROMPT
    assert "6=surprise (shock, disbelief, confusion, puzzlement, questioning, sarcasm, encouragement" in sink
    assert "3=anger (clear anger, hostility, sharp irritation, rage \u2014 NOT questioning" in sink


def test_logit_prompts_selection_and_unknown_variant() -> None:
    assert ebr.logit_prompts(True) == (ebr.LLM_SYSTEM_PROMPT, ebr.LOGIT_TASK_PROMPT)
    assert ebr.logit_prompts(False) == (ebr.LLM_AUDIO_SYSTEM_PROMPT, ebr.LOGIT_AUDIO_TASK_PROMPT)
    assert ebr.logit_prompts(True, "sink") == (ebr.LLM_SYSTEM_PROMPT, ebr.LOGIT_SINK_AV_TASK_PROMPT)
    assert ebr.logit_prompts(False, "sink") == (ebr.LLM_AUDIO_SYSTEM_PROMPT, ebr.LOGIT_SINK_AUDIO_TASK_PROMPT)
    spec = ebr.ArmSpec("bad", "Qwen/Qwen2.5-Omni-7B", "QwenOmniAdapter", options={"logit_mode": True,
                                                                                  "logit_prompt": "nope"})
    with pytest.raises(ValueError, match="logit_prompt"):
        ebr.QwenOmniAdapter(spec, "cpu")._prompt({})


@pytest.mark.parametrize(("arm", "task", "system"), [
    ("qwen25_omni_7b_av_logit", "LOGIT_TASK_PROMPT", "LLM_SYSTEM_PROMPT"),
    ("qwen25_omni_7b_audio_logit", "LOGIT_AUDIO_TASK_PROMPT", "LLM_AUDIO_SYSTEM_PROMPT"),
    ("qwen25_omni_7b_audio_logit_sink", "LOGIT_SINK_AUDIO_TASK_PROMPT", "LLM_AUDIO_SYSTEM_PROMPT"),
    ("qwen25_omni_7b_av_logit_sink", "LOGIT_SINK_AV_TASK_PROMPT", "LLM_SYSTEM_PROMPT"),
    ("qwen25_omni_7b_audio_logit_sink_ctx", "LOGIT_SINK_AUDIO_TASK_PROMPT", "LLM_AUDIO_SYSTEM_PROMPT"),
    ("qwen25_omni_7b_av_fastgen", None, "LLM_SYSTEM_PROMPT"),
    ("qwen25_omni_7b_audio", None, "LLM_SYSTEM_PROMPT"),  # old generation arms keep the old system prompt
])
def test_qwen_prompt_and_conversation(tmp_path: Path, arm: str, task: str | None, system: str) -> None:
    """What reaches the processor: system prompt, task prompt, and images only for the A/V arms."""
    sf.write(tmp_path / "t.wav", np.zeros(RATE), RATE, subtype="PCM_16")
    sf.write(tmp_path / "c.wav", np.zeros(2 * RATE), RATE, subtype="PCM_16")
    frames = {}
    for key in ebr.FRAME_KEYS:
        Image.new("RGB", (640, 360)).save(tmp_path / f"{key}.png")
        frames[key] = str(tmp_path / f"{key}.png")
    seen: dict[str, Any] = {}

    class Processor:
        def apply_chat_template(self, conversation: list[dict[str, Any]], **_: Any) -> str:
            seen["conversation"] = conversation
            return "text"

        def __call__(self, *, text: str, audio: list[Any], images: Any, **_: Any) -> dict[str, Any]:
            seen.update(audio=audio, images=images)
            return {"input_ids": [[1]]}

    adapter = ebr.make_adapter(arm, "cpu")
    adapter.processor = Processor()
    adapter._encode({"cue": 1, "target": str(tmp_path / "t.wav"), "context": str(tmp_path / "c.wav"),
                     "frames": frames})
    system_part, user = seen["conversation"]
    assert system_part["content"][0]["text"] == getattr(ebr, system)
    content = user["content"]
    images = [item for item in content if item["type"] == "image"]
    expected_audio = 2 * RATE if adapter.spec.audio_mode == "context" else RATE
    assert content[0] == {"type": "audio", "audio": str(tmp_path / ("c.wav" if expected_audio > RATE else "t.wav"))}
    assert len(seen["audio"][0]) == expected_audio
    prompt = content[-1]["text"]
    if adapter.spec.use_images:
        assert len(images) == 3 and len(seen["images"]) == 3
        assert "images are" in prompt
    else:
        assert images == [] and seen["images"] is None
        said = prompt + system_part["content"][0]["text"]
        assert task is None or not re.search(r"image|face|facial", said, re.IGNORECASE)
    if task:
        assert prompt.endswith(getattr(ebr, task))


def test_audio_logit_arm_scores_digits(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, configs, _ = _fake_qwen("qwen25_omni_7b_audio_logit_sink", monkeypatch, logits10=_digit_logits(d6=6.0))
    out = adapter.predict({"cue": 1})
    assert (out["core"], configs) == ("surprise", [])
    assert ebr.finalize_prediction({"cue": 1}, out)["final"]["tts_mood"] == "neutral"  # the sink is voiced neutral


def test_arm_prompt_sha256_of_wave6_arms() -> None:
    hashes = {arm: ebr.arm_prompt_sha256(ebr.ARM_REGISTRY[arm]) for arm in WAVE6_LOGIT_ARMS}
    old = ebr.arm_prompt_sha256(ebr.ARM_REGISTRY["qwen25_omni_7b_av_logit"])
    # the A/V default arm hashes exactly as in Wave 4, so its saved runs stay valid
    wave4 = f"{ebr.LLM_SYSTEM_PROMPT}\0{ebr.LOGIT_TASK_PROMPT}\0"  # system, task, no step-2 prompt
    assert old == hashlib.sha256(wave4.encode()).hexdigest()
    assert old not in hashes.values()
    assert len({hashes["qwen25_omni_7b_audio_logit"], hashes["qwen25_omni_7b_audio_logit_sink"],
                hashes["qwen25_omni_7b_av_logit_sink"]}) == 3
    # same prompts, other audio: the hash is the same, ``spec_options`` / the arm id tell the runs apart
    assert hashes["qwen25_omni_7b_audio_logit_sink"] == hashes["qwen25_omni_7b_audio_logit_sink_ctx"]
    assert ebr.arm_prompt_sha256(ebr.ARM_REGISTRY["meralion_ser_v1"]) is None


def _meralion_logits(**by_label: float) -> list[float]:
    return [by_label.get(label.lower(), 0.0) for label in ebr.MERALION_LABELS]


def test_meralion_mapping() -> None:
    out = ebr.map_meralion_output(_meralion_logits(angry=3.0, happy=1.0), [0.2, 0.9, 0.7], {"z_rms": 2.6})
    assert (out["core"], out["intensity"]) == ("anger", 3)
    assert set(out["scores"]) == set(CORE_EMOTIONS)
    assert out["scores"]["amusement"] == out["scores"]["weary"] == 0.0
    assert sum(out["scores"].values()) == pytest.approx(1.0)
    assert list(out["native_scores"]) == ["neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised"]
    assert out["scores"]["joy"] == out["native_scores"]["happy"]
    assert out["confidence"] == pytest.approx(np.exp(3) / (np.exp(3) + np.exp(1) + 5))
    assert (out["valence"], out["arousal"], out["dominance"]) == (0.2, 0.9, 0.7)
    final = ebr.finalize_prediction({"cue": 3}, out)
    assert (final["core"], final["alt"], final["final"]["tts_mood"]) == ("anger", None, "angry")
    assert (final["raw"]["valence"], final["raw"]["native_scores"]["angry"]) == (0.2, out["native_scores"]["angry"])


def test_meralion_neutral_ties_and_bad_output() -> None:
    neutral = ebr.map_meralion_output(_meralion_logits(neutral=2.0), [0.5, 0.5, 0.5])
    assert (neutral["core"], neutral["intensity"]) == ("neutral", None)
    tie = ebr.map_meralion_output(_meralion_logits(surprised=4.0, sad=4.0), [0.5, 0.5, 0.5])
    assert tie["core"] == "sad"  # CORE_EMOTIONS order: sad before surprise
    assert ebr.map_meralion_output(_meralion_logits(surprised=4.0), [0.5, 0.5, 0.5])["core"] == "surprise"
    assert ebr.map_meralion_output(_meralion_logits(fearful=4.0), [0.5, 0.5, 0.5],
                                   {"z_rms": None})["intensity"] in (1, 2, 3)
    with pytest.raises(ValueError, match="7 finite logits"):
        ebr.map_meralion_output([0.0] * 6, [0.5, 0.5, 0.5])
    with pytest.raises(ValueError, match="7 finite logits"):
        ebr.map_meralion_output([float("nan")] * 7, [0.5, 0.5, 0.5])
    with pytest.raises(ValueError, match="3 dims"):
        ebr.map_meralion_output([0.0] * 7, [0.5, 0.5])


def test_meralion_adapter_predict(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    sf.write(tmp_path / "t.wav", np.zeros(RATE), RATE, subtype="PCM_16")
    calls: list[dict[str, Any]] = []

    def processor(audio: np.ndarray, **kwargs: Any) -> dict[str, Any]:
        calls.append({"n": len(audio), **kwargs})
        return {"input_features": torch.zeros(1, 80, 3000), "attention_mask": torch.ones(1, 3000, dtype=torch.long),
                "extra": torch.zeros(1)}

    class Model:
        def __call__(self, **inputs: Any) -> dict[str, Any]:
            calls.append({"inputs": sorted(inputs)})
            return {"logits": torch.tensor([[0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.bfloat16),
                    "dims": torch.tensor([[0.1, 0.3, 0.2]])}

    adapter = ebr.make_adapter("meralion_ser_v1", "cpu")
    adapter.processor, adapter.model = processor, Model()
    out = adapter.predict({"cue": 1, "target": str(tmp_path / "t.wav"), "baseline": {"z_rms": 0.5}})
    assert calls[0] == {"n": RATE, "sampling_rate": RATE, "return_tensors": "pt", "return_attention_mask": True}
    assert calls[1] == {"inputs": ["attention_mask", "input_features"]}
    assert (out["core"], out["intensity"]) == ("sad", 1)
    assert out["valence"] == pytest.approx(0.1) and out["dominance"] == pytest.approx(0.2)
    adapter.close()
    assert adapter.model is None and adapter.processor is None


def test_meralion_load_pins_logspace_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    original = torch.logspace
    seen: dict[str, Any] = {}

    class Built:
        def to(self, device: str) -> Built:
            seen["device"] = device
            return self

        def eval(self) -> Built:
            return self

    def from_pretrained(model_id: str, **kwargs: Any) -> Built:
        seen.update(model_id=model_id, **kwargs)
        with torch.device("meta"):
            seen["logspace_device"] = str(torch.logspace(0, 1, 2).device)
        return Built()

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda model_id: f"processor {model_id}")
    monkeypatch.setattr(transformers.AutoModelForAudioClassification, "from_pretrained", from_pretrained)
    adapter = ebr.make_adapter("meralion_ser_v1", "cpu")
    adapter.load()
    assert adapter.processor == "processor MERaLiON/MERaLiON-SER-v1"
    assert (seen["trust_remote_code"], seen["logspace_device"], seen["device"]) == (True, "cpu", "cpu")
    assert torch.logspace is original


# ---------------------------------------------------------------------------------------------------------------
# Wave 8: sink_v2 prompts, 2nd-pass anger verifiers, text-only lexical probe

WAVE8_ARMS = ("qwen25_omni_7b_audio_logit_sink_v2", "qwen25_omni_7b_av_logit_sink_v2",
              "qwen25_omni_7b_audio_anger_gate", "qwen25_omni_7b_audio_anger_style", "qwen25_omni_7b_text_only_sink")

# arm_prompt_sha256 of every pre-Wave-8 arm, frozen before the Wave 8 change: cached runs must stay valid
_GEN = "24dec809aa866d6fc6ec67da8fcc39da2a49552db807cafae664d9a6ee6c0e16"
PRE_WAVE8_HASHES: dict[str, str | None] = {
    "cached_acoustic": None, "sensevoice_target": None, "sensevoice_context": None, "emotion2vec_large": None,
    "emotion2vec_base": None, "meralion_ser_v1": None,
    "gemma4_e2b_audio": _GEN, "gemma4_e2b_av": _GEN, "gemma4_e2b_av_text": _GEN, "voxtral_mini_3b_audio": _GEN,
    "voxtral_mini_3b_audio_text": _GEN, "qwen25_omni_7b_audio": _GEN, "qwen25_omni_7b_av": _GEN,
    "qwen25_omni_7b_av_text": _GEN, "qwen25_omni_7b_av_fastgen": _GEN, "qwen2_audio_dpo": _GEN,
    "qwen2_audio_stock": _GEN,
    "qwen25_omni_7b_av_logit": "ff3c4a617f2f511974affb569bdfb85513438efcdadd2ba95af9c49adc2c7196",
    "qwen25_omni_7b_av_logit_2step": "0c640e14ac6c93b0d4933f715ad767216977b51f37452ad10479a3f393f7136d",
    "qwen25_omni_7b_audio_logit": "ae37ac14c13151796862b2ae4f8af6414ea2f3507977e5c2e2eeaa450c038649",
    "qwen25_omni_7b_audio_logit_sink": "ea2057df0a6a9547205885b19a247ce2db8e891c15e27dca851536055482cec7",
    "qwen25_omni_7b_av_logit_sink": "26f8b6cfb173feccc76b362dace8d0f08ea7dc2928993338f93503111d9cf482",
    "qwen25_omni_7b_audio_logit_sink_ctx": "ea2057df0a6a9547205885b19a247ce2db8e891c15e27dca851536055482cec7",
    "r1_omni_05b": "b345bdfa25c3248f1242cc89f0afff68c4cea92ff40f78896fa228affae902dc",
}


def test_pre_wave8_arm_hashes_unchanged() -> None:
    assert set(PRE_WAVE8_HASHES) | set(WAVE8_ARMS) | set(WAVE9_ARMS) | set(WAVE10A_ARMS) == set(ebr.ARM_REGISTRY)
    for arm, expected in PRE_WAVE8_HASHES.items():
        assert ebr.arm_prompt_sha256(ebr.ARM_REGISTRY[arm]) == expected, arm


def test_pre_wave8_prompts_unchanged() -> None:
    assert ebr.logit_prompts(False, "sink") == (ebr.LLM_AUDIO_SYSTEM_PROMPT, ebr.LOGIT_SINK_AUDIO_TASK_PROMPT)
    assert "encouragement, or unclear/mixed emotion" in ebr.LOGIT_SINK_AUDIO_TASK_PROMPT
    assert "NOT firm commands" not in ebr.LOGIT_SINK_AUDIO_TASK_PROMPT


def test_wave8_registry_specs() -> None:
    for arm, images in (("qwen25_omni_7b_audio_logit_sink_v2", False), ("qwen25_omni_7b_av_logit_sink_v2", True)):
        spec = ebr.ARM_REGISTRY[arm]
        assert spec.options["logit_mode"] is True and spec.options["logit_prompt"] == "sink_v2"
        assert spec.use_images is images and spec.options.get("max_image_side") == (336 if images else None)
        assert not spec.uses_text
    for arm, mode, threshold in (("qwen25_omni_7b_audio_anger_gate", "binary", 0.50),
                                 ("qwen25_omni_7b_audio_anger_style", "style", 0.35)):
        spec = ebr.ARM_REGISTRY[arm]
        assert (spec.audio_mode, spec.use_images, spec.uses_text) == ("target", False, False)
        assert spec.options == {"logit_mode": True, "logit_prompt": "sink", "anger_gate": mode,
                                "anger_gate_min_conf": 0.45, "anger_gate_threshold": threshold}
    text = ebr.ARM_REGISTRY["qwen25_omni_7b_text_only_sink"]
    assert (text.audio_mode, text.use_images, text.uses_text, text.modalities) == ("none", False, True, ("text",))
    assert text.options == {"logit_mode": True, "logit_prompt": "sink", "text_only_probe": True}
    assert "none" in ebr.AUDIO_MODES


def test_sink_v2_prompts() -> None:
    for prompt in (ebr.LOGIT_SINK_V2_AUDIO_TASK_PROMPT, ebr.LOGIT_SINK_V2_AV_TASK_PROMPT):
        lines = prompt.splitlines()
        assert len(lines) == 12 and lines[-1] == "Reply with ONLY one digit 0-9."
        for digit, label in enumerate(ebr.LOGIT_DIGIT_LABELS):
            assert lines[digit + 1].startswith(f"{digit}={label} (")
        assert lines[4] == ("3=anger (clear audible hostility, aggression, or sharp irritation directed at someone or "
                            "something \u2014 NOT firm commands, dramatic or theatrical delivery, distorted/broadcast "
                            "voices, sarcasm, questioning, confusion, urgency, or cheering)")
        assert lines[7] == ("6=surprise (shock, disbelief, confusion, puzzlement, questioning, sarcasm, encouragement, "
                            "urgency, firm commands, dramatic or theatrical delivery, determination, "
                            "distorted/broadcast voices, intense non-hostile speech that fits none of the other digits, "
                            "or unclear/mixed emotion)")
    forbidden = {"face", "facial", "image", "visible", "look", "smirk", "smiling"}
    assert not forbidden & set(re.findall(r"[a-z]+", ebr.LOGIT_SINK_V2_AUDIO_TASK_PROMPT.lower()))
    av = ebr.LOGIT_SINK_V2_AV_TASK_PROMPT
    assert "active speaker's facial expression (ignore listeners' faces)" in av and "listener smiling" in av
    assert ebr.logit_prompts(False, "sink_v2") == (ebr.LLM_AUDIO_SYSTEM_PROMPT, ebr.LOGIT_SINK_V2_AUDIO_TASK_PROMPT)
    assert ebr.logit_prompts(True, "sink_v2") == (ebr.LLM_SYSTEM_PROMPT, ebr.LOGIT_SINK_V2_AV_TASK_PROMPT)
    # the v2 prompts differ from v1 only in the anger and surprise lines
    for v1, v2 in ((ebr.LOGIT_SINK_AUDIO_TASK_PROMPT, ebr.LOGIT_SINK_V2_AUDIO_TASK_PROMPT),
                   (ebr.LOGIT_SINK_AV_TASK_PROMPT, ebr.LOGIT_SINK_V2_AV_TASK_PROMPT)):
        diff = [i for i, (a, b) in enumerate(zip(v1.splitlines(), v2.splitlines())) if a != b]
        assert diff == [4, 7]


def test_wave8_hashes_unique() -> None:
    hashes = {arm: ebr.arm_prompt_sha256(ebr.ARM_REGISTRY[arm]) for arm in WAVE8_ARMS}
    assert all(h and len(h) == 64 for h in hashes.values())
    assert len(set(hashes.values())) == len(WAVE8_ARMS)
    assert not set(hashes.values()) & {h for h in PRE_WAVE8_HASHES.values() if h}
    base = ebr.ARM_REGISTRY["qwen25_omni_7b_audio_anger_gate"]
    other = ebr.ArmSpec("x", base.model_id, base.adapter, options={**base.options, "anger_gate_threshold": 0.9})
    assert ebr.arm_prompt_sha256(other) == hashes["qwen25_omni_7b_audio_anger_gate"]  # thresholds: spec_options


def _fake_qwen_seq(arm_id: str, monkeypatch: pytest.MonkeyPatch, logits_seq: list[list[float]],
                   ) -> tuple[ebr.QwenOmniAdapter, list[dict[str, Any]], list[str | None]]:
    """A QwenOmniAdapter whose fake forward pass returns ``logits_seq[i]`` (digits 0..9) on its i-th call."""
    torch = pytest.importorskip("torch")
    calls: list[dict[str, Any]] = []
    prompts: list[str | None] = []
    queue = list(logits_seq)

    class Model:
        dtype = None
        device = "cpu"

        def generate(self, *_: Any, **__: Any) -> Any:
            raise AssertionError("logit arms never call generate()")

        def __call__(self, input_ids: Any, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            logits = torch.zeros((1, input_ids.shape[1], 200))
            for digit, value in enumerate(queue.pop(0)):
                logits[0, -1, 15 + digit] = value
            return type("Out", (), {"logits": logits})()

    adapter = ebr.make_adapter(arm_id, "cpu")
    assert isinstance(adapter, ebr.QwenOmniAdapter)
    adapter.model, adapter.processor = Model(), _FakeProcessor([])

    def encode(clip: Mapping[str, Any], prompt: str | None = None) -> dict[str, Any]:
        prompts.append(prompt)
        return {"input_ids": torch.tensor([[1, 2, 3]])}

    monkeypatch.setattr(adapter, "_encode", encode)
    return adapter, calls, prompts


GATE_ARMS = ("qwen25_omni_7b_audio_anger_gate", "qwen25_omni_7b_audio_anger_style")


@pytest.mark.parametrize("arm", GATE_ARMS)
@pytest.mark.parametrize("step1", [_digit_logits(d2=6.0), _digit_logits(d5=6.0), _digit_logits(d4=6.0),
                                   _digit_logits(d1=6.0), _digit_logits(d0=6.0),
                                   _digit_logits(d3=1.0, d1=0.9, d6=0.9)])  # weak anger below min_conf
def test_anger_gate_skips_non_anger_and_weak_anger(monkeypatch: pytest.MonkeyPatch, arm: str,
                                                   step1: list[float]) -> None:
    adapter, calls, prompts = _fake_qwen_seq(arm, monkeypatch, [step1])
    out = adapter.predict({"cue": 1})
    assert calls == [{"use_cache": False}] and prompts == [None]  # one forward pass, the step-1 prompt
    assert out == ebr.parse_logit_emotion_distribution([float(np.float32(x)) for x in step1])  # fake is fp32
    assert "step1_anger_conf" not in (out.get("events") or {})


def _gate_check(out: dict[str, Any], step1: dict[str, Any]) -> dict[str, Any]:
    assert out["scores"] == step1["scores"]  # full step-1 9-class distribution kept
    pred = ebr.finalize_prediction({"cue": 1}, out)
    assert pred["raw"]["scores"] == pytest.approx(step1["scores"])
    assert pred["raw"]["events"]["step1_anger_conf"] == pytest.approx(step1["confidence"])
    return pred


@pytest.mark.parametrize(("p1_logit", "keep"), [(3.0, True), (-3.0, False)])
def test_anger_gate_binary(monkeypatch: pytest.MonkeyPatch, p1_logit: float, keep: bool) -> None:
    step1_logits = _digit_logits(d3=6.0, d1=3.0)
    step1 = ebr.parse_logit_emotion_distribution(step1_logits)
    assert step1["core"] == "anger" and step1["confidence"] >= 0.45
    adapter, calls, prompts = _fake_qwen_seq("qwen25_omni_7b_audio_anger_gate", monkeypatch,
                                             [step1_logits, [0.0, p1_logit] + [9.0] * 8])
    out = adapter.predict({"cue": 1})
    assert calls == [{"use_cache": False}, {"use_cache": False}]
    assert prompts == [None, ebr.ANGER_GATE_BINARY_PROMPT]
    p1 = 1.0 / (1.0 + math.exp(-p1_logit))  # only digits 0 and 1 count, the other logits are ignored
    events = out["events"]
    assert events["anger_gate_p1"] == pytest.approx(p1) and events["anger_gate_p0"] == pytest.approx(1 - p1)
    assert events["step1_anger_conf"] == pytest.approx(step1["confidence"])
    pred = _gate_check(out, step1)
    if keep:
        assert out["core"] == "anger" and out["confidence"] == step1["confidence"]
        assert pred["core"] == "anger" and pred["raw"]["events"]["anger_gate_rejected"] == 0.0
    else:
        assert out["core"] == "neutral" and out["intensity"] is None
        assert out["confidence"] == pytest.approx(1 - p1)
        assert pred["core"] == "neutral" and pred["guard"] == [] and pred["alt"] == "anger"
        assert pred["raw"]["events"]["anger_gate_rejected"] == 1.0


@pytest.mark.parametrize(("gate_logits", "keep", "top"), [
    ([0.0, 4.0, 1.0, 0.0, 0.0], True, 1),  # angry wins clearly
    ([0.0, 2.0, 4.0, 0.0, 0.0], False, 2),  # dramatic, not hostile
    ([3.0, 0.0, 0.0, 0.0, 0.0], False, 0),  # calm / broadcast
    ([0.0, 1.0, 0.9, 0.9, 0.9], False, 1),  # angry is top but below 0.35
])
def test_anger_gate_style(monkeypatch: pytest.MonkeyPatch, gate_logits: list[float], keep: bool, top: int) -> None:
    step1_logits = _digit_logits(d3=6.0, d6=3.0)
    step1 = ebr.parse_logit_emotion_distribution(step1_logits)
    adapter, calls, prompts = _fake_qwen_seq("qwen25_omni_7b_audio_anger_style", monkeypatch,
                                             [step1_logits, gate_logits + [9.0] * 5])
    out = adapter.predict({"cue": 1})
    assert len(calls) == 2 and prompts == [None, ebr.ANGER_GATE_STYLE_PROMPT]
    probs = np.exp(gate_logits) / np.exp(gate_logits).sum()
    events = out["events"]
    for label, prob in zip(("calm", "angry", "dramatic", "excited", "fearful"), probs):
        assert events[f"anger_style_{label}"] == pytest.approx(prob)
    assert events["anger_gate_p1"] == pytest.approx(probs[1]) and events["anger_style_top"] == top
    assert (out["core"] == "anger") is keep
    if not keep:
        assert out["intensity"] is None and out["confidence"] == pytest.approx(1 - probs[1])
    _gate_check(out, step1)


def test_anger_gate_bad_logits_keep_anger() -> None:
    step1 = ebr.parse_logit_emotion_distribution(_digit_logits(d3=6.0))
    out = ebr.apply_anger_gate(step1, [0.0, float("nan")], "binary", 0.5)
    assert out["core"] == "anger" and out["events"]["anger_gate_failed"] == 1.0
    with pytest.raises(ValueError, match="anger_gate"):
        ebr.anger_gate_prompt("nope")


def test_anger_gate_prompts_text() -> None:
    assert ebr.ANGER_GATE_BINARY_PROMPT.endswith("Reply with ONLY 0 or 1.")
    assert "\n0=ordinary, serious, firm, commanding" in ebr.ANGER_GATE_BINARY_PROMPT
    lines = ebr.ANGER_GATE_STYLE_PROMPT.splitlines()
    assert len(lines) == 7 and [ln[:2] for ln in lines[1:6]] == ["0=", "1=", "2=", "3=", "4="]
    for prompt in (ebr.ANGER_GATE_BINARY_PROMPT, ebr.ANGER_GATE_STYLE_PROMPT):
        assert "Ignore the topic, threats, violent words, and plot." in prompt


def test_text_only_probe_encodes_no_audio_no_images() -> None:
    seen: dict[str, Any] = {}

    class Processor:
        def apply_chat_template(self, conversation: list[dict[str, Any]], **_: Any) -> str:
            seen["conversation"] = conversation
            return "text"

        def __call__(self, **kwargs: Any) -> dict[str, Any]:
            seen["kwargs"] = kwargs
            return {"input_ids": [[1]]}

    adapter = ebr.make_adapter("qwen25_omni_7b_text_only_sink", "cpu")
    adapter.processor = Processor()
    # media paths that do not exist: nothing may try to open them
    clip = _clip("c01", text="You killed him!")
    adapter._encode(clip)
    assert set(seen["kwargs"]) == {"text", "return_tensors", "padding"}
    system_part, user = seen["conversation"]
    assert system_part["content"][0]["text"] == ebr.LOGIT_TEXT_ONLY_SYSTEM_PROMPT
    assert [item["type"] for item in user["content"]] == ["text"]
    prompt = user["content"][0]["text"]
    assert prompt.startswith("Target line: You killed him!\n\n") and prompt.endswith("Reply with ONLY one digit 0-9.")
    lines = prompt.splitlines()
    for digit, label in enumerate(ebr.LOGIT_DIGIT_LABELS):
        assert lines[digit + 3].startswith(f"{digit}={label} (")
    for empty in ("", "   ", None, []):
        assert ebr.build_text_only_prompt({"text": empty}).startswith("Target line: -\n")
    assert ebr.build_text_only_prompt({"text": ["Line one", " two "]}).startswith("Target line: Line one two\n")


def test_text_only_probe_scores_digits(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, calls, _ = _fake_qwen_seq("qwen25_omni_7b_text_only_sink", monkeypatch, [_digit_logits(d3=6.0)])
    out = adapter.predict(_clip("c01", text="You killed him!"))
    assert out["core"] == "anger" and set(out["scores"]) == set(CORE_EMOTIONS) and len(calls) == 1
    assert out == ebr.parse_logit_emotion_distribution(_digit_logits(d3=6.0), {"z_rms": 0.5, "z_f0": None})


def test_text_only_probe_guards_and_uses_text_rules() -> None:
    # normal audio logit arms still refuse uses_text=True
    spec = ebr.ArmSpec("bad", "Qwen/Qwen2.5-Omni-7B", "QwenOmniAdapter", uses_text=True,
                       options={"logit_mode": True, "logit_prompt": "sink"})
    with pytest.raises(ValueError, match="uses_text"):
        ebr.QwenOmniAdapter(spec, "cpu")._prompt({"cue": 1})
    # a text-only probe with audio or images is refused
    for kwargs in ({"audio_mode": "target"}, {"audio_mode": "none", "use_images": True}):
        bad = ebr.ArmSpec("bad", "Qwen/Qwen2.5-Omni-7B", "QwenOmniAdapter", uses_text=True,
                          options={"logit_mode": True, "text_only_probe": True}, **kwargs)
        with pytest.raises(ValueError, match="text_only_probe"):
            ebr.QwenOmniAdapter(bad, "cpu")._prompt({"cue": 1, "text": "x"})
    # an ordinary arm with audio_mode="none" cannot open audio
    with pytest.raises(ValueError, match="no single file"):
        ebr.clip_audio_path(_clip("c01"), "none")


# --- Wave 9: "mumbled speech" arms ---------------------------------------------------------------------------------

WAVE9_ARMS = {"qwen25_omni_7b_audio_mumble_lp500": "lp500", "qwen25_omni_7b_audio_mumble_rev80": "rev80",
              "qwen25_omni_7b_audio_mumble_rev120": "rev120"}

# arm_prompt_sha256 of the Wave 8 arms, frozen before the Wave 9 change
PRE_WAVE9_WAVE8_HASHES: dict[str, str] = {
    "qwen25_omni_7b_audio_logit_sink_v2": "14714e0c775d06b116808a2ff9cf56a8a5003a5e8f898cd7eb780818fc5d564c",
    "qwen25_omni_7b_av_logit_sink_v2": "dfcd5d516d8ddfb4b84b3295f6b561f6b4b13a2764a36fe6d3aeaa4d7d512d30",
    "qwen25_omni_7b_audio_anger_gate": "decb82ad5d8c531ba114cb6b45512fd5a1556f92e95a632721f3a4beff744fe9",
    "qwen25_omni_7b_audio_anger_style": "8ef04afdcaddf351dc33c2235e3ef182346a966fb663692025dab184b9ae3986",
    "qwen25_omni_7b_text_only_sink": "1486dc3b721810aa0991c61c531704349a47cfb687b3bf58d3cb30fb44605ecb",
}


def _sine(freq: float, seconds: float = 2.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(RATE * seconds)) / RATE
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _chirp(seconds: float = 2.0) -> np.ndarray:
    """Rising chirp with a rising envelope: nothing about it is symmetric in time."""
    t = np.arange(int(RATE * seconds)) / RATE
    env = 0.2 + 0.6 * t / seconds
    return (0.4 * env * np.sin(2 * np.pi * (120 * t + 400 * t ** 2))).astype(np.float32)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))


def test_pre_wave9_hashes_unchanged() -> None:
    assert set(PRE_WAVE8_HASHES) | set(PRE_WAVE9_WAVE8_HASHES) | set(WAVE9_ARMS) | set(WAVE10A_ARMS) == set(
        ebr.ARM_REGISTRY)
    for arm, expected in {**PRE_WAVE8_HASHES, **PRE_WAVE9_WAVE8_HASHES}.items():
        assert ebr.arm_prompt_sha256(ebr.ARM_REGISTRY[arm]) == expected, arm


def test_wave9_registry_specs() -> None:
    for arm, transform in WAVE9_ARMS.items():
        spec = ebr.ARM_REGISTRY[arm]
        assert (spec.adapter, spec.model_id, spec.audio_mode, spec.use_images, spec.uses_text) == (
            "QwenOmniAdapter", "Qwen/Qwen2.5-Omni-7B", "target", False, False)
        assert spec.options == {"logit_mode": True, "logit_prompt": "sink_mumble", "audio_transform": transform}


def test_wave9_hashes_distinct() -> None:
    hashes = {arm: ebr.arm_prompt_sha256(ebr.ARM_REGISTRY[arm]) for arm in WAVE9_ARMS}
    sink = ebr.arm_prompt_sha256(ebr.ARM_REGISTRY["qwen25_omni_7b_audio_logit_sink"])
    assert all(h and len(h) == 64 for h in hashes.values())
    assert len(set(hashes.values()) | {sink}) == len(WAVE9_ARMS) + 1
    older = {h for h in {**PRE_WAVE8_HASHES, **PRE_WAVE9_WAVE8_HASHES}.values() if h}
    assert not set(hashes.values()) & older
    # the transform alone changes the hash; the same transform on the plain sink prompt too
    base = ebr.ARM_REGISTRY["qwen25_omni_7b_audio_logit_sink"]
    lp_sink = ebr.ArmSpec("x", base.model_id, base.adapter, options={**base.options, "audio_transform": "lp500"})
    assert ebr.arm_prompt_sha256(lp_sink) not in older | set(hashes.values())


def test_sink_mumble_prompt() -> None:
    system, task = ebr.logit_prompts(False, "sink_mumble")
    assert (system, task) == (ebr.LLM_AUDIO_SYSTEM_PROMPT, ebr.LOGIT_SINK_MUMBLE_AUDIO_TASK_PROMPT)
    lines = task.splitlines()
    assert "muffled or scrambled" in lines[0] and "cannot be understood" in lines[0]
    assert "pitch, rhythm, energy, and vocal tone" in lines[0]
    assert lines[1] == "Classify the speaker's dominant emotion from vocal tone and prosody ONLY into ONE digit:"
    assert len(lines) == 13 and lines[-1] == "Reply with ONLY one digit 0-9."
    for digit, label in enumerate(ebr.LOGIT_DIGIT_LABELS):
        assert lines[digit + 2].startswith(f"{digit}={label} (")
    assert "no human voice at all" in lines[2] and "scrambled human voice is NOT nonspeech" in lines[2]
    # the digit lines 1..9 are exactly those of the audio sink prompt
    sink = ebr.LOGIT_SINK_AUDIO_TASK_PROMPT.splitlines()
    assert lines[3:] == sink[2:] and lines[2] != sink[1]
    forbidden = {"face", "facial", "image", "visible", "smirk", "smiling"}
    assert not forbidden & set(re.findall(r"[a-z]+", task.lower()))
    with pytest.raises(ValueError, match="sink_mumble"):
        ebr.logit_prompts(True, "sink_mumble")  # audio-only variant


@pytest.mark.parametrize("transform", ["lp500", "rev80", "rev120"])
@pytest.mark.parametrize("seconds", [0.0, 1 / RATE, 0.05, 2.0, 2.0371])
def test_audio_transform_shape_dtype_determinism(transform: str, seconds: float) -> None:
    wav = _chirp(seconds) if seconds else np.zeros(0, dtype=np.float32)
    out = ebr.apply_audio_transform(wav, transform)
    again = ebr.apply_audio_transform(wav.copy(), transform)
    assert out.shape == wav.shape and out.dtype == np.float32 and np.all(np.isfinite(out))
    assert np.array_equal(out, again)
    assert np.max(np.abs(out), initial=0.0) <= 0.95 + 1e-7
    silent = ebr.apply_audio_transform(np.zeros_like(wav), transform)
    assert silent.shape == wav.shape and silent.dtype == np.float32 and not np.any(silent)


@pytest.mark.parametrize("transform", [None, ""])
def test_audio_transform_none_is_identity(transform: str | None) -> None:
    wav = _chirp(0.3)
    out = ebr.apply_audio_transform(wav, transform)
    assert out.dtype == np.float32 and np.array_equal(out, wav)
    assert ebr.apply_audio_transform(wav.astype(np.float64), transform).dtype == np.float32


def test_audio_transform_rejects_unknown() -> None:
    for bad in ("lp400", "reverse", "REV80"):
        with pytest.raises(ValueError, match="audio_transform"):
            ebr.apply_audio_transform(_chirp(0.1), bad)


def test_lp500_keeps_low_and_kills_high() -> None:
    low, high = _sine(200.0), _sine(2500.0)
    out_low = ebr.apply_audio_transform(low, "lp500")
    # 200 Hz passes almost untouched away from the edges (RMS-matched, zero phase)
    inner = slice(RATE // 10, -RATE // 10)
    assert np.max(np.abs(out_low[inner] - low[inner])) < 0.01
    # mixed signal: the 2500 Hz part is gone; RMS matching rescales the 200 Hz part only
    mixed = (low + high) / 2
    out = ebr.apply_audio_transform(mixed, "lp500").astype(np.float64)
    spectrum = np.abs(np.fft.rfft(out))
    freqs = np.fft.rfftfreq(out.size, 1 / RATE)
    p_low = spectrum[np.argmin(np.abs(freqs - 200))]
    p_high = spectrum[np.argmin(np.abs(freqs - 2500))]
    assert p_high / p_low < 1e-3
    # before RMS matching, a pure 2500 Hz tone loses more than 60 dB away from the edges
    filtered = ebr._lowpass_500(high.astype(np.float64), RATE)
    assert _rms(filtered[inner]) / _rms(high[inner]) < 1e-3
    # and in the final waveform, capped makeup gain prevents amplifying stop-band noise back up
    out_high = ebr.apply_audio_transform(high, "lp500")
    assert _rms(out_high[inner]) / _rms(high[inner]) < 1e-2


@pytest.mark.parametrize("transform,win", [("rev80", 1280), ("rev120", 1920)])
def test_local_reversal_changes_signal_keeps_energy(transform: str, win: int) -> None:
    wav = _chirp(2.0)
    out = ebr.apply_audio_transform(wav, transform)
    assert np.max(np.abs(out - wav)) > 0.1  # a non-symmetric signal really changes
    assert abs(_rms(out) - _rms(wav)) / _rms(wav) < 1e-3  # RMS matched (no clipping at this level)
    # local, not global: the envelope over 0.25 s blocks still rises like the input
    blocks = [_rms(out[i:i + RATE // 4]) for i in range(0, out.size, RATE // 4)]
    assert blocks[-1] > blocks[0] * 1.5
    # interior samples are exactly the reversed frames (Hann 50 % OLA sums to 1): check one frame's middle
    hop = win // 2
    pos = 4 * hop
    window = np.hanning(win + 1)[:-1]
    x = wav.astype(np.float64)
    expect = np.zeros(win)
    expect[:hop] += x[pos - hop:pos + hop][::-1][hop:] * window[hop:]  # second half of the previous frame
    expect[:hop] += x[pos:pos + win][::-1][:hop] * window[:hop]
    raw = ebr._local_reversal(x, RATE, {"rev80": 0.08, "rev120": 0.12}[transform])
    assert np.allclose(raw[pos:pos + hop], expect[:hop], atol=1e-9)
    # sub-frame clips (<= half a frame and < one frame) reverse the real samples and keep full energy
    for seconds in (0.03, 0.05):
        short = _chirp(seconds)
        out_short = ebr.apply_audio_transform(short, transform)
        assert abs(_rms(out_short) - _rms(short)) / _rms(short) < 1e-3
        assert np.allclose(out_short, short[::-1], atol=1e-5)
        assert not np.allclose(out_short, short, atol=1e-3)


def test_audio_transform_clips_peaks() -> None:
    loud = np.clip(_chirp(1.0) * 4, -1.0, 1.0).astype(np.float32)
    for transform in ("lp500", "rev80", "rev120"):
        out = ebr.apply_audio_transform(loud, transform)
        assert np.max(np.abs(out)) <= 0.95 + 1e-7 and np.all(np.isfinite(out))


def _encode_audio(tmp_path: Path, spec: ebr.ArmSpec, wav: np.ndarray) -> np.ndarray:
    sf.write(tmp_path / "t.wav", wav, RATE, subtype="FLOAT")
    seen: dict[str, Any] = {}

    class Processor:
        def apply_chat_template(self, conversation: list[dict[str, Any]], **_: Any) -> str:
            seen["conversation"] = conversation
            return "text"

        def __call__(self, *, text: str, audio: list[Any], images: Any, **_: Any) -> dict[str, Any]:
            seen.update(audio=audio, images=images)
            return {"input_ids": [[1]]}

    adapter = ebr.QwenOmniAdapter(spec, "cpu")
    adapter.processor = Processor()
    adapter._encode({"cue": 1, "target": str(tmp_path / "t.wav"), "context": str(tmp_path / "t.wav")})
    assert seen["images"] is None and len(seen["audio"]) == 1
    seen["prompt"] = seen["conversation"][1]["content"][-1]["text"]
    seen["system"] = seen["conversation"][0]["content"][0]["text"]
    _encode_audio.last = seen  # type: ignore[attr-defined]
    return np.asarray(seen["audio"][0])


@pytest.mark.parametrize("arm,transform", list(WAVE9_ARMS.items()))
def test_qwen_encode_sends_transformed_audio(tmp_path: Path, arm: str, transform: str) -> None:
    wav = _chirp(1.0)
    sent = _encode_audio(tmp_path, ebr.ARM_REGISTRY[arm], wav)
    raw = ebr.load_wav(tmp_path / "t.wav")
    assert np.array_equal(sent, ebr.apply_audio_transform(raw, transform))
    assert not np.allclose(sent, raw, atol=1e-3)
    seen = _encode_audio.last  # type: ignore[attr-defined]
    assert seen["prompt"] == ebr.LOGIT_SINK_MUMBLE_AUDIO_TASK_PROMPT
    assert seen["system"] == ebr.LLM_AUDIO_SYSTEM_PROMPT


@pytest.mark.parametrize("arm", ["qwen25_omni_7b_audio_logit_sink", "qwen25_omni_7b_audio_logit_sink_v2",
                                 "qwen25_omni_7b_audio", "qwen25_omni_7b_audio_anger_gate"])
def test_qwen_encode_untouched_without_transform(tmp_path: Path, arm: str,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_: Any, **__: Any) -> np.ndarray:
        raise AssertionError("apply_audio_transform must not run without audio_transform")

    monkeypatch.setattr(ebr, "apply_audio_transform", boom)
    wav = _chirp(1.0)
    sent = _encode_audio(tmp_path, ebr.ARM_REGISTRY[arm], wav)
    assert np.array_equal(sent, ebr.load_wav(tmp_path / "t.wav"))


def test_qwen_encode_rejects_unknown_transform(tmp_path: Path) -> None:
    spec = ebr.ArmSpec("bad", "Qwen/Qwen2.5-Omni-7B", "QwenOmniAdapter",
                       options={"logit_mode": True, "logit_prompt": "sink_mumble", "audio_transform": "lp9000"})
    with pytest.raises(ValueError, match="audio_transform"):
        _encode_audio(tmp_path, spec, _chirp(0.2))


# ---------------------------------------------------------------------------------------------------------------
# Wave 10A: IHP-Lab/Qwen2-Audio_PCLM_DPO in one forward pass (sink digits, VoxParadox MCQs) + transformers 5.x shims

WAVE10A_ARMS = ("qwen2_audio_dpo_logit_sink", "qwen2_audio_dpo_vp4", "qwen2_audio_dpo_vp_sink")

# arm_prompt_sha256 of every one of the 32 arms before Wave 10A (checked against the committed Wave 9 module)
PRE_WAVE10A_HASHES: dict[str, str | None] = {
    **PRE_WAVE8_HASHES, **PRE_WAVE9_WAVE8_HASHES,
    "qwen25_omni_7b_audio_mumble_lp500": "3b482e569b44f8eec55d411280d042a59bc95d3a6105219968f935b2b8c296ea",
    "qwen25_omni_7b_audio_mumble_rev80": "66c6de744ded4f80363b6e90b438721a793d8bfd959815bafea96e2f717454fa",
    "qwen25_omni_7b_audio_mumble_rev120": "fef61f28391a36f7264b836f944095464fa9b3d3ce9abcaaf79781b714734cd7",
}
WAVE10A_HASHES = {
    "qwen2_audio_dpo_logit_sink": "ea2057df0a6a9547205885b19a247ce2db8e891c15e27dca851536055482cec7",
    "qwen2_audio_dpo_vp4": "d63a5d1e661a68d1259ad7dfe9ab009767ad41838a105a1f5424c3ddda4856c8",
    "qwen2_audio_dpo_vp_sink": "6008567e64aa14158782a1ec07859cd91808dedb5bbc6947fad10d9a6138566b",
}
VP4_TEXT = ("How does the speaker feel in the recording? (A): neutral. (B): happiness. (C): sadness. "
            "(D): anger.")
VP_SINK_TEXT = (
    "How does the speaker feel in the recording? (A): non-speech, music, or noise only (no human voice). "
    "(B): neutral, calm, matter-of-fact, serious reporting, or ordinary conversation. (C): sadness, grief, "
    "crying, or heartbreak. (D): anger, fury, irritation, or sharp frustration. (E): fear, panic, terror, or "
    "acute anxiety. (F): joy, excitement, triumph, or warm happiness. (G): surprise, shock, confusion, "
    "questioning, or sarcasm. (H): disgust or revulsion. (I): weariness, exhaustion, or resignation. "
    "(J): amusement, light laughter, or playful teasing.")


def test_pre_wave10a_hashes_unchanged() -> None:
    assert len(PRE_WAVE10A_HASHES) == 32
    assert set(PRE_WAVE10A_HASHES) | set(WAVE10A_ARMS) == set(ebr.ARM_REGISTRY)
    for arm, expected in PRE_WAVE10A_HASHES.items():
        assert ebr.arm_prompt_sha256(ebr.ARM_REGISTRY[arm]) == expected, arm
    assert PRE_WAVE10A_HASHES["qwen2_audio_dpo"] == _GEN  # the old generation arm is untouched


def test_wave10a_registry_specs() -> None:
    for arm in WAVE10A_ARMS:
        spec = ebr.ARM_REGISTRY[arm]
        assert spec.model_id == "IHP-Lab/Qwen2-Audio_PCLM_DPO" and spec.adapter == "Qwen2AudioAdapter"
        assert spec.audio_mode == "target" and not spec.use_images and not spec.uses_text
        assert spec.options["pclm"] is True and spec.options["logit_mode"] is True
    assert ebr.ARM_REGISTRY["qwen2_audio_dpo_logit_sink"].options == {"pclm": True, "logit_mode": True,
                                                                     "logit_prompt": "sink"}
    assert ebr.ARM_REGISTRY["qwen2_audio_dpo_vp4"].options == {"pclm": True, "logit_mode": True, "vp_mcq": "vp4"}
    assert ebr.ARM_REGISTRY["qwen2_audio_dpo_vp_sink"].options == {"pclm": True, "logit_mode": True,
                                                                  "vp_mcq": "vp_sink"}


def test_wave10a_hashes_distinct_and_frozen() -> None:
    hashes = {arm: ebr.arm_prompt_sha256(ebr.ARM_REGISTRY[arm]) for arm in WAVE10A_ARMS}
    assert hashes == WAVE10A_HASHES
    assert all(isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes.values())
    assert len(set(hashes.values())) == 3
    # the sink arm reads exactly the Qwen-Omni audio sink prompt: apples-to-apples with that arm
    assert hashes["qwen2_audio_dpo_logit_sink"] == PRE_WAVE10A_HASHES["qwen25_omni_7b_audio_logit_sink"]
    older = {h for arm, h in PRE_WAVE10A_HASHES.items() if arm != "qwen25_omni_7b_audio_logit_sink"
             and arm != "qwen25_omni_7b_audio_logit_sink_ctx"}
    assert hashes["qwen2_audio_dpo_vp4"] not in older and hashes["qwen2_audio_dpo_vp_sink"] not in older
    vp4 = "\0".join((ebr.VP_SYSTEM_PROMPT, VP4_TEXT, "prefill=", "vp_mcq=vp4", "letters=(A,(B,(C,(D"))
    assert hashes["qwen2_audio_dpo_vp4"] == hashlib.sha256(vp4.encode()).hexdigest()
    # every hashed piece matters: another prefill or mode gives another hash
    spec = ebr.ARM_REGISTRY["qwen2_audio_dpo_vp4"]
    swapped = ebr.ArmSpec("x", spec.model_id, spec.adapter, options={**spec.options, "vp_mcq": "vp_sink"})
    assert ebr.arm_prompt_sha256(swapped) == hashes["qwen2_audio_dpo_vp_sink"]


def test_vp_mcq_prompts_text_and_letters() -> None:
    assert ebr._vp_mcq_prompts("vp4") == ("You are a helpful assistant.", VP4_TEXT, "", ("(A", "(B", "(C", "(D"))
    system, user, prefill, letters = ebr._vp_mcq_prompts("vp_sink")
    assert (system, user, prefill) == ("You are a helpful assistant.", VP_SINK_TEXT, "")
    # parser order = LOGIT_DIGIT_LABELS: nonspeech, neutral, sad, anger, fear, joy, surprise, disgust, amusement, weary
    assert letters == ("(A", "(B", "(C", "(D", "(E", "(F", "(G", "(H", "(J", "(I")
    assert ebr.LOGIT_DIGIT_LABELS[8] == "amusement" and ebr.LOGIT_DIGIT_LABELS[9] == "weary"
    assert "(J): amusement" in user and "(I): weariness" in user
    # upstream _strip_mcq_options cuts at "(A)": the PCLM gate sees the exact training stem
    for text in (VP4_TEXT, VP_SINK_TEXT):
        assert text.partition("(A)")[0].rstrip() == "How does the speaker feel in the recording?"
    with pytest.raises(ValueError, match="vp_mcq"):
        ebr._vp_mcq_prompts("vp9")


def test_parse_vp4_argmax_scores_and_intensity() -> None:
    out = ebr.parse_vp4_logit_distribution([0.0, 0.0, 0.0, 4.0], {"z_rms": 3.0})
    assert out["core"] == "anger" and out["intensity"] == 3 and not out["parse_failed"] and not out["nonspeech"]
    assert set(out["scores"]) == set(CORE_EMOTIONS)
    assert sum(out["scores"].values()) == pytest.approx(1.0)
    assert all(out["scores"][c] == 0.0 for c in CORE_EMOTIONS if c not in ("neutral", "joy", "sad", "anger"))
    assert out["confidence"] == pytest.approx(math.exp(4) / (math.exp(4) + 3))
    joy = ebr.parse_vp4_logit_distribution([0.0, 2.0, 1.5, -5.0])
    assert joy["core"] == "joy" and joy["alt"] == "sad"
    assert joy["intensity"] == ebr.intensity_from_baseline(None, joy["confidence"])
    neutral = ebr.parse_vp4_logit_distribution([3.0, 0.0, 0.0, 0.0], {"z_rms": 3.0})
    assert neutral["core"] == "neutral" and neutral["intensity"] is None
    tie = ebr.parse_vp4_logit_distribution([0.0, 1.0, 1.0, 0.0])
    assert tie["core"] == "joy"  # ties go to the earlier letter
    assert ebr.parse_vp4_logit_distribution([1.0, 1.0, 1.0, 1.0])["core"] == "neutral"


@pytest.mark.parametrize("logits", [[0.0, float("nan"), 0.0, 0.0], [0.0, 0.0, float("inf"), 0.0],
                                    [0.0, 0.0, 0.0], [0.0] * 10])
def test_parse_vp4_bad_logits(logits: list[float]) -> None:
    out = ebr.parse_vp4_logit_distribution(logits)
    assert out["parse_failed"] and out["core"] == "unknown" and out["confidence"] == 0.0


def _letter_logits(mode: str, **by_letter: float) -> list[float]:
    """Logits in parser order of ``mode``, 0.0 except the given letters (A..J or (A..(J)."""
    tokens = ebr._vp_mcq_prompts(mode)[3]
    return [float(by_letter.get(tok.lstrip("("), by_letter.get(tok, 0.0))) for tok in tokens]


def test_vp_sink_letters_through_digit_parser() -> None:
    nonspeech = ebr.parse_logit_emotion_distribution(_letter_logits("vp_sink", A=5.0))
    assert nonspeech["nonspeech"] and nonspeech["core"] == "neutral"
    amused = ebr.parse_logit_emotion_distribution(_letter_logits("vp_sink", J=5.0), {"z_f0": 1.5})
    assert amused["core"] == "amusement" and amused["intensity"] == 2
    weary = ebr.parse_logit_emotion_distribution(_letter_logits("vp_sink", I=5.0))
    assert weary["core"] == "weary"
    assert ebr.parse_logit_emotion_distribution(_letter_logits("vp_sink", D=5.0))["core"] == "anger"
    assert ebr.parse_logit_emotion_distribution(_letter_logits("vp_sink", G=5.0))["core"] == "surprise"
    bad = _letter_logits("vp_sink", B=1.0)
    bad[3] = float("nan")
    assert ebr.parse_logit_emotion_distribution(bad)["parse_failed"]


class _Qwen2AudioProcessor:
    """Records the conversation, the rendered text and the audio given to a Qwen2-Audio processor."""

    TEMPLATE = "<|im_start|>assistant\n"

    def __init__(self) -> None:
        self.tokenizer = _LetterTokenizer()
        self.seen: dict[str, Any] = {}

    def apply_chat_template(self, conversation: list[dict[str, Any]], *, add_generation_prompt: bool,
                            tokenize: bool) -> str:
        assert add_generation_prompt is True and tokenize is False
        self.seen["conversation"] = conversation
        return "CHAT" + self.TEMPLATE

    def __call__(self, *, text: str, audio: list[Any], sampling_rate: int, **_: Any) -> dict[str, Any]:
        self.seen.update(text=text, audio=audio, sampling_rate=sampling_rate)
        return {"input_ids": [[1]]}


class _LetterTokenizer(_FakeTokenizer):
    VOCAB = {**_FakeTokenizer.VOCAB, **{f"({chr(ord('A') + i)}": 40 + i for i in range(10)}}


@pytest.mark.parametrize("arm,system,user,prefill", [
    ("qwen2_audio_dpo_logit_sink", ebr.LLM_AUDIO_SYSTEM_PROMPT, ebr.LOGIT_SINK_AUDIO_TASK_PROMPT, ""),
    ("qwen2_audio_dpo_vp4", "You are a helpful assistant.", VP4_TEXT, ""),
    ("qwen2_audio_dpo_vp_sink", "You are a helpful assistant.", VP_SINK_TEXT, ""),
    ("qwen2_audio_dpo", ebr.LLM_SYSTEM_PROMPT, None, ""),
])
def test_qwen2_audio_encode(tmp_path: Path, arm: str, system: str, user: str | None, prefill: str) -> None:
    wav = _sine(220.0, 0.5)
    sf.write(tmp_path / "t.wav", wav, RATE, subtype="FLOAT")
    adapter = ebr.make_adapter(arm, "cpu")
    adapter.processor = processor = _Qwen2AudioProcessor()
    adapter._encode({"cue": 1, "target": str(tmp_path / "t.wav"), "context": "unused.wav"})
    seen = processor.seen
    sys_turn, user_turn = seen["conversation"]
    assert sys_turn == {"role": "system", "content": system}
    assert user_turn["content"][0] == {"type": "audio", "audio_url": str(tmp_path / "t.wav")}
    text = user_turn["content"][1]["text"]
    if user is None:
        assert "core=<label>" in text  # the old generation arm keeps its prompt
    else:
        assert text == user
    if arm in ("qwen2_audio_dpo_vp4", "qwen2_audio_dpo_vp_sink"):
        assert text.startswith("How does the speaker feel in the recording? (A): ")
    assert seen["text"] == "CHAT" + _Qwen2AudioProcessor.TEMPLATE + prefill
    assert seen["sampling_rate"] == ebr.SAMPLE_RATE and len(seen["audio"]) == 1
    assert np.array_equal(seen["audio"][0], ebr.load_wav(tmp_path / "t.wav"))


def test_qwen2_audio_logit_mode_rejects_text_or_images() -> None:
    spec = ebr.ArmSpec("x", "IHP-Lab/Qwen2-Audio_PCLM_DPO", "Qwen2AudioAdapter", modalities=("audio", "text"),
                       uses_text=True, options={"pclm": True, "logit_mode": True, "vp_mcq": "vp4"})
    with pytest.raises(ValueError, match="audio-only"):
        ebr.Qwen2AudioAdapter(spec, "cpu")._prompt({"cue": 1})


class _FakePclm:
    def __init__(self, gates: list[float]) -> None:
        self.gates = gates
        self.calls: list[tuple[Any, ...]] = []

    def get_gates(self, input_ids: Any, audio_token_id: int, tokenizer: Any) -> Any:
        import torch

        self.calls.append((input_ids.tolist(), audio_token_id, tokenizer, torch.is_inference_mode_enabled()))
        return torch.tensor([self.gates])


def _fake_qwen2(arm: str, monkeypatch: pytest.MonkeyPatch, logit_by_id: dict[int, float],
                pclm: _FakePclm | None = None) -> ebr.Qwen2AudioAdapter:
    torch = pytest.importorskip("torch")

    class Model:
        dtype = None
        device = "cpu"
        config = type("Cfg", (), {"audio_token_id": 151646})()

        def __init__(self) -> None:
            self.forward_kwargs: list[dict[str, Any]] = []
            if pclm is not None:
                self.pclm = pclm

        def generate(self, *_: Any, **__: Any) -> Any:
            raise AssertionError("logit mode must not call generate()")

        def __call__(self, input_ids: Any, **kwargs: Any) -> Any:
            self.forward_kwargs.append(dict(kwargs))
            logits = torch.full((1, input_ids.shape[1], 200), -50.0)
            for token_id, value in logit_by_id.items():
                logits[0, -1, token_id] = value
            return type("Out", (), {"logits": logits})()

    adapter = ebr.make_adapter(arm, "cpu")
    assert isinstance(adapter, ebr.Qwen2AudioAdapter)
    adapter.model, adapter.processor = Model(), _Qwen2AudioProcessor()
    monkeypatch.setattr(adapter, "_encode", lambda clip: {"input_ids": torch.tensor([[1, 2, 3]])})
    return adapter


def test_qwen2_audio_vp4_one_forward_reads_letters(monkeypatch: pytest.MonkeyPatch) -> None:
    # A..D are ids 40..43; a huge digit / other-letter logit must be ignored
    adapter = _fake_qwen2("qwen2_audio_dpo_vp4", monkeypatch,
                          {40: 0.0, 41: 0.0, 42: 3.0, 43: 1.0, 15: 99.0, 44: 99.0})
    out = adapter.predict({"cue": 1, "baseline": {"z_rms": 0.5}})
    assert out["core"] == "sad" and out["intensity"] == 1 and out["alt"] is None
    expected = ebr.parse_vp4_logit_distribution([0.0, 0.0, 3.0, 1.0], {"z_rms": 0.5})
    assert out["scores"] == pytest.approx(expected["scores"])
    assert adapter.model.forward_kwargs == [{"use_cache": False}]
    assert not any(k.startswith("pclm_gate_") for k in out.get("events") or {})


def test_qwen2_audio_vp_sink_reads_letters_in_digit_order(monkeypatch: pytest.MonkeyPatch) -> None:
    # J (id 49) is amusement, digit slot 8; I (id 48) is weary, digit slot 9
    adapter = _fake_qwen2("qwen2_audio_dpo_vp_sink", monkeypatch, {**{40 + i: 0.0 for i in range(10)}, 49: 5.0})
    out = adapter.predict({"cue": 1})
    assert out["core"] == "amusement" and adapter.model.forward_kwargs == [{"use_cache": False}]
    adapter = _fake_qwen2("qwen2_audio_dpo_vp_sink", monkeypatch, {**{40 + i: 0.0 for i in range(10)}, 40: 5.0})
    assert adapter.predict({"cue": 1})["nonspeech"] is True


def test_qwen2_audio_logit_sink_reads_digits_and_records_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    pclm = _FakePclm([0.1, 0.2, 0.3, 0.25, 0.15])
    digits = {15 + d: 0.0 for d in range(10)}
    adapter = _fake_qwen2("qwen2_audio_dpo_logit_sink", monkeypatch, {**digits, 18: 6.0, 40: 99.0}, pclm)
    out = adapter.predict({"cue": 1})
    assert out["core"] == "anger" and adapter.model.forward_kwargs == [{"use_cache": False}]
    (call,) = pclm.calls
    assert call[0] == [[1, 2, 3]] and call[1] == 151646 and call[2] is adapter.processor.tokenizer and call[3]
    gates = {k: v for k, v in out["events"].items() if k.startswith("pclm_gate_")}
    assert gates == pytest.approx({f"pclm_gate_{i}": g for i, g in enumerate(pclm.gates)})
    assert out["events"]["speech"] > 0.9  # the digit parser's own events stay
    final = ebr.finalize_prediction({"cue": 1}, out)
    assert final["raw"]["events"]["pclm_gate_2"] == pytest.approx(0.3)


def test_qwen2_audio_gate_failure_is_only_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")

    class Broken(_FakePclm):
        def get_gates(self, *_: Any) -> Any:
            raise RuntimeError("boom")

    class NanGates(_FakePclm):
        def get_gates(self, *_: Any) -> Any:
            return torch.tensor([[0.5, float("nan")]])

    class OneDGates(_FakePclm):
        def get_gates(self, *_: Any) -> Any:
            return torch.tensor([0.25, 0.75])

    adapter = _fake_qwen2("qwen2_audio_dpo_vp4", monkeypatch, {40: 2.0, 41: 0.0, 42: 0.0, 43: 0.0}, Broken([]))
    out = adapter.predict({"cue": 1})
    assert out["core"] == "neutral" and not any(k.startswith("pclm_gate_") for k in out["events"])

    adapter_nan = _fake_qwen2("qwen2_audio_dpo_vp4", monkeypatch, {40: 2.0, 41: 0.0, 42: 0.0, 43: 0.0}, NanGates([]))
    out_nan = adapter_nan.predict({"cue": 1})
    assert out_nan["core"] == "neutral" and not any(k.startswith("pclm_gate_") for k in out_nan["events"])

    adapter_1d = _fake_qwen2("qwen2_audio_dpo_vp4", monkeypatch, {40: 2.0, 41: 0.0, 42: 0.0, 43: 0.0}, OneDGates([]))
    out_1d = adapter_1d.predict({"cue": 1})
    assert out_1d["events"]["pclm_gate_0"] == pytest.approx(0.25)
    assert out_1d["events"]["pclm_gate_1"] == pytest.approx(0.75)


def test_qwen2_audio_generation_arm_still_generates(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    adapter = ebr.make_adapter("qwen2_audio_dpo", "cpu")

    class Cfg:
        do_sample, temperature, top_p, top_k, num_beams, max_new_tokens = False, None, None, None, 1, 8

    class Model:
        generation_config = Cfg()
        dtype = None
        device = "cpu"

        def generate(self, input_ids: Any, **_: Any) -> Any:
            return torch.cat([input_ids, torch.tensor([[7]])], dim=1)

        def __call__(self, *_: Any, **__: Any) -> Any:
            raise AssertionError("the generation arm has no logit pass")

    adapter.model, adapter.processor = Model(), _FakeProcessor(["core=joy|int=2|del=none|conf=0.7"])
    monkeypatch.setattr(adapter, "_encode", lambda clip: {"input_ids": torch.tensor([[1, 2]])})
    assert adapter.predict({"cue": 1})["core"] == "joy"


# --- load(): transformers 5.x compat shims -------------------------------------------------------------------


def _install_fake_pclm(monkeypatch: pytest.MonkeyPatch, *, meta_param: bool = False) -> dict[str, Any]:
    """A fake upstream module + PCLM model class that hits all three transformers 5.x issues during load."""
    import sys
    import types

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    seen: dict[str, Any] = {"bert_models": [], "bert_tokenizers": [], "auto_calls": [], "tie": []}
    module = types.ModuleType("fake_voxparadox_modeling")

    class AutoModel:
        @staticmethod
        def from_pretrained(name: str, *_: Any, **__: Any) -> Any:
            seen["auto_calls"].append(("model", name))
            raise ValueError("config.json has no model_type")

        @staticmethod
        def from_config(config: Any) -> str:
            seen["auto_calls"].append(("from_config", config))
            return "audio_tower"

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(name: str, *_: Any, **__: Any) -> Any:
            seen["auto_calls"].append(("tokenizer", name))
            if "bert" in name:
                raise ValueError("fast tokenizer conversion failed")
            return "llm_tokenizer"

    class FakeBertConfig:
        @staticmethod
        def from_pretrained(name: str) -> str:
            return f"config:{name}"

    class FakeBertModel:
        def __init__(self, config: Any) -> None:
            seen["bert_models"].append(("init", config, torch.get_default_device().type))

        @staticmethod
        def from_pretrained(name: str, *_: Any, **__: Any) -> str:
            seen["bert_models"].append(("from_pretrained", name))
            return "bert"

    class FakeBertTokenizer:
        @staticmethod
        def from_pretrained(name: str, *_: Any, **__: Any) -> str:
            seen["bert_tokenizers"].append(name)
            return "bert_tokenizer"

    class LanguageModel:
        def tie_weights(self, *args: Any, **kwargs: Any) -> None:
            seen["tie"].append((args, kwargs))

    class Param:
        def __init__(self, device: str) -> None:
            self.device = torch.device(device)

    class UpstreamModel:  # mimics modeling_qwen2audio.Qwen2AudioForConditionalGeneration
        def __init__(self, config: Any) -> None:
            self.pad_token_id = config.pad_token_id if config.pad_token_id is not None else -1
            self.config = config
            self.audio_tower = module.AutoModel.from_config("audio_cfg")
            self.text_encoder = module.AutoModel.from_pretrained("prajjwal1/bert-small")
            self.bert_tokenizer = module.AutoTokenizer.from_pretrained("prajjwal1/bert-small")
            self.language_model = LanguageModel()
            self.calls: list[Any] = []

        def tie_weights(self) -> None:  # the upstream 0-argument override
            raise AssertionError("transformers 5.x passes arguments here")

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> Any:
            seen["from_pretrained"] = (cls, model_id, kwargs)
            config = types.SimpleNamespace(audio_token_id=151646)  # no pad_token_id, like 5.x Qwen2AudioConfig
            with torch.device("meta"):
                model = cls(config)
            model.tie_weights(missing_keys=set(), recompute_mapping=False)
            return model

        def named_parameters(self) -> list[tuple[str, Any]]:
            return [("language_model.layers.0.w", Param("cpu")), ("pclm.gate_mlp.0.weight", Param("cpu")),
                    ("pclm.text_encoder.embeddings.weight", Param("meta" if meta_param else "cpu")),
                    ("sound_mid_mm_projectors.5.linear.weight", Param("cpu"))]

        def eval(self) -> Any:
            return self

        def set_llm_tokenizer(self, tokenizer: Any) -> None:
            self.calls.append(("set_llm_tokenizer", tokenizer))

        def validate_pclm_weights(self) -> None:
            self.calls.append(("validate_pclm_weights",))

    UpstreamModel.__module__ = module.__name__
    module.AutoModel, module.AutoTokenizer, module.UpstreamModel = AutoModel, AutoTokenizer, UpstreamModel
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(ebr, "_load_pclm_class", lambda: UpstreamModel)
    monkeypatch.setattr(transformers, "BertConfig", FakeBertConfig)
    monkeypatch.setattr(transformers, "BertModel", FakeBertModel)
    monkeypatch.setattr(transformers, "BertTokenizer", FakeBertTokenizer)
    processor = types.SimpleNamespace(tokenizer="qwen_tokenizer")
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *_a, **_k: processor)
    seen.update(module=module, AutoModel=AutoModel, AutoTokenizer=AutoTokenizer, upstream=UpstreamModel)
    return seen


def test_qwen2_audio_pclm_load_compat(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _install_fake_pclm(monkeypatch)
    adapter = ebr.make_adapter("qwen2_audio_dpo_vp4", "cpu")
    adapter.load()
    model = adapter.model
    cls, model_id, kwargs = seen["from_pretrained"]
    assert issubclass(cls, seen["upstream"]) and cls is not seen["upstream"] and model_id == adapter.spec.model_id
    assert "quantization_config" not in kwargs  # cpu: no 4-bit
    assert model.config.pad_token_id is None and model.pad_token_id == -1  # 1. pad_token_id default
    assert seen["tie"] == [((), {"missing_keys": set(), "recompute_mapping": False})]  # 2. tie_weights(*a, **kw)
    # 3. nested BERT loads: empty BertModel on meta, slow tokenizer fallback, from_config passes through
    assert seen["bert_models"] == [("init", "config:prajjwal1/bert-small", "meta")]
    assert seen["bert_tokenizers"] == ["prajjwal1/bert-small"]
    assert model.audio_tower == "audio_tower" and model.text_encoder is not None
    assert ("model", "prajjwal1/bert-small") not in seen["auto_calls"]
    assert model.calls == [("set_llm_tokenizer", "qwen_tokenizer"), ("validate_pclm_weights",)]
    # the patch is scoped to from_pretrained: the module gets its own loaders back
    assert seen["module"].AutoModel is seen["AutoModel"] and seen["module"].AutoTokenizer is seen["AutoTokenizer"]


def test_pclm_bert_patch_off_meta_and_non_bert(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _install_fake_pclm(monkeypatch)
    module = seen["module"]
    with ebr.pclm_bert_loader_patch(seen["upstream"]):
        assert module.AutoModel.from_pretrained("prajjwal1/bert-small") == "bert"
        with pytest.raises(ValueError, match="model_type"):
            module.AutoModel.from_pretrained("some/other-model")
        assert module.AutoTokenizer.from_pretrained("Qwen/Qwen2-Audio") == "llm_tokenizer"
        assert module.AutoModel.from_config("x") == "audio_tower"
    assert seen["bert_models"] == [("from_pretrained", "prajjwal1/bert-small")]
    assert module.AutoModel is seen["AutoModel"]
    with pytest.raises(RuntimeError, match="inside"):
        with ebr.pclm_bert_loader_patch(seen["upstream"]):
            raise RuntimeError("inside")
    assert module.AutoModel is seen["AutoModel"] and module.AutoTokenizer is seen["AutoTokenizer"]


def test_qwen2_audio_pclm_load_refuses_meta_params(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_pclm(monkeypatch, meta_param=True)
    adapter = ebr.make_adapter("qwen2_audio_dpo_logit_sink", "cpu")
    with pytest.raises(RuntimeError, match="meta device"):
        adapter.load()
    assert adapter.model is None


def test_qwen2_audio_pclm_load_refuses_missing_pclm_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _install_fake_pclm(monkeypatch)
    orig = seen["upstream"].from_pretrained

    @classmethod  # type: ignore[misc]
    def missing_weight(cls: Any, model_id: str, **kwargs: Any) -> Any:
        model = orig.__func__(cls, model_id, **kwargs)
        return model, {"missing_keys": ["pclm.gate_mlp.0.weight"], "mismatched_keys": []}

    monkeypatch.setattr(seen["upstream"], "from_pretrained", missing_weight)
    with pytest.raises(RuntimeError, match="PCLM weights"):
        ebr.make_adapter("qwen2_audio_dpo_vp4", "cpu").load()

    @classmethod  # type: ignore[misc]
    def only_buffers(cls: Any, model_id: str, **kwargs: Any) -> Any:
        model = orig.__func__(cls, model_id, **kwargs)
        return model, {"missing_keys": ["pclm.text_encoder.embeddings.position_ids"], "mismatched_keys": []}

    monkeypatch.setattr(seen["upstream"], "from_pretrained", only_buffers)
    adapter = ebr.make_adapter("qwen2_audio_dpo_vp4", "cpu")
    adapter.load()
    assert adapter.model is not None


def test_qwen2_audio_pclm_bnb_skip_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    for arm in ("qwen2_audio_dpo", *WAVE10A_ARMS):
        assert ebr.make_adapter(arm, "cuda").bnb_skip_modules == (
            "audio_tower", "multi_modal_projector", "pclm", "sound_mid_mm_projectors")
    assert ebr.make_adapter("qwen2_audio_stock", "cuda").bnb_skip_modules == ("audio_tower", "multi_modal_projector")
    transformers = pytest.importorskip("transformers")
    got: dict[str, Any] = {}

    class FakeBnb:
        def __init__(self, **kwargs: Any) -> None:
            got.update(kwargs)

    monkeypatch.setattr(transformers, "BitsAndBytesConfig", FakeBnb)
    monkeypatch.setitem(__import__("sys").modules, "bitsandbytes", object())
    ebr.make_adapter("qwen2_audio_dpo_vp4", "cuda")._bnb_4bit()
    assert got["llm_int8_skip_modules"] == ["audio_tower", "multi_modal_projector", "pclm",
                                           "sound_mid_mm_projectors"]


@pytest.mark.parametrize("arm", WAVE10A_ARMS)
def test_wave10a_arms_fail_closed_without_pclm(monkeypatch: pytest.MonkeyPatch, arm: str) -> None:
    monkeypatch.delenv("PCLM_REPO", raising=False)
    monkeypatch.delenv("PCLM_MODEL_CLASS", raising=False)
    with pytest.raises(RuntimeError, match="PCLM_REPO"):
        ebr.make_adapter(arm, "cuda").load()
