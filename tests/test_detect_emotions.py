"""Two-stage emotion detector: cue loading, routing, fusion, the document contract, cold-verify (no real models)."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import av
import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from research import detect_emotions as de
from research import emotion_bench_run as ebr

RATE = 16_000
SECRET = "SECRET_TRANSCRIPT"
N_CUES = 12
CUE_KEYS = {
    "episode_dir", "episode", "show", "show_type", "source", "duration_s", "cue", "speaker", "start_s", "end_s",
    "text", "ru_text", "acoustics", "baseline", "base_guards", "shortlisted", "shortlist_reasons", "stage1",
    "stage2_fastgen", "stage2_logit", "variants", "primary_variant", "prediction", "fusion_reason",
    "fusion_reasons", "n_frames",
}
PREDICTION_KEYS = {"cue", "core", "alt", "intensity", "delivery", "confidence", "guard", "final", "raw"}


# ---------------------------------------------------------------------------------------------------------------
# a synthetic episode


def _make_episode(root: Path, name: str = "Survivor.S48E01", *, shape: str = "list", offset_s: float = 0.0,
                  russian: bool = True, n: int = N_CUES) -> Path:
    """One-second tones every two seconds; cue indexes start at 1, as ``srt_to_json`` writes them."""
    directory = root / name
    directory.mkdir(parents=True)
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.0005, n * 2 * RATE)
    cues, translated = [], []
    for i in range(n):
        begin = i * 2 * RATE + RATE // 2
        level = 0.4 if i == n - 1 else 0.05 * (1 + 0.1 * (i % 3))
        audio[begin:begin + RATE] += level * np.sin(2 * np.pi * (150 + 4 * i) * np.arange(RATE) / RATE)
        start = int((offset_s + i * 2 + 0.5) * 1000)
        cues.append({"index": i + 1, "start": start, "end": start + 1000, "duration": 1000,
                     "text": [SECRET, f"line {i + 1}"], "speaker": "S01"})
        translated.append({"index": i + 1, "text": [f"реплика {i + 1}"]})
    sf.write(directory / "audio.wav", audio, RATE, subtype="PCM_16")
    payload: Any = cues if shape == "list" else {"cues": cues}
    (directory / "subs.en.json").write_text(json.dumps(payload), encoding="utf-8")
    if russian:
        (directory / "subs.ru.json").write_text(json.dumps(translated[::-1], ensure_ascii=False), encoding="utf-8")
    (directory / "source.json").write_text(
        json.dumps({"media": str(root / f"{name}.mkv"), "start": offset_s, "audio_stream": 0}), encoding="utf-8")
    return directory


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {str(p.relative_to(directory)): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


# ---------------------------------------------------------------------------------------------------------------
# cue loading and selection


@pytest.mark.parametrize("shape", ["list", "dict"])
def test_load_episode_shapes_and_russian_text(tmp_path: Path, shape: str) -> None:
    episode, rows = de.load_episode(_make_episode(tmp_path, shape=shape))
    assert episode["total_cues"] == N_CUES and episode["show"] == "Survivor"
    assert episode["duration_s"] == pytest.approx(24.0)
    assert [r["cue"] for r in rows] == list(range(1, N_CUES + 1))
    assert rows[2]["ru_text"] == "реплика 3"  # matched by index: the Russian file is in reverse order
    assert rows[2]["text"] == f"{SECRET} line 3"
    assert (rows[2]["start_s"], rows[2]["end_s"]) == (4.5, 5.5)


def test_load_episode_without_russian_and_without_indexes(tmp_path: Path) -> None:
    directory = _make_episode(tmp_path, russian=False)
    cues = [{"start_s": i * 2 + 0.5, "end_s": i * 2 + 1.5, "text": "x", "speaker": "S01"} for i in range(3)]
    (directory / "subs.en.json").write_text(json.dumps({"cues": cues}), encoding="utf-8")
    _, rows = de.load_episode(directory)
    assert [(r["cue"], r["start_s"], r["ru_text"]) for r in rows] == [(0, 0.5, ""), (1, 2.5, ""), (2, 4.5, "")]


def test_source_start_moves_cues_to_the_audio_clock(tmp_path: Path) -> None:
    _, rows = de.load_episode(_make_episode(tmp_path, offset_s=100.0))
    assert rows[0]["start_s"] == pytest.approx(0.5)
    assert len(rows) == N_CUES


def test_cue_outside_the_audio_is_skipped_and_a_tail_is_clipped(tmp_path: Path) -> None:
    directory = _make_episode(tmp_path, n=3)
    cues = json.loads((directory / "subs.en.json").read_text(encoding="utf-8"))
    cues[1].update(start=90_000, end=91_000)
    cues[2].update(end=99_000)
    (directory / "subs.en.json").write_text(json.dumps(cues), encoding="utf-8")
    episode, rows = de.load_episode(directory)
    assert episode["total_cues"] == 3
    assert [r["cue"] for r in rows] == [1, 3]
    assert rows[1]["end_s"] == pytest.approx(6.0)


def test_duplicate_cue_index_is_an_error(tmp_path: Path) -> None:
    directory = _make_episode(tmp_path, n=3)
    cues = json.loads((directory / "subs.en.json").read_text(encoding="utf-8"))
    cues[1]["index"] = 1
    (directory / "subs.en.json").write_text(json.dumps(cues), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate cue index 1"):
        de.load_episode(directory)


def test_missing_episode_file(tmp_path: Path) -> None:
    directory = _make_episode(tmp_path)
    (directory / "source.json").unlink()
    with pytest.raises(FileNotFoundError, match="source.json"):
        de.load_episode(directory)


def test_exclusions_use_resolved_media_and_cue(tmp_path: Path) -> None:
    episode, rows = de.load_episode(_make_episode(tmp_path))
    (tmp_path / "sub").mkdir()
    media = Path(episode["media"])
    clips = {"schema": "emotion_clips/1", "clips": [
        {"cue": 2, "episode": str(tmp_path / "sub" / ".." / media.name)},
        {"cue": "3", "source": {"media": str(media)}},
        {"cue": 4, "episode": "/another/show.mkv"}]}
    (tmp_path / "clips.json").write_text(json.dumps(clips), encoding="utf-8")
    excluded = de.load_exclusions(tmp_path / "clips.json")
    chosen = [r["cue"] for r in de.select_cues(rows, excluded=excluded)]
    assert chosen == [1, *range(4, N_CUES + 1)]
    # no seed may bring an excluded cue back
    assert not {2, 3} & {r["cue"] for seed in range(30)
                         for r in de.select_cues(rows, excluded=excluded, sample_cues=5, seed=seed)}


def test_sampling_is_deterministic_and_spread_over_the_episode(tmp_path: Path) -> None:
    _, rows = de.load_episode(_make_episode(tmp_path))
    first = [r["cue"] for r in de.select_cues(rows, sample_cues=4, seed=7)]
    assert first == [r["cue"] for r in de.select_cues(rows, sample_cues=4, seed=7)]
    assert [(cue - 1) // 3 for cue in first] == [0, 1, 2, 3]  # one from each quarter
    assert len({tuple(r["cue"] for r in de.select_cues(rows, sample_cues=4, seed=s)) for s in range(10)}) > 1
    assert len(de.select_cues(rows, sample_cues=99)) == N_CUES


def test_sampling_skips_captions() -> None:
    rows = [{"cue": i, "episode": "m", "source": {}, "base_guards": ["caption"] if i % 2 else []} for i in range(10)]
    assert all(r["cue"] % 2 == 0 for r in de.select_cues(rows, sample_cues=5))
    assert len(de.select_cues(rows)) == 10


def test_start_max_and_exact_cues(tmp_path: Path) -> None:
    _, rows = de.load_episode(_make_episode(tmp_path))
    assert [r["cue"] for r in de.select_cues(rows, start_cue=5, max_cues=2)] == [5, 6]
    assert [r["cue"] for r in de.select_cues(rows, cues=[9, 2], sample_cues=1)] == [2, 9]
    with pytest.raises(ValueError, match="99"):
        de.select_cues(rows, cues=[99])


def test_baselines_cover_the_whole_episode_before_sampling(tmp_path: Path) -> None:
    _, rows = de.load_episode(_make_episode(tmp_path))
    full = {r["cue"]: r["baseline"] for r in rows}
    for row in de.select_cues(rows, sample_cues=2, seed=1):
        assert row["baseline"] == full[row["cue"]]
        assert row["baseline"]["pool_size"] == N_CUES - 1
    assert full[N_CUES]["z_rms"] > 1.8  # the last cue is 8x louder than its speaker's usual
    assert "pool_ids" not in full[1]


@pytest.mark.parametrize(("texts", "expected"), [
    (("/x/Death_Note/ep",), "anime"), (("/x/Death.Note.01.mkv",), "anime"), (("/x/anime/Naruto.mkv",), "anime"),
    (("/x/Superman.Doomsday.2007.mkv",), "animation"), (("/x/Cartoons", "/y/cartoon/a"), "animation"),
    (("/x/Survivor.S48E01.mkv",), "live_action"), (("/x/reanimed.mkv",), "live_action"),
])
def test_show_type_detection(texts: tuple[str, ...], expected: str) -> None:
    assert de.detect_show_type(*texts) == expected


@pytest.mark.parametrize(("directory", "media", "expected"), [
    ("/o/STT_Season_48/e", "/v/Survivor.S48E08.A.Rift.720p.mkv", "Survivor"),
    ("/o/e", "/v/survivor.s47e10.1080p.web.mkv", "Survivor"),
    ("/o/e", "/v/The.Amazing.Race.S01E02 - Divide.avi", "Amazing Race"),
    ("/o/Death_Note/e", "/v/Death Note - 01 [BDRemux].mkv", "Death Note"),
    ("/o/e", "/v/Superman.Doomsday.2007.mkv", "Superman Doomsday"),
    ("/o/e", "/v/The.Office.S02E03.1080p.mkv", "The Office"),
    ("/o/e", "/v/The Wire/Season 1/S01E01.mkv", "The Wire"),
    ("/o/STT_The Wire/S01E01", "/v/The Wire/S01E01.mkv", "The Wire"),
    ("/o/e", "/v/Survivor/Season 1/S01E01.mkv", "Survivor"),
    ("/o/Survivor/S01E01", "/v/Season 1/S01E01.mkv", "Survivor"),
])
def test_infer_show(directory: str, media: str, expected: str) -> None:
    assert de.infer_show(directory, media) == expected


# ---------------------------------------------------------------------------------------------------------------
# routing


def _prediction(core: str = "neutral", confidence: float = 0.9, *, intensity: int | None = None,
                clip: Mapping[str, Any] | None = None, min_confidence: float = 0.0, apply_base_guards: bool = False,
                **output: Any) -> dict[str, Any]:
    """A canonical prediction as both stages produce it."""
    out = {"core": core, "intensity": intensity or (None if core == "neutral" else 2), "confidence": confidence,
           "scores": {"neutral": 1.0} if core == "neutral" else {core: confidence, "neutral": 1 - confidence},
           **output}
    return ebr.finalize_prediction(clip or {"cue": 7}, out, min_confidence=min_confidence,
                                   apply_base_guards=apply_base_guards)


CALM = {"z_rms": 0.1, "z_f0": None}


def test_calm_cue_is_not_shortlisted() -> None:
    assert de.should_shortlist(_prediction(), CALM) == (False, [], "not_shortlisted")
    assert de.should_shortlist(_prediction(), None) == (False, [], "not_shortlisted")


@pytest.mark.parametrize(("stage1", "baseline", "reasons"), [
    (_prediction("anger", 0.40, scores={"anger": 0.2, "neutral": 0.8}), CALM, ["s1_emotion"]),
    (_prediction("anger", 0.39, scores={"anger": 0.2, "neutral": 0.8}), CALM, []),
    (_prediction("neutral", 0.6, scores={"neutral": 0.6}), CALM, ["s1_uncertain"]),
    (_prediction("neutral", 0.7, scores={"neutral": 0.7}), CALM, []),
    (_prediction(events={"speech": 0.9, "groan": 0.9, "crowd": 0.9}), CALM, []),
    (_prediction(), {"z_rms": 1.8, "z_f0": 0.0}, ["acoustic_shift"]),
    (_prediction(), {"z_rms": None, "z_f0": -1.9}, ["acoustic_shift"]),
    (_prediction(), {"z_rms": 1.79, "z_f0": -1.79}, []),
    (_prediction("fear", 0.9, events={"cry": 0.5}), {"z_rms": 3.0},
     ["s1_emotion", "s1_uncertain", "ast_event", "acoustic_shift"]),
])
def test_shortlist_triggers(stage1: dict[str, Any], baseline: dict[str, Any], reasons: list[str]) -> None:
    decision = de.should_shortlist(stage1, baseline)
    assert decision.reasons == reasons
    assert decision.shortlisted is bool(reasons)
    assert decision.fusion_reason == (None if reasons else "not_shortlisted")


@pytest.mark.parametrize("event", ["laugh", "cry", "whisper", "shout", "sigh", "gasp"])
def test_each_paralinguistic_event_triggers(event: str) -> None:
    assert de.should_shortlist(_prediction(events={event: 0.25}), CALM).reasons == ["ast_event"]
    assert not de.should_shortlist(_prediction(events={event: 0.24}), CALM).shortlisted


def test_thresholds_are_configurable() -> None:
    stage1 = _prediction("joy", 0.5, events={"laugh": 0.3})
    assert de.should_shortlist(stage1, {"z_rms": 2.0}, s1_emo_min=0.6, s1_uncertain_min=0.6, ast_event_min=0.4,
                               z_threshold=2.5) == (False, [], "not_shortlisted")


@pytest.mark.parametrize("guard", ["too_short", "overlap", "noise", "caption"])
def test_base_guards_suppress_only_when_applied(guard: str) -> None:
    clip = {"cue": 7, "base_guards": [guard]}
    guarded = _prediction("anger", 0.9, clip=clip, apply_base_guards=True)
    assert de.should_shortlist(guarded, {"z_rms": 4.0}, apply_base_guards=True) == (False, [], "stage1_guard")
    assert de.should_shortlist(_prediction("anger", 0.9, clip=clip), CALM).shortlisted


@pytest.mark.parametrize("apply_base_guards", [True, False])
def test_music_always_stops_at_stage1(apply_base_guards: bool) -> None:
    stopped = (False, [], "stage1_music_guard")
    music = _prediction("anger", 0.9, events={"music": 0.9, "speech": 0.05, "shout": 0.9})
    assert music["guard"] == ["music"]
    assert de.should_shortlist(music, {"z_rms": 4.0}, apply_base_guards=apply_base_guards) == stopped
    # either sign is enough
    only_guard = {**music, "raw": {**music["raw"], "nonspeech": False}}
    only_flag = {**music, "guard": []}
    for stage1 in (only_guard, only_flag):
        assert de.should_shortlist(stage1, CALM, apply_base_guards=apply_base_guards) == stopped


def test_low_confidence_does_not_stop_at_stage1() -> None:
    unsure = _prediction("anger", 0.45, min_confidence=0.5)
    assert unsure["guard"] == ["low_confidence"]
    assert de.should_shortlist(unsure, CALM, apply_base_guards=True).shortlisted


def test_base_guards_are_on_by_default() -> None:
    parser = de.build_parser()
    assert parser.parse_args([]).apply_base_guards is True
    assert parser.parse_args(["--no-apply-base-guards"]).apply_base_guards is False


# ---------------------------------------------------------------------------------------------------------------
# fusion


def test_ast_delivery_is_merged_in_canonical_order() -> None:
    stage1 = _prediction("neutral", delivery=["laugh", "shout"])
    stage2 = _prediction("anger", 0.8, delivery=["firm", "tense", "shout"])
    fused, reason = de.fuse_predictions(stage1, stage2, show_type="live_action")
    assert reason == "stage2"
    assert (fused["core"], fused["intensity"], fused["confidence"]) == ("anger", 2, 0.8)
    assert fused["delivery"] == fused["raw"]["delivery"] == ["shout", "laugh", "tense", "firm"]
    assert fused["final"] == {"tts_mood": "angry", "strength": 2, "whisper": False, "shout": True}
    assert PREDICTION_KEYS <= set(fused)
    assert stage2["delivery"] == ["shout", "tense", "firm"]  # inputs stay untouched


@pytest.mark.parametrize(("show_type", "confidence", "options", "core", "reason"), [
    ("anime", 0.65, {}, "fear", "anime_audio_fallback"),
    ("anime", 0.64, {}, "neutral", "stage2"),
    ("anime", 0.99, {"anime_audio_fallback": False}, "neutral", "stage2"),
    ("anime", 0.80, {"anime_s1_conf_min": 0.9}, "neutral", "stage2"),
    ("live_action", 0.99, {}, "neutral", "stage2"),
    ("animation", 0.99, {}, "neutral", "stage2"),
])
def test_anime_audio_fallback(show_type: str, confidence: float, options: dict[str, Any], core: str,
                              reason: str) -> None:
    stage1 = _prediction("fear", confidence, intensity=3, delivery=["whisper"])
    fused, why = de.fuse_predictions(stage1, _prediction(), show_type=show_type, **options)
    assert (fused["core"], why) == (core, reason)
    assert fused["delivery"] == ["whisper"]
    if core == "fear":
        assert (fused["intensity"], fused["confidence"], fused["raw"]["scores"]) == (
            3, confidence, stage1["raw"]["scores"])


def test_anime_fallback_needs_a_neutral_speaking_stage2_and_an_emotional_stage1() -> None:
    stage1 = _prediction("fear", 0.9)
    sad, reason = de.fuse_predictions(stage1, _prediction("sad", 0.5), show_type="anime")
    assert (sad["core"], reason) == ("sad", "stage2")
    silent, reason = de.fuse_predictions(stage1, _prediction(nonspeech=True), show_type="anime")
    assert (silent["core"], silent["guard"], reason) == ("neutral", ["music"], "stage2")
    assert de.fuse_predictions(_prediction(), _prediction(), show_type="anime")[1] == "stage2"


@pytest.mark.parametrize("show_type", ["live_action", "anime"])
def test_unreadable_stage2_falls_back_to_stage1(show_type: str) -> None:
    stage1 = _prediction("joy", 0.5, delivery=["laugh"])
    stage2 = ebr.finalize_prediction({"cue": 7}, ebr.parse_llm_emotion_response("I cannot tell what this is, sorry"))
    assert stage2["raw"]["parse_failed"]
    fused, reason = de.fuse_predictions(stage1, stage2, show_type=show_type)
    assert (fused["core"], fused["delivery"], fused["guard"], reason) == (
        "joy", ["laugh"], [], "stage2_parse_fallback")


def test_nonspeech_digit_adds_the_music_guard() -> None:
    logits = [9.0] + [0.0] * 9
    stage2 = ebr.finalize_prediction({"cue": 7}, ebr.parse_logit_emotion_distribution(logits))
    fused, _ = de.fuse_predictions(_prediction("anger", 0.9, delivery=["shout"]), stage2, show_type="live_action")
    assert (fused["core"], fused["guard"], fused["delivery"]) == ("neutral", ["music"], [])
    assert fused["final"] == {"tts_mood": "neutral", "strength": 0, "whisper": False, "shout": False}


def test_stage1_music_guard_survives_fusion() -> None:
    stage1 = _prediction("anger", 0.9, events={"music": 0.9, "speech": 0.05})
    for first in (stage1, {**stage1, "guard": []}):  # the non-speech flag alone is enough
        fused, reason = de.fuse_predictions(first, _prediction("joy", 0.6), show_type="live_action")
        assert (fused["core"], fused["guard"], fused["raw"]["core"], reason) == ("neutral", ["music"], "joy", "stage2")
        assert fused["final"]["tts_mood"] == "neutral"


def test_min_confidence_applies_to_the_fused_prediction() -> None:
    weak, _ = de.fuse_predictions(_prediction("anger", 0.9), _prediction("joy", 0.6), show_type="live_action",
                                  min_confidence=0.7)
    assert (weak["core"], weak["guard"], weak["raw"]["core"]) == ("neutral", ["low_confidence"], "joy")


def test_without_stage2_the_first_stage_is_kept() -> None:
    stage1 = _prediction("sad", 0.3, delivery=["voice_break"])
    fused, reason = de.fuse_predictions(stage1, None, show_type="anime")
    assert reason == "not_shortlisted"
    assert fused == stage1


# ---------------------------------------------------------------------------------------------------------------
# small pieces


def test_ast_tags_follow_the_benchmark_thresholds() -> None:
    events = {"whisper": 0.3, "laugh": 0.29, "cry": 0.5, "sigh": 0.1, "gasp": 0.3}
    assert de.ast_delivery_tags(events) == ["whisper", "voice_break", "breath"]
    assert de.ast_delivery_tags({}, {"z_rms": 2.5}) == ["shout"]


def test_target_wav_is_exact_and_tiny_targets_are_padded(tmp_path: Path) -> None:
    pcm = np.arange(RATE, dtype=np.int16)
    sf.write(tmp_path / "a.wav", pcm, RATE, subtype="PCM_16")
    audio = sf.SoundFile(tmp_path / "a.wav")
    de.write_target_wav(audio, 0.25, 0.75, tmp_path / "t.wav")
    np.testing.assert_array_equal(sf.read(tmp_path / "t.wav", dtype="int16")[0], pcm[4000:12000])
    de.write_target_wav(audio, 0.25, 0.26, tmp_path / "t.wav")
    tiny = sf.read(tmp_path / "t.wav", dtype="int16")[0]
    assert len(tiny) == de.MIN_MODEL_SAMPLES
    np.testing.assert_array_equal(tiny[:160], pcm[4000:4160])
    assert not tiny[160:].any()


def test_ast_scanner_groups_class_probabilities(tmp_path: Path) -> None:
    import torch

    sf.write(tmp_path / "t.wav", np.zeros(12 * RATE), RATE, subtype="PCM_16")
    seen: list[int] = []

    class Model:
        config = SimpleNamespace(id2label={0: "Speech", 1: "Laughter", 2: "Dog"})

        def __call__(self, **inputs: Any) -> Any:
            return SimpleNamespace(logits=torch.tensor([[0.0, 10.0, 5.0]]))

    def extractor(audio: np.ndarray, **_: Any) -> dict[str, Any]:
        seen.append(len(audio))
        return {"input_values": torch.zeros(1, 2)}

    scanner = de.AstEventScanner("cpu")
    scanner._model, scanner._extractor = Model(), extractor
    events = scanner.predict({"target": str(tmp_path / "t.wav")})["events"]
    assert seen == [10 * RATE]
    assert events["speech"] == pytest.approx(0.5) and events["laugh"] > 0.99 and events["music"] == 0.0
    scanner.close()
    assert scanner._model is None and scanner._extractor is None


def test_stage2_specs_never_use_text_and_drop_images_without_frames() -> None:
    for mode in ("fastgen", "logit"):
        adapter = ebr.QwenOmniAdapter(de.stage2_spec(mode, max_image_side=224), "cpu")
        assert not adapter.spec.uses_text and adapter._option("max_image_side") == 224
        assert "image" in adapter._prompt({})
        blind = ebr.QwenOmniAdapter(de.stage2_spec(mode, max_image_side=224, with_images=False), "cpu")
        assert "images are" not in blind._prompt({})
    assert de.stage2_spec("fastgen", max_image_side=1).options["stop_on_newline"]
    assert de.stage2_spec("logit", max_image_side=1).options["logit_mode"]
    assert de.stage2_modes("both") == ("fastgen", "logit")


def _watch(**samples: list[float]) -> de._Stopwatch:
    """A stopwatch that has already measured these calls."""
    watch = de._Stopwatch("cpu", lambda: 0.0)
    watch._samples = samples
    return watch


def test_slow_first_calls_do_not_inflate_the_estimate() -> None:
    """The smoke run's shape: the first mode alone pays for the CUDA warm-up."""
    watch = _watch(stage1_load=[10.0], stage2_load=[50.0], stage1_infer=[2.0] + [0.05] * 19,
                   frame_extract=[1.0], frame_extract_cue=[0.5] + [0.1] * 4,
                   stage2_fastgen_infer=[4.0] + [0.8] * 4, stage2_logit_infer=[0.4] * 5)
    timing = de.build_timing(watch, ("fastgen", "logit"), episode_load_s=6.0, total_cues=600, n_cues=20,
                             n_shortlisted=5)
    assert [timing[k] for k in ("stage1_median_ms", "frame_extract_median_ms", "stage2_fastgen_median_ms",
                                "stage2_logit_median_ms")] == [50, 100, 800, 400]
    fixed = 10 + 50 + 6 * 1200 / 600  # the acoustics were measured on 600 cues
    assert timing["extrapolated_1200_s"] == pytest.approx(fixed + 1200 * 0.05 + 300 * (0.1 + 0.8 + 0.4))
    assert timing["extrapolated_1200_s_fastgen"] == pytest.approx(fixed + 1200 * 0.05 + 300 * (0.1 + 0.8))
    assert timing["extrapolated_1200_s_logit"] == pytest.approx(fixed + 1200 * 0.05 + 300 * (0.1 + 0.4))
    # nothing is hidden: the plain means and the measured totals stay
    assert timing["raw_extrapolated_1200_s"] == pytest.approx(fixed + 60 * (2.95 + 1.0 + 7.2 + 2.0))
    assert timing["raw_extrapolated_1200_s_fastgen"] == pytest.approx(fixed + 60 * (2.95 + 1.0 + 7.2))
    assert timing["raw_extrapolated_1200_s_logit"] == pytest.approx(fixed + 60 * (2.95 + 1.0 + 2.0))
    assert (timing["stage1_infer_s"], timing["stage2_infer_s"], timing["stage2_fastgen_infer_s"]) == (2.95, 9.2, 7.2)


def test_medians_need_four_samples() -> None:
    assert de._per_cue_seconds([9.0, 1.0, 1.0, 1.0]) == 1.0
    assert de._per_cue_seconds([9.0, 1.0, 2.0]) == 4.0
    assert de._per_cue_seconds([9.0, 1.0, 1.0, 1.0], steady=False) == 3.0
    assert de._per_cue_seconds([]) == 0.0


@pytest.mark.parametrize(("n_cues", "n_shortlisted", "words"), [
    (99, 30, ["99 cues"]), (100, 1, []), (500, 0, ["No cue was shortlisted"]),
    (20, 0, ["20 cues", "No cue was shortlisted"]),
])
def test_timing_note_for_small_samples(n_cues: int, n_shortlisted: int, words: list[str]) -> None:
    timing = de.build_timing(_watch(stage1_infer=[0.1] * n_cues), ("fastgen",), episode_load_s=1.0, total_cues=600,
                             n_cues=n_cues, n_shortlisted=n_shortlisted)
    assert ("timing_note" in timing) is bool(words)
    assert all(word in timing["timing_note"] for word in words)


def test_timing_without_any_cue() -> None:
    timing = de.build_timing(_watch(), ("logit",), episode_load_s=1.0, total_cues=0, n_cues=0, n_shortlisted=0)
    assert (timing["extrapolated_1200_s"], timing["raw_extrapolated_1200_s"], timing["stage1_median_ms"]) == (
        0.0, 0.0, None)


def _loaded(model_id: str = "org/model", **attributes: Any) -> ebr.EmotionAdapter:
    adapter = ebr.EmotionAdapter(ebr.ArmSpec("arm", model_id, "Adapter"), "cpu")
    for name, value in attributes.items():
        setattr(adapter, name, value)
    return adapter


def test_loaded_revision_sources(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    cache = "/home/x/.cache/huggingface/hub/models--org--model/snapshots"
    monkeypatch.setattr(de, "_cached_revision", lambda model_id: "from_cache" if model_id == "org/model" else None)
    old_transformers = SimpleNamespace(config=SimpleNamespace(_commit_hash="abc"), name_or_path=f"{cache}/other")
    assert de.loaded_revision(_loaded(_model=old_transformers)) == "abc"
    assert de.loaded_revision(_loaded(model=old_transformers)) == "abc"
    assert de.loaded_revision(_loaded(_model=SimpleNamespace(model_path=f"{cache}/b318"))) == "b318"  # FunASR
    # transformers 5.27 keeps no hash in the config, only the repository name
    new_transformers = SimpleNamespace(config=SimpleNamespace(), name_or_path="org/model")
    assert de.loaded_revision(_loaded(model=new_transformers)) == "from_cache"
    assert de.loaded_revision(_loaded("/models/local")) is None
    assert "/models/local: the revision" in caplog.text


def test_cached_revision_reads_the_snapshot_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    known = {("org/a", "config.json"): "/c/models--org--a/snapshots/r1/config.json",
             ("org/b", "config.yaml"): "/c/models--org--b/snapshots/r2/config.yaml"}
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda repo, name: known.get((repo, name)))
    assert [de._cached_revision(name) for name in ("org/a", "org/b", "org/c")] == ["r1", "r2", None]


@pytest.mark.parametrize("visible", [None, "0"])
def test_import_leaves_the_video_card_visible(visible: str | None) -> None:
    """``emotion_bench_build`` hides the card at import time, so the detector must never pull it in."""
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible
    code = ("import json, os, sys, research.detect_emotions; print(json.dumps(["
            "'research.emotion_bench_build' in sys.modules, os.environ.get('CUDA_VISIBLE_DEVICES')]))")
    done = subprocess.run([sys.executable, "-c", code], cwd=ebr.REPO_ROOT, env=env, capture_output=True, text=True,
                          check=True)
    assert json.loads(done.stdout) == [False, visible]


# ---------------------------------------------------------------------------------------------------------------
# keyframes from a real (tiny) video


@pytest.fixture(scope="module")
def video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Four seconds at 10 fps; every frame's grey level is six times its number."""
    path = tmp_path_factory.mktemp("video") / "v.mkv"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
        stream.codec_context.gop_size = 15
        stream.bit_rate = 20_000_000
        for number in range(40):
            image = np.full((360, 640, 3), number * 6, dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        container.mux(stream.encode())
    return path


def _grey(path: str) -> float:
    with Image.open(path) as image:
        return float(np.asarray(image.convert("L"), dtype=float).mean())


def test_keyframes_show_the_right_moments(video: Path, tmp_path: Path) -> None:
    with de.KeyframeExtractor(video, 336) as extractor:
        later = extractor.extract(2.0, 3.0, tmp_path, "b")
        earlier = extractor.extract(0.5, 1.5, tmp_path, "a")  # seeking back works on the same container
    assert list(later) == ["start", "mid", "end"]
    assert [_grey(p) / 6 for p in later.values()] == pytest.approx([23, 25, 28], abs=0.4)
    assert [_grey(p) / 6 for p in earlier.values()] == pytest.approx([8, 10, 13], abs=0.4)
    with Image.open(later["mid"]) as image:
        assert image.size == (336, 189)


def test_keyframes_are_never_enlarged(video: Path, tmp_path: Path) -> None:
    with de.KeyframeExtractor(video, 2000) as extractor:
        with Image.open(extractor.extract(1.0, 2.0, tmp_path, "a")["mid"]) as image:
            assert image.size == (640, 360)


def test_keyframes_past_the_end_are_left_out(video: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with de.KeyframeExtractor(video) as extractor:
        assert list(extractor.extract(3.0, 6.0, tmp_path, "a")) == ["start"]
        assert extractor.extract(50.0, 51.0, tmp_path, "b") == {}
        assert len(extractor.extract(1.0, 2.0, tmp_path, "c")) == 3  # still usable afterwards
    assert "keyframes" in caplog.text


def test_unreadable_video_gives_no_frames(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    (tmp_path / "bad.mkv").write_bytes(b"not a video")
    for name in ("bad.mkv", "missing.mkv", "audio_only.wav"):
        if name.endswith(".wav"):
            sf.write(tmp_path / name, np.zeros(RATE), RATE)
        with de.KeyframeExtractor(tmp_path / name) as extractor:
            assert extractor.extract(0.0, 1.0, tmp_path, "a") == {}
    assert caplog.text.count("cannot be read") == 3


# ---------------------------------------------------------------------------------------------------------------
# the whole pipeline with fake models


class Fakes:
    """Scripted models; ``log`` is the order of loads, closes and predictions."""

    def __init__(self) -> None:
        self.log: list[str] = []
        self.clips: list[dict[str, Any]] = []
        self.stage2_calls: list[tuple[str, int, dict[str, str], bool]] = []  # (arm, cue, frames, use_images)
        self.shift = 0.0  # added to stage 2 scores to imitate drift
        self.core = "anger"
        self.frames = True
        self.outputs: dict[tuple[str, int], dict[str, Any]] = {}
        self.frame_counts: dict[int, int] = {}

    def record(self, clip: Mapping[str, Any]) -> int:
        assert Path(clip["target"]).is_file()
        self.clips.append(dict(clip))
        return int(clip["cue"])


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> Fakes:
    state = Fakes()

    class Emotion(ebr.EmotionAdapter):
        name = "e2v"

        def load(self) -> None:
            state.log.append(f"load {self.name}")

        def close(self) -> None:
            state.log.append(f"close {self.name}")

        def predict(self, clip: Mapping[str, Any]) -> ebr.ModelOutput:
            emotional = state.record(clip) % 4 == 0  # cues 4, 8, 12
            scores = [0.8, 0.2] if emotional else [0.05, 0.95]
            return ebr.map_emotion2vec_scores(["生气/angry", "中立/neutral"], scores, clip["baseline"])

    class Ast(Emotion):
        name = "ast"

        def __init__(self, device: str = "cuda") -> None:
            super().__init__(ebr.ArmSpec("ast_events", "fake/ast", "Ast"), device)

        def predict(self, clip: Mapping[str, Any]) -> ebr.ModelOutput:
            laugh = 0.9 if state.record(clip) == 5 else 0.0
            return {"events": ebr.group_ast_events({"Speech": 0.9, "Laughter": laugh})}

    class Qwen(Emotion):
        name = "qwen"

        def predict(self, clip: Mapping[str, Any]) -> ebr.ModelOutput:
            mode = "logit" if self.spec.options.get("logit_mode") else "fastgen"
            state.log.append(f"{mode} {state.record(clip)}")
            state.stage2_calls.append((self.spec.arm_id, int(clip["cue"]), dict(clip["frames"]),
                                       self.spec.use_images))
            assert not self.spec.uses_text and self.spec.use_images is bool(clip["frames"])
            if (key := (self.spec.arm_id, int(clip["cue"]))) in state.outputs:
                return copy.deepcopy(state.outputs[key])
            if mode == "fastgen":
                return ebr.parse_llm_emotion_response(f"core={state.core}|int=2|del=tense|conf={0.8 + state.shift}")
            logits = [0.0] * 10
            logits[2] = 4.0 + state.shift  # sad
            return ebr.parse_logit_emotion_distribution(logits, clip["baseline"])

    class Frames:
        def __init__(self, media: str, max_side: int) -> None:
            state.log.append(f"open {Path(media).name} {max_side}")

        def __enter__(self) -> Frames:
            return self

        def __exit__(self, *exc: object) -> None:
            pass

        def extract(self, start_s: float, end_s: float, out_dir: Path, stem: str) -> dict[str, str]:
            state.log.append(f"extract {stem} {start_s} {end_s}")
            count = state.frame_counts.get(int(stem), len(ebr.FRAME_KEYS) if state.frames else 0)
            return {key: str(out_dir / f"{stem}_{key}.png") for key in ebr.FRAME_KEYS[:count]}

    def make(arm_id: str, device: str) -> ebr.EmotionAdapter:
        return (Emotion if arm_id == "emotion2vec_base" else Qwen)(ebr.ARM_REGISTRY[arm_id], device)

    monkeypatch.setattr(de, "enable_determinism", lambda seed=0: state.log.append(f"seed {seed}"))
    monkeypatch.setattr(de, "make_adapter", make)
    monkeypatch.setattr(de, "AstEventScanner", Ast)
    monkeypatch.setattr(de, "KeyframeExtractor", Frames)
    monkeypatch.setattr(de, "_cached_revision", lambda model_id: f"rev of {model_id}")
    return state


# the Wave 5 settings these pipeline tests were written for (1-second cues); later arguments override them
WAVE5 = ("--stage2-mode", "fastgen", "--min-duration-s", "0", "--min-confidence", "0", "--ast-delivery",
         "--anime-audio-fallback")


def _run(directory: Path, out: Path, *extra: str, defaults: Sequence[str] = WAVE5) -> dict[str, Any]:
    argv = ["--episode", str(directory), "--out", str(out), "--device", "cpu", *defaults, *extra]
    assert de.main(argv) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def _check_document(doc: Mapping[str, Any], mode: str) -> None:
    hybrids = [f"hybrid_{m}" for m in de.stage2_modes(mode)]
    assert (doc["schema"], doc["stage2_mode"]) == ("emotion_detect/1", mode)
    assert set(doc) == {"schema", "stage2_mode", "episodes", "config", "timing", "memory", "versions", "cues"}
    for episode in doc["episodes"]:
        assert {"episode_dir", "media", "show", "show_type", "duration_s", "source", "total_cues", "selected_cues",
                "shortlisted_cues"} <= set(episode)
    for cue in doc["cues"]:
        assert set(cue) == CUE_KEYS
        assert list(cue["variants"]) == ["emotion2vec_base", *hybrids]
        assert cue["primary_variant"] == ("hybrid_logit" if mode == "logit" else "hybrid_fastgen")
        assert cue["prediction"] == cue["variants"][cue["primary_variant"]]
        assert cue["stage1"] == cue["variants"]["emotion2vec_base"]
        assert list(cue["fusion_reasons"]) == hybrids
        assert cue["fusion_reason"] == cue["fusion_reasons"][cue["primary_variant"]]
        assert (cue["n_frames"] is not None) is cue["shortlisted"]
        for prediction in cue["variants"].values():
            assert PREDICTION_KEYS <= set(prediction) and prediction["cue"] == cue["cue"]
        for stage2_mode in ("fastgen", "logit"):
            ran = cue["shortlisted"] and stage2_mode in de.stage2_modes(mode)
            assert (cue[f"stage2_{stage2_mode}"] is not None) is ran


@pytest.mark.parametrize("mode", ["fastgen", "logit", "both"])
def test_pipeline(tmp_path: Path, fakes: Fakes, mode: str) -> None:
    directory = _make_episode(tmp_path)
    before = _snapshot(directory)
    doc = _run(directory, tmp_path / "out" / "emotions.json", "--stage2-mode", mode, "--seed", "3")
    _check_document(doc, mode)
    assert _snapshot(directory) == before  # the episode folder is read only

    cues = {cue["cue"]: cue for cue in doc["cues"]}
    assert [n for n, cue in cues.items() if cue["shortlisted"]] == [4, 5, 8, 12]
    assert cues[4]["shortlist_reasons"] == ["s1_emotion", "s1_uncertain"]
    assert cues[5]["shortlist_reasons"] == ["ast_event"]
    assert "acoustic_shift" in cues[12]["shortlist_reasons"]
    assert (cues[1]["fusion_reason"], cues[4]["fusion_reason"]) == ("not_shortlisted", "stage2")
    assert cues[1]["prediction"]["core"] == "neutral"
    assert cues[5]["ru_text"] == "реплика 5"
    assert cues[4]["n_frames"] == 3
    models = [ebr.ARM_REGISTRY[arm].model_id for arm in ("emotion2vec_base", "qwen25_omni_7b_av_fastgen")]
    assert {k: v for k, v in doc["versions"].items() if k.startswith("model:")} == {
        f"model:{name}": f"rev of {name}" for name in ("fake/ast", *models)}
    if mode != "logit":
        assert cues[5]["variants"]["hybrid_fastgen"]["core"] == "anger"
        assert cues[5]["variants"]["hybrid_fastgen"]["delivery"] == ["laugh", "tense"]
    if mode != "fastgen":
        assert cues[5]["variants"]["hybrid_logit"]["core"] == "sad"
        assert cues[5]["variants"]["hybrid_logit"]["delivery"] == ["laugh"]

    # one load per model, stage 1 gone before stage 2 comes, both seeded
    events = [line for line in fakes.log if line.split()[0] in ("seed", "load", "close", "open")]
    assert events == ["seed 3", "load e2v", "load ast", "close e2v", "close ast", "open Survivor.S48E01.mkv 336",
                      "seed 3", "load qwen", "close qwen"]
    calls = [line for line in fakes.log if line.split()[0] in ("fastgen", "logit")]
    assert calls == [f"{m} {n}" for n in (4, 5, 8, 12) for m in de.stage2_modes(mode)]
    # no transcript in any language reaches any model
    sent = json.dumps(fakes.clips, ensure_ascii=False)
    assert SECRET not in sent and "реплика" not in sent
    assert not any(key in clip for clip in fakes.clips for key in ("text", "ru_text", "previous_text", "next_text"))

    timing = doc["timing"]
    assert timing["shortlist_rate"] == pytest.approx(4 / 12, abs=1e-4)
    assert {f"extrapolated_1200_s_{m}" for m in de.stage2_modes(mode)} == {
        key for key in timing if key.startswith("extrapolated_1200_s_")}
    assert doc["memory"] == {**doc["memory"], "device": "cpu", "stage1_peak_vram_mb": 0.0,
                             "stage2_peak_vram_mb": 0.0}


def test_timing_per_mode(tmp_path: Path, fakes: Fakes) -> None:
    ticks = iter(range(10_000))
    config = {key: getattr(de.build_parser().parse_args(list(WAVE5)), key) for key in de.CONFIG_KEYS}
    doc = de.detect([{"episode_dir": str(_make_episode(tmp_path))}], {**config, "stage2_mode": "both"},
                    device="cpu", clock=lambda: float(next(ticks)))  # every measured call lasts one second
    timing = doc["timing"]
    assert [timing[k] for k in ("episode_load_s", "stage1_load_s", "stage1_infer_s", "stage2_load_s",
                                "stage2_fastgen_infer_s", "stage2_logit_infer_s", "stage2_infer_s")] == [
        1, 1, 12, 1, 4, 4, 8]
    assert [timing[k] for k in ("stage1_median_ms", "frame_extract_median_ms", "stage2_fastgen_median_ms",
                                "stage2_logit_median_ms")] == [1000] * 4
    fixed = 2 + 1 * 1200 / 12  # two model loads; the acoustics of 12 cues scaled to 1200
    assert timing["extrapolated_1200_s"] == fixed + 1200 + 400 * 3
    assert timing["extrapolated_1200_s_fastgen"] == timing["extrapolated_1200_s_logit"] == fixed + 1200 + 400 * 2
    assert timing["raw_extrapolated_1200_s"] == pytest.approx(fixed + 100 * (12 + timing["frame_extract_s"] + 8))
    assert "timing_note" in timing


@pytest.mark.parametrize("mode", ["fastgen", "both"])
def test_summary_shows_both_modes(tmp_path: Path, fakes: Fakes, mode: str,
                                  capsys: pytest.CaptureFixture[str]) -> None:
    timing = _run(_make_episode(tmp_path), tmp_path / "o.json", "--stage2-mode", mode)["timing"]
    summary = json.loads(capsys.readouterr().out)
    expected = {"extrapolated_1200_s"}
    if mode == "both":
        expected |= {"extrapolated_1200_s_fastgen", "extrapolated_1200_s_logit"}
    assert {k: v for k, v in summary.items() if k.startswith("extrapolated")} == {k: timing[k] for k in expected}


def test_fusion_reason_of_every_variant_is_kept(tmp_path: Path, fakes: Fakes) -> None:
    fakes.core = "gibberish"  # only the generated line is unreadable, the digit scores are fine
    cue = _run(_make_episode(tmp_path), tmp_path / "o.json", "--stage2-mode", "both")["cues"]
    assert cue[3]["fusion_reasons"] == {"hybrid_fastgen": "stage2_parse_fallback", "hybrid_logit": "stage2"}
    assert cue[3]["fusion_reason"] == "stage2_parse_fallback"
    assert cue[0]["fusion_reasons"] == {"hybrid_fastgen": "not_shortlisted", "hybrid_logit": "not_shortlisted"}


def test_nothing_shortlisted_never_loads_stage2(tmp_path: Path, fakes: Fakes) -> None:
    doc = _run(_make_episode(tmp_path), tmp_path / "o.json", "--max-cues", "3")
    _check_document(doc, "fastgen")
    assert "load qwen" not in fakes.log
    assert (doc["timing"]["n_cues"], doc["timing"]["shortlist_rate"], doc["timing"]["stage2_load_s"]) == (3, 0, 0)


def test_missing_frames_do_not_stop_the_run(tmp_path: Path, fakes: Fakes) -> None:
    fakes.frames = False
    doc = _run(_make_episode(tmp_path), tmp_path / "o.json")
    assert doc["episodes"][0]["cues_with_missing_frames"] == 4
    assert (doc["cues"][3]["prediction"]["core"], doc["cues"][3]["n_frames"]) == ("anger", 0)


def test_parse_failure_and_anime_fallback_end_to_end(tmp_path: Path, fakes: Fakes) -> None:
    directory = _make_episode(tmp_path, "Death.Note.01")
    fakes.core = "gibberish"
    doc = _run(directory, tmp_path / "a.json")
    assert doc["episodes"][0]["show_type"] == "anime"
    assert (doc["cues"][3]["fusion_reason"], doc["cues"][3]["prediction"]["core"]) == (
        "stage2_parse_fallback", "anger")
    fakes.core = "neutral"
    doc = _run(directory, tmp_path / "b.json")
    assert doc["cues"][3]["fusion_reason"] == "anime_audio_fallback"
    doc = _run(directory, tmp_path / "c.json", "--show-type", "live_action")
    assert (doc["cues"][3]["fusion_reason"], doc["cues"][3]["prediction"]["core"]) == ("stage2", "neutral")


def test_base_guards_end_to_end(tmp_path: Path, fakes: Fakes) -> None:
    directory = _make_episode(tmp_path)
    cues = json.loads((directory / "subs.en.json").read_text(encoding="utf-8"))
    cues[3]["overlap"] = True
    (directory / "subs.en.json").write_text(json.dumps(cues), encoding="utf-8")
    cue = _run(directory, tmp_path / "a.json")["cues"][3]
    assert (cue["shortlisted"], cue["fusion_reason"], cue["prediction"]["guard"]) == (
        False, "stage1_guard", ["overlap"])
    assert _run(directory, tmp_path / "b.json", "--no-apply-base-guards")["cues"][3]["shortlisted"]


def test_several_episodes_load_the_models_once(tmp_path: Path, fakes: Fakes) -> None:
    first, second = _make_episode(tmp_path, "Survivor.S48E01"), _make_episode(tmp_path, "Death.Note.01")
    doc = _run(first, tmp_path / "o.json", "--episode", str(second), "--sample-cues", "4", "--seed", "5")
    assert [e["selected_cues"] for e in doc["episodes"]] == [4, 4]
    assert [e["show_type"] for e in doc["episodes"]] == ["live_action", "anime"]
    assert fakes.log.count("load e2v") == 1 and fakes.log.count("load qwen") <= 1
    full = _run(first, tmp_path / "full.json")
    baselines = {cue["cue"]: cue["baseline"] for cue in full["cues"]}
    assert all(cue["baseline"] == baselines[cue["cue"]] for cue in doc["cues"][:4])


# ---------------------------------------------------------------------------------------------------------------
# command line


@pytest.mark.parametrize("where", ["episode/x.json", "episode/deep/x.json", "STT_Season_48/x.json"])
def test_output_into_production_folders_is_refused(tmp_path: Path, fakes: Fakes, where: str,
                                                   capsys: pytest.CaptureFixture[str]) -> None:
    directory = _make_episode(tmp_path, "episode")
    assert de.main(["--episode", str(directory), "--out", str(tmp_path / where), "--device", "cpu"]) == 2
    assert "Refusing to write" in capsys.readouterr().err
    assert fakes.log == [] and not (tmp_path / where).exists()


@pytest.mark.parametrize("marker", ["subs.en.json", "audio.wav", "source.json"])
def test_any_prepared_episode_folder_is_refused(tmp_path: Path, marker: str) -> None:
    folder = tmp_path / "exp_m7_wave5_verify"  # neither STT_* nor given on the command line
    (folder / "deep").mkdir(parents=True)
    (folder / marker).write_bytes(b"precious")
    for out in (folder / "x.json", folder / "deep" / "x.json", folder / "new" / "er" / "x.json", folder / marker,
                folder):
        with pytest.raises(ValueError, match="Refusing to write into an episode folder"):
            de.check_output_path(out, [])
        with pytest.raises(ValueError, match="Refusing to write"):
            de.write_json(out, {})
    assert (folder / marker).read_bytes() == b"precious"
    assert sorted(p.name for p in folder.iterdir()) == sorted(["deep", marker])
    assert de.check_output_path(tmp_path / "x.json", [folder]) == (tmp_path / "x.json").resolve()


def test_output_path_checks_links_and_given_folders(tmp_path: Path) -> None:
    (tmp_path / "storage").mkdir()
    (tmp_path / "STT_Season_1").symlink_to(tmp_path / "storage")
    (tmp_path / "plain").symlink_to(tmp_path / "episodes")
    for out in (tmp_path / "STT_Season_1" / "x.json", tmp_path / "plain" / "e1" / "x.json", tmp_path / "episodes"):
        with pytest.raises(ValueError, match="Refusing to write"):
            de.write_json(out, {}, episode_dirs=[tmp_path / "episodes" / "e1"])
    de.write_json(tmp_path / "ok" / "x.json", {"a": float("nan")})
    assert json.loads((tmp_path / "ok" / "x.json").read_text(encoding="utf-8")) == {"a": None}


def test_cold_verify_refuses_a_bad_report_path_before_running(tmp_path: Path, fakes: Fakes) -> None:
    directory = _make_episode(tmp_path)
    _run(directory, tmp_path / "o.json", "--max-cues", "2")
    with pytest.raises(ValueError, match="Refusing to write"):
        de.cold_verify(tmp_path / "o.json", report_path=directory / "report.json",
                       runner=lambda command, env: pytest.fail("the slow run has started"))


def test_episodes_json_forms_and_argument_errors(tmp_path: Path) -> None:
    listing = tmp_path / "e.json"
    listing.write_text(json.dumps({"episodes": ["/a", {"episode_dir": "/b", "show_type": "anime", "cues": [1]}]}),
                       encoding="utf-8")
    requests = de.load_requests(["/c"], str(listing))
    assert [(r["episode_dir"], r["show_type"], r.get("cues")) for r in requests] == [
        ("/c", "auto", None), ("/a", "auto", None), ("/b", "anime", [1])]
    for argv in ([], ["--episode", "/a"], ["--out", "x.json"],
                 ["--episode", "/a", "--out", "x.json", "--sample-cues", "3", "--max-cues", "2"]):
        with pytest.raises(SystemExit):
            de.main(argv)


def test_missing_praat_is_reported_before_any_model(tmp_path: Path, fakes: Fakes, monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(de.importlib.util, "find_spec", lambda name: None)
    assert de.main(["--episode", str(_make_episode(tmp_path)), "--out", str(tmp_path / "o.json"),
                    "--device", "cpu"]) == 2
    assert "praat-parselmouth" in capsys.readouterr().err
    assert fakes.log == []


# ---------------------------------------------------------------------------------------------------------------
# cold verify


@pytest.fixture
def subprocess_in_process(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[str], dict[str, str]]]:
    """The "fresh process" runs ``main`` here, so the fakes apply; returns the recorded calls."""
    calls: list[tuple[list[str], dict[str, str]]] = []

    def run(command: Sequence[str], *, env: Mapping[str, str], **_: Any) -> SimpleNamespace:
        calls.append((list(command), dict(env)))
        return SimpleNamespace(returncode=de.main(list(command)[3:]))

    monkeypatch.setattr(ebr.subprocess, "run", run)
    return calls


def test_cold_verify_passes(tmp_path: Path, fakes: Fakes,
                            subprocess_in_process: list[tuple[list[str], dict[str, str]]]) -> None:
    directory = _make_episode(tmp_path, offset_s=60.0)
    out = tmp_path / "emotions.json"
    saved = _run(directory, out, "--stage2-mode", "both", "--sample-cues", "6", "--seed", "11",
                 "--min-confidence", "0.3", "--z-threshold", "2.2", "--no-anime-audio-fallback")
    content = out.read_bytes()
    assert de.main(["--cold-verify", str(out)]) == 0
    report = json.loads((tmp_path / "emotions.cold_verify.json").read_text(encoding="utf-8"))
    assert report["passed"] and report["max_score_delta"] == 0.0
    assert (report["n_cues"], report["n_variants"]) == (6, 18)
    assert out.read_bytes() == content
    (command, env), = subprocess_in_process
    assert command[:3] == [sys.executable, "-m", "research.detect_emotions"]
    assert (env["PYTHONHASHSEED"], env["CUBLAS_WORKSPACE_CONFIG"]) == ("11", ":4096:8")
    # every setting that changes a result reaches the fresh process
    args = de.build_parser().parse_args(command[3:])
    selection = {"sample_cues", "start_cue", "max_cues", "exclude_clips"}  # replaced by the exact cue list
    assert {k: getattr(args, k) for k in de.CONFIG_KEYS if k not in selection} == {
        k: saved["config"][k] for k in de.CONFIG_KEYS if k not in selection}


@pytest.mark.parametrize("mode", ["fastgen", "logit", "both"])
def test_cold_verify_detects_score_drift(tmp_path: Path, fakes: Fakes, mode: str,
                                         subprocess_in_process: list[Any]) -> None:
    out = tmp_path / "emotions.json"
    _run(_make_episode(tmp_path), out, "--stage2-mode", mode)
    fakes.shift = 0.001
    assert de.main(["--cold-verify", str(out), "--out", str(tmp_path / "check.json")]) == 1
    report = json.loads((tmp_path / "check.cold_verify.json").read_text(encoding="utf-8"))
    assert not report["passed"] and 0 < report["max_score_delta"] < 0.01
    assert report["exact_discrete_match_rate"] == 1.0
    assert {gid.split("#")[1] for gid in report["mismatched_gids"]} == {
        f"hybrid_{m}" for m in de.stage2_modes(mode)}
    assert de.main(["--cold-verify", str(out), "--cold-tolerance", "0.01"]) == 0


def test_cold_verify_detects_label_drift_whatever_the_tolerance(tmp_path: Path, fakes: Fakes,
                                                                subprocess_in_process: list[Any]) -> None:
    out = tmp_path / "emotions.json"
    _run(_make_episode(tmp_path), out)
    fakes.core = "fear"
    assert de.main(["--cold-verify", str(out), "--cold-tolerance", "1.0"]) == 1


def test_cold_verify_detects_changed_inputs(tmp_path: Path, fakes: Fakes, subprocess_in_process: list[Any]) -> None:
    directory, out = _make_episode(tmp_path), tmp_path / "emotions.json"
    saved = _run(directory, out)
    cues = json.loads((directory / "subs.en.json").read_text(encoding="utf-8"))
    cues[0]["text"] = ["edited"]
    (directory / "subs.en.json").write_text(json.dumps(cues), encoding="utf-8")
    assert de.main(["--cold-verify", str(out)]) == 1
    assert not de.compare_documents(saved, {**saved, "cues": saved["cues"][:-1]})["passed"]
    assert de.compare_documents(saved, saved)["passed"]


def test_cold_verify_reports_a_failed_subprocess(tmp_path: Path, fakes: Fakes, monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "emotions.json"
    _run(_make_episode(tmp_path), out, "--max-cues", "2")
    monkeypatch.setattr(ebr.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=3))
    assert de.main(["--cold-verify", str(out)]) == 2
    assert "exit code 3" in capsys.readouterr().err


def test_cold_verify_sees_stage2_drift_behind_a_fallback(tmp_path: Path, fakes: Fakes) -> None:
    fakes.core = "gibberish"
    saved = _run(_make_episode(tmp_path), tmp_path / "o.json", "--stage2-mode", "both")
    same = de.compare_documents(saved, saved)
    assert same["passed"] and (same["n_stage2"], same["stage2_max_score_delta"]) == (8, 0.0)

    fresh = copy.deepcopy(saved)
    fresh["cues"][3]["stage2_fastgen"]["raw"]["raw_output"] = "another unreadable line"
    report = de.compare_documents(saved, fresh)
    assert not report["passed"] and not report["stage2_match"]
    assert report["mismatched_gids"] == []  # the variants fell back to stage 1 and look the same
    assert [gid.split("#")[1] for gid in report["stage2_mismatched_gids"]] == ["stage2_fastgen"]

    for change in ({"core": "fear"}, {"scores": {"sad": 0.123}}):
        fresh = copy.deepcopy(saved)
        fresh["cues"][3]["stage2_logit"]["raw"].update(change)
        assert not de.compare_documents(saved, fresh)["stage2_match"]
    fresh = copy.deepcopy(saved)
    fresh["cues"][3]["stage2_logit"] = None  # an answer present on one side only
    assert not de.compare_documents(saved, fresh)["stage2_match"]
    assert not de.compare_documents(fresh, saved)["stage2_match"]


@pytest.mark.parametrize(("key", "value", "flag"), [
    ("fusion_reasons", {"hybrid_fastgen": "stage2", "hybrid_logit": "anime_audio_fallback"}, "fusion_reasons_match"),
    ("n_frames", 2, "n_frames_match"),
])
def test_cold_verify_compares_reasons_and_frames(tmp_path: Path, fakes: Fakes, key: str, value: Any,
                                                 flag: str) -> None:
    saved = _run(_make_episode(tmp_path), tmp_path / "o.json", "--stage2-mode", "both")
    fresh = copy.deepcopy(saved)
    fresh["cues"][3][key] = value
    report = de.compare_documents(saved, fresh, 1.0)
    assert not report["passed"] and not report[flag]
    assert report["routing_match"] and report["stage2_match"]


def test_cold_verify_without_any_stage2_answer_can_pass(tmp_path: Path, fakes: Fakes) -> None:
    saved = _run(_make_episode(tmp_path), tmp_path / "o.json", "--max-cues", "3")
    report = de.compare_documents(saved, saved)
    assert report["passed"] and report["n_stage2"] == 0


# ---------------------------------------------------------------------------------------------------------------
# Wave 6: defaults, sound-description subtitles, short cues, no AST, audio-only stage 2


def _long_cues(directory: Path, end_ms: int = 1600, texts: Mapping[int, str] | None = None,
               flags: Mapping[int, bool] | None = None) -> Path:
    """Cues of ``end_ms`` (over the 1.5 s default) and some texts / ``non_speech`` flags replaced."""
    cues = json.loads((directory / "subs.en.json").read_text(encoding="utf-8"))
    for cue in cues:
        cue["end"] = cue["start"] + end_ms
        cue["duration"] = end_ms
        if texts and cue["index"] in texts:
            cue["text"] = [texts[cue["index"]]]
        if flags and cue["index"] in flags:
            cue["non_speech"] = flags[cue["index"]]
    (directory / "subs.en.json").write_text(json.dumps(cues), encoding="utf-8")
    return directory


def test_wave6_defaults() -> None:
    args = de.build_parser().parse_args([])
    assert (args.min_confidence, args.min_duration_s, args.anime_audio_fallback, args.use_ast, args.ast_delivery,
            args.stage2_mode) == (0.50, 1.5, False, True, False, "logit")
    assert de.build_parser().parse_args(["--no-ast"]).use_ast is False
    assert de.build_parser().parse_args(["--use-ast"]).use_ast is True
    assert de.build_parser().parse_args(["--anime-audio-fallback"]).anime_audio_fallback is True
    assert de.build_parser().parse_args(["--min-duration-s", "0"]).min_duration_s == 0.0
    for mode in ("audio_logit", "audio_logit_sink", "av_logit_sink"):
        assert de.build_parser().parse_args(["--stage2-mode", mode]).stage2_mode == mode
        assert de.stage2_modes(mode) == (mode,)
    assert {"min_duration_s", "use_ast", "ast_delivery"} <= set(de.CONFIG_KEYS)


def test_stage2_arms_and_frames_per_mode() -> None:
    assert [de.needs_frames(m) for m in de.STAGE2_MODES] == [True, True, True, False, False, True, False]
    for mode, arm in (("audio_logit", "qwen25_omni_7b_audio_logit"),
                      ("audio_logit_sink", "qwen25_omni_7b_audio_logit_sink"),
                      ("av_logit_sink", "qwen25_omni_7b_av_logit_sink")):
        assert de.STAGE2_ARMS[mode] == arm
    audio = de.stage2_spec("audio_logit_sink", max_image_side=224, with_images=True)
    assert audio is ebr.ARM_REGISTRY["qwen25_omni_7b_audio_logit_sink"] and not audio.use_images
    adapter = ebr.QwenOmniAdapter(audio, "cpu")
    assert adapter._prompt({}).endswith(ebr.LOGIT_SINK_AUDIO_TASK_PROMPT)
    av = de.stage2_spec("av_logit_sink", max_image_side=224)
    assert av.use_images and av.options["max_image_side"] == 224
    assert ebr.QwenOmniAdapter(av, "cpu")._prompt({}).endswith(ebr.LOGIT_SINK_AV_TASK_PROMPT)
    # an A/V sink cue without frames is asked with the audio-only sink prompt, never about faces
    blind = de.stage2_spec("av_logit_sink", max_image_side=224, with_images=False)
    assert ebr.QwenOmniAdapter(blind, "cpu")._prompt({}) == ebr.LOGIT_SINK_AUDIO_TASK_PROMPT


@pytest.mark.parametrize(("text", "flag", "expected"), [
    ("[MEOWS]", None, True), ("[INHALES DEEPLY]", None, True), ("[BEEPING]", None, True), ("(applause)", None, True),
    ("♪ la la ♪", None, True), ("(laughs) That was close", None, False), ("Hello there", None, False),
    ("Hello there", True, True),
])
def test_load_episode_marks_sound_descriptions(tmp_path: Path, text: str, flag: bool | None,
                                               expected: bool) -> None:
    directory = _make_episode(tmp_path, n=3)
    _long_cues(directory, texts={2: text}, flags={2: flag} if flag is not None else None)
    _, rows = de.load_episode(directory)
    assert [row["non_speech"] for row in rows] == [False, expected, False]


def test_sound_description_and_short_cue_stop_at_stage1() -> None:
    angry = _prediction("anger", 0.9, events={"laugh": 0.9})
    assert de.should_shortlist(angry, {"z_rms": 4.0}, non_speech=True) == (False, [], "non_speech_subtitle")
    assert de.should_shortlist(angry, {"z_rms": 4.0}, duration_s=1.49, min_duration_s=1.5) == (
        False, [], "short_cue")
    assert de.should_shortlist(angry, {"z_rms": 4.0}, duration_s=1.5, min_duration_s=1.5).shortlisted
    assert de.should_shortlist(angry, {"z_rms": 4.0}, duration_s=0.2, min_duration_s=0.0).shortlisted
    assert de.is_short_cue(0.0, 1.0, 1.5) and not de.is_short_cue(0.0, 1.0, 0.0)
    assert not de.is_short_cue(62.6, 64.1, 1.5)  # IEEE 754: 64.1 - 62.6 < 1.5 by 1e-15


def test_non_speech_stage1_prediction_is_guarded() -> None:
    clip = {"cue": 7, "baseline": {}, "base_guards": []}
    output = ebr.map_emotion2vec_scores(["生气/angry", "中立/neutral"], [0.9, 0.1])
    plain = de.build_stage1_prediction(clip, output, {"speech": 0.9})
    assert plain["core"] == "anger" and plain["guard"] == []
    silenced = de.build_stage1_prediction(clip, output, {"speech": 0.9}, non_speech=True)
    assert (silenced["core"], silenced["guard"], silenced["raw"]["core"]) == ("neutral", ["music"], "anger")
    assert silenced["final"]["tts_mood"] == "neutral"


def test_ast_delivery_tags_only_on_request() -> None:
    clip = {"cue": 7, "baseline": {}, "base_guards": []}
    output = ebr.map_emotion2vec_scores(["中立/neutral"], [1.0])
    events = {"laugh": 0.9, "whisper": 0.9}
    assert de.build_stage1_prediction(clip, output, events)["raw"]["delivery"] == []
    assert de.build_stage1_prediction(clip, output, events, ast_delivery=True)["raw"]["delivery"] == [
        "whisper", "laugh"]


def test_default_run_never_shortlists_short_cues(tmp_path: Path, fakes: Fakes) -> None:
    doc = _run(_make_episode(tmp_path), tmp_path / "o.json", defaults=())  # every cue lasts 1.0 s < 1.5 s
    assert doc["config"]["min_duration_s"] == 1.5
    assert not any(cue["shortlisted"] for cue in doc["cues"]) and "load qwen" not in fakes.log
    assert {cue["fusion_reason"] for cue in doc["cues"]} == {"short_cue"}
    for cue in doc["cues"]:
        assert cue["prediction"]["final"]["tts_mood"] == "neutral" and "too_short" in cue["prediction"]["guard"]
    # without base guards the cue still never reaches stage 2, but keeps the first stage's answer
    loose = _run(_make_episode(tmp_path, "Other.S01E01"), tmp_path / "p.json", "--no-apply-base-guards",
                 defaults=())
    assert {cue["fusion_reason"] for cue in loose["cues"]} == {"short_cue"}
    assert loose["cues"][3]["prediction"]["core"] == "anger"
    assert "too_short" not in loose["cues"][3]["prediction"]["guard"]


@pytest.mark.parametrize("mode", ["logit", "audio_logit", "audio_logit_sink", "av_logit_sink"])
def test_default_run_with_long_cues(tmp_path: Path, fakes: Fakes, mode: str) -> None:
    directory = _long_cues(_make_episode(tmp_path), texts={8: "[INHALES DEEPLY]", 5: "[MEOWS]"})
    doc = _run(directory, tmp_path / "o.json", "--stage2-mode", mode, defaults=())
    cues = {cue["cue"]: cue for cue in doc["cues"]}
    assert [n for n, cue in cues.items() if cue["shortlisted"]] == [4, 12]
    for number in (5, 8):  # a sound description: never asked, never emotional, whatever stage 1 heard
        assert (cues[number]["fusion_reason"], cues[number]["prediction"]["guard"]) == (
            "non_speech_subtitle", ["music"])
        assert cues[number]["prediction"]["final"]["tts_mood"] == "neutral"
    assert cues[8]["stage1"]["raw"]["core"] == "neutral"
    assert cues[8]["stage1"]["raw"]["skipped_stage1"] is True
    assert cues[4]["variants"][f"hybrid_{mode}"]["core"] == "sad"
    assert cues[4][f"stage2_{mode}"] is not None and cues[4]["primary_variant"] == f"hybrid_{mode}"
    assert cues[4]["stage2_fastgen"] is None and "stage2_logit" in cues[4]
    assert doc["config"]["prompt_sha256"] == {mode: ebr.arm_prompt_sha256(ebr.ARM_REGISTRY[de.STAGE2_ARMS[mode]])}
    audio_only = mode.startswith("audio_")
    assert any(line.startswith("open ") for line in fakes.log) is not audio_only
    assert cues[4]["n_frames"] == (0 if audio_only else 3)
    assert doc["episodes"][0]["cues_with_missing_frames"] == 0
    assert all(clip["frames"] == {} for clip in fakes.clips) if audio_only else True
    # no AST delivery tags any more: only stage 2's own
    assert cues[4]["prediction"]["delivery"] == []


def test_no_ast_never_loads_the_tagger(tmp_path: Path, fakes: Fakes) -> None:
    directory = _long_cues(_make_episode(tmp_path))
    doc = _run(directory, tmp_path / "o.json", "--no-ast", defaults=())
    assert "load ast" not in fakes.log and "close ast" not in fakes.log
    assert doc["config"]["models"]["ast"] is None and doc["config"]["use_ast"] is False
    assert not any(key.startswith("model:fake/ast") for key in doc["versions"])
    cues = {cue["cue"]: cue for cue in doc["cues"]}
    assert cues[4]["stage1"]["raw"]["events"] == {}
    assert not cues[5]["shortlisted"]  # the laugh only AST could hear is not heard


def test_cold_verify_repeats_the_wave6_settings(tmp_path: Path, fakes: Fakes,
                                                subprocess_in_process: list[tuple[list[str], dict[str, str]]]
                                                ) -> None:
    directory = _long_cues(_make_episode(tmp_path), texts={8: "[BEEPING]"})
    out = tmp_path / "emotions.json"
    saved = _run(directory, out, "--stage2-mode", "audio_logit_sink", "--no-ast", "--min-duration-s", "1.2",
                 defaults=())
    assert de.main(["--cold-verify", str(out)]) == 0
    (command, _), = subprocess_in_process
    args = de.build_parser().parse_args(command[3:])
    assert (args.stage2_mode, args.use_ast, args.min_duration_s, args.ast_delivery) == (
        "audio_logit_sink", False, 1.2, False)
    selection = {"sample_cues", "start_cue", "max_cues", "exclude_clips"}
    assert {k: getattr(args, k) for k in de.CONFIG_KEYS if k not in selection} == {
        k: saved["config"][k] for k in de.CONFIG_KEYS if k not in selection}


def test_cold_verify_command_of_a_wave5_document() -> None:
    """A document saved before Wave 6 has no Wave 6 keys; its fresh run must use the Wave 5 behaviour."""
    config = {key: getattr(de.build_parser().parse_args(list(WAVE5)), key) for key in de.CONFIG_KEYS}
    for key in ("min_duration_s", "use_ast", "ast_delivery", "non_speech_filter"):
        config.pop(key, None)
    saved = {"config": config, "stage2_mode": "fastgen", "memory": {"device": "cpu"}}
    args = de.build_parser().parse_args(de._verify_command(saved, Path("r.json"), Path("o.json"))[3:])
    assert (args.min_duration_s, args.use_ast, args.ast_delivery, args.non_speech_filter) == (0.0, True, True, False)


# ---------------------------------------------------------------------------------------------------------------
# Wave 7: several stage 2 modes in one run, repeatable exclusions

MIXED = "av_logit_sink,audio_logit_sink,logit"


@pytest.mark.parametrize(("given", "canonical", "modes"), [
    ("logit", "logit", ("logit",)),
    ("both", "both", ("fastgen", "logit")),
    (" both ", "both", ("fastgen", "logit")),
    (MIXED, MIXED, ("av_logit_sink", "audio_logit_sink", "logit")),
    (" av_logit_sink , audio_logit_sink,logit ", MIXED, ("av_logit_sink", "audio_logit_sink", "logit")),
    ("audio_logit,audio_logit_sink", "audio_logit,audio_logit_sink", ("audio_logit", "audio_logit_sink")),
])
def test_parse_stage2_mode_accepts(given: str, canonical: str, modes: tuple[str, ...]) -> None:
    assert de.parse_stage2_mode(given) == canonical
    assert de.stage2_modes(given) == modes
    assert de.build_parser().parse_args(["--stage2-mode", given]).stage2_mode == canonical


@pytest.mark.parametrize(("given", "words"), [
    ("", "Empty"), ("logit,", "Empty"), (",logit", "Empty"), ("logit,,fastgen", "Empty"), (" , ", "Empty"),
    ("loggit", "Unknown"), ("logit,video", "Unknown"), ("logit,logit", "twice"),
    ("fastgen, logit ,fastgen", "twice"), ("both,logit", "both"), ("logit,both", "both"),
])
def test_parse_stage2_mode_rejects(given: str, words: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError, match=words):
        de.parse_stage2_mode(given)
    with pytest.raises(ValueError, match=words):
        de.stage2_modes(given)
    with pytest.raises(SystemExit):
        de.build_parser().parse_args(["--stage2-mode", given])
    assert words in capsys.readouterr().err


def test_needs_frames_of_mixed_modes() -> None:
    assert de.needs_frames(MIXED) and de.needs_frames("audio_logit_sink,logit")
    assert not de.needs_frames("audio_logit,audio_logit_sink")
    assert not de.needs_frames(" audio_logit_sink ")


def test_mixed_run_keeps_audio_only_modes_blind(tmp_path: Path, fakes: Fakes,
                                                capsys: pytest.CaptureFixture[str]) -> None:
    directory = _long_cues(_make_episode(tmp_path))
    doc = _run(directory, tmp_path / "o.json", "--stage2-mode", " av_logit_sink, audio_logit_sink ,logit",
               defaults=())
    assert doc["stage2_mode"] == doc["config"]["stage2_mode"] == MIXED
    # one model, one video, every mode on every shortlisted cue
    assert fakes.log.count("load qwen") == 1 and sum(line.startswith("open ") for line in fakes.log) == 1
    arms = [de.STAGE2_ARMS[mode] for mode in de.stage2_modes(MIXED)]
    assert [(arm, cue) for arm, cue, _, _ in fakes.stage2_calls] == [
        (arm, cue) for cue in (4, 5, 8, 12) for arm in arms]
    for arm, _, frames, use_images in fakes.stage2_calls:
        if arm == de.STAGE2_ARMS["audio_logit_sink"]:
            assert frames == {} and use_images is False
        else:
            assert sorted(frames) == sorted(ebr.FRAME_KEYS) and use_images is True
    cues = {cue["cue"]: cue for cue in doc["cues"]}
    assert cues[4]["n_frames"] == 3 and doc["episodes"][0]["cues_with_missing_frames"] == 0
    assert list(cues[4]["variants"]) == ["emotion2vec_base", *(f"hybrid_{m}" for m in de.stage2_modes(MIXED))]
    assert cues[4]["primary_variant"] == "hybrid_av_logit_sink"
    for mode in de.stage2_modes(MIXED):
        assert cues[4][f"stage2_{mode}"] is not None and cues[1][f"stage2_{mode}"] is None
    assert cues[4]["stage2_fastgen"] is None
    assert set(doc["config"]["prompt_sha256"]) == set(de.stage2_modes(MIXED))
    summary = json.loads(capsys.readouterr().out)
    assert {k for k in summary if k.startswith("extrapolated")} == {
        "extrapolated_1200_s", *(f"extrapolated_1200_s_{m}" for m in de.stage2_modes(MIXED))}
    timing = doc["timing"]
    assert {k for k in timing if k.startswith("extrapolated_1200_s_")} == {
        f"extrapolated_1200_s_{m}" for m in de.stage2_modes(MIXED)}


def test_mixed_timing_charges_no_frames_to_audio_only_modes() -> None:
    watch = _watch(stage1_load=[10.0], stage2_load=[50.0], stage1_infer=[0.05] * 20,
                   frame_extract=[2.0], frame_extract_cue=[0.1] * 5, stage2_av_logit_sink_infer=[0.6] * 5,
                   stage2_audio_logit_sink_infer=[0.3] * 5, stage2_logit_infer=[0.4] * 5)
    modes = de.stage2_modes(MIXED)
    timing = de.build_timing(watch, modes, episode_load_s=6.0, total_cues=600, n_cues=20, n_shortlisted=5)
    fixed = 10 + 50 + 6 * 1200 / 600
    assert timing["extrapolated_1200_s"] == pytest.approx(fixed + 1200 * 0.05 + 300 * (0.1 + 0.6 + 0.3 + 0.4))
    assert timing["extrapolated_1200_s_av_logit_sink"] == pytest.approx(fixed + 60 + 300 * (0.1 + 0.6))
    assert timing["extrapolated_1200_s_logit"] == pytest.approx(fixed + 60 + 300 * (0.1 + 0.4))
    assert timing["extrapolated_1200_s_audio_logit_sink"] == pytest.approx(fixed + 60 + 300 * 0.3)
    # the raw estimate charges the whole extraction (2 s over 5 cues) the same way
    assert timing["raw_extrapolated_1200_s_audio_logit_sink"] == pytest.approx(fixed + 60 * (1.0 + 1.5))
    assert timing["raw_extrapolated_1200_s_logit"] == pytest.approx(fixed + 60 * (1.0 + 2.0 + 2.0))
    assert timing["raw_extrapolated_1200_s"] == pytest.approx(fixed + 60 * (1.0 + 2.0 + 3.0 + 1.5 + 2.0))
    # an all audio-only run charges no frames either
    alone = de.build_timing(watch, ("audio_logit_sink",), episode_load_s=6.0, total_cues=600, n_cues=20,
                            n_shortlisted=5)
    assert alone["extrapolated_1200_s"] == alone["extrapolated_1200_s_audio_logit_sink"] == pytest.approx(
        fixed + 60 + 300 * 0.3)


def test_cold_verify_of_a_mixed_run(tmp_path: Path, fakes: Fakes,
                                    subprocess_in_process: list[tuple[list[str], dict[str, str]]]) -> None:
    directory = _long_cues(_make_episode(tmp_path))
    out = tmp_path / "emotions.json"
    saved = _run(directory, out, "--stage2-mode", MIXED, "--seed", "4", defaults=())
    assert de.compare_documents(saved, saved)["passed"]
    assert de.main(["--cold-verify", str(out)]) == 0
    report = json.loads((tmp_path / "emotions.cold_verify.json").read_text(encoding="utf-8"))
    assert report["passed"] and (report["n_cues"], report["n_variants"], report["n_stage2"]) == (12, 48, 12)
    (command, _), = subprocess_in_process
    assert de.build_parser().parse_args(command[3:]).stage2_mode == MIXED

    fakes.shift = 0.001
    assert de.main(["--cold-verify", str(out), "--out", str(tmp_path / "drift.json")]) == 1
    drift = json.loads((tmp_path / "drift.cold_verify.json").read_text(encoding="utf-8"))
    assert not drift["passed"] and not drift["stage2_match"]
    assert {gid.split("#")[1] for gid in drift["mismatched_gids"]} == {
        f"hybrid_{m}" for m in de.stage2_modes(MIXED)}
    assert {gid.split("#")[1] for gid in drift["stage2_mismatched_gids"]} == {
        f"stage2_{m}" for m in de.stage2_modes(MIXED)}

    fresh = copy.deepcopy(saved)
    fresh["cues"][3]["stage2_audio_logit_sink"] = None  # one mode lost on one cue
    assert not de.compare_documents(saved, fresh)["stage2_match"]
    fresh = copy.deepcopy(saved)
    del fresh["cues"][3]["variants"]["hybrid_audio_logit_sink"]
    assert not de.compare_documents(saved, fresh)["variants_match"]


def _exclusion_files(tmp_path: Path, media: Path) -> tuple[Path, Path, Path]:
    """Cue 2 in a clips.json, cue 3 in an emotion_detect/1 document, cues 5 and 6 in a blind_key/1 key."""
    clips, detected, key = tmp_path / "clips.json", tmp_path / "detected.json", tmp_path / "key.json"
    clips.write_text(json.dumps({"clips": [{"cue": 2, "episode": str(media)}]}), encoding="utf-8")
    detected.write_text(json.dumps({"schema": "emotion_detect/1", "cues": [
        {"cue": 3, "episode_dir": "/elsewhere", "source": {"media": str(media)}}]}), encoding="utf-8")
    key.write_text(json.dumps({"schema": "blind_key/1", "items": {
        # a path relative to the folder the item names
        "c01": {"meta": {"cue": 5, "episode": media.name, "source_dir": str(media.parent)}},
        "c02": {"cue": 6, "episode": str(media)},  # no meta: the item itself
        "c03": {"meta": {"cue": 7, "episode": "/another/show.mkv"}}}}), encoding="utf-8")
    return clips, detected, key


def test_exclusions_read_every_schema(tmp_path: Path) -> None:
    episode, rows = de.load_episode(_make_episode(tmp_path))
    media = Path(episode["media"])
    media.write_bytes(b"")  # a relative path is only taken next to its folder when the file is there
    clips, detected, key = _exclusion_files(tmp_path, media)
    assert de.load_exclusions(str(clips)) == de.load_exclusions(clips) == de.load_exclusions([clips]) == {
        (str(media), 2)}
    assert de.load_exclusions(detected) == {(str(media), 3)}
    assert de.load_exclusions(key) == {(str(media), 5), (str(media), 6), ("/another/show.mkv", 7)}
    assert de.load_exclusions(None) == de.load_exclusions([]) == set()
    excluded = de.load_exclusions([clips, str(detected), key])
    assert [r["cue"] for r in de.select_cues(rows, excluded=excluded)] == [1, 4, *range(7, N_CUES + 1)]
    (tmp_path / "bad.json").write_text(json.dumps({"items": {"c01": {"meta": {"cue": 1}}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="no episode / cue"):
        de.load_exclusions(tmp_path / "bad.json")
    (tmp_path / "odd.json").write_text(json.dumps({"schema": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="no 'clips'"):
        de.load_exclusions(tmp_path / "odd.json")


def test_repeatable_exclude_clips_end_to_end(tmp_path: Path, fakes: Fakes) -> None:
    directory = _make_episode(tmp_path)
    media = tmp_path / f"{directory.name}.mkv"
    media.write_bytes(b"")
    clips, detected, key = _exclusion_files(tmp_path, media)
    assert de.build_parser().parse_args([]).exclude_clips == []
    doc = _run(directory, tmp_path / "out" / "o.json", "--exclude-clips", str(clips), "--exclude-clips",
               str(detected), "--exclude-clips", str(key))
    assert [cue["cue"] for cue in doc["cues"]] == [1, 4, *range(7, N_CUES + 1)]
    assert doc["config"]["exclude_clips"] == [str(clips), str(detected), str(key)]
    # a caller of ``detect`` may still give one path (str or Path) or None
    config = {k: getattr(de.build_parser().parse_args(list(WAVE5)), k) for k in de.CONFIG_KEYS}
    for value, cues, saved in ((str(clips), 11, [str(clips)]), (detected, 11, [str(detected)]), (None, 12, [])):
        doc = de.detect([{"episode_dir": str(directory)}], {**config, "exclude_clips": value}, device="cpu")
        assert len(doc["cues"]) == cues and doc["config"]["exclude_clips"] == saved
        json.dumps(doc["config"])  # nothing but plain JSON values


def test_check_output_path_refuses_blind_pack_and_protected_inputs(tmp_path: Path) -> None:
    pack = tmp_path / "phase2_pack"
    pack.mkdir()
    (pack / "ratings.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="blind-listening"):
        de.check_output_path(pack / "emotions.json", [])
    with pytest.raises(ValueError, match="blind-listening"):
        de.check_output_path(tmp_path / "ratings.json", [])
    excl = tmp_path / "excluded.json"
    excl.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="input file"):
        de.check_output_path(excl, [], protected_inputs=[excl])
    with pytest.raises(ValueError, match="STT_"):
        de.check_output_path(tmp_path / "stt_season_20" / "out.json", [])


# ---------------------------------------------------------------------------------------------------------------
# Track 8B-2: early stage 1 gates, all-eligible routing and diarization telemetry


def test_track8_detector_flags_and_replay_defaults() -> None:
    parser = de.build_parser()
    args = parser.parse_args([])
    assert (args.early_skip_short, args.shortlist_all_eligible, args.max_second_speaker_s) == (True, False, None)
    assert {"early_skip_short", "shortlist_all_eligible", "max_second_speaker_s"} <= set(de.CONFIG_KEYS)
    args = parser.parse_args(["--no-early-skip-short", "--shortlist-all-eligible", "--max-second-speaker-s", "0.2"])
    assert (args.early_skip_short, args.shortlist_all_eligible, args.max_second_speaker_s) == (False, True, 0.2)
    config = {k: getattr(parser.parse_args(list(WAVE5)), k) for k in de.CONFIG_KEYS}
    for key in ("early_skip_short", "shortlist_all_eligible", "max_second_speaker_s"):
        config.pop(key)
    saved = {"config": config, "stage2_mode": "fastgen", "memory": {"device": "cpu"}}
    command = de._verify_command(saved, Path("requests.json"), Path("fresh.json"))
    assert "--no-early-skip-short" in command and "--no-shortlist-all-eligible" in command
    assert "--max-second-speaker-s" not in command
    replay = parser.parse_args(command[3:])
    assert (replay.early_skip_short, replay.shortlist_all_eligible, replay.max_second_speaker_s) == (
        False, False, None)
    config.update(early_skip_short=True, shortlist_all_eligible=True, max_second_speaker_s=0.25)
    replay = parser.parse_args(de._verify_command(saved, Path("r.json"), Path("o.json"))[3:])
    assert (replay.early_skip_short, replay.shortlist_all_eligible, replay.max_second_speaker_s) == (True, True, 0.25)


def test_early_skip_happens_before_wav_and_both_predicts(tmp_path: Path, fakes: Fakes,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    _, rows = de.load_episode(_long_cues(_make_episode(tmp_path)))
    rows = rows[:5]
    for row in rows:
        row.update(base_guards=[], baseline=CALM)
    rows[0].update(end_s=rows[0]["start_s"] + 1.0, base_guards=["caption"])
    rows[1]["non_speech"] = True
    rows[2]["base_guards"] = ["overlap"]
    rows[3].update(end_s=rows[3]["start_s"] + 1.0, base_guards=["noise"], non_speech=True)
    config = {k: getattr(de.build_parser().parse_args([]), k) for k in de.CONFIG_KEYS}
    config["shortlist_all_eligible"] = True  # cannot bypass any hard gate
    writes: list[Path] = []
    original = de.write_target_wav

    def write(audio: sf.SoundFile, start_s: float, end_s: float, out: Path) -> None:
        writes.append(out)
        original(audio, start_s, end_s, out)

    monkeypatch.setattr(de, "write_target_wav", write)
    targets, _, _ = de._run_stage1(rows, tmp_path, config, _watch())
    assert targets == ["", "", "", "", str(tmp_path / "00004.wav")]
    assert writes == [tmp_path / "00004.wav"]
    assert [clip["cue"] for clip in fakes.clips] == [5, 5]  # emotion2vec and AST only for the active row
    assert [row["decision"].fusion_reason for row in rows] == [
        "short_cue", "non_speech_subtitle", "stage1_guard", "non_speech_subtitle", None]
    for row, guards in zip(rows[:4], (["too_short", "caption"], ["music"], ["overlap"],
                                      ["music", "noise", "too_short"])):
        stage1 = row["stage1"]
        assert stage1["guard"] == guards
        assert (stage1["core"], stage1["alt"], stage1["intensity"], stage1["delivery"],
                stage1["confidence"], stage1["latency_ms"]) == ("neutral", None, None, [], 0.0, 0.0)
        assert stage1["raw"] == {
            "core": "neutral", "intensity": None, "delivery": [], "scores": {}, "events": {},
            "nonspeech": bool(row["non_speech"]), "skipped_stage1": True, "parse_failed": False,
            "base_guards": list(row["base_guards"]) + (["too_short"] if row["end_s"] - row["start_s"] < 1.5 else [])
            + (["music"] if row["non_speech"] else []), "raw_output": "skipped_stage1",
        }
        fused, _ = de.fuse_predictions(stage1, None, show_type="live_action", min_confidence=0.5)
        assert fused == stage1 and "low_confidence" not in fused["guard"]
        assert stage1["final"] == {"tts_mood": "neutral", "strength": 0, "whisper": False, "shout": False}


@pytest.mark.parametrize("flag", ["--no-early-skip-short", "--no-apply-base-guards"])
def test_early_skip_requires_both_switches(tmp_path: Path, fakes: Fakes, flag: str) -> None:
    doc = _run(_make_episode(tmp_path), tmp_path / "o.json", flag, defaults=())
    assert len(fakes.clips) == 2 * N_CUES
    assert not any(cue["stage1"]["raw"].get("skipped_stage1") for cue in doc["cues"])
    assert doc["timing"]["stage1_skipped_cues"] == 0
    assert not any(cue["shortlisted"] for cue in doc["cues"])


def test_unfiltered_sound_description_is_not_early_skipped(tmp_path: Path, fakes: Fakes) -> None:
    directory = _long_cues(_make_episode(tmp_path), texts={4: "[MEOWS]"})
    doc = _run(directory, tmp_path / "o.json", "--non-speech-filter", defaults=())
    assert doc["cues"][3]["stage1"]["raw"]["skipped_stage1"]
    doc = _run(directory, tmp_path / "p.json", "--no-non-speech-filter", defaults=())
    assert not doc["cues"][3]["stage1"]["raw"].get("skipped_stage1")
    assert doc["cues"][3]["shortlisted"]


@pytest.mark.parametrize("skipped", [0, 5, 10])
def test_stage1_estimates_scale_by_active_share(skipped: int) -> None:
    active = 10 - skipped
    timing = de.build_timing(_watch(stage1_load=[2.0], stage1_infer=[0.2] * active), ("logit",),
                             episode_load_s=1.0, total_cues=100, n_cues=10, n_shortlisted=0,
                             stage1_skipped_cues=skipped)
    assert timing["stage1_skipped_cues"] == skipped
    assert timing["extrapolated_1200_s"] == timing["raw_extrapolated_1200_s"] == pytest.approx(
        2 + 12 + 1200 * 0.2 * active / 10)
    assert timing["stage1_median_ms"] == (200.0 if active else None)


def test_pipeline_counts_all_early_skips(tmp_path: Path, fakes: Fakes) -> None:
    ticks = iter(range(1000))
    config = {k: getattr(de.build_parser().parse_args([]), k) for k in de.CONFIG_KEYS}
    doc = de.detect([{"episode_dir": str(_make_episode(tmp_path))}], config, device="cpu",
                    clock=lambda: float(next(ticks)))
    assert not fakes.clips
    timing = doc["timing"]
    assert timing["stage1_skipped_cues"] == N_CUES
    assert (timing["stage1_infer_s"], timing["stage1_median_ms"], timing["stage2_infer_s"]) == (0.0, None, 0.0)
    assert timing["extrapolated_1200_s"] == timing["raw_extrapolated_1200_s"] == 101.0


def test_all_eligible_preserves_triggers_and_hard_gate_precedence() -> None:
    assert de.should_shortlist(_prediction(), CALM, shortlist_all_eligible=True) == (True, ["all_eligible"], None)
    angry = _prediction("anger", 0.9, events={"laugh": 0.9})
    normal = de.should_shortlist(angry, {"z_rms": 4.0})
    assert de.should_shortlist(angry, {"z_rms": 4.0}, shortlist_all_eligible=True) == normal
    guarded = _prediction("anger", clip={"cue": 7, "base_guards": ["overlap"]}, apply_base_guards=True)
    music = _prediction("anger", nonspeech=True, clip={"cue": 7, "base_guards": ["overlap"]},
                        apply_base_guards=True)
    options = {"shortlist_all_eligible": True, "apply_base_guards": True, "duration_s": 0.1,
               "min_duration_s": 1.5}
    assert de.should_shortlist(music, non_speech=True, **options).fusion_reason == "non_speech_subtitle"
    assert de.should_shortlist(music, **options).fusion_reason == "stage1_music_guard"
    assert de.should_shortlist(guarded, **options).fusion_reason == "short_cue"
    assert de.should_shortlist(guarded, shortlist_all_eligible=True,
                               apply_base_guards=True).fusion_reason == "stage1_guard"
    assert de.should_shortlist(guarded, shortlist_all_eligible=True).shortlisted


def test_all_eligible_pipeline_and_cold_replay(tmp_path: Path, fakes: Fakes,
                                              subprocess_in_process: list[Any]) -> None:
    directory = _long_cues(_make_episode(tmp_path), texts={2: "[BEEPING]"})
    out = tmp_path / "o.json"
    doc = _run(directory, out, "--shortlist-all-eligible", defaults=())
    assert [c["cue"] for c in doc["cues"] if c["shortlisted"]] == [1, *range(3, N_CUES + 1)]
    assert doc["cues"][0]["shortlist_reasons"] == ["all_eligible"]
    assert doc["cues"][3]["shortlist_reasons"] == ["s1_emotion", "s1_uncertain"]
    assert de.main(["--cold-verify", str(out)]) == 0


@pytest.mark.parametrize(("turns", "expected"), [
    (None, (None, None)),
    ([], (None, None)),
    ([{"start": 0, "end": 1, "speaker": "A"}], (0.0, 1)),
    ([{"start": 0, "end": 0.1, "speaker": "A"}, {"start": 1, "end": 2, "speaker": "B"}], (0.0, 0)),
    ([{"start": 0, "end": 1, "speaker": "A"}, {"start": 0.5, "end": 0.7, "speaker": "B"},
      {"start": 0.6, "end": 0.75, "speaker": "B"},  # overlaps B's first span: union is 0.25, not 0.35
      {"start": 0.8, "end": 2, "speaker": "B"}, {"start": 0.5, "end": 0.833333, "speaker": "C"}], (0.45, 3)),
])
def test_second_speaker_intersections(turns: list[dict[str, Any]] | None,
                                      expected: tuple[float | None, int | None]) -> None:
    assert de.second_speaker_overlap(turns, 0.5, 1.0) == expected


def test_second_speaker_rounds_and_sums_sequential_turns() -> None:
    turns = [{"start": 0, "end": 0.1, "speaker": "A"}, {"start": 0.1, "end": 0.2, "speaker": "A"},
             {"start": 0.2, "end": 0.323456, "speaker": "B"}]
    assert de.second_speaker_overlap(turns, 0.0, 1.0) == (0.1235, 2)


def test_diarization_preference_fallback_and_read_only_telemetry(tmp_path: Path) -> None:
    directory = _long_cues(_make_episode(tmp_path, offset_s=100.0))
    refined = directory / "diarization.diarizen-v2.refined.resnet293.json"
    fallback = directory / "diarization.diarizen-v2.json"
    base_turns = [{"start": 0, "end": 2.5, "speaker": "A"}]
    fallback.write_text(json.dumps({"turns": base_turns}), encoding="utf-8")
    before = _snapshot(directory)
    assert de.load_diarization_turns(directory) == base_turns
    _, rows = de.load_episode(directory)
    assert (rows[0]["acoustics"]["second_speaker_s"], rows[0]["acoustics"]["n_turn_speakers"]) == (0.0, 1)
    assert _snapshot(directory) == before
    refined_turns = [*base_turns, {"start": 0.5, "end": 0.75, "speaker": "B"}]
    refined.write_text(json.dumps({"turns": refined_turns}), encoding="utf-8")
    before = _snapshot(directory)
    assert de.load_diarization_turns(directory) == refined_turns
    _, rows = de.load_episode(directory)
    assert (rows[0]["acoustics"]["second_speaker_s"], rows[0]["acoustics"]["n_turn_speakers"]) == (0.25, 2)
    assert "overlap" not in rows[0]["base_guards"]  # telemetry alone never changes guards
    _, guarded = de.load_episode(directory, max_second_speaker_s=0.25)
    assert "overlap" in guarded[0]["base_guards"]  # inclusive
    _, loose = de.load_episode(directory, max_second_speaker_s=0.2501)
    assert "overlap" not in loose[0]["base_guards"]
    assert _snapshot(directory) == before
    refined.write_text('{"turns": [{"start": "bad"}]}', encoding="utf-8")
    assert de.load_diarization_turns(directory) == base_turns
    fallback.unlink()
    assert de.load_diarization_turns(directory) is None


def test_missing_diarization_is_unknown_even_with_opt_in_guard(tmp_path: Path) -> None:
    _, rows = de.load_episode(_make_episode(tmp_path), max_second_speaker_s=0.0)
    assert all((r["acoustics"]["second_speaker_s"], r["acoustics"]["n_turn_speakers"]) == (None, None) for r in rows)
    assert all("overlap" not in row["base_guards"] for row in rows)


def test_second_speaker_guard_pipeline_and_cold_replay(tmp_path: Path, fakes: Fakes,
                                                      subprocess_in_process: list[Any]) -> None:
    directory = _long_cues(_make_episode(tmp_path))
    (directory / "diarization.diarizen-v2.json").write_text(json.dumps({"turns": [
        {"start": 6.5, "end": 8.1, "speaker": "A"}, {"start": 6.5, "end": 6.75, "speaker": "B"}]}),
        encoding="utf-8")
    normal = _run(directory, tmp_path / "normal.json", defaults=())
    assert normal["cues"][3]["shortlisted"]
    out = tmp_path / "guarded.json"
    guarded = _run(directory, out, "--max-second-speaker-s", "0.25", defaults=())
    assert guarded["cues"][3]["base_guards"] == ["overlap"]
    assert guarded["cues"][3]["fusion_reason"] == "stage1_guard"
    assert guarded["cues"][3]["stage1"]["raw"]["skipped_stage1"]
    assert de.main(["--cold-verify", str(out)]) == 0
    loose = _run(directory, tmp_path / "loose.json", "--max-second-speaker-s", "0.25", "--no-apply-base-guards",
                 defaults=())
    assert loose["cues"][3]["shortlisted"]


def test_legacy_cold_replay_does_not_enable_new_gates(tmp_path: Path, fakes: Fakes,
                                                     subprocess_in_process: list[Any]) -> None:
    directory = _long_cues(_make_episode(tmp_path), texts={8: "[BEEPING]"})
    path = directory / "subs.en.json"
    cues = json.loads(path.read_text(encoding="utf-8"))
    cues[3].update(end=cues[3]["start"] + 1000, duration=1000)
    cues[4]["overlap"] = True
    path.write_text(json.dumps(cues), encoding="utf-8")
    out = tmp_path / "legacy.json"
    saved = _run(directory, out, "--no-early-skip-short", defaults=())
    for key in ("early_skip_short", "shortlist_all_eligible", "max_second_speaker_s"):
        del saved["config"][key]
    del saved["timing"]["stage1_skipped_cues"]
    for cue in saved["cues"]:
        for key in ("second_speaker_s", "n_turn_speakers"):
            del cue["acoustics"][key]
    out.write_text(json.dumps(saved), encoding="utf-8")
    assert de.main(["--cold-verify", str(out)]) == 0
    command, _ = subprocess_in_process[0]
    assert "--no-early-skip-short" in command and "--no-shortlist-all-eligible" in command
    assert "--max-second-speaker-s" not in command
    assert saved["cues"][7]["stage1"]["raw"]["core"] == "anger"  # old inference, not synthetic neutral


# Track 9B: selective audio -> AV cascade, without loading any weights.
CASCADE = "audio_av_cascade"


def _cascade_output(core: str = "neutral", confidence: float = .9, **extra: Any) -> dict[str, Any]:
    return {"core": core, "confidence": confidence, "intensity": 2,
            "scores": {core: confidence, "sad": .25} if core != "sad" else {"sad": confidence}, **extra}


def _cascade_stage2(tmp: Path, fakes: Fakes, outputs: Sequence[dict[str, Any]], *,
                    modes: str = CASCADE, guards: Sequence[str] = (), **config_changes: Any
                    ) -> tuple[list[dict[str, Any]], de._Stopwatch, dict[int, dict[str, str]]]:
    rows, targets = [], []
    for i, output in enumerate(outputs):
        target = tmp / f"{i:05}.wav"
        target.touch()
        targets.append(str(target))
        rows.append({
            "cue": i + 1, "episode_dir": str(tmp / f"episode{i // 2}"),
            "episode": f"video{i // 2}.mkv", "source": {"start": 100.0},
            "start_s": float(i * 2), "end_s": float(i * 2 + 1.5),
            "baseline": CALM, "base_guards": list(guards), "stage2": {},
            "decision": de.ShortlistDecision(True, ["all_eligible"], None),
        })
        fakes.outputs[(de.STAGE2_ARMS[CASCADE], i + 1)] = output
    config = {k: getattr(de.build_parser().parse_args([]), k) for k in de.CONFIG_KEYS}
    config.update(stage2_mode=modes, **config_changes)
    ticks = iter(range(10_000))
    watch = de._Stopwatch("cpu", lambda: float(next(ticks)))
    frames: dict[int, dict[str, str]] = {}
    if de.needs_frames(modes):
        frames, _ = watch.run("frame_extract", de._extract_frames, rows, tmp, config["max_image_side"], watch)
    de._run_stage2(rows, targets, frames, config, watch)
    return rows, watch, frames


@pytest.mark.parametrize("audio,av_output,guards,options,action,core", [
    (_cascade_output(), _cascade_output("sad"), [], {}, "av_sad_rescued", "sad"),
    (_cascade_output("sad", .4), _cascade_output("sad"), [], {}, "av_sad_rescued", "sad"),
    (_cascade_output(scores={"sad": .2}), _cascade_output("sad"), [], {}, "av_sad_rescued", "sad"),
    (_cascade_output(scores={"sad": .199}), None, [], {}, "audio_only", "neutral"),
    (_cascade_output("joy"), None, [], {}, "audio_only", "joy"),
    (_cascade_output(), _cascade_output("joy"), [], {}, "av_sad_kept_neutral", "neutral"),
    (_cascade_output(), _cascade_output("sad", .4), [], {}, "av_sad_kept_neutral", "neutral"),
    (_cascade_output(), _cascade_output("sad", nonspeech=True), [], {}, "av_sad_kept_neutral", "neutral"),
    (_cascade_output(), _cascade_output("unknown", parse_failed=True), [], {},
     "av_sad_kept_neutral", "neutral"),
    (_cascade_output("anger"), _cascade_output(scores={"anger": .399}), [], {}, "av_anger_vetoed", "neutral"),
    (_cascade_output("anger"), _cascade_output("joy", scores={"anger": .4}), [], {},
     "av_anger_confirmed", "anger"),
    (_cascade_output("anger"), _cascade_output("anger", nonspeech=True), [], {},
     "av_anger_unverified", "anger"),
    (_cascade_output("anger"), _cascade_output("anger", parse_failed=True), [], {},
     "av_anger_unverified", "anger"),
    (_cascade_output("anger"), _cascade_output(scores={}), [], {}, "av_anger_vetoed", "neutral"),
    (_cascade_output("anger", .4, scores={"anger": .4}), None, [], {}, "audio_only", "neutral"),
    (_cascade_output(nonspeech=True), None, [], {}, "audio_only", "neutral"),
    (_cascade_output(parse_failed=True), None, [], {}, "audio_only", "neutral"),
    (_cascade_output(), None, ["overlap"], {}, "audio_only", "neutral"),
    (_cascade_output("anger"), None, ["overlap"], {}, "audio_only", "neutral"),
    (_cascade_output(scores={"sad": 1.0}), None, [], {"cascade_sad_audio_min": 1.0}, "audio_only", "neutral"),
    (_cascade_output("anger"), None, [], {"cascade_anger_av_min": 0.0}, "audio_only", "anger"),
], ids=[
    "sad-rescue", "guarded-audio-sad-rescue", "sad-boundary", "sad-below", "other-emotion",
    "av-other-emotion", "av-low-confidence", "av-nonspeech", "av-parse-failure",
    "anger-veto", "anger-confirm-boundary", "anger-nonspeech-veto", "anger-parse-veto",
    "anger-missing-score-veto", "guarded-anger", "audio-nonspeech", "audio-parse-failure",
    "audio-hard-guard", "anger-hard-guard", "sad-disabled", "anger-disabled",
])
def test_cascade_decisions(tmp_path: Path, fakes: Fakes, audio: dict[str, Any],
                           av_output: dict[str, Any] | None, guards: list[str], options: dict[str, Any],
                           action: str, core: str) -> None:
    av_mode = "av_logit_sink" if audio["core"] == "anger" else "logit"
    if av_output is not None:
        fakes.outputs[(de.STAGE2_ARMS[av_mode], 1)] = av_output
    rows, watch, frames = _cascade_stage2(tmp_path, fakes, [audio], guards=guards, **options)
    prediction = rows[0]["stage2"][CASCADE]
    raw = prediction["raw"]
    assert (raw["cascade_action"], prediction["core"]) == (action, core)
    assert fakes.stage2_calls[0] == (de.STAGE2_ARMS[CASCADE], 1, {}, False)
    assert len(fakes.stage2_calls) == (2 if av_output is not None else 1)
    assert prediction["latency_ms"] == (2000 if av_output is not None else 1000)
    assert watch.samples(f"stage2_{CASCADE}_infer") == [prediction["latency_ms"] / 1000]
    assert bool(frames) is (av_output is not None)
    assert any(line.startswith("open ") for line in fakes.log) is (av_output is not None)
    if action == "av_sad_rescued":
        assert raw["cascade_audio_scores"] == audio["scores"] and raw["scores"] == av_output["scores"]
        assert raw["cascade_av_mode"] == "logit"
    elif action == "av_sad_kept_neutral":
        assert raw["scores"] == audio["scores"]
        assert raw["cascade_av_sad"] == float(av_output["scores"].get("sad", 0))
    elif action.startswith("av_anger_"):
        if action == "av_anger_unverified":
            assert raw["scores"] == audio["scores"] and raw["cascade_av_anger"] is None
        else:
            p = float(av_output["scores"].get("anger", 0.0))
            assert raw["scores"] == audio["scores"] and raw["cascade_av_anger"] == p
            if action == "av_anger_vetoed":
                assert raw["core"] == "neutral" and raw["cascade_step1_core"] == "anger"
                assert raw["intensity"] is prediction["intensity"] is None
                assert prediction["confidence"] == pytest.approx(1 - p) and prediction["guard"] == []
    if action in ("av_sad_rescued", "av_anger_vetoed"):
        # Exercise the real downstream fusion, including high min_confidence and anime fallback.
        fused, reason = de.fuse_predictions(_prediction("anger"), prediction, show_type="anime",
                                            min_confidence=.7, anime_audio_fallback=True)
        assert (fused["core"], reason) == (core, "stage2")
        assert fused["guard"] == []
        assert fused["raw"]["cascade_action"] == action
        assert fused["raw"]["scores"] == raw["scores"]
        assert fused["final"]["tts_mood"] == ("neutral" if core == "neutral" else "sad")
        if action == "av_anger_vetoed":
            music_s1 = _prediction("neutral")
            music_s1["raw"]["events"] = {"music": 0.9, "speech": 0.1}
            music_s1["guard"] = ["music"]
            fused_m, _ = de.fuse_predictions(music_s1, prediction, show_type="live", min_confidence=.7)
            assert fused_m["guard"] == ["music"]


def test_cascade_lazy_frames_group_by_episode_and_audio_first(tmp_path: Path, fakes: Fakes) -> None:
    # Only rows 0, 1 and 4 qualify; row 2's episode must never open.
    outputs = [_cascade_output(), _cascade_output("anger"), _cascade_output("joy"),
               _cascade_output("joy"), _cascade_output()]
    rows, watch, frames = _cascade_stage2(tmp_path, fakes, outputs)
    assert list(frames) == [0, 1, 4]
    assert [line for line in fakes.log if line.startswith("open ")] == [
        "open video0.mkv 336", "open video2.mkv 336"]
    assert [line for line in fakes.log if line.startswith("extract ")] == [
        "extract 00000 100.0 101.5", "extract 00001 102.0 103.5", "extract 00004 108.0 109.5"]
    assert [cue for _, cue, _, _ in fakes.stage2_calls[:5]] == [1, 2, 3, 4, 5]
    assert all(not images and not shots for _, _, shots, images in fakes.stage2_calls[:5])
    assert fakes.log.count("load qwen") == fakes.log.count("close qwen") == 1
    assert watch.samples(f"stage2_{CASCADE}_infer") == [2, 2, 1, 1, 2]
    timing = de.build_timing(watch, [CASCADE], episode_load_s=0, total_cues=5, n_cues=5, n_shortlisted=5)
    assert timing["cascade_av_cues"] == 3
    assert timing["frame_extract_cascade_s"] == timing["frame_extract_s"] > 0
    assert timing["extrapolated_1200_s_audio_av_cascade"] == 1 + 1200 * (.6 + 1.6)
    # Latencies cover inference alone, not the selective frame extraction.
    assert [row["stage2"][CASCADE]["latency_ms"] for row in rows] == [2000, 2000, 1000, 1000, 2000]


def test_cascade_estimate_keeps_minority_av_cost(tmp_path: Path, fakes: Fakes) -> None:
    _, watch, _ = _cascade_stage2(tmp_path, fakes, [_cascade_output(), *[_cascade_output("joy")] * 4])
    assert watch.samples(f"stage2_{CASCADE}_infer") == [2, 1, 1, 1, 1]
    timing = de.build_timing(watch, [CASCADE], episode_load_s=0, total_cues=5, n_cues=5, n_shortlisted=5)
    assert timing["cascade_av_cues"] == 1
    assert timing["extrapolated_1200_s_audio_av_cascade"] == 1 + 1200 * (.2 + 1 + .2)
    assert timing["raw_extrapolated_1200_s_audio_av_cascade"] == 1 + 240 * (
        watch.get("frame_extract_cascade") + watch.get(f"stage2_{CASCADE}_infer"))


@pytest.mark.parametrize("count", [0, 1, 3])
def test_cascade_eager_reuse_and_audio_sibling_isolation(tmp_path: Path, fakes: Fakes, count: int) -> None:
    fakes.frame_counts = {0: count, 1: count}
    modes = f"logit,{CASCADE},audio_logit_sink"
    rows, watch, frames = _cascade_stage2(tmp_path, fakes, [_cascade_output(), _cascade_output("joy")], modes=modes)
    assert len([line for line in fakes.log if line.startswith("open ")]) == 1
    assert len([line for line in fakes.log if line.startswith("extract ")]) == 2  # zero-frame attempts reused too
    assert len(frames[0]) == count
    cascade = rows[0]["stage2"][CASCADE]
    assert cascade["raw"]["cascade_action"] == ("av_skipped_no_frames" if count == 0 else "av_sad_rescued")
    # Sibling predictions are reused without duplicate model calls: 1 logit + 1 audio per cue (4 total).
    assert len(fakes.stage2_calls) == 4
    for arm, _, shots, images in fakes.stage2_calls:
        if arm == de.STAGE2_ARMS["audio_logit_sink"]:
            assert shots == {} and images is False
    timing = de.build_timing(watch, de.stage2_modes(modes), episode_load_s=0, total_cues=2,
                             n_cues=2, n_shortlisted=2)
    # 1 of 1 episode qualifies: standalone cascade pays the full episode open overhead + its 1 cue extract.
    eager_s = watch.get("frame_extract")
    assert timing["frame_extract_cascade_s"] == 1.0 + (eager_s - 2.0)
    assert timing["cascade_av_cues"] == 1
    assert timing["extrapolated_1200_s_audio_logit_sink"] == 1201
    assert timing["raw_extrapolated_1200_s_audio_logit_sink"] == 1201
    assert timing["extrapolated_1200_s_audio_av_cascade"] == 1 + 1200 * (.5 + (1.5 if count else 1))
    # Combined raw timing counts physical extraction exactly once, not the reused cascade share.
    assert timing["raw_extrapolated_1200_s"] == 1 + 600 * (
        watch.get("frame_extract") + watch.get("stage2_logit_infer")
        + watch.get("stage2_audio_logit_sink_infer") + watch.get(f"stage2_{CASCADE}_infer"))


def test_cascade_missing_frame_counts_only_attempted_cues(tmp_path: Path, fakes: Fakes) -> None:
    directory = _long_cues(_make_episode(tmp_path))
    fakes.outputs[(de.STAGE2_ARMS[CASCADE], 4)] = _cascade_output()
    fakes.outputs[(de.STAGE2_ARMS[CASCADE], 5)] = _cascade_output("anger")
    fakes.frame_counts = {3: 0, 4: 1}
    doc = _run(directory, tmp_path / "o.json", "--stage2-mode", CASCADE, defaults=())
    assert doc["episodes"][0]["cues_with_missing_frames"] == 2
    cues = {cue["cue"]: cue for cue in doc["cues"]}
    assert [cues[i]["n_frames"] for i in (1, 4, 5, 8, 12)] == [None, 0, 1, None, None]
    assert cues[4]["stage2_audio_av_cascade"]["raw"]["cascade_action"] == "av_skipped_no_frames"
    assert cues[4]["prediction"]["raw"]["cascade_action"] == "av_skipped_no_frames"
    assert doc["timing"]["cascade_av_cues"] == 2
    assert len([line for line in fakes.log if line.startswith("extract ")]) == 2


def test_cascade_no_qualifiers_never_opens_video(tmp_path: Path, fakes: Fakes) -> None:
    doc = _run(_long_cues(_make_episode(tmp_path)), tmp_path / "o.json", "--stage2-mode",
               f"{CASCADE},audio_logit_sink", defaults=())
    assert not any(line.startswith("open ") for line in fakes.log)
    assert doc["timing"]["frame_extract_s"] == doc["timing"]["frame_extract_cascade_s"] == 0
    assert doc["timing"]["cascade_av_cues"] == doc["episodes"][0]["cues_with_missing_frames"] == 0
    assert all(cue["n_frames"] is None for cue in doc["cues"])
    for cue in doc["cues"]:
        if cue["shortlisted"]:
            assert cue["stage2_audio_av_cascade"]["raw"]["cascade_action"] == "audio_only"
            assert "cascade_action" not in cue["stage2_audio_logit_sink"]["raw"]


def test_cascade_flags_prompt_fingerprint_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = de.build_parser()
    args = parser.parse_args(["--stage2-mode", CASCADE])
    assert (args.cascade_sad_audio_min, args.cascade_anger_av_min) == (.2, .4)
    assert de.AUDIO_ONLY_MODES == ("audio_logit", "audio_logit_sink")
    assert not de.needs_frames(f"{CASCADE},audio_logit_sink") and de.needs_frames(f"{CASCADE},logit")
    assert de.STAGE2_ARMS[CASCADE] == de.STAGE2_ARMS["audio_logit_sink"]
    for flag in ("--cascade-sad-audio-min", "--cascade-anger-av-min"):
        for value in ("nan", "inf", "-.1", "1.1"):
            with pytest.raises(SystemExit):
                parser.parse_args([flag, value])
    original = de.arm_prompt_sha256
    baseline = de.stage2_prompt_sha256(CASCADE)
    assert baseline and len(baseline) == 64 and baseline == de.stage2_prompt_sha256(CASCADE)
    for name in ("audio_logit_sink", "logit", "av_logit_sink"):
        with monkeypatch.context() as patch:
            patch.setattr(de, "arm_prompt_sha256",
                          lambda spec: "changed" if spec.arm_id == de.STAGE2_ARMS[name] else original(spec))
            assert de.stage2_prompt_sha256(CASCADE) != baseline
    for name in de.STAGE2_ARMS:
        if name != CASCADE:
            assert de.stage2_prompt_sha256(name) == original(ebr.ARM_REGISTRY[de.STAGE2_ARMS[name]])


def test_cascade_cold_verify_and_old_config_replay(tmp_path: Path, fakes: Fakes,
                                                  subprocess_in_process: list[Any]) -> None:
    directory = _long_cues(_make_episode(tmp_path))
    fakes.outputs[(de.STAGE2_ARMS[CASCADE], 4)] = _cascade_output()
    fakes.outputs[(de.STAGE2_ARMS["logit"], 4)] = _cascade_output("sad")
    fakes.outputs[(de.STAGE2_ARMS[CASCADE], 5)] = _cascade_output("anger")
    fakes.outputs[(de.STAGE2_ARMS["av_logit_sink"], 5)] = _cascade_output(scores={"anger": .1})
    path = tmp_path / "cascade.json"
    saved = _run(directory, path, "--stage2-mode", CASCADE, "--cascade-sad-audio-min", ".22",
                  "--cascade-anger-av-min", ".45", defaults=())
    assert saved["config"]["prompt_sha256"] == {CASCADE: de.stage2_prompt_sha256(CASCADE)}
    assert de.main(["--cold-verify", str(path)]) == 0
    args = de.build_parser().parse_args(subprocess_in_process[-1][0][3:])
    assert (args.cascade_sad_audio_min, args.cascade_anger_av_min) == (.22, .45)
    assert saved["cues"][3]["prediction"]["core"] == "sad"
    assert saved["cues"][4]["prediction"]["core"] == "neutral"
    fresh = copy.deepcopy(saved)
    fresh["cues"][3][f"stage2_{CASCADE}"]["raw"]["cascade_audio_scores"]["sad"] += .001
    assert not de.compare_documents(saved, fresh)["passed"]
    assert de.compare_documents(saved, fresh, .01)["passed"]
    fresh["cues"][3][f"stage2_{CASCADE}"]["raw"]["cascade_action"] = "audio_only"
    assert not de.compare_documents(saved, fresh, 1)["passed"]
    prompt_drift = copy.deepcopy(saved)
    prompt_drift["config"]["prompt_sha256"][CASCADE] = "0" * 64
    cmp_prompt = de.compare_documents(saved, prompt_drift)
    assert not cmp_prompt["passed"] and not cmp_prompt["prompt_match"]
    # Simulate pre-Wave-9 documents in all previously supported modes; no GPU or real-file reruns.
    for mode in ("fastgen", "logit", "both", "audio_logit_sink", MIXED):
        legacy_path = tmp_path / f"old_{mode}.json"
        legacy = _run(directory, legacy_path, "--stage2-mode", mode, defaults=())
        del legacy["config"]["cascade_sad_audio_min"]
        del legacy["config"]["cascade_anger_av_min"]
        legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
        assert de.main(["--cold-verify", str(legacy_path)]) == 0
        replay = de.build_parser().parse_args(subprocess_in_process[-1][0][3:])
        assert (replay.cascade_sad_audio_min, replay.cascade_anger_av_min) == (.2, .4)
