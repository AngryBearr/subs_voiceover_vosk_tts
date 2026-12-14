"""CPU-only tests for the annotation vocabulary and acoustic safeguards."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from research.emotion_taxonomy import (
    CORE_EMOTIONS,
    CORE_HOTKEYS,
    CORE_LABELS_RU,
    DELIVERY_TAGS,
    GUARD_REASONS,
    apply_guards,
    build_phase1_label_config,
    build_phase2_label_config,
    compute_speaker_baselines,
    detect_base_guards,
    extract_cue_acoustics,
    map_core_to_tts_mood,
)


def test_closed_vocabulary_and_configs() -> None:
    assert CORE_EMOTIONS == (
        "neutral", "sad", "anger", "fear", "joy", "surprise", "disgust", "amusement", "weary",
    )
    assert tuple(CORE_LABELS_RU) == CORE_EMOTIONS
    assert list(CORE_LABELS_RU.values()) == [
        "Обычная речь (без эмоции)", "Грусть", "Злость / раздражение", "Страх / тревога",
        "Радость / восторг", "Удивление / шок", "Отвращение / презрение", "Смешно / шутка",
        "Усталость / облегчение",
    ]
    assert list(CORE_HOTKEYS.values()) == list("123456789")
    first = build_phase1_label_config()
    assert first["primary_label"] == "Основная эмоция"
    assert [c["id"] for c in first["choices"]] == list(CORE_EMOTIONS)
    assert [c["key"] for c in first["choices"]] == list("123456789")
    assert first["choices"][0]["skip_intensity"] is True
    assert first["intensity_choices"] == [
        {"id": 1, "label": "Сдержанно", "key": "Q"},
        {"id": 2, "label": "Заметно", "key": "W"},
        {"id": 3, "label": "Сильно", "key": "E"},
    ]
    assert [c["id"] for c in first["delivery_tags"]] == list(DELIVERY_TAGS)
    assert first["allow_alt"] and first["allow_unclear"] and first["hide_text_by_default"]
    second = build_phase2_label_config()
    assert second["primary_label"] == "Оценка утверждения"
    assert [(c["id"], c["key"]) for c in second["choices"]] == [
        ("confirmed", "1"), ("wrong_emotion", "2"), ("false_alarm", "3"), ("unclear", "4"),
    ]
    assert all(c["skip_intensity"] for c in second["choices"])
    assert not second["allow_alt"] and not second["allow_unclear"]
    first["choices"][0]["label"] = "mutated"
    assert build_phase1_label_config()["choices"][0]["label"] != "mutated"


@pytest.mark.parametrize(("core", "mood"), [
    ("sad", "sad"), ("anger", "angry"), ("fear", "fearful"), ("joy", "happy"),
    ("amusement", "happy"), ("weary", "sad"), ("surprise", "neutral"), ("disgust", "neutral"),
])
def test_lossy_mapping(core: str, mood: str) -> None:
    result = map_core_to_tts_mood(core, 3, ["tense"])
    assert result == {"tts_mood": mood, "strength": 0 if mood == "neutral" else 3,
                      "whisper": False, "shout": False}


def test_neutral_delivery_unknown_and_conflicting_flags() -> None:
    assert map_core_to_tts_mood("neutral", None, ["shout"]) == {
        "tts_mood": "neutral", "strength": 0, "whisper": False, "shout": True,
    }
    assert map_core_to_tts_mood("neutral", 0, ["whisper"])["whisper"]
    assert not map_core_to_tts_mood("unknown", None, ["shout"])["shout"]
    both = map_core_to_tts_mood("anger", 2, ["whisper", "shout"])
    assert not both["whisper"] and not both["shout"]


def test_canonical_order_guard_neutralization_and_raw_retention() -> None:
    scores = {"anger": 0.8, "neutral": 0.2}
    result = apply_guards("anger", 3, ["shout", "whisper", "tense"], 0.8,
                          ["noise", "overlap", "noise"], 0.6, cue=17, alt="fear", scores=scores)
    assert list(result) == [
        "cue", "core", "alt", "intensity", "delivery", "confidence", "guard", "final", "raw",
    ]
    assert list(result["final"]) == ["tts_mood", "strength", "whisper", "shout"]
    assert result["guard"] == ["overlap", "noise"]
    assert result["core"] == "neutral" and result["intensity"] is None and not result["delivery"]
    assert result["final"] == {"tts_mood": "neutral", "strength": 0, "whisper": False, "shout": False}
    assert result["raw"] == {"core": "anger", "scores": scores}
    assert result["cue"] == 17 and result["alt"] == "fear"
    scores["anger"] = 0
    assert result["raw"]["scores"]["anger"] == 0.8


def test_exact_six_arg_call_and_low_confidence() -> None:
    result = apply_guards("joy", 2, ["firm", "laugh", "laugh"], 0.9, [], 0.6)
    assert result["delivery"] == ["laugh", "firm"]
    assert result["guard"] == [] and result["final"]["strength"] == 2
    for core, intensity in (("joy", 2), ("unknown", None)):
        guarded = apply_guards(core, intensity, ["shout"], 0.5, [], 0.6)
        assert guarded["guard"] == ["low_confidence"]
        assert guarded["final"]["strength"] == 0 and not guarded["final"]["shout"]
    assert apply_guards("joy", 2, [], 0.6, [], 0.6)["core"] == "joy"


@pytest.mark.parametrize("kwargs", [
    {"core": "rage"}, {"intensity": 4}, {"intensity": None}, {"delivery": ["sing"]},
    {"confidence": float("nan")}, {"confidence": -1}, {"min_confidence": 2},
    {"guards": ["nonsense"]}, {"scores": {"rage": 1}}, {"scores": {"anger": float("inf")}},
    {"intensity": 2.0}, {"intensity": True}, {"alt": "anger"},
])
def test_prediction_validation(kwargs: dict[str, object]) -> None:
    params = dict(core="anger", intensity=2, delivery=[], confidence=0.8, guards=[], min_confidence=0.6)
    params.update(kwargs)
    with pytest.raises(ValueError):
        apply_guards(**params)
    with pytest.raises(ValueError):
        map_core_to_tts_mood("neutral", 2, [])


def test_guard_thresholds_and_order() -> None:
    assert detect_base_guards({"overlap": True, "ocr": True}, 5.99, 0.549) == [
        "overlap", "noise", "too_short", "caption",
    ]
    assert detect_base_guards({}, 6, 0.55) == []
    assert detect_base_guards({}, None, 1) == ["noise"]
    assert tuple(GUARD_REASONS) == (
        "overlap", "music", "noise", "too_short", "separation_lost", "caption", "low_confidence",
    )


def _baseline_cue(index: int, value: float, **metadata: object) -> dict[str, object]:
    return {
        "id": str(index), "speaker": "S01", "episode": "episode1", "split": "dev", "show": "show",
        "acoustics": {"f0_median_st": value, "rms_db": value, "tilt_db": value,
                      "voicing_fraction": value, "speech_s": 1.0, "snr_db": 20,
                      "pitch_reliable": True},
        **metadata,
    }


def test_baselines_leave_one_out_no_episode_split_show_crossing() -> None:
    rows = [_baseline_cue(0, 4), *[_baseline_cue(i, 0) for i in range(1, 4)]]
    rows.extend([
        _baseline_cue(4, 999, episode="other"), _baseline_cue(5, 999, split="eval"),
        _baseline_cue(6, 999, show="other"), _baseline_cue(7, 999, overlap=True),
        _baseline_cue(8, 999, speaker="S02"), _baseline_cue(9, 999, ocr=True),
    ])
    before = copy.deepcopy(rows)
    result = compute_speaker_baselines(rows)
    assert rows == before
    mine = result["0"]
    assert mine["pool_ids"] == ["1", "2", "3"]
    assert mine["z_f0"] == 4 and mine["z_rms"] == 2
    assert mine["features"]["f0_median_st"]["median"] == 0
    rows[0]["acoustics"]["f0_median_st"] = 8
    after = compute_speaker_baselines(rows)["0"]
    assert after["features"] == mine["features"]  # no self-influence on reference
    assert after["z_f0"] == 6  # bounded score
    assert result["4"]["z_f0"] is None


def test_sparse_missing_pitch_and_outlier_baselines() -> None:
    rows = [_baseline_cue(i, 0) for i in range(4)]
    rows[0]["acoustics"]["f0_median_st"] = None
    result = compute_speaker_baselines(rows)
    assert result["0"]["z_f0"] is None and result["0"]["z_rms"] == 0
    assert result["1"]["z_f0"] is None  # only two other valid pitch values
    assert compute_speaker_baselines(rows[:2])["0"]["z_rms"] is None
    rows[0]["acoustics"]["rms_db"] = float("nan")
    assert compute_speaker_baselines(rows)["0"]["z_rms"] is None


def test_cpu_acoustics_tone_silence_and_path_alignment(tmp_path: Path) -> None:
    t = np.arange(16_000) / 16_000
    tone = 0.2 * np.sin(2 * np.pi * 200 * t)
    audio = np.r_[np.zeros(4800), tone, np.zeros(4800)]
    path = tmp_path / "tone.wav"
    sf.write(path, audio, 16_000, subtype="PCM_16")
    measured = extract_cue_acoustics(path, 0.3, 1.3)
    assert measured["duration_s"] == 1
    assert measured["speech_s"] > 0.9
    assert measured["f0_median_hz"] == pytest.approx(200, abs=2)
    assert measured["pitch_reliable"] and measured["voicing_fraction"] > 0.9
    assert measured["snr_db"] > 50
    assert measured["rms_db"] == pytest.approx(-17, abs=1)
    assert measured["centroid_hz"] > 0 and measured["tilt_db"] < 0
    array_measure = extract_cue_acoustics(audio, 0.3, 1.3)
    assert array_measure["f0_median_hz"] == pytest.approx(measured["f0_median_hz"], abs=0.1)
    silence = extract_cue_acoustics(np.zeros(16_000))
    assert silence["speech_s"] == 0 and silence["f0_median_hz"] is None
    short = extract_cue_acoustics(np.ones(100))
    assert short["f0_median_hz"] is None


def test_acoustic_validation(tmp_path: Path) -> None:
    for audio, kwargs in (
        (np.ones((100, 2)), {}), (np.ones(100), {"sample_rate": 8000}),
        (np.ones(100), {"start_s": -1}), (np.ones(100), {"end_s": 3}),
    ):
        with pytest.raises(ValueError):
            extract_cue_acoustics(audio, **kwargs)
    path = tmp_path / "wrong.wav"
    sf.write(path, np.zeros(1000), 8000)
    with pytest.raises(ValueError, match="16 kHz mono"):
        extract_cue_acoustics(path)


def test_energy_window_edges_and_target_duration_guard() -> None:
    tone = 0.2 * np.sin(2 * np.pi * 180 * np.arange(8800) / 16000)
    result = extract_cue_acoustics(tone)
    assert result["speech_s"] == pytest.approx(0.55)
    assert result["active_frames"] >= 12 and result["voiced_frames"] >= 5
    assert detect_base_guards({"start": 0, "end": 550}, 20, 0.1) == []
    assert detect_base_guards({"start": 0, "end": 400}, 20, 0.9) == ["too_short"]


def test_array_and_file_use_same_local_noise_context(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    audio = (rng.normal(0, 0.002, 48000)).astype(np.float32)
    audio[:12000] = 0.8  # far loud distractor must not affect local noise floor
    audio[36000:] = 0   # far quiet distractor must not affect it either
    audio[19200:28000] = 0.2 * np.sin(2 * np.pi * 180 * np.arange(8800) / 16000)
    path = tmp_path / "local.wav"
    sf.write(path, audio, 16000, subtype="FLOAT")
    array_result = extract_cue_acoustics(audio, 1.2, 1.75)
    file_result = extract_cue_acoustics(path, 1.2, 1.75)
    assert array_result == file_result
    assert -60 < array_result["noise_floor_db"] < -45


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 0, -1])
def test_invalid_duration_guards(bad: float) -> None:
    assert "too_short" in detect_base_guards({}, 20, bad)
    assert "too_short" in detect_base_guards({"duration": bad}, 20, 1)
    assert "too_short" in detect_base_guards({"start": 0, "end": 1000, "duration": bad}, 20, 1)
    for timestamps in ({"start": bad, "end": bad}, {"start_s": bad, "end_s": bad}):
        assert "too_short" in detect_base_guards(timestamps, 20, 1)


def test_pitch_edges_are_not_clamped_and_nonfinite_is_unvoiced(monkeypatch: pytest.MonkeyPatch) -> None:
    pitch = SimpleNamespace(x1=0.2, dx=0.01, nx=3,
                            selected_array={"frequency": np.array([200, np.inf, 200])})
    sound = SimpleNamespace(to_pitch_ac=lambda **kwargs: pitch)
    monkeypatch.setitem(sys.modules, "parselmouth", SimpleNamespace(Sound=lambda *args: sound))
    signal = 0.2 * np.sin(2 * np.pi * 180 * np.arange(16000) / 16000)
    measured = extract_cue_acoustics(signal)
    assert measured["voiced_frames"] == 2
    assert measured["voicing_fraction"] == pytest.approx(2 / measured["active_frames"])
    assert measured["f0_median_hz"] is None


def test_baseline_reference_guards_only_checked_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import research.emotion_taxonomy as module

    original = module.detect_base_guards
    calls = []

    def counted(cue: dict, snr: float, speech_s: float) -> list[str]:
        calls.append(cue["id"])
        return original(cue, snr, speech_s)

    monkeypatch.setattr(module, "detect_base_guards", counted)
    rows = [_baseline_cue(i, 0) for i in range(6)]
    module.compute_speaker_baselines(rows)
    assert calls == [str(i) for i in range(6)]
