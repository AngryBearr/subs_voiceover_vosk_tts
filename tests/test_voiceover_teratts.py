"""TeraTTS engine: blended voices (no model needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from voiceover.engine_teratts import TeraTTSEngine, prevent_pcm_clipping, style_dir


def _release(tmp_path: Path) -> Path:
    release = tmp_path / "release"
    for voice, value in (("ru_f1", 1.0), ("ru_f2", 3.0)):
        (release / "styles" / voice).mkdir(parents=True)
        np.save(release / "styles" / voice / "style_ttl.npy", np.full((1, 50, 256), value, np.float32))
        np.save(release / "styles" / voice / "style_dp.npy", np.full((1, 8, 16), value, np.float32))
    return release


def test_blend_is_the_mean_of_its_voices_and_made_once(tmp_path: Path) -> None:
    release = _release(tmp_path)
    assert style_dir(release, "ru_f1", tmp_path / "styles") == release / "styles" / "ru_f1"
    blend = style_dir(release, "ru_f1+ru_f2", tmp_path / "styles")
    assert blend == tmp_path / "styles" / "ru_f1+ru_f2"
    assert np.load(blend / "style_ttl.npy").shape == (1, 50, 256)
    assert float(np.load(blend / "style_dp.npy").mean()) == pytest.approx(2.0)
    mtime = (blend / "style_ttl.npy").stat().st_mtime_ns
    style_dir(release, "ru_f1+ru_f2", tmp_path / "styles")
    assert (blend / "style_ttl.npy").stat().st_mtime_ns == mtime


def test_blend_voices_are_checked_part_by_part(tmp_path: Path) -> None:
    engine = TeraTTSEngine.__new__(TeraTTSEngine)
    engine.path = _release(tmp_path)
    engine._check_voice("ru_f1+ru_f2")
    with pytest.raises(ValueError, match="ru_x"):
        engine._check_voice("ru_f1+ru_x")


def test_lost_short_words_count_against_a_take() -> None:
    engine = TeraTTSEngine.__new__(TeraTTSEngine)
    engine.verify = {"retry_lost_words": True}
    check = {"cer": 0.0, "diffs": [], "stretch": 1.0, "heard": "так и есть"}
    assert engine._score("Да, так и есть.", check)[1] == 1
    engine.verify = {"retry_lost_words": False}
    assert engine._score("Да, так и есть.", check) == (0.0, 0)


def test_a_take_heard_with_another_stress_is_taken_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import soundfile as sf

    from voiceover import stress_listen

    engine = TeraTTSEngine.__new__(TeraTTSEngine)
    engine.verify = {"enabled": True, "attempts": 3, "retry_lost_words": True}
    engine.base_rate, engine.target_syl_per_sec, engine.rate_tolerance = 1.0, 5.0, 10.0
    engine.device, engine._recognizer, engine._listener = "cpu", None, None
    engine._listen = {"натали"}
    seeds: list[int] = []

    def take(model, text, voice, wav, scale, seed):  # noqa: ANN001
        seeds.append(seed)
        sf.write(str(wav), np.full(4410, (seed - 1230) / 10, np.float32), 44100)
        return 0.1, 0.1, 0, 0

    class Listener:
        def __init__(self, device: str) -> None: ...

        def __call__(self, audio, rate, text, words):  # noqa: ANN001
            right = float(audio[0]) > 0.55  # the third take (seed 1236) says it right
            return [{"word": "натали", "want": 0, "heard": 0 if right else 2, "p_want": 0.9 if right else 0.1,
                     "wrong": not right}]

    monkeypatch.setattr(engine, "_take", take)
    monkeypatch.setattr(engine, "_check", lambda text, wav: {"cer": 0.0, "diffs": [], "stretch": 1.0,
                                                             "flags": [], "heard": "натали привет"})
    monkeypatch.setattr(stress_listen, "StressListener", Listener)
    entry = engine._synth_one(None, "Н+атали, прив+ет.", "ru_m5", tmp_path / "a.wav")
    assert seeds == [1234, 1235, 1236] and entry["seed"] == 1236
    assert entry["stress"] == {"words": ["натали"], "wrong": [], "heard": entry["stress"]["heard"]}
    seeds.clear()
    cached = {**entry, "stress": None}
    again = engine._synth_one(None, "Н+атали, прив+ет.", "ru_m5", tmp_path / "a.wav", cached)
    assert seeds == [] and again["seed"] == 1236  # the cached take was right: only heard


def test_loud_takes_are_scaled_under_full_scale_before_16_bit(tmp_path: Path) -> None:
    import soundfile as sf

    from voiceover.audio_quality import check_audio_quality

    rate = 44100
    t = np.arange(rate) / rate
    loud = (1.4 * np.sin(2 * np.pi * 220 * t)).astype(np.float64)
    out = prevent_pcm_clipping(loud)
    assert out.dtype == np.float32 and float(np.max(np.abs(out))) == pytest.approx(0.95, abs=1e-6)
    wav = tmp_path / "take.wav"
    sf.write(str(wav), out, rate, subtype="PCM_16")
    pcm, _ = sf.read(str(wav), dtype="int16")
    assert int(np.abs(pcm.astype(np.int32)).max()) < 32767  # no saturated samples
    assert "clipping" not in check_audio_quality(sf.read(str(wav), dtype="float32")[0], rate).flags
    sf.write(str(wav), loud, rate, subtype="PCM_16")  # without the fix: flat tops
    assert "clipping" in check_audio_quality(sf.read(str(wav), dtype="float32")[0], rate).flags


def test_quiet_empty_and_silent_takes_are_left_alone() -> None:
    quiet = (0.8 * np.sin(np.linspace(0, 50, 4000))).astype(np.float32)
    out = prevent_pcm_clipping(quiet)
    assert out.dtype == np.float32 and out.tobytes() == quiet.tobytes()
    assert prevent_pcm_clipping(np.array([], dtype=np.float32)).size == 0
    assert not prevent_pcm_clipping(np.zeros(100)).any()
    exact = np.array([0.95, -0.95], dtype=np.float32)
    assert prevent_pcm_clipping(exact).tobytes() == exact.tobytes()
