"""Tests of stt.acoustic: acoustic hygiene tags on synthetic speech-like signals (CPU only, no downloads)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.signal import butter, fftconvolve, sosfiltfilt

from stt import acoustic
from stt.acoustic import (ACOUSTIC_VERSION, AcousticProfile, AudioTagger, TagScore, TrackBaseline, analyze_clip,
                          analyze_cues, estimate_track_baseline, load_acoustic, save_acoustic)

SR = 16_000
TAGS = {"band_limited_radio", "reverb_proxy", "scream_cry", "speech_over_music", "singing_only"}


# ---------------------------------------------------------------------------------------------------------------
# synthetic signals


def voice(dur: float = 3.0, f0: float = 130.0, tilt: float = 1.5, seed: int = 0, on: float = 0.22,
          off: float = 0.08, glide: float = 0.0, sr: int = SR) -> np.ndarray:
    """Harmonic speech-like signal: syllable bursts, spectral tilt ``tilt`` (1.5 ~ typical TV dialogue)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * sr)) / sr
    f0_t = f0 * (1 + glide * t / dur) * (1 + 0.04 * np.sin(2 * np.pi * 0.7 * t))
    phase = 2 * np.pi * np.cumsum(f0_t) / sr
    sig = np.zeros_like(t)
    for k in range(1, 80):
        fk = f0 * k
        if fk * (1 + glide) > 7800:
            break
        amp = 1.0 / (1 + fk / 500.0) ** tilt
        if fk < 180:
            amp *= 0.5
        sig += amp * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
    sig += 0.02 * rng.standard_normal(len(t)) * sig.std()
    pos = np.mod(t, on + off)
    env = np.where(pos < on, np.sin(np.pi * np.clip(pos / on, 0, 1)) ** 0.3, 0.0)
    out = sig * env
    return 0.3 * out / np.abs(out).max()


def _filter(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    y = sosfiltfilt(sos, x)
    return 0.3 * y / np.abs(y).max()


def bandpass(x: np.ndarray, lo: float, hi: float, order: int = 6) -> np.ndarray:
    return _filter(x, butter(order, (lo, hi), btype="bandpass", fs=SR, output="sos"))


def lowpass(x: np.ndarray, hi: float, order: int = 2) -> np.ndarray:
    return _filter(x, butter(order, hi, btype="lowpass", fs=SR, output="sos"))


def shout(seed: int = 2) -> np.ndarray:
    """High, rising, bright and clipped voice."""
    return np.clip(voice(dur=3.0, f0=300.0, tilt=0.6, glide=0.8, on=0.4, off=0.1, seed=seed) * 5, -1.0, 1.0)


def reverberate(x: np.ndarray, rt60: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(1.5 * rt60 * SR)
    t = np.arange(n) / SR
    h = rng.standard_normal(n) * 10 ** (-3 * t / rt60)
    h[0] = 3 * np.abs(h).max()
    y = fftconvolve(x, h)[:len(x)]
    return 0.3 * y / np.abs(y).max()


def track(clips: list[np.ndarray], gap_s: float = 0.5) -> np.ndarray:
    gap = np.zeros(int(gap_s * SR))
    return np.concatenate([part for clip in clips for part in (clip, gap)])


@pytest.fixture(scope="module")
def tv_baseline() -> TrackBaseline:
    """A modern track of ordinary dialogue."""
    clips = [voice(dur=4.0, f0=f0, seed=seed) for seed, f0 in enumerate((110, 125, 140, 190, 210, 230, 120, 200))]
    return estimate_track_baseline(track(clips, gap_s=0.0), SR)


@pytest.fixture(scope="module")
def vintage_audio() -> np.ndarray:
    """A dull vintage track (everything low-passed)."""
    clips = [lowpass(voice(dur=4.0, f0=f0, tilt=1.3, seed=seed), 2200.0)
             for seed, f0 in enumerate((110, 125, 140, 190, 210, 230))]
    return track(clips, gap_s=0.0)


def _json_roundtrip(data: Any) -> Any:
    return json.loads(json.dumps(data, allow_nan=False))


# ---------------------------------------------------------------------------------------------------------------
# baseline


def test_baseline_of_modern_track(tv_baseline: TrackBaseline) -> None:
    assert tv_baseline.sample_count >= 5
    assert not tv_baseline.narrowband_track
    assert -20.0 < tv_baseline.median_high_ratio_db < -12.0
    assert tv_baseline.median_rolloff95_hz > 2000.0
    restored = TrackBaseline.from_dict(_json_roundtrip(tv_baseline.to_dict()))
    assert restored == tv_baseline


def test_baseline_skips_silence_and_respects_max_samples() -> None:
    clips = [voice(dur=4.0, seed=i) for i in range(6)]
    audio = track(clips, gap_s=8.0)  # long silent stretches between speech
    baseline = estimate_track_baseline(audio, SR, max_samples=3)
    assert baseline.sample_count == 3
    spans = [(i * 12.0, i * 12.0 + 4.0) for i in range(6)]
    assert estimate_track_baseline(audio, SR, spans).sample_count == 6


def test_baseline_of_silence_is_unusable() -> None:
    baseline = estimate_track_baseline(np.zeros(SR * 20), SR)
    assert baseline.sample_count == 0 and not baseline.narrowband_track
    assert estimate_track_baseline(np.zeros(0), SR).sample_count == 0
    # an unusable baseline falls back to the absolute detector
    clip = voice(seed=7)
    assert analyze_clip(clip, SR, baseline=baseline).tags["band_limited_radio"].details["mode"] == "absolute"


def test_vintage_track_is_narrowband(vintage_audio: np.ndarray) -> None:
    baseline = estimate_track_baseline(vintage_audio, SR)
    assert baseline.sample_count >= 5
    assert baseline.narrowband_track


# ---------------------------------------------------------------------------------------------------------------
# band_limited_radio


def test_broadband_voice_is_not_radio(tv_baseline: TrackBaseline) -> None:
    clip = voice(seed=11, f0=150)
    for baseline in (None, tv_baseline):
        tag = analyze_clip(clip, SR, baseline=baseline).tags["band_limited_radio"]
        assert tag.status == "ok"
        assert not tag.active and tag.score < 0.2


def test_bandpass_voice_is_radio_without_baseline() -> None:
    profile = analyze_clip(bandpass(voice(seed=11, f0=150), 300, 3400), SR)
    tag = profile.tags["band_limited_radio"]
    assert tag.active and tag.score >= 0.55
    assert tag.details["mode"] == "absolute"
    assert profile.distorted


def test_bandpass_voice_is_radio_with_baseline(tv_baseline: TrackBaseline) -> None:
    profile = analyze_clip(bandpass(voice(seed=11, f0=150), 300, 3400), SR, baseline=tv_baseline)
    tag = profile.tags["band_limited_radio"]
    assert tag.active and tag.score >= 0.8
    assert tag.details["mode"] == "relative"
    assert profile.metrics["delta_high_db"] is not None and profile.metrics["delta_high_db"] < -6.0


def test_dark_bassy_voice_is_not_radio(tv_baseline: TrackBaseline) -> None:
    """Low highs but plenty of bass (the S51 dark-voice case) must not look like a TV."""
    profile = analyze_clip(voice(seed=5, f0=95, tilt=2.0), SR, baseline=tv_baseline)
    assert profile.metrics["delta_high_db"] < -4.0
    assert not profile.tags["band_limited_radio"].active
    assert profile.tags["band_limited_radio"].score < 0.3


def test_narrowband_track_ordinary_clip_stays_inactive(vintage_audio: np.ndarray) -> None:
    baseline = estimate_track_baseline(vintage_audio, SR)
    ordinary = lowpass(voice(dur=3.0, f0=160, tilt=1.3, seed=21), 2200.0)
    tag = analyze_clip(ordinary, SR, baseline=baseline).tags["band_limited_radio"]
    assert not tag.active and tag.score < 0.3
    assert tag.details["narrowband_track"] is True
    # the absolute detector would have fired on this dull clip: the baseline is what keeps it quiet
    assert analyze_clip(ordinary, SR).tags["band_limited_radio"].score >= tag.score


def test_narrowband_track_tighter_bandpass_fires(vintage_audio: np.ndarray) -> None:
    baseline = estimate_track_baseline(vintage_audio, SR)
    radio = bandpass(voice(dur=3.0, f0=160, tilt=1.3, seed=21), 500, 1500)
    tag = analyze_clip(radio, SR, baseline=baseline).tags["band_limited_radio"]
    assert tag.active and tag.score >= 0.55


# ---------------------------------------------------------------------------------------------------------------
# reverb_proxy


@pytest.fixture(scope="module")
def dry() -> np.ndarray:
    return voice(dur=5.0, on=0.25, off=0.45, seed=3)


def test_dry_vs_reverberant_separated(dry: np.ndarray) -> None:
    dry_tag = analyze_clip(dry, SR, separated_vocals=True).tags["reverb_proxy"]
    wet_tag = analyze_clip(reverberate(dry, 0.8), SR, separated_vocals=True).tags["reverb_proxy"]
    assert dry_tag.status == "ok" and not dry_tag.active and dry_tag.score < 0.3
    assert wet_tag.status == "ok" and wet_tag.active and wet_tag.score >= 0.55
    assert wet_tag.details["reverb_decay_s"] > (dry_tag.details["reverb_decay_s"] or 0.0)
    assert "not a measured" in wet_tag.details["note"]


def test_dry_vs_reverberant_raw_mix(dry: np.ndarray) -> None:
    dry_profile = analyze_clip(dry, SR)
    wet_profile = analyze_clip(reverberate(dry, 0.8), SR)
    assert not dry_profile.tags["reverb_proxy"].active
    wet = wet_profile.tags["reverb_proxy"]
    assert wet.status == "ok" and wet.active
    assert wet_profile.metrics["decay_count"] >= 3
    assert wet_profile.metrics["valley_floor_db"] <= -24.0
    assert wet_profile.distorted


def test_noisy_pauses_raw_mix_is_unknown(dry: np.ndarray) -> None:
    noisy = dry + 0.03 * np.random.default_rng(5).standard_normal(len(dry))
    tag = analyze_clip(noisy, SR).tags["reverb_proxy"]
    assert tag.status == "unknown" and not tag.active and tag.score == 0.0


def test_short_separated_clip_is_unknown(dry: np.ndarray) -> None:
    tag = analyze_clip(dry[:int(1.0 * SR)], SR, separated_vocals=True).tags["reverb_proxy"]
    assert tag.status == "unknown" and not tag.active and tag.score == 0.0


def test_continuous_dry_separated_vocals_without_pauses_is_unknown() -> None:
    continuous = voice(dur=3.0, on=0.29, off=0.01, seed=11)
    profile = analyze_clip(continuous, SR, separated_vocals=True)
    tag = profile.tags["reverb_proxy"]
    assert tag.status == "unknown" and not tag.active and tag.score == 0.0 and not profile.distorted


def test_negative_and_out_of_range_spans_do_not_slice_track() -> None:
    audio = track([voice(dur=2.0, seed=s) for s in range(6)], gap_s=0.5)
    # All spans before 0.0 or past track end must be skipped, never triggering negative Python slice indices
    before = estimate_track_baseline(audio, SR, [(-20.0, -17.0), (-10.0, -8.0), (500.0, 502.0)])
    assert before.sample_count == 0 and not before.usable
    cues = [{"index": i, "start": i * 1000, "end": (i + 2) * 1000} for i in range(1, 7)]
    res = analyze_cues(audio, SR, cues, offset_s=100.0)
    assert res["baseline"]["sample_count"] == 0
    assert all(p["tags"]["band_limited_radio"]["status"] == "insufficient_audio" for p in res["cues"].values())


# ---------------------------------------------------------------------------------------------------------------
# scream_cry


def test_calm_speech_scores_low() -> None:
    for seed, f0 in ((1, 120), (4, 210)):
        tag = analyze_clip(voice(seed=seed, f0=f0), SR).tags["scream_cry"]
        assert not tag.active and tag.score < 0.3


def test_clipped_shout_is_active() -> None:
    profile = analyze_clip(shout(), SR)
    tag = profile.tags["scream_cry"]
    assert tag.active and tag.score >= 0.7
    assert profile.metrics["clip_frac"] > 0.01
    assert profile.distorted


def test_tagger_scream_boosts_score() -> None:
    calm = voice(seed=1)
    plain = analyze_clip(calm, SR).tags["scream_cry"].score
    boosted = analyze_clip(calm, SR, tagger_scores={"scream": 0.5, "speech": 0.8}).tags["scream_cry"]
    weak = analyze_clip(calm, SR, tagger_scores={"scream": 0.02, "speech": 0.8}).tags["scream_cry"]
    assert boosted.active and boosted.score > plain
    assert not weak.active


def test_multilabel_bandpass_shout(tv_baseline: TrackBaseline) -> None:
    """A shout from a loud TV (band-limited, then clipped by the recording) is both band-limited and a scream."""
    raw = voice(dur=3.0, f0=300.0, tilt=0.6, glide=0.8, on=0.4, off=0.1, seed=2)
    profile = analyze_clip(np.clip(bandpass(raw, 300, 3400) * 5, -1.0, 1.0), SR, baseline=tv_baseline)
    assert profile.tags["band_limited_radio"].active
    assert profile.tags["scream_cry"].active
    assert profile.distorted


# ---------------------------------------------------------------------------------------------------------------
# speech_over_music / singing_only

# representative AST group probabilities from the 43-clip benchmark
DEATH_NOTE_OP = {"speech": 0.04, "music": 0.86, "singing": 0.41}
DEATH_NOTE_ED = {"speech": 0.14, "music": 0.53, "singing": 0.06}
LIGHT_EPIC_BGM = {"speech": 0.62, "music": 0.58, "singing": 0.03}
TAR_INTRO = {"speech": 0.31, "music": 0.71, "singing": 0.02}
PLAIN_SPEECH = {"speech": 0.91, "music": 0.04, "singing": 0.01}


@pytest.mark.parametrize("probs", [DEATH_NOTE_OP, DEATH_NOTE_ED])
def test_singing_only_on_op_ed(probs: dict[str, float]) -> None:
    profile = analyze_clip(voice(seed=2), SR, tagger_scores=probs)
    sing, som = profile.tags["singing_only"], profile.tags["speech_over_music"]
    assert sing.status == "ok" and sing.active and sing.score >= 0.55
    assert not som.active
    assert not profile.distorted  # music tags are not distortions


@pytest.mark.parametrize("probs", [LIGHT_EPIC_BGM, TAR_INTRO])
def test_speech_over_music(probs: dict[str, float]) -> None:
    profile = analyze_clip(voice(seed=2), SR, tagger_scores=probs)
    assert profile.tags["speech_over_music"].active and profile.tags["speech_over_music"].status == "ok"
    assert not profile.tags["singing_only"].active and profile.tags["singing_only"].score < 0.55


def test_plain_speech_has_no_music_tags() -> None:
    profile = analyze_clip(voice(seed=2), SR, tagger_scores=PLAIN_SPEECH)
    assert not profile.tags["speech_over_music"].active
    assert not profile.tags["singing_only"].active


def test_without_tagger_singing_is_unknown_and_music_estimate_conservative(dry: np.ndarray) -> None:
    clean = analyze_clip(dry, SR)
    assert clean.tags["singing_only"] == TagScore(False, 0.0, "unknown", clean.tags["singing_only"].details)
    assert clean.tags["speech_over_music"].status == "unknown" and not clean.tags["speech_over_music"].active
    bed = dry + 0.05 * np.random.default_rng(9).standard_normal(len(dry))
    filled = analyze_clip(bed, SR)
    assert filled.tags["speech_over_music"].status == "dsp_estimate"
    assert filled.tags["singing_only"].status == "unknown" and not filled.tags["singing_only"].active
    # separated vocals never get a DSP music estimate
    assert analyze_clip(bed, SR, separated_vocals=True).tags["speech_over_music"].status == "unknown"


# ---------------------------------------------------------------------------------------------------------------
# safety


@pytest.mark.parametrize("clip", [
    np.zeros(0), np.zeros(SR * 2), np.full(SR, np.nan), np.full(SR, np.inf), voice()[:int(0.1 * SR)],
])
def test_degenerate_clips_are_insufficient(clip: np.ndarray) -> None:
    profile = analyze_clip(clip, SR)
    assert set(profile.tags) == TAGS
    assert all(tag.status == "insufficient_audio" and not tag.active and tag.score == 0.0
               for tag in profile.tags.values())
    assert not profile.distorted
    _json_roundtrip(profile.to_dict())  # no NaN/inf


def test_partly_nan_clip_is_safe() -> None:
    clip = voice(seed=3)
    clip[1000:1100] = np.nan
    data = _json_roundtrip(analyze_clip(clip, SR).to_dict())
    assert set(data["tags"]) == TAGS


def test_other_rates_channels_and_int16() -> None:
    clip = voice(seed=6, sr=48_000)
    stereo = np.stack([clip, clip])
    pcm = (voice(seed=6) * 32767).astype(np.int16)
    for audio, rate in ((clip, 48_000), (stereo, 48_000), (stereo.T, 48_000), (pcm, SR)):
        profile = analyze_clip(audio, rate)
        assert isinstance(profile, AcousticProfile)
        assert abs(profile.duration_s - 3.0) < 0.01
        assert not profile.tags["band_limited_radio"].active


def test_profile_to_dict_shape() -> None:
    data = _json_roundtrip(analyze_clip(voice(seed=1), SR).to_dict())
    assert set(data) == {"duration_s", "speech_s", "distorted", "tags", "metrics"}
    assert set(data["tags"]) == TAGS
    for tag in data["tags"].values():
        assert set(tag) == {"active", "score", "status", "details"}
        assert 0.0 <= tag["score"] <= 1.0


# ---------------------------------------------------------------------------------------------------------------
# analyze_cues / save / load


def test_analyze_cues_roundtrip(tmp_path: Path) -> None:
    normal = [voice(dur=2.0, f0=f0, seed=s) for s, f0 in enumerate((120, 140, 200, 220, 130, 180))]
    radio = bandpass(voice(dur=2.0, f0=150, seed=40), 300, 3400)
    clips = normal + [radio]
    audio = track(clips, gap_s=0.5)
    offset = 100.0
    cues: list[dict[str, Any]] = []
    t = offset
    for i, clip in enumerate(clips, start=1):
        dur = len(clip) / SR
        cues.append({"index": i, "start": int(round(t * 1000)), "end": int(round((t + dur) * 1000)), "text": ["Hello."]})
        t += dur + 0.5
    cues.append({"index": 99, "start": 5_000_000, "end": 5_002_000, "text": ["Out of range."]})
    cues.append({"index": 100, "start": 110_000, "end": 110_000, "text": ["Empty."]})
    tagger = {7: {"speech": 0.9, "music": 0.0, "singing": 0.0, "scream": 0.0}}
    result = analyze_cues(audio, SR, cues, offset_s=offset, tagger_by_index=tagger)
    assert result["version"] == ACOUSTIC_VERSION
    assert result["baseline"]["sample_count"] >= 5
    assert set(result["cues"]) == {str(i) for i in range(1, 8)} | {"99", "100"}
    assert result["cues"]["7"]["tags"]["band_limited_radio"]["active"]
    assert result["cues"]["7"]["tags"]["singing_only"]["status"] == "ok"
    assert not any(result["cues"][str(i)]["tags"]["band_limited_radio"]["active"] for i in range(1, 7))
    assert result["cues"]["99"]["tags"]["scream_cry"]["status"] == "insufficient_audio"
    assert result["cues"]["100"]["tags"]["scream_cry"]["status"] == "insufficient_audio"

    path = tmp_path / "sub" / "acoustic.json"
    save_acoustic(path, result)
    assert load_acoustic(path) == _json_roundtrip(result)
    assert load_acoustic(path, cues=cues) == _json_roundtrip(result)
    assert load_acoustic(path, cues=cues[:-1]) is None  # fingerprint mismatch detects stale numbering
    json.loads(path.read_text(encoding="utf-8"))  # strict JSON


def test_analyze_cues_with_given_baseline(tv_baseline: TrackBaseline) -> None:
    clip = voice(seed=1)
    result = analyze_cues(clip, SR, [{"start": 0.0, "end": 3.0}], baseline=tv_baseline, time_unit="s")
    assert result["baseline"] == tv_baseline.to_dict()
    assert set(result["cues"]) == {"0"}
    assert result["cues"]["0"]["tags"]["band_limited_radio"]["status"] == "ok"
    with pytest.raises(ValueError, match="time_unit"):
        analyze_cues(clip, SR, [{"start": 0, "end": 1000}], time_unit="minutes")
    with pytest.raises(ValueError, match="sample_rate"):
        analyze_cues(clip, 0, [{"start": 0, "end": 1000}])


def test_tagger_propagates_cuda_oom_when_not_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    tagger = AudioTagger(device="cuda", strict=False)
    monkeypatch.setattr(tagger, "_load_backend", lambda: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")))
    with pytest.raises(RuntimeError, match="out of memory"):
        tagger.load()


def test_save_sanitizes_and_load_rejects_bad_files(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    save_acoustic(path, {"version": ACOUSTIC_VERSION, "x": math.nan, "name": "Лайт", "cues": {}})
    text = path.read_text(encoding="utf-8")
    assert "Лайт" in text and "NaN" not in text
    assert load_acoustic(path) == {"version": ACOUSTIC_VERSION, "x": None, "name": "Лайт", "cues": {}}
    assert load_acoustic(tmp_path / "missing.json") is None
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert load_acoustic(tmp_path / "broken.json") is None
    (tmp_path / "old.json").write_text(json.dumps({"version": 0}), encoding="utf-8")
    assert load_acoustic(tmp_path / "old.json") is None


# ---------------------------------------------------------------------------------------------------------------
# AudioTagger (mocked backend)


LABELS = ["Speech", "Male speech, man speaking", "Singing", "Music", "Theme music", "Television", "Screaming",
          "Applause", "Dog"]


class FakeExtractor:
    def __init__(self) -> None:
        self.lengths: list[list[int]] = []
        self.rates: list[int] = []

    def __call__(self, clips: list[np.ndarray], sampling_rate: int, return_tensors: str) -> dict[str, Any]:
        import torch

        self.lengths.append([len(c) for c in clips])
        self.rates.append(sampling_rate)
        return {"input_values": torch.tensor([[float(np.abs(c).max())] for c in clips])}


class FakeModel:
    def __call__(self, input_values: Any) -> SimpleNamespace:
        import torch

        n = input_values.shape[0]
        logits = torch.full((n, len(LABELS)), -10.0)
        logits[:, 0] = 2.0  # speech ~0.88
        logits[:, 3] = 0.0  # music 0.5
        logits[:, 4] = 1.0  # theme music ~0.73 -> music group max
        return SimpleNamespace(logits=logits)


def _fake_tagger(monkeypatch: pytest.MonkeyPatch) -> tuple[AudioTagger, FakeExtractor]:
    tagger = AudioTagger(device="cpu")
    extractor = FakeExtractor()
    monkeypatch.setattr(tagger, "_load_backend", lambda: (extractor, FakeModel(), dict(enumerate(LABELS))))
    return tagger, extractor


def test_tagger_batch_prediction(monkeypatch: pytest.MonkeyPatch) -> None:
    tagger, extractor = _fake_tagger(monkeypatch)
    clips = [voice(dur=1.0), voice(dur=12.0, sr=48_000), np.zeros(int(0.1 * SR)), voice(dur=2.0)]
    rates = 48_000
    result = tagger.predict_batch([clips[0], clips[1][:int(1.0 * rates)]], SR, batch_size=1)
    assert result is not None and len(result) == 2
    out = tagger.predict_batch([clips[0], clips[2], clips[3]], SR, batch_size=16)
    assert out is not None and len(out) == 3
    assert set(out[0]) == {"speech", "singing", "music", "radio_tv", "scream", "crowd"}
    assert out[0]["speech"] == pytest.approx(1 / (1 + math.exp(-2.0)), abs=1e-5)
    assert out[0]["music"] == pytest.approx(1 / (1 + math.exp(-1.0)), abs=1e-5)
    assert out[0]["scream"] < 1e-3
    assert out[1] == {group: 0.0 for group in out[1]}  # too short
    assert extractor.lengths[-1] == [SR, 2 * SR]  # the short clip never reaches the model


def test_tagger_crops_and_resamples(monkeypatch: pytest.MonkeyPatch) -> None:
    tagger, extractor = _fake_tagger(monkeypatch)
    single = tagger.predict(voice(dur=12.0, sr=48_000), 48_000)
    assert single is not None and single["speech"] > 0.8
    assert extractor.lengths[-1] == [10 * SR]
    assert extractor.rates[-1] == SR


def test_tagger_offline_fallback(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    tagger = AudioTagger(device="cpu")
    calls: list[int] = []

    def offline() -> Any:
        calls.append(1)
        raise OSError("no network")

    monkeypatch.setattr(tagger, "_load_backend", offline)
    with caplog.at_level("WARNING", logger="stt.acoustic"):
        assert tagger.load() is False
        assert tagger.predict(voice()) is None
        assert tagger.predict_batch([voice()]) is None
    assert len(calls) == 1
    assert sum("unavailable" in r.message for r in caplog.records) == 1


def test_tagger_strict_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    tagger = AudioTagger(device="cpu", strict=True)

    def missing() -> Any:
        raise ImportError("no transformers")

    monkeypatch.setattr(tagger, "_load_backend", missing)
    with pytest.raises(ImportError):
        tagger.load()


def test_tagger_does_not_import_torch_on_init() -> None:
    tagger = AudioTagger()
    assert tagger.model_id == acoustic.DEFAULT_TAGGER_MODEL
    assert tagger._model is None
