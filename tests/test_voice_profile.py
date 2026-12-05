"""Voice Twin v2 profiler (``stt.voice_profile``): pitch, vocal tract length, eGeMAPS, aggregation and the episode's
vocal stem. CPU only; the neural models are stubbed (SwiftF0, praat and openSMILE run for real: small and fast)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from stt import voice_profile as vp
from stt.voice_profile import PitchStats, VoiceProfile

RATE = vp.PROFILE_RATE


def _harmonic(f0: float, seconds: float = 1.5, rate: int = RATE) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    wave = sum((0.3 / k) * np.sin(2 * np.pi * k * f0 * t) for k in range(1, 6))
    return (wave * np.hanning(t.size) ** 0.1).astype(np.float32)


def _vowel(f0: float, formants: tuple[float, ...], seconds: float = 1.2, rate: int = RATE) -> np.ndarray:
    """A glottal pulse train through resonators at ``formants`` (a source-filter vowel)."""
    from scipy.signal import lfilter

    n = int(seconds * rate)
    source = np.zeros(n)
    source[:: int(rate / f0)] = 1.0
    out = source
    for freq in formants:
        bw = 80.0 + 0.04 * freq
        r = math.exp(-math.pi * bw / rate)
        theta = 2 * math.pi * freq / rate
        out = lfilter([1 - r], [1, -2 * r * math.cos(theta), r * r], out)
    out = out / np.abs(out).max() * 0.5
    return out.astype(np.float32)


# ------------------------------------------------------------------------------------------------ profile type


def test_profile_round_trip_and_bad_values() -> None:
    prof = VoiceProfile(duration_s=2.0, voiced_s=1.5, f0_median_hz=120.0, f0_p10_hz=100.0, f0_p90_hz=150.0,
                        f0_iqr_st=2.0, vtl_cm=17.0, egemaps=[1.0, 2.0], wavlm=[0.6, 0.8], embedding=[1.0, 0.0],
                        arousal=0.4, manner="calm", age=40.0, p_female=0.1)
    data = json.loads(json.dumps(prof.to_dict()))
    assert "extra" not in data
    back = VoiceProfile.from_dict(data)
    assert back == prof and back.has_v2
    odd = VoiceProfile.from_dict({"f0_median_hz": "x", "vtl_cm": float("nan"), "egemaps": [1.0, float("inf")],
                                  "wavlm": [], "is_mixed": 1, "spans": True, "unknown": 5, "age": True})
    assert odd.f0_median_hz is None and odd.vtl_cm is None and odd.egemaps is None and odd.wavlm is None
    assert odd.is_mixed is True and odd.spans == 1 and odd.age is None and not odd.has_v2
    assert VoiceProfile.from_dict(None) == VoiceProfile()


def test_manner_of_threshold() -> None:
    assert vp.manner_of(None) is None
    assert vp.manner_of(vp.ENERGETIC_AROUSAL - 0.01) == "calm"
    assert vp.manner_of(vp.ENERGETIC_AROUSAL) == "energetic"


# ------------------------------------------------------------------------------------------------ pitch


def test_pitch_stats_distribution() -> None:
    frames = np.concatenate([np.full(50, 100.0), np.full(50, 200.0)])
    stats = vp.pitch_stats(frames)
    assert stats is not None
    assert stats.f0_p10_hz == pytest.approx(100.0) and stats.f0_p90_hz == pytest.approx(200.0)
    assert stats.f0_iqr_st == pytest.approx(12.0) and stats.voiced_s == pytest.approx(1.6)
    assert vp.pitch_stats(np.full(vp.MIN_VOICED_FRAMES - 1, 120.0)) is None
    assert vp.pitch_stats(np.asarray([0.0, -1.0, np.nan] * 10)) is None


@dataclass
class _Result:
    pitch_hz: np.ndarray
    confidence: np.ndarray


class _Detector:
    """SwiftF0 stand-in: 120 Hz voiced frames, a 400 Hz unvoiced one every third frame."""

    def detect(self, audio: np.ndarray, rate: int, fmin: float, fmax: float) -> _Result:
        n = 40
        pitch = np.where(np.arange(n) % 3 == 0, 400.0, 120.0)
        conf = np.where(np.arange(n) % 3 == 0, 0.2, 0.9)
        return _Result(pitch, conf)


def test_estimate_pitch_keeps_only_voiced_frames() -> None:
    stats = vp.estimate_pitch(_harmonic(120.0), RATE, detector=_Detector())
    assert stats is not None and stats.f0_median_hz == 120.0 and stats.f0_p90_hz == 120.0
    assert vp.estimate_pitch(np.zeros(RATE, dtype=np.float32), RATE, detector=_Detector()) is None  # silence
    assert vp.estimate_pitch(np.ones(100, dtype=np.float32), RATE, detector=_Detector()) is None  # too short


@pytest.mark.parametrize("f0", [95.0, 150.0, 230.0])
def test_estimate_f0_swift_on_a_voice_like_tone(f0: float) -> None:
    est = vp.estimate_f0_swift(_harmonic(f0, 1.5, 24_000), 24_000)  # resampled to 16 kHz inside
    assert est is not None and abs(12 * math.log2(est / f0)) < 1.0


# ------------------------------------------------------------------------------------------------ tract, eGeMAPS


def test_vtl_from_formants_of_a_synthetic_vowel() -> None:
    length = 17.0  # cm: uniform tube formants (2i - 1) c / 4L, five of them below 5 kHz as in real speech
    formants = tuple((2 * i - 1) * vp.SPEED_OF_SOUND_CM_S / (4 * length) for i in range(1, 6))
    est = vp.estimate_vtl_cm(_vowel(110.0, formants), RATE, f0_hint_hz=110.0)
    assert est is not None and abs(est - length) < 1.0
    short = 14.0
    formants_short = tuple((2 * i - 1) * vp.SPEED_OF_SOUND_CM_S / (4 * short) for i in range(1, 6))
    est_short = vp.estimate_vtl_cm(_vowel(220.0, formants_short), RATE, f0_hint_hz=220.0)
    assert est_short is not None and est_short < est
    assert vp.estimate_vtl_cm(np.zeros(RATE, dtype=np.float32), RATE) is None
    assert vp.estimate_vtl_cm(np.zeros(100, dtype=np.float32), RATE) is None


def test_egemaps_vector_has_the_fixed_key_order() -> None:
    class Frame:
        def __init__(self, row: dict[str, float]) -> None:
            self.iloc = [row]

    class Smile:
        def process_signal(self, audio: np.ndarray, rate: int) -> Frame:
            return Frame({key: float(i) for i, key in enumerate(reversed(vp.EGEMAPS_KEYS))})

    vector = vp.egemaps_vector(_harmonic(120.0), RATE, smile=Smile())
    assert vector == [float(len(vp.EGEMAPS_KEYS) - 1 - i) for i in range(len(vp.EGEMAPS_KEYS))]
    assert vp.egemaps_vector(np.zeros(100, dtype=np.float32), RATE, smile=Smile()) is None
    assert len(vp.EGEMAPS_KEYS) == len(set(vp.EGEMAPS_KEYS)) == 24


def test_egemaps_vector_real_opensmile() -> None:
    vector = vp.egemaps_vector(_vowel(120.0, (600.0, 1200.0, 2500.0, 3500.0)), RATE)
    assert vector is not None and len(vector) == len(vp.EGEMAPS_KEYS) and all(math.isfinite(v) for v in vector)


# ------------------------------------------------------------------------------------------------ profiler


class _Emotion:
    def __init__(self, arousal: float = 0.3) -> None:
        self.arousal = arousal
        self.closed = False

    def predict(self, audio: np.ndarray) -> tuple[float, float, float]:
        return self.arousal, 0.5, 0.6

    def close(self) -> None:
        self.closed = True


class _Age:
    def predict(self, audio: np.ndarray) -> tuple[float, np.ndarray]:
        return 33.33, np.asarray([0.8, 0.15, 0.05])


def _profiler(**kw: Any) -> vp.VoiceProfiler:
    base: dict[str, Any] = dict(
        embedder=lambda a: np.asarray([3.0, 4.0]), wavlm=lambda a: np.asarray([1.0, 1.0, 0.0]),
        emotion=_Emotion(), age_gender=_Age(),
        pitch=lambda a, r: PitchStats(150.0, 140.0, 170.0, 1.2, 0.8),
        vtl=lambda a, r, f0_hint_hz=None: 15.5, egemaps=lambda a, r: [1.0] * 24)
    base.update(kw)
    return vp.VoiceProfiler("cpu", **base)


def test_profiler_fills_every_feature() -> None:
    prof = _profiler().profile(_harmonic(150.0, 2.0), RATE)
    assert prof.duration_s == pytest.approx(2.0) and prof.voiced_s == 0.8
    assert (prof.f0_median_hz, prof.f0_p10_hz, prof.f0_p90_hz, prof.f0_iqr_st) == (150.0, 140.0, 170.0, 1.2)
    assert prof.vtl_cm == 15.5 and prof.egemaps == [1.0] * 24
    assert prof.embedding == pytest.approx([0.6, 0.8]) and prof.wavlm == pytest.approx([2 ** -0.5, 2 ** -0.5, 0.0])
    assert prof.arousal == 0.3 and prof.manner == "calm" and prof.valence == 0.6
    assert prof.age == 33.3 and prof.p_female == 0.8 and prof.p_child == 0.05


def test_profiler_survives_failures_and_disabled_models(caplog: pytest.LogCaptureFixture) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("model broke")

    prof = _profiler(wavlm=False, emotion=False, age_gender=False, embedder=broken, vtl=broken).profile(
        _harmonic(150.0, 2.0), RATE)
    assert prof.f0_median_hz == 150.0 and prof.egemaps == [1.0] * 24
    assert prof.embedding is None and prof.vtl_cm is None and prof.wavlm is None and prof.arousal is None
    assert "embedding not measured" in caplog.text
    short = _profiler().profile(np.zeros(int(0.3 * RATE), dtype=np.float32), RATE)
    assert short.wavlm is None and short.embedding is None  # under MIN_PROFILE_S: pitch only


@pytest.mark.parametrize("message", ["CUDA out of memory. Tried to allocate 2.00 GiB", "CUDA error: out of memory"])
def test_gpu_out_of_memory_is_raised_not_swallowed(message: str, caplog: pytest.LogCaptureFixture) -> None:
    def oom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="out of memory"):
        vp._safe("wavlm", oom)
    with pytest.raises(RuntimeError, match="out of memory"):  # through a whole profile too: the caller moves to CPU
        _profiler(wavlm=oom).profile(_harmonic(150.0, 2.0), RATE)

    class OutOfMemoryError(Exception):  # torch.cuda.OutOfMemoryError is recognized by its name, without torch
        pass

    assert vp.is_cuda_oom(OutOfMemoryError("x")) and not vp.is_cuda_oom(ValueError("out of memory"))

    def broken() -> Any:
        raise RuntimeError("model broke")

    assert vp._safe("vtl", broken) is None and "vtl not measured" in caplog.text


def test_model_that_cannot_load_is_switched_off_once(monkeypatch: pytest.MonkeyPatch,
                                                     caplog: pytest.LogCaptureFixture) -> None:
    attempts: list[str] = []

    class NoWeights:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def load(self) -> None:
            attempts.append("load")
            raise OSError("weights not found")

    monkeypatch.setattr(vp, "WavLMEncoder", NoWeights)
    profiler = _profiler(wavlm=None)
    first = profiler.profile(_harmonic(150.0, 1.0), RATE)
    second = profiler.profile(_harmonic(150.0, 1.0), RATE)
    assert first.wavlm is None and second.wavlm is None and first.embedding is not None  # the rest still measured
    assert attempts == ["load"] and profiler._disabled == {"wavlm"}
    assert caplog.text.count("wavlm model not loaded") == 1
    profiler.close()
    assert profiler._wavlm is None or profiler._wavlm is False


def test_out_of_memory_while_loading_is_raised_and_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    state = {"fail": True}

    class Model:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def load(self) -> None:
            if state["fail"]:
                raise RuntimeError("CUDA out of memory")

        def __call__(self, audio: np.ndarray) -> np.ndarray:
            return np.asarray([1.0, 0.0])

    monkeypatch.setattr(vp, "WavLMEncoder", Model)
    profiler = _profiler(wavlm=None)
    with pytest.raises(RuntimeError, match="out of memory"):
        profiler.profile(_harmonic(150.0, 1.0), RATE)
    assert not profiler._disabled
    state["fail"] = False  # memory freed (or the profiler rebuilt on the CPU): the model loads
    assert profiler.profile(_harmonic(150.0, 1.0), RATE).wavlm == pytest.approx([1.0, 0.0])


def test_neural_models_hear_at_most_max_clip_s() -> None:
    sizes: dict[str, int] = {}

    def embedder(audio: np.ndarray) -> np.ndarray:
        sizes["embedder"] = audio.size
        return np.asarray([1.0, 0.0])

    class Age:
        def predict(self, audio: np.ndarray) -> tuple[float, np.ndarray]:
            sizes["age"] = audio.size
            return 30.0, np.asarray([0.5, 0.4, 0.1])

    def pitch(audio: np.ndarray, rate: int) -> PitchStats:
        sizes["pitch"] = audio.size
        return PitchStats(150.0, 140.0, 170.0, 1.2, 0.8)

    long_clip = np.zeros(int((vp.MAX_CLIP_S + 10.0) * RATE), dtype=np.float32)
    prof = _profiler(embedder=embedder, age_gender=Age(), pitch=pitch).profile(long_clip, RATE)
    limit = int(vp.MAX_CLIP_S * RATE)
    assert sizes == {"embedder": limit, "age": limit, "pitch": long_clip.size}
    assert prof.duration_s == pytest.approx(vp.MAX_CLIP_S + 10.0)


def test_profiler_closes_only_its_own_models(monkeypatch: pytest.MonkeyPatch) -> None:
    given = _Emotion()
    made: list[Any] = []

    class Made:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.closed = False
            made.append(self)

        def __call__(self, audio: np.ndarray) -> np.ndarray:
            return np.asarray([1.0, 0.0])

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(vp, "WavLMEncoder", Made)
    profiler = _profiler(wavlm=None, emotion=given)
    profiler.profile(_harmonic(150.0, 1.0), RATE)
    profiler.close()
    assert made and made[0].closed and not given.closed


def test_wavlm_encoder_averages_the_chosen_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    encoder = vp.WavLMEncoder("cpu", layers=(1, 2))
    pooled = np.zeros((4, 3), dtype=np.float32)
    pooled[1] = [1.0, 0.0, 0.0]
    pooled[2] = [0.0, 1.0, 0.0]
    monkeypatch.setattr(encoder, "pooled_layers", lambda audio, rate=RATE: pooled)
    assert encoder(np.zeros(RATE)) == pytest.approx([2 ** -0.5, 2 ** -0.5, 0.0])
    assert encoder._model is None  # nothing loaded by constructing it


# ------------------------------------------------------------------------------------------------ aggregation


def _span(f0: float, voiced: float = 1.0, arousal: float | None = 0.3, emb: list[float] | None = None,
          **kw: Any) -> VoiceProfile:
    return VoiceProfile(duration_s=voiced + 0.5, voiced_s=voiced, f0_median_hz=f0, f0_p10_hz=f0 * 0.9,
                        f0_p90_hz=f0 * 1.1, arousal=arousal, manner=vp.manner_of(arousal),
                        embedding=emb or [1.0, 0.0], wavlm=[0.0, 1.0], egemaps=[f0, 1.0], **kw)


def test_aggregate_prefers_calm_spans_and_weights_by_voiced_time() -> None:
    agg = vp.aggregate_profiles([_span(100.0, 3.0), _span(130.0, 1.0), _span(300.0, 5.0, arousal=0.9)])
    assert agg is not None and agg.spans == 2  # the shout is left out: calm spans exist
    assert agg.f0_median_hz == 100.0  # weighted median
    assert agg.egemaps == pytest.approx([107.5, 1.0])  # weighted mean
    assert agg.manner == "calm" and not agg.is_mixed
    only_shouts = vp.aggregate_profiles([_span(300.0, 2.0, arousal=0.9), _span(310.0, 2.0, arousal=0.95)])
    assert only_shouts is not None and only_shouts.spans == 2 and only_shouts.manner == "energetic"
    keep_all = vp.aggregate_profiles([_span(100.0), _span(300.0, arousal=0.9)], prefer_calm=False)
    assert keep_all is not None and keep_all.spans == 2


def test_aggregate_takes_the_manner_from_all_spans_not_only_the_calm_ones() -> None:
    # mostly shouting, one calm line: pitch and timbre from the calm line, the manner from everything
    agg = vp.aggregate_profiles([_span(100.0, 1.0, arousal=0.3), _span(300.0, 4.0, arousal=0.9),
                                 _span(310.0, 4.0, arousal=0.95, dominance=0.8, valence=0.2)])
    assert agg is not None and agg.spans == 1 and agg.f0_median_hz == 100.0
    assert agg.arousal == pytest.approx((0.3 + 4 * 0.9 + 4 * 0.95) / 9, abs=1e-4) and agg.manner == "energetic"
    assert agg.dominance == 0.8 and agg.valence == 0.2
    short = vp.aggregate_profiles([_span(100.0, 2.0, arousal=0.3), _span(300.0, 0.2, arousal=0.99)])
    assert short is not None and short.arousal == 0.3  # a span too short to count does not set the manner either


def test_extract_speaker_profiles_keeps_an_energetic_speaker_energetic() -> None:
    from stt import donor_cast

    class Emotion:
        def predict(self, audio: np.ndarray) -> tuple[float, float, float]:
            return (0.3, 0.4, 0.6) if float(audio[0]) < 0.5 else (0.9, 0.8, 0.3)  # marker 1.0 = a shout

    vocals = np.zeros(20 * RATE, dtype=np.float32)
    vocals[4 * RATE:] = 1.0
    subs = [{"speaker": "A", "start": 0, "end": 2000}, {"speaker": "A", "start": 5000, "end": 9000},
            {"speaker": "A", "start": 10000, "end": 14000}, {"speaker": "B", "start": 2500, "end": 4000}]
    profiler = _profiler(emotion=Emotion(), pitch=lambda a, r: PitchStats(150.0, 140.0, 170.0, 1.2, a.size / r))
    out = donor_cast.extract_speaker_profiles(vocals, RATE, ["A", "B"], subs=subs, profiler=profiler)
    loud, quiet = out["A"], out["B"]
    assert loud.spans == 1  # pitch and timbre still come from the one calm line
    assert loud.arousal == pytest.approx(0.78, abs=1e-3) and loud.manner == "energetic"
    assert quiet.arousal == 0.3 and quiet.manner == "calm"


def test_aggregate_ignores_short_spans_unless_nothing_else() -> None:
    agg = vp.aggregate_profiles([_span(100.0, 2.0), _span(250.0, 0.2)])
    assert agg is not None and agg.spans == 1 and agg.f0_median_hz == 100.0
    tiny = vp.aggregate_profiles([_span(120.0, 0.2)])
    assert tiny is not None and tiny.f0_median_hz == 120.0
    assert vp.aggregate_profiles([]) is None
    assert vp.aggregate_profiles([VoiceProfile()]) is None


def test_aggregate_flags_mixed_clusters() -> None:
    by_pitch = vp.aggregate_profiles([_span(100.0), _span(105.0), _span(200.0), _span(210.0)])
    assert by_pitch is not None and by_pitch.is_mixed
    prints = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.1], [0.1, -1.0]]
    by_print = vp.aggregate_profiles([_span(100.0, emb=e) for e in prints])
    assert by_print is not None and by_print.is_mixed
    same = vp.aggregate_profiles([_span(100.0 + i) for i in range(4)])
    assert same is not None and not same.is_mixed
    assert np.linalg.norm(same.embedding) == pytest.approx(1.0)


def test_aggregate_accepts_dicts() -> None:
    agg = vp.aggregate_profiles([_span(100.0).to_dict(), _span(110.0).to_dict()])
    assert agg is not None and agg.spans == 2


# ------------------------------------------------------------------------------------------------ episode vocals


def test_cut_span_and_merge_spans() -> None:
    audio = np.arange(10 * RATE, dtype=np.float32)
    piece = vp.cut_span(audio, RATE, (12.0, 13.0), offset_s=10.0)
    assert piece.size == RATE and piece[0] == 2 * RATE
    assert vp.cut_span(audio, RATE, (30.0, 31.0), offset_s=10.0).size == 0
    assert vp.merge_spans([(5.0, 6.0), (1.0, 2.0), (2.5, 3.0)], pad_s=0.5) == [(0.5, 3.5), (4.5, 6.5)]
    assert vp.merge_spans([(1.0, 2.0), (4.0, 5.0)], gap_s=2.5) == [(1.0, 5.0)]


def _episode(tmp_path: Path, seconds: float = 20.0, start: float = 100.0) -> Path:
    folder = tmp_path / "ep"
    folder.mkdir()
    sf.write(str(folder / "audio.wav"), np.full(int(seconds * RATE), 0.1, dtype=np.float32), RATE, subtype="PCM_16")
    (folder / "source.json").write_text(json.dumps({"start": start}), encoding="utf-8")
    return folder


def test_load_episode_vocals_reuses_the_mix_cache(tmp_path: Path) -> None:
    from stt.mix import write_vocals_16k

    folder = _episode(tmp_path)
    stem = np.full(20 * RATE, 0.25, dtype=np.float32)
    write_vocals_16k(folder / "separation", stem, RATE, start_s=100.0, audio_path=folder / "audio.wav")

    def no_demucs(*args: Any) -> np.ndarray:
        raise AssertionError("the cached stem must be used")

    vocals, rate = vp.load_episode_vocals(folder, [(101.0, 102.0)], separator_factory=no_demucs)
    assert rate == RATE and vocals.size == 20 * RATE and float(vocals[RATE]) == pytest.approx(0.25, abs=1e-3)


def test_load_episode_vocals_separates_only_the_padded_spans(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    calls: list[int] = []

    def fake(audio: np.ndarray, rate: int, device: str) -> np.ndarray:
        calls.append(audio.size)
        return np.full(audio.size, 0.5, dtype=np.float32)

    vocals, rate = vp.load_episode_vocals(folder, [(102.0, 103.0), (103.5, 104.0), (115.0, 116.0)],
                                          separator_factory=fake, pad_s=0.5)
    # media 101.5-104.5 (the two close spans merged) and 114.5-116.5, minus the 100 s offset
    assert calls == [3 * RATE, 2 * RATE]
    assert vocals[int(2.0 * RATE)] == 0.5 and vocals[int(15.0 * RATE)] == 0.5
    assert vocals[int(8.0 * RATE)] == 0.0 and vocals[int(1.0 * RATE)] == 0.0
    empty, _ = vp.load_episode_vocals(folder, [], separator_factory=fake)
    assert not empty.any() and len(calls) == 2


@pytest.mark.parametrize("spans", [[(102.0, 103.0)], None])
def test_load_episode_vocals_releases_the_separator_when_separation_fails(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spans: list[tuple[float, float]] | None) -> None:
    folder = _episode(tmp_path)
    freed: list[bool] = []

    def out_of_memory(audio: np.ndarray, rate: int, device: str) -> np.ndarray:
        vp._SEPARATOR[device] = object()  # the model is loaded, then the separation fails
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(vp, "_demucs_mono", out_of_memory)
    monkeypatch.setattr(vp, "free_gpu_memory", lambda: freed.append(True))
    with pytest.raises(RuntimeError, match="out of memory"):
        vp.load_episode_vocals(folder, spans, device="cpu")
    assert vp._SEPARATOR == {} and freed == [True]
    assert not (folder / "separation").exists()  # nothing cached from a failed separation


def test_release_separator_is_public(monkeypatch: pytest.MonkeyPatch) -> None:
    freed: list[bool] = []
    monkeypatch.setattr(vp, "free_gpu_memory", lambda: freed.append(True))
    monkeypatch.setitem(vp._SEPARATOR, "cpu", object())
    vp.release_separator()
    assert vp._SEPARATOR == {} and freed == [True]


def test_load_episode_vocals_needs_audio(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        vp.load_episode_vocals(tmp_path, [(0.0, 1.0)])


def test_source_offset(tmp_path: Path) -> None:
    assert vp.source_offset_s(tmp_path) == 0.0
    (tmp_path / "source.json").write_text("{broken", encoding="utf-8")
    assert vp.source_offset_s(tmp_path) == 0.0
    (tmp_path / "source.json").write_text(json.dumps({"start": 12.5}), encoding="utf-8")
    assert vp.source_offset_s(tmp_path) == 12.5


def test_profile_spans_uses_media_time(tmp_path: Path) -> None:
    seen: list[float] = []

    def pitch(audio: np.ndarray, rate: int) -> PitchStats:
        seen.append(float(audio[0]))
        return PitchStats(100.0 + float(audio[0]), 90.0, 110.0, 1.0, 1.0)

    audio = np.repeat(np.arange(10, dtype=np.float32), RATE)  # second k holds the value k
    prof = _profiler(pitch=pitch, wavlm=False, emotion=False, age_gender=False, embedder=False).profile_spans(
        audio, [(52.0, 53.5), (55.0, 56.5)], offset_s=50.0)
    assert seen == [2.0, 5.0] and prof is not None and prof.spans == 2
