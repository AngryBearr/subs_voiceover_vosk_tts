"""Studio quality gate of ESpeech donor clips (stt/donor_qc.py): every gate with stub scorers, no models."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from stt import donor_qc
from stt.donor_qc import (
    DonorQCBundle,
    DonorQCConfig,
    DonorQCResult,
    assess_donor_clip,
    assess_espeech_outputs,
    collect_wavs,
    format_table,
    quality_score,
)

RATE = 24_000
GOOD_NISQA = {"mos": 4.7, "noisiness": 4.4, "discontinuity": 4.6, "coloration": 4.3, "loudness": 4.0}
GOOD_ROOM = {"c50_db": 56.0, "snr_db": 60.0, "speech_ratio": 0.9}
GOOD_RESIDUAL = -45.0
TAGS = ("band_limited_radio", "reverb_proxy", "scream_cry", "speech_over_music", "singing_only")


class Stub:
    """A scorer returning a fixed value and counting its calls."""

    def __init__(self, value: Any) -> None:
        self.value = value
        self.calls = 0
        self.closed = False

    def __call__(self, audio: np.ndarray, sample_rate: int) -> Any:
        assert audio.ndim == 1 and audio.dtype == np.float32 and sample_rate > 0
        self.calls += 1
        return self.value(audio) if callable(self.value) else self.value

    def close(self) -> None:
        self.closed = True


def write_wav(path: Path, seconds: float = 6.0, rate: int = RATE, level: float = 0.1, channels: int = 1, *,
              pad_edges: bool = True) -> Path:
    rng = np.random.default_rng(7)
    audio = (rng.standard_normal((int(seconds * rate), channels)) * level).astype(np.float32)
    if pad_edges and len(audio) > int(0.2 * rate):
        pad = int(0.08 * rate)
        audio[:pad] = 0.0
        audio[-pad:] = 0.0
    sf.write(path, audio, rate)
    return path


def profile(**tags: tuple[bool, float]) -> SimpleNamespace:
    """A stand-in for ``AcousticProfile`` with the given (active, score) per tag, inactive otherwise."""
    return SimpleNamespace(tags={name: SimpleNamespace(active=tags.get(name, (False, 0.0))[0],
                                                       score=tags.get(name, (False, 0.0))[1], status="ok")
                                 for name in TAGS})


@pytest.fixture
def dsp(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace the signal measurements (band edge, acoustic tags, defects) with adjustable clean values."""
    state: dict[str, Any] = {"edge": 11_000.0, "profile": profile(), "flags": [], "analyze_kwargs": None}

    def fake_analyze(audio: np.ndarray, sample_rate: int, **kwargs: Any) -> SimpleNamespace:
        state["analyze_kwargs"] = kwargs
        return state["profile"]

    monkeypatch.setattr(donor_qc, "band_edge", lambda audio, rate: state["edge"])
    monkeypatch.setattr(donor_qc, "analyze_clip", fake_analyze)
    monkeypatch.setattr(donor_qc, "check_audio_quality",
                        lambda audio, rate: SimpleNamespace(flags=list(state["flags"])))
    return state


def assess(path: Path, *, nisqa: Any = None, room: Any = None, residual: Any = GOOD_RESIDUAL,
           config: DonorQCConfig = DonorQCConfig()) -> DonorQCResult:
    return assess_donor_clip(path, config=config, nisqa=Stub(GOOD_NISQA if nisqa is None else nisqa),
                             brouhaha=Stub(GOOD_ROOM if room is None else room), separator=Stub(residual))


def codes(result: DonorQCResult) -> list[str]:
    return [reason.split(":", 1)[0] for reason in result.reasons]


def test_defaults_are_the_calibrated_studio_thresholds() -> None:
    config = DonorQCConfig()
    nisqa = (config.min_nisqa_mos, config.min_nisqa_noi, config.min_nisqa_col, config.min_nisqa_dis)
    assert nisqa == (4.0, 3.8, 3.8, 4.0)
    assert (config.min_c50_db, config.max_demucs_residual_db, config.min_band_edge_hz) == (45.0, -24.0, 8500.0)
    assert (config.max_reverb_proxy, config.min_duration_s, config.max_duration_s) == (0.55, 4.0, 12.0)
    assert (config.min_output_nisqa_mean, config.min_output_nisqa_p10, config.min_output_nisqa_min) == (4.0, 3.0, 1.8)
    with pytest.raises(AttributeError):
        config.min_c50_db = 0.0  # type: ignore[misc]


def test_clean_clip_passes_and_reports_all_metrics(tmp_path: Path, dsp: dict[str, Any]) -> None:
    result = assess(write_wav(tmp_path / "a.wav", channels=2))
    assert result.passed and result.reasons == []
    metrics = result.metrics
    assert metrics["analyzed"] and metrics["duration_s"] == 6.0 and metrics["channels"] == 2
    assert metrics["nisqa_mos"] == 4.7 and metrics["nisqa_coloration"] == 4.3 and metrics["nisqa_loudness"] == 4.0
    assert metrics["c50_db"] == 56.0 and metrics["snr_db"] == 60.0 and metrics["speech_ratio"] == 0.9
    assert metrics["demucs_residual_db"] == -45.0 and metrics["band_edge_hz"] == 11_000.0
    assert metrics["audio_quality_flags"] == [] and set(metrics["acoustic"]) == set(TAGS)
    assert dsp["analyze_kwargs"]["separated_vocals"] is True
    assert 0.0 < result.quality_score <= 1.0
    json.dumps(result.to_dict())  # JSON-ready


@pytest.mark.parametrize(("key", "value", "code"), [
    ("mos", 3.9, "nisqa_mos_low"),
    ("noisiness", 3.7, "nisqa_noisiness_low"),
    ("coloration", 3.7, "nisqa_coloration_low"),
    ("discontinuity", 3.9, "nisqa_discontinuity_low"),
])
def test_each_nisqa_dimension_is_a_gate(tmp_path: Path, dsp: dict[str, Any], key: str, value: float, code: str) -> None:
    result = assess(write_wav(tmp_path / "a.wav"), nisqa={**GOOD_NISQA, key: value})
    assert not result.passed and codes(result) == [code]


def test_nisqa_thresholds_are_inclusive(tmp_path: Path, dsp: dict[str, Any]) -> None:
    edge = {"mos": 4.0, "noisiness": 3.8, "coloration": 3.8, "discontinuity": 4.0, "loudness": 3.0}
    assert assess(write_wav(tmp_path / "a.wav"), nisqa=edge).passed


@pytest.mark.parametrize("value", [float("nan"), None])
def test_unmeasured_nisqa_fails_instead_of_being_skipped(tmp_path: Path, dsp: dict[str, Any], value: Any) -> None:
    result = assess(write_wav(tmp_path / "a.wav"), nisqa={**GOOD_NISQA, "mos": value})
    assert not result.passed and result.reasons == ["nisqa_mos_low: not measured"]
    assert result.metrics["nisqa_mos"] is None


def test_reverberant_room_fails_c50(tmp_path: Path, dsp: dict[str, Any]) -> None:
    result = assess(write_wav(tmp_path / "a.wav"), room={**GOOD_ROOM, "c50_db": 30.4})
    assert codes(result) == ["c50_low"] and "30.4 dB < 45 dB" in result.reasons[0]


@pytest.mark.parametrize("value", [None, float("inf"), float("nan")])
def test_c50_without_speech_or_not_finite_fails(tmp_path: Path, dsp: dict[str, Any], value: Any) -> None:
    result = assess(write_wav(tmp_path / "a.wav"), room={"c50_db": value, "snr_db": None, "speech_ratio": 0.0})
    assert result.reasons == ["c50_low: not measured"]


def test_demucs_residual_gate(tmp_path: Path, dsp: dict[str, Any]) -> None:
    wav = write_wav(tmp_path / "a.wav")
    noisy = assess(wav, residual=-21.9)
    assert codes(noisy) == ["demucs_residual_high"] and "-21.9 dB > -24.0 dB" in noisy.reasons[0]
    assert assess(wav, residual=-24.0).passed
    assert assess(wav, residual=float("nan")).reasons == ["demucs_residual_high: not measured"]


def test_abrupt_edge_cut_gate(tmp_path: Path, dsp: dict[str, Any]) -> None:
    abrupt = write_wav(tmp_path / "cut.wav", pad_edges=False)
    res = assess(abrupt)
    assert not res.passed
    assert "leading_edge_abrupt" in codes(res) and "trailing_edge_abrupt" in codes(res)
    assert res.metrics["trailing_edge_db"] > -22.0


def test_narrow_band_fails(tmp_path: Path, dsp: dict[str, Any]) -> None:
    dsp["edge"] = 7453.0
    result = assess(write_wav(tmp_path / "a.wav"))
    assert codes(result) == ["band_edge_low"] and "7453 Hz < 8500 Hz" in result.reasons[0]
    dsp["edge"] = float("nan")
    assert assess(tmp_path / "a.wav").reasons == ["band_edge_low: not measured"]


def test_narrow_band_fails_with_the_real_band_edge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A 16 kHz file cannot hold anything above 8 kHz: the real ``stt.widen.band_edge`` rejects it."""
    monkeypatch.setattr(donor_qc, "analyze_clip", lambda audio, rate, **kwargs: profile())
    monkeypatch.setattr(donor_qc, "check_audio_quality", lambda audio, rate: SimpleNamespace(flags=[]))
    result = assess(write_wav(tmp_path / "narrow.wav", rate=16_000))
    assert codes(result) == ["band_edge_low"]
    assert assess(write_wav(tmp_path / "wide.wav", rate=48_000)).passed


def test_reverb_proxy_gate(tmp_path: Path, dsp: dict[str, Any]) -> None:
    wav = write_wav(tmp_path / "a.wav")
    dsp["profile"] = profile(reverb_proxy=(True, 0.89))
    assert codes(assess(wav)) == ["reverb_proxy_high"]
    dsp["profile"] = profile(reverb_proxy=(False, 0.55))  # the limit itself is already too wet
    assert codes(assess(wav)) == ["reverb_proxy_high"]
    dsp["profile"] = profile(reverb_proxy=(False, 0.54))
    assert assess(wav).passed


@pytest.mark.parametrize("tag", ["band_limited_radio", "scream_cry", "speech_over_music"])
def test_active_acoustic_tag_fails(tmp_path: Path, dsp: dict[str, Any], tag: str) -> None:
    dsp["profile"] = profile(**{tag: (True, 0.8)})
    result = assess(write_wav(tmp_path / "a.wav"))
    assert codes(result) == [tag] and result.metrics["acoustic"][tag]["active"] is True


def test_singing_only_tag_is_not_a_gate(tmp_path: Path, dsp: dict[str, Any]) -> None:
    dsp["profile"] = profile(singing_only=(True, 0.9))
    assert assess(write_wav(tmp_path / "a.wav")).passed


def test_missing_acoustic_tag_fails(tmp_path: Path, dsp: dict[str, Any]) -> None:
    dsp["profile"] = SimpleNamespace(tags={})
    assert codes(assess(write_wav(tmp_path / "a.wav"))) == ["reverb_proxy_high", *donor_qc.ACOUSTIC_GATE_TAGS]


def test_tagger_scores_reach_the_acoustic_analysis(tmp_path: Path, dsp: dict[str, Any]) -> None:
    tagger = SimpleNamespace(predict=lambda audio, rate: {"speech": 0.9, "music": 0.6})
    result = assess_donor_clip(write_wav(tmp_path / "a.wav"), nisqa=Stub(GOOD_NISQA), brouhaha=Stub(GOOD_ROOM),
                               separator=Stub(GOOD_RESIDUAL), tagger=tagger)
    assert result.passed and dsp["analyze_kwargs"]["tagger_scores"] == {"speech": 0.9, "music": 0.6}


def test_every_audio_quality_flag_fails(tmp_path: Path, dsp: dict[str, Any]) -> None:
    dsp["flags"] = ["tail_noise", "dc_offset"]  # one retry flag and one informational flag: both count
    result = assess(write_wav(tmp_path / "a.wav"))
    assert result.reasons == ["audio_quality: tail_noise", "audio_quality: dc_offset"]
    assert result.metrics["audio_quality_flags"] == ["tail_noise", "dc_offset"]


def test_real_audio_quality_check_rejects_clipping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(donor_qc, "analyze_clip", lambda audio, rate, **kwargs: profile())
    monkeypatch.setattr(donor_qc, "band_edge", lambda audio, rate: 11_000.0)
    path = tmp_path / "clipped.wav"
    rng = np.random.default_rng(3)
    sf.write(path, np.clip(rng.standard_normal(6 * RATE) * 2.0, -1.0, 1.0).astype(np.float32), RATE, subtype="FLOAT")
    assert "audio_quality: clipping" in assess(path).reasons


def test_all_failed_gates_are_listed_together(tmp_path: Path, dsp: dict[str, Any]) -> None:
    dsp.update(edge=6000.0, profile=profile(reverb_proxy=(True, 1.0), scream_cry=(True, 0.7)), flags=["clicks_pops"])
    result = assess(write_wav(tmp_path / "a.wav"), nisqa={**GOOD_NISQA, "mos": 2.0}, room={**GOOD_ROOM, "c50_db": 20.0},
                    residual=-10.0)
    assert codes(result) == ["nisqa_mos_low", "c50_low", "demucs_residual_high", "band_edge_low",
                             "reverb_proxy_high", "scream_cry", "audio_quality"]


@pytest.mark.parametrize(("seconds", "code"), [(3.9, "too_short"), (12.1, "too_long")])
def test_duration_out_of_range_is_terminal(tmp_path: Path, dsp: dict[str, Any], seconds: float, code: str) -> None:
    scorers = [Stub(GOOD_NISQA), Stub(GOOD_ROOM), Stub(GOOD_RESIDUAL)]
    result = assess_donor_clip(write_wav(tmp_path / "a.wav", seconds=seconds), nisqa=scorers[0], brouhaha=scorers[1],
                               separator=scorers[2])
    assert codes(result) == [code] and not result.passed and result.quality_score == 0.0
    assert result.metrics["analyzed"] is False and [s.calls for s in scorers] == [0, 0, 0]


@pytest.mark.parametrize("seconds", [4.0, 12.0])
def test_duration_limits_are_inclusive(tmp_path: Path, dsp: dict[str, Any], seconds: float) -> None:
    assert assess(write_wav(tmp_path / "a.wav", seconds=seconds)).passed


def test_missing_unreadable_silent_and_broken_files(tmp_path: Path, dsp: dict[str, Any]) -> None:
    assert codes(assess(tmp_path / "nope.wav")) == ["missing_file"]
    garbage = tmp_path / "garbage.wav"
    garbage.write_bytes(b"not audio at all")
    assert codes(assess(garbage)) == ["unreadable_audio"]
    assert codes(assess(write_wav(tmp_path / "silent.wav", level=0.0))) == ["silent_audio"]
    empty = tmp_path / "empty.wav"
    sf.write(empty, np.zeros(0, dtype=np.float32), RATE)
    assert codes(assess(empty)) == ["non_finite_samples"]
    broken = tmp_path / "nan.wav"
    audio = np.full(6 * RATE, 0.1, dtype=np.float32)
    audio[100] = np.nan
    sf.write(broken, audio, RATE, subtype="FLOAT")
    assert codes(assess(broken)) == ["non_finite_samples"]


def test_missing_scorers_are_built_once_and_closed(tmp_path: Path, dsp: dict[str, Any],
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    built = {"nisqa": Stub(GOOD_NISQA), "room": Stub(GOOD_ROOM), "residual": Stub(GOOD_RESIDUAL)}
    monkeypatch.setattr(donor_qc, "NisqaScorer", lambda: built["nisqa"])
    monkeypatch.setattr(donor_qc, "BrouhahaScorer", lambda: built["room"])
    monkeypatch.setattr(donor_qc, "DemucsResidualScorer", lambda: built["residual"])
    assert assess_donor_clip(write_wav(tmp_path / "a.wav")).passed
    assert all(stub.calls == 1 and stub.closed for stub in built.values())


def test_unavailable_scorer_raises_instead_of_skipping(tmp_path: Path, dsp: dict[str, Any],
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable() -> Any:
        raise RuntimeError("no Brouhaha weights")

    monkeypatch.setattr(donor_qc, "BrouhahaScorer", unavailable)
    nisqa = Stub(GOOD_NISQA)
    with pytest.raises(RuntimeError, match="no Brouhaha weights"):
        assess_donor_clip(write_wav(tmp_path / "a.wav"), nisqa=nisqa, separator=Stub(GOOD_RESIDUAL))
    assert not nisqa.closed  # an injected scorer belongs to the caller


def test_demucs_scorer_feeds_stereo_at_the_separator_rate() -> None:
    seen: dict[str, Any] = {}

    class FakeSeparator:
        rate = 44_100
        device = "cpu"

        def __call__(self, stereo: np.ndarray) -> tuple[np.ndarray, float]:
            seen["shape"] = stereo.shape
            return stereo, -41.3

    scorer = donor_qc.DemucsResidualScorer(separator=FakeSeparator())
    assert scorer(np.zeros(RATE, dtype=np.float32), RATE) == -41.3
    assert seen["shape"] == (2, 44_100)
    scorer.close()
    with pytest.raises(RuntimeError):
        scorer(np.zeros(RATE, dtype=np.float32), RATE)


def test_quality_score_ranks_the_cleanest_dry_voice_first(tmp_path: Path, dsp: dict[str, Any]) -> None:
    wav = write_wav(tmp_path / "a.wav")
    studio = assess(wav, nisqa={**GOOD_NISQA, "mos": 4.9}, room={**GOOD_ROOM, "c50_db": 59.0}, residual=-48.0)
    good = assess(wav)
    roomy = assess(wav, room={**GOOD_ROOM, "c50_db": 46.0})
    noisy = assess(wav, residual=-36.0)
    coloured = assess(wav, nisqa={**GOOD_NISQA, "coloration": 3.8})
    assert all(r.passed for r in (studio, good, roomy, noisy, coloured))
    assert studio.quality_score > good.quality_score > max(roomy.quality_score, noisy.quality_score,
                                                           coloured.quality_score)
    failed = assess(wav, nisqa={**GOOD_NISQA, "mos": 2.3, "coloration": 2.0}, room={**GOOD_ROOM, "c50_db": 30.0})
    assert failed.quality_score < min(roomy.quality_score, noisy.quality_score, coloured.quality_score)


def test_quality_score_bounds() -> None:
    best = {"nisqa_mos": 5.0, "nisqa_coloration": 5.0, "nisqa_noisiness": 5.0, "c50_db": 60.0,
            "demucs_residual_db": -60.0}
    assert quality_score(best) == 1.0
    assert quality_score({}) == 0.0
    assert quality_score({key: None for key in best}) == 0.0
    assert quality_score({**best, "c50_db": 0.0, "demucs_residual_db": 0.0}) == pytest.approx(0.6)


def test_output_gate_passes(tmp_path: Path) -> None:
    paths = [write_wav(tmp_path / f"{i}.wav", seconds=1.0) for i in range(3)]
    values = iter([4.5, 4.1, 3.4])
    result = assess_espeech_outputs(paths, nisqa=Stub(lambda audio: {"mos": next(values)}))
    assert result.passed and result.reasons == []
    assert result.mean_mos == 4.0 and result.min_mos == 3.4 and [c["mos"] for c in result.clips] == [4.5, 4.1, 3.4]


def test_output_gate_mean_too_low(tmp_path: Path) -> None:
    paths = [write_wav(tmp_path / f"{i}.wav", seconds=1.0) for i in range(2)]
    values = iter([4.2, 3.6])
    result = assess_espeech_outputs(paths, nisqa=Stub(lambda audio: {"mos": next(values)}))
    assert not result.passed and [r.split(":")[0] for r in result.reasons] == ["output_nisqa_mean_low"]


def test_output_gate_worst_clip_too_low(tmp_path: Path) -> None:
    paths = [write_wav(tmp_path / f"{i}.wav", seconds=1.0) for i in range(3)]
    values = iter([4.9, 4.9, 2.9])
    result = assess_espeech_outputs(paths, nisqa=Stub(lambda audio: {"mos": next(values)}))
    assert result.mean_mos == pytest.approx(4.233)
    assert [r.split(":")[0] for r in result.reasons] == ["output_nisqa_min_low"] and "2.wav" in result.reasons[0]


def test_output_gate_20_takes_uses_p10_and_catastrophic_min(tmp_path: Path) -> None:
    paths = [write_wav(tmp_path / f"t{i:02d}.wav", seconds=1.0) for i in range(20)]
    # 19 clean takes + 1 short-exclamation dip to 2.2: mean=4.67, p10=4.70 >= 3.0, min=2.2 >= 1.8 -> PASS
    vals_ok = iter([4.8] * 19 + [2.2])
    ok = assess_espeech_outputs(paths, nisqa=Stub(lambda audio: {"mos": next(vals_ok)}))
    assert ok.passed and ok.p10_mos is not None and ok.p10_mos >= 4.0 and ok.min_mos == 2.2
    # Repeated dips (3 of 20 below 3.0): p10 < 3.0 -> FAIL even with mean >= 4.0
    vals_p10 = iter([4.8] * 17 + [2.5, 2.5, 2.5])
    bad_p10 = assess_espeech_outputs(paths, nisqa=Stub(lambda audio: {"mos": next(vals_p10)}))
    assert not bad_p10.passed and [r.split(":")[0] for r in bad_p10.reasons] == ["output_nisqa_p10_low"]
    # Single catastrophic glitch (< 1.8) -> FAIL even with clean p10 and mean
    vals_cat = iter([4.8] * 19 + [1.5])
    bad_min = assess_espeech_outputs(paths, nisqa=Stub(lambda audio: {"mos": next(vals_cat)}))
    assert not bad_min.passed and [r.split(":")[0] for r in bad_min.reasons] == ["output_nisqa_min_low"]


def test_output_gate_empty_list_and_unreadable_clip(tmp_path: Path) -> None:
    nisqa = Stub({"mos": 4.8})
    empty = assess_espeech_outputs([], nisqa=nisqa)
    assert not empty.passed and empty.reasons == ["no_output_clips: nothing to score"] and nisqa.calls == 0
    result = assess_espeech_outputs([write_wav(tmp_path / "ok.wav", seconds=1.0), tmp_path / "gone.wav"], nisqa=nisqa)
    assert not result.passed and result.reasons == ["output_unscored: gone.wav"] and result.mean_mos == 4.8
    assert not nisqa.closed


@pytest.mark.parametrize("error", [RuntimeError("Input signal is too short."), ValueError("Maximum number of mel"
                                                                                      " spectrogram windows exceeded")])
def test_output_gate_fails_only_the_take_nisqa_refuses(tmp_path: Path, error: Exception,
                                                       caplog: pytest.LogCaptureFixture) -> None:
    paths = [write_wav(tmp_path / "ok.wav", seconds=1.0), write_wav(tmp_path / "short.wav", seconds=0.05),
             write_wav(tmp_path / "ok2.wav", seconds=1.0)]

    def score(audio: np.ndarray) -> dict[str, float]:
        if audio.size < RATE // 2:
            raise error
        return {"mos": 4.6}

    result = assess_espeech_outputs(paths, nisqa=Stub(score))
    assert not result.passed and result.reasons == ["output_unscored: short.wav"]
    assert [c["mos"] for c in result.clips] == [4.6, None, 4.6] and result.mean_mos == 4.6
    assert "cannot score" in caplog.text


def test_output_gate_does_not_hide_a_closed_or_broken_scorer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_wav(tmp_path / "a.wav", seconds=1.0)

    def closed(audio: np.ndarray) -> Any:
        raise donor_qc.ScorerClosedError("donor_qc: scorer is closed")

    with pytest.raises(RuntimeError, match="scorer is closed"):
        assess_espeech_outputs([path], nisqa=Stub(closed))

    def unavailable() -> Any:
        raise RuntimeError("no NISQA weights")

    monkeypatch.setattr(donor_qc, "NisqaScorer", unavailable)
    with pytest.raises(RuntimeError, match="no NISQA weights"):
        assess_espeech_outputs([path])


def test_output_gate_builds_and_closes_its_own_scorer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    built = Stub({"mos": 4.6})
    monkeypatch.setattr(donor_qc, "NisqaScorer", lambda: built)
    assert assess_espeech_outputs([write_wav(tmp_path / "a.wav", seconds=1.0)]).passed and built.closed


def make_bundle(residual: Any = GOOD_RESIDUAL) -> DonorQCBundle:
    return DonorQCBundle(nisqa=Stub(GOOD_NISQA), brouhaha=Stub(GOOD_ROOM), separator=Stub(residual))


def test_bundle_reuses_its_scorers_for_a_batch(tmp_path: Path, dsp: dict[str, Any]) -> None:
    paths = [write_wav(tmp_path / f"{i}.wav") for i in range(3)] + [tmp_path / "missing.wav"]
    with make_bundle() as bundle:
        results = bundle.assess_many(paths)
        assert bundle.assess_outputs(paths[:2]).passed
    assert [r.passed for r in results] == [True, True, True, False]
    scorers: list[Any] = [bundle.nisqa, bundle.brouhaha, bundle.separator]
    assert [s.calls for s in scorers] == [5, 3, 3] and all(s.closed for s in scorers)


def test_bundle_close_gpu_keeps_nisqa_for_the_outputs(tmp_path: Path, dsp: dict[str, Any]) -> None:
    bundle = make_bundle()
    nisqa, room, residual = bundle.nisqa, bundle.brouhaha, bundle.separator
    assert bundle.assess(write_wav(tmp_path / "in.wav")).passed
    bundle.close_gpu()
    assert room.closed and residual.closed and not nisqa.closed  # type: ignore[attr-defined]
    assert bundle.assess_outputs([write_wav(tmp_path / "out.wav", seconds=1.0)]).passed
    bundle.close()
    assert nisqa.closed  # type: ignore[attr-defined]


def test_bundle_closes_built_scorers_when_a_later_one_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    built = {"nisqa": Stub(GOOD_NISQA), "room": Stub(GOOD_ROOM)}

    def no_demucs(device: Any = None) -> Any:
        raise RuntimeError("no Demucs weights")

    monkeypatch.setattr(donor_qc, "NisqaScorer", lambda: built["nisqa"])
    monkeypatch.setattr(donor_qc, "BrouhahaScorer", lambda device=None: built["room"])
    monkeypatch.setattr(donor_qc, "DemucsResidualScorer", no_demucs)
    with pytest.raises(RuntimeError, match="no Demucs weights"):
        DonorQCBundle()
    assert built["nisqa"].closed and built["room"].closed
    given = Stub(GOOD_NISQA)  # an injected scorer belongs to the caller: left open
    with pytest.raises(RuntimeError, match="no Demucs weights"):
        DonorQCBundle(nisqa=given, brouhaha=Stub(GOOD_ROOM))
    assert not given.closed


def test_closed_scorers_raise_instead_of_scoring() -> None:
    audio = np.zeros(RATE, dtype=np.float32)
    nisqa = donor_qc.NisqaScorer.__new__(donor_qc.NisqaScorer)  # no model: only the closed state is checked
    nisqa._metric, nisqa.sample_rate = object(), RATE
    nisqa.close()
    with pytest.raises(RuntimeError, match="scorer is closed"):
        nisqa(audio, RATE)
    room = donor_qc.BrouhahaScorer.__new__(donor_qc.BrouhahaScorer)
    room._inference, room.device = object(), "cpu"
    room.close()
    with pytest.raises(RuntimeError, match="scorer is closed"):
        room(audio, RATE)


def test_collect_wavs_expands_folders(tmp_path: Path) -> None:
    for name in ("b.wav", "a.WAV", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "c.wav").write_bytes(b"")
    single = tmp_path / "nested" / "c.wav"
    assert collect_wavs([tmp_path, single, single]) == [tmp_path / "a.WAV", tmp_path / "b.wav", single]


def test_cli_writes_json_and_table(tmp_path: Path, dsp: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "клипы"
    folder.mkdir()
    write_wav(folder / "good.wav")
    write_wav(folder / "short.wav", seconds=1.0)
    report_path = tmp_path / "out" / "report.json"
    assert donor_qc.main([str(folder), "--json", str(report_path)], bundle=make_bundle()) == 0
    out = capsys.readouterr().out
    assert "good" in out and "PASS" in out and "FAIL" in out and "too_short" in out and "1 of 2 clips passed" in out
    raw = report_path.read_text(encoding="utf-8")
    assert "клипы" in raw  # ensure_ascii=False
    report = json.loads(raw)
    assert report["passed"] == 1 and report["total"] == 2 and report["config"]["min_c50_db"] == 45.0
    by_name = {Path(r["path"]).name: r for r in report["results"]}
    assert by_name["good.wav"]["passed"] is True and by_name["good.wav"]["quality_score"] > 0
    assert by_name["short.wav"]["reasons"][0].startswith("too_short")


def test_cli_exit_codes(tmp_path: Path, dsp: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    wav = write_wav(tmp_path / "a.wav")
    assert donor_qc.main([str(wav)], bundle=make_bundle(residual=-10.0)) == 1  # every clip failed
    empty = tmp_path / "empty"
    empty.mkdir()
    assert donor_qc.main([str(empty)], bundle=make_bundle()) == 2  # nothing to check
    capsys.readouterr()


def test_table_sorts_by_quality_score() -> None:
    rows = [DonorQCResult("b.wav", True, [], {"nisqa_mos": 4.1}, 0.5),
            DonorQCResult("a.wav", False, ["c50_low: 30 dB < 45 dB"], {}, 0.9)]
    lines = format_table(rows).splitlines()
    assert lines[1].startswith("a") and "c50_low" in lines[1] and lines[2].startswith("b")
