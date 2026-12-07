"""Wave 0A research script: donor selection, jobs, resume, metrics math, listening pack and report (no GPU)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest
import soundfile as sf

from research import exp_m8_w0a_espeech as w0a

RATE = 24_000
VOWELS = "аеёиоуыэюя"


# --------------------------------------------------------------------------------------------------------------
# fixtures


def _tone(seconds: float = 1.0, amp: float = 0.3, freq: float = 220.0, rate: int = RATE) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _clip(folder: Path, name: str, text: str = "Тестовая фраза.", wav: bool = True, txt: bool = True) -> str:
    if wav:
        sf.write(str(folder / f"{name}.wav"), _tone(), RATE)
    if txt:
        (folder / f"{name}.txt").write_text(text, encoding="utf-8")
    return f"{name}.wav"


def _donor(folder: Path, donor_id: str, gender: str, calm: Any, ener: Any, **files: bool) -> dict[str, Any]:
    calm_wav = _clip(folder, donor_id)
    ener_wav = _clip(folder, f"{donor_id}.energetic", wav=files.get("ener_wav", True), txt=files.get("ener_txt", True))
    return {"id": donor_id, "gender": gender, "manner_clips": {
        "calm": {"wav": calm_wav, "arousal": 0.4, "clip_arousal": calm},
        "energetic": {"wav": ener_wav, "arousal": 0.5, "clip_arousal": ener}}}


@pytest.fixture
def donors_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "donors"
    folder.mkdir()
    donors = [
        _donor(folder, "m_a", "male", 0.40, 0.60),  # gap 0.20
        _donor(folder, "m_b", "male", 0.40, 0.70),  # gap 0.30
        _donor(folder, "m_c", "male", 0.50, 0.60),  # gap 0.10
        _donor(folder, "m_tie", "male", 0.50, 0.60),  # same gap as m_c: the id breaks the tie
        _donor(folder, "m_missing_wav", "male", 0.1, 0.9, ener_wav=False),
        _donor(folder, "m_missing_txt", "male", 0.1, 0.9, ener_txt=False),
        _donor(folder, "m_nan", "male", float("nan"), 0.9),
        _donor(folder, "m_reversed", "male", 0.8, 0.5),
        _donor(folder, "f_a", "female", 0.30, 0.70),  # gap 0.40
        _donor(folder, "f_b", "female", 0.50, 0.55),  # gap 0.05
        {"id": "only_calm", "gender": "female", "manner_clips": {"calm": {"wav": _clip(folder, "only_calm"),
                                                                          "clip_arousal": 0.2}}},
    ]
    manifest = {"schema": "espeech-donors-v2", "donors": donors}
    # NaN is not valid JSON: write it the way Python's json writes it (NaN literal), as a real manifest could
    (folder / w0a.MANIFEST_NAME).write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return folder


# --------------------------------------------------------------------------------------------------------------
# donors


def test_eligible_pairs_filter_missing_files_invalid_and_reversed(donors_dir: Path) -> None:
    manifest = json.loads((donors_dir / w0a.MANIFEST_NAME).read_text(encoding="utf-8"))
    ids = {p.id for p in w0a.eligible_pairs(manifest, donors_dir)}
    assert ids == {"m_a", "m_b", "m_c", "m_tie", "f_a", "f_b"}


def test_select_balanced_by_gender_ranked_by_gap_with_id_tiebreak(donors_dir: Path) -> None:
    pairs = w0a.select_donor_pairs(donors_dir, 4)
    assert [p.id for p in pairs] == ["m_b", "m_a", "f_a", "f_b"]
    three_males = w0a.select_donor_pairs(donors_dir, 6)  # only 2 females: the male side takes the spare places
    assert [p.id for p in three_males] == ["m_b", "m_a", "m_c", "m_tie", "f_a", "f_b"]
    assert [p.gender for p in three_males].count("female") == 2
    assert w0a.select_donor_pairs(donors_dir, 4) == pairs  # deterministic


def test_selected_pair_carries_paths_transcripts_and_arousal(donors_dir: Path) -> None:
    pair = w0a.select_donor_pairs(donors_dir, 2)[0]
    assert Path(pair.calm.wav).is_absolute() and Path(pair.energetic.wav).name == "m_b.energetic.wav"
    assert pair.energetic.text == "Тестовая фраза."
    assert pair.calm.clip_arousal == pytest.approx(0.4) and pair.energetic.synth_arousal == pytest.approx(0.5)
    assert pair.clip_delta == pytest.approx(0.3)
    record = w0a.donor_record(pair)
    assert record["calm"]["clip_arousal"] == pytest.approx(0.4) and record["energetic"]["synth_arousal"] == 0.5


def test_real_manifest_gives_three_plus_three() -> None:
    folder = w0a.REPO_ROOT / "models" / "espeech_donors"
    if not (folder / w0a.MANIFEST_NAME).is_file():
        pytest.skip("donor library not installed")
    pairs = w0a.select_donor_pairs(folder, 6)
    assert [p.gender for p in pairs] == ["male"] * 3 + ["female"] * 3
    assert all(p.clip_delta > 0 for p in pairs)


# --------------------------------------------------------------------------------------------------------------
# test lines


def test_stress_marks_precede_vowels_and_listen_words_are_marked_once() -> None:
    from voiceover.stress_listen import _plain_with_stress, fold, words_in

    assert {line.id for line in w0a.TEST_LINES} == {"short_intense", "medium_dramatic", "homograph_question",
                                                   "neutral_control"}
    for line in w0a.TEST_LINES:
        assert re.search(r"\+(?![" + VOWELS + r"])", line.text.lower()) is None, line.text  # '+' before a vowel
        assert sorted(words_in(line.text, set(line.listen))) == sorted(line.listen), line.id
        for token in re.findall(r"[А-Яа-яЁё+]+", line.text):
            if fold(token) in line.listen:
                assert token.count("+") == 1, token
                assert sum(ch in VOWELS for ch in fold(token)) >= 2  # TeraAnaly skips one-vowel words
        plain, stressed = _plain_with_stress(line.text)
        assert "+" not in plain and len(stressed) == line.text.count("+")
    homograph = next(line for line in w0a.TEST_LINES if line.id == "homograph_question")
    assert "зам+ок" in homograph.text and "в+оду" in homograph.text  # the lock, not the castle


def test_duration_matches_production_formula() -> None:
    from voiceover.text import syllables

    for line in w0a.TEST_LINES:
        expected = max(0.6, syllables(line.text) / 5.0 + 0.25)
        assert w0a.line_duration(line.text, 5.0) == pytest.approx(round(expected, 3))
    assert w0a.line_duration("Да.", 5.0) == pytest.approx(0.6)  # production floor
    assert w0a.line_duration(w0a.TEST_LINES[0].text, 4.0) > w0a.line_duration(w0a.TEST_LINES[0].text, 5.0)


def test_config_loaders_read_production_values() -> None:
    trim = w0a.load_trim()
    assert {"edge_enabled", "edge_dbfs", "pauses_enabled", "threshold_sec"} <= set(trim)
    assert w0a.load_target_rate() > 0
    assert w0a.load_target_rate(Path("/nonexistent.json")) == 5.0


# --------------------------------------------------------------------------------------------------------------
# jobs


def test_build_jobs_counts_settings_and_items(donors_dir: Path, tmp_path: Path) -> None:
    pairs = w0a.select_donor_pairs(donors_dir, 4)
    trim = {"edge_enabled": True}
    fixed = w0a.build_job("fixed_seed", pairs, tmp_path / "out", trim=trim, device="cpu")
    prod = w0a.build_job("prod_retry", pairs, tmp_path / "out", trim=trim, device="cpu")
    assert len(fixed["items"]) == 4 * 2 * 4 * 2 and len(prod["items"]) == 4 * 2 * 4
    assert (fixed["attempts"], fixed["rescue"], fixed["audio_check"]) == (1, False, "report")
    assert (prod["attempts"], prod["rescue"], prod["retry_lost_words"], prod["audio_check"]) == (3, True, True, "retry")
    for job in (fixed, prod):
        assert (job["prefix"], job["slack_s"], job["nfe"], job["trim"], job["device"]) == ("— ", 0.3, 32, trim, "cpu")
    assert {i["take_seed"] for i in fixed["items"]} == {1001, 1002}
    assert {i["take_seed"] for i in prod["items"]} == {1001}
    assert all("listen" in i for i in prod["items"]) and not any("listen" in i for i in fixed["items"])
    item = next(i for i in fixed["items"] if i["meta"]["manner"] == "energetic")
    assert item["ref_wav"].endswith(".energetic.wav") and item["ref_text"] == "Тестовая фраза."
    assert Path(item["out_wav"]).parent == (tmp_path / "out" / "fixed_seed" / "raw").resolve()
    assert len({i["key"] for i in fixed["items"]}) == len(fixed["items"])
    with pytest.raises(ValueError):
        w0a.build_job("nope", pairs, tmp_path, trim=trim)


def test_worker_job_drops_meta_and_resume_skips_finished(donors_dir: Path, tmp_path: Path) -> None:
    pairs = w0a.select_donor_pairs(donors_dir, 2)
    job = w0a.build_job("prod_retry", pairs, tmp_path, trim={})
    assert not any("meta" in i for i in w0a.worker_job(job, job["items"])["items"])
    done = job["items"][0]
    Path(done["out_wav"]).parent.mkdir(parents=True)
    sf.write(done["out_wav"], _tone(), RATE)
    assert len(w0a.pending_items(job)) == len(job["items"])  # WAV without take: not finished
    w0a.take_json(Path(done["out_wav"])).write_text("{}", encoding="utf-8")
    assert done not in w0a.pending_items(job) and len(w0a.pending_items(job)) == len(job["items"]) - 1
    assert len(w0a.pending_items(job, force=True)) == len(job["items"])

    calls: list[dict[str, Any]] = []

    def runner(job_path: Path, results: Path, log: Path) -> None:
        calls.append(json.loads(job_path.read_text(encoding="utf-8")))

    assert w0a.synthesize_mode(job, tmp_path, "prod_retry", runner=runner) == len(job["items"]) - 1
    assert len(calls[0]["items"]) == len(job["items"]) - 1 and calls[0]["attempts"] == 3
    for item in job["items"]:  # everything finished: no worker run
        Path(item["out_wav"]).parent.mkdir(parents=True, exist_ok=True)
        sf.write(item["out_wav"], _tone(), RATE)
        w0a.take_json(Path(item["out_wav"])).write_text("{}", encoding="utf-8")
    assert w0a.synthesize_mode(job, tmp_path, "prod_retry", runner=runner) == 0 and len(calls) == 1
    assert w0a.synthesize_mode(job, tmp_path, "prod_retry", runner=runner, force=True) == len(job["items"])
    assert not w0a.take_json(Path(done["out_wav"])).exists()  # force clears the old take before the run


def test_worker_result_errors() -> None:
    assert w0a.worker_result({"key": "k", "out_wav": "/nonexistent/x.wav"})["error"] == "not synthesised"


# --------------------------------------------------------------------------------------------------------------
# metrics math


def _rec(donor: str, line: str, manner: str, arousal: float, seed: int = 1001, **extra: Any) -> dict[str, Any]:
    return {"donor": donor, "line": line, "manner": manner, "seed": seed, "arousal": arousal, **extra}


REFS = {"d1": {"calm": {"arousal": 0.4}, "energetic": {"arousal": 0.6}},
        "d2": {"calm": {"arousal": 0.5}, "energetic": {"arousal": 0.5}}}  # zero gap: no ratio


def test_transfer_ratio_direction_and_seed_mean() -> None:
    records = [_rec("d1", "a", "calm", 0.40, 1001), _rec("d1", "a", "calm", 0.50, 1002),
               _rec("d1", "a", "energetic", 0.55, 1001), _rec("d1", "a", "energetic", 0.55, 1002),
               _rec("d1", "b", "calm", 0.50), _rec("d1", "b", "energetic", 0.45),
               _rec("d2", "a", "calm", 0.5), _rec("d2", "a", "energetic", 0.6),
               _rec("d1", "c", "calm", 0.5, error="boom")]  # an error never counts
    rows = {(r["donor"], r["line"]): r for r in w0a.transfer_pairs(records, REFS)}
    assert set(rows) == {("d1", "a"), ("d1", "b"), ("d2", "a")}
    assert rows[("d1", "a")]["out_delta_arousal"] == pytest.approx(0.10)  # 0.55 - mean(0.40, 0.50)
    assert rows[("d1", "a")]["arousal_transfer_ratio"] == pytest.approx(0.5)
    assert rows[("d1", "b")]["arousal_transfer_ratio"] == pytest.approx(-0.25) and not rows[("d1", "b")]["positive"]
    assert rows[("d2", "a")]["arousal_transfer_ratio"] is None and rows[("d2", "a")]["positive"]
    seed1 = {(r["donor"], r["line"]): r for r in w0a.transfer_pairs(records, REFS, seed=1001)}
    assert seed1[("d1", "a")]["out_delta_arousal"] == pytest.approx(0.15)
    total = w0a.summarize_transfer(list(rows.values()))
    assert total["pairs"] == 3 and total["direction_accuracy"] == pytest.approx(2 / 3)
    assert total["transfer_ratio_median"] == pytest.approx(0.125)
    assert total["transfer_ratio_mean"] == pytest.approx(0.125)
    by_line = w0a.summarize_transfer(list(rows.values()), "line")
    assert set(by_line) == {"a", "b"} and by_line["a"]["direction_accuracy"] == 1.0


def test_washout_compares_prod_with_fixed_seed() -> None:
    fixed = [_rec("d1", "a", "calm", 0.40, 1001), _rec("d1", "a", "energetic", 0.60, 1001),
             _rec("d1", "a", "calm", 0.40, 1002), _rec("d1", "a", "energetic", 0.50, 1002)]
    prod = [_rec("d1", "a", "calm", 0.45), _rec("d1", "a", "energetic", 0.50)]
    result = w0a.washout(fixed, prod, REFS)
    assert result["pairs"] == 1
    assert result["fixed_seed_s1001_out_delta_median"] == pytest.approx(0.20)
    assert result["fixed_seed_mean_out_delta_median"] == pytest.approx(0.15)
    assert result["prod_retry_out_delta_median"] == pytest.approx(0.05)
    assert result["washout_ratio"] == pytest.approx(0.25)
    assert result["prod_minus_fixed_arousal_by_manner"]["energetic"] == pytest.approx(-0.10)
    assert result["prod_minus_fixed_arousal_by_manner"]["calm"] == pytest.approx(0.05)


def test_quality_by_manner_deltas() -> None:
    base = {"seed": 1001, "line": "a", "donor": "d1"}
    records = [
        {**base, "manner": "calm", "arousal": 0.4, "cer": 0.0, "missing_words": 0, "stress_checked": 4,
         "stress_wrong": 0, "stress_unaligned": 0, "rescued": False, "speech_retry_flags": [], "audio_retry_flags": [],
         "cos_calm_ref": 0.80, "emo_probs": {"angry": 0.1, "neutral": 0.9}, "emo_top": "neutral",
         "worker": {"takes": 1}},
        {**base, "manner": "energetic", "arousal": 0.6, "cer": 0.2, "missing_words": 1, "stress_checked": 4,
         "stress_wrong": 1, "stress_unaligned": 1, "rescued": True, "speech_retry_flags": ["pronunciation"],
         "audio_retry_flags": [], "cos_calm_ref": 0.70, "emo_probs": {"angry": 0.6, "neutral": 0.4},
         "emo_top": "angry", "worker": {"takes": 3}},
        {**base, "manner": "energetic", "error": "x"},
    ]
    q = w0a.quality_by_manner(records)
    assert q["energetic"]["errors"] == 1 and q["energetic"]["lines"] == 2
    assert q["delta"]["cer_bad_rate"] == pytest.approx(1.0)
    assert q["delta"]["stress_wrong_rate"] == pytest.approx(0.25)
    assert q["delta"]["rescue_rate"] == pytest.approx(1.0)
    assert q["delta"]["continuity"] == pytest.approx(-0.10)
    assert q["delta"]["emo_probs_mean"]["angry"] == pytest.approx(0.5)
    assert q["energetic"]["emo_top"] == {"angry": 1, "neutral": 0}
    assert q["delta"]["takes_mean"] == pytest.approx(2.0)


def test_gate_go_stop_and_incomplete() -> None:
    def summary(direction: float, ratio: float, washout: float | None) -> dict[str, Any]:
        quality = {"delta": {"stress_wrong_rate": 0.0, "rescue_rate": 0.0, "cer_bad_rate": 0.0, "continuity": 0.0}}
        out: dict[str, Any] = {"modes": {
            "fixed_seed": {"transfer": {"direction_accuracy": direction, "transfer_ratio_median": ratio},
                           "quality": quality},
            "prod_retry": {"transfer": {}, "quality": quality}}}
        if washout is not None:
            out["washout"] = {"washout_ratio": washout}
        return out

    assert w0a.evaluate_gate(summary(0.9, 0.6, 0.9))["verdict"] == "GO"
    stop = w0a.evaluate_gate(summary(0.5, 0.6, 0.9))
    assert stop["verdict"] == "STOP" and stop["failed"] == ["direction_accuracy (fixed_seed)"]
    assert w0a.evaluate_gate(summary(0.9, 0.6, None))["verdict"] == "INCOMPLETE"


# --------------------------------------------------------------------------------------------------------------
# audio


def test_normalize_loudness_reaches_target_and_respects_peak() -> None:
    quiet = _tone(amp=0.01)
    meter = lambda audio, rate: (w0a.rms_loudness(audio, rate), "rms")  # noqa: E731
    out, info = w0a.normalize_loudness(quiet, RATE, -18.0, meter=meter)
    assert w0a.rms_loudness(out, RATE) == pytest.approx(-18.0, abs=0.05) and not info["peak_limited"]
    assert np.max(np.abs(out)) <= 0.92
    loud_peaky = quiet.copy()
    loud_peaky[100] = 0.5  # a single peak: full gain would clip it
    out, info = w0a.normalize_loudness(loud_peaky, RATE, -10.0, meter=meter)
    assert info["peak_limited"] and np.max(np.abs(out)) == pytest.approx(0.92, abs=1e-4)
    ratio = out[1000:2000] / np.where(loud_peaky[1000:2000] == 0, 1, loud_peaky[1000:2000])
    assert np.allclose(ratio[loud_peaky[1000:2000] != 0], ratio[loud_peaky[1000:2000] != 0][0], rtol=1e-4)
    silent, info = w0a.normalize_loudness(np.zeros(1000, dtype=np.float32), RATE, meter=meter)
    assert info["measured_lufs"] is None and not silent.any()


def test_measure_loudness_falls_back_cleanly() -> None:
    value, method = w0a.measure_loudness(_tone(seconds=1.0, amp=0.1), RATE)
    assert math.isfinite(value) and method in ("pyloudnorm", "ebur128", "rms")


def test_stitch_pair_inserts_gap_and_resamples() -> None:
    a, b = _tone(0.5), _tone(0.25, rate=16_000)
    out, rate = w0a.stitch_pair(a, RATE, b, 16_000, gap_s=0.55)
    assert rate == RATE
    gap = int(round(0.55 * RATE))
    assert len(out) == pytest.approx(len(a) + gap + int(0.25 * RATE), abs=2)
    assert not out[len(a):len(a) + gap].any()


def test_postprocess_trims_edges(tmp_path: Path) -> None:
    raw = tmp_path / "raw.wav"
    sf.write(str(raw), np.concatenate([np.zeros(RATE, np.float32), _tone(1.0), np.zeros(RATE, np.float32)]), RATE)
    audio, rate = w0a.postprocess(raw, tmp_path / "p" / "out.wav", w0a.load_trim())
    assert rate == RATE and audio.shape[0] < 1.5 * RATE and (tmp_path / "p" / "out.wav").is_file()


def test_clean_json_replaces_non_finite() -> None:
    data = w0a.clean_json({"a": float("nan"), "b": [np.float32(1.234567), np.int64(3), (np.bool_(True),)],
                           "c": float("inf"), "d": np.array([1.0, 2.0])})
    assert data == {"a": None, "b": [1.2346, 3, [True]], "c": None, "d": [1.0, 2.0]}
    json.dumps(data, allow_nan=False)


# --------------------------------------------------------------------------------------------------------------
# end to end with fakes


class FakeScorer:
    """Arousal follows the reference manner (energetic outputs +0.1) and RMS; everything else is fixed."""

    def __init__(self) -> None:
        self.scored: list[str] = []

    def score(self, audio: np.ndarray, rate: int, wav_path: Path, text: str | None,
              listen: Sequence[str]) -> dict[str, Any]:
        self.scored.append(wav_path.name)
        energetic = "energetic" in wav_path.name
        out: dict[str, Any] = {"arousal": 0.6 if energetic else 0.4, "dominance": 0.5, "valence": 0.5,
                               "emo_probs": {"angry": 0.5 if energetic else 0.1, "neutral": 0.5 if energetic else 0.9},
                               "emo_top": "angry" if energetic else "neutral",
                               "speech_manner": {"f0_iqr_semitones": 3.0, "rms_iqr_db": 6.0, "syllables_per_sec": 5.0}}
        if text is not None:
            out.update(arousal=0.55 if energetic else 0.45, cer=0.0, missing_words=0, speech_flags=[],
                       speech_retry_flags=[], audio_flags=[], audio_retry_flags=[], stress_checked=len(listen),
                       stress_wrong=0, stress_unaligned=0, stress_wrong_words=[], heard="x")
        return out

    def embed(self, audio: np.ndarray, rate: int) -> np.ndarray:
        return np.ones(4, dtype=np.float32)


def fake_runner(job_path: Path, results_path: Path, log_path: Path) -> None:
    """Writes what ``voiceover.f5_worker`` writes: a WAV with silence around it and ``.take.json`` per item."""
    job = json.loads(job_path.read_text(encoding="utf-8"))
    assert all("meta" not in i for i in job["items"])
    results = []
    for item in job["items"]:
        pad = np.zeros(RATE // 2, np.float32)
        wav = np.concatenate([pad, _tone(item["duration"]), pad])
        sf.write(item["out_wav"], wav, RATE, subtype="PCM_16")
        entry = {"key": item["key"], "seed": item["take_seed"], "takes": 1, "error": None, "attempts_run": 1,
                 **({"rescue_step": "dur_plus"} if job["rescue"] and "energetic" in item["key"] else {})}
        Path(item["out_wav"]).with_suffix(".take.json").write_text(json.dumps(entry), encoding="utf-8")
        results.append(entry)
    results_path.write_text(json.dumps(results), encoding="utf-8")


def test_run_experiment_end_to_end_with_fakes(donors_dir: Path, tmp_path: Path, capsys: Any) -> None:
    out = tmp_path / "w0a"
    meter = lambda audio, rate: (w0a.rms_loudness(audio, rate), "rms")  # noqa: E731
    scorer = FakeScorer()
    report = w0a.run_experiment(out, donors_dir, 2, device="cpu", runner=fake_runner, scorer=scorer, meter=meter)
    summary = report["summary"]
    fixed = summary["modes"]["fixed_seed"]
    assert fixed["items"] == 2 * 2 * 4 * 2 and fixed["errors"] == 0
    assert fixed["transfer"]["direction_accuracy"] == 1.0
    assert fixed["transfer"]["transfer_ratio_median"] == pytest.approx(0.5)  # 0.10 out / 0.20 ref
    assert summary["washout"]["washout_ratio"] == pytest.approx(1.0)
    assert summary["modes"]["prod_retry"]["quality"]["delta"]["rescue_rate"] == pytest.approx(1.0)
    gate = summary["gate"]
    assert gate["verdict"] == "STOP" and gate["failed"] == ["rescue_rate_delta (prod_retry)"]
    # processed WAVs (post-chain applied) and the listening pack
    processed = sorted((out / "prod_retry" / "processed").glob("*.wav"))
    assert len(processed) == 2 * 2 * 4
    info = sf.info(str(processed[0]))
    assert info.duration < 0.5 + 0.25 + 4.5  # the 0.5 s silences were trimmed
    pairs = sorted((out / "listen" / "prod_retry").glob("*__pair_calm_then_energetic.wav"))
    assert len(pairs) == 2 * 4 and len(list((out / "listen" / "fixed_seed_s1001").glob("*__pair_*.wav"))) == 8
    assert len(list((out / "listen" / "refs").glob("*.wav"))) == 4
    calm = sf.read(str(out / "listen" / "prod_retry" / pairs[0].name.replace("pair_calm_then_energetic", "calm")))[0]
    assert len(sf.read(str(pairs[0]))[0]) > len(calm) + int(0.55 * RATE) - 2
    # reports
    data = json.loads((out / "report_0a.json").read_text(encoding="utf-8"))
    assert data["summary"]["gate"]["verdict"] == "STOP" and "embedding" not in json.dumps(data["references"])
    assert "Н+ет" in (out / "report_0a.json").read_text(encoding="utf-8")  # ensure_ascii=False
    md = (out / "report_0a.md").read_text(encoding="utf-8")
    assert "Gate 0A verdict: **STOP**" in md and "## Mode `fixed_seed`" in md and "selection washout" in md
    assert "pair_calm_then_energetic.wav" in md
    # resume: a second run synthesises nothing new
    runs: list[Path] = []
    w0a.run_experiment(out, donors_dir, 2, device="cpu", runner=lambda j, r, lg: runs.append(j), scorer=FakeScorer(),
                       meter=meter)
    assert runs == []


def test_dry_run_builds_plan_without_synthesis(donors_dir: Path, tmp_path: Path, capsys: Any) -> None:
    def boom(*args: Any) -> None:
        raise AssertionError("worker must not run in a dry run")

    result = w0a.run_experiment(tmp_path / "dry", donors_dir, 2, dry_run=True, runner=boom)
    assert result["dry_run"] and result["items"] == {"fixed_seed": 32, "prod_retry": 16}
    assert "Wave 0A plan: 2 donors" in capsys.readouterr().out
    assert not (tmp_path / "dry").exists()


def test_cli_dry_run_on_real_manifest(tmp_path: Path, capsys: Any) -> None:
    folder = w0a.REPO_ROOT / "models" / "espeech_donors"
    if not (folder / w0a.MANIFEST_NAME).is_file():
        pytest.skip("donor library not installed")
    assert w0a.main(["--out-dir", str(tmp_path / "w0a"), "--donors-dir", str(folder), "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "fixed_seed   96 items" in text and "prod_retry   48 items" in text


def test_model_scorer_skips_unavailable_models(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    original = w0a.ModelScorer._get

    def failing() -> Any:
        raise RuntimeError("no model")

    def broken(self: Any, name: str, factory: Any) -> Any:
        return original(self, name, failing)

    monkeypatch.setattr(w0a.ModelScorer, "_get", broken)
    scorer = w0a.ModelScorer("cpu")
    line = w0a.TEST_LINES[0]
    out = scorer.score(_tone(2.0)[:, None], RATE, tmp_path / "x.wav", line.text, line.listen)
    assert "arousal" not in out and "emo_probs" not in out and "cer" not in out
    assert "speech_manner" in out and "audio_flags" in out and out["duration_s"] == pytest.approx(2.0)
    assert scorer.embed(_tone(), RATE) is None
    assert {"audeering", "gigaam_emo", "gigaam_asr", "teraanaly", "resnet293-ft"} == scorer._failed


def test_gigaam_emo_probs_matches_get_probs_math() -> None:
    torch = pytest.importorskip("torch")

    class FakeEmo(torch.nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Conv1d(1, 3, kernel_size=160, stride=160)
            self.head = torch.nn.Linear(3, 4)
            self.id2name = ["angry", "sad", "neutral", "positive"]
            self.seen_rate_len = 0

        def forward(self, wav: Any, length: Any) -> tuple[Any, Any]:  # type: ignore[override]
            self.seen_rate_len = int(wav.shape[-1])
            return self.proj(wav[:, None]), length

    model = FakeEmo()
    probs = w0a.gigaam_emo_probs(model, _tone(1.0), RATE)
    assert model.seen_rate_len == 16_000  # resampled to GigaAM's 16 kHz
    assert list(probs) == model.id2name and sum(probs.values()) == pytest.approx(1.0)
