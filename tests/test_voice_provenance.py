"""Voice provenance: which engine and voice actually spoke a line, and why a line got its voice."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

from stt import crowd, dub
from voiceover.engine import PreparedText, SynthResult, VoskEngine, cache_key, result_dict
from voiceover.engine_f5 import F5Engine, clip_path

VOICES: dict[str, int | str] = {"female": "teratts:ru_f1", "male": "teratts:ru_m5", "unknown": "teratts:ru_m5"}


# ---- SynthResult provenance


def _ref(folder: Path, name: str) -> str:
    wav = folder / f"{name}.wav"
    sf.write(str(wav), np.zeros(24000, dtype=np.float32), 24000)
    wav.with_suffix(".txt").write_text("Hello there.")
    return str(wav)


def _fake_worker(runs: list[list[dict[str, Any]]]) -> Any:
    def worker(items: list[dict[str, Any]], cache_dir: Path) -> None:
        runs.append(items)
        for item in items:
            audio = np.zeros(int(24000 * item["duration"]), dtype=np.float32)
            audio[2400:-2400] = 0.3
            sf.write(item["out_wav"], audio, 24000)
            item["result"] = {"key": item["key"], "seed": 1234, "takes": 1, "error": None}
    return worker


def test_result_dict_leaves_out_unknown_provenance() -> None:
    plain = SynthResult("c1", "/a.wav", "x", 1.0, 1.0, 0, 0)
    assert result_dict(plain) == {"cue_id": "c1", "path": "/a.wav", "sha256": "x", "raw_sec": 1.0, "speech_sec": 1.0,
                                  "edge_trimmed_ms": 0, "reduced_pauses": 0, "error": None}
    full = SynthResult("c1", "/a.wav", "x", 1.0, 1.0, 0, 0, synth_backend="f5", synth_voice="/clip.wav")
    assert result_dict(full)["synth_backend"] == "f5" and result_dict(full)["synth_voice"] == "/clip.wav"
    half = SynthResult("c1", "/a.wav", "x", 1.0, 1.0, 0, 0, synth_backend="vosk")
    assert "synth_voice" not in result_dict(half) and result_dict(half)["synth_backend"] == "vosk"


def test_f5_and_teratts_lines_record_who_spoke_them_also_from_the_cache(tmp_path: Path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    python = tmp_path / "python"
    python.write_text("")
    julie = _ref(tmp_path, "julie") + "#abc123"  # a voice id: the clip path plus its content hash
    engine = F5Engine({"voice": "teratts:ru_m5", "python": str(python), "teratts": {"device": "cpu"},
                       "trim": {"pauses_enabled": False}})

    class FakeTera:  # an old-style double: results without provenance
        def synthesize_many(self, rows: list[PreparedText], cache_dir: Path) -> list[SynthResult]:
            return [SynthResult(row.cue_id, f"/tera/{row.cue_id}.wav", "", 1.0, 1.0, 0, 0) for row in rows]

    monkeypatch.setattr(engine, "_teratts_engine", lambda: FakeTera())
    runs: list[list[dict[str, Any]]] = []
    monkeypatch.setattr(engine, "_run_worker", _fake_worker(runs))
    rows = [PreparedText("c1", "a", "Прив+ет.", "ok"),  # the default voice: TeraTTS
            PreparedText("c2", "b", "Прив+ет.", "ok", voice=julie),
            PreparedText("c3", "c", "Пок+а.", "ok", voice="teratts:ru_f1+ru_f2")]
    first = engine.synthesize_many(rows, tmp_path / "cache")
    expected = [("teratts", "ru_m5"), ("f5", clip_path(julie)), ("teratts", "ru_f1+ru_f2")]
    assert [(r.synth_backend, r.synth_voice) for r in first] == expected
    cache_files = sorted((tmp_path / "cache").rglob("*.json"))
    assert cache_files and all("synth_backend" not in p.read_text(encoding="utf-8") for p in cache_files)
    again = engine.synthesize_many(rows, tmp_path / "cache")  # cache hits, records without provenance
    assert len(runs) == 1 and [(r.synth_backend, r.synth_voice) for r in again] == expected
    assert [r.path for r in again] == [r.path for r in first]


def test_a_real_teratts_result_keeps_its_own_provenance(tmp_path: Path) -> None:
    engine = VoskEngine.__new__(VoskEngine)
    engine.voice = 56

    class Tera:
        def synthesize_many(self, rows: list[PreparedText], cache_dir: Path) -> list[SynthResult]:
            return [SynthResult(row.cue_id, "/t.wav", "", 1.0, 1.0, 0, 0, synth_backend="teratts",
                                synth_voice=f"engine:{row.voice}") for row in rows]

    engine._teratts = Tera()
    rows = [PreparedText("c1", "a", "Д+а.", "ok", voice="teratts:ru_m1")]
    out = engine._with_teratts(rows, tmp_path, lambda own: [])
    assert (out[0].synth_backend, out[0].synth_voice) == ("teratts", "engine:ru_m1")


def _cached_entry(folder: Path, key: str, text: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    sf.write(str(folder / f"{key}.wav"), np.ones(2400, dtype=np.float32) * 0.1, 24000)
    entry = {"path": str(folder / f"{key}.wav"), "sha256": "s", "raw_sec": 0.1, "speech_sec": 0.1,
             "edge_trimmed_ms": 0, "reduced_pauses": 0, "error": None, "tts_text": text}
    (folder / f"{key}.json").write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")


def test_vosk_results_from_an_old_cache_record_vosk_and_the_speaker_id(tmp_path: Path) -> None:
    engine = VoskEngine.__new__(VoskEngine)
    engine.voice = 56
    engine.synth_identity_sha = lambda: "a" * 64  # type: ignore[method-assign]
    engine._hear_stress = lambda *args: None  # type: ignore[method-assign]
    folder = tmp_path / ("a" * 16)
    _cached_entry(folder, cache_key("Д+а.", None), "Д+а.")
    _cached_entry(folder, cache_key("Д+а.", 49), "Д+а.")
    rows = [PreparedText("c1", "a", "Д+а.", "ok"), PreparedText("c2", "b", "Д+а.", "ok", voice=49)]
    out = engine._synthesize_vosk(rows, tmp_path)
    assert [(r.synth_backend, r.synth_voice) for r in out] == [("vosk", "56"), ("vosk", "49")]
    assert all(r.error is None for r in out)


def test_teratts_engine_records_its_voice_on_cache_hits(tmp_path: Path) -> None:
    from voiceover.engine_teratts import TeraTTSEngine

    engine = TeraTTSEngine.__new__(TeraTTSEngine)
    engine.voice = "ru_m5"
    engine.verify = {"enabled": False}
    engine.synth_identity_sha = lambda: "b" * 64  # type: ignore[method-assign]
    folder = tmp_path / ("b" * 16)
    _cached_entry(folder, cache_key("Д+а.", None), "Д+а.")
    _cached_entry(folder, cache_key("Д+а.", "ru_f1+ru_f2"), "Д+а.")
    rows = [PreparedText("c1", "a", "Д+а.", "ok"), PreparedText("c2", "b", "Д+а.", "ok", voice="ru_f1+ru_f2")]
    out = engine.synthesize_many(rows, tmp_path)
    assert [(r.synth_backend, r.synth_voice) for r in out] == [("teratts", "ru_m5"), ("teratts", "ru_f1+ru_f2")]


# ---- voice_assignment in the dubbing script


def _rec(index: int, speaker: str, gender: str = "female", **extra: Any) -> dict[str, Any]:
    return {"index": index, "start": index * 5000, "end": index * 5000 + 2000, "text": ["Привет, как дела?"],
            "text_en": ["Hello, how are you doing?"], "speaker": speaker, "gender": gender, **extra}


def _assignments(voiced: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {r["source_index"]: r["voice_assignment"] for r in voiced}


def test_plan_explains_every_voice_choice() -> None:
    speaker_voices: dict[str, int | str] = {"BANK": "/refs/amy.ru.wav#1", "OWN": "/ep/own_voice/S2.ru.wav#2",
                                            "STAND": "teratts:ru_f2", "TWIN": "/refs/fallback/twin.wav#3"}
    meta = {"BANK": {"kind": "bank", "source_id": "P0001", "reason": "voice_bank_ru"},
            "OWN": {"kind": "own", "source_id": "OWN", "reason": "own_voice_sample"},
            "STAND": {"kind": "standin", "source_id": "teratts:ru_f2", "reason": "standin_pool"},
            "TWIN": {"kind": "donor_twin", "source_id": "ref:Danny", "reason": "standin_pool"},
            "FAILED": {"assigned": False, "reason": "own_voice_failed:no clean prompt"}}
    records = [_rec(1, "BANK"), _rec(2, "OWN", "male"), _rec(3, "STAND"), _rec(4, "TWIN"), _rec(5, "FAILED"),
               _rec(6, "BANK", "male", gender_by_voice=True), _rec(7, "BANK", "male", gender_changed=True),
               _rec(8, "BANK", on_screen=True), _rec(9, "BANK", fill=True), _rec(10, "BANK"),
               _rec(11, "NOBODY", "unknown"), _rec(12, "NOBODY", "male")]
    voiced, skipped = dub.plan(records, VOICES, speaker_voices=speaker_voices, speaker_voice_meta=meta,
                               on_screen_voice="neutral", neutral_gender="male", corrected={10}, fill_voice="neutral")
    assert not skipped
    plain, _ = dub.plan(records, VOICES, speaker_voices=speaker_voices, on_screen_voice="neutral",
                        neutral_gender="male", corrected={10}, fill_voice="neutral")
    assert [r["voice"] for r in voiced] == [r["voice"] for r in plain]  # the meta never changes a voice
    got = _assignments(voiced)
    assert got[1] == {"kind": "bank", "source_id": "P0001", "reason": "voice_bank_ru"}
    assert got[2] == {"kind": "own", "source_id": "OWN", "reason": "own_voice_sample"}
    assert got[3] == {"kind": "standin", "source_id": "teratts:ru_f2", "reason": "standin_pool"}
    assert got[4] == {"kind": "donor_twin", "source_id": "ref:Danny", "reason": "standin_pool"}
    assert got[5] == {"kind": "generic", "source_id": "teratts:ru_f1", "reason": "own_voice_failed:no clean prompt"}
    assert got[6] == {"kind": "generic", "source_id": "teratts:ru_m5", "reason": "gender_by_voice"}
    assert got[7] == {"kind": "manual", "source_id": "teratts:ru_m5", "reason": "gender_changed_generic"}
    assert got[8] == {"kind": "neutral", "source_id": "teratts:ru_m5", "reason": "on_screen_neutral"}
    assert got[9] == {"kind": "neutral", "source_id": "teratts:ru_m5", "reason": "fill_neutral"}
    assert got[10] == {"kind": "bank", "source_id": "P0001", "reason": "manual_speaker:voice_bank_ru"}
    assert got[11] == {"kind": "generic", "source_id": "teratts:ru_m5", "reason": "unknown_gender"}
    assert got[12] == {"kind": "generic", "source_id": "teratts:ru_m5", "reason": "no_speaker_voice"}


def test_fill_wins_over_on_screen_and_corrections_keep_the_speakers_voice() -> None:
    records = [_rec(1, "BANK", on_screen=True, fill=True), _rec(2, "BANK", on_screen=True)]
    voiced, _ = dub.plan(records, VOICES, speaker_voices={"BANK": "/refs/amy.wav#1"}, on_screen_voice="neutral",
                         corrected={2})
    got = _assignments(voiced)
    assert got[1]["reason"] == "fill_neutral"
    assert got[2] == {"kind": "bank", "source_id": "BANK", "reason": "manual_speaker:speaker_voice"}


def test_without_meta_the_kind_is_inferred_from_the_voice() -> None:
    speaker_voices: dict[str, int | str] = {"A": "/refs/a.wav#1", "B": "/ep/own_voice/B.ru.wav#2",
                                            "C": "teratts:ru_m1", "D": "C:\\ep\\own_voice\\D.ru.wav#3"}
    records = [_rec(1, "A"), _rec(2, "B"), _rec(3, "C"), _rec(4, "D"), _rec(5, "E")]
    got = _assignments(dub.plan(records, VOICES, speaker_voices=speaker_voices)[0])
    assert got[1] == {"kind": "bank", "source_id": "A", "reason": "speaker_voice"}
    assert got[2] == {"kind": "own", "source_id": "B", "reason": "speaker_voice_own"}
    assert got[3] == {"kind": "standin", "source_id": "teratts:ru_m1", "reason": "speaker_voice_teratts"}
    assert got[4]["kind"] == "own"
    assert got[5] == {"kind": "generic", "source_id": "teratts:ru_f1", "reason": "no_speaker_voice"}


def test_report_names() -> None:
    assert dub.report_name("dub.ru.f5.json") == "dub.report.f5.json"
    assert dub.report_name("dub.ru.json") == "dub.report.json"
    assert dub.report_name("other.json") == "dub.report.json"
    assert dub.report_name("dub.ru.f5.json", "mine.json") == "mine.json"


def _dub_folder(tmp_path: Path) -> Path:
    records = [_rec(1, "S1"), _rec(2, "S2", "male"), _rec(3, "S3", "male")]
    (tmp_path / "subs.ru.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "speaker_voices.f5.json").write_text(json.dumps({"S1": "/refs/a.wav#1", "S2": "teratts:ru_m1"}),
                                                     encoding="utf-8")
    (tmp_path / "speaker_voices.f5.meta.json").write_text(json.dumps({
        "S1": {"kind": "bank", "source_id": "P1", "reason": "voice_bank_en"},
        "S2": {"kind": "standin", "source_id": "teratts:ru_m1", "reason": "standin_pool"},
        "S3": {"assigned": False, "reason": "own_voice_disabled"}}), encoding="utf-8")
    return tmp_path


def test_dub_main_writes_the_engine_report_and_the_legacy_alias(tmp_path: Path) -> None:
    folder = _dub_folder(tmp_path)
    dub.main([str(folder), "--voices", "female=teratts:ru_f1,male=teratts:ru_m5", "--output", "dub.ru.f5.json",
              "--speaker-voices", str(folder / "speaker_voices.f5.json")])  # the meta is found next to it
    own = json.loads((folder / "dub.report.f5.json").read_text(encoding="utf-8"))
    legacy = json.loads((folder / "dub.report.json").read_text(encoding="utf-8"))
    assert own == legacy
    assert own["voice_assignments"] == {"bank": 1, "generic": 1, "standin": 1}
    assert own["teratts_lines"] == 2  # the stand-in and the generic TeraTTS voice
    voiced = json.loads((folder / "dub.ru.f5.json").read_text(encoding="utf-8"))
    assert [r["voice_assignment"]["reason"] for r in voiced] == ["voice_bank_en", "standin_pool", "own_voice_disabled"]
    assert json.loads((folder / "speaker_voices.f5.json").read_text(encoding="utf-8")) == {
        "S1": "/refs/a.wav#1", "S2": "teratts:ru_m1"}


def test_dub_main_with_an_explicit_report_and_meta(tmp_path: Path) -> None:
    folder = _dub_folder(tmp_path)
    meta = folder / "elsewhere.json"
    meta.write_text(json.dumps({"S1": {"kind": "own", "source_id": "S1", "reason": "own_voice_sample"}}),
                    encoding="utf-8")
    dub.main([str(folder), "--voices", "female=49,male=56", "--output", "dub.ru.vosk.json", "--report",
              "dub.report.vosk.json", "--speaker-voices", str(folder / "speaker_voices.f5.json"),
              "--speaker-voice-meta", str(meta)])
    report = json.loads((folder / "dub.report.vosk.json").read_text(encoding="utf-8"))
    assert report["voice_assignments"] == {"generic": 1, "own": 1, "standin": 1}
    assert (folder / "dub.report.json").exists()


def test_dub_main_default_output_writes_only_the_legacy_report(tmp_path: Path) -> None:
    folder = _dub_folder(tmp_path)
    dub.main([str(folder), "--voices", "female=49,male=56"])
    assert (folder / "dub.report.json").exists() and not list(folder.glob("dub.report.*.json"))
    report = json.loads((folder / "dub.report.json").read_text(encoding="utf-8"))
    assert report["voice_assignments"] == {"generic": 3} and report["teratts_lines"] == 0


# ---- shout layer


def _skipped(index: int, start: int, text: str) -> dict[str, Any]:
    return {"index": index, "start": start, "end": start + 400, "speaker": f"S{index}", "gender": "male",
            "text_en": "Go!", "text": [text], "reason": "interjection over another speaker"}


def test_crowd_prefers_the_engine_report_and_records_provenance(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    stale = {"voices": {"female": 49, "male": 56}, "skipped": []}
    own = {"voices": {"female": "teratts:ru_f1", "male": "teratts:ru_m5"},
           "skipped": [_skipped(1, 1000, "Вперёд!")]}
    (tmp_path / "dub.report.json").write_text(json.dumps(stale), encoding="utf-8")
    (tmp_path / "dub.report.f5.json").write_text(json.dumps(own, ensure_ascii=False), encoding="utf-8")
    assert crowd.dub_report_path(tmp_path, "f5") == tmp_path / "dub.report.f5.json"
    assert crowd.dub_report_path(tmp_path, "vosk") == tmp_path / "dub.report.json"
    assert crowd.dub_report_path(tmp_path) == tmp_path / "dub.report.json"
    (tmp_path / "voiceover.f5.config.json").write_text(json.dumps({"engine": {}, "export": {"sample_rate": 100}}),
                                                     encoding="utf-8")
    (tmp_path / "voiceover.f5").mkdir()
    (tmp_path / "voiceover.f5" / "calibration.json").write_text(json.dumps({"calibration": {"rate": 1.0}}),
                                                                encoding="utf-8")

    class Engine:
        def prepare(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return items

        def synthesize_many(self, prepared: list[dict[str, Any]], cache: Path, workers: int) -> list[SynthResult]:
            return [SynthResult(i["cue_id"], str(tmp_path / "x.wav"), "", 1.0, 1.0, 0, 0,
                                synth_backend="teratts", synth_voice=str(i["voice"])[len("teratts:"):])
                    for i in prepared]

    monkeypatch.setattr("voiceover.engine.build_engine", lambda cfg: Engine())
    monkeypatch.setattr("voiceover.render.stretch_clip", lambda path, rate, sr: np.ones(50, dtype=np.float32))
    monkeypatch.setattr(crowd.sf, "info", lambda path: type("I", (), {"duration": 30.0})())
    groups, _, _ = crowd.build(tmp_path, "f5", 2, solo=True)
    assert len(groups) == 1 and groups[0]["voices"] == ["teratts:ru_m5", "teratts:ru_f1"]  # genders interleaved
    group = groups[0]
    assert group["voice_assignment"] == {"kind": "generic", "source_id": "teratts:ru_m5",
                                         "reason": "crowd_teratts_fallback"}
    assert [a["source_id"] for a in group["voice_assignments"]] == ["teratts:ru_m5", "teratts:ru_f1"]
    assert group["synth_provenance"] == [
        {"voice": "teratts:ru_m5", "backend": "teratts", "synth_voice": "ru_m5", "error": None},
        {"voice": "teratts:ru_f1", "backend": "teratts", "synth_voice": "ru_f1", "error": None}]


def test_crowd_voice_assignment_kinds() -> None:
    assert crowd.crowd_voice_assignment(56) == {"kind": "generic", "source_id": "56", "reason": "crowd_generic"}
    assert crowd.crowd_voice_assignment("ref:Danny")["kind"] == "donor_twin"


# ---- speaker_voices.f5.meta.json


def test_speaker_voices_meta_explains_each_speaker(tmp_path: Path) -> None:
    from stt.run import Episode
    from voiceover.engine_f5 import voice_id

    refs = tmp_path / "Season 1.references"
    refs.mkdir()
    sf.write(str(refs / "Amy.wav"), np.zeros(24000, dtype=np.float32), 24000)
    (refs / "references.json").write_text(json.dumps([{"name": "Amy Adams", "identity": None, "wav": "Amy.wav"}]),
                                          encoding="utf-8")
    cards = [{"id": "S1", "name": "Amy Adams", "identity": None, "gender": "female"},  # bank clip
             {"id": "S2", "name": "Bob Brown", "identity": None, "gender": "male"},  # stand-in pool
             {"id": "S3", "name": None, "identity": None, "gender": "female"},  # no key: own-voice sample
             {"id": "S4", "name": None, "identity": None, "gender": "male"},  # own-voice sample failed
             {"id": "S5", "name": None, "identity": None, "gender": "unknown"},  # nothing to offer
             {"id": "S6", "name": "Cara", "identity": None, "gender": "female"}]  # a donor twin from the pool
    episode = Episode.__new__(Episode)
    episode.media, episode.out = Path("e1.mkv"), tmp_path / "e1"
    episode.voice_bank = tmp_path / "Season 1.voices.json"  # absent: no refresh / export
    episode.out.mkdir()
    (episode.out / "speakers.json").write_text(json.dumps(cards), encoding="utf-8")
    (episode.out / "subs.en.json").write_text(json.dumps([{"speaker": c["id"], "text": ["x"]} for c in cards]),
                                              encoding="utf-8")
    (refs / "standins.json").write_text(json.dumps({"Cara": {"voice": "ref:Danny", "gender": "female",
                                                             "episode": "e0"}}), encoding="utf-8")
    episode.config = {"voiceover": {"engines": {"f5": {
        "standin_pool": {"female": ["teratts:ru_f2"], "male": ["teratts:ru_m5"]}, "own_voice": {"enabled": True}}}}}
    sample = episode.out / "own_voice" / "S3.ru.wav"
    sample.parent.mkdir()
    sf.write(str(sample), np.zeros(24000, dtype=np.float32), 24000)

    def voices_of(folder: Path, speakers: list[str], config: dict[str, Any], reasons: dict[str, str] | None = None,
                  **_: Any) -> dict[str, Path]:
        assert reasons is not None
        reasons["S4"] = "no clean prompt"
        return {"S3": sample}

    with mock.patch("stt.own_voice.build_voices", side_effect=voices_of), \
            mock.patch("voiceover.engine_f5.standin_voice", side_effect=lambda spec, *a: f"voice<{spec}>"):
        path = episode._speaker_voices()
    voices = json.loads(path.read_text(encoding="utf-8"))
    assert all(isinstance(v, str) for v in voices.values())  # the {speaker id: voice} schema is unchanged
    assert voices["S2"] == "voice<teratts:ru_m5>" and voices["S6"] == "voice<ref:Danny>"
    assert voices["S3"] == voice_id(sample) and "S4" not in voices and "S5" not in voices
    meta = json.loads((episode.out / "speaker_voices.f5.meta.json").read_text(encoding="utf-8"))
    assert meta["S1"]["kind"] == "bank" and meta["S1"]["reason"] == "voice_bank_en" and meta["S1"]["source_id"]
    assert meta["S2"] == {"kind": "standin", "source_id": "teratts:ru_m5", "reason": "standin_pool"}
    assert meta["S6"] == {"kind": "donor_twin", "source_id": "ref:Danny", "reason": "standin_pool"}
    assert meta["S3"] == {"kind": "own", "source_id": "S3", "reason": "own_voice_sample"}
    assert meta["S4"] == {"assigned": False, "reason": "own_voice_failed:no clean prompt"}
    assert meta["S5"] == {"assigned": False, "reason": "unknown_gender"}


def test_host_voices_write_their_meta(tmp_path: Path) -> None:
    from stt.run import Episode

    episode = Episode.__new__(Episode)
    episode.media, episode.out, episode.engine = Path("e1.mkv"), tmp_path, "vosk"
    episode.config = {"voiceover": {"host_voice": "ru_m1"}}
    episode._host_speakers = lambda: ["S01"]  # type: ignore[method-assign]
    path = episode._host_voices()
    assert path is not None and json.loads(path.read_text(encoding="utf-8")) == {"S01": "teratts:ru_m1"}
    meta = json.loads((tmp_path / "speaker_voices.vosk.meta.json").read_text(encoding="utf-8"))
    assert meta == {"S01": {"kind": "host", "source_id": "ru_m1", "reason": "host_voice"}}


# ---- Wave 0 cross-review fixes


def _episode(tmp_path: Path, engine: str = "f5") -> Any:
    from stt.run import Episode

    episode = Episode.__new__(Episode)
    episode.media, episode.out, episode.engine = Path("e1.mkv"), tmp_path, engine
    episode.vo_dir = tmp_path / f"voiceover.{engine}"
    return episode


def _write_script(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


def test_provenance_only_changes_keep_the_voiceover_folder(tmp_path: Path) -> None:
    from voiceover.pipeline import stage_parse, stage_units
    from voiceover.units import MergePolicy

    episode = _episode(tmp_path)
    script = tmp_path / "dub.ru.f5.json"
    records = [{"index": 1, "start": 0, "end": 1500, "text": ["Привет."], "voice": "/refs/a.wav#1", "speaker": "S1"},
               {"index": 2, "start": 2000, "end": 3500, "text": ["Пока."], "voice": "teratts:ru_m5", "speaker": "S2"}]
    _write_script(script, records)
    vo = episode.vo_dir
    vo.mkdir()
    cues = stage_parse(script, vo, None)
    units = stage_units(cues, MergePolicy(), vo)
    for name in ("schedule.json", "overrides.json", "export.wav"):
        (vo / name).write_text("{}", encoding="utf-8")

    with_meta = [{**r, "voice_assignment": {"kind": "bank", "source_id": "P1", "reason": "voice_bank_ru"}}
                 for r in records]
    _write_script(script, with_meta)
    episode._reset_voiceover_dir()
    assert (vo / "schedule.json").exists() and (vo / "export.wav").exists()  # nothing synthesised is lost
    again = stage_parse(script, vo, None)  # the pipeline accepts the provenance-updated script as is
    assert stage_units(again, MergePolicy(), vo) == units
    _write_script(script, [{**r, "voice_assignment": {"kind": "own", "source_id": "S1", "reason": "x"}}
                           for r in records])
    episode._reset_voiceover_dir()
    assert (vo / "schedule.json").exists()

    for changed in ({"text": ["Здравствуйте."]}, {"start": 100}, {"voice": "teratts:ru_f1"}):
        _write_script(script, records)
        (vo / "cues.json").unlink(missing_ok=True)
        stage_parse(script, vo, None)
        (vo / "schedule.json").write_text("{}", encoding="utf-8")
        _write_script(script, [{**records[0], **changed}, records[1]])
        episode._reset_voiceover_dir()
        assert not (vo / "schedule.json").exists() and not (vo / "cues.json").exists()
        assert (vo / "overrides.json").exists()  # KEPT_ON_RESET survives


def test_a_corrupt_script_starts_the_voiceover_folder_afresh(tmp_path: Path) -> None:
    episode = _episode(tmp_path)
    episode.vo_dir.mkdir()
    (episode.vo_dir / "cues.json").write_text(json.dumps({"source_sha256": "x", "cues": []}), encoding="utf-8")
    (episode.vo_dir / "schedule.json").write_text("{}", encoding="utf-8")
    (tmp_path / "dub.ru.f5.json").write_text("{not json", encoding="utf-8")
    episode._reset_voiceover_dir()
    assert not episode.vo_dir.exists() or not (episode.vo_dir / "schedule.json").exists()


def _donor(tmp_path: Path) -> Path:
    donors = tmp_path / "refs" / "espeech_donors"
    donors.mkdir(parents=True)
    wav = donors / "d01.wav"
    sf.write(str(wav), np.zeros(24000, dtype=np.float32), 24000)
    wav.with_suffix(".txt").write_text("Hello there.", encoding="utf-8")
    return wav


def test_a_real_donor_clip_in_the_standin_pool_is_a_donor_twin(tmp_path: Path) -> None:
    from voiceover.engine_f5 import voice_id

    donor = _donor(tmp_path)
    refs = tmp_path / "Season 1.references"
    refs.mkdir()
    (refs / "references.json").write_text("[]", encoding="utf-8")
    episode = _episode(tmp_path / "e1")
    episode.out.mkdir()
    episode.voice_bank = tmp_path / "Season 1.voices.json"
    cards = [{"id": "S1", "name": "Bob Brown", "identity": None, "gender": "male"}]
    (episode.out / "speakers.json").write_text(json.dumps(cards), encoding="utf-8")
    (episode.out / "subs.en.json").write_text(json.dumps([{"speaker": "S1", "text": ["x"]}]), encoding="utf-8")
    episode.config = {"voiceover": {"engines": {"f5": {"standin_pool": {"male": [str(donor)], "female": []}}}}}
    path = episode._speaker_voices()
    voices = json.loads(path.read_text(encoding="utf-8"))
    assert voices["S1"] == voice_id(donor)
    meta = json.loads((episode.out / "speaker_voices.f5.meta.json").read_text(encoding="utf-8"))
    assert meta["S1"] == {"kind": "donor_twin", "source_id": str(donor), "reason": "standin_pool"}

    records = [_rec(1, "S1", "male")]
    with_meta = _assignments(dub.plan(records, VOICES, speaker_voices=voices, speaker_voice_meta=meta)[0])
    without = _assignments(dub.plan(records, VOICES, speaker_voices=voices)[0])
    assert with_meta[1]["kind"] == without[1]["kind"] == "donor_twin"
    assert without[1] == {"kind": "donor_twin", "source_id": voices["S1"], "reason": "speaker_voice_donor"}
    assert crowd.crowd_voice_assignment(voices["S1"])["kind"] == "donor_twin"


def test_own_voice_sub_cluster_and_kind_helpers() -> None:
    from stt.episode_vo import _own_kind, _standin_kind

    assert _standin_kind("ref:Danny") == "donor_twin"
    assert _standin_kind("C:\\x\\espeech_donors\\d01.wav#ab") == "donor_twin"
    assert _standin_kind("teratts:ru_m5") == "standin" and _standin_kind("/refs/other/d.wav") == "standin"
    assert _own_kind("S04", "/ep/own_voice/S04@2.ru.wav#ab") == "subcluster"
    assert _own_kind("S04@2", "/ep/own_voice/x.ru.wav") == "subcluster"
    assert _own_kind("S04", "/ep/own_voice/S04.ru.wav#ab") == "own"


def test_plan_voices_never_depend_on_the_meta_and_paths_classify() -> None:
    speaker_voices: dict[str, int | str] = {
        "REL": "own_voice/S04.ru.wav#1", "SUB": "own_voice/S05@1.ru.wav", "JT": "/refs/J.T. Thomas.ru.wav#2",
        "FB": "/x/fallback_voices/fallback_male_vosk56.wav#3", "DON": "/r/espeech_donors/d01.wav#4",
        "REF": "ref:Danny", "TT": "teratts:ru_m1"}
    records = [_rec(i, sid, "male") for i, sid in enumerate(speaker_voices, start=1)]
    bad_meta: Any = {"REL": "oops", "SUB": None, "JT": {"kind": ["x"]}, "FB": {"assigned": "no"}, "DON": 5}
    plain, _ = dub.plan(records, VOICES, speaker_voices=speaker_voices)
    partial, _ = dub.plan(records, VOICES, speaker_voices=speaker_voices,
                          speaker_voice_meta={"JT": {"kind": "bank", "source_id": "P7", "reason": "voice_bank_ru"}})
    broken, _ = dub.plan(records, VOICES, speaker_voices=speaker_voices, speaker_voice_meta=bad_meta)
    not_dict, _ = dub.plan(records, VOICES, speaker_voices=speaker_voices, speaker_voice_meta=["x"])  # type: ignore
    voices = [r["voice"] for r in plain]
    assert voices == [r["voice"] for r in partial] == [r["voice"] for r in broken] == [r["voice"] for r in not_dict]
    got = _assignments(plain)
    assert got[1] == {"kind": "own", "source_id": "REL", "reason": "speaker_voice_own"}
    assert got[2] == {"kind": "subcluster", "source_id": "SUB", "reason": "speaker_voice_own"}
    assert got[3] == {"kind": "bank", "source_id": "JT", "reason": "speaker_voice"}
    assert got[4] == {"kind": "generic", "source_id": speaker_voices["FB"], "reason": "speaker_voice_fallback"}
    assert got[5] == {"kind": "donor_twin", "source_id": speaker_voices["DON"], "reason": "speaker_voice_donor"}
    assert got[6] == {"kind": "donor_twin", "source_id": "ref:Danny", "reason": "speaker_voice_donor"}
    assert got[7] == {"kind": "standin", "source_id": "teratts:ru_m1", "reason": "speaker_voice_teratts"}
    assert _assignments(partial)[3] == {"kind": "bank", "source_id": "P7", "reason": "voice_bank_ru"}
    assert _assignments(broken) == got
    assert dub.voice_stem("/refs/J.T. Thomas.ru.wav#2") == "J.T. Thomas"
    assert dub.voice_stem("a/b.c.wav") == "b.c"


def test_dub_main_ignores_a_malformed_meta_file(tmp_path: Path) -> None:
    folder = _dub_folder(tmp_path)
    (folder / "speaker_voices.f5.meta.json").write_text("{broken", encoding="utf-8")
    dub.main([str(folder), "--voices", "female=teratts:ru_f1,male=teratts:ru_m5", "--output", "dub.ru.f5.json",
              "--speaker-voices", str(folder / "speaker_voices.f5.json")])
    voiced = json.loads((folder / "dub.ru.f5.json").read_text(encoding="utf-8"))
    assert [r["voice"] for r in voiced] == ["/refs/a.wav#1", "teratts:ru_m1", "teratts:ru_m5"]
    (folder / "speaker_voices.f5.meta.json").write_text("[1, 2]", encoding="utf-8")
    dub.main([str(folder), "--voices", "female=teratts:ru_f1,male=teratts:ru_m5", "--output", "dub.ru.f5.json",
              "--speaker-voices", str(folder / "speaker_voices.f5.json")])
    assert [r["voice"] for r in json.loads((folder / "dub.ru.f5.json").read_text(encoding="utf-8"))] == \
        [r["voice"] for r in voiced]


def test_dub_report_records_its_engine(tmp_path: Path) -> None:
    assert dub.engine_of("dub.ru.f5.json") == "f5"
    assert dub.engine_of("dub.ru.json", "dub.report.vosk.json") == "vosk"
    assert dub.engine_of("dub.ru.json") is None and dub.engine_of("x.json", "mine.json") is None
    folder = _dub_folder(tmp_path)
    dub.main([str(folder), "--voices", "female=49,male=56", "--output", "dub.ru.vosk.json"])
    assert json.loads((folder / "dub.report.json").read_text(encoding="utf-8"))["engine"] == "vosk"
    assert json.loads((folder / "dub.report.vosk.json").read_text(encoding="utf-8"))["engine"] == "vosk"


def _crowd_folder(tmp_path: Path, engine: str, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / f"voiceover.{engine}.config.json").write_text(
        json.dumps({"engine": {}, "export": {"sample_rate": 100}}), encoding="utf-8")
    (tmp_path / f"voiceover.{engine}").mkdir()
    (tmp_path / f"voiceover.{engine}" / "calibration.json").write_text(
        json.dumps({"calibration": {"rate": 1.0}}), encoding="utf-8")

    class Engine:
        def prepare(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return items

        def synthesize_many(self, prepared: list[dict[str, Any]], cache: Path, workers: int) -> list[SynthResult]:
            return [SynthResult(i["cue_id"], str(tmp_path / "x.wav"), "", 1.0, 1.0, 0, 0) for i in prepared]

    monkeypatch.setattr("voiceover.engine.build_engine", lambda cfg: Engine())
    monkeypatch.setattr("voiceover.render.stretch_clip", lambda path, rate, sr: np.ones(50, dtype=np.float32))
    monkeypatch.setattr(crowd.sf, "info", lambda path: type("I", (), {"duration": 30.0})())


def test_crowd_refuses_another_engines_legacy_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _crowd_folder(tmp_path, "f5", monkeypatch)
    legacy = {"engine": "vosk", "voices": {"female": 49, "male": 56}, "skipped": [_skipped(1, 1000, "Вперёд!")]}
    (tmp_path / "dub.report.json").write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="vosk"):
        crowd.build(tmp_path, "f5", 1)
    groups, _, _ = crowd.build(tmp_path, "f5", 1, generic_voices={"male": "teratts:ru_m5", "female": "teratts:ru_f1"})
    assert groups and groups[0]["voices"] == ["teratts:ru_m5"]
    own = {**legacy, "engine": "f5", "voices": {"female": "teratts:ru_f1", "male": "teratts:ru_m5"}}
    (tmp_path / "dub.report.f5.json").write_text(json.dumps(own, ensure_ascii=False), encoding="utf-8")
    groups, _, _ = crowd.build(tmp_path, "f5", 1)
    assert groups[0]["voices"] == ["teratts:ru_m5"]
    del legacy["engine"]  # a report written before reports named their engine is still used
    (tmp_path / "dub.report.f5.json").unlink()
    (tmp_path / "dub.report.json").write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")
    assert crowd.build(tmp_path, "f5", 1)[0]


def test_review_falls_back_to_the_per_engine_report(tmp_path: Path) -> None:
    from stt.review import dub_report

    assert dub_report(tmp_path) == tmp_path / "dub.report.json"  # nothing: the legacy name (absent)
    (tmp_path / "dub.report.vosk.json").write_text("{}", encoding="utf-8")
    assert dub_report(tmp_path) == tmp_path / "dub.report.vosk.json"
    (tmp_path / "dub.report.f5.json").write_text("{}", encoding="utf-8")
    assert dub_report(tmp_path) == tmp_path / "dub.report.f5.json"
    (tmp_path / "dub.report.json").write_text("{}", encoding="utf-8")
    assert dub_report(tmp_path) == tmp_path / "dub.report.json"


@pytest.mark.parametrize("engine", ["f5", "vosk"])
def test_episode_dub_passes_the_engine_report_and_the_meta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           engine: str) -> None:
    episode = _episode(tmp_path, engine)
    episode.config = {"dub": {}, "voiceover": {}}
    voices = tmp_path / f"speaker_voices.{engine}.json"
    voices.write_text("{}", encoding="utf-8")
    (tmp_path / f"speaker_voices.{engine}.meta.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(episode, "_engine", lambda: {"voices": {"male": 56}}, raising=False)
    monkeypatch.setattr(episode, "_speaker_voices", lambda: voices, raising=False)
    monkeypatch.setattr(episode, "_host_voices", lambda: voices, raising=False)
    monkeypatch.setattr(episode, "on_screen", lambda: {"voice": "neutral", "neutral_gender": "male"}, raising=False)
    monkeypatch.setattr(episode, "_show_dub_argv", lambda: [], raising=False)
    episode.profile = type("P", (), {"dub_key": staticmethod(lambda: "k")})()
    calls: list[list[str]] = []
    monkeypatch.setattr(dub, "main", lambda argv: calls.append(argv))
    episode.dub()
    argv = calls[0]
    assert argv[argv.index("--report") + 1] == f"dub.report.{engine}.json"
    assert argv[argv.index("--speaker-voice-meta") + 1] == str(tmp_path / f"speaker_voices.{engine}.meta.json")
    assert argv[argv.index("--output") + 1] == f"dub.ru.{engine}.json"


def test_failed_lines_still_record_who_tried_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from voiceover import engine as engine_module
    from voiceover import engine_teratts
    from voiceover.engine_teratts import TeraTTSEngine

    failed = {"path": "/x.wav", "sha256": "", "raw_sec": 0.0, "speech_sec": 0.0, "edge_trimmed_ms": 0,
              "reduced_pauses": 0, "error": "boom"}
    vosk = VoskEngine.__new__(VoskEngine)
    vosk.voice, vosk.base_rate, vosk.trim, vosk.model_path, vosk.device = 56, 1.0, {}, Path("m"), "cpu"
    vosk.synth_identity_sha = lambda: "a" * 64  # type: ignore[method-assign]
    vosk._hear_stress = lambda *args: None  # type: ignore[method-assign]
    monkeypatch.setattr(engine_module, "_worker_init", lambda *args: None)
    monkeypatch.setattr(engine_module, "_worker_synth", lambda job: dict(failed))
    out = vosk._synthesize_vosk([PreparedText("c1", "a", "Д+а.", "ok")], tmp_path)
    assert out[0].error == "boom" and (out[0].synth_backend, out[0].synth_voice) == ("vosk", "56")

    tera = TeraTTSEngine.__new__(TeraTTSEngine)
    tera.voice, tera.path, tera.device, tera.diffusion_model, tera.temperature = "ru_m5", Path("m"), "cpu", None, 0.5
    tera.verify = {"enabled": False}
    tera.synth_identity_sha = lambda: "b" * 64  # type: ignore[method-assign]
    tera._check_voice = lambda voice: None  # type: ignore[method-assign]

    def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("boom")

    tera._synth_one = broken  # type: ignore[method-assign]
    monkeypatch.setattr(engine_teratts, "load_model", lambda *args: object())
    monkeypatch.setattr(engine_teratts, "set_temperature", lambda *args: None)
    out = tera.synthesize_many([PreparedText("c1", "a", "Д+а.", "ok")], tmp_path)
    assert out[0].error and (out[0].synth_backend, out[0].synth_voice) == ("teratts", "ru_m5")

    python = tmp_path / "python"
    python.write_text("")
    julie = _ref(tmp_path, "julie") + "#abc123"
    f5 = F5Engine({"voice": julie, "python": str(python), "trim": {"pauses_enabled": False}})

    def failing(items: list[dict[str, Any]], cache_dir: Path) -> None:
        for item in items:
            item["result"] = {"key": item["key"], "seed": 1, "takes": 1, "error": "no speech"}

    monkeypatch.setattr(f5, "_run_worker", failing)
    out = f5.synthesize_many([PreparedText("c1", "a", "Прив+ет.", "ok")], tmp_path / "f5cache")
    assert out[0].error is not None and (out[0].synth_backend, out[0].synth_voice) == ("f5", clip_path(julie))
