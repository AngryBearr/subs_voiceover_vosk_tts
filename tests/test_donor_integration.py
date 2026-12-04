"""The native ESpeech donor library in the pipeline: strict ``fallback: "donor"`` (no TeraTTS in the speech), the
opt-in native shout layer (``crowd.f5_native``) and the line preview. CPU only, no real models."""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

from stt import crowd, donor_cast, dub
from stt.config import load_config, validate_config
from voiceover.engine import PreparedText, SynthResult
from voiceover.engine_f5 import F5Engine, clip_path, standin_voice, voice_id

DONOR_IDS = {"male": ["m01_keith", "m02_low", "m03_high"], "female": ["f01_kimmi", "f02_alto", "f03_high"]}
F0 = {"m01_keith": 110.0, "m02_low": 90.0, "m03_high": 150.0, "f01_kimmi": 210.0, "f02_alto": 180.0,
      "f03_high": 250.0}


def _vec(position: int, dim: int = 8) -> list[float]:
    v = np.zeros(dim, dtype=np.float32)
    v[position] = 1.0
    return v.tolist()


def _clip(path: Path, f0: float = 120.0, seconds: float = 0.3, text: str = "Привет.") -> Path:
    t = np.arange(int(seconds * 24_000)) / 24_000
    sf.write(str(path), (0.3 * np.sin(2 * np.pi * f0 * t)).astype(np.float32), 24_000, subtype="PCM_16")
    path.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    return path


def make_library(folder: Path, version: str = "v1") -> Path:
    """A donor library of 3 male + 3 female tiny clips; the folder is named like the real one."""
    folder.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for gender, ids in DONOR_IDS.items():
        for donor_id in ids:
            _clip(folder / f"{donor_id}.wav", F0[donor_id])
            rows.append({"id": donor_id, "gender": gender, "wav": f"{donor_id}.wav", "f0_hz": F0[donor_id],
                         "age": 40.0, "embedding": _vec(len(rows)), "manner": {}, "source": "test",
                         "license": "cc0-1.0", "default_fallback": donor_id in ("m01_keith", "f01_kimmi"),
                         "quality": {"word_loss_rate": 0.0, "mean_cer": 0.01, "flagged_rate": 0.0}})
    manifest = {"schema": donor_cast.SCHEMA, "library_version": version, "embedding_model": "resnet293-ft",
                "embedding_sha256": "abc", "donors": rows}
    (folder / donor_cast.MANIFEST_NAME).write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return folder


@pytest.fixture(autouse=True)
def _no_local_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests never depend on the ``resnet293-ft`` weights of this machine: without weights the library's prints
    count as comparable (``DonorLibrary.embeddings_compatible``)."""
    monkeypatch.setattr(donor_cast, "active_embedding_sha256", lambda *args, **kwargs: "")


@pytest.fixture()
def donors(tmp_path: Path) -> Path:
    return make_library(tmp_path / "lib" / "espeech_donors")


def _donor_voice(donors: Path, donor_id: str) -> str:
    return voice_id(donors.resolve() / f"{donor_id}.wav")


def _python(tmp_path: Path) -> str:
    python = tmp_path / "python"
    python.write_text("")
    return str(python)


def _fake_worker(runs: list[list[dict[str, Any]]]) -> Any:
    def worker(items: list[dict[str, Any]], cache_dir: Path) -> None:
        runs.append(items)
        for item in items:
            audio = np.zeros(int(24_000 * item["duration"]), dtype=np.float32)
            audio[2400:-2400] = 0.3
            sf.write(item["out_wav"], audio, 24_000)
            item["result"] = {"key": item["key"], "seed": 1234, "takes": 1, "error": None}
    return worker


def _no_teratts(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("TeraTTS must never be loaded in strict native mode")


# ---------------------------------------------------------------------------------------------- F5Engine


@pytest.mark.parametrize("strict", [{"strict_native": True}, {"fallback": "donor"}])
def test_strict_engine_rejects_a_teratts_default_voice(tmp_path: Path, strict: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="strict_native mode rejects TeraTTS default voice"):
        F5Engine({"voice": "teratts:ru_m5", "python": _python(tmp_path), **strict})
    F5Engine({"voice": "teratts:ru_m5", "python": _python(tmp_path)})  # without it the old fallback stays allowed


def test_strict_engine_rejects_a_teratts_cue_and_never_loads_teratts(tmp_path: Path, donors: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    engine = F5Engine({"voice": _donor_voice(donors, "m01_keith"), "python": _python(tmp_path), "strict_native": True,
                       "trim": {"pauses_enabled": False}})
    assert engine.strict_native
    monkeypatch.setattr(engine, "_teratts_engine", _no_teratts)
    monkeypatch.setattr("voiceover.engine_teratts.TeraTTSEngine", _no_teratts)
    runs: list[list[dict[str, Any]]] = []
    monkeypatch.setattr(engine, "_run_worker", _fake_worker(runs))
    rows = [PreparedText("c1", "a", "Прив+ет.", "ok"),
            PreparedText("c2", "b", "Пок+а.", "ok", voice="teratts:ru_f1")]
    with pytest.raises(ValueError, match=r"rejects TeraTTS cue 'c2' \('teratts:ru_f1'\)"):
        engine.synthesize_many(rows, tmp_path / "cache")
    assert runs == []  # the whole batch is checked before anything is synthesised
    done = engine.synthesize_many(rows[:1], tmp_path / "cache")
    assert [(r.synth_backend, r.error) for r in done] == [("f5", None)] and len(runs) == 1


def test_engine_resolves_donor_refs(tmp_path: Path, donors: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    keith, kimmi = _donor_voice(donors, "m01_keith"), _donor_voice(donors, "f01_kimmi")
    assert "#" in keith and clip_path(keith).endswith("m01_keith.wav")
    assert standin_voice("ref:m01_keith", tmp_path, Path(), donors_dir=donors) == keith
    assert standin_voice("teratts:ru_m5", tmp_path, Path(), donors_dir=donors) == "teratts:ru_m5"
    assert standin_voice(clip_path(kimmi), tmp_path, Path()) == kimmi
    with pytest.raises(KeyError):
        standin_voice("ref:nobody", tmp_path, Path(), donors_dir=donors)

    engine = F5Engine({"voice": "ref:m01_keith", "donors_dir": str(donors), "python": _python(tmp_path),
                       "fallback": "donor", "trim": {"pauses_enabled": False}})
    assert engine.voice == keith and engine.strict_native
    monkeypatch.setattr(engine, "_teratts_engine", _no_teratts)
    runs: list[list[dict[str, Any]]] = []
    monkeypatch.setattr(engine, "_run_worker", _fake_worker(runs))
    rows = [PreparedText("c1", "a", "Прив+ет.", "ok"),
            PreparedText("c2", "b", "Прив+ет.", "ok", voice="ref:f01_kimmi"),
            PreparedText("c3", "c", "Прив+ет.", "ok", voice=kimmi)]
    results = engine.synthesize_many(rows, tmp_path / "cache")
    assert [r.synth_voice for r in results] == [clip_path(keith), clip_path(kimmi), clip_path(kimmi)]
    assert sorted(item["ref_wav"] for item in runs[0]) == sorted([clip_path(keith), clip_path(kimmi)])
    assert results[1].path == results[2].path  # the ref and its clip are one voice: one take, one cache entry


def test_strict_mode_and_refs_keep_the_cache_identity(tmp_path: Path, donors: Path) -> None:
    keith = _donor_voice(donors, "m01_keith")
    base = {"voice": keith, "python": _python(tmp_path)}
    plain = F5Engine(dict(base))
    for extra in ({"strict_native": True}, {"fallback": "donor"}, {"donors_dir": str(donors)},
                  {"strict_native": True, "donors_dir": str(donors), "voice": "ref:m01_keith"}):
        other = F5Engine({**base, **extra})
        assert other.synth_identity() == plain.synth_identity()
        assert other.synth_identity_sha() == plain.synth_identity_sha()
    assert not {"strict_native", "donors_dir"} & plain.synth_identity().keys()


# ---------------------------------------------------------------------------------------------- Episode._engine


def _episode(tmp_path: Path, f5: dict[str, Any], **voiceover: Any) -> Any:
    from stt.run import Episode

    episode = Episode.__new__(Episode)
    episode.media, episode.out, episode.engine = Path("e1.mkv"), tmp_path / "e1", "f5"
    episode.out.mkdir(parents=True, exist_ok=True)
    episode.voice_bank = tmp_path / "Season 1.voices.json"  # absent: no refresh / export
    episode.config = {"voiceover": {"engines": {
        "f5": f5, "vosk": {"voices": {"female": 49, "male": 56}},
        "teratts": {"voices": {"female": "ru_f1+ru_f2", "male": "ru_m5"}, "sample_rate": 44100, "device": "cpu"}},
        **voiceover}}
    return episode


def test_engine_in_donor_mode_uses_the_library_and_nothing_else(tmp_path: Path, donors: Path) -> None:
    episode = _episode(tmp_path, {"voices": {"female": "auto", "male": "ref:m02_low", "unknown": "auto"},
                                  "fallback": "donor", "donors_dir": str(donors), "nfe": 32})
    with mock.patch("voiceover.engine_f5.fallback_references", side_effect=AssertionError("no Vosk sentence")):
        engine = episode._engine()
    keith, kimmi, low = (_donor_voice(donors, d) for d in ("m01_keith", "f01_kimmi", "m02_low"))
    assert engine["strict_native"] is True and engine["donors_dir"] == str(donors)
    assert engine["voice"] == keith  # what the calibration probes: a native donor
    assert engine["voices"] == {"female": kimmi, "male": low, "unknown": keith}
    assert "teratts" not in engine and "fallback" not in engine and engine["nfe"] == 32
    assert not any(str(v).startswith("teratts:") for v in [engine["voice"], *engine["voices"].values()])
    F5Engine({k: v for k, v in engine.items() if k != "voices"} | {"python": _python(tmp_path)})  # a valid engine


def test_engine_rejects_unknown_modes_and_teratts_voices_in_donor_mode(tmp_path: Path, donors: Path) -> None:
    refs = mock.patch("voiceover.engine_f5.fallback_references", side_effect=AssertionError("no Vosk sentence"))
    with refs, pytest.raises(ValueError, match="unknown f5 fallback mode: 'bogus'"):
        _episode(tmp_path, {"voices": {"female": "auto", "male": "auto"}, "fallback": "bogus"})._engine()
    with refs, pytest.raises(ValueError, match="rejects TeraTTS voice 'teratts:ru_m5' for male"):
        _episode(tmp_path, {"voices": {"female": "auto", "male": "teratts:ru_m5"}, "fallback": "donor",
                            "donors_dir": str(donors)})._engine()
    with refs, pytest.raises(FileNotFoundError):  # no library: the run stops, it never falls back to TeraTTS
        _episode(tmp_path, {"voices": {"female": "auto", "male": "auto"}, "fallback": "donor",
                            "donors_dir": str(tmp_path / "missing")})._engine()


@pytest.mark.parametrize("fallback", ["teratts", "vosk", None])
def test_engine_without_donor_mode_is_unchanged(tmp_path: Path, fallback: str | None) -> None:
    male, female = _clip(tmp_path / "fallback_male_vosk56.wav"), _clip(tmp_path / "fallback_female_vosk49.wav")
    f5: dict[str, Any] = {"voices": {"female": "auto", "male": "auto"}, "nfe": 32}
    if fallback:
        f5["fallback"] = fallback
    episode = _episode(tmp_path, f5)
    calls: list[tuple[Any, ...]] = []

    def references(folder: Path, model: Path, voices: dict[str, int]) -> dict[str, str]:
        calls.append((folder, voices))
        return {"female": str(female), "male": str(male)}

    with mock.patch("voiceover.engine_f5.fallback_references", side_effect=references):
        engine = episode._engine()
    assert calls == [(tmp_path / "fallback_voices", {"female": 49, "male": 56})]
    if fallback == "teratts":
        assert engine == {"voices": {"female": "teratts:ru_f1+ru_f2", "male": "teratts:ru_m5"}, "nfe": 32,
                          "listen_stress": True, "voice": voice_id(male),
                          "teratts": {"listen_stress": True, "device": "cpu", "voice": "ru_m5"}}
    else:
        assert engine == {"voices": {"female": voice_id(female), "male": voice_id(male)}, "nfe": 32,
                          "listen_stress": True}


# ---------------------------------------------------------------------------------------------- speaker voices


CARDS: list[dict[str, Any]] = [
    {"id": "S1", "name": "Amy Adams", "identity": None, "gender": "female"},  # a clip in the season bank
    {"id": "S2", "name": "Bob Brown", "identity": None, "gender": "male"},  # a season stand-in (was TeraTTS)
    {"id": "S3", "name": None, "identity": None, "gender": "female"},  # own-voice sample
    {"id": "S4", "name": None, "identity": None, "gender": "male"},  # own-voice sample failed
    {"id": "S5", "name": None, "identity": None, "gender": "unknown"},  # nothing known
    {"id": "S6", "name": "Cara", "identity": None, "gender": "female"},  # new in the season: the pool
]
POOL = {"female": ["teratts:ru_f1+ru_f2", "teratts:ru_f2"], "male": ["teratts:ru_m5", "teratts:ru_m1"]}


def _season(tmp_path: Path, f5: dict[str, Any]) -> tuple[Any, Path, Path]:
    """An episode with a bank clip (S1), an own-voice sample (S3) and an old TeraTTS stand-in (Bob Brown)."""
    refs = tmp_path / "Season 1.references"
    refs.mkdir()
    _clip(refs / "Amy.wav")
    (refs / "references.json").write_text(json.dumps([{"name": "Amy Adams", "identity": None, "wav": "Amy.wav"}]),
                                          encoding="utf-8")
    (refs / "standins.json").write_text(json.dumps({"Bob Brown": {"voice": "teratts:ru_m5", "gender": "male",
                                                                  "episode": "e0"}}), encoding="utf-8")
    episode = _episode(tmp_path, {"voices": {"female": "auto", "male": "auto"}, "standin_pool": POOL,
                                  "own_voice": {"enabled": True}, **f5})
    (episode.out / "speakers.json").write_text(json.dumps(CARDS), encoding="utf-8")
    subs = [{"speaker": c["id"], "start": 10_000 * i, "end": 10_000 * i + 2000, "text": ["x"]}
            for i, c in enumerate(CARDS)]
    (episode.out / "subs.en.json").write_text(json.dumps(subs), encoding="utf-8")
    (episode.out / "own_voice").mkdir()
    sample = _clip(episode.out / "own_voice" / "S3.ru.wav")
    return episode, refs, sample


def _speaker_voices(episode: Any, sample: Path) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    def voices_of(folder: Path, speakers: list[str], config: dict[str, Any], reasons: dict[str, str] | None = None,
                  **_: Any) -> dict[str, Path]:
        assert reasons is not None
        reasons["S4"] = "no clean prompt"
        return {"S3": sample}

    with mock.patch("stt.own_voice.build_voices", side_effect=voices_of), \
            mock.patch("stt.refine_speakers.make_embedder", side_effect=AssertionError("no audio: no model")):
        path = episode._speaker_voices()
    voices = json.loads(path.read_text(encoding="utf-8"))
    meta = json.loads((episode.out / "speaker_voices.f5.meta.json").read_text(encoding="utf-8"))
    return voices, meta


def test_donor_mode_gives_everybody_a_native_voice(tmp_path: Path, donors: Path) -> None:
    episode, refs, sample = _season(tmp_path, {"fallback": "donor", "donors_dir": str(donors)})
    voices, meta = _speaker_voices(episode, sample)
    library = {_donor_voice(donors, d): d for ids in DONOR_IDS.values() for d in ids}

    # the people with their own voice are untouched
    assert voices["S1"] == voice_id((refs / "Amy.wav").resolve()) and meta["S1"]["kind"] == "bank"
    assert voices["S3"] == voice_id(sample)
    assert meta["S3"] == {"kind": "own", "source_id": "S3", "reason": "own_voice_sample"}
    # everybody else: a donor clip with its content hash, of the speaker's gender (unknown: male)
    assert set(voices) == {c["id"] for c in CARDS}
    assert all(isinstance(v, str) and not v.startswith("teratts:") for v in voices.values())
    for sid, gender in (("S2", "male"), ("S4", "male"), ("S5", "male"), ("S6", "female")):
        assert voices[sid] in library and library[voices[sid]] in DONOR_IDS[gender]
        assert meta[sid]["kind"] == "donor_twin" and meta[sid]["source_id"] == f"ref:{library[voices[sid]]}"
        assert isinstance(meta[sid]["match"], dict) and meta[sid]["match"]["library_version"] == "v1"
    assert meta["S2"]["reason"] == "donor_standin" and meta["S6"]["reason"] == "donor_standin"
    assert not any("embedding_sha_mismatch" in m for m in meta.values())
    assert meta["S4"]["reason"] == "own_voice_failed:no clean prompt"
    assert meta["S5"]["reason"] == "unknown_gender"
    assert meta["S2"]["match"]["kind"] == "standin_migrated" and meta["S6"]["match"]["kind"] == "standin_new"
    assert meta["S4"]["match"]["kind"] == "episode_cameo"

    # standins.json: the TeraTTS entry is migrated, the new person gets a donor; no TeraTTS voice is left
    standins = json.loads((refs / "standins.json").read_text(encoding="utf-8"))
    assert standins["Bob Brown"]["voice"] == meta["S2"]["source_id"]
    assert standins["Bob Brown"]["library_version"] == "v1"
    assert standins["Bob Brown"]["migrated_from"] == "teratts:ru_m5"
    assert standins["Cara"]["voice"] == meta["S6"]["source_id"] and standins["Cara"]["library_version"] == "v1"
    assert set(standins) == {"Bob Brown", "Cara"}  # unnamed speakers get a donor for this episode only
    assert not any(str(v["voice"]).startswith("teratts:") for v in standins.values())

    again, meta_again = _speaker_voices(episode, sample)  # a rerun keeps every voice
    assert again == voices and meta_again["S2"]["match"]["kind"] == "standin_kept"

    # the dubbing script: 0 % TeraTTS, also on the lines that fall back to the voice of a gender
    generic = episode._engine()["voices"]
    records = [{"index": i, "start": i * 5000, "end": i * 5000 + 2000, "text": ["Привет, как дела?"],
                "text_en": ["Hello, how are you doing?"], "speaker": c["id"], "gender": c["gender"]}
               for i, c in enumerate(CARDS, start=1)]
    records.append({**records[0], "index": 7, "start": 35_000, "end": 37_000, "gender": "male",
                    "gender_by_voice": True})  # heard as a man: the male voice, not Amy's
    records.append({**records[0], "index": 8, "start": 40_000, "end": 42_000, "gender": "male",
                    "gender_changed": True})  # corrected by a person
    records.append({**records[0], "index": 9, "start": 45_000, "end": 47_000, "fill": True})
    records.append({**records[0], "index": 10, "start": 50_000, "end": 52_000, "speaker": "S9", "gender": "unknown"})
    (episode.out / "subs.ru.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    dub.main([str(episode.out), "--voices", ",".join(f"{k}={v}" for k, v in generic.items()),
              "--output", "dub.ru.f5.json", "--speaker-voices", str(episode.out / "speaker_voices.f5.json"),
              "--speaker-voice-meta", str(episode.out / "speaker_voices.f5.meta.json"), "--interjections", "keep"])
    script = json.loads((episode.out / "dub.ru.f5.json").read_text(encoding="utf-8"))
    assert len(script) == 10
    assert sum(str(r["voice"]).startswith("teratts:") for r in script) / len(script) == 0.0
    by_line = {r["source_index"]: r for r in script}
    keith = _donor_voice(donors, "m01_keith")
    assert by_line[7]["voice"] == keith
    assert by_line[7]["voice_assignment"] == {"kind": "donor_twin", "source_id": "ref:m01_keith",
                                              "reason": "gender_by_voice"}
    assert by_line[8]["voice_assignment"] == {"kind": "manual", "source_id": keith, "reason": "gender_changed_generic"}
    assert by_line[9]["voice_assignment"] == {"kind": "neutral", "source_id": keith, "reason": "fill_neutral"}
    assert by_line[10]["voice_assignment"] == {"kind": "donor_twin", "source_id": "ref:m01_keith",
                                               "reason": "unknown_gender"}
    assert by_line[4]["voice_assignment"]["reason"] == "own_voice_failed:no clean prompt"
    assert by_line[4]["voice_assignment"]["kind"] == by_line[5]["voice_assignment"]["kind"] == "donor_twin"
    assert by_line[5]["voice_assignment"]["reason"] == "unknown_gender"
    assert by_line[1]["voice_assignment"]["kind"] == "bank" and by_line[3]["voice_assignment"]["kind"] == "own"
    report = json.loads((episode.out / "dub.report.f5.json").read_text(encoding="utf-8"))
    assert report.get("teratts_lines", 0) == 0


def test_teratts_mode_keeps_its_voices_and_files(tmp_path: Path) -> None:
    episode, refs, sample = _season(tmp_path, {"fallback": "teratts"})
    with mock.patch("stt.donor_cast.load_library", side_effect=AssertionError("no donor library in this mode")):
        voices, meta = _speaker_voices(episode, sample)
    assert voices == {"S1": voice_id((refs / "Amy.wav").resolve()), "S2": "teratts:ru_m5",
                      "S6": "teratts:ru_f1+ru_f2", "S3": voice_id(sample)}
    assert list(voices) == ["S1", "S2", "S6", "S3"]  # the file is written in the same order as before
    assert meta == {
        "S1": {"kind": "bank", "source_id": "Amy Adams", "reason": "voice_bank_en"},
        "S2": {"kind": "standin", "source_id": "teratts:ru_m5", "reason": "standin_pool"},
        "S6": {"kind": "standin", "source_id": "teratts:ru_f1+ru_f2", "reason": "standin_pool"},
        "S3": {"kind": "own", "source_id": "S3", "reason": "own_voice_sample"},
        "S4": {"assigned": False, "reason": "own_voice_failed:no clean prompt"},
        "S5": {"assigned": False, "reason": "unknown_gender"}}
    assert (refs / "standins.json").read_text(encoding="utf-8") == json.dumps(
        {"Bob Brown": {"voice": "teratts:ru_m5", "gender": "male", "episode": "e0"},
         "Cara": {"voice": "teratts:ru_f1+ru_f2", "gender": "female", "episode": "e1"}},
        ensure_ascii=False, indent=1) + "\n"


def test_a_pool_may_name_donors_without_donor_mode(tmp_path: Path, donors: Path) -> None:
    episode, _, sample = _season(tmp_path, {"fallback": "teratts", "donors_dir": str(donors)})
    episode.config["voiceover"]["engines"]["f5"]["standin_pool"] = {"female": ["ref:f02_alto"],
                                                                    "male": ["teratts:ru_m5"]}
    voices, meta = _speaker_voices(episode, sample)
    assert voices["S6"] == _donor_voice(donors, "f02_alto") and voices["S2"] == "teratts:ru_m5"
    assert meta["S6"] == {"kind": "donor_twin", "source_id": "ref:f02_alto", "reason": "standin_pool"}


def test_generic_lines_on_a_donor_voice_are_donor_twins(donors: Path, tmp_path: Path) -> None:
    keith = _donor_voice(donors, "m01_keith")
    assert dub.is_donor_voice(keith) and dub.is_donor_voice("ref:m01_keith")
    other = make_library(tmp_path / "my voices")  # a library kept under another name is found by its manifest
    assert dub.is_donor_voice(voice_id(other / "m02_low.wav"))
    assert not dub.is_donor_voice(56) and not dub.is_donor_voice("teratts:ru_m5")
    assert not dub.is_donor_voice(voice_id(_clip(tmp_path / "plain.wav")))
    assert dub.generic_voice_assignment(keith, "no_speaker_voice") == {
        "kind": "donor_twin", "source_id": "ref:m01_keith", "reason": "no_speaker_voice"}
    assert dub.generic_voice_assignment("ref:m02_low", "gender_by_voice")["source_id"] == "ref:m02_low"
    assert dub.generic_voice_assignment("teratts:ru_m5", "unknown_gender") == {
        "kind": "generic", "source_id": "teratts:ru_m5", "reason": "unknown_gender"}
    assert dub.generic_voice_assignment(56, "gender_by_voice") == {
        "kind": "generic", "source_id": "56", "reason": "gender_by_voice"}


# ---------------------------------------------------------------------------------------------- shout layer


def _skipped(index: int, start: int, text: str, gender: str = "male") -> dict[str, Any]:
    return {"index": index, "start": start, "end": start + 400, "speaker": f"S{index}", "gender": gender,
            "text_en": "Go!", "text": [text], "reason": "interjection over another speaker"}


def _crowd_folder(folder: Path, engine_cfg: dict[str, Any], voices: dict[str, Any],
                  monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """An episode folder ready for ``crowd.build``; returns the list the engine settings are recorded into."""
    folder.mkdir(parents=True, exist_ok=True)
    report = {"engine": "f5", "voices": voices,
              "skipped": [_skipped(1, 1000, "Вперёд!"), _skipped(2, 9000, "Давай, давай!", "female")]}
    (folder / "dub.report.f5.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    (folder / "voiceover.f5.config.json").write_text(
        json.dumps({"engine": engine_cfg, "export": {"sample_rate": 100}}), encoding="utf-8")
    (folder / "voiceover.f5").mkdir(exist_ok=True)
    (folder / "voiceover.f5" / "calibration.json").write_text(json.dumps({"calibration": {"rate": 1.0}}),
                                                              encoding="utf-8")
    seen: list[dict[str, Any]] = []

    class Engine:
        def prepare(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return items

        def synthesize_many(self, prepared: list[dict[str, Any]], cache: Path, workers: int) -> list[SynthResult]:
            return [SynthResult(i["cue_id"], str(folder / "x.wav"), "", 1.0, 1.0, 0, 0) for i in prepared]

    def build_engine(cfg: dict[str, Any]) -> Engine:
        seen.append(cfg)
        return Engine()

    monkeypatch.setattr("voiceover.engine.build_engine", build_engine)
    monkeypatch.setattr("voiceover.render.stretch_clip", lambda path, rate, sr: np.ones(50, dtype=np.float32))
    monkeypatch.setattr(crowd.sf, "info", lambda path: type("I", (), {"duration": 30.0})())
    return seen


@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("episode_voices", ["donor", "teratts"])
def test_native_shouts_use_only_donor_voices(tmp_path: Path, donors: Path, monkeypatch: pytest.MonkeyPatch,
                                             count: int, episode_voices: str) -> None:
    keith, kimmi = _donor_voice(donors, "m01_keith"), _donor_voice(donors, "f01_kimmi")
    if episode_voices == "donor":  # the speech runs with fallback: "donor"
        engine_cfg: dict[str, Any] = {"voice": keith, "strict_native": True}
        voices: dict[str, Any] = {"female": kimmi, "male": "ref:m01_keith"}
    else:  # the speech still has TeraTTS: its settings and voices must not reach the shouts
        engine_cfg = {"voice": "teratts:ru_m5", "teratts": {"voice": "ru_m5"}}
        voices = {"female": "teratts:ru_f1+ru_f2", "male": "teratts:ru_m5"}
    seen = _crowd_folder(tmp_path / "ep", engine_cfg, voices, monkeypatch)
    groups, _, _ = crowd.build(tmp_path / "ep", "f5", count, solo=True, f5_native=True, donors_dir=donors)
    library = {_donor_voice(donors, d) for ids in DONOR_IDS.values() for d in ids}
    assert len(groups) == 2
    for group in groups:
        assert len(group["voices"]) == count == len(set(group["voices"]))
        assert set(group["voices"]) <= library
        assert all(a["kind"] == "donor_twin" and a["reason"] == "crowd_donor_native"
                   for a in group["voice_assignments"])
        assert group["voice_assignment"] == group["voice_assignments"][0]
    assert groups[0]["voices"][0] == keith and groups[1]["voices"][0] == kimmi  # the group's gender leads
    cfg = seen[0]
    assert cfg["strict_native"] is True and "teratts" not in cfg and cfg["donors_dir"] == str(donors)
    assert cfg["voice"] == keith and cfg["base_rate"] == 1.0
    assert "teratts" not in json.dumps([groups, cfg], ensure_ascii=False, default=str)

    pool = crowd.voice_pool("f5", voices, f5_native=True, donors_dir=donors, count=count)
    assert all(len(v) == 3 and set(v) <= library for v in pool.values())
    assert pool["male"][0] == keith and pool["female"][0] == kimmi
    assert {Path(clip_path(str(v))).name[0] for v in pool["male"]} == {"m"}
    assert {Path(clip_path(str(v))).name[0] for v in pool["female"]} == {"f"}


def test_legacy_shouts_survive_a_donor_episode(tmp_path: Path, donors: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    keith = _donor_voice(donors, "m01_keith")
    episode_cfg = {"voice": keith, "strict_native": True, "donors_dir": str(donors)}
    seen = _crowd_folder(tmp_path / "ep", episode_cfg, {"female": _donor_voice(donors, "f01_kimmi"), "male": keith},
                         monkeypatch)
    legacy = {"female": "teratts:ru_f1+ru_f2", "male": "teratts:ru_m5", "unknown": "teratts:ru_m5"}
    monkeypatch.setattr(crowd, "_legacy_teratts_settings", lambda: {"voice": "ru_m5", "device": "cpu"})
    groups, _, _ = crowd.build(tmp_path / "ep", "f5", 1, solo=True, generic_voices=legacy)
    assert [g["voices"] for g in groups] == [["teratts:ru_m5"], ["teratts:ru_f1+ru_f2"]]
    assert groups[0]["voice_assignment"] == {"kind": "generic", "source_id": "teratts:ru_m5",
                                             "reason": "crowd_teratts_fallback"}
    cfg = seen[0]
    assert cfg["strict_native"] is False and cfg["teratts"] == {"voice": "ru_m5", "device": "cpu"}
    assert cfg["voice"] == keith

    engine = F5Engine({**cfg, "python": _python(tmp_path), "trim": {"pauses_enabled": False}})  # the real engine
    assert not engine.strict_native

    class FakeTera:
        def synthesize_many(self, rows: list[PreparedText], cache_dir: Path) -> list[SynthResult]:
            return [SynthResult(row.cue_id, f"/tera/{row.cue_id}.wav", "", 1.0, 1.0, 0, 0) for row in rows]

    monkeypatch.setattr(engine, "_teratts_engine", lambda: FakeTera())
    done = engine.synthesize_many([PreparedText("c1", "a", "Вперёд!", "ok", voice="teratts:ru_m5")], tmp_path / "c")
    assert [(r.synth_backend, r.synth_voice) for r in done] == [("teratts", "ru_m5")]

    # an episode that never was strict is passed on exactly as it is
    plain = {"voice": "teratts:ru_m5", "teratts": {"voice": "ru_m5"}, "base_rate": 1.0}
    assert crowd.f5_engine_config(plain, ["teratts:ru_m5"], {}) == plain
    assert crowd.f5_engine_config({"base_rate": 1.0}, ["teratts:ru_m1"], {}) == {"base_rate": 1.0}
    assert crowd.voice_pool("f5", {"female": "teratts:ru_f1", "male": "teratts:ru_m5"}) == {
        "female": ["teratts:ru_f1", "teratts:ru_f2"], "male": ["teratts:ru_m5", "teratts:ru_m1"]}
    assert crowd.crowd_voice_assignment("teratts:ru_m5")["reason"] == "crowd_teratts_fallback"


def _mix_argv(tmp_path: Path, f5: dict[str, Any], crowd_cfg: dict[str, Any],
              engine_voices: dict[str, Any]) -> list[str]:
    """The arguments ``Episode.mix`` gives the shout layer."""
    from stt import mix as mixer
    from stt.episode_media import MediaMixin

    episode = MediaMixin()
    episode.out, episode.media, episode.vo_dir = tmp_path, tmp_path / "ep.mkv", tmp_path / "voiceover.f5"
    episode.engine = "f5"
    episode.args = argparse.Namespace(start=0, duration=None)
    episode.config = {"mix": {"duck_db": 12, "duck": "all", "keep_wav": True}, "crowd": {"enabled": True, **crowd_cfg},
                      "voiceover": {"engines": {"f5": f5, "teratts": {"voices": {"female": "ru_f1+ru_f2",
                                                                                 "male": "ru_m5"}}}}}
    episode.episode_minutes = lambda: 1  # type: ignore[method-assign]
    episode.on_screen = lambda: {"voice": "text", "neutral_gender": "male"}  # type: ignore[attr-defined]
    episode._engine = lambda: {"voices": engine_voices}  # type: ignore[attr-defined]
    episode.track = lambda engine: tmp_path / "track.m4a"  # type: ignore[attr-defined]
    with mock.patch.object(episode, "widened_track", side_effect=lambda p: p), \
            mock.patch("stt.episode_media.gpu_budget.wait_for_mix_ram"), \
            mock.patch.object(mixer, "encode_track"), mock.patch.object(mixer, "main"), \
            mock.patch("stt.crowd.main") as crowd_main:
        episode.mix()
    return list(crowd_main.call_args.args[0])


def test_mix_passes_the_shout_voices_of_the_mode(tmp_path: Path, donors: Path) -> None:
    donor_voices = {"female": _donor_voice(donors, "f01_kimmi"), "male": _donor_voice(donors, "m01_keith")}
    tera_voices = {"female": "teratts:ru_f1+ru_f2", "male": "teratts:ru_m5"}
    auto = {"female": "auto", "male": "auto"}

    argv = _mix_argv(tmp_path, {"voices": auto, "fallback": "teratts"}, {}, tera_voices)  # as before
    assert "--f5-native" not in argv and "--donors-dir" not in argv
    assert argv[argv.index("--generic-voices") + 1] == "female=teratts:ru_f1+ru_f2,male=teratts:ru_m5"
    assert argv == [str(tmp_path), "--engine", "f5", "--voices", "1", "--neutral-gender", "male",
                    "--generic-voices", "female=teratts:ru_f1+ru_f2,male=teratts:ru_m5", "--solo"]

    # donor speech, shouts not yet approved: the layer keeps its TeraTTS voices
    argv = _mix_argv(tmp_path, {"voices": auto, "fallback": "donor"}, {"f5_native": False}, donor_voices)
    assert "--f5-native" not in argv
    assert argv[argv.index("--generic-voices") + 1] == "female=teratts:ru_f1+ru_f2,male=teratts:ru_m5"

    argv = _mix_argv(tmp_path, {"voices": auto, "fallback": "donor"}, {"f5_native": True}, donor_voices)
    assert "--f5-native" in argv and "--donors-dir" not in argv
    assert argv[argv.index("--generic-voices") + 1] == ",".join(f"{k}={v}" for k, v in donor_voices.items())
    assert "teratts" not in " ".join(argv)

    argv = _mix_argv(tmp_path, {"voices": auto, "fallback": "donor", "donors_dir": str(donors)},
                     {"f5_native": True}, donor_voices)
    assert argv[argv.index("--donors-dir") + 1] == str(donors)


def test_crowd_cli_passes_the_native_flags(tmp_path: Path, donors: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def build(folder: Path, engine: str, count: int, **kwargs: Any) -> tuple[list[Any], np.ndarray, int]:
        calls.append(kwargs)
        return [], np.zeros(10, dtype=np.float32), 100

    monkeypatch.setattr(crowd, "build", build)
    crowd.main([str(tmp_path), "--engine", "f5"])
    crowd.main([str(tmp_path), "--engine", "f5", "--f5-native", "--donors-dir", str(donors)])
    assert (calls[0]["f5_native"], calls[0]["donors_dir"]) == (False, None)
    assert (calls[1]["f5_native"], calls[1]["donors_dir"]) == (True, donors)


# ---------------------------------------------------------------------------------------------- line preview


def test_line_preview_resolves_donor_voices(tmp_path: Path, donors: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ui import line_preview as lp

    season = {"voiceover": {"engines": {"f5": {"voices": {"female": "auto", "male": "ref:m02_low"},
                                               "fallback": "donor", "donors_dir": str(donors), "nfe": 32},
                                        "vosk": {"voices": {"female": 49, "male": 56}}}}}
    monkeypatch.setattr(lp, "_season_config", lambda: season)
    folder = tmp_path / "season" / "e1"
    folder.mkdir(parents=True)
    kimmi, low, keith = (_donor_voice(donors, d) for d in ("f01_kimmi", "m02_low", "m01_keith"))

    # no script yet: the generic voices are the library's, never a Vosk sentence or TeraTTS
    assert lp.resolve_voice(folder, "f5", 1, None, "female") == (kimmi, "общий женский голос")
    assert lp.resolve_voice(folder, "f5", 1, None, "male") == (low, "общий мужской голос")
    # a speaker whose voice is written as a donor name
    (folder / "speaker_voices.f5.json").write_text(json.dumps({"S1": "ref:m03_high"}), encoding="utf-8")
    (folder / "speakers.json").write_text(json.dumps([{"id": "S1", "gender": "male"}]), encoding="utf-8")
    assert lp.resolve_voice(folder, "f5", 1, "S1", "male") == (_donor_voice(donors, "m03_high"),
                                                               "свой голос говорящего")

    config, _ = lp.episode_config(folder, "f5")
    engine = config["engine"]
    assert engine["strict_native"] is True and engine["voice"] == keith and engine["donors_dir"] == str(donors)
    assert engine["name"] == "f5" and "fallback" not in engine and "teratts" not in engine

    # the preview is remembered by the clip's content, also for a voice named ref:<donor_id>
    keys = [lp._key(config, "Привет.", voice) for voice in ("ref:f01_kimmi", kimmi)]
    assert lp._voice_fingerprint("ref:f01_kimmi", donors)[1:] == lp._voice_fingerprint(kimmi)[1:]
    assert len(lp._voice_fingerprint("ref:f01_kimmi", donors)) == 3
    assert lp._voice_fingerprint("ref:nobody", donors) == ["ref:nobody"]
    _clip(donors / "f01_kimmi.wav", 233.0)  # the donor's clip is replaced
    assert [lp._key(config, "Привет.", voice) for voice in ("ref:f01_kimmi", kimmi)] != keys
    assert lp._key(config, "Привет.", "ref:f01_kimmi") != keys[0]
    (donors / "f01_kimmi.txt").write_text("Другой текст.\n", encoding="utf-8")  # and so is its transcript
    changed = lp._key(config, "Привет.", "ref:f01_kimmi")
    _clip(donors / "f01_kimmi.wav", 233.0)
    assert lp._key(config, "Привет.", "ref:f01_kimmi") != changed

    _clip(donors / "m01_keith.wav", 99.0)  # the engine's default donor: every preview is made again
    assert lp.episode_config(folder, "f5")[0]["engine"]["voice"] != keith


def test_line_preview_keeps_the_old_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ui import line_preview as lp

    season = {"voiceover": {"engines": {"f5": {"voices": {"female": "auto", "male": "auto"}, "fallback": "teratts"},
                                        "vosk": {"voices": {"female": 49, "male": 56}}}}}
    monkeypatch.setattr(lp, "_season_config", lambda: season)
    monkeypatch.setattr("stt.donor_cast.load_library", mock.Mock(side_effect=AssertionError("no library needed")))
    folder = tmp_path / "season" / "e1"
    folder.mkdir(parents=True)
    assert lp.resolve_voice(folder, "f5", 1, None, "male") == (None, "общий мужской голос")
    clip = _clip(_mkdir(tmp_path / "season" / "fallback_voices") / "fallback_male_vosk56.wav")
    assert lp.resolve_voice(folder, "f5", 1, None, "male") == (voice_id(clip), "общий мужской голос")
    engine = lp.episode_config(folder, "f5")[0]["engine"]
    assert "strict_native" not in engine and "donors_dir" not in engine
    assert lp._voice_fingerprint("teratts:ru_m5") == ["teratts:ru_m5"]


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------------------------- config


def test_validate_config() -> None:
    validate_config({})  # a minimal config stays valid
    validate_config({"voiceover": {}, "crowd": {"enabled": True}})
    for mode in ("vosk", "teratts", "donor"):
        validate_config({"voiceover": {"engines": {"f5": {"fallback": mode}}}, "crowd": {"f5_native": mode == "donor"}})
    with pytest.raises(ValueError, match="voiceover.engines.f5.fallback must be one of vosk, teratts, donor"):
        validate_config({"voiceover": {"engines": {"f5": {"fallback": "bogus"}}}})
    with pytest.raises(ValueError, match="crowd.f5_native must be true or false"):
        validate_config({"crowd": {"f5_native": "yes"}})
    with pytest.raises(ValueError, match=r"shows\.Race: voiceover.engines.f5.fallback"):
        validate_config({"shows": {"Race": {"settings": {"voiceover": {"engines": {"f5": {"fallback": "tera"}}}}}}})
    with pytest.raises(ValueError, match=r"presets\.fast: crowd.f5_native"):
        validate_config({"presets": {"fast": {"settings": {"crowd": {"f5_native": 1}}}}})


def test_load_config_validates_and_the_repo_defaults_stay_legacy(tmp_path: Path) -> None:
    repo = load_config(Path(__file__).resolve().parents[1] / "stt_config.json")
    assert repo["crowd"]["f5_native"] is False  # native shouts are opt-in
    assert repo["voiceover"]["engines"]["f5"]["fallback"] in ("teratts", "vosk", "donor")
    base = json.loads((Path(__file__).resolve().parents[1] / "stt_config.json").read_text(encoding="utf-8"))
    assert base["voiceover"]["engines"]["f5"]["fallback"] == "teratts" and base["crowd"]["f5_native"] is False
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"voiceover": {"engines": {"f5": {"fallback": "donor"}}}}), encoding="utf-8")
    assert load_config(path)["voiceover"]["engines"]["f5"]["fallback"] == "donor"
    path.with_name("cfg.local.json").write_text(json.dumps({"crowd": {"f5_native": "true"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="crowd.f5_native"):
        load_config(path)


# ---------------------------------------------------------------------------------------------- review fixes


def _noise(path: Path, rate: int, edge_hz: float | None, seed: int = 0) -> Path:
    from scipy.signal import butter, sosfiltfilt

    x = np.random.default_rng(seed).standard_normal(rate * 2).astype(np.float32) * 0.1
    if edge_hz is not None:
        x = sosfiltfilt(butter(12, edge_hz, fs=rate, output="sos"), x).astype(np.float32)
    sf.write(str(path), x, rate, subtype="PCM_16")
    return path


def test_widen_ignores_donor_clips(tmp_path: Path, donors: Path) -> None:
    from stt import widen

    voices: dict[str, str] = {}
    for n in range(2):  # the show's own clips: an old narrow-band season
        voices[f"S{n}"] = voice_id(_noise(tmp_path / f"show{n}.wav", 24_000, 5200, n))
    for n, donor_id in enumerate(DONOR_IDS["male"]):  # more donors than show clips, all wide-band
        _noise(donors / f"{donor_id}.wav", 24_000, None, 10 + n)
        voices[f"D{n}"] = _donor_voice(donors, donor_id)
    voices["R"] = "ref:f01_kimmi"
    path = tmp_path / "speaker_voices.f5.json"
    path.write_text(json.dumps(voices), encoding="utf-8")
    assert widen.band_edge(*sf.read(str(donors / "m01_keith.wav"), dtype="float32")) > widen.MAX_BAND_HZ
    edge = widen.references_edge(path)
    assert edge is not None and 4800 < edge < widen.MAX_BAND_HZ  # LavaSR stays on for the season

    path.write_text(json.dumps({k: v for k, v in voices.items() if not k.startswith("S")}), encoding="utf-8")
    assert widen.references_edge(path) is None  # donors only: nothing says the show is narrow-band


def test_engine_in_donor_mode_drops_stray_teratts_settings(tmp_path: Path, donors: Path) -> None:
    episode = _episode(tmp_path, {"voices": {"female": "auto", "male": "auto"}, "fallback": "donor",
                                  "donors_dir": str(donors), "teratts": {"voice": "ru_m5"}})
    engine = episode._engine()
    assert "teratts" not in engine and engine["strict_native"] is True


class _Embedder:
    """A fake voice-print model: records how it was made, every piece of audio gets the same print."""

    made: list[tuple[str, str]] = []

    def __init__(self, vector: list[float]) -> None:
        self.vector = np.asarray(vector, dtype=np.float32)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        return self.vector


def _named_season(tmp_path: Path, donors: Path, standins: dict[str, Any] | None = None,
                  cards: list[dict[str, Any]] | None = None) -> tuple[Any, Path]:
    """A donor-mode episode of named people only (S1 has a clip, S2 and S6 need a donor) with an ``audio.wav``."""
    episode, refs, _ = _season(tmp_path, {"fallback": "donor", "donors_dir": str(donors)})
    episode.config["voiceover"]["engines"]["f5"]["own_voice"] = {"enabled": False}
    people = cards if cards is not None else [c for c in CARDS if c["name"]]
    (episode.out / "speakers.json").write_text(json.dumps(people), encoding="utf-8")
    subs = [{"speaker": c["id"], "start": 3000 * i, "end": 3000 * i + 2000, "text": ["x"]}
            for i, c in enumerate(people)]
    (episode.out / "subs.en.json").write_text(json.dumps(subs), encoding="utf-8")
    t = np.arange(16_000 * 10) / 16_000
    sf.write(str(episode.out / "audio.wav"), (0.3 * np.sin(2 * np.pi * 120 * t)).astype(np.float32), 16_000)
    if standins is not None:
        (refs / "standins.json").write_text(json.dumps(standins), encoding="utf-8")
    return episode, refs


def _voices_with_model(episode: Any, vector: list[float] | None = None) -> tuple[dict[str, str], dict[str, Any],
                                                                                 list[tuple[str, str]]]:
    made: list[tuple[str, str]] = []

    def make(name: str, device: str = "cuda") -> _Embedder:
        made.append((name, device))
        return _Embedder(vector or _vec(7))

    with mock.patch("stt.refine_speakers.make_embedder", side_effect=make):
        path = episode._speaker_voices()
    meta = json.loads((episode.out / "speaker_voices.f5.meta.json").read_text(encoding="utf-8"))
    return json.loads(path.read_text(encoding="utf-8")), meta, made


def test_donor_match_runs_on_the_cpu_and_only_when_somebody_needs_it(tmp_path: Path, donors: Path) -> None:
    episode, refs = _named_season(tmp_path, donors)
    with mock.patch("torch.cuda.is_available", return_value=True):  # a video card is there: still the CPU
        voices, meta, made = _voices_with_model(episode, _vec(1))
    assert made == [("resnet293-ft", "cpu")]
    assert voices["S2"] == _donor_voice(donors, "m02_low")  # the print of the speech decides: the closest donor
    assert meta["S2"]["match"]["cos"] == 1.0 and meta["S2"]["reason"] == "donor_standin"
    standins = json.loads((refs / "standins.json").read_text(encoding="utf-8"))
    assert standins["Bob Brown"]["voice"] == "ref:m02_low" and standins["Cara"]["voice"].startswith("ref:f")

    again, meta_again, made = _voices_with_model(episode, _vec(1))  # everybody has a valid donor: no model at all
    assert made == [] and again == voices
    assert {meta_again[s]["match"]["kind"] for s in ("S2", "S6")} == {"standin_kept"}

    # a donor of the other gender, or one the library no longer has, is not a valid stand-in: matched again
    for broken in ("ref:f01_kimmi", "ref:gone"):
        standins["Bob Brown"]["voice"] = broken
        (refs / "standins.json").write_text(json.dumps(standins), encoding="utf-8")
        _, _, made = _voices_with_model(episode, _vec(1))
        assert made == [("resnet293-ft", "cpu")]


def test_donor_match_without_comparable_prints(tmp_path: Path, donors: Path, monkeypatch: pytest.MonkeyPatch,
                                               caplog: pytest.LogCaptureFixture) -> None:
    cards = [dict(c) for c in CARDS if c["name"]]
    cards[0].update(embedding=_vec(0), embedding_model="resnet293-ft")  # Amy's print is the male default donor's
    cards[1].update(embedding=_vec(2), embedding_model="resnet293-ft")
    episode, _ = _named_season(tmp_path, donors, cards=cards)
    seen: list[dict[str, Any]] = []
    real = donor_cast.assign_episode_donors

    def assign(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(donor_cast, "assign_episode_donors", assign)
    monkeypatch.setattr(donor_cast, "active_embedding_sha256", lambda *a, **k: "other-weights")
    with caplog.at_level("WARNING", logger="stt.run"):
        voices, meta, made = _voices_with_model(episode)
    assert made == []  # prints of another space are never compared: the model is not even loaded
    assert "other resnet293-ft weights" in caplog.text
    assert list(seen[0]["hero_embeddings"]) == []
    assert not any("embedding" in card for card in seen[0]["cards"])
    assert all(not np.asarray(f["embedding"]).size for f in seen[0]["speaker_features"].values())
    assert meta["S2"]["embedding_sha_mismatch"] is True and meta["S6"]["embedding_sha_mismatch"] is True
    assert "embedding_sha_mismatch" not in meta["S1"] and "cos" not in meta["S2"]["match"]
    assert voices["S2"] in {_donor_voice(donors, d) for d in DONOR_IDS["male"]}
    assert episode._donor_generic["male"] == _donor_voice(donors, "m01_keith")  # no lead is compared


def test_the_people_getting_a_donor_are_never_leads(tmp_path: Path, donors: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    cards = [dict(c) for c in CARDS if c["name"]]
    # Bob speaks a lot and has no clip: his own print must not keep him away from the donor closest to him
    cards[1].update(embedding=_vec(1), embedding_model="resnet293-ft", speech_s=300.0)
    episode, _ = _named_season(tmp_path, donors, cards=cards)
    (episode.out / "audio.wav").unlink()
    seen: list[tuple[list[str], dict[str, Any]]] = []
    real = donor_cast.collect_hero_embeddings

    @functools.wraps(real)
    def heroes(cards_: Any, voices: Any, **kwargs: Any) -> Any:
        seen.append(([str(c["id"]) for c in cards_], kwargs))
        return real(cards_, voices, **kwargs)

    monkeypatch.setattr(donor_cast, "collect_hero_embeddings", heroes)
    voices, meta, made = _voices_with_model(episode)
    assert made == []  # no audio.wav: the cards' values
    assert seen[0][0] == ["S1"] and seen[0][1]["exclude_speakers"] == {"S2", "S6"}
    assert voices["S2"] == _donor_voice(donors, "m02_low") and meta["S2"]["match"]["max_hero_cos"] < 0.5


def test_standins_of_another_episode_survive(tmp_path: Path, donors: Path) -> None:
    episode, refs, sample = _season(tmp_path, {"fallback": "donor", "donors_dir": str(donors)})
    other = {"voice": "ref:m03_high", "gender": "male", "episode": "e7", "library_version": "v1"}

    def voices_of(folder: Path, speakers: list[str], config: dict[str, Any], reasons: dict[str, str] | None = None,
                  **_: Any) -> dict[str, Path]:
        # another episode of the season saves its own person while this one is still picking voices
        current = json.loads((refs / "standins.json").read_text(encoding="utf-8"))
        (refs / "standins.json").write_text(json.dumps({**current, "Zed Zimmer": other}), encoding="utf-8")
        return {"S3": sample}

    lock = mock.MagicMock()
    episode.lock = lock
    with mock.patch("stt.own_voice.build_voices", side_effect=voices_of):
        episode._speaker_voices()
    standins = json.loads((refs / "standins.json").read_text(encoding="utf-8"))
    assert standins["Zed Zimmer"] == other  # not clobbered by this episode's older copy of the file
    assert set(standins) == {"Bob Brown", "Zed Zimmer", "Cara"}
    assert standins["Bob Brown"]["migrated_from"] == "teratts:ru_m5" and standins["Cara"]["voice"].startswith("ref:f")
    lock.__enter__.assert_called_once()  # written under the episode's lock

    from stt.episode_vo import _write_standins

    stamp = (refs / "standins.json").stat().st_mtime_ns
    assert _write_standins(refs / "standins.json", standins, dict(standins)) is False  # nothing new: no write
    assert (refs / "standins.json").stat().st_mtime_ns == stamp
    assert _write_standins(refs / "standins.json", {}, {"New": other}) is True
    assert set(json.loads((refs / "standins.json").read_text(encoding="utf-8"))) == {*standins, "New"}


class _Profile:
    merge_identities = True
    source_lang = "en"
    preserve_non_speech = False

    def __init__(self, key: str = "") -> None:
        self.key = key

    def dub_key(self) -> str:
        return self.key


def _dub_ready(episode: Any, key: str = "") -> Any:
    episode.profile = _Profile(key)
    episode.config["dub"] = {}
    episode.on_screen = lambda: {"voice": "text", "neutral_gender": "male"}
    episode._show_dub_argv = lambda: []
    return episode


def test_dub_gets_default_voices_that_sound_like_no_lead(tmp_path: Path, donors: Path) -> None:
    cards = [dict(c) for c in CARDS if c["name"]]
    cards[0].update(embedding=_vec(0), embedding_model="resnet293-ft")  # Amy (her own clip) sounds like m01_keith
    episode, _ = _named_season(tmp_path, donors, cards=cards)
    (episode.out / "audio.wav").unlink()
    _dub_ready(episode, "k")
    calls: list[list[str]] = []
    with mock.patch.object(dub, "main", side_effect=calls.append):
        episode.dub()
    generic = dub.parse_voices(calls[0][calls[0].index("--voices") + 1])
    low, kimmi, keith = (_donor_voice(donors, d) for d in ("m02_low", "f01_kimmi", "m01_keith"))
    assert episode._engine()["voices"]["male"] == keith  # the library's default: the lead's twin
    # gender_by_voice, fills and corrections avoid the lead
    assert (generic["female"], generic["male"]) == (kimmi, low) and keith not in generic.values()
    assert episode._donor_generic == {"female": kimmi, "male": low}
    assert episode.dub_policy_stamp.read_text(encoding="utf-8") == "k|f5_fallback=donor:v1\n"

    # a voice the settings name is the person's choice: kept
    episode.config["voiceover"]["engines"]["f5"]["voices"] = {"female": "auto", "male": "ref:m01_keith"}
    with mock.patch.object(dub, "main", side_effect=calls.append):
        episode.dub()
    assert dub.parse_voices(calls[1][calls[1].index("--voices") + 1])["male"] == keith


def test_dub_is_made_again_for_the_donor_mode_and_a_new_library(tmp_path: Path, donors: Path) -> None:
    auto = {"female": "auto", "male": "auto"}
    episode = _dub_ready(_episode(tmp_path, {"voices": auto, "fallback": "teratts"}))
    f5 = episode.config["voiceover"]["engines"]["f5"]
    with mock.patch("stt.donor_cast.load_library", side_effect=AssertionError("no library in this mode")):
        assert episode.dub_policy_key() == "" and not episode.dub_policy_changed()  # no stamp = the defaults
        episode.profile = _Profile("subs_first")
        episode.dub_policy_stamp.parent.mkdir(parents=True)
        episode.dub_policy_stamp.write_text("subs_first\n", encoding="utf-8")
        assert not episode.dub_policy_changed()  # an old TeraTTS / Vosk stamp stays valid: nothing is re-voiced
        f5["fallback"] = "vosk"
        assert not episode.dub_policy_changed()
        f5.pop("fallback")
        assert not episode.dub_policy_changed()

    f5.update(fallback="donor", donors_dir=str(donors))
    assert episode.dub_policy_key() == "subs_first|f5_fallback=donor:v1"
    assert episode.dub_policy_changed()  # teratts -> donor
    episode.dub_policy_stamp.write_text(episode.dub_policy_key() + "\n", encoding="utf-8")
    assert not episode.dub_policy_changed()
    make_library(donors, version="v2")  # the library was rebuilt
    assert episode.dub_policy_changed() and episode.dub_policy_key().endswith("donor:v2")
    episode.dub_policy_stamp.write_text(episode.dub_policy_key() + "\n", encoding="utf-8")
    f5["fallback"] = "teratts"
    assert episode.dub_policy_changed()  # and back
    f5.update(fallback="donor", donors_dir=str(tmp_path / "missing"))
    assert episode.dub_policy_key() == "subs_first|f5_fallback=donor:missing"  # the dub stage reports the library

    episode.engine = "vosk"  # the other engines never look at the ESpeech fallback
    assert episode.dub_policy_key() == "subs_first"


def test_donor_ids_come_from_the_manifest_and_are_never_remembered(tmp_path: Path, donors: Path) -> None:
    manifest = json.loads((donors / donor_cast.MANIFEST_NAME).read_text(encoding="utf-8"))
    manifest["donors"][0]["wav"] = "clip_0001.wav"  # the clip's file name is not the donor's id
    (donors / "m01_keith.wav").rename(donors / "clip_0001.wav")
    (donors / "m01_keith.txt").rename(donors / "clip_0001.txt")
    (donors / donor_cast.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    renamed = voice_id(donors / "clip_0001.wav")
    assert dub.donor_source_id(renamed) == "ref:m01_keith"
    assert dub.generic_voice_assignment(renamed, "gender_by_voice")["source_id"] == "ref:m01_keith"
    assert crowd.crowd_voice_assignment(renamed, f5_native=True) == {
        "kind": "donor_twin", "source_id": "ref:m01_keith", "reason": "crowd_donor_native"}
    assert dub.donor_source_id(voice_id(_clip(donors / "extra.wav"))) == "ref:extra"  # not in the manifest: its name

    late = tmp_path / "late library"  # a library built while the UI is open is seen at once
    late.mkdir()
    voice = voice_id(_clip(late / "m01_keith.wav"))
    assert not dub.is_donor_voice(voice)
    make_library(late)
    assert dub.is_donor_voice(voice_id(late / "m01_keith.wav"))
    (late / donor_cast.MANIFEST_NAME).unlink()
    assert not dub.is_donor_voice(voice_id(late / "m01_keith.wav"))


def test_native_shouts_replace_a_vosk_default_and_bad_dub_voices(tmp_path: Path, donors: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    keith, kimmi, low = (_donor_voice(donors, d) for d in ("m01_keith", "f01_kimmi", "m02_low"))
    vosk_clip = voice_id(_clip(_mkdir(tmp_path / "fallback_voices") / "fallback_male_vosk56.wav"))
    # an episode voiced before the donor mode: a cloned Vosk sentence is its default voice
    seen = _crowd_folder(tmp_path / "ep", {"voice": vosk_clip, "fallback": "teratts"},
                         {"female": keith, "male": str(donors / "deleted.wav") + "#0123"}, monkeypatch)
    groups, _, _ = crowd.build(tmp_path / "ep", "f5", 1, solo=True, f5_native=True, donors_dir=donors)
    cfg = seen[0]
    assert cfg["voice"] == keith and cfg["strict_native"] is True and "fallback" not in cfg
    # the dub's voices were a man for the women and a clip that is gone: the library's own defaults lead
    assert [g["voices"] for g in groups] == [[keith], [kimmi]]
    assert [g["voice_assignment"]["source_id"] for g in groups] == ["ref:m01_keith", "ref:f01_kimmi"]
    assert all("/" not in a["source_id"] and "#" not in a["source_id"]
               for g in groups for a in g["voice_assignments"])

    pool = crowd.native_voice_pool({"female": "ref:m02_low", "male": "ref:nobody"}, 1, donors)
    assert pool["male"][0] == keith and pool["female"][0] == kimmi
    assert low not in pool["female"]
    assert crowd.native_voice_pool({"male": "ref:m02_low", "female": 49}, 1, donors)["male"][0] == low
    (donors / "m02_low.wav").rename(donors / "m02_low.bak")  # a donor whose clip went away after the dub
    lib = donor_cast.load_library(donors)
    assert crowd._native_donor(low, lib, "male") is None and crowd._native_donor("ref:m02_low", lib) is None
    (donors / "m02_low.bak").rename(donors / "m02_low.wav")

    # the episode's own donor voice stays the default; a ref is written out as the clip
    assert crowd.f5_engine_config({"voice": low}, [], pool, f5_native=True, donors_dir=donors)["voice"] == low
    assert crowd.f5_engine_config({"voice": "ref:m02_low"}, [], pool, f5_native=True,
                                  donors_dir=donors)["voice"] == low
    with pytest.raises(ValueError, match="no voice for the native shouts"):
        crowd.f5_engine_config({"voice": vosk_clip}, [], {}, f5_native=True, donors_dir=donors)


def test_native_shouts_keep_away_from_the_leads(tmp_path: Path, donors: Path) -> None:
    folder = _mkdir(tmp_path / "ep")
    keith, low, high = (_donor_voice(donors, d) for d in ("m01_keith", "m02_low", "m03_high"))
    own = voice_id(_clip(tmp_path / "Lead.wav"))
    cards = [{"id": "S1", "name": "Lead", "gender": "male", "embedding": _vec(2), "embedding_model": "resnet293-ft"},
             {"id": "S2", "name": "Guest", "gender": "male", "embedding": _vec(1), "embedding_model": "resnet293-ft"}]
    (folder / "speakers.json").write_text(json.dumps(cards), encoding="utf-8")
    (folder / "speaker_voices.f5.json").write_text(json.dumps({"S1": own, "S2": low}), encoding="utf-8")
    heroes = crowd.lead_embeddings(folder, donors)
    assert len(heroes) == 1 and np.allclose(heroes[0], _vec(2))  # the guest speaks in a donor's voice: not a lead
    assert crowd.native_voice_pool({}, 3, donors)["male"] == [keith, high, low]  # spread in pitch
    pool = crowd.native_voice_pool({}, 3, donors, hero_embeddings=heroes)
    assert pool["male"] == [keith, low, high]  # the lead's twin (m03_high) is the last resort
    assert crowd.lead_embeddings(tmp_path / "nowhere", donors) == []


def test_legacy_shouts_take_the_teratts_settings_of_the_episode(tmp_path: Path, donors: Path,
                                                               monkeypatch: pytest.MonkeyPatch,
                                                               caplog: pytest.LogCaptureFixture) -> None:
    keith = _donor_voice(donors, "m01_keith")
    seen = _crowd_folder(tmp_path / "ep", {"voice": keith, "strict_native": True},
                         {"female": _donor_voice(donors, "f01_kimmi"), "male": keith}, monkeypatch)
    monkeypatch.setattr(crowd, "_legacy_teratts_settings",
                        mock.Mock(side_effect=AssertionError("stt_config.json must not be read")))
    legacy = {"female": "teratts:ru_f9", "male": "teratts:ru_m9"}
    section = {"voices": {"female": "ru_f9", "male": "ru_m9"}, "sample_rate": 44100, "device": "cuda",
               "listen_stress": False}
    crowd.build(tmp_path / "ep", "f5", 1, solo=True, generic_voices=legacy, teratts_config=section)
    assert seen[0]["teratts"] == {"listen_stress": False, "device": "cuda", "voice": "ru_m9"}
    assert seen[0]["strict_native"] is False
    assert crowd.teratts_engine_settings({}) == {"listen_stress": True, "voice": "ru_m5"}

    calls: list[dict[str, Any]] = []

    def build(folder: Path, engine: str, count: int, **kwargs: Any) -> tuple[list[Any], np.ndarray, int]:
        calls.append(kwargs)
        return [], np.zeros(10, dtype=np.float32), 100

    monkeypatch.setattr(crowd, "build", build)
    crowd.main([str(tmp_path / "ep"), "--engine", "f5", "--teratts-config", json.dumps(section)])
    (tmp_path / "tera.json").write_text(json.dumps(section), encoding="utf-8")
    crowd.main([str(tmp_path / "ep"), "--engine", "f5", "--teratts-config", str(tmp_path / "tera.json")])
    crowd.main([str(tmp_path / "ep"), "--engine", "f5"])
    assert [c["teratts_config"] for c in calls] == [section, section, None]

    # the mix passes the settings in effect for the episode and says that TeraTTS still speaks
    auto = {"female": "auto", "male": "auto"}
    with caplog.at_level("WARNING", logger="stt.run"):
        argv = _mix_argv(tmp_path, {"voices": auto, "fallback": "donor"}, {"f5_native": False}, {})
    assert json.loads(argv[argv.index("--teratts-config") + 1]) == {
        "listen_stress": True, "voices": {"female": "ru_f1+ru_f2", "male": "ru_m5"}}
    assert "crowd.f5_native is off" in caplog.text and "TeraTTS" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger="stt.run"):
        for f5, crowd_cfg in (({"voices": auto, "fallback": "donor"}, {"f5_native": True}),
                              ({"voices": auto, "fallback": "teratts"}, {"f5_native": None})):
            assert "--teratts-config" not in _mix_argv(tmp_path, f5, crowd_cfg, {"male": "x"})
    assert "crowd.f5_native" not in caplog.text


def test_mix_gives_the_native_shouts_the_voices_of_the_dub(tmp_path: Path, donors: Path) -> None:
    keith, kimmi, low = (_donor_voice(donors, d) for d in ("m01_keith", "f01_kimmi", "m02_low"))
    report = {"engine": "f5", "voices": {"female": "teratts:ru_f1", "male": low, "unknown": low}}
    (tmp_path / "dub.report.f5.json").write_text(json.dumps(report), encoding="utf-8")
    argv = _mix_argv(tmp_path, {"voices": {"female": "auto", "male": "auto"}, "fallback": "donor"},
                     {"f5_native": True}, {"female": kimmi, "male": keith})
    # the script's hero-safe male donor; a voice of the report that is no donor is not taken
    assert argv[argv.index("--generic-voices") + 1] == f"female={kimmi},male={low}"


def test_line_preview_follows_the_saved_episode_config(tmp_path: Path, donors: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    from ui import line_preview as lp

    custom = make_library(tmp_path / "my voices")  # not the default folder, named in the episode's config only
    season = {"voiceover": {"engines": {"f5": {"voices": {"female": "auto", "male": "auto"}, "fallback": "teratts"},
                                        "vosk": {"voices": {"female": 49, "male": 56}}}}}
    monkeypatch.setattr(lp, "_season_config", lambda: season)
    folder = _mkdir(tmp_path / "season" / "e1")
    assert lp.resolve_voice(folder, "f5", 1, None, "male") == (None, "общий мужской голос")  # TeraTTS mode, no clip
    saved = {"engine": {"name": "f5", "strict_native": True, "donors_dir": str(custom),
                        "voice": voice_id(custom / "m01_keith.wav")}}
    (folder / "voiceover.f5.config.json").write_text(json.dumps(saved), encoding="utf-8")
    assert lp._f5_settings(folder)["fallback"] == "donor" and lp._f5_settings(folder)["donors_dir"] == str(custom)
    assert lp.resolve_voice(folder, "f5", 1, None, "female") == (voice_id(custom / "f01_kimmi.wav"),
                                                                 "общий женский голос")
    (folder / "speaker_voices.f5.json").write_text(json.dumps({"S1": "ref:m03_high"}), encoding="utf-8")
    (folder / "speakers.json").write_text(json.dumps([{"id": "S1", "gender": "male"}]), encoding="utf-8")
    assert lp.resolve_voice(folder, "f5", 1, "S1", "male")[0] == voice_id(custom / "m03_high.wav")

    # the other way round: the setting says donors now, the episode was voiced with TeraTTS
    season["voiceover"]["engines"]["f5"].update(fallback="donor", donors_dir=str(donors))
    other = _mkdir(tmp_path / "season" / "e2")
    (other / "voiceover.f5.config.json").write_text(
        json.dumps({"engine": {"name": "f5", "teratts": {"voice": "ru_m5"}}}), encoding="utf-8")
    assert lp._f5_settings(other)["fallback"] == "teratts" and "donors_dir" not in lp._f5_settings(other)
    assert lp.resolve_voice(other, "f5", 1, None, "male") == (None, "общий мужской голос")
    assert lp.resolve_voice(_mkdir(tmp_path / "season" / "e3"), "f5", 1, None, "male")[0] == _donor_voice(
        donors, "m01_keith")  # not voiced yet: the setting


def test_line_preview_reads_the_settings_of_the_season(tmp_path: Path, donors: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    from ui import line_preview as lp
    from ui import season_settings

    def general() -> dict[str, Any]:
        return {"voiceover": {"engines": {"f5": {"voices": {"female": "auto", "male": "auto"},
                                                 "fallback": "teratts", "donors_dir": str(donors)},
                                          "vosk": {"voices": {"female": 49, "male": 56}}}}}

    monkeypatch.setattr(lp, "_season_config", general)
    monkeypatch.setattr(season_settings, "global_config", lambda *args, **kwargs: general())
    folder = _mkdir(tmp_path / "season" / "e1")
    assert lp.resolve_voice(folder, "f5", 1, None, "male")[0] is None
    (tmp_path / "season" / season_settings.FILE_NAME).write_text(
        json.dumps({"voiceover": {"engines": {"f5": {"fallback": "donor"}}}}), encoding="utf-8")
    assert lp.resolve_voice(folder, "f5", 1, None, "male")[0] == _donor_voice(donors, "m01_keith")
    engine = lp.episode_config(folder, "f5")[0]["engine"]
    assert engine["strict_native"] is True and engine["donors_dir"] == str(donors)


def test_ui_knows_the_donor_mode(tmp_path: Path, donors: Path) -> None:
    from ui import settings, voices

    assert voices._is_standin(_donor_voice(donors, "m01_keith")) and voices._is_standin("ref:m01_keith")
    assert voices._is_standin("teratts:ru_m5") and voices._is_standin("/s/fallback_voices/fallback_male_vosk56.wav#1")
    assert not voices._is_standin(voice_id(_clip(tmp_path / "Amy.wav")))

    setting = next(s for s in settings.SETTINGS if s.path == ("voiceover", "engines", "f5", "fallback"))
    assert set(setting.choices.values()) == {"teratts", "vosk", "donor"}
    label = settings.to_form(setting, "donor")
    assert label is not None and settings.from_form(setting, label) == "donor"

    validate_config({"crowd": {"f5_native": None}})  # an empty value counts as off
    validate_config({"shows": {"Race": {"settings": {"crowd": {"f5_native": None}}}}})


def test_a_donor_episode_is_not_behind_the_season_clips(tmp_path: Path, donors: Path) -> None:
    from ui import voices

    refs, folder = _mkdir(tmp_path / "refs"), _mkdir(tmp_path / "e1")
    (refs / "references.json").write_text("[]", encoding="utf-8")
    (folder / "speakers.json").write_text(json.dumps([{"id": "S2", "name": "Bob Brown", "identity": None}]),
                                          encoding="utf-8")
    (folder / "speaker_voices.f5.json").write_text(json.dumps({"S2": _donor_voice(donors, "m02_low")}),
                                                   encoding="utf-8")
    assert voices.episode_changes(refs, folder) == []  # a donor is kept for the season, no clip "went away"


def test_donor_episode_end_to_end_has_no_teratts(tmp_path: Path, donors: Path) -> None:
    from stt import voice_audit

    episode, refs, sample = _season(tmp_path, {"fallback": "donor", "donors_dir": str(donors)})
    _dub_ready(episode)
    records = [{"index": i, "start": i * 5000, "end": i * 5000 + 2000, "text": ["Привет, как дела?"],
                "text_en": ["Hello, how are you doing?"], "speaker": c["id"], "gender": c["gender"]}
               for i, c in enumerate(CARDS, start=1)]
    records.append({**records[0], "index": 7, "start": 35_000, "end": 37_000, "gender": "male",
                    "gender_by_voice": True})
    records.append({**records[0], "index": 8, "start": 40_000, "end": 42_000, "speaker": "S9", "gender": "unknown"})
    (episode.out / "subs.ru.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    def voices_of(folder: Path, speakers: list[str], config: dict[str, Any], reasons: dict[str, str] | None = None,
                  **_: Any) -> dict[str, Path]:
        assert reasons is not None
        reasons["S4"] = "no clean prompt"
        return {"S3": sample}

    with mock.patch("stt.own_voice.build_voices", side_effect=voices_of):
        episode.dub()  # the real Episode._speaker_voices and the real stt.dub
    script = json.loads((episode.out / "dub.ru.f5.json").read_text(encoding="utf-8"))
    assert len(script) == 8 and not any(str(r["voice"]).startswith("teratts:") for r in script)
    assert "teratts" not in json.dumps(json.loads((episode.out / "speaker_voices.f5.json").read_text("utf-8")))

    report = voice_audit.audit_episode(episode.out, cache_dir=tmp_path / "audit", embedder=lambda audio: np.ones(8),
                                       gender_scorer=lambda prints: np.full(len(prints), 0.5))
    guardrail = report["categories"]["guardrail"]
    assert report["voiced_cues"] == 8 and guardrail["teratts"]["cues"] == 0
    assert report["categories"]["teratts_by_reason"] == {
        name: {"cues": 0, "seconds": 0.0, "share": 0.0} for name in report["categories"]["teratts_by_reason"]}
    assert guardrail["donor_twin"]["cues"] == 6 and guardrail["bank"]["cues"] == 1 and guardrail["own"]["cues"] == 1
    assert guardrail["donor_twin"]["share"] == 0.75 and guardrail["other"]["cues"] == 0
    twins = [row for row in report["cues_detail"] if row["category"] == "donor_twin"]
    assert all(str(row["source_id"]).startswith("ref:") and not row["is_teratts"] for row in twins)
    assert {row["reason"] for row in twins} == {"donor_standin", "own_voice_failed:no clean prompt",
                                                "unknown_gender", "gender_by_voice"}


def test_unknown_gender_cluster_female_cue_does_not_get_male_donor(tmp_path: Path, donors: Path) -> None:
    """An unknown-gender mixed cluster assigned a male speaker donor must still voice female-labeled cues
    with the female fallback donor (and preserve reason='unknown_gender'), both in stt.dub and line_preview."""
    from ui import line_preview

    male_donor = _donor_voice(donors, "m02_low")
    default_male = _donor_voice(donors, "m01_keith")
    default_female = _donor_voice(donors, "f01_kimmi")
    voices = {"female": default_female, "male": default_male, "unknown": default_male}
    speaker_voices = {"S05": male_donor}
    speaker_meta = {"S05": {"kind": "donor_twin", "source_id": "ref:m02_low", "gender": "male",
                            "reason": "unknown_gender"}}
    records = [
        {"index": 1, "start": 1000, "end": 3000, "speaker": "S05", "gender": "female",
         "text": ["Привет."], "text_en": ["Hi."]},
        {"index": 2, "start": 4000, "end": 6000, "speaker": "S05", "gender": "male",
         "text": ["Да."], "text_en": ["Yes."]},
        {"index": 3, "start": 7000, "end": 9000, "speaker": "S05", "gender": "unknown",
         "text": ["Пойдём."], "text_en": ["Let's go."]},
    ]

    voiced, _ = dub.plan(records, voices, interjections="keep", speaker_voices=speaker_voices,
                         speaker_voice_meta=speaker_meta)
    assert [r["voice"] for r in voiced] == [default_female, male_donor, male_donor]
    assert voiced[0]["voice_assignment"] == {"kind": "donor_twin", "source_id": "ref:f01_kimmi",
                                             "reason": "unknown_gender"}
    assert voiced[1]["voice_assignment"] == {"kind": "donor_twin", "source_id": "ref:m02_low",
                                             "reason": "unknown_gender"}
    assert voiced[2]["voice_assignment"] == {"kind": "donor_twin", "source_id": "ref:m02_low",
                                             "reason": "unknown_gender"}

    # Even without speaker_voice_meta, donor gender is read from the library manifest.
    voiced_no_meta, _ = dub.plan(records, voices, interjections="keep", speaker_voices=speaker_voices)
    assert [r["voice"] for r in voiced_no_meta] == [default_female, male_donor, male_donor]

    # UI line preview obeys the same rule for an unknown-gender speaker's female line.
    folder = _mkdir(tmp_path / "ep_preview")
    (folder / "speakers.json").write_text(json.dumps([{"id": "S05", "gender": "unknown"}]), encoding="utf-8")
    (folder / "speaker_voices.f5.json").write_text(json.dumps(speaker_voices), encoding="utf-8")
    (folder / "speaker_voices.f5.meta.json").write_text(json.dumps(speaker_meta), encoding="utf-8")
    (folder / "voiceover.f5.config.json").write_text(
        json.dumps({"engine": {"strict_native": True, "donors_dir": str(donors)}}), encoding="utf-8")
    f_voice, f_label = line_preview.resolve_voice(folder, "f5", 99, "S05", "female")
    m_voice, m_label = line_preview.resolve_voice(folder, "f5", 99, "S05", "male")
    assert f_voice == default_female and "женский" in f_label
    assert m_voice == male_donor and m_label == "свой голос говорящего"
