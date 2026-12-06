"""One line heard at once in the editing tab: its own take, and an edited line voiced alone (engines faked)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from tests.fakes import FakeEngine
from ui import line_preview as lp
from ui.tabs import edits

RATE = 16000
JEFF = "/clips/Jeff.wav#aaa"


def _wav(path: Path, seconds: float, value: float = 0.1) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.full(int(RATE * seconds), value, dtype=np.float32), RATE)
    return str(path)


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _episode(tmp_path: Path, *, chosen_rung: int | None = 2) -> Path:
    """Lines 1-3; the script skips line 2, so line 3 is dub index 2 (``source_index`` 3)."""
    folder = tmp_path / "out" / "ep"
    subs = [{"index": n, "start": 1000 * (3 * n - 2), "end": 1000 * (3 * n - 2) + 2000, "duration": 2000,
             "text": [text], "text_en": ["Hi"], "speaker": speaker, "speaker_name": name, "gender": gender,
             "window_ms": 2500}
            for n, text, speaker, name, gender in ((1, "Привет всем.", "S01", "Джефф", "male"),
                                                   (2, "Ага.", "S02", "Джули", "female"),
                                                   (3, "Мы на острове.", "S02", "Джули", "female"))]
    _write(folder / "subs.ru.json", subs)
    _write(folder / "speakers.json", [{"id": "S01", "name": "Jeff", "label_ru": "Джефф", "gender": "male", "cues": 1},
                                      {"id": "S02", "name": "Julie", "label_ru": "Джули", "gender": "female",
                                       "cues": 2},
                                      {"id": "S03", "name": "Ann", "label_ru": "Энн", "gender": "female", "cues": 0}])
    _write(folder / "source.json", {"start": 0.0})
    _wav(folder / "audio.wav", 12.0, 0.0)
    _write(folder / "speaker_voices.f5.json", {"S01": JEFF})
    _write(folder / "dub.ru.f5.json", [
        {**subs[0], "index": 1, "source_index": 1, "voice": JEFF},
        {**subs[2], "index": 2, "source_index": 3, "voice": "/clips/female.wav#fff"}])
    vo = folder / "voiceover.f5"
    _write(vo / "cues.json", {"cues": [{"cue_id": "cue-0", "index": 1}, {"cue_id": "cue-1", "index": 2}]})
    take0 = _wav(tmp_path / "tts" / "line1.wav", 1.5)
    take1 = _wav(tmp_path / "tts" / "line3.wav", 1.2)
    _write(vo / "durations0.json", {"rows": [
        {"unit_id": "unit-0", "cue_ids": ["cue-0"], "path": take0, "error": None},
        {"unit_id": "unit-1", "cue_ids": ["cue-1"], "path": take1, "error": None}]})
    short = _wav(tmp_path / "tts" / "line3.r2.wav", 0.8)
    _write(vo / "durations1.json", {"rows": [{"unit_id": "unit-1", "rung": 2, "path": short}]})
    _write(vo / "schedule1.json", {
        "placements": [{"unit_id": "unit-0", "text_changed": False, "chosen_rung": None},
                       {"unit_id": "unit-1", "text_changed": chosen_rung is not None, "chosen_rung": chosen_rung}],
        "choices": []})
    _write(folder / "voiceover.f5.config.json", {"engine": {"name": "f5", "voice": JEFF}, "policy": {}})
    return folder


def test_line_clip_takes_the_chosen_rung_else_the_first_take(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    assert lp.line_clip(folder, 3, "f5") == tmp_path / "tts" / "line3.r2.wav"  # shortened take the solver chose
    assert lp.line_clip(folder, 1, "f5") == tmp_path / "tts" / "line1.wav"
    assert lp.line_clip(folder, 2, "f5") is None  # not voiced
    assert lp.line_clip(folder, 1, "vosk") is None  # no voice-over of this engine
    (tmp_path / "tts" / "line1.wav").unlink()
    assert lp.line_clip(folder, 1, "f5") is None


def test_line_audio_plays_the_take_without_the_track(tmp_path: Path) -> None:
    folder = _episode(tmp_path, chosen_rung=None)
    assert not (folder / "voiceover.f5" / "export" / "track.wav").exists()
    original, dub, info = edits.line_audio(str(folder.parent), "ep", 3, ["f5"])
    assert original is not None and dub is not None and dub[0] == RATE
    assert len(dub[1]) == int(RATE * 1.2) and "Мы на острове." in info


def test_voice_of_a_line_follows_the_rules_of_the_dub(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    assert lp.resolve_voice(folder, "f5", 3, "S02", "female")[0] == "/clips/female.wav#fff"  # as voiced
    assert lp.resolve_voice(folder, "f5", 3, "S01", "male")[0] == JEFF  # another speaker: their own voice
    # Jeff's line in a female voice: the generic female voice of the script, not Jeff's clip
    voice, note = lp.resolve_voice(folder, "f5", 1, "S01", "female")
    assert voice == "/clips/female.wav#fff" and "общий женский" in note


def test_preview_of_an_unchanged_line_is_its_own_take(tmp_path: Path) -> None:
    folder = _episode(tmp_path)

    def runner(*_: Any, **__: Any) -> Any:
        raise AssertionError("no subprocess for an unchanged line")

    wav, message = lp.preview_line(folder, 1, "Привет  всем.", "S01", "male", "f5", window_ms=2500,
                                   root=tmp_path / "previews", runner=runner)
    assert wav == tmp_path / "tts" / "line1.wav" and "уже звучит" in message and "клип 1.5 с" in message


def test_preview_runs_one_line_in_a_subprocess_once(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    calls: list[list[str]] = []
    made = _wav(tmp_path / "tts" / "edited.wav", 1.0)

    def runner(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        assert kwargs["cwd"] == lp.REPO_ROOT and command[1:3] == ["-m", "ui.line_preview"]
        job = json.loads(Path(command[3]).read_text(encoding="utf-8"))
        assert job["text"] == "Прив+ет, ребята." and job["voice"] == JEFF and job["config"]["engine"]["name"] == "f5"
        Path(job["result"]).write_text(json.dumps({"path": made, "tts_text": "Прив+ет, реб+ята.", "speech_sec": 1.0,
                                                   "cached": False, "error": None}), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    root = tmp_path / "previews"
    wav, message = lp.preview_line(folder, 1, "Прив+ет, ребята.", "S01", "male", "f5", window_ms=2500, root=root,
                                   runner=runner)
    assert wav == Path(made) and "озвучено" in message and "Прив+ет, реб+ята." in message
    assert "клип 1.0 с при окне 2.5 с (влезает)" in message
    wav, message = lp.preview_line(folder, 1, "Прив+ет, ребята.", "S01", "male", "f5", window_ms=2500, root=root,
                                   runner=runner)
    assert wav == Path(made) and "из кэша" in message and len(calls) == 1


def test_preview_failures_are_short_messages(tmp_path: Path) -> None:
    folder = _episode(tmp_path)

    def broken(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, "", "Traceback\n  File x\nRuntimeError: CUDA out of memory")

    wav, message = lp.preview_line(folder, 1, "Новый текст.", "S01", "male", "f5", root=tmp_path / "p", runner=broken)
    assert wav is None and message.endswith("RuntimeError: CUDA out of memory")
    assert lp.preview_line(folder, 1, "  ", "S01", "male", "f5")[0] is None
    assert lp.preview_line(folder, 1, "Текст.", "S01", "male", "piper")[1].startswith("Неизвестный движок")


def test_run_job_voices_through_the_engine_and_the_shared_cache(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    engine = FakeEngine()
    seen: list[dict[str, Any]] = []

    def factory(config: dict[str, Any]) -> FakeEngine:
        seen.append(config)
        return engine

    job = {"config": {"engine": {"name": "fake"}, "policy": {}, "synthesis": {"cache_dir": str(tmp_path / "tts")}},
           "text": "Мы на острове.", "voice": None, "index": 3, "calibration": None,
           "result": str(tmp_path / "job.result.json")}
    first = lp.run_job(job, engine_factory=factory)
    assert first["error"] is None and Path(first["path"]).is_file() and first["speech_sec"] > 0
    assert first["cached"] is False and engine.synthesized == ["preview"] and "base_rate" not in seen[0]


def test_saved_config_is_used_else_one_is_built(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    config, note = lp.episode_config(folder, "f5")
    assert config["engine"]["voice"] == JEFF and "серии" in note
    _write(folder / "stress.json", {"dictionary": {}})
    built, note = lp.episode_config(folder, "vosk")
    assert built["engine"]["name"] == "vosk" and "общие" in note
    assert built["engine"]["normalization"]["stress_dict"] == str((folder / "stress.json").resolve())
    assert "base_syl_per_sec" in built["policy"]


def test_edit_form_saves_time_and_previews(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _episode(tmp_path)
    root = str(folder.parent)
    assert edits.line_form(root, "ep", 1)[0] == "Привет всем."
    assert edits.line_times(root, "ep", 1) == (1.0, 3.0)
    assert "на 3.0 с" in edits.fit_text(root, "ep", 1, "Привет всем.", 1.0, 3.5)  # 2.5 s + 0.5 s extension
    assert "Конец" in edits.fit_text(root, "ep", 1, "Привет всем.", 3.0, 2.0)
    message = edits.save_line(root, "ep", 1, "Привет всем.", "S01: Jeff (male)", "Мужской", False, 1.25, 3.5)
    assert "время" in message
    assert json.loads((folder / "corrections.json").read_text()) == {"1": {"start": 1250, "end": 3500}}
    assert edits.line_times(root, "ep", 1) == (1.25, 3.5)
    assert "Не сохранено" in edits.save_line(root, "ep", 1, "Привет всем.", None, "Мужской", False, 3.0, 2.0)
    assert edits.default_preview_engine(root, "ep") == "ESpeech (голоса героев)"

    asked: dict[str, Any] = {}

    def fake_preview(folder_: Path, index: int, text: str, speaker: str | None, gender: str, engine: str,
                     **kwargs: Any) -> tuple[Path, str]:
        asked.update(index=index, text=text, speaker=speaker, gender=gender, engine=engine, **kwargs)
        return tmp_path / "tts" / "line1.wav", "f5: озвучено за 3 с."

    monkeypatch.setattr(lp, "preview_line", fake_preview)
    audio, status = edits.preview_edit(root, "ep", 1, "Прив+ет!", "S01: Jeff (male)", "Женский", "TeraTTS", 1.25, 3.5)
    assert audio[0] == RATE and "озвучено" in status and "не сохранена" in status
    assert asked == {"index": 1, "text": "Прив+ет!", "speaker": "S01", "gender": "female", "engine": "teratts",
                     "window_ms": 2750}


def test_preview_cache_key_invalidates_on_live_inputs(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    clip = tmp_path / "clips" / "Jeff.wav"
    _wav(clip, 0.5, 0.1)
    clip.with_suffix(".txt").write_text("Привет мир.", encoding="utf-8")
    voice_str = f"{clip}#static"
    stress = folder / "stress.json"
    _write(stress, {"dictionary": {"замок": "зам+ок"}})
    cal = folder / "voiceover.f5" / "calibration.json"
    _write(cal, {"rate": 1.0})
    _write(folder / "speaker_voices.f5.json", {"S01": voice_str})
    dub = json.loads((folder / "dub.ru.f5.json").read_text(encoding="utf-8"))
    dub[0]["voice"] = voice_str
    _write(folder / "dub.ru.f5.json", dub)
    cfg = {"engine": {"name": "f5", "voice": voice_str, "normalization": {"stress_dict": str(stress)}},
           "policy": {"base_syl_per_sec": 5.0}}
    _write(folder / "voiceover.f5.config.json", cfg)

    calls = 0

    def runner(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        job = json.loads(Path(command[3]).read_text(encoding="utf-8"))
        out = _wav(tmp_path / "tts" / f"take_{calls}.wav", 0.9)
        Path(job["result"]).write_text(json.dumps({"path": out, "tts_text": "Н+овый текст.", "speech_sec": 0.9,
                                                   "cached": False, "error": None}), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    root = tmp_path / "previews"
    lp.preview_line(folder, 1, "Новый текст.", "S01", "male", "f5", root=root, runner=runner)
    lp.preview_line(folder, 1, "Новый текст.", "S01", "male", "f5", root=root, runner=runner)
    assert calls == 1  # cached while inputs are unchanged

    _write(stress, {"dictionary": {"замок": "з+амок"}})
    lp.preview_line(folder, 1, "Новый текст.", "S01", "male", "f5", root=root, runner=runner)
    assert calls == 2

    _write(cal, {"rate": 1.15})
    lp.preview_line(folder, 1, "Новый текст.", "S01", "male", "f5", root=root, runner=runner)
    assert calls == 3

    cfg["policy"]["base_syl_per_sec"] = 5.4
    _write(folder / "voiceover.f5.config.json", cfg)
    lp.preview_line(folder, 1, "Новый текст.", "S01", "male", "f5", root=root, runner=runner)
    assert calls == 4

    _wav(clip, 0.5, 0.3)  # same saved voice string, different clip audio
    lp.preview_line(folder, 1, "Новый текст.", "S01", "male", "f5", root=root, runner=runner)
    assert calls == 5

    clip.with_suffix(".txt").write_text("Другой текст образца.", encoding="utf-8")
    lp.preview_line(folder, 1, "Новый текст.", "S01", "male", "f5", root=root, runner=runner)
    assert calls == 6


def test_preview_concurrent_runs_isolate_jobs_and_preserve_index(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import threading

    folder = _episode(tmp_path)
    root = tmp_path / "previews"
    barrier = threading.Barrier(2)
    seen_jobs: list[tuple[str, str]] = []
    lock = threading.Lock()

    def runner(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        job_path = Path(command[3])
        job = json.loads(job_path.read_text(encoding="utf-8"))
        with lock:
            seen_jobs.append((str(job_path), str(job["result"])))
        barrier.wait(timeout=5.0)  # both calls are active at the same time
        tag = "a" if "первый" in job["text"] else "b"
        out = _wav(tmp_path / "tts" / f"conc_{tag}.wav", 0.8)
        Path(job["result"]).write_text(json.dumps({"path": out, "tts_text": job["text"], "speech_sec": 0.8,
                                                   "cached": False, "error": None}), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(lp.preview_line, folder, 1, "Вариант первый.", "S01", "male", "f5", root=root, runner=runner)
        f2 = pool.submit(lp.preview_line, folder, 1, "Вариант второй.", "S01", "male", "f5", root=root, runner=runner)
        wav1, _ = f1.result()
        wav2, _ = f2.result()

    assert wav1 is not None and wav2 is not None and wav1 != wav2
    assert len(seen_jobs) == 2 and seen_jobs[0][0] != seen_jobs[1][0] and seen_jobs[0][1] != seen_jobs[1][1]
    assert list((root / "jobs").iterdir()) == []  # temporary per-run dirs cleaned up
    index = json.loads((root / "index.json").read_text(encoding="utf-8"))
    assert len(index) == 2  # both concurrent writes survived under index.lock

    # same-key concurrent calls also get isolated temp job/result dirs without clobbering each other
    seen_jobs.clear()
    barrier2 = threading.Barrier(2)

    def same_key_runner(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        job_path = Path(command[3])
        job = json.loads(job_path.read_text(encoding="utf-8"))
        with lock:
            seen_jobs.append((str(job_path), str(job["result"])))
        barrier2.wait(timeout=5.0)
        out = _wav(tmp_path / "tts" / "conc_same.wav", 0.7)
        Path(job["result"]).write_text(json.dumps({"path": out, "tts_text": job["text"], "speech_sec": 0.7,
                                                   "cached": False, "error": None}), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    with ThreadPoolExecutor(max_workers=2) as pool:
        s1 = pool.submit(lp.preview_line, folder, 1, "Общий текст.", "S01", "male", "f5", root=root,
                         runner=same_key_runner)
        s2 = pool.submit(lp.preview_line, folder, 1, "Общий текст.", "S01", "male", "f5", root=root,
                         runner=same_key_runner)
        swav1, _ = s1.result()
        swav2, _ = s2.result()

    assert swav1 is not None and swav2 is not None
    assert len(seen_jobs) == 2 and seen_jobs[0][0] != seen_jobs[1][0] and seen_jobs[0][1] != seen_jobs[1][1]
    assert list((root / "jobs").iterdir()) == []


def test_merged_unit_does_not_play_whole_and_slices_member_without_track(tmp_path: Path) -> None:
    folder = _episode(tmp_path, chosen_rung=None)
    vo = folder / "voiceover.f5"
    merged_wav = tmp_path / "tts" / "merged_01.wav"
    merged_wav.parent.mkdir(parents=True, exist_ok=True)
    first_half = np.full(RATE, 0.25, dtype=np.float32)
    second_half = np.full(RATE, 0.75, dtype=np.float32)
    sf.write(str(merged_wav), np.concatenate([first_half, second_half]), RATE)
    _write(vo / "durations0.json", {"rows": [
        {"unit_id": "unit-0", "cue_ids": ["cue-0", "cue-1"], "path": str(merged_wav), "error": None}]})
    _write(vo / "schedule1.json", {
        "placements": [{
            "unit_id": "unit-0", "start_ms": 1000, "end_ms": 3000, "spoken_sec": 2.0,
            "text_changed": False, "chosen_rung": None,
            "members": [
                {"cue_id": "cue-0", "start": 1000, "est_start_ms": 1000, "drift_ms": 0},
                {"cue_id": "cue-1", "start": 7000, "est_start_ms": 2000, "drift_ms": -5000},
            ],
        }],
        "choices": []})

    # line_clip refuses merged multi-cue units so the caller never hears another line glued on
    assert lp.line_clip(folder, 1, "f5") is None
    assert lp.line_clip(folder, 3, "f5") is None

    # without export/track.wav, edits.line_audio slices only the selected line's member span
    _, dub1, _ = edits.line_audio(str(folder.parent), "ep", 1, ["f5"])
    _, dub3, _ = edits.line_audio(str(folder.parent), "ep", 3, ["f5"])
    assert dub1 is not None and dub3 is not None
    assert len(dub1[1]) == RATE and float(np.mean(dub1[1])) == pytest.approx(0.25, abs=1e-3)
    assert len(dub3[1]) == RATE and float(np.mean(dub3[1])) == pytest.approx(0.75, abs=1e-3)

    # when export/track.wav exists, line_audio prefers cutting from the rendered track over the member estimate
    _wav(vo / "export" / "track.wav", 12.0, -0.4)
    _, dub_track, _ = edits.line_audio(str(folder.parent), "ep", 1, ["f5"])
    assert dub_track is not None and float(np.mean(dub_track[1])) == pytest.approx(-0.4, abs=1e-3)


# ---------------------------------------------------------------- per-line voices (cue_voices.f5.json)

MALE = "/clips/male.wav#mmm"
FEMALE = "/clips/female.wav#fff"


def _planned(folder: Path, voices: dict[str, Any], settings: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """The episode's lines as ``stt.dub.plan`` voices them (the dubbing script), by line number: the same files and
    settings the preview reads."""
    from stt import dub

    records, skip, corrected = dub.load_records(folder)
    own = folder / "speaker_voices.f5.json"
    meta = folder / "speaker_voices.f5.meta.json"
    on_screen = settings.get("on_screen") or {}
    voiced, _ = dub.plan(
        records, voices, interjections="keep", skip=skip, corrected=corrected,
        speaker_voices=json.loads(own.read_text(encoding="utf-8")) if own.exists() else None,
        speaker_voice_meta=dub.load_speaker_voice_meta(meta) if meta.exists() else None,
        cue_voices=dub.load_cue_voices(folder / "cue_voices.f5.json",
                                       cues=json.loads((folder / "subs.ru.json").read_text(encoding="utf-8"))),
        on_screen_voice=str(on_screen.get("voice", "text")),
        neutral_gender=str(on_screen.get("neutral_gender", "male")),
        fill_voice=str((settings.get("fill") or {}).get("voice", "neutral")))
    return {int(r["source_index"]): r for r in voiced}


def _cue_episode(tmp_path: Path) -> Path:
    """The episode of `_episode` whose script voices only line 3 (and one more male line on the generic male voice):
    lines 1 (Jeff, his own clip) and 2 (Julie, no clip) are resolved by the rules, not taken from the script."""
    folder = _episode(tmp_path)
    subs = json.loads((folder / "subs.ru.json").read_text(encoding="utf-8"))
    _write(folder / "dub.ru.f5.json", [
        {**subs[2], "index": 1, "source_index": 3, "voice": FEMALE},
        {"index": 2, "source_index": 99, "start": 90000, "end": 91000, "text": ["Да."], "speaker": "S09",
         "gender": "male", "voice": MALE}])
    return folder


def _cues(folder: Path, rows: list[dict[str, Any]], **extra: Any) -> None:
    _write(folder / "cue_voices.f5.json", {"schema": "cue-voices-v1", **extra, "cues": rows})


def _clip(tmp_path: Path, name: str) -> str:
    return _wav(tmp_path / "cue_clips" / f"{name}.ru.wav", 0.5) + "#abc"


def test_line_clone_of_cue_voices_wins_over_the_speaker_voice(tmp_path: Path) -> None:
    folder = _cue_episode(tmp_path)
    assert lp.resolve_voice(folder, "f5", 1, "S01", "male") == (JEFF, "свой голос говорящего")
    assert lp.resolve_voice(folder, "f5", 2, "S02", "female") == (FEMALE, "общий женский голос")
    sub, hero = _clip(tmp_path, "S02@4000"), _clip(tmp_path, "Jeff Probst")
    _cues(folder, [
        {"start": 4000, "end": 6000, "voice": sub, "kind": "subcluster", "source_id": "S02@4000", "gender": "female",
         "speaker": "S02"},
        {"start": 1000, "end": 3000, "voice": hero, "kind": "reassign", "source_id": "Jeff Probst", "gender": "male",
         "speaker": "S01"}])
    voice, note = lp.resolve_voice(folder, "f5", 2, "S02", "female")
    assert voice == sub and "подкластер S02@4000" in note
    voice, note = lp.resolve_voice(folder, "f5", 1, "S01", "male")  # not Jeff's clip of speaker_voices
    assert voice == hero and "героя Jeff Probst" in note and "переназначена" in note
    # the line is found by its time, not by its number: another time has no entry
    _cues(folder, [{"start": 4001, "end": 6000, "voice": sub, "kind": "subcluster", "gender": "female"}])
    assert lp.resolve_voice(folder, "f5", 2, "S02", "female")[0] == FEMALE
    # other engines never read the ESpeech file
    _cues(folder, [{"start": 4000, "end": 6000, "voice": sub, "kind": "subcluster", "gender": "female"}])
    _write(folder / "dub.ru.vosk.json", [{"index": 1, "source_index": 3, "gender": "female", "voice": 49}])
    assert lp.resolve_voice(folder, "vosk", 2, "S02", "female")[0] == 49


def test_donor_twin_of_cue_voices_is_used_only_without_a_speaker_voice(tmp_path: Path) -> None:
    folder = _cue_episode(tmp_path)
    twin = _clip(tmp_path, "donor_f")
    _cues(folder, [  # no "kind": files written before it was added hold donor twins
        {"start": 4000, "end": 6000, "voice": twin, "source_id": "ref:donor_f", "gender": "female", "speaker": "S02"},
        {"start": 1000, "end": 3000, "voice": twin, "kind": "donor_twin", "source_id": "ref:donor_m",
         "gender": "male", "speaker": "S01"}])
    voice, note = lp.resolve_voice(folder, "f5", 2, "S02", "female")
    assert voice == twin and "донор" in note
    assert lp.resolve_voice(folder, "f5", 1, "S01", "male") == (JEFF, "свой голос говорящего")
    # a twin of another gender than the line's is never used
    _cues(folder, [{"start": 4000, "end": 6000, "voice": twin, "kind": "donor_twin", "gender": "male"}])
    assert lp.resolve_voice(folder, "f5", 2, "S02", "female")[0] == FEMALE


def test_stale_cue_voices_and_missing_clips_are_ignored(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    from stt.acoustic import cues_fingerprint

    folder = _cue_episode(tmp_path)
    sub = _clip(tmp_path, "S02@4000")
    row = {"start": 4000, "end": 6000, "voice": sub, "kind": "subcluster", "source_id": "S02@4000", "gender": "female"}
    subs = json.loads((folder / "subs.ru.json").read_text(encoding="utf-8"))
    _cues(folder, [row], cues_sha1=cues_fingerprint(subs))
    assert lp.resolve_voice(folder, "f5", 2, "S02", "female")[0] == sub
    _cues(folder, [row], cues_sha1="0123456789ab")  # made for other lines
    with caplog.at_level("WARNING", logger=lp.log.name):
        assert lp.resolve_voice(folder, "f5", 2, "S02", "female") == (FEMALE, "общий женский голос")
    assert "stale" in caplog.text
    _cues(folder, [row])
    Path(sub.split("#")[0]).unlink()  # the clip was removed since
    assert lp.resolve_voice(folder, "f5", 2, "S02", "female") == (FEMALE, "общий женский голос")
    (folder / "cue_voices.f5.json").write_text("{broken", encoding="utf-8")
    assert lp.resolve_voice(folder, "f5", 2, "S02", "female") == (FEMALE, "общий женский голос")
    _write(folder / "cue_voices.f5.json", {"schema": "cue-voices-v1"})  # no cue list
    assert lp.resolve_voice(folder, "f5", 2, "S02", "female") == (FEMALE, "общий женский голос")


@pytest.mark.parametrize("kind", ["subcluster", "reassign", "donor_twin"])
def test_speaker_or_gender_changed_by_hand_drops_the_line_voice(tmp_path: Path, kind: str) -> None:
    folder = _cue_episode(tmp_path)
    clip = _clip(tmp_path, "line2")
    _cues(folder, [{"start": 4000, "end": 6000, "voice": clip, "kind": kind, "source_id": "X", "gender": "female",
                    "speaker": "S02"}])
    assert lp.resolve_voice(folder, "f5", 2, "S02", "female")[0] == clip
    # another speaker chosen in the form: their voice, not the old speaker's line voice
    assert lp.resolve_voice(folder, "f5", 2, "S01", "male") == (JEFF, "свой голос говорящего")
    # ... a speaker without a voice: the generic one; only the donor picked for this very line stays (as stt.dub
    # does: it was matched to the line's sound, not to the old speaker)
    assert lp.resolve_voice(folder, "f5", 2, "S03", "female") == (
        (clip, "студийный донор, подобранный для этой реплики") if kind == "donor_twin"
        else (FEMALE, "общий женский голос"))
    # another gender chosen in the form: the generic voice of that gender
    assert lp.resolve_voice(folder, "f5", 2, "S02", "male") == (MALE, "общий мужской голос")
    # the same once the gender is saved in corrections.json, even with an entry of the new gender
    _write(folder / "corrections.json", {"2": {"gender": "male"}})
    _cues(folder, [{"start": 4000, "end": 6000, "voice": clip, "kind": kind, "source_id": "X", "gender": "male",
                    "speaker": "S02"}])
    assert lp.resolve_voice(folder, "f5", 2, "S02", "male") == (MALE, "общий мужской голос")


def test_neutral_line_keeps_the_neutral_voice_unless_corrected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _cue_episode(tmp_path)
    subs = json.loads((folder / "subs.ru.json").read_text(encoding="utf-8"))
    subs[1]["fill"] = True
    _write(folder / "subs.ru.json", subs)
    sub = _clip(tmp_path, "S02@4000")
    _cues(folder, [{"start": 4000, "end": 6000, "voice": sub, "kind": "subcluster", "gender": "female"}])
    settings = {"fill": {"voice": "neutral"}, "on_screen": {"voice": "text", "neutral_gender": "male"}}
    monkeypatch.setattr(lp, "_layered_config", lambda _folder: settings)
    voice, note = lp.resolve_voice(folder, "f5", 2, "S02", "female")
    assert voice == MALE and "нейтральный" in note
    settings["fill"]["voice"] = "speaker"  # filled lines are said by their speaker: the line's own clone
    assert lp.resolve_voice(folder, "f5", 2, "S02", "female")[0] == sub
    settings["fill"]["voice"] = "neutral"
    # a person named the speaker: no neutral voice, and no part of the split speaker either (the person decided who
    # speaks); the same voice as the dubbing script gives the line
    _write(folder / "corrections.json", {"2": {"speaker": "S02"}})
    planned = _planned(folder, {"male": MALE, "female": FEMALE, "unknown": MALE}, settings)
    assert lp.resolve_voice(folder, "f5", 2, "S02", "female") == (FEMALE, "общий женский голос")
    assert planned[2]["voice"] == FEMALE and planned[2]["voice_assignment"]["kind"] == "generic"
    (folder / "corrections.json").unlink()
    subs[1].pop("fill")
    subs[1]["on_screen"] = True  # a captioned line
    _write(folder / "subs.ru.json", subs)
    assert lp.resolve_voice(folder, "f5", 2, "S02", "female")[0] == MALE
    assert lp.resolve_voice(folder, "f5", 2, "S01", "male") == (JEFF, "свой голос говорящего")  # speaker changed


def test_preview_says_where_the_voice_came_from(tmp_path: Path) -> None:
    folder = _cue_episode(tmp_path)
    sub = _clip(tmp_path, "S02@4000")
    _cues(folder, [{"start": 4000, "end": 6000, "voice": sub, "kind": "subcluster", "source_id": "S02@4000",
                    "gender": "female"}])
    made = _wav(tmp_path / "tts" / "line2.wav", 0.7)
    voices: list[Any] = []

    def runner(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        job = json.loads(Path(command[3]).read_text(encoding="utf-8"))
        voices.append(job["voice"])
        Path(job["result"]).write_text(json.dumps({"path": made, "tts_text": "Аг+а.", "speech_sec": 0.7,
                                                   "cached": False, "error": None}), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    wav, message = lp.preview_line(folder, 2, "Ага.", "S02", "female", "f5", root=tmp_path / "previews",
                                   runner=runner)
    assert wav == Path(made) and voices == [sub] and "подкластер S02@4000" in message
    # a line played with the voice of the script names where the script took it
    dub = json.loads((folder / "dub.ru.f5.json").read_text(encoding="utf-8"))
    dub[0]["voice_assignment"] = {"kind": "donor_twin", "source_id": "ref:donor_f", "reason": "no_speaker_voice"}
    _write(folder / "dub.ru.f5.json", dub)
    assert lp.resolve_voice(folder, "f5", 3, "S02", "female") == (FEMALE, "голос из озвучки серии: донор")


# ---------------------------------------------------------------- the preview and the dubbing script pick one voice

S09_OWN = "/clips/S09.wav#999"
S15_OWN = "/clips/S15.wav#151"
PARITY_LINES = (  # number, speaker, gender
    (1, "S01", "male"), (2, "S15", "female"), (3, "S15", "female"), (4, "S09", "unknown"), (5, "S09", "unknown"),
    (6, "S15", "unknown"), (7, "S15", "female"), (8, "S02", "female"), (9, "S02", "female"), (10, "S15", "female"))


class Parity:
    """An episode with a split mixed speaker, where ``stt.dub.plan`` (track A) and ``ui.line_preview.resolve_voice``
    (track B) are run on the same files."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from voiceover.engine_f5 import voice_id

        self.tmp_path = tmp_path
        self.folder = tmp_path / "out" / "ep"
        subs = [{"index": n, "start": 3000 * n - 2000, "end": 3000 * n, "duration": 2000, "text": [f"Реплика {n}."],
                 "text_en": [f"Line {n}."], "speaker": speaker, "speaker_name": speaker, "gender": gender,
                 "window_ms": 2500} for n, speaker, gender in PARITY_LINES]
        _write(self.folder / "subs.ru.json", subs)
        _write(self.folder / "speakers.json", [
            {"id": "S01", "name": "Jeff Probst", "gender": "male", "cues": 1},
            {"id": "S02", "name": "Julie", "gender": "female", "cues": 2},
            {"id": "S09", "name": None, "gender": "unknown", "cues": 2},
            {"id": "S15", "name": None, "gender": "female", "cues": 5, "hidden_built": True}])
        _write(self.folder / "speaker_voices.f5.json", {"S01": JEFF, "S09": S09_OWN, "S15": S15_OWN})
        generic = {g: voice_id(_wav(tmp_path / "generic" / f"{g}.wav", 0.5)) for g in ("male", "female")}
        self.voices: dict[str, Any] = {**generic, "unknown": generic["male"]}
        self.settings: dict[str, Any] = {
            "voiceover": {"engines": {"f5": {"voices": {g: v.split("#")[0] for g, v in generic.items()}}}},
            "fill": {"voice": "neutral"}, "on_screen": {"voice": "text", "neutral_gender": "male"}}
        monkeypatch.setattr(lp, "_layered_config", lambda _folder: self.settings)
        self.clips = {name: _clip(tmp_path, name) for name in ("S15@4000", "Jeff Probst", "S09@10000", "Julie",
                                                               "donor_f", "S02@22000", "S02@25250")}
        self.rows: list[dict[str, Any]] = [
            self.row(2, "subcluster", "S15@4000", "male", "S15"),  # a male voice inside the female S15
            self.row(3, "reassign", "Jeff Probst", "male", "S15", hero_speaker="S01"),  # the host inside S15
            self.row(4, "subcluster", "S09@10000", "female", "S09"),  # a female voice inside the unknown S09
            self.row(5, "reassign", "Julie", "female", "S09", hero_speaker="S02"),
            {"start": 16000, "end": 18000, "voice": None, "kind": "tail", "gender": "male", "speaker": "S15",
             "reason": "mixed_cluster_tail"},  # line 6: a voice of S15 too short to clone
            {**self.row(7, "donor_twin", "donor_f", "female", "S15"), "source_id": "ref:donor_f", "tail": True},
            self.row(8, "subcluster", "S02@22000", "female", "S02"),
            # line 9 at the time its correction gives it (the file is made from the corrected lines)
            {**self.row(9, "subcluster", "S02@25250", "female", "S02"), "start": 25250, "end": 27500}]
        _cues(self.folder, self.rows)

    def row(self, line: int, kind: str, clip: str, gender: str, speaker: str, **extra: Any) -> dict[str, Any]:
        return {"start": 3000 * line - 2000, "end": 3000 * line, "voice": self.clips[clip], "kind": kind,
                "source_id": clip, "gender": gender, "speaker": speaker, **extra}

    def planned(self) -> dict[int, dict[str, Any]]:
        return _planned(self.folder, self.voices, self.settings)

    def write_script(self, planned: dict[int, dict[str, Any]]) -> None:
        _write(self.folder / "dub.ru.f5.json", [planned[n] for n in sorted(planned)])

    def previewed(self, line: int) -> Any:
        """The voice of the preview for the line as the form opens it (an unknown gender is shown as male)."""
        from stt.dub import load_records

        record = next(r for r in load_records(self.folder)[0] if r["index"] == line)
        gender = "female" if record.get("gender") == "female" else "male"
        return lp.resolve_voice(self.folder, "f5", line, record.get("speaker"), gender)[0]

    def check(self, lines: tuple[int, ...] = tuple(n for n, _, _ in PARITY_LINES)) -> dict[int, Any]:
        """The voice of every line, the same in the script and in the preview."""
        planned = self.planned()
        voices = {n: planned[n]["voice"] for n in lines}
        assert {n: self.previewed(n) for n in lines} == voices
        return voices


@pytest.fixture
def parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Parity:
    return Parity(tmp_path, monkeypatch)


def test_parity_parts_of_a_split_speaker_of_the_other_gender(parity: Parity) -> None:
    clips, generic = parity.clips, parity.voices
    expected = {
        1: JEFF,  # an ordinary line: the speaker's own voice
        2: clips["S15@4000"],  # the male part of the female S15, not S15's clip
        3: clips["Jeff Probst"],  # the host heard inside S15
        4: clips["S09@10000"],  # the female part of the unknown S09 (the form says "male" for an unknown gender)
        5: clips["Julie"],
        6: generic["male"],  # the tail without a voice: not S15's clip, the generic voice of the gender heard
        7: clips["donor_f"],  # the tail with a donor twin: not S15's clip either
        8: clips["S02@22000"],
        9: generic["female"],  # its row is at another time (see the timing test)
        10: S15_OWN}  # a line of S15 with no row keeps S15's voice
    assert parity.check() == expected  # before the episode is dubbed: every voice comes from the rules
    planned = parity.planned()
    assert [planned[n]["voice_assignment"]["kind"] for n in (2, 3, 4, 5, 6, 7)] == [
        "subcluster", "reassign", "subcluster", "reassign", "generic", "donor_twin"]
    assert planned[6]["voice_assignment"]["reason"] == "mixed_cluster_tail" and planned[6]["gender"] == "unknown"
    parity.write_script(planned)  # dubbed: the lines play with the voices of the script
    assert parity.check() == expected
    assert lp.resolve_voice(parity.folder, "f5", 4, "S09", "male") == (clips["S09@10000"],
                                                                       "голос из озвучки серии: подкластер")


def test_parity_notes_name_the_part_and_the_tail(parity: Parity) -> None:
    folder = parity.folder
    assert "подкластер S15@4000" in lp.resolve_voice(folder, "f5", 2, "S15", "female")[1]
    note = lp.resolve_voice(folder, "f5", 3, "S15", "female")[1]
    assert "героя Jeff Probst" in note and "переназначена" in note
    assert "подкластер S09@10000" in lp.resolve_voice(folder, "f5", 4, "S09", "male")[1]
    note = lp.resolve_voice(folder, "f5", 6, "S15", "male")[1]
    assert note.startswith("общий мужской голос") and "смешанного говорящего" in note
    assert lp.resolve_voice(folder, "f5", 7, "S15", "female")[1] == "студийный донор, подобранный для этой реплики"
    assert lp.resolve_voice(folder, "f5", 10, "S15", "female") == (S15_OWN, "свой голос говорящего")


def test_parity_tail_whose_donor_clip_is_gone_still_takes_the_speaker_voice_away(parity: Parity) -> None:
    Path(parity.clips["donor_f"].split("#")[0]).unlink()
    # the script names the clip whatever is on disk; the preview cannot play it and falls to the generic voice,
    # never back to S15's own clip
    assert parity.previewed(7) == parity.voices["female"]
    Path(parity.clips["S15@4000"].split("#")[0]).unlink()  # a part's clip is gone: the row is dropped
    assert parity.previewed(2) == S15_OWN


def test_parity_saved_speaker_correction_drops_the_part_also_with_an_older_script(parity: Parity) -> None:
    old = parity.planned()
    assert old[8]["voice"] == parity.clips["S02@22000"] and parity.previewed(8) == old[8]["voice"]
    _write(parity.folder / "corrections.json", {"8": {"speaker": "S02"}})  # a person says who speaks
    assert parity.check()[8] == parity.voices["female"]  # not the part's clone: the person decided
    parity.write_script(old)  # a script made before the correction still holds the part's clone
    assert old[8]["voice_assignment"]["kind"] == "subcluster"
    assert parity.check()[8] == parity.voices["female"]
    parity.write_script(parity.planned())  # dubbed again: the script is current, its voice is played
    assert parity.check()[8] == parity.voices["female"]
    assert lp.resolve_voice(parity.folder, "f5", 8, "S02", "female")[1].startswith("голос из озвучки серии")


def test_parity_saved_speaker_and_gender_corrections_on_split_lines(parity: Parity) -> None:
    old = parity.planned()
    _write(parity.folder / "corrections.json", {"2": {"speaker": "S01"}, "3": {"gender": "male"},
                                                "4": {"gender": "female"}, "7": {"speaker": "S15"}})
    expected = {2: JEFF,  # given to the host: his own voice, not the part of S15
                3: parity.voices["male"],  # S15 said to be male here: the generic male voice
                4: S09_OWN,  # the unknown S09 said to be female: S09's voice, not the part
                7: S15_OWN}  # said by a person to be S15: the tail no longer applies, S15's own voice does
    for script in (None, old, "new"):  # not dubbed, an older script, dubbed again
        if script is not None:
            parity.write_script(old if script is old else parity.planned())
        voices = parity.check()
        assert {n: voices[n] for n in expected} == expected, script


def test_parity_form_edits_sound_as_they_will_once_saved(parity: Parity) -> None:
    """A speaker / gender chosen in the form and not saved yet: the voice the script gives after saving it."""
    folder = parity.folder
    cases = [(2, "S01: Jeff Probst (male)", "Женский", "S01", "female"),  # the radio left as it was
             (2, "S15: ? (female)", "Мужской", "S15", "male"),
             (4, "S09: ? (unknown)", "Женский", "S09", "female"),
             (4, "S02: Julie (female)", "Мужской", "S02", "male"),
             (8, "S09: ? (unknown)", "Женский", "S09", "female"),
             (10, "S01: Jeff Probst (male)", "Мужской", "S01", "male")]
    for line, choice, radio, speaker, gender in cases:
        heard = lp.resolve_voice(folder, "f5", line, speaker, gender)[0]
        edits.save_line(str(folder.parent), "ep", line, f"Реплика {line}.", choice, radio, False)
        assert (folder / "corrections.json").exists(), (line, choice, radio)
        assert heard == parity.planned()[line]["voice"], (line, choice, radio)
        (folder / "corrections.json").unlink()


def test_parity_timing_only_correction_keeps_the_part(parity: Parity) -> None:
    _write(parity.folder / "corrections.json", {"9": {"start": 25250, "end": 27500}, "2": {"text": ["Другой текст."]}})
    voices = parity.check()
    assert voices[9] == parity.clips["S02@25250"] and voices[2] == parity.clips["S15@4000"]
    parity.write_script(parity.planned())
    assert parity.check() == voices


def test_generic_voice_is_never_a_line_or_speaker_voice_of_the_script(parity: Parity) -> None:
    folder, clips, generic = parity.folder, parity.clips, parity.voices
    line = {"start": 0, "end": 1, "text": ["Да."], "speaker": "S15", "gender": "female"}
    kinds = {"subcluster": clips["S15@4000"], "reassign": clips["Julie"], "donor_twin": clips["donor_f"],
             "own": "/clips/own.wav#1", "bank": "/clips/bank.wav#1", "standin": "teratts:ru_f1", "host": "ru_f2",
             "manual": "/clips/manual.wav#1", "neutral": "/clips/neutral.wav#1"}
    records = [{**line, "index": n, "voice": voice, "voice_assignment": {"kind": kind, "source_id": "x"}}
               for n, (kind, voice) in enumerate(kinds.items(), start=1) for _ in range(3)]
    assert lp._generic_voice(folder, "f5", "female", records, {}) == generic["female"]  # the setting, none of them
    records.append({**line, "index": 90, "voice": FEMALE, "voice_assignment": {"kind": "generic", "source_id": FEMALE}})
    assert lp._generic_voice(folder, "f5", "female", records, {}) == FEMALE  # one generic line outweighs them all
    # a script that does not say where voices came from: no speaker's voice, no clone
    legacy = [{**line, "index": 1, "voice": "/season/own_voice/S15.ru.wav#1"},
              {**line, "index": 2, "voice": "/season/clips/S15@4000.ru.wav#1"}, {**line, "index": 3, "voice": S15_OWN}]
    assert lp._generic_voice(folder, "f5", "female", legacy, {"S15": S15_OWN}) == generic["female"]
    assert lp._generic_voice(folder, "f5", "female", [*legacy, {**line, "index": 4, "voice": FEMALE}],
                             {"S15": S15_OWN}) == FEMALE
    # the voices the script was made with (its report) come first
    _write(folder / "dub.report.f5.json", {"voices": {"male": MALE, "female": "/clips/safe_f.wav#5", "unknown": MALE}})
    assert lp._generic_voice(folder, "f5", "female", records, {}) == "/clips/safe_f.wav#5"
    assert lp._generic_voice(folder, "f5", "male", records, {}) == MALE
    assert lp._generic_voice(folder, "f5", "female", [], {}) == generic["female"]  # no script: its report is not read


# ---------------------------------------------------------------- gender_by_voice lines resolved by stt.gender_resolve

GBV_LINES = (  # number, speaker, gender (the gender heard: lines 3-6 are flipped by the voice)
    (1, "S01", "male"), (2, "S15", "female"), (3, "S15", "male"), (4, "S02", "male"), (5, "S02", "male"),
    (6, "S15", "male"))


class GbvParity(Parity):
    """An episode whose ``gender_by_voice`` lines were resolved: line 3 kept S15's own voice (``own_retain``), line 4
    is Jeff's (``reassign``), line 5 is nobody's (no row: the generic voice), line 6 kept S15's voice too."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from voiceover.engine_f5 import voice_id

        self.tmp_path = tmp_path
        self.folder = tmp_path / "out" / "ep"
        flipped = {3, 4, 5, 6}
        subs = [{"index": n, "start": 3000 * n - 2000, "end": 3000 * n, "duration": 2000, "text": [f"Реплика {n}."],
                 "text_en": [f"Line {n}."], "speaker": speaker, "speaker_name": speaker, "gender": gender,
                 "window_ms": 2500, **({"gender_by_voice": {"p_female": 0.05, "speaker_gender": "female"}}
                                       if n in flipped else {})} for n, speaker, gender in GBV_LINES]
        _write(self.folder / "subs.ru.json", subs)
        _write(self.folder / "speakers.json", [
            {"id": "S01", "name": "Jeff Probst", "gender": "male", "cues": 1},
            {"id": "S02", "name": "Julie", "gender": "female", "cues": 2},
            {"id": "S15", "name": "Kim", "gender": "female", "cues": 3}])
        self.clips = {name: _clip(tmp_path, name) for name in ("Jeff Probst", "Julie", "Kim")}
        _write(self.folder / "speaker_voices.f5.json", {"S01": self.clips["Jeff Probst"], "S02": self.clips["Julie"],
                                                        "S15": self.clips["Kim"]})
        _write(self.folder / "speaker_voices.f5.meta.json", {
            "S01": {"kind": "bank", "source_id": "Jeff Probst", "reason": "voice_bank_ru"},
            "S02": {"kind": "bank", "source_id": "Julie", "reason": "voice_bank_ru"},
            "S15": {"kind": "bank", "source_id": "Kim", "reason": "voice_bank_ru"}})
        generic = {g: voice_id(_wav(tmp_path / "generic" / f"{g}.wav", 0.5)) for g in ("male", "female")}
        self.voices = {**generic, "unknown": generic["male"]}
        self.settings = {
            "voiceover": {"engines": {"f5": {"voices": {g: v.split("#")[0] for g, v in generic.items()}}}},
            "fill": {"voice": "neutral"}, "on_screen": {"voice": "text", "neutral_gender": "male"}}
        monkeypatch.setattr(lp, "_layered_config", lambda _folder: self.settings)
        retain = {"kind": "own_retain", "own_kind": "bank", "source_id": "Kim", "gender": "female", "speaker": "S15",
                  "reason": "gender_by_voice_own_retain"}
        self.rows = [{"start": 7000, "end": 9000, "voice": self.clips["Kim"], **retain},
                     {"start": 10_000, "end": 12_000, "voice": self.clips["Jeff Probst"], "kind": "reassign",
                      "source_id": "Jeff Probst", "gender": "male", "speaker": "S02",
                      "reason": "gender_by_voice_hero_reclaim", "hero_speaker": "S01"},
                     {"start": 16_000, "end": 18_000, "voice": self.clips["Kim"], **retain}]
        _cues(self.folder, self.rows)

    def check(self, lines: tuple[int, ...] = tuple(n for n, _, _ in GBV_LINES)) -> dict[int, Any]:
        return super().check(lines)


@pytest.fixture
def gbv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GbvParity:
    return GbvParity(tmp_path, monkeypatch)


def test_parity_resolved_gender_by_voice_lines(gbv: GbvParity) -> None:
    clips, generic = gbv.clips, gbv.voices
    expected = {1: clips["Jeff Probst"], 2: clips["Kim"],
                3: clips["Kim"],  # a false flip: Kim's own voice, not the generic male one
                4: clips["Jeff Probst"],  # Jeff heard in Julie's cluster
                5: generic["male"],  # nobody known: as before (a donor twin in donor mode)
                6: clips["Kim"]}
    assert gbv.check() == expected
    planned = gbv.planned()
    assert planned[3]["voice_assignment"] == {"kind": "bank", "source_id": "Kim",
                                              "reason": "gender_by_voice_own_retain", "scope": "line",
                                              "voice_gender": "female"}
    assert planned[4]["voice_assignment"]["kind"] == "reassign"
    assert planned[5]["voice_assignment"] == {"kind": "generic", "source_id": generic["male"],
                                              "reason": "gender_by_voice"}
    gbv.write_script(planned)
    assert gbv.check() == expected
    folder = gbv.folder
    (folder / "dub.ru.f5.json").unlink()
    assert lp.resolve_voice(folder, "f5", 3, "S15", "male") == (
        clips["Kim"], "свой голос говорящего (ложная смена пола отфильтрована)")
    assert lp.resolve_voice(folder, "f5", 4, "S02", "male") == (
        clips["Jeff Probst"], "голос героя Jeff Probst: реплика переназначена по звучанию")


def test_parity_a_saved_correction_wins_over_a_resolved_line(gbv: GbvParity) -> None:
    old = gbv.planned()
    _write(gbv.folder / "corrections.json", {"6": {"gender": "male"}, "4": {"speaker": "S02"}})
    expected = {6: gbv.voices["male"],  # a person says this woman speaks as a man here: the generic male voice
                4: gbv.clips["Julie"]}  # a person says Julie speaks: her own voice, not Jeff's
    for script in (None, old, "new"):  # not dubbed, a script made before the correction, dubbed again
        if script is not None:
            gbv.write_script(old if script is old else gbv.planned())
        voices = gbv.check()
        assert {n: voices[n] for n in expected} == expected, script
        assert voices[3] == gbv.clips["Kim"]  # an untouched line keeps its own_retain voice


def test_a_script_voice_of_a_resolved_line_is_stale_after_a_correction() -> None:
    mine = {"speaker": "S15", "gender": "male", "voice": "/clips/Kim.wav#1",
            "voice_assignment": {"kind": "bank", "source_id": "Kim", "reason": "gender_by_voice_own_retain",
                                 "scope": "line"}}
    record = {"index": 3, "speaker": "S15", "gender": "male"}
    assert lp._script_is_current(mine, record, False, "S15", "male") is True
    assert lp._script_is_current(mine, record, True, "S15", "male") is False  # a person decided since
    hero = {**mine, "voice_assignment": {"kind": "bank", "reason": "gender_by_voice_hero_reclaim"}}
    assert lp._script_is_current(hero, record, True, "S15", "male") is False
    plain = {**mine, "voice_assignment": {"kind": "bank", "reason": "voice_bank_ru"}}
    assert lp._script_is_current(plain, record, True, "S15", "male") is True
