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
