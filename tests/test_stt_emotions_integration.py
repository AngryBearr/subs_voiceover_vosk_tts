"""Emotion integration contracts, with CPU-only stubs for the detector and stage bodies."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import stt
from stt import preflight, run
from stt.runner import ENV_WORKERS, WorkerSpec
from ui import job_view, run_setup


@pytest.fixture
def detector(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Match the sibling API without importing its implementation or model packages."""
    state: dict[str, Any] = {"fresh": False, "checks": [], "calls": [], "events": [], "lock": None,
                             "free": None}
    module = ModuleType("stt.emotions")

    def is_fresh(out: Path, config: dict[str, Any], *, media: Path | None = None) -> bool:
        assert state["lock"] is None or state["lock"].locked()
        assert state["free"] is None or not state["free"].locked()  # the shared-stage lock is never held
        state["checks"].append((out, config, media))
        return bool(state["fresh"])

    def detect_episode(out: Path, config: dict[str, Any], *, media: Path | None = None,
                       force: bool = False, debug: bool = False, log_path: Path | None = None,
                       python: Path | None = None, on_poll: Callable[[], None] | None = None) -> Path:
        assert state["lock"] is None or state["lock"].locked()
        state["calls"].append((out, config, media, log_path))
        state["events"].append("emotions")
        state["fresh"] = True
        return out / "emotions.json"

    module.is_fresh = is_fresh  # type: ignore[attr-defined]
    module.detect_episode = detect_episode  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "stt.emotions", module)
    monkeypatch.setattr(stt, "emotions", module, raising=False)
    return state


def make_episode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, events: list[str], *,
                 engine: str = "f5", until: str = "dub", pending: str | None = "dub",
                 config: dict[str, Any] | None = None, no_emotions: bool = False,
                 lock: Any = None) -> run.Episode:
    args = argparse.Namespace(engine=engine, until=until, force=None, season_glossary=None,
                              no_emotions=no_emotions, show=None)
    episode = run.Episode(tmp_path / "episode.mkv", tmp_path / "work", args,
                          config if config is not None else {"emotions": {"enabled": True}}, lock=lock)
    monkeypatch.setattr(episode, "dub_policy_changed", lambda: False)
    monkeypatch.setattr(episode, "_stress_input_unchanged", lambda: True)
    monkeypatch.setattr(episode, "start_compression", lambda: events.append("compression"))
    monkeypatch.setattr(episode, "write_run_summary", lambda: None)
    # Keep the real steps(), needed(), run(), _execute(), marks and progress lifecycle.
    for stage in run.STAGES:
        def body(stage: str = stage) -> None:
            events.append(stage)
            for output in episode.steps()[stage][1]:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text("[]", encoding="utf-8")

        monkeypatch.setattr(episode, stage, body)
    for stage, (_, outputs, *_) in episode.steps().items():
        if pending is not None and run.STAGES.index(stage) >= run.STAGES.index(pending):
            continue
        for output in outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text("[]", encoding="utf-8")
        episode.stamp(stage).parent.mkdir(parents=True, exist_ok=True)
        episode.stamp(stage).touch()
    return episode


def test_pending_dub_detects_under_lock_before_compression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         detector: dict[str, Any]) -> None:
    shared = threading.Lock()
    episode = make_episode(tmp_path, monkeypatch, detector["events"], lock=shared)
    detector["lock"] = run.emotion_lock(episode.out)
    detector["free"] = shared
    episode.run()
    assert detector["events"] == ["emotions", "compression", "dub"]
    assert detector["calls"] == [(episode.out, episode.config, episode.media, episode.out / "logs/emotions.log")]
    assert not (episode.out / ".stages/emotions").exists()
    timings = json.loads((episode.out / "logs/timings.json").read_text(encoding="utf-8"))
    assert timings["stages"]["emotions"]["runs"] == 1
    assert "engine" not in timings["stages"]["emotions"]
    record = json.loads((episode.out / ".progress/emotions.json").read_text(encoding="utf-8"))
    assert record["state"] == "done" and record["engine"] is None
    assert len(run.STAGES) == 9 and "emotions" not in run.STAGES
    assert episode.forced_from == run.STAGES.index("dub") + 1


@pytest.mark.parametrize("engine", ["vosk", "teratts"])
def test_unconfigured_engines_skip_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                           detector: dict[str, Any], engine: str) -> None:
    episode = make_episode(tmp_path, monkeypatch, detector["events"], engine=engine)
    episode.run()
    assert detector["checks"] == detector["calls"] == []
    assert detector["events"] == ["compression", "dub"]


@pytest.mark.parametrize("until", ["speakers", "translate"])
def test_prepare_and_translate_do_not_detect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                            detector: dict[str, Any], until: str) -> None:
    episode = make_episode(tmp_path, monkeypatch, detector["events"], until=until, pending="transcribe")
    episode.run()
    assert detector["checks"] == detector["calls"] == []
    assert "compression" not in detector["events"]


@pytest.mark.parametrize("pending", [None, "stress", "voiceover"])
def test_existing_dub_archive_is_untouched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         detector: dict[str, Any], pending: str | None) -> None:
    episode = make_episode(tmp_path, monkeypatch, detector["events"], until="mix", pending=pending)
    episode.run()
    assert detector["checks"] == detector["calls"] == []
    assert "compression" not in detector["events"]
    assert "dub" not in detector["events"]


def test_multi_engine_freshness_and_no_stage_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        detector: dict[str, Any], caplog: pytest.LogCaptureFixture) -> None:
    config = {"emotions": {"enabled": True, "engines": ["f5", "teratts"]}}
    lock = threading.Lock()
    first = make_episode(tmp_path, monkeypatch, detector["events"], config=config, lock=lock)
    detector["lock"] = run.emotion_lock(first.out)
    detector["free"] = lock
    first.run()
    second = make_episode(tmp_path, monkeypatch, detector["events"], config=config, engine="teratts", lock=lock)
    assert run.emotion_lock(second.out) is detector["lock"]
    with caplog.at_level(logging.INFO, logger="stt.run"):
        second.run()
    assert len(detector["calls"]) == 1 and len(detector["checks"]) == 2
    assert "[episode] emotions: done earlier" in caplog.text
    archive = make_episode(tmp_path, monkeypatch, detector["events"], config=config, until="mix", pending=None)
    marks = {stage: archive.stamp(stage).stat().st_mtime_ns for stage in run.STAGES}
    forced = archive.forced_from
    detector["fresh"] = False
    detector["lock"] = None
    archive._ensure_emotions()
    assert archive.forced_from == forced
    assert {stage: archive.stamp(stage).stat().st_mtime_ns for stage in run.STAGES} == marks
    for stage in ("dub", "stress", "voiceover"):
        position = run.STAGES.index(stage)
        _, outputs, *inputs = archive.steps()[stage]
        assert not archive.needed(stage, outputs, run.STAGES[position - 1], *inputs)


@pytest.mark.parametrize("preset", ["fast", "previous"])
def test_presets_skip_detection_even_for_f5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                          detector: dict[str, Any], preset: str) -> None:
    shared = json.loads((run.REPO_ROOT / "stt_config.json").read_text(encoding="utf-8"))
    config = run.apply_preset(shared, preset)
    assert config["emotions"] == {**shared["emotions"], "enabled": False}
    episode = make_episode(tmp_path, monkeypatch, detector["events"], config=config)
    episode.run()
    assert detector["checks"] == detector["calls"] == []


def test_cli_opt_out_wins_show_in_preflight_and_episode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      detector: dict[str, Any]) -> None:
    config = {"emotions": {"enabled": True, "min_confidence": 0.7},
              "shows": {"custom": {"settings": {"emotions": {"enabled": True, "seed": 9}}}}}
    seen: list[dict[str, Any]] = []

    def missing(root: Path, cfg: dict[str, Any], engines: list[str], until: str, stages: list[str]) -> list[str]:
        seen.append(cfg)
        assert not preflight.needed_envs(cfg, engines, until, stages).get("emo_det_env")
        assert preflight.missing_emotion_assets(root, cfg, engines, until, stages) is None
        return []

    def lanes(files: list[Path], out: Path, args: argparse.Namespace, cfg: dict[str, Any],
              engines: list[str], **kwargs: Any) -> None:
        episode = run.Episode(files[0], out, args, cfg)
        assert episode.config["emotions"] == {"enabled": False, "min_confidence": 0.7, "seed": 9}
        episode._ensure_emotions()

    monkeypatch.setattr(run, "check_paid_steps", lambda cfg: None)
    monkeypatch.setattr(run, "check_subscription", lambda cfg: True)
    monkeypatch.setattr(run, "season_voices_files", lambda *args: [])
    monkeypatch.setattr(run, "run_lanes", lanes)
    monkeypatch.setattr(preflight, "missing_envs", missing)
    args = argparse.Namespace(engine="f5", until="mix", force=None, show="custom", no_emotions=True,
                              download_voice_model=False, season_voices_only=False, prepare=False,
                              season_glossary=None)
    run.run_all(args, config, [tmp_path / "episode.mkv"], tmp_path / "work")
    assert seen[0]["emotions"] == {"enabled": False, "min_confidence": 0.7, "seed": 9}
    assert config["emotions"]["enabled"] is True
    assert detector["checks"] == detector["calls"] == []


def test_cli_parser_opt_out_and_dump_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"emotions": {"enabled": True, "seed": 5},
                                  "shows": {"custom": {"settings": {"emotions": {"enabled": True}}}}}),
                      encoding="utf-8")
    run.main(["--config", str(config), "--dump-config", "--show", "custom", "--no-emotions"])
    result = json.loads(capsys.readouterr().out)
    assert result["config"]["emotions"] == {"enabled": False, "seed": 5}
    assert result["sources"]["emotions.enabled"] == "cli"
    assert result["sources"]["emotions.seed"] == "base"
    assert not run.emotions_enabled({"emotions": {"enabled": True}}, argparse.Namespace(no_emotions=True))
    assert not run.emotions_enabled({}, argparse.Namespace())
    assert run.emotions_enabled({"emotions": {"enabled": True}}, argparse.Namespace())


def test_ui_and_worker_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert job_view.stage_title("emotions") == "Эмоции"
    assert job_view.STARTED["emotions"] == "начаты"
    assert "emotions" not in job_view.SHARED + job_view.ENGINE_STAGES
    assert ENV_WORKERS["emotions"] == WorkerSpec("emo_det_env", "stt.emotion_worker", "Emotion detector")
    monkeypatch.setattr(run_setup, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_setup, "dotenv", lambda: {})
    monkeypatch.setattr(run_setup.subprocess, "run",
                        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout="", stderr=""))
    python = tmp_path / "emo_det_env/bin/python"
    python.parent.mkdir(parents=True)
    assert run_setup._env_info(tmp_path)["emo_det_env"] is False
    python.touch()
    assert run_setup._env_info(tmp_path)["emo_det_env"] is True


def test_emotion_lock_is_per_episode_and_leaves_shared_stages_free(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    first = run.emotion_lock(tmp_path / "a")
    assert run.emotion_lock(tmp_path / "a" / ".." / "a") is first
    assert run.emotion_lock(tmp_path / "b") is not first
    shared = threading.Lock()
    args = argparse.Namespace(engine="f5", until="dub", force=None, season_glossary=None, no_emotions=False,
                              show=None)
    episode = run.Episode(tmp_path / "episode.mkv", tmp_path / "work", args, {"emotions": {"enabled": True}},
                          lock=shared)
    started, release = threading.Event(), threading.Event()
    module = ModuleType("stt.emotions")
    module.is_fresh = lambda *a, **k: False  # type: ignore[attr-defined]

    def detect_episode(*args: Any, **kwargs: Any) -> Path:
        started.set()
        assert release.wait(5)
        return episode.out / "emotions.json"

    module.detect_episode = detect_episode  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "stt.emotions", module)
    monkeypatch.setattr(stt, "emotions", module, raising=False)
    worker = threading.Thread(target=episode._ensure_emotions)
    worker.start()
    try:
        assert started.wait(5)
        # a Vosk / TeraTTS lane can take the shared-stage lock while F5 detects; a second engine cannot detect
        assert shared.acquire(timeout=1)
        shared.release()
        assert run.emotion_lock(episode.out).locked()
    finally:
        release.set()
        worker.join(5)
    assert not run.emotion_lock(episode.out).locked()


def test_season_voices_only_preflight_needs_no_emotion_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = {"diarizer": "pyannote-community-1", "emotions": {"enabled": True, "engines": ["f5"]}}
    monkeypatch.setattr(run, "REPO_ROOT", tmp_path)  # no environments, no models/voxparadox
    monkeypatch.setattr(run, "check_paid_steps", lambda cfg: None)
    monkeypatch.setattr(run, "check_subscription", lambda cfg: True)
    counted: list[list[Path]] = []
    monkeypatch.setattr(run, "run_season_voices", lambda files, *a, **k: counted.append(list(files)))
    monkeypatch.setattr(run, "run_lanes", lambda *a, **k: pytest.fail("lanes must not run"))
    media = tmp_path / "episode.mkv"

    def make_args(only: bool) -> argparse.Namespace:
        return argparse.Namespace(engine="f5", until="mix", force=None, show=None, no_emotions=False,
                                  download_voice_model=False, season_voices_only=only, prepare=False,
                                  season_glossary=None)

    run.run_all(make_args(True), config, [media], tmp_path / "out")
    assert counted == [[media]]
    with pytest.raises(SystemExit, match="emo_det_env"):  # a full run still needs it
        run.run_all(make_args(False), config, [media], tmp_path / "out")
