"""stt.run after its split into stt.stage_runner, stt.episode_vo, stt.episode_media and stt.run_llm: every name stays
reachable through stt.run, and patching stt.run still reaches the moved code."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from stt import episode_media, episode_vo, run, run_llm, stage_runner

# Names other code and tests import from stt.run (module level) and Episode methods they call or patch.
RUN_NAMES = [
    "Background", "CPU_ENGINES", "ENGINE_STAGES", "Episode", "PROGRESS_LOG_LINES", "PROGRESS_POLL_S", "REPO_ROOT",
    "SHARED_STAGES", "STAGES", "SUBSCRIPTION_DOWN", "SubscriptionDown", "VIDEO_SUFFIXES", "_COMPRESS_JOBS",
    "_ONSCREEN_JOBS", "apply_preset", "apply_show", "check_paid_steps", "check_subscription", "dotenv",
    "expand_media", "export_llm_env", "fetch_voice_model", "finished_folder", "lanes", "llm_steps", "load_config",
    "load_json", "lookahead_enabled", "main", "paying_allowed", "prepare_summary", "run_all", "run_lanes",
    "run_season_voices", "save_json", "season_voices_enabled", "season_voices_model", "show_of",
    "subscription_models", "subprocess", "time", "wait_onscreen",
]
EPISODE_METHODS = [
    "_engine", "_execute", "_find_cast", "_host_voices", "_module", "_own_voice_mapping", "_reference_clip",
    "_speaker_voices", "_stress_input_unchanged", "_translate_onscreen", "_try_other_cuts", "_voiceover_config",
    "check", "dub", "finished_video", "llm", "mix", "mux", "mux_when_ready", "needed", "on_screen", "route",
    "route_in", "run", "small_video", "speakers", "start_compression", "start_onscreen", "steps", "stress", "track",
    "transcribe", "translate", "translate_onscreen", "voiceover", "widened_track",
]


@pytest.mark.parametrize("name", RUN_NAMES)
def test_name_is_still_in_stt_run(name: str) -> None:
    assert hasattr(run, name)


@pytest.mark.parametrize("name", EPISODE_METHODS)
def test_episode_still_has_method(name: str) -> None:
    assert callable(getattr(run.Episode, name))


def test_moved_state_is_the_same_object() -> None:
    """The background jobs are shared: what the mixins write is what stt.run (and the tests) read."""
    assert run._COMPRESS_JOBS is episode_media._COMPRESS_JOBS
    assert run._ONSCREEN_JOBS is episode_media._ONSCREEN_JOBS
    assert run.STAGES is stage_runner.STAGES
    assert run.Background is stage_runner.Background
    assert stage_runner.run_module() is run


def test_moved_code_logs_as_stt_run() -> None:
    """The UI and the log readers look for "stt.run" in the log lines."""
    for module in (stage_runner, episode_vo, episode_media, run_llm):
        assert module.log.name == "stt.run"


def test_route_in_is_the_same_on_episode_and_in_run_llm() -> None:
    config = {"llm": {"opencode": ["openai/*"], "router": ["orcarouter", "openrouter"]}}
    for name in ("openai/gpt-6-luna", "anthropic/claude-sonnet-5.5", "orcarouter+openrouter:x/y", "a/b:online"):
        assert run.Episode.route_in(config, name) == run_llm.route_in(config, name)


def test_patched_dotenv_and_repo_root_reach_the_stage_programs(tmp_path: Path) -> None:
    episode = mock.Mock(out=tmp_path, media=Path("ep.mkv"))
    with mock.patch.object(run, "dotenv", return_value={"FROM_DOTENV": "1"}), \
            mock.patch.object(run, "REPO_ROOT", tmp_path), \
            mock.patch.object(run.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as started:
        run.Episode._module(episode, "x", "stt.x", [])
    assert started.call_args.kwargs["env"]["FROM_DOTENV"] == "1"
    assert started.call_args.kwargs["cwd"] == tmp_path


def test_patched_load_json_reaches_the_voiceover_config(tmp_path: Path) -> None:
    episode = run.Episode.__new__(run.Episode)
    episode.out, episode.engine, episode.media = tmp_path, "vosk", Path("ep.mkv")
    episode.config = {"voiceover": {"engines": {"vosk": {"voices": {"male": 1, "female": 2}}}}, "llm": {"model": "m"}}
    base: dict[str, Any] = {"engine": {"model_path": "vosk"}}
    with mock.patch.object(run, "load_json", return_value=base) as loaded:
        path = episode._voiceover_config()
    assert loaded.called and run.load_json(path)["engine"]["name"] == "vosk"


def test_run_lanes_uses_the_episode_of_stt_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[str] = []

    class FakeEpisode:
        def __init__(self, media: Path, out_root: Path, args: argparse.Namespace, config: dict[str, Any],
                     lock: Any = None) -> None:
            self.args = args
            made.append(f"{media.stem}:{args.engine}")

        def run(self) -> None:
            pass

    monkeypatch.setattr(run, "Episode", FakeEpisode)
    run.run_lanes([tmp_path / "e1.mkv"], tmp_path, argparse.Namespace(engine="f5", until="mix", force=None),
                  {"overlap_episodes": False}, ["f5"])
    assert made == ["e1:f5"]


def test_dump_config_help_names_the_layers(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        run.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "base/local/preset/show/cli" in text and "season_settings.json" in text


def test_logger_name_constant() -> None:
    assert logging.getLogger("stt.run") is run.log


def test_speakers_and_line_gender_flag_forwarding(tmp_path: Path) -> None:
    from stt import season_voices, shows, speakers

    (tmp_path / "audio.wav").write_bytes(b"RIFF")

    def make_episode(profile: shows.ShowProfile, lg_cfg: dict[str, Any]) -> run.Episode:
        ep = run.Episode.__new__(run.Episode)
        ep.out, ep.media, ep.profile = tmp_path, Path("ep.mkv"), profile
        ep.config = {"voice_bank": {"enabled": False}, "llm": {"model": "m"}, "line_gender": lg_cfg}
        ep._find_cast = lambda: False  # type: ignore[method-assign]
        ep.nonperson_argv = lambda: []  # type: ignore[method-assign]
        ep._host_speakers = lambda: []  # type: ignore[method-assign]
        return ep

    # 1. Voice-gender reconciliation opt-out for anime/ja/no-merge or speakers.voice_gender_reconcile=false.
    for profile, sp_cfg, expect_opt_out in (
        (shows.ShowProfile(cast_kind="generic", source_lang="en", merge_identities=True), {}, False),
        (shows.ShowProfile(cast_kind="generic", source_lang="en", merge_identities=True),
         {"voice_gender_reconcile": False}, True),
        (shows.ShowProfile(cast_kind="anime", source_lang="en", merge_identities=True), {}, True),
        (shows.ShowProfile(cast_kind="generic", source_lang="ja", merge_identities=True), {}, True),
        (shows.ShowProfile(cast_kind="generic", source_lang="en", merge_identities=False), {}, True),
    ):
        ep = make_episode(profile, {"enabled": True, "own_voice_guard": True})
        ep.config["speakers"] = sp_cfg
        captured: list[list[str]] = []
        with mock.patch.object(season_voices, "restore_first_pass", return_value=False), \
                mock.patch.object(speakers, "main", side_effect=lambda argv: captured.append(list(argv))), \
                mock.patch.object(ep, "run_line_gender"):
            ep.speakers()
        assert ("--no-voice-gender-reconcile" in captured[0]) is expect_opt_out

    # 2. own_voice_guard forwarding in run_line_gender.
    for guard_enabled, expect_flag in ((True, False), (False, True)):
        ep = make_episode(shows.ShowProfile(), {"enabled": True, "override": True, "own_voice_guard": guard_enabled})
        lg_argv: list[list[str]] = []
        with mock.patch.object(ep, "_module", side_effect=lambda _stage, _mod, argv: lg_argv.append(list(argv))):
            ep.run_line_gender()
        assert ("--no-own-voice-guard" in lg_argv[0]) is expect_flag

    # 3. Config defaults, presets.previous pin, and shows.anime pin.
    cfg = run.load_json(run.REPO_ROOT / "stt_config.json")
    assert cfg["line_gender"]["own_voice_guard"] is True
    assert cfg["speakers"]["voice_gender_reconcile"] is True
    assert cfg["presets"]["previous"]["settings"]["line_gender"]["own_voice_guard"] is False
    assert cfg["presets"]["previous"]["settings"]["speakers"]["voice_gender_reconcile"] is False
    assert cfg["shows"]["anime"]["settings"]["speakers"]["voice_gender_reconcile"] is False
