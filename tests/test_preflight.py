"""stt.preflight: a run stops at the start when an environment its settings need is missing."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from stt import preflight
from stt.run import REPO_ROOT, STAGES, apply_preset

BASE = {"diarizer": "diarizen-v2", "mix": {"widen": {"enabled": True, "engines": ["f5"]}}}


def _make_env(root: Path, name: str) -> None:
    (root / name / "bin").mkdir(parents=True)
    (root / name / "bin" / "python").write_text("")
    if name == "f5_env":
        site = root / name / "lib" / "python3.12" / "site-packages"
        site.mkdir(parents=True)
        shared_site = root / "subs_env" / "lib" / "python3.12" / "site-packages"
        shared_site.mkdir(parents=True)
        (site / "subs_env.pth").write_text(str(shared_site.resolve()) + "\n", encoding="utf-8")


def test_all_needed_envs_listed() -> None:
    need = preflight.needed_envs(BASE, ["f5", "teratts", "vosk"], "mix", STAGES)
    assert set(need) == {"diarizen_env", "f5_env", "lava_env"}


def test_widen_needs_lava_only_with_its_engine_and_the_mix() -> None:
    assert "lava_env" not in preflight.needed_envs(BASE, ["teratts", "vosk"], "mix", STAGES)
    assert "lava_env" not in preflight.needed_envs(BASE, ["f5"], "speakers", STAGES)  # --prepare
    off = {**BASE, "mix": {"widen": {"enabled": False}}}
    assert "lava_env" not in preflight.needed_envs(off, ["f5"], "mix", STAGES)


def test_russian_samples_need_xvoice_env_in_the_dub_stage_only() -> None:
    ru = {**BASE, "voiceover": {"engines": {"f5": {"reference_language": "ru"}}}}
    assert "xvoice_env" in preflight.needed_envs(ru, ["f5"], "mix", STAGES)
    assert "xvoice_env" not in preflight.needed_envs(ru, ["f5"], "speakers", STAGES)  # --prepare
    assert "xvoice_env" not in preflight.needed_envs(ru, ["teratts"], "mix", STAGES)
    en = {**BASE, "voiceover": {"engines": {"f5": {"reference_language": "en"}}}}
    assert "xvoice_env" not in preflight.needed_envs(en, ["f5"], "mix", STAGES)
    assert "xvoice_env" not in preflight.needed_envs(BASE, ["f5"], "mix", STAGES)


def test_own_voice_needs_xvoice_env_from_the_dub_stage_with_f5_only_when_enabled() -> None:
    on = {**BASE, "voiceover": {"engines": {"f5": {"reference_language": "en", "own_voice": {"enabled": True}}}}}
    assert "xvoice_env" in preflight.needed_envs(on, ["f5"], "mix", STAGES)
    assert "xvoice_env" in preflight.needed_envs(on, ["f5"], "dub", STAGES)
    assert "xvoice_env" not in preflight.needed_envs(on, ["f5"], "speakers", STAGES)  # --prepare
    assert "xvoice_env" not in preflight.needed_envs(on, ["teratts"], "mix", STAGES)
    off = {**BASE, "voiceover": {"engines": {"f5": {"reference_language": "en", "own_voice": {"enabled": False}}}}}
    assert "xvoice_env" not in preflight.needed_envs(off, ["f5"], "mix", STAGES)
    assert "xvoice_env" not in preflight.needed_envs(BASE, ["f5"], "mix", STAGES)


def test_prepare_does_not_need_f5_env() -> None:
    assert "f5_env" not in preflight.needed_envs(BASE, ["f5"], "speakers", STAGES)


def test_pyannote_needs_no_extra_env() -> None:
    need = preflight.needed_envs({"diarizer": "pyannote-community-1"}, ["vosk"], "mix", STAGES)
    assert need == {}


def test_missing_envs_reported(tmp_path: Path) -> None:
    _make_env(tmp_path, "diarizen_env")
    _make_env(tmp_path, "f5_env")
    missing = preflight.missing_envs(tmp_path, BASE, ["f5"], "mix", STAGES)
    assert len(missing) == 1 and missing[0].startswith("lava_env")
    assert "link_shared.sh" in preflight.message(missing)
    _make_env(tmp_path, "lava_env")
    assert preflight.missing_envs(tmp_path, BASE, ["f5"], "mix", STAGES) == []


def test_link_script_lists_the_same_items() -> None:
    script = (REPO_ROOT / "scripts" / "link_shared.sh").read_text(encoding="utf-8")
    items = re.search(r"^ITEMS=\((.*)\)$", script, re.M)
    assert items is not None
    assert tuple(items.group(1).split()) == preflight.SHARED_ITEMS
    assert preflight.SHARED_ITEMS[preflight.SHARED_ITEMS.index("xvoice_env") + 1] == "emo_det_env"
    assert {"AGENTS.local.md", "CLAUDE.local.md"} <= set(preflight.SHARED_ITEMS)


def _run_link_script(checkout: Path, shared: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "SUBS_SHARED": str(shared)}
    return subprocess.run(["bash", str(REPO_ROOT / "scripts" / "link_shared.sh"), str(checkout)],
                          env=env, capture_output=True, text=True, check=False)


def _git_checkout(root: Path) -> Path:
    checkout = root / "checkout"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    return checkout


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None, reason="needs bash and git")
def test_link_script_links_local_agent_memory(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    (shared / "agent_memory").mkdir(parents=True)
    (shared / "agent_memory" / "AGENTS.local.md").write_text("# local\n", encoding="utf-8")
    (shared / "AGENTS.local.md").symlink_to(shared / "agent_memory" / "AGENTS.local.md")
    (shared / "CLAUDE.local.md").write_text("# claude\n", encoding="utf-8")
    checkout = _git_checkout(tmp_path)
    result = _run_link_script(checkout, shared)
    assert result.returncode == 0, result.stderr
    for name in ("AGENTS.local.md", "CLAUDE.local.md"):
        assert (checkout / name).is_symlink()
        assert os.readlink(checkout / name) == str(shared.resolve() / name)
    assert (checkout / "AGENTS.local.md").read_text(encoding="utf-8") == "# local\n"
    exclude = (checkout / ".git" / "info" / "exclude").read_text(encoding="utf-8").splitlines()
    assert "AGENTS.local.md" in exclude and "CLAUDE.local.md" in exclude
    assert _run_link_script(checkout, shared).returncode == 0  # rerun: links replaced, no duplicates
    exclude = (checkout / ".git" / "info" / "exclude").read_text(encoding="utf-8").splitlines()
    assert exclude.count("AGENTS.local.md") == 1


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None, reason="needs bash and git")
def test_link_script_skips_missing_or_broken_agent_memory(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "AGENTS.local.md").symlink_to(shared / "agent_memory" / "AGENTS.local.md")  # broken
    checkout = _git_checkout(tmp_path)
    result = _run_link_script(checkout, shared)
    assert result.returncode == 0, result.stderr
    for name in ("AGENTS.local.md", "CLAUDE.local.md"):
        assert not (checkout / name).exists() and not (checkout / name).is_symlink()
    exclude = checkout / ".git" / "info" / "exclude"
    assert "AGENTS.local.md" not in exclude.read_text(encoding="utf-8").splitlines()


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None, reason="needs bash and git")
def test_link_script_keeps_a_real_local_file(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "AGENTS.local.md").write_text("shared\n", encoding="utf-8")
    checkout = _git_checkout(tmp_path)
    (checkout / "AGENTS.local.md").write_text("mine\n", encoding="utf-8")
    result = _run_link_script(checkout, shared)
    assert result.returncode == 0, result.stderr
    assert not (checkout / "AGENTS.local.md").is_symlink()
    assert (checkout / "AGENTS.local.md").read_text(encoding="utf-8") == "mine\n"
    assert "left as it is" in result.stderr
    exclude = (checkout / ".git" / "info" / "exclude").read_text(encoding="utf-8").splitlines()
    assert "AGENTS.local.md" in exclude  # a preserved private file still stays out of commits


_NEEDS_BASH_GIT = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None,
                                     reason="needs bash and git")


@_NEEDS_BASH_GIT
def test_link_script_resolves_a_relative_shared_folder(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "CLAUDE.local.md").write_text("# claude\n", encoding="utf-8")
    checkout = _git_checkout(tmp_path)
    env = {**os.environ, "SUBS_SHARED": "shared"}  # relative to the working directory, not to the checkout
    result = subprocess.run(["bash", str(REPO_ROOT / "scripts" / "link_shared.sh"), str(checkout)], cwd=tmp_path,
                            env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    link = checkout / "CLAUDE.local.md"
    assert os.path.isabs(os.readlink(link)) and os.readlink(link) == str(shared.resolve() / "CLAUDE.local.md")
    assert link.read_text(encoding="utf-8") == "# claude\n"


@_NEEDS_BASH_GIT
def test_link_script_in_a_linked_worktree_with_spaces(tmp_path: Path) -> None:
    shared = tmp_path / "shared dir"
    shared.mkdir()
    (shared / "AGENTS.local.md").write_text("# local\n", encoding="utf-8")
    (shared / "subs_env").mkdir()
    main = _git_checkout(tmp_path)
    git = ["git", "-C", str(main), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "init"], check=True)
    worktree = tmp_path / "my worktree"
    subprocess.run([*git, "worktree", "add", "-q", "-b", "wt", str(worktree)], check=True)
    result = _run_link_script(worktree, shared)
    assert result.returncode == 0, result.stderr
    for name in ("AGENTS.local.md", "subs_env"):
        assert (worktree / name).is_symlink() and (worktree / name).exists()
        assert os.readlink(worktree / name) == str(shared.resolve() / name)
    exclude = (main / ".git" / "info" / "exclude").read_text(encoding="utf-8").splitlines()
    assert "AGENTS.local.md" in exclude and "subs_env" in exclude
    assert not (worktree / ".git").is_dir()  # .git is a file in a linked worktree; nothing was created beside it
    status = subprocess.run(["git", "-C", str(worktree), "status", "--porcelain"], capture_output=True, text=True,
                            check=True).stdout
    assert status == ""


@_NEEDS_BASH_GIT
def test_link_script_rerun_retargets_an_existing_link(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    for folder, text in ((old, "old\n"), (new, "new\n")):
        (folder / "models").mkdir(parents=True)
        (folder / "models" / "marker").write_text(text, encoding="utf-8")
    checkout = _git_checkout(tmp_path)
    assert _run_link_script(checkout, old).returncode == 0
    assert (checkout / "models" / "marker").read_text(encoding="utf-8") == "old\n"
    result = _run_link_script(checkout, new)
    assert result.returncode == 0, result.stderr
    assert os.readlink(checkout / "models") == str(new.resolve() / "models")
    assert (checkout / "models" / "marker").read_text(encoding="utf-8") == "new\n"
    assert not (old / "models" / "models").exists()  # ln -sfn did not descend into the old linked folder


@pytest.mark.parametrize("contents", [None, "", "# only a comment\n", "/missing/shared/site-packages\n",
                                     "import nonexistent\n"])
def test_f5_pth_missing_or_invalid_is_reported(tmp_path: Path, contents: str | None) -> None:
    _make_env(tmp_path, "f5_env")
    pth = tmp_path / "f5_env/lib/python3.12/site-packages/subs_env.pth"
    if contents is None:
        pth.unlink()
    else:
        pth.write_text(contents, encoding="utf-8")
    missing = preflight.missing_envs(tmp_path, {"diarizer": "pyannote-community-1"}, ["f5"], "voiceover", STAGES)
    assert len(missing) == 1
    assert "f5_env" in missing[0] and "subs_env.pth" in missing[0] and "setup_envs.sh f5" in missing[0]
    assert preflight.missing_envs(tmp_path, BASE, ["f5"], "speakers", STAGES) == [
        "diarizen_env (who speaks when: «diarizen-v2» (setting diarizer))"]


def test_f5_pth_checks_symlink_targets_without_running_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    def no_process(*args: object, **kwargs: object) -> None:
        raise AssertionError("preflight must not launch an interpreter")

    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    _make_env(tmp_path, "f5_env")
    pth = tmp_path / "f5_env/lib/python3.12/site-packages/subs_env.pth"
    shared_site = tmp_path / "subs_env/lib/python3.12/site-packages"
    link = tmp_path / "shared-packages"
    link.symlink_to(shared_site, target_is_directory=True)
    pth.write_text(f"# Shared packages\n\n{link}\n", encoding="utf-8")
    assert preflight.f5_shared_packages_error(tmp_path) is None
    shared_site.rmdir()
    assert "shared-packages" in (preflight.f5_shared_packages_error(tmp_path) or "")
    pth.unlink()
    pth.symlink_to(tmp_path / "missing.pth")
    assert "cannot read" in (preflight.f5_shared_packages_error(tmp_path) or "")


def test_f5_pth_relative_paths_follow_site_packages(tmp_path: Path) -> None:
    _make_env(tmp_path, "f5_env")
    pth = tmp_path / "f5_env/lib/python3.12/site-packages/subs_env.pth"
    pth.write_text("../../../../subs_env/lib/python3.12/site-packages\n", encoding="utf-8")
    assert preflight.f5_shared_packages_error(tmp_path) is None


def test_opencode_report_warns_without_a_pinned_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    from utils import opencode_pin

    monkeypatch.setattr(opencode_pin, "describe", lambda: ("/usr/bin/opencode (v2.4.0, PATH)", False))
    text, pinned = preflight.opencode_report()
    assert not pinned and "python -m utils.opencode_pin" in text
    monkeypatch.setattr(opencode_pin, "describe", lambda: ("/s/current/opencode (v2.4.0, pinned)", True))
    assert preflight.opencode_report() == ("/s/current/opencode (v2.4.0, pinned)", True)


DONOR_RUN = {"diarizer": "pyannote-community-1", "voiceover": {"engines": {"f5": {"fallback": "donor"}}}}
CROWD_RUN = {"diarizer": "pyannote-community-1", "voiceover": {"engines": {"f5": {"fallback": "teratts"}}},
             "crowd": {"enabled": True, "f5_native": True}}


def _make_donors(folder: Path, donors: object = ({"id": "m01"},)) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / preflight.DONORS_MANIFEST).write_text(json.dumps({"donors": list(donors)}), encoding="utf-8")
    return folder


@pytest.mark.parametrize("config", [DONOR_RUN, CROWD_RUN], ids=["fallback-donor", "crowd-f5-native"])
def test_missing_donor_library_stops_the_run(tmp_path: Path, config: dict) -> None:
    _make_env(tmp_path, "f5_env")
    missing = preflight.missing_envs(tmp_path, config, ["f5"], "mix", STAGES)
    assert len(missing) == 1
    text = preflight.message(missing)
    assert str(tmp_path / "models" / "espeech_donors" / "donors_manifest.json") in text
    assert "link_shared.sh" in text and "stt.donor_build" in text and '"teratts"' in text and "f5_native" in text
    _make_donors(tmp_path / "models" / "espeech_donors")
    assert preflight.missing_envs(tmp_path, config, ["f5"], "mix", STAGES) == []


def test_donor_library_of_donors_dir_setting(tmp_path: Path) -> None:
    _make_env(tmp_path, "f5_env")
    config = {"diarizer": "pyannote-community-1",
              "voiceover": {"engines": {"f5": {"fallback": "donor", "donors_dir": "lib/donors"}}}}
    _make_donors(tmp_path / "models" / "espeech_donors")  # the default one does not count
    assert "lib/donors" in preflight.missing_envs(tmp_path, config, ["f5"], "mix", STAGES)[0]
    _make_donors(tmp_path / "lib" / "donors")
    assert preflight.missing_envs(tmp_path, config, ["f5"], "mix", STAGES) == []


@pytest.mark.parametrize("contents", ["", "[]", '{"donors": []}', '{"x": 1}'])
def test_broken_donor_manifest_is_reported(tmp_path: Path, contents: str) -> None:
    folder = tmp_path / "models" / "espeech_donors"
    folder.mkdir(parents=True)
    (folder / preflight.DONORS_MANIFEST).write_text(contents, encoding="utf-8")
    assert preflight.missing_donor_library(tmp_path, DONOR_RUN, ["f5"], "mix", STAGES) is not None


def test_donor_library_not_needed_without_f5_donors(tmp_path: Path) -> None:
    # no library anywhere: none of these runs needs one
    teratts = {"voiceover": {"engines": {"f5": {"fallback": "teratts"}}}, "crowd": {"enabled": True,
                                                                                   "f5_native": False}}
    assert preflight.missing_donor_library(tmp_path, teratts, ["f5"], "mix", STAGES) is None
    assert preflight.missing_donor_library(tmp_path, {}, ["f5"], "mix", STAGES) is None  # default fallback: vosk
    for engines in (["vosk"], ["teratts", "vosk"]):  # Vosk-only / --basic, no ESpeech
        assert preflight.missing_donor_library(tmp_path, DONOR_RUN, engines, "mix", STAGES) is None
        assert preflight.missing_donor_library(tmp_path, CROWD_RUN, engines, "mix", STAGES) is None
    assert preflight.missing_donor_library(tmp_path, DONOR_RUN, ["f5"], "speakers", STAGES) is None  # --prepare
    assert preflight.missing_donor_library(tmp_path, CROWD_RUN, ["f5"], "check", STAGES) is None  # crowd: mix only
    off = {**CROWD_RUN, "crowd": {"enabled": False, "f5_native": True}}
    assert preflight.missing_donor_library(tmp_path, off, ["f5"], "mix", STAGES) is None


def test_shared_config_needs_the_donor_library_for_f5_only() -> None:
    shared = json.loads((REPO_ROOT / "stt_config.json").read_text(encoding="utf-8"))  # without local settings
    assert preflight.donor_library_need(shared, ["f5"], "mix", STAGES) is not None
    assert preflight.donor_library_need(shared, ["teratts", "vosk"], "mix", STAGES) is None
    previous = apply_preset(shared, "previous")
    assert preflight.donor_library_need(previous, ["f5"], "mix", STAGES) is None  # pre-M7: TeraTTS, no f5 crowd


def test_run_all_preflight_uses_show_specific_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse

    from stt import run

    _make_env(tmp_path, "f5_env")
    custom_donors = _make_donors(tmp_path / "custom_donors")
    monkeypatch.setattr(run, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run, "check_paid_steps", lambda config: None)
    monkeypatch.setattr(run, "check_subscription", lambda config: True)
    monkeypatch.setattr(run, "season_voices_files", lambda files, config, args: [])
    ran: list[list[Path]] = []
    monkeypatch.setattr(run, "run_lanes", lambda files, out_root, args, config, engines, **kw: ran.append(list(files)))

    def make_args(show: str | None) -> argparse.Namespace:
        return argparse.Namespace(
            engine="f5", until="mix", force=None, show=show,
            download_voice_model=False, season_voices_only=False, prepare=False,
        )

    media = tmp_path / "ep01.mkv"
    base_donor = {
        "diarizer": "pyannote-community-1",
        "voiceover": {"engines": {"f5": {"fallback": "donor"}}},
        "crowd": {"enabled": True, "f5_native": True},
        "shows": {
            "custom": {"auto_match": False, "settings": {
                "voiceover": {"engines": {"f5": {"donors_dir": str(custom_donors)}}}}},
            "legacy": {"auto_match": False, "settings": {
                "voiceover": {"engines": {"f5": {"fallback": "teratts"}}},
                "crowd": {"enabled": True, "f5_native": False}}},
        },
    }
    # 1. Show with valid custom donors_dir succeeds even though default models/espeech_donors is missing
    run.run_all(make_args("custom"), base_donor, [media], tmp_path / "out")
    assert ran == [[media]]
    # 2. Show switching to teratts + non-native crowd is not blocked by missing default donors
    ran.clear()
    run.run_all(make_args("legacy"), base_donor, [media], tmp_path / "out")
    assert ran == [[media]]
    # 3. Show enabling donor mode on a teratts base config IS caught at preflight
    base_teratts = {
        "diarizer": "pyannote-community-1",
        "voiceover": {"engines": {"f5": {"fallback": "teratts"}}},
        "crowd": {"enabled": True, "f5_native": False},
        "shows": {
            "donor_only": {"auto_match": False, "settings": {
                "voiceover": {"engines": {"f5": {"fallback": "donor"}}}}},
        },
    }
    with pytest.raises(SystemExit, match="donors_manifest.json"):
        run.run_all(make_args("donor_only"), base_teratts, [media], tmp_path / "out")


@pytest.mark.parametrize("engines", [["f5"], ["f5", "vosk"], ["vosk"], ["teratts"]])
@pytest.mark.parametrize("until", ["speakers", "translate", "dub", "mix"])
@pytest.mark.parametrize("enabled", [True, False, None])
def test_emotion_environment_and_assets_gates(tmp_path: Path, engines: list[str], until: str,
                                            enabled: bool | None) -> None:
    config = {"emotions": {"enabled": enabled}} if enabled is not None else {}
    expected = enabled is True and "f5" in engines and until in ("dub", "mix")
    need = preflight.needed_envs(config, engines, until, STAGES)
    assert ("emo_det_env" in need) is expected
    if expected:
        assert need["emo_det_env"] == "emotion detection on original audio/video (setting emotions.enabled)"
    assert (preflight.missing_emotion_assets(tmp_path, config, engines, until, STAGES) is not None) is expected


@pytest.mark.parametrize("engines", [None, [], ["teratts"]])
def test_emotions_respect_configured_engines(tmp_path: Path, engines: list[str] | None) -> None:
    config = {"emotions": {"enabled": True, "engines": engines}}
    for engine in ("f5", "vosk", "teratts"):
        expected = engine in (engines or ["f5"])
        assert ("emo_det_env" in preflight.needed_envs(config, [engine], "dub", STAGES)) is expected
        assert (preflight.missing_emotion_assets(tmp_path, config, [engine], "dub", STAGES) is not None) is expected


def test_emotion_assets_report_and_verifier_opt_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    def no_process(*args: object, **kwargs: object) -> None:
        raise AssertionError("asset preflight must not run an interpreter")

    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    config = {"emotions": {"enabled": True, "engines": ["vosk"]}}
    _make_env(tmp_path, "emo_det_env")
    missing = preflight.missing_envs(tmp_path, config, ["vosk"], "mix", STAGES)
    assert len(missing) == 1
    text = missing[0]
    asset = tmp_path / "models/voxparadox/qwen2audio/modeling_qwen2audio.py"
    assert str(asset) in text and "\n" not in text
    assert all(hint in text for hint in ("bash scripts/link_shared.sh", "bash scripts/setup_envs.sh emo",
                                         "emotions.pclm_anger_verifier to false"))
    off = {"emotions": {**config["emotions"], "pclm_anger_verifier": False}}
    assert preflight.missing_envs(tmp_path, off, ["vosk"], "mix", STAGES) == []
    assert "emo_det_env" in preflight.needed_envs(off, ["vosk"], "dub", STAGES)
    asset.mkdir(parents=True)  # a directory is not a usable code file
    assert preflight.missing_emotion_assets(tmp_path, config, ["vosk"], "mix", STAGES)
    asset.rmdir()
    asset.write_text("# local PCLM code\n", encoding="utf-8")
    assert preflight.missing_envs(tmp_path, config, ["vosk"], "mix", STAGES) == []


@pytest.mark.parametrize("preset,expected", [("main", True), ("upload", True), ("fast", False), ("previous", False)])
def test_emotion_presets_preflight(preset: str, expected: bool, tmp_path: Path) -> None:
    shared = json.loads((REPO_ROOT / "stt_config.json").read_text(encoding="utf-8"))
    config = apply_preset(shared, preset)
    assert ("emo_det_env" in preflight.needed_envs(config, ["f5"], "mix", STAGES)) is expected
    assert (preflight.missing_emotion_assets(tmp_path, config, ["f5"], "mix", STAGES) is not None) is expected


def test_speakers_reach_needs_no_dub_side_environments(tmp_path: Path) -> None:
    """``--season-voices-only`` checks up to ``speakers``: no emotion, F5, X-Voice or LavaSR requirements."""
    config = {**BASE, "diarizer": "pyannote-community-1", "emotions": {"enabled": True, "engines": ["f5"]}}
    need = preflight.needed_envs(config, ["f5"], "speakers", STAGES)
    assert not {"emo_det_env", "f5_env", "xvoice_env", "lava_env"} & set(need)
    assert preflight.missing_emotion_assets(tmp_path, config, ["f5"], "speakers", STAGES) is None
    assert "emo_det_env" in preflight.needed_envs(config, ["f5"], "mix", STAGES)
