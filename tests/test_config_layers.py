"""Configuration overlays and diagnostics stay pure and keep the existing pipeline defaults."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from stt import config, run, subtitle_edit

ROOT = Path(__file__).resolve().parents[1]


def test_layers_and_leaf_provenance() -> None:
    layers = [
        ("base", {"a": {"b": 1, "c": 2}, "items": [1], "null": None}),
        ("local", {"a": {"b": 3}}),
        ("show:race", {"a": {"d": 4}}),
        ("season", {"a": {"c": 5}}),
        ("preset:fast", {"items": [2, 3]}),
        ("cli", {"a": {"b": 6}}),
    ]
    before = copy.deepcopy(layers)
    result, sources = config.resolve_config_layers(layers)
    assert result == {"a": {"b": 6, "c": 5, "d": 4}, "items": [2, 3], "null": None}
    assert sources == {"a.b": "cli", "a.c": "season", "a.d": "show:race",
                       "items": "preset:fast", "null": "base"}
    result["items"].append(4)
    result["a"]["b"] = 10
    assert layers == before


@pytest.mark.parametrize(
    "base,override,expected,paths",
    [
        ({"a": {"b": 1}}, {"a": 2}, {"a": 2}, {"a": "override"}),
        ({"a": 1}, {"a": {"b": 2}}, {"a": {"b": 2}}, {"a.b": "override"}),
        ({"a": {"b": {"c": 1}}}, {"a": {"b": None}}, {"a": {"b": None}},
         {"a.b": "override"}),
        ({"a": 1}, {"a": {}}, {"a": {}}, {"a": "override"}),
        ({"a": {"b": 1}}, {"a": {}}, {"a": {"b": 1}}, {"a.b": "base"}),
        ({"a": []}, {"a": {}}, {"a": {}}, {"a": "override"}),
        ({"a": {}}, {"a": []}, {"a": []}, {"a": "override"}),
    ],
)
def test_shape_changes_remove_stale_sources(
    base: dict[str, Any], override: dict[str, Any], expected: dict[str, Any], paths: dict[str, str],
) -> None:
    assert config.resolve_config_layers([("base", base), ("override", override)]) == (expected, paths)


def test_empty_and_equal_layers() -> None:
    assert config.resolve_config_layers([]) == ({}, {})
    assert config.resolve_config_layers([("base", {"a": 1}), ("local", {"a": 1}), ("cli", {})]) == (
        {"a": 1}, {"a": "local"})
    result, sources = config.resolve_config_layers([
        ("base", {"a": {"b": 1}}), ("local", {"a": None}), ("override", {"a": {"c": 2}}),
    ])
    assert result == {"a": {"c": 2}} and sources == {"a.c": "override"}


def test_deep_merge_has_no_mutable_aliases() -> None:
    base = {"a": {"b": [1]}, "keep": []}
    override = {"a": {"c": [2]}}
    result = config.deep_merge(base, override)
    result["a"]["b"].append(3)
    result["a"]["c"].append(4)
    result["keep"].append(5)
    assert base == {"a": {"b": [1]}, "keep": []}
    assert override == {"a": {"c": [2]}}


def test_load_config_and_legacy_reexports(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text('{"a": {"b": 1, "c": 2}}', encoding="utf-8")
    assert config.load_config(path) == {"a": {"b": 1, "c": 2}}
    path.with_name("settings.local.json").write_text('{"a": {"b": 3}}', encoding="utf-8")
    assert config.load_config(path) == {"a": {"b": 3, "c": 2}}
    for name in ("load_config", "apply_preset", "apply_show", "show_of", "deep_merge"):
        assert getattr(run, name) is getattr(config, name)
    path.with_name("settings.local.json").write_text("{bad", encoding="utf-8")
    with pytest.raises(ValueError):
        config.load_config(path)


def test_survivor_defaults_are_unchanged() -> None:
    base = json.loads((ROOT / "stt_config.json").read_text(encoding="utf-8"))
    resolved, sources = config.resolve_config_layers([("base", base)])
    assert config.show_of(resolved, Path("/Survivor/Season_20/S20E01.mkv")) is None
    # the word "movie" in a path never selects the profile: only an explicit --show movie does
    assert base["shows"]["movie"]["auto_match"] is False
    for media in ("/media/Movies/Survivor/Survivor.S20E01.mkv", "/media/x/Survivor.S47E02.Moviefone.mkv"):
        assert config.show_of(resolved, Path(media)) is None
        assert config.apply_show(resolved, config.show_of(resolved, Path(media))) is resolved  # Survivor as it is
        assert config.show_of(resolved, Path(media), "movie") == "movie"
    assert config.apply_show(resolved, None) is resolved
    assert config.apply_preset(resolved, "main") == base
    assert resolved["word_speakers"]["model"] == "resnet293-ft+mect-b2-vb2"
    assert resolved["season_voices"] == {
        "enabled": True, "model": "resnet293-ft+mect-b2-vb2", "min_words": 20, "dissolve": "mixed",
        "dissolve_reject": 0.45, "guests": "home",
    }
    assert resolved["voice_bank"] == {"enabled": True, "identities": False, "stitch": False}
    assert resolved["voiceover"]["engine"] == "f5,teratts,vosk"
    assert resolved["diarizer_options"]["ahc_threshold"] == 0.5
    assert sources["voice_bank.identities"] == "base"
    assert resolved["mix"]["match_dynamics"] is False
    assert sources["mix.match_dynamics"] == "base"



def test_word_speakers_model_per_preset_and_show() -> None:
    base = json.loads((ROOT / "stt_config.json").read_text(encoding="utf-8"))
    resolved, _ = config.resolve_config_layers([("base", base)])
    ensemble = "resnet293-ft+mect-b2-vb2"
    assert resolved["word_speakers"]["model"] == ensemble
    assert config.apply_show(resolved, "amazing race")["word_speakers"]["model"] == ensemble
    assert config.apply_show(resolved, "amazing race")["season_voices"]["model"] == ensemble
    for show in ("anime", "movie"):
        assert config.apply_show(resolved, show)["word_speakers"]["model"] == "resnet293"
    for preset in ("fast", "previous"):
        assert config.apply_preset(resolved, preset)["word_speakers"]["model"] == "resnet293"
    assert config.apply_preset(resolved, "main")["word_speakers"]["model"] == ensemble

def test_movie_profile_changes_only_its_own_show() -> None:
    from stt.shows import ShowProfile

    base = json.loads((ROOT / "stt_config.json").read_text(encoding="utf-8"))
    resolved, _ = config.resolve_config_layers([("base", base)])
    movie, sources = config.resolve_config_layers([("base", base), ("show:movie", base["shows"]["movie"]["settings"])])
    assert movie == config.apply_show(resolved, "movie")
    assert movie["season_voices"]["enabled"] is False and sources["season_voices.enabled"] == "show:movie"
    assert movie["season_voices"]["model"] == "resnet293-ft+mect-b2-vb2"  # the rest of the block stays the base's
    assert movie["word_speakers"]["model"] == "resnet293" and sources["word_speakers.model"] == "show:movie"
    assert movie["word_speakers"]["enabled"] is True  # the rest of the block stays the base's
    assert movie["voice_bank"] == {"enabled": False, "identities": False, "stitch": False}
    assert movie["mix"]["block_minutes"] == 15.0 and sources["mix.block_minutes"] == "show:movie"
    assert movie["mix"]["duck_db"] == resolved["mix"]["duck_db"] and sources["mix.duck_db"] == "base"
    assert ShowProfile.from_config(movie, "movie").cast_kind == "generic"
    # Survivor (the base) has none of it
    assert "block_minutes" not in resolved["mix"] and "show" not in resolved
    assert resolved["season_voices"]["enabled"] is True and resolved["voice_bank"]["enabled"] is True
    assert config.show_of(resolved, Path("/Survivor/Season_20/S20E01.mkv")) is None
    # the word "movie" in a path never selects the profile: only an explicit --show movie does
    assert base["shows"]["movie"]["auto_match"] is False
    for media in ("/media/Movies/Survivor/Survivor.S20E01.mkv", "/media/x/Survivor.S47E02.Moviefone.mkv"):
        assert config.show_of(resolved, Path(media)) is None
        assert config.apply_show(resolved, config.show_of(resolved, Path(media))) is resolved  # Survivor as it is
        assert config.show_of(resolved, Path(media), "movie") == "movie"
    assert resolved == base


def test_voiceover_policy_precedence_and_purity() -> None:
    stt = {"voiceover": {"policy": {"base_syl_per_sec": 5.0}}}
    vo = {"policy": {"base_syl_per_sec": 4.0, "comfort_syl_per_sec": 6.3, "ceiling_syl_per_sec": 6.7}}
    policy = config.effective_voiceover_policy(stt, vo)
    assert policy == {"base_syl_per_sec": 5.0, "comfort_syl_per_sec": 6.3, "ceiling_syl_per_sec": 6.7}
    policy["base_syl_per_sec"] = 1.0
    assert stt["voiceover"]["policy"]["base_syl_per_sec"] == 5.0
    assert vo["policy"]["base_syl_per_sec"] == 4.0
    assert config.effective_voiceover_policy({}, {}) == {}
    assert config.effective_voiceover_policy({"voiceover": None}, {"policy": None}) == {}


def test_subtitle_editor_uses_the_shared_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "stt_config.json").write_text(
        '{"voiceover": {"policy": {"base_syl_per_sec": 5.2}}}', encoding="utf-8")
    (tmp_path / "voiceover_config.json").write_text(
        '{"policy": {"comfort_syl_per_sec": 6.1}}', encoding="utf-8")
    monkeypatch.setattr(subtitle_edit, "REPO_ROOT", tmp_path)
    assert subtitle_edit._policy() == {
        "base_syl_per_sec": 5.2, "comfort_syl_per_sec": 6.1, "ceiling_syl_per_sec": 6.7,
    }


def test_episode_voiceover_policy_matches_shared_helper(tmp_path: Path) -> None:
    stt = json.loads((ROOT / "stt_config.json").read_text(encoding="utf-8"))
    episode = run.Episode(Path("/Survivor/Season_20/S20E01.mkv"), tmp_path,
                          argparse.Namespace(season_glossary=None, force=None, engine="vosk"), stt)
    with patch.object(episode, "llm", return_value="model"):
        generated = json.loads(episode._voiceover_config().read_text(encoding="utf-8"))
    vo = json.loads((ROOT / "voiceover_config.json").read_text(encoding="utf-8"))
    assert generated["policy"] == config.effective_voiceover_policy(stt, vo)


def test_f5_rescue_setting_reaches_the_engine_config_and_is_on(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import donor_cast
    from tests.test_donor_integration import make_library
    from voiceover import engine_f5

    stt = json.loads((ROOT / "stt_config.json").read_text(encoding="utf-8"))
    assert stt["voiceover"]["engines"]["f5"]["rescue"] is True
    assert stt["voiceover"]["engines"]["f5"]["rescue_fallback"] is False
    with pytest.raises(ValueError, match="rescue_fallback"):
        config.validate_config({"voiceover": {"engines": {"f5": {"rescue_fallback": "yes"}}}})
    # a temporary donor library: never the models/espeech_donors of this machine
    monkeypatch.setattr(donor_cast, "active_embedding_sha256", lambda *args, **kwargs: "")
    stt["voiceover"]["engines"]["f5"]["donors_dir"] = str(make_library(tmp_path / "lib" / "espeech_donors"))
    episode = run.Episode(Path("/Survivor/Season_20/S20E01.mkv"), tmp_path,
                          argparse.Namespace(season_glossary=None, force=None, engine="f5"), stt)
    refs = {"female": str(tmp_path / "f.wav"), "male": str(tmp_path / "m.wav")}
    with patch.object(episode, "llm", return_value="model"), \
            patch.object(engine_f5, "fallback_references", return_value=refs), \
            patch.object(engine_f5, "voice_id", side_effect=lambda path: f"{path}#x"):
        generated = json.loads(episode._voiceover_config().read_text(encoding="utf-8"))
    assert generated["engine"]["name"] == "f5" and generated["engine"]["rescue"] is True


def test_diagnostic_redacts_credentials_but_not_variable_names() -> None:
    raw = {"llm": {"api_key": "private", "api_key_env": "OPENROUTER_API_KEY", "max_tokens": 8192},
           "nested": [{"access_token": "private", "password": "private"}], "secret": "private"}
    text = config.format_config_sources(raw, {"llm.api_key": "local"})
    assert "private" not in text and "OPENROUTER_API_KEY" in text
    assert json.loads(text)["config"]["llm"]["max_tokens"] == 8192
    assert raw["secret"] == "private"


def test_dump_exits_before_models_media_validation_or_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "mode": "accurate", "api_key": "private",
        "presets": {"fast": {"settings": {"mode": "fast", "mix": {"duck_db": 10}}}},
        "shows": {"race": {"settings": {"mix": {"duck_db": 12}}}},
    }), encoding="utf-8")
    path.with_name("config.local.json").write_text('{"mix": {"duck_db": 9}}', encoding="utf-8")
    original_read = Path.read_text

    def read(own: Path, *args: Any, **kwargs: Any) -> str:
        assert own.name not in {".env", "auth.json"}
        return original_read(own, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(run, "run_all", lambda *a, **k: pytest.fail("no processing"))
    monkeypatch.setattr(run, "dotenv", lambda *a, **k: pytest.fail("no secrets"))
    monkeypatch.setattr(run, "export_llm_env", lambda *a, **k: pytest.fail("no environment changes"))
    run.main(["/missing/race/ep.mkv", "--config", str(path), "--dump-config", "--preset", "fast",
              "--mode", "accurate", "--engine", "vosk", "--out-root", "/work",
              "--no-subtitles", "--no-season-voices"])
    text = capsys.readouterr().out
    out = json.loads(text)
    assert "private" not in text
    assert out["config"]["mode"] == "accurate" and out["sources"]["mode"] == "cli"
    assert out["config"]["mix"]["duck_db"] == 12 and out["sources"]["mix.duck_db"] == "show:race"
    assert out["sources"]["voiceover.engine"] == "cli"
    assert out["config"]["paths"]["work"] == "/work"
    assert out["config"]["subtitles"]["enabled"] is False
    assert out["config"]["season_voices"]["enabled"] is False
    run.main(["--config", str(path), "--dump-config"])
    assert json.loads(capsys.readouterr().out)["sources"]["mix.duck_db"] == "local"
    run.main(["/missing/race/ep.mkv", "--config", str(path), "--dump-config",
              "--show", "none", "--preset", "fast"])
    assert json.loads(capsys.readouterr().out)["sources"]["mix.duck_db"] == "preset:fast"
    run.main(["--config", str(path), "--dump-config", "--show", "race"])
    assert json.loads(capsys.readouterr().out)["sources"]["mix.duck_db"] == "show:race"
    with pytest.raises(SystemExit):
        run.main(["--config", str(path)])


def test_nonperson_guard_is_on_for_survivor_and_short_repair_off() -> None:
    from stt.tribes import NonpersonGuard

    base = json.loads((ROOT / "stt_config.json").read_text(encoding="utf-8"))
    resolved, _ = config.resolve_config_layers([("base", base)])
    assert resolved["subtitles"]["short_hint_repair"] is False  # opt-in until a held-out check promotes it
    assert NonpersonGuard.from_config(resolved) == NonpersonGuard(tribes=True, extra=())
    race = config.apply_show(resolved, "amazing race")
    assert NonpersonGuard.from_config(race) == NonpersonGuard(tribes=False)  # no season tribes outside Survivor
    assert NonpersonGuard.from_config(resolved) == NonpersonGuard()  # the overlay does not touch the base


@pytest.mark.parametrize(("section", "key"), [("line_gender", "own_voice_guard"),
                                             ("speakers", "voice_gender_reconcile")])
def test_gender_guard_and_reconcile_flags_require_bools(section: str, key: str) -> None:
    base = json.loads((ROOT / "stt_config.json").read_text(encoding="utf-8"))
    resolved, _ = config.resolve_config_layers([("base", base)])
    config.validate_config(resolved)
    for bad in ("false", 0, 1, []):
        broken = {**resolved, section: {**resolved.get(section, {}), key: bad}}
        with pytest.raises(ValueError, match=f"{section}\\.{key}"):
            config.validate_config(broken)


def test_f5_rescue_fallback_config_validation() -> None:
    base = json.loads((ROOT / "stt_config.json").read_text(encoding="utf-8"))
    resolved, _ = config.resolve_config_layers([("base", base)])
    assert resolved["voiceover"]["engines"]["f5"]["rescue_fallback"] is False

    def with_f5(**extra: object) -> dict[str, object]:
        vo = dict(resolved["voiceover"])
        engines = dict(vo["engines"])
        engines["f5"] = {**engines["f5"], **extra}
        vo["engines"] = engines
        return {**resolved, "voiceover": vo}

    config.validate_config(with_f5(
        rescue_fallback=True, rescue_fallback_attempts=3,
        rescue_fallback_model="Misha24-10/F5-TTS_RUSSIAN",
        rescue_fallback_checkpoint="F5TTS_v1_Base_v2/model_last_inference.safetensors",
        rescue_fallback_vocab="F5TTS_v1_Base/vocab.txt",
    ))
    for bad in ("true", 1, []):
        with pytest.raises(ValueError, match="rescue_fallback"):
            config.validate_config(with_f5(rescue_fallback=bad))
    for bad in (0, -2, True, "3"):
        with pytest.raises(ValueError, match="rescue_fallback_attempts"):
            config.validate_config(with_f5(rescue_fallback_attempts=bad))
    for key in ("rescue_fallback_model", "rescue_fallback_checkpoint", "rescue_fallback_vocab"):
        for bad in ("", "   ", 123):
            with pytest.raises(ValueError, match=key):
                config.validate_config(with_f5(**{key: bad}))
