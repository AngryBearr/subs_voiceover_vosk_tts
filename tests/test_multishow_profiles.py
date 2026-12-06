"""Declarative show profiles (M5D): defaults, isolation of shows, team cards, cast prompts, source language,
subtitles first, non-speech events, the opening / ending and the own-voice fallback."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

from stt import cast as cast_mod
from stt import crowd, dub, onscreen
from stt import subtitles as subs
from stt.run import REPO_ROOT, Episode, apply_show, check_show_profiles, load_config, show_of
from stt.shows import (DEFAULT_CORE_ROLES, OpEdPolicy, ShowProfile, ShowProfileError, episode_name,
                       language_problems, profile_of, season_stem)

CONFIG = json.loads((REPO_ROOT / "stt_config.json").read_text(encoding="utf-8"))


def _args(show: str | None = None, mode: str = "accurate") -> argparse.Namespace:
    return argparse.Namespace(season_glossary=None, force=None, engine=None, show=show, mode=mode, start=None,
                              duration=None, no_subtitles=True)


def _episode(tmp_path: Path, media: Path, show: str | None = None, config: dict[str, Any] | None = None) -> Episode:
    return Episode(media, tmp_path, _args(show), copy.deepcopy(config or CONFIG))


def _srt(cues: list[tuple[float, float, str]]) -> str:
    def stamp(x: float) -> str:
        return f"{int(x) // 3600:02d}:{int(x) // 60 % 60:02d}:{int(x) % 60:02d},{int(round(x % 1 * 1000)):03d}"

    return "\n".join(f"{n}\n{stamp(a)} --> {stamp(b)}\n{text}\n" for n, (a, b, text) in enumerate(cues, start=1))


# -- the profile layer -------------------------------------------------------------------------------------------

def test_base_config_and_show_none_keep_every_default() -> None:
    base = load_config(REPO_ROOT / "stt_config.json")
    assert "show" not in base
    assert ShowProfile.from_config(base) == ShowProfile()
    survivor = Path("/v/Survivor.S20E01.mkv")
    assert show_of(base, survivor) is None
    assert show_of(base, Path("/v/Anime/Frieren/S01E01.mkv"), "none") is None
    profile = ShowProfile()
    assert (profile.subtitles_first, profile.source_lang, profile.cast_scope, profile.merge_identities,
            profile.preserve_non_speech, profile.skip_op_ed.enabled, profile.cast_kind, profile.card_kind,
            profile.core_roles) == (False, "en", "season", True, True, False, "survivor", "single", DEFAULT_CORE_ROLES)
    assert profile.transcribe_key() == "" and profile.dub_key() == ""  # non-speech kept is the default now


def test_show_cli_overrides_the_path_and_never_mutates_the_shared_config() -> None:
    before = copy.deepcopy(CONFIG)
    race = Path("/v/The.Amazing.Race.S01E01.mkv")
    assert show_of(CONFIG, race) == "amazing race"
    assert show_of(CONFIG, race, "anime") == "anime"  # the command line wins over the path
    merged = apply_show(CONFIG, "anime")
    merged["show"]["source_lang"] = "xx"
    merged["voice_bank"]["merge_identities"] = True
    assert CONFIG == before


def test_anime_profile_validates() -> None:
    merged = apply_show(CONFIG, "anime")
    profile = profile_of(merged, "anime")
    assert (profile.subtitles_first, profile.source_lang, profile.cast_scope, profile.merge_identities,
            profile.preserve_non_speech, profile.skip_op_ed.enabled, profile.cast_kind) == (
        True, "ja", "show", False, True, True, "anime")
    assert "character" in profile.core_roles and "main" in profile.core_roles
    assert merged["voice_bank"]["identities"] is False and merged["nonpersons"]["tribes"] is False
    assert language_problems(merged, "accurate") == [] and language_problems(merged, "fast") == []


def test_amazing_race_profile_reads_teams() -> None:
    profile = profile_of(apply_show(CONFIG, "amazing race"), "amazing race")
    assert (profile.cast_kind, profile.card_kind, profile.source_lang, profile.cast_scope) == (
        "teams", "team", "en", "season")
    assert {"racer", "contestant", "host"} <= set(profile.core_roles)
    assert profile.transcribe_key() == ""  # English, ASR first: the transcript stamp stays the legacy one


def test_movie_profile_validates_and_turns_the_season_features_off(tmp_path: Path) -> None:
    before = copy.deepcopy(CONFIG)
    merged = apply_show(CONFIG, "movie")
    profile = ShowProfile.from_config(merged, "movie")
    assert profile == profile_of(merged, "movie") and profile.name == "movie"
    assert (profile.subtitles_first, profile.source_lang, profile.cast_scope, profile.merge_identities,
            profile.preserve_non_speech, profile.skip_op_ed.enabled, profile.cast_kind, profile.card_kind,
            profile.core_roles) == (True, "en", "season", True, True, False, "generic", "single",
                                    ("main", "supporting", "character"))
    assert merged["season_voices"]["enabled"] is False
    assert merged["voice_bank"] == {"enabled": False, "identities": False, "stitch": False}
    assert merged["nonpersons"]["tribes"] is False and merged["mix"]["block_minutes"] == 15.0
    assert language_problems(merged, "accurate") == [] and language_problems(merged, "fast") == []
    assert profile.transcribe_key() != "" and profile.dub_key() == ""  # subtitles first; non-speech kept (default)
    check_show_profiles(CONFIG, [Path("/v/films/Heat.1995.mkv")], "movie", "accurate")
    # only by --show ("auto_match": false): the word "movie" in a path never selects the profile
    assert CONFIG["shows"]["movie"]["auto_match"] is False
    for path in ("/v/Movie/Heat.1995.mkv", "/v/films/Heat.1995.mkv", "/media/Movies/Survivor/Survivor.S20E01.mkv",
                 "/media/x/Survivor.S47E02.Moviefone.mkv", "/v/movie/The.Amazing.Race.S01E01.movie.mkv"):
        assert show_of(CONFIG, Path(path)) in (None, "amazing race") and show_of(CONFIG, Path(path), "movie") == "movie"
    assert show_of(CONFIG, Path("/media/Movies/Survivor/Survivor.S20E01.mkv")) is None
    assert show_of(CONFIG, Path("/media/x/Survivor.S47E02.Moviefone.mkv")) is None
    assert show_of(CONFIG, Path("/v/movie/The.Amazing.Race.S01E01.movie.mkv")) == "amazing race"
    assert show_of(CONFIG, Path("/v/Movie/Heat.1995.mkv"), "none") is None
    # a show without the key (or with true) is found by the path as before
    shows = {"shows": {"movie": {"settings": {}}, "heat": {"auto_match": True}, "ronin": {"auto_match": False}}}
    assert show_of(shows, Path("/v/Movie/Heat.1995.mkv")) == "movie"
    assert show_of(shows, Path("/v/films/Heat.1995.mkv")) == "heat"
    assert show_of(shows, Path("/v/films/Ronin.1998.mkv")) is None
    assert show_of(shows, Path("/v/films/Ronin.1998.mkv"), "ronin") == "ronin"
    assert show_of(CONFIG, Path("/v/films/Heat.1995.mkv"), "movie") == "movie"
    assert show_of(CONFIG, Path("/v/Survivor.S20E01.mkv")) is None
    assert show_of(CONFIG, Path("/v/The.Amazing.Race.S01E01.mkv")) == "amazing race"
    episode = _episode(tmp_path, Path("/v/films/Heat.1995.mkv"), "movie")
    assert episode.profile.cast_kind == "generic" and episode.out == tmp_path / "movie.Heat.1995"
    assert "mix" in CONFIG and "block_minutes" not in CONFIG["mix"] and CONFIG == before  # only inside the profile


@pytest.mark.parametrize("block, message", [
    ({"cast_scope": "galaxy"}, "cast_scope"), ({"unknown": 1}, "unknown keys"), ({"source_lang": "Japanese"}, "source_lang"),
    ({"skip_op_ed": {"intervals": [[90, 10]]}}, "start < end"), ({"core_roles": []}, "core_roles"),
    ({"subtitles_first": "yes"}, "subtitles_first"),
])
def test_a_broken_profile_names_the_key(block: dict[str, Any], message: str) -> None:
    with pytest.raises(ShowProfileError, match=message):
        ShowProfile.from_config({"show": block})
    with pytest.raises(SystemExit):
        profile_of({"show": block}, "x")


def test_merge_identities_keys_must_agree() -> None:
    assert ShowProfile.from_config({"voice_bank": {"merge_identities": False}}).merge_identities is False
    with pytest.raises(ShowProfileError, match="disagree"):
        ShowProfile.from_config({"show": {"merge_identities": True}, "voice_bank": {"merge_identities": False}})


def test_skip_op_ed_forms() -> None:
    assert ShowProfile.from_config({"show": {"skip_op_ed": True}}).skip_op_ed == OpEdPolicy(enabled=True)
    policy = ShowProfile.from_config({"show": {"skip_op_ed": {"intervals": [[1300, 1390], [0, 90]],
                                                              "chapters": False}}}).skip_op_ed
    assert policy == OpEdPolicy(True, ((0.0, 90.0), (1300.0, 1390.0)), False, True)


# -- source language ---------------------------------------------------------------------------------------------

def test_an_english_only_backend_with_japanese_fails_early(tmp_path: Path) -> None:
    config = copy.deepcopy(CONFIG)
    config["shows"]["anime"]["settings"]["modes"] = {}  # base modes: accurate = cohere-transcribe + fuse
    merged = apply_show(config, "anime")
    problems = language_problems(merged, "accurate")
    assert any("cohere-transcribe" in p for p in problems) and any("fuse" in p for p in problems)
    assert language_problems(merged, "fast") == []  # whisper-large-v3 without fusion
    media = tmp_path / "Anime" / "Show" / "S01E01.mkv"
    with pytest.raises(SystemExit, match="cohere-transcribe"):
        check_show_profiles(config, [media], None, "accurate")
    check_show_profiles(CONFIG, [media], None, "accurate")  # the shipped anime profile pairs ja with Whisper
    check_show_profiles(CONFIG, [Path("/v/Survivor.S50E01.mkv")], None, "accurate")  # English: no check


def test_asr_backends_take_the_language_and_english_only_ones_refuse_it() -> None:
    from stt.asr import create_backend

    assert create_backend("whisper-large-v3", device="cpu", language="ja").language == "ja"
    assert create_backend("cohere-transcribe", device="cpu").language == "en"
    with pytest.raises(ValueError, match="only transcribes English"):
        create_backend("cohere-transcribe", device="cpu", language="ja")
    from stt import transcribe

    with pytest.raises(SystemExit):
        transcribe.main(["/nope.mkv", "--out", "/nope", "--language", "ja", "--asr", "cohere-transcribe"])


def test_translate_and_proofread_prompts_follow_the_source_language() -> None:
    from stt import translate

    assert translate.for_source(translate.SYSTEM_PROMPT) == translate.SYSTEM_PROMPT
    japanese = translate.for_source(translate.SYSTEM_PROMPT, "ja")
    assert "Japanese" in japanese and "English" not in japanese and 'field "en"' in japanese
    seen: list[str] = []

    class Client:
        def chat_json(self, system: str, prompt: str) -> dict[str, Any]:
            seen.append(system)
            return {"items": []}

    records = [{"index": 1, "start": 0, "end": 1000, "text": ["こんにちは"], "speaker": "S01"}]
    translate._proofread_batch(records, 0, 1, {1: "Привет"}, Client(), [], "", 0, "ja")  # type: ignore[arg-type]
    translate._proofread_batch(records, 0, 1, {1: "Привет"}, Client(), [], "", 0)  # type: ignore[arg-type]
    assert "translated from Japanese" in seen[0] and seen[1] == translate.PROOFREAD_PROMPT


def test_episode_passes_the_language_and_leaves_english_checks_out(tmp_path: Path) -> None:
    media = tmp_path / "Anime" / "Show" / "S01E01.mkv"
    episode = _episode(tmp_path, media)
    assert episode.show == "anime"
    with mock.patch("stt.transcribe.main") as main, mock.patch.object(Episode, "subtitle_source", return_value=None):
        episode.out.mkdir(parents=True)
        episode.transcribe()
    argv = main.call_args.args[0]
    assert argv[argv.index("--language") + 1] == "ja" and argv[argv.index("--asr") + 1] == "whisper-large-v3"
    assert "--fuse" not in argv and "--fill" not in argv and "--fill-subtitles" not in argv
    report = json.loads((episode.out / "subtitles_first.json").read_text(encoding="utf-8"))
    assert report["used"] is False and "no subtitles" in report["fallback"]  # the ASR transcript stays
    assert episode.subtitle_key().startswith("none:tr=")  # the policy is part of the transcript's stamp
    survivor = _episode(tmp_path, tmp_path / "Survivor.S50E01.mkv")
    with mock.patch("stt.transcribe.main") as main, mock.patch.object(Episode, "subtitle_source", return_value=None):
        survivor.transcribe()
    assert "--language" not in main.call_args.args[0] and survivor.subtitle_key() == "none"


# -- isolation of shows ------------------------------------------------------------------------------------------

def _two_shows() -> dict[str, Any]:
    config = copy.deepcopy(CONFIG)
    config["shows"]["other show"] = {"settings": {"show": {"cast_kind": "generic"}}}
    return config


def test_same_episode_name_in_two_shows_never_shares_folders_or_cast(tmp_path: Path) -> None:
    config = _two_shows()
    a = Episode(tmp_path / "A" / "Season 1" / "S01E01.mkv", tmp_path, _args("anime"), copy.deepcopy(config))
    b = Episode(tmp_path / "B" / "Season 1" / "S01E01.mkv", tmp_path, _args("other show"), copy.deepcopy(config))
    assert a.out != b.out and a.out.name == "anime.S01E01" and b.out.name == "other_show.S01E01"
    assert a.cast != b.cast and a.cast.name == "anime.cast.json"  # cast_scope show: one file for every season
    assert b.cast.name == "other_show.Season 1.cast.json" and b.voice_bank.name == "other_show.Season 1.voices.json"
    survivor = Episode(Path("/v/Season 50/Survivor.S50E01.mkv"), tmp_path, _args(), copy.deepcopy(config))
    assert survivor.out == tmp_path / "Survivor.S50E01" and survivor.cast.name == "Season 50.cast.json"
    race = Path("/v/The Amazing Race Season 1/The.Amazing.Race.S01E01.mkv")
    assert episode_name(race, "amazing race") == race.stem and season_stem(race, "amazing race") == race.parent.name
    # show name only in parent folder must STILL prefix output folder so /v/anime/S01E01 and /v/other show/S01E01 stay apart
    p_anime = Episode(Path("/v/anime/S01E01.mkv"), tmp_path, _args(), copy.deepcopy(config))
    p_other = Episode(Path("/v/other show/S01E01.mkv"), tmp_path, _args(), copy.deepcopy(config))
    assert p_anime.out.name == "anime.S01E01" and p_other.out.name == "other_show.S01E01" and p_anime.out != p_other.out


def test_show_merge_identities_false_propagates_without_voice_bank_key(tmp_path: Path) -> None:
    import stt.speakers as speakers_mod

    config = copy.deepcopy(CONFIG)
    config["shows"]["onlyshow"] = {"settings": {"show": {"merge_identities": False}}}
    ep = Episode(tmp_path / "onlyshow" / "S01E01.mkv", tmp_path / "out", _args("onlyshow"), config)
    assert ep.profile.merge_identities is False
    seen_speakers: list[list[str]] = []
    ep.out.mkdir(parents=True, exist_ok=True)
    (ep.out / "glossary.txt").write_text("", encoding="utf-8")
    (ep.out / "speakers.json").write_text("[]", encoding="utf-8")
    ep.voice_bank.parent.mkdir(parents=True, exist_ok=True)
    ep.voice_bank.write_text('{"schema": "stt-voice-bank-v1", "prints": []}', encoding="utf-8")
    ep.config["line_gender"] = False
    with mock.patch.object(speakers_mod, "main", side_effect=lambda a: seen_speakers.append(list(a))), \
            mock.patch.object(ep, "_find_cast", return_value=False):
        ep.speakers()
    assert "--no-merge-identities" in seen_speakers[0]
    mod_calls: list[tuple[str, list[str]]] = []
    with mock.patch.object(ep, "_module", side_effect=lambda name, mod, argv: mod_calls.append((name, list(argv)))):
        ep.config["voiceover"]["engines"]["f5"]["reference_language"] = "en"
        ep._speaker_voices()
    refresh_args = next(argv for name, argv in mod_calls if name == "voices_refresh")
    export_args = next(argv for name, argv in mod_calls if name == "voices")
    assert "--no-merge-identities" in refresh_args and "--no-merge-identities" in export_args


def test_subtitle_cache_keeps_shows_apart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    media = tmp_path / "v" / "S01E01.mkv"
    media.parent.mkdir()
    lines = [(i * 3.0, i * 3.0 + 2.0, f"You and I see the {i} and it is the day") for i in range(20)]
    (media.parent / "S01E01.srt").write_text(_srt(lines), encoding="utf-8")
    monkeypatch.setattr(subs, "embedded_candidates", lambda m, **k: [])
    cfg = {"online": False, "imdb": {"amazing race": "tt0285335", "survivor": "tt0239195"}, "archive": None}
    out = tmp_path / "out"
    first = subs.find_subtitles(media, out, cfg, show="amazing race")
    assert first is not None and first["searched"]["show"] == "amazing race"
    assert first["searched"]["imdb"] == "tt0285335"  # the forced show picks its id without its words in the path
    calls: list[int] = []
    monkeypatch.setattr(subs, "sidecar_candidates", lambda m, *a: calls.append(1) or [])
    assert subs.find_subtitles(media, out, cfg, show="amazing race") == first  # the same show: cached
    assert subs.find_subtitles(media, out, cfg, show="anime") is None and calls == [1]  # another show: searched again


def test_unknown_show_never_gets_the_survivor_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    imdb = {"amazing race": "tt0285335", "survivor": "tt0239195"}
    unknown = tmp_path / "Some.Other.Show.S01E01.mkv"
    assert not subs.show_allows(unknown, imdb, subs.ARCHIVE_IMDB)
    assert subs.show_allows(Path("/v/Survivor.S48E01.mkv"), imdb, subs.ARCHIVE_IMDB)
    assert not subs.show_allows(Path("/v/Survivor.S48E01.mkv"), imdb, subs.ARCHIVE_IMDB, show="amazing race")
    monkeypatch.setattr(subs, "embedded_candidates", lambda m, **k: [])
    monkeypatch.setattr(subs, "archive_candidates", lambda *a: pytest.fail("Survivor archive for an unknown show"))
    cfg = {"online": False, "imdb": imdb, "archive": str(tmp_path / "archive")}
    assert subs.find_subtitles(unknown, tmp_path / "out", cfg) is None


def test_japanese_subtitles_are_searched_in_japanese_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    media = tmp_path / "v" / "Show.S01E02.mkv"
    media.parent.mkdir()
    english = [(i * 3.0, i * 3.0 + 2.0, f"You and I see the {i} and it is the day") for i in range(20)]
    japanese = [(i * 3.0, i * 3.0 + 2.0, f"今日はいい天気ですね{i}") for i in range(20)]
    (media.parent / "Show.S01E02.en.srt").write_text(_srt(english), encoding="utf-8")
    monkeypatch.setattr(subs, "embedded_candidates", lambda m, **k: [])
    monkeypatch.setattr(subs, "archive_candidates", lambda *a: pytest.fail("the archive is English-only"))
    monkeypatch.setattr(subs, "online_candidates", lambda *a: pytest.fail("online sources are English-only"))
    cfg = {"online": True, "imdb": "tt0000001", "archive": str(tmp_path)}
    assert subs.find_subtitles(media, tmp_path / "o1", cfg, lang="ja") is None  # English text is no Japanese source
    (media.parent / "Show.S01E02.ja.srt").write_text(_srt(japanese), encoding="utf-8")
    found = subs.find_subtitles(media, tmp_path / "o2", cfg, lang="ja")
    assert found is not None and found["searched"]["lang"] == "ja" and found["path_or_url"].endswith(".ja.srt")
    assert subs.looks_language(_srt(japanese), "ja") and not subs.looks_language(_srt(english), "ja")


def test_subtitle_base_keys_its_index_by_language(tmp_path: Path) -> None:
    from stt import subtitle_base

    archive = tmp_path / "hunt"
    archive.mkdir()
    japanese = [(i * 3.0, i * 3.0 + 2.0, f"今日はいい天気ですね{i}") for i in range(20)]
    english = [(i * 3.0, i * 3.0 + 2.0, f"You and I see the {i} and it is the day") for i in range(20)]
    (archive / "ja.srt").write_text(_srt(japanese), encoding="utf-8")
    (archive / "en.srt").write_text(_srt(english), encoding="utf-8")
    rows = [{"season": 1, "episode": 1, "path": "ja.srt", "language": "ja"},
            {"season": 1, "episode": 1, "path": "en.srt"}]
    (archive / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    base = tmp_path / "base"
    subtitle_base.build(archive, base, "frieren", "tt9", lang="ja")
    subtitle_base.build(archive, base, "frieren", "tt9")
    ja_index = json.loads((base / "frieren.ja" / subs.BASE_INDEX).read_text(encoding="utf-8"))
    en_index = json.loads((base / "frieren" / subs.BASE_INDEX).read_text(encoding="utf-8"))
    assert ja_index["lang"] == "ja" and ja_index["episodes"]["S01E01"]["file"] == "frieren.ja/S01/S01E01.ja.srt"
    assert "lang" not in en_index and en_index["episodes"]["S01E01"]["file"] == "frieren/S01/S01E01.en.srt"
    media = Path("/v/Frieren.S01E01.mkv")
    assert subs.base_entry(base, media, "tt9", 1, 1, "ja")["folder"].endswith("frieren.ja")
    assert subs.base_entry(base, media, "tt9", 1, 1)["folder"].endswith("frieren")


# -- The Amazing Race: team cards, cast prompt, core roles -------------------------------------------------------

def test_team_cards_are_two_members_never_one_person() -> None:
    card = onscreen.parse_team_card("ROB & BRENNAN", "BEST FRIENDS")
    assert card == {"kind": "team_card", "text": "ROB & BRENNAN", "members": ["Rob", "Brennan"],
                    "descriptor": "BEST FRIENDS"}
    assert onscreen.parse_team_card("Kelly and Jon")["members"] == ["Kelly", "Jon"]  # type: ignore[index]
    assert onscreen.parse_team_card("ROB") is None and onscreen.parse_team_card("DAY 3") is None
    assert onscreen.parse_team_card("Rob & Rob") is None
    same = onscreen.team_candidates(["Rob", "Brennan"], "male", {"rob": "male", "brennan": "male"})
    assert same["ambiguous"] and same["candidates"] == ["Rob", "Brennan"]
    mixed = onscreen.team_candidates(["Kelly", "Jon"], "female", {"kelly": "female", "jon": "male"})
    assert not mixed["ambiguous"] and mixed["candidates"] == ["Kelly"] and mixed["by"] == "gender"


def test_team_card_hints_on_screen(tmp_path: Path) -> None:
    from stt.assemble import on_screen_hints
    from stt.diarize import Diarization, Turn
    from stt.types import Word

    diarization = Diarization(turns=[Turn(0.0, 5.0, "A"), Turn(5.0, 9.0, "B")])
    words = [Word(1.0, 1.5, "Go", speaker="A"), Word(6.0, 6.5, "Hi", speaker="B")]
    ocr = {"cards": [{"start": 1.0, "end": 3.0, "kind": "name_card", "text": "KELLY & JON"},
                     {"start": 6.0, "end": 7.0, "kind": "name_card", "text": "ROB & BRENNAN"}]}
    plain = on_screen_hints(ocr, words, diarization)
    assert plain == {"A": ["name_card: KELLY & JON"], "B": ["name_card: ROB & BRENNAN"]}  # Survivor: unchanged
    hints = on_screen_hints(ocr, words, diarization, team_cards=True, speaker_genders={"A": "female", "B": "male"},
                            member_genders={"kelly": "female", "jon": "male", "rob": "male", "brennan": "male"})
    assert hints["A"] == ["team_card: KELLY & JON -> Kelly (the member of the voice's gender)"]
    assert hints["B"][0].startswith("team_card: ROB & BRENNAN (team card: one of Rob, Brennan")


def test_a_team_named_as_one_speaker_is_undone() -> None:
    from stt.speakers import team_names

    cast = {"cast": [{"name": "Rob Frisbee", "gender": "male"}, {"name": "Brennan Swain", "gender": "male"},
                     {"name": "Kelly Parks", "gender": "female"}, {"name": "Jon Weiss", "gender": "male"}]}
    speakers = [{"id": "S01", "name": "Rob & Brennan", "gender": "male"},
                {"id": "S02", "name": "Kelly and Jon", "gender": "female"},
                {"id": "S03", "name": "Phil Keoghan", "gender": "male"},
                {"id": "S04", "name": "Rob & Brennan", "gender": "male"}]
    notes = team_names(speakers, cast, protected=frozenset({"S04"}))
    assert speakers[0]["name"] is None and speakers[0]["team_members"] == ["Rob Frisbee", "Brennan Swain"]
    assert speakers[1]["name"] == "Kelly Parks" and speakers[1]["name_source"] == "team_card"
    assert speakers[2]["name"] == "Phil Keoghan" and "team_members" not in speakers[2]
    assert speakers[3]["name"] == "Rob & Brennan"  # a manual name stays
    assert len(notes) == 2


def test_episode_asks_for_team_cards_only_for_team_shows(tmp_path: Path) -> None:
    def argv(media: Path) -> list[str]:
        episode = _episode(tmp_path, media)
        with mock.patch("stt.speakers.main") as main, \
                mock.patch("stt.season_voices.restore_first_pass", return_value=False), \
                mock.patch.object(Episode, "_module"), mock.patch.object(Episode, "_find_cast", return_value=False), \
                mock.patch.object(Episode, "_host_speakers"), mock.patch.object(Episode, "llm", return_value="m"):
            try:
                episode.speakers()
            except Exception:  # noqa: BLE001 - only the naming call matters
                pass
        return main.call_args.args[0]

    assert "--team-cards" in argv(Path("/v/The.Amazing.Race.S01E01.mkv"))
    assert "--team-cards" not in argv(Path("/v/Survivor.S20E01.mkv"))
    assert "--no-merge-identities" in argv(tmp_path / "Anime" / "X" / "S01E01.mkv")


@pytest.mark.parametrize("kind, words", [
    ("teams", ["racer", "Never list a team"]), ("anime", ["character", "voice actor", "not of the voice actor"]),
    ("generic", ["main cast", "Host"]),
])
def test_cast_prompts_per_kind_of_show(kind: str, words: list[str]) -> None:
    assert cast_mod.cast_prompt() == cast_mod.SYSTEM_PROMPT  # Survivor: exactly the old prompt
    prompt = cast_mod.cast_prompt(kind)
    assert all(w in prompt for w in words) and "tribe" not in prompt.lower() and "voted out" not in prompt
    whole = cast_mod.cast_prompt(kind, "show")
    assert "all its seasons" in whole and "(they name the show)" in whole
    find, pick, cast_prompt = cast_mod.wiki_prompts(kind, "show")
    assert "cast or characters" in find and "sources" not in cast_prompt
    assert cast_mod.wiki_prompts() == (cast_mod.WIKI_FIND_PROMPT, cast_mod.WIKI_PICK_PROMPT, cast_mod.WIKI_CAST_PROMPT)


def test_find_cast_passes_the_kind_and_the_episode_its_scope(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []

    def lookup(client: Any, folder: str, file: str, heard: list[str], **options: Any) -> dict[str, Any]:
        seen.append(options)
        return {"show": "x", "season": "1", "cast": [{"name": f"P{i}"} for i in range(4)]}

    with mock.patch.object(cast_mod, "fetch_cast", side_effect=lookup), mock.patch.object(cast_mod, "OpenRouterClient"):
        found = cast_mod.find_cast(["m:online"], "Season 1", "S01E01.mkv", [], kind="teams")
        cast_mod.find_cast(["m:online"], "Season 50", "Survivor.S50E01.mkv", [])
    assert seen == [{"kind": "teams", "scope": "season"}, {}] and found["kind"] == "teams"
    episode = _episode(tmp_path, tmp_path / "Anime" / "X" / "S01E01.mkv")
    episode.out.mkdir(parents=True)
    with mock.patch("stt.cast.main") as main, mock.patch.object(Episode, "route", side_effect=lambda m: m):
        episode._find_cast()
    argv = main.call_args.args[0]
    assert argv[argv.index("--cast-kind") + 1] == "anime" and argv[argv.index("--cast-scope") + 1] == "show"


def test_core_roles_of_the_profile_make_racers_core() -> None:
    from stt.season_voices import SeasonVoices, core_people

    cast = {"cast": [{"name": "Rob Frisbee", "role": "Racer; team with Brennan"},
                     {"name": "Phil Keoghan", "role": "Host"}, {"name": "Rob's Mom", "role": "Guest"}]}
    voices = SeasonVoices(names=["Rob Frisbee", "Phil Keoghan", "Rob's Mom"], vectors=np.eye(3), counts=[1, 1, 1],
                          model="m", cast=cast)
    assert core_people(voices) == {"Phil Keoghan"}  # Survivor's roles: contestant or host
    voices.core_roles = ("racer", "contestant", "host")
    assert core_people(voices) == {"Rob Frisbee", "Phil Keoghan"}


def test_onscreen_prompt_per_kind_and_language() -> None:
    assert onscreen.system_prompt() == onscreen.SYSTEM_PROMPT
    for kind in ("teams", "anime", "generic"):
        prompt = onscreen.system_prompt(kind)
        assert "Survivor" not in prompt and "tribe" not in prompt.lower()
    assert "ROB & BRENNAN" in onscreen.system_prompt("teams")
    japanese = onscreen.system_prompt("anime", "ja")
    assert "You translate Japanese on-screen text" in japanese and "If the Japanese text" in japanese


# -- subtitles first ---------------------------------------------------------------------------------------------

def _asr_records() -> list[dict[str, Any]]:
    return [{"index": i + 1, "start": i * 3000, "end": i * 3000 + 2500, "duration": 2500, "text": ["asr"],
             "gender": "female" if i % 2 else "male", "speaker": f"S0{1 + i % 2}", "overlap": False, "ocr": False}
            for i in range(12)]


def test_subtitles_first_builds_cues_from_verified_subtitles(tmp_path: Path) -> None:
    from stt.subtitles_first import apply_subtitles_first

    (tmp_path / "subs.en.json").write_text(json.dumps(_asr_records()), encoding="utf-8")
    cues = [(i * 3.0 + 0.1, i * 3.0 + 2.2, f"<i>行こう{i}</i>") for i in range(12)]
    cues[3] = (9.1, 11.2, "[laughter]")
    srt = tmp_path / "subs.source.en.srt"
    srt.write_text(_srt(cues), encoding="utf-8")
    assert apply_subtitles_first(tmp_path, srt, preserve_non_speech=True) is True
    records = json.loads((tmp_path / "subs.en.json").read_text(encoding="utf-8"))
    assert len(records) == 12 and records[0]["text"] == ["行こう0"] and records[0]["start"] == 100
    assert records[1]["speaker"] == "S02" and records[1]["gender"] == "female"  # from the overlapping ASR line
    assert records[3].get("non_speech") is True and all(r["subtitle"] for r in records)
    assert len(json.loads((tmp_path / "subs.en.asr.json").read_text(encoding="utf-8"))) == 12


@pytest.mark.parametrize("cues, why", [
    (None, "no subtitles"), ([(0.0, 1.0, "one")], "only 1 cues"),
    ([(500.0 + i, 500.5 + i, f"line {i}") for i in range(12)], "cover"),
])
def test_subtitles_first_falls_back_to_the_asr(tmp_path: Path, cues: list[tuple[float, float, str]] | None,
                                               why: str) -> None:
    from stt.subtitles_first import apply_subtitles_first

    asr = _asr_records()
    (tmp_path / "subs.en.json").write_text(json.dumps(asr), encoding="utf-8")
    srt = None
    if cues is not None:
        srt = tmp_path / "subs.source.en.srt"
        srt.write_text(_srt(cues), encoding="utf-8")
    assert apply_subtitles_first(tmp_path, srt) is False
    assert json.loads((tmp_path / "subs.en.json").read_text(encoding="utf-8")) == asr
    assert why in json.loads((tmp_path / "subtitles_first.json").read_text(encoding="utf-8"))["fallback"]


def test_subtitles_first_limits_cues_to_partial_run_window_with_absolute_times(tmp_path: Path) -> None:
    from stt.subtitles_first import apply_subtitles_first

    # full 60 s subtitle file (20 cues), but partial ASR run only covered 15..32 s
    full_cues = [(i * 3.0, i * 3.0 + 2.0, f"Line {i}") for i in range(20)]
    srt = tmp_path / "subs.source.en.srt"
    srt.write_text(_srt(full_cues), encoding="utf-8")
    partial_asr = [{"index": n, "start": i * 3000, "end": i * 3000 + 2000, "text": [f"asr {i}"],
                    "speaker": f"S0{(i % 2) + 1}", "gender": "male"}
                   for n, i in enumerate(range(5, 11), start=1)]  # 15..32 s
    (tmp_path / "subs.en.json").write_text(json.dumps(partial_asr), encoding="utf-8")
    (tmp_path / "source.json").write_text(json.dumps({"start": 15.0, "duration": 17.0}), encoding="utf-8")

    assert apply_subtitles_first(tmp_path, srt) is True
    records = json.loads((tmp_path / "subs.en.json").read_text(encoding="utf-8"))
    assert len(records) == 6
    assert all(r["end"] > 15_000 and r["start"] < 32_000 for r in records)
    assert records[0]["start"] == 15_000 and records[-1]["end"] == 32_000  # absolute timestamps preserved
    assert all(r["speaker"] in ("S01", "S02") for r in records)  # no out-of-window speakerless cues


# -- non-speech events and the opening / ending ------------------------------------------------------------------

def _rec(index: int, start: int, end: int, text: str, **extra: Any) -> dict[str, Any]:
    return {"index": index, "start": start, "end": end, "text": [text], "text_en": [text], "gender": "male",
            "speaker": "S01", **extra}


VOICES = {"female": 1, "male": 2, "unknown": 2}


def test_non_speech_stays_original_sound_and_never_becomes_a_shout() -> None:
    from stt.show_events import is_non_speech

    assert all(is_non_speech(t) for t in ["[laughter]", "(applause)", "(LAUGHS)", "[cheering]", "[music]", "♪ la la ♪",
                                          "♪", "[laughs] [applause]", "[JEFF]"])  # a bare label is never said
    assert not any(is_non_speech(t) for t in ["(laughs) That was close", "Ha ha!", "Wow!"])
    records = [_rec(1, 0, 1000, "[laughter]"), _rec(2, 2000, 3000, "(applause)", overlap=True),
               _rec(3, 4000, 5000, "Let's go."), _rec(4, 6000, 7000, "Hmm", non_speech=True)]
    voiced, skipped = dub.plan(records, VOICES, non_speech=True)
    assert [r["text_en"] for r in voiced] == [["Let's go."]]
    assert {s["skip_reason"] for s in skipped} == {"non_speech"}
    assert [(s["start"], s["end"]) for s in skipped] == [(0, 1000), (2000, 3000), (6000, 7000)]
    assert crowd.groups(skipped) == []  # no generated crowd shouts
    legacy, _ = dub.plan(records, VOICES)
    assert len(legacy) == 4  # default: the old routing, every line voiced


def test_op_ed_lines_are_skipped_and_no_time_moves() -> None:
    records = [_rec(1, 1000, 3000, "La la la"), _rec(2, 89000, 92000, "Theme ends"), _rec(3, 95000, 97000, "Hello."),
               _rec(4, 1300500, 1302000, "Credits song")]
    op_ed = dub.parse_intervals("0-90,1300-1390")
    assert op_ed == [(0.0, 90.0), (1300.0, 1390.0)]
    voiced, skipped = dub.plan(records, VOICES, op_ed=op_ed)
    assert [s["index"] for s in skipped] == [1, 4] and {s["skip_reason"] for s in skipped} == {"op_ed"}
    # a line mostly after the opening (89-92 s, 1 s inside) is dialogue; absolute times are kept everywhere
    assert [(r["start"], r["end"]) for r in voiced] == [(89000, 92000), (95000, 97000)]
    assert [(s["start"], s["end"]) for s in skipped] == [(1000, 3000), (1300500, 1302000)]
    with pytest.raises(ValueError):
        dub.parse_intervals("90-10")


def test_op_ed_intervals_from_config_chapters_and_markers() -> None:
    from stt.show_events import op_ed_intervals

    chapters = [{"title": "Opening", "start": 0, "end": 89.5}, {"title": "Part A", "start": 89.5, "end": 700},
                {"title": "ED", "start": 1320, "end": 1410}]
    records = [_rec(1, 1400000, 1405000, "[OP]"), _rec(2, 5000, 6000, "Hi")]
    policy = OpEdPolicy(enabled=True, intervals=((80.0, 95.0),))
    assert op_ed_intervals(policy, records, chapters) == [(0.0, 95.0), (1320.0, 1410.0)]
    assert op_ed_intervals(OpEdPolicy(True, (), chapters=False, markers=False), records, chapters) == []
    assert op_ed_intervals(OpEdPolicy(), records, chapters) == []


def test_episode_dub_flags_follow_the_profile(tmp_path: Path) -> None:
    anime = _episode(tmp_path, tmp_path / "Anime" / "X" / "S01E01.mkv")
    anime.out.mkdir(parents=True)
    (anime.out / "source.json").write_text(json.dumps({"chapters": [{"title": "OP", "start": 0, "end": 90}]}),
                                           encoding="utf-8")
    assert anime._show_dub_argv() == ["--preserve-non-speech", "--op-ed", "0.000-90.000"]
    assert anime.dub_policy_changed()  # never made with these policies: the dubbing script is made again
    anime.dub_policy_stamp.parent.mkdir(parents=True)
    anime.dub_policy_stamp.write_text(anime.dub_policy_key() + "\n", encoding="utf-8")
    assert not anime.dub_policy_changed()
    survivor = _episode(tmp_path, tmp_path / "Survivor.S50E01.mkv")
    assert survivor._show_dub_argv() == ["--preserve-non-speech"] and survivor.profile.dub_key() == ""
    assert survivor.dub_policy_changed()  # f5 defaults use donor mode + split_mixed + gbv
    survivor.dub_policy_stamp.parent.mkdir(parents=True)
    survivor.dub_policy_stamp.write_text(survivor.dub_policy_key() + "\n", encoding="utf-8")
    assert not survivor.dub_policy_changed()
    survivor.engine = "vosk"
    assert not survivor.dub_policy_changed()  # non-f5 with no stamp = the defaults


# -- own voice for people without a clip ------------------------------------------------------------------------

def test_own_voice_serves_identities_person_ids_and_named_people_before_a_stand_in(tmp_path: Path) -> None:
    from voiceover.engine_f5 import voice_id

    cards = [{"id": "S1", "name": None, "identity": "V01", "gender": "female"},
             {"id": "S2", "name": None, "identity": None, "person_id": "P001", "gender": "male"},
             {"id": "S3", "name": "Rob Frisbee", "identity": None, "gender": "male"},
             {"id": "S4", "name": None, "identity": None, "gender": "male"}]
    episode = Episode.__new__(Episode)
    episode.media, episode.out = Path("e1.mkv"), tmp_path / "e1"
    episode.voice_bank = tmp_path / "Season 1.voices.json"
    pool = {"female": ["teratts:ru_f2"], "male": ["teratts:ru_m5"]}
    episode.config = {"voiceover": {"engines": {"f5": {"standin_pool": pool, "own_voice": {"enabled": True}}}}}
    episode.out.mkdir()
    (episode.out / "speakers.json").write_text(json.dumps(cards), encoding="utf-8")
    (episode.out / "subs.en.json").write_text(json.dumps([{"speaker": c["id"], "text": ["x"]} for c in cards]),
                                              encoding="utf-8")
    samples = {}
    for sid in ("S1", "S2", "S4"):
        samples[sid] = episode.out / "own_voice" / f"{sid}.ru.wav"
        samples[sid].parent.mkdir(exist_ok=True)
        sf.write(str(samples[sid]), np.zeros(2400, dtype=np.float32), 24000)

    def build(folder: Path, speakers: list[str], config: dict[str, Any], reasons: dict[str, str] | None = None,
              **_: Any) -> dict[str, Path]:
        assert sorted(speakers) == ["S1", "S2", "S3", "S4"]  # named, identity, person id and bare alike
        assert reasons is not None
        reasons["S3"] = "too little clean speech"
        return {sid: samples[sid] for sid in ("S1", "S2", "S4")}

    with mock.patch("stt.own_voice.build_voices", side_effect=build):
        voices = json.loads(episode._speaker_voices().read_text(encoding="utf-8"))
    assert voices["S1"] == voice_id(samples["S1"]) and voices["S2"] == voice_id(samples["S2"])
    assert voices["S4"] == voice_id(samples["S4"])
    assert voices["S3"] == "teratts:ru_m5"  # no sample: the season stand-in is the fallback
    standins = json.loads((tmp_path / "Season 1.references" / "standins.json").read_text(encoding="utf-8"))
    assert set(standins) == {"Rob Frisbee"}  # people with a sample take no pool voice
