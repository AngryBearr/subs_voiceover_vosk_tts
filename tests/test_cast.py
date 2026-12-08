from __future__ import annotations

from typing import Any

from stt import cast as cast_module
from stt.cast import cast_text, check_speakers, find_cast, find_member
from stt.llm import OpenRouterClient

CAST: dict[str, Any] = {"show": "Survivor", "season": "29", "cast": [
    {"name": "Jeff Probst", "aliases": [], "gender": "male", "role": "host"},
    {"name": "Jon Misch", "aliases": ["John Misch"], "gender": "male", "role": "contestant",
     "relations": "dating Jaclyn Schultz"},
    {"name": "John Rocker", "aliases": [], "gender": "male", "role": "contestant"},
    {"name": "Jaclyn Schultz", "aliases": [], "gender": "female", "role": "contestant"},
    {"name": "Flick Palmateer", "aliases": ["Felicity Palmateer"], "gender": "female", "role": "contestant"},
    {"name": "Natalie Anderson", "aliases": [], "gender": "female", "role": "contestant",
     "relations": "twin of Nadiya Anderson"},
]}


def _speaker(sid: str, name: str | None, gender: str = "male") -> dict[str, Any]:
    return {"id": sid, "name": name, "gender": gender, "cues": 5}


def test_find_member_spellings_and_ambiguity() -> None:
    assert find_member("John Misch", CAST)["name"] == "Jon Misch"
    assert find_member("Jaclyn", CAST)["name"] == "Jaclyn Schultz"
    assert find_member("John Rocker", CAST)["name"] == "John Rocker"
    assert find_member("John", CAST) is None  # Jon Misch or John Rocker
    assert find_member("Nadiya Anderson", CAST) is None  # the twin is not in this cast


def test_check_speakers_spelling_gender_and_unknown() -> None:
    speakers = [_speaker("S1", "John Misch"), _speaker("S2", "Jaclyn Schultz", "male"),
                _speaker("S3", "Baylor Wilson", "female"), _speaker("S4", None), _speaker("S5", "Jeff Probst"),
                _speaker("S6", "Felicity Palmateer", "female")]
    notes = check_speakers(speakers, CAST)
    assert speakers[0]["name"] == "Jon Misch" and "cast_check" not in speakers[0]
    assert speakers[1]["cast_check"] == "cast says female" and speakers[1]["gender"] == "male"  # reported only
    assert speakers[2]["cast_check"] == "not in cast"
    assert "cast_check" not in speakers[3] and "cast_check" not in speakers[4]
    assert speakers[5]["name"] == "Felicity Palmateer"  # a nickname of the cast name: kept
    assert len(notes) == 3


def test_cast_text_lines() -> None:
    text = cast_text(CAST)
    assert text.startswith("Survivor 29:\n")
    assert "- Jon Misch (John Misch) - male, contestant; dating Jaclyn Schultz" in text


def test_online_model_without_json_mode(monkeypatch: Any) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    bodies: list[dict[str, Any]] = []

    def fake_post(self: OpenRouterClient, body: dict[str, Any], transport: str) -> dict[str, Any]:
        bodies.append(body)
        return {"choices": [{"message": {"content": '{"cast": []}'}}], "usage": {}}

    monkeypatch.setattr(OpenRouterClient, "_post", fake_post)
    OpenRouterClient("openrouter:openai/gpt-6-luna:online").chat_json("system", "user")
    OpenRouterClient("openrouter:openai/gpt-6-luna").chat_json("system", "user")
    assert "response_format" not in bodies[0] and bodies[1]["response_format"] == {"type": "json_object"}


def test_check_speakers_keeps_name_over_quoted_nickname() -> None:
    cast = {"cast": [{"name": "Bradley “Dale” Wentworth", "aliases": ["Dale Wentworth"], "gender": "male"}]}
    speakers = [_speaker("S1", "Dale Wentworth"), _speaker("S2", "Dale")]
    assert check_speakers(speakers, cast) == []
    assert [s["name"] for s in speakers] == ["Dale Wentworth", "Dale"]


def test_find_cast_falls_back_to_the_next_model(monkeypatch: Any) -> None:
    answers = {"a:online": RuntimeError("refused"), "b:online": {"cast": [{"name": "X"}]}, "c:online": CAST}

    def fake_fetch(client: Any, folder: str, file: str, heard: list[str]) -> dict[str, Any]:
        answer = answers[client]
        if isinstance(answer, Exception):
            raise answer
        return {**answer, "model": client, "usage": {}}

    monkeypatch.setattr(cast_module, "OpenRouterClient", lambda model, reasoning=None: model)
    monkeypatch.setattr(cast_module, "fetch_cast", fake_fetch)
    found = find_cast(["a:online", "b:online", "c:online"], "Season 29", "ep.mkv", [])
    assert found["model"] == "c:online" and len(found["failed"]) == 2
    import pytest

    with pytest.raises(RuntimeError, match="no model found the cast"):
        find_cast(["a:online", "b:online"], "Season 29", "ep.mkv", [])
    monkeypatch.setattr(cast_module, "wiki_cast", lambda client, *args: {**CAST, "model": client, "usage": {}})
    assert find_cast(["a:online", "opencode:openai/gpt-6.1-sol"], "Season 29", "ep.mkv", [])["model"] \
        == "opencode:openai/gpt-6.1-sol"  # no ":online": the Wikipedia article


class _Client:
    """Answers the three Wikipedia steps in turn and records the prompts."""

    def __init__(self, answers: list[dict[str, Any]]) -> None:
        self.answers, self.prompts, self.model = answers, [], "opencode:openai/gpt-6.1-sol"
        self.usage = OpenRouterClient("opencode:x").usage

    def chat_json(self, system: str, user: str) -> dict[str, Any]:
        self.prompts.append(user)
        return self.answers.pop(0)


def _wiki(params: dict[str, Any]) -> dict[str, Any]:
    if params["action"] == "query":
        hits = {"Survivor 51": ["Survivor 51", "List of Survivor (American TV series) contestants"],
                "Survivor season 51": ["Survivor 51"]}[params["srsearch"]]
        return {"query": {"search": [{"title": t, "snippet": "<b>Survivor</b> season"} for t in hits]}}
    assert params == {"action": "parse", "page": "Survivor 51", "prop": "wikitext", "redirects": 1}
    return {"parse": {"title": "Survivor 51", "wikitext": {
        "*": "==Contestants==\nAna Sani<ref name=\"a\">{{cite web|url=x}}</ref> and Devin Way<ref name=\"b\"/>"}}}


def test_wiki_cast_searches_picks_and_reads_the_article() -> None:
    client = _Client([{"queries": ["Survivor 51", "Survivor season 51"]}, {"title": "Survivor 51"},
                      {"show": "Survivor", "season": "51", "cast": [{"name": "Ana Sani"}, {"name": "Devin Way"}, {}]}])
    found = cast_module.wiki_cast(client, "Season_51", "Survivor.S51E01.mkv", ["Devin"], wiki=_wiki)
    assert [p["name"] for p in found["cast"]] == ["Ana Sani", "Devin Way"]
    assert found["sources"] == ["https://en.wikipedia.org/wiki/Survivor_51"]
    assert "- List of Survivor (American TV series) contestants:" in client.prompts[1]  # hits listed once each
    assert client.prompts[1].count("- Survivor 51:") == 1
    assert "Ana Sani and Devin Way" in client.prompts[2] and "cite web" not in client.prompts[2]  # no references


def test_wiki_cast_fails_without_the_seasons_article() -> None:
    import pytest

    client = _Client([{"queries": ["Survivor 51"]}, {"title": None}])
    with pytest.raises(RuntimeError, match="no Wikipedia article"):
        cast_module.wiki_cast(client, "Season_51", "Survivor.S51E01.mkv", [], wiki=_wiki)


SURVIVOR = {"cast": [
    {"name": "Jeff Probst", "aliases": ["Jeff"], "gender": "male", "role": "Host"},
    {"name": "B.B. Andersen", "aliases": ["B.B."], "gender": "male", "role": "Contestant"},
    {"name": "Dirk Been", "aliases": ["Dirk"], "gender": "male", "role": "Contestant"},
    {"name": "Sean Kenniff", "aliases": ["Sean"], "gender": "male", "role": "Contestant"},
    {"name": "Sue Hawk", "aliases": ["Susan Hawk", "Susan", "Sue"], "gender": "female", "role": "Contestant"},
    {"name": "Richard Hatch", "aliases": ["Richard", "Rich"], "gender": "male", "role": "Contestant; winner"},
    {"name": "Rudy Boesch", "aliases": ["Rudy"], "gender": "male", "role": "Contestant"},
    {"name": "Bryant Gumbel", "aliases": [], "gender": "male", "role": "Reunion host"},
    {"name": "Kelly Wiglesworth", "aliases": [], "gender": "female", "role": "Contestant"},
    {"name": "Kelly Smith", "aliases": [], "gender": "female", "role": "Contestant"},
]}


def test_member_for_label_first_names_nicknames_initials_and_host() -> None:
    from stt.cast import member_for_label

    def who(label: str) -> str | None:
        member = member_for_label(label, SURVIVOR)
        return member["name"] if member else None

    assert who("SEAN") == "Sean Kenniff" and who("DIRK") == "Dirk Been"
    assert who("B.B") == "B.B. Andersen" and who("B.B.") == "B.B. Andersen"  # initials, with or without the last dot
    assert who("RICH") == "Richard Hatch" and who("SUSAN") == "Sue Hawk"  # nicknames
    assert who("HATCH") == "Richard Hatch"  # a surname
    assert who("_HOST") == "Jeff Probst" and who("HOST") == "Jeff Probst"  # the main host, not the reunion host
    assert who("KELLY") is None  # two Kellys: ambiguous
    assert who("NOBODY") is None


def test_host_member_needs_one_host() -> None:
    from stt.cast import host_member

    assert host_member({"cast": [{"name": "A", "role": "Contestant"}]}) is None
    assert host_member({"cast": [{"name": "A", "role": "Host"}, {"name": "B", "role": "Host"}]}) is None
    assert host_member({"cast": [{"name": "B", "role": "Reunion host"}]})["name"] == "B"  # the only host there is


def test_subtitle_names_take_the_cast_spelling() -> None:
    from stt.speakers import apply_subtitle_names

    speakers = [{"id": "S1", "subtitle_person": "SEAN"}, {"id": "S2", "subtitle_person": "B.B"},
                {"id": "S3", "subtitle_person": "STRANGER"}, {"id": "S4", "subtitle_person": "DIRK", "name": "Dirk Been"}]
    apply_subtitle_names(speakers, SURVIVOR)
    assert [s["name"] for s in speakers] == ["Sean Kenniff", "B.B. Andersen", "Stranger", "Dirk Been"]
    assert speakers[0]["name_source"] == "subtitles" and "name_source" not in speakers[3]
    plain = [{"id": "S1", "subtitle_person": "SEAN"}]
    apply_subtitle_names(plain)  # without a cast: as before
    assert plain[0]["name"] == "Sean"


def test_first_name_and_initial_find_one_of_two_namesakes() -> None:
    from stt.cast import member_for_label

    cast = {"cast": [{"name": "Jeff Probst", "aliases": ["Jeff"], "role": "Host"},
                     {"name": "Jeff Varner", "aliases": ["Jeff"], "role": "Contestant"},
                     {"name": "Kel Gleason", "aliases": [], "role": "Contestant"}]}
    assert member_for_label("JEFF V.", cast)["name"] == "Jeff Varner"  # S02 subtitles tell the two Jeffs apart so
    assert member_for_label("JEFF P", cast)["name"] == "Jeff Probst"
    assert member_for_label("JEFF", cast) is None and member_for_label("KEL G.", cast)["name"] == "Kel Gleason"


# ---------------------------------------------------------------- tribes and groups are no speaker names (M5A)
TRIBAL: dict[str, Any] = {"cast": [
    {"name": "Jeff Probst", "aliases": ["Jeff"], "gender": "male", "role": "Host"},
    {"name": "Coach Wade", "aliases": ["Coach"], "gender": "male", "role": "Contestant; Kalo tribe"},
    {"name": "Kyle Fraser", "aliases": ["Kyle"], "gender": "male", "role": "Contestant; Vatu tribe"},
]}


def test_subtitle_label_of_a_tribe_names_nobody() -> None:
    from stt.speakers import apply_subtitle_names
    from stt.tribes import nonperson_names

    speakers = [{"id": "S28", "name": None, "subtitle_person": "KALO", "cues": 4},
                {"id": "S03", "name": None, "subtitle_person": "COACH", "cues": 9},
                {"id": "S07", "name": None, "subtitle_person": "BARRY", "cues": 3}]
    apply_subtitle_names(speakers, TRIBAL, {}, nonperson_names(TRIBAL))
    assert [s["name"] for s in speakers] == [None, "Coach Wade", "Barry"]  # a real guest outside the cast stays
    legacy = [{"id": "S28", "name": None, "subtitle_person": "KALO", "cues": 4}]
    apply_subtitle_names(legacy, TRIBAL, {})
    assert legacy[0]["name"] == "Kalo"  # without the guard: as before


def test_llm_and_bank_names_of_a_tribe_are_taken_but_a_manual_name_stays() -> None:
    from stt.speakers import reject_nonperson_names
    from stt.tribes import nonperson_names

    speakers = [
        {"id": "S28", "name": "Kalo", "name_source": "llm", "label_ru": "Кало", "role": "contestant group / singing chorus",
         "cues": 4, "voice_bank": [{"name": "Kalo", "score": 0.8}, {"name": "Coach Wade", "score": 0.7}]},
        {"id": "S09", "name": "Singing chorus", "name_source": "llm", "cues": 2},
        {"id": "S04", "name": "Dr. Joe", "name_source": "llm", "cues": 6},
        {"id": "S05", "name": "Kalo", "name_source": "manual", "cues": 6},
    ]
    notes = reject_nonperson_names(speakers, TRIBAL, nonperson_names(TRIBAL), protected=frozenset({"S05"}))
    assert [s["name"] for s in speakers] == [None, None, "Dr. Joe", "Kalo"]
    assert speakers[0]["rejected_name"] == "Kalo" and speakers[0]["label_ru"] == "Кало"  # the LLM's own label stays
    assert speakers[0]["voice_bank"] == [{"name": "Coach Wade", "score": 0.7}]
    assert len(notes) == 2
    assert reject_nonperson_names(speakers, TRIBAL, None) == []  # no guard: nothing happens


def test_naming_with_the_guard_leaves_a_tribe_chorus_unnamed_and_out_of_the_bank(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    from stt.speakers import name_speakers
    from stt.tribes import NonpersonGuard
    from stt.voice_bank import VoiceBank

    folder = tmp_path / "S50E04"
    folder.mkdir()
    cards = [{"id": "S01", "diarizer_label": "A", "name": None, "gender": "male", "cues": 2, "speech_s": 30.0,
              "embedding": [1.0, 0.0], "subtitle_person": "COACH"},
             {"id": "S02", "diarizer_label": "B", "name": None, "gender": "unknown", "cues": 2, "speech_s": 30.0,
              "embedding": [0.0, 1.0], "subtitle_person": "KALO"}]
    records = [{"index": 1, "start": 0, "end": 2000, "duration": 2000, "speaker": "S01", "text": ["Hello, Kalo."]},
               {"index": 2, "start": 3000, "end": 5000, "duration": 2000, "speaker": "S02", "text": ["I ain't worried about it"]}]
    (folder / "speakers.json").write_text(json.dumps(cards), encoding="utf-8")
    (folder / "subs.en.json").write_text(json.dumps(records), encoding="utf-8")
    cast_path = tmp_path / "Season_50.cast.json"
    cast_path.write_text(json.dumps(TRIBAL), encoding="utf-8")
    bank_path = tmp_path / "Season_50.voices.json"
    out = name_speakers(folder, "none", use_llm=False, cast_path=cast_path, bank_path=bank_path,
                        nonperson_guard=NonpersonGuard())
    assert [s["name"] for s in out] == ["Coach Wade", None]
    prints = VoiceBank.load(bank_path).prints
    assert [p["name"] for p in prints if p.get("name")] == ["Coach Wade"]  # no print of Kalo
    assert out[1].get("identity") in (None, *(p.get("identity") for p in prints))  # at most an anonymous voice
    saved = json.loads((folder / "subs.en.json").read_text(encoding="utf-8"))
    assert saved[0]["text"] == ["Hello, Kalo."] and saved[1]["text"] == ["I ain't worried about it"]  # text untouched
    # a person says it is a person: the manual override wins
    (folder / "speakers.override.json").write_text(json.dumps({"S02": {"name": "Kalo"}}), encoding="utf-8")
    out = name_speakers(folder, "none", use_llm=False, cast_path=cast_path, bank_path=bank_path,
                        nonperson_guard=NonpersonGuard())
    assert out[1]["name"] == "Kalo"


def test_find_member_exact_alias_and_distinct_cast_members() -> None:
    from stt.cast import distinct_cast_members, find_member, member_for_label

    tar_cast = {"cast": [
        {"name": "Brenda", "aliases": ["Brenda Mehta"], "gender": "female", "role": "Contestant"},
        {"name": "Brennan", "aliases": ["Brennan Swain"], "gender": "male", "role": "Contestant"},
        {"name": "Margaretta", "aliases": ["Margaretta Groark"], "gender": "female", "role": "Contestant"},
        {"name": "Margarita", "aliases": ["Margarita Mesa"], "gender": "female", "role": "Contestant"},
        {"name": "Sophie Segreti", "gender": "female", "role": "Contestant"},  # no aliases
        {"name": "Sophi Balerdi", "gender": "female", "role": "Contestant"},
        {"name": "Eric Macksoud", "gender": "male", "role": "Contestant"},
        {"name": "John Misch", "gender": "male", "role": "Contestant"},
    ]}
    assert find_member("Brenda Mehta", tar_cast)["name"] == "Brenda"
    assert find_member("Brennan", tar_cast)["name"] == "Brennan"
    assert find_member("Margaretta", tar_cast)["name"] == "Margaretta"
    assert find_member("Margarita", tar_cast)["name"] == "Margarita"
    assert find_member("Sophie", tar_cast)["name"] == "Sophie Segreti"
    assert find_member("Sophi", tar_cast)["name"] == "Sophi Balerdi"
    assert find_member("Jon", tar_cast)["name"] == "John Misch"
    assert distinct_cast_members("Brenda", "Brennan", tar_cast)
    assert distinct_cast_members("Margaretta", "Margarita", tar_cast)
    assert distinct_cast_members("Sophie", "Sophi Balerdi", tar_cast)
    assert not distinct_cast_members("Brenda", "Brenda Mehta", tar_cast)
    assert not distinct_cast_members("Brenda", "Unknown Person", tar_cast)
    # Short uncast SDH label ("ERIN") must not fuzzily hijack "Eric Macksoud"; "JON" still finds "John Misch".
    assert member_for_label("ERIN", tar_cast) is None
    assert member_for_label("JON", tar_cast)["name"] == "John Misch"
