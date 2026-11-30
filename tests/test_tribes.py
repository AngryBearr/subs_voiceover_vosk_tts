"""Tribe camps as a soft prior for who can speak (stt.tribes)."""

from __future__ import annotations

import numpy as np

from stt.boundaries import RelabelParams, _viterbi
from stt.tribes import camp_spans, card_tribe, cast_tribes, tribe_penalties
from stt.types import Word

CARDS = [
    {"start": 38.0, "end": 40.0, "kind": "name_card", "text": "B.B."},
    {"start": 300.0, "end": 303.0, "kind": "name_card", "text": "TAGI TRIBE"},
    {"start": 360.0, "end": 363.0, "kind": "name_card", "text": "PAGONG TRIBE"},
    {"start": 400.0, "end": 403.0, "kind": "name_card", "text": "MITCH", "descriptor": "CIVA TRIBE"},
    {"start": 700.0, "end": 703.0, "kind": "name_card", "text": "PAGONG", "descriptor": "DAY4"},
    {"start": 760.0, "end": 763.0, "kind": "name_card", "text": "TRIBAL COUNCIL"},
]
CAST = {"cast": [
    {"name": "Jeff Probst", "role": "Host"},
    {"name": "Sonja Christopher", "role": "Contestant; Tagi tribe; first voted out"},
    {"name": "Gretchen Cordy", "role": "Contestant; Pagong and Rattana tribes; seventh voted out"},
    {"name": "Mystery Guest", "role": "Contestant"},
]}


def test_tribes_come_from_the_roles() -> None:
    cast = {"cast": [*CAST["cast"], {"name": "Jan Gentry", "role": "Contestant; Chuay Gahn tribe; runner-up"},
                     {"name": "Clay Jordan", "role": "Contestant; Sook Jai, then Chuay Gahn tribes; voted out in episode 13"}]}
    assert cast_tribes(cast) == {"Sonja Christopher": {"tagi"}, "Gretchen Cordy": {"pagong", "rattana"},
                                 "Jan Gentry": {"chuay gahn"}, "Clay Jordan": {"sook jai", "chuay gahn"}}


def test_place_cards_name_one_tribe_despite_ocr_slips() -> None:
    tribes = {"tagi", "pagong", "kucha", "chuay gahn", "sook jai", "vula"}
    texts = ["TAGI TRIBE", "TAGITRIBE", "KUGHA TRIBE", "CHUAY GAHNTRIBE", "SOOK JAI TRIBE", "B.B.", "TRIBAL COUNCIL"]
    assert [card_tribe({"text": t}, tribes) for t in texts] == ["tagi", "tagi", "kucha", "chuay gahn", "sook jai", None, None]
    assert card_tribe({"text": "VULA", "descriptor": "DAY4"}, tribes) == "vula"
    assert card_tribe({"text": "MITCH", "descriptor": "CIVA TRIBE"}, tribes) is None  # a person's card


def test_camp_lasts_until_the_next_place_card_or_the_hold() -> None:
    spans = camp_spans(CARDS, {"tagi", "pagong", "rattana"}, hold_s=180.0)
    assert spans == [(300.0, 360.0, "tagi"), (360.0, 540.0, "pagong"), (700.0, 760.0, "pagong")]


def test_penalties_hit_only_people_of_other_tribes_at_a_camp() -> None:
    words = [Word(t, t + 0.3, "w") for t in (100.0, 310.0, 370.0, 710.0, 800.0)]
    out = tribe_penalties(words, CARDS, CAST, ["Jeff Probst", "Sonja Christopher", "Gretchen Cordy", "Mystery Guest"], 0.1)
    assert set(out) == {"Sonja Christopher", "Gretchen Cordy"}  # the host and people without a tribe: no prior
    assert list(out["Sonja Christopher"]) == [0.0, 0.0, -0.1, -0.1, 0.0]
    assert list(out["Gretchen Cordy"]) == [0.0, -0.1, 0.0, 0.0, 0.0]
    assert tribe_penalties(words, CARDS, CAST, ["Sonja Christopher"], 0.0) == {}


def test_bias_moves_a_close_call() -> None:
    words = [Word(i * 0.4, i * 0.4 + 0.3, f"w{i}") for i in range(4)]
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    emb = np.stack([0.52 * a + 0.48 * b] * 4)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    params = RelabelParams(switch_penalty=0.3)
    assert _viterbi(words, [None] * 4, emb, {"A": a, "B": b}, params) == ["A"] * 4
    assert _viterbi(words, [None] * 4, emb, {"A": a, "B": b}, params, bias={"A": np.full(4, -0.1)}) == ["B"] * 4


# ---------------------------------------------------------------- non-person guard (M5A: "KALO:" chorus in S50E04)
from stt.tribes import NonpersonGuard, cast_person, guard_names, is_nonperson_name, nonperson_names  # noqa: E402

S50 = {"cast": [
    {"name": "Jeff Probst", "aliases": ["Jeff"], "role": "Host"},
    {"name": "Jenna Lewis-Dougherty", "aliases": ["Jenna"], "role": "Contestant; Cila tribe; voted out in episode 1"},
    {"name": "Coach Wade", "aliases": ["Coach"], "role": "Contestant; Kalo and Manulevu tribes"},
    {"name": "Kyle Fraser", "aliases": ["Kyle"], "role": "Contestant; Vatu tribe"},
]}


def test_season_tribes_and_group_words_are_nobody() -> None:
    names = nonperson_names(S50)
    assert {"kalo", "kalo tribe", "cila", "vatu", "manulevu", "chorus", "all", "crowd"} <= names
    for label in ("KALO", "Kalo", "KALO TRIBE", "Kalo tribe members", "KALO & VATU", "Kalo and Cila", "Kalo + Vatu",
                  "Kalo / Vatu", "Kalo, Vatu", "The Kalo + Vatu Tribes", "SINGING CHORUS", "ALL", "EVERYONE", "CROWD",
                  "TRIBE", "Tribal Council", "MAN ON TV"):
        assert is_nonperson_name(label, cast=S50, nonpersons=names), label
    for mixed in ("Kalo + Smith", "Jeff & Kalo", "Rory / Amy"):
        assert not is_nonperson_name(mixed, cast=S50, nonpersons=names), mixed


def test_real_people_are_never_nobody() -> None:
    names = nonperson_names(S50)
    # out-of-cast real people (the show doctor, guests, archival speakers), cast members and the host label
    for name in ("Dr. Joe", "Barry", "Claudia", "Jim Kenniff", "Kalo Smith", "Jenna", "Coach", "Jeff Probst", "_HOST"):
        assert not is_nonperson_name(name, cast=S50, nonpersons=names), name
    assert not is_nonperson_name("Hello, Kalo", cast=S50, nonpersons=names)  # dialogue is no label of a group
    assert not is_nonperson_name("", cast=S50) and not is_nonperson_name(None, cast=S50)


def test_a_cast_member_wins_over_a_tribe_of_the_same_spelling() -> None:
    cast = {"cast": [*S50["cast"], {"name": "Kalo Brown", "aliases": [], "role": "Contestant; Vatu tribe"}]}
    assert cast_person("KALO", cast)["name"] == "Kalo Brown"
    assert not is_nonperson_name("KALO", cast=cast)  # a person in the cast, not the tribe
    assert is_nonperson_name("KALO TRIBE", cast=cast)  # the tribe card still names nobody
    assert cast_person("Kalo Tribe", cast) is None  # only one-word names match a word of a cast name


def test_bare_tribe_needs_the_cast_but_a_tribe_card_does_not() -> None:
    assert not is_nonperson_name("KALO")  # without a cast nobody knows Kalo is a tribe
    assert is_nonperson_name("KALO TRIBE") and is_nonperson_name("SINGING CHORUS")
    assert not is_nonperson_name("KALO", cast=S50, nonpersons=nonperson_names(S50, tribes=False))  # other shows
    assert is_nonperson_name("Pit Crew", nonpersons=nonperson_names(None, ["pit crew"]))  # a show's own words


def test_guard_settings_from_config_and_command_line() -> None:
    assert NonpersonGuard.from_config({}) == NonpersonGuard()  # on by default
    assert NonpersonGuard.from_config({"nonpersons": {"enabled": False}}) is None
    guard = NonpersonGuard.from_config({"nonpersons": {"tribes": False, "extra": ["Pit Crew"]}})
    assert guard == NonpersonGuard(tribes=False, extra=("Pit Crew",))
    assert guard.argv() == ["--nonpersons", "generic", "--nonperson-extra", "Pit Crew"]
    assert NonpersonGuard.from_args("generic", "Pit Crew") == guard
    assert NonpersonGuard.from_args("off", None) is None
    assert NonpersonGuard().argv() == ["--nonpersons", "cast"]
    assert "kalo" in (guard_names("cast", None, S50) or set()) and "kalo" not in (guard_names("generic", None, S50) or {"kalo"})
    assert guard_names("off", None, S50) is None
