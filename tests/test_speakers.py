"""Speaker cards: the LLM's ``mixed_with`` and what counts as a mixed card."""

from __future__ import annotations

from typing import Any

import pytest

from stt import speakers as sp


def _card(**extra: Any) -> dict[str, Any]:
    return {"id": "S01", "name": "Kelly", "gender": "female", "role": "contestant", "label_ru": "Келли",
            "same_as": None, "confidence": 0.9, **extra}


def test_prompt_describes_mixed_with() -> None:
    assert '"mixed_with"' in sp.SYSTEM_PROMPT


@pytest.mark.parametrize("value, expected", [(["S09", " TV announcer ", ""], ["S09", "TV announcer"]),
                                             ("S09", ["S09"]), (None, None), ([], None), ("  ", None), (3, None),
                                             ([True, "S09", False, "S09", 7], ["S09", "7"])])
def test_apply_cards_keeps_a_clean_mixed_with(value: Any, expected: list[str] | None) -> None:
    speakers = [{"id": "S01", "gender": "female", "mixed_with": ["old"]}]
    sp.apply_cards(speakers, [_card(mixed_with=value)])
    assert speakers[0].get("mixed_with") == expected


def test_a_partial_mix_is_still_one_person() -> None:
    card = {"id": "S01", "name": "Kelly", "role": "contestant (partially merged with S09)"}
    assert sp.is_partially_mixed(card) and not sp._is_mixed(card)
    named = {"id": "S01", "name": "Kelly", "role": "contestant", "mixed_with": ["S09"]}
    assert sp.is_partially_mixed(named) and not sp._is_mixed(named)
    assert sp.is_partially_mixed({"name": "Jeff", "role": "host, mostly Jeff but merged with a contestant"})


def test_groups_and_overrides_stay_mixed() -> None:
    assert sp._is_mixed({"role": "contestant; mixed-speaker cluster"})
    assert sp._is_mixed({"role": "merged contestant voices"})
    assert sp._is_mixed({"role": "contestant (partially merged with S09)", "mixed": True})
    assert sp._is_mixed({"name": None, "role": "contestant", "mixed_with": ["S09"]})  # unnamed + mixed_with
    crowd = {"name": "Tribe", "role": "crowd", "mixed_with": ["S03"]}
    assert not sp.is_partially_mixed(crowd) and sp._is_mixed(crowd)
    assert not sp._is_mixed({"name": "Kelly", "role": "contestant"})


def test_same_as_follows_a_partially_mixed_named_card() -> None:
    cards = [{"id": "S01", "name": "Kelly", "gender": "female", "role": "contestant (slightly mixed with S09)"},
             {"id": "S02", "name": None, "gender": "female", "role": "contestant", "same_as": "S01"}]
    sp.apply_same_as(cards)
    assert cards[1]["name"] == "Kelly"


def test_normalize_mixed_with_drops_bools_and_duplicates() -> None:
    assert sp.normalize_mixed_with([True, " S09", "S09", False, 4, None, "S03"]) == ["S09", "4", "S03"]


@pytest.mark.parametrize("role", ["contestant, mostly mixed", "mostly merged voices", "Mostly Mixed with S09"])
def test_mostly_mixed_is_a_mix_not_a_partial(role: str) -> None:
    card = {"name": "Kelly", "role": role, "mixed_with": ["S09"]}
    assert not sp.is_partially_mixed(card) and sp._is_mixed(card)


def test_named_card_whose_role_says_mixed_stays_mixed_s02e05() -> None:
    kimmi = {"name": "Kimmi", "role": "contestant; mixed-speaker cluster", "mixed_with": ["S09"]}
    kelly = {"name": "Kelly", "role": "merged contestant voices", "mixed_with": ["S09"]}
    for card in (kimmi, kelly):
        assert not sp.is_partially_mixed(card) and sp._is_mixed(card)


def test_partial_needs_a_name_and_no_group_role() -> None:
    unnamed = {"name": None, "role": "contestant (partially merged with S09)"}
    assert not sp.is_partially_mixed(unnamed) and sp._is_mixed(unnamed)
    group = {"name": "Tribe", "role": "background crowd (partially merged with S09)"}
    assert not sp.is_partially_mixed(group) and sp._is_mixed(group)
    assert not sp.is_partially_mixed({"name": "Kelly", "role": "contestant (partially merged)", "mixed": True})
