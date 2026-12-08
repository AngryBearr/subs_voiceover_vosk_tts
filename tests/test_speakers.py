"""Speaker cards: the LLM's ``mixed_with``, what counts as a mixed card, and a sure voice against the LLM's gender."""

from __future__ import annotations

import json
from pathlib import Path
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


# -- the acoustic voice against an opposite LLM gender (Superman: Doomsday, S08 Dr. Murphy) -----------------------------

def _murphy(**extra: Any) -> dict[str, Any]:
    """The speaker as ``stt.transcribe`` wrote it: a sure female voice."""
    return {"id": "S08", "gender": "female", "gender_source": "voice", "gender_conf": 0.981, "clean_s": 22.76,
            "p_child": 0.002, "cues": 12, **extra}


def _murphy_card(**extra: Any) -> dict[str, Any]:
    """The LLM's card after a glossary note invented "Мужчина, учёный проекта Applecore"."""
    return {"id": "S08", "name": "Murphy", "gender": "male", "role": "scientist", "label_ru": "Мёрфи",
            "same_as": None, "confidence": 0.8, **extra}


def test_a_sure_voice_settles_an_opposite_llm_gender() -> None:
    speakers = [_murphy()]
    sp.apply_cards(speakers, [_murphy_card()])
    s = speakers[0]
    assert s["gender"] == "female" and s["gender_source"] == "voice_reconcile"
    assert s["llm_gender"] == "male" and s["voice_gender"] == "female"
    assert s["gender_conflict"] == {"llm": "male", "voice": "female", "conf": 0.981, "clean_s": 22.76,
                                    "p_child": 0.002, "resolved": "female", "reason": "high_conf_voice"}


def test_a_named_card_with_a_partial_mix_is_one_person_and_reconciled() -> None:
    speakers = [_murphy()]
    sp.apply_cards(speakers, [_murphy_card(mixed_with=["S03"])])
    assert not sp._is_mixed(speakers[0])
    assert speakers[0]["gender"] == "female" and speakers[0]["gender_source"] == "voice_reconcile"


@pytest.mark.parametrize("card", [_murphy_card(name=None, mixed_with=["S03"]),
                                  _murphy_card(role="merged voices of several scientists"),
                                  _murphy_card(role="background crowd", mixed_with=["S03"])])
def test_a_mixed_cluster_keeps_the_llm_gender(card: dict[str, Any]) -> None:
    speakers = [_murphy()]
    sp.apply_cards(speakers, [card])
    assert sp._is_mixed(speakers[0])
    assert speakers[0]["gender"] == "male" and speakers[0]["gender_source"] == "text"
    assert "gender_conflict" not in speakers[0]


def test_an_unknown_llm_gender_is_not_filled_from_the_voice() -> None:
    """A mixed cluster the LLM left unknown (Survivor S20E02 S06) stays unknown."""
    speakers = [_murphy()]
    sp.apply_cards(speakers, [_murphy_card(gender="unknown")])
    assert speakers[0]["gender"] == "unknown" and speakers[0]["gender_source"] == "unknown"
    assert speakers[0]["llm_gender"] == "unknown"


@pytest.mark.parametrize("extra", [{"gender_conf": 0.949}, {"clean_s": 4.9}, {"gender_conf": None},
                                   {"gender_conf": float("nan")}, {"clean_s": None}, {"clean_s": float("inf")},
                                   {"p_child": 0.5}, {"p_child": 0.9}, {"p_child": float("nan")},
                                   {"gender_conf": "0.99"}, {"gender": "unknown"}])
def test_weak_or_broken_voice_evidence_keeps_the_llm_gender(extra: dict[str, Any]) -> None:
    speakers = [_murphy(**extra)]
    sp.apply_cards(speakers, [_murphy_card()])
    assert speakers[0]["gender"] == "male" and speakers[0]["gender_source"] != "voice_reconcile"
    assert "gender_conflict" not in speakers[0]


def test_the_gates_take_their_exact_boundaries() -> None:
    speakers = [_murphy(gender_conf=0.95, clean_s=5.0, p_child=0.499)]
    sp.apply_cards(speakers, [_murphy_card()])
    assert speakers[0]["gender"] == "female"
    no_child = [{k: v for k, v in _murphy().items() if k != "p_child"}]  # no child estimate at all: no veto
    sp.apply_cards(no_child, [_murphy_card()])
    assert no_child[0]["gender"] == "female" and no_child[0]["gender_conflict"]["p_child"] is None


def test_the_cast_confirms_a_man_voiced_by_a_woman() -> None:
    cast = {"cast": [{"name": "Murphy", "gender": "male", "role": "scientist"},
                     {"name": "Lois Lane", "gender": "female", "role": "reporter"}]}
    speakers = [_murphy()]
    sp.apply_cards(speakers, [_murphy_card()], cast=cast)
    assert speakers[0]["gender"] == "male" and speakers[0]["gender_source"] == "text"
    # a cast that does not know the character (or says the voice's gender) does not protect the LLM
    for other in ({"cast": [{"name": "Lois Lane", "gender": "female"}]},
                  {"cast": [{"name": "Murphy", "gender": "female"}]}):
        speakers = [_murphy()]
        sp.apply_cards(speakers, [_murphy_card()], cast=other)
        assert speakers[0]["gender"] == "female"


def test_reconciliation_can_be_switched_off() -> None:
    speakers = [_murphy()]
    sp.apply_cards(speakers, [_murphy_card()], allow_voice_reconcile=False)
    assert speakers[0]["gender"] == "male" and speakers[0]["gender_source"] == "text"
    assert speakers[0]["llm_gender"] == "male"


def test_the_cli_flag_reaches_name_speakers() -> None:
    from unittest import mock

    for argv, expected in ((["folder", "--no-voice-gender-reconcile"], False), (["folder"], True)):
        with mock.patch.object(sp, "name_speakers") as named:
            sp.main(argv)
        assert named.call_args.kwargs["allow_voice_reconcile"] is expected


def test_a_rerun_shows_the_llm_the_voice_not_its_old_answer() -> None:
    speakers = [_murphy()]
    sp.apply_cards(speakers, [_murphy_card()], allow_voice_reconcile=False)  # gender is now the LLM's "male"
    records = [{"start": 0, "speaker": "S08", "text": ["Hello."]}]
    table = json.loads(sp.build_prompt(speakers, records).split("Speakers (acoustic estimates):\n", 1)[1]
                       .split("\n\nTranscript:", 1)[0])
    assert table[0]["voice_gender"] == "female" and table[0]["voice_gender_conf"] == 0.981
    # the same card applied again keeps the acoustic estimate and reconciles the same way
    sp.apply_cards(speakers, [_murphy_card()])
    assert speakers[0]["voice_gender"] == "female" and speakers[0]["gender"] == "female"
    # before any LLM run the voice estimate is in "gender"
    fresh = json.loads(sp.build_prompt([_murphy()], records).split("Speakers (acoustic estimates):\n", 1)[1]
                       .split("\n\nTranscript:", 1)[0])
    assert fresh[0]["voice_gender"] == "female"


def test_the_prompt_says_titles_and_glossary_notes_are_no_gender_evidence() -> None:
    assert "Glossary notes, honorifics and titles" in sp.SYSTEM_PROMPT
    assert "never override a high-confidence voice estimate" in sp.SYSTEM_PROMPT


def _episode(folder: Path, overrides: dict[str, Any] | None = None) -> None:
    folder.mkdir()
    records = [{"index": 1, "speaker": "S08", "start": 0, "end": 1000, "text": ["We found the body."]}]
    (folder / "speakers.json").write_text(json.dumps([_murphy()]), encoding="utf-8")
    (folder / "subs.en.json").write_text(json.dumps(records), encoding="utf-8")
    if overrides is not None:
        (folder / "speakers.override.json").write_text(json.dumps(overrides), encoding="utf-8")


class _Client:
    def __init__(self, model: str, reasoning: str | None = None) -> None:
        from stt.llm import Usage

        self.usage = Usage()

    def chat_json(self, system: str, user: str, **_: Any) -> dict[str, Any]:
        return {"speakers": [_murphy_card()]}


def test_fresh_and_saved_llm_answers_reconcile_the_same(tmp_path: Path) -> None:
    from unittest import mock

    fresh = tmp_path / "fresh"
    _episode(fresh)
    with mock.patch.object(sp, "OpenRouterClient", _Client):
        first = sp.name_speakers(fresh, "m")
    saved = tmp_path / "saved"
    _episode(saved)
    (saved / "speakers.llm.json").write_text((fresh / "speakers.llm.json").read_text(encoding="utf-8"),
                                             encoding="utf-8")
    second = sp.name_speakers(saved, "m", use_llm=False, saved_llm=True)
    keys = ("gender", "gender_source", "llm_gender", "voice_gender", "gender_conflict")
    assert [{k: s.get(k) for k in keys} for s in first] == [{k: s.get(k) for k in keys} for s in second]
    assert first[0]["gender"] == "female" and first[0]["gender_source"] == "voice_reconcile"
    for folder in (fresh, saved):  # the lines follow the reconciled card
        assert json.loads((folder / "subs.en.json").read_text(encoding="utf-8"))[0]["gender"] == "female"
    off = sp.name_speakers(saved, "m", use_llm=False, saved_llm=True, allow_voice_reconcile=False)
    assert off[0]["gender"] == "male" and off[0]["voice_gender"] == "female"  # a rerun from the saved file


def test_a_manual_override_beats_even_a_sure_voice(tmp_path: Path) -> None:
    folder = tmp_path / "ep"
    _episode(folder, {"S08": {"gender": "male"}})
    (folder / "speakers.llm.json").write_text(json.dumps({"cards": [_murphy_card()]}), encoding="utf-8")
    out = sp.name_speakers(folder, "m", use_llm=False, saved_llm=True)
    assert out[0]["gender"] == "male" and out[0]["gender_source"] == "manual"
    assert out[0]["voice_gender"] == "female" and "gender_conflict" not in out[0]
    assert json.loads((folder / "subs.en.json").read_text(encoding="utf-8"))[0]["gender"] == "male"


def test_reconcile_runs_after_subtitle_names_cast_overrides_and_same_as(tmp_path: Path) -> None:
    import numpy as np

    # (a) Late subtitle naming + cast confirmation blocks reconciliation.
    ep_sub = tmp_path / "sub"
    ep_sub.mkdir()
    s08 = {**_murphy(), "subtitle_person": "MURPHY"}
    (ep_sub / "speakers.json").write_text(json.dumps([s08]), encoding="utf-8")
    (ep_sub / "subs.en.json").write_text(json.dumps([{"index": 1, "speaker": "S08", "start": 0, "end": 1000,
                                                      "text": ["Hi."]}]), encoding="utf-8")
    (ep_sub / "speakers.llm.json").write_text(json.dumps({"cards": [_murphy_card(name=None)]}), encoding="utf-8")
    cast_path = ep_sub / "cast.json"
    cast_path.write_text(json.dumps({"cast": [{"name": "Murphy", "gender": "male"}]}), encoding="utf-8")
    out = sp.name_speakers(ep_sub, "m", use_llm=False, saved_llm=True, cast_path=cast_path)
    assert out[0]["name"] == "Murphy" and out[0]["gender"] == "male" and out[0]["gender_source"] == "text"

    # (b) same_as follower syncs with reconciled target; manual target protects follower without making follower manual.
    ep_same = tmp_path / "same"
    ep_same.mkdir()
    follower = {**_murphy(), "id": "S12", "clean_s": 2.0, "gender_conf": 0.6}
    (ep_same / "speakers.json").write_text(json.dumps([_murphy(), follower]), encoding="utf-8")
    (ep_same / "subs.en.json").write_text(json.dumps([
        {"index": 1, "speaker": "S08", "start": 0, "end": 1000, "text": ["A"]},
        {"index": 2, "speaker": "S12", "start": 2000, "end": 3000, "text": ["B"]},
    ]), encoding="utf-8")
    cards = [_murphy_card(), {"id": "S12", "name": None, "gender": "male", "same_as": "S08", "confidence": 0.6}]
    (ep_same / "speakers.llm.json").write_text(json.dumps({"cards": cards}), encoding="utf-8")
    out_same = sp.name_speakers(ep_same, "m", use_llm=False, saved_llm=True)
    assert out_same[0]["gender"] == "female" and out_same[0]["gender_source"] == "voice_reconcile"
    assert out_same[1]["gender"] == "female" and out_same[1]["gender_source"] == "same_as"

    # Manual override on target protects even a high-confidence follower without copying gender_source="manual".
    ep_man = tmp_path / "man"
    ep_man.mkdir()
    strong_follower = {**_murphy(), "id": "S12"}
    (ep_man / "speakers.json").write_text(json.dumps([_murphy(), strong_follower]), encoding="utf-8")
    (ep_man / "subs.en.json").write_text(json.dumps([
        {"index": 1, "speaker": "S08", "start": 0, "end": 1000, "text": ["A"]},
        {"index": 2, "speaker": "S12", "start": 2000, "end": 3000, "text": ["B"]},
    ]), encoding="utf-8")
    (ep_man / "speakers.llm.json").write_text(json.dumps({"cards": cards}), encoding="utf-8")
    (ep_man / "speakers.override.json").write_text(json.dumps({"S08": {"gender": "male"}}), encoding="utf-8")
    out_man = sp.name_speakers(ep_man, "m", use_llm=False, saved_llm=True)
    assert out_man[0]["gender"] == "male" and out_man[0]["gender_source"] == "manual"
    assert out_man[1]["gender"] == "male" and out_man[1]["gender_source"] == "same_as"

    # (c) {"mixed": true} in speakers.override.json prevents reconcile on --saved-llm AND reverts on --no-llm.
    ep_mix = tmp_path / "mix"
    _episode(ep_mix)
    (ep_mix / "speakers.llm.json").write_text(json.dumps({"cards": [_murphy_card()]}), encoding="utf-8")
    first = sp.name_speakers(ep_mix, "m", use_llm=False, saved_llm=True)
    assert first[0]["gender"] == "female" and first[0]["gender_source"] == "voice_reconcile"
    (ep_mix / "speakers.override.json").write_text(json.dumps({"S08": {"mixed": True}}), encoding="utf-8")
    reverted = sp.name_speakers(ep_mix, "m", use_llm=False, saved_llm=False)
    assert reverted[0]["gender"] == "male" and reverted[0]["gender_source"] == "text"
    assert "gender_conflict" not in reverted[0]
    saved_mix = sp.name_speakers(ep_mix, "m", use_llm=False, saved_llm=True)
    assert saved_mix[0]["gender"] == "male" and "gender_conflict" not in saved_mix[0]

    # (d) numpy scalar floats are accepted by _finite.
    np_speaker = [_murphy(gender_conf=np.float32(0.981), clean_s=np.float64(22.76), p_child=np.float32(0.002))]
    sp.apply_cards(np_speaker, [_murphy_card()])
    assert np_speaker[0]["gender"] == "female" and np_speaker[0]["gender_source"] == "voice_reconcile"
