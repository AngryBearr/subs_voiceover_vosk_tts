"""Translation inputs: the signature that tells a rename from a real change, the update without a new translation,
the duration profile from a voice-over calibration, character style cards, the flags and timing log of stt.run."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from stt import gpu_budget, translate
from stt import run as run_mod
from stt.run import Episode


def _records() -> list[dict[str, Any]]:
    texts = ["Ana, nice to meet you.", "I was so tired.", "We go home now.", "I did it."]
    speakers = ["S01", "S02", "S01", "S02"]
    genders = ["female", "male", "female", "male"]
    return [{"index": n, "start": n * 3000, "end": n * 3000 + 2000, "duration": 2000, "text": [t], "speaker": s,
             "speaker_name": {"S01": "Ana", "S02": "Bob"}[s], "gender": g}
            for n, (t, s, g) in enumerate(zip(texts, speakers, genders), start=1)]


def _speakers() -> list[dict[str, Any]]:
    return [{"id": "S01", "name": "Ana", "label_ru": "Ана", "gender": "female", "cues": 2},
            {"id": "S02", "name": "Bob", "label_ru": "Боб", "gender": "male", "cues": 2}]


RU = {1: "Ана, приятно познакомиться.", 2: "Я так устал.", 3: "Мы идём домой.", 4: "Я сделал это."}


class Client:
    """Stands in for the LLM client: translates from ``RU``, fixes genders, counts the requests."""

    calls: list[str] = []

    def __init__(self, model: str = "x", **_: Any) -> None:
        self.model, self.usage = model, mock.Mock(cost=0.0, to_dict=lambda: {"calls": len(Client.calls)})

    def chat_json(self, system: str, user: str, **_: Any) -> dict[str, Any]:
        Client.calls.append(user)
        rows = [json.loads(x) for x in user.split("Lines:\n", 1)[1].splitlines()]
        if system == translate.GENDER_FIX_PROMPT:
            return {"items": [{"i": r["i"], "ru": r["ru"].replace("устал.", "устала.").replace("сделал ", "сделала ")
                               .replace("готова.", "готов.")} for r in rows]}
        return {"items": [{"i": r["i"], "ru": RU[r["i"]]} for r in rows if not r.get("ctx")]}


def _translated(folder: Path) -> None:
    """A finished translation of ``_records()`` in ``folder``."""
    (folder / "subs.en.json").write_text(json.dumps(_records(), ensure_ascii=False), encoding="utf-8")
    (folder / "speakers.json").write_text(json.dumps(_speakers(), ensure_ascii=False), encoding="utf-8")
    Client.calls = []
    with mock.patch.object(translate, "OpenRouterClient", Client):
        translate.main([str(folder), "--parallel", "1"])
    Client.calls = []


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _no_client() -> Any:
    raise AssertionError("no LLM request is expected")


def _sig(records: list[dict[str, Any]] | None = None, speakers: list[dict[str, Any]] | None = None,
         **context: Any) -> dict[str, Any]:
    """The signature ``translate.main`` saves with its default settings (``context`` replaces some of them)."""
    base: dict[str, Any] = {"glossary": "", "styles": None, "model": translate.DEFAULT_MODEL, "extend_s": 0.6,
                            "duration_model": translate.DurationModel.from_cps(14.0), "source_lang": "en"}
    return translate.translation_input_signature(_records() if records is None else records,
                                                 _speakers() if speakers is None else speakers, **{**base, **context})


def _update(folder: Path, records: list[dict[str, Any]], speakers: list[dict[str, Any]], factory: Any,
            **kwargs: Any) -> str | None:
    """``try_incremental_update`` under the settings of ``_translated``."""
    return translate.try_incremental_update(folder, records, speakers, factory, signature=_sig(records, speakers),
                                            **kwargs)


# -- the signature ---------------------------------------------------------------------------------------------------

def test_signature_ignores_names_and_follows_text_and_gender() -> None:
    base = translate.translation_input_signature(_records(), _speakers())
    assert len(base["text_sha1"]) == 16 and len(base["gender_sha1"]) == 16
    assert base["speaker_genders"] == {"S01": "female", "S02": "male"} and base["cue_genders"]["2"] == "male"
    renamed = [{**s, "name": "Anna", "label_ru": "Анна"} for s in _speakers()]
    records = [{**r, "speaker_name": "Anna"} for r in _records()]
    assert translate.translation_input_signature(records, renamed) == base
    other_gender = [{**s, "gender": "female"} for s in _speakers()]
    changed = translate.translation_input_signature(_records(), other_gender)
    assert changed["text_sha1"] == base["text_sha1"] and changed["gender_sha1"] != base["gender_sha1"]
    line = [{**r, "gender": "female"} if r["index"] == 2 else r for r in _records()]
    by_line = translate.translation_input_signature(line, _speakers())
    assert by_line["text_sha1"] == base["text_sha1"] and by_line["gender_sha1"] != base["gender_sha1"]
    for edit in ({"text": ["Another line."]}, {"start": 3100}, {"end": 5100}):
        edited = [{**r, **edit} if r["index"] == 1 else r for r in _records()]
        other = translate.translation_input_signature(edited, _speakers())
        assert other["text_sha1"] != base["text_sha1"] and other["gender_sha1"] == base["gender_sha1"]
        assert other["context_sha1"] == base["context_sha1"]


def test_signature_follows_every_condition_of_the_translation() -> None:
    base = _sig()
    assert len(base["context_sha1"]) == 16 and _sig() == base
    styles = {"S01": {"address": "вы"}, "Ana": {"address": "вы"}}
    for context in ({"glossary": "Tribal Council -> Совет племени"}, {"styles": styles}, {"model": "other/model"},
                    {"duration_model": translate.DurationModel.from_cps(12.0)},
                    {"duration_model": translate.DurationModel(0.12, 1 / 14.0)}, {"duration_model": None},
                    {"extend_s": 0.3}, {"source_lang": "ja"}):
        other = _sig(**context)
        assert other["context_sha1"] != base["context_sha1"], context
        assert other["text_sha1"] == base["text_sha1"] and other["gender_sha1"] == base["gender_sha1"]
    # only the cards of the speakers count, by id: a style of nobody here and a renamed speaker change nothing
    assert _sig(styles={"Carl": {"register": "slang"}}) == base and _sig(styles={}) == base
    renamed = [{**s, "name": "Anna"} for s in _speakers()]
    assert _sig(None, renamed, styles={"S01": {"address": "вы"}, "Anna": {"address": "вы"}}) == _sig(styles=styles)


def test_main_saves_the_signature(tmp_path: Path) -> None:
    _translated(tmp_path)
    usage = _read(tmp_path / "subs.ru.usage.json")
    assert usage["input_signature"] == _sig()


# -- the update without a new translation ------------------------------------------------------------------------------

def test_a_renamed_speaker_updates_the_fields_without_any_llm_request(tmp_path: Path) -> None:
    _translated(tmp_path)
    (tmp_path / "subs.ru.srt").unlink()
    records = [{**r, "speaker_name": "Robert", "person_id": "p7"} if r["speaker"] == "S02" else r for r in _records()]
    speakers = [{**s, "name": "Robert"} if s["id"] == "S02" else s for s in _speakers()]
    assert _update(tmp_path, records, speakers, _no_client) == "metadata_only"
    out = _read(tmp_path / "subs.ru.json")
    assert [r["text"] for r in out] == [[RU[n]] for n in (1, 2, 3, 4)]
    assert out[1]["speaker_name"] == "Robert" and out[1]["person_id"] == "p7" and out[0]["speaker_name"] == "Ana"
    assert out[1]["text_en"] == ["I was so tired."] and "budget_chars" in out[1] and "window_ms" in out[1]
    srt = (tmp_path / "subs.ru.srt").read_text(encoding="utf-8")
    assert RU[2] in srt and srt.count("-->") == 4
    usage = _read(tmp_path / "subs.ru.usage.json")
    assert usage["input_signature"] == _sig(records, speakers)
    assert usage["incremental"] == {"mode": "metadata_only"} and usage["model"]  # the rest of the usage is kept
    # a field the line no longer has does not survive from the old translation
    plain = [{k: v for k, v in r.items() if k != "person_id"} for r in records]
    assert _update(tmp_path, plain, speakers, _no_client) == "metadata_only"
    assert all("person_id" not in r for r in _read(tmp_path / "subs.ru.json"))


def test_a_changed_speaker_card_gender_needs_the_whole_translation(tmp_path: Path) -> None:
    """Other people's lines speak to or about the speaker ("она сказала", "ты готов"): the first-person check cannot
    see them, so a card that turned male/female means a new translation."""
    _translated(tmp_path)
    records = [{**r, "gender": "female"} if r["speaker"] == "S02" else r for r in _records()]
    speakers = [{**s, "gender": "female"} if s["id"] == "S02" else s for s in _speakers()]
    assert _update(tmp_path, records, speakers, _no_client) is None
    # the same through main --incremental: the whole translation runs, its lines carry their own gender
    (tmp_path / "subs.en.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "speakers.json").write_text(json.dumps(speakers, ensure_ascii=False), encoding="utf-8")
    with mock.patch.object(translate, "OpenRouterClient", Client):
        translate.main([str(tmp_path), "--parallel", "1", "--incremental"])
    sent = [json.loads(x) for x in Client.calls[0].split("Lines:\n", 1)[1].splitlines()]
    assert [(x["i"], x["g"]) for x in sent] == [(1, "female"), (2, "female"), (3, "female"), (4, "female")]
    usage = _read(tmp_path / "subs.ru.usage.json")
    assert "incremental" not in usage and usage["input_signature"]["speaker_genders"]["S02"] == "female"
    Client.calls = []
    assert _update(tmp_path, records, speakers, _no_client) == "metadata_only"  # up to date now


def test_one_line_heard_as_another_gender_asks_about_that_line_only(tmp_path: Path) -> None:
    _translated(tmp_path)
    records = [{**r, "gender": "female"} if r["index"] == 4 else r for r in _records()]
    assert _update(tmp_path, records, _speakers(), Client) == "gender_fix_only"
    asked = [json.loads(x) for x in Client.calls[0].split("Lines:\n", 1)[1].splitlines()]
    assert [x["i"] for x in asked] == [4]
    assert [r["text"][0] for r in _read(tmp_path / "subs.ru.json")] == [RU[1], RU[2], RU[3], "Я сделала это."]


def test_a_speaker_card_that_became_unknown_stays_incremental(tmp_path: Path) -> None:
    """A card that lost its gender asks no new references; the lines kept their own gender: the pattern finds nothing."""
    _translated(tmp_path)
    speakers = [{**s, "gender": "unknown"} if s["id"] == "S01" else s for s in _speakers()]
    assert _update(tmp_path, _records(), speakers, _no_client) == "gender_fix_only"
    incremental = _read(tmp_path / "subs.ru.usage.json")["incremental"]
    assert incremental["changed"] == [1, 3] and incremental["gender_flagged"] == 0


def test_a_new_speaker_id_does_not_force_the_whole_translation(tmp_path: Path) -> None:
    """Only a card present before and after counts as a changed card; line 4 moved to a new voice of its gender."""
    _translated(tmp_path)
    records = [{**r, "speaker": "S03"} if r["index"] == 4 else r for r in _records()]
    speakers = [*_speakers(), {"id": "S03", "name": None, "gender": "male", "cues": 1}]
    assert _update(tmp_path, records, speakers, _no_client) == "gender_fix_only"


def test_unknown_to_known_card_stays_incremental(tmp_path: Path) -> None:
    """Answering 'Who is this?' (unknown -> male/female) updates only that speaker's lines incrementally."""
    unknown_speakers = [{**s, "gender": "unknown"} if s["id"] == "S02" else s for s in _speakers()]
    unknown_records = [{**r, "gender": "unknown"} if r["speaker"] == "S02" else r for r in _records()]
    (tmp_path / "subs.en.json").write_text(json.dumps(unknown_records, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "speakers.json").write_text(json.dumps(unknown_speakers, ensure_ascii=False), encoding="utf-8")
    Client.calls = []
    with mock.patch.object(translate, "OpenRouterClient", Client):
        translate.main([str(tmp_path), "--parallel", "1"])
    Client.calls = []
    female_speakers = [{**s, "gender": "female"} if s["id"] == "S02" else s for s in _speakers()]
    female_records = [{**r, "gender": "female"} if r["speaker"] == "S02" else r for r in _records()]
    assert _update(tmp_path, female_records, female_speakers, Client) == "gender_fix_only"
    asked = [json.loads(x)["i"] for x in Client.calls[0].split("Lines:\n", 1)[1].splitlines()]
    assert asked == [2, 4]


def test_speaker_id_renumbering_stays_incremental_while_renumbered_recast_retranslates(tmp_path: Path) -> None:
    _translated(tmp_path)
    # 1. Pure speaker-ID swap (S01 <-> S02 with cues swapped to match) keeps everyone's gender -> stays incremental.
    swapped_speakers = [
        {"id": "S01", "name": "Bob", "gender": "male", "cues": 2},
        {"id": "S02", "name": "Ana", "gender": "female", "cues": 2},
    ]
    swapped_records = [{**r, "speaker": "S02" if r["speaker"] == "S01" else "S01"} for r in _records()]
    assert _update(tmp_path, swapped_records, swapped_speakers, _no_client) == "gender_fix_only"

    # 2. Genuine male -> female recast across renumbering (S02 M -> S03 F) triggers full translation.
    _translated(tmp_path)
    recast_speakers = [_speakers()[0], {"id": "S03", "name": "Bob", "gender": "female", "cues": 2}]
    recast_records = [{**r, "speaker": "S03", "gender": "female"} if r["speaker"] == "S02" else r for r in _records()]
    assert _update(tmp_path, recast_records, recast_speakers, _no_client) is None

    # 3. A 0-cue speaker card flipping male -> female does NOT trigger full translation.
    extra_before = [*_speakers(), {"id": "S09", "name": None, "gender": "male", "cues": 0}]
    (tmp_path / "subs.en.json").write_text(json.dumps(_records(), ensure_ascii=False), encoding="utf-8")
    (tmp_path / "speakers.json").write_text(json.dumps(extra_before, ensure_ascii=False), encoding="utf-8")
    with mock.patch.object(translate, "OpenRouterClient", Client):
        translate.main([str(tmp_path), "--parallel", "1"])
    extra_after = [*_speakers(), {"id": "S09", "name": None, "gender": "female", "cues": 0}]
    assert _update(tmp_path, _records(), extra_after, _no_client) == "gender_fix_only"

    # 4. Moving a single cue to an existing opposite-gender speaker stays incremental.
    _translated(tmp_path)
    moved_one = [{**r, "speaker": "S01", "gender": "female"} if r["index"] == 4 else r for r in _records()]
    assert _update(tmp_path, moved_one, _speakers(), Client) == "gender_fix_only"


def test_translation_payload_carries_the_line_gender() -> None:
    """Every line with a known gender of its own carries "g", also when it differs from its speaker card."""
    records = [{**r, "gender": "female"} if r["index"] == 4 else r for r in _records()]
    records[0] = {**records[0], "gender": "unknown"}
    Client.calls = []
    out = translate.translate_records(records, _speakers(), Client(), budgets={n: 40 for n in RU},  # type: ignore[arg-type]
                                      batch_size=10, context_size=0)
    assert out == RU
    sent = [json.loads(x) for x in Client.calls[0].split("Lines:\n", 1)[1].splitlines()]
    assert [x.get("g") for x in sent] == [None, "male", "female", "female"]
    assert "Speaker cards:" in Client.calls[0]


def test_system_and_proofread_prompts_put_speaker_gender_above_glossary_notes() -> None:
    prompt = translate.SYSTEM_PROMPT
    assert 'a line\'s "g"' in prompt and "speaker cards give the gender of everyone else" in prompt
    assert "a glossary note never changes a speaker's or a line's gender" in prompt
    assert "never a contradictory glossary note" in translate.PROOFREAD_PROMPT

    # shorten_pass also passes "g" for lines with a known gender.
    records = [{**r, "gender": "female"} if r["index"] == 4 else r for r in _records()]
    Client.calls = []
    translate.shorten_pass(records, _speakers(), dict(RU), Client(),  # type: ignore[arg-type]
                           budgets={1: 40, 2: 40, 3: 40, 4: 5}, tolerance=1.0)
    sent = [json.loads(x) for x in Client.calls[0].split("Lines:\n", 1)[1].splitlines() if not json.loads(x).get("ctx")]
    assert [(x["i"], x.get("g")) for x in sent] == [(4, "female")]


def test_a_line_whose_gender_changed_is_asked_even_when_the_pattern_sees_nothing(tmp_path: Path) -> None:
    """ "Я готова." has no past-tense verb after "я": the pattern misses it, the changed line is sent anyway."""
    _translated(tmp_path)
    ru = _read(tmp_path / "subs.ru.json")
    ru[2]["text"] = ["Я готова."]
    (tmp_path / "subs.ru.json").write_text(json.dumps(ru, ensure_ascii=False), encoding="utf-8")
    assert translate.gender_mismatches("Я готова.", "male") == []
    unknown = [{**r, "gender": "unknown"} if r["index"] == 1 else {**r, "gender": "male"} if r["index"] == 3 else r
               for r in _records()]
    assert _update(tmp_path, unknown, _speakers(), Client) == "gender_fix_only"
    asked = [json.loads(x) for x in Client.calls[0].split("Lines:\n", 1)[1].splitlines()]
    assert [(x["i"], x["g"], x["wrong"]) for x in asked] == [(3, "male", [])]  # an unknown gender is not asked about
    assert [r["text"][0] for r in _read(tmp_path / "subs.ru.json")] == [RU[1], RU[2], "Я готов.", RU[4]]
    incremental = _read(tmp_path / "subs.ru.usage.json")["incremental"]
    assert incremental["changed"] == [1, 3] and incremental["gender_flagged"] == 1 and incremental["gender_fixed"] == 1


def test_gender_fix_pass_adds_the_forced_lines_to_the_suspects() -> None:
    records = [{**r, "gender": "female"} if r["index"] == 2 else r for r in _records()]  # "Я так устал." of a woman
    Client.calls = []
    assert translate.gender_fix_pass(records, dict(RU), Client()) == (1, 1)  # type: ignore[arg-type]
    asked = [json.loads(x) for x in Client.calls[0].split("Lines:\n", 1)[1].splitlines()]
    assert [x["i"] for x in asked] == [2]
    Client.calls = []
    records = [{**r, "gender": "unknown"} if r["index"] == 3 else r for r in records]
    translated = dict(RU)
    result = translate.gender_fix_pass(records, translated, Client(), force_indices={1, 3})  # type: ignore[arg-type]
    asked = [json.loads(x) for x in Client.calls[0].split("Lines:\n", 1)[1].splitlines()]
    assert [(x["i"], x["wrong"]) for x in asked] == [(1, []), (2, ["Я так устал"])]  # 3: its gender is not known
    assert result == (2, 1) and translated[2] == "Я так устала."  # line 1 came back as it was: not counted as fixed


def test_no_stale_field_of_the_old_translation_survives(tmp_path: Path) -> None:
    _translated(tmp_path)
    ru = _read(tmp_path / "subs.ru.json")
    for row in ru:  # what an earlier English line had and the fresh one has not
        row.update(gender_by_voice="male", overlap=True, fill=True, non_speech=True, mixed_with="S09")
    (tmp_path / "subs.ru.json").write_text(json.dumps(ru, ensure_ascii=False), encoding="utf-8")
    records = [{**r, "review": ["hint"]} if r["index"] == 2 else r for r in _records()]
    assert _update(tmp_path, records, _speakers(), _no_client) == "metadata_only"
    out = _read(tmp_path / "subs.ru.json")
    for row, record in zip(out, records):
        assert set(row) == set(record) | {"text_en", "budget_chars", "window_ms"}
        assert row["text"] == [RU[row["index"]]] and row["text_en"] == record["text"]
    assert out[1]["review"] == ["hint"] and out[1]["budget_chars"] == ru[1]["budget_chars"]
    # the same when the genders changed
    for row in out:
        row.update(gender_by_voice="male", overlap=True)
    (tmp_path / "subs.ru.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    changed = [{**r, "gender": "female"} if r["index"] == 4 else r for r in _records()]
    assert _update(tmp_path, changed, _speakers(), Client) == "gender_fix_only"
    assert all("gender_by_voice" not in row and "overlap" not in row for row in _read(tmp_path / "subs.ru.json"))


def test_broken_old_files_need_the_whole_translation(tmp_path: Path) -> None:
    _translated(tmp_path)
    usage_path, ru_path = tmp_path / "subs.ru.usage.json", tmp_path / "subs.ru.json"
    usage, ru = _read(usage_path), _read(ru_path)
    changed = [{**r, "gender": "female"} if r["index"] == 4 else r for r in _records()]
    for key, broken in (("cue_genders", ["male"]), ("speaker_genders", "male"), ("cue_genders", None)):
        usage_path.write_text(json.dumps({**usage, "input_signature": {**usage["input_signature"], key: broken}}),
                              encoding="utf-8")
        assert _update(tmp_path, changed, _speakers(), _no_client) is None
    usage_path.write_text(json.dumps(usage), encoding="utf-8")
    for text in ("Я сделал это.", [], [5], None):  # the text of a line must be a list of strings
        rows = [{**row, "text": text} if row["index"] == 4 else row for row in ru]
        ru_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        assert _update(tmp_path, _records(), _speakers(), _no_client) is None
    ru_path.write_text(json.dumps(ru, ensure_ascii=False), encoding="utf-8")
    assert _update(tmp_path, _records(), _speakers(), _no_client) == "metadata_only"


@pytest.mark.parametrize("context", [
    {"glossary": "Ana -> Ана"}, {"styles": {"S01": {"address": "вы"}}}, {"model": "other/model"},
    {"duration_model": translate.DurationModel.from_cps(11.0)}, {"extend_s": 0.2}, {"source_lang": "ja"}])
def test_changed_conditions_need_the_whole_translation(tmp_path: Path, context: dict[str, Any]) -> None:
    _translated(tmp_path)
    before = (tmp_path / "subs.ru.json").read_bytes()
    assert translate.try_incremental_update(tmp_path, _records(), _speakers(), _no_client,
                                            signature=_sig(**context)) is None
    # without a signature the conditions are the function's defaults, not the ones main translated with
    assert translate.try_incremental_update(tmp_path, _records(), _speakers(), _no_client) is None
    assert (tmp_path / "subs.ru.json").read_bytes() == before
    usage = _read(tmp_path / "subs.ru.usage.json")
    usage["input_signature"].pop("context_sha1")  # a translation from before the conditions were signed
    (tmp_path / "subs.ru.usage.json").write_text(json.dumps(usage), encoding="utf-8")
    assert _update(tmp_path, _records(), _speakers(), _no_client) is None


def test_changed_text_or_missing_files_need_the_whole_translation(tmp_path: Path) -> None:
    assert _update(tmp_path, _records(), _speakers(), _no_client) is None  # nothing yet
    _translated(tmp_path)
    before = (tmp_path / "subs.ru.json").read_bytes()
    edited = [{**r, "text": ["I was very tired."]} if r["index"] == 2 else r for r in _records()]
    assert _update(tmp_path, edited, _speakers(), _no_client) is None
    assert _update(tmp_path, _records()[:3], _speakers(), _no_client) is None
    assert _update(tmp_path, _records(), _speakers(), _no_client, suffix=".other") is None
    assert (tmp_path / "subs.ru.json").read_bytes() == before
    usage = _read(tmp_path / "subs.ru.usage.json")
    usage.pop("input_signature")  # a translation from before the signature
    (tmp_path / "subs.ru.usage.json").write_text(json.dumps(usage), encoding="utf-8")
    assert _update(tmp_path, _records(), _speakers(), _no_client) is None


def test_main_incremental_skips_the_translation_and_plain_main_does_not(tmp_path: Path) -> None:
    _translated(tmp_path)
    speakers = [{**s, "name": "Robert"} if s["id"] == "S02" else s for s in _speakers()]
    (tmp_path / "speakers.json").write_text(json.dumps(speakers, ensure_ascii=False), encoding="utf-8")
    with mock.patch.object(translate, "OpenRouterClient", Client):
        translate.main([str(tmp_path), "--parallel", "1", "--incremental"])
    assert Client.calls == [] and _read(tmp_path / "subs.ru.usage.json")["incremental"]["mode"] == "metadata_only"
    with mock.patch.object(translate, "OpenRouterClient", Client):
        translate.main([str(tmp_path), "--parallel", "1"])  # without the flag: the whole translation
    assert len(Client.calls) == 1 and "incremental" not in _read(tmp_path / "subs.ru.usage.json")
    Client.calls = []
    edited = [{**r, "text": ["We go home."]} if r["index"] == 3 else r for r in _records()]
    (tmp_path / "subs.en.json").write_text(json.dumps(edited, ensure_ascii=False), encoding="utf-8")
    with mock.patch.object(translate, "OpenRouterClient", Client):
        translate.main([str(tmp_path), "--parallel", "1", "--incremental"])  # the text changed: translated again
    assert len(Client.calls) == 1


def test_main_incremental_translates_again_when_a_condition_changed(tmp_path: Path) -> None:
    _translated(tmp_path)
    glossary = tmp_path / "glossary.txt"
    glossary.write_text("Ana -> Ана", encoding="utf-8")
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"intercept": 0.1, "slope": 0.08}), encoding="utf-8")
    steps: list[list[str]] = [["--glossary", str(glossary)], ["--glossary", str(glossary), "--cps", "12"],
                              ["--glossary", str(glossary), "--cps", "12", "--extend", "0.3"],
                              ["--glossary", str(glossary), "--tts-profile", str(profile)],
                              ["--glossary", str(glossary), "--tts-profile", str(profile), "--model", "other/model"]]
    for extra in steps:
        for expected in (1, 0):  # the changed setting translates again; the same setting once more does not
            Client.calls = []
            with mock.patch.object(translate, "OpenRouterClient", Client):
                translate.main([str(tmp_path), "--parallel", "1", "--incremental", *extra])
            assert len(Client.calls) == expected, (extra, expected)
    glossary.write_text("Ana -> Анна", encoding="utf-8")  # an edited glossary
    (tmp_path / "character_styles.json").write_text(json.dumps({"Bob": {"register": "slang"}}), encoding="utf-8")
    for expected in (1, 0):
        Client.calls = []
        with mock.patch.object(translate, "OpenRouterClient", Client):
            translate.main([str(tmp_path), "--parallel", "1", "--incremental", *steps[-1]])
        assert len(Client.calls) == expected
    (tmp_path / "character_styles.json").write_text(json.dumps({"Bob": {"register": "formal"}}), encoding="utf-8")
    with mock.patch.object(translate, "OpenRouterClient", Client):
        translate.main([str(tmp_path), "--parallel", "1", "--incremental", *steps[-1]])
    assert len(Client.calls) == 1 and Client.calls[0].startswith(translate.STYLE_NOTE)  # an edited style card


# -- the duration profile ----------------------------------------------------------------------------------------------

def test_duration_profile_reads_both_formats(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"intercept": 0.3, "slope": 0.07}), encoding="utf-8")
    assert translate.DurationModel.from_profile(path) == translate.DurationModel(0.3, 0.07)
    path.write_text(json.dumps({"intercept": 0.3, "slope": 0.07, "target_syl_per_sec": 9.0}), encoding="utf-8")
    assert translate.DurationModel.from_profile(path) == translate.DurationModel(0.3, 0.07)  # as before, 1:1

    expected = translate.DurationModel(0.12, 1.0 / (5.0 * 2.45))
    calibration = {"calibration_version": 1, "target_syl_per_sec": 5.0, "rate": 1.1, "measured_syl_per_sec": 5.02,
                   "samples": [{"rate": 0.8, "syl_per_sec": 3.9}, {"rate": 1.4, "syl_per_sec": 6.2}]}
    path.write_text(json.dumps(calibration), encoding="utf-8")
    assert translate.DurationModel.from_profile(path) == expected
    path.write_text(json.dumps({"schema": "voiceover-calibration-v1", "inputs": {}, "calibration": calibration}),
                    encoding="utf-8")  # the file voiceover.pipeline writes into the voice-over folder
    model = translate.DurationModel.from_profile(path)
    assert model == expected and model.max_chars(3.0) == 35
    path.write_text(json.dumps({"samples": [{"syl_per_sec": 4.0}, {"syl_per_sec": 6.0}, {"syl_per_sec": 5.0}]}),
                    encoding="utf-8")
    assert translate.DurationModel.from_profile(path) == expected  # the median
    for voices in ([{"voice": "a", "syl_per_sec": 4.0}, {"voice": "b", "syl_per_sec": 6.0}],
                   {"a": {"syl_per_sec": 4.0}, "b": {"syl_per_sec": 6.0}}):
        path.write_text(json.dumps({"voices": voices}), encoding="utf-8")
        assert translate.DurationModel.from_profile(path) == expected


@pytest.mark.parametrize("data", [{}, [1, 2], {"target_syl_per_sec": 0}, {"target_syl_per_sec": -5},
                                  {"target_syl_per_sec": "fast"}, {"samples": []}, {"voices": [{"syl_per_sec": 0}]},
                                  {"intercept": 0.1}, {"intercept": True, "slope": 0.07},
                                  {"intercept": 0.1, "slope": True}, {"intercept": 0.1, "slope": 0},
                                  {"intercept": 0.1, "slope": -0.07}, {"intercept": "a", "slope": 0.07},
                                  {"intercept": 0.1, "slope": None}, {"target_syl_per_sec": True},
                                  {"voices": [{"syl_per_sec": True}]}])
def test_a_useless_profile_is_an_error(tmp_path: Path, data: Any) -> None:
    path = tmp_path / "p.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        translate.DurationModel.from_profile(path)
    for text in ('{"target_syl_per_sec": Infinity}', '{"target_syl_per_sec": NaN}',
                 '{"intercept": NaN, "slope": 0.07}', '{"intercept": 0.1, "slope": Infinity}',
                 '{"intercept": -Infinity, "slope": 0.07}'):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            translate.DurationModel.from_profile(path)


GOOD_PROFILE = json.dumps({"target_syl_per_sec": 5.0})


def test_no_calibration_is_taken_unless_the_config_asks(tmp_path: Path) -> None:
    """The default (``tts_profile`` not set): the flat rate, whatever calibration files lie around."""
    episode = tmp_path / "season" / "ep01"
    (episode / "voiceover.vosk").mkdir(parents=True)
    (episode / "voiceover.vosk" / "calibration.json").write_text(GOOD_PROFILE, encoding="utf-8")
    (episode.parent / "calibration.json").write_text(GOOD_PROFILE, encoding="utf-8")
    paths = {"season": str(episode.parent)}
    for value in ({"tts_profile": None}, {}, {"tts_profile": ""}):
        config: dict[str, Any] = {"translate": value, "voiceover": {"engine": "vosk"}, "paths": paths}
        assert translate.find_calibration_profile(episode, config) is None
        assert translate.find_calibration_profile(episode, config, engine="vosk") is None
    assert translate.find_calibration_profile(episode, {}) is None
    explicit = {"translate": {"tts_profile": "profiles/vosk.json"}}  # a path is returned as it is, checked when read
    assert translate.find_calibration_profile(episode, explicit) == translate.REPO_ROOT / "profiles/vosk.json"
    absolute = {"translate": {"tts_profile": str(tmp_path / "p.json")}}
    assert translate.find_calibration_profile(episode, absolute) == tmp_path / "p.json"


def test_auto_calibration_order_and_broken_files(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    episode = tmp_path / "out" / "ep01"
    episode.mkdir(parents=True)
    season_dir = tmp_path / "season"
    season_dir.mkdir()
    config: dict[str, Any] = {"translate": {"tts_profile": "auto"}, "voiceover": {"engine": "f5,teratts,vosk"}}
    assert translate.find_calibration_profile(episode, config) is None
    # the folder shared by every season (paths.season not set) is never looked in
    (episode.parent / "calibration.json").write_text(GOOD_PROFILE, encoding="utf-8")
    assert translate.find_calibration_profile(episode, config) is None
    with_season = {**config, "paths": {"season": str(season_dir)}}
    assert translate.find_calibration_profile(episode, with_season) is None
    (season_dir / "calibration.json").write_text(GOOD_PROFILE, encoding="utf-8")
    assert translate.find_calibration_profile(episode, with_season) == season_dir / "calibration.json"
    for engine in ("vosk", "teratts"):
        (episode / f"voiceover.{engine}").mkdir()
        (episode / f"voiceover.{engine}" / "calibration.json").write_text(GOOD_PROFILE, encoding="utf-8")
    teratts, vosk = (episode / f"voiceover.{e}" / "calibration.json" for e in ("teratts", "vosk"))
    assert translate.find_calibration_profile(episode, with_season) == teratts  # the config's engine order
    assert translate.find_calibration_profile(episode, with_season, engine="vosk") == vosk  # the lane's engine first
    assert translate.find_calibration_profile(episode, with_season, engine="f5") == teratts  # f5 has none: the order
    for broken in ("{}", "[broken", json.dumps({"target_syl_per_sec": 0}), json.dumps({"intercept": 1, "slope": -1})):
        caplog.clear()
        teratts.write_text(broken, encoding="utf-8")
        with caplog.at_level(logging.WARNING, logger="stt.translate"):
            assert translate.find_calibration_profile(episode, with_season) == vosk  # skipped, the next one is taken
        assert str(teratts) in caplog.text and "skipped" in caplog.text
    vosk.write_text("{}", encoding="utf-8")
    (season_dir / "calibration.json").write_text("{}", encoding="utf-8")
    assert translate.find_calibration_profile(episode, with_season) is None  # nothing usable: the flat rate


# -- character style cards ----------------------------------------------------------------------------------------------

def test_load_character_styles_layers(tmp_path: Path) -> None:
    episode = tmp_path / "season" / "ep01"
    episode.mkdir(parents=True)
    assert translate.load_character_styles(episode, _speakers()) == {}
    # a file beside the episode folder is not read by itself: the season's file comes with --styles only
    (episode.parent / "character_styles.json").write_text(json.dumps({"Ana": {"register": "slang"}}), encoding="utf-8")
    assert translate.load_character_styles(episode, _speakers()) == {}
    season = tmp_path / "S01.styles.json"
    season.write_text(json.dumps({
        "ana": {"register": "formal", "address": "вы", "volume": "loud", "notes": ""},
        "Боб": {"register": "formal", "notes": "an old sailor"}, "S02": {"address": "вы"},  # an id of another episode
        "Carl": {"register": "slang"}, "Empty": {}, "Odd": "text"}, ensure_ascii=False), encoding="utf-8")
    styles = translate.load_character_styles(episode, _speakers(), season)
    assert styles == {"S01": {"register": "formal", "address": "вы"}, "Ana": {"register": "formal", "address": "вы"},
                      "S02": {"register": "formal", "notes": "an old sailor"},
                      "Bob": {"register": "formal", "notes": "an old sailor"}}  # nobody else, no local id of the season
    # the episode's file wins over the season's, by name as well as by id; the card of speakers.json wins over both
    (episode / "character_styles.json").write_text(json.dumps({"Ana": {"address": "ты"}, "S02": {"notes": "young"}},
                                                              ensure_ascii=False), encoding="utf-8")
    speakers = [*_speakers()[:1], {**_speakers()[1], "style": {"honorifics": "-сан", "register": " casual "}}]
    styles = translate.load_character_styles(episode, speakers, season)
    assert styles["S01"] == {"register": "formal", "address": "ты"} == styles["Ana"]
    assert styles["S02"] == {"register": "casual", "notes": "young", "honorifics": "-сан"} == styles["Bob"]
    assert translate.load_character_styles(episode, speakers)["S01"] == {"address": "ты"}


def test_style_values_must_be_text(tmp_path: Path) -> None:
    card = {"register": True, "address": ["вы"], "honorifics": {"a": 1}, "notes": 5}
    assert translate._style(card) == {} and translate._style({**card, "notes": " calm "}) == {"notes": "calm"}
    assert translate._style("formal") == {} and translate._style(None) == {}
    speakers = [{**_speakers()[0], "style": card}, _speakers()[1]]
    assert translate.load_character_styles(tmp_path, speakers) == {}


def test_a_missing_or_broken_style_file(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with pytest.raises(FileNotFoundError):  # asked for by name: its absence is an error
        translate.load_character_styles(tmp_path, _speakers(), tmp_path / "absent.styles.json")
    extra = tmp_path / "S01.styles.json"
    for broken in ("[1]", "{broken"):
        extra.write_text(broken, encoding="utf-8")
        with pytest.raises(ValueError):
            translate.load_character_styles(tmp_path, _speakers(), extra)
    extra.write_text(json.dumps({"Bob": {"register": "slang"}}), encoding="utf-8")
    for broken in ("[1]", "{broken"):  # the file found by itself: a warning, the translation goes on
        (tmp_path / "character_styles.json").write_text(broken, encoding="utf-8")
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="stt.translate"):
            styles = translate.load_character_styles(tmp_path, _speakers(), extra)
        assert styles == {"S02": {"register": "slang"}, "Bob": {"register": "slang"}} and "skipped" in caplog.text


def test_main_counts_the_speakers_with_a_style(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _translated(tmp_path)
    same = {"register": "slang"}  # two speakers with the same card are two speakers
    (tmp_path / "character_styles.json").write_text(json.dumps({"Bob": same, "Ana": same}), encoding="utf-8")
    with mock.patch.object(translate, "OpenRouterClient", Client), caplog.at_level(logging.INFO, logger="stt.translate"):
        translate.main([str(tmp_path), "--parallel", "1"])
    assert "Character style cards: 2 speakers" in caplog.text


def test_shortening_keeps_the_style_cards() -> None:
    budgets = {r["index"]: 5 for r in _records()}
    Client.calls = []
    translate.shorten_pass(_records(), _speakers(), dict(RU), Client(), budgets=budgets,  # type: ignore[arg-type]
                           tolerance=1.0, styles={"S02": {"address": "ты"}})
    assert Client.calls[0].startswith(translate.STYLE_NOTE) and '"style": {"address": "ты"}' in Client.calls[0]
    Client.calls = []
    translate.shorten_pass(_records(), _speakers(), dict(RU), Client(), budgets=budgets,  # type: ignore[arg-type]
                           tolerance=1.0)
    assert Client.calls[0].startswith("Speaker cards:")  # no style: the request as before


def test_the_prompt_changes_only_when_a_speaker_of_the_lines_has_a_style() -> None:
    cards = translate.speaker_cards(_speakers())
    lines = [{"i": 1, "s": "S01", "en": "Hi.", "max": 20}]
    plain = translate.build_prompt(cards, "Ana -> Ана", lines)
    assert translate.build_prompt(cards, "Ana -> Ана", lines, {}) == plain
    assert translate.build_prompt(cards, "Ana -> Ана", lines, {"S02": {"register": "slang"}}) == plain  # not in the lines
    assert translate.build_prompt(cards, "Ana -> Ана", lines, {"S01": {}}) == plain
    assert "style" not in plain and plain.startswith("Speaker cards:")
    styled = translate.build_prompt(cards, "Ana -> Ана", lines, {"S01": {"register": "formal", "address": "вы"},
                                                                 "S02": {"register": "slang"}})
    assert styled.splitlines()[0] == translate.STYLE_NOTE and styled.splitlines()[1] == "Speaker cards:"
    sent = json.loads(styled.splitlines()[2])
    assert sent[0]["style"] == {"register": "formal", "address": "вы"} and "style" not in sent[1]
    assert styled.split("\n", 1)[1].replace(', "style": {"register": "formal", "address": "вы"}', "") == plain
    assert "style" not in cards[0]  # the cards given are not changed


def test_styles_reach_the_translation_and_the_proofreading(tmp_path: Path) -> None:
    styles = {"S02": {"address": "ты"}}
    budgets = {r["index"]: 60 for r in _records()}
    Client.calls = []
    translate.translate_records(_records(), _speakers(), Client(), budgets=budgets, batch_size=2,  # type: ignore[arg-type]
                                context_size=1, styles=styles)
    assert all(call.startswith(translate.STYLE_NOTE) for call in Client.calls) and len(Client.calls) == 2
    Client.calls = []
    translate.translate_records(_records(), _speakers(), Client(), budgets=budgets, batch_size=2,  # type: ignore[arg-type]
                                context_size=1)
    assert all(call.startswith("Speaker cards:") for call in Client.calls)
    Client.calls = []
    translate.proofread_pass(_records(), dict(RU), Client(), budgets=budgets, tolerance=1.15,  # type: ignore[arg-type]
                             speakers=_speakers(), styles=styles, parallel=1)
    assert Client.calls[0].startswith(translate.STYLE_NOTE)
    # main reads the episode's file
    _translated(tmp_path)
    (tmp_path / "character_styles.json").write_text(json.dumps({"Bob": {"register": "slang"}}), encoding="utf-8")
    with mock.patch.object(translate, "OpenRouterClient", Client):
        translate.main([str(tmp_path), "--parallel", "1"])
    assert Client.calls[0].startswith(translate.STYLE_NOTE) and '"style": {"register": "slang"}' in Client.calls[0]


# -- stt.run ------------------------------------------------------------------------------------------------------------

def _episode(tmp_path: Path, force: str | None = None, until: str = "translate", user_force: str | None = None,
             **config: Any) -> Episode:
    args = argparse.Namespace(season_glossary=None, force=force, until=until)
    if user_force is not None:
        args.user_force = user_force
    base = {"llm": {"model": "openai/gpt-6-luna"}, "on_screen": {"track": False},
            "translate": {"cps": 14.0, "extend": 0.6, "parallel": 2, "proofread": False, "tts_profile": None}}
    return Episode(Path("ep.mkv"), tmp_path, args, {**base, **config})


def _argv(episode: Episode) -> list[str]:
    with mock.patch.object(translate, "main") as main:
        episode.translate()
    return list(main.call_args[0][0])


def test_run_translates_incrementally_unless_the_stage_is_forced(tmp_path: Path) -> None:
    assert "--incremental" in _argv(_episode(tmp_path))
    assert "--incremental" in _argv(_episode(tmp_path, force="mix"))  # a later stage: translate is not forced
    assert "--incremental" in _argv(_episode(tmp_path, user_force="mix"))
    for stage in ("translate", "speakers", "glossary", "transcribe"):
        assert "--incremental" not in _argv(_episode(tmp_path, force=stage))
        # the season voices cleared args.force after their pass: what the user asked for still counts
        assert "--incremental" not in _argv(_episode(tmp_path, force=None, user_force=stage))


@pytest.mark.parametrize("with_season_voices", [False, True])
def test_run_all_keeps_the_force_of_the_user(tmp_path: Path, with_season_voices: bool) -> None:
    files = [tmp_path / "S01E01.mkv"]
    args = argparse.Namespace(season_voices_only=False, download_voice_model=False, engine="vosk", until="mix",
                              force="speakers", prepare=False)
    seen: dict[str, Any] = {}

    def lanes(_files: Any, _out: Any, lane_args: argparse.Namespace, *_: Any, **__: Any) -> None:
        seen.update(force=lane_args.force, user_force=lane_args.user_force)

    with mock.patch.object(run_mod, "season_voices_files", return_value=files if with_season_voices else []), \
            mock.patch.object(run_mod, "check_paid_steps"), mock.patch.object(run_mod, "check_subscription"), \
            mock.patch("stt.preflight.missing_envs", return_value=[]), \
            mock.patch.object(run_mod, "run_season_voices") as voices, mock.patch.object(run_mod, "run_lanes", lanes):
        run_mod.run_all(args, {"voiceover": {"engine": "vosk"}}, files, tmp_path)
    assert seen == {"force": None if with_season_voices else "speakers", "user_force": "speakers"}
    if with_season_voices:
        assert voices.call_args[0][2].user_force == "speakers"


def test_run_takes_a_calibration_only_when_asked_and_the_season_styles(tmp_path: Path) -> None:
    episode = _episode(tmp_path)
    styles = episode._styles_file()
    assert styles == episode.season.with_name(f"{episode.season.stem}.styles.json") and styles.parent == tmp_path
    assert styles.name != translate.STYLES_NAME and episode.season.stem in styles.name  # bound to the season
    for engine in ("vosk", "f5"):
        folder = tmp_path / "ep" / f"voiceover.{engine}"
        folder.mkdir(parents=True)
        (folder / "calibration.json").write_text(json.dumps({"target_syl_per_sec": 5.0 if engine == "vosk" else 6.0}),
                                                 encoding="utf-8")
    (tmp_path / "character_styles.json").write_text("{}", encoding="utf-8")  # shared by every season: not taken
    argv = _argv(episode)
    assert "--tts-profile" not in argv and "--styles" not in argv  # the default: the flat rate, as before
    styles.write_text("{}", encoding="utf-8")
    argv = _argv(episode)
    assert argv[argv.index("--styles") + 1] == str(styles) and "--tts-profile" not in argv
    auto = {"cps": 14.0, "extend": 0.6, "parallel": 2, "tts_profile": "auto"}
    argv = _argv(_episode(tmp_path, translate=auto, voiceover={"engine": "vosk,f5"}))
    assert argv[argv.index("--tts-profile") + 1] == str(tmp_path / "ep" / "voiceover.vosk" / "calibration.json")
    lane = _episode(tmp_path, translate=auto, voiceover={"engine": "vosk,f5"})
    lane.engine = "f5"  # the second lane translates for its own engine
    argv = _argv(lane)
    assert argv[argv.index("--tts-profile") + 1] == str(tmp_path / "ep" / "voiceover.f5" / "calibration.json")
    explicit = _episode(tmp_path, translate={"cps": 14.0, "extend": 0.6, "parallel": 2, "tts_profile": "p/vosk.json"})
    argv = _argv(explicit)
    assert argv[argv.index("--tts-profile") + 1] == str(run_mod.REPO_ROOT / "p/vosk.json")


def test_an_edited_style_file_runs_the_translation_again(tmp_path: Path) -> None:
    import os

    episode = _episode(tmp_path)
    _, outputs, inputs = episode.steps()["translate"]
    assert inputs == [episode.out / "character_styles.json", episode._styles_file()]
    episode.out.mkdir(parents=True)
    (episode.out / "subs.ru.json").write_text("[]", encoding="utf-8")
    episode.stamp("translate").parent.mkdir(parents=True)
    episode.stamp("translate").touch()
    assert episode.needed("translate", outputs, None, inputs) is False
    later = episode.stamp("translate").stat().st_mtime + 10
    for path in inputs:
        path.write_text("{}", encoding="utf-8")
        os.utime(path, (later, later))
        assert episode.needed("translate", outputs, None, inputs) is True
        path.unlink()
        assert episode.needed("translate", outputs, None, inputs) is False


def test_a_finished_stage_leaves_its_time_in_the_log(tmp_path: Path) -> None:
    assert not hasattr(run_mod, "record_stage_timing") and not hasattr(run_mod, "_TIMINGS_LOCK")  # one writer only
    path = tmp_path / "ep" / "logs" / "timings.json"
    episode = _episode(tmp_path)
    episode._execute("translate", lambda: None)
    episode.engine = "vosk"
    episode._execute("dub", lambda: None)
    data = _read(path)
    assert data["schema"] == "stage-timings-v1" and set(data["stages"]) == {"translate", "dub.vosk"}
    assert data["stages"]["dub.vosk"]["engine"] == "vosk" and data["stages"]["translate"]["runs"] == 1
    assert data["stages"]["translate"]["last_s"] >= 0
    episode._execute("translate", lambda: None)  # counted again, the other stage stays
    data = _read(path)
    assert data["stages"]["translate"]["runs"] == 2 and data["stages"]["dub.vosk"]["runs"] == 1
    episode.stamp("translate").unlink()
    with mock.patch.object(gpu_budget, "record_stage_timing", side_effect=OSError("disk full")) as record:
        episode._execute("translate", lambda: None)  # the log is a bonus: the stage still finishes
    assert episode.stamp("translate").exists() and record.call_args.kwargs == {"engine": None}


def test_gpu_overlap_passes_the_peaks_file(tmp_path: Path) -> None:
    episode = _episode(tmp_path, gpu={"parallel": "off"})
    with mock.patch.object(gpu_budget, "allow_overlap", return_value=True) as allow:
        assert episode.gpu_overlap("mix", uses_gpu=False) is True
    allow.assert_called_once_with("mix", "off", uses_gpu=False, peaks_file=tmp_path / "ep" / "logs" / "vram_peaks.json")
    assert "inspect" not in vars(run_mod)


def test_a_run_that_did_something_writes_its_summary(tmp_path: Path) -> None:
    summary = tmp_path / "ep" / "logs" / "run_summary.json"

    def stages(episode: Episode) -> dict[str, tuple[Any, ...]]:
        return {stage: (lambda: None, []) for stage in run_mod.STAGES}

    idle = _episode(tmp_path)
    with mock.patch.object(Episode, "steps", stages):
        idle.run()
    assert not summary.exists()  # every stage was done earlier: nothing to sum up
    busy = _episode(tmp_path, force="translate")
    with mock.patch.object(Episode, "steps", stages):
        busy.run()
    data = _read(summary)
    assert data["schema"] == "run-summary-v1" and [row["key"] for row in data["stages"]] == ["translate"]
    with mock.patch.object(Episode, "steps", stages), \
            mock.patch.object(gpu_budget, "build_run_summary", side_effect=OSError("disk full")) as build:
        _episode(tmp_path, force="translate").run()  # the summary is a bonus: the run still ends well
    assert build.call_args[0] == (tmp_path / "ep" / "logs" / "timings.json", tmp_path / "ep" / "logs" / "vram_peaks.json")


def test_non_speech_lines_never_reach_the_model_and_stay_out_of_the_srt(tmp_path: Path) -> None:
    records = _records()
    records.insert(2, {"index": 3, "start": 8000, "end": 8500, "duration": 500, "text": ["[ENGLISH SDH]"],
                       "speaker": "S01", "speaker_name": "Ana", "gender": "female", "non_speech": True})
    for n, record in enumerate(records, start=1):
        record["index"] = n
    ru = {1: RU[1], 2: RU[2], 4: RU[3], 5: RU[4]}  # line 3 has no translation: asking for it fails the test
    (tmp_path / "subs.en.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "speakers.json").write_text(json.dumps(_speakers(), ensure_ascii=False), encoding="utf-8")
    Client.calls = []
    with mock.patch.object(translate, "OpenRouterClient", Client), mock.patch.dict(RU, ru, clear=True):
        translate.main([str(tmp_path), "--parallel", "1"])
    asked = [json.loads(x)["i"] for call in Client.calls for x in call.split("Lines:\n", 1)[1].splitlines()
             if not json.loads(x).get("ctx")]
    assert 3 not in asked and {1, 2, 4, 5} <= set(asked)
    out = _read(tmp_path / "subs.ru.json")
    assert [r["index"] for r in out] == [1, 2, 3, 4, 5]  # nothing renumbered
    assert out[2]["text"] == [""] and out[2]["non_speech"] is True and out[2]["text_en"] == ["[ENGLISH SDH]"]
    srt = (tmp_path / "subs.ru.srt").read_text(encoding="utf-8")
    assert "SDH" not in srt and "\n3\n" not in f"\n{srt}" and RU_LINE_4 in srt
    Client.calls = []
    # the incremental update keeps the line empty and asks nothing
    with mock.patch.object(translate, "OpenRouterClient", Client):
        translate.main([str(tmp_path), "--parallel", "1", "--incremental"])
    assert Client.calls == [] and _read(tmp_path / "subs.ru.json")[2]["text"] == [""]


RU_LINE_4 = "Мы идём домой."
