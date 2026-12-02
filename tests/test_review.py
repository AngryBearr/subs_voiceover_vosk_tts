from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stt.dub import plan
from stt.review import (apply_corrections, load_distorted_hints, load_own_voice_report, merge_review_hints,
                        review_hints, suspects, write_review)


def _rec(index: int, start: float, end: float, speaker: str, gender: str, text: str = "Привет") -> dict[str, Any]:
    return {"index": index, "start": int(start * 1000), "end": int(end * 1000), "speaker": speaker,
            "gender": gender, "speaker_name": speaker, "text": [text], "text_en": ["Hi"]}


SPEAKERS = [{"id": "S01", "name": "Jeff Probst", "label_ru": "Джефф", "gender": "male", "embedding": [1.0, 0.0, 0.0]},
            {"id": "S02", "name": "Julie McGee", "label_ru": "Джули", "gender": "female",
             "embedding": [0.0, 1.0, 0.0]}]


def test_suspects_by_gender_and_by_voice(tmp_path: Path) -> None:
    rate = 100
    audio = np.zeros(10 * rate, dtype=np.float32)
    audio[2 * rate:4 * rate] = 1.0  # line 2 sounds female
    audio[5 * rate:7 * rate] = 0.5  # line 3 sounds like S02
    records = [_rec(1, 0, 1.5, "S01", "male"), _rec(2, 2, 4, "S01", "male"), _rec(3, 5, 7, "S01", "male"),
               _rec(4, 8, 9.5, "S01", "male")]

    def gender_of(segment: np.ndarray) -> tuple[float, float]:
        return (0.95, 0.05) if segment.mean() > 0.9 else (0.05, 0.95)

    def embed(segment: np.ndarray, rate: int) -> np.ndarray:
        if abs(segment.mean() - 0.5) < 0.01:
            return np.array([0.0, 1.0, 0.0])  # sounds like S02
        if segment.mean() > 0.9:
            return np.array([0.0, 0.0, 1.0])  # like nobody known: the gender model decides
        return np.array([1.0, 0.0, 0.0])  # clearly its own speaker

    items = suspects(records, SPEAKERS, audio, rate, gender_of, embed, skip={4})
    assert [(i["line"], i["fix"]) for i in items] == [(2, {"gender": "female"}), (3, {"speaker": "Julie McGee"})]
    write_review(tmp_path, items)
    assert json.loads((tmp_path / "review.json").read_text())[0]["time"] == "00:00:02,000"
    assert "#3 S01: sounds like Julie McGee" in (tmp_path / "review.srt").read_text()


def test_corrections_change_gender_speaker_text_and_skip() -> None:
    records = [_rec(i, i, i + 1, "S01", "male") for i in range(1, 5)]
    corrections = {"1": {"gender": "female"}, "2": {"speaker": "Julie"}, "3": {"text": "Новый текст"},
                   "4": {"skip": True}}
    records, skip = apply_corrections(records, corrections, SPEAKERS)
    assert records[0]["gender"] == "female"
    assert (records[1]["speaker"], records[1]["gender"], records[1]["speaker_name"]) == ("S02", "female", "Джули")
    assert records[2]["text"] == ["Новый текст"] and skip == {4}
    voiced, skipped = plan(records, {"male": 56, "female": 49, "unknown": 56}, skip=skip)
    assert [v["voice"] for v in voiced] == [49, 49, 56] and skipped[0]["reason"] == "skipped in corrections.json"
    with pytest.raises(ValueError):
        apply_corrections(records, {"1": {"speaker": "Nobody Here"}}, SPEAKERS)


def test_no_gender_flag_when_the_line_sounds_like_its_speaker() -> None:
    rate = 100
    audio = np.ones(3 * rate, dtype=np.float32)
    records = [_rec(1, 0, 2, "S01", "male")]
    items = suspects(records, SPEAKERS, audio, rate, lambda seg: (0.99, 0.01),
                     lambda seg, r: np.array([1.0, 0.0, 0.0]))
    assert items == []  # the host's shout "heard female" while it clearly is his voice


def test_corrections_move_a_line_in_time() -> None:
    records = [{**_rec(1, 1, 3, "S01", "male"), "duration": 2000, "window_ms": 2500},
               {**_rec(2, 4, 5, "S01", "male"), "duration": 1000}]
    records, _ = apply_corrections(records, {"1": {"start": 61000, "end": 64000}, "2": {"end": 5600}}, SPEAKERS)
    second, first = records  # line 1 now starts after line 2
    # duration follows in ms; the window keeps its 500 ms extension past the end
    assert (first["start"], first["end"], first["duration"], first["window_ms"]) == (61000, 64000, 3000, 3500)
    assert (second["start"], second["end"], second["duration"]) == (4000, 5600, 1600) and "window_ms" not in second


@pytest.mark.parametrize("fix", [{"start": 3000, "end": 3000}, {"start": -5, "end": 900}, {"end": 500},
                                 {"start": 1000.5}, {"start": "1000"}])
def test_corrections_reject_bad_times(fix: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="line 1"):
        apply_corrections([_rec(1, 1, 3, "S01", "male")], {"1": fix}, SPEAKERS)


def test_a_line_moved_past_its_neighbour_takes_its_place() -> None:
    records = [_rec(1, 1, 2, "S01", "male"), _rec(2, 3, 4, "S01", "male"), _rec(3, 5, 6, "S01", "male")]
    records, _ = apply_corrections(records, {"1": {"start": 4500, "end": 4900}}, SPEAKERS)
    assert [r["index"] for r in records] == [2, 1, 3]
    unmoved, _ = apply_corrections([_rec(2, 3, 4, "S01", "male"), _rec(1, 1, 2, "S01", "male")],
                                   {"1": {"text": "Да."}}, SPEAKERS)
    assert [r["index"] for r in unmoved] == [2, 1]  # no time fix: the order stays as it was


def _hint(index: int, heard: str = "female", p_female: float = 0.94) -> dict[str, Any]:
    return {"index": index, "speaker": "S01", "speaker_gender": "male", "heard_gender": heard, "p_female": p_female,
            "acoustic_flags": ["band_limited_radio"]}


def test_distorted_gender_hints_are_listed_for_a_person(tmp_path: Path) -> None:
    records = [_rec(1, 0, 1.5, "S01", "male"), _rec(2, 2, 4, "S01", "male"), _rec(3, 5, 7, "S01", "male")]
    (tmp_path / "line_gender.json").write_text(json.dumps(
        {"voice_override": {"threshold": 0.9, "distorted_hints": [_hint(2), _hint(3), _hint(9)]}}), encoding="utf-8")
    hints = review_hints(records, SPEAKERS, distorted_hints=load_distorted_hints(tmp_path), fixed_gender={"3"})
    assert [h["line"] for h in hints] == [2]  # line 3: a person set the gender; line 9: no such line
    hint = hints[0]
    assert hint["fix"] == {"gender": "female"} and hint["distorted_gender_hint"] is True
    assert hint["acoustic_flags"] == ["band_limited_radio"] and "женский (0,94)" in hint["note"]
    write_review(tmp_path, hints)
    srt = (tmp_path / "review.srt").read_text(encoding="utf-8")
    assert "#2 S01: voice M, heard female (0.94); Пол по голосу не изменён" in srt
    assert load_distorted_hints(tmp_path / "nowhere") == []


def test_mixed_speakers_get_one_check_on_their_longest_line(tmp_path: Path) -> None:
    records = [_rec(1, 0, 1, "S01", "male"), _rec(2, 2, 6, "S01", "male"), _rec(3, 7, 8, "S02", "female"),
               _rec(4, 9, 12, "S02", "female"), _rec(5, 13, 20, "S02", "female", text=" ")]
    own = tmp_path / "own_voice"
    own.mkdir()
    (own / "report.json").write_text(json.dumps({"speakers": {
        "S01": {"status": "built", "reason": None, "dropped_voice_s": 3.8, "total_speech_s": 10.0},
        "S03": {"status": "skipped", "reason": "mixed voices: two voices of 5.0 and 4.0 s"}}}), encoding="utf-8")
    speakers = [*SPEAKERS[:1], {**SPEAKERS[1], "mixed_with": ["S09"]}]
    hints = review_hints(records, speakers, own_voice_report=load_own_voice_report(tmp_path))
    assert [(h["line"], h["speaker_check"]) for h in hints] == [(2, True), (4, True)]
    assert "отбросил 38% речи" in hints[0]["note"] and "mixed_with: S09" in hints[1]["note"]
    assert "fix" not in hints[0]
    clean = review_hints(records, SPEAKERS, own_voice_report={"speakers": {"S01": {"dropped_voice_s": 1.0,
                                                                                   "total_speech_s": 10.0}}})
    assert clean == []
    disagree = {"speakers": {"S01": {"reason": "spans do not agree with each other"}}}
    skipped = review_hints(records, SPEAKERS, own_voice_report=disagree)
    assert [h["line"] for h in skipped] == [2]


def test_hints_merge_into_existing_entries() -> None:
    items = [{"line": 2, "time": "00:00:02,000", "end_time": "00:00:04,000", "speaker": "S01", "speaker_id": "S01",
              "voice": "male", "sounds_like": "Julie McGee (0.80; own speaker 0.40)", "fix": {"speaker": "Julie McGee"},
              "overlap": False, "both_signals": False, "text_en": "Hi", "text_ru": "Привет"}]
    records = [_rec(2, 2, 4, "S01", "male"), _rec(5, 5, 6, "S01", "male")]
    hints = review_hints(records, SPEAKERS, distorted_hints=[_hint(2), _hint(5, "female", 0.97)])
    merged = merge_review_hints(items, hints)
    assert [m["line"] for m in merged] == [2, 5]
    assert merged[0]["fix"] == {"gender": "female", "speaker": "Julie McGee"}  # the gender fix is not lost
    assert merged[0]["distorted_gender_hint"] is True
    assert "Пол по голосу" in merged[0]["note"]
    for item in merged:  # every entry has what write_review and the UI need
        assert {"line", "time", "end_time", "speaker", "voice", "text_ru", "both_signals"} <= set(item)


def test_own_voice_report_falls_back_to_prompt_files(tmp_path: Path) -> None:
    own = tmp_path / "own_voice"
    own.mkdir()
    (own / "S05.json").write_text(json.dumps({"dropped_voice_s": 4.0, "total_speech_s": 8.0}), encoding="utf-8")
    (own / "S06.json").write_text(json.dumps({"version": 2}), encoding="utf-8")  # made before the telemetry
    report = load_own_voice_report(tmp_path)
    assert set(report["speakers"]) == {"S05"} and report["speakers"]["S05"]["total_speech_s"] == 8.0
    assert load_own_voice_report(tmp_path / "missing") == {"speakers": {}}


def test_distorted_hints_that_no_longer_fit_the_line_are_skipped() -> None:
    records = [_rec(1, 0, 2, "S01", "male", text=" "), _rec(2, 2, 4, "S01", "female"), _rec(3, 5, 7, "S02", "male"),
               _rec(4, 8, 10, "S01", "male"), _rec(5, 11, 13, "S01", "male"), _rec(6, 14, 16, "S01", "male")]
    hints = review_hints(records, SPEAKERS, distorted_hints=[
        _hint(1),  # nothing is said in the line any more
        _hint(2),  # already voiced in the heard gender: nothing to fix
        _hint(3),  # the hint is about S01, the line is S02's now (renumbered speakers, subtitles first)
        {**_hint(4), "p_female": "oops"}, {**_hint(5), "p_female": float("nan")}, {**_hint(6), "p_female": None}])
    assert [h["line"] for h in hints] == [4, 5, 6]
    for hint in hints:  # a broken confidence is left out, not shown as 1.00
        assert hint["heard"] == "female" and hint["fix"] == {"gender": "female"}
        assert "похоже на женский, проверьте вручную" in hint["note"] and "1,00" not in hint["note"]
    no_speaker = {k: v for k, v in _hint(3).items() if k != "speaker"}  # a hint of an older version: not checked
    assert [h["line"] for h in review_hints(records, SPEAKERS, distorted_hints=[no_speaker])] == [3]


def test_distorted_hints_of_other_subtitles_are_not_loaded(tmp_path: Path) -> None:
    from stt.acoustic import cues_fingerprint

    records = [_rec(1, 0, 1.5, "S01", "male"), _rec(2, 2, 4, "S01", "male")]
    english = [{"index": r["index"], "start": r["start"], "end": r["end"], "text": ["Hi"]} for r in records]

    def write(sha1: str | None) -> None:
        data: dict[str, Any] = {"voice_override": {"distorted_hints": [_hint(2)]}}
        if sha1 is not None:
            data["cues_sha1"] = sha1
        (tmp_path / "line_gender.json").write_text(json.dumps(data), encoding="utf-8")

    write(cues_fingerprint(english))  # the text and the speakers do not matter: the Russian lines match
    assert [h["index"] for h in load_distorted_hints(tmp_path, records)] == [2]
    moved = [records[0], {**records[1], "end": 4500}]
    assert load_distorted_hints(tmp_path, moved) == []
    assert [h["index"] for h in load_distorted_hints(tmp_path)] == [2]  # no cues given: not checked
    write(None)  # a file of an older version
    assert [h["index"] for h in load_distorted_hints(tmp_path, moved)] == [2]


def test_an_own_voice_entry_of_another_person_is_ignored(tmp_path: Path) -> None:
    records = [_rec(1, 0, 4, "S01", "male")]
    mixed = {"status": "skipped", "reason": "mixed voices: two voices of 5.0 and 4.0 s"}
    stale = {"speakers": {"S01": {**mixed, "person": {"name": "Rupert Boneham"}}}}
    assert review_hints(records, SPEAKERS, own_voice_report=stale) == []  # S01 is Jeff Probst now
    same = {"speakers": {"S01": {**mixed, "person": {"name": "Jeff Probst", "label_ru": "Джефф"}}}}
    assert [h["line"] for h in review_hints(records, SPEAKERS, own_voice_report=same)] == [1]
    assert [h["line"] for h in review_hints(records, SPEAKERS, own_voice_report={"speakers": {"S01": mixed}})] == [1]
    # the prompt json read when report.json does not list the speaker carries its person too
    own = tmp_path / "own_voice"
    own.mkdir()
    (own / "S01.json").write_text(json.dumps({"dropped_voice_s": 6.0, "total_speech_s": 8.0,
                                              "person": {"name": "Rupert Boneham"}}), encoding="utf-8")
    report = load_own_voice_report(tmp_path)
    assert report["speakers"]["S01"]["person"] == {"name": "Rupert Boneham"}
    assert review_hints(records, SPEAKERS, own_voice_report=report) == []


def test_merging_hints_leaves_its_input_alone_and_joins_the_fixes() -> None:
    import copy

    base = {"time": "00:00:02,000", "end_time": "00:00:04,000", "speaker": "S01", "voice": "male",
            "both_signals": False, "text_ru": "Привет"}
    items = [{**base, "line": 2, "fix": {"speaker": "Julie McGee"}}, {**base, "line": 3, "fix": {"gender": "male"}},
             {**base, "line": 4}]
    hints = [{**base, "line": n, "fix": {"gender": "female"}, "note": "проверьте", "distorted_gender_hint": True}
             for n in (2, 3, 4, 5)] + [{**base, "line": 6, "note": "смешанный", "speaker_check": True}]
    before = copy.deepcopy((items, hints))
    merged = {m["line"]: m for m in merge_review_hints(items, hints)}
    assert (items, hints) == before  # nothing changed in place
    assert all(m is not source for m in merged.values() for source in (*items, *hints))
    assert merged[2]["fix"] == {"gender": "female", "speaker": "Julie McGee"}
    assert merged[3]["fix"] == {"gender": "male"}  # the existing key wins
    assert merged[4]["fix"] == {"gender": "female"} and merged[5]["fix"] == {"gender": "female"}
    assert "fix" not in merged[6] and merged[2]["note"] == "проверьте"


def test_review_is_redone_when_its_hint_files_are_newer(tmp_path: Path) -> None:
    import os

    from stt.episode_vo import _review_is_stale

    def touch(name: str, when: int) -> None:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
        os.utime(path, (when, when))

    touch("subs.ru.json", 100)
    assert _review_is_stale(tmp_path)  # no review.json yet
    touch("review.json", 200)
    assert not _review_is_stale(tmp_path)  # the hint files may be absent
    touch("line_gender.json", 150)
    touch("own_voice/report.json", 150)
    assert not _review_is_stale(tmp_path)
    touch("line_gender.json", 300)
    assert _review_is_stale(tmp_path)
    touch("line_gender.json", 150)
    touch("own_voice/report.json", 300)
    assert _review_is_stale(tmp_path)
    touch("own_voice/report.json", 150)
    touch("subs.ru.json", 300)
    assert _review_is_stale(tmp_path)
