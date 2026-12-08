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


# --- cached separated voices -----------------------------------------------------------------------------------------


def test_separated_voices_cache_is_the_mix_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import stt.mix
    from stt.review import load_cached_separated_voices, save_separated_voices

    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
    cached = np.full(160, 0.25, dtype=np.float32)

    def fake_load(*args: Any, **kwargs: Any) -> np.ndarray:
        calls.append(("load", args, kwargs))
        return cached

    def fake_write(*args: Any, **kwargs: Any) -> bool:
        calls.append(("write", args, kwargs))
        return True

    monkeypatch.setattr(stt.mix, "load_cached_vocals_mono", fake_load, raising=False)
    monkeypatch.setattr(stt.mix, "write_vocals_16k", fake_write, raising=False)
    assert load_cached_separated_voices(tmp_path, 16000, 160, offset_s=12.5) is cached
    voices = np.zeros(80, dtype=np.float32)
    save_separated_voices(tmp_path, voices, 8000, offset_s=12.5)
    (_, load_args, load_kwargs), (_, write_args, write_kwargs) = calls
    assert load_args == (tmp_path / "separation", 16000, 160)
    assert load_kwargs == {"expected_start_s": 12.5, "audio_path": tmp_path / "audio.wav"}
    assert write_args[0] == tmp_path / "separation" and write_args[1] is voices and write_args[2] == 8000
    assert write_kwargs == {"start_s": 12.5, "audio_path": tmp_path / "audio.wav", "force": True}


def test_line_print_cache_key_hashes_the_checkpoint_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from stt.review import _checkpoint_sha256

    monkeypatch.delenv("STT_SPEAKER_CHECKPOINT", raising=False)
    plain = _checkpoint_sha256()
    checkpoint = tmp_path / "ft.pt"
    checkpoint.write_bytes(b"weights v1")
    monkeypatch.setenv("STT_SPEAKER_CHECKPOINT", str(checkpoint))
    first = _checkpoint_sha256()
    checkpoint.write_bytes(b"weights v2")  # new weights at the same path
    second = _checkpoint_sha256()
    assert len({plain, first, second}) == 3 and str(checkpoint) not in first


# --- cached line prints ----------------------------------------------------------------------------------------------


def test_cached_line_prints_are_reused_after_renumbering(tmp_path: Path) -> None:
    from stt.review import cached_line_prints

    rate = 100
    audio = np.zeros(20 * rate, dtype=np.float32)
    (tmp_path / "audio.wav").write_bytes(b"RIFF")
    records = [_rec(1, 0, 1.5, "S01", "male"), _rec(2, 2, 4, "S01", "male"), _rec(3, 5, 5.5, "S01", "male")]
    made: list[int] = []

    def embedder() -> Any:
        made.append(1)
        return lambda segment, sr: np.array([1.0, 0.0, 0.0])

    first = cached_line_prints(tmp_path, records, SPEAKERS, audio, rate, embedder)
    assert set(first) == {(0, 1500), (2000, 4000)} and made == [1]  # line 3 is too short to compare
    renumbered = [dict(r, index=r["index"] + 10) for r in records]
    second = cached_line_prints(tmp_path, renumbered, SPEAKERS, audio, rate, embedder)
    assert set(second) == set(first) and made == [1]  # no embedder loaded on the rerun
    items = suspects(renumbered, SPEAKERS, audio, rate, lambda seg: (0.5, 0.5),
                     lambda seg, sr: pytest.fail("embedded again"), line_prints=second)
    assert items == []


def test_review_entries_carry_a_stable_cue_key() -> None:
    rate = 100
    audio = np.zeros(10 * rate, dtype=np.float32)
    items = suspects([_rec(2, 2, 4, "S01", "male")], SPEAKERS, audio, rate, lambda seg: (0.95, 0.05),
                     lambda seg, sr: np.array([0.0, 0.0, 1.0]))
    assert items[0]["cue_key"] == "t:2000-4000"


# --- stable keys in corrections.json ---------------------------------------------------------------------------------


def test_corrections_by_time_key() -> None:
    from stt.review import stable_cue_key

    records = [_rec(i, i, i + 1, "S01", "male") for i in range(1, 4)]
    assert stable_cue_key(records[1]) == "t:2000-3000"
    fixed, skip = apply_corrections(records, {"t:2000-3000": {"gender": "female"}, "t:3050-4050": {"skip": True},
                                              "t:9000-9500": {"skip": True}}, SPEAKERS)
    assert [r["gender"] for r in fixed] == ["male", "female", "male"]
    assert skip == {3}  # 3050-4050 overlaps line 3 (3000-4000) best; 9000-9500 matches nothing


def test_corrections_time_key_prefers_the_same_text() -> None:
    from stt.review import make_correction_anchor

    a = _rec(1, 1, 3, "S01", "male")
    b = dict(_rec(2, 1.2, 3.2, "S01", "male"), text_en=["Other words"])
    anchor = make_correction_anchor(b)
    fixed, _ = apply_corrections([a, b], {"t:1100-3100": {"gender": "female", "_anchor": anchor}}, SPEAKERS)
    assert [r["gender"] for r in fixed] == ["male", "female"]


def test_numeric_key_with_anchor_follows_renumbered_line() -> None:
    from stt.review import make_correction_anchor

    old = [_rec(1, 1, 2, "S01", "male"), _rec(2, 5, 6, "S01", "male")]
    corrections = {"2": {"gender": "female", "text": "Новый", "_anchor": make_correction_anchor(old[1])}}
    # a new line was inserted before: the line that was 2 is now 3, and 2 is another line
    renumbered = [_rec(1, 1, 2, "S01", "male"), dict(_rec(2, 3, 4, "S01", "male"), text_en=["Inserted"]),
                  _rec(3, 5, 6, "S01", "male")]
    fixed, skip = apply_corrections(renumbered, {"2": {**corrections["2"], "skip": True}}, SPEAKERS)
    assert [r["gender"] for r in fixed] == ["male", "male", "female"]
    assert fixed[2]["text"] == ["Новый"] and skip == {3}
    # the line still in place: applied to it
    same, _ = apply_corrections(old, corrections, SPEAKERS)
    assert same[1]["gender"] == "female"
    # the anchored line is gone: nothing is changed
    gone, _ = apply_corrections([_rec(1, 1, 2, "S01", "male"), _rec(2, 8, 9, "S01", "male")],
                                {"2": {"gender": "female", "_anchor": {"start_ms": 5000, "end_ms": 6000}}}, SPEAKERS)
    assert [r["gender"] for r in gone] == ["male", "male"]


def test_numeric_key_without_anchor_is_unchanged() -> None:
    renumbered = [_rec(1, 1, 2, "S01", "male"), _rec(2, 3, 4, "S01", "male"), _rec(3, 5, 6, "S01", "male")]
    fixed, skip = apply_corrections(renumbered, {"2": {"gender": "female", "skip": True}, "7": {"skip": True}},
                                    SPEAKERS)
    assert [r["gender"] for r in fixed] == ["male", "female", "male"] and skip == {2}


def test_anchor_needs_an_overlap_in_time() -> None:
    from stt.review import make_correction_anchor

    old = [_rec(1, 1, 2, "S01", "male"), dict(_rec(2, 5, 6, "S01", "male"), text_en=["Yeah."])]
    anchor = make_correction_anchor(old[1])
    # renumbered; the anchored line is gone, but another "Yeah." 200 s later has the same text hash
    now = [_rec(1, 1, 2, "S01", "male"), dict(_rec(2, 8, 9, "S01", "male"), text_en=["Hi"]),
           dict(_rec(3, 205, 206, "S01", "male"), text_en=["Yeah."])]
    fixed, skip = apply_corrections(now, {"2": {"gender": "female", "skip": True, "_anchor": anchor}}, SPEAKERS)
    assert [r["gender"] for r in fixed] == ["male", "male", "male"] and skip == set()
    fixed, _ = apply_corrections(now, {"t:5000-6000": {"gender": "female", "_anchor": anchor}}, SPEAKERS)
    assert [r["gender"] for r in fixed] == ["male", "male", "male"]


def test_bad_keys_and_entries_are_skipped_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    records = [_rec(1, 1, 2, "S01", "male"), _rec(2, 3, 4, "S01", "male")]
    with caplog.at_level("WARNING", logger="stt.review"):
        fixed, skip = apply_corrections(records, {"t:1.5-2": {"skip": True}, "abc": {"skip": True},
                                                  "1": "female", "2": {"gender": "female"}}, SPEAKERS)
    assert [r["gender"] for r in fixed] == ["male", "female"] and skip == set()
    text = caplog.text
    assert "'t:1.5-2'" in text and "'abc'" in text and "not an object" in text


def test_two_keys_on_one_line_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    from stt.review import resolve_corrections

    records = [_rec(5, 5, 6, "S01", "male")]
    with caplog.at_level("WARNING", logger="stt.review"):
        found = resolve_corrections(records, {"5": {"gender": "female"}, "t:5000-6000": {"skip": True}})
    assert [r["index"] for _, _, r in found] == [5, 5]
    assert "multiple keys target line 5 (5, t:5000-6000)" in caplog.text


def test_correction_sort_key_orders_every_key_kind() -> None:
    from stt.review import correction_sort_key

    keys = ["t:5000-6000", "10", "abc", "2", "t:100-200", "t:1.5-2"]
    assert sorted(keys, key=correction_sort_key) == ["2", "10", "t:100-200", "t:5000-6000", "abc", "t:1.5-2"]


def _dub_episode(folder: Path, corrections: dict[str, Any]) -> None:
    records = [dict(_rec(1, 1, 2, "S01", "male"), on_screen=True),
               dict(_rec(2, 2, 4, "S01", "male"), on_screen=True),
               dict(_rec(3, 5, 6, "S01", "male"), on_screen=True)]
    (folder / "subs.ru.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    (folder / "speakers.json").write_text(json.dumps(SPEAKERS, ensure_ascii=False), encoding="utf-8")
    (folder / "corrections.json").write_text(json.dumps(corrections, ensure_ascii=False), encoding="utf-8")


@pytest.mark.parametrize("corrections", [
    {"t:2000-4000": {"gender": "female"}},
    # made when this line was number 7: its anchor finds it as line 2 now
    {"7": {"gender": "female", "_anchor": {"start_ms": 2000, "end_ms": 4000}}},
    # number 3 is now another line: the anchor moves the fix to line 2
    {"3": {"gender": "female", "_anchor": {"start_ms": 2000, "end_ms": 4000}}},
])
def test_dub_main_takes_time_keys_and_anchors(tmp_path: Path, corrections: dict[str, Any]) -> None:
    from stt import dub

    _dub_episode(tmp_path, corrections)
    dub.main([str(tmp_path), "--voices", "female=f_generic,male=m_generic", "--neutral-gender", "male",
              "--on-screen-voice", "neutral", "--no-subtitle-check"])
    out = json.loads((tmp_path / "dub.ru.json").read_text(encoding="utf-8"))
    # on-screen lines take the neutral voice, except the corrected one (2), which keeps its corrected gender
    assert {r["source_index"]: r["voice"] for r in out} == {1: "m_generic", 2: "f_generic", 3: "m_generic"}


def test_dub_main_survives_a_bad_key(tmp_path: Path) -> None:
    from stt import dub

    _dub_episode(tmp_path, {"t:1.5-2": {"gender": "female"}, "2": {"gender": "female"}})
    dub.main([str(tmp_path), "--voices", "female=f_generic,male=m_generic", "--neutral-gender", "male",
              "--on-screen-voice", "neutral", "--no-subtitle-check"])
    out = json.loads((tmp_path / "dub.ru.json").read_text(encoding="utf-8"))
    assert {r["source_index"]: r["voice"] for r in out}[2] == "f_generic"


def test_own_voice_report_leaves_out_the_parts_of_split_speakers(tmp_path: Path) -> None:
    own = tmp_path / "own_voice"
    own.mkdir()
    (own / "S05.json").write_text(json.dumps({"dropped_voice_s": 4.0, "total_speech_s": 8.0}), encoding="utf-8")
    (own / "S05@3000.json").write_text(json.dumps({"subcluster": "S05@3000", "dropped_voice_s": 0.0,
                                                   "total_speech_s": 6.0}), encoding="utf-8")
    (own / "split.json").write_text(json.dumps({"version": "v1", "total_speech_s": 1.0, "speakers": {}}),
                                    encoding="utf-8")
    (own / "S06.json").write_text(json.dumps({"subcluster": "S06@0", "total_speech_s": 2.0}), encoding="utf-8")
    assert set(load_own_voice_report(tmp_path)["speakers"]) == {"S05"}


def test_own_voice_guard_hints_load_format_and_merge(tmp_path: Path) -> None:
    from stt.acoustic import cues_fingerprint
    from stt.review import load_own_voice_hints

    records = [_rec(1, 0, 2, "S01", "male")]
    data = {"cues_sha1": cues_fingerprint(records),
            "voice_override": {"own_voice_hints": [_hint(1)], "distorted_hints": [_hint(2)]}}
    path = tmp_path / "line_gender.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_distorted_hints(tmp_path, records) == [_hint(2)]
    loaded = load_own_voice_hints(tmp_path, records)
    assert loaded == [_hint(1)]
    hints = review_hints(records, SPEAKERS, own_voice_hints=loaded)
    assert hints[0]["own_voice_hint"] is True and "fix" not in hints[0]
    assert "Похоже на своего говорящего, пол оставлен" in hints[0]["note"]
    merged = merge_review_hints([{**hints[0], "note": "Проверка", "fix": {"speaker": "Julie"}}], hints)
    assert merged[0]["own_voice_hint"] is True and merged[0]["fix"] == {"speaker": "Julie"}
    write_review(tmp_path, merged)
    assert "пол оставлен" in (tmp_path / "review.srt").read_text(encoding="utf-8")
    assert load_own_voice_hints(tmp_path, [dict(records[0], end=2500)]) == []
    assert review_hints(records, SPEAKERS, own_voice_hints=loaded, fixed_gender={"1"}) == []
    assert review_hints(records, SPEAKERS, own_voice_hints=loaded, skip={1}) == []
    assert review_hints([dict(records[0], speaker="S02")], SPEAKERS, own_voice_hints=loaded) == []
    assert review_hints([dict(records[0], gender="female")], SPEAKERS, own_voice_hints=loaded) == []


@pytest.mark.parametrize("contents", ["oops", "[]", '{"voice_override": []}',
                                    '{"voice_override":{"own_voice_hints":42}}'])
def test_own_voice_hints_missing_or_malformed(tmp_path: Path, contents: str) -> None:
    from stt.review import load_own_voice_hints

    assert load_own_voice_hints(tmp_path) == []
    (tmp_path / "line_gender.json").write_text(contents, encoding="utf-8")
    assert load_own_voice_hints(tmp_path) == []


def test_own_voice_hint_strips_conflicting_gender_fix_keeps_speaker_and_protects_distorted(tmp_path: Path) -> None:
    from stt.acoustic import cues_fingerprint
    from stt.review import load_gender_hints

    records = [_rec(1, 0, 2, "S01", "male"), _rec(2, 3, 5, "S01", "male")]
    data = {"cues_sha1": cues_fingerprint(records),
            "voice_override": {"own_voice_hints": [_hint(1)], "distorted_hints": [_hint(2)]}}
    (tmp_path / "line_gender.json").write_text(json.dumps(data), encoding="utf-8")
    distorted, own = load_gender_hints(tmp_path, records)
    assert distorted == [_hint(2)] and own == [_hint(1)]

    hints = review_hints(records, SPEAKERS, own_voice_hints=own)
    assert hints[0]["own_voice_hint"] is True and hints[0]["heard"] == "female (0.94)" and "fix" not in hints[0]

    # Conflicting auto fix["gender"] is stripped while unrelated fix["speaker"] survives.
    merged_both = merge_review_hints([{**hints[0], "fix": {"gender": "female", "speaker": "Julie"}}], hints)
    assert merged_both[0]["own_voice_hint"] is True and merged_both[0]["fix"] == {"speaker": "Julie"}

    # When only fix["gender"] was present, "fix" is removed completely.
    merged_only_gender = merge_review_hints([{**hints[0], "fix": {"gender": "female"}}], hints)
    assert merged_only_gender[0]["own_voice_hint"] is True and "fix" not in merged_only_gender[0]

    # An existing distorted_gender_hint on the same line is never clobbered by an own_voice_hint.
    dist_item = {**hints[0], "distorted_gender_hint": True, "own_voice_hint": False, "fix": {"gender": "female"}}
    merged_dist = merge_review_hints([dist_item], hints)
    assert merged_dist[0]["distorted_gender_hint"] is True and merged_dist[0]["fix"] == {"gender": "female"}
