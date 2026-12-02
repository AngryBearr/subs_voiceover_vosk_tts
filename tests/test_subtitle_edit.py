from __future__ import annotations

import json
from pathlib import Path

from stt import subtitle_edit as se


def _episode(tmp_path: Path) -> Path:
    folder = tmp_path / "ep"
    folder.mkdir()
    lines = [
        {"index": 1, "start": 1000, "end": 3000, "text": ["Привет всем."], "gender": "male", "speaker": "S01",
         "speaker_name": "Джефф Пробст", "text_en": ["Hi all."], "window_ms": 2500},
        {"index": 2, "start": 4000, "end": 5000, "text": ["Я здесь."], "gender": "male", "speaker": "S01",
         "speaker_name": "Джефф Пробст", "text_en": ["I'm here."], "window_ms": 1200},
        {"index": 3, "start": 6000, "end": 7000, "text": ["Ага."], "gender": "unknown", "speaker": "S03",
         "speaker_name": "S03", "text_en": ["Yeah."], "window_ms": 1000},
    ]
    speakers = [{"id": "S01", "name": "Jeff Probst", "label_ru": "Джефф Пробст", "gender": "male", "cues": 2},
                {"id": "S02", "name": "Jelly Loblack", "label_ru": "Джелли Лоблак", "gender": "female", "cues": 1},
                {"id": "S03", "gender": "unknown", "cues": 1}]
    (folder / "subs.ru.json").write_text(json.dumps(lines, ensure_ascii=False))
    (folder / "speakers.json").write_text(json.dumps(speakers, ensure_ascii=False))
    (folder / "review.json").write_text(json.dumps([{"line": 2, "heard": "female (0.96)",
                                                     "sounds_like": "Джелли Лоблак (0.7)"}], ensure_ascii=False))
    return folder


def test_ass_round_trip_turns_edits_into_corrections(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    path = se.export_ass(folder, folder / "edit" / "ep.ass")
    text = path.read_text(encoding="utf-8-sig")
    assert "Dialogue: 0,0:00:01.00,0:00:03.00,Мужской,Джефф Пробст,0,0,0,#1,Привет всем." in text
    assert se.changes(folder, se.read_edited(path)) == ([], [])  # nothing edited: nothing to do
    edited = (text.replace("Мужской,Джефф Пробст,0,0,0,#2,Я здесь.", "Мужской,Джелли Лоблак,0,0,0,#2,Я тут, ребята!")
              .replace("Мужской,S03,0,0,0,#3,Ага.", "Не озвучивать,S03,0,0,0,#3,Ага.")
              .replace("#1,Привет всем.", "#1,Привет всем!"))
    path.write_text(edited, encoding="utf-8-sig")
    found, warnings = se.changes(folder, se.read_edited(path))
    assert warnings == []
    fixes = {c.index: c.fix for c in found}
    # the new speaker's own gender (female) wins over the style left at "Мужской"
    assert fixes == {1: {"text": "Привет всем!"}, 2: {"text": "Я тут, ребята!", "speaker": "S02"}, 3: {"skip": True}}
    se.apply(folder, found)
    lines = {ln.index: ln for ln in se.current_lines(folder)}
    assert (lines[2].speaker, lines[2].gender, lines[3].skip) == ("S02", "female", True)
    # back to the original: the correction goes
    found, _ = se.changes(folder, se.read_edited(se.export_ass(folder, folder / "edit" / "again.ass")))
    assert found == []
    se.apply(folder, se.changes(folder, [se.Edited(1000, 3000, "Привет всем.", None, None, False, 1)])[0])
    assert "1" not in json.loads((folder / "corrections.json").read_text())


def test_review_export_has_notes_that_do_not_come_back(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    path = se.export_ass(folder, folder / "r.ass", review=True)
    text = path.read_text(encoding="utf-8-sig")
    assert text.count("Dialogue:") == 1 and "{слышно female (0.96); похоже на Джелли Лоблак (0.7)}Я здесь." in text
    assert se.read_edited(path)[0].text == "Я здесь."
    path.write_text(text.replace(",Мужской,", ",Женский,"), encoding="utf-8-sig")
    found, _ = se.changes(folder, se.read_edited(path))
    assert [(c.index, c.fix) for c in found] == [(2, {"gender": "female"})]


def test_review_export_shows_the_note_of_entries_without_other_signals(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    (folder / "review.json").write_text(json.dumps([
        {"line": 1, "speaker_check": True, "note": "Смешанный кластер (mixed_with: S09)"},
        {"line": 2, "heard": "female (0.96)", "distorted_gender_hint": True, "note": "Пол не изменён {радио}"},
    ], ensure_ascii=False))
    text = se.export_ass(folder, folder / "r.ass", review=True).read_text(encoding="utf-8-sig")
    assert text.count("Dialogue:") == 2
    assert "{Смешанный кластер (mixed_with: S09)}Привет всем." in text  # a note alone is not an empty comment
    assert "{слышно female (0.96); Пол не изменён (радио)}Я здесь." in text


def test_srt_by_time_speaker_prefix_and_warnings(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    path = se.export_srt(folder, folder / "ep.srt")
    assert "1\n00:00:01,000 --> 00:00:03,000\n[Джефф Пробст] Привет всем.\n" in path.read_text()
    edited = ("7\n00:00:04,050 --> 00:00:05,000\n[Jelly] <i>Я здесь.</i>\n\n"
              "8\n00:00:06,000 --> 00:00:07,000\n[Кто-то] Ага.\n\n"
              "9\n00:01:00,000 --> 00:01:01,000\nНовая реплика\n")
    path.write_text(edited)
    found, warnings = se.changes(folder, se.read_edited(path))
    assert [(c.index, c.fix) for c in found] == [(2, {"speaker": "S02"})]  # renumbered, found by time
    assert any("Кто-то" in w for w in warnings) and any("нет такой реплики" in w for w in warnings)


def test_fit_verdicts() -> None:
    policy = {"base_syl_per_sec": 5.0, "comfort_syl_per_sec": 6.3, "ceiling_syl_per_sec": 6.7}
    assert se.fit("Привет всем.", 2000, policy).verdict == "ok"  # 4 syllables in 2 s
    over = se.fit("Мы очень долго продумываем все правила этой игры.", 1500, policy)
    assert over.verdict == "over" and over.excess == 8 and "уберите примерно 8" in over.text  # 18 syl., 10 fit
    assert se.fit("Зам+ок", 1000, policy).syllables == 2  # a stress mark is not a letter


def test_set_line_and_reset(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    se.set_line(folder, 2, text="Я тут.", gender="female")
    assert json.loads((folder / "corrections.json").read_text()) == {"2": {"text": "Я тут.", "gender": "female"}}
    se.reset_line(folder, 2)
    assert json.loads((folder / "corrections.json").read_text()) == {}
    import pytest

    with pytest.raises(ValueError, match="нет в серии"):
        se.set_line(folder, 2, speaker="Никто")


def test_ass_line_moved_far_is_found_by_its_number_and_becomes_a_time_fix(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    path = se.export_ass(folder, folder / "ep.ass")
    text = path.read_text(encoding="utf-8-sig")
    assert "Время реплики можно сдвигать" in text and "Время и поле" not in text
    # line 1 moved by 60 s (far beyond the 5 s guard of numbers without ids)
    path.write_text(text.replace("0:00:01.00,0:00:03.00,Мужской,Джефф Пробст,0,0,0,#1,",
                                 "0:01:01.00,0:01:03.50,Мужской,Джефф Пробст,0,0,0,#1,"), encoding="utf-8-sig")
    found, warnings = se.changes(folder, se.read_edited(path))
    assert warnings == [] and [(c.index, c.fix) for c in found] == [(1, {"start": 61000, "end": 63500})]
    assert "время: 00:00:01,000–00:00:03,000 → 00:01:01,000–00:01:03,500" in found[0].what[0]
    assert found[0].fit is not None and found[0].fit.seconds == 3.0  # 2.5 s line + its 0.5 s extension
    se.apply(folder, found)
    line = next(ln for ln in se.current_lines(folder) if ln.index == 1)
    assert (line.start, line.end, line.window_ms) == (61000, 63500, 3000)
    # exported again and read back: nothing changes (ASS keeps hundredths)
    assert se.changes(folder, se.read_edited(se.export_ass(folder, folder / "again.ass"))) == ([], [])
    # moved back to the translation's time (within ASS centisecond rounding): the time fix goes
    back = se.Edited(1004, 2996, "Привет всем.", None, None, False, 1, explicit_number=True,
                     time_tolerance_ms=se.TIME_TOLERANCE_MS)
    found, _ = se.changes(folder, [back])
    assert [(c.index, c.fix) for c in found] == [(1, {})]
    se.apply(folder, found)
    assert "1" not in json.loads((folder / "corrections.json").read_text())
    # real ASS export of a non-centisecond timestamp (1004..2996) rounds to 1000..3000 and imports as unchanged
    raw = json.loads((folder / "subs.ru.json").read_text(encoding="utf-8"))
    raw[0]["start"], raw[0]["end"] = 1004, 2996
    (folder / "subs.ru.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    assert se.changes(folder, se.read_edited(se.export_ass(folder, folder / "round.ass"))) == ([], [])


def test_srt_number_without_id_keeps_the_5_s_guard(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    far = se.read_srt("1\n00:01:01,000 --> 00:01:03,000\n[Джефф Пробст] Привет всем.\n")
    assert far[0].explicit_number is False
    assert se.changes(folder, far)[0] == []  # number 1, but 60 s away: not line 1
    near = se.read_srt("1\n00:00:01,300 --> 00:00:03,200\n[Джефф Пробст] Привет всем.\n")
    found, _ = se.changes(folder, near)
    assert [(c.index, c.fix) for c in found] == [(1, {"start": 1300, "end": 3200})]
    # SRT is exact milliseconds: a small 5 ms shift is preserved, not swallowed by ASS centisecond rounding
    small = se.read_srt("1\n00:00:01,005 --> 00:00:02,995\n[Джефф Пробст] Привет всем.\n")
    assert [(c.index, c.fix) for c in se.changes(folder, small)[0]] == [(1, {"start": 1005, "end": 2995})]


def test_set_line_with_time_and_validation(tmp_path: Path) -> None:
    import pytest

    folder = _episode(tmp_path)
    found = se.set_line(folder, 2, start=4200, end=5600)
    assert json.loads((folder / "corrections.json").read_text()) == {"2": {"start": 4200, "end": 5600}}
    assert "время" in found[0].what[0] and found[0].fit is not None and found[0].fit.seconds == 1.6
    se.set_line(folder, 2, text="Я тут.", end=5800)  # one edge kept, the other moved again; text too
    assert json.loads((folder / "corrections.json").read_text()) == {"2": {"text": "Я тут.", "start": 4200,
                                                                           "end": 5800}}
    se.set_line(folder, 2, start=4000, end=5000)
    assert json.loads((folder / "corrections.json").read_text()) == {"2": {"text": "Я тут."}}
    # UI edits (0.01 s = 10 ms step or exact ms) are not dropped by ASS rounding tolerance
    se.set_line(folder, 2, start=4010, end=5000)
    assert json.loads((folder / "corrections.json").read_text()) == {"2": {"text": "Я тут.", "start": 4010}}
    se.set_line(folder, 2, start=4005, end=4995)
    assert json.loads((folder / "corrections.json").read_text()) == {"2": {"text": "Я тут.", "start": 4005,
                                                                           "end": 4995}}
    se.set_line(folder, 2, start=4000, end=5000)
    assert json.loads((folder / "corrections.json").read_text()) == {"2": {"text": "Я тут."}}
    for start, end in ((5000, 5000), (-1, 900), (6000, 5000)):
        with pytest.raises(ValueError, match="начало < конец"):
            se.set_line(folder, 2, start=start, end=end)


def test_time_keyed_correction_is_edited_in_place_and_reset(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    (folder / "corrections.json").write_text(json.dumps({"t:4000-5000": {"gender": "female"},
                                                         "3": {"skip": True}}), encoding="utf-8")
    assert next(ln for ln in se.current_lines(folder) if ln.index == 2).gender == "female"
    se.set_line(folder, 2, text="Я тут.")
    saved = json.loads((folder / "corrections.json").read_text())
    assert saved == {"3": {"skip": True}, "t:4000-5000": {"gender": "female", "text": "Я тут."}}
    assert list(saved) == ["3", "t:4000-5000"]  # numbers first, then times
    se.set_line(folder, 1, text="Всем привет.")  # saving another line next to a t: key does not fail
    assert list(json.loads((folder / "corrections.json").read_text())) == ["1", "3", "t:4000-5000"]
    se.reset_line(folder, 2)
    assert json.loads((folder / "corrections.json").read_text()) == {"1": {"text": "Всем привет."},
                                                                     "3": {"skip": True}}


def test_two_keys_on_one_line_become_one(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    (folder / "corrections.json").write_text(json.dumps({"2": {"text": "Я тут."},
                                                         "t:4000-5000": {"gender": "female"}}), encoding="utf-8")
    se.set_line(folder, 2, skip=True)
    assert json.loads((folder / "corrections.json").read_text()) == {
        "2": {"text": "Я тут.", "gender": "female", "skip": True}}


def test_moved_anchor_correction_shows_and_resets_on_its_line(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    # made when line 2 (4000-5000) was number 9
    (folder / "corrections.json").write_text(json.dumps(
        {"9": {"text": "Я тут.", "_anchor": {"start_ms": 4000, "end_ms": 5000}}, "abc": {"skip": True}}),
        encoding="utf-8")
    assert next(ln for ln in se.current_lines(folder) if ln.index == 2).text == "Я тут."
    se.set_line(folder, 2, gender="female")
    saved = json.loads((folder / "corrections.json").read_text())
    assert saved["9"] == {"text": "Я тут.", "_anchor": {"start_ms": 4000, "end_ms": 5000}, "gender": "female"}
    se.reset_line(folder, 2)
    assert json.loads((folder / "corrections.json").read_text()) == {"abc": {"skip": True}}
