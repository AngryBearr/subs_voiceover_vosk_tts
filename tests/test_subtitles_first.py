"""Tests for ``stt.subtitles_first``: subtitle parsing (SRT, ASS, two-speaker cues) and the speakers of the lines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from stt.subtitles_first import (SubtitleEntry, apply_subtitles_first, build_records, check_cues, is_dialogue_style,
                                 parse_subtitle_entries, subtitle_cues)


def _stamp(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def _srt(cues: list[tuple[float, float, str]]) -> str:
    return "\n".join(f"{n}\n{_stamp(s)} --> {_stamp(e)}\n{text}\n" for n, (s, e, text) in enumerate(cues, start=1))


def _ass(events: list[str], fmt: str = "Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text") -> str:
    return ("[Script Info]\nTitle: test\n\n[V4+ Styles]\nFormat: Name, Fontname\nStyle: Default,Arial\n\n"
            f"[Events]\nFormat: {fmt}\n" + "\n".join(events) + "\n")


def _asr(start: float, end: float, speaker: str | None, gender: str = "male", **extra: Any) -> dict[str, Any]:
    return {"index": 1, "start": int(start * 1000), "end": int(end * 1000), "text": ["asr"], "gender": gender,
            "speaker": speaker, **extra}


def _word(start: float, end: float, speaker: str | None, source: str | None = None) -> dict[str, Any]:
    return {"start": start, "end": end, "text": "w", "score": 0.9, "speaker": speaker, "source": source}


# -- parsing: SRT / VTT --------------------------------------------------------------------------------------------

def test_srt_cues_keep_the_old_cleaning() -> None:
    text = _srt([(1.0, 2.0, "<i>Hello</i> there"), (3.0, 4.0, "- JEFF: Come on in"), (5.0, 6.5, "two\nlines"),
                 (7.0, 8.0, "{\\an8}Up top"), (9.0, 10.0, "<i></i>")])
    assert subtitle_cues(text) == [(1.0, 2.0, "Hello there"), (3.0, 4.0, "Come on in"), (5.0, 6.5, "two lines"),
                                   (7.0, 8.0, "Up top")]
    entries = parse_subtitle_entries(text)
    assert [e.cue for e in entries] == subtitle_cues(text) and all(e.actor is None and e.style is None for e in entries)


def test_vtt_short_times_are_read() -> None:
    assert subtitle_cues("WEBVTT\n\n00:01.000 --> 00:02.500\nHi there\n") == [(1.0, 2.5, "Hi there")]


@pytest.mark.parametrize("body, texts", [
    ("- Line A\n- Line B", ["Line A", "Line B"]),
    ("– Line A\n– Line B", ["Line A", "Line B"]),
    ("— Line A\n— Line B", ["Line A", "Line B"]),
    ("-Line A\n-Line B", ["Line A", "Line B"]),
    ("Line A\n- Line B", ["Line A", "Line B"]),
    ("Wait, are you done?\n- not yet.", ["Wait, are you done?", "not yet."]),
    ("Line A\nwrapped\n- Line B", ["Line A wrapped", "Line B"]),
    ("- JEFF: Line A\n- TINA: Line B", ["Line A", "Line B"]),
    ("- Line A\nwrapped\n- Line B", ["Line A wrapped", "Line B"]),
    ("<i>- Line A</i>\n<i>- Line B</i>", ["Line A", "Line B"]),
    ("- A\n- B\n- C", ["A", "B", "C"]),
])
def test_dash_dialogue_is_split_into_lines_per_speaker(body: str, texts: list[str]) -> None:
    cues = subtitle_cues(_srt([(10.0, 14.0, body)]))
    assert [text for _, _, text in cues] == texts
    assert cues[0][0] == 10.0 and cues[-1][1] == 14.0
    assert all(a[1] == b[0] for a, b in zip(cues, cues[1:]))  # one after another, no gap
    assert all(end - start >= 0.1 for start, end, _ in cues)


@pytest.mark.parametrize("body, text", [
    ("- Just one line", "Just one line"),
    ("- One speaker\nwrapped on two lines", "One speaker wrapped on two lines"),
    ("A well-known\nself-made man", "A well-known self-made man"),
    ("It was minus ten,\n-5 at best", "It was minus ten, 5 at best"),  # one cue; the old cleaning eats the dash
    ("He said\n-well, nothing", "He said well, nothing"),  # "A / - B" needs a space after the dash
    ("Wait, I'm\n- not done", "Wait, I'm not done"),  # lowercase continuation without sentence end is not a new speaker
    ("So\n-- you know", "So - you know"),
])
def test_cues_of_one_speaker_are_not_split(body: str, text: str) -> None:
    assert subtitle_cues(_srt([(1.0, 3.0, body)])) == [(1.0, 3.0, text)]


def test_split_time_follows_the_length_of_the_lines() -> None:
    (s1, e1, _), (s2, e2, _) = subtitle_cues(_srt([(0.0, 10.0, "- No.\n- " + "a" * 27)]))
    assert (s1, e2) == (0.0, 10.0) and e1 == s2
    assert e1 == pytest.approx(0.1 + 9.8 * 3 / 30, abs=1e-3)  # 0.1 s each, the rest by characters
    # a very short cue: no room for 0.1 s each, still forward in time and inside the cue
    short = subtitle_cues(_srt([(5.0, 5.15, "- Yes.\n- No.")]))
    assert len(short) == 2 and short[0][0] == 5.0 and short[1][1] == 5.15
    assert all(end >= start for start, end, _ in short) and short[0][1] == short[1][0]
    # an empty half is not a line
    assert subtitle_cues(_srt([(1.0, 2.0, "- <i></i>\n- Only me")])) == [(1.0, 2.0, "Only me")]


# -- parsing: ASS --------------------------------------------------------------------------------------------------

def test_ass_dialogue_names_styles_breaks_and_drawings() -> None:
    text = _ass([
        "Dialogue: 0,0:00:05.00,0:00:07.50,Default,Light,0,0,0,,{\\i1}I am{\\i0} justice,\\Nyou know",
        "Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,First\\nline\\hhere",
        "Dialogue: 0,0:00:10.00,0:01:30.00,OP-Romaji,,0,0,0,,{\\k20}la {\\k30}la",
        "Dialogue: 0,0:00:10.00,0:01:30.00,ED English,,0,0,0,,the ending song",
        "Dialogue: 0,0:01:40.00,0:01:42.00,Signs,Sign,0,0,0,,{\\pos(10,20)}Police Station",
        "Dialogue: 0,0:01:43.00,0:01:44.00,Default,Sign,0,0,0,,Said aloud",
        "Dialogue: 0,0:01:45.00,0:01:46.00,Default,Ryuk,0,0,0,,{\\p1}m 0 0 l 100 0 100 100{\\p0}",
        "Dialogue: 0,0:01:47.00,0:01:48.00,Default,Ryuk,0,0,0,,{\\p1}m 0 0 l 1 1{\\p0}Apples{\\pos(1,1)}!",
        "Comment: 0,0:01:50.00,0:01:51.00,Default,,0,0,0,,a note of the translator",
        "Dialogue: 0,0:02:00.00,0:02:04.00,Alt,L,0,0,0,,- Who are you?\\N- Nobody.",
    ])
    entries = parse_subtitle_entries(text)
    assert [(e.start, e.end, e.text, e.actor) for e in entries] == [
        (1.0, 3.0, "First line here", None),  # sorted by time; \n and \h are spaces
        (5.0, 7.5, "I am justice, you know", "Light"),  # commas in the text stay, \N joins
        (103.0, 104.0, "Said aloud", None),  # "Sign" is not a person
        (107.0, 108.0, "Apples!", "Ryuk"),  # the drawing is gone, the words after it stay
        (120.0, pytest.approx(122.5, abs=0.01), "Who are you?", None),  # two speakers: the Name is nobody's
        (pytest.approx(122.5, abs=0.01), 124.0, "Nobody.", None),
    ]
    assert entries[1].style == "Default" and entries[-1].style == "Alt"
    assert subtitle_cues(text) == [e.cue for e in entries]


def test_ass_format_line_sets_the_columns() -> None:
    text = _ass(["Dialogue: Marked=0,0:00:01.00,0:00:02.00,Main,Misa,0000,0000,0000,,Hello, Light"],
                fmt="Marked, Start, End, Style, Actor, MarginL, MarginR, MarginV, Effect, Text")
    assert parse_subtitle_entries(text) == [SubtitleEntry(1.0, 2.0, "Hello, Light", "Misa", "Main")]
    custom = "[Events]\nFormat: Start, End, Text\nDialogue: 0:00:01.50,0:00:02.00,Short, form\n"
    assert parse_subtitle_entries(custom) == [SubtitleEntry(1.5, 2.0, "Short, form")]


@pytest.mark.parametrize("style, dialogue", [
    ("Default", True), ("Main-Italics", True), ("Flashback", True), ("Notepad", True), ("Edward", True),
    ("OP", False), ("ED2", False), ("op_kanji", False), ("Signs", False), ("Episode Title", False),
    ("Karaoke-EN", False), ("Insert Song", False), ("Songs", False), ("TL Note", False), ("Credits", False),
])
def test_dialogue_styles(style: str, dialogue: bool) -> None:
    assert is_dialogue_style(style) is dialogue


def test_srt_text_mentioning_dialogue_is_not_ass() -> None:
    assert subtitle_cues(_srt([(1.0, 2.0, "Dialogue: it matters")])) == [(1.0, 2.0, "Dialogue: it matters")]


# -- records: who says the line ------------------------------------------------------------------------------------

def test_build_records_without_words_keeps_the_old_schema() -> None:
    asr = [_asr(0.0, 2.0, "S01", speaker_name="Jeff"), _asr(2.0, 6.0, "S02", "female")]
    records = build_records([(0.1, 1.9, "Hi"), (1.5, 5.0, "Hello"), (50.0, 51.0, "Nobody")], asr)
    assert records[0] == {"index": 1, "start": 100, "end": 1900, "duration": 1800, "text": ["Hi"], "gender": "male",
                          "speaker": "S01", "overlap": False, "ocr": False, "subtitle": True, "speaker_name": "Jeff"}
    assert (records[1]["speaker"], records[1]["gender"]) == ("S02", "female") and "speaker_name" not in records[1]
    assert (records[2]["speaker"], records[2]["gender"]) == (None, "unknown")


def test_word_speakers_beat_the_coarse_asr_cue() -> None:
    # one long ASR line of S01 covers both subtitle lines, but the words under the second one are S02's
    asr = [_asr(0.0, 6.0, "S01", "male"), _asr(20.0, 22.0, "S02", "female", speaker_name="Misa", person_id="p7")]
    words = [_word(0.2, 0.8, "S01"), _word(0.9, 1.6, "S01"), _word(2.1, 2.3, "S01"),
             _word(3.1, 3.9, "S02"), _word(4.0, 4.8, "S02"), _word(4.9, 5.1, None)]
    cues = [(0.0, 2.5, "Line A"), (2.0, 5.5, "Line B")]
    assert [r["speaker"] for r in build_records(cues, asr)] == ["S01", "S01"]  # the old way
    first, second = build_records(cues, asr, words=words)
    assert (first["speaker"], first["gender"]) == ("S01", "male")
    assert (second["speaker"], second["gender"]) == ("S02", "female")  # S02's record does not overlap: any of theirs
    assert (second["speaker_name"], second["person_id"]) == ("Misa", "p7")
    assert "speaker_name" not in first


def test_word_vote_sums_time_per_speaker_and_skips_ocr_words() -> None:
    asr = [_asr(0.0, 10.0, "S01")]
    words = [_word(0.0, 1.0, "S02"), _word(1.0, 1.4, "S03"), _word(1.5, 1.9, "S03"), _word(2.0, 2.4, "S03"),
             _word(0.0, 4.0, "S09", source="ocr"), _word(3.9, 9.0, "S04")]
    # S03: 1.2 s in three words > S02: 1.0 s in one; the long OCR word and the 0.1 s edge of S04 do not win
    assert build_records([(0.0, 4.0, "x")], asr, words=words)[0]["speaker"] == "S03"
    # only OCR words under the cue: better than nothing
    assert build_records([(0.0, 4.0, "x")], asr, words=[words[4]])[0]["speaker"] == "S09"
    # a word that only touches the cue is not in it
    assert build_records([(4.0, 5.0, "x")], [], words=[_word(3.0, 4.0, "S02")])[0]["speaker"] is None


def test_falls_back_to_the_asr_cue_without_speaker_words() -> None:
    asr = [_asr(0.0, 3.0, "S01", "female")]
    for words in ([], [_word(0.5, 1.0, None)], [_word(30.0, 31.0, "S05")], [{"text": "broken"}]):
        record = build_records([(0.2, 2.8, "x")], asr, words=words)[0]
        assert (record["speaker"], record["gender"]) == ("S01", "female")


def test_speaker_cards_give_what_the_asr_records_lack() -> None:
    cards = [{"id": "S02", "name": "L", "gender": "male", "person_id": "p2"}, {"id": "S01", "gender": "female"}]
    asr = [_asr(0.0, 5.0, "S01", "male")]
    record = build_records([(1.0, 2.0, "x")], asr, words=[_word(1.1, 1.9, "S02")], speakers=cards)[0]
    assert (record["speaker"], record["gender"], record["speaker_name"], record["person_id"]) == ("S02", "male", "L", "p2")
    # the gender of the speaker's own record stays; the card fills only an unknown one
    assert build_records([(1.0, 2.0, "x")], asr, speakers=cards)[0]["gender"] == "male"
    by_id = {"S01": {"gender": "female", "name": "Naomi"}}
    record = build_records([(1.0, 2.0, "x")], [_asr(0.0, 5.0, "S01", "unknown")], speakers=by_id)[0]
    assert (record["gender"], record["speaker_name"]) == ("female", "Naomi")


def test_gender_by_voice_is_carried_over_with_enough_overlap() -> None:
    by_voice = {"p_female": 0.97, "speaker_gender": "male"}
    asr = [_asr(0.0, 4.0, "S01", "female", gender_by_voice=by_voice), _asr(4.0, 20.0, "S01", "male")]
    cues = [(0.5, 3.5, "inside"),  # covers most of the record
            (3.0, 9.0, "edge"),  # 1 s of a 6 s cue and of a 4 s record: not enough, and the other record owns it
            (3.9, 4.0, "tiny"),  # all of the cue lies in the record
            (0.0, 10.0, "long")]  # the record lies in the cue, but the plain record overlaps more
    records = build_records(cues, asr)
    assert records[0]["gender"] == "female" and records[0]["gender_by_voice"] == by_voice
    assert records[0]["gender_by_voice"] is not by_voice  # a copy
    assert records[1]["gender"] == "male" and "gender_by_voice" not in records[1]
    assert records[2]["gender"] == "female" and "gender_by_voice" in records[2]
    assert records[3]["gender"] == "male" and "gender_by_voice" not in records[3]

    # a weak overlap with the re-gendered record alone: the speaker's own gender, not the line's
    alone = build_records([(3.5, 8.0, "weak")], asr[:1])[0]
    assert (alone["speaker"], alone["gender"]) == ("S01", "male") and "gender_by_voice" not in alone

    # the words say another speaker: the other one's voice gender is not theirs
    words = [_word(0.6, 3.4, "S02")]
    other = build_records([(0.5, 3.5, "inside")], asr + [_asr(30.0, 31.0, "S02", "male")], words=words)[0]
    assert (other["speaker"], other["gender"]) == ("S02", "male") and "gender_by_voice" not in other


def test_ass_actor_is_kept_as_metadata() -> None:
    records = build_records([SubtitleEntry(0.0, 1.0, "Hi", actor="Light"), SubtitleEntry(1.0, 2.0, "Yo"),
                             (2.0, 3.0, "tuple")], [_asr(0.0, 3.0, "S01")])
    assert records[0]["subtitle_actor"] == "Light" and records[0]["speaker"] == "S01"
    assert "subtitle_actor" not in records[1] and "subtitle_actor" not in records[2]


def test_check_cues_still_takes_plain_tuples() -> None:
    cues = [(float(i), i + 0.8, "x") for i in range(12)]
    assert check_cues(cues, [_asr(0.0, 12.0, "S01")]) is None
    assert "only 3 cues" in (check_cues(cues[:3], []) or "")


# -- the whole stage -----------------------------------------------------------------------------------------------

def _episode(tmp_path: Path, n: int = 12) -> list[dict[str, Any]]:
    """ASR of one speaker (S01) in long lines; the words say S01 and S02 take turns every 3 s."""
    asr = [{"index": i + 1, "start": i * 6000, "end": i * 6000 + 5800, "duration": 5800, "text": ["asr"],
            "gender": "male", "speaker": "S01", "overlap": False, "ocr": False} for i in range(n // 2)]
    words = [_word(i * 3.0 + 0.2 + k * 0.5, i * 3.0 + 0.6 + k * 0.5, f"S0{1 + i % 2}") for i in range(n) for k in range(4)]
    cards = [{"id": "S01", "name": "Light", "gender": "male"},
             {"id": "S02", "name": "Misa", "gender": "female", "person_id": "misa"}]
    (tmp_path / "subs.en.json").write_text(json.dumps(asr), encoding="utf-8")
    (tmp_path / "words.json").write_text(json.dumps(words), encoding="utf-8")
    (tmp_path / "speakers.json").write_text(json.dumps(cards), encoding="utf-8")
    return asr


def test_apply_uses_words_and_speaker_cards_of_the_folder(tmp_path: Path) -> None:
    asr = _episode(tmp_path)
    srt = tmp_path / "subs.source.en.srt"
    srt.write_text(_srt([(i * 3.0 + 0.1, i * 3.0 + 2.6, f"Line {i}") for i in range(12)]), encoding="utf-8")
    assert apply_subtitles_first(tmp_path, srt) is True
    records = json.loads((tmp_path / "subs.en.json").read_text(encoding="utf-8"))
    assert [r["speaker"] for r in records] == ["S01", "S02"] * 6
    assert records[1]["gender"] == "female" and records[1]["speaker_name"] == "Misa" and records[1]["person_id"] == "misa"
    assert records[0]["gender"] == "male" and records[0]["speaker_name"] == "Light"
    assert all(isinstance(r["text"], list) and r["subtitle"] for r in records)
    assert json.loads((tmp_path / "subs.en.asr.json").read_text(encoding="utf-8")) == asr
    report = json.loads((tmp_path / "subtitles_first.json").read_text(encoding="utf-8"))
    assert report == {"used": True, "source": str(srt), "cues": 12, "asr_records": 6, "non_speech": 0}


def test_apply_without_words_or_with_broken_ones_takes_the_asr_speaker(tmp_path: Path) -> None:
    _episode(tmp_path)
    (tmp_path / "words.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "speakers.json").unlink()
    srt = tmp_path / "subs.source.en.srt"
    srt.write_text(_srt([(i * 3.0 + 0.1, i * 3.0 + 2.6, f"Line {i}") for i in range(12)]), encoding="utf-8")
    assert apply_subtitles_first(tmp_path, srt) is True
    records = json.loads((tmp_path / "subs.en.json").read_text(encoding="utf-8"))
    assert {r["speaker"] for r in records} == {"S01"} and all("speaker_name" not in r for r in records)


def test_apply_reads_ass_and_splits_dialogue(tmp_path: Path) -> None:
    _episode(tmp_path)
    events = [f"Dialogue: 0,{_stamp(i * 3.0 + 0.1).replace(',', '.')[1:-1]},{_stamp(i * 3.0 + 2.6).replace(',', '.')[1:-1]},"
              f"Default,{'Misa' if i % 2 else ''},0,0,0,,{{\\i1}}Line {i}" for i in range(10)]
    events.append("Dialogue: 0,0:00:30.00,0:00:36.00,Default,,0,0,0,,- Ten?\\N- Eleven!")
    events.append("Dialogue: 0,0:00:00.00,0:00:36.00,OP,,0,0,0,,la la la")
    ass = tmp_path / "subs.source.en.srt"  # the stage reads the content, not the suffix
    ass.write_text(_ass(events), encoding="utf-8")
    assert apply_subtitles_first(tmp_path, ass) is True
    records = json.loads((tmp_path / "subs.en.json").read_text(encoding="utf-8"))
    assert len(records) == 12 and [r["index"] for r in records] == list(range(1, 13))
    assert records[1]["text"] == ["Line 1"] and records[1]["subtitle_actor"] == "Misa" and records[1]["speaker"] == "S02"
    assert "subtitle_actor" not in records[0]
    assert [r["text"] for r in records[10:]] == [["Ten?"], ["Eleven!"]]
    assert [r["speaker"] for r in records[10:]] == ["S01", "S02"]  # each half got its own speaker from the words
    assert json.loads((tmp_path / "subtitles_first.json").read_text(encoding="utf-8"))["cues"] == 12


def test_apply_partial_window_keeps_absolute_times_and_word_speakers(tmp_path: Path) -> None:
    srt = tmp_path / "subs.source.en.srt"
    srt.write_text(_srt([(i * 3.0, i * 3.0 + 2.0, f"Line {i}") for i in range(20)]), encoding="utf-8")
    asr = [_asr(15.0, 32.0, "S01")]
    words = [_word(i * 3.0 + 0.3, i * 3.0 + 1.7, f"S0{1 + i % 2}") for i in range(5, 11)]
    words.append(_word(40.0, 41.0, "S07"))  # outside the window: no cue asks for it
    (tmp_path / "subs.en.json").write_text(json.dumps(asr), encoding="utf-8")
    (tmp_path / "words.json").write_text(json.dumps(words), encoding="utf-8")
    assert apply_subtitles_first(tmp_path, srt, start=15.0, duration=17.0) is True
    records = json.loads((tmp_path / "subs.en.json").read_text(encoding="utf-8"))
    assert len(records) == 6 and records[0]["start"] == 15_000 and records[-1]["end"] == 32_000
    assert [r["speaker"] for r in records] == ["S02", "S01", "S02", "S01", "S02", "S01"]


def test_apply_falls_back_when_the_subtitles_do_not_fit(tmp_path: Path) -> None:
    asr = _episode(tmp_path)
    ass = tmp_path / "subs.source.en.srt"
    ass.write_text(_ass(["Dialogue: 0,0:00:00.00,0:00:36.00,OP,,0,0,0,,la la la"] * 15), encoding="utf-8")  # songs only
    assert apply_subtitles_first(tmp_path, ass) is False
    assert json.loads((tmp_path / "subs.en.json").read_text(encoding="utf-8")) == asr
    report = json.loads((tmp_path / "subtitles_first.json").read_text(encoding="utf-8"))
    assert report["used"] is False and "only 0 cues" in report["fallback"]


def test_ass_non_latin_actor_bom_and_duplicate_layers_and_label_ru() -> None:
    text = "\ufeff[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n" + "\n".join([
        "Dialogue: 0,0:00:01.00,0:00:03.00,Default,ミサ,0,0,0,,Hello Light",
        "Dialogue: 1,0:00:01.00,0:00:03.00,Default,ミサ,0,0,0,,Hello Light",  # duplicate shadow layer
        "Dialogue: 0,0:00:04.00,0:00:06.00,Default,Лайт,0,0,0,,– JEFF: Come in",
    ])
    entries = parse_subtitle_entries(text)
    assert [(e.text, e.actor) for e in entries] == [("Hello Light", "ミサ"), ("Come in", "Лайт")]
    records = build_records(entries, [], words=[_word(1.2, 2.8, "S01")],
                            speakers=[{"id": "S01", "name": "Misa", "label_ru": "Миса", "gender": "female"}])
    assert records[0]["speaker_name"] == "Миса" and records[0]["subtitle_actor"] == "ミサ"
