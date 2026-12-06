"""Subtitle sound descriptions (SDH) are never voiced: detection, inline clean-up, the subtitle transcript, the dubbing
script and the show profile default (``stt.show_events``, ``stt.subtitles_first``, ``stt.dub``, ``stt.shows``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from stt import crowd, dub
from stt.show_events import is_non_speech, is_sdh_text, mark_non_speech, strip_non_speech_annotations
from stt.shows import ShowProfile
from stt.subtitles import file_pieces, parse_cue_text
from stt.subtitles_first import SubtitleEntry, _said, build_records

VOICES = {"female": 1, "male": 2, "unknown": 2}

# whole-line cues heard voiced in "Superman: Doomsday" (dub.ru.f5.json) and The Amazing Race (subs.source.en.srt)
SDH_LINES = [
    "[DINGS]", "[LASER DRILL WHINES]", "[CRASHING]", "[HISSING]", "[SPACECRAFT WHINING]",
    "[SPEAKING IN ALIEN LANGUAGE]",
    "[DOOMSDAY ROARS]", "[BONES CRACKING]", "[RUSTLING]", "[ANTLERS BREAK]", "[DOG BARKING]", "[DOG YELPS]",
    "[TREES CRASHING]", "[BULLETS ZINGING]", "[INHALES DEEPLY]", "[HELICOPTER WHIRRING]", "[THUDS]", "[GROWLS]",
    "[VOMITS]", "[BREATHES DEEPLY]", "[TRAIN HORN BLOWING]", "[POUNDING]", "[WHOOSHING]", "[SIREN WAILING]",
    "[GUNSHOT]", "[ENGINES STARTING THEN SIRENS WAILING]", "[CAMERA SHUTTER CLICKS]", "[CAT MEOWS]", "[PURRS]",
    "[TIRES SCREECHING AND SIRENS WAILING]", "[OFFICERS YELLING]", "[LOIS MOANING]", "[CONTROL CLICKS]", "[GUN COCKS]",
    "[KRYPTONITE GUN FIRES]", "[ENGLISH SDH]", "[ГРОХОТ]", "[ДУМСДЭЙ РЫЧИТ]", "[АНГЛИЙСКИЕ СУБТИТРЫ ДЛЯ ГЛУХИХ]",
    "[JEFF]", "[CRASHING] [MAN GASPING]", "- [YELLING]", "<i>[CREAKING]</i>", "【拍手】",
    "(<i> Amie whoops</i> )", "(<i> Frank yelling</i> )", "(<i> bellows</i> )", "(<i> both squealing</i> )",
    "(<i> camera whirs</i> )", "(<i> horns beeping</i> )", "(<i> dinging</i> )", "(DOG BARKING)", "(GUNSHOT)",
    "(ENGLISH SDH)", "(laughs)", "(applause) (cheering)", "（笑い声）", "（拍手）", "（ため息）",
    "(<i> over P.A. system</i> )", "(тяжело дышит)", "(смеётся)", "(говорит на японском языке)", "♪ la la ♪", "♪",
    "# Happy birthday #",
]
SPOKEN_LINES = [
    "(Wait, what if he knows?)", "(I have to find him.)", "(laughs) That was close", "He said (I think) yes.",
    "(Я должна его найти.)", "(Он ударил меня!)", "Ha ha!", "Wow!", "Just look at him.", "(OK)",
]


@pytest.mark.parametrize("text", SDH_LINES)
def test_sound_descriptions_are_non_speech(text: str) -> None:
    assert is_non_speech(text) and is_sdh_text(text)


@pytest.mark.parametrize("text", SPOKEN_LINES)
def test_dialogue_and_parenthesized_thoughts_are_speech(text: str) -> None:
    assert not is_non_speech(text)


@pytest.mark.parametrize("text, spoken", [
    ("[WHISPERING] Are you suicidal?", "Are you suicidal?"),
    ("[ШЁПОТОМ] Жить надоело?", "Жить надоело?"),
    ("[PANTING] Do tell.", "Do tell."),
    ("[ТЯЖЕЛО ДЫШИТ] Да неужели.", "Да неужели."),
    ("(laughs) That was close", "That was close"),
    ("(sighs) Okay.", "Okay."),
    ("Hello [LAUGHS] .", "Hello."),
    ("- [GASPS] No!", "- No!"),
    ("<i>[sighs]</i> Fine.", "Fine."),
    ("He said (I think) yes.", "He said (I think) yes."),
    ("Plain line, nothing to strip.", "Plain line, nothing to strip."),
    ("[DINGS]", ""),
    ("(<i> camera whirs</i> )", ""),
    ("♪ la la ♪", ""),
])
def test_inline_annotations_are_stripped(text: str, spoken: str) -> None:
    assert strip_non_speech_annotations(text) == spoken


def test_mark_non_speech_marks_only_descriptions() -> None:
    records = [{"text": ["[DINGS]"]}, {"text": ["(I have to find him.)"]}, {"text": ["Hi"], "non_speech": True}]
    assert mark_non_speech(records, key="text") == 2
    assert [r.get("non_speech") for r in records] == [True, None, True]


@pytest.mark.parametrize("line, said", [
    ("LUTHOR [IN VOICEOVER]: Just look at him.", "Just look at him."),
    ("MAN [OVER MEGAPHONE]: We need to clear this area.", "We need to clear this area."),
    ("NEWSCASTER [ON TV]: Breaking news.", "Breaking news."),
    (">> JEFF: Come on in, guys!", "Come on in, guys!"),
    ("MAN ( over P.A. system ): This is the Kennedy Airport.", "This is the Kennedy Airport."),
    ("- WOMAN 2: Over here.", "Over here."),
    ("JEFF: Hi.", "Hi."),
])
def test_speaker_labels_with_qualifiers_are_dropped(line: str, said: str) -> None:
    assert _said([line]) == said


def _entries(*texts: str) -> list[SubtitleEntry]:
    return [SubtitleEntry(n * 2.0, n * 2.0 + 1.5, text) for n, text in enumerate(texts)]


def test_subtitle_records_mark_descriptions_and_clean_inline_cues() -> None:
    asr = [{"index": 1, "start": 0, "end": 12000, "text": ["x"], "speaker": "S01", "gender": "male"}]
    texts = ["[DINGS]", "[WHISPERING] Are you suicidal?", "(<i> camera whirs</i> )", "(I have to find him.)",
             "(laughs) That was close", "[GROWLS] [VOMITS]"]
    entries = [SubtitleEntry(e.start, e.end, _said([e.text])) for e in _entries(*texts)]
    records = build_records(entries, asr, preserve_non_speech=True)
    assert [r.get("non_speech", False) for r in records] == [True, False, True, False, False, True]
    assert [r["text"] for r in records] == [["[DINGS]"], ["Are you suicidal?"], ["(<i> camera whirs</i> )"],
                                            ["(I have to find him.)"], ["That was close"], ["[GROWLS] [VOMITS]"]]
    assert all(r["speaker"] == "S01" for r in records)  # a description keeps the speaker fields
    legacy = build_records(entries, asr, preserve_non_speech=False)
    assert not any(r.get("non_speech") for r in legacy) and legacy[1]["text"] == ["[WHISPERING] Are you suicidal?"]


def _rec(index: int, text: str, text_en: str | None = None, **extra: Any) -> dict[str, Any]:
    return {"index": index, "start": index * 2000, "end": index * 2000 + 1500, "text": [text],
            "text_en": [text_en if text_en is not None else text], "gender": "male", "speaker": "S01", **extra}


def test_dub_plan_skips_descriptions_and_voices_the_words_of_annotated_lines() -> None:
    records = [_rec(1, "[ШЁПОТОМ] Жить надоело?", "[WHISPERING] Are you suicidal?"),
               _rec(2, "[ТЯЖЕЛО ДЫШИТ] Да неужели.", "[PANTING] Do tell."),
               _rec(3, "[ГРОХОТ]", "[CRASHING]"),
               _rec(4, "[АНГЛИЙСКИЕ СУБТИТРЫ ДЛЯ ГЛУХИХ]", "[ENGLISH SDH]"),
               _rec(5, "[ЗВОН]", "Ding."),  # the English is speech, the translation only a cue
               _rec(6, "Пошли.", "Let's go."),
               _rec(7, "", "[DINGS]", non_speech=True)]
    voiced, skipped = dub.plan(records, VOICES, non_speech=True)
    assert [(r["source_index"], r["text"]) for r in voiced] == [
        (1, ["Жить надоело?"]), (2, ["Да неужели."]), (6, ["Пошли."])]
    assert voiced[0]["text_en"] == ["[WHISPERING] Are you suicidal?"]  # the source line is kept as it was
    assert [(s["index"], s["skip_reason"]) for s in skipped] == [(3, "non_speech"), (4, "non_speech"),
                                                                 (5, "non_speech"), (7, "non_speech")]
    assert [(s["start"], s["end"]) for s in skipped] == [(6000, 7500), (8000, 9500), (10000, 11500), (14000, 15500)]
    assert crowd.groups(skipped) == []  # no generated crowd shouts
    as_written, _ = dub.plan(records, VOICES, non_speech=True, text_corrected={1})
    assert as_written[0]["text"] == ["[ШЁПОТОМ] Жить надоело?"]  # a person wrote this text
    legacy, legacy_skipped = dub.plan(records, VOICES)
    assert legacy[0]["text"] == ["[ШЁПОТОМ] Жить надоело?"] and [s["index"] for s in legacy_skipped] == [7]


def test_text_corrections_are_tracked(tmp_path: Path) -> None:
    rows = [_rec(1, "[ШЁПОТОМ] Жить надоело?"), _rec(2, "Пошли."), _rec(3, "Ага.")]
    (tmp_path / "subs.ru.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "speakers.json").write_text("[]", encoding="utf-8")
    corrections = {"1": {"text": "[ШЁПОТОМ] Жить надоело?"}, "2": {"gender": "female"}}
    (tmp_path / "corrections.json").write_text(json.dumps(corrections, ensure_ascii=False), encoding="utf-8")
    records, skip, corrected, text_corrected = dub.load_corrected_records(tmp_path)
    assert (skip, corrected, text_corrected) == (set(), {2}, {1}) and len(records) == 3
    assert dub.load_records(tmp_path)[1:] == (set(), {2})


def test_dub_cli_cleans_with_the_profile_flag(tmp_path: Path) -> None:
    rows = [_rec(1, "[ШЁПОТОМ] Жить надоело?", "[WHISPERING] Are you suicidal?"), _rec(2, "[ГРОХОТ]", "[CRASHING]")]
    (tmp_path / "subs.ru.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    dub.main([str(tmp_path), "--preserve-non-speech", "--no-subtitle-check"])
    script = json.loads((tmp_path / "dub.ru.json").read_text(encoding="utf-8"))
    assert [r["text"] for r in script] == [["Жить надоело?"]]
    assert "ШЁПОТОМ" not in (tmp_path / "dub.ru.srt").read_text(encoding="utf-8")
    dub.main([str(tmp_path), "--no-preserve-non-speech", "--no-subtitle-check"])
    assert len(json.loads((tmp_path / "dub.ru.json").read_text(encoding="utf-8"))) == 2


def test_every_show_keeps_non_speech_by_default_and_may_opt_out() -> None:
    assert ShowProfile().preserve_non_speech is True
    assert ShowProfile.from_config({}).preserve_non_speech is True
    assert ShowProfile.from_config({"show": {}}).dub_key() == ""
    off = ShowProfile.from_config({"show": {"preserve_non_speech": False}})
    assert off.preserve_non_speech is False and off.dub_key() != ""


def test_fill_pieces_never_carry_sung_or_split_descriptions() -> None:
    srt = ("1\n00:00:01,000 --> 00:00:03,000\n♪ I ain't worried about it ♪\n\n"
           "2\n00:00:04,000 --> 00:00:06,000\n[ENGINES STARTING THEN\nSIRENS WAILING]\n\n"
           "3\n00:00:07,000 --> 00:00:09,000\n# Happy birthday #\n\n"
           "4\n00:00:10,000 --> 00:00:12,000\n[GASPS] We made it!\n")
    cues = parse_cue_text(srt)
    spoken = [p.tokens for p in file_pieces(cues, spoken_only=True)]
    assert [t for t in spoken if t] == [["we", "made", "it"]]
    legacy = [t for t in (p.tokens for p in file_pieces(cues)) if t]
    assert ["i", "ain't", "worried", "about", "it"] in legacy  # labelled chants still name who sings


# ---------------------------------------------------------------- review fixes: precision of "(...)"

# said in parentheses (thoughts, asides, abbreviations, words that only look like a sound stem): stays dialogue
PAREN_SPEECH = [
    "(I HAVE TO FIND HIM.)", "(Я ДОЛЖНА ЕГО НАЙТИ.)", "(WE'RE DONE)", "(GOOD MORNING)", "(Good morning)",
    "(Just kidding)", "(Nothing)", "(Something)", "(Darling)", "(Interesting)", "(Stop talking)", "(HELP)", "(YES)",
    "(CIA)", "(FBI)", "(USA)", "(США)", "(ФСБ)", "(blue pants)", "(explore the island)", "(roughly speaking)",
    "(chimney)", "(snorkel)", "(лайк)", "(ударение)", "(громадный)", "（息子）",
]
# a sound or stage cue in the third person, Russian with prefixed verbs, Japanese: not said
PAREN_CUES = [
    "(he sighs)", "(she laughs)", "(they cheer)", "(clears his throat)", "(music continues to play)", "(он смеётся)",
    "(засмеялся)", "(откашливается)", "(вскрикнула)", "(пробормотал)", "(неразборчиво)", "(тишина)", "(поёт)",
    "(по телефону)", "(говорит по-английски)", "(speaking Spanish)", "(pants heavily)", "(snoring)", "(chimes)",
    "(explosion)", "(лает)", "(гром)", "(глухие удары)", "（笑い声）", "（拍手）", "（ため息）", "（足音）", "（電話）",
]


@pytest.mark.parametrize("text", PAREN_SPEECH)
def test_parenthesized_speech_without_sound_words_is_kept(text: str) -> None:
    assert not is_non_speech(text) and strip_non_speech_annotations(text) == text


@pytest.mark.parametrize("text", PAREN_CUES)
def test_third_person_russian_and_japanese_cues_are_non_speech(text: str) -> None:
    assert is_non_speech(text) and is_sdh_text(text) and strip_non_speech_annotations(text) == ""


@pytest.mark.parametrize("text", ["He works for the agency (CIA) now.", "You are fired (just kidding)"])
def test_inline_asides_stay_in_the_line(text: str) -> None:
    assert strip_non_speech_annotations(text) == text


@pytest.mark.parametrize("text, spoken", [
    ("[SIGHS] 12:30", "12:30"),
    ("[ON RADIO] 10-4.", "10-4."),
    ("[SHOUTING] 3, 2, 1!", "3, 2, 1!"),
    ("<i><b>[sighs]</b></i> Fine.", "Fine."),
    ("He was, (laughs), here.", "He was, here."),
    ("Hello, (laughs).", "Hello."),
    ("Hello! ♪ la la ♪", "Hello!"),
    ("Hello! ♪ la la", "Hello!"),
    ("- [SIGHS]\n- Hello", "- Hello"),
    ("He said (I think (laughs)) yes.", "He said (I think) yes."),
])
def test_stripping_keeps_numbers_and_tidies_what_the_cue_left(text: str, spoken: str) -> None:
    assert strip_non_speech_annotations(text) == spoken
    assert not is_non_speech(text)


@pytest.mark.parametrize("text", [
    "([SIGHS])", "- [SIGHS]\n- [COUGHS]", "- [SIGHS] - [COUGHS]", "[SIGHS]...", "(laughs).", "Jeff: (laughs)",
    "♪ When the night has come", "And the land is dark ♪", "# Happy birthday to you\nHappy birthday dear Jeff #",
    "♪ Line one\nLine two ♪", ">> [DINGS]",
])
def test_detection_and_stripping_agree_on_lines_with_nothing_said(text: str) -> None:
    assert is_non_speech(text) and is_sdh_text(text) and strip_non_speech_annotations(text) == ""


@pytest.mark.parametrize("text", ["12:30", "(OK)", "Ha ha!", "We're #1!", "He said (I think) yes.", ""])
def test_detection_and_stripping_agree_on_speech(text: str) -> None:
    assert not is_non_speech(text) and strip_non_speech_annotations(text) == text


# ---------------------------------------------------------------- fill: spoken lines of a cue

@pytest.mark.parametrize("lines, spoken", [
    (["Hello! ♪ la la ♪"], ["Hello!"]),
    (["# Happy birthday to you", "Happy birthday dear Jeff #"], ["", ""]),
    (["♪ Line one", "Line two", "Line three ♪"], ["", "", ""]),
    (["[SIGHS", "No, wait!"], ["[SIGHS", "No, wait!"]),
    ([":(", "(laughs) Hi"], [":(", "(laughs) Hi"]),
    (["[ENGINES STARTING THEN", "SIRENS WAILING]", "Go!"], ["", "", "Go!"]),
])
def test_spoken_lines_drop_songs_and_never_wipe_after_an_unclosed_bracket(lines: list[str],
                                                                          spoken: list[str]) -> None:
    from stt.subtitles import spoken_lines

    assert [line.strip() for line in spoken_lines(lines)] == spoken


# ---------------------------------------------------------------- subtitles first: labels and the fallback

@pytest.mark.parametrize("line", [
    "DAY 39: FINAL TRIBAL", "RULE 1: NEVER LOOK BACK.", "ROUND 2: FIGHT", "CHAPTER 1: THE BEGINNING",
    "I THINK: WE SHOULD GO.", "USA: the land of the free.", "WAIT: don't go!",
])
def test_headings_and_capitalised_speech_keep_their_colon(line: str) -> None:
    assert _said([line]) == line


def test_a_label_after_a_sound_tag_is_dropped_and_the_tag_cleaned_later() -> None:
    assert _said(["[WHISPERING] LUTHOR: Are you suicidal?"]) == "[WHISPERING] Are you suicidal?"
    asr = [{"index": 1, "start": 0, "end": 3000, "text": ["x"], "speaker": "S01", "gender": "male"}]
    entries = [SubtitleEntry(0.0, 2.0, _said(["[WHISPERING] LUTHOR: Are you suicidal?"]))]
    assert build_records(entries, asr, preserve_non_speech=True)[0]["text"] == ["Are you suicidal?"]


def test_subtitles_first_fallback_cleans_the_asr_transcript(tmp_path: Path) -> None:
    from stt.subtitles_first import REPORT, apply_subtitles_first

    asr = [{"index": 1, "start": 0, "end": 2000, "text": ["[SIGHS] Fine."], "speaker": "S01", "gender": "male"},
           {"index": 2, "start": 2000, "end": 4000, "text": ["[DINGS]"], "speaker": "S01", "gender": "male"}]
    (tmp_path / "subs.en.json").write_text(json.dumps(asr), encoding="utf-8")
    assert apply_subtitles_first(tmp_path, None, preserve_non_speech=True) is False
    out = json.loads((tmp_path / "subs.en.json").read_text(encoding="utf-8"))
    assert [r["text"] for r in out] == [["Fine."], ["[DINGS]"]] and out[1]["non_speech"] is True
    assert json.loads((tmp_path / REPORT).read_text(encoding="utf-8"))["non_speech"] == 1


# ---------------------------------------------------------------- the dubbing script

def test_a_text_written_by_a_person_rescues_a_line_taken_for_a_sound() -> None:
    records = [_rec(1, "Лайк.", "(LIKE)", non_speech=True), _rec(2, "", "[DINGS]", non_speech=True)]
    voiced, skipped = dub.plan(records, VOICES, non_speech=True, text_corrected={1, 2})
    assert [(r["source_index"], r["text"]) for r in voiced] == [(1, ["Лайк."])]
    assert [(s["index"], s.get("skip_reason")) for s in skipped] == [(2, None)]  # "empty", not a sound
    _, still = dub.plan(records, VOICES, non_speech=True)
    assert [s["skip_reason"] for s in still] == ["non_speech", "non_speech"]


def test_an_annotated_interjection_is_an_interjection() -> None:
    records = [_rec(1, "О.", "[SIGHS] Oh.")]
    voiced, skipped = dub.plan(records, VOICES, non_speech=True, interjections="all")
    assert voiced == [] and skipped[0].get("skip_reason") is None and skipped[0]["reason"] == "interjection"


# ---------------------------------------------------------------- stamps, presets, own voice

def test_transcript_stamp_follows_preserve_non_speech_with_subtitles_first() -> None:
    assert ShowProfile.from_config({}).transcribe_key() == ""
    assert ShowProfile.from_config({"show": {"preserve_non_speech": False}}).transcribe_key() == ""  # ASR only
    on = ShowProfile.from_config({"show": {"subtitles_first": True}}).transcribe_key()
    off = ShowProfile.from_config({"show": {"subtitles_first": True, "preserve_non_speech": False}}).transcribe_key()
    assert on and off and on != off


def test_previous_preset_keeps_every_line_voiced() -> None:
    from stt.config import apply_preset, load_config

    config = apply_preset(load_config(Path(__file__).resolve().parents[1] / "stt_config.json"), "previous")
    assert ShowProfile.from_config(config).preserve_non_speech is False


def test_own_voice_never_clones_a_sound_description() -> None:
    from stt.own_voice import is_plain_cue

    assert is_plain_cue({"speaker": "S01"}) and not is_plain_cue({"speaker": "S01", "non_speech": True})


# ---------------------------------------------------------------- translation

def test_cue_windows_ignore_a_following_sound_description() -> None:
    from stt.translate import cue_windows

    records = [{"start": 0, "end": 1000}, {"start": 1100, "end": 1500, "non_speech": True},
               {"start": 3000, "end": 4000}]
    assert cue_windows(records, extend_s=1.0) == [2.0, 1.4, 2.0]
    assert cue_windows([{k: v for k, v in r.items() if k != "non_speech"} for r in records], 1.0)[0] == 1.1


def test_incremental_translation_is_not_reused_when_a_sound_line_becomes_speech(tmp_path: Path) -> None:
    from stt.translate import translation_input_signature, try_incremental_update

    records = [{"index": 1, "start": 0, "end": 1000, "text": ["Hi."], "speaker": "S01", "gender": "male"},
               {"index": 2, "start": 2000, "end": 3000, "text": ["(LIKE)"], "speaker": "S01", "gender": "male"}]
    speakers = [{"id": "S01", "gender": "male"}]
    signature = translation_input_signature(records, speakers)
    rows = [{**records[0], "text": ["Привет."]}, {**records[1], "text": [""], "non_speech": True}]
    (tmp_path / "subs.ru.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "subs.ru.usage.json").write_text(json.dumps({"input_signature": signature}), encoding="utf-8")
    fail = lambda: pytest.fail("no LLM request expected")  # noqa: E731
    assert try_incremental_update(tmp_path, records, speakers, fail, signature=signature) is None
    marked = [records[0], {**records[1], "non_speech": True}]
    assert try_incremental_update(tmp_path, marked, speakers, fail,
                                  signature=translation_input_signature(marked, speakers)) == "metadata_only"


# ---------------------------------------------------------------- Subtitle Edit, the UI and the line preview

def _edit_episode(tmp_path: Path) -> Path:
    folder = tmp_path / "ep"
    folder.mkdir()
    rows = [{"index": 1, "start": 1000, "end": 3000, "text": ["Привет."], "gender": "male", "speaker": "S01",
             "speaker_name": "Джефф", "text_en": ["Hi."], "window_ms": 2500},
            {"index": 2, "start": 4000, "end": 5000, "text": [""], "gender": "male", "speaker": "S01",
             "speaker_name": "Джефф", "text_en": ["[DINGS]"], "window_ms": 1200, "non_speech": True},
            {"index": 3, "start": 6000, "end": 7000, "text": ["[ШЁПОТОМ] Жить надоело?"], "gender": "male",
             "speaker": "S01", "speaker_name": "Джефф", "text_en": ["[WHISPERING] Are you suicidal?"],
             "window_ms": 1200}]
    (folder / "subs.ru.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    (folder / "speakers.json").write_text(json.dumps([{"id": "S01", "label_ru": "Джефф", "gender": "male"}],
                                                     ensure_ascii=False), encoding="utf-8")
    return folder


def test_subtitle_edit_round_trip_leaves_sound_lines_alone_until_a_text_is_written(tmp_path: Path) -> None:
    from stt import subtitle_edit as se

    folder = _edit_episode(tmp_path)
    lines = {ln.index: ln for ln in se.current_lines(folder)}
    assert lines[2].skip and lines[2].non_speech and not lines[1].skip
    path = se.export_ass(folder, folder / "ep.ass")
    text = path.read_text(encoding="utf-8-sig")
    assert f",{se.STYLE_SKIP},Джефф,0,0,0,#2," in text
    assert se.changes(folder, se.read_edited(path)) == ([], [])  # untouched: no bogus {"skip": true}
    # the style alone switched back to a voice, no text: still nothing to voice, nothing written
    path.write_text(text.replace(f",{se.STYLE_SKIP},Джефф,0,0,0,#2,", ",Мужской,Джефф,0,0,0,#2,"),
                    encoding="utf-8-sig")
    assert se.changes(folder, se.read_edited(path))[0] == []
    # a text written for it (style left at "Не озвучивать") voices it
    path.write_text(text.replace("#2,", "#2,Дзынь!"), encoding="utf-8-sig")
    found, _ = se.changes(folder, se.read_edited(path))
    assert [(c.index, c.fix) for c in found] == [(2, {"text": "Дзынь!"})]
    se.apply(folder, found)
    records, skip, _, text_corrected = dub.load_corrected_records(folder)
    assert skip == set() and text_corrected == {2}
    voiced, _ = dub.plan(records, VOICES, non_speech=True, text_corrected=text_corrected)
    assert [r["source_index"] for r in voiced] == [1, 2, 3]
    # a time move of the untouched sound line writes no skip either
    (tmp_path / "b").mkdir()
    folder2 = _edit_episode(tmp_path / "b")
    found = se.set_line(folder2, 2, start=4100)
    assert [c.fix for c in found] == [{"start": 4100}]


def test_ui_table_shows_sound_lines_as_not_voiced(tmp_path: Path) -> None:
    from ui.tabs import edits

    folder = _edit_episode(tmp_path)
    rows = edits.edit_rows(str(tmp_path), folder.name, edits.SHOW[0], "")
    assert [r[3] for r in rows] == ["муж", "не озвучивать", "муж"]
    assert edits.save_line(str(tmp_path), folder.name, 2, "", None, "Мужской", True).endswith("ничего не изменилось.")
    assert not (folder / "corrections.json").exists() or json.loads((folder / "corrections.json").read_text()) == {}


def test_line_preview_voices_the_unedited_line_as_the_dub_does(tmp_path: Path) -> None:
    from ui import line_preview as lp

    folder = _edit_episode(tmp_path)
    (folder / "dub.report.f5.json").write_text(json.dumps({"preserve_non_speech": True}), encoding="utf-8")
    assert lp.spoken_text(folder, "f5", 3, "[ШЁПОТОМ] Жить надоело?") == "Жить надоело?"
    assert lp.spoken_text(folder, "f5", 3, "[ШЁПОТОМ] Жить надоело!") == "[ШЁПОТОМ] Жить надоело!"  # typed: as is
    (folder / "corrections.json").write_text(json.dumps({"3": {"text": "[ШЁПОТОМ] Жить надоело?"}},
                                                        ensure_ascii=False), encoding="utf-8")
    assert lp.spoken_text(folder, "f5", 3, "[ШЁПОТОМ] Жить надоело?") == "[ШЁПОТОМ] Жить надоело?"
    (folder / "corrections.json").unlink()
    (folder / "dub.report.f5.json").write_text(json.dumps({}), encoding="utf-8")
    assert lp.spoken_text(folder, "f5", 3, "[ШЁПОТОМ] Жить надоело?") == "[ШЁПОТОМ] Жить надоело?"


def test_japanese_dialogue_in_parentheses_is_kept_while_sdh_cues_are_dropped() -> None:
    assert is_non_speech("（電話が鳴る）")
    assert is_non_speech("（赤ちゃんの泣き声）")
    assert is_non_speech("（ドアが開く）")
    assert not is_non_speech("（電話して）")
    assert not is_non_speech("（笑顔が好き）")
    assert not is_non_speech("（泣かないで）")
    assert strip_non_speech_annotations("（電話して）今すぐ。") == "（電話して）今すぐ。"


def test_speaker_label_before_lowercase_dialogue_is_stripped() -> None:
    from stt.subtitles_first import _without_label

    assert _without_label("JEFF: come here.") == "come here."
    assert _without_label("[WHISPERING] LUTHOR: don't move.") == "[WHISPERING] don't move."
    assert _without_label("USA: the land of the free.") == "USA: the land of the free."
    assert _without_label("WAIT: don't go!") == "WAIT: don't go!"


def test_incremental_translate_recomputes_windows_when_line_becomes_non_speech(tmp_path: Path) -> None:
    from stt.translate import translation_input_signature, try_incremental_update

    records = [
        {"index": 1, "start": 0, "end": 2000, "text": ["Hello."], "gender": "male", "speaker": "S01"},
        {"index": 2, "start": 2100, "end": 3000, "text": ["[CRASHING]"], "gender": "unknown", "speaker": None},
        {"index": 3, "start": 5000, "end": 6000, "text": ["Still here."], "gender": "male", "speaker": "S01"},
    ]
    speakers = [{"id": "S01", "gender": "male"}]
    sig = translation_input_signature(records, speakers)
    # Previously line 2 was NOT marked non_speech, so line 1's window was squeezed to 2100 ms
    existing = [
        {**records[0], "text": ["Привет."], "text_en": ["Hello."], "window_ms": 2100, "budget_chars": 29},
        {**records[1], "text": ["[ГРОХОТ]"], "text_en": ["[CRASHING]"], "window_ms": 900, "budget_chars": 12},
        {**records[2], "text": ["Я тут."], "text_en": ["Still here."], "window_ms": 1600, "budget_chars": 22},
    ]
    (tmp_path / "subs.ru.json").write_text(json.dumps(existing, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "subs.ru.usage.json").write_text(json.dumps({
        "input_signature": sig, "extend_s": 0.6, "duration_model": {"intercept": 0.0, "slope": 1.0 / 14.0},
    }), encoding="utf-8")
    updated = [records[0], {**records[1], "non_speech": True}, records[2]]
    fail = lambda: pytest.fail("no LLM request expected")  # noqa: E731
    assert try_incremental_update(tmp_path, updated, speakers, fail,
                                  signature=translation_input_signature(updated, speakers)) == "metadata_only"
    out = json.loads((tmp_path / "subs.ru.json").read_text(encoding="utf-8"))
    assert out[1]["text"] == [""]
    assert out[0]["window_ms"] == 2600  # 2000 ms + 600 ms extend, no longer blocked by line 2
    assert out[0]["budget_chars"] == 36
