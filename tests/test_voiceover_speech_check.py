"""Speech check: text normalisation, error rate, word differences and flags."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voiceover.speech_check import char_error_rate, check_clip, plain_words, word_diffs


def test_plain_words_drop_stress_punctuation_and_yo() -> None:
    assert plain_words("Ещё р+аз, на вост+оке США!") == ["еще", "раз", "на", "востоке", "сша"]
    assert plain_words("Вэл и Дж+ереми") == plain_words("велл и джерреми")


def test_char_error_rate_and_word_diffs() -> None:
    assert char_error_rate("abc", "abc") == 0.0
    assert abs(char_error_rate("abcd", "abxd") - 0.25) < 1e-9
    assert word_diffs(["на", "востоке", "сша"], ["на", "востоке", "ш"]) == [{"said": "сша", "heard": "ш"}]


def test_check_clip_flags_mispronounced_and_drawn_out() -> None:
    clip = {"unit_id": "u1", "start_ms": 0, "tempo": 1.0, "tts_text": "Мы на вост+оке СШ+А.", "path": "x.wav"}
    words = [("мы", 0.0, 0.1), ("на", 0.2, 0.3), ("востоке", 0.4, 1.1), ("ш", 1.3, 1.4)]
    result = check_clip(clip, "мы на востоке ш", words, 1.6)
    assert "pronunciation" in result["flags"] and result["diffs"] == [{"said": "сша", "heard": "ш"}]
    slow = check_clip({**clip, "tts_text": "Мы н+а-а-а вост+оке."}, "мы на востоке",
                      [("мы", 0.0, 0.1), ("на", 0.2, 1.5), ("востоке", 1.6, 2.3)], 2.4)
    assert "drawn_out" in slow["flags"] and slow["stretched_word"] == "на"


def test_spelled_abbreviation_matches_asr_spelling() -> None:
    clip = {"unit_id": "u2", "start_ms": 0, "tempo": 1.0, "tts_text": "Ведомства Сэ-Ш+э-А.", "path": "x.wav"}
    result = check_clip(clip, "ведомства сша", [("ведомства", 0.0, 0.6), ("сша", 0.7, 1.0)], 1.1)
    assert result["diffs"] == [] and "pronunciation" not in result["flags"]


def test_leading_extra_finds_a_leaked_reference_end() -> None:
    from voiceover.speech_check import leading_extra

    words = [("ай", 0.0, 0.2), ("долт", 0.2, 0.5), ("фор", 0.5, 0.7), ("хим", 0.7, 0.9),
             ("нам", 1.0, 1.2), ("нужно", 1.2, 1.5), ("четыре", 1.5, 1.9), ("голоса", 1.9, 2.3)]
    assert leading_extra("Нам н+ужно чет+ыре г+олоса.", words) == 1.0
    assert leading_extra("Нам н+ужно чет+ыре г+олоса.", words[4:]) is None
    assert leading_extra("Привет.", []) is None


def _words(text: str) -> list[tuple[str, float, float]]:
    return [(w, 0.3 * i, 0.3 * i + 0.25) for i, w in enumerate(text.split())]


def test_truncated_end_rules() -> None:
    from voiceover.speech_check import truncated_end

    assert truncated_end(["ого", "прямо", "под", "носом", "так", "лучше"], ["аго", "прямо", "под", "носом"]) == \
        {"said": "так лучше", "heard": ""}
    assert truncated_end(["так", "лучше"], ["так", "луч"]) == {"said": "лучше", "heard": "луч"}
    assert truncated_end(["это", "он", "да"], ["это", "он"]) == {"said": "да", "heard": ""}  # short words count here
    assert truncated_end(["мы", "и"], ["мы"]) is None  # one letter: not enough
    assert truncated_end(["отскочило"], ["отскочила"]) is None  # heard differently, not shorter
    assert truncated_end(["кое", "как"], ["коекак"]) is None  # merged by the ASR
    assert truncated_end(["он", "ушел", "домой"], ["он", "ушел", "домой", "ну"]) is None  # heard after the end
    assert truncated_end(["домой", "сейчас"], ["домой", "кот"]) is None  # another word, not the beginning
    assert truncated_end(["домой"], ["домой"]) is None and truncated_end([], ["а"]) is None


def test_check_clip_flags_a_swallowed_end_that_the_word_check_misses() -> None:
    from voiceover.speech_check import RETRY_FLAGS, clip_score

    text = "Я н+е зн+аю, чт+о н+ам с +этим д+елать, д+а."
    heard = "я не знаю что нам с этим делать"
    result = check_clip({"tts_text": text}, heard, _words(heard), 2.5)
    assert result["cer"] <= 0.15 and "pronunciation" not in result["flags"]  # "да" is under 3 letters, low CER
    assert "truncated_end" in result["flags"] and "truncated_end" in RETRY_FLAGS
    whole = check_clip({"tts_text": text}, heard + " да", _words(heard + " да"), 2.5)
    assert "truncated_end" not in whole["flags"] and clip_score(result) > clip_score(whole) + 0.3


def test_step_2b_case_so_better_is_flagged_twice() -> None:
    """ESpeech said "Ого! Прямо под носом." without "Так лучше?" (GigaAM on the post-processed bench take)."""
    heard = "аго прямо под носом"
    result = check_clip({"tts_text": "Ог+о! Пр+ямо под н+осом. Т+ак л+учше?"}, heard, _words(heard), 1.41)
    assert result["flags"][:2] == ["pronunciation", "truncated_end"]
    assert {"said": "так лучше", "heard": ""} in result["diffs"]


def test_check_run_summary_counts_truncated_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from voiceover import speech_check

    heard = "я не знаю что нам с этим делать"
    sf.write(str(tmp_path / "a.wav"), np.zeros(3 * 16_000, dtype=np.float32), 16_000)
    clip = {"unit_id": "u1", "start_ms": 0, "tempo": 1.0, "tts_text": "Я н+е зн+аю, чт+о н+ам с +этим д+елать, д+а.",
            "path": "a.wav", "voice": None}
    monkeypatch.setattr(speech_check, "final_clips", lambda run_dir: [clip])
    monkeypatch.setattr(speech_check, "Recognizer", lambda device: lambda audio, rate: (heard, _words(heard)))
    result = speech_check.check_run(tmp_path, tmp_path, "cpu")
    assert result["schema"] == "voiceover-speech-check-v1" and result["clips"][0]["flags"] == ["truncated_end"]
    assert result["summary"]["flags"] == {"pronunciation": 0, "drawn_out": 0, "truncated_end": 1, "slow": 0, "fast": 0}
    assert "truncated_end" in speech_check.render_markdown(result)


def test_truncated_end_short_interjections_and_repeated_words() -> None:
    for text, heard in (("Д+а!", "да"), ("+Ой!", "ой"), ("Н+у?", "ну")):
        assert "truncated_end" not in check_clip({"tts_text": text}, heard, _words(heard), 0.4)["flags"]
    assert "truncated_end" in check_clip({"tts_text": "Д+а!"}, "", [], 0.3)["flags"]
    assert "truncated_end" not in check_clip({"tts_text": "Дав+ай, дав+ай!"}, "давай давай", _words("давай давай"), 0.8)["flags"]
    assert "truncated_end" in check_clip({"tts_text": "Дав+ай, дав+ай!"}, "давай", _words("давай"), 0.6)["flags"]
