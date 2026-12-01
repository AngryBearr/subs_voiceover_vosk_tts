"""Tests for ASR hallucination/music filtering, speech-onset snapping, CJK joining, and gender guards."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stt.assemble import Cue, CueOptions, join_words, smooth_speakers
from stt.diarize import Diarization, Turn
from stt.line_gender import override as line_gender_override
from stt.season_voices import GENDER_PENALTY, _gender_bias, _merge_bias
from stt.speech_filter import _overlap_duration, filter_segments, is_stock_hallucination, snap_words_to_speech
from stt.subtitles import GENERIC_LABELS
from stt.types import Segment, Word


def _seg(start: float, end: float, text: str, scores: list[float] | None = None) -> Segment:
    parts = text.split() or [text]
    step = (end - start) / max(len(parts), 1)
    words = [
        Word(
            start=round(start + i * step, 3),
            end=round(start + (i + 1) * step, 3),
            text=p,
            score=scores[i] if scores and i < len(scores) else 0.9,
        )
        for i, p in enumerate(parts)
    ]
    return Segment(start=start, end=end, text=text, words=words)


def test_filter_segments_drops_opening_ending_and_silence_hallucinations() -> None:
    diar = Diarization(
        turns=[
            # Opening song (vocals 2..70 s, almost no ASR words)
            Turn(3.0, 12.0, "S11"),
            Turn(25.0, 35.0, "S11"),
            # Real dialogue 130..150 s
            Turn(130.0, 145.0, "S01"),
            # Ending song 1280..1330 s
            Turn(1285.0, 1305.0, "S11"),
            # Post-credits real scene 1360..1368 s
            Turn(1361.0, 1367.5, "S03"),
        ]
    )
    segs = [
        _seg(2.2, 7.7, "ご視聴ありがとうございました。", [0.75]),
        _seg(27.2, 28.1, "by H.", [0.55, 0.58]),
        _seg(130.1, 144.8, "one two three four five six seven eight nine ten eleven twelve", [0.95] * 12),
        _seg(250.1, 250.7, "それではまた。", [0.43]),
        _seg(759.8, 760.8, "フフフ", [0.44]),
        _seg(1295.1, 1295.5, "ていた", [0.20]),
        _seg(1361.3, 1367.8, "one two three four five six seven eight nine ten", [0.94] * 10),
    ]
    kept, dropped = filter_segments(segs, diar, duration_s=1377.4)
    kept_texts = [s.text for s in kept]
    assert len(kept) == 2
    assert kept_texts[0].startswith("one two three") and kept_texts[1].startswith("one two three")
    reasons = {d["text"]: d["reason"] for d in dropped}
    assert reasons["ご視聴ありがとうございました。"] == "stock_hallucination"
    assert reasons["by H."] == "stock_hallucination"
    assert reasons["それではまた。"] == "stock_hallucination"
    assert reasons["フフフ"] == "no_diar_low_conf"
    assert reasons["ていた"] == "music_singing"


def test_filter_segments_keeps_live_goodbye_inside_dense_dialogue() -> None:
    diar = Diarization(turns=[Turn(100.0, 120.0, "S01")])
    segs = [
        _seg(100.2, 108.0, "a b c d e f g h i j k l m n o p", [0.95] * 16),
        _seg(108.5, 111.0, "Thanks for watching everyone here today", [0.95] * 6),
        _seg(111.5, 119.5, "q r s t u v w x y z one two three four", [0.95] * 14),
    ]
    kept, dropped = filter_segments(segs, diar, duration_s=600.0)
    assert len(kept) == 3 and not dropped
    assert is_stock_hallucination("Thanks for watching!")


def test_snap_words_to_speech_fixes_stretched_words_tails_and_premature_starts() -> None:
    diar = Diarization(
        turns=[
            Turn(10.0, 11.2, "A"),
            Turn(13.5, 15.0, "B"),
            Turn(20.5, 22.0, "A"),
        ]
    )
    words = [
        Word(10.0, 10.6, "hello"),
        Word(10.6, 11.1, "world"),
        # Stretched backward across 2.3 s silence gap (Whisper cross-attention bug)
        Word(11.1, 13.8, "what"),
        Word(13.8, 14.9, "now"),
        # Stretched empty tail past diarization end (15.0 -> 17.5)
        Word(14.9, 17.5, "ok"),
        # Premature leading words sitting wholly before diarization onset 20.5
        Word(19.9, 20.3, "hey"),
        Word(20.3, 20.9, "there"),
        Word(20.9, 21.8, "friend"),
    ]
    # Audio is silent during 19.9..20.5 and active during turns
    sr = 16000
    audio = np.zeros(int(23 * sr), dtype=np.float32)
    for t in diar.turns:
        audio[int(t.start * sr) : int(t.end * sr)] = 0.2
    snapped, stats = snap_words_to_speech(words, diar, audio, sample_rate=sr)
    assert stats["words_snapped"] > 0 and stats["tails_trimmed"] > 0
    # Stretched "what" moved forward to real speech onset 13.5
    assert snapped[2].start >= 13.45
    # Empty tail trimmed close to 15.0
    assert snapped[4].end <= 15.2
    # Premature "hey" shifted forward to real turn onset 20.5
    assert snapped[5].start >= 20.45
    # Monotonic non-decreasing starts
    assert all(snapped[i].start >= snapped[i - 1].start for i in range(1, len(snapped)))


def test_cjk_join_words_and_sentence_punctuation() -> None:
    jp_words = [
        Word(0.0, 0.2, "デ", speaker="A"),
        Word(0.2, 0.4, "ス", speaker="A"),
        Word(0.4, 0.6, "ノート。", speaker="A"),
        Word(0.6, 0.8, "死", speaker="B"),
        Word(0.8, 1.0, "神！", speaker="B"),
    ]
    assert join_words(jp_words[:3]) == "デスノート。"
    assert Cue(0.0, 0.6, "A", jp_words[:3]).text == "デスノート。"
    # Mixed Latin + CJK keeps spaces between Latin words
    en_words = [Word(0.0, 0.3, "Death"), Word(0.3, 0.6, "Note")]
    assert join_words(en_words) == "Death Note"
    # CJK sentence boundary '。' stops speaker majority from bleeding across sentences
    sm = smooth_speakers(jp_words, CueOptions())
    assert [w.speaker for w in sm] == ["A", "A", "A", "B", "B"]


def test_line_gender_override_suppresses_sandwiched_and_mid_sentence_flips() -> None:
    speakers = [{"id": "S01", "gender": "male"}]
    cues = [
        {"index": 1, "start": 1000, "end": 3000, "speaker": "S01", "gender": "male", "text": ["My first date with Gina."]},
        # Imitated voice / loudspeaker spike sandwiched between two male lines of same speaker
        {"index": 2, "start": 3400, "end": 5000, "speaker": "S01", "gender": "male", "text": ["So like last year we were clowns."]},
        {"index": 3, "start": 5300, "end": 7500, "speaker": "S01", "gender": "male", "text": ["Went to Sleepy Hollow."]},
        # Mid-sentence continuation spike (prev does not end sentence, gap 300 ms)
        {"index": 4, "start": 20000, "end": 21500, "speaker": "S01", "gender": "male", "text": ["Today in Shibuya"]},
        {"index": 5, "start": 21800, "end": 23500, "speaker": "S01", "gender": "male", "text": ["a suspect was arrested."]},
        # Genuine isolated cross-gender intrusion (no close same-speaker neighbours) still overrides
        {"index": 6, "start": 40000, "end": 42000, "speaker": "S01", "gender": "male", "text": ["Help me!"]},
    ]
    p_female = {1: 0.05, 2: 0.95, 3: 0.04, 4: 0.06, 5: 0.94, 6: 0.97}
    changes = line_gender_override(cues, speakers, p_female, threshold=0.9)
    changed_ids = [c["index"] for c in changes]
    assert changed_ids == [6]
    assert cues[1]["gender"] == "male" and cues[4]["gender"] == "male" and cues[5]["gender"] == "female"


def test_line_gender_override_allows_consecutive_block_flip() -> None:
    speakers = [{"id": "S01", "gender": "male"}]
    cues = [
        {"index": 1, "start": 1000, "end": 2500, "speaker": "S01", "gender": "male", "text": ["Hello."]},
        {"index": 2, "start": 3000, "end": 4500, "speaker": "S01", "gender": "male", "text": ["Woman line one."]},
        {"index": 3, "start": 4800, "end": 6200, "speaker": "S01", "gender": "male", "text": ["Woman line two."]},
        {"index": 4, "start": 6600, "end": 8000, "speaker": "S01", "gender": "male", "text": ["Back to man."]},
    ]
    p_female = {1: 0.05, 2: 0.96, 3: 0.97, 4: 0.04}
    changes = line_gender_override(cues, speakers, p_female, threshold=0.9)
    assert [c["index"] for c in changes] == [2, 3]


def test_season_voices_gender_bias_penalizes_opposite_gender_only() -> None:
    class _DummyOld:
        cards = [
            {"diarizer_label": "0", "gender": "male", "gender_conf": 0.98, "words": 50, "role": "newsreader"},
            {"diarizer_label": "1", "gender": "male", "gender_conf": 0.60, "words": 50, "role": "low conf"},
            {"diarizer_label": "2", "gender": "female", "gender_conf": 0.99, "words": 50, "role": "mixed cluster"},
        ]

    own = ["0", "0", "1", "2"]
    states = {"P:Man": np.zeros(4), "P:Woman": np.zeros(4)}
    state_g = {"P:Man": "male", "P:Woman": "female"}
    bias = _gender_bias(_DummyOld(), own, states, state_g, penalty=GENDER_PENALTY)  # type: ignore[arg-type]
    assert "P:Man" not in bias
    assert list(bias["P:Woman"]) == pytest.approx([-GENDER_PENALTY, -GENDER_PENALTY, 0.0, 0.0])
    merged = _merge_bias({"P:Woman": np.array([-0.1, 0.0, 0.0, 0.0], dtype=np.float32)}, bias)
    assert list(merged["P:Woman"]) == pytest.approx([-0.1 - GENDER_PENALTY, -GENDER_PENALTY, 0.0, 0.0])


def test_generic_labels_and_anime_config_defaults() -> None:
    assert "INSTRUCTOR" in GENERIC_LABELS and "DRIVER" in GENERIC_LABELS
    cfg = json.loads(Path("stt_config.json").read_text(encoding="utf-8"))
    anime = cfg["shows"]["anime"]["settings"]
    assert anime["season_voices"]["enabled"] is False
    assert anime["voiceover"]["policy"]["lead_ms"] == 0


def test_filter_segments_keeps_slow_high_confidence_dialogue_and_respects_allow_music() -> None:
    diar = Diarization(turns=[Turn(100.0, 112.0, "S01")])
    slow_dialogue = [
        _seg(101.0, 103.0, "take your time", [0.99, 0.99, 0.99]),
        _seg(108.0, 110.0, "do not rush", [0.99, 0.99, 0.99]),
    ]
    kept, dropped = filter_segments(slow_dialogue, diar, duration_s=600.0)
    assert len(kept) == 2 and not dropped
    # Low-confidence music fragment is dropped when allow_music=True, kept when allow_music=False (forced aligned)
    singing = [_seg(105.0, 106.0, "la la", [0.25, 0.25])]
    assert len(filter_segments(singing, diar, duration_s=600.0, allow_music=True)[0]) == 0
    assert len(filter_segments(singing, diar, duration_s=600.0, allow_music=False)[0]) == 1


def test_snap_words_to_speech_never_mutates_ocr_word_times() -> None:
    diar = Diarization(turns=[Turn(1.9, 3.0, "A")])
    words = [
        Word(1.2, 2.1, "hello"),
        Word(1.6, 1.8, "SIGN", source="ocr", caption=True),
        Word(2.1, 2.8, "world"),
    ]
    snapped, _ = snap_words_to_speech(words, diar)
    ocr = next(w for w in snapped if w.source == "ocr")
    assert (ocr.start, ocr.end) == (1.6, 1.8)
    # Pass 3: non-OCR word right before an OCR word overlapping the next turn must not move the OCR anchor
    diar2 = Diarization(turns=[Turn(1.0, 2.0, "A")])
    words2 = [
        Word(0.5, 0.7, "hey"),
        Word(0.8, 1.3, "CARD", source="ocr", caption=True),
    ]
    snapped2, _ = snap_words_to_speech(words2, diar2)
    ocr2 = next(w for w in snapped2 if w.source == "ocr")
    assert (ocr2.start, ocr2.end) == (0.8, 1.3)


def test_line_gender_override_handles_cues_without_timestamps() -> None:
    speakers = [{"id": "S01", "gender": "male"}]
    cues = [
        {"index": 1, "speaker": "S01", "gender": "male", "text": ["Hello"]},
        {"index": 2, "speaker": "S01", "gender": "male", "text": ["Voice flip"]},
    ]
    changes = line_gender_override(cues, speakers, {1: 0.05, 2: 0.96}, threshold=0.9)
    assert [c["index"] for c in changes] == [2]
    assert cues[1]["gender"] == "female"


def test_filter_segments_uses_reference_whisper_scores_for_aligned_survivor_runs() -> None:
    diar = Diarization(turns=[Turn(100.0, 112.0, "S01"), Turn(200.0, 212.0, "S02")])
    # Forced-aligned segments carry score=None on every word
    aligned_singing = Segment(105.0, 106.0, "la la", [Word(105.0, 105.5, "la", None), Word(105.5, 106.0, "la", None)])
    aligned_shout = Segment(205.0, 207.0, "Go grab it", [Word(205.0, 205.6, "Go", None), Word(205.6, 206.3, "grab", None), Word(206.3, 207.0, "it", None)])
    aligned_ghost = Segment(300.0, 301.0, "Thank you.", [Word(300.0, 300.5, "Thank", None), Word(300.5, 301.0, "you.", None)])
    ref = [
        _seg(105.0, 106.0, "la la", [0.18, 0.22]),
        _seg(205.0, 207.0, "Go grab it", [0.61, 0.62, 0.60]),
        _seg(300.0, 301.0, "Thank you.", [0.10, 0.14]),
    ]
    kept, dropped = filter_segments(
        [aligned_singing, aligned_shout, aligned_ghost],
        diar,
        duration_s=1200.0,
        allow_music=True,
        reference_segments=ref,
        music_max_score=0.40,
        ghost_score=0.25,
    )
    assert [s.text for s in kept] == ["Go grab it"]
    assert {d["text"]: d["reason"] for d in dropped} == {"la la": "music_singing", "Thank you.": "no_diar_low_conf"}


def _overlap(turns: list[Turn], start: float, end: float) -> float:
    ordered = sorted(turns, key=lambda t: t.start)
    return _overlap_duration(ordered, [t.start for t in ordered], max(t.end - t.start for t in ordered), start, end)


def test_overlap_duration_is_the_union_of_overlapping_turns() -> None:
    turns = [Turn(0.0, 10.0, "S01"), Turn(2.0, 6.0, "S02"), Turn(8.0, 14.0, "S03"), Turn(20.0, 22.0, "S01")]
    assert _overlap(turns, 0.0, 10.0) == pytest.approx(10.0)  # the sum would be 16
    assert _overlap(turns, 1.0, 5.0) == pytest.approx(4.0)  # never more than end - start
    assert _overlap(turns, 0.0, 30.0) == pytest.approx(16.0)  # 0..14 merged, plus the separate 20..22
    assert _overlap(turns, 15.0, 19.0) == 0.0
    assert _overlap([Turn(0.0, 5.0, "S01"), Turn(5.0, 9.0, "S02")], 0.0, 10.0) == pytest.approx(9.0)  # touching
    assert _overlap([Turn(1.0, 2.0, "S01"), Turn(4.0, 5.0, "S02")], 0.0, 10.0) == pytest.approx(2.0)  # disjoint
    assert _overlap(turns, 5.0, 5.0) == 0.0 and _overlap(turns, 8.0, 4.0) == 0.0  # empty or inverted query
    assert _overlap([Turn(5.0, 3.0, "S01"), Turn(1.0, 4.0, "S02")], 0.0, 10.0) == pytest.approx(3.0)  # inverted turn


def test_filter_segments_keeps_short_lines_of_overlapping_dialogue() -> None:
    # three people talk over each other for 30 s: the summed turns (78 s in the window) made the scene look like
    # singing (few words per "second of speech"); the union (26 s) gives the real density
    diar = Diarization(turns=[Turn(0.0, 30.0, "S01"), Turn(0.0, 30.0, "S02"), Turn(0.0, 30.0, "S03")])
    segs = [_seg(2.0 + 5.0 * i, 3.5 + 5.0 * i, "no wait stop it", [0.5] * 4) for i in range(5)]
    kept, dropped = filter_segments(segs, diar, duration_s=600.0)
    assert dropped == [] and len(kept) == 5

    # real singing (one long vocal span, a couple of low-confidence words) is still dropped
    song = Diarization(turns=[Turn(100.0, 130.0, "S11")])
    kept, dropped = filter_segments([_seg(112.0, 113.0, "la la", [0.3, 0.3])], song, duration_s=600.0)
    assert kept == [] and dropped[0]["reason"] == "music_singing" and dropped[0]["local_diar_s"] <= 30.0
