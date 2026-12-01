"""Tests for ASR hallucination/music filtering, speech-onset snapping, CJK joining, and gender guards."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stt.assemble import Cue, CueOptions, join_words, smooth_speakers
from stt.diarize import Diarization, Turn
from stt.line_gender import override as line_gender_override
from stt.season_voices import GENDER_PENALTY, _gender_bias, _merge_bias
from stt.speech_filter import (_overlap_duration, filter_segments, is_stock_hallucination, music_candidate_indices,
                               snap_words_to_speech)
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


def _music_scene() -> tuple[list[Segment], Diarization]:
    """A 60 s song (voice all the time, three short lines) followed by 30 s of dense dialogue."""
    diar = Diarization(turns=[Turn(0.0, 60.0, "SPEAKER_00"), Turn(100.0, 130.0, "SPEAKER_01")])
    song = [
        _seg(20.0, 23.0, "we are running through the endless night", [0.72] * 7),  # confident, 7 words
        _seg(30.0, 30.4, "la la", [0.30, 0.30]),
        _seg(40.0, 42.0, "you have to dig deep", [0.50] * 5),
    ]
    talk = [_seg(100.0 + 3 * i, 102.8 + 3 * i, "this is a perfectly normal line of dialogue") for i in range(10)]
    return song + talk, diar


SINGING = {"speech": 0.10, "music": 0.56, "singing": 0.10, "radio_tv": 0.0, "scream": 0.0, "crowd": 0.0}
SPEECH_OVER_MUSIC = {"speech": 0.58, "music": 0.61, "singing": 0.00, "radio_tv": 0.0, "scream": 0.0, "crowd": 0.0}


def test_music_candidate_indices_finds_sparse_lines_in_long_vocal_spans() -> None:
    segments, diar = _music_scene()
    assert music_candidate_indices(segments, diar) == [0, 1, 2]  # the song, never the dense dialogue
    assert music_candidate_indices([], diar) == []
    assert music_candidate_indices(segments, Diarization(turns=[])) == []
    # a short vocal span is no music candidate, however few words it has
    short = Diarization(turns=[Turn(19.0, 24.0, "SPEAKER_00")])
    assert music_candidate_indices(segments[:1], short) == []


def test_filter_segments_singing_only_drops_confident_lyrics() -> None:
    segments, diar = _music_scene()
    # without the tagger the 7-word line with score 0.72 survives (too many words, too confident)
    kept, dropped = filter_segments(segments, diar, 140.0)
    assert segments[0] in kept and {d["reason"] for d in dropped} == {"music_singing"}

    kept, dropped = filter_segments(segments, diar, 140.0, audio_tags={0: SINGING, 1: SINGING, 2: SINGING})
    assert [s.text for s in kept] == [s.text for s in segments[3:]]
    assert [d["reason"] for d in dropped] == ["singing_only"] * 3
    assert dropped[0]["ast_speech"] == 0.1 and dropped[0]["ast_music"] == 0.56 and dropped[0]["ast_singing"] == 0.1
    # forced-aligned runs without Whisper scores (allow_music=False) ignore the tags too
    kept, dropped = filter_segments(segments, diar, 140.0, allow_music=False, audio_tags={0: SINGING})
    assert segments[0] in kept and not dropped


def test_filter_segments_protects_speech_over_music() -> None:
    segments, diar = _music_scene()
    # "you have to dig deep" at score 0.50 is dropped as music by the heuristic alone ...
    _, dropped = filter_segments(segments, diar, 140.0)
    assert "you have to dig deep" in [d["text"] for d in dropped]
    # ... and kept when the tagger hears speech over the soundtrack (host over the theme, challenge music)
    kept, dropped = filter_segments(segments, diar, 140.0, audio_tags={1: SPEECH_OVER_MUSIC, 2: SPEECH_OVER_MUSIC})
    assert segments[1] in kept and segments[2] in kept and not dropped


def test_filter_segments_unsure_tagger_needs_the_heuristic_too() -> None:
    segments, diar = _music_scene()
    unsure = {"speech": 0.22, "music": 0.60, "singing": 0.20}
    kept, dropped = filter_segments(segments, diar, 140.0, audio_tags={0: unsure, 2: unsure})
    assert segments[0] in kept  # confident 7 words: the heuristic does not fire, so nothing drops it
    assert {d["text"]: d["reason"] for d in dropped}["you have to dig deep"] == "music_singing"


@pytest.mark.parametrize("klass", ["radio_tv", "scream", "crowd"])
def test_filter_segments_never_drops_on_other_tagger_classes(klass: str) -> None:
    segments, diar = _music_scene()
    tags = {"speech": 0.30, "music": 0.10, "singing": 0.0, "radio_tv": 0.0, "scream": 0.0, "crowd": 0.0, klass: 0.95}
    kept, dropped = filter_segments(segments, diar, 140.0, audio_tags={i: tags for i in range(len(segments))})
    assert kept == segments and not dropped
    # no speech heard and no music either: the class alone still drops nothing the heuristic would keep
    quiet = {**tags, "speech": 0.05}
    kept, _ = filter_segments(segments, diar, 140.0, audio_tags={0: quiet})
    assert segments[0] in kept


def test_filter_segments_scream_over_loud_music_not_dropped_as_singing_only() -> None:
    segments, diar = _music_scene()
    scream_music = {"speech": 0.10, "music": 0.80, "singing": 0.0, "scream": 0.95}
    kept, dropped = filter_segments(segments, diar, 140.0, audio_tags={0: scream_music})
    assert segments[0] in kept and all(d["reason"] != "singing_only" for d in dropped)
    # None values in JSON tags never crash with TypeError
    nulls = {"speech": None, "music": None, "singing": None, "scream": None}
    kept, _ = filter_segments(segments, diar, 140.0, audio_tags={0: nulls})  # type: ignore[dict-item]
    assert segments[0] in kept


def test_filter_segments_without_tags_keeps_the_old_behaviour() -> None:
    segments, diar = _music_scene()
    plain = filter_segments(segments, diar, 140.0)
    assert filter_segments(segments, diar, 140.0, audio_tags=None) == plain
    assert filter_segments(segments, diar, 140.0, audio_tags={}) == plain
    assert all("ast_speech" not in d for d in plain[1])


@pytest.mark.parametrize("acoustic, present, absent", [
    (None, [], ["--no-acoustic", "--audio-tagger", "--tagger-model"]),
    ({"enabled": False}, ["--no-acoustic"], ["--audio-tagger"]),
    ({"enabled": False, "audio_tagger": True}, ["--no-acoustic"], ["--audio-tagger"]),
    ({"enabled": True, "audio_tagger": True, "tagger_model": "some/model"},
     ["--audio-tagger", "--tagger-model", "some/model"], ["--no-acoustic"]),
    ({"audio_tagger": True}, ["--audio-tagger"], ["--tagger-model", "--no-acoustic"]),
])
def test_run_passes_the_acoustic_flags(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                       acoustic: dict[str, Any] | None, present: list[str],
                                       absent: list[str]) -> None:
    from stt import run, transcribe

    args = argparse.Namespace(season_glossary=None, force=None, until="mix", engine="f5", start=None, duration=None,
                              planned_engines=["f5"], mode="fast")
    config: dict[str, Any] = {"mix": {}, "voiceover": {"engines": {"f5": {}}}, "gpu": {"parallel": "off"},
                              "ocr": {"enabled": False}, "modes": {"fast": {"asr": "w", "fuse": []}}, "diarizer": "x",
                              "fill": {"enabled": False}}
    if acoustic is not None:
        config["acoustic"] = acoustic
    episode = run.Episode(tmp_path / "S" / "ep01.mkv", tmp_path / "out", args, config, lock=threading.Lock())
    monkeypatch.setattr(episode, "subtitle_source", lambda: None)
    seen: list[list[str]] = []
    monkeypatch.setattr(transcribe, "main", lambda argv: seen.append(argv))
    episode.transcribe()
    joined = " ".join(seen[0])
    assert " ".join(present) in joined
    assert not any(flag in seen[0] for flag in absent)


def test_write_acoustic_real_integration_and_stale_cleanup(tmp_path: Path) -> None:
    from stt import acoustic, run, transcribe
    from stt.audio import SAMPLE_RATE, save_wav

    t = np.arange(3 * SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    tone = (0.2 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    records = [{"index": 1, "start": 10_500, "end": 12_500, "text": ["Hello there."]}]

    assert transcribe.write_acoustic(tmp_path, records, 10.0) is False  # no audio.wav
    save_wav(tmp_path / "audio.wav", tone)
    assert transcribe.write_acoustic(tmp_path, [], 10.0) is False  # no cues
    assert not (tmp_path / "acoustic.json").exists()
    assert transcribe.write_acoustic(tmp_path, records, 10.0, tagger_by_index={1: SPEECH_OVER_MUSIC}) is True
    saved = acoustic.load_acoustic(tmp_path / "acoustic.json", cues=records)
    assert saved is not None and "1" in saved["cues"]
    assert saved["cues"]["1"]["tags"]["speech_over_music"]["active"] is True
    assert saved["cues"]["1"]["duration_s"] == pytest.approx(2.0, abs=0.05)

    # refresh_acoustic reads offset from source.json even when start=None
    (tmp_path / "subs.en.json").write_text(json.dumps(records), encoding="utf-8")
    (tmp_path / "source.json").write_text(json.dumps({"start": 10.0}), encoding="utf-8")
    run.refresh_acoustic(tmp_path, {"acoustic": {"enabled": True}})
    refreshed = acoustic.load_acoustic(tmp_path / "acoustic.json", cues=records)
    assert refreshed is not None and refreshed["cues"]["1"]["duration_s"] == pytest.approx(2.0, abs=0.05)

    # Disabling acoustic or unreadable audio removes any stale acoustic.json
    run.refresh_acoustic(tmp_path, {"acoustic": {"enabled": False}})
    assert not (tmp_path / "acoustic.json").exists()

    (tmp_path / "acoustic.json").write_text("{}", encoding="utf-8")
    (tmp_path / "audio.wav").write_bytes(b"not audio")
    assert transcribe.write_acoustic(tmp_path, records, 0.0) is False
    assert not (tmp_path / "acoustic.json").exists()


def test_tag_music_candidates_cache_checks_model_spans_and_availability(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from stt import transcribe

    segments, diar = _music_scene()
    runs: list[tuple[str, str]] = []

    def fake_stage(name: str, env: str, argv: list[str], out_path: Path, logs: Path, force: bool) -> dict[str, Any]:
        model = argv[argv.index("--model") + 1]
        spans_path = Path(argv[argv.index("--spans") + 1])
        import hashlib

        sha = hashlib.sha1(spans_path.read_bytes()).hexdigest()[:12]
        runs.append((model, sha))
        payload = {"model": model, "spans_sha1": sha, "available": model != "offline/model",
                   "scores": {"0": SINGING} if model != "offline/model" else {}}
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    monkeypatch.setattr(transcribe, "run_stage", fake_stage)
    args = argparse.Namespace(tagger_model="m1", device="cpu")
    logs = tmp_path / "logs"

    # First run populates cache; second run with identical model & spans hits cache
    assert transcribe.tag_music_candidates(args, tmp_path, logs, "a.wav", segments, diar, False) == {0: SINGING}
    assert transcribe.tag_music_candidates(args, tmp_path, logs, "a.wav", segments, diar, False) == {0: SINGING}
    assert len(runs) == 1

    # Model change invalidates cache
    args.tagger_model = "m2"
    assert transcribe.tag_music_candidates(args, tmp_path, logs, "a.wav", segments, diar, False) == {0: SINGING}
    assert len(runs) == 2

    # available=False is never permanently cached
    args.tagger_model = "offline/model"
    assert transcribe.tag_music_candidates(args, tmp_path, logs, "a.wav", segments, diar, False) is None
    assert transcribe.tag_music_candidates(args, tmp_path, logs, "a.wav", segments, diar, False) is None
    assert len(runs) == 4  # retried both times


def test_config_audio_tagger_off_in_base_and_on_in_anime() -> None:
    from stt.config import apply_show

    repo = Path(__file__).resolve().parents[1]
    cfg = json.loads((repo / "stt_config.json").read_text(encoding="utf-8"))
    assert cfg["acoustic"]["enabled"] is True
    assert cfg["acoustic"]["audio_tagger"] is False
    assert apply_show(cfg, "anime")["acoustic"]["audio_tagger"] is True


def test_worker_context_clip_widens_short_spans_and_crops_long_ones() -> None:
    from stt.worker import context_clip

    assert context_clip(30.0, 30.4, 100.0) == pytest.approx((27.2, 33.2))  # 6 s around a lyric fragment
    assert context_clip(1.0, 1.4, 100.0) == pytest.approx((0.0, 6.0))  # shifted inward at the start of the audio
    assert context_clip(98.0, 99.0, 100.0) == pytest.approx((94.0, 100.0))  # shifted inward at the end
    assert context_clip(120.0, 125.0, 100.0) == pytest.approx((94.0, 100.0))  # past end stays valid (start <= end)
    assert context_clip(1.0, 2.0, 4.0) == pytest.approx((0.0, 4.0))  # clip shorter than min_s: whole audio
    assert context_clip(10.0, 18.0, 100.0) == pytest.approx((10.0, 18.0))  # 6..10 s: as it is
    assert context_clip(10.0, 30.0, 100.0) == pytest.approx((15.0, 25.0))  # centre 10 s


@pytest.mark.parametrize("available", [True, False])
def test_worker_acoustic_tag_writes_scores_or_marks_the_model_unavailable(monkeypatch: pytest.MonkeyPatch,
                                                                          tmp_path: Path, available: bool) -> None:
    from stt import worker
    from stt.audio import SAMPLE_RATE, save_wav

    lengths: list[float] = []

    class FakeTagger:
        def __init__(self, model_id: str = "m", device: str = "cuda", *, strict: bool = False) -> None:
            assert strict is False

        def predict_batch(self, clips: Any, sample_rate: int = 16_000, batch_size: int = 16) -> Any:
            lengths.extend(len(c) / sample_rate for c in clips)
            return [dict(SINGING) for _ in clips] if available else None

    from stt import acoustic

    monkeypatch.setattr(acoustic, "AudioTagger", FakeTagger)
    save_wav(tmp_path / "audio.wav", np.zeros(20 * SAMPLE_RATE, dtype=np.float32))
    spans = [{"id": 4, "start": 10.0, "end": 10.4}, {"id": 9, "start": 2.0, "end": 19.0}]
    (tmp_path / "spans.json").write_text(json.dumps(spans), encoding="utf-8")

    worker.main(["acoustic-tag", "--audio", str(tmp_path / "audio.wav"), "--spans", str(tmp_path / "spans.json"),
                 "--out", str(tmp_path / "tag.json"), "--model", "some/model", "--device", "cpu"])
    data = json.loads((tmp_path / "tag.json").read_text(encoding="utf-8"))
    assert lengths == pytest.approx([6.0, 10.0], abs=0.01)
    assert data["model"] == "some/model" and data["available"] is available
    assert data["scores"] == ({"4": SINGING, "9": SINGING} if available else {})
