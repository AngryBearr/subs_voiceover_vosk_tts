"""stt.own_voice: clean prompt spans (no laughter, no stretched words, one voice) and the Russian sample of a prompt."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from stt import own_voice
from stt.acoustic import cues_fingerprint
from stt.own_voice import capped_end, collect_spans, cut_ranges, embed_spans, select_spans, speech_spans


def _w(text: str, start: float, end: float, speaker: str = "S1") -> dict[str, Any]:
    return {"text": text, "start": start, "end": end, "speaker": speaker}


def test_laughter_is_dropped_and_close_words_merge() -> None:
    words = [_w("Ha", 1.0, 1.4), _w("What", 1.5, 1.8), _w("happened?", 1.9, 2.5), _w("haha", 2.6, 3.4),
             _w("Well,", 5.0, 5.4), _w("ok.", 5.5, 5.8)]
    assert speech_spans(words, "S1", 0.9, 6.0) == [(1.5, 2.5), (5.0, 5.8)]


def test_a_word_stretched_over_laughter_is_capped_by_its_letters() -> None:
    word = _w("happened?", 624.1, 626.9)  # the real case: laughter after the line
    assert capped_end(word) == 624.1 + 0.30 + 0.11 * 8  # letters only: the "?" does not count
    assert capped_end(_w("time.", 452.2, 459.0)) < 453.0
    assert capped_end(_w("no", 1.0, 1.2)) == 1.2  # a normal word is not touched
    assert speech_spans([_w("happened?", 624.1, 626.9)], "S1", 623.0, 627.0) == [(624.1, 624.1 + 0.30 + 0.88)]


def test_other_speakers_short_spans_and_words_outside_the_cue_are_left_out() -> None:
    words = [_w("Hi", 1.0, 1.2), _w("you", 1.0, 1.5, "S2"), _w("a", 4.0, 4.1), _w("outside", 9.0, 9.5)]
    assert speech_spans(words, "S1", 0.5, 5.0) == []  # "Hi" is 0.2 s: under the shortest span
    assert speech_spans(words, "S2", 0.5, 5.0) == [(1.0, 1.5)]


def test_collect_skips_overlap_fill_ocr_cues_and_words_under_another_voice() -> None:
    words = [_w("hello", 1.0, 1.6), _w("there", 1.7, 2.2), _w("again", 3.0, 3.6), _w("yes", 3.1, 3.7, "S2"),
             _w("fine", 5.0, 5.6), _w("more", 7.0, 7.6), _w("text", 9.0, 9.6)]
    cues = [{"speaker": "S1", "start": 900, "end": 2300}, {"speaker": "S1", "start": 2900, "end": 3800},
            {"speaker": "S1", "start": 4900, "end": 5700, "overlap": True},
            {"speaker": "S1", "start": 6900, "end": 7700, "fill": True},
            {"speaker": "S1", "start": 8900, "end": 9700, "ocr": True}]
    assert collect_spans(words, cues, "S1") == [(1.0, 2.2)]


def _vec(*values: float) -> np.ndarray:
    v = np.array(values, dtype=np.float64)
    return v / np.linalg.norm(v)


def test_embedding_pads_short_spans_and_normalises() -> None:
    seen: list[int] = []

    def embed(piece: np.ndarray) -> np.ndarray:
        seen.append(len(piece))
        return np.array([2.0, 0.0])

    spans, vectors = embed_spans(np.ones(16_000 * 5, dtype=np.float32), [(0.0, 0.4), (1.0, 3.0)], embed)
    assert seen == [16_000, 32_000] and np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert spans == [(0.0, 0.4), (1.0, 3.0)]


def test_embedding_cuts_media_time_spans_from_audio_that_starts_at_the_offset() -> None:
    """words.json is on the media timeline, audio.wav starts ``source.json["start"]`` seconds into the media."""
    audio = np.zeros(16_000 * 10, dtype=np.float32)
    audio[16_000:3 * 16_000] = 0.5  # 1-3 s of the audio = 101-103 s of the media
    seen: list[tuple[int, float]] = []

    def embed(piece: np.ndarray) -> np.ndarray:
        assert len(piece) > 0  # the embedder never gets an empty piece
        seen.append((len(piece), float(piece.mean())))
        return np.array([1.0, 0.0])

    given = [(50.0, 52.0), (99.0, 99.9), (101.0, 103.0), (109.0, 111.0), (130.0, 132.0)]
    spans, vectors = embed_spans(audio, given, embed, offset=100.0)
    # before the audio and after its end: left out; a span over the end is clipped (1 s of 2 s is inside)
    assert spans == [(101.0, 103.0), (109.0, 111.0)] and vectors.shape == (2, 2)
    assert seen[0][0] == 32_000 and abs(seen[0][1] - 0.5) < 1e-6 and seen[1] == (16_000, 0.0)
    nothing, empty = embed_spans(audio, [(1.0, 3.0)], embed, offset=100.0)  # relative times are not media times
    assert nothing == [] and empty.shape == (0, 0)


def test_an_outlier_span_is_dropped_and_the_best_are_chosen_up_to_the_limit() -> None:
    spans = [(0.0, 3.0), (10.0, 13.0), (20.0, 23.0), (30.0, 33.0), (40.0, 41.0)]
    vectors = np.stack([_vec(1, 0.1), _vec(1, 0.2), _vec(1, 0.3), _vec(1, 0.0), _vec(0, 1)])  # the last: another voice
    result = select_spans(spans, vectors, min_s=1.5, max_s=7.0)
    assert result.reason is None
    assert (40.0, 41.0) in [s for s, _ in result.dropped]
    assert len(result.kept) == 2 and result.seconds <= 7.0  # 3 + 0.3 + 3 fits, a third span would not
    assert [c for _, c in result.kept] == sorted((c for _, c in result.kept), reverse=True)


def test_a_mixed_cluster_or_too_little_speech_gives_no_prompt() -> None:
    spans = [(0.0, 3.0), (10.0, 12.0), (20.0, 22.0), (30.0, 32.0)]
    four_voices = np.eye(4)  # 3 + 2 + 2 + 2 s: the centroid is near the first voice, the other 6 of 9 s are far from it
    result = select_spans(spans, four_voices, min_s=1.5)
    assert result.reason is not None and "mixed" in result.reason and result.kept == []
    few = select_spans([(0.0, 1.0)], np.stack([_vec(1, 0)]), min_s=1.5)
    assert few.reason is not None and "1.0 s" in few.reason
    assert select_spans([], np.zeros((0, 0))).reason is not None


def test_chosen_spans_are_padded_joined_and_short_ranges_dropped() -> None:
    assert cut_ranges([(30.0, 31.0), (10.0, 10.2), (11.0, 12.0)]) == [(10.95, 12.05), (29.95, 31.05)]
    assert cut_ranges([(11.0, 12.0), (12.3, 13.0)]) == [(10.95, 13.05)]  # 0.2 s apart: one range
    assert own_voice.MIN_RANGE_S == 0.5


def test_two_evenly_mixed_voices_give_no_prompt_and_a_clear_majority_keeps_its_voice() -> None:
    a, b = _vec(1, 0.0), _vec(0.25, 1.0)  # two people: cosine ~0.24, both ~0.8 to the joint centroid
    spans = [(0.0, 2.0), (10.0, 12.0), (20.0, 22.0), (30.0, 32.0)]
    even = select_spans(spans, np.stack([a, b, a, b]), min_s=1.5)
    assert even.reason is not None and "two voices" in even.reason
    spans6 = spans + [(40.0, 42.0), (50.0, 52.0)]
    major = select_spans(spans6, np.stack([a, a, a, a, b, b]), min_s=1.5, max_s=20.0)
    assert major.reason is None
    assert {s for s, _ in major.kept} == set(spans) and {s for s, _ in major.dropped} == {(40.0, 42.0), (50.0, 52.0)}


def test_one_voice_with_some_spread_is_not_split() -> None:
    spans = [(0.0, 2.0), (10.0, 12.0), (20.0, 22.0), (30.0, 32.0)]
    vectors = np.stack([_vec(1, 0.0), _vec(1, 0.3), _vec(1, 0.6), _vec(1, 0.2)])  # one person, calm and shouting
    result = select_spans(spans, vectors, min_s=1.5)
    assert result.reason is None and len(result.kept) == 4


# --- the Russian sample (X-Voice) of a prompt ---

class _Embedder:
    def batch(self, windows: np.ndarray) -> np.ndarray:
        return np.ones((len(windows), 4), dtype=np.float32)


def _episode(tmp_path: Path, offset: float = 100.0) -> Path:
    import json

    import soundfile as sf

    folder = tmp_path / "ep"
    (folder / "own_voice").mkdir(parents=True)
    (folder / "source.json").write_text(json.dumps({"media": "m.mkv", "start": offset}), encoding="utf-8")
    ms = int(offset * 1000)  # subs.ru.json is on the media timeline, like the prompt's ranges; audio.wav is not
    rows = [{"speaker": "S1", "start": ms + 1000, "end": ms + 4000, "text": ["Это наша первая длинная реплика."]},
            {"speaker": "S1", "start": ms + 20000, "end": ms + 23000, "text": ["А это совсем другая реплика."]},
            {"speaker": "S2", "start": ms + 1000, "end": ms + 4000, "text": ["Чужая реплика."]}]
    (folder / "subs.ru.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    sf.write(str(folder / "own_voice" / "S1.wav"), np.full(16000, 0.1, dtype=np.float32), 16000)
    (folder / "own_voice" / "S1.json").write_text(json.dumps({"ranges": [[offset + 1.0, offset + 4.0]]}), encoding="utf-8")
    return folder


def _fake_scoring(monkeypatch: Any, cers: dict[int, float]) -> None:
    """Takes scored by their seed (the file stem) from ``cers`` instead of a recognizer; a prompt read as 1 s of sound."""
    from stt import ru_samples

    def score(path: Path, text: str, recognizer: Any, embed: Any, reference_print: np.ndarray,
              en_manner: dict[str, float] | None = None, **options: Any) -> dict[str, Any]:
        seed = int(path.stem)
        return {"cer": cers[seed], "speech_s": 5.0, "similarity": 0.5 + seed / 10, "cut_s": 0.0,
                "audio": np.full(24000, 0.1, dtype=np.float32)}

    monkeypatch.setattr(ru_samples, "score_take", score)
    monkeypatch.setattr(ru_samples, "_read_mono", lambda path, rate: np.full(rate, 0.1, dtype=np.float32))


def test_the_sample_is_made_from_the_translation_over_the_prompt_ranges_and_the_best_take_is_kept(
        tmp_path: Path, monkeypatch: Any) -> None:
    import json

    folder = _episode(tmp_path)
    _fake_scoring(monkeypatch, {0: 0.5, 1: 0.01, 2: 0.02})
    seen: list[list[dict[str, Any]]] = []

    def worker(items: list[dict[str, Any]], tmp: Path) -> list[dict[str, Any]]:
        import soundfile as sf

        seen.append(items)
        for item in items:
            sf.write(item["out_wav"], np.zeros(24000, dtype=np.float32), 24000)
        return [{"out_wav": item["out_wav"]} for item in items]

    reasons: dict[str, str] = {}
    prompt = folder / "own_voice" / "S1.wav"
    wav = own_voice.russian_sample(folder, "S1", prompt, takes=3, recognizer=None, embedder=_Embedder(),
                                   run_worker=worker, reasons=reasons)
    assert wav == folder / "own_voice" / "S1.ru.wav" and wav.is_file() and not reasons
    text = (folder / "own_voice" / "S1.ru.txt").read_text(encoding="utf-8").strip()
    assert text == "Это наша первая длинная реплика."  # the S1 row over 101-104 s of the media (offset 100)
    assert [i["seed"] for i in seen[0]] == [0, 1, 2] and all(i["text"] == text for i in seen[0])
    assert seen[0][0]["ref_wav"] == str(prompt.resolve())
    sample = json.loads((folder / "own_voice" / "S1.json").read_text(encoding="utf-8"))["sample"]
    assert sample["take"] == 2 and sample["cer"] == 0.02 and sample["takes"] == 3 and sample["text"] == text
    assert len(sample["prompt_sha256"]) == 64


def test_a_second_call_reuses_the_sample_until_the_prompt_or_the_text_changes(tmp_path: Path, monkeypatch: Any) -> None:
    import json

    folder = _episode(tmp_path)
    _fake_scoring(monkeypatch, {0: 0.01})
    calls: list[int] = []

    def worker(items: list[dict[str, Any]], tmp: Path) -> list[dict[str, Any]]:
        import soundfile as sf

        calls.append(len(items))
        for item in items:
            sf.write(item["out_wav"], np.zeros(24000, dtype=np.float32), 24000)
        return [{"out_wav": item["out_wav"]} for item in items]

    prompt = folder / "own_voice" / "S1.wav"
    args: dict[str, Any] = {"takes": 1, "recognizer": None, "embedder": _Embedder(), "run_worker": worker}
    first = own_voice.russian_sample(folder, "S1", prompt, **args)
    assert own_voice.russian_sample(folder, "S1", prompt, **args) == first and calls == [1]
    rows = json.loads((folder / "subs.ru.json").read_text(encoding="utf-8"))
    rows[0]["text"] = ["Теперь совсем другой текст реплики."]
    (folder / "subs.ru.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    assert own_voice.russian_sample(folder, "S1", prompt, **args) == first and calls == [1, 1]  # text changed


def test_no_russian_text_or_a_missing_xvoice_means_no_sample_with_a_reason(tmp_path: Path, monkeypatch: Any) -> None:
    folder = _episode(tmp_path)
    _fake_scoring(monkeypatch, {0: 0.01})
    prompt = folder / "own_voice" / "S1.wav"
    reasons: dict[str, str] = {}
    (folder / "subs.ru.json").write_text("[]", encoding="utf-8")

    def never(items: list[dict[str, Any]], tmp: Path) -> list[dict[str, Any]]:
        raise AssertionError("the worker must not run without a text")

    assert own_voice.russian_sample(folder, "S1", prompt, takes=1, recognizer=None, embedder=_Embedder(),
                                    run_worker=never, reasons=reasons) is None
    assert reasons == {"S1": "no Russian text"}

    (folder / "subs.ru.json").write_text(
        '[{"speaker": "S1", "start": 101000, "end": 104000, "text": ["Это наша реплика."]}]', encoding="utf-8")

    def missing(items: list[dict[str, Any]], tmp: Path) -> list[dict[str, Any]]:
        raise SystemExit("xvoice_env or models/X-Voice missing")

    assert own_voice.russian_sample(folder, "S1", prompt, takes=1, recognizer=None, embedder=_Embedder(),
                                    run_worker=missing, reasons=reasons) is None
    assert "X-Voice failed" in reasons["S1"] and not (folder / "own_voice" / "S1.ru.wav").exists()


def test_a_cached_prompt_is_reused_only_for_the_same_person(tmp_path: Path) -> None:
    import json

    folder = _episode(tmp_path)
    cards = [{"id": "S1", "name": None, "person_id": "P003", "identity": "V01"}]
    (folder / "speakers.json").write_text(json.dumps(cards), encoding="utf-8")
    person = own_voice.speaker_person(folder, "S1")
    assert person == {"person_id": "P003", "identity": "V01"}
    wav, meta = folder / "own_voice" / "S1.wav", folder / "own_voice" / "S1.json"
    ranges = [(101.0, 104.0)]
    meta.write_text(json.dumps({"version": own_voice.FILE_VERSION, "ranges": ranges, "person": person}),
                    encoding="utf-8")
    assert own_voice._reusable(meta, wav, ranges, person)
    # after a renumbering S1 is another person: the same local id no longer reuses the prompt
    assert not own_voice._reusable(meta, wav, ranges, {"person_id": "P007", "name": "Bob Brown"})
    assert not own_voice._reusable(meta, wav, ranges, {"name": "Bob Brown"})
    assert own_voice._reusable(meta, wav, ranges, {**person, "name": "Danny Kilby"})  # V01 named: the same id
    meta.write_text(json.dumps({"version": own_voice.FILE_VERSION, "ranges": ranges}), encoding="utf-8")
    assert own_voice._reusable(meta, wav, ranges, {"name": "Bob Brown"})  # an older prompt: its source ranges decide
    assert not own_voice._reusable(meta, wav, [(150.0, 153.0)], person)


def test_the_russian_sample_follows_the_person_not_the_bare_speaker_id(tmp_path: Path, monkeypatch: Any) -> None:
    import json

    folder = _episode(tmp_path)
    rows = json.loads((folder / "subs.ru.json").read_text(encoding="utf-8"))
    for row in rows:  # S1's rows belong to Bob now, Amy's prompt lines are S2's
        row.update(person_id="P001" if row["speaker"] == "S2" else "P002")
    (folder / "subs.ru.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    meta = folder / "own_voice" / "S1.json"
    meta.write_text(json.dumps({"ranges": [[101.0, 104.0]], "person": {"person_id": "P001"}}), encoding="utf-8")
    _fake_scoring(monkeypatch, {0: 0.01})
    seen: list[str] = []

    def worker(items: list[dict[str, Any]], tmp: Path) -> list[dict[str, Any]]:
        import soundfile as sf

        seen.extend(item["text"] for item in items)
        for item in items:
            sf.write(item["out_wav"], np.zeros(24000, dtype=np.float32), 24000)
        return [{"out_wav": item["out_wav"]} for item in items]

    own_voice.russian_sample(folder, "S1", folder / "own_voice" / "S1.wav", takes=1, recognizer=None,
                             embedder=_Embedder(), run_worker=worker)
    assert seen == ["Чужая реплика."]  # P001's row over the prompt, not the current S1's
    assert json.loads(meta.read_text(encoding="utf-8"))["sample"]["person"] == {"person_id": "P001"}


# --- acoustic hygiene: radio / echo / shouting never beat clean speech ---

def test_radio_spans_are_left_out_when_the_speaker_has_enough_clean_speech() -> None:
    spans = [(0.0, 2.0), (10.0, 12.0), (20.0, 22.0), (100.0, 103.0), (110.0, 113.0), (120.0, 123.0)]
    home, tv = [_vec(1, 0.8), _vec(1, 0.9), _vec(1, 1.0)], [_vec(1, 0.0), _vec(1, 0.1), _vec(1, 0.05)]
    vectors = np.stack(home + tv)  # 9 s from the TV pull the joint centroid: its spans are the nearest ones (0.88+)
    radio = [False, False, False, True, True, True]
    plain = select_spans(spans, vectors, min_s=1.5, max_s=7.0)
    assert {s for s, _ in plain.kept} <= set(spans[3:]) and plain.degraded is None  # without the marks: the TV wins
    result = select_spans(spans, vectors, min_s=1.5, max_s=20.0, penalties=[0.0] * 3 + [0.35] * 3, hard_radio=radio)
    assert result.reason is None and result.degraded is None
    assert {s for s, _ in result.kept} == set(spans[:3])
    assert set(spans[3:]) <= {s for s, _ in result.dropped}
    only_marks = select_spans(spans, vectors, min_s=1.5, max_s=20.0, hard_radio=radio)  # no penalties: the same choice
    assert {s for s, _ in only_marks.kept} == set(spans[:3])


def test_a_speaker_heard_only_through_a_radio_gets_a_degraded_prompt() -> None:
    spans = [(0.0, 2.0), (10.0, 12.0), (20.0, 22.0)]
    vectors = np.stack([_vec(1, 0.0), _vec(1, 0.1), _vec(1, 0.2)])
    result = select_spans(spans, vectors, min_s=1.5, penalties=[0.35, 0.35, 0.3], hard_radio=[True, True, True])
    assert result.reason is None and len(result.kept) == 3 and result.degraded == "band_limited_radio"
    # too little clean speech (1 s of 1.5 s): the radio spans stay, the clean span goes first, the prompt is degraded
    mixed = select_spans(spans + [(30.0, 31.0)], np.stack([*vectors, _vec(1, 0.1)]), min_s=1.5,
                         penalties=[0.35, 0.35, 0.3, 0.0], hard_radio=[True, True, True, False])
    assert mixed.kept[0][0] == (30.0, 31.0) and len(mixed.kept) == 4 and mixed.degraded == "band_limited_radio"


def test_clean_spans_are_chosen_before_nearer_but_noisy_ones() -> None:
    spans = [(0.0, 3.0), (100.0, 103.0), (200.0, 203.0)]
    vectors = np.stack([_vec(1, 0.0), _vec(1, 0.05), _vec(1, 0.5)])
    plain = select_spans(spans, vectors, min_s=1.5, max_s=3.0)
    assert [s for s, _ in plain.kept] != [(200.0, 203.0)]  # by the cosine alone the last span is the farthest
    result = select_spans(spans, vectors, min_s=1.5, max_s=3.0, penalties=[0.4, 0.4, 0.0])
    assert [s for s, _ in result.kept] == [(200.0, 203.0)] and result.degraded is None  # echo / shouting: not radio
    try:
        select_spans(spans, vectors, penalties=[0.0])
    except ValueError as error:
        assert "penalties" in str(error)
    else:
        raise AssertionError("a wrong number of penalties was accepted")


def test_span_penalties_read_the_acoustic_profiles_of_the_speakers_cues() -> None:
    cues = [{"index": 1, "speaker": "S1", "start": 1000, "end": 4000},
            {"index": 2, "speaker": "S1", "start": 10000, "end": 13000},
            {"index": 3, "speaker": "S2", "start": 10000, "end": 13000}]
    tag = {"active": True, "score": 0.95, "status": "ok"}
    data = {"cues": {"1": {"tags": {}}, "2": {"tags": {"band_limited_radio": tag}}, "3": {"tags": {}}}}
    marks = own_voice.span_penalties(data, cues, [(1.5, 3.5), (10.5, 12.5)], "S1")
    assert [m["hard_radio"] for m in marks] == [False, True] and marks[0]["total"] == 0.0 < marks[1]["total"]
    assert marks[1]["flags"] == ["band_limited_radio"]
    assert own_voice.span_penalties(None, cues, [(1.5, 3.5)], "S1") == []  # no acoustic.json: the plain selection


def test_a_sample_from_a_weak_take_is_kept_and_marked_degraded(tmp_path: Path, monkeypatch: Any) -> None:
    import json

    from stt import ru_samples

    def worker(items: list[dict[str, Any]], tmp: Path) -> list[dict[str, Any]]:
        import soundfile as sf

        for item in items:
            sf.write(item["out_wav"], np.zeros(24000, dtype=np.float32), 24000)
        return [{"out_wav": item["out_wav"]} for item in items]

    def sample_of(take: dict[str, Any], **extra: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        seen: dict[str, Any] = {}

        def score(path: Path, text: str, recognizer: Any, embed: Any, reference_print: np.ndarray,
                  en_manner: dict[str, float] | None = None, **options: Any) -> dict[str, Any]:
            assert en_manner is not None  # the prompt's manner always reaches the scoring
            seen.update(options)
            return {"similarity": 0.6, "cut_s": 0.0, "audio": np.full(24000, 0.1, dtype=np.float32), **take}

        folder = _episode(tmp_path / str(len(list(tmp_path.iterdir()))))
        monkeypatch.setattr(ru_samples, "score_take", score)
        monkeypatch.setattr(ru_samples, "_read_mono", lambda path, rate: np.full(rate, 0.1, dtype=np.float32))
        assert own_voice.russian_sample(folder, "S1", folder / "own_voice" / "S1.wav", takes=1, recognizer=None,
                                        embedder=_Embedder(), run_worker=worker, **extra) is not None
        return json.loads((folder / "own_voice" / "S1.json").read_text(encoding="utf-8"))["sample"], seen

    clean, options = sample_of({"cer": 0.01, "speech_s": 5.0, "audio_flags": []})
    assert "degraded" not in clean and "degraded_reasons" not in clean and options == {}
    errors, _ = sample_of({"cer": 0.08, "speech_s": 5.0})  # borderline: inside the hard floor, kept as degraded
    assert errors["degraded"] is True and errors["degraded_reasons"] == ["high_cer"]
    short, _ = sample_of({"cer": 0.08, "speech_s": 2.0})
    assert short["degraded"] is True and short["degraded_reasons"] == ["high_cer", "too_short"]
    noisy, options = sample_of({"cer": 0.01, "speech_s": 5.0, "audio_flags": ["tail_noise"]}, source_lang="ja")
    assert noisy["degraded"] is True and noisy["degraded_reasons"] == ["audio:tail_noise"]
    assert options == {"source_lang": "ja"}  # only a non-English source is passed on to the scoring


# --- review fixes: the media timeline, mixed voices with penalties, the prompt cache, the source language ---

def _speech(seconds: float, rate: int) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    envelope = 0.65 + 0.35 * np.abs(np.sin(2 * np.pi * 2 * t))
    return (0.15 * envelope * np.sin(2 * np.pi * 140 * t)).astype(np.float32)


class _SpanEmbedder(_Embedder):
    """Embeds a piece of audio.wav as (1, its mean level): the level tells which stretch of the audio was read."""

    def __init__(self) -> None:
        self.levels: list[float] = []

    def __call__(self, piece: np.ndarray) -> np.ndarray:
        assert len(piece) > 0
        self.levels.append(round(float(np.mean(piece)), 3))
        return np.array([1.0, float(np.mean(piece))])


def _prompt_episode(tmp_path: Path, monkeypatch: Any, words: list[dict[str, Any]], cues: list[dict[str, Any]],
                    loud: list[tuple[float, float]], offset: float = 100.0) -> tuple[Path, list[list[tuple[float, float]]]]:
    """An episode as ``stt.run`` leaves it for a run with ``--start offset``: words and cues on the media timeline,
    ``audio.wav`` from 0 (20 s, level 0.5 inside ``loud`` given in audio seconds). The vocal separation is faked:
    the ranges it was asked to cut are returned."""
    import json
    import types

    import soundfile as sf

    from stt import manual_clip

    folder = tmp_path / "ep"
    folder.mkdir(parents=True)
    (folder / "source.json").write_text(json.dumps({"media": "m.mkv", "start": offset}), encoding="utf-8")
    (folder / "words.json").write_text(json.dumps(words), encoding="utf-8")
    (folder / "subs.en.json").write_text(json.dumps(cues), encoding="utf-8")
    audio = np.zeros(20 * 16_000, dtype=np.float32)
    for a, b in loud:
        audio[int(a * 16_000):int(b * 16_000)] = 0.5
    sf.write(str(folder / "audio.wav"), audio, 16_000, subtype="FLOAT")
    cut: list[list[tuple[float, float]]] = []

    def make(media: Path, ranges: list[tuple[float, float]], out_wav: Path, **options: Any) -> Any:
        cut.append([tuple(r) for r in ranges])
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_wav), _speech(3.0, 24_000), 24_000, subtype="PCM_16")
        return types.SimpleNamespace(warnings=[])

    monkeypatch.setattr(manual_clip, "make_manual_clip", make)
    monkeypatch.setattr(manual_clip, "ClipModels", lambda device: object())
    return folder, cut


def _said(text: str, start: float, speaker: str = "S1", step: float = 0.55) -> list[dict[str, Any]]:
    """Words of a line said from ``start`` (seconds), 0.5 s each, close enough to make one span."""
    return [_w(word, round(start + i * step, 3), round(start + i * step + 0.5, 3), speaker)
            for i, word in enumerate(text.split())]


def test_a_partial_run_reads_the_right_audio_and_keeps_media_times(tmp_path: Path, monkeypatch: Any) -> None:
    """--start 100: words / cues / subs.ru.json are media times (101 s), audio.wav starts at 0 (1 s)."""
    import json

    words = (_said("hello there my friend", 101.0) + _said("it was fine today", 110.0)
             + _said("before the piece began", 50.0) + _said("after the piece ended", 130.0))
    cues = [{"index": i, "speaker": "S1", "start": int(a * 1000), "end": int(b * 1000)}
            for i, (a, b) in enumerate([(100.9, 103.3), (109.9, 112.3), (49.9, 52.3), (129.9, 132.3)])]
    folder, cut = _prompt_episode(tmp_path, monkeypatch, words, cues, loud=[(1.0, 3.15), (10.0, 12.15)])
    embedder = _SpanEmbedder()
    reasons: dict[str, str] = {}
    config = {"min_s": 1.5, "max_s": 10.0}
    prompts = own_voice.build_prompts(folder, ["S1"], config, "cpu", reasons, embedder)
    assert prompts == {"S1": folder / "own_voice" / "S1.wav"} and not reasons
    # the two spans inside the audio were read where the speech is (1-3 s and 10-12 s of audio.wav); the spans at
    # 50 s and 130 s of the media are outside the 20 s of audio and never reach the embedder
    assert embedder.levels == [0.5, 0.5]
    meta = json.loads((folder / "own_voice" / "S1.json").read_text(encoding="utf-8"))
    assert meta["ranges"] == [[100.95, 103.2], [109.95, 112.2]]  # media times: the offset is not added again
    assert cut == [[(100.95, 103.2), (109.95, 112.2)]]  # ... and that is what is cut from the media file
    assert meta["version"] == own_voice.FILE_VERSION == 2 and meta["spans_total"] == 2
    assert meta["text"] == "hello there my friend it was fine today"
    assert meta["degraded"] is None and "band_limited_radio" not in meta["acoustic_flags"]

    rows = [{"speaker": "S1", "start": 100900, "end": 103300, "text": ["Привет, мой дорогой друг."]},
            {"speaker": "S1", "start": 109900, "end": 112300, "text": ["Сегодня всё было хорошо."]},
            {"speaker": "S1", "start": 900, "end": 3300, "text": ["Строка по времени аудио, а не медиа."]},
            {"speaker": "S1", "start": 200900, "end": 203300, "text": ["Строка с двойным сдвигом."]}]
    (folder / "subs.ru.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    _fake_scoring(monkeypatch, {0: 0.01})
    texts: list[str] = []

    def worker(items: list[dict[str, Any]], tmp: Path) -> list[dict[str, Any]]:
        import soundfile as sf

        texts.extend(item["text"] for item in items)
        for item in items:
            sf.write(item["out_wav"], np.zeros(24000, dtype=np.float32), 24000)
        return [{"out_wav": item["out_wav"]} for item in items]

    sample = own_voice.russian_sample(folder, "S1", prompts["S1"], takes=1, recognizer=None, embedder=embedder,
                                      run_worker=worker, reasons=reasons)
    assert sample is not None and not reasons
    assert texts == ["Привет, мой дорогой друг. Сегодня всё было хорошо."]  # found by media time


def test_a_cached_prompt_is_reused_with_its_own_length_and_an_old_version_is_cut_again(
        tmp_path: Path, monkeypatch: Any, caplog: Any) -> None:
    import json
    import logging

    words = _said("hello there my friend", 101.0) + _said("it was fine today", 110.0)
    cues = [{"index": 0, "speaker": "S1", "start": 100900, "end": 103300},
            {"index": 1, "speaker": "S1", "start": 109900, "end": 112300}]
    folder, cut = _prompt_episode(tmp_path, monkeypatch, words, cues, loud=[(1.0, 3.15), (10.0, 12.15)])
    config = {"min_s": 1.5, "max_s": 10.0}
    own_voice.build_prompts(folder, ["S1"], config, "cpu", {}, _SpanEmbedder())
    meta_path = folder / "own_voice" / "S1.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert len(cut) == 1 and 2.9 < meta["seconds"] < 3.2  # the 3 s the separation left of 4.3 s of spans
    with caplog.at_level(logging.INFO, logger="stt.own_voice"):
        own_voice.build_prompts(folder, ["S1"], config, "cpu", {}, _SpanEmbedder())
    assert len(cut) == 1  # reused: nothing cut
    line = next(r.getMessage() for r in caplog.records if "own-voice prompt S1" in r.getMessage())
    assert "(reused)" in line and f"{meta['seconds']:.1f} s" in line  # the cached length, not the spans' 4.3 s
    assert "0 dropped as another voice, 0 left out as radio" in line
    meta_path.write_text(json.dumps({**meta, "version": 1}), encoding="utf-8")  # made before the acoustic checks
    own_voice.build_prompts(folder, ["S1"], config, "cpu", {}, _SpanEmbedder())
    assert len(cut) == 2 and json.loads(meta_path.read_text(encoding="utf-8"))["version"] == own_voice.FILE_VERSION


def test_a_long_span_cut_to_the_limit_keeps_its_acoustic_flags(tmp_path: Path, monkeypatch: Any) -> None:
    import json

    result = select_spans([(101.0, 130.0)], np.stack([_vec(1, 0)]), min_s=1.5, max_s=10.0, penalties=[0.2])
    assert result.kept[0][0] == (101.0, 111.0) and result.chosen == [0]  # the tuple changed, the index did not

    words = _said(" ".join(["hello"] * 30), 101.0, step=0.5)  # one span of 15 s
    cues = [{"index": 0, "speaker": "S1", "start": 100900, "end": 116500}]
    folder, cut = _prompt_episode(tmp_path, monkeypatch, words, cues, loud=[(1.0, 16.0)])
    tag = {"active": True, "score": 0.9, "status": "ok"}
    monkeypatch.setattr(own_voice, "_episode_acoustic", lambda folder, cues: {"cues": {"0": {"tags": {"scream_cry": tag}}}})
    monkeypatch.setattr(own_voice, "_prompt_acoustic", lambda wav: None)  # only the marks of the spans count here
    own_voice.build_prompts(folder, ["S1"], {"min_s": 1.5, "max_s": 10.0}, "cpu", {}, _SpanEmbedder())
    meta = json.loads((folder / "own_voice" / "S1.json").read_text(encoding="utf-8"))
    assert cut == [[(100.95, 111.05)]]  # cut to max_s
    assert meta["acoustic_flags"] == ["scream_cry"]  # the flags of the whole span stay with its cut part


def test_the_prompt_itself_is_never_judged_as_radio_after_the_separation(tmp_path: Path, monkeypatch: Any) -> None:
    """The vocal separator narrows the band: a separated prompt is checked for echo and shouting only."""
    import soundfile as sf

    from stt import acoustic

    def tag(active: bool, score: float) -> acoustic.TagScore:
        return acoustic.TagScore(active=active, score=score, status="ok", details={})

    seen: dict[str, Any] = {}

    def analyze(audio: np.ndarray, rate: int, **options: Any) -> Any:
        seen.update(options)
        return acoustic.AcousticProfile(duration_s=3.0, speech_s=3.0, metrics={}, distorted=True, tags={
            "band_limited_radio": tag(True, 0.99), "reverb_proxy": tag(True, 0.9), "scream_cry": tag(False, 0.1)})

    monkeypatch.setattr(acoustic, "analyze_clip", analyze)
    wav = tmp_path / "S1.wav"
    sf.write(str(wav), _speech(3.0, 24_000), 24_000)
    heard = own_voice._prompt_acoustic(wav)
    assert seen == {"baseline": None, "separated_vocals": True}
    assert heard is not None and heard["flags"] == ["reverb_proxy"] and heard["hard_radio"] is False
    assert heard["radio"] == 0.0 and heard["total"] == heard["reverb"] > 0


def test_a_long_line_of_another_voice_among_short_own_ones_gives_no_prompt_with_penalties() -> None:
    own, other = _vec(1, 0.0), _vec(0.25, 1.0)  # two people (cosine ~0.24)
    for count in (3, 4):  # all in one 60 s scene: 1.6 s lines of the speaker and one 9 s line of somebody else
        spans = [(float(4 * i), 4 * i + 1.6) for i in range(count)] + [(30.0, 39.0)]
        vectors = np.stack([own] * count + [other])
        for penalties in ([0.0] * (count + 1), [0.1] * count + [0.0]):
            result = select_spans(spans, vectors, min_s=1.5, max_s=10.0, penalties=penalties)
            assert result.reason is not None and "mixed voices" in result.reason, (count, penalties)
            assert result.kept == [] and result.chosen == []  # never the 9 s of the other person
        plain = select_spans(spans, vectors, min_s=1.5, max_s=10.0)
        assert plain.reason is not None and plain.kept == []  # as without penalties
    # a clear majority of the speaker: the other voice is dropped, as without penalties
    spans = [(float(4 * i), 4 * i + 2.0) for i in range(6)]
    vectors = np.stack([own] * 4 + [other] * 2)
    major = select_spans(spans, vectors, min_s=1.5, max_s=20.0, penalties=[0.0] * 6)
    assert major.reason is None and {s for s, _ in major.kept} == set(spans[:4])
    assert major.dropped_voice == spans[4:] and major.dropped_radio == []


def test_cosines_are_made_again_from_the_spans_left_when_penalties_are_given() -> None:
    a, c = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    b = np.array([0.48, float(np.sqrt(1 - 0.48 ** 2)), 0.0])  # near enough to pass the centroid test, a second voice
    spans = [(0.0, 2.0), (3.0, 5.0), (6.0, 8.0), (9.0, 11.0), (12.0, 14.0), (15.0, 17.0), (18.0, 19.0)]
    vectors = np.stack([a, a, a, a, b, b, c])  # the 1 s outlier hides the two voices from the first look at all spans
    for penalties in (None, [0.0] * 7):
        result = select_spans(spans, vectors, min_s=1.5, max_s=20.0, penalties=penalties)
        assert result.reason is None and {s for s, _ in result.kept} == set(spans[:4]), penalties
        # against the centroid of the main voice alone (1.0), not the one mixed with the dropped voice (< 0.97)
        assert all(abs(cosine - 1.0) < 1e-6 for _, cosine in result.kept), penalties
        assert set(result.dropped_voice) == set(spans[4:])
    # radio spans left out of a pool that has enough clean speech: the cosines are to the clean spans' centroid
    home, tv = _vec(1, 0.8), _vec(1, 0.0)
    spans = [(0.0, 2.0), (3.0, 5.0), (6.0, 8.0), (9.0, 12.0), (13.0, 16.0)]
    vectors = np.stack([home, home, home, tv, tv])
    weights = np.array([b - a for a, b in spans])
    radio = np.array([False, False, False, True, True])
    result = own_voice._select(spans, vectors, weights, np.ones(5, dtype=bool), np.array([0.0, 0.0, 0.0, 0.35, 0.35]),
                               radio, min_s=1.5, max_s=20.0, min_cosine=own_voice.MIN_COSINE,
                               scene_bucket_s=own_voice.SCENE_BUCKET_S)
    assert result.reason is None and {s for s, _ in result.kept} == set(spans[:3]) and result.degraded is None
    assert all(abs(cosine - 1.0) < 1e-6 for _, cosine in result.kept)
    assert result.dropped_radio == spans[3:] and result.dropped_voice == []  # radio, not another voice


def test_the_source_language_reaches_the_manner_and_a_change_makes_the_sample_again(
        tmp_path: Path, monkeypatch: Any) -> None:
    import json

    from stt import ru_samples

    folder = _episode(tmp_path)
    meta_path = folder / "own_voice" / "S1.json"
    meta_path.write_text(json.dumps({"ranges": [[101.0, 104.0]], "text": "hello there my friend"}), encoding="utf-8")
    calls: list[dict[str, Any]] = []
    texts: list[str] = []

    def manner(audio: np.ndarray, rate: int, text: str = "") -> dict[str, float]:
        texts.append(text)
        return {"syllables_per_sec": float(len(text))}

    def score(path: Path, text: str, recognizer: Any, embed: Any, reference_print: np.ndarray,
              en_manner: dict[str, float] | None = None, **options: Any) -> dict[str, Any]:
        calls.append({"en_manner": en_manner, **options})
        return {"cer": 0.01, "speech_s": 5.0, "similarity": 0.6, "cut_s": 0.0, "manner_similarity": 0.8,
                "audio": np.full(24000, 0.1, dtype=np.float32)}

    def worker(items: list[dict[str, Any]], tmp: Path) -> list[dict[str, Any]]:
        import soundfile as sf

        for item in items:
            sf.write(item["out_wav"], np.zeros(24000, dtype=np.float32), 24000)
        return [{"out_wav": item["out_wav"]} for item in items]

    monkeypatch.setattr(own_voice, "measure_speech_manner", manner)
    monkeypatch.setattr(ru_samples, "score_take", score)
    monkeypatch.setattr(ru_samples, "_read_mono", lambda path, rate: np.full(rate, 0.1, dtype=np.float32))

    def sample(lang: str) -> dict[str, Any]:
        assert own_voice.russian_sample(folder, "S1", folder / "own_voice" / "S1.wav", takes=1, recognizer=None,
                                        embedder=_Embedder(), run_worker=worker, source_lang=lang) is not None
        return json.loads(meta_path.read_text(encoding="utf-8"))["sample"]

    first = sample("EN")  # "EN" is English: the prompt's text gives its tempo, nothing extra goes to the scoring
    assert texts == ["hello there my friend"] and calls == [{"en_manner": {"syllables_per_sec": 21.0}}]
    assert first["source_lang"] == "en" and first["manner_similarity"] == 0.8
    sample("en")
    assert len(calls) == 1  # the same language: reused
    japanese = sample(" JA ")  # another language: made again, no text (hence no tempo) for the prompt's manner
    assert texts[1:] == [""] and calls[1:] == [{"en_manner": {"syllables_per_sec": 0.0}, "source_lang": "ja"}]
    assert japanese["source_lang"] == "ja"
    sample("ja")
    assert len(calls) == 2
    assert sample("en")["source_lang"] == "en" and len(calls) == 3  # and back
    old = json.loads(meta_path.read_text(encoding="utf-8"))  # a sample made before the language was recorded: English
    del old["sample"]["source_lang"]
    meta_path.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    sample("en")
    assert len(calls) == 3


def test_build_prompts_writes_a_merged_report_for_review(tmp_path: Path, monkeypatch: Any) -> None:
    import json

    words = _said("hello there my friend", 101.0) + _said("it was fine today", 110.0)
    cues = [{"index": 0, "speaker": "S1", "start": 100900, "end": 103300},
            {"index": 1, "speaker": "S1", "start": 109900, "end": 112300}]
    folder, _ = _prompt_episode(tmp_path, monkeypatch, words, cues, loud=[(1.0, 3.15), (10.0, 12.15)])
    (folder / "own_voice").mkdir()
    (folder / "own_voice" / "report.json").write_text(json.dumps(
        {"cues_sha1": cues_fingerprint(cues), "speakers": {"S9": {"status": "skipped"}}}), encoding="utf-8")
    own_voice.build_prompts(folder, ["S1"], {"min_s": 1.5, "max_s": 10.0}, "cpu", {}, _SpanEmbedder())
    report = json.loads((folder / "own_voice" / "report.json").read_text(encoding="utf-8"))["speakers"]
    assert set(report) == {"S1", "S9"}  # a run over some speakers keeps the others
    s1 = report["S1"]
    assert s1["status"] == "built" and s1["reason"] is None and s1["dropped_voice_s"] == 0.0
    assert 4.0 < s1["total_speech_s"] < 4.6 and s1["degraded"] is None
    meta = json.loads((folder / "own_voice" / "S1.json").read_text(encoding="utf-8"))
    assert meta["total_speech_s"] == s1["total_speech_s"] and meta["dropped_voice_s"] == 0.0


def _two_lines() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    words = _said("hello there my friend", 101.0) + _said("it was fine today", 110.0)
    cues = [{"index": 0, "speaker": "S1", "start": 100900, "end": 103300},
            {"index": 1, "speaker": "S1", "start": 109900, "end": 112300}]
    return words, cues


def _report(folder: Path) -> dict[str, Any]:
    import json

    return json.loads((folder / "own_voice" / "report.json").read_text(encoding="utf-8"))


def test_the_report_starts_afresh_when_the_cues_changed_and_keeps_the_person(tmp_path: Path, monkeypatch: Any) -> None:
    import json

    words, cues = _two_lines()
    folder, _ = _prompt_episode(tmp_path, monkeypatch, words, cues, loud=[(1.0, 3.15), (10.0, 12.15)])
    (folder / "speakers.json").write_text(json.dumps([{"id": "S1", "person_id": "p7", "name": "Ann Lee"}]),
                                          encoding="utf-8")
    config = {"min_s": 1.5, "max_s": 10.0}
    stale = {"S9": {"status": "skipped", "reason": "mixed voices: two voices"}}
    report_path = folder / "own_voice" / "report.json"
    report_path.parent.mkdir()
    for old in ({"speakers": stale}, {"cues_sha1": "000000000000", "speakers": stale}):  # no or another fingerprint
        report_path.write_text(json.dumps(old), encoding="utf-8")
        own_voice.build_prompts(folder, ["S1"], config, "cpu", {}, _SpanEmbedder())
        report = _report(folder)
        assert report["cues_sha1"] == cues_fingerprint(cues)
        assert set(report["speakers"]) == {"S1"}  # S9 of the other subtitles may be anyone now
        assert report["speakers"]["S1"]["person"] == {"person_id": "p7", "name": "Ann Lee"}
    # a speaker without a prompt has its person too
    own_voice.build_prompts(folder, ["S2"], config, "cpu", {}, _SpanEmbedder())
    report = _report(folder)
    assert set(report["speakers"]) == {"S1", "S2"}  # the same cues: the earlier entry stays
    assert report["speakers"]["S2"]["status"] == "skipped" and report["speakers"]["S2"]["person"] == {}
    # new subtitles (a line moved): the old entries go
    moved = [cues[0], {**cues[1], "end": 112400}]
    (folder / "subs.en.json").write_text(json.dumps(moved), encoding="utf-8")
    own_voice.build_prompts(folder, ["S2"], config, "cpu", {}, _SpanEmbedder())
    report = _report(folder)
    assert set(report["speakers"]) == {"S2"} and report["cues_sha1"] == cues_fingerprint(moved)


def test_write_report_without_a_fingerprint_merges_as_before(tmp_path: Path) -> None:
    own_voice.write_report(tmp_path, {"S1": {"status": "built"}}, "abc")
    own_voice.write_report(tmp_path, {"S2": {"status": "skipped"}})
    import json

    data = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert data == {"cues_sha1": "abc", "speakers": {"S1": {"status": "built"}, "S2": {"status": "skipped"}}}


def test_a_reused_prompt_keeps_the_flags_heard_after_the_separation(tmp_path: Path, monkeypatch: Any) -> None:
    import json
    import os

    words, cues = _two_lines()
    folder, cut = _prompt_episode(tmp_path, monkeypatch, words, cues, loud=[(1.0, 3.15), (10.0, 12.15)])
    heard: list[Path] = []

    def prompt_acoustic(wav: Path) -> dict[str, Any]:
        heard.append(wav)
        return {"flags": ["reverb_proxy"]}

    monkeypatch.setattr(own_voice, "_prompt_acoustic", prompt_acoustic)
    config = {"min_s": 1.5, "max_s": 10.0}
    own_voice.build_prompts(folder, ["S1"], config, "cpu", {}, _SpanEmbedder())
    assert _report(folder)["speakers"]["S1"]["acoustic_flags"] == ["reverb_proxy"]
    report_path = folder / "own_voice" / "report.json"
    os.utime(report_path, (1_000_000, 1_000_000))
    own_voice.build_prompts(folder, ["S1"], config, "cpu", {}, _SpanEmbedder())
    assert len(cut) == 1 and len(heard) == 1  # reused: the prompt was not cut or heard again
    assert _report(folder)["speakers"]["S1"]["acoustic_flags"] == ["reverb_proxy"]  # not lost with the cache hit
    assert report_path.stat().st_mtime == 1_000_000  # nothing new: the file is left alone (review.json stays fresh)
    meta_path = folder / "own_voice" / "S1.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_path.write_text(json.dumps({**meta, "degraded": own_voice.RADIO_DEGRADED}), encoding="utf-8")
    own_voice.build_prompts(folder, ["S1"], config, "cpu", {}, _SpanEmbedder())
    assert len(cut) == 1 and _report(folder)["speakers"]["S1"]["degraded"] == own_voice.RADIO_DEGRADED


# --- parts of a mixed speaker (stt.voice_split): <sid>@<first start ms> ---

def test_a_part_of_a_speaker_gets_its_own_prompt_from_its_cues_only_and_is_reused(
        tmp_path: Path, monkeypatch: Any) -> None:
    import json

    words = (_said("hello there my friend", 101.0) + _said("it was fine today", 110.0)
             + _said("another voice speaks here", 115.0))
    cues = [{"index": 0, "speaker": "S1", "start": 100900, "end": 103300},
            {"index": 1, "speaker": "S1", "start": 109900, "end": 112300},
            {"index": 2, "speaker": "S1", "start": 114900, "end": 117300}]
    folder, cut = _prompt_episode(tmp_path, monkeypatch, words, cues, loud=[(1.0, 3.15), (10.0, 12.15), (15.0, 17.2)])
    config = {"min_s": 1.5, "max_s": 10.0}
    parts = [("S1", [(109.9, 112.3), (100.9, 103.3)]), ("S1", [(114.9, 117.3)])]
    reasons: dict[str, str] = {}
    prompts = own_voice.build_subcluster_prompts(folder, parts, config, "cpu", reasons, _SpanEmbedder())
    assert prompts == {"S1@100900": folder / "own_voice" / "S1@100900.wav",
                       "S1@114900": folder / "own_voice" / "S1@114900.wav"} and not reasons
    first = json.loads((folder / "own_voice" / "S1@100900.json").read_text(encoding="utf-8"))
    assert first["ranges"] == [[100.95, 103.2], [109.95, 112.2]] and first["speaker"] == "S1"
    assert first["subcluster"] == "S1@100900" and first["sub_ranges"] == [[100.9, 103.3], [109.9, 112.3]]
    assert first["text"] == "hello there my friend it was fine today"  # the real speaker's words in its cues only
    second = json.loads((folder / "own_voice" / "S1@114900.json").read_text(encoding="utf-8"))
    assert second["text"] == "another voice speaks here" and len(cut) == 2
    assert not (folder / "own_voice" / "S1.json").exists() and not (folder / "own_voice" / "report.json").exists()
    stamp = (folder / "own_voice" / "S1@100900.json").stat().st_mtime_ns
    again = own_voice.build_subcluster_prompts(folder, parts, config, "cpu", {}, _SpanEmbedder())
    assert again == prompts and len(cut) == 2  # a rerun reuses both: nothing cut, nothing written
    assert (folder / "own_voice" / "S1@100900.json").stat().st_mtime_ns == stamp
    too_short: dict[str, str] = {}
    assert own_voice.build_subcluster_prompts(folder, [("S1", [(1.0, 1.2)])], config, "cpu", too_short,
                                              _SpanEmbedder()) == {}
    assert too_short == {"S1@1000": "no clean speech in the plain cues"}


def test_the_parts_samples_are_named_by_their_part_but_made_from_the_real_speaker(
        tmp_path: Path, monkeypatch: Any) -> None:
    import voiceover.speech_check

    made: list[tuple[str, str | None]] = []

    def prompts(episode_dir: Path, targets: Any, config: Any, device: str, reasons: Any, embedder: Any,
                audio: Any = None) -> dict[str, Path]:
        return {own_voice.subcluster_id(sid, ranges): tmp_path / f"{own_voice.subcluster_id(sid, ranges)}.wav"
                for sid, ranges in targets}

    def sample(episode_dir: Path, speaker: str, prompt: Path, *, key: str | None = None, reasons: Any = None,
               **_: Any) -> Path | None:
        made.append((speaker, key))
        if key == "S7@20000":
            reasons[key] = "no usable X-Voice take"
            return None
        return prompt.with_suffix(".ru.wav")

    monkeypatch.setattr(own_voice, "build_subcluster_prompts", prompts)
    monkeypatch.setattr(own_voice, "russian_sample", sample)
    monkeypatch.setattr(voiceover.speech_check, "Recognizer", lambda device: object())
    reasons: dict[str, str] = {}
    voices = own_voice.build_subcluster_voices(tmp_path, [("S7", [(10.0, 12.0)]), ("S7", [(20.0, 22.0)])], {}, "cpu",
                                               reasons=reasons, embedder=object())
    assert voices == {"S7@10000": tmp_path / "S7@10000.ru.wav"} and reasons == {"S7@20000": "no usable X-Voice take"}
    assert made == [("S7", "S7@10000"), ("S7", "S7@20000")]


def test_a_word_of_the_next_cue_starting_a_little_early_is_not_in_this_cue() -> None:
    this_cue = [(100.0, 102.0)]
    assert own_voice.in_ranges((100.2, 101.8), this_cue)
    assert own_voice.in_ranges((99.97, 101.0), this_cue)  # the 50 ms slack of speech_spans
    assert not own_voice.in_ranges((101.98, 103.5), this_cue)  # the next cue's word, 20 ms early
    assert not own_voice.in_ranges((98.0, 99.9), this_cue)


# --- wave 4: the hard quality floor of the Russian samples, the Demucs recovery of noisy speakers ---

def _xvoice(runs: list[int]) -> Any:
    def worker(items: list[dict[str, Any]], tmp: Path) -> list[dict[str, Any]]:
        import soundfile as sf

        runs.append(len(items))
        for item in items:
            sf.write(item["out_wav"], np.zeros(24000, dtype=np.float32), 24000)
        return [{"out_wav": item["out_wav"]} for item in items]

    return worker


def _scored_as(monkeypatch: Any, take: dict[str, Any]) -> None:
    from stt import ru_samples

    def score(path: Path, text: str, recognizer: Any, embed: Any, reference_print: np.ndarray,
              en_manner: dict[str, float] | None = None, **options: Any) -> dict[str, Any]:
        return {"cut_s": 0.0, "audio_flags": [], "audio": np.full(24000, 0.1, dtype=np.float32), **take}

    monkeypatch.setattr(ru_samples, "score_take", score)
    monkeypatch.setattr(ru_samples, "_read_mono", lambda path, rate: np.full(rate, 0.1, dtype=np.float32))


def test_a_take_under_the_hard_floor_gives_no_sample_and_the_failure_is_remembered(
        tmp_path: Path, monkeypatch: Any) -> None:
    import json

    for i, take in enumerate(({"cer": 0.30, "speech_s": 5.0, "similarity": 0.6},
                              {"cer": 0.01, "speech_s": 5.0, "similarity": 0.25},
                              {"cer": 0.01, "speech_s": 15.0, "similarity": 0.6})):
        folder = _episode(tmp_path / str(i))
        prompt = folder / "own_voice" / "S1.wav"
        (folder / "own_voice" / "S1.ru.wav").write_bytes(b"stale")
        (folder / "own_voice" / "S1.ru.txt").write_text("старый\n", encoding="utf-8")
        _scored_as(monkeypatch, take)
        runs: list[int] = []
        reasons: dict[str, str] = {}
        args: dict[str, Any] = {"takes": 2, "recognizer": None, "embedder": _Embedder(), "run_worker": _xvoice(runs),
                                "reasons": reasons}
        assert own_voice.russian_sample(folder, "S1", prompt, **args) is None
        assert not (folder / "own_voice" / "S1.ru.wav").exists() and not (folder / "own_voice" / "S1.ru.txt").exists()
        assert reasons["S1"].startswith("no take met quality floor (best similarity=")
        sample = json.loads((folder / "own_voice" / "S1.json").read_text(encoding="utf-8"))["sample"]
        assert sample["failed"] == reasons["S1"] and sample["takes"] == 2
        assert sample["floor_version"] == 1 and sample["min_similarity"] == 0.35
        assert sample["best_similarity"] == take["similarity"] and sample["floor_failures"]
        assert len(sample["prompt_sha256"]) == 64 and sample["text"] and sample["source_lang"] == "en"
        reasons.clear()
        assert own_voice.russian_sample(folder, "S1", prompt, **args) is None and runs == [2]  # X-Voice not run again
        assert reasons["S1"] == sample["failed"]
    # another floor or another prompt: tried again
    assert own_voice.russian_sample(folder, "S1", prompt, **args, min_similarity=0.3) is None and runs == [2, 2]
    import soundfile as sf

    sf.write(str(prompt), np.full(16000, 0.2, dtype=np.float32), 16000)
    assert own_voice.russian_sample(folder, "S1", prompt, **{**args, "min_similarity": 0.3}) is None
    assert runs == [2, 2, 2]


def test_a_cached_sample_under_the_floor_is_not_reused(tmp_path: Path, monkeypatch: Any) -> None:
    """S20E02 S15: a sample of another voice (similarity 0.298) kept by an earlier version is made again."""
    import json

    folder = _episode(tmp_path)
    prompt = folder / "own_voice" / "S1.wav"
    _scored_as(monkeypatch, {"cer": 0.01, "speech_s": 5.0, "similarity": 0.6})
    runs: list[int] = []
    args: dict[str, Any] = {"takes": 1, "recognizer": None, "embedder": _Embedder(), "run_worker": _xvoice(runs)}
    sample = own_voice.russian_sample(folder, "S1", prompt, **args)
    assert sample is not None and runs == [1]
    meta_path = folder / "own_voice" / "S1.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["sample"]["similarity"] = 0.298
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    assert own_voice.russian_sample(folder, "S1", prompt, **args) == sample and runs == [1, 1]
    assert json.loads(meta_path.read_text(encoding="utf-8"))["sample"]["similarity"] == 0.6
    assert own_voice.russian_sample(folder, "S1", prompt, **args) == sample and runs == [1, 1]  # reused now
    # a floor given by the caller (own_voice.min_similarity) decides too
    assert own_voice.russian_sample(folder, "S1", prompt, **args, min_similarity=0.7) is None and runs == [1, 1, 1]


def test_build_voices_take_the_similarity_floor_from_the_settings(tmp_path: Path, monkeypatch: Any) -> None:
    seen: list[float | None] = []

    def sample(episode_dir: Path, speaker: str, prompt: Path, **options: Any) -> Path:
        seen.append(options["min_similarity"])
        return prompt

    import voiceover.speech_check

    monkeypatch.setattr(own_voice, "build_prompts", lambda *a, **k: {"S1": tmp_path / "S1.wav"})
    monkeypatch.setattr(own_voice, "build_subcluster_prompts", lambda *a, **k: {"S1@1000": tmp_path / "S1.wav"})
    monkeypatch.setattr(own_voice, "russian_sample", sample)
    monkeypatch.setattr(voiceover.speech_check, "Recognizer", lambda device: object())
    own_voice.build_voices(tmp_path, ["S1"], {}, "cpu", embedder=_Embedder())
    own_voice.build_voices(tmp_path, ["S1"], {"min_similarity": 0.5}, "cpu", embedder=_Embedder())
    own_voice.build_voices(tmp_path, ["S1"], {"min_similarity": 0.5}, "cpu", embedder=_Embedder(), min_similarity=0.4)
    own_voice.build_subcluster_voices(tmp_path, [("S1", [(1.0, 2.0)])], {"min_similarity": 0.2}, "cpu",
                                      embedder=_Embedder())
    assert seen == [0.35, 0.5, 0.4, 0.2]


class _NoisyEmbedder(_Embedder):
    """Embeds pieces of the raw audio (level 0.5) with the vectors of ``raw`` in turn, pieces of the separated vocals
    (level 0.25) with those of ``vocal`` in turn: the raw speech can disagree where the vocals agree."""

    def __init__(self, raw: list[np.ndarray], vocal: list[np.ndarray]) -> None:
        self.raw, self.vocal, self.calls = raw, vocal, {"raw": 0, "vocal": 0}

    def __call__(self, piece: np.ndarray) -> np.ndarray:
        kind = "vocal" if abs(float(np.mean(piece)) - 0.25) < 0.01 else "raw"
        vectors = self.raw if kind == "raw" else self.vocal
        self.calls[kind] += 1
        return vectors[(self.calls[kind] - 1) % len(vectors)]


def _basis(i: int, n: int = 8) -> np.ndarray:
    out = np.zeros(n)
    out[i] = 1.0
    return out


def _noisy_episode(tmp_path: Path, monkeypatch: Any, lines: int = 6) -> tuple[Path, list[list[tuple[float, float]]]]:
    """``lines`` lines of S1 (2.15 s of speech each) at 101, 104, ... s of the media (audio.wav from 100 s)."""
    words: list[dict[str, Any]] = []
    cues: list[dict[str, Any]] = []
    for i in range(lines):
        start = 101.0 + 3 * i
        words += _said("hello there my friend", start)
        cues.append({"index": i, "speaker": "S1", "start": int((start - 0.1) * 1000), "end": int((start + 2.4) * 1000)})
    return _prompt_episode(tmp_path, monkeypatch, words, cues,
                           loud=[(1.0 + 3 * i, 3.15 + 3 * i) for i in range(lines)])


class _Separation:
    """A fake ``stt.voice_profile``: vocals at level 0.25 (or an error), and what was asked of it."""

    def __init__(self, monkeypatch: Any, error: BaseException | None = None, cpu_ok: bool = False) -> None:
        from stt import voice_profile

        self.calls: list[tuple[list[tuple[float, float]], str]] = []
        self.released = 0
        self.error, self.cpu_ok = error, cpu_ok

        def load(episode_dir: Path, spans_s: Any = None, *, device: str = "cuda", **options: Any
                 ) -> tuple[np.ndarray, int]:
            self.calls.append(([tuple(s) for s in spans_s], device))
            if self.error is not None and not (self.cpu_ok and device == "cpu"):
                raise self.error
            return np.full(20 * 16_000, 0.25, dtype=np.float32), 16_000

        def release() -> None:
            self.released += 1

        monkeypatch.setattr(voice_profile, "load_episode_vocals", load)
        monkeypatch.setattr(voice_profile, "release_separator", release)
        monkeypatch.setattr(voice_profile, "free_gpu_memory", lambda: None)


def test_a_speaker_lost_in_noise_is_recovered_on_the_separated_vocals(tmp_path: Path, monkeypatch: Any) -> None:
    import json

    folder, cut = _noisy_episode(tmp_path, monkeypatch)
    separation = _Separation(monkeypatch)
    embedder = _NoisyEmbedder([_basis(i) for i in range(6)], [_basis(7)])  # raw: six directions; vocals: one voice
    reasons: dict[str, str] = {}
    prompts = own_voice.build_prompts(folder, ["S1"], {"min_s": 1.0, "max_s": 10.0}, "cuda", reasons, embedder)
    assert prompts == {"S1": folder / "own_voice" / "S1.wav"} and not reasons
    assert len(separation.calls) == 1 and separation.calls[0][1] == "cuda"
    assert len(separation.calls[0][0]) == 6  # only the speaker's spans are separated
    assert separation.released == 1 and len(cut) == 1
    meta = json.loads((folder / "own_voice" / "S1.json").read_text(encoding="utf-8"))
    assert meta["audio_source"] == own_voice.DEMUCS_SOURCE == "demucs_vocals"
    report = json.loads((folder / "own_voice" / "report.json").read_text(encoding="utf-8"))["speakers"]["S1"]
    assert report["status"] == "built" and report["audio_source"] == "demucs_vocals"
    # a rerun reuses the prompt (same ranges) and keeps its source
    embedder.calls = {"raw": 0, "vocal": 0}
    assert own_voice.build_prompts(folder, ["S1"], {"min_s": 1.0, "max_s": 10.0}, "cuda", {}, embedder) == prompts
    assert len(cut) == 1 and json.loads((folder / "own_voice" / "S1.json").read_text(encoding="utf-8"))[
        "audio_source"] == "demucs_vocals"


def test_no_demucs_for_mixed_voices_short_speakers_parts_or_when_switched_off(tmp_path: Path, monkeypatch: Any) -> None:
    cases: list[tuple[str, int, list[np.ndarray], dict[str, Any]]] = [
        ("mixed", 4, [_basis(0), _basis(0), _basis(1), _basis(1)], {"min_s": 1.0}),  # two voices of equal size
        ("short", 1, [_basis(0)], {"min_s": 2.5}),  # 2.15 s: "only 2.1 s", under RECOVERY_MIN_TOTAL_S
        ("off", 6, [_basis(i) for i in range(6)], {"min_s": 1.0, "demucs_recovery": False}),
    ]
    for name, lines, raw, config in cases:
        folder, cut = _noisy_episode(tmp_path / name, monkeypatch, lines)
        separation = _Separation(monkeypatch)
        reasons: dict[str, str] = {}
        assert own_voice.build_prompts(folder, ["S1"], {**config, "max_s": 10.0}, "cpu", reasons,
                                       _NoisyEmbedder(raw, [_basis(7)])) == {}, name
        assert separation.calls == [] and separation.released == 0 and cut == [], name
        assert reasons["S1"].startswith({"mixed": "mixed voices", "short": "only ", "off": "spans do not"}[name])
    folder, cut = _noisy_episode(tmp_path / "part", monkeypatch)
    separation = _Separation(monkeypatch)
    reasons = {}
    assert own_voice.build_subcluster_prompts(folder, [("S1", [(100.0, 120.0)])], {"min_s": 1.0}, "cpu", reasons,
                                              _NoisyEmbedder([_basis(i) for i in range(6)], [_basis(7)])) == {}
    assert separation.calls == [] and reasons == {"S1@100000": "spans do not agree with each other"}


def test_vocals_that_still_disagree_or_a_failed_separation_keep_the_speaker_skipped(
        tmp_path: Path, monkeypatch: Any) -> None:
    import json

    raw = [_basis(i) for i in range(6)]
    for name, vocal, error in (("mixed", [_basis(0), _basis(1)], None),  # the vocals hold two voices
                               ("apart", [_basis(i) for i in range(6)], None),  # still nothing agrees
                               ("missing", [_basis(7)], FileNotFoundError("no audio.wav")),
                               ("broken", [_basis(7)], RuntimeError("demucs failed"))):
        folder, cut = _noisy_episode(tmp_path / name, monkeypatch)
        separation = _Separation(monkeypatch, error)
        reasons: dict[str, str] = {}
        assert own_voice.build_prompts(folder, ["S1"], {"min_s": 1.0, "max_s": 10.0}, "cuda", reasons,
                                       _NoisyEmbedder(raw, vocal)) == {}, name
        if name == "mixed":
            # Demucs-discovered mixed voices propagate so voice_split and stt.review see them
            assert reasons["S1"].startswith("mixed voices:"), name
            rep = json.loads((folder / "own_voice" / "report.json").read_text(encoding="utf-8"))["speakers"]["S1"]
            assert rep["raw_reason"] == "spans do not agree with each other"
        else:
            assert reasons == {"S1": "spans do not agree with each other"}, name
        assert len(separation.calls) == 1 and separation.released == 1 and cut == [], name


def test_demucs_out_of_gpu_memory_is_tried_again_on_the_cpu(tmp_path: Path, monkeypatch: Any) -> None:
    import soundfile as sf

    from stt import manual_clip

    folder, _ = _noisy_episode(tmp_path, monkeypatch)
    seen_clip_devices: list[str] = []

    class _TrackClipModels:
        def __init__(self, device: str = "cuda") -> None:
            seen_clip_devices.append(device)

    def _track_cut(media: Path, ranges: list[tuple[float, float]], out: Path, *, device: str = "cuda",
                   text: str = "", models: Any = None) -> Any:
        seen_clip_devices.append(device)
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), np.full(int(3.0 * own_voice.RATE), 0.1, dtype=np.float32), own_voice.RATE)
        return type("Clip", (), {"warnings": []})()

    monkeypatch.setattr(manual_clip, "ClipModels", _TrackClipModels)
    monkeypatch.setattr(manual_clip, "make_manual_clip", _track_cut)
    separation = _Separation(monkeypatch, RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"), cpu_ok=True)
    prompts = own_voice.build_prompts(folder, ["S1"], {"min_s": 1.0, "max_s": 10.0}, "cuda", {},
                                      _NoisyEmbedder([_basis(i) for i in range(6)], [_basis(7)]))
    assert list(prompts) == ["S1"] and [device for _, device in separation.calls] == ["cuda", "cpu"]
    # Regression (Sol Must-Fix #4): CPU fallback carries into ClipModels & make_manual_clip
    assert seen_clip_devices == ["cpu", "cpu"]
    assert separation.released == 2  # after OOM and immediately after Demucs pass before ClipModels


def test_transient_xvoice_worker_error_is_not_permanently_cached(tmp_path: Path, monkeypatch: Any) -> None:
    """Regression (Opus Must-Fix #2 & Neon Should-Fix #1): scored==[] must retry on rerun, not lock failure."""
    import json

    import soundfile as sf

    from stt import ru_samples

    folder = _episode(tmp_path)
    calls: list[int] = []

    def fail_once(items: list[dict[str, Any]], tmp: Path) -> list[dict[str, Any]]:
        calls.append(1)
        if len(calls) == 1:
            return [{"out_wav": item["out_wav"], "error": "CUDA OOM"} for item in items]
        for item in items:
            sf.write(item["out_wav"], np.zeros(24000, dtype=np.float32), 24000)
        return [{"out_wav": item["out_wav"]} for item in items]

    monkeypatch.setattr(ru_samples, "_read_mono", lambda p, rate: np.full(rate, 0.1, dtype=np.float32))
    monkeypatch.setattr(ru_samples, "score_take",
                        lambda *a, **kw: {"cer": 0.01, "speech_s": 5.0, "similarity": 0.7, "cut_s": 0.0,
                                          "audio_flags": [], "audio": np.full(24000, 0.1, dtype=np.float32)})
    reasons: dict[str, str] = {}
    assert own_voice.russian_sample(folder, "S1", folder / "own_voice" / "S1.wav", takes=2, recognizer=None,
                                    embedder=_Embedder(), run_worker=fail_once, reasons=reasons) is None
    assert reasons["S1"] == "no usable X-Voice take"
    assert "sample" not in json.loads((folder / "own_voice" / "S1.json").read_text(encoding="utf-8"))
    # Rerun retries X-Voice and succeeds!
    assert own_voice.russian_sample(folder, "S1", folder / "own_voice" / "S1.wav", takes=2, recognizer=None,
                                    embedder=_Embedder(), run_worker=fail_once) is not None
    assert len(calls) == 2


def test_batched_demucs_loads_once_and_releases_before_clip_models(tmp_path: Path, monkeypatch: Any) -> None:
    """Regression (Opus Should-Fix #4): multiple recoverable speakers share one Demucs call, released before cutting."""
    import soundfile as sf

    from stt import manual_clip

    words: list[dict[str, Any]] = []
    cues: list[dict[str, Any]] = []
    loud: list[tuple[float, float]] = []
    idx = 0
    for sid, base_t in (("S1", 100.3), ("S2", 110.3)):
        for i in range(5):
            start = base_t + 1.9 * i
            for w in _said("hello there", start):
                words.append({**w, "speaker": sid})
            cues.append({"index": idx, "speaker": sid, "start": int((start - 0.05) * 1000),
                         "end": int((start + 1.4) * 1000)})
            loud.append((start - 100.0, start - 100.0 + 1.2))
            idx += 1
    folder, _ = _prompt_episode(tmp_path, monkeypatch, words, cues, loud=loud)
    events: list[str] = []
    separation = _Separation(monkeypatch)
    orig_release = separation.released

    from stt import voice_profile

    real_load = voice_profile.load_episode_vocals
    real_rel = voice_profile.release_separator

    def traced_load(ep_dir: Path, spans_s: Any = None, *, device: str = "cuda", **kw: Any) -> tuple[np.ndarray, int]:
        events.append("demucs_load")
        return real_load(ep_dir, spans_s=spans_s, device=device, **kw)

    def traced_rel() -> None:
        events.append("demucs_release")
        real_rel()

    class _TracedClipModels:
        def __init__(self, device: str = "cuda") -> None:
            events.append("clip_models")

    def traced_cut(media: Path, ranges: list[tuple[float, float]], out: Path, *, device: str = "cuda",
                   text: str = "", models: Any = None) -> Any:
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), np.full(int(3.0 * own_voice.RATE), 0.1, dtype=np.float32), own_voice.RATE)
        return type("Clip", (), {"warnings": []})()

    monkeypatch.setattr(voice_profile, "load_episode_vocals", traced_load)
    monkeypatch.setattr(voice_profile, "release_separator", traced_rel)
    monkeypatch.setattr(manual_clip, "ClipModels", _TracedClipModels)
    monkeypatch.setattr(manual_clip, "make_manual_clip", traced_cut)

    embedder = _NoisyEmbedder([_basis(i, 12) for i in range(10)], [_basis(11, 12)])
    prompts = own_voice.build_prompts(folder, ["S1", "S2"], {"min_s": 1.0, "max_s": 10.0}, "cuda", {}, embedder)
    assert set(prompts) == {"S1", "S2"}
    assert len(separation.calls) == 1 and len(separation.calls[0][0]) == 10  # union of both speakers in ONE call
    assert events == ["demucs_load", "demucs_release", "clip_models"]  # released BEFORE ClipModels loads!
    assert separation.released == orig_release + 1


def test_recoverable_rejections_are_only_too_little_agreeing_speech() -> None:
    assert own_voice._recoverable_rejection("only 0.6 s of clean speech (need 1.0 s)")
    assert own_voice._recoverable_rejection("only 0.8 s of the main voice (need 1.0 s)")
    assert own_voice._recoverable_rejection("spans do not agree with each other")
    assert not own_voice._recoverable_rejection("mixed voices: 3.0 of 5.0 s are far from the centroid")
    assert not own_voice._recoverable_rejection("no clean speech in the plain cues")
    assert not own_voice._recoverable_rejection(None)


def test_config_checks_demucs_recovery_and_min_similarity() -> None:
    import pytest

    from stt.config import validate_config

    def own(**values: Any) -> dict[str, Any]:
        return {"voiceover": {"engines": {"f5": {"own_voice": values}}}}

    for good in (own(), own(demucs_recovery=True), own(demucs_recovery=False), own(demucs_recovery=None),
                 own(min_similarity=0.35), own(min_similarity=0), own(min_similarity=1), own(min_similarity=None)):
        validate_config(good)
    for bad in (own(demucs_recovery="yes"), own(demucs_recovery=1), own(min_similarity=1.5),
                own(min_similarity=-0.1), own(min_similarity="0.4"), own(min_similarity=True),
                own(min_similarity=False), own(min_similarity=float("nan")),
                own(min_similarity=float("inf")), own(min_similarity=float("-inf"))):
        with pytest.raises(ValueError, match="own_voice"):
            validate_config(bad)
        for group in ("presets", "shows"):
            with pytest.raises(ValueError, match=f"{group}.x: "):
                validate_config({group: {"x": {"settings": bad}}})


def test_a_cached_prompt_is_cut_again_when_the_audio_stream_changes(tmp_path: Path) -> None:
    import json

    folder = _episode(tmp_path)
    wav, meta = folder / "own_voice" / "S1.wav", folder / "own_voice" / "S1.json"
    ranges, person = [(101.0, 104.0)], {"person_id": "P003"}
    meta.write_text(json.dumps({"version": own_voice.FILE_VERSION, "ranges": ranges, "person": person}),
                    encoding="utf-8")
    assert own_voice._reusable(meta, wav, ranges, person)  # a legacy prompt (no field) is of the first stream
    assert own_voice._reusable(meta, wav, ranges, person, 0)
    assert not own_voice._reusable(meta, wav, ranges, person, 1)  # 0 -> 1
    meta.write_text(json.dumps({"version": own_voice.FILE_VERSION, "ranges": ranges, "person": person,
                                "audio_stream": 1}), encoding="utf-8")
    assert own_voice._reusable(meta, wav, ranges, person, 1)
    assert not own_voice._reusable(meta, wav, ranges, person, 0)  # 1 -> 0
    assert not own_voice._reusable(meta, wav, ranges, person)
    meta.write_text(json.dumps({"version": own_voice.FILE_VERSION, "ranges": ranges, "person": person,
                                "audio_stream": "junk"}), encoding="utf-8")
    assert not own_voice._reusable(meta, wav, ranges, person, 0)


def test_the_prompt_is_cut_from_the_episode_stream_and_remade_when_it_changes(tmp_path: Path,
                                                                               monkeypatch: Any) -> None:
    import json

    from stt import manual_clip

    words = _said("hello there my friend", 101.0) + _said("it was fine today", 110.0)
    cues = [{"index": i, "speaker": "S1", "start": int(a * 1000), "end": int(b * 1000)}
            for i, (a, b) in enumerate([(100.9, 103.3), (109.9, 112.3)])]
    folder, cut = _prompt_episode(tmp_path, monkeypatch, words, cues, loud=[(1.0, 3.15), (10.0, 12.15)])
    make = manual_clip.make_manual_clip
    streams: list[int | None] = []

    def traced(media: Path, ranges: list[tuple[float, float]], out_wav: Path, **options: Any) -> Any:
        streams.append(options.get("stream"))
        return make(media, ranges, out_wav, **options)

    monkeypatch.setattr(manual_clip, "make_manual_clip", traced)
    source = folder / "source.json"
    source.write_text(json.dumps({"media": "m.mkv", "start": 100.0, "audio_stream": 1}), encoding="utf-8")
    config = {"min_s": 1.5, "max_s": 10.0}
    meta = folder / "own_voice" / "S1.json"
    assert own_voice.build_prompts(folder, ["S1"], config, "cpu", {}, _SpanEmbedder())
    assert streams == [1] and json.loads(meta.read_text(encoding="utf-8"))["audio_stream"] == 1
    own_voice.build_prompts(folder, ["S1"], config, "cpu", {}, _SpanEmbedder())
    assert streams == [1]  # the same stream: reused
    source.write_text(json.dumps({"media": "m.mkv", "start": 100.0}), encoding="utf-8")
    own_voice.build_prompts(folder, ["S1"], config, "cpu", {}, _SpanEmbedder())
    assert streams == [1, None]  # 1 -> 0: cut again, with the old call (no stream argument)
    assert "audio_stream" not in json.loads(meta.read_text(encoding="utf-8"))
    own_voice.build_prompts(folder, ["S1"], config, "cpu", {}, _SpanEmbedder())
    assert streams == [1, None]
