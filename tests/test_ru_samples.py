"""stt.ru_samples: Russian text of a reference clip, take choice; stt.run: which clip F5 gets per language."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stt import ru_samples
from stt.run import Episode
from voiceover.text import syllables


def _row(start_s: float, end_s: float, text: str, speaker: str = "S1") -> dict[str, Any]:
    return {"start": int(start_s * 1000), "end": int(end_s * 1000), "text": [text], "speaker": speaker}


def test_text_of_rows_over_the_span_in_ms_and_without_stress_marks() -> None:
    rows = [_row(1, 3, "Это совсем другая реплика."), _row(10, 12, "Я дум+аю, что мы справимся."),
            _row(12, 14, "Всё будет хорошо, вот увидишь."), _row(30, 32, "Далеко отсюда.")]
    text = ru_samples.russian_text(rows, {"start": 10.5, "end": 13.0, "speaker": "S1"})
    assert text == "Я думаю, что мы справимся. Всё будет хорошо, вот увидишь."


def test_pieces_replace_the_span_and_other_speakers_are_ignored() -> None:
    rows = [_row(1, 3, "Первая часть будет вот такой."), _row(2, 3, "Чужая реплика поверх.", "S2"),
            _row(20, 22, "Вторая часть будет совсем другой."), _row(8, 9, "Между частями ничего нет.")]
    ref = {"start": 1.0, "end": 22.0, "pieces": [[1.0, 3.0], [20.0, 22.0]], "speaker": "S1"}
    assert ru_samples.russian_text(rows, ref) == "Первая часть будет вот такой. Вторая часть будет совсем другой."


def test_long_text_is_cut_to_whole_sentences() -> None:
    sentence = "Мы пойдём туда вместе и всё посмотрим."
    rows = [_row(0, 10, " ".join([sentence] * 6))]
    text = ru_samples.russian_text(rows, {"start": 0, "end": 10})
    assert text == " ".join([sentence] * 3) and syllables(text) <= ru_samples.MAX_SYLLABLES


def test_short_text_is_extended_with_the_persons_nearest_rows() -> None:
    rows = [_row(0, 2, "Далёкая реплика человека номер один."), _row(8, 9, "Да."),
            _row(11, 13, "Ближайшая реплика этого же человека."), _row(11, 13, "Чужая реплика рядом.", "S2")]
    text = ru_samples.russian_text(rows, {"start": 8.0, "end": 9.0, "speaker": "S1"})
    assert "Да. Ближайшая реплика этого же человека." in text
    assert "Чужая" not in text and syllables(text) >= ru_samples.EXTEND_SYLLABLES


def test_empty_when_the_person_has_no_rows() -> None:
    assert ru_samples.russian_text([], {"start": 0, "end": 5, "speaker": "S1"}) == ""


def _take(cer: float, speech_s: float, similarity: float, take: int = 0) -> dict[str, Any]:
    return {"take": take, "cer": cer, "speech_s": speech_s, "similarity": similarity}


def test_select_take_prefers_similarity_inside_the_gates() -> None:
    takes = [_take(0.0, 6.0, 0.5, 0), _take(0.04, 6.0, 0.7, 1), _take(0.01, 2.0, 0.9, 2), _take(0.2, 6.0, 0.95, 3)]
    assert ru_samples.select_take(takes)["take"] == 1  # type: ignore[index]


def test_select_take_falls_back_to_fewest_errors() -> None:
    takes = [_take(0.12, 6.0, 0.9, 0), _take(0.08, 6.0, 0.5, 1)]
    assert ru_samples.select_take(takes)["take"] == 1  # type: ignore[index]
    assert ru_samples.select_take([]) is None


def test_select_take_prefers_takes_without_acoustic_defects_inside_the_gates() -> None:
    noisy = {**_take(0.0, 6.0, 0.9, 0), "audio_flags": ["tail_noise"]}
    clean = {**_take(0.03, 6.0, 0.6, 1), "audio_flags": []}
    outside = {**_take(0.3, 6.0, 0.99, 2), "audio_flags": []}  # clean but over the error gate: not a candidate
    assert ru_samples.select_take([noisy, clean, outside])["take"] == 1  # type: ignore[index]
    louder = {**_take(0.0, 6.0, 0.8, 3), "audio_flags": ["clicks_pops"]}
    assert ru_samples.select_take([noisy, louder, outside])["take"] == 0  # all flagged: the best as before
    assert ru_samples.select_take([noisy, _take(0.01, 6.0, 0.7, 4)])["take"] == 4  # no "audio_flags": clean


def test_score_take_checks_the_sound_of_the_trimmed_speech(tmp_path: Path) -> None:
    import soundfile as sf

    rate = ru_samples.RATE
    t = np.arange(4 * rate) / rate
    envelope = (0.65 + 0.35 * np.sin(2 * np.pi * 3 * t)) * np.minimum(t / 0.08, 1) * np.minimum((4 - t) / 0.12, 1)
    voice = (0.15 * envelope * np.sin(2 * np.pi * 140 * t)).astype(np.float32)
    tail = np.random.default_rng(9).normal(0, 0.01, rate // 4).astype(np.float32)
    silence = np.zeros(rate, dtype=np.float32)  # as a finished sample: the second of silence must not hide the tail
    embed = type("Embed", (), {"batch": staticmethod(lambda windows: np.ones((len(windows), 4)))})()
    recognizer = lambda audio, rate: ("привет", [("привет", 0.1, 0.6)])  # noqa: E731
    results = {}
    for name, audio in {"clean": np.concatenate([voice, silence]), "noisy": np.concatenate([voice, tail, silence])}.items():
        sf.write(str(tmp_path / f"{name}.wav"), audio, rate)
        results[name] = ru_samples.score_take(tmp_path / f"{name}.wav", "Привет", recognizer, embed, np.ones(4) / 2)
    assert results["clean"]["audio_flags"] == []  # type: ignore[index]
    assert results["noisy"]["audio_flags"] == ["tail_noise"]  # type: ignore[index]


def _manner_take(similarity: float, manner: float | None, take: int, flags: list[str] | None = None) -> dict[str, Any]:
    out = {**_take(0.01, 6.0, similarity, take), "audio_flags": flags or []}
    return out if manner is None else {**out, "manner_similarity": manner}


def test_select_take_prefers_the_manner_among_close_voices() -> None:
    """Selectel idea: of takes with close voice similarity the one spoken like the English clip goes first."""
    takes = [_manner_take(0.66, 0.30, 0), _manner_take(0.65, 0.95, 1)]
    assert ru_samples.select_take(takes)["take"] == 1  # type: ignore[index]
    assert ru_samples.select_take(takes, manner_weight=0.0)["take"] == 0  # type: ignore[index]


def test_select_take_manner_never_buys_another_voice() -> None:
    """A take clearly less like the person loses whatever its manner: the bonus is at most MANNER_WEIGHT."""
    takes = [_manner_take(0.70, 0.0, 0), _manner_take(0.70 - ru_samples.MANNER_WEIGHT - 0.01, 1.0, 1)]
    assert ru_samples.select_take(takes)["take"] == 0  # type: ignore[index]


def test_select_take_without_manner_is_as_before() -> None:
    old = [_manner_take(0.60, None, 0), _manner_take(0.65, None, 1)]
    assert ru_samples.select_take(old)["take"] == 1  # type: ignore[index]
    mixed = [_manner_take(0.60, 1.0, 0), _manner_take(0.65, None, 1)]  # not every take has it: similarity alone
    assert ru_samples.select_take(mixed)["take"] == 1  # type: ignore[index]


def test_select_take_manner_keeps_gates_and_defect_order() -> None:
    flagged = _manner_take(0.66, 1.0, 0, ["tail_noise"])
    clean = _manner_take(0.60, 0.0, 1)
    outside = {**_manner_take(0.9, 1.0, 2), "cer": 0.3}
    assert ru_samples.select_take([flagged, clean, outside])["take"] == 1  # type: ignore[index]
    assert ru_samples.take_rank(clean) == 0.60
    assert ru_samples.take_rank(flagged) == 0.66 + ru_samples.MANNER_WEIGHT
    assert ru_samples.take_rank(flagged, use_manner=False) == 0.66


def _voiced(seconds: float, f0: float, rate: int) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    envelope = (0.65 + 0.35 * np.abs(np.sin(2 * np.pi * 2 * t))) * np.minimum(t / 0.08, 1) * np.minimum((seconds - t) / 0.12, 1)
    return (0.15 * envelope * sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 5))).astype(np.float32)


def test_score_take_measures_the_manner_against_the_english_clip(tmp_path: Path) -> None:
    import soundfile as sf

    from stt.ref_quality import measure_speech_manner

    rate = ru_samples.RATE
    embed = type("Embed", (), {"batch": staticmethod(lambda windows: np.ones((len(windows), 4)))})()
    recognizer = lambda audio, rate: ("привет", [("привет", 0.1, 0.6)])  # noqa: E731
    english = measure_speech_manner(_voiced(4.0, 130.0, 16_000), 16_000)
    scores = {}
    for name, f0 in (("same", 132.0), ("high", 260.0)):
        sf.write(str(tmp_path / f"{name}.wav"), np.concatenate([_voiced(4.0, f0, rate), np.zeros(rate, np.float32)]),
                 rate)
        scores[name] = ru_samples.score_take(tmp_path / f"{name}.wav", "Привет", recognizer, embed, np.ones(4) / 2,
                                             english)
    assert scores["same"]["manner_similarity"] > 0.9 > 0.6 > scores["high"]["manner_similarity"]  # type: ignore[index]
    assert abs(scores["same"]["manner"]["f0_median_hz"] - 132) < 4  # type: ignore[index]
    plain = ru_samples.score_take(tmp_path / "same.wav", "Привет", recognizer, embed, np.ones(4) / 2)
    assert plain is not None and "manner_similarity" not in plain and "manner" in plain


def test_cer_and_finish() -> None:
    assert ru_samples.cer("Привет, мир", "привет мир") == 0.0
    assert ru_samples.cer("абвг", "абвд") == 0.25
    out = ru_samples.finish(np.ones(24000, dtype=np.float32))
    assert len(out) == 48000 and out[0] == 0.0 and out[-1] == 0.0 and out[24000] == 0.0 and out[12000] == 1.0


def _episode(tmp_path: Path) -> Episode:
    episode = Episode.__new__(Episode)
    episode.media = Path("e.mkv")
    episode.voice_bank = tmp_path / "Season 1.voices.json"
    refs = episode.references
    refs.mkdir(exist_ok=True)
    (refs / "Amy.wav").write_bytes(b"en")
    (refs / "Amy.txt").write_text("english", encoding="utf-8")
    return episode


def test_reference_language_picks_the_russian_sample_when_it_exists(tmp_path: Path) -> None:
    episode = _episode(tmp_path)
    ref = {"name": "Amy", "wav": "Amy.wav"}
    english = (episode.references / "Amy.wav").resolve()
    assert episode._reference_clip(ref, "en", set()) == english  # the default
    warned: set[str] = set()
    assert episode._reference_clip(ref, "ru", warned) == english and warned == {"Amy.wav"}  # no sample yet
    (episode.references / "Amy.ru.wav").write_bytes(b"ru")
    assert episode._reference_clip(ref, "ru", set()) == english  # the text is missing too
    (episode.references / "Amy.ru.txt").write_text("русский", encoding="utf-8")
    assert episode._reference_clip(ref, "ru", set()) == english.with_suffix(".ru.wav")
    assert episode._reference_clip(ref, "en", set()) == english


def test_speaker_voices_follow_reference_language(tmp_path: Path) -> None:
    from unittest import mock

    def voices(language: str | None) -> dict[str, str]:
        episode = _episode(tmp_path)
        f5 = {"reference_language": language} if language else {}
        episode.config = {"voiceover": {"engines": {"f5": f5}}}
        episode.out = tmp_path / "ep"
        episode.out.mkdir(exist_ok=True)
        (episode.out / "speakers.json").write_text(json.dumps([{"id": "S1", "name": "Amy", "gender": "female"}]),
                                                   encoding="utf-8")
        (episode.references / "references.json").write_text(json.dumps([{"name": "Amy", "wav": "Amy.wav"}]),
                                                            encoding="utf-8")
        with mock.patch("voiceover.engine_f5.voice_id", side_effect=lambda p: Path(p).name), \
                mock.patch.object(Episode, "_module"):
            return json.loads(episode._speaker_voices().read_text(encoding="utf-8"))

    assert voices(None) == {"S1": "Amy.wav"}
    (tmp_path / "Season 1.references" / "Amy.ru.wav").write_bytes(b"ru")
    (tmp_path / "Season 1.references" / "Amy.ru.txt").write_text("русский", encoding="utf-8")
    assert voices("en") == {"S1": "Amy.wav"}
    assert voices("ru") == {"S1": "Amy.ru.wav"}


def test_speaker_voices_make_samples_only_for_ru_and_survive_failure(tmp_path: Path) -> None:
    from unittest import mock

    def run(language: str, side_effect: BaseException | None = None) -> mock.MagicMock:
        episode = _episode(tmp_path)
        episode.config = {"voiceover": {"engines": {"f5": {"reference_language": language}}}}
        episode.out = tmp_path / "ep"
        episode.out.mkdir(exist_ok=True)
        (episode.out / "speakers.json").write_text("[]", encoding="utf-8")
        with mock.patch("stt.run.REPO_ROOT", tmp_path), \
                mock.patch.object(Episode, "_module", side_effect=side_effect) as module:
            episode._speaker_voices()
        return module

    (tmp_path / "xvoice_env" / "bin").mkdir(parents=True)
    (tmp_path / "xvoice_env" / "bin" / "python").write_text("")
    assert run("en").call_count == 0
    module = run("ru")
    assert [c.args[:2] for c in module.call_args_list] == [("ru_samples", "stt.ru_samples")]
    run("ru", SystemExit("ru_samples failed"))  # does not fail the episode
    (tmp_path / "xvoice_env" / "bin" / "python").unlink()
    assert run("ru").call_count == 0  # no environment: skipped with a warning


def test_speaker_voices_skip_season_samples_without_a_season_bank(tmp_path: Path,
                                                                  caplog: pytest.LogCaptureFixture) -> None:
    """A movie profile (``voice_bank.enabled: false``): no season export even when a bank file lies in the folder;
    without ``references.json`` (no clips made by hand) ``stt.ru_samples`` is not called either, so a forced dub
    does not warn about a missing index; with one, the hand-made clips still get their Russian samples."""
    import logging
    from unittest import mock

    (tmp_path / "xvoice_env" / "bin").mkdir(parents=True)
    (tmp_path / "xvoice_env" / "bin" / "python").write_text("")

    def run(enabled: bool) -> mock.MagicMock:
        episode = _episode(tmp_path)
        episode.config = {"voice_bank": {"enabled": enabled},
                          "voiceover": {"engines": {"f5": {"reference_language": "ru"}}}}
        episode.out = tmp_path / "ep"
        episode.out.mkdir(exist_ok=True)
        (episode.out / "speakers.json").write_text("[]", encoding="utf-8")
        with mock.patch("stt.run.REPO_ROOT", tmp_path), mock.patch.object(Episode, "_module") as module:
            episode._speaker_voices()
        return module

    (tmp_path / "Season 1.voices.json").write_text('{"schema": "stt-voice-bank-v1", "prints": []}',
                                                   encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert run(False).call_count == 0  # neither the season export nor the samples
    assert "Russian samples not made" not in caplog.text and "xvoice_env is missing" not in caplog.text
    # clips made by hand in references.json: still no season export, but their Russian samples are made
    (tmp_path / "Season 1.references" / "references.json").write_text(
        json.dumps([{"name": "Amy", "wav": "Amy.wav", "source": "manual"}]), encoding="utf-8")
    assert [c.args[:2] for c in run(False).call_args_list] == [("ru_samples", "stt.ru_samples")]
    # the season bank on: the export runs first, as before
    assert [c.args[0] for c in run(True).call_args_list] == ["voices_refresh", "voices", "ru_samples"]


def _season(tmp_path: Path) -> tuple[Path, Path]:
    refs = tmp_path / "S.references"
    refs.mkdir()
    (tmp_path / "E01").mkdir()
    (tmp_path / "E01" / "subs.ru.json").write_text(
        json.dumps([_row(0, 6, "Это достаточно длинная русская реплика.")]), encoding="utf-8")
    (refs / "Amy.wav").write_bytes(b"english")
    (refs / "references.json").write_text(json.dumps(
        [{"name": "Amy", "wav": "Amy.wav", "episode": "E01", "start": 0.0, "end": 6.0}]), encoding="utf-8")
    return refs, tmp_path


def test_failure_is_remembered_skipped_and_retried_when_the_clip_changes(tmp_path: Path) -> None:
    from unittest import mock

    refs, season = _season(tmp_path)
    (season / "E01" / "subs.ru.json").write_text("[]", encoding="utf-8")  # no Russian rows
    ru_samples.make_samples(refs, season_dir=season)
    entry = json.loads((refs / "ru_samples.json").read_text(encoding="utf-8"))["Amy"]
    assert "failed" in entry and entry["clip"]["sha"]
    stamp = (refs / "ru_samples.json").stat().st_mtime_ns
    ru_samples.make_samples(refs, season_dir=season)  # skipped, nothing rewritten
    assert (refs / "ru_samples.json").stat().st_mtime_ns == stamp
    (refs / "Amy.wav").write_bytes(b"another clip")
    (season / "E01" / "subs.ru.json").write_text(
        json.dumps([_row(0, 6, "Это достаточно длинная русская реплика.")]), encoding="utf-8")
    with mock.patch.object(ru_samples, "run_worker", side_effect=RuntimeError("tried again")):
        try:
            ru_samples.make_samples(refs, season_dir=season)
        except RuntimeError as error:
            assert str(error) == "tried again"  # the changed clip was tried again
        else:
            raise AssertionError("not tried again")


def test_clip_from_another_season_is_remembered(tmp_path: Path) -> None:
    refs, season = _season(tmp_path)
    (refs / "references.json").write_text(json.dumps(
        [{"name": "Jeff", "wav": "Amy.wav", "episode": "S51E01", "start": 0.0, "end": 0.0}]), encoding="utf-8")
    ru_samples.make_samples(refs, season_dir=season)
    assert json.loads((refs / "ru_samples.json").read_text(encoding="utf-8"))["Amy"]["failed"] == \
        "clip from another season"


def test_current_sample_is_kept_and_index_not_rewritten_but_stale_one_is_remade(tmp_path: Path) -> None:
    from unittest import mock

    refs, season = _season(tmp_path)
    ref = json.loads((refs / "references.json").read_text(encoding="utf-8"))[0]
    (refs / "Amy.ru.wav").write_bytes(b"ru")
    index = {"Amy": {"text": "x"}}  # made before clip ids existed: current
    (refs / "ru_samples.json").write_text(json.dumps(index), encoding="utf-8")
    stamp = (refs / "ru_samples.json").stat().st_mtime_ns
    with mock.patch.object(ru_samples, "run_worker", side_effect=AssertionError("must not run")):
        ru_samples.make_samples(refs, season_dir=season)
        index["Amy"]["clip"] = ru_samples.clip_id(refs / "Amy.wav", ref)
        (refs / "ru_samples.json").write_text(json.dumps(index), encoding="utf-8")
        stamp = (refs / "ru_samples.json").stat().st_mtime_ns
        ru_samples.make_samples(refs, season_dir=season)
        assert (refs / "ru_samples.json").stat().st_mtime_ns == stamp
        (refs / "Amy.wav").write_bytes(b"replaced by voice_bank")  # stale now
        try:
            ru_samples.make_samples(refs, season_dir=season)
        except AssertionError as error:
            assert str(error) == "must not run"  # the worker was reached: the sample is remade
        else:
            raise AssertionError("stale sample kept")


def _named(start_s: float, end_s: float, text: str, speaker: str, name: str, person_id: str | None = None
           ) -> dict[str, Any]:
    return {**_row(start_s, end_s, text, speaker), "speaker_name": name,
            **({"person_id": person_id} if person_id else {})}


def test_renumbered_speaker_is_found_by_person_id_or_name_never_by_everyone() -> None:
    # the clip was cut when Amy was S1; a later season voices run renumbered her to S3 and gave S1 to Bob
    rows = [_named(1, 3, "Реплика Боба поверх клипа.", "S1", "Боб", "P002"),
            _named(1, 3, "Реплика Эми над клипом сейчас.", "S3", "Эми", "P001"),
            _named(9, 11, "Ещё одна реплика Боба тут.", "S1", "Боб", "P002")]
    clip = {"start": 1.0, "end": 3.0, "speaker": "S1", "name": "Amy Adams", "label_ru": "Эми"}
    assert ru_samples.russian_text(rows, {**clip, "person_id": "P001"}) == "Реплика Эми над клипом сейчас."
    assert ru_samples.russian_text(rows, clip) == "Реплика Эми над клипом сейчас."  # legacy clip: by speaker_name
    gone = {"start": 1.0, "end": 3.0, "speaker": "S7", "name": "Cy Dunn", "person_id": "P009"}
    assert ru_samples.russian_text(rows, gone) == ""  # nobody matches: no other person's rows
    stale = {"start": 1.0, "end": 3.0, "speaker": "S1", "name": "Cy Dunn", "label_ru": "Сай"}
    assert ru_samples.russian_text(rows, stale) == ""  # the old S id is someone else now
    # same display name, different person_id: must never borrow the other person's rows
    same_name_rows = [_named(1, 3, "Реплика второго Алекса.", "S2", "Alex Smith", "P002")]
    first_alex = {"start": 1.0, "end": 3.0, "speaker": "S1", "name": "Alex Smith", "person_id": "P001"}
    assert ru_samples.person_rows(same_name_rows, first_alex) == []
    assert ru_samples.russian_text(same_name_rows, first_alex) == ""
    assert ru_samples.person_rows([_row(1, 3, "Старый файл без имён.")], {"start": 1, "end": 3, "name": "Amy"})


def test_only_matches_a_person_id_and_the_index_keeps_it(tmp_path: Path) -> None:
    from unittest import mock

    refs, season = _season(tmp_path)
    data = json.loads((refs / "references.json").read_text(encoding="utf-8"))
    data[0].update(person_id="P004", speaker="S1")
    (refs / "references.json").write_text(json.dumps(data), encoding="utf-8")
    (season / "E01" / "subs.ru.json").write_text("[]", encoding="utf-8")
    ru_samples.make_samples(refs, only=["p004"], season_dir=season)
    entry = json.loads((refs / "ru_samples.json").read_text(encoding="utf-8"))["Amy"]
    assert "failed" in entry and entry["person_id"] == "P004"
    (season / "E01" / "subs.ru.json").write_text(
        json.dumps([_row(0, 6, "Это достаточно длинная русская реплика.")]), encoding="utf-8")
    with mock.patch.object(ru_samples, "run_worker", side_effect=RuntimeError("made")):
        try:
            ru_samples.make_samples(refs, only=["P004"], season_dir=season)
        except RuntimeError as error:
            assert str(error) == "made"
        else:
            raise AssertionError("--only P004 did not pick the clip")


# --- clips stitched across episodes, degraded takes, the source language ---

def test_text_of_a_stitched_clip_comes_from_the_episodes_of_its_pieces(tmp_path: Path) -> None:
    for name, rows in {
        "E01": [_named(0, 4, "Первая реплика из первой серии.", "S1", "Amy", "P1"),
                _named(0, 4, "Чужая реплика.", "S2", "Bob", "P2"),
                _named(50, 54, "Ещё одна её реплика в первой серии.", "S1", "Amy", "P1")],
        "E02": [_named(10, 14, "А это уже вторая серия.", "S7", "Amy", "P1"),
                _named(10, 14, "Тут говорит другой человек.", "S1", "Bob", "P2")],
    }.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "subs.ru.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    ref = {"name": "Amy", "person_id": "P1", "speaker": "S1", "episode": "E01", "start": 0.0, "end": 4.0,
           "piece_sources": [{"episode": "E02", "speaker": "S7", "start": 10.0, "end": 14.0},
                             {"episode": "E01", "start": 0.0, "end": 4.0},
                             {"episode": "E09", "start": 0.0, "end": 4.0}]}  # E09 is not translated: left out
    assert ru_samples.russian_text_for_ref(tmp_path, ref) == "А это уже вторая серия. Первая реплика из первой серии."
    assert ru_samples.ref_episodes(ref) == ["E01", "E02", "E09"]
    plain = {k: v for k, v in ref.items() if k != "piece_sources"}  # a plain clip: exactly russian_text
    assert ru_samples.russian_text_for_ref(tmp_path, plain) == \
        ru_samples.russian_text(json.loads((tmp_path / "E01" / "subs.ru.json").read_text(encoding="utf-8")), plain)
    # too short over the pieces: extended with the person's rows of the clip's own episode. It gave no piece, so
    # its rows are taken around the middle of the person's lines there (the clip's start / end are not trusted)
    short = {**ref, "piece_sources": [{"episode": "E02", "speaker": "S7", "start": 10.0, "end": 10.5}]}
    (tmp_path / "E02" / "subs.ru.json").write_text(json.dumps(
        [_named(10, 14, "Да.", "S7", "Amy", "P1")], ensure_ascii=False), encoding="utf-8")
    text = ru_samples.russian_text_for_ref(tmp_path, short)
    assert text == "Да. Ещё одна её реплика в первой серии." and "Чужая" not in text
    assert ru_samples.russian_text_for_ref(tmp_path, {**ref, "episode": "E09", "piece_sources": []}) == ""


def test_a_stitched_clip_is_of_this_season_when_any_of_its_episodes_is(tmp_path: Path) -> None:
    from unittest import mock

    refs, season = _season(tmp_path)
    ref = {"name": "Amy", "wav": "Amy.wav", "episode": "S51E01", "start": 0.0, "end": 6.0,
           "piece_sources": [{"episode": "E01", "start": 0.0, "end": 6.0}]}
    (refs / "references.json").write_text(json.dumps([ref]), encoding="utf-8")
    with mock.patch.object(ru_samples, "run_worker", side_effect=RuntimeError("reached the worker")) as worker:
        try:
            ru_samples.make_samples(refs, season_dir=season)
        except RuntimeError:
            pass
    assert worker.call_args.args[0][0]["text"] == "Это достаточно длинная русская реплика."
    assert not (refs / "ru_samples.json").exists()  # not remembered as a clip from another season
    (season / "E01" / "subs.ru.json").unlink()  # not translated yet: skipped, nothing remembered
    with mock.patch.object(ru_samples, "run_worker", side_effect=AssertionError("must not run")):
        ru_samples.make_samples(refs, season_dir=season)
    assert not (refs / "ru_samples.json").exists()


def test_clip_id_follows_the_clean_centroid_and_a_non_english_source(tmp_path: Path) -> None:
    wav = tmp_path / "Amy.wav"
    wav.write_bytes(b"english")
    ref = {"episode": "E01", "start": 1.0, "end": 6.0}
    plain = ru_samples.clip_id(wav, ref)
    assert set(plain) == {"episode", "start", "end", "sha"}  # as before: old index entries stay current
    assert ru_samples.clip_id(wav, {**ref, "centroid_sha1": None}) == plain
    assert ru_samples.clip_id(wav, ref, "en") == plain
    assert ru_samples.clip_id(wav, {**ref, "centroid_sha1": "abc123"}) == {**plain, "centroid_sha1": "abc123"}
    assert ru_samples.clip_id(wav, ref, "ja") == {**plain, "source_lang": "ja"}


def test_score_take_leaves_the_tempo_out_for_a_non_english_source(tmp_path: Path) -> None:
    import soundfile as sf
    from unittest import mock

    from stt.ref_quality import measure_speech_manner

    rate = ru_samples.RATE
    embed = type("Embed", (), {"batch": staticmethod(lambda windows: np.ones((len(windows), 4)))})()
    recognizer = lambda audio, rate: ("привет", [("привет", 0.1, 0.6)])  # noqa: E731
    sf.write(str(tmp_path / "take.wav"), np.concatenate([_voiced(4.0, 132.0, rate), np.zeros(rate, np.float32)]), rate)
    english = {**measure_speech_manner(_voiced(4.0, 130.0, 16_000), 16_000), "syllables_per_sec": 9.0}
    ratios: list[float | None] = []
    real = ru_samples.manner_similarity

    def spy(ref: dict[str, Any], cand: dict[str, Any], tempo_ratio: float | None = 1.0) -> float:
        ratios.append(tempo_ratio)
        return real(ref, cand, tempo_ratio)

    with mock.patch.object(ru_samples, "manner_similarity", side_effect=spy):
        args = (tmp_path / "take.wav", "Привет", recognizer, embed, np.ones(4) / 2, english)
        as_english = ru_samples.score_take(*args)
        as_japanese = ru_samples.score_take(*args, source_lang="ja")
    assert ratios == [ru_samples.RU_TEMPO_RATIO, None]
    assert as_english is not None and as_japanese is not None
    # 9 syllables a second in the clip against one word in 4 s: a tempo mismatch only when the clip is English
    assert as_japanese["manner_similarity"] > as_english["manner_similarity"]


def test_degraded_reasons_name_what_is_wrong_with_a_take() -> None:
    assert ru_samples.degraded_reasons(_take(0.01, 5.0, 0.6)) == []
    assert ru_samples.degraded_reasons(_take(0.2, 5.0, 0.6)) == ["high_cer"]
    assert ru_samples.degraded_reasons(_take(0.01, 2.0, 0.6)) == ["too_short"]
    assert ru_samples.degraded_reasons({**_take(0.01, 20.0, 0.6), "audio_flags": ["click", "tail_noise"]}) == \
        ["too_long", "audio:click", "audio:tail_noise"]


def test_make_samples_marks_a_fallback_take_as_degraded(tmp_path: Path) -> None:
    from unittest import mock

    import soundfile as sf

    def made(take: dict[str, Any], **extra: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        refs, season = _season(folder)
        seen: dict[str, Any] = {}

        def worker(items: list[dict[str, Any]], tmp: Path) -> list[dict[str, Any]]:
            for item in items:
                sf.write(item["out_wav"], np.zeros(24000, dtype=np.float32), 24000)
            return [{"out_wav": item["out_wav"]} for item in items]

        def score(path: Path, text: str, recognizer: Any, embed: Any, reference_print: np.ndarray,
                  en_manner: dict[str, float] | None = None, **options: Any) -> dict[str, Any]:
            seen.update(options)
            return {"similarity": 0.6, "cut_s": 0.0, "audio": np.full(24000, 0.1, dtype=np.float32), **take}

        embed = type("Embed", (), {"batch": staticmethod(lambda windows: np.ones((len(windows), 4)))})()
        with mock.patch.object(ru_samples, "run_worker", side_effect=worker), \
                mock.patch.object(ru_samples, "score_take", side_effect=score), \
                mock.patch.object(ru_samples, "_read_mono", side_effect=lambda p, rate: np.full(rate, 0.1, np.float32)), \
                mock.patch("voiceover.speech_check.Recognizer"), \
                mock.patch("stt.refine_speakers.make_embedder", return_value=embed):
            index = ru_samples.make_samples(refs, takes=1, season_dir=season, **extra)
        assert (refs / "Amy.ru.wav").is_file()  # a degraded take is still the person's sample
        assert json.loads((refs / "ru_samples.json").read_text(encoding="utf-8")) == index
        return index["Amy"], seen

    clean, options = made({"cer": 0.01, "speech_s": 5.0, "audio_flags": []})
    assert "degraded" not in clean and "source_lang" not in clean["clip"] and options == {}
    errors, _ = made({"cer": 0.08, "speech_s": 5.0})  # borderline: inside the hard floor, kept as degraded
    assert errors["degraded"] is True and errors["degraded_reasons"] == ["high_cer"]
    noisy, options = made({"cer": 0.01, "speech_s": 5.0, "audio_flags": ["tail_noise"]}, source_lang="ja")
    assert noisy["degraded"] is True and noisy["degraded_reasons"] == ["audio:tail_noise"]
    assert noisy["clip"]["source_lang"] == "ja" and options == {"source_lang": "ja"}


def test_the_source_language_reaches_the_samples_only_when_it_is_not_english(tmp_path: Path) -> None:
    from unittest import mock

    from stt.shows import ShowProfile

    (tmp_path / "xvoice_env" / "bin").mkdir(parents=True)
    (tmp_path / "xvoice_env" / "bin" / "python").write_text("")

    def argv(profile: ShowProfile | None) -> list[str]:
        episode = _episode(tmp_path)
        episode.config = {"voiceover": {"engines": {"f5": {"reference_language": "ru"}}}}
        if profile is not None:
            episode.profile = profile
        episode.out = tmp_path / "ep"
        episode.out.mkdir(exist_ok=True)
        (episode.out / "speakers.json").write_text("[]", encoding="utf-8")
        with mock.patch("stt.run.REPO_ROOT", tmp_path), mock.patch.object(Episode, "_module") as module:
            episode._speaker_voices()
        return list(module.call_args.args[2])

    references = str(_episode(tmp_path).references)
    assert argv(None) == [references]  # the default profile is English: the bare call, as before
    assert argv(ShowProfile(source_lang="en")) == [references]
    assert argv(ShowProfile(source_lang="ja")) == [references, "--source-lang", "ja"]


def test_own_voices_get_the_source_language_only_when_it_is_not_english(tmp_path: Path) -> None:
    from unittest import mock

    from stt.shows import ShowProfile

    def options(lang: str) -> dict[str, Any]:
        episode = _episode(tmp_path)
        episode.config = {"voiceover": {"engines": {"f5": {"own_voice": {"enabled": True}}}}}
        episode.profile = ShowProfile(source_lang=lang)
        episode.out = tmp_path / "ep"
        with mock.patch("stt.own_voice.build_voices", return_value={}) as build:
            assert episode._own_voice_mapping({"S1": "male"}) == {}
        return {k: v for k, v in build.call_args.kwargs.items() if k != "reasons"}

    assert options("en") == {} and options("ja") == {"source_lang": "ja"}
    assert options("EN") == {} and options(" JA ") == {"source_lang": "ja"}  # a profile built by hand, any case


# --- review fixes: partly translated stitched clips, the clean centroid of the season's bank, the language's case ---

class _Pipeline:
    """``make_samples`` with X-Voice, the recognizer and the embedder faked; keeps what the scoring was given."""

    def __init__(self) -> None:
        self.texts: list[str] = []  # the text of every X-Voice run
        self.prints: list[np.ndarray] = []  # the voice every take was compared with
        self.options: list[dict[str, Any]] = []

    def run(self, refs: Path, season: Path, **extra: Any) -> dict[str, Any]:
        from unittest import mock

        import soundfile as sf

        def worker(items: list[dict[str, Any]], tmp: Path) -> list[dict[str, Any]]:
            self.texts.extend(item["text"] for item in items)
            for item in items:
                sf.write(item["out_wav"], np.zeros(24000, dtype=np.float32), 24000)
            return [{"out_wav": item["out_wav"]} for item in items]

        def score(path: Path, text: str, recognizer: Any, embed: Any, reference_print: np.ndarray,
                  en_manner: dict[str, float] | None = None, **options: Any) -> dict[str, Any]:
            self.prints.append(np.asarray(reference_print, dtype=np.float64))
            self.options.append(options)
            return {"cer": 0.01, "speech_s": 5.0, "similarity": 0.6, "cut_s": 0.0, "audio_flags": [],
                    "audio": np.full(24000, 0.1, dtype=np.float32)}

        embed = type("Embed", (), {"batch": staticmethod(lambda windows: np.ones((len(windows), 4)))})()
        with mock.patch.object(ru_samples, "run_worker", side_effect=worker), \
                mock.patch.object(ru_samples, "score_take", side_effect=score), \
                mock.patch.object(ru_samples, "_read_mono", side_effect=lambda p, rate: np.full(rate, 0.1, np.float32)), \
                mock.patch("voiceover.speech_check.Recognizer"), \
                mock.patch("stt.refine_speakers.make_embedder", return_value=embed):
            return ru_samples.make_samples(refs, takes=1, season_dir=season, **extra)


def _stitched_season(tmp_path: Path, first: list[dict[str, Any]]) -> tuple[Path, Path]:
    """A season whose only clip is stitched from E01 (translated: ``first``) and E02 (a folder without a translation)."""
    refs, season = _season(tmp_path)
    (season / "E01" / "subs.ru.json").write_text(json.dumps(first, ensure_ascii=False), encoding="utf-8")
    (season / "E02").mkdir()
    ref = {"name": "Amy", "person_id": "P1", "wav": "Amy.wav", "episode": "E01", "start": 0.0, "end": 6.0,
           "piece_sources": [{"episode": "E01", "speaker": "S1", "start": 0.0, "end": 6.0},
                             {"episode": "E02", "speaker": "S4", "start": 10.0, "end": 14.0}]}
    (refs / "references.json").write_text(json.dumps([ref]), encoding="utf-8")
    return refs, season


def _translate_second(season: Path) -> None:
    (season / "E02" / "subs.ru.json").write_text(json.dumps(
        [_named(10, 14, "А это её реплика из второй серии.", "S4", "Amy", "P1")], ensure_ascii=False), encoding="utf-8")


def test_a_stitched_clip_without_text_waits_for_the_other_episodes_translation(tmp_path: Path) -> None:
    # E01 is translated but has none of Amy's rows; E02 is not translated yet
    refs, season = _stitched_season(tmp_path, [_named(0, 6, "Реплика совсем другого человека.", "S1", "Bob", "P2")])
    pipeline = _Pipeline()
    pipeline.run(refs, season)
    assert pipeline.texts == [] and not (refs / "ru_samples.json").exists()  # skipped, not remembered as failed
    _translate_second(season)
    index = pipeline.run(refs, season)
    assert pipeline.texts == ["А это её реплика из второй серии."] and (refs / "Amy.ru.wav").is_file()
    assert "failed" not in index["Amy"] and index["Amy"]["clip"]["text_episodes"] == ["E01", "E02"]
    # every episode translated and still no text: now it is a failure worth remembering
    for name in ("E01", "E02"):
        (season / name / "subs.ru.json").write_text("[]", encoding="utf-8")
    (refs / "Amy.wav").write_bytes(b"another clip")
    assert "no Russian rows" in pipeline.run(refs, season)["Amy"]["failed"]


def test_a_stitched_clips_sample_is_made_again_when_another_episode_is_translated(tmp_path: Path) -> None:
    refs, season = _stitched_season(tmp_path, [_named(0, 6, "Это достаточно длинная русская реплика.", "S1", "Amy", "P1")])
    pipeline = _Pipeline()
    index = pipeline.run(refs, season)
    assert pipeline.texts == ["Это достаточно длинная русская реплика."]
    assert index["Amy"]["clip"]["text_episodes"] == ["E01"]
    pipeline.run(refs, season)
    assert len(pipeline.texts) == 1  # nothing new: kept
    _translate_second(season)
    index = pipeline.run(refs, season)
    assert pipeline.texts[1:] == ["Это достаточно длинная русская реплика. А это её реплика из второй серии."]
    assert index["Amy"]["text"] == pipeline.texts[-1] and index["Amy"]["clip"]["text_episodes"] == ["E01", "E02"]
    pipeline.run(refs, season)
    assert len(pipeline.texts) == 2
    # a plain clip's identity does not change: no "text_episodes", with or without the season folder
    plain = {"episode": "E01", "start": 0.0, "end": 6.0}
    assert ru_samples.clip_id(refs / "Amy.wav", plain, "en", season) == ru_samples.clip_id(refs / "Amy.wav", plain)
    assert ru_samples.translated_episodes(season, {"episode": "E01", "piece_sources": [{"episode": "E02"},
                                                                                       {"episode": "E07"}]}) == ["E01", "E02"]


def test_a_short_stitched_text_is_extended_in_place_and_without_a_translated_own_episode(tmp_path: Path) -> None:
    for name, rows in {
        "E01": [_named(0, 2, "Да.", "S1", "Amy", "P1"), _named(3, 6, "Сразу после этого она говорит ещё.", "S1", "Amy", "P1"),
                _named(3, 6, "Чужая реплика.", "S2", "Bob", "P2")],
        "E02": [_named(10, 12, "Нет.", "S7", "Amy", "P1"), _named(13, 16, "И ещё немного слов во второй серии.", "S7", "Amy", "P1"),
                _named(13, 16, "Здесь говорит Боб.", "S1", "Bob", "P2")],
    }.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "subs.ru.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    ref = {"name": "Amy", "person_id": "P1", "speaker": "S1", "episode": "E01", "start": 0.0, "end": 2.0,
           "piece_sources": [{"episode": "E01", "start": 0.0, "end": 2.0},
                             {"episode": "E02", "speaker": "S7", "start": 10.0, "end": 12.0}]}
    # "Да. Нет." is too short: the clip's own episode is extended where its piece stood, E02's piece stays after it
    assert ru_samples.russian_text_for_ref(tmp_path, ref) == "Да. Сразу после этого она говорит ещё. Нет."
    swapped = {**ref, "piece_sources": ref["piece_sources"][::-1]}
    assert ru_samples.russian_text_for_ref(tmp_path, swapped) == "Нет. Да. Сразу после этого она говорит ещё."
    # the clip's own episode is not translated: the first translated episode of the pieces is extended instead
    # (its speaker id there is the piece's S7, not the clip's S1, who is Bob in E02)
    away = {**ref, "episode": "E09", "start": 500.0, "end": 502.0,
            "piece_sources": [{"episode": "E09", "start": 500.0, "end": 502.0},
                              {"episode": "E02", "speaker": "S7", "start": 10.0, "end": 12.0}]}
    text = ru_samples.russian_text_for_ref(tmp_path, away)
    assert text == "Нет. И ещё немного слов во второй серии." and syllables(text) >= ru_samples.MIN_SYLLABLES
    legacy = {k: v for k, v in away.items() if k != "person_id"}  # found by the name, never by the clip's S1
    assert "Боб" not in ru_samples.russian_text_for_ref(tmp_path, legacy)


def _bank(path: Path, prints: list[dict[str, Any]]) -> None:
    from stt.voice_bank import SCHEMA

    path.write_text(json.dumps({"schema": SCHEMA, "prints": prints, "conflicts": []}), encoding="utf-8")


def test_takes_are_compared_with_the_clean_centroid_of_the_seasons_bank(tmp_path: Path) -> None:
    def compared(prints: list[dict[str, Any]] | None, broken: bool = False) -> np.ndarray:
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        refs, season = _season(folder)
        if prints is not None:
            _bank(folder / "S.voices.json", prints)
        if broken:
            (folder / "S.voices.json").write_text("{not json", encoding="utf-8")
        pipeline = _Pipeline()
        pipeline.run(refs, season)
        assert len(pipeline.prints) == 1
        return pipeline.prints[0]

    def one(vector: list[float], episode: str, name: str = "Amy", model: str | None = "resnet293-ft") -> dict[str, Any]:
        return {"name": name, "episode": episode, "speaker": "S1", "embedding": vector, "speech_s": 30.0,
                **({"embedding_model": model} if model else {})}

    clip = np.full(4, 0.5)  # the fake embedder: the English clip's own print
    assert np.allclose(compared(None), clip)  # no bank beside the folder: the clip, as before
    amy = [one([0.0, 3.0, 0.0, 0.0], "E01"), one([0.0, 2.0, 0.2, 0.0], "E02"), one([5.0, 0.0, 0.0, 0.0], "E01", "Bob")]
    voice = compared(amy)
    assert abs(np.linalg.norm(voice) - 1.0) < 1e-9 and voice[1] > 0.99 and voice[0] == 0.0  # Amy's prints, not Bob's
    assert not np.allclose(voice, clip)
    assert np.allclose(compared([one([0.0, 1.0, 0.0, 0.0], "E01", model=None)]), clip)  # pyannote prints: another space
    assert np.allclose(compared([one([0.0, 1.0, 0.0, 0.0], "E01", "Bob")]), clip)  # nobody of this name
    assert np.allclose(compared(None, broken=True), clip)  # an unreadable bank does not stop the samples
    assert ru_samples.season_bank(tmp_path / "plain_folder") is None  # not a "<Season>.references" folder


def test_the_source_language_is_compared_in_lower_case(tmp_path: Path) -> None:
    from unittest import mock

    wav = tmp_path / "Amy.wav"
    wav.write_bytes(b"english")
    ref = {"episode": "E01", "start": 1.0, "end": 6.0}
    assert ru_samples.clip_id(wav, ref, "EN") == ru_samples.clip_id(wav, ref) == ru_samples.clip_id(wav, ref, " en ")
    assert ru_samples.clip_id(wav, ref, "JA") == ru_samples.clip_id(wav, ref, "ja")
    assert ru_samples.clip_id(wav, ref, " Ja ")["source_lang"] == "ja"
    refs, season = _season(tmp_path)
    english, japanese = _Pipeline(), _Pipeline()
    index = english.run(refs, season, source_lang="EN")
    assert english.options == [{}] and "source_lang" not in index["Amy"]["clip"]  # as the bare English call
    english.run(refs, season, source_lang="en")
    assert len(english.options) == 1  # the same language: the sample is current
    index = japanese.run(refs, season, source_lang="JA")
    assert japanese.options == [{"source_lang": "ja"}] and index["Amy"]["clip"]["source_lang"] == "ja"
    japanese.run(refs, season, source_lang="ja")
    assert len(japanese.options) == 1
    with mock.patch.object(ru_samples, "make_samples") as make:
        ru_samples.main([str(refs), "--source-lang", "JA"])
        ru_samples.main([str(refs), "--source-lang", "EN"])
    assert [call.args[-1] for call in make.call_args_list] == ["ja", "en"]


def test_score_take_takes_the_language_in_any_case(tmp_path: Path) -> None:
    import soundfile as sf
    from unittest import mock

    rate = ru_samples.RATE
    embed = type("Embed", (), {"batch": staticmethod(lambda windows: np.ones((len(windows), 4)))})()
    recognizer = lambda audio, rate: ("привет", [("привет", 0.1, 0.6)])  # noqa: E731
    sf.write(str(tmp_path / "take.wav"), np.concatenate([_voiced(4.0, 132.0, rate), np.zeros(rate, np.float32)]), rate)
    ratios: list[float | None] = []

    def spy(ref: dict[str, Any], cand: dict[str, Any], tempo_ratio: float | None = 1.0) -> float:
        ratios.append(tempo_ratio)
        return 0.5

    with mock.patch.object(ru_samples, "manner_similarity", side_effect=spy):
        for lang in ("EN", " en ", "JA", "ja"):
            assert ru_samples.score_take(tmp_path / "take.wav", "Привет", recognizer, embed, np.ones(4) / 2,
                                         {"f0_median_hz": 130.0}, source_lang=lang) is not None
    assert ratios == [ru_samples.RU_TEMPO_RATIO, ru_samples.RU_TEMPO_RATIO, None, None]


# --- wave 4: the hard quality floor ---

def test_select_take_never_picks_a_take_under_the_hard_floor() -> None:
    good = _take(0.02, 5.0, 0.6, 9)
    for bad in (_take(0.0, 5.0, 0.34, 0),  # another voice (S20E02 S15 had 0.298)
                _take(0.16, 5.0, 0.9, 1),  # garbled / hallucinated
                _take(0.0, 0.9, 0.9, 2),  # collapsed
                _take(0.0, 12.5, 0.9, 3),  # looping
                _take(float("nan"), 5.0, 0.9, 4), _take(0.0, 5.0, float("inf"), 5), _take(0.0, float("nan"), 0.9, 6)):
        assert ru_samples.select_take([bad]) is None, bad
        assert ru_samples.select_take([bad, good])["take"] == 9  # type: ignore[index]
    assert ru_samples.select_take([_take(0.0, 5.0, 0.34, 0)], min_similarity=None)["take"] == 0  # type: ignore[index]
    assert ru_samples.select_take([_take(0.16, 5.0, 0.9, 1)], max_cer=None)["take"] == 1  # type: ignore[index]
    # the bounds themselves pass
    edge = _take(ru_samples.HARD_MAX_CER, ru_samples.HARD_MIN_SPEECH_S, ru_samples.MIN_SIMILARITY, 7)
    assert ru_samples.select_take([edge])["take"] == 7  # type: ignore[index]


def test_take_floor_failures_name_every_breach_and_bad_values() -> None:
    assert ru_samples.take_floor_failures(_take(0.01, 5.0, 0.6)) == []
    assert ru_samples.take_floor_failures(_take(0.3, 0.5, 0.2)) == ["low_similarity", "high_cer", "too_short"]
    assert ru_samples.take_floor_failures(_take(0.01, 15.0, 0.6)) == ["too_long"]
    assert ru_samples.take_floor_failures({"cer": float("inf"), "speech_s": "x", "similarity": True}) == \
        ["invalid_similarity", "invalid_cer", "invalid_speech_s"]
    assert ru_samples.take_floor_failures({"cer": 0.0}) == ["missing_similarity", "missing_speech_s"]
    # a cached entry of an older version: only the scores it has are checked
    assert ru_samples.passes_floor({"text": "x"}, require_metrics=False)
    assert ru_samples.passes_floor({"cer": 0.01}, require_metrics=False)
    assert not ru_samples.passes_floor({"similarity": 0.298}, require_metrics=False)
    assert not ru_samples.passes_floor({"similarity": float("nan")}, require_metrics=False)
    assert ru_samples.passes_floor({"similarity": 0.298}, min_similarity=0.2, require_metrics=False)


def test_degraded_reasons_add_low_similarity_only_under_the_given_floor() -> None:
    assert ru_samples.degraded_reasons(_take(0.01, 5.0, 0.3)) == ["low_similarity"]
    assert ru_samples.degraded_reasons(_take(0.01, 5.0, 0.3), min_similarity=0.2) == []
    assert ru_samples.degraded_reasons(_take(0.01, 5.0, 0.3), min_similarity=None) == []


def test_short_clean_takes_inside_the_floor_are_ranked_like_clean_ones() -> None:
    """A short prompt gives 1.7-3.4 s takes: outside the clean gates but inside the floor, ranked as usual."""
    flagged = {**_take(0.0, 2.0, 0.9, 0), "audio_flags": ["tail_noise"], "manner_similarity": 1.0}
    plain = {**_take(0.0, 2.0, 0.66, 1), "audio_flags": [], "manner_similarity": 0.2}
    spoken = {**_take(0.03, 2.0, 0.65, 2), "audio_flags": [], "manner_similarity": 0.9}
    garbled = {**_take(0.1, 6.0, 0.95, 3), "audio_flags": []}  # inside the floor but over MAX_CER
    assert ru_samples.select_take([flagged, plain, spoken, garbled])["take"] == 2  # type: ignore[index]
    assert ru_samples.select_take([flagged, garbled])["take"] == 0  # type: ignore[index]
    # all over MAX_CER: the fewest errors, then a take without defects, then the most similar
    worse = [{**_take(0.1, 5.0, 0.9, 0), "audio_flags": ["click"]}, {**_take(0.1, 5.0, 0.5, 1), "audio_flags": []},
             _take(0.12, 5.0, 0.99, 2)]
    assert ru_samples.select_take(worse)["take"] == 1  # type: ignore[index]


def test_floor_failure_reason_names_the_best_rejected_take() -> None:
    assert ru_samples.floor_failure_reason([]) == "no usable take"
    reason = ru_samples.floor_failure_reason([_take(0.3, 4.1, 0.1), _take(0.02, 4.1, 0.28)])
    assert reason == "no take met quality floor (best similarity=0.28, cer=0.02, speech_s=4.1: low_similarity)"
    assert ru_samples.rejected_stats(None) == {}
    assert ru_samples.rejected_stats(_take(0.02, 4.1, 0.28)) == {
        "best_similarity": 0.28, "best_cer": 0.02, "best_speech_s": 4.1, "floor_failures": ["low_similarity"]}


def test_a_stale_sample_under_the_floor_is_made_again_and_a_rejection_is_remembered(tmp_path: Path) -> None:
    """A kept sample with similarity 0.298 is not reused; when no take passes the floor the old files go away,
    the failure is remembered with its scores and a rerun does not run X-Voice again."""
    from unittest import mock

    import soundfile as sf

    refs, season = _season(tmp_path)
    ref = json.loads((refs / "references.json").read_text(encoding="utf-8"))[0]
    clip = ru_samples.clip_id(refs / "Amy.wav", ref, "en", season)
    (refs / "Amy.ru.wav").write_bytes(b"ru")
    (refs / "Amy.ru.txt").write_text("старый текст\n", encoding="utf-8")
    (refs / "ru_samples.json").write_text(json.dumps(
        {"Amy": {"text": "x", "clip": clip, "similarity": 0.298, "cer": 0.02, "speech_s": 4.0}}), encoding="utf-8")
    runs: list[int] = []

    def worker(items: list[dict[str, Any]], tmp: Path) -> list[dict[str, Any]]:
        runs.append(len(items))
        for item in items:
            sf.write(item["out_wav"], np.zeros(24000, dtype=np.float32), 24000)
        return [{"out_wav": item["out_wav"]} for item in items]

    def score(path: Path, text: str, recognizer: Any, embed: Any, reference_print: np.ndarray,
              en_manner: dict[str, float] | None = None, **options: Any) -> dict[str, Any]:
        return {"cer": 0.3, "speech_s": 5.0, "similarity": 0.25, "cut_s": 0.0, "audio_flags": [],
                "audio": np.full(24000, 0.1, dtype=np.float32)}

    embed = type("Embed", (), {"batch": staticmethod(lambda windows: np.ones((len(windows), 4)))})()
    with mock.patch.object(ru_samples, "run_worker", side_effect=worker), \
            mock.patch.object(ru_samples, "score_take", side_effect=score), \
            mock.patch.object(ru_samples, "_read_mono", side_effect=lambda p, rate: np.full(rate, 0.1, np.float32)), \
            mock.patch("voiceover.speech_check.Recognizer"), \
            mock.patch("stt.refine_speakers.make_embedder", return_value=embed):
        index = ru_samples.make_samples(refs, takes=2, season_dir=season)
        assert runs == [2]  # the stale sample was not reused
        entry = index["Amy"]
        assert entry["failed"].startswith("no take met quality floor (best similarity=0.25, cer=0.30")
        assert entry["floor_version"] == ru_samples.FLOOR_VERSION and entry["takes"] == 2
        assert entry["best_similarity"] == 0.25 and entry["floor_failures"] == ["low_similarity", "high_cer"]
        assert not (refs / "Amy.ru.wav").exists() and not (refs / "Amy.ru.txt").exists()
        ru_samples.make_samples(refs, takes=2, season_dir=season)
        assert runs == [2]  # remembered: not tried again
        stored = json.loads((refs / "ru_samples.json").read_text(encoding="utf-8"))
        stored["Amy"]["floor_version"] = ru_samples.FLOOR_VERSION - 1  # failed under another floor
        (refs / "ru_samples.json").write_text(json.dumps(stored), encoding="utf-8")
        ru_samples.make_samples(refs, takes=2, season_dir=season)
        assert runs == [2, 2]


def test_a_kept_sample_over_the_floor_or_without_scores_is_reused(tmp_path: Path) -> None:
    from unittest import mock

    refs, season = _season(tmp_path)
    ref = json.loads((refs / "references.json").read_text(encoding="utf-8"))[0]
    clip = ru_samples.clip_id(refs / "Amy.wav", ref, "en", season)
    (refs / "Amy.ru.wav").write_bytes(b"ru")
    with mock.patch.object(ru_samples, "run_worker", side_effect=AssertionError("must not run")):
        for entry in ({"text": "x", "clip": clip, "similarity": 0.524, "cer": 0.013, "speech_s": 3.78},
                      {"text": "x", "clip": clip}):
            (refs / "ru_samples.json").write_text(json.dumps({"Amy": entry}), encoding="utf-8")
            ru_samples.make_samples(refs, season_dir=season)


def test_below_floor_and_failed_sample_files_are_unlinked_before_early_returns(tmp_path: Path) -> None:
    """Regression (Sol Must-Fix #2 & Neon Must-Fix #3): invalid .ru.wav/.ru.txt are removed even when skipped early."""
    from unittest import mock

    refs, season = _season(tmp_path)
    ref = json.loads((refs / "references.json").read_text(encoding="utf-8"))[0]
    clip = ru_samples.clip_id(refs / "Amy.wav", ref, "en", season)
    # Case 1: cached below-floor sample, but subs.ru.json is missing -> files must still be unlinked
    (season / ref["episode"] / "subs.ru.json").unlink()
    (refs / "Amy.ru.wav").write_bytes(b"bad")
    (refs / "Amy.ru.txt").write_text("bad\n", encoding="utf-8")
    (refs / "ru_samples.json").write_text(json.dumps(
        {"Amy": {"text": "x", "clip": clip, "similarity": 0.25, "cer": 0.01, "speech_s": 4.0}}), encoding="utf-8")
    with mock.patch.object(ru_samples, "run_worker", side_effect=AssertionError("must not run")):
        ru_samples.make_samples(refs, season_dir=season)
    assert not (refs / "Amy.ru.wav").exists() and not (refs / "Amy.ru.txt").exists()

    # Case 2: cached failed entry with stray .ru.wav left on disk -> unlinked on skip
    (refs / "Amy.ru.wav").write_bytes(b"stray")
    (refs / "Amy.ru.txt").write_text("stray\n", encoding="utf-8")
    (refs / "ru_samples.json").write_text(json.dumps(
        {"Amy": {"failed": "below floor", "clip": clip, "floor_version": ru_samples.FLOOR_VERSION}}), encoding="utf-8")
    with mock.patch.object(ru_samples, "run_worker", side_effect=AssertionError("must not run")):
        ru_samples.make_samples(refs, season_dir=season)
    assert not (refs / "Amy.ru.wav").exists() and not (refs / "Amy.ru.txt").exists()


def test_best_rejected_nan_cer_and_string_metrics_handled_safely() -> None:
    """Regression (Neon Should-Fix #4 & Minor): NaN cer loses to finite cer; numeric strings are rejected cleanly."""
    nan_cer = {"take": 0, "similarity": 0.30, "cer": float("nan"), "speech_s": 5.0}
    finite_cer = {"take": 1, "similarity": 0.30, "cer": 0.02, "speech_s": 5.0}
    assert ru_samples.best_rejected([nan_cer, finite_cer])["take"] == 1  # type: ignore[index]
    str_take = {"take": 0, "similarity": "0.8", "cer": "0.01", "speech_s": "5.0"}
    assert ru_samples.take_floor_failures(str_take) == ["invalid_similarity", "invalid_cer", "invalid_speech_s"]
    assert ru_samples.select_take([str_take]) is None
    assert ru_samples.rejected_stats(_take(0.02, 4.1, 0.40), min_similarity=0.50)["floor_failures"] == [
        "low_similarity"]
