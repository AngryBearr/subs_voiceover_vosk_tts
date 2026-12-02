"""Speech check: text normalisation, error rate, word differences and flags."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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


def _cache_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, texts: list[str]) -> list[int]:
    """Clips a.wav, b.wav, ... with ``texts``; a fake ASR that counts how often it is loaded and called."""
    from voiceover import speech_check

    calls = [0, 0]  # [loads, clips heard]
    clips = []
    for n, text in enumerate(texts):
        name = f"{chr(97 + n)}.wav"
        sf.write(str(tmp_path / name), np.full(16_000, 0.01 * (n + 1), dtype=np.float32), 16_000)
        clips.append({"unit_id": f"u{n}", "start_ms": n * 1000, "tempo": 1.0, "tts_text": text, "path": name,
                      "voice": None})

    def recognizer(device: str) -> Any:
        calls[0] += 1

        def hear(audio: np.ndarray, rate: int) -> tuple[str, list[tuple[str, float, float]]]:
            calls[1] += 1
            return "да", _words("да")

        return hear

    monkeypatch.setattr(speech_check, "final_clips", lambda run_dir: [dict(c) for c in clips])
    monkeypatch.setattr(speech_check, "Recognizer", recognizer)
    return calls


def test_check_run_reuses_unchanged_clips_and_skips_the_asr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from voiceover import speech_check

    calls = _cache_setup(tmp_path, monkeypatch, ["д+а", "н+ет"])
    first = speech_check.check_run(tmp_path, tmp_path, "cpu")
    assert calls == [1, 2] and first["summary"]["cached_clips"] == 0
    assert all(len(c["clip_sha"]) == 16 for c in first["clips"])
    (tmp_path / "speech_check.json").write_text(json.dumps(first, ensure_ascii=False), encoding="utf-8")
    again = speech_check.check_run(tmp_path, tmp_path, "cpu")
    assert calls == [1, 2]  # nothing changed: the ASR is not even loaded
    assert again["summary"]["cached_clips"] == 2 and again["clips"] == first["clips"]
    sf.write(str(tmp_path / "b.wav"), np.full(16_000, 0.5, dtype=np.float32), 16_000)  # one clip re-voiced
    changed = speech_check.check_run(tmp_path, tmp_path, "cpu")
    assert calls == [2, 3] and changed["summary"]["cached_clips"] == 1
    assert changed["clips"][1]["clip_sha"] != first["clips"][1]["clip_sha"]
    speech_check.check_run(tmp_path, tmp_path, "cpu", force=True)
    assert calls == [3, 5]  # --force: every clip heard again


def test_check_run_ignores_another_schema_and_uses_inline_checks(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from voiceover import speech_check

    calls = _cache_setup(tmp_path, monkeypatch, ["д+а"])
    first = speech_check.check_run(tmp_path, tmp_path, "cpu")
    (tmp_path / "speech_check.json").write_text(json.dumps({**first, "asr": "another"}), encoding="utf-8")
    speech_check.check_run(tmp_path, tmp_path, "cpu")
    assert calls == [2, 2]  # results of another ASR are not reused
    inline = {k: first["clips"][0][k] for k in speech_check.CHECK_FIELDS}
    sha = first["clips"][0]["clip_sha"]
    stamp = {"asr": speech_check.ASR_NAME, "check_version": speech_check.CHECK_VERSION}

    def with_inline(check: dict[str, Any]) -> None:
        monkeypatch.setattr(speech_check, "final_clips", lambda run_dir: [{
            "unit_id": "u0", "start_ms": 0, "tempo": 1.0, "tts_text": "д+а", "path": "a.wav", "voice": None,
            "inline_check": check}])

    (tmp_path / "speech_check.json").unlink()
    with_inline({**inline, "tts_text": "д+а", "clip_sha": sha, **stamp})
    result = speech_check.check_run(tmp_path, tmp_path, "cpu")
    assert calls == [2, 2] and result["summary"]["cached_clips"] == 1
    assert "inline_check" not in result["clips"][0]
    # without an explicit clip_sha of this clip, or of another ASR / older rules, the engine's check is not trusted
    for check in ({**inline, **stamp}, {**inline, "clip_sha": "0" * 16, **stamp},
                  {**inline, "clip_sha": sha, "asr": "other", "check_version": speech_check.CHECK_VERSION},
                  {**inline, "clip_sha": sha, "asr": speech_check.ASR_NAME, "check_version": 1}):
        with_inline(check)
        assert speech_check.check_run(tmp_path, tmp_path, "cpu")["summary"]["cached_clips"] == 0
    assert calls[1] == 6


def test_check_run_ignores_another_check_version_and_broken_entries(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from voiceover import speech_check

    calls = _cache_setup(tmp_path, monkeypatch, ["д+а", "н+ет"])
    first = speech_check.check_run(tmp_path, tmp_path, "cpu")
    assert first["check_version"] == speech_check.CHECK_VERSION
    path = tmp_path / "speech_check.json"
    path.write_text(json.dumps({**first, "check_version": 1}), encoding="utf-8")
    speech_check.check_run(tmp_path, tmp_path, "cpu")
    assert calls[1] == 4  # results of older rules are heard again
    for clips in ({"a": 1}, "text", [["list"], {**first["clips"][0], "clip_sha": ["x"]},
                                     {**first["clips"][1], "clip_sha": {"x": 1}}]):
        path.write_text(json.dumps({**first, "clips": clips}), encoding="utf-8")
        assert speech_check.check_run(tmp_path, tmp_path, "cpu")["summary"]["cached_clips"] == 0  # no TypeError
    broken = [{**first["clips"][0], "cer": True}, {**first["clips"][1], "flags": "pronunciation"}]
    path.write_text(json.dumps({**first, "clips": broken}), encoding="utf-8")
    assert speech_check.check_run(tmp_path, tmp_path, "cpu")["summary"]["cached_clips"] == 0
    for field, value in (("stretch", float("inf")), ("heard", None), ("diffs", {}), ("syl_per_sec", "3")):
        path.write_text(json.dumps({**first, "clips": [{**first["clips"][0], field: value}, first["clips"][1]]}),
                        encoding="utf-8")
        assert speech_check.check_run(tmp_path, tmp_path, "cpu")["summary"]["cached_clips"] == 1, field


def test_check_run_hears_identical_clips_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from voiceover import speech_check

    calls = _cache_setup(tmp_path, monkeypatch, ["д+а", "д+а", "д+а"])
    for name in ("b.wav", "c.wav"):  # the same audio as a.wav: a repeated "Да!"
        (tmp_path / name).write_bytes((tmp_path / "a.wav").read_bytes())
    result = speech_check.check_run(tmp_path, tmp_path, "cpu")
    assert calls == [1, 1] and result["summary"]["cached_clips"] == 2
    assert [c["unit_id"] for c in result["clips"]] == ["u0", "u1", "u2"]
    assert len({c["clip_sha"] for c in result["clips"]}) == 1


def test_cli_force_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from voiceover import speech_check

    seen: list[bool] = []
    monkeypatch.setattr(speech_check, "check_run",
                        lambda run_dir, root, device, *, force=False: seen.append(force) or {
                            "schema": speech_check.SCHEMA, "asr": speech_check.ASR_NAME, "clips": [],
                            "summary": {"clips": 0, "cached_clips": 0, "mean_cer": None, "clips_cer_over_flag": 0,
                                        "median_syl_per_sec": None, "flags": {}}})
    speech_check.main([str(tmp_path), "--device", "cpu"])
    speech_check.main([str(tmp_path), "--device", "cpu", "--force"])
    assert seen == [False, True]
