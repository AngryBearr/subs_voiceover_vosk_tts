"""Audio stream choice by language (``show.source_lang``) for videos with several audio tracks.

A film whose first track is a Russian dub and second the English original must give the English original to the
recognizer, the mix, the voice clips and the finished video. The videos here are tiny MKVs made by ffmpeg with a
different tone per track, so the decoded audio shows which track was read.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

from stt.audio import SAMPLE_RATE, audio_stream_index, load_audio, normalize_lang, read_wav
from utils.ffmpeg import ffmpeg_exe

# An optional real film with a Russian dub as its first audio track and the English original second (read only)
REAL_FILM = Path(os.environ["STT_TEST_MULTIAUDIO_MKV"]) if os.environ.get("STT_TEST_MULTIAUDIO_MKV") else None


def _dominant_hz(audio: np.ndarray, rate: int) -> float:
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    spectrum = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    return float(np.fft.rfftfreq(len(mono), 1.0 / rate)[int(np.argmax(spectrum))])


def _make_mkv(path: Path, tracks: list[dict[str, Any]], seconds: float = 2.0, video: bool = True) -> Path:
    """An MKV with one audio track per entry: ``hz`` (sine), ``lang``, ``title``, ``disposition``, ``channels``."""
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y"]
    if video:
        cmd += ["-f", "lavfi", "-i", f"color=c=black:size=32x32:rate=5:duration={seconds}"]
    for track in tracks:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency={track['hz']}:sample_rate=48000:duration={seconds}"]
    first_audio = 1 if video else 0
    if video:
        cmd += ["-map", "0:v:0", "-c:v", "mpeg4"]
    for n, track in enumerate(tracks):
        cmd += ["-map", f"{first_audio + n}:a:0", f"-c:a:{n}", "aac", f"-ac:a:{n}", str(track.get("channels", 2))]
        if track.get("lang") is not None:
            cmd += [f"-metadata:s:a:{n}", f"language={track['lang']}"]
        if track.get("title"):
            cmd += [f"-metadata:s:a:{n}", f"title={track['title']}"]
        cmd += [f"-disposition:a:{n}", track.get("disposition", "default" if n == 0 else "0")]
    subprocess.run([*cmd, str(path)], check=True)
    return path


@pytest.fixture
def dub_first(tmp_path: Path) -> Path:
    """Russian dub (440 Hz, default) first, English original (880 Hz, 6 channels) second, like the real film."""
    return _make_mkv(tmp_path / "dub_first.mkv", [
        {"hz": 440, "lang": "rus", "title": "Многоголосый", "disposition": "default"},
        {"hz": 880, "lang": "eng", "title": "Оригинал", "disposition": "0", "channels": 6},
    ])


# --- language codes -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("code, expected", [
    ("en", "en"), ("eng", "en"), ("EN", "en"), ("en-US", "en"), ("en_GB", "en"), ("English", "en"),
    ("ja", "ja"), ("jpn", "ja"), ("ru", "ru"), ("rus", "ru"),
    ("de", "de"), ("deu", "de"), ("ger", "de"), ("fr", "fr"), ("fra", "fr"), ("fre", "fr"),
    ("es", "es"), ("spa", "es"), ("zh", "zh"), ("zho", "zh"), ("chi", "zh"), ("zh-Hans-CN", "zh"),
    ("ko", "ko"), ("kor", "ko"), ("it", "it"), ("ita", "it"), ("pt", "pt"), ("por", "pt"), ("pt-BR", "pt"),
    ("uk", "uk"), ("ukr", "uk"), ("pl", "pl"), ("pol", "pl"), ("tr", "tr"), ("tur", "tr"),
    ("und", ""), ("UNK", ""), ("", ""), (None, ""), ("  ", ""), ("fin", "fi"), ("xyz", "xyz"),
    ("dut", "nl"), ("nld", "nl"), ("swe", "sv"), ("cze", "cs"), ("ces", "cs"), ("heb", "he"), ("ara", "ar"),
    ("hin", "hi"), ("nor", "no"), ("nob", "no"), ("nno", "no"), ("dan", "da"), ("hun", "hu"), ("ron", "ro"),
    ("rum", "ro"), ("ell", "el"), ("gre", "el"), ("tha", "th"), ("vie", "vi"), ("ind", "id"), ("slk", "sk"),
    ("slo", "sk"), ("bul", "bg"), ("hrv", "hr"), ("srp", "sr"), ("cat", "ca"), ("per", "fa"), ("fas", "fa"),
])
def test_normalize_lang(code: str | None, expected: str) -> None:
    assert normalize_lang(code) == expected


# --- stream choice --------------------------------------------------------------------------------------------------

def test_dub_first_picks_the_english_original(dub_first: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="stt.audio"):
        assert audio_stream_index(dub_first, "en") == 1
    assert "a:1" in caplog.text and "eng" in caplog.text and "channels=6" in caplog.text
    assert audio_stream_index(dub_first, "eng") == 1
    assert audio_stream_index(dub_first, "ru") == 0
    assert audio_stream_index(dub_first, None) == 0  # no language: the first stream, as before
    assert _dominant_hz(load_audio(dub_first, language="en"), SAMPLE_RATE) == pytest.approx(880, abs=5)
    assert _dominant_hz(load_audio(dub_first, language="ru"), SAMPLE_RATE) == pytest.approx(440, abs=5)
    assert _dominant_hz(load_audio(dub_first), SAMPLE_RATE) == pytest.approx(440, abs=5)
    stereo = load_audio(dub_first, start=0.5, duration=1.0, sample_rate=48000, channels=2, language="en")
    assert stereo.shape == (48000, 2) and _dominant_hz(stereo, 48000) == pytest.approx(880, abs=5)
    assert _dominant_hz(load_audio(dub_first, stream=1), SAMPLE_RATE) == pytest.approx(880, abs=5)
    with pytest.raises(ValueError):
        load_audio(dub_first, stream=2)


def test_original_first_stays_on_the_first_stream(tmp_path: Path) -> None:
    media = _make_mkv(tmp_path / "orig_first.mkv", [{"hz": 880, "lang": "eng"}, {"hz": 440, "lang": "rus"}])
    assert audio_stream_index(media, "en") == 0
    assert audio_stream_index(media, "ru") == 1
    assert _dominant_hz(load_audio(media, language="ru"), SAMPLE_RATE) == pytest.approx(440, abs=5)


def test_single_stream_is_always_the_first(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    media = _make_mkv(tmp_path / "one.mkv", [{"hz": 880, "lang": "rus"}], video=False)
    with caplog.at_level(logging.WARNING, logger="stt.audio"):
        assert audio_stream_index(media, "en") == 0  # mislabelled single track: still used, no warning
    assert not caplog.records


@pytest.mark.parametrize("commentary", [
    {"title": "Director's Commentary", "disposition": "0"},
    {"title": "Track 2", "disposition": "comment"},
    {"title": "Тифлокомментарий", "disposition": "0"},
    {"title": "Audio Description", "disposition": "0"},
    {"title": "", "disposition": "visual_impaired"},
])
def test_commentary_loses_to_the_main_track(tmp_path: Path, commentary: dict[str, str]) -> None:
    media = _make_mkv(tmp_path / "commentary.mkv", [
        {"hz": 440, "lang": "rus", "disposition": "default"},
        {"hz": 660, "lang": "eng", "channels": 6, **commentary},  # more channels, earlier: still not the programme
        {"hz": 880, "lang": "eng", "disposition": "0"},
    ])
    assert audio_stream_index(media, "en") == 2
    assert _dominant_hz(load_audio(media, language="en"), SAMPLE_RATE) == pytest.approx(880, abs=5)


def test_original_beats_dub_then_default_then_channels(tmp_path: Path) -> None:
    dubbed = _make_mkv(tmp_path / "dub.mkv", [
        {"hz": 440, "lang": "eng", "disposition": "default+dub"},
        {"hz": 880, "lang": "eng", "disposition": "original"},
    ])
    assert audio_stream_index(dubbed, "en") == 1
    titled = _make_mkv(tmp_path / "titled.mkv", [
        {"hz": 440, "lang": "eng", "title": "English dub", "disposition": "default"},
        {"hz": 880, "lang": "eng", "title": "Original"},
    ])
    assert audio_stream_index(titled, "en") == 1
    default = _make_mkv(tmp_path / "default.mkv", [
        {"hz": 440, "lang": "eng", "disposition": "0"},
        {"hz": 880, "lang": "eng", "disposition": "default"},
    ])
    assert audio_stream_index(default, "en") == 1
    channels = _make_mkv(tmp_path / "channels.mkv", [
        {"hz": 440, "lang": "eng", "disposition": "0", "channels": 2},
        {"hz": 880, "lang": "eng", "disposition": "0", "channels": 6},
    ])
    assert audio_stream_index(channels, "en") == 1
    same = _make_mkv(tmp_path / "same.mkv", [
        {"hz": 440, "lang": "eng", "disposition": "0"},
        {"hz": 880, "lang": "eng", "disposition": "0"},
    ])
    assert audio_stream_index(same, "en") == 0  # nothing tells them apart: the earlier stream


def test_untagged_or_other_language_falls_back_to_the_first(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    untagged = _make_mkv(tmp_path / "untagged.mkv", [{"hz": 440}, {"hz": 880}])
    with caplog.at_level(logging.WARNING, logger="stt.audio"):
        assert audio_stream_index(untagged, "en") == 0
    assert "no language tag" in caplog.text and "a:0" in caplog.text and "a:1" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="stt.audio"):
        assert audio_stream_index(untagged, "en") == 0
    assert not caplog.records  # said once per video and language
    other = _make_mkv(tmp_path / "other.mkv", [{"hz": 440, "lang": "rus", "title": "Дубляж"},
                                                {"hz": 880, "lang": "ger"}])
    with caplog.at_level(logging.WARNING, logger="stt.audio"):
        assert audio_stream_index(other, "ja") == 0
    assert "no audio stream is tagged 'ja'" in caplog.text and "Дубляж" in caplog.text
    und = _make_mkv(tmp_path / "und.mkv", [{"hz": 440, "lang": "und"}, {"hz": 880, "lang": "eng"}])
    assert audio_stream_index(und, "en") == 1  # "und" is untagged, the tagged English track wins


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        audio_stream_index(tmp_path / "nope.mkv", "en")
    assert audio_stream_index(tmp_path / "nope.mkv", None) == 0  # no language: nothing to look at


def test_directors_cut_is_the_programme_not_commentary(tmp_path: Path) -> None:
    media = _make_mkv(tmp_path / "cut.mkv", [
        {"hz": 440, "lang": "rus", "disposition": "default"},
        {"hz": 880, "lang": "eng", "title": "Director's Cut 5.1", "channels": 6, "disposition": "0"},
        {"hz": 660, "lang": "eng", "title": "Stereo", "disposition": "0"},
    ])
    assert audio_stream_index(media, "en") == 1  # more channels; "Director's Cut" is the film, not a commentary
    commentary = _make_mkv(tmp_path / "comment.mkv", [
        {"hz": 440, "lang": "eng", "title": "Director's comments", "channels": 6, "disposition": "default"},
        {"hz": 880, "lang": "eng", "title": "Main", "disposition": "0"},
    ])
    assert audio_stream_index(commentary, "en") == 1


def _fake_container(*streams: tuple[str, str, int]) -> Any:
    """A PyAV-like container of audio streams ``(language, disposition flags joined by "+", channels)``: Matroska
    cannot store every disposition (``clean_effects``, ``karaoke``), PyAV reads them from other containers."""
    from av.stream import Disposition

    def disposition(names: str) -> Any:
        value = Disposition(0)
        for name in filter(None, names.split("+")):
            value |= getattr(Disposition, name)
        return value

    audio = [argparse.Namespace(metadata={"language": lang}, disposition=disposition(flags),
                                codec_context=argparse.Namespace(channels=channels))
             for lang, flags, channels in streams]
    return argparse.Namespace(name="fake.mp4", streams=argparse.Namespace(audio=audio))


@pytest.mark.parametrize("flag", ["clean_effects", "karaoke"])
def test_effects_only_and_karaoke_tracks_lose(flag: str) -> None:
    from stt.audio import select_audio_stream

    assert select_audio_stream(_fake_container(("eng", f"default+{flag}", 6), ("eng", "", 2)), "en") == 1
    assert select_audio_stream(_fake_container(("eng", "default", 6), ("eng", "", 2)), "en") == 0


def test_a_dub_named_only_in_the_title_loses(tmp_path: Path) -> None:
    titled = _make_mkv(tmp_path / "titled_dub.mkv", [
        {"hz": 440, "lang": "eng", "title": "English dub", "disposition": "default", "channels": 6},
        {"hz": 880, "lang": "eng", "title": "English", "disposition": "0"},
    ])
    assert audio_stream_index(titled, "en") == 1
    russian = _make_mkv(tmp_path / "ru_titles.mkv", [
        {"hz": 440, "lang": "rus", "title": "Дубляж", "disposition": "default"},
        {"hz": 660, "lang": "rus", "title": "Многоголосый закадровый", "disposition": "0"},
        {"hz": 880, "lang": "rus", "title": "Авторский", "disposition": "0"},
    ])
    assert audio_stream_index(russian, "ru") == 2
    dublin = _make_mkv(tmp_path / "dublin.mkv", [  # "Dublin" is a word of its own, not a dub
        {"hz": 440, "lang": "eng", "title": "Dublin Live", "disposition": "default", "channels": 6},
        {"hz": 880, "lang": "eng", "title": "Stereo", "disposition": "0"},
    ])
    assert audio_stream_index(dublin, "en") == 0


def test_dub_title_words() -> None:
    from stt.audio import _DUB_TITLE

    for title in ("English Dub", "dubbed", "Voice-over", "voiceover", "Дублированный", "одноголосый перевод",
                  "Закадровый"):
        assert _DUB_TITLE.search(title), title
    for title in ("Dublin", "Dubai Nights", "Original", "Director's Cut", "", "Overdub"):
        assert not _DUB_TITLE.search(title), title


@pytest.mark.parametrize("tag, language", [("dut", "nl"), ("nld", "nl"), ("cze", "cs"), ("ces", "cs"),
                                            ("fin", "fi")])
def test_iso_639_2_tags_match_the_show_language(tmp_path: Path, tag: str, language: str) -> None:
    media = _make_mkv(tmp_path / f"{tag}.mkv", [{"hz": 440, "lang": "rus"}, {"hz": 880, "lang": tag}])
    assert audio_stream_index(media, language) == 1
    assert audio_stream_index(media, tag) == 1


def test_choice_is_reported_once_per_file_version_and_the_memory_is_bounded(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    from stt import audio

    monkeypatch.setattr(audio, "_REPORTED", type(audio._REPORTED)())
    media = _make_mkv(tmp_path / "dub.mkv", [{"hz": 440, "lang": "rus"}, {"hz": 880, "lang": "eng"}])
    (tmp_path / "sub").mkdir()
    with caplog.at_level(logging.INFO, logger="stt.audio"):
        audio_stream_index(media, "en")
        audio_stream_index(tmp_path / "sub" / ".." / "dub.mkv", "en")  # the same file named another way
    assert caplog.text.count("instead of a:0") == 1
    caplog.clear()
    os.utime(media, ns=(media.stat().st_atime_ns, media.stat().st_mtime_ns + 10**9))  # replaced: said again
    with caplog.at_level(logging.INFO, logger="stt.audio"):
        audio_stream_index(media, "en")
    assert caplog.text.count("instead of a:0") == 1
    monkeypatch.setattr(audio, "_REPORTED_MAX", 3)
    for n in range(5):
        audio._report_once(argparse.Namespace(name=str(tmp_path / f"v{n}.mkv")), "en", logging.DEBUG, "x")
    assert len(audio._REPORTED) == 3


# --- callers --------------------------------------------------------------------------------------------------------

@pytest.fixture
def no_vad(monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import vad

    monkeypatch.setattr(vad, "asr_chunks", lambda audio: [(0.0, len(audio) / SAMPLE_RATE)])
    monkeypatch.setattr(vad, "vad_settings", lambda: {"threshold": 0.5})


def test_transcribe_audio_cache_follows_the_stream(tmp_path: Path, dub_first: Path, no_vad: None) -> None:
    from stt.transcribe import prepare_audio

    out = tmp_path / "ep"
    out.mkdir()
    _, decoded = prepare_audio(dub_first, out, 0.0, None, False, "en")
    source = json.loads((out / "source.json").read_text(encoding="utf-8"))
    assert decoded and source["audio_stream"] == 1
    assert _dominant_hz(read_wav(out / "audio.wav"), SAMPLE_RATE) == pytest.approx(880, abs=5)
    assert prepare_audio(dub_first, out, 0.0, None, False, "en")[1] is False  # cached
    # an audio.wav from before the stream choice (the dub, no "audio_stream") is decoded again
    del source["audio_stream"]
    (out / "source.json").write_text(json.dumps(source), encoding="utf-8")
    assert prepare_audio(dub_first, out, 0.0, None, False, "en")[1] is True
    # another language: the other stream, decoded again, recorded as the first (no key)
    assert prepare_audio(dub_first, out, 0.0, None, False, "ru")[1] is True
    assert "audio_stream" not in json.loads((out / "source.json").read_text(encoding="utf-8"))
    assert _dominant_hz(read_wav(out / "audio.wav"), SAMPLE_RATE) == pytest.approx(440, abs=5)


def test_transcribe_single_stream_keeps_its_old_cache(tmp_path: Path, no_vad: None) -> None:
    from stt.transcribe import prepare_audio

    media = _make_mkv(tmp_path / "one.mkv", [{"hz": 880, "lang": "eng"}], video=False)
    out = tmp_path / "ep"
    out.mkdir()
    assert prepare_audio(media, out, 0.0, None, False)[1] is True  # no language (an old caller)
    old = json.loads((out / "source.json").read_text(encoding="utf-8"))
    assert "audio_stream" not in old
    assert prepare_audio(media, out, 0.0, None, False, "en")[1] is False  # the same source.json: no new decode


def test_mix_main_mixes_and_keeps_the_original_in_the_source_language(tmp_path: Path, dub_first: Path) -> None:
    from stt import mix

    voice = tmp_path / "voice.wav"
    sf.write(str(voice), np.zeros(48000 * 2, np.float32), 48000)
    out, video = tmp_path / "mixed.wav", tmp_path / "out.ru.mkv"
    mix.main([str(dub_first), str(voice), "--out", str(out), "--full-duration", "--source-lang", "en",
              "--mux", str(video)])
    mixed, rate = sf.read(str(out), dtype="float32")
    assert _dominant_hz(mixed, rate) == pytest.approx(880, abs=5)
    kinds = [kind for kind, _ in mix.streams(video)]
    assert kinds.count("audio") == 2
    assert _dominant_hz(load_audio(video, stream=1), SAMPLE_RATE) == pytest.approx(880, abs=5)  # the original
    # without --source-lang the first stream, as before
    mix.main([str(dub_first), str(voice), "--out", str(out), "--full-duration"])
    mixed, rate = sf.read(str(out), dtype="float32")
    assert _dominant_hz(mixed, rate) == pytest.approx(440, abs=5)


def test_mux_tracks_maps_the_selected_original(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                               dub_first: Path) -> None:
    from stt import mix

    commands: list[list[str]] = []
    monkeypatch.setattr(mix.subprocess, "run", lambda cmd, **_: commands.append(cmd))
    monkeypatch.setattr(Path, "replace", lambda self, target: target)
    track = tmp_path / "a.m4a"
    for lang, expected in (("en", "0:a:1"), ("ru", "0:a:0"), (None, "0:a:0")):
        commands.clear()
        mix.mux_tracks(dub_first, [(track, "Русский")], tmp_path / "o.mkv", None, source_lang=lang)
        maps = [commands[0][i + 1] for i, arg in enumerate(commands[0]) if arg == "-map"]
        assert maps == ["0:v:0", "1:a:0", expected]


def test_separation_cache_key_keeps_the_first_stream_and_splits_others(tmp_path: Path, dub_first: Path) -> None:
    from stt import mix

    first = mix.separation_path(tmp_path, dub_first, 0.0, None, 48000)
    assert mix.separation_path(tmp_path, dub_first, 0.0, None, 48000, 0) == first
    assert mix.separation_path(tmp_path, dub_first, 0.0, None, 48000, 1) != first


def test_vocals_copy_of_another_stream_is_not_trusted(tmp_path: Path, dub_first: Path) -> None:
    from stt import mix

    episode = tmp_path / "ep"
    (episode / "separation").mkdir(parents=True)
    audio = episode / "audio.wav"
    sf.write(str(audio), np.zeros(16000, np.float32), 16000)
    source = {"media": str(dub_first), "start": 0.0, "size": dub_first.stat().st_size, "audio_stream": 1}
    (episode / "source.json").write_text(json.dumps(source), encoding="utf-8")
    vocals = np.zeros((16000, 2), np.float32)
    mix.write_vocals_16k(episode / "separation", vocals, 16000, media_path=dub_first, media_stream=1)
    meta = json.loads((episode / "separation" / mix.VOCALS_16K_META).read_text(encoding="utf-8"))
    assert meta["media_stream"] == 1 and mix._source_matches(meta, audio)
    mix.write_vocals_16k(episode / "separation", vocals, 16000, media_path=dub_first, force=True)
    meta = json.loads((episode / "separation" / mix.VOCALS_16K_META).read_text(encoding="utf-8"))
    assert "media_stream" not in meta and not mix._source_matches(meta, audio)  # separated from the dub


def test_voice_bank_reads_the_episode_stream(tmp_path: Path, dub_first: Path) -> None:
    from stt import voice_bank

    episode = tmp_path / "ep"
    episode.mkdir()
    (episode / "source.json").write_text(json.dumps({"media": str(dub_first), "audio_stream": 1}), encoding="utf-8")
    video, stream = voice_bank._episode_media(episode)
    assert (video, stream) == (str(dub_first), 1)
    clip = voice_bank._read_stream(video, stream, 0.5, 1.0, 24000, 2)
    assert clip.shape == (2, 24000) and _dominant_hz(clip.T, 24000) == pytest.approx(880, abs=5)
    assert _dominant_hz(voice_bank._read_media(video, 0.5, 1.0, 24000, 2).T, 24000) == pytest.approx(440, abs=5)
    by_language = voice_bank._read_media(video, 0.5, 1.0, 24000, 2, language="en")
    assert _dominant_hz(by_language.T, 24000) == pytest.approx(880, abs=5)
    (episode / "source.json").write_text(json.dumps({"media": str(dub_first)}), encoding="utf-8")
    assert voice_bank._episode_media(episode) == (str(dub_first), 0)


def test_voice_bank_read_media_explicit_stream_beats_language(
    dub_first: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stt import audio as stt_audio, voice_bank

    def _fail_probe(*args: Any, **kwargs: Any) -> int:
        raise AssertionError("audio_stream_index should not be called when stream is explicit")

    monkeypatch.setattr(stt_audio, "audio_stream_index", _fail_probe)
    explicit = voice_bank._read_media(str(dub_first), 0.5, 1.0, 24000, 2, stream=0, language="en")
    assert _dominant_hz(explicit.T, 24000) == pytest.approx(440, abs=5)


def test_manual_clip_stream_of_the_bank_episode(tmp_path: Path, dub_first: Path) -> None:
    from stt.manual_clip import media_audio_stream

    bank = tmp_path / "Season.voices.json"
    (tmp_path / "ep01").mkdir()
    (tmp_path / "ep01" / "source.json").write_text(json.dumps({"media": str(dub_first), "audio_stream": 1}),
                                                   encoding="utf-8")
    assert media_audio_stream(bank, dub_first) == 1
    assert media_audio_stream(bank, tmp_path / "other.mkv") == 0


def test_mix_preview_uses_the_language_or_the_episode_stream(tmp_path: Path, dub_first: Path) -> None:
    from stt import mix_preview

    episode = tmp_path / "ep"
    track = mix_preview.voice_track(episode, "f5")
    track.parent.mkdir(parents=True)
    sf.write(str(track), np.zeros(48000 * 2, np.float32), 48000)
    assert mix_preview._original_stream(episode, dub_first, None) == 0
    assert mix_preview._original_stream(episode, dub_first, "en") == 1
    (episode / "source.json").write_text(json.dumps({"media": str(dub_first), "audio_stream": 1}), encoding="utf-8")
    assert mix_preview._original_stream(episode, dub_first, None) == 1
    out = mix_preview.render_preview(episode, dub_first, "f5", 0.5, 1.0, 0.0, 12.0, 3.0, None, tmp_path / "p.wav",
                                     duck="all")
    piece, rate = sf.read(str(out), dtype="float32")
    assert _dominant_hz(piece, rate) == pytest.approx(880, abs=5)


def test_episode_passes_the_source_language_to_mix_and_mux(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from stt import mix as stt_mix
    from stt import run
    from stt.shows import ShowProfile

    args = argparse.Namespace(season_glossary=None, force=None, until="mix", engine="vosk", start=None, duration=None)
    config = {"paths": {"season": f"{tmp_path}/voices"}, "voiceover": {"engines": {"vosk": {}}},
              "mix": {"tracks": "combined", "subtitles": False, "duck_db": 12.0}}
    ep = run.Episode(tmp_path / "Season 1" / "ep01.mkv", tmp_path / "out", args, config)
    ep.profile = ShowProfile(source_lang="ja")
    ep.out.mkdir(parents=True)
    ep.track("vosk").write_bytes(b"aac")
    with mock.patch("stt.mix.mux_tracks") as mux:
        ep.mux()
    assert mux.call_args.kwargs["source_lang"] == "ja"
    mixed: list[list[str]] = []
    monkeypatch.setattr(stt_mix, "main", lambda argv: (mixed.append(argv), Path(argv[argv.index("--out") + 1]).touch()))
    monkeypatch.setattr(stt_mix, "encode_track", lambda wav, out, *a, **k: out.touch())
    monkeypatch.setattr(run.Episode, "mux_when_ready", lambda self: None)
    monkeypatch.setattr(run.Episode, "widened_track", lambda self, track: track)
    monkeypatch.setattr(run.Episode, "mix_ram_minutes", lambda self: 0.0)
    ep.mix()
    assert mixed[0][mixed[0].index("--source-lang") + 1] == "ja"


def test_vocals_npy_of_another_stream_is_never_the_fallback(tmp_path: Path, dub_first: Path) -> None:
    """With ``source.json`` beside ``audio.wav`` only the ``.npy`` stem ``separation_path`` names for its video and
    audio stream is read: a stem of the dub as long as the episode is not."""
    from stt import mix

    episode = tmp_path / "ep"
    cache = episode / "separation"
    cache.mkdir(parents=True)
    audio = episode / "audio.wav"
    sf.write(str(audio), np.zeros(16000 * 2, np.float32), 16000)
    source = {"media": str(dub_first), "start": 0.0, "size": dub_first.stat().st_size, "audio_stream": 1}
    (episode / "source.json").write_text(json.dumps(source), encoding="utf-8")
    stem = (0.3 * np.ones((48000 * 2, 2))).astype(np.float32)
    dub_stem = mix.separation_path(cache, dub_first, 0.0, None, 48000, 0)  # the first stream: the dub
    np.save(dub_stem, np.round(stem * 32767).astype(np.int16))
    assert mix.load_cached_vocals_mono(cache, 16000, 32000, audio_path=audio) is None
    assert mix.load_cached_vocals_mono(cache, 16000, 32000) is not None  # no episode to check against: as before
    original = mix.separation_path(cache, dub_first, 0.0, None, 48000, 1)
    np.save(original, np.round(stem * 32767).astype(np.int16))
    os.utime(dub_stem, ns=(dub_stem.stat().st_atime_ns, original.stat().st_mtime_ns + 10**9))  # the newest
    assert mix.load_cached_vocals_mono(cache, 16000, 32000, audio_path=audio) is not None
    original.unlink()
    np.save(cache / "voices.unknown.npy", np.round(stem * 32767).astype(np.int16))  # of unknown origin
    assert mix.load_cached_vocals_mono(cache, 16000, 32000, audio_path=audio) is None
    # the first stream (no "audio_stream") reads the stem of the first stream, as before
    del source["audio_stream"]
    (episode / "source.json").write_text(json.dumps(source), encoding="utf-8")
    assert mix.load_cached_vocals_mono(cache, 16000, 32000, audio_path=audio) is not None
    (episode / "source.json").write_text("{broken", encoding="utf-8")
    assert mix.load_cached_vocals_mono(cache, 16000, 32000, audio_path=audio) is None


def test_mix_main_decodes_the_stream_it_chose(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                              dub_first: Path) -> None:
    from stt import mix

    seen: list[dict[str, Any]] = []
    real = mix.load_audio

    def spy(path: Any, **kwargs: Any) -> np.ndarray:
        seen.append(kwargs)
        return real(path, **kwargs)

    monkeypatch.setattr(mix, "load_audio", spy)
    voice = tmp_path / "voice.wav"
    sf.write(str(voice), np.zeros(48000, np.float32), 48000)
    mix.main([str(dub_first), str(voice), "--out", str(tmp_path / "m.wav"), "--full-duration", "--source-lang", "en"])
    assert seen[0]["stream"] == 1 and "language" not in seen[0]


def _resume_episode(tmp_path: Path, media: Path, source: dict[str, Any] | None) -> Any:
    from stt import run

    args = argparse.Namespace(season_glossary=None, force=None, until="mix", engine="vosk", start=None, duration=None)
    config = {"paths": {"season": f"{tmp_path}/voices"}, "voiceover": {"engines": {"vosk": {}}}}
    ep = run.Episode(media, tmp_path / "out", args, config)
    ep.out.mkdir(parents=True, exist_ok=True)
    (ep.out / "subs.en.json").write_text("[]", encoding="utf-8")
    if source is not None:
        (ep.out / "source.json").write_text(json.dumps(source), encoding="utf-8")
    return ep


def test_resume_transcribes_again_when_the_audio_stream_changed(tmp_path: Path, dub_first: Path,
                                                                caplog: pytest.LogCaptureFixture) -> None:
    """An episode transcribed from the dub (no ``audio_stream``) before the stream choice: transcribed again."""
    ep = _resume_episode(tmp_path, dub_first, {"media": str(dub_first)})
    outputs = [ep.out / "subs.en.json"]
    with caplog.at_level(logging.WARNING, logger="stt.run"):
        assert ep.needed("transcribe", outputs) is True
    assert "selected audio track changed (a:0 -> a:1" in caplog.text
    # transcribe rewrote source.json with the right stream: skipped again
    (ep.out / "source.json").write_text(json.dumps({"media": str(dub_first), "audio_stream": 1, "x": 1}),
                                        encoding="utf-8")
    assert ep.needed("transcribe", outputs) is False
    # another show language (Russian): the first stream is wanted now
    ep.profile = type(ep.profile)(source_lang="ru")
    (ep.out / "source.json").write_text(json.dumps({"media": str(dub_first), "audio_stream": 1}), encoding="utf-8")
    assert ep.needed("transcribe", outputs) is True


def test_resume_keeps_single_stream_and_unreadable_episodes(tmp_path: Path, dub_first: Path) -> None:
    single = _make_mkv(tmp_path / "one.mkv", [{"hz": 880, "lang": "eng"}], video=False)
    ep = _resume_episode(tmp_path / "a", single, {"media": str(single)})
    assert ep.needed("transcribe", [ep.out / "subs.en.json"]) is False
    ep = _resume_episode(tmp_path / "b", dub_first, None)  # no source.json: nothing to compare
    assert ep.needed("transcribe", [ep.out / "subs.en.json"]) is False
    stub = tmp_path / "c" / "gone.mkv"  # a test stub / moved video: never a change
    ep = _resume_episode(tmp_path / "c", stub, {"media": str(stub), "audio_stream": 1})
    assert ep.needed("transcribe", [ep.out / "subs.en.json"]) is False
    with mock.patch("stt.audio.audio_stream_index") as probe:  # the answer is kept while source.json stays
        ep = _resume_episode(tmp_path / "d", dub_first, {"media": str(dub_first), "audio_stream": 1})
        probe.return_value = 1
        for _ in range(3):
            assert ep.needed("transcribe", [ep.out / "subs.en.json"]) is False
        assert probe.call_count == 1


def test_mix_preview_spot_cache_is_per_stream(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                              dub_first: Path) -> None:
    from stt import mix_preview

    episode = tmp_path / "ep"
    track = mix_preview.voice_track(episode, "f5")
    track.parent.mkdir(parents=True)
    sf.write(str(track), np.zeros(48000 * 2, np.float32), 48000)
    cache = episode / "mix_spot.f5.json"
    stamp = track.stat().st_mtime
    cache.write_text(json.dumps({"track_mtime": stamp, "spots": {"1.0": 0.3}}), encoding="utf-8")
    streams: list[int | None] = []
    real = mix_preview.load_audio
    monkeypatch.setattr(mix_preview, "load_audio",
                        lambda media, **kw: (streams.append(kw.get("stream")), real(media, **kw))[1])
    assert mix_preview.loudest_spot(episode, dub_first, "f5", 1.0) == 0.3  # a:0: the old key, still read
    assert streams == []
    (episode / "source.json").write_text(json.dumps({"media": str(dub_first), "audio_stream": 1}), encoding="utf-8")
    mix_preview.loudest_spot(episode, dub_first, "f5", 1.0)  # the original's stream: measured again
    assert streams == [1]
    spots = json.loads(cache.read_text(encoding="utf-8"))["spots"]
    assert set(spots) == {"1.0", "1.0:a:1"} and spots["1.0"] == 0.3
    mix_preview.loudest_spot(episode, dub_first, "f5", 1.0)
    mix_preview.loudest_spot(episode, dub_first, "f5", 1.0, language="en")
    assert streams == [1]  # cached for a:1
    mix_preview.loudest_spot(episode, dub_first, "f5", 1.0, language="ru")
    assert streams == [1]  # a:0 by language: the old key


def test_sdh_bench_audio_cache_follows_the_stream(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                  dub_first: Path) -> None:
    from stt import diarize, refine_speakers, sdh_eval

    made: list[int] = []

    class FakeDiarizer:
        def load(self) -> None:
            pass

        def diarize(self, audio: np.ndarray) -> Any:
            made.append(len(audio))
            return argparse.Namespace(to_dict=lambda: {"turns": []})

    monkeypatch.setattr(diarize, "create_diarizer", lambda *a, **k: FakeDiarizer())
    monkeypatch.setattr(sdh_eval, "labelled_spans", lambda srt: [])
    cache = tmp_path / "bench"
    folder = cache / dub_first.stem
    refine_speakers.sdh_bench([dub_first], cache, [], [], "cpu", language="en")
    assert _dominant_hz(read_wav(folder / "audio.wav"), SAMPLE_RATE) == pytest.approx(880, abs=5)
    assert json.loads((folder / refine_speakers.BENCH_STREAM).read_text(encoding="utf-8")) == {"audio_stream": 1}
    assert len(made) == 1
    refine_speakers.sdh_bench([dub_first], cache, [], [], "cpu", language="en")  # cached
    assert len(made) == 1
    refine_speakers.sdh_bench([dub_first], cache, [], [], "cpu", language="ru")  # the other stream: again
    assert _dominant_hz(read_wav(folder / "audio.wav"), SAMPLE_RATE) == pytest.approx(440, abs=5)
    assert len(made) == 2
    # a copy from before the stream was recorded counts as the first stream
    (folder / refine_speakers.BENCH_STREAM).unlink()
    refine_speakers.sdh_bench([dub_first], cache, [], [], "cpu", language="ru")
    assert len(made) == 2
    refine_speakers.sdh_bench([dub_first], cache, [], [], "cpu", language="en")
    assert len(made) == 3


def test_manual_clip_stream_falls_back_to_the_language(tmp_path: Path, dub_first: Path) -> None:
    from stt.manual_clip import episode_for_media, media_audio_stream

    bank = tmp_path / "Season.voices.json"
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "source.json").write_text(json.dumps({"start": 0.0}), encoding="utf-8")  # no media
    (tmp_path / "list").mkdir()
    (tmp_path / "list" / "source.json").write_text("[]", encoding="utf-8")
    assert episode_for_media(bank, dub_first) == dub_first.stem
    assert media_audio_stream(bank, dub_first) == 0  # not transcribed yet: the first, as before
    assert media_audio_stream(bank, dub_first, "en") == 1  # with the show language: its stream
    assert media_audio_stream(bank, tmp_path / "missing.mkv", "en") == 0
    (tmp_path / "ep01").mkdir()
    (tmp_path / "ep01" / "source.json").write_text(json.dumps({"media": str(dub_first)}), encoding="utf-8")
    assert media_audio_stream(bank, dub_first, "en") == 0  # the transcribed episode's stream wins


# --- the real film (read only, skipped when the disk is not mounted) ------------------------------------------------

@pytest.mark.skipif(REAL_FILM is None or not REAL_FILM.is_file(),
                    reason="set STT_TEST_MULTIAUDIO_MKV to a film with a Russian dub first and the English original second")
def test_real_film_with_a_russian_dub_first() -> None:
    assert REAL_FILM is not None
    assert audio_stream_index(REAL_FILM, "en") == 1
    assert audio_stream_index(REAL_FILM, "ru") == 0
    audio = load_audio(REAL_FILM, start=0.0, duration=1.0, language="en")
    assert audio.shape == (SAMPLE_RATE,) and np.isfinite(audio).all()
