"""Faster episodes without other output: one voice separation, one combined mux, mixes beside the next engine's
voice-over, on-screen translation beside the dub. Fakes only: no audio models, no ffmpeg, no LLM."""

from __future__ import annotations

import argparse
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from stt import mix as stt_mix
from stt import onscreen, run

RATE = 44100  # the separator's own rate in the fakes: no resampling


class FakeSeparator:
    """Stands in for Hybrid Demucs: the 'voices' are half of the signal."""

    created = 0
    rate = RATE

    def __init__(self, *_: Any, **__: Any) -> None:
        type(self).created += 1

    def separate_long(self, stereo: np.ndarray) -> np.ndarray:
        return (stereo * 0.5).astype(np.float32)


@pytest.fixture
def separator(monkeypatch: pytest.MonkeyPatch) -> type[FakeSeparator]:
    import stt.separate

    FakeSeparator.created = 0
    monkeypatch.setattr(stt.separate, "VocalSeparator", FakeSeparator)
    return FakeSeparator


# ---- 1. one separation per episode

def test_separation_is_computed_once_for_all_engines_even_at_the_same_time(
        separator: type[FakeSeparator], tmp_path: Path) -> None:
    original = np.random.default_rng(1).uniform(-0.5, 0.5, (RATE, 2)).astype(np.float32)
    cache = tmp_path / "separation" / "voices.test.npy"
    results: list[np.ndarray] = []

    def engine() -> None:
        results.append(np.array(stt_mix.separated_voices(original, RATE, cache)))

    threads = [threading.Thread(target=engine) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert separator.created == 1
    # every engine gets the same cached (int16) stem: identical to each other, within one step of the separation
    assert len(results) == 3 and all(np.array_equal(r, results[0]) for r in results)
    np.testing.assert_allclose(results[0], original * np.float32(0.5), rtol=0, atol=1 / 32767)
    assert np.load(cache).dtype == np.int16
    # no partial files left; the compact mono copy for stt.review lies beside the stem
    assert sorted(p.name for p in cache.parent.iterdir()) == sorted([cache.name, stt_mix.VOCALS_16K,
                                                                     stt_mix.VOCALS_16K_META])
    cache.write_bytes(b"broken")  # a damaged file is separated again, not trusted
    np.testing.assert_allclose(stt_mix.separated_voices(original, RATE, cache), original * np.float32(0.5),
                               rtol=0, atol=1 / 32767)
    assert separator.created == 2


def test_separation_key_follows_media_interval_rate_and_version(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    media = tmp_path / "ep.mkv"
    media.write_bytes(b"a")
    base = stt_mix.separation_path(tmp_path, media, 0.0, None, 48000)
    assert base == stt_mix.separation_path(tmp_path, media, 0.0, None, 48000)
    assert base != stt_mix.separation_path(tmp_path, media, 10.0, None, 48000)
    assert base != stt_mix.separation_path(tmp_path, media, 0.0, 60.0, 48000)
    assert base != stt_mix.separation_path(tmp_path, media, 0.0, None, 44100)
    monkeypatch.setattr(stt_mix, "SEPARATION_VERSION", stt_mix.SEPARATION_VERSION + 1)
    assert base != stt_mix.separation_path(tmp_path, media, 0.0, None, 48000)
    monkeypatch.undo()
    media.write_bytes(b"changed media")
    assert base != stt_mix.separation_path(tmp_path, media, 0.0, None, 48000)


def test_mix_main_with_cache_gives_the_same_audio_and_separates_once(
        separator: type[FakeSeparator], tmp_path: Path) -> None:
    media, voice = tmp_path / "ep.wav", tmp_path / "voice.wav"
    t = np.arange(RATE * 2) / RATE
    sf.write(str(media), np.stack([0.3 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1).astype(np.float32), RATE)
    sf.write(str(voice), (0.2 * np.sin(2 * np.pi * 440 * t[: RATE])).astype(np.float32), RATE)
    common = [str(media), str(voice), "--duck-voices-only", "--sample-rate", str(RATE), "--full-duration"]
    stt_mix.main([*common, "--out", str(tmp_path / "plain.wav")])  # no cache: as before
    for name in ("a", "b", "c"):  # three engines
        stt_mix.main([*common, "--out", str(tmp_path / f"{name}.wav"), "--separation-cache", str(tmp_path / "sep")])
    assert separator.created == 1 + 1
    plain, _ = sf.read(str(tmp_path / "plain.wav"))
    first, _ = sf.read(str(tmp_path / "a.wav"))
    np.testing.assert_allclose(first, plain, rtol=0, atol=2 / 32767)  # the int16 stem: at most a step of PCM_16
    for name in ("b", "c"):
        cached, _ = sf.read(str(tmp_path / f"{name}.wav"))
        assert np.array_equal(first, cached)  # the engines' mixes match exactly


# ---- 2. the combined video is muxed once

def _episode(tmp_path: Path, *, tracks: str = "combined", planned: list[str] | None = None,
             engine: str = "f5") -> run.Episode:
    media = tmp_path / "S" / "ep01.mkv"
    config = {"mix": {"tracks": tracks, "track_order": ["f5", "teratts", "vosk"], "mux": True, "duck_db": 12,
                      "subtitles": False},
              "voiceover": {"engines": {"f5": {}, "teratts": {}, "vosk": {}}}}
    args = argparse.Namespace(season_glossary=None, force=None, until="mix", engine=engine, start=None, duration=None,
                              planned_engines=planned if planned is not None else ["f5", "teratts", "vosk"])
    episode = run.Episode(media, tmp_path / "out", args, config, lock=threading.Lock())
    episode.out.mkdir(parents=True, exist_ok=True)
    return episode


def _fake_mix_parts(monkeypatch: pytest.MonkeyPatch, muxed: list[list[str]]) -> None:
    monkeypatch.setattr(stt_mix, "main", lambda argv: Path(argv[argv.index("--out") + 1]).touch())
    monkeypatch.setattr(stt_mix, "encode_track", lambda wav, out, *a, **k: out.touch())

    def fake_mux(self: run.Episode) -> None:
        muxed.append([e for e in ("f5", "teratts", "vosk") if self.track(e).exists()])
        self.finished_video().parent.mkdir(parents=True, exist_ok=True)
        self.finished_video().touch()

    monkeypatch.setattr(run.Episode, "mux", fake_mux)


def test_combined_mux_waits_for_every_planned_engine_and_happens_once(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    muxed: list[list[str]] = []
    _fake_mix_parts(monkeypatch, muxed)
    caplog.set_level(logging.INFO, logger="stt.run")
    for engine in ("f5", "teratts"):
        _episode(tmp_path, engine=engine).mix()
        assert muxed == []
    assert "mux deferred until vosk finish" in caplog.text
    _episode(tmp_path, engine="vosk").mix()
    assert muxed == [["f5", "teratts", "vosk"]]
    _episode(tmp_path, engine="vosk").mux_when_ready()  # the same tracks again: nothing to redo
    assert len(muxed) == 1


def test_two_lanes_finishing_together_mux_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    muxed: list[list[str]] = []
    _fake_mix_parts(monkeypatch, muxed)
    lock = threading.Lock()
    episodes = [_episode(tmp_path, planned=["f5", "vosk"], engine=e) for e in ("f5", "vosk")]
    for ep in episodes:
        ep.lock = lock
        ep.track(ep.engine).touch()  # both tracks are there when each lane gets to the mux
    threads = [threading.Thread(target=ep.mux_when_ready) for ep in episodes]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert muxed == [["f5", "vosk"]]


def test_mux_per_engine_in_separate_mode_single_engine_runs_and_reruns(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    muxed: list[list[str]] = []
    _fake_mix_parts(monkeypatch, muxed)
    _episode(tmp_path / "sep", tracks="separate", engine="f5").mix()
    _episode(tmp_path / "sep", tracks="separate", engine="vosk").mix()
    assert len(muxed) == 2  # a video per engine, as before
    _episode(tmp_path / "one", planned=["vosk"], engine="vosk").mix()
    assert muxed[2:] == [["vosk"]]  # a single-engine run muxes at once
    _episode(tmp_path / "rerun", planned=["f5", "teratts"], engine="f5").track("teratts").touch()
    _episode(tmp_path / "rerun", planned=["f5", "teratts"], engine="f5").mix()
    assert muxed[3:] == [["f5", "teratts"]]  # the other engine's track is from an earlier run: the full video now


# ---- 3. the next engine goes on while the previous mix runs

def test_next_engine_voices_while_the_previous_mix_runs_and_the_lane_joins_it(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events: list[str] = []
    next_started = threading.Event()

    class FakeEpisode:
        def __init__(self, media: Path, out_root: Path, args: argparse.Namespace, config: dict, lock: Any = None) -> None:
            self.args = args

        def run(self) -> None:
            engine, background = self.args.engine, self.args.mix_background
            events.append(f"{engine} voiceover")
            if engine == "teratts":
                next_started.set()

            def mix() -> None:
                if engine == "f5":
                    assert next_started.wait(5), "the next engine did not start while the mix ran"
                events.append(f"{engine} mix end")

            background.start(f"mix-{engine}", mix)

    monkeypatch.setattr(run, "Episode", FakeEpisode)
    args = argparse.Namespace(engine="f5,teratts", until="mix")
    run.run_lanes([tmp_path / "e1.mkv"], tmp_path, args, {}, ["f5", "teratts"])
    assert events.index("teratts voiceover") < events.index("f5 mix end")
    assert sorted(events[-2:]) == ["f5 mix end", "teratts mix end"]  # all mixes ended before run_lanes returned


def test_background_mix_error_reaches_the_caller_and_stops_the_lane(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    started: list[str] = []

    class FakeEpisode:
        def __init__(self, media: Path, out_root: Path, args: argparse.Namespace, config: dict, lock: Any = None) -> None:
            self.args = args

        def run(self) -> None:
            started.append(self.args.engine)

            def boom() -> None:
                raise RuntimeError("mix exploded")

            self.args.mix_background.start(f"mix-{self.args.engine}", boom)
            self.args.mix_background._threads[-1].join()

    monkeypatch.setattr(run, "Episode", FakeEpisode)
    with pytest.raises(RuntimeError, match="mix exploded"):
        run.run_lanes([tmp_path / "e1.mkv"], tmp_path, argparse.Namespace(engine="f5", until="mix"), {},
                      ["f5", "teratts"])
    assert started == ["f5"]  # the second engine was not started after the failure


def test_episode_run_in_background_keeps_stage_marks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    episode = _episode(tmp_path, engine="f5")
    background = run.Background()
    episode.args.mix_background = background
    release, mix_started = threading.Event(), threading.Event()
    order: list[str] = []

    def stage(name: str, *outputs: Path) -> Any:
        def work(self: run.Episode) -> None:
            order.append(name)
            if name == "mix":
                mix_started.set()
                assert release.wait(5)
            for output in outputs:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.touch()
        return work

    out, vo = episode.out, episode.vo_dir
    for name, outputs in {"transcribe": [out / "subs.en.json"], "glossary": [out / "glossary.json"],
                          "speakers": [out / "speakers.llm.json"], "translate": [out / "subs.ru.json"],
                          "dub": [out / "dub.ru.f5.json"], "stress": [out / "stress.json"],
                          "voiceover": [vo / "export" / "track.wav"], "check": [vo / "speech_check.json"],
                          "mix": [episode.track("f5")]}.items():
        monkeypatch.setattr(run.Episode, name, stage(name, *outputs))
    episode.run()
    assert mix_started.wait(5) and order[-1] == "mix" and not episode.stamp("mix").exists()  # run() returned while the mix still works
    release.set()
    background.join()
    assert episode.stamp("mix").exists() and episode.stamp("check").exists()
    order.clear()
    again = _episode(tmp_path, engine="f5")  # a rerun: every stage is done
    again.args.mix_background = run.Background()
    again.run()
    assert order == []


# ---- 4. on-screen translation beside the dub

def test_onscreen_translation_runs_in_the_background_and_the_video_waits_for_it(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    episode = _episode(tmp_path)
    release, calls = threading.Event(), []
    target = episode.out / "onscreen.ru.json"

    def slow(self: run.Episode) -> Path:
        calls.append(1)
        assert release.wait(5)
        target.touch()
        return target

    monkeypatch.setattr(run.Episode, "_translate_onscreen", slow)
    episode.start_onscreen()  # returns at once
    answers: list[Path | None] = []
    waiters = [threading.Thread(target=lambda: answers.append(episode.translate_onscreen())) for _ in range(2)]
    for waiter in waiters:
        waiter.start()
    assert answers == []  # the mux side is waiting
    release.set()
    for waiter in waiters:
        waiter.join(5)
    run.wait_onscreen()
    assert answers == [target, target] and calls == [1]  # one translation for everybody


def test_failed_onscreen_translation_gives_no_track_and_no_error(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    episode = _episode(tmp_path)

    def broken(self: run.Episode) -> Path:
        raise RuntimeError("LLM down")

    monkeypatch.setattr(run.Episode, "_translate_onscreen", broken)
    episode.start_onscreen()
    run.wait_onscreen()
    assert episode.translate_onscreen() is None


def test_without_a_background_job_the_translation_is_done_in_place(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    episode = _episode(tmp_path)
    monkeypatch.setattr(run.Episode, "_translate_onscreen", lambda self: tmp_path / "x.json")
    assert episode.translate_onscreen() == tmp_path / "x.json"


# ---- batches of on-screen translation run side by side

class _Client:
    def __init__(self, meet: int = 0) -> None:
        self.meet, self.seen, self.lock = meet, 0, threading.Lock()
        self.together = threading.Event()
        self.prompts: list[str] = []

    def chat_json(self, system: str, user: str, **_: Any) -> dict[str, Any]:
        import json

        with self.lock:
            self.seen += 1
            self.prompts.append(user)
            if self.seen == self.meet:
                self.together.set()
        if self.meet and self.seen <= self.meet:
            assert self.together.wait(5), "the batches did not run at the same time"
        rows = [json.loads(line) for line in user.split("Lines:\n", 1)[1].splitlines()]
        return {"items": [{"i": r["i"], "ru": "RU " + r["en"]} for r in rows]}


def test_onscreen_batches_run_concurrently_with_the_same_result() -> None:
    items = [{"id": n, "kind": "caption", "text": f"TEXT {n}", "start": n, "end": n + 1, "voiced": False, "label": None}
             for n in range(8)]
    one = _Client()
    expected = onscreen.translate_items(items, [], one, batch_size=2, workers=1)
    many = _Client(meet=3)
    got = onscreen.translate_items(items, [], many, batch_size=2, workers=4)
    assert got == expected
    assert sorted(many.prompts) == sorted(one.prompts)  # the same batches and prompts
    assert [i["text_ru"] for i in got] == [f"RU TEXT {n}" for n in range(8)]


# ---- the separation cache goes away after the last mux

def test_separation_cache_is_removed_after_the_final_mux_only(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    muxed: list[list[str]] = []
    _fake_mix_parts(monkeypatch, muxed)
    caplog.set_level(logging.INFO, logger="stt.run")
    cache = _episode(tmp_path).out / "separation"
    cache.mkdir()
    (cache / "voices.x.npy").write_bytes(b"1")
    for engine in ("f5", "teratts"):  # tracks missing: the mux waits and a rerun can reuse the cache
        _episode(tmp_path, engine=engine).mix()
        assert cache.exists()
    _episode(tmp_path, engine="vosk").mix()
    assert muxed and not cache.exists()
    assert "voice separation cache removed" in caplog.text


def test_separation_cache_stays_when_the_mux_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_mix_parts(monkeypatch, [])

    def broken(self: run.Episode) -> None:
        raise RuntimeError("ffmpeg failed")

    monkeypatch.setattr(run.Episode, "mux", broken)
    episode = _episode(tmp_path, planned=["f5"], engine="f5")
    (episode.out / "separation").mkdir()
    with pytest.raises(RuntimeError):
        episode.mix()
    assert (episode.out / "separation").exists()


def test_separate_mode_removes_the_cache_after_the_last_planned_engine(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_mix_parts(monkeypatch, [])
    cache = _episode(tmp_path, tracks="separate", planned=["f5", "vosk"]).out / "separation"
    cache.mkdir()
    _episode(tmp_path, tracks="separate", planned=["f5", "vosk"], engine="f5").mix()
    assert cache.exists()
    _episode(tmp_path, tracks="separate", planned=["f5", "vosk"], engine="vosk").mix()
    assert not cache.exists()


# ---- the compressed video is made beside the voicing

def _video_episode(tmp_path: Path, name: str = "ep01", *, burn: bool = False, engine: str = "f5",
                   compress: bool = True) -> run.Episode:
    episode = _episode(tmp_path, engine=engine)
    episode.media = tmp_path / "S" / f"{name}.mkv"
    episode.out = tmp_path / "out" / name
    episode.out.mkdir(parents=True, exist_ok=True)
    episode.config["mix"]["video"] = {"compress": compress, "target_gb": 2.0, "codec": "hevc_nvenc",
                                      "original_audio_kbps": 160}
    episode.config["on_screen"] = {"burn_in_when_compressing": burn}
    return episode


@pytest.fixture
def encodes(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from stt import video_compress

    state: dict[str, Any] = {"calls": [], "running": 0, "max_running": 0, "release": threading.Event(),
                             "started": threading.Event(), "fail": False}
    lock = threading.Lock()
    state["release"].set()

    def encode(src: Path, out: Path, bitrate: int, codec: str, overlays: Any = None, **_: Any) -> Path:
        with lock:
            state["calls"].append((src.name, out.name))
            state["running"] += 1
            state["max_running"] = max(state["max_running"], state["running"])
        state["started"].set()
        assert state["release"].wait(5)
        with lock:
            state["running"] -= 1
        if state["fail"]:
            raise RuntimeError("nvenc failed")
        out.touch()
        return out

    monkeypatch.setattr(video_compress, "probe", lambda _: {"duration": 3600.0, "video_kbps": 9000.0,
                                                           "width": 1920, "height": 1080})
    monkeypatch.setattr(video_compress, "encode_video", encode)
    run._COMPRESS_JOBS.clear()
    return state


def test_compression_starts_with_the_voicing_and_the_mux_awaits_it_encoding_once(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, encodes: dict[str, Any]) -> None:
    episode = _video_episode(tmp_path)
    encodes["release"].clear()
    muxed: list[Any] = []
    monkeypatch.setattr(stt_mix, "mux_tracks", lambda *a, **k: muxed.append(k["video_source"]))
    started_order: list[str] = []
    monkeypatch.setattr(run.Episode, "start_compression", lambda self, orig=run.Episode.start_compression:
                        (started_order.append("compress"), orig(self))[1])
    for name in ("transcribe", "glossary", "speakers", "translate", "stress", "voiceover", "check", "mix"):
        monkeypatch.setattr(run.Episode, name, lambda self, n=name: None)
    monkeypatch.setattr(run.Episode, "dub", lambda self: started_order.append("dub"))
    episode.args.until = "dub"
    episode.forced_from = 0  # every stage is needed
    episode.run()
    assert started_order == ["compress", "dub"]  # started at the first voicing stage, before it
    assert encodes["started"].wait(5)
    for engine in ("f5", "teratts", "vosk"):
        episode.track(engine).touch()
    result: list[Path | None] = []
    waiter = threading.Thread(target=lambda: result.append(episode.small_video(episode.config["mix"]["video"], 3)))
    waiter.start()
    waiter.join(0.3)
    assert waiter.is_alive() and result == []  # the mux waits for the running encoding
    encodes["release"].set()
    waiter.join(5)
    assert result == [episode.out / "video.hevc_nvenc.3619k.mkv"]
    assert episode.small_video(episode.config["mix"]["video"], 3) == result[0]
    assert len(encodes["calls"]) == 1  # one encoding in all


def test_failed_background_compression_falls_back_to_copying(tmp_path: Path, encodes: dict[str, Any]) -> None:
    episode = _video_episode(tmp_path)
    encodes["fail"] = True
    episode.start_compression()
    assert episode.small_video(episode.config["mix"]["video"], 3) is None  # today's fallback: the video is copied
    assert len(encodes["calls"]) == 1  # no second try


def test_burn_in_off_switches_background_compression_off(tmp_path: Path, encodes: dict[str, Any]) -> None:
    episode = _video_episode(tmp_path, burn=True)
    episode.start_compression()
    assert run._COMPRESS_JOBS == {} and encodes["calls"] == []
    piece = _video_episode(tmp_path, "piece")
    piece.args.start, piece.args.duration = 60.0, 30.0
    piece.start_compression()
    off = _video_episode(tmp_path, "off", compress=False)
    off.start_compression()
    assert run._COMPRESS_JOBS == {} and encodes["calls"] == []


def test_burn_in_path_still_encodes_lazily_in_the_mux(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, encodes: dict[str, Any]) -> None:
    from stt import onscreen_render

    episode = _video_episode(tmp_path, burn=True)
    (episode.out / "onscreen.ru.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(run.Episode, "translate_onscreen", lambda self: self.out / "onscreen.ru.json")
    monkeypatch.setattr(onscreen_render, "load_items", lambda path: [])
    monkeypatch.setattr(onscreen_render, "render_overlays", lambda items, w, h: ["overlay"])
    small = episode.small_video(episode.config["mix"]["video"], 3)
    assert small is not None and ".onscreen-" in small.name and len(encodes["calls"]) == 1


def test_a_season_encodes_one_video_at_a_time(tmp_path: Path, encodes: dict[str, Any]) -> None:
    encodes["release"].clear()
    first, second = _video_episode(tmp_path, "ep01"), _video_episode(tmp_path, "ep02")
    first.start_compression()
    assert encodes["started"].wait(5)
    second.start_compression()  # its job waits for the first
    threading.Event().wait(0.3)
    assert [c[0] for c in encodes["calls"]] == ["ep01.mkv"] and encodes["max_running"] == 1
    encodes["release"].set()
    assert second.small_video(second.config["mix"]["video"], 3) is not None
    assert [c[0] for c in encodes["calls"]] == ["ep01.mkv", "ep02.mkv"] and encodes["max_running"] == 1


# ---- overlaps only when the card has room (gpu.parallel)

def _card(monkeypatch: pytest.MonkeyPatch, total_gb: float | None, free_gb: float | None = None) -> None:
    from stt import gpu_budget

    found = None if total_gb is None else (total_gb * 1024, (total_gb if free_gb is None else free_gb) * 1024)
    monkeypatch.setattr(gpu_budget, "query_vram", lambda: found)
    gpu_budget.reset_cache()


def _run_with_mix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **config: Any) -> tuple[run.Episode, run.Background, list[str]]:
    episode = _episode(tmp_path, engine="f5")
    episode.config.update(config)
    background = run.Background()
    episode.args.mix_background = background
    order: list[str] = []
    out, vo = episode.out, episode.vo_dir

    def stage(name: str, *outputs: Path) -> Any:
        def work(self: run.Episode) -> None:
            order.append(name)
            for output in outputs:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.touch()
        return work

    for name, outputs in {"transcribe": [out / "subs.en.json"], "glossary": [out / "glossary.json"],
                          "speakers": [out / "speakers.llm.json"], "translate": [out / "subs.ru.json"],
                          "dub": [out / "dub.ru.f5.json"], "stress": [out / "stress.json"],
                          "voiceover": [vo / "export" / "track.wav"], "check": [vo / "speech_check.json"],
                          "mix": [episode.track("f5")]}.items():
        monkeypatch.setattr(run.Episode, name, stage(name, *outputs))
    return episode, background, order


@pytest.mark.parametrize("total_gb, mode, in_background", [
    (16, "auto", True), (12, "auto", True), (8, "auto", False), (None, "auto", False),
    (8, "on", True), (16, "off", False)])
def test_mix_runs_beside_the_next_engine_only_when_allowed(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, total_gb: float | None, mode: str, in_background: bool) -> None:
    _card(monkeypatch, total_gb)
    episode, background, order = _run_with_mix(monkeypatch, tmp_path, gpu={"parallel": mode})
    episode.run()
    assert bool(background._threads) is in_background
    background.join()
    assert order[-1] == "mix" and episode.stamp("mix").exists()  # the same stages and marks either way
    assert order == ["transcribe", "glossary", "speakers", "translate", "dub", "stress", "voiceover", "check", "mix"]


def test_mix_stays_in_the_foreground_when_the_card_is_busy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _card(monkeypatch, 16, free_gb=1.0)
    episode, background, _ = _run_with_mix(monkeypatch, tmp_path)  # no gpu section: auto
    episode.run()
    assert not background._threads and episode.stamp("mix").exists()


def test_mix_is_given_the_peak_file_and_transcribe_the_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from stt import transcribe

    episode = _episode(tmp_path, engine="f5")
    episode.config.update(gpu={"parallel": "off"}, ocr={"enabled": True}, modes={"fast": {"asr": "w", "fuse": []}},
                          diarizer="x")
    episode.config["mix"].update(duck="voices")
    episode.args.mode = "fast"
    monkeypatch.setattr(episode, "subtitle_source", lambda: None)
    seen: list[list[str]] = []
    monkeypatch.setattr(transcribe, "main", lambda argv: seen.append(argv))
    episode.transcribe()
    assert seen[0][seen[0].index("--gpu-parallel") + 1] == "off"
    mixed: list[list[str]] = []
    monkeypatch.setattr(stt_mix, "main", lambda argv: (mixed.append(argv), Path(argv[argv.index("--out") + 1]).touch()))
    monkeypatch.setattr(stt_mix, "encode_track", lambda wav, out, *a, **k: out.touch())
    monkeypatch.setattr(run.Episode, "mux_when_ready", lambda self: None)
    episode.mix()
    assert mixed[0][mixed[0].index("--vram-peaks") + 1] == str(episode.out / "logs" / "vram_peaks.json")


@pytest.mark.parametrize("total_gb, mode, starts", [(16, "auto", True), (12, "auto", True), (8, "auto", False),
                                                    (None, "auto", False), (8, "on", True), (16, "off", False)])
def test_compression_starts_early_only_when_allowed_else_in_the_mux(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, encodes: dict[str, Any], total_gb: float | None, mode: str,
        starts: bool) -> None:
    _card(monkeypatch, total_gb)
    episode = _video_episode(tmp_path)
    episode.config["gpu"] = {"parallel": mode}
    episode.start_compression()
    assert bool(run._COMPRESS_JOBS) is starts
    small = episode.small_video(episode.config["mix"]["video"], 3)  # the mux
    assert small == episode.out / "video.hevc_nvenc.3619k.mkv" and small.exists()
    assert len(encodes["calls"]) == 1  # the same video, encoded once, early or lazily


def test_compression_is_not_held_back_by_the_card_when_the_encoder_is_software(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, encodes: dict[str, Any]) -> None:
    _card(monkeypatch, None)
    episode = _video_episode(tmp_path)
    episode.config["mix"]["video"]["codec"] = "libx265"
    episode.start_compression()
    assert len(run._COMPRESS_JOBS) == 1


# ---- 4. the next episode is translated while the current one is voiced; forced stages run once

def _stage_fakes(monkeypatch: pytest.MonkeyPatch, calls: list[tuple[str, str, str]], *, gate: Any = None) -> None:
    """Real ``Episode.run`` and ``needed``; every stage only writes its output and records (episode, stage, engine)."""
    def fake(stage: str) -> Any:
        def stage_func(self: run.Episode) -> None:
            calls.append((self.media.stem, stage, self.engine))
            if gate:
                gate(self, stage)
            for path in self.steps()[stage][1]:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}", encoding="utf-8")
        return stage_func

    for stage in run.STAGES:
        monkeypatch.setattr(run.Episode, stage, fake(stage))
    monkeypatch.setattr(run.Episode, "start_compression", lambda self: None)


def _args(**over: Any) -> argparse.Namespace:
    base: dict[str, Any] = dict(season_glossary=None, force=None, until="voiceover", engine="f5", start=None, duration=None)
    return argparse.Namespace(**{**base, **over})


def _season(tmp_path: Path, n: int = 3, *, ready: bool = True) -> list[Path]:
    """n episodes; with ``ready`` the stages up to speakers are done (as after run_season_voices)."""
    files = [tmp_path / "S" / f"e{i}.mkv" for i in range(1, n + 1)]
    if ready:
        for media in files:
            episode = run.Episode(media, tmp_path / "out", _args(), {})
            for stage in run.STAGES[:3]:
                for path in episode.steps()[stage][1]:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("{}", encoding="utf-8")
                episode.stamp(stage).parent.mkdir(parents=True, exist_ok=True)
                episode.stamp(stage).touch()
    return files


def _guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """A deadlock fails fast: an Event wait without a limit that is not set within 10 s fails the test."""
    original = threading.Event.wait
    timeouts: list[str] = []

    def wait(self: threading.Event, timeout: float | None = None) -> bool:
        if timeout is not None:
            return original(self, timeout)
        if not original(self, 10):
            timeouts.append(threading.current_thread().name)
            raise TimeoutError("an event of run_lanes was never set")
        return True

    monkeypatch.setattr(threading.Event, "wait", wait)


def test_next_episode_is_translated_while_the_current_is_voiced(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _guard(monkeypatch)
    calls: list[tuple[str, str, str]] = []
    _stage_fakes(monkeypatch, calls)
    files = _season(tmp_path)
    run.run_lanes(files, tmp_path / "out", _args(), {}, ["f5"])
    order = [(m, s) for m, s, _ in calls]
    assert order.count(("e2", "translate")) == 1 and order.count(("e3", "translate")) == 1
    # e2 is translated once e1's shared stages are done (the lane is starting e1's engines; which of the two threads
    # records its call first is not fixed) and before e2's own voicing; e3 likewise after e2's
    assert order.index(("e1", "translate")) < order.index(("e2", "translate")) < order.index(("e2", "dub"))
    assert order.index(("e2", "translate")) < order.index(("e3", "translate")) < order.index(("e3", "dub"))
    assert order.index(("e1", "voiceover")) < order.index(("e3", "translate"))  # one episode ahead at most


def test_lane_waits_for_the_lookahead(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _guard(monkeypatch)
    calls: list[tuple[str, str, str]] = []
    release = threading.Event()
    running: list[str] = []

    def gate(episode: run.Episode, stage: str) -> None:
        if episode.media.stem == "e2" and stage == "translate":
            running.append("translating")
            assert release.wait(5)
            running.append("translated")
        if episode.media.stem == "e2" and stage == "dub":
            running.append("e2 dub")

    _stage_fakes(monkeypatch, calls, gate=gate)
    files = _season(tmp_path, 2)
    original = run.Episode.voiceover

    def slow_voiceover(self: run.Episode) -> None:  # e1 voicing lasts until e2's translation has started
        original(self)
        if self.media.stem == "e1":
            deadline = threading.Event()
            for _ in range(500):
                if running:
                    break
                deadline.wait(0.01)
            threading.Timer(0.2, release.set).start()

    monkeypatch.setattr(run.Episode, "voiceover", slow_voiceover)
    run.run_lanes(files, tmp_path / "out", _args(), {}, ["f5"])
    assert running == ["translating", "translated", "e2 dub"]


def test_episode_needing_a_gpu_stage_is_not_translated_ahead(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                            caplog: pytest.LogCaptureFixture) -> None:
    _guard(monkeypatch)
    calls: list[tuple[str, str, str]] = []
    _stage_fakes(monkeypatch, calls)
    files = _season(tmp_path, 2, ready=False)
    first = run.Episode(files[0], tmp_path / "out", _args(), {})
    for stage in run.STAGES[:3]:  # e1 is ready, e2 is not
        for path in first.steps()[stage][1]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")
        first.stamp(stage).parent.mkdir(parents=True, exist_ok=True)
        first.stamp(stage).touch()
    with caplog.at_level(logging.INFO):
        run.run_lanes(files, tmp_path / "out", _args(), {}, ["f5"])
    assert "not translated ahead" in caplog.text
    order = [(m, s) for m, s, _ in calls]
    assert order.index(("e2", "transcribe")) < order.index(("e2", "translate"))
    assert order.index(("e1", "dub")) < order.index(("e2", "transcribe"))  # done by the lane, after e1


@pytest.mark.parametrize("name", ["config", "single", "until", "force"])
def test_lookahead_is_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str) -> None:
    _guard(monkeypatch)
    calls: list[tuple[str, str, str]] = []
    _stage_fakes(monkeypatch, calls)
    files = _season(tmp_path, 1 if name == "single" else 2)
    config: dict[str, Any] = {"overlap_episodes": False} if name == "config" else {}
    args = _args(until="speakers" if name == "until" else "voiceover", force="translate" if name == "force" else None)
    assert run.lookahead_enabled(files, args, config) is False
    threads_before = threading.active_count()
    run.run_lanes(files, tmp_path / "out", args, config, ["f5"])
    assert threading.active_count() == threads_before
    if name == "until":
        assert not [c for c in calls if c[1] == "translate"]  # nothing past speakers


def test_error_in_the_lookahead_stops_the_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _guard(monkeypatch)
    calls: list[tuple[str, str, str]] = []

    def gate(episode: run.Episode, stage: str) -> None:
        if episode.media.stem == "e2" and stage == "translate":
            raise RuntimeError("translation exploded")

    _stage_fakes(monkeypatch, calls, gate=gate)
    files = _season(tmp_path)
    with pytest.raises(RuntimeError, match="translation exploded"):
        run.run_lanes(files, tmp_path / "out", _args(), {}, ["f5"])
    assert not [c for c in calls if c[0] == "e3" and c[1] == "dub"]


def test_error_in_the_lane_releases_the_lookahead(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _guard(monkeypatch)
    calls: list[tuple[str, str, str]] = []

    def gate(episode: run.Episode, stage: str) -> None:
        if episode.media.stem == "e1" and stage == "voiceover":
            raise RuntimeError("voicing exploded")

    _stage_fakes(monkeypatch, calls, gate=gate)
    files = _season(tmp_path)
    for parallel in (False, True):
        calls.clear()
        with pytest.raises(RuntimeError, match="voicing exploded"):
            run.run_lanes(files, tmp_path / "out", _args(), {"voiceover": {"parallel_cpu": parallel}}, ["f5", "vosk"])
        assert not [c for c in calls if c[0] == "e3" and c[1] == "dub"]
    assert threading.active_count() <= 2  # no thread left behind


@pytest.mark.parametrize("engines,force,expected", [
    (["f5"], "translate", 1), (["f5", "teratts"], "translate", 1), (["f5", "vosk"], "translate", 1),
    (["f5", "teratts"], "glossary", 1)])
def test_forced_shared_stage_runs_once_per_episode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                   engines: list[str], force: str, expected: int) -> None:
    _guard(monkeypatch)
    calls: list[tuple[str, str, str]] = []
    _stage_fakes(monkeypatch, calls)
    files = _season(tmp_path, 1)
    run.run_lanes(files, tmp_path / "out", _args(force=force, until="mix"), {"voiceover": {"parallel_cpu": True}}, engines)
    assert len([c for c in calls if c[1] == force]) == expected
    assert len([c for c in calls if c[1] == "translate"]) == 1
    for engine in engines:  # the later stages still run for every engine
        assert ("e1", "dub", engine) in calls and ("e1", "mix", engine) in calls


def test_force_of_an_engine_stage_still_applies_per_engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _guard(monkeypatch)
    calls: list[tuple[str, str, str]] = []
    _stage_fakes(monkeypatch, calls)
    files = _season(tmp_path, 1)
    run.run_lanes(files, tmp_path / "out", _args(until="mix"), {}, ["f5", "teratts"])
    calls.clear()
    run.run_lanes(files, tmp_path / "out", _args(until="mix", force="dub"), {}, ["f5", "teratts"])
    assert {(s, e) for _, s, e in calls if s == "dub"} == {("dub", "f5"), ("dub", "teratts")}


def test_a_failure_before_the_lanes_start_releases_the_lookahead(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import sys

    _guard(monkeypatch)
    calls: list[tuple[str, str, str]] = []
    _stage_fakes(monkeypatch, calls)
    files = _season(tmp_path)
    monkeypatch.setitem(sys.modules, "voiceover.engine", None)  # the two-lane setup fails at its import
    with pytest.raises(ImportError):
        run.run_lanes(files, tmp_path / "out", _args(), {"voiceover": {"parallel_cpu": True}}, ["f5", "vosk"])
    assert not any(t.name == "lookahead" and t.is_alive() for t in threading.enumerate())


def test_no_new_engine_starts_after_the_lookahead_failed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _guard(monkeypatch)
    calls: list[tuple[str, str, str]] = []
    failed = threading.Event()

    def gate(episode: run.Episode, stage: str) -> None:
        if episode.media.stem == "e2" and stage == "translate":
            failed.set()
            raise RuntimeError("translation exploded")
        if episode.media.stem == "e1" and stage == "mix" and episode.engine == "f5":
            failed.wait(5)  # f5 of e1 ends only after the lookahead failed

    _stage_fakes(monkeypatch, calls, gate=gate)
    files = _season(tmp_path)
    with pytest.raises(RuntimeError, match="translation exploded"):
        run.run_lanes(files, tmp_path / "out", _args(until="mix"), {"voiceover": {"parallel_cpu": False}}, ["f5", "teratts"])
    assert not [c for c in calls if c[2] == "teratts" and c[1] in ("dub", "voiceover")]


def test_separation_cleanup_keeps_the_compact_vocals(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_mix_parts(monkeypatch, [])
    cache = _episode(tmp_path, planned=["f5"]).out / "separation"
    cache.mkdir()
    (cache / "voices.x.npy").write_bytes(b"1")
    (cache / stt_mix.VOCALS_16K).write_bytes(b"2")
    _episode(tmp_path, planned=["f5"], engine="f5").mix()
    assert sorted(p.name for p in cache.iterdir()) == [stt_mix.VOCALS_16K]  # stt.review reads it later


def test_keep_separation_cache_keeps_every_stem(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_mix_parts(monkeypatch, [])
    episode = _episode(tmp_path, planned=["f5"], engine="f5")
    episode.config["mix"]["keep_separation_cache"] = True
    cache = episode.out / "separation"
    cache.mkdir()
    (cache / "voices.x.npy").write_bytes(b"1")
    episode.mix()
    assert (cache / "voices.x.npy").exists()


def test_block_minutes_reaches_the_mix_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[list[str]] = []
    _fake_mix_parts(monkeypatch, [])
    monkeypatch.setattr(stt_mix, "main", lambda argv: (calls.append(argv),
                                                      Path(argv[argv.index("--out") + 1]).touch()))
    episode = _episode(tmp_path, planned=["f5"], engine="f5")
    episode.mix()
    assert "--block-minutes" not in calls[-1]
    episode.config["mix"]["block_minutes"] = 15
    episode.mix()
    assert calls[-1][calls[-1].index("--block-minutes") + 1] == "15"


# ---- review fixes: the compact vocals, the compression gate, the mix RAM of a film, the speech check cache

def test_mix_records_the_source_of_the_compact_vocals(separator: type[FakeSeparator], tmp_path: Path) -> None:
    import json

    n = RATE * 3
    original = (np.random.default_rng(5).standard_normal((n, 2)) * 0.2).astype(np.float32)
    media, voice = tmp_path / "ep.wav", tmp_path / "voice.wav"
    sf.write(str(media), original, RATE, subtype="FLOAT")
    sf.write(str(voice), np.zeros(n, np.float32), RATE, subtype="FLOAT")
    stt_mix.main([str(media), str(voice), "--sample-rate", str(RATE), "--full-duration", "--duck-voices-only",
                  "--separation-cache", str(tmp_path / "sep"), "--out", str(tmp_path / "a.wav")])
    meta = json.loads((tmp_path / "sep" / stt_mix.VOCALS_16K_META).read_text(encoding="utf-8"))
    assert meta["media_path"] == str(media.resolve()) and meta["media_size"] == media.stat().st_size
    assert meta["start_s"] == 0.0 and meta["separation_version"] == stt_mix.SEPARATION_VERSION
    assert abs(meta["duration_s"] - 3.0) < 0.01


def test_separation_cleanup_keeps_the_vocals_metadata_and_files_being_written(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_mix_parts(monkeypatch, [])
    cache = _episode(tmp_path, planned=["f5"]).out / "separation"
    cache.mkdir()
    for name in ("voices.x.npy", stt_mix.VOCALS_16K, stt_mix.VOCALS_16K_META, "voices.x.123.456.partial",
                 "vocals.16k.123.456.partial.wav"):
        (cache / name).write_bytes(b"1")
    _episode(tmp_path, planned=["f5"], engine="f5").mix()
    assert sorted(p.name for p in cache.iterdir()) == sorted([
        stt_mix.VOCALS_16K, stt_mix.VOCALS_16K_META, "voices.x.123.456.partial", "vocals.16k.123.456.partial.wav"])


def test_separation_cleanup_survives_a_folder_that_cannot_be_removed(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_mix_parts(monkeypatch, [])
    cache = _episode(tmp_path, planned=["f5"]).out / "separation"
    cache.mkdir()
    (cache / "voices.x.npy").write_bytes(b"1")

    def busy(self: Path) -> None:
        raise OSError("directory not empty")  # another lane wrote into it meanwhile

    monkeypatch.setattr(Path, "rmdir", busy)
    _episode(tmp_path, planned=["f5"], engine="f5").mix()  # no exception
    assert cache.exists() and not (cache / "voices.x.npy").exists()


def test_early_compression_asks_the_episode_gpu_overlap(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                        encodes: dict[str, Any]) -> None:
    from stt import gpu_budget

    asked: list[tuple[str, bool]] = []
    monkeypatch.setattr(run.Episode, "gpu_overlap",
                        lambda self, name, *, uses_gpu=True: asked.append((name, uses_gpu)) or False)
    monkeypatch.setattr(gpu_budget, "allow_overlap", lambda *a, **k: pytest.fail("bypassed gpu_overlap"))
    episode = _video_episode(tmp_path)
    episode.start_compression()
    assert asked == [("compress", True)] and not run._COMPRESS_JOBS
    episode.config["mix"]["video"]["codec"] = "libx265"
    episode.start_compression()
    assert asked[-1] == ("compress", False)


@pytest.mark.parametrize("episode_min, block, expected", [(120.0, None, 120.0), (120.0, 5, 15.0), (120.0, 15, 30.0),
                                                          (8.0, 5, 8.0), (None, 15, None)])
def test_mix_waits_for_the_ram_of_its_blocks_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                  episode_min: float | None, block: float | None,
                                                  expected: float | None) -> None:
    from stt import gpu_budget

    _fake_mix_parts(monkeypatch, [])
    waited: list[float | None] = []
    monkeypatch.setattr(gpu_budget, "wait_for_mix_ram", lambda minutes, label="", **k: waited.append(minutes) or True)
    monkeypatch.setattr(run.Episode, "episode_minutes", lambda self: episode_min)
    episode = _episode(tmp_path, planned=["f5"], engine="f5")
    if block is not None:
        episode.config["mix"]["block_minutes"] = block
    episode.mix()
    assert waited == [expected]


def test_speech_check_results_survive_a_new_dubbing_script(tmp_path: Path) -> None:
    import json

    episode = _episode(tmp_path, planned=["f5"], engine="f5")
    assert "speech_check.json" in episode.KEPT_ON_RESET
    episode.vo_dir.mkdir(parents=True)
    (episode.out / "dub.ru.f5.json").write_text("[]", encoding="utf-8")
    (episode.vo_dir / "cues.json").write_text(json.dumps({"source_sha256": "old"}), encoding="utf-8")
    (episode.vo_dir / "speech_check.json").write_text('{"clips": []}', encoding="utf-8")
    (episode.vo_dir / "schedule1.json").write_text("{}", encoding="utf-8")
    episode._reset_voiceover_dir()
    assert sorted(p.name for p in episode.vo_dir.iterdir()) == ["speech_check.json"]
    assert (episode.vo_dir / "speech_check.json").read_text(encoding="utf-8") == '{"clips": []}'


@pytest.mark.parametrize("force, user_force, forced", [(None, None, False), ("check", None, True),
                                                       ("transcribe", None, True), ("voiceover", None, True),
                                                       ("mix", None, False), (None, "dub", True),
                                                       ("check", "mix", False)])
def test_speech_check_is_forced_with_the_users_force(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                     force: str | None, user_force: str | None,
                                                     forced: bool) -> None:
    episode = _episode(tmp_path, planned=["f5"], engine="f5")
    episode.config["review"] = False
    episode.args.force = force
    if user_force is not None:
        episode.args.user_force = user_force
    calls: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(episode, "_module", lambda name, module, argv, *a, **k: calls.append((module, argv)))
    episode.check()
    assert calls[0][0] == "voiceover.speech_check" and ("--force" in calls[0][1]) is forced
