"""Wave 0 fixes: show profiles in the season voices (B1), line genders after them (B2), stale person prints (B4a),
voice-print spaces in the bank (B4b), child voices in the gender override (B7), the ASR copy after subtitles_first (N6)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stt import line_gender, run, season_voices, voice_bank
from stt.runner import load_json, save_json
from stt.voice_bank import VoiceBank

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- B1: per-show season voices
def _shows_config() -> dict[str, Any]:
    return {
        "season_voices": {"enabled": True, "min_words": 50, "model": "base-model"},
        "subtitles": {"short_hint_repair": False},
        "shows": {
            "anime": {"settings": {"season_voices": {"enabled": False}}},
            "survivor": {"settings": {"season_voices": {"min_words": 7, "model": "survivor-model"},
                                      "subtitles": {"short_hint_repair": True}}},
        },
    }


class FakeEpisode:
    calls: list[str] = []

    def __init__(self, media: Path, out_root: Path, args: argparse.Namespace, config: dict[str, Any],
                 lock: Any = None) -> None:
        self.media, self.out = media, out_root / media.stem
        self.season_voices = out_root / "season.npz"

    def run(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "speakers.json").touch()
        FakeEpisode.calls.append(f"run:{self.media.stem}")

    def stamp(self, stage: str) -> Path:
        return self.out / ".stages" / stage

    def named_after_translation(self) -> bool:
        return False

    def run_line_gender(self) -> None:
        FakeEpisode.calls.append(f"line_gender:{self.media.stem}")


def _videos(tmp_path: Path) -> list[Path]:
    files = []
    for folder, name in (("anime", "a1"), ("survivor", "s1")):
        (tmp_path / folder).mkdir(exist_ok=True)
        media = tmp_path / folder / f"{name}.mkv"
        media.touch()
        files.append(media)
    return files


def test_season_voices_files_follow_each_show(tmp_path: Path) -> None:
    files = _videos(tmp_path)
    args = argparse.Namespace(no_season_voices=False, show=None)
    assert [p.stem for p in run.season_voices_files(files, _shows_config(), args)] == ["s1"]
    args.no_season_voices = True
    assert run.season_voices_files(files, _shows_config(), args) == []
    # a resolved single config still works as before
    assert run.season_voices_enabled({"season_voices": {"enabled": True}}, argparse.Namespace())


def test_run_season_voices_uses_the_show_settings_and_skips_shows_without_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = _videos(tmp_path)
    FakeEpisode.calls = []
    seen: dict[str, Any] = {}
    models: list[str] = []

    def apply(every: list[Path], targets: list[Path], voices: Path, **kwargs: Any) -> dict[str, Any]:
        seen.update(targets=[p.name for p in targets], **kwargs)
        return {p.name: season_voices.Result("unchanged", "") for p in targets}

    monkeypatch.setattr(run, "Episode", FakeEpisode)
    monkeypatch.setattr(season_voices, "apply_season", apply)
    monkeypatch.setattr(run, "season_voices_model",
                        lambda cfg: models.append(cfg["season_voices"]["model"]) or cfg["season_voices"]["model"])
    args = argparse.Namespace(until="mix", force=None, engine="vosk", show=None, no_season_voices=False)
    run.run_season_voices(files, tmp_path / "work", args, _shows_config(), ["vosk"])
    assert FakeEpisode.calls == ["run:s1"]  # the anime episode never goes through the stage
    assert seen["targets"] == ["s1"]
    assert seen["model"] == "survivor-model" and models == ["survivor-model"]
    assert seen["min_words"] == 7 and seen["short_hint_repair"] is True


def test_run_all_calls_the_stage_only_for_shows_that_have_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = _videos(tmp_path)
    calls: dict[str, Any] = {}
    monkeypatch.setattr(run, "check_paid_steps", lambda cfg: None)
    monkeypatch.setattr(run, "check_subscription", lambda cfg: None)
    monkeypatch.setattr("stt.preflight.missing_envs", lambda *a, **k: [])
    monkeypatch.setattr(run, "run_lanes", lambda files, *a, **k: calls.setdefault("lanes", [p.stem for p in files]))
    monkeypatch.setattr(run, "run_season_voices",
                        lambda files, *a, **k: calls.setdefault("season", [p.stem for p in files]))
    fetched: list[str] = []
    monkeypatch.setattr(run, "fetch_voice_model", lambda cfg: fetched.append(cfg["season_voices"]["model"]))

    def args() -> argparse.Namespace:
        return argparse.Namespace(download_voice_model=True, season_voices_only=False, engine="vosk", until="mix",
                                  no_season_voices=False, show=None, prepare=False)

    run.run_all(args(), _shows_config(), files, tmp_path / "work")
    assert calls == {"season": ["s1"], "lanes": ["a1", "s1"]} and fetched == ["survivor-model"]

    calls.clear()
    fetched.clear()
    run.run_all(args(), _shows_config(), files[:1], tmp_path / "work")  # anime only: no stage, no download
    assert calls == {"lanes": ["a1"]} and fetched == []


# ---------------------------------------------------------------- B2: line genders again after the stage
def test_line_gender_runs_before_subtitles_first_on_a_changed_transcript(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import subtitles_first

    (tmp_path / "survivor").mkdir()
    media = tmp_path / "survivor" / "s1.mkv"
    media.touch()
    FakeEpisode.calls = []
    monkeypatch.setattr(run, "Episode", FakeEpisode)
    monkeypatch.setattr(season_voices, "apply_season",
                        lambda every, targets, voices, **_: {p.name: season_voices.Result("applied") for p in targets})
    monkeypatch.setattr(season_voices, "summary", lambda *a: "")
    monkeypatch.setattr(run, "season_voices_model", lambda cfg: "m")
    monkeypatch.setattr(subtitles_first, "apply_subtitles_first",
                        lambda folder, *a, **k: FakeEpisode.calls.append(f"subtitles_first:{folder.name}"))
    monkeypatch.setattr(run, "refresh_acoustic", lambda out, *a, **k: FakeEpisode.calls.append(f"acoustic:{out.name}"))
    config = _shows_config()
    config["shows"]["survivor"]["settings"]["show"] = {"subtitles_first": True}
    args = argparse.Namespace(until="mix", force=None, engine="vosk", show=None, no_season_voices=False)
    run.run_season_voices([media], tmp_path / "work", args, config, ["vosk"])
    # subs.en.json untouched by the fake subtitles_first: acoustic.json is written once, before line_gender
    assert FakeEpisode.calls == ["run:s1", "acoustic:s1", "line_gender:s1", "subtitles_first:s1"]
    assert (tmp_path / "work" / "s1" / ".stages" / "speakers").exists()



def test_acoustic_refreshes_before_line_gender_and_again_after_changed_subtitles(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import subtitles_first

    (tmp_path / "survivor").mkdir()
    media = tmp_path / "survivor" / "s1.mkv"
    media.touch()
    FakeEpisode.calls = []
    seen: dict[str, Any] = {}

    def apply(every: list[Path], targets: list[Path], voices: Path, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {p.name: season_voices.Result("applied") for p in targets}

    def rebuild(folder: Path, *a: Any, **k: Any) -> bool:
        (folder / "subs.en.json").write_text('[{"index": 1}]', encoding="utf-8")
        FakeEpisode.calls.append(f"subtitles_first:{folder.name}")
        return True

    monkeypatch.setattr(run, "Episode", FakeEpisode)
    monkeypatch.setattr(season_voices, "apply_season", apply)
    monkeypatch.setattr(season_voices, "summary", lambda *a: "")
    monkeypatch.setattr(run, "season_voices_model", lambda cfg: "m")
    monkeypatch.setattr(subtitles_first, "apply_subtitles_first", rebuild)
    monkeypatch.setattr(run, "refresh_acoustic", lambda out, *a, **k: FakeEpisode.calls.append(f"acoustic:{out.name}"))
    config = _shows_config()
    config["shows"]["survivor"]["settings"]["show"] = {"subtitles_first": True}
    config["shows"]["survivor"]["settings"]["season_voices"]["dissolve_reject"] = 0.52
    args = argparse.Namespace(until="mix", force=None, engine="vosk", show=None, no_season_voices=False)
    run.run_season_voices([media], tmp_path / "work", args, config, ["vosk"])
    assert FakeEpisode.calls == ["run:s1", "acoustic:s1", "line_gender:s1", "subtitles_first:s1", "acoustic:s1"]
    assert seen["dissolve_reject"] == pytest.approx(0.52)

def _episode(tmp_path: Path, config: dict[str, Any]) -> run.Episode:
    media = tmp_path / "e1.mkv"
    media.touch()
    return run.Episode(media, tmp_path / "work", argparse.Namespace(season_glossary=None, force=None, until="mix"),
                       config)


def test_run_line_gender_needs_audio_and_follows_the_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(run.Episode, "_module", lambda self, name, module, argv, **k: calls.append(argv))
    monkeypatch.setattr(run.Episode, "_host_speakers", lambda self: ["S01"])
    episode = _episode(tmp_path, {"line_gender": {"enabled": True, "override": False}})
    episode.run_line_gender()
    assert calls == []  # no audio.wav (a test folder): skipped quietly
    episode.out.mkdir(parents=True, exist_ok=True)
    (episode.out / "audio.wav").touch()
    episode.run_line_gender()
    assert calls == [[str(episode.out), "--skip-speakers", "S01", "--voice-override", "0"]]
    calls.clear()
    _episode(tmp_path, {"line_gender": False}).run_line_gender()
    assert calls == []


# ---------------------------------------------------------------- B7: child voices
def test_adult_female_share_ignores_child_voices() -> None:
    assert line_gender.adult_female_share([0.1, 0.1, 0.8]) is None  # a child: no say, not "90 % male"
    assert line_gender.adult_female_share([0.0, 0.0, 0.3]) is None
    assert line_gender.adult_female_share([0.3, 0.1, 0.6]) is None
    assert line_gender.adult_female_share([0.6, 0.2, 0.2]) == pytest.approx(0.75)
    assert line_gender.adult_female_share(np.array([0.1, 0.7, 0.2])) == pytest.approx(0.125)


def test_anime_turns_the_voice_override_off_and_survivor_keeps_it() -> None:
    from stt.config import apply_show

    config = json.loads((REPO / "stt_config.json").read_text(encoding="utf-8"))
    anime = apply_show(config, "anime")["line_gender"]
    assert anime["override"] is False and anime.get("enabled", True) is True
    assert config["line_gender"]["override"] is True


# ---------------------------------------------------------------- B4a / N6 in the season voices stage
def _season(tmp_path: Path) -> list[Path]:
    from tests.test_season_voices import make_episode

    root = tmp_path / "work"
    e1 = make_episode(root, "e1", [("X", "A", 12), ("X", "B", 8), ("X", "A", 10), ("Y", "B", 12), ("Z", "C", 15)],
                      {"X": "Alice Smith", "Y": "Bob Jones", "Z": None}, seed=1)
    e2 = make_episode(root, "e2", [("P", "A", 40), ("Q", "B", 40), ("P", "A", 20)],
                      {"P": "Alice Smith", "Q": "Bob Jones"}, seed=2)
    e3 = make_episode(root, "e3", [("P", "A", 30), ("Q", "B", 30)], {"P": "Alice", "Q": "Bob"}, seed=3)
    return [e1, e2, e3]


def test_person_cards_with_other_words_are_marked_stale(tmp_path: Path) -> None:
    from tests.test_season_voices import MODEL

    season = _season(tmp_path)
    voices = season_voices.build_voices(season, MODEL, 20)
    assert season_voices.apply_episode(season[0], voices, model=MODEL).status == "applied"
    cards = {c.get("name") or c["diarizer_label"]: c for c in load_json(season[0] / "speakers.json")}
    assert cards["Alice Smith"]["embedding_stale"] is True and cards["Alice Smith"]["embedding"]  # print kept
    assert cards["Bob Jones"]["embedding_stale"] is True  # Bob took words of Alice's cluster
    assert "embedding_stale" not in cards["Z"]  # an unnamed cluster keeps its own words and print
    # e3: clean clusters, the words of each person stay the same (the first pass made two cues of each 30-word run;
    # the fixture counts runs, so its cards say what the transcription would have said)
    cards_e3 = load_json(season[2] / "speakers.json")
    for card in cards_e3:
        card["cues"] = 2
    save_json(season[2] / "speakers.json", cards_e3)
    assert season_voices.apply_episode(season[2], voices, model=MODEL).status == "applied"
    e3 = load_json(season[2] / "speakers.json")
    assert all(not c.get("embedding_stale") for c in e3)


def test_line_gender_after_the_stage_does_not_make_it_apply_again(tmp_path: Path) -> None:
    from tests.test_season_voices import MODEL

    season = _season(tmp_path)
    voices = season_voices.build_voices(season, MODEL, 20)
    assert season_voices.apply_episode(season[0], voices, model=MODEL).status == "applied"
    records = load_json(season[0] / "subs.en.json")  # stt.line_gender heard a line of another gender
    records[0].update(gender="female", gender_by_voice=True)
    save_json(season[0] / "subs.en.json", records)
    assert season_voices.apply_episode(season[0], voices, model=MODEL).status == "unchanged"


def test_same_as_current_compares_the_asr_copy_after_subtitles_first(tmp_path: Path) -> None:
    from tests.test_season_voices import MODEL

    season = _season(tmp_path)
    voices = season_voices.build_voices(season, MODEL, 20)
    assert season_voices.apply_episode(season[0], voices, model=MODEL).status == "applied"
    folder = season[0]
    report = load_json(folder / season_voices.REPORT)
    report.pop("output")  # a report of an older program: the files are compared
    save_json(folder / season_voices.REPORT, report)
    stage_cues = load_json(folder / "subs.en.json")
    save_json(folder / "subs.en.asr.json", stage_cues)
    save_json(folder / "subs.en.json", [{"index": 1, "start": 0, "end": 900, "duration": 900, "text": ["Sub."]}])
    save_json(folder / "subtitles_first.json", {"used": True})
    assert season_voices.apply_episode(folder, voices, model=MODEL).status == "unchanged"
    save_json(folder / "subtitles_first.json", {"used": False})  # the subtitles were not used: subs.en.json counts
    assert season_voices.apply_episode(folder, voices, model=MODEL).status == "applied"


# ---------------------------------------------------------------- B4: the bank
def _vec(seed: int) -> list[float]:
    return list(np.random.default_rng(seed).standard_normal(16))


def _card(sid: str, name: str | None, emb: list[float] | None, **extra: Any) -> dict[str, Any]:
    return {"id": sid, "name": name, "gender": "female", "speech_s": 60.0, "llm_confidence": 0.9,
            "name_source": "subtitles", "embedding": emb, "cues": 6, "words": 60, **extra}


def test_prints_record_their_model_and_other_models_are_not_compared(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STT_SPEAKER_CHECKPOINT", raising=False)
    assert voice_bank.embedding_model_name() == "pyannote"
    assert voice_bank.embedding_model_name(argparse.Namespace(runtime=object())) == "resnet293-ft"
    bank = VoiceBank(tmp_path / "bank.json")
    bank.add_episode("e1", [_card("S01", "Alice Smith", _vec(1))], [])
    bank.add_episode("e2", [_card("S01", "Alice Smith", _vec(1))], [], embedding_model="resnet293-ft")
    legacy = {k: v for k, v in bank.prints[0].items() if k != "embedding_model"}
    bank.data["prints"].append({**legacy, "episode": "e0"})  # a print of an older bank: pyannote
    assert bank.prints[0]["embedding_model"] == "pyannote" and bank.prints[1]["embedding_model"] == "resnet293-ft"
    assert [m["episode"] for m in bank.match(_vec(1), "e9")] in (["e1"], ["e0"])
    assert {m["episode"] for m in bank.match(_vec(1), "e9", embedding_model="resnet293-ft")} == {"e2"}
    assert bank.match(_vec(1), "e9", embedding_model="other") == []
    bank.add_episode("e3", [_card("S02", None, _vec(2), identity="V01")], [], embedding_model="resnet293-ft")
    assert bank.match_identities(_vec(2), "e9") == []
    assert [m["identity"] for m in bank.match_identities(_vec(2), "e9", embedding_model="resnet293-ft")] == ["V01"]


def test_recheck_never_compares_two_models() -> None:
    bank = VoiceBank(Path("unused.json"))
    voice = _vec(5)
    bank.add_episode("e1", [_card("S01", "Jaclyn Schultz", voice)], [])
    for k in (2, 3):  # two other episodes know the voice as Right Name, but in another model's space
        bank.add_episode(f"e{k}", [_card("S01", "Baylor Wilson", voice)], [], embedding_model="resnet293-ft")
    assert voice_bank.recheck(bank) == []
    for print_ in bank.prints:
        print_["embedding_model"] = "pyannote"
    assert [s["suggested"] for s in voice_bank.recheck(bank)] == ["Baylor Wilson"]


def _refresh_folder(tmp_path: Path, stale: bool) -> Path:
    import soundfile as sf

    folder = tmp_path / "E01"
    folder.mkdir(exist_ok=True)
    card = _card("S01", "Alice Smith", [1.0] + [0.0] * 7, cues=6, words=60, season_voice=True)
    if stale:
        card["embedding_stale"] = True
    cues = [{"start": (6 * k) * 1000, "end": (6 * k + 5) * 1000, "speaker": "S01", "text": ["w"]} for k in range(6)]
    save_json(folder / "speakers.json", [card])
    save_json(folder / "subs.en.json", cues)
    sf.write(str(folder / "audio.wav"), np.zeros(16_000 * 40, dtype=np.float32), 16_000)
    return folder


def test_refresh_episode_recomputes_a_stale_print_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STT_SPEAKER_CHECKPOINT", raising=False)
    folder = _refresh_folder(tmp_path, stale=True)
    calls: list[int] = []

    def embed(audio: np.ndarray, rate: int) -> np.ndarray:
        calls.append(1)
        return np.ones(8) / np.sqrt(8)

    bank_path = tmp_path / "bank.json"
    assert voice_bank.refresh_episode(bank_path, folder, embed=embed) == 1
    first = len(calls)
    assert first == 6
    print_ = VoiceBank.load(bank_path).prints[0]
    assert print_["embedding"] == pytest.approx([1 / np.sqrt(8)] * 8, abs=1e-5)  # from its own cues, not the old one
    assert print_["embedding_model"] == "pyannote" and print_["words"] == 60
    assert load_json(folder / "speakers.json")[0]["embedding_stale"] is True  # speakers.json is not touched
    voice_bank.refresh_episode(bank_path, folder, embed=embed)
    assert len(calls) == first  # the fresh print of the same words is reused


def test_refresh_episode_keeps_a_fresh_card_print(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STT_SPEAKER_CHECKPOINT", raising=False)
    folder = _refresh_folder(tmp_path, stale=False)
    bank_path = tmp_path / "bank.json"

    def embed(audio: np.ndarray, rate: int) -> np.ndarray:
        raise AssertionError("a card with its own print needs no audio")

    voice_bank.refresh_episode(bank_path, folder, embed=embed)
    assert VoiceBank.load(bank_path).prints[0]["embedding"] == [1.0] + [0.0] * 7


def test_mixed_show_force_preserves_force_for_non_season_voices_show(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = _videos(tmp_path)
    seen: list[tuple[str, str | None, str]] = []

    class RecordingEpisode(FakeEpisode):
        def __init__(self, media: Path, out_root: Path, args: argparse.Namespace, config: dict[str, Any],
                     lock: Any = None) -> None:
            super().__init__(media, out_root, args, config, lock)
            self.args = args
            self._force = args.force
            self._until = args.until

        def run(self) -> None:
            super().run()
            seen.append((self.media.stem, self._force, self._until))

    monkeypatch.setattr(run, "Episode", RecordingEpisode)
    monkeypatch.setattr(run, "check_paid_steps", lambda cfg: None)
    monkeypatch.setattr(run, "check_subscription", lambda cfg: None)
    monkeypatch.setattr(run, "wait_onscreen", lambda: None)
    monkeypatch.setattr("stt.preflight.missing_envs", lambda *a, **k: [])
    monkeypatch.setattr(season_voices, "apply_season",
                        lambda every, targets, voices, **_: {p.name: season_voices.Result("unchanged") for p in targets})
    monkeypatch.setattr(run, "season_voices_model", lambda cfg: "m")
    args = argparse.Namespace(download_voice_model=False, season_voices_only=False, engine="vosk", until="mix",
                              no_season_voices=False, show=None, prepare=False, force="speakers")
    run.run_all(args, _shows_config(), files, tmp_path / "work")
    # s1 ran forced up to speakers in run_season_voices and unforced in run_lanes; a1 kept --force speakers in run_lanes
    assert ("s1", "speakers", "speakers") in seen
    assert ("s1", None, "mix") in seen
    assert ("a1", "speakers", "mix") in seen


def test_season_voices_post_step_crash_clears_output_digest_and_missing_subs_reapplies(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_season_voices import MODEL

    season = _season(tmp_path)
    voices = season_voices.build_voices(season, MODEL, 20)
    folder = season[0]
    assert season_voices.apply_episode(folder, voices, model=MODEL).status == "applied"
    assert season_voices.apply_episode(folder, voices, model=MODEL).status == "unchanged"

    # Deleting subs.en.json must not falsely report unchanged via report["output"]
    (folder / "subs.en.json").unlink()
    assert season_voices.apply_episode(folder, voices, model=MODEL).status == "applied"

    # A crash in run_line_gender clears report["output"] so the next run retries post-steps
    season_voices.clear_output_digest(folder)
    assert "output" not in load_json(folder / season_voices.REPORT)

    (tmp_path / "survivor").mkdir()
    media = tmp_path / "survivor" / "e1.mkv"
    media.touch()
    out_root = folder.parent

    class CrashEpisode(FakeEpisode):
        def run_line_gender(self) -> None:
            raise RuntimeError("line_gender OOM")

    monkeypatch.setattr(run, "Episode", CrashEpisode)
    monkeypatch.setattr(season_voices, "apply_season",
                        lambda every, targets, voices, **_: {p.name: season_voices.Result("applied") for p in targets})
    monkeypatch.setattr(season_voices, "summary", lambda *a: "")
    monkeypatch.setattr(run, "season_voices_model", lambda cfg: MODEL)
    report = load_json(folder / season_voices.REPORT)
    report["output"] = "dummy-digest"
    save_json(folder / season_voices.REPORT, report)
    args = argparse.Namespace(until="mix", force=None, engine="vosk", show=None, no_season_voices=False)
    with pytest.raises(RuntimeError, match="line_gender OOM"):
        run.run_season_voices([media], out_root, args, _shows_config(), ["vosk"])
    assert "output" not in load_json(folder / season_voices.REPORT)


def test_equal_word_count_swap_still_marks_embedding_stale(tmp_path: Path) -> None:
    from tests.test_season_voices import MODEL, make_episode

    root = tmp_path / "work"
    # Cluster X (Alice) has 10 words of B inside; Cluster Y (Bob) has 10 words of A inside.
    # After reassignment both keep the exact same total word count (30 each), but their word sets swapped!
    e1 = make_episode(root, "e1", [("X", "A", 20), ("X", "B", 10), ("Y", "B", 20), ("Y", "A", 10)],
                      {"X": "Alice Smith", "Y": "Bob Jones"}, seed=10)
    e2 = make_episode(root, "e2", [("P", "A", 40), ("Q", "B", 40)], {"P": "Alice Smith", "Q": "Bob Jones"}, seed=11)
    voices = season_voices.build_voices([e1, e2], MODEL, 20)
    assert season_voices.apply_episode(e1, voices, model=MODEL).status == "applied"
    cards = {c["name"]: c for c in load_json(e1 / "speakers.json")}
    assert cards["Alice Smith"]["words"] == 30 and cards["Alice Smith"]["embedding_stale"] is True
    assert cards["Bob Jones"]["words"] == 30 and cards["Bob Jones"]["embedding_stale"] is True


def test_refresh_preserves_legacy_model_and_export_filters_wrong_space(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ckpt = tmp_path / "ckpt.pt"
    fake_ckpt.write_bytes(b"x")
    monkeypatch.setenv("STT_SPEAKER_CHECKPOINT", str(fake_ckpt))
    # Explicit runtime=None embedder stays in pyannote space despite env var
    assert voice_bank.embedding_model_name(argparse.Namespace(runtime=None)) == "pyannote"
    assert voice_bank.embedding_model_name() == "resnet293-ft"

    # Legacy card (no embedding_model -> pyannote) without audio.wav must not be mislabeled resnet293-ft
    folder = tmp_path / "E01"
    folder.mkdir()
    card = _card("S01", "Alice Smith", [1.0] + [0.0] * 7, cues=6, words=60)
    cues = [{"start": (6 * k) * 1000, "end": (6 * k + 5) * 1000, "speaker": "S01", "text": ["w"]} for k in range(6)]
    save_json(folder / "speakers.json", [card])
    save_json(folder / "subs.en.json", cues)
    bank_path = tmp_path / "bank.json"
    voice_bank.refresh_episode(bank_path, folder, embed=lambda a, r: np.ones(8))
    bank = VoiceBank.load(bank_path)
    assert bank.prints[0]["embedding_model"] == "pyannote"

    # export_references in resnet293-ft space skips pyannote-only person cleanly without crashing
    class DummyEmbed:
        runtime = object()

        def __init__(self, device: str) -> None:
            pass

    class DummySep:
        rate = 44100

        def __init__(self, device: str) -> None:
            pass

    monkeypatch.setattr(voice_bank, "SegmentEmbedder", DummyEmbed)
    monkeypatch.setattr("stt.separate.VocalSeparator", DummySep)
    refs_dir = tmp_path / "refs"
    index = voice_bank.export_references(bank, refs_dir, device="cpu")
    assert index == []
    why = voice_bank.load_missing(refs_dir)["Alice Smith"]
    assert why["wrong_model"] == 1 and "другой модели" in voice_bank.reason_text(why)


def test_line_gender_keeps_raw_adult_prob_and_abstains_on_child_unknown(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import soundfile as sf

    folder = tmp_path / "ep"
    folder.mkdir()
    sf.write(str(folder / "audio.wav"), np.zeros(16_000 * 6, dtype=np.float32), 16_000)
    cues = [{"index": 1, "start": 0, "end": 2500, "duration": 2500, "speaker": "S01", "gender": "unknown", "text": ["hi"]},
            {"index": 2, "start": 2500, "end": 5000, "duration": 2500, "speaker": "S02", "gender": "unknown", "text": ["ok"]}]
    speakers = [{"id": "S01", "gender": "unknown"}, {"id": "S02", "gender": "unknown"}]
    save_json(folder / "subs.en.json", cues)
    save_json(folder / "speakers.json", speakers)

    class FakeEstimator:
        def __init__(self, device: str = "cpu") -> None:
            self.n = 0

        def load(self) -> None:
            pass

        def predict(self, audio: np.ndarray) -> tuple[float, np.ndarray]:
            self.n += 1
            # cue 1: child voice -> must abstain; cue 2: adult with partial child prob -> keeps raw 0.6 (< 0.9)
            return (0.1, np.array([0.0, 0.0, 1.0])) if self.n == 1 else (0.3, np.array([0.6, 0.05, 0.35]))

    monkeypatch.setattr("stt.voice.AgeGenderEstimator", FakeEstimator)
    assert line_gender.main([str(folder), "--device", "cpu", "--voice-override", "0"]) == 0
    report = load_json(folder / "line_gender.json")
    assert "1" not in report["p_female"]  # child abstained instead of voting male (0.0)
    assert report["p_female"]["2"] == pytest.approx(0.6)  # raw female prob, not inflated to 0.923
    assert load_json(folder / "subs.en.json")[0]["gender"] == "unknown"
    assert load_json(folder / "subs.en.json")[1]["gender"] == "unknown"
