"""Season voices: build (fake embeddings, no audio, no models) and apply on small episode folders."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stt import season_voices as sv
from stt.boundaries import WordHints
from stt.runner import load_json, save_json

MODEL = "fake"
DIM = 8
AXIS = {"A": 0, "B": 1, "C": 2, "D": 3}  # true person -> embedding axis
Run = tuple[str, str, int]  # (diarizer cluster, true person, words)


def _unit(person: str, rng: np.random.Generator) -> np.ndarray:
    v = np.zeros(DIM)
    v[AXIS[person]] = 1.0
    v += 0.05 * rng.standard_normal(DIM)
    return v / np.linalg.norm(v)


def make_episode(root: Path, name: str, runs: list[Run], names: dict[str, str | None], ocr_at: set[int] | None = None,
                 seed: int = 0) -> Path:
    """A finished first pass: every run is one sentence of one diarizer cluster; a cluster is one card (``names``)."""
    rng = np.random.default_rng(seed)
    folder = root / name
    folder.mkdir(parents=True)
    clusters = list(dict.fromkeys(c for c, _, _ in runs))
    ids = {c: f"S{k:02d}" for k, c in enumerate(clusters, 1)}
    words: list[dict[str, Any]] = []
    emb: list[np.ndarray] = []
    turns: list[dict[str, Any]] = []
    t = 1.0
    for cluster, person, n in runs:
        t0 = t
        for k in range(n):
            last = k == n - 1
            words.append({"start": round(t, 3), "end": round(t + 0.3, 3), "text": f"w{len(words)}" + ("." if last else ""),
                          "score": 0.9, "speaker": ids[cluster], "source": "ocr" if len(words) in (ocr_at or set()) else None})
            emb.append(_unit(person, rng))
            t += 0.35
        turns.append({"start": round(t0, 3), "end": round(t, 3), "speaker": cluster})
        t += 0.8
    cards = [{"id": ids[c], "diarizer_label": c, "name": names.get(c), "gender": "male" if c < "m" else "female",
              "role": "contestant", "label_ru": f"Голос {c}", "same_as": "S01", "on_screen": [], "embedding": [1.0, 0.0, 0.0],
              "speech_s": 10.0, "cues": sum(1 for r in runs if r[0] == c),
              "words": sum(n for cl, _, n in runs if cl == c)}
             for c in clusters]
    records = [{"index": k, "start": int(w["start"] * 1000), "end": int(w["end"] * 1000), "duration": 300,
                "text": [w["text"]], "gender": "unknown", "speaker": w["speaker"], "overlap": False, "ocr": False}
               for k, w in enumerate(words, 1)]
    save_json(folder / "words.json", words)
    save_json(folder / "speakers.json", cards)
    save_json(folder / "subs.en.json", records)
    save_json(folder / "diarization.fake.refined.fake.json", {"turns": turns, "exclusive": [], "embeddings": {}})
    np.savez(folder / f"words.emb.{MODEL}.npz", starts=[w["start"] for w in words], ends=[w["end"] for w in words],
             emb=np.stack(emb).astype(np.float32), window_s=np.float64(1.0))
    return folder


def spoken(folder: Path, speakers_file: str = "speakers.json", words_file: str = "words.json") -> list[str | None]:
    """The name (or cluster label) of the speaker of every word."""
    cards = {c["id"]: c for c in load_json(folder / speakers_file)}
    out: list[str | None] = []
    for w in load_json(folder / words_file):
        card = cards.get(w["speaker"])
        out.append(None if card is None else card.get("name") or card["diarizer_label"])
    return out


@pytest.fixture()
def season(tmp_path: Path) -> list[Path]:
    """E1: cluster X is mixed (A and B) and named Alice; Y is B alone, Z is C alone and has no name.
    E2/E3: clean clusters that give the season enough words of A, B."""
    root = tmp_path / "work"
    e1 = make_episode(root, "e1", [("X", "A", 12), ("X", "B", 8), ("X", "A", 10), ("Y", "B", 12), ("Z", "C", 15)],
                      {"X": "Alice Smith", "Y": "Bob Jones", "Z": None}, seed=1)
    e2 = make_episode(root, "e2", [("P", "A", 40), ("Q", "B", 40), ("P", "A", 20)], {"P": "Alice Smith", "Q": "Bob Jones"}, seed=2)
    e3 = make_episode(root, "e3", [("P", "A", 30), ("Q", "B", 30)], {"P": "Alice", "Q": "Bob"}, seed=3)
    return [e1, e2, e3]


# ---------------------------------------------------------------- names and build
def test_group_names_merges_spellings_of_one_person() -> None:
    keys = sv.group_names({"Jeff Probst": 100, "Jeff": 30, "Ori Jean-Charles": 50, "Ori": 5, "Natalie Anderson": 10,
                           "Nadiya Anderson": 12, "Jon Misch": 3, "John Misch": 9})
    assert keys["Jeff"] == keys["Jeff Probst"] == "Jeff Probst"
    assert keys["Ori"] == "Ori Jean-Charles"
    assert keys["Natalie Anderson"] != keys["Nadiya Anderson"]  # relatives are two people
    assert keys["Jon Misch"] == keys["John Misch"] == "John Misch"  # the spelling with more words


def test_cast_aliases_fold_a_surname_into_the_person_but_not_a_doctor_into_a_contestant() -> None:
    # S51: the cast lists Kilby with the aliases Danny Kilby and Danny; the LLM named the cards "Danny Kilby", the
    # subtitles say "KILBY". same_person compares first tokens, so only the cast can tell they are one man.
    cast = {"cast": [{"name": "Kilby", "aliases": ["Danny Kilby", "Danny"]}, {"name": "Joe Hunter", "aliases": ["Joe"]}]}
    keys = sv.group_names({"Danny Kilby": 300, "Kilby": 40, "Dr. Joe": 50, "Joe Hunter": 20}, cast)
    assert keys["Kilby"] == keys["Danny Kilby"] == "Danny Kilby"
    assert keys["Dr. Joe"] != keys["Joe Hunter"]  # S50: the show doctor and the contestant Joe are two people
    voices = sv.SeasonVoices(["Danny Kilby", "Joe Hunter"], np.zeros((2, 2)), [300, 20], MODEL, cast=cast)
    assert voices.person_of("Kilby") == "Danny Kilby" and voices.person_of("Danny") == "Danny Kilby"
    assert voices.person_of("Dr. Joe") is None
    assert sv.SeasonVoices(["Danny Kilby"], np.zeros((1, 2)), [300], MODEL).person_of("Kilby") is None  # no cast: as before


def test_build_sums_the_season_and_applies_min_words(tmp_path: Path, season: list[Path]) -> None:
    # D: 12 words in e2 and 12 in e3 (24 >= 20); E: 12 words only
    e4 = make_episode(tmp_path / "work", "e4", [("D1", "D", 12), ("T", "C", 12)], {"D1": "Dan Dunn", "T": "Eve Eng"}, seed=4)
    e5 = make_episode(tmp_path / "work", "e5", [("D1", "D", 12)], {"D1": "Dan"}, seed=5)
    voices = sv.build_voices([*season, e4, e5], MODEL, min_words=20)
    assert set(voices.names) == {"Alice Smith", "Bob Jones", "Dan Dunn"}  # "Alice"/"Bob"/"Dan" are spellings; Eve has 12
    assert voices.counts[voices.names.index("Dan Dunn")] == 24
    assert voices.person_of("Alice") == "Alice Smith" and voices.person_of("Eve Eng") is None
    assert np.allclose(np.linalg.norm(voices.vectors, axis=1), 1.0)
    bob = voices.vectors[voices.names.index("Bob Jones")]
    assert bob[AXIS["B"]] > 0.95  # the mixed cluster X is named Alice: its B words add a little to Alice, not to Bob
    assert voices.cards["Alice Smith"]["gender"] == "male"
    assert voices.episodes == ["e1", "e2", "e3", "e4", "e5"]


def test_build_counts_named_subtitle_words_for_the_person(season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    hints = WordHints(persons={"BOB": [12, 13, 14]})  # three words of e1 that the first pass gave to Alice's cluster X
    monkeypatch.setattr(sv, "subtitle_hints", lambda episode: hints if episode.folder.name == "e1" else None)
    named = sv.build_voices(season, MODEL, 20)
    assert named.counts[named.names.index("Bob Jones")] == 12 + 40 + 30 + 3
    assert named.counts[named.names.index("Alice Smith")] == 30 + 60 + 30 - 3  # moved from Alice to Bob


def test_voices_roundtrip_and_reuse(tmp_path: Path, season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "s.season_voices.npz"
    first = sv.ensure_voices(season, path, MODEL, 20)
    loaded = sv.SeasonVoices.load(path)
    assert loaded is not None and loaded.names == first.names and loaded.fingerprint == first.fingerprint
    assert np.allclose(loaded.vectors, first.vectors, atol=1e-6) and loaded.cards == first.cards
    calls: list[int] = []
    real = sv.build_voices
    monkeypatch.setattr(sv, "build_voices", lambda *a, **k: calls.append(1) or real(*a, **k))
    sv.ensure_voices(season, path, MODEL, 20)
    assert calls == []  # same inputs: reused
    sv.ensure_voices(season[:2], path, MODEL, 20)
    assert calls == [1]  # another set of episodes: built again


# ---------------------------------------------------------------- apply
def test_mixed_cluster_goes_to_the_right_people(season: list[Path]) -> None:
    voices = sv.build_voices(season, MODEL, 20)
    before = spoken(season[0])
    assert before[12:20] == ["Alice Smith"] * 8  # the first pass: B's words sit in Alice's cluster
    result = sv.apply_episode(season[0], voices, model=MODEL)
    assert result.status == "applied" and result.report["words_moved"] >= 7
    after = spoken(season[0])
    assert after[:12] == ["Alice Smith"] * 12 and after[12:20] == ["Bob Jones"] * 8 and after[20:30] == ["Alice Smith"] * 10
    assert after[30:42] == ["Bob Jones"] * 12  # Y is Bob's cluster, which is the person now
    assert after[42:] == ["Z"] * 15  # the cluster without a name stays itself
    cards = load_json(season[0] / "speakers.json")
    assert [c["id"] for c in cards] == ["S01", "S02", "S03"]  # one speaker per person, unique ids
    by_name = {c["name"] or c["diarizer_label"]: c for c in cards}
    assert by_name["Alice Smith"]["diarizer_label"] == "V:Alice Smith" and by_name["Alice Smith"]["diarizer_labels"] == ["X"]
    assert by_name["Bob Jones"]["diarizer_labels"] == ["Y"] and by_name["Bob Jones"]["gender"] == "male"
    assert by_name["Z"]["name"] is None and by_name["Z"]["diarizer_label"] == "Z"
    assert all(c["cues"] > 0 and c["same_as"] is None for c in cards)
    assert by_name["Bob Jones"]["words"] == 20 and by_name["Alice Smith"]["words"] == 22
    subs = load_json(season[0] / "subs.en.json")
    assert {r["speaker_name"] for r in subs} == {"Голос X", "Голос Y", "Голос Z"} and len(subs) == result.report["cues_after"]
    assert (season[0] / "subs.en.srt").exists() and "[S01]" in (season[0] / "subs.en.speakers.srt").read_text("utf-8")
    report = load_json(season[0] / "season_voices.json")
    assert report["per_person"]["Bob Jones"] == {"before": 12, "after": 20}
    assert report["per_person"]["Alice Smith"] == {"before": 30, "after": 22}
    for name in sv.FILES:  # the first pass is kept
        assert (season[0] / f"{name}{sv.BEFORE}.json").exists()


def test_fixed_words_stay_with_their_person(season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    voices = sv.build_voices(season, MODEL, 20)
    # words 0-2 sound like Alice, but a named subtitle line says BOB (first name match)
    monkeypatch.setattr(sv, "subtitle_hints", lambda episode: WordHints(persons={"BOB": [0, 1, 2]}))
    sv.apply_episode(season[0], voices, model=MODEL)
    after = spoken(season[0])
    assert after[:3] == ["Bob Jones"] * 3 and after[3:12] == ["Alice Smith"] * 9


def test_ocr_words_keep_their_speaker(tmp_path: Path, season: list[Path]) -> None:
    # a caption sentence (3 on-screen words) inside Alice's cluster, with B's voice around it
    folder = make_episode(tmp_path / "ocr", "e1", [("X", "A", 12), ("X", "B", 3), ("X", "B", 8), ("X", "A", 10), ("Y", "B", 12)],
                          {"X": "Alice Smith", "Y": "Bob Jones"}, ocr_at={12, 13, 14}, seed=1)
    voices = sv.build_voices(season, MODEL, 20)
    sv.apply_episode(folder, voices, model=MODEL)
    after = spoken(folder)
    assert after[12:15] == ["Alice Smith"] * 3  # a caption has no voice: it stays with the speaker it had
    assert after[:12] == ["Alice Smith"] * 12 and after[15:23] == ["Bob Jones"] * 8 and after[23:33] == ["Alice Smith"] * 10
    assert load_json(folder / "subs.en.json")[0]["ocr"] is False and any(r["ocr"] for r in load_json(folder / "subs.en.json"))


def test_rerun_is_idempotent_and_starts_from_the_first_pass(tmp_path: Path, season: list[Path]) -> None:
    pristine = tmp_path / "pristine"
    shutil.copytree(season[0], pristine / "e1")
    first_pass = load_json(season[0] / "words.json")
    voices = sv.build_voices(season, MODEL, 20)
    first = sv.apply_episode(season[0], voices, model=MODEL)
    snapshot = {n: (season[0] / f"{n}.json").read_bytes() for n in sv.FILES}
    again = sv.apply_episode(season[0], voices, model=MODEL)
    assert first.status == "applied" and again.status == "unchanged"
    assert snapshot == {n: (season[0] / f"{n}.json").read_bytes() for n in sv.FILES}
    # a season rebuilt with another episode is applied from the first pass: the same as on a pristine copy
    e4 = make_episode(tmp_path / "work", "e4", [("P", "A", 40), ("Q", "B", 40)], {"P": "Alice Smith", "Q": "Bob Jones"}, seed=9)
    bigger = sv.build_voices([*season, e4], MODEL, 20)
    sv.apply_episode(season[0], bigger, model=MODEL)
    sv.apply_episode(pristine / "e1", bigger, model=MODEL)
    for name in sv.FILES:
        assert load_json(season[0] / f"{name}.json") == load_json(pristine / "e1" / f"{name}.json")
    assert load_json(season[0] / "words.before_voices.json") == first_pass  # never overwritten by a rerun


def test_a_new_first_pass_replaces_the_saved_one(season: list[Path]) -> None:
    voices = sv.build_voices(season, MODEL, 20)
    sv.apply_episode(season[0], voices, model=MODEL)
    fresh = load_json(season[0] / "words.before_voices.json")
    fresh[0]["text"] = "again"  # the transcript was made again: words.json is a new first pass
    save_json(season[0] / "words.json", fresh)
    sv.apply_episode(season[0], voices, model=MODEL)
    assert load_json(season[0] / "words.before_voices.json")[0]["text"] == "again"


def test_nothing_changes_without_names(tmp_path: Path) -> None:
    folder = make_episode(tmp_path / "work", "e1", [("X", "A", 30), ("Y", "B", 30)], {"X": None, "Y": None})
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    voices = sv.build_voices([folder], MODEL, 20)
    assert len(voices) == 0
    results = sv.apply_season([folder], [folder], tmp_path / "v.npz", model=MODEL)
    assert results["e1"].status == "skipped"
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before  # also no *.before_voices.json


def test_dry_run_writes_nothing(tmp_path: Path, season: list[Path]) -> None:
    before = {str(p): p.read_bytes() for e in season for p in e.iterdir()}
    results = sv.apply_season(season, season, tmp_path / "v.npz", model=MODEL, dry_run=True)
    assert results["e1"].status == "would-apply" and results["e1"].report["words_moved"] > 0
    assert {str(p): p.read_bytes() for e in season for p in e.iterdir()} == before and not (tmp_path / "v.npz").exists()


def test_episode_without_embeddings_is_skipped(season: list[Path]) -> None:
    voices = sv.build_voices(season, MODEL, 20)
    (season[1] / f"words.emb.{MODEL}.npz").unlink()
    assert sv.apply_episode(season[1], voices, model=MODEL).status == "skipped"
    other = np.load(season[0] / f"words.emb.{MODEL}.npz")
    np.savez(season[1] / f"words.emb.{MODEL}.npz", starts=other["starts"], ends=other["ends"], emb=other["emb"])
    assert sv.apply_episode(season[1], voices, model=MODEL).status == "skipped"  # not this episode's words


def test_person_from_another_episode_gets_the_card_of_that_episode(tmp_path: Path, season: list[Path]) -> None:
    # e5 has Carol's voice inside Alice's cluster, with no card of hers; Carol is named in e6 only
    e6 = make_episode(tmp_path / "work", "e6", [("K", "C", 50)], {"K": "Carol Cole"}, seed=6)
    e5 = make_episode(tmp_path / "work", "e5", [("N", "A", 20), ("N", "C", 20)], {"N": "Alice Smith"}, seed=7)
    voices = sv.build_voices([*season, e5, e6], MODEL, 20)
    sv.apply_episode(e5, voices, model=MODEL)
    assert spoken(e5) == ["Alice Smith"] * 20 + ["Carol Cole"] * 20
    card = next(c for c in load_json(e5 / "speakers.json") if c["name"] == "Carol Cole")
    assert card["gender"] == "male" and card["label_ru"] == "Голос K"  # copied from e6's card
    assert card["diarizer_label"] == "V:Carol Cole" and card["diarizer_labels"] == [] and card["words"] == 20


def test_cluster_cli_main_dry_run(season: list[Path], capsys: pytest.CaptureFixture[str]) -> None:
    sv.main([str(season[0].parent), "--dry-run", "--model", MODEL, "--episodes", "e1"])
    out = capsys.readouterr().out
    assert "e1: would-apply" in out and "e2" not in out and "nothing written" in out
    assert json.loads((season[0] / "speakers.json").read_text("utf-8"))[0]["diarizer_label"] == "X"


# ---------------------------------------------------------------- stt.run wiring
def _season_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, dict[str, Any], list[Path], list[str]]:
    from stt import run

    video = tmp_path / "Season 1"
    video.mkdir()
    files = [video / f"{n}.mkv" for n in ("e1", "e2", "e3")]
    for f in files:
        f.write_bytes(b"")
    out = tmp_path / "work"
    runs = [[("X", "A", 12), ("X", "B", 8), ("X", "A", 10), ("Y", "B", 12)], [("P", "A", 40), ("Q", "B", 40)],
            [("P", "A", 30), ("Q", "B", 30)]]
    names = [{"X": "Alice Smith", "Y": "Bob Jones"}, {"P": "Alice Smith", "Q": "Bob Jones"}, {"P": "Alice", "Q": "Bob"}]
    for k, f in enumerate(files):
        make_episode(out, f.stem, runs[k], names[k], seed=k)
        for stage in ("transcribe", "glossary", "speakers"):
            run.Episode(f, out, argparse.Namespace(season_glossary=None, force=None, until="mix"), {}).stamp(stage)
    ran: list[str] = []
    monkeypatch.setattr(run.Episode, "run", lambda self: ran.append(f"{self.media.stem}:{self.args.until}"))
    args = argparse.Namespace(season_glossary=None, force="glossary", until="mix", no_season_voices=False)
    config = {"season_voices": {"enabled": True, "min_words": 20}, "word_speakers": {"model": MODEL}}
    return run, args, config, files, ran


def test_run_applies_the_stage_after_the_first_pass_and_marks_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run, args, config, files, ran = _season_run(tmp_path, monkeypatch)
    out = tmp_path / "work"
    assert run.season_voices_enabled(config, args)
    run.run_season_voices(files, out, args, config, ["vosk"])
    assert ran == ["e1:speakers", "e2:speakers", "e3:speakers"]  # every episode up to speakers first
    assert args.force is None  # the forced stages ran in that first pass
    mark = out / "e1" / ".stages" / "speakers"
    assert mark.exists()  # e1 changed: the stages after speakers see it
    assert (out / "e1" / "words.before_voices.json").exists()
    assert (tmp_path / "work" / "Season 1.season_voices.npz").exists()  # beside the voice bank
    mark.unlink()
    run.run_season_voices(files, out, args, config, ["vosk"])  # nothing new: no new mark
    assert not mark.exists()
    args.no_season_voices = True
    assert not run.season_voices_enabled(config, args)
    assert not run.season_voices_enabled({"season_voices": {"enabled": False}}, args)
    assert not run.season_voices_enabled({}, args)


def test_run_stage_waits_for_speakers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run, args, config, files, ran = _season_run(tmp_path, monkeypatch)
    args.until = "glossary"
    run.run_season_voices(files, tmp_path / "work", args, config, ["vosk"])
    assert ran == [] and not (tmp_path / "work" / "e1" / "words.before_voices.json").exists()


# ---------------------------------------------------------------- the assembly shared with stt.transcribe
def test_assemble_cues_ids_genders_and_files(tmp_path: Path) -> None:
    from stt.assemble import CueOptions
    from stt.diarize import Diarization, Turn
    from stt.transcribe import assemble_cues, write_transcript
    from stt.types import Word

    words = [Word(1.0, 1.3, "Hello", speaker="b"), Word(1.4, 1.7, "there.", speaker="b"), Word(5.0, 5.3, "Hi.", speaker="a")]
    diarization = Diarization(turns=[Turn(0.5, 2.0, "b"), Turn(4.5, 6.0, "a"), Turn(7.0, 8.0, "silent")])
    cues, ids, records = assemble_cues(words, diarization, CueOptions(), offset=10.0,
                                       gender_of=lambda label: {"a": "female"}.get(label, "male"),
                                       extra_labels=diarization.speakers)
    assert ids == {"b": "S01", "a": "S02", "silent": "S03"}  # by first appearance, speakers without words last
    assert [(r["speaker"], r["gender"], r["start"], r["text"]) for r in records] == [
        ("S01", "male", 11000, ["Hello there."]), ("S02", "female", 15000, ["Hi."])]
    write_transcript(tmp_path, records, words, ids, 10.0)
    assert load_json(tmp_path / "words.json")[2] == {"start": 15.0, "end": 15.3, "text": "Hi.", "score": None,
                                                     "speaker": "S02", "source": None}
    assert "[S01] Hello there." in (tmp_path / "subs.en.speakers.srt").read_text("utf-8")
    assert (tmp_path / "subs.en.srt").read_text("utf-8").startswith("1\n00:00:11,000 --> 00:00:11,700\nHello there.")


def test_own_state_cards_of_subtitle_hints_do_not_hide_the_diarization(season: list[Path]) -> None:
    """A first pass with subtitles has cards labelled "P:NAME", which no diarization knows."""
    folder = season[0]
    cards = json.loads((folder / "speakers.json").read_text(encoding="utf-8"))
    cards.append({**cards[0], "id": "S99", "diarizer_label": "P:SOMEONE", "name": "Someone", "cues": 3})
    (folder / "speakers.json").write_text(json.dumps(cards), encoding="utf-8")
    assert sv.find_diarization(folder, cards) is not None


def test_subtitle_surnames_and_nicknames_find_the_person() -> None:
    voices = sv.SeasonVoices(["Danny Kilby", "Angelica Loblack", "Jeff Probst"], np.eye(3), [50, 50, 50], MODEL,
                             aliases={"jelly": "Angelica Loblack"})
    assert voices.by_first_name("KILBY") == "Danny Kilby"
    assert voices.by_first_name("JELLY") == "Angelica Loblack"
    assert voices.by_first_name("DANNY") == "Danny Kilby"
    assert voices.by_first_name("NOBODY") is None


def test_aliases_come_from_the_cast_list_beside_the_voices(tmp_path: Path) -> None:
    path = tmp_path / "Season_51.season_voices.npz"
    (tmp_path / "Season_51.cast.json").write_text(json.dumps({"cast": [{"name": "Angelica Loblack", "aliases": ["Jelly"]}]}), encoding="utf-8")
    assert sv.cast_aliases(path) == {"jelly": "Angelica Loblack"}
    assert sv.cast_aliases(tmp_path / "Other.season_voices.npz") == {}


def test_prepare_embeddings_recomputes_embeddings_of_an_earlier_transcript(tmp_path, monkeypatch) -> None:
    """A rebuilt transcript (other words) makes the stored word embeddings stale: they are computed again, not skipped."""
    import json as _json

    import numpy as _np

    from stt import audio as stt_audio, boundaries, refine_speakers, season_voices

    folder = tmp_path / "ep"
    folder.mkdir()
    words = [{"start": 1.0, "end": 1.4, "text": "hi", "speaker": "S01"},
             {"start": 2.0, "end": 2.5, "text": "there", "speaker": "S01"}]
    (folder / "words.json").write_text(_json.dumps(words), encoding="utf-8")
    (folder / "speakers.json").write_text("[]", encoding="utf-8")
    (folder / "subs.en.json").write_text("[]", encoding="utf-8")
    (folder / "audio.wav").write_bytes(b"")
    path = season_voices.embedding_path(folder, "resnet293")
    _np.savez(path, starts=_np.array([0.5]), ends=_np.array([0.9]), emb=_np.zeros((1, 4), _np.float32),
              window_s=_np.float64(1.0))  # one word of an older transcript
    calls: list[int] = []
    monkeypatch.setattr(refine_speakers, "make_embedder", lambda model, device: object())
    monkeypatch.setattr(stt_audio, "read_wav", lambda p: _np.zeros(16000 * 3, _np.float32))
    monkeypatch.setattr(boundaries, "word_windows", lambda w, audio, window: _np.zeros((len(w), 16000), _np.float32))
    monkeypatch.setattr(boundaries, "embed_windows", lambda windows, embedder: (calls.append(len(windows)),
                                                                                 _np.ones((len(windows), 4)))[1])
    season_voices.prepare_embeddings([folder], "resnet293")
    assert calls == [2]
    with _np.load(path) as data:
        assert list(data["starts"]) == [1.0, 2.0] and data["emb"].shape == (2, 4)
    season_voices.prepare_embeddings([folder], "resnet293")  # up to date now: nothing computed
    assert calls == [2]


CAST = {"cast": [
    {"name": "Alice Smith", "aliases": ["Ali"], "gender": "female", "role": "Contestant"},
    {"name": "Bob Jones", "aliases": [], "gender": "male", "role": "Contestant"},
    {"name": "Carol Wu", "aliases": ["Caz", "C.W."], "gender": "female", "role": "Contestant"},
    {"name": "Jeff Probst", "aliases": ["Jeff"], "gender": "male", "role": "Host"},
]}


def test_subtitle_labels_resolve_to_the_cast(season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """Initials and nicknames find the season person; spellings of one new person share one speaker named as the cast does."""
    voices = sv.build_voices(season, MODEL, 20, cast=CAST)
    assert voices.by_first_name("ALI") == "Alice Smith" and voices.by_first_name("_HOST") is None  # no host voice yet
    hints = WordHints(persons={"ALI": [0, 1, 2], "CAZ": list(range(42, 47)), "C.W": list(range(47, 52)),
                               "_HOST": list(range(52, 57))})
    monkeypatch.setattr(sv, "subtitle_hints", lambda episode: hints)
    sv.apply_episode(season[0], voices, model=MODEL)
    cards = load_json(season[0] / "speakers.json")
    names = [c["name"] for c in cards if c.get("cues")]
    assert names.count("Carol Wu") == 1  # "CAZ" and "C.W" are one person (each alone is under the 10 words a state needs)
    carol = next(c for c in cards if c["name"] == "Carol Wu")
    assert (carol["gender"], carol["gender_source"], carol["name_source"]) == ("female", "cast", "subtitles")
    assert spoken(season[0])[:3] == ["Alice Smith"] * 3
    assert not any(n and n.startswith(("Caz", "C.W", "_")) for n in names)


def test_host_label_names_the_cast_host(season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    voices = sv.build_voices(season, MODEL, 20, cast=CAST)
    monkeypatch.setattr(sv, "subtitle_hints", lambda episode: WordHints(persons={"_HOST": list(range(42, 56))}))
    sv.apply_episode(season[0], voices, model=MODEL)
    host = next(c for c in load_json(season[0] / "speakers.json") if c["name"] == "Jeff Probst")
    assert host["gender"] == "male" and host["diarizer_label"] == "P:Jeff Probst"


def test_label_of_a_season_person_does_not_make_a_second_speaker(season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    voices = sv.build_voices(season, MODEL, 20, cast=CAST)
    monkeypatch.setattr(sv, "subtitle_hints", lambda episode: WordHints(persons={"BOB": [0, 1], "BOB JONES": [2, 3]}))
    sv.apply_episode(season[0], voices, model=MODEL)
    names = [c["name"] for c in load_json(season[0] / "speakers.json") if c.get("cues")]
    assert len(names) == len(set(names))


# ---------------------------------------------------------------- naming again after the stage
def _after_stage(folder: Path, current: list[dict[str, Any]], first: list[dict[str, Any]]) -> None:
    """Files as the stage leaves them: its output in place, the first pass saved, the report naming its words.json."""
    folder.mkdir(parents=True, exist_ok=True)
    save_json(folder / "words.json", [{"start": 1.0, "end": 1.3, "text": "w", "speaker": current[0]["id"]}])
    save_json(folder / "speakers.json", current)
    save_json(folder / "subs.en.json", [])
    save_json(sv.before_path(folder, "words"), [{"start": 1.0, "end": 1.3, "text": "w", "speaker": first[0]["id"]}])
    save_json(sv.before_path(folder, "speakers"), first)
    save_json(sv.before_path(folder, "subs.en"), [])
    save_json(folder / sv.REPORT, {"written": {"words": sv._sha(folder / "words.json")}})


def test_first_pass_ids_follow_the_diarizer_label(tmp_path: Path) -> None:
    folder = tmp_path / "e1"
    current = [{"id": "S01", "diarizer_label": "V:Alice Smith", "name": "Alice Smith"},
               {"id": "S02", "diarizer_label": "2", "name": None}, {"id": "S03", "diarizer_label": "9", "name": None}]
    first = [{"id": "S01", "diarizer_label": "P:_HOST"}, {"id": "S02", "diarizer_label": "0"},
             {"id": "S03", "diarizer_label": "2"}]
    _after_stage(folder, current, first)
    assert sv.first_pass_ids(folder) == {"S02": "S03"}  # a person and a label unknown to the first pass have none
    save_json(folder / sv.REPORT, {"written": {"words": "another"}})  # the files are a first pass again
    assert sv.first_pass_ids(folder) == {"S01": "S01", "S02": "S02", "S03": "S03"}


def test_restore_first_pass_moves_the_saved_files_back(tmp_path: Path) -> None:
    folder = tmp_path / "e1"
    first = [{"id": "S01", "diarizer_label": "0", "name": None}]
    _after_stage(folder, [{"id": "S07", "diarizer_label": "V:Bob", "name": "Bob"}], first)
    assert sv.restore_first_pass(folder)
    assert load_json(folder / "speakers.json") == first and load_json(folder / "words.json")[0]["speaker"] == "S01"
    assert not any(sv.before_path(folder, n).exists() for n in sv.FILES)
    assert not sv.restore_first_pass(folder)  # nothing saved any more
    assert not sv.written_by_stage(folder)


def test_renaming_reaches_the_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A naming run after the stage starts from the first pass, and the stage then starts from the new names."""
    run, args, config, files, _ = _season_run(tmp_path, monkeypatch)
    out = tmp_path / "work"
    args.force = None
    run.run_season_voices(files, out, args, config, ["vosk"])
    e1 = out / "e1"
    assert sv.written_by_stage(e1)
    assert sv.restore_first_pass(e1)  # what Episode.speakers does before naming
    cards = load_json(e1 / "speakers.json")
    cards[1]["name"] = "Carol White"  # the naming gives a new name
    save_json(e1 / "speakers.json", cards)
    run.run_season_voices(files, out, args, config, ["vosk"])
    assert load_json(sv.before_path(e1, "speakers"))[1]["name"] == "Carol White"  # not the old saved names


def test_translated_episode_named_again_gets_the_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    run, args, config, files, _ = _season_run(tmp_path, monkeypatch)
    out = tmp_path / "work"
    args.force = None
    e1 = out / "e1"
    (e1 / "subs.ru.json").write_text("[]", encoding="utf-8")
    episode = run.Episode(files[0], out, argparse.Namespace(season_glossary=None, force=None, until="mix"), {})
    named, translated = episode.stamp("speakers"), episode.stamp("translate")
    named.parent.mkdir(parents=True, exist_ok=True)
    named.touch()
    translated.touch()
    os.utime(named, (1_000, 1_000))  # named before the translation: stays as it is
    assert not episode.named_after_translation()
    run.run_season_voices(files, out, args, config, ["vosk"])
    assert not sv.before_path(e1, "words").exists()
    os.utime(named, (translated.stat().st_mtime + 10,) * 2)  # named again since («Кто это?»): translated again anyway
    assert episode.named_after_translation()
    run.run_season_voices(files, out, args, config, ["vosk"])
    assert sv.before_path(e1, "words").exists()


# ---------------------------------------------------------------- people only the subtitles name (7.11)
def test_person_only_the_subtitles_name_gets_a_season_voice(season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """S01E01: "DIRK:" lines pinned 25 words, the first pass never named a speaker Dirk, so he had no season voice."""
    hints = WordHints(persons={"CAZ": list(range(42, 57)), "MAN": list(range(30, 42))})  # Z is Carol; "MAN" is nobody
    monkeypatch.setattr(sv, "subtitle_hints", lambda episode: hints if episode.folder.name == "e1" else None)
    voices = sv.build_voices(season, MODEL, 10, cast=CAST)
    assert "Carol Wu" in voices.names and voices.counts[voices.names.index("Carol Wu")] == 15
    assert not any(n.lower().startswith("man") for n in voices.names)
    assert voices.by_first_name("CAZ") == "Carol Wu"
    sv.apply_episode(season[0], voices, model=MODEL)
    carol = next(c for c in load_json(season[0] / "speakers.json") if c.get("name") == "Carol Wu")
    assert (carol["diarizer_label"], carol["gender"], carol["gender_source"]) == ("V:Carol Wu", "female", "cast")
    assert carol["name_source"] == "season_voices" and carol["label_ru"] is None  # no glossary in the folder
    assert spoken(season[0])[42:57] == ["Carol Wu"] * 15


def test_person_without_a_cast_is_left_to_the_first_pass(season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sv, "subtitle_hints", lambda episode: WordHints(persons={"CAZ": list(range(42, 57))}))
    assert "Carol Wu" not in sv.build_voices(season, MODEL, 10).names  # who "CAZ" is, only a cast can say


def test_dry_run_computes_no_embeddings(season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a dry run must not compute word embeddings")

    monkeypatch.setattr(sv, "prepare_embeddings", boom)
    results = sv.apply_season(season, season[:1], None, model=MODEL, min_words=20, dry_run=True)
    assert results["e1"].status in ("would-apply", "unchanged")


def test_caption_marks_get_their_own_bonus(season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []
    real = sv._viterbi

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["turns"])
        return real(*args, **kwargs)

    monkeypatch.setattr(sv, "_viterbi", spy)
    monkeypatch.setattr(sv, "subtitle_hints", lambda episode: WordHints(turns={5, 12}))
    voices = sv.build_voices(season, MODEL, 20)
    sv.apply_episode(season[0], voices, model=MODEL, dry_run=True, caption_bonus=0.3)
    turns = seen[-1]
    assert turns[5] == 0.3 and turns[12] == 0.3  # 12 is also a diarizer change (X -> ... no: inside X): the larger bonus
    assert all(v == sv.TURN_BONUS for i, v in turns.items() if i not in (5, 12))


def test_name_cards_give_a_voice_to_a_person_without_one(season: list[Path]) -> None:
    """S01E01: Susan's interview fell into a mixed cluster; the words under her name card are her voice."""
    words = load_json(season[0] / "words.json")
    cards = [{"start": words[42]["start"], "end": words[56]["end"], "kind": "name_card", "text": "CAROL", "descriptor": None},
             {"start": 0.0, "end": 0.5, "kind": "name_card", "text": "TAGI TRIBE", "descriptor": None}]
    save_json(season[0] / "ocr.json", {"cards": cards, "captions": []})
    assert "Carol Wu" not in sv.build_voices(season, MODEL, 10).names  # without a cast nobody knows whose card it is
    voices = sv.build_voices(season, MODEL, 10, cast=CAST)
    assert "Carol Wu" in voices.names and voices.counts[voices.names.index("Carol Wu")] == 15
    sv.apply_episode(season[0], voices, model=MODEL)
    assert spoken(season[0])[42:57] == ["Carol Wu"] * 15
    carol = next(c for c in load_json(season[0] / "speakers.json") if c.get("name") == "Carol Wu")
    assert (carol["gender"], carol["name_source"]) == ("female", "season_voices")


def test_name_cards_do_not_change_a_person_with_enough_words(season: list[Path]) -> None:
    words = load_json(season[0] / "words.json")
    save_json(season[0] / "ocr.json", {"cards": [{"start": words[42]["start"], "end": words[56]["end"], "kind": "name_card",
                                                   "text": "BOB"}], "captions": []})
    plain = sv.build_voices(season, MODEL, 10, cast=CAST)
    assert plain.counts[plain.names.index("Bob Jones")] == 12 + 40 + 30  # the card's 15 words (Carol's) are not added


def test_a_cluster_the_naming_calls_mixed_gives_no_words_to_the_voice(season: list[Path]) -> None:
    """S02E05: the naming called a 151-cue cluster of several people Kimmi ("mixed-speaker cluster"); her voice must
    not be the average of all of them."""
    plain = sv.build_voices(season, MODEL, 20)
    cards = load_json(season[0] / "speakers.json")
    for card in cards:
        if card["diarizer_label"] == "X":
            card["role"] = "contestant; mixed-speaker cluster"
    save_json(season[0] / "speakers.json", cards)
    clean = sv.build_voices(season, MODEL, 20)
    alice = clean.names.index("Alice Smith")
    assert plain.counts[plain.names.index("Alice Smith")] - clean.counts[alice] == 30  # X: 12 + 8 + 10 words
    assert clean.vectors[alice][AXIS["B"]] < plain.vectors[plain.names.index("Alice Smith")][AXIS["B"]]
    assert clean.cards["Alice Smith"]["diarizer_label"] == "P"  # a clean card describes her


def test_multi_line_name_cards_of_onscreen_count(season: list[Path]) -> None:
    """S01: "Susan" over "Truck Driver - Tagi Tribe" is only in onscreen.json (media timeline)."""
    words = load_json(season[0] / "words.json")
    save_json(season[0] / "ocr.json", {"cards": [], "captions": []})
    save_json(season[0] / "onscreen.json", [{"start": words[42]["start"], "end": words[56]["end"], "kind": "name_card",
                                             "text": "Carol", "descriptor": "Truck Driver - Tagi Tribe"}])
    voices = sv.build_voices(season, MODEL, 10, cast=CAST)
    assert "Carol Wu" in voices.names and voices.counts[voices.names.index("Carol Wu")] == 15


def test_dissolved_clusters_give_their_words_to_the_people(season: list[Path]) -> None:
    voices = sv.build_voices(season, MODEL, 20)
    sv.apply_episode(season[0], voices, model=MODEL, dry_run=False)
    assert set(spoken(season[0])[42:57]) == {"Z"}  # an unnamed cluster stays a voice of its own
    sv.apply_episode(season[0], voices, model=MODEL, dissolve="mixed")
    assert set(spoken(season[0])[42:57]) == {"Z"}  # Z is not called mixed
    cards = load_json(sv.before_path(season[0], "speakers"))
    for card in cards:
        if card["diarizer_label"] == "Z":
            card["role"] = "merged contestant voices"
    save_json(sv.before_path(season[0], "speakers"), cards)
    sv.apply_episode(season[0], voices, model=MODEL, dissolve="mixed", dissolve_reject=0.0)
    assert set(spoken(season[0])[42:57]) <= {"Alice Smith", "Bob Jones"}  # no reject threshold: dissolved whole
    sv.apply_episode(season[0], voices, model=MODEL, dissolve="mixed")
    assert set(spoken(season[0])[42:57]) == {"Z"}  # Z is C, unlike every known person: a stranger keeps the words


def test_dissolve_keeps_a_stranger_but_gives_known_words_to_their_people(tmp_path: Path, season: list[Path]) -> None:
    """A mixed unnamed cluster with Alice's words and a stranger's: Alice's words go to her, the stranger's stay."""
    voices = sv.build_voices(season, MODEL, 20)
    e4 = make_episode(tmp_path / "work", "e4", [("P", "A", 20), ("Z", "A", 10), ("Z", "C", 12), ("Q", "B", 20)],
                      {"P": "Alice Smith", "Q": "Bob Jones", "Z": None}, seed=7)
    cards = load_json(e4 / "speakers.json")
    for card in cards:
        if card["diarizer_label"] == "Z":
            card["role"] = "mixed voices"
    save_json(e4 / "speakers.json", cards)
    sv.apply_episode(e4, voices, model=MODEL, dissolve="mixed")
    said = spoken(e4)
    assert set(said[20:30]) == {"Alice Smith"} and set(said[30:42]) == {"Z"}
    sv.apply_episode(e4, voices, model=MODEL, dissolve="mixed", dissolve_reject=0.0)
    assert "Z" not in spoken(e4)


def test_residual_states_need_enough_stranger_words() -> None:
    known = [np.eye(DIM)[0], np.eye(DIM)[1]]
    emb = np.stack([np.eye(DIM)[0]] * 6 + [np.eye(DIM)[2]] * 4 + [np.eye(DIM)[3]] * 6)
    own: list[str | None] = ["X"] * 10 + ["Y"] * 6
    sources: list[str | None] = [None] * 16
    out = sv.residual_states(emb, own, sources, {"X", "Y"}, known)
    assert set(out) == {"Y"} and out["Y"][1] == 6 and np.isclose(out["Y"][0][3], 1.0)  # X: only 4 stranger words
    assert sv.residual_states(emb, own, sources, {"Y"}, known, reject=0.0) == {}
    assert sv.residual_states(emb, own, ["ocr"] * 16, {"Y"}, known) == {}  # on-screen captions do not count


def test_dissolve_mixed_keeps_named_guest_clusters(season: list[Path]) -> None:
    """A named episodic character not in season voices must stay its own cluster even if LLM notes 'mixed'."""
    voices = sv.build_voices(season, MODEL, 20)
    sv.apply_episode(season[0], voices, model=MODEL, dry_run=False)
    cards = load_json(sv.before_path(season[0], "speakers"))
    for card in cards:
        if card["diarizer_label"] == "Z":
            card["name"] = "Takuo"
            card["role"] = "biker; mixed speaker cluster"
    save_json(sv.before_path(season[0], "speakers"), cards)
    sv.apply_episode(season[0], voices, model=MODEL, dissolve="mixed")
    assert set(spoken(season[0])[42:57]) == {"Takuo"}


def test_clean_voices_come_from_cards_and_named_lines(season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """S02E05: a mixed cluster named after one card made the person's voice an average of several people."""
    monkeypatch.setattr(sv, "subtitle_hints", lambda episode: WordHints(persons={"ALI": list(range(0, 12)) + list(range(20, 30))})
                        if episode.folder.name == "e1" else None)
    plain = sv.build_voices(season, MODEL, 20, cast=CAST)
    clean = sv.build_voices(season, MODEL, 20, cast=CAST, source="clean")
    alice = clean.names.index("Alice Smith")
    assert clean.counts[alice] == 22  # her 22 named words, not the 30 + 60 + 30 under her name
    assert clean.vectors[alice][AXIS["B"]] < plain.vectors[plain.names.index("Alice Smith")][AXIS["B"]]
    assert clean.counts[clean.names.index("Bob Jones")] == plain.counts[plain.names.index("Bob Jones")]  # no clean words: as before
    assert clean.fingerprint != plain.fingerprint


def test_clean_voice_cache_does_not_replace_the_default(
    tmp_path: Path, season: list[Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The experimental source is still used; switching it must not reuse the other source's cache."""
    monkeypatch.setattr(
        sv, "subtitle_hints",
        lambda episode: WordHints(persons={"ALICE": list(range(12)) + list(range(20, 30))})
        if episode.folder.name == "e1" else None,
    )
    path = tmp_path / "voices.npz"
    plain = sv.ensure_voices(season, path, MODEL, 20)
    clean = sv.ensure_voices(season, path, MODEL, 20, source="clean")
    assert clean.counts[clean.names.index("Alice Smith")] == 22
    assert clean.fingerprint != plain.fingerprint
    restored = sv.ensure_voices(season, path, MODEL, 20)
    assert restored.fingerprint == plain.fingerprint and restored.counts == plain.counts


@pytest.mark.parametrize("source", [None, "all", "clean"])
def test_run_forwards_the_live_voice_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str | None,
) -> None:
    run, args, config, files, _ = _season_run(tmp_path, monkeypatch)
    if source is not None:
        config["season_voices"]["voice_source"] = source
    seen: dict[str, Any] = {}

    def apply(every: list[Path], targets: list[Path], path: Path, **kwargs: Any) -> dict[str, sv.Result]:
        seen.update(kwargs)
        return {folder.name: sv.Result("unchanged", "") for folder in targets}

    monkeypatch.setattr(sv, "apply_season", apply)
    run.run_season_voices(files, tmp_path / "work", args, config, ["vosk"])
    assert seen["voice_source"] == (source or "all")
    assert seen["tribe_prior"] == 0.0


def test_cli_forwards_clean_voice_source(
    season: list[Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def apply(*args: Any, **kwargs: Any) -> dict[str, sv.Result]:
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(sv, "apply_season", apply)
    sv.main([str(season[0].parent), "--dry-run", "--voice-source", "clean", "--tribe-prior", "0.1"])
    assert seen["voice_source"] == "clean" and seen["tribe_prior"] == 0.1


# ---------------------------------------------------------------- voice identities
def test_an_unnamed_voice_with_an_identity_is_a_season_person(tmp_path: Path) -> None:
    root = tmp_path / "ids"
    kinds = {"A": "Alice Smith", "B": "Bob Jones"}
    folders = []
    for k, name in enumerate(("e1", "e2")):
        runs: list[Run] = [("P", "A", 30), ("Q", "B", 30), ("X", "D", 14), ("P", "A", 10), ("X", "D", 14)]
        folder = make_episode(root, name, runs, {"P": kinds["A"], "Q": kinds["B"], "X": None}, seed=10 + k)
        cards = load_json(folder / "speakers.json")
        next(c for c in cards if c["diarizer_label"] == "X")["identity"] = "V01"
        save_json(folder / "speakers.json", cards)
        folders.append(folder)
    voices_path = root / "ids.season_voices.npz"
    results = sv.apply_season(folders, folders, voices_path, model=MODEL, min_words=20)
    assert all(r.status == "applied" for r in results.values())
    voices = sv.SeasonVoices.load(voices_path)
    assert voices is not None and "V01" in voices.names and voices.person_of("V01") == "V01"
    assert voices.person_of("V02") is None
    for folder in folders:
        cards = {c["id"]: c for c in load_json(folder / "speakers.json")}
        who = [cards[w["speaker"]] for w in load_json(folder / "words.json")]
        d_words = [c for c, w in zip(who, range(len(who))) if c.get("identity") == "V01"]
        assert len(d_words) == 28 and all(c["name"] is None and c["season_voice"] for c in d_words)
        card = next(c for c in cards.values() if c.get("identity") == "V01")
        assert card["diarizer_label"] == "V:V01" and card["label_ru"] is None and card["name_source"] is None
        report = load_json(folder / "season_voices.json")
        assert report["per_person"]["V01"] == {"before": 28, "after": 28}
        assert report["people"] == 3


# ---------------------------------------------------------------- guests: candidates only where they were seen
GUEST_CAST = {"cast": [
    {"name": "Alice Smith", "aliases": [], "gender": "female", "role": "Contestant; Tagi tribe"},
    {"name": "Bob Jones", "aliases": [], "gender": "male", "role": "Loved-one guest in episode 13"},
    {"name": "Jeff Probst", "aliases": [], "gender": "male", "role": "Reunion host"},
]}


def test_core_people_come_from_the_cast_roles(season: list[Path]) -> None:
    voices = sv.build_voices(season, MODEL, 20)
    assert sv.core_people(voices) is None  # no cast: no rule
    voices.cast = GUEST_CAST
    assert sv.core_people(voices) == {"Alice Smith"}  # a guest is not core; Bob is a loved-one guest
    voices.cast = {"cast": [{"name": "Alice Smith"}, {"name": "Bob Jones", "role": ""}]}
    assert sv.core_people(voices) == {"Alice Smith", "Bob Jones"}  # no roles at all: every member is core
    voices.cast = {"cast": [{"name": "Alice Smith", "role": "Contestant"}]}
    assert sv.core_people(voices) == {"Alice Smith"}  # Bob is not in the cast: not core


def test_a_guest_is_a_candidate_only_where_there_is_evidence(season: list[Path]) -> None:
    """Bob (a guest) has a card in e1-e3 here; take it away from e1 and his words there go elsewhere."""
    voices = sv.build_voices(season, MODEL, 20, cast=GUEST_CAST)
    assert "Bob Jones" in voices.names
    sv.apply_episode(season[1], voices, model=MODEL, guests="home")
    assert "Bob Jones" in spoken(season[1])  # his own card: kept
    report = load_json(season[1] / sv.REPORT)
    assert report["dropped_candidates"] == []
    cards = load_json(season[0] / "speakers.json")
    for card in cards:
        if card["diarizer_label"] in ("Y",):
            card["name"] = None  # e1: nobody named Bob any more
    save_json(season[0] / "speakers.json", cards)
    sv.apply_episode(season[0], voices, model=MODEL, guests="home")
    assert "Bob Jones" not in spoken(season[0])
    assert load_json(season[0] / sv.REPORT)["dropped_candidates"] == ["Bob Jones"]
    result = sv.apply_episode(season[0], voices, model=MODEL)  # "everywhere": nobody is dropped
    assert result.report["dropped_candidates"] == []


def test_a_subtitle_label_keeps_a_guest_a_candidate(season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    voices = sv.build_voices(season, MODEL, 20, cast=GUEST_CAST)
    cards = load_json(season[0] / "speakers.json")
    for card in cards:
        if card["diarizer_label"] == "Y":
            card["name"] = None
    save_json(season[0] / "speakers.json", cards)
    monkeypatch.setattr(sv, "subtitle_hints", lambda episode: WordHints(persons={"BOB": list(range(30, 42))}))
    sv.apply_episode(season[0], voices, model=MODEL, guests="home")
    assert load_json(season[0] / sv.REPORT)["dropped_candidates"] == []
    assert spoken(season[0])[30:42] == ["Bob Jones"] * 12


def test_guests_default_is_everywhere_and_reaches_the_cli(season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(sv, "apply_season", lambda *a, **k: seen.append(k["guests"]) or {})
    root = season[0].parent
    sv.main([str(root)])
    sv.main([str(root), "--guests", "home"])
    assert seen == ["everywhere", "home"]


# ---------------------------------------------------------------- tribes and groups are nobody (M5A, S50 "Kalo")
TRIBE_CAST = {"cast": [
    {"name": "Alice Smith", "aliases": ["Ali"], "gender": "female", "role": "Contestant; Kalo tribe"},
    {"name": "Bob Jones", "aliases": [], "gender": "male", "role": "Contestant; Vatu tribe"},
    {"name": "Jeff Probst", "aliases": ["Jeff"], "gender": "male", "role": "Host"},
]}


@pytest.fixture()
def kalo_season(tmp_path: Path) -> list[Path]:
    """The season fixture plus e4, where a chorus (true voice C, 25 words) was named "Kalo" from its "KALO:" label."""
    root = tmp_path / "work"
    e1 = make_episode(root, "e1", [("X", "A", 12), ("X", "B", 8), ("X", "A", 10), ("Y", "B", 12), ("Z", "C", 15)],
                      {"X": "Alice Smith", "Y": "Bob Jones", "Z": None}, seed=1)
    e2 = make_episode(root, "e2", [("P", "A", 40), ("Q", "B", 40), ("P", "A", 20)], {"P": "Alice Smith", "Q": "Bob Jones"}, seed=2)
    e4 = make_episode(root, "e4", [("P", "A", 30), ("K", "C", 25), ("Q", "B", 30)],
                      {"P": "Alice Smith", "K": "Kalo", "Q": "Bob Jones"}, seed=4)
    return [e1, e2, e4]


def _kalo_hints(monkeypatch: pytest.MonkeyPatch) -> None:
    hints = WordHints(persons={"KALO": list(range(30, 55)), "ALI": [0, 1, 2]})
    monkeypatch.setattr(sv, "subtitle_hints",
                        lambda episode, **options: copy_hints(hints) if episode.folder.name == "e4" else None)


def copy_hints(hints: WordHints) -> WordHints:
    return WordHints(persons={k: list(v) for k, v in hints.persons.items()}, turns=set(hints.turns))


def test_tribe_gets_a_season_voice_only_without_the_guard(kalo_season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from stt.tribes import nonperson_names

    _kalo_hints(monkeypatch)
    legacy = sv.build_voices(kalo_season, MODEL, 20, cast=TRIBE_CAST)
    assert "Kalo" in legacy.names  # the S50 bug: a tribe's chorus became a person of the season
    guarded = sv.build_voices(kalo_season, MODEL, 20, cast=TRIBE_CAST, nonpersons=nonperson_names(TRIBE_CAST))
    assert "Kalo" not in guarded.names and set(guarded.names) == {"Alice Smith", "Bob Jones"}
    assert guarded.fingerprint != legacy.fingerprint  # the saved voices are built again with the guard
    assert sv.fingerprint(kalo_season, MODEL, 20, TRIBE_CAST) == legacy.fingerprint  # no guard: the old fingerprint


def test_tribe_gets_no_state_and_its_card_no_name(kalo_season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from stt.tribes import nonperson_names

    _kalo_hints(monkeypatch)
    names = nonperson_names(TRIBE_CAST)
    legacy = sv.build_voices(kalo_season, MODEL, 20, cast=TRIBE_CAST)
    legacy.nonpersons = frozenset(names)  # voices made before the guard still hold Kalo: no state of it either
    result = sv.apply_episode(kalo_season[2], legacy, model=MODEL)
    cards = load_json(kalo_season[2] / "speakers.json")
    assert not any(c.get("name") == "Kalo" or "Kalo" in str(c.get("diarizer_label")) for c in cards)
    chorus = next(c for c in cards if c.get("rejected_name") == "Kalo")
    assert chorus["name"] is None and chorus["diarizer_label"] == "K"  # an unnamed voice, as the diarizer had it
    assert result.report["not_persons"] == ["Kalo"]
    assert all(w["text"] for w in load_json(kalo_season[2] / "words.json"))  # the words (text) are all still there
    first = load_json(kalo_season[2] / "speakers.before_voices.json")
    assert any(c.get("name") == "Kalo" for c in first)  # the saved first pass is not rewritten


def test_manual_override_keeps_a_tribe_name(kalo_season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from stt.runner import save_json as save
    from stt.tribes import nonperson_names

    _kalo_hints(monkeypatch)
    save(kalo_season[2] / "speakers.override.json", {"S02": {"name": "Kalo"}})  # a person says e4's S02 is Kalo
    # add an automatic "Kalo" card in e1 (no manual override in e1): e4's override must NOT unlock e1's automatic card
    e1_cards = load_json(kalo_season[0] / "speakers.json")
    next(c for c in e1_cards if c["diarizer_label"] == "Z").update(name="Kalo", name_source="subtitles")
    save(kalo_season[0] / "speakers.json", e1_cards)
    names = nonperson_names(TRIBE_CAST)
    voices = sv.build_voices(kalo_season, MODEL, 20, cast=TRIBE_CAST, nonpersons=names)
    assert "Kalo" in voices.names
    # only e4's overridden 25 words count; e1's 15 automatic words were still rejected by guard_cards
    assert voices.counts[voices.names.index("Kalo")] == 25
    result_e1 = sv.apply_episode(kalo_season[0], voices, model=MODEL, guests="home")
    assert result_e1.report["not_persons"] == ["Kalo"]
    assert not any(c.get("name") == "Kalo" for c in load_json(kalo_season[0] / "speakers.json"))


def test_real_guest_outside_the_cast_stays_a_person(kalo_season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from stt.tribes import nonperson_names

    cards = load_json(kalo_season[2] / "speakers.json")
    next(c for c in cards if c["name"] == "Kalo")["name"] = "Dr. Joe"
    save_json(kalo_season[2] / "speakers.json", cards)
    voices = sv.build_voices(kalo_season, MODEL, 20, cast=TRIBE_CAST, nonpersons=nonperson_names(TRIBE_CAST))
    assert "Dr. Joe" in voices.names


def test_apply_season_passes_the_guard_and_the_repair_option(kalo_season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from stt.tribes import NonpersonGuard

    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(sv, "subtitle_hints", lambda episode, **options: seen.append(options))
    path = kalo_season[0].parent / "work.season_voices.npz"
    save_json(path.with_name("work.cast.json"), TRIBE_CAST)
    monkeypatch.setattr(sv, "prepare_embeddings", lambda folders, model: None)
    results = sv.apply_season(kalo_season, [kalo_season[2]], path, model=MODEL, min_words=20,
                              nonperson_guard=NonpersonGuard(), short_hint_repair=True)
    assert results["e4"].status == "applied"
    assert seen and all(o.get("short_repair") and "kalo" in o.get("nonpersons", ()) for o in seen)
    assert "Kalo" not in sv.SeasonVoices.load(path).names


# ---------------------------------------------------------------- permanent person ids (M5B)
def _with_person_ids(folder: Path, ids: dict[str, str]) -> None:
    cards = load_json(folder / "speakers.json")
    for card in cards:
        if card.get("name") in ids:
            card["person_id"] = ids[card["name"]]
    save_json(folder / "speakers.json", cards)


def test_person_ids_survive_the_renumbering(tmp_path: Path, season: list[Path]) -> None:
    _with_person_ids(season[0], {"Alice Smith": "P001"})  # e1: only Alice's card has an id
    _with_person_ids(season[1], {"Alice Smith": "P001", "Bob Jones": "P002"})
    path = tmp_path / "s.season_voices.npz"
    voices = sv.ensure_voices(season, path, MODEL, 20)
    assert voices.cards["Alice Smith"]["person_id"] == "P001" and voices.cards["Bob Jones"]["person_id"] == "P002"
    assert sv.SeasonVoices.load(path).cards == voices.cards  # type: ignore[union-attr]
    sv.apply_episode(season[0], voices, model=MODEL)
    cards = {c.get("name") or c["diarizer_label"]: c for c in load_json(season[0] / "speakers.json")}
    assert cards["Alice Smith"]["person_id"] == "P001"
    assert cards["Bob Jones"]["person_id"] == "P002"  # e1's Bob card had none: the season's card gives it
    assert "person_id" not in cards["Z"]
    rows = load_json(season[0] / "subs.en.json")
    assert {r["speaker"]: r.get("person_id") for r in rows} == {c["id"]: c.get("person_id") for c in cards.values()}


def test_season_voices_without_person_ids_load_as_before(tmp_path: Path, season: list[Path]) -> None:
    path = tmp_path / "s.season_voices.npz"
    voices = sv.ensure_voices(season, path, MODEL, 20)  # first-pass cards of an older run: no ids anywhere
    loaded = sv.SeasonVoices.load(path)
    assert loaded is not None and all("person_id" not in c for c in loaded.cards.values())
    sv.apply_episode(season[0], voices, model=MODEL)
    assert all("person_id" not in c for c in load_json(season[0] / "speakers.json"))


def test_merge_identities_off_keeps_spellings_apart_but_follows_the_cast() -> None:
    cast = {"cast": [{"name": "Kilby", "aliases": ["Danny Kilby"]}]}
    keys = sv.group_names({"Jon Misch": 30, "John Misch": 20, "Kilby": 40, "Danny Kilby": 300}, cast, merge=False)
    assert keys["Jon Misch"] != keys["John Misch"]
    assert keys["Kilby"] == keys["Danny Kilby"] == "Danny Kilby"  # the cast says these are one person
    voices = sv.SeasonVoices(["Jon Misch", "John Misch"], np.zeros((2, 2)), [30, 20], MODEL, merge_identities=False)
    assert voices.person_of("Jon Misch") == "Jon Misch" and voices.person_of("Jon") is None
    assert sv.SeasonVoices(["Jon Misch"], np.zeros((1, 2)), [30], MODEL).person_of("Jon") == "Jon Misch"


# ---------------------------------------------------------------- M6C review: residual states, mixed_with, diarization
def test_residual_states_skip_known_people_whose_single_words_are_weak() -> None:
    """S51: single 1-second word prints of a known person sit at ~0.40 to their voice, their mean at ~0.80. Words each
    under ``reject`` that still average to a known person are that person's noisy words: no residual state."""
    known = [np.eye(DIM)[0]]
    noisy = [0.4 * np.eye(DIM)[0] + 0.9 * np.eye(DIM)[k] for k in range(1, 7)]  # each ~0.41 to the person
    emb = np.stack(noisy)
    own: list[str | None] = ["X"] * 6
    words_alone = (emb / np.linalg.norm(emb, axis=1, keepdims=True)) @ known[0]
    assert np.all(words_alone < sv.DISSOLVE_REJECT_COS)
    assert sv.residual_states(emb, own, [None] * 6, {"X"}, known, min_words=5) == {}


def test_residual_states_drop_broken_words_and_norm_before_the_mean() -> None:
    known = [np.eye(DIM)[0], np.eye(DIM)[1]]
    stranger = [np.eye(DIM)[3] * 100.0] + [np.eye(DIM)[4]] * 5  # one loud word must not own the mean
    broken = [np.zeros(DIM), np.full(DIM, np.nan), np.full(DIM, np.inf)]
    emb = np.stack(stranger + broken)
    own: list[str | None] = ["Y"] * 9
    out = sv.residual_states(emb, own, [None] * 9, {"Y"}, known)
    assert set(out) == {"Y"} and out["Y"][1] == 6
    assert out["Y"][0][4] > out["Y"][0][3] > 0  # unit-normed words: 5 of axis 4 outweigh one loud word of axis 3
    # four good words and three broken ones are not enough (DISSOLVE_MIN_WORDS good words are needed)
    assert sv.DISSOLVE_MIN_WORDS == 5
    assert sv.residual_states(np.stack(stranger[2:] + broken), ["Y"] * 7, [None] * 7, {"Y"}, known) == {}


def test_residuals_are_judged_against_subtitle_only_people(season: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """A dissolved cluster whose words are a person only the subtitles name (``OWN_STATE``) is no stranger."""
    seen: list[list[np.ndarray]] = []
    real = sv.residual_states

    def spy(emb: Any, own: Any, sources: Any, gone: Any, known: list[np.ndarray], *a: Any, **k: Any) -> Any:
        seen.append(known)
        return real(emb, own, sources, gone, known, *a, **k)

    monkeypatch.setattr(sv, "residual_states", spy)
    hints = type("H", (), {"persons": {"DIRK": list(range(0, WordHints.min_words))}, "turns": []})()
    monkeypatch.setattr(sv, "episode_hints", lambda data, voices: hints)
    voices = sv.build_voices(season, MODEL, 20)
    monkeypatch.setattr(type(voices), "by_first_name", lambda self, label: None)
    monkeypatch.setattr(type(voices), "own_name", lambda self, label: "Dirk")
    sv.apply_episode(season[0], voices, model=MODEL, dissolve="mixed", dry_run=True)
    assert seen and len(seen[-1]) == len(voices.names) + 1  # every season person plus the subtitle-only Dirk


def test_cards_with_mixed_with_give_no_words_to_the_voice(season: list[Path]) -> None:
    plain = sv.build_voices(season, MODEL, 20)
    cards = load_json(season[0] / "speakers.json")
    for card in cards:
        if card["diarizer_label"] == "X":
            card["mixed_with"] = ["S02"]  # named Alice, role "contestant": a partial mix, still one person
    save_json(season[0] / "speakers.json", cards)
    clean = sv.build_voices(season, MODEL, 20)
    alice = clean.names.index("Alice Smith")
    assert plain.counts[plain.names.index("Alice Smith")] - clean.counts[alice] == 30
    assert clean.vectors[alice][AXIS["B"]] < plain.vectors[plain.names.index("Alice Smith")][AXIS["B"]]


def test_gender_bias_skips_cards_with_mixed_with() -> None:
    from types import SimpleNamespace

    states = {"V:Ann": np.eye(DIM)[0]}
    card = {"diarizer_label": "X", "gender": "male", "gender_conf": 0.99, "role": "contestant", "name": "Bo"}
    old = SimpleNamespace(cards=[card])
    assert sv._gender_bias(old, ["X", "X"], states, {"V:Ann": "female"})  # a clean male cluster: penalised
    card["mixed_with"] = ["S07"]
    assert sv._gender_bias(old, ["X", "X"], states, {"V:Ann": "female"}) == {}


def test_output_digest_follows_the_stage_params() -> None:
    plain = sv._output_digest([], {}, [], [])
    assert sv._output_digest([], {}, [], [], None) == plain
    a = sv._output_digest([], {}, [], [], {"dissolve_reject": 0.45})
    b = sv._output_digest([], {}, [], [], {"dissolve_reject": 0.5})
    assert len({plain, a, b}) == 3


def test_dissolve_reject_is_in_the_config_and_the_report(season: list[Path]) -> None:
    config = json.loads((Path(__file__).resolve().parents[1] / "stt_config.json").read_text(encoding="utf-8"))
    assert config["season_voices"]["dissolve_reject"] == pytest.approx(sv.DISSOLVE_REJECT_COS)
    voices = sv.build_voices(season, MODEL, 20)
    result = sv.apply_episode(season[0], voices, model=MODEL, dissolve="mixed", dissolve_reject=0.3, dry_run=True)
    assert result.report["params"]["dissolve_reject"] == pytest.approx(0.3)


def _diar(folder: Path, name: str, speakers: list[str], mtime: float) -> Path:
    import os

    path = folder / name
    save_json(path, {"turns": [{"start": float(k), "end": float(k) + 1.0, "speaker": s}
                               for k, s in enumerate(speakers)]})
    os.utime(path, (mtime, mtime))
    return path


def test_active_diarization_follows_the_voice_record(tmp_path: Path) -> None:
    import os

    raw = _diar(tmp_path, "diarization.d.json", ["A", "B"], 1000)
    refined = _diar(tmp_path, "diarization.d.refined.r.json", ["A", "B"], 2000)
    assert sv.active_diarization_file(tmp_path) == refined  # no record: refined first
    voice = tmp_path / "voice.d.json"
    save_json(voice, {"diarization": raw.name})  # --refine-speakers none: an old refined file stays on disk
    assert sv.active_diarization_file(tmp_path) == raw
    assert sv.active_diarization_file(tmp_path, {"A"}) == raw
    # a record whose file misses the labels falls back to the files that cover them
    regrouped = _diar(tmp_path, "diarization.d.refined.g.json", ["SPEAKER_00", "SPEAKER_01"], 500)
    assert sv.active_diarization_file(tmp_path, {"SPEAKER_01"}) == regrouped
    save_json(voice, {"diarization": regrouped.name})
    os.utime(voice, (3000, 3000))
    assert sv.active_diarization_file(tmp_path) == regrouped
    save_json(voice, {"diarization": "../elsewhere.json"})  # never outside the episode folder
    assert sv.active_diarization_file(tmp_path) == refined
    assert sv.active_diarization_file(tmp_path, {"Z"}) is None


def test_find_diarization_uses_the_active_file(tmp_path: Path) -> None:
    raw = _diar(tmp_path, "diarization.d.json", ["A", "B"], 1000)
    _diar(tmp_path, "diarization.d.refined.r.json", ["A", "B", "C"], 2000)
    save_json(tmp_path / "voice.d.json", {"diarization": raw.name})
    cards = [{"diarizer_label": "A", "cues": 3}, {"diarizer_label": "V:Ann", "cues": 2}]
    found = sv.find_diarization(tmp_path, cards)
    assert found is not None and set(found.speakers) == {"A", "B"}


def test_season_voices_does_not_collide_distinct_cast_members() -> None:
    tar_cast = {"cast": [
        {"name": "Brenda", "aliases": ["Brenda Mehta"], "gender": "female", "role": "Contestant"},
        {"name": "Brennan", "aliases": ["Brennan Swain"], "gender": "male", "role": "Contestant"},
        {"name": "Margaretta", "aliases": ["Margaretta Groark"], "gender": "female", "role": "Contestant"},
        {"name": "Margarita", "aliases": ["Margarita Mesa"], "gender": "female", "role": "Contestant"},
        {"name": "Sophie Segreti", "aliases": ["Sophie"], "gender": "female", "role": "Contestant"},
        {"name": "Sophi Balerdi", "aliases": ["Sophi"], "gender": "female", "role": "Contestant"},
    ]}
    grouped = sv.group_names({"Margarita": 100, "Margaretta": 20, "Brennan": 80, "Brenda": 30,
                              "Sophie Segreti": 60, "Sophi": 40}, cast=tar_cast)
    assert grouped["Margaretta"] == "Margaretta" and grouped["Margarita"] == "Margarita"
    assert grouped["Brenda"] == "Brenda" and grouped["Brennan"] == "Brennan"
    assert grouped["Sophi"] == "Sophi" and grouped["Sophie Segreti"] == "Sophie Segreti"

    voices = sv.SeasonVoices(["Margarita", "Brennan", "Sophie Segreti"], np.eye(3), [50, 50, 50], MODEL, cast=tar_cast)
    assert voices.person_of("Margaretta") is None and voices.by_first_name("MARGARETTA") is None
    assert voices.person_of("Brenda") is None and voices.by_first_name("BRENDA") is None
    assert voices.person_of("Sophi") is None and voices.by_first_name("SOPHI") is None
    assert voices.by_first_name("MARGARITA") == "Margarita" and voices.by_first_name("BRENNAN") == "Brennan"
    # Anime (merge_identities=False): Light Yagami in cast (no aliases) still matches season voice "Light".
    anime_cast = {"cast": [{"name": "Light Yagami", "gender": "male", "role": "Main"}]}
    anime_v = sv.SeasonVoices(["Light"], np.eye(1), [50], MODEL, cast=anime_cast, merge_identities=False)
    assert anime_v.by_first_name("LIGHT") == "Light"


def test_local_card_and_short_own_state_preserve_sdh_labels_in_apply_episode() -> None:
    tar_cast = {"cast": [
        {"name": "Joe", "aliases": ["Joe Baldassare"], "gender": "male", "role": "Contestant"},
        {"name": "Rob", "aliases": ["Rob Frisbee"], "gender": "male", "role": "Contestant"},
        {"name": "Kim", "aliases": ["Kim Smith"], "gender": "female", "role": "Contestant"},
    ]}
    cards = [
        {"id": "S08", "diarizer_label": "12", "name": "Joe", "gender": "male"},
        {"id": "S09", "diarizer_label": "99", "name": "Joe", "gender": "male", "role": "mixed cluster"},
        {"id": "S10", "diarizer_label": "7", "name": "   ", "gender": "unknown"},
        {"id": "S12", "diarizer_label": "5", "name": "Rob", "gender": "male"},
    ]
    states = {"12": np.array([1.0, 0.0]), "5": np.array([0.0, 1.0]), "7": np.array([0.5, 0.5]),
              "V:Rob": np.array([0.0, 1.0])}
    assert sv._local_card_for_label("JOE", cards, states, tar_cast) == "12"
    assert sv._local_card_for_label("KIM", cards, states, tar_cast) is None
    # Ambiguous without cast (two non-mixed cards named Joe): returns None.
    ambiguous = [{"id": "S08", "diarizer_label": "12", "name": "Joe"},
                 {"id": "S09", "diarizer_label": "5", "name": "Joe"}]
    assert sv._local_card_for_label("JOE", ambiguous, states, None) is None
