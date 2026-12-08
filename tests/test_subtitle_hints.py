"""Existing subtitles as speaker hints: fixed words, own states, turn marks (fake embedder, no GPU)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from stt.assemble import CueOptions, smooth_speakers
from stt.boundaries import OWN_STATE, RelabelParams, WordHints, plan_states, relabel_words, restore_fixed
from stt.speakers import apply_subtitle_names
from stt.subtitle_hints import SubtitleInfo, build_hints, evidence, report, subtitle_persons
from stt.types import Word
from tests.test_boundaries import PERIOD, FakeEmbedder, labels, scene


def _labels(words: list[Word]) -> list[str | None]:
    return [w.speaker for w in words]


def _srt(path: Path, lines: list[tuple[float, float, str]]) -> Path:
    def stamp(t: float) -> str:
        return f"00:{int(t // 60):02d}:{int(t) % 60:02d},{int(round((t % 1) * 1000)):03d}"

    path.write_text("\n".join(f"{k}\n{stamp(a)} --> {stamp(b)}\n{text}\n" for k, (a, b, text) in enumerate(lines, 1)),
                    encoding="utf-8")
    return path


def _episode(n_lines: int = 30, per_line: int = 4) -> list[Word]:
    """Words w0 w1 ... (unique tokens), ``per_line`` per subtitle line, 0.6 s apart, from second 10."""
    return [Word(10 + i * PERIOD, 10 + i * PERIOD + 0.3, f"w{i}") for i in range(n_lines * per_line)]


def _lines(words: list[Word], who: list[str], per_line: int = 4, mark: str = "{}: ", broken: set[int] | None = None) -> list[tuple[float, float, str]]:
    out = []
    for k, person in enumerate(who):
        chunk = words[k * per_line:(k + 1) * per_line]
        text = " ".join(f"zz{k}q{j}" if k in (broken or set()) else w.text for j, w in enumerate(chunk))
        out.append((chunk[0].start - 0.05, chunk[-1].end + 0.05, mark.format(person) + text))
    return out


def test_fixed_words_survive_smoothing() -> None:
    # one 8-word sentence: four words of A's line, four of B's line; the majority vote would give all eight to one speaker
    words = [Word(i * PERIOD, i * PERIOD + 0.3, f"w{i}" + ("." if i == 7 else ""), speaker="A" if i < 4 else "B") for i in range(8)]
    fixed = {i: "A" if i < 4 else "B" for i in range(8)}
    smoothed = smooth_speakers(words, CueOptions())
    assert len(set(_labels(smoothed))) == 1  # the problem
    assert "".join(w.speaker or "-" for w in restore_fixed(smoothed, fixed)) == "AAAABBBB"
    assert labels(words) == "AAAABBBB"  # inputs are not modified


def test_a_cluster_held_by_one_person_is_kept_and_merged_people_get_own_states() -> None:
    # cluster A holds Nick (words 0-19, 40-59) and Sandra (20-39); cluster C is Liz
    words, audio = scene("A" * 60 + "C" * 20, "A" * 20 + "B" * 20 + "A" * 20 + "C" * 20)
    hints = WordHints(persons={"NICK": list(range(0, 20)), "SANDRA": list(range(20, 40)), "LIZ": list(range(60, 80))})
    out, stats = relabel_words(words, audio, FakeEmbedder(), RelabelParams(), hints=hints)
    assert hints.state_of == {"LIZ": "C", "NICK": OWN_STATE + "NICK", "SANDRA": OWN_STATE + "SANDRA"}
    assert stats["own_states"] == 2
    got = _labels(out)
    assert got[:20] == ["P:NICK"] * 20 and got[20:40] == ["P:SANDRA"] * 20  # fixed
    assert got[40:60] == ["P:NICK"] * 20  # not hinted: the voice decides
    assert got[60:] == ["C"] * 20


def test_named_line_wins_against_the_audio_and_the_diarizer() -> None:
    # the audio of words 8-11 is B's voice, the diarizer says B, the subtitles say Sandra (cluster A's person)
    words, audio = scene("A" * 8 + "B" * 4 + "A" * 8 + "B" * 20, "A" * 8 + "B" * 4 + "A" * 8 + "B" * 20)
    free, _ = relabel_words(words, audio, FakeEmbedder(), RelabelParams())
    assert _labels(free)[8:12] == ["B"] * 4
    hints = WordHints(persons={"SANDRA": list(range(0, 12)) + list(range(12, 20)), "NICK": list(range(20, 40))})
    out, _ = relabel_words(words, audio, FakeEmbedder(), RelabelParams(), hints=hints)
    assert _labels(out)[:20] == ["A"] * 20
    assert hints.state_of["SANDRA"] == "A" or hints.state_of["SANDRA"].startswith(OWN_STATE)


def test_a_person_with_few_words_in_a_shared_cluster_takes_the_main_cluster() -> None:
    words, audio = scene("A" * 40, "A" * 40)
    own = [w.speaker for w in words]
    hints = WordHints(persons={"NICK": list(range(0, 25)), "BOB": [30, 31, 32]})
    extra = plan_states(words, own, hints, {"A"})
    # Nick owns and claims cluster A: Bob gets a pinned-only P:BOB (no centroid) instead of being locked to Nick.
    assert hints.state_of == {"NICK": "A", "BOB": "P:BOB"} and extra == {}
    assert all(hints.fixed[i] == "P:BOB" for i in (30, 31, 32))
    out, stats = relabel_words(words, audio, FakeEmbedder(), RelabelParams(passes=2), hints=hints)
    assert stats["own_states"] == 0
    assert _labels(out)[30:33] == ["P:BOB"] * 3
    assert all(lbl == "A" for i, lbl in enumerate(_labels(out)) if i not in (30, 31, 32))  # steals 0 words even on pass 2
    # Nobody holds 80% -> Nick gets P:NICK, A stays unclaimed; among Bob (6 words) and Ada (3 words), Bob has more seconds.
    hints = WordHints(persons={"NICK": list(range(0, 15)), "ADA": [20, 21, 22], "BOB": [30, 31, 32, 33, 34, 35]})
    plan_states(words, own, hints, {"A"})
    assert hints.state_of == {"NICK": "P:NICK", "BOB": "A", "ADA": "P:ADA"}
    # A person whose hinted words all had own=None still gets a pinned-only P:<NAME> state.
    unlabelled = [Word(w.start, w.end, w.text, speaker=None) if i in (35, 36) else w for i, w in enumerate(words)]
    hints_none = WordHints(persons={"NICK": list(range(0, 20)), "ANDERSON": [35, 36]})
    plan_states(unlabelled, [w.speaker for w in unlabelled], hints_none, {"A"})
    assert hints_none.state_of["ANDERSON"] == "P:ANDERSON" and hints_none.fixed[35] == "P:ANDERSON"


def test_without_viterbi_own_states_need_no_centroids() -> None:
    words, _ = scene("A" * 40, "A" * 40)
    hints = WordHints(persons={"NICK": list(range(0, 15)), "SANDRA": list(range(15, 30))})
    extra = plan_states(words, [w.speaker for w in words], hints, {"A"}, emb=None)
    assert extra == {}
    assert hints.state_of == {"NICK": "P:NICK", "SANDRA": "P:SANDRA"}
    assert len(hints.fixed) == 30


def test_nothing_changes_without_hints() -> None:
    words, audio = scene("AAAAAA" + "BBBBBB", "AABAAA" + "BBBBBB")
    base, base_stats = relabel_words(words, audio, FakeEmbedder(), RelabelParams())
    for hints in (None, WordHints()):
        out, stats = relabel_words(words, audio, FakeEmbedder(), RelabelParams(), hints=hints)
        assert _labels(out) == _labels(base)
        assert {k: v for k, v in stats.items() if k not in ("own_states", "embed_s")} == {k: v for k, v in base_stats.items() if k != "embed_s"}


def test_turn_marks_make_a_change_cheaper() -> None:
    # two speakers with close voices: without a mark the switch penalty keeps the middle word with the first speaker
    words, audio = scene("A" * 6 + "B" * 6, "A" * 6 + "B" * 6)
    emb = np.zeros((12, 8), dtype=np.float32)
    emb[:6, 0] = 1.0
    emb[6:, 0], emb[6:, 1] = 0.55, 0.835
    emb[6, 0], emb[6, 1] = 0.75, 0.66  # the first word of B is in between
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    class Fixed:
        def batch(self, windows: np.ndarray) -> np.ndarray:
            return emb

    own_a_all = [Word(w.start, w.end, w.text, speaker="A" if i < 7 else "B") for i, w in enumerate(words)]  # diarizer is late by one word
    plain, _ = relabel_words(own_a_all, audio, Fixed(), RelabelParams())
    marked, _ = relabel_words(own_a_all, audio, Fixed(), RelabelParams(), hints=WordHints(turns={6}))
    assert "".join(w.speaker or "-" for w in plain) == "AAAAAAABBBBB"
    assert "".join(w.speaker or "-" for w in marked) == "AAAAAABBBBBB"


def test_build_hints_from_named_lines_and_not_confirmed_lines(tmp_path: Path) -> None:
    words = _episode()
    who = ["SANDRA"] * 10 + ["NICK"] * 10 + ["LIZ"] * 10
    path = _srt(tmp_path / "ep.srt", _lines(words, who, broken={3, 12}))
    hints, info = build_hints(path, words)
    assert info.kind == "labels"
    assert (info.pinned_lines, info.not_confirmed) == (28, 2)
    assert hints.turns == set()
    assert sorted(hints.persons) == ["LIZ", "NICK", "SANDRA"]
    assert len(hints.persons["SANDRA"]) == 36 and len(hints.persons["NICK"]) == 36 and len(hints.persons["LIZ"]) == 40
    assert 12 not in {i // 4 for i in hints.persons["NICK"]}  # the line the audio does not confirm gives no words
    assert info.line_persons.count("SANDRA") == 9


def test_build_hints_shifts_by_the_start_of_the_piece(tmp_path: Path) -> None:
    words = _episode()
    lines = [(a + 100.0, b + 100.0, text) for a, b, text in _lines(words, ["NICK"] * 30)]
    hints, info = build_hints(_srt(tmp_path / "ep.srt", lines), words, start_s=100.0)
    assert info.pinned_lines == 30 and len(hints.persons["NICK"]) == 120


def test_build_hints_from_turn_marks(tmp_path: Path) -> None:
    words = _episode()
    path = _srt(tmp_path / "ep.srt", _lines(words, [""] * 30, mark=">> {}"))
    hints, info = build_hints(path, words)
    assert info.kind == "turns" and hints.persons == {}
    assert hints.turns == {4 * k for k in range(30)}


def test_plain_subtitles_give_no_hints(tmp_path: Path) -> None:
    words = _episode()
    hints, info = build_hints(_srt(tmp_path / "ep.srt", _lines(words, [""] * 30, mark="{}")), words)
    assert info.kind == "plain" and hints.persons == {} and hints.turns == set()


def test_evidence_names_the_person_and_marks_the_host() -> None:
    hints = WordHints(state_of={"SANDRA": "P:SANDRA", "NICK": "A", "BOB": "A", "_HOST": "H", "ONCE": "Z"})
    info = SubtitleInfo("labels", 0.0, 20, 0, ["SANDRA"] * 5 + ["NICK"] * 4 + ["BOB"] * 4 + ["_HOST"] * 3 + ["ONCE"])
    assert evidence(hints, info) == {"P:SANDRA": ["caption label: SANDRA x5"], "H": ["host per subtitles x3"]}
    assert subtitle_persons(hints, info) == {"P:SANDRA": "SANDRA"}  # A is shared by two people, Z has one line, H is the host


def test_report_counts_relabelled_fixed_words() -> None:
    words, _ = scene("AAAA", "AAAA")
    final = [Word(w.start, w.end, w.text, speaker="P:NICK" if i < 2 else "A") for i, w in enumerate(words)]
    hints = WordHints(persons={"NICK": [0, 1]}, state_of={"NICK": "P:NICK"}, fixed={0: "P:NICK", 1: "P:NICK"})
    info = SubtitleInfo("labels", 0.3, 20, 2, ["NICK"] * 20)
    assert report(hints, info, final, [w.speaker for w in words]) == {
        "kind": "labels", "offset_s": 0.3, "pinned_lines": 20, "not_confirmed": 2, "fixed_words": 2, "turns": 0,
        "persons": {"NICK": {"label": "P:NICK", "words": 2}}, "relabelled": 2}


def test_subtitle_name_fills_only_an_open_name() -> None:
    speakers = [{"id": "S01", "subtitle_person": "O'NEIL", "name": None}, {"id": "S02", "subtitle_person": "LIZ", "name": "Elizabeth"},
                {"id": "S03", "name": None}]
    apply_subtitle_names(speakers)
    assert [s["name"] for s in speakers] == ["O'Neil", "Elizabeth", None]
    assert speakers[0]["name_source"] == "subtitles" and "name_source" not in speakers[2]


def _episode_run(tmp_path: Path, config: dict, **flags: bool):  # type: ignore[no-untyped-def]
    import argparse

    from stt.run import Episode

    args = argparse.Namespace(season_glossary=None, force=None, until="dub", **flags)
    return Episode(tmp_path / "Season 1" / "Survivor.S01E02.mkv", tmp_path / "out", args, config)


def test_run_assembles_again_only_when_the_subtitle_source_changed(monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    import stt.subtitles as subs

    found = {"origin": "sidecar", "kind": "labels", "sha1": "abc", "labels": 80}
    calls: list[Path] = []
    monkeypatch.setattr(subs, "find_subtitles", lambda media, out, cfg: calls.append(out) or found)
    config = {"subtitles": {"enabled": True, "turn_bonus": 0.3}}
    done = tmp_path / "out" / "Survivor.S01E02" / "subs.en.json"
    done.parent.mkdir(parents=True)
    done.write_text("[]")

    def fresh(cfg: dict, **flags: bool):  # type: ignore[no-untyped-def]
        return _episode_run(tmp_path, cfg, **flags)

    ep = fresh({})  # no subtitles section: as before, the cached transcript stays
    assert ep.subtitle_key() == "none" and not ep.needed("transcribe", [done])
    assert calls == []
    ep = fresh(config)
    assert ep.subtitle_key() == "labels:abc:0.3"
    assert not ep.needed("transcribe", [done])  # made before this rule (no stamp): stays, later LLM stages would rerun
    ep.subtitle_stamp.parent.mkdir(parents=True, exist_ok=True)
    ep.subtitle_stamp.write_text(ep.subtitle_key() + "\n")
    assert not ep.needed("transcribe", [done])
    assert fresh(config, no_subtitles=True).needed("transcribe", [done])  # switched off: back to the plain assembly
    found["sha1"] = "def"  # another file
    assert fresh(config).needed("transcribe", [done])
    found["kind"] = "plain"  # a plain file gives no hints: same as none
    assert fresh({"subtitles": {"enabled": False}}).subtitle_key() == "none"
    assert fresh(config).subtitle_key() == "none"


def test_a_failing_search_does_not_stop_the_run(monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    import stt.subtitles as subs

    def boom(*args: object) -> None:
        raise RuntimeError("disk")

    monkeypatch.setattr(subs, "find_subtitles", boom)
    assert _episode_run(tmp_path, {"subtitles": {"enabled": True}}).subtitle_key() == "none"


def test_captions_naming_the_host_still_give_their_turn_marks(tmp_path: Path) -> None:
    from stt.subtitle_hints import build_hints

    body = ""
    words = []
    for k in range(30):
        start = 10.0 + k * 2.0
        text = f"line{k} says hello"
        words += [Word(start + j * 0.5, start + j * 0.5 + 0.4, t) for j, t in enumerate(text.split())]
        prefix = ">> PROBST: " if k % 2 == 0 else ">> "
        body += f"{k + 1}\n00:00:{int(start):02d},000 --> 00:00:{int(start) + 1:02d},900\n{prefix}{text}\n\n"
    path = tmp_path / "ep.srt"
    path.write_text(body, encoding="utf-8")
    hints, info = build_hints(path, words)
    assert info.kind == "turns"
    assert len(hints.turns) == 30


def test_captions_with_many_host_lines_are_labels_and_keep_their_marks(tmp_path: Path) -> None:
    from stt.subtitle_hints import build_hints

    body = ""
    words = []
    for k in range(50):
        start = 10.0 + k * 2.0
        text = f"line{k} says hello"
        words += [Word(start + j * 0.5, start + j * 0.5 + 0.4, t) for j, t in enumerate(text.split())]
        prefix = ">> PROBST: " if k % 2 == 0 else ">> "
        stamp = f"00:{int(start) // 60:02d}:{int(start) % 60:02d},000 --> 00:{int(start) // 60:02d}:{int(start) % 60:02d},900"
        body += f"{k + 1}\n{stamp}\n{prefix}{text}\n\n"
    path = tmp_path / "ep.srt"
    path.write_text(body, encoding="utf-8")
    hints, info = build_hints(path, words)
    assert info.kind == "labels"
    assert len(hints.persons) == 1
    assert len(hints.turns) == 50


def test_own_state_is_its_person_even_with_one_named_line() -> None:
    """``plan_states`` makes "P:SEAN" from Sean's named words: the state is his even when one line holds them all."""
    hints = WordHints(state_of={"SEAN": "P:SEAN", "ONCE": "Z"})
    info = SubtitleInfo("labels", 0.0, 2, 0, ["SEAN", "ONCE"])
    assert subtitle_persons(hints, info) == {"P:SEAN": "SEAN"}  # a cluster Z with one line still needs two
    assert evidence(hints, info) == {"P:SEAN": ["caption label: SEAN x1"]}


def test_subtitle_name_takes_the_russian_spelling_of_the_glossary(tmp_path: Path) -> None:
    from stt.runner import save_json
    from stt.speakers import russian_names

    save_json(tmp_path / "glossary.json", [
        {"en": "Sean Kenniff", "variants": ["Sean"], "ru": "Шон Кеннифф", "type": "person"},
        {"en": "Tagi", "variants": [], "ru": "Таги", "type": "tribe"}])
    names = russian_names(tmp_path)
    assert names == {"sean kenniff": "Шон Кеннифф", "sean": "Шон Кеннифф"}
    speakers = [{"id": "S1", "subtitle_person": "SEAN", "name": None, "label_ru": "Мастер костра"},
                {"id": "S2", "subtitle_person": "DIRK", "name": None, "label_ru": "Скептик Рича"},
                {"id": "S3", "subtitle_person": "RICH", "name": "Richard Hatch", "label_ru": "Ричард Хэтч"}]
    apply_subtitle_names(speakers, None, names)
    assert [s["label_ru"] for s in speakers] == ["Шон Кеннифф", None, "Ричард Хэтч"]  # no glossary spelling: the name shows
    assert russian_names(tmp_path / "missing") == {}


# ---------------------------------------------------------------- tribes and groups give no person (M5A)
KALO_CAST = {"cast": [{"name": "Coach Wade", "aliases": ["Coach"], "role": "Contestant; Kalo tribe"},
                      {"name": "Anna Lee", "aliases": ["Anna"], "role": "Contestant; Vatu tribe"},
                      {"name": "Ben Ray", "aliases": ["Ben"], "role": "Contestant; Vatu tribe"}]}


def _script(segments: list[tuple[str, list[str], str]], start: float = 10.0) -> tuple[list[Word], list[tuple[float, float, str]]]:
    """Words and subtitle lines of (label, spoken tokens, cue text) segments; a segment with label None has words but no
    line (someone else talking); "-" marks a line without a label. Words 0.4 s apart, lines 1 s apart."""
    words: list[Word] = []
    lines: list[tuple[float, float, str]] = []
    t = start
    for label, tokens, text in segments:
        first = len(words)
        for tok in tokens:
            words.append(Word(t, t + 0.3, tok))
            t += 0.4
        if label is not None:
            prefix = "" if label == "-" else f"{label}: "
            lines.append((words[first].start - 0.05, words[-1].end + 0.05, prefix + text))
        t += 1.0
    return words, lines


def _long(k: int, person: str) -> tuple[str, list[str], str]:
    tokens = [f"t{k}w{j}" for j in range(6)]
    return person, tokens, " ".join(tokens)


def test_tribe_chorus_gives_no_person_but_dialogue_keeps_its_words(tmp_path: Path) -> None:
    from stt.tribes import nonperson_names

    segments = [_long(k, "ANNA" if k % 2 else "BEN") for k in range(24)]
    segments.insert(10, ("KALO", ["ain't", "worried", "about", "it"], "♪ I ain't worried about it ♪"))
    segments.insert(14, ("KALO", ["don't", "you", "worry", "about", "it"], "♪ Don't you worry about it ♪"))
    segments.insert(20, ("BEN", ["hello", "kalo", "nice", "to", "meet", "you"], "Hello, Kalo, nice to meet you"))
    words, lines = _script(segments)
    path = _srt(tmp_path / "ep.srt", lines)
    legacy, _ = build_hints(path, words)
    assert "KALO" in legacy.persons  # the old way: a person "KALO"
    hints, info = build_hints(path, words, nonpersons=nonperson_names(KALO_CAST), cast=KALO_CAST)
    assert set(hints.persons) == {"ANNA", "BEN"} and info.blocked == ["KALO"]
    kalo = {i for i, w in enumerate(words) if w.text == "kalo"}
    assert kalo <= set(hints.persons["BEN"])  # "Hello, Kalo" is Ben's line, untouched
    sung = {i for i, w in enumerate(words) if w.text in ("ain't", "worried", "worry")}
    assert not sung & {i for idx in hints.persons.values() for i in idx}
    assert info.pinned_lines == 25 and info.line_persons.count("KALO") == 0  # 24 long lines + Ben's greeting
    assert report(hints, info, words, [None] * len(words))["blocked_labels"] == ["KALO"]
    assert "blocked_labels" not in report(legacy, build_hints(path, words)[1], words, [None] * len(words))


# ---------------------------------------------------------------- short named lines found again (M5B, opt-in)
def _short_scene(extra: list[tuple[str, list[str], str]] | None = None) -> tuple[list[Word], list[tuple[float, float, str]]]:
    """24 long named lines; in the middle someone (no line) says "hey", then Carl's short line "hey" one second later:
    the ordinary pinning (1.5 s margin) takes the first "hey"."""
    segments = [_long(k, "ANNA" if k % 2 else "BEN") for k in range(24)]
    segments[12:12] = extra if extra is not None else [(None, ["hey"], ""), ("CARL", ["hey"], "Hey!")]
    return _script(segments)


def _index_of(words: list[Word], text: str) -> list[int]:
    return [i for i, w in enumerate(words) if w.text == text]


def test_short_line_repair_takes_the_unique_exact_word_between_consistent_neighbours(tmp_path: Path) -> None:
    words, lines = _short_scene()
    path = _srt(tmp_path / "ep.srt", lines)
    first, second = _index_of(words, "hey")
    plain, plain_info = build_hints(path, words)
    assert plain.persons["CARL"] == [first] and plain_info.repaired is None  # the wrong "hey"
    off, _ = build_hints(path, words, short_repair=False)
    assert off.persons == plain.persons  # the default changes nothing
    hints, info = build_hints(path, words, short_repair=True)
    assert hints.persons["CARL"] == [first, second]  # the right word added; the old one stays as before
    assert info.repaired and info.repaired[0]["label"] == "CARL" and info.repaired[0]["words"] == [second, second]
    assert {k: v for k, v in hints.persons.items() if k != "CARL"} == {k: v for k, v in plain.persons.items() if k != "CARL"}
    assert report(hints, info, words, [None] * len(words))["short_repaired"] == info.repaired
    assert "short_repaired" not in report(plain, plain_info, words, [None] * len(words))


def test_short_line_repair_abstains_on_a_repeated_word(tmp_path: Path) -> None:
    words, lines = _short_scene([("CARL", ["yes", "yes"], "Yes!")])  # Carl says "yes, yes", the line has one
    path = _srt(tmp_path / "ep.srt", lines)
    hints, info = build_hints(path, words, short_repair=True)
    assert info.repaired == []  # "yes" twice inside the window: nobody can tell which


def _pinned(piece: Any, first: int, last: int, offset: float) -> Any:
    from stt.subtitles import PinnedPiece

    return PinnedPiece(piece, first, last, 0.0, 0.0, 1.0, [], offset)


def _unit_scene() -> tuple[list[Word], list[Any], list[Any]]:
    """Pieces long-short-long by hand (for shifts and owners the file pinning would not produce)."""
    from stt.subtitles import Piece

    words = [Word(10 + 0.4 * i, 10.3 + 0.4 * i, f"a{i}") for i in range(6)]
    words += [Word(14.0, 14.3, "hey"), Word(14.4, 14.7, "you")]
    words += [Word(16 + 0.4 * i, 16.3 + 0.4 * i, f"b{i}") for i in range(6)]
    left = Piece("ANNA", " ".join(f"a{i}" for i in range(6)), 9.95, 12.35, [f"a{i}" for i in range(6)], opens_turn=True)
    short = Piece("CARL", "hey you", 13.95, 14.75, ["hey", "you"], opens_turn=True)
    right = Piece("BEN", " ".join(f"b{i}" for i in range(6)), 15.95, 18.35, [f"b{i}" for i in range(6)], opens_turn=True)
    pinned = [_pinned(left, 0, 5, 0.0), _pinned(right, 8, 13, 0.0)]
    return words, [left, short, right], pinned


def test_short_line_repair_unit_rules() -> None:
    from stt.subtitle_hints import repair_short_lines

    words, pieces, pinned = _unit_scene()
    hints = WordHints(persons={"ANNA": list(range(6)), "BEN": list(range(8, 14))})
    assert len(repair_short_lines(pieces, pinned, words, hints)) == 1 and hints.persons["CARL"] == [6, 7]
    # the neighbours disagree on the shift: the subtitles jump here, nothing is done
    words, pieces, pinned = _unit_scene()
    pinned[1].offset = 0.5
    hints = WordHints(persons={"ANNA": list(range(6)), "BEN": list(range(8, 14))})
    assert repair_short_lines(pieces, pinned, words, hints) == [] and "CARL" not in hints.persons
    # another label already gives one of the words to someone else: never taken
    words, pieces, pinned = _unit_scene()
    hints = WordHints(persons={"ANNA": list(range(6)), "BEN": [7, *range(8, 14)]})
    assert repair_short_lines(pieces, pinned, words, hints) == [] and hints.persons["BEN"][0] == 7
    # another voice opens inside the words (a dash line pinned at "you"): never taken
    from stt.subtitles import Piece

    words, pieces, pinned = _unit_scene()
    pinned.append(_pinned(Piece("", "you", 14.3, 14.8, ["you"], opens_turn=True), 7, 7, 0.0))
    hints = WordHints(persons={"ANNA": list(range(6)), "BEN": list(range(8, 14))})
    assert repair_short_lines(pieces, pinned, words, hints) == []
    # on-screen caption words are no candidates
    words, pieces, pinned = _unit_scene()
    words[6] = Word(14.0, 14.3, "hey", source="ocr")
    hints = WordHints(persons={"ANNA": list(range(6)), "BEN": list(range(8, 14))})
    assert repair_short_lines(pieces, pinned, words, hints) == []
    # a neighbour too far away, or none: nothing
    words, pieces, pinned = _unit_scene()
    assert repair_short_lines(pieces, pinned[:1], words, WordHints()) == []
    # a long line is not "short"; a tribe label is not a person under the guard
    words, pieces, pinned = _unit_scene()
    pieces[1].person = "KALO"
    assert repair_short_lines(pieces, pinned, words, WordHints(), nonpersons=frozenset({"kalo"})) == []


def test_repaired_words_survive_smoothing(tmp_path: Path) -> None:
    words, lines = _short_scene()
    path = _srt(tmp_path / "ep.srt", lines)
    hints, _ = build_hints(path, words, short_repair=True)
    second = _index_of(words, "hey")[1]
    own = ["A"] * len(words)
    plan_states(words, own, hints, {"A"})
    assert second in hints.fixed
    smoothed = smooth_speakers([Word(w.start, w.end, w.text, speaker="A") for w in words], CueOptions())
    assert restore_fixed(smoothed, hints.fixed)[second].speaker == hints.fixed[second]


def test_short_hint_repair_setting_reaches_the_transcript_and_its_cache_key(monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    import stt.subtitles as subs

    found = {"origin": "sidecar", "kind": "labels", "sha1": "abc", "labels": 80}
    monkeypatch.setattr(subs, "find_subtitles", lambda media, out, cfg: found)
    off = _episode_run(tmp_path, {"subtitles": {"enabled": True, "turn_bonus": 0.3}})
    assert off.subtitle_key() == "labels:abc:0.3"  # unchanged without the option: no transcript is made again
    on = _episode_run(tmp_path, {"subtitles": {"enabled": True, "turn_bonus": 0.3, "short_hint_repair": True}})
    assert on.subtitle_key() == "labels:abc:0.3:short"
    off.subtitle_stamp.parent.mkdir(parents=True, exist_ok=True)
    off.subtitle_stamp.write_text(off.subtitle_key() + "\n")
    done = off.out / "subs.en.json"
    done.write_text("[]")
    assert not off.needed("transcribe", [done]) and on.needed("transcribe", [done])  # toggling it assembles again
    argv: list[str] = []
    import stt.transcribe as transcribe

    monkeypatch.setattr(transcribe, "main", lambda a: argv.extend(a))
    monkeypatch.setattr(type(on), "_try_other_cuts", lambda self, assemble: None)
    on.config.update({"modes": {"m": {"asr": "x"}}, "diarizer": "pyannote-community-1"})
    on.args.mode, on.args.start, on.args.duration = "m", 0.0, None
    on.transcribe()
    assert "--short-hint-repair" in argv and argv[argv.index("--nonpersons") + 1] == "cast"


def test_nonperson_guard_and_cast_tribes_invalidate_subtitle_key(monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    import json
    import stt.subtitles as subs

    found = {"origin": "sidecar", "kind": "labels", "sha1": "abc", "labels": 80}
    monkeypatch.setattr(subs, "find_subtitles", lambda media, out, cfg: found)
    base = _episode_run(tmp_path, {"subtitles": {"enabled": True, "turn_bonus": 0.3}})
    assert base.subtitle_key() == "labels:abc:0.3"  # default guard without cast tribes keeps legacy stamp

    guard_off = _episode_run(tmp_path, {"subtitles": {"enabled": True, "turn_bonus": 0.3},
                                        "nonpersons": {"enabled": False}})
    assert guard_off.subtitle_key() == "labels:abc:0.3:np=off"

    extra = _episode_run(tmp_path, {"subtitles": {"enabled": True, "turn_bonus": 0.3},
                                    "nonpersons": {"enabled": True, "tribes": True, "extra": ["Pit Crew"]}})
    assert ":np=" in extra.subtitle_key() and extra.subtitle_key() != guard_off.subtitle_key()

    # adding season cast tribes changes subtitle_key and marks transcribe needed (when not yet translated)
    base.subtitle_stamp.parent.mkdir(parents=True, exist_ok=True)
    base.subtitle_stamp.write_text(base.subtitle_key() + "\n")
    done = base.out / "subs.en.json"
    done.write_text("[]")
    assert not base.needed("transcribe", [done])
    base.cast.parent.mkdir(parents=True, exist_ok=True)
    base.cast.write_text(json.dumps({"cast": [{"name": "Alice Smith", "role": "Contestant; Kalo tribe"}]}),
                         encoding="utf-8")
    assert base.subtitle_key() != "labels:abc:0.3" and ":np=" in base.subtitle_key()
    assert base.needed("transcribe", [done])


def test_build_hints_exact_blocks_beat_interleaved_gap_words(tmp_path: Path) -> None:
    """Two interleaved lines in one cue ("THIEN AN: Whoa. Wow." wrapping "DEVIN: You're here.") keep their own words."""
    # Need >= 20 labelled pieces so subtitle_kind is "labels".
    filler = [Word(i * 1.0, i * 1.0 + 0.4, f"w{i}", speaker="A") for i in range(40)]
    words = filler + [
        Word(50.0, 50.3, "Whoa!"),
        Word(50.4, 50.6, "You're"),
        Word(50.6, 50.8, "here."),
        Word(50.9, 51.2, "Wow."),
    ]
    cues = [(i * 2.0, i * 2.0 + 0.9, f"SANDRA: w{i * 2} w{i * 2 + 1}") for i in range(20)]
    cues.append((50.0, 51.3, "THIEN AN: Whoa. Wow.\nDEVIN: You're here."))
    srt = _srt(tmp_path / "ep.srt", cues)
    hints, _ = build_hints(srt, words)
    assert hints.persons["THIEN AN"] == [40, 43]
    assert hints.persons["DEVIN"] == [41, 42]
    # Unmatched gap word covered by two different people stays unpinned for both.
    words2 = filler + [
        Word(50.0, 50.2, "Alpha"), Word(50.2, 50.4, "Beta"), Word(50.4, 50.6, "Noise"),
        Word(50.6, 50.8, "Gamma"), Word(50.8, 51.0, "Delta"),
    ]
    cues2 = [(i * 2.0, i * 2.0 + 0.9, f"SANDRA: w{i * 2} w{i * 2 + 1}") for i in range(20)]
    cues2.append((50.0, 51.1, "ALEX: Alpha Gamma\nBETH: Beta Delta"))
    hints2, _ = build_hints(_srt(tmp_path / "ep2.srt", cues2), words2)
    assert 42 not in hints2.persons["ALEX"] and 42 not in hints2.persons["BETH"]
    assert hints2.persons["ALEX"] == [40, 43] and hints2.persons["BETH"] == [41, 44]
