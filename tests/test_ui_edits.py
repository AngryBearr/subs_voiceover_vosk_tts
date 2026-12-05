"""Where a line's voice came from, as the "Проверка и правка реплик" tab shows it (``voice_assignment``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from ui.tabs import edits

RATE = 16000


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _episode(tmp_path: Path) -> Path:
    folder = tmp_path / "out" / "ep"
    subs = [{"index": n, "start": start, "end": start + 2000, "duration": 2000, "text": [text], "text_en": ["Hi"],
             "speaker": speaker, "speaker_name": name, "gender": gender, "window_ms": 2500}
            for n, start, text, speaker, name, gender in ((1, 1000, "Привет всем.", "S01", "Джефф", "male"),
                                                          (2, 4000, "Ага.", "S02", "Джули", "female"),
                                                          (3, 7000, "Мы на острове.", "S02", "Джули", "female"))]
    _write(folder / "subs.ru.json", subs)
    _write(folder / "speakers.json", [{"id": "S01", "name": "Jeff", "gender": "male", "cues": 1},
                                      {"id": "S02", "name": "Julie", "gender": "female", "cues": 2}])
    _write(folder / "source.json", {"start": 0.0})
    sf.write(str(folder / "audio.wav"), np.zeros(RATE * 12, dtype=np.float32), RATE)
    return folder


def _script(folder: Path, assignments: dict[int, dict[str, Any] | None], *, engine: str = "f5",
            **changes: Any) -> None:
    """``dub.ru.<engine>.json`` voicing the lines of ``assignments`` (renumbered from 1, as ``stt.dub`` writes it)."""
    subs = {r["index"]: r for r in json.loads((folder / "subs.ru.json").read_text(encoding="utf-8"))}
    records = []
    for number, (line, assignment) in enumerate(assignments.items(), start=1):
        record = {**subs[line], "index": number, "source_index": line, "voice": "/clips/v.wav#1", **changes}
        if assignment is not None:
            record["voice_assignment"] = assignment
        records.append(record)
    _write(folder / f"dub.ru.{engine}.json", records)


@pytest.mark.parametrize(("kind", "label"), [
    ("bank", "банк"), ("own", "свой клон"), ("subcluster", "подкластер"), ("reassign", "герой (переназнач.)"),
    ("donor_twin", "донор"), ("manual", "ручной"), ("neutral", "нейтральный"), ("teratts", "TeraTTS"),
    ("generic", "общий"), ("standin", "замена"), ("host", "ведущий"), ("mystery", ""), ("", "")])
def test_voice_badge_labels(kind: str, label: str) -> None:
    assert edits.voice_badge({"kind": kind, "source_id": "x", "reason": "r"}) == label


def test_voice_badge_detail_and_missing() -> None:
    assert edits.voice_badge(None) == "" and edits.voice_badge({}) == "" and edits.voice_badge(None, detail=True) == ""
    assert edits.voice_badge({"kind": "reassign", "source_id": "Jeff Probst"}, detail=True) == "герой: Jeff Probst"
    assert edits.voice_badge({"kind": "reassign"}, detail=True) == "герой (переназнач.)"
    assert edits.voice_badge({"kind": "donor_twin", "scope": "line"}, detail=True) == "донор (реплика)"
    assert edits.voice_badge({"kind": "donor_twin", "scope": "line"}) == "донор"
    assert edits.voice_badge({"kind": "donor_twin", "source_id": "ref:d"}, detail=True) == "донор"
    assert edits.voice_badge({"kind": "bank", "source_id": "Jeff"}, detail=True) == "банк"


def test_line_voice_assignments_by_time_with_a_fallback_by_number(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    assert edits.line_voice_assignments(folder) == {}  # not voiced yet
    assert edits.line_voice_assignment(folder, 1, 1000, 3000) is None
    bank = {"kind": "bank", "source_id": "Jeff Probst", "reason": "speaker_voice"}
    sub = {"kind": "subcluster", "source_id": "S02@7000", "reason": "speaker_voice_own"}
    _script(folder, {1: bank, 3: sub})
    assert edits.line_voice_assignments(folder) == {(1000, 3000): bank, (7000, 9000): sub}
    assert edits.line_voice_assignments(folder, "vosk") == {}
    assert edits.line_voice_assignment(folder, 3, 7000, 9000) == sub
    assert edits.line_voice_assignment(folder, 3, 7250, 9000) == sub  # moved since: found by its number (not 2)
    assert edits.line_voice_assignment(folder, 2, 4000, 6000) is None  # the script does not voice this line
    _script(folder, {1: None})  # an old script without voice_assignment
    assert edits.line_voice_assignments(folder) == {} and edits.line_voice_assignment(folder, 1, 1000, 3000) is None
    (folder / "dub.ru.f5.json").write_text("{broken", encoding="utf-8")
    assert edits.line_voice_assignments(folder) == {}


def test_line_audio_shows_where_the_voice_came_from(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    root = str(folder.parent)
    plain = edits.line_audio(root, "ep", 1, ["f5"])[2]
    assert "Привет всем." in plain and "Голос" not in plain  # no script yet: nothing is added
    _script(folder, {
        1: {"kind": "bank", "source_id": "Jeff Probst", "reason": "speaker_voice"},
        2: {"kind": "donor_twin", "source_id": "ref:donor_f", "reason": "no_speaker_voice", "scope": "line"},
        3: {"kind": "subcluster", "source_id": "S02@7000", "reason": "speaker_voice_own"}})
    assert edits.line_audio(root, "ep", 1, ["f5"])[2] == plain + "\n\nГолос (ESpeech): **банк** (Jeff Probst)"
    assert edits.line_audio(root, "ep", 2, [])[2].endswith("Голос (ESpeech): **донор (реплика)**")
    assert edits.line_audio(root, "ep", 3, ["f5"])[2].endswith("Голос (ESpeech): **подкластер** (S02@7000)")
    _script(folder, {1: {"kind": "reassign", "source_id": "Jeff Probst", "reason": "gender_by_voice"},
                     2: {"kind": "mystery", "source_id": "teratts:ru_f1", "reason": "x"}})
    assert edits.line_audio(root, "ep", 1, ["f5"])[2].endswith("Голос (ESpeech): **герой: Jeff Probst**")
    assert "Голос" not in edits.line_audio(root, "ep", 2, ["f5"])[2]  # a kind without a label is left out
    assert edits.line_audio(root, "ep", 9, ["f5"]) == (None, None, "Нет такой реплики.")


def test_line_form_hint_and_rows_with_and_without_a_script(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    root = str(folder.parent)
    rows = edits.edit_rows(root, "ep")
    assert [len(r) for r in rows] == [8, 8, 8] and rows[0][:5] == [1, "00:00:01", "Джефф", "муж", "Привет всем."]
    assert edits.line_form(root, "ep", 1)[5] == ""
    _script(folder, {1: {"kind": "own", "source_id": "S01", "reason": "speaker_voice_own"},
                     3: {"kind": "neutral", "source_id": "/clips/n.wav#1", "reason": "fill_neutral"}})
    assert edits.edit_rows(root, "ep") == rows  # the table keeps its columns
    assert edits.line_form(root, "ep", 1)[5] == "Голос (ESpeech): **свой клон** (S01)."
    assert edits.line_form(root, "ep", 2)[5] == ""  # not voiced
    assert edits.line_form(root, "ep", 3)[5] == "Голос (ESpeech): **нейтральный**."
    _write(folder / "review.json", [{"line": 1, "note": "тихо"}])
    _write(folder / "corrections.json", {"1": {"start": 1250, "end": 3500}})  # retimed since the script was made
    hint = edits.line_form(root, "ep", 1)[5]
    assert hint.startswith("Подозрение: тихо.") and "Уже исправлено" in hint and hint.endswith("**свой клон** (S01).")


def test_line_audio_names_the_voice_of_the_engine_that_is_played(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    root = str(folder.parent)
    _script(folder, {1: {"kind": "bank", "source_id": "Jeff Probst", "reason": "speaker_voice"}})
    _script(folder, {1: {"kind": "host", "source_id": "ru_m5", "reason": "host_voice"}}, engine="teratts")
    _script(folder, {1: {"kind": "standin", "source_id": "teratts:ru_m5", "reason": "speaker_voice_teratts"}},
            engine="vosk")
    # nothing voiced on disk: the first engine asked for that has a script
    assert edits.line_audio(root, "ep", 1, [])[2].endswith("Голос (ESpeech): **банк** (Jeff Probst)")
    assert edits.line_audio(root, "ep", 1, ["vosk", "f5"])[2].endswith("Голос (Vosk): **замена**")
    assert edits.script_engine(folder) == "f5" and edits.script_engine(folder, ["vosk", "f5"]) == "vosk"
    # only the TeraTTS track is on disk: it is what plays, so its voice is named (not the ESpeech one)
    track = folder / "voiceover.teratts" / "export" / "track.wav"
    track.parent.mkdir(parents=True)
    sf.write(str(track), np.full(RATE * 12, 0.2, dtype=np.float32), RATE)
    _, dub, info = edits.line_audio(root, "ep", 1, [])
    assert dub is not None and info.endswith("Голос (TeraTTS): **ведущий**")
    assert edits.line_audio(root, "ep", 1, ["teratts", "f5"])[2].endswith("Голос (TeraTTS): **ведущий**")
    assert edits.line_audio(root, "ep", 1, ["f5"])[2].endswith("Голос (ESpeech): **банк** (Jeff Probst)")
    track = folder / "voiceover.vosk" / "export" / "track.wav"
    track.parent.mkdir(parents=True)
    sf.write(str(track), np.full(RATE * 12, 0.3, dtype=np.float32), RATE)
    assert edits.line_audio(root, "ep", 1, ["vosk", "teratts"])[2].endswith("Голос (Vosk): **замена**")
    (folder / "dub.ru.f5.json").unlink()
    assert edits.script_engine(folder) == "teratts" and edits.script_engine(tmp_path) == "f5"


def test_line_form_marks_the_voice_as_the_last_voice_over_after_a_speaker_or_gender_fix(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    root = str(folder.parent)
    _script(folder, {1: {"kind": "own", "source_id": "S01", "reason": "speaker_voice_own"}})
    assert edits.line_form(root, "ep", 1)[5] == "Голос (ESpeech): **свой клон** (S01)."
    for fix in ({"gender": "female"}, {"speaker": "S02"}, {"speaker": "S02", "text": ["Привет."]}):
        _write(folder / "corrections.json", {"1": fix})
        hint = edits.line_form(root, "ep", 1)[5]
        assert "Уже исправлено" in hint and hint.endswith("**свой клон** (S01) (в последней озвучке).")
    _write(folder / "corrections.json", {"1": {"text": ["Привет."]}})  # the voice does not depend on the text
    assert edits.line_form(root, "ep", 1)[5].endswith("**свой клон** (S01).")
    # the script of the episode's engine is read, not always the ESpeech one
    (folder / "corrections.json").unlink()
    (folder / "dub.ru.f5.json").unlink()
    _script(folder, {1: {"kind": "host", "source_id": "ru_m5", "reason": "host_voice"}}, engine="vosk")
    assert edits.line_form(root, "ep", 1)[5] == "Голос (Vosk): **ведущий**."


def test_line_times_are_keyed_by_rounded_milliseconds(tmp_path: Path) -> None:
    folder = _episode(tmp_path)
    own = {"kind": "own", "source_id": "S01", "reason": "speaker_voice_own"}
    _script(folder, {1: own}, start=1000.6, end=2999.5)
    assert edits.line_voice_assignments(folder) == {(1001, 3000): own}  # as stt.dub.cue_key, not cut to 1000
    assert edits.line_voice_assignment(folder, 9, 1000.6, 2999.5) == own  # by its time: no line 9 in the script
    assert edits.line_voice_assignment(folder, 9, 1001, 3000) == own
    assert edits.line_voice_assignment(folder, 9, 1000, 2999) is None
    assert edits.voice_note(folder, 9, 1000.6, 2999.5) == "Голос (ESpeech): **свой клон** (S01)"
