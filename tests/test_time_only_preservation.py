"""A line moved in time keeps its take: ``stage_synth0`` reuses the rows of the earlier ``durations0.json``."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from tests.fakes import FakeEngine
from voiceover.pipeline import read_json, stage_synth0

TEXTS = ["Хорошо, пойдём домой.", "Да, конечно, я согласен.", "Нет, это невозможно."]


def _units(shift_ms: int = 0, texts: list[str] | None = None, voices: list[Any] | None = None) -> dict[str, Any]:
    units = []
    for n, text in enumerate(texts or TEXTS):
        start = 4000 * n + (shift_ms if n == 1 else 0)
        units.append({"unit_id": f"unit-{n}", "cue_ids": [f"cue-{n}"], "position": n, "index": n + 1,
                      "start": start, "end": start + 1800, "text": text, "merged": False,
                      "scene_id": "scene-0", **({"voice": voices[n]} if voices else {})})
    return {"units": units}


def _first(tmp_path: Path, **kwargs: Any) -> tuple[dict[str, Any], Path, Path]:
    out, cache = tmp_path / "vo", tmp_path / "tts"
    artifact = stage_synth0(_units(**kwargs), FakeEngine(), out, 1, cache)
    assert all(row["source_text"] == text for row, text in zip(artifact["rows"], TEXTS))
    return artifact, out, cache


def test_pure_time_shift_reuses_every_take_without_prepare_or_synthesis(tmp_path: Path) -> None:
    first, out, cache = _first(tmp_path)
    engine = FakeEngine()
    moved = stage_synth0(_units(shift_ms=1500), engine, out, 1, cache)
    assert engine.prepared_items == 0 and engine.synthesized == []
    assert moved["timing"]["reused_units"] == 3 and moved["inputs"] != first["inputs"]
    row = moved["rows"][1]
    assert (row["start"], row["end"]) == (5500, 7300)
    timing = {"start", "end"}
    for old, new in zip(first["rows"], moved["rows"]):
        assert {k: v for k, v in old.items() if k not in timing} == {k: v for k, v in new.items() if k not in timing}
    assert read_json(out / "durations0.json")["rows"] == moved["rows"]
    again = FakeEngine()  # the new artifact matches: nothing to do
    assert stage_synth0(_units(shift_ms=1500), again, out, 1, cache) == moved and again.prepared_items == 0


def test_one_changed_text_is_the_only_one_synthesised(tmp_path: Path) -> None:
    _, out, cache = _first(tmp_path)
    engine = FakeEngine()
    texts = [TEXTS[0], "Да, я согласен.", TEXTS[2]]
    artifact = stage_synth0(_units(shift_ms=300, texts=texts), engine, out, 1, cache)
    assert engine.prepared_items == 1 and engine.synthesized == ["unit-1"]
    assert [row["source_text"] for row in artifact["rows"]] == texts
    assert artifact["timing"]["reused_units"] == 2


def test_another_voice_is_synthesised_again(tmp_path: Path) -> None:
    _, out, cache = _first(tmp_path, voices=["a", "b", "c"])
    engine = FakeEngine()
    stage_synth0(_units(voices=["a", "x", "c"], shift_ms=100), engine, out, 1, cache)
    assert engine.synthesized == ["unit-1"]


def test_missing_or_changed_wav_is_synthesised_again(tmp_path: Path) -> None:
    first, out, cache = _first(tmp_path)
    Path(first["rows"][0]["path"]).unlink()
    Path(first["rows"][2]["path"]).write_bytes(b"RIFF broken")
    engine = FakeEngine()
    stage_synth0(_units(shift_ms=200), engine, out, 1, cache)
    assert sorted(engine.synthesized) == ["unit-0", "unit-2"]


def test_failed_rows_and_another_engine_are_not_reused(tmp_path: Path) -> None:
    out, cache = tmp_path / "vo", tmp_path / "tts"
    stage_synth0(_units(), FakeEngine(fail_texts={TEXTS[1]}), out, 1, cache)
    engine = FakeEngine()
    stage_synth0(_units(shift_ms=100), engine, out, 1, cache)
    assert engine.synthesized == ["unit-1"]

    class OtherEngine(FakeEngine):
        def synth_identity_sha(self) -> str:
            return "other-synth"

    other = OtherEngine()
    stage_synth0(_units(shift_ms=200), other, out, 1, cache)
    assert len(other.synthesized) == 3


def test_rows_written_before_source_text_fall_back_to_display_text(tmp_path: Path) -> None:
    _, out, cache = _first(tmp_path)
    legacy = read_json(out / "durations0.json")
    for row in legacy["rows"]:
        del row["source_text"]
    (out / "durations0.json").write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")
    engine = FakeEngine()
    artifact = stage_synth0(_units(shift_ms=100), engine, out, 1, cache)
    assert engine.synthesized == [] and all("source_text" in row for row in artifact["rows"])


def test_reset_of_the_voiceover_folder_keeps_durations0_and_overrides(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import episode_vo

    out = tmp_path / "ep"
    vo = out / "voiceover.f5"
    vo.mkdir(parents=True)
    dub = out / "dub.ru.f5.json"
    dub.write_text("[]", encoding="utf-8")
    (vo / "cues.json").write_text(json.dumps({"source_sha256": "old"}), encoding="utf-8")
    for name, body in (("durations0.json", "{\"rows\": []}"), ("overrides.json", "{}"), ("units.json", "{}")):
        (vo / name).write_text(body, encoding="utf-8")
    monkeypatch.setattr(episode_vo, "_load_json", lambda path: json.loads(Path(path).read_text(encoding="utf-8")))

    class Episode(episode_vo.VoiceoverMixin):
        pass

    episode = Episode()
    episode.out, episode.vo_dir, episode.engine, episode.media = out, vo, "f5", tmp_path / "ep.mkv"
    episode._reset_voiceover_dir()
    assert sorted(p.name for p in vo.iterdir()) == ["durations0.json", "overrides.json"]
    (vo / "cues.json").write_text(json.dumps({"source_sha256": hashlib.sha256(dub.read_bytes()).hexdigest()}))
    kept = sorted(p.name for p in vo.iterdir())
    episode._reset_voiceover_dir()  # the same script: nothing removed
    assert sorted(p.name for p in vo.iterdir()) == kept
