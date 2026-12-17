"""Phase 2 selection and real blind-listen/decode integration, without model calls."""

from __future__ import annotations

import copy
import json
import stat
from collections import Counter
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
import soundfile as sf

from research import emotion_phase2_build as phase2
from research.emotion_taxonomy import CORE_EMOTIONS, CORE_LABELS_RU, DELIVERY_LABELS_RU
from ui.blind_decode import CLAIM_VERDICTS, decode_pack
from ui.blind_listen import KEY_NAME, MANIFEST_NAME, discover


def prediction(core: str, intensity: int | None = 2, delivery: list[str] | None = None) -> dict[str, Any]:
    return {
        "core": core, "alt": None, "intensity": None if core == "neutral" else intensity,
        "delivery": delivery or [], "confidence": .9, "guard": [],
        "final": {}, "raw": {"core": core},
    }


def cue(
    root: Path, number: int, cores: tuple[str, str, str], *, show: str = "Show A",
    intensity: int = 2, delivery: list[str] | None = None,
) -> dict[str, Any]:
    media = str((root / f"{show.replace(' ', '_')}.mp4").resolve())
    return {
        "episode_dir": str(root / show), "episode": media, "show": show, "show_type": "live_action",
        "source": {"media": media, "start": 20.0, "audio_stream": 0},
        "duration_s": 10., "cue": number, "speaker": "S01", "start_s": 2., "end_s": 3.,
        "text": "This is a spoken line.", "ru_text": "Это произнесённая реплика.",
        "baseline": {"z_rms": .2, "z_f0": -.3}, "base_guards": [],
        "shortlisted": any(core != "neutral" for core in cores), "shortlist_reasons": [],
        "variants": {model: prediction(core, intensity, delivery)
                     for model, core in zip((phase2.BASE, phase2.FAST, phase2.LOGIT), cores)},
        "primary_variant": phase2.FAST, "prediction": prediction(cores[1]),
        "fusion_reason": "stage2", "fusion_reasons": {phase2.FAST: "stage2", phase2.LOGIT: "stage2_av"},
    }


def corpus(root: Path) -> list[dict[str, Any]]:
    rows = []
    number = 0
    emotions = CORE_EMOTIONS[1:]
    for show in ("Show A", "Show B", "Show C", "Show D", "Show E"):
        for i, core in enumerate(emotions):
            for cores in (
                (core, core, "neutral"), (core, "neutral", core), ("neutral", core, core),
                ("neutral", core, "neutral"), ("neutral", "neutral", core),
                (core, "neutral", "neutral"),
                ("neutral", core, emotions[(i + 1) % len(emotions)]),
            ):
                number += 1
                rows.append(cue(root, number, cores, show=show, intensity=i % 3 + 1,
                                delivery=["tense"] if number % 4 == 0 else []))
        for j in range(4):
            number += 1
            row = cue(root, number, ("neutral",) * 3, show=show)
            row["baseline"] = {"z_rms": j * .2, "z_f0": -j * .2}
            rows.append(row)
    return rows


def dump_input(path: Path, rows: list[dict[str, Any]], mode: str = "fastgen") -> Path:
    path.write_text(json.dumps({"schema": "emotion_detect/1", "stage2_mode": mode, "cues": rows},
                               ensure_ascii=False), encoding="utf-8")
    return path


def prepared(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**row, "source_dir": row["episode_dir"]} for row in rows]


@pytest.mark.parametrize("intensity,word", [(1, "сдержанно"), (2, "заметно"), (3, "сильно"), (None, None)])
def test_format_claim(intensity: int | None, word: str | None) -> None:
    expected = f"Утверждение: {CORE_LABELS_RU['anger']}"
    if word:
        expected += f" — {word}"
    assert phase2.format_claim_ru("anger", intensity, []) == f"Утверждение: {CORE_LABELS_RU['anger']}"
    assert phase2.format_claim_ru("anger", intensity, ["whisper", "tense"]) == phase2.format_claim_ru("anger")
    assert phase2.format_claim_ru("anger", intensity, [], include_details=True) == expected
    tagged = phase2.format_claim_ru("anger", intensity, ["whisper", "tense", "laugh"], include_details=True)
    assert tagged == expected + f" (подача: {DELIVERY_LABELS_RU['whisper']}, {DELIVERY_LABELS_RU['tense']})"
    assert phase2.FORBIDDEN.search(tagged) is None
    assert phase2.format_claim_ru("anger", intensity, ["whisper"] * 2, include_details=True).count("Шёпот") == 1


@pytest.mark.parametrize("core,intensity,tags", [
    ("unknown", 1, []), ("neutral", None, []), ("anger", 0, []),
    ("joy", True, []), ("fear", 2, ["invented"]), ("sad", 2, "shout"),
])
def test_format_rejects_invalid(core: str, intensity: Any, tags: Any) -> None:
    with pytest.raises(ValueError):
        phase2.format_claim_ru(core, intensity, tags)


def test_merge_modes_and_phase1_hard_exclusion(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [cue(tmp_path, i, ("joy", "joy", "joy")) for i in range(1, 4)]
    first = copy.deepcopy(rows)
    second = copy.deepcopy(rows)
    for row in first:
        del row["variants"][phase2.LOGIT]
    for row in second:
        del row["variants"][phase2.FAST]
    a = dump_input(tmp_path / "fast.json", first)
    b = dump_input(tmp_path / "logit.json", second, "logit")
    excluded = tmp_path / "clips.json"
    excluded.write_text(json.dumps({"clips": [
        {"episode": str(tmp_path / "." / "Show_A.mp4"), "cue": "1", "source": {"start": 999}},
    ]}), encoding="utf-8")
    result = phase2.load_cues([a, b], [excluded])
    assert [row["cue"] for row in result] == [2, 3]
    assert all(sorted(row["variants"]) == sorted(phase2.PREFERENCE) for row in result)
    assert phase2.main([
        "--input", str(a), "--input", str(b), "--exclude-clips", str(excluded),
        "--dry-run", "--n-claims", "3", "--n-traps", "0",
        "--min-spacing-s", "0",
    ]) == 1
    assert "available 2" in json.loads(capsys.readouterr().out)["error"]
    out = tmp_path / "not-created"
    assert phase2.main([
        "--input", str(a), "--input", str(b), "--exclude-clips", str(excluded),
        "--out", str(out), "--dry-run", "--n-claims", "3", "--n-traps", "0", "--allow-fewer",
        "--min-spacing-s", "0",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["claims"] == 2
    assert not out.exists()
    second[1]["variants"][phase2.BASE]["core"] = "fear"
    dump_input(b, second)
    with pytest.raises(ValueError, match="Conflicting emotion2vec_base"):
        phase2.load_cues([a, b], [excluded])


def test_grouping_precedence_filter_and_guards(tmp_path: Path) -> None:
    rows = [
        cue(tmp_path, 1, ("joy", "joy", "fear"), intensity=1),
        cue(tmp_path, 2, ("neutral", "joy", "neutral")),
        cue(tmp_path, 3, ("sad", "neutral", "neutral")),
        cue(tmp_path, 4, ("neutral", "joy", "fear")),
    ]
    rows[0]["variants"][phase2.FAST]["intensity"] = 3
    rows[0]["variants"][phase2.FAST]["delivery"] = ["laugh"]
    candidates = phase2.claim_candidates(rows)
    agree = next(row for row in candidates if row["cue"] == 1 and row["claimed_core"] == "joy")
    assert agree["models"] == sorted((phase2.BASE, phase2.FAST))
    assert agree["claimed_intensity"] == 3 and agree["claimed_delivery"] == ["laugh"]
    assert agree["bucket"] == "agreement"
    assert {row["bucket"] for row in candidates} == set(phase2.CATEGORIES) - {"fallback_only"}
    unique = [row for row in candidates if row["cue"] == 4]
    assert len(unique) == 2 and all(row["bucket"] == "unique_mode" for row in unique)
    filtered = phase2.claim_candidates(rows, [phase2.BASE])
    assert all(row["models"] == [phase2.BASE] for row in filtered)
    assert all(row["bucket"] == "disagreement_only_s1" for row in filtered)
    with pytest.raises(ValueError, match="available"):
        phase2.claim_candidates(rows, ["other"])
    rows[0]["variants"][phase2.FAST]["guard"] = ["low_confidence"]
    guarded = phase2.claim_candidates(rows[:1])
    assert not any(phase2.FAST in row["models"] for row in guarded)
    for invalid in (
        {"base_guards": ["overlap"]}, {"speaker": ""}, {"ocr": True},
        {"start_s": -1}, {"end_s": 20}, {"end_s": 2.}, {"start_s": float("nan")},
        {"is_speech": False}, {"speech": False}, {"non_speech": True},
        {"base_guards": None}, {"acoustics": {"speech_s": 0}},
    ):
        row = {**rows[1], **invalid}
        assert phase2.claim_candidates([row]) == []
        assert phase2.trap_candidates([{**row, "variants": {phase2.BASE: prediction("neutral")}}]) == []


@pytest.mark.parametrize("excluded", [False, True], ids=["empty-input", "all-phase1-excluded"])
@pytest.mark.parametrize("variants", [None, [phase2.BASE], list(phase2.PREFERENCE)])
def test_empty_pool_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], excluded: bool, variants: list[str] | None,
) -> None:
    rows = [cue(tmp_path, 1, ("joy", "joy", "joy"))] if excluded else []
    source = dump_input(tmp_path / "input.json", rows)
    out = tmp_path / "empty-pack"
    args = ["--input", str(source), "--out", str(out)]
    if excluded:
        clips = tmp_path / "clips.json"
        clips.write_text(json.dumps({"clips": rows}, ensure_ascii=False), encoding="utf-8")
        args += ["--exclude-clips", str(clips)]
    if variants is not None:
        args += ["--variants", *variants]
    assert phase2.claim_candidates([], variants) == []
    assert phase2.main([*args, "--dry-run"]) == 1
    assert "Claim shortage: requested 40, available 0" in json.loads(capsys.readouterr().out)["error"]
    assert phase2.main([*args, "--allow-fewer", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "dry_run": True, "claims": 0, "traps": 0, "total": 0,
        "by_model": {}, "by_category": {}, "by_show": {}, "by_core": {},
    }
    assert phase2.main([*args, "--allow-fewer"]) == 1
    assert "Cannot build an empty pack" in json.loads(capsys.readouterr().out)["error"]
    assert not out.exists() and not list(tmp_path.glob(".*.partial-*"))
    assert phase2.main([*args, "--variants", "not-a-model", "--allow-fewer", "--dry-run"]) == 1
    assert "Unknown/empty --variants" in json.loads(capsys.readouterr().out)["error"]
    with pytest.raises(ValueError, match="Unknown/empty --variants"):
        phase2.claim_candidates([], [])


def test_balanced_deterministic_selection_and_calm_traps(tmp_path: Path) -> None:
    rows = corpus(tmp_path)
    candidates = phase2.claim_candidates(rows)
    claims = phase2.select_claims(candidates, 40, phase2.DEFAULT_SEED, min_spacing_s=0)
    assert claims == phase2.select_claims(list(reversed(candidates)), 40, phase2.DEFAULT_SEED, min_spacing_s=0)
    assert claims != phase2.select_claims(candidates, 40, 34, min_spacing_s=0)
    categories = Counter(row["bucket"] for row in claims)
    assert categories["agreement"] in (14, 15, 16)
    assert set(categories) == set(phase2.CATEGORIES) - {"fallback_only"}
    models = Counter(model for row in claims for model in row["models"])
    assert all(15 <= models[model] <= 25 for model in phase2.PREFERENCE), models
    assert max(Counter(row["show"] for row in claims).values()) <= 20
    assert min(Counter(row["show"] for row in claims).values()) >= 5
    assert max(Counter(row["claimed_core"] for row in claims).values()) <= 14
    assert len({row["claimed_intensity"] for row in claims}) == 3
    assert any(row["claimed_delivery"] for row in claims)
    assert any(not row["claimed_delivery"] for row in claims)
    traps = phase2.select_traps(rows, claims, 5, phase2.DEFAULT_SEED, min_spacing_s=0)
    assert traps == phase2.select_traps(list(reversed(rows)), claims, 5, phase2.DEFAULT_SEED, min_spacing_s=0)
    assert len(traps) == 5 and len({row["show"] for row in traps}) == 5
    assert all(abs(row["baseline"]["z_rms"]) < 1 and abs(row["baseline"]["z_f0"]) < 1 for row in traps)
    assert all(row["models"] == [] and row["is_trap"] is True for row in traps)
    assert all(len(row["claimed_delivery"]) <= 1 for row in traps)
    assert {row["claimed_core"] for row in traps} <= {row["claimed_core"] for row in claims}
    assert {(row["claimed_core"], row["claimed_intensity"]) for row in traps} <= {
        (row["claimed_core"], row["claimed_intensity"]) for row in claims
    }
    assert sum(bool(row["claimed_delivery"]) for row in traps) == round(
        5 * sum(bool(row["claimed_delivery"]) for row in claims) / 40
    )
    assert len({phase2.cue_identity(row) for row in claims + traps}) == 45
    assert all(phase2.FORBIDDEN.search(phase2.format_claim_ru(
        row["claimed_core"], row["claimed_intensity"], row["claimed_delivery"],
    )) is None for row in claims + traps)


def test_minority_show_and_shortages(tmp_path: Path) -> None:
    rows = corpus(tmp_path)
    majority = [row for row in rows if row["show"] == "Show A"]
    minorities = [row for row in rows if row["show"] != "Show A"][:3]
    candidates = phase2.claim_candidates(majority + minorities)
    claims = phase2.select_claims(candidates, 40, 2, min_spacing_s=0)
    assert len([row for row in claims if row["show"] != "Show A"]) == 3
    with pytest.raises(ValueError, match="Claim shortage"):
        phase2.select_claims(candidates[:1], 40, 1)
    assert len(phase2.select_claims(candidates[:1], 40, 1, allow_fewer=True)) == 1
    with pytest.raises(ValueError, match="Calm trap shortage"):
        phase2.select_traps([], claims, 5, 1)
    assert phase2.select_traps([], claims, 5, 1, allow_fewer=True) == []
    neutral = cue(tmp_path, 1, ("neutral",) * 3)
    with pytest.raises(ValueError, match="without real claims"):
        phase2.select_traps([neutral], [], 1, 1)
    assert phase2.select_traps([neutral], [], 1, 1, allow_fewer=True) == []
    for function in (phase2.select_claims,):
        with pytest.raises(ValueError, match="nonnegative"):
            function([], -1, 1)
    with pytest.raises(ValueError, match="nonnegative"):
        phase2.select_traps([], [], -1, 1)


def test_traps_all_modes_strict_calm_and_missing_feature_fallback(tmp_path: Path) -> None:
    neutral = cue(tmp_path, 1, ("neutral",) * 3)
    missing = cue(tmp_path, 2, ("neutral",) * 3)
    missing["baseline"] = {"z_rms": .1, "z_f0": None}
    empty = cue(tmp_path, 3, ("neutral",) * 3)
    empty["baseline"] = {}
    not_calm = cue(tmp_path, 4, ("neutral",) * 3)
    not_calm["baseline"]["z_f0"] = 1.0
    emotional = cue(tmp_path, 5, ("neutral", "neutral", "fear"))
    guarded = cue(tmp_path, 6, ("neutral",) * 3)
    guarded["variants"][phase2.LOGIT]["guard"] = ["low_confidence"]
    missing_mode = cue(tmp_path, 7, ("neutral",) * 3)
    del missing_mode["variants"][phase2.LOGIT]
    rows = [neutral, missing, empty, not_calm, emotional, guarded, missing_mode]
    assert [row["cue"] for row in phase2.trap_candidates(rows)] == [1, 2, 3]
    claims = phase2.claim_candidates([cue(tmp_path, 10, ("joy", "joy", "neutral"))])
    traps = phase2.select_traps(rows, claims, 3, 1, min_spacing_s=0)
    assert [row["cue"] for row in traps] == [1, 2, 3]
    assert not phase2.claim_candidates([emotional], [phase2.BASE])
    assert emotional not in phase2.trap_candidates(rows)


def make_video(path: Path) -> None:
    """Tiny synthetic video with real presentation bounds; no source render needed."""
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=1)
        stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
        for _ in range(40):
            frame = av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.fixture
def built_pack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list[dict[str, Any]], list[Any]]:
    rows = prepared(corpus(tmp_path))
    claims = phase2.select_claims(phase2.claim_candidates(rows), 40, phase2.DEFAULT_SEED, min_spacing_s=0)
    selected = claims + phase2.select_traps(rows, claims, 5, phase2.DEFAULT_SEED, min_spacing_s=0)
    for path in {row["episode"] for row in selected}:
        make_video(Path(path))
    events: list[Any] = []

    def alignment(row: dict[str, Any]) -> dict[str, Any]:
        events.append(("alignment", row["source_dir"], row["source"], row["cue"]))
        return {"matches": [{"pcm_correlation": .999}], "fixture": True}

    def render(row: dict[str, Any], directory: Path) -> dict[str, Any]:
        events.append(("render", row["cue"]))
        directory.mkdir(parents=True)
        (directory / "clip.mp4").write_bytes(b"synthetic placeholder; discover checks existence")
        lo, hi = row["clip_windows"]["context_samples"]
        sf.write(directory / "clip_context.wav", np.zeros(hi - lo), phase2.RATE, subtype="PCM_16")
        return row["clip_windows"]

    monkeypatch.setattr(phase2, "verify_source_audio", alignment)
    monkeypatch.setattr(phase2, "render_clip", render)
    out = tmp_path / "pack"
    phase2.write_pack(selected, out)
    return out, selected, events


def test_actual_discover_manifest_decode_and_launcher(
    built_pack: tuple[Path, list[dict[str, Any]], list[Any]],
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    out, selected, events = built_pack
    assert len([event for event in events if event[0] == "alignment"]) == 5
    assert [event[0] for event in events[:5]] == ["alignment"] * 5
    assert len([event for event in events if event[0] == "render"]) == 45
    assert all(event[1] in {row["episode_dir"] for row in selected}
               for event in events if event[0] == "alignment")
    public = json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))
    key = json.loads((out / KEY_NAME).read_text(encoding="utf-8"))
    assert public["label_config"] == phase2.VERIFY_LABEL_CONFIG
    assert key["decode_mode"] == "verify" and key["seed"] == phase2.DEFAULT_SEED
    assert [choice["id"] for choice in public["label_config"]["choices"]] == list(CLAIM_VERDICTS)
    assert "models" not in json.dumps(public) and "is_trap" not in json.dumps(public)
    assert phase2.FORBIDDEN.search(json.dumps(public)) is None
    assert all("all_variant_predictions" in entry["meta"] for entry in key["items"].values())
    assert all(Path(entry["video_source"]).is_file() for entry in key["items"].values())
    assert all(".partial-" not in entry["video_source"] for entry in key["items"].values())
    assert all(set(group["hidden_text"]) == {"orig", "ru"} for group in public["groups"])
    assert all(group["target_window"]["start_s"] == 1.7 for group in public["groups"])
    launcher = out / "listen.sh"
    assert stat.S_IMODE(launcher.stat().st_mode) == 0o755
    assert "subs_env/bin/python" in launcher.read_text()
    assert str(out) in launcher.read_text() and "--port 7881" in launcher.read_text()
    assert phase2.main(["--verify-no-leaks", str(out)]) == 0
    assert json.loads(capsys.readouterr().out) == {"no_leaks": True}
    pack = discover(out).packs[0]
    assert pack.mode == "label" and len(pack.groups) == 45
    assert not pack.label_config["intensity_choices"] and not pack.label_config["delivery_tags"]
    ratings = {"groups": {
        group.id: {"core": "false_alarm" if key["items"][group.id]["is_trap"] else "confirmed",
                   "listened": True, "plays": 1}
        for group in pack.groups
    }}
    results = decode_pack(pack, ratings, out)
    assert results["decode_mode"] == "verify" and results["progress"]["done"] == 45
    assert results["summary"]["overall"]["rated"] == 40
    assert results["summary"]["trap_check"]["status"] == "pass"
    expected = Counter(model for row in selected for model in row["models"])
    assert {row["name"]: row["rated"] for row in results["summary"]["by_model"]} == expected
    assert all(row["confirmed"] == row["rated"] for row in results["summary"]["by_model"])
    for entry in ratings["groups"].values():
        entry["core"] = "confirmed"
    results = decode_pack(pack, ratings, out)
    assert results["summary"]["trap_check"]["status"] == "warning"
    assert results["summary"]["trap_check"]["confirmed"] == 5
    assert not (out / "gold.json").exists()
    assert (out / "results_decoded.json").exists()
    assert not list(tmp_path.glob(".*.partial-*"))


@pytest.mark.parametrize("token", [
    "emotion2vec", "Qwen", "fastgen", "logit", "hybrid", "SenseVoice", "Gemma", "Voxtral",
    "stage1", "stage2",
])
def test_leak_verifier_hidden_text(
    built_pack: tuple[Path, list[dict[str, Any]], list[Any]], token: str,
) -> None:
    out, _, _ = built_pack
    public = json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))
    key = json.loads((out / KEY_NAME).read_text(encoding="utf-8"))
    public["groups"][0]["hidden_text"]["orig"] = f"I heard {token} yesterday."
    with pytest.raises(ValueError, match="leak"):
        phase2.verify_phase2_no_leaks(public, key=key)


@pytest.mark.parametrize("filename", ["x.y", 'scene "A"\\take.mp4'])
def test_leak_verifier_decoded_episode_filename(
    built_pack: tuple[Path, list[dict[str, Any]], list[Any]], filename: str,
) -> None:
    out, _, _ = built_pack
    episode = out.parent / filename
    episode.touch()
    public = json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))
    key = json.loads((out / KEY_NAME).read_text(encoding="utf-8"))
    key["items"][public["groups"][0]["id"]]["meta"]["episode"] = str(episode)
    phase2.verify_phase2_no_leaks(public, key=key)
    public["groups"][0]["text"] = f"I heard {episode.name} yesterday."
    # Round-trip an on-disk JSON string containing the actual quoted/backslash filename.
    manifest = out / MANIFEST_NAME
    manifest.write_text(json.dumps(public, ensure_ascii=False), encoding="utf-8")
    public = json.loads(manifest.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="source episode filename leak"):
        phase2.verify_phase2_no_leaks(public, key=key)


@pytest.mark.parametrize("field,value", [
    ("models", ["secret"]), ("is_trap", False), ("episode", "source.mp4"),
    ("title", "Speaker S01"), ("claim", "Утверждение: joy from a detector"),
    ("video", "../outside.mp4"), ("hidden_text", {"orig": "SPEAKER: Hello"}),
])
def test_leak_verifier_allowlist(
    built_pack: tuple[Path, list[dict[str, Any]], list[Any]], field: str, value: Any,
) -> None:
    out, _, _ = built_pack
    public = json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))
    key = json.loads((out / KEY_NAME).read_text(encoding="utf-8"))
    public["groups"][0][field] = value
    with pytest.raises(ValueError):
        phase2.verify_phase2_no_leaks(public, key=key)


def test_overwrite_preserves_old_pack_and_audio_failure_before_render(
    built_pack: tuple[Path, list[dict[str, Any]], list[Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, selected, events = built_pack
    original = (out / MANIFEST_NAME).read_bytes()
    with pytest.raises(FileExistsError):
        phase2.write_pack(selected, out)
    before = len(events)

    def fail_alignment(row: dict[str, Any]) -> dict[str, Any]:
        raise ValueError("alignment failed")

    with monkeypatch.context() as patch:
        patch.setattr(phase2, "verify_source_audio", fail_alignment)
        with pytest.raises(ValueError, match="alignment failed"):
            phase2.write_pack(selected, out, overwrite=True)
    assert len(events) == before
    assert (out / MANIFEST_NAME).read_bytes() == original
    leaky = copy.deepcopy(selected)
    leaky[0]["text"] = "hybrid says so"
    before = len(events)
    with pytest.raises(ValueError, match="leak"):
        phase2.write_pack(leaky, out, overwrite=True)
    assert not any(event[0] == "render" for event in events[before:])
    assert (out / MANIFEST_NAME).read_bytes() == original
    assert not list(out.parent.glob(".*.partial-*"))
    events.clear()
    phase2.write_pack(selected, out, overwrite=True, verify_all_audio=True, port=7999)
    assert len([event for event in events if event[0] == "alignment"]) == 45
    assert all(event[0] == "alignment" for event in events[:45])
    assert "--port 7999" in (out / "listen.sh").read_text()
    assert not list(out.parent.glob(".*.previous-*"))


def test_symlink_media_rejected_but_shared_output_parent_allowed(
    built_pack: tuple[Path, list[dict[str, Any]], list[Any]],
) -> None:
    out, _, _ = built_pack
    shared = out.parent / "shared-output"
    shared.symlink_to(out.parent, target_is_directory=True)
    public = json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))
    key = json.loads((out / KEY_NAME).read_text(encoding="utf-8"))
    phase2.verify_phase2_no_leaks(public, shared / out.name, key=key)
    video = out / public["groups"][0]["video"]
    video.rename(video.with_suffix(".original"))
    video.symlink_to(video.with_suffix(".original"))
    with pytest.raises(ValueError, match="aliased"):
        phase2.verify_phase2_no_leaks(public, out, key=key)


def test_small_pack_uses_actual_count(
    built_pack: tuple[Path, list[dict[str, Any]], list[Any]],
) -> None:
    out, selected, _ = built_pack
    small = out.parent / "small-pack"
    phase2.write_pack(selected[:3] + selected[-1:], small)
    public = json.loads((small / MANIFEST_NAME).read_text(encoding="utf-8"))
    key = json.loads((small / KEY_NAME).read_text(encoding="utf-8"))
    phase2.verify_phase2_no_leaks(public, small, key=key)
    assert len(discover(small).packs[0].groups) == 4
    assert len(key["items"]) == 4 and sum(row["is_trap"] for row in key["items"].values()) == 1


def test_cli_build_dry_run_and_optional_text(
    built_pack: tuple[Path, list[dict[str, Any]], list[Any]],
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _, _, events = built_pack
    rows = corpus(tmp_path)
    for row in rows:
        row.pop("text")
        row.pop("ru_text")
    source = dump_input(tmp_path / "input.json", rows)
    out = tmp_path / "cli-pack"
    events.clear()
    args = ["--input", str(source), "--out", str(out), "--variants", phase2.FAST, phase2.LOGIT,
            "--min-spacing-s", "0"]
    assert phase2.main([*args, "--dry-run"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["claims"] == 40 and summary["traps"] == 5 and not out.exists()
    assert events == [] and phase2.BASE not in summary["by_model"]
    assert phase2.main(args) == 0
    assert json.loads(capsys.readouterr().out)["total"] == 45
    public = json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert all(group["hidden_text"] is None for group in public["groups"])
    assert len(discover(out).packs[0].groups) == 45


@pytest.fixture
def stub_pack_io(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """Exercise the real manifest writer/discover without media decoding."""
    events: list[tuple[str, Any]] = []

    def bounds(media: str) -> dict[str, Any]:
        events.append(("bounds", media))
        return {"video_start_s": 0., "video_end_s": 1000.}

    def alignment(row: dict[str, Any]) -> dict[str, Any]:
        events.append(("alignment", row))
        return {"fixture": True}

    def render(row: dict[str, Any], directory: Path) -> dict[str, Any]:
        events.append(("render", row))
        directory.mkdir(parents=True)
        (directory / "clip.mp4").write_bytes(b"video")
        (directory / "clip_context.wav").write_bytes(b"audio")
        return row["clip_windows"]

    monkeypatch.setattr(phase2, "video_bounds", bounds)
    monkeypatch.setattr(phase2, "verify_source_audio", alignment)
    monkeypatch.setattr(phase2, "render_clip", render)
    return events


def pack_markers(path: Path) -> None:
    path.mkdir()
    (path / MANIFEST_NAME).write_text('{"mode":"label"}', encoding="utf-8")
    (path / KEY_NAME).write_text('{"decode_mode":"verify"}', encoding="utf-8")


def test_output_path_resolves_parent_and_rejects_source_overlap(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    alias = tmp_path / "output"
    alias.symlink_to(shared, target_is_directory=True)
    assert phase2.check_output_path(alias / "pack", [], overwrite=False) == shared / "pack"
    episode = shared / "episode"
    for out in (episode, episode / "pack", shared):
        with pytest.raises(ValueError, match="overlap"):
            phase2.check_output_path(out, [episode], overwrite=True)
    episode_alias = tmp_path / "episode-alias"
    episode.mkdir()
    episode_alias.symlink_to(episode, target_is_directory=True)
    with pytest.raises(ValueError, match="overlap"):
        phase2.check_output_path(episode_alias / "pack", [episode], overwrite=False)


@pytest.mark.parametrize("marker", ["subs.en.json", "audio.wav", "source.json"])
@pytest.mark.parametrize("kind", ["file", "directory", "dangling-link"])
def test_prepared_episode_markers_fail_closed(tmp_path: Path, marker: str, kind: str) -> None:
    episode = tmp_path / "prepared"
    episode.mkdir()
    path = episode / marker
    if kind == "file":
        path.write_text("marker", encoding="utf-8")
    elif kind == "directory":
        path.mkdir()
    else:
        path.symlink_to(episode / "missing")
    for out in (episode, episode / "pack"):
        with pytest.raises(ValueError, match="prepared episode"):
            phase2.check_output_path(out, [], overwrite=True)
    assert path.exists() or path.is_symlink()


def test_stt_output_paths_and_symlink_aliases_rejected(tmp_path: Path) -> None:
    stt = tmp_path / "STT_run"
    stt.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(stt, target_is_directory=True)
    safe = tmp_path / "safe"
    safe.mkdir()
    stt_alias = tmp_path / "STT_alias"
    stt_alias.symlink_to(safe, target_is_directory=True)
    for out in (stt / "pack", alias / "pack", stt_alias / "pack", tmp_path / "stt_run" / "pack"):
        with pytest.raises(ValueError, match="STT_"):
            phase2.check_output_path(out, [], overwrite=True)


@pytest.mark.parametrize("name", ["ratings.json", "results_decoded.json", "results_decoded.md"])
@pytest.mark.parametrize("symlink", [False, True])
def test_overwrite_never_removes_listener_results(
    tmp_path: Path, name: str, symlink: bool, stub_pack_io: list[tuple[str, Any]],
) -> None:
    out = tmp_path / "pack"
    pack_markers(out)
    result = out / name
    if symlink:
        result.symlink_to(tmp_path / "missing-result")
    else:
        result.write_bytes(b"preserve me")
    rows = phase2.claim_candidates(prepared([cue(tmp_path, 1, ("joy",) * 3)]))
    with pytest.raises(ValueError, match="listener results"):
        phase2.write_pack(rows, out, overwrite=True)
    assert stub_pack_io == []
    assert result.is_symlink() if symlink else result.read_bytes() == b"preserve me"


@pytest.mark.parametrize("marker,value", [
    (MANIFEST_NAME, "[]"), (MANIFEST_NAME, "broken"), (MANIFEST_NAME, '{"mode":"pairwise"}'),
    (KEY_NAME, "null"), (KEY_NAME, '{"decode_mode":"gold"}'), (KEY_NAME, "{}"),
])
def test_overwrite_requires_verified_pack_objects(tmp_path: Path, marker: str, value: str) -> None:
    out = tmp_path / "pack"
    pack_markers(out)
    (out / marker).write_text(value, encoding="utf-8")
    with pytest.raises(ValueError, match="marker"):
        phase2.check_output_path(out, [], overwrite=True)
    assert (out / marker).read_text(encoding="utf-8") == value


def test_existing_output_nonpack_and_marker_symlinks(tmp_path: Path) -> None:
    out = tmp_path / "pack"
    out.mkdir()
    with pytest.raises(FileExistsError):
        phase2.check_output_path(out, [], overwrite=False)
    with pytest.raises(ValueError, match="marker"):
        phase2.check_output_path(out, [], overwrite=True)
    out.rmdir()
    pack_markers(out)
    assert phase2.check_output_path(out, [], overwrite=True) == out
    target = tmp_path / "key-copy.json"
    (out / KEY_NAME).rename(target)
    (out / KEY_NAME).symlink_to(target)
    with pytest.raises(ValueError, match="regular"):
        phase2.check_output_path(out, [], overwrite=True)
    alias = tmp_path / "alias"
    alias.symlink_to(out, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        phase2.check_output_path(alias, [], overwrite=True)
    ordinary = tmp_path / "ordinary"
    ordinary.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="directory"):
        phase2.check_output_path(ordinary, [], overwrite=True)


def test_shared_output_parent_build_uses_resolved_destination(
    tmp_path: Path, stub_pack_io: list[tuple[str, Any]],
) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    alias = tmp_path / "output"
    alias.symlink_to(shared, target_is_directory=True)
    rows = phase2.claim_candidates(prepared([cue(tmp_path, 1, ("joy",) * 3)]))
    phase2.write_pack(rows, alias / "pack")
    assert str(shared / "pack") in (shared / "pack" / "listen.sh").read_text()
    key = json.loads((shared / "pack" / KEY_NAME).read_text())
    assert all(entry["video_source"].startswith(str(shared)) for entry in key["items"].values())


@pytest.mark.parametrize("field,value", [
    ("core", "fear"), ("scores", {"joy": .3}), ("guard", ["music"]),
    ("delivery", ["shout"]), ("intensity", 3), ("confidence", .2),
    ("raw", {"core": "fear"}),
])
def test_merge_ignores_latency_but_rejects_prediction_evidence_conflicts(
    tmp_path: Path, field: str, value: Any,
) -> None:
    first = cue(tmp_path, 1, ("joy",) * 3)
    first["stage1"] = copy.deepcopy(first["variants"][phase2.BASE])
    second = copy.deepcopy(first)
    first["variants"][phase2.BASE]["latency_ms"] = 10.
    second["variants"][phase2.BASE]["latency_ms"] = 90.
    first["stage1"]["latency_ms"] = 5.
    second["stage1"]["latency_ms"] = 50.
    a = dump_input(tmp_path / "a.json", [first])
    b = dump_input(tmp_path / "b.json", [second])
    assert len(phase2.load_cues([a, b])) == 1
    second["variants"][phase2.BASE][field] = value
    dump_input(b, [second])
    with pytest.raises(ValueError, match="Conflicting emotion2vec_base"):
        phase2.load_cues([a, b])


def test_merge_fusion_reasons_per_variant_and_stage1_conflicts(tmp_path: Path) -> None:
    first = cue(tmp_path, 1, ("joy",) * 3)
    first.pop("fusion_reasons")
    first["variants"].pop(phase2.LOGIT)
    first["stage1"] = prediction("joy")
    second = copy.deepcopy(first)
    second["primary_variant"] = phase2.LOGIT
    second["variants"] = {phase2.BASE: prediction("joy"), phase2.LOGIT: prediction("joy")}
    second["fusion_reason"] = "anime_audio_fallback"
    a = dump_input(tmp_path / "a.json", [first])
    b = dump_input(tmp_path / "b.json", [second])
    merged = phase2.load_cues([a, b])[0]
    assert merged["fusion_reasons"] == {phase2.FAST: "stage2", phase2.LOGIT: "anime_audio_fallback"}
    second["stage1"]["raw"]["scores"] = {"joy": .1}
    dump_input(b, [second])
    with pytest.raises(ValueError, match="Conflicting stage1"):
        phase2.load_cues([a, b])
    second["stage1"] = copy.deepcopy(first["stage1"])
    second["fusion_reasons"] = {}
    dump_input(b, [second])
    assert phase2.load_cues([a, b])[0]["fusion_reasons"] == {phase2.FAST: "stage2"}
    second["fusion_reasons"] = {phase2.FAST: "not_shortlisted"}
    dump_input(b, [second])
    with pytest.raises(ValueError, match="fusion reason"):
        phase2.load_cues([a, b])


@pytest.mark.parametrize("reason", ["anime_audio_fallback", "stage2_parse_fallback", "not_shortlisted"])
def test_copied_stage1_is_not_independent_agreement(tmp_path: Path, reason: str) -> None:
    row = cue(tmp_path, 1, ("joy",) * 3)
    row["fusion_reasons"] = {phase2.FAST: reason, phase2.LOGIT: reason}
    full = phase2.claim_candidates([row])[0]
    assert full["models"] == sorted(phase2.PREFERENCE)
    assert full["bucket"] == "disagreement_only_s1" and full["independent_sources"] == ["stage1"]
    hybrids = phase2.claim_candidates([row], [phase2.FAST, phase2.LOGIT])[0]
    assert hybrids["bucket"] == "fallback_only" and hybrids["independent_sources"] == ["stage1"]


@pytest.mark.parametrize("fast,logit,sources,category", [
    ("stage2", "stage2_av", ["stage2_fastgen", "stage2_logit"], "agreement"),
    ("stage2", "anime_audio_fallback", ["stage1", "stage2_fastgen"], "agreement"),
    ("unrecognized", "stage2_av", ["stage2_logit"], "disagreement_only_llm"),
    ("unrecognized", "unrecognized", [], "fallback_only"),
])
def test_agreement_requires_distinct_known_sources(
    tmp_path: Path, fast: str, logit: str, sources: list[str], category: str,
) -> None:
    row = cue(tmp_path, 1, ("neutral", "joy", "joy"))
    row["fusion_reasons"] = {phase2.FAST: fast, phase2.LOGIT: logit}
    result = phase2.claim_candidates([row])[0]
    assert result["independent_sources"] == sources
    assert result["bucket"] == category


def test_private_per_model_claims_and_public_wording(
    tmp_path: Path, stub_pack_io: list[tuple[str, Any]],
) -> None:
    row = cue(tmp_path, 1, ("joy",) * 3, intensity=1)
    row["variants"][phase2.FAST].update(intensity=3, delivery=["shout"])
    claims = phase2.claim_candidates(prepared([row]))
    neutral = prepared([cue(tmp_path, 2, ("neutral",) * 3, show="Other")])
    traps = phase2.select_traps(neutral, claims, 1, 1)
    out = tmp_path / "pack"
    phase2.write_pack([*claims, *traps], out)
    public = json.loads((out / MANIFEST_NAME).read_text())
    key = json.loads((out / KEY_NAME).read_text())
    assert {group["claim"] for group in public["groups"]} == {phase2.format_claim_ru("joy")}
    real = next(entry for entry in key["items"].values() if not entry["is_trap"])
    assert real["models"] == sorted(phase2.PREFERENCE)
    assert real["meta"]["model_claims"][phase2.BASE]["intensity"] == 1
    assert real["meta"]["model_claims"][phase2.FAST] == {
        "core": "joy", "intensity": 3, "delivery": ["shout"],
    }
    assert real["meta"]["independent_sources"] == ["stage1", "stage2_fastgen", "stage2_logit"]
    assert real["meta"]["fusion_reasons"] == row["fusion_reasons"]


@pytest.mark.parametrize("location", [phase2.BASE, phase2.FAST, phase2.LOGIT, "stage1"])
@pytest.mark.parametrize("evidence", ["music", "raw_nonspeech", "direct_nonspeech"])
def test_any_nonspeech_evidence_rejects_claims_and_traps(
    tmp_path: Path, location: str, evidence: str,
) -> None:
    row = cue(tmp_path, 1, ("joy",) * 3)
    if location == "stage1":
        row["stage1"] = prediction("joy")
        pred = row["stage1"]
    else:
        pred = row["variants"][location]
    if evidence == "music":
        pred["guard"] = ["music"]
    elif evidence == "raw_nonspeech":
        pred["raw"]["nonspeech"] = True
    else:
        pred["nonspeech"] = True
    assert phase2.claim_candidates([row], [phase2.BASE]) == []
    for prediction_value in row["variants"].values():
        prediction_value["core"] = "neutral"
    assert phase2.trap_candidates([row]) == []


@pytest.mark.parametrize("event,value", [
    ("speech", .349), ("music", .25), ("laugh", .20), ("cry", .20),
    ("whisper", .20), ("shout", .20), ("sigh", .20), ("gasp", .20),
    ("speech", None), ("music", float("nan")),
])
def test_traps_ast_thresholds(tmp_path: Path, event: str, value: Any) -> None:
    row = cue(tmp_path, 1, ("neutral",) * 3)
    row["stage1"] = prediction("neutral")
    events = {"speech": .35, "music": .249, "laugh": .199, "cry": .199,
              "whisper": .199, "shout": .199, "sigh": .199, "gasp": .199}
    row["stage1"]["raw"]["events"] = events
    assert phase2.trap_candidates([row]) == [row]
    events[event] = value
    assert phase2.trap_candidates([row]) == []


@pytest.mark.parametrize("location", [phase2.BASE, phase2.FAST, phase2.LOGIT, "stage1"])
@pytest.mark.parametrize("raw", [False, True])
def test_traps_reject_delivery_from_any_prediction(tmp_path: Path, location: str, raw: bool) -> None:
    row = cue(tmp_path, 1, ("neutral",) * 3)
    row["stage1"] = prediction("neutral")
    pred = row["stage1"] if location == "stage1" else row["variants"][location]
    (pred["raw"] if raw else pred)["delivery"] = ["whisper"]
    assert phase2.trap_candidates([row]) == []


def test_traps_stage1_guard_and_invalid_ast_fail_closed(tmp_path: Path) -> None:
    row = cue(tmp_path, 1, ("neutral",) * 3)
    row["stage1"] = prediction("neutral")
    row["stage1"]["guard"] = ["low_confidence"]
    assert phase2.trap_candidates([row]) == []
    row["stage1"]["guard"] = []
    for events in (None, [], "invalid", {"speech": -0.1}, {"speech": 1.1},
                   {"music": "invalid"}, {"laugh": {}}, {"cry": []}):
        row["stage1"]["raw"]["events"] = events
        assert phase2.trap_candidates([row]) == []


@pytest.mark.parametrize("events,eligible", [
    ({}, True),
    ({"music": .249, "laugh": .199, "cry": .199, "whisper": .199,
      "shout": .199, "sigh": .199, "gasp": .199}, True),
    ({"speech": .35}, True), ({"speech": .349999}, False),
    ({"music": .25}, False), ({"laugh": .20}, False),
    ({"speech": None}, False), ({"music": float("inf")}, False),
])
def test_traps_ast_missing_speech_defaults_and_boundaries(
    tmp_path: Path, events: dict[str, Any], eligible: bool,
) -> None:
    row = cue(tmp_path, 1, ("neutral",) * 3)
    row["stage1"] = prediction("neutral")
    row["stage1"]["raw"]["events"] = events
    assert bool(phase2.trap_candidates([row])) is eligible


@pytest.mark.parametrize("n", [3, 5, 10])
def test_trap_core_distribution_uses_largest_remainders(tmp_path: Path, n: int) -> None:
    real = [cue(tmp_path, i, (core,) * 3, show=f"Real {i}")
            for i, core in enumerate(["joy"] * 5 + ["anger"] * 3 + ["fear"] * 2)]
    claims = phase2.claim_candidates(real)
    neutral = [cue(tmp_path, i + 100, ("neutral",) * 3, show=f"Calm {i}") for i in range(10)]
    traps = phase2.select_traps(neutral, claims, n, 17)
    assert traps == phase2.select_traps(list(reversed(neutral)), list(reversed(claims)), n, 17)
    actual = Counter(row["claimed_core"] for row in traps)
    expected = Counter(row["claimed_core"] for row in claims)
    assert sum(actual.values()) == n and set(actual) <= set(expected)
    assert all(abs(actual[core] - n * count / len(claims)) < 1 for core, count in expected.items())
    if n == 10:
        assert actual == expected
    if n == 3:
        assert actual == {"anger": 1, "fear": 1, "joy": 1}


def test_hidden_dialogue_allows_trap_words_and_only_blocks_model_word_boundaries(
    tmp_path: Path, stub_pack_io: list[tuple[str, Any]],
) -> None:
    row = cue(tmp_path, 1, ("joy",) * 3)
    row["text"] = "A trap, strapped contraption, ловушка. Qwenish stage12 emotion2vector Show_A.mp4."
    out = tmp_path / "pack"
    phase2.write_pack(phase2.claim_candidates(prepared([row])), out)
    public = json.loads((out / MANIFEST_NAME).read_text())
    key = json.loads((out / KEY_NAME).read_text())
    phase2.verify_phase2_no_leaks(public, key=key)
    for word in ("emotion2vec", "qwen", "fastgen", "logit", "hybrid", "sensevoice",
                 "gemma", "voxtral", "stage1", "stage2"):
        public["groups"][0]["hidden_text"]["orig"] = f"This is {word.upper()}."
        with pytest.raises(ValueError, match="leak"):
            phase2.verify_phase2_no_leaks(public, key=key)


@pytest.mark.parametrize("field", ["title", "description", "claim", "text", "caption", "video", "audio"])
def test_visible_metadata_rejects_forbidden_words(
    tmp_path: Path, stub_pack_io: list[tuple[str, Any]], field: str,
) -> None:
    out = tmp_path / "pack"
    phase2.write_pack(phase2.claim_candidates(prepared([cue(tmp_path, 1, ("joy",) * 3)])), out)
    public = json.loads((out / MANIFEST_NAME).read_text())
    key = json.loads((out / KEY_NAME).read_text())
    for token in ("trap", "ловушка", "stage1", "stage2", "Qwen", "Show_A.mp4"):
        mutated = copy.deepcopy(public)
        target = mutated if field == "description" else mutated["groups"][0]
        target[field] = token
        with pytest.raises(ValueError):
            phase2.verify_phase2_no_leaks(mutated, key=key)


def test_actual_planned_writer_metadata_checked_before_render(
    tmp_path: Path, stub_pack_io: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = phase2.claim_candidates(prepared([cue(tmp_path, 1, ("joy",) * 3)]))
    out = tmp_path / "pack"
    phase2.write_pack(rows, out)
    original = (out / MANIFEST_NAME).read_bytes()
    writer = phase2.write_label_manifest

    def leaky_writer(*args: Any, **kwargs: Any) -> Path:
        path = writer(*args, **kwargs)
        data = json.loads(path.read_text())
        data["groups"][0]["text"] = "Qwen"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    monkeypatch.setattr(phase2, "write_label_manifest", leaky_writer)
    stub_pack_io.clear()
    with pytest.raises(ValueError, match="leak"):
        phase2.write_pack(rows, out, overwrite=True)
    assert not any(event[0] == "render" for event in stub_pack_io)
    assert (out / MANIFEST_NAME).read_bytes() == original
    assert not list(tmp_path.glob(".*.partial-*"))


def test_default_spacing_across_claims_and_traps_in_absolute_media_time(tmp_path: Path) -> None:
    real = [cue(tmp_path, i, ("joy",) * 3) for i in range(1, 3)]
    candidates = phase2.claim_candidates(real)
    with pytest.raises(ValueError, match="spacing"):
        phase2.select_claims(candidates, 2, 1)
    claims = phase2.select_claims(candidates, 2, 1, allow_fewer=True)
    assert len(claims) == 1
    neutral = [cue(tmp_path, i, ("neutral",) * 3) for i in range(10, 14)]
    for row, offset in zip(neutral, (21., 37., 38., 54.)):
        row["source"]["start"] = offset
    traps = phase2.select_traps(neutral, claims, 3, 1, allow_fewer=True)
    assert len(traps) == 2
    all_rows = [*claims, *traps]
    starts = sorted(row["source"]["start"] + row["start_s"] for row in all_rows)
    assert all(b - a >= 15 for a, b in zip(starts, starts[1:]))
    with pytest.raises(ValueError, match="shortage"):
        phase2.select_traps(neutral, claims, 3, 1)
    real[1]["source"]["start"] = 35.
    assert len(phase2.select_claims(phase2.claim_candidates(real), 2, 1)) == 2
    for invalid in (-1., float("nan"), float("inf")):
        with pytest.raises(ValueError, match="min_spacing"):
            phase2.select_claims(candidates, 1, 1, min_spacing_s=invalid)
        with pytest.raises(ValueError, match="min_spacing"):
            phase2.select_traps([], claims, 0, 1, min_spacing_s=invalid)


def test_cli_spacing_defaults_and_override(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = dump_input(tmp_path / "input.json", [cue(tmp_path, i, ("joy",) * 3) for i in (1, 2)])
    args = ["--input", str(source), "--out", str(tmp_path / "pack"), "--dry-run",
            "--n-claims", "2", "--n-traps", "0"]
    assert phase2.main(args) == 1
    assert "spacing" in json.loads(capsys.readouterr().out)["error"]
    assert phase2.main([*args, "--allow-fewer"]) == 0
    assert json.loads(capsys.readouterr().out)["claims"] == 1
    assert phase2.main([*args, "--min-spacing-s", "0"]) == 0
    assert json.loads(capsys.readouterr().out)["claims"] == 2


@pytest.mark.parametrize("overlap,excluded", [
    (.199, False), (.2, False), (.2000000001, True), (.201, True), (1., True),
])
def test_exclusion_resolved_media_window_overlap(
    tmp_path: Path, overlap: float, excluded: bool,
) -> None:
    row = cue(tmp_path, 1, ("joy",) * 3)
    media = Path(row["episode"])
    media.touch()
    alias = tmp_path / "alias.mp4"
    alias.symlink_to(media)
    previous = {
        "episode": str(alias), "cue": 999, "source": {"media": str(alias), "start": 20.},
        "start_s": 3. - overlap, "end_s": 4.,
    }
    clips = tmp_path / "clips.json"
    clips.write_text(json.dumps({"clips": [previous]}), encoding="utf-8")
    source = dump_input(tmp_path / "input.json", [row])
    assert bool(phase2.load_cues([source], [clips])) is not excluded
    previous["source"]["start"] = 100.
    clips.write_text(json.dumps({"clips": [previous]}), encoding="utf-8")
    assert len(phase2.load_cues([source], [clips])) == 1
    previous["cue"] = 1
    clips.write_text(json.dumps({"clips": [previous]}), encoding="utf-8")
    assert phase2.load_cues([source], [clips]) == []


def test_relative_source_prefers_episode_directory_then_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode = tmp_path / "prepared"
    episode.mkdir()
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    for directory in (episode, cwd):
        (directory / "source.mp4").touch()
    row = cue(tmp_path, 1, ("joy",) * 3)
    row["episode_dir"] = str(episode)
    row["episode"] = str(episode / "source.mp4")
    row["source"]["media"] = "source.mp4"
    source = dump_input(tmp_path / "input.json", [row])
    assert phase2.load_cues([source])[0]["source"]["media"] == str(episode / "source.mp4")
    (episode / "source.mp4").unlink()
    row["episode"] = str(cwd / "source.mp4")
    dump_input(source, [row])
    assert phase2.load_cues([source])[0]["source"]["media"] == str(cwd / "source.mp4")


def test_bounds_skip_unrenderable_targets_and_probe_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    stub_pack_io: list[tuple[str, Any]],
) -> None:
    rows = [cue(tmp_path, i, cores) for i, cores in enumerate(
        [("joy",) * 3, ("joy",) * 3, ("neutral",) * 3], 1,
    )]
    for row in rows[1:]:
        row["source"]["start"] = 39.
    media = Path(rows[0]["episode"])
    make_video(media)
    # Use the real small video's presentation bounds, but count the module-level seam.
    from research.emotion_bench_build import video_bounds as real_bounds

    probes: list[str] = []

    def counted(media: str) -> dict[str, Any]:
        probes.append(media)
        return real_bounds(media)

    monkeypatch.setattr(phase2, "video_bounds", counted)
    source = dump_input(tmp_path / "input.json", rows)
    out = tmp_path / "pack"
    assert phase2.main(["--input", str(source), "--out", str(out),
                        "--n-claims", "1", "--n-traps", "1", "--allow-fewer"]) == 0
    assert json.loads(capsys.readouterr().out)["total"] == 1
    assert probes == [str(media)]
    key = json.loads((out / KEY_NAME).read_text())
    assert key["selection_pool_summary"]["total_eligible_cues"] == 1
    assert [event[1]["cue"] for event in stub_pack_io if event[0] == "render"] == [1]


@pytest.mark.parametrize("show,show_type,expected", [
    ("Unrelated anime title", "anime", "death_note"),
    ("The DEATH NOTE season 1", "live_action", "death_note"),
    ("Death_Note remaster", "live_action", "death_note"),
    ("Ordinary show", "live_action", "live_action"),
    (None, "live_action", "live_action"),
])
def test_audio_verification_family(
    tmp_path: Path, stub_pack_io: list[tuple[str, Any]], show: str | None, show_type: str, expected: str,
) -> None:
    row = cue(tmp_path, 1, ("joy",) * 3, show=show or "Fixture")
    row["show"] = show
    row["show_type"] = show_type
    phase2.write_pack(phase2.claim_candidates(prepared([row])), tmp_path / "pack")
    assert [event[1]["family"] for event in stub_pack_io if event[0] == "alignment"] == [expected]


def test_key_summarizes_full_pool_and_selected_model_category_counts(
    tmp_path: Path, stub_pack_io: list[tuple[str, Any]], capsys: pytest.CaptureFixture[str],
) -> None:
    rows = [cue(tmp_path, i, cores) for i, cores in enumerate([
        ("joy",) * 3, ("sad", "neutral", "fear"), ("neutral",) * 3, ("anger",) * 3,
    ], 1)]
    rows[-1]["variants"][phase2.FAST]["guard"] = ["music"]
    source = dump_input(tmp_path / "input.json", rows)
    out = tmp_path / "pack"
    assert phase2.main(["--input", str(source), "--out", str(out), "--n-claims", "1",
                        "--n-traps", "1", "--min-spacing-s", "0"]) == 0
    selected_summary = json.loads(capsys.readouterr().out)
    key = json.loads((out / KEY_NAME).read_text())
    summary = key["selection_pool_summary"]
    assert summary["total_eligible_cues"] == 3
    assert summary["full_pool"]["claims"] == 3
    assert summary["full_pool"]["by_model"] == {phase2.BASE: 2, phase2.FAST: 1, phase2.LOGIT: 2}
    assert summary["full_pool"]["by_category"] == {
        "agreement": 1, "disagreement_only_s1": 1, "disagreement_only_llm": 1,
    }
    assert summary["selected"] == {field: value for field, value in selected_summary.items() if field != "dry_run"}
    assert "largest_remainder" in summary["trap_core_allocation"]["method"]
    assert sum(summary["trap_core_allocation"]["counts"].values()) == 1


def test_excluded_input_directory_still_protected(
    tmp_path: Path, stub_pack_io: list[tuple[str, Any]], capsys: pytest.CaptureFixture[str],
) -> None:
    row = cue(tmp_path, 1, ("joy",) * 3)
    source = dump_input(tmp_path / "input.json", [row])
    clips = tmp_path / "clips.json"
    clips.write_text(json.dumps({"clips": [row]}), encoding="utf-8")
    assert phase2.main(["--input", str(source), "--exclude-clips", str(clips),
                        "--out", row["episode_dir"], "--allow-fewer"]) == 1
    assert "overlap" in json.loads(capsys.readouterr().out)["error"]
    assert stub_pack_io == []


@pytest.mark.parametrize("failure", ["render", "listener-race"])
def test_failed_rebuild_preserves_pack_and_late_ratings(
    tmp_path: Path, stub_pack_io: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    rows = phase2.claim_candidates(prepared([cue(tmp_path, 1, ("joy",) * 3)]))
    out = tmp_path / "pack"
    phase2.write_pack(rows, out)
    original = (out / MANIFEST_NAME).read_bytes()
    render = phase2.render_clip

    def failing_render(row: dict[str, Any], directory: Path) -> dict[str, Any]:
        windows = render(row, directory)
        if failure == "render":
            raise ValueError("render failed")
        (out / "ratings.json").write_text('{"preserve":true}', encoding="utf-8")
        return windows

    monkeypatch.setattr(phase2, "render_clip", failing_render)
    with pytest.raises(ValueError, match="render failed|listener results"):
        phase2.write_pack(rows, out, overwrite=True)
    assert (out / MANIFEST_NAME).read_bytes() == original
    assert not list(tmp_path.glob(".*.partial-*")) and not list(tmp_path.glob(".*.previous-*"))
    if failure == "listener-race":
        assert json.loads((out / "ratings.json").read_text()) == {"preserve": True}


@pytest.mark.parametrize("name", ["ratings.json", "results_decoded.json", "results_decoded.md"])
@pytest.mark.parametrize("symlink", [False, True])
def test_overwrite_protects_nested_listener_results(
    tmp_path: Path, stub_pack_io: list[tuple[str, Any]], name: str, symlink: bool,
) -> None:
    out = tmp_path / "pack"
    pack_markers(out)
    nested = out / "state" / "listener"
    nested.mkdir(parents=True)
    result = nested / name
    if symlink:
        result.symlink_to(tmp_path / "missing-result")
    else:
        result.write_bytes(b"preserve nested results")
    rows = phase2.claim_candidates(prepared([cue(tmp_path, 1, ("joy",) * 3)]))
    with pytest.raises(ValueError, match="listener results"):
        phase2.write_pack(rows, out, overwrite=True)
    assert stub_pack_io == []
    assert result.is_symlink() if symlink else result.read_bytes() == b"preserve nested results"


def test_result_scan_does_not_follow_symlinked_subdirectories(tmp_path: Path) -> None:
    out = tmp_path / "pack"
    pack_markers(out)
    external = tmp_path / "external"
    external.mkdir()
    (external / "ratings.json").write_bytes(b"external results")
    (out / "aliased-state").symlink_to(external, target_is_directory=True)
    (out / "loop").symlink_to(out, target_is_directory=True)
    assert phase2.check_output_path(out, [], overwrite=True) == out
    assert (external / "ratings.json").read_bytes() == b"external results"


@pytest.mark.parametrize("nested", [False, True])
def test_late_rename_rating_rolls_back_before_replacement_installation(
    tmp_path: Path, stub_pack_io: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch, nested: bool,
) -> None:
    rows = phase2.claim_candidates(prepared([cue(tmp_path, 1, ("joy",) * 3)]))
    out = tmp_path / "pack"
    phase2.write_pack(rows, out)
    original = (out / MANIFEST_NAME).read_bytes()
    original_rename = Path.rename
    installations: list[Path] = []
    relative = Path("state/listener/ratings.json") if nested else Path("ratings.json")

    def late_rating_rename(path: Path, target: str | Path) -> Path:
        if path == out:
            # Write after the final output check, immediately before the backup rename.
            result = path / relative
            result.parent.mkdir(parents=True, exist_ok=True)
            result.write_text('{"late_rating":true}', encoding="utf-8")
        elif ".partial-" in path.name and Path(target) == out:
            installations.append(path)
        return original_rename(path, target)

    monkeypatch.setattr(Path, "rename", late_rating_rename)
    with pytest.raises(ValueError, match="listener results"):
        phase2.write_pack(rows, out, overwrite=True)
    assert installations == []
    assert (out / MANIFEST_NAME).read_bytes() == original
    assert json.loads((out / relative).read_text()) == {"late_rating": True}
    assert not list(tmp_path.glob(".*.partial-*")) and not list(tmp_path.glob(".*.previous-*"))
