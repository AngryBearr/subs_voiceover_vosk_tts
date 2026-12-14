"""Selectors, private/public isolation and tiny synthetic CPU media checks."""

from __future__ import annotations

import ast
import copy
import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from research.emotion_bench_build import (
    _fractional_pcm_alignment,
    BUCKET_COUNTS,
    REPEAT_BUCKETS,
    InfeasibleSelection,
    add_repeats,
    bucket_eligibility,
    build_manifests,
    collect_candidates,
    dialogue_text,
    discover_episodes,
    has_emotion_sdh,
    is_calm,
    is_high,
    main,
    parse_srt,
    pair_calm,
    pair_high,
    phrase_key,
    render_clip,
    sample_windows,
    select_clips,
    selection_summary,
    speaker_identity,
    control_subtypes,
    tokens,
    validate_selection,
    verify_no_leaks,
    verify_key_spacing,
    verify_source_audio,
    video_bounds,
    write_pack,
)
from utils.ffmpeg import ffmpeg_exe


def row(index: int, *, kind: str = "calm", **overrides: object) -> dict[str, object]:
    high = kind == "high"
    return {
        "id": f"source-{index:03}", "cue": index, "speaker": f"S{index:02}",
        "speaker_identity": f"name:person{index}", "show": "Survivor", "season": "S47",
        "split": "dev", "family": "survivor_dev", "episode": f"episode-{index % 4}",
        "source_dir": "/private/episode", "source": {"media": "/private/media.mkv", "start": 0},
        "text": "Ordinary dialogue.", "text_ru": "Обычная реплика.", "sdh": "",
        "start_s": 2.00003125, "end_s": 3.00003125, "duration_s": 10.0,
        "acoustics": {"snr_db": 20, "speech_s": 1, "pitch_reliable": True,
                      "pitch_range_st": 2, "active_frames": 97, "voiced_frames": 70,
                      "rms_db": -20, "f0_median_hz": 180, "tilt_db": -9, "voicing_fraction": 0.7},
        "baseline": {"z_f0": 2.5 if high else 0.1, "z_rms": 2.5 if high else 0.1,
                     "z_tilt": 1.0 if high else 0.1, "z_voiced": 0.1,
                     "pool_size": 8, "pool_ids": ["private"]},
        "base_guards": [], "previous_text": "Previous", "next_text": "Next",
        "pair_id": None, **overrides,
    }


def corpus() -> list[dict[str, object]]:
    rows = []
    for bucket, count in BUCKET_COUNTS.items():
        for _ in range(count):
            index = len(rows)
            kwargs = {}
            if bucket in ("clear_covered", "keyword_free"):
                kwargs["kind"] = "high"
            if bucket == "false_friends":
                kwargs["text"] = "I am happy with the result."
            if bucket == "extra_cues":
                kwargs["text"] = "Wow."
            rows.append(row(index, bucket=bucket, **kwargs))
    pairs = [r for r in rows if r["bucket"] == "same_words_pairs"]
    for index, item in enumerate(pairs):
        item["text"] = ("Okay.", "Wait.", "What?")[index // 2]
        item["pair_id"] = f"p{index // 2}"
        if index % 2:
            item["baseline"] = row(100, kind="high")["baseline"]
    return rows


def _synthetic_episode_task(task: tuple[dict, int, int]) -> list[dict]:
    """Picklable episode result for testing the actual ordered process-pool path."""
    episode, _, _ = task
    return corpus()[episode["lo"]:episode["hi"]]


def test_srt_text_and_token_parsers(tmp_path: Path) -> None:
    path = tmp_path / "source.srt"
    path.write_text("1\n00:01:02,010 --> 00:01:03,020\nGABE:\n[whispers] No.\n\n"
                    "2\n00:01:03.020 --> 00:01:04.000\nOkay.\n", encoding="utf-8")
    parsed = parse_srt(path)
    assert parsed[0] == {"start_s": 62.01, "end_s": 63.02, "text": "GABE:\n[whispers] No."}
    assert parse_srt(tmp_path / "missing") == []
    assert dialogue_text("LUTHOR [IN VOICEOVER]: <i>Just look</i> at him.") == "Just look at him."
    assert dialogue_text(">> JEFF PROBST: Hello.\n[shouts] Stop!") == "Hello. Stop!"
    assert dialogue_text("(whispering) I mean (really) stop.") == "I mean (really) stop."
    assert dialogue_text("(sighs heavily) (laughing nervously) (whispers softly) "
                         "(voice breaking) (angry and scared) Okay (really).") == "Okay (really)."
    assert dialogue_text("(sighing loudly) (groaning softly) Still (really) here.") == "Still (really) here."
    assert dialogue_text("ДЖЕФФ: Стоп!") == "Стоп!"
    assert "mad" not in tokens("That is homemade, sadly.")
    assert tokens("I'm happy; don't panic.") & {"happy", "panic"} == {"happy", "panic"}
    assert has_emotion_sdh("[sad] Okay") and not has_emotion_sdh("I am sad")
    assert phrase_key("GABE: Oh, my God!") == "oh my god"
    assert phrase_key("Oh my god, this is long.") is None
    assert phrase_key("I can’t believe!") == "i can't believe"


def test_strict_buckets_no_labels_or_substring_keyword_matches() -> None:
    calm = row(0, text="I am mad.")
    assert "false_friends" in bucket_eligibility(calm)
    assert "false_friends" not in bucket_eligibility(row(0, text="Homemade is fine."))
    high = row(1, kind="high", text="Homemade is fine.")
    assert "keyword_free" in bucket_eligibility(high)
    assert "clear_covered" in bucket_eligibility(high)
    assert "clear_covered" in bucket_eligibility({**high, "split": "eval"})
    assert "keyword_free" not in bucket_eligibility({**high, "text": "I am happy"})
    assert "keyword_free" not in bucket_eligibility({**high, "sdh": "[voice breaking]"})
    assert "false_friends" not in bucket_eligibility({**calm, "sdh": "[sad]"})
    assert not is_calm(high) and is_high(high)
    assert not is_calm({**calm, "baseline": {}})
    assert bucket_eligibility({**calm, "base_guards": ["overlap"]}) == ["hard_controls"]
    assert "extra_cues" in bucket_eligibility(row(0, text="[laughs]"))
    assert "extra_cues" in bucket_eligibility(row(0, kind="high", family="death_note"))


def test_pair_specific_calm_positive_evidence_and_short_phrases() -> None:
    item = row(1, text="Okay.", end_s=2.4, base_guards=["too_short"])
    item["acoustics"].update(speech_s=0.3, active_frames=27, voiced_frames=15)
    item["baseline"]["z_tilt"] = None
    assert pair_calm(item) and not is_calm(item)
    assert not pair_high(item)
    high = copy.deepcopy(item)
    high["baseline"]["z_rms"] = 2.5
    assert pair_high(high) and not pair_calm(high)
    assert "too_short" in high["base_guards"]  # annotation does not erase model guard
    for mutation in (
        {"base_guards": ["overlap"]}, {"base_guards": ["noise"]}, {"sdh": "[shouts]"},
    ):
        assert not pair_calm({**item, **mutation})
    for name, value in (("speech_s", 0.1), ("active_frames", 3), ("pitch_range_st", 9),
                        ("snr_db", 3)):
        bad = copy.deepcopy(item)
        bad["acoustics"][name] = value
        assert not pair_calm(bad)
    missing = copy.deepcopy(item)
    missing["baseline"].update(z_f0=None, z_tilt=None, z_voiced=None)
    missing["acoustics"]["pitch_reliable"] = False
    assert not pair_calm(missing)  # missing pitch isn't itself evidence of calmness
    missing["baseline"].update(z_tilt=0.2, z_voiced=0.1)
    assert pair_calm(missing)
    missing["acoustics"]["voiced_frames"] = 0
    assert not pair_calm(missing)
    contradiction = copy.deepcopy(item)
    contradiction["baseline"].update(z_f0=None, z_tilt=0.1, z_voiced=0.1,
                                      features={"f0_median_st": {"median": 0, "scale": 1}})
    assert not pair_calm(contradiction)
    assert pair_calm({**item, "sdh": "Someone says wow, are you seriously happy?"})
    assert not pair_calm({**item, "sdh": "[gasps]"})


def test_control_subtypes_and_independent_show_minimum() -> None:
    assert "narration" in control_subtypes(row(1, sdh="[IN VOICEOVER]"))
    assert "confessional" in control_subtypes(row(1, confessional=True))
    callout = row(1, sdh="[calling out]")
    callout["baseline"]["z_rms"] = 2.5
    assert control_subtypes(callout) == ["distant_callout_neutral_shout_proxy"]
    callout["sdh"] = "[angry, calling out]"
    assert not control_subtypes(callout)
    selected = corpus()
    available = [*selected, row(200, show="Another show"), row(201, show="Another show")]
    with pytest.raises(InfeasibleSelection, match="Control minimum"):
        validate_selection(selected, candidates=available)
    pair = [r for r in selected if r["pair_id"] == "p0"]
    for item in pair:
        item["show"] = "Pair show"
    # One calm + one HIGH in the same pair is only ONE qualifying control.
    assert sum(bool(control_subtypes(item)) for item in pair) == 1
    with pytest.raises(InfeasibleSelection, match="Pair show"):
        validate_selection(selected, candidates=[*selected, row(202, show="Pair show")])


def test_speaker_identity_scope() -> None:
    episode = {"episode": "episode1", "season": "S01"}
    assert speaker_identity({"speaker": "S01"}, episode) == "episode:episode1:S01"
    assert speaker_identity({"speaker": "S01"}, {**episode, "episode": "episode2"}) != \
        speaker_identity({"speaker": "S01"}, episode)
    assert speaker_identity({"speaker_name": "Jeff", "person_id": "P001"}, episode) == "name:jeff"
    assert speaker_identity({"person_id": "P001"}, episode) == "person:S01:P001"


def test_exact_selection_determinism_caps_pairs_and_repeats() -> None:
    rows = corpus()
    selected = select_clips(rows, 7)
    assert [(r["id"], r["bucket"]) for r in selected] == [
        (r["id"], r["bucket"]) for r in select_clips(list(reversed(rows)), 7)
    ]
    validate_selection(selected)
    assert Counter(r["bucket"] for r in selected) == Counter(BUCKET_COUNTS)
    assert max(Counter((r["show"], r["speaker_identity"]) for r in selected).values()) <= 2
    repeats = add_repeats(selected, 7)
    assert len(repeats) == 45 and len({e["gid"] for e in repeats}) == 45
    assert Counter(e["row"]["bucket"] for e in repeats if e["repeat_of"]) == Counter(REPEAT_BUCKETS)
    originals = {e["gid"]: e["row"]["id"] for e in repeats if not e["repeat_of"]}
    assert all(originals[e["repeat_of"]] == e["row"]["id"] for e in repeats if e["repeat_of"])
    assert [e["row"]["id"] for e in repeats] != [e["row"]["id"] for e in add_repeats(selected, 8)]
    summary = selection_summary(selected, rows, 7)
    assert summary["unique"] == 40 and summary["total_with_repeats"] == 45
    assert summary["controls_by_show"]["Survivor"] >= 2


def test_repeat_spacing_fifty_seeds_and_all_pairs() -> None:
    for seed in range(50):
        entries = add_repeats(corpus(), seed)
        verify_key_spacing(entries)
        assert entries == add_repeats(corpus(), seed)
        positions = {entry["gid"]: i for i, entry in enumerate(entries)}
        assert all(abs(i - positions[entry["repeat_of"]]) >= 8
                   for i, entry in enumerate(entries) if entry["repeat_of"])
        public, key = build_manifests(corpus(), seed)
        verify_no_leaks(public, key=key)
    # Every pair of copies matters, not just each copy vs the original.
    entries = [{"gid": f"c{i:02}", "repeat_of": "c00" if i in (8, 9) else None}
               for i in range(10)]
    with pytest.raises(ValueError, match="spacing"):
        verify_key_spacing(entries)
    with pytest.raises(InfeasibleSelection, match="40 unique"):
        add_repeats(corpus()[:5], 1)  # Full benchmark contract; no unsafe small-pack fallback.


def test_infeasible_and_invalid_selection_fail_closed() -> None:
    with pytest.raises(InfeasibleSelection, match="Insufficient"):
        select_clips([row(i) for i in range(40)], 1)
    with pytest.raises(ValueError, match="Duplicate"):
        select_clips([row(1), row(1)], 1)
    rows = corpus()
    for item in rows:
        item["speaker_identity"] = "same real person"
    with pytest.raises(InfeasibleSelection, match="infeasible"):
        select_clips(rows, 1)
    with pytest.raises(InfeasibleSelection, match="40 unique"):
        validate_selection(corpus()[:-1])
    rows = corpus()
    rows[0]["split"] = "eval"
    rows[0]["historical_reference"] = "M24"
    with pytest.raises(InfeasibleSelection):
        validate_selection(rows)


def test_manifest_strict_allowlist_and_private_repeat_links() -> None:
    public, key = build_manifests(corpus(), 4)
    verify_no_leaks(public)
    encoded = json.dumps(public)
    for private in ("Survivor", "source-", "speaker", "repeat_of", "bucket", "/private", "SDH"):
        assert private not in encoded
    assert key["decode_mode"] == "gold"
    assert len(key["items"]) == 45
    assert sum("repeat_of" in value for value in key["items"].values()) == 5
    paths = [item["video"] for item in public["groups"]]
    assert len(set(paths)) == 45
    assert all("audio" not in item for item in public["groups"])
    for mutate in (
        lambda p: p.update(secret={"episode": "leak"}),
        lambda p: p["groups"][0].update(bucket="leak"),
        lambda p: p["groups"][0].update(hidden_text={"orig": "[shouts] Dialogue", "ru": ""}),
        lambda p: p["groups"][0].update(video=p["groups"][1]["video"]),
        lambda p: p["groups"][0].update(audio="../key.json"),
        lambda p: p["groups"][0].update(target_window={"start_s": float("nan"), "end_s": 1}),
        lambda p: p["label_config"]["choices"][0].update(secret="leak"),
    ):
        changed = copy.deepcopy(public)
        mutate(changed)
        with pytest.raises(ValueError):
            verify_no_leaks(changed)


def test_real_ui_label_and_gold_contract(tmp_path: Path) -> None:
    from ui.blind_decode import normalize_label_key
    from ui.blind_listen import _label_config, _load_label_pack
    from research.emotion_taxonomy import build_phase1_label_config, build_phase2_label_config

    public, key = build_manifests(corpus(), 4)
    for item in public["groups"]:
        for field in ("video",):
            path = tmp_path / item[field]
            path.parent.mkdir(parents=True, exist_ok=True)
            if field == "audio":
                sf.write(path, np.zeros(1600), 16000)
            else:
                path.touch()
    pack = _load_label_pack(tmp_path, "", public)
    assert pack is not None and pack.mode == "label" and len(pack.groups) == 45
    assert [c["id"] for c in pack.label_config["choices"]] == list(
        c["id"] for c in build_phase1_label_config()["choices"]
    )
    assert pack.groups[0].hidden_text["orig"]
    assert pack.groups[0].target_window["start_s"] == pytest.approx(1.7, abs=0.001)
    assert _label_config(build_phase2_label_config())["choices"][2]["id"] == "false_alarm"
    normalized = normalize_label_key(key)
    assert normalized.decode_mode == "gold" and len(normalized.items) == 45
    assert all(item["bucket"] and item["show"] and item["meta"]["acoustics"]
               for item in normalized.items.values())


def test_joint_balancing_controls_and_real_speaker_cap() -> None:
    rows = corpus()
    assignments = (("survivor_dev", "Survivor", "dev", 13),
                   ("survivor_eval", "Survivor", "eval", 10),
                   ("race", "Amazing Race", "eval", 9),
                   ("death_note", "Death Note", "eval", 5),
                   ("superman", "Superman Doomsday", "eval", 3))
    offset = 0
    for family, show, split, count in assignments:
        for item in rows[offset:offset + count]:
            item.update(family=family, show=show, split=split)
        offset += count
    # The same named person across different episodes still consumes one shared cap.
    for item in rows[-3:]:
        item["speaker_identity"] = "name:recurring"
    with pytest.raises(InfeasibleSelection):
        # Superman has only three candidates and one real speaker, capped at two.
        # Balance may move one clip elsewhere, but two Superman controls still fit,
        # so instead force ALL hard controls to the same identity.
        invalid = copy.deepcopy(rows)
        for item in invalid:
            item["speaker_identity"] = "name:one"
        select_clips(invalid, 1)
    rows[-1]["speaker_identity"] = "name:other"
    selected = select_clips(rows, 1)
    assert Counter(r["family"] for r in selected) == Counter(
        {family: count for family, _, _, count in assignments}
    )
    assert selection_summary(selected, rows, 1)["controls_by_show"] == {
        "Survivor": 6, "Amazing Race": 7, "Death Note": 5, "Superman Doomsday": 3,
    }


def test_no_leak_file_symlink_rejection(tmp_path: Path) -> None:
    public, _ = build_manifests(corpus(), 4)
    for item in public["groups"]:
        for field in ("video",):
            path = tmp_path / item[field]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic")
    verify_no_leaks(public, tmp_path)
    path = tmp_path / public["groups"][0]["video"]
    path.unlink()
    path.symlink_to(tmp_path / public["groups"][1]["video"])
    with pytest.raises(ValueError, match="aliased"):
        verify_no_leaks(public, tmp_path)


def test_sample_alignment_rounding_and_context_clamp() -> None:
    windows = sample_windows(row(1, start_s=0.1, end_s=0.9, duration_s=1.1))
    assert windows == {"context_samples": [0, 17600], "target_samples": [1600, 14400],
                       "target_window": {"start_s": 0.1, "end_s": 0.9}}
    windows = sample_windows(row(1, start_s=2.00008, end_s=3.00008))
    assert windows["target_samples"] == [32001, 48001]
    assert windows["context_samples"] == [4801, 75201]
    assert windows["target_window"] == {"start_s": 1.7, "end_s": 2.7}
    with pytest.raises(ValueError):
        sample_windows(row(1, end_s=11))
    offset = row(1, start_s=0.3, end_s=1.4, duration_s=2,
                 source={"start": 2}, video_start_s=2.2, video_end_s=3.6)
    clipped = sample_windows(offset)
    assert clipped["context_samples"] == [3200, 25600]
    assert clipped["target_window"] == {"start_s": 0.1, "end_s": 1.2}
    with pytest.raises(ValueError, match="presentation bounds"):
        sample_windows({**offset, "end_s": 1.7})


def test_source_pcm_fractional_resampler_phase_not_a_lower_threshold() -> None:
    from scipy.signal import resample_poly

    t = np.arange(4 * 22050) / 22050
    source = np.sin(2 * np.pi * 4100 * t) + 0.3 * np.sin(2 * np.pi * 700 * t)
    full = resample_poly(source, 320, 441)
    frame_start = 7 * 1024
    local = resample_poly(source[frame_start:], 320, 441)
    origin = round(frame_start * 16000 / 22050)
    expected = full[16000:48000]
    actual = local[16000 - origin:48000 - origin]
    assert float(np.corrcoef(actual, expected)[0, 1]) < 0.97
    score, lag = _fractional_pcm_alignment(actual, expected)
    assert score > 0.995 and abs(lag) < 1
    unrelated = np.sin(2 * np.pi * 2300 * np.arange(32000) / 16000)
    assert _fractional_pcm_alignment(unrelated, expected)[0] < 0.97


def test_cpu_only_import_boundary() -> None:
    root = Path(__file__).resolve().parents[1]
    for filename in ("emotion_taxonomy.py", "emotion_bench_build.py"):
        source = (root / "research" / filename).read_text()
        tree = ast.parse(source)
        imported = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                    for alias in node.names]
        imported.extend(node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom))
        assert not any(name.split(".")[0] in {
            "torch", "tensorflow", "onnxruntime", "transformers", "voiceover", "synthesize",
        } for name in imported)
        assert not any(name.endswith("emotion_scout") for name in imported)
        assert "-hwaccel" not in source and "h264_nvenc" not in source


def test_dry_run_never_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    import research.emotion_bench_build as module

    monkeypatch.setattr(module, "discover_episodes", lambda *args: [{"synthetic": True}])
    monkeypatch.setattr(module, "collect_candidates", lambda *args, **kwargs: corpus())
    monkeypatch.setattr(module, "verify_source_audio", lambda item: {"synthetic": True})
    monkeypatch.setattr(module, "video_bounds", lambda *args: {"video_start_s": 0, "video_end_s": 10})
    out = tmp_path / "must-not-exist"
    assert main(["--root", str(tmp_path), "--out", str(out), "--dry-run", "--seed", "4"]) == 0
    assert not out.exists()
    report = json.loads(capsys.readouterr().out)
    assert report["writes"] is False and report["unique"] == 40
    assert report["seed"] == 4 and report["per_episode"] == 100 and report["episodes_per_season"] == 0
    assert all(report[k] >= 0 for k in ("discover_s", "collect_s", "select_s", "verify_s", "render_s"))
    assert report["solver_options"] >= 40 and report["solver_variables"] >= 40
    monkeypatch.setattr(module, "collect_candidates", lambda *args, **kwargs: [])
    assert main(["--out", str(out), "--dry-run"]) == 2
    assert not out.exists()
    assert json.loads(capsys.readouterr().out)["status"] == "infeasible"


def test_cli_real_build_defers_bounds_and_manifests_to_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    import research.emotion_bench_build as module

    monkeypatch.setattr(module, "discover_episodes", lambda *args: [])
    monkeypatch.setattr(module, "collect_candidates", lambda *args, **kwargs: corpus())
    monkeypatch.setattr(module, "verify_source_audio", lambda item: {"mock_audio_verified": True})

    def unexpected_bounds(*args: object) -> None:
        pytest.fail("CLI must not duplicate the writer's real bounds read")

    monkeypatch.setattr(module, "video_bounds", unexpected_bounds)
    calls = []
    monkeypatch.setattr(module, "write_pack", lambda *args, **kwargs: calls.append((args, kwargs)))
    out = tmp_path / "mock_writer_only"
    assert main(["--out", str(out), "--jobs", "1"]) == 0
    assert len(calls) == 1 and not out.exists()
    assert all(row["source_audio_verification"]["mock_audio_verified"] for row in calls[0][0][0])
    assert json.loads(capsys.readouterr().out)["writes"] is True  # Mock writer; no real files.


def test_discovery_deduplicates_prepared_runs_and_reads_schema(tmp_path: Path) -> None:
    media = tmp_path / "original.avi"
    media.touch()
    for run in ("exp_m7_wave5_verify", "STT_listen_2026-12-02_m6"):
        folder = tmp_path / run / "Amazing_Race_S01" / "episode"
        folder.mkdir(parents=True)
        (folder / "subs.en.json").write_text("[]")
        (folder / "source.json").write_text(json.dumps({"media": str(media), "start": 0}))
        sf.write(folder / "audio.wav", np.zeros(16000, dtype=np.int16), 16000, subtype="PCM_16")
    episodes = discover_episodes(tmp_path)
    assert len(episodes) == 1
    assert episodes[0]["split"] == "eval" and episodes[0]["sample_rate"] == 16000
    assert "exp_m7_wave5_verify" in episodes[0]["path"]


def test_real_schema_offsets_sdh_join_and_split_local_baselines(tmp_path: Path) -> None:
    for folder, season in (("STT_Survivor.S47.1080p", 47), ("STT_Season 20", 20)):
        media = tmp_path / f"Survivor.S{season:02}E01.mkv"
        media.touch()
        episode = tmp_path / "Survivor" / folder / media.stem
        episode.mkdir(parents=True)
        subtitles = [{"index": i + 1, "start": 2500 + i * 1200, "end": 3300 + i * 1200,
                      "text": ["Okay." if i == 0 else "Normal dialogue."], "speaker": "S01"}
                     for i in range(4)]
        (episode / "subs.en.json").write_text(json.dumps(subtitles))
        translated = [{**cue, "text": ["Хорошо."]} for cue in subtitles]
        (episode / "subs.ru.json").write_text(json.dumps(translated, ensure_ascii=False))
        (episode / "source.json").write_text(json.dumps({"media": str(media), "start": 2.0}))
        (episode / "subs.source.en.srt").write_text(
            "1\n00:00:02,500 --> 00:00:03,300\n[whispers] Okay.\n", encoding="utf-8",
        )
        signal = np.zeros(6 * 16000)
        for i in range(4):
            lo = int((0.5 + i * 1.2) * 16000)
            signal[lo:lo + 12800] = 0.2 * np.sin(2 * np.pi * 180 * np.arange(12800) / 16000)
        sf.write(episode / "audio.wav", signal, 16000, subtype="PCM_16")
    episodes = discover_episodes(tmp_path)
    assert {ep["split"] for ep in episodes} == {"dev", "eval"}
    candidates = collect_candidates(episodes, 1, per_episode=1, jobs=1)
    parallel = collect_candidates(episodes, 1, per_episode=1, jobs=2)
    assert candidates == parallel
    exact = [cue for cue in candidates if cue["cue"] == 1]
    assert len(exact) == 2
    for cue in exact:
        assert cue["start_s"] == pytest.approx(0.5) and cue["end_s"] == pytest.approx(1.3)
        assert cue["sdh"] == "[whispers]" and cue["text_ru"] == "Хорошо."
        assert cue["baseline"]["pool_size"] == 3
        assert all(cue["episode"] in identifier for identifier in cue["baseline"]["pool_ids"])


def test_jobs_one_and_two_exact_candidate_pool_and_solver_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    import research.emotion_bench_build as module

    monkeypatch.setattr(module, "_collect_task", _synthetic_episode_task)
    episodes = [{"lo": 0, "hi": 20}, {"lo": 20, "hi": 40}]
    one = collect_candidates(episodes, 43, jobs=1)
    two = collect_candidates(episodes, 43, jobs=2)
    assert one == two
    assert [(item["id"], item["bucket"]) for item in select_clips(one, 43)] == [
        (item["id"], item["bucket"]) for item in select_clips(two, 43)
    ]


def test_render_tiny_cpu_media_exact_episode_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert Path(ffmpeg_exe()).is_file()
    media = tmp_path / "source.mp4"
    subprocess.run([
        ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=s=160x120:r=10:d=3",
        "-f", "lavfi", "-i", "sine=frequency=900:duration=3",
        "-c:v", "libx264", "-threads", "1", "-c:a", "aac", "-output_ts_offset", "1", str(media),
    ], check=True)
    # Deliberately DIFFERENT from source track: output must use exact episode audio.
    pcm = (5000 * np.sin(2 * np.pi * 220 * np.arange(32000) / 16000)).astype(np.int16)
    sf.write(tmp_path / "audio.wav", pcm, 16000, subtype="PCM_16")
    item = row(0, start_s=0.20008, end_s=1.20008, duration_s=2,
               source_dir=str(tmp_path), source={"media": str(media), "start": 1.5})
    result = render_clip(item, tmp_path / "clip")
    target, rate = sf.read(result["target"], dtype="int16")
    start, end = result["target_samples"]
    assert rate == 16000 and np.array_equal(target, pcm[start:end])
    context, rate = sf.read(result["context"], dtype="int16")
    assert np.array_equal(context, pcm)
    assert sf.info(result["context"]).subtype == "PCM_16"
    assert all(Path(p).stat().st_size > 0 for p in result["frames"].values())
    import av

    with av.open(result["clip_video"]) as container:
        video = container.streams.video[0]
        assert video.width == 160 and video.height == 120  # no upscale
        assert video.codec_context.format.name == "yuv420p"
        assert container.streams.audio[0].rate == 48000
        assert not container.metadata.get("title")
        samples = np.concatenate([frame.to_ndarray().reshape(-1) for frame in container.decode(audio=0)])
        peak = np.argmax(abs(np.fft.rfft(samples))) * 48000 / len(samples)
        assert peak == pytest.approx(220, abs=2)  # episode WAV, not the source's 900 Hz track
    with av.open(media) as container:
        reference = next(frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)
                         if frame.time >= 1.5)
    with av.open(result["clip_video"]) as container:
        first = next(container.decode(video=0)).to_ndarray(format="rgb24")
    assert np.mean(abs(first.astype(float) - reference.astype(float))) < 5
    with pytest.raises(ValueError, match="does not verify"):
        verify_source_audio(item)
    decoded = subprocess.run([
        ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
        "-seek_timestamp", "1", "-ss", "1.5", "-i", str(media),
        "-t", "2", "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "-",
    ], check=True, capture_output=True).stdout
    sf.write(tmp_path / "audio.wav", np.frombuffer(decoded, dtype="<i2"), 16000, subtype="PCM_16")
    original_open = av.open
    seeks = []

    class SeekSpy:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.container = original_open(*args, **kwargs)

        def __enter__(self) -> SeekSpy:
            return self

        def __exit__(self, *args: object) -> None:
            self.container.close()

        def __getattr__(self, name: str) -> object:
            return getattr(self.container, name)

        def seek(self, *args: object, **kwargs: object) -> object:
            seeks.append(kwargs)
            return self.container.seek(*args, **kwargs)

    monkeypatch.setattr(av, "open", SeekSpy)
    verification = verify_source_audio(item)
    assert verification["matches"][0]["position"] == 0
    assert verification["matches"][0]["pcm_correlation"] > 0.99
    bounds = video_bounds(media)
    assert bounds["video_start_s"] == 1 and bounds["video_end_s"] == 4
    assert seeks and all("stream" not in kwargs for kwargs in seeks)
    assert verification["matches"][0]["decoded_samples"] < 30 * 16000


def test_pack_writer_distinct_repeat_copies_private_clips_and_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import research.emotion_bench_build as module

    def fake_render(item: dict[str, object], directory: Path) -> dict[str, object]:
        directory.mkdir(parents=True)
        for name in ("clip.mp4", "clip_context.wav", "clip_target.wav",
                     "frame_start.jpg", "frame_mid.jpg", "frame_end.jpg"):
            (directory / name).write_bytes(item["id"].encode())
        return sample_windows(item)

    monkeypatch.setattr(module, "render_clip", fake_render)
    bounds_calls = []

    def fake_bounds(media: str) -> dict[str, object]:
        bounds_calls.append(media)
        return {"video_start_s": 0, "video_end_s": 10}

    monkeypatch.setattr(module, "video_bounds", fake_bounds)
    out = tmp_path / "pack"
    write_pack(corpus(), out, 4)
    assert bounds_calls == ["/private/media.mkv"]
    verify_no_leaks(json.loads((out / "blind_pack.json").read_text()), out)
    clips = json.loads((out / "clips.json").read_text())["clips"]
    assert len(clips) == 40
    for item in clips:
        assert Path(item["context"]).is_file() and Path(item["target"]).is_file()
        assert Path(item["clip_video"]).is_file()
        assert all(Path(path).is_file() for path in item["frames"].values())
        assert ".partial-" not in json.dumps(item)
    key = json.loads((out / "key.json").read_text())
    for gid, item in key["items"].items():
        if "repeat_of" in item:
            left = out / "media" / gid / "clip.mp4"
            right = out / "media" / item["repeat_of"] / "clip.mp4"
            assert left.read_bytes() == right.read_bytes()
            assert left.stat().st_ino != right.stat().st_ino
    launcher = out / "listen.sh"
    assert launcher.stat().st_mode & 0o111
    assert " --port 7880" in launcher.read_text() and "\ncd /" in launcher.read_text()
    help_result = subprocess.run([str(launcher), "--help"], cwd=tmp_path,
                                 check=True, capture_output=True, text=True)
    assert "pack_dir" in help_result.stdout and "--port" in help_result.stdout
    with pytest.raises(FileExistsError):
        write_pack(corpus(), out, 4)


def test_bisect_sdh_join_nested_overlapping_and_original_order() -> None:
    from research.emotion_bench_build import _sdh_descriptions

    subtitles = [{"start": 5000, "end": 6000}, {"start": 10000, "end": 11000}]
    sdh = [
        {"start_s": 0, "end_s": 20, "text": "[sighs] spoken"},
        {"start_s": 7, "end_s": 8, "text": "[noise]"},
        {"start_s": 5.5, "end_s": 6.5, "text": "[laughs]"},
        {"start_s": 4.9, "end_s": 5.1, "text": "(whispers softly)"},
        {"start_s": 4, "end_s": 5, "text": "[excluded exact edge]"},
        {"start_s": 6, "end_s": 7, "text": "[excluded other edge]"},
    ]
    assert _sdh_descriptions(subtitles, [0, 1], sdh) == {
        0: "[sighs] [laughs] (whispers softly)", 1: "[sighs]",
    }
    assert _sdh_descriptions(subtitles, [0], []) == {0: ""}


def test_discovery_stratified_seeded_sampling_not_first_n(tmp_path: Path) -> None:
    season = tmp_path / "Survivor" / "STT_Survivor.S47.1080p"
    for i in range(1, 9):
        media = tmp_path / f"Survivor.S47E{i:02}.mkv"
        media.touch()
        episode = season / media.stem
        episode.mkdir(parents=True)
        (episode / "subs.en.json").write_text("[]")
        (episode / "source.json").write_text(json.dumps({"media": str(media)}))
        sf.write(episode / "audio.wav", np.zeros(100, dtype=np.int16), 16000, subtype="PCM_16")
    assert len(discover_episodes(tmp_path)) == 8
    sampled = discover_episodes(tmp_path, 2, 7)
    assert sampled == discover_episodes(tmp_path, 2, 7)
    names = [Path(ep["episode"]).stem for ep in sampled]
    assert any(int(name[-2:]) > 4 for name in names)
    assert len({tuple(ep["episode"] for ep in discover_episodes(tmp_path, 2, seed))
                for seed in range(20)}) > 1


@pytest.mark.parametrize("tag", ["00:00:03.000000000", None])
def test_video_bounds_nonzero_start_and_shorter_than_container(
    tag: str | None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import av

    stream = SimpleNamespace(start_time=2000, time_base=0.001, duration=None,
                             metadata={"DURATION": tag} if tag else {})
    seeks = []

    class Container:
        streams = SimpleNamespace(video=[stream])
        duration = 40 * av.time_base

        def __enter__(self) -> Container:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def seek(self, position: int, **kwargs: object) -> None:
            seeks.append(position)

        def demux(self, *args: object) -> list:
            return ([SimpleNamespace(pts=4900, duration=100, time_base=0.001)]
                    if seeks[-1] <= 4900000 else [])

    monkeypatch.setattr(av, "open", lambda *args: Container())
    bounds = video_bounds("mock.mkv")
    assert bounds["video_start_s"] == 2 and bounds["video_end_s"] == 5
    if tag is None:
        assert len(seeks) > 1 and bounds["video_bound_evidence"] == "tail_packet_timestamps"
    else:
        assert not seeks


@pytest.mark.parametrize("recover", [True, False])
def test_video_bounds_retries_failed_tail_seek_or_propagates_at_zero(
    monkeypatch: pytest.MonkeyPatch, recover: bool,
) -> None:
    import av

    stream = SimpleNamespace(start_time=0, time_base=0.001, duration=None, metadata={})
    seeks = []

    class Container:
        streams = SimpleNamespace(video=[stream])
        duration = 40 * av.time_base

        def __enter__(self) -> Container:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def seek(self, position: int, **kwargs: object) -> None:
            seeks.append(position)
            if not recover or position > 4 * av.time_base:
                raise av.error.InvalidDataError(22, "mock seek past video end")

        def demux(self, *args: object) -> list:
            return [SimpleNamespace(pts=4900, duration=100, time_base=0.001)]

    monkeypatch.setattr(av, "open", lambda *args: Container())
    if recover:
        assert video_bounds("mock.mkv")["video_end_s"] == 5
    else:
        with pytest.raises(av.error.InvalidDataError, match="mock seek past video end"):
            video_bounds("mock.mkv")
    assert len(seeks) > 1 and seeks[-1] == 0


def _mock_source_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lag: int = 0, decoded_samples: int = 32000,
    streams: int = 1, unrelated_signal: bool = False,
) -> dict:
    import av
    import research.emotion_bench_build as module

    expected = np.random.default_rng(43).normal(0, 0.1, 32000).astype(np.float32)
    actual = np.zeros_like(expected)
    if lag >= 0:
        actual[lag:] = expected[:len(expected) - lag]
    else:
        actual[:lag] = expected[-lag:]
    if unrelated_signal:
        actual = np.random.default_rng(95).normal(0, 0.1, len(actual)).astype(np.float32)
    actual = actual[:decoded_samples]
    sf.write(tmp_path / "audio.wav", expected, 16000, subtype="PCM_16")
    track = SimpleNamespace(index=1, metadata={"language": "en-US"},
                            codec_context=SimpleNamespace(name="pcm", sample_rate=16000))
    tracks = [track] * streams

    class Container:
        streams = SimpleNamespace(audio=tracks)

        def __enter__(self) -> Container:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def seek(self, *args: object, **kwargs: object) -> None:
            pass

        def decode(self, *args: object) -> list:
            return [SimpleNamespace(time=0)]

    class Resampler:
        def resample(self, frame: object) -> list:
            return [] if frame is None else [
                SimpleNamespace(samples=len(actual), to_ndarray=lambda: actual.reshape(1, -1)),
            ]

    monkeypatch.setattr(av, "open", lambda *args: Container())
    monkeypatch.setattr(av, "AudioResampler", lambda **kwargs: Resampler())
    monkeypatch.setattr(module, "video_bounds", lambda *args: {"video_start_s": 0, "video_end_s": 2})
    return row(0, start_s=0.1, end_s=1.9, duration_s=2, source_dir=str(tmp_path),
               source={"media": "mock.mkv", "audio_stream": None})


@pytest.mark.parametrize("lag", [-8000, -161, -160, 0, 160, 161, 8000])
def test_source_audio_null_stream_language_normalization_exact_signed_lag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lag: int,
) -> None:
    item = _mock_source_audio(tmp_path, monkeypatch, lag)
    if abs(lag) <= 160:
        check = verify_source_audio(item)
        assert check["matches"][0]["lag_samples"] == lag
        assert "drift_samples" in check["matches"][0]
    else:
        with pytest.raises(ValueError, match=rf"'lag_samples': {lag}\b"):
            verify_source_audio(item)


@pytest.mark.parametrize("lag", [-161, 161])
def test_source_audio_delay_diagnostic_states_exact_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lag: int,
) -> None:
    item = _mock_source_audio(tmp_path, monkeypatch, lag)
    with pytest.raises(ValueError) as caught:
        verify_source_audio(item)
    message = str(caught.value)
    assert "allowed absolute lag <=160 samples / 10 ms" in message
    assert "'failure_reasons': ['excessive_delay']" in message
    assert f"'lag_samples': {lag}" in message


def test_source_audio_poor_correlation_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = _mock_source_audio(tmp_path, monkeypatch, unrelated_signal=True)
    with pytest.raises(ValueError) as caught:
        verify_source_audio(item)
    message = str(caught.value)
    assert "poor_correlation" in message and "required correlation >=0.97" in message
    assert "'lag_samples':" in message


@pytest.mark.parametrize("samples", [15999, 16000])
def test_source_probe_needs_half_requested_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, samples: int,
) -> None:
    item = _mock_source_audio(tmp_path, monkeypatch, decoded_samples=samples)
    if samples < 16000:
        with pytest.raises(ValueError, match="insufficient_data"):
            verify_source_audio(item)
    else:
        assert verify_source_audio(item)["matches"][0]["samples"] == samples


def test_source_verification_preserves_ambiguous_matches_and_recorded_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = _mock_source_audio(tmp_path, monkeypatch, streams=2)
    assert len(verify_source_audio(item)["matches"]) == 2
    item["source"]["audio_stream"] = 1
    assert [match["position"] for match in verify_source_audio(item)["matches"]] == [1]


def test_atomic_failure_cleanup_preserves_existing_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import research.emotion_bench_build as module

    monkeypatch.setattr(module, "video_bounds", lambda *args: {"video_start_s": 0, "video_end_s": 10})
    out = tmp_path / "pack"
    unrelated = tmp_path / ".pack.partial-unrelated"
    unrelated.mkdir()
    (unrelated / "keep").write_text("keep")
    seen = []

    def fail_render(item: dict, directory: Path) -> None:
        seen.append(directory)
        directory.mkdir(parents=True)
        (directory / "clip.mp4").write_bytes(b"partial")
        assert item["clip_windows"] == sample_windows(item)
        raise OSError("mock render failure")

    monkeypatch.setattr(module, "render_clip", fail_render)
    with pytest.raises(OSError, match="mock render failure"):
        write_pack(corpus(), out, 1)
    assert seen and not out.exists()
    assert not out.with_name(f".pack.partial-{os.getpid()}").exists()
    assert (unrelated / "keep").read_text() == "keep"
    out.mkdir()
    (out / "keep").write_text("existing")
    with pytest.raises(FileExistsError):
        write_pack(corpus(), out, 1)
    assert (out / "keep").read_text() == "existing"


def test_mocked_render_discover_decode_reviewed_gold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import research.emotion_bench_build as module
    from ui.blind_decode import decode_pack
    from ui.blind_listen import discover

    media = tmp_path / "bounded_source.mp4"
    subprocess.run([
        ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=black:s=32x32:r=10:d=5.5",
        "-c:v", "libx264", "-threads", "1", "-output_ts_offset", "0.8", str(media),
    ], check=True)
    rendered_windows = {}

    def fake_render(item: dict, directory: Path) -> dict:
        assert item["clip_windows"] == sample_windows(item)
        rendered_windows[item["id"]] = copy.deepcopy(item["clip_windows"])
        directory.mkdir(parents=True)
        for name in ("clip.mp4", "clip_context.wav", "clip_target.wav",
                     "frame_start.jpg", "frame_mid.jpg", "frame_end.jpg"):
            (directory / name).write_bytes(b"mock media")
        return item["clip_windows"]

    monkeypatch.setattr(module, "render_clip", fake_render)
    out = tmp_path / "pack"
    selected = corpus()
    for index, item in enumerate(selected):
        start = 1.0 + index / 10
        item.update(start_s=start, end_s=start + 0.8, source={"media": str(media), "start": 0})
    write_pack(selected, out, 43, episodes_per_season=2, per_episode=37)
    collection = discover(out)
    assert len(collection.packs) == 1
    pack = collection.packs[0]
    assert len(pack.groups) == 45 and all(group.video and not group.audio for group in pack.groups)
    key = json.loads((out / "key.json").read_text())
    public = json.loads((out / "blind_pack.json").read_text())
    assert len(rendered_windows) == 40
    assert len({tuple(window["target_window"].values()) for window in rendered_windows.values()}) > 1
    for entity in public["groups"]:
        item = key["items"][entity["id"]]
        windows = rendered_windows[item["name"]]
        assert entity["target_window"] == windows["target_window"]
        assert windows["context_samples"][0] >= round(0.8 * 16000)
        assert windows["context_samples"][1] <= round(6.3 * 16000)
    assert any(window["context_samples"][0] == round(0.8 * 16000) for window in rendered_windows.values())
    assert any(window["context_samples"][1] == round(6.3 * 16000) for window in rendered_windows.values())
    assert (key["seed"], key["episodes_per_season"], key["per_episode"]) == (43, 2, 37)
    ratings = {"groups": {
        group.id: {"core": "anger", "alt": "fear", "intensity": 2, "delivery": ["tense"],
                   "listened": True, "plays": 1, "text_shown": False, "note": "Mock review"}
        for group in pack.groups
    }}
    results = decode_pack(pack, ratings, out)
    gold = json.loads((out / "gold.json").read_text())
    assert results["progress"]["done"] == 45
    assert len(gold["items"]) == 40 and sum(len(item["repeats"]) for item in gold["items"]) == 5
    for item in gold["items"]:
        assert item["complete"] and item["core"] == "anger" and item["intensity"] == 2
        assert item["alt"] == "fear" and item["delivery"] == ["tense"]
        assert item["meta"]["cue"] is not None and item["meta"]["acoustics"]
        assert item["meta"]["source"]["media"] == str(media)
        corresponding = next(group for group in pack.groups if group.id == item["group"])
        assert item["meta"]["clip_windows"] == rendered_windows[item["name"]]
        assert item["meta"]["clip_windows"]["target_window"] == pytest.approx(
            corresponding.target_window, abs=0.001)
    verify_no_leaks(json.loads((out / "blind_pack.json").read_text()), out, key=key)


@pytest.mark.parametrize("kind", ["os", "av"])
def test_cli_reports_read_and_pyav_failures_cleanly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, kind: str,
) -> None:
    import av
    import research.emotion_bench_build as module

    def fail_discovery(*args: object) -> None:
        if kind == "os":
            raise OSError("mock inaccessible source")
        raise av.error.InvalidDataError(22, "mock bad container")

    monkeypatch.setattr(module, "discover_episodes", fail_discovery)
    assert main(["--dry-run", "--jobs", "1"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["writes"] is False and "mock" in report["reason"]
