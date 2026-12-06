"""stt.gender_resolve: ``gender_by_voice`` lines that keep their speaker's voice, take a known lead's, or stay with
the donor twin; the switch and its guards; the shared print cache and the GPU lifecycle.

CPU only: synthetic tones in a 16 kHz ``audio.wav`` and the spectral stand-in of ``tests.test_voice_split`` for the
voice-print model (each tone in a band of its own is one "voice")."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import soundfile as sf

from stt import dub
from stt.gender_resolve import (FALLBACK, OWN_RETAIN, REASSIGN, REPORT_FILE, GenderResolver, resolve_enabled,
                                resolve_flip)
from stt.line_prints import LinePrintCache
from tests.test_voice_split import SpectralEmbedder, _tone, make_episode

# ------------------------------------------------------------------------------------------------- the decision


def _cand(speaker: str, cos: float, scene: bool = False, person: str | None = None,
          reassignable: bool = True) -> dict[str, Any]:
    return {"speaker": speaker, "person": person or speaker, "cos": cos, "in_scene_90s": scene,
            "reassignable": reassignable}


def test_a_false_flip_keeps_the_speakers_own_voice() -> None:
    decision = resolve_flip(0.62, [_cand("S01", 0.40), _cand("S02", 0.30)], 1.2, own_real=True)
    assert decision.case == OWN_RETAIN and decision.own_cos == 0.62 and decision.top_other_cos == 0.40
    assert resolve_flip(0.45, [], 0.5, own_real=True).case == OWN_RETAIN  # the edges count, nobody else to compare
    assert resolve_flip(0.44, [], 2.0, own_real=True).case == FALLBACK  # too unlike its own speaker
    assert resolve_flip(0.62, [_cand("S01", 0.53)], 2.0, own_real=True).case == FALLBACK  # margin 0.09 < 0.10
    assert resolve_flip(0.62, [], 0.4, own_real=True).case == FALLBACK  # too short
    no_voice = resolve_flip(0.90, [], 2.0, own_real=False)  # a donor / stand-in / generic speaker: nothing to keep
    assert no_voice.case == FALLBACK and no_voice.why == "the speaker has no real voice"


def test_the_scene_bonus_never_hides_a_closer_person_from_the_false_flip_check() -> None:
    # S01's plain cosine 0.55 is within 0.10 of the own 0.62; S02 in the scene scores higher but is less alike
    decision = resolve_flip(0.62, [_cand("S01", 0.55), _cand("S02", 0.50, scene=True)], 2.0, own_real=True)
    assert decision.case == FALLBACK and decision.top_other_cos == 0.55
    assert resolve_flip(0.62, [_cand("S02", 0.50, scene=True)], 2.0, own_real=True).case == OWN_RETAIN
    # Same person under two SIDs: scene bonus on the lower-cos SID must NOT hide the higher-cos SID's plain cosine!
    same_person = [_cand("S01", 0.53, scene=False, person="jeff"), _cand("S07", 0.50, scene=True, person="jeff")]
    blocked = resolve_flip(0.62, same_person, 2.0, own_real=True)
    assert blocked.case == FALLBACK and blocked.top_other_cos == pytest.approx(0.53)


def test_non_real_competitors_and_distorted_lines_are_guarded() -> None:
    # A cameo without a real voice blocks own_retain when within 0.10 margin
    cameo = _cand("S09", 0.62, reassignable=False)
    real_lead = _cand("S01", 0.40, reassignable=True)
    assert resolve_flip(0.60, [cameo, real_lead], 2.0, own_real=True).case == FALLBACK
    # A cameo without a real voice blocks reassign both as #1 and as a close #2 competitor
    assert resolve_flip(0.10, [_cand("S09", 0.85, reassignable=False)], 2.0, own_real=True).case == FALLBACK
    close_cameo = [_cand("S01", 0.80, reassignable=True), _cand("S09", 0.74, reassignable=False)]
    assert resolve_flip(0.10, close_cameo, 2.0, own_real=True).case == FALLBACK
    # Distorted target line: never reassigned to another lead, though own_retain still works
    assert resolve_flip(0.10, [_cand("S01", 0.85)], 2.0, own_real=True, distorted=True).case == FALLBACK
    assert resolve_flip(0.85, [_cand("S01", 0.20)], 2.0, own_real=True, distorted=True).case == OWN_RETAIN


def test_a_known_lead_takes_the_line_only_on_strict_evidence() -> None:
    lead = resolve_flip(0.20, [_cand("S01", 0.686, scene=True), _cand("S02", 0.40)], 1.0, own_real=True)
    assert lead.case == REASSIGN and lead.best is not None and lead.best["speaker"] == "S01"
    assert lead.best_score == pytest.approx(0.726) and lead.second_score == pytest.approx(0.40)
    assert resolve_flip(0.20, [_cand("S01", 0.686)], 1.0, own_real=True).case == FALLBACK  # no bonus: 0.686 < 0.72
    short = resolve_flip(0.20, [_cand("S01", 0.90)], 0.79, own_real=True)
    assert short.case == FALLBACK and short.why.startswith("too short")
    alike = resolve_flip(0.20, [_cand("S01", 0.80), _cand("S02", 0.73)], 2.0, own_real=True)  # margin 0.07
    assert alike.case == FALLBACK and alike.why.startswith("two leads alike")
    own_close = resolve_flip(0.75, [_cand("S01", 0.80)], 2.0, own_real=False)  # 0.05 ahead of its own speaker
    assert own_close.case == FALLBACK and own_close.why.startswith("almost as like its own speaker")
    assert resolve_flip(None, [_cand("S01", 0.80)], 2.0, own_real=False).case == REASSIGN  # no own print: no guard


def test_two_speaker_ids_of_one_person_are_one_lead() -> None:
    # Jeff in two clusters: one person, not "two leads alike"; the better of his clusters counts
    jeff = [_cand("S01", 0.80, person="jeff"), _cand("S07", 0.78, person="jeff"), _cand("S02", 0.30)]
    decision = resolve_flip(0.10, jeff, 2.0, own_real=True)
    assert decision.case == REASSIGN and decision.best is not None and decision.best["speaker"] == "S01"
    assert decision.second_score == pytest.approx(0.30)
    split = [_cand("S01", 0.80, person="jeff"), _cand("S07", 0.78, person="other")]
    assert resolve_flip(0.10, split, 2.0, own_real=True).case == FALLBACK


def test_uncertain_lines_and_cameos_fall_back() -> None:
    assert resolve_flip(0.30, [_cand("S01", 0.50), _cand("S02", 0.45)], 2.0, own_real=True).case == FALLBACK
    assert resolve_flip(None, [], 2.0, own_real=True).case == FALLBACK
    assert resolve_flip(0.30, [{"speaker": "S01", "cos": float("nan")}], 2.0, own_real=True).case == FALLBACK


# ------------------------------------------------------------------------------------------------- the switch


def _config(flag: Any = True, **extra: Any) -> dict[str, Any]:
    return {"voiceover": {"engines": {"f5": {"resolve_gender_by_voice": flag}}}, **extra}


def test_resolve_is_opt_in_and_never_for_anime_or_kept_identities() -> None:
    assert resolve_enabled({}) is False and resolve_enabled(None) is False
    assert resolve_enabled(_config(False)) is False and resolve_enabled(_config(None)) is False
    assert resolve_enabled(_config()) is True
    assert resolve_enabled(_config(show={"cast_kind": "survivor", "source_lang": "en"})) is True
    assert resolve_enabled(_config(show={"cast_kind": "anime"})) is False
    assert resolve_enabled(_config(show={"source_lang": "ja"})) is False
    assert resolve_enabled(_config(show={"source_lang": "JA"})) is False
    assert resolve_enabled(_config(voice_bank={"merge_identities": False})) is False
    assert resolve_enabled(_config(show={"merge_identities": False})) is False
    assert resolve_enabled(_config(line_gender={"override": False})) is False
    assert resolve_enabled(_config(line_gender=False)) is False
    assert resolve_enabled(_config(line_gender={"enabled": False})) is False
    assert resolve_enabled(_config(line_gender={"voice_override": 0})) is False
    assert resolve_enabled(_config(line_gender={"override": True}, voice_bank={"merge_identities": True})) is True
    repo = json.loads((Path(__file__).resolve().parents[1] / "stt_config.json").read_text(encoding="utf-8"))
    assert repo["voiceover"]["engines"]["f5"]["resolve_gender_by_voice"] is False and not resolve_enabled(repo)


def test_validate_config_checks_resolve_gender_by_voice() -> None:
    from stt.config import validate_config

    validate_config(_config(None))
    validate_config(_config(True))
    with pytest.raises(ValueError, match="resolve_gender_by_voice must be true or false"):
        validate_config(_config("yes"))
    for group in ("presets", "shows"):
        with pytest.raises(ValueError, match=rf"{group}\.x: voiceover.engines.f5.resolve_gender_by_voice"):
            validate_config({group: {"x": {"settings": _config(1)}}})


# ------------------------------------------------------------------------------------------------- an episode


CARDS = [{"id": "S01", "name": "Jeff", "gender": "male"}, {"id": "S02", "name": "Amy", "gender": "female"},
         {"id": "S03", "name": "Kim", "gender": "female"}, {"id": "S04", "name": "Dee", "gender": "female"},
         {"id": "S05", "name": "Max", "gender": "male"}, {"id": "S06", "name": None, "gender": "unknown"}]
TONES = {"S01": 750.0, "S02": 2250.0, "S03": 1250.0, "S04": 3750.0, "S05": 5250.0, "S06": 7750.0}
LINES = [(sid, 10.0 * k + 3.0 * j, 2.0, TONES[sid]) for k, sid in enumerate(TONES) for j in range(3)]  # 1-18
LINES += [("S03", 70.0, 2.0, 1250.0),  # 19: Kim heard as a man, but it is her voice: own_retain
          ("S04", 75.0, 2.0, 750.0),  # 20: Dee's cluster, Jeff's voice: reassign
          ("S05", 80.0, 2.0, 6750.0),  # 21: Max's cluster, a woman nobody knows: fallback (a donor twin)
          ("S03", 85.0, 2.0, 1250.0),  # 22: gender changed by hand: never touched
          ("S03", 90.0, 0.3, 1250.0)]  # 23: too short for a print: fallback
FLIPS = {19: "male", 20: "male", 21: "female", 23: "male"}


def _voices() -> dict[str, dict[str, Any]]:
    return {c["id"]: {"voice": f"/clips/{c['name']}.wav#1", "kind": "bank", "source_id": c["name"],
                      "gender": c["gender"]} for c in CARDS if c["name"]}


def _episode(folder: Path, lines: list[Any] | None = None, flips: dict[int, str] | None = None) -> Path:
    make_episode(folder, lines or LINES, CARDS)
    flips = FLIPS if flips is None else flips
    for name in ("subs.en.json", "subs.ru.json"):
        rows = json.loads((folder / name).read_text(encoding="utf-8"))
        for row in rows:
            if row["index"] in flips:
                row["gender_by_voice"] = {"p_female": 0.05 if flips[row["index"]] == "male" else 0.95,
                                          "speaker_gender": row["gender"]}
                row["gender"] = flips[row["index"]]
            if row["index"] == 22:
                row.update(gender="male", gender_changed=True)
        (folder / name).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return folder


def _resolver(folder: Path, embedder: Any = None, sha: str = "w1") -> GenderResolver:
    return GenderResolver(folder, device="cpu", embedder=embedder or SpectralEmbedder(), weights_sha256=sha)


def _run(folder: Path, embedder: Any = None, sha: str = "w1", **kwargs: Any) -> list[dict[str, Any]]:
    resolver = _resolver(folder, embedder, sha)
    try:
        return resolver.run(_voices(), **kwargs).rows
    finally:
        resolver.close()


def test_an_episode_gets_the_three_cases(tmp_path: Path) -> None:
    folder = _episode(tmp_path / "e")
    rows = {r["start"]: r for r in _run(folder)}
    assert rows[70_000] == {"start": 70_000, "end": 72_000, "voice": "/clips/Kim.wav#1", "kind": "own_retain",
                            "own_kind": "bank", "source_id": "Kim", "gender": "female", "speaker": "S03",
                            "reason": "gender_by_voice_own_retain"}
    assert rows[75_000] == {"start": 75_000, "end": 77_000, "voice": "/clips/Jeff.wav#1", "kind": "reassign",
                            "source_id": "Jeff", "gender": "male", "speaker": "S04",
                            "reason": "gender_by_voice_hero_reclaim", "hero_speaker": "S01"}
    assert set(rows) == {70_000, 75_000}  # the unknown woman, the hand-changed and the too short line: no row
    report = json.loads((folder / REPORT_FILE).read_text(encoding="utf-8"))
    from stt.acoustic import cues_fingerprint

    en = json.loads((folder / "subs.en.json").read_text(encoding="utf-8"))
    assert report["version"] == "v1" and report["cues_sha1"] == cues_fingerprint(en)
    assert report["summary"]["eligible"] == 4 and report["summary"]["own_retain"] == 1
    assert report["summary"]["reassign"] == 1 and report["summary"]["fallback"] == 2
    by_index = {c["index"]: c for c in report["cues"]}
    assert by_index[19]["case"] == "own_retain" and by_index[19]["own_cos"] > 0.9
    assert by_index[20]["candidates"][0]["speaker"] == "S01" and by_index[20]["hero_speaker"] == "S01"
    assert by_index[21]["case"] == "fallback" and by_index[23]["why"] == "no print of the line"
    assert 22 not in by_index


def test_hand_made_changes_are_never_touched(tmp_path: Path) -> None:
    folder = _episode(tmp_path / "e")
    (folder / "corrections.json").write_text(json.dumps({"20": {"speaker": "S04"}}), encoding="utf-8")
    resolver = _resolver(folder)
    assert 20 in resolver.corrected and all(r["index"] != 20 for r in resolver.eligible())
    resolver.corrected.add(19)  # even a line still marked gender_by_voice: a person's word is final
    rows = resolver.run(_voices()).rows
    resolver.close()
    assert rows == []
    report = json.loads((folder / REPORT_FILE).read_text(encoding="utf-8"))
    assert {c["index"] for c in report["cues"]} == {21, 23}


def test_a_retimed_line_keeps_its_audio_and_gets_its_new_key(tmp_path: Path) -> None:
    folder = _episode(tmp_path / "e")
    (folder / "corrections.json").write_text(json.dumps({"19": {"start": 69_500, "end": 72_300}}), encoding="utf-8")
    rows = {r["speaker"]: r for r in _run(folder)}
    assert (rows["S03"]["start"], rows["S03"]["end"]) == (69_500, 72_300)  # dub.cue_key of the corrected line
    report = json.loads((folder / REPORT_FILE).read_text(encoding="utf-8"))
    item = next(c for c in report["cues"] if c["index"] == 19)
    assert item["audio_span"] == [70_000, 72_000] and item["case"] == "own_retain"  # cut at the subs.en.json times


def test_split_rows_keep_their_lines(tmp_path: Path) -> None:
    folder = _episode(tmp_path / "e")
    rows = _run(folder, claimed={(70_000, 72_000)})
    assert [r["start"] for r in rows] == [75_000]


def test_nothing_is_loaded_without_a_flipped_line(tmp_path: Path) -> None:
    folder = _episode(tmp_path / "e", flips={})
    model = mock.Mock(side_effect=AssertionError("no model"))
    with mock.patch("stt.voice_audit.read_mono_16k", side_effect=AssertionError("no audio")), \
            mock.patch("stt.voice_audit.model_sha256", side_effect=AssertionError("no weights hash")), \
            mock.patch("stt.voice_audit.LazyEmbedder", side_effect=AssertionError("no model")):
        resolver = GenderResolver(folder, device="cpu", embedder=model)
        assert resolver.run(_voices()).rows == []
        resolver.close()
    assert model.call_count == 0 and not list(folder.glob("line_prints.*"))
    assert json.loads((folder / REPORT_FILE).read_text(encoding="utf-8"))["summary"]["eligible"] == 0


def test_only_the_needed_lines_are_embedded_and_the_audit_cache_is_shared(tmp_path: Path) -> None:
    folder = _episode(tmp_path / "e")
    first = SpectralEmbedder()
    rows = _run(folder, first)
    cache = LinePrintCache.open(folder, "audit.resnet293-ft", audio_path=folder / "audio.wav", model_sha256="w1",
                                max_s=6.0, min_s=0.5)
    spans = set(cache._prints)
    unneeded = {(int(a * 1000), int((a + d) * 1000)) for sid, a, d, _ in LINES if sid == "S06"}
    assert len(spans) == 3 + 15 and not spans & unneeded  # 3 flipped lines + 3 lines of 5 speakers, not S06's
    assert (85_000, 87_000) not in spans and first.calls == len(spans)
    assert [p.name for p in folder.glob("line_prints.*")] == ["line_prints.audit.resnet293-ft.npz"]

    again = SpectralEmbedder()  # the same weights: every print from the cache
    assert _run(folder, again) == rows and again.calls == 0
    other = SpectralEmbedder()  # other weights under the same key: everything is embedded again
    assert _run(folder, other, sha="w2") == rows and other.calls == len(spans)


def _gender_cache(folder: Path, sha: str, bucket_s: float | None, spans: list[tuple[int, int]]) -> None:
    cache = LinePrintCache.open(folder, "gender.resnet293-ft", audio_path=folder / "audio.wav", model_sha256=sha,
                                max_s=6.0, min_s=0.5, bucket_s=bucket_s)
    jeff = SpectralEmbedder()(_tone(2.0, 750.0))
    for span in spans:
        cache.put(span[0], span[1], jeff)  # all "Jeff": a wrong print would turn Kim's line into his
    cache.save()


def test_prints_of_other_weights_or_crops_are_never_read(tmp_path: Path) -> None:
    flipped = [(70_000, 72_000), (75_000, 77_000), (80_000, 82_000)]
    for name, sha, bucket in (("weights", "resnet293-gender", None), ("bucketed", "w1", 0.25)):
        folder = _episode(tmp_path / name)
        _gender_cache(folder, sha, bucket, flipped)
        (folder / "line_prints.pyannote.npz").write_bytes(b"not even an npz")
        embedder = SpectralEmbedder()
        rows = {r["start"]: r["kind"] for r in _run(folder, embedder)}
        assert rows == {70_000: "own_retain", 75_000: "reassign"} and embedder.calls == 18, name


def test_review_edge_cases_non_real_competitor_unknown_gender_partial_and_collisions(tmp_path: Path) -> None:
    # 1. Episode-level non-real female competitor (no entry in voices) blocks false own_retain
    lines = [*LINES[:18], ("S07", 55.0, 2.0, 1250.0), ("S07", 58.0, 2.0, 1250.0), ("S03", 70.0, 2.0, 1250.0)]
    cards = [*CARDS, {"id": "S07", "name": None, "gender": "male"}]  # male cameo with exact same tone as S03!
    folder = tmp_path / "cameo_block"
    make_episode(folder, lines, cards)
    _episode_flip(folder, {21: "male"})
    rows = _run(folder)
    assert rows == []  # S07 (no real voice) sits at cos ~1.0 -> blocks Kim's own_retain AND cannot be reassigned to

    # 2. "unknown" in real[sid]["gender"] falls through to mark["speaker_gender"] for own_retain voice_gender
    folder_u = _episode(tmp_path / "unknown_real")
    voices_u = _voices()
    voices_u["S03"] = {**voices_u["S03"], "gender": "unknown"}
    resolver_u = _resolver(folder_u)
    out_u = {r["start"]: r for r in resolver_u.run(voices_u).rows}
    resolver_u.close()
    assert out_u[70_000]["kind"] == "own_retain" and out_u[70_000]["gender"] == "female"

    # 3. Partial audio truncation (< HERO_MIN_S = 0.8s available for a nominal 2.0s cue) blocks reassign
    folder_p = _episode(tmp_path / "partial")
    # Truncate audio.wav at 75.6s so cue 20 (75.0-77.0s) has only 0.6s available!
    audio, sr = sf.read(str(folder_p / "audio.wav"), dtype="float32")
    sf.write(str(folder_p / "audio.wav"), audio[: int(75.6 * sr)], sr)
    rows_p = {r["start"]: r for r in _run(folder_p)}
    assert 75_000 not in rows_p  # 0.6s < HERO_MIN_S (0.8s) -> fallback, not reassign!

    # 4. Duplicate (start, end) eligible keys are skipped cleanly so cue_voices never gets duplicates
    folder_d = _episode(tmp_path / "dup_keys")
    (folder_d / "corrections.json").write_text(json.dumps({"20": {"start": 70_000, "end": 72_000}}), encoding="utf-8")
    resolver_d = _resolver(folder_d)
    assert all(r["index"] not in (19, 20) for r in resolver_d.eligible())
    resolver_d.close()

    # 5. Skipped and distorted lines are excluded from scene_spans and centroid_spans; distorted target blocks reassign
    folder_s = _episode(tmp_path / "distorted_scene")
    (folder_s / "corrections.json").write_text(json.dumps({"1": {"skip": True}}), encoding="utf-8")
    en_cues = json.loads((folder_s / "subs.en.json").read_text(encoding="utf-8"))
    from stt.acoustic import ACOUSTIC_VERSION, cues_fingerprint

    # Mark cue 2 (S01 clean line) and cue 20 (target reassign line) as shouted/distorted in acoustic.json
    acoustic = {"version": ACOUSTIC_VERSION, "cues_sha1": cues_fingerprint(en_cues), "cues": {
        str(c["index"]): ({"tags": {"scream_cry": {"status": "ok", "active": True, "score": 0.9}}}
                          if c["index"] in (2, 20) else {"tags": {}})
        for c in en_cues
    }}
    (folder_s / "acoustic.json").write_text(json.dumps(acoustic), encoding="utf-8")
    resolver_s = _resolver(folder_s)
    # Cue 1 is skipped, cue 2 is distorted -> S01's scene_spans & centroid_spans contain ONLY cue 3!
    assert resolver_s.scene_spans("S01") == [(6_000, 8_000)]
    assert resolver_s.centroid_spans("S01") == [(6_000, 8_000)]
    rows_s = {r["start"]: r for r in resolver_s.run(_voices()).rows}
    resolver_s.close()
    assert 75_000 not in rows_s  # distorted target line 20 is NOT reassigned!
    rep_s = json.loads((folder_s / REPORT_FILE).read_text(encoding="utf-8"))
    item20 = next(c for c in rep_s["cues"] if c["index"] == 20)
    assert item20["acoustic_flags"] == ["scream_cry"] and "distorted" in item20["why"]


def test_a_speaker_with_few_lines_is_compared_by_their_original_clip(tmp_path: Path) -> None:
    lines = [*LINES[:18], ("S07", 60.0, 2.0, 4250.0), ("S02", 75.0, 2.0, 4250.0)]  # 20: Amy's cluster, Zed's voice
    cards = [*CARDS, {"id": "S07", "name": "Zed", "gender": "male"}]
    folder = tmp_path / "e"
    make_episode(folder, lines, cards)
    _episode_flip(folder, {20: "male"})
    clips = tmp_path / "clips"
    clips.mkdir()
    sf.write(str(clips / "Zed.wav"), _tone(3.0, 4250.0, rate=24_000), 24_000)  # the English clip, resampled
    sf.write(str(clips / "Zed.ru.wav"), _tone(3.0, 250.0, rate=24_000), 24_000)  # the Russian sample: never used
    voices = {**_voices(), "S07": {"voice": f"{clips / 'Zed.ru.wav'}#1", "kind": "own", "source_id": "S07",
                                   "gender": "male"}}
    resolver = _resolver(folder)
    rows = resolver.run(voices).rows
    resolver.close()
    assert [(r["kind"], r["hero_speaker"]) for r in rows] == [("reassign", "S07")]
    report = json.loads((folder / REPORT_FILE).read_text(encoding="utf-8"))
    assert report["cues"][0]["candidates"][0]["centroid_source"] == "voice"

    (clips / "Zed.wav").unlink()  # only the Russian sample left: no print of Zed, so nobody to give the line to
    resolver = _resolver(folder)
    assert resolver.run(voices).rows == []
    resolver.close()


def _episode_flip(folder: Path, flips: dict[int, str]) -> None:
    for name in ("subs.en.json", "subs.ru.json"):
        rows = json.loads((folder / name).read_text(encoding="utf-8"))
        for row in rows:
            if row["index"] in flips:
                row.update(gender_by_voice={"p_female": 0.1, "speaker_gender": row["gender"]},
                           gender=flips[row["index"]])
        (folder / name).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


def test_a_speaker_without_a_real_voice_never_keeps_one(tmp_path: Path) -> None:
    folder = _episode(tmp_path / "e")
    voices = {k: v for k, v in _voices().items() if k != "S03"}
    voices["S05"] = {**voices["S05"], "kind": "donor_twin"}  # a donor is nobody's own voice: not a candidate either
    resolver = _resolver(folder)
    rows = resolver.run(voices).rows
    resolver.close()
    assert {r["start"]: r["kind"] for r in rows} == {75_000: "reassign"}


def test_close_lets_an_own_model_and_the_audio_go(tmp_path: Path) -> None:
    folder = _episode(tmp_path / "e")
    made: list[Any] = []

    class OwnModel(SpectralEmbedder):
        def __init__(self, device: str) -> None:
            super().__init__()
            self.closed = 0
            made.append(self)

        def close(self) -> None:
            self.closed += 1

    freed: list[int] = []
    with mock.patch("stt.voice_audit.LazyEmbedder", OwnModel), \
            mock.patch("stt.voice_profile.free_gpu_memory", side_effect=lambda: freed.append(1)):
        resolver = GenderResolver(folder, device="cpu", weights_sha256="w1")
        assert len(resolver.run(_voices()).rows) == 2 and resolver._audio is not None
        resolver.close()
        assert made[0].closed == 1 and resolver._embedder is None and resolver._audio is None and freed == [1]

        borrowed = OwnModel("cpu")
        resolver = GenderResolver(folder, device="cpu", embedder=borrowed, weights_sha256="w2")
        resolver.run(_voices())
        resolver.close()
        assert borrowed.closed == 0 and resolver._embedder is None and freed == [1, 1]  # its owner closes it


# ------------------------------------------------------------------------------------------------- stt.dub rows


def _rec(**extra: Any) -> dict[str, Any]:
    return {"index": 5, "start": 1000, "end": 3000, "speaker": "S03", "gender": "male", "text": ["Да."],
            "gender_by_voice": {"p_female": 0.1}, **extra}


RETAIN = {"start": 1000, "end": 3000, "voice": "/clips/Kim.wav#1", "kind": "own_retain", "own_kind": "bank",
          "source_id": "Kim", "gender": "female", "speaker": "S03", "reason": "gender_by_voice_own_retain"}


def test_an_own_retain_row_gives_the_line_its_speakers_voice() -> None:
    voices = {"male": "m.wav", "female": "f.wav", "unknown": "m.wav"}
    voice, assignment = dub.resolve_line_voice(_rec(), voices, speaker_voices={"S03": "/clips/Kim.wav#1"},
                                               cue_voices={(1000, 3000): RETAIN})
    assert voice == "/clips/Kim.wav#1"
    assert assignment == {"kind": "bank", "source_id": "Kim", "reason": "gender_by_voice_own_retain",
                          "scope": "line", "voice_gender": "female"}
    odd = {**RETAIN, "own_kind": "donor_twin"}  # bogus own_kind is rejected by split_row
    assert dub.split_row(_rec(), {(1000, 3000): odd}, on_screen_voice="text", fill_voice="neutral",
                         corrected=()) is None
    assert dub.resolve_line_voice(_rec(), voices, cue_voices={(1000, 3000): odd})[0] == "m.wav"
    for rec, rows, corrected in ((_rec(gender_by_voice=None), RETAIN, ()),  # not flipped by the voice
                                 (_rec(gender_changed=True), RETAIN, ()),  # changed by hand
                                 (_rec(), RETAIN, {5}),  # a person fixed its speaker or gender
                                 (_rec(speaker="S04"), RETAIN, ()),  # now another speaker's line
                                 (_rec(), {**RETAIN, "speaker": None}, ()),  # a row of nobody
                                 (_rec(), {**RETAIN, "voice": None}, ())):
        assert dub.split_row(rec, {(1000, 3000): rows}, on_screen_voice="text", fill_voice="neutral",
                             corrected=corrected) is None
        assert dub.resolve_line_voice(rec, voices, cue_voices={(1000, 3000): rows}, corrected=corrected)[0] == "m.wav"


def test_load_cue_voices_keeps_own_retain_rows(tmp_path: Path) -> None:
    path = tmp_path / "cue_voices.f5.json"
    path.write_text(json.dumps({"cues": [RETAIN, {**RETAIN, "start": 5000, "end": 6000, "voice": None}]}),
                    encoding="utf-8")
    assert dub.load_cue_voices(path) == {(1000, 3000): RETAIN}
