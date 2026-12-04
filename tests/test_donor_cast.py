"""Donor library, voice-twin matcher and donor library builder (CPU only, no real models)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from stt import donor_build, donor_cast
from stt.donor_cast import Donor, DonorLibrary


def _vec(*head: float, dim: int = 8) -> list[float]:
    v = np.zeros(dim, dtype=np.float32)
    v[:len(head)] = head
    return (v / np.linalg.norm(v)).tolist()


def _tone(path: Path, f0: float = 120.0, seconds: float = 1.0, rate: int = 24_000, amp: float = 0.3) -> None:
    t = np.arange(int(seconds * rate)) / rate
    sf.write(str(path), (amp * np.sin(2 * np.pi * f0 * t)).astype(np.float32), rate, subtype="PCM_16")


DONORS: list[dict[str, Any]] = [
    {"id": "m01_keith", "gender": "male", "f0_hz": 110.0, "age": 45.0, "embedding": _vec(1, 0, 0),
     "default_fallback": True, "quality": {"word_loss_rate": 0.0, "mean_cer": 0.01, "flagged_rate": 0.0}},
    {"id": "m02_low", "gender": "male", "f0_hz": 90.0, "age": 60.0, "embedding": _vec(0, 1, 0),
     "quality": {"word_loss_rate": 0.0, "mean_cer": 0.02, "flagged_rate": 0.05}},
    {"id": "m03_high", "gender": "male", "f0_hz": 150.0, "age": 25.0, "embedding": _vec(0, 0, 1),
     "quality": {"word_loss_rate": 0.0, "mean_cer": 0.03, "flagged_rate": 0.0}},
    {"id": "f01_kimmi", "gender": "female", "f0_hz": 210.0, "age": 35.0, "embedding": _vec(0, 0, 0, 1),
     "default_fallback": True, "quality": {"word_loss_rate": 0.0, "mean_cer": 0.01, "flagged_rate": 0.0}},
    {"id": "f02_alto", "gender": "female", "f0_hz": 180.0, "age": 50.0, "embedding": _vec(0, 0, 0, 0, 1),
     "quality": {"word_loss_rate": 0.0, "mean_cer": 0.02, "flagged_rate": 0.0}},
]


def make_library(folder: Path, donors: list[dict[str, Any]] | None = None, *, version: str = "v1",
                 write_files: bool = True) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in donors if donors is not None else DONORS:
        row = {"wav": f"{d['id']}.wav", "manner": {}, "source": "test", "license": "cc0-1.0", **d}
        rows.append(row)
        if write_files and not str(row["wav"]).startswith(".."):
            _tone(folder / row["wav"], float(d.get("f0_hz") or 120.0), 0.3)
            (folder / row["wav"]).with_suffix(".txt").write_text("Привет.\n", encoding="utf-8")
    manifest = {"schema": donor_cast.SCHEMA, "library_version": version, "embedding_model": "resnet293-ft",
                "embedding_sha256": "abc", "donors": rows}
    (folder / donor_cast.MANIFEST_NAME).write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return folder


@pytest.fixture()
def lib(tmp_path: Path) -> DonorLibrary:
    return DonorLibrary.load(make_library(tmp_path / "donors"))


# ---------------------------------------------------------------------------------------------------- loading


def test_load_valid_manifest(lib: DonorLibrary) -> None:
    assert lib.library_version == "v1"
    assert lib.embedding_model == "resnet293-ft"
    assert [d.id for d in lib.by_gender("male")] == ["m01_keith", "m02_low", "m03_high"]
    keith = lib.get("m01_keith")
    assert keith.default_fallback and keith.wav_path.is_file() and keith.text_path.suffix == ".txt"
    assert keith.embedding.dtype == np.float32 and abs(float(np.linalg.norm(keith.embedding)) - 1.0) < 1e-5
    with pytest.raises(KeyError):
        lib.get("nobody")


def test_unknown_gender_takes_male_pool(lib: DonorLibrary) -> None:
    assert {d.gender for d in lib.by_gender("unknown")} == {"male"}
    assert {d.gender for d in lib.by_gender("female")} == {"female"}


def test_load_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        DonorLibrary.load(tmp_path)


@pytest.mark.parametrize("suffix", [".wav", ".txt"])
def test_load_missing_clip_or_transcript(tmp_path: Path, suffix: str) -> None:
    folder = make_library(tmp_path / "d")
    (folder / f"m02_low{suffix}").unlink()
    with pytest.raises(FileNotFoundError):
        DonorLibrary.load(folder)


def test_load_rejects_path_traversal(tmp_path: Path) -> None:
    donors = [dict(d) for d in DONORS]
    donors[1]["wav"] = "../escape.wav"
    folder = make_library(tmp_path / "d", donors)
    _tone(tmp_path / "escape.wav")
    (tmp_path / "escape.txt").write_text("x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes"):
        DonorLibrary.load(folder)


def test_load_rejects_duplicates_wrong_schema_and_missing_gender(tmp_path: Path) -> None:
    dup = make_library(tmp_path / "dup", DONORS + [dict(DONORS[0])])
    with pytest.raises(ValueError, match="duplicate"):
        DonorLibrary.load(dup)
    males = make_library(tmp_path / "males", [d for d in DONORS if d["gender"] == "male"])
    with pytest.raises(ValueError, match="female"):
        DonorLibrary.load(males)
    bad = make_library(tmp_path / "bad")
    data = json.loads((bad / donor_cast.MANIFEST_NAME).read_text(encoding="utf-8"))
    data["schema"] = "other"
    (bad / donor_cast.MANIFEST_NAME).write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        DonorLibrary.load(bad)
    empty = make_library(tmp_path / "empty", [])
    with pytest.raises(ValueError, match="no donors"):
        DonorLibrary.load(empty)


# ---------------------------------------------------------------------------------------------------- ref specs


def test_ref_spec_helpers() -> None:
    assert donor_cast.is_ref_spec("ref:m01_keith")
    assert not donor_cast.is_ref_spec("ref:")
    assert not donor_cast.is_ref_spec("teratts:ru_m5")
    assert not donor_cast.is_ref_spec(None)
    assert donor_cast.parse_ref_id("ref:m01_keith") == "m01_keith"
    with pytest.raises(ValueError):
        donor_cast.parse_ref_id("ref:../x")
    with pytest.raises(ValueError):
        donor_cast.parse_ref_id("teratts:ru_m5")


def test_resolve_ref_and_voice_spec(tmp_path: Path) -> None:
    folder = make_library(tmp_path / "d")
    path = donor_cast.resolve_ref("ref:f01_kimmi", folder)
    assert path == (folder / "f01_kimmi.wav").resolve()
    voice = donor_cast.resolve_voice_spec("ref:f01_kimmi", folder)
    clip, digest = voice.split("#")
    assert Path(clip) == path and len(digest) == 12
    # another transcript under the same name is another voice (content hash)
    (folder / "f01_kimmi.txt").write_text("Другой текст.\n", encoding="utf-8")
    assert donor_cast.resolve_voice_spec("ref:f01_kimmi", folder) != voice
    with pytest.raises(KeyError):
        donor_cast.resolve_ref("ref:nobody", folder)
    with pytest.raises(ValueError):
        donor_cast.resolve_voice_spec("teratts:ru_m5", folder)
    (folder / "m02_low.wav").unlink()
    with pytest.raises(FileNotFoundError):
        donor_cast.resolve_ref("ref:m02_low", folder)


def test_estimate_f0(tmp_path: Path) -> None:
    rate = 16_000
    t = np.arange(rate) / rate
    f0 = donor_cast.estimate_f0_hz((0.3 * np.sin(2 * np.pi * 150 * t)).astype(np.float32), rate)
    assert f0 is not None and abs(f0 - 150) < 5
    assert donor_cast.estimate_f0_hz(np.zeros(rate, dtype=np.float32), rate) is None
    assert donor_cast.estimate_f0_hz(np.zeros(100, dtype=np.float32), rate) is None


# ---------------------------------------------------------------------------------------------------- pick_donor


def test_pick_donor_matches_twin(lib: DonorLibrary) -> None:
    donor, info = lib.pick_donor("male", target_embedding=np.asarray(_vec(0, 0, 1)), target_f0_hz=148.0,
                                 target_age=27.0)
    assert donor.id == "m03_high"
    assert info["cos"] == pytest.approx(1.0) and info["f0_score"] > 0.9 and info["age_score"] > 0.9
    assert not info["hero_collision_fallback"] and not info["scene_conflict"]
    low, _ = lib.pick_donor("male", target_f0_hz=92.0)
    assert low.id == "m02_low"


def test_pick_donor_without_target_prefers_default(lib: DonorLibrary) -> None:
    assert lib.pick_donor("male")[0].id == "m01_keith"
    assert lib.pick_donor("female")[0].id == "f01_kimmi"


def test_pick_donor_excludes_hero_collision(lib: DonorLibrary) -> None:
    hero = np.asarray(_vec(0, 0, 1))  # the lead sounds like m03_high
    donor, info = lib.pick_donor("male", target_embedding=np.asarray(_vec(0, 0, 1)), target_f0_hz=150.0,
                                 hero_embeddings=[hero])
    assert donor.id != "m03_high"
    assert info["max_hero_cos"] < donor_cast.HERO_COLLISION_COS and info["excluded_by_heroes"] == 1
    # a hero print of another size never compares
    donor2, _ = lib.pick_donor("male", target_f0_hz=150.0, hero_embeddings=[np.ones(3, dtype=np.float32)])
    assert donor2.id == "m03_high"


def test_pick_donor_all_collide_falls_back(lib: DonorLibrary) -> None:
    heroes = [np.asarray(_vec(1, 0, 0)), np.asarray(_vec(0, 1, 0)), np.asarray(_vec(0.2, 0.2, 1))]
    donor, info = lib.pick_donor("male", target_f0_hz=150.0, hero_embeddings=heroes)
    assert info["hero_collision_fallback"] is True
    assert donor.id in {"m01_keith", "m02_low", "m03_high"}


def test_pick_donor_scene_and_episode_spread(lib: DonorLibrary) -> None:
    first, _ = lib.pick_donor("male", target_f0_hz=128.0)
    assert first.id == "m01_keith"
    second, info = lib.pick_donor("male", target_f0_hz=128.0, scene_used={"m01_keith"})
    assert second.id != "m01_keith" and not info["scene_conflict"]
    # repeated use in the episode pushes towards another donor once scores are close
    close, _ = lib.pick_donor("male", target_f0_hz=128.0)
    spread, _ = lib.pick_donor("male", target_f0_hz=128.0, episode_counts={close.id: 3})
    assert spread.id != close.id


def test_pick_donor_deterministic_ties(tmp_path: Path) -> None:
    twins = [
        {"id": "m_b", "gender": "male", "f0_hz": 120.0, "embedding": _vec(1, 0)},
        {"id": "m_a", "gender": "male", "f0_hz": 120.0, "embedding": _vec(1, 0)},
        {"id": "f_a", "gender": "female", "f0_hz": 200.0, "embedding": _vec(0, 1)},
    ]
    lib = DonorLibrary.load(make_library(tmp_path / "t", twins))
    picks = {lib.pick_donor("male", target_f0_hz=120.0)[0].id for _ in range(5)}
    assert picks == {"m_a"}


def test_default_voice_and_crowd(lib: DonorLibrary) -> None:
    assert lib.default_voice("male").id == "m01_keith"
    # the default sounds like a lead: the best other one
    assert lib.default_voice("male", [np.asarray(_vec(1, 0, 0))]).id != "m01_keith"
    crowd = lib.crowd_voices("male", 3, first_id="m02_low")
    assert crowd[0].id == "m02_low" and len({d.id for d in crowd}) == 3
    # the second crowd voice is the farthest in pitch from the first
    assert crowd[1].id == "m03_high"
    assert len(lib.crowd_voices("female", 5)) == 2
    assert lib.crowd_voices("male", 0) == []


# ---------------------------------------------------------------------------------------------------- assignment


def _cards() -> list[dict[str, Any]]:
    return [
        {"id": "S01", "name": "Alice Doe", "gender": "female", "age": 34.0},
        {"id": "S02", "name": None, "gender": "male", "age": 26.0},
        {"id": "S03", "name": None, "gender": "male", "age": 27.0},
        {"id": "S04", "name": "Bob Roe", "gender": "male", "age": 58.0},
    ]


def _subs() -> list[dict[str, Any]]:
    return [
        {"start": 10_000, "end": 12_000, "speaker": "S01"},
        {"start": 20_000, "end": 22_000, "speaker": "S02"},
        {"start": 23_000, "end": 25_000, "speaker": "S03"},  # same scene as S02
        {"start": 400_000, "end": 402_000, "speaker": "S04"},
    ]


def test_assign_persists_named_and_keeps_cameos_out(lib: DonorLibrary, tmp_path: Path) -> None:
    standins: dict[str, dict[str, Any]] = {}
    speakers = {"S01": "female", "S02": "male", "S03": "male", "S04": "male"}
    twin = np.asarray(_vec(0, 0, 1))  # both cameos sound most like m03_high
    feats = {"S02": {"embedding": twin, "f0_hz": 125.0}, "S03": {"embedding": twin, "f0_hz": 125.0},
             "S04": {"f0_hz": 92.0}}
    mapping, info, changed = donor_cast.assign_episode_donors(
        tmp_path / "S01E01", speakers, library=lib, standins=standins, cards=_cards(), subs=_subs(),
        speaker_features=feats)
    assert changed
    assert set(mapping) == set(speakers) and all(donor_cast.is_ref_spec(v) for v in mapping.values())
    assert set(standins) == {"Alice Doe", "Bob Roe"}  # unnamed cameos never enter the season file
    assert standins["Bob Roe"]["voice"] == "ref:m02_low"
    assert standins["Bob Roe"]["library_version"] == "v1" and standins["Bob Roe"]["episode"] == "S01E01"
    # two cameos of one scene get different donors although both match m03_high best
    assert mapping["S02"] != mapping["S03"]
    assert info["S02"]["kind"] == "episode_cameo" and info["S04"]["kind"] == "standin_new"


def test_assign_keeps_existing_ref_across_reruns_and_upgrades(tmp_path: Path) -> None:
    lib1 = DonorLibrary.load(make_library(tmp_path / "v1"))
    standins = {"Bob Roe": {"voice": "ref:m03_high", "gender": "male", "episode": "S01E01",
                            "library_version": "v0"}}
    stored = json.loads(json.dumps(standins))
    bigger = DONORS + [{"id": "m04_twin", "gender": "male", "f0_hz": 92.0, "age": 58.0,
                        "embedding": _vec(0, 1, 0.1)}]
    lib2 = DonorLibrary.load(make_library(tmp_path / "v2", bigger, version="v2"))
    for library in (lib1, lib2):
        mapping, info, changed = donor_cast.assign_episode_donors(
            tmp_path / "S01E02", {"S04": "male"}, library=library, standins=standins, cards=_cards(),
            subs=_subs(), speaker_features={"S04": {"f0_hz": 92.0}})
        assert mapping == {"S04": "ref:m03_high"} and not changed
        assert info["S04"]["kind"] == "standin_kept"
        assert standins == stored


def test_assign_migrates_legacy_teratts(lib: DonorLibrary, tmp_path: Path) -> None:
    standins = {"Bob Roe": {"voice": "teratts:ru_m5", "gender": "male", "episode": "S01E01"},
                "Alice Doe": {"voice": "ref:gone_donor", "gender": "female", "episode": "S01E01"}}
    mapping, info, changed = donor_cast.assign_episode_donors(
        tmp_path / "S01E03", {"S04": "male", "S01": "female"}, library=lib, standins=standins, cards=_cards(),
        subs=_subs(), speaker_features={"S04": {"f0_hz": 92.0}})
    assert changed
    assert standins["Bob Roe"]["voice"] == mapping["S04"] == "ref:m02_low"
    assert standins["Bob Roe"]["migrated_from"] == "teratts:ru_m5"
    assert standins["Bob Roe"]["library_version"] == "v1" and standins["Bob Roe"]["episode"] == "S01E01"
    assert standins["Alice Doe"]["migrated_from"] == "ref:gone_donor"
    assert info["S04"]["kind"] == "standin_migrated"
    # the next run keeps the migrated donor
    again, info2, changed2 = donor_cast.assign_episode_donors(
        tmp_path / "S01E04", {"S04": "male"}, library=lib, standins=standins, cards=_cards(), subs=_subs())
    assert again["S04"] == "ref:m02_low" and not changed2 and info2["S04"]["kind"] == "standin_kept"


def test_assign_persist_keys_for_unnamed(lib: DonorLibrary, tmp_path: Path) -> None:
    standins: dict[str, dict[str, Any]] = {}
    donor_cast.assign_episode_donors(tmp_path / "E", {"S02": "male"}, library=lib, standins=standins,
                                     cards=_cards(), subs=_subs(), persist_keys={"S02"})
    assert list(standins) == ["S02"] and donor_cast.is_ref_spec(standins["S02"]["voice"])


def test_assign_avoids_hero_voice(lib: DonorLibrary, tmp_path: Path) -> None:
    mapping, info, _ = donor_cast.assign_episode_donors(
        tmp_path / "E", {"S02": "male"}, library=lib, standins={}, cards=_cards(), subs=_subs(),
        hero_embeddings=[np.asarray(_vec(0, 0, 1))], speaker_features={"S02": {"f0_hz": 150.0}})
    assert mapping["S02"] != "ref:m03_high" and info["S02"]["max_hero_cos"] < 0.5


# ---------------------------------------------------------------------------------------------------- features


def test_extract_speaker_features(tmp_path: Path) -> None:
    rate = 16_000
    episode = tmp_path / "E"
    episode.mkdir()
    t = np.arange(10 * rate) / rate
    audio = np.where(t < 5, 0.3 * np.sin(2 * np.pi * 120 * t), 0.3 * np.sin(2 * np.pi * 220 * t))
    sf.write(str(episode / "audio.wav"), audio.astype(np.float32), rate, subtype="PCM_16")
    subs = [{"start": 0, "end": 4_600, "speaker": "A"}, {"start": 5_400, "end": 9_500, "speaker": "B"},
            {"start": 4_000, "end": 6_000, "speaker": "C"}]

    class Age:
        def predict(self, audio: np.ndarray) -> tuple[float, np.ndarray]:
            return 33.0, np.zeros(3)

    def embedder(audio: np.ndarray) -> np.ndarray:
        return np.asarray([float(np.abs(audio).mean()), 1.0, 0.0])

    cards = [{"id": "A", "age": 50.0}, {"id": "B"}, {"id": "C", "age": 20.0}]
    feats = donor_cast.extract_speaker_features(episode, ["A", "B", "C"], cards=cards, subs=subs,
                                                embedder=embedder, age_estimator=Age())
    assert abs(feats["A"]["f0_hz"] - 120) < 6 and abs(feats["B"]["f0_hz"] - 220) < 10
    assert feats["A"]["age"] == 33.0 and feats["A"]["embedding"].size == 3
    assert feats["A"]["clean_s"] == pytest.approx(4.0, abs=0.05)  # C's cue overlaps the end
    assert feats["C"]["age"] == 20.0 and feats["C"]["clean_s"] == 0.0  # no clean span: card values
    no_audio = donor_cast.extract_speaker_features(tmp_path / "none", ["A"], cards=cards, subs=subs)
    assert no_audio["A"]["age"] == 50.0 and no_audio["A"]["embedding"].size == 0


def test_collect_hero_embeddings(tmp_path: Path) -> None:
    clip = tmp_path / "lead.wav"
    _tone(clip, 130.0, 2.0)
    cards = [{"id": "S01", "speech_s": 5.0}, {"id": "S02", "speech_s": 50.0, "embedding": _vec(0, 1),
                                              "embedding_model": "resnet293-ft"},
             {"id": "S03", "speech_s": 3.0}, {"id": "S04", "speech_s": 60.0, "embedding": _vec(1, 1),
                                              "embedding_model": "pyannote"}]
    voices = {"S01": f"{clip}#abcdef123456", "S03": "ref:m01_keith"}
    heroes = donor_cast.collect_hero_embeddings(cards, voices, embedder=lambda a: np.asarray([1.0, 0.0, 0.0]))
    # S01 by its own clip, S02 by its card print; S03 is a donor voice, S04's print is of another model
    assert len(heroes) == 2
    assert heroes[0].tolist() == [1.0, 0.0, 0.0] and heroes[1].size == 8


# ---------------------------------------------------------------------------------------------------- donor_build


def test_control_phrases() -> None:
    assert len(donor_build.CONTROL_PHRASES) == 20
    assert len(set(donor_build.CONTROL_PHRASES)) == 20
    assert any("+" in p for p in donor_build.CONTROL_PHRASES)


def test_benchmark_denylist() -> None:
    assert donor_build.denied_identity({"id": "x", "name": "Jeff Probst"}) == "jeff probst"
    assert donor_build.denied_identity({"id": "x", "name": "  Sandra   Diaz-Twine "}) == "sandra diaz-twine"
    assert donor_build.denied_identity({"id": "m09_boston_rob"}) == "boston rob"
    assert donor_build.denied_identity({"id": "x", "name": "Rudy"}) == "rudy"
    assert donor_build.denied_identity({"id": "m01_keith", "name": "Keith Famie"}) is None
    assert donor_build.denied_identity({"id": "x", "name": "Robert Smith"}) is None
    assert "phil keoghan" in donor_build.BENCHMARK_IDENTITY_DENYLIST


def test_normalize_donor_clip(tmp_path: Path) -> None:
    rate = 44_100
    t = np.arange(int(2.0 * rate)) / rate
    speech = 0.9 * np.sin(2 * np.pi * 140 * t)
    gap = np.zeros(int(1.5 * rate))
    audio = np.concatenate([np.zeros(rate), speech, gap, speech, np.zeros(rate)]).astype(np.float32)
    src = tmp_path / "src.wav"
    sf.write(str(src), np.stack([audio, audio], axis=1), rate)
    dst = tmp_path / "out" / "m01.wav"
    speech_s = donor_build.normalize_donor_clip(src, dst, "  Привет,   мир. ")
    out, out_rate = sf.read(str(dst), dtype="float32")
    info = sf.info(str(dst))
    assert out_rate == 24_000 and out.ndim == 1 and info.subtype == "PCM_16"
    assert 4.0 < speech_s < 4.5  # silent edges cut, the 1.5 s pause cut to 0.3 s
    assert len(out) == pytest.approx((speech_s + 1.0) * 24_000, abs=30)
    assert float(np.abs(out[-24_000:]).max()) == 0.0  # 1 s trailing silence
    assert float(np.abs(out).max()) <= 10 ** (-3 / 20) + 1e-3
    assert dst.with_suffix(".txt").read_text(encoding="utf-8") == "Привет, мир.\n"
    with pytest.raises(ValueError):
        donor_build.normalize_donor_clip(src, tmp_path / "x.wav", " ")


def _cand(cid: str, gender: str, emb: list[float], f0: float, age: float, *, cer: float = 0.01,
          passed: bool = True) -> dict[str, Any]:
    return {"id": cid, "gender": gender, "embedding": emb, "f0_hz": f0, "age": age,
            "quality": {"passed": passed, "word_loss_rate": 0.0, "mean_cer": cer, "flagged_rate": 0.0}}


def test_select_diverse_donors() -> None:
    cands = [
        _cand("m_typical", "male", _vec(1, 0, 0), 120.0, 40.0, cer=0.005),
        _cand("m_clone", "male", _vec(1, 0.1, 0), 121.0, 41.0),  # same voice as m_typical: cos > 0.7
        _cand("m_low", "male", _vec(0, 1, 0), 85.0, 60.0),
        _cand("m_high", "male", _vec(0, 0, 1), 165.0, 22.0),
        _cand("m_failed", "male", _vec(0, 0, 0, 1), 140.0, 30.0, passed=False),
        _cand("m_low", "male", _vec(0, 1, 0), 85.0, 60.0),  # duplicate id
        _cand("f_one", "female", _vec(0, 0, 0, 0, 1), 205.0, 30.0),
        _cand("f_two", "female", _vec(0, 0, 0, 0, 0, 1), 175.0, 50.0, cer=0.03),
    ]
    picked = donor_build.select_diverse_donors(cands, per_gender=8)
    ids = [c["id"] for c in picked]
    assert ids.count("m_low") == 1 and "m_clone" not in ids and "m_failed" not in ids
    assert set(ids) == {"m_typical", "m_low", "m_high", "f_one", "f_two"}
    defaults = {c["gender"]: c["id"] for c in picked if c["default_fallback"]}
    assert defaults == {"male": "m_typical", "female": "f_one"}
    two = donor_build.select_diverse_donors(cands, per_gender=2)
    assert len([c for c in two if c["gender"] == "male"]) == 2


@dataclass(frozen=True)
class _Prepared:
    cue_id: str
    tts_text: str
    voice: str = ""


class _Result:
    def __init__(self, cue_id: str, path: str, error: str | None = None) -> None:
        self.cue_id, self.path, self.error = cue_id, path, error


class FakeEngine:
    """Writes a tone per phrase; ``bad`` cue ids fail."""

    def __init__(self, bad: set[str] | None = None) -> None:
        self.bad = bad or set()
        self.config: dict[str, Any] | None = None

    def prepare(self, items: list[dict[str, Any]]) -> list[Any]:
        return [_Prepared(i["cue_id"], i["text"][0]) for i in items]

    def synthesize_many(self, prepared: list[Any], cache_dir: Path, workers: int = 1) -> list[_Result]:
        out = []
        for row in prepared:
            if row.cue_id in self.bad:
                out.append(_Result(row.cue_id, "", "synthesis failed"))
                continue
            wav = cache_dir / f"{row.cue_id}.wav"
            _tone(wav, 150.0, 1.0, amp=0.2)
            out.append(_Result(row.cue_id, str(wav)))
        return out


class EchoRecognizer:
    """Hears the phrase back; drops the last word of the phrases in ``drop``."""

    def __init__(self, phrases: tuple[str, ...], drop: set[int] | None = None) -> None:
        self.phrases = list(phrases)
        self.drop = drop or set()
        self.calls = 0

    def __call__(self, audio: np.ndarray, rate: int) -> tuple[str, list[tuple[str, float, float]]]:
        i = self.calls
        self.calls += 1
        text = self.phrases[i].replace("+", "")
        if i in self.drop:
            text = " ".join(text.split()[:-1])
        return text, []


def test_screen_candidate_passes_clean_voice(tmp_path: Path) -> None:
    phrases = donor_build.CONTROL_PHRASES
    report = donor_build.screen_candidate(tmp_path / "ref.wav", engine=FakeEngine(),
                                          recognizer=EchoRecognizer(phrases), cache_dir=tmp_path / "c")
    assert report["phrases_tested"] == 20 and report["errors"] == 0
    assert report["word_loss_rate"] == 0.0 and report["mean_cer"] == 0.0 and report["passed"] is True
    assert len(report["lines"]) == 20


def test_screen_candidate_fails_on_word_loss_and_errors(tmp_path: Path) -> None:
    phrases = donor_build.CONTROL_PHRASES
    lossy = donor_build.screen_candidate(tmp_path / "ref.wav", engine=FakeEngine(),
                                         recognizer=EchoRecognizer(phrases, drop={4}), cache_dir=tmp_path / "a")
    assert lossy["word_loss_lines"] == 1 and lossy["word_loss_rate"] == 0.05 and lossy["passed"] is False
    broken = donor_build.screen_candidate(tmp_path / "ref.wav", engine=FakeEngine(bad={"p03"}),
                                          recognizer=EchoRecognizer(phrases), cache_dir=tmp_path / "b")
    assert broken["errors"] == 1 and broken["passed"] is False
    loose = donor_build.screen_candidate(tmp_path / "ref.wav", engine=FakeEngine(),
                                         recognizer=EchoRecognizer(phrases, drop={4}), cache_dir=tmp_path / "d",
                                         thresholds={"max_word_loss_rate": 0.1, "max_mean_cer": 0.2})
    assert loose["passed"] is True


def test_screen_config_is_single_pass() -> None:
    cfg = donor_build.screen_config(Path("/x/ref.wav"), {"nfe": 16, "verify": {"enabled": True}}, "cpu")
    assert cfg["voice"] == "/x/ref.wav" and cfg["nfe"] == 16
    assert cfg["verify"] == {"enabled": False, "attempts": 1}
    assert cfg["rescue"] is False and cfg["audio_check"] == "report"


def test_build_library_end_to_end(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    cands = []
    for cid, gender, f0 in (("m01_a", "male", 110.0), ("m02_b", "male", 150.0), ("f01_c", "female", 210.0),
                            ("m03_probst", "male", 120.0)):
        _tone(src / f"{cid}.wav", f0, 2.0, rate=16_000)
        cands.append({"id": cid, "gender": gender, "wav": f"{cid}.wav", "text": "Привет, как дела?",
                      "source": "test", "license": "cc0-1.0",
                      **({"name": "Jeff Probst"} if "probst" in cid else {})})
    vectors = iter([_vec(1, 0), _vec(0, 1), _vec(0, 0, 1)])

    def embedder(audio: np.ndarray) -> np.ndarray:
        return np.asarray(next(vectors), dtype=np.float32)

    out = tmp_path / "donors"
    report = donor_build.build_library(cands, out_dir=out, work_dir=tmp_path / "work", skip_screen=True,
                                       embedder=embedder, base_dir=src)
    statuses = {c["id"]: c["status"] for c in report["candidates"]}
    assert statuses["m03_probst"] == "denied:jeff probst"
    assert {k for k, v in statuses.items() if v == "selected"} == {"m01_a", "m02_b", "f01_c"}
    lib = DonorLibrary.load(out)
    assert {d.id for d in lib.donors} == {"m01_a", "m02_b", "f01_c"}
    assert sum(d.default_fallback for d in lib.by_gender("male")) == 1
    assert all(d.f0_hz is not None for d in lib.donors)
    assert (out / donor_build.REPORT_NAME).is_file()
    assert isinstance(lib.get("m01_a"), Donor)


# ---------------------------------------------------------------------------------------------------- review fixes


def _rewrite_manifest(folder: Path, **changes: Any) -> None:
    path = folder / donor_cast.MANIFEST_NAME
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _rewrite_donor(folder: Path, donor_id: str, **changes: Any) -> None:
    path = folder / donor_cast.MANIFEST_NAME
    data = json.loads(path.read_text(encoding="utf-8"))
    for row in data["donors"]:
        if row["id"] == donor_id:
            row.update(changes)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_txt_symlink_escaping_library_is_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("x\n", encoding="utf-8")
    folder = make_library(tmp_path / "d")
    assert donor_cast.resolve_ref("ref:f01_kimmi", folder).is_file()  # library cached as valid
    (folder / "f01_kimmi.txt").unlink()
    (folder / "f01_kimmi.txt").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        DonorLibrary.load(folder)
    with pytest.raises(ValueError, match="outside"):
        donor_cast.resolve_ref("ref:f01_kimmi", folder)
    # a symlink that stays inside the library is fine
    inner = make_library(tmp_path / "inner")
    (inner / "spare.txt").write_text("Привет.\n", encoding="utf-8")
    (inner / "m02_low.txt").unlink()
    (inner / "m02_low.txt").symlink_to(inner / "spare.txt")
    assert DonorLibrary.load(inner).has("m02_low")


def test_load_requires_version_and_embedding_model(tmp_path: Path) -> None:
    folder = make_library(tmp_path / "d")
    _rewrite_manifest(folder, embedding_model="pyannote")
    with pytest.raises(ValueError, match="embedding_model"):
        DonorLibrary.load(folder)
    _rewrite_manifest(folder, embedding_model="resnet293-ft", library_version="")
    with pytest.raises(ValueError, match="library_version"):
        DonorLibrary.load(folder)
    _rewrite_manifest(folder, library_version=7)
    with pytest.raises(ValueError, match="library_version"):
        DonorLibrary.load(folder)


@pytest.mark.parametrize("field,value", [
    ("f0_hz", True), ("age", False), ("embedding", [True, 0.0, 0.0]), ("quality", {"mean_cer": True}),
    ("embedding", [float("nan"), 1.0]), ("embedding", [0.0, 0.0, 0.0]), ("embedding", "abc"),
])
def test_load_rejects_bad_numbers(tmp_path: Path, field: str, value: Any) -> None:
    folder = make_library(tmp_path / "d")
    path = folder / donor_cast.MANIFEST_NAME
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    data["donors"][1][field] = value
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=True), encoding="utf-8")
    with pytest.raises(ValueError):
        DonorLibrary.load(folder)


def test_load_rejects_mixed_embedding_sizes(tmp_path: Path) -> None:
    donors = [dict(d) for d in DONORS]
    donors[2]["embedding"] = _vec(0, 0, 1, dim=4)
    with pytest.raises(ValueError, match="different sizes"):
        DonorLibrary.load(make_library(tmp_path / "d", donors))
    # donors without a print are fine next to donors with one
    donors[2]["embedding"] = []
    assert DonorLibrary.load(make_library(tmp_path / "e", donors)).get("m03_high").embedding.size == 0


def test_embeddings_compatible(lib: DonorLibrary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert lib.embedding_sha256 == "abc"
    assert lib.embeddings_compatible("abc") is True
    assert lib.embeddings_compatible("def") is False
    assert lib.embeddings_compatible("") is True  # offline: no active weights to compare with
    monkeypatch.setattr(donor_cast, "active_embedding_sha256", lambda model="resnet293-ft": "def")
    assert lib.embeddings_compatible() is False
    monkeypatch.setattr(donor_cast, "active_embedding_sha256", lambda model="resnet293-ft": "")
    assert lib.embeddings_compatible() is True
    unknown = make_library(tmp_path / "u")
    _rewrite_manifest(unknown, embedding_sha256="")
    nosha = DonorLibrary.load(unknown)
    assert nosha.embeddings_compatible("abc") is False and nosha.embeddings_compatible("") is True


def test_find_by_wav(lib: DonorLibrary) -> None:
    keith = lib.get("m01_keith")
    assert lib.find_by_wav(keith.wav_path) is keith
    assert lib.find_by_wav(Path(f"{keith.wav_path}#abcdef123456")) is keith
    assert lib.find_by_wav(lib.donors_dir / "nobody.wav") is None


@pytest.mark.parametrize("spec", ["ref: m01_keith", "ref:m01_keith ", "ref:m01_keith\n", "ref:\tm01_keith"])
def test_parse_ref_id_rejects_whitespace(spec: str) -> None:
    with pytest.raises(ValueError):
        donor_cast.parse_ref_id(spec)


def test_pick_donor_scene_tier_beats_exact_match(lib: DonorLibrary) -> None:
    twin = np.asarray(_vec(0, 0, 1))  # an exact voice print match of m03_high
    best, _ = lib.pick_donor("male", target_embedding=twin)
    assert best.id == "m03_high"
    other, info = lib.pick_donor("male", target_embedding=twin, scene_used={"m03_high"})
    assert other.id != "m03_high" and not info["scene_conflict"] and info["excluded_by_scene"] == 1
    # every lead-safe donor is in the scene: reuse is allowed again
    reuse, info2 = lib.pick_donor("male", target_embedding=twin, scene_used={"m01_keith", "m02_low", "m03_high"})
    assert reuse.id == "m03_high" and info2["scene_conflict"] is True


def test_pick_donor_strict_collision(lib: DonorLibrary) -> None:
    heroes = [np.asarray(_vec(1, 0, 0)), np.asarray(_vec(0, 1, 0)), np.asarray(_vec(0, 0, 1))]
    with pytest.raises(ValueError, match="sounds like a lead"):
        lib.pick_donor("male", hero_embeddings=heroes, strict_collision=True)
    donor, info = lib.pick_donor("male", hero_embeddings=heroes)
    assert info["hero_collision_fallback"] is True and donor.gender == "male"


def test_collect_hero_embeddings_excludes_speakers_being_cast() -> None:
    cards = [{"id": "S02", "speech_s": 50.0, "embedding": _vec(0, 0, 1), "embedding_model": "resnet293-ft"}]
    assert len(donor_cast.collect_hero_embeddings(cards, {})) == 1
    assert donor_cast.collect_hero_embeddings(cards, {}, exclude_speakers={"S02"}) == []


def test_scene_neighbours_sweep() -> None:
    spans = {"A": [(0.0, 2.0)], "B": [(61.0, 62.0)], "C": [(63.0, 64.0)], "D": [(500.0, 501.0)],
             "E": [(1000.0, 1001.0), (1.0, 1.5)]}
    near = donor_cast._scene_neighbours(spans, 60.0)
    assert near["A"] == {"B", "E"} and near["B"] == {"A", "C", "E"} and near["C"] == {"B"}
    assert near["D"] == set() and near["E"] == {"A", "B"}


def test_assign_two_clusters_of_one_person_share_a_donor(lib: DonorLibrary, tmp_path: Path) -> None:
    cards = _cards() + [{"id": "S05", "name": "Alice Doe", "gender": "female", "age": 34.0}]
    subs = _subs() + [{"start": 300_000, "end": 302_000, "speaker": "S05"}]
    standins: dict[str, dict[str, Any]] = {}
    feats = {"S05": {"f0_hz": 180.0, "age": 50.0}}  # alone it would match f02_alto
    mapping, info, changed = donor_cast.assign_episode_donors(
        tmp_path / "S01E01", {"S01": "female", "S05": "female"}, library=lib, standins=standins, cards=cards,
        subs=subs, speaker_features={"S01": {"f0_hz": 210.0, "age": 35.0}, **feats})
    assert changed and mapping["S01"] == mapping["S05"] == "ref:f01_kimmi"
    assert list(standins) == ["Alice Doe"] and "migrated_from" not in standins["Alice Doe"]
    assert info["S01"]["kind"] == "standin_new" and info["S05"]["kind"] == "standin_kept"


def test_assign_migrates_stored_ref_of_other_gender(lib: DonorLibrary, tmp_path: Path) -> None:
    standins = {"Bob Roe": {"voice": "ref:m02_low", "gender": "male", "episode": "S01E01",
                            "library_version": "v1"}}
    # still unknown: the stored donor stays
    mapping, info, changed = donor_cast.assign_episode_donors(
        tmp_path / "E2", {"S04": "unknown"}, library=lib, standins=standins, cards=_cards(), subs=_subs())
    assert mapping["S04"] == "ref:m02_low" and not changed and info["S04"]["kind"] == "standin_kept"
    # the gender is now known to be female: one clean migration to a female donor
    mapping, info, changed = donor_cast.assign_episode_donors(
        tmp_path / "E3", {"S04": "female"}, library=lib, standins=standins, cards=_cards(), subs=_subs())
    assert changed and lib.get(donor_cast.parse_ref_id(mapping["S04"])).gender == "female"
    assert standins["Bob Roe"]["voice"] == mapping["S04"] and standins["Bob Roe"]["migrated_from"] == "ref:m02_low"
    assert info["S04"]["kind"] == "standin_migrated"
    again, info2, changed2 = donor_cast.assign_episode_donors(
        tmp_path / "E4", {"S04": "female"}, library=lib, standins=standins, cards=_cards(), subs=_subs())
    assert again == mapping and not changed2 and info2["S04"]["kind"] == "standin_kept"


def test_extract_speaker_features_source_offset_and_age_weights(tmp_path: Path) -> None:
    rate = 16_000
    episode = tmp_path / "E"
    episode.mkdir()
    (episode / "source.json").write_text(json.dumps({"start": 100.0}), encoding="utf-8")
    t = np.arange(20 * rate) / rate
    sf.write(str(episode / "audio.wav"), (0.3 * np.sin(2 * np.pi * 120 * t)).astype(np.float32), rate,
             subtype="PCM_16")
    # cue times are source-video times: audio.wav starts 100 s in
    spans = [(0.0, 4.0), (5.0, 8.0), (9.0, 11.0), (12.0, 13.5)]
    subs = [{"start": int((100 + s) * 1000), "end": int((100 + e) * 1000), "speaker": "A"} for s, e in spans]

    class Age:
        def predict(self, audio: np.ndarray) -> tuple[float, np.ndarray]:
            seconds = round(audio.size / rate, 1)
            if seconds == 4.0:
                raise RuntimeError("model failed")
            return {3.0: 60.0, 2.0: 30.0, 1.5: math.nan}[seconds], np.zeros(3)

    feats = donor_cast.extract_speaker_features(episode, ["A"], cards=[{"id": "A"}], subs=subs, age_estimator=Age())
    assert feats["A"]["clean_s"] == pytest.approx(10.5, abs=0.01)
    assert abs(feats["A"]["f0_hz"] - 120) < 6
    assert feats["A"]["age"] == pytest.approx(48.0)  # (60*3 + 30*2) / 5; the failed and NaN pieces ignored


# ---------------------------------------------------------------------------------------------------- build fixes


class CycleRecognizer:
    """Hears every phrase back, in phrase order, over any number of donors."""

    def __init__(self, phrases: tuple[str, ...]) -> None:
        self.phrases = list(phrases)
        self.calls = 0

    def __call__(self, audio: np.ndarray, rate: int) -> tuple[str, list[tuple[str, float, float]]]:
        text = self.phrases[self.calls % len(self.phrases)].replace("+", "")
        self.calls += 1
        return text, []


def _metrics(report: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in report.items() if k != "lines"}


def test_screen_candidates_batch_matches_single(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    phrases = donor_build.CONTROL_PHRASES
    engines: list[FakeEngine] = []

    def make_engine(config: dict[str, Any]) -> FakeEngine:
        engines.append(FakeEngine())
        return engines[-1]

    monkeypatch.setattr(donor_build, "_make_engine", make_engine)
    refs = {"m01_a": tmp_path / "a.wav", "f01_b": tmp_path / "b.wav"}
    batch = donor_build.screen_candidates_batch(refs, recognizer=CycleRecognizer(phrases), cache_dir=tmp_path / "b",
                                                device="cpu")
    assert len(engines) == 1 and set(batch) == set(refs)
    for cid, ref in refs.items():
        single = donor_build.screen_candidate(ref, engine=FakeEngine(), recognizer=CycleRecognizer(phrases),
                                              cache_dir=tmp_path / "s" / cid)
        assert _metrics(batch[cid]) == _metrics(single)
        assert [r["cer"] for r in batch[cid]["lines"]] == [r["cer"] for r in single["lines"]]
        assert all(r["cue_id"].startswith(f"{cid}__p") for r in batch[cid]["lines"])


def _sources(folder: Path, spec: list[tuple[str, str, float]], **extra: Any) -> list[dict[str, Any]]:
    folder.mkdir(parents=True, exist_ok=True)
    cands = []
    for cid, gender, f0 in spec:
        wav = f"{cid}_{int(f0)}.wav"
        if not (folder / wav).is_file():
            _tone(folder / wav, f0, 2.0, rate=16_000)
        cands.append({"id": cid, "gender": gender, "wav": wav, "text": "Привет, как дела?", "source": "test",
                      "license": "cc0-1.0", **extra.get(cid, {})})
    return cands


BASE = [("m01_a", "male", 110.0), ("m02_b", "male", 150.0), ("f01_c", "female", 210.0)]


def _build(tmp_path: Path, cands: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
    params: dict[str, Any] = {"out_dir": tmp_path / "donors", "work_dir": tmp_path / "work", "skip_screen": True,
                              "base_dir": tmp_path / "src", "device": "cpu"}
    params.update(kwargs)
    return donor_build.build_library(cands, **params)


def test_build_library_with_screening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    phrases = donor_build.CONTROL_PHRASES
    monkeypatch.setattr(donor_build, "_make_engine", lambda config: FakeEngine())
    cands = _sources(tmp_path / "src", BASE)
    report = _build(tmp_path, cands, skip_screen=False, recognizer=CycleRecognizer(phrases))
    assert report["published"] is True
    lib = DonorLibrary.load(tmp_path / "donors")
    assert {d.id for d in lib.donors} == {"m01_a", "m02_b", "f01_c"}
    assert all(d.quality["passed"] is True and d.quality["phrases_tested"] == 20 for d in lib.donors)


def test_build_library_screen_failure_beats_prefilled_pass(tmp_path: Path) -> None:
    phrases = donor_build.CONTROL_PHRASES
    fake = {"passed": True, "quality": {"passed": True}, "default_fallback": True, "f0_hz": 999.0}
    cands = _sources(tmp_path / "src", BASE + [("m03_d", "male", 130.0)], m03_d=fake)

    def factory(config: dict[str, Any]) -> FakeEngine:
        return FakeEngine(bad={"p01"} if "m03_d" in config["voice"] else set())

    report = _build(tmp_path, cands, skip_screen=False, engine_factory=factory, recognizer=CycleRecognizer(phrases))
    rows = {r["id"]: r for r in report["candidates"]}
    assert rows["m03_d"]["status"] == "failed_screen" and rows["m03_d"]["passed"] is False
    assert rows["m03_d"]["f0_hz"] != 999.0
    assert report["published"] is True and not DonorLibrary.load(tmp_path / "donors").has("m03_d")
    # select_diverse_donors trusts only the screening verdict
    picked = donor_build.select_diverse_donors([{**_cand("m_x", "male", _vec(1), 120.0, 30.0, passed=False),
                                                 "passed": True}])
    assert picked == []


def test_build_library_duplicate_ids_rejected_before_normalization(tmp_path: Path) -> None:
    cands = _sources(tmp_path / "src", BASE + [("m01_a", "male", 160.0)])
    report = _build(tmp_path, cands)
    statuses = [r["status"] for r in report["candidates"]]
    assert statuses.count("duplicate") == 1 and report["candidates"][-1]["status"] == "duplicate"
    lib = DonorLibrary.load(tmp_path / "donors")
    assert abs(float(lib.get("m01_a").f0_hz or 0) - 110.0) < 6  # the first clip, not the duplicate's


def test_build_library_refuses_incomplete_library(tmp_path: Path) -> None:
    assert _build(tmp_path, _sources(tmp_path / "src", BASE))["published"] is True
    manifest = tmp_path / "donors" / donor_cast.MANIFEST_NAME
    before = manifest.read_bytes()
    report = _build(tmp_path, _sources(tmp_path / "src", BASE[:2]))
    assert report["published"] is False and "female" in report["error"]
    assert manifest.read_bytes() == before
    assert (tmp_path / "work" / donor_build.REPORT_NAME).is_file()
    assert not list((tmp_path).glob(".donors.staging-*"))


def test_build_library_is_append_only_without_allow_replace(tmp_path: Path) -> None:
    assert _build(tmp_path, _sources(tmp_path / "src", BASE))["published"] is True
    manifest = tmp_path / "donors" / donor_cast.MANIFEST_NAME
    # the same build again, and a build that only adds a donor, are fine
    assert _build(tmp_path, _sources(tmp_path / "src", BASE))["published"] is True
    grown = _build(tmp_path, _sources(tmp_path / "src", BASE + [("f02_e", "female", 180.0)]))
    assert grown["published"] is True and DonorLibrary.load(tmp_path / "donors").has("f02_e")
    before = manifest.read_bytes()
    # a donor removed
    removed = _build(tmp_path, _sources(tmp_path / "src", (BASE + [("f02_e", "female", 180.0)])[1:]))
    assert removed["published"] is False and "m01_a would be removed" in removed["error"]
    # a donor's clip changed
    changed_spec = [("m01_a", "male", 125.0)] + BASE[1:] + [("f02_e", "female", 180.0)]
    changed = _build(tmp_path, _sources(tmp_path / "src", changed_spec))
    assert changed["published"] is False and "m01_a" in changed["error"]
    assert manifest.read_bytes() == before
    replaced = _build(tmp_path, _sources(tmp_path / "src", changed_spec), allow_replace=True)
    assert replaced["published"] is True and manifest.read_bytes() != before


def test_main_returns_1_when_not_published(tmp_path: Path) -> None:
    cands = _sources(tmp_path / "src", BASE[:2])
    path = tmp_path / "src" / "candidates.json"
    path.write_text(json.dumps(cands, ensure_ascii=False), encoding="utf-8")
    code = donor_build.main(["--candidates-json", str(path), "--out-dir", str(tmp_path / "donors"), "--work-dir",
                             str(tmp_path / "work"), "--skip-screen", "--no-models", "--device", "cpu"])
    assert code == 1 and not (tmp_path / "donors" / donor_cast.MANIFEST_NAME).exists()


@pytest.mark.parametrize("cand,entry", [
    ({"id": "m01-jeff-probst"}, "jeff probst"),
    ({"id": "f01_sandra_diaz_twine"}, "sandra diaz-twine"),
    ({"id": "x", "name": "JeffProbst"}, "jeff probst"),
    ({"id": "m02.boston.rob"}, "boston rob"),
    ({"id": "x", "source": "interview_PhilKeoghan_2020.wav"}, "phil keoghan"),
    ({"id": "x", "name": "Stephenie LaGrossa Kendrick"}, "stephenie lagrossa kendrick"),
])
def test_denylist_normalizes_punctuation_and_camel_case(cand: dict[str, Any], entry: str) -> None:
    assert donor_build.denied_identity(cand) == entry


def test_select_diverse_donors_unknown_embedding_is_not_max_distance() -> None:
    cands = [
        _cand("m_a", "male", _vec(1, 0), 120.0, 40.0, cer=0.0),
        _cand("m_empty", "male", [], 120.0, 40.0),
        _cand("m_nan", "male", [math.nan, 1.0] + [0.0] * 6, 120.0, 40.0),
        _cand("m_far", "male", _vec(0.3, 1), 120.0, 40.0),  # cos ~0.29 to m_a: diversity ~0.71 > 0.5
    ]
    picked = donor_build.select_diverse_donors(cands, per_gender=2)
    assert [c["id"] for c in picked] == ["m_a", "m_far"]
    assert donor_build._f0({"f0_hz": True}) is None and donor_build._age({"age": True}) is None


def test_normalize_donor_clip_duration_limits(tmp_path: Path) -> None:
    long_src, short_src = tmp_path / "long.wav", tmp_path / "short.wav"
    _tone(long_src, 140.0, 13.0, rate=16_000)
    _tone(short_src, 140.0, 2.0, rate=16_000)
    with pytest.raises(ValueError, match="more than 12"):
        donor_build.normalize_donor_clip(long_src, tmp_path / "o" / "a.wav", "Привет.")
    assert donor_build.normalize_donor_clip(long_src, tmp_path / "o" / "b.wav", "Привет.", max_s=20.0) > 12.0
    with pytest.raises(ValueError, match="less than 3"):
        donor_build.normalize_donor_clip(short_src, tmp_path / "o" / "c.wav", "Привет.", min_s=3.0)
