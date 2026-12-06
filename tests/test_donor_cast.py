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
    single_drop = donor_build.screen_candidate(tmp_path / "ref.wav", engine=FakeEngine(),
                                               recognizer=EchoRecognizer(phrases, drop={4}), cache_dir=tmp_path / "a1")
    assert single_drop["word_loss_lines"] == 1 and single_drop["word_loss_rate"] == 0.05
    assert single_drop["passed"] is True  # single-attempt default tolerates up to 10% (2/20)
    lossy = donor_build.screen_candidate(tmp_path / "ref.wav", engine=FakeEngine(),
                                         recognizer=EchoRecognizer(phrases, drop={1, 4, 7}), cache_dir=tmp_path / "a")
    assert lossy["word_loss_lines"] == 3 and lossy["word_loss_rate"] == 0.15 and lossy["passed"] is False
    broken = donor_build.screen_candidate(tmp_path / "ref.wav", engine=FakeEngine(bad={"p03"}),
                                          recognizer=EchoRecognizer(phrases), cache_dir=tmp_path / "b")
    assert broken["errors"] == 1 and broken["passed"] is False
    loose = donor_build.screen_candidate(tmp_path / "ref.wav", engine=FakeEngine(),
                                         recognizer=EchoRecognizer(phrases, drop={1, 4, 7}), cache_dir=tmp_path / "d",
                                         thresholds={"max_word_loss_rate": 0.2, "max_mean_cer": 0.2})
    assert loose["passed"] is True


def test_actionable_screen_flags_ignores_info_and_short_sibilant_tail() -> None:
    from types import SimpleNamespace

    q_info = SimpleNamespace(retry_flags=[], flags=["sub_rumble", "abrupt_end"], metrics={})
    assert donor_build._actionable_screen_flags(q_info) == []
    q_sibilant = SimpleNamespace(retry_flags=["tail_noise"], flags=["tail_noise"],
                                 metrics={"tail_noise": {"after_speech_s": 0.22}})
    assert donor_build._actionable_screen_flags(q_sibilant) == []
    q_long_tail = SimpleNamespace(retry_flags=["tail_noise"], flags=["tail_noise"],
                                  metrics={"tail_noise": {"after_speech_s": 0.45}})
    assert donor_build._actionable_screen_flags(q_long_tail) == ["tail_noise"]
    q_clip = SimpleNamespace(retry_flags=["clipping", "tail_noise"], flags=["clipping", "tail_noise"],
                             metrics={"tail_noise": {"after_speech_s": 0.15}})
    assert donor_build._actionable_screen_flags(q_clip) == ["clipping"]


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


# ---------------------------------------------------------------------------------------------------- Voice Twin v2


def _v2_row(donor_id: str, gender: str, f0: float, *, emb: list[float] | None = None,
            wavlm: list[float] | None = None, egemaps: list[float] | None = None, vtl: float | None = 16.0,
            age: float = 40.0, **extra: Any) -> dict[str, Any]:
    return {"id": donor_id, "gender": gender, "f0_hz": f0, "f0_p10_hz": f0 * 0.9, "f0_p90_hz": f0 * 1.1,
            "f0_iqr_st": 2.0, "vtl_cm": vtl, "age": age, "arousal": 0.4,
            "embedding": emb or _vec(1, 0, 0), "wavlm": wavlm or _vec(0, 1, 0, dim=4),
            "egemaps": egemaps or [1.0, 1.0, 1.0], "qc_score": 0.9, "out_nisqa_mean": 4.4, **extra}


def make_v2_library(folder: Path, rows: list[dict[str, Any]], **top: Any) -> Path:
    make_library(folder, rows)
    path = folder / donor_cast.MANIFEST_NAME
    data = json.loads(path.read_text(encoding="utf-8"))
    # the eGeMAPS key list is left unstated (trusted): the test vectors are short, not the real 24 features
    data.update({"schema": donor_cast.SCHEMA_V2, "wavlm_model": "microsoft/wavlm-large", "wavlm_layers": [3], **top})
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return folder


def _pool(n: int, gender: str = "male", start: float = 80.0, step_st: float = 1.0) -> list[dict[str, Any]]:
    rows = [_v2_row(f"{gender[0]}{i:02d}", gender, round(start * 2 ** (i * step_st / 12), 2)) for i in range(n)]
    other = "female" if gender == "male" else "male"
    rows.append(_v2_row(f"{other[0]}99", other, 200.0 if other == "female" else 110.0))
    rows[0]["default_fallback"] = True
    rows[-1]["default_fallback"] = True
    return rows


def test_v2_manifest_loads_every_field(tmp_path: Path) -> None:
    rows = _pool(3)
    rows[1]["synth_profile"] = {"f0_median_hz": 99.0, "wavlm": _vec(0, 0, 1, dim=4)}
    folder = make_v2_library(tmp_path / "lib", rows, language_means={"en": {"wavlm": [0.1, 0.0, 0.0, 0.0]}})
    lib = DonorLibrary.load(folder)
    assert lib.schema == donor_cast.SCHEMA_V2 and lib.wavlm_layers == (3,) and lib.egemaps_keys == ()
    d = lib.get("m01")
    assert d.f0_p10_hz == pytest.approx(d.f0_hz * 0.9) and d.vtl_cm == 16.0 and d.qc_score == 0.9
    assert d.wavlm.size == 4 and d.egemaps.tolist() == [1.0, 1.0, 1.0] and d.synth_profile["f0_median_hz"] == 99.0
    assert "en" in lib.language_means and set(lib.language_means["ru"]) == {"wavlm", "embedding"}
    assert set(lib.egemaps_stats) == {"mean", "std"} and lib.has_twin_features()
    assert donor_cast._donor_value(d, "f0_median_hz") == 99.0  # closed loop first
    assert donor_cast._donor_value(lib.get("m00"), "f0_median_hz") == lib.get("m00").f0_hz


def test_v1_manifest_still_loads_and_matches_as_before(tmp_path: Path) -> None:
    folder = make_library(tmp_path / "lib")
    _rewrite_manifest(folder, schema=donor_cast.SCHEMA_V1)
    lib = DonorLibrary.load(folder)
    assert lib.schema == donor_cast.SCHEMA_V1 and not lib.has_twin_features() and not lib.egemaps_stats
    target = {"embedding": _vec(0, 1, 0), "f0_median_hz": 92.0, "age": 58.0, "wavlm": [1.0, 0.0],
              "egemaps": [1.0], "vtl_cm": 17.0}
    donor, info = lib.pick_donor("male", target_profile=target)
    assert donor.id == "m02_low" and info["twin"] == "v1" and info["spec"] == "ref:m02_low"
    assert info["cos"] == pytest.approx(1.0) and "components" not in info
    _rewrite_manifest(folder, schema="espeech-donors-v9")
    with pytest.raises(ValueError, match="schema must be one of"):
        DonorLibrary.load(folder)


@pytest.mark.parametrize("bad", [{"wavlm": ["x"]}, {"egemaps": [1.0, float("nan")]}, {"vtl_cm": True},
                                 {"synth_profile": [1]}, {"manner_clips": {"Bad Name": {"wav": "x.wav"}}},
                                 {"manner_clips": {"calm": {"wav": "../escape.wav"}}}])
def test_v2_manifest_rejects_bad_fields(tmp_path: Path, bad: dict[str, Any]) -> None:
    rows = _pool(2)
    rows[0].update(bad)
    folder = make_v2_library(tmp_path / "lib", rows)
    with pytest.raises((ValueError, FileNotFoundError)):
        DonorLibrary.load(folder)


def test_pitch_gate_widens_until_enough_candidates(tmp_path: Path) -> None:
    lib = DonorLibrary.load(make_v2_library(tmp_path / "lib", _pool(10, step_st=1.0)))  # 80 Hz .. +9 st
    males = lib.by_gender("male")
    gated, width = donor_cast.pitch_gate(males, 80.0)
    assert width == 4.0 and {d.id for d in gated} == {"m00", "m01", "m02", "m03", "m04"}  # +-3 st had only 4
    wide, _ = donor_cast.pitch_gate(males, 80.0 * 2 ** (4.5 / 12))
    assert len(wide) >= 5 and all(abs(12 * math.log2(d.f0_hz / 80.0) - 4.5) <= 3.0 for d in wide)
    assert donor_cast.pitch_gate(males, None) == (males, None)
    few, few_width = donor_cast.pitch_gate(males[:3], 300.0)  # a small pool: widened until all 3 remain
    assert len(few) == 3 and few_width is not None and few_width > 12


def test_pick_donor_v2_respects_the_pitch_gate(tmp_path: Path) -> None:
    rows = _pool(10, step_st=1.0)
    rows[9]["embedding"] = _vec(0, 1, 0)  # the voice-print twin of the target, but 9 semitones too high
    lib = DonorLibrary.load(make_v2_library(tmp_path / "lib", rows))
    target = {"embedding": _vec(0, 1, 0), "f0_median_hz": 80.0, "f0_p10_hz": 72.0, "f0_p90_hz": 88.0,
              "wavlm": _vec(0, 1, 0, dim=4)}
    donor, info = lib.pick_donor("male", target_profile=target)
    assert donor.id != "m09" and info["twin"] == "v2" and info["pitch_gate_st"] == 4.0
    assert info["excluded_by_pitch"] == 5 and set(info["components"]) >= {"wavlm", "embedding", "pitch"}


def test_pick_donor_v2_language_centring(tmp_path: Path) -> None:
    """Raw cosine prefers donor A (it shares the language direction); after centring donor B is the twin."""
    lang = np.asarray([3.0, 0.0, 0.0, 0.0])
    a = (lang + np.asarray([0.0, 0.0, 1.0, 0.0])).tolist()
    b = (lang + np.asarray([0.0, 1.0, 0.0, 0.0])).tolist()
    rows = [_v2_row("m_a", "male", 110.0, wavlm=a, default_fallback=True), _v2_row("m_b", "male", 110.0, wavlm=b),
            _v2_row("f_x", "female", 210.0, default_fallback=True)]
    ru_mean = (lang + np.asarray([0.0, 0.5, 0.5, 0.0])).tolist()
    en_mean = [0.0, 0.0, 1.0, 3.0]  # the English direction happens to lean towards A's timbre
    lib = DonorLibrary.load(make_v2_library(tmp_path / "lib", rows, language_means={
        "ru": {"wavlm": ru_mean}, "en": {"wavlm": en_mean}}))
    target = {"wavlm": [0.0, 0.6, 1.0, 3.0], "f0_median_hz": 110.0}  # English direction + B's timbre
    raw, raw_info = lib.pick_donor("male", target_profile=target)
    assert raw.id == "m_a" and "centred" not in raw_info  # no target-language mean: not centred
    centred, info = lib.pick_donor("male", target_profile=target, target_language="en")
    assert centred.id == "m_b" and info["centred"] == ["wavlm"]
    explicit, _ = lib.pick_donor("male", target_profile=target, target_means={"wavlm": en_mean})
    assert explicit.id == "m_b"  # an episode-computed mean works the same


def test_pick_donor_v2_egemaps_and_vtl(tmp_path: Path) -> None:
    rows = [_v2_row("m_near", "male", 110.0, egemaps=[1.0, 2.0, 3.0], vtl=17.0, default_fallback=True),
            _v2_row("m_far", "male", 110.0, egemaps=[3.0, 0.0, 9.0], vtl=13.0),
            _v2_row("m_mid", "male", 110.0, egemaps=[2.0, 1.0, 6.0], vtl=15.0),
            _v2_row("f_x", "female", 210.0, default_fallback=True)]
    lib = DonorLibrary.load(make_v2_library(tmp_path / "lib", rows))
    donor, info = lib.pick_donor("male", target_profile={"egemaps": [1.1, 2.0, 3.2], "vtl_cm": 17.2,
                                                         "f0_median_hz": 110.0})
    assert donor.id == "m_near" and info["components"]["egemaps"] > 0.5 and info["components"]["vtl"] > 0.8
    donor, _ = lib.pick_donor("male", target_profile={"egemaps": [2.9, 0.1, 8.8], "vtl_cm": 13.1,
                                                      "f0_median_hz": 110.0})
    assert donor.id == "m_far"


def test_pick_donor_v2_prefers_the_closed_loop_profile(tmp_path: Path) -> None:
    """Donor A's clip is at the target's pitch but ESpeech makes it 5 semitones higher; B's takes hit the pitch."""
    rows = [_v2_row("m_a", "male", 100.0, default_fallback=True,
                    synth_profile={"f0_median_hz": 134.0, "f0_p10_hz": 120.0, "f0_p90_hz": 150.0}),
            _v2_row("m_b", "male", 125.0, synth_profile={"f0_median_hz": 101.0, "f0_p10_hz": 91.0,
                                                         "f0_p90_hz": 111.0}),
            _v2_row("f_x", "female", 210.0, default_fallback=True)]
    lib = DonorLibrary.load(make_v2_library(tmp_path / "lib", rows))
    donor, info = lib.pick_donor("male", target_profile={"f0_median_hz": 100.0, "f0_p10_hz": 90.0,
                                                         "f0_p90_hz": 110.0, "wavlm": _vec(0, 1, 0, dim=4)})
    assert donor.id == "m_b" and info["components"]["pitch"] > 0.9


def test_pick_donor_age_gate_only_in_large_pools(tmp_path: Path) -> None:
    rows = _pool(12, step_st=0.1)
    for i, row in enumerate(rows[:12]):
        row["age"] = 25.0 if i < 6 else 65.0
    rows[11]["wavlm"] = _vec(0, 0, 0, 1, dim=4)  # the timbre twin is old
    lib = DonorLibrary.load(make_v2_library(tmp_path / "lib", rows))
    donor, info = lib.pick_donor("male", target_profile={"f0_median_hz": 82.0, "age": 24.0,
                                                         "wavlm": _vec(0, 0, 0, 1, dim=4)})
    assert donor.age == 25.0 and info["excluded_by_age"] == 6
    small = DonorLibrary.load(make_v2_library(tmp_path / "small", _pool(3)))
    _, small_info = small.pick_donor("male", target_profile={"f0_median_hz": 82.0, "age": 24.0, "vtl_cm": 16.0})
    assert small_info["excluded_by_age"] == 0


def _manner_library(tmp_path: Path) -> Path:
    rows = _pool(2)
    folder = make_v2_library(tmp_path / "lib", rows)
    for name in ("calm", "energetic"):
        _tone(folder / f"m00.{name}.wav", 100.0, 0.3)
        (folder / f"m00.{name}.wav").with_suffix(".txt").write_text("Эй!\n", encoding="utf-8")
    data = json.loads((folder / donor_cast.MANIFEST_NAME).read_text(encoding="utf-8"))
    data["donors"][0]["manner_clips"] = {"calm": {"wav": "m00.calm.wav", "arousal": 0.35},
                                         "energetic": {"wav": "m00.energetic.wav", "arousal": 0.8}}
    (folder / donor_cast.MANIFEST_NAME).write_text(json.dumps(data), encoding="utf-8")
    return folder


def test_manner_clip_follows_the_target_arousal(tmp_path: Path) -> None:
    folder = _manner_library(tmp_path)
    lib = DonorLibrary.load(folder)
    donor = lib.get("m00")
    assert donor_cast.select_manner(donor, 0.85) == "energetic"
    assert donor_cast.select_manner(donor, 0.3) == "calm"
    assert donor_cast.select_manner(donor, None) is None and donor_cast.select_manner(lib.get("m01"), 0.9) is None
    assert donor_cast.select_manner(donor, 0.575) == "calm"  # a tie goes to calm
    _, info = lib.pick_donor("male", target_profile={"f0_median_hz": 80.0, "arousal": 0.9, "vtl_cm": 16.0})
    assert info["spec"] == "ref:m00@energetic" and info["manner"] == "energetic"
    donor_cast._CACHE.clear()
    path = donor_cast.resolve_ref("ref:m00@energetic", folder)
    assert path.name == "m00.energetic.wav"
    assert donor_cast.resolve_ref("ref:m00@whisper", folder).name == "m00.wav"  # gone manner: the main clip
    assert lib.find_by_wav(path).id == "m00" and lib.spec_of_wav(path) == "ref:m00@energetic"
    assert lib.spec_of_wav(folder / "m00.wav") == "ref:m00" and lib.spec_of_wav(tmp_path / "x.wav") is None
    assert donor_cast.parse_ref("ref:m00@energetic") == ("m00", "energetic")
    assert donor_cast.parse_ref_id("ref:m00@energetic") == "m00"
    with pytest.raises(ValueError):
        donor_cast.parse_ref("ref:m00@Bad Manner")


def test_assign_keeps_a_season_persons_manner_voice(tmp_path: Path) -> None:
    lib = DonorLibrary.load(_manner_library(tmp_path))
    standins: dict[str, dict[str, Any]] = {}
    cards = [{"id": "S1", "name": "Loud Larry", "gender": "male"}]
    subs = [{"speaker": "S1", "start": 0, "end": 3000}]
    profiles = {"S1": {"f0_median_hz": 80.0, "arousal": 0.85, "vtl_cm": 16.0}}
    mapping, info, changed = donor_cast.assign_episode_donors(tmp_path, {"S1": "male"}, library=lib,
                                                              standins=standins, cards=cards, subs=subs,
                                                              speaker_profiles=profiles)
    assert changed and mapping["S1"] == "ref:m00@energetic" and standins["Loud Larry"]["voice"] == "ref:m00@energetic"
    again, info2, _ = donor_cast.assign_episode_donors(tmp_path, {"S1": "male"}, library=lib, standins=standins,
                                                       cards=cards, subs=subs)
    assert again["S1"] == "ref:m00@energetic" and info2["S1"]["kind"] == "standin_kept"


def test_episode_language_means() -> None:
    profiles = [{"wavlm": [1.0, float(i)], "embedding": None} for i in range(6)]
    means = donor_cast.episode_language_means(profiles)
    assert set(means) == {"wavlm"} and means["wavlm"].shape == (2,)
    assert donor_cast.episode_language_means(profiles[:5]) == {}


# ---------------------------------------------------------------------------------------------------- line twins


def _line(start_s: float, speaker: str, f0: float | None, *, gender: str = "male", seconds: float = 2.0,
          reason: str = "gender_by_voice", wavlm: list[float] | None = None) -> donor_cast.LineTarget:
    profile = None if f0 is None else {"duration_s": seconds, "voiced_s": seconds * 0.6, "f0_median_hz": f0,
                                       "f0_p10_hz": f0 * 0.9, "f0_p90_hz": f0 * 1.1, "vtl_cm": 16.0,
                                       "wavlm": wavlm or _vec(0, 1, 0, dim=4), "arousal": 0.4}
    key = (int(start_s * 1000), int((start_s + seconds) * 1000))
    return donor_cast.LineTarget(key=key, gender=gender, speaker=speaker, reason=reason, profile=profile)


def test_group_line_targets() -> None:
    lines = [_line(0, "S1", 100.0), _line(5, "S1", 104.0), _line(10, "S1", 180.0),  # a jump in pitch: new group
             _line(14, "S1", 182.0), _line(60, "S1", 180.0),  # 46 s later: new group
             _line(62, "", 120.0), _line(63, "", 121.0),  # no speaker: alone
             _line(64, "S2", None), _line(65, "S2", 150.0, gender="female")]  # other gender: new group
    groups = donor_cast.group_line_targets(lines)
    assert [len(g) for g in groups] == [2, 2, 1, 1, 1, 1, 1]


def test_assign_line_donors_gives_each_person_their_own_twin(tmp_path: Path) -> None:
    rows = _pool(10, step_st=1.5)
    lib = DonorLibrary.load(make_v2_library(tmp_path / "lib", rows))
    lines = [_line(0, "S1", 82.0), _line(4, "S1", 83.0),  # a low man heard on a woman's cluster
             _line(100, "S2", 180.0), _line(103, "S2", 178.0),  # a high man
             _line(200, "S3", None)]  # too short to profile: keeps the default voice
    refs, infos = donor_cast.assign_line_donors(lines, library=lib)
    assert lines[4].key not in refs
    low, high = refs[lines[0].key], refs[lines[2].key]
    assert refs[lines[1].key] == low and refs[lines[3].key] == high and low != high
    assert lib.get(donor_cast.parse_ref_id(low)).f0_hz < lib.get(donor_cast.parse_ref_id(high)).f0_hz
    info = infos[lines[0].key]
    assert info["kind"] == "line_twin" and info["reason"] == "gender_by_voice" and info["group_lines"] == 2
    assert info["twin"] == "v2"


def test_assign_line_donors_avoids_the_scene_and_the_leads(tmp_path: Path) -> None:
    rows = _pool(6, step_st=0.5)
    rows[0]["embedding"] = _vec(0, 0, 0, 0, 1)  # a lead's voice
    lib = DonorLibrary.load(make_v2_library(tmp_path / "lib", rows))
    target = _line(10, "S1", 80.0)
    refs, _ = donor_cast.assign_line_donors([target], library=lib, hero_embeddings=[np.asarray(_vec(0, 0, 0, 0, 1))])
    first = donor_cast.parse_ref_id(refs[target.key])
    assert first != "m00"
    subs = [{"speaker": "S7", "start": 12_000, "end": 14_000}]
    refs2, info2 = donor_cast.assign_line_donors([target], library=lib,
                                                 hero_embeddings=[np.asarray(_vec(0, 0, 0, 0, 1))],
                                                 speaker_donors={"S7": f"ref:{first}"}, subs=subs)
    assert donor_cast.parse_ref_id(refs2[target.key]) not in (first, "m00")
    assert info2[target.key]["excluded_by_scene"] == 1
    far = [{"speaker": "S7", "start": 500_000, "end": 501_000}]
    refs3, _ = donor_cast.assign_line_donors([target], library=lib, hero_embeddings=[np.asarray(_vec(0, 0, 0, 0, 1))],
                                             speaker_donors={"S7": f"ref:{first}"}, subs=far)
    assert donor_cast.parse_ref_id(refs3[target.key]) == first


def test_extract_speaker_profiles_uses_clean_spans() -> None:
    calls: list[list[tuple[float, float]]] = []

    class Profiler:
        def profile_spans(self, audio: np.ndarray, spans: list[tuple[float, float]], *, sample_rate: int,
                          offset_s: float) -> dict[str, Any]:
            calls.append(spans)
            return {"f0_median_hz": 100.0, "spans": len(spans)}

    subs = [{"speaker": "A", "start": 0, "end": 3000}, {"speaker": "B", "start": 2000, "end": 6000},
            {"speaker": "C", "start": 7000, "end": 7400}]
    out = donor_cast.extract_speaker_profiles(np.zeros(16_000 * 10), 16_000, ["A", "B", "C"], subs=subs,
                                              profiler=Profiler())
    assert set(out) == {"A", "B"} and calls == [[(0.0, 2.0)], [(3.0, 6.0)]]  # C: under a second


# ---------------------------------------------------------------------------------------------------- builder v2


@dataclass
class _QC:
    passed: bool
    reasons: list[str]
    quality_score: float


@dataclass
class _OutQC:
    passed: bool
    reasons: list[str]
    mean_mos: float | None
    min_mos: float | None


class FakeQC:
    """Studio gate stand-in: clips whose name holds ``bad`` fail; takes of donors in ``bad_outputs`` fail."""

    def __init__(self, bad_outputs: set[str] | None = None) -> None:
        self.assessed: list[str] = []
        self.outputs: list[int] = []
        self.bad_outputs = bad_outputs or set()

    def assess(self, path: Path) -> _QC:
        self.assessed.append(Path(path).name)
        if "bad" in Path(path).name:
            return _QC(False, ["c50_low: 30 dB < 45 dB"], 0.2)
        return _QC(True, [], 0.8 if "m01" in Path(path).name else 0.6)

    def assess_outputs(self, paths: list[Path]) -> _OutQC:
        self.outputs.append(len(paths))
        if any(b in str(paths[0]) for b in self.bad_outputs):
            return _OutQC(False, ["output_nisqa_mean_low: 3.50 < 4.00"], 3.5, 3.1)
        return _OutQC(True, [], 4.5, 4.1)


class FakeProfiler:
    def __init__(self) -> None:
        self.calls = 0
        self.closed = 0

    def profile(self, audio: np.ndarray, rate: int) -> Any:
        from stt.voice_profile import VoiceProfile

        self.calls += 1
        loud = float(np.abs(audio).max(initial=0.0))
        peak_hz = float(np.argmax(np.abs(np.fft.rfft(audio))) * rate / max(audio.size, 1))
        angle = peak_hz / 20.0  # different tones -> different voice prints, so diversity keeps them
        return VoiceProfile(duration_s=audio.size / rate, voiced_s=audio.size / rate * 0.8, f0_median_hz=150.0,
                            f0_p10_hz=140.0, f0_p90_hz=160.0, f0_iqr_st=1.0, vtl_cm=16.0, egemaps=[loud, 1.0],
                            wavlm=[1.0, 0.0], embedding=[math.cos(angle), math.sin(angle)], arousal=0.9 if 135.0 < peak_hz < 145.0 else 0.3, age=30.0)

    def close(self) -> None:
        self.closed += 1


def test_build_library_v2_gates_profiles_and_writes_manner_clips(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    cands = []
    for cid, gender, f0 in (("m01_a", "male", 110.0), ("m02_b", "male", 150.0), ("m03_bad", "male", 130.0),
                            ("f01_c", "female", 210.0), ("f02_d", "female", 230.0)):
        _tone(src / f"{cid}.wav", f0, 2.0, rate=16_000)
        cands.append({"id": cid, "gender": gender, "wav": f"{cid}.wav", "text": "Привет, как дела?",
                      "source": "test", "license": "cc0-1.0"})
    _tone(src / "m01_loud.wav", 140.0, 2.0, rate=16_000, amp=0.9)  # normalized: "energy" = 140 Hz
    _tone(src / "m01_bad_whisper.wav", 110.0, 2.0, rate=16_000)
    cands[0]["manner_clips"] = {"energetic": {"wav": "m01_loud.wav", "text": "Давай!"},
                                "whisper": {"wav": "m01_bad_whisper.wav"}}
    cands[0]["qc_score"] = 1.0  # a measured field: a candidate list cannot pre-fill it
    qc, profiler = FakeQC(bad_outputs={"f02_d"}), FakeProfiler()
    engine = FakeEngine()
    out = tmp_path / "donors"
    report = donor_build.build_library(
        cands, out_dir=out, work_dir=tmp_path / "work", base_dir=src, qc=qc, profiler=profiler,
        engine_factory=lambda config: engine, recognizer=CycleRecognizer(donor_build.CONTROL_PHRASES),
        language_means={"en": {"wavlm": [0.5, 0.5]}, "ru": {"wavlm": [9.0, 9.0]}})
    rows = {r["id"]: r for r in report["candidates"]}
    assert rows["m03_bad"]["status"] == "qc_failed" and "m03_bad.wav" in qc.assessed
    assert rows["f02_d"]["status"] == "failed_screen"  # its ESpeech takes failed the output NISQA
    assert rows["m01_a"]["manner"] == {"energetic": "kept", "whisper": "qc_failed: c50_low: 30 dB < 45 dB"}
    assert report["published"] is True and profiler.closed >= 1
    lib = DonorLibrary.load(out)
    assert lib.schema == donor_cast.SCHEMA_V2 and {d.id for d in lib.donors} == {"m01_a", "m02_b", "f01_c"}
    m01 = lib.get("m01_a")
    assert m01.qc_score == 0.8 and m01.out_nisqa_mean == 4.5 and m01.vtl_cm == 16.0 and m01.f0_hz == 150.0
    assert m01.synth_profile["takes"] == 20 and m01.synth_profile["f0_median_hz"] == 150.0
    assert set(m01.manner_clips) == {"calm", "energetic"}
    # the arousal of a manner clip is the one of its ESpeech takes (closed loop; the fake takes are calm tones),
    # the clip's own is kept beside it; the energetic clip was screened like the main clip
    assert m01.manner_clips["energetic"].wav == "m01_a.energetic.wav" and m01.manner_clips["energetic"].arousal == 0.3
    energetic = json.loads((out / donor_cast.MANIFEST_NAME).read_text(encoding="utf-8"))["donors"]
    energetic = next(d for d in energetic if d["id"] == "m01_a")["manner_clips"]["energetic"]
    assert energetic["clip_arousal"] == 0.9 and energetic["arousal_source"] == "synth"
    assert energetic["quality"]["mean_cer"] == 0.0 and energetic["quality"]["out_nisqa_mean"] == 4.5
    assert m01.manner_clips["calm"].wav == "m01_a.wav" and (out / "m01_a.energetic.txt").is_file()
    assert m01.default_fallback  # the cleanest male (qc_score 0.8 vs 0.6)
    assert set(lib.language_means) == {"en", "ru"} and lib.language_means["ru"]["wavlm"].tolist() != [9.0, 9.0]
    assert lib.egemaps_stats["mean"].size == 2
    manifest = json.loads((out / donor_cast.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["wavlm_layers"] == [3] and len(manifest["egemaps_keys"]) == 24


def test_replace_problems_cover_manner_clips(tmp_path: Path) -> None:
    old = _manner_library(tmp_path / "old")
    new = _manner_library(tmp_path / "new")
    assert donor_build.replace_problems(new, old) == []
    _tone(new / "m00.energetic.wav", 300.0, 0.3)
    assert donor_build.replace_problems(new, old) == ["donor m00: m00.energetic.wav would change"]
    data = json.loads((new / donor_cast.MANIFEST_NAME).read_text(encoding="utf-8"))
    del data["donors"][0]["manner_clips"]["energetic"]
    (new / donor_cast.MANIFEST_NAME).write_text(json.dumps(data), encoding="utf-8")
    assert "donor m00: manner clip energetic would be removed" in donor_build.replace_problems(new, old)


def test_clean_score_uses_studio_measures() -> None:
    base = {"quality": {"word_loss_rate": 0.0, "mean_cer": 0.0, "flagged_rate": 0.0}}
    assert donor_build._clean(base) == 1.0
    assert donor_build._clean({**base, "qc_score": 0.5, "out_nisqa_mean": 4.0}) == pytest.approx((1.0 + 0.5 + 0.5) / 3)


# ---------------------------------------------------------------------------------------------------- fix pack B

# the first two rows of exp_m7_w2_pool/donor_build_candidates.json (wav paths made local)
FLAT_ROWS: list[dict[str, Any]] = [
    {"id": "rvoices_male_stepanov_sasha__calm", "gender": "male",
     "wav": "rvoices_male_stepanov_sasha__calm.wav",
     "text": "Параллельно подрабатывая где придётся. И только в 19 лет смог поступить в местный университет.",
     "source": "nerualdreming/russia_voices",
     "license": "other: non-commercial research only, third-party rights retained",
     "name": "Саша Степанов", "donor_id": "rvoices_male_stepanov_sasha", "manner": "calm"},
    {"id": "rvoices_male_stepanov_sasha__energetic", "gender": "male",
     "wav": "rvoices_male_stepanov_sasha__energetic.wav",
     "text": "Они долгие годы были друзьями по переписке, несколько раз навещали друг друга, а отец семейства даже "
             "помогал Джеку деньгами.",
     "source": "nerualdreming/russia_voices",
     "license": "other: non-commercial research only, third-party rights retained",
     "name": "Саша Степанов", "donor_id": "rvoices_male_stepanov_sasha", "manner": "energetic"},
]


def test_group_candidates_turns_flat_manner_rows_into_one_donor() -> None:
    plain = {"id": "f01_c", "gender": "female", "wav": "f.wav", "text": "Привет."}
    grouped = donor_build.group_candidates([FLAT_ROWS[1], plain, FLAT_ROWS[0]])
    assert [g["id"] for g in grouped] == ["rvoices_male_stepanov_sasha", "f01_c"]  # first row's place kept
    sasha = grouped[0]
    assert sasha["wav"] == FLAT_ROWS[0]["wav"] and sasha["text"] == FLAT_ROWS[0]["text"]  # calm is the main clip
    assert sasha["main_manner"] == "calm" and "manner" not in sasha and "donor_id" not in sasha
    assert sasha["manner_clips"] == {"energetic": {"wav": FLAT_ROWS[1]["wav"], "text": FLAT_ROWS[1]["text"]}}
    assert grouped[1] == plain  # plain rows pass unchanged
    nested = {**plain, "id": "f02", "manner_clips": {"energetic": {"wav": "e.wav"}}}
    assert donor_build.group_candidates([nested]) == [nested]
    # no calm row: the first row is the main clip, under its own manner (not a fake "calm")
    loud = [{**FLAT_ROWS[1]}, {**FLAT_ROWS[1], "id": "x__whisper", "manner": "whisper", "wav": "w.wav"}]
    only = donor_build.group_candidates(loud)[0]
    assert only["main_manner"] == "energetic" and set(only["manner_clips"]) == {"whisper"}


@pytest.mark.parametrize("rows, message", [
    ([{"id": "a__calm", "gender": "male", "wav": "a.wav", "manner": "calm"}], "without a donor_id"),
    ([FLAT_ROWS[0], {**FLAT_ROWS[1], "gender": "female"}], "disagree on the gender"),
    ([FLAT_ROWS[0], {**FLAT_ROWS[1], "manner": "calm"}], "more than once"),
    ([{**FLAT_ROWS[0], "manner_clips": {"x": {"wav": "x.wav"}}}], "nest manner_clips"),
])
def test_group_candidates_refuses_ambiguous_rows(rows: list[dict[str, Any]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        donor_build.group_candidates(rows)


def test_group_candidates_denies_the_whole_person() -> None:
    rows = [FLAT_ROWS[0], {**FLAT_ROWS[1], "name": "Jeff Probst"}]  # only the energetic row names him
    assert donor_build.group_candidates(rows)[0]["_denied"] == "jeff probst"


def test_build_library_screens_flat_manner_rows_and_drops_a_failing_clip(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    rows = [dict(r) for r in FLAT_ROWS]
    _tone(src / rows[0]["wav"], 110.0, 2.0, rate=16_000)
    _tone(src / rows[1]["wav"], 140.0, 2.0, rate=16_000)
    for row in rows:
        row["text"] = "Привет, как дела?"
    other = _sources(src, [("m02_b", "male", 150.0), ("f01_c", "female", 210.0)])
    # a second person whose energetic clip passes, for contrast
    _tone(src / "k_calm.wav", 120.0, 2.0, rate=16_000)
    _tone(src / "k_loud.wav", 160.0, 2.0, rate=16_000)
    kolya = [{"id": "k__calm", "donor_id": "kolya", "manner": "calm", "gender": "male", "wav": "k_calm.wav",
              "text": "Привет, как дела?", "source": "test", "license": "cc0-1.0"},
             {"id": "k__energetic", "donor_id": "kolya", "manner": "energetic", "gender": "male",
              "wav": "k_loud.wav", "text": "Давай!", "source": "test", "license": "cc0-1.0"}]
    voices: list[str] = []

    def factory(config: dict[str, Any]) -> FakeEngine:
        voices.append(Path(config["voice"]).name)
        failing = Path(config["voice"]).name == "rvoices_male_stepanov_sasha.energetic.wav"
        return FakeEngine(bad={f"p{i:02d}" for i in range(1, 21)} if failing else set())  # no take at all

    report = donor_build.build_library(rows + kolya + other, out_dir=tmp_path / "donors", work_dir=tmp_path / "work",
                                       base_dir=src, device="cpu", engine_factory=factory,
                                       recognizer=CycleRecognizer(donor_build.CONTROL_PHRASES), per_gender=4)
    assert "rvoices_male_stepanov_sasha.energetic.wav" in voices and "kolya.energetic.wav" in voices  # screened
    by_id = {r["id"]: r for r in report["candidates"]}
    sasha_row = by_id["rvoices_male_stepanov_sasha"]
    assert sasha_row["rows"] == [r["id"] for r in FLAT_ROWS]
    assert sasha_row["manner"]["energetic"].startswith("failed_screen")
    assert by_id["kolya"]["manner"]["energetic"] == "kept"
    assert report["published"] is True
    lib = DonorLibrary.load(tmp_path / "donors")
    assert lib.get("rvoices_male_stepanov_sasha").manner_clips == {}  # never ref:<id>@energetic unscreened
    assert not (tmp_path / "donors" / "rvoices_male_stepanov_sasha.energetic.wav").exists()
    kolya_donor = lib.get("kolya")
    assert set(kolya_donor.manner_clips) == {"calm", "energetic"}
    assert kolya_donor.manner_clips["calm"].wav == "kolya.wav"  # the main clip is not copied as kolya.calm.wav
    assert not (tmp_path / "donors" / "kolya.calm.wav").exists()


def test_library_version_covers_transcripts_manner_clips_and_metadata(tmp_path: Path) -> None:
    folder = _manner_library(tmp_path)
    rows = json.loads((folder / donor_cast.MANIFEST_NAME).read_text(encoding="utf-8"))["donors"]
    base = donor_build.library_version(rows, folder, {"wavlm_layers": [3]})
    assert donor_build.library_version(rows, folder, {"wavlm_layers": [3]}) == base
    (folder / "m00.txt").write_text("Другой текст.\n", encoding="utf-8")  # main transcript
    v_text = donor_build.library_version(rows, folder, {"wavlm_layers": [3]})
    assert v_text != base
    (folder / "m00.energetic.txt").write_text("Ой!\n", encoding="utf-8")  # a manner clip's transcript
    v_manner = donor_build.library_version(rows, folder, {"wavlm_layers": [3]})
    assert v_manner != v_text
    assert donor_build.library_version(rows, folder, {"wavlm_layers": [4]}) != v_manner  # how it was measured


def test_output_names_refuse_a_donor_named_like_a_manner_clip() -> None:
    selected = [{"id": "x", "_manner": {"calm": {"wav": "x.wav"}, "energetic": {"wav": "x.energetic.wav"}}},
                {"id": "x.energetic"}]
    with pytest.raises(ValueError, match="x.energetic.wav"):
        donor_build.output_names(selected)
    assert donor_build.output_names(selected[:1]) == ["x.wav", "x.txt", "x.energetic.wav", "x.energetic.txt"]


def test_build_library_never_lets_one_clip_overwrite_another(tmp_path: Path) -> None:
    cands = _sources(tmp_path / "src", BASE + [("m01_a.energetic", "male", 170.0)])
    cands[0]["manner_clips"] = {"energetic": {"wav": cands[-1]["wav"], "text": "Давай!"}}
    report = _build(tmp_path, cands)
    by_id = {r["id"]: r for r in report["candidates"]}
    assert by_id["m01_a.energetic"]["status"].startswith("name_clash")
    assert by_id["m01_a"]["manner"]["energetic"] == "kept"


def test_build_library_releases_the_input_models_before_screening(tmp_path: Path) -> None:
    events: list[str] = []

    class GpuQC(FakeQC):
        def close_gpu(self) -> None:
            events.append("qc.close_gpu")

    class Profiler(FakeProfiler):
        def close(self) -> None:
            events.append("profiler.close")

    def factory(config: dict[str, Any]) -> FakeEngine:
        events.append("screen")
        return FakeEngine()

    _build(tmp_path, _sources(tmp_path / "src", BASE), skip_screen=False, qc=GpuQC(), profiler=Profiler(),
           engine_factory=factory, recognizer=CycleRecognizer(donor_build.CONTROL_PHRASES))
    first_screen = events.index("screen")
    assert events.index("qc.close_gpu") < first_screen and events.index("profiler.close") < first_screen


def test_main_closes_the_models_when_the_build_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[str] = []

    class Closing:
        def __init__(self, name: str) -> None:
            self.name = name

        def close(self) -> None:
            closed.append(self.name)

    import stt.donor_qc
    import stt.refine_speakers
    import stt.voice
    import stt.voice_profile

    class Age(Closing):
        def __init__(self, device: str) -> None:
            super().__init__("age")

        def load(self) -> None:
            pass

    monkeypatch.setattr(stt.refine_speakers, "make_embedder", lambda *a, **k: (lambda audio: np.ones(4)))
    monkeypatch.setattr(stt.voice, "AgeGenderEstimator", Age)
    monkeypatch.setattr(stt.voice_profile, "VoiceProfiler", lambda *a, **k: Closing("profiler"))
    monkeypatch.setattr(stt.donor_qc, "DonorQCBundle", lambda *a, **k: Closing("qc"))

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(donor_build, "build_library", boom)
    path = tmp_path / "c.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(RuntimeError):
        donor_build.main(["--candidates-json", str(path), "--device", "cpu", "--work-dir", str(tmp_path / "w")])
    assert sorted(closed) == ["age", "profiler", "qc"]


def test_main_refuses_language_means_of_mixed_sizes(tmp_path: Path) -> None:
    cands = tmp_path / "c.json"
    cands.write_text("[]", encoding="utf-8")
    means = tmp_path / "m.json"
    means.write_text(json.dumps({"en": {"wavlm": [0.1, 0.2]}, "ja": {"wavlm": [0.1, 0.2, 0.3]}}), encoding="utf-8")
    with pytest.raises(SystemExit):
        donor_build.main(["--candidates-json", str(cands), "--language-means", str(means), "--no-models"])
    with pytest.raises(ValueError, match="finite numbers"):
        means.write_text(json.dumps({"en": {"wavlm": [0.1, "x"]}}), encoding="utf-8")
        donor_build.load_language_means(means)
    means.write_text(json.dumps({"en": {"wavlm": [0.1, 0.2], "other": 1}}), encoding="utf-8")
    assert donor_build.load_language_means(means) == {"en": {"wavlm": [0.1, 0.2]}}
    from stt.voice_profile import WAVLM_LAYERS, WAVLM_MODEL

    means.write_text(json.dumps({"wavlm_model": WAVLM_MODEL, "wavlm_layers": list(WAVLM_LAYERS),
                                 "embedding_model": donor_cast.EMBEDDING_MODEL, "source": "bench",
                                 "en": {"wavlm": [0.1, 0.2], "n": 48}}), encoding="utf-8")
    assert donor_build.load_language_means(means) == {"en": {"wavlm": [0.1, 0.2]}}
    means.write_text(json.dumps({"wavlm_layers": [99], "en": {"wavlm": [0.1, 0.2]}}), encoding="utf-8")
    with pytest.raises(ValueError, match="wavlm_layers"):
        donor_build.load_language_means(means)
    means.write_text(json.dumps({"wavlm_model": "other/model", "en": {"wavlm": [0.1, 0.2]}}), encoding="utf-8")
    with pytest.raises(ValueError, match="wavlm_model"):
        donor_build.load_language_means(means)
    means.write_text(json.dumps({"embedding_model": "other", "en": {"wavlm": [0.1, 0.2]}}), encoding="utf-8")
    with pytest.raises(ValueError, match="embedding_model"):
        donor_build.load_language_means(means)


def test_stem_profile_wins_over_the_mixed_audio_features(tmp_path: Path) -> None:
    rows = _pool(10, step_st=2.0)  # 80 Hz .. +18 st
    rows[0]["embedding"] = _vec(0, 0, 0, 0, 0, 1)
    rows[-2]["embedding"] = _vec(0, 0, 0, 0, 0, 0, 1)
    lib = DonorLibrary.load(make_v2_library(tmp_path / "lib", rows))
    target = donor_cast.TwinTarget.build({"f0_median_hz": 82.0, "embedding": _vec(0, 0, 0, 0, 0, 1), "age": 30.0},
                                         embedding=_vec(0, 0, 0, 0, 0, 0, 1), f0_hz=230.0, age=70.0)
    assert target.f0_median_hz == 82.0 and target.age == 30.0 and float(target.embedding[5]) == pytest.approx(1.0)
    legacy_only = donor_cast.TwinTarget.build({"vtl_cm": 16.0}, f0_hz=230.0, age=70.0)
    assert legacy_only.f0_median_hz == 230.0 and legacy_only.age == 70.0  # fills what the profile lacks
    cards = [{"id": "S1", "gender": "male"}]
    subs = [{"speaker": "S1", "start": 0, "end": 3000}]
    features = {"S1": {"f0_hz": 230.0, "age": 70.0, "embedding": np.asarray(_vec(0, 0, 0, 0, 0, 0, 1))}}
    profiles = {"S1": {"f0_median_hz": 82.0, "f0_p10_hz": 78.0, "f0_p90_hz": 86.0, "vtl_cm": 16.0, "age": 30.0,
                       "embedding": _vec(0, 0, 0, 0, 0, 1)}}
    mapping, info, _ = donor_cast.assign_episode_donors(tmp_path, {"S1": "male"}, library=lib, standins={},
                                                        cards=cards, subs=subs, speaker_features=features,
                                                        speaker_profiles=profiles)
    picked = lib.get(donor_cast.parse_ref_id(mapping["S1"]))
    assert picked.id == "m00" and info["S1"]["twin"] == "v2"  # the stem's low voice, not the mix's high one


def _alternating(f0_a: float = 100.0) -> list[donor_cast.LineTarget]:
    return [_line(0, "A", f0_a), _line(3, "B", 180.0), _line(6, "A", f0_a + 1.0), _line(9, "B", 181.0)]


def test_alternating_dialogue_keeps_one_voice_per_speaker(tmp_path: Path) -> None:
    lines = _alternating()
    groups = donor_cast.group_line_targets(lines)
    assert [[t.speaker for t in g] for g in groups] == [["A", "A"], ["B", "B"]]
    lib = DonorLibrary.load(make_v2_library(tmp_path / "lib", _pool(10, step_st=1.5)))
    refs, infos = donor_cast.assign_line_donors(lines, library=lib)
    assert refs[lines[0].key] == refs[lines[2].key] and refs[lines[1].key] == refs[lines[3].key]
    assert refs[lines[0].key] != refs[lines[1].key]
    # A again 30 s later (a new group: beyond the 15 s gap, inside the 60 s scene): the same donor, not "the
    # scene's other voice"
    later = [*lines, _line(40, "A", 101.0)]
    refs2, infos2 = donor_cast.assign_line_donors(later, library=lib)
    assert refs2[later[4].key] == refs2[later[0].key] and infos2[later[4].key].get("reused_group") is True
    # ... unless the pitch no longer fits (another person on the same cluster)
    other = [*lines, _line(40, "A", 200.0)]
    refs3, _ = donor_cast.assign_line_donors(other, library=lib)
    assert refs3[other[4].key] != refs3[other[0].key]


def test_alias_clip_whose_transcript_disagrees_is_refused(tmp_path: Path) -> None:
    folder = make_library(tmp_path / "donors")
    (folder / "real.wav").write_bytes((folder / "m02_low.wav").read_bytes())
    (folder / "real.txt").write_text("Совсем другое.\n", encoding="utf-8")
    (folder / "alias.wav").symlink_to(folder / "real.wav")
    (folder / "alias.txt").write_text("Привет.\n", encoding="utf-8")
    _rewrite_donor(folder, "m02_low", wav="alias.wav")
    with pytest.raises(ValueError, match="escapes"):
        DonorLibrary.load(folder)
    (folder / "real.txt").write_text("Привет.\n", encoding="utf-8")  # the same words: fine
    assert DonorLibrary.load(folder).get("m02_low").wav_path == (folder / "real.wav").resolve()
    outside = tmp_path / "outside.txt"
    outside.write_text("Привет.\n", encoding="utf-8")
    (folder / "real.txt").unlink()
    (folder / "real.txt").symlink_to(outside)  # the real clip's transcript escapes the library
    with pytest.raises(ValueError, match="escapes"):
        DonorLibrary.load(folder)


def test_v1_library_keeps_the_exact_v1_selection(tmp_path: Path) -> None:
    rows = [{"id": f"m{i:02d}", "gender": "male", "f0_hz": 100.0 + 2 * i, "age": 40.0, "embedding": _vec(0, -1, 0),
             **({"default_fallback": True} if i == 0 else {})} for i in range(7)]
    rows.append({"id": "m_twin", "gender": "male", "f0_hz": 130.0, "age": 40.0, "embedding": _vec(0, 1, 0)})
    rows.append({"id": "f01", "gender": "female", "f0_hz": 210.0, "default_fallback": True,
                 "embedding": _vec(0, 0, 1)})
    folder = make_library(tmp_path / "lib", rows)
    _rewrite_manifest(folder, schema=donor_cast.SCHEMA_V1)
    lib = DonorLibrary.load(folder)
    # the print says m_twin (4.5 semitones above the target's pitch): v1 weighs it, the 3 st pitch gate drops it
    donor, info = lib.pick_donor("male", target_embedding=np.asarray(_vec(0, 1, 0)), target_f0_hz=100.0,
                                 target_age=40.0)
    assert donor.id == "m_twin" and info["pitch_gate_st"] is None and info["candidates"] == 8
    assert info["excluded_by_pitch"] == 0 and info["excluded_by_age"] == 0 and info["twin"] == "v1"
    _rewrite_manifest(folder, schema=donor_cast.SCHEMA_V2)  # the same donors as v2: the gates apply
    donor_cast._CACHE.clear()
    v2_donor, v2_info = DonorLibrary.load(folder).pick_donor("male", target_embedding=np.asarray(_vec(0, 1, 0)),
                                                             target_f0_hz=100.0, target_age=40.0)
    assert v2_donor.id != "m_twin" and v2_info["excluded_by_pitch"] >= 1


@pytest.mark.parametrize("bad", [{"synth_profile": {"f0_median_hz": -10}},
                                 {"synth_profile": {"vtl_cm": float("inf")}},
                                 {"synth_profile": {"arousal": "high"}},
                                 {"synth_profile": {"wavlm": [1.0, 0.0, 0.0]}},  # another size than the donors'
                                 {"synth_profile": {"embedding": [0.0, 0.0]}},
                                 {"synth_profile": {"takes": 2.5}},
                                 {"wavlm": False}, {"wavlm": 0}, {"wavlm": ""},
                                 {"manner": "calm"}])
def test_v2_manifest_rejects_bad_closed_loop_and_falsy_fields(tmp_path: Path, bad: dict[str, Any]) -> None:
    rows = _pool(2)
    rows[0].update(bad)
    with pytest.raises(ValueError):
        DonorLibrary.load(make_v2_library(tmp_path / "lib", rows))


def test_foreign_wavlm_and_egemaps_spaces_are_switched_off(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    rows = _pool(3)
    rows[1]["synth_profile"] = {"wavlm": _vec(0, 0, 1, dim=4), "egemaps": [2.0, 2.0, 2.0], "f0_median_hz": 99.0}
    folder = make_v2_library(tmp_path / "lib", rows, wavlm_layers=[6], language_means={"en": {"wavlm": _vec(1, dim=4)}})
    with caplog.at_level("WARNING", logger="stt.donor_cast"):
        lib = DonorLibrary.load(folder)
    assert sum("measured differently" in r.message for r in caplog.records) == 1
    assert all(not d.wavlm.size and "wavlm" not in d.synth_profile for d in lib.donors)
    assert "wavlm" not in lib.language_means.get("en", {}) and "wavlm" not in lib.language_means.get("ru", {})
    assert lib.get("m01").egemaps.size == 3 and lib.get("m01").synth_profile["f0_median_hz"] == 99.0  # rest kept
    _, info = lib.pick_donor("male", target_profile={"f0_median_hz": 80.0, "wavlm": _vec(0, 1, dim=4),
                                                      "vtl_cm": 16.0})
    assert "wavlm" not in info["components"]
    keys = make_v2_library(tmp_path / "lib2", _pool(3), egemaps_keys=["x", "y", "z"])
    donor_cast._CACHE.clear()
    lib2 = DonorLibrary.load(keys)
    assert all(not d.egemaps.size for d in lib2.donors) and not lib2.egemaps_stats
    assert lib2.get("m00").wavlm.size == 4


def test_egemaps_z_scores_stay_bounded_with_a_constant_feature(tmp_path: Path) -> None:
    rows = _pool(3)
    for row in rows:
        row["egemaps"] = [1.0, 50.0, 0.0]  # one feature constant over the pool, one near zero
    rows[1]["egemaps"] = [1.0, 50.0, 0.0001]
    lib = DonorLibrary.load(make_v2_library(tmp_path / "lib", rows, egemaps_stats={"mean": [], "std": []}))
    assert set(lib.egemaps_stats) == {"mean", "std"}  # empty stats in the manifest: derived from the donors
    scale = donor_cast.egemaps_scale(np.asarray([1.0, 50.0, 0.0]), np.asarray([1e-6, 1e-6, 1e-6]))
    assert scale.tolist() == pytest.approx([0.05, 2.5, 1e-3])
    target = donor_cast.TwinTarget.build({"egemaps": [1.0, 51.0, 3.0], "f0_median_hz": 80.0})
    parts = donor_cast.twin_components(target, lib.get("m00"), lib)
    # z = [0 / 0.05, 1 / 2.5, 3 / 0.001 -> clipped to 5]; unfloored and unclipped the term would be exactly 0
    assert math.isfinite(parts["egemaps"]) and parts["egemaps"] == pytest.approx(math.exp(-math.sqrt((0.0 + 0.16 + 25.0) / 3)),
                                                                                 rel=1e-3)


def test_closed_loop_age_and_pitch_are_used_everywhere(tmp_path: Path) -> None:
    rows = _pool(3)
    rows[0]["synth_profile"] = {"age": 70.0, "f0_median_hz": 300.0}
    lib = DonorLibrary.load(make_v2_library(tmp_path / "lib", rows))
    m00 = lib.get("m00")
    assert donor_cast._donor_value(m00, "age") == 70.0 and m00.age == 40.0
    parts = donor_cast.twin_components(donor_cast.TwinTarget.build({"age": 70.0, "vtl_cm": 16.0}), m00, lib)
    assert parts["age"] == 1.0
    crowd = lib.crowd_voices("male", 3, first_id="m01")
    assert crowd[1].id == "m00"  # its ESpeech pitch (300 Hz) is the farthest from m01's


def test_centred_lists_only_vectors_centred_on_both_sides(tmp_path: Path) -> None:
    lib = DonorLibrary.load(make_v2_library(tmp_path / "lib", _pool(3),
                                            language_means={"en": {"wavlm": _vec(1, dim=4)}}))
    _, info = lib.pick_donor("male", target_profile={"f0_median_hz": 80.0, "wavlm": _vec(0, 1, dim=4),
                                                      "embedding": _vec(1, 0, 0), "vtl_cm": 16.0},
                             target_language="en")
    assert info["centred"] == ["wavlm"]  # no English print mean: the print is compared as is


def test_migrated_standin_takes_the_new_gender(lib: DonorLibrary, tmp_path: Path) -> None:
    standins = {"Pat Smith": {"voice": "ref:m01_keith", "gender": "male", "library_version": "v1"}}
    cards = [{"id": "S1", "name": "Pat Smith", "gender": "female"}]
    subs = [{"speaker": "S1", "start": 0, "end": 3000}]
    mapping, _, changed = donor_cast.assign_episode_donors(tmp_path, {"S1": "female"}, library=lib,
                                                           standins=standins, cards=cards, subs=subs)
    assert changed and lib.get(donor_cast.parse_ref_id(mapping["S1"])).gender == "female"
    assert standins["Pat Smith"]["gender"] == "female" and standins["Pat Smith"]["migrated_from"] == "ref:m01_keith"


def test_cached_missing_manifest_explains_the_fix(tmp_path: Path) -> None:
    for load in (DonorLibrary.cached, DonorLibrary.load):
        with pytest.raises(FileNotFoundError) as error:
            load(tmp_path / "nowhere")
        text = str(error.value)
        assert "donors_manifest.json" in text and "link_shared.sh" in text and "stt.donor_build" in text
        assert "teratts" in text
