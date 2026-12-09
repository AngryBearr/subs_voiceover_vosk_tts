from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stt.refine_speakers import _overlapping, refine_turns, regroup_turns

A, B = np.array([1.0, 0.0]), np.array([0.0, 1.0])


def _turn(start: float, end: float, speaker: str, voice: np.ndarray) -> dict[str, Any]:
    return {"start": start, "end": end, "speaker": speaker, "_voice": voice}


def test_a_turn_that_sounds_like_another_speaker_moves() -> None:
    turns = [_turn(0, 3, "S1", A), _turn(3, 6, "S2", B), _turn(6, 7, "S1", B),  # misassigned
             _turn(7, 10, "S1", A), _turn(10, 13, "S2", B), _turn(13, 13.3, "S1", B)]  # too short to judge
    refined, stats = refine_turns(turns, lambda t: t["_voice"], margin=0.1)
    assert [t["speaker"] for t in refined] == ["S1", "S2", "S2", "S1", "S2", "S1"]
    assert stats["moved"] == 1 and turns[2]["speaker"] == "S1"  # input untouched


def test_overlapping_turns_are_not_judged() -> None:
    turns = [_turn(0, 4, "S1", A), _turn(3, 5, "S2", A), _turn(6, 9, "S2", B)]
    assert _overlapping(turns) == [True, True, False]
    refined, stats = refine_turns(turns, lambda t: t["_voice"], margin=0.1)
    assert [t["speaker"] for t in refined] == ["S1", "S2", "S2"] and stats["moved"] == 0


def test_near_identical_speakers_merge() -> None:
    turns = [_turn(0, 3, "S1", A), _turn(3, 6, "S2", A), _turn(6, 9, "S3", B), _turn(9, 12, "S1", A)]
    refined, stats = refine_turns(turns, lambda t: t["_voice"], margin=0.1, merge=0.95)
    assert [t["speaker"] for t in refined] == ["S1", "S1", "S3", "S1"] and stats["merged"] == 1


def test_refine_diarization_drops_old_prints_and_reports(monkeypatch: Any) -> None:
    import stt.refine_speakers as rs

    voices = {0.0: A, 3.0: B, 6.0: B, 7.0: A}
    monkeypatch.setattr(rs, "make_embedder", lambda name, device="cuda": None)
    monkeypatch.setattr(rs, "turn_embedder", lambda audio, embed: lambda t: voices[t["start"]])
    diar = {"turns": [{"start": 0.0, "end": 3.0, "speaker": "S1"}, {"start": 3.0, "end": 6.0, "speaker": "S2"},
                      {"start": 6.0, "end": 7.0, "speaker": "S1"}, {"start": 7.0, "end": 10.0, "speaker": "S1"}],
            "embeddings": {"S1": [1.0]}}
    diar["exclusive"] = [dict(t) for t in diar["turns"]]
    out = rs.refine_diarization(np.zeros(10), diar, "resnet293", 0.1)
    assert [t["speaker"] for t in out["exclusive"]] == ["S1", "S2", "S2", "S1"]
    assert out["refined"]["moved_exclusive"] == 1 and out["refined"]["regroup"] is False
    # the prints of the input describe its speakers before the refinement: stt.worker prints computes them again
    assert "embeddings" not in out and "embeddings_source" not in out
    assert diar["embeddings"] == {"S1": [1.0]}  # input untouched


def _vec(angle: float) -> np.ndarray:
    return np.array([np.cos(angle), np.sin(angle)])


def test_regroup_joins_one_voice_split_over_two_diarizer_speakers() -> None:
    a, b = _vec(0.0), _vec(np.pi / 2)
    turns = [_turn(0, 5, "S1", a), _turn(5, 10, "S2", b), _turn(10, 15, "S3", a),  # S3 is S1's voice
             _turn(15, 20, "S2", b), _turn(20, 25, "S1", a), _turn(25, 30, "S3", a)]
    out, meta = regroup_turns(turns, lambda t: t["_voice"], min_cluster_s=0.0)
    assert [t["speaker"] for t in out] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01",
                                           "SPEAKER_00", "SPEAKER_00"]  # most speech first
    assert meta["regrouped"] is True and meta["before_speakers"] == 3 and meta["after_speakers"] == 2
    assert turns[2]["speaker"] == "S3"  # input untouched


def test_regroup_never_joins_voices_that_overlap_in_time() -> None:
    a = _vec(0.0)
    turns = [_turn(0, 5, "S1", a), _turn(4, 9, "S2", a)]  # same sound, but two people talking at once
    out, _ = regroup_turns(turns, lambda t: t["_voice"], min_cluster_s=0.0)
    assert out[0]["speaker"] != out[1]["speaker"]
    # a short overlap (under overlap_cannot_link_s) does not forbid the join
    out, _ = regroup_turns([_turn(0, 5, "S1", a), _turn(4.9, 9, "S2", a)], lambda t: t["_voice"], min_cluster_s=0.0)
    assert out[0]["speaker"] == out[1]["speaker"]


def test_regroup_folds_small_clusters_into_the_closest_large_one() -> None:
    a, b = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    near_b = np.array([0.1, 0.3, 0.95]) / np.linalg.norm([0.1, 0.3, 0.95])  # a voice of its own, closer to b than a
    turns = [_turn(0, 10, "S1", a), _turn(10, 20, "S2", b), _turn(20, 30, "S1", a), _turn(30, 40, "S2", b),
             _turn(40, 42, "S3", near_b)]
    kept, _ = regroup_turns(turns, lambda t: t["_voice"], min_cluster_s=0.0)
    assert len({t["speaker"] for t in kept}) == 3
    folded, meta = regroup_turns(turns, lambda t: t["_voice"], min_cluster_s=12.0)
    assert folded[4]["speaker"] == folded[1]["speaker"] and meta["after_speakers"] == 2


def test_regroup_short_turns_follow_their_old_speaker() -> None:
    a, b = _vec(0.0), _vec(np.pi / 2)
    turns = [_turn(0, 10, "S1", a), _turn(10, 20, "S2", b), _turn(20, 20.3, "S2", a)]  # short: never embedded
    calls: list[float] = []
    out, _ = regroup_turns(turns, lambda t: calls.append(t["start"]) or t["_voice"], min_cluster_s=0.0)
    assert out[2]["speaker"] == out[1]["speaker"] and 20 not in calls


@pytest.mark.parametrize("n", [0, 1])
def test_regroup_leaves_too_few_turns_alone(n: int) -> None:
    turns = [_turn(0, 5, "S7", A)][:n]
    out, meta = regroup_turns(turns, lambda t: t["_voice"])
    assert [t["speaker"] for t in out] == ["S7"] * n and meta["regrouped"] is False


def test_refine_diarization_regroups_turns_and_exclusive_on_request(monkeypatch: Any) -> None:
    import stt.refine_speakers as rs

    voices = {0.0: A, 5.0: B, 10.0: A, 15.0: B}
    monkeypatch.setattr(rs, "make_embedder", lambda name, device="cuda": None)
    monkeypatch.setattr(rs, "turn_embedder", lambda audio, embed: lambda t: voices[t["start"]])
    diar = {"turns": [{"start": 0.0, "end": 5.0, "speaker": "S1"}, {"start": 5.0, "end": 10.0, "speaker": "S2"},
                      {"start": 10.0, "end": 15.0, "speaker": "S3"}, {"start": 15.0, "end": 20.0, "speaker": "S2"}]}
    diar["exclusive"] = [dict(t) for t in diar["turns"]]
    plain = rs.refine_diarization(np.zeros(10), diar, "resnet293", 0.1)
    assert {t["speaker"] for t in plain["turns"]} == {"S1", "S2", "S3"}
    out = rs.refine_diarization(np.zeros(10), diar, "resnet293", 0.1, regroup=True)
    assert [t["speaker"] for t in out["turns"]] == [t["speaker"] for t in out["exclusive"]]
    assert len({t["speaker"] for t in out["turns"]}) == 2
    assert out["refined"]["regroup"] is True and out["refined"]["regroup_stats"]["after_speakers"] == 2


@pytest.mark.parametrize(
    "name,backend,tuned",
    [
        ("resnet293", "wespeaker", None),
        ("resnet293-ft", "wespeaker", None),
        ("redimnet2-b6", "redimnet2", None),
        ("redimnet2-b6-vb2", "redimnet2", None),
        ("redimnet2-plus", "plus", None),
        ("redimnet2-plus-ft", "plus", "redimnet2-plus-ft"),
        ("redimnet2-plus-ft2", "plus", "redimnet2-plus-ft2"),
    ],
)
def test_live_embedding_backends_remain_available(
    monkeypatch: pytest.MonkeyPatch, name: str, backend: str, tuned: str | None,
) -> None:
    """Keep the CLI backends and the training script's backbones, without loading weights."""
    from stt import refine_speakers as rs

    monkeypatch.setattr(rs, "WespeakerTorch", lambda name, device: ("wespeaker", name, device, None))
    monkeypatch.setattr(rs, "ReDimNet2Torch", lambda name, device: ("redimnet2", name, device, None))
    monkeypatch.setattr(rs, "ReDimNet2Plus", lambda device, tuned: ("plus", name, device, tuned))
    assert rs.make_embedder(name, "cpu") == (backend, name, "cpu", tuned)
    if backend == "wespeaker":
        assert name in rs.WESPEAKER


def test_transcribe_still_exposes_both_redimnet2_variants(capsys: pytest.CaptureFixture[str]) -> None:
    from stt import transcribe

    with pytest.raises(SystemExit) as stopped:
        transcribe.main(["--help"])
    assert stopped.value.code == 0
    help_text = capsys.readouterr().out
    assert "redimnet2-b6," in help_text and "redimnet2-b6-vb2" in help_text


def test_regroup_cannot_link_survives_average_linkage() -> None:
    """One voice over four turns, and a fifth turn of the same sound talking over the first: with a clipped distance
    of 2.0 the average (2/4 = 0.5) fell under the threshold and the two voices heard at once were joined."""
    a = _vec(0.0)
    turns = [_turn(0, 5, "S1", a), _turn(10, 15, "S1", a), _turn(20, 25, "S1", a), _turn(30, 35, "S1", a),
             _turn(1, 4, "S2", a)]
    out, _ = regroup_turns(turns, lambda t: t["_voice"], min_cluster_s=0.0)
    assert out[4]["speaker"] != out[0]["speaker"]
    assert len({t["speaker"] for t in out[:4]}) == 1


def test_regroup_small_cluster_never_folds_into_a_voice_it_talks_over() -> None:
    a, b = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    near_a = np.array([0.6, 0.1, 0.79]) / np.linalg.norm([0.6, 0.1, 0.79])  # closest to a, but heard with a
    turns = [_turn(0, 10, "S1", a), _turn(10, 20, "S2", b), _turn(20, 30, "S1", a), _turn(30, 40, "S2", b),
             _turn(2, 4, "S3", near_a)]
    out, meta = regroup_turns(turns, lambda t: t["_voice"], min_cluster_s=12.0)
    assert out[4]["speaker"] == out[1]["speaker"] != out[0]["speaker"]
    # overlapping both larger voices: it stays a speaker of its own
    both = [*turns[:4], _turn(9, 11, "S3", near_a)]
    out, meta = regroup_turns(both, lambda t: t["_voice"], min_cluster_s=12.0)
    assert out[4]["speaker"] not in {out[0]["speaker"], out[1]["speaker"]}
    assert meta["small_kept_apart"] == 1 and meta["after_speakers"] == 3


def test_regroup_skips_broken_embeddings() -> None:
    a, b = _vec(0.0), _vec(np.pi / 2)
    broken = {20.0: np.array([np.nan, 1.0]), 30.0: np.zeros(2)}
    turns = [_turn(0, 10, "S1", a), _turn(10, 20, "S2", b), _turn(20, 25, "S2", a), _turn(30, 35, "S1", b)]
    out, meta = regroup_turns(turns, lambda t: broken.get(t["start"], t["_voice"]), min_cluster_s=0.0)
    assert meta["regrouped"] is True
    assert out[2]["speaker"] == out[1]["speaker"] and out[3]["speaker"] == out[0]["speaker"]  # follow old speaker


def test_relabel_like_gives_an_orphan_speaker_a_fresh_label() -> None:
    from stt.refine_speakers import _relabel_like

    old = [{"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"}, {"start": 5.0, "end": 9.0, "speaker": "SPEAKER_02"}]
    new = [{"start": 0.0, "end": 5.0, "speaker": "SPEAKER_01"}, {"start": 5.0, "end": 9.0, "speaker": "SPEAKER_00"}]
    exclusive = [{"start": 0.0, "end": 4.0, "speaker": "SPEAKER_00"},
                 {"start": 9.0, "end": 10.0, "speaker": "SPEAKER_01"},  # no regular turn: "SPEAKER_01" is taken
                 {"start": 11.0, "end": 12.0, "speaker": "SPEAKER_01"},
                 {"start": 12.0, "end": 13.0, "speaker": "SPEAKER_07"}]  # free in the new space: kept
    out = [t["speaker"] for t in _relabel_like(exclusive, old, new)]
    assert out == ["SPEAKER_01", "SPEAKER_02", "SPEAKER_02", "SPEAKER_07"]


def test_samresnet100_backbone_forward_shape() -> None:
    import torch

    from stt._samresnet import SimAMResNet100ASP

    net = SimAMResNet100ASP(embed_dim=256).eval()
    with torch.inference_mode():
        y = net(torch.zeros(2, 100, 80))
    assert tuple(y.shape) == (2, 256)


def test_new_backends_and_ensemble_embedder_math(monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import refine_speakers as rs

    class FakeA:
        def __call__(self, audio: np.ndarray) -> np.ndarray:
            return np.array([3.0, 4.0], dtype=np.float32) * (1.0 + float(audio[0]))

        def batch(self, wavs: np.ndarray, size: int = 64) -> np.ndarray:
            return np.stack([self(w) for w in wavs])

    class FakeB:  # deliberately lacks .batch() to verify fallback path
        def __call__(self, audio: np.ndarray) -> np.ndarray:
            return np.array([float(audio[0]), 1.0], dtype=np.float32)

    monkeypatch.setattr(rs, "WeSpeakerSimAMResNet100", lambda device: ("sam", device))
    monkeypatch.setattr(rs, "AntSpeakerMectB2", lambda device: ("mect", device))
    assert rs.make_embedder("samresnet100", "cpu") == ("sam", "cpu")
    assert rs.make_embedder("mect-b2-vb2", "cpu") == ("mect", "cpu")

    monkeypatch.setattr(rs, "WespeakerTorch", lambda name, device: FakeA())
    monkeypatch.setattr(rs, "WeSpeakerSimAMResNet100", lambda device: FakeB())
    ens = rs.make_embedder("resnet293-ft+samresnet100", "cpu")
    assert isinstance(ens, rs.EnsembleEmbedder) and ens.parts == ["resnet293-ft", "samresnet100"]

    w1, w2 = np.array([0.0, 0.0], dtype=np.float32), np.array([1.0, 0.0], dtype=np.float32)
    u1, u2 = ens(w1), ens(w2)
    assert np.linalg.norm(u1) == pytest.approx(1.0, abs=1e-5)
    assert np.linalg.norm(u2) == pytest.approx(1.0, abs=1e-5)
    # Exact unweighted mean cosine of the two component spaces
    a1, a2 = FakeA()(w1), FakeA()(w2)
    b1, b2 = FakeB()(w1), FakeB()(w2)
    cos_a = float((a1 / np.linalg.norm(a1)) @ (a2 / np.linalg.norm(a2)))
    cos_b = float((b1 / np.linalg.norm(b1)) @ (b2 / np.linalg.norm(b2)))
    assert float(u1 @ u2) == pytest.approx(0.5 * (cos_a + cos_b), abs=1e-5)

    batched = ens.batch(np.stack([w1, w2]))
    assert batched.shape == (2, 4)
    assert np.allclose(batched[0], u1, atol=1e-5) and np.allclose(batched[1], u2, atol=1e-5)
    assert ens.batch(np.zeros((0, 2), dtype=np.float32)).shape == (0, 0)


@pytest.mark.parametrize("bad_vec", [
    np.array([np.nan, 1.0], dtype=np.float32),
    np.array([np.inf, 0.0], dtype=np.float32),
    np.array([0.0, 0.0], dtype=np.float32),
])
def test_ensemble_rejects_nonfinite_and_zero_component_vectors(
    monkeypatch: pytest.MonkeyPatch, bad_vec: np.ndarray,
) -> None:
    from stt import refine_speakers as rs

    class Good:
        def __call__(self, audio: np.ndarray) -> np.ndarray:
            return np.array([1.0, 0.0], dtype=np.float32)

        def batch(self, wavs: np.ndarray, size: int = 64) -> np.ndarray:
            return np.tile(np.array([1.0, 0.0], dtype=np.float32), (len(wavs), 1))

    class Bad:
        def __call__(self, audio: np.ndarray) -> np.ndarray:
            return bad_vec

        def batch(self, wavs: np.ndarray, size: int = 64) -> np.ndarray:
            return np.tile(bad_vec, (len(wavs), 1))

    monkeypatch.setattr(rs, "WespeakerTorch", lambda name, device: Good())
    monkeypatch.setattr(rs, "WeSpeakerSimAMResNet100", lambda device: Bad())
    ens = rs.make_embedder("resnet293-ft+samresnet100", "cpu")
    with pytest.raises(ValueError, match="samresnet100"):
        ens(np.zeros(1600, dtype=np.float32))
    with pytest.raises(ValueError, match="samresnet100"):
        ens.batch(np.zeros((2, 1600), dtype=np.float32))  # type: ignore[attr-defined]


def test_ensemble_validation_cache_key_and_fetch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from stt import refine_speakers as rs
    from stt import run
    from ui import app_forms, dub_app

    assert rs.valid_embedder_name("resnet293-ft+samresnet100")
    assert rs.valid_embedder_name("resnet293-ft+mect-b2-vb2+samresnet100")
    assert rs.valid_embedder_name("none", allow_none=True)
    assert not rs.valid_embedder_name("none", allow_none=False)
    for bad in ("", "unknown", "resnet293+", "+samresnet100", "resnet293++samresnet100",
                "resnet293+resnet293", "resnet293 + samresnet100", "resnet293+unknown"):
        assert not rs.valid_embedder_name(bad)
        with pytest.raises(ValueError):
            rs.make_embedder(bad, "cpu")
    with pytest.raises(ValueError):
        rs.model_cache_key("resnet293++samresnet100")

    ckpt = tmp_path / "alt.pt"
    ckpt.write_bytes(b"weights-v1")
    monkeypatch.setenv("STT_SPEAKER_CHECKPOINT", str(ckpt))
    key_r3 = rs.model_cache_key("resnet293-ft+samresnet100")
    key_py = rs.model_cache_key("pyannote+samresnet100")
    assert key_r3.startswith("resnet293-ft.") and key_r3.endswith("+samresnet100")
    assert key_py.startswith("pyannote.") and key_py.endswith("+samresnet100")
    ckpt.write_bytes(b"weights-v2-changed")
    assert rs.model_cache_key("pyannote+samresnet100") != key_py

    # Missing component degrades ensemble gracefully: keeps available components, or falls back to plain/resnet293
    monkeypatch.setattr(rs, "model_available", lambda n: n != "mect-b2-vb2")
    assert rs.resolve_available_model("resnet293-ft+mect-b2-vb2") == "resnet293-ft"
    assert rs.resolve_available_model("resnet293-ft+mect-b2-vb2+samresnet100") == "resnet293-ft+samresnet100"
    assert run.season_voices_model({"season_voices": {"model": "resnet293-ft+mect-b2-vb2"},
                                    "word_speakers": {"model": "resnet293"}}) == "resnet293-ft"
    # Invalid model names are preserved untouched so downstream validation rejects typos loudly
    assert rs.resolve_available_model("resnet293-ft+unknown") == "resnet293-ft+unknown"
    monkeypatch.setattr(rs, "model_available", lambda n: n == "resnet293")
    assert rs.resolve_available_model("resnet293-ft+mect-b2-vb2") == "resnet293"
    assert run.season_voices_model({"season_voices": {"model": "resnet293-ft+mect-b2-vb2"},
                                    "word_speakers": {"model": "mect-b2-vb2"}}) == "resnet293"
    assert run._available_speaker_model("resnet293-ft+mect-b2-vb2", "word speakers") == "resnet293"

    # fetch_voice_model & UI voice_model_missing check every HUB_WEIGHTS component across season_voices + word_speakers
    downloaded: list[str] = []
    monkeypatch.setattr(rs, "model_available", lambda n: n not in ("resnet293-ft", "samresnet100"))
    monkeypatch.setattr(rs, "download_model", lambda n: downloaded.append(n) or Path(f"/tmp/{n}"))
    run.fetch_voice_model({"season_voices": {"model": "resnet293-ft+mect-b2-vb2"},
                           "word_speakers": {"model": "resnet293-ft+samresnet100"}})
    assert downloaded == ["resnet293-ft", "samresnet100"]

    monkeypatch.setattr(dub_app, "model_available", lambda n: n != "samresnet100")
    monkeypatch.setattr(dub_app, "base_config",
                        lambda: {"season_voices": {"enabled": True, "model": "resnet293-ft+mect-b2-vb2"},
                                 "word_speakers": {"enabled": True, "model": "resnet293-ft+samresnet100"}})
    assert dub_app.voice_model_missing() is True
    monkeypatch.setattr(dub_app, "model_available", lambda n: n != "mect-b2-vb2")
    assert dub_app.voice_model_missing() is False  # optional local-only mect-b2-vb2 is not in HUB_WEIGHTS
    monkeypatch.setattr(dub_app, "model_available", lambda n: True)
    assert dub_app.voice_model_missing() is False

    # UI job_config preserves a configured speaker_refine ensemble when refine stays enabled
    base_cfg = {"mode": "accurate", "llm": {"model": "openai/gpt-6-luna"},
                "speaker_refine": {"model": "resnet293-ft+samresnet100", "margin": 0.1},
                "voiceover": {"engines": {"f5": {"nfe": 32}}}}
    kept = app_forms.job_config("Точный (Cohere + Whisper)", "GPT-6 Luna", True, True, True, True, base=base_cfg)
    assert kept["speaker_refine"]["model"] == "resnet293-ft+samresnet100"
    disabled = app_forms.job_config("Точный (Cohere + Whisper)", "GPT-6 Luna", True, True, True, False, base=base_cfg)
    assert disabled["speaker_refine"]["model"] == "none"



def test_resolve_available_model_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import refine_speakers as rs

    # MECT-only machine: the fine-tuned ResNet is missing, the local MECT weights are here
    monkeypatch.setattr(rs, "model_available", lambda n: n in ("mect-b2-vb2", "resnet293"))
    assert rs.resolve_available_model("resnet293-ft+mect-b2-vb2") == "mect-b2-vb2"
    # "none" is never a fallback for a real model
    monkeypatch.setattr(rs, "model_available", lambda n: n == "resnet293")
    assert rs.resolve_available_model("resnet293-ft", fallback="none") == "resnet293"
    assert rs.resolve_available_model("resnet293-ft", fallback="none", allow_none=True) == "resnet293"
    # "none" itself: invalid without allow_none (returned untouched), accepted with it
    assert rs.resolve_available_model("none") == "none"
    assert rs.resolve_available_model("none", allow_none=True) == "none"
    # typos and whitespace stay untouched for a loud downstream error
    assert rs.resolve_available_model("resnet293 ") == "resnet293 "
    assert rs.resolve_available_model("") == ""


def test_samresnet100_auto_fetch_cold_and_warm(monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import refine_speakers as rs
    from stt import run

    cache: set[str] = {"resnet293", "resnet293-ft"}
    downloaded: list[str] = []
    monkeypatch.setattr(rs, "model_available", lambda n: n in cache)

    def online(name: str) -> Path:
        downloaded.append(name)
        cache.add(name)
        return Path(f"/tmp/{name}")

    # cold cache, online: the auto-fetched part is downloaded and kept
    monkeypatch.setattr(rs, "download_model", online)
    assert run._available_speaker_model("resnet293-ft+samresnet100", "word speakers") == "resnet293-ft+samresnet100"
    assert downloaded == ["samresnet100"]

    # warm cache, offline: no network call at all
    def never(name: str) -> Path:
        raise AssertionError("no download for a cached model")

    monkeypatch.setattr(rs, "download_model", never)
    assert run._available_speaker_model("samresnet100", "speaker refine") == "samresnet100"

    # cold cache, offline: the part is dropped cleanly or the plain model takes over
    cache.discard("samresnet100")

    def offline(name: str) -> Path:
        raise OSError("no network")

    monkeypatch.setattr(rs, "download_model", offline)
    assert run._available_speaker_model("resnet293-ft+samresnet100", "word speakers") == "resnet293-ft"
    assert run._available_speaker_model("samresnet100", "speaker refine") == "resnet293"
    # opt-in resnet293-ft is never fetched implicitly
    cache.discard("resnet293-ft")
    monkeypatch.setattr(rs, "download_model", never)
    assert run._available_speaker_model("resnet293-ft", "season voices") == "resnet293"


def test_fetch_and_missing_check_include_speaker_refine(monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import refine_speakers as rs
    from stt import run
    from ui import dub_app

    cfg = {"season_voices": {"enabled": False, "model": "resnet293"},
           "word_speakers": {"enabled": True, "model": "resnet293"},
           "speaker_refine": {"model": "resnet293-ft+samresnet100"}}
    downloaded: list[str] = []
    monkeypatch.setattr(rs, "model_available", lambda n: n == "resnet293")
    monkeypatch.setattr(rs, "download_model", lambda n: downloaded.append(n) or Path(f"/tmp/{n}"))
    run.fetch_voice_model(cfg)
    assert downloaded == ["resnet293-ft", "samresnet100"]
    downloaded.clear()
    run.fetch_voice_model({"speaker_refine": {"model": "none"}})
    assert downloaded == []
    # disabled season_voices / word_speakers stages are not downloaded (e.g. anime/movie inheriting base model)
    run.fetch_voice_model({"season_voices": {"enabled": False, "model": "resnet293-ft+mect-b2-vb2"},
                           "word_speakers": {"enabled": True, "model": "resnet293"},
                           "speaker_refine": {"model": "resnet293"}})
    assert downloaded == []

    monkeypatch.setattr(dub_app, "base_config", lambda: cfg)
    monkeypatch.setattr(dub_app, "model_available", lambda n: n != "samresnet100")
    assert dub_app.voice_model_missing() is True  # only speaker_refine uses samresnet100
    monkeypatch.setattr(dub_app, "base_config", lambda: {**cfg, "speaker_refine": {"model": "none"}})
    assert dub_app.voice_model_missing() is False
    # a disabled stage does not ask for its weights
    monkeypatch.setattr(dub_app, "base_config",
                        lambda: {"season_voices": {"enabled": False, "model": "samresnet100"},
                                 "word_speakers": {"enabled": False, "model": "samresnet100"},
                                 "speaker_refine": {"model": "none"}})
    assert dub_app.voice_model_missing() is False


def test_run_all_downloads_speaker_models_of_every_show(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import argparse

    from stt import run

    monkeypatch.setattr(run, "check_paid_steps", lambda cfg: None)
    monkeypatch.setattr(run, "check_subscription", lambda cfg: None)
    monkeypatch.setattr("stt.preflight.missing_envs", lambda *a, **k: [])
    monkeypatch.setattr(run, "run_lanes", lambda *a, **k: None)
    monkeypatch.setattr(run, "run_season_voices", lambda *a, **k: None)
    fetched: list[str] = []
    monkeypatch.setattr(run, "fetch_voice_model", lambda cfg: fetched.append(cfg["word_speakers"]["model"]))
    files = []
    for folder in ("alpha", "beta"):
        (tmp_path / folder).mkdir()
        files.append(tmp_path / folder / "e1.mkv")
        files[-1].touch()

    def args(**extra: Any) -> argparse.Namespace:
        base = dict(download_voice_model=True, season_voices_only=False, engine="vosk", until="mix",
                    no_season_voices=False, show=None, prepare=False)
        return argparse.Namespace(**{**base, **extra})

    # (a) word speakers only (season voices off on the command line) still downloads their weights
    word_only = {"season_voices": {"enabled": True, "model": "resnet293-ft"},
                 "word_speakers": {"enabled": True, "model": "resnet293-ft+samresnet100"}}
    run.run_all(args(no_season_voices=True), word_only, files[:1], tmp_path / "work")
    assert fetched == ["resnet293-ft+samresnet100"]

    # (b) two shows with the same season voices model but different word models: both are fetched
    fetched.clear()
    two = {"season_voices": {"enabled": True, "model": "resnet293-ft"},
           "word_speakers": {"enabled": True, "model": "resnet293"},
           "shows": {"alpha": {"settings": {"word_speakers": {"model": "resnet293-ft"}}},
                     "beta": {"settings": {"word_speakers": {"model": "samresnet100"}}}}}
    run.run_all(args(), two, files, tmp_path / "work")
    assert sorted(fetched) == ["resnet293-ft", "samresnet100"]
    assert run.enabled_speaker_models({"speaker_refine": {"model": "none"}}) == ()


def test_episode_transcribe_downgrades_unavailable_ensemble(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import argparse
    import json

    from stt import refine_speakers as rs
    from stt import run, transcribe

    cfg = json.loads((Path(__file__).resolve().parents[1] / "stt_config.json").read_text(encoding="utf-8"))
    cfg["paths"] = {}
    cfg["speaker_refine"] = {"model": "resnet293-ft+mect-b2-vb2", "margin": 0.1, "regroup_turns": False}
    cfg["word_speakers"] = {**cfg["word_speakers"], "model": "resnet293-ft+mect-b2-vb2"}
    args = argparse.Namespace(season_glossary=None, engine="vosk", mode="fast", start=None, duration=None,
                              force=None, until="transcribe", show=None, no_subtitles=True)
    ep = run.Episode(tmp_path / "ep.mkv", tmp_path / "out", args, cfg)
    ep.out.mkdir(parents=True, exist_ok=True)
    captured: list[argparse.Namespace] = []
    monkeypatch.setattr(ep, "_find_cast", lambda: None)
    monkeypatch.setattr(ep, "subtitle_source", lambda: None)
    monkeypatch.setattr(transcribe, "transcribe", lambda parsed: captured.append(parsed))

    monkeypatch.setattr(rs, "model_available", lambda n: n != "mect-b2-vb2")
    ep.transcribe()
    assert captured[-1].refine_speakers == "resnet293-ft"
    assert captured[-1].word_speakers_model == "resnet293-ft"

    monkeypatch.setattr(rs, "model_available", lambda n: n == "resnet293")
    ep.transcribe()
    assert captured[-1].refine_speakers == "resnet293"
    assert captured[-1].word_speakers_model == "resnet293"


def test_transcribe_cli_accepts_ensembles_and_rejects_bad_names(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from stt import transcribe

    with pytest.raises(SystemExit) as bad:
        transcribe.main(["dummy.wav", "--out", "/tmp/out", "--refine-speakers", "resnet293+unknown"])
    assert bad.value.code == 2
    assert "invalid speaker model" in capsys.readouterr().err

    with pytest.raises(SystemExit) as bad_word:
        transcribe.main(["dummy.wav", "--out", "/tmp/out", "--word-speakers-model", "none"])
    assert bad_word.value.code == 2
    assert "invalid speaker model" in capsys.readouterr().err

    # Positive check: valid ensembles pass argparse validation
    captured: dict[str, Any] = {}

    def stop_before_io(args: Any) -> None:
        captured["refine"] = args.refine_speakers
        captured["word"] = args.word_speakers_model

    monkeypatch.setattr(transcribe, "transcribe", stop_before_io)
    transcribe.main([
        "dummy.wav", "--out", "/tmp/out", "--refine-speakers", "resnet293-ft+samresnet100",
        "--word-speakers-model", "resnet293-ft+mect-b2-vb2",
    ])
    assert captured == {"refine": "resnet293-ft+samresnet100", "word": "resnet293-ft+mect-b2-vb2"}


def test_real_samresnet100_and_mect_cpu_smoke() -> None:
    """Golden CPU smoke test when real weights are cached locally (skipped on fresh machines without cache)."""
    from stt import refine_speakers as rs

    rng = np.random.default_rng(7)
    wav = (0.1 * rng.standard_normal(rs.RATE)).astype(np.float32)
    short = (0.1 * rng.standard_normal(100)).astype(np.float32)

    if rs.model_available("samresnet100"):
        emb = rs.make_embedder("samresnet100", "cpu")
        v1 = emb(wav)
        v_short = emb(short)
        b = emb.batch(np.stack([wav, wav]))  # type: ignore[attr-defined]
        assert v1.shape == (256,) and np.isfinite(v1).all() and np.linalg.norm(v1) == pytest.approx(1.0, abs=1e-4)
        assert v_short.shape == (256,) and np.isfinite(v_short).all()
        assert b.shape == (2, 256) and np.allclose(b[0], v1, atol=1e-4)

    if rs.model_available("mect-b2-vb2"):
        emb = rs.make_embedder("mect-b2-vb2", "cpu")
        v1 = emb(wav)
        b = emb.batch(np.stack([wav, wav]))  # type: ignore[attr-defined]
        assert v1.shape == (192,) and np.isfinite(v1).all() and np.linalg.norm(v1) == pytest.approx(1.0, abs=1e-4)
        assert b.shape == (2, 192) and np.allclose(b[0], v1, atol=1e-4)
