from __future__ import annotations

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
