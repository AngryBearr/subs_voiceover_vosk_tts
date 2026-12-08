"""Line gender and acoustic distortions (M6C-2): radio, shouts and strong echo are not trusted as clean speech."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stt import line_gender
from stt.acoustic import ACOUSTIC_VERSION, cues_fingerprint, save_acoustic
from stt.line_gender import (DISTORTED_TAGS, DISTORTED_UNKNOWN_LINE_P, DISTORTED_VOTE_WEIGHT, STRONG_REVERB_SCORE,
                             calibrate_p_female, cue_distortion_flags, decide, override)

SPEAKERS = [{"id": "S01", "name": "Jeff Probst", "gender": "male", "role": "host"},
            {"id": "S02", "name": "Chrissy Sarnowsky", "gender": "female"},
            {"id": "S03", "gender": "unknown"},
            {"id": "S04", "gender": "unknown"}]


def _cue(index: Any, speaker: str, gender: str, **extra: Any) -> dict[str, Any]:
    start = int(index) * 10_000  # far apart: monologue smoothing never applies
    return {"index": index, "start": start, "end": start + 1500, "duration": 1500, "speaker": speaker,
            "gender": gender, "text": ["Hi."], **extra}


def _tag(active: bool = False, score: float = 0.0, status: str = "ok") -> dict[str, Any]:
    return {"active": active, "score": score, "status": status, "details": {}}


def _profile(**tags: dict[str, Any]) -> dict[str, Any]:
    names = ("band_limited_radio", "reverb_proxy", "scream_cry", "speech_over_music", "singing_only")
    return {"duration_s": 1.5, "speech_s": 1.2, "distorted": False,
            "tags": {name: tags.get(name, _tag()) for name in names}, "metrics": {}}


def _acoustic(profiles: dict[Any, dict[str, Any]]) -> dict[str, Any]:
    return {"version": ACOUSTIC_VERSION, "cues": {str(k): v for k, v in profiles.items()}}


RADIO = _profile(band_limited_radio=_tag(True, 0.9))
SCREAM = _profile(scream_cry=_tag(True, 0.8))
STRONG_ECHO = _profile(reverb_proxy=_tag(True, 0.75))
WEAK_ECHO = _profile(reverb_proxy=_tag(True, 0.55))
CLEAN = _profile()


# --- constants and cue_distortion_flags ---------------------------------------------------------------------------


def test_constants() -> None:
    assert DISTORTED_TAGS == ("band_limited_radio", "scream_cry")
    assert STRONG_REVERB_SCORE == 0.70 and DISTORTED_VOTE_WEIGHT == 0.35 and DISTORTED_UNKNOWN_LINE_P == 0.95


def test_flags_without_data_are_empty() -> None:
    cue = _cue(1, "S02", "female")
    assert cue_distortion_flags(None, cue) == []
    assert cue_distortion_flags({}, cue) == []
    assert cue_distortion_flags({"cues": []}, cue) == []
    assert cue_distortion_flags(_acoustic({2: RADIO}), cue) == []  # no profile of this cue


def test_flags_list_active_ok_tags() -> None:
    cue = _cue(1, "S02", "female")
    assert cue_distortion_flags(_acoustic({1: RADIO}), cue) == ["band_limited_radio"]
    assert cue_distortion_flags(_acoustic({1: SCREAM}), cue) == ["scream_cry"]
    assert cue_distortion_flags(_acoustic({1: STRONG_ECHO}), cue) == ["reverb_proxy"]
    everything = _profile(band_limited_radio=_tag(True, 0.9), scream_cry=_tag(True, 0.6),
                          reverb_proxy=_tag(True, 0.70))  # exactly the threshold counts
    assert cue_distortion_flags(_acoustic({1: everything}), cue) == ["band_limited_radio", "scream_cry",
                                                                     "reverb_proxy"]
    assert cue_distortion_flags(_acoustic({1: CLEAN}), cue) == []


def test_flags_ignore_weak_echo_inactive_and_untrusted_tags() -> None:
    cue = _cue(1, "S02", "female")
    assert cue_distortion_flags(_acoustic({1: WEAK_ECHO}), cue) == []
    assert cue_distortion_flags(_acoustic({1: _profile(reverb_proxy=_tag(False, 0.9))}), cue) == []
    for status in ("unknown", "dsp_estimate", "insufficient_audio"):
        profile = _profile(band_limited_radio=_tag(True, 0.9, status), scream_cry=_tag(True, 0.9, status),
                           reverb_proxy=_tag(True, 0.9, status))
        assert cue_distortion_flags(_acoustic({1: profile}), cue) == []
    # music tags are not distortions of the voice
    assert cue_distortion_flags(_acoustic({1: _profile(speech_over_music=_tag(True, 0.9))}), cue) == []
    # broken profiles are treated as clean
    assert cue_distortion_flags(_acoustic({1: {"tags": None}}), cue) == []
    assert cue_distortion_flags(_acoustic({1: _profile(reverb_proxy=_tag(True, None))}), cue) == []  # type: ignore[arg-type]


def test_flags_profile_key_follows_the_index() -> None:
    data = _acoustic({5: RADIO, 0: SCREAM})
    assert cue_distortion_flags(data, {"index": 5}) == ["band_limited_radio"]
    assert cue_distortion_flags(data, {"index": 5.0}) == ["band_limited_radio"]  # saved as int(index)
    assert cue_distortion_flags(data, {"index": "5"}) == ["band_limited_radio"]
    # an explicit index never falls back to the profile at the cue's position
    assert cue_distortion_flags(data, {"index": 7}, 0) == []
    assert cue_distortion_flags(data, {"index": "x"}, 0) == []
    assert cue_distortion_flags(data, {"index": 5.5}, 0) == []
    # no index at all: the position is the key
    assert cue_distortion_flags(data, {}, 0) == ["scream_cry"]
    assert cue_distortion_flags(data, {}, 5) == ["band_limited_radio"]


# --- override ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("profile", "flag"), [(RADIO, "band_limited_radio"), (SCREAM, "scream_cry"),
                                              (STRONG_ECHO, "reverb_proxy")])
def test_override_blocked_on_distorted_line_and_hinted(profile: dict[str, Any], flag: str) -> None:
    cues = [_cue(1, "S02", "female")]
    hints: list[dict[str, Any]] = []
    changes = override(cues, SPEAKERS, {1: 0.0312}, 0.9, acoustic_data=_acoustic({1: profile}), hints_out=hints)
    assert changes == []
    assert cues[0]["gender"] == "female" and "gender_by_voice" not in cues[0]
    assert hints == [{"index": 1, "speaker": "S02", "speaker_gender": "female", "heard_gender": "male",
                      "p_female": 0.031, "acoustic_flags": [flag]}]


def test_override_blocked_without_hints_list() -> None:
    cues = [_cue(1, "S01", "male")]
    assert override(cues, SPEAKERS, {1: 0.99}, 0.9, acoustic_data=_acoustic({1: SCREAM})) == []
    assert cues[0]["gender"] == "male" and "gender_by_voice" not in cues[0]


@pytest.mark.parametrize("profile", [
    WEAK_ECHO,
    _profile(band_limited_radio=_tag(True, 0.9, "unknown")),
    _profile(reverb_proxy=_tag(True, 0.9, "unknown")),
    CLEAN,
])
def test_override_not_blocked_by_weak_or_untrusted_tags(profile: dict[str, Any]) -> None:
    cues = [_cue(1, "S02", "female")]
    hints: list[dict[str, Any]] = []
    changes = override(cues, SPEAKERS, {1: 0.03}, 0.9, acoustic_data=_acoustic({1: profile}), hints_out=hints)
    assert changes == [{"index": 1, "speaker": "S02", "speaker_gender": "female", "gender": "male", "p_female": 0.03}]
    assert cues[0]["gender"] == "male"
    assert cues[0]["gender_by_voice"] == {"p_female": 0.03, "speaker_gender": "female"}
    assert hints == []


def test_override_clean_line_of_the_same_speaker_still_changes() -> None:
    cues = [_cue(1, "S02", "female"), _cue(2, "S02", "female"), _cue(3, "S02", "female")]
    hints: list[dict[str, Any]] = []
    changes = override(cues, SPEAKERS, {1: 0.02, 2: 0.04, 3: 0.5}, 0.9,
                       acoustic_data=_acoustic({1: RADIO, 2: CLEAN, 3: RADIO}), hints_out=hints)
    assert [c["index"] for c in changes] == [2]
    assert [c["gender"] for c in cues] == ["female", "male", "female"]
    assert "gender_by_voice" not in cues[0] and "gender_by_voice" in cues[1]
    assert [h["index"] for h in hints] == [1]  # cue 3 is distorted but was not going to change: no hint


def test_override_without_acoustic_data_is_unchanged() -> None:
    p = {1: 0.05, 2: 0.2, 3: 0.97, 4: 0.1}
    old = [_cue(i, "S02", "female") for i in range(1, 5)]
    new = [_cue(i, "S02", "female") for i in range(1, 5)]
    hints: list[dict[str, Any]] = []
    assert override(new, SPEAKERS, p, 0.9, acoustic_data=None, hints_out=hints) == override(old, SPEAKERS, p, 0.9)
    assert new == old and hints == []
    assert [c["gender"] for c in new] == ["male", "female", "female", "male"]


def test_override_rerun_clears_old_mark_when_radio_tag_appears() -> None:
    cues = [_cue(1, "S02", "female")]
    override(cues, SPEAKERS, {1: 0.02}, 0.9)  # first run: no acoustic.json yet
    assert cues[0]["gender"] == "male" and "gender_by_voice" in cues[0]
    hints: list[dict[str, Any]] = []
    assert override(cues, SPEAKERS, {1: 0.02}, 0.9, acoustic_data=_acoustic({1: RADIO}), hints_out=hints) == []
    assert cues[0]["gender"] == "female" and "gender_by_voice" not in cues[0]
    assert len(hints) == 1 and hints[0]["acoustic_flags"] == ["band_limited_radio"]


def test_override_host_ocr_and_unknown_speakers_get_no_hints() -> None:
    cues = [_cue(1, "S01", "male"), _cue(2, "S02", "female", ocr=True), _cue(3, "S03", "unknown")]
    hints: list[dict[str, Any]] = []
    data = _acoustic({1: RADIO, 2: RADIO, 3: RADIO})
    assert override(cues, SPEAKERS, {1: 0.99, 2: 0.01, 3: 0.99}, 0.9, {"S01"}, acoustic_data=data,
                    hints_out=hints) == []
    assert hints == [] and [c["gender"] for c in cues] == ["male", "female", "unknown"]


def test_override_smoothed_flip_gives_no_hint() -> None:
    # a single flip between two close lines of the same speaker is suppressed by the monologue smoothing first
    cues = [{"index": i, "start": i * 2000, "end": i * 2000 + 1500, "duration": 1500, "speaker": "S02",
             "gender": "female", "text": ["Hi."]} for i in (1, 2, 3)]
    hints: list[dict[str, Any]] = []
    assert override(cues, SPEAKERS, {1: 0.5, 2: 0.02, 3: 0.5}, 0.9, acoustic_data=_acoustic({2: RADIO}),
                    hints_out=hints) == []
    assert hints == [] and cues[1]["gender"] == "female"


def _monologue(n: int = 4) -> list[dict[str, Any]]:
    return [{"index": i, "start": i * 2000, "end": i * 2000 + 1500, "duration": 1500, "speaker": "S02",
             "gender": "female", "text": ["Hi."]} for i in range(1, n + 1)]


@pytest.mark.parametrize(("clean", "blocked"), [(2, 3), (3, 2)])
def test_override_blocked_flip_does_not_shield_a_clean_flip_from_smoothing(clean: int, blocked: int) -> None:
    # [ok, clean flip, distorted blocked, ok] and the mirror: the blocked line changes nothing, so the clean flip
    # is a single jump inside the monologue and is smoothed away
    cues = _monologue()
    hints: list[dict[str, Any]] = []
    changes = override(cues, SPEAKERS, {1: 0.5, clean: 0.02, blocked: 0.03, 4: 0.5}, 0.9,
                       acoustic_data=_acoustic({blocked: RADIO}), hints_out=hints)
    assert changes == [] and [c["gender"] for c in cues] == ["female"] * 4
    assert all("gender_by_voice" not in c for c in cues)
    assert [h["index"] for h in hints] == [blocked]  # the blocked line next to another flip keeps its hint


def test_override_two_clean_flips_in_a_row_still_change_and_two_radio_lines_keep_hints() -> None:
    cues = _monologue()
    assert [c["index"] for c in override(cues, SPEAKERS, {1: 0.5, 2: 0.02, 3: 0.03, 4: 0.5}, 0.9)] == [2, 3]
    cues = _monologue()
    hints: list[dict[str, Any]] = []
    assert override(cues, SPEAKERS, {1: 0.5, 2: 0.02, 3: 0.03, 4: 0.5}, 0.9,
                    acoustic_data=_acoustic({2: RADIO, 3: RADIO}), hints_out=hints) == []
    assert [h["index"] for h in hints] == [2, 3]


def test_override_calibrate_is_off_by_default_and_softens_short_lines() -> None:
    short = {"duration": 600, "end": 10_600}
    cues = [_cue(1, "S02", "female", **short)]
    assert len(override(cues, SPEAKERS, {1: 0.08}, 0.9)) == 1  # as before: 0.08 <= 0.1
    cues = [_cue(1, "S02", "female", **short)]
    assert override(cues, SPEAKERS, {1: 0.08}, 0.9, calibrate=True) == []  # pulled towards 0.5: no longer sure
    assert cues[0]["gender"] == "female" and "gender_by_voice" not in cues[0]
    cues = [_cue(1, "S02", "female")]  # a clean 1.5 s line is not touched by the calibration
    assert override(cues, SPEAKERS, {1: 0.08}, 0.9, calibrate=True) == [
        {"index": 1, "speaker": "S02", "speaker_gender": "female", "gender": "male", "p_female": 0.08}]


def test_override_calibrate_uses_acoustic_flags() -> None:
    hints: list[dict[str, Any]] = []
    cues = [_cue(1, "S02", "female"), _cue(2, "S02", "female")]
    data = _acoustic({1: RADIO, 2: RADIO})
    # 0.08 with one flag is no longer sure (no hint); 0.001 stays sure and becomes a hint with the calibrated value
    assert override(cues, SPEAKERS, {1: 0.08, 2: 0.001}, 0.9, acoustic_data=data, hints_out=hints,
                    calibrate=True) == []
    assert [h["index"] for h in hints] == [2]
    assert hints[0]["p_female"] == round(calibrate_p_female(0.001, 1500, acoustic_flags=["band_limited_radio"]), 3)
    assert all(c["gender"] == "female" for c in cues)


# --- decide -----------------------------------------------------------------------------------------------------


def _vote_cues(n: int, speaker: str = "S03") -> list[dict[str, Any]]:
    return [_cue(i, speaker, "unknown") for i in range(1, n + 1)]


def test_decide_without_acoustic_data_is_the_old_vote() -> None:
    cues = _vote_cues(7)
    p = {1: 0.05, 2: 0.03, 3: 0.08, 4: 0.97, 5: 0.96, 6: 0.99, 7: 0.98}
    voted, lines = decide(cues, SPEAKERS, p)
    assert voted == {}  # 4 of 7 female is below the 70% share
    assert lines == {1: "male", 2: "male", 3: "male", 4: "female", 5: "female", 6: "female", 7: "female"}
    assert decide(cues, SPEAKERS, p, acoustic_data=None) == (voted, lines)
    voted, lines = decide(_vote_cues(4), SPEAKERS, {1: 0.95, 2: 0.95, 3: 0.95, 4: 0.5})
    assert voted == {"S03": "female"} and lines == {1: "female", 2: "female", 3: "female"}


def test_decide_four_distorted_lines_do_not_outvote_three_clean() -> None:
    cues = _vote_cues(7)
    p = {1: 0.05, 2: 0.03, 3: 0.08, 4: 0.97, 5: 0.96, 6: 0.99, 7: 0.98}  # 3 clean male, 4 shouted "female"
    data = _acoustic({4: SCREAM, 5: RADIO, 6: SCREAM, 7: RADIO})
    voted, lines = decide(cues, SPEAKERS, p, acoustic_data=data)
    # female: 4 * 0.35 = 1.4 < 3 lines; male: 3.0 lines but 3.0 / 4.4 = 68% < 70% -> the speaker stays unknown
    assert voted == {}
    assert {i: lines[i] for i in (1, 2, 3)} == {1: "male", 2: "male", 3: "male"}
    assert lines == {1: "male", 2: "male", 3: "male", 4: "female", 5: "female", 6: "female", 7: "female"}  # all >= 0.95
    # one distorted line less: the clean lines win the vote and the distorted ones follow it
    voted, lines = decide(cues[:6], SPEAKERS, p, acoustic_data=data)
    assert voted == {"S03": "male"} and lines == {1: "male", 2: "male", 3: "male"}  # 3.0 / 4.05 = 74%


def test_decide_many_distorted_lines_no_longer_win_the_vote() -> None:
    cues = _vote_cues(11)
    p = {**{i: 0.05 for i in (1, 2, 3)}, **{i: 0.92 for i in range(4, 12)}}  # 3 clean male, 8 shouted "female"
    assert decide(cues, SPEAKERS, p)[0] == {"S03": "female"}  # without acoustic.json: 8 of 11 = 73%
    voted, lines = decide(cues, SPEAKERS, p, acoustic_data=_acoustic({i: SCREAM for i in range(4, 12)}))
    assert voted == {}  # 8 * 0.35 = 2.8 < 3
    assert lines == {1: "male", 2: "male", 3: "male"}  # 0.92 is not sure enough for a distorted line


def test_decide_distorted_lines_alone_do_not_vote() -> None:
    cues = _vote_cues(4)
    p = {1: 0.92, 2: 0.93, 3: 0.94, 4: 0.91}
    data = _acoustic({i: SCREAM for i in range(1, 5)})
    voted, lines = decide(cues, SPEAKERS, p, acoustic_data=data)
    assert voted == {} and lines == {}  # 1.4 < 3 and none is sure enough for its own gender
    # even at full weight: no clean line agrees, so the speaker card stays unknown
    assert decide(cues, SPEAKERS, p, acoustic_data=data, distorted_weight=1.0)[0] == {}
    assert decide(cues, SPEAKERS, p, acoustic_data=_acoustic({i: SCREAM for i in range(1, 4)}),
                  distorted_weight=1.0)[0] == {"S03": "female"}  # one clean line among them is enough


def test_decide_nine_distorted_lines_without_a_clean_one_do_not_name_the_speaker() -> None:
    cues = _vote_cues(9)
    p = {i: 0.99 for i in range(1, 10)}
    data = _acoustic({i: RADIO for i in range(1, 10)})
    voted, lines = decide(cues, SPEAKERS, p, acoustic_data=data)  # 9 * 0.35 = 3.15 >= 3, all of one gender
    assert voted == {}
    assert lines == {i: "female" for i in range(1, 10)}  # each line is sure enough for its own gender
    voted, _ = decide(cues, SPEAKERS, p, acoustic_data=_acoustic({i: RADIO for i in range(1, 9)}))
    assert voted == {"S03": "female"}  # 8 radio lines and a clean one: 3.8 votes, one of them clean


def test_decide_share_survives_float_weights() -> None:
    # female 4 + 2 * 0.1 = 4.2, male 1 + 8 * 0.1 = 1.8: exactly 70%, but 0.6999999999999998 in floats
    cues = _vote_cues(15)
    p = {**{i: 0.99 for i in range(1, 7)}, **{i: 0.01 for i in range(7, 16)}}
    data = _acoustic({i: SCREAM for i in (5, 6, *range(8, 16))})
    assert decide(cues, SPEAKERS, p, acoustic_data=data, distorted_weight=0.1)[0] == {"S03": "female"}


def test_decide_distorted_line_does_not_beat_the_voted_gender() -> None:
    cues = _vote_cues(5)
    p = {1: 0.04, 2: 0.03, 3: 0.02, 4: 0.99, 5: 0.01}
    data = _acoustic({4: RADIO, 5: SCREAM})
    voted, lines = decide(cues, SPEAKERS, p, acoustic_data=data)
    assert voted == {"S03": "male"}
    assert 4 not in lines  # even at p = 0.99 the radio line follows the clean vote
    assert lines == {1: "male", 2: "male", 3: "male", 5: "male"}  # an agreeing distorted line is harmless
    changed = line_gender.apply(cues, [dict(s) for s in SPEAKERS], voted, lines)
    assert changed == 5 and all(c["gender"] == "male" for c in cues)
    # the same line, clean: it keeps its own voice (a mixed cluster)
    assert decide(_vote_cues(5), SPEAKERS, p, acoustic_data=_acoustic({5: SCREAM}))[1][4] == "female"


def test_decide_distorted_line_of_unknown_speaker_needs_higher_confidence() -> None:
    cues = _vote_cues(6)
    p = {1: 0.92, 2: 0.95, 3: 0.97, 4: 0.08, 5: 0.05, 6: 0.93}
    data = _acoustic({1: RADIO, 2: RADIO, 3: SCREAM, 4: SCREAM, 5: STRONG_ECHO, 6: WEAK_ECHO})
    voted, lines = decide(cues, SPEAKERS, p, acoustic_data=data)
    assert voted == {}
    # 0.92 / 0.08 are dropped; 0.95 / 0.05 (inclusive) pass; a weak echo is a clean line (0.9 is enough)
    assert lines == {2: "female", 3: "female", 5: "male", 6: "female"}


def test_decide_known_speakers_are_not_touched() -> None:
    cues = [_cue(1, "S02", "female"), _cue(2, "S02", "female"), _cue(3, "S02", "female")]
    assert decide(cues, SPEAKERS, {1: 0.01, 2: 0.01, 3: 0.01}, acoustic_data=_acoustic({1: RADIO})) == ({}, {})


# --- calibrate_p_female -----------------------------------------------------------------------------------------


def test_calibrate_keeps_clean_long_lines() -> None:
    for p in (0.02, 0.1, 0.5, 0.9, 0.97):
        assert calibrate_p_female(p, 1200) == pytest.approx(p)
        assert calibrate_p_female(p, 5000) == pytest.approx(p)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_calibrate_non_finite_is_one_half(value: float) -> None:
    assert calibrate_p_female(value, 1000) == 0.5
    assert calibrate_p_female(value, 3000, acoustic_flags=["scream_cry"]) == 0.5


def test_calibrate_keeps_one_half() -> None:
    assert calibrate_p_female(0.5, 600) == pytest.approx(0.5)
    assert calibrate_p_female(0.5, 3000, acoustic_flags=("scream_cry", "band_limited_radio")) == pytest.approx(0.5)


def test_calibrate_pulls_short_lines_towards_one_half() -> None:
    assert 0.5 < calibrate_p_female(0.95, 600) < calibrate_p_female(0.95, 900) < 0.95
    assert 0.05 < calibrate_p_female(0.05, 900) < calibrate_p_female(0.05, 600) < 0.5
    assert calibrate_p_female(0.95, 500) == pytest.approx(calibrate_p_female(0.95, 100))  # capped at min_ms
    assert calibrate_p_female(0.95, 500) == pytest.approx(1 / (1 + np.exp(-np.log(19.0) / 1.5)))
    assert calibrate_p_female(0.95, 600) + calibrate_p_female(0.05, 600) == pytest.approx(1.0)  # symmetric


def test_calibrate_pulls_distorted_lines_towards_one_half() -> None:
    one = calibrate_p_female(0.95, 3000, acoustic_flags=["scream_cry"])
    two = calibrate_p_female(0.95, 3000, acoustic_flags=["scream_cry", "band_limited_radio"])
    three = calibrate_p_female(0.95, 3000, acoustic_flags=["scream_cry", "band_limited_radio", "reverb_proxy"])
    assert 0.5 < two < one < 0.95 and three == pytest.approx(two)  # at most two flags count
    assert one == pytest.approx(1 / (1 + np.exp(-np.log(19.0) / 1.45)))
    assert calibrate_p_female(0.95, 600, acoustic_flags=["scream_cry"]) < min(one, calibrate_p_female(0.95, 600))


def test_calibrate_is_monotonic_and_bounded() -> None:
    grid = np.linspace(0.0, 1.0, 201)
    for duration, flags in ((600, ()), (3000, ("scream_cry",)), (500, ("scream_cry", "band_limited_radio")),
                            (3000, ())):
        values = [calibrate_p_female(float(p), duration, acoustic_flags=flags) for p in grid]
        assert all(0.0 < v < 1.0 for v in values)
        assert all(b >= a for a, b in zip(values, values[1:]))
        assert all(b > a for a, b in zip(values[1:-1], values[2:-1]))  # strictly inside the clipped ends


# --- main -------------------------------------------------------------------------------------------------------


class _FakeEstimator:
    def __init__(self, device: str = "cpu") -> None:
        self.device = device

    def load(self) -> None:
        return None

    def predict(self, piece: np.ndarray) -> tuple[None, list[float]]:
        return None, [0.5, 0.5, 0.0]


def _episode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, voice_p: dict[int, float],
             profiles: dict[int, dict[str, Any]] | None, cues: list[dict[str, Any]]) -> Path:
    import stt.audio
    import stt.voice
    import stt.voice_audit

    folder = tmp_path / "ep"
    folder.mkdir()
    (folder / "subs.en.json").write_text(json.dumps(cues, ensure_ascii=False), encoding="utf-8")
    (folder / "speakers.json").write_text(json.dumps(SPEAKERS[:2], ensure_ascii=False), encoding="utf-8")
    if profiles is not None:
        save_acoustic(folder / "acoustic.json", {**_acoustic(profiles), "cues_sha1": cues_fingerprint(cues),
                                                 "cues_count": len(cues)})
    classifier, weights = tmp_path / "gender.npz", tmp_path / "avg_model.pt"
    classifier.write_bytes(b"x")
    weights.write_bytes(b"x")
    monkeypatch.setattr(line_gender, "gender_files", lambda: (classifier, weights))
    monkeypatch.setattr(line_gender, "voice_p_female", lambda *args, **kwargs: dict(voice_p))
    monkeypatch.setattr(stt.audio, "read_wav", lambda path: np.zeros(16000, dtype=np.float32))
    monkeypatch.setattr(stt.voice, "AgeGenderEstimator", _FakeEstimator)
    monkeypatch.setattr(stt.voice_audit, "span_prints", lambda *args, **kwargs: {})
    return folder


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_main_writes_distorted_hints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cues = [_cue(1, "S02", "female"), _cue(2, "S02", "female"), _cue(3, "S01", "male")]
    folder = _episode(tmp_path, monkeypatch, {1: 0.02, 2: 0.03, 3: 0.99}, {1: RADIO, 2: CLEAN, 3: RADIO}, cues)
    assert line_gender.main([str(folder), "--device", "cpu"]) == 0
    report = _load(folder / "line_gender.json")["voice_override"]
    assert report["distorted_hints"] == [{"index": 1, "speaker": "S02", "speaker_gender": "female",
                                          "heard_gender": "male", "p_female": 0.02,
                                          "acoustic_flags": ["band_limited_radio"]}]
    assert report["changed"] == 1 and [c["index"] for c in report["cues"]] == [2]
    assert report["hosts"] == ["S01"]  # the host is skipped: no change and no hint for cue 3
    assert _load(folder / "line_gender.json")["cues_sha1"] == cues_fingerprint(cues)  # for stt.review
    saved = _load(folder / "subs.en.json")
    assert [c["gender"] for c in saved] == ["female", "male", "male"]
    assert "gender_by_voice" not in saved[0] and "gender_by_voice" in saved[1]


def test_main_without_acoustic_json_writes_empty_hints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cues = [_cue(1, "S02", "female")]
    folder = _episode(tmp_path, monkeypatch, {1: 0.02}, None, cues)
    assert line_gender.main([str(folder), "--device", "cpu"]) == 0
    report = _load(folder / "line_gender.json")["voice_override"]
    assert report["distorted_hints"] == [] and report["changed"] == 1
    assert _load(folder / "subs.en.json")[0]["gender"] == "male"


def test_main_ignores_stale_acoustic_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cues = [_cue(1, "S02", "female")]
    folder = _episode(tmp_path, monkeypatch, {1: 0.02}, {1: RADIO}, cues)
    stale = _load(folder / "acoustic.json")
    stale["cues_sha1"] = "000000000000"  # the subtitles changed after the analysis
    (folder / "acoustic.json").write_text(json.dumps(stale), encoding="utf-8")
    assert line_gender.main([str(folder), "--device", "cpu"]) == 0
    report = _load(folder / "line_gender.json")["voice_override"]
    assert report["distorted_hints"] == [] and report["changed"] == 1


def test_main_calibrate_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cues = [_cue(1, "S02", "female", duration=600, end=10_600)]
    folder = _episode(tmp_path, monkeypatch, {1: 0.08}, None, cues)
    assert line_gender.main([str(folder), "--device", "cpu"]) == 0
    assert _load(folder / "line_gender.json")["voice_override"]["changed"] == 1  # default: no calibration
    assert line_gender.main([str(folder), "--device", "cpu", "--calibrate"]) == 0
    assert _load(folder / "line_gender.json")["voice_override"]["changed"] == 0
    assert _load(folder / "subs.en.json")[0]["gender"] == "female"


# --- the voice prints come from stt.line_prints on a rerun -----------------------------------------------------------


def test_voice_p_female_reuses_cached_prints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import stt.refine_speakers

    folder = tmp_path / "ep"
    folder.mkdir()
    (folder / "audio.wav").write_bytes(b"RIFF....")
    classifier, weights = tmp_path / "gender.npz", tmp_path / "avg_model.pt"
    np.savez(classifier, model="resnet293-ft", w=np.array([1.0, 0.0]), b=0.0, max_s=6.0, bucket_s=0.25, min_s=0.5)
    weights.write_bytes(b"weights")
    monkeypatch.setattr(line_gender, "gender_files", lambda: (classifier, weights))
    loads: list[str] = []
    embedded: list[int] = []

    class _Model:
        def eval(self) -> "_Model":
            return self

    class _Torch:
        def __init__(self, name: str, device: str) -> None:
            loads.append(name)
            self.model = _Model()

    def fake_prints(model: Any, clips: list[np.ndarray], **kwargs: Any) -> np.ndarray:
        embedded.append(len(clips))
        return np.array([[4.0, 0.0] if clip.mean() > 0 else [-4.0, 0.0] for clip in clips], dtype=np.float32)

    monkeypatch.setattr(stt.refine_speakers, "WespeakerTorch", _Torch)
    monkeypatch.setattr(line_gender, "voice_prints", fake_prints)
    audio = np.zeros(60 * 16000, dtype=np.float32)
    audio[10 * 16000:12 * 16000] = 0.5  # cue 1 has a positive print
    cues = [_cue(1, "S02", "female", end=11_500), _cue(2, "S02", "female")]
    first = line_gender.voice_p_female(cues, audio, 0.0, _FakeEstimator(), "cpu", cache_folder=folder)
    assert loads == ["resnet293-ft"] and embedded == [2]
    assert (folder / "line_prints.gender.resnet293-ft.npz").exists()
    # renumbered lines of the same times: every print from the cache, the model is not loaded
    renumbered = [dict(cues[1], index=7), dict(cues[0], index=8)]
    second = line_gender.voice_p_female(renumbered, audio, 0.0, _FakeEstimator(), "cpu", cache_folder=folder)
    assert loads == ["resnet293-ft"] and embedded == [2]
    assert second == {7: pytest.approx(first[2]), 8: pytest.approx(first[1])}
    # without a cache folder it embeds as before
    line_gender.voice_p_female(cues, audio, 0.0, _FakeEstimator(), "cpu")
    assert len(loads) == 2
    # another bucket length in the classifier: the cached prints were cropped otherwise, embedded again
    np.savez(classifier, model="resnet293-ft", w=np.array([1.0, 0.0]), b=0.0, max_s=6.0, bucket_s=0.5, min_s=0.5)
    line_gender.voice_p_female(cues, audio, 0.0, _FakeEstimator(), "cpu", cache_folder=folder)
    assert embedded[-1] == 2


def test_voice_p_female_passes_bucket_s_to_the_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import stt.line_prints
    import stt.refine_speakers

    folder = tmp_path / "ep"
    folder.mkdir()
    classifier, weights = tmp_path / "gender.npz", tmp_path / "avg_model.pt"
    np.savez(classifier, model="resnet293-ft", w=np.array([1.0, 0.0]), b=0.0, max_s=6.0, bucket_s=0.75, min_s=0.5)
    weights.write_bytes(b"weights")
    monkeypatch.setattr(line_gender, "gender_files", lambda: (classifier, weights))
    seen: dict[str, Any] = {}
    real_open = stt.line_prints.LinePrintCache.open

    def spy(folder_: Path, key: str, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return real_open(folder_, key, **kwargs)

    monkeypatch.setattr(stt.line_prints.LinePrintCache, "open", staticmethod(spy))

    class _Torch:
        def __init__(self, name: str, device: str) -> None:
            self.model = type("M", (), {"eval": lambda self: self})()

    monkeypatch.setattr(stt.refine_speakers, "WespeakerTorch", _Torch)
    monkeypatch.setattr(line_gender, "voice_prints",
                        lambda model, clips, **kw: np.ones((len(clips), 2), dtype=np.float32))
    audio = np.zeros(60 * 16000, dtype=np.float32)
    line_gender.voice_p_female([_cue(1, "S02", "female")], audio, 0.0, _FakeEstimator(), "cpu", cache_folder=folder)
    assert seen["bucket_s"] == pytest.approx(0.75)


def _guard_data(n: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]],
                                    dict[int, float], dict[int, np.ndarray]]:
    cards = [{"id": "M", "gender": "male"}, {"id": "F", "gender": "female"}]
    cues = [_cue(i, "M", "male") for i in range(1, n + 1)]
    cues += [_cue(i, "F", "female") for i in range(20, 25)] + [_cue(99, "M", "male")]
    p = {c["index"]: 0.2 if c["speaker"] == "M" else 0.8 for c in cues}
    p[99] = 0.99
    prints = {c["index"]: np.array([2., 0., 0.]) if c["speaker"] == "M" else np.array([0., 0., 3.])
              for c in cues}
    prints[99] = np.array([0.8, 0.6, 0.])
    return cues, cards, p, prints


def test_raw_flips_is_pure_and_manual_cards_are_protected() -> None:
    import copy

    cues, cards, p, _ = _guard_data()
    before = copy.deepcopy(cues)
    assert line_gender.raw_flips(cues, cards, p) == {99: ("female", 0.99)}
    assert cues == before
    cards[0]["gender_source"] = "manual"
    assert line_gender.raw_flips(cues, cards, p) == {}
    cues[-1].update(gender="female", gender_by_voice={"p_female": 0.99})
    assert override(cues, cards, p) == []
    assert cues[-1]["gender"] == "male" and "gender_by_voice" not in cues[-1]


def test_own_voice_cancels_and_legacy_default_still_flips() -> None:
    import copy

    cues, cards, p, prints = _guard_data()
    before = copy.deepcopy(cues)
    hints = line_gender.own_voice_guard(cues, cards, p, line_gender.raw_flips(cues, cards, p), prints)
    assert cues == before
    assert hints[99] == {"index": 99, "speaker": "M", "speaker_gender": "male", "heard_gender": "female",
                         "p_female": 0.99, "own_cos": pytest.approx(0.8), "best_new_cos": 0.,
                         "best_new_speaker": "F", "best_card_gender_cos": pytest.approx(0.8),
                         "agree_share": pytest.approx(8 / 9), "agree_n": 9}
    own: list[dict[str, Any]] = []
    assert override(cues, cards, p, line_prints=prints, own_hints_out=own) == []
    assert own == [hints[99]] and cues[-1]["gender"] == "male" and "gender_by_voice" not in cues[-1]
    assert [c["index"] for c in override(cues, cards, p)] == [99]
    assert override(cues, cards, p, line_prints=prints) == []
    assert cues[-1]["gender"] == "male" and "gender_by_voice" not in cues[-1]


@pytest.mark.parametrize("reason", ["closer_opposite", "closer_same", "murphy", "few_lines", "few_prints",
                                   "missing_candidate", "bad_candidate", "bad_centroid", "mixed_widths",
                                   "no_opposite"])
def test_guard_abstains_without_each_required_piece(reason: str) -> None:
    cues, cards, p, prints = _guard_data(3 if reason == "few_lines" else 8)
    if reason == "closer_opposite":
        prints[99] = np.array([0.6, 0., 0.8])
    elif reason == "closer_same":
        cards[1]["gender"] = "male"
        p.update({i: 0.2 for i in range(20, 25)})
        prints[99] = np.array([0.6, 0., 0.8])
    elif reason == "murphy":
        p.update({i: 0.6 for i in range(1, 4)})  # 5/9 < .75; wrong card, even though the prints agree
        for i in range(4, 9):
            prints.pop(i)  # agreement must not be measured on just the prints
    elif reason == "few_prints":
        for i in range(3, 9):
            prints.pop(i)
    elif reason == "missing_candidate":
        prints.pop(99)
    elif reason == "bad_candidate":
        prints[99] = np.array([np.nan, 0., 0.])
    elif reason == "bad_centroid":
        for i in range(1, 9):
            prints[i] = np.zeros(3)
    elif reason == "mixed_widths":
        prints[1] = np.ones(2)
    elif reason == "no_opposite":
        for i in range(20, 25):
            prints.pop(i)
    assert line_gender.own_voice_guard(cues, cards, p, line_gender.raw_flips(cues, cards, p), prints) == {}
    assert 99 in {c["index"] for c in override(cues, cards, p, line_prints=prints)}


@pytest.mark.parametrize(("own_cos", "opposite_cos", "cancel"),
                         [(0.25, 0.20, True), (0.249, 0.1, False), (0.8, 0.751, False),
                          (0.8, 0.75, True), (0.8, None, False)])
def test_guard_exact_cosine_and_margin_boundaries(own_cos: float, opposite_cos: float | None, cancel: bool) -> None:
    cues, cards, p, prints = _guard_data()
    prints[99] = np.array([1., 0., 0.])
    for i in range(1, 9):
        prints[i] = np.array([own_cos, np.sqrt(1 - own_cos ** 2), 0.])
    for i in range(20, 25):
        if opposite_cos is None:
            prints.pop(i)
        else:
            prints[i] = np.array([opposite_cos, 0., np.sqrt(1 - opposite_cos ** 2)])
    assert bool(line_gender.own_voice_guard(cues, cards, p, line_gender.raw_flips(cues, cards, p), prints)) == cancel


def test_guard_agreement_threshold_all_clean_lines_and_gender_tie() -> None:
    # 7 non-flip clean lines + 1 flip candidate (#99) = 8 scored clean lines total.
    cues, cards, p, prints = _guard_data(7)
    p[1] = 0.5  # male requires < .5 (6/8 = 0.75); female includes .5 (7/8 = 0.875)
    for i in range(4, 8):
        prints.pop(i)  # agreement still spans all 8 scored clean lines, not only the 3 with prints
    hints = line_gender.own_voice_guard(cues, cards, p, line_gender.raw_flips(cues, cards, p), prints)
    assert hints[99]["agree_share"] == pytest.approx(0.75) and hints[99]["agree_n"] == 8
    p_below = {**p, 2: 0.5}  # 5/8 = 0.625 < 0.75 -> abstains
    assert line_gender.own_voice_guard(cues, cards, p_below, line_gender.raw_flips(cues, cards, p_below), prints) == {}
    cards[0]["gender"], cards[1]["gender"] = "female", "male"
    p_inv = {idx: 1 - value for idx, value in p.items()}
    flipped = line_gender.own_voice_guard(cues, cards, p_inv, line_gender.raw_flips(cues, cards, p_inv), prints)
    assert flipped[99]["agree_share"] == pytest.approx(7 / 8) and flipped[99]["agree_n"] == 8


@pytest.mark.parametrize("excluded", ["ocr", "on_screen", "fill", "non_speech", "empty", "short", "distorted", "unscored"])
def test_guard_ignores_unclean_lines(excluded: str) -> None:
    # 4 non-flip clean lines + #99 = 5 scored clean lines (cancels before cue 0 is excluded, abstains after).
    cues, cards, p, prints = _guard_data(4)
    assert 99 in line_gender.own_voice_guard(cues, cards, p, line_gender.raw_flips(cues, cards, p), prints)
    if excluded == "empty":
        cues[0]["text"] = [" "]
    elif excluded == "short":
        cues[0]["duration"] = 499
    elif excluded == "unscored":
        p.pop(1)
    elif excluded != "distorted":
        cues[0][excluded] = True
    acoustic = _acoustic({1: RADIO}) if excluded == "distorted" else None
    assert line_gender.own_voice_guard(cues, cards, p, line_gender.raw_flips(cues, cards, p), prints, acoustic) == {}


def test_guard_centroid_uses_longest_24_prints_and_ties_are_own_first() -> None:
    cards = [{"id": "M", "gender": "male"}, {"id": "F", "gender": "female"}]
    cues = [_cue(i, "M", "male") for i in range(1, 26)] + [_cue(99, "M", "male")]
    cues += [_cue(i, "F", "female") for i in range(200, 205)]
    prints = {c["index"]: np.array([1., 0., 0.]) if c["speaker"] == "M" else np.array([0., 0., 1.]) for c in cues}
    prints[1] = np.array([-1., 0., 0.])
    cues[0]["duration"] = 500  # shortest line of M: dropped from the 24-line centroid
    p = {c["index"]: 0.2 if c["speaker"] == "M" else 0.8 for c in cues}
    p[99] = 0.99
    hints = line_gender.own_voice_guard(cues, cards, p, {99: ("female", 0.99)}, prints)
    assert hints[99]["own_cos"] == pytest.approx(1.)
    cards.append({"id": "T", "gender": "male"})
    for idx in range(40, 45):
        cues.append(_cue(idx, "T", "male"))
        p[idx], prints[idx] = 0.2, np.array([1., 0., 0.])
    assert 99 in line_gender.own_voice_guard(cues, cards, p, {99: ("female", 0.99)}, prints)


def test_guard_counts_raw_flips_against_card_agreement() -> None:
    """Wrong-card speaker with 20 strong flips and 5 weak agreeing lines must NOT appear 100% agreeing."""
    cards = [{"id": "M", "gender": "male"}, {"id": "F", "gender": "female"}]
    cues = [_cue(i, "M", "male") for i in range(1, 26)] + [_cue(i, "F", "female") for i in range(100, 105)]
    p = {i: 0.2 if i <= 5 else 0.96 for i in range(1, 26)}  # 5 agree, 20 strong female flips -> 20% agreement
    p.update({i: 0.8 for i in range(100, 105)})
    prints = {c["index"]: np.array([1., 0., 0.]) if c["speaker"] == "M" else np.array([0., 0., 1.]) for c in cues}
    raw = line_gender.raw_flips(cues, cards, p)
    assert len(raw) == 20
    assert line_gender.own_voice_guard(cues, cards, p, raw, prints) == {}
    changes = override(cues, cards, p, line_prints=prints, smooth_monologue=False)
    assert len(changes) == 20


def test_guard_treats_split_clusters_of_same_person_as_allies() -> None:
    cues, cards, p, prints = _guard_data()
    cards[0]["person_id"] = "p_frank"
    cards.append({"id": "M2", "gender": "male", "person_id": "p_frank"})
    for idx in range(40, 45):
        cues.append(_cue(idx, "M2", "male"))
        p[idx] = 0.2
        prints[idx] = np.array([0.8, 0.6, 0.])  # closer to #99 (cos=1.0) than M's centroid (cos=0.8)
    raw = line_gender.raw_flips(cues, cards, p)
    assert 99 in line_gender.own_voice_guard(cues, cards, p, raw, prints)
    # Different person_id: M2 is now a rival male speaker, so guard abstains.
    cards[-1]["person_id"] = "p_other"
    assert line_gender.own_voice_guard(cues, cards, p, raw, prints) == {}


def test_distorted_flip_takes_priority_over_own_voice_guard() -> None:
    cues, cards, p, prints = _guard_data()
    distorted: list[dict[str, Any]] = []
    own: list[dict[str, Any]] = []
    changes = override(cues, cards, p, acoustic_data=_acoustic({99: RADIO}), hints_out=distorted,
                       line_prints=prints, own_hints_out=own)
    assert changes == [] and own == []
    assert [h["index"] for h in distorted] == [99]
    assert cues[-1]["gender"] == "male"


@pytest.mark.parametrize("bad_p", [float("nan"), float("inf"), float("-inf")])
def test_raw_flips_ignores_non_finite_p_female(bad_p: float) -> None:
    cues, cards, p, prints = _guard_data()
    p[99] = bad_p
    assert line_gender.raw_flips(cues, cards, p) == {}
    p[1] = bad_p
    p[99] = 0.99
    hints = line_gender.own_voice_guard(cues, cards, p, line_gender.raw_flips(cues, cards, p), prints)
    assert hints[99]["agree_n"] == 8  # cue 1 with non-finite p is excluded from scored_clean


def test_main_degrades_gracefully_when_guard_weights_are_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import voice_audit

    cues, cards, p, _ = _guard_data()
    folder = _episode(tmp_path, monkeypatch, p, None, cues)
    (folder / "speakers.json").write_text(json.dumps(cards), encoding="utf-8")
    monkeypatch.setattr(voice_audit, "model_sha256", lambda: "missing:/nonexistent/avg_model.pt")
    monkeypatch.setattr(voice_audit, "span_prints", lambda *a, **k: pytest.fail("should not embed without weights"))
    assert line_gender.main([str(folder), "--device", "cpu"]) == 0
    report = _load(folder / "line_gender.json")["voice_override"]
    assert report["changed"] == 1 and report["own_voice_hints"] == []
    assert _load(folder / "subs.en.json")[-1]["gender"] == "female"


def test_main_embeds_only_candidates_and_top_24_clean_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import voice_audit
    from stt.line_prints import LinePrintCache

    cards = [{"id": "M", "gender": "male"}, {"id": "F", "gender": "female"}]
    cues = [_cue(i, "M", "male", duration=1000 + i * 10, end=i * 10_000 + 1000 + i * 10) for i in range(1, 31)]
    cues.append(_cue(31, "M", "male", ocr=True))
    cues.append(_cue(32, "M", "male", duration=400, end=32 * 10_000 + 400))
    cues += [_cue(i, "F", "female") for i in range(100, 105)] + [_cue(99, "M", "male")]
    p = {c["index"]: 0.2 if c["speaker"] == "M" else 0.8 for c in cues}
    p[99] = 0.99
    folder = _episode(tmp_path, monkeypatch, p, None, cues)
    (folder / "speakers.json").write_text(json.dumps(cards), encoding="utf-8")
    requested_spans: list[tuple[int, int]] = []

    monkeypatch.setattr(LinePrintCache, "open", staticmethod(lambda *a, **k: object()))
    monkeypatch.setattr(voice_audit, "model_sha256", lambda: "hash")

    def fake_span_prints(spans: list[tuple[int, int]], *_: Any) -> dict[tuple[int, int], np.ndarray]:
        requested_spans.extend(spans)
        by_span = {(c["start"], c["end"]): c for c in cues}
        return {s: np.array([1., 0., 0.]) if by_span[s]["speaker"] == "M" else np.array([0., 0., 1.]) for s in spans}

    monkeypatch.setattr(voice_audit, "span_prints", fake_span_prints)
    assert line_gender.main([str(folder), "--device", "cpu"]) == 0
    by_span = {(c["start"], c["end"]): c["index"] for c in cues}
    embedded_ids = {by_span[s] for s in requested_spans}
    # 1 candidate (#99) + top 24 longest clean lines of M (7..30) + 5 clean lines of F (100..104) = 30 spans.
    assert 99 in embedded_ids and 31 not in embedded_ids and 32 not in embedded_ids
    assert {1, 2, 3, 4, 5, 6}.isdisjoint(embedded_ids)
    assert embedded_ids == ({99} | set(range(7, 31)) | set(range(100, 105)))


def test_cancelled_flip_cannot_shield_neighbor_from_smoothing() -> None:
    cues, cards, p, prints = _guard_data()
    nearby = [dict(_cue(i, "M", "male"), start=i * 2000, end=i * 2000 + 1500) for i in (90, 91, 92, 93)]
    cues = cues[:-1] + nearby
    p.update({90: 0.2, 91: 0.99, 92: 0.99, 93: 0.2})
    prints[91], prints[92] = np.array([0.8, 0.6, 0.]), np.array([0., 0., 1.])
    hints: list[dict[str, Any]] = []
    assert override(cues, cards, p, line_prints=prints, own_hints_out=hints) == []
    assert [h["index"] for h in hints] == [91]
    assert all("gender_by_voice" not in c for c in cues)


def test_main_guard_uses_shared_audit_cache_and_saves_hints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import voice_audit
    from stt.line_prints import LinePrintCache

    cues, cards, p, prints = _guard_data()
    folder = _episode(tmp_path, monkeypatch, p, None, cues)
    (folder / "speakers.json").write_text(json.dumps(cards), encoding="utf-8")
    (folder / "source.json").write_text('{"start": 12.5}', encoding="utf-8")
    seen: dict[str, Any] = {}

    def open_cache(folder_: Path, key: str, **kwargs: Any) -> Any:
        seen.update(folder=folder_, key=key, **kwargs)
        return object()

    def span_prints(spans: list[tuple[int, int]], audio: np.ndarray, embed: Any, cache: Any,
                    offset: float) -> dict[tuple[int, int], np.ndarray]:
        assert isinstance(embed, voice_audit.LazyEmbedder) and embed.device == "cpu" and offset == 12.5
        return {(c["start"], c["end"]): prints[c["index"]] for c in cues}

    monkeypatch.setattr(LinePrintCache, "open", staticmethod(open_cache))
    monkeypatch.setattr(voice_audit, "model_sha256", lambda: "hash")
    monkeypatch.setattr(voice_audit, "span_prints", span_prints)
    assert line_gender.main([str(folder), "--device", "cpu"]) == 0
    assert seen == {"folder": folder, "key": voice_audit.CACHE_KEY, "audio_path": folder / "audio.wav",
                    "offset_ms": 12500., "model_sha256": "hash", "max_s": 6., "min_s": 0.5}
    report = _load(folder / "line_gender.json")["voice_override"]
    assert report["changed"] == 0 and report["own_voice_hints"][0]["index"] == 99
    assert report["distorted_hints"] == [] and _load(folder / "subs.en.json")[-1]["gender"] == "male"


@pytest.mark.parametrize("disabled", [False, True])
def test_main_no_candidates_or_disabled_guard_never_loads_embedder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                 disabled: bool) -> None:
    from stt import voice_audit

    folder = _episode(tmp_path, monkeypatch, {1: 0.02 if disabled else 0.8}, None, [_cue(1, "S02", "female")])
    monkeypatch.setattr(voice_audit, "LazyEmbedder", lambda *a: pytest.fail("guard embedder loaded"))
    monkeypatch.setattr(voice_audit, "model_sha256", lambda: pytest.fail("guard weights read"))
    assert line_gender.main([str(folder), "--device", "cpu"] + (["--no-own-voice-guard"] if disabled else [])) == 0
    report = _load(folder / "line_gender.json")["voice_override"]
    assert report["own_voice_hints"] == [] and report["changed"] == int(disabled)
