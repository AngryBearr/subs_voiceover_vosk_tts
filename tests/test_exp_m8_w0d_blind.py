"""Milestone 8 Wave 0D: the multi-emotion shoot-out and its blind pack (``research.exp_m8_w0d_blind``; CPU, fakes)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from research import exp_m8_w0c_fish as w0cf
from research import exp_m8_w0d_blind as w0d
from tests.test_exp_m8_w0b import _tone
from tests.test_exp_m8_w0c_fish import PitchScorer, _prepare
from ui import blind_decode, blind_listen

CALM_HZ = {"ann": 210.0, "bob": 150.0}  # every take stays inside the 70-450 Hz pitch tracker
NAMES = {"ann": "Ann", "bob": "Bob"}
LEAKS = ("M7_calm", "IndexTTS", "Fish", "ESpeech", "X-Voice", "xvoice", "bypass", "S2-Pro")


class Scorer(PitchScorer):
    """``PitchScorer`` plus the acoustic defect check of ``Scorer0C`` (no defects)."""

    def audio_flags(self, audio: np.ndarray, rate: int) -> list[str]:
        return []

    def alloc(self, wanted: float, text: str) -> float:
        """The free pitch nearest to ``wanted`` (a clip saying the same text may share one)."""
        base = 2.0 * round(wanted / 2.0)
        for step in range(400):
            hz = base + 2.0 * ((step + 1) // 2) * (1 if step % 2 else -1)
            if self.said.get(hz, text) == text:
                self.said[hz] = text
                return hz
        raise AssertionError("no free pitch")


# --- the selection ----------------------------------------------------------------------------------------------------
SCENES = (("ann_angry", "ann", "alpha", "angry", 5.0), ("ann_sad", "ann", "alpha", "sad", 15.0),
          ("ann_calm", "ann", "alpha", "neutral", 25.0), ("bob_excited", "bob", "beta", "excited", 35.0),
          ("bob_whisper", "bob", "beta", "whisper", 45.0), ("ann_angry2", "ann", "alpha", "angry", 52.0))
RU = {"angry": "Немедленно отвечай мне прямо сейчас", "sad": "Мне очень жаль что так вышло",
      "neutral": "Сегодня хорошая погода для прогулки", "excited": "Невероятно, команда правда победила",
      "whisper": "Тихонько, сейчас охрана услышит"}


def _selection(root: Path) -> tuple[Path, dict[str, Any]]:
    episode = root / "ep"
    episode.mkdir(parents=True)
    rate = 16000
    audio = np.zeros(rate * 64, dtype=np.float32)
    for _, cid, _, _, start in SCENES:
        audio[int(start * rate):int((start + 4.0) * rate)] = _tone(4.0, 0.1, rate, CALM_HZ[cid] * 1.3)
    sf.write(str(episode / "audio.wav"), audio, rate, subtype="PCM_16")
    (episode / "dub.ru.f5.json").write_text(json.dumps([{"index": 7, "start": 25000, "end": 29000}]),
                                            encoding="utf-8")
    (episode / "video.mkv").write_bytes(b"not really a video")
    characters = []
    for cid, hz in CALM_HZ.items():
        name = NAMES[cid]
        sf.write(str(root / f"{name}.ru.wav"), _tone(5.0, 0.1, 24000, hz), 24000, subtype="PCM_16")
        sf.write(str(root / f"{name}.en.wav"), _tone(5.0, 0.1, 24000, hz), 24000, subtype="PCM_16")
        characters.append({"id": cid, "show": "alpha" if cid == "ann" else "beta", "speaker": "S01", "name": name,
                           "sex": "female" if cid == "ann" else "male", "calm_ru_wav": str(root / f"{name}.ru.wav"),
                           "calm_ru_text": "Сегодня хорошая погода для прогулки.",
                           "calm_en_wav": str(root / f"{name}.en.wav"), "calm_en_text": "A calm day.",
                           **({"calm_en_arousal": hz / 300.0, "calm_en_valence": 0.5, "calm_en_f0_hz": hz}
                              if cid == "ann" else {}),
                           "centroid_cues": [{"start_s": 25.0, "end_s": 29.0}] if cid == "ann" else [7]})
    scenes = [{"id": sid, "character_id": cid, "show": show, "emotion": emotion, "cue_index": n,
               "start_s": start, "end_s": start + 4.0, "text_en": "Are you serious right now?",
               "text_ru": RU[emotion], "arousal": 0.6, "valence": 0.4,
               "arousal_delta": {"angry": 0.2, "excited": 0.2, "sad": -0.15, "whisper": -0.2}.get(emotion, 0.01),
               "scene_note": "у костра"} for n, (sid, cid, show, emotion, start) in enumerate(SCENES)]
    data = {"schema": w0d.SCHEMA,
            "shows": {"alpha": {"title": "Alpha Show", "episode": str(episode), "video": str(episode / "video.mkv")},
                      "beta": {"title": "Beta Show", "episode": str(episode), "video": str(root / "gone.mkv")}},
            "characters": characters, "scenes": scenes}
    path = root / "scenes_selection.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path, data


def test_selection_validation_and_pairs(tmp_path: Path) -> None:
    path, data = _selection(tmp_path)
    selection = w0d.load_selection(path)
    assert [s["emotion_label_ru"] for s in selection["scenes"]][:2] == ["Злость / резкость", "Грусть"]
    # two angry scenes of Ann give one pair; neutral gives none
    assert w0d.unique_pairs(selection) == [("ann", "angry"), ("ann", "sad"), ("bob", "excited"), ("bob", "whisper")]

    def broken(**change: Any) -> dict[str, Any]:
        copy = json.loads(json.dumps(data))
        for key, value in change.items():
            target, field = key.split("__")
            copy["scenes" if target == "scene" else "characters"][0][field] = value
        return copy

    with pytest.raises(w0d.SelectionError, match="emotion 'happy'"):
        w0d.validate_selection(broken(scene__emotion="happy"))
    with pytest.raises(w0d.SelectionError, match="missing text_ru"):
        w0d.validate_selection(broken(scene__text_ru=""))
    with pytest.raises(w0d.SelectionError, match="unknown character"):
        w0d.validate_selection(broken(scene__character_id="nobody"))
    with pytest.raises(w0d.SelectionError, match="bad time"):
        w0d.validate_selection(broken(scene__end_s=1.0))
    with pytest.raises(w0d.SelectionError, match="missing calm_ru_wav"):
        w0d.validate_selection(broken(character__calm_ru_wav=None))
    with pytest.raises(w0d.SelectionError, match="is not its character's"):
        w0d.validate_selection(broken(scene__show="beta"))
    dup = json.loads(json.dumps(data))
    dup["scenes"][1]["id"] = dup["scenes"][0]["id"]
    with pytest.raises(w0d.SelectionError, match="duplicate id"):
        w0d.validate_selection(dup)
    with pytest.raises(w0d.SelectionError, match="schema"):
        w0d.validate_selection({**data, "schema": "other/1"})


def test_emotion_settings_and_pitch_guard() -> None:
    assert w0d.EMO_VECTORS == {"angry": [0.0, 0.85, 0.0, 0.0, 0.15, 0.0, 0.0, 0.0],
                               "excited": [0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45, 0.0],
                               "sad": [0.0, 0.0, 0.80, 0.0, 0.0, 0.30, 0.0, 0.0],
                               "whisper": [0.0, 0.0, 0.15, 0.25, 0.0, 0.15, 0.0, 0.55]}
    assert all(len(v) == 8 for v in w0d.EMO_VECTORS.values())
    assert w0d.EMO_ALPHA == 0.80 and w0d.NORMALIZE_EMO_VEC is False and len(w0d.EN_SEEDS) == 3
    assert len(w0d.XV_SEEDS) == 4 and w0d.XV_SETTINGS == {"denoise_ref": False, "cfg_strength": 2.5,
                                                          "cfg_strength2": 4.0, "loudness_norm": True,
                                                          "post_processing": True}
    assert w0d.FISH_REF_TAGS == {"angry": ("shouting", "angry"), "excited": ("excited", "surprised"),
                                 "sad": ("sad", "sigh"), "whisper": ("whisper", "low voice")}
    assert [t for t, _ in w0d.FISH_DIRECT["angry"]] == ["angry", "shouting"]
    assert [t for t, _ in w0d.FISH_DIRECT["whisper"]] == ["whisper", "whisper"]
    assert [t for t, _ in w0d.FISH_DIRECT["neutral"]] == [None, None]
    assert all(len({s for _, s in takes}) == 2 for takes in w0d.FISH_DIRECT.values())
    for tags in w0d.FISH_REF_TAGS.values():
        for tag in tags:
            assert w0cf.fish_text("Привет.", tag) == f"[{tag}] Привет."
    # loud emotions may move 5.5 semitones, soft ones only 4.5
    assert w0d.f0_guard_ok(5.2, "angry") and w0d.f0_guard_ok(-5.4, "excited") and not w0d.f0_guard_ok(5.6, "angry")
    assert not w0d.f0_guard_ok(-5.2, "sad") and not w0d.f0_guard_ok(4.6, "whisper") and w0d.f0_guard_ok(-4.4, "sad")
    assert w0d.f0_guard_ok(None, "whisper") and not w0d.f0_guard_ok(None, "angry") and not w0d.f0_guard_ok(None, "sad")
    assert [w0d.direction(e) for e in w0d.EMOTIONS] == [1, 1, -1, -1, 0]
    assert w0d.arms_for("neutral") == ("M7_calm", "Fish_direct_RU") and w0d.arms_for("sad") == w0d.ARMS
    for text in w0d.RU_SCRIPTS.values():
        assert "+" not in text and not any(c.isascii() and c.isalpha() for c in text)


def test_scene_window_is_shared_and_10_to_14_seconds() -> None:
    assert w0d.scene_window(20.0, 24.0) == (16.0, 28.0)
    assert w0d.scene_window(1.0, 3.0) == (0.0, 12.0)
    assert w0d.scene_window(55.0, 59.0, audio_s=60.0) == (48.0, 60.0)
    start, end = w0d.scene_window(10.0, 21.0)
    assert end - start == pytest.approx(13.0) and start <= 9.0 and end >= 22.0
    for a, b in ((0.0, 1.0), (30.0, 32.5), (40.0, 51.5)):
        s, e = w0d.scene_window(a, b)
        assert 10.0 <= e - s <= 14.0 and s <= a and e >= b


def test_mixed_order_alternates_emotions() -> None:
    scenes = [{"id": f"{e}{n}", "emotion": e} for e, k in (("angry", 4), ("sad", 3), ("neutral", 2))
              for n in range(k)]
    order = w0d.mixed_order(scenes, 42)
    assert sorted(s["id"] for s in order) == sorted(s["id"] for s in scenes)
    assert all(a["emotion"] != b["emotion"] for a, b in zip(order, order[1:]))
    assert [s["id"] for s in w0d.mixed_order(scenes, 42)] == [s["id"] for s in order]


def test_pick_fish_ref_uses_the_emotion_guard_and_direction() -> None:
    def take(n: int, arousal: float, shift: float, **extra: Any) -> dict[str, Any]:
        return {"id": f"t{n}", "error": None, "cer": 0.0, "speech_s": 4.0, "cos_to_m7": 0.9, "cos_to_calm": 0.8,
                "f0_shift_vs_calm_st": shift, "arousal": arousal, "delta_arousal_vs_calm": arousal - 0.5,
                "audio_flags": [], **extra}

    takes = [take(1, 0.40, -2.0), take(2, 0.30, -3.9), take(3, 0.25, -5.0), take(4, 0.10, -9.0)]
    assert w0d.pick_fish_ref(takes, "sad")["id"] == "t2"  # -5.0 st would pass a loud guard, not a soft one
    loud = [take(1, 0.6, 2.0), take(2, 0.7, 5.3), take(3, 0.9, 6.0), take(4, 0.8, 3.0, speech_s=2.0)]
    assert w0d.fish_ref_failures(loud[3], "angry") == ["length"]
    assert w0d.pick_fish_ref(loud, "angry")["id"] == "t2"
    assert w0d.pick_fish_ref([take(1, 0.9, 7.0)], "excited") is None


# --- the whole flow with fake models and workers ----------------------------------------------------------------------
EN_FACTORS = {1: {1001: 1.2, 1002: 1.35, 1003: 2.0}, -1: {1001: 0.85, 1002: 0.8, 1003: 0.55}}
XV_FACTORS = {1: {3001: 1.1, 3002: 1.2, 3003: 1.3, 3004: 1.8}, -1: {3001: 0.9, 3002: 0.85, 3003: 0.8, 3004: 0.55}}
# per emotion direction: (first tag, seed) -> factor; the second tag's first seed sits between the two guards
FISH_REF_FACTORS = {1: {(0, 1001): 1.15, (0, 1002): 1.25, (1, 1001): 1.34, (1, 1002): 1.45},
                    -1: {(0, 1001): 0.90, (0, 1002): 0.80, (1, 1001): 0.74, (1, 1002): 0.55}}
ARM_FACTORS = {"M7_calm": {1: 1.0, -1: 1.0, 0: 1.0}, "IndexTTS_vec": {1: 1.15, -1: 0.88},
               "Fish_bypass_ESpeech": {1: 1.22, -1: 0.84}}


def _write(path: str, seconds: float, rate: int, hz: float) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.pad(_tone(seconds, 0.1, rate, hz), rate // 10), rate, subtype="PCM_16")


def _runners(scorer: Scorer, calls: dict[str, list[Any]]) -> dict[str, Any]:
    def indextts(todo: list[dict[str, Any]], work: Path) -> dict[str, Any]:
        calls["indextts"].append(todo)
        for item in todo:
            hz = scorer.alloc(CALM_HZ[item["character"]] * EN_FACTORS[w0d.direction(item["emotion"])][item["seed"]],
                              "")
            _write(item["out_wav"], 5.0, 24000, hz)
        return {"items": [{"id": i["id"], "out_wav": i["out_wav"], "error": None, "seconds": 5.0} for i in todo],
                "load_seconds": 9.0}

    def xvoice(todo: list[dict[str, Any]], work: Path) -> list[dict[str, Any]]:
        calls["xvoice"].append(todo)
        for item in todo:
            factor = XV_FACTORS[w0d.direction(item["emotion"])][item["seed"]]
            _write(item["out_wav"], 5.0, 24000, scorer.alloc(CALM_HZ[item["character"]] * factor, item["text"]))
        return [{"id": i["id"], "out_wav": i["out_wav"], "error": None} for i in todo]

    def fish(todo: list[dict[str, Any]], work: Path, cfg: w0cf.FishConfig) -> dict[str, Any]:
        calls["fish"].append(todo)
        for item in todo:
            sign = w0d.direction(item["emotion"])
            if item["role"] == "ref":
                n = w0d.FISH_REF_TAGS[item["emotion"]].index(item["tag"])
                factor, seconds = FISH_REF_FACTORS[sign][(n, item["seed"])], 5.0
            else:
                factor = {1: 1.25, -1: 0.80, 0: 1.03}[sign] + 0.02 * (item["seed"] - 2001)
                seconds = 2.0
            hz = scorer.alloc(CALM_HZ[item["character"]] * factor, item["plain_text"])
            _write(item["out_wav"], seconds, 44100, hz)
        return {"items": [{"id": i["id"], "out_wav": i["out_wav"], "sample_rate": 44100, "seconds": 5.0,
                           "error": None, "elapsed_s": 0.5, "frames": 100, "truncated": False} for i in todo],
                "vram": {"max_memory_allocated": 1}, "sample_rate": 44100, "load_s": 20.0}

    def f5(job: dict[str, Any], work: Path) -> list[dict[str, Any]]:
        calls["f5"].append(job)
        for item in job["items"]:
            factor = ARM_FACTORS[item["arm"]][w0d.direction(item["emotion"])]
            hz = scorer.alloc(CALM_HZ[item["character"]] * factor, item["text"].replace("+", ""))
            _write(item["out_wav"], 2.0, 24000, hz)
        return [{"key": i["key"], "error": None, "takes": 1, "attempts_run": 1} for i in job["items"]]

    return {"indextts": indextts, "xvoice": xvoice, "fish": fish, "f5": f5}


def _no_runner(*args: Any) -> Any:
    raise AssertionError("a finished stage was redone")


def _cutter(calls: list[Any]) -> Any:
    def cut(video: Path, start: float, seconds: float, out: Path) -> None:
        calls.append((video, start, seconds))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(f"video {start:.3f} {seconds:.3f}".encode())

    return cut


def _finisher(audio: np.ndarray, rate: int, lufs: float) -> tuple[np.ndarray, None, float]:
    return audio, None, 0.0


def test_full_flow_with_fakes(tmp_path: Path) -> None:
    path, _ = _selection(tmp_path / "src")
    selection = w0d.load_selection(path)
    out = tmp_path / "w0d"
    scorer = Scorer()
    calls: dict[str, list[Any]] = {"indextts": [], "xvoice": [], "fish": [], "f5": []}
    video_calls: list[Any] = []
    cfg = w0cf.FishConfig(repo=tmp_path / "fish", device="cpu")
    source_before = {p: p.stat().st_mtime_ns for p in (tmp_path / "src").rglob("*") if p.is_file()}

    done = w0d.run(out, selection, scorer=scorer, cfg=cfg, device="cpu", seed=42, prepare=_prepare,
                   runners=_runners(scorer, calls), finisher=_finisher, video_cutter=_cutter(video_calls))
    assert set(done) == {"prepare", "indextts", "xvoice", "fish", "espeech", "pack", "report"}

    # --- prepare: production text and one shared window per scene
    prep = done["prepare"]
    for scene in selection["scenes"]:
        line = prep["scenes"][scene["id"]]
        assert "+" in line["tts_text"] and line["f5_duration"] == 2.5 and line["window_s"] == 4.0
        assert 10.0 <= line["win_end"] - line["win_start"] <= 14.0
        assert line["onset_s"] == pytest.approx(scene["start_s"] - line["win_start"])
    assert prep["shows"]["alpha"]["f5"]["trim"]["edge_enabled"] is True
    calm = json.loads((out / "calm.json").read_text(encoding="utf-8"))
    assert calm["ann"]["centroid_source"] == "cues" and calm["bob"]["centroid_cues_used"] == 1
    assert calm["bob"]["calm_en"]["f0_median_hz"] == pytest.approx(150.0, rel=0.05)  # measured: not in the selection

    # --- IndexTTS: one load, 4 pairs x 3 seeds, strong vectors without normalization
    assert len(calls["indextts"]) == 1 and len(calls["indextts"][0]) == 4 * 3
    for item in calls["indextts"][0]:
        assert item["emo_vector"] == w0d.EMO_VECTORS[item["emotion"]] and item["emo_alpha"] == 0.80
        assert item["normalize_emo_vec"] is False and item["mode"] == "emo_vector"
        assert item["text"] == w0d.EN_SCRIPTS[item["emotion"]] and item["spk_audio_prompt"].endswith(".en.wav")
    indextts = done["indextts"]
    for take in indextts["takes"]:
        assert take["guard_ok"] == (take["seed"] != 1003), take  # the octave jump is out
    for cid, emotion in w0d.unique_pairs(selection):
        pick = indextts["picks"][cid][emotion]
        assert pick["seed"] != 1003 and abs(pick["f0_shift_vs_calm_st"]) <= w0d.F0_GUARD_ST[emotion]

    # --- X-Voice: one load, 4 seeds per picked EN reference, the emotion's Russian script
    assert len(calls["xvoice"]) == 1 and len(calls["xvoice"][0]) == 4 * 4
    assert all(i["text"] == w0d.RU_SCRIPTS[i["emotion"]] and not i["denoise_ref"] for i in calls["xvoice"][0])
    xvoice = done["xvoice"]
    for cid, emotion in w0d.unique_pairs(selection):
        ref = xvoice["ru_refs"][cid][emotion]
        assert ref is not None and abs(ref["f0_shift_vs_calm_ru_st"]) <= w0d.F0_GUARD_ST[emotion]
        assert w0d.direction(emotion) * ref["delta_arousal_vs_calm_ru"] > 0
        assert Path(ref["wav"]).with_suffix(".txt").read_text(encoding="utf-8").strip() == w0d.RU_SCRIPTS[emotion]
        assert sf.info(ref["wav"]).samplerate == 24000
    assert not any(t["picked"] for t in xvoice["takes"] if t["seed"] == 3004)

    # --- Fish: refs and direct takes in ONE load
    assert len(calls["fish"]) == 1
    fish_items = calls["fish"][0]
    refs = [i for i in fish_items if i["role"] == "ref"]
    direct = [i for i in fish_items if i["role"] == "direct"]
    assert len(refs) == 4 * 2 * 2 and len(direct) == 2 * len(selection["scenes"])
    assert all(i["ref_wav"].endswith(".ru.wav") and "+" not in i["text"] for i in fish_items)
    for item in refs:
        assert item["text"] == f"[{item['tag']}] {w0d.RU_SCRIPTS[item['emotion']]}"
    by_scene: dict[str, list[str | None]] = {}
    for item in direct:
        by_scene.setdefault(item["scene"], []).append(item["tag"])
        assert item["text"] == (f"[{item['tag']}] " if item["tag"] else "") + item["plain_text"]
    assert by_scene["ann_angry"] == ["angry", "shouting"] and by_scene["ann_calm"] == [None, None]
    assert by_scene["bob_whisper"] == ["whisper", "whisper"] and by_scene["ann_sad"] == ["sad", "sigh"]
    fish = done["fish"]
    for take in fish["ref_takes"]:
        n = w0d.FISH_REF_TAGS[take["emotion"]].index(take["tag"])
        if (n, take["seed"]) == (1, 1002):
            assert "f0_guard" in take["rejected"]
        if (n, take["seed"]) == (1, 1001):  # inside 5.5 st, outside 4.5 st
            assert ("f0_guard" in take["rejected"]) == (take["emotion"] in w0d.SOFT), take
    for cid, emotion in w0d.unique_pairs(selection):
        ref = fish["refs"][cid][emotion]
        expected = (1, 1001) if emotion in w0d.LOUD else (0, 1002)  # the biggest move inside the guard
        assert (w0d.FISH_REF_TAGS[emotion].index(ref["tag"]), ref["seed"]) == expected, (cid, emotion, ref)
        assert w0d.direction(emotion) * ref["delta_arousal_vs_calm"] > 0
    for sid, pick in fish["direct_picks"].items():
        assert pick["clean"] and pick["takes"] == 2

    # --- ESpeech: three arms, no alt_ref anywhere, every arm scored
    assert len(calls["f5"]) == 1 and calls["f5"][0]["rescue_alt_ref"] is False and calls["f5"][0]["attempts"] == 3
    sent = calls["f5"][0]["items"]
    assert not any("alt_ref_wav" in i or "alt_ref_text" in i for i in sent)
    emotional = [s for s in selection["scenes"] if s["emotion"] in w0d.EMOTIONAL]
    assert len(sent) == len(selection["scenes"]) + 2 * len(emotional)
    for item in sent:
        if item["arm"] == "M7_calm":
            assert item["ref_wav"].endswith(".ru.wav")
        else:
            assert "refs_ru" in item["ref_wav"] and item["emotion"] in w0d.EMOTIONAL
            assert item["ref_wav"].endswith("__xv.wav" if item["arm"] == "IndexTTS_vec" else "__fish.wav")
    espeech = done["espeech"]
    for scene in selection["scenes"]:
        arms = espeech["scenes"][scene["id"]]["arms"]
        assert list(arms) == list(w0d.arms_for(scene["emotion"]))
        for arm, entry in arms.items():
            assert entry["error"] is None and Path(entry["wav"]).is_file(), (scene["id"], arm)
            for key in ("arousal", "valence", "delta_vs_m7", "f0_shift_st", "cos_m7", "cos_centroid", "cer",
                        "stress", "defects", "overflow_s"):
                assert key in entry, key
            assert entry["cer"] == 0.0 and entry["defects"] == [] and not entry["fell_back"]
            if arm == "M7_calm":
                assert entry["delta_vs_m7"] == pytest.approx(0.0) and entry["f0_shift_st"] == pytest.approx(0.0)
            elif scene["emotion"] != "neutral":
                sign = w0d.direction(scene["emotion"])
                assert sign * entry["delta_vs_m7"] > 0 and entry["retention"] > 0, (scene["id"], arm)
                assert abs(entry["f0_shift_st"]) < w0d.F0_GUARD_ST[scene["emotion"]], (scene["id"], arm)
        assert sf.info(arms["Fish_direct_RU"]["listen_wav"]).samplerate == 44100

    # --- the blind pack
    pack_dir = out / "blind_pack"
    app = blind_listen.BlindListenApp(pack_dir)
    assert len(app.collection.packs) == 1
    pack = app.collection.packs[0]
    assert pack.kind == "manifest" and pack.mode == "comparison" and len(pack.groups) == len(selection["scenes"])
    assert pack.tags == list(w0d.PACK_TAGS)
    manifest = json.loads((pack_dir / "blind_pack.json").read_text(encoding="utf-8"))
    pack_map = done["pack"]["groups"]
    emotions = [pack_map[g["id"]]["emotion"] for g in manifest["groups"]]
    assert all(a != b for a, b in zip(emotions, emotions[1:]))  # consecutive scenes vary
    for raw, group in zip(manifest["groups"], pack.groups):
        info = pack_map[group.id]
        scene = next(s for s in selection["scenes"] if s["id"] == info["scene"])
        assert group.title == f"{'Alpha Show' if scene['show'] == 'alpha' else 'Beta Show'} · " \
                              f"{NAMES[scene['character_id']]} · {scene['emotion_label_ru']}"
        assert group.caption.splitlines() == ["EN: Are you serious right now?", f"RU: {scene['text_ru']}",
                                              "Сцена: у костра"]
        assert raw["sync"] is True and len(group.variants) == len(w0d.arms_for(scene["emotion"]))
        assert [r.label for r in group.references] == ["Оригинал (английский)"]
        lengths = {sf.info(str(item.path)).frames for item in group.variants + group.references}
        window = info["window"][1] - info["window"][0]
        assert len(lengths) == 1 and lengths.pop() == pytest.approx(window * w0d.PACK_RATE, abs=2)
        for item in group.variants + group.references:
            assert sf.info(str(item.path)).samplerate == 44100 and sf.info(str(item.path)).subtype == "PCM_16"
        assert (group.video is not None) == (scene["show"] == "alpha")  # beta's video file is missing
    assert len(video_calls) == sum(s["show"] == "alpha" for s in selection["scenes"])
    assert all(seconds == pytest.approx(12.0) for _, _, seconds in video_calls)
    # no arm or model name anywhere the listener can see
    visible = (pack_dir / "blind_pack.json").read_text(encoding="utf-8") + "\n".join(
        p.relative_to(pack_dir).as_posix() for p in pack_dir.rglob("*") if p.name != "key.json")
    visible += (pack_dir / "README.txt").read_text(encoding="utf-8")
    for word in LEAKS:
        assert word.lower() not in visible.lower(), word
    assert w0d.find_leaks(pack_dir) == []
    key = json.loads((pack_dir / "key.json").read_text(encoding="utf-8"))
    names = {v["name"] for g in key["groups"].values() for v in g["variants"].values()}
    assert names == set(w0d.ARMS)
    some = next(iter(key["groups"].values()))
    assert set(some["facets"]) == {"show", "emotion", "character"}
    assert all("arousal" in v["info"] and "cer" in v["info"] for v in some["variants"].values())
    assert blind_listen.check_duplicates(pack_dir, decode_audio=True)["ok"] is True

    # --- decoding simulated ratings: today's voice always last, S2-Pro direct always first
    rank = {"Fish_direct_RU": 4, "Fish_bypass_ESpeech": 3, "IndexTTS_vec": 2, "M7_calm": 1}
    ratings = blind_listen.empty_ratings(pack)
    for group in pack.groups:
        variants = key["groups"][group.id]["variants"]
        order = sorted(variants, key=lambda letter: rank[variants[letter]["name"]])
        ratings["groups"][group.id] = {"scores": {letter: n + 1 for n, letter in enumerate(order)}}
    results = blind_decode.decode_pack(pack, ratings, tmp_path / "decoded")
    assert results["summary"]["by_variant"][0]["name"] == "Fish_direct_RU"
    assert results["summary"]["by_variant"][-1]["name"] == "M7_calm"
    by_facet = results["summary"]["by_facet"]
    assert set(by_facet["emotion"]) == set(w0d.EMOTIONS) and set(by_facet["show"]) == {"alpha", "beta"}
    assert {s["name"] for s in by_facet["emotion"]["neutral"]} == {"M7_calm", "Fish_direct_RU"}
    assert (tmp_path / "decoded" / "results_decoded.md").is_file()

    # --- the report stays outside the pack
    report = done["report"]
    assert set(report["by_emotion"]) == set(w0d.EMOTIONS) and set(report["by_show"]) == {"alpha", "beta"}
    assert set(report["by_emotion"]["neutral"]) == {"M7_calm", "Fish_direct_RU"}
    angry = report["by_emotion"]["angry"]
    assert angry["M7_calm"]["scenes"] == 2 and angry["Fish_bypass_ESpeech"]["mean_delta_vs_m7"] > 0
    assert report["by_emotion"]["sad"]["IndexTTS_vec"]["mean_delta_vs_m7"] < 0
    text = (out / "report_0d.json").read_text(encoding="utf-8")
    assert "NaN" not in text and "voice_print" not in text
    markdown = (out / "report_0d.md").read_text(encoding="utf-8")
    for heading in ("## All scenes", "## By emotion", "### whisper", "## By show", "## Emotional references",
                    "## Blind pack"):
        assert heading in markdown, heading
    assert not list(pack_dir.rglob("report_0d*"))

    # --- every stage is kept on a second run; the source files were only read
    again = w0d.run(out, selection, scorer=scorer, cfg=cfg, device="cpu", prepare=_no_runner,
                    runners={k: _no_runner for k in ("indextts", "xvoice", "fish", "f5")}, finisher=_finisher,
                    video_cutter=_no_runner)
    assert again["espeech"] == espeech and again["pack"] == done["pack"]
    assert source_before == {p: p.stat().st_mtime_ns for p in source_before}


def test_missing_reference_makes_the_arm_missing_not_calm(tmp_path: Path) -> None:
    path, _ = _selection(tmp_path / "src")
    selection = w0d.load_selection(path)
    characters = {"ann": {"id": "ann", "calm_ref": {"wav": "/calm.ru.wav", "text": "Спокойно."}, "f5": {}},
                  "bob": {"id": "bob", "calm_ref": {"wav": "/bob.ru.wav", "text": "Спокойно."}, "f5": {}}}
    prep = {"scenes": {s["id"]: {"tts_text": "Т+ест", "f5_duration": 2.0, "window_s": 4.0, "listen": []}
                       for s in selection["scenes"]}}
    xvoice = {"ru_refs": {"ann": {"angry": {"wav": "/xv.wav", "text": "x", "take": "t"}, "sad": None}}}
    fish = {"refs": {}}
    jobs, missing = w0d.f5_jobs(selection, prep, characters, xvoice, fish, tmp_path, "cpu")
    items = [i for job in jobs for i in job["items"]]
    arms = {(i["scene"], i["arm"]) for i in items}
    assert ("ann_angry", "IndexTTS_vec") in arms and ("ann_sad", "IndexTTS_vec") not in arms
    assert missing[("ann_sad", "IndexTTS_vec")] == "no reference passed the guards"
    assert ("ann_angry", "Fish_bypass_ESpeech") in missing
    assert all(i["ref_wav"] != "/calm.ru.wav" for i in items if i["arm"] != "M7_calm")
    assert not any("alt_ref_wav" in i for i in items) and all(not j["rescue_alt_ref"] for j in jobs)


def test_find_leaks_catches_arm_names(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    (pack / "g01").mkdir(parents=True)
    (pack / "blind_pack.json").write_text(json.dumps({"groups": [{"title": "Шоу · Анна", "text": "EN: fish"}]}),
                                          encoding="utf-8")
    (pack / "key.json").write_text("{}", encoding="utf-8")
    (pack / "g01" / "A.wav").write_bytes(b"")
    assert w0d.find_leaks(pack, ["EN: fish"]) == []  # the scene's own words are not a leak
    assert w0d.find_leaks(pack) == ["blind_pack.json: fish"]
    (pack / "g01" / "ESpeech.wav").write_bytes(b"")
    assert w0d.find_leaks(pack, ["EN: fish"]) == ["file g01/ESpeech.wav: ESpeech"]


def test_stage_indextts_fails_when_every_take_failed(tmp_path: Path) -> None:
    characters = {"ann": {"calm_en_wav": "/a.en.wav"}}

    def runner(todo: list[dict[str, Any]], work: Path) -> dict[str, Any]:
        return {"items": [{"id": i["id"], "error": "CUDA out of memory"} for i in todo]}

    with pytest.raises(RuntimeError, match="all 3 IndexTTS takes failed"):
        w0d.stage_indextts(tmp_path, [("ann", "angry")], characters, Scorer(), runner=runner)


def test_dry_run_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path, _ = _selection(tmp_path / "src")
    out = tmp_path / "out"
    code = w0d.main(["--dry-run", "--selection", str(path), "--out-dir", str(out)])
    printed = capsys.readouterr().out
    assert code in (0, 1) and not out.exists()
    assert "plan: 4 (character, emotion) pairs; IndexTTS 12 takes" in printed
    assert "S2-Pro 16 reference + 12 direct takes" in printed and "ESpeech 16 lines" in printed
    assert "note: beta video" in printed and "stage file prepare.json: to do" in printed
    assert w0d.main(["--dry-run", "--selection", str(tmp_path / "none.json"), "--out-dir", str(out)]) == 1
    assert "MISSING: selection" in capsys.readouterr().out and not out.exists()
