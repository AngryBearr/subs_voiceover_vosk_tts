"""CPU tests of the production emotion detector: light API, freshness, launcher, worker and the 3-stage pipeline.

The models are fakes (``model_factory``); no GPU, no downloads.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from stt import emotions as api

ROOT = Path(__file__).resolve().parents[1]
RATE = 16_000
OFFSET_S = 5.0  # source.json "start": audio.wav begins 5 s into the media
HEAVY = ("torch", "transformers", "librosa", "scipy", "funasr", "soundfile", "av", "numpy")


# ---------------------------------------------------------------------------------------------------------------
# helpers


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


# (index, speaker, audio start s, audio end s, text)
CUES: list[tuple[int, str, float, float, str]] = [
    (10, "S01", 1.0, 1.8, "Hi."),                       # short -> early skip
    (11, "S02", 2.5, 4.5, "[MUSIC]"),                   # sound description -> non-speech
    (12, "S01", 5.5, 8.0, "You did this to me!"),       # anger, PCLM confirms (fear)
    (13, "S02", 9.0, 11.5, "Get out of my way."),       # anger, PCLM rejects
    (14, "S01", 12.5, 15.0, "I miss her so much."),     # neutral + sad 0.3 -> A/V rescue -> sad
    (15, "S02", 16.0, 18.5, "It is what it is."),       # neutral + sad 0.3, no frames -> av_sad_no_video
    (16, "S01", 19.5, 22.0, "We go left at the tree."),  # neutral, not shortlisted
    (17, "S02", 23.0, 25.5, "We won immunity!"),        # joy
    (18, "S03", 40.0, 42.0, "Outside the audio."),      # no audio window
]


def make_episode(root: Path, *, offset_s: float = OFFSET_S) -> Path:
    episode = root / "ep"
    episode.mkdir()
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 1e-4, 30 * RATE)
    for _, _, start, end, _ in CUES:
        lo, hi = int(start * RATE), min(len(audio), int(end * RATE))
        if lo >= len(audio):
            continue
        t = np.arange(hi - lo) / RATE
        audio[lo:hi] += 0.3 * np.sin(2 * np.pi * 200 * t)
    sf.write(episode / "audio.wav", audio.astype(np.float32), RATE, subtype="PCM_16")
    cues = [{"index": index, "start": int(round((start + offset_s) * 1000)),
             "end": int(round((end + offset_s) * 1000)), "duration": int(round((end - start) * 1000)),
             "speaker": speaker, "text": [text]} for index, speaker, start, end, text in CUES]
    write_json(episode / "subs.en.json", cues)
    write_json(episode / "source.json", {"media": str(root / "video.mkv"), "start": offset_s, "duration": None})
    return episode


def probs_to_logits(probs9: Mapping[str, float], nonspeech: float = -30.0) -> list[float]:
    """Ten digit logits whose 9-class softmax reproduces ``probs9`` (missing cores get ~0)."""
    from stt.emotion_taxonomy import CORE_EMOTIONS

    return [nonspeech, *[float(np.log(max(probs9.get(core, 0.0), 1e-9))) for core in CORE_EMOTIONS]]


class Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []


def cue_of(path: str) -> int:
    return int(Path(path).stem)


class FakeModel:
    def __init__(self, role: str, recorder: Recorder) -> None:
        self.role, self.recorder = role, recorder

    def load(self) -> None:
        self.recorder.events.append(("load", self.role))

    def unload(self) -> None:
        self.recorder.events.append(("unload", self.role))

    def revision(self) -> str:
        return f"rev-{self.role}"


class FakeEmotion2Vec(FakeModel):
    TABLE = {12: ("anger", .8), 13: ("anger", .7), 14: ("neutral", .6), 15: ("neutral", .6), 16: ("neutral", .95),
             17: ("joy", .8)}

    def predict(self, path: str, baseline: Mapping[str, Any] | None = None) -> dict[str, Any]:
        core, conf = self.TABLE[cue_of(path)]
        scores = {core: conf, ("neutral" if core != "neutral" else "sad"): 1 - conf}
        return {"core": core, "intensity": None if core == "neutral" else 2, "delivery": [], "confidence": conf,
                "scores": scores, "parse_failed": False}


class FakeAst(FakeModel):
    def predict(self, path: str) -> dict[str, float]:
        return {"music": 0.0, "speech": 0.9, "laugh": 0.0, "shout": 0.0}


class FakeOmni(FakeModel):
    AUDIO = {12: {"anger": .9, "neutral": .1}, 13: {"anger": .9, "neutral": .1},
             14: {"neutral": .6, "sad": .3, "fear": .1}, 15: {"neutral": .6, "sad": .3, "fear": .1},
             17: {"joy": .9, "neutral": .1}}
    AV = {14: {"sad": .8, "neutral": .2}, 15: {"sad": .8, "neutral": .2}}

    def __init__(self, role: str, recorder: Recorder) -> None:
        super().__init__(role, recorder)
        self.calls: list[tuple[int, str]] = []

    def predict(self, path: str, mode: str, *, frames: Mapping[str, str] | None = None,
                baseline: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], list[float]]:
        from stt.emotion_models import parse_logit_emotion_distribution

        cue = cue_of(path)
        self.calls.append((cue, mode))
        if mode == "av_logit":
            assert frames, "av_logit only with frames"
        logits = probs_to_logits((self.AV if mode == "av_logit" else self.AUDIO)[cue])
        return parse_logit_emotion_distribution(logits, baseline), logits


class FakePclm(FakeModel):
    TABLE = {12: {"fear": .7, "anger": .2, "neutral": .1}, 13: {"neutral": .8, "anger": .2}}

    def __init__(self, role: str, recorder: Recorder) -> None:
        super().__init__(role, recorder)
        self.calls: list[int] = []

    def predict(self, path: str, *, baseline: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], list[float]]:
        from stt.emotion_models import parse_logit_emotion_distribution

        cue = cue_of(path)
        self.calls.append(cue)
        logits = probs_to_logits(self.TABLE[cue])
        return parse_logit_emotion_distribution(logits, baseline), logits


class FakeFactory:
    def __init__(self) -> None:
        self.recorder = Recorder()
        self.models: dict[str, FakeModel] = {}

    def __call__(self, role: str, device: str) -> FakeModel:
        cls = {"emotion2vec": FakeEmotion2Vec, "ast": FakeAst, "qwen_omni": FakeOmni, "pclm": FakePclm}[role]
        model = cls(role, self.recorder)
        self.models[role] = model
        return model


class FakeExtractor:
    """Frames for cue 14 only; cue 15 gets none (video unreadable there)."""

    def __init__(self, media: Any, max_side: int = 336) -> None:
        self.media = media

    def __enter__(self) -> FakeExtractor:
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    available = True

    def extract(self, start_s: float, end_s: float, out_dir: Path, stem: str) -> dict[str, str]:
        if int(stem) != 14:
            return {}
        path = out_dir / f"{stem}_mid.png"
        path.write_bytes(b"png")
        return {"mid": str(path)}


def run_detector(episode: Path, monkeypatch: pytest.MonkeyPatch, *, emotions: Mapping[str, Any] | None = None,
                 debug: bool = False, extractor: Any = FakeExtractor) -> tuple[dict[str, Any], Any, FakeFactory]:
    import stt.emotion_detector as detector

    monkeypatch.setattr(detector, "KeyframeExtractor", extractor)
    factory = FakeFactory()
    config = {"emotions": {"device": "cpu", **(emotions or {})}}
    document, debug_doc = detector.detect_episode_in_process(episode, config, debug=debug, model_factory=factory,
                                                             deterministic=False)
    return document, debug_doc, factory


def by_index(document: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    return {cue["index"]: cue for cue in document["cues"]}


# ---------------------------------------------------------------------------------------------------------------
# import boundaries and frozen prompts


def test_light_api_imports_no_ml(tmp_path: Path) -> None:
    episode = make_episode(tmp_path)
    write_json(episode / "emotions.json", {"schema": api.SCHEMA_VERSION, "cues": []})
    code = (
        "import sys, json\n"
        "from pathlib import Path\n"
        "import stt.emotions as e\n"
        f"p = Path({str(episode)!r})\n"
        "em = e.load_emotions(p)\n"
        "assert em.available\n"
        "e.is_fresh(p, {})\n"
        "e.compute_episode_fingerprint(p, {})\n"
        "em.tts_for_cue({'index': 1})\n"
        f"heavy = [m for m in {HEAVY!r} if m in sys.modules]\n"
        "print(json.dumps(heavy))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(done.stdout.strip().splitlines()[-1]) == []


def test_stt_modules_never_import_research() -> None:
    for name in ("emotion_taxonomy", "emotion_models", "emotion_detector", "emotion_worker", "emotions"):
        tree = ast.parse((ROOT / "stt" / f"{name}.py").read_text(encoding="utf-8"))
        imported = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
        imported += [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        assert not [m for m in imported if m.split(".")[0] == "research"], name


def test_taxonomy_module_level_imports_are_stdlib_only() -> None:
    tree = ast.parse((ROOT / "stt" / "emotion_taxonomy.py").read_text(encoding="utf-8"))
    top = [alias.name.split(".")[0] for node in tree.body if isinstance(node, ast.Import) for alias in node.names]
    top += [(node.module or "").split(".")[0] for node in tree.body if isinstance(node, ast.ImportFrom)]
    assert not set(top) & {"numpy", "soundfile", "parselmouth", "torch"}


def test_research_taxonomy_reexports_production_objects() -> None:
    import research.emotion_taxonomy as old
    import stt.emotion_taxonomy as new

    for name in ("CORE_EMOTIONS", "DELIVERY_TAGS", "GUARD_REASONS", "apply_guards", "map_core_to_tts_mood",
                 "detect_base_guards", "extract_cue_acoustics", "build_phase1_label_config"):
        assert getattr(old, name) is getattr(new, name), name
    assert new.map_core_to_tts_mood("anger", 2, []) == {"tts_mood": "angry", "strength": 2, "whisper": False,
                                                       "shout": False}
    assert [new.map_core_to_tts_mood(core, 1, [])["tts_mood"] for core in ("fear", "joy", "sad")
            ] == ["fearful", "happy", "sad"]
    assert new.map_core_to_tts_mood("neutral", None, [])["tts_mood"] == "neutral"


def test_prompt_hashes_match_frozen_research_arms() -> None:
    import research.emotion_bench_run as bench
    from stt import emotion_models as models

    arms = {"audio_logit_sink": "qwen25_omni_7b_audio_logit_sink", "av_logit": "qwen25_omni_7b_av_logit",
            "vp_sink": "qwen2_audio_dpo_vp_sink"}
    for mode, arm in arms.items():
        assert models.prompt_sha256(mode) == models.FROZEN_PROMPT_SHA256[mode]
        assert models.prompt_sha256(mode) == bench.arm_prompt_sha256(bench.ARM_REGISTRY[arm])
    assert models.VP_SINK_LETTERS == bench.VP_MCQ_LETTERS["vp_sink"]
    assert models.QwenOmniLogitModel.user_prompt("av_logit", True).startswith(models.AV_KEYFRAME_PREAMBLE + "\n\n")
    assert models.QwenOmniLogitModel.user_prompt("audio_logit_sink", False) == models.LOGIT_SINK_AUDIO_TASK_PROMPT
    models.verify_prompts()


def test_parsers_match_research() -> None:
    import research.emotion_bench_run as bench
    from stt import emotion_models as models

    logits = [0.1, 1.0, 2.0, 0.5, -1.0, 0.0, 0.3, -2.0, 0.2, 0.4]
    baseline = {"z_rms": 1.2, "z_f0": None}
    assert models.parse_logit_emotion_distribution(logits, baseline) == bench.parse_logit_emotion_distribution(
        logits, baseline)
    labels = ["生气/angry", "厌恶/disgusted", "恐惧/fearful", "开心/happy", "中立/neutral", "其他/other", "难过/sad",
              "吃惊/surprised", "<unk>"]
    scores = [.3, .05, .05, .1, .2, .1, .1, .05, .05]
    assert models.map_emotion2vec_scores(labels, scores) == bench.map_emotion2vec_scores(labels, scores)
    out = {"core": "anger", "confidence": .7, "scores": {"anger": .7, "neutral": .3}, "intensity": 2}
    clip = {"cue": 3, "base_guards": ["noise"]}
    assert models.finalize_prediction(clip, out, min_confidence=.5) == bench.finalize_prediction(
        clip, out, min_confidence=.5)


def test_pclm_settings_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import emotion_models as models

    monkeypatch.delenv("PCLM_REPO", raising=False)
    monkeypatch.delenv("PCLM_MODEL_CLASS", raising=False)
    repo, module, cls = models.pclm_settings()
    assert repo == ROOT / "models" / "voxparadox"
    assert (module, cls) == ("qwen2audio.modeling_qwen2audio", "Qwen2AudioForConditionalGeneration")
    monkeypatch.setenv("PCLM_MODEL_CLASS", "pkg.mod:Klass")
    monkeypatch.setenv("PCLM_REPO", "/elsewhere")
    assert models.pclm_settings() == (Path("/elsewhere"), "pkg.mod", "Klass")
    monkeypatch.setenv("PCLM_REPO", "/definitely/not/here")
    with pytest.raises(RuntimeError, match="not a folder"):
        models.load_pclm_class()


def test_pclm_compat_shims() -> None:
    from stt import emotion_models as models

    class Upstream:
        def __init__(self, config: Any) -> None:
            self.pad = config.pad_token_id

            class LM:
                def tie_weights(self, *a: Any, **kw: Any) -> tuple[Any, Any]:
                    return a, kw

            self.language_model = LM()

        def tie_weights(self) -> None:  # the upstream override takes no arguments
            raise AssertionError

    compat = models.pclm_compat_class(Upstream)
    model = compat(type("Cfg", (), {})())
    assert model.pad is None
    assert model.tie_weights(missing_keys=[], recompute_mapping=False) == ((), {"missing_keys": [],
                                                                                 "recompute_mapping": False})

    class Param:
        def __init__(self, kind: str) -> None:
            self.device = type("D", (), {"type": kind})()

    class Model:
        def __init__(self, names: Sequence[tuple[str, str]]) -> None:
            self._names = names

        def named_parameters(self) -> list[tuple[str, Param]]:
            return [(name, Param(kind)) for name, kind in self._names]

    good = Model([("pclm.gate.weight", "cuda"), ("lm.weight", "cuda")])
    models.check_pclm_loading(good, {"missing_keys": ["pclm.text_encoder.embeddings.position_ids"]})
    with pytest.raises(RuntimeError, match="no PCLM modules"):
        models.check_pclm_loading(Model([("lm.weight", "cuda")]), None)
    with pytest.raises(RuntimeError, match="did not load"):
        models.check_pclm_loading(good, {"missing_keys": ["pclm.gate.weight"]})
    with pytest.raises(RuntimeError, match="meta"):
        models.check_pclm_loading(Model([("sound_mid_mm_projectors.0.weight", "meta")]), {})
    with pytest.raises(RuntimeError, match="no loading info"):  # fail closed: unverified weights are refused
        models.check_pclm_loading(good, None)


def test_unload_model_calls_unload() -> None:
    from stt import emotion_models as models

    recorder = Recorder()
    models.unload_model(FakeModel("x", recorder))
    models.unload_model(None)
    assert recorder.events == [("unload", "x")]


# ---------------------------------------------------------------------------------------------------------------
# the 3-stage pipeline (fake models)


def test_pipeline_routes_every_cue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    episode = make_episode(tmp_path)
    document, debug_doc, factory = run_detector(episode, monkeypatch)
    assert debug_doc is None
    assert document["schema"] == "stt-emotions-v1"
    assert [c["index"] for c in document["cues"]] == [c[0] for c in CUES]
    cues = by_index(document)

    # original subtitle coordinates, never shifted by source.start
    subs = {c["index"]: c for c in json.loads((episode / "subs.en.json").read_text(encoding="utf-8"))}
    for index, cue in cues.items():
        assert (cue["start_ms"], cue["end_ms"]) == (subs[index]["start"], subs[index]["end"])

    assert cues[10]["evidence"]["decision"] == "short_cue" and "too_short" in cues[10]["guard"]
    assert cues[11]["evidence"]["decision"] == "non_speech_subtitle" and "music" in cues[11]["guard"]
    assert cues[12]["core"] == "anger" and cues[12]["final"]["tts_mood"] == "angry"
    assert cues[12]["evidence"].items() >= {"decision": "pclm_confirmed", "audio_core": "anger",
                                            "pclm_core": "fear"}.items()
    assert cues[13]["core"] == "neutral" and cues[13]["intensity"] is None
    assert cues[13]["final"] == {"tts_mood": "neutral", "strength": 0, "whisper": False, "shout": False}
    assert cues[13]["evidence"].items() >= {"decision": "pclm_rejected", "audio_core": "anger",
                                            "pclm_core": "neutral"}.items()
    assert cues[14]["core"] == "sad" and cues[14]["evidence"]["decision"] == "av_sad_rescued"
    assert cues[14]["final"]["tts_mood"] == "sad" and cues[14]["final"]["strength"] >= 1
    assert cues[15]["core"] == "neutral" and cues[15]["evidence"]["decision"] == "av_sad_no_video"
    assert cues[16]["evidence"] == {"shortlisted": False, "decision": "not_shortlisted", "audio_core": "neutral",
                                    "audio_confidence": 0.95}
    assert cues[17]["core"] == "joy" and cues[17]["final"]["tts_mood"] == "happy"
    assert cues[18]["evidence"]["decision"] == "no_audio" and cues[18]["final"]["tts_mood"] == "neutral"
    assert cues[18]["acoustics"]["f0_median_hz"] is None and cues[18]["acoustics"]["pool_size"] is None

    for cue in cues.values():
        if cue["guard"] or cue["core"] == "neutral":
            assert cue["intensity"] is None and cue["final"]["strength"] == 0
        assert set(cue["acoustics"]) == {"f0_median_hz", "rms_db", "z_f0", "z_rms", "speech_s",
                                         "second_speaker_s", "pitch_reliable", "pool_size"}
    assert cues[12]["acoustics"]["f0_median_hz"] == pytest.approx(200, rel=0.05)
    assert cues[12]["acoustics"]["second_speaker_s"] is None  # no diarization file

    # stage order: stage-1 models unloaded, Omni unloaded before PCLM, PCLM only on the two anger claims
    events = factory.recorder.events
    assert events == [("load", "emotion2vec"), ("load", "ast"), ("unload", "emotion2vec"), ("unload", "ast"),
                      ("load", "qwen_omni"), ("unload", "qwen_omni"), ("load", "pclm"), ("unload", "pclm")]
    omni = factory.models["qwen_omni"]
    assert sorted(c for c, mode in omni.calls if mode == "audio_logit_sink") == [12, 13, 14, 15, 17]
    assert [c for c, mode in omni.calls if mode == "av_logit"] == [14]  # cue 15 had no frames
    assert factory.models["pclm"].calls == [12, 13]

    assert document["summary"] == {"total": 9, "shortlisted": 5, "emotional": 3, "guarded": 2,
                                   "counts": {"anger": 1, "joy": 1, "sad": 1}}
    assert document["speakers"]["S01"]["counts"] == {"anger": 1, "sad": 1}
    assert document["speakers"]["S03"] == {"total": 1, "emotional": 0, "counts": {}, "guarded": 0}
    detector = document["detector"]
    assert detector["version"] == detector["profile"] == "wave10-v1"
    assert detector["pclm_anger_verifier"] is True and detector["sad_rescue"] is True
    assert detector["min_duration_s"] == 1.5 and detector["min_confidence"] == 0.5
    assert detector["sad_rescue_min"] == 0.2 and detector["seed"] == 0
    assert detector["model_revisions"]["IHP-Lab/Qwen2-Audio_PCLM_DPO"] == "rev-pclm"
    source = document["source"]
    assert source["audio_offset_s"] == OFFSET_S and source["audio_stream"] == 0
    assert source["video_available"] is False
    assert source["fingerprint"] == api.compute_episode_fingerprint(
        episode, {"emotions": {"device": "cpu"}})["fingerprint"]


def test_audio_window_uses_source_offset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    episode = make_episode(tmp_path)
    _, debug_doc, _ = run_detector(episode, monkeypatch, debug=True)
    windows = {c["cue"]: c["window"] for c in debug_doc["cues"]}
    for index, _, start, end, _ in CUES[:-1]:
        assert windows[index] == pytest.approx([start, end])
    assert windows[18] is None
    assert debug_doc["schema"] == "stt-emotions-debug-v1"
    pclm_row = next(c for c in debug_doc["cues"] if c["cue"] == 12)
    assert len(pclm_row["pclm_logits"]) == 10 and pclm_row["pclm_action"] == "pclm_confirmed"


def test_pclm_disabled_keeps_anger_and_never_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    episode = make_episode(tmp_path)
    document, _, factory = run_detector(episode, monkeypatch, emotions={"pclm_anger_verifier": False})
    cues = by_index(document)
    assert cues[13]["core"] == "anger" and cues[13]["evidence"]["decision"] == "stage2"
    assert "pclm" not in factory.models


def test_no_anger_claim_never_loads_pclm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    episode = make_episode(tmp_path)
    monkeypatch.setattr(FakeOmni, "AUDIO", {**FakeOmni.AUDIO, 12: {"neutral": .9, "anger": .1},
                                            13: {"neutral": .9, "anger": .1}})
    document, _, factory = run_detector(episode, monkeypatch)
    assert "pclm" not in factory.models
    assert by_index(document)[12]["core"] == "neutral"


def test_sad_rescue_off_and_missing_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import stt.emotion_detector as detector

    episode = make_episode(tmp_path)
    real_extractor = detector.KeyframeExtractor
    document, _, factory = run_detector(episode, monkeypatch, emotions={"sad_rescue": False})
    assert by_index(document)[14]["core"] == "neutral"
    assert not [c for c, mode in factory.models["qwen_omni"].calls if mode == "av_logit"]
    # the real extractor with a video path that does not exist: audio only, no crash
    document, _, factory = run_detector(episode, monkeypatch, extractor=real_extractor)
    assert by_index(document)[14]["evidence"]["decision"] == "av_sad_no_video"
    assert by_index(document)[14]["core"] == "neutral"


def test_diarization_second_speaker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    episode = make_episode(tmp_path)
    write_json(episode / "diarization.json", {"turns": [
        {"start": 5.5, "end": 8.0, "speaker": "A"}, {"start": 6.0, "end": 6.75, "speaker": "B"}]})
    document, _, _ = run_detector(episode, monkeypatch)
    cues = by_index(document)
    assert cues[12]["acoustics"]["second_speaker_s"] == pytest.approx(0.75)
    assert cues[14]["acoustics"]["second_speaker_s"] == 0.0


# ---------------------------------------------------------------------------------------------------------------
# fingerprint and freshness


def test_fingerprint_inputs(tmp_path: Path) -> None:
    episode = make_episode(tmp_path)
    base = api.compute_episode_fingerprint(episode, {})["fingerprint"]
    for name in ("subs.ru.json", "corrections.json", "dub.ru.f5.json"):
        write_json(episode / name, [{"index": 12, "text": ["Привет"]}])
    assert api.compute_episode_fingerprint(episode, {})["fingerprint"] == base

    assert api.compute_episode_fingerprint(episode, {"emotions": {"min_confidence": .6}})["fingerprint"] != base
    assert api.compute_episode_fingerprint(episode, {"emotions": {"debug": True}})["fingerprint"] == base

    # the video counts only while the sad rescue uses it
    (tmp_path / "video.mkv").write_bytes(b"x" * 10)
    with_video = api.compute_episode_fingerprint(episode, {})
    assert with_video["video_available"] and with_video["fingerprint"] != base
    no_rescue = {"emotions": {"sad_rescue": False}}
    first = api.compute_episode_fingerprint(episode, no_rescue)["fingerprint"]
    (tmp_path / "video.mkv").unlink()
    assert api.compute_episode_fingerprint(episode, no_rescue)["fingerprint"] == first

    subs = json.loads((episode / "subs.en.json").read_text(encoding="utf-8"))
    subs[2]["text"] = ["Changed."]
    write_json(episode / "subs.en.json", subs)
    assert api.compute_episode_fingerprint(episode, {})["fingerprint"] != base


def test_is_fresh_and_cli_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                capsys: pytest.CaptureFixture[str]) -> None:
    episode = make_episode(tmp_path)
    config = {"emotions": {"device": "cpu"}}
    assert not api.is_fresh(episode, config)
    document, _, _ = run_detector(episode, monkeypatch)
    write_json(episode / "emotions.json", document)
    assert api.is_fresh(episode, config)
    assert not api.is_fresh(episode, {"emotions": {"device": "cpu", "sad_rescue_min": .3}})
    config_path = tmp_path / "config.json"
    write_json(config_path, config)
    assert api.main([str(episode), "--check", "--config", str(config_path)]) == 0
    assert api.main([str(episode), "--check", "--config", str(config_path), "--no-pclm"]) == 1
    assert api.main([str(episode)]) == 0
    assert "S01" in capsys.readouterr().out
    assert api.main([str(episode), "--cue", "12", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["evidence"]["decision"] == "pclm_confirmed"
    assert api.main([str(episode), "--speaker", "S01", "--at", str(OFFSET_S + 6.0)]) == 0
    assert "#12" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------------------------
# the read API


def make_document() -> dict[str, Any]:
    def cue(index: int, speaker: str | None, start: int, end: int, core: str, mood: str, strength: int,
            guard: Sequence[str] = ()) -> dict[str, Any]:
        return {"index": index, "speaker": speaker, "start_ms": start, "end_ms": end, "core": core,
                "intensity": strength or None, "confidence": .8, "delivery": [], "guard": list(guard),
                "final": {"tts_mood": mood, "strength": strength, "whisper": False, "shout": False},
                "acoustics": {}, "evidence": {"shortlisted": bool(strength), "decision": "stage2"}}

    cues = [cue(1, "S01", 1000, 3000, "anger", "angry", 2), cue(2, "S02", 3500, 5000, "neutral", "neutral", 0),
            cue(3, "S01", 6000, 8000, "neutral", "neutral", 0), cue(4, "S01", 9000, 11000, "sad", "sad", 1),
            cue(5, "S01", 12000, 14000, "joy", "happy", 2, guard=["noise"]), cue(6, None, 15000, 16000, "neutral",
                                                                                "neutral", 0)]
    summary, speakers = api.summarize(cues)
    return {"schema": api.SCHEMA_VERSION, "detector": {"version": api.DETECTOR_VERSION}, "source": {},
            "summary": summary, "speakers": speakers, "cues": cues}


def test_read_api(tmp_path: Path) -> None:
    write_json(tmp_path / "emotions.json", make_document())
    emotions = api.load_emotions(tmp_path)
    assert emotions.available and len(emotions) == 6
    assert emotions.get(1).mood == "angry" and emotions.get(1, speaker="S02") is None

    angry = {"index": 1, "speaker": "S01", "start": 1000, "end": 3000, "text": ["Сменили русский текст"]}
    assert emotions.for_cue(angry).index == 1
    assert emotions.for_cue({**angry, "index": 99, "source_index": 1}).index == 1
    assert emotions.for_cue({**angry, "speaker": "S02"}) is None  # speaker reassigned by hand
    assert emotions.for_cue({**angry, "start": 2900, "end": 6000}) is None  # moved far
    assert emotions.for_cue({**angry, "start": 1500, "end": 3400}).index == 1  # small shift
    assert emotions.for_cue({"index": 1, "start_ms": 1100, "end_ms": 2900}).index == 1
    assert emotions.for_cue({"index": 1, "start": 1.05, "end": 2.95}).index == 1  # float seconds
    assert emotions.for_cue({"index": 1, "start_s": 20.0, "end_s": 22.0}) is None
    assert emotions.for_cue({"index": None}) is None

    mood = emotions.tts_for_cue(angry)
    assert mood == {"tts_mood": "angry", "strength": 2, "whisper": False, "shout": False}
    neutral = emotions.tts_for_cue({"index": 404})
    neutral["tts_mood"] = "mutated"
    assert emotions.tts_for_cue({"index": 404})["tts_mood"] == "neutral"
    assert api.NEUTRAL_TTS_MOOD["tts_mood"] == "neutral"
    assert emotions.tts_for_cue({"index": 5, "speaker": "S01", "start": 12000, "end": 14000}) \
        == api.NEUTRAL_TTS_MOOD  # guarded

    assert [c.index for c in emotions.for_speaker("S01")] == [1, 3, 4, 5]
    assert [c.index for c in emotions.for_speaker("S01", emotional_only=True)] == [1, 4, 5]
    assert set(emotions.by_speaker()) == {"S01", "S02", "?"}
    assert set(emotions.by_speaker(emotional_only=True)) == {"S01"}
    assert emotions.at("S01", 9000).index == 4 and emotions.at("S01", 8500) is None
    assert [c.index for c in emotions.neighbors(4, radius=1)] == [3, 4, 5]
    assert [c.index for c in emotions.neighbors(4, radius=1, include_self=False)] == [3, 5]
    assert [c.index for c in emotions.neighbors(1, radius=2)] == [1, 3, 4]
    assert emotions.neighbors(404) == ()
    assert emotions.summary["counts"] == {"anger": 1, "joy": 1, "sad": 1}


def test_load_missing_stale_and_required(tmp_path: Path) -> None:
    missing = api.load_emotions(tmp_path)
    assert not missing.available and missing.tts_for_cue({"index": 1}) == api.NEUTRAL_TTS_MOOD
    with pytest.raises(FileNotFoundError):
        api.load_emotions(tmp_path, required=True)
    write_json(tmp_path / "emotions.json", {"schema": "other"})
    assert not api.load_emotions(tmp_path).available
    episode = make_episode(tmp_path)
    write_json(episode / "emotions.json", make_document())
    assert api.load_emotions(episode).available
    assert not api.load_emotions(episode, check_fresh=True, config={}).available
    with pytest.raises(RuntimeError, match="stale"):
        api.load_emotions(episode, check_fresh=True, config={}, required=True)


# ---------------------------------------------------------------------------------------------------------------
# launcher and worker


def test_detect_episode_launches_worker_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import stt.runner as runner

    episode = make_episode(tmp_path)
    config = {"emotions": {"device": "cpu"}}
    calls: list[tuple[Any, list[str]]] = []

    def fake_run_worker(spec: Any, args: list[str], log_path: Path | None = None, **kwargs: Any) -> None:
        calls.append((spec, args))
        job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        assert job["episode_dir"] == str(episode.resolve()) and job["debug"] is (len(calls) == 1)
        assert job["config"]["emotions"]["device"] == "cpu"
        fingerprint = api.compute_episode_fingerprint(Path(job["episode_dir"]), job["config"])
        write_json(Path(job["output"]), {"schema": api.SCHEMA_VERSION, "detector": {"version": api.DETECTOR_VERSION},
                                         "source": {"fingerprint": fingerprint["fingerprint"]}, "cues": []})

    monkeypatch.setattr(runner, "run_worker", fake_run_worker)
    path = api.detect_episode(episode, config, debug=True)
    assert path == episode.resolve() / "emotions.json" and path.is_file()
    assert calls[0][0].env == "emo_det_env" and calls[0][0].module == "stt.emotion_worker"
    assert not list(episode.glob(api.JOB_PREFIX + "*"))
    assert api.detect_episode(episode, config) == path and len(calls) == 1  # fresh: no second run
    api.detect_episode(episode, config, force=True)
    assert len(calls) == 2


def test_detect_episode_fails_without_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import stt.runner as runner

    episode = make_episode(tmp_path)
    monkeypatch.setattr(runner, "run_worker", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="without writing"):
        api.detect_episode(episode, {})
    assert not list(episode.glob(api.JOB_PREFIX + "*"))


def test_worker_run_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import stt.emotion_detector as detector
    from stt import emotion_worker

    episode = make_episode(tmp_path)
    for name in ("STT_PROGRESS", "HF_HUB_OFFLINE", "PCLM_REPO", "PCLM_MODEL_CLASS", "PYTHONHASHSEED",
                 "CUBLAS_WORKSPACE_CONFIG"):
        monkeypatch.setenv(name, "x")  # recorded, so the worker's process-wide settings are undone afterwards
        monkeypatch.delenv(name)
    real = detector.detect_episode_in_process
    seen: dict[str, Any] = {}

    def fake(episode_dir: Path, config: Mapping[str, Any], **kwargs: Any) -> Any:
        seen.update(kwargs)
        monkeypatch.setattr(detector, "KeyframeExtractor", FakeExtractor)
        return real(episode_dir, config, media=kwargs.get("media"), debug=kwargs.get("debug", False),
                    model_factory=FakeFactory(), deterministic=False, progress=kwargs.get("progress"))

    monkeypatch.setattr(detector, "detect_episode_in_process", fake)
    result = tmp_path / "result.json"
    job = {"episode_dir": str(episode), "config": {"emotions": {"device": "cpu"}}, "debug": True,
           "result_path": str(result)}
    job_path = tmp_path / "job.json"
    write_json(job_path, job)
    assert emotion_worker.main(["--job", str(job_path)]) == 0
    import os

    assert "HF_HUB_OFFLINE" not in os.environ  # cold cache: Hugging Face may download on a fresh machine
    assert os.environ["PCLM_REPO"] == str(ROOT / "models" / "voxparadox")
    document = json.loads((episode / "emotions.json").read_text(encoding="utf-8"))
    assert document["schema"] == api.SCHEMA_VERSION and len(document["cues"]) == len(CUES)
    assert (episode / "emotions.debug.json").is_file()
    summary = json.loads(result.read_text(encoding="utf-8"))
    assert summary["total"] == len(CUES) and summary["fingerprint"] == document["source"]["fingerprint"]
    progress = json.loads((episode / ".progress" / "emotions.json").read_text(encoding="utf-8"))
    assert progress["state"] == "done" and progress["unit"] == "clips"
    assert progress["done"] == progress["total"] >= len(CUES)  # stage 1 over every cue, then the later steps
    # a later run without debug drops the stale debug file
    write_json(job_path, {**job, "debug": False})
    assert emotion_worker.main([str(job_path)]) == 0
    assert not (episode / "emotions.debug.json").exists()
    assert api.is_fresh(episode, {"emotions": {"device": "cpu"}})


# ---------------------------------------------------------------------------------------------------------------
# review fixes (Wave 11)


def test_cue_interval_units_per_pair() -> None:
    interval = api.cue_times_ms
    assert interval({"start": 10.1, "end": 12.0}) == (10100, 12000)  # a float on either side: both seconds
    assert interval({"start": 10, "end": 12.5}) == (10000, 12500)
    assert interval({"start": 1000, "end": 3000}) == (1000, 3000)  # two ints: milliseconds
    assert interval({"start_ms": 1100, "end_ms": 2900.0}) == (1100, 2900)
    assert interval({"start_s": 1, "end_s": 2.5}) == (1000, 2500)
    assert interval({"start_ms": 5, "end_ms": 9, "start": 1.0, "end": 2.0}) == (5, 9)  # explicit ms first
    assert interval({"start": True, "end": 3000}) is None
    assert interval({"start": "1000", "end": "3000"}) is None
    assert interval({"start": 1000}) is None and interval({"end_ms": 10}) is None
    assert interval({"start": 3000, "end": 1000}) is None
    assert interval({"start": float("nan"), "end": 1.0}) is None
    assert interval({"index": 1}) is None


def test_for_cue_requires_speaker_and_valid_timing(tmp_path: Path) -> None:
    write_json(tmp_path / "emotions.json", make_document())
    emotions = api.load_emotions(tmp_path)
    angry = {"index": 1, "speaker": "S01", "start": 1000, "end": 3000}
    assert emotions.for_cue({**angry, "speaker": " S01 "}).index == 1
    assert emotions.for_cue({**angry, "speaker": ""}) is None  # speaker cleared by hand
    assert emotions.for_cue({**angry, "speaker": None}) is None
    assert emotions.for_cue({"index": 1, "start": 1000, "end": 3000}).index == 1  # no speaker key: not checked
    assert emotions.for_cue({"index": 1, "speaker": "S01"}) is None  # no timing: never an index-only match
    assert emotions.for_cue({**angry, "start": "x"}) is None
    assert emotions.for_cue({"index": 1, "speaker": "S01", "start": 1000}) is None
    assert emotions.for_cue({**angry, "start": 3000, "end": 1000}) is None
    assert emotions.for_cue({"index": 1, "start": 1.0, "end": 3.0}).index == 1
    assert emotions.for_cue({"index": 6, "speaker": "", "start": 15000, "end": 16000}).index == 6
    assert emotions.tts_for_cue({"index": 1, "speaker": "S01"}) == api.NEUTRAL_TTS_MOOD
    assert emotions.tts_for_cue(angry)["tts_mood"] == "angry"
    assert emotions.get(1, speaker="S01").index == 1  # index-only lookup


def test_cue_emotion_is_read_only(tmp_path: Path) -> None:
    write_json(tmp_path / "emotions.json", make_document())
    emotions = api.load_emotions(tmp_path)
    entry = emotions.get(1)
    for name in ("final", "acoustics", "evidence"):
        with pytest.raises(TypeError):
            getattr(entry, name)["x"] = 1  # type: ignore[index]
    mood = entry.tts()
    mood["tts_mood"] = "mutated"
    assert emotions.get(1).mood == "angry" and emotions.get(1).final["tts_mood"] == "angry"
    record = entry.to_dict()
    record["final"]["tts_mood"] = "mutated"
    record["evidence"]["decision"] = "mutated"
    assert emotions.get(1).final["tts_mood"] == "angry" and emotions.get(1).evidence["decision"] == "stage2"
    assert json.loads(json.dumps(entry.to_dict()))["final"] == {"tts_mood": "angry", "strength": 2,
                                                                 "whisper": False, "shout": False}


def test_fingerprint_engines_video_mtime_and_cue_times(tmp_path: Path) -> None:
    import os

    episode = make_episode(tmp_path)
    base = api.compute_episode_fingerprint(episode, {})["fingerprint"]
    assert api.compute_episode_fingerprint(episode, {"emotions": {"engines": ["f5", "vosk"]}})["fingerprint"] == base
    video = tmp_path / "video.mkv"
    video.write_bytes(b"a" * 10)
    os.utime(video, ns=(1_000_000_000, 1_000_000_000))
    first = api.compute_episode_fingerprint(episode, {})["fingerprint"]
    video.write_bytes(b"b" * 10)  # same size, same path, replaced
    os.utime(video, ns=(2_000_000_000, 2_000_000_000))
    assert api.compute_episode_fingerprint(episode, {})["fingerprint"] != first
    no_rescue = {"emotions": {"sad_rescue": False}}
    before = api.compute_episode_fingerprint(episode, no_rescue)["fingerprint"]
    os.utime(video, ns=(3_000_000_000, 3_000_000_000))
    assert api.compute_episode_fingerprint(episode, no_rescue)["fingerprint"] == before
    subs = json.loads((episode / "subs.en.json").read_text(encoding="utf-8"))
    for key, value in (("duration", 1), ("start_s", 1.5), ("end_s", 2.5)):
        changed = [dict(cue) for cue in subs]
        changed[0][key] = value
        write_json(episode / "subs.en.json", changed)
        assert api.compute_episode_fingerprint(episode, no_rescue)["fingerprint"] != before, key
    write_json(episode / "subs.en.json", subs)
    assert api.compute_episode_fingerprint(episode, no_rescue)["fingerprint"] == before


def test_detect_episode_unique_job_env_and_fingerprint_check(tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    import stt.runner as runner

    episode = make_episode(tmp_path)
    config = {"emotions": {"device": "cpu", "seed": 7}}
    monkeypatch.setenv("STT_PROGRESS", '{"folder": "x", "stage": "emotions"}')
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    seen: list[dict[str, Any]] = []
    fingerprint = {"value": api.compute_episode_fingerprint(episode, config)["fingerprint"]}

    def fake_run_worker(spec: Any, args: list[str], log_path: Path | None = None, **kwargs: Any) -> None:
        job_path = Path(args[0])
        env = kwargs["env"]
        seen.append({"job": job_path, "env": env})
        assert job_path.parent == episode.resolve() and job_path.is_file()
        assert job_path.name.startswith(api.JOB_PREFIX) and job_path.suffix == ".json"
        assert env["PYTHONHASHSEED"] == "7" and env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        assert env["STT_PROGRESS"] == '{"folder": "x", "stage": "emotions"}' and "HF_HUB_OFFLINE" not in env
        job = json.loads(job_path.read_text(encoding="utf-8"))
        write_json(Path(job["output"]), {"schema": api.SCHEMA_VERSION, "detector": {"version": api.DETECTOR_VERSION},
                                         "source": {"fingerprint": fingerprint["value"]}, "cues": []})

    monkeypatch.setattr(runner, "run_worker", fake_run_worker)
    api.detect_episode(episode, config, force=True)
    api.detect_episode(episode, config, force=True)
    assert seen[0]["job"] != seen[1]["job"] and not list(episode.glob(api.JOB_PREFIX + "*"))
    fingerprint["value"] = "other"
    with pytest.raises(RuntimeError, match="other inputs"):
        api.detect_episode(episode, config, force=True)
    fingerprint["value"] = None
    with pytest.raises(RuntimeError, match="other inputs"):
        api.detect_episode(episode, config, force=True)
    assert not list(episode.glob(api.JOB_PREFIX + "*"))


def test_worker_progress_with_parent_tracker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import emotion_worker, progress

    tracker = progress.Tracker(tmp_path, "emotions", None, started=123.0, owner_pid=4242)
    tracker.write()
    monkeypatch.setenv("STT_PROGRESS", tracker.environ()["STT_PROGRESS"])
    writer = emotion_worker.ProgressWriter(tmp_path)
    assert writer.owned_by_parent
    writer.write("running", force=True)
    writer("stage1", 5, 10)
    writer("stage1", 10, 10)
    writer("stage2a", 1, 3)
    writer("stage2a", 3, 3)
    writer("stage2b", 1, 1)
    record = json.loads(tracker.path.read_text(encoding="utf-8"))
    assert (record["done"], record["total"], record["unit"]) == (14, 14, "clips")
    writer.finish(10)
    writer.write("failed", force=True)
    record = json.loads(tracker.path.read_text(encoding="utf-8"))
    assert record["state"] == "running" and record["pid"] == 4242 and record["started"] == 123.0
    assert record["finished"] is None  # the parent's progress.track writes the final state


def test_worker_progress_standalone_is_monotonic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from stt import emotion_worker

    monkeypatch.delenv("STT_PROGRESS", raising=False)
    monkeypatch.setattr(emotion_worker, "MIN_INTERVAL_S", 0.0)
    writer = emotion_worker.ProgressWriter(tmp_path)
    path = tmp_path / ".progress" / "emotions.json"
    done: list[int] = []
    for stage, step, total in (("stage1", 9, 9), ("stage2a", 1, 4), ("stage2a", 4, 4), ("stage2b", 2, 2)):
        writer(stage, step, total)
        done.append(json.loads(path.read_text(encoding="utf-8"))["done"])
    assert done == sorted(done) == [9, 10, 13, 15]
    writer.finish(9)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["state"] == "done" and record["done"] == record["total"] == 15 and record["finished"]


def test_anger_without_target_audio_is_neutral(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import stt.emotion_detector as detector

    class NoTarget(dict):  # type: ignore[type-arg]
        def get(self, key: Any, default: Any = None) -> Any:
            return None if key == "target" else super().get(key, default)

    real = detector.load_rows

    def load_rows(*args: Any, **kwargs: Any) -> Any:
        rows, rest = real(*args, **kwargs)
        return [NoTarget(row) if row["cue"] == 13 else row for row in rows], rest

    monkeypatch.setattr(detector, "load_rows", load_rows)
    episode = make_episode(tmp_path)
    document, _, factory = run_detector(episode, monkeypatch)
    cue = by_index(document)[13]
    assert cue["core"] == "neutral" and cue["intensity"] is None and cue["final"] == api.NEUTRAL_TTS_MOOD
    assert cue["evidence"]["decision"] == "pclm_no_audio"
    assert factory.models["pclm"].calls == [12]
    assert by_index(document)[12]["evidence"]["decision"] == "pclm_confirmed"


def test_max_image_side_reaches_qwen_omni(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import stt.emotion_detector as detector
    from stt import emotion_models as models

    assert models.default_model_factory("qwen_omni", "cpu", max_image_side=448).max_image_side == 448
    assert models.default_model_factory("qwen_omni", "cpu").max_image_side == 336
    fakes = FakeFactory()
    sides: list[int] = []

    def factory(role: str, device: str, *, max_image_side: int = 336) -> FakeModel:
        sides.append(max_image_side)
        return fakes(role, device)

    monkeypatch.setattr(detector, "default_model_factory", factory)
    monkeypatch.setattr(detector, "KeyframeExtractor", FakeExtractor)
    episode = make_episode(tmp_path)
    detector.detect_episode_in_process(episode, {"emotions": {"device": "cpu", "max_image_side": 224}},
                                       deterministic=False)
    assert sides and set(sides) == {224}


def test_keyframes_follow_a_non_zero_stream_start(monkeypatch: pytest.MonkeyPatch) -> None:
    from fractions import Fraction

    import stt.emotion_detector as detector

    class Frame:
        def __init__(self, pts: int) -> None:
            self.pts, self.dts = pts, pts

    class Container:
        def __init__(self, first_pts: int) -> None:
            self.first_pts, self.seeks = first_pts, []

        def seek(self, offset: int, backward: bool = True) -> None:
            self.seeks.append(offset)

        def decode(self, stream: Any) -> Any:
            return (Frame(self.first_pts + i * 9000) for i in range(100))  # 10 fps on a 90 kHz clock

    for start_time, base_s in ((None, 0.0), (0, 0.0), (90000 * 600, 600.0)):
        extractor = detector.KeyframeExtractor(None)
        extractor._stream = type("Stream", (), {"start_time": start_time, "time_base": Fraction(1, 90000)})()
        extractor._container = Container(start_time or 0)
        assert extractor.stream_start_s() == base_s
        found: dict[str, Any] = {}
        extractor._decode({"mid": 2.0}, 1.0, found)
        assert extractor._container.seeks == [int((1.0 + base_s) * 1_000_000)]
        assert found["mid"].pts - (start_time or 0) == 180000  # 2.0 s after the stream start


def test_pclm_loader_never_retries_without_loading_info(monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib
    import types as pytypes

    from stt import emotion_models as models

    calls: list[dict[str, Any]] = []
    answer: dict[str, Any] = {}

    class Compat:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> Any:
            calls.append(kwargs)
            if "error" in answer:
                raise answer["error"]
            return answer["value"]

    monkeypatch.setitem(sys.modules, "torch", pytypes.SimpleNamespace(bfloat16="bf16"))
    monkeypatch.setitem(sys.modules, "transformers", pytypes.SimpleNamespace(
        AutoProcessor=pytypes.SimpleNamespace(from_pretrained=lambda *a, **k: object())))
    monkeypatch.setattr(models, "load_pclm_class", lambda: object)
    monkeypatch.setattr(models, "verify_prompts", lambda: None)
    monkeypatch.setattr(models, "pclm_compat_class", lambda cls: Compat)
    monkeypatch.setattr(models, "pclm_bert_loader_patch", lambda cls: contextlib.nullcontext())
    model = models.PclmVpSinkModel("cpu")
    answer["error"] = TypeError("unexpected keyword output_loading_info")
    with pytest.raises(TypeError):
        model.load()
    assert len(calls) == 1 and calls[0]["output_loading_info"] is True
    answer.clear()

    class Loaded:
        def named_parameters(self) -> list[tuple[str, Any]]:
            return [("pclm.gate.weight", pytypes.SimpleNamespace(device=pytypes.SimpleNamespace(type="cpu")))]

    answer["value"] = Loaded()  # a model without loading info cannot be verified
    with pytest.raises(RuntimeError, match="no loading info"):
        model.load()


def test_emotion_env_install_lists_parselmouth() -> None:
    requirements = (ROOT / "requirements-emo-det.txt").read_text(encoding="utf-8").splitlines()
    assert "praat-parselmouth==0.4.7" in requirements
    setup = (ROOT / "scripts" / "setup_envs.sh").read_text(encoding="utf-8")
    assert "import torch, transformers, funasr, bitsandbytes, parselmouth;" in setup
    for model in ("emotion2vec/emotion2vec_plus_base", "MIT/ast-finetuned-audioset-10-10-0.4593",
                  "Qwen/Qwen2.5-Omni-7B", "IHP-Lab/Qwen2-Audio_PCLM_DPO"):
        assert model in setup
    selftest = (ROOT / "stt" / "selftest.py").read_text(encoding="utf-8")
    assert "import torch, transformers, funasr, bitsandbytes, parselmouth" in selftest
    assert "models/voxparadox/qwen2audio/modeling_qwen2audio.py" in selftest
    worker = (ROOT / "stt" / "emotion_worker.py").read_text(encoding="utf-8")
    assert 'setdefault("HF_HUB_OFFLINE"' not in worker
