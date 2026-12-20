"""Closed emotion vocabulary, guards, TTS mapping and CPU acoustic proxies (production copy).

This is the single source of truth: ``research.emotion_taxonomy`` re-exports it unchanged.
Pitch, level and brightness measure delivery, not emotion. Music, microphone distance,
Praat octave errors and imperfect diarization can all produce misleading values.

Only the standard library is imported at module level; NumPy, soundfile and Praat are imported inside the acoustic
functions, so the vocabulary and the guards stay usable without the ML stack.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

CORE_EMOTIONS = ("neutral", "sad", "anger", "fear", "joy", "surprise", "disgust", "amusement", "weary")
CORE_LABELS_RU = dict(zip(CORE_EMOTIONS, (
    "Обычная речь (без эмоции)", "Грусть", "Злость / раздражение", "Страх / тревога",
    "Радость / восторг", "Удивление / шок", "Отвращение / презрение", "Смешно / шутка",
    "Усталость / облегчение",
)))
CORE_HOTKEYS = {core: str(i) for i, core in enumerate(CORE_EMOTIONS, 1)}
INTENSITY_LEVELS = (1, 2, 3)
DELIVERY_TAGS = (
    "whisper", "shout", "voice_break", "laugh", "breath", "tense",
    "sarcastic", "hesitant", "pleading", "firm", "face_only",
)
DELIVERY_LABELS_RU = dict(zip(DELIVERY_TAGS, (
    "Шёпот", "Крик", "Срывающийся голос", "Смех", "Вздох / дыхание", "Напряжённо",
    "Саркастично", "Неуверенно", "С мольбой", "Твёрдо", "Только мимика",
)))
GUARD_REASONS = (
    "overlap", "music", "noise", "too_short", "separation_lost", "caption", "low_confidence",
)


class TTSMood(TypedDict):
    tts_mood: str
    strength: int
    whisper: bool
    shout: bool


class RawPrediction(TypedDict):
    core: str
    scores: dict[str, float]


class EmotionPrediction(TypedDict):
    cue: int
    core: str
    alt: str | None
    intensity: int | None
    delivery: list[str]
    confidence: float
    guard: list[str]
    final: TTSMood
    raw: RawPrediction


def _validate(core: str, intensity: int | None, delivery: Sequence[str]) -> None:
    if core not in (*CORE_EMOTIONS, "unknown"):
        raise ValueError(f"Unknown core: {core}")
    if intensity is not None and (type(intensity) is not int or intensity not in (0, *INTENSITY_LEVELS)):
        raise ValueError("Intensity must be None or 0..3")
    if core in ("neutral", "unknown") and intensity not in (0, None):
        raise ValueError("Neutral/unknown intensity must be None or 0")
    if core not in ("neutral", "unknown") and intensity not in INTENSITY_LEVELS:
        raise ValueError("An emotional core needs intensity 1..3")
    if set(delivery) - set(DELIVERY_TAGS):
        raise ValueError("Unknown delivery tag")


def map_core_to_tts_mood(core: str, intensity: int | None, delivery: Sequence[str]) -> TTSMood:
    """Conservative lossy mapping; never infer emotion from delivery.

    Amusement maps to happy, weary to sad. Surprise/disgust have no faithful TTS
    counterpart and map to neutral. Neutral delivery may still whisper or shout;
    simultaneous whisper+shout is contradictory, so neither flag is emitted.
    Unknown is model-only and has no synthesis effects, including delivery.
    Other delivery tags are annotation-only and do not change synthesis settings.
    """
    _validate(core, intensity, delivery)
    mood = {
        "sad": "sad", "anger": "angry", "fear": "fearful", "joy": "happy",
        "amusement": "happy", "weary": "sad",
    }.get(core, "neutral")
    whisper = "whisper" in delivery and "shout" not in delivery and core != "unknown"
    shout = "shout" in delivery and "whisper" not in delivery and core != "unknown"
    return {"tts_mood": mood, "strength": int(intensity or 0) if mood != "neutral" else 0,
            "whisper": whisper, "shout": shout}


def apply_guards(
    core: str, intensity: int | None, delivery: Sequence[str], confidence: float,
    guards: Sequence[str], min_confidence: float, *, cue: int = 0, alt: str | None = None,
    scores: Mapping[str, float] | None = None,
) -> EmotionPrediction:
    """Return canonical field/tag order; guards retain raw scores but disable all effects."""
    _validate(core, intensity, delivery)
    if alt is not None and alt not in CORE_EMOTIONS:
        raise ValueError("Unknown alternative")
    if alt is not None and alt == core:
        raise ValueError("Alternative must differ from core")
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Confidence must be finite and in 0..1")
    if not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1:
        raise ValueError("Minimum confidence must be finite and in 0..1")
    if set(guards) - set(GUARD_REASONS):
        raise ValueError("Unknown guard")
    raw_scores = {k: float(v) for k, v in (scores or {}).items()}
    if any(k not in (*CORE_EMOTIONS, "unknown") or not math.isfinite(v)
           or not 0 <= v <= 1 for k, v in raw_scores.items()):
        raise ValueError("Scores must use known cores and finite values in 0..1")
    reasons = set(guards)
    if confidence < min_confidence or core == "unknown":
        reasons.add("low_confidence")
    ordered = [g for g in GUARD_REASONS if g in reasons]
    tags = [tag for tag in DELIVERY_TAGS if tag in delivery]
    guarded = bool(ordered)
    final_core = "neutral" if guarded else core
    final_intensity = None if guarded or core == "neutral" else intensity
    return {
        "cue": int(cue), "core": final_core, "alt": alt, "intensity": final_intensity,
        "delivery": [] if guarded else tags, "confidence": float(confidence), "guard": ordered,
        "final": map_core_to_tts_mood(final_core, final_intensity, [] if guarded else tags),
        "raw": {"core": core, "scores": raw_scores},
    }


def build_phase1_label_config() -> dict[str, Any]:
    """The blind-listen label contract; hotkeys are strings, never model labels."""
    return {
        "primary_label": "Основная эмоция",
        "choices": [{"id": core, "label": CORE_LABELS_RU[core], "key": CORE_HOTKEYS[core],
                     **({"skip_intensity": True} if core == "neutral" else {})}
                    for core in CORE_EMOTIONS],
        "intensity_label": "Сила эмоции",
        "intensity_choices": [
            {"id": 1, "label": "Сдержанно", "key": "Q"},
            {"id": 2, "label": "Заметно", "key": "W"},
            {"id": 3, "label": "Сильно", "key": "E"},
        ],
        "delivery_label": "Подача и признаки (необязательно)",
        "delivery_tags": [{"id": tag, "label": DELIVERY_LABELS_RU[tag]} for tag in DELIVERY_TAGS],
        "allow_alt": True, "allow_unclear": True, "hide_text_by_default": True,
    }


def build_phase2_label_config() -> dict[str, Any]:
    """Claim verification, not another emotion labelling pass."""
    choices = (
        ("confirmed", "Да, так и есть"), ("wrong_emotion", "Эмоция есть, но другая"),
        ("false_alarm", "Обычная речь, эмоции нет (ложная тревога)"), ("unclear", "Не разобрать"),
    )
    return {
        "primary_label": "Оценка утверждения",
        "choices": [{"id": value, "label": label, "key": str(i), "skip_intensity": True}
                    for i, (value, label) in enumerate(choices, 1)],
        "allow_alt": False, "allow_unclear": False, "hide_text_by_default": True,
    }


def detect_base_guards(cue: Mapping[str, Any], snr_db: float | None, speech_s: float) -> list[str]:
    """Heuristics: SNR below 6 dB, target below .55 s; OCR is not spoken dialogue.

    Local SNR is a level contrast proxy, not source-separated speech/noise power.
    Target duration uses subtitle timestamps when present, not the energy-mask
    speech estimate. ``speech_s`` is the fallback for callers without timestamps.
    Music is not detectable reliably by this CPU-only measurement.
    """
    found = set()
    if cue.get("overlap"):
        found.add("overlap")
    if snr_db is None or not math.isfinite(snr_db) or snr_db < 6:
        found.add("noise")
    duration = ((float(cue["end"]) - float(cue["start"])) / 1000
                if "start" in cue and "end" in cue else
                float(cue["end_s"]) - float(cue["start_s"])
                 if "start_s" in cue and "end_s" in cue else
                 float(cue["duration"]) / 1000 if "duration" in cue else speech_s)
    invalid_time = any(not math.isfinite(float(cue[key]))
                       for key in ("start", "end", "start_s", "end_s", "duration") if key in cue)
    if (invalid_time or ("duration" in cue and float(cue["duration"]) <= 0)
            or not math.isfinite(duration) or duration <= 0 or duration < 0.55 - 1e-9):
        found.add("too_short")
    if cue.get("ocr"):
        found.add("caption")
    return [reason for reason in GUARD_REASONS if reason in found]


def extract_cue_acoustics(
    audio: str | Path | np.ndarray, start_s: float = 0.0, end_s: float | None = None,
    *, sample_rate: int = 16_000, noise_context_s: float = 0.3,
) -> dict[str, Any]:
    """Measure a short cue with CPU Praat, no resampling or model imports.

    Path inputs seek only the requested window plus local noise context. Arrays
    use the same clock. A 40 ms / 10 ms energy mask estimates speech, not a VAD.
    Pitch p90-p10 in semitones retains an extreme-range proxy even without a
    usable speaker baseline. Fewer than five voiced frames yields missing pitch.
    """
    import numpy as np
    import soundfile as sf

    if start_s < 0 or noise_context_s < 0:
        raise ValueError("Negative time")
    if isinstance(audio, (str, Path)):
        with sf.SoundFile(audio) as handle:
            if handle.samplerate != 16_000 or handle.channels != 1:
                raise ValueError("Expected verified 16 kHz mono audio.wav")
            sample_rate = handle.samplerate
            end_s = len(handle) / sample_rate if end_s is None else end_s
            if end_s <= start_s or end_s > len(handle) / sample_rate + 1 / sample_rate:
                raise ValueError("Invalid cue window")
            lo = max(0, int(round((start_s - noise_context_s) * sample_rate)))
            hi = min(len(handle), int(round((end_s + noise_context_s) * sample_rate)))
            handle.seek(lo)
            local = handle.read(hi - lo, dtype="float64")
            begin = int(round(start_s * sample_rate)) - lo
            finish = int(round(end_s * sample_rate)) - lo
    else:
        local = np.asarray(audio, dtype=np.float64)
        if local.ndim != 1 or sample_rate != 16_000:
            raise ValueError("Expected 16 kHz mono array")
        end_s = len(local) / sample_rate if end_s is None else end_s
        begin, finish = int(round(start_s * sample_rate)), int(round(end_s * sample_rate))
        if not 0 <= begin < finish <= len(local):
            raise ValueError("Invalid cue window")
        lo = max(0, int(round((start_s - noise_context_s) * sample_rate)))
        hi = min(len(local), int(round((end_s + noise_context_s) * sample_rate)))
        local = local[lo:hi]
        begin, finish = begin - lo, finish - lo
    local = np.nan_to_num(local, nan=0.0, posinf=0.0, neginf=0.0)
    x = local[begin:finish]
    frame, hop = 640, 160

    def frames(values: np.ndarray) -> np.ndarray:
        length = frame + max(0, math.ceil((len(values) - frame) / hop)) * hop
        padded = np.pad(values, (0, length - len(values)))
        return np.lib.stride_tricks.sliding_window_view(padded, frame)[::hop]

    windowed = frames(x)
    db = 10 * np.log10(np.maximum(np.mean(windowed ** 2, axis=1), 1e-12))
    background = np.concatenate((local[:begin], local[finish:]))
    noise_db = 10 * np.log10(np.maximum(np.mean(frames(background) ** 2, axis=1), 1e-12))
    floor = float(np.percentile(noise_db if len(background) >= frame else db, 10))
    active = db > max(-60.0, float(np.percentile(db, 95)) - 20)
    # Union of active 40 ms windows, including edges; active*hop loses 30 ms
    # even on uninterrupted speech and falsely shortens natural brief phrases.
    starts = np.flatnonzero(active) * hop
    ends = np.minimum(starts + frame, len(x))
    covered = int(ends[-1] - starts[0] - np.maximum(0, starts[1:] - ends[:-1]).sum()) \
        if len(starts) else 0
    speech_s = covered / sample_rate
    result: dict[str, Any] = {
        "duration_s": len(x) / sample_rate, "speech_s": speech_s,
        "rms_db": float(np.median(db[active])) if active.any() else -120.0,
        "noise_floor_db": floor,
        "snr_db": float(np.percentile(db[active], 90) - floor) if active.any() else 0.0,
        "f0_median_hz": None, "f0_median_st": None, "f0_iqr_st": None,
        "f0_p90_hz": None, "pitch_range_st": None, "voicing_fraction": 0.0,
        "tilt_db": None, "centroid_hz": None, "pitch_reliable": False,
        "active_frames": int(active.sum()), "voiced_frames": 0,
    }
    if len(x) < 1600 or not active.any():
        return result
    import parselmouth

    pitch = parselmouth.Sound(x, sample_rate).to_pitch_ac(
        time_step=0.01, pitch_floor=60, pitch_ceiling=700,
    )
    positions = (np.arange(len(db)) * hop + frame / 2) / sample_rate
    indexes = np.rint((positions - pitch.x1) / pitch.dx).astype(int)
    in_range = (indexes >= 0) & (indexes < pitch.nx)
    f0 = np.zeros(len(db))
    f0[in_range] = pitch.selected_array["frequency"][indexes[in_range]]
    voiced = active & in_range & np.isfinite(f0) & (f0 > 0)
    result["voiced_frames"] = int(voiced.sum())
    result["voicing_fraction"] = float(voiced.sum() / max(1, active.sum()))
    if voiced.sum() >= 5:
        st = 12 * np.log2(f0[voiced] / 100)
        median = float(np.median(st))
        iqr = float(np.percentile(st, 75) - np.percentile(st, 25))
        result.update(
            f0_median_hz=float(100 * 2 ** (median / 12)), f0_median_st=median,
            f0_iqr_st=iqr, f0_p90_hz=float(np.percentile(f0[voiced], 90)),
            pitch_range_st=float(np.percentile(st, 90) - np.percentile(st, 10)),
            pitch_reliable=bool(iqr <= 9 and np.mean(np.abs(st - median) < 7) >= 0.75),
        )
    spectrum = abs(np.fft.rfft(windowed[active] * np.hanning(frame), n=1024)) ** 2
    frequencies = np.fft.rfftfreq(1024, 1 / sample_rate)
    low = spectrum[:, (frequencies >= 80) & (frequencies < 1000)].sum(axis=1)
    high = spectrum[:, (frequencies >= 1000) & (frequencies < 4000)].sum(axis=1)
    result["tilt_db"] = float(np.median(10 * np.log10(np.maximum(high, 1e-12) / np.maximum(low, 1e-12))))
    result["centroid_hz"] = float(np.median(
        (spectrum * frequencies).sum(axis=1) / np.maximum(spectrum.sum(axis=1), 1e-12),
    ))
    return result


GuardFn = Callable[[Mapping[str, Any], "float | None", float], list[str]]


def compute_speaker_baselines(cues: Sequence[Mapping[str, Any]], *,
                              guard_fn: GuardFn | None = None) -> dict[str, dict[str, Any]]:
    """Leave-one-out median/MAD, never crossing episode/show/split boundaries.

    Requires three OTHER non-overlap, non-caption, >=.55 s of energy-mask
    speech, SNR>=6 cues. This reference-pool evidence requirement is independent
    of the model's target-length ``too_short`` guard.
    Floors (1 semitone, 2 dB RMS, 1.5 dB tilt, .08 voiced fraction) avoid
    enormous scores from nearly identical samples. Missing features stay None.
    Anonymous speaker IDs are episode-local; this is not speaker recognition.
    ``guard_fn`` replaces ``detect_base_guards`` (the research wrapper passes its own, patchable name).
    """
    import numpy as np

    guards_of = detect_base_guards if guard_fn is None else guard_fn
    groups: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for cue in cues:
        if (cue.get("speaker")
                and not guards_of(cue, cue["acoustics"].get("snr_db"),
                                  cue["acoustics"].get("speech_s", 0))
                and cue["acoustics"].get("speech_s", 0) >= 0.55):
            groups[tuple(str(cue.get(k, "")) for k in ("split", "show", "episode", "speaker"))].append(cue)
    features = {
        "z_f0": ("f0_median_st", 1.0), "z_rms": ("rms_db", 2.0),
        "z_tilt": ("tilt_db", 1.5), "z_voiced": ("voicing_fraction", 0.08),
    }
    results: dict[str, dict[str, Any]] = {}
    for cue in cues:
        key = tuple(str(cue.get(k, "")) for k in ("split", "show", "episode", "speaker"))
        pool = [other for other in groups.get(key, []) if other["id"] != cue["id"]]
        measured = cue["acoustics"]
        baseline: dict[str, Any] = {"pool_ids": [str(p["id"]) for p in pool], "pool_size": len(pool),
                                    "features": {}}
        for z_name, (feature, minimum) in features.items():
            values = [float(p["acoustics"][feature]) for p in pool
                      if p["acoustics"].get(feature) is not None
                      and math.isfinite(float(p["acoustics"][feature]))
                      and (z_name != "z_f0" or p["acoustics"].get("pitch_reliable"))]
            current = measured.get(feature)
            if current is not None and not math.isfinite(float(current)):
                current = None
            z = None
            if len(values) >= 3 and current is not None:
                center = float(np.median(values))
                spread = max(minimum, 1.4826 * float(np.median(abs(np.asarray(values) - center))))
                baseline["features"][feature] = {"median": center, "scale": spread, "n": len(values)}
                if z_name != "z_f0" or (measured.get("pitch_reliable") and spread <= 4
                                        and abs(float(current) - center) <= 9):
                    z = float(np.clip((float(current) - center) / spread, -6, 6))
            baseline[z_name] = z
        results[str(cue["id"])] = baseline
    return results
