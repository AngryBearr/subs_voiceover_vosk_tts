"""Compatibility wrapper: the emotion vocabulary, guards and acoustics now live in ``stt.emotion_taxonomy``.

Research code and tests keep importing from here. ``compute_speaker_baselines`` is a thin wrapper that looks up
``detect_base_guards`` in THIS module at call time, so patching ``research.emotion_taxonomy.detect_base_guards``
still reaches the baseline computation as before.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from stt import emotion_taxonomy as _impl
from stt.emotion_taxonomy import (
    CORE_EMOTIONS,
    CORE_HOTKEYS,
    CORE_LABELS_RU,
    DELIVERY_LABELS_RU,
    DELIVERY_TAGS,
    GUARD_REASONS,
    INTENSITY_LEVELS,
    EmotionPrediction,
    RawPrediction,
    TTSMood,
    _validate,
    apply_guards,
    build_phase1_label_config,
    build_phase2_label_config,
    detect_base_guards,
    extract_cue_acoustics,
    map_core_to_tts_mood,
)

__all__ = [
    "CORE_EMOTIONS", "CORE_HOTKEYS", "CORE_LABELS_RU", "DELIVERY_LABELS_RU", "DELIVERY_TAGS", "GUARD_REASONS",
    "INTENSITY_LEVELS", "EmotionPrediction", "RawPrediction", "TTSMood", "_validate", "apply_guards",
    "build_phase1_label_config", "build_phase2_label_config", "compute_speaker_baselines", "detect_base_guards",
    "extract_cue_acoustics", "map_core_to_tts_mood",
]


def compute_speaker_baselines(cues: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """``stt.emotion_taxonomy.compute_speaker_baselines`` with this module's (patchable) ``detect_base_guards``."""
    return _impl.compute_speaker_baselines(cues, guard_fn=detect_base_guards)


compute_speaker_baselines.__doc__ = (compute_speaker_baselines.__doc__ or "") + "\n\n" + (
    _impl.compute_speaker_baselines.__doc__ or "")
