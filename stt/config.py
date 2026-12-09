"""Pure configuration overlays shared by the pipeline and the UI."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge nested dictionaries; replace lists and scalars without sharing mutable values."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        out[key] = (deep_merge(out[key], value)
                    if isinstance(value, dict) and isinstance(out.get(key), dict)
                    else copy.deepcopy(value))
    return out


def _leaves(config: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Dotted leaf paths; lists and empty dictionaries are atomic values."""
    out: dict[str, Any] = {}
    for key, value in config.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict) and value:
            out.update(_leaves(value, path))
        else:
            out[path] = value
    return out


def resolve_config_layers(
    layers: list[tuple[str, dict[str, Any]]],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Apply layers in caller order and attribute each final leaf to its last writer."""
    config: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for name, layer in layers:
        config = deep_merge(config, layer)
        leaves = _leaves(config)
        sources = {path: source for path, source in sources.items() if path in leaves}
        sources.update({path: name for path in _leaves(layer) if path in leaves})
    return config, sources


def read_config_layers(path: Path) -> list[tuple[str, dict[str, Any]]]:
    """Read the base JSON and its optional personal sibling, never environment or auth files."""
    layers = [("base", json.loads(path.read_text(encoding="utf-8")))]
    local = path.with_name(path.stem + ".local.json")
    if local.exists():
        layers.append(("local", json.loads(local.read_text(encoding="utf-8"))))
    return layers


F5_FALLBACKS = ("vosk", "teratts", "donor")  # voiceover.engines.f5.fallback: the voice of people without a clip


def validate_config(config: dict[str, Any]) -> None:
    """Check the settings whose wrong value would silently change who speaks (``ValueError``): the ESpeech fallback
    (``voiceover.engines.f5.fallback``), ``voiceover.engines.f5.own_voice.split_mixed`` / ``.demucs_recovery``
    (true or false) / ``.min_similarity`` (0..1), ``voiceover.engines.f5.resolve_gender_by_voice`` and
    ``crowd.f5_native``, here and in the settings of every preset and show. Absent keys are fine: a minimal config
    stays valid; ``null`` for the flags counts as false."""

    def check(settings: Any, where: str) -> None:
        if not isinstance(settings, dict):
            return
        voiceover = settings.get("voiceover")
        engines = voiceover.get("engines") if isinstance(voiceover, dict) else None
        f5 = engines.get("f5") if isinstance(engines, dict) else None
        if isinstance(f5, dict) and "fallback" in f5 and f5["fallback"] not in F5_FALLBACKS:
            raise ValueError(f"{where}voiceover.engines.f5.fallback must be one of {', '.join(F5_FALLBACKS)}, "
                             f"got {f5['fallback']!r}")
        own_voice = f5.get("own_voice") if isinstance(f5, dict) else None
        if isinstance(own_voice, dict) and own_voice.get("split_mixed") is not None \
                and not isinstance(own_voice["split_mixed"], bool):
            raise ValueError(f"{where}voiceover.engines.f5.own_voice.split_mixed must be true or false, "
                             f"got {own_voice['split_mixed']!r}")
        if isinstance(own_voice, dict) and own_voice.get("demucs_recovery") is not None \
                and not isinstance(own_voice["demucs_recovery"], bool):
            raise ValueError(f"{where}voiceover.engines.f5.own_voice.demucs_recovery must be true or false, "
                             f"got {own_voice['demucs_recovery']!r}")
        if isinstance(own_voice, dict) and own_voice.get("min_similarity") is not None:
            floor = own_voice["min_similarity"]
            if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not 0.0 <= float(floor) <= 1.0:
                raise ValueError(f"{where}voiceover.engines.f5.own_voice.min_similarity must be a number from 0 to 1, "
                                 f"got {floor!r}")
        if isinstance(f5, dict) and f5.get("resolve_gender_by_voice") is not None \
                and not isinstance(f5["resolve_gender_by_voice"], bool):
            raise ValueError(f"{where}voiceover.engines.f5.resolve_gender_by_voice must be true or false, "
                             f"got {f5['resolve_gender_by_voice']!r}")
        if isinstance(f5, dict) and f5.get("rescue_fallback") is not None \
                and not isinstance(f5["rescue_fallback"], bool):
            raise ValueError(f"{where}voiceover.engines.f5.rescue_fallback must be true or false, "
                             f"got {f5['rescue_fallback']!r}")
        if isinstance(f5, dict) and f5.get("rescue_fallback_attempts") is not None:
            fb_attempts = f5["rescue_fallback_attempts"]
            if isinstance(fb_attempts, bool) or not isinstance(fb_attempts, int) or fb_attempts < 1:
                raise ValueError(f"{where}voiceover.engines.f5.rescue_fallback_attempts must be a positive integer, "
                                 f"got {fb_attempts!r}")
        for fb_key in ("rescue_fallback_model", "rescue_fallback_checkpoint", "rescue_fallback_vocab"):
            if isinstance(f5, dict) and f5.get(fb_key) is not None:
                val = f5[fb_key]
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"{where}voiceover.engines.f5.{fb_key} must be a non-empty string, got {val!r}")
        crowd = settings.get("crowd")
        if isinstance(crowd, dict) and crowd.get("f5_native") is not None and not isinstance(crowd["f5_native"], bool):
            raise ValueError(f"{where}crowd.f5_native must be true or false, got {crowd['f5_native']!r}")
        line_gender = settings.get("line_gender")
        if isinstance(line_gender, dict) and line_gender.get("own_voice_guard") is not None \
                and not isinstance(line_gender["own_voice_guard"], bool):
            raise ValueError(f"{where}line_gender.own_voice_guard must be true or false, "
                             f"got {line_gender['own_voice_guard']!r}")
        speakers_cfg = settings.get("speakers")
        if isinstance(speakers_cfg, dict) and speakers_cfg.get("voice_gender_reconcile") is not None \
                and not isinstance(speakers_cfg["voice_gender_reconcile"], bool):
            raise ValueError(f"{where}speakers.voice_gender_reconcile must be true or false, "
                             f"got {speakers_cfg['voice_gender_reconcile']!r}")

    check(config, "")
    for group in ("presets", "shows"):
        entries = config.get(group) if isinstance(config, dict) else None
        for name, entry in (entries.items() if isinstance(entries, dict) else ()):
            if isinstance(entry, dict):
                check(entry.get("settings"), f"{group}.{name}: ")


def load_config(path: Path) -> dict[str, Any]:
    """Load a JSON config with ``<name>.local.json`` on top (checked by ``validate_config``)."""
    config = resolve_config_layers(read_config_layers(path))[0]
    validate_config(config)
    return config


def apply_preset(config: dict[str, Any], name: str | None) -> dict[str, Any]:
    """Overlay a named preset; no name returns the input unchanged."""
    if not name:
        return config
    presets = config.get("presets") or {}
    if name not in presets:
        raise SystemExit(f"Unknown preset {name!r}; the config has: {', '.join(presets) or 'none'}")
    return deep_merge(config, presets[name].get("settings") or {})


def show_of(config: dict[str, Any], media: Path, forced: str | None = None) -> str | None:
    """Find the first show whose words occur in the media path; forced ``none`` disables it. A show with
    ``"auto_match": false`` is never found by the path: only the forced name selects it."""
    shows = config.get("shows") or {}
    if forced:
        if forced.lower() == "none":
            return None
        if forced not in shows:
            raise SystemExit(f"Unknown show {forced!r}; the config has: {', '.join(shows) or 'none'}")
        return forced
    from stt.subtitles import path_words

    path = path_words(media)
    return next((key for key, entry in shows.items()
                 if not (isinstance(entry, dict) and entry.get("auto_match") is False) and path_words(key) in path),
                None)


def apply_show(config: dict[str, Any], name: str | None) -> dict[str, Any]:
    """Overlay the show's settings on an independent copy; no name returns the input."""
    if not name:
        return config
    return deep_merge(config, (config.get("shows") or {})[name].get("settings") or {})


def effective_voiceover_policy(stt_cfg: dict[str, Any], vo_cfg: dict[str, Any]) -> dict[str, Any]:
    """Voice-over timing policy with the STT run's policy taking precedence."""
    return deep_merge(vo_cfg.get("policy") or {}, (stt_cfg.get("voiceover") or {}).get("policy") or {})


def format_config_sources(config: dict[str, Any], sources: dict[str, str]) -> str:
    """Format diagnostic JSON, redacting credential values while keeping environment variable names."""
    def redact(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: ("<redacted>" if sensitive(key) else redact(item)) for key, item in value.items()}
        if isinstance(value, list):
            return [redact(item) for item in value]
        return value

    def sensitive(key: str) -> bool:
        name = key.lower().replace("-", "_")
        return not name.endswith("_env") and (
            name in {"auth", "authorization", "credentials", "keys"}
            or any(part in name for part in ("api_key", "apikey", "token", "password", "secret"))
            and name not in {"max_tokens", "max_output_tokens"}
        )

    return json.dumps({"config": redact(config), "sources": dict(sorted(sources.items()))},
                      ensure_ascii=False, indent=2)
