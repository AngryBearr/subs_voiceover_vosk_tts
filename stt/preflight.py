"""Check before a run that every environment the settings need is present in this checkout.

A missing optional environment used to be noticed only deep inside the run, as a warning in the log, and the run went
on with a worse result (17.11: ``lava_env`` was not linked into a worktree, the narrowband S01E01 was mixed without
the voice widening). ``stt.run`` now stops at the start instead, naming what is missing and how to fix it: link the
shared folder (``bash scripts/link_shared.sh``), install the environment, or switch the setting off.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DONORS_MANIFEST = "donors_manifest.json"  # stt.donor_cast.MANIFEST_NAME (not imported: it pulls numpy)
DONORS_DEFAULT = Path("models") / "espeech_donors"  # stt.donor_cast.DEFAULT_DONORS_DIR, relative to the checkout

# what scripts/link_shared.sh links from the shared folder (keep in sync)
SHARED_ITEMS = ("subs_env", "f5_env", "diarizen_env", "lava_env", "xvoice_env", "emo_det_env", "stt_qwen_env", "models", "output", ".env",
                "stt_config.local.json", "ui.local.json", "AGENTS.local.md", "CLAUDE.local.md")


def needed_envs(config: dict[str, Any], engines: list[str], until: str, stages: list[str]) -> dict[str, str]:
    """``{environment: why}`` for the extra virtual environments this run will use."""
    from stt.diarize import DIARIZERS

    reach = stages.index(until) if until in stages else len(stages) - 1
    need: dict[str, str] = {}
    spec = DIARIZERS.get(str(config.get("diarizer", "")))
    if spec is not None and spec.env != "subs_env":
        need[spec.env] = f"who speaks when: «{config.get('diarizer')}» (setting diarizer)"
    if "f5" in engines and reach >= stages.index("voiceover"):
        need["f5_env"] = "ESpeech voice-over (engine f5)"
    f5_config = ((config.get("voiceover") or {}).get("engines") or {}).get("f5") or {}
    if ("f5" in engines and reach >= stages.index("dub") and f5_config.get("reference_language", "en") == "ru"):
        need["xvoice_env"] = ("Russian voice samples for ESpeech "
                              "(setting voiceover.engines.f5.reference_language)")
    if "f5" in engines and reach >= stages.index("dub") and (f5_config.get("own_voice") or {}).get("enabled"):
        need.setdefault("xvoice_env", "Russian voice samples of speakers without a clip "
                        "(setting voiceover.engines.f5.own_voice.enabled)")
    emotions = config.get("emotions") or {}
    if (emotions.get("enabled", False) and reach >= stages.index("dub")
            and any(e in engines for e in (emotions.get("engines") or ["f5"]))):
        need["emo_det_env"] = "emotion detection on original audio/video (setting emotions.enabled)"
    widen = (config.get("mix") or {}).get("widen") or {}
    if (widen.get("enabled") and reach >= stages.index("mix")
            and any(e in engines for e in widen.get("engines", ["f5"]))):
        need["lava_env"] = "widening of the cloned voices of old seasons (setting mix.widen.enabled)"
    return need


def missing_envs(root: Path, config: dict[str, Any], engines: list[str], until: str,
                 stages: list[str]) -> list[str]:
    """Lines naming missing interpreters, broken F5 shared-package paths or a missing ESpeech donor library, without
    importing models."""
    missing: list[str] = []
    for env, why in needed_envs(config, engines, until, stages).items():
        if not (root / env / "bin" / "python").exists():
            missing.append(f"{env} ({why})")
        elif env == "f5_env":
            problem = f5_shared_packages_error(root)
            if problem:
                missing.append(f"{env} ({why}): {problem}")
    donors = missing_donor_library(root, config, engines, until, stages)
    if donors:
        missing.append(donors)
    emotion_assets = missing_emotion_assets(root, config, engines, until, stages)
    if emotion_assets:
        missing.append(emotion_assets)
    return missing


def donor_library_need(config: dict[str, Any], engines: list[str], until: str, stages: list[str]) -> str | None:
    """Why this run needs the ESpeech donor library (``models/espeech_donors``), or ``None`` when it does not."""
    if "f5" not in engines:
        return None
    reach = stages.index(until) if until in stages else len(stages) - 1
    f5_config = ((config.get("voiceover") or {}).get("engines") or {}).get("f5") or {}
    crowd = config.get("crowd") or {}
    if reach >= stages.index("dub") and str(f5_config.get("fallback", "vosk")) == "donor":
        return "ESpeech voices of people without a clip (setting voiceover.engines.f5.fallback: \"donor\")"
    if reach >= stages.index("mix") and crowd.get("enabled") and crowd.get("f5_native"):
        return "ESpeech shouts in donor voices (setting crowd.f5_native)"
    return None


def donors_dir(root: Path, f5_config: dict[str, Any]) -> Path:
    """The donor library folder: ``voiceover.engines.f5.donors_dir`` (relative to ``root``) or the default one."""
    raw = f5_config.get("donors_dir")
    if not raw:
        return root / DONORS_DEFAULT
    path = Path(str(raw))
    return path if path.is_absolute() else root / path


def donor_library_error(manifest: Path) -> str | None:
    """What is wrong with a donor library manifest (missing, unreadable, no donors), or ``None`` when it looks usable.

    Only reads the JSON; the clips themselves are checked when the library is loaded."""
    if not manifest.is_file():
        return f"{manifest} not found"
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        return f"cannot read {manifest}: {exc}"
    if not isinstance(data, dict) or not isinstance(data.get("donors"), list) or not data["donors"]:
        return f"{manifest} has no donors"
    return None


def missing_donor_library(root: Path, config: dict[str, Any], engines: list[str], until: str,
                          stages: list[str]) -> str | None:
    """A line naming the missing donor library and how to recover, or ``None`` when the run does not need it or it
    is there."""
    why = donor_library_need(config, engines, until, stages)
    if why is None:
        return None
    f5_config = ((config.get("voiceover") or {}).get("engines") or {}).get("f5") or {}
    problem = donor_library_error(donors_dir(root, f5_config) / DONORS_MANIFEST)
    if problem is None:
        return None
    return (f"ESpeech donor library ({why}): {problem}. Fix: run `bash scripts/link_shared.sh` (links the shared "
            "models), or build it with `subs_env/bin/python -m stt.donor_build`, or set "
            "voiceover.engines.f5.fallback to \"teratts\" and crowd.f5_native to false.")


def missing_emotion_assets(root: Path, config: dict[str, Any], engines: list[str], until: str,
                           stages: list[str]) -> str | None:
    """Check the local PCLM code only; do not probe interpreters or model caches."""
    emotions = config.get("emotions") or {}
    if not emotions.get("pclm_anger_verifier", True) or "emo_det_env" not in needed_envs(
            config, engines, until, stages):
        return None
    path = root / "models/voxparadox/qwen2audio/modeling_qwen2audio.py"
    if path.is_file():
        return None
    return (f"Emotion anger verifier: {path} not found. Fix: run `bash scripts/link_shared.sh` "
            "(links the shared models), or `bash scripts/setup_envs.sh emo`, or set "
            "emotions.pclm_anger_verifier to false.")


def f5_shared_packages_error(root: Path) -> str | None:
    """Validate only the paths in F5's subs_env.pth; never execute its contents or an interpreter."""
    files = sorted((root / "f5_env" / "lib").glob("python*/site-packages/subs_env.pth"))
    fix = "run `bash scripts/setup_envs.sh f5` to repair subs_env.pth"
    if not files:
        return f"subs_env.pth missing; {fix}"
    for pth in files:
        try:
            paths = [line.strip() for line in pth.read_text(encoding="utf-8").splitlines()
                     if line.strip() and not line.lstrip().startswith("#")]
            if not paths:
                return f"{pth} has no shared-package path; {fix}"
            for value in paths:
                if value.startswith(("import ", "import\t")) or not (pth.parent / value).is_dir():
                    return f"{pth} has an invalid shared-package path: {value!r}; {fix}"
        except (OSError, UnicodeError, ValueError) as exc:
            return f"cannot read {pth}: {exc}; {fix}"
    return None


def message(missing: list[str]) -> str:
    return ("Missing environments or models for this run:\n  " + "\n  ".join(missing) + "\n"
            "Fix: in this checkout run `bash scripts/link_shared.sh` (links the shared environments), or install the "
            "environment (`bash scripts/setup_envs.sh <name>`), or switch the setting off.")


def opencode_report() -> tuple[str, bool]:
    """``(text, pinned)``: the OpenCode binary and version the pipeline will use; a warning text when it is not pinned.

    Not pinned means the pipeline follows whatever ``opencode`` is installed, which updates itself. Only warns.
    """
    from utils import opencode_pin

    text, pinned = opencode_pin.describe()
    if pinned:
        return text, True
    return f"{text}; not pinned, run `python -m utils.opencode_pin` to keep this version for the pipeline", False
