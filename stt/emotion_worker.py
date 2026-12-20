"""Emotion detector worker for ``emo_det_env`` (started by ``stt.emotions.detect_episode`` via ``stt.runner``).

    emo_det_env/bin/python -m stt.emotion_worker <job.json>
    emo_det_env/bin/python -m stt.emotion_worker --job <job.json>

Job JSON: ``{"episode_dir", "config": {"emotions": {...}}, "media"?, "debug"?, "output"?, "result_path"?}``.
Writes ``emotions.json`` (and ``emotions.debug.json`` with ``debug``; a stale one is removed without) atomically,
reports progress in the ``stt.progress`` format (into the parent stage's file when ``stt.run`` hands it down through
``STT_PROGRESS``, else into ``<episode>/.progress/emotions.json``) and an optional compact summary to
``result_path``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from utils.atomic_io import write_text_atomic

log = logging.getLogger("stt.emotion_worker")

REPO_ROOT = Path(__file__).resolve().parent.parent


PROGRESS_ENV = "STT_PROGRESS"  # ``stt.progress.ENV_VAR``: set when a parent ``stt.run`` stage owns the progress file
MIN_INTERVAL_S = 2.0


def prepare_environment(seed: int) -> None:
    """PCLM code defaults and deterministic seeds; call before any model import.

    ``HF_HUB_OFFLINE`` is left as the caller set it: unset, Hugging Face Hub uses the local cache when the models
    are there and downloads them on a fresh machine (like the other workers); ``HF_HUB_OFFLINE=1`` keeps it offline.
    ``PYTHONHASHSEED`` only works from interpreter start, so ``stt.emotions.detect_episode`` sets it (and
    ``CUBLAS_WORKSPACE_CONFIG``) in the worker's environment; the values here cover a standalone start.
    """
    os.environ.setdefault("PCLM_REPO", str(REPO_ROOT / "models" / "voxparadox"))
    os.environ.setdefault("PCLM_MODEL_CLASS", "qwen2audio.modeling_qwen2audio.Qwen2AudioForConditionalGeneration")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    try:
        import torch
    except ImportError:  # pragma: no cover
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


class ProgressWriter:
    """Progress of the detector in the ``stt.progress`` record format (unit ``clips``).

    With ``STT_PROGRESS`` (a parent ``stt.run`` stage inside ``progress.track``) the parent owns the file and its
    lifecycle (``pid``, ``started``, the final ``done`` / ``failed`` state): only ``done`` / ``total`` / ``unit`` /
    ``updated`` of that file are refreshed. Standalone (``python -m stt.emotions --detect``) the worker writes
    ``<episode>/.progress/emotions.json`` itself, from ``running`` to ``done`` or ``failed``.

    Counts add up across the detector stages (stage 1 over every cue, then the shortlist, then the anger claims):
    ``done`` only grows, ``total`` grows as a stage starts.
    """

    def __init__(self, episode_dir: Path) -> None:
        self.episode_dir = episode_dir
        self.started = time.time()
        self._last = 0.0
        self._parent: Path | None = None
        raw = os.environ.get(PROGRESS_ENV)
        if raw:
            try:
                data = json.loads(raw)
                engine = data.get("engine")
                name = f"{data['stage']}.{engine}.json" if engine else f"{data['stage']}.json"
                self._parent = Path(data["folder"]) / ".progress" / name
            except (ValueError, KeyError, TypeError, AttributeError):
                log.warning("unreadable %s; progress is not reported", PROGRESS_ENV)
                self._parent = Path(os.devnull)
        self._stage: str | None = None
        self._base = 0
        self._stage_total = 0
        self.done: int | None = None
        self.total: int | None = None

    @property
    def owned_by_parent(self) -> bool:
        return self._parent is not None

    def _record(self, state: str, finished: float | None) -> dict[str, Any]:
        return {"stage": "emotions", "engine": None, "state": state, "done": self.done, "total": self.total,
                "unit": "clips" if self.total is not None else None, "started": self.started,
                "updated": time.time(), "finished": finished, "pid": os.getpid(), "boot": _boot_id()}

    def _due(self, force: bool) -> bool:
        now = time.time()
        last = self.total is not None and self.done is not None and self.done >= self.total
        if not force and not last and now - self._last < MIN_INTERVAL_S:
            return False
        self._last = now
        return True

    def _update_parent(self, force: bool) -> None:
        path = self._parent
        if path is None or str(path) == os.devnull or self.done is None or not self._due(force):
            return
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return  # the parent writes the file before starting the worker; nothing to refresh without it
        if not isinstance(record, dict):
            return
        record.update(done=self.done, total=self.total, unit="clips", updated=time.time())
        try:
            write_text_atomic(path, json.dumps(record, ensure_ascii=False))
        except OSError as exc:
            log.warning("cannot write %s (%s)", path, exc)

    def write(self, state: str, *, force: bool = False) -> None:
        """Write ``state`` (``running`` / ``done`` / ``failed``); only counts reach a parent-owned file."""
        if self._parent is not None:
            self._update_parent(force)
            return
        if state == "running" and not self._due(force):
            return
        self._last = time.time()
        path = self.episode_dir / ".progress" / "emotions.json"
        finished = time.time() if state in ("done", "failed") else None
        try:
            write_text_atomic(path, json.dumps(self._record(state, finished), ensure_ascii=False))
        except OSError as exc:
            log.warning("cannot write %s (%s)", path, exc)

    def finish(self, cues: int) -> None:
        """Final counts: everything reported is done (the cue count when the detector reported nothing)."""
        if self.total is None:
            self.done = self.total = cues
        else:
            self.done = self.total
        self.write("done", force=True)

    def __call__(self, stage: str, done: int, total: int) -> None:
        if stage != self._stage:
            if self._stage is not None:
                self._base += self._stage_total
            self._stage = stage
        self._stage_total = int(total)
        self.done, self.total = self._base + int(done), self._base + int(total)
        self.write("running")


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run one job; returns the compact summary."""
    from stt import emotions as api

    episode = Path(job["episode_dir"]).expanduser().resolve()
    config = job.get("config") or {}
    settings = api.effective_settings(config)
    prepare_environment(int(settings.get("seed") or 0))
    media = Path(job["media"]) if job.get("media") else None
    debug = bool(job.get("debug"))
    out = Path(job.get("output") or api.emotions_path(episode))
    progress = ProgressWriter(episode)
    progress.write("running", force=True)
    try:
        device = str(settings.get("device") or "cuda")
        if device.startswith("cuda"):
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("emotion detector needs CUDA, but no GPU is visible "
                                   "(set emotions.device to 'cpu' only for debugging)")
        from stt.emotion_detector import detect_episode_in_process

        document, debug_doc = detect_episode_in_process(episode, config, media=media, debug=debug,
                                                        progress=progress)
        write_text_atomic(out, json.dumps(document, ensure_ascii=False, indent=2))
        debug_path = out.with_name(api.DEBUG_FILE)
        if debug_doc is not None:
            write_text_atomic(debug_path, json.dumps(debug_doc, ensure_ascii=False, indent=2))
        elif not debug and debug_path.exists():
            debug_path.unlink()  # a debug file of an earlier run would describe other results
    except BaseException:
        progress.write("failed", force=True)
        raise
    progress.finish(int(document["summary"]["total"]))
    summary = {"episode_dir": str(episode), "output": str(out), "schema": document["schema"],
               "fingerprint": document["source"]["fingerprint"], **document["summary"]}
    if job.get("result_path"):
        write_text_atomic(Path(job["result_path"]), json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m stt.emotion_worker", description=__doc__.split("\n\n")[0])
    parser.add_argument("job", nargs="?", type=Path, help="job JSON")
    parser.add_argument("--job", dest="job_option", type=Path, help="job JSON (same as the positional argument)")
    args = parser.parse_args(argv)
    path = args.job_option or args.job
    if path is None:
        parser.error("a job JSON is required")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stderr)
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    summary = run_job(job)
    log.info("emotions: %s", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
