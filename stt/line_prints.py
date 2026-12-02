"""One cache of per-line voice prints of an episode, shared by the stages that embed whole lines.

``stt.line_gender`` (the gender classifier's prints) and ``stt.review`` (the WeSpeaker prints it compares with the
speakers) embed the audio of subtitle lines; a rerun, or a run after the lines were renumbered (season voices,
subtitles first), used to load the embedder on the GPU and embed every line again. Here a print is kept per line
time span, ``(start_ms, end_ms)`` in media time, not per line number, so renumbering keeps every hit.

The file is ``<episode>/line_prints.<model key>.npz`` (``cache_model_key``), written whole or not at all, with plain
arrays only (no pickle):

- ``meta_json``: ``{"schema", "model", "model_sha256", "audio_size", "audio_mtime_ns", "offset_ms", "max_s",
  "min_s", "bucket_s"}``: a file made for other weights, another ``audio.wav``, another start of a test piece or other crop
  settings is not used (the cache starts empty and replaces it on the next save);
- ``spans``: ``int64 (N, 2)``, ``[start_ms, end_ms]`` of each print;
- ``embeddings``: ``float32 (N, D)``, unit vectors, all of one width ``D``: a print of another width (other weights
  under the same key) drops the prints of the old width.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("stt.line_prints")

SCHEMA = 1


def cache_model_key(model_name: str) -> str:
    """``model_name`` as a safe part of a file name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)


def cache_path(folder: Path, model_key: str) -> Path:
    """The cache file of ``model_key`` in an episode folder."""
    return Path(folder) / f"line_prints.{cache_model_key(model_key)}.npz"


def _unit(vector: np.ndarray) -> np.ndarray | None:
    """``vector`` as a flat unit ``float32`` vector; None when it is empty, zero or not finite."""
    v = np.asarray(vector, dtype=np.float64).reshape(-1)
    if v.size == 0 or not np.all(np.isfinite(v)):
        return None
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm <= 1e-12:
        return None
    return (v / norm).astype(np.float32)


class LinePrintCache:
    """Unit voice prints keyed by a line's ``(start_ms, end_ms)``; ``open`` loads a matching file, ``save`` writes."""

    def __init__(self, path: Path, meta: dict[str, Any]) -> None:
        self.path = path
        self.meta = meta
        self._prints: dict[tuple[int, int], np.ndarray] = {}
        self._dim: int | None = None  # width of every kept print
        self.dirty = False

    @classmethod
    def open(cls, folder: Path, model_key: str, *, audio_path: Path | None = None, offset_ms: float = 0.0,
             model_sha256: str = "", max_s: float = 6.0, min_s: float = 0.5,
             bucket_s: float | None = None) -> LinePrintCache:
        """The cache of ``model_key`` in ``folder``, with the saved prints when they were made for the same weights
        (``model_sha256``), audio (size and modification time of ``audio_path``, when given and present), test-piece
        start (``offset_ms``, within 1 ms) and crop settings (``max_s``, ``min_s``, ``bucket_s``); otherwise empty. An
        unreadable file is ignored."""
        meta: dict[str, Any] = {"schema": SCHEMA, "model": model_key, "model_sha256": str(model_sha256 or ""),
                                "audio_size": None, "audio_mtime_ns": None, "offset_ms": float(offset_ms),
                                "max_s": float(max_s), "min_s": float(min_s),
                                "bucket_s": None if bucket_s is None else float(bucket_s)}
        if audio_path is not None and Path(audio_path).exists():
            stat = Path(audio_path).stat()
            meta.update(audio_size=int(stat.st_size), audio_mtime_ns=int(stat.st_mtime_ns))
        cache = cls(cache_path(folder, model_key), meta)
        if cache.path.exists():
            cache._load(check_audio=audio_path is not None and meta["audio_size"] is not None)
        return cache

    def _load(self, *, check_audio: bool) -> None:
        try:
            with np.load(self.path, allow_pickle=False) as data:
                saved = json.loads(str(data["meta_json"]))
                spans = np.asarray(data["spans"], dtype=np.int64)
                embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        except Exception as exc:  # truncated, not an npz, missing arrays, bad JSON
            log.warning("line prints: %s is unreadable (%s); starting afresh", self.path.name, exc)
            return
        if not self._matches(saved, check_audio=check_audio):
            log.info("line prints: %s was made for other weights, audio or settings; starting afresh", self.path.name)
            return
        if spans.ndim != 2 or spans.shape[1] != 2 or embeddings.ndim != 2 or len(spans) != len(embeddings):
            log.warning("line prints: %s has arrays of unexpected shape; starting afresh", self.path.name)
            return
        for (start, end), vector in zip(spans.tolist(), embeddings):
            unit = _unit(vector)
            if unit is not None:
                self._prints[(int(start), int(end))] = unit
        if self._prints:
            self._dim = int(embeddings.shape[1])

    def _matches(self, saved: Any, *, check_audio: bool) -> bool:
        if not isinstance(saved, dict):
            return False
        mine = self.meta
        try:
            if saved.get("schema") != SCHEMA or saved.get("model") != mine["model"]:
                return False
            if str(saved.get("model_sha256") or "") != mine["model_sha256"]:
                return False
            numbers = [float(saved.get("offset_ms") or 0.0), float(saved["max_s"]), float(saved["min_s"]),
                       mine["offset_ms"], mine["max_s"], mine["min_s"]]
            if not all(math.isfinite(x) for x in numbers):  # NaN compares false with everything: never a match
                return False
            if abs(numbers[0] - mine["offset_ms"]) >= 1.0:
                return False
            if abs(numbers[1] - mine["max_s"]) > 1e-6 or abs(numbers[2] - mine["min_s"]) > 1e-6:
                return False
            theirs, ours = saved.get("bucket_s"), mine.get("bucket_s")
            if (theirs is None) != (ours is None):
                return False
            if theirs is not None:
                if not (math.isfinite(float(theirs)) and math.isfinite(float(ours))):
                    return False
                if abs(float(theirs) - float(ours)) > 1e-6:
                    return False
        except (KeyError, TypeError, ValueError):
            return False
        if check_audio and (saved.get("audio_size") != mine["audio_size"]
                            or saved.get("audio_mtime_ns") != mine["audio_mtime_ns"]):
            return False
        return True

    def __len__(self) -> int:
        return len(self._prints)

    def get(self, start_ms: int, end_ms: int) -> np.ndarray | None:
        """The saved unit print of the span, None when there is none."""
        vector = self._prints.get((int(start_ms), int(end_ms)))
        return None if vector is None else vector.copy()

    def put(self, start_ms: int, end_ms: int, vector: np.ndarray) -> None:
        """Keep ``vector`` (normalized) for the span; an empty, zero or non-finite vector is ignored."""
        unit = _unit(vector)
        if unit is None:
            log.debug("line prints: unusable vector for %d-%d ms ignored", start_ms, end_ms)
            return
        if self._dim is not None and unit.shape[0] != self._dim:
            log.warning("line prints (%s): prints are now %d wide, not %d; the %d old ones are dropped",
                        self.meta["model"], unit.shape[0], self._dim, len(self._prints))
            self._prints.clear()
        self._dim = int(unit.shape[0])
        self._prints[(int(start_ms), int(end_ms))] = unit
        self.dirty = True

    def save(self) -> None:
        """Write the file (whole or not at all) when something was added since it was loaded."""
        if not self.dirty:
            return
        if self._prints:
            spans = np.array(list(self._prints), dtype=np.int64).reshape(-1, 2)
            embeddings = np.stack(list(self._prints.values())).astype(np.float32)
        else:
            spans = np.zeros((0, 2), dtype=np.int64)
            embeddings = np.zeros((0, 0), dtype=np.float32)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with tmp.open("wb") as handle:
                np.savez(handle, meta_json=np.array(json.dumps(self.meta, ensure_ascii=False)), spans=spans,
                         embeddings=embeddings)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        self.dirty = False

    def get_or_compute(self, spans: Sequence[tuple[int, int]],
                       compute_batch: Callable[[list[tuple[int, int]]], np.ndarray],
                       ) -> dict[tuple[int, int], np.ndarray]:
        """Prints of ``spans``: the saved ones, the others from ``compute_batch(missing)`` (rows in the order of
        ``missing``; not called when nothing is missing), which are kept and saved. A computed row that is not a usable
        vector is left out of the result. Every returned print has one width: when the computed prints are of another
        width than the saved ones (the weights changed under the same key), the saved ones are dropped and computed
        again in a second call."""
        keys = list(dict.fromkeys((int(s), int(e)) for s, e in spans))
        missing = [key for key in keys if key not in self._prints]
        cached = len(keys) - len(missing)
        if missing:
            dim_before = self._dim
            self._put_rows(missing, compute_batch(list(missing)))
            if dim_before is not None and self._dim != dim_before:
                again = [key for key in keys if key not in self._prints]
                if again:
                    log.info("line prints (%s): %d saved prints of the old width computed again", self.meta["model"],
                             len(again))
                    self._put_rows(again, compute_batch(list(again)))
                cached = 0
            self.save()
        out = {key: self._prints[key].copy() for key in keys if key in self._prints}
        log.info("line prints (%s): %d of %d from the cache", self.meta["model"], cached, len(keys))
        return out

    def _put_rows(self, keys: list[tuple[int, int]], rows: np.ndarray) -> None:
        if len(rows) != len(keys):
            raise ValueError(f"compute_batch returned {len(rows)} prints for {len(keys)} spans")
        for key, row in zip(keys, rows):
            self.put(key[0], key[1], np.asarray(row))
