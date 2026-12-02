from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from stt.line_prints import LinePrintCache, cache_model_key, cache_path


def _audio(folder: Path) -> Path:
    path = folder / "audio.wav"
    path.write_bytes(b"RIFF....")
    return path


def _open(folder: Path, **kwargs: object) -> LinePrintCache:
    options: dict = {"audio_path": folder / "audio.wav", "offset_ms": 0.0, "model_sha256": "abc"}
    options.update(kwargs)
    return LinePrintCache.open(folder, "gender.resnet293-ft", **options)


def test_cache_model_key_is_a_safe_file_name() -> None:
    assert cache_model_key("gender.resnet293-ft") == "gender.resnet293-ft"
    assert cache_model_key("a/b c:d") == "a_b_c_d"


def test_put_save_and_reload(tmp_path: Path) -> None:
    _audio(tmp_path)
    cache = _open(tmp_path)
    cache.put(1000, 2500, np.array([3.0, 4.0]))
    cache.save()
    assert cache_path(tmp_path, "gender.resnet293-ft").exists()
    with np.load(cache_path(tmp_path, "gender.resnet293-ft"), allow_pickle=False) as data:  # plain arrays only
        assert data["spans"].dtype == np.int64 and data["spans"].shape == (1, 2)
        assert data["embeddings"].dtype == np.float32
    again = _open(tmp_path)
    assert np.allclose(again.get(1000, 2500), [0.6, 0.8]) and again.get(1000, 2600) is None
    assert not again.dirty


def test_get_or_compute_hits_by_time_after_renumbering(tmp_path: Path) -> None:
    _audio(tmp_path)
    calls: list[list[tuple[int, int]]] = []

    def compute(missing: list[tuple[int, int]]) -> np.ndarray:
        calls.append(list(missing))
        return np.array([[float(s), float(e)] for s, e in missing])

    first = _open(tmp_path).get_or_compute([(0, 1000), (2000, 3000)], compute)
    assert len(first) == 2 and calls == [[(0, 1000), (2000, 3000)]]
    # the same lines under new numbers plus one new line: only the new one is embedded
    second = _open(tmp_path).get_or_compute([(2000, 3000), (0, 1000), (5000, 6000)], compute)
    assert calls[1] == [(5000, 6000)] and len(second) == 3
    assert np.allclose(second[(2000, 3000)], first[(2000, 3000)])
    _open(tmp_path).get_or_compute([(0, 1000)], compute)
    assert len(calls) == 2  # everything cached: compute is not called


@pytest.mark.parametrize("change", ["mtime", "offset", "sha", "max_s"])
def test_invalidated_by_other_audio_offset_weights_or_settings(tmp_path: Path, change: str) -> None:
    audio = _audio(tmp_path)
    cache = _open(tmp_path)
    cache.put(0, 1000, np.ones(4))
    cache.save()
    kwargs: dict = {}
    if change == "mtime":
        stat = audio.stat()
        os.utime(audio, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    elif change == "offset":
        kwargs["offset_ms"] = 1500.0
    elif change == "sha":
        kwargs["model_sha256"] = "other"
    else:
        kwargs["max_s"] = 8.0
    assert _open(tmp_path, **kwargs).get(0, 1000) is None
    assert _open(tmp_path, offset_ms=0.4).get(0, 1000) is not None or change != "offset"  # < 1 ms is the same


def test_corrupt_file_is_ignored(tmp_path: Path) -> None:
    _audio(tmp_path)
    cache_path(tmp_path, "gender.resnet293-ft").write_bytes(b"not an npz")
    cache = _open(tmp_path)
    assert len(cache) == 0
    cache.put(0, 1000, np.ones(3))
    cache.save()
    assert _open(tmp_path).get(0, 1000) is not None


def test_unusable_vectors_are_ignored(tmp_path: Path) -> None:
    cache = _open(tmp_path)
    cache.put(0, 1000, np.array([np.nan, 1.0]))
    cache.put(0, 2000, np.zeros(2))
    cache.put(0, 3000, np.array([np.inf, 0.0]))
    assert len(cache) == 0 and not cache.dirty
    cache.save()
    assert not cache_path(tmp_path, "gender.resnet293-ft").exists()
    result = cache.get_or_compute([(0, 1000), (0, 2000)], lambda missing: np.array([[np.nan, 1.0], [1.0, 0.0]]))
    assert list(result) == [(0, 2000)]  # the NaN row is not returned or kept


def test_bucket_s_invalidates_the_cache(tmp_path: Path) -> None:
    _audio(tmp_path)
    cache = _open(tmp_path, bucket_s=0.25)
    cache.put(0, 1000, np.ones(4))
    cache.save()
    assert _open(tmp_path, bucket_s=0.25).get(0, 1000) is not None
    assert _open(tmp_path, bucket_s=0.5).get(0, 1000) is None
    assert _open(tmp_path).get(0, 1000) is None  # made with a bucket length, asked without one


@pytest.mark.parametrize("field", ["offset_ms", "max_s", "min_s", "bucket_s"])
def test_nan_settings_never_match(tmp_path: Path, field: str) -> None:
    _audio(tmp_path)
    cache = _open(tmp_path, bucket_s=0.25)
    cache.put(0, 1000, np.ones(4))
    cache.save()
    settings = {"bucket_s": 0.25, field: float("nan")}
    nan = _open(tmp_path, **settings)
    assert nan.get(0, 1000) is None
    # a file saved with NaN settings is not reused by the same NaN settings either
    nan.put(0, 1000, np.ones(4))
    nan.save()
    assert _open(tmp_path, **settings).get(0, 1000) is None


def test_get_or_compute_returns_one_width_when_the_weights_change(tmp_path: Path) -> None:
    _audio(tmp_path)
    _open(tmp_path).get_or_compute([(0, 1000), (2000, 3000)], lambda missing: np.ones((len(missing), 4)))
    calls: list[list[tuple[int, int]]] = []

    def wider(missing: list[tuple[int, int]]) -> np.ndarray:
        calls.append(list(missing))
        return np.ones((len(missing), 8))

    cache = _open(tmp_path)
    out = cache.get_or_compute([(0, 1000), (2000, 3000), (5000, 6000)], wider)
    assert {v.shape[0] for v in out.values()} == {8} and len(out) == 3
    assert calls == [[(5000, 6000)], [(0, 1000), (2000, 3000)]]  # the old-width prints are computed again
    again = _open(tmp_path)
    assert len(again) == 3 and again.get(0, 1000).shape == (8,)


def test_put_of_another_width_drops_the_old_prints(tmp_path: Path) -> None:
    cache = _open(tmp_path)
    cache.put(0, 1000, np.ones(4))
    cache.put(0, 2000, np.ones(3))
    assert len(cache) == 1 and cache.get(0, 1000) is None and cache.get(0, 2000).shape == (3,)
