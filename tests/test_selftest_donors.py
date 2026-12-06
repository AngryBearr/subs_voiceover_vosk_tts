"""stt.selftest: the ESpeech donor check reads the library of the settings and explains how to fix a missing one."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from stt import donor_cast, selftest
from tests.test_donor_integration import make_library


@pytest.fixture(autouse=True)
def _no_local_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(donor_cast, "active_embedding_sha256", lambda *args, **kwargs: "")


def _settings(monkeypatch: pytest.MonkeyPatch, f5: dict[str, Any]) -> None:
    monkeypatch.setattr(selftest, "load_config", lambda path: {"voiceover": {"engines": {"f5": f5}}})


def test_check_title_names_no_fixed_folder() -> None:
    check = next(c for c in selftest.CHECKS if c.run is selftest._espeech_donors)
    assert check.name == "Доноры ESpeech" and check.required is False and check.full_only is False


def test_library_of_donors_dir_with_default_voices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = make_library(tmp_path / "custom" / "espeech_donors")
    _settings(monkeypatch, {"donors_dir": str(folder)})
    monkeypatch.setattr(donor_cast, "DEFAULT_DONORS_DIR", tmp_path / "absent")  # the default is never read
    detail = selftest._espeech_donors({})
    assert detail.startswith("6 голосов (3 жен., 3 муж.)")
    assert "f01_kimmi / m01_keith" in detail


def test_default_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = make_library(tmp_path / "models" / "espeech_donors")
    _settings(monkeypatch, {})
    monkeypatch.setattr(donor_cast, "DEFAULT_DONORS_DIR", folder)
    assert "6 голосов" in selftest._espeech_donors({})


def test_missing_manifest_explains_the_fix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _settings(monkeypatch, {"donors_dir": str(tmp_path / "nowhere")})
    with pytest.raises(RuntimeError) as error:
        selftest._espeech_donors({})
    text = str(error.value)
    assert "donors_manifest.json" in text and "link_shared.sh" in text and "stt.donor_build" in text
    assert "teratts" in text and "--basic" in text


def test_a_gender_without_donors_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = make_library(tmp_path / "lib")
    _settings(monkeypatch, {"donors_dir": str(folder)})
    monkeypatch.setattr(donor_cast.DonorLibrary, "by_gender", lambda self, gender: [])
    with pytest.raises(RuntimeError, match="link_shared.sh"):
        selftest._espeech_donors({})
