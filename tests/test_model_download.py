"""Model download helper: no network needed (local file:// URLs)."""

from __future__ import annotations

from pathlib import Path

import pytest

import hand_tracking.detection.hand_detector as hand_detector
import hand_tracking.model_download as md
from hand_tracking import ModelNotFoundError, resolve_model_path

MODEL = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"


def test_source_checkout_detected_and_default_destination():
    root = md.source_checkout_root()
    assert root is not None and (root / "pyproject.toml").is_file()
    assert md.default_model_destination() == root / "models" / "hand_landmarker.task"


def test_outside_checkout_defaults_to_current_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(md, "source_checkout_root", lambda: None)
    monkeypatch.chdir(tmp_path)
    assert md.default_model_destination() == tmp_path / "models" / "hand_landmarker.task"


@pytest.mark.skipif(not MODEL.exists(), reason="model not downloaded")
def test_verified_existing_file_is_not_downloaded_again(tmp_path):
    target = tmp_path / "m.task"
    target.write_bytes(MODEL.read_bytes())
    # an unusable URL proves no download is attempted
    assert md.download_model(target, url="file:///definitely/missing") == target


@pytest.mark.skipif(not MODEL.exists(), reason="model not downloaded")
def test_download_from_local_url_verifies_checksum(tmp_path):
    target = tmp_path / "sub" / "m.task"
    assert md.download_model(target, url=MODEL.as_uri()) == target
    assert md.sha256_of(target) == md.EXPECTED_SHA256


def test_bad_download_never_replaces_or_leaves_files(tmp_path):
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"not a model")
    target = tmp_path / "out" / "m.task"
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        md.download_model(target, url=bad.as_uri())
    assert not target.exists()
    assert list(target.parent.glob("*")) == []  # temporary file removed


def test_lookup_outside_checkout_skips_project_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(hand_detector, "source_checkout_root", lambda: None)
    monkeypatch.delenv("HAND_TRACKING_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ModelNotFoundError) as info:
        resolve_model_path()
    assert str(tmp_path / "models") in str(info.value) and "hand_tracking.model_download" in str(info.value)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "hand_landmarker.task").write_bytes(b"x")
    assert resolve_model_path() == (tmp_path / "models" / "hand_landmarker.task").resolve()
