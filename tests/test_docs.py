"""Documentation and examples stay correct: generated reference up to date, examples run."""

from __future__ import annotations

import csv
import importlib.util
import py_compile
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "hand_landmarker.task"


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_api_reference_is_up_to_date():
    generator = load(ROOT / "scripts" / "generate_api_reference.py")
    current = (ROOT / "docs" / "api_reference.md").read_text()
    assert current == generator.generate(), "run: .venv/bin/python scripts/generate_api_reference.py"


@pytest.mark.parametrize("path", sorted((ROOT / "examples").glob("*.py")), ids=lambda p: p.name)
def test_examples_compile(path):
    py_compile.compile(str(path), doraise=True)


def test_example_04_geometry_only(tmp_path):
    example = load(ROOT / "examples" / "04_geometry_only.py")
    assert example.main(["--output", str(tmp_path)]) == 0
    names = sorted(p.name for p in tmp_path.glob("*.png"))
    assert names == ["geometry_cutout.png", "geometry_input.png", "geometry_mask.png", "geometry_perspective.png"]
    cutout = cv2.imread(str(tmp_path / "geometry_cutout.png"), cv2.IMREAD_UNCHANGED)
    assert cutout.shape[2] == 4 and (cutout[..., 3] == 0).any() and (cutout[..., 3] == 255).any()


@pytest.mark.skipif(not MODEL.exists(), reason="model not downloaded")
def test_example_02_video_to_csv(tmp_path):
    video = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    if not writer.isOpened():
        pytest.skip("no mp4 encoder available")
    for i in range(12):
        writer.write(np.full((240, 320, 3), 40 + i, np.uint8))
    writer.release()
    example = load(ROOT / "examples" / "02_process_video_file.py")
    out_csv, out_video = tmp_path / "out.csv", tmp_path / "annotated.mp4"
    assert example.main([str(video), "--csv", str(out_csv), "--annotated", str(out_video)]) == 0
    rows = list(csv.reader(out_csv.open()))
    assert len(rows) == 13 and len(rows[0]) == 3 + 20
    assert rows[1][2] == "NO_HANDS" and rows[2][1] == "33"   # video clock: frame 1 = 33 ms
    assert out_video.exists() and out_video.stat().st_size > 0


def test_example_02_reports_unreadable_video(tmp_path, capsys):
    example = load(ROOT / "examples" / "02_process_video_file.py")
    assert example.main([str(tmp_path / "missing.mp4")]) == 1
    assert "Could not open" in capsys.readouterr().out
