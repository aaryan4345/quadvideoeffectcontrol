"""Generate docs/api_reference.md from the code itself (signatures, fields, docstrings).

Because the reference is produced from the installed package, it cannot describe
an API that does not exist. ``tests/test_docs.py`` fails if the file is out of date.

    .venv/bin/python scripts/generate_api_reference.py          # write the file
    .venv/bin/python scripts/generate_api_reference.py --check  # exit 1 if out of date
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import inspect
import re
import sys
from pathlib import Path

import hand_tracking
from hand_tracking import model_download

OUTPUT = Path(__file__).resolve().parent.parent / "docs" / "api_reference.md"

SECTIONS: list[tuple[str, str, list[str]]] = [
    ("Engine", "The main entry point: one call per frame.",
     ["HandTrackingEngine", "EngineConfig", "FrameResult", "Timings"]),
    ("Configuration", "All settings objects are frozen and validated on creation "
     "(invalid values raise `ConfigurationError`). Change one with `dataclasses.replace`.",
     ["DetectionConfig", "SmoothingConfig", "QuadrilateralConfig", "SelectionConfig", "CameraConfig", "RenderConfig"]),
    ("Hands and fingertips", "", ["Hand", "Landmark", "Fingertip", "FingertipId", "HandSide", "Finger",
                                  "LandmarkName", "PointStatus"]),
    ("Tracking state", "", ["TrackingState", "TrackingStatus", "evaluate_status"]),
    ("Quadrilateral and selection", "Usable on their own with any four points and any image.",
     ["Quadrilateral", "QuadIssue", "Selection", "build_quadrilateral", "order_vertices", "create_mask",
      "extract_region", "make_selection", "warp_to_rectangle", "perspective_matrix", "map_points"]),
    ("Camera", "", ["CameraManager", "CameraFrame", "CameraInfo", "list_cameras"]),
    ("Drawing", "Optional; never draws on the input frame.", ["Renderer", "RenderConfig"]),
    ("Video effects", "Restyle any BGR image; `RenderConfig(effect=...)` applies one inside the quadrilateral.",
     ["apply_effect", "effect_names", "effect_label"]),
    ("Coordinates", "Pixel coordinates have their origin at the top-left; `x_px = x_norm * width`.",
     ["normalized_to_pixel", "pixel_to_normalized", "mirror_normalized", "mirror_pixel", "is_in_frame"]),
    ("Lower-level building blocks", "The engine combines these; use them for custom pipelines.",
     ["MediaPipeHandDetector", "HandDetector", "RawDetection", "resolve_model_path", "LandmarkProcessor",
      "HandAssignment", "HandTracker", "TrackerOutput", "extract_fingertips", "select_points"]),
    ("Errors", "Normal tracking events (lost hand, invalid quadrilateral) are never exceptions; "
     "they are reported in `FrameResult.status`.",
     ["HandTrackingError", "ConfigurationError", "ModelNotFoundError", "InvalidFrameError", "EngineNotStartedError",
      "CameraError", "CameraOpenError", "CameraDisconnectedError"]),
]
EXTRA_MODULE_FUNCTIONS = [("hand_tracking.model_download", model_download, ["download_model"])]


SECTION_HEADERS = ("Args:", "Attributes:", "Returns:", "Raises:", "Example::", "Examples::")


def clean_doc(obj) -> str:
    """Docstring as Markdown: ``code`` -> `code`, Google-style sections -> bullet lists."""
    doc = (inspect.getdoc(obj) or "").strip()
    out: list[str] = []
    section = None
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped in SECTION_HEADERS:
            section = stripped
            out += ["", f"**{stripped.rstrip(':')}**", ""]
            if section.startswith("Example"):
                out.append("@@FENCE@@python")
            continue
        if section and section.startswith("Example"):
            if line and not line.startswith("    "):
                out += ["@@FENCE@@", ""]
                section = None
                out.append(stripped)
            else:
                out.append(line[4:])
            continue
        if section and line.startswith("    ") and not line.startswith("        "):
            out.append(f"- {stripped}")
        elif section and line.startswith("        "):
            out[-1] += " " + stripped
        else:
            section = None if not line.startswith("    ") else section
            out.append(line)
    if section and section.startswith("Example"):
        out.append("@@FENCE@@")
    text = "\n".join(out)
    text = re.sub(r"``([^`]+)``", r"`\1`", text).replace("@@FENCE@@", "```")
    return text.strip()


def format_annotation(text: str) -> str:
    text = re.sub(r"\bhand_tracking\.[\w.]+\.(\w+)", r"\1", text)
    text = re.sub(r"<function (\w+) at 0x[0-9a-f]+>", r"\1", text)  # no memory addresses
    return text.replace("'", "").replace('"', "")


def cell(text: str) -> str:
    return text.replace("|", "\\|")


def signature_of(obj, name: str) -> str:
    try:
        sig = str(inspect.signature(obj))
    except (TypeError, ValueError):
        return name
    return format_annotation(f"{name}{sig}")


def describe_dataclass(cls) -> list[str]:
    lines = ["| Field | Type | Default |", "|---|---|---|"]
    for f in dataclasses.fields(cls):
        if f.default is not dataclasses.MISSING:
            default = repr(f.default)
        elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            try:
                default = repr(f.default_factory())  # type: ignore[misc]
            except Exception:
                default = "(computed)"
            if len(default) > 60:
                default = f"`{type(f.default_factory()).__name__}()`"  # type: ignore[misc]
            else:
                default = f"`{default}`"
            lines.append(f"| `{f.name}` | `{cell(format_annotation(str(f.type)))}` | {cell(default)} |")
            continue
        else:
            default = "required"
            lines.append(f"| `{f.name}` | `{cell(format_annotation(str(f.type)))}` | {cell(default)} |")
            continue
        lines.append(f"| `{f.name}` | `{cell(format_annotation(str(f.type)))}` | `{cell(default)}` |")
    return lines


def public_members(cls) -> list[tuple[str, object]]:
    members = []
    for attr, value in cls.__dict__.items():
        if attr.startswith("_") and attr not in ("__enter__",):
            continue
        if isinstance(value, property) or inspect.isfunction(value) or isinstance(value, (staticmethod, classmethod)):
            members.append((attr, value))
    return members


def describe(name: str, obj) -> list[str]:
    out = [f"### `{name}`", ""]
    if inspect.isclass(obj) and issubclass(obj, enum.Enum):
        out += [clean_doc(obj), "", "Members: " + ", ".join(f"`{m.name}`" for m in obj), ""]
        return out
    if inspect.isclass(obj) and issubclass(obj, BaseException):
        bases = ", ".join(b.__name__ for b in obj.__bases__)
        out += [f"Subclass of `{bases}`.", "", clean_doc(obj), ""]
        return out
    if inspect.isclass(obj):
        if dataclasses.is_dataclass(obj):
            out += [clean_doc(obj), ""] + describe_dataclass(obj) + [""]
        else:
            out += ["```python", signature_of(obj, name), "```", "", clean_doc(obj), ""]
        members = public_members(obj)
        if members:
            out.append("**Members**")
            out.append("")
            for attr, value in members:
                if isinstance(value, property):
                    first = (clean_doc(value).splitlines() or [""])[0]
                    out.append(f"- `{attr}` (property){' — ' + first if first else ''}")
                else:
                    func = value.__func__ if isinstance(value, (staticmethod, classmethod)) else value
                    sig = signature_of(func, attr).replace("(self, ", "(").replace("(self)", "()")
                    first = (clean_doc(func).splitlines() or [""])[0]
                    out.append(f"- `{sig}`{' — ' + first if first else ''}")
            out.append("")
        return out
    out += ["```python", signature_of(obj, name), "```", "", clean_doc(obj), ""]
    return out


def generate() -> str:
    documented = {n for _, _, names in SECTIONS for n in names}
    public = set(hand_tracking.__all__)
    missing = public - documented
    unknown = documented - public
    if missing or unknown:
        raise SystemExit(f"API reference sections out of sync: undocumented {sorted(missing)}, "
                         f"not public {sorted(unknown)}")
    lines = [
        "# API reference",
        "",
        f"`hand_tracking` version {hand_tracking.__version__}. **Generated from the code** by "
        "`scripts/generate_api_reference.py` — do not edit by hand.",
        "",
        "Everything below is importable directly: `from hand_tracking import HandTrackingEngine`.",
        "For a guided introduction see [integration_guide.md](integration_guide.md).",
        "",
        "## Contents",
        "",
    ]
    for title, _, _ in SECTIONS:
        anchor = re.sub(r"[^a-z0-9 -]", "", title.lower()).replace(" ", "-")
        lines.append(f"- [{title}](#{anchor})")
    lines.append("- [Model download](#model-download)")
    lines.append("")
    for title, intro, names in SECTIONS:
        lines += [f"## {title}", ""]
        if intro:
            lines += [intro, ""]
        for name in names:
            lines += describe(name, getattr(hand_tracking, name))
    lines += ["## Model download", ""]
    for module_name, module, names in EXTRA_MODULE_FUNCTIONS:
        lines += [f"Module `{module_name}` (command line: `python -m {module_name} --help`).", ""]
        for name in names:
            lines += describe(f"{module_name}.{name}", getattr(module, name))
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text).rstrip() + "\n"
    return text


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = generate()
    if args.check:
        current = OUTPUT.read_text() if OUTPUT.exists() else ""
        if current != text:
            print(f"{OUTPUT} is out of date; run scripts/generate_api_reference.py")
            return 1
        print("API reference is up to date.")
        return 0
    OUTPUT.write_text(text)
    print(f"Wrote {OUTPUT} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
