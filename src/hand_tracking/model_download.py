"""Download the MediaPipe hand landmark model and verify its SHA-256.

Usable from any project that installed this package:

    python -m hand_tracking.model_download                 # into the default folder (see below)
    python -m hand_tracking.model_download --output path/to/hand_landmarker.task
    python -m hand_tracking.model_download --force         # download again

or from Python::

    from hand_tracking.model_download import download_model
    path = download_model()

Default destination: ``models/hand_landmarker.task`` inside this project's
folder when running from the source checkout, otherwise ``./models/`` in the
current folder — both are places the engine searches automatically.

If the file already exists with the expected checksum, nothing is downloaded.
The download goes to a temporary file first and is moved into place only after
the checksum matches, so a broken download never replaces a good model.
Does not import MediaPipe.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import ssl
import sys
import tempfile
import urllib.request
from pathlib import Path

from hand_tracking.core.configuration import MODEL_FILENAME

MODEL_URL = "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task"
EXPECTED_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
EXPECTED_SIZE = 7_819_105

_SOURCE_ROOT = Path(__file__).resolve().parents[2]  # <project>/ when running from the source checkout


def source_checkout_root() -> Path | None:
    """This project's folder if the package runs from its source checkout, else ``None``."""
    return _SOURCE_ROOT if (_SOURCE_ROOT / "pyproject.toml").is_file() and (_SOURCE_ROOT / "src").is_dir() else None


def default_model_destination() -> Path:
    root = source_checkout_root()
    return (root if root is not None else Path.cwd()) / "models" / MODEL_FILENAME


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ssl_context() -> ssl.SSLContext:
    # python.org builds on macOS may lack system root certificates; certifi
    # (installed with MediaPipe) provides them.
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _download(url: str, destination: Path, show_progress: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=destination.parent, suffix=".part")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, context=_ssl_context(), timeout=60) as response:
            total = int(response.headers.get("Content-Length", 0)) or EXPECTED_SIZE
            received = 0
            while chunk := response.read(1 << 16):
                out.write(chunk)
                received += len(chunk)
                if show_progress:
                    print(f"\r  {received / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        if show_progress:
            print()
        actual = sha256_of(tmp_path)
        if actual != EXPECTED_SHA256:
            raise RuntimeError(f"checksum mismatch: expected {EXPECTED_SHA256}, got {actual}")
        tmp_path.replace(destination)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def download_model(output: str | os.PathLike[str] | None = None, *, force: bool = False,
                   show_progress: bool = False, url: str = MODEL_URL) -> Path:
    """Make sure a verified model file exists at ``output`` and return its path.

    Raises ``RuntimeError`` on a checksum mismatch and ``OSError`` (e.g.
    ``urllib.error.URLError``) on network problems.
    """
    destination = Path(output) if output is not None else default_model_destination()
    if destination.is_file() and not force and sha256_of(destination) == EXPECTED_SHA256:
        return destination
    _download(url, destination, show_progress)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the hand landmark model")
    parser.add_argument("--output", type=Path, default=None,
                        help=f"file to write (default: {default_model_destination()})")
    parser.add_argument("--force", action="store_true", help="download even if a valid file exists")
    args = parser.parse_args(argv)
    output: Path = args.output or default_model_destination()

    if output.is_file() and not args.force:
        if sha256_of(output) == EXPECTED_SHA256:
            print(f"Model already present and verified: {output}")
            return 0
        print(f"Existing file has the wrong checksum, downloading again: {output}")

    print(f"Downloading {MODEL_URL}")
    try:
        download_model(output, force=True, show_progress=True)
    except Exception as error:  # report any network or checksum failure plainly
        print(f"DOWNLOAD FAILED: {error}")
        return 1
    print(f"Saved and verified (SHA-256 {EXPECTED_SHA256[:12]}...): {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
