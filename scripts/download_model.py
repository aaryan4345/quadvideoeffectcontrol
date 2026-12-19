"""Download the MediaPipe hand landmark model and verify its SHA-256.

Thin wrapper kept for convenience; the logic lives in the package so other
projects can use it too (``python -m hand_tracking.model_download``).

Run from the project folder:
    .venv/bin/python scripts/download_model.py            # into models/
    .venv/bin/python scripts/download_model.py --force    # download again
    .venv/bin/python scripts/download_model.py --output /some/path/hand_landmarker.task
"""

from __future__ import annotations

import sys

from hand_tracking.model_download import main

if __name__ == "__main__":
    sys.exit(main())
