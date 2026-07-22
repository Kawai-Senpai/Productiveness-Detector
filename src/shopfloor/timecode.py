"""Recording-time helpers — pure stdlib, safe to import anywhere.

Kept free of GUI/torch imports so headless paths (report rendering, rebuilds)
can parse a clip's wall-clock start without pulling in PySide6.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path


def parse_start_datetime(video_path: str) -> datetime | None:
    """Extract the recording start wall-clock from the filename, if present.

    Camera exports like ``kul_ch38_20260717150232_20260717161531.mp4`` encode
    the start time as ``YYYYMMDDHHMMSS`` (2026-07-17 15:02:32). Returns None if
    no such 14-digit stamp is found.
    """
    stamps = re.findall(r"(\d{14})", Path(video_path).stem)
    if not stamps:
        return None
    try:
        return datetime.strptime(stamps[0], "%Y%m%d%H%M%S")
    except ValueError:
        return None
