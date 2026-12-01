"""Video encoding shared by the desktop and CLI report workflows."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path

import cv2


def open_writer(path: Path, fps: float, w: int, h: int):
    """Open a VideoWriter the report's <video> tag can actually play, returning
    ``(writer, actual_path)`` — the extension may change to match the codec that
    opened.

    On many Windows OpenCV builds ``avc1`` (H.264) routes through Cisco's
    OpenH264 DLL; when that DLL is absent the writer fails to initialise and
    FFMPEG dumps a loud error. We suppress that log, then fall back to VP9 in a
    ``.webm`` container — VP9 ships with OpenCV's FFMPEG and every modern
    browser decodes it, so the embedded player still works without OpenH264.
    ``mp4v`` is the last resort: it always opens, but Chrome/Firefox won't play
    it, so it's only used if nothing browser-friendly is available.
    """
    # (fourcc, extension) in order of preference. First that opens wins.
    # VP8 before VP9: it's the most universally present encoder in OpenCV's
    # bundled FFMPEG, and every browser that plays VP9 also plays VP8.
    candidates = [("avc1", ".mp4"), ("VP80", ".webm"),
                  ("vp09", ".webm"), ("mp4v", ".mp4")]
    for tag, ext in candidates:
        target = path.with_suffix(ext)
        # Silence FFMPEG's stderr while probing so a missing OpenH264 DLL does
        # not print a scary (and here, expected) error for a codec we skip past.
        with _suppress_stderr():
            writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*tag),
                                     fps, (w, h))
            opened = writer.isOpened()
        if opened:
            return writer, target
        writer.release()
    return None, path


@contextmanager
def _suppress_stderr():
    """Redirect the C-level stderr (fd 2) around a block, so native FFMPEG /
    OpenH264 logs don't leak to the console. Restores it afterwards."""
    try:
        stderr_fd = sys.stderr.fileno()
    except (AttributeError, ValueError, OSError):
        yield                      # no real fd (e.g. captured) — nothing to do
        return
    saved = os.dup(stderr_fd)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, stderr_fd)
        yield
    finally:
        os.dup2(saved, stderr_fd)
        os.close(devnull)
        os.close(saved)
