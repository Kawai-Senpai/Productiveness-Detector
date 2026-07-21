"""Geometry helpers: floor perspective mapping, trajectory metrics, grouping."""

from __future__ import annotations

import cv2
import numpy as np

from .profile import FloorTransform


def build_floor_matrix(floor: FloorTransform) -> np.ndarray | None:
    """Return the 3x3 perspective matrix, or None if the transform is unusable."""
    if not floor.enabled:
        return None
    if len(floor.src_points) != 4 or len(floor.dst_points) != 4:
        return None
    src = np.asarray(floor.src_points, dtype=np.float32)
    dst = np.asarray(floor.dst_points, dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def to_floor(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Map (N,2) image points to (N,2) floor-metre points."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    mapped = cv2.perspectiveTransform(pts, matrix)
    return mapped.reshape(-1, 2)


def foot_point(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    """Bottom-centre of a box approximates the person's floor position."""
    return ((x1 + x2) / 2.0, y2)


def trajectory_metrics(points: np.ndarray) -> dict[str, float]:
    """Path length, net displacement and efficiency for a sequence of points.

    Efficiency ~1.0 => travelling to a destination; ~0.0 => milling about
    and ending near the start. Points may be in pixels or metres; callers
    decide which and pick thresholds accordingly.
    """
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return {"path_length": 0.0, "net_displacement": 0.0, "efficiency": 0.0}
    steps = np.diff(pts, axis=0)
    step_d = np.linalg.norm(steps, axis=1)
    path_length = float(step_d.sum())
    net = float(np.linalg.norm(pts[-1] - pts[0]))
    eff = net / path_length if path_length > 0 else 0.0
    return {"path_length": path_length, "net_displacement": net, "efficiency": eff}
