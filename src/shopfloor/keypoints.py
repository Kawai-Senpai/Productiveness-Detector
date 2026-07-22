"""COCO-17 keypoint helpers used by the pose-rule engine.

Ultralytics pose models return 17 keypoints per person in COCO order, each as
(x, y, confidence). All geometric measures here are **normalised by torso
size** (shoulder-to-hip distance) so thresholds are roughly scale-invariant
across near and far workers, and every helper degrades gracefully to ``None``
when the keypoints it needs are low-confidence or missing.
"""

from __future__ import annotations

import math

import numpy as np

# COCO-17 index names.
NOSE = 0
L_EYE, R_EYE = 1, 2
L_EAR, R_EAR = 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

KP_NAMES = {
    NOSE: "nose", L_EYE: "left_eye", R_EYE: "right_eye", L_EAR: "left_ear",
    R_EAR: "right_ear", L_SHOULDER: "left_shoulder", R_SHOULDER: "right_shoulder",
    L_ELBOW: "left_elbow", R_ELBOW: "right_elbow", L_WRIST: "left_wrist",
    R_WRIST: "right_wrist", L_HIP: "left_hip", R_HIP: "right_hip",
    L_KNEE: "left_knee", R_KNEE: "right_knee", L_ANKLE: "left_ankle",
    R_ANKLE: "right_ankle",
}
NAME_TO_KP = {v: k for k, v in KP_NAMES.items()}

# Skeleton bones for drawing (pairs of keypoint indices).
SKELETON = [
    (L_SHOULDER, R_SHOULDER), (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST), (L_SHOULDER, L_HIP),
    (R_SHOULDER, R_HIP), (L_HIP, R_HIP), (L_HIP, L_KNEE), (L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE), (R_KNEE, R_ANKLE), (NOSE, L_EYE), (NOSE, R_EYE),
    (L_EYE, L_EAR), (R_EYE, R_EAR), (NOSE, L_SHOULDER), (NOSE, R_SHOULDER),
]


class Keypoints:
    """Wraps one person's (17,3) keypoint array with convenient measures."""

    def __init__(self, kp: np.ndarray, conf_thresh: float = 0.3):
        self.kp = np.asarray(kp, dtype=float).reshape(17, 3)
        self.conf_thresh = conf_thresh

    def pt(self, idx: int) -> np.ndarray | None:
        """(x, y) of a keypoint, or None if below confidence."""
        x, y, c = self.kp[idx]
        return np.array([x, y]) if c >= self.conf_thresh else None

    def visible(self, idx: int) -> bool:
        return self.kp[idx, 2] >= self.conf_thresh

    def _mid(self, a: int, b: int) -> np.ndarray | None:
        pa, pb = self.pt(a), self.pt(b)
        if pa is None and pb is None:
            return None
        if pa is None:
            return pb
        if pb is None:
            return pa
        return (pa + pb) / 2.0

    def torso_size(self) -> float | None:
        """Shoulder-centre to hip-centre distance; the normalising unit."""
        sh = self._mid(L_SHOULDER, R_SHOULDER)
        hp = self._mid(L_HIP, R_HIP)
        if sh is None or hp is None:
            return None
        d = float(np.linalg.norm(sh - hp))
        return d if d > 1.0 else None

    def head_point(self) -> np.ndarray | None:
        """Best available head anchor: nose, else eye/ear midpoint."""
        for idx in (NOSE,):
            p = self.pt(idx)
            if p is not None:
                return p
        p = self._mid(L_EAR, R_EAR)
        if p is not None:
            return p
        return self._mid(L_EYE, R_EYE)

    # ---- normalised measures (unit = torso size) --------------------
    def norm_distance(self, a: int, b: int) -> float | None:
        pa, pb = self.pt(a), self.pt(b)
        ts = self.torso_size()
        if pa is None or pb is None or ts is None:
            return None
        return float(np.linalg.norm(pa - pb)) / ts

    def wrist_to_head(self, side: str) -> float | None:
        wrist = self.pt(L_WRIST if side == "left" else R_WRIST)
        head = self.head_point()
        ts = self.torso_size()
        if wrist is None or head is None or ts is None:
            return None
        return float(np.linalg.norm(wrist - head)) / ts

    def wrist_to_ear(self, side: str) -> float | None:
        wrist = self.pt(L_WRIST if side == "left" else R_WRIST)
        ear = self.pt(L_EAR if side == "left" else R_EAR)
        ts = self.torso_size()
        if wrist is None or ear is None or ts is None:
            return None
        return float(np.linalg.norm(wrist - ear)) / ts

    def joint_angle(self, a: int, b: int, c: int) -> float | None:
        """Angle at joint b (degrees) formed by a-b-c. E.g. knee angle."""
        pa, pb, pc = self.pt(a), self.pt(b), self.pt(c)
        if pa is None or pb is None or pc is None:
            return None
        v1, v2 = pa - pb, pc - pb
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return None
        cosang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        return math.degrees(math.acos(cosang))

    def knee_angle(self, side: str) -> float | None:
        if side == "left":
            return self.joint_angle(L_HIP, L_KNEE, L_ANKLE)
        return self.joint_angle(R_HIP, R_KNEE, R_ANKLE)

    def elbow_angle(self, side: str) -> float | None:
        if side == "left":
            return self.joint_angle(L_SHOULDER, L_ELBOW, L_WRIST)
        return self.joint_angle(R_SHOULDER, R_ELBOW, R_WRIST)

    def hip_height_ratio(self) -> float | None:
        """Vertical hip-above-ankle distance / torso size. Low => crouching."""
        hp = self._mid(L_HIP, R_HIP)
        ank = self._mid(L_ANKLE, R_ANKLE)
        ts = self.torso_size()
        if hp is None or ank is None or ts is None:
            return None
        return float(abs(ank[1] - hp[1])) / ts

    def torso_lean(self) -> float | None:
        """Angle of the shoulder→hip axis away from vertical, in degrees.

        ~0 standing upright, ~90 with the torso horizontal. This is what
        separates bending over at the waist (large lean, knees fairly straight)
        from squatting (small lean, knees bent)."""
        import math
        sh = self._mid(L_SHOULDER, R_SHOULDER)
        hp = self._mid(L_HIP, R_HIP)
        if sh is None or hp is None:
            return None
        dx, dy = float(hp[0] - sh[0]), float(hp[1] - sh[1])
        if dx == 0.0 and dy == 0.0:
            return None
        # angle from the vertical axis; abs so left/right lean read the same
        return float(abs(math.degrees(math.atan2(abs(dx), abs(dy)))))

    def wrist_above_shoulder(self, side: str) -> bool | None:
        wrist = self.pt(L_WRIST if side == "left" else R_WRIST)
        sh = self.pt(L_SHOULDER if side == "left" else R_SHOULDER)
        if wrist is None or sh is None:
            return None
        return bool(wrist[1] < sh[1])  # smaller y = higher in image
