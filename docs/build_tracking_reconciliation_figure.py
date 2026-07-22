"""Generate a tracking figure from actual detector, tracker and pose output.

Run from the repository root:
    .venv\\Scripts\\python.exe docs\\build_tracking_reconciliation_figure.py

No coordinates are hand-authored: boxes/IDs come from the project's ByteTrack
path and the skeleton comes from the project's YOLO pose model.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np

from shopfloor.keypoints import SKELETON
from shopfloor.pipeline import Pipeline
from shopfloor.profile import new_profile

VIDEO = ROOT / "tests" / "input" / "kul_ch38_20260717150232_20260717161531.mp4"
OUTPUT = ROOT / "docs" / "generated" / "person-tracking-closeup.png"
SECONDS = (2097, 2099, 2101, 2103)
# A common crop around the continuously visible white-shirt/yellow-helmet
# worker. It deliberately excludes the earlier ID-switch candidate.
CROP = (900, 450, 1200, 1000)
SIZE = (310, 420)
NAVY, WHITE, CYAN, LIME, AMBER, MUTED = ((31, 38, 52), (245, 248, 250),
                                          (255, 220, 0), (55, 230, 135),
                                          (0, 185, 255), (190, 200, 213))


def text(img, value, origin, scale=.45, color=WHITE, thickness=1):
    cv2.putText(img, value, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)


def make_pipeline():
    p = new_profile(VIDEO, 18.0, 1920, 1080)
    # These are the locally available project weights.  The inference route is
    # otherwise the same one used by Pipeline.run().
    p.model_weights = "yolo26n.pt"
    p.phone_enabled = False
    p.pose.enabled = True
    p.pose.pose_weights = "yolo26n-pose.pt"
    p.thresholds.conf = .15
    p.thresholds.imgsz = p.thresholds.sub_imgsz = 960
    p.thresholds.tiled_detection = False
    p.thresholds.track_buffer = 180
    pipe = Pipeline(p)
    pipe._load_models()
    return pipe


def detections(pipe):
    cap = cv2.VideoCapture(str(VIDEO))
    results = []
    target_id = None
    for second in SECONDS:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(second * 18))
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read {second}s from {VIDEO}")
        boxes, ids = pipe._track_tiled(frame, tiled=False)
        poses = pipe._pose_pass(frame, ids, boxes, float(second))
        if target_id is None:
            # Choose the continuously visible white-shirt/yellow-helmet worker
            # (actual ID 2 in this run), not the nearby occluded candidate.
            centres = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
            target_id = ids[min(range(len(ids)), key=lambda i:
                           np.hypot(centres[i][0] - 1010, centres[i][1] - 680))]
        index = ids.index(target_id)
        results.append((second, frame, boxes[index], target_id,
                        poses.get(target_id, {}).get("keypoints")))
    cap.release()
    return results


def panel(second, frame, box, track_id, keypoints, prior_foot):
    x0, y0, x1, y1 = CROP
    crop = frame[y0:y1, x0:x1].copy()
    sx, sy = SIZE[0] / (x1 - x0), SIZE[1] / (y1 - y0)
    crop = cv2.resize(crop, SIZE)
    bx1, by1, bx2, by2 = box
    b = (round((bx1 - x0) * sx), round((by1 - y0) * sy),
         round((bx2 - x0) * sx), round((by2 - y0) * sy))
    cv2.rectangle(crop, b[:2], b[2:], CYAN, 2)
    cv2.rectangle(crop, (b[0], max(0, b[1] - 26)), (b[0] + 105, b[1] - 4), NAVY, -1)
    text(crop, f"ByteTrack ID {track_id}", (b[0] + 5, b[1] - 9), .37)
    foot = (round((bx1 + bx2) / 2 * sx - x0 * sx), round((by2 - y0) * sy))
    cv2.circle(crop, foot, 6, AMBER, -1, cv2.LINE_AA)
    if prior_foot is not None:
        cv2.arrowedLine(crop, prior_foot, foot, AMBER, 2, cv2.LINE_AA, tipLength=.25)
    visible = 0
    if keypoints is not None:
        pts = keypoints.copy()
        pts[:, 0] = (pts[:, 0] - x0) * sx
        pts[:, 1] = (pts[:, 1] - y0) * sy
        for a, bidx in SKELETON:
            if pts[a, 2] >= .3 and pts[bidx, 2] >= .3:
                cv2.line(crop, tuple(pts[a, :2].astype(int)), tuple(pts[bidx, :2].astype(int)), LIME, 2, cv2.LINE_AA)
        for px, py, confidence in pts:
            if confidence >= .3:
                visible += 1
                cv2.circle(crop, (round(px), round(py)), 4, LIME, -1, cv2.LINE_AA)
    text(crop, f"{second // 60:02d}:{second % 60:02d}", (12, SIZE[1] - 14), .48)
    return crop, foot, visible, round(by2 - by1)


def main():
    observations = detections(make_pipeline())
    canvas = np.full((615, 1350, 3), NAVY, dtype=np.uint8)
    text(canvas, "Actual detection, pose keypoints and ByteTrack association", (30, 42), .80, WHITE, 2)
    text(canvas, "Real frames at 35 minutes — no hand-positioned boxes or feature points", (31, 70), .45, MUTED)
    previous = None
    values = []
    for i, (second, frame, box, tid, kp) in enumerate(observations):
        image, previous, points, height = panel(second, frame, box, tid, kp, previous)
        x = 20 + 332 * i
        canvas[100:520, x:x + SIZE[0]] = image
        cv2.rectangle(canvas, (x, 100), (x + SIZE[0], 520), CYAN, 1)
        values.append((points, height))
    cv2.rectangle(canvas, (20, 545), (1330, 595), (45, 58, 75), -1)
    text(canvas, "MODEL OUTPUT", (38, 575), .40, MUTED)
    summary = "   |   ".join(f"t{i + 1}: {points} pose keypoints, box height {height}px"
                          for i, (points, height) in enumerate(values))
    text(canvas, summary, (220, 576), .36, WHITE)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT), canvas)
    print(OUTPUT)


if __name__ == "__main__":
    main()
