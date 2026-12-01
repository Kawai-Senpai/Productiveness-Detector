"""Track protective equipment using explicit worn and missing detections."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import cv2
import pandas as pd

from . import paths
from .profile import PPEConfig

GEAR = ("helmet", "vest")
WORN, MISSING, UNVERIFIED = "worn", "missing", "unverified"
EVENTS = {"helmet": "PPE_MISSING_HELMET", "vest": "PPE_MISSING_VEST"}
EVENT_NAMES = {
    EVENTS["helmet"]: "Helmet missing",
    EVENTS["vest"]: "Vest missing",
}
COLORS = {WORN: "#34d399", MISSING: "#fb7185", UNVERIFIED: "#94a3b8"}
_VIDEO_COLORS = {WORN: (153, 211, 52), MISSING: (113, 113, 251), UNVERIFIED: (184, 163, 148)}
TIMELINE_COLUMNS = ["track_id", "start_frame", "end_frame", "start_s", "end_s",
                    "duration_s", *GEAR]
Box = tuple[float, float, float, float]
Status = tuple[str, str]
Regions = tuple[Box | None, Box | None]

_LABELS = {
    "helmet": {"helmet", "hardhat", "safetyhelmet", "headgear", "protectiveheadgear"},
    "vest": {"vest", "safetyvest", "highvisibilityvest", "hivisvest", "reflectivevest"},
}


def _class_map(names: dict[int, str]) -> dict[int, tuple[str, str]]:
    classes = {}
    for index, label in names.items():
        name = re.sub(r"[^a-z0-9]", "", label.lower())
        for gear, aliases in _LABELS.items():
            if name in aliases:
                classes[index] = (gear, WORN)
            elif any(name.startswith(prefix) and name[len(prefix):] in aliases
                     for prefix in ("no", "missing", "without")):
                classes[index] = (gear, MISSING)
    required = {(gear, state) for gear in GEAR for state in (WORN, MISSING)}
    if required.difference(classes.values()):
        raise ValueError(
            "PPE model must have helmet, no helmet, safety vest, and no safety vest classes."
        )
    return classes


@dataclass
class _Evidence:
    candidate: str = UNVERIFIED
    candidate_since: float = 0.0
    confirmed: str = UNVERIFIED
    last_seen: float = float("-inf")
    region: Box | None = None

    def update(self, observed: str | None, ts: float, config: PPEConfig) -> str:
        if ts - self.last_seen > config.max_evidence_gap_seconds:
            self.confirmed = self.candidate = UNVERIFIED
        if observed == UNVERIFIED:
            # A sampled frame with no usable evidence interrupts confirmation.
            self.candidate = UNVERIFIED
        elif observed is not None:
            self.last_seen = ts
            if self.confirmed != observed:
                self.confirmed = UNVERIFIED
            if self.candidate != observed:
                self.candidate = observed
                self.candidate_since = ts
            elif ts - self.candidate_since + 1e-9 >= config.confirm_seconds:
                self.confirmed = observed
        return self.confirmed


@dataclass(frozen=True)
class _Detection:
    track_id: int
    gear: str
    state: str
    confidence: float
    score: float
    box: Box


def _same_item(a: _Detection, b: _Detection) -> bool:
    ax, ay, ar, ab = a.box
    bx, by, br, bb = b.box
    intersection = max(0, min(ar, br) - max(ax, bx)) * max(0, min(ab, bb) - max(ay, by))
    return intersection >= 0.60 * min((ar - ax) * (ab - ay), (br - bx) * (bb - by))


class PPEMonitor:
    def __init__(self, config: PPEConfig):
        self.config = config
        self.thresholds = {
            ("helmet", WORN): config.helmet_present_conf,
            ("helmet", MISSING): config.helmet_missing_conf,
            ("vest", WORN): config.vest_present_conf,
            ("vest", MISSING): config.vest_missing_conf,
        }
        if (
            min(self.thresholds.values()) <= 0 or max(self.thresholds.values()) > 1
            or not 0 <= config.confidence_margin < 1
            or not 0 < config.sample_seconds < config.max_evidence_gap_seconds
            or config.confirm_seconds <= 0
            or config.imgsz < 32 or config.min_person_height_px < 1
        ):
            raise ValueError("Invalid PPE settings. Check the confidence, sampling, and size values.")
        weight_path = paths.MODELS_DIR / config.weights
        if not weight_path.is_file():
            raise FileNotFoundError(
                f"PPE weights not found at {weight_path}. Install the PPE checkpoint "
                "listed in the README or choose a local model in Setup."
            )
        from ultralytics import YOLO

        self.model = YOLO(str(weight_path), task="detect")
        self.classes = _class_map(self.model.names)
        self.evidence: dict[int, tuple[_Evidence, _Evidence]] = {}

    def _predict(self, frame, ids, coords):
        crops, regions = [], []
        height, width = frame.shape[:2]
        for tid, box in zip(ids, coords):
            x1, y1, x2, y2 = map(float, box)
            w, h = x2 - x1, y2 - y1
            if h < self.config.min_person_height_px or w < 18:
                continue
            left, top = max(0, int(x1 - 0.19 * w)), max(0, int(y1 - 0.13 * h))
            right = min(width, int(x2 + 0.19 * w))
            # Keep the lower-body context for carried helmets. The matches
            # below still require helmets to align with the head.
            bottom = min(height, int(y1 + 0.90 * h))
            crop = frame[top:bottom, left:right]
            if crop.size and right > left and bottom > top:
                crops.append(crop)
                regions.append((tid, x1, y1, w, h, left, top))

        detections: list[_Detection] = []
        model_conf = min(0.07, min(self.thresholds.values()))
        # Bound batch size for the GPU while keeping distant heads at crop resolution.
        for start in range(0, len(crops), 8):
            results = self.model.predict(
                crops[start:start + 8], imgsz=self.config.imgsz, conf=model_conf,
                classes=list(self.classes), verbose=False,
            )
            for result, region in zip(results, regions[start:start + 8]):
                tid, x1, y1, w, h, left, top = region
                if result.boxes is None:
                    continue
                for a, b, c, d, conf, cls in result.boxes.data.cpu().tolist():
                    if c <= a or d <= b:
                        continue
                    gear, state = self.classes[int(cls)]
                    box = (a + left, b + top, c + left, d + top)
                    rx = ((box[0] + box[2]) / 2 - x1) / w
                    ry = ((box[1] + box[3]) / 2 - y1) / h
                    if not 0.05 <= rx <= 0.95:
                        continue
                    if gear == "helmet":
                        if not -0.04 <= ry <= 0.26 or (d - b) > 0.31 * h:
                            continue
                        target_y = 0.08
                    else:
                        if not 0.18 <= ry <= 0.59 or (d - b) < 0.16 * h:
                            continue
                        target_y = 0.36
                    score = conf - 0.22 * abs(rx - 0.5) - 0.65 * abs(ry - target_y)
                    detections.append(_Detection(tid, gear, state, conf, score, box))

        # Resolve an overlapping detection to a single track, even when its
        # label changes slightly between crops of adjacent people.
        assigned: dict[tuple[int, str, str], _Detection] = {}
        for item in sorted(detections, key=lambda d: d.score, reverse=True):
            key = (item.track_id, item.gear, item.state)
            if key in assigned or any(
                other.track_id != item.track_id and other.gear == item.gear
                and _same_item(item, other) for other in assigned.values()
            ):
                continue
            assigned[key] = item
        return assigned

    def _observation(self, assigned, tid: int, gear: str) -> str:
        worn = assigned.get((tid, gear, WORN))
        missing = assigned.get((tid, gear, MISSING))
        worn_score = worn.score if worn else float("-inf")
        missing_score = missing.score if missing else float("-inf")
        margin = self.config.confidence_margin
        if worn and worn.confidence >= self.thresholds[gear, WORN] and worn_score >= missing_score + margin:
            return WORN
        if missing and missing.confidence >= self.thresholds[gear, MISSING] and missing_score >= worn_score + margin:
            return MISSING
        return UNVERIFIED

    def update(self, frame, ids, coords, ts: float, sample: bool) -> dict[int, tuple[Status, Regions]]:
        assigned = self._predict(frame, ids, coords) if sample else {}
        visible = {}
        result = {}
        for tid, box in zip(ids, coords):
            evidence = self.evidence.get(tid) or (_Evidence(), _Evidence())
            visible[tid] = evidence
            statuses, regions = [], []
            for gear, item in zip(GEAR, evidence):
                observed = self._observation(assigned, tid, gear) if sample else None
                status = item.update(observed, ts, self.config)
                if status == UNVERIFIED:
                    item.region = None
                elif status == observed:
                    a, b, c, d = assigned[(tid, gear, status)].box
                    x1, y1, x2, y2 = box
                    w, h = x2 - x1, y2 - y1
                    item.region = ((a - x1) / w, (b - y1) / h, (c - x1) / w, (d - y1) / h)
                statuses.append(status)
                regions.append(item.region)
            result[tid] = ((statuses[0], statuses[1]), (regions[0], regions[1]))
        self.evidence = visible
        return result


def missing_episodes(timeline: pd.DataFrame) -> list[list]:
    episodes = []
    for tid, group in timeline.groupby("track_id", sort=False):
        for gear in GEAR:
            previous_end = None
            for row in group[group[gear] == MISSING].itertuples(index=False):
                if row.start_frame == previous_end:
                    episode[3] = row.end_s
                    episode[4] = round(row.end_s - episode[2], 3)
                else:
                    episode = [tid, EVENTS[gear], row.start_s, row.end_s,
                               round(row.duration_s, 3)]
                    episodes.append(episode)
                previous_end = row.end_frame
    return episodes


def summary(timeline: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gear in GEAR:
        durations = timeline.groupby(gear)["duration_s"].sum()
        worn = durations.get(WORN, 0.0)
        missing = durations.get(MISSING, 0.0)
        unverified = durations.get(UNVERIFIED, 0.0)
        verified = worn + missing
        total = verified + unverified
        gear_events = events[events["event"] == EVENTS[gear]]
        rows.append({
            "gear": gear,
            "coverage_pct": round(100 * verified / total, 2) if total else None,
            "worn_pct_of_verified": round(100 * worn / verified, 2) if verified else None,
            "worn_person_seconds": round(worn, 3),
            "missing_person_seconds": round(missing, 3),
            "unverified_person_seconds": round(unverified, 3),
            "missing_episodes": len(gear_events),
            "tracks_with_missing": gear_events["track_id"].nunique(),
        })
    return pd.DataFrame(rows)


def write_tables(output_dir, profile, timeline: pd.DataFrame, events: pd.DataFrame) -> dict:
    timeline_path = output_dir / "ppe_timeline.csv"
    summary_path = output_dir / "ppe_summary.csv"
    timeline.to_csv(timeline_path, index=False)
    summary(timeline, events).to_csv(summary_path, index=False)
    # Rebuilds need the original frame range to seek into the exported clip.
    run_profile = output_dir / "run_profile.json"
    run_profile.write_text(json.dumps(profile.to_dict(), indent=2), encoding="utf-8")
    return {"ppe_timeline": str(timeline_path), "ppe_summary": str(summary_path)}


def draw_status(frame, box, status: Status, regions: Regions) -> None:
    x1, y1, x2, y2 = box
    width, height = frame.shape[1], frame.shape[0]
    w, h = x2 - x1, y2 - y1
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.36, min(0.65, width / 3800))
    labels = []
    for gear, state, region in zip(GEAR, status, regions):
        color = _VIDEO_COLORS[state]
        if region is not None:
            a, b, c, d = region
            top_left = (int(x1 + a * w), int(y1 + b * h))
            bottom_right = (int(x1 + c * w), int(y1 + d * h))
            cv2.rectangle(frame, top_left, bottom_right, (16, 20, 24), 4, cv2.LINE_AA)
            cv2.rectangle(frame, top_left, bottom_right, color, 2, cv2.LINE_AA)
        label = f"{gear.title()} {'unclear' if state == UNVERIFIED else state}"
        (label_w, label_h), base = cv2.getTextSize(label, font, scale, 1)
        labels.append((label, label_w + 12, label_h, base, color))

    x = max(0, min(x1, width - sum(item[1] for item in labels) - 3))
    for label, label_w, label_h, base, color in labels:
        y = y2 + label_h + 8
        if y + base + 2 >= height:
            y = max(label_h + 4, min(y1 + label_h + 6, height - base - 3))
        top, bottom = y - label_h - 4, y + base + 2
        cv2.rectangle(frame, (x, top), (x + label_w - 2, bottom), (16, 20, 24), -1)
        cv2.line(frame, (x + 1, top + 1), (x + 1, bottom - 1), color, 2)
        cv2.putText(frame, label, (x + 5, y), font, scale, color, 1, cv2.LINE_AA)
        x += label_w
