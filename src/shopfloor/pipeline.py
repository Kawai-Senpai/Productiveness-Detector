"""Core analysis pipeline.

Consumes a :class:`~shopfloor.profile.Profile` and a video, and produces:
  - an annotated MP4
  - a per-second timeline CSV
  - a per-track summary CSV
  - an events CSV (grouping / repeated-movement / possible-phone spans)

The pipeline runs as a generator (:meth:`Pipeline.run`) yielding a
:class:`FrameResult` per processed frame, so a GUI can show a live preview
and a progress bar. A thin :func:`analyze` wrapper drives it headlessly and
writes all outputs. Everything is behaviour reporting, never a productivity
verdict.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

# Redirect all framework caches into the project BEFORE importing ultralytics.
from . import paths  # noqa: F401  (side-effect: configure_caches())

import cv2
import numpy as np
import pandas as pd

from . import states
from .geometry import build_floor_matrix, foot_point, to_floor, trajectory_metrics
from .profile import CELLPHONE_CLASS, PERSON_CLASS, Profile


@dataclass
class TrackState:
    """Per-track rolling state used by the classifier."""

    last_point_px: tuple[float, float]
    last_time: float
    speed_px: float = 0.0                  # height-normalised pixel speed
    idle_since: float = 0.0
    floor_history: deque = field(default_factory=lambda: deque())
    group_since: float | None = None
    phone_since: float | None = None
    state: str = states.UNKNOWN


@dataclass
class FrameResult:
    frame_index: int
    timestamp: float
    frame: np.ndarray            # annotated BGR frame
    tracks: dict                 # track_id -> {"box":(x1,y1,x2,y2),"state":str}
    progress: float              # 0..1 within the processed range


class Pipeline:
    def __init__(self, profile: Profile):
        self.p = profile
        self.t = profile.thresholds
        self.floor_matrix = build_floor_matrix(profile.floor)
        self._model = None
        self._phone_model = None
        self._pose_model = None
        # pose rule engine (hydrate dicts -> PoseRule)
        self._pose_engine = None
        if profile.pose.enabled and profile.pose.rules:
            from .pose_rules import PoseRule, PoseRuleEngine
            rules = [PoseRule.from_dict(r) for r in profile.pose.rules]
            self._pose_engine = PoseRuleEngine(rules)
        # priority index: label -> rank (lower = wins)
        self._priority = {lab: i for i, lab in enumerate(profile.priority)}
        # accumulators
        self.state_totals: dict[int, dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        self.timeline_rows: list[list] = []
        self.event_rows: list[list] = []
        self._open_events: dict[tuple[int, str], float] = {}
        # per-frame raw records for smoothing + reporting:
        # track_id -> list[(frame_index, state)]
        self.raw_track_states: dict[int, list[tuple[int, str]]] = defaultdict(list)
        # best (largest) crop per track for report thumbnails:
        # track_id -> (area, BGR crop)
        self.snapshots: dict[int, tuple[int, np.ndarray]] = {}
        # whole-scene staffing: per-frame (frame_index, headcount, scene_state)
        self.scene_raw: list[tuple[int, int, str]] = []

    def _rank(self, label: str) -> int:
        return self._priority.get(label, len(self._priority) + 1)

    # ---- models ------------------------------------------------------
    def _load_models(self):
        from ultralytics import YOLO

        self._model = YOLO(str(paths.model_path(self.p.model_weights)))
        if self.t.phone_enabled:
            phone_w = paths.model_path(self.p.phone_model_weights)
            self._phone_model = (
                self._model
                if self.p.phone_model_weights == self.p.model_weights
                else YOLO(str(phone_w))
            )
        if self.p.pose.enabled:
            self._pose_model = YOLO(str(paths.model_path(self.p.pose.pose_weights)))

    def _tracker_cfg(self) -> str:
        """Materialise a ByteTrack YAML with our track_buffer into .cache."""
        cfg = (paths.CACHE_DIR / "trackers")
        cfg.mkdir(parents=True, exist_ok=True)
        path = cfg / "bytetrack_custom.yaml"
        path.write_text(
            "tracker_type: bytetrack\n"
            "track_high_thresh: 0.25\n"
            "track_low_thresh: 0.10\n"
            "new_track_thresh: 0.25\n"
            f"track_buffer: {self.t.track_buffer}\n"
            "match_thresh: 0.8\n"
            "fuse_score: true\n"
        )
        return str(path)

    # ---- geometry helpers -------------------------------------------
    def _floor_xy(self, px: float, py: float) -> tuple[float, float] | None:
        if self.floor_matrix is None:
            return None
        m = to_floor(np.array([[px, py]]), self.floor_matrix)[0]
        return float(m[0]), float(m[1])

    def _zone_at(self, px: float, py: float) -> str | None:
        """Kind of zone the point falls in: "work" | "walkway" | "neutral",
        or None if outside every zone. Work wins over walkway/neutral on
        overlap so a marked workstation is never masked out."""
        hit = None
        for z in self.p.zones:
            if z.contains(px, py):
                if z.kind == "work":
                    return "work"
                if hit is None or z.kind == "neutral":
                    hit = z.kind
        return hit

    def _in_work_zone(self, px: float, py: float) -> bool:
        return self._zone_at(px, py) == "work"

    # ---- event span bookkeeping -------------------------------------
    def _mark_event(self, track_id: int, kind: str, active: bool, ts: float):
        key = (track_id, kind)
        if active and key not in self._open_events:
            self._open_events[key] = ts
        elif not active and key in self._open_events:
            start = self._open_events.pop(key)
            self.event_rows.append([track_id, kind, round(start, 1), round(ts, 1),
                                    round(ts - start, 1)])

    def _flush_events(self, ts: float):
        for (track_id, kind), start in list(self._open_events.items()):
            self.event_rows.append([track_id, kind, round(start, 1), round(ts, 1),
                                    round(ts - start, 1)])
        self._open_events.clear()

    # ---- main generator ---------------------------------------------
    def run(self, video_path: str | None = None, draw: bool = True):
        """Yield a :class:`FrameResult` per processed frame within the range."""
        if self._model is None:
            self._load_models()

        video = video_path or self.p.video_path
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video}")

        fps = cap.get(cv2.CAP_PROP_FPS) or self.p.fps
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        start = max(0, self.p.process_range.start_frame)
        end = self.p.process_range.end_frame
        end = total if end < 0 else min(end, total)
        span = max(1, end - start)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

        tracker_cfg = (self._tracker_cfg()
                       if self.t.tracker.startswith("bytetrack")
                       else self.t.tracker)
        tracks: dict[int, TrackState] = {}
        prev_gray = None
        hist_len = int(round(self.t.traj_window_seconds * fps))
        frame_index = start

        while frame_index < end:
            ok, frame = cap.read()
            if not ok:
                break
            ts = frame_index / fps

            gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            fdiff = (np.zeros_like(gray) if prev_gray is None
                     else cv2.absdiff(gray, prev_gray))
            prev_gray = gray

            result = self._model.track(
                frame,
                persist=True,
                tracker=tracker_cfg,
                classes=[PERSON_CLASS],
                conf=self.t.conf,
                imgsz=self.t.effective_imgsz(),
                verbose=False,
            )[0]

            frame_tracks: dict = {}
            floor_pts: list[tuple[int, tuple[float, float]]] = []

            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                coords = boxes.xyxy.cpu().numpy()
                ids = boxes.id.int().cpu().tolist()

                # Neutral zones are "ignore regions": people whose foot point
                # falls inside one are dropped from classification, grouping,
                # annotation and the whole-floor headcount. Filter them first so
                # every later pass (and the headcount below) sees only kept ids.
                kept = []
                for box, tid in zip(coords, ids):
                    x1, y1, x2, y2 = map(float, box)
                    fx, fy = foot_point(x1, y1, x2, y2)
                    if self._zone_at(fx, fy) == "neutral":
                        continue
                    kept.append((box, tid))
                coords = np.array([b for b, _ in kept]) if kept else np.empty((0, 4))
                ids = [t for _, t in kept]

                # First pass: geometry, speed, motion, per-track base state.
                for box, tid in zip(coords, ids):
                    x1, y1, x2, y2 = map(float, box)
                    fx, fy = foot_point(x1, y1, x2, y2)
                    box_h = max(1.0, y2 - y1)

                    st = tracks.get(tid)
                    if st is None:
                        st = TrackState(last_point_px=(fx, fy), last_time=ts,
                                        idle_since=ts,
                                        floor_history=deque(maxlen=hist_len))
                        tracks[tid] = st

                    elapsed = max(ts - st.last_time, 1.0 / fps)
                    dist_px = float(np.hypot(fx - st.last_point_px[0],
                                             fy - st.last_point_px[1]))
                    cur_speed = dist_px / box_h / elapsed
                    st.speed_px = 0.75 * st.speed_px + 0.25 * cur_speed

                    # floor position + trajectory history
                    fl = self._floor_xy(fx, fy)
                    if fl is not None:
                        st.floor_history.append(fl)
                        floor_pts.append((tid, fl))

                    # motion within the box
                    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                    ix2, iy2 = min(width, int(x2)), min(height, int(y2))
                    crop = fdiff[iy1:iy2, ix1:ix2]
                    motion = float(np.mean(crop > 18)) if crop.size else 0.0

                    # speed decision: floor mps if transform on, else px speed
                    if fl is not None and len(st.floor_history) >= 2:
                        d_m = float(np.hypot(*(np.array(st.floor_history[-1]) -
                                               np.array(st.floor_history[-2]))))
                        moving_fast = (d_m / elapsed) >= self.t.speed_mps
                    else:
                        moving_fast = st.speed_px >= self.t.move_threshold

                    active = moving_fast or motion >= self.t.motion_threshold
                    if active:
                        st.idle_since = ts
                    idle_dur = ts - st.idle_since
                    zone_kind = self._zone_at(fx, fy)   # "work"|"walkway"|None
                    in_zone = zone_kind == "work"
                    in_walkway = zone_kind == "walkway"

                    # trajectory (repeated movement) — needs floor metres. A
                    # walkway is where movement is expected, so never flag
                    # repeated/milling there.
                    repeated = False
                    if (fl is not None and len(st.floor_history) >= 3
                            and not in_zone and not in_walkway):
                        tm = trajectory_metrics(np.array(st.floor_history))
                        repeated = (tm["path_length"] > self.t.traj_min_path_m
                                    and tm["efficiency"] < self.t.traj_max_efficiency)

                    st._ctx = (x1, y1, x2, y2, fx, fy, box_h, in_zone, active,
                               idle_dur, moving_fast, repeated, motion, in_walkway)

                # Second pass: grouping (needs all floor points this frame).
                group_ids = self._grouped_ids(floor_pts, ts, tracks) if floor_pts else set()

                # Third pass: phone (only large foreground people).
                phone_ids = (self._phone_ids(frame, tracks, ids, coords, ts)
                             if self.t.phone_enabled else set())

                # Third-b pass: pose rules (foreground only). Returns
                # tid -> {"labels": [str], "keypoints": (17,3)|None}.
                pose_info = (self._pose_pass(frame, ids, coords, ts)
                             if self.p.pose.enabled else {})

                # Fourth pass: finalise state via priority, accumulate, annotate.
                for box, tid in zip(coords, ids):
                    st = tracks[tid]
                    (x1, y1, x2, y2, fx, fy, box_h, in_zone, active,
                     idle_dur, moving_fast, repeated, motion, in_walkway) = st._ctx

                    # collect candidate labels from every source
                    candidates = [self._base_state(in_zone, active, idle_dur,
                                                    moving_fast, repeated,
                                                    in_walkway)]
                    if tid in group_ids:
                        candidates.append(states.GROUP_INTERACTION)
                    if tid in phone_ids:
                        candidates.append(states.POSSIBLE_PHONE)
                    pi = pose_info.get(tid)
                    if pi:
                        candidates.extend(pi["labels"])
                    # priority resolve: lowest rank wins
                    state = min(candidates, key=self._rank)

                    st.state = state
                    st.last_point_px = (fx, fy)
                    st.last_time = ts

                    self.state_totals[tid][state] += 1.0 / fps
                    self.raw_track_states[tid].append((frame_index, state))
                    for evt in (states.GROUP_INTERACTION, states.REPEATED_MOVEMENT,
                                states.POSSIBLE_PHONE):
                        self._mark_event(tid, evt, state == evt, ts)
                    # pose-rule labels also become events
                    if pi:
                        for lab in pi["labels"]:
                            self._mark_event(tid, lab, state == lab, ts)

                    if frame_index % max(1, round(fps)) == 0:
                        self.timeline_rows.append([
                            round(ts, 1), tid, state, in_zone,
                            round(st.speed_px, 3), round(motion, 3),
                        ])

                    frame_tracks[tid] = {
                        "box": (int(x1), int(y1), int(x2), int(y2)),
                        "state": state,
                        "keypoints": pi["keypoints"] if pi else None,
                    }

                    # keep the largest clean crop for a report thumbnail
                    box_area = int((x2 - x1) * (y2 - y1))
                    prev = self.snapshots.get(tid)
                    if prev is None or box_area > prev[0]:
                        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                        ix2, iy2 = min(width, int(x2)), min(height, int(y2))
                        crop = frame[iy1:iy2, ix1:ix2]
                        if crop.size:
                            self.snapshots[tid] = (box_area, crop.copy())

            # whole-scene staffing: count the people kept this frame (tracked,
            # neutral-zone people already excluded) and label the scene.
            if self.p.scene.enabled:
                headcount = len(frame_tracks)
                scene_state = (states.SCENE_STAFFED
                               if headcount >= self.p.scene.expected_people
                               else states.SCENE_UNDERSTAFFED)
                self.scene_raw.append((frame_index, headcount, scene_state))

            if draw:
                self._annotate(frame, frame_tracks)
                if self.p.scene.enabled and self.scene_raw:
                    self._annotate_scene(frame, self.scene_raw[-1])

            yield FrameResult(frame_index, ts, frame, frame_tracks,
                              (frame_index - start + 1) / span)
            frame_index += 1

        cap.release()
        self._flush_events(frame_index / fps)

    # ---- classification ---------------------------------------------
    def _base_state(self, in_zone, active, idle_dur, moving_fast,
                    repeated, in_walkway=False) -> str:
        """Zone/movement-derived base state (before group/phone/pose).

        Walkways are corridors where passing through is expected: moving there
        is plain TRANSIT (never flagged as milling), but standing still past
        the off-zone idle timer still reads as IDLE — unless a higher-priority
        label (GROUP_INTERACTION, POSSIBLE_PHONE, …) overrides it later.
        """
        if in_zone:
            if active or idle_dur < self.t.idle_seconds:
                return states.WORKING
            return states.WAITING
        if in_walkway:
            if moving_fast or active:
                return states.TRANSIT
            if idle_dur >= self.t.offzone_idle_seconds:
                return states.IDLE
            return states.UNKNOWN
        if moving_fast:
            return states.REPEATED_MOVEMENT if repeated else states.TRANSIT
        if idle_dur >= self.t.offzone_idle_seconds:
            return states.IDLE
        return states.UNKNOWN

    # ---- pose pass ---------------------------------------------------
    def _pose_pass(self, frame, ids, coords, ts) -> dict:
        """Run pose on foreground crops; evaluate rules. Keypoints are mapped
        back to full-frame coordinates for drawing."""
        from .keypoints import Keypoints

        out: dict = {}
        h, w = frame.shape[:2]
        min_h = self.p.pose.min_person_height_px
        for box, tid in zip(coords, ids):
            x1, y1, x2, y2 = map(int, box)
            if (y2 - y1) < min_h:
                if self._pose_engine:
                    self._pose_engine.reset_track(tid)
                continue
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(w, x2), min(h, y2)
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            res = self._pose_model(crop, conf=self.p.pose.conf,
                                   imgsz=self.t.effective_sub_imgsz(),
                                   verbose=False)[0]
            if res.keypoints is None or len(res.keypoints) == 0:
                if self._pose_engine:
                    self._pose_engine.reset_track(tid)
                continue
            # pick the largest detected person in the crop
            kdata = res.keypoints.data.cpu().numpy()  # (n,17,3)
            best = max(range(len(kdata)),
                       key=lambda i: (kdata[i][:, 2] > 0.3).sum())
            kp_local = kdata[best].copy()
            # map local crop coords -> full frame
            kp_full = kp_local.copy()
            kp_full[:, 0] += cx1
            kp_full[:, 1] += cy1

            labels = []
            if self._pose_engine:
                fired = self._pose_engine.evaluate(tid, Keypoints(kp_local), ts)
                labels = [r.label for r in fired]
            out[tid] = {"labels": labels, "keypoints": kp_full}
        return out

    # ---- grouping ----------------------------------------------------
    def _grouped_ids(self, floor_pts, ts, tracks) -> set[int]:
        """DBSCAN on floor metres; confirm membership over time."""
        from sklearn.cluster import DBSCAN

        ids = [t for t, _ in floor_pts]
        pts = np.array([p for _, p in floor_pts])
        if len(pts) < self.t.group_min_size:
            for tid in ids:
                tracks[tid].group_since = None
            return set()
        labels = DBSCAN(eps=self.t.group_eps_m,
                        min_samples=self.t.group_min_size).fit_predict(pts)
        confirmed: set[int] = set()
        for tid, lab in zip(ids, labels):
            st = tracks[tid]
            if lab == -1 or st.speed_px >= self.t.move_threshold:
                st.group_since = None
                continue
            if st.group_since is None:
                st.group_since = ts
            if ts - st.group_since >= self.t.group_confirm_seconds:
                confirmed.add(tid)
        return confirmed

    # ---- phone detection --------------------------------------------
    def _phone_ids(self, frame, tracks, ids, coords, ts) -> set[int]:
        confirmed: set[int] = set()
        h, w = frame.shape[:2]
        for box, tid in zip(coords, ids):
            x1, y1, x2, y2 = map(int, box)
            if (y2 - y1) < self.t.phone_min_person_height_px:
                tracks[tid].phone_since = None
                continue
            crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            if crop.size == 0:
                continue
            up = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            res = self._phone_model(up, classes=[CELLPHONE_CLASS],
                                    imgsz=self.t.effective_sub_imgsz(),
                                    conf=self.t.phone_conf, verbose=False)[0]
            has_phone = res.boxes is not None and len(res.boxes) > 0
            st = tracks[tid]
            if not has_phone:
                st.phone_since = None
                continue
            if st.phone_since is None:
                st.phone_since = ts
            if ts - st.phone_since >= self.t.phone_confirm_seconds:
                confirmed.add(tid)
        return confirmed

    # ---- annotation --------------------------------------------------
    def _draw_skeleton(self, frame, kp, color):
        from .keypoints import SKELETON
        for a, b in SKELETON:
            if kp[a, 2] >= 0.3 and kp[b, 2] >= 0.3:
                pa = (int(kp[a, 0]), int(kp[a, 1]))
                pb = (int(kp[b, 0]), int(kp[b, 1]))
                cv2.line(frame, pa, pb, color, 2)
        for i in range(len(kp)):
            if kp[i, 2] >= 0.3:
                cv2.circle(frame, (int(kp[i, 0]), int(kp[i, 1])), 3,
                           (0, 255, 255), -1)

    _ZONE_COLORS = {"work": (255, 180, 0), "walkway": (160, 160, 160),
                    "neutral": (90, 90, 90)}

    def _annotate(self, frame, frame_tracks):
        for z in self.p.zones:
            col = self._ZONE_COLORS.get(z.kind, (120, 120, 120))
            pts = z.points or [[z.x, z.y], [z.x + z.w, z.y],
                               [z.x + z.w, z.y + z.h], [z.x, z.y + z.h]]
            poly = np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)
            # neutral = ignore region: dashed-looking thin outline + shaded fill
            if z.kind == "neutral":
                ov = frame.copy()
                cv2.fillPoly(ov, [poly], col)
                cv2.addWeighted(ov, 0.25, frame, 0.75, 0, frame)
            cv2.polylines(frame, [poly], True, col, 2)
            label = z.name if z.kind == "work" else f"{z.name} [{z.kind}]"
            cv2.putText(frame, label, (z.x + 3, z.y + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        for tid, info in frame_tracks.items():
            x1, y1, x2, y2 = info["box"]
            state = info["state"]
            col = states.COLORS.get(state, (200, 0, 255))
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            cv2.circle(frame, ((x1 + x2) // 2, y2), 4, col, -1)
            cv2.putText(frame, f"T{tid} {state}", (x1, max(20, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
            kp = info.get("keypoints")
            if kp is not None and self.p.pose.draw_skeleton:
                self._draw_skeleton(frame, kp, col)

    def _annotate_scene(self, frame, scene_rec):
        """Draw a floor-wide staffing banner across the top of the frame."""
        _, headcount, scene_state = scene_rec
        col = states.SCENE_COLORS.get(scene_state, (160, 160, 160))
        w = frame.shape[1]
        bar_h = max(28, w // 40)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), col, -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        txt = (f"SCENE: {scene_state}  |  people {headcount} "
               f"/ expected {self.p.scene.expected_people}")
        fs = max(0.6, w / 1600.0)
        cv2.putText(frame, txt, (10, int(bar_h * 0.72)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255),
                    max(1, int(fs * 2)), cv2.LINE_AA)

    # ---- whole-scene staffing ---------------------------------------
    def _scene_smoothed(self) -> tuple[list[int], list[str]]:
        """Smoothed (frames, scene_states) using the scene's own window."""
        from .smoothing import SmoothingConfig, smooth_track
        if not self.scene_raw:
            return [], []
        frames = [f for f, _, _ in self.scene_raw]
        raw = [s for _, _, s in self.scene_raw]
        cfg = SmoothingConfig(
            enabled=True,
            median_window=self.p.scene.median_window,
            min_state_seconds=self.p.scene.min_state_seconds,
        )
        return frames, smooth_track(frames, raw, self.p.fps, cfg)

    def scene_timeline_df(self) -> pd.DataFrame:
        """Per-frame scene record with both raw and smoothed staffing state."""
        if not self.scene_raw:
            return pd.DataFrame(columns=["time_s", "headcount", "expected",
                                         "scene_state_raw", "scene_state"])
        frames, sm = self._scene_smoothed()
        rows = []
        for (fi, hc, raw), smooth in zip(self.scene_raw, sm):
            rows.append([round(fi / self.p.fps, 2), hc,
                         self.p.scene.expected_people, raw, smooth])
        return pd.DataFrame(rows, columns=["time_s", "headcount", "expected",
                                           "scene_state_raw", "scene_state"])

    def scene_segments(self) -> list[dict]:
        """Contiguous smoothed staffing segments (understaffed/staffed spans)."""
        from .smoothing import segments_from_states
        frames, sm = self._scene_smoothed()
        return list(segments_from_states(frames, sm, self.p.fps))

    def scene_summary(self) -> dict:
        """Totals: seconds and % staffed vs understaffed (from smoothed states)."""
        frames, sm = self._scene_smoothed()
        if not sm:
            return {}
        per = 1.0 / self.p.fps
        from collections import Counter
        c = Counter(sm)
        staffed = c.get(states.SCENE_STAFFED, 0) * per
        under = c.get(states.SCENE_UNDERSTAFFED, 0) * per
        total = staffed + under
        return {
            "expected_people": self.p.scene.expected_people,
            "staffed_s": round(staffed, 1),
            "understaffed_s": round(under, 1),
            "understaffed_pct": round(100 * under / total, 1) if total else None,
            "understaffed_segments": len(
                [s for s in self.scene_segments()
                 if s["state"] == states.SCENE_UNDERSTAFFED]),
        }

    # ---- CSV export --------------------------------------------------
    def timeline_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.timeline_rows,
                            columns=["time_s", "track_id", "state", "work_zone",
                                     "speed", "motion"])

    def events_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.event_rows,
                            columns=["track_id", "event", "start_s", "end_s",
                                     "duration_s"])

    def summary_df(self) -> pd.DataFrame:
        rows = []
        for tid, times in self.state_totals.items():
            row = {"track_id": tid}
            for s in states.ALL_STATES:
                row[s.lower() + "_s"] = round(times.get(s, 0.0), 1)
            prod = times.get(states.WORKING, 0) + times.get(states.TRANSIT, 0)
            review = (times.get(states.WAITING, 0) + times.get(states.IDLE, 0)
                      + times.get(states.GROUP_INTERACTION, 0)
                      + times.get(states.REPEATED_MOVEMENT, 0)
                      + times.get(states.POSSIBLE_PHONE, 0))
            scored = prod + review
            row["advisory_active_pct"] = (round(100 * prod / scored, 1)
                                          if scored else None)
            rows.append(row)
        return pd.DataFrame(rows)

    # ---- smoothed views (for report + re-annotation) -----------------
    def smoothed_track_states(self) -> dict[int, tuple[list[int], list[str]]]:
        """Apply temporal smoothing to each track's raw per-frame states."""
        from .smoothing import SmoothingConfig, smooth_track
        cfg = SmoothingConfig(
            enabled=self.p.smoothing.enabled,
            median_window=self.p.smoothing.median_window,
            min_state_seconds=self.p.smoothing.min_state_seconds,
            bridge_gap_seconds=self.p.smoothing.bridge_gap_seconds,
        )
        out: dict[int, tuple[list[int], list[str]]] = {}
        for tid, seq in self.raw_track_states.items():
            frames = [f for f, _ in seq]
            raw = [s for _, s in seq]
            out[tid] = (frames, smooth_track(frames, raw, self.p.fps, cfg))
        return out

    def smoothed_summary_df(self) -> pd.DataFrame:
        """Per-track state totals computed from SMOOTHED states."""
        from collections import Counter
        rows = []
        for tid, (frames, sm) in self.smoothed_track_states().items():
            c = Counter(sm)
            row = {"track_id": tid}
            per = 1.0 / self.p.fps
            for s in states.ALL_STATES:
                row[s.lower() + "_s"] = round(c.get(s, 0) * per, 1)
            prod = (c.get(states.WORKING, 0) + c.get(states.TRANSIT, 0)) * per
            review = sum(c.get(s, 0) for s in (
                states.WAITING, states.IDLE, states.GROUP_INTERACTION,
                states.REPEATED_MOVEMENT, states.POSSIBLE_PHONE)) * per
            scored = prod + review
            row["advisory_active_pct"] = (round(100 * prod / scored, 1)
                                          if scored else None)
            rows.append(row)
        return pd.DataFrame(rows)


def make_run_dir(profile: Profile, base: Path | None = None) -> Path:
    """A unique per-run output folder: ``output/<video-stem>_<timestamp>/``.

    Each analysis run gets its own directory so results never overwrite an
    earlier run. Returns the created path.
    """
    from datetime import datetime
    base = base or paths.OUTPUT_DIR
    stem = Path(profile.video_path).stem or "run"
    stem = "".join(c if c.isalnum() or c in "._-" else "_" for c in stem)[:60]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run = base / f"{stem}_{stamp}"
    run.mkdir(parents=True, exist_ok=True)
    return run


def analyze(profile: Profile, output_dir: Path | None = None,
            write_video: bool = True, progress_cb=None) -> dict:
    """Headless run: process the range and write all outputs to a unique
    per-run folder under ``output/``. Returns paths (including ``output_dir``)."""
    out = output_dir or make_run_dir(profile)
    out.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(profile)

    writer = None
    t0 = time.time()
    last = 0
    for fr in pipe.run():
        if write_video:
            if writer is None:
                h, w = fr.frame.shape[:2]
                writer = cv2.VideoWriter(str(out / "annotated.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"),
                                         profile.fps, (w, h))
            writer.write(fr.frame)
        if progress_cb and fr.frame_index - last >= 15:
            progress_cb(fr.progress)
            last = fr.frame_index
    if writer is not None:
        writer.release()

    tl = pipe.timeline_df(); tl.to_csv(out / "timeline.csv", index=False)
    ev = pipe.events_df(); ev.to_csv(out / "events.csv", index=False)
    sm = pipe.summary_df(); sm.to_csv(out / "track_summary.csv", index=False)
    pipe.smoothed_summary_df().to_csv(out / "track_summary_smoothed.csv",
                                      index=False)
    scene_csv = None
    if profile.scene.enabled:
        scene_csv = out / "scene_timeline.csv"
        pipe.scene_timeline_df().to_csv(scene_csv, index=False)
    from .report import build_report
    report_path = build_report(pipe, profile, out / "report.html", ev,
                               video_name="annotated.mp4" if write_video else None)
    return {
        "output_dir": str(out),
        "annotated": str(out / "annotated.mp4") if write_video else None,
        "timeline": str(out / "timeline.csv"),
        "events": str(out / "events.csv"),
        "summary": str(out / "track_summary.csv"),
        "scene": str(scene_csv) if scene_csv else None,
        "report": str(report_path),
        "seconds": round(time.time() - t0, 1),
    }


def main():
    import argparse

    from .profile import new_profile
    from . import preset as preset_mod

    ap = argparse.ArgumentParser(description="Run shop-floor activity analysis.")
    ap.add_argument("video")
    ap.add_argument("--preset", default=None,
                    help="named preset with settings/zones (default: last used)")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    name = args.preset or preset_mod.get_last_preset()
    profile = None
    if name:
        try:
            profile, _ = preset_mod.load_preset(name)
            profile.video_path = str(Path(args.video).resolve())
            print(f"Using preset '{name}'.")
        except Exception as e:
            print(f"Could not load preset '{name}': {e}")
    if profile is None:
        cap = cv2.VideoCapture(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 18.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        profile = new_profile(args.video, fps, w, h)
        print("No preset found; running with defaults and NO zones "
              "(everything will be off-zone). Use the admin GUI to mark zones "
              "and save a preset.")
    if args.start is not None:
        profile.process_range.start_frame = args.start
    if args.end is not None:
        profile.process_range.end_frame = args.end

    res = analyze(profile, write_video=not args.no_video,
                  progress_cb=lambda p: print(f"\r{p*100:5.1f}%", end=""))
    print("\nDone in", res["seconds"], "s")
    for k, v in res.items():
        if k != "seconds":
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
