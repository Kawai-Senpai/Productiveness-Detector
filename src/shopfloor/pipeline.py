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
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

# Redirect all framework caches into the project BEFORE importing ultralytics.
from . import paths  # noqa: F401  (side-effect: configure_caches())

import cv2
import numpy as np
import pandas as pd

from . import ppe, states
from .geometry import build_floor_matrix, foot_point, to_floor, trajectory_metrics
from .profile import CELLPHONE_CLASS, PERSON_CLASS, Profile
from .video_io import open_writer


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
    tracks: dict                 # track_id -> box, activity state, and optional PPE evidence
    progress: float              # 0..1 within the processed range


class Pipeline:
    def __init__(self, profile: Profile):
        self.p = profile
        self.t = profile.thresholds
        self.floor_matrix = build_floor_matrix(profile.floor)
        self._model = None
        self._phone_model = None
        self._pose_model = None
        self._ppe_monitor: ppe.PPEMonitor | None = None
        self._byte_tracker = None   # only used by the tiled-detection path
        self._reconciled: dict[int, int] | None = None
        self._activity_events = {states.GROUP_INTERACTION, states.REPEATED_MOVEMENT,
                                 states.POSSIBLE_PHONE}
        # pose rule engine (hydrate dicts -> PoseRule)
        self._pose_engine = None
        if profile.pose.enabled and profile.pose.rules:
            from .pose_rules import PoseRule, PoseRuleEngine
            rules = [PoseRule.from_dict(r) for r in profile.pose.rules]
            self._pose_engine = PoseRuleEngine(rules)
            self._activity_events.update(rule.label for rule in rules if rule.enabled)
        # priority index: label -> rank (lower = wins)
        self._priority = {lab: i for i, lab in enumerate(profile.priority)}
        # accumulators
        self.state_totals: dict[int, dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        self.timeline_rows: list[list] = []
        # per-frame raw records for smoothing + reporting:
        # track_id -> list[(frame_index, state)]
        self.raw_track_states: dict[int, list[tuple[int, str]]] = defaultdict(list)
        # frame -> (foot_x, foot_y, box_h), used to stitch fragmented IDs back
        # together in the reconciliation pass after the run.
        self.track_points: dict[int, list[tuple[int, float, float, float]]] = \
            defaultdict(list)
        # tid -> mean BGR of the torso, a cheap appearance signature
        self.track_colors: dict[int, list[np.ndarray]] = defaultdict(list)
        # tid -> [(frame_index, x1, y1, x2, y2)], kept so a second pass can
        # re-draw EMA-smoothed boxes with smoothed states (the stabilized clip).
        self.track_boxes: dict[int, list[tuple[int, float, float, float, float]]] = \
            defaultdict(list)
        # best (largest) crop per track for report thumbnails:
        # track_id -> (area, BGR crop)
        self.snapshots: dict[int, tuple[int, np.ndarray]] = {}
        # whole-scene staffing: per-frame (frame_index, headcount, scene_state)
        self.scene_raw: list[tuple[int, int, str]] = []
        # Raw track ID -> contiguous observations [start, exclusive end, helmet, vest].
        self.ppe_segments: dict[int, list[list]] = defaultdict(list)
        self.ppe_regions: dict[int, list[tuple[int, ppe.Regions]]] = defaultdict(list)
        self._frame_rate = profile.fps

    def _rank(self, label: str) -> int:
        return self._priority.get(label, len(self._priority) + 1)

    # ---- models ------------------------------------------------------
    def _load_models(self):
        from ultralytics import YOLO

        if self.p.ppe.enabled:
            self._ppe_monitor = ppe.PPEMonitor(self.p.ppe)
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

    @staticmethod
    def _should_tile(frame_index: int, start: int, tile_every: int) -> bool:
        """Whether this frame gets a full tiled pass (vs a cheap whole-frame
        pass). Tiles the first frame of the range and every ``tile_every`` after.
        ``tile_every`` <= 1 tiles every frame (the old behaviour)."""
        return (frame_index - start) % max(1, tile_every) == 0

    def _detect_tiled(self, frame) -> np.ndarray:
        """Detect people on overlapping tiles and merge with NMS.

        A person 90px tall is ~5% of a 1080p frame; run on a 1/3-width tile they
        occupy ~15%, which is squarely where the detector performs. Measured on
        a real shop-floor frame this finds people a whole-frame pass misses.

        Returns an (N, 5) array of x1, y1, x2, y2, conf in full-frame coords.
        """
        h, w = frame.shape[:2]
        rows, cols = self.t.tile_rows, self.t.tile_cols
        ov = self.t.tile_overlap
        th, tw = h // rows, w // cols
        oy, ox = int(th * ov), int(tw * ov)
        conf = self.t.conf

        # Gather every tile crop and its full-frame offset first.
        crops: list[np.ndarray] = []
        offsets: list[tuple[int, int]] = []
        for i in range(rows):
            for j in range(cols):
                y0, y1 = max(0, i * th - oy), min(h, (i + 1) * th + oy)
                x0, x1 = max(0, j * tw - ox), min(w, (j + 1) * tw + ox)
                crop = frame[y0:y1, x0:x1]
                if crop.size == 0:
                    continue
                crops.append(crop)
                offsets.append((x0, y0))

        if not crops:
            return np.empty((0, 5), dtype=np.float32)

        # One batched inference over all tiles (ultralytics accepts a list and
        # returns results in the same order) — far faster on GPU than a loop of
        # single-image calls. Fall back to per-tile if batching is disabled.
        imgsz = self.t.effective_sub_imgsz()
        if self.t.tile_batch:
            results = self._model(crops, conf=conf, imgsz=imgsz,
                                  classes=[PERSON_CLASS], verbose=False)
        else:
            results = [self._model(c, conf=conf, imgsz=imgsz,
                                   classes=[PERSON_CLASS], verbose=False)[0]
                       for c in crops]

        dets: list[list[float]] = []
        for r, (x0, y0) in zip(results, offsets):
            if r.boxes is None or not len(r.boxes):
                continue
            for (a, b, c, d), cf in zip(r.boxes.xyxy.cpu().numpy(),
                                        r.boxes.conf.cpu().numpy()):
                dets.append([a + x0, b + y0, c + x0, d + y0, float(cf)])

        if not dets:
            return np.empty((0, 5), dtype=np.float32)
        arr = np.array(dets, dtype=np.float32)
        # Tiles overlap on purpose, so the same person appears several times;
        # NMS keeps one box per person.
        keep = cv2.dnn.NMSBoxes(
            [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]
             for b in arr],
            [float(b[4]) for b in arr], conf, 0.5)
        if keep is None or len(keep) == 0:
            return np.empty((0, 5), dtype=np.float32)
        return arr[np.array(keep).flatten()]

    def _detect_whole(self, frame) -> np.ndarray:
        """Single whole-frame detection as an (N, 5) x1,y1,x2,y2,conf array.

        Used on the frames between tiled passes so the cheap frames feed the
        same tracker without a full tiling cost.
        """
        r = self._model(frame, conf=self.t.conf, imgsz=self.t.effective_imgsz(),
                        classes=[PERSON_CLASS], verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            return np.empty((0, 5), dtype=np.float32)
        xyxy = r.boxes.xyxy.cpu().numpy()
        cf = r.boxes.conf.cpu().numpy().reshape(-1, 1)
        return np.hstack([xyxy, cf]).astype(np.float32)

    def _track_tiled(self, frame, tiled: bool = True):
        """Feed detections to our own ByteTracker instance (``model.track``
        would re-detect whole-frame and throw the boxes away).

        ``tiled`` picks the detector: full tiling (finds distant people, costly)
        or a single whole-frame pass (cheap). Both go through the same tracker,
        so IDs stay consistent across a tile-every-N schedule.

        Returns (coords Nx4, ids list) matching the whole-frame path.
        """
        import torch
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace

        if self._byte_tracker is None:
            cfg = IterableSimpleNamespace(**YAML.load(self._tracker_cfg()))
            self._byte_tracker = BYTETracker(cfg)

        det = self._detect_tiled(frame) if tiled else self._detect_whole(frame)
        if not len(det):
            return np.empty((0, 4)), []

        # BYTETracker indexes the results object with boolean masks, so it needs
        # a real Boxes (a plain namespace is not subscriptable). Boxes wants
        # rows of x1, y1, x2, y2, conf, cls.
        data = torch.as_tensor(
            np.hstack([det[:, :4], det[:, 4:5], np.zeros((len(det), 1), np.float32)]),
            dtype=torch.float32)
        boxes = Boxes(data, frame.shape[:2])

        out = self._byte_tracker.update(boxes, frame)
        if out is None or not len(out):
            return np.empty((0, 4)), []
        out = np.asarray(out)
        # rows are x1, y1, x2, y2, track_id, conf, cls, idx
        return out[:, :4], [int(t) for t in out[:, 4]]

    def _tracker_cfg(self) -> str:
        """Materialise a ByteTrack YAML with our track_buffer into .cache."""
        cfg = (paths.CACHE_DIR / "trackers")
        cfg.mkdir(parents=True, exist_ok=True)
        path = cfg / "bytetrack_custom.yaml"
        path.write_text(
            # These gate track *creation* independently of our detection conf.
            # At 0.25 a distant worker detected at ~0.20 was found every frame
            # but never became a track, so the back of the room stayed empty.
            # Derive them from conf so lowering conf actually has an effect.
            "tracker_type: bytetrack\n"
            f"track_high_thresh: {max(0.10, self.t.conf):.2f}\n"
            f"track_low_thresh: {max(0.05, self.t.conf * 0.5):.2f}\n"
            f"new_track_thresh: {max(0.10, self.t.conf):.2f}\n"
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
        self._frame_rate = fps
        ppe_stride = (max(1, round(fps * self.p.ppe.sample_seconds))
                      if self._ppe_monitor is not None else 1)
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

            if self.t.tiled_detection:
                # Tile only every Nth frame; cheap whole-frame pass in between.
                # Both feed the same tracker, so IDs survive the gap.
                do_tile = self._should_tile(frame_index, start, self.t.tile_every)
                coords, ids = self._track_tiled(frame, tiled=do_tile)
            else:
                result = self._model.track(
                    frame,
                    persist=True,
                    tracker=tracker_cfg,
                    classes=[PERSON_CLASS],
                    conf=self.t.conf,
                    imgsz=self.t.effective_imgsz(),
                    verbose=False,
                )[0]
                boxes = result.boxes
                if boxes is not None and boxes.id is not None:
                    coords = boxes.xyxy.cpu().numpy()
                    ids = boxes.id.int().cpu().tolist()
                else:
                    coords, ids = np.empty((0, 4)), []

            frame_tracks: dict = {}
            floor_pts: list[tuple[int, tuple[float, float]]] = []

            if len(ids):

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

            ppe_statuses = {}
            if self._ppe_monitor is not None:
                ppe_statuses = self._ppe_monitor.update(
                    frame, ids, coords, ts, (frame_index - start) % ppe_stride == 0)
                for tid, (status, regions) in ppe_statuses.items():
                    segments = self.ppe_segments[tid]
                    if segments and segments[-1][1:] == [frame_index, *status]:
                        segments[-1][1] += 1
                    else:
                        segments.append([frame_index, frame_index + 1, *status])
                    marks = self.ppe_regions[tid]
                    if not marks or marks[-1][1] != regions:
                        marks.append((frame_index, regions))

            if ids:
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
                    # Position + appearance for the reconciliation pass.
                    self.track_points[tid].append(
                        (frame_index, fx, fy, float(y2 - y1)))
                    self.track_boxes[tid].append(
                        (frame_index, x1, y1, x2, y2))
                    if len(self.track_colors[tid]) < 30:
                        ty0 = int(y1 + 0.20 * (y2 - y1))
                        ty1 = int(y1 + 0.55 * (y2 - y1))
                        tx0, tx1 = int(x1), int(x2)
                        torso = frame[max(0, ty0):max(1, ty1),
                                      max(0, tx0):max(1, tx1)]
                        if torso.size:
                            self.track_colors[tid].append(
                                torso.reshape(-1, 3).mean(axis=0))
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
                    if tid in ppe_statuses:
                        frame_tracks[tid]["ppe"], frame_tracks[tid]["ppe_regions"] = ppe_statuses[tid]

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
            # Standing in a corridor but not yet past the idle timer. UNKNOWN
            # dropped this out of the score entirely, so a person parked on the
            # edge of a zone showed no label at all — WAITING keeps them counted.
            return states.WAITING
        if moving_fast:
            return states.REPEATED_MOVEMENT if repeated else states.TRANSIT
        if idle_dur >= self.t.offzone_idle_seconds:
            return states.IDLE
        # Standing outside every work area and not walking anywhere. This used
        # to be UNKNOWN, which the report excludes from the score entirely —
        # so someone loitering off-zone silently cost nothing. WAITING keeps
        # them visible and counted.
        return states.WAITING

    # ---- pose pass ---------------------------------------------------
    def _pose_pass(self, frame, ids, coords, ts) -> dict:
        """Run pose on foreground crops; evaluate rules. Keypoints are mapped
        back to full-frame coordinates for drawing."""
        from .keypoints import Keypoints

        out: dict = {}
        h, w = frame.shape[:2]
        min_h = self.p.pose.min_person_height_px
        imgsz = self.t.effective_sub_imgsz()
        crops, regions = [], []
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
            crops.append(crop)
            regions.append((tid, cx1, cy1))
        batch_size = 8 if imgsz <= 640 else 1
        for start in range(0, len(crops), batch_size):
            results = self._pose_model(crops[start:start + batch_size], conf=self.p.pose.conf,
                                       imgsz=imgsz, verbose=False)
            for res, (tid, cx1, cy1) in zip(results, regions[start:start + batch_size]):
                if res.keypoints is None or len(res.keypoints) == 0:
                    if self._pose_engine:
                        self._pose_engine.reset_track(tid)
                    continue
                kdata = res.keypoints.data.cpu().numpy()
                best = max(range(len(kdata)), key=lambda i: (kdata[i][:, 2] > 0.3).sum())
                kp_local = kdata[best]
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
        # DBSCAN counts the point itself in min_samples, so a group of N needs
        # min_samples=N (not N-1) — using group_min_size directly made whole
        # clusters come back as noise and only some members get flagged.
        labels = DBSCAN(eps=self.t.group_eps_m,
                        min_samples=self.t.group_min_size).fit_predict(pts)
        # Depth sanity: a floor point far from the camera is noisy — a small
        # pixel error at the base maps to metres on the floor — so a distant
        # worker can drift into a near huddle's cluster. People genuinely
        # together are at the same depth, hence a similar apparent box height.
        # Drop any cluster member whose box height is off the cluster's median
        # by more than group_max_height_ratio. (This is the "base-near-head =>
        # different depth => not a group" rule, measured via apparent height.)
        lab_of = dict(zip(ids, labels))
        heights = {tid: tracks[tid]._ctx[6] for tid in ids}   # box_h
        ratio = max(1.0, self.t.group_max_height_ratio)
        cluster_h: dict[int, list[float]] = defaultdict(list)
        for tid, lab in lab_of.items():
            if lab != -1:
                cluster_h[lab].append(heights[tid])
        median_h = {lab: float(np.median(hs)) for lab, hs in cluster_h.items()}
        for tid in ids:
            lab = lab_of[tid]
            if lab == -1:
                continue
            m = median_h.get(lab, 0.0)
            h = heights[tid]
            if m > 0 and (h > m * ratio or h < m / ratio):
                lab_of[tid] = -1          # too different in depth — not grouped

        # Recount cluster sizes after the depth filter so a cluster that lost
        # members below the minimum stops counting as a group.
        labels = [lab_of[t] for t in ids]
        # Keep every member of a cluster, including points DBSCAN calls
        # "border" rather than "core": standing in a huddle is what matters,
        # not whether you happen to be at its centre.
        sizes = Counter(l for l in labels if l != -1)
        big = {l for l, n in sizes.items() if n >= self.t.group_min_size}
        confirmed: set[int] = set()
        for tid, lab in zip(ids, labels):
            st = tracks[tid]
            # Only a genuinely walking person leaves the group; small shuffles
            # while talking used to reset the whole confirmation timer.
            if lab not in big or st.speed_px >= self.t.move_threshold * 2.0:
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
        imgsz = self.t.effective_sub_imgsz()
        crops, candidates = [], []
        for box, tid in zip(coords, ids):
            x1, y1, x2, y2 = map(int, box)
            if (y2 - y1) < self.t.phone_min_person_height_px:
                tracks[tid].phone_since = None
                continue
            crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            if crop.size == 0:
                continue
            crops.append(cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC))
            candidates.append(tid)
        batch_size = 8 if self.t.tiled_detection and imgsz <= 640 else 1
        for start in range(0, len(crops), batch_size):
            results = self._phone_model(crops[start:start + batch_size], classes=[CELLPHONE_CLASS],
                                        imgsz=imgsz, conf=self.t.phone_conf, verbose=False)
            for res, tid in zip(results, candidates[start:start + batch_size]):
                st = tracks[tid]
                if res.boxes is None or not len(res.boxes):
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
            if "ppe" in info:
                ppe.draw_status(frame, (x1, y1, x2, y2), info["ppe"], info["ppe_regions"])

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

    def scene_headcount_series(self) -> dict:
        """Per-frame headcount for the over-time chart: raw + a median-smoothed
        line, plus the expected-staffing threshold. Empty dict if no scene."""
        if not self.scene_raw:
            return {}
        from .smoothing import median_filter_numeric
        frames = [f for f, _, _ in self.scene_raw]
        raw = [hc for _, hc, _ in self.scene_raw]
        smooth = median_filter_numeric(
            [float(v) for v in raw], self.p.scene.median_window)
        return {"frames": frames, "raw": raw, "smooth": smooth,
                "expected": self.p.scene.expected_people, "fps": self.p.fps}

    def _stable_scene_index(self) -> dict[int, tuple[int, str]]:
        """Use the same smoothed count for the banner number and its status."""
        series = self.scene_headcount_series()
        if not series:
            return {}
        expected = series["expected"]
        result = {}
        for fi, count in zip(series["frames"], series["smooth"]):
            headcount = int(count)
            state = states.SCENE_STAFFED if headcount >= expected else states.SCENE_UNDERSTAFFED
            result[fi] = (headcount, state)
        return result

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
        # Re-key onto reconciled ids so the same person is one track everywhere
        # (events_df and the smoothed summary are already reconciled; the raw
        # timeline used to disagree, showing one person as several tracks).
        # timeline_rows are [time_s, track_id, state, work_zone, speed, motion].
        mapping = self.reconcile_tracks()
        rows = [[r[0], mapping.get(r[1], r[1])] + list(r[2:])
                for r in self.timeline_rows]
        return pd.DataFrame(rows,
                            columns=["time_s", "track_id", "state", "work_zone",
                                     "speed", "motion"])

    def tracks_detail_df(self) -> pd.DataFrame:
        """Per-frame reconciled boxes — enough to rebuild the report (real
        crops, reconciliation) later without re-running detection.

        Columns: frame, time_s, track_id (reconciled), x1, y1, x2, y2.
        """
        mapping = self.reconcile_tracks()
        per = 1.0 / self.p.fps
        rows = []
        for tid, seq in self.track_boxes.items():
            cid = mapping.get(tid, tid)
            for f, x1, y1, x2, y2 in seq:
                rows.append([f, round(f * per, 3), cid,
                             round(x1, 1), round(y1, 1),
                             round(x2, 1), round(y2, 1)])
        rows.sort(key=lambda r: (r[0], r[2]))
        return pd.DataFrame(rows, columns=["frame", "time_s", "track_id",
                                           "x1", "y1", "x2", "y2"])

    def ppe_timeline_df(self) -> pd.DataFrame:
        mapping = self.reconcile_tracks()
        rows = [(mapping.get(tid, tid), start, end, round(start / self._frame_rate, 6),
                 round(end / self._frame_rate, 6), round((end - start) / self._frame_rate, 6),
                 helmet, vest)
                for tid, segments in self.ppe_segments.items()
                for start, end, helmet, vest in segments]
        rows.sort(key=lambda row: (row[1], row[0]))
        return pd.DataFrame(rows, columns=ppe.TIMELINE_COLUMNS)

    def events_df(self, ppe_timeline: pd.DataFrame | None = None) -> pd.DataFrame:
        from .smoothing import consolidate_events, segments_from_states
        mapping = self.reconcile_tracks()
        rows = []
        # A track can disappear before another label is observed. The frame
        # sequence bounds each event to the time the track was visible.
        for tid, observations in self.raw_track_states.items():
            if not observations:
                continue
            frames, labels = zip(*observations)
            for span in segments_from_states(frames, labels, self._frame_rate, split_gaps=True):
                if span["state"] in self._activity_events:
                    rows.append([mapping.get(tid, tid), span["state"],
                                 round(span["start_s"], 1), round(span["end_s"], 1),
                                 round(span["duration_s"], 1)])
        sm = self.p.smoothing
        if getattr(sm, "enabled", True):
            rows = consolidate_events(
                rows,
                bridge_gap_s=getattr(sm, "event_bridge_gap_seconds", 1.5),
                min_seconds=getattr(sm, "event_min_seconds", 0.6))
        if self.p.ppe.enabled:
            if ppe_timeline is None:
                ppe_timeline = self.ppe_timeline_df()
            rows.extend(ppe.missing_episodes(ppe_timeline))
        rows.sort(key=lambda row: (row[2], row[0], row[1]))
        return pd.DataFrame(rows,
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

    def reconcile_tracks(self) -> dict[int, int]:
        """Stitch fragmented track IDs back onto one person.

        ByteTrack drops an ID when someone is occluded or briefly missed, then
        assigns a fresh one — the report then shows the same person as several
        one-second "tracks". This pass links fragment B onto fragment A when B
        starts shortly after A ends, near where A left off, at a similar scale
        and torso colour.

        Returns a mapping ``{old_id: canonical_id}`` (identity for unmerged
        tracks). Deliberately conservative: a wrong merge fuses two people's
        time together, which is worse than leaving a fragment separate.
        """
        if self._reconciled is not None:
            return self._reconciled
        r = self.p.reconcile
        ids = [t for t in self.track_points if self.track_points[t]]
        if not r.enabled or len(ids) < 2:
            self._reconciled = {t: t for t in self.track_points}
            return self._reconciled

        span = {t: (self.track_points[t][0], self.track_points[t][-1])
                for t in ids}
        colors = {t: (np.mean(self.track_colors[t], axis=0)
                      if self.track_colors[t] else None) for t in ids}
        # oldest-first so a chain A->B->C collapses onto A
        ids.sort(key=lambda t: span[t][0][0])

        parent = {t: t for t in ids}

        def root(t):
            while parent[t] != t:
                parent[t] = parent[parent[t]]
                t = parent[t]
            return t

        max_gap_f = r.max_gap_seconds * self.p.fps
        for bi, b in enumerate(ids):
            b_start = span[b][0]
            best, best_cost = None, None
            for a in ids[:bi]:
                a_end = span[root(a)][1] if root(a) in span else span[a][1]
                gap = b_start[0] - a_end[0]
                if gap <= 0 or gap > max_gap_f:
                    continue                      # must not overlap in time
                dist = float(np.hypot(b_start[1] - a_end[1],
                                      b_start[2] - a_end[2]))
                # allow more drift the longer the gap, scaled by person size
                budget = r.max_jump_px * (1 + gap / max(1.0, max_gap_f))
                scale = max(a_end[3], b_start[3], 1.0)
                if dist > budget * (scale / 200.0):
                    continue
                if abs(a_end[3] - b_start[3]) > 0.5 * scale:
                    continue                      # very different apparent size
                ca, cb = colors.get(root(a)), colors.get(b)
                cdist = (float(np.linalg.norm(ca - cb))
                         if ca is not None and cb is not None else 0.0)
                if cdist > r.max_color_dist:
                    continue
                cost = dist + cdist * 2.0
                if best_cost is None or cost < best_cost:
                    best, best_cost = root(a), cost
            if best is not None and best != b:
                parent[b] = best

        self._reconciled = {t: root(t) for t in ids}
        return self._reconciled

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
        # Merge fragmented IDs first so one person is one track everywhere.
        mapping = self.reconcile_tracks()
        merged: dict[int, list[tuple[int, str]]] = defaultdict(list)
        for tid, seq in self.raw_track_states.items():
            merged[mapping.get(tid, tid)].extend(seq)

        out: dict[int, tuple[list[int], list[str]]] = {}
        for tid, seq in merged.items():
            seq = sorted(seq, key=lambda fs: fs[0])
            frames = [f for f, _ in seq]
            raw = [s for _, s in seq]
            out[tid] = (frames, smooth_track(frames, raw, self.p.fps, cfg))
        return out

    def _stable_frame_index(self) -> dict[int, dict[int, tuple]]:
        """Build {frame_index: {canonical_tid: (box, state, PPE)}} for the second
        pass: reconciled IDs, temporally smoothed states, EMA-smoothed boxes.

        Merges each canonical track's fragments in frame order so the box EMA
        and the smoothed states line up, then pivots to per-frame for drawing.
        """
        from .smoothing import ema_boxes

        mapping = self.reconcile_tracks()
        # smoothed states are already keyed by canonical id and frame-sorted
        state_at = {tid: dict(zip(frames, sm))
                    for tid, (frames, sm) in self.smoothed_track_states().items()}

        # gather boxes per canonical id, frame-sorted
        merged_ppe: dict[int, list[list]] = defaultdict(list)
        for tid, segments in self.ppe_segments.items():
            merged_ppe[mapping.get(tid, tid)].extend(segments)
        merged_regions: dict[int, list[tuple]] = defaultdict(list)
        for tid, samples in self.ppe_regions.items():
            merged_regions[mapping.get(tid, tid)].extend(samples)
        merged_boxes: dict[int, list[tuple]] = defaultdict(list)
        for tid, seq in self.track_boxes.items():
            merged_boxes[mapping.get(tid, tid)].extend(seq)

        per_frame: dict[int, dict[int, tuple]] = defaultdict(dict)
        for tid, seq in merged_boxes.items():
            seq = sorted(seq, key=lambda r: r[0])
            frames = [r[0] for r in seq]
            raw = [(r[1], r[2], r[3], r[4]) for r in seq]
            smooth = ema_boxes(frames, raw, self.p.smoothing.box_alpha)
            smap = state_at.get(tid, {})
            segments = iter(sorted(merged_ppe.get(tid, [])))
            current = next(segments, None)
            marks = iter(sorted(merged_regions.get(tid, []), key=lambda item: item[0]))
            next_mark = next(marks, None)
            regions = (None, None)
            for fi, box in zip(frames, smooth):
                state = smap.get(fi)
                if state is None:
                    continue
                while current is not None and fi >= current[1]:
                    current = next(segments, None)
                status = tuple(current[2:]) if current is not None and current[0] <= fi else None
                while next_mark is not None and fi >= next_mark[0]:
                    _, regions = next_mark
                    next_mark = next(marks, None)
                per_frame[fi][tid] = (box, state, status, regions)
        return per_frame

    def render_stabilized(self, video_path: str | None = None):
        """Yield (frame_index, progress, annotated BGR frame) re-drawn from the
        smoothed, reconciled results — the stable clip with no box jitter or
        state flicker. Requires a completed :meth:`run`."""
        index = self._stable_frame_index()
        video = video_path or self.p.video_path
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start = max(0, self.p.process_range.start_frame)
        end = self.p.process_range.end_frame
        end = total if end < 0 else min(end, total)
        span = max(1, end - start)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

        scene_at = self._stable_scene_index() if self.p.scene.enabled else {}

        fi = start
        while fi < end:
            ok, frame = cap.read()
            if not ok:
                break
            frame_tracks = {}
            for tid, (box, state, status, regions) in index.get(fi, {}).items():
                info = {"box": tuple(int(v) for v in box), "state": state, "keypoints": None}
                if status is not None:
                    info.update(ppe=status, ppe_regions=regions)
                frame_tracks[tid] = info
            self._annotate(frame, frame_tracks)
            if fi in scene_at:
                self._annotate_scene(frame, (fi, *scene_at[fi]))
            yield fi, (fi - start + 1) / span, frame
            fi += 1
        cap.release()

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
    video_path = None
    t0 = time.time()
    last = 0
    try:
        for fr in pipe.run(draw=write_video):
            if write_video:
                if writer is None:
                    h, w = fr.frame.shape[:2]
                    writer, video_path = open_writer(out / "annotated.mp4", profile.fps, w, h)
                    if writer is None:
                        raise RuntimeError(f"Cannot open a video writer in {out}")
                writer.write(fr.frame)
            if progress_cb and fr.frame_index - last >= 15:
                progress_cb(fr.progress)
                last = fr.frame_index
    finally:
        if writer is not None:
            writer.release()

    tl = pipe.timeline_df(); tl.to_csv(out / "timeline.csv", index=False)
    ppe_timeline = pipe.ppe_timeline_df() if profile.ppe.enabled else None
    ev = pipe.events_df(ppe_timeline)
    ev.to_csv(out / "events.csv", index=False)
    ppe_paths = (ppe.write_tables(out, profile, ppe_timeline, ev)
                 if ppe_timeline is not None else {})
    # per-frame reconciled boxes: lets a report be rebuilt later with real
    # person crops and reconciliation, no re-detection needed.
    pipe.tracks_detail_df().to_csv(out / "tracks_detail.csv", index=False)
    sm = pipe.summary_df(); sm.to_csv(out / "track_summary.csv", index=False)
    pipe.smoothed_summary_df().to_csv(out / "track_summary_smoothed.csv",
                                      index=False)
    scene_csv = None
    if profile.scene.enabled:
        scene_csv = out / "scene_timeline.csv"
        pipe.scene_timeline_df().to_csv(scene_csv, index=False)
    from .report import build_report
    report_path = build_report(pipe, profile, out / "report.html", ev,
                               video_name=video_path.name if video_path else None,
                               ppe_timeline=ppe_timeline)
    return {
        "output_dir": str(out),
        "annotated": str(video_path) if video_path else None,
        "timeline": str(out / "timeline.csv"),
        "tracks_detail": str(out / "tracks_detail.csv"),
        "events": str(out / "events.csv"),
        "summary": str(out / "track_summary.csv"),
        "scene": str(scene_csv) if scene_csv else None,
        "report": str(report_path),
        **ppe_paths,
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
    ap.add_argument("--ppe", action=argparse.BooleanOptionalAction, default=None,
                    help="enable or disable helmet and safety vest checks")
    ap.add_argument("--ppe-weights", help="PPE model filename in models/ or absolute path")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        ap.error(f"Cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 18.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    name = args.preset or preset_mod.get_last_preset()
    profile = None
    if name:
        try:
            profile, _ = preset_mod.load_preset(name)
            profile.video_path = str(Path(args.video).resolve())
            profile.fps, profile.width, profile.height = fps, w, h
            print(f"Using preset '{name}'.")
        except Exception as e:
            print(f"Could not load preset '{name}': {e}")
    if profile is None:
        profile = new_profile(args.video, fps, w, h)
        print("No preset found; running with defaults and NO zones "
              "(everything will be off-zone). Use the admin GUI to mark zones "
              "and save a preset.")
    if args.start is not None:
        profile.process_range.start_frame = args.start
    if args.end is not None:
        profile.process_range.end_frame = args.end
    if args.ppe is not None:
        profile.ppe.enabled = args.ppe
    if args.ppe_weights:
        profile.ppe.weights = args.ppe_weights

    res = analyze(profile, write_video=not args.no_video,
                  progress_cb=lambda p: print(f"\r{p*100:5.1f}%", end=""))
    print("\nDone in", res["seconds"], "s")
    for k, v in res.items():
        if k != "seconds":
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
