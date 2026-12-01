"""Analysis settings container (``Profile``).

A profile bundles everything needed to analyse one camera/video: work zones,
the floor perspective transform, tuning thresholds, pose rules, scene staffing
and the default processing range. It is the in-memory settings object; on-disk
persistence is handled by :mod:`shopfloor.preset` (named global presets), not
per-video files.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

# COCO class ids used by the pretrained YOLO detection model.
PERSON_CLASS = 0
CELLPHONE_CLASS = 67

# Detection-quality presets: (main imgsz, sub-model imgsz). Larger = more
# accurate on small/distant people and finer phone/pose detail, but slower.
# "custom" keeps whatever imgsz the user set by hand.
QUALITY_PRESETS: dict[str, tuple[int, int]] = {
    "fast": (640, 384),
    "balanced": (1280, 640),
    "high": (1536, 960),
    "maximum": (1920, 1280),
}
QUALITY_ORDER = ["fast", "balanced", "high", "maximum", "custom"]


@dataclass
class Zone:
    """A named work area in pixel coords.

    Zones are polygons: ``points`` is a list of ``[x, y]`` vertices in image
    space. ``x/y/w/h`` hold the axis-aligned bounding box, kept in sync for
    legacy readers and quick rejection. Older profiles saved as a bare
    rectangle (no ``points``) still load — ``from_dict`` synthesises the four
    corner points so everything downstream can treat every zone as a polygon.
    """

    x: int
    y: int
    w: int
    h: int
    name: str = "workstation"
    kind: str = "work"  # "work" | "walkway" | "neutral"
    points: list[list[float]] = field(default_factory=list)

    def __post_init__(self):
        # A rectangle with no explicit polygon becomes its 4 corners; a polygon
        # with no bbox gets one computed from its points. Either way we end up
        # with both representations populated and consistent.
        if not self.points:
            self.points = [
                [self.x, self.y], [self.x + self.w, self.y],
                [self.x + self.w, self.y + self.h], [self.x, self.y + self.h],
            ]
        else:
            xs = [p[0] for p in self.points]
            ys = [p[1] for p in self.points]
            self.x, self.y = int(min(xs)), int(min(ys))
            self.w, self.h = int(max(xs) - min(xs)), int(max(ys) - min(ys))

    def contains(self, px: float, py: float) -> bool:
        # Quick bbox reject first, then a ray-cast point-in-polygon test.
        if not (self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h):
            return False
        pts = self.points
        n = len(pts)
        if n < 3:
            return True  # degenerate; bbox already matched
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = pts[i]
            xj, yj = pts[j]
            if ((yi > py) != (yj > py)) and (
                px < (xj - xi) * (py - yi) / (yj - yi + 1e-9) + xi
            ):
                inside = not inside
            j = i
        return inside


@dataclass
class FloorTransform:
    """Perspective mapping from image pixels to approximate floor metres.

    ``src_points`` are 4 image points (near-left, near-right, far-right,
    far-left); ``dst_points`` are their real-world metre coordinates.
    When ``enabled`` is False the pipeline falls back to pixel-based,
    height-normalised speed and skips grouping/trajectory-in-metres.
    """

    enabled: bool = False
    src_points: list[list[float]] = field(default_factory=list)
    dst_points: list[list[float]] = field(
        default_factory=lambda: [[0.0, 20.0], [12.0, 20.0], [12.0, 0.0], [0.0, 0.0]]
    )


@dataclass
class Thresholds:
    # detection / tracking
    # (calibrated on the shop clip: conf 0.20 gives same person count as 0.12
    #  with less machine-noise risk; imgsz 1280 finds all but the tiniest rear
    #  workers — raise to 1536 to chase those.)
    conf: float = 0.20
    imgsz: int = 1280
    # sub-model inference size for pose/phone crops (higher = more detail on
    # distant workers, slower). Driven by the quality preset.
    sub_imgsz: int = 640
    # detection-quality preset: "fast" | "balanced" | "high" | "maximum" |
    # "custom". Anything but "custom" overrides imgsz/sub_imgsz from QUALITY_PRESETS.
    # "high" (1536) by default: measured on a real shop-floor frame, 1280 misses
    # people ~60px tall at the back of the room while 1536 finds them at the
    # same confidence. Image size — not a lower conf — is what recovers them.
    quality: str = "high"
    # Tiled detection: split each frame into overlapping tiles and detect on
    # each, so distant people are large relative to their tile. Costs
    # rows*cols forward passes per frame, so it is off unless asked for.
    tiled_detection: bool = False
    tile_rows: int = 2
    tile_cols: int = 2           # 4 passes/frame, not 6; keeps most of the reach
    tile_overlap: float = 0.25   # fraction of a tile, so people on seams survive
    # Tiling every frame is the cost driver. Tile once every N frames and run a
    # single whole-frame pass on the frames in between; the same ByteTracker
    # carries IDs across both, so a distant worker seen on a tiled frame keeps
    # its track through the cheap frames. 1 = tile every frame (old behaviour).
    tile_every: int = 3
    # Run all of a frame's tiles through the detector in ONE batched call
    # instead of a Python loop of single-image calls. Big GPU speedup, same
    # results. Turn off if a small GPU runs out of memory on the batch.
    tile_batch: bool = True
    tracker: str = "bytetrack.yaml"
    track_buffer: int = 60
    # motion / idle
    # (calibrated: median box motion ratio ~0.023, p75 ~0.072 — 0.045 sits
    #  between so standing/compression-noise isn't flagged active while real
    #  work is. norm-speed p70 ~0.10 => walking.)
    move_threshold: float = 0.10       # height-normalised px speed (fallback)
    speed_mps: float = 0.35            # floor speed for WALKING (transform on)
    motion_threshold: float = 0.045    # fraction of changed pixels in the box
    idle_seconds: float = 45.0
    offzone_idle_seconds: float = 60.0
    # grouping
    # 1.2m only linked people almost shoulder-to-shoulder; a normal standing
    # huddle spans wider, so members on the far side were left out.
    group_eps_m: float = 1.8
    group_min_size: int = 2
    group_confirm_seconds: float = 5.0
    # Depth sanity for grouping. People truly standing together are at nearly
    # the same distance from the camera, so their boxes are a similar height on
    # screen. If one person's base appears near another's head, one is much
    # closer — their apparent heights differ a lot. A cluster member whose box
    # height is off the cluster's median by more than this ratio is dropped, so
    # a far worker no longer joins a near huddle through a noisy floor point.
    group_max_height_ratio: float = 1.6
    # trajectory (repeated movement)
    traj_window_seconds: float = 30.0
    traj_min_path_m: float = 8.0
    traj_max_efficiency: float = 0.25
    # phone
    phone_enabled: bool = True
    phone_min_person_height_px: int = 180
    phone_conf: float = 0.12
    phone_confirm_seconds: float = 2.0

    def apply_quality(self) -> None:
        """Resolve imgsz/sub_imgsz from the quality preset (no-op for 'custom')."""
        preset = QUALITY_PRESETS.get(self.quality)
        if preset is not None:
            self.imgsz, self.sub_imgsz = preset

    def effective_imgsz(self) -> int:
        p = QUALITY_PRESETS.get(self.quality)
        return p[0] if p else self.imgsz

    def effective_sub_imgsz(self) -> int:
        p = QUALITY_PRESETS.get(self.quality)
        return p[1] if p else self.sub_imgsz


@dataclass
class ProcessRange:
    """Default frame range for a run. -1 end means 'to end of video'."""

    start_frame: int = 0
    end_frame: int = -1


#: Selectable YOLO weights, smallest -> largest. Bigger models find small,
#: distant people far more reliably at the cost of speed; the weights are
#: downloaded by ultralytics on first use if not already in models/.
#: YOLO26 is the newer family and generally beats the same-size YOLO11 on
#: small/distant objects, which is our weak spot. YOLO11 is kept because it is
#: the better-proven fallback if a v26 weight misbehaves.
DETECT_MODELS = [
    ("yolo26n.pt", "Nano — fastest, weakest on distant people"),
    ("yolo26m.pt", "Medium — recommended for far workers"),
    ("yolo26l.pt", "Large — stronger, slower"),
    ("yolo26x.pt", "X-Large — strongest, slowest"),
]
POSE_MODELS = [
    ("yolo26n-pose.pt", "Nano — fastest, weakest on distant people"),
    ("yolo26m-pose.pt", "Medium — recommended for far workers"),
    ("yolo26l-pose.pt", "Large — stronger, slower"),
    ("yolo26x-pose.pt", "X-Large — strongest, slowest"),
]


@dataclass
class PoseSettings:
    """Pose model + user rules. Rules stored as plain dicts here; the pipeline
    hydrates them into PoseRule objects (avoids a circular import)."""

    enabled: bool = True
    # Medium by default: nano misses small/distant people badly on a wide
    # shop-floor view, which is exactly the case that matters here.
    pose_weights: str = "yolo26m-pose.pt"
    # Gate on person height in px. 160 only caught near-camera people; 80
    # reaches mid/back-of-floor workers, which is usually what you want on a
    # wide shop-floor view. Lower it further if the back of the room matters
    # more than keypoint reliability.
    min_person_height_px: int = 80
    conf: float = 0.20                # smaller/distant people score lower
    draw_skeleton: bool = True
    rules: list[dict] = field(default_factory=list)   # PoseRule.to_dict()


@dataclass
class SmoothingSettings:
    enabled: bool = True
    median_window: int = 5
    min_state_seconds: float = 1.0
    bridge_gap_seconds: float = 1.0
    # Notable-event consolidation. Events are opened/closed off the *raw*
    # per-frame state, so a jittery signal (e.g. REPEATED_MOVEMENT blinking
    # on/off) emits a burst of 0.1s fragments. These merge fragments of the
    # same (track, kind) separated by a small gap, then drop anything still
    # too short to be a real occurrence.
    event_bridge_gap_seconds: float = 1.5
    event_min_seconds: float = 0.6
    # EMA weight for the new box each frame in the stabilized clip. Lower =
    # steadier boxes (more lag), higher = snappier (more jitter). 0.4 keeps
    # boxes calm while still following real movement.
    box_alpha: float = 0.4


@dataclass
class SceneSettings:
    """Whole-scene (floor-level) staffing check, independent of per-person
    states. Each frame the total number of detected people is compared to
    ``expected_people``: fewer than that flags the scene UNDERSTAFFED for that
    moment. The resulting timeline is smoothed with its own window so brief
    detection dropouts don't create flicker."""

    enabled: bool = True
    expected_people: int = 1
    # own smoothing so the scene timeline can be steadier than per-track
    median_window: int = 9
    min_state_seconds: float = 3.0


def default_priority() -> list[str]:
    """Default override order (earlier = wins). Pose labels are inserted
    by the GUI when rules are added; these are the built-in behaviours."""
    return [
        # Specific, high-confidence poses first — they describe what a person
        # is actually doing and must beat the generic motion states below.
        "ARMS_RAISED", "SQUATTING", "BENDING_OVER", "CROUCHING",
        # Distraction signals next: seeing a phone is more informative than
        # "they were moving", so it should not be masked by WORKING.
        "POSSIBLE_PHONE_CALL", "POSSIBLE_PHONE_LOOK",
        "POSSIBLE_PHONE_INTERACTION",
        "GROUP_INTERACTION", "REPEATED_MOVEMENT",
        # Generic motion-derived states, most specific to least.
        "WAITING", "WORKING", "TRANSIT", "IDLE",
        "UNKNOWN",
    ]


#: The three buckets every label falls into. Everything the report says about
#: productivity reduces to this split; NEUTRAL is excluded from the ratio
#: entirely (shown, but it neither helps nor hurts the score).
PRODUCTIVE = "productive"
UNPRODUCTIVE = "unproductive"
NEUTRAL = "neutral"
CLASSES = (PRODUCTIVE, UNPRODUCTIVE, NEUTRAL)


def default_classification() -> dict[str, str]:
    """Default productive/unproductive call for the built-in labels.

    Pose labels added later are *not* seeded here — the GUI merges them in as
    NEUTRAL so a new rule never silently counts as work."""
    return {
        "WORKING": PRODUCTIVE,
        "TRANSIT": PRODUCTIVE,
        "CROUCHING": PRODUCTIVE,
        "ARMS_RAISED": PRODUCTIVE,
        # Hands-on postures over a machine or at floor level — this is work.
        "BENDING_OVER": PRODUCTIVE,
        "SQUATTING": PRODUCTIVE,
        "POSSIBLE_PHONE_CALL": UNPRODUCTIVE,
        "POSSIBLE_PHONE_LOOK": UNPRODUCTIVE,
        "POSSIBLE_PHONE_INTERACTION": UNPRODUCTIVE,
        # People clustered together on a shop floor are usually collaborating
        # (handover, joint task, instruction) — treating that as slacking is
        # the wrong default. Flip it per-site if your floor differs.
        "GROUP_INTERACTION": PRODUCTIVE,
        "REPEATED_MOVEMENT": UNPRODUCTIVE,
        "WAITING": UNPRODUCTIVE,
        "IDLE": UNPRODUCTIVE,
        "UNKNOWN": NEUTRAL,
    }


#: Sensible defaults for the built-in pose-rule labels, so a freshly loaded
#: preset is usable without hand-classifying every row. CROUCHING and
#: ARMS_RAISED are hands-on shop-floor actions — they read as work.
_POSE_DEFAULTS = {
    "CROUCHING": PRODUCTIVE,
    "ARMS_RAISED": PRODUCTIVE,
}


def _to_v26(weights: str) -> str:
    """Map a legacy yolo11 weight name onto its yolo26 equivalent, keeping the
    size. Sizes we no longer offer (s) fall back to the nearest we do."""
    # nano/small were the old defaults nobody actually chose, and nano is
    # exactly what makes distant workers get missed — lift those to medium.
    if weights in ("yolo11n.pt", "yolo11s.pt"):
        return "yolo26m.pt"
    if weights in ("yolo11n-pose.pt", "yolo11s-pose.pt"):
        return "yolo26m-pose.pt"
    return weights.replace("yolo11", "yolo26")


def default_pose_class(label: str) -> str:
    """Best-guess class for a label with no stored decision. Known pose labels
    get a real default; anything genuinely custom stays NEUTRAL, since we
    cannot know whether a user's own rule means work."""
    if label in _POSE_DEFAULTS:
        return _POSE_DEFAULTS[label]
    if label.startswith("POSSIBLE_PHONE"):
        return UNPRODUCTIVE
    return NEUTRAL


@dataclass
class ReconcileSettings:
    """Post-run stitching of fragmented track IDs onto one person.

    ByteTrack starts a new ID after an occlusion, so one person can appear as
    several short "tracks". These bounds are deliberately tight — merging two
    different people is worse than leaving a fragment split."""

    enabled: bool = True
    max_gap_seconds: float = 3.0    # longest disappearance still linked
    max_jump_px: float = 120.0      # drift budget, scaled by person size + gap
    max_color_dist: float = 60.0    # torso mean-BGR distance (0-441)


@dataclass
class PPEConfig:
    enabled: bool = False
    weights: str = "buildvision-hazards-v0.3.pt"
    imgsz: int = 416
    min_person_height_px: int = 90
    sample_seconds: float = 0.22
    confirm_seconds: float = 0.45
    max_evidence_gap_seconds: float = 0.65
    helmet_present_conf: float = 0.32
    helmet_missing_conf: float = 0.28
    vest_present_conf: float = 0.50
    vest_missing_conf: float = 0.35
    confidence_margin: float = 0.07


@dataclass
class Profile:
    video_path: str = ""
    video_key: str = ""
    fps: float = 18.0
    width: int = 1920
    height: int = 1080
    zones: list[Zone] = field(default_factory=list)
    floor: FloorTransform = field(default_factory=FloorTransform)
    thresholds: Thresholds = field(default_factory=Thresholds)
    process_range: ProcessRange = field(default_factory=ProcessRange)
    pose: PoseSettings = field(default_factory=PoseSettings)
    smoothing: SmoothingSettings = field(default_factory=SmoothingSettings)
    scene: SceneSettings = field(default_factory=SceneSettings)
    reconcile: ReconcileSettings = field(default_factory=ReconcileSettings)
    priority: list[str] = field(default_factory=default_priority)
    classification: dict[str, str] = field(default_factory=default_classification)
    model_weights: str = "yolo26m.pt"
    phone_model_weights: str = "yolo26m.pt"
    ppe: PPEConfig = field(default_factory=PPEConfig)

    # ---- persistence -------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Profile":
        d = dict(d)
        d["zones"] = [Zone(**z) for z in d.get("zones", [])]
        d["floor"] = FloorTransform(**d.get("floor", {}))
        th = dict(d.get("thresholds", {}))
        # "balanced" (1280) was the old default and demonstrably loses the
        # people at the back of the room — lift those presets to "high".
        if th.get("quality") == "balanced":
            th.pop("quality")
            th.pop("imgsz", None)
            th.pop("sub_imgsz", None)
        d["thresholds"] = Thresholds(**th)
        d["thresholds"].apply_quality()
        d["process_range"] = ProcessRange(**d.get("process_range", {}))
        pose_d = dict(d.get("pose", {}))
        # 160px was the old default and only caught near-camera people. Presets
        # still carrying it never had the value chosen deliberately, so move
        # them to the wider default; anything else the user set is respected.
        if pose_d.get("min_person_height_px") == 160:
            pose_d.pop("min_person_height_px")
        # We now ship YOLO26 only. Migrate any YOLO11 weight from an older
        # preset to the same size in v26, keeping the user's size choice.
        if str(pose_d.get("pose_weights", "")).startswith("yolo11"):
            pose_d["pose_weights"] = _to_v26(pose_d["pose_weights"])
        d["pose"] = PoseSettings(**pose_d)
        for key in ("model_weights", "phone_model_weights"):
            if str(d.get(key, "")).startswith("yolo11"):
                d[key] = _to_v26(d[key])
        d["smoothing"] = SmoothingSettings(**d.get("smoothing", {}))
        d["scene"] = SceneSettings(**d.get("scene", {}))
        d["reconcile"] = ReconcileSettings(**d.get("reconcile", {}))
        d["ppe"] = PPEConfig(**d.get("ppe", {}))
        d.setdefault("priority", default_priority())
        # Older presets predate classification. Seed the built-in defaults, let
        # anything stored win, and default any remaining label (custom poses)
        # to NEUTRAL rather than guessing that it means work.
        cls_map = default_classification()
        for lab, stored in (d.get("classification") or {}).items():
            # A stored NEUTRAL on a built-in label means "never decided" (early
            # presets were written before defaults existed) — keep the sensible
            # default rather than silently dropping it out of the score. An
            # explicit productive/unproductive choice always wins.
            if stored == NEUTRAL and lab in cls_map:
                continue
            cls_map[lab] = stored
        for lab in d["priority"]:
            cls_map.setdefault(lab, default_pose_class(lab))
        d["classification"] = cls_map
        return cls(**d)


def video_key_for(video_path: str | Path) -> str:
    """Stable, human-readable key derived from a video path (stem + short hash
    of the absolute path). Still used to give a Profile a unique id even though
    persistence now happens through named presets, not per-video files."""
    p = Path(video_path)
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", p.stem)[:60]
    digest = hashlib.sha1(str(p.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"{stem}__{digest}"


def new_profile(video_path: str | Path, fps: float, width: int, height: int) -> Profile:
    return Profile(
        video_path=str(Path(video_path).resolve()),
        video_key=video_key_for(video_path),
        fps=fps,
        width=width,
        height=height,
    )
