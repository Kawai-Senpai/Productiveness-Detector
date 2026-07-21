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
    quality: str = "balanced"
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
    group_eps_m: float = 1.2
    group_min_size: int = 2
    group_confirm_seconds: float = 5.0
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


@dataclass
class PoseSettings:
    """Pose model + user rules. Rules stored as plain dicts here; the pipeline
    hydrates them into PoseRule objects (avoids a circular import)."""

    enabled: bool = False
    pose_weights: str = "yolo11n-pose.pt"
    min_person_height_px: int = 160   # only run pose on large/near people
    conf: float = 0.25
    draw_skeleton: bool = True
    rules: list[dict] = field(default_factory=list)   # PoseRule.to_dict()


@dataclass
class SmoothingSettings:
    enabled: bool = True
    median_window: int = 5
    min_state_seconds: float = 1.0
    bridge_gap_seconds: float = 1.0


@dataclass
class SceneSettings:
    """Whole-scene (floor-level) staffing check, independent of per-person
    states. Each frame the total number of detected people is compared to
    ``expected_people``: fewer than that flags the scene UNDERSTAFFED for that
    moment. The resulting timeline is smoothed with its own window so brief
    detection dropouts don't create flicker."""

    enabled: bool = False
    expected_people: int = 1
    # own smoothing so the scene timeline can be steadier than per-track
    median_window: int = 9
    min_state_seconds: float = 3.0


def default_priority() -> list[str]:
    """Default override order (earlier = wins). Pose labels are inserted
    by the GUI when rules are added; these are the built-in behaviours."""
    return [
        "POSSIBLE_PHONE_CALL", "POSSIBLE_PHONE_LOOK",
        "POSSIBLE_PHONE_INTERACTION", "GROUP_INTERACTION",
        "REPEATED_MOVEMENT", "WAITING", "WORKING", "TRANSIT",
        "IDLE", "UNKNOWN",
    ]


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
    priority: list[str] = field(default_factory=default_priority)
    model_weights: str = "yolo11n.pt"
    phone_model_weights: str = "yolo11n.pt"

    # ---- persistence -------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Profile":
        d = dict(d)
        d["zones"] = [Zone(**z) for z in d.get("zones", [])]
        d["floor"] = FloorTransform(**d.get("floor", {}))
        d["thresholds"] = Thresholds(**d.get("thresholds", {}))
        d["process_range"] = ProcessRange(**d.get("process_range", {}))
        d["pose"] = PoseSettings(**d.get("pose", {}))
        d["smoothing"] = SmoothingSettings(**d.get("smoothing", {}))
        d["scene"] = SceneSettings(**d.get("scene", {}))
        d.setdefault("priority", default_priority())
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
