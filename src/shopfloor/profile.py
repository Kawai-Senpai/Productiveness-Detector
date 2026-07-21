"""Per-video profiles.

A profile bundles everything needed to analyse one camera/video:
work zones, the floor perspective transform, tuning thresholds and the
default processing range. Profiles are stored as JSON under ``profiles/``
and auto-selected by a key derived from the video filename, so re-opening
the same video restores your setup.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import paths

PROFILE_DIR = paths.PROFILES_DIR

# COCO class ids used by the pretrained YOLO detection model.
PERSON_CLASS = 0
CELLPHONE_CLASS = 67


@dataclass
class Zone:
    """A named rectangular work area, stored in pixel coords (x, y, w, h)."""

    x: int
    y: int
    w: int
    h: int
    name: str = "workstation"
    kind: str = "work"  # "work" | "walkway" | "neutral"

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h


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
    conf: float = 0.12
    imgsz: int = 1280
    tracker: str = "bytetrack.yaml"
    track_buffer: int = 60
    # motion / idle
    move_threshold: float = 0.10       # height-normalised px speed (fallback)
    speed_mps: float = 0.35            # floor speed for WALKING (transform on)
    motion_threshold: float = 0.025    # fraction of changed pixels in the box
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


@dataclass
class ProcessRange:
    """Default frame range for a run. -1 end means 'to end of video'."""

    start_frame: int = 0
    end_frame: int = -1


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
        return cls(**d)

    def save(self, directory: Path = PROFILE_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.video_key}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path


def video_key_for(video_path: str | Path) -> str:
    """Stable, human-readable key for a video used to name its profile.

    Uses the filename stem plus a short hash of the absolute path so two
    different videos that share a filename don't collide.
    """
    p = Path(video_path)
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", p.stem)[:60]
    digest = hashlib.sha1(str(p.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"{stem}__{digest}"


def load_profile(video_path: str | Path, directory: Path = PROFILE_DIR) -> Profile | None:
    """Return the saved profile for this video, or None if none exists."""
    key = video_key_for(video_path)
    path = directory / f"{key}.json"
    if not path.exists():
        return None
    return Profile.from_dict(json.loads(path.read_text()))


def new_profile(video_path: str | Path, fps: float, width: int, height: int) -> Profile:
    return Profile(
        video_path=str(Path(video_path).resolve()),
        video_key=video_key_for(video_path),
        fps=fps,
        width=width,
        height=height,
    )
