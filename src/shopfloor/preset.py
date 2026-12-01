"""Global presets and app state.

A *preset* is a named, camera-agnostic bundle of ALL settings — everything a
:class:`~shopfloor.profile.Profile` holds (tuning, quality, zones, floor, pose
rules, priority, scene, smoothing) plus the recent-video list/order. Unlike a
per-video profile (auto-keyed to one clip), a preset is chosen by name and can
be reused across sessions and videos.

Presets live in ``presets/<name>.json``. A tiny ``data/app_state.json`` remembers
the last-used preset (auto-loaded on startup) and the recent-video list.

Zones and the floor transform are pixel coordinates tied to a specific camera
view; a preset carrying them assumes your videos share that fixed view.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from . import paths
from .profile import Profile

PRESET_DIR = paths.PRESETS_DIR
_STATE_PATH = paths.DATA_DIR / "app_state.json"


def _safe_name(name: str) -> str:
    """Filesystem-safe preset name (used as the JSON filename stem)."""
    cleaned = re.sub(r"[^A-Za-z0-9 ._-]", "_", name).strip() or "preset"
    return cleaned[:80]


def preset_path(name: str) -> Path:
    return PRESET_DIR / f"{_safe_name(name)}.json"


def save_preset(name: str, profile: Profile,
                recent_videos: list[str] | None = None) -> Path:
    """Persist ``profile`` (all settings + zones/floor) as a named preset,
    plus an optional recent-video list, and mark it as last-used."""
    PRESET_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        "name": name,
        "profile": profile.to_dict(),
        "recent_videos": list(recent_videos or []),
    }
    path = preset_path(name)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    set_last_preset(name)
    return path


def load_preset(name: str) -> tuple[Profile, list[str]]:
    """Return (Profile, recent_videos) for a named preset. Raises if missing."""
    data = json.loads(preset_path(name).read_text(encoding="utf-8"))
    prof = Profile.from_dict(data.get("profile", {}))
    recent = list(data.get("recent_videos", []))

    # Presets can be shared between machines, but historically saved absolute
    # paths.  If a bundled clip has moved with the project, reconnect it by
    # filename instead of leaving the GUI with a stale, invisible selection.
    def resolve_video(path: str) -> str:
        candidate = Path(path)
        if candidate.is_file():
            return str(candidate.resolve())
        bundled = paths.INPUTS_DIR / path.replace("\\", "/").rsplit("/", 1)[-1]
        return str(bundled.resolve()) if bundled.is_file() else path

    prof.video_path = resolve_video(prof.video_path)
    recent = [resolve_video(path) for path in recent]
    return prof, recent


def list_presets() -> list[str]:
    """Preset names, most-recently-modified first."""
    if not PRESET_DIR.exists():
        return []
    files = sorted(PRESET_DIR.glob("*.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.stem for p in files]


def delete_preset(name: str) -> None:
    p = preset_path(name)
    if p.exists():
        p.unlink()


# ---- app state (last-used preset, recent videos) --------------------
def _read_state() -> dict:
    if not _STATE_PATH.exists():
        return {}
    try:
        return json.loads(_STATE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _write_state(state: dict) -> None:
    _STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def set_last_preset(name: str) -> None:
    state = _read_state()
    state["last_preset"] = name
    _write_state(state)


def get_last_preset() -> str | None:
    """The preset to auto-load on startup, if it still exists."""
    name = _read_state().get("last_preset")
    if name and preset_path(name).exists():
        return name
    return None
