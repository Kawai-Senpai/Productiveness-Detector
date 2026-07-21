"""Observable behaviour states and their advisory productivity mapping.

The pipeline emits *observable behaviours*. Mapping them to
productive/review/unknown is advisory only and lives here so it can be
changed without touching detection logic. We deliberately never emit an
"UNPRODUCTIVE" verdict -- the camera cannot know intent.
"""

from __future__ import annotations

# Behaviour states (superset; simple runs use the first five).
WORKING = "WORKING"                       # in work zone, active/recently active
WAITING = "WAITING"                       # in work zone, stationary > idle_seconds
TRANSIT = "TRANSIT"                       # moving through the shop
IDLE = "IDLE"                             # stationary outside zones > idle_seconds
GROUP_INTERACTION = "GROUP_INTERACTION"   # >=2 people close & slow for a while
REPEATED_MOVEMENT = "REPEATED_MOVEMENT"   # long path, low efficiency, off-zone
POSSIBLE_PHONE = "POSSIBLE_PHONE_INTERACTION"
UNKNOWN = "UNKNOWN"                        # occluded / low conf / ambiguous

ALL_STATES = [
    WORKING,
    WAITING,
    TRANSIT,
    IDLE,
    GROUP_INTERACTION,
    REPEATED_MOVEMENT,
    POSSIBLE_PHONE,
    UNKNOWN,
]

# Whole-scene (floor-level) staffing states. Independent of the per-track
# states above: computed from the total headcount vs an expected minimum.
SCENE_STAFFED = "STAFFED"
SCENE_UNDERSTAFFED = "UNDERSTAFFED"
SCENE_STATES = [SCENE_STAFFED, SCENE_UNDERSTAFFED]

SCENE_COLORS = {
    SCENE_STAFFED: (0, 200, 0),
    SCENE_UNDERSTAFFED: (0, 0, 255),
}

# BGR colours for annotation.
COLORS = {
    WORKING: (0, 200, 0),
    WAITING: (0, 165, 255),
    TRANSIT: (255, 170, 0),
    IDLE: (0, 0, 255),
    GROUP_INTERACTION: (200, 100, 255),
    REPEATED_MOVEMENT: (0, 100, 255),
    POSSIBLE_PHONE: (255, 0, 255),
    UNKNOWN: (160, 160, 160),
}

# Advisory mapping used only in reporting. Never a hard verdict.
PRODUCTIVITY_MAPPING = {
    WORKING: "productive",
    TRANSIT: "productive",
    WAITING: "review",
    GROUP_INTERACTION: "review",
    IDLE: "review",
    REPEATED_MOVEMENT: "review",
    POSSIBLE_PHONE: "review",
    UNKNOWN: "unknown",
}
