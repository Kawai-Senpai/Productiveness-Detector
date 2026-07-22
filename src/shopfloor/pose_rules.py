"""Pose-rule engine: user-defined poses -> event labels.

A :class:`PoseRule` is a named set of :class:`Condition`s combined with AND/OR.
Each condition evaluates a *measure* on a person's keypoints against a
threshold. Rules carry a ``min_seconds`` so momentary flickers don't fire, and
an output ``label`` (e.g. ``POSSIBLE_PHONE_CALL``). Presets are ordinary rules
so the GUI's custom builder and the shipped presets share one evaluator.

Everything is data (dataclasses that round-trip to JSON) so rules live in the
per-video profile and can be built/edited in the GUI.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .keypoints import Keypoints

# ---- available measures -------------------------------------------------
# Each measure maps to a callable (Keypoints, params) -> float | bool | None.
# "params" lets a measure be parameterised (e.g. which side, which joints).

MEASURES = {
    # distances (normalised by torso size)
    "wrist_to_head": "Wrist→head distance (side)",
    "wrist_to_ear": "Wrist→ear distance (side)",
    "norm_distance": "Distance between two keypoints (a,b)",
    # angles (degrees)
    "elbow_angle": "Elbow bend angle (side)",
    "knee_angle": "Knee bend angle (side)",
    "joint_angle": "Angle at joint b of a-b-c (a,b,c)",
    # postural
    "hip_height_ratio": "Hip-above-ankle / torso (low = crouch)",
    "torso_lean": "Torso angle from vertical, ° (high = bent over)",
    "wrist_above_shoulder": "Wrist is above shoulder (side) [bool]",
}

OPERATORS = {"<": "less than", "<=": "≤", ">": "greater than", ">=": "≥",
             "==": "equals (bool)", "!=": "not equals (bool)"}


def _eval_measure(kp: Keypoints, measure: str, params: dict):
    p = params or {}
    if measure == "wrist_to_head":
        return kp.wrist_to_head(p.get("side", "right"))
    if measure == "wrist_to_ear":
        return kp.wrist_to_ear(p.get("side", "right"))
    if measure == "norm_distance":
        return kp.norm_distance(int(p["a"]), int(p["b"]))
    if measure == "elbow_angle":
        return kp.elbow_angle(p.get("side", "right"))
    if measure == "knee_angle":
        return kp.knee_angle(p.get("side", "right"))
    if measure == "joint_angle":
        return kp.joint_angle(int(p["a"]), int(p["b"]), int(p["c"]))
    if measure == "hip_height_ratio":
        return kp.hip_height_ratio()
    if measure == "torso_lean":
        return kp.torso_lean()
    if measure == "wrist_above_shoulder":
        return kp.wrist_above_shoulder(p.get("side", "right"))
    return None


def _apply_op(value, op: str, thr) -> bool:
    if value is None:
        return False
    if op == "<":
        return value < thr
    if op == "<=":
        return value <= thr
    if op == ">":
        return value > thr
    if op == ">=":
        return value >= thr
    if op == "==":
        return bool(value) == bool(thr)
    if op == "!=":
        return bool(value) != bool(thr)
    return False


@dataclass
class Condition:
    measure: str = "wrist_to_ear"
    op: str = "<"
    threshold: float = 0.6
    params: dict = field(default_factory=dict)   # e.g. {"side":"right"}

    def evaluate(self, kp: Keypoints) -> bool:
        return _apply_op(_eval_measure(kp, self.measure, self.params),
                         self.op, self.threshold)

    def describe(self) -> str:
        side = self.params.get("side")
        extra = f" [{side}]" if side else ""
        return f"{self.measure}{extra} {self.op} {self.threshold}"


@dataclass
class PoseRule:
    name: str = "custom_pose"
    label: str = "CUSTOM_POSE"          # emitted event/state label
    combine: str = "AND"                # "AND" | "OR"
    conditions: list[Condition] = field(default_factory=list)
    min_seconds: float = 1.0            # sustained duration before firing
    enabled: bool = True
    color: list[int] = field(default_factory=lambda: [255, 0, 255])  # BGR

    def matches_now(self, kp: Keypoints) -> bool:
        if not self.conditions:
            return False
        results = [c.evaluate(kp) for c in self.conditions]
        return all(results) if self.combine == "AND" else any(results)

    # persistence
    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PoseRule":
        d = dict(d)
        d["conditions"] = [Condition(**c) for c in d.get("conditions", [])]
        return cls(**d)


class PoseRuleEngine:
    """Evaluates a list of rules per track with per-rule duration hysteresis."""

    def __init__(self, rules: list[PoseRule]):
        self.rules = [r for r in rules if r.enabled]
        # (track_id, rule_name) -> timestamp the rule started matching
        self._since: dict[tuple[int, str], float] = {}

    def evaluate(self, track_id: int, kp: Keypoints, ts: float) -> list[PoseRule]:
        """Return rules currently *confirmed* (matched for >= min_seconds)."""
        fired: list[PoseRule] = []
        for rule in self.rules:
            key = (track_id, rule.name)
            if kp is not None and rule.matches_now(kp):
                start = self._since.setdefault(key, ts)
                if ts - start >= rule.min_seconds:
                    fired.append(rule)
            else:
                self._since.pop(key, None)
        return fired

    def reset_track(self, track_id: int):
        for key in [k for k in self._since if k[0] == track_id]:
            self._since.pop(key, None)


def rule_from_example(kp: "Keypoints", name: str = "learned_pose",
                      label: str = "LEARNED_POSE",
                      dist_tol: float = 0.35, angle_tol: float = 25.0) -> PoseRule:
    """Build a rule from an observed pose by measuring a person and setting
    tolerance bands around the values that are reliably visible.

    We probe a fixed menu of measures; whichever return a value on this person
    become conditions (value ± tolerance). This turns "click a person doing X"
    into a usable rule the user can then rename and tune.
    """
    conds: list[Condition] = []

    def add_range(measure, params, val, tol):
        conds.append(Condition(measure, ">=", round(val - tol, 2), dict(params)))
        conds.append(Condition(measure, "<=", round(val + tol, 2), dict(params)))

    for side in ("right", "left"):
        v = kp.wrist_to_ear(side)
        if v is not None:
            add_range("wrist_to_ear", {"side": side}, v, dist_tol)
        v = kp.wrist_to_head(side)
        if v is not None:
            add_range("wrist_to_head", {"side": side}, v, dist_tol)
        v = kp.elbow_angle(side)
        if v is not None:
            add_range("elbow_angle", {"side": side}, v, angle_tol)
        v = kp.knee_angle(side)
        if v is not None:
            add_range("knee_angle", {"side": side}, v, angle_tol)
    v = kp.hip_height_ratio()
    if v is not None:
        add_range("hip_height_ratio", {}, v, dist_tol)

    return PoseRule(name=name, label=label, combine="AND",
                    conditions=conds, min_seconds=1.5)


# ---- shipped presets ----------------------------------------------------
def default_presets() -> list[PoseRule]:
    """Sensible starting rules. Thresholds are torso-normalised guesses;
    tune them in the Poses tab against your own footage."""
    return [
        PoseRule(
            name="phone_call_right", label="POSSIBLE_PHONE_CALL",
            combine="AND", min_seconds=2.0, color=[255, 0, 255],
            conditions=[Condition("wrist_to_ear", "<", 0.6, {"side": "right"})],
        ),
        PoseRule(
            name="phone_call_left", label="POSSIBLE_PHONE_CALL",
            combine="AND", min_seconds=2.0, color=[255, 0, 255],
            conditions=[Condition("wrist_to_ear", "<", 0.6, {"side": "left"})],
        ),
        PoseRule(
            name="looking_at_phone", label="POSSIBLE_PHONE_LOOK",
            combine="AND", min_seconds=2.0, color=[200, 0, 255],
            conditions=[
                Condition("wrist_to_head", "<", 1.0, {"side": "right"}),
                Condition("elbow_angle", "<", 100.0, {"side": "right"}),
            ],
        ),
        PoseRule(
            name="crouching", label="CROUCHING",
            combine="OR", min_seconds=1.5, color=[0, 200, 200],
            conditions=[
                Condition("knee_angle", "<", 110.0, {"side": "right"}),
                Condition("knee_angle", "<", 110.0, {"side": "left"}),
            ],
        ),
        PoseRule(
            # Bent at the waist over a machine or part: torso well off vertical
            # while the legs stay reasonably straight (that last condition is
            # what keeps this distinct from SQUATTING).
            name="bending_over", label="BENDING_OVER",
            combine="AND", min_seconds=1.5, color=[0, 180, 120],
            conditions=[
                Condition("torso_lean", ">", 40.0, {}),
                Condition("knee_angle", ">", 120.0, {"side": "right"}),
            ],
        ),
        PoseRule(
            # Hips dropped low with the knees folded — working at floor level.
            name="squatting", label="SQUATTING",
            combine="AND", min_seconds=1.5, color=[0, 220, 160],
            conditions=[
                Condition("hip_height_ratio", "<", 0.9, {}),
                Condition("knee_angle", "<", 100.0, {"side": "right"}),
            ],
        ),
        PoseRule(
            name="arms_raised", label="ARMS_RAISED",
            combine="OR", min_seconds=1.0, color=[0, 255, 255],
            conditions=[
                Condition("wrist_above_shoulder", "==", True, {"side": "right"}),
                Condition("wrist_above_shoulder", "==", True, {"side": "left"}),
            ],
        ),
    ]
