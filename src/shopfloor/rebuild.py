"""Rebuild ``report.html`` for an existing run from its saved CSVs.

The report template evolves faster than we want to re-process hours of video.
This reconstructs a minimal stand-in ``pipe`` from a run's output folder and
re-renders the report — no detection, no model, no full decode.

Two fidelity tiers, chosen automatically:

* **``tracks_detail.csv`` present** (runs from the current pipeline): per-frame
  reconciled boxes are available, so we crop the *real* person from
  ``annotated.mp4`` at their largest box, and track IDs are already stitched
  (same person = one track). This is the faithful path.
* **only ``timeline.csv``** (older runs): no boxes, so snapshots are omitted
  rather than faked, and IDs are whatever the timeline holds. The report still
  renders; it just says snapshots aren't available.

Nothing here invents data: states come from the saved timeline, boxes from the
saved detail file, staffing from the saved scene timeline.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

from . import states as S
from .ppe import EVENT_NAMES
from .profile import Profile
from .report import build_report


def _load_profile(run_dir: Path, project_root: Path) -> Profile:
    """Prefer a run-local profile snapshot, else the matching preset, else a
    minimal profile inferred from the annotated clip."""
    # 1. run-local snapshot, if the pipeline ever writes one
    for name in ("profile.json", "run_profile.json"):
        p = run_dir / name
        if p.exists():
            return Profile.from_dict(json.load(open(p)))
    # 2. preset keyed by the run-dir prefix (e.g. kul_ch38_...)
    presets = project_root / "presets"
    if presets.is_dir():
        stem = run_dir.name
        for preset in presets.glob("*.json"):
            key = preset.stem
            if stem.startswith(key):
                d = json.load(open(preset))
                return Profile.from_dict(d.get("profile", d))
    raise FileNotFoundError(
        f"No profile.json in {run_dir} and no matching preset in {presets}. "
        "Pass a profile explicitly.")


def _smoothed_from_timeline(tl: pd.DataFrame, fps: float
                            ) -> dict[int, tuple[list[int], list[str]]]:
    tl = tl.copy()
    tl["frame"] = (tl["time_s"] * fps).round().astype(int)
    out: dict[int, tuple[list[int], list[str]]] = {}
    for tid, g in tl.sort_values("frame").groupby("track_id"):
        out[int(tid)] = (g["frame"].tolist(), g["state"].tolist())
    return out


def _best_boxes(detail: pd.DataFrame) -> dict[int, tuple[int, tuple]]:
    """Per track, the frame + box with the largest area — the clearest crop."""
    best: dict[int, tuple[float, int, tuple]] = {}
    for r in detail.itertuples(index=False):
        area = (r.x2 - r.x1) * (r.y2 - r.y1)
        cur = best.get(r.track_id)
        if cur is None or area > cur[0]:
            best[r.track_id] = (area, int(r.frame),
                                (float(r.x1), float(r.y1),
                                 float(r.x2), float(r.y2)))
    return {tid: (fr, box) for tid, (_, fr, box) in best.items()}


def _crop_snapshots(annotated: Path, best: dict[int, tuple[int, tuple]],
                    start_frame: int) -> dict[int, tuple[int, np.ndarray]]:
    """Read each track's best frame from the annotated clip and crop its box.
    Frames are read in increasing order so we seek forward only once per track.
    """
    snaps: dict[int, tuple[int, np.ndarray]] = {}
    if not annotated.exists():
        return snaps
    cap = cv2.VideoCapture(str(annotated))
    if not cap.isOpened():
        return snaps
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    order = sorted(best.items(), key=lambda kv: kv[1][0])  # by frame
    for tid, (abs_frame, (x1, y1, x2, y2)) in order:
        vpos = max(0, min(nframes - 1, abs_frame - start_frame))
        cap.set(cv2.CAP_PROP_POS_FRAMES, vpos)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        # clamp box, small margin, guard against zero-size
        bx1 = max(0, int(x1) - 4); by1 = max(0, int(y1) - 4)
        bx2 = min(w, int(x2) + 4); by2 = min(h, int(y2) + 4)
        if bx2 - bx1 < 4 or by2 - by1 < 4:
            continue
        crop = frame[by1:by2, bx1:bx2].copy()
        snaps[tid] = (crop.shape[0] * crop.shape[1], crop)
    cap.release()
    return snaps


def _scene_accessors(run_dir: Path, fps: float, expected: int, window: int = 9):
    csv = run_dir / "scene_timeline.csv"
    if not csv.exists():
        return (lambda: ([], [])), (lambda: None), (lambda: {})
    sc = pd.read_csv(csv).sort_values("time_s")
    frames = (sc["time_s"] * fps).round().astype(int).tolist()
    scene_states = sc["scene_state"].tolist()
    per = 1.0 / fps

    def headcount_series():
        if "headcount" not in sc.columns or not len(sc):
            return {}
        from .smoothing import median_filter_numeric
        raw = [int(v) for v in sc["headcount"].tolist()]
        exp = (int(sc["expected"].iloc[0]) if "expected" in sc.columns
               else expected)
        smooth = median_filter_numeric([float(v) for v in raw], window)
        return {"frames": frames, "raw": raw, "smooth": smooth,
                "expected": exp, "fps": fps}

    def scene_summary():
        total = len(sc)
        if not total:
            return None
        under = int((sc["scene_state"] == S.SCENE_UNDERSTAFFED).sum())
        segs, prev = 0, None
        for st in scene_states:
            if st == S.SCENE_UNDERSTAFFED and prev != S.SCENE_UNDERSTAFFED:
                segs += 1
            prev = st
        return {"expected_people": expected,
                "understaffed_pct": 100.0 * under / total,
                "staffed_s": (total - under) * per,
                "understaffed_s": under * per,
                "understaffed_segments": segs}

    return (lambda: (frames, scene_states)), scene_summary, headcount_series


def rebuild_report(run_dir: str | Path, project_root: str | Path | None = None,
                   profile: Profile | None = None,
                   out_name: str = "report_rebuilt.html") -> Path:
    """Rebuild ``<run_dir>/<out_name>`` from that run's saved CSVs.

    ``project_root`` is used to locate presets when no run-local profile exists;
    it defaults to the repository root (three parents up from this file).
    """
    run_dir = Path(run_dir)
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    if profile is None:
        profile = _load_profile(run_dir, root)
    fps = profile.fps
    start_frame = max(0, profile.process_range.start_frame)

    detail_csv = run_dir / "tracks_detail.csv"
    timeline_csv = run_dir / "timeline.csv"
    annotated = next((name for name in ("annotated.mp4", "annotated.webm")
                      if (run_dir / name).is_file()), None)

    if detail_csv.exists():
        # Faithful path: boxes + reconciled ids. Build the smoothed states from
        # the (also reconciled) timeline, and real crops from the boxes.
        detail = pd.read_csv(detail_csv)
        tl = pd.read_csv(timeline_csv)
        smoothed = _smoothed_from_timeline(tl, fps)
        best = _best_boxes(detail)
        snapshots = _crop_snapshots(run_dir / annotated, best, start_frame) if annotated else {}
        note = None
    else:
        # Fallback: no boxes -> no snapshots (never fake them).
        tl = pd.read_csv(timeline_csv)
        smoothed = _smoothed_from_timeline(tl, fps)
        snapshots = {}
        note = ("tracks_detail.csv not found — this run predates box "
                "persistence, so per-person snapshots are unavailable.")

    events_df = (pd.read_csv(run_dir / "events.csv")
                 if (run_dir / "events.csv").exists()
                 else pd.DataFrame(columns=["track_id", "event", "start_s",
                                            "end_s", "duration_s"]))
    # Older runs saved fragmented events (a burst of 0.1s blips); consolidate on
    # load so rebuilt reports match the current pipeline's clean spans.
    sm = profile.smoothing
    if len(events_df) and getattr(sm, "enabled", True):
        from .smoothing import consolidate_events
        cols = ["track_id", "event", "start_s", "end_s", "duration_s"]
        safety_events = events_df["event"].isin(EVENT_NAMES)
        rows = events_df.loc[~safety_events, cols].values.tolist()
        rows = consolidate_events(
            rows, bridge_gap_s=getattr(sm, "event_bridge_gap_seconds", 1.5),
            min_seconds=getattr(sm, "event_min_seconds", 0.6))
        rows.extend(events_df.loc[safety_events, cols].values.tolist())
        events_df = pd.DataFrame(rows, columns=cols).sort_values(["start_s", "track_id"])

    expected = getattr(profile.scene, "expected_people", 0)
    window = getattr(profile.scene, "median_window", 9)
    scene_smoothed, scene_summary, headcount_series = _scene_accessors(
        run_dir, fps, expected, window)

    pipe = SimpleNamespace(
        smoothed_track_states=lambda: smoothed,
        snapshots=snapshots,
        scene_summary=scene_summary,
        _scene_smoothed=scene_smoothed,
        scene_headcount_series=headcount_series,
    )

    ppe_csv = run_dir / "ppe_timeline.csv"
    stabilized = next((name for name in ("stabilized.mp4", "stabilized.webm")
                       if (run_dir / name).is_file()), None)
    out_path = build_report(
        pipe, profile, run_dir / out_name, events_df,
        video_name=annotated, stabilized_name=stabilized,
        ppe_timeline=pd.read_csv(ppe_csv) if ppe_csv.is_file() else None)
    if note:
        print("NOTE:", note)
    return out_path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Rebuild a report from a run's CSVs.")
    ap.add_argument("run_dir")
    ap.add_argument("--out", default="report_rebuilt.html")
    args = ap.parse_args()
    p = rebuild_report(args.run_dir, out_name=args.out)
    print("WROTE", p)
