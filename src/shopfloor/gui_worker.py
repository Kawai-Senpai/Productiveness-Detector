"""Background analysis worker for the GUI.

Runs :class:`~shopfloor.pipeline.Pipeline` in a QThread, emitting annotated
preview frames (throttled) and progress, and writing all outputs at the end.
Keeps the UI responsive and gives the live preview the user asked for.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PySide6.QtCore import QThread, Signal

from . import ppe
from .pipeline import Pipeline, make_run_dir
from .profile import Profile
from .video_io import open_writer


def _write_workbook(pipe, profile, path: Path, events_df, ppe_timeline=None):
    """Write every table into one .xlsx, including the productive/unproductive
    split. Returns None if no Excel engine is installed — CSVs are always
    written, so a missing optional dependency must not fail the run."""
    from collections import Counter

    from . import profile as profile_mod
    try:
        import openpyxl  # noqa: F401  (engine check)
    except ImportError:
        return None

    per = 1.0 / profile.fps
    cmap = dict(getattr(profile, "classification", None)
                or profile_mod.default_classification())
    rows, floor = [], Counter()
    for tid, (frames, sm) in pipe.smoothed_track_states().items():
        if not frames:
            continue
        c = Counter(sm)
        floor.update(c)
        secs = {k: 0.0 for k in profile_mod.CLASSES}
        for state, n in c.items():
            secs[cmap.get(state, profile_mod.NEUTRAL)] += n * per
        judged = secs[profile_mod.PRODUCTIVE] + secs[profile_mod.UNPRODUCTIVE]
        rows.append({
            "track_id": tid,
            "present_s": round(len(frames) * per, 1),
            "productive_s": round(secs[profile_mod.PRODUCTIVE], 1),
            "unproductive_s": round(secs[profile_mod.UNPRODUCTIVE], 1),
            "neutral_s": round(secs[profile_mod.NEUTRAL], 1),
            "productive_pct": (round(100 * secs[profile_mod.PRODUCTIVE] / judged, 1)
                               if judged else None),
        })
    split_df = pd.DataFrame(rows, columns=["track_id", "present_s", "productive_s",
                                         "unproductive_s", "neutral_s", "productive_pct"])
    split_df = split_df.sort_values("present_s", ascending=False)
    labels_df = pd.DataFrame(
        [{"label": s, "counts_as": cmap.get(s, profile_mod.NEUTRAL),
          "total_s": round(n * per, 1)}
         for s, n in floor.most_common()])

    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        split_df.to_excel(xl, sheet_name="productivity", index=False)
        labels_df.to_excel(xl, sheet_name="labels", index=False)
        events_df.to_excel(xl, sheet_name="events", index=False)
        pipe.smoothed_summary_df().to_excel(
            xl, sheet_name="track_summary", index=False)
        if ppe_timeline is not None:
            ppe.summary(ppe_timeline, events_df).to_excel(
                xl, sheet_name="ppe_summary", index=False)
            ppe_timeline.to_excel(xl, sheet_name="ppe_timeline", index=False)
        if profile.scene.enabled:
            pipe.scene_timeline_df().to_excel(
                xl, sheet_name="scene", index=False)
    return path


class AnalysisWorker(QThread):
    frameReady = Signal(int, float, object)   # frame_index, progress, BGR frame
    progress = Signal(float)
    finished_ok = Signal(dict)
    failed = Signal(str)

    # The report's click-to-seek is only useful with the annotated clip next to
    # it, so the video is always written now rather than being opt-in.
    def __init__(self, profile: Profile, write_video: bool = True,
                 preview_every: int = 3, output_dir: Path | None = None):
        super().__init__()
        self.profile = profile
        self.write_video = write_video
        self.preview_every = max(1, preview_every)
        # each run gets its own timestamped folder under output/ so results
        # never overwrite a previous run
        self.output_dir = output_dir or make_run_dir(profile)
        self._stop = False

    def stop(self):
        self._stop = True

    def _render_stabilized(self, pipe) -> str | None:
        """Write the stabilized second-pass clip. Returns its actual filename
        (extension depends on the codec that opened) or None on failure. Never
        raises — the live annotated clip already exists."""
        writer = None
        name = None
        try:
            for fi, prog, frame in pipe.render_stabilized():
                if self._stop:
                    break
                if writer is None:
                    h, w = frame.shape[:2]
                    writer, path = open_writer(
                        self.output_dir / "stabilized.mp4",
                        self.profile.fps, w, h)
                    if writer is None:
                        return None
                    name = path.name
                writer.write(frame)
                self.progress.emit(prog)
        except Exception:
            return None
        finally:
            if writer is not None:
                writer.release()
        return name

    def run(self):
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            pipe = Pipeline(self.profile)
            writer = None
            annotated_name = None
            n = 0
            for fr in pipe.run():
                if self._stop:
                    break
                if self.write_video:
                    if writer is None:
                        h, w = fr.frame.shape[:2]
                        writer, path = open_writer(
                            self.output_dir / "annotated.mp4",
                            self.profile.fps, w, h)
                        if writer is not None:
                            annotated_name = path.name
                    if writer is not None:
                        writer.write(fr.frame)
                if n % self.preview_every == 0:
                    # emit a copy so the pipeline can reuse its buffer
                    self.frameReady.emit(fr.frame_index, fr.progress,
                                         fr.frame.copy())
                    self.progress.emit(fr.progress)
                n += 1
            if writer is not None:
                writer.release()

            # Second pass: re-draw a stabilized clip from the smoothed,
            # reconciled results — steady boxes, no state flicker. Written
            # alongside the live annotated clip so both are available.
            stable_name = None
            if self.write_video and not self._stop:
                stable_name = self._render_stabilized(pipe)

            out = self.output_dir
            pipe.timeline_df().to_csv(out / "timeline.csv", index=False)
            pipe.tracks_detail_df().to_csv(out / "tracks_detail.csv", index=False)
            ppe_timeline = pipe.ppe_timeline_df() if self.profile.ppe.enabled else None
            ev = pipe.events_df(ppe_timeline)
            ev.to_csv(out / "events.csv", index=False)
            ppe_paths = (ppe.write_tables(out, self.profile, ppe_timeline, ev)
                         if ppe_timeline is not None else {})
            pipe.summary_df().to_csv(out / "track_summary.csv", index=False)
            pipe.smoothed_summary_df().to_csv(
                out / "track_summary_smoothed.csv", index=False)
            scene_csv = None
            if self.profile.scene.enabled:
                scene_csv = out / "scene_timeline.csv"
                pipe.scene_timeline_df().to_csv(scene_csv, index=False)
            xlsx = _write_workbook(pipe, self.profile, out / "report.xlsx", ev, ppe_timeline)
            from .report import build_report
            # Embed the clips under their real filenames — the codec fallback
            # may have written .webm instead of .mp4, so use what was produced.
            report_path = build_report(pipe, self.profile, out / "report.html",
                                       ev, video_name=annotated_name,
                                       stabilized_name=stable_name,
                                       ppe_timeline=ppe_timeline)
            self.finished_ok.emit({
                "output_dir": str(out),
                "annotated": (str(out / annotated_name)
                              if annotated_name else None),
                "stabilized": (str(out / stable_name)
                               if stable_name else None),
                "timeline": str(out / "timeline.csv"),
                "events": str(out / "events.csv"),
                "summary": str(out / "track_summary.csv"),
                "scene": str(scene_csv) if scene_csv else None,
                "report": str(report_path),
                "excel": str(xlsx) if xlsx else None,
                **ppe_paths,
                "stopped": self._stop,
            })
        except Exception as exc:  # surface to the UI rather than crashing
            import traceback
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")
