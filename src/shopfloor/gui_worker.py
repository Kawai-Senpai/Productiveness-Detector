"""Background analysis worker for the GUI.

Runs :class:`~shopfloor.pipeline.Pipeline` in a QThread, emitting annotated
preview frames (throttled) and progress, and writing all outputs at the end.
Keeps the UI responsive and gives the live preview the user asked for.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from .pipeline import Pipeline, make_run_dir
from .profile import Profile


class AnalysisWorker(QThread):
    frameReady = Signal(int, float, object)   # frame_index, progress, BGR frame
    progress = Signal(float)
    finished_ok = Signal(dict)
    failed = Signal(str)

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

    def run(self):
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            pipe = Pipeline(self.profile)
            writer = None
            n = 0
            for fr in pipe.run():
                if self._stop:
                    break
                if self.write_video:
                    if writer is None:
                        h, w = fr.frame.shape[:2]
                        writer = cv2.VideoWriter(
                            str(self.output_dir / "annotated.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            self.profile.fps, (w, h))
                    writer.write(fr.frame)
                if n % self.preview_every == 0:
                    # emit a copy so the pipeline can reuse its buffer
                    self.frameReady.emit(fr.frame_index, fr.progress,
                                         fr.frame.copy())
                    self.progress.emit(fr.progress)
                n += 1
            if writer is not None:
                writer.release()

            out = self.output_dir
            pipe.timeline_df().to_csv(out / "timeline.csv", index=False)
            ev = pipe.events_df(); ev.to_csv(out / "events.csv", index=False)
            pipe.summary_df().to_csv(out / "track_summary.csv", index=False)
            pipe.smoothed_summary_df().to_csv(
                out / "track_summary_smoothed.csv", index=False)
            scene_csv = None
            if self.profile.scene.enabled:
                scene_csv = out / "scene_timeline.csv"
                pipe.scene_timeline_df().to_csv(scene_csv, index=False)
            from .report import build_report
            # embed the annotated video only if we actually wrote one (and the
            # run wasn't stopped before the writer produced a usable file)
            vid_name = ("annotated.mp4"
                        if self.write_video and writer is not None else None)
            report_path = build_report(pipe, self.profile, out / "report.html",
                                       ev, video_name=vid_name)
            self.finished_ok.emit({
                "output_dir": str(out),
                "annotated": str(out / "annotated.mp4") if self.write_video else None,
                "timeline": str(out / "timeline.csv"),
                "events": str(out / "events.csv"),
                "summary": str(out / "track_summary.csv"),
                "scene": str(scene_csv) if scene_csv else None,
                "report": str(report_path),
                "stopped": self._stop,
            })
        except Exception as exc:  # surface to the UI rather than crashing
            import traceback
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")
