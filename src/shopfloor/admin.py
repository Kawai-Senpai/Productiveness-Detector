"""Admin GUI: load a video, mark zones and the floor transform, tune
thresholds, pick a frame range, run analysis with a live preview, and review
results. Everything persists to a per-video profile that auto-selects when the
same video is reopened.

Run with:  shopfloor-admin   (or  python -m shopfloor.admin)
"""

from __future__ import annotations

import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QProgressBar, QPushButton, QSlider, QSpinBox, QTableView, QTabWidget,
    QVBoxLayout, QWidget, QAbstractItemView,
)

from . import paths
from .gui_canvas import MODE_FLOOR, MODE_ZONE, FrameCanvas
from .gui_tabs import PosesTab, PriorityTab
from .gui_worker import AnalysisWorker
from .pose_rules import PoseRule
from .profile import (Profile, Thresholds, load_profile, new_profile,
                      video_key_for)


from PySide6.QtCore import QAbstractTableModel, QModelIndex  # noqa: E402


def fmt_hms(seconds: float) -> str:
    """Seconds -> H:MM:SS (elapsed time within the clip)."""
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def parse_time_to_seconds(text: str) -> float | None:
    """Parse 'SS', 'MM:SS' or 'H:MM:SS' into elapsed seconds. None if invalid."""
    text = text.strip()
    if not text:
        return None
    parts = text.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 1:
        return nums[0]
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    if len(nums) == 3:
        return nums[0] * 3600 + nums[1] * 60 + nums[2]
    return None


def parse_start_datetime(video_path: str) -> datetime | None:
    """Extract the recording start wall-clock from the filename, if present.

    Camera exports like ``kul_ch38_20260717150232_20260717161531.mp4`` encode
    the start time as ``YYYYMMDDHHMMSS`` (2026-07-17 15:02:32). Returns None if
    no such 14-digit stamp is found.
    """
    stamps = re.findall(r"(\d{14})", Path(video_path).stem)
    if not stamps:
        return None
    try:
        return datetime.strptime(stamps[0], "%Y%m%d%H%M%S")
    except ValueError:
        return None


class DataFrameModel(QAbstractTableModel):
    def __init__(self, df: pd.DataFrame | None = None):
        super().__init__()
        self._df = df if df is not None else pd.DataFrame()

    def setDataFrame(self, df: pd.DataFrame):
        self.beginResetModel()
        self._df = df
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return len(self._df)

    def columnCount(self, parent=QModelIndex()):
        return len(self._df.columns)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or role != Qt.DisplayRole:
            return None
        return str(self._df.iat[index.row(), index.column()])

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return str(self._df.columns[section])
        return str(section)


class AdminWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Shop-floor Activity — Admin")
        self.resize(1280, 820)
        self.profile: Profile | None = None
        self.video_path: str | None = None
        self.total_frames = 0
        self.worker: AnalysisWorker | None = None

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_setup_tab(), "Setup")
        self.poses_tab = PosesTab(self._current_frame)
        self.priority_tab = PriorityTab()
        self.tabs.addTab(self.poses_tab, "Poses")
        self.tabs.addTab(self.priority_tab, "Priority")
        self.tabs.addTab(self._build_run_tab(), "Run / Review")

        root = QVBoxLayout(self)
        root.addWidget(self.tabs)

    def _current_frame(self):
        """Return the frame currently shown on the setup canvas (for the tester)."""
        return getattr(self.canvas, "_frame", None)

    # =================================================================
    # SETUP TAB
    # =================================================================
    def _build_setup_tab(self) -> QWidget:
        w = QWidget()
        layout = QHBoxLayout(w)

        self.canvas = FrameCanvas()

        # ---- right control column ----
        controls = QVBoxLayout()

        # video / profile
        vg = QGroupBox("Video & profile")
        vgl = QVBoxLayout(vg)
        self.lbl_video = QLabel("No video loaded")
        self.lbl_video.setWordWrap(True)
        btn_open = QPushButton("Open video…")
        btn_open.clicked.connect(self.open_video)
        self.lbl_profile = QLabel("")
        vgl.addWidget(btn_open)
        vgl.addWidget(self.lbl_video)
        vgl.addWidget(self.lbl_profile)
        controls.addWidget(vg)

        # frame scrubber
        fg = QGroupBox("Reference frame")
        fgl = QVBoxLayout(fg)
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.valueChanged.connect(self.seek_frame)
        self.lbl_frame = QLabel("frame 0")
        fgl.addWidget(self.lbl_frame)
        fgl.addWidget(self.frame_slider)
        controls.addWidget(fg)

        # marking mode
        mg = QGroupBox("Marking")
        mgl = QVBoxLayout(mg)
        self.mode_box = QComboBox()
        self.mode_box.addItems(["Draw zones", "Pick floor points (4)"])
        self.mode_box.currentIndexChanged.connect(self._mode_changed)
        self.kind_box = QComboBox()
        self.kind_box.addItems(["work", "walkway", "neutral"])
        self.kind_box.currentTextChanged.connect(
            lambda t: setattr(self.canvas, "zone_kind", t))
        row = QHBoxLayout()
        btn_undo = QPushButton("Undo zone")
        btn_undo.clicked.connect(self.canvas.undo_zone)
        btn_clrz = QPushButton("Clear zones")
        btn_clrz.clicked.connect(self.canvas.clear_zones)
        btn_clrf = QPushButton("Clear floor")
        btn_clrf.clicked.connect(self.canvas.clear_floor)
        row.addWidget(btn_undo); row.addWidget(btn_clrz); row.addWidget(btn_clrf)
        mgl.addWidget(QLabel("Mode:")); mgl.addWidget(self.mode_box)
        mgl.addWidget(QLabel("Zone kind:")); mgl.addWidget(self.kind_box)
        mgl.addLayout(row)
        self.floor_enable = QCheckBox("Enable floor transform (metres)")
        mgl.addWidget(self.floor_enable)
        controls.addWidget(mg)

        # thresholds (the important tuners; rest use defaults)
        tg = QGroupBox("Tuning")
        form = QFormLayout(tg)
        self.sp_conf = self._dspin(0.01, 0.9, 0.01, 0.20)
        self.sp_imgsz = self._spin(320, 1920, 64, 1280)
        self.sp_buffer = self._spin(15, 300, 5, 60)
        self.sp_idle = self._dspin(5, 300, 1, 45)
        self.sp_offidle = self._dspin(5, 300, 1, 60)
        self.sp_motion = self._dspin(0.005, 0.2, 0.005, 0.045)
        self.sp_move = self._dspin(0.01, 1.0, 0.01, 0.10)
        self.chk_phone = QCheckBox("Phone detection (experimental)")
        self.chk_phone.setChecked(True)
        form.addRow("conf", self.sp_conf)
        form.addRow("imgsz", self.sp_imgsz)
        form.addRow("track_buffer", self.sp_buffer)
        form.addRow("idle s (in-zone)", self.sp_idle)
        form.addRow("idle s (off-zone)", self.sp_offidle)
        form.addRow("motion thresh", self.sp_motion)
        form.addRow("move thresh (px)", self.sp_move)
        form.addRow(self.chk_phone)
        controls.addWidget(tg)

        # pose + smoothing
        pg = QGroupBox("Pose & smoothing")
        pform = QFormLayout(pg)
        self.chk_pose = QCheckBox("Enable pose detection (define rules in Poses tab)")
        self.sp_pose_minh = self._spin(60, 800, 10, 160)
        self.chk_skeleton = QCheckBox("Draw skeletons on video"); self.chk_skeleton.setChecked(True)
        self.chk_smooth = QCheckBox("Smooth states (remove flicker)"); self.chk_smooth.setChecked(True)
        self.sp_smooth_win = self._spin(1, 31, 2, 5)
        self.sp_smooth_min = self._dspin(0.0, 30.0, 0.5, 1.0)
        pform.addRow(self.chk_pose)
        pform.addRow("pose min height px", self.sp_pose_minh)
        pform.addRow(self.chk_skeleton)
        pform.addRow(self.chk_smooth)
        pform.addRow("smooth window (frames)", self.sp_smooth_win)
        pform.addRow("min state seconds", self.sp_smooth_min)
        controls.addWidget(pg)

        # save
        btn_save = QPushButton("Save profile")
        btn_save.clicked.connect(self.save_profile)
        controls.addWidget(btn_save)
        controls.addStretch()

        layout.addWidget(self.canvas, 3)
        cwrap = QWidget(); cwrap.setLayout(controls); cwrap.setFixedWidth(340)
        layout.addWidget(cwrap)
        return w

    def _dspin(self, lo, hi, step, val):
        s = QDoubleSpinBox(); s.setRange(lo, hi); s.setSingleStep(step)
        s.setDecimals(3); s.setValue(val); return s

    def _spin(self, lo, hi, step, val):
        s = QSpinBox(); s.setRange(lo, hi); s.setSingleStep(step)
        s.setValue(val); return s

    def _mode_changed(self, idx):
        self.canvas.mode = MODE_ZONE if idx == 0 else MODE_FLOOR

    def _slider_row(self, slider: QSlider, label: QLabel) -> QWidget:
        """A slider with a fixed-width time label to its right."""
        label.setMinimumWidth(150)
        label.setStyleSheet("font-family:monospace;")
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(slider, 1)
        row.addWidget(label)
        return box

    def _jump_to(self, edit: QLineEdit, slider: QSlider):
        """Set a slider from a typed time. Interprets the value as elapsed
        H:MM:SS; if it's >= the recording's wall-clock start hour and a start
        datetime is known, treat it as wall-clock time-of-day instead."""
        if not self.profile:
            return
        secs = parse_time_to_seconds(edit.text())
        if secs is None:
            QMessageBox.warning(self, "Bad time", "Use H:MM:SS, MM:SS or seconds.")
            return
        fps = self.profile.fps
        total_s = self.total_frames / fps
        # wall-clock interpretation: typed time-of-day after the start time
        if self.start_dt is not None and ":" in edit.text():
            start_secs = (self.start_dt.hour * 3600 + self.start_dt.minute * 60
                          + self.start_dt.second)
            if secs >= start_secs and (secs - start_secs) <= total_s:
                secs = secs - start_secs
        frame = int(round(min(max(0, secs), total_s) * fps))
        slider.setValue(min(frame, self.total_frames - 1))

    def _frame_time_str(self, frame_idx: int) -> str:
        """'H:MM:SS elapsed  (HH:MM:SS wall)' for a frame index."""
        fps = self.profile.fps if self.profile else 18.0
        elapsed = frame_idx / fps
        txt = fmt_hms(elapsed) + " elapsed"
        if getattr(self, "start_dt", None) is not None:
            wall = self.start_dt + timedelta(seconds=elapsed)
            txt += f"  ({wall:%H:%M:%S} wall)"
        return txt

    # =================================================================
    # RUN / REVIEW TAB
    # =================================================================
    def _build_run_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        # range
        rg = QGroupBox("Processing range (quick tests: pick a slice)")
        rgl = QFormLayout(rg)
        self.range_start = QSlider(Qt.Horizontal)
        self.range_end = QSlider(Qt.Horizontal)
        self.lbl_start = QLabel("0:00:00")
        self.lbl_end = QLabel("0:00:00")
        self.lbl_range = QLabel("full video")
        self.range_start.valueChanged.connect(self._range_changed)
        self.range_end.valueChanged.connect(self._range_changed)
        rgl.addRow("start", self._slider_row(self.range_start, self.lbl_start))
        rgl.addRow("end", self._slider_row(self.range_end, self.lbl_end))
        # jump-to boxes: type H:MM:SS (elapsed) to set start/end precisely
        self.jump_start = QLineEdit(); self.jump_start.setPlaceholderText("H:MM:SS")
        self.jump_end = QLineEdit(); self.jump_end.setPlaceholderText("H:MM:SS")
        self.jump_start.returnPressed.connect(
            lambda: self._jump_to(self.jump_start, self.range_start))
        self.jump_end.returnPressed.connect(
            lambda: self._jump_to(self.jump_end, self.range_end))
        btn_js = QPushButton("Set start"); btn_je = QPushButton("Set end")
        btn_js.clicked.connect(lambda: self._jump_to(self.jump_start, self.range_start))
        btn_je.clicked.connect(lambda: self._jump_to(self.jump_end, self.range_end))
        jrow = QHBoxLayout()
        jrow.addWidget(QLabel("Go to  start")); jrow.addWidget(self.jump_start)
        jrow.addWidget(btn_js)
        jrow.addSpacing(12)
        jrow.addWidget(QLabel("end")); jrow.addWidget(self.jump_end)
        jrow.addWidget(btn_je)
        jbox = QWidget(); jbox.setLayout(jrow)
        rgl.addRow(jbox)
        rgl.addRow(self.lbl_range)
        layout.addWidget(rg)

        # controls
        ctl = QHBoxLayout()
        self.chk_write = QCheckBox("Write annotated.mp4"); self.chk_write.setChecked(True)
        self.btn_run = QPushButton("Run analysis")
        self.btn_run.clicked.connect(self.run_analysis)
        self.btn_stop = QPushButton("Stop"); self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_analysis)
        self.btn_report = QPushButton("Open report"); self.btn_report.setEnabled(False)
        self.btn_report.clicked.connect(self._open_report)
        self._last_report = None
        ctl.addWidget(self.chk_write); ctl.addWidget(self.btn_run)
        ctl.addWidget(self.btn_stop); ctl.addWidget(self.btn_report); ctl.addStretch()
        layout.addLayout(ctl)

        self.progress = QProgressBar()
        layout.addWidget(self.progress)

        # live preview + results table side by side
        mid = QHBoxLayout()
        self.preview = QLabel("Preview appears here during processing")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(720, 405)
        self.preview.setStyleSheet("background:#1e1e1e;color:#aaa;")
        mid.addWidget(self.preview, 3)

        rp = QVBoxLayout()
        self.result_tabs = QTabWidget()
        self.tbl_summary = QTableView(); self.model_summary = DataFrameModel()
        self.tbl_summary.setModel(self.model_summary)
        self.tbl_events = QTableView(); self.model_events = DataFrameModel()
        self.tbl_events.setModel(self.model_events)
        for t in (self.tbl_summary, self.tbl_events):
            t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.result_tabs.addTab(self.tbl_summary, "Track summary")
        self.result_tabs.addTab(self.tbl_events, "Events")
        rp.addWidget(self.result_tabs)
        self.lbl_out = QLabel("")
        self.lbl_out.setWordWrap(True)
        rp.addWidget(self.lbl_out)
        rpw = QWidget(); rpw.setLayout(rp)
        mid.addWidget(rpw, 2)
        layout.addLayout(mid)

        disclaimer = QLabel(
            "Reports observable behaviours only. States map to "
            "productive/review/unknown advisorily — never an employee verdict. "
            "Track IDs are temporary, not employee identities.")
        disclaimer.setWordWrap(True)
        disclaimer.setStyleSheet("color:#c88;")
        layout.addWidget(disclaimer)
        return w

    # =================================================================
    # actions
    # =================================================================
    def open_video(self):
        start_dir = str(paths.INPUTS_DIR if paths.INPUTS_DIR.exists() else paths.ROOT)
        path, _ = QFileDialog.getOpenFileName(
            self, "Open video", start_dir, "Video (*.mp4 *.avi *.mov *.mkv)")
        if not path:
            return
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            QMessageBox.critical(self, "Error", f"Cannot open {path}")
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 18.0
        wpx = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        hpx = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        self.video_path = path
        self.start_dt = parse_start_datetime(path)
        existing = load_profile(path)
        if existing is not None:
            self.profile = existing
            self.lbl_profile.setText(f"Profile: {existing.video_key} (loaded)")
        else:
            self.profile = new_profile(path, fps, wpx, hpx)
            self.lbl_profile.setText(f"Profile: {self.profile.video_key} (new)")

        dur_str = fmt_hms(self.total_frames / fps)
        wall_str = (f"\nrecording starts {self.start_dt:%Y-%m-%d %H:%M:%S}"
                    if self.start_dt else "")
        self.lbl_video.setText(
            f"{Path(path).name}\n{wpx}x{hpx} @ {fps:.1f}fps, "
            f"{self.total_frames} frames ({dur_str}){wall_str}")
        for s in (self.frame_slider, self.range_start, self.range_end):
            s.setMaximum(max(0, self.total_frames - 1))
        # default to the whole video, but honour a saved range if present
        self.range_start.setValue(0)
        self.range_end.setValue(self.total_frames - 1)

        self._apply_profile_to_ui()
        self.seek_frame(0)

    def _apply_profile_to_ui(self):
        p = self.profile
        self.canvas.set_zones(p.zones)
        self.canvas.set_floor_points(p.floor.src_points)
        self.floor_enable.setChecked(p.floor.enabled)
        t = p.thresholds
        self.sp_conf.setValue(t.conf); self.sp_imgsz.setValue(t.imgsz)
        self.sp_buffer.setValue(t.track_buffer); self.sp_idle.setValue(t.idle_seconds)
        self.sp_offidle.setValue(t.offzone_idle_seconds)
        self.sp_motion.setValue(t.motion_threshold)
        self.sp_move.setValue(t.move_threshold)
        self.chk_phone.setChecked(t.phone_enabled)
        # pose + smoothing
        self.chk_pose.setChecked(p.pose.enabled)
        self.sp_pose_minh.setValue(p.pose.min_person_height_px)
        self.chk_skeleton.setChecked(p.pose.draw_skeleton)
        self.chk_smooth.setChecked(p.smoothing.enabled)
        self.sp_smooth_win.setValue(p.smoothing.median_window)
        self.sp_smooth_min.setValue(p.smoothing.min_state_seconds)
        # tabs
        self.poses_tab.set_rules([PoseRule.from_dict(r) for r in p.pose.rules])
        self.priority_tab.set_priority(p.priority)
        if p.process_range.start_frame:
            self.range_start.setValue(p.process_range.start_frame)
        if p.process_range.end_frame >= 0:
            self.range_end.setValue(p.process_range.end_frame)

    def seek_frame(self, idx):
        if not self.video_path:
            return
        cap = cv2.VideoCapture(self.video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        cap.release()
        if ok:
            self.canvas.set_frame(frame)
            self.lbl_frame.setText(f"frame {idx}   •   {self._frame_time_str(idx)}")

    def _range_changed(self):
        s, e = self.range_start.value(), self.range_end.value()
        if e < s:
            e = s
            self.range_end.setValue(e)
        fps = self.profile.fps if self.profile else 18.0
        self.lbl_start.setText(self._frame_time_str(s))
        self.lbl_end.setText(self._frame_time_str(e))
        dur = (e - s) / fps
        self.lbl_range.setText(
            f"frames {s}–{e}   •   duration {fmt_hms(dur)} "
            f"({e - s} frames)")

    def _collect_profile(self) -> Profile:
        p = self.profile
        p.zones = list(self.canvas.zones)
        p.floor.enabled = self.floor_enable.isChecked()
        p.floor.src_points = list(self.canvas.floor_points)
        t = p.thresholds
        t.conf = self.sp_conf.value(); t.imgsz = self.sp_imgsz.value()
        t.track_buffer = self.sp_buffer.value(); t.idle_seconds = self.sp_idle.value()
        t.offzone_idle_seconds = self.sp_offidle.value()
        t.motion_threshold = self.sp_motion.value()
        t.move_threshold = self.sp_move.value()
        t.phone_enabled = self.chk_phone.isChecked()
        # pose settings + rules
        p.pose.enabled = self.chk_pose.isChecked()
        p.pose.min_person_height_px = self.sp_pose_minh.value()
        p.pose.draw_skeleton = self.chk_skeleton.isChecked()
        p.pose.rules = [r.to_dict() for r in self.poses_tab.rules]
        # smoothing
        p.smoothing.enabled = self.chk_smooth.isChecked()
        p.smoothing.median_window = self.sp_smooth_win.value()
        p.smoothing.min_state_seconds = self.sp_smooth_min.value()
        # priority: merge any pose labels, then read the ordered list
        self.priority_tab.merge_labels([r.label for r in self.poses_tab.rules])
        p.priority = self.priority_tab.get_priority()
        p.process_range.start_frame = self.range_start.value()
        p.process_range.end_frame = self.range_end.value()
        return p

    def save_profile(self):
        if not self.profile:
            return
        path = self._collect_profile().save()
        QMessageBox.information(self, "Saved", f"Profile saved:\n{path}")

    def run_analysis(self):
        if not self.profile:
            QMessageBox.warning(self, "No video", "Open a video first.")
            return
        profile = self._collect_profile()
        profile.save()
        work_zones = [z for z in profile.zones if z.kind == "work"]
        if not work_zones:
            r = QMessageBox.question(
                self, "No work zones",
                "No work zones marked — everything will be off-zone "
                "(no WORKING/WAITING). Continue anyway?")
            if r != QMessageBox.Yes:
                return
        if profile.floor.enabled and len(profile.floor.src_points) != 4:
            QMessageBox.warning(self, "Floor incomplete",
                                "Floor transform enabled but 4 points not set. "
                                "Pick 4 points or disable it.")
            return

        self.btn_run.setEnabled(False); self.btn_stop.setEnabled(True)
        self.progress.setValue(0); self.lbl_out.setText("Running…")
        self.worker = AnalysisWorker(profile, write_video=self.chk_write.isChecked())
        self.worker.frameReady.connect(self._on_frame)
        self.worker.progress.connect(lambda p: self.progress.setValue(int(p * 100)))
        self.worker.finished_ok.connect(self._on_done)
        self.worker.failed.connect(self._on_fail)
        self.worker.start()

    def stop_analysis(self):
        if self.worker:
            self.worker.stop()

    def _on_frame(self, idx, prog, frame):
        h, w = frame.shape[:2]
        rgb = frame[:, :, ::-1].copy()
        img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(img).scaled(
            self.preview.width(), self.preview.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview.setPixmap(pix)

    def _on_done(self, res: dict):
        self.btn_run.setEnabled(True); self.btn_stop.setEnabled(False)
        self.progress.setValue(100)
        try:
            self.model_summary.setDataFrame(pd.read_csv(res["summary"]))
            self.model_events.setDataFrame(pd.read_csv(res["events"]))
        except Exception:
            pass
        self._last_report = res.get("report")
        self.btn_report.setEnabled(bool(self._last_report))
        msg = "Stopped early. " if res.get("stopped") else "Done. "
        self.lbl_out.setText(msg + "Outputs:\n" +
                             "\n".join(f"  {v}" for k, v in res.items()
                                       if k not in ("stopped",) and v))

    def _open_report(self):
        if self._last_report:
            from PySide6.QtGui import QDesktopServices
            from PySide6.QtCore import QUrl
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._last_report))

    def _on_fail(self, err: str):
        self.btn_run.setEnabled(True); self.btn_stop.setEnabled(False)
        QMessageBox.critical(self, "Analysis failed", err)
        self.lbl_out.setText("Failed — see dialog.")


def main():
    app = QApplication(sys.argv)
    win = AdminWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
