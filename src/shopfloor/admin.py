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
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider,
    QSpinBox, QSplitter, QTableView, QTabWidget, QVBoxLayout, QWidget,
    QAbstractItemView,
)


def _scrollable(inner: QWidget) -> QScrollArea:
    """Wrap a widget in a vertical scroll area so tall content is never clipped
    on short screens. The inner widget keeps its natural width and grows/shrinks
    with the viewport horizontally."""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QScrollArea.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    scroll.setWidget(inner)
    return scroll

from . import paths, preset, profile
from .gui_canvas import MODE_FLOOR, MODE_ZONE, FrameCanvas
from .gui_tabs import PosesTab, PriorityTab
from .gui_worker import AnalysisWorker
from .pose_rules import PoseRule
from .profile import Profile, new_profile


from PySide6.QtCore import QAbstractTableModel, QModelIndex  # noqa: E402

#: How long the slider must settle before a frame is actually decoded. Long
#: enough to skip the intermediate frames of a drag, short enough that a
#: single click still feels instant.
_SEEK_DEBOUNCE_MS = 90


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


# Moved to the import-safe ``timecode`` module (no GUI deps) so headless report
# rendering can use it; re-exported here for backward compatibility.
from .timecode import parse_start_datetime  # noqa: E402,F401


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
        # A comfortable default, but allow the window to shrink well below it;
        # every tab scrolls, so nothing is lost on small screens.
        self.setMinimumSize(720, 480)
        self.resize(1280, 820)
        self.profile: Profile | None = None
        self.video_path: str | None = None
        self.total_frames = 0
        self.worker: AnalysisWorker | None = None

        # Debounced seeking: the slider fires continuously while dragging, so
        # frames are decoded only once the user pauses, through a reused capture.
        self._pending_frame: int | None = None
        self._seek_cap: cv2.VideoCapture | None = None
        self._seek_cap_path: str | None = None
        self._seek_timer = QTimer(self)
        self._seek_timer.setSingleShot(True)
        self._seek_timer.timeout.connect(self._do_seek)

        # recent video paths (persisted with the preset)
        self.recent_videos: list[str] = []

        self.tabs = QTabWidget()
        self.tabs.addTab(_scrollable(self._build_setup_tab()), "Setup")
        self.poses_tab = PosesTab(self._current_frame)
        self.priority_tab = PriorityTab()
        self.tabs.addTab(_scrollable(self.poses_tab), "Poses")
        self.tabs.addTab(_scrollable(self.priority_tab), "Priority")
        self.tabs.addTab(_scrollable(self._build_run_tab()), "Run / Review")

        root = QVBoxLayout(self)
        root.addWidget(self._build_preset_bar())
        root.addWidget(self.tabs)

        # auto-load the last-used global preset on startup
        self._autoload_preset()

    def _current_frame(self):
        """Return the frame currently shown on the setup canvas (for the tester)."""
        return getattr(self.canvas, "_frame", None)

    # =================================================================
    # GLOBAL PRESET BAR
    # =================================================================
    def _build_preset_bar(self) -> QWidget:
        """Top strip: one global preset (all settings + zones + video list) that
        can be saved, loaded, and auto-loaded on startup."""
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 6, 8, 6)
        row.addWidget(QLabel("Preset:"))
        self.cb_preset = QComboBox()
        self.cb_preset.setMinimumWidth(180)
        self._refresh_preset_list()
        row.addWidget(self.cb_preset)
        btn_load = QPushButton("Load")
        btn_load.clicked.connect(self._load_selected_preset)
        row.addWidget(btn_load)
        row.addSpacing(12)
        row.addWidget(QLabel("Save as:"))
        self.ed_preset_name = QLineEdit()
        self.ed_preset_name.setPlaceholderText("preset name")
        self.ed_preset_name.setMaximumWidth(180)
        self.ed_preset_name.returnPressed.connect(self._save_preset_as)
        row.addWidget(self.ed_preset_name)
        btn_save = QPushButton("Save preset")
        btn_save.clicked.connect(self._save_preset_as)
        row.addWidget(btn_save)
        btn_del = QPushButton("Delete")
        btn_del.clicked.connect(self._delete_selected_preset)
        row.addWidget(btn_del)
        row.addStretch()
        self.lbl_preset = QLabel("no preset loaded")
        self.lbl_preset.setStyleSheet("color:#888;")
        row.addWidget(self.lbl_preset)
        bar.setStyleSheet("QWidget{background:rgba(127,127,127,0.08);}")
        return bar

    def _refresh_preset_list(self):
        names = preset.list_presets()
        self.cb_preset.clear()
        self.cb_preset.addItems(names)
        return names

    def _save_preset_as(self):
        name = self.ed_preset_name.text().strip()
        if not name:
            name = self.cb_preset.currentText().strip()
        if not name:
            QMessageBox.warning(self, "Name needed",
                                "Type a name to save this preset as.")
            return
        # a preset needs the current settings; collect them if a video is open,
        # else save whatever profile we have (or a fresh default).
        prof = self._collect_profile() if self.profile else new_profile("", 18.0, 1920, 1080)
        path = preset.save_preset(name, prof, self.recent_videos)
        self._refresh_preset_list()
        self.cb_preset.setCurrentText(name)
        self.lbl_preset.setText(f"preset: {name} (saved)")
        QMessageBox.information(self, "Preset saved", f"Saved global preset:\n{path}")

    def _load_selected_preset(self):
        name = self.cb_preset.currentText().strip()
        if not name:
            return
        self._apply_preset(name, announce=True)

    def _apply_preset(self, name: str, announce: bool = False):
        try:
            prof, recent = preset.load_preset(name)
        except Exception as e:
            if announce:
                QMessageBox.critical(self, "Preset", f"Could not load '{name}':\n{e}")
            return
        previous = self.profile
        self.profile = prof
        self.recent_videos = list(recent)
        preset.set_last_preset(name)
        # if the preset remembers videos, offer to open the first available one
        vid = next((v for v in self.recent_videos if v and Path(v).exists()), None)
        if self.video_path and previous is not None:
            prof.video_path = self.video_path
            prof.fps, prof.width, prof.height = previous.fps, previous.width, previous.height
        elif vid:
            meta = self._open_video_meta(vid)
            if meta is not None:
                prof.video_path = self.video_path
                prof.fps, prof.width, prof.height = meta
        self._apply_profile_to_ui()
        if self.video_path:
            self.seek_frame(self.frame_slider.value())
        self.lbl_preset.setText(f"preset: {name} (loaded)")

    def _delete_selected_preset(self):
        name = self.cb_preset.currentText().strip()
        if not name:
            return
        if QMessageBox.question(self, "Delete preset",
                                f"Delete preset '{name}'?") == QMessageBox.Yes:
            preset.delete_preset(name)
            self._refresh_preset_list()
            self.lbl_preset.setText("preset deleted")

    def _autoload_preset(self):
        name = preset.get_last_preset()
        if name:
            self._apply_preset(name, announce=False)

    # =================================================================
    # SETUP TAB
    # =================================================================
    def _build_setup_tab(self) -> QWidget:
        w = QWidget()
        layout = QHBoxLayout(w)
        layout.setContentsMargins(0, 0, 0, 0)

        self.canvas = FrameCanvas()

        # ---- right control column ----
        controls = QVBoxLayout()

        # video (all settings persist via the global Preset bar at the top)
        vg = QGroupBox("Video")
        vgl = QVBoxLayout(vg)
        self.lbl_video = QLabel("No video loaded")
        self.lbl_video.setWordWrap(True)
        btn_open = QPushButton("Open video…")
        btn_open.clicked.connect(self.open_video)
        self.lbl_profile = QLabel("")
        self.lbl_profile.setWordWrap(True)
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
        kind_help = QLabel(
            "work = stations (WORKING/WAITING).  walkway = passing expected "
            "(TRANSIT, no milling flag; long standing → IDLE unless in a "
            "group/on phone).  neutral = ignore region (people there are "
            "excluded from states and headcount).")
        kind_help.setWordWrap(True)
        kind_help.setStyleSheet("color:#888;")
        zone_help = QLabel(
            "Click to drop polygon points; double-click or Enter to close. "
            "Right-click / Backspace removes the last point, Esc cancels.")
        zone_help.setWordWrap(True)
        zone_help.setMinimumHeight(48)   # reserve room so wrapped text isn't clipped
        zone_help.setStyleSheet("color:#888;")
        # 2x2 grid so each button gets enough width for its full label
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        btn_undo = QPushButton("Undo point")
        btn_undo.clicked.connect(self.canvas.undo_zone)
        btn_close = QPushButton("Finish zone")
        btn_close.clicked.connect(self.canvas.close_polygon)
        btn_clrz = QPushButton("Clear zones")
        btn_clrz.clicked.connect(self.canvas.clear_zones)
        btn_clrf = QPushButton("Clear floor")
        btn_clrf.clicked.connect(self.canvas.clear_floor)
        for b in (btn_undo, btn_close, btn_clrz, btn_clrf):
            b.setMinimumHeight(28)
        grid.addWidget(btn_undo, 0, 0); grid.addWidget(btn_close, 0, 1)
        grid.addWidget(btn_clrz, 1, 0); grid.addWidget(btn_clrf, 1, 1)
        mgl.addWidget(QLabel("Mode:")); mgl.addWidget(self.mode_box)
        mgl.addWidget(QLabel("Zone kind:")); mgl.addWidget(self.kind_box)
        mgl.addWidget(kind_help)
        mgl.addWidget(zone_help)
        mgl.addLayout(grid)
        self.floor_enable = QCheckBox("Enable floor transform (metres)")
        mgl.addWidget(self.floor_enable)
        controls.addWidget(mg)

        # thresholds (the important tuners; rest use defaults)
        tg = QGroupBox("Tuning")
        form = QFormLayout(tg)
        self.sp_conf = self._dspin(0.01, 0.9, 0.01, 0.20)
        self.cb_model = QComboBox()
        for wts, desc in profile.DETECT_MODELS:
            self.cb_model.addItem(f"{wts} — {desc}", wts)
        # detection quality preset -> drives imgsz + sub-model imgsz
        self.cb_quality = QComboBox()
        self.cb_quality.addItems([
            "Fast (640) — quickest, misses distant people",
            "Balanced (1280) — default",
            "High (1536) — slower, better on far workers",
            "Maximum (1920) — highest accuracy, slowest",
            "Custom (set imgsz below)",
        ])
        self.cb_quality.setCurrentIndex(1)
        self.cb_quality.currentIndexChanged.connect(self._quality_changed)
        self.sp_imgsz = self._spin(320, 1920, 64, 1280)
        self.sp_buffer = self._spin(15, 300, 5, 60)
        self.sp_idle = self._dspin(5, 300, 1, 45)
        self.sp_offidle = self._dspin(5, 300, 1, 60)
        self.sp_motion = self._dspin(0.005, 0.2, 0.005, 0.045)
        self.sp_move = self._dspin(0.01, 1.0, 0.01, 0.10)
        self.chk_phone = QCheckBox("Phone detection (experimental)")
        self.chk_phone.setChecked(True)
        self.chk_tiled = QCheckBox("Tiled detection (finds distant people, "
                                   "slower)")
        self.chk_reconcile = QCheckBox("Reconcile fragmented tracks "
                                       "(merge one person's split IDs)")
        self.chk_reconcile.setChecked(True)
        form.addRow("detection model", self.cb_model)
        form.addRow("conf", self.sp_conf)
        form.addRow("detection quality", self.cb_quality)
        form.addRow("imgsz (custom)", self.sp_imgsz)
        form.addRow("track_buffer", self.sp_buffer)
        form.addRow("idle s (in-zone)", self.sp_idle)
        form.addRow("idle s (off-zone)", self.sp_offidle)
        form.addRow("motion thresh", self.sp_motion)
        form.addRow("move thresh (px)", self.sp_move)
        form.addRow(self.chk_phone)
        form.addRow(self.chk_tiled)
        form.addRow(self.chk_reconcile)
        controls.addWidget(tg)

        safety_group = QGroupBox("Safety equipment")
        safety_form = QFormLayout(safety_group)
        ppe_defaults = profile.PPEConfig()
        self.chk_ppe = QCheckBox("Check helmets and safety vests")
        self.ed_ppe_weights = QLineEdit()
        self.ed_ppe_weights.setPlaceholderText(ppe_defaults.weights)
        self.ed_ppe_weights.setToolTip("Filename in models/ or an absolute path to PPE weights")
        safety_form.addRow(self.chk_ppe)
        self.sp_helmet_missing = self._dspin(0.01, 1.0, 0.01, ppe_defaults.helmet_missing_conf)
        self.sp_vest_missing = self._dspin(0.01, 1.0, 0.01, ppe_defaults.vest_missing_conf)
        self.sp_ppe_confirmation = self._dspin(0.1, 10.0, 0.05, ppe_defaults.confirm_seconds)
        self.sp_ppe_height = self._spin(30, 1080, 10, ppe_defaults.min_person_height_px)
        for label, control in (
            ("PPE model", self.ed_ppe_weights),
            ("Missing helmet confidence", self.sp_helmet_missing),
            ("Missing vest confidence", self.sp_vest_missing),
            ("Confirmation (s)", self.sp_ppe_confirmation),
            ("Min. person height (px)", self.sp_ppe_height),
        ):
            safety_form.addRow(label, control)
            self.chk_ppe.toggled.connect(control.setEnabled)
            control.setEnabled(False)
        controls.addWidget(safety_group)

        # pose + smoothing
        pg = QGroupBox("Pose & smoothing")
        pform = QFormLayout(pg)
        self.chk_pose = QCheckBox("Enable pose detection (define rules in Poses tab)")
        self.cb_pose_model = QComboBox()
        for wts, desc in profile.POSE_MODELS:
            self.cb_pose_model.addItem(f"{wts} — {desc}", wts)
        # poses_tab is built after this tab, so guard the early signals that
        # fire while the Setup tab is still being constructed.
        self.cb_pose_model.currentIndexChanged.connect(self._pose_model_changed)
        self.sp_pose_minh = self._spin(20, 800, 10, 80)
        self.chk_skeleton = QCheckBox("Draw skeletons on video"); self.chk_skeleton.setChecked(True)
        self.chk_smooth = QCheckBox("Smooth states (remove flicker)"); self.chk_smooth.setChecked(True)
        self.sp_smooth_win = self._spin(1, 31, 2, 5)
        self.sp_smooth_min = self._dspin(0.0, 30.0, 0.5, 1.0)
        pform.addRow(self.chk_pose)
        pform.addRow("pose model", self.cb_pose_model)
        pform.addRow("pose min height px", self.sp_pose_minh)
        _minh_hint = QLabel("Lower = analyses people further back "
                            "(80 ≈ mid-floor, 160 ≈ near camera only).")
        _minh_hint.setStyleSheet("color:#888;")
        pform.addRow("", _minh_hint)
        pform.addRow(self.chk_skeleton)
        pform.addRow(self.chk_smooth)
        pform.addRow("smooth window (frames)", self.sp_smooth_win)
        pform.addRow("min state seconds", self.sp_smooth_min)
        controls.addWidget(pg)

        # whole-scene staffing check (independent of per-person states)
        sg = QGroupBox("Scene staffing (whole-floor)")
        sform = QFormLayout(sg)
        self.chk_scene = QCheckBox("Flag scene understaffed by headcount")
        self.sp_scene_expected = self._spin(1, 100, 1, 1)
        self.sp_scene_win = self._spin(1, 61, 2, 9)
        self.sp_scene_min = self._dspin(0.0, 60.0, 0.5, 3.0)
        scene_help = QLabel(
            "If fewer than 'expected people' are detected in the whole frame, "
            "the floor is marked UNDERSTAFFED. Gets its own smoothed timeline "
            "and a staffed/understaffed summary in the report.")
        scene_help.setWordWrap(True)
        scene_help.setStyleSheet("color:#888;")
        sform.addRow(self.chk_scene)
        sform.addRow("expected people", self.sp_scene_expected)
        sform.addRow("smooth window (frames)", self.sp_scene_win)
        sform.addRow("min state seconds", self.sp_scene_min)
        sform.addRow(scene_help)
        controls.addWidget(sg)

        # settings persist through the global Preset bar (top of window);
        # this saves the current settings straight into the loaded preset.
        btn_save = QPushButton("Save to current preset")
        btn_save.clicked.connect(self._save_current_preset)
        controls.addWidget(btn_save)
        controls.addStretch()

        # The control column scrolls on its own so its long stack of group
        # boxes is always reachable, and it is capped rather than fixed so it
        # can narrow on small screens. A splitter lets the user rebalance.
        cwrap = QWidget(); cwrap.setLayout(controls)
        cwrap.setMaximumWidth(380)
        cwrap.setMinimumWidth(260)
        cscroll = QScrollArea()
        cscroll.setWidgetResizable(True)
        cscroll.setFrameShape(QScrollArea.NoFrame)
        cscroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        cscroll.setWidget(cwrap)
        cscroll.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.canvas)
        splitter.addWidget(cscroll)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([900, 360])
        layout.addWidget(splitter)
        return w

    def _dspin(self, lo, hi, step, val):
        s = QDoubleSpinBox(); s.setRange(lo, hi); s.setSingleStep(step)
        s.setDecimals(3); s.setValue(val); return s

    def _spin(self, lo, hi, step, val):
        s = QSpinBox(); s.setRange(lo, hi); s.setSingleStep(step)
        s.setValue(val); return s

    def _mode_changed(self, idx):
        self.canvas.mode = MODE_ZONE if idx == 0 else MODE_FLOOR

    # quality dropdown index <-> preset key (order matches cb_quality items)
    _QUALITY_KEYS = ["fast", "balanced", "high", "maximum", "custom"]

    def _quality_changed(self, idx):
        # the raw imgsz spinner only matters in "custom" mode
        self.sp_imgsz.setEnabled(self._QUALITY_KEYS[idx] == "custom")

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
        slider.setValue(min(frame, slider.maximum()))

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
        btn_full = QPushButton("Full video")
        btn_full.clicked.connect(self._select_full_range)
        jrow.addWidget(btn_full)
        jbox = QWidget(); jbox.setLayout(jrow)
        rgl.addRow(jbox)
        rgl.addRow(self.lbl_range)
        layout.addWidget(rg)

        # controls
        ctl = QHBoxLayout()
        self.chk_write = QCheckBox("Write annotated video"); self.chk_write.setChecked(True)
        self.btn_run = QPushButton("Run analysis")
        self.btn_run.clicked.connect(self.run_analysis)
        self.btn_stop = QPushButton("Stop"); self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_analysis)
        self.btn_report = QPushButton("Open report"); self.btn_report.setEnabled(False)
        self.btn_report.clicked.connect(self._open_report)
        self.btn_folder = QPushButton("Open output folder")
        self.btn_folder.setEnabled(False)
        self.btn_folder.clicked.connect(self._open_output_folder)
        self._last_report = None
        self._last_output_dir = None
        ctl.addWidget(self.chk_write); ctl.addWidget(self.btn_run)
        ctl.addWidget(self.btn_stop); ctl.addWidget(self.btn_report)
        ctl.addWidget(self.btn_folder); ctl.addStretch()
        layout.addLayout(ctl)

        self.progress = QProgressBar()
        layout.addWidget(self.progress)

        # live preview + results table side by side (splitter so either side can
        # be widened; the preview shrinks instead of clipping on small screens)
        mid = QSplitter(Qt.Horizontal)
        self.preview = QLabel("Preview appears here during processing")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(320, 180)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.preview.setStyleSheet("background:#1e1e1e;color:#aaa;")
        mid.addWidget(self.preview)

        rp = QVBoxLayout()
        self.result_tabs = QTabWidget()
        self.tbl_summary = QTableView(); self.model_summary = DataFrameModel()
        self.tbl_summary.setModel(self.model_summary)
        self.tbl_events = QTableView(); self.model_events = DataFrameModel()
        self.tbl_events.setModel(self.model_events)
        self.tbl_safety = QTableView()
        self.model_safety = DataFrameModel()
        self.tbl_safety.setModel(self.model_safety)
        self.tbl_safety.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_safety.verticalHeader().hide()
        for t in (self.tbl_summary, self.tbl_events, self.tbl_safety):
            t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.result_tabs.addTab(self.tbl_summary, "Track summary")
        self.result_tabs.addTab(self.tbl_events, "Events")
        self.safety_tab_index = self.result_tabs.addTab(self.tbl_safety, "Safety")
        self.result_tabs.setTabVisible(self.safety_tab_index, False)
        rp.addWidget(self.result_tabs)
        self.lbl_out = QLabel("")
        self.lbl_out.setWordWrap(True)
        rp.addWidget(self.lbl_out)
        rpw = QWidget(); rpw.setLayout(rp)
        rpw.setMinimumWidth(240)
        mid.addWidget(rpw)
        mid.setStretchFactor(0, 3)
        mid.setStretchFactor(1, 2)
        mid.setSizes([640, 420])
        layout.addWidget(mid, 1)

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
    def _open_video_meta(self, path: str) -> tuple[float, int, int] | None:
        """Open a video, wire up sliders/labels for it, and set self.video_path.
        Returns (fps, width, height) or None on failure. Does NOT touch the
        profile — the caller decides whether to load or create one."""
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            QMessageBox.critical(self, "Error", f"Cannot open {path}")
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 18.0
        wpx = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        hpx = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        self.video_path = path
        self.start_dt = parse_start_datetime(path)
        self._remember_video(path)
        dur_str = fmt_hms(self.total_frames / fps)
        wall_str = (f"\nrecording starts {self.start_dt:%Y-%m-%d %H:%M:%S}"
                    if self.start_dt else "")
        self.lbl_video.setText(
            f"{Path(path).name}\n{wpx}x{hpx} @ {fps:.1f}fps, "
            f"{self.total_frames} frames ({dur_str}){wall_str}")
        for s in (self.frame_slider, self.range_start):
            s.setMaximum(max(0, self.total_frames - 1))
        self.range_end.setMaximum(self.total_frames)
        self._select_full_range()
        return fps, wpx, hpx

    def _remember_video(self, path: str):
        """Move a video to the front of the recent list (deduped, capped)."""
        rp = str(Path(path).resolve())
        self.recent_videos = [v for v in self.recent_videos
                              if str(Path(v).resolve()) != rp]
        self.recent_videos.insert(0, path)
        del self.recent_videos[20:]

    def open_video(self):
        start_dir = str(paths.INPUTS_DIR if paths.INPUTS_DIR.exists() else paths.ROOT)
        path, _ = QFileDialog.getOpenFileName(
            self, "Open video", start_dir, "Video (*.mp4 *.avi *.mov *.mkv)")
        if not path:
            return
        meta = self._open_video_meta(path)
        if meta is None:
            return
        fps, wpx, hpx = meta

        # Settings live in the loaded preset — keep them and just point them at
        # this video. If nothing is loaded yet, start from defaults.
        if self.profile is None:
            self.profile = new_profile(path, fps, wpx, hpx)
            self.lbl_profile.setText("New settings — save them as a preset above.")
        else:
            self.profile.video_path = str(Path(path).resolve())
            self.profile.fps = fps
            self.profile.width, self.profile.height = wpx, hpx
            name = self.cb_preset.currentText().strip()
            self.lbl_profile.setText(
                f"Using preset “{name}” settings" if name
                else "Using current settings")

        self._apply_profile_to_ui()
        self.seek_frame(0)


    def _pose_model_changed(self, _idx=None):
        """Keep the Poses-tab live tester on the weights chosen here."""
        tab = getattr(self, "poses_tab", None)
        if tab is not None:
            tab.set_pose_weights(self.cb_pose_model.currentData())

    @staticmethod
    def _select_weights(combo, weights: str):
        """Select ``weights`` in a model combo, adding it if the profile names
        something outside our list (hand-edited preset / custom weights) so the
        choice survives a load-save round trip."""
        i = combo.findData(weights)
        if i < 0 and weights:
            combo.addItem(f"{weights} — custom", weights)
            i = combo.count() - 1
        combo.setCurrentIndex(max(0, i))

    def _apply_profile_to_ui(self):
        p = self.profile
        self.canvas.set_zones(p.zones)
        self.canvas.set_floor_points(p.floor.src_points)
        self.floor_enable.setChecked(p.floor.enabled)
        t = p.thresholds
        self.sp_conf.setValue(t.conf); self.sp_imgsz.setValue(t.imgsz)
        qidx = (self._QUALITY_KEYS.index(t.quality)
                if t.quality in self._QUALITY_KEYS else 1)
        self.cb_quality.setCurrentIndex(qidx)
        self._quality_changed(qidx)
        self.sp_buffer.setValue(t.track_buffer); self.sp_idle.setValue(t.idle_seconds)
        self.sp_offidle.setValue(t.offzone_idle_seconds)
        self.sp_motion.setValue(t.motion_threshold)
        self.sp_move.setValue(t.move_threshold)
        self.chk_phone.setChecked(t.phone_enabled)
        self.chk_tiled.setChecked(t.tiled_detection)
        self.chk_reconcile.setChecked(p.reconcile.enabled)
        self._select_weights(self.cb_model, p.model_weights)
        self.chk_ppe.setChecked(p.ppe.enabled)
        self.ed_ppe_weights.setText(p.ppe.weights)
        self.sp_helmet_missing.setValue(p.ppe.helmet_missing_conf)
        self.sp_vest_missing.setValue(p.ppe.vest_missing_conf)
        self.sp_ppe_confirmation.setValue(p.ppe.confirm_seconds)
        self.sp_ppe_height.setValue(p.ppe.min_person_height_px)
        # pose + smoothing
        self.chk_pose.setChecked(p.pose.enabled)
        self._select_weights(self.cb_pose_model, p.pose.pose_weights)
        self.sp_pose_minh.setValue(p.pose.min_person_height_px)
        self.chk_skeleton.setChecked(p.pose.draw_skeleton)
        self.chk_smooth.setChecked(p.smoothing.enabled)
        self.sp_smooth_win.setValue(p.smoothing.median_window)
        self.sp_smooth_min.setValue(p.smoothing.min_state_seconds)
        # scene staffing
        self.chk_scene.setChecked(p.scene.enabled)
        self.sp_scene_expected.setValue(p.scene.expected_people)
        self.sp_scene_win.setValue(p.scene.median_window)
        self.sp_scene_min.setValue(p.scene.min_state_seconds)
        # tabs
        self.poses_tab.set_rules([PoseRule.from_dict(r) for r in p.pose.rules])
        self.priority_tab.set_all(p.priority, p.classification)
        self.range_start.setValue(p.process_range.start_frame)
        self.range_end.setValue(p.process_range.end_frame if p.process_range.end_frame >= 0
                                else self.range_end.maximum())

    def seek_frame(self, idx):
        """Queue a seek. Dragging the slider fires this continuously, so the
        actual decode is debounced — only the frame the user settles on gets
        read, which keeps the drag smooth instead of decoding every tick."""
        if not self.video_path:
            return
        self._pending_frame = idx
        # Update the label immediately: it's free, and the drag should feel
        # responsive even while the image is still catching up.
        self.lbl_frame.setText(f"frame {idx}   •   {self._frame_time_str(idx)}")
        self._seek_timer.start(_SEEK_DEBOUNCE_MS)

    def _do_seek(self):
        """Decode the pending frame, reusing one VideoCapture across seeks —
        reopening the file per seek was the bulk of the old cost."""
        idx = self._pending_frame
        if idx is None or not self.video_path:
            return
        self._pending_frame = None
        if self._seek_cap is None or self._seek_cap_path != self.video_path:
            if self._seek_cap is not None:
                self._seek_cap.release()
            self._seek_cap = cv2.VideoCapture(self.video_path)
            self._seek_cap_path = self.video_path
        self._seek_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self._seek_cap.read()
        if ok:
            self.canvas.set_frame(frame)

    def _select_full_range(self):
        self.range_start.setValue(0)
        self.range_end.setValue(self.range_end.maximum())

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
        t.quality = self._QUALITY_KEYS[self.cb_quality.currentIndex()]
        t.apply_quality()   # resolve imgsz/sub_imgsz from the preset
        t.track_buffer = self.sp_buffer.value(); t.idle_seconds = self.sp_idle.value()
        t.offzone_idle_seconds = self.sp_offidle.value()
        t.motion_threshold = self.sp_motion.value()
        t.move_threshold = self.sp_move.value()
        t.phone_enabled = self.chk_phone.isChecked()
        t.tiled_detection = self.chk_tiled.isChecked()
        p.reconcile.enabled = self.chk_reconcile.isChecked()
        # Keep the phone detector on the same weights as the person detector —
        # the pipeline then reuses the one loaded model instead of a second.
        p.model_weights = self.cb_model.currentData()
        p.phone_model_weights = p.model_weights
        p.ppe.enabled = self.chk_ppe.isChecked()
        p.ppe.weights = self.ed_ppe_weights.text().strip() or profile.PPEConfig().weights
        p.ppe.helmet_missing_conf = self.sp_helmet_missing.value()
        p.ppe.vest_missing_conf = self.sp_vest_missing.value()
        p.ppe.confirm_seconds = self.sp_ppe_confirmation.value()
        p.ppe.min_person_height_px = self.sp_ppe_height.value()
        # pose settings + rules
        p.pose.enabled = self.chk_pose.isChecked()
        p.pose.pose_weights = self.cb_pose_model.currentData()
        p.pose.min_person_height_px = self.sp_pose_minh.value()
        p.pose.draw_skeleton = self.chk_skeleton.isChecked()
        p.pose.rules = [r.to_dict() for r in self.poses_tab.rules]
        # smoothing
        p.smoothing.enabled = self.chk_smooth.isChecked()
        p.smoothing.median_window = self.sp_smooth_win.value()
        p.smoothing.min_state_seconds = self.sp_smooth_min.value()
        # scene staffing
        p.scene.enabled = self.chk_scene.isChecked()
        p.scene.expected_people = self.sp_scene_expected.value()
        p.scene.median_window = self.sp_scene_win.value()
        p.scene.min_state_seconds = self.sp_scene_min.value()
        # priority: merge any pose labels, then read the ordered list
        self.priority_tab.merge_labels([r.label for r in self.poses_tab.rules])
        p.priority = self.priority_tab.get_priority()
        p.classification = self.priority_tab.get_classification()
        p.process_range.start_frame = self.range_start.value()
        p.process_range.end_frame = self.range_end.value()
        return p

    def _save_current_preset(self):
        """Save current settings into the loaded preset (or prompt for a name)."""
        name = self.cb_preset.currentText().strip()
        if not name:
            QMessageBox.information(
                self, "Name the preset",
                "Type a name in the Preset bar's “Save as” box first, then "
                "“Save preset”. This creates your global preset.")
            return
        prof = self._collect_profile() if self.profile else new_profile(
            "", 18.0, 1920, 1080)
        preset.save_preset(name, prof, self.recent_videos)
        self.lbl_preset.setText(f"preset: {name} (saved)")

    def run_analysis(self):
        if not self.profile:
            QMessageBox.warning(self, "No video", "Open a video first.")
            return
        if not self.video_path or not Path(self.profile.video_path).is_file():
            QMessageBox.warning(
                self, "Video unavailable",
                "The selected video is no longer available. Open the video "
                "again before starting analysis.")
            return
        profile = self._collect_profile()
        # persist current settings back into the loaded preset (if any) so a run
        # never silently loses tweaks
        pname = self.cb_preset.currentText().strip()
        if pname:
            preset.save_preset(pname, profile, self.recent_videos)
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
        self.result_tabs.setTabVisible(self.safety_tab_index, bool(res.get("ppe_summary")))
        self.btn_report.setText("Open safety dashboard" if res.get("ppe_summary") else "Open report")
        if res.get("ppe_summary"):
            labels = {
                "coverage_pct": "Coverage",
                "worn_pct_of_verified": "Worn when verifiable",
                "worn_person_seconds": "Worn person-time (s)",
                "missing_person_seconds": "Missing person-time (s)",
                "unverified_person_seconds": "Unverified person-time (s)",
                "missing_episodes": "Missing episodes",
                "tracks_with_missing": "Tracks flagged",
            }
            safety = pd.read_csv(res["ppe_summary"]).set_index("gear")
            for col in safety:
                fmt = ".1f" if col.endswith("_seconds") else ".0f"
                suffix = ""
                if "_pct" in col:
                    fmt, suffix = ".1f", "%"
                safety[col] = safety[col].map(
                    lambda value: "—" if pd.isna(value) else f"{value:{fmt}}{suffix}")
            safety = safety.T
            safety = (safety.rename(index=labels, columns=str.title)
                      .rename_axis("Metric").reset_index())
            self.model_safety.setDataFrame(safety)
            self.tbl_safety.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
            self.result_tabs.setCurrentIndex(self.safety_tab_index)
        self._last_report = res.get("report")
        self.btn_report.setEnabled(bool(self._last_report))
        self._last_output_dir = res.get("output_dir")
        self.btn_folder.setEnabled(bool(self._last_output_dir))
        msg = "Stopped early. " if res.get("stopped") else "Done. "
        outdir = res.get("output_dir")
        head = f"{msg}Saved to:\n  {outdir}\n\nFiles:\n" if outdir else msg + "Outputs:\n"
        self.lbl_out.setText(head +
                             "\n".join(f"  {Path(v).name}" for k, v in res.items()
                                       if k not in ("stopped", "output_dir") and v))

    def _open_report(self):
        if self._last_report:
            from PySide6.QtGui import QDesktopServices
            from PySide6.QtCore import QUrl
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._last_report))

    def _open_output_folder(self):
        if self._last_output_dir:
            from PySide6.QtGui import QDesktopServices
            from PySide6.QtCore import QUrl
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._last_output_dir))

    def _on_fail(self, err: str):
        self.btn_run.setEnabled(True); self.btn_stop.setEnabled(False)
        QMessageBox.critical(self, "Analysis failed", err)
        self.lbl_out.setText("Failed — see dialog.")

    def closeEvent(self, event):
        """Release the reused seek capture so the file isn't left open."""
        if self._seek_cap is not None:
            self._seek_cap.release()
            self._seek_cap = None
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    win = AdminWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
