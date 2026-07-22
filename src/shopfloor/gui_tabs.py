"""Poses and Priority tabs for the admin GUI.

PosesTab: manage pose rules (load presets, add/edit/remove custom rules built
from raw keypoint measures) and a live tester that runs the pose model on the
current reference frame, draws skeletons, and shows which rules fire.

PriorityTab: a drag-to-reorder list that defines which label overrides which
(top = wins) — this drives the pipeline's priority resolver.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMessageBox, QPushButton, QSizePolicy, QSpinBox,
    QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from . import profile
from .keypoints import KP_NAMES
from .pose_rules import (MEASURES, OPERATORS, Condition, PoseRule,
                         default_presets)

_SIDES = ["right", "left"]


def _draw_tag(cv2, img, text, cx, top_y, font_scale, thick, color):
    """Draw a large, high-contrast label centred above (cx, top_y): white text
    on a filled coloured box so it reads clearly on any frame."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, font_scale, thick)
    pad = max(4, int(6 * font_scale))
    x = max(0, cx - tw // 2)
    y = max(th + pad, top_y - pad)               # keep the box on-screen
    x = min(x, img.shape[1] - tw - 2 * pad)
    x = max(0, x)
    cv2.rectangle(img, (x, y - th - pad), (x + tw + 2 * pad, y + base + pad),
                  color, -1)
    cv2.putText(img, text, (x + pad, y), font, font_scale, (255, 255, 255),
                thick, cv2.LINE_AA)


def _free_slot(cx, top_y, text, font_scale, thick, occupied, cv2):
    """Find a vertical position near ``top_y`` whose tag box doesn't collide
    with anything already placed, and record the box in ``occupied``.

    People clustered in depth otherwise stack their tags on the same pixels;
    walking upward keeps every tag readable. Gives up after a few tries so a
    dense frame can't push tags off the top of the image."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, font_scale, thick)
    pad = max(4, int(6 * font_scale))
    bw, bh = tw + 2 * pad, th + base + 2 * pad
    step = bh + 3
    y = top_y
    for _ in range(8):
        x0, x1 = cx - bw // 2, cx + bw // 2
        y0, y1 = y - bh, y
        if not any(x0 < ox1 and x1 > ox0 and y0 < oy1 and y1 > oy0
                   for ox0, oy0, ox1, oy1 in occupied):
            break
        y -= step
    occupied.append((cx - bw // 2, y - bh, cx + bw // 2, y))
    return y


# =====================================================================
# Rule editor dialog
# =====================================================================
class RuleDialog(QDialog):
    """Build/edit a single PoseRule with 1+ conditions from raw measures."""

    def __init__(self, rule: PoseRule | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Pose rule")
        self.resize(560, 460)
        self.rule = rule or PoseRule(conditions=[Condition()])

        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.ed_name = QLineEdit(self.rule.name)
        self.ed_label = QLineEdit(self.rule.label)
        self.cb_combine = QComboBox(); self.cb_combine.addItems(["AND", "OR"])
        self.cb_combine.setCurrentText(self.rule.combine)
        self.sp_min = QDoubleSpinBox(); self.sp_min.setRange(0, 60)
        self.sp_min.setSingleStep(0.5); self.sp_min.setValue(self.rule.min_seconds)
        form.addRow("Name", self.ed_name)
        form.addRow("Emitted label", self.ed_label)
        form.addRow("Combine", self.cb_combine)
        form.addRow("Min seconds", self.sp_min)
        lay.addLayout(form)

        lay.addWidget(QLabel("Conditions (each: measure • operator • threshold):"))
        self.cond_table = QTableWidget(0, 5)
        self.cond_table.setHorizontalHeaderLabels(
            ["measure", "side/args", "op", "threshold", ""])
        self.cond_table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.cond_table)

        row = QHBoxLayout()
        btn_add = QPushButton("+ condition"); btn_add.clicked.connect(
            lambda: self._add_cond(Condition()))
        row.addWidget(btn_add); row.addStretch()
        lay.addLayout(row)

        for c in self.rule.conditions:
            self._add_cond(c)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _add_cond(self, cond: Condition):
        r = self.cond_table.rowCount()
        self.cond_table.insertRow(r)

        cb_measure = QComboBox()
        for key, desc in MEASURES.items():
            cb_measure.addItem(f"{key} — {desc}", key)
        idx = list(MEASURES).index(cond.measure) if cond.measure in MEASURES else 0
        cb_measure.setCurrentIndex(idx)

        ed_args = QLineEdit()  # side or a,b[,c]
        if cond.params.get("side"):
            ed_args.setText(cond.params["side"])
        elif "a" in cond.params:
            ed_args.setText(",".join(str(cond.params[k])
                                     for k in ("a", "b", "c") if k in cond.params))
        ed_args.setPlaceholderText("right/left, or kp indices a,b[,c]")

        cb_op = QComboBox()
        for k, v in OPERATORS.items():
            cb_op.addItem(f"{k} ({v})", k)
        cb_op.setCurrentIndex(list(OPERATORS).index(cond.op)
                              if cond.op in OPERATORS else 0)

        sp_thr = QDoubleSpinBox(); sp_thr.setRange(-1000, 1000)
        sp_thr.setDecimals(2); sp_thr.setSingleStep(0.1)
        sp_thr.setValue(float(cond.threshold) if isinstance(cond.threshold,
                        (int, float)) else 0.0)

        btn_del = QPushButton("✕")
        btn_del.clicked.connect(lambda: self._del_cond(cb_measure))

        self.cond_table.setCellWidget(r, 0, cb_measure)
        self.cond_table.setCellWidget(r, 1, ed_args)
        self.cond_table.setCellWidget(r, 2, cb_op)
        self.cond_table.setCellWidget(r, 3, sp_thr)
        self.cond_table.setCellWidget(r, 4, btn_del)

    def _del_cond(self, marker_widget):
        for r in range(self.cond_table.rowCount()):
            if self.cond_table.cellWidget(r, 0) is marker_widget:
                self.cond_table.removeRow(r)
                return

    def _parse_args(self, measure: str, text: str) -> dict:
        text = text.strip()
        if not text:
            return {}
        if text in _SIDES:
            return {"side": text}
        if "," in text:
            parts = [p.strip() for p in text.split(",")]
            keys = ["a", "b", "c"]
            out = {}
            for k, p in zip(keys, parts):
                try:
                    out[k] = int(p)
                except ValueError:
                    pass
            return out
        return {}

    def result_rule(self) -> PoseRule | None:
        conds = []
        for r in range(self.cond_table.rowCount()):
            measure = self.cond_table.cellWidget(r, 0).currentData()
            args = self.cond_table.cellWidget(r, 1).text()
            op = self.cond_table.cellWidget(r, 2).currentData()
            thr = self.cond_table.cellWidget(r, 3).value()
            # bool operators store bool thresholds
            threshold = bool(thr) if op in ("==", "!=") else thr
            conds.append(Condition(measure=measure, op=op, threshold=threshold,
                                   params=self._parse_args(measure, args)))
        if not conds:
            QMessageBox.warning(self, "No conditions", "Add at least one condition.")
            return None
        return PoseRule(
            name=self.ed_name.text().strip() or "custom_pose",
            label=self.ed_label.text().strip() or "CUSTOM_POSE",
            combine=self.cb_combine.currentText(),
            conditions=conds,
            min_seconds=self.sp_min.value(),
            enabled=self.rule.enabled,
            color=self.rule.color,
        )


# =====================================================================
# Poses tab
# =====================================================================
class PosesTab(QWidget):
    """Owns the list of PoseRules and the live tester."""

    def __init__(self, get_frame_cb, parent=None):
        super().__init__(parent)
        self._get_frame = get_frame_cb   # () -> (frame_bgr | None)
        self._pose_model = None
        self._pose_weights = "yolo11n-pose.pt"   # overridden from Setup
        self.rules: list[PoseRule] = []

        lay = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)

        # left: rules management
        left = QVBoxLayout()
        self.chk_note = QLabel("Pose runs on people taller than the 'pose min "
                               "height px' set in Setup — lower it to reach "
                               "people further back.")
        self.chk_note.setWordWrap(True)
        self.chk_note.setStyleSheet("color:#888;")
        left.addWidget(self.chk_note)

        self.rule_list = QTableWidget(0, 4)
        self.rule_list.setHorizontalHeaderLabels(["on", "name", "label", "min s"])
        self.rule_list.horizontalHeader().setStretchLastSection(True)
        self.rule_list.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.rule_list.setSelectionBehavior(QAbstractItemView.SelectRows)
        left.addWidget(self.rule_list, 1)

        btns = QHBoxLayout()
        b_preset = QPushButton("Load presets")
        b_add = QPushButton("Add")
        b_edit = QPushButton("Edit")
        b_toggle = QPushButton("Enable/disable")
        b_del = QPushButton("Remove")
        b_preset.clicked.connect(self._load_presets)
        b_add.clicked.connect(self._add_rule)
        b_edit.clicked.connect(self._edit_rule)
        b_toggle.clicked.connect(self._toggle_rule)
        b_del.clicked.connect(self._del_rule)
        for b in (b_preset, b_add, b_edit, b_toggle, b_del):
            btns.addWidget(b)
        left.addLayout(btns)
        lw = QWidget(); lw.setLayout(left)
        lw.setMinimumWidth(240)
        split.addWidget(lw)

        # right: live tester
        right = QVBoxLayout()
        right.addWidget(QLabel("Live tester — runs pose on the current "
                               "reference frame:"))
        self.test_view = QLabel("Load a video + reference frame, then Test")
        self.test_view.setAlignment(Qt.AlignCenter)
        self.test_view.setMinimumSize(300, 200)
        self.test_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.test_view.setStyleSheet("background:#1e1e1e;color:#aaa;")
        right.addWidget(self.test_view, 1)
        self.test_result = QLabel("")
        self.test_result.setWordWrap(True)
        right.addWidget(self.test_result)
        b_test = QPushButton("Detect poses on current frame")
        b_test.clicked.connect(self._run_test)
        right.addWidget(b_test)

        # learn-by-example row
        learn = QHBoxLayout()
        learn.addWidget(QLabel("Learn:"))
        self.cb_person = QComboBox()
        self.b_learn = QPushButton("Make rule from selected person")
        self.b_learn.setEnabled(False)
        self.b_learn.clicked.connect(self._learn_from_person)
        learn.addWidget(self.cb_person, 1)
        learn.addWidget(self.b_learn)
        right.addLayout(learn)
        self._last_poses: list[np.ndarray] = []   # detected keypoints (local)

        rw = QWidget(); rw.setLayout(right)
        rw.setMinimumWidth(240)
        split.addWidget(rw)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        lay.addWidget(split)

    # ---- rule table ----
    def set_rules(self, rules: list[PoseRule]):
        self.rules = list(rules)
        self._refresh()

    def _refresh(self):
        self.rule_list.setRowCount(0)
        for rule in self.rules:
            r = self.rule_list.rowCount()
            self.rule_list.insertRow(r)
            self.rule_list.setItem(r, 0, QTableWidgetItem("✓" if rule.enabled else "—"))
            self.rule_list.setItem(r, 1, QTableWidgetItem(rule.name))
            self.rule_list.setItem(r, 2, QTableWidgetItem(rule.label))
            self.rule_list.setItem(r, 3, QTableWidgetItem(f"{rule.min_seconds:g}"))

    def _selected(self) -> int:
        rows = self.rule_list.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    def _load_presets(self):
        existing = {r.name for r in self.rules}
        for p in default_presets():
            if p.name not in existing:
                self.rules.append(p)
        self._refresh()

    def _add_rule(self):
        dlg = RuleDialog(parent=self)
        if dlg.exec() == QDialog.Accepted:
            rule = dlg.result_rule()
            if rule:
                self.rules.append(rule)
                self._refresh()

    def _edit_rule(self):
        i = self._selected()
        if i < 0:
            return
        dlg = RuleDialog(self.rules[i], parent=self)
        if dlg.exec() == QDialog.Accepted:
            rule = dlg.result_rule()
            if rule:
                self.rules[i] = rule
                self._refresh()

    def _toggle_rule(self):
        i = self._selected()
        if i < 0:
            return
        self.rules[i].enabled = not self.rules[i].enabled
        self._refresh()

    def _del_rule(self):
        i = self._selected()
        if i < 0:
            return
        del self.rules[i]
        self._refresh()

    # ---- live tester ----
    def set_pose_weights(self, weights: str):
        """Point the tester at the weights chosen in Setup. Drops any loaded
        model so the next test reloads — otherwise the preview keeps using the
        old model after the user switches."""
        if weights and weights != self._pose_weights:
            self._pose_weights = weights
            self._pose_model = None

    def _ensure_model(self):
        if self._pose_model is None:
            from . import paths
            from ultralytics import YOLO
            self._pose_model = YOLO(str(paths.model_path(self._pose_weights)))

    def _run_test(self):
        frame = self._get_frame()
        if frame is None:
            QMessageBox.warning(self, "No frame", "Open a video first.")
            return
        try:
            self._ensure_model()
        except Exception as e:
            QMessageBox.critical(self, "Pose model", str(e))
            return

        from .keypoints import SKELETON, Keypoints
        import cv2

        res = self._pose_model(frame, conf=0.20, imgsz=1280, verbose=False)[0]
        vis = frame.copy()
        fired_summary: list[str] = []
        self._last_poses = []
        self.cb_person.clear()
        if res.keypoints is not None and len(res.keypoints):
            kdata = res.keypoints.data.cpu().numpy()
            # Scale label/line sizes to the frame so tags stay readable on big
            # camera frames (a 0.5 label is invisible on a 1080p+ still).
            base = max(vis.shape[0], vis.shape[1])
            # Tag size follows each *person's* height, not the frame, so a
            # distant worker gets a small tag instead of one that swamps the
            # scene. Clamped so it stays legible at both extremes.
            frame_scale = base / 1600.0
            occupied: list[tuple[int, int, int, int]] = []
            for idx, kp in enumerate(kdata):
                self._last_poses.append(kp.copy())
                self.cb_person.addItem(f"person {idx}", idx)
                vis_pts = kp[kp[:, 2] >= 0.3]
                person_h = (float(vis_pts[:, 1].max() - vis_pts[:, 1].min())
                            if len(vis_pts) >= 2 else 0.0)
                # a person ~200px tall is the reference; clamp both ends
                font_scale = min(1.1, max(0.34, person_h / 260.0))
                thick = max(1, int(round(2 * font_scale * max(1.0, frame_scale))))
                for a, b in SKELETON:
                    if kp[a, 2] >= 0.3 and kp[b, 2] >= 0.3:
                        cv2.line(vis, (int(kp[a, 0]), int(kp[a, 1])),
                                 (int(kp[b, 0]), int(kp[b, 1])), (0, 255, 0), thick)
                for i in range(len(kp)):
                    if kp[i, 2] >= 0.3:
                        cv2.circle(vis, (int(kp[i, 0]), int(kp[i, 1])),
                                   thick + 1, (0, 255, 255), -1)
                # big "person N" tag with a filled background, anchored above the
                # person's head so it's legible on the reference frame.
                if len(vis_pts):
                    cx = int(vis_pts[:, 0].mean())
                    top = int(vis_pts[:, 1].min())
                else:
                    cx, top = int(kp[:, 0].mean()), int(kp[:, 1].min())
                top = _free_slot(cx, top, f"person {idx}", font_scale, thick,
                                 occupied, cv2)
                _draw_tag(cv2, vis, f"person {idx}", cx, top,
                          font_scale, thick, (0, 200, 255))

                # test enabled rules against this person (no time hysteresis)
                K = Keypoints(kp)
                hits = [r.label for r in self.rules
                        if r.enabled and r.matches_now(K)]
                if hits:
                    fired_summary.append(f"person {idx}: {', '.join(hits)}")
                    tag = ",".join(hits)
                    hy = _free_slot(cx, top, tag, font_scale, thick,
                                    occupied, cv2)
                    _draw_tag(cv2, vis, tag, cx, hy, font_scale, thick,
                              (255, 0, 255))

        h, w = vis.shape[:2]
        rgb = vis[:, :, ::-1].copy()
        img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        self.test_view.setPixmap(QPixmap.fromImage(img).scaled(
            self.test_view.width(), self.test_view.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation))
        n = len(res.keypoints) if res.keypoints is not None else 0
        self.b_learn.setEnabled(n > 0)
        self.test_result.setText(
            f"Detected {n} pose(s). "
            + ("Rules fired (instant, no min-duration): " + "; ".join(fired_summary)
               if fired_summary else "No rules fired on this frame.")
            + "\nPick a person below and 'Make rule' to learn their pose.")

    def _learn_from_person(self):
        idx = self.cb_person.currentData()
        if idx is None or idx >= len(self._last_poses):
            return
        from .keypoints import Keypoints
        from .pose_rules import rule_from_example
        rule = rule_from_example(Keypoints(self._last_poses[idx]))
        if not rule.conditions:
            QMessageBox.warning(self, "Not enough keypoints",
                                "This person's keypoints were too incomplete to "
                                "learn a reliable pose. Pick a clearer/closer one.")
            return
        # open the editor pre-filled so the user names + tunes it
        dlg = RuleDialog(rule, parent=self)
        if dlg.exec() == QDialog.Accepted:
            out = dlg.result_rule()
            if out:
                self.rules.append(out)
                self._refresh()


# =====================================================================
# Priority tab
# =====================================================================
#: Row tints for each class, so the productive/unproductive split is readable
#: at a glance without reading every combo box.
_CLASS_TINT = {
    profile.PRODUCTIVE: "#e8f5e9",
    profile.UNPRODUCTIVE: "#fdeaea",
    profile.NEUTRAL: "#f2f2f2",
}
_CLASS_LABEL = {
    profile.PRODUCTIVE: "Productive",
    profile.UNPRODUCTIVE: "Unproductive",
    profile.NEUTRAL: "Neutral (ignored)",
}


class PriorityTab(QWidget):
    """Drag-to-reorder label table; top overrides everything below it, and each
    row carries the productive / unproductive call that drives the report.

    Priority and classification live in one table on purpose: they are the same
    set of labels, so a second tab would only create two lists to keep in sync.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            "Override priority — drag to reorder. When a track matches several "
            "labels in one frame, the one HIGHER in this list wins."))
        lay.addWidget(QLabel(
            "Each label also counts as productive or unproductive — this is "
            "what the report's headline number is built from. 'Neutral' time "
            "is shown but left out of the ratio."))

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["label (top = wins)", "counts as"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 300)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        # row-granular internal drag = reorder, same feel as the old list
        self.table.setDragDropMode(QAbstractItemView.InternalMove)
        self.table.setDragDropOverwriteMode(False)
        self.table.setDefaultDropAction(Qt.MoveAction)
        self.table.model().rowsMoved.connect(self._on_rows_moved)
        lay.addWidget(self.table, 1)

        self.summary = QLabel("")
        self.summary.setStyleSheet("font-weight:600;")
        lay.addWidget(self.summary)

        hint = QLabel("Top = wins. Pose labels you add in the Poses tab are "
                      "merged in automatically when you save, as Neutral — set "
                      "them here so they count.")
        hint.setStyleSheet("color:#888;")
        lay.addWidget(hint)

        # label -> class, authoritative between rebuilds of the table
        self._classes: dict[str, str] = {}

    # ---- rows ----
    def _add_row(self, label: str, cls: str):
        r = self.table.rowCount()
        self.table.insertRow(r)
        item = QTableWidgetItem(label)
        # the label cell is the drag handle; it must not be independently
        # draggable-into, only moved as part of its row
        item.setFlags(item.flags() & ~Qt.ItemIsDropEnabled)
        self.table.setItem(r, 0, item)

        cb = QComboBox()
        for key in profile.CLASSES:
            cb.addItem(_CLASS_LABEL[key], key)
        cb.setCurrentIndex(list(profile.CLASSES).index(cls))
        cb.currentIndexChanged.connect(
            lambda _i, lab=label, box=cb: self._on_class_changed(lab, box))
        self.table.setCellWidget(r, 1, cb)
        self._tint_row(r, cls)

    def _tint_row(self, row: int, cls: str):
        item = self.table.item(row, 0)
        if item is not None:
            item.setBackground(QColor(_CLASS_TINT.get(cls, "#f2f2f2")))
            item.setForeground(QColor("#161a1e"))

    def _on_class_changed(self, label: str, box: QComboBox):
        cls = box.currentData()
        self._classes[label] = cls
        for r in range(self.table.rowCount()):
            it = self.table.item(r, 0)
            if it is not None and it.text() == label:
                self._tint_row(r, cls)
                break
        self._update_summary()

    def _on_rows_moved(self, *_args):
        # Qt moves the label cells but drops the cell widgets, so rebuild the
        # combos from the (preserved) label order and our class map.
        self.set_all(self.get_priority(), self._classes)

    def _update_summary(self):
        counts = Counter(self._classes.get(l, profile.NEUTRAL)
                         for l in self.get_priority())
        self.summary.setText(
            f"{counts[profile.PRODUCTIVE]} productive · "
            f"{counts[profile.UNPRODUCTIVE]} unproductive · "
            f"{counts[profile.NEUTRAL]} neutral")

    # ---- public API ----
    def set_all(self, order: list[str], classes: dict[str, str]):
        """Populate both the order and the per-label classification."""
        self._classes = {l: classes.get(l, profile.NEUTRAL) for l in order}
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for lab in order:
            self._add_row(lab, self._classes[lab])
        self.table.blockSignals(False)
        self._update_summary()

    def set_priority(self, order: list[str]):
        self.set_all(order, self._classes)

    def get_priority(self) -> list[str]:
        return [self.table.item(i, 0).text()
                for i in range(self.table.rowCount())
                if self.table.item(i, 0) is not None]

    def get_classification(self) -> dict[str, str]:
        return {l: self._classes.get(l, profile.NEUTRAL)
                for l in self.get_priority()}

    def merge_labels(self, labels: list[str]):
        """Add any pose labels not already present (near the top, above
        WORKING). New labels land as Neutral — an unreviewed pose rule must
        never silently count as work."""
        cur = self.get_priority()
        have = set(cur)
        new = [l for l in labels if l not in have]
        if not new:
            return
        classes = dict(self._classes)
        for l in new:
            classes.setdefault(l, profile.NEUTRAL)
        # insert new labels just before WORKING if present, else at top
        anchor = cur.index("WORKING") if "WORKING" in cur else 0
        self.set_all(cur[:anchor] + new + cur[anchor:], classes)
