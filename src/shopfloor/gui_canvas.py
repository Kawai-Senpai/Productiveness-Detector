"""Interactive frame canvas for marking zones and floor points.

Displays a single video frame scaled to fit, and lets the user:
  - drag rectangles to add work/walkway/neutral zones
  - click 4 points to define the floor transform (near-L, near-R, far-R, far-L)

All coordinates are stored in the ORIGINAL image space, not display space,
so they remain valid at full resolution.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from .profile import Zone

MODE_ZONE = "zone"
MODE_FLOOR = "floor"

_KIND_COLORS = {"work": QColor(0, 180, 255), "walkway": QColor(160, 160, 160),
                "neutral": QColor(120, 120, 120)}


class FrameCanvas(QWidget):
    zonesChanged = Signal()
    floorChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 360)
        self._frame: np.ndarray | None = None
        self._pixmap: QPixmap | None = None
        self.mode = MODE_ZONE
        self.zone_kind = "work"
        self.zones: list[Zone] = []
        self.floor_points: list[list[float]] = []
        self._drag_start: QPoint | None = None
        self._drag_now: QPoint | None = None
        # display geometry
        self._scale = 1.0
        self._off = QPoint(0, 0)
        self._img_w = 1
        self._img_h = 1

    # ---- data ----
    def set_frame(self, frame_bgr: np.ndarray):
        self._frame = frame_bgr
        self._img_h, self._img_w = frame_bgr.shape[:2]
        rgb = frame_bgr[:, :, ::-1].copy()
        img = QImage(rgb.data, self._img_w, self._img_h,
                     3 * self._img_w, QImage.Format_RGB888)
        self._pixmap = QPixmap.fromImage(img)
        self.update()

    def set_zones(self, zones: list[Zone]):
        self.zones = list(zones)
        self.update()

    def set_floor_points(self, pts: list[list[float]]):
        self.floor_points = list(pts)
        self.update()

    def clear_zones(self):
        self.zones = []
        self.zonesChanged.emit()
        self.update()

    def clear_floor(self):
        self.floor_points = []
        self.floorChanged.emit()
        self.update()

    def undo_zone(self):
        if self.zones:
            self.zones.pop()
            self.zonesChanged.emit()
            self.update()

    # ---- coordinate mapping ----
    def _recompute_geom(self):
        if self._pixmap is None:
            return
        cw, ch = self.width(), self.height()
        self._scale = min(cw / self._img_w, ch / self._img_h)
        dw, dh = self._img_w * self._scale, self._img_h * self._scale
        self._off = QPoint(int((cw - dw) / 2), int((ch - dh) / 2))

    def _to_img(self, p: QPoint) -> tuple[float, float]:
        x = (p.x() - self._off.x()) / self._scale
        y = (p.y() - self._off.y()) / self._scale
        return (max(0, min(self._img_w, x)), max(0, min(self._img_h, y)))

    def _to_disp(self, x: float, y: float) -> QPoint:
        return QPoint(int(self._off.x() + x * self._scale),
                      int(self._off.y() + y * self._scale))

    # ---- events ----
    def mousePressEvent(self, e: QMouseEvent):
        if self._pixmap is None:
            return
        if self.mode == MODE_ZONE:
            self._drag_start = e.position().toPoint()
            self._drag_now = self._drag_start
        elif self.mode == MODE_FLOOR and len(self.floor_points) < 4:
            ix, iy = self._to_img(e.position().toPoint())
            self.floor_points.append([round(ix, 1), round(iy, 1)])
            self.floorChanged.emit()
            self.update()

    def mouseMoveEvent(self, e: QMouseEvent):
        if self.mode == MODE_ZONE and self._drag_start is not None:
            self._drag_now = e.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, e: QMouseEvent):
        if self.mode == MODE_ZONE and self._drag_start is not None:
            x1, y1 = self._to_img(self._drag_start)
            x2, y2 = self._to_img(e.position().toPoint())
            self._drag_start = self._drag_now = None
            x, y = int(min(x1, x2)), int(min(y1, y2))
            w, h = int(abs(x2 - x1)), int(abs(y2 - y1))
            if w > 8 and h > 8:
                n = sum(1 for z in self.zones if z.kind == self.zone_kind) + 1
                self.zones.append(Zone(x, y, w, h,
                                       name=f"{self.zone_kind}{n}",
                                       kind=self.zone_kind))
                self.zonesChanged.emit()
            self.update()

    def resizeEvent(self, e):
        self._recompute_geom()
        super().resizeEvent(e)

    def paintEvent(self, e):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(30, 30, 30))
        if self._pixmap is None:
            painter.setPen(QColor(200, 200, 200))
            painter.drawText(self.rect(), Qt.AlignCenter, "Load a video to begin")
            return
        self._recompute_geom()
        painter.drawPixmap(QRect(self._off.x(), self._off.y(),
                                 int(self._img_w * self._scale),
                                 int(self._img_h * self._scale)), self._pixmap)

        # zones
        for z in self.zones:
            col = _KIND_COLORS.get(z.kind, QColor(0, 180, 255))
            painter.setPen(QPen(col, 2))
            tl = self._to_disp(z.x, z.y)
            br = self._to_disp(z.x + z.w, z.y + z.h)
            painter.drawRect(QRect(tl, br))
            painter.drawText(tl + QPoint(3, 14), z.name)

        # in-progress drag
        if self._drag_start and self._drag_now:
            painter.setPen(QPen(QColor(255, 255, 0), 1, Qt.DashLine))
            painter.drawRect(QRect(self._drag_start, self._drag_now))

        # floor points + polygon
        labels = ["nL", "nR", "fR", "fL"]
        painter.setPen(QPen(QColor(255, 120, 0), 2))
        disp_pts = [self._to_disp(px, py) for px, py in self.floor_points]
        for i, dp in enumerate(disp_pts):
            painter.setBrush(QColor(255, 120, 0))
            painter.drawEllipse(dp, 5, 5)
            painter.drawText(dp + QPoint(7, 4), labels[i] if i < 4 else str(i))
        if len(disp_pts) >= 2:
            painter.setBrush(Qt.NoBrush)
            for i in range(len(disp_pts)):
                if i + 1 < len(disp_pts) or len(disp_pts) == 4:
                    painter.drawLine(disp_pts[i], disp_pts[(i + 1) % len(disp_pts)])
