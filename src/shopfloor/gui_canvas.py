"""Interactive frame canvas for marking zones and floor points.

Displays a single video frame scaled to fit, and lets the user:
  - click to add polygon vertices for a work/walkway/neutral zone; double-click
    or press Enter to close it (right-click / Backspace removes the last vertex)
  - click 4 points to define the floor transform (near-L, near-R, far-R, far-L)

All coordinates are stored in the ORIGINAL image space, not display space,
so they remain valid at full resolution.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import (QColor, QImage, QKeyEvent, QMouseEvent, QPainter,
                           QPen, QPolygon, QPixmap)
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
        # A soft floor: large enough to be usable, small enough that the setup
        # splitter can still shrink the canvas on modest screens.
        self.setMinimumSize(320, 180)
        self._frame: np.ndarray | None = None
        self._pixmap: QPixmap | None = None
        self.mode = MODE_ZONE
        self.zone_kind = "work"
        self.zones: list[Zone] = []
        self.floor_points: list[list[float]] = []
        # in-progress polygon: vertices in image space + live cursor in display
        self._poly_pts: list[list[float]] = []
        self._cursor: QPoint | None = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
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
        self._poly_pts = []
        self.zonesChanged.emit()
        self.update()

    def clear_floor(self):
        self.floor_points = []
        self.floorChanged.emit()
        self.update()

    def undo_zone(self):
        # An in-progress polygon takes precedence: drop its last vertex first,
        # then fall back to removing the last committed zone.
        if self._poly_pts:
            self._poly_pts.pop()
            self.update()
            return
        if self.zones:
            self.zones.pop()
            self.zonesChanged.emit()
            self.update()

    def close_polygon(self):
        """Commit the in-progress polygon (needs >= 3 vertices)."""
        if len(self._poly_pts) >= 3:
            n = sum(1 for z in self.zones if z.kind == self.zone_kind) + 1
            self.zones.append(Zone(0, 0, 0, 0, name=f"{self.zone_kind}{n}",
                                   kind=self.zone_kind,
                                   points=[list(p) for p in self._poly_pts]))
            self.zonesChanged.emit()
        self._poly_pts = []
        self.update()

    def cancel_polygon(self):
        self._poly_pts = []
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
            if e.button() == Qt.RightButton:
                # right-click removes the last vertex, or cancels an empty poly
                if self._poly_pts:
                    self._poly_pts.pop()
                self.update()
                return
            ix, iy = self._to_img(e.position().toPoint())
            self._poly_pts.append([round(ix, 1), round(iy, 1)])
            self.update()
        elif self.mode == MODE_FLOOR and len(self.floor_points) < 4:
            ix, iy = self._to_img(e.position().toPoint())
            self.floor_points.append([round(ix, 1), round(iy, 1)])
            self.floorChanged.emit()
            self.update()

    def mouseDoubleClickEvent(self, e: QMouseEvent):
        # double-click finishes the polygon (drops the duplicate point the
        # preceding single-click already added)
        if self.mode == MODE_ZONE and self._poly_pts:
            if len(self._poly_pts) >= 4:
                self._poly_pts.pop()
            self.close_polygon()

    def mouseMoveEvent(self, e: QMouseEvent):
        if self.mode == MODE_ZONE and self._poly_pts:
            self._cursor = e.position().toPoint()
            self.update()

    def keyPressEvent(self, e: QKeyEvent):
        if self.mode == MODE_ZONE:
            if e.key() in (Qt.Key_Return, Qt.Key_Enter):
                self.close_polygon(); return
            if e.key() == Qt.Key_Escape:
                self.cancel_polygon(); return
            if e.key() == Qt.Key_Backspace:
                self.undo_zone(); return
        super().keyPressEvent(e)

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

        # committed zones (polygons; legacy rect zones carry 4 corner points)
        for z in self.zones:
            col = _KIND_COLORS.get(z.kind, QColor(0, 180, 255))
            pts = z.points or [[z.x, z.y], [z.x + z.w, z.y],
                               [z.x + z.w, z.y + z.h], [z.x, z.y + z.h]]
            poly = QPolygon([self._to_disp(px, py) for px, py in pts])
            fill = QColor(col); fill.setAlpha(50)
            painter.setBrush(fill)
            painter.setPen(QPen(col, 2))
            painter.drawPolygon(poly)
            painter.setBrush(Qt.NoBrush)
            painter.drawText(self._to_disp(*pts[0]) + QPoint(3, 14), z.name)

        # in-progress polygon: placed vertices, connecting edges, and a dashed
        # rubber-band from the last vertex to the cursor
        if self._poly_pts:
            col = _KIND_COLORS.get(self.zone_kind, QColor(0, 180, 255))
            disp = [self._to_disp(px, py) for px, py in self._poly_pts]
            painter.setPen(QPen(col, 2))
            painter.setBrush(col)
            for dp in disp:
                painter.drawEllipse(dp, 4, 4)
            painter.setBrush(Qt.NoBrush)
            for i in range(len(disp) - 1):
                painter.drawLine(disp[i], disp[i + 1])
            if self._cursor is not None:
                painter.setPen(QPen(QColor(255, 255, 0), 1, Qt.DashLine))
                painter.drawLine(disp[-1], self._cursor)
                if len(disp) >= 2:   # hint the closing edge back to the start
                    painter.drawLine(self._cursor, disp[0])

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
