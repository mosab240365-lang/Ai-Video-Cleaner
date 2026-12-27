"""The picture area: preview, comparison, zoom and mask drawing."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..masks.region import rectangle_stamp, stroke_stamp

COMPARE_MODES = ("original", "processed", "split", "side")
TOOLS = ("move", "rectangle", "brush", "eraser")
GAP = 8


class VideoCanvas(QWidget):
    stamp_drawn = Signal(object, bool)   # full-size mask, erase?
    move_started = Signal(float, float)  # video coordinates
    moved = Signal(float, float)         # total movement so far, in video pixels
    move_finished = Signal()
    zoom_changed = Signal(float)         # current scale (screen pixels per video pixel)
    painted = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 200)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.video_size: tuple[int, int] | None = None
        self.original: QImage | None = None
        self.processed: QImage | None = None
        self.mode = "original"
        self.tool = "rectangle"
        self.brush = 40
        self.split = 0.5
        self.show_masks = True
        self.editable = True
        self._masks: list[tuple[QImage, bool]] = []
        self._zoom = 0.0  # 0 = fit
        self._centre = QPointF(0.5, 0.5)
        self._drag: str | None = None
        self._points: list[tuple[float, float]] = []
        self._press = QPointF()
        self._cursor: QPointF | None = None

    # -- content --------------------------------------------------------------

    def set_video(self, size: tuple[int, int] | None) -> None:
        self.video_size = size
        self.original = self.processed = None
        self._masks = []
        self._drag, self._points = None, []
        self.set_zoom(0)

    def set_images(self, original: QImage, processed: QImage | None) -> None:
        self.original, self.processed = original, processed
        self.update()

    def set_masks(self, masks: list[tuple[np.ndarray, bool]]) -> None:
        """Overlays as (mask, selected?) pairs."""
        self._masks = [(self._overlay(m, selected), selected) for m, selected in masks if m.any()]
        self.update()

    @staticmethod
    def _overlay(mask: np.ndarray, selected: bool) -> QImage:
        height, width = mask.shape
        rgba = np.zeros((height, width, 4), np.uint8)
        on = mask > 0
        rgba[on] = (30, 60, 120, 120) if selected else (60, 45, 15, 80)  # premultiplied BGRA
        edge = on.copy()
        edge[1:-1, 1:-1] &= ~(on[:-2, 1:-1] & on[2:, 1:-1] & on[1:-1, :-2] & on[1:-1, 2:])
        rgba[edge] = (110, 160, 255, 255) if selected else (120, 140, 160, 200)
        return QImage(rgba.data, width, height, 4 * width,
                      QImage.Format.Format_ARGB32_Premultiplied).copy()

    # -- geometry -------------------------------------------------------------

    def _pane(self, second: bool = False) -> QRectF:
        if self.mode != "side":
            return QRectF(self.rect())
        width = (self.width() - GAP) / 2
        return QRectF(width + GAP if second else 0, 0, width, self.height())

    @property
    def scale(self) -> float:
        if not self.video_size:
            return 1.0
        if self._zoom:
            return self._zoom
        pane = self._pane()
        return max(0.01, min(pane.width() / self.video_size[0], pane.height() / self.video_size[1]))

    def video_rect(self, second: bool = False) -> QRectF:
        pane, scale = self._pane(second), self.scale
        width, height = self.video_size[0] * scale, self.video_size[1] * scale

        def place(low, extent, size, centre):
            if size <= extent:
                return low + (extent - size) / 2
            return min(low, max(low + extent - size, low + extent / 2 - centre * size))

        return QRectF(place(pane.x(), pane.width(), width, self._centre.x()),
                      place(pane.y(), pane.height(), height, self._centre.y()), width, height)

    def to_video(self, point: QPointF) -> tuple[float, float]:
        second = self.mode == "side" and self._pane(True).contains(point)
        rect = self.video_rect(second)
        return (point.x() - rect.x()) / self.scale, (point.y() - rect.y()) / self.scale

    def set_zoom(self, zoom: float, anchor: QPointF | None = None) -> None:
        """Set screen pixels per video pixel; 0 fits the picture into the view."""
        if self.video_size and zoom:
            zoom = min(max(zoom, 0.05), 16.0)
            if anchor is not None:
                vx, vy = self.to_video(anchor)
                pane = self._pane()
                x = anchor.x() - (pane.width() + GAP if self.mode == "side"
                                  and anchor.x() > pane.width() else 0)
                self._centre = QPointF(
                    (vx - (x - pane.width() / 2) / zoom) / self.video_size[0],
                    (vy - (anchor.y() - pane.height() / 2) / zoom) / self.video_size[1])
                self._clamp()
        elif not zoom:
            self._centre = QPointF(0.5, 0.5)
        self._zoom = zoom
        self.zoom_changed.emit(self.scale)
        self.update()

    def zoom_by(self, factor: float, anchor: QPointF | None = None) -> None:
        self.set_zoom(self.scale * factor, anchor or QPointF(self._pane().center()))

    def _clamp(self) -> None:
        self._centre = QPointF(min(max(self._centre.x(), 0.0), 1.0),
                               min(max(self._centre.y(), 0.0), 1.0))

    # -- painting -------------------------------------------------------------

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0c0e11"))
        if self.original is None or not self.video_size:
            painter.setPen(QColor("#8d96a5"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Import a video or drop one here")
            painter.end()
            return
        smooth = self.scale < 3
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth)
        if self.mode == "side":
            self._draw(painter, False, self.original, True, "Original")
            self._draw(painter, True, self.processed, False, "Processed")
        elif self.mode == "processed":
            self._draw(painter, False, self.processed, False, "Processed")
        elif self.mode == "split":
            self._draw(painter, False, self.original, True, "Original")
            if self.processed is not None:
                rect = self.video_rect()
                x = rect.x() + rect.width() * self.split
                painter.save()
                painter.setClipRect(QRectF(x, 0, self.width() - x, self.height()))
                painter.drawImage(rect, self.processed)
                self._caption(painter, "Processed", right=True)
                painter.restore()
                painter.setPen(QPen(QColor("white"), 2))
                painter.drawLine(QPointF(x, rect.y()), QPointF(x, rect.bottom()))
                painter.setBrush(QColor("white"))
                painter.drawEllipse(QPointF(x, rect.center().y()), 7, 7)
            else:
                self._caption(painter, "No processed frame here yet", right=True)
        else:
            self._draw(painter, False, self.original, True, "")
        self._draw_tool(painter)
        painter.end()
        self.painted.emit()

    def _draw(self, painter, second, image, masks, caption) -> None:
        pane, rect = self._pane(second), self.video_rect(second)
        painter.save()
        painter.setClipRect(pane)
        if image is None:
            painter.setPen(QColor("#8d96a5"))
            painter.drawText(pane, Qt.AlignmentFlag.AlignCenter,
                             "This frame has not been processed yet.\n"
                             "Use Preview in Cleanup Tools.")
        else:
            painter.drawImage(rect, image)
            if masks and self.show_masks:
                for overlay, _selected in self._masks:
                    painter.drawImage(rect, overlay)
            if caption:
                painter.translate(pane.topLeft())
                self._caption(painter, caption)
        painter.restore()

    def _caption(self, painter, text, right=False) -> None:
        width = painter.fontMetrics().horizontalAdvance(text) + 16
        box = QRectF(self.width() - width - 10 if right else 10, 10, width, 24)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 150))
        painter.drawRoundedRect(box, 4, 4)
        painter.setPen(QColor("white"))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_tool(self, painter) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect, scale = self.video_rect(), self.scale
        if self._drag == "rectangle" and len(self._points) == 2:
            (ax, ay), (bx, by) = self._points
            painter.setPen(QPen(QColor("#5b9dff"), 1.5, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(91, 157, 255, 60))
            painter.drawRect(QRectF(QPointF(rect.x() + ax * scale, rect.y() + ay * scale),
                                    QPointF(rect.x() + bx * scale,
                                            rect.y() + by * scale)).normalized())
        elif self._drag in ("brush", "eraser") and self._points:
            color = QColor(255, 90, 90, 130) if self._drag == "eraser" else \
                QColor(91, 157, 255, 130)
            painter.setPen(QPen(color, max(1.0, self.brush * scale), Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            points = [QPointF(rect.x() + x * scale, rect.y() + y * scale) for x, y in self._points]
            if len(points) == 1:
                painter.drawPoint(points[0])
            else:
                painter.drawPolyline(points)
        if self.tool in ("brush", "eraser") and self._cursor is not None and self.editable:
            painter.setPen(QPen(QColor("white"), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            radius = max(2.0, self.brush * scale / 2)
            painter.drawEllipse(self._cursor, radius, radius)

    # -- mouse ----------------------------------------------------------------

    def _on_divider(self, point: QPointF) -> bool:
        if self.mode != "split" or self.processed is None:
            return False
        rect = self.video_rect()
        return abs(point.x() - (rect.x() + rect.width() * self.split)) < 9

    def mousePressEvent(self, event) -> None:
        if not self.video_size or self.original is None:
            return
        point = event.position()
        self._press = point
        if event.button() == Qt.MouseButton.MiddleButton or (
                event.button() == Qt.MouseButton.RightButton):
            self._drag, self._pan_from = "pan", QPointF(self._centre)
        elif event.button() == Qt.MouseButton.LeftButton:
            if self._on_divider(point):
                self._drag = "divider"
            elif self.editable and self.mode != "processed":
                self._drag = self.tool
                self._points = [self.to_video(point)]
                if self.tool == "move":
                    self.move_started.emit(*self._points[0])
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if not self.video_size:
            return
        point = event.position()
        self._cursor = point
        if self._drag == "pan":
            rect = self.video_rect()
            delta = point - self._press
            self._centre = QPointF(self._pan_from.x() - delta.x() / rect.width(),
                                   self._pan_from.y() - delta.y() / rect.height())
            self._clamp()
        elif self._drag == "divider":
            rect = self.video_rect()
            self.split = min(max((point.x() - rect.x()) / rect.width(), 0.0), 1.0)
        elif self._drag == "rectangle":
            self._points = [self._points[0], self.to_video(point)]
        elif self._drag in ("brush", "eraser"):
            self._points.append(self.to_video(point))
        elif self._drag == "move":
            x, y = self.to_video(point)
            self.moved.emit(x - self._points[0][0], y - self._points[0][1])
        elif self._on_divider(point):
            self.setCursor(Qt.CursorShape.SplitHCursor)
        else:
            self.setCursor(Qt.CursorShape.SizeAllCursor if self.tool == "move"
                           else Qt.CursorShape.CrossCursor)
        self.update()

    def mouseReleaseEvent(self, _event) -> None:
        drag, points = self._drag, self._points
        self._drag, self._points = None, []
        if drag == "move":
            self.move_finished.emit()
        elif drag == "rectangle" and len(points) == 2:
            (ax, ay), (bx, by) = points
            stamp = rectangle_stamp(*self.video_size, ax, ay, bx, by)
            if abs(ax - bx) >= 2 and abs(ay - by) >= 2 and stamp.any():
                self.stamp_drawn.emit(stamp, False)
        elif drag in ("brush", "eraser"):
            stamp = stroke_stamp(*self.video_size, points, self.brush)
            if stamp.any():
                self.stamp_drawn.emit(stamp, drag == "eraser")
        self.update()

    def leaveEvent(self, _event) -> None:
        self._cursor = None
        self.update()

    def wheelEvent(self, event) -> None:
        if self.video_size and event.angleDelta().y():
            self.zoom_by(1.2 ** (event.angleDelta().y() / 120), event.position())

    def resizeEvent(self, _event) -> None:
        self.zoom_changed.emit(self.scale)
