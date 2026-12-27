"""Timeline with playhead, active range, tracked spans and keyframes of the region."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ..masks.region import Region
from .widgets import format_time

MARGIN = 10


class Timeline(QWidget):
    seek = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(58)
        self.setMouseTracking(True)
        self.frames = 0
        self.fps = 25.0
        self.position = 0
        self.region: Region | None = None
        self.processed: tuple[int, int] | None = None

    def set_video(self, frames: int, fps: float) -> None:
        self.frames, self.fps, self.position = frames, fps, 0
        self.region = self.processed = None
        self.update()

    def set_position(self, frame: int) -> None:
        self.position = frame
        self.update()

    def set_region(self, region: Region | None) -> None:
        self.region = region
        self.update()

    def set_processed(self, span: tuple[int, int] | None) -> None:
        self.processed = span
        self.update()

    def x_of(self, frame: float) -> float:
        return MARGIN + (self.width() - 2 * MARGIN) * frame / max(1, self.frames - 1)

    def frame_at(self, x: float) -> int:
        share = (x - MARGIN) / max(1, self.width() - 2 * MARGIN)
        return round(min(max(share, 0.0), 1.0) * max(0, self.frames - 1))

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bar = QRectF(MARGIN, 24, self.width() - 2 * MARGIN, 18)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#242a33"))
        painter.drawRoundedRect(bar, 3, 3)
        if not self.frames:
            painter.end()
            return
        self._draw_ticks(painter)
        painter.setPen(Qt.PenStyle.NoPen)
        if self.region is not None and self.region.masks:
            last = self.region.last_frame
            last = self.frames - 1 if last is None else min(last, self.frames - 1)
            self._span(painter, self.region.first_frame, last, "#2f4f7f", bar)
            tracked = sorted(k for k, p in self.region.poses.items() if not p.manual)
            if tracked:
                start = previous = tracked[0]
                for frame in [*tracked[1:], None]:
                    if frame != previous + 1:
                        self._span(painter, start, previous, "#3f9a68",
                                   QRectF(bar.x(), bar.y() + 6, bar.width(), 6))
                        start = frame
                    previous = frame
            painter.setBrush(QColor("#f2b84b"))
            keys = {k for k, p in self.region.poses.items() if p.manual} | (
                set(self.region.masks) if len(self.region.masks) > 1 else set())
            for frame in keys:
                x, y = self.x_of(frame), bar.center().y()
                painter.drawPolygon(QPolygonF([QPointF(x, y - 6), QPointF(x + 5, y),
                                               QPointF(x, y + 6), QPointF(x - 5, y)]))
        if self.processed:
            self._span(painter, *self.processed, "#5fd08a", QRectF(0, 45, self.width(), 4))
        x = self.x_of(self.position)
        painter.setPen(QPen(QColor("white"), 2))
        painter.drawLine(QPointF(x, 18), QPointF(x, 50))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("white"))
        painter.drawPolygon(QPolygonF([QPointF(x - 6, 14), QPointF(x + 6, 14), QPointF(x, 22)]))
        painter.end()

    def _span(self, painter, first, last, color, bar) -> None:
        painter.setBrush(QColor(color))
        x0, x1 = self.x_of(first), self.x_of(last)
        painter.drawRoundedRect(QRectF(x0, bar.y(), max(2.0, x1 - x0), bar.height()), 2, 2)

    def _draw_ticks(self, painter) -> None:
        duration = self.frames / self.fps
        steps = (1, 2, 5, 10, 30, 60, 120, 300, 600, 1800, 3600)
        step = next((s for s in steps if duration / s <= self.width() / 80), 7200)
        painter.setPen(QColor("#8d96a5"))
        font = painter.font()
        font.setPixelSize(10)
        painter.setFont(font)
        second = 0
        while second < duration:
            x = self.x_of(second * self.fps)
            painter.drawText(QPointF(x + 2, 10), format_time(second))
            painter.drawLine(QPointF(x, 2), QPointF(x, 12))
            second += step

    def mousePressEvent(self, event) -> None:
        if self.frames and event.button() == Qt.MouseButton.LeftButton:
            self.seek.emit(self.frame_at(event.position().x()))

    def mouseMoveEvent(self, event) -> None:
        if not self.frames:
            return
        frame = self.frame_at(event.position().x())
        self.setToolTip(f"Frame {frame}, {format_time(frame / self.fps)}")
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.seek.emit(frame)
