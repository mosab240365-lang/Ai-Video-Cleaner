"""Small shared building blocks."""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

log = logging.getLogger(__name__)


def label(text: str = "", role: str = "", wrap: bool = False) -> QLabel:
    widget = QLabel(text)
    widget.setWordWrap(wrap)
    if role:
        widget.setProperty("role", role)
    return widget


def set_role(widget: QWidget, role: str) -> None:
    widget.setProperty("role", role)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def button(text: str, slot=None, primary: bool = False, tip: str = "",
           checkable: bool = False) -> QPushButton:
    widget = QPushButton(text)
    widget.setCheckable(checkable)
    if primary:
        widget.setProperty("primary", True)
    if tip:
        widget.setToolTip(tip)
    if slot is not None:
        widget.clicked.connect(lambda _checked=False: slot())
    return widget


def row(*items, stretch: bool = False) -> QHBoxLayout:
    layout = QHBoxLayout()
    layout.setSpacing(6)
    for item in items:
        layout.addWidget(item)
    if stretch:
        layout.addStretch(1)
    return layout


def card() -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(8)
    return frame, layout


def scrolling(content: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(content)
    return area


def format_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours, rest = divmod(int(seconds), 3600)
    minutes, whole = divmod(rest, 60)
    return (f"{hours}:" if hours else "") + f"{minutes:02d}:{whole:02d}"


def format_size(size: float) -> str:
    for unit in ("B", "KB", "MB"):
        if size < 1000:
            return f"{size:.0f} {unit}"
        size /= 1000
    return f"{size:.2f} GB"


def show_error(parent: QWidget | None, message: str, detail: str = "") -> None:
    log.error("Shown to user: %s | %s", message, detail)
    box = QMessageBox(QMessageBox.Icon.Warning, "CleanFrame AI", message,
                      QMessageBox.StandardButton.Ok, parent)
    if detail:
        box.setDetailedText(detail)
    box.exec()


def show_info(parent: QWidget | None, message: str) -> None:
    QMessageBox.information(parent, "CleanFrame AI", message)


def ask(parent: QWidget | None, question: str) -> bool:
    return QMessageBox.question(parent, "CleanFrame AI", question) == \
        QMessageBox.StandardButton.Yes


def open_path(path: str) -> bool:
    return QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
