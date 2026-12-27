"""Start page: open footage, recent files, and what is ready."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from ..config.paths import data_dir
from ..config.settings import write_json
from ..models.manager import ModelManager
from .hardware import HardwareMonitor
from .widgets import button, card, label, row, set_role

log = logging.getLogger(__name__)
RECENT_LIMIT = 12


class RecentFiles:
    def __init__(self):
        self.path = data_dir() / "recent.json"
        try:
            data = json.loads(self.path.read_text("utf-8"))
            self.items = [str(p) for p in data][:RECENT_LIMIT]
        except (OSError, ValueError, TypeError):
            self.items = []

    def add(self, path: str) -> None:
        self.items = [path, *(p for p in self.items if p != path)][:RECENT_LIMIT]
        self.save()

    def clear(self) -> None:
        self.items = []
        self.save()

    def save(self) -> None:
        try:
            write_json(self.path, self.items)
        except OSError:
            log.exception("Recent files could not be saved")


class HomePage(QWidget):
    import_video = Signal()
    open_project = Signal()
    sample_video = Signal()
    open_recent = Signal(str)
    open_settings = Signal()

    def __init__(self, models: ModelManager, hardware: HardwareMonitor):
        super().__init__()
        self.models, self.hardware = models, hardware
        self.recent = RecentFiles()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 28, 32, 24)
        layout.setSpacing(16)
        layout.addWidget(label("Clean up your footage", "title"))
        layout.addWidget(label(
            "Remove captions, logos and objects from videos you own or may edit. "
            "Everything is processed on this computer; no video is ever uploaded.",
            "muted", wrap=True))
        self.import_button = button("Import video", self.import_video.emit, primary=True)
        self.project_button = button("Open project", self.open_project.emit)
        self.sample_button = button("Try a sample video", self.sample_video.emit,
                                    tip="Creates a short test clip on this computer")
        layout.addLayout(row(self.import_button, self.project_button, self.sample_button,
                             stretch=True))

        columns = QHBoxLayout()
        columns.setSpacing(16)
        recent, inner = card()
        self.clear_button = button("Clear list", self._clear)
        head = row(label("Recent videos", "heading"))
        head.addStretch(1)
        head.addWidget(self.clear_button)
        inner.addLayout(head)
        self.list = QListWidget()
        self.list.itemActivated.connect(
            lambda item: self.open_recent.emit(item.data(Qt.ItemDataRole.UserRole)))
        inner.addWidget(self.list, 1)
        columns.addWidget(recent, 3)

        side = QVBoxLayout()
        status, inner = card()
        inner.addWidget(label("This computer", "heading"))
        self.hardware_text = label("", wrap=True)
        self.model_text = label("", wrap=True)
        inner.addWidget(self.hardware_text)
        inner.addWidget(self.model_text)
        self.settings_button = button("Hardware and AI models", self.open_settings.emit)
        inner.addLayout(row(self.settings_button, stretch=True))
        side.addWidget(status)
        steps, inner = card()
        inner.addWidget(label("How it works", "heading"))
        for text in ("1.  Import a video and mark what should go: a box, or paint it.",
                     "2.  If it moves, let the program track it and correct where needed.",
                     "3.  Choose Quick or AI cleanup and preview a short part.",
                     "4.  Export. The original file is never changed."):
            inner.addWidget(label(text, wrap=True))
        side.addWidget(steps)
        side.addStretch(1)
        columns.addLayout(side, 2)
        layout.addLayout(columns, 1)
        hardware.changed.connect(self.refresh)
        self.refresh()

    def add_recent(self, path: str) -> None:
        self.recent.add(path)
        self.refresh()

    def _clear(self) -> None:
        self.recent.clear()
        self.refresh()

    def refresh(self) -> None:
        self.list.clear()
        for path in self.recent.items:
            exists = Path(path).exists()
            item = QListWidgetItem(Path(path).name + ("" if exists else "   (file not found)"))
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(path)
            if not exists:
                item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.list.addItem(item)
        self.clear_button.setEnabled(bool(self.recent.items))
        if not self.recent.items:
            item = QListWidgetItem("Videos you open appear here.")
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.list.addItem(item)
        text, role = self.hardware.headline()
        self.hardware_text.setText(text)
        set_role(self.hardware_text, role)
        ready = self.models.status("fgt") == "installed"
        self.model_text.setText("AI model installed" if ready else
                                "AI model not installed. Quick Cleanup works without it.")
        set_role(self.model_text, "ok" if ready else "warning")
