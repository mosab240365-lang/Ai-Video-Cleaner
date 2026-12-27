"""The open video with its regions, selection and undo history."""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, QTimer, Signal

from ..errors import CleanFrameError
from ..masks.region import Region
from ..project import Project, autosave_path
from ..video.probe import VideoInfo

log = logging.getLogger(__name__)
UNDO_LIMIT = 60


class Document(QObject):
    opened = Signal()           # another video (or none)
    regions_changed = Signal()  # masks, positions, list or selection
    options_changed = Signal()

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.info: VideoInfo | None = None
        self.project = Project("")
        self.selected_id: str | None = None
        self.default_method = "quick"
        self._undo: list[list[dict]] = []
        self._redo: list[list[dict]] = []
        self._autosave = QTimer(self, singleShot=True, interval=800)
        self._autosave.timeout.connect(self.save_now)

    @property
    def regions(self) -> list[Region]:
        return self.project.regions

    @property
    def selected(self) -> Region | None:
        return next((r for r in self.regions if r.id == self.selected_id), None)

    def open(self, info: VideoInfo, project: Project | None = None) -> None:
        """Show ``info``; without ``project``, earlier work on this file is restored."""
        self.save_now()
        if project is None:
            project = Project(info.path, method=self.default_method)
            path = autosave_path(info.path)
            if path.exists():
                try:
                    project = Project.load(path)
                except CleanFrameError as exc:
                    log.warning("Autosave ignored: %s %s", exc.message, exc.detail)
        project.source = info.path
        fitting = [r for r in project.regions if (r.width, r.height) == (info.width, info.height)]
        if len(fitting) != len(project.regions):
            log.warning("Dropped regions drawn for a different picture size")
        project.regions = fitting
        self.info, self.project = info, project
        self.selected_id = project.regions[0].id if project.regions else None
        self._undo, self._redo = [], []
        self.opened.emit()

    # -- editing --------------------------------------------------------------

    def _snapshot(self) -> list[dict]:
        return [r.to_dict() for r in self.regions]

    def begin_edit(self) -> None:
        """Remember the state before a change so that it can be undone."""
        self._undo.append(self._snapshot())
        del self._undo[:-UNDO_LIMIT]
        self._redo = []

    def changed(self) -> None:
        self._autosave.start()
        self.regions_changed.emit()

    def options_edited(self) -> None:
        self._autosave.start()
        self.options_changed.emit()

    def select(self, region_id: str | None) -> None:
        if region_id != self.selected_id:
            self.selected_id = region_id
            self.regions_changed.emit()

    def add_region(self) -> Region:
        numbers = [int(r.name[7:]) for r in self.regions
                   if r.name.startswith("Region ") and r.name[7:].isdigit()]
        region = Region(f"Region {max(numbers, default=0) + 1}", self.info.width, self.info.height)
        self.regions.append(region)
        self.selected_id = region.id
        return region

    def remove_selected(self) -> None:
        if self.selected is None:
            return
        self.begin_edit()
        index = self.regions.index(self.selected)
        del self.regions[index]
        left = self.regions[min(index, len(self.regions) - 1)] if self.regions else None
        self.selected_id = left.id if left else None
        self.changed()

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def _restore(self, source: list, target: list) -> None:
        if not source:
            return
        target.append(self._snapshot())
        self.project.regions = [Region.from_dict(d) for d in source.pop()]
        if self.selected is None:
            self.selected_id = self.regions[-1].id if self.regions else None
        self.changed()

    def undo(self) -> None:
        self._restore(self._undo, self._redo)

    def redo(self) -> None:
        self._restore(self._redo, self._undo)

    # -- storage --------------------------------------------------------------

    def save_now(self) -> None:
        self._autosave.stop()
        if self.info is None:
            return
        path = autosave_path(self.info.path)
        try:
            if self.regions or path.exists():
                self.project.save(path)
        except CleanFrameError as exc:
            log.error("Autosave failed: %s", exc.detail)
