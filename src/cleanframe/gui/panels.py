"""Side panels of the workspace: regions, cleanup method and tracking, export."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QInputDialog,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QRadioButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..config.settings import Settings
from ..export.encoder import ENCODERS, ExportSettings
from ..masks.region import Pose
from ..video.ffmpeg import has_encoder
from .document import Document
from .widgets import button, format_size, format_time, label, row, set_role


class Panel(QWidget):
    def __init__(self, document: Document):
        super().__init__()
        self.document = document
        self.column = QVBoxLayout(self)
        self.column.setContentsMargins(4, 0, 8, 8)
        self.column.setSpacing(6)

    def group(self, title: str) -> QVBoxLayout:
        box = QGroupBox(title)
        layout = QVBoxLayout(box)
        layout.setSpacing(8)
        self.column.addWidget(box)
        return layout


class RegionPanel(Panel):
    tool_changed = Signal(str)
    brush_changed = Signal(int)

    def __init__(self, document: Document, frame_getter):
        super().__init__(document)
        self._frame = frame_getter
        self._loading = False

        video = self.group("Video")
        self.video_text = label("No video is open.", "muted", wrap=True)
        self.video_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        video.addWidget(self.video_text)

        tools = self.group("Select what to remove")
        self.tools = QButtonGroup(self)
        line = []
        for name, text, tip in (
                ("rectangle", "Rectangle", "Drag a box (R)"),
                ("brush", "Brush", "Paint over the area (B)"),
                ("eraser", "Eraser", "Remove parts of the selection (E)"),
                ("move", "Move", "Drag the region to another place (M)")):
            tool = button(text, tip=tip, checkable=True)
            tool.setObjectName(f"tool_{name}")
            tool.clicked.connect(lambda _c, n=name: self.tool_changed.emit(n))
            self.tools.addButton(tool)
            line.append(tool)
            tool.setStyleSheet("padding: 6px 7px;")
        line[0].setChecked(True)
        tools.addLayout(row(*line))
        self.brush = QSlider(Qt.Orientation.Horizontal)
        self.brush.setRange(2, 300)
        self.brush.setValue(40)
        self.brush_text = label("40 px", "muted")
        self.brush.valueChanged.connect(self._brush_moved)
        tools.addLayout(row(label("Brush size"), self.brush, self.brush_text))
        self.undo = button("Undo", document.undo, tip="Ctrl+Z")
        self.redo = button("Redo", document.redo, tip="Ctrl+Y")
        tools.addLayout(row(self.undo, self.redo, stretch=True))

        regions = self.group("Regions")
        self.list = QListWidget()
        self.list.setFixedHeight(110)
        self.list.currentItemChanged.connect(self._list_selected)
        self.list.itemChanged.connect(self._list_toggled)
        regions.addWidget(self.list)
        self.new = button("New", self._new, tip="Start another region with its own settings")
        self.rename = button("Rename", self._rename)
        self.delete = button("Delete", document.remove_selected, tip="Delete the region (Del)")
        regions.addLayout(row(self.new, self.rename, self.delete, stretch=True))

        self.details = self.group("Selected region")
        self.refine = QComboBox()
        self.refine.addItem("Everything inside", "area")
        self.refine.addItem("Only text inside (captions)", "text")
        self.refine.setToolTip("For captions, removing only the letters keeps the picture "
                               "between them and gives a better result.")
        self.refine.currentIndexChanged.connect(self._refine_changed)
        self.details.addLayout(row(label("Remove"), self.refine))
        self.grow = QSpinBox()
        self.grow.setRange(0, 60)
        self.grow.setSuffix(" px")
        self.grow.setToolTip("Extends the region at its edge to include soft borders")
        self.grow.valueChanged.connect(self._grow_changed)
        self.details.addLayout(row(label("Expand edge"), self.grow, stretch=True))
        self.range_text = label("", "muted")
        self.details.addWidget(self.range_text)
        self.from_here = button("Start here", lambda: self._range("first"),
                                tip="The region begins at the current frame")
        self.until_here = button("End here", lambda: self._range("last"),
                                 tip="The region ends at the current frame")
        self.whole = button("Whole video", lambda: self._range("whole"))
        self.details.addLayout(row(self.from_here, self.until_here, self.whole))
        self.mask_key = button("New shape from this frame", self._add_mask_key,
                               tip="Later drawing changes the shape only from this frame on")
        self.details.addWidget(self.mask_key)
        self.column.addStretch(1)
        document.opened.connect(self._opened)
        document.regions_changed.connect(self.refresh)
        self.refresh()

    def _brush_moved(self, value: int) -> None:
        self.brush_text.setText(f"{value} px")
        self.brush_changed.emit(value)

    def select_tool(self, name: str) -> None:
        self.findChild(QWidget, f"tool_{name}").click()

    def _opened(self) -> None:
        info = self.document.info
        audio = "none"
        if info.audio:
            audio = ", ".join(f"{a.codec.upper()} {a.channels} ch" for a in info.audio)
        lines = [f"<b>{Path(info.path).name}</b>",
                 f"{info.width} × {info.height}, {info.fps:.3f} fps"
                 + (" (variable)" if info.variable_fps else ""),
                 f"{format_time(info.duration)}, {info.frame_count} frames",
                 f"Video: {info.codec.upper()}, {info.pixel_format}" + (", HDR" if info.is_hdr
                                                                        else ""),
                 f"Audio: {audio}", f"Size: {format_size(info.size_bytes)}"]
        self.video_text.setText("<br>".join(lines))
        set_role(self.video_text, "")
        self.brush.setValue(max(8, info.height // 24))
        self.refresh()

    def refresh(self) -> None:
        self._loading = True
        document, region = self.document, self.document.selected
        self.list.clear()
        for r in document.regions:
            item = QListWidgetItem(r.name)
            item.setData(Qt.ItemDataRole.UserRole, r.id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if r.enabled else Qt.CheckState.Unchecked)
            self.list.addItem(item)
            if region is r:
                self.list.setCurrentItem(item)
        has_video = document.info is not None
        self.undo.setEnabled(document.can_undo)
        self.redo.setEnabled(document.can_redo)
        self.new.setEnabled(has_video)
        for tool in self.tools.buttons():
            tool.setEnabled(has_video)
        for widget in (self.rename, self.delete, self.refine, self.grow, self.from_here,
                       self.until_here, self.whole, self.mask_key):
            widget.setEnabled(region is not None)
        if region is not None:
            self.refine.setCurrentIndex(self.refine.findData(region.refine))
            self.grow.setValue(region.grow)
            last = region.last_frame
            whole = region.first_frame == 0 and last is None
            end = document.info.frame_count - 1 if last is None else last
            self.range_text.setText("Active in the whole video" if whole else
                                    f"Active from frame {region.first_frame} to {end}")
        else:
            self.range_text.setText("Draw on the video to create a region." if has_video else "")
        self._loading = False

    def _list_selected(self, item, _previous) -> None:
        if not self._loading and item is not None:
            region_id = item.data(Qt.ItemDataRole.UserRole)
            self.document.selected_id = region_id
            self.document.regions_changed.emit()

    def _list_toggled(self, item) -> None:
        if self._loading:
            return
        region = next(r for r in self.document.regions
                      if r.id == item.data(Qt.ItemDataRole.UserRole))
        self.document.begin_edit()
        region.enabled = item.checkState() == Qt.CheckState.Checked
        self.document.changed()

    def _new(self) -> None:
        self.document.begin_edit()
        self.document.add_region()
        self.document.changed()

    def _rename(self) -> None:
        region = self.document.selected
        name, ok = QInputDialog.getText(self, "Rename region", "Name:", text=region.name)
        if ok and name.strip():
            self.document.begin_edit()
            region.name = name.strip()
            self.document.changed()

    def _refine_changed(self) -> None:
        if not self._loading:
            self.document.begin_edit()
            self.document.selected.refine = self.refine.currentData()
            self.document.changed()

    def _grow_changed(self, value: int) -> None:
        if not self._loading:
            self.document.begin_edit()
            self.document.selected.grow = value
            self.document.changed()

    def _range(self, what: str) -> None:
        region, frame = self.document.selected, self._frame()
        self.document.begin_edit()
        if what == "whole":
            region.first_frame, region.last_frame = 0, None
        elif what == "first":
            region.first_frame = frame
            if region.last_frame is not None and region.last_frame < frame:
                region.last_frame = None
        else:
            region.last_frame = frame
            region.first_frame = min(region.first_frame, frame)
        self.document.changed()

    def _add_mask_key(self) -> None:
        self.document.begin_edit()
        self.document.selected.add_mask_key(self._frame())
        self.document.changed()


class CleanupPanel(Panel):
    track = Signal(int)            # +1 forward, -1 backward
    stop_tracking = Signal()
    preview_frame = Signal()
    preview_clip = Signal(float)   # seconds
    cancel_preview = Signal()
    open_models = Signal()
    seek = Signal(int)

    def __init__(self, document: Document, settings: Settings, frame_getter, model_status):
        super().__init__(document)
        self.settings, self._frame, self._model_status = settings, frame_getter, model_status
        self._loading = self._tracking = self._previewing = False

        method = self.group("Cleanup method")
        self.quick = QRadioButton("Quick Cleanup")
        self.ai = QRadioButton("Advanced AI Cleanup")
        for radio in (self.quick, self.ai):
            radio.toggled.connect(self._method_changed)
        method.addWidget(self.quick)
        method.addWidget(label("Fills each frame from its surroundings. Fast; best for small or "
                               "thin things on simple backgrounds.", "muted", wrap=True))
        method.addWidget(self.ai)
        method.addWidget(label("Finds the real background in other frames and reconstructs the "
                               "rest. Steady results, much slower. Large areas that are never "
                               "visible may look soft.", "muted", wrap=True))
        self.model_text = label("", "warning", wrap=True)
        self.model_button = button("Open AI models", self.open_models.emit)
        method.addWidget(self.model_text)
        method.addWidget(self.model_button)

        self.quick_box = QGroupBox("Quick Cleanup options")
        quick = QVBoxLayout(self.quick_box)
        self.algorithm = QComboBox()
        self.algorithm.addItem("Telea (sharper)", "telea")
        self.algorithm.addItem("Navier-Stokes (smoother)", "navier_stokes")
        self.algorithm.currentIndexChanged.connect(self._quick_changed)
        self.radius = QSpinBox()
        self.radius.setRange(1, 20)
        self.radius.setSuffix(" px")
        self.radius.setToolTip("How far around each pixel the surroundings are considered")
        self.radius.valueChanged.connect(self._quick_changed)
        quick.addLayout(row(label("Algorithm"), self.algorithm))
        quick.addLayout(row(label("Radius"), self.radius, stretch=True))
        self.column.addWidget(self.quick_box)

        tracking = self.group("Motion tracking")
        tracking.addWidget(label("Follows the selected region from the current frame. Not needed "
                                 "for captions and logos that stay in place.", "muted",
                                 wrap=True))
        self.back = button("◀ Track back", lambda: self.track.emit(-1))
        self.forward = button("Track ahead ▶", lambda: self.track.emit(1))
        self.stop = button("Stop", self.stop_tracking.emit)
        tracking.addLayout(row(self.back, self.forward, self.stop))
        self.track_text = label("", "muted", wrap=True)
        tracking.addWidget(self.track_text)
        self.previous_key = button("◀", lambda: self._jump(-1), tip="Previous keyframe")
        self.add_key = button("Set keyframe", self._add_key,
                              tip="Fix the position at this frame. Then use the Move tool.")
        self.next_key = button("▶", lambda: self._jump(1), tip="Next keyframe")
        tracking.addLayout(row(self.previous_key, self.add_key, self.next_key))
        self.delete_key = button("Delete keyframe", self._delete_key)
        self.clear = button("Clear tracking", self._clear,
                            tip="Removes tracked positions; keyframes set by hand stay")
        tracking.addLayout(row(self.delete_key, self.clear))

        preview = self.group("Preview")
        self.preview_one = button("Preview this frame", self.preview_frame.emit,
                                  tip="Quick Cleanup of the current frame only")
        self.seconds = QComboBox()
        for value in (1, 2, 5, 10):
            self.seconds.addItem(f"{value} s", float(value))
        self.seconds.setCurrentIndex(1)
        self.preview_run = button("Preview clip", lambda: self.preview_clip.emit(
            self.seconds.currentData()), primary=True,
            tip="Process a short part from the current frame with the chosen method")
        self.preview_stop = button("Cancel", self.cancel_preview.emit)
        preview.addWidget(self.preview_one)
        preview.addLayout(row(self.preview_run, self.seconds, self.preview_stop))
        self.preview_text = label("", "muted", wrap=True)
        preview.addWidget(self.preview_text)
        self.column.addStretch(1)
        document.opened.connect(self.load)
        document.regions_changed.connect(self.refresh)
        self.load()

    def load(self) -> None:
        self._loading = True
        project = self.document.project
        (self.ai if project.method == "ai" else self.quick).setChecked(True)
        self.algorithm.setCurrentIndex(self.algorithm.findData(project.quick_method))
        self.radius.setValue(project.quick_radius)
        self._loading = False
        self.track_text.setText("")
        self.preview_text.setText("")
        self.refresh()

    def refresh(self) -> None:
        region = self.document.selected
        drawn = region is not None and bool(region.masks)
        ai = self.ai.isChecked()
        ready = self._model_status() == "installed"
        self.quick_box.setVisible(not ai)
        self.model_text.setVisible(ai and not ready)
        self.model_button.setVisible(ai and not ready)
        self.model_text.setText("The AI model is not installed yet. Download it once "
                                "(191 MB); after that it works offline.")
        self.forward.setEnabled(drawn and not self._tracking)
        self.back.setEnabled(drawn and not self._tracking)
        self.stop.setEnabled(self._tracking)
        self.add_key.setEnabled(drawn)
        keys = self._keys()
        self.previous_key.setEnabled(any(k < self._frame() for k in keys))
        self.next_key.setEnabled(any(k > self._frame() for k in keys))
        self.delete_key.setEnabled(self._frame() in keys)
        self.clear.setEnabled(region is not None and any(
            not p.manual for p in region.poses.values()))
        can_process = any(r.enabled and r.masks for r in self.document.regions)
        self.preview_one.setEnabled(can_process)
        self.preview_run.setEnabled(can_process and not self._previewing and (ready or not ai))
        self.preview_stop.setEnabled(self._previewing)

    def set_tracking(self, active: bool, text: str = "", role: str = "muted") -> None:
        self._tracking = active
        self.track_text.setText(text)
        set_role(self.track_text, role)
        self.refresh()

    def set_previewing(self, active: bool, text: str = "", role: str = "muted") -> None:
        self._previewing = active
        self.preview_text.setText(text)
        set_role(self.preview_text, role)
        self.refresh()

    def _method_changed(self, checked: bool) -> None:
        if checked and not self._loading:
            self.document.project.method = "ai" if self.ai.isChecked() else "quick"
            self.document.options_edited()
        self.refresh()

    def _quick_changed(self) -> None:
        if not self._loading:
            self.document.project.quick_method = self.algorithm.currentData()
            self.document.project.quick_radius = self.radius.value()
            self.document.options_edited()

    def _keys(self) -> list[int]:
        region = self.document.selected
        if region is None:
            return []
        shapes = region.masks if len(region.masks) > 1 else ()
        return sorted({k for k, p in region.poses.items() if p.manual} | set(shapes))

    def _jump(self, direction: int) -> None:
        frame = self._frame()
        keys = [k for k in self._keys() if (k - frame) * direction > 0]
        if keys:
            self.seek.emit(min(keys, key=lambda k: abs(k - frame)))

    def _add_key(self) -> None:
        region, frame = self.document.selected, self._frame()
        self.document.begin_edit()
        p = region.pose_at(frame)
        region.set_pose(frame, Pose(p.dx, p.dy, p.scale, p.angle, True))
        self.document.changed()

    def _delete_key(self) -> None:
        region, frame = self.document.selected, self._frame()
        self.document.begin_edit()
        region.poses.pop(frame, None)
        if len(region.masks) > 1:
            region.masks.pop(frame, None)
        self.document.changed()

    def _clear(self) -> None:
        self.document.begin_edit()
        self.document.selected.clear_tracking()
        self.document.changed()


class ExportPanel(Panel):
    export = Signal()
    batch = Signal()

    def __init__(self, document: Document, settings: Settings):
        super().__init__(document)
        self.settings = settings
        output = self.group("Output")
        self.format = QComboBox()
        for text, codec, container in (("MP4, H.264 (plays everywhere)", "h264", "mp4"),
                                       ("MP4, H.265 (smaller)", "h265", "mp4"),
                                       ("MOV, H.264", "h264", "mov"),
                                       ("MOV, H.265", "h265", "mov")):
            if has_encoder(ENCODERS[codec]):
                self.format.addItem(text, (codec, container))
        output.addWidget(self.format)
        self.quality = QSlider(Qt.Orientation.Horizontal)
        self.quality.setRange(0, 100)
        self.quality_text = label("", "muted")
        output.addLayout(row(label("Quality"), self.quality, self.quality_text))
        self.preset = QComboBox()
        for text, value in (("Very fast encoding", "veryfast"), ("Fast encoding", "fast"),
                            ("Balanced encoding", "medium"), ("Best compression", "slow")):
            self.preset.addItem(text, value)
        output.addWidget(self.preset)
        self.audio = QCheckBox("Keep the original sound")
        self.audio.setChecked(True)
        output.addWidget(self.audio)
        self.summary = label("", "muted", wrap=True)
        output.addWidget(self.summary)

        target = self.group("Save to")
        self.folder = QLineEdit()
        self.folder.setReadOnly(True)
        target.addLayout(row(self.folder, button("Change…", self._choose_folder)))
        self.name = QLineEdit()
        self.name.setPlaceholderText("File name")
        target.addWidget(self.name)
        target.addWidget(label("Existing files and the original video are never replaced.",
                               "muted", wrap=True))

        rights = self.group("Permission")
        self.authorized = QCheckBox("I own this footage or have permission\nto edit it")
        self.authorized.toggled.connect(self._authorized_changed)
        rights.addWidget(self.authorized)

        self.export_button = button("Add to processing queue", self.export.emit, primary=True)
        self.batch_button = button("Apply to more videos…", self.batch.emit,
                                   tip="Queue other videos with the same regions and settings")
        self.column.addWidget(self.export_button)
        self.column.addWidget(self.batch_button)
        self.problem = label("", "warning", wrap=True)
        self.column.addWidget(self.problem)
        self.column.addStretch(1)

        self.load_settings()
        self.format.currentIndexChanged.connect(self._store)
        self.quality.valueChanged.connect(self._store)
        self.preset.currentIndexChanged.connect(self._store)
        document.opened.connect(self._opened)
        document.regions_changed.connect(self.refresh)
        document.options_changed.connect(self.refresh)
        self.refresh()

    def load_settings(self) -> None:
        s = self.settings
        for widget in (self.format, self.quality, self.preset):
            widget.blockSignals(True)
        self.format.setCurrentIndex(max(0, self.format.findData((s.codec, s.container))))
        self.quality.setValue(s.quality)
        self.preset.setCurrentIndex(self.preset.findData(s.encoder_preset))
        for widget in (self.format, self.quality, self.preset):
            widget.blockSignals(False)
        self.folder.setText(s.output_dir)
        self.refresh()

    def export_settings(self) -> ExportSettings:
        codec, container = self.format.currentData()
        return ExportSettings(codec, container, self.quality.value(), self.preset.currentData(),
                              self.audio.isChecked())

    def output_path(self) -> Path:
        name = self.name.text().strip()
        for bad in '<>:"/\\|?*':
            name = name.replace(bad, "_")
        return Path(self.folder.text()) / f"{name}.{self.format.currentData()[1]}"

    def _store(self) -> None:
        codec, container = self.format.currentData()
        s = self.settings
        s.codec, s.container, s.quality = codec, container, self.quality.value()
        s.encoder_preset = self.preset.currentData()
        s.save()
        self.refresh()

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Output folder", self.folder.text())
        if folder:
            self.settings.output_dir = os.path.normpath(folder)
            self.settings.save()
            self.folder.setText(self.settings.output_dir)

    def _opened(self) -> None:
        self.name.setText(Path(self.document.info.path).stem + "_clean")
        self.authorized.blockSignals(True)
        self.authorized.setChecked(self.document.project.authorized)
        self.authorized.blockSignals(False)
        self.refresh()

    def _authorized_changed(self, checked: bool) -> None:
        self.document.project.authorized = checked
        self.document.options_edited()

    def refresh(self) -> None:
        quality = self.quality.value()
        word = "best" if quality >= 90 else "high" if quality >= 65 else \
            "medium" if quality >= 40 else "small file"
        self.quality_text.setText(f"{quality} ({word})")
        info = self.document.info
        if info is None:
            problem = "Open a video first."
        elif not any(r.enabled and r.masks for r in self.document.regions):
            problem = "Select something to remove in the Video Workspace first."
        elif not self.authorized.isChecked():
            problem = "Confirm that you may edit this footage."
        else:
            problem = ""
        self.summary.setText("" if info is None else
                             f"{info.width} × {info.height}, {info.fps:.3f} fps, "
                             "same as the original")
        self.problem.setText(problem)
        self.export_button.setEnabled(not problem)
        self.batch_button.setEnabled(not problem)


