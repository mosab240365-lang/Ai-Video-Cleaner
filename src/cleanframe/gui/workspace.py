"""The video workspace: player, timeline, drawing, tracking and previews."""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path

import numpy as np
from PySide6.QtCore import QElapsedTimer, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QProgressBar,
    QSlider,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..cleanup.pipeline import JobSpec
from ..cleanup.quick import quick_inpaint
from ..config.settings import Settings
from ..export.encoder import ExportSettings
from ..jobs.queue import JobQueue
from ..masks.combine import combined_mask
from ..masks.region import MaskBitmap, scale_regions
from ..models.manager import ModelManager
from ..project import Project
from ..tracking.apply import store_step
from ..tracking.tracker import TrackStep
from ..video.probe import VIDEO_EXTENSIONS, VideoInfo, probe
from ..video.reader import FrameReader
from ..worker.client import WorkerProcess
from .background import run_in_background
from .canvas import VideoCanvas
from .document import Document
from .panels import CleanupPanel, ExportPanel, RegionPanel
from .player import AudioTrack, FrameEngine, ProcessedClip, to_qimage
from .timeline import Timeline
from .widgets import button, format_time, label, row, scrolling, show_error

log = logging.getLogger(__name__)

VIDEO_FILTER = "Videos (" + " ".join(f"*{e}" for e in VIDEO_EXTENSIONS) + ");;All files (*)"
PANELS = {"regions": 0, "cleanup": 1, "export": 2}


class Workspace(QWidget):
    video_opened = Signal(str)
    job_added = Signal()
    models_requested = Signal()
    busy_changed = Signal(str)

    def __init__(self, settings: Settings, queue: JobQueue, models: ModelManager):
        super().__init__()
        self.settings, self.queue, self.models = settings, queue, models
        self.document = Document(self)
        self.document.default_method = settings.default_method
        self.frame = 0
        self.playing = False
        self.clip: ProcessedClip | None = None
        self._still: tuple[int, object] | None = None  # processed preview of one frame
        self._preview_files: list[Path] = []
        self._tracker: WorkerProcess | None = None
        self._previewer: WorkerProcess | None = None
        self._load_task = None
        self._move_origin = None
        self._clock = QElapsedTimer()

        self.engine = FrameEngine(self)
        self.engine.frame_ready.connect(self._show)
        self.engine.playback_started.connect(self._playback_started)
        self.engine.playback_ended.connect(self._playback_ended)
        self.engine.failed.connect(self._player_failed)
        self.engine.start()
        self.audio = AudioTrack(self)
        self.audio.set_volume(settings.volume)
        self._sync = QTimer(self, interval=400)
        self._sync.timeout.connect(self._sync_clock)
        self._sync_base = 0.0

        self.canvas = VideoCanvas()
        self.canvas.stamp_drawn.connect(self._stamp)
        self.canvas.move_started.connect(self._move_started)
        self.canvas.moved.connect(self._moved)
        self.canvas.move_finished.connect(self._move_finished)
        self.canvas.zoom_changed.connect(lambda s: self.zoom_text.setText(f"{s * 100:.0f}%"))
        self.canvas.painted.connect(self.engine.consumed)
        self.timeline = Timeline()
        self.timeline.seek.connect(self.seek)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 6, 6)
        layout.addLayout(self._build_top_bar())
        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.canvas, 1)
        column.addWidget(self.timeline)
        column.addLayout(self._build_transport())
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress_text = label("", "muted")
        self.progress_cancel = button("Cancel", self._cancel_current)
        self.progress_bar_row = QWidget()
        progress = QHBoxLayout(self.progress_bar_row)
        progress.setContentsMargins(0, 0, 0, 0)
        progress.addWidget(self.progress_text)
        progress.addWidget(self.progress, 1)
        progress.addWidget(self.progress_cancel)
        column.addWidget(self.progress_bar_row)

        self.regions = RegionPanel(self.document, lambda: self.frame)
        self.regions.tool_changed.connect(self._set_tool)
        self.regions.brush_changed.connect(self._set_brush)
        self.cleanup = CleanupPanel(self.document, settings, lambda: self.frame,
                                    lambda: models.status("fgt"))
        self.cleanup.track.connect(self.track)
        self.cleanup.stop_tracking.connect(self.stop_tracking)
        self.cleanup.preview_frame.connect(self.preview_frame)
        self.cleanup.preview_clip.connect(self.preview_clip)
        self.cleanup.cancel_preview.connect(self.cancel_preview)
        self.cleanup.open_models.connect(self.models_requested)
        self.cleanup.seek.connect(self.seek)
        self.export = ExportPanel(self.document, settings)
        self.export.export.connect(self.export_video)
        self.export.batch.connect(self.choose_batch)
        self.panels = QStackedWidget()
        for panel in (self.regions, self.cleanup, self.export):
            self.panels.addWidget(scrolling(panel))
        self.panels.setMinimumWidth(330)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(self.panels)
        splitter.setStretchFactor(0, 1)
        splitter.setSizes([900, 350])
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)

        self.document.opened.connect(self._document_opened)
        self.document.regions_changed.connect(self._regions_changed)
        queue.changed.connect(lambda _id: self._update_progress())
        queue.removed.connect(lambda _id: self._update_progress())
        self._shortcuts()
        self._set_enabled(False)
        self._update_progress()

    # -- construction ---------------------------------------------------------

    def _build_top_bar(self) -> QHBoxLayout:
        self.import_button = button("Import video", self.choose_video, primary=True, tip="Ctrl+O")
        self.open_project_button = button("Open project", self.choose_project)
        self.save_project_button = button("Save project", self.save_project, tip="Ctrl+S")
        self.compare = QComboBox()
        for text, mode in (("Original", "original"), ("Processed", "processed"),
                           ("Split view", "split"), ("Side by side", "side")):
            self.compare.addItem(text, mode)
        self.compare.currentIndexChanged.connect(self._compare_changed)
        self.masks_button = button("Show selection", tip="Show or hide the marked regions",
                                   checkable=True)
        self.masks_button.setChecked(True)
        self.masks_button.toggled.connect(self._toggle_masks)
        self.zoom_text = label("100%", "muted")
        self.zoom_text.setMinimumWidth(44)
        self.zoom_out = button("−", lambda: self.canvas.zoom_by(1 / 1.25), tip="Zoom out")
        self.zoom_in = button("+", lambda: self.canvas.zoom_by(1.25), tip="Zoom in")
        self.zoom_fit = button("Fit", lambda: self.canvas.set_zoom(0))
        self.zoom_full = button("100%", lambda: self.canvas.set_zoom(1.0))
        bar = row(self.import_button, self.open_project_button, self.save_project_button)
        bar.addStretch(1)
        for widget in (self.masks_button, label("View"), self.compare, self.zoom_out,
                       self.zoom_text, self.zoom_in, self.zoom_fit, self.zoom_full):
            bar.addWidget(widget)
        return bar

    def _build_transport(self) -> QHBoxLayout:
        self.to_start = button("⏮", lambda: self.seek(0), tip="First frame (Home)")
        self.step_back = button("◀", lambda: self.step(-1), tip="Previous frame (Left)")
        self.play_button = button("Play", self.toggle_play, tip="Space")
        self.play_button.setMinimumWidth(76)
        self.step_ahead = button("▶", lambda: self.step(1), tip="Next frame (Right)")
        self.to_end = button("⏭", lambda: self.seek(10 ** 9), tip="Last frame (End)")
        self.time_text = label("")
        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setFixedWidth(110)
        self.volume.setValue(self.settings.volume)
        self.volume.valueChanged.connect(self._volume_changed)
        self.volume.sliderReleased.connect(lambda: self.settings.save())
        self.volume_text = label("Volume" if self.audio.available else "No sound device", "muted")
        self.volume.setEnabled(self.audio.available)
        bar = row(self.to_start, self.step_back, self.play_button, self.step_ahead, self.to_end,
                  self.time_text)
        bar.addStretch(1)
        bar.addWidget(self.volume_text)
        bar.addWidget(self.volume)
        return bar

    def _shortcuts(self) -> None:
        actions = {
            "Space": self.toggle_play, "Left": lambda: self.step(-1), "Right": lambda: self.step(1),
            "Shift+Left": lambda: self.step(-10), "Shift+Right": lambda: self.step(10),
            "Home": lambda: self.seek(0), "End": lambda: self.seek(10 ** 9),
            "Ctrl+Z": self.document.undo, "Ctrl+Y": self.document.redo,
            "Ctrl+Shift+Z": self.document.redo, "Ctrl+S": self.save_project,
            "Delete": self.document.remove_selected,
            "R": lambda: self.regions.select_tool("rectangle"),
            "B": lambda: self.regions.select_tool("brush"),
            "E": lambda: self.regions.select_tool("eraser"),
            "M": lambda: self.regions.select_tool("move"),
            "[": lambda: self.regions.brush.setValue(int(self.regions.brush.value() / 1.2)),
            "]": lambda: self.regions.brush.setValue(int(self.regions.brush.value() * 1.2) + 1),
        }
        for key, action in actions.items():
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)

    def _set_enabled(self, enabled: bool) -> None:
        for widget in (self.save_project_button, self.compare, self.masks_button, self.zoom_out,
                       self.zoom_in, self.zoom_fit, self.zoom_full, self.to_start,
                       self.step_back, self.play_button, self.step_ahead, self.to_end):
            widget.setEnabled(enabled)

    def show_panel(self, name: str) -> None:
        self.panels.setCurrentIndex(PANELS[name])
        self.cleanup.refresh()
        self.export.refresh()

    # -- opening --------------------------------------------------------------

    def choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import video", "", VIDEO_FILTER)
        if path:
            self.open_video(path)

    def open_video(self, path: str, project: Project | None = None,
                   processed: str | None = None) -> None:
        """Load a video in the background, optionally with a finished result to compare."""
        self.busy_changed.emit(f"Opening {Path(path).name}…")

        def load(_task):
            return probe(path), probe(processed) if processed else None

        def loaded(result):
            info, other = result
            self.busy_changed.emit("")
            self.document.open(info, project)
            if other is not None:
                self._set_clip(ProcessedClip(other, 0))
                self.set_view("split")
            self.video_opened.emit(info.path)

        def failed(message, detail):
            self.busy_changed.emit("")
            show_error(self, message, detail)

        self._load_task = run_in_background(load, loaded, failed)

    def choose_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open project", "",
                                              "CleanFrame AI projects (*.cfproj)")
        if path:
            self.open_project(path)

    def open_project(self, path: str) -> None:
        def loaded(project):
            source = Path(project.source)
            if not source.exists() and (Path(path).parent / source.name).exists():
                source = Path(path).parent / source.name  # moved together with its project
            self.open_video(str(source), project)

        self._load_task = run_in_background(lambda _t: Project.load(Path(path)), loaded,
                                            lambda m, d: show_error(self, m, d))

    def save_project(self) -> None:
        info = self.document.info
        if info is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save project", str(Path(info.path).with_suffix(".cfproj")),
            "CleanFrame AI projects (*.cfproj)")
        if path:
            try:
                self.document.project.save(Path(path))
                self.busy_changed.emit(f"Project saved to {path}")
            except Exception as exc:
                show_error(self, getattr(exc, "message", "The project could not be saved."),
                           getattr(exc, "detail", str(exc)))

    def _document_opened(self) -> None:
        self.stop()
        self.stop_tracking()
        self.cancel_preview()
        info: VideoInfo = self.document.info
        self.clip = self._still = None
        self.canvas.set_video((info.width, info.height))
        self.timeline.set_video(info.frame_count, info.fps)
        self.timeline.set_region(self.document.selected)
        self.engine.set_source(info)
        self.audio.load(info)
        self._set_enabled(True)
        self.set_view("original")
        self.seek(0)

    # -- playback -------------------------------------------------------------

    @property
    def frame_count(self) -> int:
        return self.document.info.frame_count if self.document.info else 0

    def seek(self, frame: int) -> None:
        if not self.frame_count:
            return
        self.stop()
        self._set_frame(min(max(frame, 0), self.frame_count - 1))
        self.engine.show_frame(self.frame)

    def step(self, amount: int) -> None:
        self.seek(self.frame + amount)

    def toggle_play(self) -> None:
        if self.playing:
            self.seek(self.frame)
        elif self.frame_count:
            start = 0 if self.frame >= self.frame_count - 1 else self.frame
            self.playing = True
            self.play_button.setText("Pause")
            self.engine.play(start)

    def stop(self) -> None:
        if self.playing:
            self.playing = False
            self.play_button.setText("Play")
            self._sync.stop()
            self.audio.pause()

    def _playback_started(self, frame: int) -> None:
        if self.playing:
            self._sync_base = frame / self.document.info.fps
            self._clock.start()
            self.audio.play(self._sync_base)
            self._sync.start()

    def _sync_clock(self) -> None:
        """Sound devices start late and run at their own pace, so pictures follow the sound."""
        heard = self.audio.position()
        if heard is None:
            return
        shown = self._sync_base + self._clock.elapsed() / 1000
        difference = heard - shown
        if 0.04 < abs(difference) < 2:
            self._sync_base += difference
            self.engine.adjust_clock(difference)

    def _playback_ended(self) -> None:
        if self.playing:
            self.seek(self.frame_count - 1)

    def _player_failed(self, message: str, detail: str) -> None:
        self.stop()
        show_error(self, message, detail)

    def _show(self, frame: int, original, processed) -> None:
        if self.document.info is None or (not self.playing and frame != self.frame):
            return
        if self._still and self._still[0] == frame and not self.playing:
            processed = self._still[1]
        if self.playing:
            self._set_frame(frame)
        self.canvas.set_images(original, processed)

    def _set_frame(self, frame: int) -> None:
        self.frame = frame
        info = self.document.info
        self.time_text.setText(f"{format_time(frame / info.fps)} / {format_time(info.duration)}"
                               f"   Frame {frame} of {info.frame_count - 1}")
        self.timeline.set_position(frame)
        self._refresh_masks()
        if not self.playing:
            self.cleanup.refresh()

    def _volume_changed(self, value: int) -> None:
        self.settings.volume = value
        self.audio.set_volume(value)

    # -- view -----------------------------------------------------------------

    def set_view(self, mode: str) -> None:
        self.compare.setCurrentIndex(self.compare.findData(mode))

    def _compare_changed(self) -> None:
        self.canvas.mode = self.compare.currentData()
        self.canvas.set_zoom(0)

    def _toggle_masks(self, shown: bool) -> None:
        self.canvas.show_masks = shown
        self.canvas.update()

    def _set_tool(self, tool: str) -> None:
        self.canvas.tool = tool
        self.canvas.update()

    def _set_brush(self, size: int) -> None:
        self.canvas.brush = size
        self.canvas.update()

    def _refresh_masks(self) -> None:
        selected = self.document.selected
        self.canvas.set_masks([(r.mask_at(self.frame), r is selected)
                               for r in self.document.regions if r.active(self.frame)])

    def _regions_changed(self) -> None:
        self._refresh_masks()
        self.timeline.set_region(self.document.selected)
        if self._still:  # the preview no longer matches the selection
            self._still = None
            self.engine.show_frame(self.frame) if not self.playing else None

    # -- drawing --------------------------------------------------------------

    def _stamp(self, stamp: np.ndarray, erase: bool) -> None:
        document = self.document
        if erase and document.selected is None:
            return
        document.begin_edit()
        region = document.selected or document.add_region()
        region.edit_mask(self.frame, stamp, erase)
        document.changed()

    def _move_started(self, x: float, y: float) -> None:
        """Pick the region under the pointer, else move the selected one."""
        hit = [r for r in self.document.regions if r.active(self.frame)
               and 0 <= int(y) < r.height and 0 <= int(x) < r.width
               and r.mask_at(self.frame)[int(y), int(x)]]
        if hit and self.document.selected not in hit:
            self.document.select(hit[0].id)
        region = self.document.selected
        self._move_origin = None
        if region is not None and region.masks:
            self.document.begin_edit()
            self._move_origin = region.to_dict()

    def _moved(self, dx: float, dy: float) -> None:
        if self._move_origin is None:
            return
        region = self.document.selected
        fresh = type(region).from_dict(self._move_origin)
        fresh.move(self.frame, dx, dy)
        region.masks, region.poses, region.anchor = fresh.masks, fresh.poses, fresh.anchor
        self._refresh_masks()

    def _move_finished(self) -> None:
        if self._move_origin is not None:
            self._move_origin = None
            self.document.changed()

    # -- tracking -------------------------------------------------------------

    def track(self, direction: int) -> None:
        region, info = self.document.selected, self.document.info
        if region is None or self._tracker is not None:
            return
        last = info.frame_count - 1 if region.last_frame is None else region.last_frame
        stop = last if direction > 0 else region.first_frame
        start = self.frame
        if (stop - start) * direction <= 0:
            self.cleanup.set_tracking(False, "There are no frames to track in this direction.",
                                      "warning")
            return
        self.stop()
        mask = region.mask_at(start, ignore_range=True)
        if not mask.any():
            self.cleanup.set_tracking(False, "The region is empty at this frame.", "warning")
            return
        self.document.begin_edit()
        origin = region.pose_at(start)
        # Corrections made by hand beyond this frame stay; old tracking is replaced.
        region.clear_tracking(*((start + 1, stop) if direction > 0 else (stop, start - 1)))
        worker = self._tracker = WorkerProcess({
            "task": "track", "info": info.to_dict(),
            "mask": MaskBitmap.from_full(mask).to_dict(), "start": start, "stop": stop}, self)

        def step(data):
            if data["type"] != "step" or region not in self.document.regions:
                return
            existing = region.poses.get(data["frame"])
            if existing is None or not existing.manual:
                store_step(region, origin, start, TrackStep(
                    data["frame"], np.array(data["matrix"]), data["confidence"]))
            if data["frame"] % 3 == 0:
                self._set_frame(data["frame"])
                self.engine.show_frame(data["frame"])
                self.timeline.update()
                self.cleanup.track_text.setText(
                    f"Tracking… frame {data['frame']}, confidence {data['confidence']:.0%}")

        def done(result):
            release()
            self.seek(result["last_frame"])
            if result["completed"]:
                self.cleanup.set_tracking(False, "Tracking finished. Check the result and correct "
                                          "it with keyframes where needed.", "ok")
            else:
                self.cleanup.set_tracking(
                    False, f"Tracking stopped at frame {result['last_frame']}: "
                    f"{result['reason']} Move the region into place on the next frame, then "
                    "track again from there.", "warning")

        def failed(error):
            release()
            self.cleanup.set_tracking(False, "Tracking failed: " + error["message"], "error")

        def cancelled():
            release()
            self.cleanup.set_tracking(False, "Tracking was stopped.")

        def release():
            worker.deleteLater()
            self._tracker = None
            self.document.changed()

        worker.message.connect(step)
        worker.done.connect(done)
        worker.failed.connect(failed)
        worker.cancelled.connect(cancelled)
        self.cleanup.set_tracking(True, "Starting…")
        worker.start()

    def stop_tracking(self) -> None:
        if self._tracker is not None:
            self._tracker.cancel()

    # -- previews -------------------------------------------------------------

    def _spec(self, output: str, export: ExportSettings) -> JobSpec:
        project, s = self.document.project, self.settings
        return JobSpec(
            source=self.document.info.path, output=output, work_dir="",
            regions=[r for r in project.regions if r.enabled], method=project.method,
            quick_method=project.quick_method, quick_radius=project.quick_radius,
            device=s.device, ai_quality=s.ai_quality, chunk_frames=s.chunk_frames, export=export)

    def preview_frame(self) -> None:
        """Quick Cleanup of the current frame, at full resolution."""
        self.stop()
        info, frame = self.document.info, self.frame
        project = Project.from_dict(self.document.project.to_dict())  # a stable copy

        def work(_task):
            with FrameReader(info, frame, frame + 1) as reader:
                image = reader.read()
            mask = combined_mask(project.regions, frame, image)
            return to_qimage(quick_inpaint(image, mask, project.quick_method,
                                           project.quick_radius)), bool(mask.any())

        def done(result):
            image, changed = result
            if frame != self.frame or self.document.info is not info:
                return
            self._still = (frame, image)
            if self.canvas.mode == "original":
                self.set_view("split")
            self.engine.show_frame(frame)
            text = "Quick Cleanup preview of this frame."
            if not changed:
                text = "Nothing is selected at this frame, so it stays as it is."
            elif project.method == "ai":
                text += " AI Cleanup needs several frames; use Preview clip."
            self.cleanup.set_previewing(self._previewer is not None, text)

        run_in_background(work, done, lambda m, d: show_error(self, m, d))

    def preview_clip(self, seconds: float) -> None:
        if self._previewer is not None:
            return
        if self.document.project.method == "ai" and self.queue.current is not None:
            self.cleanup.set_previewing(False, "A job is running in the queue. Pause is not "
                                        "enough: wait for it or cancel it, because two AI jobs "
                                        "do not fit into memory together.", "warning")
            return
        self.stop()
        info = self.document.info
        length = max(8, round(seconds * info.fps))
        start = min(self.frame, max(0, info.frame_count - length))
        folder = Path(self.settings.work_dir) / f"preview_{uuid.uuid4().hex[:8]}"
        spec = self._spec(str(folder / "preview.mp4"),
                          ExportSettings(quality=90, preset="veryfast", keep_audio=False))
        spec.start, spec.stop, spec.work_dir = start, start + length, str(folder / "work")
        self._preview_files.append(folder)
        worker = self._previewer = WorkerProcess({"task": "process", "spec": spec.to_dict()}, self)
        notices = []

        def message(data):
            if data["type"] == "progress":
                self._show_progress("Preview: " + data["stage"], data["done"] / data["total"])
            elif data["type"] == "notice":
                notices.append(data["message"])

        def release():
            worker.deleteLater()
            self._previewer = None
            self._update_progress()

        def done(result):
            def ready(other):
                release()
                if self.document.info is not info:
                    return
                self._set_clip(ProcessedClip(other, start))
                if self.canvas.mode == "original":
                    self.set_view("split")
                text = f"Preview ready for frames {start} to {start + result['frames'] - 1}."
                if spec.method == "ai":
                    text += (f" {result['propagated']:.0%} of the removed area was found in other "
                             f"frames, {result['generated']:.0%} was generated.")
                self.cleanup.set_previewing(False, " ".join([text, *notices]), "ok")
                self.seek(start)

            run_in_background(lambda _t: probe(result["output"]), ready,
                              lambda m, d: failed({"message": m, "detail": d}))

        def failed(error):
            release()
            self.cleanup.set_previewing(False, error["message"], "error")
            show_error(self, error["message"], error["detail"])

        def cancelled():
            release()
            self.cleanup.set_previewing(False, "Preview cancelled.")

        worker.message.connect(message)
        worker.done.connect(done)
        worker.failed.connect(failed)
        worker.cancelled.connect(cancelled)
        self.cleanup.set_previewing(True, "Processing the preview…")
        self._show_progress("Preview: Starting", 0)
        worker.start()

    def cancel_preview(self) -> None:
        if self._previewer is not None:
            self._previewer.cancel()

    def _set_clip(self, clip: ProcessedClip | None) -> None:
        self.clip, self._still = clip, None
        self.engine.set_processed(clip)
        self.timeline.set_processed(
            (clip.start, clip.start + clip.info.frame_count - 1) if clip else None)
        self.engine.show_frame(self.frame)

    # -- progress -------------------------------------------------------------

    def _show_progress(self, text: str, share: float) -> None:
        self.progress_bar_row.setVisible(True)
        self.progress_text.setText(text)
        self.progress.setValue(int(share * 1000))

    def _update_progress(self) -> None:
        """Previews take precedence, otherwise the running queue job is shown."""
        if self._previewer is not None:
            return
        job = self.queue.current
        if job is None:
            self.progress_bar_row.setVisible(False)
        else:
            state = "Paused" if job.status == "paused" else job.stage
            self._show_progress(f"{Path(job.source).name}: {state}", job.progress)

    def _cancel_current(self) -> None:
        if self._previewer is not None:
            self.cancel_preview()
        elif self.queue.current is not None:
            self.queue.cancel(self.queue.current.id)

    # -- export ---------------------------------------------------------------

    def _ready_to_process(self) -> bool:
        if self.document.project.method == "ai" and self.models.status("fgt") != "installed":
            show_error(self, "Advanced AI Cleanup needs its model, which is not installed. "
                             "Download it in Settings > AI models, or choose Quick Cleanup.")
            self.models_requested.emit()
            return False
        return True

    def export_video(self) -> None:
        if not self.export.name.text().strip():
            show_error(self, "Enter a name for the finished file.")
            return
        if not self._ready_to_process():
            return
        info = self.document.info
        spec = self._spec(str(self.export.output_path()), self.export.export_settings())
        self.queue.add(info.path, info.duration, spec.method, spec.to_dict())
        self.job_added.emit()

    def choose_batch(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Apply to more videos (only footage you own or may edit)", "", VIDEO_FILTER)
        if paths:
            self.add_batch(paths)

    def add_batch(self, paths: list[str]) -> None:
        """Queue other videos with the current regions, scaled to their picture size."""
        if not self._ready_to_process():
            return
        regions = [r for r in self.document.regions if r.enabled]
        folder, export = Path(self.export.folder.text()), self.export.export_settings()

        def work(task):
            good, bad = [], []
            for path in paths:
                task.checkpoint()
                try:
                    good.append(probe(path))
                except Exception as exc:
                    bad.append((Path(path).name, getattr(exc, "message", str(exc))))
            return good, bad

        def done(result):
            good, bad = result
            for info in good:
                name = f"{Path(info.path).stem}_clean.{export.container}"
                spec = self._spec(str(folder / name), export)
                spec.source = info.path
                spec.regions = scale_regions(regions, info.width, info.height)
                self.queue.add(info.path, info.duration, spec.method, spec.to_dict())
            self.busy_changed.emit("")
            if good:
                self.job_added.emit()
            if bad:
                show_error(self, f"{len(bad)} of {len(paths)} files could not be added.",
                           "\n".join(f"{n}: {m}" for n, m in bad))

        self.busy_changed.emit("Checking the videos…")
        run_in_background(work, done, lambda m, d: show_error(self, m, d))

    def shutdown(self) -> None:
        self.stop()
        self.document.save_now()
        for worker in (self._tracker, self._previewer):
            if worker is not None:
                worker.shutdown()
        self.engine.close()
        self.audio.close()
        for folder in self._preview_files:
            shutil.rmtree(folder, ignore_errors=True)
