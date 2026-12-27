"""The main window: navigation, pages and program-wide actions."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..config.paths import data_dir
from ..config.settings import Settings
from ..jobs.queue import JobQueue
from ..models.gpu_runtime import GpuRuntime
from ..models.manager import ModelManager
from ..project import EXTENSION
from ..samplefootage import Scene, create_video
from .background import run_in_background, stop_all
from .hardware import HardwareMonitor
from .home import HomePage
from .queue_page import QueuePage
from .settings_page import SettingsPage
from .widgets import ask, button, label, set_role, show_error
from .workspace import Workspace

log = logging.getLogger(__name__)
ASSETS = Path(__file__).parent / "assets"
SECTIONS = (("home", "Home"), ("workspace", "Video Workspace"), ("cleanup", "Cleanup Tools"),
            ("queue", "Processing Queue"), ("export", "Export"), ("settings", "Settings"))
SAMPLE = Scene(width=1280, height=720, frames=150, fps="25", pan=4.0)


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings | None = None, confirm_close: bool = True):
        super().__init__()
        self.settings = settings or Settings.load()
        self.confirm_close = confirm_close
        self.setWindowTitle("CleanFrame AI")
        self.setWindowIcon(QIcon(str(ASSETS / "icon.png")))
        self.resize(1360, 860)
        self.setMinimumSize(1040, 640)
        self.setAcceptDrops(True)

        self.models = ModelManager()
        self.runtime = GpuRuntime()
        self.hardware = HardwareMonitor(self)
        self.queue = JobQueue(lambda: self.settings.work_dir, self)
        self.home = HomePage(self.models, self.hardware)
        self.workspace = Workspace(self.settings, self.queue, self.models)
        self.queue_page = QueuePage(self.queue)
        self.settings_page = SettingsPage(self.settings, self.models, self.runtime,
                                          self.hardware, lambda: self.queue.current is not None)
        self.pages = QStackedWidget()
        for page in (self.home, self.workspace, self.queue_page, self.settings_page):
            self.pages.addWidget(page)

        nav = QFrame()
        nav.setObjectName("nav")
        nav.setFixedWidth(196)
        column = QVBoxLayout(nav)
        column.setContentsMargins(10, 16, 10, 12)
        column.setSpacing(3)
        brand = label("CleanFrame AI")
        brand.setObjectName("brand")
        column.addWidget(brand)
        group = QButtonGroup(self)
        self.nav = {}
        for name, text in SECTIONS:
            entry = button(text, lambda n=name: self.show_section(n), checkable=True)
            group.addButton(entry)
            column.addWidget(entry)
            self.nav[name] = entry
        column.addStretch(1)
        self.device_text = label("", "muted", wrap=True)
        column.addWidget(self.device_text)
        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(nav)
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(central)
        self.queue_text = label("", "muted")
        self.statusBar().addPermanentWidget(self.queue_text)

        self.home.import_video.connect(self.workspace.choose_video)
        self.home.open_project.connect(self.workspace.choose_project)
        self.home.sample_video.connect(self.create_sample)
        self.home.open_recent.connect(self.workspace.open_video)
        self.home.open_settings.connect(lambda: self.show_section("settings"))
        self.workspace.video_opened.connect(self._video_opened)
        self.workspace.job_added.connect(lambda: self.show_section("queue"))
        self.workspace.models_requested.connect(lambda: self.show_section("settings"))
        self.workspace.busy_changed.connect(self.statusBar().showMessage)
        self.queue_page.compare.connect(self._compare)
        self.settings_page.models_changed.connect(self._models_changed)
        self.settings_page.settings_changed.connect(self._settings_changed)
        self.hardware.changed.connect(self._hardware_changed)
        for signal in (self.queue.added, self.queue.changed, self.queue.removed):
            signal.connect(lambda _id: self._queue_changed())
        self.queue.finished.connect(self._job_finished)
        QShortcut(QKeySequence("Ctrl+O"), self, self.workspace.choose_video)
        for index, (name, _text) in enumerate(SECTIONS, 1):
            QShortcut(QKeySequence(f"Ctrl+{index}"), self, lambda n=name: self.show_section(n))
        QShortcut(QKeySequence("F1"), self, lambda: QDesktopServices.openUrl(QUrl(
            "https://github.com/mosab240365-lang/Ai-Video-Cleaner#readme")))

        self.show_section("home")
        self._queue_changed()
        self.hardware.refresh()

    def show_section(self, name: str) -> None:
        self.nav[name].setChecked(True)
        if name in ("workspace", "cleanup", "export"):
            self.workspace.show_panel({"workspace": "regions"}.get(name, name))
            self.pages.setCurrentWidget(self.workspace)
            self.workspace.canvas.setFocus()
            return
        page = {"home": self.home, "queue": self.queue_page, "settings": self.settings_page}[name]
        if self.workspace.playing:
            self.workspace.seek(self.workspace.frame)
        self.pages.setCurrentWidget(page)
        if name in ("home", "settings"):
            page.refresh()

    # -- reactions ------------------------------------------------------------

    def _video_opened(self, path: str) -> None:
        self.home.add_recent(path)
        self.setWindowTitle(f"{Path(path).name} - CleanFrame AI")
        self.show_section("workspace")

    def _compare(self, source: str, output: str) -> None:
        if not Path(source).exists() or not Path(output).exists():
            show_error(self, "The original or the finished file is no longer there.",
                       f"{source}\n{output}")
            return
        self.workspace.open_video(source, processed=output)

    def _models_changed(self) -> None:
        self.workspace.cleanup.refresh()
        self.home.refresh()

    def _settings_changed(self) -> None:
        self.workspace.document.default_method = self.settings.default_method
        self.workspace.export.load_settings()

    def _hardware_changed(self) -> None:
        text, role = self.hardware.headline()
        self.device_text.setText(text)
        set_role(self.device_text, role)

    def _queue_changed(self) -> None:
        jobs = self.queue.jobs.values()
        waiting = sum(j.status == "queued" for j in jobs)
        running = self.queue.current
        parts = []
        if running:
            parts.append(f"Processing {Path(running.source).name}: {running.progress:.0%}")
        if waiting:
            parts.append(f"{waiting} waiting" + (" (queue on hold)" if self.queue.held else ""))
        self.queue_text.setText(", ".join(parts) or "Queue idle")

    def _job_finished(self, job_id: str) -> None:
        job = self.queue.jobs[job_id]
        if job.status == "done":
            self.statusBar().showMessage(f"Finished: {job.output}", 15000)
        else:
            self.statusBar().showMessage(f"{Path(job.source).name} failed: {job.message}")

    def create_sample(self) -> None:
        path = data_dir() / "sample" / "CleanFrame sample.mp4"
        self.home.sample_button.setEnabled(False)
        self.statusBar().showMessage("Creating the sample video…")

        def finish():
            self.home.sample_button.setEnabled(True)
            self.statusBar().clearMessage()

        def done(_result):
            finish()
            self.workspace.open_video(str(path))

        def failed(message, detail):
            finish()
            show_error(self, message, detail)

        run_in_background(lambda _t: path.exists() or create_video(path, SAMPLE), done, failed)

    # -- drag and drop, closing -----------------------------------------------

    def dragEnterEvent(self, event) -> None:
        if any(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        path = next(u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile())
        event.acceptProposedAction()
        if path.lower().endswith(EXTENSION):
            self.workspace.open_project(path)
        else:
            self.workspace.open_video(path)

    def closeEvent(self, event) -> None:
        if self.confirm_close and self.queue.current is not None and not ask(
                self, "A video is still being processed. Close anyway? The job can be continued "
                      "later with Retry."):
            event.ignore()
            return
        self.shutdown()
        event.accept()

    def shutdown(self) -> None:
        self.workspace.shutdown()
        self.queue.shutdown()
        self.hardware.shutdown()
        stop_all()
        self.settings.save()
