"""An automatic walk through the real interface, used to check packaged builds."""

from __future__ import annotations

import json
import logging
import sys
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from ..samplefootage import Scene, create_video
from ..video.probe import probe

log = logging.getLogger(__name__)
SCENE = Scene(width=640, height=360, frames=50, fps="25")


class SmokeTest:
    """Imports a sample, marks its caption with the mouse, plays, previews and exports it."""

    def __init__(self, window, folder: Path):
        self.window, self.folder = window, folder
        self.exit_code = 1
        self.report: dict = {"steps": []}
        self.uncaught: list[str] = []
        previous = sys.excepthook

        def hook(kind, value, trace):  # errors inside Qt slots would otherwise go unnoticed
            self.uncaught.append("".join(traceback.format_exception(kind, value, trace)))
            previous(kind, value, trace)

        sys.excepthook = hook

    def start(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        try:
            self._run()
            self.exit_code = 0
            self.report["result"] = "passed"
        except Exception as exc:
            log.exception("Smoke test failed")
            self.report["result"] = f"failed: {exc}"
            self.report["traceback"] = traceback.format_exc()
            self._shot("failure")
        (self.folder / "report.json").write_text(json.dumps(self.report, indent=2), "utf-8")
        self.window.close()
        QTimer.singleShot(0, QApplication.quit)

    def _wait(self, condition, what: str, seconds: float = 90) -> None:
        end = time.monotonic() + seconds
        while not condition():
            if self.uncaught:
                raise RuntimeError(self.uncaught[0])
            dialog = QApplication.activeModalWidget()
            if dialog is not None:
                raise RuntimeError(f"unexpected dialog while waiting for {what}: "
                                   f"{getattr(dialog, 'text', str)()}")
            if time.monotonic() > end:
                raise TimeoutError(what)
            QTest.qWait(20)

    def _step(self, name: str) -> None:
        self.report["steps"].append(name)
        self._shot(f"{len(self.report['steps']):02d}-{name}")

    def _shot(self, name: str) -> None:
        self.window.grab().save(str(self.folder / f"{name}.png"))

    def _run(self) -> None:
        window, workspace = self.window, self.window.workspace
        workspace.export.folder.setText(str(self.folder))
        self._wait(lambda: not window.hardware.checking, "hardware check")
        if window.hardware.info is None:
            raise RuntimeError(f"hardware check failed: {window.hardware.error}")
        self.report["hardware"] = window.hardware.info
        self._step("home")

        source = create_video(self.folder / "smoke source.mp4", SCENE)
        workspace.open_video(str(source))
        self._wait(lambda: workspace.canvas.original is not None, "first picture")
        self._step("import")

        canvas = workspace.canvas
        rect, scale = canvas.video_rect(), canvas.scale
        x0, y0, x1, y1 = SCENE.caption_box()
        a, b = (QPoint(int(rect.x() + x * scale), int(rect.y() + y * scale))
                for x, y in ((x0, y0), (x1, y1)))
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=a)
        QTest.mouseMove(canvas, b)
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=b)
        if not workspace.document.regions:
            raise RuntimeError(f"drawing made no region {QPointF(a)} {QPointF(b)}")
        self._step("region")

        workspace.toggle_play()
        self._wait(lambda: workspace.frame > 15, "playback")
        self._step("playback")
        workspace.seek(5)

        window.show_section("cleanup")
        workspace.preview_clip(1)
        self._wait(lambda: workspace.clip is not None, "preview")
        self._wait(lambda: workspace.canvas.processed is not None, "processed picture")
        self._step("preview")

        window.show_section("export")
        workspace.export.authorized.setChecked(True)
        workspace.export.export_button.click()
        jobs = list(window.queue.jobs.values())
        if not jobs:
            raise RuntimeError(f"nothing was queued: {workspace.export.problem.text()}")
        self._wait(lambda: jobs[-1].status in ("done", "failed"), "export")
        if jobs[-1].status != "done":
            raise RuntimeError(f"export failed: {jobs[-1].message} {jobs[-1].detail}")
        result = probe(jobs[-1].output)
        if result.frame_count != SCENE.frames or not result.audio:
            raise RuntimeError(f"unexpected export: {result}")
        self.report["output"] = jobs[-1].output
        self._step("export")
        window.show_section("settings")
        self._step("settings")
        QTest.qWait(200)
        if self.uncaught:
            raise RuntimeError(self.uncaught[0])
