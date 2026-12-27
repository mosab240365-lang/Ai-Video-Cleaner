"""Running short blocking work (probing, downloads) without freezing the interface."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from PySide6.QtCore import QObject, QThread, Signal

from ..errors import CleanFrameError, JobCancelled

log = logging.getLogger(__name__)
_running: set[BackgroundTask] = set()


class BackgroundTask(QThread):
    """Runs ``function(task)`` in a thread. Signals arrive in the interface thread."""

    succeeded = Signal(object)
    failed = Signal(str, str)
    cancelled = Signal()
    progress = Signal(object)

    def __init__(self, function: Callable[[BackgroundTask], object],
                 parent: QObject | None = None):
        super().__init__(parent)
        self._function = function
        self._stop = threading.Event()
        _running.add(self)  # keep alive until finished, whatever the caller does
        self.finished.connect(lambda: _running.discard(self))

    def cancel(self) -> None:
        self._stop.set()

    def checkpoint(self) -> None:
        if self._stop.is_set():
            raise JobCancelled

    def run(self) -> None:
        try:
            result = self._function(self)
        except JobCancelled:
            self.cancelled.emit()
        except CleanFrameError as exc:
            log.error("%s | %s", exc.message, exc.detail)
            self.failed.emit(exc.message, exc.detail)
        except Exception as exc:
            log.exception("Background task failed")
            self.failed.emit("An unexpected problem occurred. The log file has the details.",
                             repr(exc))
        else:
            self.succeeded.emit(result)


def run_in_background(function, done=None, failed=None, progress=None, cancelled=None
                      ) -> BackgroundTask:
    task = BackgroundTask(function)
    for signal, slot in ((task.succeeded, done), (task.failed, failed),
                         (task.progress, progress), (task.cancelled, cancelled)):
        if slot is not None:
            signal.connect(slot)
    task.start()
    return task


def stop_all(wait_ms: int = 5000) -> None:
    for task in list(_running):
        task.cancel()
    for task in list(_running):
        task.wait(wait_ms)
