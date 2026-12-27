"""Hardware detection for the interface. Runs in a worker because it needs PyTorch."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from ..worker.client import WorkerProcess


class HardwareMonitor(QObject):
    changed = Signal()

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.info: dict | None = None
        self.error = ""
        self._worker: WorkerProcess | None = None

    @property
    def checking(self) -> bool:
        return self._worker is not None

    def refresh(self) -> None:
        if self._worker is not None:
            return
        worker = self._worker = WorkerProcess({"task": "hardware"}, self)
        worker.done.connect(lambda info: self._finish(info, ""))
        worker.failed.connect(lambda e: self._finish(None, e["message"]))
        worker.start()
        self.changed.emit()

    def _finish(self, info: dict | None, error: str) -> None:
        self.info, self.error = info, error
        self._worker.deleteLater()
        self._worker = None
        self.changed.emit()

    def shutdown(self) -> None:
        if self._worker is not None:
            self._worker.shutdown()

    def headline(self) -> tuple[str, str]:
        """(text, role) for status displays."""
        if self.checking:
            return "Checking the hardware…", "muted"
        if self.info is None:
            return self.error or "Not checked yet", "error" if self.error else "muted"
        if self.info["cuda_available"]:
            return f"GPU ready: {self.info['gpu_name']}", "ok"
        if self.info["gpu_name"]:
            return f"{self.info['gpu_name']} found, but not in use (CPU is used)", "warning"
        return "Processing on the CPU", "muted"
