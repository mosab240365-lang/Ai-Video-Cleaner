"""User-interface side of the worker process."""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

from ..config.paths import is_frozen

log = logging.getLogger(__name__)
KILL_AFTER_MS = 15_000
EXIT_AFTER_MS = 10_000  # time to leave after the final message


def worker_command() -> list[str]:
    if is_frozen():
        exe = "cleanframe-worker" + (".exe" if sys.platform == "win32" else "")
        return [str(Path(sys.executable).parent / exe)]
    return [sys.executable, "-m", "cleanframe.worker"]


class WorkerProcess(QObject):
    """Runs one task. Exactly one of done, failed or cancelled is emitted at the end."""

    message = Signal(dict)   # every message, e.g. progress, notice, step, paused, resumed
    done = Signal(dict)
    failed = Signal(dict)    # {"code", "message", "detail"}
    cancelled = Signal()

    def __init__(self, task: dict, parent: QObject | None = None):
        super().__init__(parent)
        self._task = task
        self._ended = False
        self._cancelling = False
        self._outcome: tuple | None = None  # (signal, *arguments), sent when the process ends
        self._buffer = b""
        self._stderr = b""
        self._file: Path | None = None
        self._process = QProcess(self)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONIOENCODING", "utf-8")
        if not is_frozen():
            source = str(Path(__file__).resolve().parents[2])
            environment.insert("PYTHONPATH", os.pathsep.join(
                p for p in (source, os.environ.get("PYTHONPATH", "")) if p))
        self._process.setProcessEnvironment(environment)
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.readyReadStandardError.connect(self._read_errors)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._error)

    @property
    def running(self) -> bool:
        return self._process.state() != QProcess.ProcessState.NotRunning

    def start(self) -> None:
        handle, name = tempfile.mkstemp(prefix="cleanframe-task-", suffix=".json")
        with os.fdopen(handle, "w", encoding="utf-8") as f:
            json.dump(self._task, f)
        self._file = Path(name)
        command = worker_command()
        self._process.start(command[0], [*command[1:], name])

    def _command(self, word: str) -> None:
        if self.running:
            self._process.write(f"{word}\n".encode())

    def pause(self) -> None:
        self._command("pause")

    def resume(self) -> None:
        self._command("resume")

    def cancel(self) -> None:
        """Ask the worker to stop; end it by force if it does not react."""
        if self._ended or self._cancelling:
            return
        self._cancelling = True
        self._command("cancel")
        QTimer.singleShot(KILL_AFTER_MS, self, self._kill)

    def _kill(self) -> None:
        if self.running:
            log.warning("Worker did not stop in time; ending it")
            self._process.kill()

    def shutdown(self, wait_ms: int = 5000) -> None:
        """End the worker when the program closes. The job can be resumed later."""
        self._ended = True
        if self.running:
            self._process.closeWriteChannel()
            if not self._process.waitForFinished(wait_ms):
                self._process.kill()
                self._process.waitForFinished(2000)
        self._cleanup()

    def _read(self) -> None:
        self._buffer += bytes(self._process.readAllStandardOutput())
        *lines, self._buffer = self._buffer.split(b"\n")
        for line in lines:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                kind = data["type"]
            except (ValueError, KeyError, TypeError):
                log.warning("Unexpected worker output: %r", line[:200])
                continue
            if kind == "done":
                self._settle(self.done, data["result"])
            elif kind == "error":
                self._settle(self.failed,
                             {k: data.get(k, "") for k in ("code", "message", "detail")})
            elif kind == "cancelled":
                self._settle(self.cancelled)
            elif not self._ended:
                self.message.emit(data)

    def _read_errors(self) -> None:
        self._stderr = (self._stderr + bytes(self._process.readAllStandardError()))[-4000:]

    def _settle(self, *outcome) -> None:
        """Announce the outcome only once the process is gone and its memory is free."""
        if self._outcome is None:
            self._outcome = outcome
            QTimer.singleShot(EXIT_AFTER_MS, self, self._kill)

    def _end(self, signal, *args) -> None:
        if not self._ended:
            self._ended = True
            signal.emit(*args)

    def _error(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._cleanup()
            self._end(self.failed, {
                "code": "worker", "detail": self._process.errorString(),
                "message": "The processing component could not be started. Reinstall "
                           "CleanFrame AI, and check whether security software blocked it."})

    def _finished(self, code: int, _status) -> None:
        self._read()
        self._read_errors()
        self._cleanup()
        if self._outcome is not None:
            self._end(*self._outcome)
        elif self._cancelling:
            self._end(self.cancelled)
        # A process that dies without a final message must never look like success.
        self._end(self.failed, {
            "code": "worker_crashed",
            "detail": f"exit code {code}\n{self._stderr.decode('utf-8', 'replace')}",
            "message": "Processing stopped unexpectedly, possibly because of a graphics driver "
                       "problem or too little memory. Retry continues where it stopped; if it "
                       "happens again, choose CPU in Settings."})

    def _cleanup(self) -> None:
        if self._file is not None:
            self._file.unlink(missing_ok=True)
            self._file = None
