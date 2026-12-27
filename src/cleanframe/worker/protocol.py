"""Messages between the user interface and the worker process.

The worker is started with a task file. It writes one JSON object per line to stdout
and reads single-word commands (pause, resume, cancel) from stdin. If stdin closes, the
user interface is gone and the worker cancels itself.

Every run ends with exactly one of: {"type": "done"}, {"type": "error"}, {"type": "cancelled"}.
"""

from __future__ import annotations

import json
import os
import sys
import threading

from ..errors import JobCancelled


class Channel:
    """Worker side of the connection; implements the pipeline's Events interface."""

    def __init__(self, listen: bool = True):
        # Claim the real stdout for messages; stray prints from libraries go to stderr.
        self._out = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", newline="\n")
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        self._lock = threading.Lock()
        self._running = threading.Event()
        self._running.set()
        self._cancelled = False
        if listen:
            threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        for line in sys.stdin:
            command = line.strip()
            if command == "pause":
                self._running.clear()
                self.send("paused")
            elif command == "resume":
                self._running.set()
                self.send("resumed")
            elif command == "cancel":
                break
        self._cancelled = True
        self._running.set()

    def send(self, kind: str, **data) -> None:
        with self._lock:
            try:
                self._out.write(json.dumps({"type": kind, **data}, ensure_ascii=True) + "\n")
                self._out.flush()
            except OSError:  # nobody is listening any more
                self._cancelled = True

    # Events interface ------------------------------------------------------------

    def progress(self, progress) -> None:
        self.send("progress", **progress.__dict__)

    def notice(self, message: str) -> None:
        self.send("notice", message=message)

    def checkpoint(self) -> None:
        self._running.wait()
        if self._cancelled:
            raise JobCancelled
