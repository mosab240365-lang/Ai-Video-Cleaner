"""Central logging: one rotating file per process kind, plus uncaught exceptions."""

from __future__ import annotations

import logging
import logging.handlers
import sys
import threading

from .config.paths import logs_dir

FORMAT = "%(asctime)s %(levelname)-7s [%(process)d] %(name)s: %(message)s"


def setup_logging(name: str = "cleanframe", stderr: bool = False) -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    # delay=True plus one file per process kind avoids rename conflicts on Windows
    handler = logging.handlers.RotatingFileHandler(
        logs_dir() / f"{name}.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8",
        delay=True)
    handler.setFormatter(logging.Formatter(FORMAT))
    root.addHandler(handler)
    if stderr and sys.stderr is not None:
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(logging.Formatter(FORMAT))
        root.addHandler(stream)

    def hook(kind, value, trace):
        if not issubclass(kind, KeyboardInterrupt):
            root.critical("Uncaught exception", exc_info=(kind, value, trace))

    sys.excepthook = hook
    threading.excepthook = lambda a: hook(a.exc_type, a.exc_value, a.exc_traceback)
