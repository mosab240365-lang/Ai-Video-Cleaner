"""Starts the desktop application."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from PySide6.QtCore import QTimer, qInstallMessageHandler
from PySide6.QtWidgets import QApplication

from . import APP_NAME, __version__
from .config.settings import Settings
from .gui.main_window import MainWindow
from .gui.theme import STYLE
from .logging_setup import setup_logging

log = logging.getLogger(__name__)


def _arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="cleanframe-ai", description="CleanFrame AI")
    parser.add_argument("file", nargs="?", help="video or .cfproj project to open")
    parser.add_argument("--smoke-test", metavar="FOLDER",
                        help="run through the interface with sample footage, save screenshots "
                             "and a report to FOLDER, then exit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _arguments(sys.argv[1:] if argv is None else argv)
    setup_logging()
    log.info("%s %s starting", APP_NAME, __version__)
    qInstallMessageHandler(lambda _kind, _context, text: log.info("Qt: %s", text))
    # Preview sound does not need Qt's own FFmpeg messages or hardware decoding.
    os.environ.setdefault("QT_FFMPEG_DECODING_HW_DEVICE_TYPES", ",")
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("CleanFrameAI.App")
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = MainWindow(Settings.load(), confirm_close=not args.smoke_test)
    window.show()
    if args.smoke_test:
        from .gui.smoke import SmokeTest

        test = SmokeTest(window, Path(args.smoke_test))
        QTimer.singleShot(0, test.start)
        app.exec()
        return test.exit_code
    if args.file:
        opener = window.workspace.open_project if args.file.lower().endswith(".cfproj") \
            else window.workspace.open_video
        QTimer.singleShot(0, lambda: opener(args.file))
    return app.exec()
