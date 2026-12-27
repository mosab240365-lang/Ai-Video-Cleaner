"""Locations of user data, bundled tools and temporary files."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def data_dir() -> Path:
    """Per-user data (settings, models, logs). ``CLEANFRAME_HOME`` overrides it.

    The portable build has a ``portable.txt`` next to the program and keeps everything there.
    """
    override = os.environ.get("CLEANFRAME_HOME")
    if override:
        base = Path(override)
    elif is_frozen() and (Path(sys.executable).parent / "portable.txt").exists():
        base = Path(sys.executable).parent / "UserData"
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "CleanFrameAI"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "cleanframe-ai"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _sub(name: str) -> Path:
    path = data_dir() / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir() -> Path:
    return _sub("logs")


def models_dir() -> Path:
    return _sub("models")


def runtime_dir() -> Path:
    """Where the optional GPU build of PyTorch is installed."""
    return _sub("runtime")


def default_work_dir() -> Path:
    return _sub("work")


def default_output_dir() -> Path:
    videos = Path.home() / "Videos"
    return (videos if videos.is_dir() else Path.home()) / "CleanFrame AI"


def bundled_bin_dir() -> Path:
    """Folder with ffmpeg in packaged builds, or ``vendor/ffmpeg`` in a source checkout."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "ffmpeg"
    return Path(__file__).resolve().parents[3] / "vendor" / "ffmpeg"


def bundled_torch_dir() -> Path:
    """Folder with PyTorch and its Python dependencies in packaged builds."""
    return Path(sys.executable).parent / "pytorch"
