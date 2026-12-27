"""Finding and running the ffmpeg and ffprobe programs."""

from __future__ import annotations

import functools
import logging
import os
import shutil
import subprocess
import sys

from ..config.paths import bundled_bin_dir
from ..errors import FFmpegError, FFmpegMissingError

log = logging.getLogger(__name__)

# Keep console windows from flashing up on Windows.
NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


@functools.cache
def find_tool(name: str) -> str:
    """Absolute path of ``ffmpeg`` or ``ffprobe``: override, bundled copy, then PATH."""
    exe = name + (".exe" if sys.platform == "win32" else "")
    folders = [os.environ.get("CLEANFRAME_FFMPEG_DIR"), bundled_bin_dir()]
    for folder in folders:
        if folder and os.path.isfile(os.path.join(folder, exe)):
            return os.path.join(folder, exe)
    found = shutil.which(name)
    if found:
        return found
    raise FFmpegMissingError(
        f"The video component {name} is missing. Reinstall CleanFrame AI, or when running from "
        "source, install FFmpeg.", f"searched {folders} and PATH")


def tail(text: str | bytes, lines: int = 12) -> str:
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    return "\n".join(text.strip().splitlines()[-lines:])


def run_ffmpeg(args: list[str], what: str, timeout: float | None = None) -> str:
    """Run ffmpeg to completion, raising FFmpegError with its own explanation on failure."""
    command = [find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "warning", *args]
    log.info("ffmpeg: %s", subprocess.list2cmdline(command))
    try:
        done = subprocess.run(command, capture_output=True, timeout=timeout, **NO_WINDOW)
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"{what} took too long and was stopped.", str(exc)) from exc
    except OSError as exc:
        raise FFmpegError(f"{what} failed: FFmpeg could not be started.", str(exc)) from exc
    if done.returncode != 0:
        raise FFmpegError(f"{what} failed.", tail(done.stderr))
    return done.stderr.decode("utf-8", "replace")


@functools.cache
def has_encoder(name: str) -> bool:
    """Whether this ffmpeg can really encode with ``name`` (tested, not just listed)."""
    try:
        run_ffmpeg(["-f", "lavfi", "-i", "color=s=256x144:r=5:d=0.4", "-pix_fmt", "yuv420p",
                    "-c:v", name, "-f", "null", "-"], f"Testing encoder {name}", timeout=30)
        return True
    except FFmpegError as exc:
        log.info("Encoder %s is unavailable: %s", name, exc.detail)
        return False
