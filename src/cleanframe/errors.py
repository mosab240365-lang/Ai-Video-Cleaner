"""Exceptions that carry a message fit for users plus technical detail for the log."""

from __future__ import annotations


class CleanFrameError(Exception):
    """Base class. ``message`` is shown to users, ``detail`` goes to logs and "Details"."""

    code = "error"

    def __init__(self, message: str, detail: str = ""):
        super().__init__(message)
        self.message = message
        self.detail = detail

    def __str__(self) -> str:
        return f"{self.message} [{self.detail}]" if self.detail else self.message

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "detail": self.detail}


class InvalidVideoError(CleanFrameError):
    code = "invalid_video"


class FFmpegMissingError(CleanFrameError):
    code = "ffmpeg_missing"


class FFmpegError(CleanFrameError):
    code = "ffmpeg_failed"


class MissingModelError(CleanFrameError):
    code = "missing_model"


class ModelVerificationError(CleanFrameError):
    code = "model_verification"


class DownloadError(CleanFrameError):
    code = "download"


class DiskSpaceError(CleanFrameError):
    code = "disk_space"


class HardwareLimitError(CleanFrameError):
    code = "hardware_limit"


class ExportError(CleanFrameError):
    code = "export"


class ProjectError(CleanFrameError):
    code = "project"


class JobCancelled(Exception):
    """Raised inside long operations when the user cancels. Not an error."""
