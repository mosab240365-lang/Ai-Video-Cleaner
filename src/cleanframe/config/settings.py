"""User settings, stored as JSON. Unknown or invalid values fall back to defaults."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .paths import data_dir, default_output_dir, default_work_dir

log = logging.getLogger(__name__)

CHOICES = {
    "device": ("auto", "cuda", "cpu"),
    "ai_quality": ("auto", "low", "standard", "high", "maximum"),
    "default_method": ("quick", "ai"),
    "codec": ("h264", "h265"),
    "container": ("mp4", "mov"),
    "encoder_preset": ("veryfast", "fast", "medium", "slow"),
}
LIMITS = {"chunk_frames": (16, 240), "quality": (0, 100), "volume": (0, 100)}


@dataclass
class Settings:
    device: str = "auto"
    ai_quality: str = "auto"
    chunk_frames: int = 60
    default_method: str = "quick"
    codec: str = "h264"
    container: str = "mp4"
    quality: int = 75
    encoder_preset: str = "medium"
    output_dir: str = ""
    work_dir: str = ""
    volume: int = 80

    def __post_init__(self):
        self.output_dir = self.output_dir or str(default_output_dir())
        self.work_dir = self.work_dir or str(default_work_dir())

    @classmethod
    def from_dict(cls, data: dict) -> Settings:
        clean = {}
        for f in fields(cls):
            if f.name not in data:
                continue
            value, default = data[f.name], f.default
            if type(value) is not type(default):
                log.warning("Ignoring setting %s=%r (wrong type)", f.name, value)
                continue
            if f.name in CHOICES and value not in CHOICES[f.name]:
                log.warning("Ignoring setting %s=%r (not a valid choice)", f.name, value)
                continue
            if f.name in LIMITS:
                low, high = LIMITS[f.name]
                value = min(max(value, low), high)
            clean[f.name] = value
        return cls(**clean)

    @classmethod
    def load(cls, path: Path | None = None) -> Settings:
        path = path or data_dir() / "settings.json"
        try:
            data = json.loads(path.read_text("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("settings file is not a JSON object")
            return cls.from_dict(data)
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError):
            log.exception("Could not read %s; using default settings", path)
            return cls()

    def save(self, path: Path | None = None) -> None:
        write_json(path or data_dir() / "settings.json", asdict(self))


def write_json(path: Path, data) -> None:
    """Write atomically so that a crash can never leave a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), "utf-8")
    os.replace(temp, path)
