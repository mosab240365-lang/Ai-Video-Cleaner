"""Project files: one video, its cleanup regions and processing choices."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from .config.paths import data_dir
from .config.settings import write_json
from .errors import ProjectError
from .masks.region import Region

FORMAT = 1
EXTENSION = ".cfproj"


@dataclass
class Project:
    source: str
    regions: list[Region] = field(default_factory=list)
    method: str = "quick"
    quick_method: str = "telea"
    quick_radius: int = 4
    authorized: bool = False  # the user confirmed the right to edit this footage

    def to_dict(self) -> dict:
        data = {k: v for k, v in self.__dict__.items() if k != "regions"}
        return {"format": FORMAT, **data, "regions": [r.to_dict() for r in self.regions]}

    @classmethod
    def from_dict(cls, data: dict) -> Project:
        try:
            if data["format"] != FORMAT:
                raise ProjectError("This project was made with a newer version of CleanFrame AI.")
            method = data["method"] if data["method"] in ("quick", "ai") else "quick"
            quick = data["quick_method"]
            return cls(str(data["source"]), [Region.from_dict(r) for r in data["regions"]],
                       method, quick if quick in ("telea", "navier_stokes") else "telea",
                       min(max(int(data["quick_radius"]), 1), 20), bool(data["authorized"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ProjectError("The project file is damaged or not a CleanFrame AI project.",
                               repr(exc)) from exc

    def save(self, path: Path) -> None:
        try:
            write_json(Path(path), self.to_dict())
        except OSError as exc:
            raise ProjectError(f"The project could not be saved to {path}.", str(exc)) from exc

    @classmethod
    def load(cls, path: Path) -> Project:
        try:
            data = json.loads(Path(path).read_text("utf-8"))
        except (OSError, ValueError) as exc:
            raise ProjectError(f"The project {Path(path).name} could not be opened.",
                               str(exc)) from exc
        return cls.from_dict(data)


def autosave_path(source: str) -> Path:
    """Where work on ``source`` is kept automatically between sessions."""
    digest = hashlib.sha256(str(Path(source).absolute()).encode()).hexdigest()[:24]
    return data_dir() / "autosave" / f"{digest}{EXTENSION}"
