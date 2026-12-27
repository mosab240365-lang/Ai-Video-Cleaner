"""Installing, checking and deleting AI models."""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable
from pathlib import Path

from ..config.paths import models_dir
from ..config.settings import write_json
from ..errors import CleanFrameError, MissingModelError
from .downloader import download, sha256_file
from .registry import MODELS, Model

log = logging.getLogger(__name__)


class ModelManager:
    """A model counts as installed once every file has passed its checksum.

    ``verified.json`` records size and modification time of checked files, so that
    unchanged files need not be hashed again at each start.
    """

    def __init__(self, folder: Path | None = None, models: dict[str, Model] | None = None):
        self.folder = folder or models_dir()
        self.models = MODELS if models is None else models

    def _dir(self, model: Model) -> Path:
        return self.folder / model.id

    def _stamp(self, path: Path) -> list[int]:
        stat = path.stat()
        return [stat.st_size, stat.st_mtime_ns]

    def _record(self, model: Model) -> dict:
        try:
            data = json.loads((self._dir(model) / "verified.json").read_text("utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def status(self, model_id: str) -> str:
        """"installed", "partial", "damaged" or "missing", judged without hashing."""
        model = self.models[model_id]
        folder, record = self._dir(model), self._record(model)
        states = []
        for f in model.files:
            path = folder / f.name
            if path.is_file():
                ok = record.get(f.name) == [f.sha256, *self._stamp(path)]
                states.append("ok" if ok else "bad")
            else:
                part = path.with_name(path.name + ".part").exists()
                states.append("part" if part else "none")
        if all(s == "ok" for s in states):
            return "installed"
        if "bad" in states:
            return "damaged"
        return "missing" if all(s == "none" for s in states) else "partial"

    def installed_size(self, model_id: str) -> int:
        folder = self._dir(self.models[model_id])
        return sum(p.stat().st_size for p in folder.glob("*") if p.is_file())

    def verify(self, model_id: str, checkpoint: Callable[[], None] = lambda: None) -> bool:
        """Hash every file again. Files that fail are deleted, never used."""
        model = self.models[model_id]
        folder, record = self._dir(model), {}
        good = True
        for f in model.files:
            path = folder / f.name
            if not path.is_file():
                good = False
            elif sha256_file(path, checkpoint) == f.sha256:
                record[f.name] = [f.sha256, *self._stamp(path)]
            else:
                log.error("%s failed verification and was deleted", path)
                path.unlink()
                good = False
        if folder.exists():
            write_json(folder / "verified.json", record)
        return good

    def install(self, model_id: str, progress: Callable[[int, int], None] = lambda *_: None,
                checkpoint: Callable[[], None] = lambda: None) -> None:
        model = self.models[model_id]
        if self.status(model_id) == "damaged":
            self.verify(model_id, checkpoint)
        folder, record = self._dir(model), self._record(model)
        finished = 0
        for f in model.files:
            path = folder / f.name
            if not (path.is_file() and record.get(f.name) == [f.sha256, *self._stamp(path)]):
                download(f.urls, path, f.size, f.sha256,
                         lambda n, base=finished: progress(base + n, model.size), checkpoint)
                record[f.name] = [f.sha256, *self._stamp(path)]
                write_json(folder / "verified.json", record)
            finished += f.size
            progress(finished, model.size)

    def require(self, model_id: str) -> dict[str, Path]:
        """Paths of a model's files, checked. Raises if it is missing or damaged."""
        model = self.models[model_id]
        state = self.status(model_id)
        if state == "damaged" and self.verify(model_id):
            state = "installed"  # only the timestamps had changed, e.g. after copying
        if state != "installed":
            raise MissingModelError(
                f"The AI model “{model.title}” is not installed. Open Settings > AI models and "
                "download it, or use Quick Cleanup.", f"status: {state}")
        return {f.key: self._dir(model) / f.name for f in model.files}

    def delete(self, model_id: str) -> None:
        folder = self._dir(self.models[model_id])
        if not folder.exists():
            return
        try:
            shutil.rmtree(folder)
        except OSError as exc:
            raise CleanFrameError("The model could not be deleted. It may be in use by a running "
                                  "job.", str(exc)) from exc
