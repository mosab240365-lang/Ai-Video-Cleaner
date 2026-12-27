"""The processing queue: runs jobs one after another and survives restarts."""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from ..config.paths import data_dir
from ..config.settings import write_json
from ..worker.client import WorkerProcess

log = logging.getLogger(__name__)

QUEUED, RUNNING, PAUSED, DONE, FAILED, CANCELLED, INTERRUPTED = (
    "queued", "running", "paused", "done", "failed", "cancelled", "interrupted")
ACTIVE = (RUNNING, PAUSED)
RETRYABLE = (FAILED, CANCELLED, INTERRUPTED)


@dataclass
class Job:
    source: str
    duration: float
    method: str
    spec: dict
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = QUEUED
    progress: float = 0.0  # 0..1
    stage: str = ""
    fps: float = 0.0
    eta: float = -1.0
    output: str = ""
    message: str = ""      # error for the user
    detail: str = ""
    notices: list[str] = field(default_factory=list)
    result: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> Job:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


class JobQueue(QObject):
    added = Signal(str)
    changed = Signal(str)
    removed = Signal(str)
    finished = Signal(str)     # after success or failure
    hold_changed = Signal(bool)

    def __init__(self, work_dir: Callable[[], str], parent: QObject | None = None,
                 path: Path | None = None):
        super().__init__(parent)
        self._work_dir = work_dir
        self._path = path or data_dir() / "queue.json"
        self._worker: WorkerProcess | None = None
        self._current: str | None = None
        self.jobs: dict[str, Job] = {}
        self.held = False
        self._load()

    # -- storage --------------------------------------------------------------

    def _load(self) -> None:
        try:
            for data in json.loads(self._path.read_text("utf-8")):
                job = Job.from_dict(data)
                if job.status in ACTIVE or job.status == QUEUED:
                    job.status, job.stage = INTERRUPTED, ""
                self.jobs[job.id] = job
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError):
            log.exception("The saved queue could not be read")
        self._clean_work_folders()

    def _clean_work_folders(self) -> None:
        """Remove leftovers of jobs that no longer exist."""
        root = Path(self._work_dir())
        for folder in root.glob("job_*") if root.is_dir() else ():
            job = self.jobs.get(folder.name[4:])
            if job is None or job.status in (DONE, CANCELLED):
                shutil.rmtree(folder, ignore_errors=True)

    def save(self) -> None:
        try:
            write_json(self._path, [asdict(j) for j in self.jobs.values()])
        except OSError:
            log.exception("The queue could not be saved")

    # -- operations -----------------------------------------------------------

    @property
    def current(self) -> Job | None:
        return self.jobs.get(self._current) if self._current else None

    def add(self, source: str, duration: float, method: str, spec: dict) -> Job:
        """Append a job. Its work folder is assigned here."""
        job = Job(source, duration, method, dict(spec), output=spec["output"])
        job.spec["work_dir"] = str(Path(self._work_dir()) / f"job_{job.id}")
        self.jobs[job.id] = job
        self.save()
        self.added.emit(job.id)
        self._schedule()
        return job

    def set_held(self, held: bool) -> None:
        """While held, no further job starts. The running one continues."""
        if held != self.held:
            self.held = held
            self.hold_changed.emit(held)
            self._schedule()

    def pause(self, job_id: str) -> None:
        job = self.jobs[job_id]
        if job.status == RUNNING and self._worker:
            self._worker.pause()

    def resume(self, job_id: str) -> None:
        job = self.jobs[job_id]
        if job.status == PAUSED and self._worker:
            self._worker.resume()

    def cancel(self, job_id: str) -> None:
        job = self.jobs[job_id]
        if job_id == self._current and self._worker:
            job.stage = "Cancelling"
            self._worker.cancel()
            self.changed.emit(job_id)
        elif job.status == QUEUED:
            self._set(job, CANCELLED)

    def retry(self, job_id: str) -> None:
        """Queue again. Failed and interrupted jobs continue from their finished parts."""
        job = self.jobs[job_id]
        if job.status in RETRYABLE:
            job.message = job.detail = ""
            job.notices, job.result, job.output = [], {}, job.spec["output"]
            self._set(job, QUEUED)
            self._schedule()

    def remove(self, job_id: str) -> bool:
        job = self.jobs[job_id]
        if job.status in ACTIVE:
            return False
        shutil.rmtree(job.spec["work_dir"], ignore_errors=True)
        del self.jobs[job_id]
        self.save()
        self.removed.emit(job_id)
        return True

    def shutdown(self) -> None:
        if self._worker:
            self._worker.shutdown()
            self._worker = None
        if self.current:
            self.current.status = INTERRUPTED
        self.save()

    # -- running --------------------------------------------------------------

    def _set(self, job: Job, status: str) -> None:
        job.status = status
        if status not in ACTIVE:
            job.stage, job.fps, job.eta = "", 0.0, -1.0
        self.save()
        self.changed.emit(job.id)

    def _schedule(self) -> None:
        QTimer.singleShot(0, self, self._start_next)

    def _start_next(self) -> None:
        if self._worker is not None or self.held:
            return
        job = next((j for j in self.jobs.values() if j.status == QUEUED), None)
        if job is None:
            return
        self._current = job.id
        worker = self._worker = WorkerProcess({"task": "process", "spec": job.spec}, self)
        worker.message.connect(self._on_message)
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        job.stage = "Starting"
        self._set(job, RUNNING)
        worker.start()

    def _on_message(self, data: dict) -> None:
        job = self.current
        kind = data["type"]
        if kind == "progress":
            job.progress = min(1.0, data["done"] / max(1, data["total"]))
            if job.stage != "Cancelling":
                job.stage = data["stage"]
            job.fps, job.eta = data["fps"], data["eta"]
        elif kind == "notice":
            job.notices.append(data["message"])
        elif kind == "paused":
            job.status = PAUSED
        elif kind == "resumed":
            job.status = RUNNING
        self.changed.emit(job.id)

    def _release(self) -> Job:
        job, self._current = self.current, None
        self._worker.deleteLater()
        self._worker = None
        return job

    def _on_done(self, result: dict) -> None:
        job = self._release()
        job.output, job.result = result["output"], result
        if Path(job.output).is_file():
            job.progress = 1.0
            self._set(job, DONE)
        else:
            job.message = "Processing finished, but the output file is missing."
            job.detail = job.output
            self._set(job, FAILED)
        self.finished.emit(job.id)
        self._schedule()

    def _on_failed(self, error: dict) -> None:
        job = self._release()
        job.message, job.detail = error["message"], error["detail"]
        self._set(job, FAILED)
        self.finished.emit(job.id)
        self._schedule()

    def _on_cancelled(self) -> None:
        job = self._release()
        shutil.rmtree(job.spec["work_dir"], ignore_errors=True)
        job.progress = 0.0
        self._set(job, CANCELLED)
        self._schedule()
