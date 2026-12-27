"""The processing queue table."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QPlainTextEdit,
    QProgressBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..jobs import queue as q
from ..jobs.queue import Job, JobQueue
from .widgets import button, format_time, label, open_path, row, show_error

COLUMNS = ("File", "Duration", "Method", "Progress", "Status", "Output")
STATUS = {q.QUEUED: "Waiting", q.RUNNING: "Processing", q.PAUSED: "Paused", q.DONE: "Finished",
          q.FAILED: "Failed", q.CANCELLED: "Cancelled", q.INTERRUPTED: "Interrupted"}


class QueuePage(QWidget):
    compare = Signal(str, str)  # source, output

    def __init__(self, queue: JobQueue):
        super().__init__()
        self.queue = queue
        self._rows: list[str] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 16)
        layout.addWidget(label("Processing Queue", "title"))
        layout.addWidget(label("Jobs run one after another. Interrupted and failed jobs continue "
                               "from their last finished part when retried.", "muted", wrap=True))
        self.pause = button("Pause", self._pause)
        self.cancel = button("Cancel", lambda: self._each(queue.cancel))
        self.retry = button("Retry", lambda: self._each(queue.retry))
        self.remove = button("Remove", lambda: self._each(queue.remove),
                             tip="Remove from the list. Finished videos are kept.")
        self.hold = button("Hold queue", checkable=True,
                           tip="No further job starts; the running one continues")
        self.hold.toggled.connect(queue.set_held)
        self.clear = button("Remove finished", self._clear)
        self.open_file = button("Play result", lambda: self._open(False))
        self.open_folder = button("Open folder", lambda: self._open(True))
        self.compare_button = button("Compare with original", self._compare)
        bar = row(self.pause, self.cancel, self.retry, self.remove)
        bar.addSpacing(16)
        for widget in (self.open_file, self.open_folder, self.compare_button):
            bar.addWidget(widget)
        bar.addStretch(1)
        bar.addWidget(self.hold)
        bar.addWidget(self.clear)
        layout.addLayout(bar)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(38)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        header = self.table.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for column, mode in enumerate(("Stretch", "Fixed", "Fixed", "Fixed", "Stretch",
                                       "Stretch")):
            header.setSectionResizeMode(column, getattr(QHeaderView.ResizeMode, mode))
        for column, width in ((1, 80), (2, 110), (3, 170)):
            self.table.setColumnWidth(column, width)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        layout.addWidget(self.table, 1)
        layout.addWidget(label("Details", "heading"))
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setFixedHeight(130)
        layout.addWidget(self.details)

        queue.added.connect(self._add)
        queue.changed.connect(self._update)
        queue.removed.connect(self._removed)
        queue.hold_changed.connect(self.hold.setChecked)
        for job_id in queue.jobs:
            self._add(job_id)
        self._selection_changed()

    # -- table ----------------------------------------------------------------

    def _add(self, job_id: str) -> None:
        index = self.table.rowCount()
        self.table.insertRow(index)
        self._rows.append(job_id)
        for column in range(len(COLUMNS)):
            if column != 3:
                self.table.setItem(index, column, QTableWidgetItem())
        bar = QProgressBar()
        bar.setRange(0, 1000)
        holder = QWidget()
        inner = QVBoxLayout(holder)
        inner.setContentsMargins(6, 8, 6, 8)
        inner.addWidget(bar)
        holder.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.table.setCellWidget(index, 3, holder)
        self._update(job_id)
        if index == 0:
            self.table.selectRow(0)

    def _update(self, job_id: str) -> None:
        job, index = self.queue.jobs[job_id], self._rows.index(job_id)
        status = STATUS[job.status]
        if job.status == q.RUNNING:
            status = job.stage or status
            if job.eta >= 0:
                status += f", {format_time(job.eta)} left ({job.fps:.1f} fps)"
        elif job.status == q.FAILED:
            status = f"Failed: {job.message}"
        texts = {0: Path(job.source).name, 1: format_time(job.duration),
                 2: "Advanced AI" if job.method == "ai" else "Quick", 4: status, 5: job.output}
        for column, text in texts.items():
            item = self.table.item(index, column)
            if item.text() != text:
                item.setText(text)
                item.setToolTip(text)
        bar = self.table.cellWidget(index, 3).findChild(QProgressBar)
        bar.setValue(int(job.progress * 1000))
        bar.setFormat(f"{job.progress * 100:.0f}%")
        self._selection_changed()

    def _removed(self, job_id: str) -> None:
        index = self._rows.index(job_id)
        del self._rows[index]
        self.table.removeRow(index)
        self._selection_changed()

    def selected(self) -> list[Job]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.queue.jobs[self._rows[r]] for r in rows
                if r < len(self._rows) and self._rows[r] in self.queue.jobs]

    def _selection_changed(self) -> None:
        jobs = self.selected()
        states = {j.status for j in jobs}
        self.pause.setText("Resume" if states == {q.PAUSED} else "Pause")
        self.pause.setEnabled(bool(states & {q.RUNNING, q.PAUSED}))
        self.cancel.setEnabled(bool(states & {q.RUNNING, q.PAUSED, q.QUEUED}))
        self.retry.setEnabled(bool(states & set(q.RETRYABLE)))
        self.remove.setEnabled(bool(states - set(q.ACTIVE)))
        self.clear.setEnabled(any(j.status == q.DONE for j in self.queue.jobs.values()))
        single = jobs[0] if len(jobs) == 1 and jobs[0].status == q.DONE else None
        for widget in (self.open_file, self.open_folder, self.compare_button):
            widget.setEnabled(single is not None)
        text = "\n\n".join(self._describe(j) for j in jobs)
        if self.details.toPlainText() != text:
            self.details.setPlainText(text)

    @staticmethod
    def _describe(job: Job) -> str:
        lines = [f"Source: {job.source}", f"Output: {job.output}",
                 f"Status: {STATUS[job.status]}"]
        if job.message:
            lines.append(f"Problem: {job.message}")
        if job.detail:
            lines.append(f"Technical details: {job.detail}")
        lines += [f"Note: {n}" for n in job.notices]
        if job.status == q.DONE:
            r = job.result
            lines.append(f"{r['frames']} frames, {format_time(r['seconds'])} processing time on "
                         f"{r['device']}")
            if job.method == "ai":
                lines.append(f"{r['propagated']:.0%} of the removed area was found in other "
                             f"frames, {r['generated']:.0%} was generated by the AI model")
        return "\n".join(lines)

    # -- actions --------------------------------------------------------------

    def _each(self, action) -> None:
        for job in self.selected():
            action(job.id)

    def _pause(self) -> None:
        for job in self.selected():
            (self.queue.resume if job.status == q.PAUSED else self.queue.pause)(job.id)

    def _clear(self) -> None:
        for job in [j for j in self.queue.jobs.values() if j.status == q.DONE]:
            self.queue.remove(job.id)

    def _open(self, folder: bool) -> None:
        output = Path(self.selected()[0].output)
        if not output.exists():
            show_error(self, "The finished file is no longer there.", str(output))
        elif not open_path(str(output.parent if folder else output)):
            show_error(self, "No program is available to open this.", str(output))

    def _compare(self) -> None:
        job = self.selected()[0]
        self.compare.emit(job.source, job.output)
