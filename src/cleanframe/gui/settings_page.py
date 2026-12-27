"""Settings: hardware, AI models, GPU acceleration, folders and information."""

from __future__ import annotations

import os

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QLineEdit,
    QProgressBar,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..config.paths import logs_dir, models_dir
from ..config.settings import Settings
from ..errors import ModelVerificationError
from ..models.gpu_runtime import GpuRuntime
from ..models.manager import ModelManager
from .background import BackgroundTask, run_in_background
from .hardware import HardwareMonitor
from .widgets import (
    ask,
    button,
    card,
    format_size,
    label,
    open_path,
    row,
    scrolling,
    set_role,
    show_error,
)

MODEL_STATE = {"installed": ("Installed and verified", "ok"),
               "missing": ("Not installed", "muted"),
               "partial": ("Download incomplete; it continues where it stopped", "warning"),
               "damaged": ("Needs checking: files changed since the last check", "warning")}


class SettingsPage(QWidget):
    models_changed = Signal()
    settings_changed = Signal()

    def __init__(self, settings: Settings, models: ModelManager, runtime: GpuRuntime,
                 hardware: HardwareMonitor, busy):
        super().__init__()
        self.settings, self.models, self.runtime = settings, models, runtime
        self.hardware, self._busy = hardware, busy
        self._model_task: BackgroundTask | None = None
        self._gpu_task: BackgroundTask | None = None
        content = QWidget()
        column = QVBoxLayout(content)
        column.setContentsMargins(24, 20, 24, 20)
        column.setSpacing(14)
        column.addWidget(label("Settings", "title"))
        for build in (self._processing, self._models, self._gpu, self._folders, self._about):
            column.addWidget(build())
        column.addStretch(1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scrolling(content))
        hardware.changed.connect(self.refresh)
        self.refresh()

    # -- sections -------------------------------------------------------------

    def _choice(self, name: str, options) -> QComboBox:
        box = QComboBox()
        for text, value in options:
            box.addItem(text, value)
        box.setCurrentIndex(box.findData(getattr(self.settings, name)))
        box.setMinimumWidth(330)

        def store():
            setattr(self.settings, name, box.currentData())
            self.settings.save()
            self.settings_changed.emit()

        box.currentIndexChanged.connect(store)
        return box

    def _line(self, text: str, *widgets) -> object:
        name = label(text)
        name.setFixedWidth(170)
        return row(name, *widgets, stretch=True)

    def _processing(self):
        frame, inner = card()
        inner.addWidget(label("Processing", "heading"))
        self.hardware_text = label("", wrap=True)
        self.hardware_details = label("", "muted", wrap=True)
        inner.addWidget(self.hardware_text)
        inner.addWidget(self.hardware_details)
        self.refresh_button = button("Check again", self.hardware.refresh)
        inner.addLayout(row(self.refresh_button, stretch=True))
        self.device = self._choice("device", (
            ("Automatic (GPU if it can be used)", "auto"), ("NVIDIA GPU only", "cuda"),
            ("CPU only", "cpu")))
        inner.addLayout(self._line("AI processing on", self.device))
        self.quality = self._choice("ai_quality", (
            ("Automatic (fits the available memory)", "auto"),
            ("Low (176 × 320), least memory", "low"),
            ("Standard (240 × 432)", "standard"),
            ("High (336 × 600)", "high"),
            ("Maximum (480 × 864), slowest", "maximum")))
        inner.addLayout(self._line("AI working resolution", self.quality))
        inner.addWidget(label("The resolution at which motion and never-visible areas are "
                              "computed, per tile. The exported video always keeps its original "
                              "size.", "muted", wrap=True))
        self.chunk = QSpinBox()
        self.chunk.setRange(16, 240)
        self.chunk.setValue(self.settings.chunk_frames)
        self.chunk.setSuffix(" frames")
        self.chunk.valueChanged.connect(self._chunk_changed)
        inner.addLayout(self._line("Frames per chunk", self.chunk))
        inner.addWidget(label("AI Cleanup searches this many frames at once for the real "
                              "background. More helps when something is hidden for long, and "
                              "needs more memory (RAM).", "muted", wrap=True))
        self.method = self._choice("default_method", (("Quick Cleanup", "quick"),
                                                      ("Advanced AI Cleanup", "ai")))
        inner.addLayout(self._line("Method for new videos", self.method))
        return frame

    def _chunk_changed(self, value: int) -> None:
        self.settings.chunk_frames = value
        self.settings.save()

    def _models(self):
        frame, inner = card()
        inner.addWidget(label("AI models", "heading"))
        model = self.models.models["fgt"]
        inner.addWidget(label(f"<b>{model.title}</b>"))
        inner.addWidget(label(model.description, "muted", wrap=True))
        link = label(f"Licence: {model.license}. "
                     f'<a style="color:#5b9dff" href="{model.homepage}">{model.homepage}</a>',
                     "muted", wrap=True)
        link.setOpenExternalLinks(True)
        inner.addWidget(link)
        self.model_state = label("")
        inner.addWidget(self.model_state)
        self.model_install = button("Download", self.install_model, primary=True)
        self.model_verify = button("Verify files", self._verify_model)
        self.model_delete = button("Delete", self._delete_model)
        self.model_cancel = button("Cancel", lambda: self._model_task.cancel())
        self.model_folder = button("Open folder", lambda: open_path(str(models_dir())))
        inner.addLayout(row(self.model_install, self.model_verify, self.model_delete,
                            self.model_cancel, self.model_folder, stretch=True))
        self.model_progress = QProgressBar()
        self.model_progress.setRange(0, 1000)
        inner.addWidget(self.model_progress)
        return frame

    def _gpu(self):
        frame, inner = card()
        inner.addWidget(label("GPU acceleration (NVIDIA)", "heading"))
        inner.addWidget(label(
            "The installer contains the CPU version of the AI engine (PyTorch). With an NVIDIA "
            "card you can add the official CUDA version here. It comes from pytorch.org and is "
            "checked against a fixed checksum before use.", "muted", wrap=True))
        self.gpu_state = label("", wrap=True)
        inner.addWidget(self.gpu_state)
        self.gpu_install = button("Download GPU version", self._install_gpu)
        self.gpu_delete = button("Remove GPU version", self._delete_gpu)
        self.gpu_cancel = button("Cancel", lambda: self._gpu_task.cancel())
        inner.addLayout(row(self.gpu_install, self.gpu_delete, self.gpu_cancel, stretch=True))
        self.gpu_progress = QProgressBar()
        self.gpu_progress.setRange(0, 1000)
        inner.addWidget(self.gpu_progress)
        return frame

    def _folders(self):
        frame, inner = card()
        inner.addWidget(label("Folders", "heading"))
        self.output_dir = QLineEdit(self.settings.output_dir)
        self.work_dir = QLineEdit(self.settings.work_dir)
        for text, name, edit in (("Finished videos", "output_dir", self.output_dir),
                                 ("Temporary files", "work_dir", self.work_dir)):
            edit.setReadOnly(True)
            edit.setMinimumWidth(420)
            inner.addLayout(self._line(text, edit, button(
                "Change…", lambda n=name, e=edit: self._choose(n, e))))
        inner.addWidget(label("Temporary files of long videos can need several gigabytes. They "
                              "are deleted when a job is finished or removed.", "muted",
                              wrap=True))
        return frame

    def _choose(self, name: str, edit: QLineEdit) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder", edit.text())
        if folder:
            folder = os.path.normpath(folder)
            setattr(self.settings, name, folder)
            self.settings.save()
            edit.setText(folder)
            self.settings_changed.emit()

    def _about(self):
        frame, inner = card()
        inner.addWidget(label(f"CleanFrame AI {__version__}", "heading"))
        inner.addWidget(label(
            "Use it only for footage that you own or are allowed to edit. It is not meant for "
            "removing copyright notices, ownership marks or attribution from other people's "
            "work.", wrap=True))
        text = label('MIT licence. Uses FFmpeg, OpenCV, PyTorch, Qt and FGT; see '
                     "THIRD_PARTY_NOTICES. "
                     '<a style="color:#5b9dff" href="https://github.com/mosab240365-lang/'
                     'Ai-Video-Cleaner">Project page and updates</a>', "muted", wrap=True)
        text.setOpenExternalLinks(True)
        inner.addWidget(text)
        inner.addLayout(row(button("Open log folder", lambda: open_path(str(logs_dir()))),
                            stretch=True))
        return frame

    # -- state ----------------------------------------------------------------

    def refresh(self) -> None:
        text, role = self.hardware.headline()
        self.hardware_text.setText(text)
        set_role(self.hardware_text, role)
        self.refresh_button.setEnabled(not self.hardware.checking)
        info = self.hardware.info
        if info:
            parts = [f"{info['cpu_threads']} CPU threads",
                     f"{format_size(info['ram_total'])} RAM", f"PyTorch {info['torch_version']}"]
            if info["vram_total"]:
                parts.append(f"{format_size(info['vram_total'])} graphics memory, "
                             f"{format_size(info['vram_free'])} free")
            self.hardware_details.setText(", ".join(parts) + (
                "\n" + info["problem"] if info["problem"] else ""))

        state = self.models.status("fgt")
        size, total = self.models.installed_size("fgt"), self.models.models["fgt"].size
        text, role = MODEL_STATE[state]
        self.model_state.setText(f"{text}. {format_size(size)} of {format_size(total)} on disk.")
        set_role(self.model_state, role)
        busy = self._model_task is not None
        self.model_install.setEnabled(not busy and state != "installed")
        self.model_install.setText({"partial": "Continue download", "damaged": "Repair"}
                                   .get(state, "Download"))
        self.model_verify.setEnabled(not busy and state in ("installed", "damaged"))
        self.model_delete.setEnabled(not busy and size > 0)
        self.model_cancel.setEnabled(busy)
        self.model_progress.setVisible(busy)

        busy = self._gpu_task is not None
        supported, installed = self.runtime.supported, self.runtime.installed()
        if not supported:
            self.gpu_state.setText("This download is only offered in the Windows version.")
        elif installed:
            self.gpu_state.setText(f"Installed (CUDA {self.runtime.pack.cuda[2:-1]}."
                                   f"{self.runtime.pack.cuda[-1]}). It is used from the next "
                                   "job on.")
        else:
            self.gpu_state.setText(f"Not installed. Download: "
                                   f"{format_size(self.runtime.pack.size)}.")
        self.gpu_install.setEnabled(supported and not installed and not busy)
        self.gpu_delete.setEnabled(supported and installed and not busy)
        self.gpu_cancel.setEnabled(busy)
        self.gpu_progress.setVisible(busy)

    @staticmethod
    def _show(bar: QProgressBar, data) -> None:
        done, total, text = data
        bar.setValue(int(done / max(1, total) * 1000))
        bar.setFormat(f"{text}: {format_size(done)} of {format_size(total)}")

    # -- models ---------------------------------------------------------------

    def _run_model(self, function) -> None:
        def finish():
            self._model_task = None
            self.refresh()
            self.models_changed.emit()

        def failed(message, detail):
            finish()
            show_error(self, message, detail)

        self.model_progress.setValue(0)
        self.model_progress.setFormat("Starting…")
        self._model_task = run_in_background(
            function, lambda _r: finish(), failed, lambda d: self._show(self.model_progress, d),
            finish)
        self.refresh()

    def install_model(self) -> None:
        if self._model_task is None:
            self._run_model(lambda task: self.models.install(
                "fgt", lambda done, total: task.progress.emit((done, total, "Downloading")),
                task.checkpoint))

    def _verify_model(self) -> None:
        def verify(task):
            if not self.models.verify("fgt", task.checkpoint):
                raise ModelVerificationError("Damaged or missing model files were found and "
                                             "removed. Download the model again.")
        self._run_model(verify)

    def _delete_model(self) -> None:
        if self._busy():
            show_error(self, "Processing is running. Wait until it has finished before deleting "
                             "the model.")
        elif ask(self, "Delete the AI model from this computer? It can be downloaded again."):
            try:
                self.models.delete("fgt")
            except Exception as exc:
                show_error(self, getattr(exc, "message", str(exc)), getattr(exc, "detail", ""))
            self.refresh()
            self.models_changed.emit()

    # -- GPU ------------------------------------------------------------------

    def _run_gpu(self, function) -> None:
        def finish():
            self._gpu_task = None
            self.refresh()
            self.hardware.refresh()

        def failed(message, detail):
            finish()
            show_error(self, message, detail)

        self.gpu_progress.setValue(0)
        self.gpu_progress.setFormat("Starting…")
        self._gpu_task = run_in_background(
            function, lambda _r: finish(), failed, lambda d: self._show(self.gpu_progress, d),
            finish)
        self.refresh()

    def _install_gpu(self) -> None:
        info = self.hardware.info
        if info and not info["gpu_name"] and not ask(
                self, "No NVIDIA graphics card was found in this computer. The download would "
                      "not make processing faster. Continue anyway?"):
            return
        self._run_gpu(lambda task: self.runtime.install(
            lambda done, total, stage: task.progress.emit((done, total, stage)),
            task.checkpoint))

    def _delete_gpu(self) -> None:
        if self._busy():
            show_error(self, "Processing is running. Wait until it has finished.")
        elif ask(self, "Remove the GPU version? Processing then uses the CPU."):
            self._run_gpu(lambda _task: self.runtime.delete())
