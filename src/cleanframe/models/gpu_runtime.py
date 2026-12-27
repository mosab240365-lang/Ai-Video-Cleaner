"""Optional GPU acceleration.

The installer contains the CPU build of PyTorch, because the CUDA build is several gigabytes.
Users with an NVIDIA card can add the official CUDA wheels of the very same PyTorch version
from inside the program. They are verified against pinned checksums, unpacked into the
user's data folder and put in front of the bundled copy when the worker starts.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from ..config.paths import bundled_torch_dir, is_frozen, runtime_dir
from ..config.settings import write_json
from ..errors import CleanFrameError
from ..export.encoder import require_space
from .downloader import download

log = logging.getLogger(__name__)
UNPACKED_FACTOR = 2.2  # the CUDA libraries compress to roughly half


@dataclass(frozen=True)
class Wheel:
    name: str
    url: str
    size: int
    sha256: str


@dataclass(frozen=True)
class GpuPack:
    torch_version: str
    cuda: str
    wheels: tuple[Wheel, ...]

    @property
    def size(self) -> int:
        return sum(w.size for w in self.wheels)


def load_pack() -> GpuPack | None:
    """The pinned pack for this platform (Windows only), or None."""
    if sys.platform != "win32":
        return None
    data = json.loads(resources.files(__package__).joinpath("gpu_pack.json").read_text("utf-8"))
    return GpuPack(data["torch_version"], data["cuda"], tuple(Wheel(**w) for w in data["wheels"]))


def _needed(name: str) -> bool:
    """Leave out development files, some of which exceed the path length limit of Windows."""
    return not (name.startswith("torch/include/") or name.endswith((".lib", "/"))
                or ".dist-info/" in name)


class GpuRuntime:
    def __init__(self, pack: GpuPack | None = None, folder: Path | None = None):
        self.pack = pack or load_pack()
        self.folder = folder or runtime_dir()

    @property
    def supported(self) -> bool:
        return self.pack is not None

    @property
    def target(self) -> Path:
        return self.folder / f"torch-{self.pack.torch_version}-{self.pack.cuda}"

    def installed(self) -> bool:
        """True only for a completely unpacked runtime that fits this program version."""
        if not self.supported:
            return False
        try:
            marker = json.loads((self.target / "installed.json").read_text("utf-8"))
        except (OSError, ValueError):
            return False
        return marker == {w.name: w.sha256 for w in self.pack.wheels}

    def install(self, progress: Callable[[int, int, str], None] = lambda *_: None,
                checkpoint: Callable[[], None] = lambda: None) -> None:
        if not self.supported:
            raise CleanFrameError("GPU acceleration packs are only available for Windows.")
        pack = self.pack
        self.folder.mkdir(parents=True, exist_ok=True)
        require_space(self.folder, int(pack.size * (1 + UNPACKED_FACTOR)), "GPU acceleration")
        done, files = 0, []
        for wheel in pack.wheels:
            path = self.folder / wheel.name
            if not path.exists():  # a complete file only ever gets here after verification
                download((wheel.url,), path, wheel.size, wheel.sha256,
                         lambda n, base=done: progress(base + n, pack.size, "Downloading"),
                         checkpoint)
            files.append(path)
            done += wheel.size
        staging = self.folder / "unpacking"
        shutil.rmtree(staging, ignore_errors=True)
        try:
            total = sum(i.file_size for p in files for i in zipfile.ZipFile(p).infolist()
                        if _needed(i.filename))
            written = 0
            for path in files:
                with zipfile.ZipFile(path) as archive:
                    for item in archive.infolist():
                        if not _needed(item.filename):
                            continue
                        target = (staging / item.filename).resolve()
                        if not target.is_relative_to(staging.resolve()):
                            raise CleanFrameError("The GPU package contains invalid paths.",
                                                  item.filename)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(item) as source, open(target, "wb") as out:
                            while block := source.read(1 << 20):
                                checkpoint()
                                out.write(block)
                                written += len(block)
                                progress(written, total, "Unpacking")
            write_json(staging / "installed.json", {w.name: w.sha256 for w in pack.wheels})
            shutil.rmtree(self.target, ignore_errors=True)
            os.replace(staging, self.target)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        for path in files:
            path.unlink(missing_ok=True)

    def delete(self) -> None:
        try:
            if self.folder.exists():
                shutil.rmtree(self.folder)
        except OSError as exc:
            raise CleanFrameError("GPU acceleration could not be removed because it is in use. "
                                  "Wait for running jobs to finish and try again.",
                                  str(exc)) from exc


def activate() -> bool:
    """Prepare PyTorch for import; must run before torch is imported.

    Packaged builds keep PyTorch in a plain folder. An installed GPU runtime goes in front
    of it. Returns whether the GPU runtime is used.
    """
    if is_frozen():
        sys.path.append(str(bundled_torch_dir()))
    if os.environ.get("CLEANFRAME_NO_GPU_RUNTIME"):
        return False
    try:
        runtime = GpuRuntime()
        if not runtime.supported or not runtime.installed():
            return False
        sys.path.insert(0, str(runtime.target))
        log.info("Using GPU runtime %s", runtime.target)
        return True
    except Exception:
        log.exception("The GPU runtime could not be activated; using the CPU version")
        return False
