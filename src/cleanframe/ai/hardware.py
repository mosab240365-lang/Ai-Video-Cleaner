"""Hardware detection and memory-aware planning for the AI engine."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, replace

import psutil

from ..errors import HardwareLimitError

log = logging.getLogger(__name__)

GIB = 1024 ** 3


@dataclass(frozen=True)
class AiPlan:
    """Everything that decides how much memory a clip needs."""

    device: str
    max_area: int            # pixels per frame seen by the networks
    window_stride: int = 5   # the transformer sees 2 * stride + 1 neighbouring frames
    max_references: int = 8  # plus this many distant ones
    reference_step: int = 10
    flow_iterations: int = 20
    fine_flow: bool = False

    def smaller(self) -> AiPlan | None:
        """The next cheaper plan, or None if this is already the cheapest."""
        areas = [a for a in AREAS.values() if a < self.max_area]
        if areas:
            return replace(self, max_area=max(areas), fine_flow=False)
        if self.window_stride > 3:
            return replace(self, window_stride=3, max_references=4, fine_flow=False)
        return None

    def describe(self) -> str:
        name = next((k for k, v in AREAS.items() if v == self.max_area), "custom")
        return f"{name}, {2 * self.window_stride + 1} frames at a time"


# Working areas of the networks. "standard" is the resolution FGT was trained at.
AREAS = {
    "low": 176 * 320,
    "standard": 240 * 432,
    "high": 336 * 600,
    "maximum": 480 * 864,
}
# Fitted to measured peaks of the whole process, see docs/AI_MODEL.md.
WEIGHTS_BYTES = 190 * 2 ** 20
NETWORK_BYTES_PER_PIXEL = 5400
FULL_RES_BYTES = 300 * 2 ** 20   # full-resolution tracing and blending
SAFETY = 1.4                     # allocator fragmentation
CUDA_CONTEXT_BYTES = 400 * 2 ** 20


@dataclass(frozen=True)
class HardwareInfo:
    torch_version: str
    cuda_build: str          # CUDA version PyTorch was built for, "" for CPU builds
    cuda_available: bool
    gpu_name: str
    vram_total: int
    vram_free: int
    ram_total: int
    ram_available: int
    cpu_threads: int
    problem: str = ""        # why a GPU cannot be used, if known

    def to_dict(self) -> dict:
        return asdict(self)


def is_out_of_memory(exc: BaseException) -> bool:
    import torch

    if isinstance(exc, (torch.OutOfMemoryError, MemoryError)):
        return True
    text = str(exc).lower()
    return isinstance(exc, RuntimeError) and (
        "out of memory" in text or "not enough memory" in text
        or "can't allocate memory" in text or "cannot allocate memory" in text)


def detect() -> HardwareInfo:
    import torch

    memory = psutil.virtual_memory()
    available, name, total, free, problem = False, "", 0, 0, ""
    if torch.version.cuda:
        try:
            available = torch.cuda.is_available()
            if available:
                name = torch.cuda.get_device_name(0)
                free, total = torch.cuda.mem_get_info(0)
                # A driver can load and still not be able to run this build's kernels.
                torch.ones(8, device="cuda").sum().item()
            else:
                problem = "No CUDA-capable NVIDIA GPU or driver was found."
        except Exception as exc:
            log.warning("CUDA check failed", exc_info=True)
            available, problem = False, f"The GPU could not be used: {exc}"
    else:
        problem = "GPU acceleration is not installed (CPU version of PyTorch)."
    return HardwareInfo(torch.__version__, torch.version.cuda or "", available, name, total,
                        free, memory.total, memory.available, psutil.cpu_count() or 1, problem)


def required_memory(area: int, fine_flow: bool = False) -> int:
    """Estimated peak bytes on the compute device for a working area."""
    networks = NETWORK_BYTES_PER_PIXEL * area
    if fine_flow:  # RAFT's correlation volume grows with the square of its input size
        pixels = 4 * area
        correlation = (pixels // 64) ** 2 * 4 * 4 / 3
        networks = max(networks, 1.45 * correlation + 220 * pixels)
    return int((WEIGHTS_BYTES + FULL_RES_BYTES + networks) * SAFETY)


def make_plan(info: HardwareInfo, device: str = "auto", quality: str = "auto") -> AiPlan:
    """Choose device and working resolution. Raises if the user's explicit choice cannot fit."""
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError(f"unknown device {device!r}")
    if device == "cuda" and not info.cuda_available:
        raise HardwareLimitError(
            "GPU processing was selected, but no usable NVIDIA GPU is available. Choose "
            "Automatic or CPU in Settings.", info.problem)
    use_gpu = info.cuda_available and device != "cpu"
    if use_gpu:
        budget = info.vram_free - CUDA_CONTEXT_BYTES
        if device == "auto" and budget < required_memory(AREAS["low"]):
            log.warning("Only %.1f GiB VRAM free; using the CPU", info.vram_free / GIB)
            use_gpu = False
    if not use_gpu:
        budget = int(info.ram_available * 0.6)
    if quality == "auto":
        # The CPU could hold more, but a larger area would be needlessly slow there.
        limit = AREAS["maximum"] if use_gpu else AREAS["standard"]
        fitting = [a for a in AREAS.values() if a <= limit and required_memory(a) <= budget]
        area = max(fitting, default=AREAS["low"])
    else:
        area = AREAS[quality]
        if required_memory(area) > budget:
            kind = "graphics memory" if use_gpu else "memory"
            raise HardwareLimitError(
                f'The AI resolution "{quality}" needs about {required_memory(area) / GIB:.1f} GB '
                f"of free {kind}, but only {max(budget, 0) / GIB:.1f} GB is available. Choose "
                "Automatic or a lower AI resolution in Settings.")
    fine_flow = use_gpu and required_memory(area, True) <= budget
    return AiPlan("cuda" if use_gpu else "cpu", area, fine_flow=fine_flow,
                  flow_iterations=20 if use_gpu else 12)
