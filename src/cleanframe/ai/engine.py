"""Temporal AI inpainting: RAFT flow -> LAFC completion -> propagation -> FGT transformer."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..errors import HardwareLimitError, MissingModelError, ModelVerificationError
from .flow import complete_flows, compute_flows, dilate, laplace_fill, resize
from .hardware import AiPlan, is_out_of_memory
from .propagation import _sample, propagate

log = logging.getLogger(__name__)

SIZE_MULTIPLE = 8
MIN_SIDE = 128


@dataclass(frozen=True)
class ClipReport:
    """What happened to a clip, so that results can be described honestly."""

    propagated_fraction: float  # masked pixels recovered from other frames
    generated_fraction: float   # masked pixels synthesised by the transformer


def work_size(height: int, width: int, max_area: int) -> tuple[int, int]:
    """Largest network size with the crop's aspect ratio inside ``max_area`` (never upscaled
    beyond the minimum the networks accept)."""
    scale = min(1.0, math.sqrt(max_area / (height * width)))
    scale = max(scale, MIN_SIDE / min(height, width))

    def fit(v):
        return max(MIN_SIDE, int(round(v * scale / SIZE_MULTIPLE)) * SIZE_MULTIPLE)

    return fit(height), fit(width)


def _load_state(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ModelVerificationError(
            f"The model file {path.name} is damaged. Delete it in Settings > AI models and "
            "download it again.", repr(exc)) from exc


class FgtEngine:
    """Holds the three networks and runs them on clips of cropped frames."""

    def __init__(self, files: dict[str, Path], plan: AiPlan,
                 notify: Callable[[str], None] = lambda _msg: None):
        for path in files.values():
            if not Path(path).is_file():
                raise MissingModelError(
                    "The AI model is not installed. Open Settings > AI models and download it.",
                    str(path))
        from torchvision.models.optical_flow import raft_large

        from .fgt_network import FGT
        from .lafc_network import LAFC

        self.plan = plan
        self.notify = notify
        self.device = torch.device(plan.device)
        self.raft = raft_large(weights=None, progress=False)
        self.lafc, self.fgt = LAFC(), FGT()
        try:
            self.raft.load_state_dict(_load_state(files["raft"]))
            for net, key in ((self.lafc, "lafc"), (self.fgt, "fgt")):
                state = _load_state(files[key])["model_state_dict"]
                net.load_state_dict({k.removeprefix("net."): v for k, v in state.items()
                                     if not k.startswith("net.edgeDetector.")})
        except (RuntimeError, KeyError, TypeError) as exc:
            raise ModelVerificationError(
                "The AI model files do not match this version of CleanFrame AI. Delete the "
                "model in Settings > AI models and download it again.", repr(exc)) from exc
        for net in (self.raft, self.lafc, self.fgt):
            net.eval().requires_grad_(False)
        self._move(self.device)

    def _move(self, device: torch.device) -> None:
        self.device = device
        for net in (self.raft, self.lafc, self.fgt):
            net.to(device)

    def inpaint_clip(self, frames: Sequence[np.ndarray], masks: Sequence[np.ndarray],
                     checkpoint: Callable[[], None] = lambda: None,
                     progress: Callable[[float], None] = lambda _fraction: None,
                     ) -> tuple[list[np.ndarray], ClipReport]:
        """Fill ``masks`` (uint8, nonzero = remove) in equally sized BGR uint8 ``frames``.

        Pixels outside the masks are returned bit for bit unchanged. ``checkpoint`` is called
        often and may raise to abort; ``progress`` receives values from 0 to 1.
        """
        def stage(low: float, high: float, steps: int) -> Callable[[], None]:
            done = 0

            def tick():
                nonlocal done
                checkpoint()
                done += 1
                progress(low + (high - low) * min(1.0, done / max(1, steps)))
            return tick

        while True:
            try:
                with torch.inference_mode():
                    return self._run(frames, masks, stage)
            except (RuntimeError, MemoryError) as exc:
                if not is_out_of_memory(exc):
                    raise
                error = exc
            # Outside the except block, so the traceback no longer pins GPU tensors.
            self._degrade(error)

    def _degrade(self, error: BaseException) -> None:
        log.warning("Out of memory with %s: %s", self.plan, error)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        smaller = self.plan.smaller()
        if smaller is None and self.device.type == "cuda":
            smaller = replace(self.plan, device="cpu")
            self.notify("The graphics card does not have enough memory for this clip even at "
                        "the lowest AI resolution. Continuing on the CPU, which is slower.")
            self._move(torch.device("cpu"))
            torch.cuda.empty_cache()
        elif smaller is None:
            raise HardwareLimitError(
                "There is not enough memory to run the AI model on this clip. Close other "
                "programs, reduce the frames per chunk in Settings, or use Quick Cleanup.",
                str(error)) from error
        else:
            self.notify("Not enough memory. Retrying with a lower AI working resolution "
                        f"({smaller.describe()}).")
        self.plan = smaller

    # -- one clip -----------------------------------------------------------------

    def _run(self, frames, masks, stage):
        height, width = frames[0].shape[:2]
        video = torch.from_numpy(np.stack([f[:, :, ::-1] for f in frames]).copy())
        video = video.permute(0, 3, 1, 2).contiguous()
        holes = torch.from_numpy(np.stack([m > 0 for m in masks]).astype(np.uint8))[:, None]
        total = int(holes.sum())
        if total == 0:
            return [f.copy() for f in frames], ClipReport(0.0, 0.0)
        if len(frames) == 1:  # the networks need motion; a lone frame is a still clip
            out, report = self._run([frames[0]] * 2, [masks[0]] * 2, stage)
            return out[:1], report

        size = work_size(height, width, self.plan.max_area)
        flow_size = size
        if self.plan.fine_flow and size[0] * size[1] * 4 <= height * width * 1.5:
            flow_size = (size[0] * 2, size[1] * 2)

        count = len(frames)
        forward, backward = compute_flows(self.raft, video, flow_size, size, self.device,
                                          self.plan.flow_iterations, stage(0.0, 0.35, count))
        small_holes = (resize(holes.float(), size) > 0.01).float().to(self.device)
        # Flow is unreliable near the removed object, so distrust a margin around it too.
        margin = dilate(small_holes, max(3, round(min(size) * 0.03)))
        forward = complete_flows(self.lafc, forward, margin[:-1], stage(0.35, 0.5, count / 8))
        backward = complete_flows(self.lafc, backward, margin[1:], stage(0.5, 0.65, count / 8))

        filled, remaining = propagate(video, holes, forward, backward, self.device,
                                      stage(0.65, 0.7, count))
        left = int(remaining.sum())
        if left:
            generated = self._transform(filled, remaining, forward, size,
                                        stage(0.7, 1.0, count / self.plan.window_stride))
            generated = self._stabilise(generated, remaining, forward, backward, size)
            filled = self._paste(filled, remaining, generated)

        result = filled.permute(0, 2, 3, 1).numpy()[:, :, :, ::-1]
        output = []
        for original, mask, new in zip(frames, masks, result, strict=True):
            image = original.copy()
            image[mask > 0] = new[mask > 0]
            output.append(image)
        return output, ClipReport(1 - left / total, left / total)

    def _transform(self, filled, remaining, forward, size, checkpoint) -> torch.Tensor:
        """Run FGT in overlapping temporal windows; returns uint8 RGB [T,3,h,w]."""
        t = filled.shape[0]
        device = self.device
        small_holes = (resize(remaining.float(), size) > 0.01).float()
        video = torch.cat([resize(filled[i:i + 1].float(), size) for i in range(t)]) / 127.5 - 1
        flows = torch.cat((forward, forward[-1:]))
        # As in the original each clip is scaled by its largest motion, but bounded below so
        # that a static shot does not turn numerical noise into huge flow values.
        flows = flows / flows.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1.0)
        total = torch.zeros(t, 3, *size)
        count = torch.zeros(t, 1, 1, 1)
        stride = self.plan.window_stride
        for centre in range(0, t, stride):
            checkpoint()
            local = list(range(max(0, centre - stride), min(t, centre + stride + 1)))
            if not bool(small_holes[local].any()):
                continue
            refs = [i for i in range(0, t, self.plan.reference_step) if i not in local]
            refs = sorted(sorted(refs, key=lambda i: abs(i - centre))[:self.plan.max_references])
            idx = local + refs
            mask = small_holes[idx][None].to(device)
            clip = video[idx][None].to(device) * (1 - mask)
            out = self.fgt(clip, flows[idx][None], mask)[:len(local)].cpu()
            if not bool(torch.isfinite(out).all()):
                raise RuntimeError("The AI model produced invalid values (NaN or infinity).")
            total[local] += out
            count[local] += 1
        generated = total / count.clamp(min=1)
        generated = generated * small_holes + video * (1 - small_holes)
        return ((generated + 1) * 127.5).clamp(0, 255).round().to(torch.uint8)

    def _stabilise(self, generated, remaining, forward, backward, size,
                   strength: float = 0.8) -> torch.Tensor:
        """Carry generated texture along the motion so it does not flicker between frames."""
        device = self.device
        holes = (resize(remaining.float(), size) > 0.01)
        ys, xs = torch.meshgrid(torch.arange(size[0], device=device),
                                torch.arange(size[1], device=device), indexing="ij")
        base = torch.stack((xs, ys), -1).reshape(-1, 2).float()
        previous = generated[0].to(device).float()
        out = [generated[0]]
        for i in range(1, generated.shape[0]):
            current = generated[i].to(device).float()
            hole = holes[i, 0].to(device).reshape(-1)
            if bool(hole.any()):
                here = base[hole]
                delta = _sample(backward[i - 1], here, size)
                source = here + delta
                error = (delta + _sample(forward[i - 1], source, size)).norm(dim=1)
                inside = ((source >= 0).all(1) & (source[:, 0] <= size[1] - 1)
                          & (source[:, 1] <= size[0] - 1))
                weight = (strength * torch.exp(-error) * inside)[:, None]
                flat = current.flatten(1).t().clone()
                flat[hole] = flat[hole] * (1 - weight) + _sample(previous, source, size) * weight
                current = flat.t().view_as(current)
            previous = current
            out.append(current.round().clamp(0, 255).to(torch.uint8).cpu())
        return torch.stack(out)

    def _paste(self, filled, remaining, generated) -> torch.Tensor:
        """Upscale generated pixels into the full-resolution holes with matched borders."""
        out = filled.clone()
        height, width = filled.shape[-2:]
        for i in range(filled.shape[0]):
            hole = remaining[i:i + 1].to(self.device).float()
            if not bool(hole.any()):
                continue
            image = filled[i:i + 1].to(self.device).float()
            new = F.interpolate(generated[i:i + 1].to(self.device).float(), (height, width),
                                mode="bicubic", align_corners=False)
            ring = dilate(hole, 3) * (1 - hole)
            offset = laplace_fill(((image - new) * ring).clamp(-50, 50), 1 - ring)
            image = torch.where(hole > 0, new + offset, image)
            out[i] = image[0].round().clamp(0, 255).to(torch.uint8).cpu()
        return out

    def close(self) -> None:
        self.raft = self.lafc = self.fgt = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
