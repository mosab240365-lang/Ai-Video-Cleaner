"""Optical flow (RAFT) and flow completion inside masked regions (LAFC)."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from .lafc_network import FLOW_INTERVAL, NUM_FLOWS

Checkpoint = Callable[[], None]


def resize(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if tuple(x.shape[-2:]) == tuple(size):
        return x
    shrinking = size[0] < x.shape[-2]
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=shrinking)


def resize_flow(flow: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    h, w = flow.shape[-2:]
    if (h, w) == tuple(size):
        return flow
    scale = flow.new_tensor([size[1] / w, size[0] / h]).view(1, 2, 1, 1)
    return resize(flow, size) * scale


def dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Binary dilation of a [N,1,H,W] float mask by a (2r+1) square."""
    if radius <= 0:
        return mask
    mask = F.max_pool2d(mask, (2 * radius + 1, 1), 1, (radius, 0))
    return F.max_pool2d(mask, (1, 2 * radius + 1), 1, (0, radius))


def laplace_fill(x: torch.Tensor, hole: torch.Tensor, iterations: int = 24) -> torch.Tensor:
    """Fill ``hole`` (1 = unknown) with a smooth membrane, solved coarse to fine."""
    known = 1 - hole
    h, w = x.shape[-2:]
    if min(h, w) <= 4:
        weight = known.sum(dim=(-2, -1), keepdim=True)
        mean = (x * known).sum(dim=(-2, -1), keepdim=True) / weight.clamp(min=1e-6)
        return x * known + mean * hole
    weight = F.avg_pool2d(known, 2, ceil_mode=True, count_include_pad=False)
    coarse = F.avg_pool2d(x * known, 2, ceil_mode=True, count_include_pad=False)
    coarse = coarse / weight.clamp(min=1e-6)
    coarse_hole = (weight < 1e-6).to(x.dtype)
    if bool(coarse_hole.any()):
        coarse = laplace_fill(coarse * (1 - coarse_hole), coarse_hole, iterations)
    x = x * known + F.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=False) * hole
    for _ in range(iterations):
        p = F.pad(x, (1, 1, 1, 1), mode="replicate")
        avg = (p[..., :-2, 1:-1] + p[..., 2:, 1:-1] + p[..., 1:-1, :-2] + p[..., 1:-1, 2:]) / 4
        x = x * known + avg * hole
    return x


def compute_flows(raft, frames: torch.Tensor, flow_size: tuple[int, int],
                  work_size: tuple[int, int], device: torch.device, iterations: int,
                  checkpoint: Checkpoint) -> tuple[torch.Tensor, torch.Tensor]:
    """Flows between neighbours of uint8 RGB ``frames`` [T,3,H,W], returned at ``work_size``.

    Returns (forward t->t+1, backward t+1->t), each [T-1,2,h,w] on ``device``.
    """
    def load(i):
        x = frames[i:i + 1].to(device).float() / 127.5 - 1
        return resize(x, flow_size)

    forward, backward = [], []
    previous = load(0)
    for i in range(frames.shape[0] - 1):
        checkpoint()
        current = load(i + 1)
        forward.append(resize_flow(
            raft(previous, current, num_flow_updates=iterations)[-1], work_size))
        backward.append(resize_flow(
            raft(current, previous, num_flow_updates=iterations)[-1], work_size))
        previous = current
    return torch.cat(forward), torch.cat(backward)


def _reflect(i: int, n: int) -> int:
    if n == 1:
        return 0
    period = 2 * (n - 1)
    i = abs(i) % period
    return period - i if i >= n else i


def complete_flows(lafc, flows: torch.Tensor, holes: torch.Tensor,
                   checkpoint: Checkpoint) -> torch.Tensor:
    """Replace flow vectors under ``holes`` [N,1,h,w] by what the background motion should be."""
    n = flows.shape[0]
    filled = laplace_fill(flows * (1 - holes), holes)
    out = []
    half = NUM_FLOWS // 2
    for i in range(n):
        if i % 8 == 0:
            checkpoint()
        if not bool(holes[i].any()):
            out.append(flows[i:i + 1])
            continue
        idx = [_reflect(i + FLOW_INTERVAL * k, n) for k in range(-half, half + 1)]
        prediction = lafc(filled[idx].transpose(0, 1)[None], holes[idx].transpose(0, 1)[None])
        out.append(prediction * holes[i:i + 1] + flows[i:i + 1] * (1 - holes[i:i + 1]))
    return torch.cat(out)
