"""Fill masked pixels with real background seen in other frames.

Every unknown pixel is followed along the completed optical flow, forwards and
backwards in time, until it reaches a frame in which that piece of background is
visible. Colour is sampled once, straight from that frame, so detail is not
blurred by repeated warping.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .flow import Checkpoint, dilate, laplace_fill


def _sample(image: torch.Tensor, xy: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bilinear lookup of [C,h,w] at [N,2] pixel positions given in a frame of ``size``."""
    grid = torch.stack(((xy[:, 0] * 2 + 1) / size[1] - 1, (xy[:, 1] * 2 + 1) / size[0] - 1), -1)
    out = F.grid_sample(image[None], grid[None, None], mode="bilinear",
                        padding_mode="border", align_corners=False)
    return out[0, :, 0].t()


@dataclass
class Trace:
    found: torch.Tensor   # [N] bool
    color: torch.Tensor   # [N,3] in 0..1
    steps: torch.Tensor   # [N] frames travelled


def _trace(start: torch.Tensor, t: int, step: int, frames, holes, flow_out, flow_back,
           size, threshold: float, want_color: bool, checkpoint: Checkpoint) -> Trace:
    n, device = start.shape[0], start.device
    found = torch.zeros(n, dtype=torch.bool, device=device)
    color = torch.zeros(n, 3, device=device)
    steps = torch.zeros(n, device=device)
    active = torch.arange(n, device=device)
    pos = start
    height, width = size
    fh, fw = flow_out.shape[-2:]
    to_px = pos.new_tensor([width / fw, height / fh])
    s, travelled = t, 0
    while active.numel() and 0 <= s + step < holes.shape[0]:
        if travelled % 16 == 0:
            checkpoint()
        # flow_out[k]/flow_back[k] connect frames k and k+1
        k = s if step > 0 else s - 1
        delta = _sample(flow_out[k], pos, size)
        nxt = pos + delta * to_px
        ret = _sample(flow_back[k], nxt, size)
        error = (delta + ret).norm(dim=1)
        inside = ((nxt[:, 0] >= 0) & (nxt[:, 0] <= width - 1)
                  & (nxt[:, 1] >= 0) & (nxt[:, 1] <= height - 1))
        ok = inside & (error < threshold)
        active, pos = active[ok], nxt[ok]
        s += step
        travelled += 1
        if not active.numel():
            break
        visible = _sample(holes[s].to(device).float(), pos, size)[:, 0] < 0.01
        if bool(visible.any()):
            hit = active[visible]
            found[hit] = True
            steps[hit] = travelled
            if want_color:
                color[hit] = _sample(frames[s].to(device).float() / 255, pos[visible], size)
            active, pos = active[~visible], pos[~visible]
    return Trace(found, color, steps)


def _points(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    y, x = torch.nonzero(mask, as_tuple=True)
    return y, x, torch.stack((x, y), -1).float()


def propagate(frames: torch.Tensor, holes: torch.Tensor, forward: torch.Tensor,
              backward: torch.Tensor, device: torch.device, checkpoint: Checkpoint,
              threshold: float = 1.5) -> tuple[torch.Tensor, torch.Tensor]:
    """Fill what can be filled from other frames.

    frames: uint8 RGB [T,3,H,W]; holes: uint8 [T,1,H,W] (1 = unknown), both on the CPU.
    forward/backward: completed flows at working resolution on ``device``.
    Returns (frames, remaining holes) as new CPU tensors.
    """
    out, remaining = frames.clone(), holes.clone()
    total, _, height, width = frames.shape
    size = (height, width)
    small = tuple(forward.shape[-2:])
    small_holes = F.interpolate(holes.float(), size=small, mode="area")
    small_holes = (small_holes > 0).to(torch.uint8)

    for t in range(total):
        checkpoint()
        if not bool(holes[t].any()):
            continue
        # A cheap pass at flow resolution finds which parts are ever visible, so that
        # static regions do not cost a full-resolution search through every frame.
        coarse = small_holes[t, 0].to(device) > 0
        y, x, start = _points(coarse)
        reachable = torch.zeros(small, device=device)
        for step, out_flow, back_flow in ((1, forward, backward), (-1, backward, forward)):
            trace = _trace(start, t, step, None, small_holes, out_flow, back_flow, small,
                           threshold, False, checkpoint)
            reachable[y[trace.found], x[trace.found]] = 1
        if not bool(reachable.any()):
            continue
        reachable = F.interpolate(dilate(reachable[None, None], 1), size=size)[0, 0] > 0

        hole = holes[t, 0].to(device) > 0
        ring = (dilate(hole[None, None].float(), 3)[0, 0] > 0) & ~hole
        y, x, start = _points((hole | ring) & (reachable | ring))
        a = _trace(start, t, 1, frames, holes, forward, backward, size, threshold, True,
                   checkpoint)
        b = _trace(start, t, -1, frames, holes, backward, forward, size, threshold, True,
                   checkpoint)
        found = a.found | b.found
        # Prefer the nearer source; blend only where both are about equally far away.
        weight = torch.sigmoid((b.steps - a.steps) / 1.5)
        weight = torch.where(a.found & b.found, weight, a.found.float())[:, None]
        color = a.color * weight + b.color * (1 - weight)

        image = frames[t].to(device).float() / 255
        fill = torch.zeros_like(image)
        got = torch.zeros(size, dtype=torch.bool, device=device)
        fill[:, y[found], x[found]] = color[found].t()
        got[y[found], x[found]] = True
        filled = got & hole
        # Match brightness at the border: spread the seam difference smoothly inwards.
        seam = got & ring
        offset = laplace_fill(((image - fill) * seam).clamp(-0.2, 0.2)[None],
                              (~seam)[None, None].float())[0]
        result = torch.where(filled, (fill + offset).clamp(0, 1), image)
        out[t] = (result * 255).round().to(torch.uint8).cpu()
        remaining[t, 0] = (hole & ~filled).to(torch.uint8).cpu()
    return out, remaining
