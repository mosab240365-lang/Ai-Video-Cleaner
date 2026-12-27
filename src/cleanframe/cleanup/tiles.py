"""Choosing which parts of the picture the AI engine works on."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

MIN_CROP = (240, 432)  # the networks were trained at this size, so give them that much context
MAX_SHRINK = 2.0       # split areas that would have to be reduced more than this


@dataclass(frozen=True)
class Tile:
    """``core`` is written back; ``view`` is what the networks see around it."""

    core: tuple[int, int, int, int]  # x0, y0, x1, y1
    view: tuple[int, int, int, int]


def _grow(low: int, high: int, pad: int, minimum: int, limit: int) -> tuple[int, int]:
    low, high = low - pad, high + pad
    missing = minimum - (high - low)
    if missing > 0:
        low, high = low - missing // 2, high + (missing + 1) // 2
    if low < 0:
        low, high = 0, high - low
    if high > limit:
        low, high = max(0, low - (high - limit)), limit
    return low, high


def _view(core, width, height) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = core
    pad = int(min(max(48, 0.5 * max(x1 - x0, y1 - y0)), 200))
    left, right = _grow(x0, x1, pad, MIN_CROP[1], width)
    top, bottom = _grow(y0, y1, pad, MIN_CROP[0], height)
    return left, top, right, bottom


def _touch(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def plan_tiles(union: np.ndarray, max_area: int) -> list[Tile]:
    """Cover all set pixels of ``union`` with tiles, separate areas separately."""
    height, width = union.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats((union > 0).astype(np.uint8))
    boxes = [(x, y, x + w, y + h) for x, y, w, h, _ in stats[1:count].tolist()]
    merged = True
    while merged:  # join areas whose surroundings overlap
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if _touch(_view(boxes[i], width, height), _view(boxes[j], width, height)):
                    a, b = boxes[i], boxes.pop(j)
                    boxes[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    merged = True
                    break
            if merged:
                break
    tiles = []
    for box in sorted(boxes):
        tiles += _split(box, width, height, max_area)
    return tiles


def _split(box, width, height, max_area) -> list[Tile]:
    view = _view(box, width, height)
    shrink = math.sqrt((view[2] - view[0]) * (view[3] - view[1]) / max_area)
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if shrink <= MAX_SHRINK or max(w, h) < 256:
        return [Tile(box, view)]
    if w >= h:
        middle = (x0 + x1) // 2
        halves = (x0, y0, middle, y1), (middle, y0, x1, y1)
    else:
        middle = (y0 + y1) // 2
        halves = (x0, y0, x1, middle), (x0, middle, x1, y1)
    return [t for half in halves for t in _split(half, width, height, max_area)]
