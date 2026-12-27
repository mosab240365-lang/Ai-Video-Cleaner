"""Turning regions into the final per-frame mask."""

from __future__ import annotations

import cv2
import numpy as np

from .region import Region


def text_strokes(image: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Within ``area``, find high-contrast strokes such as burned-in captions.

    Masking only the strokes keeps the real picture between letters, which gives a
    far better result than masking the whole caption box. Returns an empty mask when
    nothing in the area looks like text (for example between two captions).
    """
    out = np.zeros(area.shape, np.uint8)
    x, y, w, h = cv2.boundingRect(area)
    if w == 0 or h == 0:
        return out
    crop, inside = image[y:y + h, x:x + w], area[y:y + h, x:x + w] > 0
    # Strokes are thin compared with the picture; larger bright areas are background.
    size = max(9, int(round(image.shape[0] / 36)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    light, dark = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    for channel in cv2.split(crop):
        light = np.maximum(light, cv2.morphologyEx(channel, cv2.MORPH_TOPHAT, kernel))
        dark = np.maximum(dark, cv2.morphologyEx(channel, cv2.MORPH_BLACKHAT, kernel))
    best = None
    for response, opposite in ((light, dark), (dark, light)):
        values = response[inside]
        threshold, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_OTSU)
        strokes = ((response > max(threshold, 55)) & inside).astype(np.uint8)
        score = float(response[strokes > 0].sum())
        if best is None or score > best[0]:
            best = (score, strokes, opposite)
    _, strokes, opposite = best
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= max(6, size)
    strokes = keep[labels].astype(np.uint8)
    if strokes.sum() < 0.004 * inside.sum():
        return out
    # Captions often have an outline or shadow of the opposite brightness around the letters.
    outline = max(2, int(round(image.shape[0] / 90)))
    near = cv2.dilate(strokes, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * outline + 1, 2 * outline + 1)))
    strokes |= ((opposite > 25) & (near > 0)).astype(np.uint8)
    # Cover antialiasing and compression halos.
    reach = max(2, int(round(image.shape[0] / 240)))
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    strokes = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    strokes = cv2.dilate(strokes, grow)
    # Pinholes inside letters still show outline or halo and would smear into the result.
    holes, labels, stats, _ = cv2.connectedComponentsWithStats(1 - strokes, connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] < size * size
    small[0] = False
    strokes[small[labels]] = 1
    out[y:y + h, x:x + w] = np.where((strokes > 0) & inside, 255, 0)
    return out


def combined_mask(regions: list[Region], frame_index: int, image: np.ndarray) -> np.ndarray:
    """Union of all active regions at a frame, refined against the picture if requested."""
    total = np.zeros(image.shape[:2], np.uint8)
    for region in regions:
        if not region.active(frame_index):
            continue
        mask = region.mask_at(frame_index)
        if region.refine == "text":
            mask = text_strokes(image, mask)
        total |= mask
    return total
