"""Quick Cleanup: single-frame inpainting with OpenCV."""

from __future__ import annotations

import cv2
import numpy as np

METHODS = {"telea": cv2.INPAINT_TELEA, "navier_stokes": cv2.INPAINT_NS}


def quick_inpaint(image: np.ndarray, mask: np.ndarray, method: str = "telea",
                  radius: int = 4) -> np.ndarray:
    """Return ``image`` with masked pixels filled from their surroundings.

    Only the neighbourhood of each separate masked area is processed, and unmasked
    pixels are returned unchanged.
    """
    if image.shape[:2] != mask.shape:
        raise ValueError("image and mask sizes differ")
    out = image.copy()
    binary = (mask > 0).astype(np.uint8)
    margin = 4 * radius + 8
    joined = cv2.dilate(binary, np.ones((margin, margin), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    height, width = mask.shape
    for x, y, w, h, _area in stats[1:count]:
        x0, y0 = max(0, x - margin), max(0, y - margin)
        x1, y1 = min(width, x + w + margin), min(height, y + h + margin)
        window = binary[y0:y1, x0:x1]
        filled = cv2.inpaint(image[y0:y1, x0:x1], window, radius, METHODS[method])
        part = out[y0:y1, x0:x1]
        part[window > 0] = filled[window > 0]
    return out
