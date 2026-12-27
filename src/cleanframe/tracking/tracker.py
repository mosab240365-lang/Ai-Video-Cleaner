"""Tracking a region through a video with sparse optical flow.

The tracker never guesses. It measures how trustworthy each step is and stops with
a reason when the region can no longer be followed, so that the user can correct it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from ..video.probe import VideoInfo
from ..video.reader import FrameReader

LK = {"winSize": (21, 21), "maxLevel": 4,
      "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)}
MIN_POINTS = 6
MIN_CONFIDENCE = 0.35
BACKWARD_CHUNK = 32


@dataclass(frozen=True)
class TrackStep:
    frame: int
    matrix: np.ndarray  # 3x3, from the start frame to this frame
    confidence: float   # 0..1


@dataclass(frozen=True)
class TrackResult:
    last_frame: int
    completed: bool
    reason: str = ""


class TrackingLost(Exception):
    pass


class RegionTracker:
    """Follows the content under a mask from one frame to the next."""

    def __init__(self, image: np.ndarray, mask: np.ndarray):
        # Work at a moderate size: faster, and less sensitive to noise.
        self.scale = min(1.0, 960 / max(image.shape[:2]))
        self.gray = self._prepare(image)
        self.mask = cv2.resize(mask, self.gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
        self.start_gray, self.start_mask = self.gray, self.mask
        self.total = np.eye(3)
        self.points = self._detect(self.gray, self.mask)
        if len(self.points) < MIN_POINTS:
            raise TrackingLost(
                "This region has too little detail to follow. Enlarge the region or set its "
                "position by hand with keyframes.")

    def _prepare(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self.scale < 1:
            gray = cv2.resize(gray, None, fx=self.scale, fy=self.scale,
                              interpolation=cv2.INTER_AREA)
        return gray

    @staticmethod
    def _detect(gray, mask):
        points = cv2.goodFeaturesToTrack(gray, 300, 0.01, 4, mask=mask, blockSize=5)
        return np.empty((0, 2), np.float32) if points is None else points.reshape(-1, 2)

    def _similarity(self, gray) -> float:
        """Correlation between the region now and at the start, for drift detection."""
        x, y, w, h = cv2.boundingRect(self.start_mask)
        inverse = self.total[:2]
        aligned = cv2.warpAffine(gray, inverse, gray.shape[::-1],
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        inside = self.start_mask[y:y + h, x:x + w] > 0
        a = self.start_gray[y:y + h, x:x + w][inside].astype(np.float32)
        b = aligned[y:y + h, x:x + w][inside].astype(np.float32)
        a, b = a - a.mean(), b - b.mean()
        norm = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(a @ b) / norm if norm > 1e-3 else 0.0

    def step(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        """Advance to ``image``. Returns the start-to-here matrix and a confidence."""
        gray = self._prepare(image)
        old = self.points.reshape(-1, 1, 2)
        new, ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, old, None, **LK)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, new, None, **LK)
        error = np.linalg.norm((back - old).reshape(-1, 2), axis=1)
        good = (ok.ravel() == 1) & (ok_back.ravel() == 1) & (error < 1.0)
        if good.sum() < MIN_POINTS:
            raise TrackingLost("The region was covered, left the picture or changed too much.")
        source, target = self.points[good], new.reshape(-1, 2)[good]
        matrix, inliers = cv2.estimateAffinePartial2D(
            source, target, method=cv2.RANSAC, ransacReprojThreshold=2.0, confidence=0.995)
        if matrix is None or inliers.sum() < MIN_POINTS:
            raise TrackingLost("The movement of the region could not be determined.")
        support = float(inliers.sum()) / len(self.points)
        scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
        if not 0.7 < scale < 1.4:
            raise TrackingLost("The region changed size abruptly, perhaps at a scene cut.")
        self.total = np.vstack([matrix, [0, 0, 1]]) @ self.total
        self.gray = gray
        self.mask = cv2.warpAffine(self.start_mask, self.total[:2], gray.shape[::-1],
                                   flags=cv2.INTER_NEAREST)
        if cv2.countNonZero(self.mask) < 0.25 * cv2.countNonZero(self.start_mask) * scale ** 2:
            raise TrackingLost("The region has left the picture.")
        likeness = max(0.0, self._similarity(gray))
        confidence = min(1.0, 0.5 * support + 0.5 * likeness)
        if confidence < MIN_CONFIDENCE or likeness < 0.2:
            raise TrackingLost("The region no longer looks like it did where tracking started.")
        self.points = target[inliers.ravel() == 1]
        if len(self.points) < 60:  # replace points lost along the way
            fresh = self._detect(gray, self.mask)
            if len(fresh):
                distance = np.linalg.norm(fresh[:, None] - self.points[None], axis=2).min(1)
                self.points = np.concatenate([self.points, fresh[distance > 4]])
        to_work = np.diag([self.scale, self.scale, 1.0])
        return np.linalg.inv(to_work) @ self.total @ to_work, confidence


def _frames(info: VideoInfo, start: int, stop: int) -> Iterator[tuple[int, np.ndarray]]:
    """Frames after ``start`` up to and including ``stop``, in either direction."""
    if stop > start:
        with FrameReader(info, start + 1, stop + 1) as reader:
            yield from enumerate(reader, start + 1)
        return
    high = start
    while high > stop:  # decode backwards in small forward chunks
        low = max(stop, high - BACKWARD_CHUNK)
        with FrameReader(info, low, high) as reader:
            chunk = list(reader)
        for i in range(len(chunk) - 1, -1, -1):
            yield low + i, chunk[i]
        high = low


def track_region(info: VideoInfo, mask: np.ndarray, start: int, stop: int,
                 on_step: Callable[[TrackStep], None],
                 checkpoint: Callable[[], None] = lambda: None) -> TrackResult:
    """Track ``mask`` drawn at frame ``start`` until frame ``stop`` (which may be earlier)."""
    if not mask.any():
        return TrackResult(start, False, "The region is empty at this frame. Draw it first.")
    with FrameReader(info, start, start + 1) as reader:
        first = reader.read()
    if first is None:
        return TrackResult(start, False, "The starting frame could not be read.")
    last = start
    try:
        tracker = RegionTracker(first, mask)
        for index, image in _frames(info, start, stop):
            checkpoint()
            matrix, confidence = tracker.step(image)
            on_step(TrackStep(index, matrix, confidence))
            last = index
    except TrackingLost as exc:
        return TrackResult(last, False, str(exc))
    return TrackResult(last, True)
