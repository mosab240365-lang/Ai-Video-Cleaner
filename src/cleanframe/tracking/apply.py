"""Writing tracking results into a region's keyframes."""

from __future__ import annotations

from ..masks.region import Pose, Region
from .tracker import TrackStep


def store_step(region: Region, origin: Pose, start: int, step: TrackStep) -> None:
    """Record a tracked position. ``origin`` is the region's pose at frame ``start``."""
    anchor = region.anchor or (region.width / 2, region.height / 2)
    if start not in region.poses:
        region.poses[start] = origin
    region.poses[step.frame] = Pose.from_matrix(
        step.matrix @ origin.matrix(anchor), anchor, manual=False)
