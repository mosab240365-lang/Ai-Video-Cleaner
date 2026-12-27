"""Cleanup regions: editable masks that can change shape and move over time."""

from __future__ import annotations

import base64
import bisect
import math
import uuid
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..errors import ProjectError

REFINE_MODES = ("area", "text")


@dataclass(frozen=True)
class Pose:
    """Placement of a region relative to where its mask was drawn."""

    dx: float = 0.0
    dy: float = 0.0
    scale: float = 1.0
    angle: float = 0.0  # radians
    manual: bool = True

    def matrix(self, anchor: tuple[float, float]) -> np.ndarray:
        c, s = math.cos(self.angle) * self.scale, math.sin(self.angle) * self.scale
        ax, ay = anchor
        return np.array([[c, -s, ax + self.dx - c * ax + s * ay],
                         [s, c, ay + self.dy - s * ax - c * ay],
                         [0, 0, 1]], np.float64)

    @staticmethod
    def from_matrix(m: np.ndarray, anchor: tuple[float, float], manual: bool) -> Pose:
        ax, ay = anchor
        x, y, _ = m @ np.array([ax, ay, 1.0])
        return Pose(float(x - ax), float(y - ay), float(math.hypot(m[0, 0], m[1, 0])),
                    float(math.atan2(m[1, 0], m[0, 0])), manual)


def _lerp(a: Pose, b: Pose, t: float) -> Pose:
    turn = (b.angle - a.angle + math.pi) % (2 * math.pi) - math.pi
    return Pose(a.dx + (b.dx - a.dx) * t, a.dy + (b.dy - a.dy) * t,
                a.scale + (b.scale - a.scale) * t, a.angle + turn * t, a.manual and b.manual)


@dataclass
class MaskBitmap:
    """A binary mask stored as its bounding box to keep projects small."""

    x: int
    y: int
    bitmap: np.ndarray  # uint8, 0 or 255; may be 0x0

    @classmethod
    def from_full(cls, mask: np.ndarray) -> MaskBitmap:
        x, y, w, h = cv2.boundingRect((mask > 0).astype(np.uint8))
        crop = np.where(mask[y:y + h, x:x + w] > 0, 255, 0).astype(np.uint8)
        return cls(x, y, crop)

    def to_full(self, width: int, height: int) -> np.ndarray:
        full = np.zeros((height, width), np.uint8)
        h, w = self.bitmap.shape
        if w and h:
            part = full[self.y:self.y + h, self.x:self.x + w]
            part[:] = self.bitmap[:part.shape[0], :part.shape[1]]
        return full

    @property
    def empty(self) -> bool:
        return self.bitmap.size == 0

    def to_dict(self) -> dict:
        data = ""
        if not self.empty:
            data = base64.b64encode(cv2.imencode(".png", self.bitmap)[1].tobytes()).decode("ascii")
        return {"x": self.x, "y": self.y, "png": data}

    @classmethod
    def from_dict(cls, data: dict) -> MaskBitmap:
        if not data["png"]:
            return cls(0, 0, np.zeros((0, 0), np.uint8))
        raw = np.frombuffer(base64.b64decode(data["png"]), np.uint8)
        bitmap = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
        if bitmap is None:
            raise ProjectError("A saved mask is damaged and could not be read.")
        return cls(int(data["x"]), int(data["y"]), np.where(bitmap > 127, 255, 0).astype(np.uint8))


@dataclass
class Region:
    """One thing to remove.

    ``masks`` holds the drawn shape from given frames on; ``poses`` moves it over
    time. A frame without its own entry uses the nearest earlier mask and an
    interpolated pose.
    """

    name: str
    width: int
    height: int
    masks: dict[int, MaskBitmap] = field(default_factory=dict)
    poses: dict[int, Pose] = field(default_factory=dict)
    first_frame: int = 0
    last_frame: int | None = None  # inclusive; None means until the end
    refine: str = "area"
    grow: int = 2
    enabled: bool = True
    anchor: tuple[float, float] | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    # -- lookup ---------------------------------------------------------------

    def active(self, frame: int) -> bool:
        return (self.enabled and bool(self.masks) and frame >= self.first_frame
                and (self.last_frame is None or frame <= self.last_frame))

    def mask_key(self, frame: int) -> int | None:
        """Frame whose drawn mask governs ``frame``."""
        keys = sorted(self.masks)
        if not keys:
            return None
        return keys[max(0, bisect.bisect_right(keys, frame) - 1)]

    def pose_at(self, frame: int) -> Pose:
        if not self.poses:
            return Pose()
        if frame in self.poses:
            return self.poses[frame]
        keys = sorted(self.poses)
        i = bisect.bisect_right(keys, frame)
        if i == 0:
            return self.poses[keys[0]]
        if i == len(keys):
            return self.poses[keys[-1]]
        a, b = keys[i - 1], keys[i]
        return _lerp(self.poses[a], self.poses[b], (frame - a) / (b - a))

    def transform(self, source: int, target: int) -> np.ndarray:
        """3x3 matrix taking pixel positions at frame ``source`` to frame ``target``."""
        anchor = self.anchor or (self.width / 2, self.height / 2)
        return (self.pose_at(target).matrix(anchor)
                @ np.linalg.inv(self.pose_at(source).matrix(anchor)))

    def mask_at(self, frame: int, ignore_range: bool = False, grown: bool = True) -> np.ndarray:
        """Full-size uint8 mask (0/255) for ``frame``."""
        key = self.mask_key(frame)
        if key is None or not (ignore_range or self.active(frame)):
            return np.zeros((self.height, self.width), np.uint8)
        mask = self.masks[key].to_full(self.width, self.height)
        matrix = self.transform(key, frame)
        if not np.allclose(matrix, np.eye(3), atol=1e-6):
            mask = cv2.warpAffine(mask, matrix[:2], (self.width, self.height),
                                  flags=cv2.INTER_LINEAR)
            mask = np.where(mask > 96, 255, 0).astype(np.uint8)
        if grown and self.grow > 0:
            size = 2 * self.grow + 1
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        return mask

    # -- editing --------------------------------------------------------------

    def set_mask(self, frame: int, full: np.ndarray) -> None:
        """Store a drawn full-size mask as the shape from ``frame`` on."""
        self.masks[frame] = MaskBitmap.from_full(full)
        if self.anchor is None and not self.masks[frame].empty:
            m = self.masks[frame]
            h, w = m.bitmap.shape
            self.anchor = (m.x + w / 2, m.y + h / 2)

    def edit_mask(self, frame: int, stamp: np.ndarray, erase: bool) -> None:
        """Add or remove ``stamp`` (drawn as seen at ``frame``) in the governing mask."""
        key = self.mask_key(frame)
        if key is None:
            if not erase:
                self.set_mask(frame, stamp)
            return
        matrix = self.transform(frame, key)
        if not np.allclose(matrix, np.eye(3), atol=1e-6):
            stamp = cv2.warpAffine(stamp, matrix[:2], (self.width, self.height))
        full = self.masks[key].to_full(self.width, self.height)
        full[stamp > 96] = 0 if erase else 255
        self.set_mask(key, full)

    def add_mask_key(self, frame: int) -> None:
        """Freeze the current shape at ``frame`` so later edits apply only from here on."""
        if frame not in self.masks and self.masks:
            self.set_mask(frame, self.mask_at(frame, ignore_range=True, grown=False))

    def set_pose(self, frame: int, pose: Pose) -> None:
        self.poses[frame] = pose

    def move(self, frame: int, dx: float, dy: float) -> None:
        """Shift the region. Static regions move as a whole, animated ones get a keyframe."""
        p = self.pose_at(frame)
        moved = Pose(p.dx + dx, p.dy + dy, p.scale, p.angle, True)
        if len(self.poses) == 0:
            key = self.mask_key(frame)
            if key is None:
                return
            if len(self.masks) == 1:
                full = self.masks[key].to_full(self.width, self.height)
                shift = np.float32([[1, 0, dx], [0, 1, dy]])
                full = cv2.warpAffine(full, shift, (self.width, self.height))
                self.anchor = None
                self.set_mask(key, full)
                return
            self.poses[key] = Pose()
        self.poses[frame] = moved

    def clear_tracking(self, start: int | None = None, stop: int | None = None) -> None:
        """Drop automatically tracked poses in [start, stop]; manual keyframes stay."""
        self.poses = {k: p for k, p in self.poses.items() if p.manual
                      or (start is not None and k < start) or (stop is not None and k > stop)}

    # -- storage --------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "id": self.id, "name": self.name, "width": self.width, "height": self.height,
            "first_frame": self.first_frame, "last_frame": self.last_frame,
            "refine": self.refine, "grow": self.grow, "enabled": self.enabled,
            "anchor": list(self.anchor) if self.anchor else None,
            "masks": {str(k): m.to_dict() for k, m in self.masks.items()},
            "poses": {str(k): [round(p.dx, 3), round(p.dy, 3), round(p.scale, 5),
                               round(p.angle, 5), p.manual] for k, p in self.poses.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> Region:
        try:
            region = cls(
                name=str(d["name"]), width=int(d["width"]), height=int(d["height"]),
                masks={int(k): MaskBitmap.from_dict(m) for k, m in d["masks"].items()},
                poses={int(k): Pose(*map(float, p[:4]), bool(p[4])) for k, p in d["poses"].items()},
                first_frame=int(d["first_frame"]), last_frame=d["last_frame"],
                refine=d["refine"], grow=int(d["grow"]), enabled=bool(d["enabled"]),
                anchor=tuple(d["anchor"]) if d.get("anchor") else None, id=str(d["id"]))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ProjectError("The saved cleanup regions could not be read.", repr(exc)) from exc
        if region.refine not in REFINE_MODES:
            raise ProjectError(f"Unknown mask mode {region.refine!r} in the saved regions.")
        return region


def rectangle_stamp(width: int, height: int, x0: float, y0: float, x1: float,
                    y1: float) -> np.ndarray:
    stamp = np.zeros((height, width), np.uint8)
    left, right = sorted((int(round(x0)), int(round(x1))))
    top, bottom = sorted((int(round(y0)), int(round(y1))))
    stamp[max(0, top):max(0, bottom), max(0, left):max(0, right)] = 255
    return stamp


def stroke_stamp(width: int, height: int, points: list[tuple[float, float]],
                 diameter: float) -> np.ndarray:
    """A brush stroke through ``points`` with round ends."""
    stamp = np.zeros((height, width), np.uint8)
    pts = [(int(round(x)), int(round(y))) for x, y in points]
    radius = max(1, int(round(diameter / 2)))
    for a, b in zip(pts, pts[1:], strict=False):
        cv2.line(stamp, a, b, 255, max(1, 2 * radius))
    for p in pts:
        cv2.circle(stamp, p, radius, 255, -1)
    return stamp


def scale_regions(regions: list[Region], width: int, height: int) -> list[Region]:
    """Copies of ``regions`` fitted to another picture size (for batch processing)."""
    out = []
    for region in regions:
        copy = Region.from_dict(region.to_dict())
        sx, sy = width / region.width, height / region.height
        copy.width, copy.height = width, height
        if (sx, sy) != (1, 1):
            copy.masks = {
                k: MaskBitmap.from_full(cv2.resize(m.to_full(region.width, region.height),
                                                   (width, height),
                                                   interpolation=cv2.INTER_NEAREST))
                for k, m in region.masks.items()}
            copy.poses = {k: Pose(p.dx * sx, p.dy * sy, p.scale, p.angle, p.manual)
                          for k, p in region.poses.items()}
            if region.anchor:
                copy.anchor = (region.anchor[0] * sx, region.anchor[1] * sy)
        out.append(copy)
    return out
