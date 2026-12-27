"""Running one cleanup job from source file to verified output.

The video is processed in segments. Finished segments stay in the job's work
folder until the job succeeds, so an interrupted job continues where it stopped.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import psutil

from ..config.settings import write_json
from ..errors import CleanFrameError, ExportError, InvalidVideoError
from ..export.encoder import (
    MIN_FREE_BYTES,
    ExportSettings,
    SegmentWriter,
    assemble,
    estimate_size,
    require_space,
)
from ..masks.combine import combined_mask
from ..masks.region import Region
from ..video.probe import VideoInfo, probe
from ..video.reader import FrameReader
from .quick import quick_inpaint
from .tiles import plan_tiles

log = logging.getLogger(__name__)

QUICK_SEGMENT = 150
CONTEXT_FRAMES = 8     # finished frames shown to the AI before each chunk, for continuity
LOOKAHEAD_FRAMES = 10  # frames after each chunk that may reveal hidden background


@dataclass
class JobSpec:
    source: str
    output: str
    work_dir: str
    regions: list[Region]
    method: str = "quick"           # "quick" or "ai"
    quick_method: str = "telea"
    quick_radius: int = 4
    device: str = "auto"
    ai_quality: str = "auto"
    chunk_frames: int = 60
    export: ExportSettings = field(default_factory=ExportSettings)
    start: int = 0
    stop: int | None = None

    def to_dict(self) -> dict:
        data = {k: v for k, v in self.__dict__.items() if k not in ("regions", "export")}
        data["regions"] = [r.to_dict() for r in self.regions]
        data["export"] = self.export.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict) -> JobSpec:
        data = dict(data)
        data["regions"] = [Region.from_dict(r) for r in data["regions"]]
        data["export"] = ExportSettings(**data["export"])
        return cls(**data)

    def fingerprint(self) -> str:
        """Identifies everything that affects the processed frames."""
        data = self.to_dict()
        for key in ("output", "work_dir", "device"):
            data.pop(key)
        for key in ("container", "keep_audio"):
            data["export"].pop(key)
        stat = os.stat(self.source)
        data["file"] = [stat.st_size, stat.st_mtime_ns]
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


@dataclass
class Progress:
    done: float
    total: int
    stage: str
    fps: float = 0.0
    eta: float = -1.0


class Events(Protocol):
    def progress(self, progress: Progress) -> None: ...
    def notice(self, message: str) -> None: ...
    def checkpoint(self) -> None:
        """Blocks while paused and raises JobCancelled when cancelled."""


class SilentEvents:
    def progress(self, progress):
        pass

    def notice(self, message):
        log.info("notice: %s", message)

    def checkpoint(self):
        pass


@dataclass(frozen=True)
class JobResult:
    output: str
    frames: int
    changed_frames: int
    propagated: float = 0.0  # AI only: share of removed pixels recovered from other frames
    generated: float = 0.0   # AI only: share of removed pixels synthesised
    seconds: float = 0.0     # working time of this run
    device: str = "CPU"


class _Progress:
    """Adds speed and remaining time, not counting time spent paused."""

    def __init__(self, events: Events, total: int, resumed: int):
        self.events, self.total, self.first = events, total, resumed
        self.started = time.monotonic()
        self.last_sent = 0.0

    def checkpoint(self):
        before = time.monotonic()
        self.events.checkpoint()
        waited = time.monotonic() - before
        if waited > 0.05:
            self.started += waited

    def report(self, done: float, stage: str, force: bool = False):
        now = time.monotonic()
        if not force and now - self.last_sent < 0.1:
            return
        self.last_sent = now
        elapsed, advanced = now - self.started, done - self.first
        fps = advanced / elapsed if elapsed > 1 and advanced > 0 else 0.0
        eta = (self.total - done) / fps if fps else -1.0
        self.events.progress(Progress(done, self.total, stage, fps, eta))


class _Work:
    """The job's folder of finished segments."""

    def __init__(self, folder: Path, fingerprint: str):
        self.folder = folder
        self.manifest = folder / "manifest.json"
        self.segments: list[dict] = []
        try:
            data = json.loads(self.manifest.read_text("utf-8"))
            if data["fingerprint"] == fingerprint:
                for i, s in enumerate(data["segments"]):
                    if not self.path(i).is_file():
                        break
                    self.segments.append(s)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if not self.segments and folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint

    def path(self, index: int) -> Path:
        return self.folder / f"segment_{index:05d}.mp4"

    @property
    def next_frame(self) -> int | None:
        return self.segments[-1]["stop"] if self.segments else None

    def add(self, start: int, stop: int, changed: int, propagated=0.0, generated=0.0,
            weight=0) -> None:
        self.segments.append({"start": start, "stop": stop, "changed": changed,
                              "propagated": propagated, "generated": generated, "weight": weight})
        write_json(self.manifest, {"fingerprint": self.fingerprint, "segments": self.segments})

    def files(self) -> list[tuple[Path, int]]:
        return [(self.path(i), s["stop"] - s["start"]) for i, s in enumerate(self.segments)
                if s["stop"] > s["start"]]

    def save_context(self, frames: list[np.ndarray]) -> None:
        folder = self.folder / f"context_{len(self.segments):05d}"
        folder.mkdir(exist_ok=True)
        for i, frame in enumerate(frames):
            data = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]
            (folder / f"{i:02d}.png").write_bytes(data.tobytes())
        for old in self.folder.glob("context_*"):
            if int(old.name[8:]) < len(self.segments) - 1:  # the previous one is still current
                shutil.rmtree(old, ignore_errors=True)

    def load_context(self) -> list[np.ndarray]:
        folder = self.folder / f"context_{len(self.segments) - 1:05d}"
        frames = []
        for path in sorted(folder.glob("*.png")):
            frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                return []
            frames.append(frame)
        return frames


def run_job(spec: JobSpec, events: Events | None = None, engine=None) -> JobResult:
    """Process one video. ``engine`` can be supplied by tests or reused between jobs."""
    events = events or SilentEvents()
    began, device = time.monotonic(), "CPU"
    info = probe(spec.source)
    source, output = Path(spec.source).resolve(), Path(spec.output)
    if output.resolve() == source:
        raise ExportError("The output would replace the original video. Choose another name.")
    regions = [r for r in spec.regions if r.enabled and any(not m.empty for m in r.masks.values())]
    if not regions:
        raise CleanFrameError("Nothing is selected for removal. Draw a region on the video first.")
    for region in regions:
        if (region.width, region.height) != (info.width, info.height):
            raise CleanFrameError(
                f"The region “{region.name}” was drawn for a {region.width} × {region.height} "
                f"video, but this one is {info.width} × {info.height}.")
    start = max(0, spec.start)
    stop = info.frame_count if spec.stop is None else min(spec.stop, info.frame_count)
    whole = start == 0 and stop == info.frame_count
    total = stop - start
    if total <= 0:
        raise CleanFrameError("The selected time range is empty.")

    size = estimate_size(info, total, spec.export)
    require_space(Path(spec.work_dir), size + MIN_FREE_BYTES, "temporary files")
    require_space(output.parent, size + MIN_FREE_BYTES, "the finished video")
    if info.is_hdr:
        events.notice("This is an HDR video. It is processed and exported with 8 bits per "
                      "colour, so smooth gradients may show slight banding.")
    if info.variable_fps:
        events.notice(f"This video has a variable frame rate. The result uses a constant "
                      f"{info.fps:.3f} frames per second; length and audio timing are kept.")

    work = _Work(Path(spec.work_dir), spec.fingerprint())
    position = work.next_frame if work.next_frame is not None else start
    if position > start:
        events.notice(f"Continuing the interrupted job at frame {position}.")
    progress = _Progress(events, total, position - start)
    progress.report(position - start, "Preparing", force=True)

    own_engine = None
    try:
        if spec.method == "ai":
            if engine is None and position < stop:
                progress.report(position - start, "Loading AI model", force=True)
                own_engine = engine = create_engine(spec, events)
            _run_ai(spec, info, regions, work, start, position, stop, engine, progress)
            if engine is not None and engine.plan.device != "cpu":
                device = "the graphics card"
        elif spec.method == "quick":
            _run_quick(spec, info, regions, work, start, position, stop, progress)
        else:
            raise CleanFrameError(f"Unknown processing method “{spec.method}”.")
    finally:
        if own_engine is not None:
            own_engine.close()

    files = work.files()
    produced = sum(n for _, n in files)
    if produced < total:
        # Containers often overstate their length by a few frames; more than that is damage.
        if produced == 0 or total - produced > max(5, 0.02 * total):
            raise InvalidVideoError(
                f"Only {produced} of {total} frames could be read. The source file is damaged or "
                "incomplete, so nothing was exported.")
        log.info("Source ended after %d of %d expected frames", produced, total)
    progress.report(total, "Writing the finished video", force=True)
    final = assemble(info, files, output, spec.export, start, whole, progress.checkpoint)
    weight = sum(s["weight"] for s in work.segments) or 1
    result = JobResult(
        str(final), produced, sum(s["changed"] for s in work.segments),
        sum(s["propagated"] * s["weight"] for s in work.segments) / weight,
        sum(s["generated"] * s["weight"] for s in work.segments) / weight,
        round(time.monotonic() - began, 1), device)
    shutil.rmtree(work.folder, ignore_errors=True)
    return result


def create_engine(spec: JobSpec, events: Events):
    from ..ai.engine import FgtEngine
    from ..ai.hardware import detect, make_plan
    from ..models.manager import ModelManager

    files = ModelManager().require("fgt")
    info = detect()
    plan = make_plan(info, spec.device, spec.ai_quality)
    log.info("Hardware %s, plan %s", info, plan)
    if plan.device == "cpu" and spec.device == "auto" and info.cuda_available:
        events.notice("The graphics card has too little free memory for the AI model. Using the "
                      "CPU, which is slower.")
    return FgtEngine(files, plan, events.notice)


def _check_disk(work: _Work) -> None:
    require_space(work.folder, MIN_FREE_BYTES, "temporary files")


def _run_quick(spec, info, regions, work, start, position, stop, progress) -> None:
    if position >= stop:
        return
    with FrameReader(info, position, stop) as reader:
        while position < stop:
            _check_disk(work)
            end = min(stop, position + QUICK_SEGMENT)
            writer = SegmentWriter(work.path(len(work.segments)), info, spec.export)
            changed = 0
            try:
                while position + writer.frames < end:
                    progress.checkpoint()
                    frame = reader.read()
                    if frame is None:
                        break
                    index = position + writer.frames
                    mask = combined_mask(regions, index, frame)
                    if mask.any():
                        frame = quick_inpaint(frame, mask, spec.quick_method, spec.quick_radius)
                        changed += 1
                    writer.write(frame)
                    progress.report(index + 1 - start, "Cleaning")
                if writer.frames == 0:
                    writer.abort()
                    return
                writer.finish()
            except BaseException:
                writer.abort()
                raise
            work.add(position, position + writer.frames, changed)
            if position + writer.frames < end:
                return  # the source ended early
            position = end


def _chunk_length(spec: JobSpec, info: VideoInfo) -> int:
    """Frames per chunk, limited so that a chunk always fits comfortably into RAM."""
    # source frame + output frame + mask + the engine's working copies
    per_frame = info.width * info.height * 14
    affordable = int(psutil.virtual_memory().available * 0.4 / per_frame)
    return max(8, min(spec.chunk_frames, affordable - CONTEXT_FRAMES - LOOKAHEAD_FRAMES))


def _run_ai(spec, info, regions, work, start, position, stop, engine, progress) -> None:
    if position >= stop:
        return
    context = work.load_context() if position > start else []
    pending: list[np.ndarray] = []  # source frames read but not yet finished
    with FrameReader(info, position, stop) as reader:
        while True:
            _check_disk(work)
            length = _chunk_length(spec, info)
            while len(pending) < length + LOOKAHEAD_FRAMES:
                progress.checkpoint()
                frame = reader.read()
                if frame is None:
                    break
                pending.append(frame)
            count = min(length, len(pending))
            if count == 0:
                return
            if len(pending) - count < 4:  # do not leave a tiny last chunk
                count = len(pending)
            masks = [combined_mask(regions, position + i, f) for i, f in enumerate(pending)]
            done = position - start

            def report(fraction, done=done, count=count):
                progress.report(done + fraction * count, "Reconstructing background")

            finished, recovered, weight = _process_chunk(
                engine, context, pending, masks, count, progress.checkpoint, report)
            writer = SegmentWriter(work.path(len(work.segments)), info, spec.export)
            try:
                for frame in finished:
                    progress.checkpoint()
                    writer.write(frame)
                writer.finish()
            except BaseException:
                writer.abort()
                raise
            context = (context + finished)[-CONTEXT_FRAMES:]
            work.save_context(context)
            work.add(position, position + count, sum(bool(m.any()) for m in masks[:count]),
                     recovered, 1 - recovered if weight else 0.0, weight)
            pending = pending[count:]
            position += count
            progress.report(position - start, "Reconstructing background", force=True)


def _process_chunk(engine, context, frames, masks, count, checkpoint, report):
    """Clean ``frames[:count]``. Returns (frames, recovered share, removed pixel count)."""
    union = np.zeros_like(masks[0])
    for mask in masks[:count]:
        union |= mask
    if not union.any():
        return frames[:count], 0.0, 0
    # Later frames only lend their visible background, but their masks still have to be honoured.
    clip = context + [f.copy() for f in frames]
    empty = np.zeros_like(union)
    todo = [empty] * len(context) + [m.copy() for m in masks]
    tiles = plan_tiles(union, engine.plan.max_area)
    recovered = 0.0
    weight = 0
    for number, tile in enumerate(tiles):
        x0, y0, x1, y1 = tile.view
        view_masks = [m[y0:y1, x0:x1] for m in todo]
        output, clip_report = engine.inpaint_clip(
            [np.ascontiguousarray(f[y0:y1, x0:x1]) for f in clip], view_masks, checkpoint,
            lambda v, n=number: report((n + v) / len(tiles)))
        cx0, cy0, cx1, cy1 = tile.core
        for i in range(len(context), len(context) + count):
            core = todo[i][cy0:cy1, cx0:cx1]
            if not core.any():
                continue
            part = clip[i][cy0:cy1, cx0:cx1]
            new = output[i][cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
            part[core > 0] = new[core > 0]
            pixels = int(np.count_nonzero(core))
            recovered += clip_report.propagated_fraction * pixels
            weight += pixels
            core[:] = 0  # known background for the remaining tiles
    return clip[len(context):len(context) + count], recovered / max(1, weight), weight
