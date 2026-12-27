"""Checks a finished installation by really processing a generated video.

    cleanframe-worker --self-test FOLDER [--ai]
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from .cleanup.pipeline import JobSpec, run_job
from .errors import CleanFrameError
from .export.encoder import ExportSettings
from .masks.region import Region, rectangle_stamp
from .samplefootage import Scene, create_video
from .video.probe import probe
from .video.reader import FrameReader


def _frames(path):
    with FrameReader(probe(path)) as reader:
        return list(reader)


def _error(frames, truth, box) -> float:
    x0, y0, x1, y1 = box
    return float(np.mean([np.abs(f[y0:y1, x0:x1].astype(float) - t[y0:y1, x0:x1]).mean()
                          for f, t in zip(frames, truth, strict=True)]))


def run(folder: Path, events, ai: bool) -> dict:
    """Process a sample with every method. Raises unless each result is demonstrably better."""
    scene = replace(Scene(), width=320, height=180, frames=25, ball=False, pan=1.0)
    source = create_video(folder / "sample.mp4", scene)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    region = Region("Caption", scene.width, scene.height, refine="text")
    region.set_mask(0, rectangle_stamp(scene.width, scene.height, *scene.caption_box()))
    truth, box = scene.clean_frames(), scene.caption_box()
    before = _error(_frames(source), truth, box)
    report = {"caption_error_before": round(before, 2)}
    if ai:
        from .ai.hardware import detect

        report["hardware"] = detect().to_dict()
    runs = [("quick", "h264", "mp4"), ("quick", "h265", "mov")] + (
        [("ai", "h264", "mp4")] if ai else [])
    for method, codec, container in runs:
        name = f"{method}_{codec}"
        spec = JobSpec(str(source), str(folder / f"{name}.{container}"), str(folder / "work"),
                       [region], method=method, ai_quality="low" if ai else "auto",
                       export=ExportSettings(codec, container))
        result = run_job(spec, events)
        info = probe(result.output)
        after = _error(_frames(result.output), truth, box)
        report[name] = {"output": result.output, "device": result.device,
                        "caption_error_after": round(after, 2), "frames": result.frames,
                        "audio_streams": len(info.audio)}
        if after > before * 0.6 or result.frames != scene.frames or len(info.audio) != 1:
            raise CleanFrameError(f"Self-test failed for {name}.", str(report))
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise CleanFrameError("Self-test failed: the source file was modified.")
    return report
