"""Entry point of the worker process: ``cleanframe-worker TASK.json``."""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

from ..errors import CleanFrameError, JobCancelled
from ..logging_setup import setup_logging
from .protocol import Channel

log = logging.getLogger(__name__)


def _process(task: dict, channel: Channel) -> dict:
    from ..cleanup.pipeline import JobSpec, run_job

    return asdict(run_job(JobSpec.from_dict(task["spec"]), channel))


def _track(task: dict, channel: Channel) -> dict:
    from ..masks.region import MaskBitmap
    from ..tracking.tracker import track_region
    from ..video.probe import VideoInfo

    info = VideoInfo.from_dict(task["info"])
    mask = MaskBitmap.from_dict(task["mask"]).to_full(info.width, info.height)

    def on_step(step):
        channel.send("step", frame=step.frame, matrix=step.matrix.tolist(),
                     confidence=round(step.confidence, 3))

    return asdict(track_region(info, mask, task["start"], task["stop"], on_step,
                               channel.checkpoint))


def _hardware(_task: dict, _channel: Channel) -> dict:
    from ..ai.hardware import detect

    return detect().to_dict()


def _self_test(task: dict, channel: Channel) -> dict:
    from ..selftest import run

    return run(Path(task["folder"]), channel, bool(task.get("ai")))


def _install(task: dict, channel: Channel) -> dict:
    """Command line counterpart of the download buttons in Settings."""
    def report(done, total, stage="Downloading"):
        channel.send("progress", stage=stage, done=done, total=total)

    if task["what"] == "model":
        from ..models.manager import ModelManager

        ModelManager().install("fgt", _every_percent(report), channel.checkpoint)
    else:
        from ..models.gpu_runtime import GpuRuntime

        GpuRuntime().install(_every_percent(report), channel.checkpoint)
    return {"installed": task["what"]}


def _every_percent(report):
    last = None

    def limited(done, total, *stage):
        nonlocal last
        key = (stage, 100 * done // max(1, total))
        if key != last:
            last = key
            report(done, total, *stage)
    return limited


TASKS = {"install": _install, "process": _process, "track": _track, "hardware": _hardware,
         "self_test": _self_test}


def run_task(task: dict, channel: Channel) -> int:
    kind = task.get("task")
    log.info("Task %s started", kind)
    try:
        if kind not in TASKS:
            raise CleanFrameError(f"Unknown task {kind!r}")
        result = TASKS[kind](task, channel)
    except JobCancelled:
        log.info("Task %s cancelled", kind)
        channel.send("cancelled")
        return 2
    except CleanFrameError as exc:
        log.error("Task %s failed: %s | %s", kind, exc.message, exc.detail, exc_info=True)
        channel.send("error", **exc.to_dict())
        return 1
    except MemoryError:
        log.exception("Task %s ran out of memory", kind)
        channel.send("error", code="memory", detail="MemoryError",
                     message="The computer ran out of memory. Close other programs or lower the "
                             "frames per chunk in Settings, then retry.")
        return 1
    except Exception as exc:
        log.exception("Task %s crashed", kind)
        channel.send("error", code="internal", detail=repr(exc),
                     message="An unexpected problem stopped this operation. The log file has the "
                             "details.")
        return 1
    log.info("Task %s finished", kind)
    channel.send("done", result=result)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    setup_logging("worker", stderr=True)
    if argv and argv[0] == "--install" and argv[1:] in (["model"], ["gpu"]):
        return run_task({"task": "install", "what": argv[1]}, Channel(listen=False))
    from ..models.gpu_runtime import activate

    activate()
    if argv and argv[0] == "--self-test":
        task = {"task": "self_test", "folder": argv[1], "ai": "--ai" in argv}
        return run_task(task, Channel(listen=False))
    if len(argv) != 1:
        print("usage: cleanframe-worker TASK.json | --self-test FOLDER [--ai] | "
              "--install model|gpu", file=sys.stderr)
        return 64
    task = json.loads(Path(argv[0]).read_text("utf-8"))
    return run_task(task, Channel())


if __name__ == "__main__":
    sys.exit(main())
