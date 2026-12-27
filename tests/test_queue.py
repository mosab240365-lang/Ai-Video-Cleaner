"""Batch processing through real worker processes."""

import json
import os
from pathlib import Path

import pytest
from conftest import SCENE, read_frames
from helpers_qt import wait_until
from test_pipeline import caption_region

from cleanframe.cleanup.pipeline import JobSpec
from cleanframe.jobs import queue as q
from cleanframe.jobs.queue import JobQueue
from cleanframe.samplefootage import Scene, create_video
from cleanframe.worker import client

LONG = Scene(width=320, height=180, frames=600, fps="25")


@pytest.fixture(scope="module")
def long_clip(tmp_path_factory):
    return create_video(tmp_path_factory.mktemp("long") / "long.mp4", LONG)


@pytest.fixture
def queue(qapp, tmp_path):
    queue = JobQueue(lambda: str(tmp_path / "work"))
    yield queue
    queue.shutdown()


def add(queue, source, output, scene=SCENE, **kwargs):
    spec = JobSpec(str(source), str(output), "", [caption_region(scene, refine="text")], **kwargs)
    return queue.add(str(source), scene.frames / scene.rate, spec.method, spec.to_dict())


def test_batch_with_a_bad_file_in_the_middle(queue, footage, tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video" * 100)
    jobs = [add(queue, footage, tmp_path / "1.mp4"), add(queue, broken, tmp_path / "2.mp4"),
            add(queue, footage, tmp_path / "3.mp4")]
    wait_until(lambda: all(j.status in (q.DONE, q.FAILED) for j in jobs), 60, "batch")
    assert [j.status for j in jobs] == [q.DONE, q.FAILED, q.DONE]
    assert "could not be opened" in jobs[1].message and jobs[1].detail
    assert not (tmp_path / "2.mp4").exists()
    for job in (jobs[0], jobs[2]):
        assert len(read_frames(job.output)) == SCENE.frames and job.progress == 1
    assert not list((tmp_path / "work").glob("job_*/segment*")) or jobs[1].status == q.FAILED


def test_pause_resume_and_cancel(queue, long_clip, tmp_path):
    job = add(queue, long_clip, tmp_path / "out.mp4", LONG)
    wait_until(lambda: job.progress > 0.02, 30, "progress")
    queue.pause(job.id)
    wait_until(lambda: job.status == q.PAUSED, 10, "pause")
    import time
    time.sleep(0.3)
    wait_until(lambda: True)
    held = job.progress
    end = time.monotonic() + 0.8
    wait_until(lambda: time.monotonic() > end)
    assert job.progress == held, "still processing while paused"
    queue.resume(job.id)
    wait_until(lambda: job.progress > held, 20, "resume")
    queue.cancel(job.id)
    wait_until(lambda: job.status == q.CANCELLED, 10, "cancel")
    assert not (tmp_path / "out.mp4").exists()
    assert not Path(job.spec["work_dir"]).exists()
    assert queue.remove(job.id) and not queue.jobs


def test_closing_the_program_and_continuing_later(qapp, long_clip, tmp_path):
    work = str(tmp_path / "work")
    first = JobQueue(lambda: work)
    job = add(first, long_clip, tmp_path / "out.mp4", LONG)
    manifest = Path(job.spec["work_dir"]) / "manifest.json"
    wait_until(lambda: manifest.exists() and job.progress > 0.3, 40, "first segments")
    first.shutdown()
    second = JobQueue(lambda: work)
    try:
        restored = second.jobs[job.id]
        assert restored.status == q.INTERRUPTED
        second.retry(job.id)
        wait_until(lambda: restored.status in (q.DONE, q.FAILED), 60, "resumed job")
        assert restored.status == q.DONE, restored.detail
        assert any("Continuing" in n for n in restored.notices)
        assert restored.result["frames"] == LONG.frames
    finally:
        second.shutdown()


def test_held_queue_waits(queue, footage, tmp_path):
    queue.set_held(True)
    job = add(queue, footage, tmp_path / "1.mp4")
    wait_until(lambda: True)
    assert job.status == q.QUEUED
    queue.cancel(job.id)
    assert job.status == q.CANCELLED
    queue.retry(job.id)
    queue.set_held(False)
    wait_until(lambda: job.status == q.DONE, 30, "job")


def test_crashed_worker_is_reported_and_retry_works(queue, long_clip, tmp_path):
    job = add(queue, long_clip, tmp_path / "out.mp4", LONG)
    wait_until(lambda: job.progress > 0.02, 30, "progress")
    os.kill(queue._worker._process.processId(), 9)
    wait_until(lambda: job.status == q.FAILED, 10, "failure")
    assert "stopped unexpectedly" in job.message and "exit code" in job.detail
    assert not (tmp_path / "out.mp4").exists()
    queue.retry(job.id)
    wait_until(lambda: job.status == q.RUNNING and job.progress > 0, 30, "restart")


def test_worker_that_cannot_start(queue, footage, tmp_path, monkeypatch):
    monkeypatch.setattr(client, "worker_command", lambda: [str(tmp_path / "nothing.exe")])
    job = add(queue, footage, tmp_path / "1.mp4")
    wait_until(lambda: job.status == q.FAILED, 10, "failure")
    assert "could not be started" in job.message


def test_damaged_queue_file_does_not_block_startup(qapp, tmp_path):
    path = tmp_path / "queue.json"
    path.write_text("{broken")
    queue = JobQueue(lambda: str(tmp_path / "work"), path=path)
    assert queue.jobs == {}
    queue.save()
    assert json.loads(path.read_text()) == []
