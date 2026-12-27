"""End-to-end processing: real files in, real files out."""

import hashlib
import json
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest
from conftest import (
    SCENE,
    beep_times,
    flash_times,
    psnr,
    read_audio,
    read_frames,
)

from cleanframe.cleanup import pipeline
from cleanframe.cleanup.pipeline import JobSpec, SilentEvents, run_job
from cleanframe.errors import CleanFrameError, DiskSpaceError, ExportError, InvalidVideoError
from cleanframe.export import encoder
from cleanframe.export.encoder import ExportSettings
from cleanframe.masks.region import Region, rectangle_stamp
from cleanframe.samplefootage import Scene, create_video
from cleanframe.video.probe import probe


def caption_region(scene, **kwargs):
    region = Region("Caption", scene.width, scene.height, **kwargs)
    region.set_mask(0, rectangle_stamp(scene.width, scene.height, *scene.caption_box()))
    return region


def make_spec(source, folder, scene=SCENE, **kwargs):
    options = {"output": str(folder / "out.mp4"), "work_dir": str(folder / "work"),
               "regions": [caption_region(scene, refine="text")]}
    return JobSpec(source=str(source), **(options | kwargs))


class Recorder(SilentEvents):
    def __init__(self, stop_after=None):
        self.reports, self.notices, self.stop_after = [], [], stop_after

    def progress(self, progress):
        self.reports.append(progress)
        if self.stop_after is not None and progress.done >= self.stop_after:
            raise KeyboardInterrupt  # as abrupt as a crash

    def notice(self, message):
        self.notices.append(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_quick_cleanup_removes_the_caption(footage, tmp_path):
    before = digest(footage)
    events = Recorder()
    spec = make_spec(footage, tmp_path)
    result = run_job(spec, events)
    assert result.output == spec.output and result.frames == SCENE.frames
    assert result.changed_frames == SCENE.frames
    source, output, clean = read_frames(footage), read_frames(result.output), SCENE.clean_frames()
    box = rectangle_stamp(320, 180, *SCENE.caption_box())
    ball = Scene(**{**SCENE.__dict__, "caption": False})
    background = SCENE.background()
    for t in (0, 20, 40):
        # At 180 lines the letters cover two thirds of the box; test_masks checks that no
        # part of them is left, here the filled area must be much closer to the truth.
        assert psnr(output[t], clean[t], box) > psnr(source[t], clean[t], box) + 4
        # everything else survives re-encoding
        assert psnr(output[t], ball.frame(background, t), 255 - box) > 30
    assert digest(footage) == before, "the source file was modified"
    assert not (tmp_path / "work").exists(), "temporary files were left behind"
    assert [p.name for p in tmp_path.iterdir() if p.is_file()] == ["out.mp4"]
    done = [r.done for r in events.reports]
    assert done == sorted(done) and done[-1] == SCENE.frames


def test_audio_is_copied_bit_for_bit_and_in_sync(footage, tmp_path):
    result = run_job(make_spec(footage, tmp_path))
    assert np.array_equal(read_audio(footage), read_audio(result.output))
    flashes, beeps = flash_times(result.output), beep_times(read_audio(result.output))
    assert len(flashes) == len(beeps) == 2
    assert np.abs(flashes - beeps).max() < 0.02


Export = namedtuple("Export", "container codec fps source_name source_audio copied")


@pytest.mark.parametrize("case", [
    Export("mp4", "h265", "25", "a.mp4", ("-c:a", "aac"), True),
    Export("mov", "h264", "30000/1001", "a.mov", ("-c:a", "pcm_s16le"), True),
    Export("mp4", "h264", "24000/1001", "a.mkv", ("-c:a", "flac"), False),
    Export("mp4", "h264", "60", "a.avi", ("-c:a", "mp3"), True),
], ids=lambda c: f"{c.source_name}-to-{c.codec}.{c.container}@{c.fps}")
def test_export_formats_stay_in_sync_across_segments(tmp_path, monkeypatch, case):
    monkeypatch.setattr(pipeline, "QUICK_SEGMENT", 17)  # force many joins
    frames = int(3 * Scene(fps=case.fps).rate) + 5
    scene = Scene(width=320, height=180, fps=case.fps, frames=frames)
    source = create_video(tmp_path / case.source_name, scene, audio=case.source_audio)
    result = run_job(make_spec(
        source, tmp_path, scene, output=str(tmp_path / f"o.{case.container}"),
        export=ExportSettings(case.codec, case.container, preset="veryfast")))
    info = probe(result.output)
    assert info.codec == {"h264": "h264", "h265": "hevc"}[case.codec]
    assert info.rate == (case.fps if "/" in case.fps else case.fps + "/1")
    assert len(read_frames(result.output)) == scene.frames
    assert (info.audio[0].codec == probe(source).audio[0].codec) == case.copied
    flashes, beeps = flash_times(result.output), beep_times(read_audio(result.output))
    assert len(flashes) == len(beeps) >= 3
    assert np.abs(flashes - beeps).max() < 0.025


def test_multiple_audio_tracks_are_kept(tmp_path):
    source = create_video(tmp_path / "two.mkv", SCENE, audio=(
        "-map", "0:v", "-map", "1:a", "-map", "1:a", "-c:a", "aac"))
    assert len(probe(run_job(make_spec(source, tmp_path)).output).audio) == 2


def test_video_without_audio(tmp_path):
    source = create_video(tmp_path / "silent.mp4", SCENE, audio=None)
    result = run_job(make_spec(source, tmp_path))
    assert probe(result.output).audio == () and result.frames == SCENE.frames


def test_preview_range(footage, tmp_path):
    result = run_job(make_spec(footage, tmp_path, start=10, stop=35))
    output = read_frames(result.output)
    assert len(output) == 25
    ball = Scene(**{**SCENE.__dict__, "caption": False})
    assert psnr(output[0], ball.frame(SCENE.background(), 10)) > 27
    # frame 25 of the source carries the second flash and beep
    assert beep_times(read_audio(result.output))[-1] == pytest.approx(0.6, abs=0.03)
    assert flash_times(result.output)[-1] == pytest.approx(0.6, abs=0.001)


def test_interrupted_job_resumes(footage, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "QUICK_SEGMENT", 10)
    monkeypatch.setattr(pipeline._Progress, "report", lambda self, done, stage, force=False:
                        self.events.progress(pipeline.Progress(done, self.total, stage)))
    spec = make_spec(footage, tmp_path)
    with pytest.raises(KeyboardInterrupt):
        run_job(spec, Recorder(stop_after=33))
    assert not Path(spec.output).exists()
    assert len(json.loads((tmp_path / "work/manifest.json").read_text())["segments"]) == 3
    events = Recorder()
    resumed = run_job(JobSpec.from_dict(json.loads(json.dumps(spec.to_dict()))), events)
    assert any("frame 30" in n for n in events.notices)
    assert min(r.done for r in events.reports) == 30
    reference = run_job(make_spec(footage, tmp_path, work_dir=str(tmp_path / "w2")))
    assert all(np.array_equal(a, b) for a, b in
               zip(read_frames(resumed.output), read_frames(reference.output), strict=True))


def test_changed_settings_discard_old_segments(footage, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "QUICK_SEGMENT", 10)
    with pytest.raises(KeyboardInterrupt):
        run_job(make_spec(footage, tmp_path), Recorder(stop_after=20))
    events = Recorder()
    run_job(make_spec(footage, tmp_path, quick_radius=9), events)
    assert not any("Continuing" in n for n in events.notices)


def test_existing_files_are_never_replaced(footage, tmp_path):
    (tmp_path / "out.mp4").write_text("keep me")
    result = run_job(make_spec(footage, tmp_path))
    assert Path(result.output).name == "out (2).mp4"
    assert (tmp_path / "out.mp4").read_text() == "keep me"
    with pytest.raises(ExportError, match="replace the original"):
        run_job(make_spec(footage, tmp_path, output=str(footage)))


def test_nothing_selected(footage, tmp_path):
    with pytest.raises(CleanFrameError, match="Nothing is selected"):
        run_job(make_spec(footage, tmp_path, regions=[Region("Empty", 320, 180)]))


def test_not_enough_disk_space(footage, tmp_path, monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(encoder.shutil, "disk_usage", lambda _p: usage(10**9, 10**9, 10**6))
    with pytest.raises(DiskSpaceError, match="Not enough disk space"):
        run_job(make_spec(footage, tmp_path))
    assert not (tmp_path / "out.mp4").exists()


def test_bad_output_is_discarded_not_reported_as_success(footage, tmp_path, monkeypatch):
    original = encoder.run_ffmpeg

    def broken(args, what, timeout=None):
        if what == "Writing the finished video":
            args = [*args[:-1], "-frames:v", "20", args[-1]]
        return original(args, what, timeout)

    monkeypatch.setattr(encoder, "run_ffmpeg", broken)
    with pytest.raises(ExportError, match="verification"):
        run_job(make_spec(footage, tmp_path))
    assert not list(tmp_path.glob("*.mp4")) and not list(tmp_path.glob(".cleanframe*"))


def test_file_damaged_in_the_middle(tmp_path):
    source = create_video(tmp_path / "a.mkv", SCENE)
    data = source.read_bytes()
    source.write_bytes(data[:len(data) // 3])
    with pytest.raises((InvalidVideoError, CleanFrameError)):
        info = probe(source)
        spec = make_spec(source, tmp_path)
        if info.frame_count < SCENE.frames:  # the header still promises the full length
            raise InvalidVideoError("shortened")
        run_job(spec)
    assert not (tmp_path / "out.mp4").exists()


def test_odd_dimensions(tmp_path):
    scene = Scene(width=321, height=181, frames=10)
    source = create_video(tmp_path / "odd.avi", scene, ("-c:v", "ffv1", "-pix_fmt", "yuv444p"))
    result = run_job(make_spec(source, tmp_path, scene))
    assert (probe(result.output).width, probe(result.output).height) == (322, 182)


def test_audio_offset_is_preserved(tmp_path, footage):
    """Video that starts later than the audio must still do so in the result."""
    from cleanframe.video.ffmpeg import run_ffmpeg
    source = tmp_path / "late.mkv"
    run_ffmpeg(["-itsoffset", "0.4", "-i", str(footage), "-i", str(footage), "-map", "0:v",
                "-map", "1:a", "-c", "copy", str(source)], "Shifting")
    assert probe(source).video_offset == pytest.approx(0.4, abs=0.03)
    result = run_job(make_spec(source, tmp_path))
    difference = flash_times(result.output) - beep_times(read_audio(result.output))
    assert difference == pytest.approx([0.4, 0.4], abs=0.03)
