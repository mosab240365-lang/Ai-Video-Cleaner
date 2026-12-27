import dataclasses
import subprocess

import numpy as np
import pytest
from conftest import SCENE, psnr, read_frames

from cleanframe.errors import FFmpegError, FFmpegMissingError, InvalidVideoError
from cleanframe.samplefootage import Scene, create_video
from cleanframe.video import ffmpeg
from cleanframe.video.probe import probe
from cleanframe.video.reader import FrameCache, FrameReader

FORMATS = {
    "h264.mp4": ("-c:v", "libx264"),
    "h265.mp4": ("-c:v", "libx265", "-x265-params", "log-level=error"),
    "h264.mov": ("-c:v", "libx264"),
    "h265.mkv": ("-c:v", "libx265", "-x265-params", "log-level=error"),
    "mpeg4.avi": ("-c:v", "mpeg4", "-q:v", "2"),
    "vp9.webm": ("-c:v", "libvpx-vp9", "-crf", "20", "-b:v", "0", "-deadline", "realtime"),
}


@pytest.mark.parametrize("name", FORMATS)
def test_import_formats(tmp_path, name):
    audio = ("-c:a", "libopus") if name.endswith("webm") else ("-c:a", "aac")
    scene = Scene(width=320, height=180, frames=30, fps="30")
    path = create_video(tmp_path / name, scene, FORMATS[name], audio)
    info = probe(path)
    assert (info.width, info.height) == (320, 180)
    assert info.fps == pytest.approx(30, abs=0.01)
    assert info.duration == pytest.approx(1.0, abs=0.05)
    assert abs(info.frame_count - 30) <= 1
    assert len(info.audio) == 1 and info.audio[0].channels == 2
    frames = read_frames(path)
    assert len(frames) == 30
    background = scene.background()
    assert psnr(frames[15], scene.frame(background, 15)) > 28


def test_frame_numbers_are_exact_when_seeking(footage):
    info = probe(footage)
    everything = read_frames(footage)
    assert len(everything) == SCENE.frames == info.frame_count
    for start in (1, 7, 24, 49):
        with FrameReader(info, start, start + 1) as reader:
            assert np.array_equal(reader.read(), everything[start]), start


def test_decoded_colours_match_the_source(footage):
    decoded = read_frames(footage)[10].astype(float)
    original = SCENE.frame(SCENE.background(), 10)
    # A wrong YUV matrix or range shifts whole channels by several levels.
    assert np.abs((decoded - original).mean((0, 1))).max() < 0.8
    assert psnr(decoded, original) > 30


def test_frame_cache_random_access(footage):
    everything = read_frames(footage)
    cache = FrameCache(probe(footage), capacity=5)
    try:
        for index in (0, 1, 2, 30, 31, 29, 3, 49, 48):
            assert np.array_equal(cache.get(index), everything[index]), index
        assert len(cache._frames) <= 5
    finally:
        cache.close()


def test_scaled_reading(footage):
    with FrameReader(probe(footage), 0, 2, scale=(160, 90)) as reader:
        assert reader.read().shape == (90, 160, 3)


def test_rotated_video_is_upright(tmp_path, footage):
    path = tmp_path / "rotated.mp4"
    subprocess.run([ffmpeg.find_tool("ffmpeg"), "-v", "error", "-display_rotation", "90",
                    "-i", str(footage), "-c", "copy", str(path)], check=True)
    info = probe(path)
    assert (info.width, info.height) == (180, 320)
    assert read_frames(path, 0, 1)[0].shape == (320, 180, 3)


def test_variable_frame_rate_keeps_length(tmp_path, footage):
    path = tmp_path / "vfr.mkv"  # drop two of three frames in the second half
    subprocess.run([ffmpeg.find_tool("ffmpeg"), "-v", "error", "-i", str(footage), "-vf",
                    "select='lt(n,25)+not(mod(n,3))'", "-fps_mode", "vfr", "-c:v", "libx264",
                    "-an", str(path)], check=True)
    info = probe(path)
    assert info.variable_fps
    frames = read_frames(path)
    assert len(frames) / info.fps == pytest.approx(2.0, abs=0.15)


def test_missing_empty_and_corrupt_files(tmp_path, footage):
    with pytest.raises(InvalidVideoError, match="not found"):
        probe(tmp_path / "nothing.mp4")
    empty = tmp_path / "empty.mp4"
    empty.touch()
    with pytest.raises(InvalidVideoError, match="empty"):
        probe(empty)
    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(np.random.default_rng(0).bytes(50_000))
    with pytest.raises(InvalidVideoError, match="could not be opened"):
        probe(garbage)
    truncated = tmp_path / "truncated.mp4"  # the index at the end of the file is lost
    truncated.write_bytes(footage.read_bytes()[:20_000])
    with pytest.raises(InvalidVideoError):
        probe(truncated)


def test_audio_only_file_is_rejected(tmp_path, footage):
    path = tmp_path / "sound.m4a"
    subprocess.run([ffmpeg.find_tool("ffmpeg"), "-v", "error", "-i", str(footage), "-vn",
                    "-c:a", "copy", str(path)], check=True)
    with pytest.raises(InvalidVideoError, match="video track"):
        probe(path)


def test_ffmpeg_failure_is_reported():
    with pytest.raises(FFmpegError) as caught:
        ffmpeg.run_ffmpeg(["-i", "does-not-exist.mp4", "-f", "null", "-"], "Reading")
    assert "does-not-exist" in caught.value.detail


def test_missing_ffmpeg_is_reported(monkeypatch, tmp_path):
    ffmpeg.find_tool.cache_clear()
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("CLEANFRAME_FFMPEG_DIR", raising=False)
    monkeypatch.setattr(ffmpeg, "bundled_bin_dir", lambda: tmp_path)
    try:
        with pytest.raises(FFmpegMissingError):
            ffmpeg.find_tool("ffmpeg")
    finally:
        ffmpeg.find_tool.cache_clear()


@pytest.mark.parametrize("tag", ["bt709", "smpte170m", "bt470bg", "fcc", "smpte240m", "bt2020nc",
                                 "bt2020c", "gbr", ""])
def test_every_colour_matrix_is_understood_by_ffmpeg(footage, tag):
    """The accepted names differ between FFmpeg versions."""
    info = dataclasses.replace(probe(footage), color_space=tag)
    with FrameReader(info, 0, 1) as reader:
        assert reader.read().shape == (SCENE.height, SCENE.width, 3)
