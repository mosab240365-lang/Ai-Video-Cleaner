import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from cleanframe.samplefootage import Scene, create_video  # noqa: E402
from cleanframe.video.ffmpeg import find_tool  # noqa: E402
from cleanframe.video.probe import probe  # noqa: E402
from cleanframe.video.reader import FrameReader  # noqa: E402

SCENE = Scene(width=320, height=180, frames=50)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Settings, logs and work files of every test go to its own folder."""
    monkeypatch.setenv("CLEANFRAME_HOME", str(tmp_path / "home"))


@pytest.fixture(scope="session")
def footage(tmp_path_factory):
    """A 2 s, 320x180 sample clip with sound. Treat as read-only."""
    return create_video(tmp_path_factory.mktemp("footage") / "sample clip.mp4", SCENE)


@pytest.fixture(scope="session")
def models_folder():
    """Folder with the real AI model. CI downloads it; without it AI tests are skipped,
    unless CLEANFRAME_REQUIRE_MODELS is set, in which case they fail."""
    from cleanframe.models.manager import ModelManager

    folder = os.environ.get("CLEANFRAME_TEST_MODELS")
    if folder and ModelManager(Path(folder)).verify("fgt"):
        return Path(folder)
    if os.environ.get("CLEANFRAME_REQUIRE_MODELS"):
        pytest.fail(f"The AI model is required but not installed in {folder!r}")
    pytest.skip("Set CLEANFRAME_TEST_MODELS to a folder with the installed FGT model")


def read_frames(path, start=0, stop=None):
    with FrameReader(probe(path), start, stop) as reader:
        return list(reader)


def psnr(a, b, where=None):
    difference = (a.astype(np.float64) - b) ** 2
    if where is not None:
        difference = difference[where > 0]
    return 10 * np.log10(255 ** 2 / max(difference.mean(), 1e-9))


def read_audio(path, stream=0):
    raw = subprocess.run([find_tool("ffmpeg"), "-v", "error", "-i", str(path), "-map",
                          f"0:a:{stream}", "-ac", "1", "-ar", "48000", "-f", "s16le",
                          "-af", "aresample=async=1:first_pts=0", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.int16) / 32768


def beep_times(samples):
    """Start times of the loud beeps in seconds."""
    window = 48  # 1 ms
    level = np.abs(samples[:len(samples) // window * window]).reshape(-1, window).max(1) > 0.25
    starts = np.flatnonzero(level & ~np.concatenate(([False], level[:-1])))
    keep = [s for i, s in enumerate(starts) if i == 0 or s - starts[i - 1] > 300]
    return np.array(keep) / 1000


def flash_times(path):
    """Presentation times at which the corner flash begins, from real timestamps."""
    out = subprocess.run([find_tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(path)],
                         check=True, capture_output=True, text=True).stdout
    pts = [float(line.strip().strip(",")) for line in out.splitlines() if line.strip(", \n")]
    lit = [f[2:12, 2:12].mean() > 128 for f in read_frames(path)]
    return np.array([pts[i] for i in range(len(lit)) if lit[i] and (i == 0 or not lit[i - 1])])


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])
