"""Streaming frame access through ffmpeg.

Every component uses the same definition of "frame n": the n-th frame of the
video on its constant-rate timeline, already rotated for display, as BGR uint8.
"""

from __future__ import annotations

import subprocess
import threading
from collections import OrderedDict, deque
from collections.abc import Iterator

import numpy as np

from ..errors import FFmpegError
from .ffmpeg import NO_WINDOW, find_tool, tail
from .probe import VideoInfo


def input_matrix(info: VideoInfo) -> str:
    """Name of the YUV matrix for swscale; untagged HD footage is BT.709 by convention."""
    # BT.470BG and SMPTE 170M use the same matrix; FFmpeg 7 only accepts the second name.
    known = {"bt709": "bt709", "smpte170m": "smpte170m", "bt470bg": "smpte170m", "fcc": "fcc",
             "smpte240m": "smpte240m", "bt2020nc": "bt2020", "bt2020c": "bt2020"}
    return known.get(info.color_space, "bt709" if info.height >= 720 else "smpte170m")


class FrameReader:
    """Iterate over frames [start, stop) without ever holding more than one in memory."""

    def __init__(self, info: VideoInfo, start: int = 0, stop: int | None = None,
                 scale: tuple[int, int] | None = None):
        self.info = info
        self.start = max(0, start)
        self.stop = info.frame_count if stop is None else min(stop, info.frame_count)
        self.width, self.height = scale or (info.width, info.height)
        self._frame_bytes = self.width * self.height * 3
        filters = []
        if info.variable_fps:
            first = 0 if self.start else info.video_offset
            filters.append(f"fps={info.rate}:start_time={first}")
        filters.append(f"scale={self.width}:{self.height}:flags=bicubic+accurate_rnd+full_chroma_int"
                       f":in_color_matrix={input_matrix(info)}")
        command = [find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error"]
        if self.start:
            # Aim half a frame early: -ss drops frames before the target exactly.
            seconds = info.video_offset + (self.start - 0.5) / info.fps
            command += ["-ss", f"{seconds:.6f}"]
        command += ["-i", info.path, "-map", f"0:{info.video_index}", "-an", "-sn", "-dn",
                    "-vf", ",".join(filters), "-fps_mode", "passthrough",
                    "-frames:v", str(max(0, self.stop - self.start)),
                    "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        try:
            self._process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                bufsize=self._frame_bytes, **NO_WINDOW)
        except OSError as exc:
            raise FFmpegError("The video could not be read: FFmpeg did not start.",
                              str(exc)) from exc
        self._errors: deque[bytes] = deque(maxlen=50)
        self._drain = threading.Thread(target=self._read_errors, daemon=True)
        self._drain.start()
        self.position = self.start

    def _read_errors(self) -> None:
        for line in self._process.stderr:
            self._errors.append(line)

    def read(self) -> np.ndarray | None:
        """Next frame, or None at the end. A decoder crash raises instead of ending quietly."""
        if self.position >= self.stop:
            return None
        data = self._process.stdout.read(self._frame_bytes)
        if len(data) == self._frame_bytes:
            self.position += 1
            return np.frombuffer(data, np.uint8).reshape(self.height, self.width, 3).copy()
        code = self._process.wait()
        self._drain.join(timeout=5)
        if code != 0 or data:
            raise FFmpegError(f"The video could not be decoded after frame {self.position}.",
                              tail(b"".join(self._errors)))
        return None

    @property
    def warnings(self) -> str:
        return tail(b"".join(self._errors))

    def __iter__(self) -> Iterator[np.ndarray]:
        while (frame := self.read()) is not None:
            yield frame

    def close(self) -> None:
        if self._process.poll() is None:
            self._process.kill()
        self._process.stdout.close()
        self._process.wait()
        self._drain.join(timeout=5)
        self._process.stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


class FrameCache:
    """Random access for previews: keeps a decoder open and a small LRU of recent frames."""

    def __init__(self, info: VideoInfo, scale: tuple[int, int] | None = None, capacity: int = 48,
                 skip_ahead: int = 24):
        self.info, self.scale = info, scale
        self.capacity, self.skip_ahead = capacity, skip_ahead
        self._frames: OrderedDict[int, np.ndarray] = OrderedDict()
        self._reader: FrameReader | None = None

    def get(self, index: int) -> np.ndarray | None:
        index = min(max(index, 0), self.info.frame_count - 1)
        if index in self._frames:
            self._frames.move_to_end(index)
            return self._frames[index]
        reader = self._reader
        if reader is None or not reader.position <= index <= reader.position + self.skip_ahead:
            self.close()
            reader = self._reader = FrameReader(self.info, index, scale=self.scale)
        while reader.position <= index:
            position = reader.position
            frame = reader.read()
            if frame is None:
                return None
            self._frames[position] = frame
            if len(self._frames) > self.capacity:
                self._frames.popitem(last=False)
        return self._frames[index]

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None
