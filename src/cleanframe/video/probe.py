"""Reading and validating video metadata."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from ..errors import InvalidVideoError
from .ffmpeg import NO_WINDOW, find_tool, run_ffmpeg, tail

VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")


@dataclass(frozen=True)
class AudioStream:
    index: int
    codec: str
    channels: int
    sample_rate: int
    language: str = ""
    start_time: float = 0.0
    duration: float = 0.0


@dataclass(frozen=True)
class VideoInfo:
    path: str
    container: str
    codec: str
    pixel_format: str
    width: int            # as displayed, after applying rotation metadata
    height: int
    rotation: int
    sar: str              # sample aspect ratio, e.g. "1:1"
    fps_num: int
    fps_den: int
    variable_fps: bool
    duration: float       # of the video stream, in seconds
    frame_count: int      # on the constant-rate timeline used throughout the program
    video_index: int
    video_offset: float   # start of video relative to the start of the file
    size_bytes: int
    bit_rate: int
    color_space: str
    color_primaries: str
    color_transfer: str
    color_range: str
    audio: tuple[AudioStream, ...] = ()

    @property
    def fps(self) -> float:
        return self.fps_num / self.fps_den

    @property
    def rate(self) -> str:
        return f"{self.fps_num}/{self.fps_den}"

    @property
    def is_hdr(self) -> bool:
        return self.color_transfer in ("smpte2084", "arib-std-b67")

    @property
    def is_high_bit_depth(self) -> bool:
        return any(t in self.pixel_format for t in ("10", "12", "16")) \
            and not self.pixel_format.startswith("yuvj")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> VideoInfo:
        data = dict(data)
        data["audio"] = tuple(AudioStream(**a) for a in data.get("audio", ()))
        return cls(**data)


def _fraction(text: str | None) -> Fraction:
    try:
        value = Fraction(text or "0")
        return value if 0 < value <= 1000 else Fraction(0)
    except (ValueError, ZeroDivisionError):
        return Fraction(0)


def _float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _rotation(stream: dict) -> int:
    for side in stream.get("side_data_list", []):
        if "rotation" in side:
            return int(round(_float(side["rotation"]))) % 360
    return int(_float(stream.get("tags", {}).get("rotate", 0))) % 360


def run_ffprobe(path: str, *args: str) -> dict:
    command = [find_tool("ffprobe"), "-v", "error", "-of", "json", *args, path]
    try:
        done = subprocess.run(command, capture_output=True, timeout=120, **NO_WINDOW)
    except subprocess.TimeoutExpired as exc:
        raise InvalidVideoError("Reading this file took too long.", str(exc)) from exc
    name = os.path.basename(path)
    if done.returncode != 0:
        raise InvalidVideoError(
            f"“{name}” could not be opened. The file is damaged or not a supported video.",
            tail(done.stderr))
    try:
        return json.loads(done.stdout or b"{}")
    except ValueError as exc:
        raise InvalidVideoError(f"“{name}” could not be analysed.", str(exc)) from exc


def probe(path: str | Path, check_decode: bool = True) -> VideoInfo:
    """Inspect a video. Raises InvalidVideoError with a readable reason if it is unusable."""
    path = str(Path(path).absolute())
    name = os.path.basename(path)
    if not os.path.isfile(path):
        raise InvalidVideoError(f"“{name}” was not found. It may have been moved or deleted.", path)
    if os.path.getsize(path) == 0:
        raise InvalidVideoError(f"“{name}” is empty (0 bytes).", path)
    data = run_ffprobe(path, "-show_streams", "-show_format")
    streams, container = data.get("streams", []), data.get("format", {})
    videos = [s for s in streams if s.get("codec_type") == "video"
              and not s.get("disposition", {}).get("attached_pic")]
    if not videos:
        raise InvalidVideoError(f"“{name}” does not contain a video track.", path)
    v = videos[0]
    width, height = int(v.get("width") or 0), int(v.get("height") or 0)
    if width < 16 or height < 16:
        raise InvalidVideoError(f"“{name}” has an invalid picture size ({width} × {height}).")
    average, nominal = _fraction(v.get("avg_frame_rate")), _fraction(v.get("r_frame_rate"))
    rate = average or nominal
    if not rate:
        raise InvalidVideoError(f"The frame rate of “{name}” could not be determined.")

    file_start = _float(container.get("start_time"))
    duration = _float(v.get("duration"))
    if not duration:
        tag = v.get("tags", {}).get("DURATION", "")  # Matroska: 00:00:05.005000000
        try:
            hours, minutes, seconds = tag.split(":")
            duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
            duration -= max(0.0, _float(v.get("start_time")) - file_start)  # it is the end time
        except ValueError:
            duration = _float(container.get("duration"))
    count = int(v.get("nb_frames") or 0)
    if not count:  # Matroska and WebM do not store it, and hide variable frame rates
        counted = run_ffprobe(path, "-select_streams", str(v["index"]), "-count_packets",
                              "-show_entries", "stream=nb_read_packets")
        count = int(_float(counted.get("streams", [{}])[0].get("nb_read_packets")))
        if count > 1 and duration > 0:
            measured = Fraction(count / duration).limit_denominator(100_000)
            if abs(float(measured / rate) - 1) > max(0.02, 2 / count):
                average = measured
    # Containers with coarse timestamps report e.g. 2997/100 for 30000/1001.
    variable = bool(average and nominal) and abs(float(average / nominal) - 1) > 0.005
    if not variable:
        rate = nominal or rate
    else:
        # Prefer the nominal rate, which keeps every frame, unless it is just the timer's
        # resolution; then use the closest common rate to the average.
        common = [Fraction(n, d) for n, d in ((24000, 1001), (24, 1), (25, 1), (30000, 1001),
                                             (30, 1), (50, 1), (60000, 1001), (60, 1))]
        if average < nominal <= 61:
            rate = nominal
        else:
            best = min(common, key=lambda c: abs(float(c - average)))
            close = abs(float(best / average) - 1) < 0.02
            rate = best if close else average.limit_denominator(1001)
        count = max(1, round(duration * rate))
    if duration <= 0:
        duration = float(count / rate)
        if count <= 1:
            raise InvalidVideoError(
                f"The length of “{name}” could not be determined. The file may be incomplete.")
    rotation = _rotation(v)
    if rotation in (90, 270):
        width, height = height, width
    sar = v.get("sample_aspect_ratio") or "1:1"
    if sar.startswith("0") or sar.endswith(":0"):
        sar = "1:1"
    if rotation in (90, 270):
        sar = ":".join(reversed(sar.split(":")))
    audio = tuple(AudioStream(
        s["index"], s.get("codec_name", "unknown"), int(s.get("channels") or 0),
        int(s.get("sample_rate") or 0), s.get("tags", {}).get("language", ""),
        _float(s.get("start_time")) - file_start, _float(s.get("duration")))
        for s in streams if s.get("codec_type") == "audio" and int(s.get("channels") or 0) > 0)
    info = VideoInfo(
        path=path, container=container.get("format_long_name", container.get("format_name", "")),
        codec=v.get("codec_name", "unknown"), pixel_format=v.get("pix_fmt", ""),
        width=width, height=height, rotation=rotation, sar=sar,
        fps_num=rate.numerator, fps_den=rate.denominator, variable_fps=variable,
        duration=duration, frame_count=count, video_index=v["index"],
        video_offset=max(0.0, _float(v.get("start_time")) - file_start),
        size_bytes=os.path.getsize(path), bit_rate=int(_float(container.get("bit_rate"))),
        color_space=v.get("color_space", ""), color_primaries=v.get("color_primaries", ""),
        color_transfer=v.get("color_transfer", ""), color_range=v.get("color_range", ""),
        audio=audio)
    if check_decode:
        try:
            run_ffmpeg(["-xerror", "-i", path, "-map", f"0:{info.video_index}", "-frames:v", "1",
                        "-f", "null", "-"], "Decoding the first frame", timeout=120)
        except Exception as exc:
            raise InvalidVideoError(
                f"“{name}” was recognised, but its video ({info.codec}) could not be decoded. "
                "The file may be damaged.", getattr(exc, "detail", str(exc))) from exc
    return info
