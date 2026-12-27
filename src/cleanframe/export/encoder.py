"""Encoding processed frames, joining segments, muxing audio and verifying the result."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..errors import DiskSpaceError, ExportError, FFmpegError, InvalidVideoError
from ..video.ffmpeg import NO_WINDOW, find_tool, has_encoder, run_ffmpeg, tail
from ..video.probe import VideoInfo, probe, run_ffprobe
from ..video.reader import input_matrix

log = logging.getLogger(__name__)

ENCODERS = {"h264": "libx264", "h265": "libx265"}
# Audio codecs that can be stored unchanged; everything else is converted to AAC.
COPY_AUDIO = {
    "mp4": {"aac", "mp3", "ac3", "eac3", "alac", "opus"},
    "mov": {"aac", "mp3", "ac3", "eac3", "alac", "pcm_s16le", "pcm_s16be", "pcm_s24le",
            "pcm_s24be"},
}
MIN_FREE_BYTES = 300 * 2 ** 20


@dataclass(frozen=True)
class ExportSettings:
    codec: str = "h264"
    container: str = "mp4"
    quality: int = 75        # 0 (small) to 100 (best)
    preset: str = "medium"
    keep_audio: bool = True

    def __post_init__(self):
        if self.codec not in ENCODERS or self.container not in COPY_AUDIO:
            raise ExportError(f"Unsupported export format {self.codec}/{self.container}.")

    @property
    def crf(self) -> int:
        """x264 at 75% is CRF 19 (visually lossless); x265 needs a higher number for the same."""
        crf = 34 - 0.2 * min(max(self.quality, 0), 100)
        return round(crf + (3 if self.codec == "h265" else 0))

    def to_dict(self) -> dict:
        return asdict(self)


def unique_path(path: Path) -> Path:
    """``path``, or ``path`` with a number appended if something is already there."""
    candidate, n = path, 2
    while candidate.exists():
        candidate = path.with_name(f"{path.stem} ({n}){path.suffix}")
        n += 1
    return candidate


def require_space(folder: Path, needed: int, purpose: str) -> None:
    probe_dir = folder
    while not probe_dir.exists() and probe_dir != probe_dir.parent:
        probe_dir = probe_dir.parent
    free = shutil.disk_usage(probe_dir).free
    if free < needed:
        raise DiskSpaceError(
            f"Not enough disk space for {purpose}: {needed / 1e9:.1f} GB needed on "
            f"{probe_dir.anchor or probe_dir}, {free / 1e9:.1f} GB free. Free some space or "
            "choose another folder in Settings.", str(folder))


def estimate_size(info: VideoInfo, frames: int, settings: ExportSettings) -> int:
    """Generous estimate of the encoded size in bytes."""
    bits = 0.25 * 2 ** ((settings.quality - 75) / 20)
    encoded = info.width * info.height * frames * bits / 8
    source = info.size_bytes * frames / max(1, info.frame_count)
    return int(max(encoded, source))


class SegmentWriter:
    """Encodes frames into one independently playable file, visible only once complete."""

    def __init__(self, path: Path, info: VideoInfo, settings: ExportSettings):
        encoder = ENCODERS[settings.codec]
        if not has_encoder(encoder):
            raise ExportError(f"This FFmpeg build cannot encode {settings.codec.upper()}. "
                              "Choose H.264 in the export settings.", encoder)
        self.path, self.temp = path, path.with_name("partial_" + path.name)
        self.frames = 0
        self.size = (info.height, info.width)
        matrix = input_matrix(info)
        filters = [f"scale=out_color_matrix={matrix}:out_range=tv"
                   ":flags=bicubic+accurate_rnd+full_chroma_int"]
        if info.width % 2 or info.height % 2:  # 4:2:0 needs even sizes
            filters.append("pad=ceil(iw/2)*2:ceil(ih/2)*2")
        filters += ["format=yuv420p", f"setsar={info.sar.replace(':', '/')}"]
        command = [
            find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{info.width}x{info.height}",
            "-r", info.rate, "-i", "-", "-vf", ",".join(filters),
            "-c:v", encoder, "-preset", settings.preset, "-crf", str(settings.crf)]
        for option, value in (("-colorspace", info.color_space),
                              ("-color_primaries", info.color_primaries),
                              ("-color_trc", info.color_transfer)):
            if value and value not in ("unknown", "reserved"):
                command += [option, value]
        command += ["-color_range", "tv"]
        if settings.codec == "h265":
            command += ["-tag:v", "hvc1", "-x265-params", "log-level=error:open-gop=0"]
        command += ["-video_track_timescale", str(timescale(info)), "-f", "mp4", str(self.temp)]
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                             **NO_WINDOW)
        except OSError as exc:
            raise FFmpegError("The encoder could not be started.", str(exc)) from exc
        self._errors: deque[bytes] = deque(maxlen=50)
        self._drain = threading.Thread(
            target=lambda: self._errors.extend(self._process.stderr), daemon=True)
        self._drain.start()

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != (*self.size, 3) or frame.dtype != np.uint8:
            raise ValueError(f"unexpected frame {frame.shape} {frame.dtype}")
        try:
            self._process.stdin.write(np.ascontiguousarray(frame).data)
        except OSError as exc:
            self._fail(exc)
        self.frames += 1

    def _fail(self, exc=None):
        self.abort()
        detail = tail(b"".join(self._errors)) or str(exc)
        if "no space left" in detail.lower():
            raise DiskSpaceError("The disk is full. Free some space and retry; finished parts "
                                 "are kept.", detail)
        raise FFmpegError("Encoding the video failed.", detail)

    def finish(self) -> None:
        try:
            self._process.stdin.close()
        except OSError as exc:
            self._fail(exc)
        code = self._process.wait()
        self._drain.join(timeout=5)
        if code != 0 or not self.temp.exists() or self.temp.stat().st_size == 0:
            self._fail(f"exit code {code}")
        self._process.stderr.close()
        os.replace(self.temp, self.path)

    def abort(self) -> None:
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait()
        self._drain.join(timeout=5)
        try:
            self._process.stdin.close()
        except OSError:
            pass
        self.temp.unlink(missing_ok=True)


def timescale(info: VideoInfo) -> int:
    """Ticks per second in which one frame is a whole number of ticks."""
    scale = info.fps_num
    while scale < 10_000:
        scale *= 2
    return scale


def assemble(info: VideoInfo, segments: list[tuple[Path, int]], output: Path,
             settings: ExportSettings, start: int = 0, whole: bool = True,
             checkpoint: Callable[[], None] = lambda: None) -> Path:
    """Join segments, add the original audio, verify, and move into place.

    ``segments`` are (file, frame count) pairs. Nothing appears under the final name
    unless every check has passed, and existing files are never replaced.
    """
    frames = sum(n for _, n in segments)
    if frames == 0:
        raise ExportError("No frames were produced, so there is nothing to export.")
    output.parent.mkdir(parents=True, exist_ok=True)
    require_space(output.parent, sum(p.stat().st_size for p, _ in segments) + MIN_FREE_BYTES,
                  "the finished video")
    handle, name = tempfile.mkstemp(prefix=".cleanframe-", suffix="." + settings.container,
                                    dir=output.parent)
    os.close(handle)
    partial = Path(name)
    listing = segments[0][0].with_name("segments.txt")
    lines = ["ffconcat version 1.0"]
    for path, count in segments:
        lines += [f"file '{path.name}'", f"duration {count * info.fps_den / info.fps_num:.9f}"]
    listing.write_text("\n".join(lines), "utf-8")

    args = ["-y"]
    if info.video_offset and whole:
        args += ["-itsoffset", f"{info.video_offset:.6f}"]
    args += ["-f", "concat", "-safe", "0", "-i", str(listing)]
    audio = info.audio if settings.keep_audio else ()
    if audio:
        if not whole:
            args += ["-ss", f"{info.video_offset + start / info.fps:.6f}",
                     "-t", f"{frames / info.fps:.6f}"]
        args += ["-i", info.path]
    args += ["-map", "0:v:0"]
    for i, stream in enumerate(audio):
        args += ["-map", f"1:{stream.index}"]
        if whole and stream.codec in COPY_AUDIO[settings.container]:
            args += [f"-c:a:{i}", "copy"]
        else:
            args += [f"-c:a:{i}", "aac", f"-b:a:{i}", f"{max(1, min(stream.channels, 6)) * 96}k"]
    if audio and whole:
        args += ["-map_metadata", "1", "-map_chapters", "1"]
    else:
        args += ["-map_metadata", "-1"]
    args += ["-c:v", "copy", "-video_track_timescale", str(timescale(info)),
             "-movflags", "+faststart", "-strict", "-2",
             "-f", settings.container, str(partial)]
    if settings.codec == "h265":
        args[-3:-3] = ["-tag:v", "hvc1"]
    try:
        checkpoint()
        run_ffmpeg(args, "Writing the finished video")
        checkpoint()
        verify(partial, info, frames, len(audio), settings)
        final = unique_path(output)
        os.rename(partial, final)
        os.chmod(final, 0o644)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    log.info("Exported %s (%d frames)", final, frames)
    return final


def verify(path: Path, info: VideoInfo, frames: int, audio_streams: int,
           settings: ExportSettings) -> None:
    """Confirm that the written file is what it should be, or raise ExportError."""
    try:
        result = probe(path)
        packets = run_ffprobe(str(path), "-select_streams", "v:0", "-count_packets",
                              "-show_entries", "stream=nb_read_packets")
        count = int(packets["streams"][0]["nb_read_packets"])
    except (InvalidVideoError, KeyError, IndexError, ValueError) as exc:
        raise ExportError("The exported file could not be verified and was discarded.",
                          getattr(exc, "detail", "") or repr(exc)) from exc
    problems = []
    if count != frames:
        problems.append(f"{count} frames instead of {frames}")
    if result.codec != {"h264": "h264", "h265": "hevc"}[settings.codec]:
        problems.append(f"video codec {result.codec}")
    even = (info.width + info.width % 2, info.height + info.height % 2)
    if (result.width, result.height) != even:
        problems.append(f"size {result.width}x{result.height} instead of {even[0]}x{even[1]}")
    if len(result.audio) != audio_streams:
        problems.append(f"{len(result.audio)} audio tracks instead of {audio_streams}")
    if abs(result.duration - frames / info.fps) > max(0.1, 2 / info.fps):
        problems.append(f"video lasts {result.duration:.3f}s instead of {frames / info.fps:.3f}s")
    if problems:
        raise ExportError("The exported file failed verification and was discarded.",
                          "; ".join(problems))
