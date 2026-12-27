"""Generates copyright-free sample footage: used by "Create sample video", tests and self-test.

The scene has a detailed background that can pan, a ball that crosses the picture,
burned-in captions, and once per second a white flash in the top left corner together with a
beep, which makes audio synchronisation measurable.
"""

from __future__ import annotations

import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .errors import FFmpegError
from .video.ffmpeg import NO_WINDOW, find_tool, tail

RATE = 48000


@dataclass(frozen=True)
class Scene:
    width: int = 640
    height: int = 360
    fps: str = "25"
    frames: int = 75
    pan: float = 3.0       # background movement in pixels per frame
    ball: bool = True
    caption: bool = True
    seed: int = 7

    @property
    def rate(self) -> float:
        num, _, den = self.fps.partition("/")
        return float(num) / float(den or 1)

    def background(self) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        w = self.width + int(abs(self.pan) * self.frames) + 2
        h = self.height
        y = np.linspace(0, 1, h)[:, None, None]
        image = np.array([150, 110, 70]) * (1 - y) + np.array([60, 90, 80]) * y
        image = np.broadcast_to(image, (h, w, 3)).astype(np.float32).copy()
        for cell, amount in ((6, 18), (24, 30), (90, 40)):
            noise = rng.random((h // cell + 2, w // cell + 2, 3)).astype(np.float32) - 0.5
            image += cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC) * amount
        image = np.clip(image, 0, 255).astype(np.uint8)
        unit = h // 12
        for i, x in enumerate(range(unit, w, 3 * unit)):
            top = h - unit * (3 + i * 5 % 6)
            color = tuple(int(v) for v in rng.integers(40, 200, 3))
            cv2.rectangle(image, (x, top), (x + 2 * unit, h - unit), color, -1)
            for wy in range(top + unit // 3, h - unit, unit):
                cv2.rectangle(image, (x + unit // 3, wy), (x + unit, wy + unit // 2),
                              (90, 200, 230), -1)
        return image

    def ball_position(self, t: int) -> tuple[int, int, int]:
        radius = self.height // 10
        span = self.width - 4 * radius
        x = 2 * radius + span * t / max(1, self.frames - 1)
        y = self.height * (0.38 + 0.06 * np.sin(t / 9))
        return int(round(x)), int(round(y)), radius

    def caption_box(self) -> tuple[int, int, int, int]:
        h, w = self.height, self.width
        return int(w * 0.18), int(h * 0.80), int(w * 0.82), int(h * 0.94)

    def flash(self, t: int) -> bool:
        return t % round(self.rate) < 2

    def clean_frame(self, background: np.ndarray, t: int) -> np.ndarray:
        """The frame as it should look after perfect cleanup."""
        x = int(round(abs(self.pan) * t))
        frame = background[:, x:x + self.width].copy()
        size = self.height // 9
        frame[:size, :size] = 255 if self.flash(t) else 0
        return frame

    def frame(self, background: np.ndarray, t: int) -> np.ndarray:
        frame = self.clean_frame(background, t)
        if self.ball:
            x, y, r = self.ball_position(t)
            cv2.circle(frame, (x, y), r, (30, 30, 210), -1, cv2.LINE_AA)
            cv2.circle(frame, (x - r // 3, y - r // 3), r // 4, (190, 190, 255), -1, cv2.LINE_AA)
        if self.caption:
            x0, y0, _, y1 = self.caption_box()
            scale = self.height / 400
            text = "Sample caption one" if t < self.frames // 2 else "Another line of text"
            origin = (x0 + 8, (y0 + y1) // 2 + int(10 * scale))
            cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0),
                        max(3, int(5 * scale)), cv2.LINE_AA)
            cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_DUPLEX, scale, (255, 255, 255),
                        max(1, int(2 * scale)), cv2.LINE_AA)
        return frame

    def clean_frames(self) -> list[np.ndarray]:
        background = self.background()
        return [self.clean_frame(background, t) for t in range(self.frames)]


def write_beeps(path: Path, seconds: float, interval: float) -> None:
    """Quiet hum with a loud 80 ms beep starting at every multiple of ``interval``."""
    t = np.arange(int(seconds * RATE)) / RATE
    signal = 0.01 * np.sin(2 * np.pi * 110 * t)
    beep = (t % interval) < 0.08
    signal[beep] = 0.7 * np.sin(2 * np.pi * 1000 * t[beep])
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(np.repeat((signal * 32767).astype(np.int16), 2).tobytes())


def create_video(path: Path, scene: Scene | None = None, codec: tuple[str, ...] = (),
                 audio: tuple[str, ...] | None = ("-c:a", "aac", "-b:a", "128k")) -> Path:
    """Render ``scene`` to ``path``. ``audio=None`` makes a silent video."""
    scene = scene or Scene()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    codec = codec or ("-c:v", "libx264", "-crf", "14", "-preset", "veryfast")
    command = [find_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{scene.width}x{scene.height}",
               "-r", scene.fps, "-i", "-"]
    sound = path.with_name(path.stem + "_audio.wav")
    if audio is not None:
        write_beeps(sound, scene.frames / scene.rate, round(scene.rate) / scene.rate)
        command += ["-i", str(sound), *audio]
    command += ["-vf", "scale=out_color_matrix=smpte170m:out_range=tv"
                ":flags=bicubic+accurate_rnd+full_chroma_int,format=yuv420p",
                *codec, str(path)]
    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                                   **NO_WINDOW)
        background = scene.background()
        try:
            for t in range(scene.frames):
                process.stdin.write(scene.frame(background, t).tobytes())
        except OSError:
            pass  # ffmpeg stopped early; its own message is reported below
        _, errors = process.communicate()
        if process.returncode != 0:
            raise FFmpegError("The sample video could not be created.", tail(errors))
    finally:
        sound.unlink(missing_ok=True)
    return path
