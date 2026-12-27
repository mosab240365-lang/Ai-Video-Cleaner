"""Decoding for the preview player, and its sound."""

from __future__ import annotations

import logging
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QThread, QUrl, Signal
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QAudioOutput, QMediaDevices, QMediaPlayer

from ..errors import CleanFrameError
from ..video.ffmpeg import run_ffmpeg
from ..video.probe import VideoInfo
from ..video.reader import FrameCache, FrameReader
from .background import run_in_background

log = logging.getLogger(__name__)
PLAY_WIDTH = 1280  # decode size limit during playback; paused frames use full resolution


def to_qimage(frame: np.ndarray) -> QImage:
    height, width = frame.shape[:2]
    return QImage(frame.data, width, height, 3 * width, QImage.Format.Format_BGR888).copy()


@dataclass(frozen=True)
class ProcessedClip:
    """A processed file whose first frame corresponds to source frame ``start``."""

    info: VideoInfo
    start: int

    def index(self, frame: int) -> int | None:
        local = frame - self.start
        return local if 0 <= local < self.info.frame_count else None


class FrameEngine(QThread):
    """Delivers single frames on request and paced frames during playback."""

    frame_ready = Signal(int, object, object)  # frame number, QImage, QImage or None
    playback_started = Signal(int)
    playback_ended = Signal()
    failed = Signal(str, str)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._cond = threading.Condition()
        self._source: VideoInfo | None = None
        self._processed: ProcessedClip | None = None
        self._generation = 0
        self._wanted: int | None = None
        self._playing = False
        self._quit = False
        self._busy = False  # the interface has not yet drawn the last frame
        self._shift = 0.0

    # -- called from the interface thread --------------------------------------

    def set_source(self, info: VideoInfo | None, processed: ProcessedClip | None = None) -> None:
        with self._cond:
            self._source, self._processed = info, processed
            self._generation += 1
            self._playing, self._wanted, self._busy = False, None, False
            self._cond.notify()

    def set_processed(self, processed: ProcessedClip | None) -> None:
        with self._cond:
            self._processed = processed
            self._generation += 1
            self._cond.notify()

    def show_frame(self, index: int) -> None:
        """Request one frame. Only the latest request matters."""
        with self._cond:
            self._playing = False
            self._wanted = index
            self._cond.notify()

    def play(self, index: int) -> None:
        with self._cond:
            self._wanted, self._playing, self._busy, self._shift = index, True, False, 0.0
            self._cond.notify()

    def consumed(self) -> None:
        self._busy = False

    def adjust_clock(self, seconds: float) -> None:
        """Move playback time to stay with the sound."""
        with self._cond:
            self._shift += seconds

    def close(self) -> None:
        with self._cond:
            self._quit, self._playing = True, False
            self._cond.notify()
        self.wait(5000)

    # -- worker thread -----------------------------------------------------------

    def run(self) -> None:
        caches: list[FrameCache | None] = [None, None]
        generation = -1
        try:
            while True:
                with self._cond:
                    while not self._quit and self._wanted is None:
                        self._cond.wait()
                    if self._quit:
                        return
                    index, self._wanted = self._wanted, None
                    playing, source, processed = self._playing, self._source, self._processed
                    if generation != self._generation:
                        generation = self._generation
                        self._close(caches)
                if source is None:
                    continue
                try:
                    if playing:
                        self._close(caches)
                        self._play(source, processed, index, generation)
                        continue
                    if caches[0] is None:
                        caches[0] = FrameCache(source, capacity=self._capacity(source))
                        if processed:
                            caches[1] = FrameCache(processed.info,
                                                   capacity=self._capacity(source))
                    self._deliver(caches, processed, index)
                except CleanFrameError as exc:
                    self._close(caches)
                    self.failed.emit(exc.message, exc.detail)
        finally:
            self._close(caches)

    @staticmethod
    def _capacity(info: VideoInfo) -> int:
        """About 400 MB of cached frames, whatever their size."""
        return max(4, min(60, 400_000_000 // (info.width * info.height * 3)))

    @staticmethod
    def _close(caches) -> None:
        for i, cache in enumerate(caches):
            if cache is not None:
                cache.close()
                caches[i] = None

    def _deliver(self, caches, processed, index) -> None:
        frame = caches[0].get(index)
        if frame is None:
            return
        other = None
        if processed and (local := processed.index(index)) is not None:
            other = caches[1].get(local)
        self.frame_ready.emit(index, to_qimage(frame), None if other is None else to_qimage(other))

    def _play(self, source: VideoInfo, processed: ProcessedClip | None, start: int,
              generation: int) -> None:
        factor = min(1.0, PLAY_WIDTH / source.width)
        size = (max(2, round(source.width * factor)), max(2, round(source.height * factor)))
        second = None
        with FrameReader(source, start, scale=size) as reader:
            try:
                if processed and start < processed.start + processed.info.frame_count:
                    second = FrameReader(processed.info, max(0, start - processed.start),
                                         scale=size)
                began = None
                index = start
                while True:
                    frame = reader.read()
                    if frame is None:
                        break
                    other = second.read() if second and index >= processed.start else None
                    if began is None:
                        began = time.monotonic()
                        self.playback_started.emit(index)
                    due = began + (index - start) / source.fps
                    while (wait := due - self._shift - time.monotonic()) > 0:
                        with self._cond:
                            if self._stopped(generation):
                                return
                            self._cond.wait(min(wait, 0.05))
                    if self._stopped(generation):
                        return
                    late = -wait > 2 / source.fps
                    if not self._busy and not (late and index % 5):
                        self._busy = True
                        self.frame_ready.emit(index, to_qimage(frame),
                                              None if other is None else to_qimage(other))
                    index += 1
            finally:
                if second:
                    second.close()
        with self._cond:
            self._playing = False
        self.playback_ended.emit()

    def _stopped(self, generation: int) -> bool:
        return self._quit or not self._playing or generation != self._generation


class AudioTrack(QObject):
    """Sound of the source video. Silently absent where there is no sound device."""

    ready_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._folder = tempfile.TemporaryDirectory(prefix="cleanframe-audio-",
                                                   ignore_cleanup_errors=True)
        self._count = 0
        self._task = None
        self.ready = False
        self._player = self._output = None
        if QMediaDevices.audioOutputs():
            self._player = QMediaPlayer(self)
            self._output = QAudioOutput(self)
            self._player.setAudioOutput(self._output)

    @property
    def available(self) -> bool:
        return self._player is not None

    def load(self, info: VideoInfo | None) -> None:
        self._set_ready(False)
        if self._player is None:
            return
        self._player.setSource(QUrl())
        if info is None or not info.audio:
            return
        self._count += 1
        number = self._count
        target = Path(self._folder.name) / f"audio_{number}.mka"
        # Shift the sound so that its position 0 is the first video frame.
        shift = ["-ss", f"{info.video_offset:.6f}"] if info.video_offset else []

        def extract(_task):
            base = [*shift, "-i", info.path, "-map", f"0:{info.audio[0].index}", "-vn"]
            try:
                run_ffmpeg(["-y", *base, "-c:a", "copy", str(target)], "Reading the sound")
            except CleanFrameError:
                run_ffmpeg(["-y", *base, "-c:a", "aac", str(target)], "Reading the sound")
            return target

        def loaded(path):
            if number == self._count:
                self._player.setSource(QUrl.fromLocalFile(str(path)))
                self._set_ready(True)

        self._task = run_in_background(extract, loaded, lambda m, d: log.warning("%s %s", m, d))

    def _set_ready(self, ready: bool) -> None:
        self.ready = ready
        self.ready_changed.emit(ready)

    def set_volume(self, percent: int) -> None:
        if self._output is not None:
            self._output.setVolume((percent / 100) ** 2)

    def play(self, seconds: float) -> None:
        if self.ready:
            self._player.setPosition(int(seconds * 1000))
            self._player.play()

    def pause(self) -> None:
        if self._player is not None:
            self._player.pause()

    def position(self) -> float | None:
        """Playback time in seconds while sound is playing."""
        if self.ready and self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            return self._player.position() / 1000
        return None

    def close(self) -> None:
        self._count += 1
        if self._player is not None:
            self._player.stop()
            self._player.setSource(QUrl())
        self._folder.cleanup()
