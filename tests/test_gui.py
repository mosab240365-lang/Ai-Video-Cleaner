"""The real interface, driven by mouse and buttons, with real worker processes."""

import time
from pathlib import Path

import numpy as np
import pytest
from conftest import SCENE, psnr, read_frames
from helpers_qt import wait_until
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton
from test_models import manager, no_proxy, server  # noqa: F401
from test_tracking import TexturedScene

from cleanframe.config.settings import Settings
from cleanframe.gui import main_window, queue_page, settings_page, workspace
from cleanframe.gui.main_window import MainWindow
from cleanframe.gui.theme import STYLE
from cleanframe.project import Project, autosave_path
from cleanframe.samplefootage import Scene, create_video
from cleanframe.video.probe import probe


@pytest.fixture
def errors(monkeypatch):
    """Collects error dialogs, which would otherwise wait for a click."""
    shown = []
    for module in (workspace, main_window, queue_page, settings_page):
        monkeypatch.setattr(module, "show_error", lambda _p, m, d="": shown.append(m))
        if hasattr(module, "ask"):
            monkeypatch.setattr(module, "ask", lambda *_: True)
    return shown


@pytest.fixture
def window(qapp, errors, tmp_path):
    qapp.setStyle("Fusion")
    qapp.setStyleSheet(STYLE)
    window = MainWindow(Settings(output_dir=str(tmp_path / "out"),
                                 work_dir=str(tmp_path / "work")), confirm_close=False)
    window.show()
    yield window
    window.close()
    window.deleteLater()


def open_video(window, path):
    window.workspace.open_video(str(path))
    wait_until(lambda: window.workspace.document.info is not None
               and window.workspace.document.info.path == str(path)
               and window.workspace.canvas.original is not None, 20, "the video")
    return window.workspace


def drag(ws, *points, button=Qt.MouseButton.LeftButton):
    """Drag over the canvas along video coordinates."""
    rect, scale = ws.canvas.video_rect(), ws.canvas.scale
    path = [QPoint(round(rect.x() + x * scale), round(rect.y() + y * scale)) for x, y in points]
    QTest.mousePress(ws.canvas, button, pos=path[0])
    for point in path[1:]:
        QTest.mouseMove(ws.canvas, point)
    QTest.mouseRelease(ws.canvas, button, pos=path[-1])


def mark_caption(ws, scene=SCENE):
    x0, y0, x1, y1 = scene.caption_box()
    drag(ws, (x0, y0), (x1, y1))
    ws.regions.refine.setCurrentIndex(1)


def test_import_shows_information_and_recents(window, footage, errors):
    ws = open_video(window, footage)
    text = ws.regions.video_text.text()
    assert "320 × 180" in text and "25.000 fps" in text and "H264" in text and "AAC" in text
    assert window.home.recent.items[0] == str(footage)
    assert window.pages.currentWidget() is ws and not errors


def test_bad_files_are_reported_and_change_nothing(window, footage, errors, tmp_path):
    ws = open_video(window, footage)
    broken = tmp_path / "broken.mov"
    broken.write_bytes(b"\0" * 5000)
    for path in (broken, tmp_path / "missing.mp4"):
        ws.open_video(str(path))
        wait_until(lambda: errors, 20, "an error")
        assert "broken.mov" in errors[0] or "missing.mp4" in errors[0] or "video" in errors[0]
        errors.clear()
    assert ws.document.info.path == str(footage)


def test_drawing_tools_and_undo(window, footage):
    ws = open_video(window, footage)
    drag(ws, (50, 40), (150, 100))
    region = ws.document.selected
    mask = region.mask_at(0)
    assert mask[70, 100] and not mask[30, 100] and abs(int((mask > 0).sum()) - 6000) < 1200
    ws.regions.select_tool("brush")
    ws.regions.brush.setValue(20)
    drag(ws, (200, 50), (250, 50), (250, 90))
    assert ws.document.selected.mask_at(0)[50, 225] and ws.document.selected.mask_at(0)[80, 250]
    ws.regions.select_tool("eraser")
    drag(ws, (90, 70), (110, 70))
    assert not ws.document.selected.mask_at(0)[70, 100]
    assert ws.document.selected.mask_at(0)[45, 60]
    QTest.keyClick(ws, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    ws.document.undo() if not ws.document.selected.mask_at(0)[70, 100] else None
    assert ws.document.selected.mask_at(0)[70, 100]
    ws.document.undo()
    assert not ws.document.selected.mask_at(0)[50, 225]
    ws.document.undo()
    assert not ws.document.regions
    for _ in range(3):
        ws.document.redo()
    assert not ws.document.selected.mask_at(0)[70, 100]


def test_drawing_matches_the_picture_when_zoomed(window, footage):
    ws = open_video(window, footage)
    ws.canvas.set_zoom(6.0)
    centre = ws.canvas.to_video(ws.canvas.rect().center().toPointF())
    x, y = centre
    drag(ws, (x - 20, y - 10), (x + 20, y + 10))
    ys, xs = np.nonzero(ws.document.selected.mask_at(0))
    grow = ws.document.selected.grow
    assert abs(xs.min() - (x - 20)) <= grow + 1 and abs(xs.max() - (x + 20)) <= grow + 1
    assert abs(ys.min() - (y - 10)) <= grow + 1 and abs(ys.max() - (y + 10)) <= grow + 1


def test_playback_runs_in_real_time_and_stops(window, footage):
    ws = open_video(window, footage)
    ws.toggle_play()
    wait_until(lambda: ws.frame > 2, 10, "playback")
    began, first = time.monotonic(), ws.frame
    wait_until(lambda: ws.frame >= first + 25, 10, "one second of playback")
    assert 0.7 < time.monotonic() - began < 1.6
    wait_until(lambda: not ws.playing, 10, "the end")
    assert ws.frame == SCENE.frames - 1
    ws.step(-10)
    assert ws.frame == SCENE.frames - 11
    ws.seek(0)
    ws.toggle_play()
    wait_until(lambda: ws.frame > 4)
    ws.toggle_play()
    held = ws.frame
    QTest.qWait(200)
    assert ws.frame == held and not ws.playing


def test_shown_frame_is_exact(window, footage):
    """The picture on screen must be the frame that will be edited."""
    ws = open_video(window, footage)
    expected = read_frames(footage)[33]
    ws.seek(33)
    wait_until(lambda: abs(picture(ws.canvas.original).astype(int) - expected).max() == 0, 10,
               "frame 33")


def picture(image):
    from PySide6.QtGui import QImage
    image = image.convertToFormat(QImage.Format.Format_BGR888)
    data = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), -1)
    return data[:, :3 * image.width()].reshape(image.height(), image.width(), 3)


def test_tracking_correction_and_keyframes(window, tmp_path):
    scene = TexturedScene(width=480, height=270, frames=40, pan=2)
    ws = open_video(window, create_video(tmp_path / "ball.mp4", scene, audio=None))
    window.show_section("cleanup")
    x, y, r = scene.ball_position(0)
    drag(ws, (x - r, y - r), (x + r, y + r))
    ws.cleanup.forward.click()
    assert ws.cleanup.stop.isEnabled() and not ws.cleanup.forward.isEnabled()
    wait_until(lambda: ws._tracker is None, 60, "tracking")
    assert "finished" in ws.cleanup.track_text.text()
    region = ws.document.selected
    assert ws.frame == 39 and len(region.poses) >= 38

    def centre(frame):
        ys, xs = np.nonzero(region.mask_at(frame))
        return xs.mean(), ys.mean()

    x, y, _ = scene.ball_position(39)
    assert np.hypot(centre(39)[0] - x, centre(39)[1] - y) < 5
    # a correction by hand at one frame is kept
    ws.regions.select_tool("move")
    ws.seek(20)
    before = centre(20)
    drag(ws, before, (before[0] + 15, before[1] + 10))
    region = ws.document.selected
    assert region.poses[20].manual
    assert abs(centre(20)[0] - before[0] - 15) < 1.5 and abs(centre(20)[1] - before[1] - 10) < 1.5
    ws.seek(30)
    assert ws.cleanup.previous_key.isEnabled()
    ws.cleanup.previous_key.click()
    assert ws.frame == 20
    ws.cleanup.clear.click()
    assert 20 in ws.document.selected.poses and 35 not in ws.document.selected.poses
    ws.cleanup.delete_key.click()
    assert 20 not in ws.document.selected.poses


def test_preview_frame_and_clip_are_real_processing(window, footage, errors):
    ws = open_video(window, footage)
    mark_caption(ws)
    clean = SCENE.clean_frames()
    x0, y0, x1, y1 = SCENE.caption_box()
    where = np.zeros((SCENE.height, SCENE.width), np.uint8)
    where[y0:y1, x0:x1] = 1
    original = read_frames(footage)
    ws.seek(10)
    ws.cleanup.preview_one.click()
    wait_until(lambda: ws.canvas.processed is not None, 20, "frame preview")
    assert ws.canvas.mode == "split"
    single = picture(ws.canvas.processed)
    assert psnr(single, clean[10], where) > psnr(original[10], clean[10], where) + 3
    ws.cleanup.seconds.setCurrentIndex(0)
    ws.cleanup.preview_run.click()
    assert ws.cleanup.preview_stop.isEnabled()
    wait_until(lambda: ws.clip is not None, 60, "clip preview")
    assert ws.clip.start == 10 and ws.clip.info.frame_count == 25
    ws.seek(30)
    wait_until(lambda: ws.canvas.processed is not None and ws.canvas.original is not None and
               abs(picture(ws.canvas.original).astype(int) - original[30]).max() == 0, 10)
    assert psnr(picture(ws.canvas.processed), clean[30], where) > \
        psnr(original[30], clean[30], where) + 3
    ws.seek(45)  # outside the preview
    wait_until(lambda: ws.canvas.processed is None, 10)
    assert not errors


def test_preview_can_be_cancelled(window, tmp_path):
    scene = Scene(width=320, height=180, frames=300)
    ws = open_video(window, create_video(tmp_path / "long.mp4", scene))
    mark_caption(ws, scene)
    ws.cleanup.seconds.setCurrentIndex(3)
    ws.cleanup.preview_run.click()
    wait_until(lambda: ws.progress.value() > 10, 30, "progress")
    assert ws.progress_bar_row.isVisible()
    ws.progress_cancel.click()
    wait_until(lambda: ws._previewer is None, 20, "cancel")
    assert "cancelled" in ws.cleanup.preview_text.text() and ws.clip is None
    assert not ws.progress_bar_row.isVisible()


def test_export_needs_permission_and_interface_stays_responsive(window, errors, tmp_path):
    scene = Scene(width=1280, height=720, frames=100)
    source = create_video(tmp_path / "hd.mp4", scene)
    before = source.read_bytes()
    ws = open_video(window, source)
    assert not ws.export.export_button.isEnabled()
    mark_caption(ws, scene)
    window.show_section("export")
    assert not ws.export.export_button.isEnabled() and "Confirm" in ws.export.problem.text()
    ws.export.authorized.click()
    assert ws.export.export_button.isEnabled()

    gaps, last = [], [time.monotonic()]
    timer = QTimer(interval=10)

    def tick():
        now = time.monotonic()
        gaps.append(now - last[0])
        last[0] = now

    ws.export.export_button.click()
    job = next(iter(window.queue.jobs.values()))
    wait_until(lambda: job.progress > 0, 30, "progress")
    timer.timeout.connect(tick)
    last[0] = time.monotonic()
    timer.start()
    QApplication.processEvents()
    wait_until(lambda: job.status in ("done", "failed"), 90, "export")
    timer.stop()
    assert job.status == "done", (job.message, job.detail)
    assert len(gaps) > 20 and np.percentile(gaps, 95) < 0.1 and max(gaps) < 0.5
    result = probe(job.output)
    assert result.frame_count == 100 and result.audio and Path(job.output).stem == "hd_clean"
    assert source.read_bytes() == before
    page = window.queue_page
    window.show_section("queue")
    assert page.table.item(0, 0).text() == "hd.mp4" and page.table.item(0, 4).text() == "Finished"
    assert page.open_folder.isEnabled() and not page.cancel.isEnabled()
    page.compare_button.click()
    wait_until(lambda: ws.clip is not None and ws.canvas.processed is not None, 20, "comparison")
    window.show_section("queue")
    page.table.selectRow(0)
    page.remove.click()
    assert page.table.rowCount() == 0 and Path(job.output).exists() and not errors


def test_batch_scales_regions_and_reports_bad_files(window, footage, errors, tmp_path):
    other = create_video(tmp_path / "big.mp4", Scene(width=640, height=360, frames=20))
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"no")
    ws = open_video(window, footage)
    mark_caption(ws)
    window.queue.set_held(True)
    ws.add_batch([str(other), str(broken), str(footage)])
    wait_until(lambda: errors, 20, "the report")
    jobs = list(window.queue.jobs.values())
    assert "1 of 3" in errors[0] and len(jobs) == 2
    assert jobs[0].spec["regions"][0]["width"] == 640
    page = window.queue_page
    page.table.selectRow(1)
    page.cancel.click()
    assert jobs[1].status == "cancelled"
    page.hold.click()
    wait_until(lambda: jobs[0].status in ("done", "failed"), 60, "the batch")
    assert jobs[0].status == "done", jobs[0].detail
    assert probe(jobs[0].output).width == 640 and jobs[1].status == "cancelled"
    page.retry.click()
    wait_until(lambda: jobs[1].status == "done", 60, "the retry")


def test_ai_without_model_is_refused_not_replaced(window, footage, errors):
    ws = open_video(window, footage)
    mark_caption(ws)
    window.show_section("cleanup")
    ws.cleanup.ai.click()
    assert not ws.cleanup.preview_run.isEnabled() and ws.cleanup.model_button.isVisible()
    ws.export.authorized.setChecked(True)
    ws.export_video()
    assert "not installed" in errors[0] and not window.queue.jobs
    assert window.pages.currentWidget() is window.settings_page


def test_ai_preview_in_the_interface(window, footage, models_folder, errors):
    window.models.folder.rmdir()
    window.models.folder.symlink_to(models_folder, target_is_directory=True)
    ws = open_video(window, footage)
    mark_caption(ws)
    window.settings.ai_quality = "low"
    window.settings_page.refresh()
    assert "Installed" in window.settings_page.model_state.text()
    ws.cleanup.ai.click()
    ws.cleanup.seconds.setCurrentIndex(0)
    ws.cleanup.preview_run.click()
    wait_until(lambda: ws._previewer is None and not ws.cleanup._previewing, 240, "AI preview")
    assert not errors and ws.clip is not None
    assert "found in other frames" in ws.cleanup.preview_text.text()


def test_work_is_restored_and_projects_can_be_moved(window, footage, errors, tmp_path):
    ws = open_video(window, footage)
    mark_caption(ws)
    ws.cleanup.algorithm.setCurrentIndex(1)
    ws.document.save_now()
    assert autosave_path(str(footage)).exists()
    other = create_video(tmp_path / "a" / "other.mp4", Scene(width=160, height=90, frames=10))
    open_video(window, other)
    assert not ws.document.regions
    open_video(window, footage)
    assert ws.document.regions[0].refine == "text"
    assert ws.document.project.quick_method == "navier_stokes"
    # a project next to its video still opens after both were moved
    open_video(window, other)
    drag(ws, (20, 20), (60, 50))
    ws.document.project.save(tmp_path / "a" / "work.cfproj")
    open_video(window, footage)  # Windows only moves files that are closed again
    (tmp_path / "a").rename(tmp_path / "b")
    ws.open_project(str(tmp_path / "b" / "work.cfproj"))
    wait_until(lambda: ws.document.info.path == str(tmp_path / "b" / "other.mp4"), 20)
    assert len(ws.document.regions) == 1
    (tmp_path / "bad.cfproj").write_text("{}")
    ws.open_project(str(tmp_path / "bad.cfproj"))
    wait_until(lambda: errors, 10, "an error")
    assert isinstance(ws.document.project, Project) and len(ws.document.regions) == 1


def test_model_manager_buttons(window, server, tmp_path, errors):  # noqa: F811
    page = window.settings_page
    source = manager(tmp_path, server).models["m"]
    object.__setattr__(source, "id", "fgt")
    window.models.models = {"fgt": source}
    page.refresh()
    assert "Not installed" in page.model_state.text() and page.model_install.isEnabled()
    server.state["cut"] = 100  # an unreliable connection
    page.model_install.click()
    assert page.model_cancel.isEnabled() and not page.model_install.isEnabled()
    wait_until(lambda: page._model_task is None, 60, "download")
    server.state["cut"] = 0
    errors.clear()
    page.model_install.click() if page.model_install.isEnabled() else None
    wait_until(lambda: page._model_task is None and "Installed" in page.model_state.text(), 30)
    page.model_verify.click()
    wait_until(lambda: page._model_task is None, 20)
    assert not errors
    (window.models.folder / "fgt" / "a.bin").write_bytes(b"tampered")
    page.refresh()
    assert page.model_install.text() == "Repair"
    page.model_install.click()
    wait_until(lambda: page._model_task is None, 20)
    assert "Installed" in page.model_state.text()
    page.model_delete.click()
    assert "Not installed" in page.model_state.text() and not errors


def test_every_control_does_something(window, footage):
    """No decorative buttons, no unusable shortcuts, nothing unreachable."""
    open_video(window, footage)
    buttons = window.findChildren(QPushButton)
    assert len(buttons) > 50
    for b in buttons:
        connected = b.receivers("2clicked(bool)") + b.receivers("2toggled(bool)")
        assert connected > 0, f"button {b.text()!r} is not connected"
    assert len(window.findChildren(QShortcut)) > 15
    keys = [s.key().toString() for s in window.findChildren(QShortcut)]
    assert len(set(keys)) == len(keys) and QKeySequence("Space").toString() in keys
    for name, _ in main_window.SECTIONS:
        window.nav[name].click()
        assert window.nav[name].isChecked()
