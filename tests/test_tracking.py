import cv2
import numpy as np
import pytest
from conftest import SCENE

from cleanframe.masks.region import Region
from cleanframe.samplefootage import Scene, create_video
from cleanframe.tracking.tracker import track_region
from cleanframe.video.probe import probe


def ball_mask(scene, t, grow=2):
    mask = np.zeros((scene.height, scene.width), np.uint8)
    x, y, r = scene.ball_position(t)
    cv2.circle(mask, (x, y), r + grow, 255, -1)
    return mask


class TexturedScene(Scene):
    """The ball gets a pattern, as real objects have, so there is something to follow."""

    def frame(self, background, t):
        frame = self.clean_frame(background, t)
        x, y, r = self.ball_position(t)
        yy, xx = np.mgrid[-r:r, -r:r]
        rng = np.random.default_rng(3)  # irregular on purpose: a repeating pattern is ambiguous
        patch = cv2.resize(rng.integers(0, 255, (9, 9, 3), np.uint8), (2 * r, 2 * r),
                           interpolation=cv2.INTER_CUBIC)
        inside = xx ** 2 + yy ** 2 < r * r
        frame[y - r:y + r, x - r:x + r][inside] = patch[inside]
        return frame


@pytest.fixture(scope="module")
def moving(tmp_path_factory):
    scene = TexturedScene(width=480, height=270, frames=50, pan=2)
    return scene, create_video(tmp_path_factory.mktemp("track") / "ball.mp4", scene, audio=None)


@pytest.mark.parametrize("start,stop", [(5, 45), (45, 5)], ids=["forward", "backward"])
def test_tracks_a_moving_object(moving, start, stop):
    scene, path = moving
    steps = []
    result = track_region(probe(path), ball_mask(scene, start), start, stop, steps.append)
    assert result.completed, result.reason
    direction = 1 if stop > start else -1
    assert [s.frame for s in steps] == list(range(start + direction, stop + direction, direction))
    x0, y0, _ = scene.ball_position(start)
    for step in steps[::8] + steps[-1:]:
        x, y, _ = step.matrix @ [x0, y0, 1]
        tx, ty, _ = scene.ball_position(step.frame)
        assert np.hypot(x - tx, y - ty) < 3, step.frame
    assert min(s.confidence for s in steps) > 0.35


def test_scene_cut_stops_tracking_with_a_reason(moving, tmp_path):
    scene, _ = moving

    class Cut(TexturedScene):
        def frame(self, background, t):
            if t < 20:
                return super().frame(background, t)
            size = (self.height, self.width, 3)
            return np.random.default_rng(t).integers(0, 255, size, np.uint8)

    cut = Cut(**scene.__dict__)
    path = create_video(tmp_path / "cut.mp4", cut, audio=None)
    result = track_region(probe(path), ball_mask(scene, 5), 5, 45, lambda _s: None)
    assert not result.completed and result.last_frame == 19 and result.reason


def test_flat_region_is_refused(tmp_path):
    class Flat(Scene):
        def frame(self, background, t):
            return np.full((self.height, self.width, 3), 120, np.uint8)

    path = create_video(tmp_path / "flat.mp4", Flat(width=320, height=180, frames=10), audio=None)
    result = track_region(probe(path), ball_mask(SCENE, 0), 0, 9, lambda _s: None)
    assert not result.completed and "too little detail" in result.reason


def test_tracked_region_follows_after_storing(moving):
    from cleanframe.tracking.apply import store_step
    scene, path = moving
    region = Region("Ball", scene.width, scene.height, grow=0)
    region.set_mask(5, ball_mask(scene, 5))
    start = region.transform(5, 5)
    assert np.allclose(start, np.eye(3))
    origin = region.pose_at(5)
    track_region(probe(path), region.mask_at(5), 5, 40,
                 lambda s: store_step(region, origin, 5, s))
    truth, mask = ball_mask(scene, 40) > 0, region.mask_at(40) > 0
    assert (truth & mask).sum() / (truth | mask).sum() > 0.8
