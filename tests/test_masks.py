import cv2
import numpy as np
import pytest
from conftest import SCENE

from cleanframe.cleanup.quick import quick_inpaint
from cleanframe.cleanup.tiles import plan_tiles
from cleanframe.masks.combine import combined_mask, text_strokes
from cleanframe.masks.region import (
    Pose,
    Region,
    rectangle_stamp,
    scale_regions,
    stroke_stamp,
)
from cleanframe.samplefootage import Scene

W, H = 320, 180


def region(**kwargs):
    r = Region("Test", W, H, grow=0, **kwargs)
    r.set_mask(0, rectangle_stamp(W, H, 100, 50, 140, 80))
    return r


def test_rectangle_brush_and_eraser():
    r = region()
    assert cv2.countNonZero(r.mask_at(0)) == 40 * 30
    r.edit_mask(0, stroke_stamp(W, H, [(200, 100), (240, 100)], 10), erase=False)
    mask = r.mask_at(0)
    assert mask[100, 220] == 255 and mask[60, 120] == 255
    r.edit_mask(0, stroke_stamp(W, H, [(120, 65)], 12), erase=True)
    mask = r.mask_at(0)
    assert mask[65, 120] == 0 and mask[52, 102] == 255


def test_rectangle_drawn_backwards_and_outside_the_picture():
    stamp = rectangle_stamp(W, H, 340, 200, 300, 170)
    assert cv2.boundingRect(stamp) == (300, 170, 20, 10)


def test_active_range_and_disabled():
    r = region(first_frame=5, last_frame=10)
    assert [r.mask_at(f).any() for f in (4, 5, 10, 11)] == [False, True, True, False]
    r.enabled = False
    assert not r.mask_at(7).any()


def test_poses_are_interpolated_and_mask_keys_split_edits():
    r = region()
    r.set_pose(0, Pose())
    r.set_pose(10, Pose(dx=50, dy=20))
    assert cv2.boundingRect(r.mask_at(5)) == pytest.approx((125, 60, 40, 30), abs=1)
    r.add_mask_key(10)
    r.edit_mask(10, rectangle_stamp(W, H, 0, 0, 20, 20), erase=False)
    assert r.mask_at(10)[5, 5] == 255 and not r.mask_at(5)[:20, :20].any()
    assert cv2.boundingRect(r.mask_at(5)) == pytest.approx((125, 60, 40, 30), abs=1)


def test_painting_on_a_moved_frame_lands_under_the_cursor():
    r = region()
    r.set_pose(0, Pose())
    r.set_pose(10, Pose(dx=50, dy=20, scale=1.3))
    r.edit_mask(10, stroke_stamp(W, H, [(250, 150)], 12), erase=False)
    assert r.mask_at(10)[150, 250] == 255


def test_moving_a_static_region_moves_it_everywhere():
    r = region()
    r.move(7, 15, -5)
    assert cv2.boundingRect(r.mask_at(0)) == (115, 45, 40, 30)
    assert not r.poses


def test_clear_tracking_keeps_manual_keyframes():
    r = region()
    r.poses = {0: Pose(), 1: Pose(1, 0, manual=False), 2: Pose(2, 0, manual=False), 3: Pose(9, 9)}
    r.clear_tracking(start=2)
    assert sorted(r.poses) == [0, 1, 3]


def test_region_round_trip_and_scaling():
    r = region(refine="text", last_frame=40)
    r.set_pose(3, Pose(4, 5, 1.1, 0.2, False))
    copy = Region.from_dict(r.to_dict())
    assert copy.to_dict() == r.to_dict()
    assert np.array_equal(copy.mask_at(3), r.mask_at(3))
    big = scale_regions([r], 640, 360)[0]
    assert cv2.boundingRect(big.mask_at(0, ignore_range=True)) == pytest.approx(
        [2 * v for v in cv2.boundingRect(r.mask_at(0, ignore_range=True))], abs=3)


def test_text_mode_finds_caption_strokes_only():
    background = SCENE.background()
    dirty, clean = SCENE.frame(background, 5), SCENE.clean_frame(background, 5)
    x0, y0, x1, y1 = SCENE.caption_box()
    area = rectangle_stamp(W, H, x0, y0, x1, y1)
    strokes = text_strokes(dirty, area)
    changed = np.abs(dirty.astype(int) - clean).max(2) > 20
    changed &= area > 0
    assert (strokes[changed] > 0).mean() > 0.995
    assert np.count_nonzero(strokes) < 0.75 * np.count_nonzero(area)
    outside = cv2.connectedComponentsWithStats((strokes == 0).astype(np.uint8), connectivity=4)[2]
    assert outside[1:, cv2.CC_STAT_AREA].min() > 50, "pinholes inside letters"


def test_text_mode_ignores_pictures_without_text():
    flat = np.full((H, W, 3), 90, np.uint8)
    assert not text_strokes(flat, rectangle_stamp(W, H, 50, 100, 250, 150)).any()


def test_combined_mask_unites_regions():
    a, b = region(), region()
    b.move(0, 100, 0)
    mask = combined_mask([a, b], 0, np.zeros((H, W, 3), np.uint8))
    assert cv2.countNonZero(mask) == 2 * 40 * 30


@pytest.mark.parametrize("method", ["telea", "navier_stokes"])
def test_quick_inpaint_changes_only_the_mask(method):
    background = SCENE.background()
    clean = SCENE.clean_frame(background, 0)
    dirty = clean.copy()
    mask = np.zeros((H, W), np.uint8)
    cv2.line(mask, (40, 90), (280, 100), 255, 5)
    dirty[mask > 0] = (255, 0, 255)
    out = quick_inpaint(dirty, mask, method)
    assert np.array_equal(out[mask == 0], dirty[mask == 0])
    before = np.abs(dirty.astype(int) - clean)[mask > 0].mean()
    after = np.abs(out.astype(int) - clean)[mask > 0].mean()
    assert after < before / 4


def test_tiles_cover_every_masked_pixel():
    union = np.zeros((1080, 1920), np.uint8)
    union[950:1030, 200:1700] = 1
    union[50:120, 1700:1850] = 1
    tiles = plan_tiles(union, 240 * 432)
    assert len(tiles) >= 3
    covered = np.zeros_like(union)
    for t in tiles:
        x0, y0, x1, y1 = t.core
        assert covered[y0:y1, x0:x1].sum() == 0
        covered[y0:y1, x0:x1] = 1
        assert t.view[0] <= x0 and t.view[1] <= y0 and t.view[2] >= x1 and t.view[3] >= y1
        assert 0 <= t.view[0] and t.view[2] <= 1920 and 0 <= t.view[1] and t.view[3] <= 1080
    assert covered[union > 0].all()


@pytest.mark.parametrize("height", [180, 360, 720, 1080])
def test_text_mask_covers_letters_and_outline_completely(height):
    scene = Scene(width=height * 16 // 9, height=height, frames=3)
    background = scene.background()
    image = scene.frame(background, 1)
    clean = Scene(**{**scene.__dict__, "caption": False}).frame(background, 1)
    box = rectangle_stamp(scene.width, height, *scene.caption_box())
    mask = text_strokes(image, box)
    text = np.abs(image.astype(int) - clean).max(2) > 12
    assert text.sum() > 500 and not (text & (mask == 0)).any()
    assert (mask > 0).sum() < 0.7 * (box > 0).sum(), "the picture between letters is kept"
