"""The real AI model on real frames, plus hardware planning and memory recovery."""

import json
from dataclasses import replace

import cv2
import numpy as np
import pytest
import torch
from conftest import psnr, read_frames
from test_pipeline import Recorder, caption_region, make_spec

from cleanframe.ai import hardware
from cleanframe.ai.engine import FgtEngine, work_size
from cleanframe.ai.flow import laplace_fill
from cleanframe.ai.hardware import AREAS, GIB, AiPlan, HardwareInfo, make_plan, required_memory
from cleanframe.cleanup import pipeline
from cleanframe.cleanup.pipeline import run_job
from cleanframe.errors import HardwareLimitError, MissingModelError, ModelVerificationError
from cleanframe.masks.region import Pose, Region
from cleanframe.models.manager import ModelManager
from cleanframe.samplefootage import Scene, create_video

# -- planning and detection, no model needed ----------------------------------------


def machine(vram=0.0, ram=16.0):
    return HardwareInfo("2", "12.6" if vram else "", vram > 0, "GPU" if vram else "",
                        int(vram * GIB), int(vram * GIB), int(32 * GIB), int(ram * GIB), 8)


def test_detection_reports_this_machine():
    info = hardware.detect()
    assert info.cuda_available == torch.cuda.is_available()
    assert info.ram_total > GIB and info.cpu_threads >= 1
    assert info.cuda_available or info.problem


def test_detection_survives_a_broken_driver(monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", "12.6")

    def broken():
        raise RuntimeError("nvml error")

    monkeypatch.setattr(torch.cuda, "is_available", broken)
    info = hardware.detect()
    assert not info.cuda_available and "nvml error" in info.problem


def test_detection_with_a_gpu(monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i: "GeForce GTX 1650")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _i: (3 * GIB, 4 * GIB))
    monkeypatch.setattr(torch, "ones", lambda *a, **k: torch.zeros(1))
    info = hardware.detect()
    assert info.cuda_available and info.gpu_name == "GeForce GTX 1650"
    assert make_plan(info).device == "cuda"


def test_cpu_fallback_without_a_gpu():
    plan = make_plan(machine())
    assert plan.device == "cpu" and plan.max_area == AREAS["standard"]


def test_four_gigabyte_card_gets_a_plan_that_fits():
    plan = make_plan(machine(vram=3.3))  # typical free memory with a desktop running
    assert plan.device == "cuda" and plan.max_area >= AREAS["standard"]
    assert required_memory(plan.max_area, plan.fine_flow) < 3.3 * GIB


def test_nearly_full_card_falls_back_to_cpu_only_in_automatic_mode():
    assert make_plan(machine(vram=0.7)).device == "cpu"
    assert make_plan(machine(vram=0.9), device="cuda").max_area == AREAS["low"]


def test_impossible_choices_are_explained():
    with pytest.raises(HardwareLimitError, match="no usable NVIDIA GPU"):
        make_plan(machine(), device="cuda")
    with pytest.raises(HardwareLimitError, match="needs about .* GB"):
        make_plan(machine(vram=2.0), quality="maximum")


def test_plans_shrink_to_a_floor():
    plan, seen = AiPlan("cuda", AREAS["maximum"], fine_flow=True), []
    while plan is not None:
        seen.append((plan.max_area, plan.window_stride))
        plan = plan.smaller()
    assert seen == [(AREAS[n], 5) for n in ("maximum", "high", "standard", "low")] + [
        (AREAS["low"], 3)]


def test_work_size_is_valid_for_the_networks():
    for shape in ((1080, 1920), (240, 432), (130, 900), (1920, 1080)):
        h, w = work_size(*shape, AREAS["standard"])
        assert h % 8 == w % 8 == 0 and min(h, w) >= 128
        assert h * w <= AREAS["standard"] * 1.6


def test_laplace_fill_is_smooth():
    x = torch.linspace(0, 1, 64).view(1, 1, 1, 64).expand(1, 1, 48, 64).clone()
    hole = torch.zeros(1, 1, 48, 64)
    hole[..., 10:40, 15:50] = 1
    filled = laplace_fill(x * (1 - hole), hole)
    assert (filled - x).abs().max() < 0.03


def test_missing_model_is_reported(footage, tmp_path):
    with pytest.raises(MissingModelError, match="not installed"):
        run_job(make_spec(footage, tmp_path, method="ai"))
    assert not (tmp_path / "out.mp4").exists()


# -- the real model -----------------------------------------------------------------


@pytest.fixture(scope="module")
def engine(models_folder):
    files = ModelManager(models_folder).require("fgt")
    return FgtEngine(files, AiPlan("cpu", AREAS["low"], flow_iterations=12))


def test_damaged_model_file_is_rejected(models_folder, tmp_path):
    files = dict(ModelManager(models_folder).require("fgt"))
    bad = tmp_path / "lafc.pth.tar"
    bad.write_bytes(files["lafc"].read_bytes()[:-5000])
    with pytest.raises(ModelVerificationError):
        FgtEngine(files | {"lafc": bad}, AiPlan("cpu", AREAS["low"]))


SCENE = Scene(width=320, height=180, frames=24, pan=2.0)


def ball_region(scene, grow=3):
    region = Region("Ball", scene.width, scene.height, grow=grow)
    x0, y0, r = scene.ball_position(0)
    mask = np.zeros((scene.height, scene.width), np.uint8)
    cv2.circle(mask, (x0, y0), r + 1, 255, -1)
    region.set_mask(0, mask)
    ax, ay = region.anchor
    for t in range(scene.frames):
        x, y, _ = scene.ball_position(t)
        region.set_pose(t, Pose(x - x0, y - y0, manual=False))
    assert abs(ax - x0) <= 1 and abs(ay - y0) <= 1
    return region


def test_moving_object_reveals_the_true_background(engine, tmp_path):
    scene = replace(SCENE, caption=False)
    source = create_video(tmp_path / "ball.mp4", scene)
    region = ball_region(scene)
    spec = make_spec(source, tmp_path, scene, method="ai", regions=[region], chunk_frames=16)
    events = Recorder()
    result = run_job(spec, events, engine)
    assert result.frames == scene.frames == result.changed_frames
    assert result.propagated > 0.9
    before, after, truth = read_frames(source), read_frames(result.output), scene.clean_frames()
    quality = [psnr(a, t, region.mask_at(i)) for i, (a, t) in
               enumerate(zip(after, truth, strict=True))]
    dirty = [psnr(b, t, region.mask_at(i)) for i, (b, t) in
             enumerate(zip(before, truth, strict=True))]
    assert np.mean(quality) > 26 and np.min(quality) > 20, np.round(quality, 1)
    assert np.mean(quality) > np.mean(dirty) + 14
    done = [r.done for r in events.reports]
    assert done == sorted(done) and len({round(d) for d in done}) > 10


def test_caption_removal_beats_quick_cleanup_and_does_not_flicker(engine, tmp_path):
    scene = replace(SCENE, ball=False, pan=1.0)
    source = create_video(tmp_path / "caption.mp4", scene)
    region = caption_region(scene, refine="text")
    outputs = {}
    for method in ("ai", "quick"):
        spec = make_spec(source, tmp_path, scene, method=method, regions=[region],
                         chunk_frames=16, output=str(tmp_path / f"{method}.mp4"))
        outputs[method] = read_frames(run_job(spec, None, engine).output)
    truth = scene.clean_frames()
    x0, y0, x1, y1 = scene.caption_box()

    def quality(frames):
        return np.mean([psnr(f[y0:y1, x0:x1], t[y0:y1, x0:x1])
                        for f, t in zip(frames, truth, strict=True)])

    def flicker(frames):
        """Change along the known motion of the background, which should be zero."""
        a = [f[y0:y1, x0 + 40 - t:x1 - t].astype(float) for t, f in enumerate(frames)]
        return np.mean([np.abs(p - q).mean() for p, q in zip(a, a[1:], strict=False)])

    ai, quick = outputs["ai"], outputs["quick"]
    assert quality(ai) > quality(quick) + 1, (quality(ai), quality(quick))
    # The yardstick is the same scene filmed without a caption, with the same compression.
    never_had_caption = create_video(tmp_path / "clean.mp4", replace(scene, caption=False))
    baseline = flicker(read_frames(never_had_caption))
    assert flicker(ai) < baseline + 0.6 < flicker(quick), (flicker(ai), baseline, flicker(quick))


def test_pixels_outside_the_mask_are_untouched(engine):
    background = SCENE.background()
    frames = [SCENE.frame(background, t) for t in range(6)]
    mask = np.zeros((180, 320), np.uint8)
    mask[60:100, 100:160] = 255
    masks = [mask if t != 2 else np.zeros_like(mask) for t in range(6)]
    out, report = engine.inpaint_clip(frames, masks)
    for new, old, m in zip(out, frames, masks, strict=True):
        assert np.array_equal(new[m == 0], old[m == 0])
    assert report.propagated_fraction + report.generated_fraction == pytest.approx(1)


def test_single_frame_and_full_mask(engine):
    frame = SCENE.frame(SCENE.background(), 0)
    out, _ = engine.inpaint_clip([frame], [np.full((180, 320), 255, np.uint8)])
    assert len(out) == 1 and out[0].shape == frame.shape


def test_interrupted_ai_job_resumes_with_context(engine, tmp_path):
    scene = replace(SCENE, caption=False)
    source = create_video(tmp_path / "ball.mp4", scene)
    spec = make_spec(source, tmp_path, scene, method="ai", regions=[ball_region(scene)],
                     chunk_frames=12)
    with pytest.raises(KeyboardInterrupt):
        run_job(spec, Recorder(stop_after=13), engine)
    contexts = list((tmp_path / "work").glob("context_*"))
    assert len(list(contexts[-1].glob("*.png"))) == pipeline.CONTEXT_FRAMES
    events = Recorder()
    result = run_job(spec, events, engine)
    assert any("frame 12" in n for n in events.notices) and result.frames == scene.frames


def test_out_of_memory_retries_smaller_and_says_so(models_folder, monkeypatch):
    notices, areas = [], []
    engine = FgtEngine(ModelManager(models_folder).require("fgt"),
                       AiPlan("cpu", AREAS["high"], flow_iterations=4), notices.append)
    original = engine._run

    def limited(frames, masks, stage):
        areas.append(engine.plan.max_area)
        if engine.plan.max_area > AREAS["low"]:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB")
        return original(frames, masks, stage)

    monkeypatch.setattr(engine, "_run", limited)
    background = SCENE.background()
    mask = np.zeros((180, 320), np.uint8)
    mask[60:90, 100:140] = 255
    out, _ = engine.inpaint_clip([SCENE.frame(background, t) for t in range(3)], [mask] * 3)
    assert len(out) == 3 and areas == [AREAS["high"], AREAS["standard"], AREAS["low"]]
    assert len(notices) == 2 and all("Not enough memory" in n for n in notices)


def test_out_of_memory_everywhere_is_an_explained_error(engine, monkeypatch):
    monkeypatch.setattr(engine, "plan", AiPlan("cpu", AREAS["low"], window_stride=3))

    def never(*_args):
        raise MemoryError

    monkeypatch.setattr(engine, "_run", never)
    with pytest.raises(HardwareLimitError, match="not enough memory"):
        engine.inpaint_clip([np.zeros((180, 320, 3), np.uint8)], [np.ones((180, 320), np.uint8)])


def test_other_errors_are_not_mistaken_for_memory_problems(engine, monkeypatch):
    def bug(*_args):
        raise RuntimeError("size mismatch")

    monkeypatch.setattr(engine, "_run", bug)
    with pytest.raises(RuntimeError, match="size mismatch"):
        engine.inpaint_clip([np.zeros((180, 320, 3), np.uint8)], [np.ones((180, 320), np.uint8)])


def test_job_through_the_model_manager(models_folder, footage, tmp_path, monkeypatch):
    """The path the program takes: installed model, automatic device, no injected engine."""
    monkeypatch.setattr("cleanframe.models.manager.models_dir", lambda: models_folder)
    spec = make_spec(footage, tmp_path, method="ai", ai_quality="low", start=0, stop=8)
    result = run_job(pipeline.JobSpec.from_dict(json.loads(json.dumps(spec.to_dict()))))
    assert result.frames == 8 and result.propagated + result.generated == pytest.approx(1)


def test_attention_never_builds_the_full_matrix(models_folder):
    """The slow path needs gigabytes. Forbidding it makes PyTorch raise if it were used."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from cleanframe.ai.engine import FgtEngine
    from cleanframe.ai.hardware import AREAS, AiPlan
    from cleanframe.models.manager import ModelManager

    engine = FgtEngine(ModelManager(models_folder).require("fgt"), AiPlan("cpu", AREAS["low"]))
    clip = [torch.rand(1, 3, channels, 96, 160) for channels in (3, 2, 1)]
    with torch.inference_mode(), sdpa_kernel(
            [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        engine.fgt(*clip)
