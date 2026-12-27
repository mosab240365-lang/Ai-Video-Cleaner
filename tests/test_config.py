import json

import pytest
from conftest import SCENE
from test_pipeline import caption_region

from cleanframe.config.settings import Settings
from cleanframe.errors import ProjectError
from cleanframe.project import Project, autosave_path


def test_settings_round_trip(tmp_path):
    path = tmp_path / "s.json"
    Settings(device="cpu", chunk_frames=40, codec="h265").save(path)
    loaded = Settings.load(path)
    assert (loaded.device, loaded.chunk_frames, loaded.codec) == ("cpu", 40, "h265")


@pytest.mark.parametrize("text", ["{oops", "[]", ""])
def test_damaged_settings_fall_back_to_defaults(tmp_path, text):
    path = tmp_path / "s.json"
    path.write_text(text)
    assert Settings.load(path) == Settings()


def test_invalid_values_are_ignored():
    s = Settings.from_dict({"device": "quantum", "chunk_frames": 99999, "quality": "high", "x": 1})
    assert s.device == "auto" and s.chunk_frames == 240 and s.quality == 75


def test_project_round_trip(tmp_path):
    project = Project("C:/clips/a.mp4", [caption_region(SCENE)], "ai", "navier_stokes", 7, True)
    project.save(tmp_path / "p.cfproj")
    assert Project.load(tmp_path / "p.cfproj").to_dict() == project.to_dict()


@pytest.mark.parametrize("content", ["nonsense", "{}", json.dumps({"format": 99})])
def test_damaged_projects_are_reported(tmp_path, content):
    path = tmp_path / "p.cfproj"
    path.write_text(content)
    with pytest.raises(ProjectError):
        Project.load(path)


def test_autosave_is_per_video():
    assert autosave_path("a.mp4") != autosave_path("b.mp4")
