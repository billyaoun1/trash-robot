import cv2
import numpy as np

import pytest

from trash_robot import vision
from trash_robot.config import SIM_BIN_HALF_DEPTH

BIN_PAN = 1.27          # head pan that faces the bin from the start pose
RIM = 0.40              # m: the sim bin's height


@pytest.fixture(autouse=True)
def sim_bin_size(monkeypatch):
    """config.BIN_HALF_DEPTH is the real bin's; the sim scene's bin is smaller."""
    monkeypatch.setattr(vision, "BIN_HALF_DEPTH", SIM_BIN_HALF_DEPTH)


def raw_view(scene, pan, tilt):
    """(raw sideways head image, camera pose): what RealRobot.snapshot_rgbd hands the bin detector."""
    img, T, _ = scene.look(pan, tilt)
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), T


def test_bin_found_from_its_markers(scene):
    for tilt in (-0.5, -1.0):       # the patrol's two scan tilts
        raw, T = raw_view(scene, BIN_PAN, tilt)
        found = vision.find_bin_markers(raw, vision.SIM_CAMERA, T)
        assert found is not None, tilt
        xy, top, _ = found
        assert np.linalg.norm(xy - scene.true_xy("bin")) < 0.03, (tilt, xy)
        assert abs(top - RIM) < 0.02, (tilt, top)


def test_no_bin_when_looking_away(scene):
    raw, T = raw_view(scene, -1.0, -0.5)
    assert vision.find_markers(raw) == []
    assert vision.find_bin_markers(raw, vision.SIM_CAMERA, T) is None


def test_a_detection_on_a_marker_is_not_trash(scene):
    """The YOLO model boxes the marker sheets as Paper/Plastic; those detections must be dropped."""
    img, T, _ = scene.look(BIN_PAN, -0.5)
    markers = vision.find_markers(img)                       # upright image, as patrol.look_all uses
    assert markers
    cx, cy = markers[0].corners.mean(axis=0)
    on_bin = vision.Detection("Paper", (cx - 20, cy - 20, cx + 20, cy + 20), np.array([0.5, 1.4]), 0.75)
    elsewhere = vision.Detection("Metal", (5.0, 5.0, 25.0, 25.0), np.array([1.4, -0.5]), 0.6)
    assert vision.not_on_markers([on_bin, elsewhere], markers) == [elsewhere]
    assert vision.not_on_markers([on_bin, elsewhere], []) == [on_bin, elsewhere]
