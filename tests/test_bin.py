import cv2
import numpy as np

from trash_robot import vision

BIN_PAN = 1.27          # head pan that faces the bin from the start pose
RIM = 0.40              # m: the sim bin's height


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
