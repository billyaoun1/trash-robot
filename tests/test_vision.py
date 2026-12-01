import numpy as np
import pytest

from stretch_mujoco import utils as sm_utils

from trash_robot import vision
from trash_robot.config import TRASH

# head pan that puts each object in view from the start pose
VIEWS = [("orange", 0.0), ("can", -0.35), ("bottle", 0.45), ("block", -0.85)]


def test_urdf_camera_pose_matches_mujoco(scene):
    """The robot computes its camera pose from the URDF; check that against the sim."""
    urdf = sm_utils.URDFmodel()
    for pan, tilt in [(0, 0), (0.4, -0.8), (-1.0, -1.1)]:
        _, T_true, _ = scene.look(pan, tilt)
        joints = dict(wrist_yaw=0, wrist_pitch=0, wrist_roll=0, lift=0.6, arm=0.1, head_pan=pan, head_tilt=tilt)
        T = urdf.get_transform(joints, "camera_color_optical_frame")
        T[:2, 3] += scene.d.body("base_link").xpos[:2]
        np.testing.assert_allclose(T, T_true, atol=2e-3)


@pytest.mark.parametrize("name,pan", VIEWS)
def test_finds_each_object_once_and_places_it(scene, name, pan):
    img, T, _ = scene.look(pan)
    found = [d for d in vision.detect(img, T, classes=TRASH) if d.cls == name]
    assert len(found) == 1, [(d.cls, d.box) for d in vision.detect(img, T, classes=TRASH)]
    assert np.linalg.norm(found[0].xy - scene.true_xy(name)) < 0.06


def test_nothing_on_empty_floor(scene):
    img, T, _ = scene.look(np.pi)   # facing backwards
    assert vision.detect(img, T, classes=TRASH) == []
