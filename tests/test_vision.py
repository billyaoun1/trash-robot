import numpy as np
import pytest

from stretch_mujoco import utils as sm_utils

from trash_robot import vision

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
    """YOLO labels the sim objects with its own classes (Plastic, Metal, ...), so match by position."""
    img, T, _ = scene.look(pan)
    dets = vision.detect(img, T)
    found = [d for d in dets if np.linalg.norm(d.xy - scene.true_xy(name)) < 0.06]
    assert len(found) == 1, [(d.cls, d.conf, d.xy) for d in dets]


def test_nothing_on_empty_floor(scene):
    img, T, _ = scene.look(np.pi)   # facing backwards
    assert vision.detect(img, T) == []


def test_floor_position_of_a_box_at_the_object(scene):
    """Geometry alone: the box a perfect detector would give puts the object where it is."""
    img, T, _ = scene.look(0.0)
    x, y = scene.true_xy("orange")
    # project the orange's floor contact point (nearest the camera) into the upright image
    ray = np.array([x, y]) - T[:2, 3]
    contact = np.array([x, y]) - ray / np.linalg.norm(ray) * vision.OBJECT_RADIUS
    p = np.linalg.inv(T) @ np.array([contact[0], contact[1], 0.0, 1.0])
    cam = vision.SIM_CAMERA
    u, v = cam.fx * p[0] / p[2] + cam.cx, cam.fy * p[1] / p[2] + cam.cy
    xc = cam.h - v                         # raw -> upright: box bottom y1 = u, centre x = h - v
    xy = vision.floor_position((xc - 5, u - 20, xc + 5, u), T)
    np.testing.assert_allclose(xy, [x, y], atol=0.01)
