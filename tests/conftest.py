"""Renders the head camera with plain MuJoCo (no sim server) so tests can check against ground truth."""
import os

os.environ.setdefault("MUJOCO_GL", "osmesa")

import cv2
import mujoco
import numpy as np
import pytest

from trash_robot import vision
from trash_robot.scene import scene_path


class Scene:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(scene_path())
        self.d = mujoco.MjData(self.m)
        self.m.cam_fovy[self.m.camera("d435i_camera_rgb").id] = vision.FOVY_DEG   # as the sim sets it
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key("home").id)
        self.renderer = mujoco.Renderer(self.m, height=vision.RAW_H, width=vision.RAW_W)
        self.renderer._scene_option.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False

    def look(self, pan, tilt=-0.8):
        """(upright BGR image, camera pose) with the head at pan/tilt."""
        self.d.joint("joint_head_pan").qpos = pan
        self.d.joint("joint_head_tilt").qpos = tilt
        mujoco.mj_forward(self.m, self.d)
        self.renderer.update_scene(self.d, camera="d435i_camera_rgb")
        img = cv2.cvtColor(np.ascontiguousarray(np.rot90(self.renderer.render(), -1)), cv2.COLOR_RGB2BGR)
        cam = self.m.camera("d435i_camera_rgb").id
        T = np.eye(4)   # MuJoCo camera looks down -z with y up; optical frame is z forward, y down
        T[:3, :3] = self.d.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = self.d.cam_xpos[cam]
        return img, T, dict(head_pan=pan, head_tilt=tilt)

    def true_xy(self, name):
        return self.d.body(name).xpos[:2]


@pytest.fixture(scope="module")
def scene():
    return Scene()
