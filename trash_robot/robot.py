"""Talks to the Stretch MuJoCo sim: head camera snapshots, head moves, base driving."""
import time

import numpy as np

from stretch_mujoco import utils as sm_utils
from stretch_mujoco.enums.actuators import Actuators
from stretch_mujoco.enums.stretch_cameras import StretchCameras
from stretch_mujoco.stretch_mujoco_simulator import StretchMujocoSimulator

from trash_robot.config import HEAD_TILT
from trash_robot.scene import scene_path

MAX_V, MAX_W = 0.25, 0.8   # m/s, rad/s


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Robot:
    def __init__(self, headless=False):
        # Camera images are rendered inside the physics loop, so keep the rate low: with software
        # rendering, 10 Hz slows the sim to ~0.02x realtime. We only look while standing still.
        self.sim = StretchMujocoSimulator(scene_xml_path=scene_path(), camera_hz=2,
                                          cameras_to_use=[StretchCameras.cam_d435i_rgb])
        self.headless = headless
        self.urdf = sm_utils.URDFmodel()

    def start(self):
        self.sim.start(headless=self.headless)
        # start() sends a "home" pose (head level). The sim applies it *after* our head command if
        # both arrive together, so wait until it's been applied before tilting the head down.
        self.wait(lambda: not getattr(self.sim.data_proxies.get_command().keyframe, "trigger", False), timeout=5)
        for _ in range(3):
            if self.move_head(pan=0.0, tilt=HEAD_TILT):
                return
        raise RuntimeError("head didn't tilt down")

    def stop(self):
        self.sim.stop()

    def now(self):
        """Simulated time: the sim can run slower than realtime, so all waits use this."""
        return self.sim.pull_status().time

    def wait(self, done, timeout):
        t0 = self.now()
        while self.sim.is_running() and self.now() - t0 < timeout:
            if done():
                return True
            time.sleep(0.02)
        return False

    def move_head(self, pan, tilt=None):
        self.sim.move_to(Actuators.head_pan, pan)
        if tilt is not None:
            self.sim.move_to(Actuators.head_tilt, tilt)
        s = self.sim.pull_status
        return self.wait(lambda: abs(s().head_pan.pos - pan) < 0.04
                         and (tilt is None or abs(s().head_tilt.pos - tilt) < 0.04), timeout=5)

    def snapshot(self):
        """(upright BGR image, 4x4 camera pose in the world). Call while standing still."""
        t = self.now() + 0.15
        self.wait(lambda: self.sim.pull_camera_data().time > t, timeout=5)  # a frame taken after stopping
        img = self.sim.pull_camera_data().get_camera_data(StretchCameras.cam_d435i_rgb)
        st = self.sim.pull_status()
        joints = {"wrist_yaw": st.wrist_yaw.pos, "wrist_pitch": st.wrist_pitch.pos, "wrist_roll": st.wrist_roll.pos,
                  "lift": st.lift.pos, "arm": st.arm.pos, "head_pan": st.head_pan.pos, "head_tilt": st.head_tilt.pos}
        base = np.eye(4)
        c, s = np.cos(st.base.theta), np.sin(st.base.theta)
        base[:2, :2], base[:2, 3] = [[c, -s], [s, c]], (st.base.x, st.base.y)
        return np.ascontiguousarray(img), base @ self.urdf.get_transform(joints, "camera_color_optical_frame")

    def pose(self):
        return np.array(self.sim.get_base_pose())

    def halt(self):
        self.sim.set_base_velocity(0.0, 0.0)
        t = self.now() + 0.3
        self.wait(lambda: self.now() > t, timeout=1)

    def face(self, xy):
        """Turn on the spot to face a point."""
        def heading_error():
            x, y, th = self.pose()
            return wrap(np.arctan2(xy[1] - y, xy[0] - x) - th)

        def step():
            e = heading_error()
            if abs(e) < 0.02:
                return True
            w = np.clip(2.0 * e, -MAX_W, MAX_W)
            self.sim.set_base_velocity(0.0, float(np.sign(w) * max(abs(w), 0.1)))
            return False

        self.wait(step, timeout=20)
        self.halt()

    def drive_to(self, xy, tol=0.02):
        """Face a point, then drive to it, steering as it goes."""
        xy = np.asarray(xy, float)
        self.face(xy)

        def step():
            x, y, th = self.pose()
            d = xy - (x, y)
            dist = np.hypot(*d)
            if dist < tol:
                return True
            e = wrap(np.arctan2(d[1], d[0]) - th)
            v = max(min(MAX_V, 0.8 * dist) * np.cos(e), 0.04)   # slow down near the goal
            self.sim.set_base_velocity(float(v), float(np.clip(2.5 * e, -MAX_W, MAX_W)))
            return False

        self.wait(step, timeout=60)
        self.halt()
