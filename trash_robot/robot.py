"""Talks to the Stretch MuJoCo sim: head camera snapshots, head moves, base driving."""
import cv2
import numpy as np

from stretch_mujoco import utils as sm_utils
from stretch_mujoco.enums.actuators import Actuators
from stretch_mujoco.enums.stretch_cameras import StretchCameras
from stretch_mujoco.enums.stretch_sensors import StretchSensors
from stretch_mujoco.stretch_mujoco_simulator import StretchMujocoSimulator

from trash_robot import vision
from trash_robot.config import HEAD_TILT
from trash_robot.motion import Driver
from trash_robot.scene import scene_path


# The sim's lidar is 360 rangefinders; beam i points 180 + i degrees from straight ahead (counter-
# clockwise), measured from the model. No return reads -1.
SIM_LIDAR_ANGLES = np.radians(180.0 + np.arange(360))


class Robot(Driver):
    camera = vision.SIM_CAMERA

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

    def is_running(self):
        return self.sim.is_running()

    def set_base_velocity(self, v, w):
        self.sim.set_base_velocity(v, w)

    def lidar_scan(self):
        try:
            r = np.asarray(self.sim.pull_sensor_data().get_data(StretchSensors.base_lidar), float)
        except ValueError:                       # no scan yet
            return None
        return SIM_LIDAR_ANGLES, np.where(r < 0, np.nan, r)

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

    def snapshot_rgbd(self):
        """(raw head BGR, None, camera pose), like RealRobot.snapshot_rgbd but with no depth: raw is the
        sideways image self.camera describes. Enough for the marker bin detector (patrol.py)."""
        img, T = self.snapshot()
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), None, T

    def homed(self):
        return True

    def pose(self):
        return np.array(self.sim.get_base_pose())
