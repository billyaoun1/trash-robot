"""Talks to the real Stretch: stretch_body for the head and base, pyrealsense2 for the head camera.

Same interface as the sim Robot (robot.py), so approach.py runs unchanged with --real.
Don't run this while the ROS driver (stretch_driver / any stretch_core launch) or a RealSense ROS node
is running: they hold the robot and the camera.
"""
import glob
import math
import os
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from trash_robot import vision
from trash_robot.config import HEAD_TILT
from trash_robot.motion import Driver

CAMERA_LINK = "camera_color_optical_frame"


# --- Camera pose from the robot's own (calibrated) URDF ------------------------------------------

def find_urdf():
    """The calibrated URDF for this robot. Override with TRASH_URDF=/path/to/stretch.urdf."""
    if os.environ.get("TRASH_URDF"):
        return os.environ["TRASH_URDF"]
    fleet = os.path.join(os.environ.get("HELLO_FLEET_PATH", os.path.expanduser("~/stretch_user")),
                         os.environ.get("HELLO_FLEET_ID", "*"))
    candidates = (glob.glob(os.path.join(fleet, "exported_urdf", "stretch.urdf"))
                  + glob.glob(os.path.expanduser("~/ament_ws/src/stretch_ros2/stretch_description/urdf/stretch.urdf")))
    if candidates:
        return candidates[0]
    try:   # uncalibrated fallback: the generic SE3 URDF from the hello-robot-stretch-urdf package
        import stretch_urdf
        generic = glob.glob(os.path.join(os.path.dirname(stretch_urdf.__file__), "SE3", "*_sg3.urdf"))
        if generic:
            print(f"Warning: using uncalibrated {generic[0]}")
            return generic[0]
    except ImportError:
        pass
    raise FileNotFoundError("No stretch.urdf found; set TRASH_URDF=/path/to/stretch.urdf")


def _rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _rot_axis(axis, q):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * K @ K


class CameraFK:
    """Forward kinematics from base_link to the camera, parsed straight from the URDF (no deps)."""

    def __init__(self, urdf_path, link=CAMERA_LINK):
        joints = {j.find("child").get("link"): j for j in ET.parse(urdf_path).getroot().findall("joint")}
        chain, l = [], link
        while l in joints:
            j = joints[l]
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = _rot_rpy(*rpy), xyz
            a = j.find("axis")
            axis = [float(v) for v in a.get("xyz").split()] if a is not None else [1.0, 0.0, 0.0]
            chain.append((j.get("name"), j.get("type"), T, axis))
            l = j.find("parent").get("link")
        if l != "base_link":
            raise ValueError(f"{link} doesn't connect to base_link in {urdf_path}")
        self.chain = chain[::-1]
        names = {c[0] for c in self.chain}
        if not {"joint_head_pan", "joint_head_tilt"} <= names:
            raise ValueError(f"head joints not between base_link and {link} in {urdf_path}")

    def transform(self, q):
        """4x4 pose of the camera in base_link; q maps joint names (e.g. joint_head_pan) to positions."""
        T = np.eye(4)
        for name, typ, T_origin, axis in self.chain:
            T = T @ T_origin
            if typ in ("revolute", "continuous"):
                J = np.eye(4)
                J[:3, :3] = _rot_axis(axis, q.get(name, 0.0))
                T = T @ J
            elif typ == "prismatic":
                J = np.eye(4)
                J[:3, 3] = np.asarray(axis) * q.get(name, 0.0)
                T = T @ J
        return T


# --- Head camera (D435i) ------------------------------------------------------------------------

class HeadCamera:
    """Colour stream of the head D435i at the sim's resolution, so blob size thresholds still fit."""

    def __init__(self, width=vision.RAW_W, height=vision.RAW_H, fps=30):
        import pyrealsense2 as rs
        devs = [d for d in rs.context().query_devices() if "D435" in d.get_info(rs.camera_info.name)]
        if not devs:
            raise RuntimeError("No D435i found. Is a ROS realsense node holding it? (rs-enumerate-devices)")
        cfg = rs.config()
        cfg.enable_device(devs[0].get_info(rs.camera_info.serial_number))   # not the gripper's D405
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.pipe = rs.pipeline()
        profile = self.pipe.start(cfg)
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics = vision.Intrinsics(i.width, i.height, i.fx, i.fy, i.ppx, i.ppy)
        for _ in range(30):          # let auto-exposure settle
            self.pipe.wait_for_frames()

    def read(self):
        """Latest upright BGR image (raw rotated 90 deg clockwise, as in the sim)."""
        for _ in range(3):           # drop buffered frames so we get one taken now
            frames = self.pipe.wait_for_frames()
        raw = np.asanyarray(frames.get_color_frame().get_data())
        return np.ascontiguousarray(cv2.rotate(raw, cv2.ROTATE_90_CLOCKWISE))

    def close(self):
        self.pipe.stop()


# --- Robot ----------------------------------------------------------------------------------------

class RealRobot(Driver):
    MAX_V, MAX_W = 0.15, 0.5   # slower than the sim for first tests
    FACE_TOL = 0.03

    def __init__(self, headless=False):
        import stretch_body.robot
        self.r = stretch_body.robot.Robot()
        self.fk = CameraFK(find_urdf())
        self.cam = None
        self.camera = None

    def start(self):
        if not self.r.startup():
            raise RuntimeError("stretch_body startup failed. Another process may hold the robot: "
                               "run stretch_free_robot_process.py")
        is_homed = getattr(self.r, "is_homed", None) or getattr(self.r, "is_calibrated", None)
        if is_homed is not None and not is_homed():
            print("Warning: robot isn't homed (run stretch_robot_home.py). Base and head still work.")
        self.cam = HeadCamera()
        self.camera = self.cam.intrinsics
        if not self.move_head(pan=0.0, tilt=HEAD_TILT):
            raise RuntimeError("head didn't reach its start pose")

    def stop(self):
        try:
            self.set_base_velocity(0.0, 0.0)
        finally:
            if self.cam is not None:
                self.cam.close()
            self.r.stop()

    def now(self):
        return time.monotonic()

    def is_running(self):
        return not self.r.pimu.status.get("runstop_event", False)

    def set_base_velocity(self, v, w):
        self.r.base.set_velocity(v, w)
        self.r.push_command()

    def _head(self, joint):
        return self.r.head.status[joint]["pos"]

    def move_head(self, pan, tilt=None):
        self.r.head.move_to("head_pan", pan)
        if tilt is not None:
            self.r.head.move_to("head_tilt", tilt)
        return self.wait(lambda: abs(self._head("head_pan") - pan) < 0.04
                         and (tilt is None or abs(self._head("head_tilt") - tilt) < 0.04), timeout=5)

    def snapshot(self):
        """(upright BGR image, 4x4 camera pose in the odometry frame). Call while standing still."""
        time.sleep(0.2)              # let the head/base settle
        img = self.cam.read()
        q = {"joint_head_pan": self._head("head_pan"), "joint_head_tilt": self._head("head_tilt")}
        x, y, th = self.pose()
        base = np.eye(4)
        c, s = np.cos(th), np.sin(th)
        base[:2, :2], base[:2, 3] = [[c, -s], [s, c]], (x, y)
        return img, base @ self.fk.transform(q)

    def pose(self):
        """Wheel odometry (x, y, theta); zero where the robot was when this program started."""
        b = self.r.base.status
        return np.array([b["x"], b["y"], b["theta"]])
