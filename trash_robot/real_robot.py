"""Talks to the real Stretch: stretch_body for the joints, pyrealsense2 for the head and gripper cameras.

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
from trash_robot.config import HEAD_TILT, TURN_SLIP, WRIST_ROLL_OFFSET
from trash_robot.motion import Driver

HEAD_CAMERA_LINK = "camera_color_optical_frame"
GRIPPER_CAMERA_LINK = "gripper_camera_color_optical_frame"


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

# This was for an error i (jesse) was having. wonder if it could be removed
def find_gripper_urdf():
    """Generic URDF that has the D405 gripper camera (DW3 wrist + SG3 gripper), for robots whose calibrated
    URDF was exported for a different tool. Override with TRASH_GRIPPER_URDF=/path/to/urdf."""
    if os.environ.get("TRASH_GRIPPER_URDF"):
        return os.environ["TRASH_GRIPPER_URDF"]
    try:
        import stretch_urdf
    except ImportError:
        return None
    fleet_id = os.environ.get("HELLO_FLEET_ID", "").lower()
    models = ["RE2V0"] if "re2" in fleet_id else ["SE3"] if "se3" in fleet_id else ["RE2V0", "SE3"]
    for m in models:
        found = sorted(glob.glob(os.path.join(os.path.dirname(stretch_urdf.__file__), m, "*_dw3_tool_sg3.urdf")))
        if found:
            return found[0]
    return None


def _joints(urdf_path):
    root = ET.parse(urdf_path).getroot()
    return root, {j.find("child").get("link"): j for j in root.findall("joint")}


def _walk(joints, l, chain, stop=None):
    """Append the joints from link l up toward the root (until stop, if given); return where it stopped."""
    while l in joints and l != stop:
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
    return l


GRAFT_LINK = "link_wrist_yaw"   # where a borrowed end-of-arm chain is attached to the calibrated arm


class LinkFK:
    """Forward kinematics from base_link to one link, parsed straight from the URDF (no deps)."""

    def __init__(self, urdf_path, link):
        root, joints = _joints(urdf_path)
        chain, l = [], link
        if l not in joints and l.startswith("gripper_camera"):
            # The calibrated URDF was exported for a tool without the D405 (e.g. tool_stretch_dex_wrist).
            # Borrow wrist + camera geometry from the generic DW3/SG3 URDF and attach it at the wrist yaw link.
            generic = find_gripper_urdf()
            if generic:
                _, gjoints = _joints(generic)
                if _walk(gjoints, l, [], stop=GRAFT_LINK) == GRAFT_LINK and GRAFT_LINK in joints:
                    print(f"Note: {urdf_path} has no {l}; using the uncalibrated wrist/camera from {generic}")
                    l = _walk(gjoints, l, chain, stop=GRAFT_LINK)
        if l not in joints and l.endswith("_color_optical_frame"):
            # Calibrated URDFs are built with use_nominal_extrinsics=false, which drops the RealSense optical
            # frames (the ROS camera node normally publishes them). Add the fixed step from the xacro back in.
            cam_link = l[:-len("_color_optical_frame")] + "_link"
            if cam_link in joints:
                T = np.eye(4)
                T[:3, :3] = _rot_rpy(-math.pi / 2, 0.0, -math.pi / 2)
                chain.append((l + "_nominal", "fixed", T, [1.0, 0.0, 0.0]))
                l = cam_link
        l = _walk(joints, l, chain)
        if l != "base_link":
            cams = sorted(n.get("name") for n in root.findall("link") if "camera" in n.get("name", ""))
            raise ValueError(f"{link} doesn't connect to base_link in {urdf_path} (chain stops at {l}). "
                             f"Camera links in this URDF: {cams}")
        self.chain = chain[::-1]

    def transform(self, q):
        """4x4 pose of the link in base_link; q maps URDF joint names (joint_head_pan, ...) to positions."""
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


# --- RealSense cameras -----------------------------------------------------------------------------

class RealSenseCamera:
    """One RealSense, picked by model name (head = D435i, gripper = D405)."""

    def __init__(self, model, width, height, fps=30, depth=False, upright=False):
        import pyrealsense2 as rs
        devs = [d for d in rs.context().query_devices() if model in d.get_info(rs.camera_info.name)]
        if not devs:
            raise RuntimeError(f"No {model} found. Is a ROS realsense node holding it? (rs-enumerate-devices -s)")
        cfg = rs.config()
        cfg.enable_device(devs[0].get_info(rs.camera_info.serial_number))
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        if depth:
            cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.pipe = rs.pipeline()
        profile = self.pipe.start(cfg)
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics = vision.Intrinsics(i.width, i.height, i.fx, i.fy, i.ppx, i.ppy)
        self.upright = upright
        self.align = rs.align(rs.stream.color) if depth else None
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale() if depth else None
        for _ in range(30):          # let auto-exposure settle
            self.pipe.wait_for_frames()

    def _frames(self):
        for _ in range(3):           # drop buffered frames so we get one taken now
            frames = self.pipe.wait_for_frames()
        return self.align.process(frames) if self.align else frames

    def read(self):
        """Latest BGR image. Head camera: upright (raw rotated 90 deg clockwise, as in the sim)."""
        img = np.asanyarray(self._frames().get_color_frame().get_data())
        if self.upright:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        return np.ascontiguousarray(img)

    def read_rgbd(self):
        """(BGR image, depth in metres aligned to it), unrotated, so pixels match self.intrinsics."""
        f = self._frames()
        img = np.ascontiguousarray(np.asanyarray(f.get_color_frame().get_data()))
        depth = np.asanyarray(f.get_depth_frame().get_data()).astype(np.float32) * self.depth_scale
        return img, depth

    def close(self):
        self.pipe.stop()


def HeadCamera():
    """Head D435i colour (+ aligned depth, for the bin) at the sim's resolution, so the sim
    intrinsics and pipeline match."""
    return RealSenseCamera("D435", vision.RAW_W, vision.RAW_H, depth=True, upright=True)


def GripperCamera():
    """Gripper D405: colour + aligned depth (good from ~7 cm to ~50 cm)."""
    return RealSenseCamera("D405", 640, 480, fps=15, depth=True)


# --- Robot ----------------------------------------------------------------------------------------

class RealRobot(Driver):
    MAX_V, MAX_W = 0.15, 0.5   # slower than the sim for first tests
    FACE_TOL = 0.03

    def __init__(self, headless=False, turn_slip=None, roll_offset=None):
        import stretch_body.robot
        self.r = stretch_body.robot.Robot()
        self.roll_offset = WRIST_ROLL_OFFSET if roll_offset is None else roll_offset
        self.set_turn_slip(TURN_SLIP if turn_slip is None else turn_slip)
        self.urdf = find_urdf()
        self._fk = {}
        self.cam = None
        self.gcam = None
        self.camera = None

    def set_turn_slip(self, slip):
        """Tell the odometry the robot really turns 1/slip as far as its wheels say (config.TURN_SLIP).
        stretch_body gets the heading from the two wheels' travel and the distance between them, so a
        wheel separation `slip` times wider is the same thing. Call once, before start()."""
        if slip == 1.0:
            return
        base = self.r.base
        wide = base.params["wheel_separation_m"] * slip
        base.params["wheel_separation_m"] = wide            # velocity commands read this
        if hasattr(base, "wheel_separation_m"):
            base.wheel_separation_m = wide                   # the odometry reads this copy
        print(f"Turn slip {slip:.3f}: counting the wheels as {wide:.3f} m apart")

    def start(self):
        if not self.r.startup():
            raise RuntimeError("stretch_body startup failed. Another process may hold the robot: "
                               "run stretch_free_robot_process.py")
        if not self.homed():
            print("Warning: robot isn't homed (run stretch_robot_home.py). Base and head work; the arm won't.")
        self.cam = HeadCamera()
        self.camera = self.cam.intrinsics
        if not self.move_head(pan=0.0, tilt=HEAD_TILT):
            raise RuntimeError("head didn't reach its start pose")

    def stop(self):
        try:
            self.set_base_velocity(0.0, 0.0)
        finally:
            for c in (self.cam, self.gcam):
                if c is not None:
                    c.close()
            self.r.stop()

    def homed(self):
        is_homed = getattr(self.r, "is_homed", None) or getattr(self.r, "is_calibrated", None)
        return is_homed is None or bool(is_homed())

    def now(self):
        return time.monotonic()

    def is_running(self):
        return not self.r.pimu.status.get("runstop_event", False)

    # --- base / head ---

    def set_base_velocity(self, v, w):
        self.r.base.set_velocity(v, w)
        self.r.push_command()

    def pose(self):
        """Wheel odometry (x, y, theta); zero where the robot was when this program started."""
        b = self.r.base.status
        return np.array([b["x"], b["y"], b["theta"]])

    def _head(self, joint):
        return self.r.head.status[joint]["pos"]

    def move_head(self, pan, tilt=None):
        self.r.head.move_to("head_pan", pan)
        if tilt is not None:
            self.r.head.move_to("head_tilt", tilt)
        return self.wait(lambda: abs(self._head("head_pan") - pan) < 0.04
                         and (tilt is None or abs(self._head("head_tilt") - tilt) < 0.04), timeout=5)

    # --- kinematics ---

    def joints(self):
        """Current joint positions, keyed by URDF joint name."""
        eoa = self.r.end_of_arm.status
        arm = self.r.arm.status["pos"]
        q = {"joint_lift": self.r.lift.status["pos"],
             "joint_head_pan": self._head("head_pan"), "joint_head_tilt": self._head("head_tilt"),
             "joint_wrist_yaw": eoa["wrist_yaw"]["pos"], "joint_wrist_pitch": eoa["wrist_pitch"]["pos"],
             "joint_wrist_roll": eoa["wrist_roll"]["pos"] + self.roll_offset}
        q.update({f"joint_arm_l{i}": arm / 4 for i in range(4)})   # telescoping: 4 equal segments
        return q

    def T_base(self, link, q=None):
        """4x4 pose of a URDF link in the base frame (at the current joints, or at q)."""
        if link not in self._fk:
            self._fk[link] = LinkFK(self.urdf, link)
        return self._fk[link].transform(self.joints() if q is None else q)

    def _world(self, T_base_link):
        x, y, th = self.pose()
        base = np.eye(4)
        c, s = np.cos(th), np.sin(th)
        base[:2, :2], base[:2, 3] = [[c, -s], [s, c]], (x, y)
        return base @ T_base_link

    def snapshot(self):
        """(upright head image, 4x4 head camera pose in the odometry frame). Call while standing still."""
        time.sleep(0.2)              # let the head/base settle
        img = self.cam.read()
        return img, self._world(self.T_base(HEAD_CAMERA_LINK))

    def snapshot_rgbd(self):
        """(raw head BGR, depth m, 4x4 head camera pose in the odometry frame). Raw = sideways, the
        pixels self.camera describes; cv2.rotate(raw, cv2.ROTATE_90_CLOCKWISE) gives snapshot()'s image."""
        time.sleep(0.2)
        img, depth = self.cam.read_rgbd()
        return img, depth, self._world(self.T_base(HEAD_CAMERA_LINK))

    def gripper_snapshot(self):
        """(BGR, depth m, 4x4 gripper camera pose in the base frame). Starts the D405 on first use."""
        if self.gcam is None:
            self.gcam = GripperCamera()
        time.sleep(0.2)
        img, depth = self.gcam.read_rgbd()
        return img, depth, self.T_base(GRIPPER_CAMERA_LINK)

    # --- arm ---

    def _wait_joint(self, get, goal, tol, timeout, still=0.002):
        """Wait until a joint reaches goal, or stops moving (e.g. it hit something). True if reached.
        still: a joint that moves less than this in 0.7 s has stopped (same units as get())."""
        t0, last, still_since = self.now(), get(), None
        while self.is_running() and self.now() - t0 < timeout:
            pos = get()
            if abs(pos - goal) < tol:
                return True
            if abs(pos - last) > still:
                last, still_since = pos, None
            elif still_since is None:
                still_since = self.now()
            elif self.now() - still_since > 0.7 and self.now() - t0 > 1.0:
                return False
            time.sleep(0.02)
        return False

    def lift_to(self, z):
        self.r.lift.move_to(float(z))
        self.r.push_command()
        return self._wait_joint(self.lift_pos, z, 0.01, timeout=20)

    def lift_pos(self):
        return self.r.lift.status["pos"]

    def arm_to(self, ext):
        self.r.arm.move_to(float(ext))
        self.r.push_command()
        return self._wait_joint(lambda: self.r.arm.status["pos"], ext, 0.01, timeout=15)

    def _roll_command(self, roll):
        """What to send the roll servo so the hand's real roll is `roll`: the servo reads roll_offset
        low. If that is past the servo's limits, half a turn the other way: the two fingers are alike,
        and the kinematics read the real roll back, so the camera's place stays right."""
        cmd = roll - self.roll_offset
        try:
            lo, hi = self.r.end_of_arm.get_joint("wrist_roll").get_soft_motion_limits()
            lo, hi = float(lo), float(hi)
        except Exception:
            lo, hi = -2.9, 2.9
        if not lo <= cmd <= hi:
            other = cmd - math.copysign(math.pi, cmd)
            cmd = other if lo <= other <= hi else min(max(cmd, lo), hi)
        return cmd

    def wrist(self, **goals):
        """e.g. wrist(wrist_yaw=0, wrist_pitch=-1.57, wrist_roll=0). Moves together, waits for all.
        Angles are the hand's real ones: the roll servo's offset (config.WRIST_ROLL_OFFSET) is taken out here."""
        if "wrist_roll" in goals and self.roll_offset:
            goals = dict(goals, wrist_roll=self._roll_command(goals["wrist_roll"]))
        for joint, goal in goals.items():
            self.r.end_of_arm.move_to(joint, float(goal))
        return all([self._wait_joint(lambda j=j: self.r.end_of_arm.status[j]["pos"], g, 0.05, timeout=8)
                    for j, g in goals.items()])

    def gripper(self, pos):
        """Move the gripper to pos (-100 closed .. 100 open). Returns where it ended up (same units)."""
        self.r.end_of_arm.move_to("stretch_gripper", float(pos))
        # stops early when it closes on something
        self._wait_joint(self.gripper_pos, pos, 3.0, timeout=5, still=1.0)
        return self.gripper_pos()

    def gripper_pos(self):
        """Gripper position in move_to's units (-100..100). Note status["pos"] is radians, not this."""
        return self.r.end_of_arm.status["stretch_gripper"]["pos_pct"]
