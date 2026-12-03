"""Pick up an object from the floor once the robot is parked with it on the arm side (real robot).

Which camera when:
  head D435i  - search and driving: wide view, sees metres ahead, fixed to the body. Its floor
                position is only good to a few cm (odometry drift, calibration, box-bottom guess),
                and once the gripper is over the object the arm blocks its view.
  gripper D405 - final alignment: it moves with the gripper, so it measures the object *relative to
                the gripper*. Odometry and base-pose errors drop out. It has depth (gives the object's
                height and outline in 3D) and is sharp at 7-50 cm. But it only sees where the arm points.
  So: head camera until the base is parked and the arm is hovering over the object's estimated
  position, then switch to the gripper camera for the last few cm, the wrist roll and the descent.

Steps:
  1. Pre-grasp: lift up, unfold the wrist, point the gripper straight down, open it, extend the arm
     so the grasp centre is above the head camera's estimate (gripper camera ~0.45 m above the floor).
  2. Look down with the gripper camera (YOLO box + depth, floor points dropped): fit the object's 3D points (centre, top height, long axis).
     Correct the arm extension and drive the base along x by the error. Repeat until within 1 cm.
  3. Roll the wrist so the fingers close across the object's short side; check once more.
  4. Lower the lift until the grasp centre is just below the top surface, close, lift back up.
"""
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from trash_robot import vision
from trash_robot.config import (DROP_CLEARANCE, GRASP_BELOW_TOP, GRASP_MIN_Z, GRIPPER_CLOSE, GRIPPER_OPEN,
                                HELD_ABOVE, MAX_LIFT, PREGRASP_LIFT)

GRASP_CENTER = "link_grasp_center"
FINGERS = ("link_gripper_fingertip_left", "link_gripper_fingertip_right")
ARM_MAX = 0.52              # m: telescoping arm extension limit
PITCH_DOWN = -1.57          # rad: gripper pointing straight down
ABOVE_FLOOR = 0.008         # m: depth points lower than this are floor, not the object
MAX_BASE_FIX = 0.15         # m: don't correct the base by more than this with the arm out
DEBUG_DIR = Path(__file__).resolve().parent.parent / "captures"


@dataclass
class Seen:
    centre: np.ndarray       # (x, y) of the object's top surface, base frame (m)
    top_z: float             # height of the top surface (m)
    axis: np.ndarray | None  # unit (x, y) along the object's long side, None if roughly round
    n: int                   # 3D points used


def locate(robot, cls, save_debug=True) -> Seen | None:
    """Find the trash (preferring class `cls`) in the gripper camera and place it in 3D (base frame) using depth."""
    img, depth, T = robot.gripper_snapshot()
    obj = vision.object_mask(img, cls)          # box of the best YOLO detection
    if save_debug:
        DEBUG_DIR.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(str(DEBUG_DIR / f"gripper_{stamp}.png"), img)
        if obj is not None:
            cv2.imwrite(str(DEBUG_DIR / f"gripper_{stamp}_object.png"), obj)
    if obj is None:
        return None
    P = vision.mask_points(obj, depth, robot.gcam.intrinsics, T, near=0.07, far=1.0)  # D405 range, base frame
    P = P[P[:, 2] > ABOVE_FLOOR]                              # the box includes floor: drop it
    if len(P) < 50:
        return None
    top_z = float(np.percentile(P[:, 2], 90))
    top = P[P[:, 2] > top_z - 0.015]                          # top surface only: clean outline
    centre = np.median(top[:, :2], axis=0)
    w, V = np.linalg.eigh(np.cov((top[:, :2] - centre).T))
    axis = V[:, 1] if w[1] > 2.0 * max(w[0], 1e-9) else None  # clearly longer one way
    return Seen(centre, top_z, axis, len(P))


def reach_over(robot, xy):
    """Put the grasp centre above base-frame point xy: arm extension for y, base drive for x."""
    gc = robot.T_base(GRASP_CENTER)[:3, 3]
    arm = robot.r.arm.status["pos"]
    ext = arm + (gc[1] - xy[1])                # arm extends along base -y
    if not 0.0 <= ext <= ARM_MAX:
        print(f"  object out of arm range (needs extension {ext:.2f} m); clipping")
    robot.arm_to(float(np.clip(ext, 0.0, ARM_MAX)))
    dx = xy[0] - gc[0]
    if abs(dx) > 0.005:
        if abs(dx) > MAX_BASE_FIX:
            print(f"  base correction {dx:+.2f} m is too big; clipping")
        robot.drive_straight(float(np.clip(dx, -MAX_BASE_FIX, MAX_BASE_FIX)), tol=0.005)


def error(robot, seen):
    gc = robot.T_base(GRASP_CENTER)[:3, 3]
    return seen.centre - gc[:2]


def best_roll(robot, axis):
    """Wrist roll that makes the fingers close across the object's long axis (smallest such roll)."""
    if axis is None:
        return 0.0
    q = robot.joints()
    best, best_score = 0.0, np.inf
    for roll in np.linspace(-np.pi / 2, np.pi / 2, 181):
        q["joint_wrist_roll"] = roll
        d = (robot.T_base(FINGERS[0], q) - robot.T_base(FINGERS[1], q))[:2, 3]
        score = abs(d @ axis) / np.linalg.norm(d) + 0.01 * abs(roll)
        if score < best_score:
            best, best_score = roll, score
    return float(best)


def ready_pose(robot):
    """Arm in, lift up, gripper pointing down: safe for driving, and where every grasp starts."""
    robot.lift_to(PREGRASP_LIFT)               # up first, so the wrist can unfold without hitting anything
    robot.arm_to(0.0)
    robot.wrist(wrist_yaw=0.0)
    robot.wrist(wrist_pitch=PITCH_DOWN, wrist_roll=0.0)


def pregrasp(robot, xy_base):
    ready_pose(robot)
    robot.gripper(GRIPPER_OPEN)
    reach_over(robot, xy_base)


def retreat(robot):
    robot.lift_to(PREGRASP_LIFT)
    robot.arm_to(0.0)


def grasp(robot, cls, xy_world):
    """Pick up `cls`, whose floor position (odometry frame) the head camera estimated. True if held."""
    if not robot.homed():
        raise RuntimeError("Home the robot first (stretch_robot_home.py): the arm needs it.")
    print("Pre-grasp: hovering over the head camera's estimate")
    pregrasp(robot, robot.to_base(xy_world))

    # Switch to the gripper camera: close the loop on where the object is relative to the gripper.
    seen = None
    for i in range(4):
        s = locate(robot, cls)
        if s is None:
            break
        seen = s
        e = error(robot, seen)
        print(f"  gripper cam: top at {seen.top_z:.3f} m, off by ({e[0]:+.3f}, {e[1]:+.3f}) m")
        if np.all(np.abs(e) < 0.01):
            break
        reach_over(robot, seen.centre)
    if seen is None:
        print("Gripper camera can't see it. Check captures/gripper_*.png.")
        retreat(robot)
        return False

    roll = best_roll(robot, seen.axis)
    print(f"  wrist roll {roll:+.2f} rad")
    robot.wrist(wrist_roll=roll)
    s = locate(robot, cls)                     # the camera orbits with the roll: look again
    if s is not None:
        seen = s
        if np.any(np.abs(error(robot, seen)) > 0.01):
            reach_over(robot, seen.centre)

    z_goal = max(seen.top_z - GRASP_BELOW_TOP, GRASP_MIN_Z)
    gc_z = robot.T_base(GRASP_CENTER)[2, 3]
    print(f"  descending: grasp centre {gc_z:.3f} -> {z_goal:.3f} m")
    robot.lift_to(robot.r.lift.status["pos"] + (z_goal - gc_z))
    pos = robot.gripper(GRIPPER_CLOSE)
    robot.lift_to(PREGRASP_LIFT)
    held = robot.gripper_pos() > HELD_ABOVE
    print(f"  gripper closed at {pos:.0f} (empty closes to about {GRIPPER_CLOSE}): "
          f"{'holding it' if held else 'missed'}")
    retreat(robot)                             # arm back in before anything drives
    return held


def drop(robot, xy_base, top_z):
    """Hold the gripper DROP_CLEARANCE above a bin whose top is at top_z (base-frame xy), let go."""
    z_goal = top_z + DROP_CLEARANCE
    gc_z = robot.T_base(GRASP_CENTER)[2, 3]
    lift = robot.r.lift.status["pos"] + (z_goal - gc_z)
    if lift > MAX_LIFT:
        print(f"  bin too tall for the lift (needs {lift:.2f} m); dropping from {MAX_LIFT} m")
    robot.lift_to(min(lift, MAX_LIFT))         # up before reaching out, so the arm clears the rim/rod
    reach_over(robot, xy_base)
    print(f"  dropping from {robot.T_base(GRASP_CENTER)[2, 3]:.2f} m (bin top {top_z:.2f} m)")
    robot.gripper(GRIPPER_OPEN)
    time.sleep(1.0)
    robot.arm_to(0.0)
    robot.lift_to(PREGRASP_LIFT)
