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
     Correct the arm extension and drive the base along x by the error. Repeat until the grasp centre
     projects near the middle of the YOLO box (within CENTRE_FRAC of its width/height).
  3. Roll the wrist so the fingers close across the object's short side; check once more.
  4. Lower the lift until the grasp centre is just below the top surface, close, lift back up.
  5. Check it's held (config.HELD_CHECK). "both": a miss only if the gripper closed all the way and the
     camera still sees the object on the floor. "none": no check, it counts as held. "camera": look down again with the gripper camera; if the object
     is still lying where it was, it was missed. "gripper": if the gripper closed all the way, it has
     nothing; if it stopped short, it has the object.
  6. Missed? Start over from step 1 (same sequence as the first attempt), hovering over where the gripper
     camera last saw the object, up to config.GRASP_ATTEMPTS times in all. If the gripper camera loses the object,
     stow the arm and let the caller re-park with the head camera (approach.py does, until it's held).
"""
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from trash_robot import vision
from trash_robot.config import (CENTRE_FRAC, DROP_CLEARANCE, DROP_PITCH, GRASP_ATTEMPTS, GRIPPER_MAX_BOX_FRAC, GRASP_BELOW_TOP,
                                GRASP_MIN_Z, GRIPPER_CLOSE, GRIPPER_CLOSED_TOL, GRIPPER_OPEN, HELD_CHECK, MAX_LIFT,
                                PREGRASP_LIFT)

GRASP_CENTER = "link_grasp_center"
FINGERS = ("link_gripper_fingertip_left", "link_gripper_fingertip_right")
ARM_MAX = 0.52              # m: telescoping arm extension limit
PITCH_DOWN = -1.57          # rad: gripper pointing straight down
ABOVE_FLOOR = 0.008         # m: depth points lower than this are floor, not the object
MAX_BASE_FIX = 0.35         # m: don't correct the base by more than this with the arm out
ARM_RETRACTED = 0.03        # m: arm extension below this counts as fully retracted (gripper beside the base)
RETRACTED_MIN_Z = 0.25      # m: with the arm retracted, never lower the grasp centre below this (base below)
BELOW_FINGERS = 0.02        # m: depth points higher than (grasp centre - this) are the gripper itself
SAME_SPOT = 0.12            # m: held check: an object this close to where the target was is the target
CAME_UP = 0.4              # held check: an object whose top rose by at least this fraction of how far the hand
                           # was lifted came up with the hand; one still on the floor rose by nothing
                            # is hanging in the gripper, not lying on the floor
DEBUG_DIR = Path(__file__).resolve().parent.parent / "captures"


@dataclass
class Seen:
    centre: np.ndarray       # (x, y) of the object's top surface, base frame (m)
    top_z: float             # height of the top surface (m)
    axis: np.ndarray | None  # unit (x, y) along the object's long side, None if roughly round
    n: int                   # 3D points used
    world: np.ndarray        # (x, y) of centre in the world (odometry) frame, fixed when it was seen
    centred: bool = False    # grasp centre (blue X) projects near the middle of the YOLO box


def to_world(robot, xy_base):
    """A base-frame point in the world (odometry) frame: inverse of robot.to_base."""
    x, y, th = robot.pose()
    c, s = np.cos(th), np.sin(th)
    return np.array([x + c * xy_base[0] - s * xy_base[1], y + s * xy_base[0] + c * xy_base[1]])


def _project(T_base_cam, K, P):
    """Base-frame 3D points (N x 3) -> integer pixels (N x 2) in the gripper image; None for points behind it."""
    P = np.atleast_2d(P)
    C = (np.linalg.inv(T_base_cam) @ np.c_[P, np.ones(len(P))].T)[:3]
    z = np.where(C[2] > 1e-3, C[2], np.nan)
    return np.stack([K.fx * C[0] / z + K.cx, K.fy * C[1] / z + K.cy], axis=1)


def _px(p):
    return None if np.any(np.isnan(p)) else (int(round(p[0])), int(round(p[1])))


def show_gripper(robot, img, T, obj=None, top=None, seen=None, note=""):
    """Gripper-camera view with what alignment is doing: YOLO box (green), top-surface points used (yellow),
    object centre and long axis (red), where the grasp centre is now (cyan cross), error between them."""
    K = robot.gcam.intrinsics
    view = img.copy()
    if obj is not None:
        vs, us = np.nonzero(obj)
        cv2.rectangle(view, (int(us.min()), int(vs.min())), (int(us.max()), int(vs.max())), (0, 255, 0), 1)
    if top is not None and len(top):
        for p in _project(T, K, top[:: max(1, len(top) // 400)]):
            if (q := _px(p)) is not None:
                cv2.circle(view, q, 1, (0, 255, 255), -1)
    gc3 = robot.T_base(GRASP_CENTER)[:3, 3]
    lines = [note] if note else []
    if seen is not None:
        c3 = np.array([*seen.centre, seen.top_z])
        gc_on_top = np.array([gc3[0], gc3[1], seen.top_z])      # grasp centre dropped to the object's top
        c, g = _px(_project(T, K, c3)[0]), _px(_project(T, K, gc_on_top)[0])
        if c is not None and g is not None:
            cv2.line(view, g, c, (255, 255, 255), 1)
        if c is not None:
            cv2.circle(view, c, 5, (0, 0, 255), 2)
            if seen.axis is not None:
                a = 0.04 * np.array([*seen.axis, 0.0])
                ends = [_px(p) for p in _project(T, K, np.stack([c3 - a, c3 + a]))]
                if None not in ends:
                    cv2.line(view, ends[0], ends[1], (0, 0, 255), 2)
        if g is not None:
            cv2.drawMarker(view, g, (255, 255, 0), cv2.MARKER_CROSS, 20, 2)
        e = seen.centre - gc3[:2]
        lines.append(f"err x {e[0]*100:+.1f} cm  y {e[1]*100:+.1f} cm  top {seen.top_z*100:.1f} cm  n={seen.n}"
                     f"  {'CENTRED' if seen.centred else 'not centred'}")
    else:
        lines.append("no object" if obj is None else "object: not enough depth points")
    for i, t in enumerate(lines):
        cv2.putText(view, t, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(view, t, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imshow("gripper camera", view)
    cv2.waitKey(1)


def locate(robot, cls, save_debug=True, show=False, note="") -> Seen | None:
    """Find the trash (preferring class `cls`) in the gripper camera and place it in 3D (base frame) using depth.
    Only used while hovering (before descending), so boxes bigger than GRIPPER_MAX_BOX_FRAC of the image are
    ignored: from hover height that's the robot's own base, not a piece of trash."""
    img, depth, T = robot.gripper_snapshot()
    obj = vision.object_mask(img, cls, max_area_frac=GRIPPER_MAX_BOX_FRAC)  # box of the best YOLO detection
    if save_debug:
        DEBUG_DIR.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(str(DEBUG_DIR / f"gripper_{stamp}.png"), img)
        if obj is not None:
            cv2.imwrite(str(DEBUG_DIR / f"gripper_{stamp}_object.png"), obj)
    top, seen = None, _fit(robot, obj, depth, T)
    if seen is not None:
        seen, top = seen
    if show:
        show_gripper(robot, img, T, obj, top, seen, note)
    return seen


def _fit(robot, obj, depth, T):
    """(Seen, top-surface points) from the detection box + depth, or None."""
    if obj is None:
        return None
    vs, us = np.nonzero(obj)
    z = depth[vs, us]
    ok = (z > 0.07) & (z < 1.0)                               # D405 range; 0 = no depth
    if ok.sum() < 50:
        return None
    us, vs, z = us[ok], vs[ok], z[ok]
    K = robot.gcam.intrinsics
    pts = np.stack([(us - K.cx) / K.fx * z, (vs - K.cy) / K.fy * z, z, np.ones_like(z)])
    P = (T @ pts)[:3].T                                       # base frame
    P = P[P[:, 2] > ABOVE_FLOOR]                              # the box includes floor: drop it
    ceiling = robot.T_base(GRASP_CENTER)[2, 3] - BELOW_FINGERS
    P = P[P[:, 2] < ceiling]                                  # and the fingertips, if they're in the box
    if len(P) < 50:
        return None
    top_z = float(np.percentile(P[:, 2], 90))
    top = P[P[:, 2] > top_z - 0.015]                          # top surface only: clean outline
    centre = np.median(top[:, :2], axis=0)
    w, V = np.linalg.eigh(np.cov((top[:, :2] - centre).T))
    axis = V[:, 1] if w[1] > 2.0 * max(w[0], 1e-9) else None  # clearly longer one way
    return Seen(centre, top_z, axis, len(P), to_world(robot, centre), _centred(robot, obj, T, top_z)), top


def _centred(robot, obj, T, top_z):
    """Pixel check: is the grasp centre (dropped to the object's top) near the middle of the YOLO box?"""
    vs, us = np.nonzero(obj)
    u0, u1, v0, v1 = us.min(), us.max(), vs.min(), vs.max()
    gc = robot.T_base(GRASP_CENTER)[:3, 3]
    u, v = _project(T, robot.gcam.intrinsics, np.array([gc[0], gc[1], top_z]))[0]
    if np.isnan(u):
        return False
    return (abs(u - (u0 + u1) / 2) < CENTRE_FRAC * (u1 - u0)
            and abs(v - (v0 + v1) / 2) < CENTRE_FRAC * (v1 - v0))


def reach_over(robot, xy, gc=None):
    """Put the grasp centre above base-frame point xy: arm extension for y, base drive for x.
    gc: where the grasp centre counts as being (default: where it is now). drop() passes where it is
    with the hand pointing down, then makes the reach with the hand raised."""
    gc = robot.T_base(GRASP_CENTER)[:3, 3] if gc is None else gc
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
    """Hover over xy_base, gripper down and open."""
    ready_pose(robot)
    robot.gripper(GRIPPER_OPEN)
    reach_over(robot, xy_base)


def retreat(robot, drop=False):
    robot.lift_to(PREGRASP_LIFT)
    if drop:
        robot.gripper(GRIPPER_OPEN)
    robot.arm_to(0.0)


def align(robot, cls, show=False):
    """Close the loop with the gripper camera: move until the grasp centre is over the object.
    Returns what it saw last, or None if the gripper camera can't see it: either from the start, or no
    longer after the arm moved over where it was seen. In that second case the first look was of
    something else, or of something that isn't there; descending on it closes the gripper on nothing
    (both failed grasps in the four-item run on the robot, Dec 4)."""
    lost = "  gripper cam: lost it after moving over where it was; not descending blind"
    seen, moved = None, False                  # moved: the arm has moved since the last sighting
    for i in range(4):
        s = locate(robot, cls, show=show, note=f"align step {i + 1}")
        if s is None:
            if seen is not None:
                print(lost)
            return None
        seen, moved = s, False
        e = error(robot, seen)
        print(f"  gripper cam: top at {seen.top_z:.3f} m, off by ({e[0]:+.3f}, {e[1]:+.3f}) m, "
              f"{'centred' if seen.centred else 'not centred'} in the box")
        if seen.centred:                       # blue X near the middle of the green box
            break
        reach_over(robot, seen.centre)
        moved = True

    roll = best_roll(robot, seen.axis)
    print(f"  wrist roll {roll:+.2f} rad")
    robot.wrist(wrist_roll=roll)
    s = locate(robot, cls, show=show, note=f"after roll {roll:+.2f} rad")  # camera orbits with the roll
    if s is None:
        if moved:                              # the last correction was never confirmed by a look
            print(lost)
            return None
    else:
        seen = s
        if not seen.centred:
            reach_over(robot, seen.centre)
            if show:
                locate(robot, cls, save_debug=False, show=True, note="final, before descending")
    return seen


def still_on_floor(robot, cls, seen, show=False, grasp_z=None):
    """Held check by camera, after closing and lifting back to hover height: is the object still lying
    where it was? Looks down with the gripper camera exactly as alignment did. Seeing nothing means the
    floor is clear. Trash it does see is the missed target if it is within SAME_SPOT of where the target
    was and did not come up with the hand: its top is about as high as before the grasp. The same
    thing hanging in the fingers has risen with the hand (by CAME_UP of the lift or more), however low
    in the fingers it hangs. grasp_z: height the grasp centre was lowered to (default: worked out from seen)."""
    s = locate(robot, cls, show=show, note="held check")
    if s is None:
        print("  held check: floor is clear under the gripper")
        return False
    gc_z = robot.T_base(GRASP_CENTER)[2, 3]
    if grasp_z is None:
        grasp_z = max(seen.top_z - GRASP_BELOW_TOP, GRASP_MIN_Z)
    lifted = gc_z - grasp_z                     # how far the hand has come up since it closed
    rose = s.top_z - seen.top_z                 # how far the top of what it sees is above the target's top before
    moved = float(np.linalg.norm(s.world - seen.world))
    on_floor = moved < SAME_SPOT and rose < CAME_UP * lifted
    print(f"  held check: sees trash {moved * 100:.0f} cm from where the target was, top at {s.top_z:.3f} m "
          f"({rose * 100:+.0f} cm; the hand came up {lifted * 100:.0f} cm, gripper at {gc_z:.3f} m): "
          f"{'still on the floor' if on_floor else 'not the target on the floor'}")
    return on_floor


def pick(robot, cls, seen, show=False):
    """Descend onto `seen`, close, lift back to hover height. True if it's in the gripper, False if missed,
    None if it didn't try because the arm is fully retracted (too close to the base to descend safely)."""
    z_goal = max(seen.top_z - GRASP_BELOW_TOP, GRASP_MIN_Z)
    arm = robot.r.arm.status["pos"]
    if arm < ARM_RETRACTED and z_goal < RETRACTED_MIN_Z:
        # Gripper is right next to the base: descending to the floor would drive it into the robot.
        print(f"  arm fully retracted ({arm:.3f} m): object too close to the base, not descending")
        return None
    gc_z = robot.T_base(GRASP_CENTER)[2, 3]
    print(f"  descending: grasp centre {gc_z:.3f} -> {z_goal:.3f} m")
    robot.lift_to(robot.lift_pos() + (z_goal - gc_z))
    robot.gripper(GRIPPER_CLOSE)
    robot.lift_to(PREGRASP_LIFT)

    # Is it in the gripper? Two signs, neither good enough alone (robot, Dec 4): the fingers stopping short
    # of fully closed is solid proof of holding something, but on thin or soft things they close all the
    # way anyway; the camera can be fooled once in a while. A wrong "missed" is the costly mistake (the
    # robot opens its hand and drops what it holds), so "both" calls a miss only when the two agree.
    # Read the gripper after lifting: an object that slipped out lets it finish closing.
    pos = robot.gripper_pos()
    stopped_short = pos > GRIPPER_CLOSE + GRIPPER_CLOSED_TOL
    print(f"  gripper at {pos:.0f} (fully closed is {GRIPPER_CLOSE}): "
          f"{'stopped short of closed: something is in it' if stopped_short else 'closed all the way'}")
    if HELD_CHECK == "none":
        held = True
        print("  -> taking it as held (HELD_CHECK is off)")
    elif HELD_CHECK == "gripper":
        held = stopped_short
        print(f"  -> {'holding it' if held else 'missed'} (by gripper)")
    elif HELD_CHECK == "camera":
        held = not still_on_floor(robot, cls, seen, show, grasp_z=z_goal)
        print(f"  -> {'holding it' if held else 'missed'} (by camera)")
    elif stopped_short:                         # "both"
        held = True
        print("  -> holding it (the gripper stopped on it)")
    else:
        held = not still_on_floor(robot, cls, seen, show, grasp_z=z_goal)
        print(f"  -> {'holding it (the gripper closed, but the object is off the floor)' if held else 'missed (the gripper closed, and the object is still on the floor)'}")
    return held

def drop(robot, xy_base, top_z):
    """Let go over a bin whose top is at top_z (base-frame xy).

    Lift until the down-pointing hand is DROP_CLEARANCE above the top. Raise the hand level
    (DROP_PITCH) for the trip over the rim, so nothing hangs below the arm; reach until the wrist is
    over the bin's centre; point the hand down again, which swings it to straight above the centre,
    and open. Back the same way."""
    z_goal = top_z + DROP_CLEARANCE
    gc_z = robot.T_base(GRASP_CENTER)[2, 3]
    lift = robot.lift_pos() + (z_goal - gc_z)
    if lift > MAX_LIFT:
        print(f"  bin too tall for the lift (needs {lift:.2f} m); dropping from {MAX_LIFT} m")
    robot.lift_to(min(lift, MAX_LIFT))         # up before anything swings or reaches out towards the bin
    hand_down = robot.T_base(GRASP_CENTER)[:3, 3]           # where the reach is measured from
    robot.wrist(wrist_pitch=DROP_PITCH)        # hand level: the fingers and the item don't hang below the arm
    reach_over(robot, xy_base, gc=hand_down)   # ... so that the hand is over the centre once it points down again
    robot.wrist(wrist_pitch=PITCH_DOWN)
    gc = robot.T_base(GRASP_CENTER)[:3, 3]
    print(f"  dropping from {gc[2]:.2f} m (bin top {top_z:.2f} m), arm out {robot.r.arm.status['pos']:.2f} m, "
          f"hand {np.linalg.norm(gc[:2] - np.asarray(xy_base)[:2]) * 100:.0f} cm from the bin's centre by its own reckoning")
    robot.gripper(GRIPPER_OPEN)
    time.sleep(1.0)
    robot.wrist(wrist_pitch=DROP_PITCH)        # level again to come back over the rim
    robot.arm_to(0.0)
    robot.wrist(wrist_pitch=PITCH_DOWN, wrist_roll=0.0)    # down while still up high, clear of the rim
    robot.lift_to(PREGRASP_LIFT)


# This does NOT work rn. We need a better way to confirm pickups.
def grasp(robot, cls, xy_world, show=False):
    """Pick up `cls`, whose floor position (odometry frame) the head camera estimated. True if held.

    Every attempt runs the same sequence: pre-grasp hover (lift, arm in, wrist square, open, reach over),
    gripper-camera alignment, descend and close. The first attempt hovers over the head camera's estimate;
    retries hover over where the gripper camera last saw the object. It tries up to GRASP_ATTEMPTS times
    while the gripper camera can still see the object. Returns False (arm stowed) when it has missed that
    many times, can't see it any more, or the object is too close to the base to reach with the arm out,
    so the caller can re-park with the head camera or move on. show: live gripper-camera window of the alignment."""
    if not robot.homed():
        raise RuntimeError("Home the robot first (stretch_robot_home.py): the arm needs it.")
    target = np.asarray(xy_world, float)[:2]   # world frame, so it stays valid when the base moves
    attempt = 0
    while True:
        attempt += 1
        print(f"Grasp attempt {attempt}: pre-grasp, hovering over "
              f"{'the head camera' if attempt == 1 else 'the last gripper camera'} estimate")
        pregrasp(robot, robot.to_base(target))
        seen = align(robot, cls, show)             # switch to the gripper camera for the last few cm
        if seen is None:
            print("Gripper camera can't see it. Check captures/gripper_*.png.")
            retreat(robot, drop=True)
            return False
        target = seen.world                    # where to hover if this attempt misses
        result = pick(robot, cls, seen, show)
        if result is None:                     # too close to the base: re-park farther away
            retreat(robot, drop=True)
            return False
        if result:
            retreat(robot)                     # arm back in before anything drives (patrol heads for the bin)
            return True
        if attempt >= GRASP_ATTEMPTS:
            print(f"Missed {attempt} times; giving up on this one for now.")
            retreat(robot, drop=True)
            return False
        # Missed: loop back to the pre-grasp hover and redo everything, exactly like the first attempt.
