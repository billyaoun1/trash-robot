"""Is the hand turned the way the robot thinks it is? Measures config.WRIST_ROLL_OFFSET.

    python3 -m trash_robot.wrist_check

The hand goes to its hover pose, pointing down. Put one piece of trash on the floor under it and press
Enter. The robot then looks at it with the gripper camera from five places a few cm apart (arm out and
in, base forward and back) without touching it. The object hasn't moved, so all five looks should put
it at the same spot on the floor. If the wrist's real roll differs from what it reports, the camera's
view is turned and the five spots spread out. The roll offset that pulls them back together is the answer.
"""
import argparse
import math

import numpy as np

from trash_robot.config import GRIPPER_MAX_BOX_FRAC, GRIPPER_OPEN, WRIST_ROLL_OFFSET

ROLL_JOINT = "joint_wrist_roll"
VIEWS = ((0.00, 0.00), (0.05, 0.00), (-0.05, 0.00), (0.00, 0.05), (0.00, -0.05))   # (arm, base) m from the start


def spot(fk, q, pose, cam_pt, extra=0.0):
    """Where a point seen at cam_pt (camera frame) is on the floor (odometry frame), if the wrist's
    roll is `extra` more than q says. fk(q) -> the camera's 4x4 pose in the base frame."""
    q = dict(q)
    q[ROLL_JOINT] += extra
    p = fk(q) @ cam_pt
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return np.array([x + c * p[0] - s * p[1], y + s * p[0] + c * p[1]])


def spread(fk, views, extra=0.0):
    """RMS distance (m) of the looks' spots from their mean."""
    pts = np.array([spot(fk, q, pose, cam_pt, extra) for q, pose, cam_pt in views])
    return float(np.sqrt(((pts - pts.mean(axis=0)) ** 2).sum(axis=1).mean()))


def best_extra(fk, views, step_deg=0.5):
    """(extra roll in rad that makes the looks agree best, spread there in m)."""
    tries = np.radians(np.arange(-180.0, 180.0, step_deg))
    spreads = [spread(fk, views, e) for e in tries]
    i = int(np.argmin(spreads))
    return float(tries[i]), spreads[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offset", type=float, default=WRIST_ROLL_OFFSET,
                    help="WRIST_ROLL_OFFSET to start from, rad (default: config.py's)")
    ap.add_argument("--arm", type=float, default=0.30, help="arm extension to hover at, m")
    args = ap.parse_args()

    from trash_robot import grasp, vision
    from trash_robot.real_robot import GRIPPER_CAMERA_LINK, RealRobot
    robot = RealRobot(roll_offset=args.offset)
    try:
        robot.start()
        if not robot.homed():
            raise SystemExit("Home the robot first: stretch_robot_home.py")
        grasp.ready_pose(robot)
        robot.gripper(GRIPPER_OPEN)
        robot.arm_to(args.arm)
        input("Put one piece of trash on the floor right under the hand, step back, and press Enter... ")

        fk = lambda q: robot.T_base(GRIPPER_CAMERA_LINK, q)
        views, at = [], 0.0
        for d_arm, base in VIEWS:
            robot.arm_to(args.arm + d_arm)
            if abs(base - at) > 1e-6:
                robot.drive_straight(base - at, tol=0.005)
                at = base
            img, depth, T = robot.gripper_snapshot()
            q, pose = robot.joints(), robot.pose()
            obj = vision.object_mask(img, None, max_area_frac=GRIPPER_MAX_BOX_FRAC)
            fit = grasp._fit(robot, obj, depth, T)
            if fit is None:
                print(f"  arm {d_arm * 100:+.0f} cm, base {base * 100:+.0f} cm: can't see it")
                continue
            seen = fit[0]
            cam_pt = np.linalg.inv(T) @ np.array([seen.centre[0], seen.centre[1], seen.top_z, 1.0])
            views.append((q, pose, cam_pt))
            w = spot(fk, q, pose, cam_pt)
            print(f"  arm {d_arm * 100:+.0f} cm, base {base * 100:+.0f} cm: object at ({w[0]:+.3f}, {w[1]:+.3f})")
        robot.arm_to(args.arm)
        robot.drive_straight(-at, tol=0.005)

        if len(views) < 4:
            raise SystemExit("Not enough looks saw the object. Try something the gripper camera boxes well.")
        now = spread(fk, views)
        extra, best = best_extra(fk, views)
        total = args.offset + extra
        print(f"With WRIST_ROLL_OFFSET = {args.offset:+.3f}: the looks disagree by {now * 100:.1f} cm.")
        print(f"Best fit: {extra:+.3f} rad ({math.degrees(extra):+.0f} deg) more, where they disagree by {best * 100:.1f} cm.")
        if abs(extra) < math.radians(4):
            print("That is within the noise: the setting is right.")
        elif best > 0.6 * now or best > 0.015:
            print("That doesn't pull the looks together well, so don't trust it: run again, or it isn't the roll.")
        else:
            print(f"Set WRIST_ROLL_OFFSET = {total:+.3f} in config.py, then run this again to check it "
                  f"(or try it first: TRASH_WRIST_ROLL_OFFSET={total:+.3f} python3 -m trash_robot.wrist_check).")
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        robot.stop()


if __name__ == "__main__":
    main()
