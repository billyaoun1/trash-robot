"""Walk up to the closest piece of trash in front of the robot and stop.

    python3 -m trash_robot.approach                 # MuJoCo viewer + detection window
    MUJOCO_GL=osmesa python3 -m trash_robot.approach --headless
    python3 -m trash_robot.approach --real          # on the Stretch itself
    python3 -m trash_robot.approach --real --look-only   # just scan and print what it sees
"""
import argparse
import os

import cv2
import numpy as np

from trash_robot import vision
from trash_robot.config import HEAD_PANS, REFINE_AT, STANDOFF


def look(robot, show):
    img, T_cam = robot.snapshot()
    dets = vision.detect(img, T_cam, robot.camera)
    if show:
        cv2.imshow("detections", vision.draw(img, dets))
        cv2.waitKey(1)
    return dets


def point_before(robot, xy, dist):
    """The point `dist` short of `xy` on the line from the robot."""
    here = robot.pose()[:2]
    d = xy - here
    return xy - d / np.linalg.norm(d) * dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--real", action="store_true", help="drive the real Stretch instead of the sim")
    ap.add_argument("--look-only", action="store_true", help="scan and print detections, don't drive")
    args = ap.parse_args()
    show = bool(os.environ.get("DISPLAY")) and not args.headless

    if args.real:
        from trash_robot.real_robot import RealRobot as Robot
    else:
        from trash_robot.robot import Robot
    robot = Robot(headless=args.headless)
    try:
        robot.start()
        # 1. Look right, centre, left (the body doesn't turn).
        dets = []
        for pan in HEAD_PANS:
            robot.move_head(pan)
            dets += look(robot, show)
        robot.move_head(0.0)
        if not dets:
            print("No trash in front of the robot.")
            return
        for d in dets:
            print(f"  saw {d.cls:6s} at ({d.xy[0]:+.2f}, {d.xy[1]:+.2f})")

        # 2. Pick the closest.
        here = robot.pose()[:2]
        target = min(dets, key=lambda d: np.linalg.norm(d.xy - here))
        cls, xy = target.cls, target.xy
        print(f"-> {cls} at ({xy[0]:+.2f}, {xy[1]:+.2f})")
        if args.look_only:
            return

        # 3. Drive to 1 m, look again to refine its position, then drive to 0.5 m.
        if np.linalg.norm(xy - here) > REFINE_AT:
            robot.drive_to(point_before(robot, xy, REFINE_AT))
            robot.face(xy)
            again = [d for d in look(robot, show) if d.cls == cls and np.linalg.norm(d.xy - xy) < 0.3]
            if again:
                xy = min(again, key=lambda d: np.linalg.norm(d.xy - xy)).xy
        robot.drive_to(point_before(robot, xy, STANDOFF))
        robot.face(xy)
        look(robot, show)
        print(f"Arrived {np.linalg.norm(xy - robot.pose()[:2]):.2f} m from the {cls}.")
    except ConnectionError:
        print("The simulator stopped mid-run (was the MuJoCo viewer window closed?).")
    finally:
        robot.stop()
        if show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
