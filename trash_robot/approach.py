"""Find the closest target (config.TARGETS), park with it on the arm side, optionally pick it up.

    python3 -m trash_robot.approach                 # MuJoCo viewer + detection window
    MUJOCO_GL=osmesa python3 -m trash_robot.approach --headless
    python3 -m trash_robot.approach --real          # on the Stretch itself
    python3 -m trash_robot.approach --real --look-only   # just scan and print what it sees
    python3 -m trash_robot.approach --real --grasp       # park, then pick it up
"""
import argparse
import os

import cv2
import numpy as np

from trash_robot import vision
from trash_robot.config import ARM_X, HEAD_PANS, REFINE_AT, SIDE_DIST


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


def refine(robot, show, cls, xy):
    """Look again; keep the nearby detection if there is one (whatever its label: YOLO can relabel
    the same object from a different distance)."""
    again = [d for d in look(robot, show) if np.linalg.norm(d.xy - xy) < 0.3]
    return min(again, key=lambda d: np.linalg.norm(d.xy - xy)).xy if again else xy


def park_beside(robot, show, cls, xy, side_dist=SIDE_DIST, relook=None):
    """Stop side_dist from the object, then turn so it's on the right: the side the arm extends to.

    Stretch drives like a wheelchair (no sideways motion), so: face it, back/forward to side_dist,
    turn 90 deg left, then creep forward/back so the object lies on the arm's line (base x = ARM_X).
    relook(xy) -> better xy; defaults to a head-camera floor detection of cls.
    """
    relook = relook or (lambda p: refine(robot, show, cls, p))
    robot.face(xy)
    xy = relook(xy)
    robot.drive_straight(float(np.linalg.norm(xy - robot.pose()[:2]) - side_dist))
    robot.face(xy)
    xy = relook(xy)                            # last head-camera fix, from close up and straight on
    robot.turn_by(np.pi / 2)                    # object now on the right (-y), where the arm reaches
    bx, by = robot.to_base(xy)
    robot.drive_straight(float(bx - ARM_X))
    bx, by = robot.to_base(xy)
    print(f"Parked: {cls} at {-by:.2f} m to the right, {bx - ARM_X:+.3f} m off the arm line.")
    return xy


def go_to(robot, xy):
    """Drive to REFINE_AT short of xy if it's farther than that (park_beside does the rest)."""
    if np.linalg.norm(xy - robot.pose()[:2]) > REFINE_AT:
        robot.drive_to(point_before(robot, xy, REFINE_AT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--real", action="store_true", help="drive the real Stretch instead of the sim")
    ap.add_argument("--look-only", action="store_true", help="scan and print detections, don't drive")
    ap.add_argument("--grasp", action="store_true", help="after parking, pick it up (real robot only)")
    args = ap.parse_args()
    if args.grasp and not args.real:
        ap.error("--grasp needs --real")
    show = bool(os.environ.get("DISPLAY")) and not args.headless

    if args.real:
        from trash_robot.real_robot import RealRobot as Robot
    else:
        from trash_robot.robot import Robot
    robot = Robot(headless=args.headless)
    try:
        robot.start()
        dets = []
        for pan in HEAD_PANS:
            robot.move_head(pan)
            dets += look(robot, show)
        robot.move_head(0.0)
        if not dets:
            print("Nothing to pick up in front of the robot.")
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

        # 3. Drive to 1 m and look again to refine its position, then park with it on the arm side.
        go_to(robot, xy)
        xy = park_beside(robot, show, cls, xy)

        # 4. Pick it up (switches to the gripper camera for the final alignment).
        #    Keep trying until it's held: grasp() retries with the gripper camera on its own; if that
        #    loses the object, re-park with the head camera and go again. Ctrl-C to give up.
        # !!!! We need a better way to determine if an object is picked up. This does not work right now.
        if args.grasp:
            from trash_robot.grasp import grasp
            while not grasp(robot, cls, xy, show):
                print("Grasp failed; repositioning and trying again.")
                xy = park_beside(robot, show, cls, xy)
            print("Picked it up.")
    except ConnectionError:
        print("The simulator stopped mid-run (was the MuJoCo viewer window closed?).")
    finally:
        robot.stop()
        if show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
