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

from trash_robot import lidar, planner, vision
from trash_robot.config import (ARM_X, AVOID_MARGIN, HEAD_PANS, PLAN_BACKUP, PLAN_MAP_REPLANS, PLAN_REPLANS,
                                REFINE_AT, SIDE_DIST)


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


def route(start, goal, avoid, depth=4):
    """Waypoints for driving from start to goal in straight legs (goal is the last one), going round
    the things in `avoid`: (xy, radius) pairs the base's centre should stay `radius` away from.

    Takes the first thing the straight line passes too close to, puts a waypoint beside it (on the side
    the line already favours, radius + AVOID_MARGIN out), and plans both halves again the same way.
    Things already within their radius of the start or the goal are ignored: no route can fix those.
    """
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    length = float(np.linalg.norm(goal - start))
    if depth == 0 or length < 1e-6:
        return [goal]
    u = (goal - start) / length
    first = None
    for c, r in avoid:
        c = np.asarray(c, float)
        if np.linalg.norm(c - start) < r or np.linalg.norm(c - goal) < r:
            continue
        along = float((c - start) @ u)
        side = float(u[0] * (c - start)[1] - u[1] * (c - start)[0])     # + = the thing is to the path's left
        if 0.0 < along < length and abs(side) < r and (first is None or along < first[0]):
            first = (along, c, r, side)
    if first is None:
        return [goal]
    _, c, r, side = first
    left = np.array([-u[1], u[0]])
    waypoint = c + (-1.0 if side >= 0 else 1.0) * left * (r + AVOID_MARGIN)
    return route(start, waypoint, avoid, depth - 1) + route(waypoint, goal, avoid, depth - 1)


def stop_point(here, xy, dist, avoid):
    """Where to stop `dist` short of xy: on the straight line from `here` if that spot is clear,
    otherwise the nearest clear spot round the circle of radius `dist` about xy (tried in 15 deg
    steps either way, up to 120 deg). Falls back to the straight-line spot if nothing is clear."""
    here, xy = np.asarray(here, float), np.asarray(xy, float)
    back = (here - xy) / np.linalg.norm(here - xy)
    for deg in [0] + [sign * d for d in range(15, 121, 15) for sign in (1, -1)]:
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        p = xy + dist * np.array([c * back[0] - s * back[1], s * back[0] + c * back[1]])
        if all(np.linalg.norm(p - np.asarray(o, float)) >= r for o, r in avoid):
            return p
    return xy + dist * back


def cut_at(start, legs, xy, dist):
    """The waypoints up to where the path first comes within `dist` of xy (ending exactly there). A
    route round something can reach the circle from another side than the straight line would."""
    pts = [np.asarray(start, float)] + [np.asarray(p, float) for p in legs]
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        d, f = b - a, a - xy                    # points a + t d, t in [0, 1]; |a + t d - xy| = dist where
        A, B, C = d @ d, 2 * f @ d, f @ f - dist ** 2       # A t^2 + B t + C = 0
        if C <= 0:
            t = 0.0                             # a is already within reach
        elif A == 0 or B * B - 4 * A * C < 0:
            continue                            # this leg never comes within reach
        else:
            t = (-B - np.sqrt(B * B - 4 * A * C)) / (2 * A)
            if not 0 <= t <= 1:
                continue
        return pts[1:i + 1] + [a + t * d]
    return legs


def go_to(robot, xy, avoid=()):
    """Drive to REFINE_AT short of xy if it's farther than that (park_beside does the rest).

    With a lidar map, the route is planned on it (planner.plan): round walls and furniture the lidar
    has seen, and the (xy, radius) things in `avoid` (other trash, the bin), keeping a margin. If the
    safety stop blocks a leg, the obstacle is in the map by then: back up PLAN_BACKUP (it stopped right
    up against it, too close to turn) and plan again, PLAN_REPLANS times. While driving, each map update
    re-checks the rest of the route; if something newly seen (e.g. hidden behind something when it
    planned) is in the way, plan again from where it is, PLAN_MAP_REPLANS times.
    Without a map (no lidar), or if the map shows no way through, the old route() round `avoid` only.
    """
    here = robot.pose()[:2]
    if np.linalg.norm(xy - here) <= REFINE_AT:
        return
    goal = stop_point(here, xy, REFINE_AT, avoid)
    stops = map_replans = 0
    while True:
        robot.update_map()
        here = robot.pose()[:2]
        legs = planner.plan(robot.lidar_map, here, goal, avoid) if robot.lidar_map is not None else None
        planned = legs is not None
        if not planned:
            if robot.lidar_map is not None:
                print("  planner: no way through on the map; trying the direct route")
            legs = route(here, goal, avoid)
        legs = cut_at(here, legs, xy, REFINE_AT)
        if len(legs) > 1:
            print(f"  going round things: {len(legs)} legs")
        left = list(legs)                      # what's still ahead, for the path check
        if planned:
            robot.path_check = lambda: planner.route_clear(robot.lidar_map, robot.pose()[:2], left, avoid)
        try:
            while left:
                robot.drive_to(left[0])
                left.pop(0)
            return
        except lidar.PathBlocked:
            map_replans += 1
            if map_replans > PLAN_MAP_REPLANS:
                raise
            print("  the map shows something new in the way: planning again")
        except lidar.Blocked:
            stops += 1
            if stops > PLAN_REPLANS:
                raise
            print("  blocked on the way: backing up and planning again round it")
            try:
                robot.path_check = None
                robot.drive_straight(-PLAN_BACKUP)     # room to turn: it stopped right up against it
            except lidar.Blocked:
                pass                                   # boxed in behind too: plan from here
        finally:
            robot.path_check = None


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
    except lidar.Blocked as e:
        print(f"Stopped: something is in the way ({e}).")
    except ConnectionError:
        print("The simulator stopped mid-run (was the MuJoCo viewer window closed?).")
    finally:
        robot.stop()
        if show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
