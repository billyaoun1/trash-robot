"""Run the patrol loop (patrol.py) in the MuJoCo sim, with a pretend hand.

    MUJOCO_GL=osmesa python3 -m trash_robot.sim_patrol --cycles 4     # no windows; slow (~0.2x realtime)

What is real here: the scan (spin, two head tilts), trash placed on the floor from the head image,
the bin found from its ArUco markers, choosing what to pick up, driving, parking beside the trash
and beside the bin, backing away, and going round again. It's the same code the robot runs.

What is pretend:
- Grasp and drop. The sim backend has no gripper camera, so nothing is picked up. Instead the
  pretend grasp/drop check, against the scene's true positions, that the robot parked where the arm
  could have done it, and print how far off it was.
- A "picked up" object stays on the sim floor, so it's hidden from the detector from then on.
- Trash detection, if the YOLO weights (config.MODEL_FILE) or ultralytics aren't installed: the
  sim's four objects are then found by their colours and given YOLO-style labels.
"""
import argparse
import importlib.util
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from trash_robot import patrol, vision
from trash_robot.config import ARM_X, BIN_SIDE_DIST, MODEL_FILE, SCENE_FILE, SIDE_DIST, SIM_BIN_HALF_DEPTH, TRASH

ARM_REACH = (0.25, 0.80)        # m to the robot's right that the grasp centre can cover (roughly)
ALIGN_TOL = 0.05                # m: how far off the arm's line still counts as reachable
BIN_OPENING = 0.12              # m: a drop this close to the bin's true centre goes in
RIM_TOL = 0.05                  # m: error allowed in the bin's rim height

# The sim objects' colours (HSV, OpenCV hue 0-179), measured on renders of the scene, and the label
# the stand-in detector gives each.
SIM_COLOURS = {
    "can":    ("Metal",   [((0, 120, 50), (8, 255, 255)), ((172, 120, 50), (179, 255, 255))]),
    "orange": ("Waste",   [((10, 150, 60), (30, 255, 255))]),
    "block":  ("Waste",   [((108, 120, 60), (126, 255, 255))]),
    "bottle": ("Plastic", [((84, 35, 65), (106, 150, 255))]),
}


def true_positions():
    """Name -> (x, y, z) of the scene's bodies, read from the scene file."""
    bodies = ET.parse(SCENE_FILE).getroot().find("worldbody").findall("body")
    return {b.get("name"): np.array([float(v) for v in b.get("pos").split()]) for b in bodies}


def colour_detect_trash(bgr, conf=0.0, classes=None):
    """Stand-in for vision.detect_trash in the sim: one box per coloured object."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    out = []
    for label, ranges in SIM_COLOURS.values():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        mask = cv2.dilate(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), kernel, iterations=6)   # join the pieces
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for x, y, w, h, area in stats[1:]:
            if area >= 20 and w < bgr.shape[1] / 2:
                out.append(vision.Detection(label, (x + 6.0, y + 6.0, x + w - 6.0, y + h - 6.0), np.full(2, np.nan), 1.0))
    return out


class Pretend:
    """The pretend hand, plus the bookkeeping for the summary."""

    def __init__(self, robot):
        self.robot = robot
        self.true = true_positions()
        self.gone = []              # names of objects "picked up"
        self.holding = None
        self.log = []               # one line per grasp / drop
        self.scans = 0

    def nearest(self, xy):
        left = [n for n in TRASH if n not in self.gone]
        return min(left, key=lambda n: np.linalg.norm(self.true[n][:2] - xy)) if left else None

    def detect(self, real_detect):
        """vision.detect, minus what has been picked up (in the sim it's still lying there)."""
        def detect(bgr, T_world_cam, cam=vision.SIM_CAMERA, classes=None):
            return [d for d in real_detect(bgr, T_world_cam, cam, classes)
                    if all(np.linalg.norm(d.xy - self.true[n][:2]) > 0.25 for n in self.gone)]
        return detect

    def scan(self, real_scan, max_scans):
        def scan(robot, show, verbose=False, **kw):
            self.scans += 1
            if self.scans > max_scans:
                raise TimeoutError(f"more than {max_scans} scans")
            return real_scan(robot, show, verbose, **kw)
        return scan

    def grasp(self, robot, cls, xy_world):
        name = self.nearest(xy_world)
        if name is None:
            self.log.append(f"grasp: FAIL  nothing left near ({xy_world[0]:+.2f}, {xy_world[1]:+.2f})")
            return False
        bx, by = robot.to_base(self.true[name][:2])
        est = float(np.linalg.norm(xy_world - self.true[name][:2]))
        ok = abs(bx - ARM_X) < ALIGN_TOL and ARM_REACH[0] < -by < ARM_REACH[1] and est < 0.10
        self.log.append(f"grasp: {'ok  ' if ok else 'FAIL'}  {name} ({cls}): {bx - ARM_X:+.3f} m off the arm line, "
                        f"{-by:.3f} m to the right (want {SIDE_DIST}), estimate {est * 100:.1f} cm from truth")
        print("  [sim]", self.log[-1])
        if ok:
            self.gone.append(name)
            self.holding = name
        return ok

    def drop(self, robot, xy_base, top_z):
        bx, by = robot.to_base(self.true["bin"][:2])
        miss = float(np.linalg.norm(np.asarray(xy_base) - (bx, by)))
        rim = 2 * abs(float(ET.parse(SCENE_FILE).getroot().find(".//geom[@name='bin_wall_px']").get("pos").split()[2]))
        ok = miss < BIN_OPENING and ARM_REACH[0] < -by < ARM_REACH[1] and abs(top_z - rim) < RIM_TOL
        self.log.append(f"drop:  {'ok  ' if ok else 'FAIL'}  {self.holding}: release point {miss * 100:.1f} cm from the bin's centre, "
                        f"bin {-by:.3f} m to the right (want {BIN_SIDE_DIST}), {bx - ARM_X:+.3f} m off the arm line, "
                        f"rim estimated {top_z:.3f} m (true {rim:.2f})")
        print("  [sim]", self.log[-1])
        self.holding = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=len(TRASH), help="stop after this many objects are in the bin")
    ap.add_argument("--viewer", action="store_true", help="show the MuJoCo viewer (needs a display)")
    args = ap.parse_args()

    if not (MODEL_FILE.exists() and importlib.util.find_spec("ultralytics")):
        print("[sim] No YOLO weights/ultralytics here: finding the sim objects by colour instead.")
        vision.detect_trash = colour_detect_trash
    else:
        # Load the model (and with it all of torch) before MuJoCo is imported below: the other way
        # round, importing torchvision segfaults (seen with mujoco 3.2.6 + torch 2.14).
        print("[sim] Loading the YOLO model...")
        vision.detect_trash(np.zeros((vision.RAW_W, vision.RAW_H, 3), np.uint8))

    vision.BIN_HALF_DEPTH = patrol.BIN_HALF_DEPTH = SIM_BIN_HALF_DEPTH      # the sim bin, not the real one
    from trash_robot.robot import Robot
    robot = Robot(headless=not args.viewer)
    hand = Pretend(robot)
    vision.detect = hand.detect(vision.detect)
    patrol.scan = hand.scan(patrol.scan, max_scans=args.cycles + 3)
    patrol.grasp, patrol.drop, patrol.ready_pose = hand.grasp, hand.drop, lambda robot: None
    t0 = None
    try:
        robot.start()
        t0 = robot.now()
        patrol.patrol(robot, show=False, cycles=args.cycles)
    except TimeoutError as e:
        print(f"[sim] Gave up: {e}.")
    except ConnectionError:
        print("[sim] The simulator stopped mid-run.")
    finally:
        sim_time = robot.now() - t0 if t0 is not None and robot.is_running() else float("nan")
        print("\n===== sim patrol summary =====")
        for line in hand.log:
            print(line)
        drops = [l for l in hand.log if l.startswith("drop")]
        good = sum("ok" in l.split(":")[1][:6] for l in drops)
        print(f"{good} of {args.cycles} delivered ({len(drops)} drops, {hand.scans} scans), "
              f"{sim_time:.0f} s of simulated time ({sim_time / max(len(drops), 1):.0f} s per delivery)")
        robot.stop()


if __name__ == "__main__":
    main()
