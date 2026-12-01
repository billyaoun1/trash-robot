"""Patrol (real robot): scan, pick up trash, drop it in the bin, back away, scan again.

    python3 -m trash_robot.patrol                 # until Ctrl-C
    python3 -m trash_robot.patrol --cycles 1      # stop after one object is in the bin
    python3 -m trash_robot.patrol --headless      # no detection window
    python3 -m trash_robot.patrol --scan-only     # one spin; print every pale patch and why it is/isn't the rod

One cycle:
  1. Scan: spin on the spot in SCAN_STEP_DEG steps; at each heading tilt the head far then near and
     look. Collects trash (config.TARGETS, placed on the floor as before) and the bin (the rod's
     colour + head depth, which gives its position and height; the rod is centred on the bucket).
  2. Pick the trash farthest from the bin (closest to the robot if the bin isn't known yet).
     Trash within BIN_EXCLUDE of the bin is ignored: that's what was just dropped.
  3. Drive over, park with it on the arm side, grasp (approach.py / grasp.py, unchanged).
  4. Drive to the bin, park with it on the arm side, lift above its top, reach over it, let go.
  5. Face the bin and back away BACKOFF, then go to 1.
"""
import argparse
import math
import os
import time
from dataclasses import dataclass

import cv2
import numpy as np

from trash_robot import vision
from trash_robot.approach import go_to, park_beside
from trash_robot.config import (BACKOFF, BIN, BIN_EXCLUDE, BIN_SIDE_DIST, HEAD_TILT, MAX_RANGE, ROD_HEIGHT,
                                ROD_LENGTH, ROD_WIDTH, SCAN_STEP_DEG,
                                SCAN_TILTS)
from trash_robot.grasp import drop, grasp, ready_pose


@dataclass
class Bin:
    xy: np.ndarray      # odometry frame (m)
    top_z: float        # height of the rod's top (m)
    n: int              # 3D points behind the estimate


@dataclass
class Trash:
    cls: str
    xy: np.ndarray
    n: int              # how many looks saw it


# --- seeing ----------------------------------------------------------------------------------------

@dataclass
class RodCandidate:
    xy: np.ndarray
    top_z: float
    n: int
    height: float       # median height above the floor (m)
    length: float       # extent along its long side, horizontally (m)
    width: float        # extent across, horizontally (m); depth noise makes this > the real 2.5 cm
    rise: float         # vertical extent (m): small for a horizontal rod
    ok: bool
    why: str


def rod_candidates(raw, depth, cam, T_world_cam):
    """Every pale patch in one head frame, measured in 3D with depth and checked against the rod's
    shape: horizontal, ~ROD_LENGTH long, thin, ROD_HEIGHT off the floor. Walls, lights, glare on
    the floor and white paper fail one of those. A patch cut off by the image edge is rejected too:
    its shape can't be judged (a strip of wall at the bottom of the view looks like a bar)."""
    mask = vision.colour_mask(raw, BIN, despeckle=False)              # thin rod: don't erase it
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area < 15:
            continue
        cut = x <= 1 or y <= 1 or x + w >= mask.shape[1] - 1 or y + h >= mask.shape[0] - 1
        P = vision.mask_points((labels == k).astype(np.uint8), depth, cam, T_world_cam, near=0.3, far=MAX_RANGE)
        if len(P) < 10:
            continue
        xy = P[:, :2]
        c = np.median(xy, axis=0)
        _, V = np.linalg.eigh(np.cov((xy - c).T))
        along, across = (xy - c) @ V[:, 1], (xy - c) @ V[:, 0]
        span = lambda v: float(np.percentile(v, 95) - np.percentile(v, 5))
        length, width, rise = span(along), span(across), span(P[:, 2])
        height = float(np.median(P[:, 2]))
        checks = [(ROD_HEIGHT[0] < height < ROD_HEIGHT[1], f"height {height:.2f} m"),
                  (0.4 * ROD_LENGTH < length < 1.5 * ROD_LENGTH, f"length {length:.2f} m"),
                  (width < max(0.15, 4 * ROD_WIDTH) and length > 2.5 * width, f"width {width:.2f} m"),
                  (rise < 0.15, f"vertical extent {rise:.2f} m"),
                  (not cut, "cut off by the image edge")]
        bad = [why for good, why in checks if not good]
        out.append(RodCandidate(c, float(np.percentile(P[:, 2], 95)), len(P), height, length, width, rise,
                                not bad, ", ".join(bad) or "rod-shaped"))
    return out


def find_bin(raw, depth, cam, T_world_cam, verbose=False):
    """The bin (its rod) in one head frame, or None: the biggest pale patch shaped like the rod."""
    cands = rod_candidates(raw, depth, cam, T_world_cam)
    if verbose:
        for r in cands:
            print(f"    pale patch at ({r.xy[0]:+.2f}, {r.xy[1]:+.2f}): {'ROD' if r.ok else 'rejected'} "
                  f"(h {r.height:.2f}, len {r.length:.2f}, wid {r.width:.2f}, rise {r.rise:.2f}; {r.why})")
    rods = [r for r in cands if r.ok]
    if not rods:
        return None
    r = max(rods, key=lambda r: r.n)
    return Bin(r.xy, r.top_z, r.n)


def look_all(robot, show, verbose=False):
    """One head frame: (trash detections, bin or None)."""
    raw, depth, T = robot.snapshot_rgbd()
    upright = cv2.rotate(raw, cv2.ROTATE_90_CLOCKWISE)
    dets = vision.detect(upright, T, robot.camera)
    b = find_bin(raw, depth, robot.camera, T, verbose)
    if show:
        img = vision.draw(upright, dets)
        if b is not None:
            cv2.putText(img, f"bin ({b.xy[0]:.2f},{b.xy[1]:.2f}) top {b.top_z:.2f}", (3, 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 200, 0), 1)
        cv2.imshow("patrol", img)
        cv2.waitKey(1)
    return dets, b


def cluster(dets, radius=0.3):
    """Same object seen from several looks -> one Trash at the mean position."""
    groups = []
    for d in dets:
        g = next((g for g in groups if g[0] == d.cls and np.linalg.norm(np.mean(g[1], axis=0) - d.xy) < radius), None)
        if g:
            g[1].append(d.xy)
        else:
            groups.append((d.cls, [d.xy]))
    return [Trash(c, np.mean(xs, axis=0), len(xs)) for c, xs in groups]


def merge_bins(bins):
    """Best bin sighting (most points), averaged with the others that agree with it."""
    if not bins:
        return None
    best = max(bins, key=lambda b: b.n)
    agree = [b for b in bins if np.linalg.norm(b.xy - best.xy) < 0.4]
    w = np.array([b.n for b in agree], float)
    return Bin(np.average([b.xy for b in agree], axis=0, weights=w),
               float(np.average([b.top_z for b in agree], weights=w)), int(w.sum()))


def scan(robot, show, verbose=False):
    """Spin a full turn, looking far and near at each heading. -> (list of Trash, Bin or None)."""
    steps = round(360 / SCAN_STEP_DEG)
    tilts = list(SCAN_TILTS)
    dets, bins = [], []
    for i in range(steps):
        for tilt in tilts:
            robot.move_head(0.0, tilt)
            ds, b = look_all(robot, show, verbose)
            here = robot.pose()[:2]
            dets += [d for d in ds if np.linalg.norm(d.xy - here) < MAX_RANGE]
            if b is not None:
                bins.append(b)
        tilts.reverse()                         # far, near / near, far: less head travel
        if i < steps - 1:
            robot.turn_by(math.radians(SCAN_STEP_DEG))
    robot.move_head(0.0, HEAD_TILT)
    return cluster(dets), merge_bins(bins)


# --- deciding -------------------------------------------------------------------------------------

def choose(trash, bin_, robot, failed):
    """Farthest from the bin first; skip what's in the bin and spots we've failed at twice."""
    def failures(xy):
        return sum(np.linalg.norm(f - xy) < 0.3 for f in failed)

    cands = [t for t in trash if failures(t.xy) < 2
             and (bin_ is None or np.linalg.norm(t.xy - bin_.xy) > BIN_EXCLUDE)]
    if not cands:
        return None
    if bin_ is None:
        here = robot.pose()[:2]
        return min(cands, key=lambda t: np.linalg.norm(t.xy - here))
    return max(cands, key=lambda t: np.linalg.norm(t.xy - bin_.xy))


# --- doing ----------------------------------------------------------------------------------------

def deliver(robot, show, bin_):
    """Drive to the bin, park with it on the arm side, drop, back away. Returns the updated Bin."""
    latest = {"bin": bin_}

    def relook(xy):
        _, b = look_all(robot, show)
        if b is not None and np.linalg.norm(b.xy - xy) < 0.6:
            latest["bin"] = b
            return b.xy
        return xy

    print(f"To the bin at ({bin_.xy[0]:+.2f}, {bin_.xy[1]:+.2f})")
    go_to(robot, bin_.xy)
    park_beside(robot, show, BIN, bin_.xy, side_dist=BIN_SIDE_DIST, relook=relook)
    b = latest["bin"]
    drop(robot, robot.to_base(b.xy), b.top_z)
    robot.face(b.xy)
    robot.drive_straight(-BACKOFF)
    return b


def patrol(robot, show, cycles=None):
    ready_pose(robot)
    bin_, failed, done = None, [], 0
    while cycles is None or done < cycles:
        print("Scanning...")
        trash, seen = scan(robot, show)
        if seen is not None:
            bin_ = seen
            print(f"  bin at ({bin_.xy[0]:+.2f}, {bin_.xy[1]:+.2f}), top {bin_.top_z:.2f} m")
        for t in trash:
            print(f"  {t.cls} at ({t.xy[0]:+.2f}, {t.xy[1]:+.2f}) ({t.n} looks)")
        target = choose(trash, bin_, robot, failed)
        if target is None:
            print("  nothing to pick up; scanning again")
            time.sleep(2.0)
            continue

        print(f"-> {target.cls} at ({target.xy[0]:+.2f}, {target.xy[1]:+.2f})")
        go_to(robot, target.xy)
        xy = park_beside(robot, show, target.cls, target.xy)
        if not grasp(robot, target.cls, xy):
            print("  grasp failed; back to scanning")
            failed.append(xy)
            continue

        for _ in range(3):                      # holding it: find the bin if we haven't yet
            if bin_ is not None:
                break
            print("Looking for the bin...")
            _, bin_ = scan(robot, show)
        if bin_ is None:
            print("Can't find the bin (check vision.COLOURS['bin'] with capture.py). Stopping, still holding it.")
            return
        bin_ = deliver(robot, show, bin_)
        done += 1
        print(f"Delivered {done} so far.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true", help="no detection window")
    ap.add_argument("--cycles", type=int, default=None, help="stop after this many objects are in the bin")
    ap.add_argument("--scan-only", action="store_true", help="one spin, print what it sees, don't pick up")
    args = ap.parse_args()
    show = bool(os.environ.get("DISPLAY")) and not args.headless

    from trash_robot.real_robot import RealRobot
    robot = RealRobot()
    try:
        robot.start()
        if not robot.homed():
            raise SystemExit("Home the robot first: stretch_robot_home.py")
        if args.scan_only:
            trash, bin_ = scan(robot, show, verbose=True)
            print("bin:", "not found" if bin_ is None else
                  f"({bin_.xy[0]:+.2f}, {bin_.xy[1]:+.2f}), top {bin_.top_z:.2f} m")
            for t in trash:
                print(f"{t.cls} at ({t.xy[0]:+.2f}, {t.xy[1]:+.2f}) ({t.n} looks)")
        else:
            patrol(robot, show, args.cycles)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        robot.stop()
        if show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
