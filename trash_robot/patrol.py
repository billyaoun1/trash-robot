"""Patrol (real robot): scan, pick up trash, drop it in the bin, back away, scan again.

    python3 -m trash_robot.patrol                 # until Ctrl-C
    python3 -m trash_robot.patrol --cycles 1      # stop after one object is in the bin
    python3 -m trash_robot.patrol --headless      # no detection window
    python3 -m trash_robot.patrol --scan-only     # one spin; print the rods and trash it sees

One cycle:
  1. Scan: spin on the spot in SCAN_STEP_DEG steps; at each heading tilt the head far then near and
     look. Collects trash (config.TARGETS, placed on the floor as before) and the bin (the ArUco
     markers on its sides give its centre and rim height; see config.BIN_DETECTOR).
  2. Pick the trash farthest from the bin (closest to the robot if the bin isn't known yet).
     Trash within BIN_EXCLUDE of the bin is ignored: that's what was just dropped.
  3. Drive over, park with it on the arm side, grasp (approach.py / grasp.py). Drives go round the
     other trash and the bin seen in the scan, not through them (approach.route).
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

from trash_robot import lidar, vision
from trash_robot.approach import go_to, park_beside
from trash_robot.config import (AVOID_BIN, AVOID_TRASH, BACKOFF, BIN, BIN_DETECTOR, BIN_EXCLUDE, BIN_HALF_DEPTH, BIN_SIDE_DIST,
                                HEAD_TILT, MAX_RANGE, MIN_LOOKS, PICK_ORDER, SCAN_EARLY_STOP, SCAN_STEP_DEG,
                                SCAN_TILTS)
from trash_robot.grasp import drop, grasp, ready_pose


@dataclass
class Bin:
    xy: np.ndarray      # odometry frame (m)
    top_z: float        # height of the rod's top (m)
    n: int              # weight: marker pixels (or, for the rod, 3D points) behind the estimate


@dataclass
class Trash:
    cls: str
    xy: np.ndarray
    n: int              # how many looks saw it


# --- seeing ----------------------------------------------------------------------------------------

def find_bin(raw, depth, cam, T_world_cam, verbose=False):
    """The bin in one head frame, or None. BIN_DETECTOR = "marker": from the ArUco markers taped to
    its sides (no depth needed). "rod": the longest rod rectangle (vision.find_rods), placed in 3D
    from the head depth of its pixels; the rod is centred on the bucket, so that's where to drop."""
    if BIN_DETECTOR == "marker":
        found = vision.find_bin_markers(raw, cam, T_world_cam, verbose)
        return None if found is None else Bin(found[0], found[1], int(found[2]))
    for rect in vision.find_rods(raw):
        pix = vision.rect_mask(raw.shape, rect) & vision.colour_mask(raw, BIN, despeckle=False)
        P = vision.mask_points(pix, depth, cam, T_world_cam, near=0.3, far=MAX_RANGE)
        if verbose:
            print(f"    rod {max(rect[1]):.0f}x{min(rect[1]):.0f} px, {len(P)} depth points"
                  + (f", at ({np.median(P[:, 0]):+.2f}, {np.median(P[:, 1]):+.2f}) top {np.percentile(P[:, 2], 95):.2f} m"
                     if len(P) else ""))
        if len(P) >= 10:
            return Bin(np.median(P[:, :2], axis=0), float(np.percentile(P[:, 2], 95)), len(P))
    return None


def look_all(robot, show, verbose=False):
    """One head frame: (trash detections, bin or None)."""
    raw, depth, T = robot.snapshot_rgbd()
    upright = cv2.rotate(raw, cv2.ROTATE_90_CLOCKWISE)
    dets = vision.detect(upright, T, robot.camera)
    if BIN_DETECTOR == "marker":                # the model boxes the bin's marker sheets as trash
        dets = vision.not_on_markers(dets, vision.find_markers(upright))
    for d in dets:
        d.seen_from = T[:3, 3]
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
    """Same object seen from several looks -> one Trash at the mean position. Grouped by position
    only: YOLO can label one object differently from look to look; the most common label is kept."""
    groups = []
    for d in dets:
        g = next((g for g in groups if np.linalg.norm(np.mean(g[1], axis=0) - d.xy) < radius), None)
        if g:
            g[0].append(d.cls)
            g[1].append(d.xy)
        else:
            groups.append(([d.cls], [d.xy]))
    return [Trash(max(set(cs), key=cs.count), np.mean(xs, axis=0), len(xs)) for cs, xs in groups]


def on_bin(d, bin_, margin=0.10):
    """True if a "trash" sighting is really something on the bin. The model boxes the marker sheets as
    Paper, also when a sheet is too slanted or far for its marker to be read (not_on_markers only
    catches the readable ones). Such a sighting gets placed on the floor behind the bin, in the bin's
    shadow as seen from the camera: the line of sight to that spot runs through the bin."""
    if d.seen_from is None:
        return False
    cam, height = d.seen_from[:2], float(d.seen_from[2])
    v = d.xy - cam
    dist = float(np.linalg.norm(v))
    if not dist > 1e-6:
        return False
    u = v / dist
    w = bin_.xy - cam
    along = float(w @ u)                                    # how far along the line of sight the bin is
    radius = BIN_HALF_DEPTH + margin
    if np.linalg.norm(w - along * u) > radius or dist < along - radius:
        return False                                        # the line misses the bin, or stops in front of it
    top = bin_.top_z + 0.10
    far = (along + radius) * height / (height - top) if height > top + 0.05 else np.inf
    return dist <= far                                      # beyond `far` the camera sees the floor over the bin


def merge_bins(bins):
    """Best bin sighting (most points), averaged with the others that agree with it."""
    if not bins:
        return None
    best = max(bins, key=lambda b: b.n)
    agree = [b for b in bins if np.linalg.norm(b.xy - best.xy) < 0.4]
    w = np.array([b.n for b in agree], float)
    return Bin(np.average([b.xy for b in agree], axis=0, weights=w),
               float(np.average([b.top_z for b in agree], weights=w)), int(w.sum()))


def scan(robot, show, verbose=False, known_bin=None, stop_early=None):
    """Spin a full turn, looking far and near at each heading. -> (list of Trash, Bin or None).
    Sightings that lie on the bin (this scan's, else known_bin) are dropped. stop_early(trash so far),
    asked after each heading, ends the spin there when it returns True."""
    steps = round(360 / SCAN_STEP_DEG)
    tilts = list(SCAN_TILTS)
    dets, bins = [], []

    def so_far():
        """(sightings that aren't on the bin, the bin as seen in this scan or None)."""
        seen = merge_bins(bins)
        b = seen if seen is not None else known_bin
        return (dets if b is None else [d for d in dets if not on_bin(d, b)]), seen

    for i in range(steps):
        for tilt in tilts:
            robot.move_head(0.0, tilt)
            ds, b = look_all(robot, show, verbose)
            here = robot.pose()[:2]
            dets += [d for d in ds if np.linalg.norm(d.xy - here) < MAX_RANGE]
            if b is not None:
                bins.append(b)
        tilts.reverse()                         # far, near / near, far: less head travel
        if stop_early is not None and i < steps - 1 and stop_early(cluster(so_far()[0])):
            print(f"  (something to pick up after {i + 1} of {steps} headings: not finishing the spin)")
            break
        if i < steps - 1:
            robot.turn_by(math.radians(SCAN_STEP_DEG))
    robot.move_head(0.0, HEAD_TILT)
    kept, seen = so_far()
    if len(kept) < len(dets):
        print(f"  ({len(dets) - len(kept)} sighting(s) on the bin itself left out)")
    return cluster(kept), seen


def save_map(robot, trash, bin_, show, path="captures/lidar_map.png"):
    """Write (and show) the lidar map with the bin and the trash from the last scan marked on it."""
    if robot.lidar_map is None:
        return
    marks = [(t.xy, (0, 0, 255), t.cls) for t in trash]
    if bin_ is not None:
        marks.append((bin_.xy, (255, 128, 0), "bin"))
    robot.lidar_map.save(path, robot.pose(), marks)
    if show:
        cv2.imshow("lidar map", robot.lidar_map.crop(robot.lidar_map.image(robot.pose(), marks)))
        cv2.waitKey(1)


# --- deciding -------------------------------------------------------------------------------------

def pickable(trash, bin_, failed):
    """The trash worth going for: not in the bin, and not at a spot we've failed at twice."""
    def failures(xy):
        return sum(np.linalg.norm(f - xy) < 0.3 for f in failed)

    return [t for t in trash if failures(t.xy) < 2
            and (bin_ is None or np.linalg.norm(t.xy - bin_.xy) > BIN_EXCLUDE)]


def choose(trash, bin_, robot, failed):
    """Nearest to the robot first (or farthest from the bin: PICK_ORDER), among the trash seen MIN_LOOKS
    times or more if there is any; skip what's in the bin and spots we've failed at twice."""
    cands = pickable(trash, bin_, failed)
    if not cands:
        return None
    cands = [t for t in cands if t.n >= MIN_LOOKS] or cands     # one-look sightings only as a last resort
    if bin_ is None or PICK_ORDER == "nearest":
        here = robot.pose()[:2]
        return min(cands, key=lambda t: np.linalg.norm(t.xy - here))
    return max(cands, key=lambda t: np.linalg.norm(t.xy - bin_.xy))


# --- doing ----------------------------------------------------------------------------------------

def deliver(robot, show, bin_, avoid=()):
    """Drive to the bin (round the (xy, radius) things in `avoid`), park with it on the arm side, drop,
    back away. Returns the updated Bin."""
    latest = {"bin": bin_}

    def relook(xy):
        _, b = look_all(robot, show)
        if b is not None and np.linalg.norm(b.xy - xy) < 0.6:
            latest["bin"] = b
            return b.xy
        return xy

    print(f"To the bin at ({bin_.xy[0]:+.2f}, {bin_.xy[1]:+.2f})")
    go_to(robot, bin_.xy, avoid)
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
        # Stop a spin early only once the bin is known: until then the full turn is what finds it, and
        # what tells the marker sheets from trash.
        early = None
        if SCAN_EARLY_STOP and bin_ is not None:
            early = lambda so_far, b=bin_: any(t.n >= MIN_LOOKS for t in pickable(so_far, b, failed))
        trash, seen = scan(robot, show, known_bin=bin_, stop_early=early)
        if seen is not None:
            bin_ = seen
            print(f"  bin at ({bin_.xy[0]:+.2f}, {bin_.xy[1]:+.2f}), top {bin_.top_z:.2f} m")
        for t in trash:
            print(f"  {t.cls} at ({t.xy[0]:+.2f}, {t.xy[1]:+.2f}) ({t.n} looks)")
        save_map(robot, trash, bin_, show)
        target = choose(trash, bin_, robot, failed)
        if target is None:
            print("  nothing to pick up; scanning again")
            time.sleep(2.0)
            continue

        print(f"-> {target.cls} at ({target.xy[0]:+.2f}, {target.xy[1]:+.2f})"
              + ("" if target.n >= MIN_LOOKS else f" (seen only {target.n} time(s), but nothing better)"))
        others = [(t.xy, AVOID_TRASH) for t in trash if t is not target]    # don't drive through the rest
        try:
            go_to(robot, target.xy, others + ([] if bin_ is None else [(bin_.xy, AVOID_BIN)]))
            xy = park_beside(robot, show, target.cls, target.xy)
        except lidar.Blocked as e:
            print(f"  lidar: the way to it is blocked ({e}); back to scanning")
            failed.append(target.xy)
            continue
        try:
            held = grasp(robot, target.cls, xy)
        except lidar.Blocked as e:
            print(f"  lidar: blocked while lining up the grasp ({e})")
            held = False
        if not held:
            print("  grasp failed; back to scanning")
            failed.append(xy)
            continue

        for _ in range(3):                      # holding it: find the bin if we haven't yet
            if bin_ is not None:
                break
            print("Looking for the bin...")
            _, bin_ = scan(robot, show)
        if bin_ is None:
            print("Can't find the bin (check what capture.py sees of it). Stopping, still holding it.")
            return
        for attempt in range(3):
            try:
                bin_ = deliver(robot, show, bin_, others)
                break
            except lidar.Blocked as e:
                print(f"  lidar: the way to the bin is blocked ({e}); trying again")
        else:
            print("Can't get to the bin past what's in the way. Stopping, still holding it.")
            return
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
