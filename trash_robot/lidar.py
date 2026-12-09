"""Base lidar: an obstacle map, and a safety stop for driving.

The lidar (RPLidar on the base, 16.6 cm up) sees one horizontal slice: walls, furniture legs, the bin,
people's feet. Most trash is lower than that (the block, orange, can, a lying bottle), so this is for
not hitting things, not for finding trash.

A scan is (angles, ranges): angles in the robot's base frame (rad; 0 = straight ahead, + = to the
left), ranges in m, with 0 / negative / NaN for "no return".

    python3 -m trash_robot.lidar              # sim: print what the lidar sees, save a map picture
    python3 -m trash_robot.lidar --real       # same on the robot: put a hand in front, check the angle
"""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from trash_robot.config import (LIDAR_MAX_RANGE, LIDAR_MIN_RANGE, MAP_RESOLUTION, MAP_SIZE, SAFETY_LOOKAHEAD,
                                SAFETY_SIDE_MARGIN, SAFETY_SLOW_DIST, SAFETY_STOP_DIST, SAFETY_TURN_LOOKAHEAD_DEG)

LIDAR_XY = np.array([0.004, 0.0])     # lidar position in the base frame (URDF joint_laser)

# The base's outline in its own frame (x forward, y left), measured from the robot model: the base
# reaches 30 cm behind the drive-wheel axis and 8 cm in front of it.
FOOT_X = (-0.30, 0.09)
FOOT_Y = (-0.19, 0.22)

# Where the arm and gripper can hang, low, on the robot's right (the arm reaches out to -y). Lidar
# returns there are the robot itself, not obstacles. Only matters when turning: it's beside the
# base, never in front of or behind it.
ARM_ZONE_X = (-0.22, 0.07)
ARM_ZONE_Y = (-1.00, -0.15)


def in_box(p, xs, ys, pad=0.0):
    return (p[:, 0] > xs[0] - pad) & (p[:, 0] < xs[1] + pad) & (p[:, 1] > ys[0] - pad) & (p[:, 1] < ys[1] + pad)


def points(angles, ranges):
    """Lidar returns as (k, 2) points in the base frame, without the robot's own body and arm."""
    angles, ranges = np.asarray(angles, float), np.asarray(ranges, float)
    ok = np.isfinite(ranges) & (ranges > LIDAR_MIN_RANGE) & (ranges < LIDAR_MAX_RANGE)
    p = LIDAR_XY + np.stack([ranges[ok] * np.cos(angles[ok]), ranges[ok] * np.sin(angles[ok])], axis=1)
    mine = in_box(p, FOOT_X, FOOT_Y, pad=0.02) | in_box(p, ARM_ZONE_X, ARM_ZONE_Y)
    return p[~mine]


# --- safety stop ----------------------------------------------------------------------------------

def clearance(pts, v, w):
    """Free distance (m) in the direction the base is about to move, or inf.

    Driving forward / back: the gap to the nearest point in the base-wide corridor ahead / behind.
    Turning on the spot: 0 if the base's outline (plus SAFETY_STOP_DIST) would touch a point within the
    next SAFETY_TURN_LOOKAHEAD_DEG of the turn, else inf. (The base is long behind the wheels, so its
    back corners swing wide; what's in front is only at risk once they swing round to it.)
    """
    if len(pts) == 0 or (v == 0 and w == 0):
        return math.inf
    if v != 0:
        x, y = pts[:, 0], pts[:, 1]
        lane = (y > FOOT_Y[0] - SAFETY_SIDE_MARGIN) & (y < FOOT_Y[1] + SAFETY_SIDE_MARGIN)
        gap = (x - FOOT_X[1]) if v > 0 else (FOOT_X[0] - x)
        gap = gap[lane & (gap > -0.01) & (gap < SAFETY_LOOKAHEAD)]
        return float(gap.min()) if len(gap) else math.inf
    for a in np.radians(np.arange(5, SAFETY_TURN_LOOKAHEAD_DEG + 1, 5)) * np.sign(w):
        c, s = math.cos(a), math.sin(a)
        q = pts @ np.array([[c, s], [-s, c]]).T          # the points as seen from the base after turning by a
        if in_box(q, FOOT_X, FOOT_Y, pad=SAFETY_STOP_DIST).any():
            return 0.0
    return math.inf


def safe_speed(pts, v, w):
    """(v, w) limited by what's in the way: unchanged when clear, slowed within SAFETY_SLOW_DIST,
    zero within SAFETY_STOP_DIST. Returns (v, w, clearance)."""
    gap = clearance(pts, v, w)
    if gap <= SAFETY_STOP_DIST:
        return 0.0, 0.0, gap
    if gap < SAFETY_SLOW_DIST:
        k = max((gap - SAFETY_STOP_DIST) / (SAFETY_SLOW_DIST - SAFETY_STOP_DIST), 0.25)
        return v * k, w * k, gap
    return v, w, gap


class Blocked(RuntimeError):
    """Something stayed in the way of a drive; the robot has stopped short of it."""


class PathBlocked(Blocked):
    """The map now shows something on the rest of the planned route (it wasn't seen when planning)."""


# --- map ------------------------------------------------------------------------------------------

class OccupancyGrid:
    """A floor map (odometry frame, centred on where the robot started) of what the lidar has seen.

    Each cell keeps log-odds of being occupied: a return in a cell makes it more likely blocked, a beam
    passing through makes it more likely free. So people who walk past fade out again.
    """
    HIT, MISS, CLAMP = 0.85, -0.4, 4.0

    def __init__(self, size=MAP_SIZE, resolution=MAP_RESOLUTION):
        self.res = resolution
        self.n = int(round(size / resolution))
        self.origin = np.array([-size / 2, -size / 2])      # world xy of cell (0, 0)'s corner
        self.logodds = np.zeros((self.n, self.n), np.float32)

    def cell(self, xy):
        """(row, col) index arrays for world points (row = y, col = x); -1 outside the map."""
        ij = np.floor((np.atleast_2d(xy) - self.origin) / self.res).astype(int)
        inside = np.all((ij >= 0) & (ij < self.n), axis=1)
        ij[~inside] = -1
        return ij[:, 1], ij[:, 0]

    def update(self, pose, angles, ranges):
        """Add one scan taken at base pose (x, y, theta)."""
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        R = np.array([[c, -s], [s, c]])
        start = R @ LIDAR_XY + (x, y)
        hits = points(angles, ranges) @ R.T + (x, y)

        # Beams with no return: clear along them up to LIDAR_MAX_RANGE (the space is empty that far).
        angles, ranges = np.asarray(angles, float), np.asarray(ranges, float)
        empty = ~(np.isfinite(ranges) & (ranges > LIDAR_MIN_RANGE))
        far = np.stack([np.cos(angles[empty] + th), np.sin(angles[empty] + th)], axis=1) * LIDAR_MAX_RANGE + start

        # Free cells: sample each beam every half cell, stopping a cell short of its end.
        for ends, stop_short in ((hits, self.res), (far, 0.0)):
            for e in ends:
                d = np.linalg.norm(e - start)
                k = np.arange(0, max(d - stop_short, 0), self.res / 2) / max(d, 1e-9)
                r, cc = self.cell(start + np.outer(k, e - start))
                ok = r >= 0
                self.logodds[r[ok], cc[ok]] += self.MISS
        r, cc = self.cell(hits)
        ok = r >= 0
        np.add.at(self.logodds, (r[ok], cc[ok]), self.HIT - self.MISS)   # undo any miss from a crossing beam
        np.clip(self.logodds, -self.CLAMP, self.CLAMP, out=self.logodds)

    def occupied(self, xy, threshold=1.0):
        r, c = self.cell(xy)
        out = np.zeros(len(r), bool)
        ok = r >= 0
        out[ok] = self.logodds[r[ok], c[ok]] > threshold
        return out

    def image(self, pose=None, marks=(), scale=4):
        """A picture of the map: white = free, black = occupied, grey = unknown; +x right, +y up."""
        p = 1 / (1 + np.exp(-self.logodds))                      # probability occupied
        img = (255 * (1 - p)).astype(np.uint8)
        img = cv2.cvtColor(np.flipud(img), cv2.COLOR_GRAY2BGR)  # row 0 = largest y
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

        def px(xy):
            c = (np.asarray(xy[:2]) - self.origin) / self.res * scale
            return int(c[0]), int(self.n * scale - c[1])

        for xy, colour, label in marks:
            cv2.circle(img, px(xy), 4, colour, -1)
            if label:
                cv2.putText(img, label, px(np.asarray(xy[:2]) + (0.08, 0.08)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)
        if pose is not None:
            x, y, th = pose
            cv2.circle(img, px((x, y)), 6, (0, 160, 0), 2)
            cv2.line(img, px((x, y)), px((x + 0.25 * math.cos(th), y + 0.25 * math.sin(th))), (0, 160, 0), 2)
        return img

    def crop(self, img, scale=4, pad=1.0):
        """Trim an image() to the part of the map that's been seen, plus `pad` metres."""
        seen = np.flipud(np.abs(self.logodds) > 0.1)
        rows, cols = np.nonzero(seen)
        if len(rows) == 0:
            return img
        p = int(pad / self.res)
        r0, r1 = max(rows.min() - p, 0), min(rows.max() + p, self.n)
        c0, c1 = max(cols.min() - p, 0), min(cols.max() + p, self.n)
        return img[r0 * scale:r1 * scale, c0 * scale:c1 * scale]

    def save(self, path, pose=None, marks=()):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), self.crop(self.image(pose, marks)))


# --- quick check ----------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="the real robot's lidar instead of the sim's")
    ap.add_argument("--out", default="captures/lidar_map.png")
    args = ap.parse_args()
    if args.real:
        from trash_robot.real_robot import RealRobot as Robot
    else:
        from trash_robot.robot import Robot
    robot = Robot(headless=True)
    try:
        robot.start()
        grid = OccupancyGrid()
        for _ in range(int(round(360 / 45))):                  # spin once, mapping as it goes
            scan = robot.lidar_scan()
            if scan is None:
                raise SystemExit("No lidar on this backend (see RealRobot.lidar_scan).")
            grid.update(robot.pose(), *scan)
            robot.turn_by(math.radians(45))
        pts = points(*robot.lidar_scan())
        bearing = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))      # 0 = ahead, 90 = left
        dist = np.hypot(*(pts - LIDAR_XY).T)
        for name, centre in {"ahead": 0, "left": 90, "behind": 180, "right": -90}.items():
            sel = np.abs((bearing - centre + 180) % 360 - 180) < 20
            print(f"  nearest {name:6s}: " + (f"{dist[sel].min():.2f} m" if sel.any() else "nothing"))
        grid.save(args.out, robot.pose())
        print(f"Map saved to {args.out}")
    finally:
        robot.stop()


if __name__ == "__main__":
    main()
