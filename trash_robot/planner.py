"""Path planning on the lidar map: A* on the grid, kept away from obstacles, then straightened.

1. Blocked: within PLAN_ROBOT_RADIUS of anything the lidar map marks occupied (so the robot can be
   planned as a point; the radius covers the base's far corners, since it turns on the spot), or
   inside one of the `avoid` circles (things the lidar can't see: low trash the camera found, and
   the bin's keep-out zone). Cells the map hasn't seen count as free; the safety stop covers them.
2. Cost: each step costs its length, more when close to something (within PLAN_CLEAR_MARGIN), so
   paths keep a margin where there's room but can still squeeze through a gap or end beside a thing.
3. A* (8 neighbours) over a window around the start and the goal.
4. Straighten: skip waypoints wherever a straight line to a later one is clear and doesn't get
   closer to things than the path already was. What's left is a few straight legs for drive_to.
"""
import heapq
import math

import cv2
import numpy as np

from trash_robot.config import (PLAN_CLEAR_MARGIN, PLAN_CLEAR_WEIGHT, PLAN_GOAL_SNAP, PLAN_ROBOT_RADIUS,
                                PLAN_WINDOW_PAD)

OCCUPIED = 1.0          # log-odds above this counts as an obstacle (p > 0.73), as OccupancyGrid.occupied


class Window:
    """The part of the map around start and goal that A* searches: clearance per cell, in metres
    (negative = blocked), plus conversions between world xy and window (row, col)."""

    def __init__(self, grid, start, goal, avoid, pad=PLAN_WINDOW_PAD):
        lo = np.minimum(start, goal) - pad
        hi = np.maximum(start, goal) + pad
        (r0, c0), (r1, c1) = [np.floor((p - grid.origin) / grid.res).astype(int)[::-1] for p in (lo, hi)]
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1, grid.n - 1), min(c1, grid.n - 1)
        self.r0, self.c0, self.res, self.origin = r0, c0, grid.res, grid.origin

        free = (grid.logodds[r0:r1 + 1, c0:c1 + 1] <= OCCUPIED).astype(np.uint8)
        if free.all():
            to_obstacle = np.full(free.shape, np.inf)
        else:
            to_obstacle = cv2.distanceTransform(free, cv2.DIST_L2, 5).astype(float) * self.res
        clear = to_obstacle - PLAN_ROBOT_RADIUS
        rows, cols = np.mgrid[0:free.shape[0], 0:free.shape[1]]
        xs = self.origin[0] + (c0 + cols + 0.5) * self.res
        ys = self.origin[1] + (r0 + rows + 0.5) * self.res
        for xy, radius in avoid:
            clear = np.minimum(clear, np.hypot(xs - xy[0], ys - xy[1]) - radius)
        self.clear = clear

    def rc(self, xy):
        c, r = np.floor((np.asarray(xy, float) - self.origin) / self.res).astype(int)
        return r - self.r0, c - self.c0

    def xy(self, r, c):
        return self.origin + (np.array([c + self.c0, r + self.r0]) + 0.5) * self.res

    def inside(self, r, c):
        return 0 <= r < self.clear.shape[0] and 0 <= c < self.clear.shape[1]

    def clearance(self, xy):
        r, c = self.rc(xy)
        return self.clear[r, c] if self.inside(r, c) else -1.0

    def segment_clearance(self, a, b):
        """Smallest clearance along the straight line a -> b (sampled every half cell)."""
        n = max(int(np.linalg.norm(b - a) / (self.res / 2)), 1)
        return min(self.clearance(a + (b - a) * k / n) for k in range(n + 1))


def _snap(win, xy, radius=PLAN_GOAL_SNAP):
    """xy if it's free, else the nearest free cell within radius (None if there isn't one)."""
    if win.clearance(xy) >= 0:
        return np.asarray(xy, float)
    r0, c0 = win.rc(xy)
    k = int(math.ceil(radius / win.res))
    best = None
    for r in range(r0 - k, r0 + k + 1):
        for c in range(c0 - k, c0 + k + 1):
            if win.inside(r, c) and win.clear[r, c] >= 0:
                d = math.hypot(r - r0, c - c0)
                if d * win.res <= radius and (best is None or d < best[0]):
                    best = (d, win.xy(r, c))
    return None if best is None else best[1]


def _astar(win, start_rc, goal_rc, start_free):
    """Cheapest 8-neighbour path of window cells, or None. Cells within start_free of the start count
    as free (the robot is standing there, so they can't really be blocked; it may be parked close to
    something)."""
    h, w = win.clear.shape
    sr, sc = start_rc
    near_start = np.hypot(*np.mgrid[0:h, 0:w] - np.array(start_rc)[:, None, None]) * win.res <= start_free
    passable = (win.clear >= 0) | near_start
    # Step cost multiplier: 1 in the open, up to 1 + PLAN_CLEAR_WEIGHT right next to something.
    penalty = 1.0 + PLAN_CLEAR_WEIGHT * np.clip(1.0 - np.maximum(win.clear, 0) / PLAN_CLEAR_MARGIN, 0, 1)

    steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
             (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]
    gr, gc = goal_rc
    best = np.full((h, w), np.inf)
    came = {}
    best[sr, sc] = 0.0
    todo = [(math.hypot(gr - sr, gc - sc), 0.0, sr, sc)]
    while todo:
        _, g, r, c = heapq.heappop(todo)
        if (r, c) == (gr, gc):
            path = [(r, c)]
            while path[-1] in came:
                path.append(came[path[-1]])
            return path[::-1]
        if g > best[r, c]:
            continue
        for dr, dc, length in steps:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w) or not passable[nr, nc]:
                continue
            ng = g + length * 0.5 * (penalty[r, c] + penalty[nr, nc])
            if ng < best[nr, nc]:
                best[nr, nc] = ng
                came[(nr, nc)] = (r, c)
                heapq.heappush(todo, (ng + math.hypot(gr - nr, gc - nc), ng, nr, nc))
    return None


def _straighten(win, pts):
    """Fewest legs: from each kept point, jump to the farthest later point whose straight line keeps at
    least the clearance the path itself had over that stretch (capped at PLAN_CLEAR_MARGIN)."""
    out = [pts[0]]
    i = 0
    while i < len(pts) - 1:
        for j in range(len(pts) - 1, i, -1):
            need = min(PLAN_CLEAR_MARGIN, min(win.clearance(p) for p in pts[i:j + 1]))
            if j == i + 1 or win.segment_clearance(pts[i], pts[j]) >= need - win.res / 2:
                break
        out.append(pts[j])
        i = j
    return out


def plan(grid, start, goal, avoid=()):
    """Waypoints (world xy) from start to goal round what the lidar map and `avoid` block; the last one
    is the goal (moved to the nearest free spot within PLAN_GOAL_SNAP if it's blocked). None if there's
    no way there inside the search window."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    win = Window(grid, start, goal, avoid)
    goal = _snap(win, goal)
    if goal is None or not win.inside(*win.rc(start)):
        return None
    if win.segment_clearance(start, goal) >= min(PLAN_CLEAR_MARGIN, win.clearance(start), win.clearance(goal)) \
            and win.segment_clearance(start, goal) >= 0:
        return [goal]                                   # straight there is fine
    cells = _astar(win, win.rc(start), win.rc(goal), start_free=PLAN_ROBOT_RADIUS)
    if cells is None:
        return None
    pts = [start] + [win.xy(r, c) for r, c in cells[1:-1]] + [goal]
    return _straighten(win, pts)[1:]


def route_clear(grid, here, legs, avoid=()):
    """True if the route here -> legs[0] -> ... still keeps clear of what the map now shows (and `avoid`).
    The stretch within PLAN_ROBOT_RADIUS of `here` doesn't count: that's where the robot already is."""
    pts = [np.asarray(here, float)] + [np.asarray(p, float) for p in legs]
    lo, hi = np.min(pts, axis=0), np.max(pts, axis=0)
    win = Window(grid, lo, hi, avoid, pad=PLAN_ROBOT_RADIUS + PLAN_CLEAR_MARGIN)
    for a, b in zip(pts, pts[1:]):
        n = max(int(np.linalg.norm(b - a) / (win.res / 2)), 1)
        for k in range(n + 1):
            p = a + (b - a) * k / n
            if np.linalg.norm(p - pts[0]) > PLAN_ROBOT_RADIUS and win.clearance(p) < 0:
                return False
    return True
