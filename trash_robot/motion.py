"""Base driving shared by the sim and the real robot.

Subclasses provide: now(), is_running(), pose() -> (x, y, theta), set_base_velocity(v, w), and
optionally lidar_scan() -> (angles, ranges) in the base frame, or None if there's no lidar.

With a lidar, every drive and turn goes through the safety stop (lidar.safe_speed): slow down near
things in the way, stop short of them, wait SAFETY_WAIT for them to move, then give up with
lidar.Blocked. Each scan also goes into self.lidar_map (lidar.OccupancyGrid).
"""
import time

import numpy as np

from trash_robot import lidar
from trash_robot.config import SAFETY_RESUME_MARGIN, SAFETY_STOP_DIST, SAFETY_WAIT


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Driver:
    MAX_V, MAX_W = 0.25, 0.8   # m/s, rad/s
    FACE_TOL = 0.02            # rad
    MAP_EVERY = 0.5            # s: add a scan to the map at most this often
    MAP_MAX_W = 0.3            # rad/s: don't map while turning faster (scan and pose would disagree)
    safety = True              # False: drive blind (e.g. reaching into the bin on purpose)

    lidar_map = None
    path_check = None          # set by go_to while following a plan: () -> True while the rest of the route is clear
    _blocked_since = None
    _last_map = -1e9
    _last_w = 0.0

    def lidar_scan(self):
        """(angles, ranges) in the base frame, or None: no lidar on this backend."""
        return None

    def update_map(self, scan=None):
        scan = scan if scan is not None else self.lidar_scan()
        if scan is None:
            return
        if self.lidar_map is None:
            self.lidar_map = lidar.OccupancyGrid()
        self.lidar_map.update(self.pose(), *scan)
        self._last_map = self.now()

    def _cmd(self, v, w):
        """set_base_velocity through the safety stop (and feed the map).

        Once stopped for something, it only moves again when there's SAFETY_RESUME_MARGIN more room
        than the stop distance: without that it creeps, stops, creeps (steering nudges the thing in and
        out of the corridor). Each time the map is updated, path_check (if set) is asked whether the rest
        of the route is still clear; if not, lidar.PathBlocked so the caller can plan again.
        """
        scan = self.lidar_scan() if self.safety else None
        if scan is not None:
            if self.now() - self._last_map > self.MAP_EVERY and abs(self._last_w) < self.MAP_MAX_W:
                self.update_map(scan)
                if self.path_check is not None and not self.path_check():
                    self.halt()
                    raise lidar.PathBlocked("something new on the map is in the way of the route")
            want = (v, w)
            pts = lidar.points(*scan)
            v, w, gap = lidar.safe_speed(pts, v, w)
            if self._blocked_since is not None and gap <= SAFETY_STOP_DIST + SAFETY_RESUME_MARGIN:
                v, w = 0.0, 0.0                    # still stopped: wait for clearly more room
            if want != (0.0, 0.0) and (v, w) == (0.0, 0.0):
                if self._blocked_since is None:
                    self._blocked_since = self.now()
                    print(f"  lidar: something {gap:.2f} m away in the way; waiting for it to clear")
                elif self.now() - self._blocked_since > SAFETY_WAIT:
                    self._blocked_since = None
                    self.halt()
                    raise lidar.Blocked(f"blocked for {SAFETY_WAIT:.0f} s")
            elif self._blocked_since is not None:
                print("  lidar: clear again")
                self._blocked_since = None
        self._last_w = w
        self.set_base_velocity(float(v), float(w))

    def wait(self, done, timeout):
        t0 = self.now()
        while self.is_running() and self.now() - t0 < timeout:
            if done():
                return True
            time.sleep(0.02)
        return False

    def halt(self):
        self.set_base_velocity(0.0, 0.0)
        self._last_w = 0.0
        t = self.now() + 0.3
        self.wait(lambda: self.now() > t, timeout=1)
        if self.safety:
            self.update_map()              # standing still: the best time to map

    def to_base(self, xy):
        """A world (odometry) point in the robot's base frame: x forward, y left."""
        x, y, th = self.pose()
        c, s = np.cos(th), np.sin(th)
        d = np.asarray(xy, float)[:2] - (x, y)
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])

    def face(self, xy):
        """Turn on the spot to face a point."""
        def heading_error():
            x, y, th = self.pose()
            return wrap(np.arctan2(xy[1] - y, xy[0] - x) - th)

        self._turn(heading_error)

    def turn_by(self, dth):
        """Turn on the spot by dth (rad, + = left/counter-clockwise)."""
        goal = wrap(self.pose()[2] + dth)
        self._turn(lambda: wrap(goal - self.pose()[2]))

    def drive_straight(self, d, tol=0.01):
        """Drive d metres straight forward (or back if d < 0), holding the heading."""
        x0, y0, th0 = self.pose()
        u = np.array([np.cos(th0), np.sin(th0)])

        def step():
            x, y, th = self.pose()
            err = d - u @ (x - x0, y - y0)
            if abs(err) < tol:
                return True
            v = np.sign(err) * np.clip(0.8 * abs(err), 0.03, self.MAX_V)
            self._cmd(float(v), float(np.clip(2.5 * wrap(th0 - th), -self.MAX_W, self.MAX_W)))
            return False

        self.wait(step, timeout=30)
        self.halt()

    def _turn(self, heading_error):
        def step():
            e = heading_error()
            if abs(e) < self.FACE_TOL:
                return True
            w = np.clip(2.0 * e, -self.MAX_W, self.MAX_W)
            self._cmd(0.0, float(np.sign(w) * max(abs(w), 0.1)))
            return False

        self.wait(step, timeout=20)
        self.halt()

    def drive_to(self, xy, tol=0.02):
        """Face a point, then drive to it, steering as it goes."""
        xy = np.asarray(xy, float)
        self.face(xy)

        def step():
            x, y, th = self.pose()
            d = xy - (x, y)
            dist = np.hypot(*d)
            if dist < tol:
                return True
            e = wrap(np.arctan2(d[1], d[0]) - th)
            v = max(min(self.MAX_V, 0.8 * dist) * np.cos(e), 0.04)   # slow down near the goal
            self._cmd(float(v), float(np.clip(2.5 * e, -self.MAX_W, self.MAX_W)))
            return False

        self.wait(step, timeout=60)
        self.halt()
