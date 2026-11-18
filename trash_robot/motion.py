"""Base driving shared by the sim and the real robot.

Subclasses provide: now(), is_running(), pose() -> (x, y, theta), set_base_velocity(v, w).
"""
import time

import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Driver:
    MAX_V, MAX_W = 0.25, 0.8   # m/s, rad/s
    FACE_TOL = 0.02            # rad

    def wait(self, done, timeout):
        t0 = self.now()
        while self.is_running() and self.now() - t0 < timeout:
            if done():
                return True
            time.sleep(0.02)
        return False

    def halt(self):
        self.set_base_velocity(0.0, 0.0)
        t = self.now() + 0.3
        self.wait(lambda: self.now() > t, timeout=1)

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
            self.set_base_velocity(float(v), float(np.clip(2.5 * wrap(th0 - th), -self.MAX_W, self.MAX_W)))
            return False

        self.wait(step, timeout=30)
        self.halt()

    def _turn(self, heading_error):
        def step():
            e = heading_error()
            if abs(e) < self.FACE_TOL:
                return True
            w = np.clip(2.0 * e, -self.MAX_W, self.MAX_W)
            self.set_base_velocity(0.0, float(np.sign(w) * max(abs(w), 0.1)))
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
            self.set_base_velocity(float(v), float(np.clip(2.5 * e, -self.MAX_W, self.MAX_W)))
            return False

        self.wait(step, timeout=60)
        self.halt()
