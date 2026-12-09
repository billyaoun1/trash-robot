"""Lidar safety stop and map, on a fake robot: simple wheelchair motion and a ray-cast lidar against
wall segments. Fast and exact, no simulator. (The sim check is `python3 -m trash_robot.lidar`.)"""
import math

import numpy as np
import pytest

from trash_robot import lidar, motion
from trash_robot.config import SAFETY_STOP_DIST, SAFETY_WAIT

ANGLES = np.radians(np.arange(360) - 180.0)


def box_walls(x0, x1, y0, y1):
    return [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]


class FakeBot(motion.Driver):
    """Drives like Stretch (no sideways motion); time only moves when the code waits."""

    def __init__(self, walls, pose=(0.0, 0.0, 0.0)):
        self.walls = list(walls)
        self.x, self.y, self.th = pose
        self.v = self.w = 0.0
        self.t = 0.0
        self.events = []                    # (time, callback): change the world mid-drive

    def now(self):
        return self.t

    def is_running(self):
        return True

    def pose(self):
        return np.array([self.x, self.y, self.th])

    def set_base_velocity(self, v, w):
        self.v, self.w = v, w

    def step(self, dt):
        self.t += dt
        self.x += self.v * math.cos(self.th) * dt
        self.y += self.v * math.sin(self.th) * dt
        self.th = motion.wrap(self.th + self.w * dt)
        for e in [e for e in self.events if e[0] <= self.t]:
            e[1](self)
            self.events.remove(e)

    def lidar_scan(self):
        c, s = math.cos(self.th), math.sin(self.th)
        o = np.array([self.x, self.y]) + np.array([[c, -s], [s, c]]) @ lidar.LIDAR_XY
        if not self.walls:
            return ANGLES, np.full(len(ANGLES), np.nan)
        D = np.stack([np.cos(ANGLES + self.th), np.sin(ANGLES + self.th)], axis=1)[:, None, :]   # (n, 1, 2)
        P = np.array([w[0] for w in self.walls], float)[None]                                   # (1, m, 2)
        E = np.array([w[1] for w in self.walls], float)[None] - P

        def cross(a, b):
            return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

        den = cross(D, E)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = cross(P - o, E) / den          # along the beam
            u = cross(P - o, D) / den          # along the wall
        t = np.where((np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1), t, np.inf)
        r = t.min(axis=1)
        return ANGLES, np.where(np.isfinite(r), r, np.nan)

    def front_gap(self):
        """Distance from the base's front edge to the nearest wall straight ahead."""
        a, r = self.lidar_scan()
        return r[np.argmin(np.abs(a))] + lidar.LIDAR_XY[0] - lidar.FOOT_X[1]


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch):
    """Driver.wait sleeps between steps; on the fake robot that's what moves time and the robot."""
    bots = []
    monkeypatch.setattr(motion.time, "sleep", lambda dt: [b.step(dt) for b in bots])
    return bots


def make(fake_clock, *args, **kw):
    b = FakeBot(*args, **kw)
    fake_clock.append(b)
    return b


# --- points ---------------------------------------------------------------------------------------

def test_own_body_and_arm_are_not_obstacles():
    angles = np.radians([0, 180, -90, -90, 90])
    ranges = np.array([0.05 + 0.02, 0.25, 0.30, 1.5, 1.0])   # front edge, own back, own arm, wall, wall
    p = lidar.points(angles, ranges)
    assert len(p) == 2
    np.testing.assert_allclose(sorted(np.round(p[:, 1], 2)), [-1.5, 1.0])


# --- safety stop ----------------------------------------------------------------------------------

def test_stops_short_of_a_wall_then_gives_up(fake_clock):
    bot = make(fake_clock, [((1.0, -2), (1.0, 2))])
    with pytest.raises(lidar.Blocked):
        bot.drive_to((2.0, 0.0))
    assert SAFETY_STOP_DIST - 0.03 < bot.front_gap() <= SAFETY_STOP_DIST + 0.01
    assert bot.t >= SAFETY_WAIT


def test_drives_normally_when_clear(fake_clock):
    bot = make(fake_clock, box_walls(-3, 3, -3, 3))
    bot.drive_to((1.5, 0.8))
    assert np.hypot(bot.x - 1.5, bot.y - 0.8) < 0.03


def test_waits_for_someone_to_walk_past(fake_clock):
    leg = [((0.6, -0.1), (0.6, 0.1))]
    bot = make(fake_clock, leg)
    bot.events.append((3.0, lambda b: b.walls.clear()))     # they step out of the way after 3 s
    bot.drive_to((1.5, 0.0))
    assert abs(bot.x - 1.5) < 0.03


def test_something_beside_the_path_is_not_in_the_way(fake_clock):
    bot = make(fake_clock, [((0.5, 0.40), (1.5, 0.40))])     # a wall running alongside, 40 cm to the left
    bot.drive_to((1.5, 0.0))
    assert abs(bot.x - 1.5) < 0.03


def test_can_turn_beside_the_bin_where_patrol_parks(fake_clock):
    # Bin centre 0.65 m ahead (BIN_SIDE_DIST); park_beside turns 90 deg left to put it on the arm side.
    bot = make(fake_clock, box_walls(0.45, 0.85, -0.2, 0.2))
    bot.turn_by(np.pi / 2)
    assert abs(motion.wrap(bot.th - np.pi / 2)) < 0.05


def test_turn_is_stopped_before_the_back_corner_hits(fake_clock):
    # A wall 12 cm behind the base's back-right corner: turning right swings that corner into it.
    bot = make(fake_clock, [((-0.42, -0.6), (-0.42, 0.0))])
    with pytest.raises(lidar.Blocked):
        bot.turn_by(-np.pi / 2)
    assert abs(bot.th) < np.radians(30)


def test_safety_off_drives_blind(fake_clock):
    bot = make(fake_clock, [((1.0, -2), (1.0, 2))])
    bot.safety = False
    bot.drive_straight(0.85)
    assert bot.front_gap() < 0.1


# --- map ------------------------------------------------------------------------------------------

def test_map_puts_walls_where_they_are(fake_clock):
    bot = make(fake_clock, box_walls(-2, 3, -1.5, 2.5) + [((1.0, 0.5), (1.4, 0.5))])
    for _ in range(8):
        bot.turn_by(np.pi / 4)                               # halts map at every stop
    bot.drive_to((0.5, 1.0))
    grid = bot.lidar_map
    wall_pts = np.array([(3.0, y) for y in np.linspace(-1, 2, 7)] + [(x, 2.5) for x in np.linspace(-1.5, 2.5, 9)]
                        + [(1.2, 0.5)])
    assert grid.occupied(wall_pts + [0.01, 0.01]).mean() > 0.9
    free_pts = np.array([(0, 0), (1.0, -0.5), (2.0, 1.5), (-1.0, 1.0), (0.5, 0.2)])
    assert not grid.occupied(free_pts).any()
