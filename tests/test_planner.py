"""Path planning on the lidar map (planner.py), and go_to driving the fake robot through it."""
import numpy as np
import pytest

from test_lidar import FakeBot, box_walls, fake_clock, make   # noqa: F401  (fake_clock: autouse fixture)
from trash_robot import approach, lidar, planner
from trash_robot.config import PLAN_ROBOT_RADIUS, REFINE_AT


def grid_with(*segments):
    """An OccupancyGrid with these wall segments marked occupied (no lidar involved)."""
    g = lidar.OccupancyGrid()
    for p, q in segments:
        n = int(np.linalg.norm(np.subtract(q, p)) / (g.res / 2)) + 1
        pts = np.linspace(p, q, n)
        r, c = g.cell(pts)
        g.logodds[r, c] = 4.0
    return g


def wall_distance(pt, segments):
    def seg(p, q):
        p, q = np.asarray(p, float), np.asarray(q, float)
        t = np.clip((pt - p) @ (q - p) / ((q - p) @ (q - p)), 0, 1)
        return np.linalg.norm(pt - (p + t * (q - p)))
    return min(seg(p, q) for p, q in segments)


def path_clearance(start, legs, segments, step=0.02):
    pts = [np.asarray(start, float)] + [np.asarray(p, float) for p in legs]
    worst = np.inf
    for a, b in zip(pts, pts[1:]):
        for k in np.linspace(0, 1, max(int(np.linalg.norm(b - a) / step), 1) + 1):
            worst = min(worst, wall_distance(a + k * (b - a), segments))
    return worst


WALL_WITH_GAP = [((1.0, -3.0), (1.0, 0.8)), ((1.0, 1.8), (1.0, 3.0))]     # a 1 m gap at y 0.8..1.8


def test_straight_when_the_way_is_clear():
    assert np.allclose(planner.plan(grid_with(), (0, 0), (2.5, 0.5)), [[2.5, 0.5]])


def test_goes_through_the_gap_in_a_wall():
    legs = planner.plan(grid_with(*WALL_WITH_GAP), (0, 0), (2, 0))
    assert legs is not None and len(legs) >= 2
    assert np.allclose(legs[-1], (2, 0))
    assert path_clearance((0, 0), legs, WALL_WITH_GAP) >= PLAN_ROBOT_RADIUS - 0.05


def test_a_gap_too_narrow_for_the_robot_is_not_used():
    walls = [((1.0, -3.0), (1.0, 0.0)), ((1.0, 0.5), (1.0, 3.0))]          # 0.5 m: the base needs ~0.75
    assert planner.plan(grid_with(*walls), (0, 0), (2, 0)) is None


def test_keeps_a_margin_when_there_is_room():
    post = [((1.0, -0.1), (1.0, 0.1))]                                   # a post right on the straight line
    legs = planner.plan(grid_with(*post), (0, 0), (2.5, 0))
    assert path_clearance((0, 0), legs, post) >= PLAN_ROBOT_RADIUS + 0.15  # not just scraping past


def test_goes_round_low_trash_it_was_told_about():
    can = ((1.2, 0.0), 0.30)                                             # (xy, radius) like patrol's avoid list
    legs = planner.plan(grid_with(), (0, 0), (2.5, 0), avoid=[can])
    pts = [np.zeros(2)] + list(legs)
    d = min(np.linalg.norm(a + k * (b - a) - can[0]) for a, b in zip(pts, pts[1:]) for k in np.linspace(0, 1, 50))
    assert d >= can[1] - 0.03


def test_a_goal_against_a_wall_moves_to_the_nearest_free_spot():
    wall = [((2.0, -2.0), (2.0, 2.0))]
    legs = planner.plan(grid_with(*wall), (0, 0), (1.9, 0))
    assert legs is not None
    assert wall_distance(np.asarray(legs[-1]), wall) >= PLAN_ROBOT_RADIUS - 0.05
    assert np.linalg.norm(legs[-1] - np.array([1.9, 0])) <= 0.5


def test_can_leave_when_parked_close_to_something():
    bin_walls = box_walls(0.45, 0.85, -0.2, 0.2)                         # parked 0.45 m from the bin's wall
    legs = planner.plan(grid_with(*bin_walls), (0, 0), (-1.5, 1.0))
    assert legs is not None and np.allclose(legs[-1], (-1.5, 1.0))


def test_go_to_finds_its_way_through_a_wall_it_discovers(fake_clock):
    # Target behind a wall with a gap off to one side. The lidar sees the wall from the start, so the
    # plan goes through the gap; no safety stop needed.
    room = box_walls(-1.5, 4.5, -3, 3)
    bot = make(fake_clock, room + WALL_WITH_GAP)
    target = np.array([3.0, 0.0])
    approach.go_to(bot, target)
    assert abs(np.linalg.norm(target - bot.pose()[:2]) - REFINE_AT) < 0.1
    assert bot.x > 1.3                                                  # it's on the far side of the wall


def test_go_to_replans_when_something_appears(fake_clock):
    # A box nobody has seen yet drops into the path after the robot sets off: the safety stop halts
    # it, the box goes into the map, and it plans round it.
    bot = make(fake_clock, box_walls(-2, 5, -3, 3))
    box = box_walls(1.2, 1.5, -0.3, 0.3)
    bot.events.append((1.0, lambda b: b.walls.extend(box)))
    target = np.array([3.5, 0.0])
    approach.go_to(bot, target)
    assert abs(np.linalg.norm(target - bot.pose()[:2]) - REFINE_AT) < 0.1


def test_stops_where_the_route_first_comes_within_reach():
    # The route swings round below the target; its second leg passes through the 1 m circle about (3, 0)
    # (neither end is inside it). Stop there, not at the far end of the route.
    target = np.array([3.0, 0.0])
    legs = [np.array([2.0, -2.0]), np.array([4.0, -0.2]), np.array([2.5, 0.0])]
    cut = approach.cut_at((0, 0), legs, target, 1.0)
    assert len(cut) == 2 and np.allclose(cut[0], (2.0, -2.0))
    assert abs(np.linalg.norm(cut[-1] - target) - 1.0) < 1e-6
    d = legs[1] - legs[0]                                                # the cut point is on the second leg
    assert abs(np.cross(d, cut[-1] - legs[0])) < 1e-9 and 0 < (cut[-1] - legs[0]) @ d < d @ d


def test_a_straight_route_is_left_alone():
    assert np.allclose(approach.cut_at((0, 0), [np.array([2.0, 0.0])], np.array([3.0, 0.0]), 1.0), [[2.0, 0.0]])


def test_replans_when_something_hidden_behind_an_obstacle_comes_into_view(fake_clock, capsys):
    # What the sim showed: a box in front hides things behind it, so the first plan runs through them.
    # Coming round the box the lidar sees them, the map check fails, and it plans again before the
    # safety stop ever has to step in.
    box = box_walls(0.6, 0.9, -0.5, 0.5)
    posts = box_walls(1.35, 1.45, 0.6, 0.7) + box_walls(1.35, 1.45, -0.7, -0.6)   # hidden behind the box
    bot = make(fake_clock, box_walls(-2, 5, -3, 3) + box + posts)
    target = np.array([3.0, 0.0])
    approach.go_to(bot, target)
    out = capsys.readouterr().out
    assert "planning again" in out
    assert "lidar: something" not in out                                 # never needed the safety stop
    assert abs(np.linalg.norm(target - bot.pose()[:2]) - REFINE_AT) < 0.1


def test_no_stop_go_jitter_beside_something(fake_clock, capsys):
    # Driving straight at a wall: one stop, not a string of stop / creep / stop.
    bot = make(fake_clock, [((1.0, -2), (1.0, 2))])
    with pytest.raises(lidar.Blocked):
        bot.drive_to((2.0, 0.3))
    assert capsys.readouterr().out.count("lidar: something") == 1
