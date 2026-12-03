"""The detour planner (approach.route): pure geometry, no robot or sim."""
import numpy as np

from trash_robot.approach import route, stop_point
from trash_robot.config import AVOID_TRASH, REFINE_AT


def clearance(points, c):
    """Smallest distance from point c to the polyline through `points`."""
    best = np.inf
    for a, b in zip(points[:-1], points[1:]):
        ab = b - a
        t = np.clip((c - a) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(a + t * ab - c)))
    return best


def path(start, goal, avoid):
    return [np.asarray(start, float)] + route(start, goal, avoid)


def test_straight_when_nothing_is_in_the_way():
    legs = route((0, 0), (3, 0), [((1.5, 1.0), AVOID_TRASH)])
    assert len(legs) == 1 and np.allclose(legs[0], (3, 0))


def test_goes_round_something_on_the_line():
    thing = np.array([1.5, 0.05])
    pts = path((0, 0), (3, 0), [(thing, AVOID_TRASH)])
    assert len(pts) == 3                                # one waypoint
    assert pts[1][1] < 0                                # passes on the side the line already favoured
    assert clearance(pts, thing) >= AVOID_TRASH
    assert np.allclose(pts[-1], (3, 0))


def test_the_bottle_the_sim_run_knocked_over():
    """Orange to bin with the bottle in the way: what happened in the first sim patrol. The usual
    stopping point, 1 m short of the bin on the straight line, is itself on top of the bottle."""
    bottle, start, bin_ = np.array([1.2, 0.6]), np.array([1.8, -0.35]), np.array([0.5, 1.6])
    avoid = [(bottle, AVOID_TRASH)]
    straight_stop = stop_point(start, bin_, REFINE_AT, [])
    assert np.linalg.norm(straight_stop - bottle) < AVOID_TRASH         # the old stopping point is blocked
    assert clearance([start, straight_stop], bottle) < 0.17             # and the old drive hits the bottle
    stop = stop_point(start, bin_, REFINE_AT, avoid)
    assert abs(np.linalg.norm(stop - bin_) - REFINE_AT) < 1e-9          # still 1 m from the bin
    assert clearance(path(start, stop, avoid), bottle) >= AVOID_TRASH


def test_stop_point_stays_put_when_clear():
    assert np.allclose(stop_point((0, 0), (3, 0), 1.0, [((1.0, 1.0), AVOID_TRASH)]), (2, 0))


def test_ignores_what_it_cannot_route_round():
    at_goal, at_start = ((2.9, 0.1), AVOID_TRASH), ((0.1, 0.1), AVOID_TRASH)
    assert len(route((0, 0), (3, 0), [at_goal, at_start])) == 1


def test_random_layouts_keep_their_distance():
    rng = np.random.default_rng(0)
    for _ in range(500):
        start, goal = rng.uniform(-3, 3, 2), rng.uniform(-3, 3, 2)
        things = [(rng.uniform(-3, 3, 2), AVOID_TRASH) for _ in range(4)]
        # only things a route could go round: clear of both ends, and of each other
        things = [(c, r) for c, r in things if min(np.linalg.norm(c - start), np.linalg.norm(c - goal)) > 3 * r]
        if any(np.linalg.norm(a[0] - b[0]) < 1.2 for i, a in enumerate(things) for b in things[i + 1:]):
            continue
        pts = path(start, goal, things)
        assert np.allclose(pts[-1], goal)
        assert len(pts) <= 2 + 2 * len(things)
        for c, r in things:
            assert clearance(pts, c) >= 0.9 * r, (start, goal, c, clearance(pts, c))
