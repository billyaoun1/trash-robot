"""Which piece of trash the patrol goes for (patrol.choose): no robot or sim needed."""
import numpy as np

from trash_robot import patrol, vision
from trash_robot.patrol import Bin, Trash, choose, on_bin


class Standing:
    """A robot standing at the origin."""
    def pose(self):
        return np.zeros(3)


def trash(x, y, n):
    return Trash("Plastic", np.array([x, y], float), n)


BIN = Bin(np.array([0.0, 1.0]), 0.4, 100)


def test_one_look_sighting_far_away_does_not_win():
    # Seen on the robot on Dec 4: real items got 3-5 looks, and things 3-4 m away just one.
    real, far = trash(1.0, 0.0, 4), trash(4.0, 0.8, 1)
    assert choose([real, far], BIN, Standing(), []) is real
    assert choose([far, real], None, Standing(), []) is real


def test_one_look_sighting_is_still_picked_when_it_is_all_there_is():
    only = trash(2.0, 0.0, 1)
    assert choose([only], BIN, Standing(), []) is only


def test_among_well_seen_trash_the_nearest_to_the_robot_goes_first():
    near, far = trash(0.5, 0.0, 3), trash(2.0, -1.0, 2)
    assert choose([far, near], BIN, Standing(), []) is near


def test_far_from_bin_order_can_be_switched_back_on(monkeypatch):
    monkeypatch.setattr(patrol, "PICK_ORDER", "far_from_bin")
    near, far = trash(0.5, 0.0, 3), trash(2.0, -1.0, 2)
    assert choose([near, far], BIN, Standing(), []) is far


def test_trash_at_the_bin_and_twice_failed_spots_are_skipped():
    in_bin, failed_at, ok = trash(0.1, 1.1, 5), trash(2.0, 0.0, 5), trash(1.0, -0.5, 2)
    assert choose([in_bin, failed_at, ok], BIN, Standing(), [failed_at.xy, failed_at.xy]) is ok


# --- sightings that are really the bin (its marker sheets get boxed as Paper) -----------------------

def seen(x, y, cam=(0.0, 0.0, 1.3)):
    return vision.Detection("Paper", (0, 0, 1, 1), np.array([x, y], float), 0.5, np.array(cam, float))


def on_floor_behind(point, cam=(0.0, 0.0, 1.3)):
    """Where a point in the air (x, y, z) gets placed when it's taken to be on the floor."""
    cam, point = np.array(cam, float), np.array(point, float)
    return cam[:2] + (point[:2] - cam[:2]) * cam[2] / (cam[2] - point[2])


FAR_BIN = Bin(np.array([2.0, 0.0]), 0.60, 100)


def test_marker_sheets_on_the_bin_are_not_trash():
    facing = on_floor_behind((1.8, 0.0, 0.45))              # sheet on the side facing the camera
    slanted = on_floor_behind((2.0, 0.2, 0.45))             # sheet on a side seen almost edge-on
    assert on_bin(seen(*facing), FAR_BIN) and on_bin(seen(*slanted), FAR_BIN)
    from_the_side = on_floor_behind((2.0, -0.2, 0.45), cam=(1.0, -2.0, 1.3))
    assert on_bin(seen(*from_the_side, cam=(1.0, -2.0, 1.3)), FAR_BIN)


def test_trash_near_the_bin_is_still_trash():
    assert not on_bin(seen(1.2, 0.0), FAR_BIN)              # in front of the bin
    assert not on_bin(seen(2.0, 0.6), FAR_BIN)              # beside it
    assert not on_bin(seen(5.5, 0.0), FAR_BIN)              # far behind: seen over the top of the bin
    assert not on_bin(seen(-1.0, 0.0), FAR_BIN)             # the other way entirely
    assert not on_bin(vision.Detection("Paper", (0, 0, 1, 1), np.array([2.6, 0.0])), FAR_BIN)   # camera unknown


# --- ending a scan early ----------------------------------------------------------------------------

class Spinner:
    """A robot that only counts its turns."""
    def __init__(self):
        self.turns = 0

    def move_head(self, pan, tilt):
        pass

    def pose(self):
        return np.zeros(3)

    def turn_by(self, angle):
        self.turns += 1


def looks(monkeypatch, at_heading):
    """Make every look at heading number `at_heading` (0-based) see one piece of trash at (1, 0)."""
    robot = Spinner()
    monkeypatch.setattr(patrol, "look_all", lambda r, show, verbose=False:
                        ([seen(1.0, 0.0)] if r.turns == at_heading else [], None))
    return robot


def test_scan_stops_at_the_heading_that_shows_trash(monkeypatch):
    robot = looks(monkeypatch, at_heading=2)
    found, _ = patrol.scan(robot, False, stop_early=lambda so_far: any(t.n >= 2 for t in so_far))
    assert robot.turns == 2 and len(found) == 1 and found[0].n == 2


def test_scan_goes_all_the_way_round_when_not_asked_to_stop(monkeypatch):
    robot = looks(monkeypatch, at_heading=2)
    found, _ = patrol.scan(robot, False)
    assert robot.turns == round(360 / patrol.SCAN_STEP_DEG) - 1 and len(found) == 1
