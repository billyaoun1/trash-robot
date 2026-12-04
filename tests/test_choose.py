"""Which piece of trash the patrol goes for (patrol.choose): no robot or sim needed."""
import numpy as np

from trash_robot import patrol
from trash_robot.patrol import Bin, Trash, choose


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
