"""grasp.align with a scripted gripper camera: it must not hand back a sighting to descend on once the
object has dropped out of view after the arm moved over it."""
import numpy as np
import pytest

from trash_robot import grasp


class Wrist:
    def wrist(self, **goals):
        pass


def sighting(centred):
    return grasp.Seen(np.array([0.0, -0.5]), 0.05, None, 500, np.array([1.0, 0.5]), centred)


@pytest.fixture
def camera(monkeypatch):
    """camera(looks) scripts what the gripper camera sees, look by look; returns the list of arm moves."""
    moves = []
    monkeypatch.setattr(grasp, "error", lambda robot, seen: np.zeros(2))
    monkeypatch.setattr(grasp, "best_roll", lambda robot, axis: 0.0)
    monkeypatch.setattr(grasp, "reach_over", lambda robot, xy, gc=None: moves.append(xy))

    def script(looks):
        looks = iter(looks)
        monkeypatch.setattr(grasp, "locate", lambda *a, **k: next(looks, None))
        return moves
    return script


def test_nothing_in_view_at_all(camera):
    moves = camera([None])
    assert grasp.align(Wrist(), "Paper") is None and moves == []


def test_lost_after_moving_over_it_is_not_a_grasp(camera):
    """The Dec 4 failure: one off-centre look, the arm moves over it, and then there is nothing there."""
    moves = camera([sighting(False), None, None])
    assert grasp.align(Wrist(), "Paper") is None and len(moves) == 1


def test_centred_then_hidden_by_the_wrist_roll_is_still_a_grasp(camera):
    """Confirmed in place before the roll, and the arm hasn't moved since: go ahead."""
    first = sighting(True)
    moves = camera([first, None])
    assert grasp.align(Wrist(), "Paper") is first and moves == []


def test_corrected_and_confirmed(camera):
    confirmed = sighting(True)
    moves = camera([sighting(False), confirmed, confirmed])
    assert grasp.align(Wrist(), "Paper") is confirmed and len(moves) == 1


def test_four_corrections_and_then_lost_is_not_a_grasp(camera):
    moves = camera([sighting(False)] * 4 + [None])
    assert grasp.align(Wrist(), "Paper") is None and len(moves) == 4


def test_four_corrections_and_still_in_view_goes_ahead(camera):
    """Converging but never inside the centre tolerance (seen on the robot, and those grasps worked)."""
    last = sighting(False)
    moves = camera([sighting(False)] * 4 + [last])
    assert grasp.align(Wrist(), "Paper") is last and len(moves) == 5
