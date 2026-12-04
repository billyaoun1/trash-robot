"""The camera held check's decision, with a stand-in robot and a scripted gripper-camera result."""
import numpy as np
import pytest

from trash_robot import grasp

GRIPPER_Z = 0.30        # m: grasp centre height while hovering after the lift


class FakeRobot:
    def T_base(self, link):
        T = np.eye(4)
        T[2, 3] = GRIPPER_Z
        return T


def seen(xy, top_z):
    return grasp.Seen(np.array(xy), top_z, None, 500, np.array(xy))


TARGET = seen((1.00, 0.50), 0.066)       # a can lying where the robot went to grasp it


@pytest.mark.parametrize("after, on_floor", [
    (None, False),                                  # nothing under the gripper any more: it's in the hand
    (seen((1.01, 0.49), 0.066), True),              # same object, same place, same height: missed
    (seen((1.04, 0.53), 0.035), True),              # knocked over next to where it was: still missed
    (seen((1.00, 0.50), 0.275), False),             # trash up at the gripper's height: hanging in the fingers
    (seen((1.30, 0.50), 0.066), False),             # a different piece of trash 30 cm away
])
def test_still_on_floor(monkeypatch, after, on_floor):
    monkeypatch.setattr(grasp, "locate", lambda *a, **k: after)
    assert grasp.still_on_floor(FakeRobot(), "Metal", TARGET) == on_floor


class HomedRobot(FakeRobot):
    def homed(self):
        return True

    def to_base(self, xy):
        return np.asarray(xy)


@pytest.mark.parametrize("picks, held, attempts", [
    ([True], True, 1),                               # got it first time
    ([False, True], True, 2),                        # missed once, then got it
    ([False] * 10, False, grasp.GRASP_ATTEMPTS),     # keeps missing: gives up, doesn't loop forever
])
def test_grasp_gives_up_after_enough_misses(monkeypatch, picks, held, attempts):
    calls = {"pregrasp": 0, "retreat": []}
    results = iter(picks)
    monkeypatch.setattr(grasp, "pregrasp", lambda robot, xy: calls.__setitem__("pregrasp", calls["pregrasp"] + 1))
    monkeypatch.setattr(grasp, "align", lambda robot, cls, show=False: TARGET)
    monkeypatch.setattr(grasp, "pick", lambda robot, cls, seen, show=False: next(results))
    monkeypatch.setattr(grasp, "retreat", lambda robot, drop=False: calls["retreat"].append(drop))
    assert grasp.grasp(HomedRobot(), "Metal", (1.0, 0.5)) == held
    assert calls["pregrasp"] == attempts
    assert calls["retreat"] == [not held]            # arm stowed either way; gripper opened only on giving up


def test_with_the_check_off_a_closed_gripper_counts_as_holding(monkeypatch):
    """HELD_CHECK = "none": pick() never looks, and never reports a miss, whatever the gripper reads."""
    class Arm:
        status = {"pos": 0.30}

    class R:
        arm = Arm()

    class Closing(FakeRobot):
        r = R()

        def lift_pos(self):
            return 0.5

        def lift_to(self, z):
            pass

        def gripper(self, pos):
            pass

        def gripper_pos(self):
            return -96                      # all but fully closed: the gripper reading says "missed"

    monkeypatch.setattr(grasp, "HELD_CHECK", "none")
    monkeypatch.setattr(grasp, "still_on_floor", lambda *a, **k: pytest.fail("looked anyway"))
    assert grasp.pick(Closing(), "Paper", TARGET) is True
