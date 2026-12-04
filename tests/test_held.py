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
    (seen((1.00, 0.50), 0.210), False),             # hanging 9 cm below the gripper: still came up with the hand
    (seen((1.02, 0.50), 0.120), True),              # a can knocked upright where it lay: taller, but it didn't come up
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


class Arm:
    status = {"pos": 0.30}


class R:
    arm = Arm()


class Closing(FakeRobot):
    """A robot that goes through pick()'s moves and ends with the gripper reading `pos`."""
    r = R()

    def __init__(self, pos):
        self.pos = pos

    def lift_pos(self):
        return 0.5

    def lift_to(self, z):
        pass

    def gripper(self, pos):
        pass

    def gripper_pos(self):
        return self.pos


def looking(monkeypatch, on_floor):
    """Script the camera's verdict; count how often it's asked."""
    asked = []
    monkeypatch.setattr(grasp, "still_on_floor", lambda *a, **k: asked.append(1) or on_floor)
    return asked


def test_with_the_check_off_a_closed_gripper_counts_as_holding(monkeypatch):
    """HELD_CHECK = "none": pick() never looks, and never reports a miss, whatever the gripper reads."""
    monkeypatch.setattr(grasp, "HELD_CHECK", "none")
    asked = looking(monkeypatch, on_floor=True)
    assert grasp.pick(Closing(-96), "Paper", TARGET) is True and not asked


@pytest.mark.parametrize("gripper, on_floor, held, looks", [
    (-60, True, True, 0),       # stopped on something solid: holding, no need to look
    (-96, False, True, 1),      # closed all the way on something thin, floor clear: holding (the Dec 4 case)
    (-96, True, False, 1),      # closed all the way and the object is still lying there: the only miss
    (-100, True, False, 1),
])
def test_both_signs_have_to_agree_to_call_a_miss(monkeypatch, gripper, on_floor, held, looks):
    monkeypatch.setattr(grasp, "HELD_CHECK", "both")
    asked = looking(monkeypatch, on_floor)
    assert grasp.pick(Closing(gripper), "Paper", TARGET) is held and len(asked) == looks
