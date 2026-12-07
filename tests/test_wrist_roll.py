"""WRIST_ROLL_OFFSET: a hand that hangs twisted when its servo says roll 0."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from trash_robot.real_robot import RealRobot
from trash_robot.wrist_check import ROLL_JOINT, VIEWS, best_extra, spread


def rot_z(a):
    T = np.eye(4)
    T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return T


def shift(x, y, z):
    T = np.eye(4)
    T[:3, 3] = x, y, z
    return T


LOOK_DOWN = np.diag([-1.0, 1.0, -1.0, 1.0])       # camera z (its view) = base -z, image right = base -x


def fk(q):
    """A hand hanging straight down from the end of the arm; the camera 6 cm off the roll axis."""
    return shift(-0.02, -0.2 - q["arm"], 0.49) @ rot_z(-q[ROLL_JOINT]) @ shift(0.01, -0.06, 0.0) @ LOOK_DOWN


def looks(true_offset, reported=0.0, noise=0.0):
    """What wrist_check records: the same object, seen from VIEWS, by a wrist really rolled true_offset
    more than it reports. The object sits still in the world; the base moves under it."""
    rng = np.random.default_rng(0)
    obj = np.array([0.0, -0.52, 0.03, 1.0])                      # base frame at the first view
    out = []
    for d_arm, base in VIEWS:
        q = {"arm": 0.30 + d_arm, ROLL_JOINT: reported}
        real = dict(q, **{ROLL_JOINT: reported + true_offset})
        in_base = obj - np.array([base, 0.0, 0.0, 0.0])           # base drove `base` forward (+x)
        cam_pt = np.linalg.inv(fk(real)) @ in_base
        cam_pt[:3] += rng.normal(0.0, noise, 3)
        out.append((q, (base, 0.0, 0.0), cam_pt))
    return out


@pytest.mark.parametrize("offset", [1.05, -1.05, 0.3, 2.5])
def test_finds_the_offset(offset):
    extra, left = best_extra(fk, looks(offset))
    assert extra == pytest.approx(offset, abs=0.01)
    assert left < 0.001


def test_a_straight_wrist_needs_nothing():
    views = looks(0.0)
    assert spread(fk, views) < 1e-9
    assert best_extra(fk, views)[0] == pytest.approx(0.0, abs=0.01)


def test_twisted_looks_disagree_by_centimetres():
    assert spread(fk, looks(1.05)) > 0.02


def test_survives_a_few_mm_of_camera_noise():
    extra, _ = best_extra(fk, looks(1.05, noise=0.003))
    assert extra == pytest.approx(1.05, abs=0.12)


def test_counts_from_the_offset_already_set():
    """With part of the offset already in the joints the robot reports, it finds the rest."""
    views = [(dict(q, **{ROLL_JOINT: q[ROLL_JOINT] + 0.8}), pose, c) for q, pose, c in looks(1.05)]
    assert best_extra(fk, views)[0] == pytest.approx(0.25, abs=0.01)


# --- the robot side ---

def robot_with_roll(offset, reported=0.0, limits=(-2.9, 2.9)):
    robot = object.__new__(RealRobot)
    robot.roll_offset = offset
    sent = {}
    joint = SimpleNamespace(get_soft_motion_limits=lambda: limits)
    eoa = SimpleNamespace(status={"wrist_roll": {"pos": reported}, "wrist_yaw": {"pos": 0.0}, "wrist_pitch": {"pos": 0.0}},
                          get_joint=lambda name: joint)
    eoa.move_to = lambda j, g: (sent.__setitem__(j, g), eoa.status[j].__setitem__("pos", g))
    robot.r = SimpleNamespace(end_of_arm=eoa, arm=SimpleNamespace(status={"pos": 0.2}), lift=SimpleNamespace(status={"pos": 0.4}),
                              head=SimpleNamespace(status={"head_pan": {"pos": 0.0}, "head_tilt": {"pos": 0.0}}),
                              pimu=SimpleNamespace(status={}))
    return robot, sent


def test_joints_report_the_real_roll():
    robot, _ = robot_with_roll(1.05, reported=-0.2)
    assert robot.joints()["joint_wrist_roll"] == pytest.approx(0.85)


def test_asking_for_roll_zero_untwists_the_hand():
    robot, sent = robot_with_roll(1.05)
    robot.wrist(wrist_roll=0.0)
    assert sent["wrist_roll"] == pytest.approx(-1.05)
    assert robot.joints()["joint_wrist_roll"] == pytest.approx(0.0)


def test_other_wrist_joints_are_untouched():
    robot, sent = robot_with_roll(1.05)
    robot.wrist(wrist_pitch=-1.57, wrist_yaw=0.0)
    assert sent == {"wrist_pitch": -1.57, "wrist_yaw": 0.0}


def test_past_the_servo_limit_it_takes_the_half_turn():
    robot, sent = robot_with_roll(1.05, limits=(-2.0, 2.0))
    robot.wrist(wrist_roll=-1.5)                                  # would need -2.55
    assert sent["wrist_roll"] == pytest.approx(-2.55 + math.pi)
    assert abs(math.sin(robot.joints()["joint_wrist_roll"] - -1.5)) < 1e-9   # same finger line


def test_no_offset_sends_what_was_asked():
    robot, sent = robot_with_roll(0.0)
    robot.wrist(wrist_roll=0.7)
    assert sent["wrist_roll"] == 0.7
