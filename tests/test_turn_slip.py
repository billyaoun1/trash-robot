"""TURN_SLIP: the odometry is told the wheels are farther apart, so the same wheel travel counts as
less turning."""
from types import SimpleNamespace

import pytest

from trash_robot.real_robot import RealRobot
from trash_robot.turn_test import slip_for


def robot_with_base(**attrs):
    robot = object.__new__(RealRobot)               # no stretch_body here: skip __init__
    robot.r = SimpleNamespace(base=SimpleNamespace(params={"wheel_separation_m": 0.3153}, **attrs))
    return robot


def test_slip_widens_both_copies_of_the_wheel_separation():
    robot = robot_with_base(wheel_separation_m=0.3153)
    robot.set_turn_slip(1.10)
    assert robot.r.base.params["wheel_separation_m"] == pytest.approx(0.34683)
    assert robot.r.base.wheel_separation_m == pytest.approx(0.34683)


def test_no_slip_changes_nothing():
    robot = robot_with_base(wheel_separation_m=0.3153)
    robot.set_turn_slip(1.0)
    assert robot.r.base.params["wheel_separation_m"] == 0.3153
    assert robot.r.base.wheel_separation_m == 0.3153


def test_older_driver_with_only_the_parameter():
    robot = robot_with_base()
    robot.set_turn_slip(1.2)
    assert robot.r.base.params["wheel_separation_m"] == pytest.approx(0.37836)


def test_slip_for_a_turn_that_stopped_short():
    assert slip_for(36) == pytest.approx(360 / 324)             # 324 real degrees for 360 by the wheels
    assert slip_for(0, slip=1.1) == pytest.approx(1.1)          # already right: keep it
    assert slip_for(18, slip=1.1) == pytest.approx(1.1 * 360 / 342)


def test_wider_wheels_mean_less_turning_for_the_same_travel():
    """The driver's own sum: heading change = (right travel - left travel) / wheel separation."""
    robot = robot_with_base(wheel_separation_m=0.3153)
    before = (0.2 - -0.2) / robot.r.base.wheel_separation_m
    robot.set_turn_slip(1.25)
    after = (0.2 - -0.2) / robot.r.base.wheel_separation_m
    assert after == pytest.approx(before / 1.25)
