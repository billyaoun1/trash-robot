"""Does the robot turn as far as it thinks it does?

    python3 -m trash_robot.turn_test               # four quarter turns left, with config.TURN_SLIP
    python3 -m trash_robot.turn_test --slip 1.08   # try a value without editing config.py

Before running, mark where the robot's front points (a strip of tape on the floor, or line it up
with a floor seam). It then turns a full circle by its own wheel odometry, in the same 90 degree
turns the patrol makes. On a hard floor it ends up facing the mark again. On carpet the wheels slip
and it stops short: set TURN_SLIP to the value printed for how far short it was, and run again.
"""
import argparse
import math
import time

from trash_robot.config import TURN_SLIP


def slip_for(short_deg, slip=1.0, turned_deg=360.0):
    """The TURN_SLIP that fixes a robot that, set to `slip`, stopped short_deg short of turned_deg."""
    return slip * turned_deg / (turned_deg - short_deg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slip", type=float, default=TURN_SLIP, help="TURN_SLIP to try (default: config.py's)")
    ap.add_argument("--quarters", type=int, default=4, help="how many 90 degree left turns")
    args = ap.parse_args()

    from trash_robot.real_robot import RealRobot
    robot = RealRobot(turn_slip=args.slip)
    try:
        robot.start()
        th0 = robot.pose()[2]
        for i in range(args.quarters):
            robot.turn_by(math.pi / 2)
            time.sleep(0.5)
            print(f"  quarter turn {i + 1}: the wheels say {math.degrees(robot.pose()[2] - th0) % 360:.0f} deg")
        total = 90.0 * args.quarters
        print(f"Done: {total:.0f} deg by the wheels, with TURN_SLIP = {args.slip:.3f}.")
        print("Facing the mark again? Then that value is right. Stopped short? Set TURN_SLIP to:")
        for short in (10, 20, 30, 45, 60):
            print(f"  {short:2d} deg short -> {slip_for(short, args.slip, total):.3f}")
        print("(turned too far: the same sum with a minus, slip * turned / (turned + over))")
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        robot.stop()


if __name__ == "__main__":
    main()
