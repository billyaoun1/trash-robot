"""The order of moves in grasp.drop, with a stand-in robot: the hand has to be up high before it is
raised level or reaches towards the bin, and pointing down again before the lift comes back down."""
import numpy as np

from trash_robot import grasp
from trash_robot.config import DROP_CLEARANCE, DROP_PITCH, PREGRASP_LIFT

HAND = 0.22             # m: wrist pitch axis to the grasp centre
BESIDE = 0.25           # m: the wrist is this far to the robot's right with the arm in


class Arm:
    status = {"pos": 0.0}


class R:
    arm = Arm()


class Recorder:
    """Lift + arm + wrist pitch, with just enough geometry for T_base(grasp centre)."""
    def __init__(self):
        self.r = R()
        self.r.arm.status["pos"] = 0.0
        self.lift, self.pitch, self.log = PREGRASP_LIFT, grasp.PITCH_DOWN, []

    def T_base(self, link):
        T = np.eye(4)
        down = abs(self.pitch - grasp.PITCH_DOWN) < 0.1
        T[1, 3] = -(BESIDE + self.r.arm.status["pos"] + (0.0 if down else HAND))
        T[2, 3] = self.lift - (HAND if down else 0.0)
        return T

    def lift_pos(self):
        return self.lift

    def lift_to(self, z):
        self.lift = z
        self.log.append(("lift", round(z, 3)))

    def arm_to(self, ext):
        self.r.arm.status["pos"] = ext
        self.log.append(("arm", round(ext, 3)))

    def wrist(self, **goals):
        self.pitch = goals.get("wrist_pitch", self.pitch)
        self.log.append(("pitch", self.pitch))

    def gripper(self, pos):
        self.log.append(("open", round(self.T_base(None)[2, 3], 3), round(-self.T_base(None)[1, 3], 3)))

    def drive_straight(self, d, tol=None):
        self.log.append(("drive", d))


def test_drop_goes_over_the_rim_with_the_hand_level_and_lets_go_with_it_pointing_down(monkeypatch):
    monkeypatch.setattr(grasp.time, "sleep", lambda s: None)
    robot, rim = Recorder(), 0.50
    grasp.drop(robot, (0.0, -0.50), rim)
    kinds = [step[0] for step in robot.log]
    assert kinds == ["lift", "pitch", "arm", "pitch", "open", "pitch", "arm", "pitch", "lift"]
    up, level, out, down, opened, level2, back, down2, lowered = robot.log
    assert up[1] == round(rim + DROP_CLEARANCE + HAND, 3)       # down-pointing hand DROP_CLEARANCE above the rim
    assert level[1] == level2[1] == DROP_PITCH and down[1] == down2[1] == grasp.PITCH_DOWN
    assert out[1] == round(0.50 - BESIDE, 3)                    # the reach is the one for a down-pointing hand
    assert abs(opened[1] - (rim + DROP_CLEARANCE)) < 1e-6 and abs(opened[2] - 0.50) < 1e-6   # straight above the centre
    assert back[1] == 0.0 and lowered[1] == PREGRASP_LIFT
