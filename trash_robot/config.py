"""Settings."""
import os
from pathlib import Path

SCENE_FILE = Path(__file__).resolve().parent.parent / "scenes" / "trash_scene.xml"
MODEL_FILE = Path(__file__).resolve().parent.parent / "waste_detection_model.pt"   # YOLO waste detector

TRASH = ["bottle", "can", "orange", "block"]   # objects in the sim scene
TARGETS = ["Glass", "Paper", "Plastic", "Waste"]   # model classes to pick up. "Metal" is left out: in WVH 102
                                 # (Dec 4) the model called a wall 2 m away Metal, six times in one scan
DETECT_CONF = 0.25               # minimum YOLO confidence
OBJECT_RADIUS = 0.04             # m: floor contact (box bottom) -> object centre

# The bin. "marker": ArUco markers taped to its sides (print them with `python3 -m trash_robot.markers`).
# "rod": the old test bin, found by its rod's colour (vision.COLOURS["bin"]) + head depth.
BIN_DETECTOR = "marker"
BIN = "bin"                      # the rod's entry in vision.COLOURS (BIN_DETECTOR = "rod" only)
BIN_MARKER_DICT = "DICT_4X4_50"  # not the 6x6 dictionary Stretch's own body markers use
BIN_MARKER_IDS = (0, 1, 2, 3)    # one per side of the bin, in any order
BIN_MARKER_SIZE = 0.16           # m: side of the printed black square. Measure the print!
BIN_HALF_DEPTH = 0.25            # m: from a marker's face to the bin's centre (half the bin's width).
                                 # On the robot (Dec 4): 0.20 lined up, 0.30 reached too far. Measure the demo bin!
SIM_BIN_HALF_DEPTH = 0.20        # m: the same for the bin in the sim scene
BIN_RIM_ABOVE_MARKER = 0.025     # m: bin rim above the black square's top edge. 0.025 = the printed
                                 # sheet taped with its top edge at the rim

TURN_SLIP = float(os.environ.get("TRASH_TURN_SLIP", 1.0))   # how far the wheels say the robot turned / how far it really turned.
                                 # 1.0 on a hard floor. On carpet the wheels slip in a turn and the robot
                                 # turns less than it thinks, so everything it remembers (the bin!) ends up
                                 # off to one side. Measure it on the floor you're on:
                                 # `python3 -m trash_robot.turn_test`. TRASH_TURN_SLIP=1.1 in the
                                 # environment tries a value for one command
WRIST_ROLL_OFFSET = float(os.environ.get("TRASH_WRIST_ROLL_OFFSET", 0.0))
                                 # rad: the wrist's real roll minus the roll it reports. On Monadnock the hand
                                 # hangs twisted when told roll 0, so the gripper camera's view is turned and
                                 # every correction over an object goes off at an angle (about 60 deg in the
                                 # Dec 4 and Dec 7 traces: the hand circles the object instead of closing in).
                                 # Measure it: `python3 -m trash_robot.wrist_check`

HEAD_TILT = -0.8                 # rad; camera sees the floor from ~0.25 m to ~6 m

HEAD_PANS = (-1.1, -0.55, 0.0, 0.55, 1.1)
REFINE_AT = 1.0                  # m: stop here first and look again
SIDE_DIST = 0.45                 # m: park with the object this far to the robot's right (arm side)
ARM_X = -0.021                   # m: the arm's line, along base x (from the URDF)

# Grasping (real robot). Joint units: m / rad; gripper in stretch_body's units (about -100..100).
PREGRASP_LIFT = 0.45             # gripper camera ~0.45 m above the floor when looking down
GRIPPER_OPEN = 50
GRIPPER_CLOSE = -100             # current-limited, so it stops on the object
GRIPPER_CLOSED_TOL = 5           # gripper within this of GRIPPER_CLOSE after closing = closed all the way
                                 # (nothing in it); stopped wider than that = holding something
HELD_CHECK = "both"              # after closing and lifting, how to tell if the object is in the gripper.
                                 # "both": it's a miss only if the gripper closed all the way AND the gripper
                                 # camera still sees the object lying where it was. A wrong "missed" makes the
                                 # robot drop what it holds, so one sign alone isn't enough to call it.
                                 # "camera" / "gripper": that sign alone. "none": don't check, count it as held.
GRASP_ATTEMPTS = 3               # give up on an object after missing it this many times in a row, so one
                                 # stubborn item can't hold up the patrol (it skips a spot after two give-ups)
GRASP_BELOW_TOP = 0.02           # m: grasp centre this far below the object's top surface
GRASP_MIN_Z = 0.015              # m: never put the grasp centre lower than this
CENTRE_FRAC = 0.15               # aligned when the grasp centre is within this fraction of the box's
                                 # width/height of the box's middle (in gripper-camera pixels)
GRIPPER_MAX_BOX_FRAC = 0.25      # gripper-camera alignment (hovering, before descending): ignore YOLO boxes
                                 # covering more than this fraction of the image; that's the robot's base
MAX_LIFT = 1.05                  # m: lift's top, with a little margin

# Bin + patrol (real robot).
BIN_SIDE_DIST = 0.65             # m: park with the bin's centre this far to the right: BIN_HALF_DEPTH, half
                                 # the base (0.17), and some room to spare
DROP_CLEARANCE = 0.25            # m: grasp centre this far above the bin's top, hand pointing down, when letting go
DROP_PITCH = 0.0                 # rad: wrist pitch for the trip over the rim. 0 = hand level. Pointing down
                                 # (-1.57) the fingers and the item hang below the arm and caught the rim (Dec 4).
                                 # Over the bin the hand points down again to let go
BIN_EXCLUDE = 0.55               # m: ignore trash this close to the bin's centre (it's what we just dropped)
BACKOFF = 0.7                    # m: back away from the bin this far before scanning
SCAN_STEP_DEG = 40               # spin this much between looks (head camera sees ~42 deg across)
SCAN_TILTS = (-0.5, -1.0)        # rad: look far, then near, at every heading
MAX_RANGE = 4.0                  # m: ignore detections farther than this (too unreliable)
MIN_LOOKS = 2                    # go first for trash seen this many times in a scan; one-look sightings
                                 # (often not real) only when nothing else is left
PICK_ORDER = "nearest"           # "nearest": the trash closest to the robot first (short drives, and close
                                 # sightings are the reliable ones); "far_from_bin": farthest from the bin first
SCAN_EARLY_STOP = True           # once the bin is known, end a scan at the first heading that shows trash
                                 # seen MIN_LOOKS times, and go for it, instead of finishing the spin
AVOID_TRASH = 0.30               # m: when driving, keep the base's centre this far from other trash
AVOID_BIN = 0.75                 # m: ... and this far from the bin's centre (on the way to trash)
AVOID_MARGIN = 0.10              # m: a detour's waypoint is this much farther out than that
