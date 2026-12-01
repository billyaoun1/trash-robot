"""Settings."""
from pathlib import Path

SCENE_FILE = Path(__file__).resolve().parent.parent / "scenes" / "trash_scene.xml"
MODEL_FILE = Path(__file__).resolve().parent.parent / "waste_detection_model.pt"   # YOLO waste detector

TRASH = ["bottle", "can", "orange", "block"]   # objects in the sim scene
TARGETS = ["Glass", "Metal", "Paper", "Plastic", "Waste"]   # model classes to pick up (all of them)
DETECT_CONF = 0.25               # minimum YOLO confidence
OBJECT_RADIUS = 0.04             # m: floor contact (box bottom) -> object centre

HEAD_TILT = -0.8                 # rad; camera sees the floor from ~0.25 m to ~6 m
HEAD_PANS = (0.6, 0.0, -0.6)     # look right/centre/left: covers ~+-55 deg in front
REFINE_AT = 1.0                  # m: stop here first and look again
SIDE_DIST = 0.45                 # m: park with the object this far to the robot's right (arm side)
ARM_X = -0.021                   # m: the arm's line, along base x (from the URDF)

# Grasping (real robot). Joint units: m / rad; gripper in stretch_body's units (about -100..100).
PREGRASP_LIFT = 0.45             # gripper camera ~0.45 m above the floor when looking down
GRIPPER_OPEN = 50
GRIPPER_CLOSE = -100             # current-limited, so it stops on the object
HELD_ABOVE = -60                 # gripper position after closing: above this = something in hand (tune)
GRASP_BELOW_TOP = 0.02           # m: grasp centre this far below the object's top surface
GRASP_MIN_Z = 0.015              # m: never put the grasp centre lower than this
