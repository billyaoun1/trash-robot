"""Settings."""
from pathlib import Path

SCENE_FILE = Path(__file__).resolve().parent.parent / "scenes" / "trash_scene.xml"
MODEL_FILE = Path(__file__).resolve().parent.parent / "waste_detection_model.pt"   # YOLO waste detector

TRASH = ["bottle", "can", "orange", "block"]   # objects in the sim scene
TARGETS = ["Glass", "Metal", "Paper", "Plastic", "Waste"]   # model classes to pick up (all of them)
DETECT_CONF = 0.25               # minimum YOLO confidence
OBJECT_RADIUS = 0.04             # m: floor contact (box bottom) -> object centre

HEAD_TILT = -0.8                 # rad; camera sees the floor from ~0.25 m to ~6 m
# Head pan: + is left (CCW from above), - is right (toward the arm). Joint limits are about +1.72 / -4.07.
# Sweep about 63 deg right to 63 deg left (not the full range); steps < the camera's ~1 rad horizontal FOV so views overlap.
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
GRASP_BELOW_TOP = 0.02           # m: grasp centre this far below the object's top surface
GRASP_MIN_Z = 0.015              # m: never put the grasp centre lower than this
CENTRE_FRAC = 0.15               # aligned when the grasp centre is within this fraction of the box's
                                 # width/height of the box's middle (in gripper-camera pixels)
GRIPPER_MAX_BOX_FRAC = 0.25      # gripper-camera alignment (hovering, before descending): ignore YOLO boxes
                                 # covering more than this fraction of the image; that's the robot's base
