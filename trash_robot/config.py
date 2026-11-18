"""Settings."""
from pathlib import Path

SCENE_FILE = Path(__file__).resolve().parent.parent / "scenes" / "trash_scene.xml"

TRASH = ["bottle", "can", "orange", "block"]

HEAD_TILT = -0.8                 # rad; camera sees the floor from ~0.25 m to ~6 m
HEAD_PANS = (0.6, 0.0, -0.6)     # look right/centre/left: covers ~+-55 deg in front
STANDOFF = 0.5                   # stop this far (m) from the object
REFINE_AT = 1.0                  # stop here first and look again
