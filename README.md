# Trash-picking Stretch robot
Stretch (MuJoCo sim) finds a plastic bottle, can, block and orange, picks each up, and throws it in the bin.

Current stage: **walk up to the closest piece of trash and stop** (no grasping yet).

## Run
    python3 -m trash_robot.approach                              # with the MuJoCo viewer (run on the VM desktop)
    MUJOCO_GL=osmesa python3 -m trash_robot.approach --headless  # no windows (e.g. over SSH)

The scene is symlinked into the installed `stretch_mujoco` package's `models/` dir on first run
(it `<include>`s `stretch.xml` by relative path).

## How it works
- `vision.py`: finds objects by colour (HSV ranges) in the head camera image, then places each on
  the floor by casting the camera ray through the bottom of its box down to z = 0.
- `robot.py`: talks to the sim: head moves, camera snapshot + camera pose (from the URDF), driving.
- `approach.py`: pan the head right/centre/left, pick the closest object, drive to 1 m, look again,
  drive to 0.5 m, stop.
- `config.py`: distances and head angles.

## Tests
    python3 -m pytest tests
