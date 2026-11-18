# Trash-picking Stretch robot
Stretch (MuJoCo sim) finds a plastic bottle, can, block and orange, picks each up, and throws it in the bin.

Current stage: **walk up to the closest piece of trash and stop** (no grasping yet).

## Run
    python3 -m trash_robot.approach                              # with the MuJoCo viewer (run on the VM desktop)
    MUJOCO_GL=osmesa python3 -m trash_robot.approach --headless  # no windows (e.g. over SSH)

### On the real Stretch
    cd ~/ament_ws/src/trash-robot                                # run from the repo root
    python3 -m trash_robot.capture                               # live camera + HSV picker, for tuning colours
    python3 -m trash_robot.approach --real --look-only           # scan and print detections, no driving
    python3 -m trash_robot.approach --real                       # scan, then drive to the closest object

Needs `stretch_body` and `pyrealsense2` (both preinstalled on the robot), not `stretch_mujoco`.
Don't run it while the ROS driver or a RealSense ROS node is up. Positions are in the wheel-odometry
frame, which is zero where the robot was when the program started.

The scene is symlinked into the installed `stretch_mujoco` package's `models/` dir on first run
(it `<include>`s `stretch.xml` by relative path).

## How it works
- `vision.py`: finds objects by colour (HSV ranges) in the head camera image, then places each on
  the floor by casting the camera ray through the bottom of its box down to z = 0.
- `robot.py`: talks to the sim: head moves, camera snapshot + camera pose (from the URDF).
- `real_robot.py`: same interface on the real robot (stretch_body + RealSense; camera pose from the
  robot's calibrated URDF).
- `motion.py`: base driving (turn to face, drive to a point) shared by both.
- `capture.py`: live view of the real head camera; click to print HSV, `s` to save a frame.
- `approach.py`: pan the head right/centre/left, pick the closest object, drive to 1 m, look again,
  drive to 0.5 m, stop.
- `config.py`: distances and head angles.

## Tests
    python3 -m pytest tests
