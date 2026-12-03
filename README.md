# Trash-picking Stretch robot
Stretch (MuJoCo sim) finds a plastic bottle, can, block and orange, picks each up, and throws it in the bin.

Current stage (real robot): **patrol: find a piece of trash, pick it up, drop it in the bin, back
away, spin and scan for more** (`patrol.py`).
Trash detection is a YOLO waste model (`waste_detection_model.pt` in the repo root, classes
Glass/Metal/Paper/Plastic/Waste, needs `ultralytics`); it looks for the classes in `config.TARGETS`
(all of them by default). The weights are gitignored (`*.pt`), so copy the file onto the robot by hand.
The bin is still found by colour (`vision.COLOURS["bin"]`: the rod of the test bin).

## Run
    python3 -m trash_robot.approach                              # with the MuJoCo viewer (run on the VM desktop)
    MUJOCO_GL=osmesa python3 -m trash_robot.approach --headless  # no windows (e.g. over SSH)

### On the real Stretch
    cd ~/ament_ws/src/trash-robot                                # run from the repo root
    python3 -m trash_robot.capture                               # live head camera: YOLO boxes, bin rod, RGB/HSV picker
    python3 -m trash_robot.capture --gripper                     # same for the gripper D405 (+ depth)
    python3 -m trash_robot.approach --real --look-only           # scan and print detections, no driving
    python3 -m trash_robot.approach --real                       # scan, drive, park with it on the arm side
    python3 -m trash_robot.approach --real --grasp               # ... then pick it up
    python3 -m trash_robot.patrol                                # full loop until Ctrl-C (--cycles N to stop)

Needs `stretch_body` and `pyrealsense2` (both preinstalled on the robot), not `stretch_mujoco`.
Don't run it while the ROS driver or a RealSense ROS node is up. Positions are in the wheel-odometry
frame, which is zero where the robot was when the program started.

The scene is symlinked into the installed `stretch_mujoco` package's `models/` dir on first run
(it `<include>`s `stretch.xml` by relative path).

## How it works
- `vision.py`: finds trash with the YOLO model in the head camera image, then places each on
  the floor by casting the camera ray through the bottom of its box down to z = 0. Also the bin's
  rod by colour (HSV range + long thin rectangle).
- `robot.py`: talks to the sim: head moves, camera snapshot + camera pose (from the URDF).
- `real_robot.py`: same interface on the real robot (stretch_body + RealSense; camera pose from the
  robot's calibrated URDF).
- `motion.py`: base driving (turn to face, drive to a point) shared by both.
- `capture.py`: live view of a real camera with the detections boxed; click to print RGB/HSV, `s` to save a frame.
- `approach.py`: pan the head right/centre/left, pick the closest object, drive to 1 m, look again,
  get to 0.45 m, turn 90 deg so it's on the right (the arm side) and line it up with the arm.
- `grasp.py`: head camera hands over to the gripper camera. Hover the gripper (pointing down) over
  the head camera's estimate, then use YOLO on the D405 image + its depth (floor points dropped)
  to correct the arm/base by the remaining error, roll the wrist across the object's short side, lower, close, lift.
  Saves what the gripper camera saw to `captures/`. `drop()` lifts above the bin, reaches over, lets go.
- `patrol.py`: spin in place looking far/near with the head; find trash (floor) and the bin (rod
  colour + head depth); go for the trash farthest from the bin; grasp; deliver; back away; repeat.
- `config.py`: distances and head angles.

## Tests
    python3 -m pytest tests
