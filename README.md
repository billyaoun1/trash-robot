# Trash-picking Stretch robot
Stretch (MuJoCo sim) finds a plastic bottle, can, block and orange, picks each up, and throws it in the bin.

Current stage (real robot): **patrol: find a piece of trash, pick it up, drop it in the bin, back
away, spin and scan for more** (`patrol.py`).
Trash detection is a YOLO waste model (`waste_detection_model.pt` in the repo root, classes
Glass/Metal/Paper/Plastic/Waste, needs `ultralytics`); it looks for the classes in `config.TARGETS`
(all of them by default). The weights are gitignored (`*.pt`), so copy the file onto the robot by hand.
The bin is found by the ArUco markers taped to its sides (`python3 -m trash_robot.markers` makes the
sheets to print; see `config.BIN_*`). `config.BIN_DETECTOR = "rod"` goes back to the first test bin,
found by its rod's colour.

**Lidar safety stop, lidar map and A\* path planning** are on the `lidar-map-safety` branch, not in
`main` yet: see "Lidar safety, map and A\* planning" below.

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

    python3 -m trash_robot.patrol --headless                     # ... with no windows (over SSH, no monitor)

Needs `stretch_body` and `pyrealsense2` (both preinstalled on the robot), not `stretch_mujoco`.
Don't run it while the ROS driver or a RealSense ROS node is up. Positions are in the wheel-odometry
frame, which is zero where the robot was when the program started.

The scene is symlinked into the installed `stretch_mujoco` package's `models/` dir on first run
(it `<include>`s `stretch.xml` by relative path).

## How it works
- `vision.py`: finds trash with the YOLO model in the head camera image, then places each on
  the floor by casting the camera ray through the bottom of its box down to z = 0. Also the bin:
  the pose of each ArUco marker on its sides (from the marker's known size) gives the bin's centre
  and rim height.
- `markers.py`: makes the marker sheets to print, and the same markers for the sim scene's bin.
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
- `patrol.py`: spin in place looking far/near with the head; find trash (floor) and the bin (its
  markers); go for the trash farthest from the bin; grasp; deliver; back away; repeat.
- `sim_patrol.py`: the same loop in the sim with a pretend grasp and drop, to test everything but the hand:
  `MUJOCO_GL=osmesa python3 -m trash_robot.sim_patrol --cycles 4`.
- `config.py`: distances and head angles.

## Lidar safety, map and A\* planning (branch `lidar-map-safety`)

Not merged into `main` yet; tested in the sim only. To try it:

    git fetch origin
    git switch lidar-map-safety

What it adds, using the base lidar (one slice 16.6 cm above the floor: walls, furniture, the bin; most
trash is lower than that):
- **Safety stop**: every drive and turn slows near things in its way and stops 10 cm short; it waits 5 s
  for them to move, then backs up and plans round them.
- **Lidar map**: an occupancy grid of what the lidar has seen, saved after each patrol scan to
  `captures/lidar_map.png`.
- **A\* path planning** on that map for every long drive (to trash and to the bin): round walls and
  furniture, and round low trash the camera found, keeping a margin; it plans again when the map shows
  something new in the way.

**The real robot's lidar is untested**: before relying on it, check the directions (below). Without a
lidar it warns and drives as before (no safety stop, the original route round trash and bin).

### Files on the branch
- `lidar.py`: the base lidar (one slice 16.6 cm above the floor: walls, furniture, the bin; most trash is
  below it). **Safety stop**: every drive and turn (`motion.Driver`) slows near things in its way, stops
  10 cm short of them, waits 5 s for them to move (a person walking past), then gives up with
  `lidar.Blocked`; patrol then goes back to scanning. Turns check the base's swinging back corners.
  **Map**: an occupancy grid built from every scan while standing still or driving, saved after each
  patrol scan to `captures/lidar_map.png` (and shown in a window with a display).
  Settings: `config.SAFETY_*`, `config.MAP_*`, `config.LIDAR_*`. `robot.safety = False` drives blind.
- `planner.py`: route planning on the lidar map, used for every long drive (`approach.go_to`: to trash and
  to the bin). A* on the grid, with obstacles grown by the robot's turning radius (0.37 m) and the low
  trash / bin keep-out circles patrol passes in (the lidar can't see low trash); steps near things cost
  more, so routes keep a margin when there's room; then straightened into a few legs. Stops where the
  route first comes within REFINE_AT of the target. If the safety stop blocks a leg: back up 25 cm, plan
  again round it (twice). No map (no lidar) or no way through: the old `route()`. Settings: `config.PLAN_*`.
  Positions come from wheel odometry; nothing corrects drift yet, so on the robot the map slowly drifts.

### Checking the lidar
    python3 -m trash_robot.lidar                 # sim: spin once, print the nearest thing each way, save captures/lidar_map.png
    python3 -m trash_robot.lidar --real          # on the robot: same; hold a hand in front and check "nearest ahead" drops

On the real robot the lidar is read with the `rplidar` Python package (`pip install rplidar-roboticia`) from
`/dev/hello-lrf`; don't run a ROS lidar node at the same time. This part is **untested on the robot**: if
`--real` shows the wrong directions, fix `config.REAL_LIDAR_CLOCKWISE` / `REAL_LIDAR_OFFSET_DEG`. With no
lidar it prints a warning and drives without the safety stop.

### Pictures from the sim

The lidar map after a patrol in the sim scene (`captures/lidar_map.png`, written after every patrol scan).
White = seen free, black = lidar hits, grey = not seen. The bin's walls are at the top, the docking
station on the left; the green circle and line are the robot and its heading. The red dots are trash the
camera found: the can, block and orange are lower than the lidar's slice (16.6 cm), so they aren't on the map.

![Lidar map after a sim patrol](docs/images/lidar_map.png)

A* on the lidar map, with a box put between the robot and the trash for the test (not in the scene file).
Left: the first plan, made from the start. The box hides the bottle (grey wedge = unseen, and unseen counts
as free), so the plan runs through it. Right: driving, the lidar sees the bottle and then the box's far
side; each time the map shows the rest of the route blocked, it plans again from where it is (dashed =
abandoned plans). Red = the path actually driven: it stops 0.52 m from the orange (target 0.5 m for this
test; normally `REFINE_AT` = 1 m), with no safety stops. Pink = keep-out (obstacles grown by 0.37 m, and
0.30 m round low trash), beige = extra-cost band, dots = A* cells.

![A* on the lidar map, re-planning round a hidden obstacle](docs/images/astar_lidar_map.png)

## Tests
    python3 -m pytest tests
