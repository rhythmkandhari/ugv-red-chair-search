# How to run it and check it yourself

All commands are for a normal terminal on this machine. Use a fresh terminal, **not** the conda one
(conda breaks ROS: `conda deactivate` first).

## 0. The proper ROS 2 way (Gazebo window, robot moving live)

Use a terminal **without conda** (run `conda deactivate` until no `(...)` prefix), then:

```bash
source /opt/ros/humble/setup.bash && source /home/mars/assignment_ws/install/setup.bash
ros2 launch ugv_search demo.launch.py seed:=7
```

This opens Gazebo with the room for seed 7, spawns the robot, and starts two ROS nodes:
`mission_node` (the robot's brain: camera + LiDAR + odometry in, `/cmd_vel` and `/mission_status` out)
and `score_node` (reads ground truth and prints `RESULT SUCCESS` or `RESULT FAIL` when the robot reports).
RViz opens too (disable with `rviz:=false`): top view with the LiDAR map, chairs the robot tracked (red cylinder = target, label = red votes), the planned path (cyan), and an image panel with every detection boxed and labelled (green = judged red). Press Ctrl-C to quit. Other rooms: `seed:=3`, `seed:=1014` (the failing one), `gui:=false` for no window.

To run the pieces yourself in separate terminals:

```bash
ros2 launch ugv_search sim.launch.py world:=/tmp/ugv_seed7.world gui:=true yaw:=0.0   # simulator only (needs a world file)
ros2 run ugv_search mission_node --ros-args -p use_sim_time:=true                    # the robot's brain
ros2 run ugv_search score_node --ros-args -p use_sim_time:=true -p seed:=7           # scorer
```

(Easiest is the single `demo.launch.py` command above; it writes the world file for you.)

## 1. One-time setup (build)

```bash
cd /home/mars/assignment_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select testbed_description ugv_search
source install/setup.bash
export PYTHONPATH=$PYTHONPATH:/home/mars/assignment_ws/src/ugv_search
```

Do the `source` and `export` lines again in every new terminal.

## 2. Run one trial (the one-command run)

Easiest, from any terminal (conda or not, it cleans the environment itself):

```bash
cd /home/mars/assignment_ws/src && ./run.sh --seed 7 --gui
```

Or by hand (needs a terminal **without** conda; run `conda deactivate` until the prompt has no `(…)` prefix):


```bash
cd /home/mars/assignment_ws/src
python3 run.py --seed 7
```

It starts Gazebo, builds room number 7, drives the robot, scores it, prints one result line, appends a
row to `results/trials.csv`, and shuts Gazebo down. Takes about 40-60 s of real time.
Good seeds to try: 7 (easy, ~9 s), 3 (~13 s), 1011 (long, wrong-chair test), **1014 (fails: use for the failure video)**.

## 3. Watch it live in Gazebo

```bash
python3 run.py --seed 7 --gui
```

Without `--gui` Gazebo runs headless (no window), which is why you see nothing by default.
In the GUI the red chair is the red one with a slatted back; grey and blue chairs are decoys; the red
box and red barrel are non-chair decoys.

## 4. Check it with ROS 2 commands (open a second terminal while a trial runs)

In the second terminal do the `source` lines from step 1, then:

```bash
ros2 topic list                       # camera/image_raw, scan, odom, wheel_odom, cmd_vel, mission_status ...
ros2 topic echo /mission_status       # live: "RUNNING SEARCH t=3.2s" -> "RUNNING FINAL ..." -> "TARGET_REACHED"
ros2 topic echo /cmd_vel              # the speed commands (linear.x <= 0.4 m/s, angular.z <= 1.2 rad/s)
ros2 topic hz /camera/image_raw       # camera rate (about 10 Hz)
ros2 topic echo /odom --once          # the noisy odometry the robot uses (not ground truth)
ros2 topic echo /wheel_odom --once    # raw wheel odometry before the error is added
ros2 topic echo /gazebo/model_states --once   # ground truth, used only for scoring
ros2 run rqt_image_view rqt_image_view /camera/image_raw   # see what the robot sees
```

The final word on `/mission_status` is `TARGET_REACHED` (success reported by the robot) or
`TARGET_NOT_FOUND` (gave up at 118 s).

## 5. Look at the results

```bash
cat results/trials.csv                      # 24 trials, one row each (4.2)
cat results/perception/range_bearing_by_bin.csv   # range and bearing error by distance (4.1)
cat results/perception/summary.csv
```

Rerun the offline perception test (uses the saved frames, so it needs `ml_pipeline/data/perception_test`):

```bash
conda activate pytorch
YOLO_OFFLINE=true python ugv_search/tools/perception_eval.py ml_pipeline/data/perception_test
```

## 6. Run all 24 trials again

```bash
for s in $(seq 1000 1023); do python3 run.py --seed $s --csv results/my_trials.csv; done
```

## 7. Tests

```bash
cd /home/mars/assignment_ws/src/ugv_search && python3 -m pytest -q test
```

## 8. Troubleshooting

- `ModuleNotFoundError: ugv_search`: you skipped the `export PYTHONPATH` line.
- Gazebo window never appears: Gazebo needs a display; run from a desktop terminal.
- Gazebo left running after Ctrl-C: `pkill gzserver; pkill gzclient`.
- Simulation never ready: look at the log path printed in the result row (`note`).
- Training only: the GPU works only on kernel 6.8.0-124 (pick it in GRUB). Running trials needs no GPU.
