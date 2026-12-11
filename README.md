# Vision-guided UGV: find the red chair and stop 1 m in front of it

A simulated differential-drive robot (Gazebo Classic 11, ROS 2 Humble) searches an unknown, cluttered
room for a **red chair**, using only its camera to find and range it, drives there without touching
anything, stops 1.0 m +-0.2 m from the nearest chair point with the camera within +-15 deg of the chair,
and reports `TARGET_REACHED`.

## Run it

One trial on a seeded room (builds the world, launches Gazebo headless, runs the mission, scores it):

```bash
ros2 launch ugv_search demo.launch.py seed:=7      # ROS 2 way: Gazebo window, robot moves live
python run.py --seed 7                              # batch way: headless, one CSV row
```

Add `--gui` to watch it in Gazebo. The result is printed and appended to `results/trials.csv`.
Other options: `--image-noise 40` (pixel noise), `--odom-multiplier 4` (bigger odometry errors).

Setup, once:

```bash
cd /home/mars/assignment_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select testbed_description ugv_search
source install/setup.bash
export PYTHONPATH=$PYTHONPATH:$PWD/src/ugv_search   # so run.py finds the package
```

The detector weights (`ugv_search/models/chair_yolo11n.pt`, 5 MB) are in the repository. The loop runs on
the CPU (about 9 Hz with the detector, see the latency table in the design note).

## What is where

| Path | What |
|---|---|
| `run.py` | one seeded trial, one CSV row |
| `ugv_search/ugv_search/` | `perception.py` (detector, colour, range, bearing), `tracker.py` (chairs in the odom frame, red voting), `mission.py` (search, approach, final steering, report), `grid.py` `planner.py` `follower.py` `navigator.py` (own mapping and navigation, no Nav2), `scene.py` `chair.py` `world.py` (seeded rooms), `odom_noise.py` (wheel odometry error), `trial.py` (scoring with ground truth) |
| `ugv_search/tools/` | dataset capture, offline perception test, navigation check |
| `ml_pipeline/` | detector training: EDA, split by room, baseline, fine-tune, error analysis, final test, `PIPELINE.md` |
| `results/` | `trials.csv` (4.2), `perception/` (4.1), ablation and stress CSVs (4.3, 4.4) |
| `docs/` | design note, stress predictions, failure modes, AI usage note |

## Rules this follows

- No ground truth at run time. `/gazebo/model_states` and the scene file are read only in `trial.py` to score.
- Range and bearing come from the camera. The LiDAR is used for the map and for avoiding things.
- The detector is a fine-tuned YOLO11n, not a colour blob. Colour only decides which detected chair is red.
- Odometry is wheel odometry with a seeded 2-3 % scale error and slow heading drift added in `odom_noise.py`.
- Seeds 1000 and above are only for closed-loop trials. Detector training used seeds 0-45; the offline
  perception test used seeds 2000-2009.

## Tests

```bash
cd ugv_search && python3 -m pytest -q test
```
