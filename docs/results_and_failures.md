# Closed-loop results, latency, failure modes

## 4.2 Trials (`results/trials.csv`, seeds 1000-1023, 24 rooms)
- 23 of 24 succeeded (96 %). A success needs `TARGET_REACHED`, range 1.0 +-0.2 m, bearing within 15 deg,
  under 120 s, and no collision (scored from ground truth, outside the robot's code).
- Median time 14 s, slowest success 73 s. Range error: median 3 cm, worst 7 cm. No collisions; closest
  approach to anything was 7 cm (seed 1014 area).
- `results/trials_v1.csv` is the first run of the same seeds before three fixes (4 failures out of 24).
  The fixes were made after looking at those failures, so the 96 % is not a clean hold-out; the seeds
  were not changed or dropped.

## 4.5 Latency per module (laptop CPU i7-11800H, no GPU)
| Module | Mean | Worst seen |
|---|---|---|
| YOLO11n detector (640 px) | 26-34 ms | p95 of whole perception step 58 ms |
| Colour check + range + bearing | about 1 ms | - |
| Tracker | under 1 ms | - |
| Mapping + planning + follower (`Navigator`) | a few ms | 228 ms (A* with an unreachable goal) |
Control loop ran at a median 9.4 Hz, above the 5 Hz requirement. The 228 ms planner step briefly drops one
cycle to about 4 Hz; capping A* search time is the obvious fix.

## 4.6 Top failure modes
1. **Stuck between obstacles near the chair (seed 1014; seed 1010 and 1017 before the fix).** The robot sees the
   chair but the straight run is blocked; the detour goal sits in a gap the planner's safety margin closes, so it
   alternates between "image steering" and "plan round it" until time runs out. Fix: widen the detour goal
   search, or fall back to exploring.
2. **Another object read as red.** The red barrel seen through a grey chair's open back made the grey chair
   look red (seed 1011 before the fix: stopped at the wrong chair after 2 s). Fixed by requiring the red to cover
   12 % of the box and 6 votes at 75 % red. It still happens on about 1 in 100 boxes offline.
3. **Heavy image noise (stress test).** With sigma-40 noise the red chair is never confirmed and, in two of three rooms,
   the robot touched an obstacle while the loop fell to about 5 Hz. The detector saw only clean images in training.
4. **Range lost up close.** Under 1 m the chair's feet or top leave the image, so one of the two range
   estimators fails (floor contact missing in 32 % of frames under 1 m, known height in 95 %). The robot relies on
   floor contact for the last metre, so a chair partly outside the frame at the end would stall it.

## 4.3 Ablation: which range estimator (closed loop, seeds 1000-1002, `results/ablation_*.csv`)
| Variant | Success | Times | Why |
|---|---|---|---|
| Floor contact, falling back to known height (the system) | 3 of 3 | 6.9, 14.2, 11.4 s | |
| Floor contact only | 3 of 3 | 12.4, 14.1, 10.7 s | Same behaviour: it never needed the fallback in these rooms |
| Known height only | 1 of 3 | 13.9 s; two timed out at 118 s | Inside about 1.2 m the chair's top leaves the image, so there is no range and the robot cannot finish the approach |
Three rooms only: the direction is clear (known height alone cannot do the last metre), the sizes are not measured.
Offline numbers agree (median range error 3 cm floor contact, 9 cm known height; known height usable in 5 %
of frames under 1 m).

## 4.4 Stress tests (3 rooms each; predictions committed first, outcomes in `docs/stress_predictions.md`)
| Stress | Success | Predicted | Verdict |
|---|---|---|---|
| Image noise, sigma 40 | 0 of 3 (two touched an obstacle) | 50-70 % | Prediction too optimistic; the collisions were not predicted |
| Odometry errors x4 | 3 of 3 | 0-15 points lower | Held; one room 6x slower because it had to explore |
The noise result is the weak point of the system: the detector was trained on clean images only, and under heavy
noise it never confirms the red chair.
