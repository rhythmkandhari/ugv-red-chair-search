# Stress-test predictions (written and committed before the stress runs)

Baseline: the 24 seeded trials (seeds 1000-1023, normal conditions) in `results/trials.csv`.
Stress runs use the first 10 of those seeds, so rooms are the same and only the stress changes.

## Stress 1: heavy image noise (Gaussian, sigma = 40 of 255, added to every camera frame)
The detector was fine-tuned on clean frames only and the colour test uses fixed saturation
and hue limits, so I expect noise to hurt the colour decision more than the detector.
- Success rate drops from the baseline by 20-40 points (to roughly 50-70 % if the baseline is ~90 %).
- Most failures are `TARGET_NOT_FOUND`: red votes stay under 60 %, so no track is confirmed.
- Wrong-chair stops are rare (under 10 % of trials) because voting needs 3 votes and 60 % red.
- Range error gets worse (median up from about 3 cm to 10 cm or more) because boxes jitter.

## Stress 2: odometry errors four times larger (scale error ~10 %, drift ~0.4 deg/s)
The final approach steers by the image, not odometry, so the last metre should not care.
Search and the map do care: a drifting map smears walls, and old chair positions go stale.
- Success rate drops by only 0-15 points.
- Time to reach rises by 20-50 % because plans are redone more often.
- Failures, if any, are timeouts in the search phase (map smear closing corridors), not bad stops.
- Collisions stay at zero: avoidance uses the LiDAR scan directly.

---
# Outcomes (added after the runs; the predictions above were committed first)

**Scale: 3 rooms per run (seeds 1000-1002), not the 10 written above, to keep the runs short.** Three trials
cannot give rates, only a direction. Files: `results/stress_image_noise.csv`, `results/stress_odometry_x4.csv`.
Baseline on the same 3 seeds (`results/trials.csv`): 3 of 3 succeeded, 6.9 / 14.2 / 11.4 s, no collisions.

## Stress 1, image noise sigma 40: 0 of 3 succeeded. Prediction (50-70 % success) was too optimistic.
- Right: failures were all `TARGET_NOT_FOUND` from no confirmed red track; no wrong-chair stops.
- Wrong: I expected some successes. None confirmed the red chair in 118 s.
- Not predicted: seeds 1001 and 1002 touched an obstacle (clearance -0.013 m and -0.028 m), and the loop slowed to
  4.6-5.2 Hz (below 5 Hz). Likely cause, not verified: generating the noise on every frame costs time in the
  loop, and the slower loop delays the last-moment stop. The LiDAR avoidance itself does not use the camera.
- Range-error prediction could not be checked (no red chair was ever tracked).

## Stress 2, odometry errors x4: 3 of 3 succeeded. Prediction (drop of 0-15 points) held.
- Right: success unchanged and no collisions (closest approach 0.21 m).
- Partly wrong: time rose for one room only (seed 1000: 41.7 s against 6.9 s baseline, because the chair was
  not in view at the start and the robot had to explore); the other two were unchanged. I predicted a 20-50 %
  rise in general.
- Consistent with the design: the last metre is steered by the image, so odometry error does not matter there.
