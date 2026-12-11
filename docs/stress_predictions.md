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
