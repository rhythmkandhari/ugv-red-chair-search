# Design note: vision-guided search and approach

**Result:** 23 of 24 seeded rooms succeeded (seeds 1000-1023): stopped 1.0 m +-0.07 m from the red chair,
bearing under 15 deg, median 14 s, no collisions. Details: `docs/results_and_failures.md`.

## Pipeline
camera -> **detector** -> **identify (red?)** -> **range + bearing** -> **tracker (votes)** -> **mission** -> wheels.
LiDAR + odometry -> occupancy map -> A* -> follower, used for exploring and avoiding. The LiDAR never
gives chair range or bearing.

## Module choices (chosen / rejected / what would make me switch)

**1. Detector.** Chosen: YOLO11n fine-tuned on 1,716 auto-labelled simulator frames (one class, "chair"),
split by room. Rejected: pretrained YOLO as is (found 75 % of chairs at 1-4 m, 24 % at 4-6 m, 27 % under 1 m);
a colour-blob detector (not allowed, and fooled by the red box and barrel). Evidence: on 10 unseen rooms,
97.5 % precision and 98.3 % recall at 1-4 m. Switch if: the real camera shows different chairs. Then
collect real images and retrain; the pipeline in `ml_pipeline/` repeats in one command per step.

**2. Identify the red chair.** Chosen: HSV test inside the detector's box. Red must be at least half of the
coloured pixels, 50 pixels, and 12 % of the box; pixels shared with another box are ignored. Votes decide, not
one frame (6 votes, 75 % red). Rejected: classifying colour in the detector (needs far more data per colour);
a single-frame decision (one grey chair in front of the red barrel fooled it). Evidence: 95 % F1 on training and
validation frames, 93 % precision and 95 % recall per frame on unseen rooms before the box-share rule, 23 of
24 trials after. Switch if: lighting changes the hue a lot; then use a small learned colour classifier.

**3. Range and bearing.** Chosen: ground contact (row of the chair's feet, camera 0.30 m high), falling back to
known chair height. Bearing from the box centre. Rejected: LiDAR range (forbidden); stereo or depth (no sensor).
Evidence (unseen rooms, median error): floor contact 2-5 cm out to 6 m, known height 9-13 cm and unusable
under 1 m; bearing error under 1.3 deg. Error of floor contact grows with distance squared (about 3 cm per
pixel at 2 m, 26 cm per pixel at 6 m). Switch if: the camera is tilted or the floor is not flat; then use
known height or a learned depth model. Closed-loop ablation (3 rooms): floor contact alone 3 of 3, known height alone 1 of 3, because the chair's top leaves the image inside 1.2 m.

**4. Tracker.** Chosen: chairs kept as points in the odometry frame, merged within 0.7 m, with red votes.
Rejected: a full Kalman filter (odometry drifts about 0.1 deg/s, so old positions go stale and recent
observations should win; an exponential average does that in one line). Switch if: chairs move.

**5. Search, approach, stop.** Chosen: spin 360 deg, explore the nearest frontier, spin every 3 m; once the
red chair is confirmed, plan to 1.7 m away, then steer by the image alone, slowing to a stop at 1.0 m. Image
steering ignores odometry drift for the last two metres. Rejected: driving to a fixed odometry point
(24 deg of heading drift after 2 min put one goal inside a wall). Switch if: the room is large; then add a
better exploration order.

**6. Own navigation instead of Nav2.** Log-odds grid (10 cm), A* with a 0.35 m safety margin, pure pursuit,
and a scan-based last-moment stop. Chosen so every line can be explained and edited live.

## Latency (laptop CPU)
Detector 26-34 ms, colour + range 1 ms, tracker and mission under 1 ms, planner a few ms (worst 228 ms).
Loop median 9.4 Hz against the 5 Hz requirement.

## Known limits
- All rooms share one chair shape and plain colours, so the detector score shows new layouts, not new chair
  designs.
- Ablation (4.3) and stress tests (4.4) used only 3 rooms each, so they show direction, not rates.
  Heavy image noise (sigma 40) failed 3 of 3; 4x odometry error passed 3 of 3. See `docs/results_and_failures.md`.
- Seed 1014 fails: stuck between two obstacles near the chair.
