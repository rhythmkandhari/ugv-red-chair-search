# ML pipeline: chair detector (fine-tuned YOLO11n)

| # | Step | Status |
|---|---|---|
| 1 | Data inspection | done: 1,716 frames, 46 rooms, 2,387 boxes, no duplicates |
| 2 | EDA | done: labels checked by eye; 970 frames show the red chair |
| 3 | Define the prediction problem | done: contract below |
| - | Gate A | approved, see line below |
| 4 | Data cleaning | done: 0 unreadable, wrong-size, missing-label or bad-box frames; nothing removed |
| 5 | Data engineering | done: one row per frame already |
| 6 | Split | done: by room, 1016 train / 335 val / 365 test, test fingerprint frozen |
| 7 | Feature engineering | done: none, the detector reads pixels |
| 8 | Preprocessing | done: YOLO resizing and scaling; augmentation on train only |
| - | Gate B | approved, see line below |
| 9 | Baseline | done: COCO YOLO11n, recall 1-4 m 0.75 at precision 0.96 (val) |
| 10 | Training | done: 30 epochs, batch 8, GPU, 10 min; best epoch 29 |
| 11 | Hyperparameter tuning | skipped on purpose: the first configuration met the goal; fewer validation looks |
| 12 | Evaluation | done: AP50 0.997, recall 1-4 m 0.989, precision 0.961 at cut-off 0.2 (val) |
| - | Gate C | approved, see line below |
| 13 | Error analysis | done, validation only |
| 14 | Final test | done: recall 1-4 m 0.983, precision 0.975 on 365 test frames |
| 15 | Deployment | weights saved as ugv_search/models/chair_yolo11n.pt, reload checked; CPU speed to be measured in the robot loop |
| 16 | Monitoring | plan below |

Data: `ml_pipeline/data/chairs` (not in Git), rebuilt with
`python3 ugv_search/tools/make_dataset.py ml_pipeline/data/chairs --seeds 0-45 --views 40`.
Seeds 1000 and above are reserved for closed-loop trials and never used for training.

- Gate A: approved 2026-12-11
- Gate B: approved 2026-12-11
- Gate C: approved 2026-12-11
- Gate D: approved 2026-12-11
- Override: red flag neural-net-small-data - user approved fine-tuning YOLO11n on 1,716 frames 2026-12-11 - reason: transfer learning from COCO weights, checked on rooms never trained on

## Notes and figures

- Baseline already measured (before this pipeline): COCO-pretrained YOLO11n found the single red
  chair in 18 of 30 frames at confidence 0.25, and 0 of 5 at 5 m.
- Figure 01_missingness.png: 4 of 12 columns have missing values; worst is red_visible at 43.5%.
- Figure 02_target_balance.png: red_present=1 is 56.5% of 1,716 rows, so a majority-class dummy scores 56.5%; the minority share is 43.5%.
- Figure 02_distributions.png: Histograms of 10 numeric features; 1 are strongly skewed (red_visible), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with red_present: n_chairs (0.57); anything above 0.95 is a leakage suspect.
- Figure 02_coverage.png: Chairs per frame, red-chair range and box height. Red-chair frames per range bin: {'(0, 1]': 172, '(1, 2]': 229, '(2, 4]': 358, '(4, 6]': 196, '(6, 12]': 15}. Shows whether far and near views are covered.
- Figure 02_height_vs_range.png: Box height falls as 1/range when the chair is fully visible (colour = visible share). Points that break the curve are cut off or hidden, where a known-height range estimate would be wrong.
- Figure 02_label_examples.png: Twelve random frames with their automatic labels, to check that boxes sit on chairs.

## Inspection findings

- Missing values only in the red-chair columns, for frames without the red chair (expected).
- `cam_y` flagged as a leakage suspect by name: false alarm, the model sees pixels only.
- Red-chair frames by range: 0-1 m 172, 1-2 m 229, 2-4 m 358, 4-6 m 196, over 6 m 15 (thin).
- 210 frames have no chair (negatives, many with the red box or barrel).
- Every room uses the same chair shape and floor and wall colours. Test rooms measure new
  layouts, not new appearances.

## Prediction problem (step 3)

- Target: a box around every visible chair, any colour, one class `chair`. Labelled when at
  least 20 % of the chair is visible; frames with a 3-20 % sliver are left out.
- Unit and inputs: one 640x480 RGB frame from the level camera at 0.30 m, nothing else.
- Red versus other colours is decided afterwards from the pixels in the box (module 2).
- Metrics, on rooms never trained on: precision and recall at IoU 0.5, by range (1-2, 2-4,
  4-6 m); mAP50. Then precision and recall for "red chair" after the colour check.
- Goal: precision >= 0.95 and recall >= 0.90 from 1 to 4 m. The confidence threshold is picked on
  validation and favours precision: a false chair can end a trial, a missed frame rarely does.
- Constraint: YOLO11n at 640 px on CPU, under 100 ms per frame.
- Split: by room, about 60/20/20.
- Baseline: COCO-pretrained YOLO11n on the same validation frames.

## Training plan (steps 9-12)

Model rationale:
- traits: images, 1,716 frames (small), grouped by 46 rooms, one class
- baseline: COCO-pretrained YOLO11n "chair" class on the validation rooms
- candidates: YOLO11n fine-tuned from COCO weights, 640 px, up to 30 epochs, early stop after 10
- ruled out: training from scratch (too few images); YOLO11s (slower; only if nano misses the goal); random split by frame (leaks rooms)
- metric: precision and recall at IoU 0.5 by range, plus mAP50

## Results on the validation rooms (335 frames, 9 rooms)

| | COCO YOLO11n | Fine-tuned |
|---|---|---|
| cut-off chosen (precision >= 0.95) | 0.10 | 0.20 |
| precision | 0.963 | 0.961 |
| recall 0-1 m / 1-2 / 2-4 / 4-6 | 0.27 / 0.83 / 0.71 / 0.24 | 1.00 / 1.00 / 0.98 / 1.00 |
| recall 1-4 m | 0.75 | 0.989 |
| AP50 | 0.725 | 0.997 |

- Leakage checks passed: no frame, image file or room shared between splits.
- The validation set chose the last epoch and the cut-off, so these numbers are slightly optimistic.
- First training attempt failed: batch 16 ran out of the 4 GB GPU; batch 8 worked.

## Error analysis (step 13, validation rooms)

- At cut-off 0.25: 501 boxes kept, 14 wrong (precision 0.972). 10 of the 14 overlap a real chair
  (small extra or partial boxes), 2 sit on the red box or barrel, 1 on an obstacle, 1 unexplained.
  Partial boxes matter for range: a box that misses the floor contact point gives a wrong range.
- Misses: 1 of 490 chairs is never found; 3 fall under the cut-off. Chairs under 40 % visible are
  found 95 % of the time (n = 38), all others 99-100 %. Light level makes no difference in the
  0.2-0.8 range tested, so lighting stress tests must go beyond it.
- Calibration: boxes at confidence above 0.9 were all real chairs; below 0.1 almost none were.
- Cut-off fixed on validation before the test set was used: 0.25. The rule "most recall with
  precision >= 0.95" picked 0.2, which passed by 0.011; 0.25 loses almost no recall and gives
  precision 0.972, and a wrong box can end a trial.

## Final test (step 14, 365 frames, 10 rooms, scored once, cut-off 0.25)

| | validation | test |
|---|---|---|
| precision | 0.972 | 0.975 |
| recall 1-4 m | 0.989 | 0.983 |
| recall 0-1 / 1-2 / 2-4 / 4-6 m | 1.00 / 1.00 / 0.98 / 1.00 | 1.00 / 0.99 / 0.98 / 0.99 |
| AP50 | 0.997 | 0.998 |

Test matches validation, so the cut-off and epoch choice did not overfit the validation rooms.
Both look high because every room uses one chair shape and plain colours. The goal (precision
0.95, recall 0.90 from 1 to 4 m) is met; it says nothing about chairs that look different.

## Monitoring and retraining (step 16)

- Watch in closed-loop trials: share of frames with a chair box, box confidence, and how often the
  box is cut off by the image edge. A drop of more than 10 points from the numbers above means the
  scenes have drifted (new lighting, new chair shapes).
- Retrain when recall 1-4 m falls under 0.90 or precision under 0.95 on a fresh set of rooms:
  rebuild with `make_dataset.py` (new seeds), rerun `02_prep.py`, fine-tune from the saved weights,
  and use new test rooms. Seeds 1000 and above stay reserved for closed-loop trials.
- Known gaps to test next: darker and brighter light than 0.2-0.8, image noise, camera tilted down.

## Resume notes

- GPU: kernel 6.8.0-136 has no NVIDIA module; boot 6.8.0-124 from GRUB. Train with
  `conda activate pytorch`.
- ROS tools must run with system Python, with conda deactivated.
- Figure 04_split_by_range.png: Red-chair frames per range and split (1016/335/365 frames, no room shared). Every split covers 0-6 m, so scores by range are meaningful.
- Figure 12_precision_recall.png: Precision against recall as the confidence cut-off moves, on the validation rooms. The fine-tuned curve stays near the top right; the pretrained one loses recall long before precision.
- Figure 12_recall_by_range.png: Share of chairs found by distance, at the cut-off that keeps precision above 0.95. The pretrained model fails at both ends of the range; the fine-tuned one does not.
- Figure 12_learning_curve.png: Loss and score per training pass. Validation loss keeps falling with training loss and the score levels off near 0.99, so the model has not memorised the training rooms.
- Figure 13_calibration.png: How often a box is a real chair, by its confidence. Rising bars mean the confidence can be trusted when choosing a cut-off; 0.25 was chosen where almost all boxes are right.
- Figure 13_recall_slices.png: Chairs found by range, by how much of the chair is visible, and by light level. The lowest bar is where the model is weakest.
- Figure 13_false_positives.png: Wrong boxes above the cut-off (red) next to the true chair boxes (green). These show what the model confuses with a chair.
- Step 14 final test: chair_recall_1_4m=0.9828 (touch 1, 2026-12-11)
