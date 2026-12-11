#!/usr/bin/env python3
"""Offline perception test (brief 4.1) on rooms the detector never saw.

    python3 tools/perception_eval.py ml_pipeline/data/perception_test

Per frame: detect, decide red, estimate range and bearing; score against simulator truth.
Runs on the CPU. Writes results/perception/*.
"""
import math
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path[:0] = ['ml_pipeline', 'ugv_search']
import metrics
from ugv_search.perception import Perception

data = Path(sys.argv[1])
out = Path('results/perception')
out.mkdir(parents=True, exist_ok=True)
frames = pd.read_csv(data / 'manifest.csv')
truths = metrics.truth(frames, data)
perception = Perception('ugv_search/models/chair_yolo11n.pt')
perception.process(cv2.imread(str(data / 'images' / frames.image[0])))  # warm-up

rows, timing = [], []
for frame, boxes in zip(frames.itertuples(), truths):
    found = perception.process(cv2.imread(str(data / 'images' / frame.image)))
    timing.append(perception.times)
    free = list(range(len(boxes)))
    for d in sorted(found, key=lambda d: -d['confidence']):
        best = max(free, key=lambda i: metrics.iou(d['box'], boxes[i][0]), default=None)
        hit = best is not None and metrics.iou(d['box'], boxes[best][0]) >= 0.5
        if hit:
            free.remove(best)
        t = boxes[best] if hit else None
        rows.append({'image': frame.image, 'matched': hit, 'says_red': d['red'],
                     'is_red': bool(hit and t[3] == 'red_chair'), 'confidence': d['confidence'],
                     'true_range': t[1] if hit else np.nan, 'visible': t[2] if hit else np.nan,
                     'true_bearing': math.degrees(t[4]) if hit else np.nan,
                     'bearing': math.degrees(d['bearing']), 'range_floor': d['range_floor'],
                     'range_height': d['range_height'],
                     'cut_off': d['box'][3] >= 478 or d['box'][1] <= 2})
    for i in free:  # labelled chairs the detector did not box
        rows.append({'image': frame.image, 'matched': False, 'missed': True,
                     'is_red': boxes[i][3] == 'red_chair', 'says_red': False,
                     'true_range': boxes[i][1], 'visible': boxes[i][2]})
r = pd.DataFrame(rows)
r.to_csv(out / 'detections.csv', index=False)

# identification: the decision "this box is the red chair"
tp = int((r.says_red & r.is_red).sum())
fp = int((r.says_red & ~r.is_red).sum())
fn = int((~r.says_red & r.is_red).sum())
wrong = r[r.says_red & ~r.is_red]
summary = {
    'frames': len(frames), 'red_chairs_labelled': int(r.is_red.sum()),
    'precision': tp / (tp + fp), 'recall': tp / (tp + fn),
    'false_red_on_unmatched_box': int((~wrong.matched).sum()),
    'false_red_on_other_chair': int(wrong.matched.sum()),
    'detector_ms_mean': np.mean([t['detector_ms'] for t in timing]),
    'detector_ms_p95': np.percentile([t['detector_ms'] for t in timing], 95),
    'identify_range_ms_mean': np.mean([t['identify_range_ms'] for t in timing]),
}
good = r[r.is_red & r.matched]
bins = [(0, 1), (1, 2), (2, 4), (4, 6), (6, 99)]
table = []
for low, high in bins:
    b = good[(good.true_range >= low) & (good.true_range < high)]
    row = {'range_m': f'{low}-{high}', 'n': len(b)}
    for name in ('floor', 'height'):
        est = b['range_' + name]
        err = (est - b.true_range).abs()
        row[f'{name}_available'] = est.notna().mean() if len(b) else np.nan
        row[f'{name}_median_abs_err_m'] = err.median()
        row[f'{name}_p90_abs_err_m'] = err.quantile(0.9)
    row['bearing_median_abs_err_deg'] = (b.bearing - b.true_bearing).abs().median()
    row['bearing_p90_abs_err_deg'] = (b.bearing - b.true_bearing).abs().quantile(0.9)
    table.append(row)
table = pd.DataFrame(table)
table.to_csv(out / 'range_bearing_by_bin.csv', index=False)
pd.Series(summary).to_csv(out / 'summary.csv', header=False)
pd.set_option('display.width', 200)
print(pd.Series(summary).round(3).to_string())
print(table.round(3).T.to_string())

f, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for a, name, title in zip(ax, ('floor', 'height'), ('ground contact', 'known height')):
    ok = good[good['range_' + name].notna()]
    a.scatter(ok.true_range, ok['range_' + name] - ok.true_range, s=8, c=ok.visible)
    a.axhline(0, c='k', lw=0.5)
    a.set_title(title)
    a.set_xlabel('true range, m')
ax[0].set_ylabel('estimated - true range, m')
ax[0].set_ylim(-1.5, 1.5)
f.savefig(out / 'range_error.png', dpi=120, bbox_inches='tight')
