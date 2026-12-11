# Step 13: why the fine-tuned model is wrong, on the VALIDATION rooms only.
# Run from the repository root in the pytorch env:  python ml_pipeline/05_error_analysis.py
import os
import sys
from collections import Counter
from pathlib import Path

os.environ['YOLO_OFFLINE'] = 'true'

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

sys.path.insert(0, 'ml_pipeline')
sys.path.insert(0, 'ugv_search')
import guard
import metrics
from ugv_search.labels import project, solids, surface_points
from ugv_search.scene import generate

CUTOFF = 0.25
frames = pd.read_csv(metrics.DATA / 'manifest.csv')
listed = Path(metrics.DATA / 'val.txt').read_text().split()
val = frames[('./images/' + frames.image).isin(listed)].reset_index(drop=True)
model = YOLO('ml_pipeline/runs/yolo11n_640/weights/best.pt')
truths = metrics.truth(val)
preds = [[(b, c) for b, c in p if c >= 0.001] for p in metrics.predict(model, val, 0)]


def other_object_boxes(row):
    """Boxes of the red box, barrel and obstacles in this frame, ignoring hiding."""
    out = []
    for o in generate(row.seed)['objects']:
        if o['kind'] == 'chair':
            continue
        u, v, _ = project(np.vstack([surface_points(s) for s in solids(o)]),
                          (row.cam_x, row.cam_y, row.cam_yaw))
        u, v = u[np.isfinite(u)], v[np.isfinite(v)]
        if len(u) and u.max() > 0 and u.min() < 640:
            out.append((o['name'], [max(u.min(), 0), max(v.min(), 0), min(u.max(), 640), min(v.max(), 480)]))
    return out


tp, fp, fn = [], [], []
for i, row in enumerate(val.itertuples()):
    free = list(range(len(truths[i])))
    for box, conf in sorted(preds[i], key=lambda p: -p[1]):
        best = max(free, key=lambda k: metrics.iou(box, truths[i][k][0]), default=None)
        if best is not None and metrics.iou(box, truths[i][best][0]) >= 0.5:
            free.remove(best)
            tp.append((conf, truths[i][best]))
        elif conf >= CUTOFF:
            fp.append((i, box, conf))
    fn += [(i, truths[i][k]) for k in free]

# false positives at the cut-off: what are they?
causes = []
for i, box, conf in fp:
    near_chair = max((metrics.iou(box, t[0]) for t in truths[i]), default=0)
    others = [(metrics.iou(box, b), n) for n, b in other_object_boxes(val.iloc[i])]
    best_other = max(others, default=(0, ''))
    if near_chair >= 0.1:
        causes.append('second or partial box on a real chair')
    elif best_other[0] >= 0.3:
        causes.append('on ' + ('a red object' if best_other[1].startswith('red') else 'an obstacle'))
    else:
        causes.append('no clear cause')
print(f'kept boxes {sum(c >= CUTOFF for c, _ in tp) + len(fp)}, false positives {len(fp)}:', dict(Counter(causes)))

# missed chairs by cause
missed = [(t[1], t[2], i) for i, t in fn]
print(f'missed chairs at any confidence {len(fn)} of {sum(len(t) for t in truths)};',
      'not found above the cut-off:',
      sum(c < CUTOFF for c, _ in tp) + len(fn))
rows = []
for i, row in enumerate(val.itertuples()):
    for t in truths[i]:
        found = any(t is u and c >= CUTOFF for c, u in tp)
        rows.append({'range': t[1], 'visible': t[2], 'light': row.light, 'found': found})
s = pd.DataFrame(rows)
s['visible_bin'] = pd.cut(s.visible, [0, 0.4, 0.7, 1.01], labels=['<40%', '40-70%', '>70%'])
s['light_bin'] = pd.cut(s.light, [0, 0.4, 0.6, 1], labels=['dim', 'mid', 'bright'])
s['range_bin'] = pd.cut(s.range, [0, 1, 2, 4, 6, 12], labels=['0-1', '1-2', '2-4', '4-6', '6+'])
for col in ('visible_bin', 'light_bin', 'range_bin'):
    print(s.groupby(col, observed=True).found.agg(['mean', 'count']).round(3).T)

# calibration: of the boxes with confidence in a band, how many are right?
detections = [(c, 1) for c, _ in tp] + [(c, 0) for _, _, c in
                                         [(i, b, c) for i, b, c in fp]]
detections += [(c, 0) for i, p in enumerate(preds) for b, c in p
               if c < CUTOFF and not any(metrics.iou(b, t[0]) >= 0.5 for t in truths[i])]
d = pd.DataFrame(detections, columns=['conf', 'right'])
d['band'] = pd.cut(d.conf, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
cal = d.groupby('band', observed=True).right.agg(['mean', 'count'])
print(cal.round(3).T)

f, ax = plt.subplots(figsize=(5, 4))
ax.bar(range(len(cal)), cal['mean'])
ax.set_xticks(range(len(cal)), [str(b) for b in cal.index], rotation=30)
ax.set_xlabel('confidence band')
ax.set_ylabel('share of boxes that are real chairs')
guard.fig(13, 'calibration', f,
          'How often a box is a real chair, by its confidence. Rising bars mean the confidence can be '
          f'trusted when choosing a cut-off; {CUTOFF} was chosen where almost all boxes are right.')

f, ax = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
for a, col in zip(ax, ('range_bin', 'visible_bin', 'light_bin')):
    g = s.groupby(col, observed=True).found.agg(['mean', 'count'])
    a.bar(range(len(g)), g['mean'])
    a.set_xticks(range(len(g)), [f'{k}\nn={n}' for k, n in zip(g.index, g['count'])])
    a.set_title(col.replace('_bin', ''))
ax[0].set_ylabel('share of chairs found')
guard.fig(13, 'recall_slices', f,
          'Chairs found by range, by how much of the chair is visible, and by light level. '
          'The lowest bar is where the model is weakest.')

picks = fp[:8]
f, ax = plt.subplots(2, 4, figsize=(13, 5.5))
for a, (i, box, conf) in zip(ax.ravel(), picks):
    a.imshow(cv2.imread(str(metrics.DATA / 'images' / val.image[i]))[:, :, ::-1])
    for t in truths[i]:
        a.add_patch(plt.Rectangle((t[0][0], t[0][1]), t[0][2] - t[0][0], t[0][3] - t[0][1],
                                  fill=False, ec='lime'))
    a.add_patch(plt.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, ec='red', lw=2))
    a.set_title(f'{val.image[i][:-4]}  conf {conf:.2f}', fontsize=8)
    a.axis('off')
for a in ax.ravel()[len(picks):]:
    a.axis('off')
guard.fig(13, 'false_positives', f,
          'Wrong boxes above the cut-off (red) next to the true chair boxes (green). '
          'These show what the model confuses with a chair.')
