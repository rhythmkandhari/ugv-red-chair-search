# Fit the colour test and the known-height offset on the TRAINING and VALIDATION frames only.
# Run from the repository root:  python3 ml_pipeline/07_fit_identification.py
import itertools
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path[:0] = ['ml_pipeline', 'ugv_search']
import metrics
from ugv_search import perception

frames = pd.read_csv(metrics.DATA / 'manifest.csv')
test = set(Path(metrics.DATA / 'test.txt').read_text().split())
fit = frames[~(('./images/' + frames.image).isin(test))].reset_index(drop=True)
print('fitting on', len(fit), 'frames from', fit.seed.nunique(), 'rooms; test rooms not read')

rows = []
for row, boxes in zip(fit.itertuples(), metrics.truth(fit)):
    image = cv2.imread(str(metrics.DATA / 'images' / row.image))
    for box, distance, visible, name, _ in boxes:
        nearer = [b[0] for b in boxes if b[0] is not box]
        rows.append({'area': max((box[2] - box[0]) * (box[3] - box[1]), 1), 'name': name, 'visible': visible, 'range': distance, 'box': box,
                     'hsv': perception.crop_hsv(image, box, nearer)})
print(len(rows), 'chair boxes;', sum(r['name'] == 'red_chair' for r in rows), 'are the red chair')

best = None
for sat, share, pixels, area in itertools.product((110, 140), (0.5, 0.7), (50,), (0.0, 0.03, 0.05, 0.08, 0.12, 0.16, 0.2)):
    tp = fp = fn = 0
    for r in rows:
        h, s, v = r['hsv'].T
        coloured = (s > sat) & (v > 35)
        red = (coloured & ((h <= perception.RED_HUE) | (h >= 180 - perception.RED_HUE))).sum()
        says, truth = red >= pixels and red >= share * coloured.sum() and red >= area * r['area'], r['name'] == 'red_chair'
        tp += says and truth
        fp += says and not truth
        fn += (not says) and truth
    f1 = 2 * tp / (2 * tp + fp + fn)
    if best is None or f1 > best[0]:
        best = (f1, sat, share, pixels, area, tp, fp, fn)
print('best colour test: F1 %.4f saturation>%d red share>=%.1f red pixels>=%d box share>=%.2f (tp %d, fp %d, fn %d)' % best)

sat, share, pixels, area = best[1:5]
wrong = Counter()
for r in rows:
    h, s, v = r['hsv'].T
    coloured = (s > sat) & (v > 35)
    red = (coloured & ((h <= 8) | (h >= 172))).sum()
    says, truth = red >= pixels and red >= share * coloured.sum() and red >= area * r['area'], r['name'] == 'red_chair'
    if says != truth:
        wrong[('called red: ' if says else 'missed red: ') + r['name']] += 1
print('mistakes:', dict(wrong))

# range methods against the true nearest-point range, chairs more than 90 % visible
for name, method in (('floor', perception.range_ground_contact),
                     ('height', lambda b: perception.range_known_height(b, 0.0))):
    e = np.array([method(r['box']) - r['range'] for r in rows
                  if r['visible'] > 0.9 and method(r['box']) is not None])
    print(f'{name}: {len(e)} boxes, median error {np.median(e):+.3f} m, '
          f'median |error| after removing that bias {np.median(np.abs(e - np.median(e))):.3f} m')
