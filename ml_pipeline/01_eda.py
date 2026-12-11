# Steps 1-3: inspect and explore the labelled chair images. Reads only; changes no data.
# Run from the repository root:  python ml_pipeline/01_eda.py
# (marimo is not installed here, so this is a plain script with cell markers.)

# %% load
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, 'ml_pipeline')
import guard

DATA = Path('ml_pipeline/data/chairs')
df = pd.read_csv(DATA / 'manifest.csv')

boxes = []
for name, seed in zip(df.image, df.seed):
    for line in (DATA / 'labels' / name.replace('.png', '.txt')).read_text().split('\n'):
        if line:
            _, x, y, w, h = map(float, line.split())
            boxes.append((name, seed, x * 640, y * 480, w * 640, h * 480))
boxes = pd.DataFrame(boxes, columns=['image', 'seed', 'x', 'y', 'w', 'h'])

# %% 1. inspection
profile = guard.profile(df, target='red_present', group_col='seed')
print('rows x cols', df.shape, '| rooms', df.seed.nunique())
print('missing fraction:\n', df.isna().mean()[lambda s: s > 0].round(3))
print('duplicate rows', int(df.duplicated().sum()))
hashes = [hash(cv2.imread(str(DATA / 'images' / n)).tobytes()) for n in df.image]
print('duplicate images', len(hashes) - len(set(hashes)))
print('labelled boxes', len(boxes), '| frames with no chair', int((df.n_chairs == 0).sum()))
bad = boxes[(boxes.w < 1) | (boxes.h < 1) | (boxes.w > 640.5) | (boxes.h > 480.5)]
print('degenerate boxes', len(bad), '| boxes under 12 px tall', int((boxes.h < 12).sum()))
print('red chair present', int(df.red_present.sum()), 'of', len(df))
print('leakage suspects', profile['leakage_suspects'])

# %% 2. figures
guard.eda_figures(df, target='red_present')

f, ax = plt.subplots(1, 3, figsize=(13, 3.5))
ax[0].hist(df.n_chairs, bins=np.arange(-0.5, 4.5), rwidth=0.8)
ax[0].set_xlabel('chairs labelled in the frame')
ax[1].hist(df.red_range.dropna(), bins=np.arange(0, 11, 0.5))
ax[1].set_xlabel('range to red chair, m')
ax[2].hist(boxes.h, bins=30)
ax[2].set_xlabel('box height, px')
counts = pd.cut(df.red_range, [0, 1, 2, 4, 6, 12]).value_counts().sort_index()
guard.fig(2, 'coverage', f,
          f'Chairs per frame, red-chair range and box height. Red-chair frames per range bin: '
          f'{ {str(k): int(v) for k, v in counts.items()} }. Shows whether far and near views are covered.')

f, ax = plt.subplots(figsize=(6, 4))
red = df[df.red_present == 1]
ax.scatter(red.red_range, red.red_box_h, c=red.red_visible, s=8)
ax.set_xlabel('range, m')
ax.set_ylabel('box height, px')
guard.fig(2, 'height_vs_range', f,
          'Box height falls as 1/range when the chair is fully visible (colour = visible share). '
          'Points that break the curve are cut off or hidden, where a known-height range '
          'estimate would be wrong.')

picks = df.sample(12, random_state=0)
f, ax = plt.subplots(3, 4, figsize=(13, 7.5))
for a, name in zip(ax.ravel(), picks.image):
    a.imshow(cv2.imread(str(DATA / 'images' / name))[:, :, ::-1])
    for b in boxes[boxes.image == name].itertuples():
        a.add_patch(plt.Rectangle((b.x - b.w / 2, b.y - b.h / 2), b.w, b.h, fill=False, ec='lime'))
    a.axis('off')
guard.fig(2, 'label_examples', f,
          'Twelve random frames with their automatic labels, to check that boxes sit on chairs.')
print('done')
