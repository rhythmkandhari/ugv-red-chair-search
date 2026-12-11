# Steps 4-8: check the data, split it by room, write the files YOLO reads.
# Run from the repository root:  python ml_pipeline/02_prep.py
# Running it again re-draws the same split; do not run it after the final test.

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

DATA = Path('ml_pipeline/data/chairs').resolve()
df = pd.read_csv(DATA / 'manifest.csv')

# %% 4. cleaning: every rule counts what it would remove; nothing is edited by hand
unreadable, wrong_size, missing_label, bad_box, mismatch = 0, 0, 0, 0, 0
for row in df.itertuples():
    image = cv2.imread(str(DATA / 'images' / row.image))
    label = DATA / 'labels' / row.image.replace('.png', '.txt')
    unreadable += image is None
    wrong_size += image is not None and image.shape != (480, 640, 3)
    if not label.exists():
        missing_label += 1
        continue
    lines = [line.split() for line in label.read_text().splitlines()]
    mismatch += len(lines) != row.n_chairs
    for _, x, y, w, h in (map(float, line) for line in lines):
        bad_box += not (w > 0 and h > 0 and x - w / 2 >= -1e-3 and x + w / 2 <= 1.001
                        and y - h / 2 >= -1e-3 and y + h / 2 <= 1.001)
print(f'rows {len(df)} | unreadable {unreadable} | wrong size {wrong_size} | '
      f'missing label {missing_label} | box outside image {bad_box} | count mismatch {mismatch}')
assert not (unreadable or wrong_size or missing_label or bad_box or mismatch)

# %% 5. engineering: the table is already one row per frame
assert df.image.is_unique

# %% 6. split by room
train, val, test = guard.split(df, target='red_present', group_col='seed')
splits = {'train': train, 'val': val, 'test': test}
assert not (set(train.seed) & set(val.seed) or set(train.seed) & set(test.seed)
            or set(val.seed) & set(test.seed))

# %% 7-8. no hand-made features; YOLO resizes and normalises, augments the training set only
for name, part in splits.items():
    (DATA / f'{name}.txt').write_text(''.join(f'./images/{image}\n' for image in part.image))
    print(f'{name}: {len(part)} frames, rooms {sorted(part.seed.unique())}, '
          f'red chair in {int(part.red_present.sum())}')
(DATA / 'chairs.yaml').write_text(
    f'path: {DATA}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: chair\n')

bins, labels = [0, 1, 2, 4, 6, 12], ['0-1', '1-2', '2-4', '4-6', '6+']
table = pd.DataFrame({name: pd.cut(part.red_range, bins, labels=labels).value_counts(sort=False)
                      for name, part in splits.items()})
print(table)
ax = table.plot.bar(figsize=(8, 4), rot=0)
ax.set_xlabel('range to red chair, m')
ax.set_ylabel('frames')
guard.fig(4, 'split_by_range', ax,
          f'Red-chair frames per range and split ({len(train)}/{len(val)}/{len(test)} frames, '
          'no room shared). Every split covers 0-6 m, so scores by range are meaningful.')
