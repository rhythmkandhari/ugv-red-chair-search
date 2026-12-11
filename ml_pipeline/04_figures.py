# Step 12 figures from the saved validation scores. Run from the repository root.
import csv
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, 'ml_pipeline')
import guard

runs = {'baseline': 'COCO YOLO11n', 'finetuned': 'fine-tuned'}
tables = {k: pd.read_csv(f'ml_pipeline/runs/{k}_thresholds.csv') for k in runs}
chosen = {k: json.load(open(f'ml_pipeline/{k}_val.json')) for k in runs}

f, ax = plt.subplots(figsize=(6, 4))
for k, label in runs.items():
    ax.plot(tables[k].recall, tables[k].precision, 'o-', ms=3, label=f"{label} (AP50 {chosen[k]['ap50']:.2f})")
ax.axhline(0.95, ls=':', c='grey')
ax.set_xlabel('recall')
ax.set_ylabel('precision')
ax.set_xlim(0, 1.02)
ax.legend()
guard.fig(12, 'precision_recall', f,
          'Precision against recall as the confidence cut-off moves, on the validation rooms. '
          'The fine-tuned curve stays near the top right; the pretrained one loses recall long before precision.')

bins = ['0-1', '1-2', '2-4', '4-6']
f, ax = plt.subplots(figsize=(7, 4))
for i, (k, label) in enumerate(runs.items()):
    ax.bar([j + i * 0.38 for j in range(len(bins))], [chosen[k][f'recall_{b}m'] for b in bins],
           0.38, label=f"{label} (cut-off {chosen[k]['threshold']:.2f})")
ax.axhline(0.90, ls=':', c='grey')
ax.set_xticks([j + 0.19 for j in range(len(bins))], bins)
ax.set_xlabel('range, m')
ax.set_ylabel('recall')
ax.legend(loc='lower right')
guard.fig(12, 'recall_by_range', f,
          'Share of chairs found by distance, at the cut-off that keeps precision above 0.95. '
          'The pretrained model fails at both ends of the range; the fine-tuned one does not.')

rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open('ml_pipeline/runs/yolo11n_640/results.csv'))]
f, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].plot([float(r['train/box_loss']) for r in rows], label='train')
ax[0].plot([float(r['val/box_loss']) for r in rows], label='validation')
ax[0].set_title('box loss')
ax[0].legend()
ax[1].plot([float(r['metrics/mAP50(B)']) for r in rows])
ax[1].set_title('validation mAP50')
guard.fig(12, 'learning_curve', f,
          'Loss and score per training pass. Validation loss keeps falling with training loss and the score '
          'levels off near 0.99, so the model has not memorised the training rooms.')
