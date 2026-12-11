# Step 14: the one scoring of the frozen test rooms. Run once, from the repository root, in the
# pytorch env:  python ml_pipeline/06_final_test.py
import json
import os
import sys
from pathlib import Path

os.environ['YOLO_OFFLINE'] = 'true'

import numpy as np
import pandas as pd
from ultralytics import YOLO

sys.path.insert(0, 'ml_pipeline')
import guard
import metrics

CUTOFF = 0.25  # fixed on the validation rooms, see PIPELINE.md
frames = pd.read_csv(metrics.DATA / 'manifest.csv')
listed = Path(metrics.DATA / 'test.txt').read_text().split()
test = frames[('./images/' + frames.image).isin(listed)].reset_index(drop=True)
model = YOLO('ml_pipeline/runs/yolo11n_640/weights/best.pt')


def predict(features):
    out = np.empty(len(features), object)
    out[:] = metrics.predict(model, features, 0)
    return out


def chair_recall_1_4m(_, predictions):
    detections, ranges = metrics.match(list(predictions), metrics.truth(test))
    row = metrics.scores(detections, ranges, CUTOFF)
    row['ap50'] = metrics.ap50(detections, len(ranges))
    row['frames'] = len(test)
    Path('ml_pipeline/test_final.json').write_text(
        json.dumps({k: round(float(v), 4) for k, v in row.items()}, indent=2) + '\n')
    print(json.dumps({k: round(float(v), 4) for k, v in row.items()}, indent=2))
    return row['recall_1-4m']


guard.final_test(predict, test, target='red_present', metric_fn=chair_recall_1_4m)
