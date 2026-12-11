# Steps 9-11: baseline, then fine-tune YOLO11n, both judged on the validation rooms only.
# Run from the repository root, in the pytorch conda env:
#   python ml_pipeline/03_model.py baseline
#   python ml_pipeline/03_model.py train

# %% setup
import json
import os
import sys
from pathlib import Path

os.environ['YOLO_OFFLINE'] = 'true'  # never download weights or fonts

import pandas as pd
from ultralytics import YOLO

sys.path.insert(0, 'ml_pipeline')
import metrics

PRETRAINED = 'ugv_search/models/yolo11n.pt'
RUNS = Path('ml_pipeline/runs').resolve()
frames = pd.read_csv(metrics.DATA / 'manifest.csv')
listed = Path(metrics.DATA / 'val.txt').read_text().split()
val = frames[('./images/' + frames.image).isin(listed)].reset_index(drop=True)


def report(name, model, chair_class):
    table, ap, chosen = metrics.evaluate(metrics.predict(model, val, chair_class),
                                         metrics.truth(val))
    RUNS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RUNS / f'{name}_thresholds.csv', index=False)
    result = {'model': name, 'frames': len(val), 'ap50': round(ap, 4),
              **{k: round(float(v), 4) for k, v in chosen.items()}}
    Path(f'ml_pipeline/{name}_val.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    print(table[table.threshold.round(2).isin([0.25, 0.5])].T)


if sys.argv[1] == 'baseline':
    # %% 9. baseline: COCO-pretrained, its "chair" class
    report('baseline', YOLO(PRETRAINED), chair_class=56)
else:
    # %% 10. fine-tune
    model = YOLO(PRETRAINED)
    model.train(data=str((metrics.DATA / 'chairs.yaml').resolve()), imgsz=640, epochs=30,
                patience=10, batch=8, device=0, workers=4, seed=0, hsv_v=0.5,  # 16 ran out of the 4 GB
                amp=False,  # the mixed-precision self-check wants to download a model
                project=str(RUNS), name='yolo11n_640', exist_ok=True)
    report('finetuned', YOLO(str(RUNS / 'yolo11n_640' / 'weights' / 'best.pt')), chair_class=0)
