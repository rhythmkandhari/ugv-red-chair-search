"""Chair detection scores by range, the same code for the baseline and the fine-tuned model."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, 'ugv_search')
from ugv_search.labels import chair_views  # noqa: E402
from ugv_search.scene import generate  # noqa: E402

DATA = Path('ml_pipeline/data/chairs')
BINS = [(0, 1), (1, 2), (2, 4), (4, 6), (6, 99)]


def truth(frames, data=DATA):
    """For each frame of the manifest: [(box in pixels, range in m, visible share, chair name), ...]."""
    scenes, out = {}, []
    for row in frames.itertuples():
        scene = scenes.setdefault(row.seed, generate(row.seed))
        views = [v for v in chair_views(scene['objects'], (row.cam_x, row.cam_y, row.cam_yaw))
                 if v['box']]
        boxes = []
        for line in (data / 'labels' / row.image.replace('.png', '.txt')).read_text().splitlines():
            _, x, y, w, h = map(float, line.split())
            box = np.array([(x - w / 2) * 640, (y - h / 2) * 480,
                            (x + w / 2) * 640, (y + h / 2) * 480])
            nearest = min(views, key=lambda v: np.abs(np.array(v['box']) - box).sum())
            boxes.append((box, nearest['range'], nearest['visible'], nearest['name'],
                          nearest['bearing']))
        out.append(boxes)
    return out


def predict(model, frames, chair_class, device=0):
    """For each frame: [(box in pixels, confidence), ...] for the chair class."""
    out = []
    for image in frames.image:
        r = model.predict(str(DATA / 'images' / image), imgsz=640, conf=0.001, iou=0.6,
                          classes=[chair_class], device=device, verbose=False)[0]
        out.append(list(zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())))
    return out


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def match(predictions, truths):
    """Greedy matching, most confident first, at IoU 0.5.

    Returns detections [(confidence, range of the matched chair or None)] and all true ranges.
    """
    detections, ranges = [], []
    for preds, boxes in zip(predictions, truths):
        free = list(range(len(boxes)))
        ranges += [b[1] for b in boxes]
        for box, conf in sorted(preds, key=lambda p: -p[1]):
            best = max(free, key=lambda i: iou(box, boxes[i][0]), default=None)
            if best is not None and iou(box, boxes[best][0]) >= 0.5:
                free.remove(best)
                detections.append((float(conf), boxes[best][1]))
            else:
                detections.append((float(conf), None))
    return detections, ranges


def scores(detections, ranges, threshold):
    """Precision over all kept boxes, recall overall and by range."""
    kept = [r for c, r in detections if c >= threshold]
    hits = [r for r in kept if r is not None]
    row = {'threshold': threshold, 'precision': len(hits) / max(len(kept), 1),
           'recall': len(hits) / len(ranges)}
    for low, high in BINS + [(1, 4)]:
        total = sum(low <= r < high for r in ranges)
        found = sum(low <= r < high for r in hits)
        row[f'recall_{low}-{high}m'] = found / total if total else float('nan')
        row[f'n_{low}-{high}m'] = total
    return row


def ap50(detections, n_true):
    """Area under the precision-recall curve."""
    ordered = sorted(detections, key=lambda d: -d[0])
    hit = np.array([r is not None for _, r in ordered])
    precision = np.cumsum(hit) / np.arange(1, len(hit) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float((envelope * hit).sum() / n_true)


def evaluate(predictions, truths):
    """Table over thresholds, plus AP50 and the threshold chosen by the contract."""
    detections, ranges = match(predictions, truths)
    table = pd.DataFrame([scores(detections, ranges, t) for t in np.arange(0.05, 0.96, 0.05)])
    # the contract: precision >= 0.95 first, then the most chairs found from 1 to 4 m
    good = table[table.precision >= 0.95]
    chosen = (good.loc[good['recall_1-4m'].idxmax()] if len(good)
              else table.loc[table.precision.idxmax()])
    return table, ap50(detections, len(ranges)), chosen
