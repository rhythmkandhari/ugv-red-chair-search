"""Camera-only perception: find chairs, decide which one is red, estimate range and bearing.

Nothing here reads the LiDAR or any ground truth. Boxes come from the fine-tuned YOLO11n;
colour, range and bearing come from the box and the pixels in it.

Image frame: u to the right, v down, 640 x 480, focal length FOCAL pixels, camera 0.30 m up.
Bearing is positive to the left, like yaw.
"""
import math

import cv2
import numpy as np

from .chair import HEIGHT as CHAIR_HEIGHT
from .labels import CAMERA_Z, FOCAL, HEIGHT, WIDTH

# colour test, thresholds fitted on the training and validation frames (see 07_fit_identification.py)
SATURATED = (110, 35)      # a pixel is "coloured" if saturation > 110 and value > 35 (of 255)
RED_HUE = 8                # red is hue <= 8 or >= 180 - 8 (OpenCV hue runs 0-179)
RED_SHARE = 0.5            # share of coloured pixels that must be red
RED_AREA = 0.12           # red pixels must also cover this share of the box (red seen through a grey chair is small)
RED_PIXELS = 50            # and at least this many red pixels
# known-height range: the box centre line is about this far behind the nearest chair point, m
HEIGHT_OFFSET = 0.05
EDGE = 2                   # a box edge this close to the image border is cut off


def bearing(box):
    """Direction of the box centre, rad, positive to the left."""
    return math.atan2(WIDTH / 2 - (box[0] + box[2]) / 2, FOCAL)


def _planar(depth, box):
    lateral = ((box[0] + box[2]) / 2 - WIDTH / 2) / FOCAL * depth
    return math.hypot(depth, lateral)


def range_ground_contact(box):
    """Range from where the chair's feet meet the floor. None if the feet are cut off."""
    foot = box[3]
    if foot >= HEIGHT - EDGE or foot <= HEIGHT / 2 + 3:
        return None
    return _planar(FOCAL * CAMERA_Z / (foot - HEIGHT / 2), box)


def range_known_height(box, offset=None):
    """Range from the box height, knowing the chair is 0.915 m tall. None if top or feet are cut off."""
    if box[1] <= EDGE or box[3] >= HEIGHT - EDGE:
        return None
    offset = HEIGHT_OFFSET if offset is None else offset
    return max(_planar(FOCAL * CHAIR_HEIGHT / (box[3] - box[1]), box) - offset, 0.0)


def crop_hsv(image_bgr, box, nearer=()):
    """HSV pixels of the box, skipping any area that a nearer chair's box covers.

    A farther chair's box often contains a nearer chair; those pixels belong to the nearer one.
    """
    u0, v0, u1, v1 = (max(int(round(v)), 0) for v in box)
    crop = image_bgr[v0:v1 + 1, u0:u1 + 1]
    if crop.size == 0:
        return np.zeros((0, 3), np.uint8)
    keep = np.ones(crop.shape[:2], bool)
    for n in nearer:
        keep[max(int(n[1]) - v0, 0):max(int(n[3]) + 1 - v0, 0),
             max(int(n[0]) - u0, 0):max(int(n[2]) + 1 - u0, 0)] = False
    return cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[keep]


def colour_counts(hsv):
    """(red pixels, coloured pixels) among Nx3 HSV pixels."""
    coloured = (hsv[:, 1] > SATURATED[0]) & (hsv[:, 2] > SATURATED[1])
    red = coloured & ((hsv[:, 0] <= RED_HUE) | (hsv[:, 0] >= 180 - RED_HUE))
    return int(red.sum()), int(coloured.sum())


def is_red(red, coloured, area=None):
    return (red >= RED_PIXELS and red >= RED_SHARE * coloured
            and (area is None or red >= RED_AREA * area))


class Perception:
    """Detector plus identification and range, one call per frame."""

    def __init__(self, weights, confidence=0.25, size=640):
        from ultralytics import YOLO  # slow import, only needed here
        self.model = YOLO(weights)
        self.confidence, self.size = confidence, size
        self.times = {}

    def process(self, image_bgr):
        """Return one dict per chair box found in a BGR frame."""
        import time
        t0 = time.perf_counter()
        result = self.model.predict(image_bgr, imgsz=self.size, conf=self.confidence,
                                    device='cpu', verbose=False)[0]
        t1 = time.perf_counter()
        found = []
        boxes = result.boxes.xyxy.numpy()
        for k, (box, conf) in enumerate(zip(boxes, result.boxes.conf.numpy())):
            nearer = [o for j, o in enumerate(boxes) if j != k]  # overlap pixels belong to either chair
            red, coloured = colour_counts(crop_hsv(image_bgr, box, nearer))
            found.append({'box': box.tolist(), 'confidence': float(conf), 'red': is_red(red, coloured, max((box[2] - box[0]) * (box[3] - box[1]), 1)),
                          'red_pixels': red, 'coloured_pixels': coloured, 'bearing': bearing(box),
                          'range_floor': range_ground_contact(box),
                          'range_height': range_known_height(box)})
        t2 = time.perf_counter()
        self.times = {'detector_ms': (t1 - t0) * 1000, 'identify_range_ms': (t2 - t1) * 1000}
        return found
