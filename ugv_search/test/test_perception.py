import math

import numpy as np

from ugv_search.labels import chair_views
from ugv_search.perception import (bearing, colour_counts, crop_hsv, is_red, range_ground_contact,
                                   range_known_height)


def chair(x, y, yaw):
    return {'name': 'c', 'kind': 'chair', 'x': x, 'y': y, 'yaw': yaw, 'size': (0.45, 0.45)}


def test_ground_contact_range_is_close_to_truth_when_feet_are_visible():
    for distance in (1.5, 2.5, 4.0):
        view = chair_views([chair(distance, 0, math.pi)], (0, 0, 0))[0]
        assert abs(range_ground_contact(view['box']) - view['range']) < 0.12 * distance


def test_known_height_range_is_close_to_truth_when_the_whole_chair_is_visible():
    for distance in (2.0, 3.0, 4.5):
        view = chair_views([chair(distance, 0, math.pi)], (0, 0, 0))[0]
        assert abs(range_known_height(view['box']) - view['range']) < 0.2 * distance


def test_methods_refuse_cut_off_boxes():
    assert range_ground_contact([100, 100, 200, 479]) is None
    assert range_known_height([100, 0, 200, 300]) is None


def test_bearing_is_positive_to_the_left():
    assert bearing([0, 100, 100, 200]) > 0 > bearing([540, 100, 640, 200])
    assert abs(bearing([300, 0, 340, 10])) < 1e-9


def test_colour_decision():
    image = np.full((100, 100, 3), 128, np.uint8)
    image[20:60, 20:60] = (10, 10, 200)  # red in BGR
    red, coloured = colour_counts(crop_hsv(image, [10, 10, 70, 70]))
    assert red == coloured > 0 and is_red(red, coloured)
    image[20:60, 20:60] = (200, 10, 10)  # blue
    red, coloured = colour_counts(crop_hsv(image, [10, 10, 70, 70]))
    assert red == 0 and not is_red(red, coloured)
    assert not is_red(0, 0)
    assert is_red(2000, 2000, 10000) and not is_red(2000, 2000, 40000)  # red seen through a grey chair


def test_pixels_under_a_nearer_box_are_not_counted():
    image = np.full((100, 100, 3), 128, np.uint8)
    image[20:60, 20:60] = (10, 10, 200)
    farther, nearer = [10, 10, 70, 70], [15, 15, 65, 65]
    assert colour_counts(crop_hsv(image, farther, [nearer])) == (0, 0)


def test_a_single_box_keeps_its_own_pixels(monkeypatch):
    """Regression: each box once excluded itself, so nothing was ever called red."""
    from ugv_search import perception

    class Result:
        class boxes:
            xyxy = type('A', (), {'numpy': staticmethod(lambda: np.array([[10., 10., 70., 70.]]))})
            conf = type('A', (), {'numpy': staticmethod(lambda: np.array([0.9]))})

    class Model:
        def predict(self, *a, **k):
            return [Result]

    p = perception.Perception.__new__(perception.Perception)
    p.model, p.confidence, p.size = Model(), 0.25, 640
    image = np.full((100, 100, 3), 128, np.uint8)
    image[20:60, 20:60] = (10, 10, 200)
    assert p.process(image)[0]['red']
