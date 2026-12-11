import math

import numpy as np

from ugv_search.chair import HEIGHT as CHAIR_HEIGHT
from ugv_search.labels import CAMERA_Z, FOCAL, HEIGHT, chair_views, project


def chair(x, y=0.0, yaw=math.pi, name='red_chair'):
    return {'name': name, 'kind': 'chair', 'x': x, 'y': y, 'yaw': yaw, 'size': (0.45, 0.45)}


def box(x, y, sx, sy, height):
    return {'name': 'b', 'kind': 'box', 'x': x, 'y': y, 'yaw': 0.0, 'size': (sx, sy),
            'height': height}


def test_point_on_the_axis_is_in_the_image_centre():
    u, v, _ = project(np.array([[2.0, 0.0, CAMERA_Z]]), (0, 0, 0))
    assert math.isclose(u[0], 320) and math.isclose(v[0], 240)


def test_left_in_the_world_is_left_in_the_image():
    u, _, _ = project(np.array([[2.0, 0.5, CAMERA_Z]]), (0, 0, 0))
    assert u[0] < 320


def test_clear_view_box_matches_chair_size():
    view = chair_views([chair(3.0)], (0, 0, 0))[0]
    assert view['visible'] > 0.95
    nearest = 3.0 - 0.225
    assert math.isclose(view['range'], nearest, abs_tol=0.02)
    # the lowest pixels are the front legs' feet
    assert math.isclose(view['box'][3], HEIGHT / 2 + FOCAL * CAMERA_Z / (3.0 - 0.222), abs_tol=3)
    assert view['box'][1] < HEIGHT / 2 - FOCAL * (CHAIR_HEIGHT - CAMERA_Z) / 3.3


def test_wall_hides_the_chair_and_a_low_box_hides_part():
    hidden = chair_views([chair(3.0), box(1.5, 0, 0.2, 2.0, 1.5)], (0, 0, 0))[0]
    assert hidden['box'] is None and hidden['visible'] == 0
    part = chair_views([chair(3.0), box(1.5, 0, 0.2, 2.0, 0.35)], (0, 0, 0))[0]
    assert 0.2 < part['visible'] < 0.9


def test_chair_behind_the_camera_is_not_seen():
    assert chair_views([chair(-2.0)], (0, 0, 0))[0]['box'] is None
