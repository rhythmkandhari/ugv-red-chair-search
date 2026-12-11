"""Seeded room: red chair, decoy chairs, red non-chairs and obstacles.

World frame: origin in the middle of the arena, where the robot starts.
generate() is a pure function of the seed, so a seed can be re-run exactly.
Only the scorer may read the object positions it returns.
"""
import math
import random

from .chair import SEAT, chair_sdf
from .world import cylinder_sdf, box_sdf, world_sdf

ARENA = 8.0        # inner side length, m
GAP = 0.75         # smallest gap between objects, or object and wall (robot is 0.41 wide)
START_CLEAR = 0.8  # free radius around the robot's start
CHAIRS = {'red_chair': (0.8, 0.06, 0.05), 'blue_chair': (0.05, 0.1, 0.8),
          'grey_chair': (0.4, 0.4, 0.4)}
OBSTACLE_COLOURS = [(0.45, 0.3, 0.15), (0.1, 0.5, 0.15), (0.75, 0.7, 0.55)]
OBSTACLES = 6


def _object_list(rng):
    """Objects without a position. 'size' is (x, y) for a box and (diameter,) for a cylinder."""
    objects = [{'name': n, 'kind': 'chair', 'size': (SEAT, SEAT), 'colour': c}
               for n, c in CHAIRS.items()]
    objects.append({'name': 'red_box', 'kind': 'box', 'size': (0.4, 0.4), 'height': 0.4,
                    'colour': CHAIRS['red_chair']})
    objects.append({'name': 'red_barrel', 'kind': 'cylinder', 'size': (0.4,), 'height': 0.6,
                    'colour': CHAIRS['red_chair']})
    for i in range(OBSTACLES):
        kind = rng.choice(('box', 'cylinder'))
        size = ((rng.uniform(0.3, 0.8), rng.uniform(0.3, 0.8)) if kind == 'box'
                else (rng.uniform(0.3, 0.6),))
        objects.append({'name': f'obstacle_{i}', 'kind': kind, 'size': size,
                        'height': rng.uniform(0.4, 0.9), 'colour': rng.choice(OBSTACLE_COLOURS)})
    return objects


def radius(obj):
    """Radius of the circle that contains the object."""
    return obj['size'][0] / 2 if obj['kind'] == 'cylinder' else math.hypot(*obj['size']) / 2


def _place(rng, objects):
    placed = []
    for obj in objects:
        r = radius(obj)
        limit = ARENA / 2 - r - GAP
        for _ in range(500):
            x, y = rng.uniform(-limit, limit), rng.uniform(-limit, limit)
            if math.hypot(x, y) < r + START_CLEAR:
                continue
            if all(math.hypot(x - o['x'], y - o['y']) >= r + radius(o) + GAP for o in placed):
                placed.append(dict(obj, x=x, y=y, yaw=rng.uniform(-math.pi, math.pi)))
                break
        else:
            return None
    return placed


def generate(seed):
    rng = random.Random(seed)
    objects = _object_list(rng)
    placed = None
    while placed is None:  # crowded layouts are thrown away and drawn again
        placed = _place(rng, objects)
    return {'seed': seed, 'objects': placed, 'start_yaw': rng.uniform(-math.pi, math.pi),
            'light': rng.uniform(0.2, 0.8)}


def scene_sdf(scene, extra_models=()):
    models = list(extra_models)
    for o in scene['objects']:
        pose = (o['x'], o['y'], o['yaw'])
        if o['kind'] == 'chair':
            models.append(chair_sdf(o['name'], o['colour'], *pose))
        elif o['kind'] == 'box':
            models.append(box_sdf(o['name'], o['colour'], *pose, *o['size'], o['height']))
        else:
            models.append(cylinder_sdf(o['name'], o['colour'], *pose,
                                       o['size'][0] / 2, o['height']))
    half = ARENA / 2 + 0.05
    wall = (0.85, 0.83, 0.8)
    for i, (x, y, sx, sy) in enumerate(((half, 0, 0.1, ARENA + 0.2), (-half, 0, 0.1, ARENA + 0.2),
                                        (0, half, ARENA, 0.1), (0, -half, ARENA, 0.1))):
        models.append(box_sdf(f'wall_{i}', wall, x, y, 0.0, sx, sy, 1.2))
    return world_sdf(models, scene['light'])
