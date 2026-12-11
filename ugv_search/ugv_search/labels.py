"""Ground-truth chair boxes for a camera pose, from the scene description.

Used to label training images and to score. Never used by the robot at run time.
Points are sampled over every chair part; a point counts if it falls inside the image
and the straight line from the camera to it is not blocked. The label box is the
extent of those points.
"""
import math

import numpy as np

from .chair import parts

WIDTH, HEIGHT = 640, 480
HFOV = 1.20428
FOCAL = WIDTH / 2 / math.tan(HFOV / 2)  # pixels; same horizontally and vertically
CAMERA_Z = 0.30
STEP = 0.025  # spacing of sample points, m


def project(points, camera):
    """points (N, 3) in the world; camera (x, y, yaw). Returns u, v, forward distance."""
    x, y, yaw = camera
    dx, dy = points[:, 0] - x, points[:, 1] - y
    forward = dx * math.cos(yaw) + dy * math.sin(yaw)
    left = -dx * math.sin(yaw) + dy * math.cos(yaw)
    depth = np.where(forward > 0.05, forward, np.nan)
    return (WIDTH / 2 - FOCAL * left / depth,
            HEIGHT / 2 - FOCAL * (points[:, 2] - CAMERA_Z) / depth, forward)


def solids(obj):
    """The boxes and upright cylinders that make up one scene object, in the world."""
    c, s = math.cos(obj['yaw']), math.sin(obj['yaw'])
    if obj['kind'] == 'chair':
        local = [(p[0], p[1], p[2], p[3], p[4], p[5], p[7]) for p in parts()]
    else:
        sx, sy = obj['size'] if obj['kind'] == 'box' else obj['size'] * 2
        local = [(0, 0, obj['height'] / 2, sx, sy, obj['height'], obj['kind'] == 'cylinder')]
    return [(np.array([obj['x'] + c * x - s * y, obj['y'] + s * x + c * y, z]),
             np.array([sx, sy, sz]) / 2, obj['yaw'], is_round)
            for x, y, z, sx, sy, sz, is_round in local]


def surface_points(solid):
    centre, half, yaw, _ = solid  # round legs are thin enough to sample as boxes
    axes = [np.linspace(-h, h, max(2, int(math.ceil(2 * h / STEP)) + 1)) for h in half]
    faces = []
    for fixed in range(3):
        a, b = [i for i in range(3) if i != fixed]
        grid_a, grid_b = np.meshgrid(axes[a], axes[b])
        for side in (-half[fixed], half[fixed]):
            face = np.empty((grid_a.size, 3))
            face[:, a], face[:, b], face[:, fixed] = grid_a.ravel(), grid_b.ravel(), side
            faces.append(face)
    local = np.vstack(faces)
    c, s = math.cos(yaw), math.sin(yaw)
    return centre + local @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def blocked(origin, points, solid):
    """For each point: does the segment origin->point pass through the solid first?"""
    centre, half, yaw, is_round = solid
    c, s = math.cos(yaw), math.sin(yaw)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])  # world -> solid frame (row vectors)
    start = (origin - centre) @ turn
    ray = (points - origin) @ turn
    ray = np.where(np.abs(ray) < 1e-9, 1e-9, ray)
    t0, t1 = (-half - start) / ray, (half - start) / ray
    near, far = np.minimum(t0, t1), np.maximum(t0, t1)
    if is_round:  # replace the x/y slabs by a circle
        a = ray[:, 0] ** 2 + ray[:, 1] ** 2
        b = 2 * (start[0] * ray[:, 0] + start[1] * ray[:, 1])
        disc = b * b - 4 * a * (start[0] ** 2 + start[1] ** 2 - half[0] ** 2)
        root = np.sqrt(np.maximum(disc, 0))
        enter = np.maximum((-b - root) / (2 * a), near[:, 2])
        leave = np.minimum((-b + root) / (2 * a), far[:, 2])
        enter = np.where(disc > 0, enter, np.inf)
    else:
        enter, leave = near.max(axis=1), far.min(axis=1)
    # stop just short of the point, so a surface does not hide its own points
    return (enter < leave) & (enter < 1 - 0.005) & (leave > 1e-6)


def chair_views(objects, camera):
    """One entry per chair: name, visible fraction, box (u0, v0, u1, v1) or None."""
    origin = np.array([camera[0], camera[1], CAMERA_Z])
    everything = [(o['name'], solid) for o in objects for solid in solids(o)]
    views = []
    for obj in objects:
        if obj['kind'] != 'chair':
            continue
        points = np.vstack([surface_points(s) for s in solids(obj)])
        own_hidden = np.zeros(len(points), bool)
        for name, solid in everything:
            if name == obj['name']:
                own_hidden |= blocked(origin, points, solid)
        facing = points[~own_hidden]  # what an unobstructed, unlimited view would show
        u, v, _ = project(facing, camera)
        seen = (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT)
        for name, solid in everything:
            if name != obj['name'] and seen.any():
                seen[seen] = ~blocked(origin, facing[seen], solid)
        box = ((float(u[seen].min()), float(v[seen].min()), float(u[seen].max()),
                float(v[seen].max())) if seen.any() else None)
        gap = np.hypot(points[:, 0] - camera[0], points[:, 1] - camera[1]).min()
        bearing = math.remainder(math.atan2(obj['y'] - camera[1], obj['x'] - camera[0])
                                 - camera[2], math.tau)
        views.append({'name': obj['name'], 'visible': float(seen.sum() / max(len(facing), 1)),
                      'box': box, 'range': float(gap), 'bearing': bearing})
    return views
