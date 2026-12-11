"""Gap between the robot outline and objects or walls, from ground truth (scoring only)."""
import math

from .scene import ARENA

# robot outline relative to base_footprint (x forward, y left), m
OUTLINE = [(x / 100, y / 100) for x in range(-18, 19, 3) for y in (-20.5, 20.5)] + \
          [(x, y / 100) for x in (-0.176, 0.175) for y in range(-20, 21, 3)]


def clearance(robot, objects):
    """Smallest gap between the robot outline and any object or wall, m."""
    x, y, yaw = robot
    c, s = math.cos(yaw), math.sin(yaw)
    best = math.inf
    for lx, ly in OUTLINE:
        px, py = x + c * lx - s * ly, y + s * lx + c * ly
        best = min(best, ARENA / 2 - abs(px), ARENA / 2 - abs(py))
        for o in objects:
            dx, dy = px - o['x'], py - o['y']
            if o['kind'] == 'cylinder':
                d = math.hypot(dx, dy) - o['size'][0] / 2
            else:  # box in the object's own frame
                co, so = math.cos(o['yaw']), math.sin(o['yaw'])
                qx = abs(co * dx + so * dy) - o['size'][0] / 2
                qy = abs(-so * dx + co * dy) - o['size'][1] / 2
                d = math.hypot(max(qx, 0), max(qy, 0)) + min(max(qx, qy), 0)
            best = min(best, d)
    return best
