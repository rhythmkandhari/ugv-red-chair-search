"""Pure pursuit with turn-on-the-spot, plus a last-moment stop from the raw scan."""
import math

LOOKAHEAD = 0.35
MAX_V = 0.4          # the base allows 0.5
MAX_W = 1.2          # the base allows 1.5
TURN_FIRST = 0.7     # rad; above this heading error, rotate before driving


def follow(pose, path):
    """Return (v, w) that steers from pose (x, y, yaw) along path [(x, y), ...]."""
    x, y, yaw = pose
    nearest = min(range(len(path)), key=lambda i: math.hypot(path[i][0] - x, path[i][1] - y))
    target = next((p for p in path[nearest:]
                   if math.hypot(p[0] - x, p[1] - y) >= LOOKAHEAD), path[-1])
    distance = math.hypot(target[0] - x, target[1] - y)
    error = math.remainder(math.atan2(target[1] - y, target[0] - x) - yaw, math.tau)
    if abs(error) > TURN_FIRST:
        return 0.0, max(-MAX_W, min(MAX_W, 2.0 * error))
    v = MAX_V * math.cos(error)
    w = 2 * v * math.sin(error) / max(distance, 0.1)
    return v, max(-MAX_W, min(MAX_W, w))


def blocked_ahead(angles, ranges):
    """True if the scan shows something within 12 cm of the front bumper.

    angles and ranges are in the LiDAR frame, which is 1 cm ahead of the robot centre.
    """
    for angle, r in zip(angles, ranges):
        if math.isfinite(r) and 0.1 < r * math.cos(angle) < 0.29 and abs(r * math.sin(angle)) < 0.23:
            return True
    return False
