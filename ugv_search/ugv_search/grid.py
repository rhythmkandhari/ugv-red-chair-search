"""Occupancy grid in the odometry frame, built from LiDAR scans.

Cells hold log-odds. The values are clipped to a small range so that new scans
overrule old ones quickly: odometry drifts, so old evidence slowly goes wrong.
"""
import cv2
import numpy as np

RES = 0.1           # m per cell
HALF = 10.0         # the grid covers +-HALF around the odometry origin
CELLS = int(2 * HALF / RES)
HIT, MISS = 0.9, -0.35
LOW, HIGH = -2.0, 3.0
OCCUPIED = 0.5
LIDAR_X = 0.01      # LiDAR position ahead of base_footprint, m


def to_cell(x, y):
    """World (x, y) -> (row, col). Works on numbers and arrays."""
    return (np.floor((np.asarray(y) + HALF) / RES).astype(int),
            np.floor((np.asarray(x) + HALF) / RES).astype(int))


def to_xy(cell):
    """Centre of a (row, col) cell."""
    return (cell[1] + 0.5) * RES - HALF, (cell[0] + 0.5) * RES - HALF


def _mask(x, y):
    rows, cols = to_cell(x, y)
    inside = (rows >= 0) & (rows < CELLS) & (cols >= 0) & (cols < CELLS)
    mask = np.zeros((CELLS, CELLS), bool)
    mask[rows[inside], cols[inside]] = True
    return mask


class Grid:
    def __init__(self):
        self.log = np.zeros((CELLS, CELLS), np.float32)

    def update(self, pose, angles, ranges, range_max):
        """pose = (x, y, yaw) of base_footprint when the scan was taken."""
        x, y, yaw = pose
        ox, oy = x + LIDAR_X * np.cos(yaw), y + LIDAR_X * np.sin(yaw)
        ranges = np.asarray(ranges, float)
        hit = np.isfinite(ranges) & (ranges < range_max - 0.05)
        reach = np.where(hit, ranges, range_max - 0.05)
        direction = yaw + np.asarray(angles, float)

        steps = np.arange(0.1, range_max, RES / 2)
        free = steps[None, :] < (reach - RES)[:, None]
        fx = (ox + np.cos(direction)[:, None] * steps)[free]
        fy = (oy + np.sin(direction)[:, None] * steps)[free]
        hits = _mask(ox + np.cos(direction[hit]) * ranges[hit],
                     oy + np.sin(direction[hit]) * ranges[hit])
        # each cell changes once per scan, and a hit wins over a pass-through
        self.log[_mask(fx, fy) & ~hits] += MISS
        self.log[hits] += HIT
        np.clip(self.log, LOW, HIGH, out=self.log)

    def clearance(self):
        """Distance in metres from every cell to the nearest occupied cell."""
        free = (self.log <= OCCUPIED).astype(np.uint8)
        return cv2.distanceTransform(free, cv2.DIST_L2, 5) * RES
