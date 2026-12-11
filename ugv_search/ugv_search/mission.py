"""Search, approach and stop 1.0 m from the red chair. No ROS and no ground truth in here.

States: SEARCH (spin, then explore frontiers), APPROACH (plan to the chair's estimated
position, refreshed from the camera), FINAL (steer by the image alone), DONE.
"""
import math

import cv2
import numpy as np

from . import grid as G
from .follower import MAX_W, blocked_ahead
from .navigator import Navigator
from .tracker import Tracker, best_range, project

CAMERA_X = 0.17       # camera ahead of base_footprint, m
STANDOFF = 1.0        # wanted camera-to-chair distance, m
STOP_AT = 1.06        # stop once the estimate is this close
FINAL_FROM = 2.0      # switch to image steering inside this range
TIME_LIMIT = 118.0
SPIN_W = 0.9
SPIN_EVERY = 3.0      # m driven between spins
LOST_AFTER = 1.0      # s without the target in view during FINAL
DETOUR_FOR = 8.0      # s of planned driving after the straight run to the chair was blocked
SETTLE = 0.6          # s standing still before reporting


def camera_pose(pose):
    return pose[0] + CAMERA_X * math.cos(pose[2]), pose[1] + CAMERA_X * math.sin(pose[2]), pose[2]


def corridor_blocked(angles, ranges):
    """True if the scan shows something in the 0.5 m wide strip up to 0.7 m ahead of the LiDAR."""
    for angle, r in zip(angles, ranges):
        if math.isfinite(r) and 0.1 < r * math.cos(angle) < 0.7 and abs(r * math.sin(angle)) < 0.25:
            return True
    return False


def find_frontier(grid, pose, skip):
    """Nearest free cell that touches unknown space and has room around it, as (x, y)."""
    seen = np.abs(grid.log) > 1e-3
    free = grid.log < -0.1
    unknown = ~seen
    edge = cv2.dilate(unknown.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & free
    edge &= grid.clearance() > 0.5
    rows, cols = np.nonzero(edge)
    best, best_d = None, math.inf
    for r, c in zip(rows[::3], cols[::3]):
        xy = G.to_xy((r, c))
        d = math.dist(xy, pose[:2])
        if d > 0.8 and d < best_d and all(math.dist(xy, s) > 0.8 for s in skip):
            best, best_d = xy, d
    return best


class Mission:
    def __init__(self):
        self.nav = Navigator()
        self.tracker = Tracker()
        self.state, self.status = 'SEARCH', 'RUNNING'
        self.start = None
        self.spin_left, self.driven, self.last_xy = 2 * math.pi, 0.0, None
        self.last_yaw = None
        self.frontier, self.skip = None, []
        self.target_view = None   # (time, range, bearing) from the latest detection of the target
        self.still_since = None
        self.detour_until = -math.inf
        self.log = []

    # ---- helpers
    def _note(self, now, text):
        self.log.append((round(now - self.start, 1), self.state, text))

    def _target_detection(self, target, detections, camera):
        """The current red detection that lies on the target track, or None."""
        best, best_d = None, 0.9
        for d in detections:
            r = best_range(d)
            if not d['red'] or r is None:
                continue
            gap = math.dist(project(camera, d['bearing'], r), target.xy)
            if gap < best_d:
                best, best_d = d, gap
        return best

    def step(self, now, pose, scan, detections=None, camera=None):
        """pose: base (x, y, yaw) in odom. detections/camera only when a new image arrived.

        Returns (v, w, status) with status RUNNING, TARGET_REACHED or TARGET_NOT_FOUND.
        """
        self.start = self.start if self.start is not None else now
        if self.state == 'DONE':
            return 0.0, 0.0, self.status
        if now - self.start > TIME_LIMIT:
            self.state, self.status = 'DONE', 'TARGET_NOT_FOUND'
            return 0.0, 0.0, self.status
        if detections is not None:
            self.tracker.update(now, camera, detections)
        target = self.tracker.target()
        view = self._target_detection(target, detections or [], camera) if target and detections else None
        if view is not None:
            self.target_view = (now, best_range(view), view['bearing'], view['range_floor'] is not None)
            target.xy = project(camera, view['bearing'], best_range(view))

        if target is None:
            self.state = 'SEARCH'
        elif self.state == 'SEARCH':
            self.state = 'APPROACH'
            self._note(now, 'red chair confirmed')
        if self.state == 'APPROACH' and self.target_view and now - self.target_view[0] < LOST_AFTER \
                and self.target_view[1] < FINAL_FROM and now > self.detour_until:
            self.state = 'FINAL'
            self._note(now, 'image steering')
        if self.state == 'FINAL' and (self.target_view is None or now - self.target_view[0] > 4.0):
            self.state = 'APPROACH'
            self.still_since = None
            self._note(now, 'target lost')

        if self.state == 'SEARCH':
            return self._search(now, pose, scan)
        if self.state == 'APPROACH':
            return self._approach(now, pose, scan, target)
        return self._final(now, pose, scan)

    # ---- behaviours
    def _search(self, now, pose, scan):
        if self.last_xy is not None:
            self.driven += math.dist(self.last_xy, pose[:2])
        self.last_xy = pose[:2]
        if self.last_yaw is not None and self.spin_left > 0:
            self.spin_left -= abs(math.remainder(pose[2] - self.last_yaw, math.tau))
        self.last_yaw = pose[2]
        if self.spin_left > 0:
            return 0.0, SPIN_W, 'RUNNING'
        if self.driven > SPIN_EVERY:
            self.spin_left, self.driven = 2 * math.pi, 0.0
            return 0.0, SPIN_W, 'RUNNING'
        if self.frontier is None or math.dist(self.frontier, pose[:2]) < 0.4 or self.nav.unreachable:
            if self.frontier is not None and self.nav.unreachable:
                self.skip.append(self.frontier)
            self.frontier = find_frontier(self.nav.grid, pose, self.skip)
            if self.frontier is None:  # nothing left unexplored: look around again
                self.skip.clear()
                self.spin_left = 2 * math.pi
                return 0.0, SPIN_W, 'RUNNING'
            self._note(now, f'frontier {self.frontier[0]:.1f},{self.frontier[1]:.1f}')
        v, w, _ = self.nav.step(now, pose, scan, self.frontier)
        return v, w, 'RUNNING'

    def _approach(self, now, pose, scan, target):
        cam = camera_pose(pose)
        d = math.dist(cam[:2], target.xy)
        u = ((target.xy[0] - cam[0]) / max(d, 1e-6), (target.xy[1] - cam[1]) / max(d, 1e-6))
        aim = STANDOFF + CAMERA_X + (0.05 if now < self.detour_until else 0.5)
        goal = (target.xy[0] - aim * u[0], target.xy[1] - aim * u[1])
        v, w, arrived = self.nav.step(now, pose, scan, goal)
        if arrived or self.nav.unreachable:  # at the stand-off point but the chair is out of view: look for it
            return 0.0, 0.5, 'RUNNING'
        return v, w, 'RUNNING'

    def _final(self, now, pose, scan):
        t, r, b, floor = self.target_view
        fresh = now - t < LOST_AFTER
        if not fresh:  # chair out of view for a moment: turn towards where it was
            return 0.0, math.copysign(0.4, b), 'RUNNING'
        w = max(-0.8, min(0.8, 2.0 * b))
        if r > 1.3 and corridor_blocked(scan[0], scan[1]):  # something between us and the chair: plan round it
            self.detour_until = now + DETOUR_FOR
            self.state = 'APPROACH'
            self._note(now, 'straight run blocked, planning round it')
            return 0.0, 0.0, 'RUNNING'
        if abs(b) > 0.35:
            return 0.0, w, 'RUNNING'
        if r > STOP_AT:
            self.still_since = None
            if blocked_ahead(scan[0], scan[1]):
                return 0.0, w, 'RUNNING'
            return max(0.05, min(0.2, 0.35 * (r - STANDOFF))), w, 'RUNNING'
        if r < 0.92:  # overshot: back up slowly
            return -0.08, w, 'RUNNING'
        if abs(b) > 0.1:
            return 0.0, w, 'RUNNING'
        self.still_since = self.still_since or now
        if now - self.still_since >= SETTLE:
            self.state, self.status = 'DONE', 'TARGET_REACHED'
            self._note(now, f'reported range {r:.2f} bearing {math.degrees(b):.1f} deg')
        return 0.0, 0.0, self.status
