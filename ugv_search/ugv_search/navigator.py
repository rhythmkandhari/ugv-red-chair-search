"""Map + plan + follow. No ROS here, so the mission logic can call it directly."""
import math
import time

from .follower import blocked_ahead, follow
from .grid import Grid
from .planner import plan

REPLAN_EVERY = 0.5   # s
ARRIVE = 0.2         # m
NOWHERE_TO_GO = 0.15  # m; path end this close to the robot but short of the goal


class Navigator:
    def __init__(self):
        self.grid = Grid()
        self.path = []
        self.planned_at = -math.inf
        self.plan_ms = []
        self.unreachable = False

    def step(self, now, pose, scan, goal):
        """pose (x, y, yaw), scan (angles, ranges, range_max), goal (x, y), all in odom.

        Returns (v, w, arrived). Sets self.unreachable when no path leads any closer.
        """
        if math.dist(goal, pose[:2]) < ARRIVE:
            return 0.0, 0.0, True
        if now - self.planned_at >= REPLAN_EVERY:
            start = time.perf_counter()
            self.path = plan(self.grid.clearance(), pose[:2], goal)
            self.plan_ms.append((time.perf_counter() - start) * 1000)
            self.planned_at = now
        end = self.path[-1]
        self.unreachable = (math.dist(end, pose[:2]) < NOWHERE_TO_GO
                            and math.dist(end, goal) >= ARRIVE)
        if self.unreachable:
            return 0.0, 0.0, False
        v, w = follow(pose, self.path)
        if v > 0 and blocked_ahead(scan[0], scan[1]):
            v, w = 0.0, 0.6  # always the same way, so it cannot dither
        return v, w, False
