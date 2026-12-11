"""A* over the grid, 8-connected. Unknown cells count as free until a scan says otherwise."""
import heapq
import math

import numpy as np

from .grid import CELLS, to_cell, to_xy

ROBOT_RADIUS = 0.27  # circle around the 0.35 x 0.41 m robot
INFLATE = 0.35       # keep the robot centre at least this far from obstacles
COMFORT = 0.55       # closer than this costs extra, so paths stay mid-gap
MOVES = [(dr, dc, math.hypot(dr, dc)) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]


def plan(clearance, start_xy, goal_xy):
    """Return a list of (x, y) from start towards goal.

    If the goal cannot be reached, the path ends at the reachable cell nearest to it.
    A path can never enter the inflated zone. A start already inside it may leave, but only
    through cells that get no closer to the obstacle.
    """
    blocked = (clearance < INFLATE).tolist()
    room = clearance.tolist()
    penalty = (4.0 * np.clip((COMFORT - clearance) / (COMFORT - INFLATE), 0, 1)).tolist()
    start = tuple(int(v) for v in to_cell(*start_xy))
    goal = tuple(int(v) for v in to_cell(*goal_xy))

    def remaining(cell):
        return math.hypot(cell[0] - goal[0], cell[1] - goal[1])

    queue = [(remaining(start), 0.0, start)]
    cost, parent, best = {start: 0.0}, {}, start
    while queue:
        _, so_far, cell = heapq.heappop(queue)
        if so_far > cost[cell]:
            continue
        if remaining(cell) < remaining(best):
            best = cell
        if cell == goal:
            break
        r, c = cell
        for dr, dc, step in MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < CELLS and 0 <= nc < CELLS):
                continue
            if blocked[nr][nc] and not (blocked[r][c] and room[nr][nc] >= room[r][c]):
                continue
            new = so_far + step * (1 + penalty[nr][nc])
            if new < cost.get((nr, nc), math.inf):
                cost[(nr, nc)] = new
                parent[(nr, nc)] = cell
                heapq.heappush(queue, (new + remaining((nr, nc)), new, (nr, nc)))

    path = [best]
    while path[-1] in parent:
        path.append(parent[path[-1]])
    return [to_xy(cell) for cell in reversed(path)]
