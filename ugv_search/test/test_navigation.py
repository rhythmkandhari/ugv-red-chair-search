import math

import numpy as np

from ugv_search.follower import blocked_ahead, follow
from ugv_search.grid import CELLS, Grid, OCCUPIED, to_cell
from ugv_search.navigator import Navigator
from ugv_search.planner import INFLATE, plan
from ugv_search.scene import GAP, START_CLEAR, generate, radius


def wall(clearance_at):
    """A grid with a wall at x = 1, covering y in [-1, 1]."""
    grid = Grid()
    for y in np.arange(-1, 1.01, 0.05):
        grid.log[to_cell(1.0, y)] = 3.0
    return grid.clearance()


def test_scan_marks_hit_and_frees_the_ray():
    grid = Grid()
    grid.update((0, 0, math.pi / 2), [0.0], [2.0], 5.0)  # facing +y
    assert grid.log[to_cell(0.01, 2.0)] > OCCUPIED
    assert grid.log[to_cell(0.01, 1.0)] < 0


def test_no_return_frees_but_marks_nothing():
    grid = Grid()
    grid.update((0, 0, 0), [0.0], [math.inf], 5.0)
    assert grid.log[to_cell(3.0, 0.0)] < 0 and grid.log.max() <= 0


def test_path_goes_around_a_wall():
    path = plan(wall(0), (0, 0), (2, 0))
    assert math.dist(path[-1], (2, 0)) < 0.1
    assert max(abs(y) for _, y in path) > 1.0 + INFLATE - 0.1
    assert all(math.dist(p, (1.0, y)) >= INFLATE - 0.1 for p in path for y in (-1, 0, 1))


def test_goal_inside_obstacle_gives_closest_reachable_point():
    path = plan(wall(0), (0, 0), (1, 0))
    assert INFLATE - 0.1 <= math.dist(path[-1], (1, 0)) <= INFLATE + 0.2


def test_start_too_close_can_still_leave():
    path = plan(wall(0), (0.8, 0), (-1, 0))
    assert math.dist(path[-1], (-1, 0)) < 0.1


def test_follower_turns_on_the_spot_when_facing_away():
    v, w = follow((0, 0, math.pi), [(0, 0), (1, 0.1)])
    assert v == 0 and w != 0


def test_blocked_ahead_ignores_things_beside_the_robot():
    assert blocked_ahead([0.0], [0.25])
    assert not blocked_ahead([math.pi / 2, math.pi], [0.25, 0.25])


def test_scene_is_repeatable_and_leaves_gaps():
    for seed in range(30):
        objects = generate(seed)['objects']
        assert objects == generate(seed)['objects']
        for i, a in enumerate(objects):
            assert math.hypot(a['x'], a['y']) >= radius(a) + START_CLEAR
            for b in objects[:i]:
                assert math.dist((a['x'], a['y']), (b['x'], b['y'])) >= radius(a) + radius(b) + GAP


def test_grid_size():
    assert Grid().log.shape == (CELLS, CELLS)


def test_start_too_close_never_cuts_through_the_wall():
    path = plan(wall(0), (0.8, 0), (2, 0))
    assert max(abs(y) for _, y in path) > 1.0


def test_unreachable_goal_stops_instead_of_spinning():
    nav = Navigator()
    for y in np.arange(-1, 1.01, 0.05):
        nav.grid.log[to_cell(1.0, y)] = 3.0
    pose = (*plan(nav.grid.clearance(), (0, 0), (1, 0))[-1], 0.0)  # closest reachable point
    assert nav.step(0.0, pose, ([], [], 5.0), (1, 0)) == (0.0, 0.0, False)
    assert nav.unreachable
