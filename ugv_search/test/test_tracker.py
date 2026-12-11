import math

from ugv_search.tracker import Tracker, project


def det(bearing, distance, red):
    return {'bearing': bearing, 'range_floor': distance, 'range_height': None, 'red': red}


def test_same_chair_from_two_places_is_one_track_and_needs_votes():
    t, spot = Tracker(), (2.0, 1.0)
    for i, camera in enumerate([(0, 0, 0.3), (0.2, 0, 0.2), (0.4, 0.1, 0.1)] * 2):
        dx, dy = spot[0] - camera[0], spot[1] - camera[1]
        bearing = math.atan2(dy, dx) - camera[2]
        t.update(i, camera, [det(bearing, math.hypot(dx, dy), True)])
        assert (t.target() is not None) == (i >= 5)
    assert len(t.tracks) == 1


def test_one_wrong_frame_does_not_flip_the_target():
    t = Tracker()
    for i in range(6):
        t.update(i, (0, 0, 0), [det(0.0, 2.0, i != 3)])  # frame 3 says "not red"
    assert t.target() is not None and abs(t.target().xy[0] - 2.0) < 0.01


def test_a_grey_chair_is_never_a_target():
    t = Tracker()
    for i in range(10):
        t.update(i, (0, 0, 0), [det(0.0, 3.0, False), det(0.5, 2.0, True)])
    assert len(t.tracks) == 2 and t.target().xy[1] > 0.5


def test_detection_without_range_votes_for_the_track_in_that_direction():
    t = Tracker()
    t.update(0, (0, 0, 0), [det(0.0, 2.0, True)])
    t.update(1, (0, 0, 0), [{'bearing': 0.02, 'range_floor': None, 'range_height': None, 'red': True}])
    assert t.tracks[0].votes == 2
    t.update(2, (0, 0, 0), [{'bearing': 1.0, 'range_floor': None, 'range_height': None, 'red': True}])
    assert t.tracks[0].votes == 2 and len(t.tracks) == 1


def test_project_matches_bearing_convention():
    x, y = project((0, 0, 0), 0.5, 2.0)  # left of straight ahead is +y
    assert y > 0 and abs(math.hypot(x, y) - 2.0) < 1e-9


def test_two_early_red_votes_are_not_enough():
    t = Tracker()
    for i in range(5):
        t.update(i, (0, 0, 0), [det(0.0, 2.0, True)])
    assert t.target() is None
    t.update(5, (0, 0, 0), [det(0.0, 2.0, True)])
    assert t.target() is not None
