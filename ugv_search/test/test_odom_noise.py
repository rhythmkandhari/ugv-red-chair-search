import math

from ugv_search.odom_noise import noisy_step, sample_errors


def run(scale, drift, steps=100, ds=0.1, dt=1.0):
    noisy = prev = (0.0, 0.0, 0.0)
    for i in range(1, steps + 1):
        cur = (i * ds, 0.0, 0.0)
        noisy = noisy_step(noisy, prev, cur, dt, scale, drift)
        prev = cur
    return noisy


def test_scale_error_stretches_distance():
    x, y, _ = run(0.02, 0.0)
    assert math.isclose(x, 10.2) and abs(y) < 1e-9


def test_drift_turns_heading():
    assert math.isclose(run(0.0, 0.001)[2], 0.1)


def test_errors_are_seeded_and_large_enough():
    assert sample_errors(7) == sample_errors(7)
    for seed in range(50):
        assert 0.02 <= abs(sample_errors(seed)[0]) <= 0.03
