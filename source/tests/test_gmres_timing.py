"""Time early and late GMRES work in comparable groups."""
from aero2d.rans import _linear_timing_windows


def sample(attempt, steps, retry=False, order=2):
    return dict(attempt=attempt, steps=steps, retried=retry, order=order,
                cfl=5.0 * steps, iteration_seconds=0.5 * steps, linear_seconds=0.4 * steps)


def test_linear_windows_omit_first_solve_and_tolerate_skipped_attempts():
    assert _linear_timing_windows([]) == []
    assert _linear_timing_windows([sample(1, 200)]) == []
    recent, = _linear_timing_windows([sample(1, 200), sample(3, 5), sample(4, 9, True)])
    assert (recent["position"], recent["first"], recent["last"], recent["count"]) == ("recent", 3, 4, 2)
    assert recent["steps"] == 7
    assert recent["retries"] == 1
    assert recent["iteration_seconds"] == 3.5


def test_linear_windows_keep_early_and_late_work_disjoint():
    early, recent = _linear_timing_windows(
        [sample(1, 200)] + [sample(i, 4, order=1) for i in range(2, 12)]
        + [sample(i, 60, i > 24) for i in range(20, 30)])
    assert early["position"] == "early"
    assert (early["first"], early["last"], early["orders"]) == (2, 11, [1])
    assert early["steps"] == 4 and early["cfl"] == 20
    assert recent["position"] == "recent"
    assert (recent["first"], recent["last"], recent["orders"]) == (20, 29, [2])
    assert recent["steps"] == 60 and recent["retries"] == 5
    assert recent["linear_seconds"] == 24
