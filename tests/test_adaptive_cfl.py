import pytest

from aero2d.rans import _AdaptiveCFL


def _update(controller, cfl, ratio, *, order=2, steps=3, retried=False, scale=1.0, ceiling=3000.0):
    controller.applied(order, cfl, 1.0, steps=steps, retried=retried,
                       linear_residual=0.01, scale=scale)
    return controller.next(cfl, ceiling, ratio, order)


def test_growth_uses_accepted_steps_and_stops_on_moderate_plateau():
    ctl = _AdaptiveCFL(start=5.0, growth=1.25, gmres_iter=60)
    cfl = 5.0
    for _ in range(10):
        assert ctl.next(cfl, 3000.0, 0.1, 2) == (cfl, None)
    for _ in range(12):
        cfl, reason = _update(ctl, cfl, 0.9)
        assert reason is None
    assert 40 < cfl < 100
    for _ in range(5):
        cfl, _ = _update(ctl, cfl, 1.0)
    for _ in range(20):
        assert _update(ctl, cfl, 1.0) == (cfl, None)


def test_expensive_step_has_to_repeat_and_recovery_needs_confirmation():
    ctl = _AdaptiveCFL(start=5.0, growth=1.25, gmres_iter=60)
    cfl, reason = _update(ctl, 200.0, 0.95, steps=24)
    assert cfl == 200 and reason is None
    # A fallback is expensive even when it happened to terminate early.
    cfl, reason = _update(ctl, cfl, 0.95, steps=10, retried=True)
    assert cfl == pytest.approx(130) and "GMRES" in reason
    ctl.clear()
    assert ctl.next(200.0, 3000.0, 0.95, 2) == (cfl, None)
    for _ in range(9):
        assert _update(ctl, cfl, 0.95) == (cfl, None)
    recovered, reason = _update(ctl, cfl, 0.95)
    assert recovered == pytest.approx(162.5) and "потолок" in reason


def test_rollback_ceiling_uses_actual_step_and_respects_user_ceiling():
    ctl = _AdaptiveCFL(start=5.0, growth=1.25, gmres_iter=60)
    ctl.applied(2, 200.0, 1.0, steps=3, retried=False, linear_residual=0.01, scale=1.0)
    ctl.reject(200.0)
    assert ctl.next(350.0, 3000.0, 0.95, 2) == (130, None)
    assert ctl.next(350.0, 100.0, 0.95, 2) == (100, None)
    assert ctl.next(1.0, 3000.0, 0.95, 2) == (1, None)


def test_retry_can_reduce_below_start_without_a_permanent_sub_start_ceiling():
    ctl = _AdaptiveCFL(start=5.0, growth=1.25, gmres_iter=60)
    assert ctl.retry(5.0, 0.3) == pytest.approx(1.5)
    assert ctl.retry(1.5, 0.3) == pytest.approx(0.45)
    assert ctl.retry(0.1, 0.3) == pytest.approx(0.1)
    assert ctl.next(300.0, 3000.0, 0.95, 2) == (5, None)


def test_accepted_startup_spike_allows_recovery_past_initial_cfl():
    ctl = _AdaptiveCFL(start=5.0, growth=1.25, gmres_iter=60)
    cfl, _ = _update(ctl, 5.0, 2.0)
    for _ in range(5):
        cfl, _ = _update(ctl, cfl, 0.90)
    assert cfl > 5.0


def test_repeated_rises_reduce_cfl_despite_cheap_gmres():
    ctl = _AdaptiveCFL(start=5.0, growth=1.25, gmres_iter=60)
    cfl = 100.0
    for ratio in (1.2, 1.01):
        assert _update(ctl, cfl, ratio) == (cfl, None)
    next_cfl, reason = _update(ctl, cfl, 1.2)
    assert next_cfl == pytest.approx(65) and "рост невязки" in reason


def test_limited_step_preserves_external_backoff_and_order_change_clears_history():
    ctl = _AdaptiveCFL(start=5.0, growth=1.25, gmres_iter=60)
    ctl.applied(1, 80.0, 1.0, steps=3, retried=False, linear_residual=0.01, scale=0.1)
    assert ctl.next(40.0, 3000.0, 0.95, 1) == (40, None)
    assert ctl.next(80.0, 3000.0, 0.95, 1) == (52, None)
    ctl.applied(1, 52.0, 1.0, steps=3, retried=False, linear_residual=0.01, scale=1.0)
    assert ctl.next(52.0, 3000.0, 1.7, 2) == (52, None)
