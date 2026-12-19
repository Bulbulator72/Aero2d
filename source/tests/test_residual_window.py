"""Steady RANS observes actual accepted states, independently of GMRES attempts."""
import numpy as np
import pytest

from aero2d import krylov, rans
from aero2d.residual_window import ResidualWindow, WINDOW_SIZE
from tests.test_rans_accepted_steps import stub_solver


def make_window(values):
    w = ResidualWindow(np.ones(1), 1., 4.5)
    w.reset(2)
    for x in values:
        w.append(np.atleast_1d(x)[:, None])
    return w


@pytest.mark.parametrize("series", [
    [1.] * 8,
    [1., 1., 1., 10., 1., 1., 1., 1.],
    [1., 1.02, 1., .99, 1., 1.01, 1., 1.02],
    [1., 1., 1., 1., 1., 1., 1.6, 1.],
    [1., 1.5, 1., 1.5, 3., 3.5, 3., 3.5],
    np.geomspace(1., .01, WINDOW_SIZE),
    np.geomspace(.01, 1., WINDOW_SIZE),
    np.array([1., 2.] * 4) * 1.e-6,
    [1., 2., 1., 2., 1., 2., 1.],
    [0.] * WINDOW_SIZE,
])
def test_no_false_positive(series):
    stats = make_window(series).summary()
    assert stats['res_cell_count'] == len(series)
    assert not stats['res_cell_mask'].any()


def test_equation_weights_volume_normalized_input_and_localized_mask():
    w = ResidualWindow([1., .01], r_fs=2., orders=4.5)
    w.reset(2)
    for i in range(WINDOW_SIZE):
        density = np.array([[-1., 100.], [1., -1000.], [1., 1.]])
        w.append(density * (1. + .5 * (i % 2)))
    stats = w.summary()
    assert stats["res_cell_order"] == 2
    assert stats["res_cell_count"] == 8
    np.testing.assert_allclose(stats["res_cell_median"], [1.25, 6.875, .63125])
    np.testing.assert_allclose(stats["res_cell_osc"], .4)
    np.testing.assert_array_equal(stats["res_cell_mask"], [False, True, False])
    assert stats["res_cell_mask"].dtype == bool
    assert stats["res_cell_median"].dtype == np.float32
    assert stats["res_cell_osc"].dtype == np.float32


def test_window_expires_and_cannot_reuse_old_states_after_reset():
    w = make_window([1., 2.] * 4)
    assert w.summary()['res_cell_mask'][0]
    for _ in range(WINDOW_SIZE):
        w.append(np.ones((1, 1)))
    stats = w.summary()
    assert stats['res_cell_count'] == WINDOW_SIZE
    assert not stats['res_cell_mask'].any()
    assert stats['res_cell_osc'][0] == 0.
    w.reset(1)
    assert w.summary()["res_cell_count"] == 0
    assert "res_cell_median" not in w.summary()


def periodic(chi):
    # The stub takes an exact unit-time Newton step, alternating +1 and +1.5.
    return 1. if (chi - 3.) % 2.5 < .5 else 1.5


def test_handoff_at_current_accepted_state_without_extra_residual_operator(monkeypatch):
    evaluations, triggers = [], []
    def residual(chi):
        evaluations.append(chi)
        return periodic(chi)

    solver = stub_solver(monkeypatch, residual)
    solver._refine_hook = lambda mask, score, it: triggers.append((mask.copy(), score.copy(), it)) or True
    result = solver.solve(0., max_iter=25)
    history = result.history
    assert result.outcome == rans.RansOutcome.STOPPED and not result.converged
    assert len(triggers) == 1
    mask, score, it = triggers[0]
    assert mask[0] and score[0] > 0.
    assert history['refine_requested'] and it == result.iterations == history['refine_iteration'] == 9
    assert history['refine_cfl'] == history['cfl'][-1]
    assert history['accepted_it'][-1] == it
    assert result.state[0, 4] == 13.
    assert evaluations[-1] == evaluations[-2] == result.state[0, 4]
    # One free stream, one per attempt and one final diagnostic as before.
    assert len(evaluations) == it + 2


def test_empty_selection_matches_unmodified_run(monkeypatch):
    reference = stub_solver(monkeypatch, periodic).solve(0., max_iter=18)
    solver = stub_solver(monkeypatch, periodic)
    attempts = []
    solver._refine_hook = lambda mask, score, it: attempts.append(it) or False
    result = solver.solve(0., max_iter=18)
    assert attempts == list(range(9, 18))
    np.testing.assert_array_equal(result.state, reference.state)
    for key in ("it", "rn", "cfl", "res_cell", "accepted_it", "res_cell_mask", "res_cell_median"):
        np.testing.assert_array_equal(result.history[key], reference.history[key])
    assert result.outcome == reference.outcome


def test_order_change_starts_a_new_window(monkeypatch):
    solver = stub_solver(monkeypatch, periodic)
    solver._refine_hook = lambda *_: True
    result = solver.solve(0., max_iter=24, first_order_iters=10)
    assert result.history["res_cell_order"] == 2
    assert result.history["refine_iteration"] == 19  # it 11 starts a new second-order baseline


def test_manual_rollback_restarts_window(monkeypatch):
    solver = stub_solver(monkeypatch, periodic)
    control = rans.RansControl()
    def monitor(info):
        if info["it"] == 7 and "rn" in info:
            control.rollback = True
    control.monitor = monitor
    solver._refine_hook = lambda *_: True
    result = solver.solve(0., max_iter=25, control=control)
    assert [e[0] for e in result.history["events"]] == [8]
    assert result.history["refine_iteration"] == 17


def test_rejected_state_is_neither_a_sample_nor_a_trigger(monkeypatch):
    solver = stub_solver(monkeypatch, lambda chi: 10. if chi >= 13. else periodic(chi))
    solver._refine_hook = lambda *_: pytest.fail("A rejected spike must not trigger refinement")
    result = solver.solve(0., max_iter=10)
    assert [e[0] for e in result.history["events"]] == [9]
    assert result.history["res_cell_count"] == 7
    assert not result.history["res_cell_mask"].any()


def test_repeated_linear_failures_do_not_fill_window(monkeypatch):
    solver = stub_solver(monkeypatch, periodic)
    def gmres(mv, b, **kwargs):
        return (b, 0) if b[-1] == 1. else (np.zeros_like(b), 1)
    monkeypatch.setattr(krylov, "gmres", gmres)
    result = solver.solve(0., max_iter=12)
    assert result.history["res_cell_count"] == 1
    assert result.history["res_cell_median"][0] == 1.5
