"""Residual maps track the returned steady state across updates and rollbacks."""

import numpy as np
import pytest

from aero2d.rans import RansOutcome
from tests.test_rans_accepted_steps import stub_solver


def assert_final_residual(result, expected):
    history = result.history
    assert history["final_order"] == 2
    np.testing.assert_allclose(history["final_res"], [0.0, 0.0, 0.0, 0.0, expected])
    assert history["final_rn"] == pytest.approx(expected)
    np.testing.assert_allclose(history["res_cell"], [expected])
    assert history["worst"] == [0]
    assert history["outcome"] == result.outcome.value


def test_final_map_evaluates_the_state_after_the_last_update(monkeypatch):
    def residual(chi):
        return 2.0 if chi <= 3.0 else 0.1

    solver = stub_solver(monkeypatch, residual)
    result = solver.solve(0.0, max_iter=1)

    assert result.state[0, 4] == pytest.approx(5.0)
    np.testing.assert_allclose(result.history["rn"], [2.0])
    assert_final_residual(result, 0.1)


def test_final_map_evaluates_the_restored_state_after_terminal_rollback(monkeypatch):
    solver = stub_solver(monkeypatch, lambda chi: 0.1 * chi)
    solver.rollback_factor, solver.max_rollbacks = 1.05, 0
    result = solver.solve(0.0, max_iter=4)

    assert result.outcome == RansOutcome.FAILED
    assert result.state[0, 4] == pytest.approx(3.0)
    assert result.history["events"][-1][2] > 0.3
    assert_final_residual(result, 0.3)


def test_convergence_checked_with_vortex_correction_for_returned_field(monkeypatch):
    solver = stub_solver(monkeypatch, lambda _: 0.0)
    solver.vortex_bc = True
    operators = solver._fns()

    def residual(q, winf, gamma):
        data = np.zeros_like(q)
        data[0, 4] = -100 * abs(float(gamma))
        return data

    operators["res2f"] = residual
    solver._fns = lambda: operators
    result = solver.solve(0.0, max_iter=1)

    assert not result.converged
    assert result.outcome == RansOutcome.ITERATION_LIMIT
    assert "приёмка отложена" in result.history["events"][-1][1]
    assert_final_residual(result, 1.875)
