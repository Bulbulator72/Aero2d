"""Контролируемые прогоны Newton/GMRES без сеткопостроителя и JIT."""
from types import SimpleNamespace

import numpy as np
import pytest

from aero2d import krylov, rans
from aero2d.rans import Convergence, RansControl, RansOutcome, RansSolver


def stub_solver(monkeypatch, residual):
    """Первая точка имеет χ=3.0, невязка последнего уравнения задаётся через χ."""
    monkeypatch.setattr(rans, "_jnp", lambda: (None, np))

    def setup(solver):
        solver.nc = 1
        solver.vol = np.ones(1)
        solver.wall_d = np.ones(1)

    monkeypatch.setattr(RansSolver, "_setup", setup)
    solver = RansSolver(SimpleNamespace(centroid=np.zeros((1, 2))), 0.15, 1e6, vortex_bc=False)
    solver.jax_trisolve = solver.freeze_limiter = False
    solver.prec_fill = 0
    solver.first_order = 0

    def res(q, *_):
        values = np.zeros_like(q)
        values[0, 4] = -residual(float(q[0, 4]))
        return values

    def jvp(q, *_):
        return np.zeros_like(q)

    solver._fns = lambda: dict(res1=res, res2f=res, res2=res, jvp1=jvp, jvp2f=jvp, jvp2=jvp,
                               phi=lambda q: q)
    solver._jac1_pattern = lambda: (np.array([0]), np.array([0]))
    solver._jac1_values = lambda *_: np.eye(solver.nv)[None]
    solver._local_dt_primitive = lambda *_: np.ones(1)
    solver._forces_primitive = lambda *_, **__: dict(cl=0.25, cd=0.01, cdp=0.006, cdf=0.004,
                                                      cm=0.0, elements=[])
    monkeypatch.setattr(krylov, "gmres", lambda mv, b, **kwargs: (b, 0))
    return solver


@pytest.mark.parametrize(("rn", "stall_ok"), [(1e-4, False), (1e-3, True)])
def test_failed_gmres_does_not_count_same_field_as_converged(monkeypatch, rn, stall_ok):
    solver = stub_solver(monkeypatch, lambda chi: 5.0 if chi < 4.0 else rn)

    def gmres(mv, b, **_):
        if b[-1] > 4.0:
            return b, 0
        return np.zeros_like(b), 1

    monkeypatch.setattr(krylov, "gmres", gmres)
    result = solver.solve(0.0, max_iter=65, conv=Convergence(stall_ok=stall_ok))
    assert not result.converged
    assert result.outcome == RansOutcome.ITERATION_LIMIT
    assert len(result.history["rn"]) == 65
    np.testing.assert_array_equal(result.history["accepted_it"], [2])
    assert result.state[0, 4] == 8.0


@pytest.mark.parametrize(("rn", "outcome", "steps"), [
    (1e-4, RansOutcome.CONVERGED, 20),
    (1e-3, RansOutcome.FORCES_STABLE, 60),
])
def test_distinct_accepted_states_can_finish_with_expected_status(monkeypatch, rn, outcome, steps):
    solver = stub_solver(monkeypatch, lambda chi: 5.0 if chi < 4.0 else rn)
    result = solver.solve(0.0, max_iter=65)
    assert result.outcome == outcome
    np.testing.assert_array_equal(result.history["accepted_it"], np.arange(2, steps + 2))
    assert result.state[0, 4] == pytest.approx(8.0 + (steps - 1) * rn)


def test_initial_exact_root_is_converged_without_gmres(monkeypatch):
    solver = stub_solver(monkeypatch, lambda chi: 5.0 if chi < 4.0 else 0.0)
    initial = solver.cons(solver.freestream(0.0)[None])
    initial[0, 4] = 8.0

    def gmres(*_, **__):
        pytest.fail("An exact initial solution should finish before GMRES")

    monkeypatch.setattr(krylov, "gmres", gmres)
    result = solver.solve(0.0, Q0=initial, max_iter=1)
    assert result.outcome == RansOutcome.CONVERGED
    assert len(result.history["accepted_it"]) == 0
    np.testing.assert_array_equal(result.state, initial)


def test_manual_rollback_restarts_forces_window(monkeypatch):
    solver = stub_solver(monkeypatch, lambda chi: 5.0 if chi < 4.0 else 1e-4)
    control = RansControl()

    def monitor(info):
        if info["it"] == 4 and "rn" in info:
            control.rollback = True

    control.monitor = monitor
    result = solver.solve(0.0, max_iter=14, conv=Convergence(hold=5), control=control)
    assert result.outcome == RansOutcome.CONVERGED
    assert result.iterations == 11
    assert [it for it, *_ in result.history["events"]] == [5]
    np.testing.assert_array_equal(result.history["accepted_it"], [2, 3, 4, 7, 8, 9, 10, 11])


def test_rejected_state_is_excluded_before_checking_for_convergence(monkeypatch):
    def residual(chi):
        if chi < 4.0:
            return 5.0
        if chi > 7.0:
            return 20.0
        return 1e-4

    solver = stub_solver(monkeypatch, residual)
    solver.cfl_mode = "adaptive"
    solver._local_dt_primitive = lambda w, cfl: np.full(1, cfl / solver.cfl_start)
    monkeypatch.setattr(krylov, "gmres", lambda mv, b, **kw: (b / mv(np.ones_like(b)), 0))
    result = solver.solve(0.0, max_iter=9, conv=Convergence(hold=5))
    assert result.outcome == RansOutcome.CONVERGED
    assert [it for it, *_ in result.history["events"]] == [2]
    np.testing.assert_array_equal(result.history["accepted_it"], [4, 5, 6, 7, 8])


@pytest.mark.parametrize("mode", ["laminar", "prescribed", "aft"])
def test_failed_implicit_right_gmres_is_not_repeated(monkeypatch, mode):
    solver = stub_solver(monkeypatch, lambda chi: 1.0)
    if mode == "laminar":
        solver.turbulent = False
    elif mode == "prescribed":
        solver.lam_xtr = (0.4, 0.5)
    else:
        solver.turb_model = "sa-aft"
    assert not solver.right_prec
    calls = []

    def gmres(mv, b, *, right, callback, **kwargs):
        calls.append(right)
        callback(1.0)
        return np.zeros_like(b), 1

    monkeypatch.setattr(krylov, "gmres", gmres)
    initial = solver.cons(solver.freestream(0.0)[None])
    messages = []
    result = solver.solve(0.0, Q0=initial.copy(), max_iter=1,
                          control=RansControl(timing=True, monitor=messages.append))
    assert calls == [True]
    last = messages[-1]["timing_summary"]["linear_last"]
    assert (last["steps"], last["retried"], last["retry_steps"]) == (1, False, 0)
    np.testing.assert_array_equal(result.state, initial)
    assert not result.history["accepted_it"].size


def test_failed_left_gmres_retries_with_right(monkeypatch):
    solver = stub_solver(monkeypatch, lambda chi: 1.0)
    calls = []

    def gmres(mv, b, *, right, callback, **kwargs):
        calls.append(right)
        # На границе 0.5 по истинной невязке повтор всё ещё нужен.
        callback(0.0)
        return (b if right else 0.5 * b), 0

    monkeypatch.setattr(krylov, "gmres", gmres)
    messages = []
    result = solver.solve(0.0, max_iter=1, control=RansControl(timing=True, monitor=messages.append))
    assert calls == [False, True]
    last = messages[-1]["timing_summary"]["linear_last"]
    assert (last["steps"], last["retried"], last["retry_steps"]) == (2, True, 1)
    assert last["residual"] == 0.0
    assert result.state[0, 4] == 4.0


@pytest.mark.parametrize("bad_block", [0.0, np.nan])
def test_singular_ilu_rejects_step_and_rebuilds_after_cfl_cut(monkeypatch, bad_block):
    solver = stub_solver(monkeypatch, lambda chi: 1.0 if chi < 5.0 else 0.0)
    # Удвоение CFL требует нового разложения. После отказа CFL вернётся
    # к исходному, при котором старое разложение ещё попадает в prec_lag.
    solver.prec_lag = 10
    solver.cfl_growth = 2.0
    fields, cfls = [], []

    def blocks(q, *_):
        fields.append(float(q[0, 4]))
        block = np.eye(solver.nv)
        if len(fields) == 2:
            block[-1, -1] = bad_block
        return block[None]

    def local_dt(w, cfl):
        cfls.append(cfl)
        return np.ones(1)

    solver._jac1_values = blocks
    solver._local_dt_primitive = local_dt
    result = solver.solve(0.0, max_iter=4)
    assert cfls == [5.0, 10.0, 5.0]
    assert fields == [3.0, 4.0, 4.0]
    np.testing.assert_array_equal(result.history["accepted_it"], [2, 4])
    assert result.state[0, 4] == 5.0
    assert result.converged
