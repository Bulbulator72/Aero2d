"""Steady costs, recovery, optional preconditioners and public cases."""
from types import SimpleNamespace

import numpy as np
import pytest

from aero2d import core, krylov, rans
from aero2d.geometry import naca4
from aero2d.wall_lines import WallLineCorrection, wall_lines
from benchmarks.public_rans import CASES, case, unsteady_summary
from tests.test_gmres_timing_gui import clipboard_view
from tests.test_rans_accepted_steps import stub_solver
from tests.test_structured_refine import rectangle_mesh


@pytest.mark.parametrize("right", [False, True])
def test_phase_costs_do_not_change_iterates(monkeypatch, right):
    real = krylov.gmres
    s = stub_solver(monkeypatch, lambda chi: 1. if chi < 5. else 0.)
    monkeypatch.setattr(krylov, "gmres", real)
    s.turbulent = not right
    baseline = s.solve(0., max_iter=4)
    events = []
    actual = s.solve(0., max_iter=4, control=rans.RansControl(events.append, timing=True))
    np.testing.assert_array_equal(actual.state, baseline.state)
    total = events[-1]["timing_summary"]
    costs = total["costs"]
    assert costs["factorizations"] == costs["gmres_steps"] == total["accepted_steps"] == 2
    assert costs["retries"] == 0
    assert all(costs[key] > 0. for key in ("assembly", "factor", "apply", "matvec", "orthogonalization"))
    assert events[0]["timing"]["costs"]["gmres_steps"] == 0
    app, copied = clipboard_view()
    app._on_iter(events[-1])
    app.copy_rans_timing()
    assert "ортогонализация" in copied[0] and "Итоговая R/Rfs" in copied[0]


def test_ilu_costs_include_bad_factor_but_no_linear_solve(monkeypatch):
    s = stub_solver(monkeypatch, lambda chi: 1.)
    s._jac1_values = lambda *_: np.zeros((1, 5, 5))
    events = []
    s.solve(0., max_iter=2, control=rans.RansControl(events.append, timing=True))
    costs = events[-1]["timing_summary"]["costs"]
    assert costs["factorizations"] == costs["ilu_failures"] == 2
    assert costs["gmres_steps"] == costs["matvec"] == 0


@pytest.mark.parametrize(("threshold", "expected"), [(0, 1), (2, 3)])
def test_early_refresh_only_when_enabled(monkeypatch, threshold, expected):
    s = stub_solver(monkeypatch, lambda chi: 1.)
    s.prec_lag = 8
    s.prec_refresh_steps = threshold

    def gmres(mv, b, callback, **kw):
        callback(1.)
        callback(0.)
        return b, 0

    monkeypatch.setattr(krylov, "gmres", gmres)
    events = []
    s.solve(0., max_iter=3, control=rans.RansControl(events.append, timing=True))
    assert events[-1]["timing_summary"]["costs"]["factorizations"] == expected


def test_wall_correction_is_block_tridiagonal_and_respects_triangles():
    m = rectangle_mesh(3, 4)
    assert wall_lines(m) == [[i, i+3, i+6, i+9] for i in range(3)]
    assert len(wall_lines(rectangle_mesh(3, 4, mixed=True))) == 2
    n = m.n_cells
    rows, cols = m.face_cells[m.face_tag == 0].T
    r = np.r_[np.arange(n), rows, cols]
    c = np.r_[np.arange(n), cols, rows]
    blocks = np.zeros((len(r), 2, 2))
    blocks[:n] = np.array([[4., 1.], [1., 3.]])
    blocks[abs(r-c) == 3] = -.45 * np.eye(2)
    base = SimpleNamespace(solve=np.zeros_like, factor=lambda _: None, invU=np.eye(2))
    solver = WallLineCorrection(base, m, (r, c), 2).factor(blocks)
    b = np.arange(n*2, dtype=float)
    a = np.zeros((n, 2, n, 2))
    a[r, :, c, :] = blocks
    np.testing.assert_allclose(solver.solve(b), np.linalg.solve(a.reshape(n*2, n*2), b), atol=1e-12)


def test_snapshot_survives_reload_is_not_accepted_and_cannot_poison_final_cp(monkeypatch, tmp_path):
    s = stub_solver(monkeypatch, lambda chi: 1. if chi < 7. else 0.)
    s.m = rectangle_mesh(1, 1)
    s.m.mesh_opts = {}
    monkeypatch.setattr(rans, "RansSolver", lambda *a, **k: s)
    loads = s._forces_primitive

    def forces(w, *args, **kwargs):
        data = loads()
        data["elements"] = [dict(x=np.array([.5]), y=np.array([0.]), cp=np.array([w[0, 4]]), cl=.25, cd=.01)]
        return data

    s._forces_primitive = forces
    s.forces = lambda q, *args, **kw: forces(q)
    ctl = rans.RansControl()
    ctl.snapshot_every = 2
    saved, finished = [], []
    ctl.snapshot = lambda a, point: saved.append(point)
    result = core.run_rans(naca4("0012"), [0.], .15, 1e6, mesh=s.m, coarse_start=False,
                           max_iter=7, control=ctl, checkpoint=finished.append)
    snap, cleanup = saved
    assert cleanup is None and len(finished) == 1
    assert not snap.ok[0] and result.ok[0]
    assert snap.field_ctx["history"][0]["outcome"] == "stopped"
    assert snap.field_ctx["states"][0][0, 4] == snap.cp[0][0] == 5.
    assert result.cp[0][0] == finished[0].cp[0][0] == 7.
    path = str(tmp_path / "recovery.a2d")
    core.save_session([snap], path)
    copy, = core.load_session(path)
    assert copy.field_ctx["states"][0].dtype == np.float64
    resumed = core.continue_rans(copy, max_iter=4)
    assert resumed.ok[0] and resumed.cp[0][0] == 7.
    np.testing.assert_array_equal(resumed.field_ctx["states"][0], result.field_ctx["states"][0])


def test_rejected_gmres_and_precursor_emit_no_recovery(monkeypatch):
    s = stub_solver(monkeypatch, lambda chi: 1.)
    delivered = []
    s._recovery = (0., "sst", False, 1, delivered.append)
    s.solve(0., max_iter=4)
    s._recovery = (0., "sa", False, 1, delivered.append)
    monkeypatch.setattr(krylov, "gmres", lambda mv, b, **kwargs: (np.zeros_like(b), 1))
    s.solve(0., max_iter=4)
    assert not delivered


@pytest.mark.parametrize("name", CASES)
def test_public_cases(name):
    elements, angle, re, mach, reference = case(name)
    assert len(elements) == (2 if name.startswith("gaw") or name == "nlr" else 1)
    assert 0 < mach < 1 and re > 0 and np.isfinite(angle)
    assert all(np.isfinite(e.x).all() and np.isfinite(e.y).all() for e in elements)
    assert "cl" in reference


def test_unsteady_statistics_exclude_initial_transient_and_flag_unresolved_steps():
    run = dict(t=[.1, .2, .3, .4], dt=.1, cl=[10, 12, 1, 3], cd=[3, 2, .2, .4],
               cm=[-1, -2, -3, -4], sub_converged=[True, False, True, True], status="готово")
    s = unsteady_summary(run, 4)
    assert s["mean"]["cl"] == 2 and s["std"]["cl"] == 1
    assert s["inner_converged"] == 3 and not s["complete"]


def test_zero_speed_flux_and_negative_sa_have_finite_jacobians():
    import jax
    import jax.numpy as jnp

    solver = object.__new__(rans.RansSolver)
    solver.jnp = jnp
    solver.nu_inf = solver.mu_inf = 2.e-7
    solver.zmin = 0.
    state = jnp.array([[1., 0., 0., 1./rans.GAM, -2.28]])
    normal = jnp.array([[1., 0.]])
    grad = jnp.zeros((1, 5, 2))
    distance = jnp.asarray([1.e-5])
    for f in (lambda w: solver.roe(w, w, normal),
              lambda w: solver.sa_source(w, grad, distance)):
        value, derivative = jax.jvp(f, (state,), (jnp.ones_like(state),))
        assert np.isfinite(value).all() and np.isfinite(derivative).all()


def test_session_keeps_snapshot_separate_from_completed_points():
    from aero2d.gui import App
    source, completed, other, partial = object(), object(), object(), object()
    session = SimpleNamespace(polars=[source, other], _rans_snapshots={2.: partial},
                              _last_rans_checkpoint=(source, [completed]))
    assert App._session_polars(session) == [completed, other, partial]
    session._rans_snapshots.clear()
    assert App._session_polars(session) == [completed, other]
    assert session.polars == [source, other]


def test_grid_delta_pairs_skins_and_refuses_unconverged_points(tmp_path):
    import json
    from benchmarks.audit_suite import grid_delta

    base, fine = tmp_path / "base", tmp_path / "fine"
    contour = np.array([[1., 0.], [.5, .1], [0., 0.], [.5, -.1], [1., 0.]])
    p = .5 * (contour[1:] + contour[:-1])
    row = dict(name="test", model="sa", alpha=0., mach=.15, re=1.e6, chord=1.,
               main_transition=None, hinges=[], start="cold", outcome="converged")
    for i, folder in enumerate((base, fine)):
        folder.mkdir()
        row.update(cells=100*(1+i), coefficients=dict(cl=1.+i*.01))
        (folder/"result.json").write_text(json.dumps(row))
        np.savez(folder/"mesh.npz", contour_0=contour)
        order = np.roll(np.arange(len(p)), i)
        np.savez(folder/"surface.npz", x_0=p[order, 0], y_0=p[order, 1],
                 cp_0=np.arange(4)[order] + i*.1)
    result = grid_delta(base, fine)
    assert result["coefficient_delta"]["cl"] == pytest.approx(.01)
    assert result["cp_rms_by_body"] == pytest.approx([.1])
    row["outcome"] = "iteration_limit"
    (fine/"result.json").write_text(json.dumps(row))
    assert "coefficient_delta" not in grid_delta(base, fine)


def test_retain_interrupted_angle_once_after_cancelling_extension():
    from aero2d.gui import App
    original, interrupted = object(), object()
    polars = [original]
    app = SimpleNamespace(add_polar=polars.append, _rans_snapshots={0.: interrupted})
    assert App._retain_interrupted_angles(app)
    assert not App._retain_interrupted_angles(app)
    assert polars == [original, interrupted]


def test_worker_streams_partial_field_before_completed_angle(monkeypatch):
    import queue
    import threading
    from tests.test_rans_checkpoint_delivery import FixtureSolver, solver_result

    class Solver(FixtureSolver):
        lam_xtr = lam_xtr_table = None
        turb_model = "sa"

    def solve(s, alpha, *_):
        target, model, transition, every, deliver = s._recovery
        assert target == alpha and model == "sa" and not transition and every == 50
        deliver(solver_result(s, alpha, outcome=rans.RansOutcome.STOPPED))
        return solver_result(s, alpha)

    monkeypatch.setattr(rans, "RansSolver", Solver)
    monkeypatch.setattr(rans, "_solve_angle", solve)
    messages = queue.Queue()
    flags = (SimpleNamespace(value=0), threading.Event(), SimpleNamespace(value=0), SimpleNamespace(value=0))
    rans._rans_chunk((SimpleNamespace(n_cells=3), .15, 1e6, 1., (.25, 0.), [0., 2.], [1],
                      None, None, None, 125, None, messages, flags, {}, {}, None, False, True, 50))
    first, last = messages.get_nowait(), messages.get_nowait()
    assert first[:2] == ("snapshot", 1) and first[2].outcome == rans.RansOutcome.STOPPED
    assert first[2].history["run_options"]["max_iter"] == 125
    assert last[:2] == ("point", 1) and last[2].converged
