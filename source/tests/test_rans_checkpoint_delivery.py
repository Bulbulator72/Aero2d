"""Streaming completed working-mesh RANS angles to session code."""

import concurrent.futures
import multiprocessing
import queue
import threading
from types import SimpleNamespace

import numpy as np

from aero2d import core, rans
from aero2d.geometry import naca4


class FixtureSolver:
    def __init__(self, mesh, *_args, **_kwargs):
        self.mesh = mesh
        self.cfl_start = 5.0
        self.cfl_limit = 1e6
        self.cfl_growth = 1.25
        self.cfl_mode = "grow"


def solver_result(solver, alpha, *_args, outcome=rans.RansOutcome.CONVERGED):
    wall = dict(x=np.asarray([0.75, 0.25]), y=np.asarray([0.01, 0.02]),
                cp=np.asarray([0.4, -0.5]), cl=0.25, cd=0.01)
    return rans.RansResult(
        alpha, 0.25, 0.01, 0.006, 0.004, 0.0, outcome == rans.RansOutcome.CONVERGED, 5,
        elements=[wall], state=np.full((solver.mesh.n_cells, 5), alpha),
        status="результат", outcome=outcome, history={"outcome": outcome.value},
    )


def test_run_rans_checkpoint_contains_same_complete_data_as_final(monkeypatch):
    foil = naca4("0012")
    mesh = SimpleNamespace(n_cells=3, mesh_opts={"yplus": 1.0})
    monkeypatch.setattr(rans, "RansSolver", FixtureSolver)
    monkeypatch.setattr(rans, "_solve_angle", solver_result)
    saved = []
    events = []

    def save_point(point):
        saved.append(point)
        events.append(("checkpoint", point.alpha[0]))

    def progress(text, _fraction):
        if "Cl =" in text:
            events.append(("progress", len(saved)))
        return len(saved) == 1

    polar = core.run_rans(
        foil, [0., 2.], 0.2, 1e6, mesh=mesh, coarse_start=False,
        max_iter=25, callback=progress, checkpoint=save_point,
        solver_opts={"cfl_limit": 40., "cfl_turb": 0.5, "xtr_source": "viscous", "xtr_forced": (0.8, 0.7),
                     "ncrit": 7.0, "tu": 0.3, "lam_xtr_table": {0.0: (0.4, 0.5)}},
    )
    assert events == [("checkpoint", 0.), ("progress", 1)]
    point, = saved
    assert point.field_ctx["mesh"] is mesh
    assert point.field_ctx["mesh_opts"] == {"yplus": 1.0}
    assert point.label == polar.label
    assert point.field_ctx["states"][0] is polar.field_ctx["states"][0]
    assert polar.field_ctx["states"][1] is None
    assert point.cp[0] is polar.cp[0]
    assert point.xtr_u[0] == 0.4
    assert point.field_ctx["transition_recipe"] == dict(
        xtr_source="viscous", ncrit=7.0, tu=0.3, xtr_forced=(0.8, 0.7),
    )
    assert point.field_ctx["history"][0]["run_options"] == dict(
        max_iter=25, cfl_start=5., cfl_limit=40., cfl_growth=1.25, cfl_mode="grow",
    )
    assert point.field_ctx["history"][0]["run_stages"] == [
        dict(attempt_offset=0, max_iter=25,
             cfl_options=dict(cfl_start=5., cfl_limit=40., cfl_growth=1.25, cfl_mode="grow", cfl_turb=0.5)),
    ]


def test_stopped_angle_is_returned_for_recovery_but_not_checkpointed(monkeypatch):
    foil = naca4("0012")
    mesh = SimpleNamespace(n_cells=3)
    control = rans.RansControl()
    monkeypatch.setattr(rans, "RansSolver", FixtureSolver)

    def solve(solver, alpha, *_args):
        control.stop = True
        return solver_result(solver, alpha, outcome=rans.RansOutcome.STOPPED)

    monkeypatch.setattr(rans, "_solve_angle", solve)
    saved = []
    polar = core.run_rans(foil, [0., 2.], 0.2, 1e6, mesh=mesh, coarse_start=False,
                          control=control, checkpoint=saved.append)
    assert not saved
    assert polar.field_ctx["history"][0]["outcome"] == "stopped"
    assert polar.field_ctx["states"][0] is not None
    assert polar.field_ctx["states"][1] is None


def test_parallel_points_reach_checkpoint_before_worker_chunk_finishes(monkeypatch):
    # Keep the real worker and queue pump, replacing subprocesses with threads
    # to use deterministic, fast solver fixtures in both workers.
    manager = SimpleNamespace(Queue=queue.Queue, Event=threading.Event, shutdown=lambda: None,
                              Value=lambda _type, value: SimpleNamespace(value=value))
    monkeypatch.setattr(multiprocessing, "get_context", lambda _mode: SimpleNamespace(Manager=lambda: manager))
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor",
                        lambda workers, **_kwargs: concurrent.futures.ThreadPoolExecutor(workers))
    monkeypatch.setattr(rans, "RansSolver", FixtureSolver)
    saved_first = {0.: threading.Event(), 2.: threading.Event()}

    def solve(solver, alpha, *_args):
        if alpha in (1., 3.):
            assert saved_first[alpha - 1].wait(timeout=10)
        return solver_result(solver, alpha)

    monkeypatch.setattr(rans, "_solve_angle", solve)
    seen = {}

    def checkpoint(i, result):
        assert i not in seen
        seen[i] = result
        if result.alpha in saved_first:
            saved_first[result.alpha].set()

    mesh = SimpleNamespace(n_cells=3)
    init = {i: np.zeros((3, 5)) for i in range(4)}
    out, _mesh = rans.rans_polar([naca4("0012")], [0., 1., 2., 3.], 1e6, mesh=mesh,
                                 workers=2, init=init, coarse_start=False, checkpoint=checkpoint)
    assert len(seen) == len(out) == 4
    assert all(r is seen[i] for i, r in enumerate(out))
    assert all(r.state.shape == (3, 5) for r in out)
