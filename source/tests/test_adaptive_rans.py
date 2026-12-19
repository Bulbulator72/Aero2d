"""One-angle paired experiment with a real hybrid mesh and simulated Newton steps."""
from copy import deepcopy
from dataclasses import asdict
import json

import numpy as np
import pytest

from aero2d import adaptive_rans as experiment, core, rans
from tests.test_local_refine import hybrid, state


def source():
    m = hybrid()
    opts = dict(turb_model="sst", sst_tu_percent=5., sst_viscosity_ratio=.05,
                sst_sustaining=False, cfl_start=5., cfl_limit=1000., cfl_mode="grow",
                cfl_growth=1.25, prec_fill=3)
    # This point was added later with different CFL settings.
    point = dict(run_stages=[dict(cfl_options=dict(cfl_limit=250., cfl_turb=.6))],
                 run_options=dict(cfl_limit=500., cfl_growth=1.15))
    ctx = dict(mesh=m, states=[state(m, 6), state(m, 6)], method="rans", elements=["wing"],
               history=[None, point], chord=10., turb_model="sst", solver_opts=opts,
               conv=asdict(rans.Convergence(orders=5., stall_ok=False)))
    ctx["states"][1][:, 3] += .2
    return core.Polar("исходный", "rans", .2, np.array([0., 6.]), np.ones(2), np.ones(2),
                      np.zeros(2), np.array([True, False]), re=6e6, field_ctx=ctx)


def simulator(monkeypatch, trigger=True, outcome="converged"):
    calls = []

    def solve(elements, alphas, mach, re, progress, **kwargs):
        calls.append(kwargs)
        assert alphas == [6.] and mach == .2 and re == 6e6
        m, hook = kwargs["mesh"], kwargs["refine_hook"]
        q = kwargs["init"][0].copy()
        q[:, 1] += .005
        mask = np.zeros(m.n_cells, bool)
        mask[0] = True
        score = np.ones(m.n_cells)
        if hook:
            assert not hook(mask.copy(), score, 9)  # wall only
        mask[10] = True
        split = hook and trigger and hook(mask.copy(), score, 10)
        progress("Готово", 1.)
        opt = kwargs["solver_opts"]
        h = dict(it=np.arange(1, 11), accepted_it=np.arange(2, 11), events=[(2, "event", 1., [5])],
                 res_cell_count=8, res_cell_mask=mask, res_cell_median=score, res_cell_osc=score,
                 r_fs=5., final_rn=.000001, run_options=opt, run_stages=[dict(attempt_offset=0)],
                 outcome="stopped" if split else outcome)
        if split:
            h.update(refine_requested=True, refine_iteration=10, refine_cfl=111.)
        ctx = dict(method="rans", elements=elements, mesh=m, history=[h], states=[q], solver_opts=opt)
        return core.Polar("run", "rans", mach, np.array(alphas), np.array([1.]), np.array([.01]),
                          np.array([0.]), np.array([not split]), field_ctx=ctx)

    monkeypatch.setattr(core, "run_rans", solve)
    return calls


def test_paired_restart_settings_budget_time_and_source(monkeypatch, tmp_path):
    p = source()
    before = deepcopy(p)
    calls = simulator(monkeypatch)
    clock = iter((0., 10., 10., 13., 13., 43., 50., 70.))
    monkeypatch.setattr(experiment, "perf_counter", lambda: next(clock))
    snapshots, progress = [], []
    results, report = experiment.run_comparison(p, 1, max_iter=40, checkpoint=snapshots.append,
                                                callback=lambda msg, f: progress.append(f))
    assert progress == sorted(progress)
    assert [len(x) for x in snapshots] == [1, 2]
    control, adapted = results
    assert [c["max_iter"] for c in calls] == [40, 30, 30]
    assert [bool(c["refine_hook"]) for c in calls] == [True, False, False]
    assert report["baseline"]["convergence_seconds"] == 40.
    assert report["adapted"]["convergence_seconds"] == 33.  # 10 shared + 3 transfer + 20
    assert report["refinement"]["added"] == 2
    assert report["baseline"]["attempts"] == report["adapted"]["attempts"] == 20
    assert report["baseline"]["separation"]["status"] == "unavailable"
    assert report["cfl"]["cfl_limit"] == 250.
    assert "Изменение времени" in experiment.format_report(report)
    for c in calls:
        opts = c["solver_opts"]
        assert opts == calls[0]["solver_opts"] and opts["turb_model"] == "sst"
        assert opts["sst_tu_percent"] == 5. and opts["sst_viscosity_ratio"] == .05
        assert opts["sst_sustaining"] is False
        assert opts["cfl_limit"] == 250. and opts["cfl_growth"] == 1.15 and opts["cfl_turb"] == .6
        assert asdict(c["conv"]) == p.field_ctx["conv"] and c["coarse_start"] is False
        assert c["workers"] == 1
        assert c["mesh"] is not p.field_ctx["mesh"]
    np.testing.assert_equal(calls[0]["init"][0], p.field_ctx["states"][1])
    np.testing.assert_equal(calls[1]["init"][0], calls[2]["init"][0][:-2])
    ctx = control.field_ctx
    assert p.label == before.label and p.notes == []
    np.testing.assert_equal(p.field_ctx["states"], before.field_ctx["states"])
    np.testing.assert_equal(p.field_ctx["mesh"].nodes, before.field_ctx["mesh"].nodes)
    assert p.field_ctx["solver_opts"] == before.field_ctx["solver_opts"]
    h = ctx["history"][0]
    assert np.flatnonzero(h["refine_window"]["selected_mask"]).tolist() == [10]
    assert h["events"][0][-1] == [5] and h["events"][1][0] == 12
    other = adapted.field_ctx["history"][0]
    assert "refine_window" not in other and other["events"][0][-1] == []
    assert other["run_stages"][-1]["attempt_offset"] == 10
    assert len(other["res_cell_mask"]) == adapted.field_ctx["mesh"].n_cells
    path = str(tmp_path / "comparison.a2d")
    core.save_session([p, *results], path)
    original, control, finer = core.load_session(path)
    assert "refinement_experiment" not in original.field_ctx
    assert finer.field_ctx["refinement_experiment"] == json.loads(json.dumps(report, allow_nan=False))
    assert finer.field_ctx["mesh"].local_refinement == report["refinement"]
    assert control.field_ctx["history"][0]["refine_window"]["refine_iteration"] == 10


def test_no_eligible_trigger_no_adapted_result(monkeypatch):
    calls = simulator(monkeypatch, trigger=False)
    results, report = experiment.run_comparison(source(), 1, max_iter=100)
    assert len(calls) == len(results) == 1 and report["refinement"] is None
    assert "adapted" not in report and "не найдено" in experiment.format_report(report)


@pytest.mark.parametrize("exc", [ValueError, RuntimeError])
def test_bad_mesh_or_transfer_still_finishes_control(monkeypatch, exc):
    calls = simulator(monkeypatch)

    def rejected(*args, **kwargs):
        raise exc("плохая сетка")

    monkeypatch.setattr(experiment, "refine_outer", rejected)
    results, report = experiment.run_comparison(source(), 1, max_iter=60)
    assert len(calls) == 2 and len(results) == 1
    assert "adapted" not in report and "плохая сетка" in report["reason"]


def test_stop_after_baseline_and_before_split(monkeypatch):
    calls = simulator(monkeypatch)
    ctl = rans.RansControl()
    results, report = experiment.run_comparison(source(), 1, max_iter=60, control=ctl,
                                                checkpoint=lambda _: setattr(ctl, "stop", True))
    assert len(calls) == 2 and len(results) == 1
    assert "adapted" not in report and "остановлен" in report["reason"]
    results, report = experiment.run_comparison(source(), 1, max_iter=60, callback=lambda *_: True)
    assert not results and len(calls) == 3 and "остановлен" in report["reason"]


@pytest.mark.parametrize("outcome", ["forces_stable", "failed", "iteration_limit"])
def test_failed_or_force_only_does_not_claim_speedup(monkeypatch, outcome):
    simulator(monkeypatch, outcome=outcome)
    _, report = experiment.run_comparison(source(), 1, max_iter=60)
    assert report["adapted"]["convergence_seconds"] is None
    assert "Изменение времени" not in experiment.format_report(report)


def test_wrong_state_width_mesh_or_second_refinement_rejected(monkeypatch):
    calls = simulator(monkeypatch)
    p = source()
    p.field_ctx["states"][1] = None
    with pytest.raises(ValueError, match="полем"):
        experiment.run_comparison(p, 1, max_iter=80)
    p.field_ctx["states"][1] = state(p.field_ctx["mesh"], 5)
    with pytest.raises(ValueError, match="модели"):
        experiment.run_comparison(p, 1, max_iter=80)
    p.field_ctx["mesh"].local_refinement = {}
    with pytest.raises(ValueError, match="уже выполнено"):
        experiment.run_comparison(p, 0, max_iter=80)
    assert not calls


def test_mesh_without_safe_pairs_finishes_without_trigger(monkeypatch):
    calls = simulator(monkeypatch)
    p = source()
    p.field_ctx["chord"] = .1
    results, report = experiment.run_comparison(p, 1, max_iter=40)
    assert len(calls) == len(results) == 1 and calls[0]["refine_hook"] is None
    assert "нет пар" in report["reason"] and "adapted" not in report
