"""Сохранение согласованных результатов угла при прерывании и досчёте."""

import numpy as np
import pytest

from aero2d import core
from aero2d.geometry import naca4
from tests.test_structured_refine import rectangle_mesh


def polar(angles, values, mesh, *, outcomes, chord=1.0):
    a = np.asarray(angles, dtype=float)
    cl = np.asarray(values, dtype=float)
    cd = 0.02 * cl
    states = [None if outcome is None else np.full((mesh.n_cells, 5), x)
              for x, outcome in zip(cl, outcomes)]
    histories = [
        None if outcome is None else dict(it=np.array([1, 2]), rn=np.array([x, x / 10]),
                                         events=[(3, "откат")], accepted_it=np.array([2]), outcome=outcome)
        for x, outcome in zip(cl, outcomes)
    ]
    axis = dict(name="Закрылок", body=1, axis=(0.8, 0.0), chord=0.2, direction=None)
    elements = [naca4("0012"), naca4("0009")]
    return core.Polar(
        "Тест", "rans", 0.15, a, cl, cd, 0.01 * cl,
        np.array([outcome == "converged" for outcome in outcomes]), re=1e6,
        cp_x=[np.array([0.3, 0.7]) for _ in cl], cp=[np.array([x, -x]) for x in cl],
        cdf=0.002 * cl, xtr_u=0.01 * cl, xtr_l=0.02 * cl,
        elem=[[(0.75 * x, 0.75 * d), (0.25 * x, 0.25 * d)] for x, d in zip(cl, cd)],
        hinge_moments=(dict(axis, ch=-0.01 * cl, ch_pressure=-0.009 * cl, ch_friction=-0.001 * cl),),
        chord_ref=chord, xref=(0.25 * chord, 0.0),
        field_ctx=dict(method="rans", mesh=mesh, elements=elements, chord=chord, alpha=a,
                       states=states, history=histories, solver_opts=dict(hinges=(axis,))),
    )


def same_row(actual, i, expected, k):
    for name in ("alpha", "cl", "cd", "cdf", "cm", "xtr_u", "xtr_l", "ok", "cp_x", "cp", "elem"):
        np.testing.assert_equal(getattr(actual, name)[i], getattr(expected, name)[k])
    for key in ("ch", "ch_pressure", "ch_friction"):
        np.testing.assert_equal(actual.hinge_moments[0][key][i], expected.hinge_moments[0][key][k])
    np.testing.assert_equal(actual.field_ctx["states"][i], expected.field_ctx["states"][k])


def test_stopped_extension_preserves_previous_points_and_retains_requests(tmp_path):
    mesh = rectangle_mesh()
    before = polar([0, 2, 4], [1, 2, 3], mesh, outcomes=["converged", "iteration_limit", "failed"])
    update = polar([2, 3, 4, 5], [99, 6, np.nan, np.nan], mesh,
                   outcomes=["stopped", "converged", None, None])
    merged = core.merge_polars(before, update)
    path = str(tmp_path / "autosave.a2d")
    core.save_session([merged], path)
    reopened, = core.load_session(path)

    np.testing.assert_equal(reopened.alpha, [0, 2, 3, 4, 5])
    same_row(reopened, 0, before, 0)
    same_row(reopened, 1, before, 1)
    same_row(reopened, 2, update, 1)
    same_row(reopened, 3, before, 2)
    assert not reopened.ok[4] and reopened.field_ctx["states"][4] is None
    assert core.rans_point_status(reopened, 1) == "Лимит итераций"
    assert core.rans_point_status(reopened, 4) == "Не рассчитано"


def test_merge_refuses_mixed_reference_chord():
    mesh = rectangle_mesh()
    first = polar([0], [1], mesh, outcomes=["converged"])
    second = polar([1], [1], mesh, outcomes=["converged"], chord=2)
    with pytest.raises(ValueError, match="опорная хорда"):
        core.merge_polars(first, second)


def test_continuation_keeps_finished_angles_and_updates_complete_rows(monkeypatch, tmp_path):
    mesh = rectangle_mesh()
    before = polar([2, 0, 4, 6], [1, 2, 3, 4], mesh,
                   outcomes=["iteration_limit", "converged", "failed", "iteration_limit"])
    update = polar([2, 4, 6], [5, 6, 99], mesh, outcomes=["converged", "converged", "stopped"])
    stages = [
        dict(attempt_offset=0, max_iter=25, cfl_options={"cfl_mode": "grow"}),
        dict(attempt_offset=0, max_iter=10, cfl_options={"cfl_mode": "adaptive"}),
    ]
    before.field_ctx["history"][0]["run_stages"] = [stages[0]]
    update.field_ctx["history"][0]["run_stages"] = [stages[1]]
    checkpoints = []

    def run(*args, **kwargs):
        np.testing.assert_equal(args[1], [2, 4, 6])
        assert kwargs["mesh"] is mesh
        kwargs["checkpoint"](core.take_angles(update, [0]))
        kwargs["checkpoint"](core.take_angles(update, [1]))
        return update

    monkeypatch.setattr(core, "run_rans", run)
    out = core.continue_rans(before, checkpoint=checkpoints.append)

    assert len(checkpoints) == 2
    path = str(tmp_path / "checkpoint.a2d")
    core.save_session([checkpoints[0]], path)
    reopened, = core.load_session(path)
    np.testing.assert_equal(reopened.alpha, before.alpha)
    same_row(reopened, 0, update, 0)
    same_row(reopened, 2, before, 2)
    same_row(out, 0, update, 0)
    same_row(out, 1, before, 1)
    same_row(out, 2, update, 1)
    same_row(out, 3, before, 3)
    history = out.field_ctx["history"][0]
    np.testing.assert_equal(history["it"], [1, 2, 4, 5])
    np.testing.assert_equal(history["accepted_it"], [2, 5])
    assert history["events"] == [(3, "откат"), (6, "откат")]
    assert history["outcome"] == "converged"
    assert history["run_stages"] == [stages[0], dict(stages[1], attempt_offset=3)]
    np.testing.assert_equal(before.cl, [1, 2, 3, 4])
    assert before.field_ctx["history"][0]["outcome"] == "iteration_limit"
