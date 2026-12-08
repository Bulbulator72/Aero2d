"""Preserve working mesh and incomplete RANS fields across a session restart."""

import builtins
from dataclasses import asdict, replace
import gzip
import pickle

import numpy as np
import pytest

from aero2d import core, rans, rans_mesh
from aero2d.geometry import naca4
from tests.test_structured_refine import rectangle_mesh


def result(alpha, mesh, *, converged=False, offset=0.0):
    """A two-iteration solver output with small field changes below float32 precision."""
    state = 1.0 + offset + np.arange(mesh.n_cells * 5).reshape(-1, 5) * 2.0**-40
    history = {
        "it": np.array([1, 2]),
        "rn": np.array([1.0, 0.1]),
        "rref": 1.0,
        "events": [],
    }
    return rans.RansResult(
        alpha=float(alpha), cl=0.1 * alpha + offset, cd=0.03 + offset,
        cdp=0.02, cdf=0.01, cm=-0.015, converged=converged, iterations=2,
        state=state, history=history,
        elements=[dict(x=np.array([0.05, 0.8]), y=np.array([0.0, 0.0]),
                       cp=np.array([offset - 1.0, -0.5]), cl=0.1 * alpha + offset, cd=0.03 + offset)],
        status="сошлось" if converged else "не сошлось",
    )


def save_and_open(polar, tmp_path):
    path = str(tmp_path / "mesh-session.a2d")
    core.save_session([polar], path)
    return core.load_session(path)[0], path


@pytest.mark.parametrize("use_preview", [False, True])
def test_mesh_recipe_and_working_field_survive_restart(monkeypatch, tmp_path, use_preview):
    opts = rans_mesh.MeshOptions(yplus=0.73, ratio=1.19, growth=0.155, layer_count=18,
                                 wake_refine=False, far_radius=18.0, far_size=2.1)
    criterion = rans.Convergence(orders=5.0, hold=7, cl_tol=1e-4, stall_ok=False)
    foil = naca4("0012")
    mesh = rectangle_mesh()
    builds = []
    calls = []

    def build(elements, **settings):
        builds.append(settings)
        return mesh

    def solve(elements, alphas, re, **settings):
        calls.append(settings)
        return [result(alpha, settings["mesh"], offset=0.25 * (len(calls) - 1))
                for alpha in alphas], settings["mesh"]

    monkeypatch.setattr(rans_mesh, "build_mesh", build)
    monkeypatch.setattr(rans, "rans_polar", solve)
    preview = rans.mesh_for([foil], 2.0, 1e6, opts=opts) if use_preview else None
    current_opts = replace(opts, growth=0.9) if use_preview else opts
    p = core.run_rans(foil, [2.0], 0.15, 1e6, mesh=preview, mesh_opts=current_opts,
                      conv=criterion, coarse_start=False)
    assert len(builds) == 1 and builds[0]["growth"] == 0.155
    assert builds[0]["layer_count"] == 18
    assert p.field_ctx["mesh"] is mesh
    assert p.field_ctx["mesh_opts"] == mesh.mesh_opts == asdict(opts)
    assert p.field_ctx["conv"] == asdict(criterion)

    saved, _ = save_and_open(p, tmp_path)
    saved_ctx = saved.field_ctx
    assert saved_ctx["mesh"] is not mesh
    np.testing.assert_array_equal(saved_ctx["mesh"].nodes, mesh.nodes)
    np.testing.assert_array_equal(saved_ctx["mesh"].face_cells, mesh.face_cells)
    assert saved_ctx["mesh_opts"] == asdict(opts)
    assert saved_ctx["conv"] == asdict(criterion)
    np.testing.assert_array_equal(saved_ctx["states"][0], p.field_ctx["states"][0])
    assert np.any(saved_ctx["states"][0] != saved_ctx["states"][0].astype(np.float32))
    np.testing.assert_array_equal(saved_ctx["history"][0]["rn"], [1.0, 0.1])

    def unexpected_mesh(*args, **kwargs):
        pytest.fail("continuation must reuse the saved mesh")

    original_import = builtins.__import__

    def offline_import(name, *args, **kwargs):
        if name == "gmsh":
            raise ImportError("gmsh unavailable on the destination computer")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(rans, "mesh_for", unexpected_mesh)
    monkeypatch.setattr(builtins, "__import__", offline_import)
    q = core.continue_rans(saved, max_iter=2)
    assert calls[-1]["mesh"] is saved_ctx["mesh"] and calls[-1]["conv"] == criterion
    np.testing.assert_array_equal(calls[-1]["init"][0], saved_ctx["states"][0])
    assert q.field_ctx["mesh_opts"] == asdict(opts)
    assert q.field_ctx["conv"] == asdict(criterion)
    np.testing.assert_array_equal(q.field_ctx["history"][0]["it"], [1, 2, 3, 4])
    np.testing.assert_array_equal(saved_ctx["history"][0]["it"], [1, 2])


def test_second_stop_preserves_angles_not_reached(monkeypatch, tmp_path):
    mesh = rectangle_mesh()
    foil = naca4("0012")

    def initial_result(elements, alphas, re, **kwargs):
        return [result(alpha, mesh, converged=(i == 0), offset=i * 0.01)
                for i, alpha in enumerate(alphas)], mesh

    monkeypatch.setattr(rans, "rans_polar", initial_result)
    initial = core.run_rans(foil, [0.0, 2.0, 4.0], 0.15, 1e6, mesh=mesh, coarse_start=False)
    old, _ = save_and_open(initial, tmp_path)

    def partial_result(elements, alphas, re, **kwargs):
        np.testing.assert_array_equal(alphas, [2.0, 4.0])
        assert kwargs["mesh"] is old.field_ctx["mesh"]
        return [result(alphas[0], kwargs["mesh"], offset=0.4), None], kwargs["mesh"]

    monkeypatch.setattr(rans, "rans_polar", partial_result)
    q = core.continue_rans(old, max_iter=2)
    assert np.isclose(q.cl[1], 0.6)
    for column in ("cl", "cd", "cm", "cdf", "ok"):
        np.testing.assert_array_equal(getattr(q, column)[[0, 2]], getattr(old, column)[[0, 2]])
    np.testing.assert_array_equal(q.cp[2], old.cp[2])
    np.testing.assert_array_equal(q.field_ctx["states"][2], old.field_ctx["states"][2])
    np.testing.assert_array_equal(q.field_ctx["history"][2]["it"], old.field_ctx["history"][2]["it"])


def test_saved_mesh_without_working_field_can_start_from_rest(monkeypatch, tmp_path):
    mesh = rectangle_mesh()
    foil = naca4("0012")

    def stopped_before_working_mesh(elements, alphas, re, **kwargs):
        return [None for _ in alphas], kwargs["mesh"]

    monkeypatch.setattr(rans, "rans_polar", stopped_before_working_mesh)
    p = core.run_rans(foil, [0.0], 0.15, 1e6, mesh=mesh)
    saved, _ = save_and_open(p, tmp_path)
    assert saved.field_ctx["states"] == [None]

    def start(elements, alphas, re, **kwargs):
        assert kwargs["mesh"] is saved.field_ctx["mesh"]
        assert not kwargs["init"]
        assert kwargs["coarse_start"] is False
        return [result(alphas[0], kwargs["mesh"])], kwargs["mesh"]

    monkeypatch.setattr(rans, "rans_polar", start)
    q = core.continue_rans(saved, max_iter=2)
    assert q.field_ctx["states"][0] is not None
    np.testing.assert_array_equal(q.field_ctx["history"][0]["it"], [1, 2])


def test_missing_angle_resumes_only_from_an_accepted_neighbour(monkeypatch):
    mesh = rectangle_mesh()
    foil = naca4("0012")
    accepted = result(0., mesh, converged=True, offset=0.1)
    failed = result(2., mesh, offset=0.2)
    monkeypatch.setattr(rans, "rans_polar",
                        lambda *_, **__: ([accepted, failed, None], mesh))
    initial = core.run_rans(foil, [0., 2., 4.], 0.15, 1e6, mesh=mesh)

    def resume(elements, alphas, re, **settings):
        np.testing.assert_array_equal(alphas, [2., 4.])
        assert set(settings["init"]) == {0}
        assert settings["init"][0] is failed.state
        assert len(settings["seeds"]) == 1
        assert settings["seeds"][0][0] == 0.
        assert settings["seeds"][0][1] is accepted.state
        return [None, None], mesh

    monkeypatch.setattr(rans, "rans_polar", resume)
    core.continue_rans(initial)


def test_read_existing_session_without_mesh_parameters(monkeypatch, tmp_path):
    mesh = rectangle_mesh()

    def solve(elements, alphas, re, **kwargs):
        return [result(alphas[0], kwargs["mesh"])], kwargs["mesh"]

    monkeypatch.setattr(rans, "rans_polar", solve)
    p = core.run_rans(naca4("0012"), [0.0], 0.15, 1e6, mesh=mesh, coarse_start=False)
    p.field_ctx.pop("mesh_opts", None)
    p.field_ctx.pop("conv", None)
    p.field_ctx["states"][0] = p.field_ctx["states"][0].astype(np.float32)
    expected = p.field_ctx["states"][0].astype(np.float64)
    path = tmp_path / "legacy.a2d"
    with gzip.open(path, "wb") as stream:
        pickle.dump(dict(format="aero2d-session", version=1, polars=[p]), stream)
    saved = core.load_session(path)[0]
    np.testing.assert_array_equal(saved.field_ctx["states"][0], expected)
    assert saved.field_ctx["states"][0].dtype == np.float64
    assert saved.field_ctx.get("mesh_opts") is None
    np.testing.assert_array_equal(saved.field_ctx["mesh"].face_cells, mesh.face_cells)
    q = core.continue_rans(saved, max_iter=2)
    assert q.field_ctx["mesh"] is saved.field_ctx["mesh"]
