"""Venkatakrishnan limiter values and tangents on the compact TE zone."""

import numpy as np
import pytest

from aero2d.rans import RansSolver
from tests.test_structured_refine import rectangle_mesh


@pytest.mark.parametrize(("chord", "zone"), [(1.0, "empty"), (22.0, "partial"), (200.0, "full")])
def test_compact_limiter_matches_masked_full_limiter_and_jvp(chord, zone):
    pytest.importorskip("jax")
    mesh = rectangle_mesh(5, 3, {(1, 1): 0, (3, 1): 1}, mixed=True)
    solver = RansSolver(mesh, 0.18, 2e6, chord=chord)
    solver.turb_model = "sst"
    solver.limiter_k = 0.1
    jax, jnp = solver.jax, solver.jnp

    n_te = np.count_nonzero(solver.lim_te)
    actual_zone = "empty" if n_te == 0 else "full" if n_te == mesh.n_cells else "partial"
    assert solver.limiter_zone == "te" and actual_zone == zone

    # This cell has L and R neighbors and two wall faces. Its positive maximum
    # ties across all three scatter stages, with nonzero tangent at one neighbor.
    wall_count = np.bincount(solver.cw, minlength=mesh.n_cells)
    cell = np.flatnonzero(wall_count == 2)[0]
    neighbors = np.r_[solver.iR[solver.iL == cell], solver.iL[solver.iR == cell]]
    wall = np.flatnonzero(solver.cw == cell)
    if zone == "partial":
        assert solver.lim_te[cell] and not solver.lim_te[neighbors].any()

    w = np.ones((mesh.n_cells, 6))
    w[neighbors] = 2.0
    wv = np.ones((len(solver.cw), 6))
    wv[wall] = -3.0
    wv[wall[-1]] = 2.0
    g = np.zeros((mesh.n_cells, 6, 2))
    g[cell, :, 1] = 2.0
    dw = np.zeros_like(w)
    dw[neighbors[0]] = 1.0
    primals = tuple(map(jnp.asarray, (w, g, wv)))
    tangents = tuple(map(jnp.asarray, (dw, np.zeros_like(g), np.zeros_like(wv))))

    def full(w, g, wv):
        return jnp.where(solver.J["lim_te"][:, None], solver.venkat(w, g, wv), 1.0)

    expected, expected_jvp = jax.jvp(jax.jit(full), primals, tangents)
    actual, actual_jvp = jax.jvp(jax.jit(solver._limiter), primals, tangents)
    if zone != "empty":
        assert np.all(expected[cell] < 1.0)
        assert np.all(np.abs(expected_jvp[cell]) > 1e-8)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(actual_jvp, expected_jvp, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize(("zone", "gather"), [("all", False), ("te", True)])
def test_other_limiter_modes_keep_full_calculation(zone, gather):
    solver = RansSolver.__new__(RansSolver)
    solver.limiter_zone = zone
    solver.limiter_gather = gather
    solver._te_limiter = ()
    full_result = object()
    solver.venkat = lambda w, g, wv: full_result
    assert solver._limiter(None, None, None) is full_result


def test_frozen_limiter_masks_outside_te_and_skips_recalculation(monkeypatch):
    pytest.importorskip("jax")
    mesh = rectangle_mesh(5, 3, {(1, 1): 0, (3, 1): 1}, mixed=True)
    solver = RansSolver(mesh, 0.18, 2e6, chord=22.0)
    solver.turb_model = "sst"
    jnp = solver.jnp
    freestream = solver.freestream(3.0)
    w = np.tile(freestream, (mesh.n_cells, 1))
    w[:, 3] += 0.01 * mesh.centroid[:, 0]
    q = solver.cons(jnp.asarray(w))
    v = jnp.asarray(np.random.default_rng(42).normal(size=q.shape) * 0.01)
    phi = jnp.full_like(q, 0.7)
    masked = jnp.where(solver.J["lim_te"][:, None], phi, 1.0)

    def no_recalculation(*args):
        pytest.fail("the frozen limiter was recalculated")

    monkeypatch.setattr(solver, "_limiter", no_recalculation)
    fns = solver._fns()
    winf, gamma = jnp.asarray(freestream), jnp.asarray(0.0)
    for fn, args in (("res2", (q, winf, gamma)), ("jvp2", (q, v, winf, gamma))):
        calculate = fns[fn]
        actual = calculate(*args, phi)
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual, calculate(*args, masked))
