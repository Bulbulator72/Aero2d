"""Cold-start tangents and read-only diagnostics on meshes with known geometry."""
import numpy as np
import pytest

from aero2d import rans
from aero2d.mesh_check import validate_rans_mesh
from aero2d.mesh_diagnostics import face_metrics, face_quality_rows, mesh_diagnostics
from aero2d.rans_mesh import _connectivity
from tests.test_structured_refine import rectangle_mesh


def test_fr1_uniform_and_simple_shear_tangents():
    pytest.importorskip("jax")
    jax, jnp = rans._jnp()
    s = object.__new__(rans.RansSolver)
    s.jnp, s.nc, s.rc_smooth = jnp, 2, 0
    s.J = {side: jnp.array([], dtype=int) for side in ("iL", "iR")}
    s._lsq = lambda field: jnp.zeros((*field.shape, 2))
    w = jnp.ones((2, 5))
    g = jnp.zeros((2, 5, 2)).at[1, 1, 1].set(1.)
    dg = jnp.zeros_like(g).at[:, 2, 0].set(1.)
    # At unit shear r* = (1 + t)/(1 - t), so f_r1 = 1 + 2t near t = 0.
    f, df = jax.jvp(lambda grad: s.fr1(w, grad), (g,), (dg,))
    np.testing.assert_allclose(f, [0., 1.])
    np.testing.assert_allclose(df, [0., 2.])


def test_interior_face_and_worst_of_two_neighbours():
    mesh = rectangle_mesh(3, 1)
    faces, values = face_metrics(mesh)
    assert len(faces) == 2
    np.testing.assert_allclose(values["face_offset"], 0.)
    np.testing.assert_allclose(values["face_balance"], .5)
    # Shift centre 0 near the right face. Intercept at y = 1.25, beyond its end.
    mesh.centroid[0] = [.99, .5 + .75 * .51 / .5]
    rows, cells = face_quality_rows(mesh)
    np.testing.assert_allclose(cells["face_offset"], [1.5, 1.5, 0.])
    np.testing.assert_allclose(cells["face_balance"], [1 / 51, 1 / 51, .5])
    for row in rows:
        assert row["n_bad"] == 2 and row["status"] == "warn"
        assert row["xy"] == (1., .5)


@pytest.mark.parametrize("nx", [1, 2])
def test_no_measurable_interior_faces(nx):
    mesh = rectangle_mesh(nx, 1)
    if nx == 2:
        mesh.centroid[0, 0] = 1.25  # both centres on one side
    rows, cells = face_quality_rows(mesh)
    assert all(row["status"] == "na" and row["worst"] is None for row in rows)
    assert all(not data.count() for data in cells.values())


def test_face_warning_is_advisory_and_report_does_not_edit_mesh():
    nodes = np.array([(x, y) for y in (0, 1) for x in (0, 1, 31)], float)
    mesh = _connectivity(nodes, [[0, 1, 4, 3], [1, 2, 5, 4]], {(0, 1): 0, (1, 2): 0},
                         {(0, 3), (2, 5), (3, 4), (4, 5)}, [])
    validate_rans_mesh(mesh)
    before = {k: v.copy() for k, v in vars(mesh).items() if isinstance(v, np.ndarray)}
    rows, cells = face_quality_rows(mesh)
    np.testing.assert_allclose(cells["face_balance"], 1 / 31)
    assert next(r for r in rows if r["key"] == "face_balance")["n_bad"] == 2
    assert "граней хуже ориентира: 1/1" in mesh_diagnostics(mesh)
    for k, v in before.items():
        np.testing.assert_array_equal(getattr(mesh, k), v)
    validate_rans_mesh(mesh)
