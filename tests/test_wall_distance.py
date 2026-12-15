"""Distance and wall orientation must refer to the same physical segment."""
from types import SimpleNamespace

import numpy as np
import pytest

from aero2d.rans import RansSolver, wall_direction
from aero2d.rans_mesh import _connectivity
from aero2d.wall_distance import segment_distances, nearest_segments
from benchmarks.verify_wall_distance import exhaustive, thin_cell


@pytest.mark.parametrize("scale", [1., 1000., 1e-3])
def test_exact_against_all_segments_including_endpoints(scale):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(109, 2)) * scale
    b = a + rng.uniform(-1., 1., size=a.shape) * (10. ** rng.uniform(-6., 1., (109, 1))) * scale
    p = rng.normal(size=(714, 2)) * scale
    exact = exhaustive(p, a, b)
    for k in (1, 6):
        d, diff, owner = nearest_segments(p, a, b, k=k)
        np.testing.assert_allclose(d, exact, atol=1e-14 * scale)
        np.testing.assert_allclose(np.linalg.norm(diff, axis=1), d)
        # Reconstruct the nearest foot on the chosen finite segment.
        q = p - diff
        for direction in (a[owner] - q, b[owner] - q):
            assert np.all((direction * diff).sum(axis=1) <= 1e-13 * scale**2)


def test_one_wall_and_legacy_sampled_distance_on_resume(monkeypatch):
    from aero2d import rans
    mesh, expected = thin_cell()
    assert mesh.wall_dist[0] == pytest.approx(expected, rel=1e-13)
    mesh.wall_dist[:] = .000333371838
    monkeypatch.setattr(rans, "_jnp", lambda: (None, np))
    solver = RansSolver(mesh, .2, 1.e6)
    for arr in (mesh.wall_dist, solver.wall_d, solver.J["wd"], solver.J["wd_ex"]):
        assert arr[0] == pytest.approx(expected, rel=1e-13)
    np.testing.assert_allclose(solver.J["gd"], [[0., 1.]], atol=1e-12)


def test_long_face_is_closer_than_any_of_many_short_face_midpoints():
    x = .015
    a = np.array([[0., 0.]] + [[x, .0003 + i * 1e-7] for i in range(60)])
    b = a + [1., 0.]
    b[1:, 0] = x + 1e-5
    m = SimpleNamespace(centroid=np.array([[x, .0001], [-.3, -.4]]), nodes=np.vstack((a, b)),
                        face_nodes=np.arange(2*len(a)).reshape(2, -1).T,
                        face_tag=np.ones(len(a)), face_body=np.r_[7, np.zeros(len(a)-1)])
    d, g, foot, owner = wall_direction(m, k=1, nearest=True)
    np.testing.assert_allclose(d, [.0001, .5])
    np.testing.assert_allclose(foot, [[x, 0.], [0., 0.]], atol=1e-14)
    np.testing.assert_allclose(g, [[0., 1.], [-.6, -.8]], atol=1e-14)
    np.testing.assert_array_equal(owner, [7, 7])


def test_translated_thin_cell_and_clockwise_input():
    mesh, expected = thin_cell()
    pts = mesh.nodes * 1000 + [1200., -430.]
    m = _connectivity(pts, [[3, 2, 1, 0]], {(0,1):0}, {(1,2), (2,3), (0,3)}, [])
    assert m.wall_dist[0] == pytest.approx(1000 * expected, rel=1e-10)
    np.testing.assert_allclose(m.centroid, mesh.centroid * 1000 + [1200., -430.], atol=1e-12)


def test_empty_query_and_degenerate_wall():
    assert not len(segment_distances(np.empty((0, 2)), [[0.,0.]], [[1.,0.]]))
    with pytest.raises(ValueError, match="нулевой длины"):
        segment_distances([[0.,0.]], [[0.,0.]], [[0.,0.]])
