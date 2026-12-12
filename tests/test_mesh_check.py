"""Finite-volume geometry guard, independent of generator quality thresholds."""
import numpy as np
import pytest

from aero2d.mesh_check import validate_rans_mesh
from aero2d.rans_mesh import _connectivity, cell_quality
from tests.test_structured_refine import rectangle_mesh


def quad(nodes):
    return _connectivity(np.asarray(nodes, float), [[0, 1, 2, 3]], {(0, 1): 0},
                         {(1, 2), (2, 3), (0, 3)}, [])


def test_positive_area_concave_quad_is_rejected_with_coordinates():
    mesh = quad([(0, 0), (1, 0), (.3, .3), (0, 1)])
    assert mesh.volume[0] > 0 and cell_quality(mesh)["det"][0] < 0
    with pytest.raises(ValueError, match=r"Ячейка 1 .*x=.*y=.*Невыпуклая"):
        validate_rans_mesh(mesh)


def test_folded_triangles_with_positive_areas_are_not_accepted():
    p = np.array([(0., 0.), (1., 0.), (.5, .5), (.7, .2)])
    mesh = _connectivity(p, [[0, 1, 2], [1, 0, 3]], {(0, 2): 0}, {(1, 2), (0, 3), (1, 3)}, [])
    assert (mesh.volume > 0).all()
    with pytest.raises(ValueError, match="ориентация"):
        validate_rans_mesh(mesh)


@pytest.mark.parametrize("scale", [1., 1e3, 1e-3])
def test_low_quality_but_positive_jacobian_is_not_an_error(scale):
    # The upper and lower boundaries are nearly parallel to the side edges.
    mesh = quad(scale * np.array([(0, 0), (2, 0), (3, .002), (1, .002)]))
    assert cell_quality(mesh)["quality"][0] < .01
    assert validate_rans_mesh(mesh) is None


def test_mixed_mesh_with_two_wall_bodies_and_thin_stretched_cells():
    validate_rans_mesh(rectangle_mesh(5, 3, holes={(1, 1): 0, (3, 1): 1}, mixed=True))
    validate_rans_mesh(quad([(999, .01), (1000, .01), (1000, .01000001), (999, .01000001)]))


@pytest.mark.parametrize("name,index,value", [
    ("nodes", (0, 1), np.nan),
    ("volume", 2, -1.),
    ("volume", 1, 2.),
    ("wall_dist", 3, 0.),
    ("centroid", (0, 0), np.inf),
    ("centroid", (0, 0), 2.),
    ("face_center", (2, 1), 0.),
    ("face_area", 3, 0.),
    ("face_normal", (1, 0), -1.),
    ("face_tag", 0, 0),
    ("face_tag", 1, 2),
    ("face_tag", 1, 8),
    ("face_body", 0, -1),
    ("face_body", 0, 5),
    ("face_nodes", (1, 0), -1),
    ("face_nodes", (0, 0), 8),
    ("face_cells", (0, 0), 4),
    ("face_cells", (1, 1), 3),
    ("face_cells", (1, 1), 0),
    ("face_cells", (0, 1), -2),
])
def test_nonphysical_geometry_and_invalid_owner_or_boundary(name, index, value):
    mesh = rectangle_mesh()
    getattr(mesh, name)[index] = value
    with pytest.raises(ValueError, match="Сетка RANS"):
        validate_rans_mesh(mesh)


def test_wrong_array_sizes_and_duplicate_faces():
    mesh = rectangle_mesh()
    mesh.centroid = mesh.centroid[:-1]
    with pytest.raises(ValueError, match="размер"):
        validate_rans_mesh(mesh)
    mesh = rectangle_mesh()
    for name in ("face_area", "face_normal", "face_center", "face_nodes", "face_cells", "face_body", "face_tag"):
        data = getattr(mesh, name)
        data[3] = data[0]
    with pytest.raises(ValueError, match="несколько раз"):
        validate_rans_mesh(mesh)


@pytest.mark.parametrize("vertices", [[0, 1], [0, 1, 4, 4], [0, -1, 4, 3], [0, 3, 4, 1], [0., 1., 4., 3.]])
def test_invalid_cell_vertices(vertices):
    mesh = rectangle_mesh()
    mesh.cells[0] = vertices
    with pytest.raises(ValueError, match="Сетка RANS"):
        validate_rans_mesh(mesh)


def test_boundary_tags_must_include_far_field():
    mesh = rectangle_mesh()
    mesh.face_body[mesh.face_tag == 2] = 0
    mesh.face_tag[mesh.face_tag == 2] = 1
    with pytest.raises(ValueError, match="внешняя граница"):
        validate_rans_mesh(mesh)


def test_saved_non_ogrid_cannot_start_rans_with_concave_cell(monkeypatch):
    from aero2d import rans
    from aero2d.geometry import naca4

    mesh = quad([(0, 0), (1, 0), (.3, .3), (0, 1)])
    monkeypatch.setattr(rans, "_jnp", lambda: (None, np))
    monkeypatch.setattr(rans.RansSolver, "solve", lambda *a, **k: pytest.fail("invalid mesh reached solve"))
    with pytest.raises(ValueError, match=r"Ячейка 1 .*x=.*y=.*Невыпуклая"):
        rans.rans_polar([naca4("0012")], [0.], 1e6, mesh=mesh, coarse_start=False)
