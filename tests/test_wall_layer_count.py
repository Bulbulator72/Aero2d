import numpy as np
import pytest

from aero2d.geometry import naca4
from aero2d.rans_mesh import build_mesh, validate_wall_layer_count, wall_layer_thickness


@pytest.mark.parametrize("count", [-1, 1, 2.5, True])
def test_wall_layer_count_must_be_an_integer(count):
    with pytest.raises(ValueError, match="число рядов"):
        validate_wall_layer_count(count)


def _column_heights(mesh):
    """Follow opposite quad edges from a smooth patch on the upper surface."""
    at_wall = np.flatnonzero((mesh.face_tag == 1) & (mesh.face_center[:, 1] > 0))
    start = at_wall[np.argmin(abs(mesh.face_center[at_wall, 0] - 0.4))]
    faces = {tuple(sorted(edge)): owners for edge, owners in zip(mesh.face_nodes, mesh.face_cells)}
    edge = tuple(sorted(mesh.face_nodes[start]))
    cell = mesh.face_cells[start, 0]
    heights = []
    seen = set()
    while cell >= 0 and len(mesh.cells[cell]) == 4:
        assert cell not in seen
        seen.add(cell)
        vertices = mesh.cells[cell]
        sides = [tuple(sorted((vertices[j], vertices[(j + 1) % 4]))) for j in range(4)]
        next_edge = sides[(sides.index(edge) + 2) % 4]
        heights.append(np.linalg.norm(mesh.nodes[list(next_edge)].mean(axis=0)
                                      - mesh.nodes[list(edge)].mean(axis=0)))
        cell = next(int(owner) for owner in faces[next_edge] if owner != cell)
        edge = next_edge
    return np.asarray(heights)


@pytest.mark.parametrize("cblock", [True, False], ids=["cblock", "gmsh"])
def test_requested_row_count_and_growth_reach_wall_column(cblock):
    pytest.importorskip("gmsh")
    count, ratio = 16, 1.15
    mesh = build_mesh([naca4("0012", 60)], re=1e6, yplus=1, ratio=ratio, cblock=cblock,
                      layer_count=count, wake_block=0, far_radius=5, far_size=1, slot_size=0.02)
    first_height = 1 / (1e6 * np.sqrt(0.013 * (1e6 ** (-1 / 7))))
    assert mesh.wall_layer_target_thickness == pytest.approx(wall_layer_thickness(first_height, ratio, count))
    heights = _column_heights(mesh)
    assert len(heights) == count
    assert heights[0] == pytest.approx(first_height, rel=0.02)
    np.testing.assert_allclose(heights[1:] / heights[:-1], ratio, rtol=0.02)
