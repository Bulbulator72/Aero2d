"""Determinant-driven subdivision and first normal height."""
from types import SimpleNamespace

import numpy as np
import pytest

from aero2d._structured_refine import _stable_mesh, finalize_blocks
from aero2d.icem_ogrid_layers import _first_ring, _layer_topology
from aero2d.icem_ogrid_refine import refine_determinant
from aero2d.icem_quality import repair_icem_mesh, ICEMQualityError
from aero2d.rans_mesh import OGRID_GENERATION, cell_quality, quality_norms


def trapezoid():
    points = np.array([[0., 0.], [1., 0.], [1., 1.], [0., .5]])
    mesh = _stable_mesh(points, [[0, 1, 2, 3]], {(0, 1): 0}, {(1, 2), (2, 3), (0, 3)}, ())
    block = dict(name="Farfield side 1", kind="transition",
                 node_ids=np.array([[0, 1], [3, 2]]), cell_ids=np.array([[0]]))
    finalize_blocks(mesh, [block], allow_thin_transitions=True)
    mesh.structured = mesh.all_quad = True
    mesh.structured_generation = 2
    mesh.structured_requested_h0 = .5
    mesh.structured_seed_fluid_area = mesh.volume.sum()
    mesh.icem_report = {}
    return mesh


def test_plan_refines_needed_direction_and_preserves_wall_normal_edges():
    mesh = trapezoid()
    assert cell_quality(mesh)["det"].min() == .5
    result = refine_determinant(mesh, (), target=.6005, cell_limit=4)
    assert result.n_cells == 2
    quality = cell_quality(result)
    assert quality["det"].min() == pytest.approx(2/3)
    assert quality["quality"].min() >= .5
    assert quality["vol_ratio"].max() <= 5.
    assert quality["nonortho"].max() <= 60.
    np.testing.assert_array_equal(result.nodes[:len(mesh.nodes)], mesh.nodes)
    assert len(result.nodes) == 6
    assert sorted(result.nodes[result.nodes[:, 1] == 0, 0]) == [0., .5, 1.]
    assert result.volume.sum() == pytest.approx(mesh.volume.sum())
    assert mesh.n_cells == 1


def test_plan_rejects_budget_excess_and_determinant_gate_is_specific():
    mesh = trapezoid()
    assert refine_determinant(mesh, (), target=.6005, cell_limit=1) is None
    repair_icem_mesh(mesh, preoptimized=True)
    with pytest.raises(ICEMQualityError, match="Determinant 2x2_min=0.5"):
        repair_icem_mesh(mesh, preoptimized=True, determinant_floor=.6)
    current = SimpleNamespace(ogrid=True, ogrid_generation=OGRID_GENERATION)
    legacy = SimpleNamespace(ogrid=True, ogrid_generation=OGRID_GENERATION-1)
    assert quality_norms(current)["det"] == (.6, .6, True)
    assert quality_norms(legacy)["det"] == (.3, .1, True)


def test_right_angle_wall_fan_is_parallelogram_and_retains_normal_height():
    wall = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    h0 = .02
    points, bases, first, last, sectors = _first_ring(wall, h0)
    _, cells = _layer_topology(first, last, sectors, n_layers=1)
    points = np.vstack((wall, points))
    for cell in cells[len(wall):]:
        a, b, c, d = points[cell]
        np.testing.assert_allclose(a+c, b+d, atol=2e-16)
    for i, cell in enumerate(cells[:len(wall)]):
        a, outer_a, outer_b, b = points[cell]
        edge = b-a
        normal = np.array([edge[1], -edge[0]])/np.linalg.norm(edge)
        assert np.dot(outer_a-a, normal) == pytest.approx(h0)
        assert np.dot(outer_b-b, normal) == pytest.approx(h0)
