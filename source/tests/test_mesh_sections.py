import numpy as np
import pytest

from aero2d.mesh_sections import _section, mesh_sections
from tests.test_structured_refine import rectangle_mesh


@pytest.mark.parametrize("scale", [1., 1e-3, 1000.])
def test_gap_and_wake_use_physical_lengths_and_unique_crossings(scale):
    # The gap follows three collinear internal edges. The wake measurement
    # is centred on the blunt tip at (6, 3.5), not on either corner.
    mesh = rectangle_mesh(15, 7, holes={(1, 3): 0, (5, 3): 1})
    mesh.nodes = (mesh.nodes + [-3., 1.1]) * scale
    sections = mesh_sections(mesh, 24 * scale)
    assert sections["gap"].pop("pair") == (0, 1)
    assert sections["gap"] == pytest.approx(dict(count=3, length=3 * scale, largest=scale))
    assert sections["wake"] == pytest.approx(dict(count=3, length=2.4 * scale, largest=scale))


def test_shortest_gap_of_three_bodies_and_diagonal_cut_through_vertex():
    mesh = rectangle_mesh(13, 8, holes={(1, 1): 0, (6, 1): 2, (9, 4): 1})
    gap = mesh_sections(mesh, 2.)["gap"]
    assert gap.pop("pair") == (1, 2)
    assert gap == pytest.approx(dict(count=2, length=np.sqrt(8), largest=np.sqrt(2)))


def test_partial_segments_triangle_and_domain_exclusion():
    mesh = rectangle_mesh(3, 3, mixed=True)
    stats = _section(mesh, np.array([.25, .6]), np.array([2.5, .6]))
    assert stats == pytest.approx(dict(count=4, length=2.25, largest=1.))
    assert mesh_sections(mesh, 1.) == dict(gap=None, wake=None)
    assert _section(mesh, np.array([1., 1.]), np.array([3.1, 1.])) is None
    assert _section(mesh, np.array([0., 0.]), np.array([2., 0.])) is None
    hole = rectangle_mesh(4, 4, holes={(1, 1): 0})
    assert _section(hole, np.array([0., 1.2]), np.array([3., 1.2])) is None


def test_vertex_to_edge_gap_and_single_interval():
    mesh = rectangle_mesh(10, 5, holes={(1, 1): 0, (3, 1): 1})
    ids = np.unique(mesh.face_nodes[mesh.face_body == 1])
    mesh.nodes[ids, 1] += .4
    gap = mesh_sections(mesh, 1.)["gap"]
    assert gap.pop("pair") == (0, 1)
    assert gap == pytest.approx(dict(count=1, length=1., largest=1.))
