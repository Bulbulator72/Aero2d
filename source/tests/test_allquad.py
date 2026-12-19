"""Topology, wall geometry and compatibility of the all-quad conversion."""
import copy
import numpy as np
import pytest

from aero2d.allquad import subdivide_to_quads
from aero2d.rans_mesh import _connectivity, cell_quality, NodeInterp


def ring_mesh(two_holes=False, *, scale=1., angle=0., translation=(0., 0.)):
    nx, ny = (5, 3) if two_holes else (3, 3)
    holes = {(1, 1): 0, (3, 1): 1} if two_holes else {(1, 1): 0}
    nodes = np.array([(x, y) for y in range(ny + 1) for x in range(nx + 1)], float)
    node = lambda x, y: y * (nx + 1) + x
    cells = []
    for y in range(ny):
        for x in range(nx):
            if (x, y) in holes:
                continue
            q = [node(x, y), node(x + 1, y), node(x + 1, y + 1), node(x, y + 1)]
            if x == 0 and y == 0:
                cells += [q[:3], [q[0], q[2], q[3]]]
            else:
                cells.append(q)
    walls = {}
    for (x, y), body in holes.items():
        q = [node(x, y), node(x + 1, y), node(x + 1, y + 1), node(x, y + 1)]
        for a, b in zip(q, q[1:] + q[:1]):
            walls[tuple(sorted((a, b)))] = body
    far = set()
    for x in range(nx):
        far.add(tuple(sorted((node(x, 0), node(x + 1, 0)))))
        far.add(tuple(sorted((node(x, ny), node(x + 1, ny)))))
    for y in range(ny):
        far.add(tuple(sorted((node(0, y), node(0, y + 1)))))
        far.add(tuple(sorted((node(nx, y), node(nx, y + 1)))))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    nodes = scale * nodes @ rotation.T + np.asarray(translation)
    mesh = _connectivity(nodes, cells, walls, far, [])
    mesh.generator = "public fixture"
    return mesh


@pytest.mark.parametrize('two_holes,scale,angle,translation', [
    (False, 1., 0., (0., 0.)),
    (True, .8, .43, (10., -3.)),
    (True, 2.1, -.72, (-2., 5.)),
])
def test_conformal_subdivision_preserves_domain_boundaries_and_body_tags(two_holes, scale, angle, translation):
    seed = ring_mesh(two_holes, scale=scale, angle=angle, translation=translation)
    before = copy.deepcopy(seed)
    result = subdivide_to_quads(seed)
    ntri = sum(len(c) == 3 for c in seed.cells)
    nquad = sum(len(c) == 4 for c in seed.cells)
    assert result.n_cells == 3 * ntri + 4 * nquad
    assert all(len(c) == 4 for c in result.cells)
    np.testing.assert_array_equal(result.nodes[:len(seed.nodes)], seed.nodes)
    np.testing.assert_allclose(result.volume.sum(), seed.volume.sum(), rtol=1e-11)
    q = cell_quality(result)
    assert q['det'].min() > 0 and q['quality'].min() > 0
    assert np.isfinite(q['nonortho']).all()
    assert int((result.face_tag == 1).sum()) == 2 * int((seed.face_tag == 1).sum())
    assert int((result.face_tag == 2).sum()) == 2 * int((seed.face_tag == 2).sum())
    assert set(result.face_body[result.face_tag == 1]) == set(seed.face_body[seed.face_tag == 1])
    for body in set(seed.face_body[seed.face_tag == 1]):
        old = seed.face_area[(seed.face_tag == 1) & (seed.face_body == body)].sum()
        new = result.face_area[(result.face_tag == 1) & (result.face_body == body)].sum()
        assert new == pytest.approx(old, rel=1e-12)
    # Each old edge has exactly one new midpoint, shared by its child cells.
    edge_keys = {tuple(sorted(map(int, e))) for e in result.face_nodes}
    for a, b in seed.face_nodes:
        midpoint = seed.nodes[a] + .5 * (seed.nodes[b] - seed.nodes[a])
        matches = np.flatnonzero(np.all(result.nodes == midpoint, axis=1))
        assert len(matches) == 1
        m = int(matches[0])
        assert tuple(sorted((int(a), m))) in edge_keys
        assert tuple(sorted((m, int(b)))) in edge_keys
        assert tuple(sorted((int(a), int(b)))) not in edge_keys
    # Input remains suitable for reuse/comparison and is never altered.
    np.testing.assert_array_equal(seed.nodes, before.nodes)
    np.testing.assert_array_equal(seed.face_nodes, before.face_nodes)
    assert seed.cells == before.cells


def test_new_quad_mesh_supports_existing_field_interpolator_and_geometric_flux_balance():
    mesh = subdivide_to_quads(ring_mesh(True, scale=.8, angle=.43, translation=(10., -3.)))
    interp = NodeInterp(mesh)
    values = interp(np.ones((mesh.n_cells, 1)), mesh.centroid[:, 0], mesh.centroid[:, 1])
    np.testing.assert_allclose(values, 1., atol=1e-12)
    flux = np.zeros((mesh.n_cells, 2))
    vector = mesh.face_area[:, None] * mesh.face_normal
    np.add.at(flux, mesh.face_cells[:, 0], vector)
    internal = mesh.face_cells[:, 1] >= 0
    np.add.at(flux, mesh.face_cells[internal, 1], -vector[internal])
    np.testing.assert_allclose(flux, 0., atol=2e-15)


def test_thin_translated_cells_are_not_rejected_by_relative_area_roundoff():
    old = ring_mesh()
    nodes = old.nodes * np.array([1., 1e-8]) + np.array([.97, .13])
    walls = {tuple(sorted(map(int, e))): int(b) for e, t, b in zip(old.face_nodes, old.face_tag, old.face_body)
             if t == 1}
    far = {tuple(sorted(map(int, e))) for e, t in zip(old.face_nodes, old.face_tag) if t == 2}
    thin = _connectivity(nodes, old.cells, walls, far, [])
    result = subdivide_to_quads(thin)
    assert np.isfinite(result.centroid).all()
    assert (result.volume > 0).all()
    # Absolute shoelace arithmetic in the existing connector is less accurate
    # here than local shifted polygon areas; the domain is still conserved.
    assert result.volume.sum() == pytest.approx(8e-8, rel=1e-8)


@pytest.mark.parametrize('failure', ['concave', 'duplicate', 'bad_tag', 'missing_face', 'nonfinite', 'nonmanifold',
                                     'same_oriented_edge', 'wrong_owner', 'wrong_face_direction'])
def test_invalid_seed_is_rejected_without_modifying_it(failure):
    mesh = ring_mesh()
    if failure == 'concave':
        cell = next(c for c in mesh.cells if len(c) == 4)
        mesh.nodes[cell[2]] = .8 * mesh.nodes[cell[0]] + .2 * mesh.nodes[cell[2]]
    elif failure == 'duplicate':
        mesh.cells[0][1] = mesh.cells[0][0]
    elif failure == 'bad_tag':
        mesh.face_tag[np.flatnonzero(mesh.face_tag == 1)[0]] = 0
    elif failure == 'missing_face':
        mesh.face_nodes = mesh.face_nodes[:-1]
    elif failure == 'nonfinite':
        mesh.nodes[0, 0] = np.nan
    elif failure == 'nonmanifold':
        mesh.cells.append(mesh.cells[0].copy())
    elif failure == 'same_oriented_edge':
        mesh.cells.append(mesh.cells[-1].copy())
    elif failure == 'wrong_owner':
        mesh.face_cells[0, 0] = len(mesh.cells) + 1
    elif failure == 'wrong_face_direction':
        mesh.face_nodes[0] = mesh.face_nodes[0, ::-1]
    with pytest.raises(ValueError, match='All-quad'):
        subdivide_to_quads(mesh)
