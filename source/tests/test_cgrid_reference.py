"""Conformal C/H reference blocks and a preserved normal wall step."""

from pathlib import Path

import numpy as np

from aero2d.icem_cgrid_reference import (
    REFERENCE_HEIGHT, build_reference_layout, prepare_reference_envelope,
)
from aero2d.icem_ogrid_exterior import build_compact_exterior
from aero2d.icem_ogrid_layers import _layers
from aero2d.multi import load_multi


def test_reference_connects_both_wakes_and_preserves_normal_height():
    example = Path(__file__).resolve().parents[1] / 'examples' / 'nlr7301_gap26.dat'
    elements = load_multi(example)
    layers = _layers(elements, 1., 1e6, 1., 1.2, .006, .01, 1.2, .008, None,
                     first_height=REFERENCE_HEIGHT)
    mesh = build_compact_exterior(elements, layers, chord=1., far_radius=10., far_size=8.,
                                  growth=.25, cell_limit=400_000)
    wall_faces = mesh.face_tag == 1
    wall_and_first_row = np.unique(np.asarray(mesh.cells)[mesh.face_cells[wall_faces, 0]])
    expected = mesh.nodes[wall_and_first_row].copy()
    prepare_reference_envelope(mesh, elements, chord=1., size=.008, length=1.2, smooth=False)
    result = build_reference_layout(mesh, elements, chord=1., size=.008, cell_limit=400_000)

    assert result.n_cells == mesh.n_cells <= 400_000
    assert result.icem_report['outer_blocks'] == 9
    np.testing.assert_array_equal(result.nodes[wall_and_first_row], expected)
    boundary = result.nodes[np.unique(result.face_nodes[result.face_tag == 2])]
    outlet = max(max(e.x) for e in elements) + 14.
    np.testing.assert_allclose(boundary[:, 0].max(), outlet)
    for name in ('Main wake', 'Flap wake'):
        block = next(b for b in result.structured_blocks if b['name'] == name)
        np.testing.assert_allclose(result.nodes[block['node_ids'][-1], 0], outlet)
        assert block['region'] == 'wake'
    np.testing.assert_allclose(result.structured_requested_h0, REFERENCE_HEIGHT, rtol=1.e-14, atol=0.)


def test_volume_subdivision_splits_wall_tangentially():
    from aero2d._structured_refine import _stable_mesh, finalize_blocks
    from aero2d.icem_ogrid_refine import refine_determinant
    from aero2d.rans_mesh import cell_quality

    points = [(x, y) for y in (0., 1., 2.) for x in (0., 8., 9.)]
    cells = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]]
    wall = {(0, 1): 0, (1, 2): 0}
    far = {(2, 5), (5, 8), (7, 8), (6, 7), (3, 6), (0, 3)}
    mesh = _stable_mesh(points, cells, wall, far, ())
    grid = np.arange(9).reshape(3, 3)
    finalize_blocks(mesh, [dict(name='Test grid', kind='outer', node_ids=grid,
                                cell_ids=np.arange(4).reshape(2, 2))])
    mesh.structured = mesh.all_quad = True
    mesh.structured_requested_h0 = 1.
    mesh.structured_generation = 2
    mesh.structured_seed_fluid_area = 18.
    mesh.icem_report = {}

    assert cell_quality(mesh)['vol_ratio'].max() == 8.
    result = refine_determinant(mesh, (), target=.6, cell_limit=10)
    assert result.n_cells == 6
    assert cell_quality(result)['vol_ratio'].max() == 4.
    assert set(result.nodes[:, 1]) == {0., 1., 2.}


def test_corner_fan_is_shifted_only_for_a_large_wall_area_jump():
    from aero2d.icem_cgrid_wall_refine import _fans_with_area_jump
    from aero2d.icem_ogrid_layers import _first_ring, _layer_topology

    wall = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])

    def selected(height):
        first_ring, _, first, last, sectors = _first_ring(wall, height)
        _, quads = _layer_topology(first, last, sectors, n_layers=1)
        source = dict(nodes=np.vstack((wall, first_ring)), quads=quads)
        return _fans_with_area_jump(source, len(wall), sectors)

    assert len(selected(.1)) == 4
    assert selected(.3) == []
