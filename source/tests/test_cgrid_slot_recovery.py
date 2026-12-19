"""Curved C-grid candidates must be checked after returning to physical space."""

from pathlib import Path

import numpy as np
import pytest

from aero2d import icem_cgrid_separator, icem_ogrid_exterior


class _FoldingSeparator:
    clearance = .01
    slope = .25

    def flatten(self, points):
        return points

    def restore(self, grid):
        restored = grid.copy()
        if grid[0, 0, 0] < 3. and grid[-1, 0, 1] < -5.:
            restored[-1, 0] = restored[0, 0]
        return restored


def test_curved_layout_retries_if_the_first_farfield_folds(monkeypatch):
    exterior = icem_ogrid_exterior
    main = exterior._rect(0., 0., 2., 1.)
    flap = exterior._rect(1., -1., 3., 0.)
    margins = []

    def layouts(main, flap, chord):
        for margin, shift in ((.18, 0.), (.28, 4.)):
            margins.append(margin)
            boxes = (main + [shift, 0.], flap + [shift, 0.])
            yield margin, .5, boxes, (.5, .5), None, (main, flap), np.eye(2), .01

    def annulus(ring, rows, box, sides, first_height, last_height):
        grids = []
        for index, (_, spacing) in enumerate(sides):
            start, end = box[index], box[(index + 1) % 4]
            outer = start + spacing[:, None] * (end - start)
            inner = .5 * (outer + box.mean(axis=0))
            grids.append(np.stack((inner, outer)))
        return grids

    separator = _FoldingSeparator()
    sides = [(np.arange(count), np.linspace(0., 1., count)) for count in (3, 2, 3, 2)]
    monkeypatch.setattr(icem_cgrid_separator, 'separator_candidates', lambda *args: iter([separator]))
    monkeypatch.setattr(exterior, '_search_layout', layouts)
    monkeypatch.setattr(exterior, '_join_slot', lambda *args: ((sides, 1), (sides, 1)))
    monkeypatch.setattr(exterior, '_annulus', annulus)
    radial = np.array([0., 1.])
    arguments = dict(chord=1., first_heights=(.01, .01), radial_rows=1, far_rows=1,
                     last_height=.004, source_cells=16, cell_limit=200, radius=50.)

    *_, plan, accepted = exterior._curved_nearfield((main, flap), radial, arguments)

    assert accepted is separator
    assert margins == [.18, .28]
    assert plan['nearbox_margin'] == .28
    assert plan['slot_separator'] == 'curved'


def test_curved_layout_error_distinguishes_fitting_from_block_assembly(monkeypatch):
    exterior = icem_ogrid_exterior
    pair = (np.zeros((4, 2)), np.ones((4, 2)))
    radial = np.array([0., 1.])
    arguments = dict(chord=1.)

    monkeypatch.setattr(icem_cgrid_separator, 'separator_candidates', lambda *args: iter(()))
    with pytest.raises(exterior.CompactLayoutError, match='не найдена гладкая линия'):
        exterior._curved_nearfield(pair, radial, arguments)

    def incompatible_layout(*args, **kwargs):
        raise exterior.CompactLayoutError('после переноса в физические координаты блоки складываются')

    monkeypatch.setattr(icem_cgrid_separator, 'separator_candidates', lambda *args: iter([_FoldingSeparator()]))
    monkeypatch.setattr(exterior, '_mapped_nearfield', incompatible_layout)
    with pytest.raises(exterior.CompactLayoutError, match='линии через щель найдены.*блоки складываются'):
        exterior._curved_nearfield(pair, radial, arguments)


def test_flap_above_main_restores_wall_orientation_and_connectivity():
    from aero2d.geometry import Airfoil
    from aero2d.icem_cgrid_reference import (
        REFERENCE_HEIGHT, build_reference_layout, orient_reference_elements,
        restore_reference_orientation,
    )
    from aero2d.icem_cgrid_wall_refine import _normal_height_error
    from aero2d.icem_ogrid_layers import _layers
    from aero2d.multi import load_multi

    example = Path(__file__).resolve().parents[1] / 'examples' / 'nlr7301_gap26.dat'
    original = load_multi(example)
    physical = [Airfoil(e.x, -e.y, e.name) for e in original]
    working, reflected = orient_reference_elements(physical)
    assert reflected
    for reference, element in zip(original, working):
        np.testing.assert_array_equal(element.coords(), reference.coords())

    limit = 400_000
    layers = _layers(working, 1., 1e6, 1., 1.2, .006, .01, 1.2, .008, None,
                     first_height=REFERENCE_HEIGHT)
    compact = icem_ogrid_exterior.build_compact_exterior(
        working, layers, chord=1., far_radius=10., far_size=8., growth=.25, cell_limit=limit)
    mesh = build_reference_layout(compact, working, chord=1., size=.008, cell_limit=limit)
    guide = dict(alpha=-10.1, lanes=[dict(body=0, trace=[[1., .05], [1.2, .04]])])
    mesh.icem_report['reference_wake_guide'] = guide
    result = restore_reference_orientation(mesh, physical, cell_limit=limit)

    assert result.icem_report['reflected_slot_layout']
    restored_guide = result.icem_report['reference_wake_guide']
    assert restored_guide['alpha'] == 10.1
    assert restored_guide['lanes'][0]['trace'] == [[1., -.05], [1.2, -.04]]
    assert guide['lanes'][0]['trace'] == [[1., .05], [1.2, .04]]
    assert result.all_quad and result.n_cells == mesh.n_cells <= limit
    np.testing.assert_array_equal(result.nodes, mesh.nodes * (1., -1.))
    assert len(result.structured_interfaces) == len(mesh.structured_interfaces) > 0
    for interface in result.structured_interfaces:
        np.testing.assert_array_equal(interface['node_ids_a'], interface['node_ids_b'][::-1])

    def wall_owners(m):
        wall = m.face_tag == 1
        return {tuple(sorted(edge)): body for edge, body in zip(m.face_nodes[wall], m.face_body[wall])}

    assert wall_owners(result) == wall_owners(mesh)
    assert set(wall_owners(result).values()) == {0, 1}
    boundary = result.face_tag != 0
    owners = result.face_cells[boundary, 0]
    to_face = result.face_center[boundary] - result.centroid[owners]
    assert np.all(np.einsum('ij,ij->i', result.face_normal[boundary], to_face) > 0.)
    assert _normal_height_error(result, result.nodes, REFERENCE_HEIGHT) < 1.e-12
