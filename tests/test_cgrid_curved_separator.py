"""A C-grid can use a curved passage while retaining its physical wall layers."""

from pathlib import Path

import numpy as np
import pytest

from aero2d.geometry import Airfoil
from aero2d.icem_cgrid_reference import _reference_blocks
from aero2d.icem_cgrid_separator import separator_candidates
from aero2d.icem_ogrid_exterior import StraightSeparatorError, _frame, build_compact_exterior
from aero2d.icem_ogrid_layers import _layers
from aero2d.multi import load_multi
from aero2d.rans_mesh import cell_quality


def test_curved_passage_preserves_wall_layers_and_block_connections():
    source = load_multi(Path(__file__).resolve().parents[1] / 'examples' / 'nlr7301_gap26.dat')
    frame, _ = _frame(*(element.coords() for element in source))
    elements = []
    for element in source:
        points = element.coords() @ frame
        points[:, 1] += .054*np.exp(-.5*((points[:, 0]-.84)/.08)**2)
        points = points @ frame.T
        elements.append(Airfoil(points[:, 0], points[:, 1], element.name))
    layers = _layers(elements, 1., 1e6, 1., 1.2, .006, .01, 1.2, .008, None)
    options = dict(chord=1., far_radius=50., far_size=8., growth=.25, cell_limit=400_000)

    with pytest.raises(StraightSeparatorError):
        build_compact_exterior(elements, layers, **options)
    mesh = build_compact_exterior(elements, layers, **options, allow_curved_separator=True)

    assert mesh.icem_report['slot_separator'] == 'curved'
    assert mesh.icem_report['separator_clearance'] > 0.
    assert mesh.n_cells <= options['cell_limit']
    np.testing.assert_array_equal(mesh.nodes[:len(layers[0].nodes)], layers[0].nodes)
    assert np.min(cell_quality(mesh)['det']) > 0.
    assert np.asarray(mesh.cells).shape[1] == 4
    _, _, lanes = _reference_blocks(mesh, elements, 1., .008)
    assert {body for body, *_ in lanes} == {0, 1}


def test_curved_separator_rejects_intersecting_contours():
    first = np.array([[0., 0.], [1., 0.], [1., .3], [0., .3]])
    second = first + np.array([.5, -.1])
    assert list(separator_candidates(first, second, 1.)) == []
