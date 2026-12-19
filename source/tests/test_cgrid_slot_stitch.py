"""Conforming shared stations for the compact two-element C-grid."""

from pathlib import Path

import numpy as np
import pytest

from aero2d.icem_ogrid_exterior import CompactLayoutError, build_compact_exterior
from aero2d.icem_ogrid_layers import _layers
from aero2d.icem_quality import ICEMQualityError
from aero2d.multi import load_multi
from aero2d.rans import mesh_for
from aero2d.rans_mesh import MeshOptions, cell_quality


def test_adaptive_slot_shares_nodes_and_previews_failed_wake_alignment():
    path = Path(__file__).resolve().parents[1] / 'examples' / 'naca2412_flap30.dat'
    elements = load_multi(path)
    layers = _layers(elements, 1., 1e6, 1., 1.2, .006, .01, 1.2, .008, None)
    options = dict(chord=1., far_radius=50., far_size=8., growth=.25, cell_limit=400_000)
    with pytest.raises(CompactLayoutError, match='согласовать сетки на сторонах'):
        build_compact_exterior(elements, layers, **options)

    opts = MeshOptions(cgrid_reference=True, wake_refine=False)
    with pytest.raises(ICEMQualityError, match='предварительный каркас') as rejected:
        mesh_for(elements, 0., 1e6, chord=1., opts=opts)
    mesh = rejected.value.mesh

    assert mesh.icem_report['adaptive_slot_spacing']
    assert rejected.value.report['stage'] == 'wake_topology'
    assert mesh.ogrid and not mesh.ogrid_quality_passed
    assert mesh.all_quad and mesh.n_cells <= options['cell_limit']
    np.testing.assert_array_equal(mesh.nodes[:len(layers[0].nodes)], layers[0].nodes)
    assert cell_quality(mesh)['det'].min() > 0.
    slot_interfaces = []
    for interface in mesh.structured_interfaces:
        a, b = (mesh.structured_blocks[interface[key]] for key in ('block_a', 'block_b'))
        if a['kind'] == b['kind'] == 'outer' and {a['body'], b['body']} == {0, 1}:
            slot_interfaces.append(interface)
            np.testing.assert_array_equal(interface['node_ids_a'], interface['node_ids_b'][::-1])
    assert sum(len(link['face_ids']) for link in slot_interfaces) == mesh.icem_report['slot_intervals']
