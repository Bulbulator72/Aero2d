"""Real layer builders retain complete, consistently oriented logical grids."""
import copy

import numpy as np
import pytest

from aero2d._structured_layers import capture_layer_blocks
from aero2d.geometry import naca4
from aero2d.cblock import c_block
from aero2d._cblock_closed import closed_block
from aero2d import _cblock_slot


def assert_capture(block):
    before = copy.deepcopy(block)
    patches = capture_layer_blocks(block)
    ids = np.concatenate([p['cell_ids'].ravel() for p in patches])
    np.testing.assert_array_equal(np.sort(ids), np.arange(len(block['quads'])))
    for p in patches:
        g, cells = p['node_ids'], p['cell_ids']
        corners = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], axis=-1)
        np.testing.assert_array_equal(np.sort(corners.reshape(-1, 4), axis=1),
                                      np.sort(block['quads'][cells.ravel()], axis=1))
        xy = block['nodes'][corners]
        z = xy - xy[..., :1, :]
        following = np.roll(z, -1, axis=-2)
        area = .5 * (z[..., 0] * following[..., 1] - z[..., 1] * following[..., 0]).sum(axis=-1)
        assert (area > 0).all()
        assert p['normal_axis'] in (0, 1) and p['normal_sign'] in (-1, 1)
    for key in ('nodes', 'quads', 'wall', 'outline', 'out_size'):
        np.testing.assert_array_equal(block[key], before[key])
    return patches


@pytest.fixture(scope='module')
def sharp_block():
    af = naca4('0012', 40)
    return c_block(af.x, af.y, 1e-4, 1.3, .006, .015, .2, wake_h1_growth=1.15)


@pytest.fixture(scope='module')
def closed_plain():
    return closed_block([0., 1., 1., 0.], [-.05, -.05, .05, .05],
                        2e-4, 1.3, .006, .04)


@pytest.fixture(scope='module')
def closed_fan():
    return closed_block([0., 1., 1., 0.], [-.05, -.05, .05, .05],
                        2e-4, 1.3, .006, .04, fan_turn=60.)


@pytest.fixture(scope='module')
def blunt_block():
    af = naca4('0012', 40)
    keep = af.x <= .9
    return _cblock_slot.c_block(af.x[keep], af.y[keep], 2e-4, 1.3, .006, .02, .2)


def test_sharp_c_grid_captures_wall_and_self_glued_wake_without_mutation(sharp_block):
    assert not sharp_block.get('closed_wall') and not sharp_block.get('blunt')
    patches = assert_capture(sharp_block)
    assert len(patches) == 1
    p = patches[0]
    assert p['normal_axis'] == 0 and p['normal_sign'] == 1
    assert p['node_ids'].shape[0] == sharp_block['layers'] + 1
    # The first logical row contains both sides of the physical C cut.
    wall_row = p['node_ids'][0]
    assert len(np.unique(wall_row)) < len(wall_row)


def test_closed_without_fan_is_one_periodic_tensor_grid(closed_plain):
    p, = assert_capture(closed_plain)
    assert p['kind'] == 'closed_layer'
    np.testing.assert_array_equal(p['node_ids'][:, 0], p['node_ids'][:, -1])


def test_closed_fans_leave_triangles_for_separate_patches(closed_fan):
    assert len(closed_fan['triangles']) > 0
    patches = assert_capture(closed_fan)
    m = closed_fan['stats']['wall_vertices']
    first = [p for p in patches if p['kind'] == 'closed_first_row']
    fan_vertices = np.unique(closed_fan['triangles'][:, 0])
    assert len(first) <= len(fan_vertices) + 1
    assert len(first) < m
    assert sum(p['cell_ids'].size for p in first) == m
    assert all(p['node_ids'].shape[0] == 2 for p in first)
    assert all(p['normal_axis'] == 0 and p['normal_sign'] == 1 for p in first)
    assert any(p['cell_ids'].shape[1] > 1 for p in first)
    outer = next(p for p in patches if p['kind'] == 'closed_outer')
    assert outer['node_ids'].shape[0] == closed_fan['layers']
    np.testing.assert_array_equal(outer['node_ids'][:, 0], outer['node_ids'][:, -1])


def test_blunt_layer_and_strip_have_separate_normal_directions(blunt_block):
    assert blunt_block.get('blunt')
    patches = assert_capture(blunt_block)
    c = next(p for p in patches if p['kind'] == 'c_layer')
    strip = next(p for p in patches if p['kind'] == 'blunt_strip')
    assert c['normal_axis'] == 0 and c['normal_sign'] == 1
    assert strip['normal_axis'] == 1 and strip['normal_sign'] == -1
    assert len(np.intersect1d(c['node_ids'], strip['node_ids'])) > 2


def test_missing_or_invalid_source_layer_data_is_rejected():
    with pytest.raises(ValueError, match='lacks layer indexing'):
        capture_layer_blocks({})
    with pytest.raises(ValueError, match='invalid source'):
        capture_layer_blocks(dict(nodes=np.zeros((4, 2)), quads=np.array([[0, 1, 2, 3]]), layers=0))


def test_unknown_nonrectangular_cell_order_is_rejected(sharp_block):
    block = copy.deepcopy(sharp_block)
    block['quads'][1] = block['quads'][1, [1, 2, 3, 0]]
    with pytest.raises(ValueError, match='tensor-product'):
        capture_layer_blocks(block)


def test_inconsistent_closed_ring_metadata_is_rejected(closed_plain):
    block = copy.deepcopy(closed_plain)
    block['stats']['wall_vertices'] += 1
    with pytest.raises(ValueError, match='closed-layer'):
        capture_layer_blocks(block)
