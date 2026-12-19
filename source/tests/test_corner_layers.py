"""Local robust closed layers retain the wall and reject genuine lack of space."""
from pathlib import Path
import importlib.util

import numpy as np
import pytest

from aero2d.geometry import naca4
from aero2d._cblock_closed import (
    _refine_linear, _refine_linear_graded, _thickness, closed_block,
)


def cut_wall(microscopic=False):
    af = naca4('0012', 80)
    keep = af.x <= .75
    x, y = af.x[keep].copy(), af.y[keep].copy()
    x += 1 - x.max()
    if microscopic:
        tiny = 1e-5
        y_new = y[0] + (y[1] - y[0]) * tiny / (x[0] - x[1])
        x, y = np.insert(x, 1, x[0] - tiny), np.insert(y, 1, y_new)
    return np.column_stack((x, y))


@pytest.fixture(scope='module')
def robust_micro_block():
    wall = cut_wall(True)
    return wall, closed_block(*wall.T, 2e-5, 1.2, .006, .004, robust=True)


def test_arc_length_grading_bounds_work_without_losing_measured_vertices():
    wall = cut_wall(True)
    legacy = _refine_linear(wall, .004)
    refined = _refine_linear_graded(wall, .004)
    assert len(legacy) > 15000
    assert len(refined) < 1000
    assert np.linalg.norm(np.roll(refined, -1, axis=0) - refined, axis=1).max() <= .004 * 1.3
    for point in wall:
        assert np.any(np.all(refined == point, axis=1))


def test_microsegment_false_clearance_rejection_is_repaired(robust_micro_block):
    wall, block = robust_micro_block
    with pytest.raises(ValueError, match='not enough clearance'):
        closed_block(*wall.T, 2e-5, 1.2, .006, .004)
    assert block['stats']['folds'] == 0
    assert block['stats']['min_quality'] >= .3
    assert block['stats']['internal_volume_change'] <= 20
    assert block['stats']['wall_vertices'] < 1000


def test_robust_layer_keeps_wall_segments_and_exact_first_normal_height(robust_micro_block):
    wall, block = robust_micro_block
    nodes = block['nodes']
    for point in wall:
        assert np.any(np.all(nodes == point, axis=1))
    following = np.roll(wall, -1, axis=0)
    edge = following - wall
    for a, b in block['wall']:
        # Both endpoints must belong to one original straight segment.
        p = nodes[[a, b]]
        t = np.einsum('ijk,jk->ij', p[:, None] - wall[None], edge) / (edge * edge).sum(axis=1)
        projected = wall[None] + np.clip(t, 0, 1)[..., None] * edge[None]
        close = np.linalg.norm(p[:, None] - projected, axis=2) < 2e-14
        assert np.any(close.all(axis=0))
    np.testing.assert_allclose(
        [block['stats']['first_height_min'], block['stats']['first_height_max']],
        2e-5, rtol=1e-10, atol=1e-14,
    )
    assert block['stats']['thickness_max'] <= .006


def test_floor_does_not_override_a_real_obstacle_gap():
    wall = np.array([[0., 0.], [1., 0.], [1., .1], [0., .1]])
    obstacle = np.array([[[0., -1e-4], [1., -1e-4]]])
    with pytest.raises(ValueError, match='not enough clearance'):
        _thickness(wall, 2e-5, .006, 23, obstacle, robust=True)


def test_floor_does_not_override_concave_focal_clearance():
    wall = np.array([[0., 0.], [1., 0.], [1., .1], [.5001, .1],
                     [.5001, .0999], [.5, .0999], [.5, .1], [0., .1]])
    with pytest.raises(ValueError, match='not enough clearance'):
        _thickness(wall, 2e-5, .006, 23, (), robust=True)


def test_requested_thickness_is_not_silently_increased():
    wall = np.array([[0., 0.], [1., 0.], [1., .1], [0., .1]])
    with pytest.raises(ValueError, match='not enough clearance'):
        closed_block(*wall.T, 2e-5, 1.2, 1e-5, .01, robust=True)


def test_default_closed_block_preserves_the_immutable_legacy_output():
    path = Path('/workspace/Aero2d-allquad-20261120/aero2d/_cblock_closed.py')
    if not path.is_file():
        pytest.skip('immutable pre-fix snapshot is available in the review workspace')
    spec = importlib.util.spec_from_file_location('_legacy_closed_corner_check', path)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    wall = cut_wall(False)
    args = (*wall.T, 2e-5, 1.2, .006, .004)
    old, default, explicit = legacy.closed_block(*args), closed_block(*args), closed_block(*args, robust=False)
    for result in (default, explicit):
        assert result.keys() == old.keys()
        for key in ('nodes', 'quads', 'triangles', 'outline', 'wall', 'out_size'):
            np.testing.assert_array_equal(result[key], old[key], err_msg=key)
        assert result['stats'] == old['stats']
