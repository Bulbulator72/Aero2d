"""Geometry-only tests of the manual C-block brush, with no solver state."""
from copy import deepcopy

import numpy as np
import pytest

from aero2d.mesh_brush import Stroke, _strength, paint_mesh
from aero2d.mesh_check import validate_rans_mesh
from aero2d.rans_mesh import _connectivity
from tests.test_local_refine import boundary, hybrid


def test_fast_drag_covers_finite_segments_and_round_caps():
    # One long drag followed by a turn. A line extension or a chord joining
    # the first and last samples would incorrectly paint the last two points.
    stroke = Stroke(((0., 0.), (100., 0.), (100., 60.)), .1, 4)
    points = np.array([(50., 0.), (100., 30.), (-1.5, 0.), (100., 61.5),
                       (50., 2.), (103., 0.), (50., 30.)])
    np.testing.assert_allclose(_strength(points, [stroke], 20.), [2., 2., 1., 1., 0., 0., 0.])


def test_click_repeated_samples_and_overlaps_take_finest_target_only():
    p = (1., 2.)
    click = Stroke((p,), 1., 4)
    stationary = Stroke((p, p), 1., 4)
    wide = Stroke((p,), 2., 2)
    points = np.array([(1., 2.), (1., 2.5), (1., 2.75), (1., 3.5), (1., 4.)])
    np.testing.assert_allclose(_strength(points, [click], 1.), [2., 2., 1., 0., 0.])
    for strokes in ([click, wide], [wide, stationary, click, wide]):
        np.testing.assert_allclose(_strength(points, strokes, 1.), [2., 2., 1., .5, 0.])


def wake_grid(scale):
    """Unit squares split into triangles above one row of wall quads."""
    nx, ny = 32, 24
    nodes = np.array([(x, y) for y in range(ny+1) for x in range(nx+1)], float) * scale
    cells, wall, far = [], {}, set()
    for j in range(ny):
        for i in range(nx):
            a = j * (nx+1) + i
            b, c, d = a+1, a+nx+2, a+nx+1
            if j == 0:
                wall[a, b] = 0
                cells.append([a, b, c, d])
            else:
                cells.extend([[a, b, c], [a, c, d]])
            if i == 0:
                far.add((a, d))
            if i == nx-1:
                far.add((b, c))
            if j == ny-1:
                far.add((d, c))
    mesh = _connectivity(nodes, cells, wall, far, ())
    mesh.generator = "С-блок"
    return mesh


@pytest.mark.parametrize("factor", [2, 4])
def test_linear_size_in_wake_feathered_transition_and_scale_invariance(factor):
    source = wake_grid(1.)
    stroke = Stroke(((8., 12.), (24., 12.)), .15, factor)
    new = paint_mesh(source, [stroke], chord=40.)
    validate_rans_mesh(new)
    assert new.volume.sum() == pytest.approx(source.volume.sum())
    assert boundary(new) == boundary(source)
    assert new.brush_refinement["added"] == new.n_cells - source.n_cells > 0
    assert new.brush_refinement["quality_min"] >= .5
    assert new.brush_refinement["volume_ratio_max"] <= 5.
    assert new.brush_refinement["nonortho_max"] <= 60.
    # This wake lies beyond the residual-driven refinement's 0.2c limit.
    x, y = new.centroid.T
    mid = (x > 10.) & (x < 22.)
    dist = np.abs(y - 12.)
    core = mid & (dist < 2.)
    assert core.any() and np.all(new.wall_dist[core] > .2 * 40.)
    np.testing.assert_allclose(new.volume[core], .5 / factor**2)
    bands = [new.volume[mid & (dist >= i) & (dist < i+1)].mean() for i in range(8)]
    assert np.all(np.diff(bands) >= 0.) and any(bands[0] < v < .5 for v in bands)
    assert bands[-1] == .5
    # Every inserted vertex is inside the capsule, including the two ends.
    x, y = new.nodes[len(source.nodes):].T
    assert np.all(np.hypot(x - np.clip(x, 8., 24.), y - 12.) < .15 * 40.)

    mm = Stroke(((8000., 12000.), (24000., 12000.)), .15, factor)
    scaled = paint_mesh(wake_grid(1000.), [mm], chord=40000.)
    assert scaled.cells == new.cells
    np.testing.assert_allclose(scaled.nodes, 1000. * new.nodes)


def test_empty_selection_fan_protection_and_independence_of_preview():
    source = hybrid(fan=True)
    old = deepcopy(source)
    assert paint_mesh(source, [], chord=1.) is source
    # The disc overlaps the wall, the corner fan and the exterior.
    mark = Stroke(((.5, 1.5),), 2., 4)
    new = paint_mesh(source, [mark], chord=1.)
    assert new.n_cells > old.n_cells
    assert boundary(new) == boundary(old)
    assert new.cells[:7] == old.cells[:7]
    assert new.brush_refinement["first_height_max_change"] == 0.
    np.testing.assert_array_equal(new.nodes[:len(old.nodes)], old.nodes)
    for name in ("wall_dist", "centroid", "volume"):
        np.testing.assert_array_equal(getattr(new, name)[:7], getattr(old, name)[:7])
    assert not hasattr(new, "local_refinement")
    new.nodes[0, 0] = 20.
    new.cells[0][0] = 100
    new.mesh_opts["layer_count"] = 42
    assert source.mesh_opts == old.mesh_opts and source.cells == old.cells
    assert not hasattr(source, "brush_refinement")
    np.testing.assert_array_equal(source.nodes, old.nodes)


@pytest.mark.parametrize("points,radius,factor", [
    ((), 1., 2), (((0., np.nan),), 1., 2), (((1.,),), 1., 2),
    (((0., 0.),), 0., 2), (((0., 0.),), np.inf, 2), (((0., 0.),), 1., 3),
])
def test_reject_invalid_stroke(points, radius, factor):
    with pytest.raises(ValueError):
        Stroke(points, radius, factor)


def test_reject_wrong_mesh_type_invalid_topology_and_residual_adaptation():
    stroke = Stroke(((2.5, 2.5),), .5, 2)
    mesh = hybrid()
    with pytest.raises(ValueError, match="хорда"):
        paint_mesh(mesh, [stroke], chord=np.nan)
    mesh.generator = "gmsh"
    with pytest.raises(ValueError, match="гибридного"):
        paint_mesh(mesh, [stroke], chord=1.)
    mesh = hybrid()
    mesh.local_refinement = {}
    with pytest.raises(ValueError, match="адаптации"):
        paint_mesh(mesh, [stroke], chord=1.)
    mesh = hybrid()
    mesh.volume[0] = -1.
    with pytest.raises(ValueError, match="Сетка RANS"):
        paint_mesh(mesh, [stroke], chord=1.)


def test_no_exterior_hit_and_quality_failure_leave_original_unchanged():
    source = hybrid(layer_height=3.)
    old = deepcopy(source)
    with pytest.raises(ValueError, match="внешних треугольников"):
        paint_mesh(source, [Stroke(((2.5, .5),), .25, 2)], chord=1.)
    # The stroke itself is safe, but an existing ratio of 6 fails the full check.
    with pytest.raises(ValueError, match="Volume change"):
        paint_mesh(source, [Stroke(((2.5, 5.5),), .7, 2)], chord=1.)
    assert source.cells == old.cells and not hasattr(source, "brush_refinement")
    np.testing.assert_array_equal(source.nodes, old.nodes)
