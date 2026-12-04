"""A valid curved perimeter can still fold inside a paired Coons block."""
from collections import Counter

import numpy as np
import pytest

from aero2d.icem_multi import _corners, _cross_quality, _fill_quad, _key, _split_paired_face
from aero2d.icem_pairing import _physical_corner_quality


def curved_interfaces():
    t = np.linspace(0, 1, 13)
    bottom_x, top_x = t**2.12525, 1-(1-t)**2.47606
    bottom_y = .31969*np.sin(2*np.pi*bottom_x+.68021)*np.sin(np.pi*bottom_x)
    top_y = 1-.12913*np.sin(2*np.pi*top_x+.13749)*np.sin(np.pi*top_x)
    paths = (np.column_stack((bottom_x, bottom_y)), np.column_stack((np.ones_like(t), t**3.46799)),
             np.column_stack((top_x, top_y))[::-1], np.column_stack((np.zeros_like(t), 1-t**1.60468)))
    points = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
    edges = {}
    for start, path in enumerate(paths):
        end = (start+1)%4
        ids = np.r_[start, np.arange(len(points), len(points)+len(path)-2), end]
        points.extend(path[1:-1].tolist())
        edges[_key(start, end)] = ids if start < end else ids[::-1]
    return points, edges


def test_folded_pair_is_replaced_with_positive_conforming_quads():
    points, edges = curved_interfaces()
    original = np.asarray(points)
    face = np.arange(4)
    counts = {edge: len(ids)-1 for edge, ids in edges.items()}
    assert _physical_corner_quality(original, face, edges) > .12
    with pytest.raises(ValueError, match='paired curved quadrilateral folds'):
        _fill_quad(points, face, edges)

    grids, _, count = _split_paired_face(points, face, edges, counts, 1, max_cells=288)

    cells = np.concatenate([_corners(grid).reshape(-1, 4) for grid in grids])
    assert len(cells) == count <= 288
    _, quality = _cross_quality(np.asarray(points)[cells])
    assert quality.min() > .2
    np.testing.assert_array_equal(points[:len(original)], original)
    ownership = Counter(_key(a, b) for cell in cells for a, b in zip(cell, np.roll(cell, -1)))
    assert max(ownership.values()) == 2
    assert {edge for edge, owners in ownership.items() if owners == 1} == {
        _key(a, b) for side in edges.values() for a, b in zip(side, side[1:])}


def test_fold_repair_respects_a_tight_cell_budget():
    points, edges = curved_interfaces()
    original = np.asarray(points)
    counts = {edge: len(ids)-1 for edge, ids in edges.items()}
    with pytest.raises(ValueError, match='within the cell budget'):
        _split_paired_face(points, np.arange(4), edges, counts, 1, max_cells=1)
    np.testing.assert_array_equal(points, original)
