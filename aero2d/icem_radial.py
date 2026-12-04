"""Validated radial fallback for a curvilinear tensor patch.

The four boundary node arrays are retained exactly.  A logical grid vertex
maps to a point in the physical boundary's visibility kernel; rays through
that vertex provide the remaining nodes.  This is a geometry-only helper.
"""
from __future__ import annotations

import numpy as np


def _quality(xy):
    p = np.stack((xy[:-1, :-1], xy[:-1, 1:],
                  xy[1:, 1:], xy[1:, :-1]), axis=-2)
    after = np.roll(p, -1, axis=-2) - p
    before = p - np.roll(p, 1, axis=-2)
    cross = before[..., 0] * after[..., 1] - before[..., 1] * after[..., 0]
    if not np.isfinite(cross).all() or np.any(cross <= 0):
        return -np.inf
    denominator = np.linalg.norm(before, axis=-1) * np.linalg.norm(after, axis=-1)
    return float(np.min(cross / np.maximum(denominator, 1e-300)))


def _centers(boundary):
    from scipy.optimize import linprog
    origin = boundary.mean(axis=0)
    scale = max(float(np.ptp(boundary, axis=0).max()), 1e-300)
    boundary = (boundary-origin)/scale
    edge = np.roll(boundary, -1, axis=0) - boundary
    length = np.linalg.norm(edge, axis=1)
    usable = length > 0
    edge, starts, length = edge[usable], boundary[usable], length[usable]
    if len(edge) < 3:
        return []
    unit = edge/length[:, None]
    matrix = np.column_stack((unit[:, 1], -unit[:, 0], np.ones(len(unit))))
    rhs = unit[:, 1] * starts[:, 0] - unit[:, 0] * starts[:, 1]
    result = linprog((0., 0., -1.), A_ub=matrix, b_ub=rhs,
                     bounds=((None, None), (None, None), (0., None)), method='highs',
                     options={'primal_feasibility_tolerance': 1e-9,
                              'dual_feasibility_tolerance': 1e-9})
    if not result.success or result.x[2] <= 1e-13:
        return []
    chosen = [result.x[:2]]
    # Alternative interior centers can improve the angles of narrow cells.
    for candidate in (boundary.mean(axis=0),
                      .5 * (boundary.min(axis=0) + boundary.max(axis=0))):
        margin = (edge[:, 0] * (candidate[1] - starts[:, 1])
                  - edge[:, 1] * (candidate[0] - starts[:, 0])) / length
        if np.min(margin) > 1e-13:
            chosen.append(candidate)
    return [origin+scale*center for center in chosen]


def _interpolate(points, parameter):
    position = np.clip(parameter, 0., 1.) * (len(points) - 1)
    index = np.minimum(position.astype(np.int64), len(points) - 2)
    fraction = position - index
    return ((1. - fraction)[..., None] * points[index]
            + fraction[..., None] * points[index + 1])


def best_radial_grid(bottom, right, top, left):
    """Return the best positive-corner radial grid, or ``None``.

    As in a Coons patch, bottom/top run left to right and left/right run
    bottom to top.  Shared boundary coordinates and their counts never move.
    A candidate is accepted only if every fine quad has four positive corner
    cross products.  Concave fixed macro corners therefore fail explicitly.
    """
    bottom, right, top, left = [np.asarray(side, dtype=float)
                                for side in (bottom, right, top, left)]
    ni, nj = len(bottom) - 1, len(left) - 1
    if (ni < 2 or nj < 2 or len(top) != ni + 1 or len(right) != nj + 1
            or any(side.ndim != 2 or side.shape[1] != 2 or not np.isfinite(side).all()
                   for side in (bottom, right, top, left))):
        return None
    if not (np.array_equal(bottom[0], left[0])
            and np.array_equal(bottom[-1], right[0])
            and np.array_equal(top[0], left[-1])
            and np.array_equal(top[-1], right[-1])):
        return None
    boundary = np.concatenate((bottom[:-1], right[:-1],
                               top[::-1][:-1], left[::-1][:-1]))
    centers = _centers(boundary)
    if not centers:
        return None
    u, v = np.meshgrid(np.arange(ni + 1) / ni, np.arange(nj + 1) / nj)
    references = ((.5, .5), (1/3, 1/3), (2/3, 2/3),
                  (1/3, 2/3), (2/3, 1/3), (.25, .5),
                  (.75, .5), (.5, .25), (.5, .75))
    best, best_quality, visited = None, -np.inf, set()
    for horizontal, vertical in references:
        i0 = max(1, min(ni - 1, int(round(ni * horizontal))))
        j0 = max(1, min(nj - 1, int(round(nj * vertical))))
        if (i0, j0) in visited:
            continue
        visited.add((i0, j0))
        u0, v0 = i0 / ni, j0 / nj
        du, dv = u - u0, v - v0
        rho = np.maximum(np.abs(du / np.where(du > 0, 1. - u0, u0)),
                         np.abs(dv / np.where(dv > 0, 1. - v0, v0)))
        safe = np.maximum(rho, 1e-200)
        ub, vb = u0 + du / safe, v0 + dv / safe
        low, high = vb < 1e-10, vb > 1. - 1e-10
        downstream = ub > 1. - 1e-10
        upstream = ~(low | high | downstream)
        physical_boundary = np.zeros(u.shape + (2,))
        for mask, side, parameter in ((low, bottom, ub), (high, top, ub),
                                      (downstream, right, vb), (upstream, left, vb)):
            physical_boundary[mask] = _interpolate(side, parameter[mask])
        for center in centers:
            xy = ((1. - rho)[..., None] * center
                  + rho[..., None] * physical_boundary)
            xy[0], xy[-1], xy[:, 0], xy[:, -1] = bottom, top, left, right
            quality = _quality(xy)
            if quality > best_quality:
                best, best_quality = xy, quality
    return best
