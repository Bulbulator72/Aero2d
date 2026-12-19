"""Геометрические сечения сетки в узкой щели и за последней кромкой."""
from __future__ import annotations

import numpy as np

from .wall_distance import nearest_segments


def _section(mesh, start, end):
    """Measure successive intervals along a cut, including partial end cells."""
    delta = end - start
    length = float(np.hypot(*delta))
    tol = 32 * np.finfo(float).eps * max(length, np.abs(start).max(), np.abs(end).max())
    if length <= tol:
        return None
    dx, dy = delta / length
    x, y = (mesh.nodes - start).T
    along = x * dx + y * dy
    side = y * dx - x * dy
    side[np.abs(side) <= tol] = 0.

    # A half-open convention gives even parity for tangencies and counts
    # crossings through vertices once when testing the domain boundary.
    u, v = mesh.face_nodes.T
    positive = side > 0
    cross = positive[u] != positive[v]
    a, b = u[cross], v[cross]
    t = side[a] / (side[a] - side[b])
    cuts = (1 - t) * along[a] + t * along[b]
    boundary = np.sort(cuts[mesh.face_tag[cross] != 0])

    # Include nodes along coincident mesh edges. Multiple faces incident on
    # one vertex give a single cut. A section on an outer wall is undefined.
    on = side == 0
    if on.any():
        i, j = mesh.face_nodes[mesh.face_tag != 0].T
        if np.any(on[i] & on[j] & (np.maximum(along[i], along[j]) > tol)
                  & (np.minimum(along[i], along[j]) < length - tol)):
            return None
        cuts = np.r_[cuts, along[u[on[u]]], along[v[on[v]]]]
    interior = np.sort(cuts[(cuts > tol) & (cuts < length - tol)])
    edges = np.r_[0., interior, length]
    widths = np.diff(edges)
    keep = widths > tol
    mid = edges[:-1][keep] + .5 * widths[keep]
    # Do not silently include space beyond the far field or inside a body.
    if not len(mid) or np.any(np.searchsorted(boundary, mid) % 2 == 0):
        return None
    return dict(count=len(mid), length=length, largest=float(widths.max()))


def mesh_sections(mesh, chord):
    """Сечения в координатах сетки. Номера тел с нуля, размеры в единицах файла.

    За кромкой измеряется фиксированный вертикальный отрезок длиной 0,1c
    на расстоянии 0,25c по x. Положение следа по полю течения не оценивается.
    """
    result = dict(gap=None, wake=None)
    wall = mesh.face_tag == 1
    if not wall.any() or not np.isfinite(chord) or chord <= 0:
        return result
    faces, body = mesh.face_nodes[wall], mesh.face_body[wall]
    points = mesh.nodes[np.unique(faces)]
    tip_x = points[:, 0].max()
    tip_y = points[points[:, 0] == tip_x, 1]
    center = np.array([tip_x + .25 * chord, .5 * (tip_y.min() + tip_y.max())])
    shift = np.array([0., .05 * chord])
    result["wake"] = _section(mesh, center - shift, center + shift)

    # For disjoint polygons at least one endpoint of the shortest connector
    # is a vertex. Test every body's vertices against all the other walls.
    best, connector = np.inf, None
    for label in np.unique(body):
        other = body != label
        if not other.any():
            break
        vertices = mesh.nodes[np.unique(faces[~other])]
        a, b = mesh.nodes[faces[other].T]
        d, diff, owner = nearest_segments(vertices, a, b)
        i = d.argmin()
        if d[i] < best:
            best = d[i]
            pair = tuple(sorted((int(label), int(body[other][owner[i]]))))
            connector = vertices[i], vertices[i] - diff[i]
    if connector is not None:
        gap = _section(mesh, *connector)
        if gap is not None:
            result["gap"] = dict(gap, pair=pair)
    return result
