"""Conformal all-quadrilateral subdivision of a valid triangle/quad mesh.

Every edge gets one shared division point. A triangle becomes three quads
and a quad becomes four. This preserves the piecewise-linear wall geometry
and boundary labels. Seed layer information can be used to grade the
division of wall-normal edges.
"""
from __future__ import annotations

import numpy as np


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _validate_polygons(points, what):
    """Positive corner Jacobians, with tolerances relative to local edges."""
    following = np.roll(points, -1, axis=1) - points
    previous = np.roll(points, 1, axis=1) - points
    jac = _cross(following, previous)
    scales = np.linalg.norm(following, axis=2) * np.linalg.norm(previous, axis=2)
    bad = (not np.isfinite(points).all() or not np.isfinite(jac).all()
           or np.any(scales <= 0) or np.any(jac <= 32 * np.finfo(float).eps * scales))
    if bad:
        raise ValueError(f"All-quad: {what}: есть вырожденные, невыпуклые или перевёрнутые ячейки")
    shifted = points - points[:, :1, :]
    areas = .5 * _cross(shifted, np.roll(shifted, -1, axis=1)).sum(axis=1)
    if not np.isfinite(areas).all() or np.any(areas <= 0):
        raise ValueError(f"All-quad: {what}: неположительная площадь ячейки")
    return areas


def _wall_split_fractions(seed, ratio):
    from .structured_mesh import _assign_fraction, _radial_edges

    patches = getattr(seed, "seed_logical_blocks", None)
    if not patches:
        raise ValueError("All-quad: для заданного роста нужны исходные пристеночные блоки")
    if not np.isfinite(ratio) or not 1.0 <= ratio < 2.0:
        raise ValueError("All-quad: рост пристеночных рядов должен быть от 1 до 2")
    fraction = 1.0 / (1.0 + ratio)
    fractions = {}
    for patch in patches:
        for wall, outer in _radial_edges(patch):
            _assign_fraction(fractions, wall, outer, fraction)

    wall_nodes = set(seed.face_nodes[seed.face_tag == 1].ravel())
    for cell in seed.cells:
        if len(cell) == 3:
            on_wall = [node for node in cell if node in wall_nodes]
            if len(on_wall) == 1:
                for node in cell:
                    if node != on_wall[0]:
                        _assign_fraction(fractions, on_wall[0], node, fraction)
    return fractions


def subdivide_to_quads(seed, elements=None, *, wall_ratio=None):
    """Return an independent :class:`Mesh` consisting entirely of four-node cells.

    The seed must be a conformal CCW mesh of convex triangles/quadrilaterals,
    with complete wall/farfield tags. Invalid input raises an error; no hybrid
    fallback is returned. The seed object and its arrays are not modified.

    Number of returned cells is exactly ``3*Ntri + 4*Nquad``. Edges are
    bisected by default. With ``wall_ratio``, directed wall-normal edges
    from the captured layer blocks are split at ``1 / (1 + wall_ratio)``
    from the wall side. The caller sets the corresponding seed layer heights.
    """
    from .rans_mesh import _connectivity

    nodes = np.asarray(seed.nodes, dtype=float)
    if nodes.ndim != 2 or nodes.shape[1] != 2 or not np.isfinite(nodes).all():
        raise ValueError("All-quad: некорректные координаты узлов исходной сетки")
    n_cells = len(seed.cells)
    if not n_cells:
        raise ValueError("All-quad: исходная сетка пуста")
    groups = {3: [], 4: []}
    for i, cell in enumerate(seed.cells):
        if len(cell) not in groups:
            raise ValueError("All-quad: исходная сетка должна состоять из треугольников и четырёхугольников")
        raw = np.asarray(cell)
        if (raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer)
                or np.any(raw < 0) or np.any(raw >= len(nodes)) or len(set(raw.tolist())) != len(raw)):
            raise ValueError("All-quad: некорректные индексы вершин исходной ячейки")
        groups[len(cell)].append(i)
    cells_by_kind = {}
    areas = np.empty(n_cells)
    area_roundoff = np.empty(n_cells)
    for kind, indices in groups.items():
        if indices:
            cells = np.asarray([seed.cells[i] for i in indices], dtype=np.int64)
            points = nodes[cells]
            areas[np.asarray(indices)] = _validate_polygons(points, "исходная сетка")
            # New midpoints/centres are rounded in the original coordinate frame.
            # Thin near-wall cells need a length*coordinate-ULP absolute bound,
            # not a relative area tolerance alone.
            perimeter = np.linalg.norm(np.roll(points, -1, axis=1) - points, axis=2).sum(axis=1)
            coordinate_ulp = np.spacing(np.max(np.abs(points), axis=(1, 2)))
            area_roundoff[np.asarray(indices)] = 32 * coordinate_ulp * perimeter
            cells_by_kind[kind] = cells

    # The cell-derived map checks topology independently of cached face arrays.
    # Values are [owner count, midpoint index, first a, first b, owner 1, owner 2].
    # Original nodes stay first.
    edges = {}
    cell_midpoints = []
    for owner, cell in enumerate(seed.cells):
        mids = []
        for a, b in zip(cell, list(cell[1:]) + [cell[0]]):
            a, b = int(a), int(b)
            key = (min(a, b), max(a, b))
            entry = edges.get(key)
            if entry is None:
                entry = [0, len(nodes) + len(edges), a, b, owner, -1]
                edges[key] = entry
            elif entry[2] == a and entry[3] == b:
                raise ValueError("All-quad: соседние ячейки обходят общее ребро в одном направлении")
            else:
                entry[5] = owner
            entry[0] += 1
            if entry[0] > 2:
                raise ValueError("All-quad: у ребра исходной сетки больше двух соседних ячеек")
            mids.append(entry[1])
        cell_midpoints.append(mids)

    face_nodes = np.asarray(seed.face_nodes)
    face_cells = np.asarray(seed.face_cells)
    tags, bodies = np.asarray(seed.face_tag), np.asarray(seed.face_body)
    if (face_nodes.shape != (len(edges), 2) or face_cells.shape != (len(edges), 2)
            or tags.shape != (len(edges),) or bodies.shape != (len(edges),)):
        raise ValueError("All-quad: неполные данные граней исходной сетки")
    if any(not np.issubdtype(a.dtype, np.integer) for a in (face_nodes, face_cells, tags, bodies)):
        raise ValueError("All-quad: индексы и метки граней должны быть целыми числами")
    wall, far, seen_faces = {}, set(), set()
    for face, owners, tag, body in zip(face_nodes, face_cells, tags, bodies):
        key = tuple(sorted(map(int, face)))
        if key in seen_faces or key not in edges:
            raise ValueError("All-quad: грани исходной сетки не соответствуют ячейкам")
        seen_faces.add(key)
        degree, mid, first_a, first_b, first_owner, second_owner = edges[key]
        boundary = degree == 1
        actual_owners = {first_owner} if boundary else {first_owner, second_owner}
        listed_owners = {int(owners[0])} if owners[1] == -1 else set(map(int, owners))
        expected_direction = ((first_a, first_b) if owners[0] == first_owner else (first_b, first_a))
        if (bool(owners[1] == -1) != boundary or (not boundary and tag != 0)
                or listed_owners != actual_owners or tuple(map(int, face)) != expected_direction):
            raise ValueError("All-quad: нарушено соседство граней исходной сетки")
        if boundary:
            a, b = key
            halves = (tuple(sorted((a, mid))), tuple(sorted((mid, b))))
            if tag == 1 and body >= 0:
                wall.update({half: int(body) for half in halves})
            elif tag == 2:
                far.update(halves)
            else:
                raise ValueError("All-quad: граничное ребро исходной сетки без корректной метки")
    if not wall or not far:
        raise ValueError("All-quad: нужны стенки профиля и внешняя граница")

    midpoint_nodes = np.empty((len(edges), 2))
    for (a, b), entry in edges.items():
        mid = entry[1]
        midpoint_nodes[mid - len(nodes)] = nodes[a] + .5 * (nodes[b] - nodes[a])
    fractions = {} if wall_ratio is None else _wall_split_fractions(seed, wall_ratio)
    graded_cells = set()
    for (a, b), fraction in fractions.items():
        entry = edges.get((a, b))
        if entry is None:
            raise ValueError("All-quad: рёбра пристеночных блоков не найдены в исходной сетке")
        midpoint_nodes[entry[1] - len(nodes)] = nodes[a] + fraction * (nodes[b] - nodes[a])
        graded_cells.update(i for i in entry[4:] if i >= 0)
    centers = np.empty((n_cells, 2))
    for kind, indices in groups.items():
        if indices:
            centers[np.asarray(indices)] = nodes[cells_by_kind[kind]].mean(axis=1)
    for i in graded_cells:
        cell = seed.cells[i]
        origin = nodes[cell[0]]
        mids = midpoint_nodes[np.asarray(cell_midpoints[i]) - len(nodes)] - origin
        if len(cell) == 3:
            # The center lies inside the triangle formed by the three splits.
            centers[i] = origin + mids.mean(axis=0)
        else:
            vertices = nodes[cell] - origin
            # For two opposing graded edges the center bisects their joining line.
            centers[i] = origin + (.5 * mids.sum(axis=0) - .25 * vertices.sum(axis=0))
    new_nodes = np.concatenate((nodes.copy(), midpoint_nodes, centers), axis=0)
    center_start = len(nodes) + len(edges)
    count = 3 * len(groups[3]) + 4 * len(groups[4])
    child_cells = np.empty((count, 4), dtype=np.int64)
    offset = 0
    for i, (cell, mids) in enumerate(zip(seed.cells, cell_midpoints)):
        for j, vertex in enumerate(cell):
            child_cells[offset] = (int(vertex), mids[j], center_start + i, mids[j - 1])
            offset += 1
    child_points = new_nodes[child_cells]
    child_areas = _validate_polygons(child_points, "результат разбиения")
    starts = np.r_[0, np.cumsum([len(c) for c in seed.cells])[:-1]]
    area_by_parent = np.add.reduceat(child_areas, starts)
    if np.any(np.abs(area_by_parent - areas) > np.maximum(5e-11 * areas, area_roundoff)):
        raise ValueError("All-quad: при разбиении изменилась площадь исходных ячеек")

    # The legacy connector evaluates polygon moments in absolute coordinates.
    # Re-centre its temporary geometry and finally replace cell moments with
    # local polygon moments: tiny BL volumes must not inherit cancellation of
    # large nearly equal products merely because the profile is translated.
    wall_nodes = np.unique(np.asarray(list(wall), dtype=np.int64))
    origin = new_nodes[wall_nodes].mean(axis=0)
    result = _connectivity(new_nodes - origin, child_cells.tolist(), wall, far, elements)
    local = child_points - child_points[:, :1, :]
    following = np.roll(local, -1, axis=1)
    cr = _cross(local, following)
    result.centroid = child_points[:, 0, :] + ((local + following) * cr[..., None]).sum(axis=1) / (6 * child_areas[:, None])
    result.volume = child_areas
    result.nodes = new_nodes
    pa, pb = new_nodes[result.face_nodes[:, 0]], new_nodes[result.face_nodes[:, 1]]
    tangent = pb - pa
    result.face_area = np.linalg.norm(tangent, axis=1)
    result.face_center = pa + .5 * tangent
    result.face_normal = np.column_stack((tangent[:, 1], -tangent[:, 0])) / result.face_area[:, None]
    from scipy.spatial import cKDTree
    wf = np.flatnonzero(result.face_tag == 1)
    sub = np.linspace(0., 1., 9)
    wp = (pa[wf, None, :] - origin + sub[None, :, None] * tangent[wf, None, :]).reshape(-1, 2)
    result.wall_dist = cKDTree(wp).query(result.centroid - origin)[0]
    if (not np.isfinite(result.centroid).all() or not np.isfinite(result.volume).all()
            or np.any(result.volume <= 0) or not np.isfinite(result.wall_dist).all()
            or not np.isfinite(result.face_normal).all() or np.any(result.face_area <= 0)):
        raise ValueError("All-quad: некорректная геометрия полученной сетки")
    # _connectivity independently checks manifold edges and complete labels.
    if (int((result.face_tag == 1).sum()) != len(wall)
            or int((result.face_tag == 2).sum()) != len(far)
            or not np.isclose(result.volume.sum(), areas.sum(), rtol=5e-11, atol=0)):
        raise ValueError("All-quad: потеряна граница или площадь расчётной области")
    result.all_quad = True
    result.all_quad_method = ("conformal_midpoint_subdivision" if wall_ratio is None
                              else "conformal_graded_subdivision")
    result.all_quad_seed_cells = n_cells
    result.all_quad_seed_triangles = len(groups[3])
    result.all_quad_seed_quads = len(groups[4])
    result.all_quad_cell_factor = result.n_cells / n_cells
    result.all_quad_seed_generator = str(getattr(seed, "generator", ""))
    # No triangle pairing in this first version: the count is predictable.
    result.all_quad_merged_triangle_pairs = 0
    return result
