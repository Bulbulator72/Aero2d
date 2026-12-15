"""One conforming bisection pass in the triangular exterior of a hybrid C-block.

A selected triangle can share its split edge with one unmarked neighbour.
No other cell is split, and neither a wall, a block interface nor a far-field
edge can acquire a hanging node. No geometry or state is changed in place.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .mesh_check import validate_rans_mesh
from .rans_mesh import _connectivity, cell_quality


MAX_DISTANCE = .20  # in chords
MIN_QUALITY = .50
MAX_VOLUME_RATIO = 5.
MAX_NONORTHO = 60.


def eligible_outer(mesh, chord):
    """Mask of near-field exterior triangles. Compute once per solver setup."""
    if not np.isfinite(chord) or chord <= 0:
        raise ValueError("Для сгущения нужна положительная опорная хорда.")
    if getattr(mesh, "local_refinement", None) is not None:
        raise ValueError("На этой сетке уже выполнено локальное сгущение.")
    return exterior_triangles(mesh) & (mesh.wall_dist <= MAX_DISTANCE * chord)


def is_hybrid_cblock(mesh):
    return (str(getattr(mesh, "generator", "")).startswith("С-блок")
            and not any(getattr(mesh, name, False) for name in ("structured", "all_quad", "icem", "ogrid")))


def exterior_triangles(mesh):
    """Triangles reachable from the far boundary without crossing a protected layer."""
    if not is_hybrid_cblock(mesh):
        raise ValueError("Локальное сгущение доступно только для гибридного С-блока.")
    sizes = np.fromiter(map(len, mesh.cells), count=mesh.n_cells, dtype=int)
    triangle = sizes == 3
    if not triangle.any() or not (sizes == 4).any():
        raise ValueError("Нужны четырёхугольники у стенки и треугольники снаружи.")

    # Closed blocks can include triangular fans at wall corners. Never cross
    # a quad or a triangle with a wall vertex when walking in from infinity.
    wall_node = np.zeros(len(mesh.nodes), dtype=bool)
    wall_node[mesh.face_nodes[mesh.face_tag == 1]] = True
    touches = wall_node[mesh.face_nodes].any(axis=1)
    neighbours = mesh.face_cells[touches].ravel()
    triangle[neighbours[neighbours >= 0]] = False
    left, right = mesh.face_cells.T
    links = (right >= 0) & triangle[left] & triangle[right]
    graph = coo_matrix((np.ones(int(links.sum()), dtype=bool), (left[links], right[links])),
                       shape=(mesh.n_cells, mesh.n_cells))
    _, component = connected_components(graph, directed=False)
    exterior = np.isin(component, component[left[mesh.face_tag == 2]])
    return triangle & exterior


def _check_state(state, n):
    from .rans import _step_pressure
    q = np.asarray(state)
    if q.ndim != 2 or q.shape[0] != n or q.shape[1] not in (5, 6, 7) or q.dtype.kind != "f":
        raise ValueError("Размер поля SA, SST или SA-AFT не соответствует сетке.")
    if not np.isfinite(q).all() or (q[:, 0] <= 0).any():
        raise ValueError("Поле содержит неконечные значения или неположительную плотность.")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        pressure = _step_pressure(q)
        if not np.isfinite(pressure).all() or (pressure <= 0).any():
            raise ValueError("При переносе поля обнаружено недопустимое давление.")
        # SA-neg permits negative chi. SST stores log(omega/omega_ref)
        # and AFT stores log intermittency. Do not clamp transported scalars.
        if q.shape[1] > 5:
            scale = np.exp(q[:, -1] / q[:, 0])
            if not np.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError("Неверная логарифмическая переменная турбулентности.")
    return q


def _candidate_pairs(mesh, eligible, marked):
    """Check all four children of each marked pair against unsplit neighbours."""
    left, right = mesh.face_cells.T
    candidates = np.flatnonzero((right >= 0) & eligible[left] & eligible[right]
                                & (marked[left] | marked[right]))
    if not len(candidates):
        return candidates, np.empty((0, 2), dtype=int), np.empty(0)
    parents = mesh.face_cells[candidates]

    # Gather the two other faces of each parent. Each of these four faces
    # belongs to exactly one child and keeps the original adjacent cell.
    active = np.zeros(mesh.n_cells, dtype=bool)
    active[parents] = True
    faces, sides = np.nonzero((mesh.face_cells >= 0) & active[mesh.face_cells])
    owners = mesh.face_cells[faces, sides]
    ids = np.argsort(owners, kind="stable")
    if len(owners) != 3 * active.sum() or not np.all(owners[ids] == np.repeat(np.flatnonzero(active), 3)):
        raise ValueError("Разделить можно только внешние треугольники.")
    incident = faces[ids].reshape(-1, 3)[np.cumsum(active)[parents] - 1]
    outer = incident[incident != candidates[:, None, None]].reshape(-1, 2, 2)
    # The apex occurs in both outer faces, the split endpoints only once.
    endpoints = mesh.face_nodes[candidates]
    other_nodes = mesh.face_nodes[outer]
    opposite = (other_nodes.sum(axis=(-2, -1)) - endpoints.sum(axis=1)[:, None]) // 2

    # Twice each child's area equals its parent's area. The minimum corner
    # sine uses the largest product of two side lengths. Quality >= 0.5
    # thus already guarantees at least 25.65 degrees for a triangle.
    mid = mesh.face_center[candidates]
    area = mesh.volume[parents]
    median = np.linalg.norm(mesh.nodes[opposite] - mid[:, None], axis=-1)
    half = .5 * mesh.face_area[candidates, None]
    longest = mesh.face_area[outer].max(axis=2)
    products = np.maximum(half * median, longest * np.maximum(half, median))
    quality = (area / products).min(axis=1) / np.sin(np.pi / 3)
    ok = quality >= MIN_QUALITY

    # On a new median, the two child centres are parallel to the base. On
    # a half-base both centres shift equally, keeping their old direction.
    min_cos = np.cos(np.deg2rad(MAX_NONORTHO))
    ok &= (area >= min_cos * half * median).all(axis=1)
    delta = mesh.centroid[right[candidates]] - mesh.centroid[left[candidates]]
    dot = np.abs((delta * mesh.face_normal[candidates]).sum(axis=1))
    ok &= dot >= min_cos * np.linalg.norm(delta, axis=1)
    ok &= area.max(axis=1) <= MAX_VOLUME_RATIO * area.min(axis=1)

    neighbour = mesh.face_cells[outer].sum(axis=-1) - parents[:, :, None]
    ratio = mesh.volume[neighbour] / (.5 * area[:, :, None])
    centres = (mesh.nodes[other_nodes].sum(axis=-2) + mid[:, None, None]) / 3.
    delta = mesh.centroid[neighbour] - centres
    dot = np.abs((delta * mesh.face_normal[outer]).sum(axis=-1))
    good = (np.maximum(ratio, 1. / ratio) <= MAX_VOLUME_RATIO)
    good &= dot >= min_cos * np.linalg.norm(delta, axis=-1)
    ok &= ((neighbour < 0) | good).all(axis=(1, 2))
    return candidates[ok], opposite[ok], quality[ok]


def splittable_outer(mesh, eligible):
    """One-time mask for the solver. Never stop for an isolated or unsafe mark."""
    eligible = np.asarray(eligible)
    if eligible.shape != (mesh.n_cells,) or eligible.dtype.kind != "b":
        raise ValueError("Для сгущения нужна логическая маска по ячейкам.")
    faces, _, _ = _candidate_pairs(mesh, eligible, eligible)
    result = np.zeros_like(eligible)
    result[mesh.face_cells[faces]] = True
    return result


def _pairs(mesh, eligible, marked, scores):
    """Select disjoint pairs, prioritising high scores and well-shaped children."""
    candidates, opposite, quality = _candidate_pairs(mesh, eligible, marked)
    if not len(candidates):
        raise ValueError("Нет допустимой пары внешних треугольников. Проверьте Quality, "
                         "перепад площадей и неортогональность.")
    parents = mesh.face_cells[candidates]
    priority = np.max(np.where(marked[parents], scores[parents], -np.inf), axis=1)
    rank = np.lexsort((-quality, -marked[parents].sum(axis=1), -priority))
    busy = np.zeros(mesh.n_cells, dtype=bool)
    selected = []
    limit = max(1, mesh.n_cells // 20)  # two added triangles per pair
    for i in rank:
        l, r = parents[i]
        if busy[l] or busy[r]:
            continue
        selected.append(i)
        busy[l] = busy[r] = True
        if len(selected) == limit:
            break
    return candidates[selected], opposite[selected]


def _bisect(mesh, faces, opposite):
    parents = mesh.face_cells[faces].ravel()
    a, b = mesh.face_nodes[faces].T
    nodes = np.vstack((mesh.nodes, mesh.nodes[a] + .5 * (mesh.nodes[b] - mesh.nodes[a])))
    cells = [list(c) for c in mesh.cells]
    for node, face, (c, d) in zip(range(len(mesh.nodes), len(nodes)), faces, opposite):
        i, j = mesh.face_nodes[face]
        left, right = mesh.face_cells[face]
        cells[left] = [i, node, c]
        cells[right] = [j, node, d]
        cells.extend(([node, j, c], [node, i, d]))
    return rebuild_exterior(mesh, nodes, cells, parents), parents


def rebuild_exterior(mesh, nodes, cells, parents):
    """Reconnect split cells while keeping boundaries and unsplit cell moments."""
    wall = {tuple(sorted(mesh.face_nodes[i])): mesh.face_body[i] for i in np.flatnonzero(mesh.face_tag == 1)}
    far = {tuple(sorted(v)) for v in mesh.face_nodes[mesh.face_tag == 2]}
    new = _connectivity(nodes, cells, wall, far, ())
    # Preserve the exact moments of unchanged cells, including older sessions.
    untouched = np.ones(mesh.n_cells, dtype=bool)
    untouched[parents] = False
    indices = np.flatnonzero(untouched)
    new.volume[indices] = mesh.volume[indices]
    new.centroid[indices] = mesh.centroid[indices]
    validate_rans_mesh(new)
    return new


def _transfer(mesh, new, parents, q):
    # Constant reconstruction is exactly conservative for cell averages.
    # Appended children have the same ordering as the changed parent rows.
    mapped = np.vstack((q, q[parents]))
    _check_state(mapped, new.n_cells)
    added = slice(mesh.n_cells, None)
    partition = new.volume[parents] + new.volume[added]
    if not np.allclose(partition, mesh.volume[parents], atol=0., rtol=1e-9):
        raise ValueError("После деления не сохранились площади родительских ячеек.")
    with np.errstate(over="ignore", invalid="ignore"):
        before = mesh.volume[parents, None] * q[parents]
        after = new.volume[parents, None] * mapped[parents] + new.volume[added, None] * mapped[added]
        error = np.abs(after - before).sum(axis=0) / np.maximum(np.abs(before).sum(axis=0), 1e-300)
    if not np.isfinite(error).all() or error.max() > 1e-9:
        raise ValueError("При переносе не сохранились интегралы переменных RANS.")
    return mapped, float(error.max())


def refine_outer(mesh, state, mask, *, chord, scores=None):
    """Refine once. Returns an independent mesh, conservative state and local report."""
    validate_rans_mesh(mesh)
    eligible = eligible_outer(mesh, chord)
    marked = np.asarray(mask)
    if marked.shape != (mesh.n_cells,) or marked.dtype.kind != "b":
        raise ValueError("Для сгущения нужна логическая маска по ячейкам.")
    marked = eligible & marked
    if not marked.any():
        raise ValueError("В отмеченной зоне нет внешних треугольников в пределах 0,2c.")
    q = _check_state(state, mesh.n_cells)
    scores = np.ones(mesh.n_cells) if scores is None else np.asarray(scores, dtype=float)
    if scores.shape != marked.shape or not np.isfinite(scores[marked]).all():
        raise ValueError("Приоритет сгущения должен быть конечным для всех отмеченных ячеек.")
    faces, opposite = _pairs(mesh, eligible, marked, scores)
    # Prune bad pairs before committing. Each pass starts from the original
    # mesh, so an excluded pair can never leave a hanging node in the result.
    for _ in range(3):
        new, parents = _bisect(mesh, faces, opposite)
        children = np.r_[parents, np.arange(mesh.n_cells, new.n_cells)]
        cq = {k: v[children] for k, v in cell_quality(new).items()}
        # vol_ratio and nonortho inspect all incident faces, including those
        # shared with unchanged triangles and the outermost layer of quads.
        bad = ((cq["quality"] < MIN_QUALITY) | (cq["angle"] < 18.) | (cq["det"] <= 0)
               | (cq["vol_ratio"] > MAX_VOLUME_RATIO) | (cq["nonortho"] > MAX_NONORTHO))
        if not bad.any():
            break
        keep = ~bad.reshape(2, len(faces), 2).any(axis=(0, 2))
        if not keep.any():
            raise ValueError("Сгущение нарушает допустимый перепад площадей или неортогональность.")
        faces, opposite = faces[keep], opposite[keep]
    else:
        raise ValueError("Не удалось согласовать качество соседних ячеек после сгущения.")

    mapped, error = _transfer(mesh, new, parents, q)
    report = dict(old_cells=mesh.n_cells, new_cells=new.n_cells, selected=int(marked.sum()),
                  refined=int(marked[parents].sum()), added=len(parents),
                  quality_min=float(cq["quality"].min()), min_angle=float(cq["angle"].min()),
                  volume_ratio_max=float(cq["vol_ratio"].max()), nonortho_max=float(cq["nonortho"].max()),
                  conservation_error=error)
    copy_layer_metadata(mesh, new)
    new.generator = mesh.generator + " (локальное сгущение)"
    new.local_refinement = report.copy()
    return new, mapped, report


def copy_layer_metadata(mesh, new):
    for attr in ("mesh_opts", "tr_zones", "wall_layer_counts", "wall_layer_target_thickness",
                 "closed_wall_blocks", "closed_wall_fallbacks", "corner_repair_blocks", "corner_repair_stats"):
        if hasattr(mesh, attr):
            setattr(new, attr, deepcopy(getattr(mesh, attr)))
