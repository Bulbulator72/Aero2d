"""Paint a graded size field on existing exterior triangles, before the solve."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .brush_check import validate_brush_mesh
from .local_refine import MAX_VOLUME_RATIO, MIN_QUALITY, copy_layer_metadata, exterior_triangles, rebuild_exterior
from .mesh_check import validate_rans_mesh


@dataclass(frozen=True)
class Stroke:
    """Polyline in mesh coordinates, radius in reference chords, linear refinement."""
    points: tuple[tuple[float, float], ...]
    radius: float
    factor: int

    def __post_init__(self):
        xy = np.asarray(self.points, float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
            raise ValueError("Для мазка нужны конечные координаты на сетке.")
        if not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("Задайте положительный радиус кисти в долях хорды.")
        if self.factor not in (2, 4):
            raise ValueError("Коэффициент сгущения должен быть 2 или 4.")


def _strength(points, strokes, chord):
    """log2(h_old/h_target). Overlaps use the finest target, never a sum."""
    tree = cKDTree(points)
    level = np.zeros(len(points))
    for stroke in strokes:
        path = np.asarray(stroke.points, float)
        radius = stroke.radius * chord
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Проверьте радиус кисти и опорную хорду.")
        for a, b in zip(path, path[1:] if len(path) > 1 else path):
            ab = b - a
            length2 = ab @ ab
            # Query a superset, then use exact distance to the finite segment.
            # Even a fast drag with widely spaced mouse events leaves no holes.
            ids = tree.query_ball_point((a + b) * .5, radius + .5 * np.sqrt(length2))
            if not ids:
                continue
            delta = points[ids] - a
            if length2:
                t = np.clip((delta @ ab) / length2, 0., 1.)
                delta -= t[:, None] * ab
            d = np.linalg.norm(delta, axis=1) / radius
            t = np.clip(2. * (1. - d), 0., 1.)
            level[ids] = np.maximum(level[ids], np.log2(stroke.factor) * t * t * (3. - 2. * t))
    return level


# Local nodes 0,1,2 are the CCW corners. 3,4,5 are midpoints of edges
# 01,12,20. Each edge has one global split flag shared by both owners.
_TEMPLATES = {
    0: ((0, 1, 2),),
    7: ((0, 3, 5), (1, 4, 3), (2, 5, 4), (3, 4, 5)),
}
for _i in range(3):
    _a, _b, _c = _i, (_i + 1) % 3, (_i + 2) % 3
    _u, _v = _a + 3, _b + 3
    _TEMPLATES[1 << _a] = ((_a, _u, _c), (_u, _b, _c))
    # Two cut edges. Use the better diagonal in the remaining trapezoid.
    _pair = (1 << _a) | (1 << _b)
    _TEMPLATES[_pair] = ((_u, _b, _v), (_a, _u, _v), (_a, _v, _c))
    _TEMPLATES[_pair + 8] = ((_u, _b, _v), (_a, _u, _c), (_u, _v, _c))


def _shape(points, template):
    """Worst normalized corner sine over a subdivision, scale independent."""
    tri = points[:, template, :]
    u = tri[:, :, 1] - tri[:, :, 0]
    v = tri[:, :, 2] - tri[:, :, 0]
    area2 = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    lengths = np.linalg.norm(np.diff(tri[:, :, [0, 1, 2, 0]], axis=2), axis=-1)
    longest = np.sort(lengths, axis=-1)
    return (area2 / (longest[..., 1] * longest[..., 2])).min(axis=1) / np.sin(np.pi / 3.)


def _patterns(mesh, faces):
    """Withdraw unsafe splits on both sides. Midpoints can never hang."""
    parents = np.unique(mesh.face_cells[faces])
    vertices = np.asarray([mesh.cells[i] for i in parents], dtype=int)
    coords = mesh.nodes[vertices]
    pts = np.concatenate((coords, .5 * (coords + np.roll(coords, -1, axis=1))), axis=1)
    # Map each triangle's local sides to a shared flag. The last flag is
    # always off and represents a side outside the painted zone.
    edges = {tuple(sorted(mesh.face_nodes[f])): i for i, f in enumerate(faces)}
    sides = np.asarray([[edges.get(tuple(sorted((v[i], v[(i+1) % 3]))), len(faces))
                         for i in range(3)] for v in vertices])
    enabled = np.arange(len(faces)+1) < len(faces)
    bits = np.array([1, 2, 4])
    initial = enabled[sides] @ bits
    # For every possible pattern, store the best safe subset of its edges.
    quality = np.zeros((len(parents), 8))
    choice = np.zeros((len(parents), 8), dtype=np.int8)
    for code, template in _TEMPLATES.items():
        mask = code & 7
        if not mask:
            continue
        idx = np.flatnonzero((initial & mask) == mask)
        if not len(idx):
            continue
        q = _shape(pts[idx], template)
        take = (q >= MIN_QUALITY) & (q > quality[idx, mask])
        quality[idx[take], mask] = q[take]
        choice[idx[take], mask] = code
    # Prefer retaining more sides, then prefer the higher quality option.
    counts = np.array([0, 1, 1, 2, 1, 2, 2, 3])
    merit = quality + (quality > 0) * counts
    # Bound the area ratios across the transition, including at the
    # untouched outer row of a wall block. A two-edge split has children
    # of 1/2 and 1/4 area. Use the adverse bound on either side.
    local = np.full(mesh.n_cells, -1, dtype=int)
    local[parents] = np.arange(len(parents))
    left, right = mesh.face_cells.T
    contacts = (right >= 0) & ((local[left] >= 0) | (local[right] >= 0))
    a, b = mesh.face_cells[contacts].T
    i, j = local[a], local[b]
    area = mesh.volume[a] / mesh.volume[b]
    for _ in range(48):
        masks = enabled[sides] @ bits
        codes = choice[np.arange(len(parents)), masks]
        number = np.r_[counts[masks], 0]  # -1 is the unsplit neighbour
        small = np.array([1., .5, .25, .25])[number]
        large = np.array([1., .5, .5, .25])[number]
        reduce = np.zeros(len(number), dtype=bool)
        reduce[i[area * small[i] * MAX_VOLUME_RATIO < large[j]]] = True
        reduce[j[small[j] * MAX_VOLUME_RATIO < area * large[i]]] = True
        bad = np.flatnonzero((masks != 0) & ((codes == 0) | reduce[:-1]))
        if not len(bad):
            break
        allowed = (masks[bad, None] & np.arange(8)) == np.arange(8)
        allowed &= ~reduce[bad, None] | (counts <= 1)
        allowed[np.arange(len(bad)), masks[bad]] = False
        keep = np.argmax(merit[bad] * allowed, axis=1)
        remove = (masks[bad] ^ keep)[:, None] & bits
        enabled[sides[bad][remove != 0]] = False
    else:
        raise ValueError("Не удалось согласовать переход у края мазка. Измените радиус кисти.")
    active = codes != 0
    return parents[active], vertices[active], sides[active], codes[active], enabled


def _pass(mesh, strokes, chord, depth, allowed):
    l, r = mesh.face_cells.T
    faces = np.flatnonzero((r >= 0) & allowed[l] & allowed[r])
    if not len(faces):
        return None
    level = _strength(mesh.face_center[faces], strokes, chord) - depth
    # In the feathered rim only bisect a shared longest edge. In the
    # stronger interior request all three edges (four similar children).
    longest = np.zeros(mesh.n_cells)
    np.maximum.at(longest, l, mesh.face_area)
    inner = r >= 0
    np.maximum.at(longest, r[inner], mesh.face_area[inner])
    shared = mesh.face_area[faces] >= np.maximum(longest[l[faces]], longest[r[faces]])
    faces = faces[(level >= .65) | (shared & (level >= .18))]
    if not len(faces):
        return None
    parents, vertices, sides, codes, enabled = _patterns(mesh, faces)
    if not len(parents):
        return None
    split = faces[enabled[:-1]]
    nodes = np.vstack((mesh.nodes, mesh.face_center[split]))
    mid = np.full(len(enabled), -1, dtype=int)
    mid[enabled] = np.arange(len(mesh.nodes), len(nodes))
    local = np.column_stack((vertices, mid[sides]))
    cells = [list(c) for c in mesh.cells]
    # The second pass is restricted to regular four-way splits. Leave a
    # transition ring even when a strong stroke abuts a protected quad.
    regular = np.zeros(mesh.n_cells + 2 * len(split), dtype=bool)
    for idx, vertex_ids, code in zip(parents, local, codes):
        parts = vertex_ids[np.asarray(_TEMPLATES[code])].tolist()
        cells[idx] = parts[0]
        if code == 7:
            regular[idx] = True
            regular[len(cells):len(cells)+3] = True
        cells.extend(parts[1:])
    new = rebuild_exterior(mesh, nodes, cells, parents)
    # Recomputing wall distances can change the last bit for equidistant
    # segments. Keep the original value for every unchanged cell.
    fixed = np.ones(mesh.n_cells, dtype=bool)
    fixed[parents] = False
    new.wall_dist[np.flatnonzero(fixed)] = mesh.wall_dist[fixed]
    copy_layer_metadata(mesh, new)
    new.generator = mesh.generator
    return new, regular


def paint_mesh(mesh, strokes, *, chord):
    """Return a checked, independent mesh. An empty selection is an exact no-op."""
    if not strokes:
        return mesh
    if not np.isfinite(chord) or chord <= 0.:
        raise ValueError("Для кисти нужна положительная опорная хорда.")
    if getattr(mesh, "local_refinement", None) is not None:
        raise ValueError("Постройте исходную сетку без адаптации по невязке.")
    validate_rans_mesh(mesh)
    allowed = exterior_triangles(mesh)
    current = mesh
    for depth in range(2 if any(s.factor == 4 for s in strokes) else 1):
        changed = _pass(current, strokes, chord, depth, allowed)
        if changed is None:
            if not depth:
                raise ValueError("В мазке нет подходящих внешних треугольников. "
                                 "Переместите кисть или увеличьте радиус.")
            break
        current, allowed = changed
    report = validate_brush_mesh(mesh, current)
    current.brush_refinement = dict(report, old_cells=mesh.n_cells, added=current.n_cells - mesh.n_cells,
                                    strokes=len(strokes), chord=float(chord))
    return current
