"""Import conforming 2D Fluent legacy ASCII meshes without remeshing."""
from pathlib import Path
import re

import numpy as np

from .geometry import Airfoil
from .mesh_check import validate_rans_mesh
from .rans_mesh import _connectivity


def _sections(text):
    depth = start = end = 0
    for token in re.finditer(r'"(?:[^"\\]|\\.)*"|[()]', text):
        c = token[0]
        if depth == 0:
            if c != '(' or text[end:token.start()].strip():
                raise ValueError("Неверный заголовок секции Fluent.")
            start = token.start() + 1
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
            if depth == 0:
                end = token.end()
                yield text[start:token.start()].strip()
    if depth or text[end:].strip():
        raise ValueError("Незаконченная секция Fluent.")


def _chunks(parts, label):
    next_idx = 0
    out = []
    for start, end, data in sorted(parts, key=lambda p: p[0]):
        if start != next_idx or end < start or len(data) != end - start + 1:
            raise ValueError(f"Fluent: неверный диапазон «{label}».")
        next_idx = end + 1
        out.append(data)
    if not out:
        raise ValueError(f"Fluent: отсутствуют «{label}».")
    return np.concatenate(out)


def _loops(edges):
    graph = {}
    for i, j in edges.tolist():
        graph.setdefault(i, []).append(j)
        graph.setdefault(j, []).append(i)
    if not graph or any(len(neighbours) != 2 for neighbours in graph.values()):
        raise ValueError("Fluent: границы стенок и внешней области должны быть замкнутыми контурами.")
    unseen = set(graph)
    while unseen:
        begin = min(unseen)
        loop = [begin]
        unseen.remove(begin)
        prev, here = begin, graph[begin][0]
        while here != begin:
            if here not in unseen:
                raise ValueError("Fluent: контуры границ пересекаются по узлам.")
            loop.append(here)
            unseen.remove(here)
            nxt = next(i for i in graph[here] if i != prev)
            prev, here = here, nxt
        if len(loop) < 3:
            raise ValueError("Fluent: вырожденный контур границы.")
        yield loop


def _wall_points(xy, edge, kind):
    from matplotlib.path import Path as Polygon
    outer = list(_loops(edge[kind == 2]))
    if len(outer) != 1:
        raise ValueError("Fluent: нужна одна замкнутая внешняя граница, не помеченная как wall.")
    polygon = xy[np.r_[outer[0], outer[0][0]]]
    sides = list(_loops(edge[kind == 1]))
    if not sides or not all(Polygon(polygon).contains_points(xy[ids]).all() for ids in sides):
        raise ValueError("Fluent: стенки профилей должны находиться внутри внешней границы.")
    # Consistent body order, largest projected chord first; no merging of nodes.
    sides.sort(key=lambda ids: (-float(np.ptp(xy[ids, 0])), float(np.min(xy[ids, 0]))))
    return sides


def _ordered_cells(edge, adj, types):
    """Use declared Fluent face-cell incidence, retaining cell numbering."""
    inner = adj[:, 1] >= 0
    cell_ids = np.r_[adj[:, 0], adj[inner, 1]]
    edges = np.concatenate((edge, edge[inner, ::-1]), axis=0)
    size = np.where(types == 1, 3, 4)
    if not np.array_equal(np.bincount(cell_ids, minlength=len(types)), size):
        raise ValueError("Fluent: число граней ячеек не соответствует треугольникам/четырёхугольникам.")
    order = np.argsort(cell_ids, kind="stable")
    edges = edges[order]
    offset = np.r_[0, np.cumsum(size[:-1])]
    cells = [None] * len(types)
    for n in (3, 4):
        group = np.flatnonzero(size == n)
        for k in range(0, len(group), 32768):
            ids = group[k:k+32768]
            part = edges[offset[ids, None] + np.arange(n)]
            seq = np.empty((len(ids), n), dtype=np.intp)
            seq[:, 0] = part[:, 0, 0]
            cur = seq[:, 0]
            rows = np.arange(len(ids))
            for j in range(1, n+1):
                mask = part[:, :, 0] == cur[:, None]
                if not (mask.sum(axis=1) == 1).all():
                    raise ValueError("Fluent: направленные грани не замыкают ячейку.")
                cur = part[rows, mask.argmax(axis=1), 1]
                if j < n:
                    seq[:, j] = cur
            if not np.array_equal(seq[:, 0], cur) or np.any(np.diff(np.sort(seq, axis=1), axis=1)==0):
                raise ValueError("Fluent: вырожденный контур ячейки.")
            for i, cell in zip(ids, seq):
                cells[i] = cell
    return cells


def read_fluent_mesh(path, *, chord_in_file=None):
    """Read nodes, cell loops, boundary conditions and wall contours.

    Chord sets only coordinate scaling (not node positions relative to each
    other). If not given, keep the file coordinates and infer the reference chord.
    """
    if Path(path).suffix.lower() != ".msh":
        raise ValueError("Поддерживается Fluent 2D Legacy ASCII (.msh), не .msh.h5.")
    try:
        raw = Path(path).read_text(encoding="utf-8-sig")
    except UnicodeError:
        raise ValueError("Нужна текстовая сетка Fluent Legacy ASCII (.msh), не бинарная.") from None
    parts = {10: [], 12: [], 13: []}
    totals = {}
    nd = None
    for section in _sections(raw):
        match = re.match(r"(\d+)(?=\s|\()", section)
        if not match:
            raise ValueError("Fluent: неизвестная секция.")
        kind = int(match[0])
        if kind == 2:
            if section[match.end():].strip() != "2":
                raise ValueError("Aero2D принимает только двумерную сетку Fluent.")
            nd = 2
        elif kind in (18, 58, 59, 61, 62) or 2000 <= kind <= 3999:
            raise ValueError("Не поддерживаются бинарные, периодические и несогласованные сетки Fluent.")
        elif kind in parts:
            m = re.fullmatch(r"\d+\s*\(\s*([^()]*)\)\s*(?:\(([^()]*)\))?\s*", section)
            if not m:
                raise ValueError("Fluent: неверный формат узлов, ячеек или граней.")
            hdr = tuple(int(v, 16) for v in m[1].split())
            if len(hdr) not in (4, 5):
                raise ValueError("Fluent: неверный заголовок сеточной зоны.")
            zone, first, last, typ = hdr[:4]
            et = hdr[4] if len(hdr) == 5 else None
            if zone == 0:
                if kind in totals or first != 1 or last < 1:
                    raise ValueError("Fluent: неверное общее число узлов, ячеек или граней.")
                totals[kind] = last
                continue
            n = last - first + 1
            if n <= 0 or first <= 0 or (kind in totals and last > totals[kind]):
                raise ValueError("Fluent: неверные индексы сеточной зоны.")
            body = m[2] or ""
            if kind == 10:
                if et not in (None, 2):
                    raise ValueError("Fluent: ожидаются двумерные координаты узлов.")
                data = np.fromstring(body, sep=" ")
                if data.size != 2*n:
                    raise ValueError("Fluent: неверное число координат.")
                data = data.reshape(-1, 2)
            elif kind == 12:
                if typ != 1 or et not in (0, 1, 3):
                    raise ValueError("Fluent: нужны жидкие ячейки, только треугольники и четырёхугольники.")
                if et and body.strip():
                    raise ValueError("Fluent: лишние данные в секции ячеек.")
                data = (np.fromstring(body, dtype=np.int64, sep=" ") if et == 0
                        else np.full(n, et, dtype=np.uint8))
                if len(data) != n or not np.isin(data,(1,3)).all():
                    raise ValueError("Fluent: неподдерживаемый тип двумерной ячейки.")
            else:
                if et not in (0, 2) or typ not in (2, 3, 4, 5, 9, 10, 20, 36):
                    raise ValueError(f"Fluent: неподдерживаемая зона граней (тип {typ}). "
                                     "Нужны interior, wall и внешняя граница потока.")
                cols = 5 if et == 0 else 4
                data = np.fromiter((int(v, 16) for v in body.split()), dtype=np.int64)
                if data.size != cols*n:
                    raise ValueError("Fluent: число узлов или соседей грани не равно ожидаемому.")
                data = data.reshape(-1, cols)
                if et == 0:
                    if not (data[:, 0] == 2).all():
                        raise ValueError("Fluent: у каждой грани должны быть два узла.")
                    data = data[:, 1:]
                data = np.column_stack((data, np.full(n, 0 if typ == 2 else 1 if typ == 3 else 2)))
            parts[kind].append((first-1, last-1, data))

    if nd is None:
        raise ValueError("В файле отсутствует размерность Fluent 2D.")
    xy = _chunks(parts[10], "узлы")
    types = _chunks(parts[12], "ячейки")
    data = _chunks(parts[13], "грани")
    if any(totals.get(k, len(v)) != len(v) for k, v in zip((10,12,13),(xy,types,data))):
        raise ValueError("Fluent: число записанных узлов, ячеек или граней не совпадает с заголовком.")
    edge, adj, kind = data[:, :2]-1, data[:, 2:4]-1, data[:, 4]
    if (not np.isfinite(xy).all() or (edge < 0).any() or (edge >= len(xy)).any()
            or (edge[:, 0] == edge[:, 1]).any() or (adj < -1).any() or (adj >= len(types)).any()
            or (adj[:, 0] == adj[:, 1]).any()
            or not np.array_equal((adj >= 0).sum(axis=1), np.where(kind == 0, 2, 1))):
        raise ValueError("Fluent: неверные координаты или индексы узлов и соседей грани.")
    key = np.sort(edge, axis=1)
    if len(np.unique(key, axis=0)) != len(edge):
        raise ValueError("Fluent: повторяющиеся рёбра (возможен интерфейс или перегородка).")
    reverse = adj[:, 0] < 0
    edge[reverse] = edge[reverse, ::-1]
    adj[reverse] = adj[reverse, ::-1]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    interior = adj[kind == 0]
    graph = coo_matrix((np.ones(len(interior), dtype=bool), interior.T), shape=(len(types),len(types)))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Fluent: нужна одна связная область жидкости.")
    sides = _wall_points(xy, edge, kind)
    if chord_in_file is not None:
        chord_in_file = float(chord_in_file)
        if not np.isfinite(chord_in_file) or chord_in_file <= 0:
            raise ValueError("Опорная хорда в единицах файла должна быть положительной.")
        with np.errstate(over="ignore", invalid="ignore"):
            xy = xy / chord_in_file
        if not np.isfinite(xy).all():
            raise ValueError("Невозможно масштабировать координаты при заданной хорде.")
    chord = 1.0 if chord_in_file is not None else float(np.ptp(xy[sides[0],0]))
    elements, walls = [], {}
    for i, ids in enumerate(sides):
        q = xy[ids]
        r = q - q[0]
        if np.sum(r[:, 0]*np.roll(r[:, 1],-1) - r[:, 1]*np.roll(r[:, 0],-1)) < 0:
            q = q[::-1]
        q = np.roll(q,-int(np.argmax(q[:,0])),axis=0)
        q = np.vstack([q,q[0]])
        elements.append(Airfoil(q[:, 0], q[:, 1], f"Fluent: элемент {i+1}"))
        walls.update({tuple(sorted((u,v))): i for u,v in zip(ids,ids[1:]+ids[:1])})
    mesh = _connectivity(xy, _ordered_cells(edge, adj, types), walls,
                         set(map(tuple, key[kind==2])), elements)
    validate_rans_mesh(mesh)
    # No missing or invented face, and no substitution of neighbouring cells.
    order0 = np.lexsort(key.T)
    key1 = np.sort(mesh.face_nodes, axis=1)
    order1 = np.lexsort(key1.T)
    if (not np.array_equal(key[order0], key1[order1])
            or not np.array_equal(np.sort(adj[order0],axis=1),np.sort(mesh.face_cells[order1],axis=1))
            or not np.array_equal(kind[order0],mesh.face_tag[order1])):
        raise ValueError("Fluent: топология после импорта отличается от файла.")
    mesh.generator = "Импорт Fluent (.msh)"
    return mesh, elements, chord
