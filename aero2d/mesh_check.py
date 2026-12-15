"""Проверка геометрии и связности конечных объёмов перед запуском RANS."""
from __future__ import annotations

import numpy as np


_BATCH = 32768


def _check_array(data, shape, label, integer=False):
    types = "iu" if integer else "fiu"
    if not isinstance(data, np.ndarray) or data.shape != shape or data.dtype.kind not in types:
        raise ValueError(f"Сетка RANS. Неверный размер или тип массива «{label}», ожидается {shape}.")


def _cell_error(mesh, index, reason):
    x, y = mesh.centroid[index]
    raise ValueError(f"Сетка RANS. Ячейка {index + 1} (x={x:.9g}, y={y:.9g}). {reason}")


def _check_cells(mesh, sizes):
    """Store up to four directed edge keys per cell for incidence checks."""
    n = len(mesh.nodes)
    keys = np.full((len(sizes), 4), -1, dtype=np.int64)
    for k in (3, 4):
        ids = np.flatnonzero(sizes == k)
        for start in range(0, len(ids), _BATCH):
            idx = ids[start:start + _BATCH]
            v = np.asarray([mesh.cells[i] for i in idx])
            if v.dtype.kind not in "iu" or v.shape != (len(idx), k):
                raise ValueError("Сетка RANS. Номера вершин должны быть целыми числами.")
            bad = np.flatnonzero(((v < 0) | (v >= n)).any(axis=1))
            if bad.size:
                _cell_error(mesh, idx[bad[0]], "Номер вершины вне диапазона.")
            v = v.astype(np.int64, copy=False)
            nxt = np.roll(v, -1, axis=1)
            keys[idx, :k] = v * n + nxt
            p = mesh.nodes[v].astype(float, copy=False)
            e = np.roll(p, -1, axis=1) - p
            prev = np.roll(e, 1, axis=1)
            jac = prev[..., 0] * e[..., 1] - prev[..., 1] * e[..., 0]
            bad = np.flatnonzero(((jac <= 0) | ~np.isfinite(jac)).any(axis=1))
            if bad.size:
                _cell_error(mesh, idx[bad[0]], "Невыпуклая, вырожденная или перевёрнутая ячейка.")
            # Triangulation about vertex 0 avoids cancellation on thin wall cells.
            area = .5 * jac[:, 1]
            if k == 4:
                area += .5 * jac[:, 3]
            # Older .a2d files used absolute coordinates for polygon moments.
            tol = 32 * np.finfo(float).eps * np.max(np.abs(p), axis=(1, 2))**2
            bad = np.flatnonzero(np.abs(area - mesh.volume[idx]) > tol + 1e-10 * area)
            if bad.size:
                _cell_error(mesh, idx[bad[0]], "Площадь не соответствует вершинам.")
    return keys


def _check_faces(mesh, keys):
    n = len(mesh.nodes)
    nf = len(mesh.face_cells)
    # A unique undirected face and the correct total incidence count ensure
    # every cell side is accounted for exactly once, including boundaries.
    u, v = mesh.face_nodes.astype(np.int64, copy=False).T
    edges = np.minimum(u, v) * n + np.maximum(u, v)
    sorted_edges = np.sort(edges)
    repeated = np.flatnonzero(sorted_edges[1:] == sorted_edges[:-1])
    if repeated.size:
        face = np.flatnonzero(edges == sorted_edges[repeated[0]])[0]
        _cell_error(mesh, mesh.face_cells[face, 0], "Грань записана несколько раз.")
    for start in range(0, nf, _BATCH):
        sl = slice(start, start + _BATCH)
        a, b = u[sl], v[sl]
        left, right = mesh.face_cells[sl].T
        inner = right >= 0
        ok = (keys[left] == (a * n + b)[:, None]).any(axis=1)
        ok[inner] &= (keys[right[inner]] == (b[inner] * n + a[inner])[:, None]).any(axis=1)
        if not ok.all():
            _cell_error(mesh, left[np.argmin(ok)], "Нарушена ориентация или принадлежность грани соседям.")
        pa = mesh.nodes[a]
        tangent = mesh.nodes[b] - pa
        normal, area, center = mesh.face_normal[sl], mesh.face_area[sl], mesh.face_center[sl]
        length = np.hypot(*tangent.T)
        ok = ((length > 0) & (area > 0) & (np.abs(area - length) <= 1e-10 * length)
              & (np.abs(normal[:, 0] * area - tangent[:, 1]) <= 1e-10 * length)
              & (np.abs(normal[:, 1] * area + tangent[:, 0]) <= 1e-10 * length))
        tol = 16 * np.finfo(float).eps * (np.max(np.abs(pa), axis=1) + length)
        ok &= (np.abs(center - (pa + .5 * tangent)) <= tol[:, None]).all(axis=1)
        if not ok.all():
            _cell_error(mesh, left[np.argmin(ok)], "Неверная длина, нормаль или центр грани.")
        ok = np.einsum("ij,ij->i", center - mesh.centroid[left], normal) > 0
        ok[inner] &= np.einsum("ij,ij->i", mesh.centroid[right[inner]] - center[inner], normal[inner]) > 0
        if not ok.all():
            _cell_error(mesh, left[np.argmin(ok)], "Центр ячейки вне своих границ или ячейки перекрываются.")


def validate_rans_mesh(mesh) -> None:
    """Reject invalid finite volumes independently of generator quality targets."""
    nc = len(mesh.cells)
    if not nc or np.ndim(mesh.nodes) != 2 or not len(mesh.nodes) or np.ndim(mesh.face_tag) != 1:
        raise ValueError("Сетка RANS. Не заданы узлы, ячейки или грани.")
    nn, nf = len(mesh.nodes), len(mesh.face_tag)
    _check_array(mesh.nodes, (nn, 2), "узлы")
    _check_array(mesh.centroid, (nc, 2), "центры ячеек")
    _check_array(mesh.volume, (nc,), "площади")
    _check_array(mesh.wall_dist, (nc,), "расстояния до стенок")
    _check_array(mesh.face_nodes, (nf, 2), "вершины граней", True)
    _check_array(mesh.face_cells, (nf, 2), "соседи", True)
    _check_array(mesh.face_tag, (nf,), "метки граней", True)
    _check_array(mesh.face_body, (nf,), "номера элементов", True)
    _check_array(mesh.face_normal, (nf, 2), "нормали")
    _check_array(mesh.face_center, (nf, 2), "центры граней")
    _check_array(mesh.face_area, (nf,), "длины граней")
    if not np.isfinite(mesh.nodes).all():
        raise ValueError("Сетка RANS. Неконечные координаты узлов.")
    try:
        sizes = np.fromiter(map(len, mesh.cells), count=nc, dtype=np.intp)
    except TypeError as exc:
        raise ValueError("Сетка RANS. Для каждой ячейки нужен список её вершин.") from exc
    for invalid, reason in (
        ((sizes != 3) & (sizes != 4), "В ячейке должно быть три или четыре вершины."),
        (~np.isfinite(mesh.centroid).all(axis=1), "Неконечные координаты центра."),
        (~np.isfinite(mesh.volume) | (mesh.volume <= 0), "Недопустимая площадь."),
        (~np.isfinite(mesh.wall_dist) | (mesh.wall_dist <= 0), "Недопустимое расстояние до стенки."),
    ):
        if invalid.any():
            _cell_error(mesh, np.argmax(invalid), reason)
    keys = _check_cells(mesh, sizes)
    left, right = mesh.face_cells.T
    tag, body = mesh.face_tag, mesh.face_body
    wall = tag == 1
    invalid = ((left < 0) | (left >= nc) | (right < -1) | (right >= nc) | (right == left)
               | ((mesh.face_nodes < 0) | (mesh.face_nodes >= nn)).any(axis=1)
               | (tag < 0) | (tag > 2) | ((tag == 0) != (right >= 0))
               | (wall & (body < 0)) | (~wall & (body != -1)))
    if invalid.any():
        i = np.argmax(invalid)
        reason = f"Грань {i + 1}. Неверный индекс вершины, соседа или метка границы."
        if 0 <= left[i] < nc:
            _cell_error(mesh, left[i], reason)
        raise ValueError(f"Сетка RANS. {reason}")
    if not wall.any() or not (tag == 2).any():
        raise ValueError("Сетка RANS. Нужны и стенки профиля, и внешняя граница.")
    bodies = np.unique(body[wall])
    if not np.array_equal(bodies, np.arange(len(bodies))):
        raise ValueError("Сетка RANS. Нумерация элементов на стенках должна начинаться с нуля и идти без пропусков.")
    if nf + np.count_nonzero(right >= 0) != sizes.sum():
        raise ValueError("Сетка RANS. Число граней не согласовано с числом сторон ячеек.")
    _check_faces(mesh, keys)
