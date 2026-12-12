"""Проверка замкнутых ломаных до построения сетки, в единицах исходного файла."""
from __future__ import annotations

import numpy as np

from .wall_distance import segment_distances


def _polygon(element, number):
    x, y = np.asarray(element.x, float), np.asarray(element.y, float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 3:
        raise ValueError(f"Элемент {number}. Для контура нужны хотя бы три пары координат.")
    p = np.column_stack((x, y))
    if not np.isfinite(p).all():
        raise ValueError(f"Элемент {number}. Координаты должны быть конечными числами.")
    # Убираем повторы только в рабочей копии. У тупой кромки оставляем
    # обе вершины, отрезок между ними тоже входит в проверку.
    p = p[np.r_[True, np.any(p[1:] != p[:-1], axis=1)]]
    scale = np.ptp(p, axis=0).max()
    if np.max(np.abs(p[0] - p[-1])) <= 32 * np.finfo(float).eps * scale:
        p = p[:-1]
    if len(p) < 3:
        raise ValueError(f"Элемент {number}. После удаления повторов осталось меньше трёх точек.")
    return p


def _cross(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _straddles(a, b, c, d, tol):
    """Концы CD по разные стороны прямой AB или на ней."""
    u, v = _cross(b - a, c - a), _cross(b - a, d - a)
    margin = tol * np.hypot(*(b - a).T)
    return (np.minimum(u, v) <= margin) & (np.maximum(u, v) >= -margin)


def _check_intersections(polygons):
    lengths = np.array([len(p) for p in polygons])
    p = np.concatenate(polygons)
    ends = np.arange(len(p)) + 1
    ends[np.cumsum(lengths) - 1] -= lengths
    q = p[ends]
    # После поворота или смены единиц касание может дать зазор порядка
    # нескольких единиц последнего разряда. Допуск свой у каждого контура.
    error = np.repeat([4 * np.spacing(np.abs(a).max()) for a in polygons], lengths)
    lo, hi = np.minimum(p, q) - error[:, None], np.maximum(p, q) + error[:, None]
    # Упорядочиваем рёбра вдоль большей оси. Для обычного профиля соседние
    # по x рёбра занимают малую часть контура даже при тысячах точек.
    axis = int(np.argmax(np.ptp(p, axis=0)))
    other = 1 - axis
    order = np.argsort(lo[:, axis])
    left, right = lo[order, axis], hi[order, axis]
    for start in range(0, len(p), 128):
        bound = right[start:start + 128]
        stop = np.searchsorted(left, bound.max(), side="right")
        overlaps = bound[:, None] >= left[None, start:stop]
        u, v = np.nonzero(np.triu(overlaps, k=1))
        i, j = order[start + u], order[start + v]
        # У соседних рёбер есть общая вершина по построению.
        keep = ((i != ends[j]) & (j != ends[i])
                & (lo[i, other] <= hi[j, other]) & (lo[j, other] <= hi[i, other]))
        i, j = i[keep], j[keep]
        if not len(i):
            continue
        tol = error[i] + error[j]
        hits = np.flatnonzero(_straddles(p[i], q[i], p[j], q[j], tol)
                              & _straddles(p[j], q[j], p[i], q[i], tol))
        if hits.size:
            row = hits[0]
            edges = np.sort([i[row], j[row]])
            offsets = np.r_[0, np.cumsum(lengths)]
            a, b = np.searchsorted(offsets, edges, side="right") - 1
            k, m = edges - offsets[[a, b]] + 1
            if a == b:
                raise ValueError(f"Элемент {a+1}. Самопересечение или касание контура "
                                 f"между рёбрами {k} и {m}.")
            raise ValueError(f"Элементы {a+1} и {b+1} пересекаются или касаются "
                             f"(рёбра {k} и {m}). Между стенками нужна щель.")


def _inside(point, p, q):
    """Нечётное число пересечений луча с контуром. Касания уже исключены."""
    x, y = point
    mask = (p[:, 1] > y) != (q[:, 1] > y)
    start = p[mask]
    dx, dy = (q[mask] - start).T
    return np.count_nonzero(start[:, 0] + dx * ((y - start[:, 1]) / dy) > x) % 2


def check_contours(elements) -> tuple[float, tuple[int, int] | None]:
    """Минимальный зазор между стенками и индексы пары с нуля. Для одного элемента — inf, None."""
    polygons = [_polygon(element, i + 1) for i, element in enumerate(elements)]
    if not polygons:
        raise ValueError("Не задан ни один контур профиля.")
    _check_intersections(polygons)
    ends = [np.roll(p, -1, axis=0) for p in polygons]
    gap, pair = np.inf, None
    for i, p in enumerate(polygons):
        scale = np.ptp(p, axis=0).max()
        terms = _cross((p - p[0]) / scale, (ends[i] - p[0]) / scale)
        if abs(terms.sum()) <= 32 * np.finfo(float).eps * max(1., np.abs(terms).sum()):
            raise ValueError(f"Элемент {i+1}. Площадь контура равна нулю.")
        for j in range(i):
            q = polygons[j]
            if _inside(p[0], q, ends[j]) or _inside(q[0], p, ends[i]):
                raise ValueError(f"Элементы {j+1} и {i+1}. Один контур находится внутри другого.")
            # Для непересекающихся отрезков в плоскости ближайшая пара
            # всегда может быть выбрана с концом хотя бы одного отрезка.
            d = min(segment_distances(p, q, ends[j]).min(), segment_distances(q, p, ends[i]).min())
            if d < gap:
                gap, pair = float(d), (j, i)
    return gap, pair
