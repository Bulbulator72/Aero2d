"""Nearest point on the union of straight mesh faces, in physical coordinates."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def segment_distances(points, starts, ends):
    """Minimum distances to finite segments, including both endpoints."""
    return nearest_segments(points, starts, ends)[0]


def nearest_segments(points, starts, ends, *, k=4):
    """Return distances, displacements from the wall and indices of nearest segments.

    A KD tree only selects candidates. Split long edges for the index, keeping
    both endpoints of every original edge. For a perpendicular projection at
    distance d, a sample on that edge lies within hypot(d, max_spacing/2).
    An endpoint projection is itself a sample. Thus after testing k candidates
    we can stop if all untested samples are farther than this bound. Clusters
    and uneven lengths may require increasing k, up to the entire index.
    """
    p, a, b = (np.asarray(x, dtype=float) for x in (points, starts, ends))
    if (p.ndim != 2 or p.shape[1] != 2 or a.ndim != 2 or a.shape[1] != 2
            or b.shape != a.shape or not len(a)):
        raise ValueError("Для расчёта расстояния нужны точки и отрезки стенки в плоскости.")
    if not all(np.isfinite(v).all() for v in (p, a, b)):
        raise ValueError("Неконечные координаты при расчёте расстояния до стенки.")
    t = b - a
    length = np.hypot(t[:, 0], t[:, 1])
    if not np.all(length > 0):
        raise ValueError("Обнаружена грань стенки нулевой длины.")
    unit = t / length[:, None]
    # At most 4 samples per face on average, even for one very long face.
    count = np.ceil(length / (.5 * length.mean())).astype(np.int64)
    owner = np.repeat(np.arange(len(a)), count + 1)
    offsets = np.cumsum(count + 1) - count - 1
    sub = np.arange(len(owner)) - offsets[owner]
    samples = a[owner] + t[owner] * (sub / count[owner])[:, None]
    samples[offsets + count] = b
    tree = cKDTree(samples)
    half_step = .5 * np.max(length / count)
    rounding = 16 * np.finfo(float).eps * max(np.max(np.abs(samples)), length.max())
    distance = np.empty(len(p))
    displacement = np.empty_like(p)
    face = np.empty(len(p), dtype=np.intp)
    pending = np.arange(len(p))
    width = min(max(int(k), 2), len(samples))
    while len(pending):
        # Bound temporary storage even when many candidates have equal distances.
        batch = max(1, 65536 // width)
        retry = np.zeros(len(pending), dtype=bool)
        for start in range(0, len(pending), batch):
            ids = pending[start:start + batch]
            distances, samples_idx = tree.query(p[ids], k=width)
            edges = owner[samples_idx]
            rel = p[ids, None] - a[edges]
            direction = unit[edges]
            s = (rel * direction).sum(axis=2)
            delta = rel - np.maximum(s, 0.)[..., None] * direction
            beyond = s >= length[edges]
            if beyond.any():
                rows, cols = np.nonzero(beyond)
                delta[rows, cols] = p[ids[rows]] - b[edges[rows, cols]]
            d = np.hypot(delta[..., 0], delta[..., 1])
            best = np.arange(len(ids)), d.argmin(axis=1)
            distance[ids] = d[best]
            displacement[ids] = delta[best]
            face[ids] = edges[best]
            if width < len(samples):
                bound = np.hypot(distance[ids], half_step)
                retry[start:start + batch] = distances[:, -1] <= bound * (1 + 1e-14) + rounding
        pending = pending[retry]
        width = min(width * 2, len(samples))
    return distance, displacement, face
