"""Potential-flow velocity seed for a fresh RANS calculation.

Solve the weak Laplace equation for a *perturbation* to uniform flow:
zero perturbation potential at the far field and zero total normal velocity
on solid walls. P1 elements use the existing triangular grid, with an
internal diagonal in quads only for this auxiliary calculation.
"""
from __future__ import annotations

import numpy as np


def _twice_area(x, tri):
    p = x[tri]
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _triangulate(mesh):
    sizes = np.fromiter(map(len, mesh.cells), dtype=np.int8, count=mesh.n_cells)
    if np.any((sizes != 3) & (sizes != 4)):
        raise ValueError("ожидаются треугольные и четырёхугольные ячейки")
    it, iq = np.flatnonzero(sizes == 3), np.flatnonzero(sizes == 4)
    tr = np.asarray([mesh.cells[i] for i in it], dtype=np.int32).reshape(-1, 3)
    q = np.asarray([mesh.cells[i] for i in iq], dtype=np.int32).reshape(-1, 4)
    a, b = q[:, [0, 1, 2]], q[:, [0, 2, 3]]
    c, d = q[:, [0, 1, 3]], q[:, [1, 2, 3]]
    x = mesh.nodes
    qa = np.minimum(_twice_area(x, a), _twice_area(x, b))
    qb = np.minimum(_twice_area(x, c), _twice_area(x, d))
    use_a = (qa >= qb)[:, None]
    return (np.concatenate((tr, np.where(use_a, a, c), np.where(use_a, b, d))),
            np.concatenate((it, iq, iq)))


def potential_velocity(mesh, freestream):
    """Return one velocity vector per cell, without modifying `mesh`."""
    import warnings
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import MatrixRankWarning, spsolve

    nodes = np.asarray(mesh.nodes, dtype=float)
    velocity = np.asarray(freestream, dtype=float)
    tri, owners = _triangulate(mesh)
    area2 = _twice_area(nodes, tri)
    if not np.isfinite(area2).all() or np.any(area2 <= 0):
        raise ValueError("вспомогательная триангуляция содержит вырожденные ячейки")
    p = nodes[tri]
    edge = p[:, [1, 2, 0]] - p[:, [2, 0, 1]]
    # Gradients of the three linear nodal basis functions, for CCW triangles.
    grad = np.stack((edge[:, :, 1], -edge[:, :, 0]), axis=2) / area2[:, None, None]
    local = np.einsum("tai,tbi->tab", grad, grad) * (0.5 * area2[:, None, None])
    n = len(nodes)
    mat = coo_matrix((local.ravel(),
                      (np.repeat(tri, 3, axis=1).ravel(), np.tile(tri, (1, 3)).ravel())),
                     shape=(n, n)).tocsr()

    fixed = np.zeros(n, dtype=bool)
    fixed[mesh.face_nodes[mesh.face_tag == 2].ravel()] = True
    if not fixed.any():
        raise ValueError("нет внешней границы")
    used = np.bincount(tri.ravel(), minlength=n) > 0
    free = np.flatnonzero(used & ~fixed)
    rhs = np.zeros(n)
    wall = mesh.face_tag == 1
    g = -(mesh.face_normal[wall] @ velocity) * mesh.face_area[wall] * 0.5
    np.add.at(rhs, mesh.face_nodes[wall].ravel(), np.repeat(g, 2))
    phi = np.zeros(n)
    if free.size and np.any(rhs[free]):
        a = mat[free][:, free].tocsc()
        s = diags(1.0 / np.sqrt(a.diagonal()), format="csc")
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                phi[free] = s @ spsolve((s @ a @ s).tocsc(), s @ rhs[free])
            except (MatrixRankWarning, RuntimeError) as exc:
                raise ValueError("не удалось решить уравнение потенциала") from exc
        defect = s @ (a @ phi[free] - rhs[free])
        if not np.isfinite(phi).all() or np.linalg.norm(defect) > 1.e-5 * np.linalg.norm(s @ rhs[free]):
            raise ValueError("невязка решения уравнения потенциала слишком велика")

    # A constant shift in a triangle's potential does not affect its velocity.
    vals = phi[tri]
    dv = np.einsum("ta,tai->ti", vals - vals[:, :1], grad)
    total_area = np.bincount(owners, weights=area2, minlength=mesh.n_cells)
    result = velocity + np.column_stack(
        [np.bincount(owners, weights=area2 * dv[:, j], minlength=mesh.n_cells) / total_area
         for j in range(2)])
    if not np.isfinite(result).all():
        raise ValueError("получено некорректное поле скорости")
    return result


def potential_direction_velocity(mesh, freestream):
    """Use the potential direction without seeding speed spikes in narrow gaps."""
    vectors = potential_velocity(mesh, freestream)
    speed = np.linalg.norm(vectors, axis=1)
    ref = float(np.linalg.norm(freestream))
    factor = np.divide(ref, speed, out=np.zeros_like(speed), where=speed > 1e-12 * ref)
    return vectors * factor[:, None]
