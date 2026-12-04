"""Recover tensor-product indexing of the existing near-wall layer blocks.

Only metadata is created: coordinates and source cell ordering stay unchanged.
Indices are local to a layer builder's returned ``nodes`` and ``quads`` arrays.
The global mesher adds its existing node/cell offsets afterwards.
"""
from __future__ import annotations

import numpy as np


def _grid_from_cells(quads):
    """Recover G[j,i] from a row-major array of [SW,SE,NE,NW] cells."""
    q = np.asarray(quads, dtype=np.int64)
    if q.ndim != 3 or q.shape[2] != 4 or min(q.shape[:2]) < 1:
        raise ValueError("Structured layers: invalid rectangular cell array")
    nj, ni = q.shape[:2]
    grid = np.full((nj + 1, ni + 1), -1, dtype=np.int64)
    for target, values in ((grid[:-1, :-1], q[..., 0]), (grid[:-1, 1:], q[..., 1]),
                           (grid[1:, 1:], q[..., 2]), (grid[1:, :-1], q[..., 3])):
        assigned = target >= 0
        if np.any(assigned & (target != values)):
            raise ValueError("Structured layers: cells do not form a tensor-product grid")
        target[:] = values
    return grid


def _patch(nodes, quads, grid, cell_ids, kind, name, normal_axis, normal_sign=1):
    """Validate one patch and make its physical cell orientation CCW."""
    grid = np.asarray(grid, dtype=np.int64).copy()
    cells = np.asarray(cell_ids, dtype=np.int64).copy()
    if grid.ndim != 2 or min(grid.shape) < 2 or cells.shape != (grid.shape[0] - 1, grid.shape[1] - 1):
        raise ValueError("Structured layers: inconsistent logical node/cell dimensions")
    if (np.any(grid < 0) or np.any(grid >= len(nodes)) or np.any(cells < 0)
            or np.any(cells >= len(quads))):
        raise ValueError("Structured layers: logical indices outside source arrays")

    def logical_corners(g):
        return np.stack((g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]), axis=-1)

    corners = logical_corners(grid)
    if not np.array_equal(np.sort(corners.reshape(-1, 4), axis=1),
                          np.sort(quads[cells.ravel()], axis=1)):
        raise ValueError("Structured layers: logical cells do not match their source cells")
    p = nodes[corners]
    local = p - p[..., :1, :]
    following = np.roll(local, -1, axis=-2)
    signed = .5 * (local[..., 0] * following[..., 1] - local[..., 1] * following[..., 0]).sum(axis=-1)
    if not np.isfinite(signed).all() or np.any(signed == 0):
        raise ValueError("Structured layers: nonfinite or degenerate logical cell")
    if np.all(signed < 0):
        grid, cells = grid[:, ::-1].copy(), cells[:, ::-1].copy()
        if normal_axis == 1:
            normal_sign = -normal_sign
    elif not np.all(signed > 0):
        raise ValueError("Structured layers: inconsistent orientation within a logical block")
    return dict(node_ids=grid, cell_ids=cells, kind=kind, name=name,
                normal_axis=int(normal_axis), normal_sign=int(normal_sign))


def capture_layer_blocks(block):
    """Return validated logical patches covering every source quad exactly once.

    Supported producers are the sharp/short C layers, the C layer plus strip
    behind a blunt end, and the closed O layers with optional first-row fans.
    Fan triangles are intentionally left to the caller's separate patch builder.

    ``normal_axis`` names the logical axis (0=j, 1=i) along the original normal
    march. ``normal_sign`` says whether increasing that index goes outward.
    The blunt-end strip's normal march is downstream away from its wall.
    """
    try:
        nodes = np.asarray(block["nodes"], dtype=float)
        raw = np.asarray(block["quads"])
        n = int(block["layers"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Structured layers: source block lacks layer indexing data") from error
    if (nodes.ndim != 2 or nodes.shape[1] != 2 or not np.isfinite(nodes).all()
            or raw.ndim != 2 or raw.shape[1] != 4 or not np.issubdtype(raw.dtype, np.integer)
            or n < 1 or len(raw) < 1 or np.any(raw < 0) or np.any(raw >= len(nodes))):
        raise ValueError("Structured layers: invalid source nodes, quads or layer count")
    quads = raw.astype(np.int64, copy=False)
    patches = []

    if block.get("closed_wall"):
        try:
            m = int(block["stats"]["wall_vertices"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Structured layers: closed layer lacks wall vertex count") from error
        remaining = len(nodes) - m
        if m < 3 or remaining <= 0 or remaining % n:
            raise ValueError("Structured layers: invalid closed-layer dimensions")
        e = remaining // n
        idx = (m + np.arange(n * e, dtype=np.int64)).reshape(n, e)
        expected = m + (n - 1) * e
        if len(quads) != expected:
            raise ValueError("Structured layers: closed-layer cells do not match its rings")
        if e == m:
            grid = np.vstack((np.arange(m, dtype=np.int64), idx))
            grid = np.column_stack((grid, grid[:, 0]))
            cells = np.arange(len(quads), dtype=np.int64).reshape(n, m)
            patches.append(_patch(nodes, quads, grid, cells, "closed_layer", "closed wall layer", 0))
        else:
            # At a fan the first offset ring has more nodes than the wall.
            # Group consecutive wall quads into one-row tensor bands, breaking
            # only where a fan gives the shared wall vertex two outer nodes.
            # The outer annulus stays one regular tensor grid.
            if e < m:
                raise ValueError("Structured layers: closed fan ring is smaller than its wall")
            wall_quads = quads[:m]
            boundaries = [0]
            for i in range(1, m):
                previous, current = wall_quads[i - 1], wall_quads[i]
                if previous[3] != current[0] or previous[2] != current[1]:
                    boundaries.append(i)
            boundaries.append(m)
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                band = wall_quads[start:end]
                inner = np.r_[band[0, 0], band[:, 3]]
                outer = np.r_[band[0, 1], band[:, 2]]
                grid = np.vstack((inner, outer))
                cells = np.arange(start, end, dtype=np.int64)[None, :]
                patches.append(_patch(nodes, quads, grid, cells, "closed_first_row",
                                      f"wall band {start}..{end - 1}", 0))
            if n > 1:
                grid = np.column_stack((idx, idx[:, 0]))
                cells = m + np.arange((n - 1) * e, dtype=np.int64).reshape(n - 1, e)
                patches.append(_patch(nodes, quads, grid, cells, "closed_outer", "outer closed rings", 0))

    elif block.get("blunt"):
        # The body wall is emitted as (0,1), (1,2), ... followed by the
        # strip's wall faces. This distinguishes its two logical grids.
        wall = list(block.get("wall", ()))
        prefix = 0
        for edge in wall:
            if tuple(map(int, edge)) != (prefix, prefix + 1):
                break
            prefix += 1
        m, mb = prefix + 1, len(wall) - prefix
        numerator = len(quads) - n * (m - 1)
        denominator = 2 * n + mb
        if m < 3 or mb < 2 or mb % 2 or numerator <= 0 or numerator % denominator:
            raise ValueError("Structured layers: cannot recover blunt-strip dimensions")
        k = numerator // denominator
        np_path = m + 2 * k
        c_count = n * (np_path - 1)
        if len(nodes) != np_path + (k + 1) * (mb - 1) + n * np_path:
            raise ValueError("Structured layers: blunt-strip node dimensions disagree")
        cq = quads[:c_count].reshape(n, np_path - 1, 4)
        grid = _grid_from_cells(cq)
        patches.append(_patch(nodes, quads, grid, np.arange(c_count).reshape(n, np_path - 1),
                              "c_layer", "blunt-end C layer", 0))
        sq = quads[c_count:].reshape(k, mb, 4).transpose(1, 0, 2)
        grid = _grid_from_cells(sq)
        cells = c_count + np.arange(k * mb).reshape(k, mb).T
        patches.append(_patch(nodes, quads, grid, cells, "blunt_strip", "strip behind blunt end", 1))

    else:
        if len(quads) % n:
            raise ValueError("Structured layers: C-layer rows have different cell counts")
        columns = len(quads) // n
        grid = _grid_from_cells(quads.reshape(n, columns, 4))
        patches.append(_patch(nodes, quads, grid, np.arange(len(quads)).reshape(n, columns),
                              "c_layer", "C wall and wake layer", 0))

    coverage = np.zeros(len(quads), dtype=np.int64)
    for patch in patches:
        np.add.at(coverage, patch["cell_ids"].ravel(), 1)
    if not np.all(coverage == 1):
        raise ValueError("Structured layers: logical patches overlap or miss source quads")
    return patches
