"""Experimental block-tridiagonal residual correction normal to quadrilateral wall layers."""
from __future__ import annotations

import numpy as np
from scipy.sparse import bsr_matrix

from .bilu import block_ilu_type


def wall_lines(mesh):
    """Trace opposite edges away from each wall, stopping at triangles or shared cells."""
    edges = {}
    for pair, neighbours in zip(mesh.face_nodes, mesh.face_cells):
        a, b = map(int, pair)
        edges[min(a, b), max(a, b)] = tuple(map(int, neighbours))
    used = set()
    lines = []
    for face in np.flatnonzero(mesh.face_tag == 1):
        cell = int(mesh.face_cells[face, 0])
        entry = mesh.face_nodes[face]
        line = []
        while cell >= 0 and cell not in used and len(mesh.cells[cell]) == 4:
            used.add(cell)
            line.append(cell)
            a, b = (int(x) for x in mesh.cells[cell] if x not in entry)
            entry = (min(a, b), max(a, b))
            left, right = edges[entry]
            cell = right if cell == left else left
        if len(line) > 1:
            lines.append(line)
    return lines


class WallLineCorrection:
    """Apply ILU, then solve the remaining first-order residual on disjoint wall lines."""

    def __init__(self, base, mesh, pattern, nv, native=False):
        self.base = base
        self.nv = nv
        lines = wall_lines(mesh)
        if not lines:
            raise ValueError("Для линейной поправки нужны хотя бы два ряда четырёхугольников у стенки.")
        self.cells = np.concatenate(lines)
        pos = np.full(mesh.n_cells, -1, dtype=int)
        pos[self.cells] = np.arange(len(self.cells))
        line_id = np.repeat(np.arange(len(lines)), list(map(len, lines)))
        row, col = pattern
        r, c = pos[row], pos[col]
        local = np.flatnonzero((r >= 0) & (c >= 0) & (abs(r - c) <= 1))
        self.subset = local[line_id[r[local]] == line_id[c[local]]]
        # In line order ILU(0) is exact for each block-tridiagonal subsystem.
        self.tri = block_ilu_type(nv, native=native)(
            len(self.cells), r[self.subset], c[self.subset], k=nv, perm=np.arange(len(self.cells)))
        rows = np.flatnonzero(r >= 0)
        self.entries = rows[np.argsort(r[rows], kind="stable")]
        self.columns = col[self.entries]
        self.ptr = np.r_[0, np.cumsum(np.bincount(r[rows]))]
        self.shape = (len(self.cells)*nv, mesh.n_cells*nv)

    def factor(self, blocks):
        self.base.factor(blocks)
        self.tri.factor(blocks[self.subset])
        if not np.isfinite(self.tri.invU).all():
            raise np.linalg.LinAlgError("Nonfinite wall-line pivot")
        self.invU = self.base.invU
        self.wall_matrix = bsr_matrix((blocks[self.entries], self.columns, self.ptr), shape=self.shape)
        return self

    def solve(self, rhs):
        x = self.base.solve(rhs).reshape(-1, self.nv)
        residual = rhs.reshape(-1, self.nv)[self.cells].ravel() - self.wall_matrix @ x.ravel()
        x[self.cells] += self.tri.solve(residual).reshape(-1, self.nv)
        return x.ravel()
