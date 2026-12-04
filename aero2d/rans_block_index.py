"""Logical in-block faces for cell-wise finite-volume accumulation."""

import numpy as np


def block_face_index(mesh, iL, iR):
    """Return the four stencil faces per cell and the remaining internal faces.

    Entries are relative to the supplied internal face order. Empty stencil
    positions index a zero sentinel at len(iL). An in-block face has opposite
    signs at its two cells. Block interfaces, including periodic self
    interfaces, remain in the general face path.

    Return None when the mesh has no usable tensor layout. Older saved meshes
    can lack logical data or have it out of step with the finite-volume mesh.
    """
    blocks = getattr(mesh, 'structured_blocks', ())
    if not getattr(mesh, 'structured', False) or not isinstance(blocks, (list, tuple)) or not blocks:
        return None

    nc, nn = mesh.n_cells, len(mesh.nodes)
    iL, iR = np.asarray(iL), np.asarray(iR)
    if (iL.ndim != 1 or iL.shape != iR.shape or not len(iL)
            or not np.issubdtype(iL.dtype, np.integer) or not np.issubdtype(iR.dtype, np.integer)
            or np.any(iL < 0) or np.any(iR < 0) or np.any(iL >= nc) or np.any(iR >= nc)):
        return None

    internal = np.flatnonzero(np.asarray(mesh.face_tag) == 0)
    face_cells = np.asarray(mesh.face_cells)
    face_nodes = np.asarray(mesh.face_nodes)
    if (len(internal) != len(iL) or face_cells.shape != (len(mesh.face_tag), 2)
            or face_nodes.shape != face_cells.shape
            or not np.issubdtype(face_nodes.dtype, np.integer)
            or not np.array_equal(face_cells[internal, 0], iL)
            or not np.array_equal(face_cells[internal, 1], iR)):
        return None

    block_owner = np.full(nc, -1, dtype=np.int32)
    column = np.empty(nc, dtype=np.int32)
    row = np.empty(nc, dtype=np.int32)
    edge_keys = np.empty((nc, 4), dtype=np.int64)
    expected = 0
    for owner, block in enumerate(blocks):
        if not isinstance(block, dict):
            return None
        try:
            cells = np.asarray(block.get('cell_ids'))
            nodes = np.asarray(block.get('node_ids'))
        except (TypeError, ValueError):
            return None
        if (cells.ndim != 2 or not cells.size or nodes.shape != (cells.shape[0]+1, cells.shape[1]+1)
                or not np.issubdtype(cells.dtype, np.integer)
                or not np.issubdtype(nodes.dtype, np.integer)
                or np.any(cells < 0) or np.any(cells >= nc)
                or np.any(nodes < 0) or np.any(nodes >= nn)):
            return None
        ids = cells.ravel()
        if np.any(block_owner[ids] >= 0) or len(np.unique(ids)) != len(ids):
            return None
        block_owner[ids] = owner
        height, width = cells.shape
        column[cells] = np.arange(width)
        row[cells] = np.arange(height)[:, None]
        expected += height*(width-1) + width*(height-1)

        sw, se = nodes[:-1, :-1], nodes[:-1, 1:]
        nw, ne = nodes[1:, :-1], nodes[1:, 1:]
        for side, (start, end) in enumerate(((sw, nw), (se, ne), (sw, se), (nw, ne))):
            edge_keys[cells, side] = np.minimum(start, end).astype(np.int64)*nn + np.maximum(start, end)
    if not expected or np.any(block_owner < 0):
        return None

    di = column[iR] - column[iL]
    dj = row[iR] - row[iL]
    positions = np.flatnonzero((block_owner[iL] == block_owner[iR]) & (np.abs(di) + np.abs(dj) == 1))
    left, right = iL[positions], iR[positions]
    side = np.where(di[positions] == 0, 2 + (dj[positions] > 0), di[positions] > 0)
    from_nodes = face_nodes[internal[positions]]
    if np.any(from_nodes < 0) or np.any(from_nodes >= nn):
        return None
    actual_keys = from_nodes.min(axis=1).astype(np.int64)*nn + from_nodes.max(axis=1)
    matches = (edge_keys[left, side] == actual_keys) & (edge_keys[right, side ^ 1] == actual_keys)
    positions, left, right, side = positions[matches], left[matches], right[matches], side[matches]
    if len(positions) != expected:
        return None
    slots = np.r_[left*4 + side, right*4 + (side ^ 1)]
    if np.any(np.bincount(slots, minlength=nc*4) > 1):
        return None

    faces = np.full((nc, 4), len(iL), dtype=np.int32)
    signs = np.zeros((nc, 4), dtype=np.int8)
    faces[left, side] = positions
    faces[right, side ^ 1] = positions
    signs[left, side] = 1
    signs[right, side ^ 1] = -1
    remaining = np.ones(len(iL), dtype=bool)
    remaining[positions] = False
    return faces, signs, np.flatnonzero(remaining).astype(np.int32)
