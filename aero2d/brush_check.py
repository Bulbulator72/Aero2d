"""Приёмка сетки кисти до замены текущего предпросмотра."""
from __future__ import annotations

import numpy as np

from .mesh_check import validate_rans_mesh
from .rans_mesh import quality_summary


def _boundary(mesh):
    # Rebuilding connectivity may reorder faces. Match directed edges, including
    # their wall IDs, independently of their position in the face array.
    ids = np.flatnonzero(mesh.face_tag)
    nodes = mesh.face_nodes[ids]
    ids = ids[np.lexsort(nodes.T)]
    edges = np.column_stack((mesh.face_nodes[ids], mesh.face_tag[ids], mesh.face_body[ids]))
    wall = ids[mesh.face_tag[ids] == 1]
    wc = mesh.face_cells[wall, 0]
    # Same normal projection as the first-row height in App._set_mesh.
    height = 2 * np.einsum("ij,ij->i", mesh.face_center[wall] - mesh.centroid[wc], mesh.face_normal[wall])
    return edges, height


def _check_preserved(source, candidate):
    if not np.array_equal(candidate.nodes[:len(source.nodes)], source.nodes):
        raise ValueError("Кисть изменила координаты исходных узлов.")
    before, h0 = _boundary(source)
    after, h1 = _boundary(candidate)
    if not np.array_equal(before, after):
        raise ValueError("Кисть изменила контуры элементов или внешнюю границу сетки.")
    if not np.array_equal(h0, h1):
        raise ValueError("Кисть изменила высоту первого ряда у стенки.")

    quads = np.fromiter((len(c) == 4 for c in source.cells), bool, source.n_cells)
    if candidate.n_cells < source.n_cells or sum(len(c) == 4 for c in candidate.cells) != quads.sum():
        raise ValueError("Разрешено только деление внешних треугольников.")

    # Protect all quadrilateral rows and the triangular fans at wall corners.
    wall_node = np.zeros(len(source.nodes), bool)
    wall_node[source.face_nodes[source.face_tag == 1]] = True
    touches = wall_node[source.face_nodes].any(axis=1)
    adjacent = source.face_cells[touches].ravel()
    protected = quads.copy()
    protected[adjacent[adjacent >= 0]] = True
    if any(tuple(candidate.cells[i]) != tuple(source.cells[i]) for i in np.flatnonzero(protected)):
        raise ValueError("Кисть изменила связность пристеночного слоя.")
    for name in ("centroid", "volume", "wall_dist"):
        if not np.array_equal(getattr(source, name)[protected],
                              getattr(candidate, name)[:source.n_cells][protected]):
            raise ValueError("Кисть изменила геометрию пристеночного слоя.")
    return dict(quads=int(quads.sum()), wall_faces=len(h0), first_height_max_change=float(np.max(abs(h1 - h0))))


def validate_brush_mesh(source, candidate):
    """Check all cells against the same norms as the C-block preview. Never modify either mesh."""
    validate_rans_mesh(candidate)
    report = _check_preserved(source, candidate)
    rows = quality_summary(candidate)
    failed = [row for row in rows if row["status"] != "ok"]
    if failed:
        # A warning at an unchanged wall can predate the stroke. Only compute
        # the previous metrics on failure, to distinguish these cases.
        previous = {row["key"]: row for row in (rows if source is candidate else quality_summary(source))}
        errors = ["Сетка после сгущения не прошла проверку качества."]
        for row in failed:
            x, y = row["xy"]
            old = previous[row["key"]]
            note = f" До мазка тоже вне нормы ({old['worst']:.6g})." if old["status"] != "ok" else ""
            errors.append(f"{row['name']} = {row['worst']:.6g}, требуется {row['norm']}, "
                          f"вне нормы {row['n_bad']} яч. (x={x:.6g}, y={y:.6g}).{note}")
        raise ValueError("\n".join(errors))
    worst = {row["key"]: row["worst"] for row in rows}
    return dict(report, cells=candidate.n_cells, det_min=worst["det"], quality_min=worst["quality"],
                min_angle=worst["angle"], volume_ratio_max=worst["vol_ratio"], nonortho_max=worst["nonortho"])
