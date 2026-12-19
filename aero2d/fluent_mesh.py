"""Write the exact RANS mesh as a 2D Ansys Fluent legacy ASCII mesh."""
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .mesh_check import validate_rans_mesh


def export_fluent_mesh(mesh, path, *, chord_ref, chord_m):
    """Export a conforming triangle/quad mesh, scaling the reference chord to metres.

    Connectivity is not regenerated. Fluent's 2D c0 is on the left of the
    directed edge, same as Mesh.face_cells[:, 0]; an absent c1 becomes 0.
    """
    chord_ref, chord_m = float(chord_ref), float(chord_m)
    if not all(isfinite(x) and x > 0 for x in (chord_ref, chord_m)):
        raise ValueError("Опорная хорда сетки и хорда в метрах должны быть положительными.")
    validate_rans_mesh(mesh)
    scale = chord_m / chord_ref
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        xy = mesh.nodes * scale
    if (not isfinite(scale) or scale <= 0 or not np.isfinite(xy).all()
            or np.any((xy[mesh.face_nodes[:, 0]] == xy[mesh.face_nodes[:, 1]]).all(axis=1))):
        raise ValueError("Выбранный масштаб не позволяет записать координаты узлов.")
    nc, nn, nf = len(mesh.cells), len(xy), len(mesh.face_nodes)
    types = np.fromiter((1 if len(cell) == 3 else 3 for cell in mesh.cells),
                        dtype=np.uint8, count=nc)
    zones = [("interior", "interior", 2, np.flatnonzero(mesh.face_tag == 0)),
             ("pressure-far-field", "farfield", 9, np.flatnonzero(mesh.face_tag == 2))]
    walls = np.flatnonzero(mesh.face_tag == 1)
    bodies = mesh.face_body[walls]
    for body in np.unique(bodies):
        zones.append(("wall", f"wall-element-{body + 1}", 3, walls[bodies == body]))
    zones = [z for z in zones if len(z[3])]

    path = Path(path)
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", delete=False, encoding="ascii", newline="\n",
                                dir=path.parent, prefix=".aero2d-", suffix=".tmp") as f:
            tmp = Path(f.name)
            f.write(f'(0 "Aero2D 2D mesh; reference chord {chord_m:.17g} m")\n(2 2)\n'
                    f"(12 (0 1 {nc:x} 0))\n(13 (0 1 {nf:x} 0))\n(10 (0 1 {nn:x} 0 2))\n")
            f.write(f"(10 (1 1 {nn:x} 1 2)(\n")
            np.savetxt(f, xy, fmt="%.17g")
            f.write("))\n")
            if (types == types[0]).all():
                f.write(f"(12 (2 1 {nc:x} 1 {types[0]:x}))\n")
            else:
                f.write(f"(12 (2 1 {nc:x} 1 0)(\n")
                for start in range(0, nc, 32):
                    f.write(" ".join(str(v) for v in types[start:start + 32]) + "\n")
                f.write("))\n")
            first = 1
            for zone_id, (_, _, bc, idx) in enumerate(zones, start=3):
                last = first + len(idx) - 1
                f.write(f"(13 ({zone_id:x} {first:x} {last:x} {bc:x} 2)(\n")
                for fi in idx:
                    a, b = mesh.face_nodes[fi]
                    c0, c1 = mesh.face_cells[fi]
                    f.write(f"{a + 1:x} {b + 1:x} {c0 + 1:x} {c1 + 1:x}\n")
                f.write("))\n")
                first = last + 1
            f.write("(39 (2 fluid fluid 1)())\n")
            for zone_id, (kind, name, _, _) in enumerate(zones, start=3):
                f.write(f"(39 ({zone_id} {kind} {name} 1)())\n")
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
