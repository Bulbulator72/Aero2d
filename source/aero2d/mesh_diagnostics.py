"""Read-only mesh diagnostics for preview and the saved RANS mesh."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .mesh_sections import _section
from .rans_mesh import QUALITY_METRICS, cell_quality, quality_norms
from .wall_distance import nearest_segments


# These are display/inspection guides only. No generator/solver gate uses them.
FACE_GUIDES = {
    "face_offset": ("Смещение на гранях", 1.0, False,
                    "где линия центров пересекает грань: 0 — середина, 1 — край, выше 1 — за краем"),
    "face_balance": ("Баланс центров", 0.05, True,
                     "меньшее расстояние от центров по нормали, делённое на их сумму: 0,5 — поровну; "
                     "0,05 соответствует примерно 1:19. Это геометрический ориентир, не порог запуска"),
}


def face_metrics(mesh):
    """Interior-face intersection offset and the smaller interpolation weight.

    Measurements are defined only when the two centres straddle the face.
    """
    faces = np.flatnonzero(mesh.face_tag == 0)
    left, right = mesh.face_cells[faces].T
    center = mesh.face_center[faces]
    normal = mesh.face_normal[faces]
    a, b = mesh.centroid[left] - center, mesh.centroid[right] - center
    dl = -np.einsum("ij,ij->i", a, normal)
    dr = np.einsum("ij,ij->i", b, normal)
    length = mesh.face_area[faces]
    good = (dl > 0) & (dr > 0) & (length > 0)
    d = dl[good] + dr[good]
    t = dl[good] / d
    cross = (1 - t[:, None]) * a[good] + t[:, None] * b[good]
    n = normal[good]
    offset = np.full(len(faces), np.nan)
    weight = np.full(len(faces), np.nan)
    offset[good] = np.abs(cross[:, 0] * n[:, 1] - cross[:, 1] * n[:, 0]) / (0.5 * length[good])
    weight[good] = np.minimum(dl[good], dr[good]) / d
    return faces, {"face_offset": offset, "face_balance": weight}


def face_offset(mesh):
    faces, values = face_metrics(mesh)
    return faces, values["face_offset"]


def _to_cells(mesh, faces, v, higher):
    valid = np.isfinite(v)
    out = np.full(mesh.n_cells, np.inf if higher else -np.inf)
    apply = np.minimum if higher else np.maximum
    for cells in mesh.face_cells[faces[valid]].T:
        apply.at(out, cells, v[valid])
    return np.ma.masked_invalid(out)


def offset_cells(mesh):
    faces, v = face_offset(mesh)
    return _to_cells(mesh, faces, v, False)


def outside_guide(key, v):
    _, guide, higher, _ = FACE_GUIDES[key]
    return v < guide if higher else v > guide + 1e-10


def face_quality_rows(mesh):
    faces, data = face_metrics(mesh)
    rows, values = [], {}
    for key, (name, guide, higher, hint) in FACE_GUIDES.items():
        v = data[key]
        cells = values[key] = _to_cells(mesh, faces, v, higher)
        n_bad = int(outside_guide(key, cells.compressed()).sum())
        valid = np.flatnonzero(np.isfinite(v))
        xy, worst = None, None
        if len(valid):
            j = valid[np.argmin(v[valid]) if higher else np.argmax(v[valid])]
            xy, worst = tuple(mesh.face_center[faces[j]]), float(v[j])
        rows.append(dict(key=key, name=name, worst=worst, xy=xy,
                         norm=f"{'≥' if higher else '≤'} {guide:g}", n_bad=n_bad,
                         status=("warn" if n_bad else "ok") if len(valid) else "na",
                         note="", hint=hint))
    return rows, values


def gap_sections(mesh, wall_ids, by_body):
    """Shortest connector for each pair, measured only if it stays in fluid."""
    for i, j in combinations(sorted(by_body), 2):
        a = mesh.nodes[mesh.face_nodes[wall_ids[by_body[i]]]]
        b = mesh.nodes[mesh.face_nodes[wall_ids[by_body[j]]]]
        best = None
        for source, target in ((a, b), (b, a)):
            vertices = np.unique(source.reshape(-1, 2), axis=0)
            d, delta, _ = nearest_segments(vertices, target[:, 0], target[:, 1])
            k = int(np.argmin(d))
            if best is None or d[k] < best[0]:
                best = (d[k], vertices[k], vertices[k] - delta[k])
        _, start, end = best
        yield i, j, _section(mesh, start, end), 0.5 * (start + end)


def mesh_diagnostics(mesh, chord=None, re=None, cq=None):
    """Return copyable diagnostics, leaving topology, solver and criteria intact."""
    if mesh.n_cells == 0:
        return "Сетка не содержит ячеек."
    have_c = chord is not None and np.isfinite(chord) and chord > 0
    have_re = re is not None and np.isfinite(re) and re > 0
    xy = lambda p: f"x={p[0]:.7g}, y={p[1]:.7g}"
    dim = lambda v: f"{v / chord:.4g} c" if have_c else f"{v:.4g} ед. геометрии"
    cq = cell_quality(mesh) if cq is None else cq
    lines = [f"Ячеек: {mesh.n_cells}. Координаты в единицах геометрии.",
             "Баланс центров и смещение на гранях даны для справки. Штатные проверки сетки сохраняются.",
             "", "Форма ячеек и переходы размера (сводка по всей сетке):"]
    for key, (ref, _, higher) in quality_norms(mesh).items():
        v = cq[key]
        i = int(np.argmin(v) if higher else np.argmax(v))
        bad = np.count_nonzero(v < ref if higher else v > ref)
        p = 5 if higher else 95
        lines.append(f"{QUALITY_METRICS[key][0]}: худшее {v[i]:.5g}, P{p} {np.percentile(v, p):.5g}; "
                     f"хуже ориентира {bad}/{len(v)}; ячейка №{i+1}, {xy(mesh.centroid[i])}.")

    faces, data = face_metrics(mesh)
    for key, (name, guide, higher, hint) in FACE_GUIDES.items():
        v = data[key]
        ok = np.flatnonzero(np.isfinite(v))
        lines += ["", f"{name}: {hint}."]
        if len(ok):
            i = ok[np.argmin(v[ok]) if higher else np.argmax(v[ok])]
            p = 5 if higher else 95
            lines.append(f"P{p} = {np.percentile(v[ok], p):.4g}; худшее = {v[i]:.4g}; "
                         f"граней хуже ориентира: {outside_guide(key, v[ok]).sum()}/{len(ok)}.")
            face = faces[i]
            cells = mesh.face_cells[face] + 1
            lines.append(f"Худшая грань между ячейками №{cells[0]} и №{cells[1]}, {xy(mesh.face_center[face])}.")
        if len(ok) < len(v) or not len(v):
            lines.append(f"Нет значения у {len(v)-len(ok)} из {len(v)} внутренних граней.")

    wall = np.flatnonzero(mesh.face_tag == 1)
    if not len(wall):
        return "\n".join(lines + ["", "В сетке нет граней стенок."])
    body = mesh.face_body[wall]
    by_body = {int(b): np.flatnonzero(body == b) for b in np.unique(body) if b >= 0}
    center = mesh.face_center[wall]
    dn = np.einsum("ij,ij->i", center - mesh.centroid[mesh.face_cells[wall, 0]], mesh.face_normal[wall])
    lines += ["", "Первый ряд по элементам: расстояние от центра ячейки до стенки (по нормали)."]
    for b, ids in by_body.items():
        valid = ids[np.isfinite(dn[ids]) & (dn[ids] > 0)]
        if len(valid) < len(ids):
            lines.append(f"Элемент {b+1}: неверное расстояние у {len(ids)-len(valid)} граней.")
        if not len(valid):
            continue
        i = valid[np.argmax(dn[valid])]
        med, p95 = np.percentile(dn[valid], [50, 95])
        lines.append(f"Элемент {b+1}: медиана {dim(med)}, P95 {dim(p95)}, "
                     f"макс. {dim(dn[i])} ({xy(center[i])}).")
        if have_c and have_re:
            factor = re * np.sqrt(0.026 * re ** (-1 / 7) / 2) / chord
            lines.append(f"   Оценка y⁺ по плоской пластине: P95 {p95*factor:.3g}, "
                         f"макс. {dn[i]*factor:.3g}. Это не y⁺ по полю течения.")
    if len(by_body) > 1:
        lines += ["", "Щели: сечения по кратчайшим отрезкам между элементами."]
        for i, j, s, p in gap_sections(mesh, wall, by_body):
            name = f"Элементы {i+1}–{j+1}"
            if s:
                lines.append(f"{name}: {s['count']} интервалов на {dim(s['length'])}; "
                             f"макс. шаг {dim(s['largest'])}; середина: {xy(p)}.")
            else:
                lines.append(f"{name}: нет измерения (нет непрерывного участка жидкости между стенками).")
    if have_c:
        points = mesh.nodes[mesh.face_nodes[wall].ravel()]
        tip_x = points[:, 0].max()
        tip_y = points[points[:, 0] == tip_x, 1]
        point = np.array([tip_x + .25 * chord, .5 * (tip_y.min() + tip_y.max())])
        width = np.array([0., .05 * chord])
        wake = _section(mesh, point - width, point + width)
        lines += ["", "За последней кромкой: вертикальное сечение ±0,05 c на расстоянии 0,25 c по x."]
        if wake:
            lines.append(f"{wake['count']} интервалов, макс. шаг {dim(wake['largest'])}; "
                         f"центр: {xy(point)}. Это не положение следа по полю течения.")
        else:
            lines.append("Нет измерения: сечение не целиком в жидкости или лежит на границе.")
    lines += ["", "P95: у 95 % измерений значение не выше указанного. P5: нижний 5-й процентиль.",
              "Для отрыва проверяйте также разрешение следа и изменение Cd на другой сетке."]
    return "\n".join(lines)
