"""Reversed wall shear on the upper surface of a separate RANS flap."""
from __future__ import annotations

import numpy as np

from .rans import GAM, SUTH, _step_pressure


def _upper_faces(mesh, element, body):
    """Walk the oriented mesh boundary from the nose towards the upper TE."""
    wall = np.flatnonzero((mesh.face_tag == 1) & (mesh.face_body == body))
    if not len(wall):
        raise ValueError("На сетке нет стенки выбранного элемента.")
    # Aero2d contours start and end at the trailing edge. The two points
    # differ for a blunt edge. Select its upper corner in the flap frame.
    contour = np.column_stack((element.x, element.y))
    ends = contour[[0, -1]]
    te = ends.mean(axis=0)
    source, target = mesh.face_nodes[wall].T
    points = mesh.nodes[source]
    # Repaneling moves the geometric nose by a few tiny faces. Locate it
    # directly on the mesh shared by both runs to avoid including lower skin.
    nose = np.argmax(np.linalg.norm(points - te, axis=1))
    le = points[nose]
    chord = float(np.linalg.norm(te - le))
    if not np.isfinite(chord) or chord <= 0.:
        raise ValueError("Не удалось определить хорду закрылка.")
    axis = (te - le) / chord
    upper_te = ends[np.argmax((ends - te) @ np.array([-axis[1], axis[0]]))]

    # The left cell owns each wall face. Its outward normal points into
    # the body, so the boundary runs clockwise and follows the upper skin
    # from LE to TE. Global face order has no geometric significance.
    next_face = dict(zip(source, wall))
    if len(next_face) != len(wall) or set(source) != set(target):
        raise ValueError("Стенка закрылка не образует замкнутый контур.")
    node = source[nose]
    stop = source[np.argmin(np.linalg.norm(points - upper_te, axis=1))]
    faces = []
    while node != stop and len(faces) < len(wall):
        face = next_face[node]
        faces.append(face)
        node = mesh.face_nodes[face, 1]
    if node != stop or len(faces) < 3:
        raise ValueError("Недостаточно граней для определения верхней поверхности закрылка.")
    faces = np.asarray(faces)
    x = (mesh.face_center[faces] - le) @ axis / chord
    if np.any(np.diff(x) <= 0):
        raise ValueError("Верхняя поверхность неоднозначна в координатах хорды закрылка.")
    ds = mesh.face_area[faces] / chord
    return faces, x, np.cumsum(ds) - .5 * ds, float(ds.sum()), chord


def _shear(mesh, state, faces):
    """Signed tau / mu_inf as in RansSolver._forces_primitive. Same zeroes as Cf."""
    cell = mesh.face_cells[faces, 0]
    normal = mesh.face_normal[faces]
    dn = np.einsum("ij,ij->i", mesh.face_center[faces] - mesh.centroid[cell], normal)
    q = np.asarray(state[cell, :4], float)
    rho = q[:, 0]
    if np.any(dn <= 0.) or np.any(rho <= 0.) or not np.isfinite(q).all():
        raise ValueError("Некорректное поле в пристеночном слое закрылка.")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        temperature = GAM * _step_pressure(q) / rho
        viscosity = temperature**1.5 * (1 + SUTH) / (temperature + SUTH)
        ut = (-q[:, 1] * normal[:, 1] + q[:, 2] * normal[:, 0]) / rho
        shear = viscosity * ut / np.maximum(dn, 1.e-14)
    if np.any(temperature <= 0.) or not np.isfinite(shear).all():
        raise ValueError("Не удалось определить трение на закрылке.")
    return shear


def _reversed_zones(x, arc, end_arc, tau):
    """Interpolate opposite shear signs at face centres in surface order."""
    threshold = 1.e-10 * np.max(np.abs(tau))
    nonzero = np.flatnonzero(np.abs(tau) > threshold)
    negative = tau[nonzero] < 0.
    cuts = np.flatnonzero(np.diff(np.r_[False, negative, False]))
    points = np.column_stack((x, arc))

    def crossing(i, j):
        if j != i + 1:
            # One zero sample fixes the crossing. Use the middle of a
            # numerically zero plateau if the sign differs across it.
            return .5 * (points[i + 1] + points[j - 1])
        fraction = tau[i] / (tau[i] - tau[j])
        return points[i] + fraction * (points[j] - points[i])

    zones = []
    unresolved = 0
    for start, stop in cuts.reshape(-1, 2):
        section = nonzero[start:stop]
        # An isolated negative face is not a resolved reversal. A reverse
        # segment at the nose may precede stagnation rather than separation.
        if start == 0 or not np.any(np.diff(section) == 1):
            unresolved += 1
            continue
        x0, s0 = crossing(nonzero[start - 1], section[0])
        reattached = stop < len(nonzero)
        x1, s1 = crossing(section[-1], nonzero[stop]) if reattached else (1., end_arc)
        zones.append(dict(start=float(x0), end=float(x1), length=float(x1 - x0),
                          length_arc=float(s1 - s0), reattached=bool(reattached)))
    return zones, unresolved


def flap_separation(polar, index=0, body=None):
    """Измерить отрыв на верхней стороне последнего (или заданного) элемента.

    Индекс тела с нуля. Хорда проведена от наиболее удалённой от торца
    точки контура до середины торца. start, end и length — проекции на эту
    хорду в долях её длины. length_arc — длина по поверхности в тех же
    единицах. Основная зона самая длинная, zones содержит все разрешённые
    зоны. Для выхода на заднюю кромку end=1 и reattached=False.
    Достоверность сходимости самого поля проверяется отдельно.
    """
    ctx = polar.field_ctx or {}
    elements = ctx.get("elements") or ()
    result = dict(status="unavailable", body=None, start=None, end=None, length=None,
                  length_arc=None, reattached=None, total_length=None, zones=[], reason="")
    if body is None:
        if len(elements) < 2:
            return dict(result, reason="Нет отдельного закрылка.")
        body = len(elements) - 1
    if not isinstance(body, (int, np.integer)) or not 0 <= body < len(elements):
        return dict(result, reason="Отсутствует выбранный элемент.")
    result["body"] = int(body)
    mesh, states = ctx.get("mesh"), ctx.get("states")
    if (polar.method != "rans" or mesh is None or states is None
            or not 0 <= index < len(states) or states[index] is None):
        return dict(result, reason="Нет сохранённого поля RANS.")
    state = np.asarray(states[index])
    if state.ndim != 2 or state.shape[0] != mesh.n_cells or state.shape[1] not in (5, 6, 7):
        return dict(result, reason="Поле RANS несовместимо с сеткой.")
    try:
        faces, x, arc, end_arc, chord = _upper_faces(mesh, elements[body], body)
        shear = _shear(mesh, state, faces)
    except ValueError as exc:
        return dict(result, status="unresolved", reason=str(exc))
    zones, unresolved = _reversed_zones(x, arc, end_arc, shear)
    result.update(chord=chord, zones=zones, unresolved_count=unresolved)
    if zones:
        result.update(max(zones, key=lambda zone: zone["length"]))
        result.update(status="separated", total_length=sum(z["length"] for z in zones))
    elif unresolved or not np.any(shear > 0):
        result.update(status="unresolved", reason="Нет надёжной смены знака трения на верхней поверхности.")
    else:
        result.update(status="attached", length=0., length_arc=0., total_length=0.)
    return result


def separation_text(result):
    """Краткая подпись основной зоны с координатами в долях хорды закрылка."""
    if result["status"] == "attached":
        return "Обратного течения нет, L/cз = 0."
    if result["status"] != "separated":
        return result["reason"]
    end = f"{result['end']:.4f}" if result["reattached"] else "1 (до кромки)"
    label = f"x/cз = {result['start']:.4f}–{end}, L/cз = {result['length']:.4f}"
    if len(result["zones"]) > 1:
        label += f", зон {len(result['zones'])}, суммарно {result['total_length']:.4f}"
    return label
