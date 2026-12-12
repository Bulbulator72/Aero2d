"""Фактические значения y⁺ по сохранённому полю RANS без запуска решателя."""
from __future__ import annotations

import numpy as np

from .rans import GAM, SUTH, _step_pressure


def yplus_summary(polar, index):
    """Сводка y⁺ по граням стенки каждого элемента для одного угла.

    Медиана и 95-й процентиль считаются по граням без весов. Координаты
    максимума — центр грани в единицах геометрии. Для пустой точки возвращает [].
    """
    ctx = polar.field_ctx or {}
    mesh, states = ctx.get("mesh"), ctx.get("states")
    if polar.method != "rans" or mesh is None or states is None or len(states) != len(polar.alpha):
        raise ValueError("Для y⁺ нужен расчёт RANS с сохранённой рабочей сеткой и полями течения.")
    state = states[index]
    if state is None:
        return []
    state = np.asarray(state)
    if state.ndim != 2 or state.shape[0] != mesh.n_cells or state.shape[1] not in (5, 6, 7):
        raise ValueError("Поле RANS несовместимо с рабочей сеткой.")

    mach = ctx.get("mach", polar.mach)
    re = ctx.get("re", polar.re)
    chord = ctx.get("chord", polar.chord_ref)
    if not np.isfinite([mach, re, chord]).all() or min(mach, re, chord) <= 0:
        raise ValueError("Для y⁺ нужны положительные M, Re и опорная хорда.")
    wall = np.flatnonzero(mesh.face_tag == 1)
    cell = mesh.face_cells[wall, 0]
    body = mesh.face_body[wall]
    if not len(wall) or np.any(body < 0) or np.any((cell < 0) | (cell >= mesh.n_cells)):
        raise ValueError("В сетке отсутствуют корректные грани стенки.")
    center, normal = mesh.face_center[wall], mesh.face_normal[wall]
    # У одной угловой ячейки может быть несколько стенок. Для каждой нужна
    # своя проекция на нормаль, как в RansSolver._setup и _forces_primitive.
    dn = np.einsum("ij,ij->i", center - mesh.centroid[cell], normal)
    if not np.isfinite(dn).all() or np.any(dn <= 0):
        raise ValueError("Проверьте нормали и расстояния до стенок в сохранённой сетке.")
    dn = np.maximum(dn, 1e-14)
    Q = np.asarray(state[cell, :4], float)
    rho = Q[:, 0]
    if not np.isfinite(Q).all() or np.any(rho <= 0):
        raise ValueError("Некорректное поле плотности, импульса или энергии у стенки.")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        T = GAM * _step_pressure(Q) / rho
        mu = (mach * chord / re) * T**1.5 * (1 + SUTH) / (T + SUTH)
        ut = -(Q[:, 1] / rho) * normal[:, 1] + (Q[:, 2] / rho) * normal[:, 0]
        tau = mu * ut / dn
        yplus = dn * np.sqrt(rho * np.abs(tau)) / mu
    if not np.isfinite(yplus).all():
        raise ValueError("Невозможно определить y⁺. Проверьте температуру и вязкость у стенки.")

    rows = []
    for b in np.unique(body):
        ids = np.flatnonzero(body == b)
        i = ids[np.argmax(yplus[ids])]
        median, p95 = np.percentile(yplus[ids], [50, 95])
        rows.append(dict(body=int(b), count=len(ids), median=float(median), p95=float(p95),
                         max=float(yplus[i]), x=float(center[i, 0]), y=float(center[i, 1])))
    return rows
