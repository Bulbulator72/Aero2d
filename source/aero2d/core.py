"""Сценарии расчёта для интерфейса: профиль → поляра (панели, панели +
пограничный слой, Эйлер)."""
from __future__ import annotations

import csv
import copy
from dataclasses import asdict, dataclass, field

import numpy as np

from .geometry import Airfoil, naca4, load_airfoil
from .panel import PanelSolver, close_trailing_edge, critical_cp

# Сетки для уравнений Эйлера: (точек на сторону профиля, узлов по нормали, первый шаг)
GRIDS = {
    "грубая (быстро)": (65, 49, 2e-3),
    "средняя": (97, 65, 1.5e-3),
    "мелкая (медленно)": (129, 97, 1e-3),
}


@dataclass
class Polar:
    label: str
    method: str
    mach: float
    alpha: np.ndarray
    cl: np.ndarray
    cd: np.ndarray            # NaN для панелей (невязкий расчёт без сопротивления)
    cm: np.ndarray
    ok: np.ndarray            # сошлось / в пределах применимости
    cp_x: list = field(default_factory=list)
    cp: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    re: float = float("nan")
    cdf: np.ndarray | None = None          # сопротивление трения (вязкий расчёт)
    xtr_u: np.ndarray | None = None        # точки перехода
    xtr_l: np.ndarray | None = None
    bl: list = field(default_factory=list)  # распределения пограничного слоя по углам
    cp_inv: list = field(default_factory=list)
    field_ctx: dict | None = None          # данные для расчёта поля течения (field.py)
    ch: np.ndarray | None = None           # шарнирный момент руля (controls.py)
    chord_ref: float = 1.0                 # опорная хорда: Cl = L′/(q∞·c), Cm = M′/(q∞·c²); Re — по ней
    xref: tuple = (0.25, 0.0)              # точка приведения момента
    elem: list | None = None               # по углам: [(Cl, Cd) каждого элемента] (механизация)
    hinge_moments: tuple | None = None     # ось, хорда органа и Ch по углам


def _hinge_key(hinge):
    return (hinge['name'], hinge['body'], tuple(hinge['axis']), hinge['chord'],
            None if hinge.get('direction') is None else tuple(hinge['direction']))


def hinge_signature(ctx_or_specs=None):
    """Detect changes of the axes or loaded bodies when reusing a polar."""
    specs = ctx_or_specs
    if isinstance(specs, dict):
        specs = (specs.get('solver_opts', specs) or {}).get('hinges')
    return tuple(_hinge_key(spec) for spec in (specs or ()))


def _hinge_specs(specs, element_count, *, whole_element=False):
    out = []
    for spec in specs or ():
        try:
            name, body = str(spec['name']).strip(), spec['body']
            axis, chord = np.asarray(spec['axis'], float), float(spec['chord'])
            direction = spec.get('direction')
            if (not name or not isinstance(body, (int, np.integer)) or not 0 <= body < element_count
                    or axis.shape != (2,) or not np.isfinite(axis).all()
                    or not np.isfinite(chord) or chord <= 0):
                raise ValueError
            if direction is not None:
                direction = np.asarray(direction, float)
                if (whole_element or direction.shape != (2,) or not np.isfinite(direction).all()
                        or not np.any(direction)):
                    raise ValueError
                direction = tuple(map(float, direction))
        except (ValueError, KeyError, TypeError, OverflowError):
            raise ValueError('Проверьте номер элемента, координаты оси и положительную хорду органа управления.') from None
        out.append(dict(name=name, body=int(body), axis=tuple(map(float, axis)), chord=chord, direction=direction))
    if len(set(hinge_signature(out))) != len(out):
        raise ValueError('Одна и та же ось шарнира задана дважды.')
    return tuple(out)


def control_hinges(control):
    """Axis and downstream half-plane of a built-in sealed control surface."""
    if not control:
        return ()
    angle = np.radians(control['deflection'])
    return (dict(name='Руль', body=0, axis=tuple(map(float, control['hinge'])),
                 chord=1. - control['x_hinge'], direction=(float(np.cos(angle)), float(-np.sin(angle)))),)


def _legacy_hinge_series(control, ch):
    return tuple(dict(spec, ch=ch) for spec in control_hinges(control)) or None


_HINGE_ARRAYS = ('ch', 'ch_pressure', 'ch_friction')


def _hinge_series(specs, rows, *, pressure=None, friction=None):
    if not specs:
        return None
    values = {key: np.asarray(table, float).reshape(-1, len(specs))
              for key, table in zip(_HINGE_ARRAYS, (rows, pressure, friction)) if table is not None}
    return tuple(dict(spec, **{key: table[:, i].copy() for key, table in values.items()})
                 for i, spec in enumerate(specs))


def _hinge_notes(specs, loads):
    if not specs:
        return []
    return [f'Шарнирные моменты вычислены по нагрузке на контур ({loads}). '
            'Ch = M′ш/(q∞·c_орг²). Положительный Ch соответствует вращению по часовой стрелке '
            'в плоскости профиля (x к задней кромке, y вверх). Координаты оси и хорда указаны в единицах геометрии.']


def _element_hinge(spec, element):
    """Clockwise moment of linear panel pressure and the optional wall shear."""
    from .panel import panel_geometry

    x, y, cp = (np.asarray(element[k]) for k in ('x', 'y', 'cp'))
    xh, yh = spec['axis']
    length, _, _, nx, ny = panel_geometry(x, y)
    a = (x[:-1] - xh) * ny - (y[:-1] - yh) * nx
    b = (x[1:] - xh) * ny - (y[1:] - yh) * nx
    moment = np.sum(length * ((2*a + b)*cp[:-1] + (a + 2*b)*cp[1:]) / 6.)
    if 'wall_shear_load' in element:
        fx, fy, cm, xr, yr = element['wall_shear_load']
        moment += cm + (xh - xr)*fy - (yh - yr)*fx
    return float(moment / spec['chord']**2)


def coef_note(p: "Polar") -> str:
    """Определение коэффициентов (одна строка для «Примечаний»)."""
    return (f"Коэффициенты — двумерные, на единицу размаха (опорная площадь S = c·1): Cl = L′/(q∞·c), "
            f"Cd = D′/(q∞·c), Cm = M′/(q∞·c²) относительно точки ({p.xref[0]:.4g}; {p.xref[1]:.4g}), "
            f"Cm > 0 — на кабрирование; c = {p.chord_ref:.4g} (в единицах координат профиля), по ней же "
            f"число Рейнольдса. Размерные силы — «Таблица» → «Размерные силы…».")


def dimensional_forces(p: "Polar", rho: float, v: float, c_m: float, b_m: float = 1.0) -> dict:
    """Размерные силы по коэффициентам поляры: q = ρV²/2, L = Cl·q·c·b (Н), D = Cd·q·c·b,
    M = Cm·q·c²·b (Н·м); на единицу размаха — те же при b = 1 м. c_m — опорная хорда в метрах."""
    q = 0.5 * rho * v ** 2
    s_ = c_m * b_m
    a = np.radians(np.asarray(p.alpha, float))
    L, D = np.asarray(p.cl) * q * s_, np.asarray(p.cd) * q * s_
    out = dict(q=q, S=s_, L=L, D=D, M=np.asarray(p.cm) * q * s_ * c_m,
               X=D * np.cos(a) - L * np.sin(a), Y=L * np.cos(a) + D * np.sin(a))
    if p.elem is not None:
        out["elem_L"] = [None if e is None else [c[0] * q * s_ for c in e] for e in p.elem]
        out["elem_D"] = [None if e is None else [c[1] * q * s_ for c in e] for e in p.elem]
    if p.hinge_moments:
        out['hinge_M'] = [dict(name=series['name'], M=np.asarray(series['ch']) * q * b_m
                              * (c_m * series['chord'] / p.chord_ref)**2)
                         for series in p.hinge_moments]
    return out


def make_airfoil(source: str, value: str, n_side: int = 100, smooth: bool = False,
                 keep_te: bool = False) -> Airfoil:
    """source = 'naca' (value — 4 цифры) или 'file' (value — путь). smooth —
    сгладить контур (для измеренных координат). keep_te — не замыкать тупую заднюю
    кромку (торец сохраняется: для сетки RANS; панельный и вязкий методы считают с
    замкнутой кромкой, как XFOIL)."""
    if source == "lib":
        af = load_airfoil(value, n_side, te_merge=1e-5 if keep_te else 2e-3)
        return af if keep_te else close_trailing_edge(af)
    if source == "naca" and "-" in value:
        from .geometry import naca_sym
        try:
            return naca_sym(value, n_side)
        except (ValueError, IndexError):
            raise ValueError("Симметричный профиль оперения: «0012-64» (модифицированный 4-значный: "
                             "толщина, индекс носка, положение наибольшей толщины) или «16-012»") from None
    if source == "naca":
        code = value.strip().upper().replace("NACA", "").strip()
        if len(code) != 4 or not code.isdigit():
            raise ValueError("Код NACA должен состоять из 4 цифр, например 2412")
        if int(code[2:]) == 0:
            raise ValueError("Толщина профиля не может быть нулевой")
        return naca4(code, n_side)
    af = load_airfoil(value, n_side, smooth=smooth, te_merge=1e-5 if keep_te else 2e-3)
    return af if keep_te else close_trailing_edge(af)


def library():
    """Встроенный набор профилей (симметричные 6-й серии для оперения и др.):
    список (название, путь)."""
    import glob
    import os
    out = []
    for f in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "data", "airfoils", "*.dat"))):
        with open(f, encoding="utf-8", errors="replace") as fh:
            name = fh.readline().strip().replace(" AIRFOIL", "").replace("NASA/LANGLEY ", "NACA ")
        out.append((name, f))
    return out


def alpha_range(a0: float, a1: float, da: float) -> np.ndarray:
    if da <= 0:
        raise ValueError("Шаг по углу атаки должен быть положительным")
    if a1 < a0:
        a0, a1 = a1, a0
    n = int(np.floor((a1 - a0) / da + 1e-9)) + 1
    if n > 200:
        raise ValueError("Слишком много углов атаки (больше 200)")
    return a0 + da * np.arange(n)


def _hinge(control, xs, ys, cps):
    from .controls import hinge_moment
    if not control:
        return None
    return np.array([hinge_moment(x, y, cp, control["hinge"], control["x_hinge"],
                                  control["deflection"], control.get("balance", 0.0))
                     for x, y, cp in zip(xs, ys, cps)])


def _gap_note(control):
    g = (control or {}).get("gap", 0.0)
    if not g:
        return []
    from .controls import gap_factors
    ka, kd = gap_factors(g)
    return [f"Щель у носка руля открыта: {g:g}c. Учтена эмпирической поправкой по продувкам NACA "
            f"(ARR L-301, NACA 0009, руль 0,30c, компенсация 0,20c_р): наклон cl(α) ×{ka:.3f}, "
            f"приращение cl от руля ×{kd:.3f}; ch пересчитан при той же связи ch(cl), что при "
            "герметичной щели (по опыту NACA она от щели почти не зависит). Для этого дополнительно "
            "посчитана поляра без отклонения руля. Cm не исправлен. Поправка проверена на щелях "
            "0,001–0,010c; для других профилей и рулей — оценка."]


def _control_note(control):
    if not control:
        return []
    return _gap_note(control) + [f"Руль: ось на x/c = {control['x_hinge']:g} (хорда руля {1 - control['x_hinge']:g}), "
            f"δ = {control['deflection']:g}°, осевая компенсация {100 * control.get('balance', 0):g} % "
            "хорды руля. Ch = M_ш/(q∞·c_р²), c_р — хорда руля за осью; Ch > 0 — момент отклоняет "
            "руль задней кромкой вниз. Расчёт выполнен с герметичной щелью"
            + (" (открытая — поправкой, см. выше)" if control.get("gap") else "") +
            ", давление в нише компенсации — равным давлению у кромок ниши (инженерная модель)."]


def run_panel(af: Airfoil, alphas, mach: float, control=None) -> Polar:
    if mach >= 1:
        raise ValueError("Панельный метод с поправкой Кармана–Цяня применим только при M < 1")
    s = PanelSolver(af)
    cl, cm, ok, xs, cps = [], [], [], [], []
    cpstar = critical_cp(mach)
    for a in alphas:
        r = s.solve(float(a), mach)
        cl.append(r.cl); cm.append(r.cm)
        ok.append(bool(np.min(r.cp) > cpstar))
        xs.append(r.x); cps.append(r.cp)
    ok = np.array(ok)
    notes = []
    if mach > 0 and not ok.all():
        bad = np.asarray(alphas)[~ok]
        notes.append(f"При α = {bad.min():g}…{bad.max():g}° на профиле есть сверхзвуковая зона "
                     f"(Cp < Cp* = {cpstar:.2f}): панели+КЦ там неприменимы, нужен Эйлер.")
    notes.append("Панельный метод невязкий: сопротивление и срыв не рассчитываются.")
    notes += _control_note(control)
    ys = [s.y for _ in alphas]
    cl, ch = np.array(cl), _hinge(control, xs, ys, cps)
    if control and control.get("gap") and control.get("base") is not None:
        from .controls import apply_gap
        sb = PanelSolver(control["base"])
        cl, ch = apply_gap(cl, ch, [sb.solve(float(a), mach).cl for a in alphas], control["gap"])
    return Polar(f"{af.name}, панели, M={mach:g}", "panel", mach, np.asarray(alphas, float),
                 cl, np.full(len(cl), np.nan), np.array(cm), ok, xs, cps, notes,
                 ch=ch, hinge_moments=_legacy_hinge_series(control, ch),
                 field_ctx=dict(method="panel", airfoil=af, mach=mach, alpha=np.asarray(alphas, float)))


def run_multi(elements, alphas, mach: float, name: str = "многоэлементный", chord=None, *, hinges=None) -> Polar:
    """Невязкий расчёт многоэлементного профиля (предкрылок, закрылки)."""
    from .multi import MultiPanelSolver
    if mach >= 1:
        raise ValueError("Панельный метод с поправкой Кармана–Цяня применим только при M < 1")
    hinges = _hinge_specs(hinges, len(elements), whole_element=True)
    ms = MultiPanelSolver(elements, chord=chord)
    cpstar = critical_cp(mach)
    cl, cm, ok, xs, cps, per = [], [], [], [], [], []
    hinge_rows = []
    for a in alphas:
        r = ms.solve(float(a), mach)
        cl.append(r.cl); cm.append(r.cm)
        ok.append(bool(min(np.min(e["cp"]) for e in r.elements) > cpstar))
        # элементы — через NaN, чтобы на графике Cp они рисовались раздельно
        xs.append(np.concatenate([np.append(e["x"], np.nan) for e in r.elements]))
        cps.append(np.concatenate([np.append(e["cp"], np.nan) for e in r.elements]))
        per.append([e["cl"] for e in r.elements])
        if hinges:
            hinge_rows.append([_element_hinge(spec, r.elements[spec['body']]) for spec in hinges])
    per = np.array(per)
    notes = [f"Многоэлементный профиль, {len(elements)} элемента(ов); опорная хорда {ms.chord:.3f} "
             "(для закрылка из профиля — хорда исходного профиля, для файла — габарит). Расчёт НЕВЯЗКИЙ: пограничные слои, следы элементов "
             "и отрыв на закрылке не учитываются, поэтому Cl завышен (обычно на 10–30 % при "
             "отклонённом закрылке), сопротивление не рассчитывается. Это оценка распределения "
             "нагрузки и влияния щели/угла; вязкий расчёт механизации — следующий этап.",
             "Cl по элементам при каждом α: " + "; ".join(
                 f"{a:g}°: " + ", ".join(f"{c:.3f}" for c in row) for a, row in zip(alphas, per))]
    if mach > 0 and not all(ok):
        notes.append("Есть точки со сверхзвуковой зоной (Cp < Cp*): поправка Кармана–Цяня там неточна.")
    notes += _hinge_notes(hinges, 'давление')
    return Polar(f"{name}, панели, M={mach:g}", "multi", mach, np.asarray(alphas, float), np.array(cl),
                 np.full(len(cl), np.nan), np.array(cm), np.array(ok), xs, cps, notes,
                 chord_ref=float(ms.chord), xref=tuple(float(v) for v in ms.xref),
                 elem=[[(float(c), np.nan) for c in row] for row in per],
                 hinge_moments=_hinge_series(hinges, hinge_rows),
                 field_ctx=dict(method="multi", elements=elements, mach=mach, chord=chord,
                                alpha=np.asarray(alphas, float)))


def run_euler(af: Airfoil, alphas, mach: float, grid: str = "грубая (быстро)",
              n_iter: int = 100, callback=None) -> Polar:
    """Все углы атаки считаются одним пакетом. callback(text, fraction) -> True для остановки."""
    import jax.numpy as jnp
    from .geometry import repanel
    from .grid import ogrid
    from .euler import EulerSolver
    from .implicit import ImplicitEuler

    if mach < 0.2:
        raise ValueError("Решатель Эйлера пока не работает при M < 0,2 (нет предобусловливания "
                         "для малых чисел Маха). Используйте панельный метод.")
    nside, nj, ds0 = GRIDS[grid]
    if callback:
        callback("Построение сетки…", 0.0)
    g = ogrid(repanel(af, nside), nj=nj, ds0=ds0, radius=40.0)
    solver = ImplicitEuler(EulerSolver(g, dtype=jnp.float32))
    alphas = np.asarray(alphas, float)

    def cb(it, n, logres, cl):
        if callback is None:
            return False
        worst = np.nanmax(logres) if np.any(np.isfinite(logres)) else 0.0
        return callback(f"Итерация {it}/{n}: невязка упала на {-worst:.1f} порядка "
                        f"(худший случай); первая итерация включает компиляцию", it / n)

    if callback:
        callback("Компиляция и первая итерация (может занять минуту)…", 0.0)
    r = solver.solve(np.full_like(alphas, mach), alphas, n_iter=n_iter, tol=1e-6,
                     verbose=False, callback=cb)
    xw = np.asarray(solver.b.m_np.xw)
    ok = np.asarray(r.converged, bool)
    notes = []
    if not ok.all():
        notes.append(f"Не сошлись: α = {', '.join(f'{a:g}' for a in alphas[~ok])}°. "
                     "Их значения ненадёжны (обычно трансзвук с сильными скачками или большие α). "
                     "Попробуйте более мелкую сетку или больше итераций.")
    notes.append("Эйлер невязкий: Cd — только волновое сопротивление (скачки уплотнения), "
                 "трения и срыва нет.")
    return Polar(f"{af.name}, Эйлер ({grid.split(' ')[0]}), M={mach:g}", "euler", mach, alphas,
                 r.cl, r.cd, r.cm, ok, [xw] * len(alphas), [c for c in r.cp], notes)


def run_viscous(af: Airfoil, alphas, mach: float, re: float, ncrit: float = 9.0,
                xtr=(1.0, 1.0), callback=None, control=None, workers=None) -> Polar:
    """Панели + интегральный пограничный слой (как XFOIL). callback(text, fraction)
    -> True для остановки. workers — число процессов (None — авто)."""
    return run_viscous_batch(af, alphas, mach, [re], ncrit, xtr, callback, control, workers)[0]


def _check_viscous(re_list, mach):
    for re in re_list:
        if not 1e3 <= re <= 1e9:
            raise ValueError("Число Рейнольдса должно быть в диапазоне 1e3…1e9")
    if mach >= 0.8:
        raise ValueError("Вязкий панельный метод применим при M < 0,8 (сжимаемость — поправкой "
                         "Кармана–Цяня); для трансзвука используйте Эйлер.")


def _run_parallel(kind, make_payload, alphas, re_list, workers, min_len, callback):
    """Общая часть: куски по α × числа Re → процессы; сборка результатов."""
    from .parallel import resolve_workers, split_alphas, run_tasks
    alphas = np.asarray(alphas, float)
    nw = resolve_workers(workers)
    per_re = max(1, nw // len(re_list))
    chunks = split_alphas(alphas, per_re, min_len)
    # механизация: каждый кусок считается вместе с «разгоном» — углами от ближайшего
    # к нулю до начала куска (их результаты отбрасываются). Холодный старт при
    # большом угле с выпущенным закрылком может идти десятки минут или не найтись,
    # а так у каждой точки тот же путь продолжения, что и в одном процессе, —
    # результат не зависит от числа ядер
    lead = [np.array([], int)] * len(chunks)
    if kind == "multi":
        order = list(np.argsort(alphas, kind="stable"))
        p0 = int(np.argmin(np.abs(alphas[order])))
        # плюс все углы у нуля (|α| ≤ max(2°, 2Δα)): опорная точка — первая сошедшаяся
        # в порядке |α|, и если при α ≈ 0 холодный старт не находит решения, ею
        # становится соседний угол (часто отрицательный), как в одном процессе
        da = float(np.min(np.diff(np.sort(alphas)))) if len(alphas) > 1 else 1.0
        near = [i for i in order if abs(alphas[i]) <= max(2.0, 2.0 * da) + 1e-9]
        lead = []
        for idx in chunks:
            pos = sorted(order.index(i) for i in idx)
            if pos[-1] < p0:
                path = order[pos[-1] + 1:p0 + 1]
            elif pos[0] > p0:
                path = order[p0:pos[0]]
            else:
                path = []
            extra = [i for i in near if i not in set(idx) and i not in set(path)]
            lead.append(np.array(list(path) + extra, int))
    tasks = []
    for ir, re in enumerate(re_list):
        for ic, idx in enumerate(chunks):
            tasks.append((kind, make_payload(re, alphas[np.concatenate([idx, lead[ic]]).astype(int)]), (ir, ic)))
    total = len(alphas) * len(re_list)
    done = {"n": 0}

    def on_done(key, res):
        res = res[:len(chunks[key[1]])]
        done["n"] += len(res)
        nconv = sum(bool(r.converged) for r in res)
        if callback:
            return bool(callback(f"Готово {done['n']}/{total} точек ({min(nw, len(tasks))} процесс(ов) "
                                 f"из {nw}); в последнем куске сошлось {nconv}/{len(res)}",
                                 done["n"] / total))
        return False

    pts = {"n": 0}

    def on_point(key, alpha, ok):
        if not np.isclose(alphas[chunks[key[1]]], alpha).any():
            return False                                 # точка «разгона» — не считается
        pts["n"] += 1
        if callback:
            re_txt = f", Re = {re_list[key[0]]:.3g}" if len(re_list) > 1 else ""
            return bool(callback(f"Готово {pts['n']}/{total} точек: α = {alpha:g}°{re_txt} — "
                                 f"{'сошлось' if ok else 'не сошлось'}", 0.98 * pts["n"] / total))
        return False

    if callback:
        callback(f"Расчёт на {min(nw, len(tasks))} процессах (ядер для расчёта: {nw})…", 0.0)
    out = run_tasks(tasks, nw, on_done, on_point if callback else None)
    if len(out) < len(tasks):
        raise RuntimeError("Расчёт остановлен")
    results = []
    for ir in range(len(re_list)):
        res = [None] * len(alphas)
        for ic, idx in enumerate(chunks):
            for j, r in zip(idx, out[(ir, ic)]):
                res[j] = r
        results.append(res)
    return alphas, results, min(nw, len(tasks))


def run_viscous_batch(af: Airfoil, alphas, mach: float, re_list, ncrit: float = 9.0,
                      xtr=(1.0, 1.0), callback=None, control=None, workers=None):
    """Поляры для нескольких Re сразу, параллельно на ядрах процессора."""
    re_list = [float(r) for r in np.atleast_1d(re_list)]
    _check_viscous(re_list, mach)
    alphas, results, nproc = _run_parallel(
        "single", lambda re, al: (af, re, al, ncrit, mach, tuple(xtr)), alphas, re_list, workers, 4, callback)
    bases = [None] * len(re_list)
    if control and control.get("gap") and control.get("base") is not None:
        base = control["base"]
        if callback:
            callback("Открытая щель: поляра без отклонения руля…", 0.0)
        _, rb, _ = _run_parallel("single", lambda re, al: (base, re, al, ncrit, mach, tuple(xtr)),
                                 alphas, re_list, workers, 4, callback)
        bases = [np.array([r.cl if r.converged else np.nan for r in res]) for res in rb]
    return [_viscous_polar(af, alphas, res, mach, re, ncrit, xtr, control, nproc, cb)
            for re, res, cb in zip(re_list, results, bases)]


def _viscous_polar(af, alphas, res, mach, re, ncrit, xtr, control, nproc, cl_base=None):
    ok = np.array([r.converged for r in res])
    cpstar = critical_cp(mach)
    sup = np.array([np.min(r.cp) < cpstar for r in res]) if mach > 0 else np.zeros(len(res), bool)
    notes = []
    if not ok.all():
        notes.append(f"Не сошлись: α = {', '.join(f'{a:g}' for a in alphas[~ok])}°. Обычно это "
                     "срыв (вязко-невязкий метод его описывает только до начала) или сильные "
                     "отрывные пузыри при малых Re. Если не сходятся и умеренные углы, а "
                     "координаты измеренные или оцифрованные, — включите «сгладить контур»: "
                     "шум координат у передней кромки делает расчёт слоя неустойчивым.")
    if sup.any():
        notes.append(f"При α = {', '.join(f'{a:g}' for a in alphas[sup])}° на профиле есть "
                     "сверхзвуковая зона: поправка Кармана–Цяня там неточна.")
    notes.append(f"Re = {re:.3g}, Ñкрит = {ncrit:g}. Ñкрит задаёт возмущённость потока: 9 — "
                 "обычная труба, 10–11 — малотурбулентная труба или спокойная атмосфера (при "
                 "сверке с продувками UIUC и NASA LTPT сопротивление при Re 1e5–3e5 ближе всего "
                 "при 10–11), 4–7 — турбулентный поток. Cd — по Сквайру–Янгу в конце следа, "
                 "Cdf — трение. Срыв на больших углах описывается приближённо.")
    notes.append(f"Считалось параллельно: {nproc} процесс(ов); поляра разбита на куски по α, "
                 "внутри куска — продолжение от соседней точки.")
    notes += _control_note(control)
    label = f"{af.name}, вязкий, Re={re:.3g}, M={mach:g}"
    cl = np.array([r.cl for r in res])
    ch = _hinge(control, [r.x for r in res], [r.y for r in res], [r.cp for r in res])
    if cl_base is not None:
        from .controls import apply_gap
        cl, ch = apply_gap(cl, ch, cl_base, control["gap"])
        ok = ok & np.isfinite(cl)
        label += f", щель {control['gap']:g}c"
    return Polar(label, "viscous", mach, alphas, cl,
                 np.array([r.cd for r in res]), np.array([r.cm for r in res]), ok & ~sup,
                 [r.x for r in res], [r.cp for r in res], notes, re=re,
                 cdf=np.array([r.cdf for r in res]),
                 xtr_u=np.array([r.xtr_u for r in res]), xtr_l=np.array([r.xtr_l for r in res]),
                 bl=[r.side for r in res], cp_inv=[r.cp_inv for r in res],
                 ch=ch, hinge_moments=_legacy_hinge_series(control, ch),
                 field_ctx=dict(method="viscous", airfoil=af, re=re, ncrit=ncrit, mach=mach, xtr=xtr,
                                alpha=alphas, states=[r.state for r in res],
                                n_panels=[getattr(r, "n_panels", 160) for r in res]))


def run_multi_viscous(elements, alphas, mach: float, re: float, ncrit: float = 9.0, xtr=(1.0, 1.0),
                      callback=None, name: str = "многоэлементный", chord=None, workers=None, *, hinges=None) -> Polar:
    """Вязкий расчёт многоэлементного профиля (mviscous.py). Принудительный
    переход xtr (доля хорды по x) задаётся для основного (самого длинного)
    элемента; верх закрылков — турбулентный от носка (mviscous.default_transition)."""
    return run_multi_viscous_batch(elements, alphas, mach, [re], ncrit, xtr, callback, name, chord, workers,
                                   hinges=hinges)[0]


def run_multi_viscous_batch(elements, alphas, mach: float, re_list, ncrit: float = 9.0, xtr=(1.0, 1.0),
                            callback=None, name: str = "многоэлементный", chord=None, workers=None, *, hinges=None):
    from .mviscous import default_transition
    re_list = [float(r) for r in np.atleast_1d(re_list)]
    for re in re_list:
        if not 1e4 <= re <= 1e9:
            raise ValueError("Число Рейнольдса должно быть в диапазоне 1e4…1e9")
    if mach >= 0.6:
        raise ValueError("Вязкий расчёт механизации — при M < 0,6")
    hinges = _hinge_specs(hinges, len(elements), whole_element=True)
    chords = [float(np.max(e.x) - np.min(e.x)) for e in elements]
    imain = int(np.argmax(chords))
    xt = default_transition(elements, xtr)
    npn = [max(80, int(round(180 * c / max(chords) / 20)) * 20) for c in chords]
    if not chord:
        chord = float(max(np.max(e.x) for e in elements) - min(np.min(e.x) for e in elements))
    xref = (float(min(np.min(e.x) for e in elements)) + 0.25 * chord, 0.)
    # холодный старт механизации дорогой (1–6 мин) — куски по α не короче 3 точек
    alphas, results, nproc = _run_parallel(
        "multi", lambda re, al: (elements, re, al, ncrit, mach, xt, chord, npn), alphas, re_list, workers, 3,
        callback)
    out = []
    for re, res in zip(re_list, results):
        ok = np.array([r.converged for r in res])
        notes = [f"Вязкий расчёт механизации: {len(elements)} элемента(ов), у каждого свой пограничный "
                 f"слой и след. Re = {re:.3g}, Ñкрит = {ncrit:g}; принудительный переход xtr — на основном "
                 "элементе, верх закрылков — турбулентный от носка. След переднего элемента идёт над "
                 "закрылком отдельным слоем (слияние со слоем закрылка не моделируется). Сверка с "
                 "продувками GA(W)-1 + закрылок Фаулера 29 % (NASA CR-2443) — в README. Срыв закрылка "
                 "и Cl_max — приближённо.",
                 f"Считалось параллельно: {nproc} процесс(ов)."]
        if not ok.all():
            notes.append(f"Не сошлись: α = {', '.join(f'{a:g}' for a in alphas[~ok])}°.")
        notes.append("Cl по элементам: " + "; ".join(
            f"{r.alpha:g}°: " + ", ".join(f"{e['cl']:.3f}" for e in r.elements) for r in res))
        xs = [np.concatenate([np.append(e["x"], np.nan) for e in r.elements]) for r in res]
        cps = [np.concatenate([np.append(e["cp"], np.nan) for e in r.elements]) for r in res]
        cpi = [np.concatenate([np.append(e["cp_inv"], np.nan) for e in r.elements]) for r in res]
        hinge_rows = [[_element_hinge(spec, r.elements[spec['body']]) for spec in hinges] for r in res]
        notes += _hinge_notes(hinges, 'давление и трение')
        out.append(Polar(f"{name}, вязкий, Re={re:.3g}, M={mach:g}", "multi_viscous", mach, alphas,
                         np.array([r.cl for r in res]), np.array([r.cd for r in res]),
                         np.array([r.cm for r in res]), ok, xs, cps, notes, re=re,
                         cdf=np.array([r.cdf for r in res]),
                         xtr_u=np.array([r.elements[imain]["xtr_u"] for r in res]),
                         xtr_l=np.array([r.elements[imain]["xtr_l"] for r in res]),
                         bl=[r.elements[imain]["side"] for r in res], cp_inv=cpi,
                         chord_ref=float(chord),
                         xref=xref, hinge_moments=_hinge_series(hinges, hinge_rows),
                         elem=[[(float(e["cl"]), float(e.get("cd", np.nan))) for e in r.elements] for r in res],
                         field_ctx=dict(method="multi_viscous", elements=elements, mach=mach, chord=chord,
                                        alpha=alphas, re=re, ncrit=ncrit, xtr=xt, n_panels=npn,
                                        states=[r.state for r in res])))
    return out


SST_INLET_KEYS = ("sst_tu_percent", "sst_viscosity_ratio", "sst_sustaining")


def sst_inlet_signature(options_or_ctx=None):
    """Physical inlet identity for polar reuse; absent keys mean accepted defaults."""
    raw = options_or_ctx or {}
    options = raw.get("solver_opts", raw)
    tu, ratio = options.get("sst_tu_percent"), options.get("sst_viscosity_ratio")
    sustaining = options.get("sst_sustaining", True)
    if (tu is None) != (ratio is None):
        raise ValueError("Для SST нужны оба значения: Tu, % и μt/μ")
    if tu is not None:
        from .sst_inlet import sst_inlet_coefficients
        sst_inlet_coefficients(tu, ratio, 1.0)   # validate without a mesh or dimensional scales
        return float(tu), float(ratio), bool(sustaining), None, None
    return None, None, bool(sustaining), float(options.get("sst_k_inf_rel", 1e-6)), float(options.get("sst_omega_inf_rel", 5.0))


def sst_resume_options(ctx, overrides=None):
    """Continue the selected polar's physical inlet, preserving numerical overrides."""
    saved = copy.deepcopy(ctx.get("solver_opts", {}))
    result = copy.deepcopy(saved)
    result.update(copy.deepcopy(overrides or {}))
    model = ctx.get("turb_model", saved.get("turb_model", "sa"))
    result["turb_model"] = model
    if model == "sst":
        result["sst_prod"] = saved.get("sst_prod", ctx.get("sst_prod") or "V")
        for key, default in zip(SST_INLET_KEYS, (None, None, True)):
            result[key] = saved.get(key, default)
        for key in ("sst_k_inf_rel", "sst_omega_inf_rel"):
            result.pop(key, None)
            if key in saved:
                result[key] = saved[key]
    else:
        for key in SST_INLET_KEYS:
            result.pop(key, None)
    return result


def sst_inlet_description(options, reynolds):
    """Resolved dimensionless quantities, also written into saved sessions."""
    tu, ratio, sustaining, k_relative, omega_relative = sst_inlet_signature(options)
    explicit = tu is not None
    if explicit:
        from .sst_inlet import sst_inlet_coefficients
        k_relative, omega_relative = sst_inlet_coefficients(tu, ratio, reynolds)
    else:
        tu = 100.0 * np.sqrt(2.0 * k_relative / 3.0)
        ratio = k_relative * reynolds / omega_relative
    return dict(explicit=explicit, tu_percent=float(tu), viscosity_ratio=float(ratio),
                k_relative=float(k_relative), omega_relative=float(omega_relative),
                sustaining=sustaining, production=str((options or {}).get("sst_prod", "V")).upper())


def run_rans(af, alphas, mach: float, re: float, callback=None, max_iter: int = 250,
             name: str | None = None, chord=None, mesh=None, mesh_opts=None, conv=None,
             control=None, workers: int = 1, init=None, rref=None, solver_opts=None,
             coarse_start="auto", seeds=None, *, hinges=None, checkpoint=None, refine_hook=None) -> Polar:
    """RANS (Навье–Стокс + Спаларт–Аллмарас, полностью турбулентный) для профиля
    или механизации (список элементов). Медленно, но описывает отрыв и слияние
    следов в щелях — для Cl_max механизации. callback(text, fraction) -> True для остановки.
    mesh — готовая сетка (иначе строится по mesh_opts: rans_mesh.MeshOptions);
    conv — rans.Convergence; control — rans.RansControl (монитор итераций, «следующий угол»).
    checkpoint(Polar) получает сохранённое поле и данные одного угла на рабочей сетке."""
    needs_coarse = ((coarse_start is True or (coarse_start == "auto" and mesh is not None
                                             and mesh.n_cells > 20000)) and not init and not seeds)
    if mesh is None or needs_coarse:
        try:
            import gmsh  # noqa: F401
        except (ImportError, OSError) as e:
            raise ValueError("Для построения сетки RANS нужен gmsh. В офлайн-комплекте он устанавливается "
                             f"через 2_install_WINDOWS_cpu.bat. Ошибка загрузки gmsh — {e}") from None
    from .rans import Convergence, _keep_state, mesh_for, rans_polar
    elements = af if isinstance(af, list) else [af]
    solver_opts = dict(solver_opts or {})
    criteria = conv if conv is not None else solver_opts.get("conv", Convergence())
    conv_snapshot = asdict(criteria) if isinstance(criteria, Convergence) else None
    stored = solver_opts.pop('hinges', ())
    hinges = _hinge_specs(stored if hinges is None else hinges, len(elements))
    if hinges:
        solver_opts['hinges'] = hinges
    if not 1e5 <= re <= 1e9:
        raise ValueError("RANS — при Re от 1e5 до 1e9 (модель полностью турбулентная)")
    if mach >= 0.9:
        raise ValueError("RANS — при M < 0,9")
    m_note = None
    if mach < 0.1:              # сжимаемый решатель: при M → 0 сходится медленно
        m_note = f"Задано M = {mach:g}; RANS считался при M = 0,1 (сжимаемость < 0,5 %)."
        mach = 0.1
    alphas = np.asarray(alphas, float)
    if not chord:
        chord = float(max(np.max(e.x) for e in elements) - min(np.min(e.x) for e in elements))
    from .rans import transition_mesh_options, viscous_transition_opts
    transition_recipe = {}
    if solver_opts.get("xtr_source") == "viscous":
        recipe = dict(xtr_source="viscous", ncrit=solver_opts.get("ncrit", 9.0),
                      xtr_forced=tuple(solver_opts.get("xtr_forced", (1.0, 1.0))))
        if solver_opts.get("tu") is not None:
            recipe["tu"] = solver_opts["tu"]
        transition_recipe["transition_recipe"] = recipe
        if callback:
            callback("Точки перехода — вязким методом…", 0.0)
    solver_opts = viscous_transition_opts(elements, alphas, re, mach, solver_opts)
    inlet = (sst_inlet_description(solver_opts, re)
             if (solver_opts or {}).get("turb_model") == "sst" else None)
    if mesh is None:
        if callback:
            callback("Построение сетки (gmsh)…", 0.0)
        mesh_opts = transition_mesh_options(mesh_opts, solver_opts, alphas, mach)
        mesh = mesh_for(elements, float(np.median(alphas)), re, chord, opts=mesh_opts)
    n = len(alphas)

    def cb(k, n_, it, rn, r):
        if callback is None:
            return False
        if r is not None:
            txt = f"α = {r.alpha:g}°: Cl = {r.cl:.3f}, {r.status}"
        else:
            txt = (f"Готово углов {k} из {n}; идёт итерация {it}/{max_iter}, невязка {rn:.2e} "
                   f"(первая итерация каждого процесса включает компиляцию)")
        return callback(txt, min(1.0, (k + (it / max_iter if r is None else 0)) / n))

    from scipy.spatial import cKDTree
    wall_trees = [cKDTree(np.column_stack([e.x, e.y])) for e in elements]
    saved_wall_data = {}

    def angle_history(result):
        if result is None:
            return None
        applied = result.history.get("run_options", {})
        cfl = {key: applied.get(key, solver_opts.get(key)) for key in RANS_CFL_OPTIONS
               if key in applied or key in solver_opts}
        stage = dict(attempt_offset=0, max_iter=applied.get("max_iter", max_iter), cfl_options=cfl)
        return dict(result.history, run_stages=[stage])

    def wall_data(index, r):
        """Эпюры и переход в порядке точек контура."""
        missing = float("nan")
        if r is None:
            return np.array([missing]), np.array([missing]), missing, missing
        if index in saved_wall_data:
            return saved_wall_data[index]
        xx, cc = [], []
        xtr_u = xtr_l = missing
        for e_i, (e, el, tree) in enumerate(zip(elements, r.elements, wall_trees)):
            _, j = tree.query(np.column_stack([el["x"], el["y"]]))
            o = np.argsort(j, kind="stable")
            xx.append(np.append(el["x"][o], missing))
            cc.append(np.append(el["cp"][o], missing))
            if e_i == 0 and el.get("gam") is not None:
                xtr_u, xtr_l = _rans_xtr(np.asarray(e.x), j[o], el["x"][o], el["gam"][o], chord)
        data = np.concatenate(xx), np.concatenate(cc), xtr_u, xtr_l
        if checkpoint is not None and not r.history.get("recovery"):
            saved_wall_data[index] = data
        return data

    def polar_from_results(indices, res):
        angles = alphas[indices]
        done = np.array([r is not None for r in res])
        nan = float("nan")
        cl = np.array([r.cl if r else nan for r in res])
        cd = np.array([r.cd if r else nan for r in res])
        cdf = np.array([r.cdf if r else nan for r in res])
        cm = np.array([r.cm if r else nan for r in res])
        ok = np.array([r is not None and _keep_state(r) for r in res])
        surface = [wall_data(i, r) for i, r in zip(indices, res)]
        xs_all = [data[0] for data in surface]
        cps_all = [data[1] for data in surface]
        xtr_u = np.asarray([data[2] for data in surface])
        xtr_l = np.asarray([data[3] for data in surface])
        tbl = (solver_opts or {}).get("lam_xtr_table")
        if tbl:                                  # переход по вязкому методу — точки заданы
            from .rans import lam_xtr_at
            for i_, a_ in enumerate(angles):
                if res[i_] is not None:
                    xtr_u[i_], xtr_l[i_] = lam_xtr_at(tbl, float(a_))
        tm = (solver_opts or {}).get("turb_model", "sa")
        if (solver_opts or {}).get("lam_xtr_table"):
            tr_txt = ("; ламинарно-турбулентный переход — по вязкому методу (eᴺ, как XFOIL) при каждом угле: "
                      "до точки перехода у стенки порождение турбулентной вязкости выключено (ламинарный слой, "
                      "как «laminar regions» в CFL3D и FUN3D). ")
        elif tm.endswith("aft"):
            tr_txt = (f"; ламинарно-турбулентный переход — модель AFT2017b (Coder, NASA: усиление волн "
                      f"Толмина–Шлихтинга ñ по огибающей eᴺ и перемежаемость γ), Ñкрит = "
                      f"{(solver_opts or {}).get('ncrit', 9):g}. ")
        else:
            tr_txt = "; пограничный слой турбулентный от носка (переход не моделируется). "
        if tm == "sst":
            if inlet["production"] == "V" and inlet["sustaining"]:
                tr_txt = ("; модель турбулентности k-ω SST (Menter, вариант NASA SST-V с поддерживающими членами)" + tr_txt)
            else:
                production = {"S": "по деформации", "V": "по завихренности", "KL": "Като–Лаундер"}.get(inlet["production"], inlet["production"])
                support = "с поддерживающими членами SST-sust" if inlet["sustaining"] else "без поддерживающих членов"
                tr_txt = f"; модель k-ω SST: порождение {production}, {support}" + tr_txt
        notes = [f"RANS: уравнения Навье–Стокса, осреднённые по Рейнольдсу, модель турбулентности "
                 f"Спаларта–Аллмараса" + (" с поправкой Спаларта–Шура на вращение и кривизну линий тока (SA-RC)"
                                          if tm == "sa-rc" else "") + tr_txt +
                 f"Сетка gmsh: {mesh.n_cells} ячеек. Re = {re:.3g}, M = {mach:g}.",
                 "Проверка: NACA 0012 (NASA TMR) и GA(W)-1 + закрылок Фаулера (CR-2443) — в README."]
        if solver_opts.get("initialization") == "potential":
            notes.append("Старт без готового поля: потенциальная инициализация скорости. "
                         "Досчёт продолжает сохранённое поле.")
        if m_note:
            notes.append(m_note)
        if inlet is not None and (inlet["explicit"] or not inlet["sustaining"]):
            notes.append(f"Набегающая турбулентность SST: Tu={inlet['tu_percent']:g} %, μt/μ={inlet['viscosity_ratio']:g} "
                         f"(отношение, не проценты); k∞/U∞²={inlet['k_relative']:.12g}, "
                         f"ω∞c/U∞={inlet['omega_relative']:.12g}. "
                         + ("Поддерживающие члены SST-sust включены." if inlet["sustaining"] else
                            "Поддерживающие члены выключены: параметры могут затухать между границей и профилем."))
        if not done.all():
            notes.append("Расчёт остановлен: часть углов не посчитана.")
        big = (coarse_start is True or (coarse_start == "auto" and mesh.n_cells > 20000)) and not init and not seeds
        if big:
            notes.append("Быстрый старт: первый угол сначала посчитан на грубой сетке, решение перенесено на рабочую.")
        if workers > 1 and n > 1 and not seeds:
            notes.append(f"Углы считались параллельно: до {min(workers, n)} процессов "
                         + ("(все углы сразу, от решения грубой сетки)." if big or init else
                            "(первый угол — отдельно, остальные куски стартуют от его решения)."))
        notes.append("Итог по углам: " + "; ".join(f"{r.alpha:g}° — {r.status}, {r.iterations} итер." for r in res if r))
        bad = done & ~ok
        if bad.any():
            notes.append(f"Не сошлись: α = {', '.join(f'{a:g}' for a in angles[bad])}° "
                         "(за Cl_max течение может быть нестационарным; ход невязок — вкладка «Невязки»).")
        if len(elements) > 1:
            notes.append("Cl по элементам: " + "; ".join(
                f"{r.alpha:g}°: " + ", ".join(f"{e['cl']:.3f}" for e in r.elements) for r in res if r))
        def hinge_rows(key):
            rows = [getattr(r, key, ()) for r in res]
            return [row if len(row) else [nan] * len(hinges) for row in rows]

        series = (_hinge_series(hinges, hinge_rows('hinge_moments'), pressure=hinge_rows('hinge_pressure'),
                                friction=hinge_rows('hinge_friction')) if hinges else None)
        notes += _hinge_notes(hinges, 'давление и трение')
        if any(spec['direction'] is not None for spec in hinges):
            notes.append('У руля в общем контуре учитывается поверхность за осью. '
                         'Щель и носок с компенсацией можно учесть раздельными физическими контурами.')
        nm = name or (elements[0].name if len(elements) == 1 else "многоэлементный")
        tname = {"sa": "SA", "sa-rc": "SA-RC", "sa-aft": "SA-AFT"}.get(tm, tm.upper())
        if tm == "sst":
            tname = {"V": "SST-V", "S": "SST(S)", "KL": "SST-KL"}.get(str((solver_opts or {}).get("sst_prod", "V")).upper(),
                                                                  "SST")
        if np.isfinite(xtr_u).any():
            notes.append("Переход (начало турбулентного слоя), x/c верх / низ: " + "; ".join(
                f"{a:g}° — {u:.3f} / {l_:.3f}" for a, u, l_ in zip(angles, xtr_u, xtr_l) if np.isfinite(u)))
        xs_ = np.concatenate([e.x for e in elements])
        xr_ = (float(xs_.min()) + 0.25 * chord, 0.0)
        elem = [None if r is None else [(float(e["cl"]), float(e["cd"])) for e in r.elements] for r in res]
        inlet_label = (f", Tu={inlet['tu_percent']:g}%, μt/μ={inlet['viscosity_ratio']:g}, "
                       + ("sust" if inlet['sustaining'] else "decay")) if inlet is not None and (inlet['explicit'] or not inlet['sustaining']) else ""
        return Polar(f"{nm}, RANS-{tname}, Re={re:.3g}, M={mach:g}" + inlet_label, "rans", mach, angles, cl, cd, cm, ok,
                     xs_all, cps_all, notes, re=re, cdf=cdf, chord_ref=float(chord), xref=xr_,
                     elem=(elem if len(elements) > 1 else None),
                     hinge_moments=series,
                     xtr_u=xtr_u if np.isfinite(xtr_u).any() else None,
                     xtr_l=xtr_l if np.isfinite(xtr_l).any() else None,
                     field_ctx=dict(method="rans", mesh=mesh, elements=elements, mach=mach, re=re, chord=chord,
                                    mesh_opts=copy.deepcopy(getattr(mesh, "mesh_opts", None)), conv=conv_snapshot,
                                    turb_model=tm, transition=bool((solver_opts or {}).get("lam_xtr_table")),
                                    sst_prod=str((solver_opts or {}).get("sst_prod", "V")).upper() if tm == "sst" else None,
                                    solver_opts=copy.deepcopy(solver_opts or {}), sst_inlet=inlet,
                                    alpha=angles, states=[r.state if r else None for r in res],
                                    history=[angle_history(r) for r in res],
                                    **transition_recipe))

    recovery = getattr(control, "snapshot", None)
    pending = set()

    def save_snapshot(i, result):
        point = polar_from_results([i], [result])
        point.label += f" · снимок α={result.alpha:g}° · итерация {result.iterations}"
        pending.add(i)
        recovery(result.alpha, point)

    def save_point(i, result):
        if i in pending:
            pending.remove(i)
            recovery(result.alpha, None)
        checkpoint(polar_from_results([i], [result]))

    delivery = {"checkpoint": save_point} if checkpoint is not None else {}
    if recovery is not None and checkpoint is not None and refine_hook is None:
        delivery["snapshot"] = save_snapshot
    if refine_hook is not None:
        delivery["refine_hook"] = refine_hook
    res, mesh = rans_polar(elements, alphas, re, mach=mach, chord=chord, callback=cb, max_iter=max_iter,
                           mesh=mesh, conv=conv, control=control, workers=workers, init=init, rref=rref,
                           solver_opts=solver_opts, mesh_opts=mesh_opts, coarse_start=coarse_start,
                           seeds=seeds, **delivery)
    return polar_from_results(np.arange(n), res)


def recompute_rans_hinges(p: Polar, hinges) -> Polar:
    """Integrate wall loads for new axes on saved RANS states without advancing the flow."""
    from .rans import RansSolver

    ctx = p.field_ctx or {}
    mesh, states = ctx.get('mesh'), ctx.get('states')
    if ctx.get('method') != 'rans' or mesh is None or states is None or len(states) != len(p.alpha):
        raise ValueError('Нужен расчёт RANS с сохранённой рабочей сеткой и полем течения.')
    if all(state is None for state in states):
        raise ValueError('В выбранном расчёте нет сохранённого поля ни для одного угла атаки.')
    elements = ctx.get('elements')
    if elements is None or len(elements) == 0:
        raise ValueError('В выбранном расчёте отсутствует геометрия элементов профиля.')
    specs = _hinge_specs(hinges, len(elements))
    if not specs:
        raise ValueError('Задайте хотя бы одну ось шарнира.')

    options = dict(ctx.get('solver_opts') or {})
    solver = RansSolver(mesh, ctx.get('mach', p.mach), ctx.get('re', p.re),
                        chord=ctx.get('chord', p.chord_ref), xref=p.xref,
                        structured_kernel=bool(options.get('structured_kernel')))
    solver.turb_model = ctx.get('turb_model', options.get('turb_model', 'sa'))
    solver.hinges = specs
    keys = ('hinge_moments', 'hinge_pressure', 'hinge_friction')
    rows = {key: np.full((len(states), len(specs)), np.nan) for key in keys}
    for i, (state, alpha) in enumerate(zip(states, p.alpha)):
        if state is None:
            continue
        state = np.asarray(state, float)
        if state.ndim != 2 or state.shape[0] != mesh.n_cells or state.shape[1] not in (5, 6, 7):
            raise ValueError(f'Сохранённое поле при α = {alpha:g}° несовместимо с рабочей сеткой RANS.')
        loads = solver.forces(state, float(alpha), include_hinges=True)
        for key in keys:
            rows[key][i] = loads[key]

    out = copy.copy(p)
    out.hinge_moments = _hinge_series(specs, rows['hinge_moments'], pressure=rows['hinge_pressure'],
                                      friction=rows['hinge_friction'])
    options['hinges'] = specs
    out.field_ctx = dict(ctx, solver_opts=options)
    note = 'Шарнирные моменты пересчитаны по сохранённому полю RANS (давление и трение).'
    out.notes = [n for n in p.notes if n != note] + [note]
    return out


def _rans_xtr(xc, jnode, x, gam, chord=1.0):
    """Точки перехода по признаку турбулентного слоя у стенки (ν̃/(κ u_τ y) > 0,5): на каждой
    поверхности (от передней кромки назад) — начало последнего турбулентного участка.
    Возвращает x/c верха и низа."""
    ile = int(np.argmin(xc))
    x0 = float(xc.min())
    out = []
    for side in (jnode <= ile, jnode > ile):            # обход контура: верх от з.к. к носку, затем низ
        xs, gs = x[side], gam[side]
        if len(xs) == 0:
            out.append(np.nan)
            continue
        o = np.argsort(xs)
        xs, gs = xs[o], gs[o]
        lam = np.where(gs < 0.5)[0]
        if len(lam) == 0:
            out.append(0.0)
        elif lam[-1] == len(xs) - 1:
            out.append(1.0)                                # ламинарный до задней кромки
        else:
            out.append((xs[lam[-1] + 1] - x0) / chord)
    return out[0], out[1]


def continue_rans(p: Polar, callback=None, max_iter: int = 300, conv=None, control=None, workers: int = 1,
                  only_bad: bool = True, solver_opts=None, *, checkpoint=None) -> Polar:
    """Досчитать поляру RANS: несошедшиеся (или все при only_bad=False) углы
    продолжаются каждый со своего решения на той же сетке; не посчитанные —
    от ближайшего посчитанного. checkpoint получает обновлённую поляру после
    каждой обработанной точки. Исходная поляра сохраняется."""
    ctx = p.field_ctx
    if not ctx or ctx.get("method") != "rans" or ctx.get("mesh") is None:
        raise ValueError("Для продолжения нужна поляра RANS с сохранённой рабочей сеткой")
    alphas = np.asarray(p.alpha, float)
    idx = [k for k in range(len(alphas)) if not (only_bad and p.ok[k])]
    if not idx:
        raise ValueError("Все углы этой поляры уже сошлись")
    init = {j: ctx["states"][k] for j, k in enumerate(idx) if ctx["states"][k] is not None}
    seeds = rans_seeds(p) if len(init) < len(idx) else None
    if conv is None and ctx.get("conv") is not None:
        from .rans import Convergence
        conv = Convergence(**ctx["conv"])
    rref = max([H.get("rref", 0.0) for H in ctx["history"] if H] or [0.0]) or None
    partial = p

    def report_point(point):
        nonlocal partial
        partial = _continued_polar(partial, point)
        checkpoint(partial)

    q = run_rans(ctx["elements"], alphas[idx], p.mach, p.re, callback, max_iter, chord=ctx["chord"],
                 mesh=ctx["mesh"], conv=conv, control=control, workers=workers, init=init, rref=rref,
                 coarse_start=False, seeds=seeds,
                 solver_opts=sst_resume_options(ctx, solver_opts),
                 hinges=ctx.get('solver_opts', {}).get('hinges', ()),
                 **({"checkpoint": report_point} if checkpoint is not None else {}))
    return _continued_polar(p, q)


def _continued_polar(p, q):
    """Сохранить прежние точки и добавить поля и историю обработанных углов."""
    completed = np.flatnonzero(_complete_angle_mask(q))
    if len(completed):
        update = take_angles(q, completed)
        previous = dict(zip(p.alpha, p.field_ctx["history"]))
        update.field_ctx["history"] = [
            _append_rans_history(previous.get(a), H)
            for a, H in zip(update.alpha, update.field_ctx["history"])
        ]
        merged = _join_angle_rows(p, update)
        rows = {a: i for i, a in enumerate(merged.alpha)}
        out = take_angles(merged, [rows[a] for a in p.alpha])
        for key in ("conv", "solver_opts", "sst_inlet"):
            if key in q.field_ctx:
                out.field_ctx[key] = q.field_ctx[key]
    else:
        out = take_angles(p, range(len(p.alpha)))
    out.label = p.label if p.label.endswith("(досчитано)") else p.label + " (досчитано)"
    angles = ", ".join(f"{a:g}" for a in q.alpha[completed])
    resumed = (f"Расчёт на сохранённой сетке продолжен для α = {angles}°."
               if angles else "Расчёт остановлен до получения нового поля.")
    out.notes = list(p.notes) + [resumed] + \
        [n for n in q.notes if n.startswith("Итог") or n.startswith("Не сошлись")]
    return out


def _append_rans_history(previous, current):
    if current is None or previous is None or not len(previous.get("it", ())):
        return current if current is not None else previous
    previous_events = list(previous.get("events", ()))
    offset = max(int(previous["it"][-1]), max((int(e[0]) for e in previous_events), default=0))
    history = dict(current)
    for key in ("it", "res", "rn", "cl", "cd", "cfl", "accepted_it"):
        if key in previous and key in current:
            numbers = np.asarray(current[key])
            if key in ("it", "accepted_it"):
                numbers = numbers + offset
            history[key] = np.concatenate((previous[key], numbers))
        elif key == "accepted_it" and (key in previous or key in current):
            history[key] = np.concatenate((np.asarray(previous.get(key, ()), dtype=int),
                                           np.asarray(current.get(key, ()), dtype=int) + offset))
    history["rref"] = max(previous.get("rref", 0.0), current.get("rref", 0.0))
    history["events"] = previous_events + [(e[0] + offset,) + tuple(e[1:]) for e in current.get("events", ())]
    if "run_stages" in previous or "run_stages" in current:
        history["run_stages"] = list(previous.get("run_stages", ())) + [
            dict(stage, attempt_offset=int(stage.get("attempt_offset", 0)) + offset)
            for stage in current.get("run_stages", ())
        ]
    return history


RANS_CFL_OPTIONS = ("cfl_mode", "cfl_start", "cfl_limit", "cfl_growth", "cfl_formula", "cfl_turb")


def rans_extension_angles(p, alphas, *, include_incomplete=False):
    """Запрошенные углы, которых ещё нет среди готовых для этой операции."""
    angles = np.asarray(alphas, float)
    if angles.ndim != 1 or len(angles) > 200 or not np.all(np.isfinite(angles)) or np.any(abs(angles) > 90):
        raise ValueError("Задайте до 200 конечных углов в диапазоне от −90° до 90°.")
    if not len(angles):
        return angles
    angles = np.sort(angles)
    angles = angles[np.r_[True, np.diff(angles) > 1e-9]]
    previous = np.asarray(p.alpha, float)
    if include_incomplete:
        previous = previous[np.asarray(p.ok, bool)]
    return angles[~np.any(np.abs(angles[:, None] - previous[None, :]) <= 1e-9, axis=1)]


def extend_rans(p: Polar, alphas, callback=None, max_iter: int = 300, control=None, *,
                cfl_options=None, checkpoint=None, include_incomplete=False) -> Polar:
    """Добавить углы на сохранённой сетке, сохранив физические условия поляры."""
    ctx = p.field_ctx or {}
    mesh, elements = ctx.get("mesh"), ctx.get("elements")
    if p.method != "rans" or ctx.get("method") != "rans" or mesh is None or not elements:
        raise ValueError("Выберите расчёт RANS с сохранённой геометрией и рабочей сеткой.")
    if max_iter < 1:
        raise ValueError("Число итераций на угол должно быть положительным.")
    angles = rans_extension_angles(p, alphas, include_incomplete=include_incomplete)
    if not len(angles):
        raise ValueError("Все заданные углы уже есть в расчёте.")
    cfl_options = dict(cfl_options or {})
    if cfl_options.keys() - set(RANS_CFL_OPTIONS):
        raise ValueError("При добавлении углов можно изменить только настройки CFL.")

    chord = float(ctx.get("chord", p.chord_ref))
    mach, re = float(ctx.get("mach", p.mach)), float(ctx.get("re", p.re))
    saved = sst_resume_options(ctx, cfl_options)
    recipe = ctx.get("transition_recipe")
    if recipe:
        from .rans import viscous_transition_opts
        if callback and callback("Точки перехода для новых углов…", 0.0):
            return p
        saved.update(recipe)
        previous = saved.pop("lam_xtr_table", None) or {}
        additional = viscous_transition_opts(elements, angles, re, mach, saved).get("lam_xtr_table") or {}
        saved["lam_xtr_table"] = dict(previous | additional) or None

    criterion = ctx.get("conv")
    if criterion is not None:
        from .rans import Convergence
        criterion = Convergence(**criterion)
    init = {}
    states = ctx.get("states")
    if include_incomplete and states is not None:
        for i, angle in enumerate(angles):
            match = np.flatnonzero(np.abs(p.alpha - angle) <= 1e-9)
            if len(match):
                state = states[int(match[0])]
                if state is not None:
                    init[i] = state

    def combined(old, more):
        if include_incomplete and more.field_ctx is not None:
            histories = list(more.field_ctx.get("history") or [None] * len(more.alpha))
            previous = p.field_ctx.get("history") or [None] * len(p.alpha)
            for i, angle in enumerate(more.alpha):
                match = np.flatnonzero(np.abs(p.alpha - angle) <= 1e-9)
                if len(match):
                    histories[i] = _append_rans_history(previous[int(match[0])], histories[i])
            more = copy.copy(more)
            more.field_ctx = dict(more.field_ctx, history=histories)
        merged = merge_polars(old, more)
        if recipe and merged.field_ctx is not None:
            options = dict(merged.field_ctx.get("solver_opts") or {})
            options["lam_xtr_table"] = saved["lam_xtr_table"]
            merged.field_ctx = dict(merged.field_ctx, solver_opts=options)
        return merged

    current = p

    def save_point(point):
        nonlocal current
        current = combined(current, point)
        checkpoint(current)

    result = run_rans(elements, angles, mach, re, callback, max_iter, chord=chord, mesh=mesh,
                      conv=criterion, control=control, init=init, solver_opts=saved,
                      seeds=rans_seeds(p), coarse_start=False,
                      **({"checkpoint": save_point} if checkpoint is not None else {}))
    return combined(p, result)


def run_rans_unsteady(ctx: dict, k: int, t_end: float = 4.0, steps_per_chord: int = 40, sub_iter: int = 12,
                      start: str = "steady", frame_every: int = 2, callback=None, control=None,
                      solver_opts=None, k_from=None, ramp: float = 0.5) -> dict:
    """Нестационарный RANS (двойной шаг по времени, BDF2) для угла номер k поляры
    RANS (ctx = Polar.field_ctx): та же сетка, Re и M. start:
      "steady" — с установившегося решения этого угла (проверка: устойчиво ли
                 течение; за Cl_max — срыв вихрей, если он есть у модели);
      "pitch"  — резкий поворот потока: начальное поле — решение угла номер k_from
                 той же поляры, течение подстраивается к углу k (развитие отрыва,
                 динамические нагрузки);
      "start"  — разгон из покоя за время ramp (разгонный вихрь у задней кромки).
    t_end — время в хордах (t·V∞/c). callback(text, fraction) → True — остановить.
    Возвращает результат RansSolver.solve_unsteady (+ mesh, elements)."""
    from .rans import RansSolver
    if not ctx or ctx.get("method") != "rans":
        raise ValueError("Анимация по времени — для расчёта RANS (выберите поляру RANS)")
    alpha = float(ctx["alpha"][k])
    if start == "steady":
        Q0 = ctx["states"][k]
    elif start == "pitch":
        if k_from is None:
            raise ValueError("Не задан начальный угол")
        Q0 = ctx["states"][k_from]
    else:
        Q0 = None
    if start in ("steady", "pitch") and Q0 is None:
        raise ValueError("Для начального угла нет решения RANS")
    elements = ctx["elements"]
    xs = np.concatenate([e.x for e in elements])
    xr = (float(xs.min()) + 0.25 * ctx["chord"], 0.0)
    s = RansSolver(ctx["mesh"], ctx["mach"], ctx["re"], chord=ctx["chord"], xref=xr)
    for k_, v_ in sst_resume_options(ctx, solver_opts).items():
        setattr(s, k_, v_)
    if Q0 is not None and Q0.shape[1] != s.nv:
        Q0 = np.asarray(Q0)[:, :s.nv] if Q0.shape[1] > s.nv else \
            np.concatenate([Q0, np.zeros((len(Q0), s.nv - Q0.shape[1]))], 1)
    if Q0 is not None:
        a0 = alpha if start == "steady" else float(ctx["alpha"][k_from])
        s.gamma_vortex = 0.5 * s.forces(np.asarray(Q0), a0)["cl"] * s.mach * s.chord
        if start == "pitch":
            # резкая смена угла: скорость поворачивается во всей области (у стенки, в
            # пределах 0,02 хорды, — плавно до нуля), а не только на внешней границе —
            # иначе новый угол «доходит» до профиля лишь со звуковой волной
            Q0 = s._rotate_state(np.asarray(Q0, float), alpha - a0, inner=0.0, outer=0.02)

    def cb(i, n, t, cl, cd):
        if callback is None:
            return False
        return callback(f"Нестационарный RANS: шаг {i}/{n}, t·V∞/c = {t:.2f}, Cl = {cl:.4f}, Cd = {cd:.5f}", i / n)
    run = s.solve_unsteady(alpha, Q0, t_end, steps_per_chord=steps_per_chord, sub_iter=sub_iter,
                           frame_every=frame_every, callback=cb, control=control,
                           ramp=(ramp if start == "start" else 0.0))
    run.update(mesh=ctx["mesh"], elements=elements, start=start, re=ctx["re"], chord=ctx["chord"],
               alpha_from=(float(ctx["alpha"][k_from]) if start == "pitch" else None))
    return run


class _Stop(Exception):
    pass


_RANS_POINT_STATUS = {
    "converged": "Сошлось",
    "forces_stable": "Принято по силам",
    "manual": "Принято вручную",
    "stopped": "Остановлено",
    "failed": "Сбой решателя",
    "stalled": "Застой шага",
    "oscillating": "Колебания сил",
    "iteration_limit": "Лимит итераций",
}


def rans_point_status(p, index):
    """Статус угла RANS из сохранённой истории, если доступен."""
    if p.method != "rans":
        return ""
    history = (p.field_ctx or {}).get("history") or ()
    if index < len(history) and history[index]:
        return _RANS_POINT_STATUS.get(history[index].get("outcome"), "")
    return "Не рассчитано" if not np.isfinite(p.cl[index]) else ""


def save_csv(polars, path):
    polars = list(polars)
    axes = {}
    components = {}
    legacy = None
    with_status = any(
        "outcome" in (history or {})
        for p in polars if p.method == "rans"
        for history in (p.field_ctx or {}).get("history") or ()
    )
    for p in polars:
        for series in p.hinge_moments or ():
            key = _hinge_key(series)
            name, body, (x, y), chord, direction = key
            region = '' if direction is None else f', δ={np.degrees(np.arctan2(-direction[1], direction[0])):.8g}°'
            label = f'{name} (элемент {body+1}, x={x:.12g}, y={y:.12g}, c={chord:.12g}{region})'
            axes[key, 'ch'] = f'Ch {label}'
            for field, part in (('ch_pressure', 'давление'), ('ch_friction', 'трение')):
                if field in series and np.isfinite(series[field]).any():
                    components[key, field] = f'Ch {part} — {label}'
        if p.ch is not None and not p.hinge_moments:
            legacy = 'Ch руля (прежний расчёт)'
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["расчёт", "метод", "M", "Re", "alpha", "Cl", "Cd", "Cdf", "Cm",
                    "xtr_верх", "xtr_низ", "надёжно", *axes.values(),
                    *([legacy] if legacy else []), *components.values(),
                    *(["статус RANS"] if with_status else [])])
        f6 = lambda v: "" if v is None or not np.isfinite(v) else f"{v:.6f}"
        for p in polars:
            hinge_values = {(_hinge_key(s), field): s[field] for s in p.hinge_moments or ()
                            for field in _HINGE_ARRAYS if field in s}
            for k in range(len(p.alpha)):
                legacy_values = [f6(p.ch[k]) if p.ch is not None and not p.hinge_moments else ''] if legacy else []
                w.writerow([p.label, p.method, f"{p.mach:g}",
                            "" if not np.isfinite(p.re) else f"{p.re:.4g}", f"{p.alpha[k]:g}",
                            f6(p.cl[k]), f6(p.cd[k]), f6(None if p.cdf is None else p.cdf[k]),
                            f6(p.cm[k]), f6(None if p.xtr_u is None else p.xtr_u[k]),
                            f6(None if p.xtr_l is None else p.xtr_l[k]),
                            "да" if p.ok[k] else "нет",
                            *(f6(hinge_values[axis][k]) if axis in hinge_values else '' for axis in axes),
                            *legacy_values,
                            *(f6(hinge_values[axis][k]) if axis in hinge_values else '' for axis in components),
                            *([rans_point_status(p, k)] if with_status else [])])


# ----------------------------------------------------------------------------
# операции над полярой: выборка углов, объединение (добавленные углы RANS)
# ----------------------------------------------------------------------------
_ANGLE_ARRAYS = ("alpha", "cl", "cd", "cm", "ok", "cdf", "xtr_u", "xtr_l", "ch")
_ANGLE_LISTS = ("cp_x", "cp", "bl", "cp_inv", "elem")
_CTX_LISTS = ("states", "history")


def _ctx_clean(ctx):
    ctx = dict(ctx)
    for k in ("_tri", "_interp", "_walls"):           # кэши поля течения — по прежним углам
        ctx.pop(k, None)
    return ctx


def take_angles(p: Polar, idx) -> Polar:
    """Копия поляры только с углами номер idx (в этом порядке)."""
    import copy
    idx = [int(k) for k in idx]
    n = len(p.alpha)
    q = copy.copy(p)
    if p.hinge_moments:
        q.hinge_moments = tuple(dict(series, **{key: np.asarray(series[key])[idx]
                                               for key in _HINGE_ARRAYS if key in series})
                                for series in p.hinge_moments)
    for name in _ANGLE_ARRAYS:
        v = getattr(p, name)
        if v is not None:
            setattr(q, name, np.asarray(v)[idx])
    for name in _ANGLE_LISTS:
        v = getattr(p, name)
        if v is not None and len(v) == n:
            setattr(q, name, [v[k] for k in idx])
    if p.field_ctx is not None:
        ctx = _ctx_clean(p.field_ctx)
        if "alpha" in ctx and len(ctx["alpha"]) == n:
            ctx["alpha"] = np.asarray(ctx["alpha"])[idx]
        for name in _CTX_LISTS:
            if name in ctx and ctx[name] is not None and len(ctx[name]) == n:
                ctx[name] = [ctx[name][k] for k in idx]
        # Single-element viscous solutions can use a different panel count at
        # each angle. Keep it aligned with the saved state used by compute_field.
        # For multi_viscous n_panels describes elements, not angles.
        if ctx.get("method") == "viscous" and ctx.get("n_panels") is not None:
            panels = ctx["n_panels"]
            if len(panels) == n:
                ctx["n_panels"] = [panels[k] for k in idx]
        q.field_ctx = ctx
    q.notes = list(p.notes)
    return q


def drop_unconverged(p: Polar) -> Polar:
    """Поляра без несошедшихся точек (в таблице — красные)."""
    keep = [k for k in range(len(p.alpha)) if p.ok[k]]
    if len(keep) == len(p.alpha):
        raise ValueError(f"В поляре «{p.label}» все точки сошлись — удалять нечего")
    if not keep:
        raise ValueError(f"В поляре «{p.label}» нет ни одной сошедшейся точки")
    bad = [f"{a:g}" for a, ok in zip(p.alpha, p.ok) if not ok]
    q = take_angles(p, keep)
    q.notes = list(p.notes) + [f"Удалены несошедшиеся точки: α = {', '.join(bad)}°."]
    return q


def merge_polars(old: Polar, new: Polar) -> Polar:
    """Дополнить поляру, сохраняя прежние поля вплоть до готовности новых."""
    co, cn = old.field_ctx or {}, new.field_ctx or {}
    if (co.get("turb_model") == "sst" and cn.get("turb_model") == "sst"
            and sst_inlet_signature(co) != sst_inlet_signature(cn)):
        raise ValueError("Нельзя объединить поляры с разными условиями турбулентности SST")
    if old.method == new.method == "rans":
        for label, first, second in (
            ("число Маха", old.mach, new.mach),
            ("число Re", old.re, new.re),
            ("опорная хорда", co.get("chord", old.chord_ref), cn.get("chord", new.chord_ref)),
        ):
            if np.isfinite(first) and np.isfinite(second) and not np.isclose(first, second, rtol=1e-12, atol=1e-12):
                raise ValueError(f"Параметры поляр различаются ({label})")
    computed = _complete_angle_mask(new)
    existing = (np.abs(np.asarray(new.alpha)[:, None] - np.asarray(old.alpha)) < 1e-9).any(axis=1)
    distinct = computed | ~existing
    q = _join_angle_rows(old, take_angles(new, np.flatnonzero(distinct)))
    q.notes = list(old.notes)
    if np.any(computed):
        changed = ", ".join(f"{a:g}" for a in np.asarray(new.alpha)[computed])
        q.notes.append(f"Получены поля на сохранённой сетке при α = {changed}°.")
    if np.any(~computed):
        q.notes.append("Расчёт остановлен до получения поля для части запрошенных углов.")
    q.notes.extend(t for t in new.notes if t.startswith("Итог") or t.startswith("Не сошлись"))
    return take_angles(q, np.argsort(q.alpha, kind="stable"))


def _complete_angle_mask(p):
    """Готовые поля, которыми можно обновить существующую точку."""
    ctx = (p.field_ctx or {}) if p.method == "rans" else {}
    states = ctx.get("states")
    if states is None:
        return np.ones(len(p.alpha), dtype=bool)
    if len(states) != len(p.alpha):
        raise ValueError("Число сохранённых полей не совпадает с числом углов поляры")
    histories = ctx.get("history")
    if histories is None:
        histories = [None] * len(states)
    if len(histories) != len(states):
        raise ValueError("Число историй невязок не совпадает с числом углов поляры")
    return np.array([state is not None and (history or {}).get("outcome") != "stopped"
                     for state, history in zip(states, histories)], dtype=bool)


def _join_angle_rows(old, new):
    """Объединить согласованные данные каждой точки, включая поля и нагрузки."""
    a_old, a_new = np.asarray(old.alpha, float), np.asarray(new.alpha, float)
    keep_old = [k for k in range(len(a_old)) if not np.any(np.abs(a_new - a_old[k]) < 1e-9)]
    o, w = take_angles(old, keep_old), new
    no, nw = len(o.alpha), len(w.alpha)
    q = copy.copy(old)
    old_hinges = {_hinge_key(s): s for s in o.hinge_moments or ()}
    new_hinges = {_hinge_key(s): s for s in w.hinge_moments or ()}
    all_hinges = []
    for key, spec in (old_hinges | new_hinges).items():
        first, second = old_hinges.get(key, {}), new_hinges.get(key, {})
        combined = dict(spec)
        for field in _HINGE_ARRAYS:
            if field in first or field in second:
                combined[field] = np.concatenate((first.get(field, np.full(no, np.nan)),
                                                  second.get(field, np.full(nw, np.nan))))
        all_hinges.append(combined)
    q.hinge_moments = tuple(all_hinges) or None
    for name in _ANGLE_ARRAYS:
        u, v = getattr(o, name), getattr(w, name)
        if u is None and v is None:
            continue
        fill = False if name == "ok" else float("nan")
        u = np.asarray(u) if u is not None else np.full(no, fill)
        v = np.asarray(v) if v is not None else np.full(nw, fill)
        setattr(q, name, np.concatenate([u, v]))
    for name in _ANGLE_LISTS:
        u, v = getattr(o, name), getattr(w, name)
        if (u is None or len(u) != no) and (v is None or len(v) != nw):
            continue
        u = list(u) if u is not None and len(u) == no else [None] * no
        v = list(v) if v is not None and len(v) == nw else [None] * nw
        setattr(q, name, u + v)
    if o.field_ctx is not None and w.field_ctx is not None:
        ctx = _ctx_clean(o.field_ctx)
        ctx["alpha"] = q.alpha
        for name in _CTX_LISTS:
            ctx[name] = list(o.field_ctx.get(name) or [None] * no) + list(w.field_ctx.get(name) or [None] * nw)
        q.field_ctx = ctx
    return q


def rans_seeds(p: Polar):
    """Решения сошедшихся углов поляры RANS: [(угол, состояние)] — для добавления углов."""
    ctx = p.field_ctx or {}
    states = ctx.get("states")
    if ctx.get("method") != "rans" or states is None:
        return []
    return [(float(a), Q) for a, Q, ok in zip(ctx.get("alpha", p.alpha), states, p.ok) if Q is not None and ok]


# ----------------------------------------------------------------------------
# сохранение расчётов в файл (.a2d): поляры с решениями RANS — продолжение после перезапуска
# ----------------------------------------------------------------------------
SESSION_EXT = ".a2d"


def _session_snapshot(polars, *, pack_states=True):
    """Копии поляр без кэшей поля течения. Активные точки RANS сохраняются в FP64."""
    import copy
    out = []
    for p in polars:
        q = copy.copy(p)
        if p.field_ctx is not None:
            ctx = {k: v for k, v in p.field_ctx.items() if not str(k).startswith("_")}
            if ctx.get("method") == "rans" and ctx.get("states") is not None:
                if pack_states:
                    ctx["states"] = [None if s is None else np.asarray(s, np.float32 if ok else np.float64)
                                     for s, ok in zip(ctx["states"], p.ok, strict=True)]
                else:
                    ctx["states"] = list(ctx["states"])
            q.field_ctx = ctx
        out.append(q)
    return out


def save_session(polars, path, snapshot=None):
    """Записать поляры (с сетками и решениями RANS) в файл path (gzip + pickle)."""
    import gzip
    import os
    import pickle
    from . import __version__
    snap = snapshot if snapshot is not None else _session_snapshot(polars)
    tmp = path + ".tmp"
    with gzip.open(tmp, "wb", compresslevel=1) as f:
        pickle.dump(dict(format="aero2d-session", version=1, aero2d=__version__, polars=snap), f,
                    protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


class _SessionUnpickler:
    """Чтение только своих классов, numpy и простых типов (файл не может запустить чужой код)."""
    SAFE_BUILTINS = {"dict", "list", "tuple", "set", "frozenset", "complex", "float", "int", "bool", "str",
                     "bytes", "bytearray", "slice", "range", "NoneType"}

    @classmethod
    def load(cls, f):
        import pickle

        class U(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "builtins" and name in cls.SAFE_BUILTINS:
                    return super().find_class(module, name)
                if module.split(".")[0] in ("numpy", "aero2d", "collections", "copyreg", "_codecs"):
                    return super().find_class(module, name)
                raise pickle.UnpicklingError(f"в файле расчётов недопустимый объект {module}.{name}")
        return U(f).load()


def load_session(path):
    """Прочитать поляры из файла save_session. Решения RANS — снова float64."""
    import gzip
    with gzip.open(path, "rb") as f:
        d = _SessionUnpickler.load(f)
    if not isinstance(d, dict) or d.get("format") != "aero2d-session":
        raise ValueError("Это не файл расчётов aero2d")
    polars = list(d.get("polars") or [])
    for p in polars:
        ctx = p.field_ctx
        if ctx and ctx.get("method") == "rans" and ctx.get("states") is not None:
            ctx["states"] = [None if s is None else np.asarray(s, float) for s in ctx["states"]]
    return polars
