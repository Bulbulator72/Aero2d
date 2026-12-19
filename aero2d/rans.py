"""RANS (Spalart–Allmaras) на неструктурированной гибридной сетке.

Сжимаемые осреднённые уравнения Навье–Стокса + однопараметрическая модель
турбулентности Spalart–Allmaras в варианте SA-neg без ft2 (как на NASA
Turbulence Modeling Resource). Метод конечных объёмов, значения в центрах
ячеек:
  * невязкие потоки — схема Роу с поправкой для малых чисел Маха (LM-Roe,
    Rieper 2011): при M ≈ 0,2 без неё численная вязкость искажает течение;
  * второй порядок — линейная реконструкция по градиентам (взвешенный МНК);
  * вязкие потоки — градиент на грани = среднее градиентов ячеек + поправка
    по линии центров;
  * стенка — прилипание, теплоизолированная; внешняя граница —
    характеристическая (поток Роу к набегающему потоку) с поправкой на
    точечный вихрь (циркуляция по текущей подъёмной силе);
  * установление — псевдовременной метод Ньютона–Крылова: GMRES с точным
    произведением якобиана на вектор (jax.jvp) и предобусловливателем ILU от
    якобиана первого порядка (собирается автоматическим дифференцированием).

Обезразмеривание: ρ∞ = 1, скорость звука a∞ = 1, p∞ = 1/γ, T∞ = 1, длина —
хорда; μ∞ = M/Re. Переменная модели турбулентности — χ = ν̃/ν∞ (неизвестная
ρχ), чтобы все неизвестные были порядка единицы.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from statistics import median
from time import perf_counter

import os

import numpy as np

GAM = 1.4
PR, PRT = 0.72, 0.9
SUTH = 110.4 / 288.15
# Spalart–Allmaras
CB1, SIG, CB2, KAP = 0.1355, 2.0 / 3.0, 0.622, 0.41
# переход AFT2017b (NASA TMR, Coder): ñ — коэффициент усиления, γ̃ = ln γ — перемежаемость
AFT_SIGN, AFT_C1, AFT_C2, AFT_C3, AFT_SIGY, CT3 = 1.0, 100.0, 0.06, 50.0, 1.0, 1.2
CW1 = CB1 / KAP**2 + (1 + CB2) / SIG
CW2, CW3, CV1, CV2, CV3, CN1 = 0.3, 2.0, 7.1, 0.7, 0.9, 16.0
# k-ω SST (Menter 2003 с поддерживающими членами — NASA TMR «SST-2003-sust»): набор 1 — у
# стенки, набор 2 — вдали (k-ε)
SST_SK1, SST_SW1, SST_B1, SST_G1 = 0.85, 0.5, 0.075, 5.0 / 9.0
SST_SK2, SST_SW2, SST_B2, SST_G2 = 1.0, 0.856, 0.0828, 0.44
SST_BS, SST_A1 = 0.09, 0.31


class RansOutcome(str, Enum):
    """Машиночитаемый результат угла, независимый от текста сообщения."""

    CONVERGED = "converged"
    FORCES_STABLE = "forces_stable"
    MANUAL = "manual"
    STOPPED = "stopped"
    FAILED = "failed"
    STALLED = "stalled"
    OSCILLATING = "oscillating"
    ITERATION_LIMIT = "iteration_limit"


@dataclass
class RansResult:
    alpha: float
    cl: float
    cd: float
    cdp: float
    cdf: float
    cm: float
    converged: bool
    iterations: int
    residual: list = field(default_factory=list)
    elements: list = field(default_factory=list)    # по элементам: x, cp, cf (по граням стенки)
    state: object = None
    status: str = ""                                # «сошлось», «не сошлось», «принято вручную», …
    history: dict = field(default_factory=dict)     # невязки по уравнениям, Cl, Cd по итерациям
    hinge_moments: list = field(default_factory=list)  # Ch в порядке заданных осей
    hinge_pressure: list = field(default_factory=list)
    hinge_friction: list = field(default_factory=list)
    outcome: RansOutcome | None = None


def _result_outcome(result):
    outcome = getattr(result, "outcome", None)
    if outcome is not None:
        return outcome
    # Совместимость с результатами, созданными без машиночитаемого исхода.
    if result.converged:
        return RansOutcome.CONVERGED
    if result.status.startswith("принято вручную"):
        return RansOutcome.MANUAL
    if result.status.startswith(("расходится", "неустойчиво")):
        return RansOutcome.FAILED
    if result.status.startswith("застрял"):
        return RansOutcome.STALLED
    if result.status.startswith("остановлено"):
        return RansOutcome.STOPPED
    return RansOutcome.ITERATION_LIMIT


@dataclass
class Convergence:
    """Критерий перехода к следующему углу атаки.

    Угол считается сошедшимся, когда на последних `hold` принятых шагах
    невязка не выше 10^(−orders) от опорной — невязки однородного набегающего
    потока при этом угле (одна и та же для поляры и отдельной точки) — и за
    эти шаги Cl меняется меньше чем на cl_tol (доля от |Cl|), а Cd — меньше
    чем на cd_tol (абсолютно); или невязка ещё в 30 раз ниже и силы стоят 3 шага.
    stall_ok: если невязка упала до 10^(1−orders) и перестала падать
    («застряла» в нескольких ячейках), а силы стоят max(hold, 30) шагов, —
    тоже считать сошедшимся."""
    orders: float = 4.5
    hold: int = 20
    cl_tol: float = 2e-4
    cd_tol: float = 2e-5
    stall_ok: bool = True


def _linear_timing_windows(samples):
    """Compare disjoint windows of completed linear solves, excluding the first."""
    count = len(samples) - 1
    if count < 1:
        return []
    if count <= 10:
        windows = [("recent", samples[1:])]
    else:
        width = min(10, count // 2)
        windows = [("early", samples[1:1 + width]), ("recent", samples[-width:])]
    return [
        dict(position=position, first=group[0]["attempt"], last=group[-1]["attempt"], count=len(group),
             iteration_seconds=median(s["iteration_seconds"] for s in group),
             linear_seconds=median(s["linear_seconds"] for s in group),
             cfl=median(s["cfl"] for s in group), steps=median(s["steps"] for s in group),
             retries=sum(s["retried"] for s in group), orders=sorted({s["order"] for s in group}))
        for position, group in windows
    ]


def _timed_product(operation, totals, key):
    """Measure a synchronous host-vector operation, including device transfer."""
    def apply(x):
        started = perf_counter()
        result = operation(x)
        totals[key] += perf_counter() - started
        return result
    return apply


class RansControl:
    """Связь с окном программы во время расчёта: monitor(info) вызывается
    на каждой итерации (info — словарь: alpha, it, res — невязки 5 уравнений,
    rn, cl, cd, cfl, rref); skip=True — принять текущий угол и перейти к
    следующему; stop=True — прекратить расчёт поляры; cfl_factor — умножить CFL;
    rollback=True — откат к лучшему состоянию. При timing=True монитор также
    получает timing в данных итерации и отдельное сообщение timing_summary
    по завершении этапа."""

    def __init__(self, monitor=None, *, timing=False):
        self.monitor = monitor
        self.timing = timing
        # Separate recovery snapshots, never delivered as completed angles.
        self.snapshot = None
        self.snapshot_every = 50
        self.skip = False
        self.stop = False
        self.cfl_factor = 1.0          # ≠ 1 — умножить текущий CFL (кнопка «CFL ×0,5»)
        self.rollback = False          # True — откатиться к состоянию с наименьшей невязкой
        self.pause = False             # True — расчёт ждёт (как пауза во Fluent), False — продолжает
        self.cfl_set = None            # число — задать CFL со следующей итерации (затем None)
        self.cfl_hold = True           # при cfl_set: True — держать CFL постоянным (как Courant
        #                                number во Fluent), False — дальше по правилу роста/формуле


def cfl_formula(expr, **v):
    """CFL по выражению пользователя: переменные — v (n, orders, res, dres, cfl), функции — ниже.
    Ошибка в выражении — ValueError с понятным текстом."""
    import math
    names = dict(min=min, max=max, exp=math.exp, log=math.log, log10=math.log10, sqrt=math.sqrt,
                 abs=abs, pow=pow, tanh=math.tanh, floor=math.floor, ceil=math.ceil, где=lambda c, a, b: a if c else b, pi=math.pi, e=math.e)
    names.update(v)
    try:
        code = compile(str(expr).replace("^", "**").strip(), "<CFL>", "eval")
    except SyntaxError as e:
        raise ValueError(f"формула CFL: ошибка записи ({e.msg})") from None
    bad = [nm for nm in code.co_names if nm not in names]
    if bad:
        raise ValueError(f"формула CFL: неизвестное имя «{bad[0]}» (можно: n, orders, res, dres, cfl и функции "
                         "min, max, exp, log, log10, sqrt, abs, pow, tanh, floor, ceil, где)")
    try:
        val = float(eval(code, {"__builtins__": {}}, names))
    except (ArithmeticError, ValueError, TypeError) as e:
        raise ValueError(f"формула CFL: не вычисляется ({e})") from None
    if not np.isfinite(val) or val <= 0:
        raise ValueError(f"формула CFL дала {val:g} — нужно положительное число")
    return val


def _cfl_recursive(expr):
    """Формула CFL зависит от текущего CFL или от отношения невязок соседних итераций."""
    try:
        names = compile(str(expr).replace("^", "**").strip(), "<CFL>", "eval").co_names
    except SyntaxError:
        return False
    return "cfl" in names or "dres" in names


def _jnp():
    # без служебных сообщений XLA («Constant folding … is taking > 1s» — это компиляция,
    # на результат не влияет)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import jax
    jax.config.update("jax_enable_x64", True)
    _persistent_cache(jax)
    import jax.numpy as jnp
    return jax, jnp


def _prune_cache(path, limit=2e9, keep=1.5e9):
    """Кэш больше limit байт — удалить самые старые файлы до keep (записи для
    каждой новой сетки — десятки мегабайт)."""
    try:
        files = [os.path.join(path, f) for f in os.listdir(path)]
        files = [(os.path.getmtime(f), os.path.getsize(f), f) for f in files if os.path.isfile(f)]
        total = sum(sz for _, sz, _ in files)
        for _, sz, f in sorted(files):
            if total <= (keep if total > limit else limit):
                break
            os.remove(f)
            total -= sz
    except OSError:
        pass


def _persistent_cache(jax):
    """Постоянный кэш скомпилированных функций XLA на диске: компиляция решателя
    (десятки секунд) — один раз на ПК, а не в каждом расчёте и каждом процессе.
    Папка — AERO2D_JAX_CACHE или ~/.cache/aero2d/jax; пустая строка — выключить."""
    if getattr(jax, "_aero2d_cache", False):
        return
    jax._aero2d_cache = True
    path = os.environ.get("AERO2D_JAX_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "aero2d", "jax"))
    if not path:
        return
    try:
        os.makedirs(path, exist_ok=True)
        _prune_cache(path)
        jax.config.update("jax_compilation_cache_dir", path)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    except Exception:                                   # noqa: BLE001 — кэш не обязателен
        return
    try:                                                # не больше 2 ГБ (старые записи удаляются);
        import filelock  # noqa: F401                    # без пакета filelock JAX не читает такой кэш
        jax.config.update("jax_compilation_cache_max_size", int(2e9))
    except Exception:                                   # noqa: BLE001 — нет filelock / старая версия JAX
        pass


def integrate_hinge_loads(hinges, segments, bodies, force_over_q):
    """Moments from constant face tractions, clockwise positive.

    ``segments`` holds the endpoints of each wall face. ``force_over_q``
    is the integrated force on the body divided by dynamic pressure.
    With a hinge direction, only the portion of each face aft of the
    corresponding hinge plane carries load on the moving surface.
    """
    moments = []
    for hinge in hinges:
        on_body = bodies == hinge["body"]
        if not on_body.any():
            moments.append(float("nan"))
            continue
        offsets = segments[on_body] - hinge["axis"]
        loads = force_over_q[on_body]
        lever = offsets.mean(axis=1)
        if hinge["direction"] is not None:
            positions = offsets @ hinge["direction"]
            aft_start, aft_end = (positions > 0).T
            crossing = aft_start != aft_end
            bounds = positions[crossing]
            fraction = -bounds[:, 0] / (bounds[:, 1] - bounds[:, 0])
            first_aft = aft_start[crossing]
            coverage = (aft_start | aft_end).astype(float)
            coverage[crossing] = np.where(first_aft, fraction, 1. - fraction)
            midpoint = np.where(first_aft, .5 * fraction, .5 * (1. + fraction))
            edge = offsets[crossing]
            lever[crossing] = edge[:, 0] + midpoint[:, None] * (edge[:, 1] - edge[:, 0])
            loads = loads * coverage[:, None]
        mz = lever[:, 0] * loads[:, 1] - lever[:, 1] * loads[:, 0]
        moments.append(float(-mz.sum() / hinge["chord"]**2))
    return moments


@dataclass(frozen=True)
class _CFLStep:
    order: int
    cfl: float
    rn: float
    steps: int
    retried: bool
    linear_residual: float
    scale: float


class _AdaptiveCFL:
    """Выбирает шаг по изменению невязки и работе GMRES на принятых шагах."""

    def __init__(self, start, growth, gmres_iter):
        self.start = start
        self.growth = growth
        self.cost_limit = min(18, max(8, gmres_iter // 3))
        self.recovery_cap = float("inf")
        self.clear()

    def clear(self):
        self.pending = None
        self.ratios = []
        self.costly = 0
        self.healthy = 0

    def reject(self, used_cfl):
        self.recovery_cap = min(self.recovery_cap, max(self.start, 0.65 * used_cfl))
        self.clear()

    def retry(self, used_cfl, factor, reference_cfl=None):
        self.reject(used_cfl)
        if reference_cfl is not None:
            used_cfl = min(used_cfl, reference_cfl)
        return max(0.02 * self.start, factor * used_cfl)

    def applied(self, order, cfl, rn, *, steps, retried, linear_residual, scale):
        self.pending = _CFLStep(order, cfl, rn, steps, retried, linear_residual, scale)

    def next(self, cfl, ceiling, rn, order):
        cap = min(self.recovery_cap, ceiling)
        cfl = min(cfl, cap)
        step, self.pending = self.pending, None
        if step is None:
            return cfl, None
        if step.order != order or not np.isfinite(rn):
            self.clear()
            return cfl, None

        ratio = rn / max(step.rn, 1e-300)
        self.ratios.append(ratio)
        self.ratios = self.ratios[-5:]
        expensive = step.retried or step.steps >= self.cost_limit or step.linear_residual >= 0.25
        clean = not expensive and step.scale >= 0.8
        self.costly = self.costly + 1 if expensive else 0
        self.healthy = self.healthy + 1 if clean and ratio < 0.99 else 0

        reason = None
        if step.scale < 0.25:
            reason = "сильное ограничение шага Ньютона"
        elif self.costly >= 2:
            reason = "повторно дорогой GMRES"
        elif ratio >= 1.5 or sum(r > 1.10 for r in self.ratios[-3:]) >= 2:
            reason = "рост невязки на принятых шагах"
        if reason is not None:
            # Мягкое снижение после применённого шага не должно надолго
            # запирать холодный старт на малом CFL. Строгий потолок задаётся
            # при фактической отмене шага или отказе линейного решения.
            reduced = max(self.start, 0.65 * step.cfl)
            self.recovery_cap = min(self.recovery_cap, max(4 * self.start, reduced))
            self.clear()
            # Другие защиты могли уже уменьшить CFL. В том числе допускается
            # значение ниже начального при сильном ограничении шага.
            reduced = min(cfl, reduced)
            return reduced, reason if reduced < cfl else None

        if self.recovery_cap < ceiling and cfl >= 0.9 * self.recovery_cap and self.healthy >= 10:
            self.recovery_cap = min(ceiling, 1.25 * self.recovery_cap)
            self.healthy = 0
            return min(cfl * self.growth, self.recovery_cap), "повышен потолок после устойчивого спада невязки"

        if not clean or ratio > 1.07:
            return cfl, None
        # На первых шагах допустим небольшой рост при колеблющейся невязке.
        # После выхода на умеренный CFL разгон требует устойчивого спада.
        startup = cfl < min(8 * self.start, 40.0)
        declining = len(self.ratios) >= 2 and median(self.ratios) < 0.98
        if declining:
            growth = self.growth
        elif startup:
            growth = min(self.growth, 1.10)
        else:
            return cfl, None
        return min(cap, cfl * growth), None


def _step_pressure(Q):
    rho = Q[:, 0]
    u, v = Q[:, 1] / rho, Q[:, 2] / rho
    return (GAM - 1) * (Q[:, 3] - 0.5 * rho * (u**2 + v**2))


def _within_step_bounds(trial, pressure, rho_min, p_min):
    return ((trial[:, 0] > 0.0) & (trial[:, 0] >= rho_min)
            & (pressure > 0.0) & (pressure >= p_min) & np.isfinite(pressure))


def _limited_rans_step(Q, dq, pressure, max_local_cells):
    """Вернуть допустимое поле, минимальный масштаб, номера ограниченных ячеек
    и признак локального ограничения. Неопределённая поправка отменяется.

    Плотность и давление могут уменьшаться максимум на 20 % за шаг. Давление
    нелинейно по Q, поэтому оценка по полному шагу даёт лишь начальный масштаб.
    """
    # Небольшой допуск предотвращает лишнее деление шага из-за округления
    # точно на границе ограничения.
    floor = 0.8 - 8 * np.finfo(Q.dtype).eps
    rho_min, p_min = floor * Q[:, 0], floor * pressure
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        trial = Q + dq
        if not np.all(np.isfinite(trial)):
            return None
        trial_p = _step_pressure(trial)
        limited = np.flatnonzero(~_within_step_bounds(trial, trial_p, rho_min, p_min))
        if not len(limited):
            return trial, 1.0, limited, False

        base, delta = Q[limited], dq[limited]
        base_p, rho_min_l, p_min_l = pressure[limited], rho_min[limited], p_min[limited]
        if not np.all(_within_step_bounds(base, base_p, rho_min_l, p_min_l)):
            return None

        # Сначала исключаем отрицательную плотность. Оценку давления при
        # отрицательной плотности использовать для ограничения нельзя.
        scales = np.ones(len(limited))
        bound_rho = trial[limited, 0] < rho_min_l
        scales[bound_rho] = 0.2 * base[bound_rho, 0] / -delta[bound_rho, 0]
        p_end = trial_p[limited]
        bound_p = ~bound_rho & (trial[limited, 0] > 0) & np.isfinite(p_end) & (p_end < p_min_l)
        scales[bound_p] = np.minimum(scales[bound_p],
                                     0.2 * base_p[bound_p] / (base_p[bound_p] - p_end[bound_p]))

        adjusted = base + scales[:, None] * delta
        unsafe = ~_within_step_bounds(adjusted, _step_pressure(adjusted), rho_min_l, p_min_l)
        if np.any(unsafe):
            # Вдоль отрезка с положительной плотностью давление вогнуто.
            # Нулевой шаг допустим, а проверяемый верхний предел — нет.
            b, d = base[unsafe], delta[unsafe]
            rmin, pmin = rho_min_l[unsafe], p_min_l[unsafe]
            lo, hi = np.zeros(len(b)), scales[unsafe]
            for _ in range(24):
                middle = 0.5 * (lo + hi)
                probe = b + middle[:, None] * d
                valid = _within_step_bounds(probe, _step_pressure(probe), rmin, pmin)
                lo, hi = np.where(valid, middle, lo), np.where(valid, hi, middle)
            scales[unsafe] = lo
            adjusted[unsafe] = b + lo[:, None] * d

        scale = float(scales.min())
        if scale <= 0.0:
            return None
        local = len(limited) <= max_local_cells
        if local:
            trial[limited] = adjusted
        else:
            # Единый меньший масштаб сохраняет допустимость по вогнутости p.
            trial = Q + scale * dq
            if not np.all(_within_step_bounds(trial, _step_pressure(trial), rho_min, p_min)):
                return None
    return trial, scale, limited, local


class RansSolver:
    _block_faces = None

    def __init__(self, mesh, mach: float, re: float, chord: float = 1.0, xref=(0.25, 0.0),
                 chi_inf: float = 3.0, order: int = 2, vortex_bc: bool = True, turbulent: bool = True,
                 *, structured_kernel: bool = False):
        jax, jnp = _jnp()
        self.jax, self.jnp = jax, jnp
        self.m = mesh
        self.mach, self.re, self.chord = float(mach), float(re), float(chord)
        self.mu_inf = self.mach * chord / self.re
        self.nu_inf = self.mu_inf                    # ρ∞ = 1
        self.xref = xref
        self.chi_inf = chi_inf
        self.order = order
        self.vortex_bc = vortex_bc
        self.turbulent = turbulent
        self.hinges = ()
        self.limiter_k = 5.0
        self.cfl_reset_on_order = True  # при переходе с 1-го на 2-й порядок — CFL заново с начального
        self.turb_order = 1            # порядок переноса переменных турбулентности (1 — устойчивее; 2 — как
        #                                было до 11.2026: ν̃ — вторым, ñ и γ̃ — первым)
        # где действует ограничитель: "te" — только у задних кромок (веер вырожденных
        # ячеек, ради которого он нужен; в гладком дозвуковом течении ограничитель
        # «дребезжит» и не даёт невязке падать), "all" — везде, "off" — нигде
        self.limiter_zone = "te"
        self.limiter_te_radius = 0.05          # радиус зоны у задней кромки, доли хорды
        # шаг по псевдовремени: "adaptive" учитывает динамику невязки и работу GMRES;
        # "grow" — рост в cfl_growth раз, пока шаги удаются (линейная
        # задача решена и невязка не растёт; как адаптивный CFL в SU2); "fixed" — до
        # cfl_limit и дальше постоянный (как число Куранта во Fluent); "ser" — по отношению невязок
        self.cfl_mode = "grow"
        self.cfl_growth = 1.25
        # "formula": CFL задан выражением (cfl_formula) от n — номер итерации на этом угле (1, 2, …),
        # orders — на сколько порядков упала невязка от первой итерации, res — невязка/начальная,
        # cfl — текущий CFL; функции min, max, exp, log, log10, sqrt, abs, pow, tanh, где (if)
        self.cfl_formula = "min(5*1.2**n, 1000)"
        # отдельный CFL уравнений турбулентности: CFL_турб = cfl_turb·CFL (как schedule_cflturb в
        # FUN3D — там на порядок меньше основного — и CFL_REDUCTION_TURB в SU2); None — 1 для SA,
        # 0,1 для k-ω SST (k и ω сходятся хуже и должны оставаться положительными)
        self.cfl_turb = None
        # разгон шага уравнений турбулентности на установлении: когда силы установились (Cl за 10
        # итераций второго порядка меняется < 0,2 %, Cd < 5e-4), а шаги удаются при
        # CFL ≥ turb_boost_cfl, множитель шага ν̃ растёт ×1,5 за итерацию до
        # turb_boost, при неудаче — ÷4. В тонких ячейках у разреза следа шаг по звуку в сотни
        # раз меньше «своего» шага ν̃: псевдовремя съедало шаг Ньютона, χ за итерацию менялся
        # на ~1e-5, и невязка за кромкой стояла (сгущённые сетки NACA 0012 не сходились).
        # Пока поле перестраивается, большой шаг ν̃ его раскачивает (NACA 0012: Cl 0,47–0,99 и
        # откаты) — поэтому только при установившихся силах
        self.turb_boost = 300.0
        self.turb_boost_cfl = 10.0
        # ограничение шага Ньютона (ρ, p не уменьшаются более чем на 20 %): если шаг велик не более чем
        # в step_limit_cells ячейках — урезается только в них (0 — всегда во всей области)
        self.step_limit_cells = 100
        # вязкий спектральный радиус в локальном шаге (Blazek, «Computational Fluid Dynamics»,
        # гл. 6.1.4): Λv = max(4/3, γ)/ρ·(μ/Pr + μt/Prt)·ΣS²/Ω, Δt = CFL·Ω/(Λc + C·Λv);
        # C = 1 — для схем против потока (Roe), 4 — для центральных
        self.dt_visc_c = 1.0
        self.conv = Convergence()      # критерий перехода к следующему углу
        self.rc_smooth = 2             # SA-RC: проходов сглаживания r̃
        self.turb_model = "sa"         # "sa" — SA-neg; "sa-rc" — с поправкой на кривизну линий тока
        self.ncrit = 9.0               # критический N-фактор (как Ñкрит в XFOIL)
        # k-ω SST: неизвестные ρk̂ (k̂ = k/k_ref, k_ref = 1e−5·V∞²) и ρω̃ (ω̃ = ln(ω/ω_ref),
        # ω_ref = V∞/c — логарифм: ω у стенки больше, чем вдали, на 7–8 порядков, и всегда > 0);
        # набегающий поток — для SST-sust по NASA TMR (Spalart–Rumsey 2007): k∞ = 10⁻⁶ V∞²
        # (Tu 0,08 %), ω∞ = 5 V∞/c. Значения обычного SST (k∞ = 9·10⁻⁹ a∞², ω∞ = 10⁻⁶ ρa²/μ)
        # рассчитаны на затухание по пути к телу; с поддерживающими членами ω∞ оставался в 25–50 раз
        # больше — член βρω∞²/ω завышал ω во внешней части слоя: Cf пластины −12 %, ранний отрыв
        self.sst_k_inf_rel = 1e-6         # k∞ / V∞²
        self.sst_omega_inf_rel = 5.0      # ω∞ · c / V∞
        # None/None — исходные условия SST-sust выше. Явный ввод — интенсивность
        # Tu в процентах и отношение μt/μ (не проценты), независимо от Ñкрит.
        self.sst_tu_percent = None
        self.sst_viscosity_ratio = None
        self.sst_sustaining = True         # False — SST с затуханием k, ω в свободном потоке
        self.sst_sa_start = True          # SST с однородного потока: сначала решение SA
        # порождение k в SST: "V" — по завихренности Ω² (NASA SST-V; без аномалии точки торможения),
        # "S" — по деформации S² с ограничителем (Menter 2003, по умолчанию во Fluent), "KL" — Като–Лаундер
        # S·Ω (во Fluent — опция): в зонах вращения (ниша закрылка) Ω-вариант даёт больше турбулентности
        self.sst_prod = "V"
        self.sst_vort = True              # устаревшее: sst_prod = "V" / "S"
        # предел CFL для k-ω SST: при CFL > ~10⁴ на подробной сетке (NACA 0012, 124 тыс. ячеек)
        # GMRES не сходился и шаги отменялись; при 3000 — без отмен, силы за ~100 итераций
        self.sst_cfl_max = 3000.0
        self.sst_max_dalpha = 2.5         # больший шаг по углу — через промежуточные углы
        self.chi_inf_tr = 0.1          # ν̃/ν набегающего потока при расчёте с переходом (NASA TMR)
        # степень турбулентности потока, %: если задана — Ñкрит по формуле Мэка
        # Ñкрит = −8,43 − 2,4·ln(Tu/100) (Tu 0,07 % → 9; 0,5 % → 4,3), иначе — ncrit
        self.tu = None
        # принудительный переход (турбулизатор) с моделью SA-AFT: доли хорды каждого тела по x от
        # носка, верх/низ; ≥ 1 — свободный переход. Дальше этой точки у стенки (в пределах
        # 0,05 хорды) член начала перехода F_onset в уравнении γ̃ включён полностью
        self.xtr_u = 1.0
        self.xtr_l = 1.0
        # переход по вязкому методу (SA): lam_xtr = (x/c верх, x/c низ) — до этих точек у стенки
        # порождение ν̃ выключено (ламинарный слой); lam_xtr_table — {α: (верх, низ)}, точки
        # берутся при каждом угле (линейная интерполяция по α)
        self.lam_xtr = None
        self.lam_xtr_table = None
        self.aft_cfl_max = 300.0       # предел CFL при расчёте с переходом
        self.aft_gamma_cap = True       # γ̃ ≤ 0 при обновлении (γ ≤ 1)
        self.aft_onset_smooth = 0.02    # ширина сглаживания изломов F_onset (0 — как у NASA, с изломами)
        self.aft_grad_term = False      # член Γ|∇γ̃|² (у NASA TMR и в FUN3D его нет)
        self.aft_n_dt = 1000.0          # множитель шага уравнения ñ
        self.aft_rollback = 1e6         # с переходом откат/отмена шага — только при росте невязки в столько раз (и NaN)
        self.aft_state = {}             # предел CFL и наибольшая невязка — для продолжения кусками
        self.aft_version = "2019b"     # калибровка AFT: "2019b" (новая) или "2017b"
        # шаг по псевдовремени и защита от развала
        self.cfl_start = 5.0           # CFL первой итерации
        self.cfl_limit = 1e6           # наибольший CFL
        self.initialization = "freestream"   # альтернативное поле скорости: potential
        self.first_order = 30          # итераций первым порядком при старте с нуля
        self.rollback_factor = 100.0   # невязка выросла во столько раз от наименьшей — откат
        # False — без автоматической защиты: ни отката к лучшему состоянию при росте невязки, ни
        # отмены неудачного шага (откат остаётся только при NaN — иначе расчёт не продолжить —
        # и по кнопке «Откат к лучшему»)
        self.rollback_auto = True
        self.cfl_lin_back = 0.7         # множитель CFL, если GMRES сошёлся хуже чем до 0,25 (1 — не снижать)
        self.rollback_first_order = 15 # после отката из-за NaN — итераций первым порядком (при
                                       # росте невязки — нет: первый порядок уводит от уже
                                       # сошедшегося решения второго порядка)
        self.step_reject = 3.0         # невязка выросла за шаг больше чем в столько раз — шаг
                                       # отменяется, CFL ×0,3 (поле не «выбивается» из решения)
        self.max_rejects = 6           # подряд отменённых шагов не больше
        self.prec_lag = 1              # >1: разложение ILU повторно до prec_lag итераций (CFL ×2 — заново); на
                                       # механизации это ухудшило сходимость — по умолчанию каждую итерацию
        self.prec_wall_lines = False   # опытная поправка вдоль нормалей в слое четырёхугольников
        self.prec_refresh_steps = 0    # опытный порог работы GMRES для досрочного обновления ILU при prec_lag > 1
        self.jax_trisolve = True       # прямой/обратный ход ILU — скомпилированным циклом JAX
        # точность решения линейной задачи на итерации (GMRES): 5 % — NLR 7301, SST, 167 тыс. ячеек:
        # 40,7 мин на угол против 59,8 при 1 % (итераций 130 против 119), Cl и Cd те же до 5 знаков;
        # 10 % — перебор (357 итераций, 53,8 мин)
        self.gmres_tol = 0.05
        self.limiter_gather = False    # ограничитель: max/min по соседям сбором по таблице (на NLR 7301 — не быстрее)
        self.max_rollbacks = 4         # больше откатов — угол «неустойчив»
        self.sa_raw_grad = False       # True: источник SA по неограниченным градиентам (на механизации хуже сходится)
        self.visc_raw_grad = False     # True: вязкие потоки по неограниченным градиентам
        self.freeze_limiter = True     # заморозка ограничителя при застое невязки
        # предобусловливатель GMRES: "ilu" — блочный ILU(k) якобиана первого порядка с
        # заполнением уровня prec_fill (0 — ILU(0); 2–3 — в 2–4 раза меньше итераций GMRES
        # за счёт памяти); "lu" — точное разложение (SuperLU: годится только для небольших
        # сеток, на 40 тыс. ячеек — минуты и гигабайты); prec_reuse — для "lu"
        self.prec = "ilu"
        self.prec_fill = 3
        self.native_ilu = False       # необязательное CPU-ядро ILU в float64
        self.local_ilu = False        # локальные ILU с перекрытием; только по явному выбору
        self.native_ilu_threads = 1   # потоки внутри ILU одного угла, не число углов
        self.prec_reuse = 1
        self.right_prec = False        # True: правое предобусловливание GMRES (точнее линейные решения, но на практике медленнее)
        self.fd_matvec = False         # True: матрица-вектор разностью (в ~3 раза быстрее JVP, но неточно на изломах ограничителя)
        self.zmin = 0.0
        if not turbulent:
            self.chi_inf = 0.0
        self.gamma_vortex = 0.0
        self._setup()
        self.structured_kernel = structured_kernel

    @property
    def structured_kernel(self):
        """Whether valid tensor-block connectivity is active in this solver."""
        return self._block_faces is not None

    @structured_kernel.setter
    def structured_kernel(self, enabled):
        self._block_faces = None
        if enabled:
            from .rans_block_index import block_face_index

            mapping = block_face_index(self.m, self.iL, self.iR)
            if mapping is not None:
                indices, signs, interfaces = mapping
                self._block_faces = tuple(self.jnp.asarray(x) for x in (
                    indices, signs, interfaces, self.iL[interfaces], self.iR[interfaces]))

    def _internal_face_sum(self, values, *, signed=False):
        """Assemble conservative fluxes or symmetric LSQ contributions."""
        jnp = self.jnp
        if self._block_faces is None:
            return (jnp.zeros((self.nc, *values.shape[1:]))
                    .at[self.J["iL"]].add(values)
                    .at[self.J["iR"]].add(-values if signed else values))

        indices, signs, interfaces, left, right = self._block_faces
        padding = jnp.zeros((1, *values.shape[1:]), dtype=values.dtype)
        gathered = jnp.take(jnp.concatenate((values, padding)), indices, axis=0, mode="clip")
        if signed:
            negative = (signs < 0).reshape(signs.shape + (1,) * (values.ndim - 1))
            gathered = jnp.where(negative, -gathered, gathered)
        total = gathered.sum(axis=1)
        if interfaces.size:
            values = jnp.take(values, interfaces, axis=0, mode="clip")
            total = total.at[left].add(values).at[right].add(-values if signed else values)
        return total

    # ------------------------------------------------------------------
    def _setup(self):
        from .mesh_check import validate_rans_mesh

        jnp = self.jnp
        m = self.m
        validate_rans_mesh(m)
        nc = m.n_cells
        self.nc = nc
        fi = np.where(m.face_tag == 0)[0]
        fw = np.where(m.face_tag == 1)[0]
        ff = np.where(m.face_tag == 2)[0]
        L, R = m.face_cells[fi, 0], m.face_cells[fi, 1]
        xc = m.centroid
        # внутренние грани
        self.iL, self.iR = L, R
        self.n_i = m.face_normal[fi]
        self.A_i = m.face_area[fi]
        self.rL = m.face_center[fi] - xc[L]
        self.rR = m.face_center[fi] - xc[R]
        d = xc[R] - xc[L]
        self.d_i = d
        self.dist_i = np.hypot(d[:, 0], d[:, 1])
        # стенки
        cw = m.face_cells[fw, 0]
        self.cw = cw
        self.n_w = m.face_normal[fw]
        self.A_w = m.face_area[fw]
        self._dt_visc_area = np.zeros(nc)
        face_area_sq = self.A_i**2
        np.add.at(self._dt_visc_area, L, face_area_sq)
        np.add.at(self._dt_visc_area, R, face_area_sq)
        np.add.at(self._dt_visc_area, cw, self.A_w**2)
        self.r_w = m.face_center[fw] - xc[cw]
        self.dn_w = np.maximum(np.einsum("ij,ij->i", self.r_w, self.n_w), 1e-14)
        self.body_w = m.face_body[fw]
        self.fc_w = m.face_center[fw]
        # внешняя граница
        cf = m.face_cells[ff, 0]
        self.cf = cf
        self.n_f = m.face_normal[ff]
        self.A_f = m.face_area[ff]
        self.r_f = m.face_center[ff] - xc[cf]
        self.fc_f = m.face_center[ff]
        # МНК: соседи по внутренним граням и стенкам
        w_i = 1.0 / self.dist_i**2
        Mxx = np.zeros(nc); Mxy = np.zeros(nc); Myy = np.zeros(nc)
        for idx in (L, R):
            np.add.at(Mxx, idx, w_i * d[:, 0] ** 2)
            np.add.at(Mxy, idx, w_i * d[:, 0] * d[:, 1])
            np.add.at(Myy, idx, w_i * d[:, 1] ** 2)
        dw = self.r_w
        ww = 1.0 / np.maximum(np.sum(dw**2, 1), 1e-30)
        np.add.at(Mxx, cw, ww * dw[:, 0] ** 2)
        np.add.at(Mxy, cw, ww * dw[:, 0] * dw[:, 1])
        np.add.at(Myy, cw, ww * dw[:, 1] ** 2)
        det = Mxx * Myy - Mxy**2
        det = np.where(np.abs(det) < 1e-300, 1e-300, det)
        self.Minv = np.stack([np.stack([Myy / det, -Mxy / det], -1), np.stack([-Mxy / det, Mxx / det], -1)], -2)
        self.w_i, self.w_w = w_i, ww
        self.vol = m.volume
        # На старых .a2d в mesh.wall_dist сохранялась оценка по девяти точкам.
        # Расстояние, направление и номер тела получаем из одной проекции.
        m.wall_dist, gd, self._wall_q, self._wall_b = wall_direction(m, nearest=True)
        self.wall_d = np.maximum(m.wall_dist, 1e-12)
        # в JAX
        J = lambda a: jnp.asarray(a)
        self.J = dict(iL=J(L), iR=J(R), n_i=J(self.n_i), A_i=J(self.A_i), rL=J(self.rL), rR=J(self.rR),
                      d_i=J(d), dist_i=J(self.dist_i), w_i=J(w_i), cw=J(cw), n_w=J(self.n_w), A_w=J(self.A_w),
                      r_w=J(self.r_w), dn_w=J(self.dn_w), w_w=J(ww), cf=J(cf), n_f=J(self.n_f), A_f=J(self.A_f),
                      r_f=J(self.r_f), fc_f=J(self.fc_f), Minv=J(self.Minv), vol=J(self.vol), wd=J(self.wall_d))
        # таблицы «ячейка → её грани / соседи» для ограничителя: max/min по соседям сбором (gather)
        # вместо разбрасывания с max/min (scatter-max на процессоре в JAX медленный: ограничитель
        # занимал ~¼ невязки; NLR 7301, 167 тыс. ячеек)
        def table(cells, vals, pad):
            o = np.argsort(cells, kind="stable")
            c_, v_ = cells[o], vals[o]
            cnt = np.bincount(c_, minlength=nc)
            start = np.r_[0, np.cumsum(cnt)[:-1]]
            pos = np.arange(len(c_)) - start[c_]
            T = np.full((nc, max(1, int(cnt.max()) if len(cnt) else 1)), pad, np.int64)
            T[c_, pos] = v_
            return T
        nfi = len(L)
        self.J["nbr"] = J(table(np.r_[L, R], np.r_[R, L], -1))                 # соседи (−1 — нет)
        self.J["nbr"] = jnp.where(self.J["nbr"] < 0, jnp.arange(nc)[:, None], self.J["nbr"])
        self.J["ftab"] = J(table(np.r_[L, R], np.r_[np.arange(nfi), nfi + np.arange(nfi)], 2 * nfi))
        self.J["wtab"] = J(table(np.asarray(cw), np.arange(len(cw)), len(cw)))   # грани стенки ячейки
        self._res_jit = None
        # направление от стенки ∇d (для H_L модели перехода): точная ближайшая точка на
        # отрезках стенки. Нормальная скорость в слое ~U/√Re_x — направление нужно точно.
        self.J["gd"] = jnp.asarray(gd)
        # зона ограничителя у задних кромок: ячейки ближе limiter_te_radius·хорды к
        # самой задней (по x) точке стенки каждого тела
        fw_c = m.face_center[fw]
        near = np.zeros(nc, bool)
        for b in np.unique(self.body_w):
            pts = fw_c[self.body_w == b]
            te = pts[np.argmax(pts[:, 0])]
            near |= np.hypot(xc[:, 0] - te[0], xc[:, 1] - te[1]) < self.limiter_te_radius * self.chord
        self.lim_te = near
        self.J["lim_te"] = jnp.asarray(near)
        # Geometry-only compact limiter indices.  The tuple and JAX arrays are
        # immutable and are reused by every residual/JVP on this solver's mesh.
        # Keep each original L/R/wall stage separate: collapsing equal extrema
        # into one reduction changes JAX's tangent weights at ties.
        cells_te = np.flatnonzero(near)
        local_te = np.full(nc, -1, dtype=np.int64)
        local_te[cells_te] = np.arange(len(cells_te), dtype=np.int64)
        faces_l = np.flatnonzero(near[L])
        faces_r = np.flatnonzero(near[R])
        walls_te = np.flatnonzero(near[cw])
        self._te_limiter = tuple(jnp.asarray(a) for a in (
            cells_te, faces_l, faces_r, walls_te,
            local_te[L[faces_l]], local_te[R[faces_r]], local_te[cw[walls_te]],
        ))
        self.J["wd_ex"] = jnp.asarray(m.wall_dist)
        self.J["trip"] = jnp.zeros(nc, bool)
        self.J["prod"] = jnp.ones(nc)

    # ------------------------------------------------------------------
    # физика
    # ------------------------------------------------------------------
    @property
    def transition(self):
        """Переход AFT2017b (ещё 2 уравнения: ñ, γ̃) — модель "sa-aft"."""
        return self.turb_model.endswith("aft")

    @property
    def sst(self):
        """Модель k-ω SST (2 уравнения: ρk̂, ρω̃)."""
        return self.turb_model == "sst"

    @property
    def nv(self):
        """Число переменных в ячейке: 5 (SA), 6 (k-ω SST: ρk̂, ρω̃) или 7 (SA + переход AFT: ρñ, ργ̃)."""
        return 6 if self.sst else (7 if self.transition else 5)

    @property
    def k_ref(self):
        return 1e-5 * self.mach ** 2

    @property
    def om_ref(self):
        return self.mach / self.chord

    def sst_inlet_coefficients(self):
        """Фактические k∞/V∞², ω∞c/V∞: исходные либо из явной пары Tu, μt/μ."""
        if self.sst_tu_percent is None and self.sst_viscosity_ratio is None:
            return self.sst_k_inf_rel, self.sst_omega_inf_rel
        if self.sst_tu_percent is None or self.sst_viscosity_ratio is None:
            raise ValueError("SST inlet requires both Tu, % and mu_t/mu")
        from .sst_inlet import sst_inlet_coefficients
        return sst_inlet_coefficients(self.sst_tu_percent, self.sst_viscosity_ratio, self.re)

    def sst_inf(self):
        """k̂∞, ω̃∞ набегающего потока."""
        k_relative, omega_relative = self.sst_inlet_coefficients()
        k = k_relative * self.mach ** 2 / self.k_ref if self.turbulent else 1e-12
        om = omega_relative * self.om_ref
        return k, float(np.log(om / self.om_ref))

    def prim(self, Q):
        """Q (n,nv): ρ, ρu, ρv, ρE, ρχ[, ρñ, ργ̃] → w: ρ, u, v, p, χ[, ñ, γ̃]."""
        jnp = self.jnp
        r = Q[:, 0]
        u, v = Q[:, 1] / r, Q[:, 2] / r
        p = (GAM - 1) * (Q[:, 3] - 0.5 * r * (u**2 + v**2))
        return jnp.concatenate([jnp.stack([r, u, v, p], 1), Q[:, 4:] / r[:, None]], 1)

    def cons(self, w):
        jnp = self.jnp
        r, u, v, p = (w[:, k] for k in range(4))
        return jnp.concatenate([jnp.stack([r, r * u, r * v, p / (GAM - 1) + 0.5 * r * (u**2 + v**2)], 1),
                                w[:, 4:] * r[:, None]], 1)

    def freestream(self, alpha):
        a = np.radians(alpha)
        base = [1.0, self.mach * np.cos(a), self.mach * np.sin(a), 1.0 / GAM]
        if self.sst:
            return np.array(base + list(self.sst_inf()))
        base.append(self.chi_inf_tr if self.transition else self.chi_inf)
        return np.array(base + ([0.0, 0.0] if self.transition else []))

    def mu_lam(self, T):
        return self.mu_inf * T**1.5 * (1 + SUTH) / (T + SUTH)

    def roe(self, wL, wR, n):
        jnp = self.jnp
        nx, ny = n[:, 0], n[:, 1]
        rL, uL, vL, pL = (wL[:, k] for k in range(4))
        rR, uR, vR, pR = (wR[:, k] for k in range(4))
        cL, cR = wL[:, 4:], wR[:, 4:]                 # переносимые скаляры (χ, ñ, γ̃)
        unL, unR = uL * nx + vL * ny, uR * nx + vR * ny
        HL = GAM / (GAM - 1) * pL / rL + 0.5 * (uL**2 + vL**2)
        HR = GAM / (GAM - 1) * pR / rR + 0.5 * (uR**2 + vR**2)
        FL = jnp.stack([rL * unL, rL * uL * unL + pL * nx, rL * vL * unL + pL * ny, rL * HL * unL], 1)
        FR = jnp.stack([rR * unR, rR * uR * unR + pR * nx, rR * vR * unR + pR * ny, rR * HR * unR], 1)
        sL, sR = jnp.sqrt(rL), jnp.sqrt(rR)
        rh = sL * sR
        uh = (sL * uL + sR * uR) / (sL + sR)
        vh = (sL * vL + sR * vR) / (sL + sR)
        Hh = (sL * HL + sR * HR) / (sL + sR)
        q2 = uh**2 + vh**2
        ah = jnp.sqrt(jnp.maximum((GAM - 1) * (Hh - 0.5 * q2), 1e-12))
        unh = uh * nx + vh * ny
        tx, ty = -ny, nx
        uth = uh * tx + vh * ty
        dr, dp = rR - rL, pR - pL
        dun = unR - unL
        dut = (uR - uL) * tx + (vR - vL) * ty
        aL = jnp.sqrt(GAM * pL / rL); aR = jnp.sqrt(GAM * pR / rR)

        def speed(u, v):
            # В покое норма равна нулю. Выбираем нулевую производную,
            # исключая 0/0 в JVP sqrt при старте URANS из покоя.
            squared = u**2 + v**2
            zero = squared == 0
            return jnp.where(zero, 0., jnp.sqrt(jnp.where(zero, 1., squared)))

        z = jnp.minimum(1.0, jnp.maximum(speed(uL, vL) / aL, speed(uR, vR) / aR))
        z = jnp.maximum(z, self.zmin)
        a1 = (dp - rh * ah * z * dun) / (2 * ah**2)
        a2 = dr - dp / ah**2
        a3 = (dp + rh * ah * z * dun) / (2 * ah**2)
        at = rh * dut

        def fix(l):
            dl = 0.05 * ah
            al = jnp.abs(l)
            return jnp.where(al < dl, (l**2 + dl**2) / (2 * dl), al)
        l1, l2, l3 = fix(unh - ah), jnp.abs(unh), fix(unh + ah)
        d0 = l1 * a1 + l2 * a2 + l3 * a3
        d1 = l1 * a1 * (uh - ah * nx) + l2 * (a2 * uh + at * tx) + l3 * a3 * (uh + ah * nx)
        d2 = l1 * a1 * (vh - ah * ny) + l2 * (a2 * vh + at * ty) + l3 * a3 * (vh + ah * ny)
        d3 = l1 * a1 * (Hh - ah * unh) + l2 * (a2 * 0.5 * q2 + at * uth) + l3 * a3 * (Hh + ah * unh)
        F = 0.5 * (FL + FR) - 0.5 * jnp.stack([d0, d1, d2, d3], 1)
        mf = F[:, 0]
        F5 = 0.5 * mf[:, None] * (cL + cR) - 0.5 * jnp.abs(mf)[:, None] * (cR - cL)
        return jnp.concatenate([F, F5], 1)

    def sa_terms(self, rho, chi, T):
        """μ, μt и вспомогательные величины SA (χ = ν̃/ν∞)."""
        jnp = self.jnp
        mu = self.mu_lam(T)
        nu_t = chi * self.nu_inf                       # ν̃
        X = rho * nu_t / mu                            # ν̃/ν
        fv1 = X**3 / (X**3 + CV1**3)
        mut = jnp.where(chi > 0, rho * nu_t * fv1, 0.0)
        fn = jnp.where(chi >= 0, 1.0, (CN1 + X**3) / (CN1 - X**3))
        return mu, mut, X, fv1, fn

    def visc_flux(self, wf, gu, gv, gT, gc, n, gx=None, sst=None):
        """Вязкий поток через грань: wf — значения на грани, g* — градиенты (n,2);
        gx — градиенты ñ, γ̃ (n,2,2) при расчёте с переходом, у k-ω SST — градиент ω̃ (n,1,2);
        sst — (μt, σk, σω) на грани для k-ω SST (gc — градиент k̂)."""
        jnp = self.jnp
        rho, u, v, p, chi = (wf[:, k] for k in range(5))
        T = GAM * p / rho
        if sst is not None:
            mu = self.mu_lam(T)
            mut, sk, sw = sst
        else:
            mu, mut, X, fv1, fn = self.sa_terms(rho, chi, T)
        me = mu + mut
        div = gu[:, 0] + gv[:, 1]
        txx = me * (2 * gu[:, 0] - 2.0 / 3.0 * div)
        tyy = me * (2 * gv[:, 1] - 2.0 / 3.0 * div)
        txy = me * (gu[:, 1] + gv[:, 0])
        nx, ny = n[:, 0], n[:, 1]
        fx = txx * nx + txy * ny
        fy = txy * nx + tyy * ny
        k = (mu / PR + mut / PRT) / (GAM - 1)
        fe = u * fx + v * fy + k * (gT[:, 0] * nx + gT[:, 1] * ny)
        if sst is not None:
            fk_ = (mu + sk * mut) * (gc[:, 0] * nx + gc[:, 1] * ny)
            fw_ = (mu + sw * mut) * (gx[:, 0, 0] * nx + gx[:, 0, 1] * ny)
            return jnp.stack([jnp.zeros_like(fx), fx, fy, fe, fk_, fw_], 1)
        fs = (mu + rho * chi * self.nu_inf * fn) / SIG * (gc[:, 0] * nx + gc[:, 1] * ny)
        out = jnp.stack([jnp.zeros_like(fx), fx, fy, fe, fs], 1)
        if wf.shape[1] > 5:
            if gx is None:
                gx = jnp.zeros((wf.shape[0], 2, 2))
            fn_ = AFT_SIGN * (mu + mut) * (gx[:, 0, 0] * nx + gx[:, 0, 1] * ny)
            fg_ = (mu + mut / AFT_SIGY) * (gx[:, 1, 0] * nx + gx[:, 1, 1] * ny)
            out = jnp.concatenate([out, jnp.stack([fn_, fg_], 1)], 1)
        return out

    def fr1(self, w, g):
        """Поправка Спаларта–Шура на вращение и кривизну линий тока (SA-RC):
        множитель f_r1 к порождению. r* = S/W, r̃ = 2 W_ik S_jk (DS_ij/Dt) / D⁴,
        D² = (S² + W²)/2; c_r1 = 1, c_r2 = 12, c_r3 = 1 (NASA TMR)."""
        jnp = self.jnp
        u, v = w[:, 1], w[:, 2]
        s11, s22 = g[:, 1, 0], g[:, 2, 1]
        s12 = 0.5 * (g[:, 1, 1] + g[:, 2, 0])
        w12 = 0.5 * (g[:, 1, 1] - g[:, 2, 0])
        gs = self._lsq(jnp.stack([s11, s22, s12], 1))          # (nc,3,2)
        d11 = u * gs[:, 0, 0] + v * gs[:, 0, 1]
        d22 = u * gs[:, 1, 0] + v * gs[:, 1, 1]
        d12 = u * gs[:, 2, 0] + v * gs[:, 2, 1]
        S2 = 2 * (s11 ** 2 + s22 ** 2 + 2 * s12 ** 2)
        W2 = 4 * w12 ** 2
        D2 = 0.5 * (S2 + W2) + 1e-30
        # At zero strain JAX differentiates sqrt(S2) as 0/0.
        # Keep the original value and positive-strain formula, with a
        # finite zero tangent on the zero-strain branch.
        has_strain = S2 > 0
        S = jnp.where(has_strain, jnp.sqrt(jnp.where(has_strain, S2, 1.0)), 0.0)
        rs = S / jnp.sqrt(W2 + 1e-30)
        rt = 2 * w12 * (s12 * (d11 - d22) + d12 * (s22 - s11)) / D2 ** 2
        # вторые производные МНК на неструктурированной сетке шумят — сгладить r̃
        # усреднением по соседям через грани (rc_smooth проходов)
        J = self.J
        cnt = jnp.ones(self.nc).at[J["iL"]].add(1.0).at[J["iR"]].add(1.0)
        for _ in range(int(self.rc_smooth)):
            rt = (rt + jnp.zeros(self.nc).at[J["iL"]].add(rt[J["iR"]]).at[J["iR"]].add(rt[J["iL"]])) / cnt
        f = 2.0 * 2 * rs / (1 + rs) * (1 - jnp.arctan(12.0 * rt)) - 1.0
        return jnp.clip(f, 0.0, 1.25)

    def _lsq(self, f):
        """Градиенты МНК произвольных величин в ячейках (на стенке — значение ячейки)."""
        J = self.J
        d = f[J["iR"]] - f[J["iL"]]
        contrib = J["w_i"][:, None, None] * d[:, :, None] * J["d_i"][:, None, :]
        rhs = self._internal_face_sum(contrib)
        return self.jnp.einsum("cij,ckj->cki", J["Minv"], rhs)

    def sa_source(self, w, g, wd, fr1=None, ft2=None):
        """Источник SA на единицу объёма в переменных ρχ: ρ(P − D)/ν∞ + (cb2/σ)ρ ν∞|∇χ|²."""
        jnp = self.jnp
        rho, u, v, p, chi = (w[:, k] for k in range(5))
        T = GAM * p / rho
        mu, mut, X, fv1, fn = self.sa_terms(rho, chi, T)
        Om = jnp.abs(g[:, 2, 0] - g[:, 1, 1])
        nut = chi * self.nu_inf
        fv2 = 1 - X / (1 + X * fv1)
        Sbar = nut * fv2 / (KAP**2 * wd**2)
        St = jnp.where(Sbar >= -CV2 * Om, Om + Sbar,
                       Om + Om * (CV2**2 * Om + CV3 * Sbar) / ((CV3 - 2 * CV2) * Om - Sbar + 1e-30))
        St = jnp.maximum(St, 1e-16)
        # SA-neg не использует fw при χ < 0. Не вычисляем там отрицательное
        # r огромной величины, иначе (r**6)**6 переполняет производную JAX.
        r = jnp.minimum(jnp.where(chi >= 0, nut, 0.) / (St * KAP**2 * wd**2), 10.0)
        gg = r + CW2 * (r**6 - r)
        fw = gg * ((1 + CW3**6) / (gg**6 + CW3**6)) ** (1.0 / 6.0)
        t2 = 0.0 if ft2 is None else ft2
        prod = jnp.where(chi >= 0, CB1 * St * chi * (1.0 if fr1 is None else fr1) * (1 - t2), CB1 * Om * chi)
        dest = jnp.where(chi >= 0, (CW1 * fw - CB1 / KAP**2 * t2) * nut * chi / wd**2, -CW1 * nut * chi / wd**2)
        cross = CB2 / SIG * self.nu_inf * (g[:, 4, 0] ** 2 + g[:, 4, 1] ** 2)
        return rho * (prod - dest + cross)

    def aft_HL(self, w):
        """Параметр H_L = d²/μ ∇(ρ u·∇d)·∇d (2017b) или d²/ν ∇(u·∇d)·∇d (2019b) —
        по нему форм-параметр H12 в модели AFT."""
        jnp = self.jnp
        J = self.J
        rho = w[:, 0]
        T = GAM * w[:, 3] / rho
        mu = self.mu_lam(T)
        gd = J["gd"]
        r_ = 1.0 if self.aft_version == "2019b" else rho
        phi = r_ * (w[:, 1] * gd[:, 0] + w[:, 2] * gd[:, 1])
        gphi = self._lsq(phi[:, None])[:, 0, :]
        return J["wd_ex"] ** 2 / (mu / (rho if self.aft_version == "2019b" else 1.0)) * jnp.sum(gphi * gd, 1)

    def aft_source(self, w, g, wd, HL):
        """Источники уравнений ρñ и ργ̃ (AFT2017b, NASA TMR) на единицу объёма: (nc, 2)."""
        jax, jnp = self.jax, self.jnp
        rho, u, v, p, chi = (w[:, k] for k in range(5))
        # γ̃ > 0 (γ > 1) не обрезается: член c1 S F_onset (1 − e^γ̃) возвращает его к 0
        nt, gt = w[:, 5], jnp.minimum(w[:, 6], 3.0)
        T = GAM * p / rho
        mu, mut, X, fv1, fn = self.sa_terms(rho, chi, T)
        Om = jnp.abs(g[:, 2, 0] - g[:, 1, 1])
        s11, s22, s12 = g[:, 1, 0], g[:, 2, 1], 0.5 * (g[:, 1, 1] + g[:, 2, 0])
        S = jnp.sqrt(2 * (s11**2 + s22**2 + 2 * s12**2) + 1e-20)        # +ε: производная в 0 конечна
        if self.aft_version == "2019b":
            H = jnp.clip(0.26 * HL + 2.4, 2.2, 20.0)
            Dh = 2.4 * H / (H - 1)
            kV = 1.0 / (0.4036 * H**2 - 2.5394 * H + 4.3273)
        else:
            H = 0.376960 + jnp.sqrt(jnp.maximum(HL + 2.453432, 1e-12) / 0.653181)
            H = jnp.clip(H, 2.2, 20.0)
            Dh = H / (0.5482 * H - 0.5185)
            kV = 0.246175 * H**2 - 0.141831 * H + 0.008886
        l_ = (6.54 * H - 14.07) / H**2
        m_ = (0.058 * (H - 4) ** 2 / (H - 1) - 0.068) / l_
        Fg = Dh * (1 + m_) / 2 * l_
        dn = 0.028 * (H - 1) - 0.0345 * jnp.exp(-((3.87 / (H - 1) - 2.52) ** 2))
        lgRe0 = 0.7 * jnp.tanh(14 / (H - 1) - 9.24) + 2.492 / (H - 1) ** 0.43 + 0.62
        ReV0 = kV * 10.0**lgRe0
        ReV = rho * S * wd**2 / (mu + mut)
        # ступенька F_crit сглажена (±2 %) — иначе Ньютон «дребезжит» на границе
        Fc = 0.5 * (1 + jnp.tanh((ReV / ReV0 - 1.0) / 0.05))
        Sn = rho * Om * Fc * Fg * dn
        RT = mut / mu
        if self.aft_onset_smooth > 0:
            # F_onset = max(min(ñ/Ñкрит, 2) − max(1 − (R_T/3,5)³, 0), 0) с гладкими max (softplus
            # ширины aft_onset_smooth): источник γ̃ ~ c1·S·F_onset ≈ 10⁴·F_onset, и излом max(·, 0)
            # при сдвиге ñ или χ на доли процента включал/выключал его — невязка γ̃ на фронте
            # перехода прыгала ×35, расчёт не устанавливался (пластина Re 5·10⁶)
            e_ = self.aft_onset_smooth
            sp = lambda z: e_ * jax.nn.softplus(z / e_)
            Fon = sp(jnp.minimum(jnp.maximum(nt, 0.0) / self.ncrit_eff(), 2.0) - sp(1 - (RT / 3.5) ** 3))
        else:
            Fon = jnp.maximum(jnp.minimum(jnp.maximum(nt, 0.0) / self.ncrit_eff(), 2.0)
                              - jnp.maximum(1 - (RT / 3.5) ** 3, 0.0), 0.0)
        if self.xtr_u < 1.0 or self.xtr_l < 1.0:          # принудительный переход
            Fon = jnp.where(self.J["trip"], 2.0, Fon)
        Ft = jnp.exp(-((RT / 2) ** 4))
        eg = jnp.exp(gt)
        Sg = AFT_C1 * rho * S * Fon * (1 - eg) - AFT_C2 * rho * Om * Ft * (AFT_C3 * eg - 1)
        if self.aft_grad_term:
            # γ̃ = ln γ: уравнение для γ, делённое на γ, — (1/γ)∇·(Γ∇γ) = ∇·(Γ∇γ̃) + Γ|∇γ̃|²
            # (как |∇ω̃|² у ω̃ = ln ω в k-ω SST); Γ — как в диффузии γ̃ (visc_flux)
            Sg = Sg + (mu + mut / AFT_SIGY) * (g[:, 6, 0] ** 2 + g[:, 6, 1] ** 2)
        return jnp.stack([Sn, Sg], 1)

    def sst_cell(self, w, g, wd, prod=None):
        """k-ω SST в ячейках: μt, F1 и источники уравнений ρk̂, ρω̃ на единицу объёма (nc,2).
        Уравнение для ω̃ = ln(ω/ω_ref) получено делением уравнения для ω на ω:
          ∂(ρω̃)/∂t + ∇·(ρuω̃) = ∇·(Γω∇ω̃) + Γω|∇ω̃|² + γρP/(μt ω) − βρω + 2(1−F1)ρσω2 ∇k·∇ω̃/ω."""
        jnp = self.jnp
        rho, p = w[:, 0], w[:, 3]
        T = GAM * p / rho
        mu = self.mu_lam(T)
        nu = mu / rho
        kr, wr = self.k_ref, self.om_ref
        k = jnp.maximum(w[:, 4], 0.0) * kr
        wt = w[:, 5]
        om = wr * jnp.exp(wt)
        s11, s22, s12 = g[:, 1, 0], g[:, 2, 1], 0.5 * (g[:, 1, 1] + g[:, 2, 0])
        S2 = 2 * (s11 ** 2 + s22 ** 2 + 2 * s12 ** 2)
        S = jnp.sqrt(S2 + 1e-30)
        gk = g[:, 4] * kr
        gw = g[:, 5]
        kw = jnp.sum(gk * gw, 1)                                   # ∇k·∇ω̃ = ∇k·∇ω/ω
        sk_ = jnp.sqrt(k + 1e-30 * kr)             # +ε: производная √k в k = 0 конечна (якобиан)
        a_ = sk_ / (SST_BS * om * wd)
        b_ = 500.0 * nu / (wd ** 2 * om)
        cd = jnp.maximum(2 * rho * SST_SW2 * kw, 1e-20)
        arg1 = jnp.minimum(jnp.maximum(a_, b_), 4 * rho * SST_SW2 * k / (cd * wd ** 2))
        F1 = jnp.tanh(arg1 ** 4)
        arg2 = jnp.maximum(2 * a_, b_)
        F2 = jnp.tanh(arg2 ** 2)
        mut = rho * SST_A1 * k / jnp.maximum(SST_A1 * om, S * F2)
        bl = lambda c1, c2: F1 * c1 + (1 - F1) * c2
        beta, gam, sw = bl(SST_B1, SST_B2), bl(SST_G1, SST_G2), bl(SST_SW1, SST_SW2)
        # порождение: SST-V (NASA TMR) — по завихренности, μt·Ω²: со скоростью деформации (μt·S²) в точке
        # торможения перед носком k раздувалось (аномалия точки торможения) — шаг Ньютона просил
        # изменить p в десятки–тысячи раз, расчёт на подробной сетке не сходился; в пограничном
        # слое Ω ≈ S, для NACA 0012 SST и SST-V почти совпадают (NASA TMR)
        pform = str(self.sst_prod or "V").upper() if self.sst_vort else "S"   # форма порождения
        if pform == "S":
            Sp2 = S2
        else:
            W2 = (g[:, 2, 0] - g[:, 1, 1]) ** 2
            Sp2 = W2 if pform == "V" else jnp.sqrt(S2 * W2 + 1e-30)   # Като–Лаундер: S·Ω
        P = jnp.minimum(mut * Sp2, 10 * SST_BS * rho * om * k)
        if self.lam_xtr is not None:            # переход по вязкому методу: до x_tr k не порождается
            P = P * (self.J["prod"] if prod is None else prod)
        if self.sst_sustaining:
            # Исходные члены SST-sust (Spalart–Rumsey, NASA TMR): поддерживают
            # заданные k∞, ω∞; арифметика исходной ветки сохранена.
            ki, wti = self.sst_inf()
            k_inf, om_inf = ki * kr, wr * np.exp(wti)
            Sk = (P - SST_BS * rho * om * k + SST_BS * rho * om_inf * k_inf) / kr
        else:
            # Обычный SST: заданные на границе k и ω затухают по пути к телу.
            Sk = (P - SST_BS * rho * om * k) / kr
        Pw = gam * rho * jnp.minimum(Sp2, 10 * SST_BS * om * k * rho / jnp.maximum(mut, 1e-30 * mu)) / om
        Gw = mu + sw * mut
        if self.sst_sustaining:
            Sw = (Pw - beta * rho * om + beta * rho * om_inf ** 2 / om + Gw * jnp.sum(gw * gw, 1)
                  + 2 * (1 - F1) * rho * SST_SW2 * kw / om)
        else:
            Sw = (Pw - beta * rho * om + Gw * jnp.sum(gw * gw, 1)
                  + 2 * (1 - F1) * rho * SST_SW2 * kw / om)
        return mut, F1, jnp.stack([Sk, Sw], 1)

    def sst_wall_omega(self, wc, dn=None):
        """ω̃ на стенке: ω = 60ν/(β1·Δy1²) (Menter), Δy1 = 2·(расстояние центра ячейки до стенки)."""
        jnp = self.jnp
        T = GAM * wc[:, 3] / wc[:, 0]
        nu = self.mu_lam(T) / wc[:, 0]
        dn = self.J["dn_w"] if dn is None else dn
        return jnp.log(60.0 * nu / (SST_B1 * (2 * dn) ** 2) / self.om_ref)

    def ncrit_eff(self):
        """Ñкрит: из степени турбулентности tu (%, формула Мэка), если она задана, иначе ncrit."""
        return ncrit_from_tu(self.tu) if self.tu is not None else float(self.ncrit)

    def _wall_chord(self):
        """Для ячеек: доля хорды своего тела (от носка) у ближайшей точки стенки, сторона (верх —
        True) и признак «у стенки» (ближе 0,05 хорды тела). Кэшируется."""
        if getattr(self, "_wc_cache", None) is not None:
            return self._wc_cache
        q, b = self._wall_q, self._wall_b
        m = self.m
        wf = np.where(m.face_tag == 1)[0]
        xr = np.ones(self.nc)
        up = np.zeros(self.nc, bool)
        near = np.zeros(self.nc, bool)
        for body in np.unique(b):
            pts = m.face_center[wf][m.face_body[wf] == body]
            le, te = pts[np.argmin(pts[:, 0])], pts[np.argmax(pts[:, 0])]
            ch = te - le
            c2 = float(ch @ ch)
            k = np.where(b == body)[0]
            xr[k] = ((q[k] - le) @ ch) / c2
            up[k] = (ch[0] * (q[k, 1] - le[1]) - ch[1] * (q[k, 0] - le[0])) > 0
            near[k] = self.wall_d[k] < 0.05 * np.sqrt(c2)
        self._wc_cache = (xr, up, near)
        return self._wc_cache

    def trip_mask(self):
        """Ячейки за точкой принудительного перехода (xtr_u, xtr_l) у стенки: (nc,) bool."""
        if not self.transition or (self.xtr_u >= 1.0 and self.xtr_l >= 1.0):
            return np.zeros(self.nc, bool)
        xr, up, near = self._wall_chord()
        return near & np.where(up, xr >= self.xtr_u, xr >= self.xtr_l)

    def laminar_mask(self):
        """Ламинарная область для SA и k-ω SST (lam_xtr = (верх, низ)): ячейки у стенки до точки
        перехода — там порождение ν̃ (у SST — порождение k) выключено (как «laminar regions» в CFL3D
        и FUN3D): (nc,) bool."""
        if self.lam_xtr is None or self.nv not in (5, 6):
            return np.zeros(self.nc, bool)
        xu, xl = self.lam_xtr
        xr, up, near = self._wall_chord()
        return near & np.where(up, xr < xu, xr < xl)

    def ft2(self, w):
        """Связь перехода с SA: f_t2 = c_t3 (1 − exp γ̃) (γ̃ ≤ 0)."""
        return CT3 * (1 - self.jnp.exp(self.jnp.minimum(w[:, 6], 0.0)))

    # ------------------------------------------------------------------
    def gradients(self, w, wall_vals):
        """Градиенты МНК всех примитивных переменных: (nc, nv, 2)."""
        jnp = self.jnp
        J = self.J
        dphi = w[J["iR"]] - w[J["iL"]]                 # (nfi,nv)
        contrib = (J["w_i"][:, None, None] * dphi[:, :, None] * J["d_i"][:, None, :])
        rhs = self._internal_face_sum(contrib)
        dw = wall_vals - w[J["cw"]]
        rhs = rhs.at[J["cw"]].add(J["w_w"][:, None, None] * dw[:, :, None] * J["r_w"][:, None, :])
        return jnp.einsum("cij,ckj->cki", J["Minv"], rhs)

    def _wall_values(self, w):
        jnp = self.jnp
        wc = w[self.J["cw"]]
        z = jnp.zeros_like(wc[:, 0])
        if w.shape[1] == 6:                      # k-ω SST: k = 0, ω — по Menter
            return jnp.stack([wc[:, 0], z, z, wc[:, 3], z, self.sst_wall_omega(wc)], 1)
        # на стенке: прилипание, ν̃ = 0; ñ, γ̃ — нулевая нормальная производная
        return jnp.concatenate([jnp.stack([wc[:, 0], z, z, wc[:, 3], z], 1), wc[:, 5:]], 1)

    def _far_state(self, winf, gam):
        """Состояние на внешней границе: набегающий поток + точечный вихрь
        циркуляции gam (с поправкой Прандтля–Глауэрта)."""
        jnp = self.jnp
        J = self.J
        x = J["fc_f"][:, 0] - self.xref[0]
        y = J["fc_f"][:, 1] - self.xref[1]
        M = self.mach
        b = np.sqrt(1 - M**2)
        # угол атаки — из скорости набегающего потока (аргумент, а не константа:
        # скомпилированные функции годятся для всех углов)
        vm = jnp.sqrt(winf[1] ** 2 + winf[2] ** 2) + 1e-30      # при разгоне |V| < V∞
        ca, sa = winf[1] / vm, winf[2] / vm
        xr = x * ca + y * sa
        yr = -x * sa + y * ca
        th = jnp.arctan2(yr, xr)
        r = jnp.sqrt(xr**2 + yr**2)
        fac = gam * b / (2 * np.pi * r * (1 - M**2 * jnp.sin(th) ** 2))
        du_r, dv_r = fac * jnp.sin(th), -fac * jnp.cos(th)        # в повёрнутых осях
        du = du_r * ca - dv_r * sa
        dv = du_r * sa + dv_r * ca
        U = winf[1] + du
        V = winf[2] + dv
        # изоэнтропически: p, ρ по скорости
        q2 = U**2 + V**2
        T = 1 + 0.5 * (GAM - 1) * (M**2 - q2)
        rho = T ** (1 / (GAM - 1))
        p = rho * T / GAM
        return jnp.stack([rho, U, V, p] + [jnp.full_like(rho, winf[k]) for k in range(4, len(winf))], 1)

    def residual(self, Q, winf, gam=0.0, order=None, phi_frozen=None):
        """Невязка R (nc,nv): сумма потоков наружу минус источник·объём."""
        jnp = self.jnp
        J = self.J
        order = self.order if order is None else order
        w = self.prim(Q)
        wv = self._wall_values(w)
        g = self.gradients(w, wv)
        gr = g                                   # неограниченные — для вязких членов и источника SA
        iL, iR = J["iL"], J["iR"]
        if order >= 2 and self.limiter_k > 0 and self.limiter_zone != "off":
            phi = self._limiter(w, g, wv) if phi_frozen is None else phi_frozen
            if self.limiter_zone == "te":
                phi = jnp.where(J["lim_te"][:, None], phi, 1.0)
            g = g * phi[:, :, None]
        if order >= 2:
            g = g.at[J["cf"]].set(0.0)            # у внешней границы — первый порядок
        if order >= 2:
            wL = w[iL] + jnp.einsum("fkj,fj->fk", g[iL], J["rL"])
            wR = w[iR] + jnp.einsum("fkj,fj->fk", g[iR], J["rR"])
            # положительность ρ, p
            wL = jnp.where((wL[:, [0]] > 0.2 * w[iL][:, [0]]) & (wL[:, [3]] > 0.2 * w[iL][:, [3]]), wL, w[iL])
            wR = jnp.where((wR[:, [0]] > 0.2 * w[iR][:, [0]]) & (wR[:, [3]] > 0.2 * w[iR][:, [3]]), wR, w[iR])
            # переменные турбулентности (ν̃; k, ω; ñ, γ̃) — перенос первого порядка, как по умолчанию в
            # CFL3D и FUN3D: со вторым порядком без ограничителя ν̃ в следе за концом блока
            # четырёхугольников (NACA 0012, 75 тыс. ячеек, α = 0) раскачивался до ±10⁵ и расчёт
            # разваливался; на силы в эталонных случаях NASA TMR это почти не влияет
            k0 = 4 if self.turb_order == 1 else 5
            if w.shape[1] > k0:
                wL = wL.at[:, k0:].set(w[iL, k0:])
                wR = wR.at[:, k0:].set(w[iR, k0:])
        else:
            wL, wR = w[iL], w[iR]
        Fc = self.roe(wL, wR, J["n_i"])
        # вязкие: градиент на грани
        wf = 0.5 * (w[iL] + w[iR])
        T = GAM * w[:, 3] / w[:, 0]
        gvv = gr if self.visc_raw_grad else g
        gT = self._grad_T(w, gvv)
        e = J["d_i"] / J["dist_i"][:, None]

        def fgrad(phiL, phiR, gl, gr):
            ga = 0.5 * (gl + gr)
            corr = (phiR - phiL) / J["dist_i"] - jnp.sum(ga * e, 1)
            return ga + corr[:, None] * e
        gu = fgrad(w[iL, 1], w[iR, 1], gvv[iL, 1], gvv[iR, 1])
        gv = fgrad(w[iL, 2], w[iR, 2], gvv[iL, 2], gvv[iR, 2])
        gTf = fgrad(T[iL], T[iR], gT[iL], gT[iR])
        gc = fgrad(w[iL, 4], w[iR, 4], gvv[iL, 4], gvv[iR, 4])
        nv = w.shape[1]
        gx = None
        if nv > 5:
            gx = jnp.stack([fgrad(w[iL, k], w[iR, k], gvv[iL, k], gvv[iR, k]) for k in range(5, nv)], 1)
        sstf = sst_c = None
        if nv == 6:                               # k-ω SST: μt и σ на гранях — средние по ячейкам
            sst_c = self.sst_cell(w, gr if self.sa_raw_grad else g, J["wd"])
            mut_c, F1_c = sst_c[0], sst_c[1]
            F1f = 0.5 * (F1_c[iL] + F1_c[iR])
            sstf = (0.5 * (mut_c[iL] + mut_c[iR]), F1f * SST_SK1 + (1 - F1f) * SST_SK2,
                    F1f * SST_SW1 + (1 - F1f) * SST_SW2)
        Fv = self.visc_flux(wf, gu, gv, gTf, gc, J["n_i"], gx, sstf)
        F = (Fc - Fv) * J["A_i"][:, None]
        Rs = self._internal_face_sum(F, signed=True)
        # стенка
        cw = J["cw"]
        ww = w[cw]
        pw = ww[:, 3] + (jnp.sum(g[cw, 3] * J["r_w"], 1) if order >= 2 else 0.0)
        pw = jnp.where(pw > 0.2 * ww[:, 3], pw, ww[:, 3])
        n = J["n_w"]
        Fcw = jnp.stack([jnp.zeros_like(pw), pw * n[:, 0], pw * n[:, 1]] + [jnp.zeros_like(pw)] * (nv - 3), 1)
        dn = J["dn_w"]

        def wgrad(phiw, phii, gi):
            corr = (phiw - phii) / dn - jnp.sum(gi * n, 1)
            return gi + corr[:, None] * n
        z = jnp.zeros_like(pw)
        gu_w = wgrad(z, ww[:, 1], gvv[cw, 1])
        gv_w = wgrad(z, ww[:, 2], gvv[cw, 2])
        gc_w = wgrad(z, ww[:, 4], gvv[cw, 4])
        wfw = wv                                                    # значения на стенке
        gT_w = gT[cw] - jnp.sum(gT[cw] * n, 1)[:, None] * n      # теплоизолированная
        gx_w = sst_w = None
        if nv == 6:                                                 # k-ω SST: ω̃ задано на стенке
            gx_w = wgrad(wv[:, 5], ww[:, 5], gvv[cw, 5])[:, None, :]
            F1w = sst_c[1][cw]
            sst_w = (z, F1w * SST_SK1 + (1 - F1w) * SST_SK2, F1w * SST_SW1 + (1 - F1w) * SST_SW2)
        elif nv > 5:                                                # ñ, γ̃: ∂/∂n = 0
            gx_w = gvv[cw, 5:] - jnp.sum(gvv[cw, 5:] * n[:, None, :], 2)[:, :, None] * n[:, None, :]
        Fvw = self.visc_flux(wfw, gu_w, gv_w, gT_w, gc_w, n, gx_w, sst_w)
        Fw = (Fcw - Fvw) * J["A_w"][:, None]
        Rs = Rs.at[cw].add(Fw)
        # внешняя граница
        cf = J["cf"]
        wi = w[cf] + (jnp.einsum("fkj,fj->fk", g[cf], J["r_f"]) if order >= 2 else 0.0)
        wi = jnp.where((wi[:, [0]] > 0.2 * w[cf][:, [0]]) & (wi[:, [3]] > 0.2 * w[cf][:, [3]]), wi, w[cf])
        wg = self._far_state(winf, gam)
        Ff = self.roe(wi, wg, J["n_f"]) * J["A_f"][:, None]
        Rs = Rs.at[cf].add(Ff)
        # источник SA
        if not self.turbulent:                 # ламинарный расчёт: ρχ ≡ 0
            return Rs.at[:, 4:].set(Q[:, 4:] * J["vol"][:, None])
        gs_ = gr if self.sa_raw_grad else g
        S = sst_c[2] if sst_c is not None else self.sources(w, gs_, gr)
        Rs = Rs.at[:, 4:].add(-S * J["vol"][:, None])
        return Rs

    def sources(self, w, g, graw, HL=None, f1=None):
        """Источники уравнений турбулентности (nc, nv−4): SA[, ñ, γ̃]."""
        jnp = self.jnp
        J = self.J
        if w.shape[1] == 6:
            return self.sst_cell(w, g, J["wd"])[2]
        if f1 is None and self.turb_model == "sa-rc":
            f1 = self.fr1(w, graw)
        if w.shape[1] == 5:
            if self.lam_xtr is not None:              # ламинарная область — без порождения ν̃
                f1 = J["prod"] if f1 is None else f1 * J["prod"]
            return self.sa_source(w, g, J["wd"], f1)[:, None]
        if HL is None:
            HL = self.aft_HL(w)
        S = self.sa_source(w, g, J["wd"], f1, self.ft2(w))
        return jnp.concatenate([S[:, None], self.aft_source(w, g, J["wd"], HL)], 1)

    def _venkat_eps2(self, vol, nv):
        """The same Venkatakrishnan smoothing scale for full/compact evaluation."""
        jnp = self.jnp
        h = jnp.sqrt(vol)
        if nv == 6:
            scale = jnp.asarray([1.0, self.mach, self.mach, 1.0 / GAM, max(self.sst_inf()[0], 1.0), 5.0])
        else:
            scale = jnp.asarray([1.0, self.mach, self.mach, 1.0 / GAM, max(self.chi_inf, 1.0)]
                                + ([max(self.ncrit_eff(), 1.0), 5.0] if nv > 5 else []))
        return ((self.limiter_k * h) ** 3)[:, None] * scale[None, :] ** 2

    def _venkat_psi(self, d2, dmax, dmin, eps2):
        """Shared formula, including the original zero/clip tangent behavior."""
        jnp = self.jnp
        d1 = jnp.where(d2 > 0, dmax, dmin)
        num = (d1**2 + eps2) * d2 + 2 * d2**2 * d1
        den = d2 * (d1**2 + 2 * d2**2 + d1 * d2 + eps2) + 1e-300
        return jnp.where(jnp.abs(d2) < 1e-14, 1.0, jnp.clip(num / den, 0.0, 1.0))

    def _limiter(self, w, g, wv):
        """Evaluate only TE owners for the usual TE/scatter limiter setting."""
        compact = getattr(self, "_te_limiter", None)
        if self.limiter_zone != "te" or self.limiter_gather or compact is None:
            return self.venkat(w, g, wv)
        jnp, J = self.jnp, self.J
        cells, fl, fr, fw, il, ir, iw = compact
        if cells.shape[0] == 0:
            return jnp.ones_like(w)
        wl = w[cells]
        # Same three scatter stages and the same update order as full venkat.
        # Sources include ALL neighbors, including cells outside the TE zone.
        wmax = wl.at[il].max(w[J["iR"][fl]]).at[ir].max(w[J["iL"][fr]]).at[iw].max(wv[fw])
        wmin = wl.at[il].min(w[J["iR"][fl]]).at[ir].min(w[J["iL"][fr]]).at[iw].min(wv[fw])
        dmax, dmin = wmax - wl, wmin - wl
        eps2 = self._venkat_eps2(J["vol"][cells], w.shape[1])
        dl = jnp.einsum("fkj,fj->fk", g[J["iL"][fl]], J["rL"][fl])
        dr = jnp.einsum("fkj,fj->fk", g[J["iR"][fr]], J["rR"][fr])
        pl = self._venkat_psi(dl, dmax[il], dmin[il], eps2[il])
        pr = self._venkat_psi(dr, dmax[ir], dmin[ir], eps2[ir])
        lim = jnp.ones_like(wl).at[il].min(pl).at[ir].min(pr)
        return jnp.ones_like(w).at[cells].set(lim)

    def venkat(self, w, g, wv):
        """Ограничитель Венкатакришнана (по всем 5 примитивным переменным):
        в гладком течении почти не действует (ε² = (K·h)³), но гасит
        выбросы реконструкции на вырожденных ячейках «веера» у задних кромок."""
        jnp = self.jnp
        J = self.J
        iL, iR, cw = J["iL"], J["iR"], J["cw"]
        big = 1e300
        if self.limiter_gather:
            wn = w[J["nbr"]]                                                   # (nc, m, nv)
            inf = jnp.full((1, w.shape[1]), jnp.inf)
            wvx = jnp.concatenate([wv, -inf])[J["wtab"]]
            wvn = jnp.concatenate([wv, inf])[J["wtab"]]
            wmax = jnp.maximum(jnp.maximum(w, wn.max(1)), wvx.max(1))
            wmin = jnp.minimum(jnp.minimum(w, wn.min(1)), wvn.min(1))
        else:
            wmax = w.at[iL].max(w[iR]).at[iR].max(w[iL]).at[cw].max(wv)
            wmin = w.at[iL].min(w[iR]).at[iR].min(w[iL]).at[cw].min(wv)
        dmax, dmin = wmax - w, wmin - w
        eps2 = self._venkat_eps2(J["vol"], w.shape[1])

        def psi(d2, i):
            return self._venkat_psi(d2, dmax[i], dmin[i], eps2[i])
        pL = psi(jnp.einsum("fkj,fj->fk", g[iL], J["rL"]), iL)
        pR = psi(jnp.einsum("fkj,fj->fk", g[iR], J["rR"]), iR)
        if self.limiter_gather:
            lim = jnp.minimum(1.0, jnp.concatenate([pL, pR, jnp.ones((1, w.shape[1]))])[J["ftab"]].min(1))
        else:
            lim = jnp.ones_like(w).at[iL].min(pL).at[iR].min(pR)
        return lim

    def _grad_T(self, w, g):
        # T = γ p/ρ: ∇T = γ(∇p/ρ − p∇ρ/ρ²)
        rho, p = w[:, 0], w[:, 3]
        return GAM * (g[:, 3] / rho[:, None] - (p / rho**2)[:, None] * g[:, 0])

    # ------------------------------------------------------------------
    # якобиан первого порядка (предобусловливатель)
    # ------------------------------------------------------------------
    def _jac1_parts(self, Q, winf, gam):
        jax, jnp = self.jax, self.jnp
        J = self.J

        def face_int(qL, qR, n, d, dist):
            wL, wR = self.prim(qL[None])[0], self.prim(qR[None])[0]
            Fc = self.roe(wL[None], wR[None], n[None])[0]
            e = d / dist
            TL, TR = GAM * wL[3] / wL[0], GAM * wR[3] / wR[0]
            g2 = lambda a, b: ((b - a) / dist * e)[None]
            gx = sst = None
            wf = 0.5 * (wL + wR)
            if wL.shape[0] == 6:                 # SST: μt ≈ ρk/ω, σ — средние наборов 1 и 2
                gx = g2(wL[5], wR[5])[None]
                mt = wf[0] * jnp.maximum(wf[4], 0.0) * self.k_ref / (self.om_ref * jnp.exp(wf[5]))
                sst = (mt[None], jnp.full((1,), 0.9), jnp.full((1,), 0.7))
            elif wL.shape[0] > 5:
                gx = jnp.stack([g2(wL[5], wR[5])[0], g2(wL[6], wR[6])[0]], 0)[None]
            Fv = self.visc_flux(wf[None], g2(wL[1], wR[1]), g2(wL[2], wR[2]), g2(TL, TR),
                                g2(wL[4], wR[4]), n[None], gx, sst)[0]
            return Fc - Fv

        def face_wall(qi, n, dn):
            wi = self.prim(qi[None])[0]
            p = wi[3]
            nv = wi.shape[0]
            Fc = jnp.stack([0.0 * p, p * n[0], p * n[1]] + [0.0 * p] * (nv - 3))
            gw = lambda phi: (-phi / dn * n)[None]
            if nv == 6:                          # SST: ω̃ задано на стенке
                ow = self.sst_wall_omega(wi[None], dn[None])[0]
                wf = jnp.stack([wi[0], 0.0 * p, 0.0 * p, p, 0.0 * p, ow])
                gx = ((ow - wi[5]) / dn * n)[None, None]
                Fv = self.visc_flux(wf[None], gw(wi[1]), gw(wi[2]), jnp.zeros((1, 2)), gw(wi[4]), n[None],
                                    gx, (jnp.zeros(1), jnp.full((1,), SST_SK1), jnp.full((1,), SST_SW1)))[0]
                return Fc - Fv
            wf = jnp.concatenate([jnp.stack([wi[0], 0.0 * p, 0.0 * p, p, 0.0 * p]), wi[5:]])
            Fv = self.visc_flux(wf[None], gw(wi[1]), gw(wi[2]), jnp.zeros((1, 2)), gw(wi[4]), n[None])[0]
            return Fc - Fv

        def face_far(qi, wg, n):
            wi = self.prim(qi[None])[0]
            return self.roe(wi[None], wg[None], n[None])[0]

        iL, iR = J["iL"], J["iR"]
        jl, jr = jax.vmap(jax.jacfwd(face_int, argnums=(0, 1)))(Q[iL], Q[iR], J["n_i"], J["d_i"], J["dist_i"])
        jw = jax.vmap(jax.jacfwd(face_wall))(Q[J["cw"]], J["n_w"], J["dn_w"])
        wg = self._far_state(winf, gam)
        jf = jax.vmap(jax.jacfwd(face_far))(Q[J["cf"]], wg, J["n_f"])
        # источник: ∂S/∂(ρχ) при замороженных градиентах
        w = self.prim(Q)
        g = self.gradients(w, self._wall_values(w))

        f1 = self.fr1(w, g) if self.turb_model == "sa-rc" else jnp.ones(self.nc)
        if self.lam_xtr is not None and Q.shape[1] == 5:
            f1 = f1 * J["prod"]
        nv = Q.shape[1]
        if nv == 6:
            def src6(q, gi, wd, pr):
                return self.sst_cell(self.prim(q[None]), gi[None], wd[None], pr[None])[2][0]
            js = jax.vmap(jax.jacfwd(src6))(Q, g, J["wd"], J["prod"])                   # (nc,2,6)
        elif nv == 5:
            def src(q, gi, wd, f):
                return self.sa_source(self.prim(q[None]), gi[None], wd[None], f[None])[0]
            js = jax.vmap(jax.grad(src))(Q, g, J["wd"], f1)[:, None, :]       # (nc,1,5)
        else:
            HL = self.aft_HL(w)

            def src(q, gi, wd, f, hl):
                wq = self.prim(q[None])
                S = self.sa_source(wq, gi[None], wd[None], f[None], self.ft2(wq))
                A = self.aft_source(wq, gi[None], wd[None], hl[None])
                return jnp.concatenate([S, A[0]])
            js = jax.vmap(jax.jacfwd(src))(Q, g, J["wd"], f1, HL)             # (nc,3,7)
        return jl, jr, jw, jf, js

    def _jac1_blocks(self, Q, winf, gam):
        """Блоки якобиана первого порядка без V/Δt (в JAX, сборка — тоже):
        диагональные (nc,nv,nv) и внедиагональные — для пар (iL,iR) и (iR,iL)."""
        jnp = self.jnp
        J = self.J
        jl, jr, jw, jf, js = self._jac1_parts(Q, winf, gam)
        A_i, A_w, A_f = J["A_i"][:, None, None], J["A_w"][:, None, None], J["A_f"][:, None, None]
        jl, jr, jw, jf = jl * A_i, jr * A_i, jw * A_w, jf * A_f
        nv = jl.shape[1]
        D = (jnp.zeros((self.nc, nv, nv)).at[J["iL"]].add(jl).at[J["iR"]].add(-jr)
             .at[J["cw"]].add(jw).at[J["cf"]].add(jf))
        for k in range(js.shape[1]):              # только убывающая часть источников — на диагональ
            D = D.at[:, 4 + k, 4 + k].add(J["vol"] * jnp.maximum(-js[:, k, 4 + k], 0.0))
        if not self.turbulent:
            D = D.at[:, 4:, :].set(0.0)
            for k in range(4, nv):
                D = D.at[:, k, k].set(J["vol"])
            jl = jl.at[:, 4:, :].set(0.0)
            jr = jr.at[:, 4:, :].set(0.0)
        return D, jnp.concatenate([jr, -jl], 0)

    def _jac1_pattern(self):
        diag = np.arange(self.nc)
        return np.concatenate([diag, self.iL, self.iR]), np.concatenate([diag, self.iR, self.iL])

    def _jac1_values(self, Q, winf, gam, dt):
        D, off = self._fns()["jac1b"](Q, winf, gam)
        blocks = np.concatenate([D, off])
        diagonal = np.arange(blocks.shape[1])
        dt = np.asarray(dt)
        blocks[:self.nc, diagonal, diagonal] += self.vol[:, None] / (dt if dt.ndim == 2 else dt[:, None])
        return blocks

    def jac1(self, Q, winf, gam, dt):
        """Разреженная матрица V/Δt + J₁ (блоки nv×nv), scipy CSR."""
        import scipy.sparse as sp
        b = self._jac1_values(Q, winf, gam, dt)
        nv, nc = b.shape[1], self.nc
        r, c = self._jac1_pattern()
        ii = (r[:, None, None] * nv + np.arange(nv)[None, :, None]) + 0 * np.arange(nv)[None, None, :]
        jj = (c[:, None, None] * nv + np.arange(nv)[None, None, :]) + 0 * np.arange(nv)[None, :, None]
        return sp.csr_matrix((b.ravel(), (ii.ravel(), jj.ravel())), shape=(nv * nc, nv * nc))

    def _rotate_state(self, Q, dalpha, inner=0.05, outer=0.5):
        """Поворот скорости на dalpha градусов: полностью дальше outer хорды от
        стенок, плавно до нуля на расстоянии inner; плотность, энергия и
        переменные модели турбулентности не меняются."""
        f = np.clip((self.wall_d / self.chord - inner) / max(outer - inner, 1e-9), 0.0, 1.0)
        th = np.radians(dalpha) * f
        c, s_ = np.cos(th), np.sin(th)
        Q = Q.copy()
        mu, mv = Q[:, 1].copy(), Q[:, 2].copy()
        Q[:, 1] = c * mu - s_ * mv
        Q[:, 2] = s_ * mu + c * mv
        return Q

    # ------------------------------------------------------------------
    def _fn_key(self):
        """Параметры, которые входят в скомпилированные функции как константы."""
        k_relative, omega_relative = self.sst_inlet_coefficients()
        return (self.nv, self.turb_model, self.aft_version, float(self.ncrit), float(self.limiter_k),
                self.limiter_zone, bool(self.sst_vort), str(self.sst_prod), bool(self.limiter_gather), float(k_relative), float(omega_relative),
                float(self.zmin), bool(self.sa_raw_grad), bool(self.visc_raw_grad), int(self.rc_smooth),
                bool(self.turbulent), float(self.chi_inf), float(self.chi_inf_tr), self.xref, int(self.turb_order),
                float(self.ncrit_eff()), float(self.xtr_u), float(self.xtr_l),
                None if self.lam_xtr is None else tuple(round(float(v), 4) for v in self.lam_xtr),
                bool(self.sst_sustaining), self.structured_kernel)

    def _fns(self):
        """Скомпилированные (jax.jit) невязки, произведения якобиана на вектор и
        ограничитель — одни на все углы атаки (компиляция — один раз на решатель;
        с постоянным кэшем JAX — один раз на ПК)."""
        key = self._fn_key()
        if getattr(self, "_fn_cache_key", None) == key:
            return self._fn_cache
        store = self.__dict__.setdefault("_fn_store", {})
        if key in store:                         # SA ↔ SST при старте SST — без повторной компиляции
            self._fn_cache, self._fn_cache_key = store[key], key
            return self._fn_cache
        self.J["trip"] = self.jnp.asarray(self.trip_mask())
        self.J["prod"] = self.jnp.asarray(1.0 - self.laminar_mask().astype(float))
        jax = self.jax
        prim, wallv = self.prim, self._wall_values

        def phi_(q):
            w = prim(q)
            return self._limiter(w, self.gradients(w, wallv(w)), wallv(w))
        f = dict(
            res1=jax.jit(lambda q, wi, gm: self.residual(q, wi, gm, order=1)),
            res2=jax.jit(lambda q, wi, gm, ph: self.residual(q, wi, gm, order=2, phi_frozen=ph)),
            res2f=jax.jit(lambda q, wi, gm: self.residual(q, wi, gm, order=2)),
            jvp1=jax.jit(lambda q, v, wi, gm: jax.jvp(lambda qq: self.residual(qq, wi, gm, order=1), (q,), (v,))[1]),
            jvp2=jax.jit(lambda q, v, wi, gm, ph: jax.jvp(
                lambda qq: self.residual(qq, wi, gm, order=2, phi_frozen=ph), (q,), (v,))[1]),
            jvp2f=jax.jit(lambda q, v, wi, gm: jax.jvp(
                lambda qq: self.residual(qq, wi, gm, order=2), (q,), (v,))[1]),
            phi=jax.jit(phi_),
            grad=jax.jit(lambda w: self.gradients(w, wallv(w))),
            jac1=jax.jit(self._jac1_parts),
            jac1b=jax.jit(self._jac1_blocks),
        )
        self._fn_cache, self._fn_cache_key = f, key
        store[key] = f
        return f

    def local_dt(self, Q, cfl):
        w = np.asarray(self.prim(self.jnp.asarray(Q)))
        return self._local_dt_primitive(w, cfl)

    def _local_dt_primitive(self, w, cfl):
        a = np.sqrt(GAM * w[:, 3] / w[:, 0])
        lam = np.zeros(self.nc)
        un = np.abs(0.5 * ((w[self.iL, 1] + w[self.iR, 1]) * self.n_i[:, 0] +
                           (w[self.iL, 2] + w[self.iR, 2]) * self.n_i[:, 1]))
        aa = 0.5 * (a[self.iL] + a[self.iR])
        s = (un + aa) * self.A_i
        np.add.at(lam, self.iL, s)
        np.add.at(lam, self.iR, s)
        np.add.at(lam, self.cf, (np.abs(w[self.cf, 1] * self.n_f[:, 0] + w[self.cf, 2] * self.n_f[:, 1]) + a[self.cf]) * self.A_f)
        np.add.at(lam, self.cw, a[self.cw] * self.A_w)
        T = GAM * w[:, 3] / w[:, 0]
        mu = self.mu_inf * T**1.5 * (1 + SUTH) / (T + SUTH)
        if w.shape[1] == 6:                       # SST: νt = k/ω
            nut = np.maximum(w[:, 4], 0) * self.k_ref / (self.om_ref * np.exp(np.minimum(w[:, 5], 60.0)))
        elif self.turbulent and w.shape[1] > 4:   # SA: νt = ν̃·fv1
            nt = np.maximum(w[:, 4], 0) * self.nu_inf
            X3 = (nt * w[:, 0] / mu) ** 3
            nut = nt * X3 / (X3 + CV1 ** 3)
        else:
            nut = 0.0 * mu
        lam += (self.dt_visc_c * max(4.0 / 3.0, GAM) * (mu / w[:, 0] / PR + nut / PRT)
                * self._dt_visc_area / self.vol)
        dt = cfl * self.vol / lam
        # SST: раньше 0,1 (как schedule_cflturb в FUN3D) — на подробной сетке поле k, ω подстраивалось
        # к новому углу очень медленно: NACA 0012, 0° → 2,5° за 200 итераций не сошлось, с 1 — за 139
        ct = self.cfl_turb if self.cfl_turb is not None else 1.0
        tb = getattr(self, "_tb", 1.0)
        if self.nv > 4 and tb != 1.0:
            ct = ct * tb
        if self.nv > 4 and (ct != 1.0 or (self.nv == 7 and self.aft_n_dt != 1.0)):
            dt = np.repeat(dt[:, None], self.nv, 1)     # (nc, nv): у уравнений турбулентности — свой шаг
            dt[:, 4:] *= ct
            if self.nv == 7:
                # ñ: уравнение почти линейно по ñ (источник — от течения), шаг можно брать много
                # больше: ñ переносится вдоль тонкого слоя, и при общем CFL ~200 установление
                # огибающей по пластине требовало тысяч итераций
                dt[:, 5] *= self.aft_n_dt
        return dt

    def forces(self, Q, alpha, *, include_hinges=False):
        w = np.asarray(self.prim(self.jnp.asarray(Q)))
        return self._forces_primitive(w, alpha, include_hinges=include_hinges)

    def _forces_primitive(self, w, alpha, *, include_hinges=False):
        g = np.asarray(self._fns()["grad"](self.jnp.asarray(w)))
        cw, n, A, dn = self.cw, self.n_w, self.A_w, self.dn_w
        ww = w[cw]
        pw = ww[:, 3] + np.sum(g[cw, 3] * self.r_w, 1)
        T = GAM * ww[:, 3] / ww[:, 0]
        mu = self.mu_inf * T**1.5 * (1 + SUTH) / (T + SUTH)
        # касательное напряжение по разности «центр − стенка»
        ut = ww[:, 1] * (-n[:, 1]) + ww[:, 2] * n[:, 0]
        tau = mu * ut / dn                       # вдоль t = (−ny, nx)
        q = 0.5 * self.mach**2
        # сила на тело: давление действует по нормали грани (в тело), трение — по направлению течения у стенки
        fxp = (pw - 1 / GAM) * n[:, 0] * A
        fyp = (pw - 1 / GAM) * n[:, 1] * A
        fxv = tau * (-n[:, 1]) * A
        fyv = tau * n[:, 0] * A
        a = np.radians(alpha)
        c = self.chord
        Lp = (-fxp * np.sin(a) + fyp * np.cos(a)).sum() / (q * c)
        Dp = (fxp * np.cos(a) + fyp * np.sin(a)).sum() / (q * c)
        Lv = (-fxv * np.sin(a) + fyv * np.cos(a)).sum() / (q * c)
        Dv = (fxv * np.cos(a) + fyv * np.sin(a)).sum() / (q * c)
        xm = self.fc_w[:, 0] - self.xref[0]
        ym = self.fc_w[:, 1] - self.xref[1]
        cm = -((xm * (fyp + fyv) - ym * (fxp + fxv)).sum()) / (q * c**2)
        cp = (pw - 1 / GAM) / q
        cf = tau / q
        per = []
        # признак турбулентного слоя у стенки: ν̃/(κ u_τ y) ≈ 1 в турбулентном, ≈ 0 в ламинарном
        gam_w = None
        if w.shape[1] > 6:
            ut = np.sqrt(np.abs(tau) / ww[:, 0])
            gam_w = ww[:, 4] * self.nu_inf / (KAP * dn * ut + 1e-30)
            gam_w = np.where(ww[:, 4] > 0.02, gam_w, 0.0)
        for b in range(int(self.body_w.max()) + 1):
            k = self.body_w == b
            per.append(dict(x=self.fc_w[k, 0], y=self.fc_w[k, 1], cp=cp[k], cf=cf[k],
                            gam=None if gam_w is None else gam_w[k],
                            cl=float(((-(fxp + fxv) * np.sin(a) + (fyp + fyv) * np.cos(a))[k]).sum() / (q * c)),
                            cd=float((((fxp + fxv) * np.cos(a) + (fyp + fyv) * np.sin(a))[k]).sum() / (q * c))))
        result = dict(cl=Lp + Lv, cd=Dp + Dv, cdp=Dp, cdf=Dv, cm=cm, cp=cp, cf=cf, elements=per)
        if include_hinges and self.hinges:
            walls = self.m.face_nodes[self.m.face_tag == 1]
            segments = self.m.nodes[walls]
            pressure = integrate_hinge_loads(self.hinges, segments, self.body_w, np.column_stack((fxp, fyp)) / q)
            friction = integrate_hinge_loads(self.hinges, segments, self.body_w, np.column_stack((fxv, fyv)) / q)
            result.update(hinge_moments=[p + f for p, f in zip(pressure, friction)],
                          hinge_pressure=pressure, hinge_friction=friction)
        return result

    # ------------------------------------------------------------------
    def solve(self, alpha, Q0=None, max_iter=300, tol=1e-7, cfl0=None, cfl_max=None, first_order_iters=None,
              verbose=False, callback=None, gmres_tol=None, gmres_iter=60, conv=None, control=None, alpha0=None):
        """Установление до выполнения критерия conv (Convergence; по умолчанию —
        self.conv) или до max_iter итераций Ньютона. control — RansControl.
        alpha0 — угол, при котором получено начальное поле Q0: скорость вдали от
        тел поворачивается на α − α0 (у стенок — меньше), иначе внешнее поле
        «узнаёт» о новом угле только через десятки итераций."""
        from contextlib import ExitStack
        with ExitStack() as cleanup:
            return self._solve(alpha, Q0, max_iter, tol, cfl0, cfl_max, first_order_iters,
                               verbose, callback, gmres_tol, gmres_iter, conv, control, alpha0,
                               cleanup=cleanup)

    def _solve(self, alpha, Q0=None, max_iter=300, tol=1e-7, cfl0=None, cfl_max=None, first_order_iters=None,
              verbose=False, callback=None, gmres_tol=None, gmres_iter=60, conv=None, control=None, alpha0=None, *, cleanup):
        crit = conv or self.conv
        gmres_tol = self.gmres_tol if gmres_tol is None else gmres_tol
        if self.lam_xtr_table:
            self.lam_xtr = lam_xtr_at(self.lam_xtr_table, alpha)
        if self.lam_xtr is not None and Q0 is None and self.nv == 5:
            # переход по вязкому методу с холодного старта: сначала полностью турбулентное решение,
            # потом — с ламинарной областью. С однородного потока сразу с ламинарной областью
            # слой отрывался и расчёт застревал в отрывном решении (NLF(1)-0416, α 0: Cl ≈ 0 при
            # 0,49; из турбулентного — 57 итераций)
            lx, tb = self.lam_xtr, self.lam_xtr_table
            self.lam_xtr, self.lam_xtr_table = None, None
            try:
                r0 = self.solve(alpha, None, max_iter, tol, cfl0, cfl_max, first_order_iters, verbose, callback,
                                gmres_tol, gmres_iter, conv, control, alpha0)
            finally:
                self.lam_xtr, self.lam_xtr_table = lx, tb
            if verbose:
                print(f"  турбулентное решение: Cl {r0.cl:.4f}, {r0.status} — включаю ламинарную область "
                      f"до x/c {lx[0]:.3f} (верх) / {lx[1]:.3f} (низ)", flush=True)
            r = self.solve(alpha, r0.state, max_iter, tol, None, cfl_max, first_order_iters, verbose, callback,
                           gmres_tol, gmres_iter, conv, control, alpha)
            r.iterations += r0.iterations
            return r
        if self.sst and Q0 is None and self.turbulent and self.sst_sa_start:
            # k-ω SST с однородного потока: турбулентность развивается из k∞ десятки итераций
            # (течение почти ламинарное, Cl колеблется) — сначала SA (с теми же настройками),
            # затем SST от её вихревой вязкости (_turb_from: k = νt·Ω/a1, ω = Ω/a1)
            chi_inf = self.chi_inf
            if self.sst_tu_percent is not None or self.sst_viscosity_ratio is not None:
                self.sst_inlet_coefficients()         # проверить полную пару до изменения модели
                from .sst_inlet import sa_chi_for_viscosity_ratio
                self.chi_inf = sa_chi_for_viscosity_ratio(self.sst_viscosity_ratio, CV1)
            self.turb_model = "sa"
            _stage(control, alpha, "этап: модель SA (разгон перед k-ω SST)")
            try:
                r0 = self.solve(alpha, None, max_iter, tol, cfl0, cfl_max, first_order_iters, verbose, callback,
                                gmres_tol, gmres_iter, conv, control, alpha0)
            finally:
                self.turb_model = "sst"
                self.chi_inf = chi_inf
                if hasattr(self, "_bilu"):
                    del self._bilu
            if verbose:
                print(f"  решение SA: Cl {r0.cl:.4f}, {r0.status} — продолжаю моделью k-ω SST", flush=True)
            if control is not None and getattr(control, "stop", False):
                return r0
            _stage(control, alpha, f"этап: k-ω SST (от решения SA, {self.nc} ячеек)")
            r = self.solve(alpha, r0.state, max_iter, tol, None, cfl_max, 0, verbose, callback,
                           gmres_tol, gmres_iter, conv, control, alpha)
            r.iterations += r0.iterations
            return r
        timing_meta = None
        if control is not None and getattr(control, "timing", False) and control.monitor is not None:
            phase_started = perf_counter()
            timing_meta = dict(alpha=float(alpha), model=str(self.turb_model), cells=int(self.nc),
                               coarse=bool(getattr(self, "_timing_coarse", False)),
                               ilu_fill=int(self.prec_fill), re=float(self.re))
        cfl0 = self.cfl_start if cfl0 is None else cfl0
        cfl_max = self.cfl_limit if cfl_max is None else cfl_max
        if self.sst:
            cfl_max = min(cfl_max, self.sst_cfl_max)
        adaptive = None
        if self.cfl_mode == "adaptive" and not self.transition:
            cfl0 = min(cfl0, cfl_max)
            adaptive = _AdaptiveCFL(cfl0, self.cfl_growth, gmres_iter)
        if timing_meta is not None:
            timing_meta["cfl_mode"] = "grow" if self.cfl_mode == "adaptive" and adaptive is None else self.cfl_mode
        cfl_max_full = cfl_max
        if self.transition:          # переход: большой шаг заставляет точку перехода «прыгать»
            cfl_max = min(cfl_max, self.aft_cfl_max)
            # продолжение расчёта кусками (сохранение каждые N итераций): предел CFL и наибольшая
            # невязка — с прошлого куска, иначе предел каждый раз сбрасывался к 300 и CFL не рос
            if Q0 is not None and self.aft_state.get("cap"):
                cfl_max = min(cfl_max_full, max(cfl_max, float(self.aft_state["cap"])))
        # переход: пока фронт перехода формируется, невязка законно растёт на порядки
        # (турбулентный клин), а откат «к наименьшей невязке» возвращал ламинарное поле —
        # переход не возникал. Откат и отмена шага — только при NaN и росте в aft_rollback раз
        rb_factor = max(self.rollback_factor, self.aft_rollback) if self.transition else self.rollback_factor
        st_reject = max(self.step_reject, self.aft_rollback) if self.transition else self.step_reject
        first_order_iters = self.first_order if first_order_iters is None else first_order_iters
        import scipy.sparse.linalg as spla
        jax, jnp = self.jax, self.jnp
        winf = self.freestream(alpha)
        winf_j = jnp.asarray(winf)
        self.alpha_rad = np.radians(alpha)
        if Q0 is None:
            # Только для холодного старта. Не подставляем Q0: разгон первым порядком
            # и другие правила холодного пуска должны действовать и для потенциала.
            w0 = np.tile(winf, (self.nc, 1))
            if self.initialization == "potential":
                from .rans_initialization import potential_direction_velocity
                _stage(control, alpha, "этап: потенциальная инициализация")
                try:
                    w0[:, 1:3] = potential_direction_velocity(self.m, np.asarray(winf[1:3]))
                except ValueError as exc:
                    raise ValueError(f"Потенциальная инициализация: {exc}. "
                                     "Проверьте сетку или выберите «Набегающий поток».") from exc
            elif self.initialization != "freestream":
                raise ValueError(f"Неизвестная инициализация: {self.initialization}")
            # То же затухание у стенки, что и у прежнего начального поля.
            f = np.clip(self.wall_d / (0.02 * self.chord), 0, 1)[:, None]
            w0[:, 1:3] *= f
            Q = np.asarray(self.cons(jnp.asarray(w0)))
        else:
            Q = self._convert_state(np.array(Q0, float), winf)
            if alpha0 is not None and abs(float(alpha) - float(alpha0)) > 1e-12:
                Q = self._rotate_state(Q, float(alpha) - float(alpha0))
        nv = self.nv
        F_ = self._fns()
        res1, jvp1, phi_fn = F_["res1"], F_["jvp1"], F_["phi"]
        phi = None                                    # «замороженный» ограничитель (при застое невязки)
        from .bilu import block_ilu_type, validate_native_ilu_threads
        native_requested = bool(self.native_ilu) and self.prec == "ilu"
        cpu64 = native_requested and jax.config.jax_enable_x64 and jax.default_backend() == "cpu"
        threads = validate_native_ilu_threads(self.native_ilu_threads) if native_requested else 1
        if threads > 1 and not cpu64:
            raise ValueError("Несколько потоков нативного ILU поддерживаются только на CPU в FP64.")
        if self.local_ilu:
            if not (native_requested and cpu64 and threads >= 2 and not self.prec_wall_lines):
                raise ValueError("Локальный ILU требует нативный ILU (CPU, FP64), от 2 потоков, без пристеночной ILU-поправки.")
            from .domain_ilu_experiment import DomainILU
            r_, c_ = self._jac1_pattern()
            self.__dict__.pop("_bilu", None)
            self._tri = None
            factorizer = DomainILU(self.m.centroid, r_, c_, nv, int(self.prec_fill), threads, overlap=1)
            cleanup.callback(factorizer.close)
            ilu_backend, effective_threads = "experimental-domain-ILU", threads
        else:
            if threads > 1:
                from .bilu import NativeBlockILU
                ilu_type = NativeBlockILU
            else:
                ilu_type = block_ilu_type(nv, native=(native_requested and cpu64))
            use_native = getattr(ilu_type, "native", False)
            if (not hasattr(self, "_bilu") or self._bilu.fill != int(self.prec_fill) or self._bilu.k != nv
                    or getattr(self._bilu, "native", False) != use_native
                    or getattr(self._bilu, "threads", 1) != threads):
                r_, c_ = self._jac1_pattern()
                opts = dict(threads=threads) if use_native else {}
                self._bilu = ilu_type(self.nc, r_, c_, k=nv, fill=int(self.prec_fill), **opts)
                self._tri = None
            if self.jax_trisolve and not use_native:
                if getattr(self, "_tri", None) is None:
                    from .bilu import JaxTriSolve
                    self._tri = JaxTriSolve(self._bilu)
            else:
                self._tri = None
            ilu_backend = ("lu" if self.prec == "lu" else "native-float64" if use_native
                           else "jax" if self._tri is not None else "numpy")
            schedule = getattr(self._bilu, "parallel_schedule", None)
            effective_threads = schedule[0] if schedule else 1
            factorizer = self._tri if self._tri is not None else self._bilu
        if timing_meta is not None:
            timing_meta.update(ilu_backend=ilu_backend, native_requested=native_requested,
                               native_ilu_threads=effective_threads, native_ilu_threads_requested=threads)
        if self.prec_wall_lines and self.prec == "ilu":
            from .wall_lines import WallLineCorrection
            factorizer = WallLineCorrection(factorizer, self.m, self._jac1_pattern(), nv, use_native)
        ilu_state = None                              # (итерация, CFL, порядок) последнего разложения ILU
        # опорная невязка критерия сходимости — невязка однородного набегающего потока
        # при этом угле (не зависит от того, откуда начат расчёт: поляра и отдельная
        # точка сходятся до одного и того же уровня)
        w_fs = np.tile(winf, (self.nc, 1))
        w_fs[:, 1:3] *= np.clip(self.wall_d / (0.02 * self.chord), 0, 1)[:, None]
        R_fs = np.asarray(F_["res2f"](self.cons(jnp.asarray(w_fs)), winf_j, jnp.asarray(0.0)))
        rfs_eq = np.sqrt(np.mean((R_fs / self.vol[:, None]) ** 2, 0))
        self._eq_w = self._eq_weights(rfs_eq)
        r_fs = float((self._eq_w * rfs_eq).sum())
        from .residual_window import ResidualWindow
        window = ResidualWindow(self._eq_w, r_fs, crit.orders)
        refine_hook = getattr(self, "_refine_hook", None)
        refine_requested = False
        warm = Q0 is not None
        # старт от соседнего угла: первые итерации невязка мала (у тела поле ещё прежнее), потом
        # законно растёт в десятки–сотни раз, пока поле перестраивается. Запоминать эти первые
        # итерации как «лучшее состояние» нельзя: откат возвращал к самому началу (NACA 0012, SST,
        # 0° → 10°: откат к итерации 1 на 57-й, CFL → 5, и так по кругу, затем дробление угла).
        # «Лучшее» запоминается только после пика невязки: она выросла хотя бы в 5 раз от первой
        # и с наибольшей прошло ≥ 5 итераций (сначала невязка ещё немного падает — первый «пик»
        # был ложным), или после 40-й итерации
        turning = warm and alpha0 is not None and abs(float(alpha) - float(alpha0)) > 1e-12
        peak = [0.0, 0, None]                         # наибольшая невязка, её итерация, первая невязка
        if warm and self.vortex_bc:
            # циркуляция для вихревой поправки на внешней границе — сразу по начальному полю
            # (иначе первые итерации идут с Γ = 0, граница «дёргается» и невязка скачет)
            self.gamma_vortex = 0.5 * self.forces(Q, alpha)["cl"] * self.mach * self.chord
        prev = None                                   # (Q, невязка, порядок) до последнего шага
        last_step_cfl = cfl0
        n_rej = 0
        ok_streak = 0                                 # принятых шагов подряд
        n_tiny = 0                                    # итераций подряд с шагом, урезанным почти до нуля
        hist = []
        r0 = None
        cfl = cfl0
        self._cfl_target, self._cfl_pen = None, 1.0
        if self.cfl_mode == "formula":            # проверка формулы до расчёта и CFL первой итерации
            cfl = min(cfl_max, cfl_formula(self.cfl_formula, n=0, orders=0.0, res=1.0, dres=1.0, cfl=cfl0))
        self._last_ok, self._last_lin = True, 0.0
        # Журнал попыток остаётся полным для диагностики и правил CFL.
        # Сходимость проверяется на начальном поле и последовательности
        # изменившихся полей, прошедших проверку невязки на следующей попытке.
        o2, fh = [], []
        pending_step = False
        accepted_it = []
        accepted_order = None
        accepted_baseline = True
        accepted_peak = 0.0
        lu, lu_it = None, 0
        H = dict(it=[], res=[], rn=[], cl=[], cd=[], cfl=[])
        events = []                                   # (итерация, событие, невязка, худшие ячейки)
        # при смене угла до пика невязки «лучшее» — начальное поле с бесконечной невязкой:
        # к нему возвращает только NaN, а не рост невязки
        best = dict(rn=np.inf, Q=Q.copy() if turning else None, it=0, cfl=cfl0, order=0)
        self._tb = 1.0                                # текущий множитель шага турбулентности
        first_until = 0
        n_back = 0
        R = None
        conv = False
        status = ""
        outcome = RansOutcome.ITERATION_LIMIT
        it = 0

        def worst_cells(Rm, k=8):
            rc = np.sqrt(np.sum((Rm / self.vol[:, None]) ** 2, 1))
            rc = np.where(np.isfinite(rc), rc, np.inf)
            return [int(i) for i in np.argsort(-rc)[:k]]

        def field_diagnostics(history, state, forces):
            # Карта и нормы относятся к возвращаемому Q. Используется заданный
            # пространственный порядок с ограничителем и циркуляцией от этого поля.
            final_residual = res1 if self.order == 1 else F_["res2f"]
            gamma = 0.5 * forces["cl"] * self.mach * self.chord if self.vortex_bc else 0.0
            final_R = np.asarray(final_residual(jnp.asarray(state), winf_j, jnp.asarray(gamma)))
            squared = (final_R / self.vol[:, None]) ** 2
            rc = np.sqrt(np.sum(squared, axis=1))
            history["final_order"] = self.order
            history["final_res"] = np.sqrt(np.mean(squared, axis=0))
            history["final_rn"] = float((self._eq_w * history["final_res"]).sum())
            history["res_cell"] = np.where(np.isfinite(rc), rc, np.nan).astype(np.float32)
            history["worst"] = worst_cells(final_R)

        if timing_meta is not None:
            prep_seconds = perf_counter() - phase_started
            pause_seconds = 0.0
            attempt_started = None
            attempt_seconds = []
            linear_attempt = None
            linear_samples = []
            costs = dict(assembly=0., factor=0., apply=0., matvec=0., orthogonalization=0.,
                         factorizations=0, ilu_failures=0, gmres_failures=0, invalid_updates=0,
                         cancellations=0, gmres_steps=0, retries=0, retry_steps=0)
            if self.right_prec:  # SciPy uses its own Arnoldi implementation.
                costs["orthogonalization"] = None

            def finish_timing_attempt():
                nonlocal attempt_started, linear_attempt
                if attempt_started is None:
                    return
                elapsed = perf_counter() - attempt_started
                attempt_seconds.append(elapsed)
                attempt_started = None
                if linear_attempt is not None:
                    linear_attempt["iteration_seconds"] = elapsed
                    linear_samples.append(linear_attempt)
                    linear_attempt = None

            def timing_snapshot():
                return dict(timing_meta, seconds=perf_counter() - phase_started - pause_seconds,
                            prep_seconds=prep_seconds, costs=costs.copy(), rollbacks=n_back,
                            accepted_steps=len(accepted_it),
                            iteration_seconds=attempt_seconds[-1] if attempt_seconds else None,
                            completed=len(attempt_seconds),
                            linear_last=linear_samples[-1] if linear_samples else None,
                            linear_windows=_linear_timing_windows(linear_samples))

        recovery = getattr(self, "_recovery", None)
        if recovery:
            target, model, transition, every, deliver = recovery
            # Exclude intermediate angles, SA warm-up for SST, and the turbulent
            # precursor of a prescribed transition calculation.
            if (alpha != target or self.turb_model != model or (self.lam_xtr is not None) != transition):
                recovery = None

        for it in range(1, max_iter + 1):
            # На входе завершилась предыдущая попытка, включая отмену или сбой GMRES.
            if timing_meta is not None:
                finish_timing_attempt()
            if control is not None:
                if control.pause and not control.stop:
                    if timing_meta is not None:
                        pause_started = perf_counter()
                    if control.monitor is not None:
                        control.monitor(dict(alpha=alpha, it=it, event="пауза"))
                    import time as _time
                    while control.pause and not control.stop:
                        _time.sleep(0.2)
                    if control.monitor is not None and not control.stop:
                        control.monitor(dict(alpha=alpha, it=it, event="продолжение"))
                    if timing_meta is not None:
                        pause_seconds += perf_counter() - pause_started
                v_ = control.cfl_set
                if v_ is not None and float(v_) > 0:
                    control.cfl_set = None
                    cfl = float(v_)
                    self.cfl_hold_value = cfl if control.cfl_hold else None
                    if adaptive is not None:
                        adaptive = _AdaptiveCFL(cfl0, self.cfl_growth, gmres_iter)
                    events.append((it, f"CFL вручную = {cfl:.3g}" + (" (держать)" if control.cfl_hold else ""),
                                   np.nan, []))
                    if control.monitor is not None:
                        control.monitor(dict(alpha=alpha, it=it, event=f"CFL вручную = {cfl:.3g}"
                                             + (", держать" if control.cfl_hold else ", дальше — по правилу")))
                sk, st = bool(control.skip), bool(control.stop)
                if sk or st:
                    status = "остановлено" if st else "принято вручную"
                    outcome = RansOutcome.STOPPED if st else RansOutcome.MANUAL
                    control.skip = False
                    break
                f_ = float(control.cfl_factor)
                if f_ != 1.0:
                    cfl = max(1.0, cfl * f_)
                    if adaptive is not None:
                        adaptive.clear()
                    if getattr(self, "cfl_hold_value", None) is not None:
                        self.cfl_hold_value = cfl
                    control.cfl_factor = 1.0
                    events.append((it, f"CFL вручную → {cfl:.3g}", np.nan, []))
            if timing_meta is not None:
                attempt_started = perf_counter()
            auto_cfl = adaptive if getattr(self, "cfl_hold_value", None) is None else None
            order = 1 if (it <= first_order_iters and Q0 is None) or it <= first_until else self.order
            if order != accepted_order:
                accepted_order = order
                window.reset(order)
                accepted_baseline = True
                accepted_peak = 0.0
                o2.clear()
                fh.clear()
                ok_streak = 0
            if (order == 2 and getattr(self, "_prev_order", order) == 1 and self.cfl_reset_on_order
                    and getattr(self, "cfl_hold_value", None) is None):
                # переход с 1-го на 2-й порядок — заново с начального CFL: поле первого порядка
                # (толстый пограничный слой) ещё сильно меняется, и при CFL ~ 10² на С-блоке
                # (NACA 0012, α = 0, 74 тыс. ячеек) расчёт раскачивался; с тёплого старта при CFL 5
                # тот же случай сходится за 52 итерации
                cfl = cfl0
                ilu_state = None
                if auto_cfl is not None:
                    auto_cfl.clear()
            self._prev_order = order
            if order == 1:
                resf, jvpf = res1, jvp1
            elif phi is None:
                resf, jvpf = F_["res2f"], F_["jvp2f"]
            else:
                resf = lambda q, wi, gm_: F_["res2"](q, wi, gm_, phi)              # noqa: E731
                jvpf = lambda q, v, wi, gm_: F_["jvp2"](q, v, wi, gm_, phi)       # noqa: E731
            Qj = jnp.asarray(Q)
            gm = jnp.asarray(self.gamma_vortex if self.vortex_bc else 0.0)
            R = np.asarray(resf(Qj, winf_j, gm))
            density = R / self.vol[:, None]
            req = np.sqrt(np.mean(density ** 2, 0))
            rn = float((self._eq_w * req).sum())
            # --- защита от развала: откат к состоянию с наименьшей невязкой
            manual = control is not None and control.rollback
            if manual:
                control.rollback = False
            if best["order"] != order:                    # смена порядка — своя шкала невязки
                best.update(rn=np.inf, order=order)
            # у тёплого старта невязка сначала мала и растёт, пока поле подстраивается
            # под новый угол, — это не развал (первые 8 итераций не проверяются)
            blowup = (not np.isfinite(rn)) or (self.rollback_auto and rn > rb_factor * best["rn"]
                                               and it - best["it"] >= 3 and not (warm and it <= 8))
            if (blowup or manual) and best["Q"] is not None:
                window.reset(order)
                pending_step = False
                accepted_baseline = True
                accepted_peak = 0.0
                o2.clear()
                fh.clear()
                ok_streak = 0
                n_back += int(not manual)
                self._tb = 1.0
                why = "вручную" if manual else ("NaN" if not np.isfinite(rn) else
                                                  f"невязка ×{rn / best['rn']:.3g} от наименьшей")
                restart_cfl = max(cfl0, min(cfl, best["cfl"]) * 0.1)
                if auto_cfl is not None and not manual:
                    restart_cfl = auto_cfl.retry(last_step_cfl, 0.1, best["cfl"])
                events.append((it, f"откат к итерации {best['it']} ({why})", rn, worst_cells(R)))
                if verbose:
                    print(f"  it {it:4d}: откат к итерации {best['it']} ({why}), CFL → "
                          f"{restart_cfl:.3g}", flush=True)
                if control is not None and control.monitor is not None:
                    control.monitor(dict(alpha=alpha, it=it, event=f"откат к итерации {best['it']} ({why})"))
                if n_back > self.max_rollbacks:
                    Q = best["Q"].copy()
                    status = f"неустойчиво: {n_back - 1} откатов не помогли (сохранено лучшее состояние)"
                    outcome = RansOutcome.FAILED
                    break
                Q = best["Q"].copy()
                ilu_state = None
                cfl = restart_cfl
                prev = None
                if auto_cfl is not None and manual:
                    auto_cfl.clear()
                first_until = it + (self.rollback_first_order if not np.isfinite(rn) else 0)
                phi = None
                best.update(rn=np.inf, it=it)
                continue
            # отмена неудачного шага: невязка выросла в step_reject раз — вернуть поле,
            # уменьшить CFL и повторить (без отката к «лучшему» и без первого порядка)
            if (self.rollback_auto and prev is not None and prev[2] == order and n_rej < self.max_rejects
                    and (not np.isfinite(rn) or rn > st_reject * prev[1])
                    and not (warm and it <= 8) and not manual):
                pending_step = False
                ok_streak = 0
                n_rej += 1
                if timing_meta is not None:
                    costs["cancellations"] += 1
                ilu_state = None
                Q = prev[0].copy()
                jump = rn / max(prev[1], 1e-300)
                if auto_cfl is not None:
                    cfl = auto_cfl.retry(last_step_cfl, 0.3)
                    prev = None
                else:
                    if self.sst and adaptive is None:
                        # SST: потолок CFL этого угла — половина CFL неудачного шага (иначе «пила»).
                        cfl_max = max(4.0 * cfl0, 0.5 * cfl)
                    cfl = max(cfl0, cfl * 0.3)
                events.append((it, f"шаг отменён (невязка ×{jump:.3g}), CFL → {cfl:.3g}", rn, []))
                if verbose:
                    print(f"  it {it:4d}: шаг отменён (невязка ×{jump:.3g}), CFL → {cfl:.3g}", flush=True)
                if control is not None and control.monitor is not None:
                    control.monitor(dict(alpha=alpha, it=it, event=f"шаг отменён, CFL → {cfl:.3g}"))
                continue
            if not np.isfinite(rn):
                window.reset(order)
                status = "расходится"
                outcome = RansOutcome.FAILED
                break
            n_rej = 0
            new_state = pending_step or accepted_baseline
            # Не учитываем стартовое поле, повторы без шага и первый замер
            # после смены порядка, когда поправка вычислена по прежней схеме.
            observed = pending_step and prev is not None and prev[2] == order
            if observed:
                window.append(density)
            del density
            if pending_step:
                accepted_it.append(it)
            ok_streak = ok_streak + 1 if pending_step else 0
            pending_step = False
            accepted_baseline = False
            # долго без отмен у потолка — потолок выше: ×2 за 10 удачных шагов (с ×1,5 за 25 — ступеньки:
            # механизация, α 0°, после отмен в начале потолок ~30 возвращался к 3000 ~250 итераций,
            # невязка всё это время падала медленно, 400 итераций на угол)
            if adaptive is None and self.sst and ok_streak >= 10 and cfl >= 0.9 * cfl_max and cfl_max < cfl_max_full:
                cfl_max = min(cfl_max_full, 2.0 * cfl_max)
                ok_streak = 0
            if peak[2] is None:
                peak[2] = rn
            if rn > peak[0]:
                peak[:2] = [rn, it]
            past_peak = (peak[0] >= 5.0 * peak[2] and it - peak[1] >= 5) or it > 40
            if rn < 0.95 * best["rn"] and (not turning or past_peak):
                best.update(rn=rn, Q=Q.copy(), it=it, cfl=cfl, order=order)
            if r0 is None or (order == 2 and len(hist) and hist[-1][1] == 1):
                r0 = rn
            hist.append((rn, order))
            w = np.asarray(self.prim(Qj))
            fr_ = self._forces_primitive(w, alpha)
            for k_, v_ in (("it", it), ("res", req), ("rn", rn), ("cl", fr_["cl"]), ("cd", fr_["cd"]),
                           ("cfl", cfl)):
                H[k_].append(v_)
            if order == 2:
                self._rref = max(getattr(self, "_rref", 0.0), rn)
            if control is not None and control.monitor is not None:
                info = dict(alpha=alpha, it=it, res=req, rn=rn, cl=fr_["cl"], cd=fr_["cd"], cfl=cfl,
                            rref=getattr(self, "_rref", rn), order=order, r_fs=r_fs, lin=self._last_lin)
                if timing_meta is not None:
                    # Невязка приходит до линейного решения. Показываем время уже завершённой попытки.
                    info["timing"] = timing_snapshot()
                control.monitor(info)
            accept_outcome = None
            accept_limit = None
            if order == 2 and (rn == 0.0 or rn < tol * r0):
                accept_outcome, accept_limit = RansOutcome.CONVERGED, tol * r0
            elif order == 2 and new_state:
                fh.append((fr_["cl"], fr_["cd"]))
                o2.append(rn)
                accepted_peak = max(accepted_peak, rn)
                rref = r_fs
                stalled = len(o2) > 60 and min(o2[-30:]) > 0.5 * min(o2[:-30])

                def steady(win, tol_cl, tol_cd):
                    if len(fh) <= win:
                        return False
                    cls = [f[0] for f in fh[-win - 1:]]
                    cds = [f[1] for f in fh[-win - 1:]]
                    return (max(cls) - min(cls) < tol_cl * max(0.2, abs(fh[-1][0]))
                            and max(cds) - min(cds) < tol_cd)
                hold = max(1, int(crit.hold))
                lvl = 10.0 ** (-crit.orders) * rref
                # у тёплого старта (от соседнего угла) невязка с самого начала мала —
                # возмущение только во внешнем поле, а масштаб r_fs задают пристеночные
                # ячейки; поэтому ещё нужно падение от наибольшей невязки этого расчёта
                own = accepted_peak
                dropped = (not warm) or rn <= 1e-2 * own
                if (len(o2) >= hold and max(o2[-hold:]) <= lvl and dropped
                        and steady(hold, crit.cl_tol, crit.cd_tol)):
                    accept_outcome, accept_limit = RansOutcome.CONVERGED, lvl
                # глубокое падение невязки (Ньютон сошёлся) — ждать hold итераций незачем
                elif (len(o2) >= 8 and max(o2[-3:]) <= 10.0 ** (-1.5) * lvl and rn <= 1e-3 * own
                      and steady(3, crit.cl_tol, crit.cd_tol)):
                    accept_outcome, accept_limit = RansOutcome.CONVERGED, min(10.0 ** (-1.5) * lvl, 1e-3 * own)
                elif (crit.stall_ok and len(o2) > 40 and stalled and rn < 10.0 ** (1.0 - crit.orders) * rref
                      and steady(max(hold, 30), crit.cl_tol, crit.cd_tol)):
                    accept_outcome, accept_limit = RansOutcome.FORCES_STABLE, 10.0 ** (1.0 - crit.orders) * rref
                # невязка упала на 2,5 порядка от наибольшей за расчёт и дальше не падает (остаток —
                # в нескольких ячейках у кромки), а Cl и Cd 40 итераций стоят в пределах допуска —
                # точка сошлась (как остановка по мониторам сил во Fluent). NACA 0012, SST, α 0:
                # Cd 0,00829 с ~100-й итерации, невязка застряла на 10⁻³ от начальной
                elif (crit.stall_ok and len(o2) > 60 and stalled and rn < 10.0 ** -2.5 * own
                      and steady(max(hold, 40), crit.cl_tol, crit.cd_tol)):
                    accept_outcome, accept_limit = RansOutcome.FORCES_STABLE, 10.0 ** -2.5 * own
                # застой невязки при почти установившихся силах — заморозить ограничитель
                # («дребезг» ограничителя в нескольких ячейках не даёт невязке падать)
                elif (self.freeze_limiter and phi is None and self.limiter_k > 0 and self.limiter_zone != "off" and stalled
                      and steady(30, 0.005, 1e-3)):
                    phi = phi_fn(Qj)
                    if verbose:
                        print(f"  it {it:4d}: невязка застряла на {rn:.2e} — ограничитель заморожен", flush=True)
            if accept_outcome is not None:
                # Приёмка использует полную схему и циркуляцию от того же поля,
                # что и карта невязки сохранённого результата.
                gamma = 0.5 * fr_["cl"] * self.mach * self.chord if self.vortex_bc else 0.0
                if phi is not None or gamma != float(gm):
                    checked = np.asarray(F_["res2f"](Qj, winf_j, jnp.asarray(gamma)))
                    eq = np.sqrt(np.mean((checked / self.vol[:, None]) ** 2, axis=0))
                    check_rn = float((self._eq_w * eq).sum())
                    if not np.isfinite(check_rn) or check_rn > accept_limit:
                        reason = "приёмка отложена: невязка на полной схеме выше допуска"
                        events.append((it, reason, check_rn, []))
                        if control is not None and control.monitor is not None:
                            control.monitor(dict(alpha=alpha, it=it, event=reason))
                        phi = None
                        self.gamma_vortex = gamma
                        window.reset(order)
                        accepted_baseline = True
                        accepted_peak = 0.0
                        o2.clear()
                        fh.clear()
                        best.update(rn=np.inf, it=it)
                        prev, ilu_state, lu = None, None, None
                        ok_streak = 0
                        if auto_cfl is not None:
                            auto_cfl.clear()
                        continue
                conv = True
                outcome = accept_outcome
                status = "сошлось" if outcome == RansOutcome.CONVERGED else "принято по силам (невязка застряла)"
                break
            if recovery and observed and order == 2 and len(accepted_it) % every == 0:
                # Take a detached FP64 copy before constructing the next update.
                saved = {k: np.asarray(v) for k, v in H.items()}
                saved.update(events=list(events), accepted_it=np.asarray(accepted_it, dtype=np.int64),
                             rref=float(self._rref), r_fs=r_fs, ilu_backend=ilu_backend,
                             outcome=RansOutcome.STOPPED.value, recovery=True)
                loads = self._forces_primitive(w, alpha, include_hinges=True) if self.hinges else fr_
                field_diagnostics(saved, Q, loads)
                deliver(RansResult(alpha, loads["cl"], loads["cd"], loads["cdp"], loads["cdf"], loads["cm"],
                                   False, it, list(saved["rn"]), loads["elements"], Q.copy(),
                                   "контрольный снимок", saved, outcome=RansOutcome.STOPPED,
                                   hinge_moments=loads.get("hinge_moments", []),
                                   hinge_pressure=loads.get("hinge_pressure", []),
                                   hinge_friction=loads.get("hinge_friction", [])))
            # Переход на другую сетку возможен ровно в принятом состоянии Q.
            # Сначала проверяем сходимость. Ни одного дополнительного вызова
            # оператора для наблюдения невязки или подбора ячеек не требуется.
            if (refine_hook is not None and observed and order == 2 and window.full
                    and it < max_iter and not (control is not None and
                                               (control.stop or control.skip or control.rollback))):
                stats = window.summary()
                mask = stats["res_cell_mask"]
                if mask.any():
                    score = stats["res_cell_median"] * np.minimum(stats["res_cell_osc"], 2.)
                    if refine_hook(mask, score, it):
                        refine_requested = True
                        status = "принятое поле передано для локального сгущения сетки"
                        outcome = RansOutcome.STOPPED
                        break
            # CFL: по формуле пользователя или рост по уменьшению невязки (SER)
            if self.cfl_mode == "formula":
                dres = rn / max(hist[-2][0], 1e-300) if len(hist) >= 2 else 1.0
                target = cfl_formula(self.cfl_formula, n=it, orders=float(np.log10(max(hist[0][0], 1e-300)
                                                                                   / max(rn, 1e-300))),
                                     res=rn / max(hist[0][0], 1e-300), dres=dres, cfl=cfl)
                target = float(min(cfl_max, max(target, 1e-3)))
                if _cfl_recursive(self.cfl_formula):
                    # формула от текущего CFL (SER, SU2 v7) сама учитывает уменьшение после
                    # неудачного шага — без отдельного «штрафа»
                    self._cfl_target, self._cfl_pen, cfl = target, 1.0, target
                    target = None
            cfl_note = None
            if auto_cfl is not None:
                cfl, cfl_note = auto_cfl.next(cfl, cfl_max, rn, order)
            elif self.cfl_mode == "formula" and target is None:
                pass
            elif self.cfl_mode == "formula":
                # защита от развала (отмена шага, откат) уменьшает CFL — после неё CFL возвращается
                # к формуле постепенно (×1,25 за удачную итерацию)
                last = getattr(self, "_cfl_target", None)
                pen = getattr(self, "_cfl_pen", 1.0)
                if last is not None and cfl < 0.99 * last * pen:
                    pen = cfl / last
                pen = min(1.0, pen * 1.25) if getattr(self, "_last_ok", True) else pen
                self._cfl_target, self._cfl_pen = target, pen
                cfl = target * pen
            elif len(hist) >= 2 and hist[-2][1] == order:
                if self.cfl_mode == "fixed":
                    # как постоянное число Куранта во Fluent (coupled, 50–200): рост до
                    # cfl_limit, дальше без изменений; уменьшение — только при неудаче шага
                    ok_ = getattr(self, "_last_ok", True)
                    cfl = min(cfl_max, cfl * self.cfl_growth) if ok_ and rn < 3.0 * hist[-2][0] \
                        else max(cfl0, 0.5 * cfl)
                elif self.cfl_mode == "ser":
                    cfl = min(cfl_max, max(cfl0, cfl * min(2.0, (hist[-2][0] / rn) ** 1.0)))
                else:                                   # рост, пока шаги удаются
                    ok_ = getattr(self, "_last_ok", True)
                    lin_ = getattr(self, "_last_lin", 0.0)
                    # GMRES решил линейную задачу хуже чем на 0,25 — CFL снижается: при большом
                    # шаге матрица плохо обусловлена (тонкие ячейки у стенки, y⁺ 0,5), неточный
                    # шаг Ньютона не гасит общие моды поля, невязка стоит, а Cl «гуляет»
                    # (NACA 0012, α 10°: Cl 1,00 вместо 1,09)
                    grow = (self.cfl_growth if rn < 1.2 * hist[-2][0] and ok_ and lin_ < 0.25 else
                            self.cfl_lin_back if lin_ >= 0.25 and ok_ and rn < 3.0 * hist[-2][0] else
                            1.0 if rn < 3.0 * hist[-2][0] and ok_ else 0.5)
                    cfl = min(cfl_max, max(cfl0, cfl * grow))
            if getattr(self, "cfl_hold_value", None) is not None:
                cfl = float(self.cfl_hold_value)          # CFL задан вручную и держится
            if self.transition and order >= 2 and len(hist) >= 2 and hist[-2][1] == order:
                # предел CFL с переходом подстраивается: силы установились и невязка не растёт —
                # ×1,2 за итерацию (до общего предела), невязка выросла вдвое — ÷4 (не ниже
                # aft_cfl_max). Пластина Re 10⁷: при CFL ≤ 300 переход формируется за ~250
                # итераций, после — с CFL 10⁵ сходится за 88; снимать предел сразу нельзя —
                # ламинарный старт тоже «спокоен» (переход ещё не начался), и расчёт разваливался:
                # рост — только когда невязка ещё и упала в 100 раз от наибольшей за расчёт (или
                # в 300 раз — тогда и при дрейфе сил: при CFL 300 Cd медленно ползёт из-за предела)
                fw_ = fh[-21:]
                calm = (len(fw_) == 21
                        and max(f[0] for f in fw_) - min(f[0] for f in fw_) < 2e-3 * max(0.2, abs(fw_[-1][0]))
                        and max(f[1] for f in fw_) - min(f[1] for f in fw_) < 5e-3 * abs(fw_[-1][1]) + 1e-6)
                r2max = max([h[0] for h in hist if h[1] == order] + [float(self.aft_state.get("r2max", 0.0))])
                if rn > 2.0 * hist[-2][0] or not getattr(self, "_last_ok", True):
                    cfl_max = max(min(cfl_max_full, self.aft_cfl_max), cfl_max / 4.0)
                elif (calm or rn < 3e-3 * r2max) and rn <= 1.2 * hist[-2][0] and rn < 1e-2 * r2max:
                    cfl_max = min(cfl_max_full, cfl_max * 1.2)
                cfl = min(cfl, cfl_max)
                self.aft_state.update(cap=float(cfl_max), r2max=float(r2max))
            if self.turb_boost > 1.0 and nv == 5:
                ok_ = getattr(self, "_last_ok", True)
                fw_ = fh[-11:] if order >= 2 else []
                calm = (len(fw_) == 11 and max(f[0] for f in fw_) - min(f[0] for f in fw_) < 2e-3 * max(0.2, abs(fw_[-1][0]))
                        and max(f[1] for f in fw_) - min(f[1] for f in fw_) < 5e-4)
                if calm and ok_ and cfl >= self.turb_boost_cfl and len(hist) >= 2 and rn < 1.2 * hist[-2][0]:
                    self._tb = min(self.turb_boost, 1.5 * self._tb)
                elif not ok_ or (len(hist) >= 2 and rn >= 1.2 * hist[-2][0]):
                    self._tb = max(1.0, self._tb / 4.0)
            used_cfl = cfl
            dt = self._local_dt_primitive(w, used_cfl)
            N5 = nv * self.nc
            if self.prec == "lu":
                if lu is None or it - lu_it >= max(1, self.prec_reuse):
                    try:
                        A1 = self.jac1(Qj, winf_j, gm, dt)
                        if getattr(self, "_ndlu", None) is None or self._ndlu.bperm.size != A1.shape[0]:
                            from .bilu import NestedLU
                            nb = self.nc
                            rr, cc = self._jac1_pattern()
                            self._ndlu = NestedLU(nb, rr, cc, k=nv)
                        lu = self._ndlu.factor(A1)
                        lu_it = it
                    except RuntimeError:                # вырожденная матрица — уменьшить шаг
                        lu = None
                        cfl = auto_cfl.retry(used_cfl, 0.1) if auto_cfl is not None else max(cfl0, cfl / 10)
                        continue
                ilu = lu
            else:
                # разложение ILU (и сборка якобиана первого порядка) повторно используется до
                # prec_lag итераций, пока CFL изменился меньше чем вдвое: это лишь
                # предобусловливатель, точный якобиан-на-вектор считается на каждой итерации
                fresh = (ilu_state is None or it - ilu_state[0] >= max(1, int(self.prec_lag))
                         or not (0.5 < cfl / ilu_state[1] < 2.0) or ilu_state[2] != order)
                if fresh:
                    if timing_meta is not None:
                        started = perf_counter()
                    blocks = self._jac1_values(Qj, winf_j, gm, dt)
                    if timing_meta is not None:
                        costs["assembly"] += perf_counter() - started
                        costs["factorizations"] += 1
                        started = perf_counter()
                    try:
                        ilu = factorizer.factor(blocks)
                    except np.linalg.LinAlgError:
                        singular = True
                    else:
                        singular = (not getattr(ilu, "checked_inverse", False)
                                    and not np.all(np.isfinite(ilu.invU)))
                    if timing_meta is not None:
                        costs["factor"] += perf_counter() - started
                        costs["ilu_failures"] += int(singular)
                    if singular:
                        # Повторить с меньшим CFL и свежим разложением даже при prec_lag > 1.
                        ilu = ilu_state = None
                        self._last_ok = False
                        retry_cfl = auto_cfl.retry(used_cfl, 0.1) if auto_cfl is not None else max(cfl0, cfl / 10)
                        if verbose:
                            print(f"  it {it:4d}: ILU вырождена, CFL {cfl:.3g} → {retry_cfl:.3g}", flush=True)
                        cfl = retry_cfl
                        continue
                    ilu_state = (it, cfl, order)
            Vdt = np.broadcast_to(self.vol[:, None] / (dt if dt.ndim == 2 else dt[:, None]), (self.nc, nv)).ravel()

            qn = float(np.linalg.norm(Q)) if self.fd_matvec else None
            Rf = R.ravel()

            def mv(x):
                if not self.fd_matvec:
                    jv = np.asarray(jvpf(Qj, jnp.asarray(x.reshape(-1, nv)), winf_j, gm)).ravel()
                    return jv + Vdt * x
                # производная по направлению разностью (одна невязка вместо JVP)
                xn = float(np.linalg.norm(x))
                if xn == 0.0:
                    return np.zeros_like(x)
                eps = 1e-12 * (1.0 + qn) / xn          # мал: изломы ограничителя
                Rp = np.asarray(resf(jnp.asarray(Q + eps * x.reshape(-1, nv)), winf_j, gm)).ravel()
                return (Rp - Rf) / eps + Vdt * x
            # грубее (gmres_tol, 5 %) — только от готового поля и без откатов; с однородного потока и
            # после отката — 1 % (SA с нуля при 10°: с 5 % развал, с 1 % сходится)
            gtol = gmres_tol if (warm and n_back == 0) else min(gmres_tol, 0.01)
            gh = []
            apply_prec = ilu.solve
            gmres_options = {}
            if timing_meta is not None:
                linear_started = perf_counter()
                mv = _timed_product(mv, costs, "matvec")
                apply_prec = _timed_product(apply_prec, costs, "apply")
                gmres_options["timings"] = costs
            primary_right = bool(self.right_prec or self.transition or not self.turbulent or self.lam_xtr is not None)
            if self.right_prec:
                # правое предобусловливание: GMRES минимизирует истинную линейную невязку
                Aop = spla.LinearOperator((N5, N5), lambda y: mv(apply_prec(y)), dtype=np.float64)
                y, info = spla.gmres(Aop, -R.ravel(), rtol=gtol, maxiter=1, restart=gmres_iter,
                                     callback=lambda rr: gh.append(rr), callback_type="pr_norm")
                dq = apply_prec(y)
            else:
                # с ламинарными областями (расчёт с переходом, ламинарный) — правое
                # предобусловливание: левое «сходится» по ‖M⁻¹r‖ при истинной невязке ~0,2, CFL
                # не растёт, ламинарный слой не развивается (пластина Re 5·10⁶: Cd 0,00016 за
                # 300 итераций вместо 0,00059; с правым — Блазиус за 90 итераций)
                from .krylov import gmres as _gmres
                dq, info = _gmres(mv, -R.ravel(), prec=apply_prec, rtol=gtol, maxiter=gmres_iter,
                                  callback=gh.append, right=primary_right, **gmres_options)
            rnorm = max(np.linalg.norm(R), 1e-300)
            lin = float(np.linalg.norm(mv(dq) + Rf) / rnorm)
            primary_steps = len(gh)
            retried = not primary_right and not (np.isfinite(lin) and lin < 0.5)
            if retried:
                # левое предобусловливание минимизирует ‖M⁻¹r‖ и может «сойтись» за одну
                # итерацию при истинной невязке > 1 (на структурированной С-сетке до 500 хорд —
                # в огромных ячейках у внешней границы); правое минимизирует саму невязку
                from .krylov import gmres as _gmres
                dq2, _ = _gmres(mv, -R.ravel(), prec=apply_prec, rtol=gtol, maxiter=gmres_iter,
                                callback=gh.append, right=True, **gmres_options)
                lin2 = float(np.linalg.norm(mv(dq2) + Rf) / rnorm)
                if np.isfinite(lin2) and (not np.isfinite(lin) or lin2 < lin):
                    dq, lin = dq2, lin2
            linear_steps = len(gh)
            if self.prec_refresh_steps > 0 and linear_steps >= self.prec_refresh_steps:
                ilu_state = None
            if timing_meta is not None:
                costs["gmres_steps"] += linear_steps
                costs["retries"] += int(retried)
                costs["retry_steps"] += linear_steps - primary_steps
                # Count the GMRES callbacks before the separate true-residual sample.
                # This CFL has already passed through growth/limits for this attempt.
                linear_attempt = dict(attempt=it, cfl=float(used_cfl), order=order, steps=linear_steps,
                                      retry_steps=linear_steps - primary_steps, retried=retried,
                                      linear_seconds=perf_counter() - linear_started,
                                      residual=lin if np.isfinite(lin) else None)
                if cfl_note is not None:
                    linear_attempt["cfl_note"] = cfl_note
            gh.append(lin)
            self._last_ok = bool(np.isfinite(lin) and lin < 0.5)
            self._last_lin = lin
            if not np.isfinite(lin) or lin > 0.9:      # линейная задача не решилась — уменьшить шаг
                if timing_meta is not None:
                    costs["gmres_failures"] += 1
                retry_cfl = auto_cfl.retry(used_cfl, 0.25) if auto_cfl is not None else max(cfl0, cfl / 4)
                if verbose:
                    print(f"  it {it:4d}: GMRES не сошёлся ({lin:.2g}), невязка {rn:.3e}, CFL {cfl:.3g} → "
                          f"{retry_cfl:.3g}", flush=True)
                cfl = retry_cfl
                continue
            dq = dq.reshape(-1, nv)
            if nv > 5:
                # переход: за шаг ñ меняется не больше чем на 1, γ̃ — на 1,5, χ — на 50 % (не меньше 1)
                # (поячеечно; уравнения жёсткие, полный шаг Ньютона «перелетает»)
                rq = Q[:, 0] + dq[:, 0]
                rq = np.where(rq > 0, rq, Q[:, 0])
                # k-ω SST: ω̃ = ln ω — не больше чем на 1 (ω в e раз), k̂ — на 50 % (не меньше k̂∞)
                lims = ((5, 1.0), (4, None)) if nv == 6 else ((5, 1.0), (6, 1.5), (4, None))
                floor = self.sst_inf()[0] if nv == 6 else 1.0
                for k_, lim_ in lims:
                    old = Q[:, k_] / Q[:, 0]
                    new = (Q[:, k_] + dq[:, k_]) / rq
                    if lim_ is None:                       # χ (k̂): не больше чем ×1,5 (+1) за шаг
                        lim_ = np.maximum(0.5 * np.abs(old), floor)
                    new = old + np.clip(new - old, -lim_, lim_)
                    if nv == 7 and k_ == 6 and self.aft_gamma_cap:
                        # γ̃ ≤ 0 (γ ≤ 1 — полностью турбулентно): у f_t2 = c_t3(1 − e^min(γ̃,0)) в нуле
                        # излом; шаг Ньютона, перелетающий через него, давал скачок невязки γ̃ ×10–15
                        # на фронте перехода (пластина, x ≈ 0,95) и откаты
                        new = np.minimum(new, 0.0)
                    dq[:, k_] = new * rq - Q[:, k_]
            step = _limited_rans_step(Q, dq, w[:, 3], self.step_limit_cells)
            if step is None:
                if timing_meta is not None:
                    costs["invalid_updates"] += 1
                cfl = auto_cfl.retry(used_cfl, 0.25) if auto_cfl is not None else max(cfl0, cfl / 4)
                self._last_ok = False
                reason = f"недопустимая поправка Ньютона отклонена, CFL → {cfl:.3g}"
                events.append((it, reason, rn, []))
                if verbose:
                    print(f"  it {it:4d}: {reason}", flush=True)
                if control is not None and control.monitor is not None:
                    control.monitor(dict(alpha=alpha, it=it, event=reason))
                continue
            Qn, lam, limited_cells, local_step = step
            if verbose and verbose > 2 and len(limited_cells):
                locations = [(int(i), tuple(np.round(self.m.centroid[i], 4))) for i in limited_cells[:5]]
                print("     big step cells", len(limited_cells), locations, flush=True)
            if not local_step and lam < 1.0:
                # шаг урезан почти до нуля много итераций подряд — CFL ниже начального (иначе поле
                # «замерзает»: CFL стоит на начальном, невязка и Cl не меняются — механизация, SST
                # от решения SA на грубой сетке, α 10°: 80 итераций без изменений)
                cfl = max(cfl0 if n_tiny < 10 else 0.02 * cfl0, cfl * 0.5)
            n_tiny = n_tiny + 1 if lam < 0.05 and not local_step else 0
            if n_tiny >= 60:
                outcome = RansOutcome.STALLED
                status = "застрял: шаг Ньютона урезан почти до нуля 60 итераций подряд"
                if verbose:
                    print(f"  it {it:4d}: {status}", flush=True)
                break
            prev = (Q.copy(), rn, order)
            Q = Qn
            last_step_cfl = used_cfl
            pending_step = not np.array_equal(Q, prev[0])
            if auto_cfl is not None and pending_step:
                auto_cfl.applied(order, used_cfl, rn, steps=linear_steps, retried=retried,
                                 linear_residual=lin, scale=1.0 if local_step else lam)
            # циркуляция для вихревой поправки
            if self.vortex_bc and it % 5 == 0:
                fr = self.forces(Q, alpha)
                self.gamma_vortex = 0.5 * fr["cl"] * self.mach * self.chord
            if verbose and (it % 10 == 0 or it < 5):
                fr = self.forces(Q, alpha)
                if verbose > 1:
                    wq = np.asarray(self.prim(jnp.asarray(Q)))
                    print("     eq res", np.array2string(req, precision=2), "chi max %.1f min %.2f" % (wq[:, 4].max(), wq[:, 4].min()),
                          "worst cell", int(np.argmax(np.abs(R[:, 4]) / self.vol)), "wd %.2e" % self.wall_d[int(np.argmax(np.abs(R[:, 4]) / self.vol))])
                print(f"  it {it:4d} ord {order} res {rn:.3e} cfl {cfl:.2e} lam {lam:.2f} gmres {len(gh)}:{gh[-1] if gh else 0:.1e} "
                      f"Cl {fr['cl']:.4f} Cd {fr['cd']:.5f}", flush=True)
            if callback and callback(it, rn):
                status = "остановлено"
                outcome = RansOutcome.STOPPED
                break
        if timing_meta is not None:
            finish_timing_attempt()
        if status == "расходится" and best["Q"] is not None:
            Q = best["Q"].copy()
            status = "расходится (сохранено лучшее состояние)"
        fr = self.forces(Q, alpha, include_hinges=True)
        H = {k_: np.array(v_) for k_, v_ in H.items()}
        if not status:
            status = "сошлось" if conv else "не сошлось за отведённые итерации"
            # Статистика по принятым состояниям описывает установление в псевдовремени.
            if outcome == RansOutcome.ITERATION_LIMIT and len(fh) >= 60:
                cl_h, cd_h = np.asarray(fh[-60:]).T
                amp = 0.5 * (cl_h.max() - cl_h.min())
                trend = abs(cl_h[30:].mean() - cl_h[:30].mean())
                if amp > 5 * crit.cl_tol * max(0.2, abs(cl_h.mean())) and trend < 0.5 * amp:
                    H["cl_mean"], H["cd_mean"] = float(cl_h.mean()), float(cd_h.mean())
                    outcome = RansOutcome.OSCILLATING
                    status = (f"не установилось: Cl колеблется в псевдовремени "
                              f"{cl_h.mean():.3f} ± {amp:.3f}")
        H["rref"] = float(getattr(self, "_rref", 0.0) or (max(H["rn"]) if len(H["rn"]) else 1.0))
        H["r_fs"] = r_fs                                # опорная невязка критерия (однородный поток)
        H["events"] = events
        H["structured_kernel"] = self.structured_kernel
        H["ilu_backend"] = ilu_backend
        H["native_ilu_threads"] = effective_threads
        # Номера наблюдений принятых обновлений, в том числе до возможного отката.
        H["accepted_it"] = np.asarray(accepted_it, dtype=np.int64)
        H.update(window.summary())
        if refine_requested:
            H.update(refine_requested=True, refine_iteration=it, refine_cfl=float(cfl))
        H["outcome"] = outcome.value
        if n_back:
            status += f"; откатов: {n_back}"
        if R is not None:
            field_diagnostics(H, Q, fr)
        if timing_meta is not None and control.monitor is not None:
            summary = timing_snapshot()
            summary.update(status=status, outcome=outcome.value, final_rn=H.get("final_rn"), r_fs=r_fs,
                           cl=float(fr["cl"]), cd=float(fr["cd"]),
                           median_seconds=float(np.median(attempt_seconds[1:])) if len(attempt_seconds) > 1 else None)
            control.monitor(dict(alpha=float(alpha), it=it, timing_summary=summary))
        return RansResult(alpha, fr["cl"], fr["cd"], fr["cdp"], fr["cdf"], fr["cm"], conv, it,
                          [h[0] for h in hist], fr["elements"], Q, status, H,
                          hinge_moments=fr.get("hinge_moments", []),
                          hinge_pressure=fr.get("hinge_pressure", []),
                          hinge_friction=fr.get("hinge_friction", []), outcome=outcome)


    def _turb_from(self, Q, out, winf):
        """Перенос вихревой вязкости между SA и k-ω SST (тёплый старт другой моделью):
        SA → SST: νt = ν̃·fv1, по Брэдшоу −u′v′ = a1·k = νt·Ω ⇒ k = νt·Ω/a1, ω = Ω/a1, у стенки
        ω ≥ 6ν/(β1·d²), вдали — не меньше набегающего потока; SST → SA: ν̃ ≈ νt = k/ω."""
        jnp = self.jnp
        rho = Q[:, 0]
        T = GAM * (GAM - 1) * (Q[:, 3] - 0.5 * (Q[:, 1] ** 2 + Q[:, 2] ** 2) / rho) / rho
        mu = np.asarray(self.mu_lam(jnp.asarray(T)))
        nu = mu / rho
        if Q.shape[1] == 6:                              # SST → SA
            nut = np.maximum(Q[:, 4] / rho, 0) * self.k_ref / (self.om_ref * np.exp(Q[:, 5] / rho))
            out[:, 4] = rho * np.maximum(nut / self.nu_inf, winf[4])
            return
        uv = jnp.asarray(np.column_stack([Q[:, 1] / rho, Q[:, 2] / rho]))
        gv = np.asarray(self._lsq(uv))                   # (nc,2,2)
        Om = np.abs(gv[:, 1, 0] - gv[:, 0, 1])
        X = np.maximum(Q[:, 4], 0) / rho * self.nu_inf / nu
        nut = X ** 3 / (X ** 3 + CV1 ** 3) * np.maximum(Q[:, 4], 0) / rho * self.nu_inf
        k_inf, wt_inf = winf[4] * self.k_ref, winf[5]
        om = np.maximum(np.maximum(Om / SST_A1, 6 * nu / (SST_B1 * self.wall_d ** 2)), self.om_ref * np.exp(wt_inf))
        k = np.maximum(nut * om, k_inf)
        out[:, 4] = rho * k / self.k_ref
        out[:, 5] = rho * np.log(om / self.om_ref)

    def _eq_weights(self, rfs_eq=None):
        """Веса уравнений в норме невязки (критерий сходимости, CFL): 1 у уравнений течения и SA.
        У k-ω SST невязка уравнения ω̃ у стенки на порядки больше остальных (члены порядка βω ~ 10⁷
        уравновешивают друг друга) и забивала норму — уравнения k и ω̃ взвешиваются так, чтобы
        их невязка однородного потока была как в среднем у уравнений течения."""
        w = np.ones(self.nv)
        if self.nv == 6:
            if rfs_eq is not None:
                ref = float(np.mean(rfs_eq[:4]))
                w[4:] = np.minimum(1.0, ref / np.maximum(rfs_eq[4:], 1e-300))
                self._eq_w_sst = w.copy()
            elif getattr(self, "_eq_w_sst", None) is not None:
                w = self._eq_w_sst.copy()
        return w

    def _convert_state(self, Q, winf):
        """Начальное поле другой модели турбулентности → переменные этой модели.
        SA (5) ↔ SA+AFT (7): ñ = 0, γ̃ = 0 / отбросить; SA ↔ k-ω SST (6): течение (ρ, ρu, ρv,
        ρE) сохраняется, переменные турбулентности — набегающего потока."""
        nv = self.nv
        if Q.shape[1] == nv:
            return Q
        if Q.shape[1] == 6 or nv == 6:
            out = np.empty((len(Q), nv))
            out[:, :4] = Q[:, :4]
            out[:, 4:] = Q[:, :1] * np.asarray(winf[4:])[None, :]
            try:
                self._turb_from(Q, out, winf)
            except Exception:                            # noqa: BLE001 — оценка не обязательна
                pass
            return out
        if Q.shape[1] > nv:                              # состояние с переходом → без
            return Q[:, :nv].copy()
        return np.concatenate([Q, np.zeros((len(Q), nv - Q.shape[1]))], 1)   # SA → с переходом

    # ------------------------------------------------------------------
    # нестационарный расчёт (двойной шаг по времени)
    # ------------------------------------------------------------------
    def solve_unsteady(self, alpha, Q0, t_end, dt=None, steps_per_chord=None, sub_iter=12, sub_tol=1e-2,
                       cfl=None, frame_every=1, callback=None, control=None, verbose=False, ramp=0.0):
        """Расчёт по физическому времени — неявная схема BDF2 второго порядка с
        внутренними итерациями Ньютона по псевдовремени («двойной шаг»):
            V (3Qⁿ⁺¹ − 4Qⁿ + Qⁿ⁻¹)/(2Δt) + R(Qⁿ⁺¹) = 0.
        Время — в единицах хорды, делённой на скорость набегающего потока
        (t* = t·V∞/c); dt — шаг в тех же единицах (по умолчанию 1/steps_per_chord,
        steps_per_chord = 40). Q0 — начальное поле (установившееся решение при этом
        или другом угле; None — покой: скорость 0). ramp > 0 — скорость набегающего
        потока нарастает от 0 до V∞ за время ramp (плавный «старт»: резкий старт
        сжимаемого газа даёт сильные акустические волны). На каждом шаге — до
        sub_iter итераций, пока невязка не упадёт в 1/sub_tol раз. Каждые
        frame_every шагов сохраняется кадр (float32).
        callback(k, n, t, cl, cd) → True — остановить. Возвращает словарь:
        t, cl, cd, cm (по шагам), frames (список (t, Q)), status, sub_relative (последняя невязка
        подытерации / начальная), sub_converged (достигнут sub_tol)."""
        jax, jnp = self.jax, self.jnp
        from .bilu import block_ilu_type
        from .krylov import gmres as _gmres
        if self.lam_xtr_table:
            self.lam_xtr = lam_xtr_at(self.lam_xtr_table, alpha)
        U = self.mach                                  # V∞ в единицах a∞
        t_unit = self.chord / U                        # c/V∞ в единицах решателя
        if dt is None:
            dt = 1.0 / float(steps_per_chord or 40)
        if not (np.isfinite(dt) and dt > 0 and np.isfinite(t_end) and t_end > 0
                and sub_iter >= 1 and 0 < sub_tol < 1):
            raise ValueError("Проверьте шаг, длительность и критерии подытераций URANS.")
        dtp = float(dt) * t_unit
        n_steps = int(np.ceil(float(t_end) / float(dt) - 1e-9))
        winf = self.freestream(alpha)
        self.alpha_rad = np.radians(alpha)
        nv = self.nv
        if Q0 is None:                                  # покой: скорость 0
            w0 = np.tile(winf, (self.nc, 1))
            w0[:, 1:3] = 0.0
            Q0 = np.asarray(self.cons(jnp.asarray(w0)))
            ramp = ramp or 0.5
        Q = self._convert_state(np.array(Q0, float), winf)
        F_ = self._fns()
        resf, jvpf = F_["res2f"], F_["jvp2f"]
        ilu_type = block_ilu_type(nv, native=bool(self.native_ilu) and jax.config.jax_enable_x64
                                  and jax.default_backend() == "cpu")
        if (not hasattr(self, "_bilu") or self._bilu.fill != int(self.prec_fill) or self._bilu.k != nv
                or type(self._bilu) is not ilu_type):
            r_, c_ = self._jac1_pattern()
            self._bilu = ilu_type(self.nc, r_, c_, k=nv, fill=int(self.prec_fill))
            self._tri = None
        cfl = float(cfl or 300.0)
        vol = self.vol[:, None]
        Qn, Qnm1 = Q.copy(), None
        winf_j = jnp.asarray(winf)
        out = dict(t=[], cl=[], cd=[], cm=[], frames=[], sub=[], sub_relative=[], sub_converged=[], status="", dt=float(dt), alpha=float(alpha),
                   mach=self.mach, re=self.re)
        out["frames"].append((0.0, Q.astype(np.float32)))
        for k in range(1, n_steps + 1):
            if control is not None and control.pause and not control.stop:
                import time as _time
                while control.pause and not control.stop:
                    _time.sleep(0.2)
            if control is not None and (control.stop or control.skip):
                out["status"] = "остановлено"
                control.skip = False
                break
            bdf2 = Qnm1 is not None
            c0, c1, c2 = (1.5, -2.0, 0.5) if bdf2 else (1.0, -1.0, 0.0)   # первый шаг — неявный Эйлер
            if ramp and ramp > 0:                         # разгон: скорость набегающего потока растёт
                fr_ = min(1.0, k * float(dt) / float(ramp))
                fr_ = 0.5 - 0.5 * np.cos(np.pi * fr_)
                w_ = winf.copy()
                w_[1:3] *= fr_
                winf_j = jnp.asarray(w_)
            Q = 2 * Qn - Qnm1 if bdf2 else Qn.copy()                      # экстраполяция — начальное приближение
            if not np.isfinite(Q).all() or not np.all(Q[:, 0] > 0) or not np.all(_step_pressure(Q) > 0):
                Q = Qn.copy()
            r_first, nsub = None, 0
            # Оцениваем также поле после последней разрешённой поправки.
            for sub in range(sub_iter + 1):
                gm = jnp.asarray(self.gamma_vortex if self.vortex_bc else 0.0)
                Qj = jnp.asarray(Q)
                Rs = np.asarray(resf(Qj, winf_j, gm))
                Rt = Rs + vol * (c0 * Q + c1 * Qn + (c2 * Qnm1 if bdf2 else 0.0)) / dtp
                rn = float((self._eq_weights() * np.sqrt(np.mean((Rt / vol) ** 2, 0))).sum())
                if not np.isfinite(rn):
                    out["status"] = "расходится"
                    break
                if verbose and verbose > 1:
                    print(f"     подытерация {sub}: невязка {rn:.3e}", flush=True)
                if r_first is None:
                    r_first = rn
                if rn <= sub_tol * r_first or sub == sub_iter:
                    break
                dtau = self.local_dt(Q, cfl)
                inv_eff = 1.0 / dtau + c0 / dtp                  # V/Δτ + c0·V/Δt на диагонали
                blocks = self._jac1_values(Qj, winf_j, gm, 1.0 / inv_eff)
                try:
                    ilu = self._bilu.factor(blocks)
                except np.linalg.LinAlgError:
                    ilu = None
                if ilu is None or not np.isfinite(ilu.invU).all():
                    out["status"] = "URANS. Вырожденная ILU, физический шаг отклонён"
                    break
                Vd = np.broadcast_to(self.vol[:, None] * (inv_eff if inv_eff.ndim == 2 else inv_eff[:, None]),
                                     (self.nc, nv)).ravel()

                def mv(x):
                    return np.asarray(jvpf(Qj, jnp.asarray(x.reshape(-1, nv)), winf_j, gm)).ravel() + Vd * x
                dq, _ = _gmres(mv, -Rt.ravel(), prec=ilu.solve, rtol=0.05, maxiter=40)
                dq = dq.reshape(-1, nv)
                w = np.asarray(self.prim(Qj))
                update = _limited_rans_step(Q, dq, w[:, 3], 0)
                if update is None:
                    out["status"] = "URANS. Недопустимая поправка, физический шаг отклонён"
                    break
                Q = update[0]
                nsub = sub + 1
            if out["status"]:
                break
            out["sub_relative"].append(rn / r_first if r_first else 0.)
            out["sub_converged"].append(rn <= sub_tol * r_first)
            Qnm1, Qn = Qn, Q.copy()
            fr = self.forces(Q, alpha)
            if self.vortex_bc:
                self.gamma_vortex = 0.5 * fr["cl"] * self.mach * self.chord
            t = k * float(dt)
            for key in ("cl", "cd", "cm"):
                out[key].append(fr[key])
            out["t"].append(t)
            out["sub"].append(nsub)
            if k % max(1, int(frame_every)) == 0 or k == n_steps:
                out["frames"].append((t, Q.astype(np.float32)))
            if verbose:
                print(f"  шаг {k}/{n_steps} t={t:.3f}: Cl {fr['cl']:.4f} Cd {fr['cd']:.5f}, итераций {nsub}", flush=True)
            if callback and callback(k, n_steps, t, fr["cl"], fr["cd"]):
                out["status"] = "остановлено"
                break
            if not np.all(np.isfinite(Q)):
                out["status"] = "расходится"
                break
        if not out["status"]:
            missed = len(out["sub_converged"]) - sum(out["sub_converged"])
            out["status"] = "готово" if not missed else f"не достигнут допуск подытераций на {missed} из {n_steps} шагов"
        for key in ("t", "cl", "cd", "cm", "sub", "sub_relative", "sub_converged"):
            out[key] = np.asarray(out[key])
        return out


def viscous_transition_opts(elements, alphas, re, mach, solver_opts):
    """solver_opts с xtr_source="viscous" (SA, переход по вязкому методу): таблица точек перехода
    lam_xtr_table по углам alphas (Ñкрит — из ncrit или tu, принудительный переход — xtr_forced);
    модель — SA. Только для одного профиля; без таблицы (вязкий метод не сошёлся) — полностью
    турбулентно. Иначе solver_opts без изменений."""
    so = dict(solver_opts or {})
    if so.get("xtr_source") != "viscous":
        return solver_opts
    so.pop("xtr_source")
    xf = tuple(so.pop("xtr_forced", (1.0, 1.0)))
    so["turb_model"] = "sa" if so.get("turb_model", "sa").endswith("aft") else so.get("turb_model", "sa")
    if len(elements) == 1 and "lam_xtr_table" not in so:
        nc = ncrit_from_tu(so["tu"]) if so.get("tu") is not None else float(so.get("ncrit", 9.0))
        so["lam_xtr_table"] = viscous_transition_table(elements[0], alphas, re, nc, mach, xf) or None
    return so


def lam_xtr_at(table, alpha):
    """Точки перехода (верх, низ) при угле alpha по таблице {α: (верх, низ)} — линейно по α,
    за пределами — ближайший угол; None — переход не задан (полностью турбулентно)."""
    if not table:
        return None
    a = np.array(sorted(table), float)
    v = np.array([table[k] for k in sorted(table)], float)
    return float(np.interp(alpha, a, v[:, 0])), float(np.interp(alpha, a, v[:, 1]))


def viscous_transition_table(af, alphas, re, ncrit=9.0, mach=0.15, xtr=(1.0, 1.0)):
    """Точки перехода вязким методом (eᴺ, как XFOIL) при углах alphas: {α: (верх, низ)} в долях
    хорды от носка; принудительный переход xtr ограничивает их сзади. Углы, где вязкий метод
    не сошёлся, пропускаются (берутся по соседним); пустой словарь — не сошёлся ни один."""
    from .viscous import ViscousSolver
    vs = ViscousSolver(af, re, ncrit=float(ncrit), mach=min(float(mach), 0.6))
    out = {}
    for a in sorted(set(float(a) for a in np.atleast_1d(alphas))):
        try:
            r = vs.solve(a)
        except Exception:                    # noqa: BLE001
            continue
        if getattr(r, "converged", True) and np.isfinite(r.xtr_u) and np.isfinite(r.xtr_l):
            out[a] = (min(float(r.xtr_u), float(xtr[0])), min(float(r.xtr_l), float(xtr[1])))
    return out


def ncrit_from_tu(tu_percent):
    """Ñкрит по степени турбулентности потока Tu, % (Mack, 1977): −8,43 − 2,4·ln(τ/100),
    τ = 2,5·tanh(Tu/2,5) (Drela, MISES; NASA TMR для SA-AFT). Tu 0,07 % → 9,0; 0,1 % → 8,1;
    0,5 % → 4,3; 1 % → 2,7."""
    tau = 2.5 * np.tanh(max(float(tu_percent), 1e-6) / 2.5)        # ограничитель Дрелы (MISES), как у NASA TMR
    return float(-8.43 - 2.4 * np.log(tau / 100.0))


def wall_direction(mesh, k=6, nearest=False):
    """Точное расстояние до стенки (до ближайшей точки на отрезках) и единичный вектор
    ∇d в центрах ячеек; nearest=True — ещё ближайшая точка стенки (nc,2) и номер тела."""
    from .wall_distance import nearest_segments
    wf = np.flatnonzero(mesh.face_tag == 1)
    pa, pb = mesh.nodes[mesh.face_nodes[wf].T]
    d, delta, face = nearest_segments(mesh.centroid, pa, pb, k=k)
    g = delta / np.maximum(d, 1e-300)[:, None]
    if nearest:
        return d, g, mesh.centroid - delta, mesh.face_body[wf[face]]
    return d, g


def wake_lines(elements, alpha, re, chord=1.0, length=0.6):
    """Линии следа за задними кромками по невязкому многоэлементному решению
    (для сгущения сетки RANS); пусто, если построить не удалось."""
    if len(elements) < 2:
        return None
    try:
        from .mviscous import MultiViscousSolver
        ms = MultiViscousSolver(elements, re, chord=chord)
        ms._alpha = float(alpha)
        wk = ms._wakes(ms.mp.gamma(ms._alpha))
        xe = max(float(e.x.max()) for e in elements) + length * chord
        a = np.radians(float(alpha))
        out = []
        for wx, wy in wk:
            wx, wy = np.asarray(wx, float), np.asarray(wy, float)
            # линия тока, прошедшая слишком близко к другому телу или к особенности
            # панельного решения, может «улететь» в сторону — такой хвост отбрасывается:
            # излом больше 30° между соседними отрезками, отклонение от набегающего
            # потока больше 50° или уход по высоте больше длины сгущения
            d = np.arctan2(np.diff(wy), np.diff(wx))
            kink = np.abs(np.angle(np.exp(1j * np.diff(d)))) > np.radians(30.0)
            dev = np.abs(np.angle(np.exp(1j * (d - a)))) > np.radians(50.0)
            far = np.abs(wy[1:] - wy[0]) > length * chord
            bad = np.where(np.r_[False, kink] | dev | far | (wx[1:] >= xe))[0]
            n = int(bad[0]) + 1 if len(bad) else len(wx)
            if n >= 2:
                out.append((wx[:n], wy[:n]))
        return out or None
    except Exception:                                  # noqa: BLE001
        return None


def mesh_for(elements, alpha, re, chord=1.0, fine=False, opts=None):
    """Сетка RANS по параметрам opts (MeshOptions; по умолчанию — автоматические).
    Для механизации — сгущение в щелях и по линиям следа невязкого решения при углах
    opts.wake_alphas (alpha не используется: сетка не зависит от угла расчёта, поэтому
    поляра и отдельные точки считаются на одной сетке)."""
    from .rans_mesh import MeshOptions, build_mesh
    from .geometry import repanel
    o = opts or MeshOptions()
    options_snapshot = asdict(o)
    multi = len(elements) > 1
    reference = bool(getattr(o, "cgrid_reference", False))
    ogrid = getattr(o, "ogrid", False) or reference
    icem = getattr(o, "icem", False)
    els = elements
    if ogrid and multi and o.n_surface:
        raise ValueError("O-grid с механизацией: оставьте «точек на сторону» равным 0. "
                         "Размер ячеек меняется в поле «ячейки у стенок и в щелях».")
    if o.n_surface and o.n_surface > 10:
        from .contour_checks import check_contours
        check_contours(elements)
        cmax = max(float(np.ptp(e.x)) for e in elements)
        els = [repanel(e, max(20, int(round(o.n_surface * float(np.ptp(e.x)) / cmax))), keep_frame=True)
               for e in elements]
    zones = None
    if getattr(o, "transition_refine", False) and not multi:
        al = tuple(o.tr_alphas) or (float(alpha),)
        zones = transition_zones(els[0], re, al, o.tr_ncrit, o.tr_mach, o.tr_width)
        if zones:
            els = [refine_surface(els[0], zones, o.tr_ds * float(np.ptp(els[0].x)))]
    # механизация: 0,001c у стенок и в щелях — с 0,003c при 12° слой основного элемента и струя щели
    # размазывались, SST уходила в нефизическое решение (Cl 1,99 при линейных 1,73; Fluent — линейно до 18°);
    # с 0,001c (ячеек ×1,45) — по линии
    near = o.near_size or ((0.0007 if fine else 0.001) if multi else 0.004)
    if ogrid and multi and not o.near_size:
        # Размер для перехода к внешним блокам. Разрешение самой щели
        # определяется расстоянием между пристеночными блоками.
        near = 0.01
    # рост треугольников: у одного профиля 0,12 — NACA 0012 (α 10°, TMR) Cdp 0,00597 при эталоне
    # 0,00612 (с 0,25 — 0,00487: недобор от разрешения у носка и в корме); ячеек +30 %, итераций ×2.
    # С механизацией пока 0,25 (мелкая сетка на ней не проверена)
    # MeshOptions stores fractions of the reference chord. The meshers take
    # the layer thickness and the near-wall size in geometry coordinates.
    thickness = o.bl_thickness * chord if o.bl_thickness else None
    kw = dict(yplus=o.yplus, ratio=o.ratio, bl_thickness=thickness, far_radius=o.far_radius,
              far_size=o.far_size, slot_size=near * chord, growth=o.growth or (0.25 if multi else 0.12),
              wake_block=(o.wake_length if o.wake_refine else 0.0), cblock=getattr(o, "cblock", True),
              upper_refine_height=o.upper_refine_height, upper_refine_size=o.upper_refine_size)
    if o.layer_count:
        kw["layer_count"] = o.layer_count
    if getattr(o, "corner_fan", False):
        kw["corner_fan"] = True
    if getattr(o, "all_quad", False):
        kw["all_quad"] = True
    if getattr(o, "structured", False):
        kw.update(structured=True, structured_subdivisions=o.structured_subdivisions)
    if icem:
        kw["icem"] = True
    if ogrid:
        kw["ogrid"] = True
    if getattr(o, "ogrid_wake", False):
        kw["ogrid_wake"] = True
    if reference:
        kw["cgrid_reference"] = True
    if icem or ogrid:
        kw["wake_size"] = 0.006 if fine else o.wake_size
    elif o.wake_refine:
        wk = []
        for a_ in (o.wake_alphas or (0.0,)):
            a = np.radians(float(a_))
            if multi:
                # линии тока невязкого решения (след переднего элемента огибает закрылок)
                wk += wake_lines(els, float(a_), re, chord, length=o.wake_length) or []
            # от задней кромки самого заднего элемента — прямая по потоку (cos α, sin α):
            # сектор сгущения есть и там, где невязкая линия оборвалась (у передних элементов
            # следы огибают задние — их дают линии тока)
            t_ = np.linspace(0.0, o.wake_length * chord, 2)
            e = max(els, key=lambda e_: float(np.max(e_.x)))
            i = int(np.argmax(e.x))
            wk.append((e.x[i] + t_ * np.cos(a), e.y[i] + t_ * np.sin(a)))
        # поле размера считает расстояние до ТОЧЕК линий: точки — не реже 0,02c, иначе
        # между редкими точками (у линий тока шаг растёт вниз по потоку) сгущения нет
        half_width = 0.0
        if (kw["cblock"] and not kw.get("structured") and not kw.get("all_quad")
                and o.wake_length > 0.0):
            half_width = o.wake_half_width
        step = (max(0.005, half_width) if 0.0 < half_width < 0.02 else 0.02) * chord
        dense = []
        for wx, wy in wk:
            wx, wy = np.asarray(wx, float), np.asarray(wy, float)
            sl = np.r_[0.0, np.cumsum(np.hypot(np.diff(wx), np.diff(wy)))]
            m_ = max(2, int(np.ceil(sl[-1] / step)) + 1)
            tt = np.linspace(0.0, sl[-1], m_)
            dense.append((np.interp(tt, sl, wx), np.interp(tt, sl, wy)))
        kw.update(wakes=dense or None, wake_size=(0.006 if fine else o.wake_size),
                  wake_half_width=half_width)
    m = build_mesh(els, chord=chord, re=re, **kw)
    m.tr_zones = zones                       # зоны сгущения у точек перехода (или None)
    m.mesh_opts = options_snapshot
    return m


def transition_mesh_options(opts, solver_opts, alphas, mach):
    """Параметры сетки с учётом модели перехода: при turb_model «…aft» и transition_refine
    не False — сгущение у точек перехода (Ñкрит из ncrit или tu, M и углы — из расчёта)."""
    from dataclasses import replace
    from .rans_mesh import MeshOptions
    o = opts or MeshOptions()
    so = solver_opts or {}
    # только для SA-AFT: ей надо разрешить рост возмущений у точки перехода. В режиме «переход по
    # вязкому методу» точка задана — мелкая сетка не нужна и ухудшала сходимость (NLF(1)-0416:
    # на обычной сетке 78 итераций, со сгущением — колебания и откаты)
    tr = str(so.get("turb_model", "")).endswith("aft")
    if not tr or getattr(o, "transition_refine", None) is False:
        return o
    nc = ncrit_from_tu(so["tu"]) if so.get("tu") is not None else float(so.get("ncrit", 9.0))
    return replace(o, transition_refine=True, tr_ncrit=round(nc, 3), tr_mach=float(mach),
                   tr_alphas=tuple(round(float(a), 3) for a in np.atleast_1d(alphas)))


def transition_zones(af, re, alphas, ncrit=9.0, mach=0.15, width=0.1):
    """Зоны сгущения у точек перехода по вязкому методу (eᴺ): {"upper": (x0, x1), "lower": (x0, x1)}
    в долях хорды от носка — объединение по углам alphas (точка ±width). Углы, где вязкий
    метод не сошёлся, пропускаются; переход у задней кромки (> 0,97) — зоны нет."""
    from .viscous import ViscousSolver
    al = sorted(set(float(a) for a in alphas))
    if len(al) > 8:                          # поляра: не больше 8 углов (крайние и через равные доли)
        al = [al[i] for i in np.unique(np.linspace(0, len(al) - 1, 8).round().astype(int))]
    xu, xl = [], []
    try:
        vs = ViscousSolver(af, re, ncrit=float(ncrit), mach=min(float(mach), 0.6))
    except Exception:                        # noqa: BLE001
        return None
    for a in al:
        try:
            r = vs.solve(a)
        except Exception:                    # noqa: BLE001
            continue
        if np.isfinite(r.xtr_u) and r.xtr_u < 0.97:
            xu.append(float(r.xtr_u))
        if np.isfinite(r.xtr_l) and r.xtr_l < 0.97:
            xl.append(float(r.xtr_l))
    z = {}
    if xu:
        z["upper"] = (max(0.0, min(xu) - width), min(1.0, max(xu) + width))
    if xl:
        z["lower"] = (max(0.0, min(xl) - width), min(1.0, max(xl) + width))
    return z or None


def refine_surface(af, zones, ds, growth=0.15):
    """Контур со сгущением в зонах zones (см. transition_zones): шаг вдоль поверхности ds,
    за краем зоны растёт не быстрее чем на growth за отрезок до исходного.
    Точки — по сплайну длины дуги (носок — узел)."""
    from scipy.interpolate import CubicSpline
    from .geometry import Airfoil
    x, y = np.asarray(af.x, float), np.asarray(af.y, float)
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    sx, sy = CubicSpline(s, x), CubicSpline(s, y)
    ile = int(np.argmin(x))
    x0, c = float(x.min()), float(np.ptp(x))
    # исходный шаг как функция длины дуги
    hs = np.diff(s)
    sm = 0.5 * (s[1:] + s[:-1])
    def target(si):
        h = float(np.interp(si, sm, hs))
        xi = (float(sx(si)) - x0) / c
        side = "upper" if si <= s[ile] else "lower"
        if side in zones:
            a, b = zones[side]
            dist = max(a - xi, xi - b, 0.0) * c          # расстояние от зоны по x
            h = min(h, ds + growth * dist)               # шаг растёт от края зоны на ~growth за шаг
        return max(h, 1e-6 * c)
    pts = [0.0]
    while pts[-1] < s[-1]:
        si = pts[-1] + target(pts[-1])
        pts.append(min(si, s[-1]))
        if s[-1] - pts[-1] < 0.3 * target(pts[-1]):
            pts[-1] = s[-1]
    pts = np.asarray(pts)
    # носок (точка min x) — обязательно узел: иначе C-блок теряет точку на передней кромке
    k = int(np.argmin(abs(pts - s[ile])))
    pts[k] = s[ile]
    pts = np.unique(pts)
    return Airfoil(np.asarray(sx(pts)), np.asarray(sy(pts)), getattr(af, "name", "airfoil"))


def _seq_order(alphas):
    """Порядок счёта: от угла, ближайшего к нулю, в обе стороны."""
    order = np.argsort(alphas, kind="stable")
    i0 = int(np.argmin(np.abs(alphas[order])))
    return list(order[i0:]) + list(order[:i0][::-1])


def _seq_from(alphas, seed_alphas):
    """Порядок счёта от уже посчитанных углов (seed_alphas): каждый раз — угол, ближайший к
    посчитанным или к уже пройденным в этом расчёте (каждый следующий стартует от соседа)."""
    left = list(range(len(alphas)))
    known = [float(a) for a in seed_alphas]
    out = []
    while left:
        i = min(left, key=lambda k: min(abs(alphas[k] - a) for a in known) if known else abs(alphas[k]))
        out.append(i)
        left.remove(i)
        known.append(float(alphas[i]))
    return out


def _stage(control, alpha, text):
    """Сообщение окну о смене этапа расчёта угла (счётчик итераций начинается заново)."""
    if control is not None and getattr(control, "monitor", None) is not None:
        try:
            control.monitor(dict(alpha=float(alpha), it=0, event=text))
        except Exception:                                  # noqa: BLE001 — окно могло закрыться
            pass


def _solve_angle(solver, a, Q, a_src, max_iter, verbose, cb, conv, control, depth=0):
    """Один угол; если он развалился при старте от соседнего угла a_src, —
    промежуточный угол (a + a_src)/2 и затем снова a (до двух делений).
    k-ω SST: шаг по углу больше sst_max_dalpha сразу проходится промежуточными углами с
    ослабленным критерием (NACA 0012, 124 тыс. ячеек: 0° → 10° одним шагом — шаг Ньютона
    урезался до 2–28 %, сотни итераций и откаты)."""
    maxd = float(getattr(solver, "sst_max_dalpha", 0.0) or 0.0)
    if (depth == 0 and getattr(solver, "sst", False) and maxd > 0 and Q is not None and a_src is not None
            and abs(a - a_src) > maxd * 1.001):
        n = int(np.ceil(abs(a - a_src) / maxd))
        for j in range(1, n):
            if control is not None and control.stop:
                break
            m = round(a_src + (a - a_src) * j / n, 3)
            _stage(control, a, f"этап: промежуточный угол {m:g}° (шаг по углу для SST ≤ {maxd:g}°)")
            rm = solver.solve(m, Q0=Q, max_iter=max_iter, verbose=verbose, callback=cb, control=control,
                              conv=Convergence(3.0, 10, 2e-3, 2e-4), alpha0=a_src)
            if _result_outcome(rm) == RansOutcome.FAILED:
                break
            Q, a_src = rm.state, m
    r = solver.solve(float(a), Q0=Q, max_iter=max_iter, verbose=verbose, callback=cb, conv=conv, control=control,
                     alpha0=a_src)
    bad = _result_outcome(r) == RansOutcome.FAILED
    if (bad and Q is not None and a_src is not None and abs(a - a_src) > 1.0 and depth < 2
            and not (control is not None and control.stop)):
        mid = round(0.5 * (a + a_src), 3)
        rm = _solve_angle(solver, mid, Q, a_src, max_iter, verbose, cb, conv, control, depth + 1)
        if _keep_state(rm):
            r2 = _solve_angle(solver, a, rm.state, mid, max_iter, verbose, cb, conv, control, depth + 1)
            r2.status += f" (через промежуточный α = {mid:g}°)"
            return r2
        r.status += f"; промежуточный α = {mid:g}° тоже не сошёлся"
    return r


def _keep_state(r):
    return _result_outcome(r) in (RansOutcome.CONVERGED, RansOutcome.FORCES_STABLE, RansOutcome.MANUAL)


def _solve_sequence(solver, alphas, idx, states, out, max_iter, verbose, conv, control, on_iter, on_done,
                    init=None, Q0=None, a0=None, seeds=None):
    """Углы idx по порядку, каждый — от ближайшего посчитанного (states или seeds — решения
    прежней поляры на этой сетке: [(угол, состояние)]), от своего прежнего решения (init: номер
    угла → состояние, «досчитать») или, если посчитанных ещё нет, — от Q0 (решение при угле a0)."""
    init = init or {}
    seeds = list(seeds or [])
    run_options = {"max_iter": int(max_iter)}
    for key in ("cfl_start", "cfl_limit", "cfl_growth", "cfl_mode"):
        if hasattr(solver, key):
            run_options[key] = getattr(solver, key)
    for i in idx:
        Q, a_src = Q0, a0
        cand = [(float(alphas[jj]), states[jj]) for jj in states] + seeds
        if i in init:
            Q, a_src = init[i], None
        elif cand:
            a_src, Q = min(cand, key=lambda c: abs(c[0] - alphas[i]))
        if getattr(solver, "_snapshot_every", 0):
            def deliver(result, index=i, send=solver._snapshot_point):
                result.history["run_options"] = run_options.copy()
                send(index, result)

            transition = solver.lam_xtr is not None or bool(solver.lam_xtr_table)
            solver._recovery = (float(alphas[i]), solver.turb_model, transition, solver._snapshot_every, deliver)
        r = _solve_angle(solver, float(alphas[i]), Q, a_src, max_iter, verbose,
                         (lambda it, rn: on_iter(i, it, rn)), conv, control)
        r.history["run_options"] = run_options.copy()
        out[i] = r
        if _keep_state(r):
            states[i] = r.state
        if on_done(i, r) or (control is not None and control.stop):
            return True
    return False


def transfer_state(mesh_from, Q, mesh_to):
    """Перенос решения на другую сетку: значения ближайшей ячейки; у стенок
    скорость и ρν̃ уменьшаются пропорционально расстоянию до стенки (новая
    сетка может иметь ячейки ближе к стенке)."""
    from scipy.spatial import cKDTree
    Q = np.asarray(Q, float)
    _, j = cKDTree(mesh_from.centroid).query(mesh_to.centroid)
    Qn = Q[j].copy()
    s = np.clip(mesh_to.wall_dist / np.maximum(mesh_from.wall_dist[j], 1e-30), 0.0, 1.0)
    rho = Qn[:, 0]
    ke = 0.5 * (Qn[:, 1] ** 2 + Qn[:, 2] ** 2) / rho
    Qn[:, 1] *= s
    Qn[:, 2] *= s
    Qn[:, 3] -= ke * (1 - s ** 2)
    Qn[:, 4] *= s
    return Qn


def coarse_options(elements, opts=None):
    """Параметры грубой сетки для быстрого старта: вдвое меньше точек на
    поверхности, крупнее ячейки у стенок, в щелях и по следу (слой у стенки
    с тем же y⁺ — иначе модель турбулентности работает иначе)."""
    from dataclasses import replace
    from .rans_mesh import MeshOptions
    o = opts or MeshOptions()
    n_side = o.n_surface or max(len(e.x) for e in elements) // 2
    multi = len(elements) > 1
    near = o.near_size or (0.001 if multi else 0.004)
    # грубая сетка — генератором gmsh (слой у стенки): с однородного потока на нём расчёт
    # устанавливается надёжно, а на мелком следе С-блока переход 1-й → 2-й порядок раскачивается;
    # с перенесённого поля С-блок сходится сразу (NACA 0012, α = 0: 52 итерации, Cd 0,00792)
    return replace(o, n_surface=max(40, int(n_side) // 2), near_size=2.5 * near, wake_size=2.5 * o.wake_size,
                   ratio=max(o.ratio, 1.3), growth=max(o.growth, 0.35), cblock=False,
                   transition_refine=False, all_quad=False, structured=False, icem=False,
                   ogrid=False, ogrid_wake=False, cgrid_reference=False, upper_refine_height=0.0, layer_count=0)


class _ProcControl(RansControl):
    """RansControl внутри процесса-исполнителя: монитор — в общую очередь,
    «следующий угол» и «стоп» — через общие флаги."""

    def __init__(self, queue, skip_gen, stop_ev, cfl_gen=None, back_gen=None, ext=None, *, timing=False):
        super().__init__(monitor=lambda d: queue.put(("iter", d)), timing=timing)
        # ext: (событие «пауза», номер задания CFL, значение CFL, «держать»)
        self._ext = ext
        self._vseen = ext[1].value if ext is not None else 0
        self._q, self._gen, self._stop = queue, skip_gen, stop_ev
        self._seen = skip_gen.value
        self._cg, self._bg = cfl_gen, back_gen
        self._cseen = cfl_gen.value if cfl_gen is not None else 0
        self._bseen = back_gen.value if back_gen is not None else 0

    @property
    def cfl_factor(self):
        if self._cg is None:
            return 1.0
        g = self._cg.value
        f = 0.5 ** (g - self._cseen)
        self._cseen = g
        return f

    @cfl_factor.setter
    def cfl_factor(self, v):
        pass

    @property
    def rollback(self):
        if self._bg is None:
            return False
        g = self._bg.value
        if g != self._bseen:
            self._bseen = g
            return True
        return False

    @rollback.setter
    def rollback(self, v):
        pass

    @property
    def pause(self):
        return self._ext is not None and self._ext[0].is_set()

    @pause.setter
    def pause(self, v):
        pass

    @property
    def cfl_set(self):
        if self._ext is None:
            return None
        g = self._ext[1].value
        if g != self._vseen:
            self._vseen = g
            return float(self._ext[2].value)
        return None

    @cfl_set.setter
    def cfl_set(self, v):
        pass

    @property
    def cfl_hold(self):
        return self._ext is not None and bool(self._ext[3].value)

    @cfl_hold.setter
    def cfl_hold(self, v):
        pass

    @property
    def skip(self):
        g = self._gen.value
        if g != self._seen:
            self._seen = g
            return True
        return False

    @skip.setter
    def skip(self, v):
        pass

    @property
    def stop(self):
        return self._stop.is_set()

    @stop.setter
    def stop(self, v):
        pass


def _rans_chunk(args):
    """Исполнитель: часть поляры в отдельном процессе."""
    import warnings
    warnings.filterwarnings("ignore")
    (mesh, mach, re, chord, xref, alphas, idx, Q0, a0, rref, max_iter, conv, queue, flags, init, sopts) = args[:16]
    cmesh = args[16] if len(args) > 16 else None
    timing = args[17] if len(args) > 17 else False
    deliver_point = args[18] if len(args) > 18 else False
    skip_gen, stop_ev, cfl_gen, back_gen = flags[:4]
    ext = flags[4] if len(flags) > 4 else None
    solver = RansSolver(mesh, mach, re, chord=chord, xref=xref)
    for k_, v_ in (sopts or {}).items():
        setattr(solver, k_, v_)
    if rref:
        solver._rref = rref
    if len(args) > 19 and args[19]:
        solver._snapshot_every = args[19]
        solver._snapshot_point = lambda i, result: queue.put(("snapshot", i, result))
    ctl = _ProcControl(queue, skip_gen, stop_ev, cfl_gen, back_gen, ext, timing=timing)
    a1 = float(alphas[idx[0]])
    if cmesh is not None and a0 is not None and abs(a1 - float(a0)) > 2.5 and not init:
        # кусок далеко от угла общего старта: свой старт на грубой сетке при первом угле куска,
        # а не поворот поля на подробной сетке через промежуточные углы (у SST — шаг ≤ 2,5°:
        # кусок 7…12° от решения при 0° шёл через 2,33° и 4,67°)
        cs = RansSolver(cmesh, mach, re, chord=chord, xref=xref)
        for k_, v_ in (sopts or {}).items():
            setattr(cs, k_, v_)
        cs._timing_coarse = True
        _stage(ctl, a1, f"этап: грубая сетка ({cmesh.n_cells} ячеек) — старт куска углов")
        rc = cs.solve(a1, max_iter=max_iter, conv=Convergence(3.5, 10, 2e-3, 2e-4), control=ctl)
        if rc.converged and not stop_ev.is_set():
            Q0, a0 = transfer_state(cmesh, rc.state, mesh), a1
            _stage(ctl, a1, f"этап: рабочая сетка ({mesh.n_cells} ячеек)")
    out = [None] * len(alphas)
    st = {}

    def on_done(i, r):
        if deliver_point:
            queue.put(("point", i, r))
            out[i] = None  # поле уже передано родительскому процессу
        else:
            queue.put(("done", i, r.alpha, r.cl, r.status))
        return False
    _solve_sequence(solver, alphas, idx, st, out, max_iter, False, conv, ctl, lambda i, it, rn: False, on_done,
                    init, Q0, a0)
    return [(i, out[i]) for i in idx if out[i] is not None]


def _split_chunks(alphas, seq, i0, w):
    """Непрерывные куски по α в обе стороны от угла i0 (он — в первом куске вверх)."""
    up = [i for i in seq if alphas[i] >= alphas[i0]]
    dn = [i for i in seq if alphas[i] < alphas[i0]]
    tot = len(up) + len(dn)
    w = int(max(1, min(w, tot)))
    w_up = int(round(w * len(up) / tot)) if up else 0
    w_up = min(max(w_up, 1 if up else 0), len(up))
    w_dn = min(max(w - w_up, 1 if dn else 0), len(dn))
    chunks = [list(c) for c in np.array_split(up, w_up) if len(c)] if up else []
    chunks += [list(c) for c in np.array_split(dn, w_dn) if len(c)] if dn else []
    return chunks


def rans_polar(elements, alphas, re, mach=0.15, chord=1.0, xref=None, mesh=None, callback=None,
               max_iter=250, verbose=False, conv=None, control=None, workers=1, init=None, rref=None,
               solver_opts=None, mesh_opts=None, coarse_start="auto", seeds=None, *, checkpoint=None,
               refine_hook=None, snapshot=None):
    """Поляра RANS для одно- или многоэлементного профиля: сетка строится один
    раз (сгущение по линиям следа невязкого решения при среднем угле), углы
    атаки считаются от ближайшего к нулю в обе стороны, каждый — от решения
    ближайшего посчитанного.
    coarse_start: первый угол сначала считается на грубой сетке (coarse_options),
    решение переносится на рабочую сетку («auto» — если в ней > 20 тыс. ячеек).
    workers > 1: при старте с грубой сетки все углы сразу делятся на куски и
    считаются одновременно (каждый кусок стартует от решения грубой сетки);
    иначе первый угол считается здесь, остальные — параллельно.
    Если угол развалился при старте от соседнего, считается промежуточный угол.
    callback(k, n, it, res, result_or_None) -> True для остановки.
    checkpoint(i, result) получает полное поле после каждого угла на рабочей сетке.
    conv — критерий сходимости (Convergence), control — RansControl (монитор
    итераций, «следующий угол», остановка, CFL ×0,5, откат).
    init — {номер угла: прежнее состояние}: эти углы продолжаются со своего решения
    («досчитать»); rref — опорная невязка прежнего расчёта (для критерия сходимости).
    seeds — [(угол, состояние)] решения прежней поляры на этой же сетке (mesh): новые углы
    считаются по очереди от ближайшего из них, без грубой сетки («добавить углы к поляре»)."""
    if getattr(mesh, "ogrid", False) and not getattr(mesh, "ogrid_quality_passed", False):
        raise ValueError("O-grid: сетка не прошла проверку качества, расчёт не запущен")
    alphas = np.asarray(alphas, float)
    if (workers > 1 and len(alphas) > 1 and (solver_opts or {}).get("native_ilu")
            and (solver_opts or {}).get("native_ilu_threads", 1) > 1):
        raise ValueError("Потоки нативного ILU предназначены для одного угла. "
                         "Выключите «Считать углы параллельно» или выберите один поток ILU.")
    seeds = [(float(a), np.asarray(Q)) for a, Q in (seeds or []) if Q is not None]
    init = dict(init or {})
    if refine_hook is not None and (len(alphas) != 1 or init.get(0) is None or seeds or mesh is None):
        raise ValueError("Для локального сгущения требуется одно сохранённое поле на рабочей сетке.")
    solver_opts = viscous_transition_opts(elements, alphas, re, mach, solver_opts)
    if mesh is None:
        mesh_opts = transition_mesh_options(mesh_opts, solver_opts, alphas, mach)
        mesh = mesh_for(elements, float(np.median(alphas)), re, chord, opts=mesh_opts)
    xs = np.concatenate([e.x for e in elements])
    xr = xref if xref is not None else (float(xs.min()) + 0.25 * chord, 0.0)
    solver = RansSolver(mesh, mach, re, chord=chord, xref=xr)
    for k_, v_ in (solver_opts or {}).items():          # например {"prec_fill": 3}
        setattr(solver, k_, v_)
    snapshot_every = int(getattr(control, "snapshot_every", 0)) if snapshot is not None else 0
    if snapshot_every > 0:
        solver._snapshot_every = snapshot_every
        solver._snapshot_point = snapshot
    if refine_hook is not None:
        solver._refine_hook = refine_hook
    if rref:
        solver._rref = float(rref)
    seq = _seq_from(alphas, [a for a, _ in seeds]) if seeds else _seq_order(alphas)
    n = len(alphas)
    out = [None] * n
    states = {}
    count = [0]

    def on_iter(i, it, rn):
        return bool(callback and callback(count[0], n, it, rn, None))

    def on_done(i, r):
        count[0] += 1
        if checkpoint is not None and r.state is not None and _result_outcome(r) != RansOutcome.STOPPED:
            checkpoint(i, r)
        return bool(callback and callback(count[0], n, 0, 0.0, r))
    i0 = seq[0]
    Q0, a0 = None, None
    # --- быстрый старт: первый угол на грубой сетке
    use_coarse = ((coarse_start is True or (coarse_start == "auto" and mesh.n_cells > 20000))
                  and not init and not seeds)
    cmesh = None                                       # грубая сетка — и для старта кусков
    if use_coarse:
        if callback:
            callback(0, n, 0, 0.0, None)
        cm = mesh_for(elements, float(np.median(alphas)), re, chord, opts=coarse_options(elements, mesh_opts))
        cmesh = cm
        cs = RansSolver(cm, mach, re, chord=chord, xref=xr)
        for k_, v_ in (solver_opts or {}).items():
            setattr(cs, k_, v_)
        cs._timing_coarse = True
        _stage(control, alphas[i0], f"этап: грубая сетка ({cm.n_cells} ячеек) — быстрый старт")
        a_first = float(alphas[i0])
        cconv = Convergence(3.5, 10, 2e-3, 2e-4)
        if abs(a_first) > 4.0:
            # первый угол большой: холодный старт — при 0° (с однородного потока надёжно), затем к
            # нужному углу шагами ≤ 2,5° — всё на грубой сетке (дёшево). С однородного потока сразу
            # при 10° механизация уходила в плохое решение SA (Cl 0,72 вместо 1,49), SST от него
            # «замерзала»
            steps = [0.0] + [round(a_first * j / int(np.ceil(abs(a_first) / 2.5)), 3)
                             for j in range(1, int(np.ceil(abs(a_first) / 2.5)))]
            Qc, ac = None, None
            for m in steps:
                _stage(control, a_first, f"этап: грубая сетка, разгон через α = {m:g}°")
                rm = cs.solve(m, Q0=Qc, alpha0=ac, max_iter=max_iter, verbose=verbose, conv=cconv,
                              callback=lambda it, rn: on_iter(i0, it, rn), control=control)
                if control is not None and control.stop:
                    return out, mesh
                if _result_outcome(rm) in (RansOutcome.FAILED, RansOutcome.STALLED):
                    break
                Qc, ac = rm.state, m
            _stage(control, a_first, f"этап: грубая сетка, α = {a_first:g}°")
            rc = cs.solve(a_first, Q0=Qc, alpha0=ac, max_iter=max_iter, verbose=verbose, conv=cconv,
                          callback=lambda it, rn: on_iter(i0, it, rn), control=control)
        else:
            rc = cs.solve(a_first, max_iter=max_iter, verbose=verbose, conv=cconv,
                          callback=lambda it, rn: on_iter(i0, it, rn), control=control)
        if verbose:
            print(f"  грубая сетка ({cm.n_cells} ячеек): α {alphas[i0]:g}°, Cl {rc.cl:.4f}, {rc.status}", flush=True)
        if control is not None and control.stop:
            return out, mesh
        Q0, a0 = transfer_state(cm, rc.state, mesh), float(alphas[i0])
        _stage(control, alphas[i0], f"этап: рабочая сетка ({mesh.n_cells} ячеек)")
    workers = int(max(1, min(workers, n)))
    if workers <= 1 or n == 1 or seeds:
        # от решений прежней поляры — по очереди (каждый угол от соседа); параллельные куски
        # стартовали бы от одного решения
        _solve_sequence(solver, alphas, seq, states, out, max_iter, verbose, conv, control, on_iter, on_done,
                        init, Q0, a0, seeds=seeds)
        return out, mesh
    if Q0 is None and len(init) < n:
        # первый угол здесь (с нуля), остальные — параллельно от его решения
        stop = _solve_sequence(solver, alphas, seq[:1], states, out, max_iter, verbose, conv, control, on_iter,
                               on_done, init)
        if stop:
            return out, mesh
        Q0 = states.get(i0)
        a0 = float(alphas[i0]) if Q0 is not None else None
        rest = seq[1:]
    else:
        rest = seq                                         # все углы — сразу параллельно
    chunks = _split_chunks(alphas, rest, i0, workers)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
    from .parallel import cpu_count
    ctx = mp.get_context("spawn")
    mgr = ctx.Manager()
    queue = mgr.Queue()
    skip_gen, stop_ev, cfl_gen, back_gen = mgr.Value("i", 0), mgr.Event(), mgr.Value("i", 0), mgr.Value("i", 0)
    ext = (mgr.Event(), mgr.Value("i", 0), mgr.Value("d", 0.0), mgr.Value("i", 1))   # пауза, CFL вручную
    rref = getattr(solver, "_rref", 0.0)
    timing = control is not None and getattr(control, "timing", False) and control.monitor is not None
    # потоки XLA: на каждый процесс — своя доля ядер
    keep = os.environ.get("XLA_FLAGS")
    per = max(1, cpu_count() // len(chunks))
    if per <= 2:
        os.environ["XLA_FLAGS"] = ((keep or "") + " --xla_cpu_multi_thread_eigen=false").strip()
    try:
        with ProcessPoolExecutor(len(chunks), mp_context=ctx) as ex:
            futs = [ex.submit(_rans_chunk, (mesh, mach, re, chord, xr, alphas, c, Q0, a0, rref, max_iter, conv,
                                            queue, (skip_gen, stop_ev, cfl_gen, back_gen, ext),
                                            {i: init[i] for i in c if i in init}, solver_opts, cmesh, timing,
                                            checkpoint is not None, max(0, snapshot_every)))
                    for c in chunks]
            pending = set(futs)
            while pending:
                done, pending = wait(pending, timeout=0.3, return_when=FIRST_COMPLETED)
                while True:
                    try:
                        msg = queue.get_nowait()
                    except Exception:                       # noqa: BLE001
                        break
                    if msg[0] == "iter":
                        d = msg[1]
                        if control is not None and control.monitor is not None:
                            control.monitor(d)
                        if "rn" in d and callback and callback(count[0], n, d["it"], d["rn"], None):
                            stop_ev.set()
                    elif msg[0] == "snapshot":
                        snapshot(msg[1], msg[2])
                    elif msg[0] == "point":
                        _, i, r = msg
                        out[i] = r
                        if on_done(i, r):
                            stop_ev.set()
                    elif msg[0] == "done":
                        count[0] += 1
                        if callback:
                            class _R:                       # лёгкая сводка для строки состояния
                                pass
                            rr = _R()
                            rr.alpha, rr.cl, rr.status = msg[2], msg[3], msg[4]
                            if callback(count[0], n, 0, 0.0, rr):
                                stop_ev.set()
                for f in done:
                    for i, r in f.result():
                        out[i] = r
                if control is not None:
                    if control.stop:
                        stop_ev.set()
                    if control.skip:
                        skip_gen.value += 1
                        control.skip = False
                    if control.cfl_factor != 1.0:
                        cfl_gen.value += max(1, int(round(-np.log2(control.cfl_factor))))
                        control.cfl_factor = 1.0
                    if control.rollback:
                        back_gen.value += 1
                        control.rollback = False
                    if bool(control.pause) != ext[0].is_set():
                        (ext[0].set if control.pause else ext[0].clear)()
                    if control.cfl_set is not None:
                        ext[2].value = float(control.cfl_set)
                        ext[3].value = int(bool(control.cfl_hold))
                        ext[1].value += 1
                        control.cfl_set = None
    finally:
        if keep is None:
            os.environ.pop("XLA_FLAGS", None)
        else:
            os.environ["XLA_FLAGS"] = keep
        mgr.shutdown()
    return out, mesh
