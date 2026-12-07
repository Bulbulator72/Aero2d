"""Локальная обратная задача для замкнутого одноэлементного профиля."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

from .geometry import Airfoil, repanel
from .panel import PanelSolver


@dataclass(frozen=True)
class Surface:
    x: np.ndarray
    speed: np.ndarray
    cp: np.ndarray


@dataclass(frozen=True)
class Analysis:
    upper: Surface
    lower: Surface
    cl: float
    cm: float


@dataclass(frozen=True)
class Result:
    foil: Airfoil
    before: Analysis
    after: Analysis
    rms_before: float
    rms_after: float
    max_displacement: float
    evaluations: int
    converged: bool


def _check_shape(coords: np.ndarray) -> int:
    """Разбить нормированный контур на две непересекающиеся стороны."""
    if not np.all(np.isfinite(coords)):
        raise ValueError("Координаты профиля должны быть конечными.")
    x, y = coords.T
    nose = int(np.argmin(x))
    if nose < 2 or nose > len(x) - 3:
        raise ValueError("Нужен контур от задней кромки через носик до задней кромки.")
    sides = slice(nose, None, -1), slice(nose, None)
    if any(np.any(np.diff(x[side]) <= 0) for side in sides):
        raise ValueError("Обе стороны профиля должны иметь однозначную координату y(x).")
    stations = np.union1d(x[sides[0]], x[sides[1]])[1:-1]
    thickness = np.interp(stations, x[sides[0]], y[sides[0]])
    thickness -= np.interp(stations, x[sides[1]], y[sides[1]])
    if np.any(thickness <= 0):
        raise ValueError("Верхняя и нижняя стороны профиля пересекаются.")
    return nose


@dataclass(frozen=True)
class _Contour:
    original: np.ndarray
    points: np.ndarray
    chord: float
    reversed_order: bool
    nose: int

    @classmethod
    def from_foil(cls, foil: Airfoil) -> _Contour:
        x = np.asarray(foil.x, float)
        y = np.asarray(foil.y, float)
        if x.ndim != 1 or y.shape != x.shape or len(x) < 11:
            raise ValueError("Для обратной задачи нужны координаты одного контура профиля.")
        original = np.column_stack((x, y))
        if not np.all(np.isfinite(original)):
            raise ValueError("Координаты профиля должны быть конечными.")
        chord = float(np.ptp(x))
        if not np.isfinite(chord) or chord <= 0:
            raise ValueError("Хорда профиля должна быть положительной и конечной.")
        if np.linalg.norm(original[0] - original[-1]) > 1e-8 * chord:
            raise ValueError("Нужен замкнутый профиль с острой задней кромкой.")
        if np.max(x) - x[0] > 1e-8 * chord:
            raise ValueError("Начало контура должно совпадать с задней кромкой.")
        points = (original - original[np.argmin(x)]) / chord
        points[-1] = points[0]
        xn, yn = points.T
        reversed_order = bool(np.dot(xn[:-1], yn[1:]) < np.dot(xn[1:], yn[:-1]))
        if reversed_order:
            points = points[::-1].copy()
        nose = _check_shape(points)
        return cls(original, points, chord, reversed_order, nose)


def _check_conditions(alpha: float, mach: float, n_side: int) -> None:
    if not np.isfinite(alpha):
        raise ValueError("Угол атаки должен быть конечным.")
    if not np.isfinite(mach) or not 0 <= mach < 1:
        raise ValueError("Число Маха должно быть в диапазоне 0 ≤ M < 1.")
    if not isinstance(n_side, (int, np.integer)) or n_side < 12:
        raise ValueError("Нужно не менее 12 панельных узлов на сторону.")


def _evaluate(points: np.ndarray, name: str, alpha: float, mach: float, n_side: int) -> Analysis:
    panel = repanel(Airfoil(*points.T, name), n_side=n_side, keep_frame=True)
    mid = _check_shape(panel.coords())
    solution = PanelSolver(panel).solve(alpha, mach)
    if not np.all(np.isfinite([solution.cl, solution.cm])) or not (
        np.all(np.isfinite(solution.ue)) and np.all(np.isfinite(solution.cp))
    ):
        raise ValueError("Панельный расчёт дал неконечные значения.")

    def surface(indices: slice) -> Surface:
        return Surface(solution.x[indices], np.abs(solution.ue[indices]), solution.cp[indices])

    return Analysis(
        surface(slice(mid, None, -1)),
        surface(slice(mid, None)),
        float(solution.cl),
        float(solution.cm),
    )


def analyze(foil: Airfoil, alpha: float, mach: float = 0.0, n_side: int = 80) -> Analysis:
    """Рассчитать |Ue|/U∞ и Cp на сторонах с координатами, нормированными по хорде.

    Скорость соответствует несжимаемому панельному решению. К Cp, Cl и Cm
    применяется поправка Кармана–Цяня при Mach > 0.
    """
    _check_conditions(alpha, mach, n_side)
    contour = _Contour.from_foil(foil)
    return _evaluate(contour.points, foil.name, alpha, mach, n_side)


def _smoothstep(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, 0.0, 1.0)
    return z**3 * (10.0 - 15.0 * z + 6.0 * z**2)


def _surface(analysis: Analysis, side: str) -> Surface:
    if side == "upper":
        return analysis.upper
    if side == "lower":
        return analysis.lower
    raise ValueError("Нужно выбрать верхнюю или нижнюю поверхность.")


def make_target(analysis: Analysis, side: str, x0: float, x1: float) -> tuple[np.ndarray, np.ndarray]:
    """Предложить сглаженное распределение внутри участка, закрепив его концы."""
    surface = _surface(analysis, side)
    if not 0 <= x0 < x1 <= 1:
        raise ValueError("Границы участка должны удовлетворять 0 ≤ x₁ < x₂ ≤ 1.")
    x = np.linspace(x0, x1, 41)
    speed = np.interp(x, surface.x, surface.speed)
    z = np.linspace(0.0, 1.0, len(x))
    weight = _smoothstep(z / 0.2) * _smoothstep((1 - z) / 0.2)
    smoothed = gaussian_filter1d(speed, sigma=0.16 * (len(x) - 1))
    return x, speed + weight * (smoothed - speed)


@dataclass(frozen=True)
class _Trial:
    analysis: Analysis
    shift: np.ndarray
    rms: float
    margins: np.ndarray


def _displacement_basis(positions: np.ndarray) -> np.ndarray:
    unit_positions = (positions[1:-1] - positions[0]) / (positions[-1] - positions[0])
    count = min(12, len(unit_positions))
    knots = np.r_[np.zeros(4), np.linspace(0, 1, count - 2)[1:-1], np.ones(4)]
    basis = BSpline.design_matrix(unit_positions, knots, 3).toarray()
    taper = _smoothstep(unit_positions / 0.16) * _smoothstep((1 - unit_positions) / 0.16)
    return basis * taper[:, None]


def optimize(
    foil: Airfoil,
    alpha: float,
    side: str,
    x_target: np.ndarray,
    speed_target: np.ndarray,
    *,
    mach: float = 0.0,
    max_displacement: float = 0.002,
    max_delta_cl: float = 0.03,
    max_delta_cm: float = 0.01,
    n_side: int = 80,
    progress=None,
) -> Result:
    """Подогнать профиль к заданной скорости локальными смещениями по нормали.

    Угол атаки фиксирован. Смещение задано в долях хорды, пределы |ΔCl| и |ΔCm|
    относятся к исходному профилю. progress(число расчётов, RMS) позволяет
    отслеживать ход подбора и прервать его исключением.
    """
    _check_conditions(alpha, mach, n_side)
    x_target, speed_target = np.asarray(x_target, float), np.asarray(speed_target, float)
    if (
        x_target.ndim != 1 or len(x_target) < 3 or x_target.shape != speed_target.shape
        or not np.all(np.isfinite(x_target)) or not np.all(np.isfinite(speed_target))
        or x_target[0] < 0 or x_target[-1] > 1 or np.any(np.diff(x_target) <= 0)
        or np.any(speed_target < 0)
    ):
        raise ValueError("Задайте возрастающие x/c и конечные неотрицательные скорости цели.")
    limits = np.array([max_delta_cl, max_delta_cm], float)
    if not np.isfinite(max_displacement) or max_displacement <= 0:
        raise ValueError("Предельное смещение должно быть положительным и конечным.")
    if np.any(~np.isfinite(limits)) or np.any(limits < 0):
        raise ValueError("Пределы изменения Cl и Cm должны быть неотрицательными и конечными.")

    contour = _Contour.from_foil(foil)
    points = contour.points
    before = _evaluate(points, foil.name, alpha, mach, n_side)
    surface = _surface(before, side)
    side_indices = np.arange(len(points))
    side_indices = side_indices[contour.nose::-1] if side == "upper" else side_indices[contour.nose:]
    positions = points[side_indices, 0]
    inside = (positions >= x_target[0]) & (positions <= x_target[-1])
    indices = side_indices[inside]
    if len(indices) < 6:
        raise ValueError("В выбранном участке нужно не менее шести исходных точек контура.")

    # Две крайние исходные точки внутри участка служат якорями. За счёт этого
    # остаются на месте и точки, и отрезки контура за пределами участка.
    basis = _displacement_basis(points[indices, 0])
    moved = indices[1:-1]
    edges = np.diff(points, axis=0)
    tangents = edges / np.linalg.norm(edges, axis=1)[:, None]
    vertex_tangents = tangents[moved - 1] + tangents[moved]
    vertex_tangents /= np.linalg.norm(vertex_tangents, axis=1)[:, None]
    normals = np.column_stack((vertex_tangents[:, 1], -vertex_tangents[:, 0]))

    def rms(surface: Surface) -> float:
        residual = np.interp(x_target, surface.x, surface.speed) - speed_target
        scale = np.max(np.abs(residual))
        return float(scale * np.sqrt(np.mean((residual / scale)**2))) if scale else 0.0

    rms_before = rms(surface)
    candidate_name = foil.name + " (inverse)"
    zero = np.zeros(basis.shape[1])
    initial = _Trial(before, np.zeros_like(normals), rms_before, np.r_[limits, limits])
    best = initial
    loss_scale = max(rms_before, 0.02)
    best_objective = 0.5 * (rms_before / loss_scale)**2
    constraint_scale = np.maximum(initial.margins, 1e-5)
    evaluations = 1

    @lru_cache(maxsize=32)
    def trial(control: tuple[float, ...]) -> _Trial | None:
        nonlocal evaluations
        coefficients = np.asarray(control)
        if not np.any(coefficients):
            return initial
        shift = max_displacement * (basis @ coefficients)[:, None] * normals
        modified = points.copy()
        modified[moved] += shift
        try:
            _check_shape(modified)
            after = _evaluate(modified, candidate_name, alpha, mach, n_side)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return None
        new_rms = rms(_surface(after, side))
        delta = np.array([after.cl - before.cl, after.cm - before.cm])
        evaluations += 1
        if progress is not None:
            progress(evaluations, new_rms)
        return _Trial(after, shift, new_rms, np.r_[limits - delta, limits + delta])

    def objective(coefficients: np.ndarray) -> float:
        nonlocal best, best_objective
        current = trial(tuple(coefficients))
        if current is None:
            return 10.0
        roughness = np.mean(np.diff(coefficients, n=2)**2)
        penalty = 0.0005 * np.mean(coefficients**2) + 0.001 * roughness
        cost = float(0.5 * (current.rms / loss_scale)**2 + penalty)
        if cost < best_objective and np.all(current.margins >= 0):
            best, best_objective = current, cost
        return cost

    def constraints(coefficients: np.ndarray) -> np.ndarray:
        current = trial(tuple(coefficients))
        return current.margins / constraint_scale if current is not None else -np.ones(4)

    if progress is not None:
        progress(evaluations, rms_before)
    if rms_before == 0:
        return Result(foil, before, before, 0.0, 0.0, 0.0, evaluations, True)
    fit = minimize(
        objective, zero, method="SLSQP",
        bounds=[(-1.0, 1.0)] * len(zero),
        constraints={"type": "ineq", "fun": constraints},
        options={"maxiter": 38, "ftol": 1e-7, "eps": 1e-4},
    )
    final = contour.original.copy()
    original_indices = len(points) - 1 - moved if contour.reversed_order else moved
    final[original_indices] += contour.chord * best.shift
    actual_shift = np.linalg.norm(final[original_indices] - contour.original[original_indices], axis=1)
    improved = best.rms < rms_before
    result_foil = Airfoil(*final.T, candidate_name if improved else foil.name)
    return Result(
        result_foil, before, best.analysis, rms_before, best.rms,
        float(np.max(actual_shift) / contour.chord), evaluations, bool(fit.success and improved),
    )
