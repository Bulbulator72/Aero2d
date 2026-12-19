"""Bounded coordinate shear for a curved interface between two wall layers."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import linprog


@dataclass(frozen=True)
class SlotSeparator:
    frame: np.ndarray
    curve: CubicSpline
    clearance: float
    slope: float

    def _offset(self, x):
        return self.curve(np.clip(x, self.curve.x[0], self.curve.x[-1]))

    def flatten(self, coordinates):
        points = coordinates @ self.frame
        points[..., 1] -= self._offset(points[..., 0])
        return points

    def restore(self, coordinates):
        points = coordinates.copy()
        points[..., 1] += self._offset(points[..., 0])
        return points @ self.frame.T


def _envelope(ring, x, lower):
    """Intersect vertical lines with the exact piecewise-linear contour."""
    start, end = ring, np.roll(ring, -1, axis=0)
    dx = end[:, 0] - start[:, 0]
    vertical = dx == 0.
    select = np.min if lower else np.max
    missing = np.inf if lower else -np.inf
    result = np.empty(len(x))
    for first in range(0, len(x), 128):
        last = first + 128
        offset = x[first:last, None] - start[:, 0]
        inside = (offset >= np.minimum(dx, 0.)) & (offset <= np.maximum(dx, 0.))
        values = start[:, 1] + offset / np.where(vertical, 1., dx) * (end[:, 1]-start[:, 1])
        values[:, vertical] = select(np.vstack((start[vertical, 1], end[vertical, 1])), axis=0)
        result[first:last] = select(np.where(inside, values, missing), axis=1)
    return result


def _projected_gap(main, flap, chord, angle):
    cosine, sine = np.cos(angle), np.sin(angle)
    frame = np.array([[cosine, -sine], [sine, cosine]])
    upper, lower = main @ frame, flap @ frame
    x = np.unique(np.r_[upper[:, 0], lower[:, 0]])
    minimum_upper = _envelope(upper, x, lower=True)
    maximum_lower = _envelope(lower, x, lower=False)
    overlap = np.isfinite(minimum_upper) & np.isfinite(maximum_lower)
    if overlap.sum() < 2 or np.ptp(x[overlap]) < .01*chord:
        return None
    gap = float(np.min(minimum_upper[overlap] - maximum_lower[overlap]))
    if gap <= 1.e-5*chord:
        return None
    return gap, frame, upper, lower


def _fit_separator(frame, upper, lower, gap, chord):
    x_min = min(upper[:, 0].min(), lower[:, 0].min())
    x_max = max(upper[:, 0].max(), lower[:, 0].max())
    # Values at the spline knots are the unknowns. A zero end derivative
    # extends the shear without a kink toward the external boundary.
    for count in (11, 19):
        knots = np.linspace(x_min, x_max, count)
        basis = CubicSpline(knots, np.eye(count), bc_type='clamped')
        check = np.unique(np.r_[np.linspace(x_min, x_max, 257),
                                upper[:, 0], lower[:, 0], knots])
        a, b = _envelope(upper, check, lower=True), _envelope(lower, check, lower=False)
        above, below = np.isfinite(a), np.isfinite(b)
        margin = min(.002*chord, .2*gap)
        sample = basis(check)
        derivative = basis(check, 1)
        curvature = basis(check, 2)
        # Minimize the strongest shear rather than forcing the curve to
        # follow every small bend in the center of a digitized passage.
        n = len(check)
        geometry = np.column_stack((np.vstack((sample[above], -sample[below])),
                                    np.zeros(above.sum()+below.sum())))
        slope = np.column_stack((np.vstack((derivative, -derivative)), -np.ones(2*n)))
        bend = np.column_stack((np.vstack((curvature, -curvature)), np.zeros(2*n)))
        fit = linprog(
            np.r_[np.zeros(count), 1.], A_ub=np.vstack((geometry, slope, bend)),
            b_ub=np.r_[a[above]-margin, -b[below]-margin, np.zeros(2*n), np.full(2*n, 18./chord)],
            bounds=[(None, None)]*count+[(0., .85)], method='highs')
        if not fit.success:
            continue
        curve = CubicSpline(knots, fit.x[:-1], bc_type='clamped')
        offset = curve(check)
        # The contour envelope is linear between its vertices, and the
        # spline's second derivative is linear between its knots. Certify each
        # interval separately so a sparse stretch far from the slot cannot
        # consume the clearance available at the throat.
        bend_at_samples = np.abs(curve(check, 2))
        deviation = np.maximum(bend_at_samples[:-1], bend_at_samples[1:])*np.diff(check)**2/8.
        clearance = np.inf
        for distances, present in ((a-offset, above), (offset-b, below)):
            on_segment = present[:-1] & present[1:]
            between = np.minimum(distances[:-1], distances[1:]) - deviation
            clearance = min(clearance, distances[present].min(), between[on_segment].min(initial=np.inf))
        if clearance <= 1.e-6*chord:
            continue
        turning = curve.derivative(2).roots(extrapolate=False)
        slope = float(np.max(np.abs(curve(np.r_[knots, turning[np.isfinite(turning)]], 1))))
        if slope <= .9:
            return SlotSeparator(frame, curve, float(clearance), slope)
    return None


def separator_candidates(main, flap, chord):
    """Yield a bounded set of smooth, nonintersecting passage coordinates."""
    def fit(projected):
        fitted = []
        for gap, frame, upper, lower in projected:
            separator = _fit_separator(frame, upper, lower, gap, chord)
            if separator is not None:
                fitted.append(separator)
        return sorted(fitted, key=lambda item: (item.slope, -item.clearance))

    def gaps(angles):
        for angle in np.deg2rad(angles):
            candidate = _projected_gap(main, flap, chord, angle)
            if candidate is not None:
                yield candidate

    yield from fit(gaps(np.arange(-65., 66., 5.)))[:4]
    # A cove can have a narrow range of usable orientations between the
    # original directions. Try offset and steeper frames only on fallback.
    alternate = np.r_[[-80., -75., -70.], np.arange(-77.5, 80., 5.), [70., 75., 80.]]
    widest = sorted(gaps(alternate), key=lambda item: item[0], reverse=True)[:8]
    yield from fit(widest)[:3]
