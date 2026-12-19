"""Conversions for explicitly specified SST inlet turbulence.

Tu is an intensity in percent; viscosity_ratio is mu_t/mu, not a percentage.
The velocity scale is U_inf and the length scale is the reference chord:
k/U_inf**2 = 3/2 (Tu/100)**2, omega*c/U_inf = (k/U_inf**2) Re/(mu_t/mu).
These conversions specify the inlet, not the intensity remaining at the body.
"""
from __future__ import annotations

import math
import sys


def _positive(value, name):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(name + " must be a finite positive number") from error
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(name + " must be a finite positive number")
    return result


def sst_inlet_coefficients(tu_percent, viscosity_ratio, reynolds):
    """Return (k_inf/U_inf**2, omega_inf*c/U_inf) for Tu and mu_t/mu.

    There is no transition-correlation cap on Tu. All inputs and derived
    coefficients must be positive and representable as finite float64 values.
    """
    intensity = _positive(tu_percent, "Tu, %") / 100.0
    ratio = _positive(viscosity_ratio, "mu_t/mu")
    reynolds = _positive(reynolds, "Re")
    try:
        k_relative = 1.5 * intensity ** 2
        omega_relative = k_relative * reynolds / ratio
    except OverflowError as error:
        raise ValueError("SST inlet coefficients are outside float64 range") from error
    return (_positive(k_relative, "k_inf/U_inf**2"),
            _positive(omega_relative, "omega_inf*c/U_inf"))


def sa_chi_for_viscosity_ratio(viscosity_ratio, cv1=7.1):
    """Invert mu_t/mu = chi * fv1(chi) for the positive SA inlet variable.

    Used only to prepare an explicitly configured SST calculation with SA.
    SA transports nu_tilde rather than the eddy viscosity itself.
    """
    ratio = _positive(viscosity_ratio, "mu_t/mu")
    cv1 = _positive(cv1, "SA cv1")
    # The small-chi asymptote supplies a relative bracket even for tiny ratios.
    estimate = max(ratio, math.exp((math.log(ratio) + 3 * math.log(cv1)) / 4))
    if estimate > sys.float_info.max / 2:
        return ratio                         # fv1 differs from one below float64 resolution
    low, high = 0.0, 2.0 * estimate
    for _ in range(96):
        chi = low + 0.5 * (high - low)
        if chi <= cv1:
            cube = (chi / cv1) ** 3
            value = chi * (cube / (1.0 + cube))
        else:
            value = chi / (1.0 + (cv1 / chi) ** 3)
        if value < ratio:
            low = chi
        else:
            high = chi
    return low + 0.5 * (high - low)
