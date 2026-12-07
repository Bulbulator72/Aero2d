import numpy as np
import pytest

from aero2d.geometry import Airfoil, naca4
from aero2d.inverse_design import analyze, make_target, optimize


def test_inverse_design_automatically_reduces_local_speed_defect():
    clean = naca4("0009", n_side=101)
    source = Airfoil(clean.x.copy(), clean.y.copy(), "NACA 0009 with a kink")
    nose = int(np.argmin(source.x))
    source.y[:nose] += 0.0018 * np.maximum(0.0, 1.0 - abs(source.x[:nose] - 0.46) / 0.075)
    original = source.coords()
    alpha, mach = 2.0, 0.1
    max_shift, max_cl, max_cm = 0.002, 0.0007, 0.00012

    before = analyze(source, alpha, mach)
    stations, target = make_target(before, "upper", 0.34, 0.58)
    np.testing.assert_array_equal(stations[[0, -1]], [0.34, 0.58])
    np.testing.assert_array_equal(
        target[[0, -1]], np.interp(stations[[0, -1]], before.upper.x, before.upper.speed)
    )
    result = optimize(
        source, alpha, "upper", stations, target, mach=mach, max_displacement=max_shift,
        max_delta_cl=max_cl, max_delta_cm=max_cm,
    )

    assert result.rms_after < 0.65 * result.rms_before
    assert 0 < result.max_displacement <= max_shift
    assert abs(result.after.cl - result.before.cl) <= max_cl
    assert abs(result.after.cm - result.before.cm) <= max_cm
    np.testing.assert_array_equal(source.coords(), original)
    selected = np.flatnonzero(
        (source.x >= stations[0]) & (source.x <= stations[-1]) & (np.arange(source.n) < nose)
    )
    fixed = np.ones(source.n, dtype=bool)
    fixed[selected[1:-1]] = False
    np.testing.assert_array_equal(result.foil.coords()[fixed], original[fixed])

    # The velocity should also improve against the true smooth profile at a separate
    # panel density, where neither the target nor the candidate was fitted.
    check_stations = np.linspace(stations[0], stations[-1], 97)
    check_ref = analyze(clean, alpha, mach, n_side=140).upper
    reference = np.interp(check_stations, check_ref.x, check_ref.speed)

    def check_error(foil):
        surface = analyze(foil, alpha, mach, n_side=140).upper
        predicted = np.interp(check_stations, surface.x, surface.speed)
        return np.linalg.norm(predicted - reference)

    assert check_error(result.foil) < 0.8 * check_error(source)


def test_inverse_design_accepts_reverse_contour_and_mach_corrects_cp():
    foil = naca4("2412")
    reversed_foil = Airfoil(foil.x[::-1], foil.y[::-1], foil.name)
    incompressible = analyze(foil, 2.0, n_side=40)
    corrected = analyze(reversed_foil, 2.0, mach=0.2, n_side=40)
    for before, after in ((incompressible.upper, corrected.upper),
                          (incompressible.lower, corrected.lower)):
        assert np.all(np.diff(after.x) > 0)
        np.testing.assert_allclose(before.speed, after.speed)
        np.testing.assert_allclose(before.cp, 1 - after.speed**2)
        assert np.max(abs(before.cp - after.cp)) > 1e-3


def test_inverse_design_rejects_open_and_crossing_contours():
    with pytest.raises(ValueError, match="замкнутый"):
        analyze(naca4("0009", closed_te=False), 0.0)

    crossed = naca4("0009")
    nose = int(np.argmin(crossed.x))
    crossed.y[nose // 2] *= -2
    with pytest.raises(ValueError, match="пересекаются"):
        analyze(crossed, 0.0)


def test_inverse_design_can_cancel_from_progress():
    foil = naca4("0009", n_side=61)
    n_side = 40
    baseline = analyze(foil, 2.0, n_side=n_side)
    stations, target = make_target(baseline, "lower", 0.25, 0.75)

    class Cancelled(Exception):
        pass

    def stop_after_first_trial(evaluations, rms):
        assert np.isfinite(rms)
        if evaluations == 2:
            raise Cancelled

    with pytest.raises(Cancelled):
        optimize(foil, 2.0, "lower", stations, target, n_side=n_side, progress=stop_after_first_trial)
