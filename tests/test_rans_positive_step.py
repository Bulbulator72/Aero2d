import numpy as np
import pytest

from aero2d.rans import GAM, _limited_rans_step


def _pressure(state):
    kinetic = np.sum(state[:, 1:3] ** 2, axis=1) / (2 * state[:, 0])
    return (GAM - 1) * (state[:, 3] - kinetic)


def test_safe_rans_step_takes_full_correction():
    current = np.array([[1.0, 0.03, -0.02, 2.5, 0.0, 1.0],
                        [1.01, 0.03, 0.02, 2.4, 0.0, 1.0]])
    correction = np.full_like(current, -0.01)
    trial, factor, limited, local = _limited_rans_step(current, correction, _pressure(current), 1)

    np.testing.assert_array_equal(trial, current + correction)
    assert factor == 1 and not len(limited) and not local


@pytest.mark.parametrize("max_local_cells", [0, 1])
@pytest.mark.parametrize("density_change", [-2.0, -1.0, -1.0 + 1e-8])
def test_tiny_density_trial_must_not_distort_applied_pressure_bound(max_local_cells, density_change):
    current = np.array([[1.0, 0.0, 0.0, 2.5, 0.0], [1.0, 0.3, 0.0, 2.5, 0.0]])
    correction = np.array([[density_change, 100.0, 0.0, 0.0, 0.0], [0.02, 0.01, 0.0, 0.0, 0.0]])
    assert _pressure(current + 0.1 * correction)[0] < 0.0
    old_pressure = _pressure(current)
    trial, factor, limited, local = _limited_rans_step(current, correction, old_pressure, max_local_cells)

    assert 0.009 < factor < 0.01
    np.testing.assert_array_equal(limited, [0])
    assert local == bool(max_local_cells)
    np.testing.assert_allclose(_pressure(trial)[0], 0.8 * old_pressure[0], atol=1e-6)
    assert np.all(trial[:, 0] >= 0.8 * current[:, 0] - 1e-14)
    np.testing.assert_array_equal(trial[1], current[1] + (1.0 if local else factor) * correction[1])


def test_pressure_and_density_limits_preserve_full_steps_in_other_cells():
    current = np.tile([1.0, 0.0, 0.0, 2.5, 0.0], (3, 1))
    correction = np.array([[0.0, 0.0, 0.0, -2.0, 0.0],
                           [-1.0, 0.0, 0.0, 0.0, 0.0],
                           [0.0, 0.1, 0.0, 0.0, 0.0]])
    trial, factor, limited, local = _limited_rans_step(current, correction, _pressure(current), 2)

    assert factor == pytest.approx(0.2) and local
    np.testing.assert_array_equal(limited, [0, 1])
    np.testing.assert_allclose(_pressure(trial)[0], 0.8)
    np.testing.assert_allclose(trial[1, 0], 0.8)
    np.testing.assert_array_equal(trial[2], current[2] + correction[2])


@pytest.mark.parametrize("bad_increment", [np.nan, np.inf, -np.inf])
def test_nonfinite_correction_is_rejected_without_changing_current_state(bad_increment):
    current = np.array([[1.0, 0.0, 0.0, 2.5, 0.0]])
    correction = np.zeros_like(current)
    correction[:, -1] = bad_increment

    assert _limited_rans_step(current, correction, _pressure(current), 1) is None
    np.testing.assert_array_equal(current, [[1.0, 0.0, 0.0, 2.5, 0.0]])
