"""SST inlet units, legacy compatibility and SA preparation; no CFD iterations."""
from types import SimpleNamespace

import numpy as np
import pytest

from aero2d.rans import CV1, GAM, SST_B1, SST_B2, SST_BS, RansSolver
from aero2d.sst_inlet import sa_chi_for_viscosity_ratio, sst_inlet_coefficients


def bare_solver(**changes):
    """Exercise algebra without importing JAX, building a mesh or iterating."""
    solver = RansSolver.__new__(RansSolver)
    solver.__dict__.update(
        jnp=np, mach=0.15, re=1e6, chord=1.0, mu_inf=0.15 / 1e6,
        nu_inf=0.15 / 1e6, turbulent=True, turb_model="sst",
        sst_k_inf_rel=1e-6, sst_omega_inf_rel=5.0,
        sst_tu_percent=None, sst_viscosity_ratio=None, sst_sustaining=True,
        sst_sa_start=True, sst_prod="V", sst_vort=True,
        aft_version="2019b", ncrit=9.0, tu=None, limiter_k=5.0,
        limiter_zone="te", limiter_gather=False, zmin=0.0,
        sa_raw_grad=False, visc_raw_grad=False, rc_smooth=2,
        chi_inf=3.0, chi_inf_tr=0.1, xref=(0.25, 0.0), turb_order=1,
        xtr_u=1.0, xtr_l=1.0, lam_xtr=None, lam_xtr_table=None,
        conv=object(), gmres_tol=0.05, nc=2,
    )
    solver.__dict__.update(changes)
    return solver


def test_user_inlet_uses_percent_intensity_and_dimensionless_viscosity_ratio():
    k_relative, omega_relative = sst_inlet_coefficients(5.0, 0.05, 1e6)
    assert k_relative == pytest.approx(0.00375)
    assert omega_relative == pytest.approx(75000.0)
    # Recover the physical ratio using nu_inf=U_inf*c/Re, for arbitrary U and c.
    velocity, chord = 47.0, 0.8
    k = k_relative * velocity ** 2
    omega = omega_relative * velocity / chord
    nu = velocity * chord / 1e6
    assert k / omega / nu == pytest.approx(0.05)
    assert sst_inlet_coefficients(10.0, 0.05, 1e6)[0] == pytest.approx(4 * k_relative)


@pytest.mark.parametrize("bad", [None, 0, -1, np.nan, np.inf, -np.inf, "invalid"])
@pytest.mark.parametrize("position", range(3))
def test_invalid_physical_inputs_rejected(bad, position):
    values = [5.0, 0.05, 1e6]
    values[position] = bad
    with pytest.raises(ValueError):
        sst_inlet_coefficients(*values)


def test_nonrepresentable_coefficients_rejected():
    with pytest.raises(ValueError):
        sst_inlet_coefficients(1e308, 0.05, 1e6)
    with pytest.raises(ValueError):
        sst_inlet_coefficients(1e-300, 0.05, 1e6)


@pytest.mark.parametrize("mach, chord, k_hex", [
    (0.15, 1.0, "0x1.9999999999999p-4"),
    (0.37, 0.8, "0x1.9999999999998p-4"),
])
def test_unset_pair_preserves_accepted_freestream_bits(mach, chord, k_hex):
    solver = bare_solver(mach=mach, chord=chord)
    expected = np.array([float.fromhex(k_hex), float.fromhex("0x1.9c041f7ed8d33p+0")])
    np.testing.assert_array_equal(solver.sst_inf(), expected)
    np.testing.assert_array_equal(solver.freestream(0)[4:], expected)
    assert solver.sst_inlet_coefficients() == (1e-6, 5.0)
    solver.sst_k_inf_rel, solver.sst_omega_inf_rel = 2e-6, 7.0
    assert solver.sst_inlet_coefficients() == (2e-6, 7.0)


@pytest.mark.parametrize("settings", [dict(sst_tu_percent=5), dict(sst_viscosity_ratio=0.05)])
def test_partial_explicit_pair_rejected(settings):
    with pytest.raises(ValueError, match="both"):
        bare_solver(**settings).freestream(0)


def test_actual_inlet_values_and_sustaining_switch_invalidate_function_key():
    solver = bare_solver(sst_tu_percent=5.0, sst_viscosity_ratio=0.05)
    first = solver._fn_key()
    solver.re = 2e6
    assert solver._fn_key() != first
    second = solver._fn_key()
    solver.sst_viscosity_ratio = 0.1
    assert solver._fn_key() != second
    third = solver._fn_key()
    solver.sst_tu_percent = 3.0
    assert solver._fn_key() != third
    fourth = solver._fn_key()
    solver.sst_sustaining = False
    assert solver._fn_key() != fourth
    # In explicit mode changing unused legacy values must not select a new graph.
    fifth = solver._fn_key()
    solver.sst_k_inf_rel, solver.sst_omega_inf_rel = 1e-8, 500.0
    assert solver._fn_key() == fifth


@pytest.mark.parametrize("ratio", [1e-200, 1e-10, 0.05, 0.21, 1.0, 10.0, 1e12])
def test_sa_inlet_is_inverted_eddy_viscosity_not_nu_tilde(ratio):
    chi = sa_chi_for_viscosity_ratio(ratio)
    cube = (chi / CV1) ** 3
    recovered = chi * cube / (1 + cube)
    assert recovered == pytest.approx(ratio, rel=2e-14, abs=0.0)
    assert chi >= ratio


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_sa_inverse_rejects_nonphysical_ratio(bad):
    with pytest.raises(ValueError):
        sa_chi_for_viscosity_ratio(bad)


def test_uniform_inlet_sources_and_optional_decay():
    solver = bare_solver(sst_tu_percent=5.0, sst_viscosity_ratio=0.05)
    w = np.tile(solver.freestream(0), (3, 1))
    gradients = np.zeros((3, 6, 2))
    distances = np.full(3, 100.0)
    mut, f1, sustaining_source = solver.sst_cell(w, gradients, distances)
    np.testing.assert_allclose(mut / solver.mu_inf, 0.05, rtol=2e-14)
    np.testing.assert_allclose(sustaining_source, 0.0, atol=1e-9)
    solver.sst_sustaining = False
    _, _, decay_source = solver.sst_cell(w, gradients, distances)
    k = w[:, 4] * solver.k_ref
    omega = solver.om_ref * np.exp(w[:, 5])
    beta = f1 * SST_B1 + (1 - f1) * SST_B2
    np.testing.assert_allclose(decay_source[:, 0], -SST_BS * omega * k / solver.k_ref)
    np.testing.assert_allclose(decay_source[:, 1], -beta * omega)
    assert np.all(decay_source < 0)


def test_uniform_sa_to_sst_conversion_has_requested_high_omega_and_k():
    solver = bare_solver(sst_tu_percent=5.0, sst_viscosity_ratio=0.05)
    solver.wall_d = np.full(3, 100.0)
    solver._lsq = lambda velocity: np.zeros((3, 2, 2))
    sa_primitive = np.tile(solver.freestream(0)[:5], (3, 1))
    sa_primitive[:, 4] = sa_chi_for_viscosity_ratio(0.05)
    sa_state = solver.cons(sa_primitive)
    converted = solver._convert_state(sa_state, solver.freestream(0))
    np.testing.assert_array_equal(converted[:, :4], sa_state[:, :4])
    expected = np.tile(solver.freestream(0)[4:], (3, 1))
    np.testing.assert_allclose(converted[:, 4:], expected, rtol=2e-14)
    assert solver.om_ref * np.exp(converted[0, 5]) == pytest.approx(11250.0)


def test_cold_sst_preparation_maps_sa_inlet_and_restores_model_settings():
    solver = bare_solver(sst_tu_percent=5.0, sst_viscosity_ratio=0.05)
    calls = []

    def fake_solve(alpha, state, *args):
        calls.append((solver.turb_model, solver.chi_inf, state))
        return SimpleNamespace(state=np.ones((2, solver.nv)), iterations=7, cl=0.0, status="test")

    solver.solve = fake_solve
    result = RansSolver.solve(solver, 0.0)
    assert calls[0][0] == "sa"
    assert calls[0][1] == sa_chi_for_viscosity_ratio(0.05)
    assert calls[1][0:2] == ("sst", 3.0)
    assert solver.turb_model == "sst" and solver.chi_inf == 3.0
    assert result.iterations == 14


def test_failed_sa_preparation_restores_original_model_and_chi():
    solver = bare_solver(sst_tu_percent=5.0, sst_viscosity_ratio=0.05)

    def fail(*args):
        raise RuntimeError("preparation failed")

    solver.solve = fail
    with pytest.raises(RuntimeError, match="preparation failed"):
        RansSolver.solve(solver, 0.0)
    assert solver.turb_model == "sst" and solver.chi_inf == 3.0
