"""Use the native ILU only on request and report the effective backend."""
from types import SimpleNamespace

import pytest

from aero2d.gui import App
from tests.test_icem_gui import Value
from tests.test_live_rans_plots import residual_view
from tests.test_rans_timing import summary


@pytest.mark.parametrize("requested", [None, False, True])
def test_native_ilu_option_is_opt_in(requested):
    settings = SimpleNamespace(
        cfl_vars={key: Value(value) for key, value in {
            "cfl_start": "5", "cfl_limit": "3000", "cfl_growth": "1.25",
            "rollback_factor": "100", "first_order": "30",
        }.items()},
        rb_auto=Value(True), cfl_turb=Value("авто"), prec_fill=Value("3"),
        lim_zone=Value("у задних кромок"), LIMITER_ZONES=App.LIMITER_ZONES,
        turb_model=Value(next(label for label, model in App.TURB_MODELS.items() if model == "sa")),
        TURB_MODELS=App.TURB_MODELS,
    )
    if requested is not None:
        settings.native_ilu = Value(requested)
    options = App.solver_settings(settings)
    assert options["native_ilu"] is bool(requested)
    assert options["prec_fill"] == 3


@pytest.mark.parametrize("backend, requested, label", [
    ("native-float64", True, "native-float64"),
    ("jax", True, "jax (резерв)"),
    ("jax", False, "jax"),
])
def test_actual_ilu_backend_appears_in_live_and_copied_timing(backend, requested, label):
    app, _ = residual_view(live_plots=False)
    app.res_timing = Value("")
    app._on_iter(dict(alpha=4., it=6, timing_summary=dict(
        summary(), ilu_backend=backend, native_requested=requested,
    )))
    assert f" ·   {label}   · " in app.res_timing.get()
    copied = []
    app.clipboard_clear = copied.clear
    app.clipboard_append = copied.append
    app.copy_rans_timing()
    assert f" · {label} · " in copied[0]
