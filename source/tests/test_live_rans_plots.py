"""Recording and reviewing RANS histories independently of live drawing."""
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

from aero2d.gui import App
from tests.test_icem_gui import Value


def residual_view(visible=True, live_plots=True):
    app = App.__new__(App)
    app._live = app._new_res()
    app.res_src = Value("текущий расчёт")
    app.res_live_plots = Value(live_plots)
    app.res_state = Value("")
    app.status = Value("")
    app.t_res_frame = SimpleNamespace(winfo_viewable=lambda: visible)
    app.conv_settings = lambda: SimpleNamespace(orders=4.5)
    app._res_drawn = monotonic() - 3.
    draws = []
    app.plot_res = lambda: draws.append(app._live["last"])
    return app, draws


def iteration(number):
    return dict(alpha=4., it=number, res=np.ones(6), rn=0.25, cl=0.65, cd=0.017,
                cfl=25., rref=1., r_fs=100.)


@pytest.mark.parametrize("visible, live_plots, expected_draws", [
    (True, True, 1), (False, True, 0), (True, False, 0),
])
def test_iteration_records_history_independently_of_live_plot(visible, live_plots, expected_draws):
    app, draws = residual_view(visible, live_plots)
    app._on_iter(iteration(1))
    assert len(draws) == expected_draws
    assert app._live["angles"][4.]["it"] == [1]
    np.testing.assert_array_equal(app._live["angles"][4.]["res"], [np.ones(6)])
    if visible and not live_plots:
        assert "итерация 1" in app.res_state.get()
        assert "R = 2.50e-01" in app.res_state.get()
        assert "CFL 25" in app.res_state.get()


def test_reenabling_live_plot_displays_accumulated_history_immediately():
    app, draws = residual_view(live_plots=False)
    app.worker = SimpleNamespace(is_alive=lambda: True)
    app._on_iter(iteration(1))
    app._on_iter(iteration(2))
    app._res_drawn = monotonic()
    app.res_live_plots.set(True)
    app._refresh_live_res()
    assert app._live["angles"][4.]["it"] == [1, 2]
    assert draws == [(4., 2, 0.65, 0.017)]


def test_saved_source_is_undisturbed_while_recording_the_current_angle():
    app, draws = residual_view()
    app.res_src.set("Предыдущая поляра")
    app.res_state.set("подпись сохранённого источника")
    app._on_iter(iteration(1))
    assert app._live["angles"][4.]["it"] == [1]
    assert not draws
    assert app.res_state.get() == "подпись сохранённого источника"


def test_finished_run_draws_history_even_with_live_plots_disabled():
    app, draws = residual_view(visible=False, live_plots=False)
    app._on_iter(iteration(1))
    app._on_iter(dict(alpha=4., it=2, event="откат"))
    assert not draws
    assert app._live["events"] == [(4., 2, "откат")]
    app.btn_run = app.btn_stop = app.btn_skip = SimpleNamespace(configure=lambda **_: None)
    app._reset_pause = lambda: None
    app.progress = {}
    app._finish()
    assert draws == [(4., 1, 0.65, 0.017)]
