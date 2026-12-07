"""Live and saved phase timings are independent of residual plot resets."""
from time import monotonic
from types import SimpleNamespace

import numpy as np

from aero2d import core
from tests.test_icem_gui import Value
from tests.test_live_rans_plots import iteration, residual_view


def timing(model="sst", coarse=False):
    return dict(alpha=4., model=model, cells=12000 if coarse else 150000, coarse=coarse,
                seconds=29.2, completed=5, iteration_seconds=2.3, ilu_fill=3, re=6e6)


def summary(model="sst", coarse=False):
    return dict(timing(model, coarse), prep_seconds=8.1, median_seconds=2.2, status="сошлось")


def test_timing_visible_without_plots_and_phase_summary_survives_iteration_reset():
    app, draws = residual_view(live_plots=False)
    app.res_timing = Value("")
    app._on_iter(dict(iteration(5), timing=timing("sa", True)))
    assert "SA, грубая сетка (12 000 ячеек)" in app.res_timing.get()
    assert "итерация 2.30 с" in app.res_timing.get()
    app._on_iter(dict(alpha=4., it=6, timing_summary=summary("sa", True)))
    assert "медиана 2.20 с/итерацию" in app.res_timing.get()
    app._on_iter(dict(iteration(1), timing=timing()))
    assert "SST, рабочая сетка (150 000 ячеек)" in app.res_timing.get()
    app._on_iter(dict(alpha=4., it=6, timing_summary=summary()))
    assert not draws
    assert app._live["angles"][4.]["it"] == [1]
    assert app._live["timing"]["stages"] == [summary("sa", True), summary()]


def test_timing_summary_survives_session_round_trip_and_can_be_copied(tmp_path):
    app, _ = residual_view(live_plots=False)
    app.res_timing = Value("")
    app._live["run_started"] = monotonic() - 70.
    app._on_iter(dict(alpha=4., it=6, timing_summary=summary("sa", True)))
    app._on_iter(dict(alpha=4., it=6, timing_summary=summary()))
    app.btn_run = app.btn_stop = app.btn_skip = SimpleNamespace(configure=lambda **_: None)
    app._reset_pause = lambda: None
    app.progress = {}
    app._finish()
    angle = np.array([4.])
    polar = core.Polar("Контроль", "rans", 0.15, angle, np.array([.65]), np.array([.017]),
                       np.array([.05]), np.array([True]), field_ctx={"method": "rans", "alpha": angle,
                                                                  "history": [None]})
    app._save_rans_timing(polar)
    path = str(tmp_path / "timing.a2d")
    core.save_session([polar], path)
    app.polars = core.load_session(path)
    app.res_src.set(polar.label)
    assert app._res_data()["timing"]["run_seconds"] >= 70.
    copied = []
    app.clipboard_clear = copied.clear
    app.clipboard_append = copied.append
    app.copy_rans_timing()
    assert "Время запуска" in copied[0]
    assert "SA, грубая сетка" in copied[0] and "SST, рабочая сетка" in copied[0]
    assert "ILU(3)" in copied[0] and "медиана без первой 2.200 с/итерацию" in copied[0]


def test_legacy_history_without_timing_has_empty_timing_text():
    app, _ = residual_view()
    app.res_timing = Value("предыдущая сводка")
    app.res_src.set("Старый расчёт")
    angle = np.array([4.])
    app.polars = [SimpleNamespace(label=app.res_src.get(), method="rans", alpha=angle,
                                  field_ctx={"history": [None], "alpha": angle})]
    app._show_res_timing(app._res_data())
    assert app.res_timing.get() == ""
