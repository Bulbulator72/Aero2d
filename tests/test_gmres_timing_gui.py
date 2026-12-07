"""Display and copy actual CFL and linear work from completed RANS attempts."""

import numpy as np

from aero2d import core
from tests.test_icem_gui import Value
from tests.test_live_rans_plots import iteration, residual_view
from tests.test_rans_timing import summary, timing


def diagnostics():
    last = dict(attempt=105, iteration_seconds=39.8, cfl=850., order=2, steps=67,
                retry_steps=27, retried=True, linear_seconds=38.2, residual=0.005)
    early = dict(position="early", first=2, last=21, count=20, iteration_seconds=3.6,
                 cfl=15., steps=5., linear_seconds=2.2, retries=0, orders=[1, 2])
    recent = dict(early, position="recent", first=86, last=105, iteration_seconds=33.5,
                  cfl=800., steps=60.5, linear_seconds=31.9, retries=8, orders=[2])
    return dict(linear_last=last, linear_windows=[early, recent])


def clipboard_view():
    app, _ = residual_view(live_plots=False)
    app.res_timing = Value("")
    copied = []
    app.clipboard_clear = copied.clear
    app.clipboard_append = copied.append
    return app, copied


def test_clipboard_includes_first_active_phase_and_last_actual_cfl():
    app, copied = clipboard_view()
    snap = dict(timing(), **diagnostics())
    snap.update(completed=105, iteration_seconds=39.8, prep_seconds=8.1)
    app._on_iter(dict(iteration(106), cfl=1000., timing=snap))

    assert "CFL 1e+03" in app.res_state.get()
    assert "Попытка 105 — 39.80 с, CFL 850, GMRES 67" in app.res_timing.get()
    app.copy_rans_timing()
    assert "SST, рабочая сетка" in copied[0] and "этап продолжается" in copied[0]
    assert "Начало этапа · попытки 2–21 (20)" in copied[0]
    assert "Недавний отрезок · попытки 86–105 (20)" in copied[0]
    assert "медианы 33.50 с/попытку, CFL 800, GMRES 60.5" in copied[0]
    assert "из них повтор GMRES 27" in copied[0]
    assert "истинная линейная невязка 0.005" in copied[0]


def test_clipboard_combines_completed_and_active_phases_without_duplication():
    app, copied = clipboard_view()
    app._on_iter(dict(alpha=4., it=6, timing_summary=summary("sa", True)))
    app._on_iter(dict(iteration(6), timing=dict(timing(), **diagnostics())))
    app.copy_rans_timing()
    assert copied[0].count("SA, грубая сетка") == copied[0].count("SST, рабочая сетка") == 1
    assert copied[0].count("этап продолжается") == 1

    app._on_iter(dict(alpha=4., it=6, timing_summary=dict(summary(), **diagnostics())))
    app.copy_rans_timing()
    assert copied[0].count("SST, рабочая сетка") == 1
    assert "этап продолжается" not in copied[0]


def test_copied_timing_includes_adaptive_cfl_note():
    app, copied = clipboard_view()
    stage = dict(summary(), **diagnostics(), cfl_mode="adaptive")
    stage["linear_last"]["cfl_note"] = "повторы GMRES"
    app._on_iter(dict(alpha=4., it=106, timing_summary=stage))
    app.copy_rans_timing()
    assert "адаптивный CFL" in copied[0]
    assert "CFL · повторы GMRES" in copied[0]


def test_linear_windows_survive_session_round_trip(tmp_path):
    app, copied = clipboard_view()
    app._on_iter(dict(alpha=4., it=106, timing_summary=dict(summary(), **diagnostics())))
    polar = core.Polar("Контроль", "rans", .15, np.array([4.]), np.array([.65]), np.array([.017]),
                      np.array([.05]), np.array([True]), field_ctx=dict(method="rans", alpha=[4.], history=[None]))
    app._save_rans_timing(polar)
    path = str(tmp_path / "gmres.a2d")
    core.save_session([polar], path)
    app.polars = core.load_session(path)
    app.res_src.set(polar.label)
    app.copy_rans_timing()

    assert "Попытка 105 — 39.80 с, CFL 850, GMRES 67" in copied[0]
    assert "повторов GMRES 8 · порядок 2" in copied[0]
