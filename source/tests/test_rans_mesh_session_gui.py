"""Saved mesh information and continuation in the RANS result interface."""
import queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from aero2d import gui
from tests.test_icem_gui import Value
from tests.test_live_rans_plots import residual_view


def test_saved_residuals_show_numpy_cfl():
    app, _ = residual_view()
    app.res_src.set("Открытый расчёт")
    history = dict(it=np.array([1, 2]), cfl=np.array([5.0, 7.0]), res=np.ones((2, 6)),
                   rn=np.array([5.0, 3.0]), cl=np.array([0.1, 0.1]), cd=np.array([0.01, 0.01]))
    app.polars = [SimpleNamespace(label="Открытый расчёт", method="rans", alpha=[4.0],
                                 field_ctx=dict(alpha=[4.0], history=[history]))]

    angle = app._res_data()["angles"][4.0]
    assert angle["it"] == [1, 2]
    assert angle["cfl"] == [5.0, 7.0]
    assert angle["rn"] == [5.0, 3.0]


@pytest.mark.parametrize("opts", [dict(yplus=0.25, ratio=1.15, bl_thickness=0.0, layer_count=12, wake_refine=False), None])
def test_result_mesh_dialog_reads_saved_values_without_changing_inputs(monkeypatch, opts):
    app = gui.App.__new__(gui.App)
    mesh = SimpleNamespace(n_cells=150123, generator="С-блок")
    selected = SimpleNamespace(label="Открытый расчёт", method="rans",
                               field_ctx=dict(mesh=mesh, mesh_opts=opts, chord=2.0))
    app.t_res_frame = "Невязки"
    app.nb = SimpleNamespace(select=lambda: "Таблица")
    app._result_for_edit = lambda: selected
    app.mesh_vars = {"yplus": Value("9"), "ratio": Value("1.3")}
    messages = []
    monkeypatch.setattr(gui.messagebox, "showinfo", lambda title, message, **kw: messages.append((title, message)))

    app.show_result_mesh_options()

    title, message = messages[0]
    assert title == "Параметры сетки расчёта"
    assert "Открытый расчёт" in message and "С-блок" in message and "150 123" in message
    if opts:
        assert "y⁺ первой ячейки — 0.25" in message
        assert "рост высоты слоя — 1.15" in message
        assert "Заданное число рядов у стенки — 12" in message
        assert "толщина слоя четырёхуг." not in message
        assert "Сгущение по линиям следа — выключено" in message
    else:
        assert "Параметры построения в этом файле отсутствуют" in message
    assert app.mesh_vars["yplus"].get() == "9"
    assert app.mesh_vars["ratio"].get() == "1.3"


@pytest.mark.parametrize("preset", [None, "адаптивный (отрыв)", "обычный"])
def test_resume_mesh_only_result_uses_saved_solver_settings_and_focuses_result(monkeypatch, preset):
    app, _ = residual_view()
    app.worker = None
    app.polars = [SimpleNamespace(label="Открытый расчёт", method="rans", alpha=[4.0], ok=[False],
                                 field_ctx=dict(mesh=SimpleNamespace(n_cells=150123), states=[None],
                                                conv={"orders": 4.5},
                                                solver_opts={"cfl_mode": "adaptive" if preset == "обычный" else "grow"}))]
    app.res_src.set("Открытый расчёт")
    app.res_angle = Value("4")
    app.rans_iter = Value("7")
    app.rans_parallel = Value(False)
    app.stop_flag = threading.Event()
    app.q = queue.Queue()
    app.btn_run = app.btn_stop = app.btn_skip = SimpleNamespace(configure=lambda **kw: None)
    app._begin_live_res = app._reset_pause = lambda: None
    app.conv_settings = app.solver_settings = lambda **kw: pytest.fail("used current solver settings")
    app.progress = {}
    if preset:
        app.cfl_preset = Value(preset)
        app.cfl_vars = {key: Value("") for key in ("cfl_start", "cfl_limit", "cfl_growth",
                                                    "first_order", "rollback_factor")}
        app._check_cfl_formula = app._sync_formula_frame = lambda: None
        app._apply_cfl_preset()
        app.cfl_vars["cfl_limit"].set("300")
        # A saved run keeps its own first-order and rollback settings.
        app.cfl_vars["first_order"].set("")
        app.cfl_vars["rollback_factor"].set("")
    prompts = []
    monkeypatch.setattr(gui.messagebox, "askyesno",
                        lambda title, message: prompts.append(message) or True)
    resumed = SimpleNamespace(label="Открытый расчёт (досчитано)", method="rans")
    calls = []

    def continue_saved(p, callback, iterations, **options):
        calls.append((p, iterations, options))
        return resumed

    class ImmediateThread:
        def __init__(self, target, daemon):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(gui.core, "continue_rans", continue_saved)
    monkeypatch.setattr(gui.threading, "Thread", ImmediateThread)

    app.continue_rans()

    assert "сохранённой сетке (150123 ячеек)" in prompts[0]
    assert "из условий набегающего потока" in prompts[0]
    original, requested, options = calls[0]
    assert original is app.polars[0] and requested == 7
    assert options["conv"] is None
    if preset:
        mode = gui.App.CFL_PRESETS[preset]["mode"]
        assert options["solver_opts"] == dict(cfl_mode=mode, cfl_start=5.,
                                               cfl_limit=300., cfl_growth=1.25)
        assert f"{preset.split()[0]} CFL" in prompts[0]
    else:
        assert "solver_opts" not in options

    tabs = []
    app.nb = SimpleNamespace(select=tabs.append)
    app._finish = app._autosave = lambda: None
    app._save_rans_timing = lambda p: None
    app.add_polar = app.polars.append
    app.plot_res = lambda: None
    app.after = lambda *args: None
    app._poll()
    assert app.polars == [original, resumed]
    assert app.res_src.get() == resumed.label
    assert app.res_angle.get() == "все углы"
    assert tabs == [app.t_res_frame]
