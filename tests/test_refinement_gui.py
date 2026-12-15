"""Selecting, checkpointing and reopening the optional RANS comparison."""
import queue
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from aero2d import gui
from tests.test_icem_gui import Value


def selected_app():
    app = gui.App.__new__(gui.App)
    app.t_table_frame, app.t_res_frame = "table", "residuals"
    app.t_fl = SimpleNamespace(frame="field")
    app.tab = Value("table")
    app.nb = SimpleNamespace(select=lambda name=None: app.tab.get() if name is None else app.tab.set(name))
    app.res_src, app.res_angle = Value("original"), Value("2")
    app.fl_polar, app.cp_alpha = Value("original"), Value("8")
    ctx = dict(mesh=SimpleNamespace(generator="С-блок"), elements=[object(), object()],
               states=[object(), None, object()])
    p = SimpleNamespace(label="original", method="rans", alpha=[2., 4., 8.], field_ctx=ctx)
    app.polars = [p]
    app.table = SimpleNamespace(selection=lambda: ("row",), parent=lambda _: "group")
    app._grp_polar = {"group": p}
    app._point_rows = {"row": (p, 2)}
    return app, p


def test_refinement_starts_from_active_tab_only():
    app, source = selected_app()
    assert app._refinement_selection() == (source, 2)
    app.tab.set("residuals")
    assert app._refinement_selection() == (source, 0)
    app.res_src.set("текущий расчёт")
    assert app._refinement_selection() == (None, None)
    app.tab.set("field")
    assert app._refinement_selection() == (source, 2)
    app.tab.set("mesh")
    assert app._refinement_selection() == (None, None)


@pytest.mark.parametrize("unsupported", ["missing", "structured", "refined"])
def test_reject_unsupported_sources_before_start(monkeypatch, unsupported):
    app, source = selected_app()
    ctx = source.field_ctx
    app._edit_results_allowed = lambda: True
    messages = []
    monkeypatch.setattr(gui.messagebox, "showinfo", lambda title, text, **kw: messages.append(text))
    if unsupported == "missing":
        ctx["states"] = [None] * 3
    elif unsupported == "structured":
        ctx["mesh"].generator = "C-grid"
    else:
        ctx["mesh"].local_refinement = {}
    app.refinement_dialog()
    assert len(messages) == 1
    assert app.polars == [source]


def test_final_map_does_not_describe_the_window_candidates():
    xy = np.array([[.25, .1]])
    data = dict(tri_cells=np.array([0]), final=np.array([1.]), worst_xy=xy,
                current=dict(count=8, order=2, xy=np.array([[.6, .2]])))
    *_, caption, points, _ = gui.App._residual_map({"residual": data}, "final")
    assert not caption
    np.testing.assert_equal(points, xy)


def test_dialog_filters_missing_fields_and_maps_indices_to_original_angle_and_flap(monkeypatch, tmp_path):
    monkeypatch.setattr(gui.App, "SETTINGS", str(tmp_path / "settings.json"))
    try:
        app = gui.App()
    except gui.tk.TclError as exc:
        if "display" in str(exc).lower():
            pytest.skip("Tk requires a display")
        raise
    try:
        _, p = selected_app()
        p.mach, p.re, p.ok = .2, 1.e6, [True, False, False]
        p.field_ctx["mesh"].n_cells = 100
        p.field_ctx["elements"] = [SimpleNamespace(name=name) for name in ("Профиль", "Дефлектор", "Закрылок")]
        calls = []
        app._start_comparison = lambda *args: calls.append(args)
        app._refinement_selection = lambda: (p, 2)
        app.rans_iter.set("55")
        app.refinement_dialog()
        frame, = app.grab_current().winfo_children()
        widgets = frame.winfo_children()
        angle, flap = (w for w in widgets if isinstance(w, gui.ttk.Combobox))
        assert len(angle["values"]) == 2 and angle.current() == 1 and angle.get().startswith("8°")
        assert flap.current() == 1 and "Закрылок" in flap.get()
        flap.current(0)
        next(w for w in widgets if isinstance(w, gui.ttk.Button) and w.cget("text") == "Запустить сравнение").invoke()
        assert calls == [(p, 2, 55, 1)]
    finally:
        app.destroy()


@pytest.mark.parametrize("error", [False, True])
def test_comparison_keeps_source_and_branch_timings_even_after_checkpoint_error(monkeypatch, error):
    app, source = selected_app()
    app.status = Value("")
    app.progress = {}
    app.stop_flag = threading.Event()
    app.q = queue.Queue()
    app.btn_run, app.btn_stop, app.btn_skip = [SimpleNamespace(configure=lambda **kw: None) for _ in range(3)]
    locks, snapshots, shown, errors = [], [], [], []
    app._manual_rans_widgets = (SimpleNamespace(state=locks.append),)
    app.cfl_manual = Value("100")
    app._reset_pause = app.plot_res = lambda: None
    app._autosave_snapshot = snapshots.append
    app._autosave = lambda: snapshots.append(app._session_polars())
    app.table.selection_set = lambda row: setattr(app.table, "selection", lambda: (row,))
    app.table.see = lambda row: None
    app.table.parent = lambda row: "group" if row == "row" else ""

    def add_polar(polar):
        app.polars.append(polar)
        app._grp_polar[polar.label] = polar

    app.add_polar = add_polar
    app._save_rans_timing = lambda _: pytest.fail("combined live timing written to a branch")
    app._show_comparison_report = shown.append
    app.show_error = lambda title, msg, details: errors.append(msg)
    report = {"alpha": 8.}
    branches = [SimpleNamespace(label=name, alpha=[8.], field_ctx=dict(refinement_experiment=report))
                for name in ("control", "refined")]
    calls = []

    def compare(p, index, *, max_iter, body, callback, control, checkpoint):
        calls.append((p, index, max_iter, body))
        callback("progress", .2)
        checkpoint(tuple(branches[:1]))
        if error:
            raise ValueError("mesh failed")
        checkpoint(tuple(branches))
        return branches, report

    monkeypatch.setitem(sys.modules, "aero2d.adaptive_rans", SimpleNamespace(run_comparison=compare))
    app._start_comparison(source, 2, 60, 1)
    app.worker.join(timeout=5)
    assert calls == [(source, 2, 60, 1)]
    assert locks == [["disabled"]]
    # Test the keyboard paths while a job is still active, before polling its result.
    app.worker = SimpleNamespace(is_alive=lambda: True)
    app.halve_cfl()
    app.apply_cfl()
    app.skip_angle()
    app.rollback_now()
    ctl = app._rans_ctl
    assert ctl.cfl_factor == 1. and ctl.cfl_set is None and not ctl.skip and not ctl.rollback
    app.stop()
    assert app.stop_flag.is_set() and ctl.stop
    app._poll(reschedule=False)
    assert locks[-1] == ["!disabled"] and not app._rans_job_active
    assert snapshots[0] == [source, branches[0]]
    assert snapshots[-1] == app.polars == [source, *branches[:1 if error else 2]]
    assert app._session_polars() == app.polars
    if error:
        assert errors == ["mesh failed"] and not shown
    else:
        assert shown == [report] and app.tab.get() == "table"
        assert app._refinement_selection() == (branches[-1], None)
        app.saved_comparison_report()
        assert shown == [report, report]
