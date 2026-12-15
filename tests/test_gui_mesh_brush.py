"""Preview lifetime and run hand-off. No Tk display or solver is required."""
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from aero2d import gui
from aero2d.gui_mesh_brush import MeshBrush
from aero2d.mesh_brush import Stroke, paint_mesh
from aero2d.geometry import naca4
from tests.test_icem_gui import Value, controls
from tests.test_local_refine import hybrid


def preview(source):
    brush = MeshBrush.__new__(MeshBrush)
    app = controls(True)
    app.mesh_brush = brush
    app.worker = app._mesh_preview_request = None
    app.status = Value("")
    app.q = Queue()
    app._mesh = ("sig", source)
    app._current_mesh_signature = lambda: "sig"
    app._set_mesh = Mock()
    brush.app, brush.active = app, Value(True)
    brush.toggle = Mock()
    brush._buttons = Mock()
    brush.strokes = []
    brush.bind_grid(source, 1.e6, 10.)
    return brush


def test_rejection_shows_reason_preserves_source_and_stroke(monkeypatch):
    brush = preview(hybrid(layer_height=3.))
    app = brush.app
    current = app._mesh
    mark = Stroke(((2.5, 5.5),), .07, 2)
    brush.strokes.append(mark)
    messages = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda title, msg, **kw: messages.append(msg))
    brush.apply()
    assert brush.busy
    app.run()  # No launch while the quality check is pending.
    assert "проверки" in app.status.get()
    event, *args = app.q.get(timeout=10)
    assert event == "mesh_brush"
    brush.finish(*args)
    assert not brush.busy
    assert "Volume change" in messages[0] and "Исходная сетка сохранена" in messages[0]
    assert app._mesh is current and brush.strokes == [mark]
    app._set_mesh.assert_not_called()


def test_completed_job_cannot_replace_a_new_preview_or_cancel_a_newer_job():
    brush = preview(hybrid())
    app = brush.app
    first = app._mesh
    mark = Stroke(((2.5, 2.5),), .07, 2)
    brush.strokes.append(mark)
    brush.apply()
    app._mesh = ("sig", hybrid())
    brush.bind_grid(app._mesh[1], 1.e6, 10.)
    assert not brush.strokes and not brush.busy
    event, *args = app.q.get(timeout=10)
    assert event == "mesh_brush" and args[2].n_cells > first[1].n_cells
    newer = brush._pending = object()
    brush.finish(*args)
    assert brush._pending is newer
    app._set_mesh.assert_not_called()


def test_navigation_colorbar_and_running_job_do_not_paint():
    brush = preview(hybrid())
    axes = [object(), object()]
    toolbar = SimpleNamespace(mode="zoom rect")
    brush.canvas = SimpleNamespace(figure=SimpleNamespace(axes=axes), toolbar=toolbar)
    event = SimpleNamespace(button=1, inaxes=axes[0], xdata=1., ydata=2.)
    brush._press(event)
    toolbar.mode = ""
    event.inaxes = axes[1]
    brush._press(event)
    event.inaxes = axes[0]
    brush.app._rans_job_active = True
    brush._press(event)
    assert not brush.strokes and brush._drag is None
    brush.app._rans_job_active = False
    brush.radius, brush.factor = Value("0,035"), Value("4")
    brush._press(event)
    brush.radius.set("0.1")
    event.xdata = 2.
    brush._release(event)
    assert brush.strokes == [Stroke(((1., 2.), (2., 2.)), .035, 4)]


@pytest.mark.parametrize("use_painted", [True, False])
def test_new_run_uses_the_preview_without_extending_a_different_grid(monkeypatch, use_painted):
    base = hybrid()
    painted = paint_mesh(base, [Stroke(((2.5, 2.5),), .07, 2)], chord=10.)
    mesh, saved = (painted, base) if use_painted else (base, painted)
    app = preview(mesh).app
    af, opts = naca4("2412", 25), app.mesh_opts()
    app.get_config = lambda: af
    app._params = lambda: (.15, np.array([2.]), 100, [1e6], 9., (1., 1.))
    app.method, app.grid_name, app.rans_iter = Value("rans"), Value(""), Value("100")
    app.conv_settings = app.solver_settings = lambda: {}
    app._mesh_inputs = lambda: ([af], 1e6, 0., opts, 1., "sig")
    ctx = dict(mesh=saved, elements=[af], geo_sig=app._mesh_signature(af, 1e6, 0., None))
    old = SimpleNamespace(method="rans", mach=.15, alpha=[0.], ok=[True], chord_ref=1., field_ctx=ctx)
    app.polars = [old]
    monkeypatch.setattr(gui.core, "rans_seeds", lambda polar: {0.: object()})
    monkeypatch.setattr(gui.messagebox, "askyesnocancel", lambda *a, **k: pytest.fail("unexpected resume"))
    app._init_rans_controls = lambda: None
    app._rans_ctl = SimpleNamespace()
    app.stop_flag = Event()
    app.btn_run = app.btn_stop = app.btn_skip = Mock()
    app.progress, app._workers = {}, 1
    app.hl_desc, app.coarse_start, app.rans_parallel = Value(""), Value(False), Value(False)
    result = SimpleNamespace(field_ctx={})
    run = Mock(return_value=result)
    monkeypatch.setattr(gui.core, "run_rans", run)

    app.run()
    app.worker.join(timeout=10)
    assert app.q.get_nowait() == ("done", result)
    assert run.call_args.kwargs["mesh"] is mesh
    assert not any(key in run.call_args.kwargs for key in ("init", "refine_hook", "seeds"))
    assert app.polars == [old] and old.field_ctx["mesh"] is saved


def test_painting_loaded_mesh_keeps_saved_polar_and_fields(tmp_path):
    original = hybrid()
    state = np.ones((original.n_cells, 6))
    ctx = dict(mesh=original, method="rans", states=[state])
    p = gui.core.Polar("Исходная", "rans", .15, np.array([0.]), np.array([.3]), np.array([.02]),
                       np.array([0.]), np.array([False]), field_ctx=ctx)
    path = tmp_path / "source.a2d"
    gui.core.save_session([p], str(path))
    saved = path.read_bytes()
    loaded, = gui.core.load_session(path)
    source = loaded.field_ctx["mesh"]
    refined = paint_mesh(source, [Stroke(((2.5, 2.5),), .07, 2)], chord=10.)
    assert refined.n_cells > original.n_cells
    assert path.read_bytes() == saved and loaded.field_ctx["mesh"] is source
    assert source.cells == original.cells and not hasattr(source, "brush_refinement")
    np.testing.assert_array_equal(source.nodes, original.nodes)
    np.testing.assert_array_equal(loaded.field_ctx["states"][0], state)
