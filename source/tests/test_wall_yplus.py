"""Wall diagnostics must use the same local shear as the RANS force integral."""
import numpy as np
import pytest

from aero2d import core, rans
from aero2d.wall_yplus import yplus_summary
from tests.test_structured_refine import rectangle_mesh


def polar(mesh, state, chord=2., mach=.2, re=1e6):
    angles = np.array([3., 6.])
    return core.Polar("Тест", "rans", mach, angles, angles, angles, angles, np.zeros(2, bool),
                      re=re, chord_ref=chord, field_ctx=dict(method="rans", mesh=mesh, states=[state, None]))


@pytest.mark.parametrize("scale", [1., 1000.])
def test_wall_yplus_scales_with_chord_and_uses_wall_shear(scale, monkeypatch):
    mesh = rectangle_mesh(nx=3, ny=1)
    mesh.centroid *= scale
    mesh.face_center *= scale
    mesh.wall_dist[:] = 77.   # unrelated legacy estimate
    u = np.array([0., .02, -.08])
    rho = 1.25
    temperature = 1.6
    v = .17   # normal velocity must not contribute to wall shear
    pressure = temperature * rho / rans.GAM
    energy = pressure / (rans.GAM - 1) + .5 * rho * (u*u + v*v)
    state = np.zeros((3, 5))
    state[:, 0], state[:, 1], state[:, 2], state[:, 3] = rho, rho*u, rho*v, energy
    p = polar(mesh, state, chord=2.*scale)
    mu = .2 * 2. * scale / 1e6 * temperature**1.5 * (1 + rans.SUTH) / (temperature + rans.SUTH)
    expected = np.sqrt(.5 * scale * rho * abs(u) / mu)
    monkeypatch.setattr(rans, "_jnp", lambda: pytest.fail("postprocessing must not start JAX"))
    summary, = yplus_summary(p, 0)
    assert summary == pytest.approx(dict(body=0, count=3, median=expected[1], max=expected[2],
                                         p95=.1*expected[1]+.9*expected[2], x=2.5*scale, y=0.))
    assert yplus_summary(p, 1) == []


@pytest.mark.parametrize("model", ["sa", "sa-aft", "sst"])
def test_wall_yplus_matches_solver_friction_on_both_bodies(model, tmp_path):
    m = rectangle_mesh(5, 3, holes={(1, 1): 0, (3, 1): 1})
    c, mach, re = 3.2, .15, 5e5
    solver = rans.RansSolver(m, mach, re, chord=c)
    solver.turb_model = model
    w = np.tile(solver.freestream(3.), (m.n_cells, 1))
    w[:, 0] += .02 * m.centroid[:, 0]
    w[:, 1] -= .1 * m.centroid[:, 1]
    w[:, 3] += .06 * m.centroid[:, 0]
    state = np.asarray(solver.cons(w))
    forces = solver.forces(state, 3.)
    p = polar(m, state, c, mach, re)
    path = str(tmp_path / "test.a2d")
    core.save_session([p], path)
    restored, = core.load_session(path)
    rows = yplus_summary(restored, 0)
    assert [row["body"] for row in rows] == [0, 1]
    for b, row in enumerate(rows):
        mask = solver.body_w == b
        loads = forces["elements"][b]
        tau = .5 * mach**2 * loads["cf"]
        wall = w[solver.cw[mask]]
        rho = wall[:, 0]
        nu = solver.mu_lam(rans.GAM * wall[:, 3] / rho) / rho
        yplus = solver.dn_w[mask] * np.sqrt(np.abs(tau) / rho) / nu
        peak = np.argmax(yplus)
        assert row == pytest.approx(dict(body=b, count=4, median=np.median(yplus),
                                          p95=np.percentile(yplus, 95), max=yplus[peak],
                                          x=loads["x"][peak], y=loads["y"][peak]), rel=1e-12)


def test_incompatible_or_unphysical_wall_data_is_not_reported():
    m = rectangle_mesh(1, 1)
    state = np.ones((1, 5))
    p = polar(m, state)
    with pytest.raises(ValueError, match="температуру"):
        yplus_summary(p, 0)
    state[0, 0] = 0.
    with pytest.raises(ValueError, match="плотности"):
        yplus_summary(p, 0)
    p.field_ctx["states"][0] = np.ones((2, 5))
    with pytest.raises(ValueError, match="несовместимо"):
        yplus_summary(p, 0)


def test_saved_yplus_dialog_lists_each_element_and_marks_missing_point(tmp_path, monkeypatch):
    import tkinter as tk
    from tkinter import ttk
    from aero2d import gui

    mesh = rectangle_mesh(5, 3, holes={(1, 1): 0, (3, 1): 1})
    state = np.tile([1., .15, .02, 2., 0.], (mesh.n_cells, 1))
    path = str(tmp_path / "fields.a2d")
    core.save_session([polar(mesh, state)], path)
    result, = core.load_session(path)
    monkeypatch.setattr(gui.App, "SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setattr(gui.App, "AUTOSAVE", str(tmp_path / "autosave.a2d"))
    monkeypatch.setattr(gui.messagebox, "showinfo", lambda title, message, **kw: pytest.fail(message))
    try:
        app = gui.App()
    except tk.TclError as exc:
        if "display" in str(exc).lower():
            pytest.skip("Tk requires a display")
        raise
    try:
        app.add_polar(result)
        app.nb.select(app.t_table_frame)
        app.table.selection_set(next(iter(app._grp_polar)))
        app.show_wall_yplus()
        dialog = next(w for w in app.winfo_children() if isinstance(w, tk.Toplevel)
                      and w.title() == "y⁺ по полю RANS")
        widgets = dialog.winfo_children()[0].winfo_children()
        table = next(w for w in widgets if isinstance(w, ttk.Treeview))
        assert len(table.get_children()) == 3
        next(w for w in widgets if isinstance(w, ttk.Button) and w.cget("text") == "Копировать таблицу").invoke()
        rows = [line.split("\t") for line in app.clipboard_get().splitlines()]
        assert rows[1][:3] == ["3", "1", "4"]
        assert rows[2][:3] == ["3", "2", "4"]
        assert rows[3][0] == "6" and rows[3][-1] == "Нет данных"
    finally:
        app.destroy()
