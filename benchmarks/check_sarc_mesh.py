"""One SA-RC cold start and both mesh diagnostics, optionally against an unpacked kit."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run(app_dir, folder, check_gui=True):
    sys.path.insert(0, str(app_dir.resolve()))
    from aero2d import core, rans, __version__
    from aero2d.multi import load_multi
    from aero2d.rans_mesh import MeshOptions
    assert Path(core.__file__).resolve().parent == app_dir.resolve() / "aero2d"
    elements = load_multi(ROOT / "examples/naca2412_flap30.dat")
    re, mach, angle = 6.e6, .2, 0.
    opts = MeshOptions(n_surface=45, ratio=1.3, far_radius=15., far_size=3., near_size=.012,
                       growth=.4, wake_refine=False, layer_count=14)
    mesh = rans.mesh_for(elements, angle, re, chord=1., opts=opts)
    s = rans.RansSolver(mesh, mach, re)
    s.turb_model = "sa-rc"
    w = s.jnp.asarray(s.freestream(angle))
    q = s.cons(s.jnp.tile(w, (mesh.n_cells, 1)))
    vec = s.jnp.asarray(np.random.default_rng(2412).normal(size=q.shape))
    for key in ("jvp1", "jvp2f"):
        product = s._fns()[key](q, vec, w, s.jnp.asarray(0.))
        invalid = np.count_nonzero(~np.isfinite(np.asarray(product)))
        print(__version__, mesh.n_cells, key, "nonfinite", invalid, flush=True)
        assert invalid == 0
    stages = []
    ctl = rans.RansControl(lambda msg: stages.append(msg["timing_summary"]) if "timing_summary" in msg else None,
                           timing=True)
    polar = core.run_rans(elements, [angle], mach, re, max_iter=12, control=ctl, chord=1., mesh=mesh,
                          coarse_start=False, solver_opts=dict(turb_model="sa-rc", native_ilu=True))
    stage, = stages
    print("SA-RC", stage["ilu_backend"], "accepted", stage["accepted_steps"], "attempts", stage["completed"],
          "GMRES", stage["costs"]["gmres_steps"], "status", stage["outcome"], flush=True)
    assert stage["accepted_steps"] > 0 and np.isfinite(polar.field_ctx["states"][0]).all()
    if check_gui:
        path = str(folder / "сетка.a2d")
        core.save_session([polar], path)
        saved, = core.load_session(path)
        verify_window(mesh, re, saved, folder)


def verify_window(mesh, re, saved, folder):
    import tkinter as tk
    from unittest.mock import patch

    from aero2d.gui import App
    from aero2d.mesh_diagnostics import FACE_GUIDES

    App.SETTINGS = str(folder / "gui.json")
    App.AUTOSAVE = str(folder / "autosave.a2d")
    app = App()
    errors = []
    app.report_callback_exception = lambda exc, value, tb: errors.append(value)

    def report(command):
        with patch("aero2d.gui.messagebox.showinfo", side_effect=AssertionError):
            command()
        window, = (w for w in app.winfo_children() if isinstance(w, tk.Toplevel)
                   and w.title() == "Диагностика сетки")
        view, = (v for f in window.winfo_children() for v in f.winfo_children() if isinstance(v, tk.Text))
        content = view.get("1.0", "end-1c")
        window.destroy()
        assert all(spec[0] in content for spec in FACE_GUIDES.values())
        assert "Элементы 1–2" in content and "За последней кромкой" in content
        assert content.count("Оценка y⁺") == 2
        return content

    try:
        app.nb.select(app.t_mesh_frame)
        app.update()
        app.mesh_reg.set("След закрылка")
        app._set_mesh("check", mesh, re, 1.)
        app.update()
        for key, (name, *_) in FACE_GUIDES.items():
            iid, = (i for i, row in app._mesh_qrows.items() if row["key"] == key)
            app.mesh_qt.selection_set(iid)
            app.update()
            assert app.mesh_qm.get() == name
            hist, = app.mesh_hfig.axes
            data = app._mesh_face_cq[key]
            assert hist.get_title() == name and sum(p.get_height() for p in hist.patches) == data.count()
            ax, bar = app.mesh_fig.axes
            assert bar.get_ylabel() == name
            np.testing.assert_array_equal(ax.collections[0].get_array(), data)
            print(key, "worst", app._mesh_qrows[iid]["worst"], "mapped cells", data.count(), flush=True)
        preview = report(app.show_preview_mesh_diagnostics)
        app._clear_mesh_preview("check")
        app.add_polar(saved)
        app.nb.select(app.t_res_frame)
        app.res_src.set(saved.label)
        app.update()
        loaded = report(app.show_result_mesh_diagnostics)
        assert loaded.split("\n\n", 1)[1] == preview.split("\n\n", 1)[1]
        assert not errors, errors
        print("Preview and saved .a2d reports match", flush=True)
    finally:
        app.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, default=ROOT)
    parser.add_argument("--solver-only", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        run(args.app, Path(work), not args.solver_only)
