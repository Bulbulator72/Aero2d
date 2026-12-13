"""Проверка кисти в окне Aero2d без расчёта течения.

    python benchmarks/verify_mesh_brush.py --out brush-check

Нужны Tk и дисплей. В Linux можно запускать под xvfb-run -a.
В новый каталог записываются три вида сетки в одном масштабе и отчёт JSON.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import traceback
from tkinter import ttk
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROFILE = "naca2412_flap30.dat"
# Keep the conventional wake field off to isolate the effect of the brush.
MESH_OPTIONS = dict(near_size=.009, growth=.19, ratio=1.23, far_radius=20., far_size=2., layer_count=14)
WAKE = np.array([[1., -.130], [1.06, -.148], [1.21, -.169], [1.35, -.175]])
VIEW = (.68, 1.48, -.30, .10)


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def descendants(widget):
    for child in widget.winfo_children():
        yield child
        yield from descendants(child)


def build(app, errors):
    app.geometry("1580x960+0+0")
    app.method_name.set(next(name for name, value in app.METHODS_UI if value == "rans"))
    app._on_method()
    app.src.set("mfile")
    app.mfile.set(str(ROOT / "examples" / PROFILE))
    app.smooth.set(False)
    app.cref.set("1")
    app.re.set("1e6")
    app.a0.set("6")
    app.a1.set("6")
    app.preview_airfoil()
    app.nb.select(app.t_mesh_frame)
    app.mesh_wake.set(False)
    app._sync_wake_band_control()
    for key, value in MESH_OPTIONS.items():
        app.mesh_vars[key].set(str(value))
    app.mesh_reg.set("След закрылка")
    app.update()
    button = next(w for w in descendants(app.t_mesh_frame)
                  if isinstance(w, ttk.Button) and w.cget("text") == "Построить и показать сетку")
    button.invoke()
    wait_for(app, lambda: app._mesh_preview_request is None, errors)
    require(app._mesh is not None, app.status.get())
    require(not app._mesh_rejection, str(app._mesh_rejection))
    ax = app.mesh_fig.axes[0]
    ax.set_xlim(VIEW[:2])
    ax.set_ylim(VIEW[2:])
    app.mesh_canvas.draw()
    app.update()


def wait_for(app, done, errors):
    limit = time.monotonic() + 120.
    while not done() and not errors and time.monotonic() < limit:
        app.update()
        time.sleep(.025)
    app.update()
    require(not errors, str(errors))
    require(done(), "Операция в окне Aero2d не завершилась за 120 с.")


def capture(app, path):
    """Save exactly the pixels of the embedded Matplotlib canvas."""
    from PIL import Image

    app.mesh_canvas.draw()
    app.update()
    ax = app.mesh_fig.axes[0]
    limits = (*ax.get_xlim(), *ax.get_ylim())
    np.testing.assert_allclose(limits, VIEW, atol=1e-12, rtol=0.)
    Image.fromarray(np.asarray(app.mesh_canvas.buffer_rgba())).save(path)
    return ax.transData.transform(WAKE)


def stats(app):
    mesh = app._mesh[1]
    require(len(app._mesh_qrows) == 5, "Таблица качества не обновилась.")
    result = dict(cells=mesh.n_cells, nodes=len(mesh.nodes), quads=sum(len(c) == 4 for c in mesh.cells))
    for row in app._mesh_qrows.values():
        require(row["status"] == "ok" and row["n_bad"] == 0, str(row))
        result[row["key"]] = row["worst"]
    # Compare the same physical strip behind the tip, excluding the dense wall layer.
    x, y = mesh.centroid.T
    wake = (1.05 <= x) & (x <= 1.35) & (np.abs(y - np.interp(x, *WAKE.T)) < .02)
    result["wake_cells"] = int(wake.sum())
    result["wake_median_sqrt_area"] = float(np.median(np.sqrt(mesh.volume[wake])))
    return result


def compare_original(reference, preview):
    fields = ("nodes", "centroid", "volume", "face_cells", "face_nodes", "face_normal",
              "face_area", "face_center", "face_tag", "face_body", "wall_dist")
    for field in fields:
        np.testing.assert_array_equal(getattr(reference, field), getattr(preview, field), err_msg=field)
    require(reference.cells == preview.cells, "Без мазков изменилась исходная связность.")


def stroke(app):
    """Simulate a single continuous left drag using Tk's real canvas bindings."""
    canvas = app.mesh_canvas.get_tk_widget()
    xy = np.concatenate([np.linspace(u, v, 12, endpoint=False) for u, v in zip(WAKE, WAKE[1:])] + [WAKE[-1:]])
    points = app.mesh_fig.axes[0].transData.transform(xy)
    for i, (x, y) in enumerate(np.rint(points).astype(int)):
        name = "<ButtonPress-1>" if i == 0 else "<B1-Motion>"
        canvas.event_generate(name, x=int(x), y=canvas.winfo_height() - int(y))
    canvas.event_generate("<ButtonRelease-1>", x=int(x), y=canvas.winfo_height() - int(y))
    app.update()
    require(len(app.mesh_brush.strokes) == 1, "Один мазок должен дать одно выделение.")


def walls(mesh):
    wall = np.flatnonzero(mesh.face_tag == 1)
    wall = wall[np.lexsort(mesh.face_nodes[wall].T)]
    owner = mesh.face_cells[wall, 0]
    height = 2. * np.einsum("ij,ij->i", mesh.face_center[wall] - mesh.centroid[owner],
                            mesh.face_normal[wall])
    quads = np.array([c for c in mesh.cells if len(c) == 4])
    return dict(body=mesh.face_body[wall], edges=mesh.face_nodes[wall], height=height,
                contours=mesh.nodes[mesh.face_nodes[wall]],
                quads=quads, coordinates=mesh.nodes[np.unique(quads)])


def compare_walls(before, after):
    a, b = walls(before), walls(after)
    for field in a:
        np.testing.assert_array_equal(a[field], b[field], err_msg=field)
    require(len(np.unique(a["body"])) == 2, "Ожидается профиль с отдельным закрылком.")
    return dict(contours=2, wall_edges=len(a["edges"]), quad_nodes=len(a["coordinates"]),
                max_contour_shift=float(np.abs(b["contours"] - a["contours"]).max()),
                max_node_shift=float(np.abs(b["coordinates"] - a["coordinates"]).max()),
                median_first_height=float(np.median(a["height"])),
                max_first_height_change=float(np.abs(b["height"] - a["height"]).max()))


def exercise(app, out, errors):
    from aero2d import __version__
    from aero2d.rans import mesh_for

    build(app, errors)
    source = app._mesh[1]
    els, re, angle, opts, chord, sig = app._mesh_inputs()
    reference = mesh_for(els, angle, re, chord, opts=opts)
    compare_original(reference, source)
    result = dict(version=__version__, platform=sys.platform, dark=app.dark_theme.get(),
                  tk=app.tk.call("package", "provide", "Tk"),
                  profile=PROFILE, chord=chord, re=re, angle=angle, mesh_options=MESH_OPTIONS,
                  automatic_wake=False, stroke=WAKE.tolist(), radius_c=.04, factor=2,
                  wake_sample=dict(x_range=[1.05, 1.35], half_width_y=.02),
                  view=VIEW, before=stats(app), no_strokes_matches_generator=True)
    print("Исходная сетка", result["before"], flush=True)
    brush = app.mesh_brush
    brush.toggle.invoke()
    brush.radius.set("0.04")
    brush.factor.set("2")
    app.update()
    for cancel in (brush.undo_button, brush.reset_button):
        stroke(app)
        cancel.invoke()
        app.update()
        require(not brush.strokes and app._mesh[1] is source, "Отмена мазка изменила сетку.")
    result.update(undo_ok=True, reset_ok=True)
    t0 = capture(app, out / "before.png")
    original_view = np.asarray(app.mesh_canvas.buffer_rgba()).copy()
    stroke(app)
    t1 = capture(app, out / "selection.png")
    require(not np.array_equal(original_view, app.mesh_canvas.buffer_rgba()), "Выделение не видно.")
    require(app._mesh[1] is source, "Сетка изменилась до нажатия «Применить».")
    brush.apply_button.invoke()
    wait_for(app, lambda: not brush.busy, errors)
    finer = app._mesh[1]
    require(finer is not source and finer.n_cells > reference.n_cells, app.status.get())
    require(not brush.strokes and finer.brush_refinement["strokes"] == 1, "Ожидался один мазок.")
    require(app._mesh[0] == sig == app._current_mesh_signature(), "Потеряны исходные параметры сетки.")
    t2 = capture(app, out / "after.png")
    for coords in (t1, t2):
        np.testing.assert_allclose(coords, t0, atol=.1, rtol=0.)
    result.update(after=stats(app), walls=compare_walls(reference, finer))
    require(result["after"]["wake_median_sqrt_area"] < result["before"]["wake_median_sqrt_area"],
            "Размер ячеек в следе не уменьшился.")
    compare_original(reference, source)
    require(not app.polars, "Проверка не должна создавать расчёты.")
    brush.restore_button.invoke()
    wait_for(app, lambda: not brush.busy, errors)
    compare_original(reference, app._mesh[1])
    result.update(restore_ok=True, source_unchanged=True, same_scale=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="новый каталог отчёта")
    parser.add_argument("--dark", action="store_true", help="проверить тёмную тему")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Выберите новый каталог для проверки.")
    args.out.mkdir(parents=True)
    from aero2d import gui

    errors = []

    def record(*args, **kwargs):
        errors.append(str(args))

    with patch.object(gui.App, "SETTINGS", str(args.out / "prefs.json")), \
            patch.object(gui.App, "AUTOSAVE", str(args.out / "scratch.a2d")), \
            patch.object(gui.messagebox, "showerror", record), patch.object(gui.messagebox, "showwarning", record):
        app = gui.App()
        app.report_callback_exception = lambda *exc: errors.append("".join(traceback.format_exception(*exc)))
        try:
            if args.dark:
                app.dark_theme.set(True)
                app._apply_theme(save=False)
            result = exercise(app, args.out, errors)
            require(not errors, str(errors))
            text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
            (args.out / "report.json").write_text(text + "\n", encoding="utf-8")
            print(text)
        finally:
            app.destroy()


if __name__ == "__main__":
    main()
