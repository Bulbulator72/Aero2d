"""Steady residual maps use cell values, including the two halves of wall quads."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from aero2d import core, gui
from aero2d.field import compute_field
from aero2d.residual_window import WINDOW_SIZE
from tests.test_icem_gui import Value
from tests.test_structured_refine import rectangle_mesh


def case():
    # Two walls away from the origin. Cells 0 and 1 are triangles, 7 is in the slot.
    mesh = rectangle_mesh(5, 3, {(1, 1): 0, (3, 1): 1}, mixed=True)
    cells = np.arange(mesh.n_cells)
    state = np.tile([1., .15, 0., 1.8, 3.], (mesh.n_cells, 1))
    window = dict(res_cell_count=WINDOW_SIZE, res_cell_order=2,
                  res_cell_median=(cells + 1.) / 100, res_cell_osc=cells / 20,
                  res_cell_mask=cells == 7)
    before = dict(window, refine_iteration=24, selected_mask=cells == 1,
                  res_cell_median=window["res_cell_median"] * 2)
    history = dict(window, outcome="iteration_limit", res_cell=cells + 1.,
                   worst=[0], refine_window=before)
    return dict(method="rans", mesh=mesh, alpha=[4.], mach=.15, chord=2.,
                states=[state], history=[history])


def test_chord_view_transforms_all_walls_raster_and_marks_without_changing_mesh():
    ctx = case()
    mesh = ctx["mesh"]
    initial = mesh.nodes.copy()
    view = compute_field(ctx, 0, box=(-.5, 2., -.5, 1.), n=41, chord_axes=True)
    raw = compute_field(ctx, 0, box=(0., 5., 0., 3.), n=41)
    np.testing.assert_array_equal(mesh.nodes, initial)
    np.testing.assert_allclose(view["origin"], [1., 1.])
    np.testing.assert_allclose(np.column_stack(view["tri"][:2]), (initial - 1.) / 2.)
    np.testing.assert_array_equal(np.column_stack(raw["tri"][:2]), initial)
    for body, source in zip(view["bodies"], raw["bodies"], strict=True):
        np.testing.assert_allclose(body, (np.asarray(source) - 1.) / 2.)
    for key in ("U", "V", "res_cell"):
        np.testing.assert_allclose(view[key], raw[key])
    np.testing.assert_allclose(raw["worst_xy"], mesh.centroid[[0]])
    np.testing.assert_allclose(view["worst_xy"], (mesh.centroid[[0]] - 1.) / 2.)
    assert not view["converged"]


def test_window_modes_after_reload_render_cellwise_and_distinguish_pre_refinement(tmp_path):
    ctx = case()
    p = core.Polar("Контроль", "rans", .15, np.array([4.]), np.array([.5]), np.array([.03]),
                   np.array([.1]), np.array([False]), field_ctx=ctx)
    path = str(tmp_path / "field.a2d")
    core.save_session([p], path)
    p, = core.load_session(path)
    f = compute_field(p.field_ctx, 0, n=24, chord_axes=True)
    mesh = ctx["mesh"]
    # Independent mapping: repeated values for both triangles of each visible quad.
    owners = f["residual"]["tri_cells"]
    assert np.count_nonzero(owners == 0) == 1 and np.count_nonzero(owners == 7) == 2
    for tri, cell in zip(f["tri"][2], owners, strict=True):
        assert set(tri).issubset(mesh.cells[cell])
    h = ctx["history"][0]
    expected = {"final": (np.log10(h["res_cell"]), 0),
                "median": (np.log10(h["res_cell_median"]), 7),
                "oscillation": (100 * h["res_cell_osc"], 7),
                "before": (np.log10(h["refine_window"]["res_cell_median"]), 1)}
    app = gui.App.__new__(gui.App)
    app.polars, app._field_generation, app._field_cache = [p], 0, {}
    app.fl_polar, app.cp_alpha, app.fl_reg = Value(p.label), Value("4"), Value("Весь профиль")
    app.fl_qty, app.fl_lines, app.status = Value(""), Value(False), Value("")
    fig = Figure(figsize=(6, 4))
    app.t_fl = SimpleNamespace(fig=fig, draw=FigureCanvasAgg(fig).draw)
    key = (id(p), 0, app.fl_reg.get(), 0)
    for quantity, mode in app.RESIDUAL_MAPS.items():
        app.fl_qty.set(quantity)
        app._draw_field(p.label, f, key)
        ax, colorbar = fig.axes
        values, marker = expected[mode]
        np.testing.assert_allclose(ax.collections[0].get_array(), values[owners])
        np.testing.assert_allclose(ax.lines[0].get_xydata(), (mesh.centroid[[marker]] - 1.) / 2.)
        assert "НЕ СОШЁЛСЯ" in ax.get_title()
        if mode != "final":
            assert f"{WINDOW_SIZE}/{WINDOW_SIZE}" in ax.get_title()
        if mode == "before":
            assert "24" in ax.get_title()
        if mode == "oscillation":
            assert "%" in colorbar.get_ylabel()


def test_old_session_keeps_final_map_without_fabricating_window():
    ctx = case()
    ctx["history"] = [dict(res_cell=np.ones(ctx["mesh"].n_cells), worst=[1])]
    f = compute_field(ctx, 0, n=24)
    np.testing.assert_array_equal(gui.App._residual_map(f, "final")[0], 0.)
    with pytest.raises(ValueError, match="нет статистики"):
        gui.App._residual_map(f, "median")
    ctx["history"] = []
    with pytest.raises(ValueError, match="нет сохранённой карты"):
        gui.App._residual_map(compute_field(ctx, 0, n=24), "final")


def test_reset_incomplete_window_and_foreign_mesh_cannot_show_stale_markers():
    ctx = case()
    h = ctx["history"][0]
    h["refine_window"]["selected_mask"] = np.ones(3, bool)
    h.update(res_cell_count=3, outcome="converged")
    f = compute_field(ctx, 0, n=24)
    assert f["converged"] and not len(gui.App._residual_map(f, "median")[5])
    with pytest.raises(ValueError, match="минимум 4"):
        gui.App._residual_map(f, "oscillation")
    with pytest.raises(ValueError, match="исходной сетке"):
        gui.App._residual_map(f, "before")
    h["res_cell_count"] = 0
    with pytest.raises(ValueError, match="минимум 1"):
        gui.App._residual_map(compute_field(ctx, 0, n=24), "median")
