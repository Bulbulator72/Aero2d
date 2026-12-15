"""Automatic blocking selection, overlay controls and stored-grid identity without Tk."""
from types import SimpleNamespace

import numpy as np
import pytest

from aero2d import gui
from aero2d.geometry import naca4


class Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class Grid:
    def __init__(self):
        self.visible = False

    def grid(self):
        self.visible = True

    def grid_remove(self):
        self.visible = False


def controls(mode="icem", divisions="2"):
    app = gui.App.__new__(gui.App)
    app.src, app.cref = Value("naca"), Value("авто")
    app.mesh_vars = {key: Value(default) for key, _, default, _ in app.MESH_FIELDS}
    app.mesh_gen = Value(next(k for k, v in app.MESH_GENERATORS.items() if v == mode))
    app.mesh_wake = Value(True)
    app.mesh_tr = Value(True)
    app.mesh_structured_divisions = Value(divisions)
    return app


def icem_mesh(**changes):
    data = dict(icem=True, icem_generation=2, structured=True, all_quad=True,
                structured_generation=1, structured_subdivisions=2, all_quad_generation=2)
    data.update(changes)
    return SimpleNamespace(**data)


def test_automatic_blocking_is_a_fifth_distinct_generator_using_standard_fields():
    assert list(gui.App.MESH_GENERATORS.items())[4] == (
        "генератор: C/H/O blocking (Quality ≥ 0,5)", "icem")
    app = controls(divisions="hidden invalid value")
    app.mesh_vars["yplus"].set("0,5")
    app.mesh_vars["n_surface"].set("40")
    opts = app.mesh_opts()
    assert opts.icem and opts.cblock
    assert not opts.structured and not opts.all_quad
    assert opts.structured_subdivisions == 2
    assert opts.yplus == .5 and opts.n_surface == 40
    assert opts.wake_refine and opts.transition_refine is None
    app.mesh_wake.set(False)
    app.mesh_tr.set(False)
    assert not app.mesh_opts().wake_refine
    assert app.mesh_opts().transition_refine is False


@pytest.mark.parametrize("mode", [True, False, "all_quad", "structured"])
def test_existing_generators_do_not_enable_automatic_blocking(mode):
    assert controls(mode).mesh_opts().icem is False


@pytest.mark.parametrize("mode,blocks,divisions", [
    (True, False, False), (False, False, False), ("all_quad", False, False),
    ("structured", True, True), ("icem", True, False), ("ogrid", True, False),
])
def test_control_visibility_keeps_only_block_boundaries_for_automatic_blocking(mode, blocks, divisions):
    app = controls(mode)
    app._structured_controls = Grid()
    app._structured_division_controls = Grid()
    app.mesh_show_blocks = Value(True)
    app._mesh = None
    app._sync_structured_controls()
    assert app._structured_controls.visible is blocks
    assert app._structured_division_controls.visible is divisions
    assert app.mesh_show_blocks.get() is blocks


def test_switching_between_block_generators_preserves_the_overlay_and_restores_subdivisions():
    app = controls("structured")
    app._structured_controls = Grid()
    app._structured_division_controls = Grid()
    app.mesh_show_blocks = Value(True)
    app._mesh = None
    for mode in ("structured", "icem", "structured"):
        app.mesh_gen.set(next(k for k, v in app.MESH_GENERATORS.items() if v == mode))
        app._sync_structured_controls()
        assert app._structured_controls.visible
        assert app.mesh_show_blocks.get()
        assert app._structured_division_controls.visible is (mode == "structured")


@pytest.mark.parametrize("mesh,compatible", [
    (None, False),
    (SimpleNamespace(), False),
    (SimpleNamespace(structured=True, structured_generation=1, structured_subdivisions=2), False),
    (SimpleNamespace(all_quad=True, all_quad_generation=2), False),
    (SimpleNamespace(icem=True, structured=True, all_quad=True), False),
    (icem_mesh(icem=False), False),
    (icem_mesh(icem_generation=0), False),
    (icem_mesh(icem_generation=1), False),
    (icem_mesh(), True),
])
def test_saved_automatic_blocking_requires_its_own_engine_and_generation(mesh, compatible):
    assert gui.App._same_mesh_mode(mesh, controls().mesh_opts()) is compatible


@pytest.mark.parametrize("mode", [True, False, "all_quad", "structured"])
def test_existing_modes_never_implicitly_resume_an_automatic_blocking_grid(mode):
    assert not gui.App._same_mesh_mode(icem_mesh(), controls(mode).mesh_opts())


def test_icem_generation_takes_precedence_over_structured_and_all_quad_metadata(monkeypatch):
    from aero2d import rans_mesh

    mesh = icem_mesh(structured_generation=-1, structured_subdivisions=4, all_quad_generation=-1)
    assert gui.App._same_mesh_mode(mesh, controls().mesh_opts())
    monkeypatch.setattr(rans_mesh, "ICEM_GENERATION", 3)
    assert not gui.App._same_mesh_mode(mesh, controls().mesh_opts())


def test_preview_identity_tracks_the_automatic_generator_version_and_standard_options(monkeypatch):
    from aero2d import rans_mesh

    af = naca4("0012", 25)
    app = controls()
    signature = app._mesh_signature(af, 1e6, 0., app.mesh_opts())
    assert signature == app._mesh_signature(af, 1e6, 13., app.mesh_opts())
    for mode in (True, False, "all_quad", "structured"):
        assert signature != app._mesh_signature(af, 1e6, 0., controls(mode).mesh_opts())
    app.mesh_structured_divisions.set("ignored")
    assert signature == app._mesh_signature(af, 1e6, 0., app.mesh_opts())
    app.mesh_vars["far_radius"].set("60")
    assert signature != app._mesh_signature(af, 1e6, 0., app.mesh_opts())
    app.mesh_vars["far_radius"].set("50")
    monkeypatch.setattr(rans_mesh, "STRUCTURED_GENERATION", -1)
    monkeypatch.setattr(rans_mesh, "ALL_QUAD_GENERATION", -1)
    assert signature == app._mesh_signature(af, 1e6, 0., app.mesh_opts())
    monkeypatch.setattr(rans_mesh, "ICEM_GENERATION", 3)
    assert signature != app._mesh_signature(af, 1e6, 0., app.mesh_opts())


def test_automatic_grid_block_boundaries_and_all_cell_quality_use_existing_metadata():
    ids = np.arange(6).reshape(2, 3)
    nodes = np.array([[0., 0.], [.5, 0.], [1., 0.], [0., 1.], [.5, 1.], [1., 1.]])
    mesh = icem_mesh(nodes=nodes, structured_blocks=[dict(node_ids=ids)], interfaces=[],
                     quality_singular_points=[])
    assert len(gui.App._structured_block_sides(mesh)) == 4
    assert "Блоков: 1" in gui.App._structured_block_info(mesh)
    assert gui.App._mesh_singular_points(mesh, [nodes[0]]) is mesh.quality_singular_points
    assert gui.App._mesh_singular_points(SimpleNamespace(icem=True), [nodes[0]]) == []


def test_ogrid_rejects_old_and_failed_blocking_meshes_and_tracks_its_own_generation(monkeypatch):
    from aero2d import rans_mesh

    app = controls("ogrid")
    opts = app.mesh_opts()
    assert opts.ogrid and not opts.icem and not opts.structured and not opts.all_quad
    ready = icem_mesh(ogrid=True, ogrid_quality_passed=True, ogrid_generation=rans_mesh.OGRID_GENERATION)
    rejected = icem_mesh(ogrid=True, ogrid_quality_passed=False, ogrid_generation=rans_mesh.OGRID_GENERATION)
    assert app._same_mesh_mode(ready, opts)
    assert not app._same_mesh_mode(rejected, opts)
    assert not app._same_mesh_mode(icem_mesh(), opts)
    assert not app._same_mesh_mode(ready, controls().mesh_opts())
    af = naca4("0012", 25)
    sig = app._mesh_signature(af, 1e6, 0., opts)
    monkeypatch.setattr(rans_mesh, "OGRID_GENERATION", rans_mesh.OGRID_GENERATION + 1)
    assert not app._same_mesh_mode(ready, opts)
    assert app._mesh_signature(af, 1e6, 0., opts) != sig


def test_ogrid_multi_file_keeps_original_vertices_other_modes_repanel(monkeypatch):
    from aero2d import geometry, multi

    app = controls("ogrid")
    app.src, app.mfile, app.method = Value("mfile"), Value("profile.dat"), Value("rans")
    original = [naca4("0012", 20), naca4("2412", 20)]
    original[1].x += 1.2
    resampled = naca4("0012", 81)
    monkeypatch.setattr(multi, "load_multi", lambda path: original)
    monkeypatch.setattr(geometry, "repanel", lambda *args, **kwargs: resampled)
    assert app.get_config() is original
    app.method.set("panel")
    assert app.get_config() == [resampled, resampled]
    app.method.set("rans")
    app.mesh_gen.set(controls().mesh_gen.get())
    assert app.get_config() == [resampled, resampled]


def test_ogrid_preview_signature_tracks_the_effective_reference_chord():
    from pathlib import Path

    app = controls("ogrid")
    path = Path(__file__).resolve().parents[1] / "examples" / "nlr7301_gap26.dat"
    app.src, app.mfile, app.method = Value("mfile"), Value(str(path)), Value("rans")
    app.cref = Value("авто")
    app._params = lambda: (0., np.array([0.]), 100, [1e6], 9., (1., 1.))
    app.solver_settings = lambda: {"turb_model": "sst"}
    *_, chord, signature = app._mesh_inputs()
    assert chord == pytest.approx(1.2018077)

    app.cref.set(format(chord, ".17g"))
    assert app._mesh_inputs()[-1] == signature

    app.cref.set("1")
    *_, nominal_chord, changed_signature = app._mesh_inputs()
    assert nominal_chord == 1.
    assert changed_signature != signature


def test_successful_preview_reports_current_mesh_and_height_in_chords():
    from tests.test_structured_refine import rectangle_mesh

    app = controls("ogrid")
    app.worker = None
    app.status = Value("Предыдущая сетка не прошла проверку")
    app.mesh_info, app.mesh_qsum, app.mesh_qsum2 = Value(""), Value(""), Value("")
    app.mesh_qt = SimpleNamespace(get_children=lambda: (), delete=lambda *args: None,
                                  insert=lambda *args, **kwargs: kwargs["text"])
    app.mesh_qsum_lbl = SimpleNamespace(configure=lambda **kwargs: None)
    app._sync_quality_row, app.draw_mesh = lambda: None, lambda: None
    mesh = rectangle_mesh(2, 2)
    mesh.wall_dist[:] = .5

    app._set_mesh("ready", mesh, 1e6, 2.)

    assert "Сетка построена. Ячеек 4." in app.status.get()
    assert "Опорная хорда c = 2" in app.mesh_info.get()
    assert "Высота первой ячейки ≈ 5.00e-01 c" in app.mesh_info.get()


def test_zoom_replaces_the_mesh_view_and_keeps_the_quality_scale():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure
    from aero2d.field import REGIONS
    from tests.test_structured_refine import rectangle_mesh

    app = controls()
    mesh = rectangle_mesh()
    app._mesh, app._mesh_cq = (None, mesh), {"quality": np.ones(mesh.n_cells)}
    app._qm_names = {"Quality": "quality"}
    app.mesh_qm, app.mesh_reg = Value("Quality"), Value(app.MESH_FULL_VIEW)
    app.mesh_fig = Figure()
    app.mesh_canvas = FigureCanvasAgg(app.mesh_fig)

    for region in (app.MESH_FULL_VIEW, "Задняя кромка и след", app.MESH_FULL_VIEW):
        app.mesh_reg.set(region)
        app.draw_mesh()
        view, scale = app.mesh_fig.axes
        assert view.get_title() == region
        assert scale.get_ylabel() == "Quality"
        assert sum(isinstance(c, PolyCollection) for c in view.collections) == 1
        if region in REGIONS:
            bounds = REGIONS[region]
            assert view.get_xlim() == bounds[:2]
            assert view.get_ylim() == bounds[2:]
        else:
            assert view.get_xlim()[0] < 0 and view.get_xlim()[1] > 2
            assert view.get_ylim()[0] < 0 and view.get_ylim()[1] > 2


def test_ogrid_quality_rejection_can_be_previewed_but_not_reused(monkeypatch):
    from queue import Queue
    from aero2d import rans, rans_mesh
    from aero2d.icem_quality import ICEMQualityError

    app = controls("ogrid")
    opts = app.mesh_opts()
    rejected = icem_mesh(ogrid=True, ogrid_quality_passed=False, ogrid_generation=rans_mesh.OGRID_GENERATION)
    error = ICEMQualityError("Quality_min=0.41", {})
    error.mesh = rejected

    def backend(*args, **kwargs):
        raise error

    app._mesh_inputs = lambda: ([], 1e6, 0., opts, 1., "sig")
    app.mesh_info = Value("")
    app.status, app.worker = Value(""), None
    app.q = Queue()
    monkeypatch.setattr(rans, "mesh_for", backend)
    monkeypatch.setattr(gui.threading, "Thread", lambda target, daemon: SimpleNamespace(start=target))
    app.build_mesh_preview()
    assert app.q.get_nowait() == ("mesh_preview", app._mesh_preview_request, rejected, 1e6, 1., "Quality_min=0.41")
    assert not app._same_mesh_mode(rejected, opts)

    app._mesh = ("sig", rejected)
    app._mesh_rejection = str(error)
    app.worker = None
    app.get_config = lambda: naca4("0012", 25)
    app._params = lambda: (.15, np.array([0.]), 100, [1e6], 9., (1., 1.))
    app.method, app.grid_name, app.rans_iter = Value("rans"), Value(""), Value("100")
    app.conv_settings = lambda: {}
    app.solver_settings = lambda: {}
    app.polars = []
    errors = []
    app._input_error = lambda exc: errors.append(str(exc))
    app._new_res = lambda: pytest.fail("A rejected O-grid must stop before solver setup")
    app.run()
    assert errors == [str(error)]


def _app_with_mesh_preview(signature):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    app = controls("cgrid_reference")
    app._mesh = (signature, object())
    app._mesh_rejection = "Previous quality rejection"
    app._mesh_cq = {"quality": [.4]}
    app._mesh_qrows = {"quality": {}}
    app.status, app.worker = Value(""), None
    app.mesh_info, app.mesh_qsum, app.mesh_qsum2, app.mesh_qhint = (Value("old") for _ in range(4))
    app.mesh_qsum_lbl = SimpleNamespace(configure=lambda **kwargs: None)
    rows = ["quality"]
    app.mesh_qt = SimpleNamespace(get_children=lambda: tuple(rows), delete=lambda *args: rows.clear())
    app.mesh_fig, app.mesh_hfig = Figure(), Figure()
    app.mesh_canvas = FigureCanvasAgg(app.mesh_fig)
    app.mesh_hcanvas = FigureCanvasAgg(app.mesh_hfig)
    app.mesh_fig.add_subplot()
    app.mesh_hfig.add_subplot()
    app.polars = [object()]
    return app


def test_switching_multielement_file_clears_the_previous_mesh_and_its_statistics(monkeypatch):
    from matplotlib.figure import Figure

    app = _app_with_mesh_preview("nlr7301.dat")
    polar = app.polars[0]
    app.src, app.mfile, app.file_disp = Value("mfile"), Value("nlr7301.dat"), Value("")
    app.get_config = lambda: [naca4("0012", 20), naca4("2412", 20)]
    app._mesh_inputs = lambda: ([], 1e6, 0., None, 1., app.mfile.get())
    app.t_geo = SimpleNamespace(ax=Figure().add_subplot(), draw=lambda: None)
    request = app._mesh_preview_request = (object(), "nlr7301.dat")
    previous_mesh = app._mesh[1]
    app._invalidate_stale_mesh()
    assert app._mesh[1] is previous_mesh
    pending = []
    app.after_idle = pending.append
    monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **kwargs: "other.dat")

    app.open_mfile()
    assert app.file_disp.get() == "other.dat"
    assert len(pending) == 1
    pending.pop()()

    assert app._mesh is None and app._mesh_rejection is None and app._mesh_cq is None
    assert app._mesh_preview_request is None
    app._finish_mesh_preview(request, previous_mesh, 1e6, 1.)
    assert app._mesh is None
    assert not app.mesh_qt.get_children() and not app._mesh_qrows
    assert not app.mesh_fig.axes
    assert app.mesh_qsum2.get() == "" and app.mesh_qhint.get() == ""
    assert app.polars == [polar]


def test_failed_mesh_preview_displays_only_the_error_from_the_latest_request(monkeypatch):
    from queue import Queue
    from aero2d import rans

    app = _app_with_mesh_preview("sig")
    app._mesh_inputs = lambda: ([], 1e6, 0., app.mesh_opts(), 1., "sig")
    app.q = Queue()
    jobs, errors = [], []
    outcomes = iter((object(), None))

    def backend(*args, **kwargs):
        result = next(outcomes)
        if result is None:
            raise ValueError("Нет разделителя в щели")
        return result

    monkeypatch.setattr(rans, "mesh_for", backend)
    monkeypatch.setattr(gui.threading, "Thread", lambda target, daemon: SimpleNamespace(start=lambda: jobs.append(target)))
    monkeypatch.setattr(gui.messagebox, "showerror", lambda title, message: errors.append(message))
    app._set_mesh = lambda *args: pytest.fail("A stale result must not replace the current preview")

    app.build_mesh_preview()
    jobs.pop(0)()
    app.build_mesh_preview()
    jobs.pop(0)()
    first, second = app.q.get_nowait(), app.q.get_nowait()
    app._finish_mesh_preview(*first[1:])
    assert not errors
    app._finish_mesh_preview(*second[1:])

    assert errors == ["Нет разделителя в щели"]
    assert app._mesh is None and app._mesh_rejection is None
    assert app.mesh_info.get().endswith("Нет разделителя в щели")
    assert not app.mesh_qt.get_children() and not app.mesh_fig.axes


@pytest.mark.parametrize("mode,mesh", [
    ("icem", SimpleNamespace(structured=True, structured_generation=1, structured_subdivisions=2)),
    ("icem", icem_mesh(icem_generation=0)),
    ("structured", icem_mesh()),
    ("all_quad", icem_mesh()),
    (True, icem_mesh()),
    (False, icem_mesh()),
])
def test_run_skips_the_saved_polar_resume_prompt_when_icem_mode_or_generation_differs(monkeypatch, mode, mesh):
    app = controls(mode)
    af = naca4("0012", 25)
    opts = app.mesh_opts()
    signature = app._mesh_signature(af, 1e6, 0., opts)
    app.worker = None
    app.get_config = lambda: af
    app._params = lambda: (.15, np.array([0., 2.]), 100, [1e6], 9., (1., 1.))
    app.method = Value("rans")
    app.grid_name = Value("unused")
    app.rans_iter = Value("100")
    app.conv_settings = lambda: {}
    app.solver_settings = lambda: {}
    app._mesh_inputs = lambda: ([af], 1e6, 0., opts, 1., signature)
    app._mesh = None
    geo_signature = app._mesh_signature(af, 1e6, 0., None)
    app.polars = [SimpleNamespace(method="rans", mach=.15, alpha=[0.], ok=[True], chord_ref=1.,
                                 field_ctx=dict(geo_sig=geo_signature, mesh=mesh, elements=[af]))]
    monkeypatch.setattr(gui.core, "rans_seeds", lambda polar: {0.: object()})

    def unexpected_prompt(*args, **kwargs):
        pytest.fail("A different mesh generator must start a fresh calculation")

    class FreshCalculation(Exception):
        pass

    def new_result():
        raise FreshCalculation

    monkeypatch.setattr(gui.messagebox, "askyesnocancel", unexpected_prompt)
    app._new_res = new_result
    with pytest.raises(FreshCalculation):
        app.run()
