"""Conformal wake transitions and independent saved-mesh identity."""
import numpy as np
import pytest

from aero2d.icem_ogrid_exterior import _sine
from aero2d.icem_ogrid_wake import _wake_coordinates, _wake_columns, _join_grids
from aero2d.rans import coarse_options, mesh_for
from aero2d.rans_mesh import OGRID_GENERATION
from aero2d.geometry import naca4
from tests.test_icem_gui import controls, icem_mesh
from tests.test_icem_dispatch import fake_backend


def square_grids(inner, outer, rows, center=(0., 0.)):
    corners = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    t = np.linspace(0., 1., 21)[:, None]
    return [(inner+(outer-inner)*rows[:, None, None])*(a+t*(b-a))+center
            for a, b in zip(corners, np.roll(corners, -1, axis=0))]


def test_wake_grading_preserves_outer_and_near_stitches_and_tightens_spacing():
    radial = np.linspace(0., 1., 61)**2
    flap = square_grids(.8, 1., np.linspace(0., 1., 6))
    far = square_grids(1., 10., radial)[1]
    points, grids = [], []
    for patch in [*flap, far]:
        ids = np.arange(len(points), len(points)+patch.shape[0]*patch.shape[1])
        grids.append(ids.reshape(patch.shape[:2]))
        points.extend(patch.reshape(-1, 2).tolist())
    original = np.array(points)
    tip = np.array([.8, 0.])
    lo, j, hi = _wake_columns(original, grids[:4], tip, .04)
    downstream = grids[-1]
    graded, reach = _wake_coordinates(original, downstream, lo, j, hi, tip, 1.2, .04, .64)
    assert 0 < reach < 1.2
    assert hi-lo >= 2
    for ids in (np.concatenate([g.ravel() for g in grids[:4]]), downstream[:3],
                downstream[-1], downstream[:, [0, -1]]):
        np.testing.assert_array_equal(graded[ids], original[ids])
    patch = graded[downstream]
    assert (_sine(patch) > 0).all()
    assert (patch[1:, j, 0] <= 2).sum() > (far[1:, j, 0] <= 2).sum()
    assert np.all(np.diff(patch[:, j, 0]) > 0)


def test_join_preserves_the_exact_shared_nodes():
    left = np.array([[0, 1, 2], [4, 5, 6]])
    right = np.array([[2, 3], [6, 7]])
    np.testing.assert_array_equal(_join_grids([left, right]), [[0, 1, 2, 3], [4, 5, 6, 7]])


def test_wake_selection_reaches_the_backend_and_is_not_reused_across_modes(monkeypatch):
    calls = []
    fake_backend(monkeypatch, "aero2d.icem_ogrid", "build_ogrid_mesh", calls)
    app = controls("ogrid_wake")
    options = app.mesh_opts()
    assert options.ogrid and options.ogrid_wake
    elements = [naca4("0012", 20), naca4("2412", 20)]
    mesh_for(elements, 0., 1e6, opts=options)
    assert calls[0][1]["wake_layout"] is True
    assert calls[0][1]["wake_block"] == 1.2 and calls[0][1]["wake_size"] == .008
    auxiliary = coarse_options(elements, options)
    assert not auxiliary.ogrid and not auxiliary.ogrid_wake
    regular = icem_mesh(ogrid=True, ogrid_generation=OGRID_GENERATION, ogrid_quality_passed=True)
    wake = icem_mesh(ogrid=True, ogrid_wake=True, ogrid_generation=OGRID_GENERATION, ogrid_quality_passed=True)
    assert app._same_mesh_mode(wake, options)
    assert not app._same_mesh_mode(regular, options)
    assert not app._same_mesh_mode(wake, controls("ogrid").mesh_opts())


def test_wake_view_reaches_the_requested_end():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from tests.test_icem_gui import Value
    from tests.test_structured_refine import rectangle_mesh

    app = controls("ogrid_wake")
    mesh = rectangle_mesh(3, 3)
    mesh.icem_report = {"wake": {"tip": (1., 1.), "length_in_coordinates": 1.2}}
    mesh.structured_blocks = [{"region": "wake", "node_ids": np.array([[5, 9], [6, 10], [7, 11]])}]
    app._mesh = None, mesh
    app._mesh_cq = None
    app.mesh_qm = Value("нет (только сетка)")
    app._qm_names = {"нет (только сетка)": None}
    app.mesh_reg = Value("След закрылка")
    app.mesh_fig = Figure()
    app.mesh_canvas = FigureCanvasAgg(app.mesh_fig)
    app.draw_mesh()
    view, = app.mesh_fig.axes
    assert view.get_title() == "След закрылка"
    assert view.get_xlim()[1] >= 2.2
