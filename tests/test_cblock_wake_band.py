"""Local refinement downstream of the last trailing edge in the hybrid C-block mesh."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from aero2d.multi import load_multi
from aero2d.rans import mesh_for
from aero2d.rans_mesh import MeshOptions
from tests.test_icem_gui import controls


def test_growth_cap_handles_long_thin_wakes_without_overflow():
    from aero2d.cblock import _limited_growth

    cols = np.arange(1, 10001)
    with np.errstate(over="raise"):
        heights = _limited_growth(1e-5, 1.8, cols, .002)
    np.testing.assert_array_equal(heights[:100], np.minimum(1e-5 * 1.8**cols[:100], .002))
    assert np.all(heights[100:] == .002)


def test_width_is_only_active_for_cblock_wake_refinement():
    app = controls(True)
    assert app.mesh_opts().wake_half_width == 0.0
    app.mesh_vars["wake_half_width"].set("0,05")
    assert app.mesh_opts().wake_half_width == 0.05
    app.mesh_wake.set(False)
    assert app.mesh_opts().wake_half_width == 0.0
    app.mesh_wake.set(True)
    mode = next(name for name, value in app.MESH_GENERATORS.items() if value == "cgrid_reference")
    app.mesh_gen.set(mode)
    assert app.mesh_opts().wake_half_width == 0.0


@pytest.mark.parametrize("value", ["-0.01", "nan", "inf"])
def test_width_rejects_invalid_values(value):
    app = controls(True)
    app.mesh_vars["wake_half_width"].set(value)
    with pytest.raises(ValueError, match="полуширина сгущения"):
        app.mesh_opts()


def quad_coordinates(mesh):
    return np.array([mesh.nodes[cell] for cell in mesh.cells if len(cell) == 4])


def test_nlr7301_wider_wake_refines_exterior_without_changing_cblocks():
    pytest.importorskip("gmsh")
    path = Path(__file__).absolute().parents[1] / "examples" / "nlr7301_gap13.dat"
    elements = load_multi(path)
    options = MeshOptions(ratio=1.15, bl_thickness=0.006, near_size=0.002, growth=0.15,
                          far_radius=20., far_size=5., wake_length=0.6, wake_size=0.005)
    thin = mesh_for(elements, 0., 6.2e6, chord=1., opts=options)
    wide = mesh_for(elements, 0., 6.2e6, chord=1., opts=replace(options, wake_half_width=0.05))
    for mesh in (thin, wide):
        assert mesh.generator.startswith("С-блок")
        assert np.all(mesh.volume > 0)
    np.testing.assert_array_equal(quad_coordinates(wide), quad_coordinates(thin))

    aft = max(elements, key=lambda e: float(np.max(e.x)))
    tip = np.argmax(aft.x)

    def widths(mesh):
        x, y = mesh.centroid.T - np.array([[aft.x[tip]], [aft.y[tip]]])
        selected = (0.40 < x) & (x < 0.52) & (0.19 < y) & (y < 0.24)
        assert selected.any()
        return np.sqrt(mesh.volume[selected])

    assert np.median(widths(wide)) < 0.70 * np.median(widths(thin))
