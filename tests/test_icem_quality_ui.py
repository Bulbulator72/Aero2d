"""ICEM 2 displays the strict raw Quality floor without changing legacy norms."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.figure import Figure

from aero2d import gui
from aero2d.rans_mesh import QUALITY_NORMS, quality_norms, quality_summary


def mesh(**metadata):
    return SimpleNamespace(n_cells=2, centroid=np.array([[1., 0.], [0., 1.]]), **metadata)


def metrics(quality=(.4999999, .5)):
    return dict(det=np.ones(2), quality=np.array(quality), angle=np.full(2, 90.),
                vol_ratio=np.ones(2), nonortho=np.zeros(2))


@pytest.mark.parametrize("generation", [2, 3])
def test_icem_quality_uses_the_unrounded_half_threshold(generation):
    current = mesh(icem=True, icem_generation=generation)
    row = next(row for row in quality_summary(current, metrics()) if row["key"] == "quality")
    assert row["norm"] == "≥ 0.5"
    assert row["worst"] == .4999999
    assert row["n_bad"] == 1
    assert row["status"] == row["status_rest"] == "bad"
    passing = next(row for row in quality_summary(current, metrics((.5, .5)))
                   if row["key"] == "quality")
    assert passing["n_bad"] == 0
    assert passing["status"] == "ok"


@pytest.mark.parametrize("metadata", [
    {}, {"cblock": True}, {"all_quad": True}, {"structured": True},
    {"icem": True, "icem_generation": 1}, {"icem": False, "icem_generation": 2},
])
def test_legacy_norms_and_classification_are_unchanged(metadata):
    current = mesh(**metadata)
    assert quality_norms(current) == QUALITY_NORMS
    row = next(row for row in quality_summary(current, metrics()) if row["key"] == "quality")
    assert row["norm"] == "≥ 0.3"
    assert row["n_bad"] == 0
    assert row["status"] == "ok"


def test_norm_helper_returns_a_copy_and_overrides_only_icem_quality():
    current = mesh(icem=True, icem_generation=2)
    expected = QUALITY_NORMS.copy()
    expected["quality"] = (.5, .5, True)
    assert quality_norms(current) == expected
    changed = quality_norms(current)
    changed["det"] = (1., 1., True)
    assert quality_norms()["det"] == QUALITY_NORMS["det"] == (.3, .1, True)
    assert QUALITY_NORMS["quality"] == (.3, .15, True)


def test_icem_ignores_explicit_singularity_exclusions_in_summary_and_gui():
    points = [np.array([1., 0.])]
    current = mesh(icem=True, icem_generation=2, quality_singular_points=points)
    row = next(row for row in quality_summary(current, metrics(), singular=points)
               if row["key"] == "quality")
    assert row["status"] == row["status_rest"] == "bad"
    assert row["note"] == ""
    assert gui.App._mesh_singular_points(current, points) == []
    legacy = mesh(quality_singular_points=points)
    assert gui.App._mesh_singular_points(legacy, points) is points
    legacy_row = next(row for row in quality_summary(legacy, metrics((.1, .5)), singular=points)
                      if row["key"] == "quality")
    assert legacy_row["status"] == "bad"
    assert legacy_row["status_rest"] == "ok"
    assert legacy_row["note"]


@pytest.mark.parametrize("metadata,threshold", [
    ({"icem": True, "icem_generation": 2}, .5),
    ({"icem": True, "icem_generation": 3}, .5),
    ({"icem": True, "icem_generation": 1}, .3),
    ({"all_quad": True}, .3),
    ({"structured": True}, .3),
])
def test_histogram_marks_the_current_mesh_quality_threshold(metadata, threshold):
    app = gui.App.__new__(gui.App)
    app._mesh = (None, mesh(**metadata))
    app._mesh_cq = metrics()
    app.mesh_hfig = Figure()
    app.mesh_hcanvas = SimpleNamespace(draw_idle=lambda: None)
    app._draw_quality_hist("quality")
    ax = app.mesh_hfig.axes[0]
    assert np.array_equal(ax.lines[0].get_xdata(), [threshold, threshold])
    colors = [bar.get_facecolor() for bar in ax.patches]
    assert len(colors) == 2
    if threshold == .5:
        assert colors[0] != colors[1]
    else:
        assert colors[0] == colors[1]
