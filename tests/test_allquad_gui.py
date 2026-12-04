"""Generator selection, cache identity and stored-grid compatibility without CFD."""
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


def mesh_controls(label):
    app = gui.App.__new__(gui.App)
    app.mesh_vars = {key: Value(default) for key, _, default, _ in gui.App.MESH_FIELDS}
    app.mesh_gen = Value(label)
    app.mesh_wake = Value(True)
    app.mesh_tr = Value(True)
    return app


@pytest.mark.parametrize("label, cblock, all_quad", [
    (list(gui.App.MESH_GENERATORS)[0], True, False),
    (list(gui.App.MESH_GENERATORS)[1], False, False),
    (list(gui.App.MESH_GENERATORS)[2], True, True),
    ("unknown legacy label", True, False),
])
def test_generator_selection_keeps_old_paths_and_exposes_all_quad(label, cblock, all_quad):
    opts = mesh_controls(label).mesh_opts()
    assert opts.cblock is cblock
    assert opts.all_quad is all_quad
    assert opts.yplus == 1.0 and opts.ratio == 1.2


def test_generator_switch_invalidates_the_preview_grid_cache():
    af = naca4("0012", 25)
    controls = mesh_controls(list(gui.App.MESH_GENERATORS)[0])
    old = controls._mesh_signature(af, 1e6, 0, controls.mesh_opts())
    controls.mesh_gen = Value(list(gui.App.MESH_GENERATORS)[2])
    new = controls._mesh_signature(af, 1e6, 0, controls.mesh_opts())
    assert old != new
    assert new == controls._mesh_signature(af, 1e6, 13, controls.mesh_opts())


@pytest.mark.parametrize("stored, requested, compatible", [
    (SimpleNamespace(), False, True),
    (SimpleNamespace(), True, False),
    (SimpleNamespace(all_quad=True), False, False),
    (SimpleNamespace(all_quad=True), True, False),
    (SimpleNamespace(all_quad=True, all_quad_generation=1), True, False),
    (SimpleNamespace(all_quad=True, all_quad_generation=2), True, True),
])
def test_all_quad_switch_requires_a_new_grid(stored, requested, compatible):
    assert gui.App._same_mesh_mode(stored, SimpleNamespace(all_quad=requested)) is compatible


def test_all_quad_quality_counts_every_cell_including_the_trailing_edge():
    trailing_edges = [np.array([1., 0.])]
    assert gui.App._mesh_singular_points(SimpleNamespace(all_quad=True), trailing_edges) == []
    assert gui.App._mesh_singular_points(
        SimpleNamespace(all_quad=True, quality_singular_points=[]), trailing_edges) == []
    assert gui.App._mesh_singular_points(SimpleNamespace(generator="С-блок у каждого элемента"), trailing_edges) == []
    assert gui.App._mesh_singular_points(SimpleNamespace(generator="слой gmsh"), trailing_edges) is trailing_edges
