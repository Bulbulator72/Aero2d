"""Structured generator selection, logical-block overlay and saved-grid identity."""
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


def controls(mode, divisions="2"):
    app = gui.App.__new__(gui.App)
    app.mesh_vars = {key: Value(default) for key, _, default, _ in app.MESH_FIELDS}
    app.mesh_gen = Value(next(k for k, v in app.MESH_GENERATORS.items() if v == mode))
    app.mesh_wake = Value(True)
    app.mesh_tr = Value(True)
    app.mesh_structured_divisions = Value(divisions)
    return app


@pytest.mark.parametrize("mode,cblock,all_quad", [(True, True, False), (False, False, False), ("all_quad", True, True)])
def test_hidden_invalid_structured_entry_does_not_change_previous_modes(mode, cblock, all_quad):
    opts = controls(mode, "not a number").mesh_opts()
    assert opts.structured is False
    assert opts.structured_subdivisions == 2
    assert opts.cblock is cblock and opts.all_quad is all_quad


def test_structured_selector_keeps_a_separate_engine_and_resolution():
    opts = controls("structured", "3").mesh_opts()
    assert opts.structured and not opts.all_quad and opts.cblock
    assert opts.structured_subdivisions == 3


@pytest.mark.parametrize("bad", ["", "1", "5", "2.0", "nan", "bad"])
def test_structured_subdivisions_must_be_an_integer_in_the_supported_range(bad):
    with pytest.raises(ValueError, match="целое число от 2 до 4"):
        controls("structured", bad).mesh_opts()


@pytest.mark.parametrize("mode,count", [
    (True, "2"), (False, "9"), ("all_quad", "4"), ("structured", "12"), ("icem", "8"),
    ("ogrid", "3"), ("ogrid_wake", "4"),
])
def test_explicit_wall_rows_disable_total_thickness_and_change_the_mesh_signature(mode, count):
    app = controls(mode, "3")
    foil = naca4("0012", 25)
    app.mesh_vars["bl_thickness"].set("0.013")
    automatic = app.mesh_opts()
    assert automatic.layer_count == 0 and automatic.bl_thickness == 0.013
    app.mesh_vars["layer_count"].set(count)
    app.mesh_vars["bl_thickness"].set("not a number")
    manual = app.mesh_opts()
    assert manual.layer_count == int(count) and manual.bl_thickness == 0
    assert manual.ratio == automatic.ratio and manual.yplus == automatic.yplus
    assert app._mesh_signature(foil, 1e6, 0., manual) != app._mesh_signature(foil, 1e6, 0., automatic)


def test_wall_row_count_is_ignored_for_the_article_mesh():
    app = controls("cgrid_reference")
    app.mesh_vars["layer_count"].set("not a number")
    app.mesh_vars["bl_thickness"].set("0.013")
    opts = app.mesh_opts()
    assert opts.layer_count == 0 and opts.bl_thickness == 0.013


def test_wall_layer_controls_enable_thickness_only_when_it_is_an_input():
    app = controls(True)
    count_states, thickness_states = [], []
    app._mesh_layer_count_entry = SimpleNamespace(configure=lambda state: count_states.append(state))
    app._mesh_bl_thickness_entry = SimpleNamespace(configure=lambda state: thickness_states.append(state))
    app._sync_wall_layer_controls()
    app.mesh_vars["layer_count"].set("12")
    app._sync_wall_layer_controls()
    app.mesh_gen.set(next(k for k, v in app.MESH_GENERATORS.items() if v == "cgrid_reference"))
    app._sync_wall_layer_controls()
    assert count_states == ["normal", "normal", "disabled"]
    assert thickness_states == ["normal", "disabled", "normal"]


def test_wall_row_count_rejects_non_integer_text():
    app = controls(True)
    app.mesh_vars["layer_count"].set("12.0")
    with pytest.raises(ValueError, match="число рядов у стенки — целое число"):
        app.mesh_opts()


@pytest.mark.parametrize("mode,count", [(True, "-2"), (True, "1"), ("all_quad", "5"), ("structured", "13")])
def test_wall_row_count_obeys_the_generator_constraints(mode, count):
    app = controls(mode, "3")
    app.mesh_vars["layer_count"].set(count)
    with pytest.raises(ValueError):
        app.mesh_opts()


def test_wall_layer_info_distinguishes_actual_and_target_rows():
    mesh = SimpleNamespace(mesh_opts=dict(layer_count=12), wall_layer_target_thickness=0.024)
    assert gui.App._wall_layer_info(mesh, 2.) == (
        "Целевое число рядов у стенки — 12. Расчётная толщина слоя — 0.012 c.")
    mesh.wall_layer_counts = (12, 12)
    assert gui.App._wall_layer_info(mesh, 2.).startswith("Рядов у стенки — 12.")
    mesh.wall_layer_counts = (12, 10)
    assert gui.App._wall_layer_info(mesh, 2.).startswith("Рядов у стенки по элементам — 12, 10.")


@pytest.mark.parametrize("mesh,compatible", [
    (SimpleNamespace(), False),
    (SimpleNamespace(all_quad=True, all_quad_generation=2), False),
    (SimpleNamespace(structured=True, all_quad=True), False),
    (SimpleNamespace(structured=True, structured_generation=1, structured_subdivisions=2), True),
    (SimpleNamespace(structured=True, all_quad=True, structured_generation=1, structured_subdivisions=2), True),
    (SimpleNamespace(structured=True, structured_generation=0, structured_subdivisions=2), False),
    (SimpleNamespace(structured=True, structured_generation=1, structured_subdivisions=3), False),
])
def test_saved_structured_mesh_requires_matching_engine_generation_and_resolution(mesh, compatible):
    assert gui.App._same_mesh_mode(mesh, controls("structured").mesh_opts()) is compatible


@pytest.mark.parametrize("mode", [True, False, "all_quad"])
def test_structured_mesh_is_never_reused_by_previous_engines(mode):
    mesh = SimpleNamespace(structured=True, all_quad=True, structured_generation=1, structured_subdivisions=2)
    assert not gui.App._same_mesh_mode(mesh, controls(mode).mesh_opts())


def test_preview_identity_distinguishes_structured_resolution_and_version(monkeypatch):
    from aero2d import rans_mesh
    app = controls("structured")
    af = naca4("0012", 25)
    signature = app._mesh_signature(af, 1e6, 0., app.mesh_opts())
    assert signature == app._mesh_signature(af, 1e6, 13., app.mesh_opts())
    assert signature != app._mesh_signature(af, 1e6, 0., controls("all_quad").mesh_opts())
    assert signature != app._mesh_signature(af, 1e6, 0., controls(True).mesh_opts())
    app.mesh_structured_divisions.set("3")
    assert signature != app._mesh_signature(af, 1e6, 0., app.mesh_opts())
    app.mesh_structured_divisions.set("2")
    monkeypatch.setattr(rans_mesh, "STRUCTURED_GENERATION", 2)
    assert signature != app._mesh_signature(af, 1e6, 0., app.mesh_opts())


def test_logical_boundary_overlay_contains_only_the_four_block_sides():
    ids = np.arange(6).reshape(2, 3)
    nodes = np.array([[0., 0.], [.5, 0.], [1., 0.], [0., 1.], [.5, 1.], [1., 1.]])
    mesh = SimpleNamespace(structured=True, structured_blocks=[dict(node_ids=ids)], nodes=nodes)
    sides = gui.App._structured_block_sides(mesh)
    assert len(sides) == 4
    assert sorted(len(side) for side in sides) == [2, 2, 3, 3]
    for side in sides:
        assert np.all(side[:, 0] == side[0, 0]) or np.all(side[:, 1] == side[0, 1])
    mesh.structured = False
    assert gui.App._structured_block_sides(mesh) == []


def test_block_count_and_sizes_are_reported_without_altering_legacy_information():
    mesh = SimpleNamespace(structured=True, structured_blocks=[dict(node_ids=np.zeros((3, 4), int)),
                                                              dict(node_ids=np.zeros((3, 3), int))])
    text = gui.App._structured_block_info(mesh)
    assert "Блоков: 2" in text and "2 × 2–3" in text
    assert gui.App._structured_block_info(SimpleNamespace()) == ""
    assert gui.App._mesh_singular_points(mesh, [np.array([1., 0.])]) == []
