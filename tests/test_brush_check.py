"""The brush must validate the entire preview and leave walls intact."""
from copy import deepcopy

import numpy as np
import pytest

from aero2d.brush_check import validate_brush_mesh
from aero2d.local_refine import _bisect
from aero2d.rans_mesh import _connectivity, quality_summary
from tests.test_local_refine import hybrid


def split_pair(mesh, left=10):
    i, = np.flatnonzero((mesh.face_cells == (left, left + 1)).all(axis=1))
    edge = set(mesh.face_nodes[i])
    apex = [[next(iter(set(mesh.cells[j]) - edge)) for j in (left, left + 1)]]
    return _bisect(mesh, np.array([i]), apex)[0]


def test_full_quality_and_wall_invariance_do_not_depend_on_face_order():
    original = hybrid()
    new = split_pair(original)
    ids = np.random.default_rng(42).permutation(len(new.face_tag))
    for k in ("cells", "nodes", "center", "normal", "area", "tag", "body"):
        name = "face_" + k
        setattr(new, name, getattr(new, name)[ids])
    values = validate_brush_mesh(original, new)
    assert values["cells"] == original.n_cells + 2
    assert values["wall_faces"] == values["quads"] == 6 and values["first_height_max_change"] == 0.
    assert values["volume_ratio_max"] == 4.
    assert values["quality_min"] > .5 and values["min_angle"] == pytest.approx(45.)
    assert values["nonortho_max"] <= 60. and values["det_min"] == 1.


def test_new_volume_jump_is_rejected_even_when_gui_classifies_it_as_warning():
    original = hybrid(layer_height=2.)
    new = split_pair(original)
    assert all(r["status"] == "ok" for r in quality_summary(original))
    assert next(r["status"] for r in quality_summary(new) if r["key"] == "vol_ratio") == "warn"
    with pytest.raises(ValueError, match=r"Volume change = 8, требуется ≤ 5") as error:
        validate_brush_mesh(original, new)
    assert "До мазка" not in str(error.value)


def test_checks_entire_mesh_including_quads_and_hybrid_quality_limits():
    original = hybrid(width=6.)
    with pytest.raises(ValueError, match=r"(?s)Quality = .+требуется ≥ 0.3.+Min angle") as error:
        validate_brush_mesh(original, deepcopy(original))
    assert "До мазка тоже вне нормы" in str(error.value)
    skew = hybrid(wall_shift=-2.4)
    with pytest.raises(ValueError, match="Non-orthogonality"):
        validate_brush_mesh(skew, split_pair(skew))


@pytest.mark.parametrize("damage,reason", [
    ("node", "исходных узлов"),
    ("body", "контуры"),
    ("quad", "связность"),
    ("gap", "первого ряда"),
    ("distance", "геометрию"),
    ("topology", "Сетка RANS"),
])
def test_failure_never_repairs_source_or_hides_invalid_geometry(damage, reason):
    original = hybrid()
    new = split_pair(original)
    if damage == "node":
        nodes = new.nodes.copy()
        nodes[0, 0] += 1e-6
        wall = {tuple(sorted(v)): 0 for v in new.face_nodes[new.face_tag == 1]}
        far = {tuple(sorted(v)) for v in new.face_nodes[new.face_tag == 2]}
        new = _connectivity(nodes, new.cells, wall, far, ())
    elif damage == "body":
        new.face_body[np.flatnonzero(new.face_tag == 1)[0]] = 1
    elif damage == "quad":
        new.cells[0] = list(np.roll(new.cells[0], 1))
    elif damage == "gap":
        new.centroid[0, 1] += .01  # single face, unchanged median
    elif damage == "distance":
        new.wall_dist[1] += .01
    else:
        new.face_tag[0] = 100
    with pytest.raises(ValueError, match=reason):
        validate_brush_mesh(original, new)
    assert original.nodes[0, 0] == 0. and original.centroid[0, 1] == original.wall_dist[1] == .5
    assert all(r["status"] == "ok" for r in quality_summary(original))


def test_wall_fan_triangle_is_protected():
    original = hybrid(fan=True)
    new = split_pair(original, left=0)
    with pytest.raises(ValueError, match="первого ряда|связность"):
        validate_brush_mesh(original, new)
