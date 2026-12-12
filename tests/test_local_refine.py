"""Conforming bisection and conservative restart of a hybrid C-block."""
import copy

import numpy as np
import pytest

from aero2d.local_refine import eligible_outer, refine_outer, splittable_outer
from aero2d.mesh_check import validate_rans_mesh
from aero2d.rans_mesh import _connectivity, cell_quality, quality


def hybrid(layer_height=1., width=1., fan=False, wall_shift=0.):
    """One protected row below three triangular rows. Bottom boundary is the wall."""
    nx, ny = 6, 4
    ys = np.r_[0., layer_height + np.arange(ny)]
    points = np.array([(width * x, y) for y in ys for x in range(nx + 1)])
    points[:nx + 1, 0] += wall_shift
    cells = []
    wall, far = {}, set()
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b, c, d = a + 1, a + nx + 2, a + nx + 1
            if j == 0:
                wall[a, b] = 0
            if i == 0:
                far.add((a, d))
            if i == nx - 1:
                far.add((b, c))
            if j == ny - 1:
                far.add((d, c))
            if j == 0 and not (fan and i == 0):
                cells.append([a, b, c, d])
            else:
                cells.extend([[a, b, c], [c, d, a]])
    m = _connectivity(points, cells, wall, far, ())
    m.generator = "С-блок у каждого элемента + треугольники"
    m.mesh_opts = {"layer_count": 1}
    m.wall_layer_counts = (1,)
    return m


def state(mesh, nv=5):
    q = np.tile([1., .2, -.03, 2., .1, -3., -.5][:nv], (mesh.n_cells, 1))
    q[:, 0] += .02 * np.arange(mesh.n_cells)
    if nv != 6:
        q[::2, 4] = -.05  # SA-neg
    return q


def boundary(mesh):
    return {tuple(edge): (t, b) for edge, t, b in zip(mesh.face_nodes, mesh.face_tag, mesh.face_body) if t}


@pytest.mark.parametrize("nv", [5, 6, 7])
def test_one_marked_triangle_one_neighbour_and_conservative_restart(nv):
    source = hybrid()
    q = state(source, nv)
    old, old_q = copy.deepcopy(source), q.copy()
    mask = np.zeros(source.n_cells, bool)
    mask[10] = True
    new, mapped, report = refine_outer(source, q, mask, chord=10.)
    validate_rans_mesh(new)
    assert report["selected"] == report["refined"] == 1
    assert report["added"] == 2 and report["new_cells"] == report["old_cells"] + 2
    assert report["conservation_error"] < 1e-14
    assert new.local_refinement == report
    assert boundary(new) == boundary(source)
    assert len(new.nodes) == len(source.nodes) + 1
    np.testing.assert_array_equal(new.nodes[:-1], old.nodes)
    np.testing.assert_array_equal(new.centroid[:6], old.centroid[:6])
    assert [i for i, (a, b) in enumerate(zip(source.cells, new.cells)) if a != b] == [10, 11]
    assert new.wall_layer_counts == source.wall_layer_counts
    np.testing.assert_array_equal(mapped[:source.n_cells], q)
    np.testing.assert_allclose(new.volume @ mapped, source.volume @ q, atol=1e-13)
    for i in (10, 11):
        children = mapped[:, 0] == q[i, 0]
        np.testing.assert_allclose(new.volume[children] @ mapped[children], source.volume[i] * q[i])
    assert report["quality_min"] >= .5 and report["min_angle"] >= 18
    assert report["volume_ratio_max"] <= 5 and report["nonortho_max"] <= 60
    with pytest.raises(ValueError, match="уже выполнено"):
        refine_outer(new, mapped, np.ones(new.n_cells, bool), chord=10.)
    # Changing a derived polar must not change the source geometry, state or recipe.
    new.mesh_opts["layer_count"] = 2
    new.nodes[0, 0] = 123.
    new.cells[0][0] = 55
    mapped[0] = -1.
    assert source.mesh_opts == old.mesh_opts and source.cells == old.cells
    assert not hasattr(source, "local_refinement")
    np.testing.assert_array_equal(source.nodes, old.nodes)
    np.testing.assert_array_equal(q, old_q)


def test_scored_selection_respects_the_budget_and_preserves_layer_fans():
    source = hybrid(fan=True)
    mask = eligible_outer(source, 10.)
    assert not mask[:7].any() and not mask[source.wall_dist > 2.].any()
    assert mask.sum() == 12
    scores = np.zeros(source.n_cells)
    scores[17] = 100.
    new, _, info = refine_outer(source, state(source), np.ones_like(mask), scores=scores, chord=10.)
    assert info["selected"] == 12
    assert 0 < info["added"] <= .1 * source.n_cells
    assert source.cells[17] != new.cells[17]
    assert new.cells[:7] == source.cells[:7]
    assert new.cells[19:source.n_cells] == source.cells[19:]


@pytest.mark.parametrize("mode", ["gmsh", "all_quad", "ogrid", "icem", "structured"])
def test_other_generators_are_not_supported(mode):
    source = hybrid()
    if mode == "gmsh":
        source.generator = "слой gmsh с веером у кромки (С-блок не построился)"
    else:
        setattr(source, mode, True)
    with pytest.raises(ValueError, match="гибридного"):
        eligible_outer(source, 10.)


@pytest.mark.parametrize("nv,index,bad", [(5, 0, -1.), (5, 3, 0.), (5, 4, np.nan),
                                          (6, 5, 1000.), (7, 6, -1000.)])
def test_invalid_source_field_is_not_clipped(nv, index, bad):
    m = hybrid()
    q = state(m, nv)
    q[0, index] = bad
    with pytest.raises(ValueError, match="плотность|давление|турбулентности"):
        refine_outer(m, q, eligible_outer(m, 10.), chord=10.)


def test_mask_state_and_budget_rejections():
    m = hybrid()
    q = state(m)
    mask = eligible_outer(m, 10.)
    with pytest.raises(ValueError, match="Размер поля"):
        refine_outer(m, q[:-1], mask, chord=10.)
    with pytest.raises(ValueError, match="маска"):
        refine_outer(m, q, mask[:-1], chord=10.)
    with pytest.raises(ValueError, match="приоритет|Приоритет"):
        refine_outer(m, q, mask, chord=10., scores=np.full(m.n_cells, np.inf))
    with pytest.raises(ValueError, match="нет внешних треугольников"):
        refine_outer(m, q, ~mask, chord=10.)


def test_precheck_needs_a_safe_partner_but_only_one_residual_mark():
    m = hybrid(fan=True)
    mask = eligible_outer(m, 10.)
    before = mask.copy()
    ok = splittable_outer(m, mask)
    np.testing.assert_array_equal(mask, before)
    assert ok.dtype == bool and ok[10] and not ok[~mask].any()
    single = np.zeros_like(mask)
    single[10] = True
    assert not splittable_outer(m, single).any()
    _, _, report = refine_outer(m, state(m), ok & single, chord=10.)
    assert report["refined"] == 1 and report["added"] == 2


def test_precheck_rejects_excessive_nonorthogonality_after_split():
    # The wall quad and triangle centres are 58.6° from the face normal.
    # After the diagonal is bisected the new child would reach 60.95°.
    m = hybrid(wall_shift=-2.4)
    pair = np.zeros(m.n_cells, bool)
    pair[10:12] = True
    assert 58 < cell_quality(m)["nonortho"][10] < 60
    assert not splittable_outer(m, pair).any()
    assert splittable_outer(hybrid(), pair)[10:12].all()


def test_unsafe_child_at_quad_interface_is_rejected():
    # The initial ratio 4 across the interface would become 8 on bisection.
    m = hybrid(layer_height=2.)
    mask = np.zeros(m.n_cells, bool)
    mask[10] = True
    assert quality(m)["vol_ratio_max"] == 4.
    assert not splittable_outer(m, eligible_outer(m, 15.))[10]
    with pytest.raises(ValueError, match="перепад площадей"):
        refine_outer(m, state(m), mask, chord=15.)
    assert quality(m)["vol_ratio_max"] == 4.


def test_degenerate_candidate_shape_is_rejected():
    m = hybrid(width=12.)
    assert not splittable_outer(m, eligible_outer(m, 10.)).any()
    with pytest.raises(ValueError, match="Quality"):
        refine_outer(m, state(m), eligible_outer(m, 10.), chord=10.)


def test_actual_hybrid_cblock_preserves_every_wall_cell():
    pytest.importorskip("gmsh")
    from aero2d.geometry import naca4
    from aero2d.rans import mesh_for
    from aero2d.rans_mesh import MeshOptions

    options = MeshOptions(far_radius=6., far_size=2., near_size=.018, growth=.45,
                          wake_refine=False, layer_count=12)
    m = mesh_for([naca4("0012", 40)], 0., 1e6, opts=options)
    mask = splittable_outer(m, eligible_outer(m, 1.))
    mask &= m.centroid[:, 0] > .7
    mask &= m.centroid[:, 1] > 0.
    q = state(m, 6)
    new, mapped, info = refine_outer(m, q, mask, chord=1.)
    assert 0 < info["added"] <= .1 * m.n_cells
    assert boundary(new) == boundary(m)
    assert quality(m)["quads"] == quality(new)["quads"]
    assert all(c == new.cells[i] for i, c in enumerate(m.cells) if len(c) == 4)
    changed = np.array([i for i, c in enumerate(m.cells) if c != new.cells[i]])
    assert np.all(eligible_outer(m, 1.)[changed])
    assert mask[changed].sum() == info["refined"]
    assert quality(new)["vol_ratio_max"] <= max(5., quality(m)["vol_ratio_max"])
    changed = np.r_[changed, np.arange(m.n_cells, new.n_cells)]
    quality_data = cell_quality(new)
    assert np.min(quality_data["quality"][changed]) >= .5
    assert np.max(quality_data["nonortho"][changed]) <= 60.
    np.testing.assert_allclose(new.volume @ mapped, m.volume @ q, rtol=2e-13)
