"""Upper-surface refinement on a three-element C-block."""
from dataclasses import replace

import numpy as np
import pytest
from matplotlib.path import Path

from aero2d.cblock import _upper_refinement_points
from aero2d.geometry import Airfoil, naca4
from aero2d.rans import coarse_options, mesh_for
from aero2d.rans_mesh import MeshOptions
from tests.test_icem_gui import controls


def three_elements():
    parameters = ((.9, 0., (0., 0.), 65), (.15, -12., (.88, -.055), 32), (.25, -24., (1.005, -.10), 45))
    for chord, angle, shift, points in parameters:
        local = naca4("0012", points)
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        rotation = np.array([[c, s], [-s, c]])
        x, y = (np.column_stack((local.x, local.y)) * chord @ rotation + shift).T
        yield Airfoil(x, y, local.name), (local, chord, rotation, shift)


def patch_cells(points, frame, upper=True):
    profile, chord, rotation, shift = frame
    x, y = ((points - shift) @ rotation.T).T
    x, y = x / chord, y / chord
    nose = int(np.argmin(profile.x))
    if upper:
        wall = np.interp(x, profile.x[:nose + 1][::-1], profile.y[:nose + 1][::-1])
        distance = chord * (y - wall)
    else:
        wall = np.interp(x, profile.x[nose:], profile.y[nose:])
        distance = chord * (wall - y)
    return (0.25 < x) & (x < 0.75) & (0.014 < distance) & (distance < 0.036)


def test_gui_upper_refinement_independent_of_wake_and_excluded_from_coarse_mesh():
    app = controls(True)
    app.mesh_wake.set(False)
    app.mesh_vars["upper_refine_height"].set("0,04")
    app.mesh_vars["upper_refine_size"].set("0,003")
    opts = app.mesh_opts()
    assert not opts.wake_refine
    assert opts.upper_refine_height == .04 and opts.upper_refine_size == .003
    assert coarse_options([naca4("0012")], opts).upper_refine_height == 0.
    app.mesh_gen.set(controls("ogrid").mesh_gen.get())
    assert app.mesh_opts().upper_refine_height == 0.


def test_normal_strips_cover_both_upper_sides_and_stay_outside_the_bodies():
    elements, frames = zip(*three_elements())
    points = _upper_refinement_points(elements, 1., .04, .003)
    for element in elements:
        assert not Path(np.column_stack((element.x, element.y))).contains_points(points).any()
    assert not patch_cells(points, frames[0]).any()
    for frame in frames[1:]:
        assert patch_cells(points, frame).sum() > 40
        assert not patch_cells(points, frame, upper=False).any()


def test_normal_strip_stops_at_a_neighboring_contour():
    lower = Airfoil(np.array([1., 1., 0., 0.]), np.array([-.01, 0., 0., -.01]))
    upper = Airfoil(np.array([.75, .75, .25, .25]), np.array([.03, .04, .04, .03]))
    points = _upper_refinement_points([upper, lower], 1., .10, .005)
    x, y = points.T
    in_gap = (.30 < x) & (x < .70)
    assert in_gap.any()
    assert y[in_gap].max() < .03
    assert (y[x < .20] > .08).any()


def test_upper_refinement_decreases_exterior_cell_size_on_both_flaps():
    pytest.importorskip("gmsh")
    elements, frames = zip(*three_elements())
    options = MeshOptions(ratio=1.15, bl_thickness=.004, near_size=.003, growth=.22,
                          far_radius=20., far_size=5., wake_length=.4, wake_size=.008, wake_alphas=(0., 12.))
    base = mesh_for(elements, 0., 2e6, chord=1., opts=options)
    refined = mesh_for(elements, 0., 2e6, chord=1., opts=replace(options, upper_refine_height=.04))

    def quad_coordinates(mesh):
        return np.array([mesh.nodes[cell] for cell in mesh.cells if len(cell) == 4])

    for mesh in (base, refined):
        assert mesh.generator.startswith("С-блок")
        assert np.all(mesh.volume > 0)
    np.testing.assert_array_equal(quad_coordinates(refined), quad_coordinates(base))
    triangles = [np.array([len(cell) == 3 for cell in mesh.cells]) for mesh in (base, refined)]
    for frame in frames[1:]:
        old_patch, new_patch = (patch_cells(mesh.centroid, frame) & tri
                                for mesh, tri in zip((base, refined), triangles))
        assert old_patch.any() and new_patch.any()
        assert np.median(refined.volume[new_patch]) < 0.81 * np.median(base.volume[old_patch])
