from types import SimpleNamespace

import numpy as np
import pytest

from aero2d.rans import GAM, RansSolver, integrate_hinge_loads


def test_hinge_loads_clip_partly_moving_faces_and_respect_body():
    segments = np.array([
        [[0., 3.], [3., 3.]],
        [[-2., 3.], [0., 3.]],
        [[2., 3.], [4., 3.]],
    ])
    force_over_q = np.array([[0., 6.], [0., 2.], [1., 0.]])
    bodies = np.array([0, 0, 1])
    moving = dict(body=0, axis=(1., 2.), chord=2., direction=(1., 0.))
    separate = dict(body=1, axis=(1., 2.), chord=2., direction=None)
    for edges in (segments, segments[:, ::-1]):
        assert integrate_hinge_loads([moving, separate], edges, bodies, force_over_q) == pytest.approx([-1., .25])


def test_closed_hinge_wall_has_known_moment_independent_of_pressure_offset_and_units():
    vertices = np.array([[1., -1.], [5., -1.], [5., 1.], [1., 1.]])
    segments = np.stack((vertices, np.roll(vertices, -1, axis=0)), axis=1)
    dx, dy = (segments[:, 1] - segments[:, 0]).T
    inward_normal_times_length = np.column_stack((-dy, dx))
    # Cp = 0.5*y gives F_y/q = -4 over this closed wall, through its centroid x = 3.
    cp = .5 * segments.mean(axis=1)[:, 1]
    force_over_q = cp[:, None] * inward_normal_times_length
    specs = [dict(body=0, axis=(1., 0.), chord=2., direction=None),
             dict(body=0, axis=(4., -2.), chord=2., direction=None),
             dict(body=0, axis=(1., 0.), chord=4., direction=None)]
    bodies = np.zeros(len(segments), dtype=int)
    expected = [2., -1., .5]
    assert integrate_hinge_loads(specs, segments, bodies, force_over_q) == pytest.approx(expected)

    # A constant offset in pressure cannot change the moment about any axis of a closed wall.
    shifted_pressure_forces = force_over_q + 11. * inward_normal_times_length
    assert integrate_hinge_loads(specs, segments, bodies, shifted_pressure_forces) == pytest.approx(expected)

    scale, translation = 1000., np.array([750., -1200.])
    scaled_specs = [dict(spec, axis=scale * np.asarray(spec["axis"]) + translation,
                         chord=scale * spec["chord"]) for spec in specs]
    assert integrate_hinge_loads(scaled_specs, scale * segments + translation, bodies,
                                 scale * force_over_q) == pytest.approx(expected)


def test_hinge_clipping_follows_deflected_control_direction():
    angle = np.radians(30.)
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    axis = np.array([4., -2.])
    segments = np.array([[[-1., 1.], [3., 1.]]]) @ rotation.T + axis
    forces = np.array([[4., 8.]]) @ rotation.T
    spec = dict(body=0, axis=axis, chord=2., direction=rotation[:, 0])
    # The moving part is 3/4 of the face; its centroid in control coordinates is (1.5, 1).
    assert integrate_hinge_loads([spec], segments, np.array([0]), forces) == pytest.approx([-1.5])


def test_rans_reports_pressure_and_wall_shear_about_hinge():
    solver = RansSolver.__new__(RansSolver)
    solver.jnp = np
    solver.prim = lambda state: state
    solver._fns = lambda: {"grad": lambda w: np.zeros((len(w), 4, 2))}
    solver.cw = solver.body_w = np.array([0, 1])
    solver.n_w = np.array([[1., 0.], [0., 1.]])
    solver.A_w = np.array([2., 2.])
    solver.dn_w = np.ones(2)
    solver.r_w = np.zeros((2, 2))
    solver.fc_w = np.array([[2., 1.], [2., 0.]])
    solver.m = SimpleNamespace(
        nodes=np.array([[2., 0.], [2., 2.], [1., 0.], [3., 0.]]),
        face_nodes=np.array([[0, 1], [2, 3]]), face_tag=np.ones(2, dtype=int),
    )
    solver.mach = .5
    solver.mu_inf = .125
    solver.chord = 1.
    solver.xref = (.25, 0.)
    solver.hinges = [dict(body=b, axis=(0., 0.), chord=2., direction=None) for b in (0, 1)]
    state = np.array([[1., 0., 2., 1. / GAM], [1., 0., 0., 1. / GAM + .25]])

    ordinary = solver.forces(state, alpha=0.)
    reported = solver.forces(state, alpha=0., include_hinges=True)

    assert "hinge_moments" not in ordinary
    assert reported["hinge_moments"] == pytest.approx([-2., -2.])
    for key in ("cl", "cd", "cdp", "cdf", "cm"):
        assert reported[key] == ordinary[key]
