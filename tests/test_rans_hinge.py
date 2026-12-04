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
