import csv

import numpy as np
import pytest

from aero2d import core
from aero2d.geometry import naca4
from aero2d.multi import MultiPanelSolver, highlift


def spec(name='Руль', body=0, chord=2., axis=(0., 0.)):
    return dict(name=name, body=body, chord=chord, axis=axis, direction=None)


def test_hinge_pressure_and_shear_sign():
    x, y = np.array([0., 2., 2., 0., 0.]), np.array([0., 0., 1., 1., 0.])
    element = dict(x=x, y=y, cp=x)
    assert core._element_hinge(spec(), element) == pytest.approx(-.25)
    element.update(cp=y)
    assert core._element_hinge(spec(), element) == pytest.approx(.5)
    element.update(cp=np.ones_like(x), wall_shear_load=(3., 0., 1.5, 0., 0.))
    assert core._element_hinge(spec(axis=(0., -.5)), element) == pytest.approx(.75)


def test_panel_results_shift_moment_to_each_axis_and_scale_dimensionally():
    elements, hinges = highlift(naca4('2412', 35), flap=dict(type='slotted', chord=.25, deflection=15.,
                                                             gap=.02, overlap=.01), with_hinges=True)
    hinges = (dict(hinges[0], chord=.25),)
    angles = [0., 4.]
    p = core.run_multi(elements, angles, .1, chord=2., hinges=hinges)
    assert len(p.hinge_moments) == 1
    series, = p.hinge_moments
    panel = MultiPanelSolver(elements, chord=2.)
    xh, yh = series['axis']
    xr, yr = panel.xref
    expected = []
    for angle in angles:
        e = panel.solve(angle, .1).elements[series['body']]
        ca, sa = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        fx = 2. * (ca*e['cd'] - sa*e['cl'])
        fy = 2. * (sa*e['cd'] + ca*e['cl'])
        expected.append((4.*e['cm'] + (xh-xr)*fy - (yh-yr)*fx) / series['chord']**2)
    np.testing.assert_allclose(series['ch'], expected, atol=1e-12)
    flow = core.dimensional_forces(p, rho=1.2, v=30., c_m=3., b_m=2.)
    np.testing.assert_allclose(flow['hinge_M'][0]['M'], np.asarray(expected)*540.*2.*(.25*3./2.)**2)


def test_hinge_series_survives_angle_edits_csv_and_session(tmp_path):
    def polar(alphas, values):
        angles = np.array(alphas, float)
        return core.Polar('Тест', 'rans', .1, angles, angles, angles, angles, np.ones(len(angles), bool),
                          hinge_moments=(dict(spec(), ch=np.array(values)),))

    session = core.merge_polars(polar([0, 1], [11., 12.]), polar([1, 2], [22., 23.]))
    chosen = core.take_angles(session, [2, 0])
    np.testing.assert_array_equal(chosen.hinge_moments[0]['ch'], [23., 11.])
    path = str(tmp_path / 'test.a2d')
    core.save_session([chosen], path)
    restored, = core.load_session(path)
    np.testing.assert_array_equal(restored.hinge_moments[0]['ch'], [23., 11.])

    csv_path = tmp_path / 'test.csv'
    core.save_csv([restored], csv_path)
    with csv_path.open(encoding='utf-8-sig', newline='') as stream:
        header, first, second = csv.reader(stream, delimiter=';')
    assert header[-1].startswith('Ch Руль (элемент 1')
    assert [first[-1], second[-1]] == ['23.000000', '11.000000']


@pytest.mark.parametrize('axis,chord', [((np.nan, 0.), .2), ((0., 0.), 0.)])
def test_invalid_imported_axes_are_rejected(axis, chord):
    with pytest.raises(ValueError, match='координаты оси'):
        core._hinge_specs([spec(axis=axis, chord=chord)], 1, whole_element=True)
