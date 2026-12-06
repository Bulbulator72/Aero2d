import csv

import numpy as np
import pytest

from aero2d import core, rans
from aero2d.geometry import Airfoil
from tests.test_structured_refine import rectangle_mesh


def hinge(axis=(2.1, 1.4)):
    return dict(name='Закрылок', body=1, axis=axis, chord=0.8, direction=None)


@pytest.mark.parametrize('model', ['sa', 'sa-rc', 'sa-aft', 'sst'])
def test_recompute_hinges_from_session_without_solving(model, tmp_path, monkeypatch):
    mesh = rectangle_mesh(5, 3, holes={(1, 1): 0, (3, 1): 1})
    elements = [Airfoil(np.array([x, x + 1, x + 1, x, x]), np.array([1., 1., 2., 2., 1.]), name)
                for x, name in [(1., 'Профиль'), (3., 'Закрылок')]]
    chord, mach, re = 3.0, 0.2, 1e5
    solver = rans.RansSolver(mesh, mach, re, chord=chord)
    solver.turb_model = model
    solver.hinges = [hinge()]
    primitive = np.tile(solver.freestream(3.), (mesh.n_cells, 1))
    x, y = mesh.centroid.T
    primitive[:, 1] += 0.02 * y
    primitive[:, 3] += 0.01 * (x - 3.) * y
    state = np.asarray(solver.cons(primitive))
    expected = solver.forces(state, 3., include_hinges=True)
    assert abs(expected['hinge_pressure'][0]) > 1e-4
    assert abs(expected['hinge_friction'][0]) > 1e-5

    angles = np.array([3., 6.])
    p = core.Polar('Тест', 'rans', mach, angles, np.array([0.4, np.nan]),
                   np.array([0.02, np.nan]), np.array([-0.01, np.nan]), np.zeros(2, bool),
                   re=re, chord_ref=chord,
                   field_ctx=dict(method='rans', mesh=mesh, states=[state, None], elements=elements,
                                  alpha=angles, history=[None, None], turb_model=model))
    path = str(tmp_path / 'old.a2d')
    core.save_session([p], path)
    old, = core.load_session(path)

    def unexpected(*args, **kwargs):
        pytest.fail('A saved hinge calculation must not rebuild mesh or solve the flow')

    monkeypatch.setattr(rans, 'mesh_for', unexpected)
    monkeypatch.setattr(rans.RansSolver, 'solve', unexpected)
    result = core.recompute_rans_hinges(old, [hinge()])
    series, = result.hinge_moments
    for key, source in [('ch', 'hinge_moments'), ('ch_pressure', 'hinge_pressure'), ('ch_friction', 'hinge_friction')]:
        np.testing.assert_allclose(series[key], [expected[source][0], np.nan], atol=1e-13)
    np.testing.assert_allclose(series['ch'], series['ch_pressure'] + series['ch_friction'])
    np.testing.assert_array_equal(result.cl, old.cl)
    np.testing.assert_array_equal(result.ok, old.ok)
    assert result.field_ctx['states'] is old.field_ctx['states']
    assert result.field_ctx['mesh'] is old.field_ctx['mesh']
    assert core.hinge_signature(result.field_ctx) == core.hinge_signature([hinge()])
    assert old.hinge_moments is None
    assert 'solver_opts' not in old.field_ctx

    filtered = core.take_angles(result, [0])
    combined = core.merge_polars(core.take_angles(old, [1]), filtered)
    path = str(tmp_path / 'new.a2d')
    core.save_session([combined], path)
    restored, = core.load_session(path)
    for key in ('ch', 'ch_pressure', 'ch_friction'):
        np.testing.assert_array_equal(restored.hinge_moments[0][key], series[key])

    csv_path = tmp_path / 'hinges.csv'
    core.save_csv([restored], csv_path)
    with csv_path.open(encoding='utf-8-sig', newline='') as stream:
        header, first, second = csv.reader(stream, delimiter=';')
    for column, key in enumerate(('ch', 'ch_pressure', 'ch_friction'), -3):
        assert header[column].startswith('Ch ')
        assert float(first[column]) == pytest.approx(series[key][0], abs=5.1e-7)
        assert second[column] == ''


def test_recompute_requires_saved_working_flow():
    a = np.array([0.])
    p = core.Polar('Тест', 'rans', .2, a, a, a, a, np.zeros(1, bool))
    with pytest.raises(ValueError, match='рабочей сеткой'):
        core.recompute_rans_hinges(p, [hinge()])
    p.field_ctx = dict(method='rans', mesh=object(), states=[None])
    with pytest.raises(ValueError, match='ни для одного угла'):
        core.recompute_rans_hinges(p, [hinge()])


def test_continue_rans_keeps_recomputed_axes_and_component_arrays(monkeypatch):
    fixture_hinge = hinge()
    a = np.array([0., 2.])
    mesh = object()
    p = core.Polar('Тест', 'rans', .2, a, a, a, a, np.array([True, False]),
                   cp_x=[a, a], cp=[a, a], re=1e6,
                   hinge_moments=(dict(fixture_hinge, ch=np.array([.5, np.nan]),
                                       ch_pressure=np.array([.4, np.nan]), ch_friction=np.array([.1, np.nan])),),
                   field_ctx=dict(method='rans', mesh=mesh, elements=[], chord=1., alpha=a,
                                  solver_opts={'hinges': (fixture_hinge,)}, states=[a, None], history=[None, None]))

    def run(elements, alphas, mach, re, *args, **kwargs):
        assert kwargs['mesh'] is mesh
        assert kwargs['hinges'] == (fixture_hinge,)
        np.testing.assert_array_equal(alphas, [2.])
        values = np.array([.4])
        return core.Polar('Продолжение', 'rans', mach, alphas, values, values, values, np.array([True]),
                          cp_x=[a], cp=[a],
                          hinge_moments=(dict(fixture_hinge, ch=values, ch_pressure=np.array([.35]),
                                              ch_friction=np.array([.05])),),
                          field_ctx=dict(states=[a], history=[None], solver_opts=kwargs['solver_opts']))

    monkeypatch.setattr(core, 'run_rans', run)
    continued = core.continue_rans(p)
    series, = continued.hinge_moments
    np.testing.assert_allclose(series['ch'], [.5, .4])
    np.testing.assert_allclose(series['ch_pressure'], [.4, .35])
    np.testing.assert_allclose(series['ch_friction'], [.1, .05])
