"""Point deletion must preserve every per-angle result and field reconstruction input."""
import copy

import numpy as np
import pytest

from aero2d import core


def populated_polar(method='rans'):
    alpha = np.array([0., 4., 8.])
    ctx = dict(method=method, alpha=alpha.copy(),
               states=[np.full((2, 6), float(k)) for k in range(3)],
               history=[dict(it=[k+1], rn=[float(k+1)], rref=float(k+1)) for k in range(3)],
               solver_opts=dict(turb_model='sst', sst_prod='S', sst_tu_percent=5.,
                                sst_viscosity_ratio=.05, sst_sustaining=False),
               mesh=None, elements=[], re=1e6, mach=.15, chord=1.,
               _tri='old-triangulation', _interp='old-interpolation', _walls='old-walls')
    if method == 'viscous':
        ctx['n_panels'] = [120, 180, 240]
    elif method == 'multi_viscous':
        ctx['n_panels'] = [120, 160, 200]  # Three ELEMENTS, deliberately same length as alpha.
    return core.Polar(
        'example', method, .15, alpha, np.array([.1, .5, .9]),
        np.array([.01, .02, .03]), np.array([-.1, -.2, -.3]),
        np.array([True, False, True]),
        cp_x=[np.array([k, k+.5]) for k in range(3)],
        cp=[np.array([-k, k]) for k in range(3)],
        notes=['original note'], re=1e6, cdf=np.array([.001, .002, .003]),
        xtr_u=np.array([.1, .2, .3]), xtr_l=np.array([.4, .5, .6]),
        bl=[{'upper': k} for k in range(3)],
        cp_inv=[np.array([k+.1]) for k in range(3)],
        field_ctx=ctx, ch=np.array([.01, .02, .03]),
        elem=[[(k, k+.01)] for k in range(3)])


def test_rans_every_per_angle_result_keeps_the_same_selected_indices():
    p = populated_polar()
    idx = [2, 0]
    q = core.take_angles(p, idx)
    for name in core._ANGLE_ARRAYS:
        np.testing.assert_array_equal(getattr(q, name), np.asarray(getattr(p, name))[idx])
    for name in core._ANGLE_LISTS:
        assert len(getattr(q, name)) == 2
        for new_k, old_k in enumerate(idx):
            assert getattr(q, name)[new_k] is getattr(p, name)[old_k]
    np.testing.assert_array_equal(q.field_ctx['alpha'], [8., 0.])
    for name in ('states', 'history'):
        assert q.field_ctx[name][0] is p.field_ctx[name][2]
        assert q.field_ctx[name][1] is p.field_ctx[name][0]
    assert q.field_ctx['solver_opts'] == p.field_ctx['solver_opts']
    assert q.re == p.re and q.mach == p.mach and q.chord_ref == p.chord_ref


def test_selection_does_not_mutate_original_polar_or_original_caches():
    p = populated_polar('viscous')
    before = copy.deepcopy(p)
    q = core.take_angles(p, [0, 2])
    assert q is not p and q.field_ctx is not p.field_ctx
    q.alpha[0] = 999.
    q.notes.append('new note')
    np.testing.assert_array_equal(p.alpha, before.alpha)
    assert p.notes == before.notes
    assert p.field_ctx['n_panels'] == [120, 180, 240]
    for key in ('_tri', '_interp', '_walls'):
        assert key in p.field_ctx and key not in q.field_ctx
    np.testing.assert_array_equal(p.field_ctx['alpha'], before.field_ctx['alpha'])
    assert len(p.field_ctx['states']) == 3


def test_viscous_panel_count_remains_aligned_with_reordered_states():
    p = populated_polar('viscous')
    q = core.take_angles(p, [2, 0])
    assert q.field_ctx['n_panels'] == [240, 120]
    assert q.field_ctx['states'][0][0, 0] == 2.
    assert q.field_ctx['states'][1][0, 0] == 0.
    assert p.field_ctx['n_panels'] == [120, 180, 240]


def test_multi_viscous_panel_counts_describe_elements_and_must_not_be_sliced():
    p = populated_polar('multi_viscous')
    q = core.take_angles(p, [2])
    assert q.field_ctx['n_panels'] == [120, 160, 200]
    assert len(q.field_ctx['states']) == 1
    assert q.field_ctx['states'][0][0, 0] == 2.


def test_legacy_mismatched_viscous_panel_metadata_is_left_untouched():
    p = populated_polar('viscous')
    p.field_ctx['n_panels'] = [160]
    q = core.take_angles(p, [2])
    assert q.field_ctx['n_panels'] == [160]


def test_empty_slice_leaves_no_per_angle_arrays_states_or_histories():
    p = populated_polar('viscous')
    q = core.take_angles(p, [])
    assert all(len(getattr(q, name)) == 0 for name in core._ANGLE_ARRAYS)
    assert all(len(getattr(q, name)) == 0 for name in core._ANGLE_LISTS)
    assert len(q.field_ctx['alpha']) == 0
    assert q.field_ctx['states'] == q.field_ctx['history'] == q.field_ctx['n_panels'] == []
    assert len(p.alpha) == 3


@pytest.mark.parametrize('method', ['rans', 'viscous', 'multi_viscous'])
def test_selected_results_and_renamed_label_survive_session_roundtrip(tmp_path, method):
    p = populated_polar(method)
    q = core.take_angles(p, [2, 0])
    q.label = 'Сетка 168 тысяч — Tu 5%'
    path = str(tmp_path / 'edited.a2d')
    core.save_session([q], path)
    loaded, = core.load_session(path)
    assert loaded.label == q.label
    for key in core._ANGLE_ARRAYS:
        np.testing.assert_array_equal(getattr(loaded, key), getattr(q, key))
    np.testing.assert_array_equal(loaded.field_ctx['alpha'], q.field_ctx['alpha'])
    for new, expected in zip(loaded.field_ctx['states'], q.field_ctx['states']):
        # RANS sessions have always stored float32 snapshots and restore float64.
        desired = expected.astype(np.float32).astype(float) if method == 'rans' else expected
        np.testing.assert_array_equal(new, desired)
    assert loaded.field_ctx['solver_opts'] == q.field_ctx['solver_opts']
    assert loaded.field_ctx['history'] == q.field_ctx['history']
    if method == 'viscous':
        assert loaded.field_ctx['n_panels'] == [240, 120]
    elif method == 'multi_viscous':
        assert loaded.field_ctx['n_panels'] == [120, 160, 200]
