"""Physical inlet must survive saved sessions, resume, and polar reuse."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
from aero2d import core
from aero2d.gui import App

TARGET = dict(turb_model='sst', sst_prod='S', sst_tu_percent=5.,
              sst_viscosity_ratio=.05, sst_sustaining=False)


def polar(options=None, alpha=0.):
    return core.Polar('test', 'rans', .15, np.array([alpha]), np.array([1.]), np.array([.02]),
        np.array([0.]), np.array([False]), cp_x=[np.array([0., 1.])], cp=[np.array([1., 0.])],
        re=1e6, cdf=np.array([.01]), field_ctx=dict(method='rans', turb_model='sst', sst_prod='S',
        alpha=np.array([alpha]), states=[np.ones((2, 6))], history=[None], solver_opts=copy.deepcopy(options or {})))


def test_signature_recognizes_old_sessions_and_all_new_physical_controls():
    assert core.sst_inlet_signature({}) == core.sst_inlet_signature(dict(solver_opts={}))
    for key, value in [('sst_tu_percent', 6.), ('sst_viscosity_ratio', 5.), ('sst_sustaining', True)]:
        changed = dict(TARGET, **{key: value})
        assert core.sst_inlet_signature(changed) != core.sst_inlet_signature(TARGET)
    assert core.sst_inlet_signature({}) != core.sst_inlet_signature(dict(sst_k_inf_rel=2e-6))


def test_resume_retains_selected_inlet_and_production_allows_numerical_overrides():
    ctx = polar(TARGET).field_ctx
    before = copy.deepcopy(ctx['solver_opts'])
    options = core.sst_resume_options(ctx, dict(sst_tu_percent=10., sst_viscosity_ratio=10.,
                  sst_sustaining=True, turb_model='sa', sst_prod='V', cfl_limit=42.))
    for k, v in TARGET.items():
        assert options[k] == v
    assert options['cfl_limit'] == 42.
    options['sst_tu_percent'] = 100.
    assert ctx['solver_opts'] == before


def test_old_sst_resume_uses_accepted_defaults_despite_new_gui_inlet():
    ctx = dict(turb_model='sst', sst_prod='V')
    result = core.sst_resume_options(ctx, TARGET)
    assert result['turb_model'] == 'sst' and result['sst_prod'] == 'V'
    assert result['sst_tu_percent'] is result['sst_viscosity_ratio'] is None
    assert result['sst_sustaining'] is True


def test_session_roundtrip_retains_inlet_and_resolved_metadata(tmp_path):
    p = polar(TARGET)
    p.field_ctx['sst_inlet'] = core.sst_inlet_description(TARGET, p.re)
    path = str(tmp_path / 'test.a2d')
    core.save_session([p], path)
    q = core.load_session(path)[0]
    assert q.field_ctx['solver_opts'] == TARGET
    assert q.field_ctx['sst_inlet']['omega_relative'] == pytest.approx(75000.)
    assert q.field_ctx['sst_inlet']['production'] == 'S'
    assert core.sst_inlet_signature(q.field_ctx) == core.sst_inlet_signature(TARGET)


def test_merging_different_inlets_rejected_before_touching_states():
    with pytest.raises(ValueError, match='турбулентности SST'):
        core.merge_polars(polar(TARGET), polar(dict(TARGET, sst_viscosity_ratio=5.), 1.))


class Var:
    def __init__(self, value): self.value = value
    def get(self): return self.value


def fake_app(enabled=True, tu='5', ratio='0,05', model='sst'):
    label = next(k for k, v in App.TURB_MODELS.items() if v == model)
    return SimpleNamespace(sst_custom_inlet=Var(enabled), sst_tu_text=Var(tu),
        sst_ratio_text=Var(ratio), sst_sustaining=Var(False), method=Var('rans'),
        turb_model=Var(label), TURB_MODELS=App.TURB_MODELS)


def test_gui_inlet_accepts_five_percent_and_comma_decimal():
    result = App._sst_inlet_values(fake_app())
    assert result == {k: v for k, v in TARGET.items() if k.startswith('sst_') and k != 'sst_prod'}
    assert App._uses_transition_inputs(fake_app()) is False
    assert App._uses_transition_inputs(fake_app(model='sst-vtr')) is True


def test_gui_unchecked_preserves_baseline_even_with_unparsed_text():
    result = App._sst_inlet_values(fake_app(enabled=False, tu='bad', ratio='bad'))
    assert result == dict(sst_tu_percent=None, sst_viscosity_ratio=None, sst_sustaining=True)


@pytest.mark.parametrize('tu,ratio', [('nan','.05'), ('5','0'), ('-1','1'), ('5','bad')])
def test_gui_rejects_invalid_input(tu, ratio):
    with pytest.raises(ValueError):
        App._sst_inlet_values(fake_app(tu=tu, ratio=ratio))


def test_continue_uses_saved_physics_at_solver_call(monkeypatch):
    p = polar(TARGET)
    p.field_ctx.update(elements=[], mesh=object(), chord=1.)
    called = {}

    def run(*args, **kwargs):
        called.update(kwargs['solver_opts'])
        q = polar(kwargs['solver_opts'])
        q.field_ctx['sst_inlet'] = core.sst_inlet_description(kwargs['solver_opts'], 1e6)
        return q

    monkeypatch.setattr(core, 'run_rans', run)
    q = core.continue_rans(p, solver_opts=dict(sst_tu_percent=10., sst_viscosity_ratio=10., cfl_limit=42.))
    assert called['sst_tu_percent'] == 5. and called['sst_viscosity_ratio'] == .05
    assert called['sst_sustaining'] is False and called['cfl_limit'] == 42.
    assert q.field_ctx['solver_opts'] == called
    assert p.field_ctx['solver_opts'] == TARGET
