from types import SimpleNamespace

import numpy as np
import pytest

from aero2d import multi
from aero2d.gui import App


def test_imported_hinge_axes_use_file_units_and_follow_own_file(monkeypatch):
    elements = [object(), object()]
    monkeypatch.setattr(multi, 'load_multi', lambda path: elements)
    hinge = App._file_hinge(1, 'Элемент 2', ['0,92', '-0,03', '0,21'])
    app = SimpleNamespace(src=SimpleNamespace(get=lambda: 'mfile'),
                          mfile=SimpleNamespace(get=lambda: 'foil.dat'),
                          method=SimpleNamespace(get=lambda: 'rans'),
                          mesh_gen=SimpleNamespace(get=lambda: 'C-grid по статье (NLR 7301)'),
                          MESH_GENERATORS=App.MESH_GENERATORS,
                          _control={'previous_geometry': True}, _file_hinges={'foil.dat': (hinge,)})

    assert App.get_config(app) is elements
    assert app._control is None
    assert app._hinges == (dict(body=1, name='Элемент 2', axis=(.92, -.03), chord=.21, direction=None),)
    app.mfile.get = lambda: 'other.dat'
    assert App.get_config(app) is elements
    assert app._hinges == ()


@pytest.mark.parametrize('values', [('nan', '0', '1'), ('0', 'inf', '1'), ('0', '0', '0'), ('', '0', '1')])
def test_imported_hinge_requires_finite_coordinates_and_positive_chord(values):
    with pytest.raises(ValueError, match='Элемент 2'):
        App._file_hinge(1, 'Элемент 2', values)


def test_hinge_series_prefers_named_curves_and_reads_legacy_result():
    ch = np.array([.05, .04])
    modern = (dict(name='Закрылок', ch=ch), dict(name='Предкрылок', ch=-ch))
    assert App._hinge_series(SimpleNamespace(ch=ch, hinge_moments=modern)) is modern
    legacy = App._hinge_series(SimpleNamespace(ch=ch))
    assert len(legacy) == 1 and legacy[0]['name'] == 'Руль' and legacy[0]['ch'] is ch


def test_moment_selectors_keep_results_with_identical_names():
    first = SimpleNamespace(label='Один профиль', ch=np.array([.1]))
    second = SimpleNamespace(label='Один профиль', ch=np.array([.2]))
    choices = App._polar_choices([first, second])
    assert list(choices) == ['Один профиль', '[2] Один профиль']
    assert tuple(map(id, choices.values())) == (id(first), id(second))
