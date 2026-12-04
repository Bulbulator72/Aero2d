from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest

from aero2d import icem_cgrid_separator, icem_ogrid_exterior as exterior
from aero2d.gui import App
from aero2d.icem_ogrid_layers import _layers
from aero2d.multi import load_multi


def test_real_gap13_distinguishes_common_count_from_incompatible_positions():
    path = Path(__file__).resolve().parents[1] / 'examples' / 'nlr7301_gap13.dat'
    elements = load_multi(path)
    layers = _layers(elements, 1., 1e6, 1., 1.2, .006, .01, 1.2, .008, None)
    with pytest.raises(exterior.CompactLayoutError) as rejected:
        exterior.build_compact_exterior(elements, layers, chord=1., far_radius=50., far_size=8.,
                                        growth=.25, cell_limit=400_000, allow_curved_separator=True)

    message = str(rejected.value)
    summary, marker, report = message.partition(exterior.SLOT_DIAGNOSTICS_MARKER)
    assert marker and 'Не удалось согласовать сетки' in summary
    counts = [int(value) for value in re.findall(r'Пар с одинаковым числом интервалов проверено — (\d+)', report)]
    incompatible = [int(value) for value in re.findall(r'диапазоны положений общих узлов не пересекаются — (\d+)', report)]
    assert len(counts) == 2 and min(counts) > 0
    assert incompatible == counts
    assert 'ограничения шага узлов несовместимы' not in report


def test_curved_failure_aggregates_standard_and_adaptive_counts(monkeypatch):
    separator = SimpleNamespace(flatten=lambda points: points)
    monkeypatch.setattr(icem_cgrid_separator, 'separator_candidates', lambda *args: iter([separator]*6))

    def reject(*args, stats, **kwargs):
        stats.update(layouts=12, no_paths=9, no_count=3)
        raise exterior.CompactLayoutError('стык не согласован')

    monkeypatch.setattr(exterior, '_mapped_nearfield', reject)
    ring = np.zeros((4, 2))
    with pytest.raises(exterior.CompactLayoutError) as failure:
        exterior._curved_nearfield((ring, ring), np.array([0., 1.]), dict(chord=1.), diagnose=True)

    message = str(failure.value)
    assert 'Обычный подбор\nРаскладок проверено — 72' in message
    assert 'Подбор общих узлов\nРаскладок проверено — 48' in message
    assert 'разное число интервалов на стыке — 12' in message


def test_preview_sends_diagnostic_to_copyable_dialog():
    sent = []
    app = SimpleNamespace(worker=None, _clear_mesh_preview=lambda _: None,
                          status=SimpleNamespace(set=lambda _: None), show_error=lambda *args: sent.append(args))
    App._show_mesh_preview_error(app, 'Не удалось собрать стык.' + exterior.SLOT_DIAGNOSTICS_MARKER + 'Подробности')
    assert sent == [('Сетка', 'Не удалось собрать стык.', 'Диагностика стыка C-grid\nПодробности')]
