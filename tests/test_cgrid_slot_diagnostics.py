from copy import copy
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest

from aero2d import icem_cgrid_envelope, icem_cgrid_separator, icem_ogrid_exterior as exterior, icem_ogrid_layers
from aero2d.gui import App
from aero2d.icem_cgrid_reference import build_reference_layout
from aero2d.icem_ogrid_layers import _layers
from aero2d.icem_ogrid import build_ogrid_mesh
from aero2d.icem_quality import ICEMQualityError
from aero2d.multi import load_multi
from aero2d.rans_mesh import cell_quality


@pytest.fixture(scope='module')
def gap13_compact():
    path = Path(__file__).resolve().parents[1] / 'examples' / 'nlr7301_gap13.dat'
    elements = load_multi(path)
    layers = _layers(elements, 1., 1e6, 1., 1.2, .006, .01, 1.2, .008, None)
    options = dict(chord=1., far_radius=50., far_size=8., growth=.25,
                   cell_limit=400_000, allow_curved_separator=True)
    return elements, layers, options


def test_real_gap13_distinguishes_common_count_from_incompatible_positions(gap13_compact, monkeypatch):
    elements, layers, options = gap13_compact
    monkeypatch.setattr(exterior, '_join_slot_alternatives', lambda *args, **kwargs: iter(()))
    with pytest.raises(exterior.CompactLayoutError) as rejected:
        exterior.build_compact_exterior(elements, layers, **options)

    message = str(rejected.value)
    summary, marker, report = message.partition(exterior.SLOT_DIAGNOSTICS_MARKER)
    assert marker and 'Не удалось согласовать сетки' in summary
    counts = [int(value) for value in re.findall(r'Пар с одинаковым числом интервалов проверено — (\d+)', report)]
    incompatible = [int(value) for value in re.findall(r'диапазоны положений общих узлов не пересекаются — (\d+)', report)]
    assert len(counts) == 2 and min(counts) > 0
    assert incompatible == counts
    assert 'ограничения шага узлов несовместимы' not in report


@pytest.fixture(scope='module')
def gap13_aligned(gap13_compact):
    elements, layers, options = gap13_compact
    return exterior.build_compact_exterior(elements, layers, **options, align_wakes=True)


def test_gap13_builds_conforming_slot_without_moving_wall_layers(gap13_compact, gap13_aligned):
    elements, layers, options = gap13_compact
    mesh = gap13_aligned
    assert mesh.all_quad and 0 < mesh.n_cells <= options['cell_limit']
    assert mesh.icem_report['paired_slot_paths']
    np.testing.assert_array_equal(mesh.nodes[:len(layers[0].nodes)], layers[0].nodes)
    assert cell_quality(mesh)['det'].min() > 0.
    slot_faces = 0
    for link in mesh.structured_interfaces:
        blocks = [mesh.structured_blocks[link[key]] for key in ('block_a', 'block_b')]
        if all(block['kind'] == 'outer' for block in blocks) and {block['body'] for block in blocks} == {0, 1}:
            np.testing.assert_array_equal(link['node_ids_a'], link['node_ids_b'][::-1])
            assert np.all(mesh.face_tag[link['face_ids']] == 0)
            slot_faces += len(link['face_ids'])
    assert 0 < slot_faces == mesh.icem_report['slot_intervals']

    reference = build_reference_layout(mesh, elements, chord=1., size=.008, cell_limit=options['cell_limit'])
    assert reference.n_cells == mesh.n_cells
    assert {block['name'] for block in reference.structured_blocks if block.get('region') == 'wake'} == {
        'Main wake', 'Flap wake'}
    np.testing.assert_array_equal(reference.nodes[:len(layers[0].nodes)], layers[0].nodes)


@pytest.mark.parametrize('seed_folds', [False, True])
def test_failed_rounding_leaves_a_quality_gated_reference_preview(
        gap13_compact, gap13_aligned, seed_folds, monkeypatch):
    elements, layers, _ = gap13_compact
    monkeypatch.setattr(icem_ogrid_layers, '_layers', lambda *args, **kwargs: layers)
    monkeypatch.setattr(exterior, 'build_compact_exterior', lambda *args, **kwargs: copy(gap13_aligned))
    monkeypatch.setattr('aero2d.icem_ogrid_refine.repair_determinant', lambda mesh, *args, **kwargs: mesh)
    original_rounding = icem_cgrid_envelope.round_envelope
    attempts = []

    def round_envelope(mesh, *args, **kwargs):
        attempts.append(mesh)
        if len(attempts) == 1 or seed_folds:
            raise exterior.CompactLayoutError('C-grid: скругление внешней границы складывает один из блоков')
        return original_rounding(mesh, *args, **kwargs)

    monkeypatch.setattr(icem_cgrid_envelope, 'round_envelope', round_envelope)
    with pytest.raises(ICEMQualityError) as rejected:
        build_ogrid_mesh(elements, reference_layout=True)

    assert len(attempts) == 2 and attempts[0] is not attempts[1]
    mesh = rejected.value.mesh
    assert mesh.cgrid_reference and mesh.all_quad and not mesh.ogrid_quality_passed
    assert np.min(mesh.volume) > 0.
    if seed_folds:
        assert rejected.value.report['stage'] == 'reference_envelope'
        np.testing.assert_array_equal(mesh.nodes, gap13_aligned.nodes)
    else:
        assert mesh.icem_report.get('reference_envelope_recovery')
        assert mesh.icem_report['reference_layout']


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
    assert 'Подбор пар раскладок колец\nРаскладок проверено — 72' in message
    assert 'разное число интервалов на стыке — 12' in message


def test_preview_sends_diagnostic_to_copyable_dialog():
    sent = []
    app = SimpleNamespace(worker=None, _clear_mesh_preview=lambda _: None,
                          status=SimpleNamespace(set=lambda _: None), show_error=lambda *args: sent.append(args))
    App._show_mesh_preview_error(app, 'Не удалось собрать стык.' + exterior.SLOT_DIAGNOSTICS_MARKER + 'Подробности')
    assert sent == [('Сетка', 'Не удалось собрать стык.', 'Диагностика стыка C-grid\nПодробности')]
