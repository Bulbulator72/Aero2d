"""The publication C-grid is distinct, angle-independent and opt-in."""
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from aero2d import gui
from aero2d.geometry import naca4
from aero2d.rans import coarse_options, mesh_for
from aero2d.rans_mesh import MeshOptions, OGRID_GENERATION, build_mesh, quality_norms
from tests.test_icem_gui import Value, Grid, controls


def capture_backend(monkeypatch):
    calls = []
    module = ModuleType('aero2d.icem_ogrid')
    def build(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace()
    module.build_ogrid_mesh = build
    monkeypatch.setitem(sys.modules, 'aero2d.icem_ogrid', module)
    return calls


def reference_mesh(**changes):
    values = dict(ogrid=True, cgrid_reference=True, ogrid_wake=False,
                  ogrid_generation=OGRID_GENERATION, ogrid_quality_passed=True,
                  icem=True, icem_generation=2)
    values.update(changes)
    return SimpleNamespace(**values)


def test_reference_mode_selection_retains_case_controls_until_chord_preset():
    assert MeshOptions().cgrid_reference is False
    app = controls('cgrid_reference')
    app.cref, app.re, app.mach, app.a0 = Value('auto'), Value('2e6'), Value('.12'), Value('3')
    app.status = Value('')
    opts = app.mesh_opts()
    assert opts.cgrid_reference and opts.ogrid
    assert not opts.icem and not opts.ogrid_wake and not opts.structured and not opts.all_quad
    assert app.cref.get() == 'auto'
    assert opts.yplus == 1. and opts.far_radius == 50.
    app._reference_chord_preset()
    assert app.cref.get() == '1'
    assert (app.re.get(), app.mach.get(), app.a0.get()) == ('2e6', '.12', '3')


@pytest.mark.parametrize('mode,visible', [('cgrid_reference', True), ('ogrid', False), ('ogrid_wake', False), (True, False)])
def test_reference_hint_and_chord_button_are_mode_specific(mode, visible):
    app = controls(mode)
    app._structured_controls, app._structured_division_controls = Grid(), Grid()
    app._reference_controls, app.mesh_show_blocks, app._mesh = Grid(), Value(True), None
    app._sync_structured_controls()
    assert app._reference_controls.visible is visible
    assert app._structured_controls.visible is (mode is not True)


def test_direct_reference_request_routes_to_ogrid_backend_with_one_new_keyword(monkeypatch):
    calls = capture_backend(monkeypatch)
    af = naca4('0012', 20)
    build_mesh([af, af], cgrid_reference=True, chord=1., re=4.28e6)
    assert calls[0][1]['reference_layout'] is True
    assert 'wake_layout' not in calls[0][1]
    build_mesh([af, af], ogrid=True)
    assert 'reference_layout' not in calls[1][1]


@pytest.mark.parametrize('other', ['all_quad', 'structured', 'icem', 'ogrid_wake'])
def test_reference_cannot_silently_mix_with_another_generator(other):
    with pytest.raises(ValueError, match='выберите один генератор'):
        build_mesh([], cgrid_reference=True, **{other: True})


def test_mesh_for_reference_ignores_current_angle_and_preserves_input_elements(monkeypatch):
    calls = capture_backend(monkeypatch)
    monkeypatch.setattr('aero2d.rans.wake_lines', lambda *a, **k: pytest.fail('unused streamline tracing'))
    elements = [naca4('0012', 20), naca4('2412', 20)]
    opts = MeshOptions(cgrid_reference=True)
    mesh_for(elements, 0., 4.28e6, opts=opts)
    mesh_for(elements, 13., 4.28e6, opts=opts)
    assert calls[0][1] == calls[1][1]
    assert calls[0][0][0] is elements
    assert calls[0][1]['reference_layout'] is True
    assert 'alpha' not in calls[0][1]
    auxiliary = coarse_options(elements, opts)
    assert not auxiliary.cgrid_reference and not auxiliary.ogrid and not auxiliary.ogrid_wake
    assert opts.cgrid_reference is True


def test_reference_and_existing_ogrid_meshes_are_never_reused_across_modes():
    opts = controls('cgrid_reference').mesh_opts()
    assert gui.App._same_mesh_mode(reference_mesh(), opts)
    assert not gui.App._same_mesh_mode(reference_mesh(cgrid_reference=False), opts)
    assert not gui.App._same_mesh_mode(reference_mesh(), controls('ogrid').mesh_opts())
    assert not gui.App._same_mesh_mode(reference_mesh(), controls('ogrid_wake').mesh_opts())
    assert not gui.App._same_mesh_mode(reference_mesh(ogrid_quality_passed=False), opts)
    af = naca4('0012', 20)
    signature = gui.App._mesh_signature(af, 4.28e6, 0., opts, chord=1.)
    assert signature == gui.App._mesh_signature(af, 4.28e6, 13., opts, chord=1.)
    assert signature != gui.App._mesh_signature(af, 4.28e6, 0., controls('ogrid').mesh_opts(), chord=1.)
    assert quality_norms(reference_mesh()) == quality_norms(reference_mesh(cgrid_reference=False))
    assert quality_norms(reference_mesh())['det'] == (.6, .6, True)
    assert quality_norms(reference_mesh())['quality'] == (.5, .5, True)


def test_reference_file_geometry_keeps_measured_corners_and_coordinates(monkeypatch):
    app = controls('cgrid_reference')
    app.src, app.mfile, app.method = Value('mfile'), Value('public-file.dat'), Value('rans')
    original = [naca4('0012', 20), naca4('2412', 20)]
    before = [(e.x.copy(), e.y.copy()) for e in original]
    monkeypatch.setattr('aero2d.multi.load_multi', lambda path: original)
    monkeypatch.setattr('aero2d.geometry.repanel', lambda *a, **k: pytest.fail('publication walls were repanelled in GUI'))
    assert app.get_config() is original
    for element, (x, y) in zip(original, before):
        np.testing.assert_array_equal(element.x, x)
        np.testing.assert_array_equal(element.y, y)


def test_guide_notes_do_not_claim_panel_direction_without_applied_metadata():
    mesh = reference_mesh(icem_report=dict(reference_wake_guide=dict(source='geometry'),
                                         reference_wake_columns=[(0, 12), (1, 16)]))
    note = gui.App._reference_mesh_notes(mesh)
    assert 'геометрическая оценка' in note and '12, 16' in note
    assert '10.1' not in note and 'панельная' not in note
    assert 'криволинейный разделитель' not in note
    mesh.icem_report['slot_separator'] = 'curved'
    assert 'В щели построен криволинейный разделитель.' in gui.App._reference_mesh_notes(mesh)
    mesh.icem_report['reference_wake_guide'] = dict(applied=False, alpha=10.1,
                                                  method='coarse inviscid multi-panel streamlines')
    assert 'панельная' not in gui.App._reference_mesh_notes(mesh)
    mesh.icem_report['reference_wake_guide']['applied'] = True
    note = gui.App._reference_mesh_notes(mesh)
    assert 'невязкая панельная оценка' in note and 'фиксированном α = 10.1°' in note


def test_reference_mesh_plot_shows_the_entire_c_h_outer_domain():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from tests.test_structured_refine import rectangle_mesh
    app = controls('cgrid_reference')
    mesh = rectangle_mesh(3, 3)
    mesh.cgrid_reference = mesh.icem = True
    mesh.nodes[:] = mesh.nodes * [8., 4.] - [10., 6.]
    app._mesh, app._mesh_cq = (None, mesh), None
    app.mesh_qm, app.mesh_reg = Value('нет (только сетка)'), Value(app.MESH_FULL_VIEW)
    app._qm_names = {'нет (только сетка)': None}
    app.mesh_fig = Figure()
    app.mesh_canvas = FigureCanvasAgg(app.mesh_fig)
    app.draw_mesh()
    view, = app.mesh_fig.axes
    assert view.get_title() == app.MESH_FULL_VIEW
    assert view.get_aspect() == 1.0
    assert view.get_xlim()[0] < -10. and view.get_xlim()[1] > 14.
    assert view.get_ylim()[0] < -6. and view.get_ylim()[1] > 6.
