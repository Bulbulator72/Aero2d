"""Automatic O-layer blocking with a bounded exterior cell budget."""
from math import isfinite, sqrt

from .icem_multi import build_multi_icem


CELL_LIMIT = 400_000


def build_ogrid_mesh(elements, *, chord=1., re=1e6, yplus=1., ratio=1.2,
                     bl_thickness=None, far_radius=50., far_size=8.,
                     surf_ratio=1., wakes=None, wake_size=.01, slot_size=None,
                     verbose=False, growth=.25, wake_block=1., wake_h1_growth=None,
                     wake_layout=False, reference_layout=False, layer_count=0):
    from .icem_ogrid_layers import _layers
    from .icem_ogrid_exterior import build_compact_exterior, CompactLayoutError
    from .icem_ogrid_refine import repair_determinant
    from .icem_ogrid_wake import build_wake_layout
    from .icem_quality import repair_icem_mesh, ICEMQualityError
    from .rans_mesh import ICEM_GENERATION, OGRID_GENERATION, OGRID_DETERMINANT_LIMIT, STRUCTURED_GENERATION

    elements = list(elements)
    if not elements:
        raise ValueError('O-grid: не задан профиль')
    if not all(isfinite(value) and value > 0 for value in (far_radius, far_size, surf_ratio)):
        raise ValueError('O-grid: размер внешней области и шаг сетки должны быть положительными')
    if not isfinite(growth) or growth < 0:
        raise ValueError('O-grid: рост ячеек внешней области должен быть неотрицательным')
    if reference_layout and wake_layout:
        raise ValueError('Сетка: выберите один генератор C-grid или O-grid со следом.')
    if reference_layout and len(elements) != 2:
        raise ValueError('C-grid по статье: нужны основной профиль и отдельный закрылок.')
    if reference_layout and layer_count:
        raise ValueError('C-grid по статье: число пристеночных рядов подбирается автоматически.')
    first_height = None
    layer_re, layer_yplus = re, yplus
    if reference_layout:
        from .icem_cgrid_reference import orient_reference_elements

        physical_elements = elements
        elements, reflected = orient_reference_elements(elements)
        far_radius = 50.
        if not isfinite(re) or re <= 0 or not isfinite(yplus) or yplus <= 0:
            raise ValueError('C-grid: число Рейнольдса и y⁺ должны быть положительными.')
        requested_height = yplus*chord/(re*sqrt(.013*re**(-1./7.)))
        seed_height = chord/(1e6*sqrt(.013*(1e6)**(-1./7.)))
        if requested_height < .5*seed_height:
            # Resolve a very small wall height inside the existing collar.
            layer_re, layer_yplus = 1e6, 1.
            first_height = requested_height
    if wake_layout and len(elements) != 2:
        raise ValueError('O-grid со следом рассчитан на основной профиль и отдельный закрылок.')
    if (wake_layout or reference_layout) and (not isfinite(wake_block) or wake_block < 0 or not isfinite(wake_size) or wake_size <= 0):
        raise ValueError('Сетка: размер ячеек следа должен быть положительным, длина неотрицательной.')
    thickness = .006*chord if bl_thickness is None else bl_thickness
    surface_size = (.01*chord if slot_size is None else slot_size)*surf_ratio
    layer_data = _layers(elements, chord, layer_re, layer_yplus, ratio, thickness, surface_size,
                         wake_block, wake_size, wake_h1_growth, cell_limit=CELL_LIMIT,
                         layer_count=layer_count)
    mesh = None
    layout_error = None
    separator_options = dict(allow_curved_separator=True, align_wakes=True) if reference_layout else {}
    if len(elements) == 2:
        try:
            mesh = build_compact_exterior(elements, layer_data, chord=chord,
                far_radius=far_radius, far_size=far_size, growth=growth, cell_limit=CELL_LIMIT,
                **separator_options)
        except CompactLayoutError as error:
            if wake_layout or reference_layout:
                raise
            layout_error = str(error)
    compact = mesh is not None
    if not compact:
        mesh = build_multi_icem(
            elements, chord=chord, re=re, yplus=yplus, ratio=ratio,
            bl_thickness=bl_thickness, far_radius=far_radius, far_size=far_size,
            surf_ratio=surf_ratio, slot_size=slot_size, verbose=verbose, growth=growth,
            wake_size=wake_size, wake_block=wake_block, wake_h1_growth=wake_h1_growth,
            cell_limit=CELL_LIMIT, _layer_cache=layer_data, arc_nodes=32)
    if reference_layout and mesh.icem_report.get('adaptive_slot_spacing'):
        from .icem_cgrid_reference import _reference_blocks, restore_reference_orientation

        try:
            _reference_blocks(mesh, elements, chord, wake_size)
        except CompactLayoutError as error:
            if reflected:
                mesh = restore_reference_orientation(mesh, physical_elements, cell_limit=CELL_LIMIT)
            mesh.ogrid = mesh.icem = True
            mesh.ogrid_quality_passed = False
            mesh.ogrid_generation = OGRID_GENERATION
            mesh.icem_generation = ICEM_GENERATION
            mesh.generator = 'C-grid, предварительный каркас'
            mesh.icem_topology = 'Стык в щели собран. Для полос следа требуется другой каркас'
            message = f'{error} Показан предварительный каркас. Расчёт отключён.'
            rejection = ICEMQualityError(message, dict(passed=False, stage='wake_topology'))
            rejection.mesh = mesh
            raise rejection from error
    if first_height is not None:
        from copy import copy
        coarse_seed = copy(mesh)  # Coordinate repair replaces arrays; keep the original node positions.
    mesh = repair_determinant(mesh, elements, target=OGRID_DETERMINANT_LIMIT, cell_limit=CELL_LIMIT,
                              preserve_wall_rows=bool(layer_count))
    if reference_layout:
        from .icem_cgrid_reference import (REFERENCE_ALPHA, build_reference_layout,
                                           prepare_reference_envelope, restore_reference_orientation)
        if first_height is not None:
            from .icem_cgrid_wall_refine import warm_refine_wall_rows
            from .icem_ogrid_refine import refine_determinant

            refined_layers = _layers(elements, chord, layer_re, layer_yplus, ratio, thickness,
                                     surface_size, wake_block, wake_size, wake_h1_growth,
                                     cell_limit=CELL_LIMIT, first_height=first_height)
            expanded = build_compact_exterior(elements, refined_layers, chord=chord,
                far_radius=far_radius, far_size=far_size, growth=growth, cell_limit=CELL_LIMIT,
                **separator_options)
            mesh = warm_refine_wall_rows(coarse_seed, mesh, expanded, elements,
                                         chord=chord, first_height=first_height,
                                         raw_coarse=layer_data[-1], raw_expanded=refined_layers[-1])
            refined = refine_determinant(mesh, elements, target=OGRID_DETERMINANT_LIMIT+.0005,
                                         cell_limit=CELL_LIMIT)
            if refined is not None:
                mesh = refined
        wake_alpha = -REFERENCE_ALPHA if reflected else REFERENCE_ALPHA
        prepare_reference_envelope(mesh, elements, chord=chord, size=wake_size, length=wake_block,
                                   wake_alpha=wake_alpha)
        mesh = build_reference_layout(mesh, elements, chord=chord, size=wake_size, cell_limit=CELL_LIMIT)
        if reflected:
            elements = physical_elements
            mesh = restore_reference_orientation(mesh, elements, cell_limit=CELL_LIMIT)
        mesh.icem_report['reference_normal_step'] = mesh.structured_requested_h0/chord
    if wake_layout:
        try:
            repair_icem_mesh(mesh, elements, preoptimized=True, determinant_floor=OGRID_DETERMINANT_LIMIT)
        except ICEMQualityError:
            pass  # Show the rejected base mesh through the existing preview path.
        else:
            mesh = build_wake_layout(mesh, elements, chord=chord, length=wake_block,
                size=wake_size, far_size=far_size, cell_limit=CELL_LIMIT)
    mesh.icem_report.update(compact_layout=compact, compact_layout_reason=layout_error)
    if not reference_layout:
        mesh.icem_report['wake_resolution'] = 'downstream strip' if mesh.icem_report.get('wake') else 'external grid only'
    mesh.ogrid = True
    mesh.ogrid_wake = wake_layout
    mesh.cgrid_reference = reference_layout
    mesh.ogrid_generation = OGRID_GENERATION
    mesh.ogrid_quality_passed = False
    mesh.icem = True
    mesh.icem_generation = ICEM_GENERATION
    mesh.structured_generation = STRUCTURED_GENERATION
    mesh.quality_singular_points = []
    mesh.generator = 'O-grid blocking, предел 400 000 ячеек (опытный)'
    mesh.icem_topology = ('Компактный каркас из двух колец и сопряжённых переходов'
                          if compact else 'O-блоки и автоматический наружный каркас')
    if wake_layout:
        mesh.generator = 'O-grid со следом, предел 400 000 ячеек (опытный)'
        mesh.icem_topology = 'Два O-кольца, два перехода у щели и общая дальняя область'
    if reference_layout:
        mesh.generator = 'C-grid по статье, предел 400 000 ячеек (опытный)'
        mesh.icem_topology = 'Два пристеночных кольца, два блока следа и внешняя область C/H'
    if layer_count:
        mesh.wall_layer_counts = tuple(int(source['layers']) for source in layer_data[-1])
    try:
        repair_icem_mesh(mesh, elements, preoptimized=True, determinant_floor=OGRID_DETERMINANT_LIMIT)
    except ICEMQualityError as error:
        error.mesh = mesh
        raise
    mesh.ogrid_quality_passed = True
    return mesh
