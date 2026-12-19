"""Two open C transitions and two wake strips for a main element and flap."""

import numpy as np

from .icem_ogrid_exterior import CompactLayoutError, StraightSeparatorError, _frame
from .icem_ogrid_wake import _assemble, _join_grids, _wake_columns, _wake_coordinates


REFERENCE_HEIGHT = 1.e-6
REFERENCE_ALPHA = 10.1


def orient_reference_elements(elements):
    """Use the same logical slot layout if the flap lies above the main element."""
    from scipy.spatial import QhullError
    from .geometry import Airfoil

    pair = [np.column_stack((element.x, element.y)) for element in elements]
    if any(len(points) < 4 or not np.isfinite(points).all() for points in pair):
        return elements, False
    pair.sort(key=lambda points: points[:, 0].min())
    try:
        try:
            _frame(*pair)
        except StraightSeparatorError:
            _frame(*(points * (1., -1.) for points in pair))
            mirrored = [Airfoil(element.x, -np.asarray(element.y), element.name) for element in elements]
            return mirrored, True
    except (StraightSeparatorError, QhullError):
        pass  # Use the curved-slot path or the regular contour validation.
    return elements, False


def restore_reference_orientation(mesh, elements, *, cell_limit):
    """Restore physical wall coordinates and rebuild right-handed block connectivity."""
    blocks = []
    for original in mesh.structured_blocks:
        block = dict(original, node_ids=original['node_ids'][:, ::-1])
        if block.get('normal_axis') == 1:
            block['normal_sign'] = -block['normal_sign']
        blocks.append(block)
    result = _assemble(mesh, elements, mesh.nodes * (1., -1.), blocks, cell_limit)
    result.icem_report = dict(mesh.icem_report, reflected_slot_layout=True)
    guide = mesh.icem_report.get('reference_wake_guide')
    if guide:
        physical_guide = dict(guide, lanes=[])
        if guide['alpha'] is not None:
            physical_guide['alpha'] = -guide['alpha']
        for lane in guide['lanes']:
            physical_lane = dict(lane)
            if 'trace' in lane:
                physical_lane['trace'] = (np.asarray(lane['trace']) * (1., -1.)).tolist()
            physical_guide['lanes'].append(physical_lane)
        result.icem_report['reference_wake_guide'] = physical_guide
    return result


def _stack_streamwise(*patches):
    if any(not np.array_equal(a[-1], b[0]) for a, b in zip(patches, patches[1:])):
        raise CompactLayoutError('C-grid: не совпали узлы на стыке блоков следа.')
    return np.concatenate([patches[0], *(patch[1:] for patch in patches[1:])])


def _trailing_edge(element):
    wall = np.column_stack((element.x, element.y))
    return wall[np.argmax(wall[:, 0])]


def _reference_blocks(mesh, elements, chord, wake_size):
    layer_count = mesh.icem_report['wall_blocks']
    exterior = mesh.structured_blocks[layer_count:]
    if len(exterior) != 14:
        raise CompactLayoutError('C-grid: для двух элементов требуется компактный каркас.')
    grids = [block['node_ids'][:, ::-1] for block in exterior]
    main, flap = grids[:4], grids[4:8]
    far = grids[10:]
    upper = exterior[8]['node_ids'].T
    lower = exterior[9]
    main_body, flap_body = exterior[0]['body'], exterior[4]['body']
    main_tip, flap_tip = (_trailing_edge(elements[i]) for i in (main_body, flap_body))
    width = max(.018, 2.5*wake_size)*chord
    try:
        ml, mc, mh = _wake_columns(mesh.nodes, main, main_tip, width)
        fl, fc, fh = _wake_columns(mesh.nodes, flap, flap_tip, width)
    except CompactLayoutError as error:
        raise CompactLayoutError('C-grid: задняя кромка одного из элементов не попала на сторону блока следа.') from error
    offset = flap[1].shape[1]-1
    bottom, right, top, left = far

    blocks = list(mesh.structured_blocks[:layer_count])

    def add(name, grid, **properties):
        kind = 'transition' if min(grid.shape) == 2 else 'outer'
        blocks.append(dict(name=name, kind=kind, body=-1, node_ids=grid[:, ::-1], **properties))

    for name, sides, lo, hi in (('Main', main, ml, mh), ('Flap', flap, fl, fh)):
        side = sides[1]
        add(f'{name} C transition', _join_grids([
            side[:, hi:], sides[2], sides[3], sides[0], side[:, :lo+1]]))
    add('Upper passage above main wake', upper[:, mh:])
    add('Upper passage below main wake', upper[:, :ml+1])
    blocks.append(lower)

    main_close = _stack_streamwise(main[1][:, ml:mh+1], upper[:, ml:mh+1])
    flap_close = flap[1][:, fl:fh+1]
    add('Main wake', _stack_streamwise(main_close, right[:, offset+ml:offset+mh+1]),
        region='wake', far_row=len(main_close)-1)
    add('Flap wake', _stack_streamwise(flap_close, right[:, fl:fh+1]),
        region='wake', far_row=len(flap_close)-1)
    add('Exterior C', _join_grids([right[:, offset+mh:], top, left, bottom, right[:, :fl+1]]),
        region='farfield')
    add('Exterior H between wakes', right[:, fh:offset+ml+1], region='farfield')

    lanes = [(main_body, main_tip, offset+ml, offset+mc, offset+mh),
             (flap_body, flap_tip, fl, fc, fh)]
    return blocks, far, lanes


def prepare_reference_envelope(mesh, elements, *, chord, size, length, smooth=True,
                               wake_alpha=REFERENCE_ALPHA):
    """Curve the far boundary before improving the coordinates."""
    from .icem_cgrid_envelope import relax_envelope, round_envelope
    from .icem_cgrid_wakes import guide_wakes
    from .icem_quality import _refresh_geometry, coordinate_metrics

    _, far, lanes = _reference_blocks(mesh, elements, chord, size)
    cells = np.asarray(mesh.cells)
    points = round_envelope(mesh, far, elements, chord)
    rounded = coordinate_metrics(points, cells, mesh.face_nodes, mesh.face_cells)
    if rounded['quality'].min() <= 0 or rounded['det'].min() <= 0:
        raise CompactLayoutError('C-grid: складка при построении округлённой дальней области.')
    # Concentrate streamwise stations and orient the wake near each strip.
    # Reject any shift that breaks the conforming positive seed.
    width = max(.018, 2.5*size)*chord
    right = far[1]
    graded_lengths = []
    for _, tip, lo, center, hi in lanes:
        candidate, reach = _wake_coordinates(points, right, lo, center, hi,
                                              tip, length*chord, width, .25)
        metrics = coordinate_metrics(candidate, cells, mesh.face_nodes, mesh.face_cells)
        accepted = reach > 0 and metrics['quality'].min() > 0 and metrics['det'].min() > 0
        if accepted:
            points = candidate
        graded_lengths.append(float(reach/chord) if accepted else 0.)
    candidate, guide = guide_wakes(points, right, lanes, elements, chord,
                                   length=length, strength=.45, alpha=wake_alpha)
    if guide['applied']:
        metrics = coordinate_metrics(candidate, cells, mesh.face_nodes, mesh.face_cells)
        if metrics['quality'].min() > 0 and metrics['det'].min() > 0:
            points = candidate
        else:
            guide.update(applied=False, accepted_strength=0., fallback='panel guide would create a folded cell')
    if smooth:
        points = relax_envelope(mesh, far, points)
    mesh.icem_report['reference_wake_guide'] = guide
    mesh.icem_report['reference_wake_grading'] = graded_lengths
    _refresh_geometry(mesh, points)
    mesh.structured_seed_fluid_area = float(mesh.volume.sum())


def build_reference_layout(mesh, elements, *, chord, size, cell_limit):
    """Join and split tensor blocks while retaining every finite-volume cell."""
    blocks, _, lanes = _reference_blocks(mesh, elements, chord, size)
    result = _assemble(mesh, elements, mesh.nodes, blocks, cell_limit)
    result.icem_report.update(reference_layout=True, wake_resolution='two downstream strips',
        topology='two open C transitions + two wakes + rounded exterior C/H',
        reference_wake_columns=[(int(body), int(hi-lo)) for body, _, lo, _, hi in lanes])
    return result
