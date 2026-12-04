"""Combine exterior patches and grade a wake strip on a validated O-grid."""

import numpy as np

from ._structured_refine import _key, _stable_mesh, finalize_blocks
from .icem_multi import _corners
from .icem_ogrid_exterior import CompactLayoutError
from .icem_quality import coordinate_metrics
from .rans_mesh import OGRID_DETERMINANT_LIMIT


def _join_grids(patches):
    """Join complete shared sides without allocating duplicate nodes."""
    if any(not np.array_equal(a[:, -1], b[:, 0]) for a, b in zip(patches, patches[1:])):
        raise CompactLayoutError('O-grid: наружные блоки не совпали на стыке.')
    return np.concatenate([*(patch[:, :-1] for patch in patches[:-1]), patches[-1]], axis=1)


def _wake_columns(points, flap, tip, width):
    distance = [float(np.linalg.norm(points[grid[0]]-tip, axis=1).min()) for grid in flap]
    if np.argmin(distance) != 1:
        raise CompactLayoutError('O-grid: задняя кромка закрылка не выходит на сторону блока следа.')
    entry = points[flap[1][-1]]
    center = int(np.argmin(np.linalg.norm(points[flap[1][0]]-tip, axis=1)))
    if not 2 <= center <= len(entry)-3:
        raise CompactLayoutError('O-grid: задняя кромка слишком близко к стыку блока следа.')
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(entry, axis=0), axis=1))]
    low = max(1, min(center-1, int(np.searchsorted(arc, arc[center]-width))))
    high = min(len(entry)-2, max(center+1, int(np.searchsorted(arc, arc[center]+width))))
    return low, center, high


def _wake_coordinates(points, downstream, low, center, high, tip, length, width, strength):
    """Move stations along existing grid lines after the first two far rows."""
    grid = points[downstream]
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(grid[0], axis=0), axis=1))]
    lateral = np.maximum(distance[low]-distance, distance-distance[high])
    blend = np.clip(1-np.maximum(lateral, 0.)/(3*width), 0., 1.)
    blend[0] = blend[-1] = 0.
    blend = blend**2*(3-2*blend)
    output = points.copy()
    start = 2
    reach = length-np.linalg.norm(grid[start, center]-tip)
    if reach <= 0:
        return output, 0.
    for j in np.flatnonzero(blend):
        line = grid[start:, j]
        s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        target = s-strength*blend[j]*reach*(-np.expm1(-s/reach))*(1-s/s[-1])**2
        ids = downstream[start+1:-1, j]
        for axis in (0, 1):
            output[ids, axis] = np.interp(target[1:-1], s, line[:, axis])
    return output, float(reach)


def _passes(values):
    return (float(values['det'].min()) >= OGRID_DETERMINANT_LIMIT
            and float(values['quality'].min()) >= .5
            and float(values['volume_change'].max()) <= 5.
            and float(values['nonorthogonality'].max()) <= 60.)


def _exterior_blocks(mesh, main, flap, caps, far, lane=None):
    blocks = list(mesh.structured_blocks[:mesh.icem_report['wall_blocks']])

    def add(name, grid, **properties):
        blocks.append(dict(name=name, kind='outer', body=-1, node_ids=grid[:, ::-1], **properties))

    add('Main O-grid transition', _join_grids(main))
    if lane is None:
        add('Flap O-grid transition', _join_grids(flap))
        blocks.extend(caps)
        add('Farfield', _join_grids(far), region='farfield')
    else:
        low, high = lane
        close = flap[1]
        right = far[1]
        add('Flap O-grid transition', _join_grids([
            close[:, high:], flap[2], flap[3], flap[0], close[:, :low+1]]))
        blocks.extend(caps)
        wake = np.concatenate((close[:, low:high+1], right[1:, low:high+1]), axis=0)
        add('Flap wake', wake, region='wake', far_row=close.shape[0]-1)
        add('Farfield', _join_grids([
            right[:, high:], far[2], far[3], far[0], right[:, :low+1]]), region='farfield')
    return blocks


def _assemble(mesh, elements, points, blocks, cell_limit):
    # Remove nodes of omitted far rows while retaining the original node order.
    grids = [block['node_ids'] for block in blocks]
    used = np.unique(np.concatenate([grid.ravel() for grid in grids]))
    old_to_new = np.full(len(points), -1, dtype=int)
    old_to_new[used] = np.arange(len(used))
    count = sum((grid.shape[0]-1)*(grid.shape[1]-1) for grid in grids)
    if count > cell_limit:
        raise CompactLayoutError('O-grid: наружные блоки превысили предел числа ячеек.')
    cells = []
    complete = []
    for block, grid in zip(blocks, grids):
        grid = old_to_new[grid]
        quads = _corners(grid)
        ids = np.arange(len(cells), len(cells)+quads.shape[0]*quads.shape[1]).reshape(quads.shape[:2])
        cells.extend(quads.reshape(-1, 4).tolist())
        complete.append(dict(block, node_ids=grid, cell_ids=ids))
    boundary = mesh.face_tag != 0
    faces = old_to_new[mesh.face_nodes[boundary]]
    if np.any(faces < 0):
        raise AssertionError('O-grid: subdivision dropped a physical boundary node.')
    wall, far = {}, set()
    for edge, tag, body in zip(faces, mesh.face_tag[boundary], mesh.face_body[boundary]):
        key = _key(*edge)
        if tag == 1:
            wall[key] = int(body)
        else:
            far.add(key)
    result = _stable_mesh(points[used], cells, wall, far, elements)
    finalize_blocks(result, complete, allow_corner_blocks=True, allow_thin_transitions=True)
    result.structured = mesh.structured
    result.structured_generation = mesh.structured_generation
    result.all_quad = mesh.all_quad
    result.structured_requested_h0 = mesh.structured_requested_h0
    result.structured_seed_fluid_area = mesh.structured_seed_fluid_area
    far_cells = sum(block['cell_ids'].size for block in complete if block.get('region') == 'farfield')
    far_cells += sum(block['cell_ids'][block['far_row']:].size for block in complete
                     if block.get('region') == 'wake')
    wall_blocks = mesh.icem_report['wall_blocks']
    result.icem_report = dict(mesh.icem_report, cells=result.n_cells, planned_cells=result.n_cells,
        blocks=len(complete), outer_blocks=len(complete)-wall_blocks, far_cells=far_cells,
        near_exterior_cells=result.n_cells-mesh.icem_report['layer_cells']-far_cells,
        original_outer_blocks=mesh.icem_report['outer_blocks'], original_far_cells=mesh.icem_report['far_cells'])
    return result


def build_wake_layout(mesh, elements, *, chord, length, size, far_size, cell_limit):
    """Reserve a wake patch, tighten its spacing, and remove safe far rows."""
    base = mesh.icem_report
    exterior = mesh.structured_blocks[base['wall_blocks']:]
    if len(exterior) != 14:
        raise CompactLayoutError('O-grid: отдельный блок следа требует компактного каркаса для двух контуров.')
    grids = [block['node_ids'][:, ::-1] for block in exterior]
    main, flap, caps, far = grids[:4], grids[4:8], exterior[8:10], grids[10:]
    cells = np.asarray(mesh.cells)
    points = mesh.nodes
    lane = wake = None
    if length:
        element = elements[exterior[4]['body']]
        index = int(np.argmax(element.x))
        tip = np.asarray([element.x[index], element.y[index]])
        width = max(.018, 2.5*size)*chord
        low, center, high = _wake_columns(points, flap, tip, width)
        lane = low, high
        if not np.array_equal(flap[1][-1], far[1][0, :flap[1].shape[1]]):
            raise CompactLayoutError('O-grid: блок закрылка не совпал с границей дальней области.')
        maximum = min(.72, .64*np.sqrt(.008/size))
        for strength in maximum*np.array([1., .75, .5, .25, .125, .0625]):
            candidate, reach = _wake_coordinates(mesh.nodes, far[1], low, center, high,
                                                  tip, length*chord, width, strength)
            metrics = coordinate_metrics(candidate, cells, mesh.face_nodes, mesh.face_cells)
            if _passes(metrics):
                points = candidate
                wake = dict(tip=tuple(map(float, tip)), length_in_coordinates=length*chord,
                    requested_length=length, requested_size=size, graded_length=reach/chord,
                    strength=float(strength) if reach else 0., columns=high-low)
                break
        else:
            raise CompactLayoutError('O-grid: сгущение следа не прошло проверку качества.')

    # Only merge rows beyond the refined reach and below the far-size cap.
    # Try every other eligible row so one removal never hides a second one.
    far_rows = len(far[0])-1
    proposed = []
    for row in range(far_rows-2, 3, -1):
        if proposed and proposed[-1] == row+1:
            continue
        if any(np.linalg.norm(points[g[row+1]]-points[g[row-1]], axis=1).max() > far_size*chord for g in far):
            continue
        if wake is not None and np.linalg.norm(points[far[1][row-1, low:high+1]]-tip, axis=1).min() <= length*chord:
            continue
        proposed.append(row)
        if len(proposed) == 4:
            break
    for count in range(len(proposed), -1, -1):
        keep = np.ones(far_rows+1, dtype=bool)
        keep[proposed[:count]] = False
        blocks = _exterior_blocks(mesh, main, flap, caps, [grid[keep] for grid in far], lane)
        try:
            result = _assemble(mesh, elements, points, blocks, cell_limit)
        except ValueError as error:
            if count:
                continue
            raise CompactLayoutError(str(error)) from error
        values = coordinate_metrics(result.nodes, np.asarray(result.cells), result.face_nodes, result.face_cells)
        if _passes(values):
            result.icem_report.update(wake=wake, wake_layout=True, removed_far_rows=count,
                far_rows=far_rows-count, topology='two annuli + slot caps + flap wake + farfield')
            return result
    raise CompactLayoutError('O-grid: качество не удалось сохранить при объединении наружных блоков.')
