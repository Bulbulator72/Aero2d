"""Refine the reference first wall rows inside an accepted legacy envelope.

The original compact mesh supplies the node correspondence. Its accepted
coordinates are copied without changing any old node; only the newly added
interior rows can be optimized. The exterior is handled by the caller.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


_FAN_AREA_TARGET = 4.6


def _fans_with_area_jump(source, wall_size, sectors):
    """Keep a fan unshifted when its first cell already matches the wall bands."""
    corners = source['nodes'][source['quads'][:wall_size+len(sectors)]]
    local = corners - corners[:, :1]
    next_point = np.roll(local, -1, axis=1)
    area = .5 * np.abs(np.sum(local[..., 0]*next_point[..., 1]
                              - local[..., 1]*next_point[..., 0], axis=1))
    needs_shift = {corner for i, (corner, _) in enumerate(sectors)
                   if max(area[(corner-1) % wall_size], area[corner])
                   > _FAN_AREA_TARGET * area[wall_size+i]}
    return [(corner, start) for corner, start in sectors if corner in needs_shift]


def _normal_height_error(mesh, coordinates, first_height):
    faces = np.flatnonzero(mesh.face_tag == 1)
    cell_nodes = np.asarray(mesh.cells, dtype=int)[mesh.face_cells[faces, 0]]
    ends = mesh.face_nodes[faces]
    outer = np.asarray([cell[~np.isin(cell, edge)] for cell, edge in zip(cell_nodes, ends)])
    if outer.shape != (len(faces), 2):
        raise ValueError('C-grid: не удалось определить первый ряд у стенки.')
    edge = coordinates[ends[:, 1]] - coordinates[ends[:, 0]]
    normal = np.column_stack((edge[:, 1], -edge[:, 0]))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    offsets = coordinates[outer] - coordinates[ends[:, :1]]
    height = np.abs(np.einsum('nkj,nj->nk', offsets, normal))
    return float(np.max(np.abs(height - first_height)))


def warm_refine_wall_rows(coarse_seed, optimized_seed, expanded, elements, *,
                          chord, first_height, raw_coarse=None, raw_expanded=None):
    """Transfer an accepted compact seed and improve only its inserted rows.

    ``raw_coarse`` and ``raw_expanded`` are the final lists returned by the
    corresponding ``icem_ogrid_layers._layers`` calls. Both must use the same
    legacy fan topology. ``optimized_seed`` may have appended subdivision
    nodes: the original node positions must remain its leading node prefix.
    """
    from .icem_ogrid_layers import _first_ring
    from .icem_quality import coordinate_metrics, optimize_coordinates, _refresh_geometry

    if (not np.isfinite(chord) or chord <= 0 or not np.isfinite(first_height)
            or first_height <= 0):
        raise ValueError('C-grid: хорда и высота первой ячейки должны быть положительными.')
    if not raw_coarse or not raw_expanded or len(raw_coarse) != len(raw_expanded):
        raise ValueError('C-grid: для переноса нужны исходные пристеночные блоки.')
    old_count = len(coarse_seed.nodes)
    if len(optimized_seed.nodes) < old_count:
        raise ValueError('C-grid: принятому каркасу не хватает исходных узлов.')
    initial = np.asarray(expanded.nodes)
    distance, matches = cKDTree(initial).query(coarse_seed.nodes)
    if distance.max() > 1e-10 * chord or len(np.unique(matches)) != old_count:
        raise ValueError('C-grid: уточнённый каркас не сохранил исходные узлы.')
    wall_nodes = np.unique(coarse_seed.face_nodes[coarse_seed.face_tag == 1])
    if not np.array_equal(coarse_seed.nodes[wall_nodes], optimized_seed.nodes[wall_nodes]):
        raise ValueError('C-grid: принятый каркас изменил физический контур.')

    points = initial.copy()
    fixed = np.ones(len(points), dtype=bool)
    details = []
    corrected_fans = 0
    new_offset = old_offset = 0
    seed_height = float(coarse_seed.icem_report['first_height'])
    if not 0 < first_height < seed_height:
        raise ValueError('C-grid: новая первая ячейка должна быть меньше исходной.')

    for old, fresh in zip(raw_coarse, raw_expanded):
        wall_size = len(fresh['wall'])
        wall = fresh['nodes'][:wall_size]
        if wall_size != len(old['wall']) or not np.array_equal(wall, old['nodes'][:wall_size]):
            raise ValueError('C-grid: уточнение изменило разбиение контура.')
        seed_ring, bases, _, _, sectors = _first_ring(wall, seed_height)
        ring_size = len(bases)
        if ((len(fresh['nodes']) - wall_size) != fresh['layers'] * ring_size
                or (len(old['nodes']) - wall_size) != old['layers'] * ring_size):
            raise ValueError('C-grid: требуется прежняя топология угловых вееров.')
        added = int(fresh['stats']['inserted_rows'])
        bridge_rows = int(fresh['stats']['first_height_bridge_rows'])
        prefix = added - bridge_rows
        if prefix < 1 or bridge_rows != 1:
            raise ValueError('C-grid: недостаточно внутренних рядов для плавного перехода.')
        original_rows = fresh['nodes'][wall_size:].reshape(fresh['layers'], ring_size, 2)
        rows = points[new_offset + wall_size:new_offset + len(fresh['nodes'])].reshape(original_rows.shape)
        origin = wall[bases]
        sectors = _fans_with_area_jump(fresh, wall_size, sectors)
        corrected_fans += len({corner for corner, _ in sectors})
        fan_columns = np.unique(np.asarray([i for _, start in sectors
                                             for i in range(start, start + 3)], dtype=int))
        sample = fan_columns if len(fan_columns) else np.arange(ring_size)
        relative = (np.linalg.norm(original_rows[:prefix, sample] - origin[sample], axis=2)
                    / np.linalg.norm(seed_ring[sample] - origin[sample], axis=1))
        heights = np.median(relative, axis=1) * seed_height
        third_height = heights[min(2, prefix - 1)] if prefix > 1 else seed_height
        for j, height in enumerate(heights):
            if not len(fan_columns):
                break
            # Rotate/scale all rays of a fan together. The end-ray shift is
            # tangential to its wall segment, preserving the normal height.
            fade = ((1. - height / seed_height) / (1. - first_height / seed_height)
                    * (first_height / height) ** .3)
            vector = rows[j, fan_columns] - origin[fan_columns]
            rows[j, fan_columns] += .75 * fade * np.column_stack((-vector[:, 1], vector[:, 0]))
            middle_fade = float(np.clip((third_height - height) / (third_height - first_height), 0., 1.))
            for corner, start in sectors:
                center = wall[corner]
                left = rows[j, start] - center
                right = rows[j, start + 2] - center
                angle = np.arctan2(left[0] * right[1] - left[1] * right[0], np.dot(left, right))
                # Two outer quads meet the middle vertex. Its fan angle
                # must stay >= 70 degrees, otherwise Quality >= .5 can be
                # geometrically impossible regardless of later smoothing.
                maximum = .5 * (1. + np.tan(.5 * angle) / np.tan(np.radians(35.)))
                stretch = 1. + (min(1.2, maximum) - 1.) * middle_fade
                rows[j, start + 1] = center + stretch * (left + right)
        start = new_offset + wall_size
        fixed[start + ring_size:start + prefix * ring_size] = False
        bridge = prefix + 1
        fixed[start + bridge * ring_size:start + (bridge + 1) * ring_size] = False
        details.append((old_offset, new_offset, wall_size, ring_size, prefix,
                        original_rows, origin, seed_ring))
        old_offset += len(old['nodes'])
        new_offset += len(fresh['nodes'])

    # Accepted farfield, passage and original layer coordinates are transferred
    # together. No exterior optimization is repeated here.
    points[matches] = optimized_seed.nodes[:old_count]
    for old_offset, new_offset, wall_size, ring_size, prefix, original_rows, origin, seed_ring in details:
        old_ids = old_offset + wall_size + np.arange(ring_size)
        new_start = new_offset + wall_size
        displacement = optimized_seed.nodes[old_ids] - coarse_seed.nodes[old_ids]
        for j in range(1, prefix):
            relative = (np.linalg.norm(original_rows[j] - origin, axis=1)
                        / np.linalg.norm(seed_ring - origin, axis=1))
            weight = (relative - first_height / seed_height) / (1. - first_height / seed_height)
            ids = new_start + j * ring_size + np.arange(ring_size)
            points[ids] += weight[:, None] * displacement
        bridge = new_start + (prefix + 1) * ring_size + np.arange(ring_size)
        points[bridge] = .5 * (optimized_seed.nodes[old_ids] + optimized_seed.nodes[old_ids + ring_size])
    fixed[matches] = True
    if not np.array_equal(points[matches], optimized_seed.nodes[:old_count]):
        raise ValueError('C-grid: перенос внутренних рядов изменил исходный узел.')
    tolerance = max(1e-13 * chord, 1e-9 * first_height)
    if _normal_height_error(expanded, points, first_height) > tolerance:
        raise ValueError('C-grid: нарушена заданная нормальная высота первого ряда.')

    cells = np.asarray(expanded.cells, dtype=int)
    before = coordinate_metrics(points, cells, expanded.face_nodes, expanded.face_cells)
    if not np.isfinite(points).all() or before['quality'].min() <= 0:
        raise ValueError('C-grid: перенос каркаса создал невыпуклую ячейку.')
    coordinates, report = optimize_coordinates(
        points, cells, expanded.face_nodes, expanded.face_cells, fixed,
        target_quality=.55, target_volume=_FAN_AREA_TARGET, target_nonorthogonality=56.,
        quality_floor=.505, volume_limit=4.95, nonorthogonality_limit=59.5,
        determinant_target=.64, determinant_floor=.602, determinant_weight=.06,
        max_iterations=1800, max_stages=2, time_limit=30., accept_partial=True)
    quality = coordinate_metrics(coordinates, cells, expanded.face_nodes, expanded.face_cells)
    wall_cells = np.unique(np.concatenate([np.asarray(block['cell_ids']).ravel()
        for block in expanded.structured_blocks
        if block['kind'] in ('closed_layer', 'corner_layer')]))
    error = _normal_height_error(expanded, coordinates, first_height)
    exact = np.array_equal(coordinates[matches], optimized_seed.nodes[:old_count])
    if (not exact or error > tolerance or not np.isfinite(coordinates).all()
            or quality['quality'].min() <= 0 or quality['det'].min() <= 0):
        raise ValueError('C-grid: коррекция нарушила контур, первый ряд или выпуклость.')
    limits = dict(quality_min=float(quality['quality'][wall_cells].min()),
                  determinant_min=float(quality['det'][wall_cells].min()),
                  volume_change_max=float(quality['volume_change'][wall_cells].max()),
                  nonorthogonality_max=float(quality['nonorthogonality'][wall_cells].max()))
    passed = (limits['quality_min'] >= .5 and limits['determinant_min'] >= .6
              and limits['volume_change_max'] <= 5. and limits['nonorthogonality_max'] <= 60.)
    _refresh_geometry(expanded, coordinates)
    expanded.icem_report['reference_wall_rows'] = dict(
        **limits, wall_cells=len(wall_cells), first_height=float(first_height),
        first_height_max_error=error, old_nodes_preserved=exact, corrected_fans=corrected_fans,
        passed=passed, optimization=report)
    return expanded
