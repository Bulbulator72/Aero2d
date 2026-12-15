"""Conformal multiblock structured meshes built on the existing wall layers.

Existing C/O layer grids become large logical blocks. The exterior is split
into coarse quadrilateral patches, each filled by a genuine tensor-product
index grid. The finite-volume solver can still consume the usual Mesh view.
"""
from __future__ import annotations

import numpy as np


def _edge_key(a, b):
    return (int(min(a, b)), int(max(a, b)))


def _radial_edges(patch):
    """Yield directed inner-to-outer edges in an existing wall-layer grid."""
    g = np.asarray(patch['node_ids'], dtype=int)
    axis = int(patch.get('normal_axis', 0))
    sign = int(patch.get('normal_sign', 1))
    a, b = (g[:-1], g[1:]) if axis == 0 else (g[:, :-1], g[:, 1:])
    if sign < 0:
        a, b = b, a
    yield from zip(a.ravel(), b.ravel())


def _assign_fraction(registry, a, b, value):
    key = _edge_key(a, b)
    canonical = float(value if a < b else 1. - value)
    if key in registry and not np.isclose(registry[key], canonical, rtol=0, atol=1e-12):
        raise ValueError('Структурированная сетка: несовместимые направления пристеночных рядов')
    registry[key] = canonical


def _assign_parameters(registry, a, b, values):
    key = _edge_key(a, b)
    canonical = np.asarray(values if a < b else 1. - values[::-1], float)
    if key in registry and not np.allclose(registry[key], canonical, rtol=0, atol=1e-12):
        raise ValueError('Структурированная сетка: несовместимое разбиение общей стороны')
    registry[key] = canonical


def _half_grid(patch, mapping):
    """Lift a seed logical grid through the quadrilateral macro subdivision."""
    g = np.asarray(patch['node_ids'], int)
    cells = np.asarray(patch['cell_ids'], int)
    nj, ni = cells.shape
    out = np.full((2 * nj + 1, 2 * ni + 1), -1, dtype=int)
    out[::2, ::2] = g
    mids = mapping['seed_edge_midpoint']
    for j in range(nj + 1):
        for i in range(ni):
            out[2*j, 2*i+1] = mids[_edge_key(g[j, i], g[j, i+1])]
    for j in range(nj):
        for i in range(ni + 1):
            out[2*j+1, 2*i] = mids[_edge_key(g[j, i], g[j+1, i])]
    out[1::2, 1::2] = np.asarray(mapping['seed_cell_center'])[cells]
    if np.any(out < 0):
        raise ValueError('Структурированная сетка: неполная топология пристеночного блока')
    return out


def _oriented_micro_grid(node_grid, cell_grid, corners):
    """Match a macrocell's local orientation to a parent logical grid."""
    for flip in (False, True):
        ng = node_grid[:, ::-1] if flip else node_grid
        cg = cell_grid[:, ::-1] if flip else cell_grid
        for turns in range(4):
            n = np.rot90(ng, turns)
            c = np.rot90(cg, turns)
            if (int(n[0,0]), int(n[0,-1]), int(n[-1,-1]), int(n[-1,0])) == corners:
                return n, c
    raise ValueError('Структурированная сетка: ориентации сопрягаемых блоков не совпали')


def _lift_layer_blocks(mesh, half_grids, patches, macro_mesh, subdivisions):
    lookup = {tuple(sorted(cell)): i for i, cell in enumerate(macro_mesh.cells)}
    used = set()
    blocks = []
    n = subdivisions
    for patch, grid in zip(patches, half_grids):
        nj, ni = np.asarray(grid.shape) - 1
        fine_nodes = np.full((nj*n+1, ni*n+1), -1, dtype=int)
        fine_cells = np.full((nj*n, ni*n), -1, dtype=int)
        for j in range(nj):
            for i in range(ni):
                corners = (int(grid[j,i]), int(grid[j,i+1]), int(grid[j+1,i+1]), int(grid[j+1,i]))
                macro = lookup.get(tuple(sorted(corners)))
                if macro is None or macro in used:
                    raise ValueError('Структурированная сетка: пристеночные блоки перекрываются или неполны')
                used.add(macro)
                nodes, cells = _oriented_micro_grid(
                    mesh.structured_macro_node_grids[macro], mesh.structured_macro_cell_grids[macro], corners)
                view = fine_nodes[j*n:(j+1)*n+1, i*n:(i+1)*n+1]
                if np.any((view >= 0) & (view != nodes)):
                    raise ValueError('Структурированная сетка: разрыв между пристеночными патчами')
                view[:] = nodes
                fine_cells[j*n:(j+1)*n, i*n:(i+1)*n] = cells
        if np.any(fine_nodes < 0) or np.any(fine_cells < 0):
            raise ValueError('Структурированная сетка: логическая сетка блока не заполнена')
        blocks.append(dict(node_ids=fine_nodes, cell_ids=fine_cells, kind=patch.get('kind','wall'),
                           name=patch.get('name','пристеночный блок'), body=int(patch.get('body',-1)),
                           normal_axis=int(patch.get('normal_axis',0)),
                           normal_sign=int(patch.get('normal_sign',1))))
    blocks += [dict(block) for i,block in enumerate(mesh.structured_blocks) if i not in used]
    return blocks


def build_structured_mesh(elements, *, chord=1., re=1e6, yplus=1., ratio=1.2,
                          bl_thickness=None, far_radius=50., far_size=8., surf_ratio=1.,
                          wakes=None, wake_size=.01, slot_size=None, verbose=False,
                          growth=.25, wake_block=1., wake_h1_growth=None, subdivisions=2, layer_count=0):
    """Build a body-fitted multiblock mesh for one or several separate elements.

    The initial wall height is preserved algebraically: a coarse normal cell
    holds 2*n geometrically graded cells rather than 2*n equal-height rows.
    Existing layer-thickness limits still govern the coarse construction.
    """
    from .rans_mesh import build_mesh, STRUCTURED_GENERATION, validate_wall_layer_count
    from ._structured_refine import build_macro_mesh, tensor_refine, finalize_blocks, merge_outer_blocks
    try:
        number = float(subdivisions)
    except (TypeError, ValueError, OverflowError):
        number = np.nan
    if (isinstance(subdivisions, (bool, np.bool_)) or not np.isfinite(number)
            or int(number) != number or not 2 <= int(number) <= 4):
        raise ValueError('Структурированная сетка: делений внешнего блока должно быть целое число от 2 до 4')
    n = int(number)
    layer_count = validate_wall_layer_count(layer_count, structured=True, structured_subdivisions=n)
    try:
        r = float(ratio)
    except (TypeError, ValueError, OverflowError):
        r = np.nan
    if not np.isfinite(r) or not 1. < r:
        raise ValueError('Структурированная сетка: рост слоя должен быть больше 1')
    factor = 2*n
    try:
        coarse_growth = r ** factor
    except OverflowError:
        coarse_growth = np.inf
    if not np.isfinite(coarse_growth) or coarse_growth > 3.5:
        raise ValueError('Структурированная сетка: уменьшите рост слоя или число делений блока; '
                         'например, рост 1,2 и 2 деления либо рост 1,15 и до 4 делений')
    normal_weights = r ** np.arange(factor)
    height_factor = float(normal_weights.sum())
    split = float(normal_weights[:n].sum() / height_factor)
    parameters = np.r_[0., np.cumsum(r ** np.arange(n))]
    parameters /= parameters[-1]
    # The larger seed normal step and growth give approximately the original
    # number of wall-normal rows after tensor refinement, instead of multiplying it.
    seed = build_mesh(elements, chord=chord, re=re, yplus=height_factor*yplus, ratio=coarse_growth,
                      bl_thickness=bl_thickness, far_radius=far_radius, far_size=factor*far_size,
                      surf_ratio=factor*surf_ratio, wakes=wakes, wake_size=factor*wake_size,
                      slot_size=factor*(.004*chord if slot_size is None else slot_size),
                      verbose=verbose, growth=factor*growth, cblock=True, wake_block=wake_block,
                      wake_h1_growth=((1.15 if yplus >= .99 else 0.) if wake_h1_growth is None else wake_h1_growth),
                      _corner_repair=True, _capture_layers=True, layer_count=layer_count // factor)
    patches = getattr(seed, 'seed_logical_blocks', None)
    if not patches:
        raise ValueError('Структурированная сетка: не удалось построить согласованные пристеночные блоки. '
                         'Исходный генератор: ' + str(getattr(seed,'generator','нет данных')))
    split_fractions = {}
    radial_seed_edges = set()
    for patch in patches:
        for a,b in _radial_edges(patch):
            _assign_fraction(split_fractions, a, b, split)
            radial_seed_edges.add((int(a),int(b)))
    # First-row triangular corner sectors have no wall edge, but their rays
    # should follow the same normal grading as the adjoining wall strips.
    wall_nodes = set(seed.face_nodes[seed.face_tag==1].ravel().tolist())
    for cell in seed.cells:
        if len(cell) == 3:
            at_wall = [v for v in cell if v in wall_nodes]
            if len(at_wall) == 1:
                for v in cell:
                    if v != at_wall[0]:
                        _assign_fraction(split_fractions, at_wall[0], v, split)
                        radial_seed_edges.add((int(at_wall[0]),int(v)))
    centers = {}
    for i,cell in enumerate(seed.cells):
        if len(cell) != 4:
            continue
        vertices = seed.nodes[np.asarray(cell)]
        edge_points = []
        for a,b in zip(cell, np.roll(cell,-1)):
            t = split_fractions.get(_edge_key(a,b), .5)
            if a>b:
                t = 1.-t
            edge_points.append(seed.nodes[a] + t*(seed.nodes[b]-seed.nodes[a]))
        centers[i] = .5*np.sum(edge_points,axis=0)-.25*vertices.sum(axis=0)
    macros, mapping = build_macro_mesh(seed, elements, split_fractions=split_fractions, quad_centers=centers)
    half_grids = [_half_grid(patch,mapping) for patch in patches]
    edge_parameters = {}
    for patch,grid in zip(patches,half_grids):
        for a,b in _radial_edges(dict(patch,node_ids=grid)):
            _assign_parameters(edge_parameters,a,b,parameters)
    for a,b in radial_seed_edges:
        mid = mapping['seed_edge_midpoint'][_edge_key(a,b)]
        _assign_parameters(edge_parameters,a,mid,parameters)
        _assign_parameters(edge_parameters,mid,b,parameters)
    mesh = tensor_refine(macros,n,elements,edge_parameters=edge_parameters)
    blocks = _lift_layer_blocks(mesh,half_grids,patches,macros,n)
    blocks = merge_outer_blocks(blocks)
    finalize_blocks(mesh,blocks)
    mesh.structured = True
    mesh.structured_generation = STRUCTURED_GENERATION
    mesh.structured_subdivisions = n
    mesh.all_quad = True
    mesh.quality_singular_points = []
    mesh.generator = 'Структурированная многоблочная сетка (опытный)'
    mesh.structured_seed_generator = str(getattr(seed,'generator',''))
    mesh.structured_seed_cells = int(seed.n_cells)
    mesh.structured_macro_cells = int(macros.n_cells)
    mesh.structured_wall_blocks = int(len(patches))
    mesh.structured_normal_height_factor = height_factor
    mesh.structured_normal_ratio = r
    mesh.structured_seed_fluid_area = float(seed.volume.sum())
    cf = .026*re**(-1/7)
    mesh.structured_requested_h0 = float(yplus*chord/(re*np.sqrt(cf/2)))
    if layer_count:
        mesh.wall_layer_counts = tuple(factor * count for count in seed.wall_layer_counts)
    # Construction maps are not part of the retained block representation.
    for attribute in ('structured_macro_node_grids','structured_macro_cell_grids',
                      'structured_edge_nodes','structured_old_to_new_cells'):
        if hasattr(mesh,attribute):
            delattr(mesh,attribute)
    return mesh
