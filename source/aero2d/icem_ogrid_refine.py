"""Select conformal tensor subdivisions with geometric checks before allocation."""
from itertools import product

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ._structured_refine import _key, _stable_mesh, finalize_blocks


def _cross(first, second):
    return first[..., 0]*second[..., 1] - first[..., 1]*second[..., 0]


def _near_face_cells(points, tangential, normal):
    """Areas and centroids of children next to the first side of each quad."""
    a, b, c, d = points.transpose(1, 0, 2)
    t = np.linspace(0., 1., tangential+1)[None, :, None]
    side = a[:, None] + t*(b-a)[:, None]
    opposite = d[:, None] + t*(c-d)[:, None]
    interior = side+(opposite-side)/normal
    local = np.stack((side[:, :-1], side[:, 1:], interior[:, 1:], interior[:, :-1]), axis=2)
    origin = local[:, :, :1]
    offset = local-origin
    following = np.roll(offset, -1, axis=2)
    cross = _cross(offset, following)
    area_twice = cross.sum(axis=2)
    center = origin[:, :, 0]+np.sum((offset+following)*cross[..., None], axis=2)/(3*area_twice[..., None])
    return .5*area_twice, center


def _refinement_counts(mesh, cell_edges, target, cell_limit, time_limit, fixed_edges=()):
    """Choose whether to divide each continuous line of opposite cell edges."""
    from .rans_mesh import cell_quality

    n_edges = len(mesh.face_nodes)
    graph = coo_matrix((np.ones(2*len(cell_edges)),
                        (cell_edges[:, :2].ravel(), cell_edges[:, 2:].ravel())),
                       shape=(n_edges, n_edges)).tocsr()
    groups, labels = connected_components(graph, directed=False)
    dimensions = labels[cell_edges[:, :2]]
    source = cell_quality(mesh)
    if np.any(source['quality'] < .5):
        return None
    edges = np.flatnonzero(mesh.face_tag == 1)
    owner = mesh.face_cells[edges, 0]
    position = np.argmax(cell_edges[owner] == edges[:, None], axis=1)
    normal = cell_edges[owner, (position+1) % 4]
    upper = np.ones(groups)
    upper[labels[normal]] = 0   # Keep the prescribed first normal height.
    upper[labels[np.asarray(fixed_edges, dtype=int)]] = 0

    forbidden = set()

    def exclude(columns, state):
        for row in columns:
            clause = tuple(sorted(set(zip(map(int, row), state))))
            if len(clause) == len({group for group, _ in clause}):
                forbidden.add(clause)

    points = mesh.nodes[np.asarray(mesh.cells)]
    sides = np.roll(points, -1, axis=1) - points
    jacobian = _cross(np.roll(sides, 1, axis=1), sides)
    smallest = jacobian.min(axis=1)
    # The bilinear Jacobian is affine in the two logical coordinates.
    # The worst child is at the corner with the smallest initial Jacobian.
    du = abs(jacobian[:, 1]-jacobian[:, 0])
    dv = abs(jacobian[:, 3]-jacobian[:, 0])
    for first, second in product(range(2), repeat=2):
        determinant = smallest/(smallest+du/(1+first)+dv/(1+second))
        exclude(dimensions[determinant < target], (first, second))

    faces = np.flatnonzero(mesh.face_cells[:, 1] >= 0)
    left, right = mesh.face_cells[faces].T
    side_left, side_right = (
        np.argmax(cell_edges[owners] == faces[:, None], axis=1) for owners in (left, right))
    p_left, p_right = (points[owners[:, None], (side[:, None]+np.arange(4)) % 4]
                       for owners, side in ((left, side_left), (right, side_right)))
    face_nodes = mesh.face_nodes[faces]
    edge = mesh.nodes[face_nodes[:, 1]]-mesh.nodes[face_nodes[:, 0]]
    length = np.linalg.norm(edge, axis=1)
    face_groups = np.column_stack((labels[faces],
        labels[cell_edges[left, (side_left+1) % 4]],
        labels[cell_edges[right, (side_right+1) % 4]]))
    for tangent in range(2):
        parts_left = [_near_face_cells(p_left, tangent+1, normal+1) for normal in range(2)]
        parts_right = [_near_face_cells(p_right, tangent+1, normal+1) for normal in range(2)]
        for nl, nr in product(range(2), repeat=2):
            area_left, center_left = parts_left[nl]
            area_right, center_right = parts_right[nr]
            ratio = area_left/area_right[:, ::-1]
            delta = center_right[:, ::-1]-center_left
            alignment = abs(_cross(edge[:, None], delta))/(length[:, None]*np.linalg.norm(delta, axis=2))
            invalid = (ratio > 4.999) | (ratio < 1/4.999) | (alignment < np.cos(np.radians(59.99)))
            exclude(face_groups[np.any(invalid, axis=1)], (tangent, nl, nr))

    rows, columns, values, limits = [], [], [], []
    for row, clause in enumerate(sorted(forbidden)):
        for group, value in clause:
            rows.append(row)
            columns.append(group)
            values.append(1-2*value)
        limits.append(1-sum(value for _, value in clause))
    matrix = coo_matrix((values, (rows, columns)), shape=(len(limits), groups)).tocsr()
    result = milp(np.bincount(dimensions.ravel(), minlength=groups), integrality=np.ones(groups),
        bounds=Bounds(np.zeros(groups), upper), constraints=LinearConstraint(matrix, limits, np.inf),
        options={'time_limit': time_limit, 'mip_rel_gap': 0.})
    if result.x is None:
        return None
    choice = np.rint(result.x).astype(np.int8)
    if np.any(choice > upper) or np.any(choice < 0) or np.any(matrix@choice < limits):
        return None
    cell_count = int(np.prod(1+choice[dimensions], axis=1).sum())
    if cell_count > cell_limit:
        return None
    return choice[labels].astype(bool), cell_count


def refine_determinant(mesh, elements, *, target, cell_limit, time_limit=20.,
                       preserve_wall_rows=False):
    """Add only the tensor lines needed for the requested determinant."""
    cells = np.asarray(mesh.cells, dtype=int)
    edge_ids = {_key(a, b): i for i, (a, b) in enumerate(mesh.face_nodes)}
    cell_edges = np.asarray([[edge_ids[_key(a, b)] for a, b in zip(cell, np.roll(cell, -1))]
                             for cell in cells])
    fixed_edges = ()
    if preserve_wall_rows:
        from .structured_mesh import _radial_edges
        fixed_edges = [edge_ids[_key(a, b)] for block in mesh.structured_blocks
                       if block['kind'] in ('closed_layer', 'corner_layer')
                       for a, b in _radial_edges(block)]
    plan = _refinement_counts(mesh, cell_edges, target, cell_limit, time_limit, fixed_edges)
    if plan is None:
        return None
    split, planned = plan
    if not split.any():
        return mesh
    original = mesh.nodes
    middle = np.full(len(edge_ids), -1, dtype=int)
    middle[split] = len(original)+np.arange(split.sum())
    points = original.tolist()
    points.extend(original[mesh.face_nodes[split]].mean(axis=1).tolist())
    both = np.all(split[cell_edges[:, :2]], axis=1)
    centers = np.full(len(cells), -1, dtype=int)
    centers[both] = len(points)+np.arange(both.sum())
    points.extend(original[cells[both]].mean(axis=1).tolist())

    def edge_mids(first, second):
        ids = [edge_ids[_key(a, b)] for a, b in zip(first.ravel(), second.ravel())]
        return middle[np.asarray(ids, dtype=int)].reshape(first.shape)

    children, blocks = [], []
    for block in mesh.structured_blocks:
        grid = block['node_ids']
        horizontals = edge_mids(grid[:, :-1], grid[:, 1:])
        verticals = edge_mids(grid[:-1], grid[1:])
        col = np.r_[0, np.cumsum(1+(horizontals[0] >= 0))]
        row = np.r_[0, np.cumsum(1+(verticals[:, 0] >= 0))]
        ib, jb = np.flatnonzero(np.diff(col) == 2), np.flatnonzero(np.diff(row) == 2)
        refined = np.full((row[-1]+1, col[-1]+1), -1, dtype=int)
        refined[np.ix_(row, col)] = grid
        refined[np.ix_(row, col[ib]+1)] = horizontals[:, ib]
        refined[np.ix_(row[jb]+1, col)] = verticals[jb]
        refined[np.ix_(row[jb]+1, col[ib]+1)] = centers[block['cell_ids'][np.ix_(jb, ib)]]
        if np.any(refined < 0):
            raise AssertionError('O-grid subdivision produced an incomplete tensor block')
        p = np.asarray([points[refined[0, 0]], points[refined[0, 1]], points[refined[1, 0]]])
        if _cross(p[1]-p[0], p[2]-p[0]) < 0:
            refined = refined[:, ::-1]
        quads = np.stack((refined[:-1, :-1], refined[:-1, 1:], refined[1:, 1:], refined[1:, :-1]), axis=-1)
        indices = np.arange(len(children), len(children)+quads.shape[0]*quads.shape[1]).reshape(quads.shape[:2])
        children.extend(quads.reshape(-1, 4).tolist())
        blocks.append(dict(block, node_ids=refined, cell_ids=indices))
    if len(children) != planned:
        raise AssertionError('O-grid subdivision did not match its cell budget')

    wall, far = {}, set()
    for i in np.flatnonzero(mesh.face_tag):
        a, b = mesh.face_nodes[i]
        m = middle[i]
        edges = [_key(a, b)] if m < 0 else [_key(a, m), _key(m, b)]
        if mesh.face_tag[i] == 1:
            wall.update({edge: int(mesh.face_body[i]) for edge in edges})
        else:
            far.update(edges)
    refined = _stable_mesh(np.asarray(points), children, wall, far, elements)
    finalize_blocks(refined, blocks, allow_corner_blocks=True, allow_thin_transitions=True)
    refined.structured = mesh.structured
    refined.structured_generation = mesh.structured_generation
    refined.all_quad = mesh.all_quad
    refined.structured_requested_h0 = mesh.structured_requested_h0
    refined.structured_seed_fluid_area = mesh.structured_seed_fluid_area
    source = sum(block['cell_ids'].size for block in blocks if block['kind'] in ('closed_layer', 'corner_layer'))
    far_count = sum(block['cell_ids'].size for block in blocks[-4:])
    refined.icem_report = dict(mesh.icem_report, cells=planned, planned_cells=planned,
        layer_cells=source, near_exterior_cells=planned-source-far_count, far_cells=far_count,
        determinant_base_cells=mesh.n_cells, determinant_added_cells=planned-mesh.n_cells)
    return refined


def repair_determinant(mesh, elements, *, target, cell_limit, preserve_wall_rows=False):
    """Smooth the seed and add tensor lines only if all cell metrics permit it."""
    from .icem_quality import optimize_coordinates, physical_fixed_mask, _refresh_geometry
    from .rans_mesh import cell_quality

    fixed = physical_fixed_mask(mesh)
    cells = np.asarray(mesh.cells, dtype=int)
    best_coordinates = mesh.nodes.copy()
    best_score = (False, -np.inf)
    stages = []
    # Warm start with a stronger corner term, then restore margin in Quality
    # and across faces before planning the subdivisions.
    for weight, seconds, iterations, passes in ((0., 0., 0, 0), (.1, 180., 2500, 1),
                                                 (.04, 185., 2500, 2), (.06, 85., 1300, 1)):
        if weight:
            coordinates, report = optimize_coordinates(mesh.nodes, cells, mesh.face_nodes, mesh.face_cells,
                fixed, target_quality=.55, target_volume=4.7, target_nonorthogonality=57.5,
                quality_floor=.505, volume_limit=4.97, nonorthogonality_limit=59.7,
                determinant_target=target+.04, determinant_floor=target+.004,
                determinant_weight=weight, patch_rings=3, max_iterations=iterations,
                max_stages=passes, time_limit=seconds, accept_partial=True)
            stages.append(report)
            if not np.array_equal(mesh.nodes, coordinates):
                _refresh_geometry(mesh, coordinates)
        values = cell_quality(mesh)
        determinant = float(values['det'].min())
        acceptable = (values['quality'].min() >= .5 and values['vol_ratio'].max() <= 5.
                      and values['nonortho'].max() <= 60.)
        score = acceptable, determinant
        if score > best_score:
            best_score, best_coordinates = score, mesh.nodes.copy()
        if not acceptable:
            continue
        if determinant >= target:
            mesh.icem_report['determinant_smoothing'] = stages
            return mesh
        # Subdivision in both directions cannot go beyond this bound.
        if 2*determinant/(1+determinant) < target:
            continue
        refined = refine_determinant(mesh, elements, target=target+.0005, cell_limit=cell_limit,
                                     preserve_wall_rows=preserve_wall_rows)
        if refined is not None:
            checked = cell_quality(refined)
            if (checked['det'].min() >= target and checked['quality'].min() >= .5
                    and checked['vol_ratio'].max() <= 5. and checked['nonortho'].max() <= 60.):
                refined.icem_report['determinant_smoothing'] = stages
                return refined
    if not np.array_equal(mesh.nodes, best_coordinates):
        _refresh_geometry(mesh, best_coordinates)
    mesh.icem_report['determinant_smoothing'] = stages
    return mesh
