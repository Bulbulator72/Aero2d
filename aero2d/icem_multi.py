"""Coarse, count-compatible blocking around multiple C/O layer envelopes.

The exterior skeleton is a constrained triangulation of *coarse* envelope
vertices. Each curved triangle becomes three genuine tensor grids. Integer
edge counts are solved globally; the fine wall layers never become the outer
blocking skeleton. This experimental module fails explicitly if a curved
patch cannot be mapped with positive physical corner Jacobians.
"""
from __future__ import annotations

import numpy as np


def _key(a, b):
    return tuple(sorted((int(a), int(b))))


def _corners(grid):
    return np.stack((grid[:-1, :-1], grid[:-1, 1:],
                     grid[1:, 1:], grid[1:, :-1]), axis=-1)


def _cross_quality(p):
    following = np.roll(p, -1, axis=-2) - p
    previous = p - np.roll(p, 1, axis=-2)
    cross = previous[..., 0] * following[..., 1] - previous[..., 1] * following[..., 0]
    sine = cross / np.maximum(np.linalg.norm(previous, axis=-1)
                             * np.linalg.norm(following, axis=-1), 1e-300)
    return cross, sine


def _coarse_indices(P, tolerance=.04, min_arc_nodes=6, max_arc_nodes=64):
    """Pick geometric corners, retaining curved source arcs between them."""
    edge = np.roll(P, -1, axis=0) - P
    tangent = edge / np.linalg.norm(edge, axis=1)[:, None]
    before = np.roll(tangent, 1, axis=0)
    turn = np.arctan2(before[:, 0]*tangent[:, 1]-before[:, 1]*tangent[:, 0],
                      np.einsum('ij,ij->i', before, tangent))
    # Acute fan arcs are smooth in the envelope. Retain actual concave bends
    # and angular end-strip corners; do not mistake sampling density for size.
    chosen = set(np.flatnonzero(np.abs(turn) > np.radians(35.)).tolist())
    for direction in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        chosen.add(int(np.argmax(P @ direction)))
    n = len(P)
    for _ in range(100):
        add = []
        indices = sorted(chosen)
        for first, last in zip(indices, indices[1:] + [indices[0] + n]):
            ids = np.arange(first, last+1) % n
            if len(ids)-1 > max_arc_nodes:
                add.append(int(ids[len(ids)//2])); continue
            if len(ids) <= min_arc_nodes:
                continue
            points = P[ids]
            chord = points[-1]-points[0]
            length = np.linalg.norm(chord)
            if length <= 0:
                add.append(int(ids[len(ids)//2])); continue
            distance = np.abs(chord[0]*(points[:, 1]-points[0, 1])
                              - chord[1]*(points[:, 0]-points[0, 0])) / length
            peak = int(np.argmax(distance))
            # Prevent a long curved side from swallowing most of a nose/cove.
            if distance[peak] > tolerance * length:
                add.append(int(ids[peak]))
        if not add:
            break
        chosen.update(add)
    return np.asarray(sorted(chosen), dtype=int)


def _separate_coarse_loops(points, source_loops, coarse_indices):
    """Refine only coarse chords which intersect another physical envelope."""
    from aero2d._cblock_closed import _segments_cross
    chosen = [set(map(int, indices)) for indices in coarse_indices]
    for _ in range(100):
        additions = []
        for body, loop in enumerate(source_loops):
            indices = sorted(chosen[body]); n = len(loop)
            for first, last in zip(indices, indices[1:]+[indices[0]+n]):
                arc_ids = loop[np.arange(first, last+1)%n]
                arc = points[arc_ids]
                chord = arc[[0, -1]]
                collision = any(_segments_cross(chord, points[other])
                                or _segments_cross(chord, points[other[np.asarray(sorted(chosen[j]))]])
                                for j, other in enumerate(source_loops) if j != body)
                if not collision:
                    continue
                if last-first <= 1:
                    raise ValueError('ICEM coarse topology: physical wall envelopes intersect')
                delta = chord[1]-chord[0]
                distance = np.abs(delta[0]*(arc[:, 1]-chord[0, 1])
                                  -delta[1]*(arc[:, 0]-chord[0, 0]))
                peak = int(np.argmax(distance))
                if peak in (0, len(arc)-1):
                    peak = len(arc)//2
                additions.append((body, (first+peak)%n))
        if not additions:
            return [np.asarray(sorted(indices), dtype=int) for indices in chosen]
        for body, index in additions:
            chosen[body].add(index)
    raise ValueError('ICEM coarse topology: cannot separate coarse envelopes')


def _layers(elements, chord, re, yplus, ratio, thickness, surface_size,
            wake_block, wake_size, wake_h1_growth, *, layer_count=0):
    """Double the layer topology while retaining the requested first height."""
    from aero2d.cblock import c_block, _crosses
    from aero2d._structured_layers import capture_layer_blocks
    from aero2d._structured_refine import _stable_mesh, build_macro_mesh
    from aero2d.structured_mesh import _half_grid, _assign_fraction, _radial_edges
    cf = .026 * re ** (-1/7)
    h0 = float(yplus*chord/(re*np.sqrt(cf/2)))
    # The normal midpoint is biased, unlike the tangential midpoint. Its
    # physical distance from every straight wall segment is exactly h0.
    factor = 1. + ratio
    first = factor*h0
    normal_fraction = 1./factor
    if layer_count and (layer_count < 4 or layer_count % 2):
        raise ValueError('C/H/O blocking: для нескольких элементов или замкнутого блока '
                         'задайте чётное число пристеночных рядов не меньше 4.')
    seed_options = dict(layer_count=layer_count // 2) if layer_count else {}
    polys = []
    for element in elements:
        p = np.column_stack((element.x, element.y))
        if np.linalg.norm(p[0]-p[-1]) < 1e-12*chord:
            p = p[:-1]
        polys.append(np.stack((p, np.roll(p, -1, axis=0)), axis=1))
    raw = []
    for body, element in enumerate(elements):
        other_polys = [p for i, p in enumerate(polys) if i != body]
        obstacles = np.concatenate(other_polys) if other_polys else ()
        source = c_block(element.x, element.y, first, ratio**2,
                         thickness, surface_size, wake_block*chord,
                         obstacles, wake_size*chord, (1., 0.),
                         wake_h1_growth=((1.15 if yplus >= .99 else 0.)
                                         if wake_h1_growth is None else wake_h1_growth),
                         corner_repair=True, **seed_options)
        raw.append(source)
    outlines = [np.asarray(s['nodes'])[s['outline']] for s in raw]
    for i, P in enumerate(outlines):
        for Q in outlines[i+1:]:
            if _crosses(P, Q):
                raise ValueError('ICEM outer blocking: neighbouring wall envelopes intersect')
    nodes, cells, patches, wall, far, outlines_ids = [], [], [], {}, set(), []
    fractions, triangle_ids = {}, []
    for body, source in enumerate(raw):
        no, co = len(nodes), len(cells)
        local_nodes = np.asarray(source['nodes'])
        nodes.extend(local_nodes.tolist())
        cells.extend((np.asarray(source['quads'])+no).tolist())
        triangles = np.asarray(source.get('triangles', ()), dtype=int).reshape(-1, 3)
        triangle_ids.extend(range(len(cells), len(cells)+len(triangles)))
        cells.extend((triangles+no).tolist())
        for patch in capture_layer_blocks(source):
            patch = dict(patch, node_ids=patch['node_ids']+no,
                         cell_ids=patch['cell_ids']+co, body=body)
            patches.append(patch)
            for a, b in _radial_edges(patch):
                _assign_fraction(fractions, a, b, normal_fraction)
        source_wall_nodes = set(np.asarray(source['wall']).ravel().tolist())
        for tri in triangles:
            at_wall = [int(v) for v in tri if v in source_wall_nodes]
            if len(at_wall) == 1:
                for v in tri:
                    if int(v) != at_wall[0]:
                        _assign_fraction(fractions, at_wall[0]+no, int(v)+no, normal_fraction)
        for a, b in source['wall']:
            wall[_key(a+no, b+no)] = body
        outline = np.asarray(source['outline'], dtype=int)+no
        outlines_ids.append(outline)
        far.update(_key(a, b) for a, b in zip(outline, np.roll(outline, -1)))
    from aero2d.rans_mesh import _connectivity
    coordinates = np.asarray(nodes)
    for cell in cells:
        p = coordinates[cell]
        area = np.sum(p[:, 0]*np.roll(p[:, 1], -1)-np.roll(p[:, 0], -1)*p[:, 1])
        if area < 0:
            cell.reverse()
    seed = _connectivity(coordinates, cells, wall, far, elements)
    centers = {}
    for ci, cell in enumerate(cells):
        if len(cell) != 4:
            continue
        edge_points = []
        for a, b in zip(cell, np.roll(cell, -1)):
            value = fractions.get(_key(a, b), .5)
            if a > b:
                value = 1-value
            edge_points.append(seed.nodes[a]+value*(seed.nodes[b]-seed.nodes[a]))
        centers[ci] = .5*np.sum(edge_points, axis=0)-.25*seed.nodes[cell].sum(axis=0)
    refined, mapping = build_macro_mesh(seed, elements, fractions, centers)
    lookup = {tuple(sorted(cell)): i for i, cell in enumerate(refined.cells)}
    blocks, used = [], set()
    for patch in patches:
        grid = _half_grid(patch, mapping)
        shape = tuple(np.asarray(grid.shape)-1)
        ids = np.asarray([lookup[tuple(sorted(cell))] for cell in _corners(grid).reshape(-1, 4)]).reshape(shape)
        used.update(ids.ravel().tolist())
        blocks.append(dict(patch, node_ids=grid, cell_ids=ids,
                           name='body %d %s' % (patch['body']+1, patch['name'])))
    # Only a few unavoidable first-row fan sectors remain outside the large
    # captured O/C bands. They are explicit topological corner blocks.
    for ci, cell in enumerate(refined.cells):
        if ci not in used:
            a, b, c, d = cell
            blocks.append(dict(name='wall corner %d' % ci, kind='corner_layer',
                               body=-1, node_ids=np.asarray([[a, b], [d, c]]),
                               cell_ids=np.asarray([[ci]])))
    refined_outlines = []
    mids = mapping['seed_edge_midpoint']
    for outline in outlines_ids:
        result = []
        for a, b in zip(outline, np.roll(outline, -1)):
            result.extend((int(a), mids[_key(a, b)]))
        refined_outlines.append(np.asarray(result, dtype=int))
    return refined, blocks, refined_outlines, h0, raw


def _skeleton(points, loops, chord, verbose=False):
    """Constrained coarse triangulation, with exactly two nodes per edge."""
    import gmsh
    was_initialized = bool(gmsh.isInitialized())
    if not was_initialized:
        try:
            gmsh.initialize(interruptible=False)
        except TypeError:
            gmsh.initialize()
    model_name = 'aero2d_icem_coarse'
    gmsh.model.add(model_name)
    try:
        gmsh.option.setNumber('General.Terminal', 1 if verbose else 0)
        gmsh.option.setNumber('General.NumThreads', 1)
        gmsh.option.setNumber('Mesh.RandomSeed', 1)
        gmsh.option.setNumber('Mesh.Algorithm', 5)
        gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 0)
        gmsh.option.setNumber('Mesh.MeshSizeMin', .0001*chord)
        gmsh.option.setNumber('Mesh.MeshSizeMax', 2.*chord)
        gmsh.option.setNumber('Mesh.MeshSizeFromPoints', 0)
        gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 0)
        vertices = {}
        for loop in loops:
            for node in loop:
                if int(node) not in vertices:
                    x, y = points[node]
                    vertices[int(node)] = gmsh.model.geo.addPoint(float(x), float(y), 0.)
        curve_loops, line_endpoints = [], {}
        for loop in loops:
            lines = []
            for a, b in zip(loop, np.roll(loop, -1)):
                line = gmsh.model.geo.addLine(vertices[int(a)], vertices[int(b)])
                lines.append(line); line_endpoints[line] = (int(a), int(b))
            curve_loops.append(gmsh.model.geo.addCurveLoop(lines))
        gmsh.model.geo.addPlaneSurface(curve_loops)
        gmsh.model.geo.synchronize()
        for line in line_endpoints:
            gmsh.model.mesh.setTransfiniteCurve(line, 2)
        # A small coarse cell next to a tiny envelope corner grows smoothly
        # into the surrounding near field. Fixed huge mesh sizes instead
        # create long slivers which no tensor mapper can repair.
        local_size = {}
        for a, b in line_endpoints.values():
            size = float(np.linalg.norm(points[b]-points[a]))
            local_size[a] = min(local_size.get(a, np.inf), size)
            local_size[b] = min(local_size.get(b, np.inf), size)
        size_fields = []
        for node, vertex in vertices.items():
            distance = gmsh.model.mesh.field.add('Distance')
            gmsh.model.mesh.field.setNumbers(distance, 'NodesList', [vertex])
            field = gmsh.model.mesh.field.add('MathEval')
            gmsh.model.mesh.field.setString(field, 'F', '%.16g + 1.0*F%d' % (local_size[node], distance))
            size_fields.append(field)
        minimum = gmsh.model.mesh.field.add('Min')
        gmsh.model.mesh.field.setNumbers(minimum, 'FieldsList', size_fields)
        gmsh.model.mesh.field.setAsBackgroundMesh(minimum)
        gmsh.model.mesh.generate(2)
        node_tags, xyz, _ = gmsh.model.mesh.getNodes()
        xy = np.asarray(xyz).reshape(-1, 3)[:, :2]
        tag_to_global = {}
        for node, vertex in vertices.items():
            tags, _, _ = gmsh.model.mesh.getNodes(0, vertex)
            if len(tags) != 1:
                raise ValueError('ICEM coarse topology: lost a boundary vertex')
            tag_to_global[int(tags[0])] = int(node)
        result_points = list(np.asarray(points).tolist())
        for tag, coordinate in zip(node_tags, xy):
            if int(tag) not in tag_to_global:
                tag_to_global[int(tag)] = len(result_points)
                result_points.append(coordinate.tolist())
        for line in line_endpoints:
            tags, _, _ = gmsh.model.mesh.getNodes(1, line)
            if len(tags):
                raise ValueError('ICEM coarse topology: unexpected boundary subdivision on %s (%d nodes)'
                                 % (line_endpoints[line], len(tags)))
        types, _, connectivity = gmsh.model.mesh.getElements(2)
        triangles = []
        for typ, conn in zip(types, connectivity):
            if int(typ) != 2:
                raise ValueError('ICEM coarse topology requires linear triangles')
            triangles.extend([[tag_to_global[int(t)] for t in tri]
                              for tri in np.asarray(conn).reshape(-1, 3)])
        return np.asarray(result_points), np.asarray(triangles, dtype=int)
    finally:
        gmsh.model.remove()
        if not was_initialized:
            gmsh.finalize()


def _edge_counts(points, triangles, boundary, chord, branch_fraction=.05):
    """Solve parity and three strict triangle inequalities globally."""
    from scipy.optimize import milp, Bounds, LinearConstraint
    from scipy.sparse import lil_matrix
    edges = sorted({_key(a, b) for tri in triangles for a, b in zip(tri, np.roll(tri, -1))})
    index = {edge: i for i, edge in enumerate(edges)}
    n = len(edges)
    boundary_maximum = max((len(ids)-1)//2 for ids in boundary.values())
    lower, upper, target = np.full(n, 4.), np.full(n, max(256., boundary_maximum)), np.empty(n)
    for i, edge in enumerate(edges):
        length = np.linalg.norm(points[edge[1]]-points[edge[0]])
        target[i] = max(8., min(64., np.ceil(8*np.sqrt(length/chord))))
        if edge in boundary:
            count = len(boundary[edge])-1
            if count % 2:
                raise ValueError('ICEM count solver: boundary count parity was lost')
            lower[i] = upper[i] = count//2
            target[i] = count//2
    # Half-counts are integral, so every full edge is even. For each curved
    # triangle, the three branches (A+B-C)/2 etc must contain >=2 cells.
    differences = []
    boundary_splits = []
    for face in triangles:
        if len(face) == 3:
            positions = [index[_key(a, b)] for a, b in zip(face, np.roll(face, -1))]
            differences.extend((positions[i], positions[(i+1)%3]) for i in range(3))
            for k, (a, b) in enumerate(zip(face, np.roll(face, -1))):
                edge = _key(a, b)
                if edge not in boundary:
                    continue
                ids = boundary[edge] if a < b else boundary[edge][::-1]
                arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points[ids], axis=0), axis=1))]
                low = max(2, int(np.searchsorted(arc, .2*arc[-1])))
                high = min(len(ids)-3, int(np.searchsorted(arc, .8*arc[-1])))
                if low <= high:
                    boundary_splits.append((positions[k], positions[(k+1)%3], positions[(k+2)%3], low, high))
    variable_count = 2*n+len(differences)
    constraints = lil_matrix((sum(6 if len(face) == 3 else 2 for face in triangles)
                              +2*n+2*len(differences)+len(boundary_splits), variable_count))
    bounds_low = np.full(constraints.shape[0], -np.inf)
    bounds_high = np.full(constraints.shape[0], np.inf)
    row = 0
    for tri in triangles:
        positions = [index[_key(a, b)] for a, b in zip(tri, np.roll(tri, -1))]
        if len(tri) == 3:
            for k in range(3):
                constraints[row, positions] = 1.
                constraints[row, positions[k]] = -1.
                bounds_low[row] = 2.
                row += 1
            for k in range(3):
                constraints[row, positions] = 1.-branch_fraction
                constraints[row, positions[k]] = -1.-branch_fraction
                bounds_low[row] = 0.
                row += 1
        else:
            for first, last in ((0, 2), (1, 3)):
                constraints[row, positions[first]] = 1.
                constraints[row, positions[last]] = -1.
                bounds_low[row] = bounds_high[row] = 0.
                row += 1
    for i in range(n):
        constraints[row, i] = 1.; constraints[row, n+i] = -1.
        bounds_high[row] = target[i]; row += 1
        constraints[row, i] = -1.; constraints[row, n+i] = -1.
        bounds_high[row] = -target[i]; row += 1
    for k, (first, last) in enumerate(differences):
        constraints[row, first] = 1.; constraints[row, last] = -1.
        constraints[row, 2*n+k] = -1.; bounds_high[row] = 0.; row += 1
        constraints[row, first] = -1.; constraints[row, last] = 1.
        constraints[row, 2*n+k] = -1.; bounds_high[row] = 0.; row += 1
    for current, following, previous, low, high in boundary_splits:
        constraints[row, current] = 1.; constraints[row, following] = 1.
        constraints[row, previous] = -1.
        bounds_low[row], bounds_high[row] = low, high
        row += 1
    objective = np.r_[np.full(n, .005), np.full(n, .1), np.ones(len(differences))]
    solution = milp(objective, integrality=np.r_[np.ones(n), np.zeros(variable_count-n)],
                    bounds=Bounds(np.r_[lower, np.zeros(variable_count-n)],
                                  np.r_[upper, np.full(variable_count-n, np.inf)]),
                    constraints=LinearConstraint(constraints.tocsr(), bounds_low, bounds_high),
                    options={'time_limit': 20.})
    if solution.x is None or not solution.success:
        raise ValueError('ICEM count solver: incompatible coarse boundary counts: '+str(solution.message))
    return {edge: 2*int(round(solution.x[i])) for i, edge in enumerate(edges)}, dict(
        status=str(solution.message), edges=n, objective=float(solution.fun),
        minimum_branch_fraction=float(branch_fraction))


def _pair_triangles(points, triangles, boundary):
    """Prefer convex coarse quadrilaterals, especially across narrow gaps."""
    owners = {}
    for i, tri in enumerate(triangles):
        for a, b in zip(tri, np.roll(tri, -1)):
            owners.setdefault(_key(a, b), []).append(i)
    candidates = []
    for edge, adjacent in owners.items():
        if len(adjacent) != 2:
            continue
        i, j = adjacent
        directed = []
        for tri in (triangles[i], triangles[j]):
            directed.extend((int(a), int(b)) for a, b in zip(tri, np.roll(tri, -1))
                            if _key(a, b) != edge)
        successor = dict(directed)
        start = directed[0][0]; loop = [start]
        for _ in range(3):
            loop.append(successor[loop[-1]])
        if successor[loop[-1]] != start or len(set(loop)) != 4:
            continue
        cr, q = _cross_quality(points[np.asarray(loop)])
        quality = float(q.min())
        if np.any(cr <= 0) or quality < .12:
            continue
        sides = [_key(a, b) for a, b in zip(loop, np.roll(loop, -1))]
        compatible = all(not (sides[a] in boundary and sides[b] in boundary)
                         or len(boundary[sides[a]]) == len(boundary[sides[b]])
                         for a, b in ((0, 2), (1, 3)))
        if compatible:
            candidates.append((quality, i, j, loop))
    used, paired = set(), []
    for quality, i, j, loop in sorted(candidates, reverse=True):
        if i not in used and j not in used:
            used.update((i, j)); paired.append((loop, (i, j), quality))
    return paired, [i for i in range(len(triangles)) if i not in used]


def _kernel_center(boundary, central_triangle=None):
    """A center visible from every segment of a physical curved triangle."""
    from scipy.optimize import linprog
    origin = boundary.mean(axis=0)
    scale = max(float(np.ptp(boundary, axis=0).max()), 1e-300)
    boundary = (boundary-origin)/scale
    if central_triangle is not None:
        central_triangle = (central_triangle-origin)/scale
    edge = np.roll(boundary, -1, axis=0)-boundary
    length = np.linalg.norm(edge, axis=1)
    good = length > 0
    edge, boundary, length = edge[good], boundary[good], length[good]
    # cross(edge, center-a) >= r*|edge|.
    unit = edge/length[:, None]
    matrix = np.column_stack((unit[:, 1], -unit[:, 0], np.ones(len(unit))))
    rhs = unit[:, 1]*boundary[:, 0]-unit[:, 0]*boundary[:, 1]
    if central_triangle is not None:
        central_edges = np.roll(central_triangle, -1, axis=0)-central_triangle
        central_unit = central_edges/np.linalg.norm(central_edges, axis=1)[:, None]
        matrix = np.vstack((matrix, np.column_stack((central_unit[:, 1], -central_unit[:, 0],
                                                     np.ones(3)))))
        rhs = np.r_[rhs, central_unit[:, 1]*central_triangle[:, 0]
                    -central_unit[:, 0]*central_triangle[:, 1]]
    result = linprog((0., 0., -1.), A_ub=matrix, b_ub=rhs,
                     bounds=((None, None), (None, None), (0., None)), method='highs',
                     options={'primal_feasibility_tolerance': 1e-9,
                              'dual_feasibility_tolerance': 1e-9})
    if not result.success or result.x[2] <= 1e-13:
        raise ValueError('ICEM curved triangle has no positive visibility kernel')
    return origin+scale*result.x[:2], float(scale*result.x[2])


def _coons(bottom, right, top, left, parameterization='uniform'):
    """Sides all point in increasing logical coordinates."""
    ni, nj = len(bottom)-1, len(left)-1
    def arc(values):
        result = np.r_[0., np.cumsum(np.linalg.norm(np.diff(values, axis=0), axis=1))]
        return result/result[-1]
    if parameterization == 'arcs':
        u = .5*(arc(bottom)+arc(top))
        v = .5*(arc(left)+arc(right))
    elif parameterization == 'adjacent':
        u, v = arc(bottom), arc(left)
    else:
        u, v = np.linspace(0., 1., ni+1), np.linspace(0., 1., nj+1)
    u = u[None, :, None]; v = v[:, None, None]
    a, b, c, d = bottom[0], bottom[-1], top[-1], top[0]
    bilinear = (1-u)*(1-v)*a+u*(1-v)*b+u*v*c+(1-u)*v*d
    result = ((1-v)*bottom[None]+v*top[None]
              +(1-u)*left[:, None]+u*right[:, None]-bilinear)
    result[0] = bottom; result[-1] = top
    result[:, 0] = left; result[:, -1] = right
    return result


def _graded_line(a, b, count, first=None, last=None):
    """Positive endpoint-controlled spacing along a shared straight edge."""
    length = float(np.linalg.norm(b-a))
    if count < 3 or (first is None and last is None):
        parameter = np.linspace(0., 1., count+1)
    else:
        h0 = min(length/count, first) if first is not None else length/count
        h1 = min(length/count, last) if last is not None else length/count
        h0 = max(h0, 1e-12*length); h1 = max(h1, 1e-12*length)
        t = np.linspace(0., 1., count)
        logarithm = (1-t)*np.log(h0)+t*np.log(h1)
        arch = 4*t*(1-t)
        low, high = -100., 100.
        for _ in range(60):
            value = .5*(low+high)
            total = np.exp(np.clip(logarithm+value*arch, -700, 700)).sum()
            if total > length:
                high = value
            else:
                low = value
        weights = np.exp(logarithm+.5*(low+high)*arch)
        parameter = np.r_[0., np.cumsum(weights)/weights.sum()]
        parameter[-1] = 1.
    return a[None]+parameter[:, None]*(b-a)[None]


def _harmonic_grid(xy):
    """Smooth interior coordinates while keeping all shared sides exact."""
    from scipy.sparse import diags, eye, kron
    from scipy.sparse.linalg import spsolve
    nj, ni = np.asarray(xy.shape[:2])-2
    if ni < 1 or nj < 1:
        return xy
    horizontal = diags((-np.ones(ni-1), 2*np.ones(ni), -np.ones(ni-1)), (-1, 0, 1))
    vertical = diags((-np.ones(nj-1), 2*np.ones(nj), -np.ones(nj-1)), (-1, 0, 1))
    matrix = kron(eye(nj), horizontal)+kron(vertical, eye(ni))
    rhs = np.zeros((nj, ni, 2))
    rhs[0] += xy[0, 1:-1]; rhs[-1] += xy[-1, 1:-1]
    rhs[:, 0] += xy[1:-1, 0]; rhs[:, -1] += xy[1:-1, -1]
    result = xy.copy()
    result[1:-1, 1:-1] = spsolve(matrix.tocsr(), rhs.reshape(-1, 2)).reshape(nj, ni, 2)
    return result


def _radial_parameters(first_height, length, far_size, growth):
    """Geometric farfield rows matching the adjacent nearfield height."""
    first = min(.1, max(1e-12, first_height/length))
    limit = 1.+max(.02, float(growth))
    for count in range(8, 1025):
        if count*first >= 1.:
            parameter = np.linspace(0., 1., count+1)
            ratio = 1.
        else:
            low, high = 1., 4.
            for _ in range(60):
                ratio = .5*(low+high)
                exponent = count*np.log(ratio)
                numerator = exponent if exponent > 700 else np.log(np.expm1(exponent))
                log_total = np.log(first)+numerator-np.log(np.expm1(np.log(ratio)))
                if log_total > 0.:
                    high = ratio
                else:
                    low = ratio
            ratio = .5*(low+high)
            weights = ratio**np.arange(count)
            parameter = np.r_[0., np.cumsum(weights)/weights.sum()]
            parameter[-1] = 1.
        terminal = length*(parameter[-1]-parameter[-2])
        if ratio <= limit*(1+1e-12) and terminal <= far_size*(1+1e-12):
            return parameter, ratio
    raise ValueError('ICEM farfield controls require more than 1024 radial rows')


def _capped_radial_parameters(first_height, length, far_size, growth):
    """Use a growing region followed by constant-size cells at the cap."""
    first = min(first_height, far_size, length/8)
    limit = 1. + max(.02, float(growth))
    exponent = np.arange(1024)
    log_first, log_cap = np.log(first), np.log(far_size)

    def heights(ratio, count):
        return np.exp(np.minimum(log_first + np.log(ratio)*exponent[:count], log_cap))

    count = max(8, int(np.searchsorted(np.cumsum(heights(limit, 1024)), length)) + 1)
    if count > 1024:
        raise ValueError('Внешней области требуется больше 1024 рядов')
    low, high = 1., limit
    for _ in range(55):
        ratio = .5*(low+high)
        if heights(ratio, count).sum() < length:
            low = ratio
        else:
            high = ratio
    weights = heights(high, count)
    parameter = np.r_[0., np.cumsum(weights)/weights.sum()]
    parameter[-1] = 1.
    return parameter, high


def _planned_exterior_cells(faces, counts):
    """Count tensor cells without allocating a single mapped grid."""
    result = 0
    for face in faces:
        sides = [counts[_key(a,b)] for a,b in zip(face, np.roll(face,-1))]
        if len(sides) == 4:
            result += sides[0]*sides[1]
        else:
            a,b,c = sides
            i,j,k = (a+b-c)//2, (b+c-a)//2, (c+a-b)//2
            result += i*j+j*k+k*i
    return result


def _fill_triangle(points, triangle, edge_ids, counts, minimum_branch=2):
    """Create three tensor grids with unequal, compatible edge counts."""
    def oriented(a, b):
        values = edge_ids[_key(a, b)]
        return values if a < b else values[::-1]
    sides = [oriented(a, b) for a, b in zip(triangle, np.roll(triangle, -1))]
    A, B, C = [len(side)-1 for side in sides]
    # Split lengths measured along AB, BC, CA respectively.
    split = [(A+B-C)//2, (B+C-A)//2, (C+A-B)//2]
    if min(split) < minimum_branch:
        raise ValueError('ICEM tensor triangle has a collapsed integer branch')
    physical = np.asarray(points)
    perimeter = np.concatenate([physical[side[:-1]] for side in sides])
    middle = [side[k] for side, k in zip(sides, split)]
    center, kernel_radius = _kernel_center(perimeter, physical[middle])
    # A spoke from an edge midpoint to the center has as many intervals as
    # the first half of the *next* edge, by opposite-side compatibility.
    spoke_counts = [split[1], split[2], split[0]]
    def quality(xy):
        _, q = _cross_quality(np.stack((xy[:-1, :-1], xy[:-1, 1:],
                                        xy[1:, 1:], xy[1:, :-1]), axis=-2))
        return float(q.min())

    def mapped(candidate_center, repair=False):
        spoke_xy = []
        for side, position, mid, n in zip(sides, split, middle, spoke_counts):
            local = physical[side[position-1:position+2]]
            first_step = float(np.min(np.linalg.norm(np.diff(local, axis=0), axis=1)))
            spoke_xy.append(_graded_line(physical[mid], candidate_center, n, first_step))
        coordinates, minimum = [], 1.
        for k in range(3):
            bottom = physical[sides[k][:split[k]+1]]
            left = physical[sides[(k-1)%3][split[(k-1)%3]:][::-1]]
            right, top = spoke_xy[k], spoke_xy[(k-1)%3]
            choices = [_coons(bottom, right, top, left, p)
                       for p in ('uniform', 'arcs', 'adjacent')]
            values = [quality(xy) for xy in choices]
            winner = int(np.argmax(values)); xy, best = choices[winner], values[winner]
            if repair and best < .15:
                candidate = _harmonic_grid(xy); value = quality(candidate)
                if value > best:
                    xy, best = candidate, value
            if repair and best <= 0:
                try:
                    from .icem_radial import best_radial_grid
                except ImportError:
                    from icem_radial import best_radial_grid
                candidate = best_radial_grid(bottom, right, top, left)
                if candidate is not None:
                    value = quality(candidate)
                    if value > best:
                        xy, best = candidate, value
            minimum = min(minimum, best); coordinates.append(xy)
        return minimum, coordinates, spoke_xy

    best, coordinates, spoke_coordinates = mapped(center, True)
    if best < .2:
        central = physical[middle]
        candidates = [central.mean(axis=0)]
        for weight in (.2, .4, .6, .8):
            for vertex in range(3):
                candidates.append(weight*central[vertex]+.5*(1-weight)
                                  *(central[(vertex+1)%3]+central[(vertex+2)%3]))
        edge = np.roll(perimeter, -1, axis=0)-perimeter
        for candidate_center in candidates:
            delta = candidate_center-perimeter
            visibility = edge[:, 0]*delta[:, 1]-edge[:, 1]*delta[:, 0]
            if np.any(visibility <= 0):
                continue
            value, xy, spokes_xy = mapped(candidate_center)
            if value > best:
                center, best = candidate_center, value
                coordinates, spoke_coordinates = xy, spokes_xy
    if best <= 0 or not np.isfinite(best):
        raise ValueError('ICEM curved Coons patch folds: min corner sine %.6g' % best)
    grids = []
    # Install a single shared center and each spoke once after the geometry
    # has passed all corner checks. The caller can retry without mutations.
    center_id = len(points); points.append(center.tolist())
    spokes = []
    for mid, xy in zip(middle, spoke_coordinates):
        ids = np.empty(len(xy), dtype=int); ids[0] = mid; ids[-1] = center_id
        ids[1:-1] = np.arange(len(points), len(points)+len(xy)-2)
        points.extend(xy[1:-1].tolist()); spokes.append(ids)
    for k, xy in enumerate(coordinates):
        grid = np.empty(xy.shape[:2], dtype=int)
        grid[0] = sides[k][:split[k]+1]
        grid[:, 0] = sides[(k-1)%3][split[(k-1)%3]:][::-1]
        grid[:, -1] = spokes[k]
        grid[-1] = spokes[(k-1)%3]
        count = (grid.shape[0]-2)*(grid.shape[1]-2)
        grid[1:-1, 1:-1] = np.arange(len(points), len(points)+count).reshape(grid[1:-1, 1:-1].shape)
        points.extend(xy[1:-1, 1:-1].reshape(-1, 2).tolist())
        grids.append(grid)
    return grids, kernel_radius


def _fill_quad(points, face, edge_ids):
    def oriented(a, b):
        ids = edge_ids[_key(a, b)]
        return ids if a < b else ids[::-1]
    a, b, c, d = map(int, face)
    bottom_ids, right_ids = oriented(a, b), oriented(b, c)
    top_ids, left_ids = oriented(d, c), oriented(a, d)
    if len(bottom_ids) != len(top_ids) or len(left_ids) != len(right_ids):
        raise ValueError('ICEM paired quadrilateral has incompatible opposite counts')
    coordinates = np.asarray(points)
    sides = tuple(coordinates[ids] for ids in (bottom_ids, right_ids, top_ids, left_ids))
    best, xy = -np.inf, None
    for parameterization in ('uniform', 'arcs', 'adjacent'):
        candidate = _coons(*sides, parameterization)
        _, quality = _cross_quality(np.stack((candidate[:-1, :-1], candidate[:-1, 1:],
                                               candidate[1:, 1:], candidate[1:, :-1]), axis=-2))
        value = float(quality.min())
        if value > best:
            best, xy = value, candidate
        if value > .3:
            break
    if best <= 0:
        candidate = _harmonic_grid(xy)
        _, quality = _cross_quality(np.stack((candidate[:-1, :-1], candidate[:-1, 1:],
                                               candidate[1:, 1:], candidate[1:, :-1]), axis=-2))
        if quality.min() > best:
            best, xy = float(quality.min()), candidate
    if best <= 0:
        try:
            from .icem_radial import best_radial_grid
        except ImportError:
            from icem_radial import best_radial_grid
        candidate = best_radial_grid(*sides)
        if candidate is not None:
            xy = candidate
            _, quality = _cross_quality(np.stack((candidate[:-1, :-1], candidate[:-1, 1:],
                                                   candidate[1:, 1:], candidate[1:, :-1]), axis=-2))
            best = float(quality.min())
    if best <= 0 or not np.isfinite(best):
        raise ValueError('ICEM paired curved quadrilateral folds: min corner sine %.6g' % best)
    grid = np.empty(xy.shape[:2], dtype=int)
    grid[0], grid[-1], grid[:, 0], grid[:, -1] = bottom_ids, top_ids, left_ids, right_ids
    number = (grid.shape[0]-2)*(grid.shape[1]-2)
    grid[1:-1, 1:-1] = np.arange(len(points), len(points)+number).reshape(grid[1:-1, 1:-1].shape)
    points.extend(xy[1:-1, 1:-1].reshape(-1, 2).tolist())
    return grid


def _split_paired_face(points, face, edge_ids, counts, minimum_branch, max_cells):
    """Try two curved triangles while retaining the four mapped interfaces."""
    from ._cblock_closed import _segments_cross

    a, b, c, d = map(int, face)
    ni, nj = counts[_key(a, b)], counts[_key(b, c)]
    # The new common diagonal must satisfy the triangle inequalities with
    # even counts on both halves and leave room for each of the three grids.
    first_count = abs(ni-nj)+2*minimum_branch
    last_count = ni+nj-2*minimum_branch
    diagonal_counts = dict.fromkeys((
        max(first_count, min(last_count, 2*round(np.hypot(ni, nj)/2))),
        (first_count+last_count)//4*2, first_count))
    sides = dict(edge_ids)
    trial_counts = dict(counts)
    initial = len(points)
    for diagonal, triangles in (((a,c), ((a,b,c), (a,c,d))),
                                ((b,d), ((b,c,d), (b,d,a)))):
        key = _key(*diagonal)
        if key in edge_ids:
            continue
        start, end = key
        sides[key] = np.array(key)
        loops = []
        for triangle in triangles:
            perimeter = []
            for first, second in zip(triangle, np.roll(triangle, -1)):
                ids = sides[_key(first, second)]
                perimeter.extend(ids[:-1] if first < second else ids[:0:-1])
            loops.append(np.asarray([points[node] for node in perimeter]))
        if any(_segments_cross(loop) for loop in loops):
            continue
        for count in diagonal_counts:
            if not first_count <= count <= last_count:
                continue
            trial_counts[key] = count
            amount = _planned_exterior_cells(triangles, trial_counts)
            if amount > max_cells:
                continue
            coords = _graded_line(np.asarray(points[start]), np.asarray(points[end]), count)
            sides[key] = np.r_[start, np.arange(initial, initial+count-1), end]
            points.extend(coords[1:-1].tolist())
            try:
                first, first_radius = _fill_triangle(points, triangles[0], sides,
                                                      trial_counts, minimum_branch)
                second, second_radius = _fill_triangle(points, triangles[1], sides,
                                                        trial_counts, minimum_branch)
            except ValueError:
                del points[initial:]
                continue
            return first+second, min(first_radius, second_radius), amount
    raise ValueError('no valid diagonal mapping within the cell budget')


def build_multi_icem(elements, *, chord=1., re=1e6, yplus=1., ratio=1.2,
                     bl_thickness=None, far_radius=10., far_size=8., surf_ratio=1.,
                     wakes=None, wake_size=.01, slot_size=None, verbose=False,
                     growth=.25, wake_block=1., wake_h1_growth=None,
                     cell_limit=None, layer_builder=None, arc_nodes=64, layer_count=0, **unused):
    """Build a small automatic multiblock mesh for separated layer envelopes."""
    from aero2d._structured_refine import _stable_mesh, finalize_blocks
    if len(elements) < 1:
        raise ValueError('ICEM envelope blocking requires at least one element')
    if ratio <= 1. or min(chord, re, yplus, far_radius, surf_ratio) <= 0:
        raise ValueError('ICEM blocking requires positive dimensions and growth > 1')
    thickness = .006*chord if bl_thickness is None else float(bl_thickness)
    # Existing surface-size convention: surf_ratio=1 requests about 100 cells
    # per unit chord, refined additionally where the supplied geometry needs it.
    surface_size = .01*chord*surf_ratio if slot_size is None else float(slot_size)*surf_ratio
    layer_cache = unused.pop('_layer_cache', None)
    retry = int(unused.pop('_retry', 0))
    extras = unused.pop('_coarse_extra', {})
    skeleton_cache = unused.pop('_skeleton_cache', None)
    excluded_diagonals = unused.pop('_excluded_diagonals', frozenset())
    pairing_retries = int(unused.pop('_pairing_retries', 0))
    if layer_cache is None:
        from .contour_checks import check_contours
        check_contours(elements)
        make_layers = _layers if layer_builder is None else layer_builder
        options = dict(layer_count=layer_count) if layer_count else {}
        layer_cache = make_layers(elements, chord, re, yplus, ratio, thickness, surface_size,
                                  wake_block, wake_size, wake_h1_growth, **options)
    layers, source_blocks, outlines, h0, raw = layer_cache
    blocks = [dict(block) for block in source_blocks]
    base_points = np.asarray(layers.nodes)
    boundary, loops, corner_report = {}, [], []
    source_loops = [outline[::2] for outline in outlines]
    coarse_sets = [_coarse_indices(base_points[loop], max_arc_nodes=arc_nodes) for loop in source_loops]
    coarse_sets = [np.asarray(sorted(set(map(int, indices)) | set(extras.get(body, ()))), dtype=int)
                   for body, indices in enumerate(coarse_sets)]
    coarse_sets = _separate_coarse_loops(base_points, source_loops, coarse_sets)
    for outline, coarse in zip(outlines, coarse_sets):
        # Source-layer edges were doubled. Coarse vertices stay on the source
        # outer ring, so every selected arc has an even count automatically.
        source_ids = outline[::2]
        coarse_ids = source_ids[coarse]
        loops.append(coarse_ids)
        corner_report.append(coarse.tolist())
        n = len(outline)
        for first, last in zip(2*coarse, np.r_[2*coarse[1:], 2*coarse[0]+n]):
            ids = outline[np.arange(first, last+1)%n]
            a, b = int(ids[0]), int(ids[-1])
            boundary[_key(a, b)] = ids if a < b else ids[::-1]
    all_wall = np.concatenate([np.column_stack((e.x, e.y)) for e in elements])
    center = .5*(all_wall.min(axis=0)+all_wall.max(axis=0))
    radius = far_radius*chord
    envelope_points = base_points[np.concatenate(outlines)]
    near_low = envelope_points.min(axis=0)-.45*chord
    near_high = envelope_points.max(axis=0)+.45*chord
    near_corners = np.asarray([[near_low[0], near_low[1]], [near_high[0], near_low[1]],
                               [near_high[0], near_high[1]], [near_low[0], near_high[1]]])
    outer = center + np.asarray([[-radius, -radius], [radius, -radius],
                                 [radius, radius], [-radius, radius]])
    if np.any(near_low <= center-radius) or np.any(near_high >= center+radius):
        raise ValueError('ICEM farfield must contain the nearfield blocking box')
    near_points, near_sides = [], []
    for first, last in zip(near_corners, np.roll(near_corners, -1, axis=0)):
        divisions = max(4, int(np.ceil(np.linalg.norm(last-first)/(.35*chord))))
        ids = np.arange(len(base_points)+len(near_points), len(base_points)+len(near_points)+divisions)
        near_sides.append(ids)
        near_points.extend((first+np.arange(divisions)[:, None]/divisions*(last-first)).tolist())
    near_loop = np.concatenate(near_sides)
    near_sides = [np.r_[side, near_sides[(i+1)%4][0]] for i, side in enumerate(near_sides)]
    points = np.vstack((base_points, np.asarray(near_points), outer))
    outer_ids = np.arange(len(points)-4, len(points))
    # Outer domain is CCW; holes are supplied CCW too because gmsh interprets
    # the first curve loop as exterior and subsequent loops as holes.
    if skeleton_cache is None:
        skeleton_cache = _skeleton(points, [near_loop]+loops, chord, verbose)
    points, triangles = skeleton_cache
    for tri in triangles:
        p = points[tri]
        # The signed 2-D determinant also works with strict 3-D cross APIs.
        u, v = p[1]-p[0], p[2]-p[0]
        if u[0]*v[1]-u[1]*v[0] < 0:
            tri[1], tri[2] = tri[2], tri[1]
    try:
        from .icem_pairing import pair_macros
    except ImportError:
        from icem_pairing import pair_macros
    minimum_side_cells = 2 if min(len(ids)-1 for ids in boundary.values()) < 4 else 8
    minimum_branch = 2
    pairing_options = dict(excluded_diagonals=excluded_diagonals) if excluded_diagonals else {}
    try:
        faces, counts, count_report = pair_macros(points, triangles, boundary, chord,
                                                 min_quad_sine=.12, time_limit=10.,
                                                 min_side_cells=minimum_side_cells, **pairing_options)
    except ValueError:
        if cell_limit is None or minimum_side_cells != 2:
            raise
        # Two short arcs can meet at a convex corner with only two intervals
        # each. Permit a one-cell-wide mapped transition at this junction.
        minimum_branch = 1
        faces, counts, count_report = pair_macros(points, triangles, boundary, chord,
                                                 min_quad_sine=.12, time_limit=10.,
                                                 min_side_cells=2, minimum_branch=1, **pairing_options)
    pair_count = sum(len(face) == 4 for face in faces)
    try:
        balanced, balanced_report = _edge_counts(points, faces, boundary, chord)
        if cell_limit is None or _planned_exterior_cells(faces, balanced) < _planned_exterior_cells(faces, counts):
            counts = balanced
        count_report['balanced_counts'] = balanced_report
    except ValueError:
        pass  # The joint solver already returned a verified feasible count set.
    near_cells = len(layers.cells) + _planned_exterior_cells(faces, counts)
    near_intervals = sum(counts[_key(a,b)] for side in near_sides for a,b in zip(side[:-1],side[1:]))
    if cell_limit is not None and near_cells + 8*near_intervals > cell_limit:
        raise ValueError(f'O-grid: ближние блоки требуют {near_cells:,} ячеек, '
                         f'ещё не менее {8*near_intervals:,} нужно для дальней области. '
                         f'Предел {cell_limit:,}.')
    mutable_points = points.tolist()
    edge_ids = dict(boundary)
    end_sizes = {}
    for edge, ids in boundary.items():
        for node, neighbor in ((int(ids[0]), int(ids[1])), (int(ids[-1]), int(ids[-2]))):
            length = float(np.linalg.norm(points[neighbor]-points[node]))
            end_sizes[node] = min(end_sizes.get(node, np.inf), length)
    far = set()
    for edge, count in counts.items():
        if edge in edge_ids:
            continue
        a, b = edge
        ids = np.empty(count+1, dtype=int); ids[0], ids[-1] = a, b
        ids[1:-1] = np.arange(len(mutable_points), len(mutable_points)+count-1)
        coordinates = _graded_line(points[a], points[b], count, end_sizes.get(a), end_sizes.get(b))
        mutable_points.extend(coordinates[1:-1].tolist()); edge_ids[edge] = ids
    cells = np.asarray(layers.cells).tolist()
    kernels = []
    outer_blocks = 0
    split_pairs = 0
    thin_transitions = minimum_branch == 1
    for ti, tri in enumerate(faces):
        try:
            if len(tri) == 4:
                try:
                    grids, kernel = [_fill_quad(mutable_points, tri, edge_ids)], np.nan
                except ValueError as mapping_error:
                    if cell_limit is None:
                        raise
                    previous_cells = _planned_exterior_cells([tri], counts)
                    remaining = cell_limit-near_cells-8*near_intervals+previous_cells
                    try:
                        grids, kernel, mapped_cells = _split_paired_face(
                            mutable_points, tri, edge_ids, counts, 1, remaining)
                    except ValueError:
                        raise mapping_error from None
                    near_cells += mapped_cells-previous_cells
                    split_pairs += 1
                    thin_transitions = True
            else:
                if minimum_branch == 2:
                    grids, kernel = _fill_triangle(mutable_points, tri, edge_ids, counts)
                else:
                    grids, kernel = _fill_triangle(mutable_points, tri, edge_ids, counts, minimum_branch)
        except ValueError as error:
            # A coarse curved side can make the corresponding physical
            # triangle non-star-shaped. Add one geometric corner on that
            # side, then rebuild the *coarse* skeleton and its count solution.
            # No fine cells or layer patches become skeleton vertices.
            choices = []
            minimum_arc = 1 if cell_limit is not None and len(tri) == 4 else 2
            for a, b in zip(tri, np.roll(tri, -1)):
                key = _key(a, b)
                if key not in boundary:
                    continue
                ids = boundary[key]
                original = ids[::2]
                if len(original) <= 2*minimum_arc:
                    continue
                curve = base_points[original]
                delta = curve[-1]-curve[0]
                length = np.linalg.norm(delta)
                distance = np.abs(delta[0]*(curve[:, 1]-curve[0, 1])
                                  -delta[1]*(curve[:, 0]-curve[0, 0]))/max(length, 1e-300)
                position = 1+int(np.argmax(distance[1:-1]))
                if distance[position] <= 1e-12*chord:
                    position = len(original)//2
                position = max(minimum_arc, min(len(original)-1-minimum_arc, position))
                for body, loop in enumerate(source_loops):
                    found = np.flatnonzero(loop == original[position])
                    if len(found):
                        choices.append((float(distance[position]), body, int(found[0])))
            next_skeleton, next_exclusions = None, frozenset()
            extra = extras
            if choices and retry < 16:
                _, body, index = max(choices)
                extra = {body: list(indices) for body, indices in extras.items()}
                extra.setdefault(body, []).append(index)
            elif cell_limit is not None and len(tri) == 4 and pairing_retries < 4:
                folded_vertices = set(tri)
                for first, second in count_report['selection']['selected_pairs']:
                    left, right = set(triangles[first]), set(triangles[second])
                    if left | right == folded_vertices:
                        diagonal = _key(*(left & right))
                        next_skeleton = skeleton_cache
                        next_exclusions = excluded_diagonals | {diagonal}
                        break
            if extra is not extras or next_skeleton is not None:
                del mutable_points, cells, edge_ids, blocks
                return build_multi_icem(elements, chord=chord, re=re, yplus=yplus, ratio=ratio,
                    bl_thickness=bl_thickness, far_radius=far_radius, far_size=far_size,
                    surf_ratio=surf_ratio, wakes=wakes, wake_size=wake_size, slot_size=slot_size,
                    verbose=verbose, growth=growth, wake_block=wake_block,
                    wake_h1_growth=wake_h1_growth, _layer_cache=layer_cache,
                    _coarse_extra=extra, _retry=retry+int(extra is not extras), cell_limit=cell_limit,
                    _skeleton_cache=next_skeleton, _excluded_diagonals=next_exclusions,
                    _pairing_retries=pairing_retries+int(next_skeleton is not None),
                    layer_builder=layer_builder, arc_nodes=arc_nodes, layer_count=layer_count)
            if cell_limit is not None:
                raise ValueError(f'O-grid: переходный блок {ti+1} складывается. '
                                 'Перестроить его при заданных параметрах не удалось. '
                                 f'Подробности: {error}') from None
            raise ValueError('ICEM coarse face %d %s: %s' % (ti, list(tri), error)) from None
        kernels.append(kernel)
        for qi, grid in enumerate(grids):
            local = _corners(grid)
            cell_ids = np.arange(len(cells), len(cells)+local.shape[0]*local.shape[1]).reshape(local.shape[:2])
            cells.extend(local.reshape(-1, 4).tolist())
            kind = 'outer' if min(grid.shape) >= 3 else 'transition'
            blocks.append(dict(name='exterior %d.%d' % (ti+1, qi+1), kind=kind, body=-1,
                               node_ids=grid, cell_ids=cell_ids, coarse_triangle=ti))
            outer_blocks += 1
    # Four large trapezoidal blocks continue the near box to the requested
    # farfield. Each complete inner side concatenates several coarse-skeleton
    # edges, so every shared fine node is retained exactly.
    near_boundary_nodes = np.unique(np.concatenate([
        edge_ids[_key(a, b)] for side in near_sides for a, b in zip(side[:-1], side[1:])]))
    cells_array = np.asarray(cells, dtype=int)
    near_mask = np.zeros(len(mutable_points), dtype=bool); near_mask[near_boundary_nodes] = True
    boundary_cell_nodes = near_mask[cells_array]
    local = np.asarray(mutable_points)[cells_array]
    delta = np.roll(local, -1, axis=1)-local
    edge_length = np.linalg.norm(delta, axis=2)
    at_boundary = boundary_cell_nodes & np.roll(boundary_cell_nodes, -1, axis=1)
    at_boundary &= (np.abs(delta[..., 0]) < 1e-12*chord) | (np.abs(delta[..., 1]) < 1e-12*chord)
    relative = local-local[:, :1]
    following = np.roll(relative, -1, axis=1)
    area = .5*np.sum(relative[..., 0]*following[..., 1]-relative[..., 1]*following[..., 0], axis=1)
    height_samples = np.broadcast_to(area[:, None], edge_length.shape)[at_boundary]/edge_length[at_boundary]
    near_height = float(np.median(height_samples))
    maximum_length = float(max(np.linalg.norm(points[far_id]-points[side[0]])
                               for side, far_id in zip(near_sides, outer_ids)))
    radial_distribution = _radial_parameters if cell_limit is None else _capped_radial_parameters
    radial_parameter, far_growth = radial_distribution(near_height, maximum_length, far_size*chord, growth)
    radial_count = len(radial_parameter)-1
    planned_cells = near_cells + radial_count*near_intervals
    if cell_limit is not None and planned_cells > cell_limit:
        raise ValueError(f'O-grid: план {planned_cells:,} ячеек превышает предел {cell_limit:,}. '
                         f'Ближняя область {near_cells:,}, дальняя {radial_count*near_intervals:,}.')
    corner_connectors = []
    for corner, far_id in zip([side[0] for side in near_sides], outer_ids):
        xy = points[corner][None]+radial_parameter[:, None]*(points[far_id]-points[corner])[None]
        ids = np.empty(radial_count+1, dtype=int); ids[0], ids[-1] = corner, far_id
        ids[1:-1] = np.arange(len(mutable_points), len(mutable_points)+radial_count-1)
        mutable_points.extend(xy[1:-1].tolist()); corner_connectors.append(ids)
    for side_index, side in enumerate(near_sides):
        inner_parts = []
        for a, b in zip(side[:-1], side[1:]):
            ids = edge_ids[_key(a, b)]
            inner_parts.append(ids[:-1] if a < b else ids[:0:-1])
        inner_ids = np.r_[np.concatenate(inner_parts), side[-1]]
        inner_xy = np.asarray(mutable_points)[inner_ids]
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(inner_xy, axis=0), axis=1))]
        u = arc/arc[-1]
        a, b = outer_ids[side_index], outer_ids[(side_index+1)%4]
        outer_xy = points[a]+u[:, None]*(points[b]-points[a])
        grid = np.empty((radial_count+1, len(inner_ids)), dtype=int)
        grid[0] = inner_ids
        grid[:, 0] = corner_connectors[side_index]
        grid[:, -1] = corner_connectors[(side_index+1)%4]
        grid[-1, 1:-1] = np.arange(len(mutable_points), len(mutable_points)+len(inner_ids)-2)
        mutable_points.extend(outer_xy[1:-1].tolist())
        xy = ((1-radial_parameter[:, None, None])*inner_xy[None]
              +radial_parameter[:, None, None]*outer_xy[None])
        amount = (radial_count-1)*(len(inner_ids)-2)
        grid[1:-1, 1:-1] = np.arange(len(mutable_points), len(mutable_points)+amount).reshape(grid[1:-1, 1:-1].shape)
        mutable_points.extend(xy[1:-1, 1:-1].reshape(-1, 2).tolist())
        # The annular cells lie on the right side of the CCW inner contour.
        grid = grid[:, ::-1].copy()
        local = _corners(grid)
        cell_ids = np.arange(len(cells), len(cells)+local.shape[0]*local.shape[1]).reshape(local.shape[:2])
        cells.extend(local.reshape(-1, 4).tolist())
        blocks.append(dict(name='farfield side %d' % (side_index+1), kind='outer', body=-1,
                           node_ids=grid, cell_ids=cell_ids))
        outer_blocks += 1
        far.update(_key(a, b) for a, b in zip(grid[-1, :-1], grid[-1, 1:]))
    wall = {_key(a, b): int(body) for (a, b), body in zip(
        layers.face_nodes[layers.face_tag == 1], layers.face_body[layers.face_tag == 1])}
    mesh = _stable_mesh(np.asarray(mutable_points), cells, wall, far, elements)
    before_merging = len(blocks)
    if cell_limit is not None:
        from ._structured_refine import merge_outer_blocks
        wall_count = len(source_blocks)
        # Combine complete matching sides only in the near field. Four
        # farfield blocks and both periodic wall rings stay distinct.
        blocks = (blocks[:wall_count]
                  + merge_outer_blocks(blocks[wall_count:-4], max_aspect=8, max_cells=12_000)
                  + blocks[-4:])
        outer_blocks = len(blocks)-wall_count
    if thin_transitions:
        finalize_blocks(mesh, blocks, allow_corner_blocks=True, allow_thin_transitions=True)
    else:
        finalize_blocks(mesh, blocks, allow_corner_blocks=True)
    mesh.structured = True
    mesh.structured_generation = 2
    mesh.all_quad = True
    mesh.generator = 'ICEM-style coarse skeleton multiblock (experimental)'
    mesh.structured_requested_h0 = h0
    mesh.structured_seed_fluid_area = float(mesh.volume.sum())
    if layer_count:
        mesh.wall_layer_counts = tuple(2 * int(source['layers']) for source in raw)
    mesh.icem_report = dict(experimental=True, topology='coarse curved quad/triangle skeleton + four farfield blocks',
                            coarse_triangles=len(triangles), coarse_body_vertices=[len(x) for x in loops],
                            blocks=len(blocks), wall_blocks=len(blocks)-outer_blocks,
                            coarse_quad_pairs=pair_count-split_pairs, outer_blocks=outer_blocks,
                            cells=mesh.n_cells, count_solver=count_report,
                            minimum_kernel_radius=(min(value for value in kernels if np.isfinite(value))
                                                   if any(np.isfinite(value) for value in kernels) else None),
                            first_height=h0,
                            source_nodes=len(layers.nodes),
                            far_rows=radial_count, far_growth=float(far_growth),
                            nearbox_height=near_height,
                            source_layers=[int(s['layers']) for s in raw],
                            coarse_corner_indices=corner_report, mapping_refinements=retry,
                            source_layer_kinds=[('closed O' if s.get('closed_wall') else
                                'blunt C/strip' if s.get('blunt') else 'C') for s in raw],
                            source_layer_fallbacks={str(i+1):str(s['closed_wall_fallback'])
                                for i,s in enumerate(raw) if s.get('closed_wall_fallback')})
    if cell_limit is not None:
        if mesh.n_cells != planned_cells:
            raise AssertionError('Размер сетки не совпал с планом блоков')
        mesh.icem_report.update(cell_limit=cell_limit, planned_cells=planned_cells,
                                layer_cells=len(layers.cells),
                                near_exterior_cells=near_cells-len(layers.cells),
                                far_cells=radial_count*near_intervals,
                                split_quad_pairs=split_pairs,
                                pairing_retries=pairing_retries,
                                blocks_before_merging=before_merging)
    return mesh
