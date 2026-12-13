"""Count-compatible global pairing of a coarse constrained triangulation.

The public entry point is ``pair_macros(points, triangles, boundary, chord)``.
It returns CCW three/four-vertex macro faces, full edge interval counts, and a
small report.  ``boundary`` maps sorted endpoint pairs to their exact, shared
physical node-ID arrays, oriented from the smaller endpoint to the larger.
Only numpy/scipy are needed.  This helper never mutates its inputs.

The selection MILP includes both matching variables and integer half-counts.
Consequently a locally attractive pair cannot force rejection of an otherwise
feasible set of pairs elsewhere.  A second, smaller MILP optimizes counts for
the selected topology.  Curved boundary counts remain exact in both stages.
"""
from __future__ import annotations

import numpy as np


def _key(a, b):
    return tuple(sorted((int(a), int(b))))


def _sines(p):
    incoming = p - np.roll(p, 1, axis=0)
    outgoing = np.roll(p, -1, axis=0) - p
    return (incoming[:, 0]*outgoing[:, 1] - incoming[:, 1]*outgoing[:, 0]) / np.maximum(
        np.linalg.norm(incoming, axis=1)*np.linalg.norm(outgoing, axis=1), 1.e-300)


def _ccw_triangles(points, triangles):
    result = np.asarray(triangles, dtype=int).reshape(-1, 3).copy()
    p = points[result]
    cross = ((p[:, 1, 0]-p[:, 0, 0])*(p[:, 2, 1]-p[:, 0, 1])
             - (p[:, 1, 1]-p[:, 0, 1])*(p[:, 2, 0]-p[:, 0, 0]))
    if np.any(cross == 0):
        raise ValueError('Pairing requires nondegenerate coarse triangles')
    negative = cross < 0
    result[negative] = result[negative][:, [0, 2, 1]]
    return result


def _union_loop(first, second):
    """Boundary cycle of adjacent CCW triangles, retaining actual mesh edges."""
    directed = {}
    for tri in (first, second):
        for a, b in zip(tri, np.roll(tri, -1)):
            key = _key(a, b)
            if key in directed:
                del directed[key]
            else:
                directed[key] = (int(a), int(b))
    if len(directed) != 4:
        return None
    following = {a: b for a, b in directed.values()}
    if len(following) != 4:
        return None
    start = min(following)
    cycle = [start]
    for _ in range(3):
        cycle.append(following[cycle[-1]])
    if following.get(cycle[-1]) != start or len(set(cycle)) != 4:
        return None
    return np.asarray(cycle, dtype=int)


def _physical_corner_quality(points, face, boundary):
    """Corner sine using the physical endpoint tangents of curved sides."""
    incoming, outgoing = [], []
    for a, b in zip(face, np.roll(face, -1)):
        ids = boundary.get(_key(a, b))
        if ids is None:
            delta = points[b]-points[a]
            outgoing.append(delta)
            incoming.append(delta)
        else:
            ids = np.asarray(ids, dtype=int)
            if ids[0] != a:
                ids = ids[::-1]
            if ids[0] != a or ids[-1] != b or len(ids) < 2:
                raise ValueError('Boundary IDs disagree with their endpoint key')
            outgoing.append(points[ids[1]]-points[a])
            incoming.append(points[b]-points[ids[-2]])
    before = np.roll(np.asarray(incoming), 1, axis=0)
    after = np.asarray(outgoing)
    sine = (before[:, 0]*after[:, 1]-before[:, 1]*after[:, 0]) / np.maximum(
        np.linalg.norm(before, axis=1)*np.linalg.norm(after, axis=1), 1.e-300)
    return float(sine.min())


def _candidate_pairs(points, triangles, boundary, min_quad_sine):
    owners = {}
    for ti, tri in enumerate(triangles):
        for a, b in zip(tri, np.roll(tri, -1)):
            owners.setdefault(_key(a, b), []).append(ti)
    candidates = []
    for diagonal, adjacent in sorted(owners.items()):
        if len(adjacent) > 2:
            raise ValueError('Nonmanifold coarse triangulation edge')
        if len(adjacent) != 2 or diagonal in boundary:
            continue
        i, j = adjacent
        face = _union_loop(triangles[i], triangles[j])
        if face is None:
            continue
        coarse_quality = float(_sines(points[face]).min())
        if coarse_quality < min_quad_sine:
            continue
        physical_quality = _physical_corner_quality(points, face, boundary)
        quality = min(coarse_quality, physical_quality)
        if quality < min_quad_sine:
            continue
        candidates.append(dict(triangles=(i, j), vertices=face, diagonal=diagonal,
                               quality=quality, coarse_quality=coarse_quality,
                               physical_corner_quality=physical_quality))
    return candidates, sorted(owners)


def _edge_bounds(points, edges, boundary, chord, min_side_cells):
    n = len(edges)
    largest = max([0]+[(len(ids)-1)//2 for ids in boundary.values()])
    lower = np.full(n, float((min_side_cells+1)//2))
    upper = np.full(n, float(max(256, largest)))
    targets = np.empty(n)
    for i, edge in enumerate(edges):
        length = float(np.linalg.norm(points[edge[1]]-points[edge[0]]))
        targets[i] = max(float((min_side_cells+1)//2), min(64., np.ceil(8*np.sqrt(length/chord))))
        if edge in boundary:
            count = len(boundary[edge])-1
            if count < 2 or count % 2:
                raise ValueError('Pairing count solver requires positive even boundary counts')
            lower[i] = upper[i] = targets[i] = count//2
    return lower, upper, targets


def _feasible(result, lower, upper, matrix, constraint_lower, constraint_upper, integer_count):
    """Accept a verified feasible incumbent even when a MILP hits its time limit."""
    if getattr(result, 'x', None) is None:
        return False
    x = result.x
    if not np.isfinite(x).all() or np.max(np.abs(x[:integer_count]-np.rint(x[:integer_count]))) > 1.e-5:
        return False
    if np.any(x < lower-1.e-5) or np.any(x > upper+1.e-5):
        return False
    value = matrix @ x
    return bool(np.all(value >= constraint_lower-1.e-5) and np.all(value <= constraint_upper+1.e-5))


def _solve_selection(points, triangles, boundary, chord, candidates, edges,
                     min_side_cells, quality_target, time_limit, branch_fraction,
                     minimum_branch=2):
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    n, k = len(edges), len(candidates)
    edge_index = {edge: i for i, edge in enumerate(edges)}
    lo, hi, _ = _edge_bounds(points, edges, boundary, chord, min_side_cells)
    incidence = [[] for _ in triangles]
    for ci, candidate in enumerate(candidates):
        for ti in candidate['triangles']:
            incidence[ti].append(n+ci)
    rows, cols, values, row_lo, row_hi = [], [], [], [], []

    def row(coefficients, low=-np.inf, high=np.inf):
        ri = len(row_lo)
        for ci, value in coefficients.items():
            if value:
                rows.append(ri); cols.append(ci); values.append(value)
        row_lo.append(low); row_hi.append(high)

    for ti, tri in enumerate(triangles):
        matched = incidence[ti]
        if matched:
            row({ci: 1. for ci in matched}, high=1.)
        ei = [edge_index[_key(a, b)] for a, b in zip(tri, np.roll(tri, -1))]
        for opposite in range(3):
            coefficients = {i: 1. for i in ei}
            coefficients[ei[opposite]] = -1.
            minimum = sum(lo[ei[i]] for i in range(3) if i != opposite)-hi[ei[opposite]]
            big_m = max(0., minimum_branch-minimum)
            coefficients.update({ci: big_m for ci in matched})
            row(coefficients, low=minimum_branch)
            if branch_fraction:
                # Each full-edge count is twice its integer half-count.
                # A branch is h[j]+h[k]-h[i]; keep it away from collapse.
                # The constraint is inactive when this triangle is paired.
                coefficients = {i: 1.-branch_fraction for i in ei}
                coefficients[ei[opposite]] = -1.-branch_fraction
                minimum = sum(value*(lo[i] if value > 0 else hi[i])
                              for i, value in coefficients.items())
                big_m = max(0., -minimum)
                coefficients.update({ci: big_m for ci in matched})
                row(coefficients, low=0.)
    for ci, candidate in enumerate(candidates):
        face = candidate['vertices']
        ei = [edge_index[_key(a, b)] for a, b in zip(face, np.roll(face, -1))]
        for first, second in ((ei[0], ei[2]), (ei[1], ei[3])):
            # Separate tight bounds for the two signs avoid a large generic M.
            for positive, negative in ((first, second), (second, first)):
                big_m = max(0., hi[positive]-lo[negative])
                row({positive: 1., negative: -1., n+ci: big_m}, high=big_m)
    matrix = coo_matrix((values, (rows, cols)), shape=(len(row_lo), n+k)).tocsr()
    lower, upper = np.r_[lo, np.zeros(k)], np.r_[hi, np.ones(k)]
    tri_quality = np.asarray([min(float(_sines(points[tri]).min()),
                                  _physical_corner_quality(points, tri, boundary)) for tri in triangles])
    deficit = np.maximum(0., 1.-tri_quality/max(quality_target, 1.e-9))
    # Coverage of poor triangles is the main objective; a modest base reward
    # then favors fewer exterior blocks, with quad quality breaking ties.
    poor = (tri_quality < quality_target).astype(float)
    rewards = np.asarray([1000.*sum(poor[list(c['triangles'])])
                          + 10.*sum(deficit[list(c['triangles'])])
                          + 1. + c['quality'] for c in candidates])
    objective = np.r_[np.zeros(n), -rewards]
    result = milp(objective, integrality=np.ones(n+k), bounds=Bounds(lower, upper),
                  constraints=LinearConstraint(matrix, row_lo, row_hi),
                  options={'time_limit': max(.1, float(time_limit)), 'mip_rel_gap': 1.e-6})
    if not _feasible(result, lower, upper, matrix, np.asarray(row_lo), np.asarray(row_hi), n+k):
        raise ValueError('Global macro pairing has no feasible count-compatible incumbent: '+str(result.message))
    selected = np.flatnonzero(result.x[n:] > .5).tolist()
    paired = {ti for ci in selected for ti in candidates[ci]['triangles']}
    # Keep deterministic spatial/source ordering, independent of MILP variable order.
    entries = [(min(candidates[ci]['triangles']), candidates[ci]['vertices']) for ci in selected]
    entries.extend((ti, tri.copy()) for ti, tri in enumerate(triangles) if ti not in paired)
    macros = [face for _, face in sorted(entries, key=lambda entry: entry[0])]
    report = dict(status=str(result.message), optimal=bool(result.success),
                  mip_gap=float(getattr(result, 'mip_gap', np.nan)),
                  candidates=k, paired_triangles=len(paired), quads=len(selected),
                  triangles=len(triangles)-len(paired),
                  poor_triangles_before=int(poor.sum()),
                  poor_triangles_remaining=int(sum(poor[ti] for ti in range(len(triangles)) if ti not in paired)),
                  minimum_selected_quad_sine=min([candidates[ci]['quality'] for ci in selected], default=None),
                  selected_pairs=[list(candidates[ci]['triangles']) for ci in selected])
    return macros, report


def count_macros(points, macros, boundary, chord, *, min_side_cells=8, time_limit=20.,
                 branch_fraction=.05, minimum_branch=2):
    """Solve exact boundary, triangle branch, and quad opposite-edge counts."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    points = np.asarray(points, dtype=float)
    if not 0 <= branch_fraction < 1./3.:
        raise ValueError('Triangle branch fraction must satisfy 0 <= fraction < 1/3')
    edges = sorted({_key(a, b) for face in macros for a, b in zip(face, np.roll(face, -1))})
    index = {edge: i for i, edge in enumerate(edges)}
    n = len(edges)
    lo, hi, targets = _edge_bounds(points, edges, boundary, chord, min_side_cells)
    rows, cols, values, row_lo, row_hi = [], [], [], [], []

    def row(coefficients, low=-np.inf, high=np.inf):
        ri = len(row_lo)
        for ci, value in coefficients.items():
            rows.append(ri); cols.append(ci); values.append(value)
        row_lo.append(low); row_hi.append(high)

    for face in macros:
        ei = [index[_key(a, b)] for a, b in zip(face, np.roll(face, -1))]
        if len(face) == 4:
            row({ei[0]: 1., ei[2]: -1.}, 0., 0.)
            row({ei[1]: 1., ei[3]: -1.}, 0., 0.)
        elif len(face) == 3:
            for opposite in range(3):
                coefficients = {i: 1. for i in ei}
                coefficients[ei[opposite]] = -1.
                row(coefficients, low=minimum_branch)
                if branch_fraction:
                    coefficients = {i: 1.-branch_fraction for i in ei}
                    coefficients[ei[opposite]] = -1.-branch_fraction
                    row(coefficients, low=0.)
        else:
            raise ValueError('Macro faces must contain three or four vertices')
    for i in range(n):
        row({i: 1., n+i: -1.}, high=targets[i])
        row({i: -1., n+i: -1.}, high=-targets[i])
    matrix = coo_matrix((values, (rows, cols)), shape=(len(row_lo), 2*n)).tocsr()
    lower, upper = np.r_[lo, np.zeros(n)], np.r_[hi, np.full(n, np.inf)]
    result = milp(np.r_[np.full(n, .005), np.ones(n)],
                  integrality=np.r_[np.ones(n), np.zeros(n)], bounds=Bounds(lower, upper),
                  constraints=LinearConstraint(matrix, row_lo, row_hi),
                  options={'time_limit': max(.1, float(time_limit))})
    if not _feasible(result, lower, upper, matrix, np.asarray(row_lo), np.asarray(row_hi), n):
        raise ValueError('Macro count solver has no feasible incumbent: '+str(result.message))
    counts = {edge: 2*int(round(result.x[i])) for i, edge in enumerate(edges)}
    return counts, dict(status=str(result.message), optimal=bool(result.success), edges=n,
                        objective=float(result.fun), minimum_intervals=min(counts.values(), default=0),
                        maximum_intervals=max(counts.values(), default=0),
                        branch_fraction=float(branch_fraction))


def pair_macros(points, triangles, boundary, chord, *, min_quad_sine=.15,
                min_side_cells=8, quality_target=.15, time_limit=20.,
                branch_fraction=.05, minimum_branch=2, excluded_diagonals=()):
    """Select a globally count-compatible matching and optimize active counts.

    Returned ``macros`` are CCW numpy arrays with three or four coarse node
    IDs.  Removed diagonals are omitted from ``counts``.  Exact curved node
    arrays are untouched; the caller creates shared straight edges using the
    returned even counts and fills each quad/triangle with its own mapper.

    ``time_limit`` applies to each of the two MILPs.  A time-limited feasible
    incumbent is accepted and explicitly identified in the report.  Candidate
    corner quality is a necessary geometric screen, not a guarantee about the
    eventual Coons grid's minimum cell corner sine. ``branch_fraction`` sets
    a lower bound on each active triangle branch as a fraction of its total
    half-count. Set it to zero to retain only the two-interval minimum.
    ``excluded_diagonals`` identifies coarse triangle pairs whose shared
    diagonal must not be removed, e.g. after a curved quad mapper rejects
    that pair. Both matching and active edge counts are solved afresh.
    """
    points = np.asarray(points, dtype=float)
    if chord <= 0 or min_side_cells < 2 or not (0 < min_quad_sine <= 1):
        raise ValueError('Pairing requires positive chord, >=2 cells, and 0<minimum sine<=1')
    if not 0 <= branch_fraction < 1./3.:
        raise ValueError('Triangle branch fraction must satisfy 0 <= fraction < 1/3')
    triangles = _ccw_triangles(points, triangles)
    boundary = {_key(*edge): np.asarray(ids, dtype=int) for edge, ids in boundary.items()}
    candidates, edges = _candidate_pairs(points, triangles, boundary, min_quad_sine)
    excluded = {_key(*edge) for edge in excluded_diagonals}
    if excluded:
        candidates = [candidate for candidate in candidates if candidate['diagonal'] not in excluded]
    macros, selection = _solve_selection(points, triangles, boundary, chord, candidates, edges,
                                         min_side_cells, quality_target, time_limit, branch_fraction,
                                         minimum_branch)
    counts, count_report = count_macros(points, macros, boundary, chord,
                                        min_side_cells=min_side_cells, time_limit=time_limit,
                                        branch_fraction=branch_fraction, minimum_branch=minimum_branch)
    return macros, counts, dict(selection=selection, counts=count_report,
                                coarse_triangles=len(triangles), macro_faces=len(macros),
                                min_quad_sine=float(min_quad_sine),
                                branch_fraction=float(branch_fraction),
                                minimum_free_side_cells=int(2*((min_side_cells+1)//2)))
