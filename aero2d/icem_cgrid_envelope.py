"""Round only the exterior boundary of an existing four-patch C/H envelope.

The inputs are four tensor grids, in bottom/right/top/left CCW order, with
their normal index directed from the inner interface to the outer boundary.
No mesh topology or physical-wall coordinates are modified here.
"""
from __future__ import annotations

import numpy as np

from .icem_ogrid_exterior import CompactLayoutError


def _corner_metrics(xy, orientation):
    p = np.stack((xy[:-1, :-1], xy[:-1, 1:],
                  xy[1:, 1:], xy[1:, :-1]), axis=-2)
    after = np.roll(p, -1, axis=-2) - p
    before = p - np.roll(p, 1, axis=-2)
    jac = orientation * (before[..., 0]*after[..., 1] - before[..., 1]*after[..., 0])
    den = np.linalg.norm(before, axis=-1)*np.linalg.norm(after, axis=-1)
    q = jac/np.maximum(den, 1e-300)
    maximum = jac.max(axis=-1)
    det = jac.min(axis=-1)/np.maximum(maximum, 1e-300)
    return float(q.min()), float(det.min())


def _orientation(xy):
    u, v = xy[:-1, 1:]-xy[:-1, :-1], xy[1:, :-1]-xy[:-1, :-1]
    cross = u[..., 0]*v[..., 1]-u[..., 1]*v[..., 0]
    sign = float(np.sign(np.median(cross)))
    if not sign:
        raise ValueError('C-grid: внешний блок вырожден')
    return sign


def _target_boundary(index, u, xle, center_y, radius, outlet, split_arc):
    """Use either tangent joins or diagonal joins on the same C boundary."""
    if split_arc:
        quarter = radius/np.sqrt(2.)
        corners = np.array(((xle-quarter, center_y-quarter), (outlet, center_y-radius),
                            (outlet, center_y+radius), (xle-quarter, center_y+quarter)))
    else:
        corners = np.array(((xle, center_y-radius), (outlet, center_y-radius),
                            (outlet, center_y+radius), (xle, center_y+radius)))
    if index == 3:
        middle = max(1, min(len(u)-2, int(np.argmin(np.abs(u-.5)))))
        pivot = u[middle]
        parameter = np.where(u <= pivot, .5*u/pivot, .5+.5*(u-pivot)/(1-pivot))
        if split_arc:
            angle = .75*np.pi+.5*np.pi*parameter
            target = np.column_stack((xle+radius*np.cos(angle), center_y+radius*np.sin(angle)))
        else:
            target = np.column_stack((xle-radius*np.sin(np.pi*parameter),
                                      center_y+radius*np.cos(np.pi*parameter)))
        target[middle] = (xle-radius, center_y)
    elif split_arc and index == 2:
        straight = outlet-xle
        distance = u*(straight+.25*np.pi*radius)
        angle = .5*np.pi+np.maximum(distance-straight, 0.)/radius
        target = np.column_stack((np.where(distance <= straight, outlet-distance, xle+radius*np.cos(angle)),
                                  np.where(distance <= straight, center_y+radius, center_y+radius*np.sin(angle))))
    elif split_arc and index == 0:
        arclength = .25*np.pi*radius
        distance = u*(arclength+outlet-xle)
        angle = 1.25*np.pi+np.minimum(distance, arclength)/radius
        target = np.column_stack((np.where(distance <= arclength, xle+radius*np.cos(angle), xle+distance-arclength),
                                  np.where(distance <= arclength, center_y+radius*np.sin(angle), center_y-radius)))
    else:
        target = corners[index]+u[:, None]*(corners[(index+1)%4]-corners[index])
    target[0], target[-1] = corners[index], corners[(index+1)%4]
    return target


def round_envelope(mesh, far, elements, chord, *, anchor=0.):
    """Return coordinates for a rounded upstream C boundary and flat outlet.

    Upstream radius is 10 reference chords about ``(xLE, ycenter)``; top and
    bottom are horizontal, and the outlet is at ``xTE + 14*chord``.
    ``anchor`` is the fraction of an existing column's physical arclength
    before blending starts. The inner interface and first normal row remain
    exact even with the default zero anchor. Original column spacings, rather
    than logical indices, determine both boundary and normal parameters.
    """
    chord, anchor = float(chord), float(anchor)
    if not np.isfinite(chord) or chord <= 0 or not np.isfinite(anchor) or not 0 <= anchor < 1:
        raise ValueError('C-grid: нужна положительная хорда и доля начала перехода от 0 до 1')
    original = np.asarray(mesh.nodes, dtype=float)
    grids = tuple(np.asarray(grid, dtype=int) for grid in far)
    if len(grids) != 4 or any(grid.ndim != 2 or min(grid.shape) < 3 for grid in grids):
        raise ValueError('C-grid: нужны четыре внешних блока минимум 2 × 2 ячейки')
    if (not np.isfinite(original).all()
            or any(np.any(grid < 0) or np.any(grid >= len(original)) for grid in grids)):
        raise ValueError('C-grid: некорректные узлы внешних блоков')
    for current, following in zip(grids, grids[1:]+grids[:1]):
        if not np.array_equal(current[:, -1], following[:, 0]):
            raise ValueError('C-grid: внешние блоки должны иметь общие угловые линии')
    contours = [np.column_stack((element.x, element.y)) for element in elements]
    if not contours:
        raise ValueError('C-grid: не задан конечный контур профиля')
    wall = np.concatenate(contours)
    if not len(wall) or not np.isfinite(wall).all():
        raise ValueError('C-grid: не задан конечный контур профиля')
    xle, xte = float(wall[:, 0].min()), float(wall[:, 0].max())
    center_y = float(.5*(wall[:, 1].min()+wall[:, 1].max()))
    radius, outlet = 10.*chord, xte+14.*chord
    target_sets, parameters, orientations = ([], []), [], []
    for index, grid in enumerate(grids):
        xy = original[grid]
        old_boundary = xy[-1]
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(old_boundary, axis=0), axis=1))]
        if arc[-1] <= 0 or np.any(np.diff(arc) <= 0):
            raise ValueError('C-grid: вырожденная внешняя сторона')
        u = arc/arc[-1]
        for split_arc, targets in enumerate(target_sets):
            targets.append(_target_boundary(index, u, xle, center_y, radius, outlet, bool(split_arc)))
        along = np.vstack((np.zeros(grid.shape[1]),
                           np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=2), axis=0)))
        if np.any(along[-1] <= 0) or np.any(np.diff(along, axis=0) <= 0):
            raise ValueError('C-grid: вырожденная нормальная линия внешнего блока')
        s = along/along[-1]
        start = np.maximum(anchor, s[1])
        t = np.clip((s-start)/(1-start), 0., 1.)
        parameters.append(t)
        orientations.append(_orientation(xy))
    best, selected = None, None
    # These smooth ramps approach a linear deformation after a short start.
    # A flat derivative at the *outer* boundary would retain the old rectangle
    # normals, and can fold highly contracted or rounded patches there.
    # Diagonal joins at 135/225 degrees retain the old corner-ray directions.
    # Top/bottom then include a quarter arc as well as the horizontal part.
    # Keep the tangent-join construction as a candidate for other geometries.
    for targets, width in ((targets, width) for targets in target_sets for width in (.04, .015, .004)):
        candidate = original.copy()
        for grid, target, t in zip(grids, targets, parameters):
            normalizer = 1.-width*(-np.expm1(-1./width))
            weight = (t-width*(-np.expm1(-t/width)))/normalizer
            candidate[grid] = original[grid]+weight[..., None]*(target-original[grid[-1]])[None]
            candidate[grid[:2]] = original[grid[:2]]
            candidate[grid[-1]] = target
        values = [_corner_metrics(candidate[grid], sign) for grid, sign in zip(grids, orientations)]
        minimum_q = min(value[0] for value in values)
        minimum_det = min(value[1] for value in values)
        if not np.isfinite(candidate).all() or minimum_q <= 0 or minimum_det <= 0:
            continue
        score = minimum_q >= .5 and minimum_det >= .6, minimum_q, minimum_det
        if best is None or score > best:
            best, selected = score, candidate
    if selected is None:
        raise CompactLayoutError('C-grid: скругление внешней границы складывает один из блоков')
    return selected


def relax_envelope(mesh, far, points):
    """Improve only the four exterior patches, with the C boundary fixed.

    The first two normal rows, the entire outer boundary, and all nodes
    outside the exterior patches remain bit-for-bit unchanged. Only faces
    inside this exterior submesh enter the local optimization, so a raw
    nearfield with unresolved quality cannot distort its stopping criteria.
    The caller still performs the usual all-cell quality acceptance.
    """
    from .icem_quality import coordinate_metrics, optimize_coordinates

    original = np.asarray(points, dtype=float)
    if original.shape != np.shape(mesh.nodes) or not np.isfinite(original).all():
        raise ValueError('C-grid: некорректные координаты внешнего перехода')
    grids = tuple(np.asarray(grid, dtype=int) for grid in far)
    if len(grids) != 4 or any(grid.ndim != 2 or min(grid.shape) < 3 for grid in grids):
        raise ValueError('C-grid: нужны четыре внешних блока минимум 2 × 2 ячейки')
    cells = []
    for grid in grids:
        if np.any(grid < 0) or np.any(grid >= len(original)):
            raise ValueError('C-grid: некорректные узлы внешних блоков')
        quad = np.stack((grid[:-1, :-1], grid[:-1, 1:],
                         grid[1:, 1:], grid[1:, :-1]), axis=-1).reshape(-1, 4)
        if _orientation(original[grid]) < 0:
            quad = quad[:, ::-1]
        cells.extend(quad.tolist())
    cells = np.asarray(cells, dtype=int)
    # Internal faces only. The unchanged first strip also retains every face
    # area and centroid shared with the caller's nearfield.
    owners, face_nodes, face_cells = {}, [], []
    for cell_id, cell in enumerate(cells):
        for a, b in zip(cell, np.roll(cell, -1)):
            key = (min(int(a), int(b)), max(int(a), int(b)))
            if key in owners:
                first = owners.pop(key)
                face_nodes.append(key)
                face_cells.append((first, cell_id))
            else:
                owners[key] = cell_id
    face_nodes = np.asarray(face_nodes, dtype=int)
    face_cells = np.asarray(face_cells, dtype=int)
    fixed = np.ones(len(original), dtype=bool)
    fixed[np.unique(cells)] = False
    for grid in grids:
        fixed[grid[:2]] = True
        fixed[grid[-1]] = True

    def metrics(coordinates):
        return coordinate_metrics(coordinates, cells, face_nodes, face_cells)

    def score(values):
        q = float(values['quality'].min())
        d = float(values['det'].min())
        v = float(values['volume_change'].max())
        n = float(values['nonorthogonality'].max())
        passed = q >= .5 and d >= .6 and v <= 5. and n <= 60.
        loss = (max(0., .51-q)**2 + max(0., .61-d)**2
                + max(0., np.log(max(v, 1.)/4.98))**2
                + max(0., (n-59.5)/90.)**2)
        return passed, -loss, q, d

    current = original.copy()
    best, best_score = current, score(metrics(current))
    if best_score[0]:
        return current
    for seconds, target in ((12., .535), (18., .545)):
        candidate, _ = optimize_coordinates(
            current, cells, face_nodes, face_cells, fixed,
            target_quality=target, target_volume=4.8, target_nonorthogonality=58.,
            quality_floor=.51, volume_limit=4.97, nonorthogonality_limit=59.5,
            determinant_target=.64, determinant_floor=.61,
            time_limit=seconds, max_iterations=1500, max_stages=2,
            patch_rings=3, accept_partial=True)
        if not np.array_equal(candidate[fixed], original[fixed]):
            raise AssertionError('C-grid: сглаживание изменило закреплённую геометрию')
        if not np.isfinite(candidate).all():
            break
        values = metrics(candidate)
        if values['quality'].min() <= 0 or values['det'].min() <= 0:
            break
        candidate_score = score(values)
        if candidate_score > best_score:
            best, best_score = candidate, candidate_score
        current = candidate
        if candidate_score[0]:
            break
    return best
