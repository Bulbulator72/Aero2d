"""Automatic conformal C/H blocking around a single sharp airfoil.

The existing C wall layer is retained exactly. Three exterior tensor patches
and a downstream H block close the domain. The farfield distributions are
coupled across patch joins instead of inheriting the wall's local density.
"""
from __future__ import annotations

import numpy as np


def _corners(grid):
    return np.stack((grid[:-1, :-1], grid[:-1, 1:],
                     grid[1:, 1:], grid[1:, :-1]), axis=-1)


def _quality(points):
    e = np.roll(points, -1, axis=-2) - points
    previous = points - np.roll(points, 1, axis=-2)
    cross = previous[..., 0] * e[..., 1] - previous[..., 1] * e[..., 0]
    product = np.linalg.norm(previous, axis=-1) * np.linalg.norm(e, axis=-1)
    signed = cross / np.maximum(product, 1e-300)
    return cross, signed


def _normal(points):
    tangent = np.empty_like(points)
    tangent[1:-1] = points[2:] - points[:-2]
    tangent[0] = points[1] - points[0]
    tangent[-1] = points[-1] - points[-2]
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    return normal


def _graded_parameter(first, count):
    if not 0 < first < 1 / count:
        raise ValueError('Первый внешний шаг должен быть меньше равномерного шага')
    lo, hi = 1., 4.
    for _ in range(80):
        r = .5 * (lo + hi)
        total = first * np.expm1(count * np.log(r)) / np.expm1(np.log(r))
        if total > 1:
            hi = r
        else:
            lo = r
    r = .5 * (lo + hi)
    weights = r ** np.arange(count)
    return np.r_[0., np.cumsum(weights) / weights.sum()], r


def _outer_parameters(P, Q, heights, requested_rows, ratio, far_size):
    distance = np.linalg.norm(Q - P, axis=1)
    first = float(np.median(heights / distance))
    if requested_rows is None:
        target_growth = min(float(ratio), 1.2)
        count = max(16, int(np.ceil(np.log1p((target_growth - 1) / first) / np.log(target_growth))))
    else:
        count = int(requested_rows)
    for _ in range(1024):
        parameter, growth = _graded_parameter(min(first, .5 / count), count)
        terminal = float((parameter[-1] - parameter[-2]) * distance.max())
        if requested_rows is not None or terminal <= far_size:
            return parameter, growth
        count += 1
    raise ValueError('Внешний размер требует слишком большого числа рядов C/H-сетки')


def _outer_correspondence(P, radius, xout, nose_fraction=None, center_y=0., xmin=0.):
    normal = _normal(P)
    nose = int(np.argmin(P[:, 0]))
    if not 4 < nose < len(P) - 5:
        raise ValueError('Не удалось выделить носовую часть C-контура')
    desired_up = np.array([-1., 1.]) / np.sqrt(2.)
    desired_low = np.array([-1., -1.]) / np.sqrt(2.)
    vicinity = P[:, 0] <= P[nose, 0] + .05 * np.ptp(P[:, 0])
    upper_candidates = np.flatnonzero(vicinity[:nose])
    lower_candidates = nose + np.flatnonzero(vicinity[nose:])
    upper = int(upper_candidates[np.argmax(normal[upper_candidates] @ desired_up)])
    lower = int(lower_candidates[np.argmax(normal[lower_candidates] @ desired_low)])
    if nose_fraction is not None:
        cuts = np.broadcast_to(np.asarray(nose_fraction, float), (2,))
        upper = int(np.argmin(np.abs(P[:nose, 0] - (xmin + cuts[0]))))
        lower = nose + int(np.argmin(np.abs(P[nose:, 0] - (xmin + cuts[1]))))
    if min(upper, lower - upper, len(P) - 1 - lower) < 2:
        raise ValueError('Не удалось разделить внешний C-контур на три стороны')
    Q = np.empty_like(P)
    # A monotone coordinate correspondence follows each graph and avoids the
    # single-center radial mapping, which is invalid around a growing wake.
    def coordinate(values):
        span = values[-1] - values[0]
        if abs(span) < 1e-14:
            raise ValueError('Вырожденное отображение внешней стороны C/H-блока')
        parameter = (values - values[0]) / span
        if np.any(np.diff(parameter) <= 0):
            raise ValueError('C/H-схема требует монотонные верхнюю, носовую и нижнюю дуги')
        return parameter
    u = coordinate(P[:upper + 1, 0])
    inlet = xmin - radius
    Q[:upper + 1, 0] = xout + (inlet - xout) * u
    Q[:upper + 1, 1] = center_y + radius
    v = coordinate(P[upper:lower + 1, 1])
    Q[upper:lower + 1, 0] = inlet
    Q[upper:lower + 1, 1] = center_y + radius - 2 * radius * v
    w = coordinate(P[lower:, 0])
    Q[lower:, 0] = inlet + (xout - inlet) * w
    Q[lower:, 1] = center_y - radius
    return Q, upper, lower


def _areas(points):
    local = points - points[..., :1, :]
    following = np.roll(local, -1, axis=-2)
    return .5 * np.abs((local[..., 0] * following[..., 1]
                        - local[..., 1] * following[..., 0]).sum(axis=-1))


def _ratio(a, b):
    return float(np.maximum(a / b, b / a).max())


def _choose_correspondence(P, radius, xout, chord, center_y, xmin):
    """Balance inherited wall counts against the mapped farfield lengths.

    Camber moves the upper/lower thickness maxima independently. Their cut
    positions therefore have to be selected independently as well. A thin
    farfield strip is sufficient to rank all valid discrete corner pairs.
    """
    candidates = []
    seen = set()
    nose = int(np.argmin(P[:, 0]))
    first, last = nose, nose
    tolerance = 1e-12 * chord
    while first > 1 and P[first - 1, 1] > P[first, 1] + tolerance:
        first -= 1
    while last < len(P) - 2 and P[last + 1, 1] < P[last, 1] - tolerance:
        last += 1
    if nose - first < 3 or last - nose < 3:
        raise ValueError('У носовой части не найдены монотонные верхняя и нижняя дуги')
    high_cuts = np.linspace(P[nose - 2, 0], P[first, 0], 28) - xmin
    low_cuts = np.linspace(P[nose + 2, 0], P[last, 0], 28) - xmin
    for high in high_cuts:
        for low in low_cuts:
            try:
                Q, a, b = _outer_correspondence(P, radius, xout, (high, low), center_y, xmin)
            except ValueError:
                continue
            if (a, b) in seen:
                continue
            seen.add((a, b))
            strip = P[None] + np.array([.9, 1.])[:, None, None] * (Q - P)[None]
            points = np.stack((strip[:-1, :-1], strip[:-1, 1:],
                               strip[1:, 1:], strip[1:, :-1]), axis=-2)
            cross, _ = _quality(points)
            if np.any(cross >= 0):
                continue
            area = _areas(points)[0]
            score = _ratio(area[:-1], area[1:])
            candidates.append((score, a, b, high, low))
    if not candidates:
        raise ValueError('Не найдено монотонное отображение внешней границы C/H-блоков')
    candidates.sort()
    for score, a, b, high, low in candidates[:4]:
        Q, a, b = _outer_correspondence(P, radius, xout, (high, low), center_y, xmin)
        yield Q, a, b, score


def _candidate_maps(P, radius, xout, chord, center_y, xmin, heights, wall_centers):
    """Pick independent smooth tangent distributions for each airfoil side.

    A concave throat can require a rightward farfield target. A quadratic
    redistribution supplies this while keeping the outlet derivative finite.
    Independent side choices account for camber without changing wall nodes.
    """
    span = xout - (xmin - radius)
    for Q, a, b, strip_score in _choose_correspondence(P, radius, xout, chord, center_y, xmin):
        first = float(np.median(heights / np.linalg.norm(Q - P, axis=1)))
        options = []
        for side, adjacent in ((slice(None, a + 1), wall_centers[:a]),
                                (slice(b, None), wall_centers[b:])):
            source = P[side]
            fraction = np.clip((xout - Q[side, 0]) / span, 0., 1.)
            scored = []
            for bias in np.linspace(0., .93, 32):
                target = Q[side].copy()
                target[:, 0] = xout - span * (fraction - bias * fraction * (1 - fraction))
                nextrow = source + first * (target - source)
                points = np.stack((source[:-1], source[1:], nextrow[1:], nextrow[:-1]), axis=-2)
                cross, sine = _quality(points)
                quality = float((-sine).min())
                centers = _centers(points)
                lowest = 1.
                for ea, eb, ca, cb in (
                        (source[:-1], source[1:], adjacent, centers),
                        (source[1:-1], nextrow[1:-1], centers[:-1], centers[1:])):
                    edge, delta = eb - ea, cb - ca
                    cosine = np.abs(edge[:, 1] * delta[:, 0] - edge[:, 0] * delta[:, 1])
                    cosine /= np.linalg.norm(edge, axis=1) * np.linalg.norm(delta, axis=1)
                    lowest = min(lowest, float(np.clip(cosine, 0., 1.).min()))
                nonorth = float(np.degrees(np.arccos(lowest)))
                key = (bool(np.any(cross >= 0)) or quality < .3 or nonorth > 69.5,
                       max(0., nonorth - 69.5), max(0., .3 - quality), -quality)
                scored.append((key, float(bias), target))
            scored.sort(key=lambda item: item[:2])
            options.append(scored[:2])
        for _, upper_bias, upper_target in options[0]:
            for _, lower_bias, lower_target in options[1]:
                target = Q.copy()
                target[:a + 1] = upper_target
                target[b:] = lower_target
                yield target, a, b, (strip_score, (upper_bias, lower_bias))


def _centers(points):
    local = points - points[..., :1, :]
    following = np.roll(local, -1, axis=-2)
    cross = local[..., 0] * following[..., 1] - local[..., 1] * following[..., 0]
    signed = .5 * cross.sum(axis=-1)
    return points[..., 0, :] + ((local + following) * cross[..., None]).sum(axis=-2) / (6 * signed[..., None])


def _nonorthogonality(E, H, cpoints, hpoints, source_centers, cap_centers):
    c = _centers(cpoints)
    h = _centers(hpoints)
    lowest = 1.
    def inspect(a, b, left, right):
        nonlocal lowest
        edge, delta = b - a, right - left
        denominator = np.linalg.norm(edge, axis=-1) * np.linalg.norm(delta, axis=-1)
        cosine = np.abs(edge[..., 1] * delta[..., 0] - edge[..., 0] * delta[..., 1]) / denominator
        lowest = min(lowest, float(np.clip(cosine, 0., 1.).min()))
    inspect(E[:-1, 1:-1], E[1:, 1:-1], c[:, :-1], c[:, 1:])
    inspect(E[1:-1, :-1], E[1:-1, 1:], c[:-1], c[1:])
    inspect(H[:-1, 1:-1], H[1:, 1:-1], h[:, :-1], h[:, 1:])
    inspect(H[1:-1, :-1], H[1:-1, 1:], h[:-1], h[1:])
    inspect(E[:-1, 0], E[1:, 0], c[:, 0], h[-1])
    inspect(E[:-1, -1], E[1:, -1], c[:, -1], h[0])
    inspect(E[0, :-1], E[0, 1:], source_centers[-1], c[0])
    inspect(H[:-1, 0], H[1:, 0], cap_centers, h[:, 0])
    return float(np.degrees(np.arccos(lowest)))


def _extension(P, Q, t, strength):
    if strength == 0:
        return P[None] + t[:, None, None] * (Q - P)[None]
    # A small Hermite perturbation provides a near-normal departure while
    # preserving the complete exterior boundary and shared side connectors.
    distance = np.linalg.norm(Q - P, axis=1)
    direction = _normal(P) * distance[:, None]
    linear = P[None] + t[:, None, None] * (Q - P)[None]
    correction = t * (1 - t) ** 2
    return linear + strength * correction[:, None, None] * (direction - (Q - P))[None]


def _cap_coordinates(cap, extension, t, xout):
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(cap, axis=0), axis=1))]
    v = arc / arc[-1]
    bottom, top = extension[:, -1], extension[:, 0]
    # Match the outlet's end intervals to the neighbouring upper/lower
    # farfield intervals. Geometric growth spreads the remaining height over
    # the middle rather than creating a jump at the C/H interfaces.
    count = len(cap) - 1
    first = float(np.linalg.norm(extension[-1, -1] - extension[-1, -2]))
    last = float(np.linalg.norm(extension[-1, 0] - extension[-1, 1]))
    height = float(top[-1, 1] - bottom[-1, 1])
    k = np.arange(count)
    lo, hi = -8., 8.
    for _ in range(75):
        logq = .5 * (lo + hi)
        widths = np.minimum(first * np.exp(np.clip(logq * k, -700, 700)),
                            last * np.exp(np.clip(logq * (count - 1 - k), -700, 700)))
        if widths.sum() > height:
            hi = logq
        else:
            lo = logq
    widths = np.minimum(first * np.exp(np.clip(.5 * (lo + hi) * k, -700, 700)),
                        last * np.exp(np.clip(.5 * (lo + hi) * (count - 1 - k), -700, 700)))
    outlet_v = np.r_[0., np.cumsum(widths) / widths.sum()]
    outlet = np.column_stack((np.full(len(cap), xout), bottom[-1, 1] + outlet_v * height))
    blend = ((1 - v[:, None, None]) * bottom[None]
             + v[:, None, None] * top[None])
    bilinear = ((1 - v[:, None, None]) * ((1 - t[:, None]) * cap[0] + t[:, None] * outlet[0])[None]
                + v[:, None, None] * ((1 - t[:, None]) * cap[-1] + t[:, None] * outlet[-1])[None])
    result = ((1 - t[None, :, None]) * cap[:, None]
              + t[None, :, None] * outlet[:, None] + blend - bilinear)
    result[:, 0] = cap
    result[0] = bottom
    result[-1] = top
    return result


def build_single_icem(airfoil, *, chord=1., re=1e6, yplus=1., ratio=1.2,
                      bl_thickness=None, near_size=None, slot_size=None,
                      far_radius=50., far_size=8., surf_ratio=1.,
                      wake_size=.01, wake_block=1., wake_h1_growth=None,
                      outer_rows=None, verbose=False, layer_count=0):
    """Build a five-block single-airfoil mesh using the usual RANS scales.

    ``chord`` is the common reference chord used for Reynolds number and
    farfield dimensions. ``bl_thickness``/``near_size``/``slot_size`` are
    physical lengths, as in :func:`rans_mesh.build_mesh`; ``wake_block`` is in
    reference chords. The original C wall layer is retained bit-for-bit.
    """
    from aero2d.cblock import c_block, _closed_wall_needed
    from aero2d._structured_layers import _grid_from_cells
    from aero2d._structured_refine import _stable_mesh, finalize_blocks
    from .contour_checks import check_contours
    check_contours([airfoil])
    Pwall = np.column_stack((airfoil.x, airfoil.y))
    if np.linalg.norm(Pwall[0] - Pwall[-1]) < 1e-12:
        Pwall = Pwall[:-1]
    chord = float(chord)
    dimensions = (chord, re, yplus, ratio, far_radius, far_size, wake_size, wake_block)
    if (not all(np.isfinite(v) for v in dimensions) or chord <= 0 or re <= 0
            or yplus <= 0 or ratio <= 1 or far_radius <= 2 or far_size <= 0
            or wake_block < 0 or wake_size <= 0
            or outer_rows is not None and (not np.isfinite(outer_rows) or outer_rows < 8
                                           or int(outer_rows) != outer_rows)):
        raise ValueError('Недопустимые размеры или параметры C/H-сетки')
    if _closed_wall_needed(Pwall[:, 0], Pwall[:, 1]):
        raise ValueError('Пятиблочная C/H-схема требует одну острую заднюю кромку')
    cf = .026 * re ** (-1 / 7)
    h0 = yplus * chord / (re * np.sqrt(cf / 2))
    if bl_thickness is None or bl_thickness <= 0:
        bl_thickness = .02 * chord
    if near_size is None or near_size <= 0:
        near_size = slot_size if slot_size is not None and slot_size > 0 else .004 * chord
    if wake_h1_growth is None:
        wake_h1_growth = 1.15 if yplus >= .99 else 0.
    effective_wake_block = max(float(wake_block), 1.)
    layers = dict(layer_count=layer_count) if layer_count else {}
    source = c_block(airfoil.x, airfoil.y, h0, ratio, bl_thickness,
                     near_size, effective_wake_block * chord, wake_size=wake_size * chord,
                     flow_dir=(1., 0.), wake_h1_growth=wake_h1_growth, **layers)
    if source.get('closed_wall') or source.get('blunt') or len(source.get('triangles', ())):
        raise ValueError('C/H-схема требует C-слой без угловых треугольных вееров')
    original_nodes = np.asarray(source['nodes']).copy()
    original_quads = np.asarray(source['quads']).copy()
    n = int(source['layers'])
    G = _grid_from_cells(original_quads.reshape(n, -1, 4))
    P = original_nodes[G[-1]]
    radius = float(far_radius * chord)
    xout = float(Pwall[:, 0].max() + radius)
    xmin = float(Pwall[:, 0].min())
    center_y = float(.5 * (Pwall[:, 1].min() + Pwall[:, 1].max()))
    top_height = np.linalg.norm(original_nodes[G[-1]] - original_nodes[G[-2]], axis=1)
    cap_ids = np.r_[G[::-1, -1], G[1:, 0]]
    cap = original_nodes[cap_ids]
    source_areas = _areas(original_nodes[original_quads]).reshape(n, -1)
    source_centers = _centers(original_nodes[original_quads]).reshape(n, -1, 2)
    source_cap_areas = np.r_[source_areas[::-1, -1], source_areas[:, 0]]
    source_cap_centers = np.concatenate((source_centers[::-1, -1], source_centers[:, 0]))
    chosen = None
    attempts = []
    for Q, upper, lower, strip_score in _candidate_maps(P, radius, xout, chord, center_y, xmin,
                                                     top_height, source_centers[-1]):
        t, outer_growth = _outer_parameters(P, Q, top_height, outer_rows, ratio, far_size * chord)
        strength = 0.
        extension = _extension(P, Q, t, strength)
        cap_grid = _cap_coordinates(cap, extension, t, xout)
        # Raw C order is clockwise; the downstream H block is CCW.
        cpoints = np.stack((extension[:-1, :-1], extension[:-1, 1:],
                            extension[1:, 1:], extension[1:, :-1]), axis=-2)
        hpoints = np.stack((cap_grid[:-1, :-1], cap_grid[:-1, 1:],
                            cap_grid[1:, 1:], cap_grid[1:, :-1]), axis=-2)
        cc, cq = _quality(cpoints)
        hc, hq = _quality(hpoints)
        bad_c = int(np.any(cc >= 0, axis=-1).sum())
        bad_h = int(np.any(hc <= 0, axis=-1).sum())
        quality = float(min((-cq).min(), hq.min()))
        nonorthogonality = _nonorthogonality(extension, cap_grid, cpoints, hpoints,
                                             source_centers, source_cap_centers)
        areas_c, areas_h = _areas(cpoints), _areas(hpoints)
        volume_ratio = float(max(_ratio(areas_c[:, 1:], areas_c[:, :-1]),
                                 _ratio(areas_c[1:], areas_c[:-1]),
                                 _ratio(areas_h[:, 1:], areas_h[:, :-1]),
                                 _ratio(areas_h[1:], areas_h[:-1]),
                                 _ratio(areas_c[:, 0], areas_h[-1]),
                                 _ratio(areas_c[:, -1], areas_h[0]),
                                 _ratio(areas_c[0], source_areas[-1]),
                                 _ratio(areas_h[:, 0], source_cap_areas)))
        attempts.append(dict(split_indices=[int(upper), int(lower)], invalid_c=bad_c,
                             invalid_cap=bad_h, min_quality=quality, volume_ratio=volume_ratio,
                             nonorthogonality=nonorthogonality, farfield_bias=strip_score[1]))
        score = (quality < .3 or nonorthogonality > 70.,
                 max(0., .3 - quality), max(0., nonorthogonality - 70.), volume_ratio, -quality)
        if bad_c == bad_h == 0 and (chosen is None or score < chosen[0]):
            chosen = (score, extension, cap_grid, quality, upper, lower,
                      t.copy(), outer_growth, volume_ratio, nonorthogonality, strip_score[1])
    if chosen is None:
        raise ValueError('Не удалось построить C/H-блоки с положительными якобианами: ' + repr(attempts))
    (_, extension, cap_grid, exterior_quality, upper, lower, t, outer_growth,
     exterior_volume_ratio, exterior_nonorthogonality, farfield_bias) = chosen
    nodes = original_nodes.tolist()
    E = np.empty(extension.shape[:2], dtype=np.int64)
    E[0] = G[-1]
    newids = np.arange(len(nodes), len(nodes) + extension[1:].shape[0] * extension.shape[1])
    E[1:] = newids.reshape(E[1:].shape)
    nodes.extend(extension[1:].reshape(-1, 2).tolist())
    H = np.empty(cap_grid.shape[:2], dtype=np.int64)
    H[:, 0] = cap_ids
    H[0] = E[:, -1]
    H[-1] = E[:, 0]
    count = (H.shape[0] - 2) * (H.shape[1] - 1)
    H[1:-1, 1:] = np.arange(len(nodes), len(nodes) + count).reshape(H[1:-1, 1:].shape)
    nodes.extend(cap_grid[1:-1, 1:].reshape(-1, 2).tolist())
    nodes = np.asarray(nodes)
    blocks = []
    cells = []
    for name, kind, grid in (
            ('C wall and wake', 'c_layer', G),
            ('upper exterior', 'outer', E[:, :upper + 1]),
            ('nose exterior', 'outer', E[:, upper:lower + 1]),
            ('lower exterior', 'outer', E[:, lower:]),
            ('downstream cap', 'outer', H)):
        grid = grid.copy()
        local = _corners(grid)
        cr, _ = _quality(nodes[local])
        if np.all(cr < 0):
            grid = grid[:, ::-1].copy()
            local = _corners(grid)
        elif not np.all(cr > 0):
            raise ValueError('Неположительный якобиан блока ' + name)
        ids = np.arange(len(cells), len(cells) + local.shape[0] * local.shape[1]).reshape(local.shape[:2])
        cells.extend(local.reshape(-1, 4).tolist())
        blocks.append(dict(name=name, kind=kind, node_ids=grid, cell_ids=ids, body=0 if kind == 'c_layer' else -1))
    wall = {tuple(sorted((int(a), int(b)))): 0 for a, b in source['wall']}
    far = {tuple(sorted((int(a), int(b)))) for side in (E[-1], H[:, -1]) for a, b in zip(side[:-1], side[1:])}
    mesh = _stable_mesh(nodes, cells, wall, far, [airfoil])
    finalize_blocks(mesh, blocks)
    mesh.generator = 'ICEM: пятиблочная C/H-сетка одного профиля'
    mesh.all_quad = True
    mesh.prototype_report = dict(
        experimental=True, supported='one sharp airfoil',
        blocks=len(mesh.structured_blocks), cells=mesh.n_cells, nodes=len(mesh.nodes),
        wall_cells=len(original_quads), wall_nodes=len(original_nodes),
        wall_coordinates_exact=bool(np.array_equal(mesh.nodes[:len(original_nodes)], original_nodes)),
        first_height=h0, outer_rows=len(t) - 1, outer_growth=float(outer_growth),
        outer_first_parameter=float(t[1]), hermite_strength=float(strength),
        exterior_min_corner_sine=float(exterior_quality),
        exterior_max_volume_ratio=float(exterior_volume_ratio),
        exterior_max_nonorthogonality=float(exterior_nonorthogonality),
        farfield_bias=list(farfield_bias),
        mapping_attempts=attempts, outer_split_indices=[int(upper), int(lower)],
        requested_wake_block=float(wake_block), effective_wake_block=effective_wake_block,
        automatic_wake_cut=bool(effective_wake_block != wake_block),
        far_radius=float(far_radius), outlet_x=xout)
    mesh.icem_report = mesh.prototype_report
    mesh.structured_requested_h0 = float(h0)
    if layer_count:
        mesh.wall_layer_counts = (n,)
    return mesh


def build_cgrid(airfoil, *, re=1e6, yplus=1., ratio=1.2,
                bl_thickness=.006, near_size=.012, wake_length=1.,
                far_radius=10., outer_rows=96):
    """Compatibility wrapper for the original public five-block study."""
    return build_single_icem(airfoil, chord=float(np.ptp(airfoil.x)), re=re,
                            yplus=yplus, ratio=ratio, bl_thickness=bl_thickness,
                            near_size=near_size, wake_block=wake_length,
                            far_radius=far_radius, outer_rows=outer_rows)


if __name__ == '__main__':
    import json
    from aero2d.geometry import naca4
    for code in ('0012', '2412'):
        result = build_cgrid(naca4(code, n_side=100))
        print(json.dumps(dict(airfoil=code, **result.prototype_report), indent=2))
