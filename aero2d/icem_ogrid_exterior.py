"""Compact conforming exterior for two closed near-wall O-grids.

Four sectors extend each existing O-grid to a nearfield rectangle, sharing
an exact interface over the projected slot. Two cap blocks and four farfield
blocks complete the domain. The backend applies its usual quality acceptance
to the assembled mesh before use by the solver.
"""
from __future__ import annotations

from collections import Counter
from heapq import nlargest

import numpy as np
try:
    from scipy.optimize import isotonic_regression as _scipy_isotonic
except ImportError:  # SciPy 1.10 and 1.11 are supported by the offline kit.
    _scipy_isotonic = None


class CompactLayoutError(ValueError):
    """The envelope geometry is unsuitable for this compact blocking."""


class StraightSeparatorError(CompactLayoutError):
    """The contours have no straight separating line in the supported frame."""


SLOT_DIAGNOSTICS_MARKER = '\n\nДиагностика стыка C-grid\n'


def _count(stats, key, amount=1):
    if stats is not None:
        stats[key] += amount


def _slot_report(standard, adaptive, alternatives=None):
    layout_reasons = (
        ('no_paths', 'нет допустимых сторон одного из колец'),
        ('no_wake_paths', 'нет допустимой раскладки при привязке к следу'),
        ('no_count', 'разное число интервалов на стыке'),
        ('box_projection', 'габариты переходных блоков несовместимы в проекции'),
        ('flexible_layouts', 'из них с поперечным перемещением узлов стыка'),
        ('radius', 'блоки выходят за внешнюю область'),
        ('budget', 'превышен лимит ячеек'),
        ('flat_fold', 'складки при построении блоков'),
        ('restored_fold', 'складки после возврата в физические координаты'),
    )
    pair_reasons = (
        ('split', 'неподходящая опорная точка стыка'),
        ('bounds', 'диапазоны положений общих узлов не пересекаются'),
        ('side_bounds', 'нет допустимых положений на прилегающей стороне'),
        ('order', 'несовместимы порядок или минимальный шаг общих узлов'),
        ('step', 'ограничения шага узлов несовместимы'),
        ('side_step', 'не удалось согласовать шаг соседних сторон'),
        ('lp_error', 'сбой решателя распределения узлов'),
    )
    screening_reasons = (
        ('screen_side_order', 'нет допустимого порядка узлов на всей стороне'),
        ('screen_split', 'неподходящая опорная точка стыка'),
        ('screen_bounds', 'диапазоны положений общих узлов не пересекаются'),
        ('screen_order', 'нет общего порядка узлов'),
    )
    lines = []
    for mode, counts in (('Обычный подбор', standard), ('Подбор общих узлов', adaptive),
                         ('Подбор пар раскладок колец', alternatives)):
        if not counts:
            continue
        lines.append(mode)
        layouts = [f'{label} — {counts[key]}' for key, label in layout_reasons if counts[key]]
        pairs = [f'{label} — {counts[key]}' for key, label in pair_reasons if counts[key]]
        lines.append('. '.join([f'Раскладок проверено — {counts["layouts"]}', *layouts]) + '.')
        if counts['pairs']:
            lines.append('. '.join([f'Пар с одинаковым числом интервалов проверено — {counts["pairs"]}',
                                    *pairs]) + '.')
        if counts['screen_pairs']:
            screen = [f'{label} — {counts[key]}' for key, label in screening_reasons if counts[key]]
            lines.append('. '.join([f'Первично проверено пар — {counts["screen_pairs"]}', *screen]) + '.')
            lines.append(f'Прошли первичный отбор — {counts["screen_eligible"]}. '
                         f'Вне лимита перебора — {counts["screen_eligible"] - counts["shortlisted"]}. '
                         f'Передано на согласование — {counts["joint_attempts"]}. '
                         f'Из отобранных не проверено — {counts["shortlisted"] - counts["joint_attempts"]}.')
            if pairs:
                lines.append('. '.join(pairs) + '.')
        if counts['screen_pairs'] or counts['lp_attempts']:
            lines.append(f'Запусков линейной оптимизации — {counts["lp_attempts"]}. '
                         f'Найдены позиции узлов — {counts["lp_accepted"]}.')
    return SLOT_DIAGNOSTICS_MARKER + '\n'.join(lines) if lines else ''


def _isotonic(values):
    if _scipy_isotonic is not None:
        return _scipy_isotonic(values).x
    # Pool adjacent violators with equal sample weights.
    totals, counts = [], []
    for value in values:
        totals.append(float(value))
        counts.append(1)
        while len(counts) > 1 and totals[-2]*counts[-1] > totals[-1]*counts[-2]:
            total, count = totals.pop(), counts.pop()
            totals[-1] += total
            counts[-1] += count
    return np.repeat(np.asarray(totals)/counts, counts)


def _det(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1)[..., None], 1e-300)


def _right(a):
    return np.stack((a[..., 1], -a[..., 0]), axis=-1)


def _sine(grid):
    p = np.stack((grid[:-1, 1:], grid[:-1, :-1],
                  grid[1:, :-1], grid[1:, 1:]), axis=-2)
    edge = _unit(np.roll(p, -1, axis=-2)-p)
    return _det(np.roll(edge, 1, axis=-2), edge)


def _normals(ring):
    after = _right(_unit(np.roll(ring, -1, axis=0)-ring))
    before = np.roll(after, 1, axis=0)
    return before, after, _unit(before+after)


def _frame(main, flap):
    # An admissible projected separator is sufficient for this topology.
    # Document the measured gap rather than crossing a cove silently.
    from scipy.spatial import ConvexHull

    alpha = np.linspace(np.radians(-80), np.radians(80), 321)
    upward = np.column_stack((-np.sin(alpha), np.cos(alpha)))
    bounds = [ring[ConvexHull(ring).vertices] @ upward.T for ring in (main, flap)]
    gap = bounds[0].min(axis=0) - bounds[1].max(axis=0)
    k = int(np.argmax(gap))
    if gap[k] <= 0:
        raise StraightSeparatorError("Для двух O-сеток требуется криволинейный разделитель в щели.")
    v = upward[k]
    u = np.array([v[1], -v[0]])
    return np.column_stack((u, v)), float(gap[k])


def _wake_frame(main, flap, preferred_angle):
    """Turn toward the physical wake while keeping most of the projected gap."""
    from scipy.spatial import ConvexHull

    rotation, maximum_gap = _frame(main, flap)
    best_angle = np.arctan2(rotation[1, 0], rotation[0, 0])
    angles = np.linspace(preferred_angle, best_angle, 501)
    normals = np.column_stack((-np.sin(angles), np.cos(angles)))
    hull_main, hull_flap = (ring[ConvexHull(ring).vertices] for ring in (main, flap))
    gaps = (hull_main @ normals.T).min(axis=0)-(hull_flap @ normals.T).max(axis=0)
    selected = np.flatnonzero(gaps >= .65*maximum_gap)[0]
    v = normals[selected]
    return np.column_stack(((v[1], -v[0]), v)), float(gaps[selected])


def _candidates(ring, normals, corner, side, limit=24):
    d = _unit(corner-ring)
    wall = np.minimum(np.sum(normals[0]*d, axis=1),
                      np.sum(normals[1]*d, axis=1))
    sx, sy = np.sign(side)
    front = np.minimum(sx*d[:, 0], sy*d[:, 1])
    rank = np.minimum(wall, front)
    eligible = np.flatnonzero(rank > -.05)
    if not len(eligible):
        return np.empty(0, dtype=int)
    best = eligible[np.argsort(rank[eligible])[-limit:]]
    best = np.union1d(best, eligible[np.linspace(0, len(eligible)-1,
                                                 min(limit, len(eligible))).round().astype(int)])
    return best


def _ray_cone(normals, side_normal, shape, min_quality):
    cot = min_quality / np.sqrt(1-min_quality**2)
    for normal in (*normals[:2], np.broadcast_to(side_normal, shape)):
        for sign in (-1, 1):
            yield normal + sign*cot*_right(normal)


def _ray_bounds(ring, normals, a, b, min_quality, *, seam_band=0.):
    """Bounds along a side, optionally projected from an admissible vertical band."""
    delta = b-a
    base = a-ring
    side_normal = _right(_unit(delta))
    low, high = np.zeros(len(ring)), np.ones(len(ring))
    for bound_normal in _ray_cone(normals, side_normal, ring.shape, min_quality):
        v0 = np.sum(bound_normal*base, axis=1)
        if seam_band:
            # A necessary bound, allowing each cone inequality its most
            # favorable y. The joint fit later enforces a single shared y.
            v0 += seam_band*np.abs(bound_normal[:, 1])
        slope = bound_normal @ delta
        with np.errstate(divide="ignore", invalid="ignore"):
            s = -v0/slope
        low = np.maximum(low, np.where(slope > 1e-14, s, 0.))
        high = np.minimum(high, np.where(slope < -1e-14, s, 1.))
        high = np.where((np.abs(slope) <= 1e-14) & (v0 < -1e-14), -1., high)
    return low, high


def _side_positions(ring, a, b, low, high, ids, force=None):
    """Find a strictly increasing, bounded side reparameterization."""
    length = np.linalg.norm(b-a)
    edges = np.linalg.norm(np.diff(ring[ids], axis=0), axis=1)
    minimum = np.r_[0., np.cumsum(edges)] / length * .10
    if minimum[-1] >= 1:
        return None
    lo, hi = low[ids].copy(), high[ids].copy()
    lo[0] = hi[0] = 0.
    lo[-1] = hi[-1] = 1.
    if force is not None:
        position, value = force
        if not (lo[position] - 1e-12 <= value <= hi[position] + 1e-12):
            return None
        lo[position] = hi[position] = value
    lo = np.maximum.accumulate(lo-minimum)
    hi = np.minimum.accumulate((hi-minimum)[::-1])[::-1]
    if np.any(lo > hi + 1e-12):
        return None
    projection = (ring[ids]-a) @ (b-a) / length**2
    desired = .90*projection + .10*minimum/minimum[-1] - minimum
    s = _isotonic(desired)
    result = np.clip(s, lo, hi)+minimum
    result[0], result[-1] = 0., 1.
    return result


def _corner_links(ring, normals, corners, quality, *, divider_side=None, seam_band=0.):
    sr = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    possible = [_candidates(ring, normals, p, s) for p, s in zip(corners, sr)]
    edges = []
    bounds = []
    n = len(ring)
    for k in range(4):
        a, b = corners[k], corners[(k+1)%4]
        low, high = _ray_bounds(ring, normals, a, b, quality)
        side_bounds = (_ray_bounds(ring, normals, a, b, quality, seam_band=seam_band)
                       if k == divider_side and seam_band else (low, high))
        bounds.append(side_bounds)
        links = {}
        for i in possible[k]:
            for j in possible[(k+1)%4]:
                span = int((j-i)%n)
                if not 2 <= span <= n-6:
                    continue
                if low[i] > 1e-12 or high[i] < -1e-12 or low[j] > 1+1e-12 or high[j] < 1-1e-12:
                    continue
                ids = (i+np.arange(span+1))%n
                param = _side_positions(ring, a, b, *side_bounds, ids)
                if param is not None:
                    links[int(i), int(j)] = (ids, param)
        edges.append(links)
    return edges, bounds


def _ring_paths(ring, normals, corners, quality, divider_side, split, *,
                alternatives=False, wake_station=None, seam_band=0.):
    edges, bounds = _corner_links(ring, normals, corners, quality,
                                  divider_side=divider_side, seam_band=seam_band)
    edges = edges[divider_side:] + edges[:divider_side]
    corner_scores = []
    for corner in np.roll(corners, -divider_side, axis=0):
        d = _unit(corner-ring)
        score = np.minimum(np.sum(normals[0]*d, axis=1),
                           np.sum(normals[1]*d, axis=1))
        corner_scores.append(score)
    n = len(ring)
    following, previous = {}, {}
    for a, b in edges[1]:
        following.setdefault(a, []).append(b)
    for a, b in edges[3]:
        previous.setdefault(b, []).append(a)
    if seam_band:
        start, stop = corners[divider_side], corners[(divider_side+1)%4]
        planar_low, planar_high = _ray_bounds(ring, normals, start, stop, quality)
    paths = {}
    for (first, last), (ids, param) in edges[0].items():
        lo, hi = (v[ids] for v in bounds[divider_side])
        if alternatives:
            # A pinned cut must also admit every node on the nonshared
            # part of its side. Apply this before keeping one path per cut.
            lo = np.maximum.accumulate(lo)
            hi = np.minimum.accumulate(hi[::-1])[::-1]
        cuts = np.flatnonzero((lo <= split) & (hi >= split))
        cuts = cuts[(cuts >= 2) & (cuts <= len(ids)-3)]
        if seam_band:
            # The extension before the overlap cannot bend. Reject cuts
            # whose prefix or anchored start already violates planar bounds.
            prefix_low = np.maximum.accumulate(planar_low[ids])
            prefix_high = planar_high[ids]
            ordered_prefix = np.logical_and.accumulate(prefix_low <= prefix_high+1e-12)
            cuts = cuts[ordered_prefix[cuts] & (prefix_low[cuts] <= split+1e-12)
                        & (prefix_high[cuts] >= split-1e-12)]
        if not len(cuts):
            continue
        best = None
        for second in following.get(last, ()):
            if wake_station is not None and divider_side == 0:
                # Main downstream side immediately follows its slot side.
                if not 2 <= (wake_station-last)%n <= (second-last)%n-2:
                    continue
            for third in previous.get(first, ()):
                if wake_station is not None and divider_side == 2:
                    # The flap downstream side comes before the slot side.
                    if not 2 <= (wake_station-third)%n <= (first-third)%n-2:
                        continue
                if (second, third) not in edges[2]:
                    continue
                width = (last-first)%n + (second-last)%n + (third-second)%n + (first-third)%n
                if width != n:
                    continue
                score = corner_scores[2][second] + corner_scores[3][third]
                if best is None or score > best[0]:
                    best = score, second, third
        if best is None:
            continue
        score, second, third = best
        score += corner_scores[0][first] + corner_scores[1][last]
        sides = [edge[pair] for edge, pair in zip(
            edges, ((first,last),(last,second),(second,third),(third,first)))]
        for cut in cuts:
            count = len(ids)-1-cut
            candidate = (score-abs(param[cut]-split), sides, int(cut), bounds[divider_side])
            group = paths.setdefault(count, {})
            # At equal interval count the cut node determines the complete
            # sequence along the seam, regardless of the other three sides.
            station = int(ids[cut]) if alternatives else None
            if station not in group or candidate[0] > group[station][0]:
                group[station] = candidate
    if alternatives:
        return {count: list(group.values()) for count, group in paths.items()}
    return {count: group[None] for count, group in paths.items()}


def _rect(x0, y0, x1, y1):
    return np.array(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))


def _layout(main, flap, chord, min_quality, margin, *, alternatives=False,
            wake_stations=(None, None), slot_head_margin=.035, slot_tail_margin=.045,
            slot_fraction=.5, flexible_seam=False):
    all_points = np.concatenate((main, flap))
    x0, x3 = all_points[:, 0].min()-margin*chord, all_points[:, 0].max()+margin*chord
    x1 = flap[:, 0].min()-slot_head_margin*chord
    x2 = main[:, 0].max()+slot_tail_margin*chord
    y0, y3 = all_points[:, 1].min()-margin*chord, all_points[:, 1].max()+margin*chord
    gap_top, gap_bottom = main[:, 1].min(), flap[:, 1].max()
    sy = .5*(gap_top+gap_bottom) + (slot_fraction-.5)*(gap_top-gap_bottom)
    if not x0 < x1 < x2 < x3:
        raise CompactLayoutError("По проекции контуров нельзя разместить переходные блоки около щели.")
    boxes = _rect(x0, sy, x2, y3), _rect(x1, y0, x3, sy)
    splits = (x1-x0)/(x2-x0), (x3-x2)/(x3-x1)
    seam_options = dict(seam_band=.8*min(gap_top-sy, sy-gap_bottom)) if flexible_seam else {}
    paths = [_ring_paths(ring, _normals(ring), box, min_quality, side, split,
                         alternatives=alternatives, wake_station=wake_station, **seam_options)
             for ring, box, side, split, wake_station in zip((main, flap), boxes, (0, 2), splits, wake_stations)]
    return boxes, splits, paths


def _search_layout(main, flap, chord, stats=None, *, alternatives=False,
                   wake_stations=(None, None), slot_head_margin=.035, slot_tail_margin=.045,
                   separator_axes=False, compact_search=False, slot_fraction=.5, flexible_seam=False,
                   preferred_angle=None):
    if separator_axes:
        # A certified curved separator already places the flattened rings
        # on opposite sides of its local x axis.
        rotation = np.eye(2)
        gap = float(main[:, 1].min()-flap[:, 1].max())
        if gap <= 0.:
            raise StraightSeparatorError('Для координат разделителя нет зазора в проекции.')
        rings = main, flap
    else:
        rotation, gap = (_frame(main, flap) if preferred_angle is None
                         else _wake_frame(main, flap, preferred_angle))
        rings = main @ rotation, flap @ rotation
    margins = (.18, .28) if compact_search else (.18, .28, .38)
    grades = (.2, .05) if compact_search else (.5, .35, .2, .05)
    for margin in margins:
        for q in grades:
            _count(stats, 'layouts')
            if flexible_seam:
                _count(stats, 'flexible_layouts')
            try:
                boxes, splits, paths = _layout(*rings, chord, q, margin,
                                               alternatives=alternatives, wake_stations=wake_stations,
                                               slot_head_margin=slot_head_margin, slot_tail_margin=slot_tail_margin,
                                               slot_fraction=slot_fraction, flexible_seam=flexible_seam)
            except CompactLayoutError:
                if not alternatives:
                    raise
                _count(stats, 'box_projection')
                continue
            if not all(paths):
                _count(stats, 'no_wake_paths' if any(station is not None for station in wake_stations) else 'no_paths')
            elif paths[0].keys() & paths[1].keys():
                yield margin, q, boxes, splits, paths, rings, rotation, gap
            else:
                _count(stats, 'no_count')


def _graded_side(target, lower, upper, first_step=None, ratio=1.45):
    """Select admissible edge positions while bounding successive spacing jumps."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, diags, eye, hstack, vstack
    n = len(target)
    if n <= 2:
        return target
    ident = eye(n, format='csr')
    g0 = diags((-np.ones(n-2),np.full(n-2,1+ratio),-np.full(n-2,ratio)),
               (0,1,2),shape=(n-2,n),format='csr')
    g1 = diags((np.full(n-2,ratio),-np.full(n-2,1+ratio),np.ones(n-2)),
               (0,1,2),shape=(n-2,n),format='csr')
    # g0 constrains step[i-1] <= ratio*step[i]; vice versa for g1.
    grade = vstack((g0,g1),format='csr')
    finite = diags((np.ones(n-1),-np.ones(n-1)),(0,1),shape=(n-1,n),format='csr')
    limits = vstack((hstack((ident,-ident)),hstack((-ident,-ident)),
                     hstack((grade,csr_matrix((2*(n-2), n)))),
                     hstack((finite,csr_matrix((n-1, n))))),format='csr')
    # Keep a finite step of at least 4% of the mean spacing. Otherwise
    # angular-constraint plateaux can send microscopic columns to infinity.
    rhs = np.r_[target,-target,np.zeros(2*(n-2)),np.full(n-1,-.04/(n-1))]
    lo, hi = lower.copy(),upper.copy()
    lo[0] = hi[0] = 0.
    lo[-1] = hi[-1] = 1.
    if first_step is not None:
        for i, value in ((1,first_step),(-2,1-first_step)):
            if not lo[i] <= value <= hi[i]:
                return None
            lo[i] = hi[i] = value
    if np.any(lo > hi):
        return None
    ranges = np.column_stack((np.r_[lo,np.zeros(n)],np.r_[hi,np.full(n,np.inf)]))
    sol = linprog(np.r_[np.zeros(n),np.ones(n)],A_ub=limits,b_ub=rhs,
                  bounds=ranges,method='highs')
    if not sol.success:
        return None
    return sol.x[:n]


def _join_slot(paths, main, flap, boxes, splits, last_height, maximum_attempts=64, *, stats=None):
    trials = sorted(paths[0].keys() & paths[1].keys(),
                    key=lambda count: paths[0][count][0]+paths[1][count][0],
                    reverse=True)
    for count in trials[:maximum_attempts]:
        _count(stats, 'pairs')
        candidate = [paths[k][count] for k in (0, 1)]
        tuning = []
        for candidate_body, ring, rectangle, side, split in zip(
                candidate, (main, flap), boxes, (0, 2), splits):
            _, sides, cut, bounds = candidate_body
            a, b = rectangle[side], rectangle[(side+1)%4]
            ids, _ = sides[0]
            preferred = _side_positions(ring, a, b, *bounds, ids, (cut, split))
            if preferred is None:
                break
            lows, highs = ((values[ids[cut:]]-split)/(1-split) for values in bounds)
            pref = (preferred[cut:]-split)/(1-split)
            if side == 2:
                lows, highs, pref = 1-highs[::-1], 1-lows[::-1], 1-pref[::-1]
            tuning.append((lows, highs, pref, preferred))
        if len(tuning) != 2:
            _count(stats, 'split')
            continue
        low = np.maximum(tuning[0][0], tuning[1][0])
        high = np.minimum(tuning[0][1], tuning[1][1])
        step = np.linspace(0., .025, count+1)
        low[0] = high[0] = 0.
        low[-1] = high[-1] = 1.
        lo = np.maximum.accumulate(low-step)
        hi = np.minimum.accumulate((high-step)[::-1])[::-1]
        if np.any(lo > hi+1e-12):
            _count(stats, 'bounds' if np.any(low > high+1e-12) else 'order')
            continue
        target = .5*(tuning[0][2]+tuning[1][2])-step
        shared = np.clip(_isotonic(target), lo, hi)+step
        shared[0], shared[-1] = 0., 1.
        slot = boxes[0][1,0]-boxes[1][0,0]
        shared = _graded_side(shared, low, high, last_height/slot)
        if shared is None:
            _count(stats, 'step')
            continue
        chosen = []
        for body in range(2):
            _, sides, cut, limits = candidate[body]
            s = tuning[body][3]
            shared_for_body = shared if body == 0 else 1-shared[::-1]
            s[cut:] = splits[body] + (1-splits[body])*shared_for_body
            ids = sides[0][0]
            low, high = (k[ids].copy() for k in limits)
            low[cut:] = high[cut:] = s[cut:]
            box_side = np.linalg.norm(boxes[body][(2*body+1)%4]-boxes[body][2*body])
            jump = last_height/box_side
            before_cut = s[cut]-jump
            if not low[cut-1] <= before_cut <= high[cut-1]:
                break
            low[cut-1] = high[cut-1] = before_cut
            s = _graded_side(s, low, high, jump)
            if s is None:
                break
            ring, box = (main, flap)[body], boxes[body]
            normals = _normals(ring)
            result = [(ids, s)]
            for k, (ids, pref) in enumerate(sides[1:], start=1):
                side = (k+2*body)%4
                lo, hi = _ray_bounds(ring, normals, box[side], box[(side+1)%4], .025)
                length = np.linalg.norm(box[(side+1)%4]-box[side])
                s = _graded_side(pref, lo[ids], hi[ids], last_height/length)
                if s is None:
                    break
                result.append((ids,s))
            if len(result) < 4:
                break
            if body == 1:
                result = result[2:] + result[:2]
            chosen.append((result, cut))
        if len(chosen) == 2:
            return chosen
        _count(stats, 'side_step')
    return None


def _joint_slot_sides(picks, rings, boxes, count, *, stats=None, seam_band=0., seam_quality=.05):
    """Grade the common seam and six remaining sides in the same fit."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, eye, hstack, vstack

    cut_main, cut_flap = (path[2] for path in picks)
    seam_count = cut_main + count + cut_flap + 1
    x0, x2 = boxes[0][:2, 0]
    x1, x3 = boxes[1][:2, 0]
    width = x3 - x0
    split_main, split_flap = (x1 - x0) / width, (x2 - x0) / width
    n = seam_count + sum(len(ids) for path in picks for ids, _ in path[1][1:])
    lower, upper = np.zeros(n), np.full(n, np.inf)
    target, weight = np.zeros(n), np.zeros(n)
    axes = [(np.arange(seam_count), 1.)]
    layouts = []
    offset = seam_count
    for body, (pick, ring, box) in enumerate(zip(picks, rings, boxes)):
        _, sides, _, divider_bounds = pick
        normals = _normals(ring)
        layout = []
        for k, (ids, preferred) in enumerate(sides):
            side = (k + 2 * body) % 4
            a, b = box[side], box[(side + 1) % 4]
            length = np.linalg.norm(b - a) / width
            if k == 0:
                index = (np.arange(cut_main + count + 1) if body == 0
                         else np.arange(seam_count - 1, cut_main - 1, -1))
                origin, span = (0., split_flap) if body == 0 else (1., split_main - 1.)
                lo, hi = divider_bounds
            else:
                index = offset + np.arange(len(ids))
                offset += len(ids)
                origin, span = 0., length
                lo, hi = _ray_bounds(ring, normals, a, b, .025)
                axes.append((index, length))
            edge_lo, edge_hi = (lo, hi) if span > 0. else (hi, lo)
            lower[index] = np.maximum(lower[index], origin + span * edge_lo[ids])
            upper[index] = np.minimum(upper[index], origin + span * edge_hi[ids])
            target[index] += origin + span * preferred
            weight[index] += 1.
            if k != 0:
                lower[index[[0, -1]]] = upper[index[[0, -1]]] = (0., length)
            layout.append((ids, index, origin, span))
        layouts.append(layout)

    anchors = np.array((0, cut_main, cut_main + count, seam_count - 1))
    positions = np.array((0., split_main, split_flap, 1.))
    if np.any(positions < lower[anchors] - 1.e-12) or np.any(positions > upper[anchors] + 1.e-12):
        _count(stats, 'split')
        return None
    lower[anchors] = upper[anchors] = positions
    if np.any(lower[:seam_count] > upper[:seam_count]):
        _count(stats, 'bounds')
        return None
    if np.any(lower[seam_count:] > upper[seam_count:]):
        _count(stats, 'side_bounds')
        return None
    if np.any(np.maximum.accumulate(lower[:seam_count]) > upper[:seam_count]):
        _count(stats, 'order')
        return None
    target /= weight

    rows, columns, values, rhs = [], [], [], []
    ratio = 1.7

    def add_constraint(indices, coefficients, limit):
        rows.extend([len(rhs)] * len(indices))
        columns.extend(indices)
        values.extend(coefficients)
        rhs.append(limit)

    for index, length in axes:
        for a, b in zip(index[:-1], index[1:]):
            add_constraint((a, b), (1., -1.), -.04 * length / (len(index) - 1))
        for a, b, c in zip(index[:-2], index[1:-1], index[2:]):
            add_constraint((a, b, c), (-1., 1. + ratio, -ratio), 0.)
            add_constraint((a, b, c), (ratio, -1. - ratio, 1.), 0.)
    # Side lengths enter in physical units. Grade the two edges arriving
    # at each cap corner against one another without pinning either to .004c.
    for layout in layouts:
        for previous, following in zip(layout, layout[1:] + layout[:1]):
            a, b = previous[1][-2:]
            c, d = following[1][:2]
            p, q = np.sign(previous[3]), np.sign(following[3])
            add_constraint((a, b, c, d), (-p, p, ratio * q, -ratio * q), 0.)
            add_constraint((a, b, c, d), (ratio * p, -ratio * p, -q, q), 0.)

    if seam_band:
        # Add one transverse coordinate for each seam station. Pin the
        # endpoints, cap corners and both extensions to the original line.
        seam_y = np.zeros(seam_count)
        seam_y[cut_main+1:cut_main+count] = seam_band/width
        lower, upper = np.r_[lower, -seam_y], np.r_[upper, seam_y]
        target, weight = np.r_[target, np.zeros(seam_count)], np.r_[weight, np.ones(seam_count)]
        for body, (ring, layout) in enumerate(zip(rings, layouts)):
            ids, index, _, _ = layout[0]
            side = (0., -1.) if body == 0 else (0., 1.)
            origin = (np.array((x0, boxes[0][0, 1])) - ring[ids]) / width
            for cone in _ray_cone(_normals(ring), side, ring.shape, seam_quality):
                normal = cone[ids]
                limits = np.sum(normal*origin, axis=1)
                for j, (nx, ny), limit in zip(index, normal, limits):
                    add_constraint((j, n+j), (-nx, -ny), limit)
        # Prevent a zigzag from trading a small change in x for a large
        # transverse jump between adjacent common nodes.
        for j in range(cut_main, cut_main+count):
            add_constraint((j, j+1, n+j, n+j+1), (.3, -.3, -1., 1.), 0.)
            add_constraint((j, j+1, n+j, n+j+1), (.3, -.3, 1., -1.), 0.)

    n_coords = len(lower)
    grading = coo_matrix((values, (rows, columns)), shape=(len(rhs), 2 * n_coords)).tocsr()
    ident = eye(n_coords, format='csr')
    limits = vstack((grading, hstack((ident, -ident)), hstack((-ident, -ident))), format='csr')
    bounds = np.column_stack((np.r_[lower, np.zeros(n_coords)], np.r_[upper, np.full(n_coords, np.inf)]))
    _count(stats, 'lp_attempts')
    solution = linprog(np.r_[np.zeros(n_coords), weight], A_ub=limits, b_ub=np.r_[rhs, target, -target],
                       bounds=bounds, method='highs')
    if not solution.success:
        _count(stats, 'step' if solution.status == 2 else 'lp_error')
        return None
    _count(stats, 'lp_accepted')
    chosen = []
    for body, layout in enumerate(layouts):
        sides = [(ids, (solution.x[index] - origin) / span) for ids, index, origin, span in layout]
        if body == 1:
            sides = sides[2:] + sides[:2]
        chosen.append((sides, picks[body][2]))
    if seam_band:
        return chosen, width*solution.x[n+cut_main:n+cut_main+count+1]
    return chosen


def _join_slot_adaptive(paths, main, flap, boxes, maximum_attempts=32, *, stats=None):
    trials = sorted(paths[0].keys() & paths[1].keys(),
                    key=lambda count: paths[0][count][0] + paths[1][count][0], reverse=True)
    for count in trials[:maximum_attempts]:
        _count(stats, 'pairs')
        picks = [path[count] for path in paths]
        chosen = _joint_slot_sides(picks, (main, flap), boxes, count, stats=stats)
        if chosen is not None:
            return chosen
    return None


def _seam_window(path, split, reverse=False):
    """Bounds on the overlap after enforcing monotonicity on the whole side."""
    _, sides, cut, (lower, upper) = path
    ids = sides[0][0]
    low, high = lower[ids].copy(), upper[ids].copy()
    anchors = [0, cut, len(ids)-1]
    positions = np.array([0., split, 1.])
    tol = 1.e-12
    if np.any(positions < low[anchors]-tol) or np.any(positions > high[anchors]+tol):
        return None
    low[anchors] = high[anchors] = positions
    low = np.maximum.accumulate(low)
    high = np.minimum.accumulate(high[::-1])[::-1]
    if np.any(low > high+tol):
        return None
    low, high = (low[cut:]-split)/(1.-split), (high[cut:]-split)/(1.-split)
    return (1.-high[::-1], 1.-low[::-1]) if reverse else (low, high)


def _compatible_slot_pairs(paths, splits, stats):
    """Filter candidates by the anchors, common intervals and their order."""
    tol = 1.e-12
    endpoints = np.array([0., 1.])
    for count in sorted(paths[0].keys() & paths[1].keys()):
        main_paths, flap_paths = (body[count] for body in paths)
        windows_main = [(path, _seam_window(path, splits[0])) for path in main_paths]
        windows_flap = [(path, _seam_window(path, splits[1], reverse=True)) for path in flap_paths]
        windows_main = [(path, window) for path, window in windows_main if window is not None]
        windows_flap = [(path, window) for path, window in windows_flap if window is not None]
        total_pairs = len(main_paths)*len(flap_paths)
        _count(stats, 'screen_pairs', total_pairs)
        _count(stats, 'screen_side_order', total_pairs-len(windows_main)*len(windows_flap))
        if not windows_main or not windows_flap:
            continue
        flap_paths, flap_bounds = zip(*windows_flap)
        lower_flap, upper_flap = np.asarray(flap_bounds).transpose(1, 0, 2)
        for main_path, (low, high) in windows_main:
            lower = np.maximum(lower_flap, low)
            upper = np.minimum(upper_flap, high)
            anchored = np.all((lower[:, [0, -1]] <= endpoints+tol)
                              & (upper[:, [0, -1]] >= endpoints-tol), axis=1)
            lower[:, [0, -1]] = upper[:, [0, -1]] = endpoints
            overlaps = np.all(lower <= upper+tol, axis=1) & anchored
            ordered = np.all(np.maximum.accumulate(lower, axis=1) <= upper+tol, axis=1)
            eligible = np.flatnonzero(overlaps & ordered)
            _count(stats, 'screen_split', np.count_nonzero(~anchored))
            _count(stats, 'screen_bounds', np.count_nonzero(anchored & ~overlaps))
            _count(stats, 'screen_order', np.count_nonzero(overlaps & ~ordered))
            _count(stats, 'screen_eligible', len(eligible))
            for index in eligible:
                flap_path = flap_paths[index]
                yield main_path[0]+flap_path[0], count, (main_path, flap_path)


def _join_slot_alternatives(paths, main, flap, boxes, splits, maximum_attempts=32, *,
                            stats=None, seam_band=0., seam_quality=.05):
    """Pair ring mappings with feasible shared bounds before solving the grading LP."""
    best_per_count = {}

    def ranked_pairs():
        for candidate in _compatible_slot_pairs(paths, splits, stats):
            score, count, _ = candidate
            previous = best_per_count.get(count)
            if previous is None or score > previous[0]:
                best_per_count[count] = candidate
            yield candidate

    candidates = nlargest(maximum_attempts, ranked_pairs(), key=lambda candidate: candidate[0])
    # Keep the original ranking first. If it only explores a few interval
    # counts, a bounded reserve can still try different cap dimensions.
    for _, count, _ in candidates:
        best_per_count.pop(count, None)
    candidates.extend(nlargest(min(8, maximum_attempts), best_per_count.values(),
                                key=lambda candidate: candidate[0]))
    _count(stats, 'shortlisted', len(candidates))
    geometry = dict(seam_band=seam_band, seam_quality=seam_quality) if seam_band else {}
    for _, count, picks in candidates:
        _count(stats, 'joint_attempts')
        chosen = _joint_slot_sides(picks, (main, flap), boxes, count, stats=stats, **geometry)
        if chosen is not None:
            yield chosen


def _graded_parameters(h0, h1, nr):
    """Endpoint layer spacings with a constrained log-quadratic interior."""
    t = np.linspace(0., 1., nr)[:, None]
    log_h = (1-t)*np.log(h0)[None]+t*np.log(h1)[None]
    arc = 4*t*(1-t)
    low, high = np.full_like(h0, -60.), np.full_like(h0, 60.)
    for _ in range(40):
        m = .5*(low+high)
        weight = np.exp(log_h+m[None]*arc)
        big = weight.sum(axis=0) > 1.
        low = np.where(big, low, m)
        high = np.where(big, m, high)
    weight = np.exp(log_h+.5*(low+high)[None]*arc)
    end = np.cumsum(weight, axis=0)
    return np.vstack((np.zeros_like(h0), end/end[-1]))


def _annulus(ring, nr, box, sides, first_height, last_height, *, slot_offsets=None, radial_blend=0.):
    source = np.concatenate([ids[:-1] for ids, _ in sides])
    boundary = [box[k]+s[:-1,None]*(box[(k+1)%4]-box[k])
                for k, (_, s) in enumerate(sides)]
    if slot_offsets is not None:
        side, cut, offsets = slot_offsets
        boundary[side][cut:, 1] += offsets[:-1]
    outer = np.concatenate(boundary)
    inner = ring[source]
    d = outer-inner
    _, _, normals = _normals(inner)
    n_projection = np.maximum(np.sum(normals*d, axis=-1), 1e-12)
    h0 = np.clip(np.asarray(first_height)[source]/n_projection, 1e-6, .25)
    _, _, exterior_normals = _normals(outer)
    outer_projection = np.maximum(np.sum(exterior_normals*d, axis=-1), 1e-12)
    h1 = np.clip(last_height/outer_projection, 1e-6, .25)
    z = _graded_parameters(h0, h1, nr)
    if radial_blend:
        # Reduce the tangential jump in radial stations. The physical wall
        # and both boundaries of this transition retain their coordinates.
        z = (1.-radial_blend)*z + radial_blend*np.median(z, axis=1)[:, None]
    grid = inner[None]+z[..., None]*d[None]
    grid[-1] = outer
    grid = np.concatenate((grid, grid[:, :1]), axis=1)
    offset = np.r_[0, np.cumsum([len(ids)-1 for ids, _ in sides])]
    return [grid[:, a:b+1] for a, b in zip(offset[:-1], offset[1:])]


def _cap(horizontal_side, vertical_side):
    """Extend the neighboring side spacing across one rectangular cap."""
    return np.stack(np.meshgrid(horizontal_side[:, 0], vertical_side[:, 1]), axis=-1)


def _mapped_nearfield(main, flap, *, chord, first_heights, radial_rows,
                       far_rows, last_height, source_cells, cell_limit, radius,
                       curved=None, adaptive=False, alternatives=False, wake_stations=(None, None),
                       slot_head_margin=.035, slot_tail_margin=.045, slot_fraction=.5,
                       separator_axes=False, compact_search=False, flexible_seam=False,
                       preferred_angle=None, radial_blend=0., stats=None):
    """Check integer dimensions before mapping the exterior nodes."""
    least_cells = None
    folded = False
    best = None
    diagnostics = {} if stats is None else dict(stats=stats)
    layout_options = (dict(diagnostics, alternatives=True, wake_stations=wake_stations,
                           slot_head_margin=slot_head_margin, slot_tail_margin=slot_tail_margin,
                           slot_fraction=slot_fraction, separator_axes=separator_axes,
                           compact_search=compact_search, flexible_seam=flexible_seam,
                           preferred_angle=preferred_angle) if alternatives else diagnostics)
    for margin, q, boxes, splits, paths, rings, rotation, gap in _search_layout(main, flap, chord, **layout_options):
        projected = np.vstack(boxes)
        if .5*np.ptp(projected, axis=0).max() >= radius:
            _count(stats, 'radius')
            continue
        seam_band = 0.
        if flexible_seam:
            seam_height = boxes[0][0, 1]
            seam_band = .8 * min(rings[0][:, 1].min()-seam_height, seam_height-rings[1][:, 1].max())
        if alternatives:
            geometry = dict(seam_band=seam_band, seam_quality=q) if seam_band else {}
            layouts = _join_slot_alternatives(paths, *rings, boxes, splits, **geometry, **diagnostics)
        elif adaptive:
            layouts = (_join_slot_adaptive(paths, *rings, boxes, **diagnostics),)
        else:
            layouts = (_join_slot(paths, *rings, boxes, splits, last_height, **diagnostics),)
        for chosen in layouts:
            if chosen is None:
                continue
            seam = None
            if seam_band:
                chosen, seam = chosen
            (ms, a), (fs, b) = chosen
            mi = tuple(len(ids)-1 for ids, _ in ms)
            fi = tuple(len(ids)-1 for ids, _ in fs)
            cap_cells = b*mi[1] + a*fi[3]
            near_cells = radial_rows*(len(main)+len(flap)) + cap_cells
            far_cells = far_rows*(mi[2]+mi[3]+fi[0]+fi[1]+a+b+mi[1]+fi[3])
            planned = source_cells + near_cells + far_cells
            if planned > cell_limit:
                _count(stats, 'budget')
                least_cells = planned if least_cells is None else min(least_cells, planned)
                continue
            offsets = ([{}, {}] if seam is None else
                       [dict(slot_offsets=(0, a, seam)), dict(slot_offsets=(2, b, seam[::-1]))])
            if radial_blend:
                for kwargs in offsets:
                    kwargs['radial_blend'] = radial_blend
            M, F = [_annulus(ring, radial_rows, box, sides, h0, last_height, **offset)
                    for ring, box, (sides, _), h0, offset in zip(rings, boxes, chosen, first_heights, offsets)]
            ur = _cap(F[2][-1, :b+1][::-1], M[1][-1])
            ll = _cap(M[0][-1, :a+1], F[3][-1, ::-1])
            quality = min(float(_sine(g).min()) for g in (*M,*F))
            if quality > 0:
                if curved is not None:
                    separator, radial = curved
                    exterior = _farfield(M, F, ur, ll, radial, radius)
                    restored_quality = min(_restored_sine(grid, rotation, separator)
                                           for grid in (*M, *F, ur, ll, *exterior))
                    if restored_quality <= 1.e-12:
                        _count(stats, 'restored_fold')
                        folded = True
                        continue
                    if adaptive or alternatives:
                        quality = restored_quality
                mapped = M, F, ur, ll, rotation, dict(
                    seed_quality=quality, compact_slot_clearance=gap, cap_cells=cap_cells,
                    near_exterior_cells=near_cells, far_cells=far_cells, planned_cells=planned,
                    nearbox_margin=margin*chord, slot_intervals=mi[0]-a,
                    adaptive_slot_spacing=adaptive or alternatives)
                if alternatives:
                    mapped[-1].update(paired_slot_paths=True, slot_head_margin=slot_head_margin*chord,
                                      slot_tail_margin=slot_tail_margin*chord, slot_separator_axes=separator_axes,
                                      slot_fraction=slot_fraction)
                if seam is not None:
                    mapped[-1].update(slot_flexible_band=seam_band, slot_max_offset=float(np.max(np.abs(seam))))
                if radial_blend:
                    mapped[-1].update(slot_radial_blend=radial_blend,
                                      slot_frame_angle=float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))))
                if not (adaptive or alternatives):
                    return mapped
                if best is None or quality > best[-1]['seed_quality']:
                    best = mapped
                break
            else:
                _count(stats, 'flat_fold')
    if best is not None:
        return best
    if folded:
        raise CompactLayoutError('после переноса в физические координаты блоки складываются')
    if least_cells is not None:
        raise CompactLayoutError(
            f"Компактная схема требует минимум {least_cells:,} ячеек при лимите {cell_limit:,}.")
    raise CompactLayoutError("Не удалось согласовать сетки на сторонах компактных блоков около щели.")

def _ring_step(layers, outline):
    """A face-effective last inner cell height, averaged at ring vertices."""
    lookup = {tuple(sorted(edge)): c for c, edge in enumerate(layers.face_nodes)
              if layers.face_tag[c] == 2}
    faces = [lookup[tuple(sorted((a,b)))] for a,b in zip(outline, np.roll(outline,-1))]
    height = layers.volume[layers.face_cells[faces,0]]/layers.face_area[faces]
    return np.sqrt(height*np.roll(height, 1))


def _join_sides(a, b):
    if not np.allclose(a[-1], b[0], rtol=0., atol=2e-13):
        raise ValueError("Double O: cap cannot be joined to the outer box")
    return np.vstack((a, b[1:]))


def _farfield(M, F, UR, LL, radial, radius):
    near = (_join_sides(LL[0],F[0][-1]),
            _join_sides(F[1][-1],UR[:,-1]),
            _join_sides(UR[-1,::-1],M[2][-1]),
            _join_sides(M[3][-1],LL[::-1,0]))
    topleft, bottomright = near[3][0], near[0][-1]
    centre = .5*(topleft+bottomright)
    rectangle = centre + radius*np.array([(-1,-1),(1,-1),(1,1),(-1,1)])
    grids = []
    for k, side in enumerate(near):
        a, b = rectangle[k], rectangle[(k+1)%4]
        direction = _unit(side[-1]-side[0])
        linear = (side-side[0]) @ direction
        outer = a + linear[:,None]/linear[-1]*(b-a)
        g = (1-radial[:,None,None])*side[None] + radial[:,None,None]*outer[None]
        grids.append(g)
    return grids


class _JoinGrids:
    def __init__(self, layers, rotation, chord, separator=None):
        self.layers = layers
        self.tolerance = 2e-13*chord
        self.rotation = rotation
        self.separator = separator
        self.points = layers.nodes.tolist()
        self.cells = list(layers.cells)
        self.registered = {}
        self.blocks = []
        self.far = set()

    def _add_boundary_node(self, point):
        i, j = np.floor(point/self.tolerance).astype(np.int64)
        for a, b in ((i,j),(i-1,j),(i+1,j),(i,j-1),(i,j+1),
                     (i-1,j-1),(i-1,j+1),(i+1,j-1),(i+1,j+1)):
            for candidate in self.registered.get((a,b), ()):
                if np.max(np.abs(self.points[candidate]-point)) < self.tolerance:
                    return candidate
        index = len(self.points)
        self.points.append(point.tolist())
        self.registered.setdefault((i,j),[]).append(index)
        return index

    def remember_outline(self, ids):
        for index in ids:
            point = self.layers.nodes[index]
            key = tuple(np.floor(point/self.tolerance).astype(np.int64))
            self.registered.setdefault(key,[]).append(int(index))

    def add(self, g, name, reverse, far=False, body=-1):
        from aero2d.icem_multi import _corners, _key
        if reverse:
            g = g[:, ::-1]
        coordinates = g @ self.rotation.T
        if self.separator is not None:
            coordinates = self.separator.restore(coordinates)
        grid = np.empty(g.shape[:2], dtype=np.int64)
        boundary = np.ones(grid.shape, dtype=bool)
        boundary[1:-1,1:-1] = False
        for ix in zip(*np.nonzero(boundary)):
            grid[ix] = self._add_boundary_node(coordinates[ix])
        interior = coordinates[~boundary]
        grid[~boundary] = np.arange(len(self.points),len(self.points)+len(interior))
        self.points.extend(interior.tolist())
        cells = _corners(grid)
        indices = np.arange(len(self.cells),len(self.cells)+cells.shape[0]*cells.shape[1])
        self.cells.extend(cells.reshape(-1,4).tolist())
        self.blocks.append(dict(name=name,kind="outer",body=body,
                                node_ids=grid,cell_ids=indices.reshape(cells.shape[:2])))
        if far:
            self.far.update(_key(a,b) for a,b in zip(grid[-1,:-1],grid[-1,1:]))


def _restored_sine(grid, rotation, separator):
    orientation = np.sign(np.median(_sine(grid)))
    restored = separator.restore(grid @ rotation.T)
    sine = orientation * _sine(restored)
    return float(sine.min()) if np.isfinite(sine).all() else -np.inf


def _curve_pairs(separators, rings):
    for separator in separators:
        yield separator, tuple(separator.flatten(points) for points in rings)


def _curved_pair_layout(pairs, radial, arguments, stats):
    shapes = ({},)
    if 'wake_stations' in arguments:
        pairs = tuple(pairs)
        # Keep the existing search first, then free the two cap corner
        # positions. The flattened separator's axes give a second choice of
        # downstream direction when maximum projected clearance tilts a box.
        shapes += (dict(slot_tail_margin=.02, compact_search=True),
                   dict(slot_head_margin=.02, slot_tail_margin=.012, compact_search=True),
                   dict(slot_head_margin=.02, slot_tail_margin=.012,
                        separator_axes=True, compact_search=True),
                   dict(slot_tail_margin=.02, compact_search=True, slot_fraction=.2),
                   dict(slot_tail_margin=.02, compact_search=True, slot_fraction=.8),
                   dict(slot_tail_margin=.02, compact_search=True, slot_fraction=.15, radial_blend=.7),
                   dict(slot_head_margin=.02, slot_tail_margin=.012, separator_axes=True,
                        compact_search=True, flexible_seam=True),
                   dict(slot_tail_margin=.02, compact_search=True, slot_fraction=.2, flexible_seam=True))
    diagnostics = {} if stats is None else dict(stats=stats)
    for shape in shapes:
        for separator, flattened in pairs:
            trial = shape
            if shape.get('radial_blend'):
                angle = -float(np.arctan2(separator.frame[1, 0], separator.frame[0, 0]))
                trial = dict(shape, preferred_angle=angle)
            try:
                M, F, upper, lower, rotation, plan = _mapped_nearfield(
                    *flattened, **arguments, curved=(separator, radial), alternatives=True, **trial, **diagnostics)
            except CompactLayoutError:
                continue
            plan.update(slot_separator='curved', separator_clearance=separator.clearance,
                        separator_max_slope=separator.slope)
            return M, F, upper, lower, rotation, plan, separator
    return None


def _recover_straight_slot(pair, radial, arguments, stats):
    try:
        return (*_mapped_nearfield(*pair, **arguments, alternatives=True, stats=stats), None)
    except CompactLayoutError:
        if 'wake_stations' not in arguments:
            raise
    # Shorten the slot-facing edge behind the main element. With a small
    # projected gap the longer edge can put the trailing edge at a corner.
    try:
        return (*_mapped_nearfield(*pair, **arguments, alternatives=True,
                                   slot_tail_margin=.02, stats=stats), None)
    except CompactLayoutError:
        pass
    from .icem_cgrid_separator import separator_candidates

    pairs = _curve_pairs(separator_candidates(*pair, arguments['chord']), pair)
    curved = _curved_pair_layout(pairs, radial, arguments, stats)
    if curved is not None:
        return curved
    try:
        return (*_mapped_nearfield(*pair, **arguments, alternatives=True, slot_tail_margin=.02,
                                   compact_search=True, flexible_seam=True, stats=stats), None)
    except CompactLayoutError:
        pass
    # Keep a geometrically valid preview when the wake strips cannot fit
    # through the reference layout. The downstream quality guard rejects it.
    preview_args = {key: value for key, value in arguments.items() if key != 'wake_stations'}
    try:
        return (*_mapped_nearfield(*pair, **preview_args, alternatives=True, stats=stats), None)
    except CompactLayoutError:
        return (*_mapped_nearfield(*pair, **preview_args, alternatives=True, slot_tail_margin=.02,
                                   compact_search=True, flexible_seam=True, stats=stats), None)


def _curved_nearfield(pair, radial, arguments, *, diagnose=False):
    from .icem_cgrid_separator import separator_candidates

    standard, adaptive, alternatives = (Counter(), Counter(), Counter()) if diagnose else (None, None, None)
    standard_stats = dict(stats=standard) if diagnose else {}
    adaptive_stats = dict(stats=adaptive) if diagnose else {}
    failures, fallback = {}, []
    for separator, flattened in _curve_pairs(separator_candidates(*pair, arguments['chord']), pair):
        try:
            M, F, upper, lower, rotation, plan = _mapped_nearfield(
                *flattened, **arguments, curved=(separator, radial), **standard_stats)
        except CompactLayoutError as error:
            reason = str(error).rstrip('.')
            failures[reason] = failures.get(reason, 0) + 1
            fallback.append((separator, flattened))
            continue
        plan.update(slot_separator='curved', separator_clearance=separator.clearance,
                    separator_max_slope=separator.slope)
        return M, F, upper, lower, rotation, plan, separator
    adaptive_failures = {}
    for separator, flattened in fallback[:4]:
        try:
            M, F, upper, lower, rotation, plan = _mapped_nearfield(
                *flattened, **arguments, curved=(separator, radial), adaptive=True, **adaptive_stats)
        except CompactLayoutError as error:
            reason = str(error).rstrip('.')
            adaptive_failures[reason] = adaptive_failures.get(reason, 0) + 1
            continue
        plan.update(slot_separator='curved', separator_clearance=separator.clearance,
                    separator_max_slope=separator.slope)
        return M, F, upper, lower, rotation, plan, separator
    recovered = _curved_pair_layout(fallback, radial, arguments, alternatives)
    if recovered is None and 'wake_stations' in arguments:
        preview_args = {key: value for key, value in arguments.items() if key != 'wake_stations'}
        recovered = _curved_pair_layout(fallback, radial, preview_args, alternatives)
        if recovered is None:
            preview_args.update(slot_head_margin=.02, slot_tail_margin=.012, separator_axes=True,
                                compact_search=True, flexible_seam=True)
            recovered = _curved_pair_layout(fallback, radial, preview_args, alternatives)
    if recovered is not None:
        return recovered
    if not failures:
        raise CompactLayoutError('C-grid: не найдена гладкая линия, проходящая между внешними '
                                 'границами двух пристеночных слоёв.')
    details = '. '.join(f'{reason} ({count})' for reason, count in failures.items())
    new_reasons = '. '.join(f'{reason} ({count})' for reason, count in adaptive_failures.items()
                            if reason not in failures)
    if new_reasons:
        details += f'. При совместном распределении узлов {new_reasons}'
    elif adaptive_failures:
        details += f'. Повторное согласование общих узлов также не удалось ({sum(adaptive_failures.values())})'
    raise CompactLayoutError(f'C-grid: линии через щель найдены, но каркас собрать не удалось. {details}.'
                             + _slot_report(standard, adaptive, alternatives))


def build_compact_exterior(elements, layer_data, *, chord, far_radius, far_size,
                           growth, cell_limit, radial_rows=20, allow_curved_separator=False, align_wakes=False):
    """Build a conforming 14-block exterior around two existing O-grids."""
    from aero2d._structured_refine import _stable_mesh, finalize_blocks
    from aero2d.icem_multi import _key, _capped_radial_parameters

    layers, source_blocks, outlines, h0, raw = layer_data
    if len(outlines) != 2:
        raise CompactLayoutError("Компактная схема рассчитана на два контура.")
    # Input order sets the wall boundary tags. Use the geometrically upstream
    # envelope first in the layout without changing those tags.
    order = np.argsort([layers.nodes[ring, 0].min() for ring in outlines])
    outlines = [outlines[i] for i in order]
    pair = [layers.nodes[outline] for outline in outlines]
    heights = [_ring_step(layers, outline) for outline in outlines]
    last_height = .004*chord
    radius = far_radius*chord
    radial, far_growth = _capped_radial_parameters(
        last_height, float(np.sqrt(2)*radius), far_size*chord, growth)
    radial_count = len(radial)-1
    arguments = dict(chord=chord, first_heights=heights, radial_rows=radial_rows,
                     far_rows=radial_count, last_height=last_height, source_cells=layers.n_cells,
                     cell_limit=cell_limit, radius=radius)
    if align_wakes:
        from .icem_cgrid_reference import _trailing_edge

        # Transforming the slot and the rings can change which node is
        # closest to the edge; define the wake stations in physical space.
        arguments['wake_stations'] = tuple(
            int(np.argmin(np.linalg.norm(ring-_trailing_edge(elements[i]), axis=1)))
            for ring, i in zip(pair, order))
    separator = None
    standard, adaptive, alternatives = Counter(), Counter(), Counter()
    try:
        diagnostics = dict(stats=standard) if allow_curved_separator else {}
        M, F, upper, lower, rotation, plan = _mapped_nearfield(*pair, **arguments, **diagnostics)
    except StraightSeparatorError:
        if not allow_curved_separator:
            raise
        M, F, upper, lower, rotation, plan, separator = _curved_nearfield(pair, radial, arguments, diagnose=True)
    except CompactLayoutError:
        if not allow_curved_separator:
            raise
        try:
            M, F, upper, lower, rotation, plan = _mapped_nearfield(*pair, **arguments, adaptive=True, stats=adaptive)
        except CompactLayoutError:
            try:
                M, F, upper, lower, rotation, plan, separator = _recover_straight_slot(
                    pair, radial, arguments, alternatives)
            except CompactLayoutError as error:
                raise CompactLayoutError(str(error) + _slot_report(standard, adaptive, alternatives)) from error
    wall = {_key(a,b):int(owner) for (a,b), owner in zip(
        layers.face_nodes[layers.face_tag==1], layers.face_body[layers.face_tag==1])}
    far_grids = _farfield(M, F, upper, lower, radial, radius)
    joined = _JoinGrids(layers, rotation, chord, separator)
    for outline in outlines:
        joined.remember_outline(outline)
    for body, ring in zip(order, (M,F)):
        for sector, grid in enumerate(ring, 1):
            joined.add(grid, f"O-grid {body+1}, sector {sector}", True, body=int(body))
    joined.add(upper, "Upper slot cap", False)
    joined.add(lower, "Lower slot cap", False)
    for side, grid in enumerate(far_grids, 1):
        joined.add(grid, f"Farfield side {side}", True, far=True)
    mesh = _stable_mesh(joined.points, joined.cells, wall, joined.far, elements)
    if mesh.n_cells != plan['planned_cells']:
        raise AssertionError("O-grid: размер сетки не совпал с планом блоков")
    finalize_blocks(mesh, [*source_blocks, *joined.blocks], allow_corner_blocks=True)
    mesh.structured = True
    mesh.structured_generation = 2
    mesh.all_quad = True
    mesh.generator = "ICEM-style compact double O-grid"
    mesh.structured_requested_h0 = h0
    mesh.structured_seed_fluid_area = float(mesh.volume.sum())
    mesh.icem_report = dict(
        experimental=True,
        topology="two O-grids + shared slot interface + two caps + four farfield blocks",
        compact=True, blocks=len(source_blocks)+len(joined.blocks),
        wall_blocks=len(source_blocks), outer_blocks=len(joined.blocks),
        cells=mesh.n_cells, cell_limit=cell_limit, layer_cells=layers.n_cells,
        source_nodes=len(layers.nodes), first_height=h0,
        source_layers=[int(s['layers']) for s in raw],
        source_layer_kinds=["closed O" for _ in raw], far_rows=radial_count,
        far_growth=float(far_growth), **plan)
    return mesh
