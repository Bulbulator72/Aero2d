"""Optional panel-guided bending of the downstream reference C-grid only.

This is a geometric guide, not a RANS wake prediction. Surface layers, the
first two downstream rows and the outer/side boundaries remain fixed. An
unreliable panel field or an unsafe deformation leaves the input unchanged.
"""
from __future__ import annotations

import numpy as np


def _smooth(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _corner_determinants(grid):
    a, b = grid[:-1, :-1], grid[1:, :-1]
    c, d = grid[1:, 1:], grid[:-1, 1:]
    return np.stack((_cross(b-a, d-a), _cross(c-b, a-b),
                     _cross(d-c, b-c), _cross(a-d, c-d)), axis=-1)


def _inside(point, polygon):
    """Crossing test; trace points must stay outside all panel contours."""
    a, b = polygon[:-1], polygon[1:]
    hit = (a[:, 1] > point[1]) != (b[:, 1] > point[1])
    den = b[:, 1] - a[:, 1]
    crossing_x = a[:, 0] + ((point[1] - a[:, 1]) / np.where(hit, den, 1.)) * (b[:, 0]-a[:, 0])
    return bool(np.count_nonzero(hit & (point[0] < crossing_x)) % 2)


def _panel_field(elements, chord, alpha):
    from .geometry import repanel
    from .multi import MultiPanelSolver
    from .panel import vortex_velocity_influence

    spans = [float(np.ptp(element.x)) for element in elements]
    main = int(np.argmax(spans))
    coarse = [repanel(element, 61 if body == main else 51, keep_frame=True)
              for body, element in enumerate(elements)]
    panels = MultiPanelSolver(coarse, chord=chord)
    if not np.isfinite(panels.cond) or panels.cond > 1.e13:
        raise ValueError('ill-conditioned coarse panel system')
    gamma = panels.gamma(alpha)
    if any(not np.isfinite(g).all() or np.max(np.abs(g)) > 100. for g in gamma):
        raise ValueError('unreliable coarse panel strengths')
    direction = np.array([np.cos(np.radians(alpha)), np.sin(np.radians(alpha))])
    polygons = [np.column_stack((x, y)) for x, y in panels.els]

    def slope(point):
        if any(_inside(point, polygon) for polygon in polygons):
            raise ValueError('panel trace intersects an element')
        velocity = direction.copy()
        with np.errstate(divide='raise', invalid='raise', over='raise'):
            for (x, y), g in zip(panels.els, gamma):
                u, v = vortex_velocity_influence(x, y, point[None, 0], point[None, 1])
                velocity += np.array([u[0] @ g, v[0] @ g])
        speed = float(np.linalg.norm(velocity))
        if (not np.isfinite(velocity).all() or not .05 < speed < 20.
                or velocity[0] < .2 * speed or velocity @ direction < .2 * speed):
            raise ValueError('panel trace is not reliably downstream')
        result = float(velocity[1] / velocity[0])
        if abs(result) > 1.5:
            raise ValueError('excessive panel wake slope')
        return result

    return slope, dict(method='coarse inviscid multi-panel streamlines',
                       condition=float(panels.cond), panels=[len(x)-1 for x, _ in panels.els])


def _trace(slope, start, end_x, chord):
    # Integrate y(x), rather than an unconstrained arc-length trace: x remains
    # strictly increasing, and reverse/stagnating panel flow is rejected above.
    count = max(3, min(257, int(np.ceil((end_x-start[0])/(.04*chord)))+1))
    x = np.linspace(start[0], end_x, count)
    y = np.empty(count)
    y[0] = start[1]
    for row in range(1, count):
        step = x[row] - x[row-1]
        previous = np.array([x[row-1], y[row-1]])
        middle = previous + .5 * step * np.array([1., slope(previous)])
        y[row] = y[row-1] + step * slope(middle)
    return np.column_stack((x, y))


def guide_wakes(points, right, lanes, elements, chord, *, length, strength, alpha=10.1):
    """Return a cautiously panel-guided copy of points and diagnostic info.

    ``right`` is the complete downstream block's node-id grid. Lane tuples
    are ``(body, tip_xy, absolute_low_col, absolute_center_col, absolute_high_col)``.
    ``length`` is in reference chords, measured downstream from each tip;
    ``strength`` is a blend in [0, 1]. Only y coordinates of free block nodes
    are moved. The original geometric block remains the fallback.
    """
    original = np.asarray(points, dtype=float)
    output = original.copy()
    info = dict(requested=True, applied=False, alpha=None, lanes=[],
                length_in_chords=None, requested_strength=None,
                accepted_strength=0., fallback=None)

    def fallback(reason):
        info['fallback'] = str(reason)
        for lane in info['lanes']:
            lane['applied'] = False
        return original.copy(), info

    try:
        chord, length, strength, alpha = map(float, (chord, length, strength, alpha))
        info.update(alpha=alpha, length_in_chords=length, requested_strength=strength)
        ids = np.asarray(right)
        if (original.ndim != 2 or original.shape[1] != 2 or not np.isfinite(original).all()
                or ids.ndim != 2 or min(ids.shape) < 5
                or not np.issubdtype(ids.dtype, np.integer) or ids.min() < 0 or ids.max() >= len(original)
                or not np.isfinite([chord, length, strength, alpha]).all()
                or chord <= 0 or length < 0 or not 0 <= strength <= 1):
            return fallback('invalid optional wake-guide input')
        if length == 0 or strength == 0:
            return fallback('wake guidance disabled')
        if not elements or not lanes:
            return fallback('no elements or wake lanes')
        nr, nc = ids.shape
        ordered = sorted(lanes, key=lambda item: item[3])
        centers = [int(item[3]) for item in ordered]
        if len(set(centers)) != len(centers):
            return fallback('overlapping wake lane centers')
        for body, tip, low, center, high in ordered:
            if (any(int(value) != value for value in (body, low, center, high))
                    or not 0 <= int(body) < len(elements) or not 0 < low < center < high < nc-1
                    or np.asarray(tip).shape != (2,) or not np.isfinite(tip).all()):
                return fallback('invalid wake lane bounds')
        grid = original[ids]
        determinants = _corner_determinants(grid)
        # The ordering of the right block may be either orientation. Require
        # strictly convex original quads and preserve each corner's own sign.
        scale = max(float(np.max(np.abs(determinants))), np.finfo(float).tiny)
        if (np.min(np.abs(determinants)) <= 1.e-14*scale
                or np.any(np.sign(determinants) != np.sign(np.median(determinants)))):
            return fallback('geometric block is not strictly convex')
        slope, panel_info = _panel_field(elements, chord, alpha)
        info.update(panel_info)
        arc = np.c_[np.zeros(nr), np.cumsum(np.linalg.norm(np.diff(grid, axis=1), axis=2), axis=1)]
        displacement = np.zeros((nr, nc))
        successful = 0
        for lane_number, (body, tip, low, center, high) in enumerate(ordered):
            center = int(center)
            x = grid[:, center, 0]
            lane_info = dict(body=int(body), columns=[int(low), center, int(high)], applied=False)
            info['lanes'].append(lane_info)
            if np.any(np.diff(x[1:]) <= 0.):
                lane_info['fallback'] = 'geometric wake is not monotone in x'
                continue
            end_x = min(float(tip[0]) + length*chord, float(x[-1]))
            if end_x <= x[1] + .02*chord:
                lane_info['fallback'] = 'requested reach ends before the free wake rows'
                continue
            try:
                trace = _trace(slope, grid[1, center], end_x, chord)
            except (ValueError, ArithmeticError, FloatingPointError) as error:
                lane_info['fallback'] = str(error)
                continue
            station = np.clip((x-x[1])/(end_x-x[1]), 0., 1.)
            envelope = _smooth(station/.2) * _smooth((1.-station)/.3)
            target = np.interp(x, trace[:, 0], trace[:, 1]) - grid[:, center, 1]
            shift = strength * envelope * target
            previous_center = centers[lane_number-1] if lane_number else 0
            next_center = centers[lane_number+1] if lane_number+1 < len(centers) else nc-1
            left = .5*(arc[:, previous_center]+arc[:, center]) if lane_number else arc[:, 0]
            right_edge = .5*(arc[:, next_center]+arc[:, center]) if lane_number+1 < len(centers) else arc[:, -1]
            radius_left, radius_right = arc[:, center]-left, right_edge-arc[:, center]
            radius = np.minimum(radius_left, radius_right)
            # Each neighboring wake can consume at most a tenth of their
            # initial separation. Lateral blending ends at their midline.
            shift = np.clip(shift, -.2*radius, .2*radius)
            weight_left = (arc-left[:, None])/np.maximum(radius_left[:, None], 1.e-30*chord)
            weight_right = (right_edge[:, None]-arc)/np.maximum(radius_right[:, None], 1.e-30*chord)
            weight = _smooth(np.minimum(weight_left, weight_right))
            displacement += shift[:, None]*weight
            nonzero = bool(np.any(shift))
            lane_info.update(trace=trace.tolist(), maximum_requested_shift=float(np.max(np.abs(shift))),
                             clipped_to_lane_separation=True, applied=nonzero)
            successful += int(nonzero)
        if not successful or not np.any(displacement):
            return fallback('no reliable nonzero downstream panel guidance')
        fixed = np.unique(np.r_[ids[:2].ravel(), ids[-1], ids[:, 0], ids[:, -1]])
        # Backtrack the whole deformation together: preserve the clearance
        # between lanes and avoid accepting a folded or collapsed quad.
        for fraction in (1., .5, .25, .125, .0625, .03125):
            output = original.copy()
            output[ids, 1] += fraction*displacement
            output[fixed] = original[fixed]
            candidate = _corner_determinants(output[ids])
            relative = candidate/determinants
            if np.isfinite(candidate).all() and np.min(relative) >= .35:
                for lane in info['lanes']:
                    if lane.get('applied'):
                        lane['maximum_accepted_shift'] = fraction*lane['maximum_requested_shift']
                info.update(applied=True, fallback=None, accepted_strength=strength*fraction,
                            maximum_displacement=float(np.max(np.linalg.norm(output-original, axis=1))),
                            minimum_corner_determinant_ratio=float(np.min(relative)),
                            first_two_rows_fixed=True, far_and_side_boundaries_fixed=True)
                return output, info
        return fallback('panel-guided deformation would fold or collapse downstream cells')
    except (ValueError, TypeError, IndexError, ImportError, np.linalg.LinAlgError, ArithmeticError) as error:
        return fallback('optional panel guidance unavailable: '+str(error))
