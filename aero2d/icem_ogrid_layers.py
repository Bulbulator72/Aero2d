"""Periodic near-wall blocks for the ICEM-style O-grid mesh generator."""
from __future__ import annotations

import numpy as np

from ._cblock_closed import (
    _graded_fan_wall,
    _layers as _heights,
    _miter,
    _refine_linear_graded,
    _refined_thickness,
    _segments_cross,
)
from ._structured_layers import _patch
from ._structured_refine import _key, _stable_mesh
from .cblock import _seg_dist
from .icem_multi import _cross_quality


_FAN_TURN = 50.0


def _wall_polygon(element, chord):
    wall = np.column_stack((element.x, element.y)).astype(float)
    if len(wall) > 1 and np.linalg.norm(wall[0] - wall[-1]) < 1e-12 * chord:
        wall = wall[:-1]
    if len(wall) < 4 or not np.isfinite(wall).all():
        raise ValueError("O-grid: a wall must have at least four finite vertices")
    local = wall - wall[0]
    following = np.roll(local, -1, axis=0)
    area = np.sum(local[:, 0] * following[:, 1] - following[:, 0] * local[:, 1])
    lengths = np.linalg.norm(following - local, axis=1)
    if area == 0 or np.any(lengths <= 1e-14 * chord) or _segments_cross(wall):
        raise ValueError("O-grid: a wall contour is degenerate or self-intersecting")
    return wall if area > 0 else wall[::-1]


def _even_wall(wall, arc):
    """Keep the interface division count even for the exterior blocks."""
    if len(wall) % 2 == 0:
        return wall, arc
    following = np.roll(wall, -1, axis=0)
    lengths = np.linalg.norm(following - wall, axis=1)
    index = int(np.argmax(lengths))
    middle = .5 * (wall[index] + following[index])
    return (np.insert(wall, index + 1, middle, axis=0),
            np.insert(arc, index + 1, arc[index] + .5 * lengths[index]))


def _first_ring(wall, h0):
    """Exact offset at the wall, with all-quad fans at sharp convex tips."""
    edge = np.roll(wall, -1, axis=0) - wall
    tangent = edge / np.linalg.norm(edge, axis=1)[:, None]
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    before = np.roll(tangent, 1, axis=0)
    turn = np.arctan2(before[:, 0]*tangent[:, 1] - before[:, 1]*tangent[:, 0],
                      np.einsum('ij,ij->i', before, tangent))
    denominator = 1. + np.einsum('ij,ij->i', np.roll(normal, 1, axis=0), normal)
    fans = turn > np.radians(_FAN_TURN)
    if np.any((~fans) & (denominator < 1e-7)):
        raise ValueError("O-grid: a concave cusp has no room for a wall layer")
    first, last, bases, offsets, sectors = [], [], [], [], []
    for index, angle in enumerate(turn):
        start = len(bases)
        first.append(start)
        if fans[index]:
            # Two or four equal arc intervals. Two consecutive intervals
            # enclose a convex quad with the actual tip as its fourth node.
            intervals = 2 if angle <= np.radians(135.) else 4
            alpha = np.arctan2(normal[index-1, 1], normal[index-1, 0])
            angles = alpha + np.linspace(0., angle, intervals+1)
            bases.extend([index] * (intervals+1))
            directions = np.column_stack((np.cos(angles), np.sin(angles)))
            # Each pair of rays bounds a parallelogram at the wall corner.
            # Its side endpoints still sit exactly h0 from the wall segments.
            directions[1:-1:2] = directions[:-2:2] + directions[2::2]
            offsets.extend(directions)
            sectors.extend((index, i) for i in range(start, start+intervals, 2))
        else:
            bases.append(index)
            offsets.append((normal[index-1] + normal[index]) / denominator[index])
        last.append(len(bases)-1)
    bases = np.asarray(bases, dtype=int)
    first, last = np.asarray(first, dtype=int), np.asarray(last, dtype=int)
    return wall[bases] + h0*np.asarray(offsets), bases, first, last, sectors


def _layer_topology(first, last, sectors, n_layers):
    wall_size = len(first)
    ring_size = last[-1] + 1
    wall_ids = np.arange(wall_size)
    following = np.roll(wall_ids, -1)
    rings = wall_size + np.arange(n_layers*ring_size).reshape(n_layers, ring_size)
    quads_wall = np.column_stack((wall_ids, rings[0, last],
                                  rings[0, np.roll(first, -1)], following))
    quads_tip = np.asarray([(index, rings[0, i], rings[0, i+1], rings[0, i+2])
                            for index, i in sectors], dtype=int).reshape(-1, 4)
    quads_ring = np.stack((rings[:-1], rings[1:],
                           np.roll(rings[1:], -1, axis=1),
                           np.roll(rings[:-1], -1, axis=1)), axis=-1).reshape(-1, 4)
    return rings, np.vstack((quads_wall, quads_tip, quads_ring))


def _patches(nodes, quads, rings, first, last, sectors, body):
    """One periodic O ring, plus first-row patches only if a fan is needed."""
    wall_size = len(first)
    if not sectors:
        grid = np.vstack((np.arange(wall_size), rings))
        band_ids = np.arange(len(quads)).reshape(len(rings), wall_size)
        return [_patch(nodes, quads, np.column_stack((grid, grid[:, 0])), band_ids,
                       'closed_layer', f'body {body+1} O-grid', 0)]

    ring_start = wall_size + len(sectors)
    band_ids = np.arange(ring_start, len(quads)).reshape(len(rings)-1, rings.shape[1])
    result = [_patch(nodes, quads, np.column_stack((rings, rings[:, 0])), band_ids,
                     'closed_layer', f'body {body+1} O-grid', 0)]
    boundaries = np.flatnonzero(first != last)
    for start, end in zip(boundaries, np.r_[boundaries[1:], boundaries[0]+wall_size]):
        indices = np.arange(start, end) % wall_size
        terminal = end % wall_size
        upper = np.r_[rings[0, last[indices]], rings[0, first[terminal]]]
        grid = np.vstack((np.r_[indices, terminal], upper))
        result.append(_patch(nodes, quads, grid, indices[None, :],
                             'corner_layer', f'body {body+1} first wall row', 0))
    for k, (index, _) in enumerate(sectors):
        ci = wall_size + k
        a, b, c, d = quads[ci]
        result.append(_patch(nodes, quads, [[a, b], [d, c]], [[ci]],
                             'corner_layer', f'body {body+1} tip {index}', 0))
    return result


def _clearance(wall, obstacles):
    edge = np.roll(wall, -1, axis=0) - wall
    lengths = np.linalg.norm(edge, axis=1)
    tangent = edge / lengths[:, None]
    before = np.roll(tangent, 1, axis=0)
    turn = np.arctan2(before[:, 0]*tangent[:, 1] - before[:, 1]*tangent[:, 0],
                      np.einsum('ij,ij->i', before, tangent))
    # Small digitization kinks are accommodated by smoothing outward offsets.
    # A recessed corner with a substantial turn still limits the layer width.
    radius = .5*(lengths+np.roll(lengths, 1)) / np.maximum(2*np.sin(.5*np.abs(turn)), 1e-12)
    maximum = np.where(turn < np.radians(-8.), .30*radius, np.inf)
    if len(obstacles):
        chunks = [_seg_dist(wall[i:i+128], obstacles) for i in range(0, len(wall), 128)]
        maximum = np.minimum(maximum, .30*np.concatenate(chunks))
    return maximum


def _insert_first_height(wall, rows, h0, first_height, ratio, bases, first, last,
                         sectors, cell_limit):
    """Split the accepted seed's inner bands without changing its outer rings.

    The seed height controls the wall sampling and the proved exterior shape.
    A smaller reference first height must therefore refine this geometry,
    rather than regenerate it with different sampling and corner choices.
    """
    if first_height == h0:
        return rows, dict(seed_first_height=h0, first_height=first_height,
                          inserted_rows=0, first_height_bridge_rows=0)
    if not np.isfinite(first_height) or not 0. < first_height < h0:
        raise ValueError("O-grid: reference first height must be positive and no larger than the seed height")
    count = max(2, int(np.ceil(np.log1p(h0 / first_height * (ratio - 1.)) / np.log(ratio))))
    # Keep every original row. One midpoint in the following seed band avoids
    # an abrupt jump from the last small inserted step to a whole seed step.
    bridge_rows = int(len(rows) > 1)
    new_count = len(rows) + count - 1 + bridge_rows
    cell_count = len(wall) + len(sectors) + (new_count - 1) * len(bases)
    if cell_count > cell_limit:
        raise ValueError(f"O-grid: reference first-height rows need {cell_count:,} cells, budget remaining {cell_limit:,}")
    low, high = 0., ratio
    powers = np.arange(count)
    for _ in range(65):
        growth = .5 * (low + high)
        if first_height * np.sum(growth ** powers) > h0:
            high = growth
        else:
            low = growth
    growth = .5 * (low + high)
    heights = first_height * np.cumsum(growth ** powers)
    heights[-1] = h0
    if np.any(np.diff(heights) <= 0.):
        raise ValueError("O-grid: reference first-height rows collapse at floating point precision")
    origin = wall[bases]
    inserted = [origin + (height / h0) * (rows[0] - origin) for height in heights[:-1]]
    # Direct construction keeps the physical normal height independent of
    # subtraction/scale roundoff in the legacy first ring.
    inserted[0] = _first_ring(wall, first_height)[0]
    if bridge_rows:
        bridge = rows[0] + .5 * (rows[1] - rows[0])
        result = [*inserted, rows[0], bridge, *rows[1:]]
    else:
        result = [*inserted, *rows]
    edge = np.roll(wall, -1, axis=0) - wall
    normal = np.column_stack((edge[:, 1], -edge[:, 0])) / np.linalg.norm(edge, axis=1)[:, None]
    after = np.roll(first, -1)
    offsets = np.stack((result[0][last] - wall,
                        result[0][after] - np.roll(wall, -1, axis=0)), axis=1)
    measured = np.einsum('nkj,nj->nk', offsets, normal)
    tolerance = max(1e-9 * first_height,
                    64. * np.finfo(float).eps * max(1., float(np.max(np.abs(wall)))))
    if not np.allclose(measured, first_height, rtol=1e-9, atol=tolerance):
        raise ValueError("O-grid: reference first row does not preserve the requested wall-normal height")
    if not np.array_equal(result[-1], rows[-1]):
        raise ValueError("O-grid: reference refinement moved the exterior ring")
    return result, dict(seed_first_height=h0, first_height=first_height,
                        inserted_rows=len(result) - len(rows), first_height_growth=growth,
                        first_height_bridge_rows=bridge_rows,
                        first_height_max_error=float(np.max(np.abs(measured - first_height))))


def _build_wall(wall, h0, ratio, thickness, surface_size, obstacles, body, cell_limit=400_000,
                first_height=None, layer_count=0):
    from matplotlib.path import Path

    if layer_count:
        rows = layer_count
    else:
        rows = np.logaddexp(0., np.log(thickness)+np.log(ratio-1.)-np.log(h0)) / np.log(ratio)
    perimeter = np.linalg.norm(np.roll(wall, -1, axis=0)-wall, axis=1).sum()
    minimum_wall_count = max(len(wall), perimeter/(1.3*surface_size))
    if max(3., rows) * minimum_wall_count > cell_limit:
        raise ValueError(f"O-grid around element {body+1}: wall layers alone exceed the remaining cell budget ({cell_limit:,})")
    n_layers = layer_count or max(3, int(np.ceil(rows)))
    minimum_thickness = n_layers*h0 if layer_count else 1.025*n_layers*h0
    if thickness < minimum_thickness:
        raise ValueError("O-grid: requested wall-layer thickness cannot contain the first-height rows")
    coarse = _refine_linear_graded(wall, surface_size)
    wall, arc, coarse_arc = _graded_fan_wall(coarse, h0, surface_size, _FAN_TURN)
    wall, arc = _even_wall(wall, arc)
    first_row, bases, first, last, sectors = _first_ring(wall, h0)
    cell_count = len(wall) + len(sectors) + (n_layers-1)*len(first_row)
    if cell_count > cell_limit:
        raise ValueError(f"O-grid around element {body+1}: wall layers alone need {cell_count:,} cells, budget remaining {cell_limit:,}")
    rings, quads = _layer_topology(first, last, sectors, n_layers)
    outer_ids = rings[-1]
    clearance = _clearance(coarse, obstacles)
    if float(clearance.min()) < minimum_thickness:
        raise ValueError(f"O-grid around element {body+1}: insufficient room for the requested wall rows")
    best_quality = -np.inf
    error = None
    wall_path = Path(wall)
    for scale in (1., .75, .50, .35, .20):
        coarse_target = np.minimum(max(scale*thickness, minimum_thickness), clearance)
        interpolated = np.interp(arc, coarse_arc, np.r_[coarse_target, coarse_target[0]])
        target = _refined_thickness(wall, h0, n_layers, interpolated)
        if layer_count:
            target = np.minimum(target, interpolated)
        heights = _heights(h0, target[bases], n_layers)
        # Grading later directions diffuses sharp changes of ring width from
        # the original polygon while keeping the prescribed first row fixed.
        for smoothing in (2, 5, 0):
            try:
                rows = [first_row]
                for increment in np.diff(heights, axis=1).T[1:]:
                    direction = _miter(rows[-1])
                    for _ in range(smoothing):
                        direction = .25*np.roll(direction, 1, axis=0) + .50*direction + .25*np.roll(direction, -1, axis=0)
                    rows.append(rows[-1] + direction*increment[:, None])
                nodes = np.vstack([wall, *rows])
                _, sine = _cross_quality(nodes[quads])
                quality = float(sine.min())
                best_quality = max(best_quality, quality)
                if not np.isfinite(quality) or quality < .5:
                    continue
                outline = nodes[outer_ids]
                if (_segments_cross(outline) or _segments_cross(outline, wall)
                        or not Path(outline).contains_points(wall).all()
                        or wall_path.contains_points(outline).any()):
                    raise ValueError("outer ring intersects the wall or itself")
                refinement = {}
                output_rows, output_rings, output_quads = rows, rings, quads
                if first_height is not None:
                    output_rows, refinement = _insert_first_height(
                        wall, rows, h0, first_height, ratio, bases, first, last, sectors, cell_limit)
                    output_rings, output_quads = _layer_topology(first, last, sectors, len(output_rows))
                    nodes = np.vstack([wall, *output_rows])
                    cross, sine = _cross_quality(nodes[output_quads])
                    quality = float(sine.min())
                    if not np.isfinite(nodes).all() or not np.isfinite(sine).all() or np.any(cross <= 0.) or quality < .5:
                        raise ValueError("reference first-height refinement creates a folded or low-quality cell")
                return dict(nodes=nodes, quads=output_quads, outline=output_rings[-1],
                            wall=np.column_stack((np.arange(len(wall)), np.roll(np.arange(len(wall)), -1))),
                            blocks=_patches(nodes, output_quads, output_rings, first, last, sectors, body),
                            layers=len(output_rows), closed_wall=True, wake_len=0.,
                            stats=dict(min_quality=quality, wall_vertices=len(wall),
                                       fan_corners=int(np.count_nonzero(first != last)),
                                       fan_quads=len(sectors), thickness_scale=scale, smoothing=smoothing,
                                       **refinement))
            except ValueError as caught:
                error = caught
    if error is None:
        error = ValueError(f"best wall-layer Quality {best_quality:.4g} is below 0.5")
    raise ValueError(f"O-grid around element {body+1}: {error}")


def _layers(elements, chord, re, yplus, ratio, thickness, surface_size,
            wake_block, wake_size, wake_h1_growth, *, cell_limit=400_000, first_height=None,
            layer_count=0):
    """Return closed source blocks and conformal, even exterior interfaces.

    The wake settings are accepted alongside the older backend. The wall
    rings stop at their local layer thickness, so wake meshing is exterior.
    ``first_height`` refines an accepted legacy seed while retaining its wall
    polygon and outer interface exactly; ``yplus`` still defines that seed.
    """
    from matplotlib.path import Path

    if (not all(np.isfinite(v) and v > 0 for v in (chord, re, yplus, thickness, surface_size))
            or not np.isfinite(ratio) or ratio <= 1.):
        raise ValueError("O-grid: positive dimensions and layer growth greater than one are required")
    cf = .026 * re**(-1./7.)
    h0 = float(yplus*chord/(re*np.sqrt(cf/2.)))
    if not np.isfinite(h0) or h0 <= 0.:
        raise ValueError("O-grid: the calculated first wall height is not positive and finite")
    if first_height is not None:
        first_height = float(first_height)
        if not np.isfinite(first_height) or not 0. < first_height <= h0:
            raise ValueError("O-grid: reference first height must be positive and no larger than the seed height")
    if layer_count and (not isinstance(layer_count, (int, np.integer)) or layer_count < 3):
        raise ValueError("O-grid: задайте целое число пристеночных рядов не меньше 3.")
    if layer_count and first_height is not None:
        raise ValueError("O-grid: отдельное сгущение первой высоты меняет число рядов.")
    walls = [_wall_polygon(element, chord) for element in elements]
    if not walls:
        raise ValueError("O-grid: at least one wall contour is required")
    wall_segments = [np.stack((wall, np.roll(wall, -1, axis=0)), axis=1) for wall in walls]
    raw, nodes, cells, blocks, outlines, wall_edges, far_edges = [], [], [], [], [], {}, set()
    node_offset = cell_offset = 0
    for body, wall in enumerate(walls):
        others = [segments for index, segments in enumerate(wall_segments) if index != body]
        obstacles = np.concatenate(others) if others else ()
        source = _build_wall(wall, h0, ratio, thickness, surface_size, obstacles, body,
                             cell_limit-cell_offset, first_height=first_height, layer_count=layer_count)
        outer = source['nodes'][source['outline']]
        for other in raw:
            other_outer = other['nodes'][other['outline']]
            if (_segments_cross(outer, other_outer) or Path(outer).contains_point(other_outer[0])
                    or Path(other_outer).contains_point(outer[0])):
                raise ValueError("O-grid: кольца элементов пересекаются или вложены одно в другое")
        raw.append(source)
        nodes.append(source['nodes'])
        cells.append(source['quads'] + node_offset)
        blocks.extend(dict(block, node_ids=block['node_ids']+node_offset,
                           cell_ids=block['cell_ids']+cell_offset, body=body)
                      for block in source['blocks'])
        wall_edges.update({_key(a+node_offset, b+node_offset): body for a, b in source['wall']})
        outline = source['outline'] + node_offset
        outlines.append(outline)
        far_edges.update(_key(a, b) for a, b in zip(outline, np.roll(outline, -1)))
        node_offset += len(source['nodes'])
        cell_offset += len(source['quads'])
    layers = _stable_mesh(np.vstack(nodes), np.vstack(cells), wall_edges, far_edges, elements)
    return layers, blocks, outlines, h0 if first_height is None else first_height, raw
