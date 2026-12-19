"""Local point insertion on the existing RANS polyline (no contour displacement)."""
from __future__ import annotations

from hashlib import sha256

import numpy as np

from .geometry import Airfoil


def profile_key(af):
    bodies = af if isinstance(af, list) else [af]
    h = sha256()
    for body in bodies:
        p = np.ascontiguousarray(body.coords(), dtype="<f8")
        h.update(str(p.shape).encode("ascii"))
        h.update(p.tobytes())
    return h.hexdigest()


def closest_segment(af, xy, transform, max_dist=12.):
    """Nearest interior point on a stored segment, measured in screen pixels."""
    bodies = af if isinstance(af, list) else [af]
    best = None
    p = np.asarray(xy)
    for k, body in enumerate(bodies):
        v = np.asarray(transform(body.coords()))
        if len(v) < 2:
            continue
        delta = np.roll(v, -1, axis=0) - v
        length2 = np.sum(delta * delta, axis=1)
        t = np.divide(np.sum((p - v) * delta, axis=1), length2,
                      out=np.zeros_like(length2, dtype=float), where=length2 > 0)
        # Use the visible segments, including short ones and the regions near
        # vertices. A click chooses a segment; it never sets the split fraction.
        diff = v + np.clip(t, 0., 1.)[:, None] * delta - p
        dist = np.where(length2 > 0, np.sum(diff * diff, axis=1), np.inf)
        # At a shared vertex prefer the segment whose projection is closer to
        # its middle; the hover highlight makes the choice visible.
        bias = np.abs(np.clip(t, 0., 1.) - .5)
        i = int(np.lexsort((bias, dist))[0])
        score = (dist[i], bias[i])
        if dist[i] <= max_dist**2 and (best is None or score < best[0]):
            # Closing segment is included; for coincident TE points it has zero length.
            best = score, k, i
    return None if best is None else best[1:]


def subdivided(af, edits):
    """Interior fractions on selected segments, preserving all existing vertices."""
    bodies = af if isinstance(af, list) else [af]
    result = list(bodies)
    for b, splits in edits.items():
        if not splits:
            continue
        element = bodies[b]
        p = element.coords()
        new = []
        for i, a in enumerate(p):
            new.append(a)
            if i not in splits:
                continue
            z = p[(i + 1) % len(p)]
            if np.array_equal(a, z):
                continue
            for t in sorted(set(splits[i])):
                if not 0. < t < 1.:
                    raise ValueError("Новая точка должна быть внутри отрезка.")
                q = a + t * (z - a)
                if not np.array_equal(new[-1], q) and not np.array_equal(z, q):
                    new.append(q)
        v = np.asarray(new)
        result[b] = Airfoil(v[:, 0], v[:, 1], element.name)
    return result if isinstance(af, list) else result[0]
