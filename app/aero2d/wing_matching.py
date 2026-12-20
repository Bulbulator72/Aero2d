"""E30 area matching for 3D C-block construction only (adapted from Dot)."""
import numpy as np


def _min_edge(xy, edges):
    length = np.linalg.norm(xy[edges[:, 1]] - xy[edges[:, 0]], axis=1)
    small = np.full(len(xy), np.inf)
    for k in (0, 1):
        np.minimum.at(small, edges[:, k], length)
    return np.where(np.isfinite(small), small, 0.)


def _geometry(xy, cells):
    p = xy[cells]
    nxt = np.roll(p, -1, axis=1)
    a, b = nxt - p, np.roll(p, 1, axis=1) - p
    jac = a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]
    area = .5*np.abs(np.sum(p[..., 0]*nxt[..., 1] - p[..., 1]*nxt[..., 0], axis=1))
    return jac, area, p.mean(axis=1)


def _bounded(delta, limit):
    length = np.linalg.norm(delta, axis=1)
    return delta * np.minimum(1., limit/np.maximum(length, 1.e-30))[:, None]


def _match(mesh, raw, cap=None):
    """Shift shared edges toward the larger cell. Never change connectivity."""
    section = cap is None
    quad = np.array([c for c in mesh.cells if len(c) == 4])
    tri = np.array([c for c in mesh.cells if len(c) == 3])
    if not section:
        tri = np.vstack((tri, cap))

    def edges(cells):
        pairs = np.stack((cells, np.roll(cells, -1, axis=1)), axis=2)
        return np.sort(pairs.reshape(-1, 2), axis=1)

    pairs = np.vstack((edges(quad), edges(tri)))
    owner = np.r_[np.repeat(np.arange(len(quad)), 4),
                  np.repeat(len(quad)+np.arange(len(tri)), 3)]
    order = np.lexsort(pairs.T)
    same = np.all(pairs[order[:-1]] == pairs[order[1:]], axis=1)
    left, right = order[:-1][same], order[1:][same]
    # Stable sort puts the quad first when a triangle shares its edge.
    mixed = (owner[left] < len(quad)) & (owner[right] >= len(quad))
    i, j = owner[left[mixed]], owner[right[mixed]] - len(quad)
    joint = pairs[left[mixed]]
    locked = np.unique(mesh.face_nodes[mesh.face_tag == 2])
    if section:
        # Owner indices here refer to quad/tri lists, not mesh.cells order.
        wall = {tuple(sorted(e)) for e in mesh.face_nodes[mesh.face_tag == 1]}
        adjacent = np.unique(owner[[tuple(e) in wall for e in pairs]])
        locked = np.unique(np.r_[locked, quad[adjacent[adjacent < len(quad)]].ravel(),
                                 tri[adjacent[adjacent >= len(quad)]-len(quad)].ravel()])
    edges_all = np.unique(pairs, axis=0)
    shortest = _min_edge(raw, edges_all)
    new = raw.copy()
    jq, jt = _geometry(raw, quad)[0], _geometry(raw, tri)[0]
    step = .25 if section else .30
    for _ in range(12):
        _, qa, qc = _geometry(new, quad)
        _, ta, tc = _geometry(new, tri)
        # Transfer area d such that (large - d) / (small + d) = 3.
        diff = (np.maximum(0., qa[i]-3*ta[j]) - np.maximum(0., ta[j]-3*qa[i])) / 4
        active = diff != 0
        if not active.any():
            break
        a, b = joint[active].T
        vec = new[b] - new[a]
        length = np.linalg.norm(vec, axis=1)
        normal = np.column_stack((-vec[:, 1], vec[:, 0])) / length[:, None]
        direction = qc[i[active]] - tc[j[active]]
        normal *= np.sign((direction*normal).sum(axis=1))[:, None]
        delta = normal * (step*diff[active]/length)[:, None]
        shifts = np.zeros_like(new)
        counts = np.zeros(len(new))
        for ids in (a, b):
            np.add.at(shifts, ids, delta)
            np.add.at(counts, ids, 1)
        shifts /= np.maximum(1, counts[:, None])
        shifts[locked] = 0.
        shifts = _bounded(shifts, (.15 if section else .12)*shortest)
        for scale in (1., .5, .25, .125, .0625):
            trial = raw + _bounded((new + scale*shifts) - raw, .65*shortest)
            if (np.all(_geometry(trial, quad)[0]*jq >= .30*jq**2)
                    and np.all(_geometry(trial, tri)[0]*jt >= .30*jt**2)):
                new = trial
                break
        else:
            break
    return new, edges_all, shortest


def match_profile(mesh):
    return _match(mesh, mesh.nodes)[0]


def match_tail(points, z, count, rows, mesh, cap):
    """Propagate the final section correction only outside all tip layers."""
    tail = points[count*len(mesh.nodes):].reshape(len(z)-count, -1, 3)[rows+1:]
    ref = tail[-1, :, :2].copy()
    new, edges, shortest = _match(mesh, ref, cap)
    active = np.any(new != ref, axis=1)
    delta = (new-ref)[active]
    start = z[count+rows]
    depth = (z[count+rows+1:]-start)/(z[-1]-start)
    for plane, u in zip(tail, depth):
        local = _min_edge(plane[:, :2], edges)
        factor = np.clip(local[active]/np.maximum(shortest[active], 1.e-30), .1, 2.)
        plane[active, :2] += delta*(u**.65*factor[:, None])
