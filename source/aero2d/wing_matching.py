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


def match_tail(points, z, count, rows, mesh, cap, *, power=.65):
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
        plane[active, :2] += delta*(u**power*factor[:, None])


def balance_cap(mesh, extra, cap):
    """Redistribute free cap vertices without changing the boundary or Z spacing."""
    fixed = len(mesh.nodes)
    raw = np.vstack((mesh.nodes, extra))
    xy = raw.copy()
    quads = np.array([cell for cell in mesh.cells if len(cell) == 4])
    areas = _geometry(raw, quads)[1]
    wall = {tuple(sorted(e)) for e in mesh.face_nodes[mesh.face_tag == 1]}
    border = {}
    for cell, area in zip(quads, areas):
        for edge in zip(cell, np.roll(cell, -1)):
            key = tuple(sorted(edge))
            if key in wall:
                border[key] = area

    # The base is a fixed contour segment. Only the normal component
    # of the opposite vertex sets the triangle's area. Leave a margin
    # below a 4:1 jump for the deformation of the swept columns.
    tri_area = _geometry(xy, cap)[1]
    joints = []
    for j, tri in enumerate(cap):
        for a, b, apex in (tri, tri[[1, 2, 0]], tri[[2, 0, 1]]):
            area = border.get(tuple(sorted((a, b))))
            if area is None:
                continue
            joints.append((j, area))
            if apex < fixed:
                continue
            target = np.clip(tri_area[j], area/3.95, area*3.95)
            if target == tri_area[j]:
                continue
            dx, dy = xy[b] - xy[a]
            normal = np.array([-dy, dx])/np.hypot(dx, dy)
            height = normal @ (xy[apex] - xy[a])
            xy[apex] += normal*height*(target/tri_area[j] - 1.)

    # Reject folds and avoid worsening the peak border ratio on other profiles.
    if not joints:
        return extra
    idx, ref = map(np.asarray, zip(*joints))
    def peak(values):
        ratio = values[idx]/ref
        return np.maximum(ratio, 1./ratio).max()

    jac, before, _ = _geometry(raw, cap)
    for scale in (1., .5, .25, .125):
        trial = raw + scale*(xy-raw)
        new_jac, after, _ = _geometry(trial, cap)
        if np.all(new_jac*jac >= .5*jac**2) and peak(after) <= peak(before):
            return trial[fixed:]
    return extra
