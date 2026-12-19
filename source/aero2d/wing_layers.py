"""Conforming prism columns on a triangulated half-wing in SI coordinates."""
import math
import numpy as np


def levels(count, first, growth):
    if not (0 <= count <= 80 and int(count) == count):
        raise ValueError("Число рядов призм должно быть целым от 0 до 80")
    if not count:
        return np.empty(0)
    if not (0 < first < math.inf and 1 <= growth <= 1.5):
        raise ValueError("Нужны положительная высота первого ряда и рост от 1 до 1,5")
    with np.errstate(over="ignore"):
        h = np.cumsum(first * growth ** np.arange(int(count)))
    if not np.isfinite(h[-1]):
        raise ValueError("Слишком большая суммарная толщина призм")
    return h


def adjacent(points,cells,wall):
    """Find the unique adjacent air tetrahedron and opposite vertex of each boundary triangle."""
    on_wall = np.zeros(len(points),bool)
    on_wall[wall] = True
    indices = np.flatnonzero(on_wall[cells].sum(axis=1)>=3)
    candidates = cells[indices]
    opposite = {}
    for i in range(4):
        faces = np.delete(candidates,i,axis=1)
        valid = on_wall[faces].all(axis=1)
        for key,other,idx in zip(np.sort(faces[valid],axis=1), candidates[valid,i],indices[valid]):
            pair = tuple(key)
            opposite[pair] = (other,idx) if pair not in opposite else None
    ids = [opposite.get(tuple(f)) for f in np.sort(wall,axis=1)]
    if None in ids:
        raise ValueError("Нет единственного тетраэдра у грани крыла")
    return np.asarray(ids).T


def oriented_wall(points, cells, wall):
    """Orient every triangle into its adjacent air tetrahedron, independent of CAD face sense."""
    ids,_ = adjacent(points,cells,wall)
    a,b,c = points[wall].transpose(1,0,2)
    flip = np.sum(np.cross(b-a,c-a)*(points[ids]-a),axis=1)<0
    oriented = wall.copy()
    oriented[flip] = wall[flip,::-1]
    return oriented


def directions(points, triangles, root):
    """Angle-weighted least squares: each incident face should advance one unit."""
    a,b,c = points[triangles].transpose(1,0,2)
    normals = np.cross(b-a,c-a)
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    gram = np.zeros((len(points),3,3))
    rhs = np.zeros_like(points)
    for i, ids in enumerate(triangles.T):
        u = points[triangles[:,(i+1)%3]]-points[ids]
        v = points[triangles[:,(i+2)%3]]-points[ids]
        angle = np.arctan2(np.linalg.norm(np.cross(u,v),axis=1),np.sum(u*v,axis=1))
        weighted = normals * angle[:,None]
        np.add.at(gram,ids,weighted[:,:,None]*normals[:,None,:])
        np.add.at(rhs,ids,weighted)
    # A small isotropic penalty selects the shortest displacement on flat faces.
    weights = np.trace(gram,axis1=1,axis2=2)
    if len(root):
        gram[root,2,:] = 0
        gram[root,:,2] = 0
        rhs[root,2] = 0
    d = np.linalg.solve(gram+.05*np.eye(3),rhs[...,None])[...,0]
    dots = np.einsum("ij,ikj->ik",normals,d[triangles])
    if not np.isfinite(dots).all() or dots.min() <= 0:
        raise ValueError("Нет общего направления роста призм. Уменьшите шаг поверхности, проверьте острые кромки.")
    # Normalize travel along the face normal, not along corner bisectors.
    d *= (weights / (rhs*d).sum(axis=1))[:,None]
    return d


def deform(points, cells, wall_ids, delta, symmetry, far):
    """Spread displacement through the tet graph, keeping symmetry nodes in Z=0."""
    from scipy.sparse import coo_matrix
    i,j = np.triu_indices(4,1)
    left,right = cells[:,i].ravel(),cells[:,j].ravel()
    weight = 1/np.sum((points[left]-points[right])**2,axis=1)
    graph = coo_matrix((weight,(left,right)),shape=(len(points),)*2).tocsr()
    graph = graph+graph.T
    avg = graph.multiply(1/np.asarray(graph.sum(axis=1))).tocsr()
    offset = np.zeros_like(points)
    offset[wall_ids] = delta
    for _ in range(24):
        offset = avg @ offset
        offset[far] = 0
        offset[wall_ids] = delta
        offset[symmetry,2] = 0
    return points+offset


def add_layers(points, cells, wall, symmetry, far, heights):
    """Wall triangles point into air. Original wall IDs become outer cap IDs."""
    wall = oriented_wall(points,cells,wall)
    ids, local = np.unique(wall.ravel(),return_inverse=True)
    local = local.reshape(-1,3)
    edges = local[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    _,first,counts = np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    rim = edges[first[counts==1]]
    root = np.unique(rim)
    if (np.any(counts>2) or not len(root) or not np.isin(ids[root],symmetry).all()
            or np.any(np.abs(points[ids[root],2])>1.e-7)):
        raise ValueError("Некорректный периметр корня на симметрии")
    xyz = points[ids]
    d = directions(xyz,local,root)
    moved = deform(points,cells,ids,heights[-1]*d,np.unique(symmetry),np.unique(far))
    base = len(points)+np.arange(len(ids))
    rings = [xyz]
    prisms, strips = [], []
    for layer,h in enumerate(heights):
        last = layer+1 == len(heights)
        cap = ids if last else base+len(ids)
        if not last:
            rings.append(xyz+h*d)
        prisms.append(np.column_stack((base[local],cap[local])))
        strips.append(np.column_stack((base[rim],cap[rim[:,::-1]])))
        base = cap
    return (np.vstack([moved,*rings]), np.vstack(prisms), len(points)+local, np.vstack(strips))


def hybrid(g, points, cells, wall, symmetry, far, heights, match=False):
    """Rebuild the four named groups with shared node tags for MSH 2.2."""
    nodes,prisms,skin,quads = add_layers(points,cells,wall,symmetry,far,heights)
    if match:
        relax_interface(nodes,cells,wall,symmetry,far)
    m = g.model
    m.add("halfwing_prisms")
    air = m.addDiscreteEntity(3)
    m.addPhysicalGroup(3,[air],name="air")
    m.mesh.addNodes(3,air,np.arange(1,len(nodes)+1),nodes.ravel())
    for name,tri in (("wing",skin),("symmetryRoot",symmetry),("farfield",far)):
        tag = m.addDiscreteEntity(2)
        m.addPhysicalGroup(2,[tag],name=name)
        m.mesh.addElementsByType(tag,2,[],tri.ravel()+1)
        if name=="symmetryRoot":
            m.mesh.addElementsByType(tag,3,[],quads.ravel()+1)
    q,vol = [],[]
    for kind,conn in ((4,cells),(6,prisms)):
        m.mesh.addElementsByType(air,kind,[],conn.ravel()+1)
        tags,_ = m.mesh.getElementsByType(kind,air)
        jac = m.mesh.getElementQualities(tags,"minDetJac")
        print("type",kind,"cells",len(tags),"min det",jac.min(),"inverted",np.sum(jac<=0))
        q.append(m.mesh.getElementQualities(tags,"minSICN"))
        vol.append(m.mesh.getElementQualities(tags,"volume"))
        if not all(np.isfinite(a).all() and a.min()>0 for a in (jac,q[-1],vol[-1])):
            raise ValueError("Вырождение сетки у призм. Уменьшите суммарную толщину слоя или измените шаг у крыла.")
    g.write("air.msh")
    np.savez("preview.npz", points=nodes,cells=cells,wall=skin,prisms=prisms,
             quality=np.concatenate(q),volumes=np.concatenate(vol),heights=heights)


def relax_interface(points, cells, cap, symmetry, far):
    """Raise signed mean-ratio quality of tetrahedra on the deformed transition.

    Use the gradient of six times signed volume / rms edge length cubed.
    The prism caps and all external points remain fixed. On the symmetry
    plane only tangential motion is allowed.
    """
    skin = np.zeros(len(points),bool)
    skin[cap] = True
    movable = ~skin
    movable[far] = False
    # Include the one-ring of all free vertices touched by the interface.
    active = np.zeros_like(movable)
    active[cells[skin[cells].any(1)]] = True
    active &= movable
    local = cells[active[cells].any(1)]
    if not len(local):
        return
    for _ in range(20):
        x = points[local]
        u,v,w = (x[:,1:]-x[:,:1]).transpose(1,0,2)
        dx = x-x.mean(axis=1,keepdims=True)
        s2 = (2/3)*np.sum(dx*dx,axis=(1,2))
        jac = np.einsum("ij,ij->i",u,np.cross(v,w))
        target = .26*s2**1.5
        bad = jac < target
        if not bad.any():
            break
        ids = local[bad]
        u,v,w = u[bad],v[bad],w[bad]
        grad = np.stack((np.cross(v,w),np.cross(w,u),np.cross(u,v)),axis=1)
        grad = np.concatenate((-grad.sum(axis=1,keepdims=True),grad),axis=1)
        grad -= (2*jac[bad]/s2[bad])[:,None,None]*dx[bad]
        grad[~active[ids]] = 0
        grad[:,:,2][np.isin(ids,symmetry)] = 0
        norm2 = np.sum(grad**2,axis=(1,2))
        step = np.minimum((target[bad]-jac[bad])/np.maximum(norm2,1.e-40),
                          .1*np.sqrt(s2[bad]/np.maximum(norm2,1.e-40)))
        shift = np.zeros_like(points)
        np.add.at(shift,ids,grad*step[:,None,None])
        counts = np.bincount(ids.ravel(),minlength=len(points))
        points += .75*shift/np.maximum(counts,1)[:,None]
