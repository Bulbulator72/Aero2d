"""Closed wall layers for blunt trailing ends and recessed flap coves.

Every source wall vertex and straight segment is retained. The first offset is
normal to each wall segment by h0. Acute convex lips use a small first-row
triangle fan; all subsequent rings and the exterior interface use quads.
Tangential grading next to a lip avoids an area jump from fan to wall quad.
Ordinary sharp trailing tips remain on the existing long C-block path.
"""
from __future__ import annotations

import numpy as np


def _segments_cross(A, B=None):
    """Non-adjacent segment intersections, including contact and overlap.

    Chunking keeps the check bounded for finely sampled wall contours.
    """
    same = B is None
    if same:
        B = A
    end_a, end_b = np.roll(A, -1, axis=0), np.roll(B, -1, axis=0)
    lo_b, hi_b = np.minimum(B, end_b), np.maximum(B, end_b)
    tol = 1e-12 * max(float(np.ptp(A, axis=0).max()), float(np.ptp(B, axis=0).max()), 1e-12)
    cross = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    for first in range(0, len(A), 128):
        end = min(first + 128, len(A))
        low, high = np.minimum(A[first:end], end_a[first:end]), np.maximum(A[first:end], end_a[first:end])
        i, j = np.nonzero(np.all(low[:, None] <= hi_b[None] + tol, axis=2)
                          & np.all(high[:, None] >= lo_b[None] - tol, axis=2))
        i += first
        if same:
            keep = (j > i + 1) & ~((i == 0) & (j == len(A) - 1))
            i, j = i[keep], j[keep]
        if not len(i):
            continue
        r, s = end_a[i] - A[i], end_b[j] - B[j]
        q = B[j] - A[i]
        den = cross(r, s)
        scale = np.linalg.norm(r, axis=1) * np.linalg.norm(s, axis=1)
        regular = np.abs(den) > 1e-12 * scale
        safe = np.where(regular, den, 1.)
        t, u = cross(q, s) / safe, cross(q, r) / safe
        if np.any(regular & (t >= -1e-10) & (t <= 1 + 1e-10) & (u >= -1e-10) & (u <= 1 + 1e-10)):
            return True
        if np.any((~regular) & (np.abs(cross(q, r)) <= tol * np.linalg.norm(r, axis=1))):
            return True
    return False


def _refine_linear(P, maximum):
    d=np.roll(P,-1,axis=0)-P
    length=np.linalg.norm(d,axis=1)
    if np.any(length <= 1e-14):
        raise ValueError('duplicate wall vertices / zero-length edge')
    sizes=np.minimum(length,float(maximum))
    for _ in range(len(P)):
        reduced=np.minimum(sizes,1.3*np.minimum(np.roll(sizes,1),np.roll(sizes,-1)))
        if np.array_equal(reduced,sizes): break
        sizes=reduced
    chunks=[]
    for a,b,h,ln in zip(P,np.roll(P,-1,axis=0),sizes,length):
        count=max(1,int(np.ceil(ln/h-1e-10)))
        chunks.append(a+(b-a)*np.arange(count)[:,None]/count)
    return np.vstack(chunks)


def _refine_linear_graded(P, maximum, growth=.18):
    """Retain every wall vertex with grading measured along arc length.

    A microscopic measured segment controls spacing only in its physical
    neighbourhood. Uniformly splitting whole adjacent source segments at that
    tiny size otherwise produces tens of thousands of unnecessary wall nodes.
    """
    delta = np.roll(P, -1, axis=0) - P
    length = np.linalg.norm(delta, axis=1)
    if (not np.isfinite(P).all() or not np.isfinite(maximum) or maximum <= 0
            or np.any(length <= 1e-14)):
        raise ValueError('duplicate wall vertices / invalid linear refinement dimensions')
    arc = np.r_[0., np.cumsum(length)]
    total = arc[-1]
    targets = np.minimum(float(maximum), np.minimum(length, np.roll(length, 1)))

    def size(position):
        distance = np.abs(arc[:-1] - position)
        distance = np.minimum(distance, np.maximum(0., total - distance))
        return min(float(maximum), float(np.min(targets + growth * distance)))

    points = []
    for i in range(len(P)):
        intervals, accepted = [(0., 1.)], []
        while intervals:
            low, high = intervals.pop()
            if ((high - low) * length[i]
                    > 1.3 * min(size(arc[i] + low * length[i]), size(arc[i] + high * length[i]))):
                middle = .5 * (low + high)
                if middle == low or middle == high:
                    raise ValueError('wall segment cannot be resolved at floating point precision')
                intervals.extend(((middle, high), (low, middle)))
            else:
                accepted.append(low)
        points.extend(P[i] + parameter * delta[i] for parameter in sorted(accepted))
    return np.asarray(points)


def _miter(P):
    edge=np.roll(P,-1,axis=0)-P
    length = np.linalg.norm(edge, axis=1)
    if not np.isfinite(P).all() or np.any(length <= 0):
        raise ValueError('closed wall: nonfinite or collapsed outer edge')
    edge/=length[:,None]
    normal=np.column_stack([edge[:,1],-edge[:,0]])
    before=np.roll(normal,1,axis=0)
    denominator=1+np.einsum('ij,ij->i',before,normal)
    if np.min(denominator) < 1e-7:
        raise ValueError('closed block: cusp requires a corner fan')
    return (before+normal)/denominator[:,None]


def _layers(h0,T,n,*,expand=False):
    lo=np.ones(len(T));hi=np.full(len(T),4.)
    if expand and n > 1:
        beyond = T > h0 * (4. ** n - 1.) / 3.
        hi[beyond] = (T[beyond] / h0) ** (1. / (n - 1))
    for _ in range(65):
        q=.5*(lo+hi)
        logarithm=np.log(q)
        total=np.divide(h0*np.expm1(n*logarithm),np.expm1(logarithm),
                        out=np.full(len(T),h0*n,dtype=float),where=q>1.)
        bigger=total>T
        hi=np.where(bigger,q,hi);lo=np.where(bigger,lo,q)
    q=.5*(lo+hi)
    j=np.arange(n+1,dtype=float)
    logarithm=np.log(q)
    return np.divide(h0*np.expm1(logarithm[:,None]*j),np.expm1(logarithm)[:,None],
                     out=np.broadcast_to(h0*j,(len(T),len(j))).copy(),where=q[:,None]>1.)


def _thickness(P,h0,t,n,obstacles,robust=False,*,minimum=None):
    from aero2d.cblock import _seg_dist
    delta=np.roll(P,-1,axis=0)-P
    ds=np.linalg.norm(delta,axis=1)
    spacing=np.minimum(ds,np.roll(ds,1))
    # Choose terminal layer height comparable with the local tangential spacing.
    top=np.maximum(1.05*h0,1.15*spacing)
    q=(top/h0)**(1/max(n-1,1))
    desired=h0*np.expm1(n*np.log(q))/np.expm1(np.log(q))
    minimum=1.025*n*h0 if minimum is None else minimum
    if robust:
        # Spacing is a target, not physical clearance. Its former 1.05*h0
        # terminal-height floor has mean <1.025*h0 and could reject a straight
        # microscopic segment even when there is ample space around the wall.
        # Apply this floor before the genuine curvature/obstacle restrictions.
        desired=np.maximum(desired,minimum)
    T=np.minimum(float(t),desired)
    tangent=delta/ds[:,None]
    before=np.roll(tangent,1,axis=0)
    cross=before[:,0]*tangent[:,1]-before[:,1]*tangent[:,0]
    turn=np.arctan2(cross,np.sum(before*tangent,axis=1))
    # Outward offsets converge in concave wall arcs; stay below focal distance.
    radius=.5*(ds+np.roll(ds,1))/np.maximum(2*np.sin(.5*np.abs(turn)),1e-12)
    T=np.minimum(T,np.where(turn < -1e-4,.30*radius,np.inf))
    if len(obstacles):
        T=np.minimum(T,.30*_seg_dist(P,np.asarray(obstacles)))
    if np.any(T < minimum):
        # First height/number of rows cannot fit; do not silently squash h0.
        raise ValueError('closed block: not enough clearance for requested first height and layer count')
    # Arc-length Lipschitz cap avoids abrupt changes in the exterior outline.
    for _ in range(len(P)):
        changed=np.minimum(T,np.minimum(np.roll(T,1)+.12*np.roll(ds,1),np.roll(T,-1)+.12*ds))
        if np.max(np.abs(changed-T)) < 1e-14: break
        T=changed
    return T


def _stats(nodes,quads):
    p=nodes[quads]
    en=np.roll(p,-1,axis=1)-p;ep=np.roll(p,1,axis=1)-p
    cross=en[:,:,0]*ep[:,:,1]-en[:,:,1]*ep[:,:,0]
    product=np.linalg.norm(en,axis=2)*np.linalg.norm(ep,axis=2)
    sine=cross/np.maximum(product,1e-300)
    cosine=np.sum(en*ep,axis=2)/np.maximum(product,1e-300)
    angle=np.degrees(np.arctan2(sine,cosine))
    return dict(min_quality=float(sine.min()),min_angle=float(angle.min()),folds=int(np.any(cross<=0,axis=1).sum()))


def _graded_fan_wall(P,h0,smin,fan_turn,*,first_width=2.):
    """Refine the original polygon near acute corners without moving any vertex."""
    delta=np.roll(P,-1,axis=0)-P
    ds=np.linalg.norm(delta,axis=1)
    tangent=delta/ds[:,None];before=np.roll(tangent,1,axis=0)
    turn=np.arctan2(before[:,0]*tangent[:,1]-before[:,1]*tangent[:,0],np.sum(before*tangent,axis=1))
    s=np.r_[0.,np.cumsum(ds)];total=s[-1]
    locations=s[:-1][turn>np.radians(fan_turn)]
    if not len(locations):return P,s[:-1],s
    def size(a):
        distance=np.abs(locations-(a%total))
        distance=np.minimum(distance,total-distance)
        return min(smin,first_width*h0+.18*float(distance.min()))
    points=[];coords=[]
    for i in range(len(P)):
        intervals=[(0.,1.)]
        accepted=[]
        while intervals:
            lo,hi=intervals.pop()
            length=(hi-lo)*ds[i]
            if length>1.3*min(size(s[i]+lo*ds[i]),size(s[i]+hi*ds[i])):
                middle=.5*(lo+hi)
                intervals.append((middle,hi));intervals.append((lo,middle))
            else:accepted.append(lo)
        for parameter in sorted(accepted):
            points.append(P[i]+parameter*delta[i]);coords.append(s[i]+parameter*ds[i])
    return np.asarray(points),np.asarray(coords),s


def _refined_thickness(P,h0,n,inherited,*,minimum=None):
    ds=np.linalg.norm(np.roll(P,-1,axis=0)-P,axis=1)
    top=np.maximum(1.05*h0,1.15*np.minimum(ds,np.roll(ds,1)))
    q=(top/h0)**(1/max(n-1,1))
    desired=h0*np.expm1(n*np.log(q))/np.expm1(np.log(q))
    minimum=1.015*n*h0 if minimum is None else minimum
    T=np.maximum(minimum,np.minimum(inherited,desired))
    for _ in range(len(P)):
        change=np.minimum(T,np.minimum(np.roll(T,1)+.12*np.roll(ds,1),np.roll(T,-1)+.12*ds))
        if np.max(np.abs(change-T))<1e-14:break
        T=change
    return T


def _internal_volume_stats(nodes,quads,triangles,wall,outline,lip_nodes=None):
    cells=[*quads,*triangles]
    areas=[];edges={}
    for i,cell in enumerate(cells):
        p=nodes[cell]
        areas.append(.5*abs(np.sum(p[:,0]*np.roll(p[:,1],-1)-np.roll(p[:,0],-1)*p[:,1])))
        for a,b in zip(cell,np.roll(cell,-1)):
            key=tuple(sorted((int(a),int(b))))
            edges.setdefault(key,[]).append(i)
    max_ratio=1.;over20=0;nonmanifold=0
    lip_ratio=1.
    boundary={tuple(sorted(edge)) for edge in wall}
    boundary.update(tuple(sorted(edge)) for edge in zip(outline,np.roll(outline,-1)))
    uncovered=0
    for edge,owners in edges.items():
        if len(owners)>2:nonmanifold+=1
        if len(owners)==2:
            ratio=max(areas[owners[0]]/areas[owners[1]],areas[owners[1]]/areas[owners[0]])
            max_ratio=max(max_ratio,ratio);over20+=ratio>20
            if lip_nodes is not None and (lip_nodes[edge[0]] or lip_nodes[edge[1]]):
                lip_ratio=max(lip_ratio,ratio)
        elif edge not in boundary:uncovered+=1
    return dict(internal_volume_change=float(max_ratio),internal_faces_over20=int(over20),
                nonmanifold=nonmanifold,uncovered_boundary_edges=uncovered,
                blunt_volume_change=float(lip_ratio))


def _blunt_lip_weights(P, corners, thickness):
    """Local smoothing plateau at the lips, tapered along the wall arc."""
    arc = np.r_[0., np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1).cumsum()]
    width = thickness[corners]
    distance = np.abs(arc[:-1, None] - arc[corners])
    distance = np.minimum(distance, arc[-1] - distance)
    taper = np.clip((4 * width - distance) / (3 * width), 0., 1.)
    return np.max(taper * taper * (3 - 2 * taper), axis=1)


def _march_closed_rows(firstrow, z, smoothing, lip_weights=None):
    rows = [firstrow]
    count = z.shape[1] - 1
    for k in range(2, count + 1):
        direction = _miter(rows[-1])
        for _ in range(smoothing):
            direction = .25 * np.roll(direction, 1, axis=0) + .5 * direction + .25 * np.roll(direction, -1, axis=0)
        if lip_weights is not None:
            average = .25 * np.roll(direction, 1, axis=0) + .5 * direction + .25 * np.roll(direction, -1, axis=0)
            # Start gently near the wall, where the normal height sets y⁺.
            direction += (k / count) * lip_weights[:, None] * (average - direction)
        rows.append(rows[-1] + direction * (z[:, k] - z[:, k - 1])[:, None])
    return rows


def _first_ring(P,h0,fan_turn=120.,fan_step=30.):
    delta=np.roll(P,-1,axis=0)-P
    tangent=delta/np.linalg.norm(delta,axis=1)[:,None]
    normal=np.column_stack([tangent[:,1],-tangent[:,0]])
    before=np.roll(tangent,1,axis=0)
    turn=np.arctan2(before[:,0]*tangent[:,1]-before[:,1]*tangent[:,0],np.sum(before*tangent,axis=1))
    denom=1+np.sum(np.roll(normal,1,axis=0)*normal,axis=1)
    # Cusps use fans, so only non-fan corners require a finite miter.
    isfan=turn>np.radians(fan_turn)
    if np.any((~isfan)&(denom<1e-7)):raise ValueError('concave cusp has no room for a closed block')
    base=[];directions=[];first=[];last=[];sectors=[]
    for i in range(len(P)):
        first.append(len(base))
        if isfan[i]:
            count=max(2,int(np.ceil(np.degrees(turn[i])/fan_step)))
            alpha=np.arctan2(normal[(i-1)%len(P),1],normal[(i-1)%len(P),0])
            angles=alpha+np.linspace(0,turn[i],count+1)
            dd=np.column_stack([np.cos(angles),np.sin(angles)])
            sectors.append((i,len(base),len(base)+count))
            directions.extend(dd);base.extend([i]*(count+1))
        else:
            directions.append((normal[i-1]+normal[i])/denom[i]);base.append(i)
        last.append(len(base)-1)
    base=np.asarray(base,int)
    return P[base]+h0*np.asarray(directions),base,np.asarray(first),np.asarray(last),sectors


def _tri_stats(nodes,triangles):
    if not len(triangles):return dict(min_quality=1.,min_angle=180.,folds=0)
    p=nodes[triangles]
    en=np.roll(p,-1,axis=1)-p;ep=np.roll(p,1,axis=1)-p
    cross=en[:,:,0]*ep[:,:,1]-en[:,:,1]*ep[:,:,0]
    length=np.linalg.norm(en,axis=2)*np.linalg.norm(ep,axis=2)
    sine=cross/np.maximum(length,1e-300)
    angle=np.degrees(np.arctan2(sine,np.sum(en*ep,axis=2)/np.maximum(length,1e-300)))
    return dict(min_quality=float((sine/np.sin(np.pi/3)).min()),min_angle=float(angle.min()),folds=int(np.any(cross<=0,axis=1).sum()))


def closed_block(x,y,h0,ratio,t,smin,obstacles=(),quality_min=.30,fan_turn=120.,fan_step=30.,robust=False,
                 *,layer_count=0,fan_first_width=2.):
    """Preserve a finite trailing wall and its first normal cell height.

    Outer thickness may shrink to fit a cove; h0 and the wall never move.
    Failed geometry/quality checks are reported to the existing gmsh fallback.
    """
    from matplotlib.path import Path
    from aero2d.cblock import _matched_sizes,_check,_find_base
    if not all(np.isfinite(v) and v > 0 for v in (h0, t, smin)) or not np.isfinite(ratio) or ratio <= 1:
        raise ValueError('closed wall: positive finite dimensions and layer growth > 1 are required')
    original=np.column_stack([x,y]).astype(float)
    if len(original) < 4 or not np.isfinite(original).all():
        raise ValueError('closed wall: at least four finite wall vertices are required')
    if np.linalg.norm(original[0]-original[-1])<1e-14:original=original[:-1]
    area=.5*np.sum(original[:,0]*np.roll(original[:,1],-1)-np.roll(original[:,0],-1)*original[:,1])
    if area<0:original=np.vstack([original[:1],original[:0:-1]])
    if not abs(area) > 0 or _segments_cross(original):
        raise ValueError('closed wall contour has zero area or self-intersects')
    coarse=(_refine_linear_graded(original,smin) if robust else _refine_linear(original,smin))
    P,parameter,coarse_parameter=_graded_fan_wall(coarse,h0,smin,fan_turn,first_width=fan_first_width);m=len(P)
    firstrow,base,first,last,sectors=_first_ring(P,h0,fan_turn,fan_step)
    e=len(firstrow)
    n=layer_count or max(2,int(np.ceil(np.log1p(t*(ratio-1)/h0)/np.log(ratio))))
    if layer_count and t < n*h0:
        raise ValueError('заданное число рядов не помещается в толщину пристеночного слоя при данном y⁺')
    minimum=min(t,1.025*n*h0) if layer_count else None
    refined_minimum=min(t,1.015*n*h0) if layer_count else None
    idx=(m+np.arange(n*e)).reshape(n,e)
    wallquads=np.asarray([[i,idx[0,last[i]],idx[0,first[(i+1)%m]],(i+1)%m] for i in range(m)])
    outerquads=np.stack([idx[:-1],idx[1:],np.roll(idx[1:],-1,axis=1),np.roll(idx[:-1],-1,axis=1)],axis=-1).reshape(-1,4)
    quads=np.vstack([wallquads,outerquads])
    triangles=np.asarray([[i,idx[0,j],idx[0,j+1]] for i,start,end in sectors for j in range(start,end)],int).reshape(-1,3)
    wall=[(i,(i+1)%m) for i in range(m)]
    outline=idx[-1].tolist()
    wall_path=Path(P)
    aft = _find_base(original[:, 0], original[:, 1])
    corners = None
    if aft is not None and np.linalg.norm(aft[0] - aft[-1]) > 2e-4 * np.ptp(original[:, 0]):
        corners = np.argmin(np.linalg.norm(P[:, None, :] - aft[[0, -1]], axis=2), axis=0)

    def checked_rows(z, smoothing, lip_nodes, lip_weights=None):
        nodes = np.vstack([P, *_march_closed_rows(firstrow, z, smoothing, lip_weights)])
        if not np.isfinite(nodes).all():
            raise ValueError('closed wall: nonfinite layer coordinates')
        _check(nodes,quads,'closed O-block with corner fans')
        qs,ts=_stats(nodes,quads),_tri_stats(nodes,triangles)
        if ts['folds']:raise ValueError('inverted corner fan triangles')
        quality=min(qs['min_quality'],ts['min_quality'])
        angle=min(qs['min_angle'],ts['min_angle'])
        if not np.isfinite(quality) or quality < quality_min:
            raise ValueError(f'fan quality guard: minQ={quality}, minangle={angle}')
        outer=nodes[outline]
        if (_segments_cross(outer) or _segments_cross(outer, P)
                or not Path(outer).contains_points(P).all()
                or wall_path.contains_points(outer).any()):
            raise ValueError('closed wall outer contour intersects the wall or itself')
        volume=_internal_volume_stats(nodes,quads,triangles,wall,outline,lip_nodes)
        if volume['nonmanifold'] or volume['uncovered_boundary_edges']:raise ValueError('corner fan connectivity failure')
        return nodes, dict(**volume,min_quality=quality,min_angle=angle,folds=0,
                           quad_quality=qs['min_quality'],triangle_quality=ts['min_quality'])

    edge=np.roll(P,-1,axis=0)-P
    unit=np.column_stack([edge[:,1],-edge[:,0]])/np.linalg.norm(edge,axis=1)[:,None]
    da=firstrow[last]-P
    db=firstrow[first[np.roll(np.arange(m),-1)]]-np.roll(P,-1,axis=0)
    ha=np.sum(da*unit,axis=1);hb=np.sum(db*unit,axis=1)
    error=None
    for scale in (1.,.75,.5,.35,.2):
        for smoothing in (0,2,5):
            try:
                available=max(t*scale,1.03*n*h0)
                if robust or layer_count:
                    available=min(float(t),available)
                coarse_T=_thickness(coarse,h0,available,n,obstacles,robust=robust,minimum=minimum)
                inherited=np.interp(parameter,coarse_parameter,np.r_[coarse_T,coarse_T[:1]])
                T=_refined_thickness(P,h0,n,inherited,minimum=refined_minimum)
                z=_layers(h0,T[base],n,expand=bool(layer_count))
                lip_weights = lip_nodes = None
                if corners is not None and smoothing == 0:
                    weights = _blunt_lip_weights(P, corners, T)
                    lip_weights = weights[base]
                    lip_nodes = np.r_[weights > 0, np.tile(lip_weights > 0, n)]
                nodes, stats = checked_rows(z, smoothing, lip_nodes)
                lip_ratio = stats.pop('blunt_volume_change')
                if lip_weights is not None and lip_ratio > 5:
                    try:
                        refined, refined_stats = checked_rows(z, smoothing, lip_nodes, lip_weights)
                    except (ValueError, RuntimeError):
                        pass
                    else:
                        if (refined_stats.pop('blunt_volume_change') < lip_ratio
                                and refined_stats['internal_volume_change'] <= stats['internal_volume_change']
                                and refined_stats['min_quality'] >= min(.5, stats['min_quality'])
                                and refined_stats['min_angle'] >= min(18., stats['min_angle'])):
                            nodes, stats = refined, refined_stats
                if not np.isfinite(stats['internal_volume_change']) or stats['internal_volume_change'] > 20:
                    raise ValueError('closed wall internal volume change exceeds 20')
                out_size = _matched_sizes(nodes,quads,outline,mean=True)
                if not np.isfinite(out_size).all() or np.any(out_size <= 0):
                    raise ValueError('closed wall: invalid exterior mesh sizes')
                return dict(nodes=nodes,quads=quads,triangles=triangles,wall=wall,
                    outline=outline,out_size=out_size,layers=n,wake_len=0.,
                    closed_wall=True,
                    stats=dict(**stats,
                    fan_corners=len(sectors),fan_triangles=len(triangles),thickness_scale=scale,smoothing=smoothing,
                    first_height_min=float(min(ha.min(),hb.min())),first_height_max=float(max(ha.max(),hb.max())),
                    original_vertices=len(original),wall_vertices=m,thickness_min=float(T.min()),thickness_max=float(T.max())))
            except (ValueError,RuntimeError) as caught:error=caught
    raise ValueError('closed fan block failed retries: '+str(error))

