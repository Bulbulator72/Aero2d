"""Positive ICEM coordinate repair with an elastic graph preconditioner.

A power mean of corner-angle penalties lifts very small angles before the
joint Quality/Volume-change/Non-orthogonality optimization. Physical geometry
and topology remain fixed by the caller's node mask. Improvement here is a
positive coordinate seed; final mesh acceptance uses the official metrics.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.special import logsumexp


def _corner_sines(points):
    previous=points-np.roll(points,1,axis=1)
    following=np.roll(points,-1,axis=1)-points
    denominator=np.linalg.norm(previous,axis=2)*np.linalg.norm(following,axis=2)
    return (previous[...,0]*following[...,1]-previous[...,1]*following[...,0])/np.maximum(denominator,1e-300)


def _elastic_objective(z,p0,positions,edge0,edge_positions,edge_lengths,free_count,*,
                       power=6.,continuation_quality=.01,minimum_edge_fraction=.05,
                       edge_barrier_strength=.0001,edge_barrier_width=.45):
    """Power-angle loss and analytic gradient on the accepted edge domain."""
    displacement=np.vstack((z.reshape(-1,2),np.zeros((1,2))))
    points=p0+displacement[positions]
    u=points-np.roll(points,1,axis=1)
    v=np.roll(points,-1,axis=1)-points
    lu=np.maximum(np.linalg.norm(u,axis=2),1e-14)
    lv=np.maximum(np.linalg.norm(v,axis=2),1e-14)
    denominator=lu*lv
    quality=(u[...,0]*v[...,1]-u[...,1]*v[...,0])/denominator
    eps=continuation_quality
    continuation=(quality-eps)/eps
    penalty=np.where(quality>=eps,-np.log(np.maximum(quality,eps)),
                     -np.log(eps)-continuation+.5*continuation**2)
    derivative=np.where(quality>=eps,-1/np.maximum(quality,eps),(-1+continuation)/eps)
    exponent=power*penalty
    normalizer=logsumexp(exponent)
    value=(normalizer-np.log(exponent.size))/power
    weight=np.exp(exponent-normalizer)*derivative
    gu=np.stack((v[...,1],-v[...,0]),axis=2)/denominator[...,None]-quality[...,None]*u/(lu**2)[...,None]
    gv=np.stack((-u[...,1],u[...,0]),axis=2)/denominator[...,None]-quality[...,None]*v/(lv**2)[...,None]
    gp=weight[...,None]*(gu-gv)-np.roll(weight[...,None]*gu,-1,axis=1)+np.roll(weight[...,None]*gv,1,axis=1)
    gradient=np.zeros((free_count+1,2))
    np.add.at(gradient,positions.ravel(),gp.reshape(-1,2))
    edge=edge0+displacement[edge_positions[:,1]]-displacement[edge_positions[:,0]]
    length=np.linalg.norm(edge,axis=1)
    ratio=length/edge_lengths
    edge_fraction=float(ratio.min())
    # No trial outside this domain can enter the accepted L-BFGS history.
    # Reject it before evaluating a logarithm at or below its edge floor.
    if not np.isfinite(edge_fraction) or edge_fraction<=minimum_edge_fraction:
        return float('inf'),np.zeros(2*free_count),float(quality.min()),edge_fraction
    remaining=ratio-minimum_edge_fraction
    barrier=np.maximum(np.log(edge_barrier_width/remaining),0)
    value+=edge_barrier_strength*np.sum(barrier**2)
    ge=(-2*edge_barrier_strength*barrier/remaining/
        (edge_lengths*np.maximum(length,1e-30)))[:,None]*edge
    np.add.at(gradient,edge_positions[:,1],ge)
    np.add.at(gradient,edge_positions[:,0],-ge)
    return float(value),gradient[:free_count].ravel(),float(quality.min()),edge_fraction


def elastic_coordinates(coordinates,cells,face_nodes,face_cells,fixed_mask,*,
                        target_quality=.52,selection_quality=.55,patch_rings=4,
                        max_iterations=1500,time_limit=60.,memory_size=20,
                        minimum_edge_fraction=.05,callback=None):
    """Return a positive improved coordinate seed and a bounded-search report.

    Only a best iterate with an improved *global* minimum corner quality and
    positive cells is retained. Every fixed node remains bitwise unchanged.
    ``face_cells`` is accepted to share the joint optimizer's call signature;
    final volume and nonorthogonality checks belong to that optimization and
    to official all-cell acceptance.
    """
    start=time.monotonic()
    original=np.asarray(coordinates,dtype=float)
    cells=np.asarray(cells,dtype=np.int64)
    faces=np.asarray(face_nodes,dtype=np.int64)
    fixed=np.asarray(fixed_mask,dtype=bool)
    if cells.ndim!=2 or cells.shape[1]!=4 or not len(cells):
        raise ValueError('Elastic coordinate repair requires quad cells')
    if original.ndim!=2 or original.shape[1]!=2 or fixed.shape!=(len(original),):
        raise ValueError('Elastic coordinate repair requires one fixed flag per 2-D node')
    if not 0<minimum_edge_fraction<.5 or time_limit<0 or max_iterations<0:
        raise ValueError('Invalid elastic coordinate repair limits')
    initial=_corner_sines(original[cells]).min(axis=1)
    if not np.isfinite(initial).all() or initial.min()<=0:
        raise ValueError('Elastic coordinate repair requires positive input quads')
    selected=np.zeros(len(original),bool)
    selected[cells[initial<selection_quality].ravel()]=True
    for _ in range(int(patch_rings)):
        selected[cells[np.any(selected[cells],axis=1)].ravel()]=True
    free=np.flatnonzero(selected&~fixed)
    free_count=len(free)
    history=[]
    evaluations=0
    iterations=0
    status='no free nodes' if not free_count else 'iteration limit'
    output=original.copy()
    before=float(initial.min())
    if free_count and max_iterations and time_limit:
        lookup=np.full(len(original),free_count,int)
        lookup[free]=np.arange(free_count)
        active=np.any(lookup[cells]<free_count,axis=1)
        p0=original[cells[active]]
        positions=lookup[cells[active]]
        edges=faces[np.any(lookup[faces]<free_count,axis=1)]
        edge_positions=lookup[edges]
        edge0=original[edges[:,1]]-original[edges[:,0]]
        edge_lengths=np.linalg.norm(edge0,axis=1)
        if not np.isfinite(edge_lengths).all() or np.any(edge_lengths<=0):
            raise ValueError('Elastic coordinate repair requires positive face lengths')
        weights=1/edge_lengths**2
        weights/=np.median(weights)
        diagonal=np.zeros(free_count)
        for j in (0,1):
            mask=edge_positions[:,j]<free_count
            np.add.at(diagonal,edge_positions[mask,j],weights[mask])
        mask=np.all(edge_positions<free_count,axis=1)
        rows=[];columns=[];values=[]
        for a,b in ((0,1),(1,0)):
            rows.append(edge_positions[mask,a]);columns.append(edge_positions[mask,b]);values.append(-weights[mask])
        rows.append(np.arange(free_count));columns.append(np.arange(free_count));values.append(diagonal+1e-12)
        graph=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(columns))),
                         shape=(free_count,free_count)).tocsc()
        factor=splu(graph)
        def inverse(gradient):
            return factor.solve(gradient.reshape(-1,2)).ravel()
        def objective(z):
            nonlocal evaluations
            evaluations+=1
            return _elastic_objective(z,p0,positions,edge0,edge_positions,edge_lengths,
                                      free_count,minimum_edge_fraction=minimum_edge_fraction)
        z=np.zeros(2*free_count)
        value,gradient,quality,edge_fraction=objective(z)
        best=[quality,z.copy()]
        memory=[]
        for iteration in range(int(max_iterations)):
            if time.monotonic()-start>=time_limit:
                status='time budget';break
            if quality>=target_quality:
                status='angle seed target';break
            vector=gradient.copy();alphas=[]
            for step,change,rho in memory[::-1]:
                alpha=rho*np.dot(step,vector);vector-=alpha*change;alphas.append(alpha)
            direction=inverse(vector)
            gamma=1.
            if memory:
                step,change,_=memory[-1]
                gamma=np.clip(np.dot(step,change)/max(np.dot(change,inverse(change)),1e-300),1e-12,1e12)
            direction*=gamma
            for (step,change,rho),alpha in zip(memory,alphas[::-1]):
                direction+=step*(alpha-rho*np.dot(change,direction))
            direction=-direction
            slope=np.dot(gradient,direction)
            if not np.isfinite(slope) or slope>=0:
                direction=-inverse(gradient);slope=np.dot(gradient,direction);memory=[]
            displacement=np.vstack((direction.reshape(-1,2),np.zeros((1,2))))
            maximum_relative=float((np.linalg.norm(displacement[edge_positions[:,1]]-
                displacement[edge_positions[:,0]],axis=1)/edge_lengths).max())
            alpha=min(1.,.25/max(maximum_relative,1e-300))
            accepted=False
            for _ in range(45):
                if time.monotonic()-start>=time_limit:
                    status='time budget';break
                trial=z+alpha*direction
                new_value,new_gradient,new_quality,new_edge_fraction=objective(trial)
                if (np.isfinite(new_value) and new_quality>0 and
                        new_edge_fraction>minimum_edge_fraction and
                        new_value<=value+1e-4*alpha*slope):
                    accepted=True;break
                alpha*=.5
            if not accepted:
                if status!='time budget':status='line search stopped'
                break
            step=trial-z;change=new_gradient-gradient;curvature=np.dot(step,change)
            if curvature>1e-12*np.linalg.norm(step)*np.linalg.norm(change):
                memory.append((step,change,1/curvature));memory=memory[-int(memory_size):]
            z,value,gradient,quality,edge_fraction=trial,new_value,new_gradient,new_quality,new_edge_fraction
            iterations=iteration+1
            if quality>best[0]:best[:]=quality,z.copy()
            if iteration%20==0:
                state=dict(iteration=iterations,loss=value,quality_min=quality,
                    best_quality_min=best[0],minimum_edge_fraction=edge_fraction,
                    step=alpha,seconds=time.monotonic()-start)
                history.append(state)
                if callback is not None:callback(state)
        output[free]+=best[1].reshape(-1,2)
    final=_corner_sines(output[cells]).min(axis=1)
    accepted=bool(np.isfinite(final).all() and final.min()>before and final.min()>0)
    if not accepted:output=original.copy();final=initial
    np.testing.assert_array_equal(output[fixed],original[fixed])
    edge_before=np.linalg.norm(original[faces[:,1]]-original[faces[:,0]],axis=1)
    edge_after=np.linalg.norm(output[faces[:,1]]-output[faces[:,0]],axis=1)
    report=dict(method='elastic graph-preconditioned L-BFGS angle seed',accepted=accepted,
        quality_min_before=before,quality_min_after=float(final.min()),
        cells_below05_before=int((initial<.5).sum()),cells_below05_after=int((final<.5).sum()),
        all_cells_positive=bool((final>0).all()),fixed_nodes_unchanged=True,
        free_nodes=free_count,iterations=iterations,evaluations=evaluations,status=status,
        minimum_edge_fraction=float(np.min(edge_after/edge_before)),
        maximum_displacement=float(np.linalg.norm(output-original,axis=1).max()),
        seconds=time.monotonic()-start,history=history)
    return output,report
