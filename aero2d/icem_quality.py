"""Constrained ICEM coordinate repair and strict all-cell acceptance.

The existing Quality, Volume change and Non-orthogonality definitions remain
unchanged. Boundary coordinates, first wall cells, prescribed wall height and
logical connectivity are preserved. A failed repair raises a diagnostic;
no cell, wake, slot or corner is excluded from acceptance.
"""
from __future__ import annotations
import time
from scipy.optimize import minimize
import numpy as np

def _geometry_objective(z,p0,positions,scale,active,fl,fr,fp,fe0,*,quality_target=.54,volume_target=4.8,angle_target=58.,regularizer=1e-11,determinant_target=None,determinant_weight=.05):
    nf=len(scale)
    disp=np.vstack((z.reshape(-1,2)*scale[:,None],np.zeros((1,2))))
    p=p0+disp[positions]
    u=p-np.roll(p,1,axis=1);v=np.roll(p,-1,axis=1)-p
    lu=np.maximum(np.linalg.norm(u,axis=2),1e-14);lv=np.maximum(np.linalg.norm(v,axis=2),1e-14);den=lu*lv
    corner_jacobian=u[...,0]*v[...,1]-u[...,1]*v[...,0]
    q=corner_jacobian/den
    qloss=np.maximum(quality_target-q,0);qloss[~active]=0
    w=-2*qloss
    gu=np.stack((v[...,1],-v[...,0]),axis=2)/den[...,None]-q[...,None]*u/(lu**2)[...,None]
    gv=np.stack((-u[...,1],u[...,0]),axis=2)/den[...,None]-q[...,None]*v/(lv**2)[...,None]
    gp=w[...,None]*(gu-gv)-np.roll(w[...,None]*gu,-1,axis=1)+np.roll(w[...,None]*gv,1,axis=1)
    local=p-p[:,:1];following=np.roll(local,-1,axis=1)
    cross=local[...,0]*following[...,1]-local[...,1]*following[...,0]
    S=np.sum(cross,axis=1);volumes=.5*S;N=np.sum((local+following)*cross[...,None],axis=1)
    centers=p[:,0]+N/(3*S[:,None])
    vr=np.log(np.maximum(volumes[fl],1e-20)/np.maximum(volumes[fr],1e-20))
    fe=fe0+disp[fp];edge=fe[:,1]-fe[:,0];delta=centers[fr]-centers[fl]
    le=np.maximum(np.linalg.norm(edge,axis=1),1e-14);ld=np.maximum(np.linalg.norm(delta,axis=1),1e-14);denf=le*ld
    co=(edge[:,0]*delta[:,1]-edge[:,1]*delta[:,0])/denf
    vloss=np.maximum(np.abs(vr)-np.log(volume_target),0);nloss=np.maximum(np.cos(np.radians(angle_target))-np.abs(co),0)
    value=np.sum(qloss**2)+.05*np.sum(vloss**2)+np.sum(nloss**2)+regularizer*np.sum(z*z)
    wc=-2*nloss*np.sign(co)
    ge=wc[:,None]*(np.stack((delta[:,1],-delta[:,0]),axis=1)/denf[:,None]-co[:,None]*edge/(le**2)[:,None])
    gd=wc[:,None]*(np.stack((-edge[:,1],edge[:,0]),axis=1)/denf[:,None]-co[:,None]*delta/(ld**2)[:,None])
    gc=np.zeros((len(p),2));np.add.at(gc,fr,gd);np.add.at(gc,fl,-gd)
    wvr=.1*vloss*np.sign(vr);gA=np.zeros(len(p));np.add.at(gA,fl,wvr/np.maximum(volumes[fl],1e-20));np.add.at(gA,fr,-wvr/np.maximum(volumes[fr],1e-20))
    gN=gc/(3*S[:,None]);gS=.5*gA-np.sum(gc*N,axis=1)/(3*S*S)
    k=np.sum(gN[:,None]*(local+following),axis=2)+gS[:,None]
    gr=gN[:,None]*(cross+np.roll(cross,1,axis=1))[...,None]
    gr+=np.stack((following[...,1],-following[...,0]),axis=2)*k[...,None]
    gr+=np.roll(np.stack((-local[...,1],local[...,0]),axis=2)*k[...,None],1,axis=1)
    gr[:,0]+=gc-gr.sum(axis=1)
    gp+=gr
    if determinant_target is not None:
        if not 0<determinant_target<=1:raise ValueError('Determinant target must be in (0,1]')
        safe=np.maximum(corner_jacobian,1e-25)
        logarithm=np.log(safe)
        weights=np.zeros_like(corner_jacobian)
        for a in range(4):
            for b in range(a+1,4):
                ratio=logarithm[:,a]-logarithm[:,b]
                hinge=np.maximum(np.abs(ratio)-np.log(1/determinant_target),0)
                hinge[~active]=0
                value+=determinant_weight*np.sum(hinge**2)
                weight=2*determinant_weight*hinge*np.sign(ratio)
                weights[:,a]+=weight/safe[:,a]
                weights[:,b]-=weight/safe[:,b]
        jacobian_u=np.stack((v[...,1],-v[...,0]),axis=2)
        jacobian_v=np.stack((-u[...,1],u[...,0]),axis=2)
        gp+=weights[...,None]*(jacobian_u-jacobian_v)
        gp-=np.roll(weights[...,None]*jacobian_u,-1,axis=1)
        gp+=np.roll(weights[...,None]*jacobian_v,1,axis=1)
    jacobian_max=corner_jacobian.max(axis=1)
    determinant=np.where(jacobian_max>0,corner_jacobian.min(axis=1)/np.where(jacobian_max>0,jacobian_max,1.),-1.)
    gradient=np.zeros((nf+1,2));np.add.at(gradient,positions.ravel(),gp.reshape(-1,2));np.add.at(gradient,fp[:,0],-ge);np.add.at(gradient,fp[:,1],ge)
    return float(value),(gradient[:nf]*scale[:,None]).ravel()+2*regularizer*z,dict(minQ=float(q[active].min()),below=int((q[active].min(axis=1)<.5).sum()),vr=float(np.exp(np.abs(vr).max())),no=float(np.degrees(np.arccos(np.clip(np.abs(co).min(),0,1)))),det=float(determinant[active].min()))


def coordinate_metrics(coordinates,cells,face_nodes,face_cells):
    """Return existing corner Quality/Determinant and exact shared-face metrics."""
    p=coordinates[cells]
    u=p-np.roll(p,1,axis=1);v=np.roll(p,-1,axis=1)-p
    den=np.linalg.norm(u,axis=2)*np.linalg.norm(v,axis=2)
    corner_jacobian=u[...,0]*v[...,1]-u[...,1]*v[...,0]
    quality=(corner_jacobian/np.maximum(den,1e-300)).min(axis=1)
    jacobian_max=corner_jacobian.max(axis=1)
    determinant=np.where(jacobian_max>0,corner_jacobian.min(axis=1)/np.where(jacobian_max>0,jacobian_max,1.),-1.)
    local=p-p[:,:1];following=np.roll(local,-1,axis=1)
    cross=local[...,0]*following[...,1]-local[...,1]*following[...,0]
    area=.5*cross.sum(axis=1)
    centroid=p[:,0]+np.sum((local+following)*cross[...,None],axis=1)/(6*area[:,None])
    fl,fr=face_cells.T;interior=fr>=0;fl=fl[interior];fr=fr[interior]
    edge=coordinates[face_nodes[interior,1]]-coordinates[face_nodes[interior,0]]
    delta=centroid[fr]-centroid[fl]
    cosine=np.abs(edge[:,0]*delta[:,1]-edge[:,1]*delta[:,0])
    cosine/=np.maximum(np.linalg.norm(edge,axis=1)*np.linalg.norm(delta,axis=1),1e-300)
    nonorth=np.degrees(np.arccos(np.clip(cosine,0,1)))
    ratio=area[fl]/area[fr];ratio=np.maximum(ratio,1/ratio)
    vr=np.ones(len(cells));no=np.zeros(len(cells))
    np.maximum.at(vr,fl,ratio);np.maximum.at(vr,fr,ratio)
    np.maximum.at(no,fl,nonorth);np.maximum.at(no,fr,nonorth)
    midpoint=.5*(coordinates[face_nodes[interior,1]]+coordinates[face_nodes[interior,0]])
    normal=np.column_stack((edge[:,1],-edge[:,0]))
    folded=(np.sum((centroid[fl]-midpoint)*normal,axis=1)*np.sum((centroid[fr]-midpoint)*normal,axis=1))>=0
    quality[fl[folded]]=-1;quality[fr[folded]]=-1
    determinant[fl[folded]]=-1;determinant[fr[folded]]=-1
    return dict(quality=quality,det=determinant,volume_change=vr,nonorthogonality=no)


def optimize_coordinates(coordinates,cells,face_nodes,face_cells,fixed_mask,*,
                         target_quality=.54,target_volume=4.8,
                         target_nonorthogonality=58.,quality_floor=.505,
                         volume_limit=4.95,nonorthogonality_limit=59.5,
                         patch_rings=4,max_iterations=1200,max_stages=2,
                         time_limit=45.,accept_partial=False,callback=None,
                         determinant_target=None,determinant_floor=None,determinant_weight=.05):
    """Return repaired coordinates and report, preserving topology/fixed nodes.

    ``fixed_mask`` is a boolean vector over all nodes, including every physical
    boundary and every wall-layer node that the caller must preserve. Coupled
    patches include all cells incident to moved nodes plus neighboring cells
    needed to evaluate exact shared-face geometry. A failed search returns the
    original coordinates unless ``accept_partial`` is explicitly enabled.
    The determinant pair penalty and floor are optional and disabled by default.
    """
    start=time.monotonic()
    if determinant_floor is not None and not 0<determinant_floor<=1:
        raise ValueError('Determinant floor must be in (0,1]')
    if determinant_target is None and determinant_floor is not None:determinant_target=determinant_floor
    if determinant_target is not None and not 0<determinant_target<=1:
        raise ValueError('Determinant target must be in (0,1]')
    original=np.asarray(coordinates,dtype=float);coords=original.copy()
    cells=np.asarray(cells,dtype=np.int64);face_nodes=np.asarray(face_nodes,dtype=np.int64)
    face_cells=np.asarray(face_cells,dtype=np.int64);fixed=np.asarray(fixed_mask,dtype=bool)
    if cells.ndim!=2 or cells.shape[1]!=4:raise ValueError('Coordinate repair requires quad cells')
    if fixed.shape!=(len(coords),):raise ValueError('fixed_mask must have one value per node')
    initial=coordinate_metrics(coords,cells,face_nodes,face_cells)
    if not np.isfinite(initial['quality']).all() or initial['quality'].min()<=0:raise ValueError('Coordinate repair requires positive input quads')
    def summary(metrics):
        return dict(quality_min=float(metrics['quality'].min()),
                    cells_below05=int((metrics['quality']<.5).sum()),
                    volume_change_max=float(metrics['volume_change'].max()),
                    nonorthogonality_max=float(metrics['nonorthogonality'].max()),
                    determinant_min=float(metrics['det'].min()),
                    cells_determinant_below01=int((metrics['det']<.1).sum()),
                    cells_determinant_below03=int((metrics['det']<.3).sum()))
    def feasible(metrics):
        return bool(metrics['quality'].min()>=quality_floor and metrics['volume_change'].max()<=volume_limit
                and metrics['nonorthogonality'].max()<=nonorthogonality_limit
                and (determinant_floor is None or metrics['det'].min()>=determinant_floor))
    before=summary(initial);trace=[];evaluations=0;iterations=0;stages=0;free_total=np.zeros(len(coords),bool)
    fl0,fr0=face_cells.T;interior=fr0>=0;fn0=face_nodes[interior];fl0=fl0[interior];fr0=fr0[interior]
    metrics=initial
    for stage in range(int(max_stages)):
        if feasible(metrics):break
        bad=(metrics['quality']<target_quality+.01)|(metrics['volume_change']>target_volume-.3)|(metrics['nonorthogonality']>target_nonorthogonality-1)
        if determinant_target is not None:bad|=metrics['det']<max(determinant_target+.01,determinant_floor or 0.)
        selected=np.zeros(len(coords),bool);selected[cells[bad].ravel()]=True
        for _ in range(int(patch_rings)+stage):
            near=np.any(selected[cells],axis=1);selected[cells[near].ravel()]=True
        free=np.flatnonzero(selected&~fixed);nf=len(free)
        if not nf:break
        free_total[free]=True
        free_mask=np.zeros(len(coords),bool);free_mask[free]=True
        active=np.any(free_mask[cells],axis=1)
        fm=active[fl0]|active[fr0];support=active.copy();support[fl0[fm]]=True;support[fr0[fm]]=True
        supids=np.flatnonzero(support);clook=np.full(len(cells),-1,int);clook[supids]=np.arange(len(supids))
        ac=cells[supids];p0=coords[ac].copy();lookup=np.full(len(coords),nf,int);lookup[free]=np.arange(nf)
        positions=lookup[ac];mask=positions<nf;variables=positions[mask]
        lu=np.linalg.norm(p0-np.roll(p0,1,axis=1),axis=2);lv=np.linalg.norm(np.roll(p0,-1,axis=1)-p0,axis=2)
        count=np.bincount(variables,minlength=nf)
        scale=np.exp(np.bincount(variables,weights=(.5*np.log(np.maximum(lu*lv,1e-28)))[mask],minlength=nf)/count)
        origin=coords[free].copy();act=active[support];fl=clook[fl0[fm]];fr=clook[fr0[fm]];fp=lookup[fn0[fm]];fe0=coords[fn0[fm]]
        def objective(z):
            nonlocal evaluations
            evaluations+=1
            return _geometry_objective(z,p0,positions,scale,act,fl,fr,fp,fe0,
                quality_target=target_quality,volume_target=target_volume,angle_target=target_nonorthogonality,
                determinant_target=determinant_target,determinant_weight=determinant_weight)
        best=[float('inf'),np.zeros(2*nf)];solution=[None];local_iterations=0
        class Stop(Exception):pass
        def observe(z):
            nonlocal iterations,local_iterations
            value,_,local=objective(z);iterations+=1;local_iterations+=1
            if value<best[0]:best[:]=value,z.copy()
            state=dict(stage=stage,iteration=local_iterations,loss=value,**local)
            if callback is not None:callback(state)
            if (local['minQ']>=quality_floor and local['vr']<=volume_limit and local['no']<=nonorthogonality_limit
                    and (determinant_floor is None or local['det']>=determinant_floor)):
                solution[0]=z.copy();trace.append(state);raise Stop()
            if time.monotonic()-start>=time_limit:raise Stop()
        try:
            result=minimize(lambda z:objective(z)[:2],np.zeros(2*nf),jac=True,method='L-BFGS-B',
                bounds=[(-6.,6.)]*(2*nf),callback=observe,
                options=dict(maxiter=int(max_iterations),ftol=1e-16,gtol=1e-9,maxls=30,maxcor=20))
            observe(result.x)
        except Stop:pass
        z=solution[0] if solution[0] is not None else best[1]
        coords[free]=origin+z.reshape(-1,2)*scale[:,None]
        np.testing.assert_array_equal(coords[fixed],original[fixed])
        metrics=coordinate_metrics(coords,cells,face_nodes,face_cells);stages=stage+1
        if time.monotonic()-start>=time_limit:break
    passed=feasible(metrics)
    partial=(metrics['quality'].min()>0 and
             (metrics['quality'].min()>initial['quality'].min() or determinant_target is not None))
    accepted=passed or bool(accept_partial and partial)
    if not accepted:coords=original.copy();metrics=initial
    report=dict(accepted=accepted,feasible=passed,before=before,after=summary(metrics),
                free_nodes=int(free_total.sum()),fixed_nodes_unchanged=bool(np.array_equal(coords[fixed],original[fixed])),
                iterations=iterations,evaluations=evaluations,stages=stages,
                maximum_displacement=float(np.linalg.norm(coords-original,axis=1).max()),
                seconds=time.monotonic()-start,trace=trace)
    return coords,report


class ICEMQualityError(ValueError):
    """The generated mesh failed raw all-cell acceptance after repair."""
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def physical_fixed_mask(mesh, *, single_sharp=False, normal_rows=2):
    """Freeze physical boundaries, first wall cells and near-wall grid rows.

    The single-airfoil C/H policy additionally retains the entire source
    layer except the final two node rows in the wake, away from physical
    wall columns. These are the rows that must bend into the exterior.
    """
    cells=np.asarray(mesh.cells,dtype=np.int64)
    fixed=np.zeros(len(mesh.nodes),dtype=bool)
    wall_faces=np.asarray(mesh.face_tag)==1
    wall_nodes=np.unique(mesh.face_nodes[wall_faces])
    fixed[mesh.face_nodes[np.asarray(mesh.face_tag)!=0].ravel()]=True
    first_cells=np.unique(mesh.face_cells[wall_faces]);first_cells=first_cells[first_cells>=0]
    fixed[np.unique(cells[first_cells])]=True
    blocks=getattr(mesh,'structured_blocks',())
    for block in blocks:
        if block.get('kind')=='outer':continue
        grid=np.asarray(block['node_ids'],dtype=np.int64)
        hit=np.isin(grid,wall_nodes)
        for boundary in (0,-1):
            columns=hit[boundary]
            if columns.any():
                rows=grid[:normal_rows] if boundary==0 else grid[-normal_rows:]
                fixed[rows[:,columns].ravel()]=True
            rows=hit[:,boundary]
            if rows.any():
                columns=grid[:,:normal_rows] if boundary==0 else grid[:,-normal_rows:]
                fixed[columns[rows].ravel()]=True
    if single_sharp:
        source_count=int(mesh.icem_report['wall_nodes'])
        fixed[:source_count]=True
        source=next(block for block in blocks if block.get('kind')=='c_layer')
        grid=np.asarray(source['node_ids'],dtype=np.int64)
        wall_columns=np.isin(grid[0],wall_nodes)
        fixed[grid[-2:][:,~wall_columns].ravel()]=False
        fixed[grid[:,wall_columns].ravel()]=True
        fixed[mesh.face_nodes[np.asarray(mesh.face_tag)!=0].ravel()]=True
    return fixed


def _refresh_geometry(mesh, coordinates):
    """Update finite-volume geometry without rebuilding face/block ownership."""
    from scipy.spatial import cKDTree
    from .allquad import _validate_polygons
    points=coordinates[np.asarray(mesh.cells,dtype=np.int64)]
    area=_validate_polygons(points,'ICEM coordinate repair')
    local=points-points[:,:1]
    following=np.roll(local,-1,axis=1)
    cross=local[...,0]*following[...,1]-local[...,1]*following[...,0]
    mesh.nodes=np.asarray(coordinates,dtype=float).copy()
    mesh.volume=area
    mesh.centroid=points[:,0]+((local+following)*cross[...,None]).sum(axis=1)/(6*area[:,None])
    a,b=mesh.nodes[mesh.face_nodes[:,0]],mesh.nodes[mesh.face_nodes[:,1]]
    tangent=b-a
    mesh.face_area=np.linalg.norm(tangent,axis=1)
    if np.any(mesh.face_area<=0):raise ValueError('ICEM: вырожденная грань после коррекции')
    mesh.face_normal=np.column_stack((tangent[:,1],-tangent[:,0]))/mesh.face_area[:,None]
    mesh.face_center=a+.5*tangent
    wf=np.asarray(mesh.face_tag)==1
    origin=mesh.nodes[np.unique(mesh.face_nodes[wf])].mean(axis=0)
    sub=np.linspace(0.,1.,9)
    samples=(a[wf,None]-origin+sub[None,:,None]*tangent[wf,None]).reshape(-1,2)
    mesh.wall_dist=cKDTree(samples).query(mesh.centroid-origin)[0]
    if not all(np.isfinite(value).all() for value in
               (mesh.centroid,mesh.volume,mesh.face_normal,mesh.wall_dist)):
        raise ValueError('ICEM: некорректная геометрия после коррекции')


def repair_icem_mesh(mesh, elements=None, *, single_sharp=False, time_limit=45.,
                     elastic_time_limit=60., joint_time_limit=90., determinant_time_limit=45.,
                     preoptimized=False, determinant_floor=None):
    """Repair free coordinates and accept only raw Quality >= 0.5 everywhere.

    The auxiliary mesh limits are Volume change <= 5 and Non-orthogonality
    <= 60 degrees. The optimization aims inside these limits for margin.
    ``elements`` is accepted for the ICEM post-build API; physical boundary
    samples and connectivity already belong to ``mesh``.
    """
    from .rans_mesh import cell_quality
    original=np.asarray(mesh.nodes).copy()
    cells=np.asarray(mesh.cells,dtype=np.int64)
    fixed=physical_fixed_mask(mesh,single_sharp=single_sharp)
    wall_faces=np.asarray(mesh.face_tag)==1
    wall_nodes=np.unique(mesh.face_nodes[wall_faces])
    first_cells=np.unique(mesh.face_cells[wall_faces]);first_cells=first_cells[first_cells>=0]
    first_nodes=np.unique(cells[first_cells])
    def meets_limits(coordinates):
        metrics=coordinate_metrics(coordinates,cells,mesh.face_nodes,mesh.face_cells)
        return bool(metrics['quality'].min()>=.5 and metrics['volume_change'].max()<=5.
                    and metrics['nonorthogonality'].max()<=60.)
    repair_stages=[]
    def joint(coordinates, budget):
        result,stage=optimize_coordinates(coordinates,cells,mesh.face_nodes,mesh.face_cells,fixed,
            target_quality=.54,target_volume=4.8,target_nonorthogonality=58.,
            quality_floor=.515,volume_limit=4.9,nonorthogonality_limit=58.5,
            time_limit=budget,max_iterations=1800 if not single_sharp else 1200,
            max_stages=3 if not single_sharp else 2,accept_partial=True)
        repair_stages.append(dict(method='joint quality/volume/nonorthogonality',report=stage))
        return result,stage
    def elastic(coordinates):
        from .icem_elastic import elastic_coordinates
        result,stage=elastic_coordinates(coordinates,cells,mesh.face_nodes,mesh.face_cells,fixed,
            max_iterations=1500,time_limit=elastic_time_limit)
        metrics=coordinate_metrics(result,cells,mesh.face_nodes,mesh.face_cells)
        stage['global_metrics']=dict(quality_min=float(metrics['quality'].min()),
            cells_below05=int((metrics['quality']<.5).sum()),
            volume_change_max=float(metrics['volume_change'].max()),
            nonorthogonality_max=float(metrics['nonorthogonality'].max()))
        repair_stages.append(dict(method='elastic angle seed',report=stage))
        return result
    initial_quality = 1. if preoptimized else float(
        coordinate_metrics(original,cells,mesh.face_nodes,mesh.face_cells)['quality'].min())
    if preoptimized:
        coords, optimization = original, dict(accepted=True, method='external coordinate and topology repair')
    elif single_sharp:
        # Keep the proved single-airfoil path and its 45-second budget.
        coords,optimization=joint(original,time_limit)
    elif initial_quality<.3:
        coords=elastic(original)
        coords,optimization=joint(coords,joint_time_limit)
    else:
        coords,optimization=joint(original,time_limit)
        if not meets_limits(coords):
            coords=elastic(coords)
            coords,optimization=joint(coords,joint_time_limit)
    if not np.array_equal(coords,original):_refresh_geometry(mesh,coords)
    quality=cell_quality(mesh)
    def official_limits(quality):
        return bool(np.isfinite(quality['quality']).all() and quality['quality'].min()>=.5
            and quality['vol_ratio'].max()<=5. and quality['nonortho'].max()<=60.
            and np.isfinite(mesh.volume).all() and (mesh.volume>0).all() and (quality['det']>0).all())
    determinant_cleanup=dict(attempted=False,accepted=False,target=.2,floor=.15)
    if not preoptimized and official_limits(quality) and quality['det'].min()<.1:
        preserved=mesh.nodes.copy()
        candidate,determinant_report=optimize_coordinates(preserved,cells,mesh.face_nodes,mesh.face_cells,fixed,
            target_quality=.54,target_volume=4.8,target_nonorthogonality=58.,
            quality_floor=.515,volume_limit=4.9,nonorthogonality_limit=58.5,
            determinant_target=.2,determinant_floor=.15,time_limit=determinant_time_limit,
            max_iterations=1200,max_stages=2,accept_partial=False)
        if not np.array_equal(candidate,preserved):_refresh_geometry(mesh,candidate)
        candidate_quality=cell_quality(mesh)
        retained=bool(official_limits(candidate_quality) and candidate_quality['det'].min()>=.15)
        determinant_report['retained']=retained
        determinant_report['official_candidate_metrics']=dict(
            quality_min=float(candidate_quality['quality'].min()),
            volume_change_max=float(candidate_quality['vol_ratio'].max()),
            nonorthogonality_max=float(candidate_quality['nonortho'].max()),
            determinant_min=float(candidate_quality['det'].min()),
            cells_determinant_below01=int((candidate_quality['det']<.1).sum()),
            cells_determinant_below03=int((candidate_quality['det']<.3).sum()))
        if retained:
            coords=mesh.nodes.copy();quality=candidate_quality
        elif not np.array_equal(mesh.nodes,preserved):
            _refresh_geometry(mesh,preserved)
        determinant_cleanup.update(attempted=True,accepted=retained,report=determinant_report)
        repair_stages.append(dict(method='optional determinant cleanup',report=determinant_report))
    qmin=float(quality['quality'].min());below=int((quality['quality']<.5).sum())
    vmax=float(quality['vol_ratio'].max());nmax=float(quality['nonortho'].max())
    dmin=float(quality['det'].min())
    passed=official_limits(quality) and (determinant_floor is None or dmin >= determinant_floor)
    physical_exact=bool(np.array_equal(mesh.nodes[wall_nodes],original[wall_nodes]))
    first_exact=bool(np.array_equal(mesh.nodes[first_nodes],original[first_nodes]))
    fixed_exact=bool(np.array_equal(mesh.nodes[fixed],original[fixed]))
    if not (physical_exact and first_exact and fixed_exact):
        raise AssertionError('ICEM coordinate repair moved a preserved physical/wall-layer node')
    report=dict(requirement_quality_min=.5,comparison='raw >= 0.5',all_cells_included=True,
        excluded_cells=0,metric_changed=False,passed=passed,cells=len(cells),
        quality_min=qmin,cells_below05=below,volume_change_max=vmax,
        nonorthogonality_max=nmax,physical_wall_coordinates_exact=physical_exact,
        wall_first_cell_coordinates_exact=first_exact,requested_first_height_preserved=first_exact,
        fixed_nodes_unchanged=fixed_exact,normal_node_rows_preserved=2,optimization=optimization,
        repair_stages=repair_stages,determinant_cleanup=determinant_cleanup,
        determinant_min=float(quality['det'].min()),
        cells_determinant_below01=int((quality['det']<.1).sum()),
        cells_determinant_below03=int((quality['det']<.3).sum()))
    if determinant_floor is not None:
        report.update(requirement_determinant_min=determinant_floor,
                      cells_determinant_below_floor=int((quality['det']<determinant_floor).sum()))
    source_count=int(mesh.icem_report.get('wall_nodes',mesh.icem_report.get('source_nodes',0)))
    if source_count:
        source_exact=bool(np.array_equal(mesh.nodes[:source_count],original[:source_count]))
        report['source_layer_coordinates_exact']=source_exact
        report['source_wake_reshaped']=bool(single_sharp and not source_exact)
        if 'wall_coordinates_exact' in mesh.icem_report:
            mesh.icem_report['wall_coordinates_exact']=source_exact
    mesh.icem_quality_report=report
    mesh.icem_report.update(quality_acceptance=report,
        physical_wall_coordinates_exact=physical_exact,
        wall_first_cell_coordinates_exact=first_exact,requested_first_height_preserved=first_exact)
    if not passed:
        determinant_detail = (f'Determinant 2x2_min={dmin:.9g}, требуется ≥ {determinant_floor:g}; '
                              if determinant_floor is not None else '')
        message=('ICEM: сетка не прошла проверку всех ячеек: '
            + determinant_detail +
            f'Quality_min={qmin:.9g}, ниже 0,5: {below}/{len(cells)}; '
            f'Volume change_max={vmax:.9g}; Non-orthogonality_max={nmax:.9g}°. '
            'Требуется Quality ≥ 0,5, Volume change ≤ 5 и Non-orthogonality ≤ 60°; '
            'расчёт на этой сетке не запущен.')
        raise ICEMQualityError(message,report)
    return mesh
