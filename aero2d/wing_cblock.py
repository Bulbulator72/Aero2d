"""Experimental swept half-wing. Run in its own process (Gmsh owns global state)."""
from pathlib import Path
import numpy as np


def wall_levels(rows,first,growth):
    from .wing_layers import levels
    if not (4<=rows<=24 and .0001<=first<=.005 and 1<=growth<=1.5):
        raise ValueError("C-блок · 4–24 ряда, первый 0,01–0,5 % хорды, рост 1–1,5")
    h = levels(rows,first,growth)
    if h[-1]>.10:
        raise ValueError("C-блок · толщина превышает 10 % хорды, уменьшите рост или число рядов")
    return h


def wake_options(size,width,length):
    """Optional field in root-chord units. Size 0 disables it."""
    if not (np.isfinite([size,width,length]).all() and
            (size==0 or .012<=size<=.12) and .025<=width<=.25 and .4<=length<=2.5):
        raise ValueError("C-блок · след: шаг 0 либо 1,2–12% хорды, полуширина 2,5–25%, длина 0,4–2,5 хорды")
    return size,width,length


def section(contour=None,rows=8,first=.002,growth=1.3, *, refine_outer=False,
            wake_size=0.,wake_width=.06,wake_length=1.25):
    from .cblock import build_cblock_mesh
    from .geometry import Airfoil, naca4
    profile = naca4("0012",60) if contour is None else Airfoil(*contour.T)
    thickness = wall_levels(rows,first,growth)[-1]
    # Preserve the original rounded profile thickness for the legacy preset.
    if (rows,first,growth)==(8,.002,1.3):
        thickness = .047
    size,width,length = wake_options(wake_size,wake_width,wake_length)
    x_te = float(np.max(profile.x))
    y_te = float(np.mean(np.asarray(profile.y)[np.asarray(profile.x)>x_te-.002]))
    field = (x_te,y_te,size,width,length) if size else None
    return build_cblock_mesh([profile],1.,first,growth,thickness,5.,1.,
                             [],.035,.035,.28 if refine_outer else .42,flow_alpha=0.,layer_count=rows,
                             blunt_step=.004,wake_zone=field)


def tip(g, mesh, size=.014):
    """Mesh the exposed flat tip with exactly the same boundary nodes."""
    g.model.add("tip")
    # Transfinite boundary edges alone do not control the first interior triangles.
    g.option.setNumber("Mesh.MeshSizeMax",size)
    geo = g.model.geo
    wall = mesh.face_nodes[mesh.face_tag==1]
    ids = np.unique(wall)
    tags = {i:geo.addPoint(*mesh.nodes[i],0,.022) for i in ids}
    curves = [geo.addLine(tags[b],tags[a]) for a,b in wall]
    geo.addPlaneSurface([geo.addCurveLoop(curves,reorient=True)])
    geo.synchronize()
    m = g.model.mesh
    for c in curves:
        m.setTransfiniteCurve(c,2)
    m.generate(2)
    mapping = {int(m.getNodes(0,t)[0][0]):int(i) for i,t in tags.items()}
    new,xyz,_ = m.getNodes(2)
    mapping.update({int(tag):len(mesh.nodes)+i for i,tag in enumerate(new)})
    faces = np.array([mapping[int(t)] for t in m.getElementsByType(2)[1]]).reshape(-1,3)
    return xyz.reshape(-1,3)[:,:2],faces


def _expand(distance, first, count, limit):
    """Expand from an exact wall spacing, bounding growth and the outer step."""
    exponents = np.arange(count)
    def widths(ratio):
        return np.minimum(first*ratio**exponents,limit)
    lo,hi = 1.,1.5
    if widths(lo).sum()>distance or widths(hi).sum()<distance:
        raise ValueError("Недостаточно интервалов для плавного перехода от законцовки")
    for _ in range(55):
        mid = (lo+hi)/2
        if widths(mid).sum()<distance:
            lo = mid
        else:
            hi = mid
    return widths(hi)


def graded_intervals(span,count,first,ratio):
    """Spanwise widths from the tip back to the symmetry plane, in root chords."""
    j = np.arange(count)
    # Aim for a finer root interval, then track the change in local chord.
    target = np.linspace(np.clip(ratio,.75,1.25),1.,count)
    target *= np.minimum(1.,.38*1.45**j[::-1])
    # Cap expansion away from the tip. Use the existing spacing if the row
    # budget cannot reach the root at this growth rate.
    cap = 2*first*1.45**j
    if cap.sum()<span:
        return None
    lo,hi = 0.,float(np.max(cap/target))
    for _ in range(60):
        step = (lo+hi)/2
        widths = np.minimum(cap,step*target)
        if widths.sum()>span:
            hi = step
        else:
            lo = step
    return widths


def ease_outer_planes(points,z,count,protected,mesh, *, target=None):
    """Relax thin tip intervals only in the distant air, before planform mapping."""
    span = z[count]
    tail = np.maximum(np.diff(z[count:]),.05)
    outer = np.r_[np.linspace(0,span,count+1),span+np.cumsum(tail)*(z[-1]-span)/tail.sum()]
    outer[-1] = z[-1]
    # Bound slope for very long wings. Lock the symmetry, tip and end planes.
    shift = outer-z
    shift *= min(1.,.75/max(1.e-12,np.max(np.abs(shift))))
    radius = np.linalg.norm(mesh.nodes-[.5,0.],axis=1)
    u = np.clip((radius-protected)/2.65,0.,1.)
    weight = u*u*(3-2*u)
    # Bound the thickness ratio at either end of every cross-section edge.
    # This avoids kinks in the thinnest rows as they expand into the far field.
    change = np.diff(shift)/np.diff(z)
    a,b = mesh.face_nodes.T
    for _ in range(60):
        before = weight.copy()
        for k in (change.max(),change.min()):
            if abs(k)<1.e-12:
                continue
            bound = (1.48 if k>0 else 1/1.48)
            upper = bound*weight+(bound-1)/k
            np.minimum.at(weight,a,upper[b])
            np.minimum.at(weight,b,upper[a])
        if np.array_equal(before,weight):
            break
    # Cap interior nodes are outside the base numbering and stay fixed.
    if target is not None:
        # Keep the original displacement through the cap layers. Resample
        # only the part of the continuous Z mapping with fewer intervals.
        shift = np.interp(target,z,shift)
        z = target
    offset = 0
    size = len(weight)
    full = (len(points)-count*size)//(len(z)-count)
    for i,delta in enumerate(shift):
        points[offset:offset+size,2] += delta*weight
        offset += size if i<count else full



def planes(span, clearance, count, outer_limit=None, *, rows=8, first=.002, growth=1.3, compact=False, relax_tip=False, thin_tail=False):
    if not (np.isfinite([span,clearance]).all() and span>0 and clearance>0
            and isinstance(count,int) and 12<=count<=40):
        raise ValueError("Число интервалов по полуразмаху должно быть целым от 12 до 40")
    h = wall_levels(rows,first,growth)
    last = h[-1]-h[-2]
    remaining = clearance-h[-1]
    if remaining<last:
        raise ValueError("Недостаточный отступ за законцовкой")
    if relax_tip:
        # A constant step in log(1+k*d)/k grows with distance d past the wall rows.
        compact = True
        k = .36 if thin_tail else .30
        remaining = np.log1p(k*remaining)/k
    n = int(np.ceil(np.log1p(.32*remaining/last)/np.log(1.32)))
    limit = clearance if outer_limit is None else outer_limit
    if not last<=limit<=clearance:
        raise ValueError("Недопустимый внешний шаг")
    if remaining>limit*150:
        raise ValueError("Слишком много рядов за торцом. Увеличьте шаг по Z.")
    while np.minimum(last*1.32**np.arange(n),limit).sum()<remaining:
        n += 1
    tail = np.cumsum(_expand(remaining,last,n,limit))
    if relax_tip:
        tail = np.expm1(k*tail)/k
    # A coarse span grid may need a slightly larger step just inside the tip.
    start = max(h[0],span*.5/(1.5**count-1)*1.001)
    limit = span*.34 if count<18 else 2.4*span/count
    if compact:
        limit = 1.65*span/count
    possible = start*1.5**np.arange(count)
    if np.minimum(possible,limit).sum()<span:
        # Keep the cap feasible even for short row budgets and thin first layers.
        lo,hi = span/count,span
        for _ in range(45):
            mid = (lo+hi)/2
            if np.minimum(possible,mid).sum()<span:
                lo = mid
            else:
                hi = mid
        limit = hi
    inside = _expand(span,start,count,limit)
    z = np.r_[0.,np.cumsum(inside[::-1]),span+h,span+h[-1]+tail]
    z[count],z[-1] = span,span+clearance
    return z


def sweep(mesh, extra, cap, z, count):
    all_xy = np.vstack((mesh.nodes,extra))
    points, elements = [], []
    def add(group,kind,ids):
        elements.append((group,kind,ids))
    offset = 0
    for i,level in enumerate(z):
        xy = mesh.nodes if i<count else all_xy
        points.append(np.column_stack((xy,np.full(len(xy),level))))
        top = offset+len(xy)
        for size in (3,4):
            face = np.asarray([c for c in mesh.cells if len(c)==size])
            if i>=count and size==3:
                face = np.vstack((face,cap))
            if i==0:
                add(2,size-1,face[:,::-1])
            if i==len(z)-1:
                add(3,size-1,face+offset)
            else:
                add(4,6 if size==3 else 5,np.hstack((face+offset,face+top)))
        if i==count:
            add(1,2,cap[:,::-1]+offset)
        if i<len(z)-1:
            for tag in ([1,2] if i<count else [2]):
                edge = mesh.face_nodes[mesh.face_tag==tag]
                add(1 if tag==1 else 3,3,np.hstack((edge+offset,edge[:,::-1]+top)))
        offset = top
    return np.vstack(points),elements


def reference_lengths(chord,span,ratio,angle=0.):
    """Mean aerodynamic chord and projected area of one trapezoidal half-wing."""
    ratio *= np.cos(angle)  # Planform projection onto XZ.
    return (2*chord*(1+ratio+ratio**2)/(3*(1+ratio)),span*chord*(1+ratio)/2)


def deform(points, span, ratio, offset, angle=0., rise=0.):
    """Work in root chords. Freeze the tip shape beyond the wing and the cylinder rim."""
    if ratio==1 and offset==0 and angle==0 and rise==0:
        return
    xy = points[:,:2]
    r = np.linalg.norm(xy-[.5,0],axis=1)
    u = np.clip((r-1.6)/3.2,0.,1.)
    blend = (1-u*u*(3-2*u))*np.minimum(points[:,2]/span,1.)
    # Interpolate homologous points along the actual CAD rulings. Interpolating
    # incidence alone would put intermediate sections off the STEP surface.
    cs,sn = np.cos(angle),np.sin(angle)
    tip_xy = ratio*(xy @ np.array([[cs,sn],[-sn,cs]]))+[offset,rise]
    xy += blend[:,None]*(tip_xy-xy)


def spread_tip(points, start, end, center, *, gain=2.):
    """Expand fine columns past the last cap layer, in root-chord coordinates."""
    # The cylinder is centred on the root mid-chord. Limit the displacement
    # to an inscribed disk even when the tip has large sweep.
    radius = min(4.3,4.95-np.linalg.norm(center-[.5,0.]))
    if radius<=0 or end<=start:
        raise ValueError("Недостаточно места для расширения сетки за торцом")
    mask = points[:,2]>start
    xy = points[mask,:2]-center
    r = np.linalg.norm(xy,axis=1)
    # Bound radial compression. For g=r/(1+(r/a)^4)^.25, 0<=g<=a and
    # g' >= 0. The final radial derivative is at least 1-4*a/radius.
    a = min(.65,.155*radius)
    weight = np.maximum(0.,1-(r/radius)**2)/(1+(r/a)**4)**.25
    depth = (points[mask,2]-start)/(end-start)
    points[mask,:2] += xy*(gain*depth*weight)[:,None]


def spread_edge(points, start, edge, ratio, *, end=None):
    """Dilate the trailing-edge columns locally before the global tip expansion."""
    # The compact support stays inside the cylinder. Smoothly taper to zero
    # displacement and slope at the rim, scaling lengths by the tip chord.
    radius = min(.42*ratio,4.95-np.linalg.norm(edge-[.5,0.]))
    if radius<=0:
        raise ValueError("Недостаточно места для разрежения у задней кромки")
    mask = points[:,2]>start
    xy = points[mask,:2]-edge
    r = np.linalg.norm(xy,axis=1)/radius
    weight = np.maximum(0.,1-r*r)**2/(1+(5.6*r)**2)**.48
    depth = points[mask,2]-start
    if end is not None:
        # Expand earlier to avoid stretching columns after cap adjustment.
        # Taper the extra expansion to zero at the end of the cylinder.
        weight *= 1 + .18*(1 - depth/(end-start))
    points[mask,:2] += xy*(weight*(-np.expm1(-depth/.42)))[:,None]


def generate(parent, count=24, geometry=None, *, rows=8, first=.002, growth=1.3, compact=False, relax_tip=False, grade_span=False, thin_tail=False, match_section=False, match_cap=False, refine_outer=False,
             wake_size=0., wake_width=.06, wake_length=1.25):
    import gmsh as g
    import tempfile
    import shutil
    from .wing_foam import TEMPLATE
    contour,origin,chord,span = geometry[:4] if geometry is not None else (None,np.zeros(2),1.,2.)
    ratio,shift = geometry[4:6] if geometry is not None and len(geometry)>4 else (1.,0.)
    angle,rise = geometry[6:] if geometry is not None and len(geometry)>6 else (0.,0.)
    if ratio<=0 or max(abs(shift),abs(rise),abs(shift+(ratio-1)*chord))>=3*chord:
        raise ValueError("Смещение выходит за диапазон цилиндрической области C-блока")
    match_section = match_section or match_cap
    thin_tail = thin_tail or match_section
    grade_span = grade_span or thin_tail
    relax_tip = relax_tip or grade_span
    compact = compact or relax_tip
    limit = .14*min(1.,ratio) if compact else (.32*min(1.,ratio) if geometry is not None else None)
    spacing = dict(rows=rows,first=first,growth=growth,compact=compact,relax_tip=relax_tip)
    z = planes(span/chord,4.,count,limit,**spacing)
    if grade_span:
        widths = graded_intervals(span/chord,count,first,ratio)
        if widths is not None:
            z[1:count] = np.cumsum(widths[::-1])[:-1]

    original = z
    if thin_tail and not match_section:
        z = planes(span/chord,4.,count,limit,**spacing,thin_tail=True)
        z[:count+rows+1] = original[:count+rows+1]
    mesh = section(contour,rows,first,growth,refine_outer=refine_outer,
                   wake_size=wake_size,wake_width=wake_width,wake_length=wake_length)
    if match_section:
        from .wing_matching import match_profile, match_tail
        # The temporary section supplies connectivity and points only. All
        # metrics are recomputed from the final volume mesh.
        mesh.nodes = match_profile(mesh)
    g.initialize([],readConfigFiles=False)
    try:
        g.option.setNumber("General.Terminal",0)
        g.option.setNumber("General.NumThreads",1)
        extra,cap = tip(g,mesh,.012 if geometry is not None else .014)
        if match_cap:
            from .wing_matching import balance_cap
            extra = balance_cap(mesh,extra,cap)
        points,blocks = sweep(mesh,extra,cap,z,count)
        if grade_span:
            wall_nodes = mesh.nodes[mesh.face_nodes[mesh.face_tag==1]]
            protected = max(.65,np.linalg.norm(wall_nodes-[.5,0.],axis=2).max()+.11)
            ease_outer_planes(points,original,count,protected,mesh,target=z if thin_tail else None)
        deform(points,span/chord,ratio,shift/chord,angle,rise/chord)
        if relax_tip:
            center = np.array([shift,rise])/chord + .5*ratio*np.array([np.cos(angle),np.sin(angle)])
            if thin_tail:
                edge = 2*center-np.array([shift,rise])/chord
                spread_edge(points,z[count+rows],edge,ratio,end=z[-1] if match_cap else None)
            if match_section:
                protected_end = count*len(mesh.nodes)+(rows+1)*(len(mesh.nodes)+len(extra))
                spread_tip(points[:protected_end],z[count+rows],z[-1],center)
                spread_tip(points[protected_end:],z[count+rows],z[-1],center,gain=1.8)
                match_tail(points,z,count,rows,mesh,cap,power=.35 if match_cap else .65)
            else:
                spread_tip(points,z[count+rows],z[-1],center)
        points *= chord
        points[:,:2] += origin
        z *= chord
        g.clear()
        g.model.add("wing")
        m = g.model.mesh
        for tag,name in enumerate(("wing","symmetryRoot","farfield","air"),1):
            dim = 3 if tag==4 else 2
            g.model.addDiscreteEntity(dim,tag)
            g.model.addPhysicalGroup(dim,[tag],tag,name)
        m.addNodes(3,4,np.arange(1,len(points)+1),points.ravel())
        sizes = {}
        for tag,kind in sorted(set((t,k) for t,k,_ in blocks)):
            ids = np.vstack([v for t,k,v in blocks if t==tag and k==kind])
            sizes[tag,kind] = len(ids)
            m.addElementsByType(tag,kind,[],ids.ravel()+1)
        qualities,volumes = [],[]
        for kind in (5,6):
            tags = m.getElementsByType(kind)[0]
            qualities.append(m.getElementQualities(tags,"minSICN"))
            volumes.append(m.getElementQualities(tags,"volume"))
            if not (m.getElementQualities(tags,"minDetJac")>0).all():
                raise ValueError("Вырожденная объёмная ячейка")
        case = Path(tempfile.mkdtemp(prefix="wing_c_",dir=parent)).resolve()
        shutil.copytree(TEMPLATE,case,dirs_exist_ok=True)
        g.option.setNumber("Mesh.MshFileVersion",2.2)
        g.write(str(case/"air.msh"))
        def group(tag,kind):
            return np.vstack([v for t,k,v in blocks if t==tag and k==kind])
        sides = group(1,3)
        skin = np.vstack((group(1,2),sides[:,[0,1,2]],sides[:,[0,2,3]]))
        np.savez(case/"preview.npz",points=points,cells=group(4,5),prisms=group(4,6),
                 wall=skin,twist=[ratio,angle],quality=np.concatenate(qualities),volumes=np.concatenate(volumes))
        np.savez(case/"cblock.npz",hexes=sizes[4,5],prisms=sizes[4,6],
                 wing=sizes[1,2]+sizes[1,3],symmetryRoot=sizes[2,2]+sizes[2,3],
                 farfield=sizes[3,2]+sizes[3,3],z=z,grade_span=grade_span,rows=rows,first=first,growth=growth,compact=compact,relax_tip=relax_tip,thin_tail=thin_tail,match_section=match_section,match_cap=match_cap,refine_outer=refine_outer,wake_size=wake_size,wake_width=wake_width,wake_length=wake_length)
        print(case,sizes,flush=True)
        return case
    finally:
        g.finalize()


def demo(parent, count=24, geometry=None, *, rows=8, first=.002, growth=1.3, compact=False, relax_tip=False, grade_span=False, thin_tail=False, match_section=False, match_cap=False, refine_outer=False,
             wake_size=0., wake_width=.06, wake_length=1.25):
    """Keep process-wide Gmsh state outside Tk, including on Windows."""
    import subprocess
    import sys
    root = Path(parent).resolve()
    if not str(root).isascii() or any(c.isspace() for c in str(root)):
        raise ValueError("Для OpenFOAM выберите путь латиницей без пробелов")
    import tempfile
    code = ("import sys; sys.path.insert(0,sys.argv[1]); "
            "from aero2d.wing_cblock import worker; worker()")
    with tempfile.TemporaryDirectory() as work:
        source = ""
        if geometry is not None:
            source = str(Path(work)/"section.npz")
            contour,origin,chord,span = geometry[:4]
            np.savez(source,contour=contour,origin=origin,chord=chord,span=span,plan=geometry[4:])
        result = subprocess.run([sys.executable,"-I","-X","utf8","-c",code,
                                 str(Path(__file__).resolve().parents[1]),str(root),str(count),source,
                                 str(rows),str(first),str(growth),str(int(compact)),str(int(relax_tip)),str(int(grade_span)),str(int(thin_tail)),str(int(match_section)),str(int(match_cap)),str(int(refine_outer)),
                                 str(wake_size),str(wake_width),str(wake_length)],
                                capture_output=True,encoding="utf8",errors="replace",timeout=180)
    if result.returncode:
        raise ValueError("C-блок 3D · "+result.stderr[-700:])
    return Path(result.stdout.strip().splitlines()[-1])


def worker():
    import sys
    geometry = None
    if sys.argv[4]:
        with np.load(sys.argv[4]) as data:
            geometry = data["contour"],data["origin"],float(data["chord"]),float(data["span"]),*data["plan"]
    print(generate(sys.argv[2],int(sys.argv[3]),geometry,rows=int(sys.argv[5]),
                   first=float(sys.argv[6]),growth=float(sys.argv[7]),compact=bool(int(sys.argv[8])),
                   relax_tip=bool(int(sys.argv[9])),grade_span=bool(int(sys.argv[10])),thin_tail=bool(int(sys.argv[11])),
                   match_section=bool(int(sys.argv[12])),match_cap=bool(int(sys.argv[13])),
                   refine_outer=bool(int(sys.argv[14])),wake_size=float(sys.argv[15]),
                   wake_width=float(sys.argv[16]),wake_length=float(sys.argv[17])))
