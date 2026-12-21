"""Swept two-element C-block for the bundled straight, full-span flap only."""
from pathlib import Path
import hashlib
import numpy as np

from . import wing_cblock as cb

DIGEST = "75308bcd0c47cac5e2078dbba5d6fc67b03698c1bb20d205a7770fb8415df93c"


def profiles(source):
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_BSplineCurve
    from . import wing_cad as cad
    from .geometry import Airfoil
    if hashlib.sha256(Path(source).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=DIGEST:
        raise ValueError("C-блок пары поддерживает только штатный wing_flap.step (15°)")
    elements, curves = [], []
    for body,n in zip(cad.load(source).bodies,(60,38)):
        for edge in cad.parts(body,TopAbs_EDGE):
            if abs(cad.bounds(edge)[5])>1.e-6:
                continue
            curve = BRepAdaptor_Curve(cad.TopoDS.Edge_s(edge))
            if curve.GetType()==GeomAbs_BSplineCurve:
                break
        a,b = curve.FirstParameter(),curve.LastParameter()
        u = .5*(1-np.cos(np.linspace(0,np.pi,n)))
        u = .68*u + .32*np.linspace(0,1,n)
        t = np.r_[1-.5*u,.5-.5*u[1:]]
        pts = np.array([curve.Value(a+(b-a)*f).Coord()[:2] for f in t])
        elements.append(Airfoil(*pts.T))
        curves.append(curve.BSpline())
    return elements,curves


def section(source,rows,first,growth,gap):
    from .cblock import build_cblock_mesh
    from .wing_matching import match_profile
    from OCP.GeomAPI import GeomAPI_ProjectPointOnCurve
    from OCP.gp import gp_Pnt
    if not .001<=gap<=.012:
        raise ValueError("Шаг в щели от 1 до 12 мм")
    elements,curves = profiles(source)
    line = np.linspace([1.,-.01],[1.05,-.035],50)
    thickness = min(.021,cb.wall_levels(rows,first,growth)[-1])
    mesh = build_cblock_mesh(elements,1.,first,growth,thickness,5.,1.,
                             [line.T],gap,.035,.40,flow_alpha=0.,layer_count=rows,blunt_step=.003)
    if mesh.closed_wall_blocks!=[0,1] or mesh.wall_layer_counts!=(rows,rows):
        raise ValueError("Не удалось сохранить оба пристеночных блока и заданное число рядов")
    # Reproject subdivision points on the exact STEP curve. The straight
    # trailing face is already meshed by the blunt-edge strip.
    for i,curve in enumerate(curves):
        ids = np.unique(mesh.face_nodes[mesh.face_body==i])
        a,b = elements[i].coords()[[0,-1]]
        for j in ids:
            p = mesh.nodes[j]
            if abs((p-a) @ np.array([b[1]-a[1],a[0]-b[0]]))<1.e-12:
                continue
            project = GeomAPI_ProjectPointOnCurve(gp_Pnt(*p,0),curve)
            if not project.NbPoints() or project.LowerDistance()>first*.2:
                raise ValueError("Не удалось привязать стенку к контуру STEP")
            mesh.nodes[j] = project.NearestPoint().Coord()[:2]
    mesh.nodes = match_profile(mesh)
    smooth_joint(mesh)
    return mesh


def caps(g,mesh):
    from types import SimpleNamespace
    from .wing_matching import balance_cap
    extra,cap = [],[]
    for body,size in enumerate((.012,.006)):
        g.clear()
        part = SimpleNamespace(nodes=mesh.nodes,face_nodes=mesh.face_nodes,
                               face_tag=(mesh.face_body==body).astype(int))
        xy,faces = cb.tip(g,part,size)
        faces[faces>=len(mesh.nodes)] += sum(map(len,extra))
        extra.append(xy)
        cap.append(faces)
    return balance_cap(mesh,np.vstack(extra),np.vstack(cap)),cap


def build(parent,count,rows,first,growth,gap,source="benchmarks/openfoam_halfwing/wing_flap.step"):
    import gmsh as g
    from .wing_foam import TEMPLATE
    from .wing_matching import match_tail
    import shutil,tempfile
    if not 12<=count<=40:
        raise ValueError("Число интервалов по полуразмаху от 12 до 40")
    z = cb.planes(2.,4.,count,.14,rows=rows,first=first,growth=growth,compact=True,relax_tip=True)
    widths = cb.graded_intervals(2.,count,first,1.)
    if widths is not None:
        z[1:count] = np.cumsum(widths[::-1])[:-1]
    mesh = section(source,rows,first,growth,gap)
    g.initialize([],readConfigFiles=False)
    try:
        g.option.setNumber("General.Terminal",0)
        g.option.setNumber("General.NumThreads",1)
        extra,ends = caps(g,mesh)
        cap = np.vstack(ends)
        points,blocks = cb.sweep(mesh,extra,cap,z,count)
        cb.ease_outer_planes(points,z,count,1.,mesh)
        cb.spread_tip(points,z[count+rows],z[-1],np.array([.78,-.02]),gain=1.8)
        match_tail(points,z,count,rows,mesh,cap,power=.35)
        # sweep preserves both the order of section wall edges and the cap order.
        flap = mesh.face_body[mesh.face_tag==1]==1
        groups = {}
        for tag,kind,ids in blocks:
            if tag==1:
                mask = flap if kind==3 else np.arange(len(ids))>=len(ends[0])
                groups.setdefault((5,kind),[]).append(ids[mask])
                ids = ids[~mask]
            groups.setdefault((tag,kind),[]).append(ids)
        groups = {k:np.vstack(v) for k,v in groups.items()}
        g.clear()
        g.model.add("slotted")
        m = g.model.mesh
        counts = {}
        for tag,name in enumerate(("wing","symmetryRoot","farfield","air","flap"),1):
            dim = 3 if tag==4 else 2
            g.model.addDiscreteEntity(dim,tag)
            g.model.addPhysicalGroup(dim,[tag],tag,name)
            if dim==2:
                counts[name] = len(groups[tag,2])+len(groups[tag,3])
        m.addNodes(3,4,np.arange(1,len(points)+1),points.ravel())
        for (tag,kind),ids in sorted(groups.items()):
            m.addElementsByType(tag,kind,[],ids.ravel()+1)
        qualities,volumes = [],[]
        for kind in (5,6):
            tags = m.getElementsByType(kind)[0]
            qualities.append(m.getElementQualities(tags,"minSICN"))
            volumes.append(m.getElementQualities(tags,"volume"))
            if not (m.getElementQualities(tags,"minDetJac")>0).all():
                raise ValueError("Вырожденная объёмная ячейка у пары профилей")
        case = Path(tempfile.mkdtemp(prefix="wing_pair_",dir=parent)).resolve()
        shutil.copytree(TEMPLATE,case,dirs_exist_ok=True)
        g.option.setNumber("Mesh.MshFileVersion",2.2)
        g.write(str(case/"air.msh"))
        sides = np.vstack([groups[i,3] for i in (1,5)])
        skin = np.vstack((groups[1,2],groups[5,2],sides[:,[0,1,2]],sides[:,[0,2,3]]))
        np.savez(case/"preview.npz",points=points,cells=groups[4,5],prisms=groups[4,6],
                 wall=skin,quality=np.concatenate(qualities),volumes=np.concatenate(volumes))
        np.savez(case/"cblock.npz",hexes=len(groups[4,5]),prisms=len(groups[4,6]),**counts,
                 z=z,rows=rows,first=first,growth=growth,gap=gap,grade_span=True)
        return case
    finally:
        g.finalize()


def smooth_joint(mesh):
    """Improve the worst corner in the gap, preserving the first rows and areas."""
    from .wing_matching import _geometry
    sets = [np.array([c for c in mesh.cells if len(c)==k]) for k in (3,4)]
    xy = mesh.nodes
    locked = set(np.unique(mesh.face_nodes[mesh.face_tag==1]))
    locked.update(np.unique(sets[1][np.isin(sets[1],list(locked)).any(1)]))
    edges = {}
    adjacent = [[] for _ in mesh.cells]
    incident = [[] for _ in xy]
    for i,cell in enumerate(mesh.cells):
        for a,b in zip(cell,np.roll(cell,1)):
            incident[a].append(i)
            key = min(a,b),max(a,b)
            if key in edges:
                j = edges[key]
                adjacent[i].append(j)
                adjacent[j].append(i)
            edges[key] = i
    def evaluate(p):
        d = np.roll(p,-1,axis=-2)-p
        e = -np.roll(d,1,axis=-2)
        jac = d[...,0]*e[...,1]-d[...,1]*e[...,0]
        q = jac/(np.linalg.norm(d,axis=-1)*np.linalg.norm(e,axis=-1))
        return q.min(-1),jac.mean(-1)*.5
    areas = np.empty(len(mesh.cells))
    for k,cells in enumerate(sets,3):
        areas[[len(c)==k for c in mesh.cells]] = _geometry(xy,cells)[1]
    angles = np.arange(16)*np.pi/8
    directions = np.vstack(([0.,0.],np.c_[np.cos(angles),np.sin(angles)]))
    for scale in (.16,.1,.07,.04,.02):
        q,_ = evaluate(xy[sets[0]])
        center = xy[sets[0]].mean(1)
        x,y = center.T
        poor = (q<.55)&(x>.97)&(x<1.08)&(abs(y)<.07)
        for node in np.unique(sets[0][poor]):
            if node in locked:
                continue
            ids = incident[node]
            ring = np.unique([i for j in ids for i in mesh.cells[j] if i!=node])
            r = np.linalg.norm(xy[ring]-xy[node],axis=1).min()
            choices = xy[node]+scale*r*directions
            scores = np.ones(len(choices))
            new = {}
            for i in ids:
                c = np.asarray(mesh.cells[i])
                trial = np.tile(xy[c],(len(choices),1,1))
                trial[:,c==node] = choices[:,None]
                quality,new[i] = evaluate(trial)
                scores = np.minimum(scores,quality)
            for i in ids:
                for j in adjacent[i]:
                    ratio = new[i]/new.get(j,areas[j])
                    scores[(ratio>4)|(ratio<.25)] = -1
            best = scores.argmax()
            if scores[best]>scores[0] and scores[best]>.3:
                xy[node] = choices[best]
                for i in ids:
                    areas[i] = new[i][best]


def demo(parent, source, count=32, gap=.003, *, rows=8, first=.002, growth=1.3):
    """Keep OCCT and Gmsh worker state outside the Tk process."""
    import subprocess
    import sys
    root = Path(parent).resolve()
    if not str(root).isascii() or any(c.isspace() for c in str(root)):
        raise ValueError("Для OpenFOAM выберите путь латиницей без пробелов")
    code = ("import sys; sys.path.insert(0,sys.argv[1]); "
            "from aero2d.wing_flap import build; "
            "print(build(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),"
            "float(sys.argv[5]),float(sys.argv[6]),float(sys.argv[7]),sys.argv[8]))")
    result = subprocess.run([sys.executable,"-I","-X","utf8","-c",code,
                             str(Path(__file__).resolve().parents[1]),str(root),str(count),
                             str(rows),str(first),str(growth),str(gap),str(Path(source).resolve())],
                            capture_output=True,encoding="utf8",errors="replace",timeout=180)
    if result.returncode:
        raise ValueError("C-блок пары · "+result.stderr[-700:])
    return Path(result.stdout.strip().splitlines()[-1])
