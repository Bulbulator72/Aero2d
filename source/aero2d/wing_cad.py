"""OCCT adapter. All returned BReps, lengths and sewing tolerances are SI."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid,
                                BRepBuilderAPI_Sewing, BRepBuilderAPI_Transform)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
from OCP.TColStd import TColStd_SequenceOfAsciiString as Seq
from OCP.TopAbs import (TopAbs_SOLID, TopAbs_SHELL, TopAbs_FACE, TopAbs_EDGE,
                        TopAbs_VERTEX, TopAbs_SHAPE)
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_HSequenceOfShape, TopTools_IndexedMapOfShape
from OCP.gp import gp_Trsf, gp_Pnt

MAX_SEW = 1e-4


def parts(shape, kind, avoid=TopAbs_SHAPE):
    it = TopExp_Explorer(shape, kind, avoid)
    while it.More():
        yield it.Current()
        it.Next()


def bounds(shape):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    return box.Get()


def measure(shape, volume=False):
    props = GProp_GProps()
    fn = BRepGProp.VolumeProperties_s if volume else BRepGProp.SurfaceProperties_s
    fn(shape, props, 1.e-7)
    return props.Mass()


@dataclass(frozen=True)
class Document:
    source: Path
    unit: str
    bodies: tuple


def load(path):
    path = Path(path).resolve()
    if path.suffix.lower() not in (".step", ".stp") or not path.is_file():
        raise ValueError("Выберите файл .step или .stp")
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError("OCCT не смог прочитать STEP")
    units = Seq()
    reader.FileUnits(units, Seq(), Seq())
    names = {units.Value(i+1).ToCString().lower() for i in range(units.Length())}
    if len(names) != 1 or not names <= {"millimetre", "metre", "centimetre", "inch"}:
        raise ValueError(f"Неизвестные или смешанные единицы STEP {names}")
    reader.SetSystemLengthUnit(1000.)  # one working unit = 1000 mm
    if reader.NbRootsForTransfer() < 1 or reader.TransferRoots() != reader.NbRootsForTransfer():
        raise ValueError("Нет читаемой геометрии STEP")
    shape = reader.OneShape()
    bodies = (*parts(shape, TopAbs_SOLID), *parts(shape, TopAbs_SHELL, TopAbs_SOLID))
    if not bodies or list(parts(shape, TopAbs_FACE, TopAbs_SHELL)):
        raise ValueError("Требуются тела или оболочки без отдельных свободных граней")
    return Document(path, names.pop(), bodies)


def boundaries(shape):
    edges = TopTools_IndexedMapOfShape()
    counts = {}
    for edge in parts(shape, TopAbs_EDGE):
        if not BRep_Tool.Degenerated_s(TopoDS.Edge_s(edge)):
            key = edges.Add(edge)
            counts[key] = counts.get(key, 0) + 1
    free = TopTools_HSequenceOfShape()
    vertices = TopTools_IndexedMapOfShape()
    degree = {}
    for key, n in counts.items():
        if n == 1:
            edge = edges.FindKey(key)
            free.Append(edge)
            for vertex in parts(edge, TopAbs_VERTEX):
                i = vertices.Add(vertex)
                degree[i] = degree.get(i, 0) + 1
    if any(n > 2 for n in counts.values()) or any(n != 2 for n in degree.values()):
        return free.Length(), []
    wires = TopTools_HSequenceOfShape()
    if free.Length():
        ShapeAnalysis_FreeBounds.ConnectEdgesToWires_s(free, 1e-7, True, wires)
    return free.Length(), [TopoDS.Wire_s(wires.Value(i+1)) for i in range(wires.Length())]


def solid(shape):
    if boundaries(shape)[0] or not BRepCheck_Analyzer(shape).IsValid():
        raise ValueError("Открытые кромки или недопустимая топология")
    if shape.ShapeType() == TopAbs_SHELL:
        shape = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(shape)).Solid()
    if shape.ShapeType() != TopAbs_SOLID:
        raise ValueError("Выберите одно замкнутое тело")
    body = TopoDS.Solid_s(shape)
    if not BRepLib.OrientClosedSolid_s(body) or not BRepCheck_Analyzer(body).IsValid() or not measure(body, True) > 0:
        raise ValueError("Невалидное тело или неположительный объём")
    return body


def patch(shape, index):
    loops = boundaries(shape)[1]
    if not 0 <= index < len(loops):
        raise ValueError("Нет однозначного замкнутого контура")
    wire = loops[index]
    face = BRepBuilderAPI_MakeFace(wire, True)
    if not wire.Closed() or not face.IsDone() or not BRepCheck_Analyzer(face.Face()).IsValid():
        raise ValueError("Нужен простой плоский контур")
    return face.Face()


def sew(shape, tolerance, hole=None):
    if not isfinite(tolerance) or not 1e-7 <= tolerance <= MAX_SEW:
        raise ValueError("Допуск сшивки от 0,0001 до 0,1 мм")
    if shape.ShapeType() != TopAbs_SHELL:
        raise ValueError("Сшивка работает для одной выбранной оболочки")
    op = BRepBuilderAPI_Sewing(tolerance)
    op.SetMaxTolerance(tolerance)
    op.SetLocalTolerancesMode(False)
    op.Add(shape)
    if hole is not None:
        op.Add(patch(shape, hole))
    op.Perform()
    result = op.SewedShape()
    if result.IsNull() or result.ShapeType() != TopAbs_SHELL or op.NbDeletedFaces():
        raise ValueError("Не удалось сохранить одну оболочку и все грани")
    if not boundaries(result)[0]:
        return solid(result)
    return result


def export(shape, path, source):
    path = Path(path)
    if path.suffix.lower() not in (".step", ".stp") or path.exists() or path.resolve() == Path(source).resolve():
        raise ValueError("Задайте новое имя STEP для копии")
    tr = gp_Trsf()
    tr.SetScale(gp_Pnt(), 1000.)  # STEP writer takes millimetres
    writer = STEPControl_Writer()
    if (writer.Transfer(BRepBuilderAPI_Transform(shape, tr, True).Shape(), STEPControl_AsIs) != IFSelect_RetDone
            or writer.Write(str(path)) != IFSelect_RetDone):
        raise ValueError("Ошибка экспорта STEP")


def write_brep(shape, path):
    from OCP.BRepTools import BRepTools
    if not BRepTools.Write_s(solid(shape), str(path)):
        raise ValueError("Не удалось записать BREP")


def preview(shape, index):
    """Sample the exact planar face in its own local XY coordinates for Tk."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.gp import gp_Vec
    from OCP.TopAbs import TopAbs_REVERSED, TopAbs_WIRE
    face = patch(shape, index)
    plane = BRepAdaptor_Surface(face).Plane()
    axes = [gp_Vec(axis.Direction()) for axis in (plane.XAxis(), plane.YAxis())]
    edges = BRepTools_WireExplorer(TopoDS.Wire_s(next(parts(face, TopAbs_WIRE))))
    points = []
    while edges.More():
        edge = edges.Current()
        curve = BRepAdaptor_Curve(edge)
        a,b = curve.FirstParameter(), curve.LastParameter()
        if edge.Orientation() == TopAbs_REVERSED:
            a,b = b,a
        for i in range(64):
            v = gp_Vec(plane.Location(), curve.Value(a+(b-a)*i/64))
            points.append(tuple(v.Dot(axis) for axis in axes))
        edges.Next()
    return points, measure(face), bounds(face)


def diagnose(shape):
    count, loops = boundaries(shape)
    box = bounds(shape)
    size = " × ".join(f"{box[i+3]-box[i]:.6g}" for i in range(3))
    try:
        solid(shape)
        status = "Замкнутое тело. Допуск к сетке есть."
        ready = True
    except ValueError as exc:
        status = str(exc)
        ready = False
    return (f"X × Y × Z = {size} м · открытых кромок {count} · контуров {len(loops)}\n{status}",
            len(loops), ready)


def surface(shape):
    """Tessellate a private copy for viewing, including the actual face locations."""
    import numpy as np
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopAbs import TopAbs_REVERSED

    copy = BRepBuilderAPI_Copy(shape).Shape()
    box = np.array(bounds(copy)).reshape(2, 3)
    mesh = BRepMesh_IncrementalMesh(copy, max(np.ptp(box, axis=0)) * .0004, False, .13)
    if not mesh.IsDone():
        raise ValueError("OCCT не смог построить поверхность для просмотра")
    faces = []
    for f in parts(copy, TopAbs_FACE):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(TopoDS.Face_s(f), loc)
        if tri is None:
            raise ValueError("Не удалось отобразить одну из граней STEP")
        tr = loc.Transformation()
        points = np.array([tri.Node(i+1).Transformed(tr).Coord() for i in range(tri.NbNodes())])
        ids = np.array([tri.Triangle(i+1).Get() for i in range(tri.NbTriangles())]) - 1
        faces.append(points[ids[:, ::-1] if f.Orientation() == TopAbs_REVERSED else ids])
    return np.concatenate(faces)


def straight_section(shape):
    """Compatibility entry point for the constant-section generator."""
    result = planform_section(shape)
    if result[4:] != (1.,0.):
        raise ValueError("Требуется прямое крыло постоянного сечения")
    return result[:4]


def planform_section(shape):
    """Verify a ruled loft of similar profiles. SI coordinates, rotation in radians."""
    import numpy as np
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_WIRE, TopAbs_REVERSED
    from OCP.gp import gp_Vec
    body = solid(shape)
    x,y,z,X,Y,Z = bounds(body)
    chord = X-x
    tol = max(1.e-7,chord*1.e-6)
    if chord<=tol or abs(z)>tol or Z<=tol:
        raise ValueError("Нужен корень на Z = 0 и размах вдоль +Z")
    roots = [f for f in parts(body,TopAbs_FACE) if abs(bounds(f)[5])<=tol]
    wires = list(parts(roots[0],TopAbs_WIRE)) if len(roots)==1 else []
    if len(wires)!=1:
        raise ValueError("Нужна одна корневая грань без отверстий")
    tips = [f for f in parts(body,TopAbs_FACE) if abs(bounds(f)[2]-Z)<=2*tol]
    if len(tips)!=1 or len(list(parts(tips[0],TopAbs_WIRE)))!=1:
        raise ValueError("Нужна плоская законцовка без отверстий")
    x,y,_,X,Y,_ = bounds(roots[0])
    tx,ty,_,tX,tY,_ = bounds(tips[0])
    chord = X-x
    if chord<=tol or tX-tx<=tol:
        raise ValueError("Не удалось определить хорды")
    def frame(face):
        # The difference of principal directions also works for cambered sections.
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face,props,1.e-10)
        m = props.MatrixOfInertia()
        theta = .5*np.arctan2(-2*m.Value(1,2),m.Value(2,2)-m.Value(1,1))
        return props.Mass(),np.array(props.CentreOfMass().Coord()),theta

    area0,c0,a0 = frame(roots[0])
    area1,c1,a1 = frame(tips[0])
    angle = (a1-a0+np.pi/2)%np.pi-np.pi/2
    if abs(angle)<1.e-9:
        angle = 0.
    ratio = np.sqrt(area1/area0)
    cs,sn = np.cos(angle),np.sin(angle)
    rot = np.array([[cs,-sn],[sn,cs]])
    delta = c1[:2]-ratio*(rot@c0[:2])
    if not angle and np.linalg.norm(delta)<tol and abs(ratio-1)*chord<tol:
        ratio = 1.
        delta[:] = 0.
        swept = BRepPrimAPI_MakePrism(roots[0],gp_Vec(0,0,Z)).Shape()
    else:
        from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
        from OCP.gp import gp_Ax1, gp_Dir
        wire = TopoDS.Wire_s(wires[0])
        tr = gp_Trsf()
        tr.SetRotation(gp_Ax1(gp_Pnt(0,0,0),gp_Dir(0,0,1)),float(angle))
        tr.SetScaleFactor(float(ratio))
        tr.SetTranslationPart(gp_Vec(*delta,c1[2]-c0[2]))
        end = TopoDS.Wire_s(BRepBuilderAPI_Transform(wire,tr,True).Shape())
        loft = BRepOffsetAPI_ThruSections(True,True)
        loft.AddWire(wire)
        loft.AddWire(end)
        loft.Build()
        if not loft.IsDone():
            raise ValueError("Не удалось проверить трапециевидное крыло")
        swept = loft.Shape()
    overlap = BRepAlgoAPI_Common(body,swept)
    v = measure(body,True)
    if (not overlap.IsDone() or abs(abs(measure(swept,True))-v)>1.e-6*v
            or abs(abs(measure(overlap.Shape(),True))-v)>1.e-6*v):
        raise ValueError("Требуются подобные профили с прямыми образующими между корнем и законцовкой")
    walk = BRepTools_WireExplorer(TopoDS.Wire_s(wires[0]))
    pts = []
    while walk.More():
        edge = walk.Current()
        curve = BRepAdaptor_Curve(edge)
        lo,hi = curve.FirstParameter(),curve.LastParameter()
        if edge.Orientation()==TopAbs_REVERSED:
            lo,hi = hi,lo
        for t in np.linspace(lo,hi,1024,endpoint=False):
            point = curve.Value(t)
            pts.append((point.X(),point.Y()))
        walk.Next()
    xy = np.array(pts)
    # Split the contour into two single-valued surfaces at the nose and TE.
    xy = np.roll(xy,-xy[:,0].argmin(),axis=0)
    xy = (xy-[x,0])/chord
    sides = []
    for side in (xy,np.vstack((xy[0],xy[:0:-1]))):
        end = np.flatnonzero(side[:,0]>=1-1.e-6)
        if not len(end):
            raise ValueError("Не найдена задняя кромка")
        side = side[:end[0]+1]
        if (np.diff(side[:,0]) < -1.e-6).any():
            raise ValueError("Нужен профиль без поднутрений с хордой вдоль X")
        sides.append(side)
    if sum(map(len,sides))<len(xy)+2:
        base = xy[len(sides[0])-1:len(xy)-len(sides[1])+2]
        if np.any(base[:,0]<1-1.e-6):
            raise ValueError("Требуется плоский торец задней кромки")
    u = .5*(1-np.cos(np.linspace(0,np.pi,60)))
    a,b = [np.interp(u,*s.T) for s in sides]
    if a[30]<b[30]:
        a,b = b,a
    if np.any(a[1:-1]<=b[1:-1]) or a[-1]<b[-1]-1.e-6:
        raise ValueError("Пересечение сторон профиля")
    # Do not silently flatten a flange, a vertical leading face or a notch.
    area = np.sum(np.diff(u)*(a[1:]+a[:-1]-b[1:]-b[:-1])*.5)
    if abs(area*chord**2 - measure(roots[0])) > .005*measure(roots[0]):
        raise ValueError("Сечение недостаточно точно передаёт площадь профиля. Выберите Gmsh.")
    center = (a[-1]+b[-1])/2
    contour = np.column_stack((np.r_[u[::-1],u[1:]],np.r_[a[::-1],b[1:]]-center))
    origin = np.array([x,center*chord])
    shift,rise = ratio*(rot@origin)+delta-origin
    result = contour,origin,chord,Z,ratio,shift
    if angle:
        return (*result,angle,rise)
    if abs(rise)>2*tol:
        raise ValueError("Требуется крыло без поперечного V")
    return result
