"""Read the OpenFOAM cellSet against its own converted ASCII polyMesh."""
import re
import numpy as np
from . import wing_foam

SET = "underdeterminedCells"
ZONES = ("До торца","Ряды торца","За рядами")


def read_list(path):
    raw = path.read_bytes()
    start = re.search(rb"(?m)^\s*(\d+)\s*\(",raw)
    end = raw.rfind(b")")
    if not start or end<start.end() or not re.search(rb"format\s+ascii\s*;",raw[:start.start()]):
        raise ValueError(f"{path.name} · требуется список OpenFOAM ASCII")
    n = int(start[1])
    data = raw[start.end():end]
    if path.name=="faces":
        # Negative markers separate triangular and quadrilateral faces.
        data = data.replace(b"3(",b" -3 ").replace(b"4(",b" -4 ").replace(b")",b" ")
        values = np.fromstring(data,sep=" ",dtype=np.int32)
        offsets = np.flatnonzero(values<0)
        if len(offsets)!=n or not np.array_equal(-values[offsets],np.diff(np.r_[offsets,len(values)])-1):
            raise ValueError("Повреждён список граней OpenFOAM")
        return values,offsets
    if path.name=="points":
        values = np.fromstring(data.replace(b"(",b" ").replace(b")",b" "),sep=" ").reshape(-1,3)
    else:
        values = np.fromstring(data,sep=" ",dtype=np.int64)
    if len(values)!=n:
        raise ValueError(f"{path.name} · неверная длина списка")
    return values


def map_cells(poly,mesh,ids):
    """Match vertex sets, independent of both point and volume numbering."""
    from scipy.spatial import cKDTree
    n = len(mesh.cells)+len(mesh.prisms)
    if len(np.unique(ids))!=len(ids) or np.any((ids<0)|(ids>=n)):
        raise ValueError("Повтор или неверный номер в underdeterminedCells")
    points = read_list(poly/"points")
    # gmshToFoam discards unused construction nodes. Compare only connected points.
    used = np.unique(np.r_[mesh.cells.ravel(),mesh.prisms.ravel()])
    dist,index = cKDTree(mesh.points[used]).query(points)
    index = used[index]
    tol = 1.e-9*max(np.abs(mesh.points).max(),np.ptp(mesh.points,axis=0).max())
    if len(points)!=len(used) or dist.max()>tol or len(np.unique(index))!=len(points):
        raise ValueError("Узлы polyMesh не совпадают с текущей сеткой")
    faces,starts = read_list(poly/"faces")
    owner,neighbor = read_list(poly/"owner"),read_list(poly/"neighbour")
    if len(owner)!=len(starts) or len(neighbor)>len(owner):
        raise ValueError("Несогласованные списки граней polyMesh")
    selected = np.zeros(n,bool)
    selected[ids] = True
    nodes = {int(i):set() for i in ids}
    for side in (owner,neighbor):
        if np.any((side<0)|(side>=n)):
            raise ValueError("Неверный номер ячейки polyMesh")
        chosen = np.flatnonzero(selected[side])
        for k in (3,4):
            rows = chosen[faces[starts[chosen]]==-k]
            vertices = faces[starts[rows,None]+np.arange(1,k+1)]
            if np.any((vertices<0)|(vertices>=len(points))):
                raise ValueError("Неверный номер узла polyMesh")
            for label,face in zip(side[rows],index[vertices].tolist()):
                nodes[label].update(face)
    if any(len(v) not in (6,8) for v in nodes.values()):
        raise ValueError("Ожидались только призмы и гексаэдры")
    result = np.zeros(n,bool)
    for offset,block in ((0,mesh.cells),(len(mesh.cells),mesh.prisms)):
        vertices = np.array([sorted(v) for v in nodes.values() if len(v)==block.shape[1]])
        if not len(vertices):
            continue
        centers = mesh.points[vertices].mean(1)
        _,matched = cKDTree(mesh.centers[offset:offset+len(block)]).query(centers)
        if not np.array_equal(np.sort(block[matched],axis=1),vertices):
            raise ValueError("Вершины ячеек OpenFOAM и предпросмотра не совпадают")
        result[offset+matched] = True
    if result.sum()!=len(ids):
        raise ValueError("Не удалось однозначно сопоставить все ячейки OpenFOAM")
    return result


def summarize(mesh,mask,cap_end):
    zones = np.searchsorted([mesh.span,cap_end],mesh.centers[:,2])
    kinds = np.arange(len(mask))>=len(mesh.cells)
    keys = 2*zones+kinds
    return tuple(np.bincount(k,minlength=6).reshape(3,2) for k in (keys[mask],keys))


def load(case,mesh,profile,report):
    poly = case/"constant/polyMesh"
    path = poly/"sets"/SET
    logs = [f for f in (case/"log.checkMesh.full",case/"log.checkMesh.cellSet") if f.is_file()]
    log = max(logs,key=lambda f:f.stat().st_mtime_ns,default=None)
    if not (poly/"owner").is_file():
        raise ValueError("Нет polyMesh. Сначала выполните преобразование и проверку OpenFOAM.")
    if not path.is_file() or log is None:
        report("Нет набора или полного журнала. Запущен checkMesh -allGeometry -writeSets vtk")
        text = wing_foam.invoke(case,"checkMesh",profile,("-allGeometry","-writeSets","vtk"))
    else:
        text = log.read_text(errors="replace")
    if not path.is_file():
        raise ValueError("checkMesh не записал underdeterminedCells. Карта недоступна, см. журнал checkMesh.")
    match = re.search(r"\bcells:\s+(\d+)",text)
    if (not match or int(match[1])!=len(mesh.centers) or "Cell determinant" not in text
            or not re.search(r"OPENFOAM=2312\b|Version:\s+2312\b",text)):
        raise ValueError("Нет согласованного отчёта checkMesh v2312 для текущей сетки")
    if path.stat().st_mtime_ns < max((poly/name).stat().st_mtime_ns for name in ("owner","neighbour","faces","points")):
        raise ValueError("Набор старше polyMesh. Повторите проверку сетки.")
    ids = read_list(path)
    if not len(ids) or len(ids)!=wing_foam.small_determinants(text):
        raise ValueError("Размер underdeterminedCells не совпадает с отчётом checkMesh или набор пуст")
    mask = map_cells(poly,mesh,ids)
    with np.load(case/"cblock.npz") as data:
        z = data["z"]
        tip, = np.flatnonzero(z==mesh.span)
        cap_end = z[tip+int(data["rows"])]
    marked,total = summarize(mesh,mask,cap_end)
    return mask,marked,total
