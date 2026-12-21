"""Read-only post-processing of single-region Aero2D simpleFoam half-wing cases."""
from pathlib import Path
import math
import re

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy, numpy_to_vtk
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCompositeDataSet, vtkPolyData, vtkDataObject
from vtkmodules.vtkFiltersFlowPaths import vtkStreamTracer
from vtkmodules.vtkIOGeometry import vtkOpenFOAMReader

from . import wing_foam as foam
from .wing_refine import stations
from .wing_view import cut_plane


def get_block(group,name):
    for i in range(group.GetNumberOfBlocks()):
        if group.GetMetaData(i).Get(vtkCompositeDataSet.NAME()) == name:
            obj = group.GetBlock(i)
            if obj is not None:
                return obj
    raise ValueError(f"В кейсе нет блока {name}")


def field(obj,key,n=1,points=False):
    data = obj.GetPointData() if points else obj.GetCellData()
    count = obj.GetNumberOfPoints() if points else obj.GetNumberOfCells()
    arr = data.GetArray(key)
    if not count or arr is None or arr.GetNumberOfComponents()!=n or arr.GetNumberOfTuples()!=count:
        raise ValueError(f"Неполное поле {key}")
    values = vtk_to_numpy(arr)
    if not np.isfinite(values).all():
        raise ValueError(f"Недопустимые значения поля {key}")
    return values


def last_step(case, at=None):
    steps = []
    for path in case.iterdir():
        try:
            t = float(path.name)
        except ValueError:
            continue
        if path.is_dir() and math.isfinite(t) and t>0 and (at is None or t==at):
            steps.append((t,path))
    if not steps:
        raise ValueError("Нет записанного решения. Дождитесь записи полей U и p.")
    step,folder = max(steps)
    for name,dims in (("U","0 1 -1 0 0 0 0"),("p","0 2 -2 0 0 0 0")):
        path = folder/name
        if not path.is_file():
            raise ValueError(f"Нет поля {path}")
        with path.open("rb") as f:
            header = f.read(4096).decode("ascii",errors="replace")
        m = re.search(r'dimensions\s*\[([^]]+)\]',header)
        if not m or m[1].split()!=dims.split():
            raise ValueError(f"Проверьте размерность {name}. Требуется несжимаемый simpleFoam.")
    return step,folder


class Results:
    def __init__(self,path,at=None):
        path = Path(path).resolve()
        if path.suffix.lower()!=".foam" or not path.is_file():
            raise ValueError("Выберите wing.foam в папке расчёта")
        self.name = path.parent.name
        self.step,folder = last_step(path.parent,at)
        counts = foam.patches(path.parent)
        reader = vtkOpenFOAMReader()
        errors = []
        reader.AddObserver("ErrorEvent",lambda *_:errors.append(True))
        reader.SetFileName(str(path))
        reader.UpdateInformation()
        reader.EnableAllPatchArrays()
        reader.DisableAllCellArrays()
        has_y = (folder/"yPlus").is_file()
        for key in ["p","U"]+(["yPlus"] if has_y else []):
            reader.SetCellArrayStatus(key,1)
        reader.UpdateTimeStep(self.step)
        if errors:
            raise ValueError("VTK не смог прочитать поля или сетку OpenFOAM")
        output = reader.GetOutput()
        stamp = output.GetInformation().Get(vtkDataObject.DATA_TIME_STEP())
        if not math.isclose(stamp,self.step,rel_tol=1.e-6):
            raise ValueError(f"Вместо шага {self.step:g} прочитан шаг {stamp:g}")
        self.grid = get_block(output,"internalMesh")
        wing = get_block(get_block(output,"boundary"),"wing")
        if wing.GetNumberOfCells()!=counts["wing"]:
            raise ValueError("Не совпадает число граней крыла")
        self.components = None
        if "flap" in counts:
            from vtkmodules.vtkFiltersCore import vtkAppendPolyData
            flap = get_block(get_block(output,"boundary"),"flap")
            if flap.GetNumberOfCells()!=counts["flap"]:
                raise ValueError("Не совпадает число граней закрылка")
            both = vtkAppendPolyData()
            both.AddInputData(wing)
            both.AddInputData(flap)
            both.Update()
            wing = both.GetOutput()
            if at is None:
                total = foam.bridge.read_coefficients(path.parent)[-1]
                if total["Time"]==self.step:
                    self.components = foam.components(path.parent,total)
        if not np.all(np.diff(vtk_to_numpy(wing.GetPolys().GetOffsetsArray()))==3):
            from vtkmodules.vtkFiltersCore import vtkTriangleFilter
            triangles = vtkTriangleFilter()
            triangles.SetInputData(wing)
            triangles.Update()
            wing = triangles.GetOutput()
        poly = wing.GetPolys()
        if not np.all(np.diff(vtk_to_numpy(poly.GetOffsetsArray()))==3):
            raise ValueError("Поддерживается треугольная поверхность полукрыла Aero2D")
        ids = vtk_to_numpy(poly.GetConnectivityArray()).reshape(-1,3)
        self.wall = vtk_to_numpy(wing.GetPoints().GetData())[ids].astype(float)
        self.span = float(self.wall[:,:,2].max())
        self.points = vtk_to_numpy(self.grid.GetPoints().GetData())
        self.pressure = field(wing,"p").copy()
        self.yplus = field(wing,"yPlus").copy() if has_y else None
        field(self.grid,"p")
        self.speed = np.linalg.norm(field(self.grid,"U",3),axis=1)
        speeds = numpy_to_vtk(self.speed,deep=True)
        speeds.SetName("speed")
        self.grid.GetCellData().AddArray(speeds)
        field(self.grid,"U",3,points=True)
        self.grid.GetPointData().SetActiveVectors("U")
        self.lines,self.line_speed,self.arrows = streamlines(self.grid,self.wall) if at is None else ([],[],[])

    def section(self,z):
        return cut_plane(self.grid,z,"speed")


def streamlines(grid,wall):
    """Integrate steady 3-component velocity from a rake ahead of the leading edge."""
    rows = stations(wall)
    c = np.ptp(wall[:,:,0])
    pts = vtkPoints()
    for i in (5,17,29,41,53,63):
        z,x,y,te,_ = rows[i]
        chord = max(te-x,.1*c)
        for offset in np.linspace(-.18,.18,7):
            pts.InsertNextPoint(x-.32*chord,y+offset*chord,z)
    src = vtkPolyData()
    src.SetPoints(pts)
    tracer = vtkStreamTracer()
    tracer.SetInputData(grid)
    tracer.SetSourceData(src)
    tracer.SetIntegrationDirectionToForward()
    tracer.SetIntegratorTypeToRungeKutta4()
    tracer.SetIntegrationStepUnit(tracer.LENGTH_UNIT)
    tracer.SetInitialIntegrationStep(.01*c)
    tracer.SetMaximumPropagation(2.35*c)
    tracer.SetMaximumNumberOfSteps(400)
    tracer.SetComputeVorticity(False)
    tracer.Update()
    out = tracer.GetOutput()
    if not out.GetNumberOfLines():
        return np.empty((0,2,3)),np.empty(0),np.empty(0,bool)
    lines = out.GetLines()
    ids = vtk_to_numpy(lines.GetConnectivityArray())
    starts = vtk_to_numpy(lines.GetOffsetsArray())
    # No connections between separate trajectories.
    keep = np.ones(len(ids),bool)
    keep[starts[1:]-1] = False
    pairs = ids[np.flatnonzero(keep)[:,None]+np.arange(2)]
    xyz = vtk_to_numpy(out.GetPoints().GetData())[pairs]
    speed = np.linalg.norm(field(out,"U",3,points=True),axis=1)
    # Direction arrows at 3/4 of each path, never across a trajectory break.
    count = np.diff(starts)-1
    arrows = np.zeros(len(xyz),bool)
    idx = np.cumsum(count)-count+3*count//4
    arrows[idx[count>=8]] = True
    return xyz,speed[pairs].mean(axis=1),arrows
