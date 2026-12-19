"""Read the actual OpenFOAM time directory with the VTK reader used by ParaView."""
import sys
import numpy as np
from vtkmodules.vtkIOGeometry import vtkOpenFOAMReader
from vtkmodules.util.numpy_support import vtk_to_numpy

reader = vtkOpenFOAMReader()
reader.SetFileName(sys.argv[1])
reader.UpdateInformation()
reader.EnableAllCellArrays()
reader.UpdateTimeStep(40.)
grid = reader.GetOutput().GetBlock(0)
assert grid.GetNumberOfCells() > 0
for field in ("U","p"):
    a = vtk_to_numpy(grid.GetCellData().GetArray(field))
    assert len(a) == grid.GetNumberOfCells() and np.isfinite(a).all() and np.ptp(a)>0
    print(field,a.shape,a.min(),a.max())
