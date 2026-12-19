"""The swept grid is a finite wing, with air continuing past the tip."""
import os
import numpy as np
import pytest
from aero2d import wing_cblock as cb, wing_foam as fo


def test_sweep_planes():
    z = cb.planes(2,4,12)
    assert z[0]==0 and z[12]==2 and z[-1]==6
    assert (np.diff(z)>0).all()


def test_grid(tmp_path):
    pytest.importorskip("gmsh")
    pytest.importorskip("vtkmodules")
    from aero2d.wing_view import Volume
    case = cb.generate(tmp_path)
    mesh = Volume(case/"preview.npz")
    assert mesh.swept and (mesh.q>0).all()
    assert np.isclose(mesh.span,2)
    assert mesh.wall[:,:,2].min()==0
    assert all((f[:,:,2]==0).all() for f,_ in mesh.boundary["symmetryRoot"])
    assert len(mesh.section(1.)) and len(mesh.section(3.))
    with np.load(case/"cblock.npz") as sizes:
        for name,groups in mesh.boundary.items():
            assert sum(len(f) for f,_ in groups)==sizes[name]
    # The first wake column connects upper and lower rows. No wall in the wake.
    assert mesh.wall[:,:,0].max()<=1.000001
    x,y,z = mesh.centers[:len(mesh.cells)].T
    for side in (-1,1):
        assert ((x>1.05)&(x<1.5)&(z<2)&(side*y>0)).any()
    if os.getenv("WING_FOAM"):
        fo.convert(case,os.environ["WING_FOAM"])
