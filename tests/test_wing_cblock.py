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
    cap = mesh.prisms[np.all(mesh.points[mesh.prisms[:,:3],2]==2.,axis=1)]
    assert len(cap)>0
    np.testing.assert_allclose(mesh.points[cap[:,3:],2],2.002)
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


@pytest.mark.parametrize("count",range(12,41))
def test_tip_spacing(count):
    z = cb.planes(2,4,count)
    dz = np.diff(z)
    assert z[count]==2 and z[-1]==6
    assert (dz>0).all()
    np.testing.assert_allclose(dz[count:count+8],.002*1.3**np.arange(8))
    assert np.max(dz[1:]/dz[:-1])<1.501
    assert np.max(dz[:count-1]/dz[1:count])<1.501


@pytest.mark.parametrize("count",[0,11,41,20.5])
def test_bad_count(count):
    with pytest.raises(ValueError):
        cb.planes(2,4,count)


def test_blunt_step(tmp_path):
    pytest.importorskip("OCP")
    pytest.importorskip("gmsh")
    pytest.importorskip("vtkmodules")
    from aero2d import wing_cad as cad
    from aero2d.wing_view import Volume
    from pathlib import Path
    path = Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing/wing_mm.step"
    geo = cad.straight_section(cad.load(path).bodies[0])
    case = cb.generate(tmp_path,geometry=geo)
    mesh = Volume(case/"preview.npz")
    edge = mesh.wall[abs(mesh.wall[:,:,0]-1)<1.e-6]
    np.testing.assert_allclose([edge[:,1].min(),edge[:,1].max()],[-.01,.01],atol=1.e-6)
    x,y,z = mesh.centers[:len(mesh.cells)].T
    assert ((x>1.01)&(x<1.05)&(abs(y)<.008)&(z<2)).any()
    if os.getenv("WING_FOAM"):
        fo.convert(case,os.environ["WING_FOAM"])
