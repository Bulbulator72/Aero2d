"""Regression coverage of both swept grids, including the two cap seams."""
from pathlib import Path
import os

import numpy as np
import pytest

from aero2d import wing_cblock, wing_flap, wing_foam as foam

SOURCE = Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing/wing_flap.step"


def test_single_wall_unchanged(tmp_path):
    pytest.importorskip("gmsh")
    case = wing_cblock.demo(tmp_path)
    assert not foam.paired_block(case)
    with np.load(case/"cblock.npz") as data:
        assert data["wing"]>0 and "flap" not in data
    assert "flap" not in (case/"0/U").read_text()


def test_two_walls_and_open_slot(tmp_path):
    for package in ("gmsh","vtkmodules","OCP"):
        pytest.importorskip(package)
    from aero2d.wing_view import Volume
    from vtkmodules.vtkCommonDataModel import vtkCellLocator
    case = wing_flap.demo(tmp_path,SOURCE)
    assert foam.paired_block(case)
    mesh = Volume(case/"preview.npz")
    assert mesh.swept and mesh.volumes.min()>0 and mesh.q.min()>0
    with np.load(case/"cblock.npz") as data:
        assert data["wing"]>0 and data["flap"]>0
        for name,groups in mesh.boundary.items():
            expected = data[name]+(data["flap"] if name=="wing" else 0)
            assert sum(len(f) for f,_ in groups)==expected
    loc = vtkCellLocator()
    loc.SetDataSet(mesh.grid)
    loc.BuildLocator()
    for z in (.1,1.,1.99):
        ids = {loc.FindCell(pt) for pt in np.linspace([1.,-.01,z],[1.05,-.035,z],301)[1:-1]}
        assert -1 not in ids and len(ids)>=16
        assert loc.FindCell([1.09,-.045,z])<0
    assert loc.FindCell([1.09,-.045,2.001])>=0
    if os.getenv("WING_FOAM"):
        foam.convert(case,os.environ["WING_FOAM"])
        assert set(foam.patches(case))=={"wing","flap","farfield","symmetryRoot"}


def test_reject_other_step(tmp_path):
    path = tmp_path/"wing_flap.step"
    path.write_bytes(b"not the reference STEP")
    pytest.importorskip("OCP")
    with pytest.raises(ValueError,match="wing_flap"):
        wing_flap.profiles(path)


def test_split_forces(monkeypatch,tmp_path):
    def read(case,name):
        return [dict(Time=40,Cl=.1,Cd=.01)]
    monkeypatch.setattr(foam.bridge,"read_coefficients",read)
    total = dict(Time=40,Cl=.2,Cd=.02)
    assert set(foam.components(tmp_path,total))=={"wing","flap"}
    with pytest.raises(ValueError,match="Cl"):
        foam.components(tmp_path,dict(total,Cl=.21))
