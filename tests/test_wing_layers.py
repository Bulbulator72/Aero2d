"""Prism columns, fixed wing skin, root symmetry and OpenFOAM gates."""
import os
from pathlib import Path

import numpy as np
import pytest

from aero2d import wing_foam as fo
from aero2d.wing_layers import levels, oriented_wall


@pytest.mark.parametrize("args", [(-1,1,1), (2.5,1,1), (81,1,1), (8,0,1.1),
                                  (8,np.inf,1), (2,1,.95), (2,1,1.51), (2,1,np.nan)])
def test_bad_layer_settings(args):
    with pytest.raises(ValueError):
        levels(*args)


def test_heights():
    assert not levels(0,0,0).size
    np.testing.assert_allclose(levels(3,.001,1), [.001,.002,.003])
    np.testing.assert_allclose(levels(3,.001,1.2), [.001,.0022,.00364])


def test_normals_depend_on_air_side():
    p = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1.]])
    wall = np.array([[0,1,2]])
    for i in [3,4]:
        tri, = oriented_wall(p,np.array([[0,1,2,i]]),wall)
        a,b,c = p[tri]
        assert np.cross(b-a,c-a)@(p[i]-a) > 0
    with pytest.raises(ValueError):
        oriented_wall(p,np.array([[0,1,2,3],[0,1,2,4]]),wall)


def test_full_checks():
    base = "Face interpolation weight : minimum: 0.06 average: 0.4\n"
    warning = "***Cells with small determinant (< 0.001) found, number of cells: 22\n"
    fo.validate_layers(base+"Mesh OK.")
    fo.validate_layers(base+warning+"Failed 1 mesh checks.")
    with pytest.raises(ValueError,match="вес интерполяции"):
        fo.validate_layers(base.replace("0.06","0.015")+warning+"Failed 2 mesh checks.")
    for extra in ("", "Failed 1 mesh checks.", warning+"Failed 2 mesh checks."):
        with pytest.raises(ValueError):
            fo.validate_layers(base+extra)


def test_count_mismatch_prevents_solve(tmp_path,monkeypatch):
    log = "cells: 11\ntetrahedra: 4\nprisms: 7\nNumber of regions: 1\nMin volume = 0.1.\nMesh OK."
    assert fo.validate(log) == (4,7)
    with pytest.raises(ValueError):
        fo.validate(log.replace("prisms: 7","prisms: 6"))
    np.savez(tmp_path/"preview.npz", cells=np.zeros((4,4)),wall=[[0,1,2]],heights=[.001])
    monkeypatch.setattr(fo,"patches",lambda _: {"wing":1})
    calls = []
    def invoke(case,app,profile):
        calls.append(app)
        return log
    monkeypatch.setattr(fo,"invoke",invoke)
    with pytest.raises(ValueError,match="Число ячеек"):
        fo.solve(tmp_path)
    assert calls == ["checkMesh"]


def test_halfwing(tmp_path):
    pytest.importorskip("OCP")
    pytest.importorskip("gmsh")
    pytest.importorskip("vtkmodules")
    from aero2d import wing_cad as cad
    from aero2d.wing_view import Volume
    src = Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing/wing_mm.step"
    wing, = cad.load(src).bodies
    base = Volume(fo.generate(wing,tmp_path)/"preview.npz")
    assert not len(base.prisms)
    case = fo.generate(wing,tmp_path,layers=10)
    mixed = Volume(case/"preview.npz")
    assert len(mixed.prisms) == 10*len(base.wall)
    assert len(mixed.cells) == len(base.cells)
    assert mixed.q.min()>0 and mixed.volumes.min()>0
    assert np.median(mixed.first) == pytest.approx(.0008,rel=.01)
    assert mixed.volumes.sum() == pytest.approx(base.volumes.sum(),rel=1.e-7)
    # Node coordinates and area of every triangle are preserved up to ordering.
    np.testing.assert_allclose(np.sort(mixed.wall,axis=1),np.sort(base.wall,axis=1),atol=1.e-12)
    columns = mixed.prisms.reshape(10,-1,6)
    np.testing.assert_array_equal(columns[:-1,:,3:],columns[1:,:,:3])
    xyz = mixed.points[columns]
    delta = xyz[:,:,3:]-xyz[:,:,:3]
    np.testing.assert_allclose(delta[1:],1.2*delta[:-1],atol=1.e-13)
    root = np.abs(xyz[0,:,:3,2])<1.e-10
    assert root.any()
    np.testing.assert_allclose(xyz[:,:,3:,2][:,root],0,atol=1.e-10)
    assert mixed.layer_focus(1.) is not None
    assert mixed.layer_focus(3.) is None
    assert mixed.worst_prism
    assert min(q.min() for _,q in mixed.section(mixed.worst[2]) if q.size) == mixed.q.min()
    if os.getenv("WING_FOAM"):
        fo.convert(case,os.environ["WING_FOAM"])
        assert fo.patches(case)["wing"] == len(mixed.wall)
        assert "Mesh OK." in (case/"log.checkMesh").read_text()
        assert (case/"log.checkMesh.full").exists()


def test_yplus_uses_wing_only():
    other = "patch other y+ : min = 5, max = 9, average = 6\n"
    assert "1.2–25" in fo.wall_yplus(other+"patch wing y+ : min = 1.2, max = 25, average = 12")
    for line in (other,"patch wing y+ : min = nan, max = 25, average = 12"):
        with pytest.raises(ValueError):
            fo.wall_yplus(line)
