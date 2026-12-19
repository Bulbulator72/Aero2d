from pathlib import Path
import numpy as np
import pytest

pytest.importorskip("OCP")
from OCP.BRep import BRep_Builder
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.TopoDS import TopoDS_Shell
from OCP.gp import gp_Vec, gp_Trsf
from aero2d import wing_cad as cad

ROOT = Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing"


def shell(gap=None):
    builder = BRep_Builder()
    shape = TopoDS_Shell()
    builder.MakeShell(shape)
    faces = list(cad.parts(BRepPrimAPI_MakeBox(1.,1.,1.).Shape(), cad.TopAbs_FACE))
    for f in faces[:-1]:
        builder.Add(shape, f)
    if gap is not None:
        tr = gp_Trsf()
        tr.SetTranslation(gp_Vec(0,0,gap))
        builder.Add(shape, cad.BRepBuilderAPI_Transform(faces[-1], tr, True).Shape())
    return shape


def test_units(tmp_path):
    for unit in ("m", "mm"):
        doc = cad.load(ROOT/f"wing_{unit}.step")
        body, = doc.bodies
        np.testing.assert_allclose(cad.bounds(cad.solid(body)), [0,-.0609465,0,1,.0609465,2], atol=2e-6)
        with pytest.raises(ValueError):
            cad.export(body, doc.source, doc.source)


def test_hole(tmp_path):
    s = shell()
    assert cad.boundaries(s)[0] == 4
    with pytest.raises(ValueError):
        cad.solid(s)
    assert cad.measure(cad.patch(s,0)) == pytest.approx(1.)
    assert cad.boundaries(cad.sew(s,1e-5))[0] == 4
    fixed = cad.sew(s,1e-5,0)
    out = tmp_path/"copy.stp"
    cad.export(fixed, out, "original.step")
    body, = cad.load(out).bodies
    np.testing.assert_allclose(cad.bounds(cad.solid(body)), cad.bounds(s), atol=1e-6)


def test_sewing():
    assert not cad.boundaries(cad.sew(shell(2e-6), 1e-5))[0]
    with pytest.raises(ValueError):
        cad.sew(shell(.001), 1e-5)
    with pytest.raises(ValueError):
        cad.sew(shell(), .01)


def test_separate_bodies(tmp_path):
    from OCP.TopoDS import TopoDS_Compound
    from OCP.gp import gp_Pnt
    builder = BRep_Builder()
    shape = TopoDS_Compound()
    builder.MakeCompound(shape)
    for x in (0., 1.000005):
        builder.Add(shape, BRepPrimAPI_MakeBox(gp_Pnt(x,0,0), 1.,1.,1.).Shape())
    path = tmp_path/"pair.step"
    cad.export(shape, path, "src.step")
    a,b = cad.load(path).bodies
    assert cad.bounds(b)[0]-cad.bounds(a)[3] == pytest.approx(5e-6, abs=3e-7)
    with pytest.raises(ValueError):
        cad.sew(a, 1e-5)


def test_open_file(tmp_path):
    path = tmp_path/"open.step"
    cad.export(shell(), path, "src.step")
    body, = cad.load(path).bodies
    assert cad.boundaries(body)[0] == 4
    cad.solid(cad.sew(body, 1e-5, 0))
