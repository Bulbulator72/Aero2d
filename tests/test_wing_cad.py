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


def test_tip_preview_and_gate(tmp_path):
    from aero2d import wing_foam
    source = ROOT/"wing_open.step"
    data = source.read_bytes()
    s, = cad.load(source).bodies
    assert cad.boundaries(s)[0] == 2
    with pytest.raises(ValueError):
        wing_foam.build(s,tmp_path)
    assert not list(tmp_path.iterdir())
    points,area,box = cad.preview(s,0)
    assert points and .08 < area < .1 and abs(box[2]-2)<1e-5
    with pytest.raises(ValueError):
        cad.patch(s,1)
    fixed = cad.sew(s,1.e-5,0)
    out = tmp_path/"restored.step"
    cad.export(fixed,out,source)
    body, = cad.load(out).bodies
    np.testing.assert_allclose(cad.bounds(cad.solid(body)),cad.bounds(s),atol=2.e-6)
    assert source.read_bytes() == data


def test_nonplanar_loop():
    builder = BRep_Builder()
    shape = TopoDS_Shell()
    builder.MakeShell(shape)
    box = BRepPrimAPI_MakeBox(1.,1.,1.).Shape()
    for face in cad.parts(box,cad.TopAbs_FACE):
        x,y,z,*_ = cad.bounds(face)
        if x < .5 and z < .5:
            builder.Add(shape,face)
    assert len(cad.boundaries(shape)[1]) == 1
    with pytest.raises(ValueError):
        cad.patch(shape,0)


def test_invalid_step(tmp_path):
    p = tmp_path/"bad.stp"
    p.write_text("invalid")
    with pytest.raises(ValueError):
        cad.load(p)


def test_straight_section_units_and_placement():
    sections = [cad.straight_section(cad.load(ROOT/f"wing_{u}.step").bodies[0]) for u in ("mm","m")]
    for a,b in zip(*sections):
        np.testing.assert_allclose(a,b,atol=2.e-6)
    body = cad.load(ROOT/"wing_mm.step").bodies[0]
    tr = gp_Trsf()
    tr.SetTranslation(gp_Vec(1.3,-.4,0))
    shifted = cad.BRepBuilderAPI_Transform(body,tr,True).Shape()
    p,offset,c,span = cad.straight_section(shifted)
    np.testing.assert_allclose(offset,[1.3,-.4],atol=2.e-6)
    np.testing.assert_allclose([c,span,p[0,1]-p[-1,1]],[1,2,.02],atol=2.e-6)


def test_reject_taper_and_open_wing():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
    with pytest.raises(ValueError):
        cad.straight_section(BRepPrimAPI_MakeCone(1.,.5,2.).Shape())
    with pytest.raises(ValueError):
        cad.straight_section(cad.load(ROOT/"wing_open.step").bodies[0])


def test_reject_bent_middle_despite_matching_end_profiles():
    from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
    from OCP.TopAbs import TopAbs_WIRE
    wing = cad.load(ROOT/"wing_mm.step").bodies[0]
    root = next(f for f in cad.parts(wing,cad.TopAbs_FACE) if cad.bounds(f)[5]<1.e-6)
    wire = next(cad.parts(root,TopAbs_WIRE))
    loft = BRepOffsetAPI_ThruSections(True,True)
    for dx,z in [(0.,0.),(.45,1.),(.55,2.)]:
        tr = gp_Trsf()
        tr.SetTranslation(gp_Vec(dx,0.,z))
        loft.AddWire(cad.TopoDS.Wire_s(cad.BRepBuilderAPI_Transform(wire,tr,True).Shape()))
    loft.Build()
    with pytest.raises(ValueError):
        cad.planform_section(loft.Shape())
