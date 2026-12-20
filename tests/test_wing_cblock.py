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


def test_swept_tip_and_fixed_cylinder(tmp_path):
    pytest.importorskip("OCP")
    pytest.importorskip("gmsh")
    pytest.importorskip("vtkmodules")
    from aero2d import wing_cad as cad
    from aero2d.wing_view import Volume
    from pathlib import Path
    step = Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing/wing_swept.step"
    geo = cad.planform_section(cad.load(step).bodies[0])
    _,origin,c,span,ratio,shift = geo
    np.testing.assert_allclose([c,span,ratio,shift],[1.,2.,.7,.55],atol=1.e-6)
    np.testing.assert_allclose(cb.reference_lengths(c,span,ratio),[.8588235294,1.7],atol=1.e-6)
    case = cb.generate(tmp_path,geometry=geo)
    mesh = Volume(case/"preview.npz")
    assert mesh.swept and (mesh.q>0).all()
    for fraction in (0.,.5,1.):
        xy = mesh.wall_cut(span*fraction) if fraction<1 else mesh.wall[mesh.wall[:,:,2]==mesh.span][:,:2]
        np.testing.assert_allclose([xy[:,0].min(),xy[:,0].max()],
                                   [.55*fraction,1+.25*fraction],atol=2.e-6)
    for faces,_ in mesh.boundary["farfield"]:
        side = faces[faces[:,:,2]<span+3.99]
        if len(side):
            np.testing.assert_allclose(np.linalg.norm(side[:,:2]-origin-[c/2,0],axis=1),5*c,atol=1.e-6)
    if os.getenv("WING_FOAM"):
        fo.convert(case,os.environ["WING_FOAM"])


@pytest.mark.parametrize("ratio,offset",[(1.,.4),(.7,0.),(.85,-.2)])
def test_planform_mapping(ratio,offset):
    xyz = np.array([[.2,0.,0.],[1.,.1,1.],[1.,.1,2.],[1.,.1,4.],[5.5,0.,2.]])
    cb.deform(xyz,2.,ratio,offset)
    np.testing.assert_allclose(xyz[0],[.2,0.,0.])
    np.testing.assert_allclose(xyz[1],[(1+ratio+offset)/2,.05*(1+ratio),1.])
    np.testing.assert_allclose(xyz[2:4,:2],[[ratio+offset,.1*ratio]]*2)
    np.testing.assert_allclose(xyz[-1],[5.5,0.,2.])


def test_twisted_step_sections(tmp_path):
    pytest.importorskip("OCP")
    pytest.importorskip("gmsh")
    pytest.importorskip("vtkmodules")
    from pathlib import Path
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.gp import gp_Pln, gp_Pnt, gp_Dir
    from aero2d import wing_cad as cad
    from aero2d.wing_view import Volume
    step = Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing/wing_twisted.step"
    body = cad.load(step).bodies[0]
    geo = cad.planform_section(body)
    _,_,c,span,ratio,shift,angle,rise = geo
    a = np.radians(4.)
    np.testing.assert_allclose([ratio,angle,shift,rise],
                               [.7,a,.55+.175*(1-np.cos(a)),-.175*np.sin(a)],atol=1.e-6)
    case = cb.generate(tmp_path,geometry=geo)
    mesh = Volume(case/"preview.npz")
    assert mesh.section_rotation(0.)==0.
    assert mesh.section_rotation(span)==pytest.approx(4.)
    for z in (.2,1.,1.8):
        section = BRepAlgoAPI_Section(body,gp_Pln(gp_Pnt(0,0,z),gp_Dir(0,0,1))).Shape()
        segments = mesh.wall_cut(z).reshape(-1,2,2)
        start = segments[:,0]
        d = segments[:,1]-start
        distances = []
        for edge in cad.parts(section,cad.TopAbs_EDGE):
            curve = BRepAdaptor_Curve(cad.TopoDS.Edge_s(edge))
            for u in np.linspace(curve.FirstParameter(),curve.LastParameter(),401):
                p = np.array(curve.Value(u).Coord()[:2])
                t = np.clip(((p-start)*d).sum(1)/np.maximum((d*d).sum(1),1.e-24),0,1)
                distances.append(np.linalg.norm(p-start-d*t[:,None],axis=1).min())
        print("Z",z,"max sampled deviation",max(distances))
        assert max(distances)<.001
    if os.getenv("WING_FOAM"):
        fo.convert(case,os.environ["WING_FOAM"])


def test_reverse_rotation():
    xyz = np.array([[1.,0.,1.],[1.,0.,2.],[5.5,0.,1.]])
    cb.deform(xyz,2.,1.,0.,np.radians(-5))
    assert np.degrees(np.arctan2(*xyz[0,1::-1]))==pytest.approx(-2.5)
    assert np.degrees(np.arctan2(*xyz[1,1::-1]))==pytest.approx(-5)
    np.testing.assert_allclose(xyz[2],[5.5,0.,1.])


@pytest.mark.parametrize("count",[12,16,24,40])
def test_custom_layers(count):
    z = cb.planes(2,4,count,.098,rows=10,first=.0015,growth=1.2,compact=True)
    dz = np.diff(z)
    assert z[count]==2 and z[-1]==6
    np.testing.assert_allclose(dz[count:count+10],.0015*1.2**np.arange(10))
    assert dz[count:].max()<=.09800001
    assert (dz>0).all()
    if count==24:
        assert dz[:count].max()<.138


@pytest.mark.parametrize("args",[(0,.002,1.3),(25,.002,1.3),(8,0,1.2),
                                 (8,np.nan,1.2),(8,.002,1.6),(24,.005,1.3)])
def test_bad_wall_settings(args):
    with pytest.raises(ValueError):
        cb.wall_levels(*args)


def test_custom_section():
    pytest.importorskip("gmsh")
    mesh = cb.section(rows=10,first=.0015,growth=1.2)
    assert mesh.wall_layer_counts==(10,)


def test_thin_first_row_with_standard_span_budget():
    z = cb.planes(2,4,24,.224,first=.0001)
    assert np.all(np.diff(z)>0)
    assert z[25]-z[24]==pytest.approx(.0001)


def test_relaxed_tip_keeps_cap_and_cylinder():
    old = cb.planes(2,4,24,.098,compact=True)
    z = cb.planes(2,4,24,.098,relax_tip=True)
    np.testing.assert_array_equal(z[:33],old[:33])
    assert len(z)<len(old) and z[-1]==old[-1]
    assert np.all(np.diff(z)>0)
    center = np.array([.9,.05])
    xyz = np.array([[.91,.05,level] for level in z]+[[5.5,0.,6.],[-4.5,0.,6.]])
    initial = xyz.copy()
    cb.spread_tip(xyz,z[32],z[-1],center)
    np.testing.assert_array_equal(xyz[:33],initial[:33])
    np.testing.assert_array_equal(xyz[-2:],initial[-2:])
    np.testing.assert_array_equal(xyz[:,2],initial[:,2])
    assert np.all(np.diff(xyz[32:-2,0])>0)


def test_relaxed_tip_grid(tmp_path):
    pytest.importorskip("gmsh")
    case = cb.generate(tmp_path,relax_tip=True)
    with np.load(case/"preview.npz") as mesh:
        assert np.min(mesh["volumes"])>0
        assert np.min(mesh["quality"])>0
        assert mesh["points"][:,2].max()==6
    if os.getenv("WING_FOAM"):
        fo.convert(case,os.environ["WING_FOAM"])
