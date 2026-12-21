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


def test_span_grading_preserves_wall_rows_and_end_planes():
    from types import SimpleNamespace
    z = cb.planes(2.,4.,24,.098,compact=True,relax_tip=True)
    widths = cb.graded_intervals(2.,24,.002,.7)
    assert np.isclose(widths.sum(),2.) and widths.min()>0
    assert widths[-1]<widths.max() and widths[0]<widths.max()
    assert cb.graded_intervals(2.,12,.0001,.7) is None
    z[1:24] = np.cumsum(widths[::-1])[:-1]
    xy = np.column_stack((np.linspace(.5,5.5,31),np.zeros(31)))
    edges = np.column_stack((np.arange(30),np.arange(1,31)))
    mesh = SimpleNamespace(nodes=xy,face_nodes=edges)
    points = np.column_stack((np.tile(xy,(len(z),1)),np.repeat(z,len(xy))))
    before = points.copy()
    cb.ease_outer_planes(points,z,24,.65,mesh)
    np.testing.assert_array_equal(points[:,:2],before[:,:2])
    levels = points[:,2].reshape(len(z),-1)
    np.testing.assert_array_equal(levels[[0,24,-1]],before[:,2].reshape(len(z),-1)[[0,24,-1]])
    np.testing.assert_array_equal(levels[:,:4],np.tile(z[:,None],(1,4)))
    dz = np.diff(levels,axis=0)
    np.testing.assert_allclose(dz[24:32,0],.002*1.3**np.arange(8))
    assert dz.min()>0 and dz[24,-1]>dz[24,0]
    ratio = dz[:,1:]/dz[:,:-1]
    assert max(ratio.max(),1/ratio.min())<=1.480001


def test_span_grading_on_twisted_wing(tmp_path):
    for package in ("gmsh","vtkmodules","OCP"):
        pytest.importorskip(package)
    from pathlib import Path
    from aero2d import wing_cad as cad, wing_determinants as det
    from aero2d.wing_view import Volume
    step = Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing/wing_twisted.step"
    geo = cad.planform_section(cad.load(step).bodies[0])
    case = cb.generate(tmp_path,geometry=geo,grade_span=True)
    mesh = Volume(case/"preview.npz")
    with np.load(case/"cblock.npz") as data:
        assert data["grade_span"] and data["relax_tip"]
        assert len(data["z"])==len(cb.planes(geo[3]/geo[2],4.,24,.14*geo[4],relax_tip=True))
    assert mesh.volumes.min()>0 and mesh.metrics["Determinant 3×3"].min()>.3
    assert mesh.metrics["Non-orthogonality, °"].max()<60
    assert mesh.span==pytest.approx(geo[3])
    # The Z=span plane also contains the entire exterior annulus.
    # Require one matching prism for every triangle on the physical tip.
    wall = mesh.skin_ids[np.all(mesh.wall[:,:,2]==mesh.span,axis=1)]
    cap = mesh.prisms[np.isin(mesh.prisms[:,:3],wall).all(axis=1)]
    assert len(cap)==len(wall)>0
    assert {tuple(sorted(face)) for face in wall}=={tuple(sorted(face)) for face in cap[:,:3]}
    np.testing.assert_allclose(mesh.points[cap[:,3:],2]-mesh.span,.002*geo[2])
    if os.getenv("WING_FOAM"):
        fo.convert(case,os.environ["WING_FOAM"])
        mask,marked,total = det.load(case,mesh,os.environ["WING_FOAM"],print)
        assert marked.sum()==mask.sum() and total.sum()==len(mesh.q)


def test_thin_tail_preserves_cap_and_reduces_cells(tmp_path):
    for package in ("gmsh","vtkmodules","OCP"):
        pytest.importorskip(package)
    from pathlib import Path
    from aero2d import wing_cad as cad, wing_determinants as det
    from aero2d.wing_view import Volume
    step = Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing/wing_twisted.step"
    geo = cad.planform_section(cad.load(step).bodies[0])
    base = cb.generate(tmp_path,geometry=geo,grade_span=True)
    case = cb.generate(tmp_path,geometry=geo,thin_tail=True)
    with np.load(base/"cblock.npz") as a, np.load(case/"cblock.npz") as b:
        assert b["thin_tail"] and b["grade_span"] and not a["thin_tail"]
        np.testing.assert_array_equal(a["z"][:33],b["z"][:33])
        assert len(b["z"])<len(a["z"]) and b["z"][-1]==a["z"][-1]
        end = a["z"][32]
    with np.load(base/"preview.npz") as a, np.load(case/"preview.npz") as b:
        np.testing.assert_array_equal(a["wall"],b["wall"])
        # Include every connected node up to and including the last tip row.
        for key in ("cells","prisms"):
            ids = a[key]
            nodes = np.unique(ids[np.all(a["points"][ids,2]<=end,axis=1)])
            assert len(nodes)>0
            np.testing.assert_array_equal(a["points"][nodes],b["points"][nodes])
            assert len(b[key])<len(ids)
    mesh = Volume(case/"preview.npz")
    assert mesh.volumes.min()>0 and mesh.metrics["Volume change"].max()<5
    assert mesh.metrics["Non-orthogonality, °"].max()<60
    assert mesh.metrics["Determinant 3×3"].min()>.3
    if os.getenv("WING_FOAM"):
        counts = []
        for folder in (base,case):
            fo.convert(folder,os.environ["WING_FOAM"])
            m = Volume(folder/"preview.npz")
            counts.append(det.load(folder,m,os.environ["WING_FOAM"],print)[1])
        np.testing.assert_array_equal(counts[0][:2],counts[1][:2])
        assert counts[1][2].sum()<counts[0][2].sum()


def test_e30_keeps_first_row_and_topology(tmp_path):
    for package in ("gmsh", "vtkmodules", "OCP"):
        pytest.importorskip(package)
    from pathlib import Path
    from aero2d import wing_cad as cad, wing_determinants as det
    from aero2d.wing_view import Volume
    step = Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing/wing_twisted.step"
    geo = cad.planform_section(cad.load(step).bodies[0])
    base = cb.generate(tmp_path, count=32, geometry=geo, grade_span=True)
    case = cb.generate(tmp_path, count=32, geometry=geo, match_section=True)
    with np.load(case/"cblock.npz") as settings:
        assert settings["match_section"] and settings["grade_span"]
    with np.load(base/"preview.npz") as old, np.load(case/"preview.npz") as new:
        for key in ("cells", "prisms", "wall"):
            np.testing.assert_array_equal(old[key], new[key])
        skin = np.unique(old["wall"])
        hexes, prisms = old["cells"], old["prisms"]
        sides = hexes[np.isin(hexes, skin).sum(axis=1) >= 4]
        cap = prisms[np.isin(prisms[:, :3], skin).all(axis=1)]
        assert len(sides)*2 + len(cap) == len(old["wall"])
        nodes = np.unique(np.r_[sides.ravel(), cap.ravel()])
        np.testing.assert_array_equal(old["points"][nodes], new["points"][nodes])
        assert not np.array_equal(old["points"], new["points"])
    mesh = Volume(case/"preview.npz")
    assert mesh.volumes.min() > 0
    assert mesh.metrics["Volume change"].max() < 4.7
    assert mesh.metrics["Non-orthogonality, °"].max() < 50
    if os.getenv("WING_FOAM"):
        fo.convert(case, os.environ["WING_FOAM"])
        mask, marked, total = det.load(case, mesh, os.environ["WING_FOAM"], print)
        assert marked.sum() == mask.sum() and total.sum() == len(mesh.q)
        assert mask.mean() < .011


def test_cap_balance_preserves_contour_and_normal_spacing(tmp_path):
    for package in ("gmsh", "vtkmodules", "OCP"):
        pytest.importorskip(package)
    from pathlib import Path
    from aero2d import wing_cad as cad, wing_determinants as det
    from aero2d.wing_view import Volume
    step = Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing/wing_twisted.step"
    geo = cad.planform_section(cad.load(step).bodies[0])
    base = cb.generate(tmp_path, count=32, geometry=geo, match_section=True)
    case = cb.generate(tmp_path, count=32, geometry=geo, match_cap=True)
    with np.load(base/"cblock.npz") as a, np.load(case/"cblock.npz") as b:
        assert not a["match_cap"] and b["match_cap"] and b["match_section"]
        np.testing.assert_array_equal(a["z"], b["z"])
    with np.load(base/"preview.npz") as a, np.load(case/"preview.npz") as b:
        for name in ("wall", "cells", "prisms"):
            np.testing.assert_array_equal(a[name], b[name])
        old, new = a["points"], b["points"]
        np.testing.assert_array_equal(old[:, 2], new[:, 2])
        wall = a["wall"]
        planar = (old[wall, 2] == geo[3]).all(axis=1)
        sides = np.unique(wall[~planar])
        np.testing.assert_array_equal(old[sides], new[sides])
        assert np.any(old[wall[planar]] != new[wall[planar]])
        np.testing.assert_array_equal(old[old[:, 2] < geo[3]], new[old[:, 2] < geo[3]])
    mesh = Volume(case/"preview.npz")
    assert mesh.volumes.min() > 0
    assert mesh.metrics["Volume change"].max() < 4.25
    assert mesh.metrics["Non-orthogonality, °"].max() < 50
    if os.getenv("WING_FOAM"):
        def flagged(folder, grid):
            fo.convert(folder, os.environ["WING_FOAM"])
            return det.load(folder, grid, os.environ["WING_FOAM"], print)[1]
        previous = flagged(base, Volume(base/"preview.npz"))
        actual = flagged(case, mesh)
        np.testing.assert_array_equal(previous[:2], actual[:2])
        assert actual[2].sum() < previous[2].sum()


@pytest.mark.parametrize("size,width,length", [(0.001,.06,1.25),(.03,0.,1.),(.03,.06,3.),(float("nan"),.06,1.)])
def test_bad_wake_zone(size,width,length):
    with pytest.raises(ValueError,match="след"):
        cb.wake_options(size,width,length)


def test_local_wake_preserves_wall_and_block(tmp_path):
    for package in ("gmsh","OCP","vtkmodules"):
        pytest.importorskip(package)
    from aero2d import wing_cad
    from aero2d.wing_view import Volume
    from pathlib import Path
    from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
    step = Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing/wing_mm.step"
    plan = wing_cad.planform_section(wing_cad.load(step).bodies[0])
    std = cb.demo(tmp_path,24,plan)
    finer = cb.demo(tmp_path,24,plan,wake_size=.025)
    a,b = (Volume(p/"preview.npz") for p in (std,finer))
    def canonical(skin):
        return sorted(tuple(sorted(map(tuple,tri))) for tri in skin)
    assert canonical(a.wall)==canonical(b.wall)
    np.testing.assert_array_equal(a.points[a.cells],b.points[b.cells])
    assert len(a.q)<len(b.q)<1.12*len(a.q)
    assert np.min(b.metrics["Quality"])>.30
    assert max(b.metrics["Volume change"])<5.
    def count(mesh,x):
        locator=vtkStaticCellLocator()
        locator.SetDataSet(mesh.grid)
        locator.BuildLocator()
        return len({locator.FindCell((x,float(y),.95))
                    for y in np.linspace(-.06,.06,401)}-{-1})
    assert count(b,1.5)>=2*count(a,1.5)
    assert count(b,1.75)>=2*count(a,1.75)
    profile = os.environ.get("WING_FOAM")
    if profile:
        for p in (std,finer):
            fo.convert(p,profile)
            assert set(fo.patches(p))=={"wing","symmetryRoot","farfield"}
