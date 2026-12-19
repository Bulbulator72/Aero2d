import os
import pytest
from aero2d import wing_foam as fo

GOOD = "cells: 22\ntetrahedra: 22\nNumber of regions: 1 (OK).\nMin volume = 0.01.\nMesh OK."


@pytest.mark.parametrize("old,new", [("1 (OK)", "2"), ("0.01","-1."), ("Mesh OK.", "Failed 1"),
                                     ("tetrahedra: 22","tetrahedra: 0")])
def test_bad_mesh(old,new):
    fo.validate(GOOD)
    with pytest.raises(ValueError):
        fo.validate(GOOD.replace(old,new))


@pytest.mark.parametrize("old,new", [("wing","defaultFaces"), ("wall","empty"), ("nFaces 4","nFaces 0"),
                                     ("symmetryPlane","patch")])
def test_boundary(tmp_path,old,new):
    f = tmp_path/"constant/polyMesh/boundary"
    f.parent.mkdir(parents=True)
    text = "3\n(\n"+"".join(f"{k} {{type {v}; nFaces 4;}}\n" for k,v in fo.PATCHES.items())+")"
    f.write_text(text)
    assert sum(fo.patches(tmp_path).values()) == 12
    f.write_text(text.replace(old,new))
    with pytest.raises(ValueError):
        fo.patches(tmp_path)


@pytest.mark.skipif(not os.getenv("WING_FOAM"), reason="requires OpenFOAM v2312")
def test_case(tmp_path):
    from aero2d import wing_cad as cad
    source = fo.Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing/wing_m.step"
    case = fo.build(cad.load(source).bodies[0], tmp_path, profile=os.environ["WING_FOAM"])
    assert (case/"air.msh").read_text().splitlines()[1] == "2.2 0 8"
    assert fo.patches(case)["wing"] > 0
    assert "Mesh OK." in (case/"log.checkMesh").read_text()


def test_reject_before_solver(tmp_path,monkeypatch):
    def forbidden(*args,**kwargs):
        pytest.fail("No solver may run on invalid boundaries")
    monkeypatch.setattr(fo, "invoke", forbidden)
    path = tmp_path/"constant/polyMesh/boundary"
    path.parent.mkdir(parents=True)
    path.write_text("defaultFaces {type empty; nFaces 10;}")
    with pytest.raises(ValueError):
        fo.solve(tmp_path)


@pytest.mark.skipif(not os.getenv("WING_FOAM"), reason="requires OpenFOAM v2312")
def test_2d_fluent_and_openfoam(tmp_path):
    import subprocess
    from aero2d import rans,geometry,fluent_mesh,fluent_import,openfoam_bridge as b
    from aero2d.rans_mesh import MeshOptions
    opts = MeshOptions(n_surface=45,ratio=1.3,far_radius=15.,far_size=3.,near_size=.012,
                       growth=.4,wake_refine=False,layer_count=14)
    mesh = rans.mesh_for([geometry.naca4('2412',45)],0.,1.e6,1.,opts=opts)
    path = tmp_path/'2d.msh'
    fluent_mesh.export_fluent_mesh(mesh,path,chord_ref=1.,chord_m=1.)
    imported,_,c = fluent_import.read_fluent_mesh(path)
    assert mesh.n_cells == imported.n_cells
    case = b.make_case(tmp_path/'case',imported,c,alpha=4,re_number=1e6,mach=.1,iterations=3)
    for app in ['checkMesh','simpleFoam']:
        if os.name == 'nt':
            cmd, env = b.mingw_invocation(os.environ["WING_FOAM"],app)
        else:
            cmd, env = b.command(case,app,bashrc=os.environ["WING_FOAM"]), None
        subprocess.run(cmd,env=env,cwd=case,check=True,timeout=120)
    assert b.read_coefficients(case)[-1]['Time'] == 3
