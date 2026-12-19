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
