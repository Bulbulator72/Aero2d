"""Round-trip the actual half-wing mesh, including the root faces of prisms."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from aero2d import wing_foam as fo


def test_reject_2d(tmp_path):
    source = tmp_path/"fluent.msh"
    source.write_bytes(b'(0 "Fluent mesh")')
    with pytest.raises(ValueError,match="ASCII 2.2"):
        fo.import_mesh(source,tmp_path)


@pytest.mark.parametrize("layers",[0,10])
def test_cylinder(layers):
    for package in ("vtkmodules","OCP","gmsh"):
        pytest.importorskip(package)
    from aero2d import wing_cad
    from aero2d.wing_view import Volume
    step = Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing/wing_mm.step"
    with TemporaryDirectory() as work:
        body = wing_cad.load(step).bodies[0]
        case = fo.generate(body,work,cylinder=True,margin=5,downstream=4,layers=layers)
        mesh = Volume(case/"preview.npz")
        assert len(mesh.heights)==layers
        root = mesh.boundary["symmetryRoot"]
        assert [f.shape[1] for f,_ in root]==([3,4] if layers else [3])
        for f,_ in root:
            assert np.abs(f[:,:,2]).max()<1.e-7
        far = mesh.boundary["farfield"][0][0].reshape(-1,3)
        side = far[far[:,2]<mesh.span+3.99]
        center = (mesh.wall.max((0,1))+mesh.wall.min((0,1)))/2
        np.testing.assert_allclose(np.linalg.norm(side[:,:2]-center[:2],axis=1),5,atol=.002)
        assert far[:,2].max()==pytest.approx(mesh.span+4,abs=1.e-5)
        copy = fo.import_mesh(case/"air.msh",work)
        assert copy!=case
        reopened = Volume(copy/"preview.npz")
        for key,value in mesh.metrics.items():
            assert np.isfinite(value).all()
            np.testing.assert_allclose(np.sort(reopened.metrics[key]),np.sort(value),atol=1.e-7)
