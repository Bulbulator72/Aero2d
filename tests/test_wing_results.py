"""Cross-check the viewer against original ASCII fields, independent of VTK."""
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pytest

pytest.importorskip("vtkmodules")
from aero2d.wing_results import Results, last_step

ROOT = Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing/result"


def raw(path,after=""):
    text = path.read_text()
    if after:
        text = text.split(after,1)[1]
    m = re.search(r"\n(\d+)\s*\n\(\n(.*?)\n\)",text,re.S)
    values = np.fromstring(m[2].replace("(","").replace(")",""),sep=" ")
    return values.reshape(int(m[1]),-1).squeeze()


def test_reader_matches_original_fields(tmp_path):
    with ZipFile(ROOT/"fields40.zip") as z:
        z.extractall(tmp_path)
    case = tmp_path/"halfwing"
    data = Results(case/"wing.foam")
    assert data.step==40
    pressure = raw(case/"40/p","internalField")
    velocity = raw(case/"40/U","internalField")
    y = raw(case/"40/yPlus","wing")
    mesh = case/"constant/polyMesh"
    owner = raw(mesh/"owner").astype(int)
    start = int(re.search(r"wing\s*\{[^}]*startFace\s+(\d+)",(mesh/"boundary").read_text())[1])
    # The simpleFoam wing uses zeroGradient for p.
    np.testing.assert_allclose(data.pressure,pressure[owner[start:start+len(y)]],rtol=1.e-6)
    np.testing.assert_allclose(data.speed,np.linalg.norm(velocity,axis=1),rtol=1.e-6)
    np.testing.assert_allclose(data.yplus,y,rtol=1.e-6)
    for faces,speed in data.section(.83):
        assert len(faces)==len(speed)
        np.testing.assert_allclose(faces[:,:,2],.83,atol=1.e-6)
        assert np.isin(speed,data.speed).all()
    assert data.lines.shape[0]>1000 and data.arrows.any()
    assert np.ptp(data.lines[:,:,2])>1
    assert np.abs(np.diff(data.lines[:,:,2],axis=1)).max()>1.e-6
    assert np.isfinite(data.line_speed).all()
    assert np.linalg.norm(np.diff(data.lines,axis=1),axis=2).max()<.011
    # Incomplete later times must not be mixed with an earlier solution.
    (case/"41").mkdir()
    with pytest.raises(ValueError,match="Нет поля"):
        last_step(case)


def test_tets_without_yplus(tmp_path):
    with ZipFile(ROOT/"wing40.zip") as z:
        z.extractall(tmp_path)
    case = tmp_path/"wing40"
    result = Results(case/"wing.foam")
    assert result.yplus is None
    assert len(result.speed)==29065 and len(result.pressure)==2848
    assert result.section(.5) and len(result.lines)
    (case/"40/p").write_text("dimensions [1 -1 -2 0 0 0 0];")
    with pytest.raises(ValueError,match="размерность"):
        Results(case/"wing.foam")


def test_no_solution(tmp_path):
    (tmp_path/"0").mkdir()
    (tmp_path/"wing.foam").touch()
    with pytest.raises(ValueError,match="Нет записанного решения"):
        Results(tmp_path/"wing.foam")
