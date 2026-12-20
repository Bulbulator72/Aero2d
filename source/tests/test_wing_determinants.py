"""Small ASCII polyMesh with reversed cell and vertex numbering."""
from types import SimpleNamespace
import numpy as np
import pytest
from aero2d import wing_determinants as det


def write(path,rows):
    path.write_text("FoamFile\n{\nformat ascii;\n}\n%d\n(\n%s\n)\n"%(len(rows),"\n".join(map(str,rows))))


@pytest.fixture
def example(tmp_path):
    p = tmp_path/"constant/polyMesh"
    (p/"sets").mkdir(parents=True)
    # Prism #0 and hex #1 share the face 1-2-6-5. Include an unused preview node.
    points = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1],
                       [2,0,0],[2,0,1],[3,3,3]],float)
    mesh = SimpleNamespace(points=points,cells=np.arange(8)[None,:],
        prisms=np.array([[1,8,2,5,9,6]]),span=1.,
        centers=np.array([[.5,.5,.5],[4/3,1/3,.5]]))
    write(p/"points",["(%g %g %g)"%tuple(row) for row in points[:10][::-1]])
    faces = [[1,2,6,5],[1,2,8],[5,6,9],[1,8,9,5],[2,8,9,6],
             [0,1,2,3],[4,5,6,7],[0,1,5,4],[3,2,6,7],[0,3,7,4]]
    write(p/"faces",[str(len(f))+"("+" ".join(str(9-i) for i in f)+")" for f in faces])
    write(p/"owner",[0]*5+[1]*5)
    write(p/"neighbour",[1])
    write(p/"sets"/det.SET,[0])
    np.savez(tmp_path/"cblock.npz",z=[0,1,2,3],rows=1)
    (tmp_path/"log.checkMesh.full").write_text("OPENFOAM=2312\ncells: 2\nCell determinant\n"
        "Cells with small determinant (< 0.001) found, number of cells: 1\n")
    return tmp_path,mesh


def test_reordered(example):
    mask,counts,totals = det.load(*example,"",print)
    assert mask.tolist()==[False,True]
    assert counts.tolist()==[[0,1],[0,0],[0,0]]
    assert totals[0].tolist()==[1,1]


def test_no_set_recheck_once(example,monkeypatch):
    case,mesh = example
    f = case/"constant/polyMesh/sets"/det.SET
    f.unlink()
    calls = []
    def check(root,app,profile,extra):
        calls.append((app,extra))
        return (root/"log.checkMesh.full").read_text()
    monkeypatch.setattr(det.wing_foam,"invoke",check)
    with pytest.raises(ValueError,match="не записал"):
        det.load(case,mesh,"",print)
    assert calls==[("checkMesh",("-allGeometry","-writeSets","vtk"))]


@pytest.mark.parametrize("labels",[[0,1],[2],[-1],[]])
def test_bad_set(example,labels):
    write(example[0]/"constant/polyMesh/sets"/det.SET,labels)
    with pytest.raises(ValueError,match="underdeterminedCells"):
        det.load(*example,"",print)


def test_three_zones():
    mesh = SimpleNamespace(centers=np.array([[0,0,z] for z in [.9,1.1,2.1]*2]),
                           cells=np.zeros((3,8)),span=1.)
    marked,total = det.summarize(mesh,np.array([1,0,1,1,1,0],bool),2.)
    np.testing.assert_array_equal(marked,[[1,1],[0,1],[1,0]])
    assert np.all(total==1)


def test_wrong_coordinates(example):
    case,mesh = example
    mesh.points[0,0] = .25
    with pytest.raises(ValueError,match="Узлы"):
        det.load(case,mesh,"",print)
