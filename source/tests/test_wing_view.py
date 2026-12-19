import numpy as np
import pytest

pytest.importorskip("vtkmodules")
from aero2d.wing_view import Volume, rotation, colors


def test_cut_retains_cell_values_and_quadrangles(tmp_path):
    p = tmp_path/"preview.npz"
    points = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],
                       [2,0,0],[3,0,0],[2,1,1],[2,0,1]],float)
    np.savez(p,points=points,cells=np.arange(8).reshape(2,4),quality=[.8,.15],
             wall=[[0,1,3]],volumes=[.1,.2])
    volume = Volume(p)
    (triangles,a),(quads,b) = volume.section(.5)
    assert triangles.shape==(1,3,3) and quads.shape==(1,4,3)
    np.testing.assert_allclose(triangles[:,:,2],.5)
    np.testing.assert_allclose(quads[:,:,2],.5)
    np.testing.assert_allclose(a,[.8])
    np.testing.assert_allclose(b,[.15])
    np.testing.assert_allclose(volume.worst,points[4:].mean(0))
    assert volume.section(2.)==[]


def test_projection_scale_and_color_direction():
    for yaw,pitch in [(0,0),(122,29),(30,90)]:
        r = rotation(yaw,pitch)
        np.testing.assert_allclose(r.T@r,np.eye(3),atol=1.e-12)
    red,green = colors([0,1])
    assert red[0]>red[1] and green[1]>green[0]
