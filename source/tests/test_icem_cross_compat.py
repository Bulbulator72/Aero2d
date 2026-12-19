"""ICEM orientation must use 2-D determinants on every NumPy version."""
from types import SimpleNamespace
import numpy as np
import pytest
from aero2d.geometry import Airfoil
from aero2d import icem_multi,icem_pairing


def test_multi_build_normalizes_triangles_with_strict_three_dimensional_cross(monkeypatch):
    nodes=np.array([[0.,0.],[.5,0.],[1.,0.],[1.,.5],
                    [1.,1.],[.5,1.],[0.,1.],[0.,.5]])
    triangles=np.array([[0,2,4],[0,6,4]],dtype=int)
    source=SimpleNamespace(nodes=nodes)
    layers=(source,[],[np.arange(8)],1e-5,[])
    element=Airfoil(np.array([.2,.8,.8,.2]),np.array([.2,.2,.8,.8]),name='public square')
    captured=[]
    class ReachedPairing(Exception):pass
    def skeleton(points,loops,chord,verbose=False):
        return points,triangles.copy()
    def pairing(points,faces,*args,**kwargs):
        captured.append(faces.copy())
        raise ReachedPairing
    # This strict API raises exactly the message shown on the user's machine.
    monkeypatch.setattr(np,'cross',np.linalg.cross)
    monkeypatch.setattr(icem_multi,'_skeleton',skeleton)
    monkeypatch.setattr(icem_pairing,'pair_macros',pairing)
    with pytest.raises(ReachedPairing):
        icem_multi.build_multi_icem([element],_layer_cache=layers)
    assert len(captured)==1
    np.testing.assert_array_equal(captured[0],[[0,2,4],[0,4,6]])
