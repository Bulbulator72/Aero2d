"""End-to-end layer/tensor orchestration on analytic wall-normal rectangles."""
import numpy as np
import pytest
from aero2d import rans_mesh
from aero2d.structured_mesh import build_structured_mesh


@pytest.mark.parametrize('n,ratio,chord,yplus',[(2,1.2,1.,1.),(3,1.15,.8,.7),(4,1.15,2.,1.3)])
def test_first_wall_height_and_structured_coverage_are_preserved(monkeypatch,n,ratio,chord,yplus):
    re=1e6
    def seed_builder(elements,**kw):
        height=kw['yplus']*chord/(re*np.sqrt(.026*re**(-1/7)/2))
        nodes=np.array([[0.,0.],[.1*chord,0.],[.2*chord,0.],
                        [0.,height],[.1*chord,height],[.2*chord,height]])
        cells=[[0,1,4,3],[1,2,5,4]]
        wall={(0,1):0,(1,2):0};far={(0,3),(3,4),(4,5),(2,5)}
        mesh=rans_mesh._connectivity(nodes,cells,wall,far,elements)
        mesh.seed_logical_blocks=[dict(node_ids=np.array([[0,1,2],[3,4,5]]),cell_ids=np.array([[0,1]]),
                                      kind='wall',name='analytic wall',body=0,normal_axis=0,normal_sign=1)]
        return mesh
    monkeypatch.setattr(rans_mesh,'build_mesh',seed_builder)
    m=build_structured_mesh([],re=re,chord=chord,yplus=yplus,ratio=ratio,subdivisions=n)
    wall=m.face_tag==1;l=m.face_cells[wall,0]
    actual=2*np.abs(np.sum((m.centroid[l]-m.face_center[wall])*m.face_normal[wall],axis=1))
    expected=yplus*chord/(re*np.sqrt(.026*re**(-1/7)/2))
    np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-15)
    assert m.structured and m.structured_generation==1 and m.structured_subdivisions==n
    assert len(m.structured_blocks)==1
    assert m.structured_blocks[0]['cell_ids'].shape==(2*n,4*n)
    assert np.array_equal(np.sort(m.structured_blocks[0]['cell_ids'].ravel()),np.arange(m.n_cells))
    assert m.volume.sum()==pytest.approx(m.structured_seed_fluid_area,rel=1e-12)
    assert not hasattr(m,'structured_macro_node_grids')


@pytest.mark.parametrize('value',[None,True,1,2.5,5,np.nan,np.inf,'bad'])
def test_invalid_block_resolution_has_a_clear_error(value):
    with pytest.raises(ValueError,match='делений'):
        build_structured_mesh([],subdivisions=value)


def test_incompatible_growth_and_resolution_are_rejected_before_meshing():
    with pytest.raises(ValueError,match='уменьшите рост'):
        build_structured_mesh([],ratio=1.2,subdivisions=4)


def test_two_generator_flags_are_not_silently_mixed():
    with pytest.raises(ValueError,match='один генератор'):
        rans_mesh.build_mesh([],all_quad=True,structured=True)
