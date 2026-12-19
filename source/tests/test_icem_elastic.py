"""Elastic seed gradient, positive-domain protection and repair-stage policy."""
import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from aero2d.icem_elastic import _elastic_objective,elastic_coordinates
from aero2d.icem_quality import repair_icem_mesh,ICEMQualityError
from aero2d.rans_mesh import _connectivity
from tests.test_structured_refine import rectangle_mesh


def objective_case(nodes):
    positions=np.array([[0,1,2,3]])
    edges=np.array([[0,1],[1,2],[2,3],[3,0]])
    edge0=nodes[edges[:,1]]-nodes[edges[:,0]]
    lengths=np.linalg.norm(edge0,axis=1)
    return lambda z:_elastic_objective(z,nodes[positions],positions,edge0,edges,lengths,4)


@pytest.mark.parametrize('thin',[False,True])
def test_power_angle_and_edge_barrier_gradient_matches_finite_difference(thin):
    nodes=(np.array([[0.,0.],[1.,0.],[2.,.0001],[1.,.0001]]) if thin else
           np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]]))
    objective=objective_case(nodes)
    displacement=np.zeros((4,2))
    if not thin:displacement[1,0]=-.7  # Activates the edge barrier inside its valid domain.
    z=displacement.ravel()
    value,gradient,quality,edge_fraction=objective(z)
    assert np.isfinite(value) and quality>0 and edge_fraction>.05
    independent=approx_derivative(lambda z:objective(z)[0],z,method='3-point',
        abs_step=1e-7 if thin else None).ravel()
    np.testing.assert_allclose(gradient,independent,rtol=2e-5,atol=2e-6)


def test_trial_edge_at_or_below_floor_is_rejected_before_logarithm():
    objective=objective_case(np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]]))
    z=np.zeros((4,2));z[1,0]=-.96
    value,gradient,_,edge_fraction=objective(z.ravel())
    assert np.isinf(value) and edge_fraction<.05
    assert np.isfinite(gradient).all()


def test_elastic_seed_improves_global_quality_and_preserves_every_fixed_node():
    mesh=rectangle_mesh(3,3)
    original=mesh.nodes.copy();original[5]=[.55,.55]
    fixed=np.zeros(len(original),bool);fixed[mesh.face_nodes[mesh.face_tag!=0].ravel()]=True
    out,report=elastic_coordinates(original,mesh.cells,mesh.face_nodes,mesh.face_cells,fixed,
        target_quality=.55,max_iterations=150,time_limit=3.)
    assert report['accepted'] and report['all_cells_positive']
    assert report['quality_min_after']>report['quality_min_before']
    assert report['minimum_edge_fraction']>.05
    np.testing.assert_array_equal(out[fixed],original[fixed])
    assert not np.array_equal(out,original)


def test_no_free_nodes_returns_original_without_claiming_improvement():
    mesh=rectangle_mesh(2,2)
    original=mesh.nodes.copy()
    out,report=elastic_coordinates(original,mesh.cells,mesh.face_nodes,mesh.face_cells,
        np.ones(len(original),bool))
    assert not report['accepted'] and report['iterations']==0
    assert report['status']=='no free nodes'
    np.testing.assert_array_equal(out,original)


@pytest.mark.parametrize('angle,expected',[(10.,['elastic','joint']),(20.,['joint','elastic','joint'])])
def test_non_single_repair_uses_elastic_before_bad_angles_or_after_failed_joint(monkeypatch,angle,expected):
    import aero2d.icem_quality as quality_module
    import aero2d.icem_elastic as elastic_module
    radians=np.radians(angle);offset=np.array([np.cos(radians),np.sin(radians)])
    nodes=np.array([[0.,0.],[1.,0.],[1.,0.]+offset,offset])
    mesh=_connectivity(nodes,[[0,1,2,3]],{(0,1):0},{(1,2),(2,3),(0,3)},[])
    mesh.structured_blocks=[];mesh.icem_report=dict(source_nodes=4)
    stages=[]
    def joint(coordinates,*args,**kwargs):
        stages.append('joint')
        assert kwargs['time_limit'] in (45.,90.)
        return coordinates.copy(),dict(accepted=False,feasible=False)
    def elastic(coordinates,*args,**kwargs):
        stages.append('elastic')
        assert kwargs['time_limit']==60. and kwargs['max_iterations']==1500
        return coordinates.copy(),dict(accepted=False)
    monkeypatch.setattr(quality_module,'optimize_coordinates',joint)
    monkeypatch.setattr(elastic_module,'elastic_coordinates',elastic)
    with pytest.raises(ICEMQualityError) as caught:repair_icem_mesh(mesh)
    assert stages==expected
    report=caught.value.report
    assert report['normal_node_rows_preserved']==2
    assert not report['passed'] and report['cells_below05']==1
    assert all('global_metrics' in stage['report'] for stage in report['repair_stages']
               if stage['method']=='elastic angle seed')


def test_single_sharp_keeps_original_joint_only_path_and_budget(monkeypatch):
    import aero2d.icem_quality as quality_module
    import aero2d.icem_elastic as elastic_module
    radians=np.radians(10.);offset=np.array([np.cos(radians),np.sin(radians)])
    nodes=np.array([[0.,0.],[1.,0.],[1.,0.]+offset,offset])
    mesh=_connectivity(nodes,[[0,1,2,3]],{(0,1):0},{(1,2),(2,3),(0,3)},[])
    mesh.structured_blocks=[dict(kind='c_layer',node_ids=np.array([[0,1],[3,2]]))]
    mesh.icem_report=dict(wall_nodes=4)
    calls=[]
    def joint(coordinates,*args,**kwargs):
        calls.append(kwargs)
        return coordinates.copy(),dict(accepted=False,feasible=False)
    monkeypatch.setattr(quality_module,'optimize_coordinates',joint)
    monkeypatch.setattr(elastic_module,'elastic_coordinates',
        lambda *args,**kwargs:pytest.fail('The single-airfoil path must retain its proved optimizer'))
    with pytest.raises(ICEMQualityError):repair_icem_mesh(mesh,single_sharp=True)
    assert len(calls)==1 and calls[0]['time_limit']==45.
    assert calls[0]['max_iterations']==1200 and calls[0]['max_stages']==2
