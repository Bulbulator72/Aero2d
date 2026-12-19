"""Analytic geometry repair, physical constraints and raw all-cell acceptance."""
import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from aero2d.icem_quality import (
    _geometry_objective,_refresh_geometry,coordinate_metrics,
    physical_fixed_mask,repair_icem_mesh,ICEMQualityError,
)
from aero2d.rans_mesh import _connectivity,cell_quality
from aero2d._structured_refine import _stable_mesh
from tests.test_structured_refine import rectangle_mesh


def test_joint_corner_centroid_face_gradient_matches_independent_finite_difference():
    rng=np.random.default_rng(125)
    nodes=np.array([[0,0],[1,.05],[2,.04],[0,1],[1.05,1.12],[2,1],[.05,2],[1,2.1],[2,2.]])
    cells=np.array([[0,1,4,3],[1,2,5,4],[3,4,7,6],[4,5,8,7]])
    faces=np.array([[1,4],[3,4],[4,5],[4,7]])
    left=np.array([0,0,1,2]);right=np.array([1,2,3,3])
    scale=np.linspace(.7,1.2,9);z=.01*rng.normal(size=18)
    def objective(z):
        return _geometry_objective(z,nodes[cells],cells,scale,np.ones(4,bool),
            left,right,faces,nodes[faces],quality_target=.999,volume_target=1.01,angle_target=2.)
    analytic=objective(z)[1]
    independent=approx_derivative(lambda z:objective(z)[0],z,method='3-point').ravel()
    np.testing.assert_allclose(analytic,independent,rtol=2e-5,atol=2e-8)


def test_refresh_matches_independent_stable_rebuild_and_retains_ownership():
    mesh=rectangle_mesh(3,3)
    coordinates=mesh.nodes.copy();coordinates[[5,6,9,10]]+=np.array([.04,.02])
    cells=np.asarray(mesh.cells).copy();faces=mesh.face_nodes.copy();owners=mesh.face_cells.copy()
    wall={tuple(sorted(map(int,e))):int(b) for e,b in zip(mesh.face_nodes[mesh.face_tag==1],mesh.face_body[mesh.face_tag==1])}
    far={tuple(sorted(map(int,e))) for e in mesh.face_nodes[mesh.face_tag==2]}
    independent=_stable_mesh(coordinates,cells,wall,far,[])
    _refresh_geometry(mesh,coordinates)
    np.testing.assert_array_equal(mesh.cells,cells)
    np.testing.assert_array_equal(mesh.face_nodes,faces)
    np.testing.assert_array_equal(mesh.face_cells,owners)
    for name in ('nodes','centroid','volume','face_area','face_normal','face_center','wall_dist'):
        np.testing.assert_allclose(getattr(mesh,name),getattr(independent,name),rtol=0,atol=3e-14)
    official=cell_quality(mesh)
    measured=coordinate_metrics(coordinates,cells,mesh.face_nodes,mesh.face_cells)
    for official_name,local_name in [('quality','quality'),('det','det'),('vol_ratio','volume_change'),('nonortho','nonorthogonality')]:
        np.testing.assert_allclose(official[official_name],measured[local_name],rtol=0,atol=3e-12)
    flux=np.zeros((mesh.n_cells,2));left,right=mesh.face_cells.T;inside=right>=0
    vectors=mesh.face_normal*mesh.face_area[:,None]
    np.add.at(flux,left,vectors);np.add.at(flux,right[inside],-vectors[inside])
    np.testing.assert_allclose(flux,0,rtol=0,atol=1e-14)


def test_generic_mask_preserves_first_wall_cells_and_releases_third_normal_node_row():
    mesh=rectangle_mesh(4,4);grid=np.arange(25).reshape(5,5)
    mesh.structured_blocks=[dict(kind='c_layer',node_ids=grid)]
    fixed=physical_fixed_mask(mesh)
    assert fixed[grid[:2]].all()
    assert fixed[mesh.face_nodes[mesh.face_tag!=0]].all()
    assert not fixed[grid[2:4,1:-1]].any()
    assert fixed.sum()==19
    assert physical_fixed_mask(mesh,normal_rows=3).sum()==22
    first_cells=mesh.face_cells[mesh.face_tag==1,0]
    assert fixed[np.asarray(mesh.cells)[first_cells]].all()


@pytest.mark.parametrize('angle',[20.,29.9999999])
def test_unrepairable_boundary_corner_fails_raw_threshold_without_exclusions(angle):
    radians=np.radians(angle);offset=np.array([np.cos(radians),np.sin(radians)])
    nodes=np.array([[0.,0.],[1.,0.],[1.,0.]+offset,offset])
    mesh=_connectivity(nodes,[[0,1,2,3]],{(0,1):0},{(1,2),(2,3),(0,3)},[])
    mesh.structured_blocks=[];mesh.icem_report=dict(source_nodes=4)
    original=mesh.nodes.copy()
    with pytest.raises(ICEMQualityError,match='Quality_min=') as caught:
        repair_icem_mesh(mesh)
    report=caught.value.report
    assert not report['passed'] and report['quality_min']<.5
    assert report['cells']==report['cells_below05']==1
    assert report['all_cells_included'] and report['excluded_cells']==0
    assert report['metric_changed'] is False
    assert report['physical_wall_coordinates_exact'] and report['requested_first_height_preserved']
    np.testing.assert_array_equal(mesh.nodes,original)


def test_active_determinant_log_jacobian_pair_gradient_matches_finite_difference():
    rng=np.random.default_rng(121)
    nodes=np.array([[0,0],[1,.05],[2,.04],[0,1],[1.05,1.12],[2,1],[.05,2],[1,2.1],[2,2.]])
    cells=np.array([[0,1,4,3],[1,2,5,4],[3,4,7,6],[4,5,8,7]])
    faces=np.array([[1,4],[3,4],[4,5],[4,7]])
    left=np.array([0,0,1,2]);right=np.array([1,2,3,3])
    scale=np.linspace(.7,1.2,9);z=.01*rng.normal(size=18)
    def objective(z,target):
        return _geometry_objective(z,nodes[cells],cells,scale,np.ones(4,bool),
            left,right,faces,nodes[faces],quality_target=.999,volume_target=1.01,
            angle_target=2.,determinant_target=target)
    assert objective(z,.98)[0]>objective(z,None)[0]
    independent=approx_derivative(lambda z:objective(z,.98)[0],z,method='3-point').ravel()
    np.testing.assert_allclose(objective(z,.98)[1],independent,rtol=2e-5,atol=2e-8)


def test_determinant_metric_applies_same_folded_face_override_as_official_quality():
    from types import SimpleNamespace
    nodes=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.],[1.,2.],[0.,2.]])
    cells=np.array([[0,1,2,3],[0,1,4,5]])
    faces=np.array([[0,1]]);owners=np.array([[0,1]])
    measured=coordinate_metrics(nodes,cells,faces,owners)
    mesh=SimpleNamespace(nodes=nodes,cells=cells,n_cells=2,volume=np.array([1.,2.]),
        centroid=np.array([[.5,.5],[.5,1.]]),face_cells=owners,
        face_normal=np.array([[0.,-1.]]),face_center=np.array([[.5,0.]]))
    official=cell_quality(mesh)
    np.testing.assert_array_equal(measured['det'],official['det'])
    np.testing.assert_array_equal(measured['det'],[-1.,-1.])


def low_determinant_boundary_mesh():
    nodes=np.array([[0.,0.],[1.,0.],[.05,1.],[0.,1.]])
    mesh=_connectivity(nodes,[[0,1,2,3]],{(0,1):0},{(1,2),(2,3),(0,3)},[])
    mesh.structured_blocks=[];mesh.icem_report=dict(source_nodes=4)
    return mesh


def test_optional_determinant_floor_does_not_change_default_three_metric_feasibility():
    from aero2d.icem_quality import optimize_coordinates
    mesh=low_determinant_boundary_mesh();fixed=np.ones(len(mesh.nodes),bool)
    args=(mesh.nodes,mesh.cells,mesh.face_nodes,mesh.face_cells,fixed)
    _,baseline=optimize_coordinates(*args)
    out,optional=optimize_coordinates(*args,determinant_target=.2,determinant_floor=.15)
    assert baseline['feasible'] and baseline['after']['determinant_min']<.1
    assert not optional['feasible'] and not optional['accepted']
    np.testing.assert_array_equal(out,mesh.nodes)


def test_failed_optional_determinant_cleanup_retains_already_passing_mesh():
    mesh=low_determinant_boundary_mesh();original=mesh.nodes.copy()
    result=repair_icem_mesh(mesh)
    report=result.icem_quality_report
    assert report['passed'] and report['quality_min']>=.5
    assert report['determinant_cleanup']['attempted']
    assert not report['determinant_cleanup']['accepted']
    assert report['determinant_min']<.1
    assert report['cells_determinant_below01']==report['cells_determinant_below03']==1
    assert report['repair_stages'][-1]['method']=='optional determinant cleanup'
    np.testing.assert_array_equal(result.nodes,original)
