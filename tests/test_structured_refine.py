"""Macro geometry, genuine tensor patches and exact partial/self interfaces."""
import copy
import numpy as np
import pytest

from aero2d.rans_mesh import _connectivity, cell_quality
from aero2d._structured_refine import build_macro_mesh, tensor_refine, finalize_blocks, merge_outer_blocks


def rectangle_mesh(nx=2, ny=2, holes=None, mixed=False):
    holes = dict(holes or {})
    nodes = np.asarray([(x,y) for y in range(ny+1) for x in range(nx+1)],float)
    node = lambda x,y:y*(nx+1)+x
    cells=[]
    for y in range(ny):
        for x in range(nx):
            if (x,y) in holes:continue
            q=[node(x,y),node(x+1,y),node(x+1,y+1),node(x,y+1)]
            cells.extend([q[:3],[q[0],q[2],q[3]]] if mixed and x==y==0 else [q])
    walls={};far=set()
    for (x,y),body in holes.items():
        q=[node(x,y),node(x+1,y),node(x+1,y+1),node(x,y+1)]
        for a,b in zip(q,q[1:]+q[:1]):walls[tuple(sorted((a,b)))]=body
    for x in range(nx):
        low=tuple(sorted((node(x,0),node(x+1,0))))
        if holes:far.add(low)
        else:walls[low]=0
        far.add(tuple(sorted((node(x,ny),node(x+1,ny)))))
    for y in range(ny):
        far.add(tuple(sorted((node(0,y),node(0,y+1)))))
        far.add(tuple(sorted((node(nx,y),node(nx,y+1)))))
    return _connectivity(nodes,cells,walls,far,[])


@pytest.mark.parametrize('holes',[{(1,1):0},{(1,1):0,(3,1):1},{(1,1):0,(3,1):1,(5,1):2}])
def test_mixed_macro_topology_tensor_blocks_preserve_holes_and_domain(holes):
    seed=rectangle_mesh(7,3,holes,mixed=True);before=copy.deepcopy(seed)
    macro,mapping=build_macro_mesh(seed)
    ntri=sum(len(c)==3 for c in seed.cells);nquad=sum(len(c)==4 for c in seed.cells)
    assert macro.n_cells==3*ntri+4*nquad
    assert len(mapping['seed_cell_center'])==seed.n_cells
    np.testing.assert_array_equal(mapping['seed_to_macro']['counts'],[len(c) for c in seed.cells])
    result=tensor_refine(macro,2)
    assert result.n_cells==4*macro.n_cells
    assert len(result.structured_blocks)==macro.n_cells
    for block in result.structured_blocks:
        assert block['node_ids'].shape==(3,3) and block['cell_ids'].shape==(2,2)
    finalize_blocks(result,result.structured_blocks)
    assert len(result.structured_interfaces)>0
    assert set(result.face_body[result.face_tag==1])==set(holes.values())
    assert result.volume.sum()==pytest.approx(seed.volume.sum(),rel=1e-12)
    assert (cell_quality(result)['det']>0).all()
    for interface in result.structured_interfaces:
        np.testing.assert_array_equal(interface['node_ids_a'],interface['node_ids_b'][::-1])
    flux=np.zeros((result.n_cells,2));vectors=result.face_normal*result.face_area[:,None]
    l,r=result.face_cells.T;inside=r>=0
    np.add.at(flux,l,vectors);np.add.at(flux,r[inside],-vectors[inside])
    np.testing.assert_allclose(flux,0,atol=2e-14)
    np.testing.assert_array_equal(seed.nodes,before.nodes)
    np.testing.assert_array_equal(seed.face_cells,before.face_cells)
    assert seed.cells==before.cells


def test_prescribed_edge_split_and_quad_center_keep_requested_normal_height():
    seed=rectangle_mesh(1,1)
    # Vertex order of the square is [0,1,3,2]. Both vertical edges split at 1/4.
    fractions={(0,2):.25,(1,3):.25}
    center=np.array([.5,.25])
    macro,mapping=build_macro_mesh(seed,split_fractions=fractions,quad_centers={0:center})
    np.testing.assert_array_equal(macro.nodes[mapping['seed_cell_center'][0]],center)
    parameters={}
    for a,b in macro.face_nodes:
        key=tuple(sorted((int(a),int(b))));pa,pb=macro.nodes[list(key)]
        if abs(pa[0]-pb[0])<1e-14:
            parameters[key]=np.array([0.,.2 if pb[1]>pa[1] else .8,1.])
    refined=tensor_refine(macro,2,edge_parameters=parameters)
    wf=np.flatnonzero(refined.face_tag==1)
    l=refined.face_cells[wf,0]
    distance=np.abs(np.sum((refined.centroid[l]-refined.face_center[wf])*refined.face_normal[wf],axis=1))
    np.testing.assert_allclose(2*distance,.05,rtol=1e-13,atol=1e-14)
    assert refined.volume.sum()==pytest.approx(1.)


def test_coons_interior_uses_different_distributions_on_opposite_sides():
    macro=rectangle_mesh(1,1)
    params={(0,1):[0.,.2,.8,1.],(2,3):[0.,.35,.9,1.],
            (0,2):[0.,.1,.5,1.],(1,3):[0.,.3,.7,1.]}
    result=tensor_refine(macro,3,edge_parameters=params)
    g=result.structured_blocks[0]['node_ids'];xy=result.nodes[g]
    np.testing.assert_allclose(xy[0,:,0],params[(0,1)])
    np.testing.assert_allclose(xy[-1,:,0],params[(2,3)])
    np.testing.assert_allclose(xy[:,0,1],params[(0,2)])
    np.testing.assert_allclose(xy[:,-1,1],params[(1,3)])
    s=t=1/3
    expected=((1-t)*xy[0,1]+t*xy[-1,1]+(1-s)*xy[1,0]+s*xy[1,-1]-np.array([s,t]))
    np.testing.assert_allclose(xy[1,1],expected,atol=1e-15)
    assert (cell_quality(result)['det']>0).all()


def test_shared_macro_edge_nodes_are_identical_with_reversed_ownership():
    seed=rectangle_mesh(2,1)
    result=tensor_refine(seed,3,edge_parameters={(1,4):[0.,.1,.6,1.]})
    a,b=result.structured_blocks
    np.testing.assert_array_equal(a['node_ids'][:,-1],b['node_ids'][:,0])
    finalize_blocks(result,result.structured_blocks)
    assert len(result.structured_interfaces)==1
    interface=result.structured_interfaces[0]
    assert interface['start_a']==0 and interface['end_a']==3
    assert len(interface['face_ids'])==3


def test_merged_wall_block_connects_two_partial_external_sides_and_reorders_cells():
    result=tensor_refine(rectangle_mesh(2,2),2)
    initial=result.structured_blocks
    large=dict(name='wall',kind='wall',body=0,
               node_ids=np.vstack((initial[0]['node_ids'],initial[2]['node_ids'][1:])),
               cell_ids=np.vstack((initial[0]['cell_ids'],initial[2]['cell_ids'])))
    nodes=result.nodes.copy();old_cells=copy.deepcopy(result.cells)
    finalize_blocks(result,[large,initial[1],initial[3]])
    np.testing.assert_array_equal(result.nodes,nodes)
    assert result.structured_blocks[0]['cell_ids'].shape==(4,2)
    interfaces=[x for x in result.structured_interfaces if x['block_a']==0 and x['side_a']=='right']
    assert sorted((x['start_a'],x['end_a']) for x in interfaces)==[(0,2),(2,4)]
    assert np.array_equal(result.cell_block,np.r_[np.zeros(8,int),np.ones(4,int),np.full(4,2)])
    for old,new in enumerate(result.structured_old_to_new_cells):assert result.cells[new]==old_cells[old]
    assert set(np.concatenate([b['cell_ids'].ravel() for b in result.structured_blocks]))==set(range(result.n_cells))


def periodic_ring():
    angle=np.arange(4)*(-np.pi/2)
    nodes=np.vstack([np.column_stack((r*np.cos(angle),r*np.sin(angle))) for r in (1.,2.,3.)])
    g=np.array([np.r_[np.arange(4)+4*j,4*j] for j in range(3)])
    cells=[[g[j,i],g[j,i+1],g[j+1,i+1],g[j+1,i]] for j in range(2) for i in range(4)]
    wall={tuple(sorted((g[0,i],g[0,i+1]))):0 for i in range(4)}
    far={tuple(sorted((g[-1,i],g[-1,i+1]))) for i in range(4)}
    return _connectivity(nodes,cells,wall,far,[]),dict(node_ids=g,cell_ids=np.arange(8).reshape(2,4),kind='wall')


def test_periodic_logical_block_has_exact_self_interface():
    mesh,block=periodic_ring()
    finalize_blocks(mesh,[block])
    assert len(mesh.structured_interfaces)==1
    interface=mesh.structured_interfaces[0]
    assert interface['block_a']==interface['block_b']==0
    assert {interface['side_a'],interface['side_b']}=={'left','right'}
    np.testing.assert_array_equal(interface['node_ids_a'],interface['node_ids_b'][::-1])
    assert sorted(b['tag'] for b in mesh.structured_boundaries)==[1,2]


def test_c_cut_connects_two_partial_ranges_of_the_same_block_side():
    coords=[[(3,0),(1,0),(0,-1),(-1,0),(0,1),(1,0),(3,0)],
            [(3,-.5),(1.5,-.5),(0,-1.5),(-1.5,0),(0,1.5),(1.5,.5),(3,.5)],
            [(3,-1),(2,-1),(0,-2),(-2,0),(0,2),(2,1),(3,1)]]
    nodes=[];lookup={};g=np.empty((3,7),int)
    for j,row in enumerate(coords):
        for i,p in enumerate(row):
            if p not in lookup:lookup[p]=len(nodes);nodes.append(p)
            g[j,i]=lookup[p]
    cells=[[g[j,i],g[j,i+1],g[j+1,i+1],g[j+1,i]] for j in range(2) for i in range(6)]
    wall={tuple(sorted((g[0,i],g[0,i+1]))):0 for i in range(1,5)}
    counts={}
    for c in cells:
        for a,b in zip(c,c[1:]+c[:1]):
            key=tuple(sorted((a,b)));counts[key]=counts.get(key,0)+1
    far={k for k,n in counts.items() if n==1 and k not in wall}
    m=_connectivity(np.asarray(nodes,float),cells,wall,far,[])
    finalize_blocks(m,[dict(kind='wall',body=0,node_ids=g,cell_ids=np.arange(12).reshape(2,6))])
    interface=m.structured_interfaces[0]
    assert interface['block_a']==interface['block_b']==0
    assert interface['side_a']==interface['side_b']=='bottom'
    assert (interface['start_a'],interface['end_a'],interface['start_b'],interface['end_b'])==(0,1,5,6)
    np.testing.assert_array_equal(interface['node_ids_a'],interface['node_ids_b'][::-1])


@pytest.mark.parametrize('bad',['duplicate','missing','reversed','one_cell'])
def test_invalid_blocks_fail_before_mutating_the_finite_volume_mesh(bad):
    result=tensor_refine(rectangle_mesh(2,1),2);before=copy.deepcopy(result)
    blocks=copy.deepcopy(result.structured_blocks)
    if bad=='duplicate':blocks.append(copy.deepcopy(blocks[0]))
    elif bad=='missing':blocks=blocks[:1]
    elif bad=='reversed':blocks[0]['node_ids']=blocks[0]['node_ids'][:,::-1]
    else:
        blocks[0]['node_ids']=blocks[0]['node_ids'][:2,:2]
        blocks[0]['cell_ids']=blocks[0]['cell_ids'][:1,:1]
    with pytest.raises(ValueError):finalize_blocks(result,blocks)
    assert result.cells==before.cells
    np.testing.assert_array_equal(result.face_cells,before.face_cells)
    np.testing.assert_array_equal(result.centroid,before.centroid)


@pytest.mark.parametrize('invalid',[1,0,2.5,True])
def test_tensor_grid_rejects_single_cell_or_invalid_refinement(invalid):
    with pytest.raises(ValueError):tensor_refine(rectangle_mesh(1,1),invalid)


def test_nonmonotone_edge_distribution_is_rejected():
    with pytest.raises(ValueError):
        tensor_refine(rectangle_mesh(1,1),3,edge_parameters={(0,1):[0.,.6,.5,1.]})


def test_outer_merging_produces_one_real_rectangular_block_without_changing_cells():
    m=tensor_refine(rectangle_mesh(2,2),2)
    before=copy.deepcopy(m.structured_blocks);nodes=m.nodes.copy();cells=copy.deepcopy(m.cells)
    merged=merge_outer_blocks(m.structured_blocks)
    assert len(merged)==1 and merged[0]['cell_ids'].shape==(4,4)
    assert set(merged[0]['merged_macro_ids'])=={0,1,2,3}
    assert np.array_equal(m.nodes,nodes) and m.cells==cells
    for a,b in zip(m.structured_blocks,before):
        np.testing.assert_array_equal(a['node_ids'],b['node_ids'])
        np.testing.assert_array_equal(a['cell_ids'],b['cell_ids'])
    finalize_blocks(m,merged)
    assert len(m.structured_blocks)==1 and len(m.structured_interfaces)==0


def test_outer_merging_handles_rotated_logical_grids():
    m=tensor_refine(rectangle_mesh(2,2),2)
    rotated=[]
    for k,b in enumerate(m.structured_blocks):
        a=copy.copy(b);a['node_ids']=np.rot90(b['node_ids'],k)
        a['cell_ids']=np.rot90(b['cell_ids'],k);rotated.append(a)
    merged=merge_outer_blocks(rotated)
    assert len(merged)==1
    finalize_blocks(m,merged)
    assert (cell_quality(m)['det']>0).all()


def test_outer_merging_never_merges_wall_blocks_or_partial_sides():
    m=tensor_refine(rectangle_mesh(2,2),2);initial=m.structured_blocks
    wall=dict(kind='wall',body=0,node_ids=np.vstack((initial[0]['node_ids'],initial[2]['node_ids'][1:])),
              cell_ids=np.vstack((initial[0]['cell_ids'],initial[2]['cell_ids'])))
    # Two right-hand patches merge with each other; the wall block is unchanged.
    result=merge_outer_blocks([wall,initial[1],initial[3]])
    assert len(result)==2 and result[0]['kind']=='wall'
    np.testing.assert_array_equal(result[0]['node_ids'],wall['node_ids'])
    finalize_blocks(m,result)
    # An outer tall patch cannot match only half of another block's side.
    tall=copy.copy(wall);tall.update(kind='outer',body=-1)
    blocked=copy.copy(initial[3]);blocked.update(kind='wall',body=0)
    assert len(merge_outer_blocks([tall,initial[1],blocked]))==3


@pytest.mark.parametrize('max_aspect,max_cells',[(1.,512),(8.,4),(2.,16)])
def test_outer_merging_obeys_logical_aspect_and_cell_limits(max_aspect,max_cells):
    m=tensor_refine(rectangle_mesh(6,2),2)
    result=merge_outer_blocks(m.structured_blocks,max_aspect=max_aspect,max_cells=max_cells)
    for block in result:
        nj,ni=block['cell_ids'].shape
        assert ni*nj<=max_cells and max(ni/nj,nj/ni)<=max_aspect
    finalize_blocks(m,result)
    assert m.n_cells==48


def test_thin_translated_cells_have_stable_moments_after_both_refinement_stages():
    seed=rectangle_mesh(2,2)
    seed.nodes=seed.nodes*np.array([1.,1e-8])+np.array([.97,.13])
    macro,_=build_macro_mesh(seed)
    fine=tensor_refine(macro,2)
    finalize_blocks(fine,fine.structured_blocks)
    assert np.isfinite(fine.centroid).all() and (fine.volume>0).all()
    assert fine.volume.sum()==pytest.approx(4e-8,rel=1e-8)
