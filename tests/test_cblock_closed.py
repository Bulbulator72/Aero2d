"""Geometry, first wall height, topology and quality for finite/coved trailing ends."""
import numpy as np
import pytest

from aero2d.geometry import naca4, repanel, Airfoil
from aero2d.cblock import _closed_wall_needed, c_block
from aero2d._cblock_closed import closed_block, _segments_cross
from aero2d.rans_mesh import _connectivity, cell_quality


def wall(cove=False):
    af = naca4('0012', 81)
    mask = af.x <= .8
    p = np.column_stack([af.x[mask], af.y[mask]])
    if cove:
        radius = .5 * (p[0, 1] - p[-1, 1])
        theta = np.linspace(-np.pi/2, -3*np.pi/2, 33)[1:-1]
        arc = np.column_stack([p[0, 0] + radius*np.cos(theta), radius*np.sin(theta)])
        p = np.vstack([p, arc])
    return p


@pytest.mark.parametrize('code', ['0012','2412','0036','0050'])
def test_normal_sharp_tips_keep_the_existing_c_grid(code):
    af = naca4(code, 81)
    assert not _closed_wall_needed(af.x[:-1], af.y[:-1])


@pytest.mark.parametrize('cove', [False, True])
def test_finite_tail_classification_is_cyclic(cove):
    p = wall(cove)
    for shift in (0, 3, len(p)//2):
        q = np.roll(p, shift, axis=0)
        assert _closed_wall_needed(q[:, 0], q[:, 1])


@pytest.mark.parametrize('cove', [False, True])
@pytest.mark.parametrize('first_height', [2e-5, 4.3e-6])
def test_closed_block_preserves_geometry_and_first_height(cove, first_height):
    p = wall(cove);original = p.copy()
    block = closed_block(p[:, 0],p[:, 1],first_height,1.15,.006,.002)
    np.testing.assert_array_equal(p, original)
    assert block['closed_wall']
    points = block['nodes'][:len(block['wall'])]
    for vertex in original:
        assert np.min(np.linalg.norm(points-vertex,axis=1)) < 1e-14
    # Every new wall midpoint stays on the original polygon, including its cove.
    from aero2d.cblock import _seg_dist
    segments = np.stack([original,np.roll(original,-1,axis=0)],axis=1)
    middle = .5*(points+np.roll(points,-1,axis=0))
    assert np.max(_seg_dist(middle,segments)) < 1e-13
    # Check the actual first-layer edges, independently of reported statistics.
    count = len(points);new = block['nodes']
    owners = {}
    for cell in list(block['quads']) + list(block['triangles']):
        for i,j in zip(cell,np.roll(cell,-1)):
            owners.setdefault(tuple(sorted((int(i),int(j)))),[]).append(cell)
    for i,j in block['wall']:
        edge = new[j]-new[i];normal = np.array([edge[1],-edge[0]])/np.linalg.norm(edge)
        cell, = owners[tuple(sorted((i,j)))]
        top = [k for k in cell if k >= count]
        assert len(top)==2
        heights = np.abs((new[top]-new[i])@normal)
        np.testing.assert_allclose(heights, first_height,rtol=2e-8,atol=1e-14)
    boundary = {tuple(sorted(e)) for e in block['wall']}
    boundary |= {tuple(sorted((a,b))) for a,b in zip(block['outline'],np.roll(block['outline'],-1))}
    assert {e for e,v in owners.items() if len(v)==1} == boundary
    assert all(len(v) in (1,2) for v in owners.values())
    cells = [list(q) for q in block['quads']] + [list(q) for q in block['triangles']]
    mesh = _connectivity(new,cells,{tuple(sorted(e)):0 for e in block['wall']},
                         boundary-{tuple(sorted(e)) for e in block['wall']},[Airfoil(original[:,0],original[:,1])])
    quality = cell_quality(mesh)
    assert quality['quality'].min() >= .3
    assert quality['angle'].min() >= 18.
    assert quality['vol_ratio'].max() <= 20.
    assert (mesh.volume>0).all()


def test_failed_closed_layer_keeps_legacy_block(monkeypatch):
    from aero2d import _cblock_closed
    def reject(*args,**kwargs):raise ValueError('test unavailable clearance')
    monkeypatch.setattr(_cblock_closed,'closed_block',reject)
    af=naca4('0012',61,closed_te=False)
    b=c_block(af.x,af.y,2e-5,1.2,.006,.003,.3)
    assert not b.get('closed_wall')
    assert 'test unavailable clearance' in b['closed_wall_fallback']
    assert len(b['quads'])>0


def test_blunt_lips_grade_outer_rows_without_moving_first_row(monkeypatch):
    from aero2d import _cblock_closed

    profile = repanel(naca4('0012', 100, closed_te=False), 100, keep_frame=True)
    args = (profile.x, profile.y, 4.46e-6, 1.2, .003, .001)
    block = closed_block(*args)
    with monkeypatch.context() as legacy:
        legacy.setattr(_cblock_closed, '_blunt_lip_weights',
                       lambda points, corners, thickness: np.zeros(len(points)))
        original = closed_block(*args)

    assert original['stats']['internal_volume_change'] > 5
    assert block['stats']['internal_volume_change'] < 5
    assert block['stats']['min_quality'] >= .5
    assert block['layers'] == original['layers']
    np.testing.assert_array_equal(block['quads'], original['quads'])
    first_two_rings = len(block['wall']) + len(block['outline'])
    np.testing.assert_array_equal(block['nodes'][:first_two_rings], original['nodes'][:first_two_rings])


def test_intersection_guards_detect_crossing_contact_and_overlap():
    assert _segments_cross(np.array([[0.,0.],[1.,1.],[0.,1.],[1.,0.]]))
    assert not _segments_cross(np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]]))
    assert _segments_cross(np.array([[0.,0.],[1.,0.],[.5,0.],[.5,1.]]))


@pytest.mark.parametrize('bad', [0.,-1.,float('nan'),float('inf')])
def test_invalid_first_height_rejected(bad):
    p=wall()
    with pytest.raises(ValueError):closed_block(p[:,0],p[:,1],bad,1.15,.006,.002)


def test_input_self_intersection_rejected():
    p=np.array([[0.,0.],[1.,1.],[0.,1.],[1.,0.]])
    with pytest.raises(ValueError):closed_block(p[:,0],p[:,1],2e-5,1.15,.006,.002)


def test_mesh_rejects_three_cells_on_one_edge():
    p=np.array([[0.,0.],[1.,0.],[0.,1.],[0.,-1.],[.5,2.]])
    with pytest.raises(RuntimeError,match='больше двух'):
        _connectivity(p,[[0,1,2],[1,0,3],[0,1,4]],{},set(),[])
