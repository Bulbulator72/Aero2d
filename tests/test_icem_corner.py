"""Only explicit source corner-fan patches may use a one-cell tensor grid."""
import numpy as np
import pytest
from aero2d._structured_refine import finalize_blocks
from tests.test_structured_refine import rectangle_mesh

def block(kind='corner_layer'):
    return dict(kind=kind,node_ids=np.array([[0,1],[2,3]]),cell_ids=np.array([[0]]))

def test_existing_minimum_block_size_stays_strict_by_default():
    with pytest.raises(ValueError,match='логические индексы'):
        finalize_blocks(rectangle_mesh(1,1),[block()])

@pytest.mark.parametrize('kind',['outer','c_layer','closed_outer','not_a_corner'])
def test_new_opt_in_does_not_allow_single_cell_exterior_blocks(kind):
    with pytest.raises(ValueError,match='логические индексы'):
        finalize_blocks(rectangle_mesh(1,1),[block(kind)],allow_corner_blocks=True)

def test_explicit_corner_patch_retains_boundary_and_cell_ownership():
    m=rectangle_mesh(1,1);before=m.nodes.copy()
    finalize_blocks(m,[block()],allow_corner_blocks=True)
    np.testing.assert_array_equal(m.nodes,before)
    np.testing.assert_array_equal(m.cell_block,[0])
    assert m.structured_blocks[0]['ni']==m.structured_blocks[0]['nj']==1
    assert sum(len(b['face_ids']) for b in m.structured_boundaries)==4

def test_duplicate_ownership_is_still_rejected_for_corner_patches():
    with pytest.raises(ValueError,match='нескольким блокам'):
        finalize_blocks(rectangle_mesh(1,1),[block(),block()],allow_corner_blocks=True)
