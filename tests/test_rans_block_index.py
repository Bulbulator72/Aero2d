"""Tensor-stencil assembly with the usual interface and boundary fluxes."""

import numpy as np
import pytest

from aero2d._structured_refine import finalize_blocks
from aero2d.rans_block_index import block_face_index
from tests.test_structured_refine import rectangle_mesh


def two_blocks():
    mesh = rectangle_mesh(4, 3)
    nodes = np.arange(20).reshape(4, 5)
    cells = np.arange(12).reshape(3, 4)
    blocks = [dict(name='Left', kind='outer', node_ids=nodes[:, :3], cell_ids=cells[:, :2]),
              dict(name='Right', kind='outer', node_ids=nodes[:, 2:], cell_ids=cells[:, 2:])]
    finalize_blocks(mesh, blocks)
    mesh.structured = True
    return mesh


def test_block_index_accounts_for_every_internal_face_and_interface():
    mesh = two_blocks()
    left, right = mesh.face_cells[mesh.face_tag == 0].T
    ids, signs, interfaces = block_face_index(mesh, left, right)
    assert len(interfaces) == 3
    face_values = np.arange(1, len(left)+1, dtype=int)
    packed = np.r_[face_values, 0][ids]
    actual = np.sum(packed * signs, axis=1)
    np.add.at(actual, left[interfaces], face_values[interfaces])
    np.add.at(actual, right[interfaces], -face_values[interfaces])
    expected = np.zeros(mesh.n_cells, dtype=int)
    np.add.at(expected, left, face_values)
    np.add.at(expected, right, -face_values)
    np.testing.assert_array_equal(actual, expected)
    assert actual.sum() == 0


def test_stale_tensor_metadata_uses_regular_face_path():
    mesh = two_blocks()
    left, right = mesh.face_cells[mesh.face_tag == 0].T
    mesh.structured_blocks[0]['node_ids'][1, 1] = 19
    assert block_face_index(mesh, left, right) is None


@pytest.mark.parametrize('model', ['sa', 'sa-rc', 'sst', 'sa-aft'])
def test_tensor_residual_and_linearization_match_on_two_blocks(model):
    pytest.importorskip('jax')
    from aero2d.rans import RansSolver

    mesh = two_blocks()
    old, block = [RansSolver(mesh, .2, 1e6, structured_kernel=mode) for mode in (False, True)]
    assert block.structured_kernel and not old.structured_kernel
    for solver in (old, block):
        solver.turb_model = model
    jnp = old.jnp
    inlet = jnp.asarray(old.freestream(3.))
    w = np.tile(np.asarray(inlet), (mesh.n_cells, 1))
    w[:, 0] += .002*np.sin(mesh.centroid[:, 0])
    w[:, 3] += .001*np.cos(mesh.centroid[:, 1])
    q = old.cons(jnp.asarray(w))
    dq = jnp.asarray(np.random.default_rng(10).normal(size=q.shape)*.001)
    functions = [s._fns() for s in (old, block)]
    phi = functions[0]['phi'](q)
    for name, args in (('res1', (q, inlet, 0.)), ('res2', (q, inlet, 0., phi)),
                       ('jvp2', (q, dq, inlet, 0., phi)), ('grad', (jnp.asarray(w),))):
        a, b = [f[name](*args) for f in functions]
        np.testing.assert_allclose(b, a, rtol=2e-10, atol=2e-12)
    cache = functions[1]
    block.structured_kernel = False
    assert not block.structured_kernel
    assert cache is not block._fns()
    block.structured_kernel = True
    assert cache is block._fns()
