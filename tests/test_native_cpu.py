"""Native float64 ILU versus the NumPy reference, including permutations/fill."""
import numpy as np
import pytest

from aero2d import _native_cpu
from aero2d.bilu import BlockILU0, NativeBlockILU, block_ilu_type


def grid_blocks(k, permuted):
    rng = np.random.default_rng(2026 + k)
    width, height = 9, 8
    n = width * height
    pairs = set()
    for i in range(n):
        pairs.add((i, i))
        for j in (i - width, i + width):
            if 0 <= j < n:
                pairs.add((i, j))
        for j in (i - 1, i + 1):
            if 0 <= j < n and j // width == i // width:
                pairs.add((i, j))
    pairs = np.array(sorted(pairs))
    rows, cols = pairs.T
    blocks = rng.normal(size=(len(rows), k, k)) * .12
    blocks[rows == cols] += 5 * np.eye(k)
    perm = rng.permutation(n) if permuted else np.arange(n)
    return n, rows, cols, blocks, perm


@pytest.mark.parametrize("k", [5, 6, 7])
@pytest.mark.parametrize("fill", [0, 1, 2, 3])
@pytest.mark.parametrize("permuted", [False, True])
def test_native_matches_reference_factors_and_solve(k, fill, permuted):
    if _native_cpu.get_native() is None:
        pytest.skip("optional native CPU library unavailable")
    n, rows, cols, blocks, perm = grid_blocks(k, permuted)
    reference = BlockILU0(n, rows, cols, k=k, perm=perm, fill=fill).factor(blocks)
    native = NativeBlockILU(n, rows, cols, k=k, perm=perm, fill=fill).factor(blocks)
    for name in ("r", "c", "diag", "src_pos"):
        np.testing.assert_array_equal(getattr(native, name), getattr(reference, name))
    np.testing.assert_allclose(native.B, reference.B, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(native.invU, reference.invU, rtol=1e-11, atol=1e-13)
    rhs = np.random.default_rng(7).normal(size=n*k)
    np.testing.assert_allclose(native.solve(rhs), reference.solve(rhs), rtol=1e-11, atol=1e-13)
    # Refactor and a non-contiguous right-hand side must also work.
    native.factor(blocks * 1.1)
    reference.factor(blocks * 1.1)
    np.testing.assert_allclose(native.solve(np.repeat(rhs, 2)[::2]), reference.solve(rhs),
                               rtol=1e-11, atol=1e-13)


def test_native_backend_is_opt_in(monkeypatch):
    def unexpected():
        raise AssertionError("disabled backend must not load a library")
    monkeypatch.setattr(_native_cpu, "get_native", unexpected)
    assert block_ilu_type(5) is BlockILU0
    assert block_ilu_type(8, native=True) is BlockILU0


def test_native_partial_pivoting_and_singular_diagonal():
    if _native_cpu.get_native() is None:
        pytest.skip("optional native CPU library unavailable")
    ilu = NativeBlockILU(1, [0], [0], k=5)
    A = np.eye(5)[[2, 4, 0, 1, 3]]
    ilu.factor(A[None])
    rhs = np.arange(5, dtype=float)
    np.testing.assert_allclose(ilu.solve(rhs), np.linalg.solve(A, rhs), atol=1e-14)
    with pytest.raises(np.linalg.LinAlgError):
        ilu.factor(np.zeros((1, 5, 5)))
    # Preserve the old driver's finite-value check and CFL recovery path.
    ilu.factor(np.full((1, 5, 5), np.nan))
    assert np.isnan(ilu.invU).all()


@pytest.mark.parametrize("failure", ["disabled", "missing", "self_check", "arm", "x86"])
def test_optional_library_failure_falls_back(monkeypatch, failure):
    _native_cpu.get_native.cache_clear()
    with monkeypatch.context() as patch:
        if failure == "disabled":
            patch.setenv("AERO2D_NATIVE_CPU", "0")
        elif failure == "missing":
            def missing(*args):
                raise OSError("missing test library")
            patch.setattr(_native_cpu, "NativeCPU", missing)
        elif failure in ("arm", "x86"):
            patch.setattr(_native_cpu.platform, "machine", lambda: "aarch64" if failure == "arm" else "x86")
        else:
            def invalid(self):
                raise RuntimeError("numerical self-check failed")
            patch.setattr(_native_cpu.NativeCPU, "self_check", invalid)
        ilu = block_ilu_type(5, native=True)(1, [0], [0], k=5)
        assert type(ilu) is BlockILU0
        status = _native_cpu.native_status()
        assert status["backend"] == "numpy" and "self_check" not in status
        np.testing.assert_allclose(ilu.factor(np.eye(5)[None]).solve(np.ones(5)), np.ones(5))
    _native_cpu.get_native.cache_clear()


def test_invalid_diagonal_and_permutation_are_rejected_before_native_calls():
    if _native_cpu.get_native() is None:
        pytest.skip("optional native CPU library unavailable")
    with pytest.raises(ValueError, match="diagonal"):
        NativeBlockILU(2, [0, 0, 1], [0, 1, 0], perm=np.arange(2))
    with pytest.raises(ValueError, match="permutation"):
        NativeBlockILU(2, [0, 1], [0, 1], perm=np.array([0, 0]))
