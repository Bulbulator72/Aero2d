"""Optional packaged CPU kernels. Loading and verification require no compiler.

Failure to load or pass the small numerical self-check keeps the existing ILU
backend. AERO2D_NATIVE_CPU=0 disables the optional kernels.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import platform

import numpy as np

_STATUS = {"backend": "numpy", "reason": "not checked"}


class NativeCPU:
    def __init__(self, path):
        lib = ctypes.CDLL(str(path))
        lib.aero2d_cpu_abi.argtypes = []
        lib.aero2d_cpu_abi.restype = ctypes.c_int
        if lib.aero2d_cpu_abi() != 1:
            raise RuntimeError("unsupported native CPU ABI")
        index = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags="C_CONTIGUOUS")
        values = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        i64, integer = ctypes.c_int64, ctypes.c_int
        self._factor = lib.aero2d_ilu_factor
        self._factor.argtypes = [i64, integer, i64, index, index, index, i64, index, values, values, values]
        self._factor.restype = i64
        self._solve = lib.aero2d_ilu_solve
        self._solve.argtypes = [i64, integer, index, index, index, index, values, values, values, values, values]
        self._solve.restype = None
        self.path = str(path)
        self._lib = lib

    def factor(self, ilu, blocks):
        source = np.ascontiguousarray(blocks, dtype=np.float64)
        if source.shape != (ilu.nnz_orig, ilu.k, ilu.k):
            raise ValueError("ILU blocks have an unexpected shape")
        B = np.empty((len(ilu.r), ilu.k, ilu.k), dtype=np.float64)
        inv = np.empty((ilu.n, ilu.k, ilu.k), dtype=np.float64)
        bad = self._factor(ilu.n, ilu.k, len(ilu.r), ilu.row_ptr, ilu.c, ilu.diag,
                           ilu.nnz_orig, ilu.src_pos, source, B, inv)
        if bad:
            raise np.linalg.LinAlgError(f"singular ILU diagonal block {bad - 1}")
        return B, inv

    def solve(self, ilu, b):
        rhs = np.ascontiguousarray(b, dtype=np.float64).reshape(-1)
        if rhs.size != ilu.n * ilu.k:
            raise ValueError("ILU right-hand side has an unexpected size")
        if ilu.B is None:
            raise ValueError("ILU has not been factored")
        workspace = np.empty((ilu.n, ilu.k), dtype=np.float64)
        out = np.empty(ilu.n * ilu.k, dtype=np.float64)
        self._solve(ilu.n, ilu.k, ilu.row_ptr, ilu.c, ilu.diag, ilu.perm,
                    ilu.B, ilu.invU, rhs, workspace, out)
        return out

    def self_check(self):
        """Full small matrices with permutation; covers SA/SST/AFT block sizes."""
        from types import SimpleNamespace
        rng = np.random.default_rng(731)
        for k in (5, 6, 7):
            n = 3
            perm = np.array([2, 0, 1], dtype=np.int64)
            inv = np.argsort(perm)
            row, col = np.repeat(np.arange(n), n), np.tile(np.arange(n), n)
            blocks = rng.normal(size=(n*n, k, k)) * .1
            blocks[row == col] += 4 * np.eye(k)
            ilu = SimpleNamespace(n=n, k=k, perm=perm, nnz_orig=n*n,
                                  r=row.astype(np.int64), c=col.astype(np.int64),
                                  row_ptr=np.arange(0, n*n+1, n, dtype=np.int64),
                                  diag=np.arange(n, dtype=np.int64)*(n+1),
                                  src_pos=(inv[row]*n+inv[col]).astype(np.int64))
            ilu.B, ilu.invU = self.factor(ilu, blocks)
            matrix = blocks.reshape(n, n, k, k).transpose(0, 2, 1, 3).reshape(n*k, n*k)
            expected = rng.normal(size=n*k)
            actual = self.solve(ilu, matrix @ expected)
            if not np.allclose(actual, expected, rtol=1e-11, atol=1e-11):
                raise RuntimeError("native CPU numerical self-check failed")


@lru_cache(maxsize=1)
def get_native():
    _STATUS.clear()
    _STATUS.update(backend="numpy", reason="not checked")
    if os.environ.get("AERO2D_NATIVE_CPU", "auto").strip().lower() in ("0", "off", "false", "numpy"):
        _STATUS.update(backend="numpy", reason="disabled by AERO2D_NATIVE_CPU")
        return None
    if platform.machine().lower() not in ("x86_64", "amd64") or ctypes.sizeof(ctypes.c_void_p) != 8:
        _STATUS.update(backend="numpy", reason="native CPU kernels require x86-64")
        return None
    filename = {"Windows": "aero2d_cpu.dll", "Linux": "libaero2d_cpu.so"}.get(platform.system())
    if filename is None:
        _STATUS.update(backend="numpy", reason="native CPU kernels unavailable on this OS")
        return None
    path = Path(__file__).resolve().parent / "data" / "native" / filename
    try:
        kernels = NativeCPU(path)
        kernels.self_check()
    except (OSError, AttributeError, ValueError, RuntimeError) as error:
        _STATUS.update(backend="numpy", reason=str(error))
        return None
    _STATUS.clear()
    _STATUS.update(backend="native-float64", library=str(path), self_check="passed")
    return kernels


def native_status():
    get_native()
    return dict(_STATUS)
