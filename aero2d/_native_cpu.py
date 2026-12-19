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

    def prepare_parallel(self, ilu, threads):
        index = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags="C_CONTIGUOUS")
        i64, integer = ctypes.c_int64, ctypes.c_int
        team = self._lib.aero2d_ilu_team_size
        team.argtypes, team.restype = [integer], integer
        threads = int(team(threads))
        if threads < 1:
            raise ValueError("CPU ILU thread team could not be created")
        levels = self._lib.aero2d_ilu_levels
        levels.argtypes = [i64, integer] + [index] * 7
        levels.restype = integer
        self._factor_parallel = self._lib.aero2d_ilu_factor_parallel
        self._factor_parallel.argtypes = self._factor.argtypes + [integer, integer, index, index]
        self._factor_parallel.restype = i64
        self._solve_parallel = self._lib.aero2d_ilu_solve_parallel
        self._solve_parallel.argtypes = self._solve.argtypes[1:] + [integer] * 3 + [index] * 4
        self._solve_parallel.restype = None
        # All source insertions in the parallel factor must have distinct targets.
        if threads >= 4 and np.unique(ilu.src_pos).size != ilu.src_pos.size:
            raise ValueError("parallel CPU ILU requires distinct source block indices")
        schedule = []
        for upper in (0, 1):
            rows = np.empty(ilu.n, np.int64)
            offsets = np.zeros(ilu.n + 1, np.int64)
            count = levels(ilu.n, upper, ilu.row_ptr, ilu.c, ilu.diag, np.empty_like(rows),
                           rows, offsets, np.empty_like(rows))
            if count <= 0 or offsets[count] != ilu.n:
                raise ValueError("failed to construct CPU ILU dependency levels")
            schedule.append((count, rows, offsets[:count+1].copy()))
        return (threads, *schedule)

    def factor(self, ilu, blocks):
        source = np.ascontiguousarray(blocks, dtype=np.float64)
        if source.shape != (ilu.nnz_orig, ilu.k, ilu.k):
            raise ValueError("ILU blocks have an unexpected shape")
        B = np.empty((len(ilu.r), ilu.k, ilu.k), dtype=np.float64)
        inv = np.empty((ilu.n, ilu.k, ilu.k), dtype=np.float64)
        args = (ilu.n, ilu.k, len(ilu.r), ilu.row_ptr, ilu.c, ilu.diag,
                ilu.nnz_orig, ilu.src_pos, source, B, inv)
        schedule = getattr(ilu, "parallel_schedule", None)
        # The two-thread factor was slower in the large-mesh probe; keep its
        # original serial factorization and still parallelize triangular applies.
        if schedule and schedule[0] >= 4:
            threads, lo, _ = schedule
            bad = self._factor_parallel(*args, threads, *lo)
        else:
            bad = self._factor(*args)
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
        args = (ilu.k, ilu.row_ptr, ilu.c, ilu.diag, ilu.perm,
                ilu.B, ilu.invU, rhs, workspace, out)
        schedule = getattr(ilu, "parallel_schedule", None)
        if schedule and schedule[0] > 1:
            threads, (nl, lrows, lptr), (nu, urows, uptr) = schedule
            self._solve_parallel(*args, threads, nl, nu, lrows, lptr, urows, uptr)
        else:
            self._solve(ilu.n, *args)
        return out

    def self_check(self, *, parallel=False):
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
            if parallel:
                ilu.parallel_schedule = self.prepare_parallel(ilu, 4)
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

@lru_cache(maxsize=1)
def get_parallel_native():
    """Optional separate binary: existing single-thread runtime is untouched."""
    if os.environ.get("AERO2D_NATIVE_CPU", "auto").strip().lower() in ("0", "off", "false", "numpy"):
        raise RuntimeError("Нативный ILU отключён переменной AERO2D_NATIVE_CPU.")
    if platform.machine().lower() not in ("x86_64", "amd64") or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise RuntimeError("Потоки нативного ILU требуют x86-64.")
    name = {"Windows": "aero2d_cpu_parallel.dll", "Linux": "libaero2d_cpu_parallel.so"}.get(platform.system())
    try:
        if name is None:
            raise RuntimeError("unsupported platform")
        kernels = NativeCPU(Path(__file__).resolve().parent / "data" / "native" / name)
        for symbol in ("aero2d_ilu_team_size", "aero2d_ilu_levels", "aero2d_ilu_factor_parallel", "aero2d_ilu_solve_parallel"):
            getattr(kernels._lib, symbol)
        kernels.self_check(parallel=True)
        return kernels
    except (OSError, AttributeError, ValueError, RuntimeError) as exc:
        raise RuntimeError("Параллельный нативный ILU недоступен; выберите 1 поток. " + str(exc)) from exc
