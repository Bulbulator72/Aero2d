"""One steady RANS point for the GMRES retry comparison. See docs/gmres-ilu-2026-12-14.md."""
import argparse
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from aero2d.geometry import naca4
from aero2d.rans import RansControl, RansSolver, mesh_for
from aero2d.rans_mesh import Mesh, MeshOptions

ALPHA, MACH, RE = 2.0, 0.15, 1e6


def make_solver(mesh):
    solver = RansSolver(mesh, MACH, RE)
    solver.turb_model = "sa"
    solver.lam_xtr = (0.1, 0.1)
    solver.native_ilu = True
    solver.prec_fill = 3
    solver.cfl_mode = "fixed"
    return solver


def prepare(path):
    opts = MeshOptions(n_surface=32, yplus=2, ratio=1.35, far_radius=10, far_size=4,
                       near_size=0.020, growth=0.4, wake_refine=False)
    mesh = mesh_for([naca4("0012", 45)], ALPHA, RE, opts=opts)
    solver = make_solver(mesh)
    w = np.tile(solver.freestream(ALPHA), (solver.nc, 1))
    w[:, 1:3] *= np.clip(solver.wall_d / (0.02 * solver.chord), 0, 1)[:, None]
    q0 = np.asarray(solver.cons(solver.jnp.asarray(w)))
    # Store mixed triangles and quads as numeric arrays, without pickle.
    arrays = {f.name: getattr(mesh, f.name) for f in fields(Mesh) if f.name != "cells"}
    with path.open("xb") as stream:
        np.savez(stream, **arrays, vertices=np.concatenate(mesh.cells),
                 sizes=[len(c) for c in mesh.cells], q0=q0)


def run(path, gmres_iter, variant="standard", *, capture=None):
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    q0 = arrays.pop("q0")
    cells = np.split(arrays.pop("vertices"), np.cumsum(arrays.pop("sizes"))[:-1])
    solver = make_solver(Mesh(cells=cells, **arrays))
    if variant in ("lag", "refresh"):
        solver.prec_lag = 3
    if variant == "refresh":
        solver.prec_refresh_steps = 5
    solver.prec_wall_lines = variant == "lines"
    samples = {}
    summary = {}

    def monitor(message):
        if capture is not None:
            capture.append(message)
        if "timing_summary" in message:
            summary.update(message["timing_summary"])
        timing = message.get("timing", summary)
        last = timing.get("linear_last")
        if last:
            samples[last["attempt"]] = last

    # Discard the warm-up field. solve() restarts CFL, ILU factors and histories.
    solver.solve(ALPHA, Q0=q0.copy(), max_iter=2, gmres_iter=gmres_iter)
    control = RansControl(timing=True, monitor=monitor)
    start = perf_counter()
    result = solver.solve(ALPHA, Q0=q0.copy(), max_iter=130, gmres_iter=gmres_iter, control=control)
    elapsed = perf_counter() - start
    retries = [s for s in samples.values() if s["retried"]]
    return dict(variant=variant, costs=summary.get("costs"), input_sha256=sha256(path.read_bytes()).hexdigest(),
                state_sha256=sha256(result.state.tobytes()).hexdigest(),
                cells=solver.nc, backend=summary["ilu_backend"], gmres_limit=gmres_iter,
                attempts=summary["completed"], accepted=summary["accepted_steps"],
                linear_solves=len(samples), gmres_steps=sum(s["steps"] for s in samples.values()),
                retry_attempts=[s["attempt"] for s in retries],
                retry_steps=sum(s["retry_steps"] for s in retries),
                median_seconds=summary["median_seconds"], elapsed_seconds=elapsed,
                outcome=result.outcome.value, cl=result.cl, cd=result.cd,
                relative_residual=result.history["final_rn"] / result.history["r_fs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--prepare", action="store_true", help="write the common mesh and initial state")
    parser.add_argument("--gmres-iter", type=int, default=6, help="stress case 6, standard limit 60")
    parser.add_argument("--variant", choices=["standard", "lag", "refresh", "lines"], default="standard")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.case)
    else:
        print(json.dumps(run(args.case, args.gmres_iter, args.variant), indent=2))
