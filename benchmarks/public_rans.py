"""One public point per case. Run from repository root with python -m benchmarks.public_rans."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from aero2d import __version__
from aero2d.controls import deflect
from aero2d.core import control_hinges
from aero2d.geometry import load_airfoil, naca4
from aero2d.multi import load_multi
from aero2d.rans import RansControl, RansSolver, mesh_for, ncrit_from_tu, viscous_transition_table
from aero2d.rans_mesh import MeshOptions
from benchmarks import gaw1_fowler as gaw

DATA = Path(__file__).parent / "data"
CASES = ("tmr", "nlf", "nlr", "gaw30", "gaw40", "hinge")


def case(name):
    if name == "tmr":
        return [naca4("0012", 200, scaled_te=True)], 0., 6e6, .15, {"cl": 0., "cd": .00819}
    if name == "nlf":
        directory = DATA / "nlf0416"
        ref = json.loads((directory / "exp_re4e6.json").read_text(encoding="utf-8"))
        cl = dict(ref["alpha_cl"])[0]
        return [load_airfoil(directory / "nlf0416_coord.dat", 160)], 0., 4e6, .1, {
            "cl": cl, "cd": dict(ref["cl_cd"])[cl]}
    if name == "nlr":
        return load_multi(DATA / "nlr7301/nlr7301_gap13.dat"), 6., 2.51e6, .185, {"cl": 2.416, "cd": .0229}
    if name in ("gaw30", "gaw40"):
        delta = int(name[-2:])
        angles, lifts = gaw.EXP_CL[delta].T
        return gaw.configuration(delta, 140, 70), 0., gaw.RE, gaw.MACH, {"cl": float(np.interp(0., angles, lifts))}
    if name == "hinge":
        return [deflect(naca4("0009", 90), .70, 10.)], 0., 1.43e6, .1, {"cl": .60, "ch": -.12}
    raise ValueError(name)


class ReferenceSolver(RansSolver):
    """GA(W)-1 trips only the main element. NLR positions are global x/c, not flap x/c."""
    def laminar_mask(self):
        if self.lam_xtr is None or self.case_name not in ("nlr", "gaw30", "gaw40"):
            return super().laminar_mask()
        _, upper, near = self._wall_chord()
        x = self._wall_q[:, 0]
        main = x < np.where(upper, *self.lam_xtr)
        flap = ((~upper) | (x < 1.072)) if self.case_name == "nlr" else False
        return near & np.where(self._wall_b == 0, main, flap)


def unsteady_summary(run, expected):
    n = len(run["t"])
    start = n // 2
    converged = np.asarray(run["sub_converged"], bool)
    out = dict(status=run["status"], dt=run["dt"], physical_steps=n, inner_converged=int(converged.sum()),
               complete=bool(n == expected and converged.all() and run["status"] == "готово"))
    if n >= 2:
        out["start_t"] = float(run["t"][start])
        out["end_t"] = float(run["t"][-1])
        out["mean"] = {k: float(np.mean(run[k][start:])) for k in ("cl", "cd", "cm")}
        out["std"] = {k: float(np.std(run[k][start:])) for k in ("cl", "cd", "cm")}
    return out


def evaluate(name, dest, fine=False, smoke=False, unsteady=False, pilot=False):
    elements, angle, re, mach, reference = case(name)
    opts = MeshOptions(n_surface=80 if fine else 45, yplus=1, ratio=1.22 if fine else 1.30,
                       near_size=.006 if fine else .012, growth=.28 if fine else .4,
                       far_radius=20., far_size=3., wake_refine=False, layer_count=24 if fine else 14)
    if pilot:
        if name != "tmr":
            raise ValueError("The reduced grid pair is only defined for TMR")
        opts = MeshOptions(n_surface=45 if fine else 32, yplus=1 if fine else 2, ratio=1.30 if fine else 1.35,
                           near_size=.014 if fine else .020, far_radius=10., far_size=4., growth=.4,
                           wake_refine=False)
    mesh = mesh_for(elements, angle, re, chord=1., opts=opts)
    solver = ReferenceSolver(mesh, mach, re, chord=1.)
    solver.case_name = name
    solver.native_ilu = True
    if name == "hinge":
        solver.hinges = control_hinges(dict(hinge=(.7, 0.), x_hinge=.7, deflection=10.))
    elif name == "nlf":
        table = viscous_transition_table(elements[0], [angle], re, ncrit_from_tu(.15), mach)
        if angle not in table:
            raise ValueError("NLF transition calculation failed")
        solver.lam_xtr = table[angle]
    elif name.startswith("gaw"):
        solver.lam_xtr = (gaw.XTR, gaw.XTR)
    elif name == "nlr":
        solver.lam_xtr = (.0335, .655)
    dest.mkdir(parents=True, exist_ok=False)
    arrays = {f"contour_{i}": np.column_stack([e.x, e.y]) for i, e in enumerate(elements)}
    np.savez_compressed(dest / "mesh.npz", **arrays, nodes=mesh.nodes, vertices=np.concatenate(mesh.cells),
                        sizes=[len(c) for c in mesh.cells], face_nodes=mesh.face_nodes, tags=mesh.face_tag,
                        bodies=mesh.face_body)
    stages = []

    def monitor(info):
        if "timing_summary" in info:
            stages.append(info["timing_summary"])

    initial = None
    if pilot:
        w = np.tile(solver.freestream(angle), (solver.nc, 1))
        w[:, 1:3] *= np.clip(solver.wall_d / (.02 * solver.chord), 0., 1.)[:, None]
        initial = np.asarray(solver.cons(solver.jnp.asarray(w)))
        np.save(dest/"initial.npy", initial)
    setup = dict(name=name, version=__version__, system=platform.system(), alpha=angle, re=re, mach=mach, chord=1.,
                 model=solver.turb_model, main_transition=solver.lam_xtr, hinges=solver.hinges,
                 grid=asdict(opts), cells=mesh.n_cells, start="wall-ramp-0.02c" if pilot else "cold", fine=fine,
                 convergence=asdict(solver.conv), cfl=[solver.cfl_mode, solver.cfl_start, solver.cfl_limit, solver.cfl_growth],
                 ilu_fill=solver.prec_fill, gmres_tol=solver.gmres_tol, gmres_limit=60,
                 flap_transition="upper x=1.072, lower laminar" if name=="nlr" else "turbulent" if name.startswith("gaw") else None,
                 max_iter=110 if smoke else 400, reference=reference)
    print(name, mesh.n_cells, solver.lam_xtr, flush=True)
    t0 = perf_counter()
    result = solver.solve(angle, Q0=initial, max_iter=setup["max_iter"], control=RansControl(monitor, timing=True))
    elapsed = perf_counter() - t0
    values = {k: float(getattr(result, k)) for k in ("cl", "cd", "cm")}
    if solver.hinges:
        values["ch"] = float(result.hinge_moments[0])
    np.save(dest/"steady.npy", result.state, allow_pickle=False)
    h = result.history
    delta = ({k: values[k]-v for k, v in reference.items()}
             if result.outcome.value == "converged" else None)
    row = dict(setup, outcome=result.outcome.value, seconds=elapsed, coefficients=values, stages=stages,
               final_relative=h["final_rn"]/h["r_fs"], delta=delta)
    np.savez_compressed(dest / "surface.npz", **{f"{key}_{i}": body[key] for i, body in enumerate(result.elements)
                                                for key in ("x", "y", "cp", "cf")})
    report = dest / "result.json"
    report.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
    print(result.outcome.value, values, row["final_relative"], elapsed, flush=True)
    if unsteady:
        steps, sub_iter = (12, 8) if smoke else (400, 20)
        dt = .025
        solver.gamma_vortex = .5 * result.cl * mach * solver.chord
        t0 = perf_counter()
        run = solver.solve_unsteady(angle, result.state, steps * dt, dt=dt, sub_iter=sub_iter,
                                    sub_tol=.01, frame_every=steps)
        row["urans"] = dict(unsteady_summary(run, steps), seconds=perf_counter()-t0,
                             inner_limit=sub_iter, sub_tol=.01, start=result.outcome.value)
        np.savez(dest / "urans.npz", **{k: run[k] for k in ("t", "cl", "cd", "cm", "sub", "sub_relative", "sub_converged")})
        report.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
        print(row["urans"], flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", action="store_true", help="reduced TMR pair with a wall-damped start")
    parser.add_argument("--fine", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--unsteady", action="store_true")
    args = parser.parse_args()
    evaluate(args.case, args.output, args.fine, args.smoke, args.unsteady, args.pilot)
