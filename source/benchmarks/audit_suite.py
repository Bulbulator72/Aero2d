"""Fast regression gate or isolated paired public RANS checks before a release."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from aero2d.wall_distance import nearest_segments
from benchmarks.public_rans import CASES

QUICK = """
audit_followup adaptive_cfl adaptive_rans brush_check contour_checks geometry_workflow
gmres_timing gmres_timing_gui gui_mesh_brush highlift_hinge hinge_output hinge_postprocess icem_gui
mesh_brush mesh_check mesh_sections native_cpu native_ilu_gui rans_accepted_steps
rans_checkpoint_delivery rans_extend rans_final_diagnostics rans_hinge rans_mesh_session
rans_mesh_session_gui rans_outcomes rans_positive_step rans_session_updates rans_timing
residual_window sarc_mesh_diagnostics separation wall_distance wall_yplus wing_layers wing_refine
""".split()


def surface_cp(contour, surface, body):
    """Match both skins by projection onto the same original LE/TE contour."""
    p = np.column_stack([surface[f"x_{body}"], surface[f"y_{body}"]])
    lengths = np.linalg.norm(np.diff(contour, axis=0), axis=1)
    valid = lengths > 0
    a, b = contour[:-1][valid], contour[1:][valid]
    _, d, idx = nearest_segments(p, a, b)
    arc = np.r_[0., np.cumsum(lengths[valid])]
    s = arc[idx] + np.linalg.norm(p - d - a[idx], axis=1)
    order = np.argsort(s)
    return np.interp(np.linspace(0, arc[-1], 501), s[order], surface[f"cp_{body}"][order])


def grid_delta(base, fine):
    a, b = [json.loads((d / "result.json").read_text(encoding="utf-8")) for d in (base, fine)]
    for key in ("name", "model", "alpha", "mach", "re", "chord", "main_transition", "hinges", "start",
                "flap_transition", "convergence", "cfl", "gmres_limit", "gmres_tol", "ilu_fill", "max_iter"):
        if a.get(key) != b.get(key):
            raise ValueError(f"Different conditions: {key}")
    comparison = dict(cells=[a["cells"], b["cells"]], outcomes=[a["outcome"], b["outcome"]],
                      both_converged=a["outcome"] == b["outcome"] == "converged")
    if not comparison["both_converged"]:
        return comparison
    delta = {key: b["coefficients"][key] - value for key, value in a["coefficients"].items()}
    rms = []
    with (np.load(base/"mesh.npz") as mesh, np.load(fine/"mesh.npz") as refined,
          np.load(base/"surface.npz") as left, np.load(fine/"surface.npz") as right):
        contours = [key for key in mesh.files if key.startswith("contour_")]
        for i in range(len(contours)):
            key = f"contour_{i}"
            if not np.array_equal(mesh[key], refined[key]):
                raise ValueError(f"Different contour {i}")
            diff = surface_cp(mesh[key], right, i) - surface_cp(mesh[key], left, i)
            rms.append(float(np.sqrt(np.mean(diff**2))))
    return dict(comparison, coefficient_delta=delta, cp_rms_by_body=rms)


def release(folder, cases):
    folder.mkdir(parents=True, exist_ok=False)
    report = {}
    ok = True
    for name in cases:
        for level in ("base", "fine"):
            dest = folder / name / level
            flags = ["--fine"] if level == "fine" else []
            if name == "gaw40" and level == "base":
                flags.append("--unsteady")
            # Each mesh gets a new process to release JAX executables after the point.
            code = subprocess.call([sys.executable, "-m", "benchmarks.public_rans", name, str(dest), *flags])
            if code:
                report[name] = dict(error=f"{level} failed with code {code}")
                ok = False
                break
        else:
            report[name] = grid_delta(folder/name/"base", folder/name/"fine")
            ok &= report[name]["both_converged"]
            if name == "gaw40":
                row = json.loads((folder/name/"base/result.json").read_text(encoding="utf-8"))
                report[name]["urans"] = row["urans"]
                ok &= row["urans"]["complete"]
        (folder/"comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, help="new directory for the long run")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    if args.release is not None:
        sys.exit(release(args.release, args.cases))
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", "--tb=short",
                              *(f"tests/test_{name}.py" for name in QUICK),
                              "tests/test_rans.py::test_block_ilu_exact_for_block_tridiagonal",
                              "tests/test_rans.py::test_gmres_left_right"]))
