"""Check a real single-angle RANS restart using the installed kit or the source tree."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def check(app):
    if app:
        sys.path.insert(0, str(app.resolve()))
    import numpy as np

    from aero2d import core, rans
    from aero2d.geometry import naca4
    from aero2d.rans_mesh import MeshOptions

    if app and Path(core.__file__).resolve().parent != app.resolve() / "aero2d":
        raise RuntimeError("Wrong Aero2D installation")
    foil = naca4("0012", 45)
    options = MeshOptions(n_surface=32, yplus=2, ratio=1.35, far_radius=10, far_size=4,
                          near_size=.020, growth=.4, wake_refine=False)
    mesh = rans.mesh_for([foil], 2., 1e6, opts=options)
    solver = rans.RansSolver(mesh, .15, 1e6)
    w = np.tile(solver.freestream(2.), (solver.nc, 1))
    w[:, 1:3] *= np.clip(solver.wall_d / (.02 * solver.chord), 0., 1.)[:, None]
    initial = np.asarray(solver.cons(solver.jnp.asarray(w)))

    captured = []
    stages = []

    def receive(angle, point):
        if point is not None:
            captured.append(point)

    def monitor(event):
        if "timing_summary" in event:
            stages.append(event["timing_summary"])

    control = rans.RansControl(monitor=monitor, timing=True)
    control.snapshot_every = 10
    control.snapshot = receive
    opts = dict(turb_model="sa", lam_xtr=(.1, .1), native_ilu=True, prec_fill=3, cfl_mode="fixed")
    final = core.run_rans(foil, [2.], .15, 1e6, control=control, checkpoint=lambda p: None,
                          init={0: initial}, solver_opts=opts, coarse_start=False, mesh=mesh, max_iter=110)
    assert captured and final.ok[0]
    assert stages[-1]["costs"]["gmres_steps"] > 0
    partial = captured[0]
    assert not partial.ok[0] and partial.field_ctx["history"][0]["recovery"]
    with TemporaryDirectory() as work:
        path = str(Path(work) / "снимок угла.a2d")
        core.save_session([partial], path)
        saved, = core.load_session(path)
    state = saved.field_ctx["states"][0]
    assert state.dtype == np.float64
    np.testing.assert_array_equal(state, partial.field_ctx["states"][0])
    resumed = core.continue_rans(saved, max_iter=110)
    print("RANS recovery", stages[-1]["ilu_backend"], "cells", mesh.n_cells, "snapshots", len(captured),
          "GMRES", stages[-1]["costs"]["gmres_steps"], "Cl, Cd", final.cl[0], final.cd[0],
          "resumed", resumed.cl[0], resumed.cd[0], flush=True)
    assert resumed.ok[0]
    np.testing.assert_allclose(final.cl, resumed.cl, rtol=0., atol=1e-5)
    np.testing.assert_allclose(final.cd, resumed.cd, rtol=0., atol=1e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, help="directory containing the offline kit's run.py")
    check(parser.parse_args().app)
