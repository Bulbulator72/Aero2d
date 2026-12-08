import numpy as np
import pytest

from aero2d import core, rans
from aero2d.geometry import naca4
from tests.test_rans_mesh_session import rectangle_mesh, result


def test_extend_from_saved_conditions_and_reopen_interrupted_checkpoint(monkeypatch, tmp_path):
    mesh = rectangle_mesh()
    foil = naca4("0012")
    options = dict(turb_model="sst", sst_prod="S", sst_tu_percent=5., sst_viscosity_ratio=.05,
                   sst_sustaining=False, cfl_start=5.)

    def original(elements, alphas, re, **kwargs):
        return [result(a, mesh, converged=(a == 0.), offset=0.1) for a in alphas], mesh

    monkeypatch.setattr(rans, "rans_polar", original)
    original_polar = core.run_rans(foil, [0., 2.], 0.21, 2e6, chord=1.5, mesh=mesh,
                                    solver_opts=options, coarse_start=False)
    path = str(tmp_path / "saved.a2d")
    core.save_session([original_polar], path)
    saved, = core.load_session(path)
    source = saved.field_ctx
    ready = result(3., source["mesh"], offset=.3)

    def partial(elements, alphas, re, **kwargs):
        np.testing.assert_array_equal(alphas, [2., 3., 4.])
        assert kwargs["mesh"] is source["mesh"]
        assert elements is source["elements"]
        assert kwargs["chord"] == 1.5 and kwargs["mach"] == .21 and re == 2e6
        assert kwargs["coarse_start"] is False
        for key in ("turb_model", "sst_prod", "sst_tu_percent", "sst_viscosity_ratio", "sst_sustaining"):
            assert kwargs["solver_opts"][key] == options[key]
        assert kwargs["solver_opts"]["cfl_start"] == 12.
        assert kwargs["init"][0] is source["states"][1]
        assert kwargs["seeds"][0][1] is source["states"][0]
        kwargs["checkpoint"](1, ready)
        return [None, ready, None], kwargs["mesh"]

    monkeypatch.setattr(rans, "rans_polar", partial)
    checkpoint = str(tmp_path / "checkpoint.a2d")
    extended = core.extend_rans(saved, [2., 3., 4.], cfl_options={"cfl_start": 12.},
                                checkpoint=lambda p: core.save_session([p], checkpoint), include_incomplete=True)
    recovered, = core.load_session(checkpoint)
    np.testing.assert_array_equal(recovered.alpha, [0., 2., 3.])
    np.testing.assert_array_equal(recovered.field_ctx["states"][1], source["states"][1])
    np.testing.assert_array_equal(recovered.field_ctx["states"][2], ready.state)
    np.testing.assert_array_equal(extended.alpha, [0., 2., 3., 4.])
    np.testing.assert_array_equal(extended.field_ctx["states"][1], source["states"][1])
    assert extended.field_ctx["states"][-1] is None
    assert extended.field_ctx["solver_opts"]["cfl_start"] == 5.
    with pytest.raises(ValueError, match="только настройки CFL"):
        core.extend_rans(saved, [3.], cfl_options={"sst_prod": "V"})


def test_explicit_extension_excludes_existing_angles_even_if_incomplete():
    p = core.Polar("Профиль", "rans", .15, np.array([0., 1.]),
                   np.ones(2), np.ones(2), np.ones(2), np.array([True, False]))
    angles = core.rans_extension_angles(p, [0., 1., 2., 2. + 2e-12, 3.])
    np.testing.assert_array_equal(angles, [2., 3.])
