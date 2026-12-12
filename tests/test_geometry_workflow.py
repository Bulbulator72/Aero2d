"""Multielement files from import through mesh preparation."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from aero2d.contour_checks import check_contours
from aero2d.geometry import Airfoil, repanel, naca4
from aero2d.multi import load_multi
from aero2d.rans_mesh import build_mesh
from tests.test_icem_gui import Value, controls

ROOT = Path(__file__).resolve().parents[1]


def test_gui_and_mesh_detect_contact_before_repanel(tmp_path):
    from aero2d import rans, rans_mesh

    a = naca4("0012", 80)
    b = Airfoil(a.x, 2 * a.y.max() - a.y)
    path = tmp_path / "touch.dat"
    with path.open("w") as out:
        np.savetxt(out, a.coords())
        out.write("\n")
        np.savetxt(out, b.coords())
    app = controls(True)
    app.src, app.method, app.mfile = Value("mfile"), Value("rans"), Value(str(path))
    with pytest.raises(ValueError, match="пересекаются или касаются"):
        app.get_config()
    with pytest.raises(ValueError, match="пересекаются или касаются"):
        rans.mesh_for([a, b], 0., 1e6, opts=rans_mesh.MeshOptions(n_surface=80))


def test_wake_lines_follow_reference_chord():
    from aero2d.rans import wake_lines

    elements = load_multi(ROOT / "examples" / "nlr7301_gap26.dat")
    mm = [Airfoil(1000 * e.x, 1000 * e.y) for e in elements]
    original = wake_lines(elements, 0., 1e6, chord=1., length=1.2)
    scaled = wake_lines(mm, 0., 1e6, chord=1000., length=1.2)
    assert len(original) == len(scaled) == 2
    for curve, mm_curve in zip(original, scaled):
        np.testing.assert_allclose(curve, np.asarray(mm_curve) / 1000, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("chord", [1., 1000., 0.4])
@pytest.mark.parametrize("thickness", [0., 0.01])
def test_mesh_converts_wall_lengths_once_and_keeps_saved_settings(monkeypatch, chord, thickness):
    from aero2d import rans, rans_mesh

    def capture(elements, **settings):
        return SimpleNamespace(settings=settings)

    monkeypatch.setattr(rans_mesh, "build_mesh", capture)
    options = rans_mesh.MeshOptions(bl_thickness=thickness, near_size=.002, wake_refine=False)
    mesh = rans.mesh_for([naca4("0012", 30)], 0., 1e6, chord=chord, opts=options)
    assert mesh.settings["bl_thickness"] == (thickness * chord if thickness else None)
    assert mesh.settings["slot_size"] == .002 * chord
    assert mesh.mesh_opts["bl_thickness"] == thickness


@pytest.mark.parametrize("name", ["nlr7301_gap13", "nlr7301_gap26", "naca2412_flap30"])
@pytest.mark.parametrize("count", [40, 80, 100, 125, 155, 200])
def test_repanel_keeps_corners_inside_contour_parameter_range(name, count):
    elements = load_multi(ROOT / "examples" / (name + ".dat"))
    repaneled = [repanel(e, count, keep_frame=True, te_merge=1e-5) for e in elements]
    assert check_contours(repaneled)[0] > 0
    for src, dst in zip(elements, repaneled):
        np.testing.assert_allclose(dst.coords()[[0,-1]], src.coords()[[0,-1]], atol=1e-12)


@pytest.mark.parametrize("mode", [True, "ogrid", "cgrid_reference"])
def test_profile_file_and_gap_scale_together_in_gui(tmp_path, mode):
    path = ROOT / "examples" / "nlr7301_gap26.dat"
    app = controls(mode)
    app.src, app.method, app.mfile = Value("mfile"), Value("rans"), Value(str(path))
    original = app.get_config()
    mm = tmp_path / "nlr-mm.dat"
    with mm.open("w") as out:
        for e in load_multi(path):
            np.savetxt(out, 1000 * e.coords())
            out.write("\n")
    app.mfile.set(str(mm))
    scaled = app.get_config()
    assert len(original) == len(scaled) == 2
    for e, s in zip(original, scaled):
        np.testing.assert_allclose(e.coords(), s.coords()/1000, atol=1e-11, rtol=1e-11)
    assert check_contours(original)[0] == pytest.approx(check_contours(scaled)[0]/1000, abs=1e-12)


@pytest.mark.parametrize("options", [{}, {"cblock": False}, {"ogrid": True}, {"cgrid_reference": True}, {"icem": True}])
def test_intersecting_elements_are_rejected_before_meshing(options):
    f = naca4("0012", 30)
    with pytest.raises(ValueError, match="пересекаются или касаются"):
        build_mesh([f, f], **options)
