from aero2d.wing_auto import recommend, settings


def test_zone_selection():
    counts = dict.fromkeys(("размах", "за торцом", "корень", "задняя кромка", "стык", "торец"), 0)
    assert recommend(counts, .04) == (0, False)
    assert recommend(counts, .046) == (0, True)
    for mode, zone in enumerate(counts, 1):
        counts[zone] = 3
        assert recommend(counts, .03) == (mode, False)
        assert sum(settings(mode).values()) == mode


def test_flap_fixture():
    from pathlib import Path
    import pytest
    pytest.importorskip("OCP")
    from aero2d import wing_cad
    doc = wing_cad.load(Path(__file__).resolve().parents[1] /
                        "benchmarks/openfoam_halfwing/wing_flap.step")
    assert len(doc.bodies) == 2
    assert all(wing_cad.diagnose(body)[2] for body in doc.bodies)
