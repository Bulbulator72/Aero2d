import numpy as np

from aero2d import multi
from aero2d.geometry import naca4


def test_highlift_axes_follow_rotation_and_placement_in_body_order(monkeypatch):
    airfoil = naca4("2412")
    flap = dict(type="double", chord=.30, deflection=30., gap=.015, overlap=.02,
                vane_chord=.12, vane_deflection=13., vane_gap=.013, vane_overlap=.01)
    slat = dict(chord=.14, deflection=18., gap=.018, overlap=.01)
    reference = multi.highlift(airfoil, flap=flap, slat=slat)

    rotated = []
    placed = []
    rotate = multi._rotate

    def record_rotation(x, y, px, py, angle):
        axis = np.array((px, py))
        opposite = 0 if px == x.min() else np.argmin(x)
        chord = np.linalg.norm(np.array((x[opposite], y[opposite])) - axis)
        rotated.append((axis, chord))
        return rotate(x, y, px, py, angle)

    def record_placement(place):
        def wrapper(x, y, *args):
            out_x, out_y = place(x, y, *args)
            axis, chord = rotated[-1]
            placed.append((axis + [out_x[0] - x[0], out_y[0] - y[0]], chord))
            return out_x, out_y
        return wrapper

    monkeypatch.setattr(multi, "_rotate", record_rotation)
    monkeypatch.setattr(multi, "_place_behind", record_placement(multi._place_behind))
    monkeypatch.setattr(multi, "_place_ahead", record_placement(multi._place_ahead))
    elements, hinges = multi.highlift(airfoil, flap=flap, slat=slat, with_hinges=True)

    assert [h["body"] for h in hinges] == [0, 2, 3]
    assert [h["name"].split()[0] for h in hinges] == ["Предкрылок", "Дефлектор", "Закрылок"]
    for old, current in zip(reference, elements):
        np.testing.assert_array_equal(current.coords(), old.coords())
    for h, (axis, chord) in zip(hinges, (placed[2], placed[0], placed[1])):
        np.testing.assert_allclose(h["axis"], axis, rtol=0., atol=2e-15)
        np.testing.assert_allclose(h["chord"], chord, rtol=0., atol=2e-15)
        assert h["direction"] is None
