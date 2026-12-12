"""Контуры с тупой и острой кромкой, щель, вложение и смена единиц."""
from pathlib import Path

import numpy as np
import pytest

from aero2d.contour_checks import check_contours
from aero2d.geometry import Airfoil, naca4
from aero2d.multi import load_multi

ROOT = Path(__file__).resolve().parents[1]


def _foil(vertices):
    p = np.asarray(vertices, float)
    return Airfoil(p[:, 0], p[:, 1])


def _box(x, y, w=1., h=1.):
    return _foil([(x, y), (x+w, y), (x+w, y+h), (x, y+h)])


def test_repeated_points_are_ignored_without_altering_inputs():
    e = _foil([(0, 0), (0, 0), (1, 0), (1, 1), (1, 1), (0, 1), (0, 0), (0, 0)])
    original = e.coords()
    assert check_contours([e]) == (np.inf, None)
    np.testing.assert_array_equal(e.coords(), original)
    assert check_contours([naca4("2412")]) == (np.inf, None)


@pytest.mark.parametrize("scale", [1.e-6, 1., 1.e3, 1.e6])
@pytest.mark.parametrize("reversed_order", [False, True])
def test_gap_measured_to_middle_of_closing_edge(scale, reversed_order):
    # Ближайшая точка лежит внутри неявно замыкающей тупую кромку грани.
    foils = [_box(0, 0), _box(-0.15, 0.4, 0.125, 0.2)]
    if reversed_order:
        foils.reverse()
    shifted = [Airfoil((e.x+4.)*scale, (e.y-10.)*scale) for e in foils]
    gap, pair = check_contours(shifted)
    assert pair == (0, 1)
    assert gap / scale == pytest.approx(.025, abs=1.e-14)


@pytest.mark.parametrize("a, b", [
    (_box(0, 0, 5, 1), _box(2, -1, 1, 4)),  # пересечение без вершин внутри
    (_box(0, 0), _box(1, 1)),                # общая вершина
    (_box(0, 0), _box(-1, .2, 1, .2)),       # наложение отрезков
    (_box(0, 0), _foil([(-1, 0), (0, .5), (-1, 1)])),  # касание внутри грани
    (_box(0, 0), _box(0, 0)),
])
def test_contact_and_crossing_name_both_elements(a, b):
    with pytest.raises(ValueError, match="Элементы 1 и 2.*касаются"):
        check_contours([a, b])


def test_very_narrow_but_open_slot():
    gap, pair = check_contours([_box(0, 0), _box(1 + 1.e-11, .25, 1, .5)])
    assert pair == (0, 1)
    assert gap == pytest.approx(1.e-11, abs=1.e-16)


@pytest.mark.parametrize("scale", [1.e-6, 1., 1.e3])
def test_rotated_contact_survives_roundoff(scale):
    p = _box(0, 0).coords()
    q = np.array([[-1., -1.], [0., .42], [-1., 1.]])
    c, s = np.cos(.73), np.sin(.73)
    rotation = np.array([[c, s], [-s, c]])
    with pytest.raises(ValueError, match="касаются"):
        check_contours([_foil((a @ rotation + [2., 3.]) * scale) for a in (p, q)])


@pytest.mark.parametrize("vertices", [
    [(0., 0.), (1., 1.), (0., 1.), (1., 0.)],
    [(0., 0.), (1., 0.), (.5, 0.), (.5, 1.)],
    [(0., 0.), (1., 0.), (1., 1.), (.5, 0.), (0., 1.)],
])
def test_self_crossing_and_self_contact(vertices):
    with pytest.raises(ValueError, match="Элемент 2.*Самопересечение"):
        check_contours([_box(3, 3), _foil(vertices)])


def test_crossing_at_end_of_a_dense_profile():
    foil = naca4("0012", 1001)
    with pytest.raises(ValueError, match="Элементы 1 и 2.*касаются"):
        check_contours([foil, _box(.998, -.1, .001, .2)])


@pytest.mark.parametrize("nested_first", [False, True])
def test_inner_contour(nested_first):
    elements = [_box(0, 0), _box(.25, .25, .1, .1)]
    with pytest.raises(ValueError, match="Элементы 1 и 2.*внутри"):
        check_contours(elements[::-1] if nested_first else elements)


@pytest.mark.parametrize("elements, error", [
    ([], "Не задан"),
    ([Airfoil(np.zeros(4), np.ones(3))], "три пары"),
    ([_foil([(0, 0), (1, 0), (2, np.inf)])], "конечными"),
    ([_foil([(0, 0), (1, 0), (0, 0)])], "трёх точек"),
    ([_foil([(0, 0), (1, 0), (2, 0)])], "Площадь"),
])
def test_unusable_contours(elements, error):
    with pytest.raises(ValueError, match=error):
        check_contours(elements)


@pytest.mark.parametrize("filename, expected_pair, expected_gap", [
    ("examples/nlr7301_gap13.dat", (0, 1), .013077693),
    ("examples/nlr7301_gap26.dat", (0, 1), .026071564),
    ("examples/cove_mesh_demo.dat", (0, 1), .034004682),
    ("benchmarks/data/naca0009_hinge/naca0009_gap005_delta10.dat", (1, 2), .000999269),
])
def test_reference_clearance_is_independent_of_units(filename, expected_pair, expected_gap):
    elements = load_multi(ROOT / filename)
    gap, pair = check_contours(elements)
    assert pair == expected_pair
    assert gap == pytest.approx(expected_gap, abs=1.e-9)
    mm = [Airfoil(e.x[::-1] * 1000, e.y[::-1] * 1000) for e in elements]
    gap_mm, pair_mm = check_contours(mm)
    assert pair_mm == pair
    assert gap_mm / 1000 == pytest.approx(gap, abs=1.e-14)
