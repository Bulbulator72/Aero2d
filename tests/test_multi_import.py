"""Чтение координат без зависимости от масштаба и начала отсчёта."""
from pathlib import Path

import numpy as np
import pytest

from aero2d.geometry import load_airfoil, naca4, normalize, read_airfoil_coordinates
from aero2d.multi import load_multi

ROOT = Path(__file__).resolve().parents[1]


def coordinates(points, sep=" "):
    return "\n".join(f"{x:.17g}{sep}{y:.17g}" for x, y in points)


@pytest.mark.parametrize("title", ["63-415", "2412 AIRFOIL"])
def test_digit_leading_header(tmp_path, title):
    path = tmp_path / "input.dat"
    contour = naca4("2412", 20).coords()
    path.write_text(title + "\n" + coordinates(contour))
    np.testing.assert_array_equal(read_airfoil_coordinates(path).coords(), contour)
    np.testing.assert_array_equal(load_multi(path)[0].coords(), contour)


@pytest.mark.parametrize("filename, counts", [
    ("examples/nlr7301_gap13.dat", [457, 249]),
    ("examples/nlr7301_gap26.dat", [457, 249]),
    ("examples/cove_mesh_demo.dat", [248, 179]),
    ("examples/naca2412_flap30.dat", [159, 79]),
    ("benchmarks/data/naca0009_hinge/naca0009_gap005_delta15.dat", [381, 331, 161]),
])
def test_multibody_import_units_and_offsets(tmp_path, filename, counts):
    path = tmp_path / "профиль.dat"
    original = load_multi(ROOT / filename)
    assert [af.n for af in original] == counts
    for offset in ((0, 0), (1500, 55), (-3200, -900)):
        sections = [af.coords() * 1000 + offset for af in original]
        path.write_text("\n999.0 999.0\n".join(map(coordinates, sections)), encoding="utf-8-sig")
        loaded = load_multi(path)
        assert [af.n for af in loaded] == counts
        for af, points in zip(loaded, sections):
            np.testing.assert_array_equal(af.coords(), points)


@pytest.mark.parametrize("separator", ["", "Закрылок 2", "999 999", "9.99D+02 999.0 ! MSES", "999,999"])
def test_split_only_on_explicit_separator(tmp_path, separator):
    path = tmp_path / "blade.dat"
    contour = naca4("0012", 16).coords() * 1000
    contour[:4] = [[998, 0], [999, 0], [-999, 999], [999, 999.000001]]
    path.write_text("30P30N\n-2 3 -2 2\n" + coordinates(contour, ",") +
                    f"\n{separator}\n" + coordinates(contour + 1200), encoding="utf-8")
    main, flap = load_multi(path)
    np.testing.assert_array_equal(main.coords(), contour)
    np.testing.assert_array_equal(flap.coords(), contour + 1200)


def test_four_column_table_and_localized_csv(tmp_path):
    path = tmp_path / "coordinates.csv"
    points = naca4("0012", 20).coords() + [2, 5]
    np.savetxt(path, np.column_stack([points, np.zeros(len(points)), np.ones(len(points))]))
    only, = load_multi(path)
    np.testing.assert_array_equal(only.coords(), points)
    for sep in (";", "\t"):
        path.write_text(coordinates(points, sep).replace(".", ","))
        only, = load_multi(path)
        np.testing.assert_array_equal(only.coords(), points)


@pytest.mark.parametrize("trailing", ["", "\n\n", "\n999 999\n", "\nElement 3\n"])
def test_short_secondary_contour_reports_location(tmp_path, trailing):
    path = tmp_path / "partial.dat"
    path.write_text(coordinates(naca4("2412", 9).coords()) + "\n999 999\n1 0\n0 0" + trailing)
    with pytest.raises(ValueError, match=r"Элемент 2, строки 19–20"):
        load_multi(path)


@pytest.mark.parametrize("bad_row", ["0.25", "0.25 broken", "nan 0.1", "1e400 0.02", "0 Inf", "1.2.3 2"])
@pytest.mark.parametrize("loader", [load_multi, read_airfoil_coordinates])
def test_invalid_coordinates_include_line_number(tmp_path, bad_row, loader):
    path = tmp_path / "invalid.dat"
    path.write_text(f"NACA\n0 0\n{bad_row}\n" + coordinates(naca4("2412", 10).coords()))
    with pytest.raises(ValueError, match="Строка 3"):
        loader(path)


@pytest.mark.parametrize("offset", [(100, 35), (-1700, 35), (-990, 22)])
def test_selig_first_pair_is_a_real_coordinate(tmp_path, offset):
    # При последнем сдвиге X + Y совпадает с числом последующих строк.
    foil = naca4("0012", 17)
    points = foil.coords() * 1000 + offset
    path = tmp_path / "selig.dat"
    path.write_text(coordinates(points), encoding="utf-8-sig")
    raw = read_airfoil_coordinates(path)
    np.testing.assert_array_equal(raw.coords(), points)
    np.testing.assert_allclose(normalize(raw).coords(), foil.coords(), atol=1e-14)


@pytest.mark.parametrize("with_header", [True, False])
def test_lednicer_halves_in_shifted_frame(tmp_path, with_header):
    foil = naca4("0012", 17)
    points = foil.coords() * 1000 + (100, 35)
    path = tmp_path / "lednicer.dat"
    header = "NACA 0012\n17. 17.\n\n" if with_header else ""
    path.write_text(header + coordinates(points[16::-1]) + "\n\n" + coordinates(points[16:]))
    raw = read_airfoil_coordinates(path)
    assert raw.n == 34
    np.testing.assert_allclose(normalize(raw).coords(), foil.coords(), atol=1e-14)


def test_inconsistent_surface_counts(tmp_path):
    path = tmp_path / "bad-count.dat"
    points = naca4("0012", 17).coords()
    path.write_text("NACA 0012\n15 19\n" + coordinates(points[16::-1]) + "\n" + coordinates(points[16:]))
    with pytest.raises(ValueError, match="Строка 2.*Lednicer"):
        read_airfoil_coordinates(path)


def test_bundled_airfoils_can_be_loaded():
    for path in (ROOT / "aero2d" / "data" / "airfoils").glob("*.dat"):
        foil = load_airfoil(path)
        assert np.isfinite(foil.coords()).all(), path.name
        assert np.ptp(foil.x) == pytest.approx(1., abs=.002), path.name
