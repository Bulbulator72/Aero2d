"""Локальное исправление искусственного излома на верхней стороне NACA 0009.

Оба файла примера получены из NACA 0009 со 101 точкой на сторону и острой
задней кромкой. В одном к верхнему y добавлен треугольный выступ на участке
0,385–0,535c с центром 0,46c. На исходных узлах выступ масштабирован
до максимальной высоты 0,0018c.

Запуск из каталога проекта
    python benchmarks/vs_inverse_design.py
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aero2d.geometry import Airfoil  # noqa: E402
from aero2d.inverse_design import analyze, optimize  # noqa: E402


EXAMPLES = ROOT / "examples"
ALPHA = 2.
MACH = .1
SIDE = "upper"
INTERVAL = (.34, .58)
MAX_DISPLACEMENT = .002
MAX_DELTA_CL = .03
MAX_DELTA_CM = .01


def speed_error(reference, sample, stations):
    desired = np.interp(stations, reference.upper.x, reference.upper.speed)
    achieved = np.interp(stations, sample.upper.x, sample.upper.speed)
    return float(np.sqrt(np.mean((achieved - desired)**2)))


def main():
    clean = Airfoil.from_file(str(EXAMPLES / "naca0009_inverse_reference.dat"))
    damaged = Airfoil.from_file(str(EXAMPLES / "naca0009_inverse_kink.dat"))
    clean_analysis = analyze(clean, ALPHA, MACH, n_side=80)
    stations = np.linspace(*INTERVAL, 41)
    target_speed = np.interp(stations, clean_analysis.upper.x, clean_analysis.upper.speed)
    result = optimize(damaged, ALPHA, SIDE, stations, target_speed,
                      mach=MACH, max_displacement=MAX_DISPLACEMENT,
                      max_delta_cl=MAX_DELTA_CL, max_delta_cm=MAX_DELTA_CM, n_side=80)

    check_stations = np.linspace(*INTERVAL, 121)
    check_clean = analyze(clean, ALPHA, MACH, n_side=140)
    check_before = analyze(damaged, ALPHA, MACH, n_side=140)
    check_after = analyze(result.foil, ALPHA, MACH, n_side=140)
    print(f"NACA 0009, верх {INTERVAL[0]:g}–{INTERVAL[1]:g} c, α={ALPHA:g}°, M={MACH:g}")
    print(f"СКО Ue/U∞ к гладкому профилю, рабочая сетка 80 точек на сторону  "
          f"{result.rms_before:.6g} → {result.rms_after:.6g}")
    print(f"СКО Ue/U∞ на сетке 140 точек на сторону  "
          f"{speed_error(check_clean, check_before, check_stations):.6g} → "
          f"{speed_error(check_clean, check_after, check_stations):.6g}")
    print(f"Cl  {result.before.cl:.6f} → {result.after.cl:.6f}  "
          f"(гладкий {clean_analysis.cl:.6f})")
    print(f"Cm  {result.before.cm:.6f} → {result.after.cm:.6f}  "
          f"(гладкий {clean_analysis.cm:.6f})")
    print(f"Максимальное смещение  {100*result.max_displacement:.4f}% c")
    print(f"Оценок формы  {result.evaluations}")


if __name__ == "__main__":
    main()
