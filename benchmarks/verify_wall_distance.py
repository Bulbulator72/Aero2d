"""Проверка расстояний до стенок. Запуск из корня проекта

    python benchmarks/verify_wall_distance.py

Для NLR 7301 используется заготовка C/H до оптимизации качества сетки.
Проверяется геометрия, без запуска расчёта течения.
"""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from aero2d.icem_cgrid_reference import REFERENCE_HEIGHT, build_reference_layout, prepare_reference_envelope
from aero2d.icem_ogrid_exterior import build_compact_exterior
from aero2d.icem_ogrid_layers import _layers
from aero2d.multi import load_multi
from aero2d.rans_mesh import _connectivity


def nlr_mesh():
    elements = load_multi(HERE / 'data' / 'nlr7301' / 'nlr7301_gap26.dat')
    if len(elements) != 2:
        raise ValueError('Ожидались основной профиль NLR 7301 и закрылок')
    layers = _layers(elements, 1., 1e6, 1., 1.2, .006, .01, 1.2, .008, None,
                     first_height=REFERENCE_HEIGHT)
    mesh = build_compact_exterior(elements, layers, chord=1., far_radius=10., far_size=8.,
                                  growth=.25, cell_limit=400_000)
    prepare_reference_envelope(mesh, elements, chord=1., size=.008, length=1.2, smooth=False)
    return build_reference_layout(mesh, elements, chord=1., size=.008, cell_limit=400_000)


def thin_cell():
    # У трапеции с вертикальными сторонами a, b центр тяжести известен аналитически.
    a, b = 8.e-6, 12.e-6
    points = np.array([[0., 0.], [.01, 0.], [.01, b], [0., a]])
    mesh = _connectivity(points, [[0, 1, 2, 3]], {(0, 1): 0}, {(1, 2), (2, 3), (0, 3)}, ())
    return mesh, (a*a + a*b + b*b) / (3*(a + b))


def exhaustive(centers, a, b):
    """Перебор всех отрезков. Внутри проекции берём высоту по площади треугольника."""
    dx, dy = (b - a).T
    length = np.hypot(dx, dy)
    result = np.empty(len(centers))
    for i in range(0, len(centers), 128):
        p = centers[i:i+128, None, :]
        x, y = np.moveaxis(p - a, -1, 0)
        along = x * dx + y * dy
        normal = np.abs(x * dy - y * dx) / length
        distance = np.where(along < 0, np.hypot(x, y),
                            np.where(along > length**2, np.hypot(x - dx, y - dy), normal))
        result[i:i+128] = distance.min(axis=1)
    return result


def compare(mesh, cells, label, analytical=None):
    face_ids = mesh.face_nodes[mesh.face_tag == 1]
    a, b = mesh.nodes[face_ids.T]
    centers = mesh.centroid[cells]
    exact = exhaustive(centers, a, b)
    if analytical is not None:
        np.testing.assert_allclose(exact, analytical, rtol=1e-13, atol=0)
    # Повторяем прежнюю дискретизацию стенки, включая концы отрезков.
    origin = mesh.nodes[np.unique(face_ids)].mean(axis=0)
    samples = a[:, None] - origin + np.linspace(0., 1., 9)[None, :, None] * (b - a)[:, None]
    old = cKDTree(samples.reshape(-1, 2)).query(centers - origin)[0]
    actual = mesh.wall_dist[cells]
    print(f'{label}, ячеек {len(cells)}')
    if analytical is not None:
        print(f'  Аналитически {analytical:.9g}, по девяти точкам {old[0]:.9g}, '
              f'в сетке {actual[0]:.9g}')
    for method, values in [('По девяти точкам', old), ('В сетке', actual)]:
        error = np.abs(values - exact)
        print(f'  {method} — макс. ошибка {error.max():.6g}, относительная {100 * (error / exact).max():.6g}%')
    return np.allclose(actual, exact, rtol=1e-10, atol=1e-14)


def main():
    mesh, analytical = thin_cell()
    ok = compare(mesh, [0], 'Вытянутая трапеция', analytical)
    mesh = nlr_mesh()
    print(f'NLR 7301, щель 2,6 %, заготовка C/H, ячеек {mesh.n_cells}')
    wall = np.unique(mesh.face_cells[mesh.face_tag == 1, 0])
    others = np.setdiff1d(np.arange(mesh.n_cells), wall)
    sample = np.random.default_rng(7301).choice(others, min(len(others), 1024), replace=False)
    ok &= compare(mesh, wall, 'Весь первый ряд')
    ok &= compare(mesh, sample, 'Выборка остальных ячеек')
    if not ok:
        raise SystemExit('Расстояния сетки расходятся с полным перебором отрезков.')


if __name__ == '__main__':
    main()
