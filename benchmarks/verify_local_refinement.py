"""Парный опыт с локальным сгущением на одном угле.

    python benchmarks/verify_local_refinement.py --out run1
    python benchmarks/verify_local_refinement.py --session saved.a2d --polar 1 --angle 6 --out run2

По умолчанию создаёт начальное поле NACA 2412 с закрылком 30° при α = 6°.
Файл experiment.a2d содержит выбранную исходную поляру и новые результаты.
В experiment.json время построения сетки и первого расчёта приведено отдельно
от времени двух продолжений. Учитывается подготовка после разделения.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def progress(text, fraction):
    print(f"{fraction:6.1%}  {text}", flush=True)


def reference(out):
    from aero2d import core, rans
    from aero2d.mesh_check import validate_rans_mesh
    from aero2d.multi import load_multi
    from aero2d.rans_mesh import MeshOptions

    elements = load_multi(ROOT / "examples" / "naca2412_flap30.dat")
    opts = MeshOptions(near_size=.009, growth=.42, ratio=1.23, far_radius=10.,
                       far_size=2., wake_refine=False, layer_count=14)
    start = perf_counter()
    mesh = rans.mesh_for(elements, 0., 1e6, chord=1., opts=opts)
    validate_rans_mesh(mesh)
    mesh_seconds = perf_counter() - start
    start = perf_counter()
    polar = core.run_rans(elements, [6.], .15, 1e6, progress, max_iter=36, chord=1.,
                          mesh=mesh, coarse_start=False, conv=rans.Convergence(stall_ok=False),
                          solver_opts=dict(turb_model="sa", native_ilu=True, prec_fill=2))
    seed_seconds = perf_counter() - start
    seed = out / "naca2412_flap30-seed.a2d"
    core.save_session([polar], str(seed))
    return seed, dict(mesh_seconds=mesh_seconds, seed_seconds=seed_seconds)


def load_point(path, number, angle):
    from aero2d import core

    polars = core.load_session(str(path))
    if not 1 <= number <= len(polars):
        raise ValueError(f"Файл содержит поляр — {len(polars)}. Проверьте --polar.")
    polar = polars[number - 1]
    matches = [i for i, a in enumerate(polar.alpha) if angle is None or abs(a - angle) < 1e-9]
    if len(matches) != 1:
        raise ValueError("Укажите с помощью --angle ровно один угол из выбранной поляры.")
    return polar, matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="новый каталог результатов")
    parser.add_argument("--session", type=Path, help="существующий файл .a2d")
    parser.add_argument("--polar", type=int, default=1, help="номер поляры с 1, по умолчанию первая")
    parser.add_argument("--angle", type=float, help="угол из файла в градусах, обязателен для нескольких углов")
    parser.add_argument("--flap", type=int, help="номер элемента с 1 для измерения отрыва, по умолчанию последний")
    parser.add_argument("--max-iter", type=int, default=300, help="попыток на ветку с общим участком, по умолчанию 300")
    args = parser.parse_args()
    if args.max_iter < 10:
        parser.error("Нужно не менее 10 попыток.")
    if not args.session and (args.polar != 1 or args.angle not in (None, 6.) or args.flap not in (None, 2)):
        parser.error("Для других углов, поляр и элементов укажите --session.")
    if args.out.exists():
        parser.error("Каталог результатов уже существует. Выберите новый путь для --out.")

    from aero2d import core
    from aero2d.adaptive_rans import format_report, run_comparison

    try:
        if args.session:
            polar, index = load_point(args.session, args.polar, args.angle)
            timing = dict(mesh_seconds=None, seed_seconds=None)
        args.out.mkdir(parents=True, exist_ok=False)
        if not args.session:
            seed, timing = reference(args.out)
            polar, index = load_point(seed, 1, 6.)
        body = None if args.flap is None else args.flap - 1
        results, report = run_comparison(polar, index, max_iter=args.max_iter, body=body, callback=progress)
        report.update(timing)
        if not args.session:
            # From geometry to the same convergence criterion. Exclude only
            # serialization and UI/reporting, never mesh building or transfer.
            setup = timing["mesh_seconds"] + timing["seed_seconds"]
            for key in ("baseline", "adapted"):
                if key in report:
                    row = report[key]
                    row["from_geometry_seconds"] = setup + row["seconds"]
                    row["from_geometry_convergence_seconds"] = (setup + row["convergence_seconds"]
                                                                if row["convergence_seconds"] is not None else None)
            for polar_out in results:
                polar_out.field_ctx["refinement_experiment"] = report
        print(format_report(report))
        core.save_session([polar, *results], str(args.out / "experiment.a2d"))
        with (args.out / "experiment.json").open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
