"""One optional, paired experiment starting at a saved stationary RANS point."""
from copy import deepcopy
from dataclasses import asdict
from time import perf_counter

import numpy as np

from . import core
from .local_refine import _check_state, eligible_outer, refine_outer, splittable_outer
from .mesh_check import validate_rans_mesh
from .separation import flap_separation, separation_text


def _number(value):
    return float(value) if value is not None and np.isfinite(value) else None


def _point_cfl(history):
    """Added angles may have a different CFL recipe from the original polar."""
    opts = dict(history.get("run_options") or {})
    stages = history.get("run_stages")
    if stages:
        opts.update(stages[-1].get("cfl_options") or {})
    return {k: opts[k] for k in core.RANS_CFL_OPTIONS if k in opts}


def _row(polar, elapsed, body):
    ctx = polar.field_ctx
    h = ctx["history"][0]
    outcome = h["outcome"]
    fs = h.get("r_fs", 0.)
    attempts = max(max(h["it"], default=0), max((e[0] for e in h["events"]), default=0))
    return dict(cells=int(ctx["mesh"].n_cells), cl=_number(polar.cl[0]), cd=_number(polar.cd[0]),
                attempts=int(attempts), outcome=outcome, seconds=elapsed,
                convergence_seconds=elapsed if outcome == "converged" else None,
                residual=_number(h.get("final_rn", np.nan) / fs) if fs > 0 else None,
                separation=flap_separation(polar, body=body))


def _history(shared, current, selected=None):
    # Old cell indices are meaningless on the new mesh. Keep only the common
    # scalar plot and the event messages there. The control grid retains the map.
    previous = dict(shared)
    if selected is None:
        previous["events"] = [(*e[:3], []) for e in shared["events"]]
    h = core._append_rans_history(previous, current)
    if selected is not None:
        snapshot = {k: v for k, v in shared.items() if k.startswith("res_cell_")}
        h["refine_window"] = dict(snapshot, selected_mask=selected,
                                  refine_iteration=int(shared["refine_iteration"]))
    return h


def run_comparison(polar, index, *, max_iter, body=None, callback=None, control=None, checkpoint=None):
    """Count the common prefix in both budgets, then restart both branches identically.

    Returns new Polar objects only. No trigger means just the control. A cancellation
    keeps completed results but never publishes a partially transferred field.
    """
    from .rans import Convergence, _stage
    start = perf_counter()
    ctx = polar.field_ctx or {}
    if (polar.method != "rans" or ctx.get("method") != "rans"
            or ctx.get("mesh") is None or not ctx.get("elements")):
        raise ValueError("Выберите стационарную поляру RANS с сохранённой рабочей сеткой.")
    states = ctx.get("states")
    if (not isinstance(index, (int, np.integer)) or not 0 <= index < len(polar.alpha)
            or states is None or len(states) != len(polar.alpha) or states[index] is None):
        raise ValueError("Выберите один угол с сохранённым полем.")
    if body is not None and (not isinstance(body, (int, np.integer)) or not 0 < body < len(ctx["elements"])):
        raise ValueError("Выберите номер отдельного закрылка.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 10:
        raise ValueError("Задайте не менее 10 попыток для сравнения.")
    alpha = float(polar.alpha[index])
    if not np.isfinite(alpha):
        raise ValueError("Проверьте сохранённый угол атаки.")
    mesh = deepcopy(ctx["mesh"])
    chord = float(ctx.get("chord", polar.chord_ref))
    mach, re = float(ctx.get("mach", polar.mach)), float(ctx.get("re", polar.re))
    validate_rans_mesh(mesh)
    state = _check_state(states[index], mesh.n_cells)
    history = ctx.get("history") or ()
    point = history[index] if index < len(history) else None
    opts = core.sst_resume_options(ctx, _point_cfl(point or {}))
    model = opts["turb_model"]
    if state.shape[1] != {"sa": 5, "sa-rc": 5, "sst": 6, "sa-aft": 7}.get(model):
        raise ValueError("Сохранённое поле не соответствует модели турбулентности.")
    conv = Convergence(**(ctx.get("conv") or {}))
    eligible = eligible_outer(mesh, chord)
    possible = splittable_outer(mesh, eligible)
    can_refine = bool(possible.any())
    selection = {}
    results = []
    report = dict(alpha=alpha, model=model, max_iter=int(max_iter), criteria=asdict(conv), re=re, mach=mach,
                  source=polar.label, body=int(body) if body is not None else None, refinement=None, reason="")
    cancelled = False

    def stop():
        return cancelled or (control is not None and control.stop)

    def trigger(mask, score, it):
        marked = mask & possible
        if not marked.any() or stop():
            return False
        selection.update(mask=marked, score=score)
        report.update(iteration=int(it), detected=int(mask.sum()), outer=int((mask & eligible).sum()))
        return True

    def solve(label, grid, q, budget, offset, scale, hook=None):
        def progress(message, fraction):
            nonlocal cancelled
            if hook and "iteration" in report:
                fraction = report["iteration"] / max_iter
            if callback and callback(f"{label} · {message}", offset + scale * fraction):
                cancelled = True
            return stop()
        _stage(control, alpha, f"этап: {label} ({grid.n_cells} ячеек)")
        p = core.run_rans(deepcopy(ctx["elements"]), [alpha], mach, re, progress,
                          max_iter=budget, chord=chord, mesh=grid, conv=deepcopy(conv),
                          control=control, workers=1, init={0: q.copy()}, coarse_start=False,
                          solver_opts=deepcopy(opts), refine_hook=hook)
        if "transition_recipe" in ctx:
            p.field_ctx["transition_recipe"] = deepcopy(ctx["transition_recipe"])
        return p

    def publish(p, key, label, elapsed):
        p.label = f"{polar.label} · α={alpha:g}° · {label}"
        report[key] = _row(p, elapsed, body)
        results.append(p)
        if checkpoint:
            p.field_ctx["refinement_experiment"] = deepcopy(report)
            checkpoint(tuple(results))

    if stop():
        report["reason"] = "Эксперимент остановлен."
        return results, report
    common = solve("Окно невязки", mesh, state, max_iter, 0., .5 if can_refine else 1.,
                   trigger if can_refine else None)
    shared_time = perf_counter() - start
    h = common.field_ctx["history"][0]
    if h is None or stop() or (h["outcome"] == "stopped" and not h.get("refine_requested")):
        report["reason"] = "Эксперимент остановлен до разделения расчёта."
        return results, report
    report["cfl"] = _point_cfl(h)
    if not h.get("refine_requested"):
        report["reason"] = ("До конца расчёта подходящих для сгущения колеблющихся ячеек не найдено."
                            if can_refine else "У профиля нет пар треугольников, допустимых для сгущения.")
        publish(common, "baseline", "без сгущения", shared_time)
    else:
        used = int(h["refine_iteration"])
        report.update(shared_seconds=shared_time, split_cfl=float(h["refine_cfl"]))
        remaining = max_iter - used
        q = common.field_ctx["states"][0]
        t0 = perf_counter()
        try:
            new, mapped, info = refine_outer(mesh, q, selection["mask"], scores=selection["score"], chord=chord)
            report["refinement"] = info
            # Keep only marked cells actually bisected after quality pruning
            # and the size cap. Children replacing original indices have half area.
            selection["mask"] &= new.volume[:mesh.n_cells] < .75 * mesh.volume
        except (ValueError, RuntimeError) as exc:
            report["reason"] = f"Сгущение отклонено. {exc}"
        report["transfer_seconds"] = perf_counter() - t0
        for key, label in (("baseline", "без сгущения"), ("adapted", "локальное сгущение")):
            adapted = key == "adapted"
            if stop() or (adapted and report["refinement"] is None):
                break
            t0 = perf_counter()
            p = solve(label, new if adapted else mesh, mapped if adapted else q, remaining,
                      .5 if adapted else .5 * used / max_iter, .5 if adapted else .5 * remaining / max_iter)
            elapsed = shared_time + (perf_counter() - t0) + (report["transfer_seconds"] if adapted else 0.)
            histories = p.field_ctx["history"]
            if histories[0] is None or histories[0]["outcome"] == "stopped":
                report["reason"] = "Эксперимент остановлен."
                break
            histories[0] = _history(h, histories[0], None if adapted else selection["mask"])
            publish(p, key, label, elapsed)
        if stop() and len(results) < 2:
            report["reason"] = "Эксперимент остановлен."
    for p in results:
        p.field_ctx["refinement_experiment"] = deepcopy(report)
        p.notes = [*p.notes, format_report(report)]
    return results, report


def format_report(report):
    """Plain text suitable for copying from the experiment dialog."""
    lines = [f"Локальное сгущение · α = {report['alpha']:g}° · {report['model'].upper()}",
             "Время от сохранённого поля, включая общий участок и подготовку сетки."]
    if report.get("mesh_seconds") is not None:
        lines.append(f"Исходная сетка {report['mesh_seconds']:.2f} с, начальное поле {report['seed_seconds']:.2f} с.")
    conv = report["criteria"]
    lines.append(f"Порог 10^(−{conv['orders']:g}), окно сил {conv['hold']}, "
                 f"ΔCl (отн.) {conv['cl_tol']:g}, ΔCd {conv['cd_tol']:g}.")
    if "iteration" in report:
        cfl = report["cfl"]
        lines.append(f"Перезапуск с сохранёнными настройками CFL · {cfl.get('cfl_mode', '—')}, "
                     f"начало {cfl.get('cfl_start', '—')}, предел {cfl.get('cfl_limit', '—')}.")
        lines.append(f"Разделение на попытке {report['iteration']}. Колеблющихся ячеек {report['detected']}, "
                     f"из них во внешней области около профиля {report['outer']}.")
    info = report["refinement"]
    if info:
        lines.append(f"Добавлено ячеек {info['added']}, минимум Quality новых ячеек {info['quality_min']:.3f}, "
                     f"ошибка переноса {info['conservation_error']:.3g}, "
                     f"сетка и перенос {report['transfer_seconds']:.2f} с.")
    if report["reason"]:
        lines.append(report["reason"])
    for key, title in (("baseline", "Без сгущения"), ("adapted", "Со сгущением")):
        row = report.get(key)
        if row is None:
            continue
        status = ("сошлось" if row["convergence_seconds"] is not None else
                  "строгий критерий не достигнут · " + core._RANS_POINT_STATUS.get(row["outcome"], row["outcome"]))
        lines.extend(["", f"{title} · {row['cells']} ячеек · {row['attempts']} попыток · {row['seconds']:.2f} с · {status}",
                      f"Cl = {row['cl']:.7g}, Cd = {row['cd']:.7g}" if None not in (row["cl"], row["cd"]) else "Силы недоступны.",
                      separation_text(row["separation"])])
        if "from_geometry_seconds" in row:
            lines.append(f"С учётом подготовки исходной сетки и поля {row['from_geometry_seconds']:.2f} с.")
        if row["residual"] is not None:
            lines.append(f"Итоговая R/Rfs = {row['residual']:.4g}")
    if "adapted" in report:
        b, a = report["baseline"], report["adapted"]
        if a["convergence_seconds"] and b["convergence_seconds"]:
            lines.append(f"Изменение времени до сходимости от сохранённого поля {(a['seconds']/b['seconds'] - 1)*100:+.1f} %.")
        else:
            lines.append("Сравнивать время до сходимости можно только при достижении критерия в обоих расчётах.")
    return "\n".join(lines)
