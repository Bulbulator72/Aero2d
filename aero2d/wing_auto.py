"""One bounded retry of a swept half-wing, using measured cell quality."""
from pathlib import Path
import tempfile

import numpy as np

from .wing_quality import LIMITS


def assess(mesh, z, count, rows):
    """Separate hard display limits from early warnings used only for sizing."""
    x, y, h = mesh.centers.T
    span = z[count]
    cap_end = z[count+rows]
    tip = mesh.wall[mesh.wall[:, :, 2] == mesh.span]
    chord = np.ptp(tip[:, 0])
    dx = (x-mesh.mid_x)/chord
    dy = (y-mesh.mid_y)/chord
    behind = h > cap_end
    along = h < span
    near = (np.abs(dx) < .6) & (np.abs(dy) < .25)
    end = near & ~along & ~behind
    root = h < .1*span
    te = behind & (dx > .25) & (dx < 1.8) & (np.abs(dy) < .65)
    fail = np.zeros(len(x), bool)
    for name, (limit, _) in LIMITS.items():
        v = mesh.metrics[name]
        fail |= ~np.isfinite(v) | ((v < limit) if limit >= 0 else (v > -limit))
    thin = mesh.q < .04
    jump = mesh.metrics["Volume change"] > 4
    # Sample actual triangle edges on the last span interval, in local chords.
    sample = near & along & (h > z[count-1])
    ids = mesh.prisms[sample[len(mesh.cells):], 3:]
    tri = mesh.points[ids]
    lengths = np.linalg.norm(tri-np.roll(tri, 1, axis=1), axis=2)
    p90 = float(np.percentile(lengths, 90)/chord) if len(ids) else 0.
    flags = {
        "корень": root & (thin | fail),
        "размах": along & ~root & (thin | fail),
        "стык": along & jump,
        "торец": end & (jump | fail),
        "за торцом": behind & ~te & (thin | fail),
        "задняя кромка": te & (thin | fail | jump),
    }
    counts = {key: int(mask.sum()) for key, mask in flags.items()}
    risk = thin | jump | fail
    return counts, p90, (int(fail.sum()), int(risk.sum()), p90)


def recommend(counts, p90):
    # Modes are cumulative presets. Choose the most specific applicable one.
    mode = 0
    if counts["размах"]:
        mode = 1
    if counts["за торцом"]:
        mode = 2
    if counts["корень"]:
        mode = 3
    if counts["задняя кромка"]:
        mode = 4
    if counts["стык"]:
        mode = 5
    if counts["торец"]:
        mode = 6
    return mode, p90 > .045


def settings(mode):
    return dict(compact=mode >= 1, relax_tip=mode >= 2, grade_span=mode >= 3,
                thin_tail=mode >= 4, match_section=mode >= 5, match_cap=mode >= 6)


def build(root, count, geometry, params, report):
    from .wing_cblock import demo
    from .wing_view import Volume

    def trial(parent, mode, refine):
        case = demo(parent, count, geometry, **params, **settings(mode), refine_outer=refine)
        mesh = Volume(case/"preview.npz")
        with np.load(case/"cblock.npz") as data:
            z = data["z"]
        counts, edge, score = assess(mesh, z, count, params["rows"])
        report("C-блок · " + " · ".join(f"{k} {v}" for k, v in counts.items()) +
               f" · P90 ребра у торца {100*edge:.2f} % хорды · вне ориентиров {score[0]}")
        return case, mesh, score, recommend(counts, edge), z

    # Only the selected case leaves this private scratch directory.
    with tempfile.TemporaryDirectory(dir=root, prefix="auto_") as work:
        best = trial(work, 0, False)
        mode, refine = best[3]
        chosen = 0
        if mode or refine:
            report("Автоподбор · проверяю скорректированную сетку")
            try:
                candidate = trial(work, mode, refine)
            except ValueError as exc:
                report(f"Коррекция отклонена · {exc}")
            else:
                if candidate[2] < best[2]:
                    best, chosen = candidate, mode
                else:
                    report("Коррекция не улучшила оценку, оставлен обычный шаг")
        case, mesh, score, _, z = best
        dest = Path(root)/case.name
        if dest.exists():
            raise FileExistsError(dest)
        case.rename(dest)
        text = (f"Шаг у корня {1000*z[1]:.2f} мм · у торца {1000*(z[count]-z[count-1]):.2f} мм"
                f"\n90 % рёбер у торца ≤ {100*score[2]:.2f} % хорды")
        with np.load(dest/"cblock.npz") as data:
            if data["refine_outer"]:
                text += "\nСгущён переход к внешней сетке"
        return dest, mesh, chosen, text
