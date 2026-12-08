import csv

import numpy as np

from aero2d import core, rans
from aero2d.rans import RansOutcome, RansResult


def test_only_accepted_results_seed_later_angles(monkeypatch):
    alphas = np.arange(3, dtype=float)
    attempts = []
    manual = np.array([4.0])

    def solve(solver, alpha, field, source, *args):
        attempts.append((field, source))
        if alpha == 1.0:
            return RansResult(alpha, 0., 0., 0., 0., 0., False, 8, state=manual,
                              status="принято вручную; откатов: 1", outcome=RansOutcome.MANUAL)
        return RansResult(alpha, 0., 0., 0., 0., 0., False, 9, state=np.array([5.0]),
                          status="неустойчиво", outcome=RansOutcome.FAILED)

    monkeypatch.setattr(rans, "_solve_angle", solve)
    results = [None] * 3
    rans._solve_sequence(None, alphas, range(3), {}, results, 10, False, None, None,
                         lambda *_: False, lambda *_: False)

    assert attempts[:2] == [(None, None), (None, None)]
    assert attempts[2][0] is manual and attempts[2][1] == 1.0
    assert rans._keep_state(results[1])


def test_outcome_persists_in_session_and_csv(tmp_path):
    alpha = np.arange(4, dtype=float)
    values = np.array([0.1, 0.2, 0.3, np.nan])
    histories = [{"outcome": key.value} for key in
                 (RansOutcome.CONVERGED, RansOutcome.FORCES_STABLE, RansOutcome.MANUAL)]
    polar = core.Polar("Профиль", "rans", 0.1, alpha, values, values, values,
                       np.array([True, True, True, False]),
                       field_ctx={"method": "rans", "history": histories + [None]})
    session = str(tmp_path / "результат.a2d")
    core.save_session([polar], session)
    loaded, = core.load_session(session)
    path = tmp_path / "поляра.csv"
    core.save_csv([loaded], path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))

    assert [row["статус RANS"] for row in rows] == [
        "Сошлось", "Принято по силам", "Принято вручную", "Не рассчитано",
    ]
