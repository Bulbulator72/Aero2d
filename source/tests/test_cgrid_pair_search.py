from collections import Counter
from types import SimpleNamespace

import numpy as np

from aero2d import icem_ogrid_exterior as exterior


def test_prefilter_rejects_an_impossible_prefix_outside_the_shared_overlap():
    def candidate(low, high):
        ids = np.arange(len(low))
        return 0., [(ids, np.linspace(0., 1., len(ids)))], 2, (np.array(low), np.array(high))

    bad = candidate([0., .7, .5, .75, 1.], [0., .8, .5, .9, 1.])
    feasible = candidate([0., .3, .5, .75, 1.], [0., .4, .5, .9, 1.])
    flap = candidate([0., .25, .5, .6, 1.], [0., .3, .5, .65, 1.])
    stats = Counter()
    actual = exterior._compatible_slot_pairs(({2: [bad, feasible]}, {2: [flap]}), (.5, .5), stats)
    _, count, (first, second) = next(actual)
    assert first is feasible and second is flap and count == 2
    assert list(actual) == []
    assert stats['screen_side_order'] == 1
    assert stats['screen_pairs'] == 2
    assert stats['screen_eligible'] == 1


def test_prefilter_accounts_for_rejected_and_eligible_pairs_separately(monkeypatch):
    def candidate(low, high):
        return 0., np.array(low), np.array(high)

    def window(path, split, reverse=False):
        return path[1:]

    paths = (
        {3: [candidate([0., .3, .2, 1.], [0., .7, .8, 1.])]},
        {3: [
            candidate([0., .3, .4, 1.], [0., .6, .7, 1.]),
            candidate([.1, .3, .4, 1.], [.2, .6, .7, 1.]),
            candidate([0., .75, .4, 1.], [0., .85, .7, 1.]),
            candidate([0., .60, .25, 1.], [0., .65, .45, 1.]),
        ]},
    )
    monkeypatch.setattr(exterior, '_seam_window', window)
    stats = Counter()
    matches = list(exterior._compatible_slot_pairs(paths, (.5, .5), stats))

    assert len(matches) == 1
    assert stats == Counter(screen_pairs=4, screen_eligible=1, screen_split=1, screen_bounds=1, screen_order=1)


def test_pair_search_reserves_trials_for_other_interval_counts(monkeypatch):
    pairs = ((10., 3, 'a'), (9., 3, 'b'), (8., 3, 'c'), (1., 4, 'd'), (0., 5, 'e'))

    def candidates(paths, splits, stats):
        stats.update(screen_pairs=len(pairs), screen_eligible=len(pairs))
        return iter(pairs)

    calls = []

    def join(picks, rings, boxes, count, *, stats):
        calls.append((count, picks))
        stats['lp_attempts'] += 1
        if picks != 'd':
            return None
        stats['lp_accepted'] += 1
        return picks

    monkeypatch.setattr(exterior, '_compatible_slot_pairs', candidates)
    monkeypatch.setattr(exterior, '_joint_slot_sides', join)
    stats = Counter()
    trials = exterior._join_slot_alternatives(None, None, None, None, None, maximum_attempts=2, stats=stats)
    assert next(trials) == 'd'
    assert calls == [(3, 'a'), (3, 'b'), (4, 'd')]
    report = exterior._slot_report(Counter(), Counter(), stats)
    assert 'Прошли первичный отбор — 5. Вне лимита перебора — 1.' in report
    assert 'Передано на согласование — 3. Из отобранных не проверено — 1.' in report
    assert 'Запусков линейной оптимизации — 3. Найдены позиции узлов — 1.' in report


def test_curved_wake_recovery_retries_with_a_shorter_tail_and_separator_axes(monkeypatch):
    separator = SimpleNamespace(clearance=.01, slope=.2)
    rings = np.zeros((4, 2)), np.ones((4, 2))
    radial = np.array([0., 1.])
    attempts = []

    def try_layout(*_rings, **options):
        axes = options.get('separator_axes', False)
        tail = options.get('slot_tail_margin', .045)
        attempts.append((axes, tail))
        if not axes or tail >= .045:
            raise exterior.CompactLayoutError('положение выходной стороны не подходит')
        return None, None, None, None, np.eye(2), {'slot_tail_margin': tail}

    monkeypatch.setattr(exterior, '_mapped_nearfield', try_layout)
    *_, plan, chosen = exterior._curved_pair_layout(
        iter([(separator, rings)]), radial, {'wake_stations': (5, 6)}, Counter())

    assert chosen is separator
    assert attempts[0] == (False, .045)
    assert any(not axes and tail < .045 for axes, tail in attempts[1:-1])
    assert attempts[-1] == (True, plan['slot_tail_margin'])
    assert plan['slot_tail_margin'] < .045
    assert plan['slot_separator'] == 'curved'
    assert plan['separator_clearance'] == separator.clearance
