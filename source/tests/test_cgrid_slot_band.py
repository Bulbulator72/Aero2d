import numpy as np

from aero2d import icem_ogrid_exterior as exterior


def _ellipse(n, center, radii, angle):
    parameter = np.arange(n) * (2 * np.pi / n)
    points = np.column_stack((radii[0] * np.cos(parameter), radii[1] * np.sin(parameter)))
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s], [-s, c]]) + center


def _rings_with_a_slot():
    main = _ellipse(34, (.5, 0.), (.5, .034), -.116)
    flap = _ellipse(26, (.97, 0.), (.206, .031), -.227)
    flap[:, 1] += main[:, 1].min() - flap[:, 1].max() - .043
    return main, flap


def test_wake_rotation_keeps_a_positive_projected_passage():
    main, flap = _rings_with_a_slot()
    initial, maximum_gap = exterior._frame(main, flap)
    preferred = -.25
    rotation, gap = exterior._wake_frame(main, flap, preferred)
    angle = lambda frame: np.arctan2(frame[1, 0], frame[0, 0])
    assert abs(angle(rotation)-preferred) < abs(angle(initial)-preferred)
    assert gap >= .65*maximum_gap
    projected_gap = (main @ rotation)[:, 1].min()-(flap @ rotation)[:, 1].max()
    np.testing.assert_allclose(gap, projected_gap, rtol=1e-12)


def test_shifted_slot_position_recovers_a_conforming_wake_layout():
    main, flap = _rings_with_a_slot()
    wake_stations = tuple(int(ring[:, 0].argmax()) for ring in (main, flap))
    options = dict(alternatives=True, wake_stations=wake_stations, slot_tail_margin=.02)

    boxes, splits, paths = exterior._layout(main, flap, 1., .2, .18, **options)
    assert list(exterior._join_slot_alternatives(paths, main, flap, boxes, splits)) == []

    boxes, splits, paths = exterior._layout(main, flap, 1., .2, .18, slot_fraction=.2, **options)
    chosen = next(exterior._join_slot_alternatives(paths, main, flap, boxes, splits))
    main_sides, main_cut = chosen[0]
    flap_sides, flap_cut = chosen[1]
    main_grids = exterior._annulus(main, 10, boxes[0], main_sides, np.full(len(main), .0004), .004)
    flap_grids = exterior._annulus(flap, 10, boxes[1], flap_sides, np.full(len(flap), .0004), .004)
    np.testing.assert_allclose(main_grids[0][-1, main_cut:], flap_grids[2][-1, flap_cut:][::-1],
                               atol=2e-13, rtol=0.)
    assert min(float(exterior._sine(grid).min()) for grid in (*main_grids, *flap_grids)) > 0.
    for ring, sides, grids in ((main, main_sides, main_grids), (flap, flap_sides, flap_grids)):
        for (ids, _), grid in zip(sides, grids):
            np.testing.assert_array_equal(grid[0], ring[ids])
    blended = exterior._annulus(main, 10, boxes[0], main_sides, np.full(len(main), .0004), .004,
                                radial_blend=.7)
    for original, improved in zip(main_grids, blended):
        np.testing.assert_array_equal(original[[0, -1]], improved[[0, -1]])


def test_bending_the_slot_keeps_common_nodes_and_fixed_cap_corners():
    main, flap = _rings_with_a_slot()
    wake_stations = tuple(int(ring[:, 0].argmax()) for ring in (main, flap))
    boxes, splits, paths = exterior._layout(
        main, flap, 1., .05, .18, alternatives=True, wake_stations=wake_stations,
        slot_tail_margin=.02, slot_fraction=.2, flexible_seam=True)
    band = .8 * .2 * .043
    trials = exterior._join_slot_alternatives(paths, main, flap, boxes, splits,
                                             seam_band=band, seam_quality=.05)
    for (main_layout, flap_layout), offsets in trials:
        if np.max(np.abs(offsets)) < 1e-7:
            continue
        main_sides, main_cut = main_layout
        flap_sides, flap_cut = flap_layout
        main_grids = exterior._annulus(main, 12, boxes[0], main_sides, np.full(len(main), .0004), .004,
                                       slot_offsets=(0, main_cut, offsets))
        flap_grids = exterior._annulus(flap, 12, boxes[1], flap_sides, np.full(len(flap), .0004), .004,
                                       slot_offsets=(2, flap_cut, offsets[::-1]))
        if min(float(exterior._sine(grid).min()) for grid in (*main_grids, *flap_grids)) > 0.:
            break
    else:
        raise AssertionError('No valid transverse slot layout was found')

    seam = main_grids[0][-1, main_cut:]
    np.testing.assert_allclose(seam, flap_grids[2][-1, flap_cut:][::-1], atol=2e-13, rtol=0.)
    np.testing.assert_array_equal(offsets[[0, -1]], 0.)
    assert np.max(np.abs(offsets)) <= band+1e-12
    assert np.all(np.abs(np.diff(offsets)) <= .3*np.diff(seam[:, 0])+1e-12)
    for ring, sides, grids in ((main, main_sides, main_grids), (flap, flap_sides, flap_grids)):
        for (ids, _), grid in zip(sides, grids):
            np.testing.assert_array_equal(grid[0], ring[ids])
