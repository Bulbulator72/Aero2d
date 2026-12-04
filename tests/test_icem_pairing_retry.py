"""A rejected curved quad can be unpaired with fresh conformal edge counts."""
import numpy as np

from aero2d.icem_pairing import pair_macros


def square_skeleton():
    points = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
    boundary = {}
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        start, end = np.asarray(points[a]), np.asarray(points[b])
        middle = np.arange(len(points), len(points) + 7)
        points.extend((start + np.arange(1, 8)[:, None] / 8 * (end-start)).tolist())
        ids = np.r_[a, middle, b]
        boundary[tuple(sorted((a, b)))] = ids if a < b else ids[::-1]
    return np.asarray(points), np.array([[0, 1, 2], [0, 2, 3]]), boundary


def test_excluded_pair_keeps_its_diagonal_and_resolves_triangle_counts():
    points, triangles, boundary = square_skeleton()
    original_points, original_triangles = points.copy(), triangles.copy()
    original_boundary = {edge: ids.copy() for edge, ids in boundary.items()}
    options = dict(min_side_cells=2, time_limit=2.)
    paired, paired_counts, paired_report = pair_macros(points, triangles, boundary, 1., **options)
    assert len(paired) == 1 and len(paired[0]) == 4
    assert (0, 2) not in paired_counts
    assert paired_report['selection']['quads'] == 1

    # Endpoint order is irrelevant, as it is for the shared-edge dictionary.
    faces, counts, report = pair_macros(points, triangles, boundary, 1.,
                                        excluded_diagonals=[(2, 0)], **options)
    assert len(faces) == 2 and all(len(face) == 3 for face in faces)
    assert (0, 2) in counts and report['selection']['quads'] == 0
    for edge, ids in boundary.items():
        assert counts[edge] == len(ids)-1
        np.testing.assert_array_equal(ids, original_boundary[edge])
    assert all(count > 0 and count % 2 == 0 for count in counts.values())
    for face in faces:
        sides = [counts[tuple(sorted((int(a), int(b))))]
                 for a, b in zip(face, np.roll(face, -1))]
        assert all((sum(sides)-2*side)//2 >= 2 for side in sides)
    np.testing.assert_array_equal(points, original_points)
    np.testing.assert_array_equal(triangles, original_triangles)


def test_empty_or_unrelated_exclusions_preserve_default_matching_and_counts():
    points, triangles, boundary = square_skeleton()
    options = dict(min_side_cells=2, time_limit=2.)
    expected_faces, expected_counts, _ = pair_macros(points, triangles, boundary, 1., **options)
    for excluded in ((), [(0, 1)], [(99, 100)]):
        faces, counts, _ = pair_macros(points, triangles, boundary, 1.,
                                      excluded_diagonals=excluded, **options)
        assert counts == expected_counts
        assert len(faces) == len(expected_faces)
        for face, expected in zip(faces, expected_faces):
            np.testing.assert_array_equal(face, expected)
