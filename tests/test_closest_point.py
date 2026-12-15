"""HBMToolbox.Tools.closest_point -- the nearest point on a triangulated surface.

Every case here is small enough to check by hand: a flat two-triangle square
for the seven regions Ericson's algorithm has to get right (a face, three
edges, three vertices), and a couple of meshes built to make sure the
candidate search does not quietly answer the *wrong* triangle instead of
raising or missing.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.Tools import closest_point as cp

#: A unit square in the z=0 plane, split into two triangles along (0,0)-(1,1).
SQUARE = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                   [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
SQUARE_TRIS = np.array([[0, 1, 2], [0, 2, 3]])


# --------------------------------------------------------------------------- #
# triangle_normals
# --------------------------------------------------------------------------- #

def test_a_flat_squares_two_triangles_share_the_same_unit_normal():
    n = cp.triangle_normals(SQUARE, SQUARE_TRIS)
    assert n.shape == (2, 3)
    assert n[0] == pytest.approx([0.0, 0.0, 1.0])
    assert n[1] == pytest.approx([0.0, 0.0, 1.0])


def test_winding_the_other_way_flips_the_normal():
    reversed_tris = SQUARE_TRIS[:, ::-1]
    n = cp.triangle_normals(SQUARE, reversed_tris)
    assert n[0] == pytest.approx([0.0, 0.0, -1.0])


def test_a_degenerate_triangle_is_the_zero_vector_not_nan():
    degenerate = np.array([[0, 1, 0]])       # a repeated vertex: zero area
    n = cp.triangle_normals(SQUARE, degenerate)
    assert n[0] == pytest.approx([0.0, 0.0, 0.0])
    assert np.isfinite(n).all()


# --------------------------------------------------------------------------- #
# nearest_on_surface -- the seven Ericson regions, all by hand
# --------------------------------------------------------------------------- #

def test_straight_above_the_interior_lands_directly_below():
    feet, tris, dist = cp.nearest_on_surface(SQUARE, SQUARE_TRIS, [[0.5, 0.5, 2.0]])
    assert feet[0] == pytest.approx([0.5, 0.5, 0.0])
    assert dist[0] == pytest.approx(2.0)


def test_above_a_shared_vertex_lands_on_it():
    feet, _tris, dist = cp.nearest_on_surface(SQUARE, SQUARE_TRIS, [[0.0, 0.0, 3.0]])
    assert feet[0] == pytest.approx([0.0, 0.0, 0.0])
    assert dist[0] == pytest.approx(3.0)


def test_above_an_edge_midpoint_lands_on_the_edge():
    feet, _tris, dist = cp.nearest_on_surface(SQUARE, SQUARE_TRIS, [[0.5, 0.0, 1.0]])
    assert feet[0] == pytest.approx([0.5, 0.0, 0.0])
    assert dist[0] == pytest.approx(1.0)


def test_beyond_a_corner_lands_on_the_nearest_vertex_not_the_edge():
    # Out past (1, 0) in both x and z: the closest point on the whole square
    # is the corner itself, not a point along either edge that meets there.
    feet, _tris, dist = cp.nearest_on_surface(SQUARE, SQUARE_TRIS, [[2.0, -1.0, 1.0]])
    assert feet[0] == pytest.approx([1.0, 0.0, 0.0])
    assert dist[0] == pytest.approx(np.linalg.norm([1.0, -1.0, 1.0]))


def test_off_to_the_side_of_an_edge_lands_perpendicular_to_it():
    # Beside the middle of the x=1 edge, not past either of its ends.
    feet, _tris, dist = cp.nearest_on_surface(SQUARE, SQUARE_TRIS, [[2.0, 0.5, 0.0]])
    assert feet[0] == pytest.approx([1.0, 0.5, 0.0])
    assert dist[0] == pytest.approx(1.0)


def test_below_the_surface_answers_the_same_foot_as_above_it():
    above, _t, _d = cp.nearest_on_surface(SQUARE, SQUARE_TRIS, [[0.3, 0.3, 5.0]])
    below, _t, _d = cp.nearest_on_surface(SQUARE, SQUARE_TRIS, [[0.3, 0.3, -5.0]])
    assert above[0] == pytest.approx(below[0])


def test_several_points_at_once_are_independent():
    feet, tris, dist = cp.nearest_on_surface(
        SQUARE, SQUARE_TRIS, [[0.5, 0.5, 2.0], [0.0, 0.0, 3.0], [0.5, 0.0, 1.0]])
    assert feet.shape == (3, 3)
    assert feet[0] == pytest.approx([0.5, 0.5, 0.0])
    assert feet[1] == pytest.approx([0.0, 0.0, 0.0])
    assert feet[2] == pytest.approx([0.5, 0.0, 0.0])
    assert dist == pytest.approx([2.0, 3.0, 1.0])


def test_a_single_flat_point_is_accepted_as_well_as_a_list():
    feet, _tris, _dist = cp.nearest_on_surface(SQUARE, SQUARE_TRIS, [0.5, 0.5, 2.0])
    assert feet.shape == (1, 3)


def test_a_surface_with_no_triangles_is_refused():
    with pytest.raises(ValueError, match="no triangles"):
        cp.nearest_on_surface(SQUARE, np.empty((0, 3), int), [[0, 0, 0]])


# --------------------------------------------------------------------------- #
# The candidate search: disparate triangle sizes must not lose the winner
# --------------------------------------------------------------------------- #

def _brute_force_nearest(vertices, triangles, point):
    """The exact answer against *every* triangle, none of them ruled out.

    Uses the same per-triangle geometry `nearest_on_surface` does (the seven
    regions are exercised by hand elsewhere above) -- what this checks is not
    that geometry but the *candidate search* in front of it: whether the
    radius it queries the KD-tree with ever rules out the triangle that was
    actually going to win.
    """
    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]
    p = np.broadcast_to(point, a.shape)
    foot = cp._closest_on_triangles(np.asarray(point, float), a, b, c)
    d = np.linalg.norm(foot - p, axis=1)
    best = int(np.argmin(d))
    return foot[best], best, float(d[best])


def test_a_small_far_triangle_still_wins_over_a_big_near_one():
    # One huge triangle whose *centroid* sits almost exactly under the query
    # point, and a tiny one tucked to the side whose actual surface is
    # genuinely closer -- a search that only trusted the nearest centroid
    # distance, without the reach term widening the candidate ball, could
    # settle for the big triangle's true (but worse) answer before ever
    # looking at the small one.
    big = np.array([[-40.0, -40.0, 5.0], [40.0, -40.0, 5.0], [0.0, 40.0, 5.0]])
    small = np.array([[10.0, 0.0, 0.0], [10.2, 0.0, 0.0], [10.1, 0.2, 0.0]])
    vertices = np.vstack([big, small])
    triangles = np.array([[0, 1, 2], [3, 4, 5]])

    query = [10.1, 0.05, 1.0]
    feet, tris, dist = cp.nearest_on_surface(vertices, triangles, [query])
    _brute_foot, brute_tri, brute_dist = _brute_force_nearest(
        vertices, triangles, query)
    assert tris[0] == brute_tri
    assert dist[0] == pytest.approx(brute_dist)
    assert tris[0] == 1, "the small nearby triangle should have won"


def test_the_candidate_search_agrees_with_brute_force_on_a_scattered_mesh():
    rng = np.random.default_rng(0)
    # Triangles of wildly different sizes, scattered around the origin, plus
    # one that spans almost the whole field -- the shape of mesh that makes a
    # fixed-k nearest-centroid search risk missing the true winner.
    vertices = []
    triangles = []
    for _ in range(30):
        centre = rng.uniform(-20, 20, size=3)
        centre[2] = 0.0
        scale = rng.uniform(0.05, 2.0)
        corners = centre + rng.uniform(-scale, scale, size=(3, 3)) * [1, 1, 0]
        base = len(vertices)
        vertices.extend(corners)
        triangles.append([base, base + 1, base + 2])
    vertices.append([-100.0, -100.0, 0.0])
    vertices.append([100.0, -100.0, 0.0])
    vertices.append([0.0, 100.0, 0.0])
    triangles.append([len(vertices) - 3, len(vertices) - 2, len(vertices) - 1])
    vertices = np.asarray(vertices)
    triangles = np.asarray(triangles)

    queries = rng.uniform(-25, 25, size=(20, 3))
    queries[:, 2] = rng.uniform(0.1, 5.0, size=20)
    feet, tris, dist = cp.nearest_on_surface(vertices, triangles, queries)
    for i, q in enumerate(queries):
        _bf_foot, bf_tri, bf_dist = _brute_force_nearest(vertices, triangles, q)
        assert dist[i] == pytest.approx(bf_dist, abs=1e-9), f"query {i}"
        assert feet[i] == pytest.approx(_bf_foot, abs=1e-9), f"query {i}"


def test_many_triangles_all_answer_their_own_correct_nearest_point():
    # A 5x5 grid of unit squares (50 triangles): pick the centre of a cell
    # somewhere in the middle and check the projection lands exactly there,
    # not on a neighbouring cell the candidate search let slip through.
    rng = np.arange(6.0)
    xs, ys = np.meshgrid(rng, rng)
    vertices = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])

    def idx(i, j):
        return i * 6 + j

    triangles = []
    for i in range(5):
        for j in range(5):
            triangles.append([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)])
            triangles.append([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)])
    triangles = np.array(triangles)

    feet, _tris, dist = cp.nearest_on_surface(
        vertices, triangles, [[2.5, 3.5, 4.0]])
    assert feet[0] == pytest.approx([2.5, 3.5, 0.0])
    assert dist[0] == pytest.approx(4.0)


# --------------------------------------------------------------------------- #
# project_onto_surface -- Node Project's own question
# --------------------------------------------------------------------------- #

def test_projecting_from_above_offsets_upward():
    proj, tris = cp.project_onto_surface(
        SQUARE, SQUARE_TRIS, [[0.5, 0.5, 3.0]], offset=0.5)
    assert proj[0] == pytest.approx([0.5, 0.5, 0.5])
    assert tris[0] in (0, 1)


def test_projecting_from_below_offsets_downward():
    proj, _tris = cp.project_onto_surface(
        SQUARE, SQUARE_TRIS, [[0.5, 0.5, -3.0]], offset=0.5)
    assert proj[0] == pytest.approx([0.5, 0.5, -0.5])


def test_zero_offset_lands_exactly_on_the_surface():
    proj, _tris = cp.project_onto_surface(
        SQUARE, SQUARE_TRIS, [[0.2, 0.2, 9.0]], offset=0.0)
    assert proj[0] == pytest.approx([0.2, 0.2, 0.0])


def test_a_point_exactly_on_the_surface_still_picks_a_side():
    # dot(p - foot, normal) == 0 exactly: the sign rule takes "on the fence"
    # as positive, which is what keeps this from raising or picking randomly.
    proj, _tris = cp.project_onto_surface(
        SQUARE, SQUARE_TRIS, [[0.5, 0.5, 0.0]], offset=1.0)
    assert proj[0] == pytest.approx([0.5, 0.5, 1.0])


def test_several_points_project_independently():
    proj, tris = cp.project_onto_surface(
        SQUARE, SQUARE_TRIS, [[0.5, 0.5, 2.0], [0.5, 0.5, -2.0]], offset=1.0)
    assert proj[0] == pytest.approx([0.5, 0.5, 1.0])
    assert proj[1] == pytest.approx([0.5, 0.5, -1.0])
    assert len(tris) == 2


def test_a_locator_answers_what_the_one_shot_functions_do():
    from HBMToolbox.Tools.closest_point import (
        SurfaceLocator,
        nearest_on_surface,
        project_onto_surface,
    )

    rng = np.random.default_rng(3)
    vertices = rng.random((40, 3)) * 10.0
    triangles = np.array([rng.choice(40, 3, replace=False) for _ in range(60)])
    points = rng.random((25, 3)) * 12.0 - 1.0
    locator = SurfaceLocator(vertices, triangles)
    for mine, theirs in zip(locator.nearest(points),
                            nearest_on_surface(vertices, triangles, points), strict=True):
        assert np.array_equal(mine, theirs)
    for mine, theirs in zip(locator.project(points, offset=0.3),
                            project_onto_surface(vertices, triangles, points, offset=0.3),
                            strict=True):
        assert np.array_equal(mine, theirs)


def test_a_triangle_with_no_area_is_not_an_answer():
    # A collapsed shell -- one node written twice, as decks do -- beside a real
    # triangle. The region test divides by nothing on it and answers NaN, and
    # a NaN among the candidates used to win the argmin: 23 of 25 random
    # points came back NaN from a mesh with two such triangles in sixty.
    from HBMToolbox.Tools.closest_point import nearest_on_surface

    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                         [0.2, 0.2, 0.0], [0.6, 0.6, 0.0]])
    triangles = np.array([[3, 3, 4], [0, 1, 2]])
    feet, ids, dist = nearest_on_surface(vertices, triangles, [[0.3, 0.3, 1.0]])
    assert np.isfinite(feet).all()
    assert ids.tolist() == [1]
    assert feet[0] == pytest.approx([0.3, 0.3, 0.0])
    assert dist[0] == pytest.approx(1.0)


def test_a_collinear_triangle_still_answers_on_its_segment():
    from HBMToolbox.Tools.closest_point import nearest_on_surface

    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    feet, _ids, dist = nearest_on_surface(vertices, [[0, 1, 2]], [[1.9, 0.5, 0.0]])
    assert feet[0] == pytest.approx([1.9, 0.0, 0.0])
    assert dist[0] == pytest.approx(0.5)


def test_a_surface_of_nothing_but_points_answers_its_nearest_corner():
    # Three corners on one spot: the region test has nothing to divide by.
    from HBMToolbox.Tools.closest_point import nearest_on_surface

    vertices = np.array([[1.0, 2.0, 3.0]] * 3 + [[5.0, 2.0, 3.0]] * 3)
    feet, ids, dist = nearest_on_surface(vertices, [[0, 1, 2], [3, 4, 5]],
                                         [[4.0, 2.0, 3.0]])
    assert feet[0] == pytest.approx([5.0, 2.0, 3.0])
    assert ids.tolist() == [1] and dist[0] == pytest.approx(1.0)


@pytest.mark.parametrize("height", [0.01, 1.0])
def test_all_points_at_once_find_what_each_alone_finds(height):
    rng = np.random.default_rng(5)
    n = 30
    x, y = np.meshgrid(np.linspace(0, 6, n), np.linspace(0, 6, n))
    vertices = np.column_stack([x.ravel(), y.ravel(), 0.3 * np.sin(x * y).ravel()])
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1))
    a = (j * n + i).ravel()
    triangles = np.concatenate([np.column_stack([a, a + 1, a + n]),
                                np.column_stack([a + 1, a + n + 1, a + n])])
    # one large triangle widens every provable ball
    vertices = np.vstack([vertices, [[-5, -5, -2], [12, -5, -2], [-5, 12, -2]]])
    triangles = np.vstack([triangles, [[n * n, n * n + 1, n * n + 2]]])
    locator = cp.SurfaceLocator(vertices, triangles, backend="python")
    points = vertices[rng.integers(0, n * n, 400)] + rng.normal(0, height, (400, 3))
    feet, ids, distances = locator.nearest(points)
    one = [locator._one(p) for p in points]
    assert np.array_equal(feet, np.array([f for f, _, _ in one]))
    assert np.array_equal(distances, np.array([d for _, _, d in one]))
    assert np.array_equal(ids, np.array([t for _, t, _ in one]))


# --------------------------------------------------------------------------- #
# the compiled search answers what the Python one does
# --------------------------------------------------------------------------- #

def _compiled_or_skip():
    try:
        from HBMToolbox.DynaParser import _dynaparser_rs as mod
    except ImportError:
        mod = None
    if mod is None or not hasattr(mod, "GridSurface"):
        pytest.skip("the compiled extension is not built")


def _both(vertices, triangles, points):
    py = cp.SurfaceLocator(vertices, triangles, backend="python").nearest(points)
    rs = cp.SurfaceLocator(vertices, triangles, backend="rust").nearest(points)
    return py, rs


def _same(py, rs, exact_ids=True):
    # where a foot lies on an edge two triangles share, the two compute it a rounding error
    # apart (the Python dot products are einsum's, the compiled ones plain), and either may
    # win; the distance is the same then, which is all a caller can rely on
    if exact_ids:
        assert (py[1] == rs[1]).all()
    assert np.allclose(py[0], rs[0], atol=1e-12, rtol=0)
    assert np.allclose(py[2], rs[2], atol=1e-12, rtol=0)


def test_compiled_nearest_equals_python_on_a_random_surface():
    _compiled_or_skip()
    rng = np.random.default_rng(5)
    nx = 14
    xs, ys = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, nx), indexing="ij")
    v = np.stack([xs, ys, 0.1 * rng.standard_normal(xs.shape)], axis=-1).reshape(-1, 3)
    tris = []
    for i in range(nx - 1):
        for j in range(nx - 1):
            a, b, c, d = i * nx + j, i * nx + j + 1, (i + 1) * nx + j + 1, (i + 1) * nx + j
            tris += [[a, b, c], [a, c, d]]
    pts = rng.uniform(-0.3, 1.3, size=(3000, 3))
    _same(*_both(v, np.array(tris), pts), exact_ids=False)


def test_compiled_nearest_equals_python_on_ties_and_degenerates():
    _compiled_or_skip()
    # points that lie on a vertex or edge shared by several triangles (equally near: the
    # lowest index wins), on a flat mesh with a collapsed triangle and a duplicated one
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 0], [2, 0, 0],
                  [3, 0, 0], [4, 0, 0]], dtype=float)
    t = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [5, 6, 7], [0, 1, 4], [1, 5, 5]])
    pts = np.array([[0.5, 0.5, 1.0], [0.5, 0.5, -1.0], [0.5, 0.0, 0.5], [1.0, 0.5, 0.3],
                    [0.0, 0.0, 1.0], [3.0, 0.0, 1.0], [6.0, 1.0, 0.0], [0.5, 0.5, 0.0],
                    [2.5, 0.0, 0.0], [1.5, 2.0, 0.0]])
    py, rs = _both(v, t, pts)
    _same(py, rs)
    assert rs[1][0] == 0 and rs[1][2] == 0          # the lowest of the equally near


def test_compiled_nearest_equals_python_with_many_equal_distances():
    _compiled_or_skip()
    # a regular grid of points over a regular mesh: many exact ties
    n = 6
    xs, ys = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float), indexing="ij")
    v = np.stack([xs, ys, np.zeros_like(xs)], axis=-1).reshape(-1, 3)
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j
            tris += [[a, b, c], [a, c, d]]
    axis = np.arange(-1, n + 1) * 0.5
    gx, gy, gz = np.meshgrid(axis, axis, [-1.0, 0.0, 1.0])
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    _same(*_both(v, np.array(tris), pts))
