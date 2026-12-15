"""The offset layer of seeds under the skin (tetmesh._offset_seed) and its use.

The seeds join the Delaunay start of the recovery so that tets of four hull
nodes across nearly flat regions do not form. The properties that matter, on
synthetic hulls (the anatomical parts the figures come from are not in the
repository): every seed is strictly inside and keeps a clear distance from the
skin and from the other seeds, thin regions get none, the result does not
depend on the order of the triangles, the recovery with the seeds is verified
independently and cannot fail because of them, and the whole mesher
(``mesh_hull``) reaches 10 deg on a flat body where the plain recovery plus
refinement does not.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.Tools.tetmesh._offset_seed import offset_seeds, triangle_geometry
from HBMToolbox.Tools.tetmesh._refine_seed import inside_body, surface_distance
from HBMToolbox.Tools.tetmesh.recover import tetrahedralize
from HBMToolbox.Tools.tetmesh.refine import Tuning, _rust_module, mesh_hull
from HBMToolbox.Tools.tetmesh.verify import verify_tets

from test_tetmesh_recover import hull_of, quad_cube

BACKENDS = pytest.mark.parametrize("backend", ["python", "rust:strict"])


def _need(backend):
    if backend == "rust:strict" and _rust_module() is None:
        pytest.skip("the compiled refinement is not built")


def grid_box(nx, ny, nz, size, bump=0.0, seed=1):
    """A box of ``nx * ny * nz`` cells, alternating diagonals; ``bump`` roughens top and bottom."""
    rng = np.random.default_rng(seed)
    index: dict = {}
    pts: list = []

    def node(i, j, k):
        if (i, j, k) not in index:
            index[i, j, k] = len(pts)
            pts.append([i * size[0] / nx, j * size[1] / ny, k * size[2] / nz])
        return index[i, j, k]

    tris: list = []

    def quad(a, b, c, d, flip):
        tris.extend([(a, b, c), (a, c, d)] if flip else [(a, b, d), (b, c, d)])

    for i in range(nx):
        for j in range(ny):
            flip = (i + j) % 2 == 0
            quad(node(i, j, 0), node(i, j + 1, 0), node(i + 1, j + 1, 0), node(i + 1, j, 0), flip)
            quad(node(i, j, nz), node(i + 1, j, nz), node(i + 1, j + 1, nz), node(i, j + 1, nz),
                 flip)
    for i in range(nx):
        for k in range(nz):
            flip = (i + k) % 2 == 0
            quad(node(i, 0, k), node(i + 1, 0, k), node(i + 1, 0, k + 1), node(i, 0, k + 1), flip)
            quad(node(i, ny, k), node(i, ny, k + 1), node(i + 1, ny, k + 1), node(i + 1, ny, k),
                 flip)
    for j in range(ny):
        for k in range(nz):
            flip = (j + k) % 2 == 0
            quad(node(0, j, k), node(0, j, k + 1), node(0, j + 1, k + 1), node(0, j + 1, k), flip)
            quad(node(nx, j, k), node(nx, j + 1, k), node(nx, j + 1, k + 1), node(nx, j, k + 1),
                 flip)
    pts = np.array(pts)
    if bump:
        top, bottom = np.isclose(pts[:, 2], size[2]), np.isclose(pts[:, 2], 0.0)
        pts[top, 2] += bump * rng.standard_normal(top.sum())
        pts[bottom, 2] -= bump * rng.standard_normal(bottom.sum())
    return hull_of(pts, tris)


def ellipsoid(n, axes):
    """The convex hull of ``n`` well spread points on an ellipsoid: a smooth, flat-ish body."""
    from scipy.spatial import ConvexHull

    i = np.arange(n) + 0.5
    phi, theta = np.arccos(1.0 - 2.0 * i / n), np.pi * (1.0 + 5.0 ** 0.5) * i
    pts = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)],
                   axis=1) * np.array(axes)
    tri = ConvexHull(pts).simplices.copy()
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    outward = np.einsum("ij,ij->i", np.cross(b - a, c - a), (a + b + c) / 3.0) > 0.0
    tri[~outward] = tri[~outward][:, [0, 2, 1]]
    return hull_of(pts, [tuple(t) for t in tri])


def local_length(hull):
    """Mean edge length of the hull triangles at each node, as the seeding measures it."""
    tri = hull.tri_index
    total, count = np.zeros(len(hull.points)), np.zeros(len(hull.points))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        length = np.linalg.norm(hull.points[tri[:, i]] - hull.points[tri[:, j]], axis=1)
        for col in (i, j):
            np.add.at(total, tri[:, col], length)
            np.add.at(count, tri[:, col], 1.0)
    return total, count


@pytest.mark.parametrize("hull", [
    pytest.param(grid_box(4, 4, 3, (4.0, 4.0, 3.0), bump=0.01), id="bumpy box"),
    pytest.param(ellipsoid(150, (3.0, 2.0, 1.5)), id="ellipsoid"),
])
def test_seeds_inside_clear_of_the_skin_and_apart(hull):
    seeds = offset_seeds(hull.points, hull.tri_index, alpha=0.5)
    assert len(seeds) > 20
    tri_pts = hull.points[hull.tri_index]
    assert inside_body(seeds, tri_pts).all()
    h = np.mean(np.linalg.norm(tri_pts[:, 1] - tri_pts[:, 0], axis=1))
    # clear of every hull triangle: 0.7 of a depth of at least 0.75 * 0.5 local edge lengths
    skin = surface_distance(seeds, tri_pts, 10.0 * h)
    assert skin.min() >= 0.15 * h
    # no two seeds nearer than the thinning gap (0.5 of the local length, a bit less for jitter)
    from scipy.spatial import cKDTree
    gap = cKDTree(seeds).query(seeds, k=2)[0][:, 1]
    total, count = local_length(hull)
    assert gap.min() >= 0.4 * (total[total > 0] / count[total > 0]).min()


def test_one_seed_in_a_cube_where_the_corners_meet():
    """The eight corners of a unit cube all want the centre: thinning leaves one."""
    hull = quad_cube()
    seeds = offset_seeds(hull.points, hull.tri_index, alpha=0.5, jitter=0.0)
    assert len(seeds) == 1
    assert ((seeds[0] > 0.4) & (seeds[0] < 0.7)).all()


def test_off_and_modes():
    hull = grid_box(3, 3, 3, (3.0, 3.0, 3.0))
    assert offset_seeds(hull.points, hull.tri_index, alpha=0.0).shape == (0, 3)
    face = offset_seeds(hull.points, hull.tri_index, mode="face")
    node = offset_seeds(hull.points, hull.tri_index, mode="node")
    assert len(face) > 0 and len(node) > 0
    assert inside_body(face, hull.points[hull.tri_index]).all()
    with pytest.raises(ValueError):
        offset_seeds(hull.points, hull.tri_index, mode="edge")


def test_thin_regions_get_no_seeds():
    """A plate 0.4 edge lengths thick: nothing between its two skins to hang a seed on."""
    plate = grid_box(8, 8, 1, (8.0, 8.0, 0.4))
    assert len(offset_seeds(plate.points, plate.tri_index, alpha=0.5)) == 0
    # the same skin, thick enough: seeds under it
    thick = grid_box(8, 8, 3, (8.0, 8.0, 3.0))
    assert len(offset_seeds(thick.points, thick.tri_index, alpha=0.5)) > 0
    # and a depth that would reach through the body is cut or dropped, never put outside
    mid = grid_box(6, 6, 2, (6.0, 6.0, 2.0))
    seeds = offset_seeds(mid.points, mid.tri_index, alpha=0.9, min_thickness=0.5)
    assert inside_body(seeds, mid.points[mid.tri_index]).all()


def test_order_of_the_triangles_does_not_matter():
    hull = ellipsoid(120, (3.0, 2.0, 1.5))
    a = offset_seeds(hull.points, hull.tri_index)
    perm = np.random.default_rng(3).permutation(len(hull.tri_index))
    b = offset_seeds(hull.points, hull.tri_index[perm])
    assert len(a) == len(b)
    assert np.allclose(a, b, atol=1e-9)


def test_triangle_geometry_normals_point_outward():
    hull = ellipsoid(60, (2.0, 1.0, 1.0))
    n, ang = triangle_geometry(hull.points, hull.tri_index)
    centre = hull.points[hull.tri_index].mean(axis=1)
    assert (np.einsum("ij,ij->i", n, centre) > 0).all()
    assert np.allclose(ang.sum(axis=1), np.pi)


def test_recovery_with_seeds_is_verified_and_keeps_the_hull():
    hull = ellipsoid(150, (3.0, 2.0, 1.5))
    seeds = offset_seeds(hull.points, hull.tri_index)
    res = tetrahedralize(hull, seeds=seeds)
    assert np.array_equal(res.points[:len(hull.points)], hull.points)
    assert res.steiner == len(res.points) - len(hull.points) > 0
    assert res.stats["seeds_rejected"] == 0
    # the seeds that the mesh uses are the points after the hull's, in order
    assert np.allclose(res.points[len(hull.points):len(hull.points) + 3], seeds[:3])
    rep = verify_tets(hull.tri_index, res.points, res.tets,
                      boundary_coords=hull.points[np.unique(hull.tri_index)])
    assert rep.ok, rep.text()


def test_seeds_that_break_the_recovery_are_left_out():
    """A seed far outside the hull fails the start; the run is repeated without seeds."""
    hull = quad_cube()
    res = tetrahedralize(hull, seeds=np.array([[3.0, 3.0, 3.0]]))
    assert res.stats["seeds_rejected"] in (0, 1)
    assert res.steiner == 0
    rep = verify_tets(hull.tri_index, res.points, res.tets,
                      boundary_coords=hull.points[np.unique(hull.tri_index)])
    assert rep.ok, rep.text()


@BACKENDS
def test_mesh_hull_reaches_ten_degrees_on_a_flat_body(backend):
    """300 nodes on a 3 x 2 x 1 ellipsoid: with the offset layer 10 deg in a few seconds.

    Without it (``Tuning(offset=0)``) the same run stops with 30 free tets below the limit
    after most of a minute (measured, not asserted: the time would double this test).
    """
    _need(backend)
    hull = ellipsoid(300, (3.0, 2.0, 1.0))
    tri = hull.points[hull.tri_index]
    edge = np.mean(np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1))
    max_volume = (2.0 * edge) ** 3 / 8.485
    res = mesh_hull(hull, max_volume=max_volume, min_dihedral=10.0, max_seconds=60,
                    backend=backend)
    assert res.stats["seeds"] > 100 and res.stats["seeds_rejected"] == 0
    rep = verify_tets(hull.tri_index, res.points, res.tets, max_volume=max_volume,
                      min_dihedral=10.0, constrained=True, shell_ids=hull.shell_ids,
                      boundary_coords=hull.points[np.unique(hull.tri_index)])
    assert rep.ok, rep.text()
    assert res.stop_reason == "converged" and res.free_below == 0
    assert np.array_equal(res.points[:len(hull.points)], hull.points)


@BACKENDS
def test_mesh_hull_without_the_layer_is_the_plain_pipeline(backend):
    _need(backend)
    hull = quad_cube()
    res = mesh_hull(hull, max_volume=0.05, tuning=Tuning(offset=0.0), backend=backend)
    assert res.stats["seeds"] == 0 and res.stats["seeds_rejected"] == 0
    assert res.ok
    assert res.seconds >= res.stats["recovery_seconds"] > 0.0


def test_a_capped_thickness_is_the_full_one_up_to_the_cap():
    from HBMToolbox.Tools.tetmesh._offset_seed import _thickness

    rng = np.random.default_rng(0)
    tri = rng.normal(size=(300, 3, 3))
    base = rng.normal(size=(200, 3))
    d = rng.normal(size=(200, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    tmin = np.full(200, 1e-9)
    full = _thickness(base, d, tri, tmin)
    cap = rng.uniform(0.2, 3.0, 200)
    assert np.array_equal(_thickness(base, d, tri, tmin, cap, pairs=1000),
                          np.where(full <= cap, full, np.inf))


def test_seed_queries_agree_between_backends():
    if _rust_module() is None:
        pytest.skip("the compiled refinement is not built")
    from HBMToolbox.Tools.tetmesh._refine_seed import _rust_module as seed_module
    if seed_module("rust") is None:
        pytest.skip("the compiled seed queries are not built")
    hull = grid_box(6, 5, 4, (6.0, 5.0, 4.0), bump=0.2)
    tri_pts = hull.points[hull.tri_index]
    rng = np.random.default_rng(9)
    p = rng.uniform(-1.0, 7.0, size=(4000, 3))
    # a few exactly on the grid's nodes and the box's faces
    p[:50] = hull.points[rng.integers(0, len(hull.points), 50)]
    p[50:80, 0] = 0.0
    assert (inside_body(p, tri_pts, backend="python")[80:]
            == inside_body(p, tri_pts, backend="rust:strict")[80:]).all()
    want = surface_distance(p, tri_pts, 1.5, backend="python")
    got = surface_distance(p, tri_pts, 1.5, backend="rust:strict")
    near = want < 1.5
    assert (got < 1.5).tolist() == near.tolist()
    assert np.allclose(got[near], want[near], atol=1e-9)
    assert np.isinf(got[~near]).all()


def test_seed_points_agree_between_backends():
    from HBMToolbox.Tools.tetmesh._refine_seed import _rust_module as seed_module
    from HBMToolbox.Tools.tetmesh._refine_seed import seed_points
    from HBMToolbox.Tools.tetmesh.refine import _Uniform
    if seed_module("rust") is None:
        pytest.skip("the compiled seed queries are not built")
    hull = grid_box(5, 4, 4, (5.0, 4.0, 4.0), bump=0.15)
    size = _Uniform(0.5)
    args = (hull.points, hull.tri_index, size, hull.points)
    py = seed_points(*args, spacing=1.0, backend="python")
    rs = seed_points(*args, spacing=1.0, backend="rust:strict")
    assert len(py) > 100
    assert py.shape == rs.shape
    assert np.array_equal(py, rs)
