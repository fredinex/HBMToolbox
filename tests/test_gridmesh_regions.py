"""A closed hull cut into regions at planes."""

import numpy as np
import pytest
from HBMToolbox.Tools import _regions as rg
from HBMToolbox.Tools import blockmesh as bm
from HBMToolbox.Tools import gridmesh as gm

from test_gridmesh_sweep import tube


def closed(region):
    edges = np.sort(region.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return (counts == 2).all()


def test_two_cuts_make_three_closed_regions_of_the_whole_volume():
    points, triangles, _ = tube(lambda s: 4.0 + 2.0 * np.sin(np.pi * s), length=40.0)
    triangles = gm._oriented(points, triangles)
    whole = gm._signed_volume(points, triangles)
    regions, cuts = rg.split(points, triangles, [((0, 0, 10.3), (0, 0, 1)),
                                                 ((0.5, 0, 27.1), (0.1, 0, 1))])
    assert len(regions) == 3 and len(cuts) == 3 - 1
    assert sum(gm._signed_volume(r.points, r.triangles) for r in regions) == \
        pytest.approx(whole, rel=1e-9)
    assert all(closed(r) for r in regions)
    assert [r.cuts for r in regions] == [[1], [1, 2], [2]]
    middle = regions[1]
    for k in (1, 2):
        cap = middle.triangles[middle.cap(k)]
        normal = cuts[k - 1].normal
        d = (middle.points[cap.ravel()] - cuts[k - 1].point) @ normal
        assert np.abs(d).max() < 1e-9                  # the cap lies in its plane
    # the loop's points are shared, bit for bit, by both sides
    shared = {tuple(p) for p in regions[0].points} & {tuple(p) for p in regions[1].points}
    assert len(shared) == len(cuts[0].loop)


def test_a_plane_that_misses_the_body_or_crosses_a_cap_is_refused():
    points, triangles, _ = tube(lambda s: 4.0)
    triangles = gm._oriented(points, triangles)
    with pytest.raises(gm.GridMeshError, match="does not cut"):
        rg.split(points, triangles, [((0, 0, 100), (0, 0, 1))])
    with pytest.raises(gm.GridMeshError, match="cap of an earlier cut"):
        rg.split(points, triangles, [((0, 0, 20), (0, 0, 1)), ((0, 0, 20), (1, 0, 0))])


def bulb_ends():
    """A shaft between two wide ends, closed by flat caps: radius 7 + 3 cos(2 pi s)."""
    return tube(lambda s: 7.0 + 3.0 * np.cos(2 * np.pi * s), length=60.0, n=64, stations=61)


def test_a_body_meshed_by_regions_shares_the_nodes_on_its_cuts():
    points, triangles, _ = bulb_ends()
    cuts = [((0, 0, 21.0), (0, 0, 1)), ((0, 0, 39.0), (0, 0, 1))]
    points = np.vstack([points, [1e13, 1e13, 1e13]])
    result = gm.compute_body(points, triangles, 1.5, cuts=cuts)
    report = result.report
    assert result.ok, report.text()
    assert report.regions == 3 and report.hexahedra == report.cells
    assert report.negative_cells == 0 and report.min_jacobian > gm.TARGET_JACOBIAN
    assert result.mesh.check().pieces == 1                  # one mesh: the cuts' nodes shared
    assert abs(report.volume_error) < 0.03
    text = report.text()
    assert "3 regions" in text and "region 2: swept" in text
    assert "region 1: overlay grid" in text and "nodes shared on 2 cut(s)" in text


def test_a_cut_in_an_eccentric_flare_keeps_its_column_to_the_body():
    """A shaft that widens into a bulb leaning to one side, cut in the flare: the body leans
    back over one side of the cut's section, so a column of the section's footprint leaves
    it after a layer. The column ends there, and the first grid does."""
    def radius(s):
        t = np.clip((0.4 - s) / 0.3, 0.0, 1.0)
        return 6.0 + 5.0 * (3 * t * t - 2 * t ** 3)

    points, triangles, _ = tube(radius, length=45.0, n=48, stations=46)
    lean = np.clip((18.0 - points[:, 2]) / 13.5, 0.0, 1.0)
    points[:, 0] += 3.0 * (3 * lean ** 2 - 2 * lean ** 3)
    nrm = (0, 0, 1)
    cuts = [((3.0 * (3 * (11 / 13.5) ** 2 - 2 * (11 / 13.5) ** 3), 0, 7.0), nrm),
            ((0, 0, 32.0), nrm)]
    result = gm.compute_body(points, triangles, 2.0, cuts=cuts)
    report = result.report
    assert result.ok, report.text()
    assert report.negative_cells == 0 and report.min_jacobian > 0.45
    line = next(t for t in report.text().splitlines() if t.lstrip().startswith("region 1"))
    assert "grids tried" not in line


def test_the_regions_of_the_cuts_before_meshing():
    points, triangles, _ = bulb_ends()
    cuts = [((0, 0, 15.0), (0, 0, 1)), ((0, 0, 45.0), (0, 0, 1))]
    regions = gm.cut_regions(points, triangles, cuts)
    assert [r.cuts for r in regions] == [(1,), (1, 2), (2,)]
    assert [r.default for r in regions] == ["overlay", "sweep", "overlay"]
    for r in regions:                                       # each a closed hull of its own
        edges = np.sort(r.triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        _, count = np.unique(edges, axis=0, return_counts=True)
        assert (count == 2).all()
    middle = regions[1].points[np.unique(regions[1].triangles)]
    assert middle[:, 2].min() == pytest.approx(15.0, abs=1e-6)
    assert middle[:, 2].max() == pytest.approx(45.0, abs=1e-6)


def test_unused_points_do_not_affect_a_cut():
    points = np.vstack([np.zeros(3), np.eye(3), [1e13, 1e13, 1e13]])
    triangles = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
    regions = gm.cut_regions(points, triangles, [((0, 0, 0.25), (0, 0, 1))])
    assert len(regions) == 2 and all(closed(r) for r in regions)
    assert sum(gm._signed_volume(r.points, r.triangles) for r in regions) == pytest.approx(1 / 6)


def test_region_methods_and_their_limits():
    points, triangles, _ = bulb_ends()
    one = [((0, 0, 30.0), (0, 0, 1))]
    # one cut: both ends on the overlay grid, the cut's nodes laid out on their own
    result = gm.compute_body(points, triangles, 1.5, cuts=one)
    assert result.ok, result.text()
    assert result.mesh.check().pieces == 1
    with pytest.raises(gm.GridMeshError, match="lies between two"):
        gm.compute_body(points, triangles, 1.5, cuts=one, methods={1: "sweep"})
    with pytest.raises(gm.GridMeshError, match="no region 5"):
        gm.compute_body(points, triangles, 1.5, cuts=one, methods={5: "sweep"})


def test_a_cut_across_the_body_at_a_surface_point():
    points, triangles, _ = tube(lambda s: 3.0 + 0.5 * s, length=40.0)
    triangles = gm._oriented(points, triangles)
    surface_point = points[np.argmin(np.abs(points[:, 2] - 20) + np.abs(points[:, 1]))]
    points = np.vstack([points, [1e13, 1e13, 1e13]])
    centre, normal = gm.cut_across(points, triangles, surface_point)
    assert abs(normal[2]) > np.cos(np.radians(1.5))             # across the tube
    assert np.linalg.norm(centre[:2]) < 0.1                     # at its axis
    assert centre[2] == pytest.approx(surface_point[2], abs=0.5)


def test_a_cut_across_a_bend_at_a_surface_point():
    points, triangles, frame, _length = bent_tube()
    at, side, along = frame(12.0 + 30.0 * np.radians(45))
    centre, normal = gm.cut_across(points, triangles, at + 5.0 * side)
    assert abs(normal @ along) > np.cos(np.radians(5))         # across the bend there
    assert np.linalg.norm(centre - at) < 0.5


def test_a_box_of_quads_split_in_two_is_cut_along_any_section():
    """Every way a triangle can lie on the plane: one or two corners above it."""
    xs, ys, zs = np.arange(0, 25, 2.0), np.arange(0, 9, 2.0), np.arange(0, 9, 2.0)
    block = bm.extrude(bm.grid(ys, zs), xs[-1], len(xs) - 1)
    quad = block.skin()
    for tri in (np.vstack([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]),
                np.vstack([quad[:, [0, 1, 3]], quad[:, [1, 2, 3]]])):
        tri = gm._oriented(block.points, tri)
        for z in (5.0, 13.0):
            regions, _ = rg.split(block.points, tri, [((4, 4, z), (0, 0, 1))])
            assert len(regions) == 2


def test_swept_regions_that_meet_share_the_nodes_of_their_cut():
    points, triangles, _ = bulb_ends()
    cuts = [((0, 0, 15.0), (0, 0, 1)), ((0, 0, 30.0), (0, 0, 1)), ((0, 0, 45.0), (0, 0, 1))]
    result = gm.compute_body(points, triangles, 1.5, cuts=cuts)
    report = result.report
    assert result.ok, report.text()
    assert report.regions == 4 and report.negative_cells == 0
    assert result.mesh.check().pieces == 1
    text = report.text()
    assert "region 2: swept" in text and "region 3: swept" in text
    assert "nodes shared on 3 cut(s)" in text


def bent_tube(bend=90.0, radius=5.0, arc=30.0, straight=12.0, n=40, stations=49):
    """A tube of ``radius`` along a centreline: straight up ``z`` for ``straight``, a bend
    of ``bend`` degrees about ``y`` on a circle of radius ``arc``, straight again; flat
    caps."""
    turn = np.radians(bend)
    length = 2 * straight + arc * turn
    phi = np.arange(n) * (2 * np.pi / n)

    def frame(s):
        if s <= straight:
            return np.array([0.0, 0, s]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
        a = min(s - straight, arc * turn) / arc
        c = np.array([arc - arc * np.cos(a), 0, straight + arc * np.sin(a)])
        t = np.array([np.sin(a), 0, np.cos(a)])
        u = np.array([np.cos(a), 0, -np.sin(a)])
        return (c + max(0.0, s - straight - arc * turn) * t), u, t

    points, faces = [], []
    for row, s in enumerate(np.linspace(0, length, stations)):
        c, u, _t = frame(s)
        v = np.array([0, 1.0, 0])
        points.extend(c + radius * (np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v))
        if row:
            for j in range(n):
                a, b = (row - 1) * n + j, (row - 1) * n + (j + 1) % n
                faces.extend([(a, b, b + n), (a, b + n, a + n)])
    for station in (0, stations - 1):
        ring = np.arange(station * n, (station + 1) * n)
        centre = len(points)
        points.append(np.mean([points[i] for i in ring], axis=0))
        for j in range(n):
            a, b = ring[j], ring[(j + 1) % n]
            faces.append((centre, a, b) if station else (centre, b, a))
    return np.array(points), np.array(faces), frame, length


def test_a_region_on_the_grid_between_cuts_at_an_angle():
    """The bend between two cuts 60 degrees apart meshed on one warped grid, its nodes on
    both cuts shared with the straight ends."""
    points, triangles, frame, _length = bent_tube()
    cuts = []
    for s in (12.0 + 30.0 * np.radians(15), 12.0 + 30.0 * np.radians(75)):
        centre, _u, along = frame(s)
        cuts.append((centre, along))
    result = gm.compute_body(points, triangles, 1.0, cuts=cuts, methods={2: "overlay"})
    report = result.report
    assert result.ok, report.text()
    assert report.negative_cells == 0 and report.min_jacobian > gm.TARGET_JACOBIAN
    assert result.mesh.check().pieces == 1 and not result.mesh.check().findings
    assert "2 cuts on a warped grid" in report.text()


def test_an_oblong_slanted_cut_core_is_squared_for_the_grid():
    i, j = np.meshgrid(np.arange(5), np.arange(4), indexing="ij")
    a, b = np.array([3.2, 0.0, 0.0]), np.array([0.9, -2.5, 0.0])     # oblong, slanted, j along -y
    core = i[..., None] * a + j[..., None] * b + np.array([1.0, 2.0, 7.0])
    square = gm._squaring(core)
    mapped = core @ square.T
    da = (mapped[1:] - mapped[:-1]).reshape(-1, 3)
    db = (mapped[:, 1:] - mapped[:, :-1]).reshape(-1, 3)
    side = np.sqrt(abs(a[0] * b[1] - a[1] * b[0]))                   # the same area
    assert np.allclose(da, [side, 0, 0]) and np.allclose(db, [0, -side, 0])
    assert np.allclose(mapped[..., 2], 7.0)                          # across the cut kept
    square_core = i[..., None] * np.array([2.0, 0, 0]) + j[..., None] * np.array([0, 2.04, 0])
    assert gm._squaring(square_core) is None
