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


def test_region_methods_and_their_limits():
    points, triangles, _ = bulb_ends()
    one = [((0, 0, 30.0), (0, 0, 1))]
    # one cut: both ends on the overlay grid, the cut's nodes laid out on their own
    result = gm.compute_body(points, triangles, 1.5, cuts=one)
    assert result.ok, result.text()
    assert result.mesh.check().pieces == 1
    cuts = [((0, 0, 15.0), (0, 0, 1)), ((0, 0, 30.0), (0, 0, 1)), ((0, 0, 45.0), (0, 0, 1))]
    with pytest.raises(gm.GridMeshError, match="one so far"):
        gm.compute_body(points, triangles, 1.5, cuts=cuts[:2], methods={2: "overlay"})
    with pytest.raises(gm.GridMeshError, match="lies between two"):
        gm.compute_body(points, triangles, 1.5, cuts=one, methods={1: "sweep"})
    with pytest.raises(gm.GridMeshError, match="no region 5"):
        gm.compute_body(points, triangles, 1.5, cuts=one, methods={5: "sweep"})


def test_a_cut_across_the_body_at_a_surface_point():
    points, triangles, _ = tube(lambda s: 3.0 + 0.5 * s, length=40.0)
    triangles = gm._oriented(points, triangles)
    surface_point = points[np.argmin(np.abs(points[:, 2] - 20) + np.abs(points[:, 1]))]
    centre, normal = gm.cut_across(points, triangles, surface_point)
    assert abs(normal[2]) == pytest.approx(1.0, abs=1e-6)       # across the tube
    assert np.linalg.norm(centre[:2]) < 0.05                    # at its axis
    assert centre[2] == pytest.approx(surface_point[2], abs=1e-6)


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
