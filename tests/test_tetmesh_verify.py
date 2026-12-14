"""The independent tet-mesh verifier, on hand-built meshes."""

from fractions import Fraction

import numpy as np
import pytest
from HBMToolbox.Tools.tetmesh.verify import overlapping_tets, verify_tets

CORNERS = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)],
                   dtype=float)  # corner i = x + 2y + 4z
FIVE = [(0, 1, 2, 4), (3, 1, 2, 7), (5, 1, 4, 7), (6, 2, 4, 7), (1, 2, 4, 7)]
SIX = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7),
       (0, 4, 6, 7)]
FACES = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))


def _det(p, t):
    a, b, c = (p[t[k]] - p[t[0]] for k in (1, 2, 3))
    return float(np.dot(np.cross(a, b), c))


def cube(split, points=CORNERS):
    """(hull triangles, points, tets) of a cube; tets positive, hull outward."""
    tets = []
    for t in split:
        t = list(t)
        if _det(points, t) < 0:
            t[2], t[3] = t[3], t[2]
        tets.append(t)
    tets = np.array(tets)
    # The hull: the faces used once, chosen independently of the verifier by a
    # plain dictionary, and each checked to point away from the cube centre.
    seen = {}
    for t in tets:
        for f in FACES:
            tri = tuple(int(t[i]) for i in f)
            seen.setdefault(frozenset(tri), []).append(tri)
    hull = [v[0] for v in seen.values() if len(v) == 1]
    assert len(hull) == 12
    centre = points.mean(axis=0)
    for a, b, c in hull:
        n = np.cross(points[b] - points[a], points[c] - points[a])
        assert np.dot(n, points[a] - centre) > 0
    return np.array(sorted(hull)), points.copy(), tets


@pytest.fixture(params=["five", "six"])
def mesh(request):
    return cube(FIVE if request.param == "five" else SIX)


def test_single_tet():
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    r = verify_tets([(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)], pts,
                    [(0, 1, 2, 3)])
    assert r.ok, r.text()
    assert r["volume"].numbers["tet_volume"] == pytest.approx(1 / 6)
    assert r.min_volume == pytest.approx(1 / 6)
    assert r.min_dihedral == pytest.approx(np.degrees(np.arccos(1 / np.sqrt(3))))
    assert r.max_dihedral == pytest.approx(90.0)
    # smallest altitude: the vertex 3 over the base is 1; the slanted face has
    # altitude 1/sqrt(3), the smallest.
    assert r.min_length == pytest.approx(1 / np.sqrt(3))
    assert "OK" in r.text()


def test_cube_splits_pass(mesh):
    hull, pts, tets = mesh
    r = verify_tets(hull, pts, tets, boundary_coords=pts)
    assert r.ok, r.text()
    assert r["volume"].numbers["tet_volume"] == pytest.approx(1.0)
    assert r["volume"].numbers["hull_volume"] == pytest.approx(1.0)
    assert r["boundary"].numbers["boundary_faces"] == 12
    assert r.max_dihedral < 180.0 and r.min_dihedral > 0.0
    assert len(overlapping_tets(pts, tets)) == 0


def test_inverted_tet(mesh):
    hull, pts, tets = mesh
    tets[0, [2, 3]] = tets[0, [3, 2]]
    r = verify_tets(hull, pts, tets)
    assert not r.ok
    assert r["geometry"].items["tets_inverted"].tolist() == [0]
    assert not r["connectivity"].passed
    assert not r["volume"].passed


def test_missing_tet(mesh):
    hull, pts, tets = mesh
    r = verify_tets(hull, pts, tets[1:])
    assert not r["boundary"].passed
    assert len(r["boundary"].items["triangles_missing"]) >= 1
    assert not r["volume"].passed
    assert not r.ok


def test_wrong_winding_of_hull_triangle(mesh):
    hull, pts, tets = mesh
    hull[3] = hull[3][::-1]
    r = verify_tets(hull, pts, tets)
    assert r["boundary"].items["triangles_wrong_winding"].tolist() == [3]
    assert not r["boundary"].items["triangles_missing"].size
    assert r["connectivity"].passed and r["geometry"].passed
    assert not r.ok


def test_cyclic_permutation_is_the_same_triangle(mesh):
    hull, pts, tets = mesh
    hull[5] = np.roll(hull[5], 1)
    assert verify_tets(hull, pts, tets).ok


def test_face_in_three_tets():
    hull, pts, tets = cube(FIVE)
    pts = np.vstack([pts, [[2.0, 2.0, 2.0]]])
    # (1, 2, 7) is the interior face of the central tet and its neighbour
    extra = [1, 2, 7, 8]
    if _det(pts, extra) < 0:
        extra[2], extra[3] = extra[3], extra[2]
    r = verify_tets(hull, pts, np.vstack([tets, extra]))
    assert not r["connectivity"].passed
    assert r["connectivity"].numbers["faces_in_3_or_more_tets"] >= 1
    assert len(r["connectivity"].items["tets_with_overshared_faces"]) >= 3


def test_duplicated_tet(mesh):
    hull, pts, tets = mesh
    r = verify_tets(hull, pts, np.vstack([tets, tets[:1]]))
    assert not r["connectivity"].passed
    assert not r["volume"].passed
    assert len(overlapping_tets(pts, np.vstack([tets, tets[:1]]))) >= 1


def test_moved_boundary_point(mesh):
    hull, pts, tets = mesh
    want = pts.copy()
    pts[6] += [1e-9, 0, 0]
    r = verify_tets(hull, pts, tets, boundary_coords=want)
    assert r["boundary"].items["points_moved"].tolist() == [6]
    assert not r.ok
    with pytest.raises(ValueError):
        verify_tets(hull, pts, tets, boundary_coords=want[:5])


def test_node_ids_label_text(mesh):
    hull, pts, tets = mesh
    tets[2, [2, 3]] = tets[2, [3, 2]]
    r = verify_tets(hull, pts, tets, node_ids=np.arange(8) + 1000)
    assert "nodes [10" in r.text()


def _exact(p, t):
    q = [[Fraction(float(x)) for x in p[i]] for i in t]
    a, b, c = ([r[k] - q[0][k] for k in range(3)] for r in q[1:])
    d = (c[0] * (a[1] * b[2] - a[2] * b[1]) + c[1] * (a[2] * b[0] - a[0] * b[2])
         + c[2] * (a[0] * b[1] - a[1] * b[0]))
    return (d > 0) - (d < 0)


def test_sliver_decided_exactly():
    x, y = 0.3, 0.7  # not exactly representable: x + y is not exactly 1
    seen = set()
    for z in (np.nextafter(1.0, 0), 1.0, np.nextafter(1.0, 2)):
        pts = np.array([[0, 0, 0], [1, 0, 1], [0, 1, 1], [x, y, z]])
        want = _exact(pts, (0, 1, 2, 3))
        r = verify_tets([], pts, [(0, 1, 2, 3)])
        assert r["geometry"].passed == (want > 0)
        if want == 0:
            assert r["geometry"].items["tets_flat"].tolist() == [0]
        seen.add(want)
    # the three heights really differ in sign (z - (x + y) straddles zero) so
    # the exact branch was needed to tell them apart
    assert len(seen) >= 2


def test_limits_report_values():
    hull, pts, tets = cube(FIVE)
    r = verify_tets(hull, pts, tets, max_volume=0.2, min_dihedral=60.0)
    assert r["volume"].passed and r["boundary"].passed
    mv = r["max_volume"]
    assert not mv.passed and not r.ok
    assert mv.items["tets"].tolist() == [4]  # the central tet, volume 1/3
    assert mv.values["tets"][0] == pytest.approx(1 / 3)
    md = r["min_dihedral"]
    assert not md.passed
    assert md.items["tets"].tolist() == [0, 1, 2, 3]  # corner tets
    assert md.values["tets"] == pytest.approx(54.7356, abs=1e-3)
    assert "min_dihedral" in r.text()
    ok = verify_tets(hull, pts, tets, max_volume=0.5, min_dihedral=10.0)
    assert ok.ok


def test_scale_and_offset():
    hull, pts, tets = cube(SIX)
    small = pts * 1e-3 + 1e6
    assert verify_tets(hull, small, tets, boundary_coords=small).ok
    # a missing tet is still caught at that scale
    assert not verify_tets(hull, small, tets[1:]).ok
    assert verify_tets(hull, pts * 1e4 - 3e3, tets).ok


def test_overlap_search():
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0],
                    [0.2, 0.2, 0.2], [1.2, 0.2, 0.2], [0.2, 1.2, 0.2],
                    [0.2, 0.2, 1.2], [0, 0, -1.0], [3, 3, 3], [4, 3, 3],
                    [3, 4, 3], [3, 3, 4.0]])
    tets = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 2, 1, 8), (9, 10, 11, 12)]
    pairs = overlapping_tets(pts, tets).tolist()
    # tets 0 and 1 interpenetrate; 0 and 2 only share the face 0-1-2
    assert pairs == [[0, 1]]


@pytest.mark.parametrize("offset", [0.0, 1e15])
def test_overlap_search_uses_local_coordinates_and_tolerance(offset):
    tet = np.vstack([np.zeros(3), np.eye(3)])
    points = np.vstack([tet, tet + 0.125, tet + 1e15]) + offset
    tets = np.arange(12).reshape(3, 4)
    assert overlapping_tets(points, tets, chunk=1).tolist() == [[0, 1]]


@pytest.mark.parametrize("chunk", [0, -1])
def test_overlap_search_requires_a_positive_chunk(chunk):
    with pytest.raises(ValueError, match="chunk must be positive"):
        overlapping_tets([], [], chunk=chunk)


def test_overlap_search_considers_normals_from_a_much_smaller_tet():
    a = np.vstack([np.zeros(3), np.eye(3)])
    b = np.array([[3, -1, -2.01], [-2.01, 3, -1], [-1, -2.01, 3], [-2, -2, -2]])
    b = b / [1, 2, 3] * 1e-6
    # Their bounding boxes overlap, but x + 2y + 3z = 0 separates them.
    assert overlapping_tets(np.vstack([a, b]), np.arange(8).reshape(2, 4)).size == 0


# --------------------------------------------------------------------------
# free and constrained tets (the plan's rule for what the fixed hull forces)
# --------------------------------------------------------------------------

def _hull_of_tets(points, tets):
    """Outward hull triangles of a tet mesh (faces used once), sorted."""
    seen = {}
    for t in tets:
        for f in FACES:
            tri = tuple(int(t[i]) for i in f)
            seen.setdefault(frozenset(tri), []).append(tri)
    return np.array(sorted(v[0] for v in seen.values() if len(v) == 1))


def test_default_ignores_the_constraint_rule():
    hull, pts, tets = cube(FIVE)
    r = verify_tets(hull, pts, tets, min_dihedral=60.0)
    assert r.constrained is None and "constrained" not in r.checks
    assert r["min_dihedral"].items["tets"].tolist() == [0, 1, 2, 3]


def test_sharp_hull_edge_forces_the_tet():
    """A tet whose 5 degree wedge is the hull's own angle is constrained, not free."""
    a = np.radians(5.0)
    pts = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, np.cos(a), np.sin(a)]])
    tets = np.array([[0, 1, 2, 3]])
    assert _det(pts, tets[0]) > 0
    hull = _hull_of_tets(pts, tets)
    shells = np.array([11, 12, 13, 14])
    plain = verify_tets(hull, pts, tets, min_dihedral=10.0)
    assert not plain["min_dihedral"].passed
    r = verify_tets(hull, pts, tets, min_dihedral=10.0, constrained=True, shell_ids=shells)
    assert r.ok, r.text()
    con = r.constrained
    assert con.constrained.tolist() == [0] and len(con.free) == 0
    assert con.angles[0] == pytest.approx(5.0, abs=1e-6)
    assert set(r["constrained"].items["shell_ids"].tolist()) <= set(shells.tolist())
    assert con.shell_ids[0]


def test_free_tets_below_the_limit_fail():
    """Flat tets around a node pushed against one cube face stand on well-shaped hull triangles."""
    hull, pts, _ = cube(FIVE)
    pts = np.vstack([pts, [0.5, 0.5, 0.01]])
    tets = np.array([[a, c, b, 8] for a, b, c in hull])
    r = verify_tets(hull, pts, tets, min_dihedral=10.0, constrained=True)
    assert r["volume"].passed and r["boundary"].passed and r["geometry"].passed
    assert not r.ok
    assert len(r.constrained.free) > 0
    # the tets on the nearby face are free: a good tet exists on those triangles
    assert not r["min_dihedral"].passed
    assert r["min_dihedral"].values["tets"].min() < 10.0


def test_thin_body_forces_tets_on_its_skin_but_not_inside():
    hull, pts, tets = cube(FIVE)
    pts = pts * [1.0, 1.0, 0.01]          # a plate: every tet is flat
    r = verify_tets(hull, pts, tets, min_dihedral=10.0, constrained=True)
    # the four corner tets stand on hull triangles that a plate cannot give a good tet;
    # the central tet touches the hull only at nodes and edges, so it stays free
    assert r.constrained.constrained.tolist() == [0, 1, 2, 3]
    assert r.constrained.free.tolist() == [4]
    assert not r.ok


def test_large_index_face_matching(monkeypatch):
    from HBMToolbox.Tools.tetmesh import verify

    monkeypatch.setattr(verify, "_PACK_LIMIT", 4)
    hull, pts, tets = cube(FIVE)
    assert verify_tets(hull, pts, tets).ok
    result = verify_tets(hull[1:], pts, tets)["boundary"]
    assert result.numbers["extra"] == 1
    assert result.numbers["missing"] == 0
    assert verify_tets([], pts, []).ok
