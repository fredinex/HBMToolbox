"""Boundary-conforming tetrahedralization of concave hulls (tetmesh.recover).

Every case builds a closed hull of triangles, runs :func:`tetrahedralize` and
hands the result to the independent verifier (:func:`verify_tets`) -- the
mesher's own bookkeeping is never what is believed. The bodies are the ones the
plan names: a cube (quads and chosen diagonals, so that the Delaunay start lacks
some of them), L- and U-shaped prisms, the Schoenhardt polyhedron (which cannot
be filled without an interior point) and a small synthetic reference hull with
a thin gap, nearly coplanar neighbours and strongly varying edge lengths.
Each case prints how many of the required boundary triangles are faces of the
mesh and how many Steiner points it took (``pytest -s`` shows the table).
"""

from __future__ import annotations

import functools
import sys
import time

import numpy as np
import pytest
from HBMToolbox.Tools.tetmesh import recover as _recover
from HBMToolbox.Tools.tetmesh.hull import Hull, PreparedHull, prepare
from HBMToolbox.Tools.tetmesh.recover import RecoveryError, TetResult, tetrahedralize
from HBMToolbox.Tools.tetmesh.verify import verify_tets

BACKENDS = ["python", pytest.param("rust:strict", marks=pytest.mark.skipif(
    _recover._rust_module() is None, reason="the compiled recovery is not built"))]


@pytest.fixture(autouse=True, params=BACKENDS)
def backend(request, monkeypatch):
    """Every test of this module runs on both implementations of the recovery."""
    monkeypatch.setattr(sys.modules[__name__], "tetrahedralize",
                        functools.partial(_recover.tetrahedralize, backend=request.param))
    return request.param


# --------------------------------------------------------------------------
# building hulls
# --------------------------------------------------------------------------

#: Two tetrahedralizations of a cube (corner i = x + 2y + 4z); their outer faces
#: give hulls that can be filled without any added point.
FIVE = [(0, 1, 2, 4), (3, 1, 2, 7), (5, 1, 4, 7), (6, 2, 4, 7), (1, 2, 4, 7)]
SIX = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)]
CORNERS = [[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)]


def hull_of(points, triangles) -> PreparedHull:
    """Prepare a hull from points and triangles (any winding, ids 1001.. per triangle)."""
    points = np.asarray(points, dtype=float)
    tris = np.asarray(triangles, dtype=int)
    faces = np.column_stack([tris, tris[:, 2]])
    raw = Hull(node_ids=np.arange(1, len(points) + 1), points=points, faces=faces,
               shell_ids=np.arange(len(tris)) + 1001, part_ids=np.ones(len(tris), dtype=int))
    return prepare(raw)


def quad_cube():
    """The unit cube from six quads (the hull step splits each into two triangles)."""
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    faces = np.array(quads)
    raw = Hull(node_ids=np.arange(1, 9), points=np.array(CORNERS, dtype=float), faces=faces,
               shell_ids=np.arange(6) + 1, part_ids=np.ones(6, dtype=int))
    return prepare(raw)


def cube_from_tets(split, mask=0):
    """Hull of a cube made of the outer faces of ``split`` with corners xor-ed by ``mask``."""
    seen: dict = {}
    for t in split:
        t = [v ^ mask for v in t]
        for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            tri = tuple(t[i] for i in f)
            seen.setdefault(frozenset(tri), []).append(tri)
    return hull_of(CORNERS, [v[0] for v in seen.values() if len(v) == 1])


def ear_clip(poly):
    """Triangulate a simple counter-clockwise polygon (list of 2D points) by ear clipping."""
    idx = list(range(len(poly)))
    out = []

    def cross(i, j, k):
        a, b, c = poly[i], poly[j], poly[k]
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def inside(o, i, j, k):
        return (cross(i, j, o) >= 0 and cross(j, k, o) >= 0 and cross(k, i, o) >= 0)

    while len(idx) > 3:
        for m in range(len(idx)):
            i, j, k = idx[m - 1], idx[m], idx[(m + 1) % len(idx)]
            if cross(i, j, k) <= 0:
                continue
            if any(inside(o, i, j, k) for o in idx if o not in (i, j, k)):
                continue
            out.append((i, j, k))
            idx.pop(m)
            break
        else:
            raise AssertionError("no ear found")
    out.append(tuple(idx))
    return out


def prism(poly, height=1.0):
    """The prism over a polygon with the same triangulation on both ends.

    The side diagonals run from the lower end of the smaller vertex index to
    the upper end of the larger one: with that rule the prism splits into
    tets without any added point, so a Steiner point here would be a weakness
    of the mesher and not of the body.
    """
    n = len(poly)
    pts = [[x, y, 0.0] for x, y in poly] + [[x, y, height] for x, y in poly]
    tris = []
    for a, b, c in ear_clip(poly):
        tris += [(a, c, b), (n + a, n + b, n + c)]
    for i in range(n):
        j = (i + 1) % n
        lo, hi = min(i, j), max(i, j)
        tris += [(lo, hi, n + hi), (lo, n + hi, n + lo)]
    return hull_of(pts, tris)


L_POLY = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
U_POLY = [(0, 0), (3, 0), (3, 2), (2, 2), (2, 1), (1, 1), (1, 2), (0, 2)]


def schoenhardt(twist=30.0):
    """Schoenhardt's polyhedron: a triangular prism whose top is twisted.

    Each side quad is split along the diagonal that makes its edge reflex, so
    the polyhedron is not convex and none of its tetrahedralizations avoids an
    added point.
    """
    pts = []
    for z, extra in ((0.0, 0.0), (1.0, twist)):
        for k in range(3):
            a = np.radians(120 * k + extra)
            pts.append([np.cos(a), np.sin(a), z])
    tris = [(0, 2, 1), (3, 4, 5)]
    for k in range(3):
        a, b = k, (k + 1) % 3
        tris += [(a, b, 3 + b), (a, 3 + b, 3 + a)]
    return hull_of(pts, tris)


def reference_hull():
    """A small synthetic body with the traps of an anatomical skin.

    A 4 x 3 x 1 slab with a slot 0.05 wide and 2 deep (two walls close
    together, the slot opening up to the outside), one end of the slab
    refined towards the corner with edge lengths from 0.04 to 3.7 next to one
    another, one top vertex lifted by 0.002 (neighbouring faces nearly
    coplanar), and different triangulations of top and bottom with alternating
    side diagonals, so nothing about the skin helps the mesher.
    """
    poly = [(0, 0), (0.04, 0), (0.1, 0), (0.3, 0), (4, 0), (4, 3), (2.025, 3), (2.025, 1),
            (1.975, 1), (1.975, 3), (0, 3), (0, 0.3), (0, 0.1), (0, 0.04)]
    n = len(poly)
    pts = [[x, y, 0.0] for x, y in poly] + [[x, y, 1.0] for x, y in poly]
    pts[n + 5][2] += 0.002
    tris = [(a, c, b) for a, b, c in ear_clip(poly)]
    shift = 5
    rotated = [poly[(k + shift) % n] for k in range(n)]
    for a, b, c in ear_clip(rotated):
        tris.append(tuple(n + (m + shift) % n for m in (a, b, c)))
    for i in range(n):
        j = (i + 1) % n
        if i % 2 == 0:
            tris += [(i, j, n + j), (i, n + j, n + i)]
        else:
            tris += [(i, j, n + i), (j, n + j, n + i)]
    return hull_of(pts, tris)


# --------------------------------------------------------------------------
# running and judging
# --------------------------------------------------------------------------

def run(name: str, hull, *, expect_steiner=None, **kw) -> TetResult:
    """Tetrahedralize, verify independently and record the figures of the case."""
    t0 = time.perf_counter()
    res = tetrahedralize(hull, **kw)
    seconds = time.perf_counter() - t0
    rep = verify_tets(hull.tri_index, res.points, res.tets,
                      boundary_coords=hull.points[np.unique(hull.tri_index)])
    assert rep.ok, f"{name}:\n{rep.text()}"
    assert res.required == len(hull.tri_index)
    assert res.recovered == res.required
    assert np.array_equal(res.points[:len(hull.points)], hull.points)
    assert len(res.points) == len(hull.points) + res.steiner
    if expect_steiner is not None:
        assert res.steiner == expect_steiner, f"{name}: {res.steiner} Steiner points"
    print(f"{name:24s} triangles {res.recovered:3d}/{res.required:<3d} "
          f"missing at start {res.stats.get('missing_start', 0):3d}  "
          f"steiner {res.steiner}  tets {len(res.tets):4d}  {seconds:5.2f} s")
    return res


# --------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------

def test_quad_cube():
    hull = quad_cube()
    assert len(hull.tri_index) == 12
    res = run("quad cube", hull, expect_steiner=0)
    assert res.stats["flat_start"] == res.stats.get("flat_repaired", 0)
    assert 5 <= len(res.tets) <= 6 or len(res.tets) > 6


def test_cube_with_chosen_diagonals():
    """Diagonals taken from tetrahedralizations the Delaunay start does not share."""
    missing = 0
    seen = set()
    for name, split in (("five", FIVE), ("six", SIX)):
        for mask in range(8):
            hull = cube_from_tets(split, mask)
            key = frozenset(frozenset(t) for t in hull.tri_index.tolist())
            if key in seen:
                continue
            seen.add(key)
            res = run(f"cube {name}^{mask}", hull, expect_steiner=0)
            missing += res.stats.get("missing_start", 0)
    assert len(seen) >= 4
    assert missing > 0          # the start really lacked some of the diagonals


def test_l_prism():
    hull = prism(L_POLY)
    res = run("L prism", hull, expect_steiner=0)
    assert hull.volume == pytest.approx(3.0)
    assert sum(_volumes(res)) == pytest.approx(3.0)


def test_u_prism():
    hull = prism(U_POLY)
    res = run("U prism", hull, expect_steiner=0)
    assert hull.volume == pytest.approx(5.0)
    assert sum(_volumes(res)) == pytest.approx(5.0)
    # the free notch of the U stays free: no tet has its centre there
    c = res.points[res.tets].mean(axis=1)
    assert not ((c[:, 0] > 1) & (c[:, 0] < 2) & (c[:, 1] > 1)).any()


def test_schoenhardt_needs_an_interior_point():
    hull = schoenhardt()
    res = run("schoenhardt", hull)
    assert res.steiner >= 1
    extra = res.points[len(hull.points):]
    # the added points are inside the body, not on its skin
    inside = (np.linalg.norm(extra[:, :2], axis=1) < 1.0) & (extra[:, 2] > 0) & (extra[:, 2] < 1)
    assert inside.all()


def test_forced_abort_names_the_open_shells():
    hull = schoenhardt()
    with pytest.raises(RecoveryError) as err:
        tetrahedralize(hull, max_steiner=0)
    e = err.value
    assert e.shell_ids
    assert set(e.shell_ids) <= set(int(s) for s in hull.shell_ids)
    assert len(e.triangles) == len(e.shell_ids)
    assert "budget" in e.reason
    print(f"{'schoenhardt max_steiner=0':24s} aborted: {e.reason}; open shells {e.shell_ids}")


def test_reference_hull():
    hull = reference_hull()
    assert len(hull.tri_index) == 52
    res = run("reference hull", hull)
    assert res.stats["missing_start"] > 0
    assert sum(_volumes(res)) == pytest.approx(hull.volume, rel=1e-9)


def test_check_flag_verifies_inside():
    res = tetrahedralize(quad_cube(), check=True)
    assert res.recovered == res.required == 12


def _volumes(res):
    p = res.points[res.tets]
    a, b, c = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
    return np.einsum("ij,ij->i", np.cross(a, b), c) / 6.0


def test_backend_is_recorded(backend):
    res = tetrahedralize(quad_cube())
    assert (res.stats.get("backend") == "rust") == (backend != "python")


def test_unknown_backend():
    with pytest.raises(ValueError, match="backend"):
        _recover.tetrahedralize(quad_cube(), backend="cuda")


@pytest.mark.skipif(_recover._rust_module() is None, reason="the compiled recovery is not built")
@pytest.mark.parametrize("name", ["quad cube", "L prism", "U prism", "schoenhardt", "reference"])
def test_backends_agree(name):
    """Both implementations recover the same hull and fill the same volume."""
    hull = {"quad cube": quad_cube, "L prism": lambda: prism(L_POLY),
            "U prism": lambda: prism(U_POLY), "schoenhardt": schoenhardt,
            "reference": reference_hull}[name]()
    py = _recover.tetrahedralize(hull, backend="python")
    rs = _recover.tetrahedralize(hull, backend="rust:strict")
    for res in (py, rs):
        assert verify_tets(hull.tri_index, res.points, res.tets,
                           boundary_coords=hull.points[np.unique(hull.tri_index)]).ok
        assert res.recovered == res.required
        assert sum(_volumes(res)) == pytest.approx(hull.volume, rel=1e-9)
    assert abs(len(rs.tets) - len(py.tets)) <= 0.2 * len(py.tets) + 2
    assert abs(rs.steiner - py.steiner) <= 2
    assert rs.stats.get("missing_start") == py.stats.get("missing_start")
    # the compiled recovery follows the reference's decisions: same tets in the same order
    # (the refinement's outcome depends on that order)
    assert np.array_equal(rs.points, py.points)
    assert np.array_equal(rs.tets, py.tets)


@pytest.mark.skipif(_recover._rust_module() is None, reason="the compiled recovery is not built")
def test_compiled_recovery_is_deterministic():
    hull = schoenhardt()
    a = _recover.tetrahedralize(hull, backend="rust:strict")
    b = _recover.tetrahedralize(hull, backend="rust:strict")
    assert np.array_equal(a.points, b.points) and np.array_equal(a.tets, b.tets)


@pytest.mark.skipif(_recover._rust_module() is None, reason="the compiled recovery is not built")
def test_cancel_and_time_limit_reach_the_compiled_recovery():
    from HBMToolbox.Tools.tetmesh import _clock

    hull = prism(U_POLY)

    class Stop(Exception):
        pass

    def cancel(text):
        raise Stop

    with pytest.raises(Stop), _clock.reporting(cancel):
        _recover.tetrahedralize(hull, backend="rust:strict")
    with pytest.raises(_recover.OutOfTime):
        _recover.tetrahedralize(hull, backend="rust:strict", max_seconds=-1.0)
