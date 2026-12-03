"""The shell hull of a body: reading, diagnosing and preparing it (tetmesh.hull)."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools.tetmesh import hull as H

# --------------------------------------------------------------------------
# building decks
# --------------------------------------------------------------------------

def _text(nodes: dict, shells: list) -> str:
    """Keyword text for nodes ``{id: (x, y, z)}`` and shells ``(eid, pid, nodes)``."""
    lines = ["*KEYWORD", "*NODE"]
    for nid, (x, y, z) in nodes.items():
        lines.append(f"{nid:8d}{x:16.10g}{y:16.10g}{z:16.10g}")
    lines.append("*ELEMENT_SHELL")
    for eid, pid, conn in shells:
        conn = list(conn) + [0] * (4 - len(conn))
        lines.append(f"{eid:8d}{pid:8d}" + "".join(f"{n:8d}" for n in conn))
    lines.append("*END")
    return "\n".join(lines) + "\n"


def _prism(cells, *, height=1.0, first_node=1, first_shell=1, pid=1):
    """A closed quad prism over unit grid cells ``(i, j)``; outward-wound.

    Returns ``(nodes, shells)``. A single cell is a cube; three cells in an L
    give an L-shaped prism.
    """
    grid: dict[tuple[int, int], int] = {}
    nodes: dict[int, tuple] = {}

    def node(i, j, layer):
        key = (i, j, layer)
        if key not in grid:
            grid[key] = first_node + len(grid)
            nodes[grid[key]] = (float(i), float(j), height * layer)
        return grid[key]

    shells = []
    directed = set()
    for i, j in cells:
        ring = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]      # counter-clockwise
        directed.update(zip(ring, ring[1:] + ring[:1], strict=True))
        shells.append([node(*p, 1) for p in ring])                   # top, normal +z
        shells.append([node(*p, 0) for p in reversed(ring)])         # bottom, normal -z
    for u, v in sorted(directed):
        if (v, u) not in directed:
            shells.append([node(*u, 0), node(*v, 0), node(*v, 1), node(*u, 1)])
    out = [(first_shell + k, pid, conn) for k, conn in enumerate(shells)]
    return nodes, out


def _cube(**kw):
    return _prism([(0, 0)], **kw)


def _hull(nodes, shells, parts=(1,)):
    deck = DynaParser.read_string(_text(nodes, shells))
    return H.read_hull(deck, parts)


def _at(nodes, xyz):
    """The id of the node at ``xyz``."""
    return next(k for k, v in nodes.items() if tuple(map(float, v)) == tuple(map(float, xyz)))


def _split_quads(shells, which):
    """Rewrite the quads ``which`` (shell ids) as two triangles each (a-b-c, a-c-d)."""
    out, next_id = [], max(e for e, _, _ in shells) + 1
    for eid, pid, conn in shells:
        if eid in which:
            out.append((eid, pid, conn[:3]))
            out.append((next_id, pid, [conn[0], conn[2], conn[3]]))
            next_id += 1
        else:
            out.append((eid, pid, conn))
    return out


def _outward(prep):
    """Every triangle's normal points away from the hull's centroid (convex hulls)."""
    x = prep.triangle_points()
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    centre = prep.points.mean(0)
    return bool((np.einsum("ij,ij->i", n, x.mean(1) - centre) > 0).all())


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------

def test_read_cube_arrays():
    nodes, shells = _cube()
    hull = _hull(nodes, shells)
    assert len(hull) == 6
    assert hull.node_ids.tolist() == list(range(1, 9))
    assert not hull.is_tri.any()
    assert hull.shell_ids.tolist() == [1, 2, 3, 4, 5, 6]
    assert set(hull.part_ids.tolist()) == {1}
    assert np.isfinite(hull.points).all()


def test_triangles_written_both_ways_are_triangles():
    nodes, shells = _cube()
    shells = _split_quads(shells, {1})
    shells[0] = (shells[0][0], 1, list(shells[0][2]))          # N4 == 0
    shells[-1] = (shells[-1][0], 1, list(shells[-1][2]) + [shells[-1][2][-1]])   # N3 == N4
    hull = _hull(nodes, shells)
    assert hull.is_tri.sum() == 2
    assert (hull.faces[hull.is_tri, 2] == hull.faces[hull.is_tri, 3]).all()


def test_several_parts_and_unknown_part():
    nodes, shells = _cube()
    shells = [(e, 1 if e <= 3 else 2, c) for e, _, c in shells]
    deck = DynaParser.read_string(_text(nodes, shells))
    assert len(H.read_hull(deck, [1])) == 3
    assert len(H.read_hull(deck, [1, 2])) == 6
    assert H.read_hull(deck, [2]).part_ids.tolist() == [2, 2, 2]
    with pytest.raises(ValueError):
        H.read_hull(deck, [7])


# --------------------------------------------------------------------------
# a good hull
# --------------------------------------------------------------------------

def test_cube_is_clean_and_prepares_to_twelve_outward_triangles():
    hull = _hull(*_cube())
    assert H.diagnose(hull).ok
    assert H.diagnose(hull).text() == "hull ok"
    prep = H.prepare(hull)
    assert len(prep) == 12
    assert prep.volume == pytest.approx(1.0)
    assert prep.volumes.tolist() == pytest.approx([1.0])
    assert _outward(prep)
    assert prep.reoriented_shell_ids == ()
    assert prep.warnings == []
    assert sorted(prep.shell_ids.tolist()) == [s for s in range(1, 7) for _ in (0, 1)]
    assert set(prep.part_ids.tolist()) == {1}
    # ids and coordinates stay together
    x = prep.points[prep.tri_index]
    assert (prep.node_ids[prep.tri_index] == prep.triangles).all()
    assert np.isin(x.reshape(-1, 3), hull.points).all()
    assert prep.diagonals.shape == (6, 3)


def test_diagonal_tie_is_decided_by_node_ids_and_not_by_writing_order():
    nodes, shells = _cube()
    base = H.prepare(_hull(nodes, shells))
    rolled = [(e, p, c[1:] + c[:1]) for e, p, c in shells]       # same quads, other start
    other = H.prepare(_hull(nodes, rolled))
    d1 = {int(s): tuple(sorted(map(int, d))) for s, *d in base.diagonals}
    d2 = {int(s): tuple(sorted(map(int, d))) for s, *d in other.diagonals}
    assert d1 == d2
    for s, (a, b) in d1.items():                                  # smaller end nodes win
        conn = next(c for e, _, c in shells if e == s)
        diag_a = tuple(sorted((conn[0], conn[2])))
        diag_b = tuple(sorted((conn[1], conn[3])))
        assert (a, b) == min(diag_a, diag_b)


def test_quad_takes_the_diagonal_with_the_larger_smallest_angle():
    nodes = {1: (0, 0, 0), 2: (4, 0, 0), 3: (5, 1, 0), 4: (1, 1, 0)}
    hull = _hull(nodes, [(1, 1, [1, 2, 3, 4])])
    work = H._analyse(hull)
    assert work.take_b.tolist() == [True]                         # b-d: nodes 2-4
    assert sorted(map(sorted, work.tri.tolist())) == [[0, 1, 3], [1, 2, 3]]


def test_l_shaped_prism():
    nodes, shells = _prism([(0, 0), (1, 0), (0, 1)], height=2.0)
    hull = _hull(nodes, shells)
    assert H.diagnose(hull).ok
    prep = H.prepare(hull)
    assert prep.volume == pytest.approx(6.0)
    assert len(prep) == 2 * len(shells)
    # outward: no point of the notch side is "inside" -- check by signed volume per face
    x = prep.triangle_points()
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    # an outward triangle has its normal pointing away from the solid: step a bit along
    # the normal from the centroid and the point must lie outside the L
    p = x.mean(1) + 1e-3 * n / np.linalg.norm(n, axis=1)[:, None]
    inside_l = ((p[:, 0] > 0) & (p[:, 1] > 0) & (p[:, 2] > 0) & (p[:, 2] < 2)
                & (((p[:, 0] < 2) & (p[:, 1] < 1)) | ((p[:, 0] < 1) & (p[:, 1] < 2))))
    assert not inside_l.any()


def test_mixed_orientation_and_triangles_are_made_consistent():
    nodes, shells = _cube()
    shells = _split_quads(shells, {2, 5})
    flip = {1, 3, 6}
    mixed = [(e, p, c[::-1] if e in flip else c) for e, p, c in shells]
    mixed[2] = (mixed[2][0], 1, list(mixed[2][2]) + [mixed[2][2][-1]])    # N3 == N4 written
    hull = _hull(nodes, mixed)
    assert H.diagnose(hull).ok
    prep = H.prepare(hull)
    assert len(prep) == 12
    assert prep.volume == pytest.approx(1.0)
    assert _outward(prep)
    assert prep.reoriented_shell_ids                              # something was turned
    assert set(prep.reoriented_shell_ids) <= {s[0] for s in mixed}


def test_whole_cube_inside_out_is_turned_outward():
    nodes, shells = _cube()
    prep = H.prepare(_hull(nodes, [(e, p, c[::-1]) for e, p, c in shells]))
    assert prep.volume == pytest.approx(1.0)
    assert _outward(prep)


def test_two_separate_cubes_are_two_shells():
    n1, s1 = _cube()
    n2, s2 = _cube(first_node=11, first_shell=11)
    n2 = {k: (x + 5, y, z) for k, (x, y, z) in n2.items()}
    hull = _hull({**n1, **n2}, s1 + s2)
    rep = H.diagnose(hull)
    assert rep.kinds() == {"several_shells"}
    assert set(rep.of_kind("several_shells")[0].shell_ids) == set(range(1, 7)) | set(range(11, 17))
    prep = H.prepare(hull)
    assert prep.volume == pytest.approx(2.0)
    assert sorted(prep.volumes.tolist()) == pytest.approx([1.0, 1.0])
    assert len(set(prep.labels.tolist())) == 2


# --------------------------------------------------------------------------
# a bad hull
# --------------------------------------------------------------------------

def test_cube_missing_a_face_names_the_open_edges():
    nodes, shells = _cube()
    top = shells[0]                                # the first shell is the top
    hull = _hull(nodes, shells[1:])
    rep = H.diagnose(hull)
    assert not rep.ok
    f = rep.of_kind("open_edges")[0]
    assert set(f.node_ids) == set(top[2])
    assert set(f.shell_ids) == {e for e, _, c in shells if len(set(c) & set(top[2])) == 2}
    assert top[0] not in f.shell_ids
    assert "open_edges" in rep.text()
    with pytest.raises(H.HullError) as err:
        H.prepare(hull)
    assert "open_edges" in err.value.report.kinds()


def test_duplicate_face():
    nodes, shells = _cube()
    shells.append((7, 1, shells[2][2][::-1]))     # the third face again, wound the other way
    hull = _hull(nodes, shells)
    rep = H.diagnose(hull)
    dup = rep.of_kind("duplicate_faces")[0]
    assert set(dup.shell_ids) == {shells[2][0], 7}
    # the copy is not reported a second time as a non-manifold edge
    assert "non_manifold_edges" not in rep.kinds()
    with pytest.raises(H.HullError):
        H.prepare(hull)


def test_non_manifold_edge():
    nodes, shells = _cube()
    nodes[9] = (0.5, -1.0, -1.0)
    shells.append((7, 1, [1, 2, 9]))               # a flap on the edge 1-2
    rep = H.diagnose(_hull(nodes, shells))
    f = rep.of_kind("non_manifold_edges")[0]
    assert 7 in f.shell_ids
    assert {1, 2} <= set(f.node_ids)
    assert rep.of_kind("open_edges")                  # the flap's other edges are open
    with pytest.raises(H.HullError):
        H.prepare(_hull(nodes, shells))


def test_non_manifold_vertex():
    n1, s1 = _cube()
    n2, s2 = _cube(first_node=11, first_shell=11)
    n2 = {k: (x + 1, y + 1, z + 1) for k, (x, y, z) in n2.items()}
    # the cubes touch in the point (1, 1, 1): make that one node
    corner, twin = _at(n1, (1, 1, 1)), _at(n2, (1, 1, 1))
    s2 = [(e, p, [corner if n == twin else n for n in c]) for e, p, c in s2]
    del n2[twin]
    rep = H.diagnose(_hull({**n1, **n2}, s1 + s2))
    assert rep.of_kind("non_manifold_vertices")[0].node_ids == (corner,)
    assert not rep.of_kind("open_edges")


def test_missing_nodes_and_degenerate_faces():
    nodes, shells = _cube()
    del nodes[8]
    rep = H.diagnose(_hull(nodes, shells))
    f = rep.of_kind("missing_nodes")[0]
    assert f.node_ids == (8,)
    assert set(f.shell_ids) == {e for e, _, c in shells if 8 in c}
    with pytest.raises(H.HullError):
        H.prepare(_hull(nodes, shells))

    nodes, shells = _cube()
    a, b = _at(nodes, (0, 0, 1)), _at(nodes, (1, 0, 1))
    nodes[9] = (0.5, 0.0, 1.0)
    shells.append((7, 1, [a, b, 9]))               # three collinear corners
    shells.append((8, 1, [3, 3, 4]))               # a corner twice
    rep = H.diagnose(_hull(nodes, shells))
    assert set(rep.of_kind("degenerate_faces")[0].shell_ids) == {7, 8}


def test_non_orientable_surface():
    # a Moebius strip of five quads has one side: its winding cannot be made consistent
    n = 5
    nodes, shells = {}, []
    for k in range(n):
        a = 2 * np.pi * k / n
        for s, w in ((0, -0.3), (1, 0.3)):
            r = 2 + w * np.cos(a / 2)
            nodes[1 + 2 * k + s] = (r * np.cos(a), r * np.sin(a), w * np.sin(a / 2))
    for k in range(n):
        a, b = 1 + 2 * k, 1 + 2 * ((k + 1) % n)
        conn = [a, b, b + 1, a + 1]
        if k == n - 1:
            conn = [a, b + 1, b, a + 1]
        shells.append((k + 1, 1, conn))
    rep = H.diagnose(_hull(nodes, shells))
    assert "non_orientable" in rep.kinds()
    f = rep.of_kind("non_orientable")[0]
    assert f.shell_ids and f.node_ids


def test_self_intersection_names_the_faces():
    nodes, shells = _cube()
    nodes[_at(nodes, (0, 0, 1))] = (0.0, 0.0, -0.5)   # a top corner pushed through the bottom
    hull = _hull(nodes, shells)
    rep = H.diagnose(hull)
    f = rep.of_kind("self_intersections")[0]
    bottom = shells[1][0]
    assert bottom in f.shell_ids
    assert set(f.shell_ids) <= {e for e, _, _ in shells}
    assert not rep.of_kind("open_edges")


def test_neighbouring_faces_folded_over_each_other_intersect():
    nodes, shells = _cube()
    for k, (x, y, z) in list(nodes.items()):         # the top folded down onto the bottom
        if z == 1:
            nodes[k] = (x, y, 0.0)
    rep = H.diagnose(_hull(nodes, shells))
    assert rep.of_kind("self_intersections")           # top and bottom lie on each other
    assert rep.of_kind("degenerate_faces")             # and the sides are flat


def test_overlapping_cubes_intersect_but_touching_at_a_distance_does_not():
    n1, s1 = _cube()
    n2, s2 = _cube(first_node=11, first_shell=11)
    n2 = {k: (x + 0.5, y + 0.5, z + 0.5) for k, (x, y, z) in n2.items()}
    rep = H.diagnose(_hull({**n1, **n2}, s1 + s2))
    f = rep.of_kind("self_intersections")[0]
    assert set(f.shell_ids) <= set(range(1, 7)) | set(range(11, 17))
    assert any(e <= 6 for e in f.shell_ids) and any(e >= 11 for e in f.shell_ids)
    far = {k: (x + 1.5, y + 0.5, z + 0.5) for k, (x, y, z) in _cube(first_node=11)[0].items()}
    assert not H.diagnose(_hull({**n1, **far}, s1 + s2)).of_kind("self_intersections")


def test_warped_quad_is_reported_with_its_shell():
    nodes, shells = _cube()
    nodes[_at(nodes, (0, 0, 1))] = (0.0, 0.0, 1.9)   # one top corner far up
    hull = _hull(nodes, shells)
    prep = H.prepare(hull)
    f = prep.warnings[0]
    assert f.kind == "warped_quads"
    top = shells[0][0]
    assert top in f.shell_ids
    assert H.prepare(_hull(*_cube())).warnings == []
    assert H.prepare(hull, warp_limit=89.0).warnings == []


# --------------------------------------------------------------------------
# numerics and size
# --------------------------------------------------------------------------

def test_small_cube_far_from_the_origin():
    nodes, shells = _cube()
    nodes = {k: (1e6 + 1e-3 * x, 1e6 + 1e-3 * y, 1e6 + 1e-3 * z)
             for k, (x, y, z) in nodes.items()}
    mixed = [(e, p, c[::-1] if e % 2 else c) for e, p, c in shells]
    hull = _hull(nodes, mixed)
    assert H.diagnose(hull).ok
    prep = H.prepare(hull)
    assert prep.volume == pytest.approx(1e-9, rel=1e-6)
    assert _outward(prep)
    assert prep.points[:, 0].min() > 9.99e5               # coordinates exactly as in the deck


def test_a_few_thousand_faces_run_fast_and_clean():
    import time
    cells = [(i, j) for i in range(40) for j in range(40)]
    nodes, shells = _prism(cells)
    hull = _hull(nodes, shells)
    t0 = time.perf_counter()
    rep = H.diagnose(hull)
    prep = H.prepare(hull)
    elapsed = time.perf_counter() - t0
    assert rep.ok, rep.text()
    assert len(prep) == 2 * len(shells)
    assert prep.volume == pytest.approx(1600.0)
    assert elapsed < 10.0
