"""HBMToolbox.Tools.MeshSmoother -- Taubin shell-surface smoothing."""

from __future__ import annotations

import numpy as np
from HBMToolbox.DynaParser import Deck, EndMarker, KeywordMarker
from HBMToolbox.Tools import MeshSmoother


def _flat_grid(n: int = 6, *, bump: float = 0.6) -> Deck:
    """An ``n x n`` flat shell grid over [0,n]^2 at z=0, with one interior node
    pushed up by *bump* in z (a single-node wrinkle to be smoothed out)."""
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    g = {}
    nid = 1
    mid = (n // 2, n // 2)
    for j in range(n + 1):
        for i in range(n + 1):
            g[(i, j)] = nid
            z = bump if (i, j) == mid else 0.0
            deck.add_node(nid, [float(i), float(j), z])
            nid += 1
    part = deck.add_part(5)
    part.secid = 1
    eid = 1
    for j in range(n):
        for i in range(n):
            deck.add_element_shell(
                eid, 5, [g[(i, j)], g[(i + 1, j)], g[(i + 1, j + 1)], g[(i, j + 1)]])
            eid += 1
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck, g[mid], [g[(0, 0)], g[(n, 0)], g[(n, n)], g[(0, n)]]


def _folded_plate(n: int = 6) -> Deck:
    """Two flat plates meeting at a 90° crease along ``x = n/2``."""
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    g, nid, half = {}, 1, n // 2
    for j in range(n + 1):
        for i in range(n + 1):
            g[(i, j)] = nid
            deck.add_node(nid, [float(min(i, half)), float(j), float(max(0, i - half))])
            nid += 1
    part = deck.add_part(5)
    part.secid = 1
    eid = 1
    for j in range(n):
        for i in range(n):
            deck.add_element_shell(
                eid, 5, [g[(i, j)], g[(i + 1, j)], g[(i + 1, j + 1)], g[(i, j + 1)]])
            eid += 1
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck, [g[(half, j)] for j in range(1, n)]      # interior crease-line nodes


def test_smoothing_flattens_an_interior_bump() -> None:
    deck, bump_nid, corner_nids = _flat_grid(6, bump=0.6)
    moved = MeshSmoother(deck, parts=[5], angle=60.0).run(iterations=20, lam=0.5)
    assert moved > 0
    # the lifted interior node is pulled back toward the z=0 plane
    assert deck.graph.node_coordinates(bump_nid)[2] < 0.3     # was 0.6
    # boundary (corner) nodes are held fixed
    for c in corner_nids:
        assert np.isclose(deck.graph.node_coordinates(c)[2], 0.0)


def test_no_feature_angle_by_default_so_nothing_inside_the_part_is_pinned() -> None:
    # Without an explicit feature angle no crease is detected at all: the whole
    # surface is smoothed and only its border is held, so the mesh cannot come back
    # with a pinned node (a kink) in it.
    deck, bump_nid, _ = _flat_grid(6, bump=0.6)
    smoother = MeshSmoother(deck, parts=[5])
    assert smoother.angle is None
    moved = smoother.run(iterations=20, lam=0.5)
    assert deck.graph.node_coordinates(bump_nid)[2] < 0.3        # was 0.6
    # every one of the 25 interior nodes moved; only the 24 border nodes are held
    assert moved == 25


def test_a_spike_is_not_a_feature_even_with_a_feature_angle() -> None:
    # A lone bump raises the dihedral angle of the edges radiating from its apex past
    # 30 deg. Pinning every node that touches one steep edge would freeze the apex and
    # smooth the mesh around it -- the kink. Such a star of steep edges is noise, not
    # a crease, so it must not pin even when features *are* being preserved.
    deck, bump_nid, _ = _flat_grid(6, bump=0.6)
    MeshSmoother(deck, parts=[5], angle=30.0).run(iterations=20, lam=0.5)
    assert deck.graph.node_coordinates(bump_nid)[2] < 0.3        # was 0.6


def test_a_real_crease_survives_smoothing() -> None:
    # ... while a coherent crease *line* across the surface is preserved: its nodes
    # may slide along the fold, but the fold itself must not be rounded off.
    deck, crease_nids = _folded_plate(6)
    MeshSmoother(deck, parts=[5], angle=30.0).run(iterations=30, lam=0.5)
    for nid in crease_nids:
        x, _, z = deck.graph.node_coordinates(nid)
        assert np.isclose(x, 3.0, atol=1e-9)      # still on the fold line
        assert np.isclose(z, 0.0, atol=1e-9)


def test_monitor_reports_each_iteration_and_can_stop_early() -> None:
    deck, bump_nid, _ = _flat_grid(6, bump=0.6)
    before = deck.graph.node_coordinates(bump_nid).copy()
    seen: list[int] = []

    def monitor(k, nid, coords):
        seen.append(k)
        return k < 5                              # stop after the 5th pair

    # apply=False leaves the deck untouched, so this is a pure trial run
    MeshSmoother(deck, parts=[5]).run(iterations=50, monitor=monitor, apply=False)
    assert seen == list(range(1, 6))
    assert np.allclose(deck.graph.node_coordinates(bump_nid), before)


def test_topology_is_cached_across_runs() -> None:
    # repeated runs (the --optimize search) must not rebuild the connectivity
    deck, _, _ = _flat_grid(6, bump=0.6)
    smoother = MeshSmoother(deck, parts=[5])
    smoother.run(iterations=5)
    topo = smoother._topology("shell", {5})
    smoother.run(iterations=5, angle=45.0)
    assert smoother._topology("shell", {5}) is topo


def test_solid_free_surface_is_smoothed_and_the_interior_is_left_alone() -> None:
    # a 4x4x2 hex block with one top-surface node lifted: the free surface is
    # smoothed, the block's 90 deg edges hold it in shape, the interior never moves
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    n, g, nid = 4, {}, 1
    for k in range(3):
        for j in range(n + 1):
            for i in range(n + 1):
                g[(i, j, k)] = nid
                z = float(k) + (0.6 if (i, j, k) == (2, 2, 2) else 0.0)
                deck.add_node(nid, [float(i), float(j), z])
                nid += 1
    part = deck.add_part(7)
    part.secid = 1
    eid = 1
    for k in range(2):
        for j in range(n):
            for i in range(n):
                deck.add_element_solid(eid, 7, [
                    g[(i, j, k)], g[(i + 1, j, k)], g[(i + 1, j + 1, k)], g[(i, j + 1, k)],
                    g[(i, j, k + 1)], g[(i + 1, j, k + 1)], g[(i + 1, j + 1, k + 1)],
                    g[(i, j + 1, k + 1)]])
                eid += 1
    deck.add(EndMarker.from_block("*END", "*END", []))

    # A solid's free surface is closed -- it has no border to hold it -- so unlike a
    # shell it keeps a default feature angle: the block's 90 deg edges stay creases
    # that hold its shape, and its corners stay put, while the bump is smoothed out.
    assert MeshSmoother(deck, parts=[7]).run(iterations=20, lam=0.5) > 0
    assert deck.graph.node_coordinates(g[(2, 2, 2)])[2] < 2.3           # was 2.6
    assert np.allclose(deck.graph.node_coordinates(g[(0, 0, 0)]), [0.0, 0.0, 0.0])
    # the mid-layer node has no free face: it is not on the surface at all
    assert np.allclose(deck.graph.node_coordinates(g[(2, 2, 1)]), [2.0, 2.0, 1.0])


def test_unknown_part_is_a_no_op() -> None:
    # a part id that is not in the deck smooths nothing and moves no nodes
    deck, bump_nid, _ = _flat_grid(6, bump=0.6)
    before = deck.graph.node_coordinates(bump_nid).copy()
    moved = MeshSmoother(deck, parts=[999]).run(iterations=20, lam=0.5)
    assert moved == 0
    assert np.allclose(deck.graph.node_coordinates(bump_nid), before)


def test_invalid_parameters_raise() -> None:
    import pytest

    deck, _, _ = _flat_grid(3)
    with pytest.raises(ValueError, match="lam must be in"):
        MeshSmoother(deck, parts=[5]).run(lam=1.5)
    with pytest.raises(ValueError, match="mu must be negative"):
        MeshSmoother(deck, parts=[5]).run(lam=0.5, mu=0.2)


def _reference_topology(faces):
    """The topology as the per-face loops built it: edges, their faces, rings."""
    nid = sorted({n for f in faces for n in f})
    local = {n: i for i, n in enumerate(nid)}
    edge_faces = {}
    for fi, face in enumerate(faces):
        loop = [local[n] for n in face]
        for j in range(len(loop)):
            a, b = loop[j], loop[(j + 1) % len(loop)]
            if a != b:
                edge_faces.setdefault((min(a, b), max(a, b)), []).append(fi)
    rings = {i: set() for i in range(len(nid))}
    for a, b in edge_faces:
        rings[a].add(b)
        rings[b].add(a)
    return nid, edge_faces, rings


def test_the_topology_is_the_one_the_face_loops_give() -> None:
    from HBMToolbox.Tools.smoother import _build_topology

    rng = np.random.default_rng(3)
    faces = [list(rng.choice(40, size=int(rng.integers(3, 5)), replace=False) + 1)
             for _ in range(120)]
    topo = _build_topology(faces)
    nid, edge_faces, rings = _reference_topology(faces)
    assert topo.nid.tolist() == nid
    assert [tuple(e) for e in topo.edges.tolist()] == sorted(edge_faces)
    assert topo.n_edge_faces.tolist() == [len(edge_faces[e]) for e in sorted(edge_faces)]
    assert [r[r >= 0].tolist() for r in topo.edge_faces] == [
        edge_faces[e][:2] for e in sorted(edge_faces)]
    for i in range(len(nid)):
        assert topo.ring_idx[i, :topo.ring_deg[i]].tolist() == sorted(rings[i])


def test_a_surface_wound_both_ways_is_oriented_one_way() -> None:
    from HBMToolbox.Tools.smoother import _build_topology, _face_normals

    # a 3 x 3 grid of quads, every other one wound the wrong way
    faces = []
    for j in range(3):
        for i in range(3):
            a = 1 + i + 4 * j
            quad = [a, a + 1, a + 5, a + 4]
            faces.append(quad[::-1] if (i + j) % 2 else quad)
    xyz = np.array([[i, j, 0.0] for j in range(4) for i in range(4)])
    normals = _face_normals(xyz, _build_topology(faces))
    assert np.allclose(np.abs(normals[:, 2]), 1.0)
    assert len(set(np.sign(normals[:, 2]).tolist())) == 1
