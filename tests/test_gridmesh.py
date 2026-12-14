"""Tools.gridmesh: free-form closed bodies in hexahedra, overlay grid and pillow layer."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.DynaParser import Deck, read_string
from HBMToolbox.Tools import gridmesh as gm


def sphere(r=10.0, n=20, axes=(1, 1, 1)):
    theta = np.linspace(0, np.pi, n + 1)[1:-1]
    phi = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    m = len(phi)
    pts = [[0, 0, 1]] + [[np.sin(t) * np.cos(f), np.sin(t) * np.sin(f), np.cos(t)]
                         for t in theta for f in phi] + [[0, 0, -1]]
    tri = [(0, 1 + j, 1 + (j + 1) % m) for j in range(m)]
    for i in range(len(theta) - 1):
        for j in range(m):
            a, b = 1 + i * m + j, 1 + i * m + (j + 1) % m
            tri += [(a, a + m, b), (b, a + m, b + m)]
    last, end = 1 + (len(theta) - 1) * m, len(pts) - 1
    tri += [(end, last + (j + 1) % m, last + j) for j in range(m)]
    return np.array(pts) * np.array(axes) * r, np.array(tri)


def torus(big=10.0, small=4.0, n=48, m=24):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False),
                       np.linspace(0, 2 * np.pi, m, endpoint=False), indexing="ij")
    pts = np.stack([(big + small * np.cos(v)) * np.cos(u), (big + small * np.cos(v)) * np.sin(u),
                    small * np.sin(v)], -1).reshape(-1, 3)
    tri = []
    for i in range(n):
        for j in range(m):
            a, b = i * m + j, ((i + 1) % n) * m + j
            c, d = ((i + 1) % n) * m + (j + 1) % m, i * m + (j + 1) % m
            tri += [(a, b, c), (a, c, d)]
    return pts, np.array(tri)


def rounded_box(size, rad, k=24):
    g = np.linspace(-1, 1, k + 1)
    half = np.array(size) / 2
    pts, tri, off = [], [], 0
    for ax in range(3):
        for s in (-1, 1):
            u, v = np.meshgrid(g, g, indexing="ij")
            q = np.zeros((k + 1, k + 1, 3))
            i0, i1 = [i for i in range(3) if i != ax]
            q[..., ax], q[..., i0], q[..., i1] = s, u, v
            q = q.reshape(-1, 3) * half
            inner = np.clip(q, -(half - rad), half - rad)
            d = q - inner
            nd = np.linalg.norm(d, axis=1, keepdims=True)
            pts.append(inner + np.divide(d, nd, out=np.zeros_like(d), where=nd > 0) * rad)
            flip = s * (1 if ax != 1 else -1) > 0
            for i in range(k):
                for j in range(k):
                    a = off + i * (k + 1) + j
                    b, c = a + 1, a + k + 1
                    tri += [(a, b, c + 1), (a, c + 1, c)] if flip else \
                        [(a, c + 1, b), (a, c, c + 1)]
            off += (k + 1) ** 2
    pts, tri = np.concatenate(pts), np.array(tri)
    _, first, inv = np.unique(np.round(pts / 1e-6).astype(np.int64), axis=0,
                              return_index=True, return_inverse=True)
    tri = inv.ravel()[tri]
    keep = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    return pts[first], tri[keep]


BODIES = {
    "sphere": (lambda: sphere(), 1.0, 0.02),
    "ellipsoid": (lambda: sphere(10, 20, (1, 0.7, 0.5)), 1.0, 0.03),
    "torus": (lambda: torus(), 1.0, 0.03),
    "rounded box": (lambda: rounded_box((24, 16, 12), 3.0), 1.0, 0.03),
    "plate": (lambda: rounded_box((30, 20, 3.0), 0.8), 1.0, 0.06),
}


def _compiled() -> bool:
    return gm._Engine(None).module is not None


BACKENDS = ["python", pytest.param("rust:strict", marks=pytest.mark.skipif(
    not _compiled(), reason="the compiled smoothing is not built"))]


@pytest.fixture(scope="module", params=[(n, b) for n in sorted(BODIES) for b in
                                        ("python", "rust:strict")],
                ids=lambda p: f"{p[0]}-{p[1]}")
def body(request):
    name, backend = request.param
    if backend == "rust:strict" and not _compiled():
        pytest.skip("the compiled smoothing is not built")
    make, size, volume = BODIES[name]
    points, tri = make()
    return name, points, tri, size, volume, gm.compute_body(points, tri, size, backend=backend)


def test_every_body_is_a_sound_mesh_of_the_right_volume(body):
    name, points, tri, size, tolerance, result = body
    rep = result.report
    assert result.ok and result.mesh.check().ok
    assert rep.negative_cells == 0 and rep.min_jacobian > 0.3, rep.text()
    assert abs(rep.volume_error) < tolerance, rep.text()
    assert rep.max_deviation < 0.5 * size, rep.text()
    assert rep.cells == rep.core_cells + rep.pillow_cells == len(result.mesh.cells)
    assert result.mesh.cells.shape[1] == 8 and result.mesh.check().hexas == rep.cells
    assert result.mesh.check().pieces == 1
    assert "hexahedra" in result.text() and rep.hexahedra == rep.cells


def test_the_nodes_of_the_skin_lie_on_the_surface(body):
    from HBMToolbox.Tools.closest_point import SurfaceLocator

    name, points, tri, size, _, result = body
    skin = np.unique(result.mesh.skin())
    d = SurfaceLocator(points, tri).nearest(result.mesh.points[skin])[2]
    assert d.max() < 1e-6 * size * 10


def test_the_same_input_gives_the_same_mesh():
    points, tri = sphere(8, 16)
    a = gm.compute_body(points, tri, 1.2)
    b = gm.compute_body(points, tri, 1.2)
    assert np.array_equal(a.mesh.cells, b.mesh.cells)
    assert np.array_equal(a.mesh.points, b.mesh.points)


def test_empty_cuts_use_the_regular_grid():
    points, tri = sphere(8, 16)
    a = gm.compute_body(points, tri, 1.2)
    b = gm.compute_body(points, tri, 1.2, cuts=iter([]), methods={})
    np.testing.assert_array_equal(a.mesh.cells, b.mesh.cells)
    np.testing.assert_array_equal(a.mesh.points, b.mesh.points)
    with pytest.raises(gm.GridMeshError, match="region methods need cuts"):
        gm.compute_body(points, tri, 1.2, cuts=[], methods={1: "overlay"})


def test_the_winding_does_not_matter_and_a_rotated_grid_works():
    points, tri = sphere(8, 16)
    flipped = gm.compute_body(points, tri[:, ::-1], 1.2)
    assert flipped.report.min_jacobian > 0.3
    turned = gm.compute_body(points, tri, 1.2, frame=[[1, 1, 0], [-1, 1, 0], [0, 0, 1]])
    assert turned.ok and abs(turned.report.volume_error) < 0.03
    assert gm.compute_body(points, tri, 1.2, frame="principal").ok
    assert gm.compute_body(points, tri, 1.2, origin=[0.3, 0.2, 0.1]).ok


def test_an_inside_callable_replaces_the_crossings():
    points, tri = sphere(8, 16)
    result = gm.compute_body(points, tri, 1.2, inside=lambda p: np.linalg.norm(p, axis=1) < 8)
    assert result.ok and abs(result.report.volume_error) < 0.03


def test_two_pieces_keep_the_larger_and_say_so():
    a, ta = sphere(8, 16)
    b, tb = sphere(4, 12)
    points = np.concatenate([a, b + [30, 0, 0]])
    result = gm.compute_body(points, np.concatenate([ta, tb + len(a)]), 1.2)
    assert any("separate piece" in r for r in result.report.repairs)
    assert result.report.core_cells > 100 and result.mesh.check().pieces == 1


def test_a_repair_makes_two_blocks_meeting_at_an_edge_one_manifold_body():
    occ = np.zeros((6, 6, 6), bool)
    occ[1:3, 1:3, 1:4] = True
    occ[3:5, 3:5, 1:4] = True                        # meets the first along an edge only
    score = np.where(occ, 1.0, 1.0)
    score = np.pad(score, 1, constant_values=-1.0)
    occ = np.pad(occ, 1)
    valid = gm._tables()[0]
    assert (~valid[gm._patterns(occ)]).any()
    gm._fix(occ, score, ~valid[gm._patterns(occ)], "add", 0.5)
    assert valid[gm._patterns(occ)].all()


def test_failures_are_in_words():
    points, tri = sphere(8, 12)
    with pytest.raises(gm.GridMeshError, match="not closed"):
        gm.compute_body(points, tri[1:], 1.0)
    with pytest.raises(gm.GridMeshError, match="no (cell|grid node)"):
        gm.compute_body(points, tri, 5.5)
    with pytest.raises(gm.GridMeshError, match="positive"):
        gm.compute_body(points, tri, 0.0)


def _shell_deck(points, tri) -> Deck:
    deck = Deck()
    mat = deck.add_material_elastic(1)
    mat.ro, mat.e, mat.pr = 1e-9, 100.0, 0.3
    deck.add_shell_section(2)
    deck.add_part(4, "skin", secid=2, mid=1)
    deck.add_nodes({101 + i: p for i, p in enumerate(points)})
    deck.add_element_arrays("shell", np.arange(len(tri)) + 101, np.full(len(tri), 4),
                            np.concatenate([tri, tri[:, 2:]], axis=1) + 101)
    return deck


def test_a_hull_of_a_deck_is_filled_and_written_with_ids_from_the_label_range():
    points, tri = sphere(8, 12)
    deck = _shell_deck(points, tri)
    n_nodes = len(deck.get_nodes())
    fill = gm.compute_fill(deck, [4], 1.2)
    assert fill.hull_parts == (4,) and fill.ok
    report = fill.apply(deck, material=1, title="core")
    assert deck.part_element_family(report.part) == "solid"
    assert len(deck.get_nodes()) == n_nodes + len(fill.mesh.points)
    out = read_string(deck.write_string())
    assert len(out.get_nodes()) == len(deck.get_nodes())
    deck2 = _shell_deck(points, tri)
    assert gm.fill_hull(deck2, [4], 1.2, material=1, title="core").part == report.part


def test_a_hull_that_is_not_closed_is_named_and_the_deck_stays():
    from HBMToolbox.Tools.tetmesh import FillError

    points, tri = sphere(8, 12)
    deck = _shell_deck(points, tri[:-3])
    with pytest.raises(FillError):
        gm.compute_fill(deck, [4], 1.2)


def test_a_mesh_below_the_jacobian_target_needs_accept_quality():
    points, tri = sphere(8, 16)
    result = gm.compute_body(points, tri, 1.2)
    result.report.min_jacobian = 0.2
    deck = Deck()
    deck.add_material_elastic(1)
    with pytest.raises(gm.GridMeshError, match="accept_quality"):
        result.apply(deck, material=1)
    assert result.apply(deck, material=1, accept_quality=True).new_part


def test_a_thin_plate_of_three_sizes_has_elements_through_the_thickness():
    points, tri = BODIES["plate"][0]()
    result = gm.compute_body(points, tri, 1.0)
    z = result.mesh.points[:, 2]
    assert len(np.unique(np.round(z, 6))) > 3 and result.report.cells > 1000


# ---- thin and sharp bodies, pentahedra ----------------------------------------------------

def revolved(profile, n=40):
    """The closed surface of a profile ``(r, z)`` turned about z, from the pole on the axis
    (r = 0) to the other."""
    prof = np.array(profile, dtype=float)
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts, rings = [], []
    for r, z in prof:
        if r < 1e-12:
            pts.append([0.0, 0.0, z])
            rings.append(np.full(n, len(pts) - 1))
        else:
            rings.append(len(pts) + np.arange(n))
            pts += [[r * np.cos(f), r * np.sin(f), z] for f in phi]
    tri = []
    for a, b in zip(rings[:-1], rings[1:], strict=True):
        for j in range(n):
            k = (j + 1) % n
            if a[j] != a[k]:
                tri.append((a[j], b[j], a[k]))
            if b[j] != b[k]:
                tri.append((a[k], b[j], b[k]))
    return np.array(pts), np.array(tri)


def lens(radius=20.0, half=6.0, k=16):
    """Biconvex lens with a sharp rim."""
    s = np.linspace(0, 1, k + 1)[:-1]
    return revolved([(radius * x, half * (1 - x * x)) for x in s] + [(radius, 0.0)]
                    + [(radius * x, -half * (1 - x * x)) for x in s[::-1]])


def knife_flange(root=1.2):
    """A ball with a thin flange round it that ends in a knife edge."""
    return revolved([(0, 8), (3, 7.4), (5.5, 5.8), (7.5, 3.2), (8, root), (14, 0.0), (8, -root),
                     (7.5, -3.2), (5.5, -5.8), (3, -7.4), (0, -8)], 48)


def thin_spindle(radius=5.0, half=22.0):
    return revolved([(0, half), (radius * 0.5, half * 0.6), (radius, 0.0),
                     (radius * 0.5, -half * 0.6), (0, -half)], 48)


THIN = {"lens": (lens, 2.0), "knife flange": (knife_flange, 1.5),
        "thin spindle": (thin_spindle, 2.0)}


@pytest.mark.parametrize("name", sorted(THIN))
def test_thin_and_sharp_bodies_give_sound_elements_and_an_honest_report(name):
    make, size = THIN[name]
    points, tri = make()
    result = gm.compute_body(points, tri, size)
    rep = result.report
    assert rep.negative_cells == 0 and rep.min_jacobian > 0.3, rep.text()
    assert rep.hexahedra + rep.pentahedra + rep.pyramids == rep.cells
    assert result.mesh.check().pieces == 1
    # what is not captured (the thin rim) is said: ok only when the volume and faces follow
    follows = abs(rep.volume_error) <= gm.MAX_VOLUME_ERROR
    assert result.ok == (follows and not any("too coarse" in w for w in rep.warnings))
    if not result.ok:
        assert any("too coarse" in w for w in rep.warnings)
    off = gm.compute_body(points, tri, size, wedges=False)
    assert off.report.pentahedra == off.report.pyramids == 0


def test_a_mesh_that_does_not_follow_the_body_is_not_ok():
    points, tri = rounded_box((40, 40, 40), 0.5, k=8)
    turned = [[-0.82, 0.41, 0.41], [0.0, -0.71, 0.71], [0.58, 0.58, 0.58]]   # a grid askew
    coarse = gm.compute_body(points, tri, 10.0, frame=turned, thin=False)
    assert coarse.report.volume_error < -0.05 and not coarse.ok
    assert any("too coarse" in w for w in coarse.report.warnings)
    with pytest.raises(gm.GridMeshError, match="does not pass"):
        coarse.apply(Deck(), material=1)
    assert gm.compute_body(points, tri, 10.0, frame="principal").ok       # the grid fits it
    fine = gm.compute_body(points, tri, 4.0, frame=turned)
    assert abs(fine.report.volume_error) < 0.1


def test_the_principal_frame_of_a_body_without_axes_is_the_models():
    points, tri = rounded_box((40, 40, 40), 0.5, k=8)
    assert np.allclose(gm._frame(points, gm._oriented(points, tri), "principal"), np.eye(3))
    ball, bt = sphere(8, 16)
    assert np.allclose(gm._frame(ball, gm._oriented(ball, bt), "principal"), np.eye(3))
    # two equal moments: the odd axis stays an axis of the frame
    cyl, ct = revolved([(0, 12), (5, 12), (5, -12), (0, -12)], 32)
    q = gm._frame(cyl, gm._oriented(cyl, ct), "principal")
    assert np.isclose(np.abs(q[:, 2]).max(), 1.0) and np.isclose(np.linalg.det(q), 1.0)


@pytest.fixture
def forced(monkeypatch):
    """Every pillow element counts as poor and short edges are merged readily, so that the
    pentahedra and pyramids are made on a body that does not need them."""
    monkeypatch.setattr(gm, "TARGET_JACOBIAN", 2.0)
    monkeypatch.setattr(gm, "_SHORT_EDGE", 0.8)
    points, tri = sphere(8, 16)
    return gm.compute_body(points, tri, 1.0)


def test_merges_that_would_leave_pyramids_are_taken_back(forced):
    rep, mesh = forced.report, forced.mesh
    assert rep.pyramids == 0 and (gm._kinds(mesh.cells) < 2).all()
    assert rep.hexahedra + rep.pentahedra == rep.cells == len(mesh.cells)
    assert mesh.check().ok and rep.negative_cells == 0, rep.text()


def test_surface_smoothing_balances_spacing_across_a_hex_penta_interface():
    from HBMToolbox.Tools.closest_point import SurfaceLocator

    # A two-cell-wide strip with rectangular top faces. Only the shared row may slide.
    section = [(0, 0), (0.5, 0), (0, 1), (0.5, 1), (2, 1)]
    points = np.array([(x, y, z) for y in range(3) for x, z in section], dtype=float)
    pair = np.array([[0, 1, 6, 5, 2, 3, 8, 7], [1, 4, 9, 6, 3, 3, 8, 8]])
    cells = np.concatenate([pair, pair + 5])
    quads = np.array([[2, 3, 8, 7], [3, 4, 9, 8], [7, 8, 13, 12], [8, 9, 14, 13]])
    locator = SurfaceLocator(points, np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]))
    row = [3, 8, 13]
    edges = np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)])
    smoother = gm._Smoother(points, cells, row, edges, locator, 1.0)
    smoother.shape_surface(quads, 10)
    assert np.allclose(smoother.points[row, 0], 1, atol=0.05)
    assert np.allclose(smoother.points[row, 1:], points[row, 1:])
    assert smoother.cell_jacobians().min() >= gm._KEEP_JACOBIAN


def test_only_closed_runs_of_merged_edges_stay():
    # a ring of four quads round a band (a closed run) and a strip of three (an open one)
    ring = np.array([[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    pairs = [(0, 4), (1, 5), (2, 6), (3, 7)]                 # the rungs: every quad, two
    root = gm._pentahedra_only(8, ring, pairs)
    assert root is not None and len(np.unique(root)) == 4
    strip = ring[:3]
    assert gm._pentahedra_only(8, strip, pairs[:3]) is None  # its ends: one merged edge each
    assert gm._pentahedra_only(8, ring, pairs[:3]) is None   # the ring left open


def test_the_quality_check_of_a_deck_agrees_with_the_report_on_pentahedra(forced):
    from HBMToolbox.Tools.quality import MeshQuality

    deck = Deck()
    deck.add_material_elastic(1)
    forced.apply(deck, material=1, accept_quality=True)
    quality = MeshQuality(deck).run(min_volume=0.0, min_jacobian=0.0)
    counts = quality.counts()
    assert not {"volume", "jacobian", "negative_volume"} & set(counts), counts
    assert forced.report.negative_cells == 0
    from HBMToolbox.Tools.blockmesh import _scaled_jacobians

    ours = gm._quality(forced.mesh.points[forced.mesh.cells], gm._kinds(forced.mesh.cells))
    theirs = _scaled_jacobians(forced.mesh.points, forced.mesh.cells)
    assert np.allclose(ours, theirs)


def test_without_wedges_every_element_is_a_hexahedron(monkeypatch):
    monkeypatch.setattr(gm, "TARGET_JACOBIAN", 2.0)
    monkeypatch.setattr(gm, "_SHORT_EDGE", 0.8)
    points, tri = sphere(8, 16)
    plain = gm.compute_body(points, tri, 1.0, wedges=False)
    assert plain.report.pentahedra == plain.report.pyramids == 0
    assert (gm._kinds(plain.mesh.cells) == 0).all()


def _along(mesh, axis) -> float:
    """The share of the core hexahedra's edges that run along ``axis``."""
    c = mesh.cells
    e = mesh.points[c[:, [1, 3, 4]]] - mesh.points[c[:, [0, 0, 0]]]
    e /= np.linalg.norm(e, axis=-1, keepdims=True)
    return float((np.abs(e @ axis) > 0.97).any(axis=1).mean())


def test_a_long_body_is_meshed_along_its_length_or_a_direction_given():
    turn = np.array([[0.8, 0.0, 0.6], [0.0, 1.0, 0.0], [-0.6, 0.0, 0.8]])
    points, tri = rounded_box((60, 14, 10), 3, k=8)
    points = points @ turn.T                                # long along turn's first column
    length = turn[:, 0]
    q = gm._frame(points, gm._oriented(points, tri), "principal")
    assert np.isclose(np.abs(q @ length).max(), 1.0, atol=1e-3)
    mesh = gm.compute_body(points, tri, 2.0).mesh            # principal by default
    assert _along(mesh, length) > 0.8
    assert _along(gm.compute_body(points, tri, 2.0, frame=None).mesh, length) < 0.3
    fibre = np.array([0.6, 0.0, -0.8]) @ turn.T              # any direction given
    fibre = fibre / np.linalg.norm(fibre)
    q = gm._frame(points, gm._oriented(points, tri), fibre)
    assert np.allclose(q @ q.T, np.eye(3), atol=1e-9) and np.allclose(q[2], fibre)
    assert np.linalg.det(q) > 0
    with pytest.raises(gm.GridMeshError, match="direction"):
        gm._frame(points, tri, [0, 0, 0])


def test_poor_elements_mesh_the_body_again_on_a_grid_shifted_by_half_a_cell(monkeypatch):
    points, tri = sphere(10.0)
    origins = []
    real = gm._attempt

    def attempt(lattice, *args):
        origins.append(lattice.origin.copy())
        return real(lattice, *args)

    monkeypatch.setattr(gm, "_attempt", attempt)
    monkeypatch.setattr(gm, "_RETRY_BELOW", 0.99)              # every mesh counts as poor
    result = gm.compute_body(points, tri, 2.5)
    assert len(origins) == 4                                   # as it was, then x, y, z
    assert np.allclose((np.array(origins[1:]) - origins[0]) / 2.5 % 1.0, np.eye(3) * 0.5)
    assert any("4 grid positions tried" in r for r in result.report.repairs)
    assert result.report.negative_cells == 0 and result.mesh.check().ok
    for options in ({"retry": False}, {"origin": (0.0, 0.0, 0.0)}):
        origins.clear()
        gm.compute_body(points, tri, 2.5, **options)
        assert len(origins) == 1


# ---- refinement: cells split into 27 with transitions of hexahedra -------------------------

def test_refinement_templates_fill_the_cells_with_conforming_positive_hexahedra():
    from HBMToolbox.Tools import _hexrefine as hr
    from HBMToolbox.Tools.blockmesh import _volumes

    assert hr.tables()[0].sum() == 1 + 8 + 12 + 6 + 1       # none, corner, edge, face, all
    rng = np.random.default_rng(7)
    n = 4
    cells = np.argwhere(np.ones((n,) * 3, dtype=bool))
    for _ in range(60):
        marked = rng.random((n + 1,) * 3) < rng.uniform(0.05, 0.4)
        hr.close_marks(marked, cells)
        pats = hr.patterns(marked, cells)
        assert hr.tables()[0][pats].all()
        whole = pats == hr.WHOLE
        third = np.argwhere(np.ones((3, 3, 3), dtype=bool))
        fine = (cells[whole][:, None] * 3 + third[None]).reshape(-1, 3)
        keys = np.concatenate([hr.template_hexes(cells[~whole], pats[~whole]),
                               (fine[:, None] + hr._HEX[None]) * 2]).reshape(-1, 3)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        points, hexes = uniq / 6.0, inv.reshape(-1, 8)
        vol = _volumes(points, hexes)
        hexes[vol < 0] = hexes[vol < 0][:, [0, 3, 2, 1, 4, 7, 6, 5]]
        assert abs(np.abs(vol).sum() - n ** 3) < 1e-9                  # no gap, no overlap
        assert gm._scaled_jacobians(points[hexes]).min() > 0.3
        faces = np.sort(hexes[:, gm._FACES].reshape(-1, 4), axis=1)
        outer = points[faces[gm._once(faces)]]                       # (F, 4, 3)
        on_box = np.zeros(len(outer), dtype=bool)
        for a in range(3):
            on_box |= (outer[..., a] == 0).all(axis=1) | (outer[..., a] == n).all(axis=1)
        assert on_box.all()                                    # every inner face is shared


def test_the_marks_close_round_a_region_without_spreading():
    from HBMToolbox.Tools import _hexrefine as hr

    n = 12
    cells = np.argwhere(np.ones((n,) * 3, dtype=bool))
    box = np.zeros((n + 1,) * 3, dtype=bool)
    box[4:8, 4:8, 4:6] = True
    assert hr.close_marks(box.copy(), cells).sum() == box.sum()          # a box is settled
    ell = np.zeros_like(box)
    ell[4:8, 4:6, 4:6] = ell[4:6, 4:8, 4:6] = True
    closed = hr.close_marks(ell.copy(), cells)
    assert (closed == box).all()                     # the L's notch is filled, nothing more


def spindle_with_tendons(length=160.0, belly=12.0, tendon=3.5):
    """A muscle-like body: a belly that ends in thin tendons at both ends."""
    z = np.linspace(-length / 2, length / 2, 41)
    r = tendon + (belly - tendon) * np.cos(np.pi * z / length) ** 2
    return revolved([(0, z[0] - 1)] + list(zip(r, z, strict=True)) + [(0, z[-1] + 1)], 32)


def test_where_the_body_is_too_thin_for_the_size_the_cells_are_split():
    points, tri = spindle_with_tendons()
    plain = gm.compute_body(points, tri, 5.0, thin=False)
    assert plain.report.refined_cells == 0 and not plain.ok       # the tendons are lost
    split = gm.compute_body(points, tri, 5.0)
    rep = split.report
    assert rep.refined_cells > 0 and any("split into 27" in r for r in rep.repairs)
    assert rep.pyramids == 0 and rep.negative_cells == 0 and rep.min_jacobian > 0.3, rep.text()
    assert split.ok and split.mesh.check().pieces == 1
    assert abs(rep.volume_error) < abs(plain.report.volume_error) / 2
    z = split.mesh.points[:, 2]
    assert z.min() < -75 and z.max() > 75                            # down the tendons
    cells = split.mesh.points[split.mesh.cells]
    edge = np.max([np.linalg.norm(cells[:, b] - cells[:, a], axis=-1)
                   for a, b in ((0, 1), (1, 2), (0, 4))], axis=0)   # each element's longest
    middle = np.abs(cells[..., 2].mean(axis=1)) < 20
    assert np.median(edge[middle]) > 4.0 and edge.min() < 5.0 / 2   # the size kept in the belly


def test_progress_hears_the_stages_and_what_it_raises_ends_the_meshing():
    points, tri = sphere(10.0)
    heard = []
    gm.compute_body(points, tri, 2.5, progress=heard.append)
    assert "Placing the grid in the body" in heard and "Smoothing the elements" in heard

    class Stop(Exception):
        pass

    def stop(text):
        if text == "Smoothing the elements":
            raise Stop

    with pytest.raises(Stop):
        gm.compute_body(points, tri, 2.5, progress=stop)
    heard.clear()
    gm.compute_body(points, tri, 2.5)                     # the next run reports to no one
    assert not heard


def test_thickness_and_a_suggested_size():
    points, tri = rounded_box((40, 40, 40), 0.5, k=8)
    t = gm.thickness(points, tri)
    assert 25 < t < 28                        # 4 V / A of a cube of 40: 26.7, rounded: 26.9
    assert gm.suggest_size(points, tri) == 5.0          # 26.9 / 6 = 4.49 -> 5 (nearer)
    assert gm.suggest_size(points, tri, across=2) == 15.0
    assert gm.suggest_size(*spindle_with_tendons()) == 3.0  # 17.5 / 6
    with pytest.raises(ValueError):
        gm.suggest_size(points, tri, across=0)


def test_split_cells_that_stay_folded_are_given_up_after_the_first_stage(monkeypatch):
    seen = []
    real = gm._smoothed

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        seen.append((kwargs.get("give_up", False), out is None))
        return out

    monkeypatch.setattr(gm, "_folded", lambda smoother: 1.0)   # as if every element folded
    monkeypatch.setattr(gm, "_smoothed", spy)
    points, tri = spindle_with_tendons()
    result = gm.compute_body(points, tri, 5.0, retry=False)
    assert seen[0] == (True, True) and seen[1] == (False, False)
    assert result.report.refined_cells == 0
    assert any("first smoothing stage" in n for n in result.report.repairs + result.report.warnings)


def _box(side=20.0, n=1):
    """A cube of ``side`` with each face cut into ``n`` x ``n`` squares of two triangles."""
    g = np.linspace(0.0, side, n + 1)
    pts, tri = [], []
    for ax in range(3):
        for s in (0, 1):
            i0, i1 = [i for i in range(3) if i != ax]
            base = len(pts)
            for u in g:
                for v in g:
                    q = np.zeros(3)
                    q[ax], q[i0], q[i1] = s * side, u, v
                    pts.append(q)
            for i in range(n):
                for j in range(n):
                    a = base + i * (n + 1) + j
                    b, c, d = a + 1, a + n + 2, a + n + 1
                    tri += [(a, d, c), (a, c, b)]
    pts = np.array(pts)
    _, first, inv = np.unique(np.round(pts, 9), axis=0, return_index=True, return_inverse=True)
    tri = inv.ravel()[np.array(tri)]
    # wind each face outward
    a, b, c = (pts[first][tri[:, k]] for k in range(3))
    out = np.einsum("ij,ij->i", np.cross(b - a, c - a), (a + b + c) / 3 - side / 2) < 0
    tri[out] = tri[out][:, ::-1]
    return pts[first], tri


def test_the_principal_frame_does_not_hang_on_how_plane_faces_are_cut():
    # 12 triangles put a grid axis on the cube's diagonal when the moments were summed
    # from the triangles' centroids: the mesh lost 10 % of the volume
    frames, moments = [], []
    for n in (1, 2, 3):
        points, tri = _box(20.0, n)
        tri = gm._oriented(points, tri)
        frames.append(gm._frame(points, tri, "principal"))
        moments.append(gm._second_moments(points, tri))
    for f in frames:
        assert np.allclose(f, np.eye(3))
    for area, centre, m in moments[1:]:
        assert np.isclose(area, moments[0][0]) and np.allclose(centre, moments[0][1])
        assert np.allclose(m, moments[0][2])
    assert np.allclose(moments[0][2], np.eye(3) * moments[0][2][0, 0])


def test_far_from_the_origin_the_volume_and_the_size_stay():
    points, tri = sphere(10, 20, (1, 0.7, 0.5))
    tri = gm._oriented(points, tri)
    volume, size = gm._signed_volume(points, tri), gm.suggest_size(points, tri)
    for shift in (1e6, 1e7):
        far = points + shift
        assert np.isclose(gm._signed_volume(far, gm._oriented(far, tri)), volume, rtol=1e-6)
        assert gm.suggest_size(far, tri) == size


def test_an_inside_callable_is_asked_in_model_coordinates_on_a_turned_grid():
    centre, radii = np.array([40.0, 10.0, 0.0]), np.array([10.0, 7.0, 5.0])
    points, tri = sphere(10, 20, (1, 0.7, 0.5))
    points = points + centre
    turned = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    counted = gm.compute_body(points, tri, 1.0, frame=turned)
    asked = gm.compute_body(points, tri, 1.0, frame=turned,
                            inside=lambda p: (((p - centre) / radii) ** 2).sum(axis=1) - 1.0)
    assert asked.ok and abs(asked.report.cells - counted.report.cells) <= \
        0.02 * counted.report.cells


def test_a_volume_that_is_off_meshes_the_body_again(monkeypatch):
    points, tri = sphere(10.0)
    tries = []
    real = gm._attempt

    def attempt(lattice, *args):
        tries.append(1)
        return real(lattice, *args)

    monkeypatch.setattr(gm, "_attempt", attempt)
    monkeypatch.setattr(gm, "MAX_VOLUME_ERROR", -1.0)          # every volume counts as off
    result = gm.compute_body(points, tri, 2.5)
    assert len(tries) == 4
    assert any("the volume is off in each" in r for r in result.report.repairs)


# ---- the compiled smoothing ---------------------------------------------------------------
pytestmark_compiled = pytest.mark.skipif(not _compiled(),
                                         reason="the compiled smoothing is not built")


@pytestmark_compiled
@pytest.mark.parametrize("name", ["sphere", "torus", "rounded box"])
def test_both_backends_give_meshes_of_the_same_quality_volume_and_surface_deviation(name):
    from HBMToolbox.Tools.blockmesh import _volumes

    points, tri = BODIES[name][0]()
    py = gm.compute_body(points, tri, 1.0, backend="python")
    rs = gm.compute_body(points, tri, 1.0, backend="rust:strict")
    assert py.report.cells == rs.report.cells
    a, b = py.scaled_jacobians(), rs.scaled_jacobians()
    assert abs(a.min() - b.min()) < 0.05 and abs(np.median(a) - np.median(b)) < 0.02
    va, vb = (float(_volumes(r.mesh.points, r.mesh.cells).sum()) for r in (py, rs))
    assert abs(va / vb - 1.0) < 2e-3
    assert abs(py.report.max_deviation - rs.report.max_deviation) < 0.1
    assert abs(py.report.mean_deviation - rs.report.mean_deviation) < 0.02
    assert py.ok == rs.ok


@pytestmark_compiled
def test_the_compiled_smoothing_is_deterministic_and_stops_where_progress_raises():
    points, tri = sphere(10.0, 12)
    a = gm.compute_body(points, tri, 2.0, backend="rust:strict")
    b = gm.compute_body(points, tri, 2.0, backend="rust:strict")
    assert np.array_equal(a.mesh.points, b.mesh.points)
    heard = []

    def stop(text):
        heard.append(text)
        if "Smoothing" in text and len(heard) > 3:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        gm.compute_body(points, tri, 2.0, backend="rust:strict", progress=stop)


@pytestmark_compiled
def test_a_fault_of_the_compiled_code_falls_back_to_python_unless_strict(monkeypatch):
    points, tri = sphere(10.0, 12)

    class PanicException(BaseException):
        pass

    def broken(self):
        raise PanicException("boom")

    monkeypatch.setattr(gm._Smoother, "_compiled", broken)
    assert gm.compute_body(points, tri, 2.0).ok          # Python took over
    with pytest.raises(PanicException):
        gm.compute_body(points, tri, 2.0, backend="rust:strict")


def test_an_unknown_backend_is_refused():
    with pytest.raises(ValueError, match="backend"):
        gm.compute_body(*sphere(10.0, 12), 2.0, backend="gpu")


def test_ray_crossings_on_shared_edges_and_vertices(monkeypatch):
    points, tri = _box(side=4.0, n=2)
    monkeypatch.setattr(gm, "_JITTER", (0.25, 0.25))
    lat = gm._Lattice(points, tri, 1.0, 0.3, np.array([0.5, -0.25, -0.25]))
    inside = lat.nodes_inside()
    for y, z in ((1, 1), (2, 2), (1, 2), (2, 1)):
        line = np.rint([y - 0.25 - lat.origin[1], z - 0.25 - lat.origin[2]]).astype(int)
        x = lat.origin[0] + np.arange(lat.shape[0])
        np.testing.assert_array_equal(inside[:, line[0], line[1]], (x > 0) & (x < 4))


def test_sloping_face_is_intersected_at_the_offset_ray(monkeypatch):
    points, tri = _box(side=4.0)
    points[:, 0] += points[:, 1]
    monkeypatch.setattr(gm, "_JITTER", (0.25, 0.125))
    lat = gm._Lattice(points, tri, 1.0, 0.3, np.array([0.125, 0.0, 0.0]))
    line = (np.array([1, 2]) - lat.origin[1:]).astype(int)
    x = lat.origin[0] + np.arange(lat.shape[0])
    np.testing.assert_array_equal(lat.nodes_inside()[:, line[0], line[1]],
                                  (x > 1.25) & (x < 5.25))


def test_unused_points_do_not_expand_the_grid():
    points, tri = _box(side=8.0)
    options = dict(size=2.0, smooth=0, shape=0, thin=False, retry=False)
    reference = gm.compute_body(points, tri, **options)
    # Interleave distant unused nodes so the surface indices also need remapping.
    cloud = np.repeat(points, 2, axis=0)
    cloud[::2] += 1e5
    result = gm.compute_body(cloud, tri * 2 + 1, **options)
    np.testing.assert_array_equal(result.mesh.points, reference.mesh.points)
    np.testing.assert_array_equal(result.mesh.cells, reference.mesh.cells)


@pytest.mark.parametrize("mode", ["add", "remove"])
def test_manifold_repair_with_deep_core_cells(mode):
    # Two opposite corners touch only at the vertex. All depths are unbounded,
    # and the first occupied cell is frozen, so it must survive either repair.
    occ = np.zeros((2, 2, 2), dtype=bool)
    occ[0, 0, 0] = occ[1, 1, 1] = True
    frozen = np.zeros_like(occ)
    frozen[0, 0, 0] = True
    with np.errstate(invalid="raise"):
        assert gm._fix(occ, np.full(occ.shape, np.inf), np.ones((1, 1, 1), bool),
                       mode, 0.2, frozen)
    assert occ[0, 0, 0]
    assert gm._tables()[0][gm._patterns(occ)].all()
