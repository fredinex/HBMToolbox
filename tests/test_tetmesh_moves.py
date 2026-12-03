"""The moves of the refinement (tetmesh._refine_*): quality, journal, collapse, cavities, seeds.

The moves work on :class:`~HBMToolbox.Tools.tetmesh._refine_mesh.Mesh`, which has
no notion of a hull beyond "a face with one tet is a hull triangle". Every case
therefore checks the mesh after the move with :func:`mesh_ok`: all tets exactly
positive, every face shared by at most two tets, the faces with one tet are
still the twelve triangles of the cube, and the volumes add up.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.Tools.tetmesh import _refine_cavity as C
from HBMToolbox.Tools.tetmesh._quality import dihedral_cosines, min_dihedrals, tet_min_dihedral
from HBMToolbox.Tools.tetmesh._recover_predicates import orient_pts
from HBMToolbox.Tools.tetmesh._refine_improve import maximin_ascent, positive_angles
from HBMToolbox.Tools.tetmesh._refine_mesh import Mesh
from HBMToolbox.Tools.tetmesh._refine_seed import bcc_lattice, inside_body, seed_points
from HBMToolbox.Tools.tetmesh.recover import tetrahedralize
from HBMToolbox.Tools.tetmesh.refine import Tuning, _Sizing, refine
from HBMToolbox.Tools.tetmesh.verify import dihedral_table, verify_tets

from test_tetmesh_recover import quad_cube

REGULAR = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)


def cube_mesh(scale: float = 1.0):
    hull = quad_cube()
    if scale != 1.0:
        hull = type(hull)(**{**hull.__dict__, "points": hull.points * scale})
    res = tetrahedralize(hull)
    return hull, Mesh(res.points, res.tets)


def mesh_ok(mesh: Mesh, volume: float, hull_faces: int = 12) -> None:
    pl = mesh.pl
    total = 0.0
    for t in mesh.tets.values():
        assert orient_pts(*[pl[v] for v in t]) > 0
        total += C._vol(pl, t)
    assert total == pytest.approx(volume, rel=1e-9)
    counts = [len(v) for v in mesh.faces.values()]
    assert max(counts) <= 2
    assert counts.count(1) == hull_faces


# --------------------------------------------------------------------------
# angles
# --------------------------------------------------------------------------

def test_regular_tet_has_the_known_angle():
    want = np.degrees(np.arccos(1.0 / 3.0))
    assert tet_min_dihedral(*REGULAR.tolist()) == pytest.approx(want, abs=1e-9)
    # the order of the corners and the orientation do not matter
    assert tet_min_dihedral(*REGULAR[[1, 0, 2, 3]].tolist()) == pytest.approx(want, abs=1e-9)


def test_flat_tet_has_angle_zero():
    flat = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
    assert tet_min_dihedral(*flat) == 0.0
    assert min_dihedrals(np.array([flat], dtype=float))[0] == pytest.approx(0.0, abs=1e-6)


def test_fast_angles_agree_with_the_table():
    rng = np.random.default_rng(3)
    p = rng.normal(size=(300, 4, 3))
    table = dihedral_table(p.reshape(-1, 3), np.arange(1200).reshape(-1, 4))
    assert np.allclose(np.degrees(np.arccos(dihedral_cosines(p))), table, atol=1e-9)
    scalar = [tet_min_dihedral(*t.tolist()) for t in p]
    assert np.allclose(scalar, table.min(axis=1), atol=1e-9)


def test_positive_angles_marks_inverted_tets():
    good = REGULAR.copy()
    if orient_pts(*good.tolist()) < 0:
        good[[2, 3]] = good[[3, 2]]
    bad = good[[0, 1, 3, 2]]
    ang = positive_angles(np.array([good, bad]))
    assert (ang[0] > 0).all() and (ang[1] == -1.0).all()


def test_maximin_ascent_finds_the_centre_of_a_star():
    """A node among four triangles of a regular tet's faces: the best place is the middle."""
    tet = REGULAR.copy()
    if orient_pts(*tet.tolist()) < 0:
        tet[[2, 3]] = tet[[3, 2]]
    faces = np.array([[tet[i] for i in f] for f in ((0, 1, 2), (0, 3, 1), (1, 3, 2), (0, 2, 3))])

    def angles(trial):
        p = np.empty((len(trial), 4, 4, 3))
        p[:, :, :3] = faces
        p[:, :, 3] = trial[:, None, :]
        return positive_angles(p.reshape(-1, 4, 3)).reshape(len(trial), -1)

    start = faces.mean(axis=(0, 1)) + np.array([0.3, -0.2, 0.1])
    pos, best = maximin_ascent(angles, start, 1.0, 0.0, lambda p: True)
    assert pos is not None
    assert np.linalg.norm(pos) < 0.05
    assert best == pytest.approx(35.26, abs=0.1)      # half of the regular tet's 70.53 deg


# --------------------------------------------------------------------------
# journal
# --------------------------------------------------------------------------

def snapshot(mesh: Mesh):
    return (dict(mesh.tets), {k: sorted(v) for k, v in mesh.faces.items()},
            [sorted(s) for s in mesh.vtets], list(mesh.pl))


def test_rollback_restores_everything():
    _, mesh = cube_mesh()
    before = snapshot(mesh)
    mesh.begin()
    seed = next(iter(mesh.tets))
    got = mesh.cavity((0.4, 0.45, 0.5), seed)
    assert got is not None
    cav, boundary = got
    idx = mesh.add_point((0.4, 0.45, 0.5))
    mesh.replace(cav, [(f[0], f[1], f[2], idx) for f in boundary])
    mesh.move_point(idx, (0.41, 0.45, 0.5))
    assert snapshot(mesh) != before
    mesh.rollback()
    assert snapshot(mesh) == before


def test_commit_keeps_the_change_and_reports_it():
    _, mesh = cube_mesh()
    n = len(mesh.tets)
    mesh.begin()
    got = mesh.cavity((0.4, 0.45, 0.5), next(iter(mesh.tets)))
    cav, boundary = got
    idx = mesh.add_point((0.4, 0.45, 0.5))
    mesh.replace(cav, [(f[0], f[1], f[2], idx) for f in boundary])
    assert len(mesh.removed_originals()) == len(cav)
    assert len(mesh.added_alive()) == len(boundary)
    mesh.commit()
    assert len(mesh.tets) == n - len(cav) + len(boundary)
    mesh_ok(mesh, 1.0)


# --------------------------------------------------------------------------
# collapse
# --------------------------------------------------------------------------

def mesh_with_node(p):
    _, mesh = cube_mesh()
    seed = next(iter(mesh.vtets[0]))
    cav, boundary = mesh.cavity(p, seed)
    idx = mesh.add_point(p)
    mesh.replace(cav, [(f[0], f[1], f[2], idx) for f in boundary])
    return mesh, idx


def test_collapse_merges_a_node_that_hugs_a_corner():
    mesh, v = mesh_with_node((0.02, 0.03, 0.025))
    mesh_ok(mesh, 1.0)
    before = C.star_min(mesh, mesh.vtets[v])
    n = len(mesh.tets)
    new = C.best_collapse(mesh, v)
    assert new is not None
    mesh_ok(mesh, 1.0)
    assert not mesh.vtets[v]                       # nothing uses the node any more
    assert len(mesh.tets) < n
    assert min(tet_min_dihedral(*[mesh.pl[w] for w in mesh.tets[t]]) for t in new) > before


def test_collapse_refuses_when_nothing_improves():
    mesh, v = mesh_with_node((0.5, 0.5, 0.5))      # a node in the middle is already fine
    snap = snapshot(mesh)
    for w in C.neighbours(mesh, v):
        assert C.vertex_collapse(mesh, v, w, commit=False) is None
    assert C.best_collapse(mesh, v) is None
    assert snapshot(mesh) == snap


# --------------------------------------------------------------------------
# cavities
# --------------------------------------------------------------------------

def test_insert_in_cavity_lifts_a_node_pressed_against_a_face():
    mesh, v = mesh_with_node((0.5, 0.5, 0.5))
    mesh.move_point(v, (0.5, 0.5, 0.02))           # now every tet at v is a flat one
    cav = set(mesh.vtets[v])
    before = C.star_min(mesh, cav)
    assert before < 15.0
    got = C.insert_in_cavity(mesh, cav)
    assert got is not None
    new_ids, new_min = got
    assert new_min > before + 5.0
    mesh_ok(mesh, 1.0)
    assert min(tet_min_dihedral(*[mesh.pl[w] for w in mesh.tets[t]]) for t in new_ids) \
        == pytest.approx(new_min, abs=1e-9)


def test_insert_in_cavity_refuses_without_gain():
    mesh, v = mesh_with_node((0.5, 0.5, 0.5))
    snap = snapshot(mesh)
    assert C.insert_in_cavity(mesh, set(mesh.vtets[v]), old_min=89.0) is None
    assert snapshot(mesh) == snap


def test_star_cavity_grows_until_a_point_sees_all_faces():
    mesh, v = mesh_with_node((0.3, 0.4, 0.2))
    seed = next(iter(mesh.vtets[v]))
    cav = C.grow_cavity(mesh, seed, 1)
    got = C.star_cavity(mesh, cav)
    assert got is not None
    cav2, p = got
    boundary = C.cavity_boundary(mesh, cav2)
    assert all(orient_pts(*[mesh.pl[x] for x in f], tuple(p)) > 0 for f in boundary)


def test_remesh_cavity_keeps_boundary_and_volume():
    mesh, v = mesh_with_node((0.3, 0.4, 0.2))
    cav = C.grow_cavity(mesh, next(iter(mesh.vtets[v])), 2)
    for seeds in ((), (tuple(np.mean([mesh.pl[w] for w in mesh.tets[next(iter(cav))]], axis=0)),)):
        got = C.remesh_cavity(mesh, cav, seeds)
        if got is None:
            continue
        new, points = got
        coords = list(mesh.pl) + points
        assert sum(C._vol(coords, t) for t in new) \
            == pytest.approx(sum(mesh.info[t][5] for t in cav), rel=1e-9)
        assert all(C._vol(coords, t) > 0 for t in new)
    assert C.remesh_cavity(mesh, cav, ((9.0, 9.0, 9.0),)) is None      # a seed outside


def test_insert_apex_refuses_or_improves():
    mesh, v = mesh_with_node((0.5, 0.5, 0.5))
    mesh.move_point(v, (0.5, 0.5, 0.02))
    tid = min(mesh.vtets[v], key=lambda t: tet_min_dihedral(*[mesh.pl[w] for w in mesh.tets[t]]))
    before = tet_min_dihedral(*[mesh.pl[w] for w in mesh.tets[tid]])
    snap = snapshot(mesh)
    got = C.insert_apex(mesh, tid)
    if got is None:
        assert snapshot(mesh) == snap
    else:
        assert got[1] > before
        mesh_ok(mesh, 1.0)


# --------------------------------------------------------------------------
# seeds
# --------------------------------------------------------------------------

def test_bcc_lattice_has_the_nearest_neighbour_distance():
    pts = bcc_lattice(np.zeros(3), np.full(3, 3.0), 0.5)
    from scipy.spatial import cKDTree

    d = cKDTree(pts).query(pts, k=2)[0][:, 1]
    assert d.min() == pytest.approx(0.5, rel=1e-9)
    assert d.max() == pytest.approx(0.5, rel=1e-9)


def test_surface_distance_of_a_cube():
    from HBMToolbox.Tools.tetmesh._refine_seed import surface_distance

    hull = quad_cube()
    rng = np.random.default_rng(2)
    p = rng.uniform(-0.4, 1.4, size=(300, 3))
    # distance to the cube's surface: outside to the box, inside to the nearest face
    inside = ((p > 0) & (p < 1)).all(axis=1)
    out_d = np.linalg.norm(np.maximum(np.maximum(-p, p - 1.0), 0.0), axis=1)
    in_d = np.minimum(p, 1.0 - p).min(axis=1)
    want = np.where(inside, in_d, out_d)
    got = surface_distance(p, hull.points[hull.tri_index], 2.0)
    assert np.allclose(got, want, atol=1e-9)


def test_inside_body_on_a_cube():
    hull = quad_cube()
    rng = np.random.default_rng(1)
    p = rng.uniform(-0.5, 1.5, size=(500, 3))
    want = ((p > 0) & (p < 1)).all(axis=1)
    assert (inside_body(p, hull.points[hull.tri_index]) == want).all()


def test_seed_points_are_inside_and_spaced():
    hull = quad_cube()
    big = type(hull)(**{**hull.__dict__, "points": hull.points * 3.0})
    res = tetrahedralize(big)
    size = _Sizing(big.points, big.tri_index, 1.3, 0.05)
    seeds = seed_points(big.points, big.tri_index, size, res.points)
    assert len(seeds) > 5
    assert ((seeds > 0.3) & (seeds < 2.7)).all()
    from scipy.spatial import cKDTree

    allp = np.vstack([big.points, seeds])
    d = cKDTree(allp).query(allp, k=2)[0][:, 1]
    assert d.min() > 0.3
    # and the lattice does not touch the skin: a fraction of the size away from every hull node
    assert cKDTree(big.points).query(seeds)[0].min() > 0.3


def test_refine_with_seeds_is_valid():
    hull = quad_cube()
    big = type(hull)(**{**hull.__dict__, "points": hull.points * 3.0})
    res = refine(big, tetrahedralize(big), max_volume=0.5, tuning=Tuning(seed=True))
    assert res.stats["seeded"] > 0
    rep = verify_tets(big.tri_index, res.points, res.tets, max_volume=0.5, min_dihedral=10.0,
                      constrained=True, shell_ids=big.shell_ids,
                      boundary_coords=big.points[np.unique(big.tri_index)])
    for check in ("boundary", "connectivity", "geometry", "volume"):
        assert rep[check].passed, rep.text()
    assert res.ok
