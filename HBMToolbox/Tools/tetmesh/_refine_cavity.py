"""Moves that change the vertex set: collapse a node away, insert one where it helps most.

Edge removal, 2 -> 3 flips and smoothing (:mod:`._refine_improve`) keep the
nodes they are given. Some bad tets cannot be cured that way: a flat tet that
uses two neighbouring, nearly coplanar hull triangles (the tet's angle at the
hull edge *is* the hull's wedge, close to 180 deg, and the others are tiny),
or a wedge at a hull edge that every available node divides badly. The hull
edge cannot be split and the hull nodes cannot move, so the cure has to come
from the interior: take an interior node away, or put one in at the right
place. Both are here, in the form that keeps the "every move raises the local
minimum" discipline of the other moves:

* :func:`vertex_collapse` -- an interior node ``v`` is merged into a neighbour
  ``w`` (edge collapse): the tets that contain both vanish, in the others ``v``
  becomes ``w``. The hull is untouched because ``v`` is on no hull face; ``w``
  may be a hull node, which is how a sliver hanging between the hull and one
  interior node disappears. Accepted only if all the new tets are exactly
  positive, fill exactly the volume of the star they replace, and have a larger
  smallest dihedral angle than the tets they replace.
* :func:`insert_in_cavity` -- a *cavity* (a set of tets, grown from the bad
  one) is emptied and refilled from one new interior node to the faces of its
  boundary. Where the node goes is not decided by a circumsphere but by
  maximising the smallest dihedral angle of the new tets: candidate positions
  (centroids, midpoints of interior edges) are scored in one batch and then
  improved by a pattern search, with orientation checked on every candidate and
  exactly on the winner. No spacing or ratio guard is needed: a point that is
  too close to a neighbour makes thin tets, which the score punishes. The
  cavity boundary may contain hull triangles; they simply stay faces of the new
  tets, which is how a hull wedge gets divided by a node below it. Accepted only
  if the smallest angle among the new tets beats that among the old ones.
"""

from __future__ import annotations

import math

import numpy as np

from ._quality import dihedral_cosines, tet_min_dihedral
from ._recover_predicates import orient_pts
from ._refine_improve import maximin_ascent, positive_angles
from ._refine_mesh import INWARD, Mesh, key

#: Smallest gain in degrees for a move to count as an improvement.
MIN_GAIN = 0.02


# --------------------------------------------------------------------------
# vertex collapse
# --------------------------------------------------------------------------

def neighbours(mesh: Mesh, v: int) -> set:
    """The nodes that share a tet with ``v``."""
    out = set()
    for tid in mesh.vtets[v]:
        out.update(mesh.tets[tid])
    out.discard(v)
    return out


def vertex_collapse(mesh: Mesh, v: int, w: int, *, commit: bool = True,
                    old_min: float | None = None, max_volume: float | None = None):
    """Merge interior node ``v`` into its neighbour ``w`` if that raises the local minimum angle.

    The tets at ``v`` that also contain ``w`` are deleted; in the others ``v`` is
    replaced by ``w``. Returns the ids of the new tets, or ``None`` when the
    collapse is refused. The reasons to refuse: the star would have to be
    changed at a hull triangle (``v`` must be on none; the caller checks that it
    is not a hull node), a new tet is not exactly positive, the new tets do not
    fill the star's volume (the collapse would fold the surface), a face would
    belong to more than two tets, or the smallest angle among the new tets does
    not exceed that of the star, or (with ``max_volume``) a new tet is larger
    than that. With ``commit=False`` the mesh is not changed
    and the smallest angle of the new tets is returned instead of ids (``None``
    if refused), for choosing the best partner.
    """
    pl = mesh.pl
    tets = mesh.tets
    star = list(mesh.vtets[v])
    if old_min is None:
        old_min = star_min(mesh, star)
    new, new_min = [], math.inf
    for tid in star:
        t = tets[tid]
        if w in t:
            continue
        nt = tuple(w if x == v else x for x in t)
        ang = tet_min_dihedral(*[pl[x] for x in nt])
        if ang <= old_min + MIN_GAIN:
            return None
        new_min = min(new_min, ang)
        new.append(nt)
    if not new:
        return None
    for nt in new:
        if orient_pts(*[pl[x] for x in nt]) <= 0:
            return None
    if max_volume is not None and any(_vol(pl, nt) > max_volume for nt in new):
        return None
    vol_old = sum(mesh.info[t][5] for t in star)
    vol_new = sum(abs(_vol(pl, nt)) for nt in new)
    if abs(vol_new - vol_old) > 1e-9 * abs(vol_old):
        return None
    if not commit:
        return new_min
    # a face the collapse creates must not already exist (a third tet would share it)
    gone = set(star)
    for nt in new:
        for i, j, k in INWARD:
            lst = mesh.faces.get(key(nt[i], nt[j], nt[k]), ())
            if sum(1 for t in lst if t not in gone) > 1:
                return None
    return mesh.replace(star, new)


def star_min(mesh: Mesh, star) -> float:
    """Smallest dihedral angle among the tets ``star``."""
    pl = mesh.pl
    return min(tet_min_dihedral(*[pl[x] for x in mesh.tets[t]]) for t in star)


def _vol(pl, t) -> float:
    a, b, c, d = (pl[x] for x in t)
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    wx, wy, wz = d[0] - a[0], d[1] - a[1], d[2] - a[2]
    return (ux * (vy * wz - vz * wy) + uy * (vz * wx - vx * wz) + uz * (vx * wy - vy * wx)) / 6.0


def best_collapse(mesh: Mesh, v: int, partners=None, max_volume: float | None = None):
    """Collapse ``v`` into the neighbour with the best smallest angle; new ids or ``None``."""
    best, best_w = -math.inf, None
    old_min = star_min(mesh, mesh.vtets[v])
    for w in (neighbours(mesh, v) if partners is None else partners):
        got = vertex_collapse(mesh, v, w, commit=False, old_min=old_min, max_volume=max_volume)
        if got is not None and got > best:
            best, best_w = got, w
    if best_w is None:
        return None
    return vertex_collapse(mesh, v, best_w, old_min=old_min, max_volume=max_volume)


# --------------------------------------------------------------------------
# insertion into a cavity
# --------------------------------------------------------------------------

def cavity_boundary(mesh: Mesh, cav, owners: list | None = None) -> list:
    """The faces that bound the tets ``cav``, wound inward (the cavity's side is positive).

    ``owners``, if given, receives the cavity tet each face belongs to.
    """
    inside = set(cav)
    out = []
    for tid in cav:
        t = mesh.tets[tid]
        for i, j, k in INWARD:
            other = mesh.across(tid, key(t[i], t[j], t[k]))
            if other is None or other not in inside:
                out.append((t[i], t[j], t[k]))
                if owners is not None:
                    owners.append(tid)
    return out


def kernel_point(mesh: Mesh, boundary):
    """The point that sees the faces of ``boundary`` from inside with the largest margin.

    A linear programme (the Chebyshev centre of the intersection of the faces'
    inner half-spaces): maximise ``s`` such that every face's plane is passed by
    at least ``s`` towards the cavity. Returns ``(point, margins)``, the margin
    of each face at that point (all positive when the cavity is star-shaped
    with respect to it; the point is then in the kernel). Even with an empty
    kernel the answer is the least bad point, which is what the cavity is
    grown against.
    """
    from scipy.optimize import linprog

    pl = mesh.pl
    f = np.array([[pl[v] for v in face] for face in boundary])
    n = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
    length = np.linalg.norm(n, axis=1)
    length[length == 0.0] = 1.0
    n /= length[:, None]
    d = np.einsum("ij,ij->i", n, f[:, 0])
    scale = float(np.ptp(f.reshape(-1, 3), axis=0).max()) or 1.0
    # variables (x, y, z, s): maximise s with  n . x - s >= d
    a_ub = np.hstack([-n, np.ones((len(n), 1))])
    res = linprog(c=[0.0, 0.0, 0.0, -1.0], A_ub=a_ub, b_ub=-d,
                  bounds=[(None, None)] * 3 + [(-scale, scale)], method="highs")
    if res.status != 0:
        return None, None
    p = res.x[:3]
    return p, n @ p - d


def star_cavity(mesh: Mesh, cav, cap: int = 40):
    """Grow ``cav`` until a node exists that sees every boundary face; ``(cav, p)`` or ``None``.

    Where the best point misses a face, the tet behind that face joins the
    cavity (the face disappears from the boundary, the neighbour's other faces
    take its place), at most ``cap`` tets in all. A face that belongs to the
    hull cannot be passed: then there is no cavity.
    """
    cav = set(cav)
    for _ in range(10):
        owners: list = []
        boundary = cavity_boundary(mesh, cav, owners)
        p, margin = kernel_point(mesh, boundary)
        if p is None:
            return None
        tol = 1e-9 * (float(np.abs(p).max()) + 1.0)
        miss = np.flatnonzero(margin <= tol)
        if not len(miss):
            return cav, p
        add = set()
        for m in miss:
            f = boundary[m]
            other = mesh.across(owners[m], key(*f))
            if other is None:
                return None
            add.add(other)
        cav |= add
        if len(cav) > cap:
            return None
    return None


def grow_cavity(mesh: Mesh, seed: int, level: int, cap: int = 24):
    """Tets around ``seed``: level 1 adds the face neighbours, level 2 theirs, and so on."""
    cav = {seed}
    for _ in range(level):
        add = set()
        for tid in cav:
            t = mesh.tets[tid]
            for i, j, k in INWARD:
                other = mesh.across(tid, key(t[i], t[j], t[k]))
                if other is not None and other not in cav:
                    add.add(other)
        cav |= add
        if len(cav) > cap:
            break
    return cav


def score_points(faces: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """Smallest dihedral angle of the tets ``face + point`` for each candidate point.

    ``faces`` is ``(m, 3, 3)``, ``cand`` ``(c, 3)``. -1 for a point from which
    some face is not seen from its inner side (a tet would be flat or
    inverted). The test here is in floating point with a small margin; the
    chosen point is checked exactly by the caller.
    """
    c, m = len(cand), len(faces)
    p = np.empty((c, m, 4, 3))
    p[:, :, :3] = faces
    p[:, :, 3] = cand[:, None, :]
    flat = p.reshape(-1, 4, 3)
    a, b, d = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0], flat[:, 3] - flat[:, 0]
    det = (d[:, 0] * (a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1])
           + d[:, 1] * (a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2])
           + d[:, 2] * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))
    scale = np.abs(flat).max() + 1e-300
    ang = np.degrees(np.arccos(dihedral_cosines(flat).max(axis=1)))
    ang = np.where(det > 1e-12 * scale ** 3, ang, -1.0)
    return ang.reshape(c, m).min(axis=1)


def optimise_point(mesh: Mesh, boundary, cav, *, start=None):
    """Where a new node raises the smallest angle of the tets on ``boundary`` the most.

    Starts from the best of a few candidates (the centroids of the cavity's
    nodes and tets, midpoints of its edges, centroids of its boundary faces and
    ``start``, normally the kernel's centre) scored in one batch, and climbs
    from the best two by :func:`~._refine_improve.maximin_ascent`. Returns
    ``(position, angle)`` of the best point found, ``(None, -1)`` if no
    candidate sees every boundary face.
    """
    pl = mesh.pl
    faces = np.array([[pl[v] for v in f] for f in boundary])
    nodes = sorted({v for f in boundary for v in f})
    pts = np.array([pl[v] for v in nodes])
    cands = [pts.mean(axis=0), faces.mean(axis=1).mean(axis=0)]
    cands += [np.mean([pl[x] for x in mesh.tets[t]], axis=0) for t in cav]
    pairs = {(a, b) for t in cav for a in mesh.tets[t] for b in mesh.tets[t] if a < b}
    for a, b in pairs:
        cands.append((np.array(pl[a]) + np.array(pl[b])) / 2.0)
    cands += list(faces.mean(axis=1))
    if start is not None:
        cands.append(np.asarray(start, dtype=float))
    cands = np.array(cands)
    score = score_points(faces, cands)
    if score.max() < 0.0:
        return None, -1.0
    scale = float(np.mean(np.linalg.norm(faces[:, 1] - faces[:, 0], axis=1)))
    m = len(faces)

    def angles(trial):
        p = np.empty((len(trial), m, 4, 3))
        p[:, :, :3] = faces
        p[:, :, 3] = trial[:, None, :]
        return positive_angles(p.reshape(-1, 4, 3)).reshape(len(trial), -1)

    def exact(p):
        q = (float(p[0]), float(p[1]), float(p[2]))
        return all(orient_pts(pl[f[0]], pl[f[1]], pl[f[2]], q) > 0 for f in boundary)

    best_pos, best = None, -1.0
    for k in np.argsort(-score)[:2]:
        if score[k] < 0.0:
            break
        pos, val = maximin_ascent(angles, cands[k], scale, float(score[k]), exact)
        if pos is None:
            pos, val = cands[k], float(score[k])
        if val > best:
            best_pos, best = pos, val
    return best_pos, best


def insert_in_cavity(mesh: Mesh, cav, old_min: float | None = None):
    """Refill the cavity ``cav`` around a new node placed to maximise the smallest angle.

    The cavity is first grown until it is star-shaped (:func:`star_cavity`),
    the node's position is then searched among the points that see every
    boundary face (:func:`optimise_point`). Returns ``(new_ids, new_min)`` or
    ``None``. Refused unless every new tet is exactly positive and the
    smallest angle among them exceeds that of the tets of the (grown) cavity
    by more than :data:`MIN_GAIN`.
    """
    pl = mesh.pl
    got = star_cavity(mesh, cav)
    if got is None:
        return None
    cav, start = got
    if old_min is None:
        old_min = star_min(mesh, cav)
    boundary = cavity_boundary(mesh, cav)
    pos, best = optimise_point(mesh, boundary, cav, start=start)
    if pos is None or best <= old_min + MIN_GAIN:
        return None
    p = (float(pos[0]), float(pos[1]), float(pos[2]))
    if any(orient_pts(pl[f[0]], pl[f[1]], pl[f[2]], p) <= 0 for f in boundary):
        return None
    idx = len(pl)
    new = [(f[0], f[1], f[2], idx) for f in boundary]
    mesh.add_point(p)
    # the exact float angles, not the batch's, decide
    new_min = min(tet_min_dihedral(*[pl[x] for x in t]) for t in new)
    if new_min <= old_min + MIN_GAIN:
        mesh.drop_last_point()
        return None
    return mesh.replace(list(cav), new), new_min


def insert_apex(mesh: Mesh, tid: int, old_min: float | None = None):
    """Insert a node at the ideal apex over a face of tet ``tid``, if that raises the angle.

    A flat tet (a sliver made of four nearly coplanar nodes, typically two
    neighbouring nearly flat hull triangles) cannot be cured inside its own
    cavity: the volume it occupies has no room for a node. What cures it is a
    node *below* the flat layer, at the height a regular tet would have over
    the face, so that the layer is cut into tets that stand on its faces. For
    each face of the tet, on both sides, and at three heights (0.8, 0.5 and
    0.3 of the mean edge of the face) such a candidate is turned into the
    Delaunay-style cavity (:meth:`Mesh.cavity`: it takes in every flat tet
    whose circumsphere holds the node, which is just what is wanted, and stays
    star-shaped), scored by the smallest angle of the tets it would make, and
    the best is polished by :func:`optimise_point`'s ascent with the cavity
    held fixed. Returns ``(new_ids, new_min)`` or ``None``; refused unless the
    smallest new angle beats that of the tets in the cavity by
    :data:`MIN_GAIN`.
    """
    pl = mesh.pl
    t = mesh.tets[tid]
    best = None
    for i, j, k in INWARD:
        a, b, c = np.array(pl[t[i]]), np.array(pl[t[j]]), np.array(pl[t[k]])
        n = np.cross(b - a, c - a)
        norm = float(np.linalg.norm(n))
        if norm == 0.0:
            continue
        n /= norm
        edge = (np.linalg.norm(b - a) + np.linalg.norm(c - b) + np.linalg.norm(a - c)) / 3.0
        centre = (a + b + c) / 3.0
        for side in (1.0, -1.0):
            for f in (0.8, 0.5, 0.3):
                p = centre + side * n * (f * math.sqrt(2.0 / 3.0) * edge)
                p = (float(p[0]), float(p[1]), float(p[2]))
                got = mesh.cavity(p, tid)
                if got is None:
                    continue
                cav, boundary = got
                faces = np.array([[pl[v] for v in fc] for fc in boundary])
                score = float(score_points(faces, np.array([p]))[0])
                if best is None or score > best[0]:
                    best = (score, p, cav, boundary)
    if best is None or best[0] < 0.0:
        return None
    score, p, cav, boundary = best
    if old_min is None:
        old_min = star_min(mesh, cav)
    if score <= old_min + MIN_GAIN:
        # the ascent may still lift it above the cavity's old minimum
        faces = np.array([[pl[v] for v in fc] for fc in boundary])
        scale = float(np.mean(np.linalg.norm(faces[:, 1] - faces[:, 0], axis=1)))
        m = len(faces)

        def angles(trial):
            q = np.empty((len(trial), m, 4, 3))
            q[:, :, :3] = faces
            q[:, :, 3] = trial[:, None, :]
            return positive_angles(q.reshape(-1, 4, 3)).reshape(len(trial), -1)

        def exact(x):
            y = (float(x[0]), float(x[1]), float(x[2]))
            return all(orient_pts(pl[f[0]], pl[f[1]], pl[f[2]], y) > 0 for f in boundary)

        pos, val = maximin_ascent(angles, np.array(p), scale, score, exact)
        if pos is None or val <= old_min + MIN_GAIN:
            return None
        p = (float(pos[0]), float(pos[1]), float(pos[2]))
    idx = len(pl)
    new = [(f[0], f[1], f[2], idx) for f in boundary]
    mesh.add_point(p)
    new_min = min(tet_min_dihedral(*[pl[x] for x in t]) for t in new)
    if new_min <= old_min + MIN_GAIN or any(orient_pts(*[pl[x] for x in t]) <= 0 for t in new):
        mesh.drop_last_point()
        return None
    return mesh.replace(list(cav), new), new_min


# --------------------------------------------------------------------------
# re-triangulating a cavity by its Delaunay mesh
# --------------------------------------------------------------------------

def remesh_cavity(mesh: Mesh, cav, seeds=(), recover: bool = False):
    """Re-triangulate the tets ``cav`` as the Delaunay mesh of their nodes and ``seeds``.

    The cavity's surface is a closed polyhedron. The Delaunay tetrahedralization
    (scipy / Qhull) of its nodes together with the seeds -- interior points that
    may be used -- is taken; if every triangle of the surface is a face of it
    the tets inside the surface (found by walking from the surface inwards, never
    across a surface triangle) are a new filling of the cavity with the same
    boundary. Used on a few tets around a bad one this finds triangulations
    that no single flip or edge removal reaches (it is, in effect, every flip
    at once), and with a seed also those that need one more node. Returns
    ``(tets, points)``: the new tets as tuples of mesh node ids (new nodes
    numbered from ``len(mesh.pl)``, only the seeds that are used) and their
    coordinates, or ``None`` when the Delaunay mesh does not contain the
    whole surface, has a flat tet, or does not fill the cavity's volume.
    With ``recover`` a surface triangle that the Delaunay mesh lacks is not the
    end: the mesher's own recovery (:func:`~.recover.tetrahedralize`, no node of
    its own allowed) then fills the cavity, which costs a hundred times more
    and is only worth it for the last resort.
    """
    from scipy.spatial import Delaunay, QhullError

    pl = mesh.pl
    boundary = cavity_boundary(mesh, cav)
    nodes = sorted({v for f in boundary for v in f})
    coords = [pl[v] for v in nodes] + [tuple(float(x) for x in s) for s in seeds]
    try:
        simp = Delaunay(np.array(coords)).simplices.tolist()
    except (QhullError, ValueError):
        return None
    tets = []
    for s in simp:
        sign = orient_pts(*[coords[i] for i in s])
        if sign == 0:
            return None
        tets.append(tuple(s) if sign > 0 else (s[0], s[1], s[3], s[2]))
    faces: dict = {}
    for n, t in enumerate(tets):
        for i, j, k in INWARD:
            faces.setdefault(key(t[i], t[j], t[k]), []).append(n)
    local = {v: i for i, v in enumerate(nodes)}
    wall = {key(local[f[0]], local[f[1]], local[f[2]]) for f in boundary}
    if not wall <= faces.keys():
        return _remesh_recovered(mesh, cav, nodes, coords, boundary, local) if recover else None
    # the tets on the cavity's side of each surface triangle, then everything
    # reachable from them without crossing the surface
    todo = []
    for f in boundary:
        a, b, c = (local[v] for v in f)
        for n in faces[key(a, b, c)]:
            w = next(i for i in tets[n] if i not in (a, b, c))
            if orient_pts(coords[a], coords[b], coords[c], coords[w]) > 0:
                todo.append(n)
    inside = set(todo)
    while todo:
        n = todo.pop()
        t = tets[n]
        for i, j, k in INWARD:
            kk = key(t[i], t[j], t[k])
            if kk in wall:
                continue
            for m in faces[kk]:
                if m not in inside:
                    inside.add(m)
                    todo.append(m)
    chosen = [tets[n] for n in sorted(inside)]
    vol = sum(_vol(coords, t) for t in chosen)
    if abs(vol - sum(mesh.info[t][5] for t in cav)) > 1e-9 * abs(vol) or len(chosen) < 1:
        return None
    used = sorted({i for t in chosen for i in t if i >= len(nodes)})
    glob = {i: nodes[i] for i in range(len(nodes))}
    glob.update({i: len(pl) + k for k, i in enumerate(used)})
    return ([tuple(glob[i] for i in t) for t in chosen],
            [tuple(coords[i]) for i in used])


def _remesh_recovered(mesh: Mesh, cav, nodes, coords, boundary, local):
    """:func:`remesh_cavity` by the recovery of :mod:`.recover` (seeds are in ``coords``)."""
    from types import SimpleNamespace

    from .recover import RecoveryError, tetrahedralize

    tri = np.array([[local[f[0]], local[f[2]], local[f[1]]] for f in boundary], dtype=np.int64)
    hull = SimpleNamespace(points=np.array(coords), tri_index=tri,
                           shell_ids=np.zeros(len(tri), dtype=np.int64))
    try:
        res = tetrahedralize(hull, max_steiner=0)
    except (RecoveryError, ValueError, FloatingPointError):
        return None
    base = len(mesh.pl)
    used = sorted({int(i) for t in res.tets for i in t if i >= len(nodes)})
    glob = {i: nodes[i] for i in range(len(nodes))}
    glob.update({i: base + k for k, i in enumerate(used)})
    return ([tuple(glob[int(i)] for i in t) for t in res.tets.tolist()],
            [tuple(coords[i]) for i in used])


def insert_remeshed(mesh: Mesh, cav, seeds=(), old_min: float | None = None,
                    recover: bool = False):
    """Apply :func:`remesh_cavity` if the smallest angle of the new tets beats that of ``cav``.

    Returns ``(new_ids, new_min)`` or ``None``. The new tets are checked for
    positive volume and for the volume of the cavity before anything changes.
    """
    got = remesh_cavity(mesh, cav, seeds, recover)
    if got is None:
        return None
    new, new_points = got
    pl = mesh.pl
    if old_min is None:
        old_min = star_min(mesh, cav)
    coords = list(pl) + new_points
    new_min = min(tet_min_dihedral(*[coords[x] for x in t]) for t in new)
    if new_min <= old_min + MIN_GAIN:
        return None
    vol_old = sum(mesh.info[t][5] for t in cav)
    vol_new = sum(_vol(coords, t) for t in new)
    if abs(vol_new - vol_old) > 1e-9 * abs(vol_old) or any(_vol(coords, t) <= 0.0 for t in new):
        return None
    for p in new_points:
        mesh.add_point(p)
    return mesh.replace(list(cav), new), new_min
