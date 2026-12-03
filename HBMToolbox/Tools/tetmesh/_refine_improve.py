"""Local improvement of a tet mesh: edge removal, face flips, vertex smoothing.

Refining by points gives tets of acceptable size but not a bounded smallest
dihedral angle: *slivers* (four nearly coplanar nodes on a nearly common
circle) have angles near zero. They are removed without adding points, by
local moves that keep the hull faces (a move only ever replaces interior faces
and moves interior nodes):

* **edge removal** -- the ``n`` tets around an interior edge are replaced by the
  ``2 (n - 2)`` tets of the best triangulation of the polygon formed by the
  edge's neighbours (3 -> 2 and 4 -> 4 flips are its small cases); the best is
  found by dynamic programming over the polygon (Klincsek) with the smallest
  dihedral angle as the figure of merit;
* **face flip** -- two tets sharing a face become three around the edge between
  their apexes (the 2 -> 3 flip), which can turn a flat pair into a good one;
* **smoothing** -- an interior node is moved to raise the smallest dihedral
  angle of the tets around it: first a few candidate positions (the mean of
  the ideal apex positions over its star, the mean of its neighbours, steps
  along the worst tet's face normal), then, where those fail,
  :func:`maximin_ascent`, a max-min optimisation that follows the gradients of
  the nearly smallest angles by linear programming. Where no move helps, a
  memo keyed to :attr:`~._refine_mesh.Mesh.touch` stops the search from being
  repeated until something around the node has changed.

Every move is accepted only if the smallest dihedral angle among the tets it
touches rises by at least :data:`MIN_GAIN` and every new tet is exactly
positive; therefore the sorted list of angles of the whole mesh improves
lexicographically with each move and the process terminates. The moves that
change the vertex set (collapse, insertion) are in :mod:`._refine_cavity`.
"""

from __future__ import annotations

import math

import numpy as np

from ._quality import dihedral_cosines, min_dihedrals, tet_min_dihedral
from ._recover_predicates import orient_pts
from ._refine_mesh import EDGES, INWARD, Mesh, key

#: Largest ring an edge removal considers (the dynamic programme is cubic).
MAX_RING = 8

#: Smallest gain in degrees for a move to count as an improvement.
MIN_GAIN = 0.02


def tet_angles(mesh: Mesh, tids) -> np.ndarray:
    """Smallest dihedral angle of each tet in ``tids`` (scalar code: the sets are small)."""
    pl = mesh.pl
    tets = mesh.tets
    return np.array([tet_min_dihedral(*[pl[w] for w in tets[t]]) for t in tids])


# --------------------------------------------------------------------------
# edge removal
# --------------------------------------------------------------------------

def edge_ring(mesh: Mesh, u: int, v: int, max_ring: int = MAX_RING):
    """The tets around edge ``u v`` and their outer nodes in rotation order.

    ``None`` if the edge is on the hull (the ring is open: some face around it
    belongs to one tet) or the ring is longer than ``max_ring`` (default :data:`MAX_RING`). The ring
    nodes ``r_0 .. r_{n-1}`` are such that ``(u, v, r_i, r_{i+1})`` are the
    tets, all positively oriented.
    """
    tids = mesh.vtets[u] & mesh.vtets[v]
    n = len(tids)
    if n < 3 or n > max_ring:
        return None
    nxt = {}
    for tid in tids:
        t = mesh.tets[tid]
        x, y = (w for w in t if w != u and w != v)
        idx = [t.index(w) for w in (u, v, x, y)]
        if sum(1 for i in range(4) for j in range(i + 1, 4) if idx[i] > idx[j]) % 2:
            x, y = y, x
        if x in nxt:
            return None
        nxt[x] = y
    start = next(iter(nxt))
    ring = [start]
    cur = nxt[start]
    while cur != start:
        if cur not in nxt or len(ring) > n:
            return None
        ring.append(cur)
        cur = nxt[cur]
    if len(ring) != n:
        return None
    if any(mesh.is_hull_face(key(u, v, x)) for x in ring):
        return None
    return tids, ring


def edge_removal(mesh: Mesh, u: int, v: int):
    """Replace the tets around edge ``u v`` by their best re-triangulation.

    Returns the ids of the new tets, or ``None`` if the edge cannot be removed
    or no re-triangulation has a larger smallest dihedral angle than the tets
    it replaces.
    """
    got = edge_ring(mesh, u, v)
    if got is None:
        return None
    tids, ring = got
    n = len(ring)
    pl = mesh.pl
    old = float(tet_angles(mesh, list(tids)).min())
    cands: dict = {}
    pairs = []
    for i in range(n):
        for k in range(i + 1, n):
            for j in range(k + 1, n):
                a, b, c = ring[i], ring[k], ring[j]
                sa = orient_pts(pl[a], pl[b], pl[c], pl[u])
                sb = orient_pts(pl[a], pl[b], pl[c], pl[v])
                if sa * sb >= 0:
                    continue
                # the edge must pierce the triangle itself, not only its plane
                ring_sides = {orient_pts(pl[u], pl[v], pl[x], pl[y])
                              for x, y in ((a, b), (b, c), (c, a))}
                if len(ring_sides) != 1 or 0 in ring_sides:
                    continue
                cands[(i, k, j)] = ((a, b, c, u) if sa > 0 else (a, c, b, u),
                                    (a, b, c, v) if sb > 0 else (a, c, b, v))
                pairs.append((i, k, j))
    if not cands:
        return None
    coords = np.array([[pl[w] for w in t] for tr in pairs for t in cands[tr]]).reshape(-1, 4, 3)
    ang = min_dihedrals(coords).reshape(-1, 2).min(axis=1)
    quality = dict(zip(pairs, ang.tolist(), strict=True))
    best: dict = {}
    for i in range(n - 1):
        best[(i, i + 1)] = (math.inf, -1)
    for length in range(2, n):
        for i in range(n - length):
            j = i + length
            top = (-math.inf, -1)
            for k in range(i + 1, j):
                q = quality.get((i, k, j))
                if q is None:
                    continue
                q = min(q, best[(i, k)][0], best[(k, j)][0])
                if q > top[0]:
                    top = (q, k)
            best[(i, j)] = top
    q_new = best[(0, n - 1)][0]
    if not q_new > old + MIN_GAIN:
        return None
    new, todo = [], [(0, n - 1)]
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        k = best[(i, j)][1]
        new.extend(cands[(i, k, j)])
        todo += [(i, k), (k, j)]
    return mesh.replace(tids, new)


# --------------------------------------------------------------------------
# face flip 2 -> 3
# --------------------------------------------------------------------------

def face_flip(mesh: Mesh, tid: int, kk: tuple):
    """Flip face ``kk`` of ``tid``: the two tets at it become three around the line of their apexes.

    Valid only when that line crosses the face (all three new tets exactly
    positive); accepted only if the smallest angle of the three exceeds that of
    the two. Returns the new ids or ``None``.
    """
    other = mesh.across(tid, kk)
    if other is None:
        return None
    pl = mesh.pl
    d = next(w for w in mesh.tets[tid] if w not in kk)
    e = next(w for w in mesh.tets[other] if w not in kk)
    a, b, c = kk
    new = []
    signs = set()
    for x, y in ((a, b), (b, c), (c, a)):
        s = orient_pts(pl[x], pl[y], pl[d], pl[e])
        signs.add(s)
        new.append((x, y, d, e) if s > 0 else (x, y, e, d))
    if len(signs) != 1 or 0 in signs:       # the line d e must pass through the face
        return None
    old = float(tet_angles(mesh, [tid, other]).min())
    coords = np.array([[pl[w] for w in t] for t in new]).reshape(-1, 4, 3)
    if not float(min_dihedrals(coords).min()) > old + MIN_GAIN:
        return None
    return mesh.replace([tid, other], new)


# --------------------------------------------------------------------------
# smoothing
# --------------------------------------------------------------------------

def smooth_vertex(mesh: Mesh, v: int, rounds: int = 3, memo: dict | None = None) -> bool:
    """Move interior node ``v`` to raise the smallest angle of the tets around it.

    Candidates: steps towards the mean of the ideal apex positions (the point
    that would make each star tet regular over its opposite face), towards the
    mean of the neighbours, towards the ideal apex of the worst tet alone, and
    short steps along that tet's opposite-face normal. The best candidate whose
    tets all stay positive (checked exactly) is taken if it is better than the
    present position; ``rounds`` repeats the attempt from the new position.
    ``memo`` (a dict the caller keeps) remembers the vertices where the search
    found nothing, keyed to :attr:`Mesh.touch`, so that the same futile search
    is not repeated while the neighbourhood is unchanged.
    """
    moved = False
    pl = mesh.pl
    if memo is not None and memo.get(v) == mesh.touch[v]:
        return False
    for _ in range(rounds):
        star = list(mesh.vtets[v])
        base = np.array([[pl[w] for w in mesh.tets[t]] for t in star]).reshape(-1, 4, 3)
        slot = np.array([mesh.tets[t].index(v) for t in star])
        rows = np.arange(len(star))
        cur = np.array(pl[v])
        now = min_dihedrals(base)
        worst = int(np.argmin(now))
        opp = np.array([[base[r, m] for m in range(4) if m != slot[r]] for r in rows])  # (k,3,3)
        g = opp.mean(axis=1)
        nrm = np.cross(opp[:, 1] - opp[:, 0], opp[:, 2] - opp[:, 0])
        nl = np.linalg.norm(nrm, axis=1)
        nl[nl == 0.0] = 1.0
        nrm /= nl[:, None]
        side = np.einsum("ij,ij->i", nrm, cur - g)
        nrm *= np.where(side < 0, -1.0, 1.0)[:, None]
        edge = (np.linalg.norm(opp[:, 1] - opp[:, 0], axis=1)
                + np.linalg.norm(opp[:, 2] - opp[:, 1], axis=1)
                + np.linalg.norm(opp[:, 0] - opp[:, 2], axis=1)) / 3.0
        ideal = g + nrm * (math.sqrt(2.0 / 3.0) * edge)[:, None]
        mean_ideal = ideal.mean(axis=0)
        link = opp.reshape(-1, 3).mean(axis=0)
        cand = []
        for f in (1.0, 0.5, 0.25):
            cand.append(cur + f * (mean_ideal - cur))
            cand.append(cur + f * (ideal[worst] - cur))
        for f in (1.0, 0.5):
            cand.append(cur + f * (link - cur))
        for f in (0.3, 0.1, 0.03):
            cand.append(cur + nrm[worst] * (f * edge[worst]))
        cand = np.array(cand)
        score = _star_scores(base, rows, slot, cand)
        best_pos, best = None, float(now[worst])
        for ci in np.argsort(-score):
            if score[ci] <= best + MIN_GAIN:
                break
            p = tuple(float(x) for x in cand[ci])
            if _star_positive(mesh, star, v, p):
                best_pos, best = p, float(score[ci])
                break
        if best_pos is None:
            best_pos, best = _gradient_search(mesh, star, v, base, rows, slot, cur,
                                             float(edge.mean()), float(now[worst]))
        if best_pos is None:
            if memo is not None:
                memo[v] = mesh.touch[v]
            break
        mesh.move_point(v, best_pos)
        moved = True
    return moved


def _star_scores(base, rows, slot, cand) -> np.ndarray:
    """Smallest angle of the star for each candidate position (-1 if a tet inverts)."""
    stack = np.repeat(base[None], len(cand), axis=0)               # (c,k,4,3)
    stack[:, rows, slot] = cand[:, None, :]
    flat = stack.reshape(-1, 4, 3)
    a, b, c = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0], flat[:, 3] - flat[:, 0]
    det = np.einsum("ij,ij->i", c, np.cross(a, b)).reshape(len(cand), -1)
    score = min_dihedrals(flat).reshape(len(cand), -1)
    return np.where(det > 0, score, -1.0).min(axis=1)


def _star_positive(mesh: Mesh, star, v: int, p) -> bool:
    """Exact check that every tet of the star stays positive with ``v`` at ``p``."""
    pl = mesh.pl
    return all(orient_pts(*[p if w == v else pl[w] for w in mesh.tets[t]]) > 0 for t in star)


def positive_angles(flat: np.ndarray) -> np.ndarray:
    """``(n, 6)`` dihedral angles of tets ``flat``; -1 throughout for a tet that is not positive."""
    a, b, c = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0], flat[:, 3] - flat[:, 0]
    det = (c[:, 0] * (a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1])
           + c[:, 1] * (a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2])
           + c[:, 2] * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))
    ang = np.degrees(np.arccos(dihedral_cosines(flat)))
    return np.where((det > 0)[:, None], ang, -1.0)


def _star_angles(base, rows, slot, cand) -> np.ndarray:
    """All dihedral angles of the star for each candidate position, ``(c, 6 k)``."""
    stack = np.repeat(base[None], len(cand), axis=0)               # (c,k,4,3)
    stack[:, rows, slot] = cand[:, None, :]
    return positive_angles(stack.reshape(-1, 4, 3)).reshape(len(cand), -1)


def maximin_ascent(angles_fn, start, scale: float, floor: float, exact_ok, iters: int = 6):
    """Move a point to raise the smallest of a family of angles (max-min optimisation).

    ``angles_fn(positions)`` gives the angles ``(c, K)`` that depend on the
    point for ``c`` trial positions (negative where a tet is not valid),
    ``exact_ok(position)`` the exact validity test of a final position.

    The smallest of several angles is not smooth, and at its maximum several
    angles are equal with none to be raised without lowering another, so
    random search is slow and unreliable and this is the usual remedy: at the
    present position the angles within a few degrees of the smallest are
    the *active* ones; their gradients by central differences (one batch of
    seven positions) go into a small linear programme that finds the direction,
    within a trust box, that raises the smallest of them the most to first
    order. A line search along it (all step lengths in one batch) takes the
    best valid point; when no step helps the trust box shrinks. Returns
    ``(position, angle)`` of the best valid position beating ``floor`` by
    :data:`MIN_GAIN`, or ``(None, floor)``.
    """
    from scipy.optimize import linprog

    pos = np.asarray(start, dtype=float)
    best, found = floor, None
    h = 1e-6 * scale
    radius = 0.4 * scale
    eye = np.eye(3) * h
    fractions = np.array([1.0, 0.6, 0.35, 0.2, 0.1, 0.04])[:, None]
    for _ in range(iters):
        probe = np.concatenate([[pos], pos + eye, pos - eye])
        ang = angles_fn(probe)
        a0 = ang[0]
        if a0.min() < 0.0:
            break
        grad = ((ang[1:4] - ang[4:7]) / (2.0 * h)).T                   # (K, 3), deg per length
        act = np.flatnonzero(a0 <= a0.min() + 4.0)
        # maximise t:  a_i + g_i . d >= t  for the active angles, |d_j| <= radius
        a_ub = np.hstack([-grad[act], np.ones((len(act), 1))])
        res = linprog(c=[0.0, 0.0, 0.0, -1.0], A_ub=a_ub, b_ub=a0[act],
                      bounds=[(-radius, radius)] * 3 + [(None, None)], method="highs")
        if res.status != 0:
            break
        d = res.x[:3]
        if not np.linalg.norm(d) > 0.0:
            break
        trial = pos + fractions * d
        score = angles_fn(trial).min(axis=1)
        moved = False
        for k in np.argsort(-score)[:3]:
            if score[k] <= best + MIN_GAIN:
                break
            if exact_ok(trial[k]):
                pos, best, found, moved = trial[k], float(score[k]), trial[k], True
                break
        if not moved:
            if radius < 0.05 * scale:
                break
            radius *= 0.3
    return (found, best) if found is not None else (None, floor)


def _gradient_search(mesh, star, v, base, rows, slot, cur, scale, floor):
    """Raise the smallest angle of the star of node ``v`` by :func:`maximin_ascent`."""
    def ok(p):
        return _star_positive(mesh, star, v, tuple(float(x) for x in p))

    pos, best = maximin_ascent(lambda c: _star_angles(base, rows, slot, c), cur, scale, floor, ok)
    if pos is None:
        return None, floor
    return tuple(float(x) for x in pos), best


def tet_edges(t: tuple):
    """The six edges of tet ``t`` as sorted node pairs."""
    return [(min(t[i], t[j]), max(t[i], t[j])) for i, j in EDGES]


def tet_faces(t: tuple):
    """The four face keys of tet ``t``."""
    return [key(t[i], t[j], t[k]) for i, j, k in INWARD]
