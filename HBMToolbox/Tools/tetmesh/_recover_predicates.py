"""Exact geometric predicates for the boundary recovery of the tet mesher.

Recovering a hull face means deciding, again and again, whether a candidate
tetrahedron or triangle collides with others. A wrong answer in a nearly
degenerate arrangement (a face lying in the plane of another, a vertex on a
face) silently builds an overlapping mesh, so every decision here is exact:
the determinant is first evaluated in floating point with a rigorous error
bound, and only when its sign is not certain it is repeated in
:class:`~fractions.Fraction` from the stored values -- the coordinates are the
ones the deck holds, hence the arithmetic is on the very numbers the solver
will see. Coplanar arrangements, which the regular grids of shell hulls
produce all the time, are decided in two dimensions after dropping the
coordinate in which the triangle's normal is strongest.

The central predicate is :func:`improper`: two triangles of a *conforming*
tetrahedral mesh may meet only in the vertices (or the edge) they share, in
exactly the convex hull of the shared vertices. Anything else -- crossing,
touching at a point that is not a common vertex, lying on top of each other --
is "improper". A tet is unfit to stay in the mesh when one of its faces is
improper with a hull triangle that has to become a face; a candidate tet is
unfit to be built when one of its faces is improper with the front of the
cavity it fills.

Points are plain tuples of floats and triangles tuples of point indices into a
list of those tuples (``pts``), so the functions work on a list that grows when
Steiner points are added.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import numpy as np

from .verify import _ORIENT_BOUND

_EPS = float(np.finfo(np.float64).eps)

#: Bound for a 2D determinant evaluated in floating point, relative to the sum
#: of the absolute values of its terms (Shewchuk's ``ccwerrboundA`` with margin).
_ORIENT2_BOUND = 4.0 * _EPS


def orient(pts, i: int, j: int, k: int, m: int) -> int:
    """Sign of ``((p_j - p_i) x (p_k - p_i)) . (p_m - p_i)``, exactly.

    Positive when ``p_m`` lies on the side of the triangle ``i, j, k`` its
    right-hand normal points to (the LS-DYNA tet convention: ``i, j, k, m`` is a
    valid tet). Zero for four coplanar points.
    """
    return orient_pts(pts[i], pts[j], pts[k], pts[m])


def orient_pts(a, b, c, d) -> int:
    """:func:`orient` on coordinate tuples."""
    ax, ay, az = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    bx, by, bz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    cx, cy, cz = d[0] - a[0], d[1] - a[1], d[2] - a[2]
    det = (cx * (ay * bz - az * by) + cy * (az * bx - ax * bz)
           + cz * (ax * by - ay * bx))
    perm = (abs(cx) * (abs(ay * bz) + abs(az * by))
            + abs(cy) * (abs(az * bx) + abs(ax * bz))
            + abs(cz) * (abs(ax * by) + abs(ay * bx)))
    if abs(det) > _ORIENT_BOUND * perm:
        return 1 if det > 0 else -1
    return _exact_orient(a, b, c, d)


def _ints(points):
    """The coordinates of ``points`` as integers over one common power of two.

    A float is a dyadic rational, so scaling every coordinate by the largest
    denominator turns the determinant into plain integer arithmetic -- exact
    like :class:`~fractions.Fraction` but an order of magnitude faster, which
    matters because the grids of a shell hull make exact decisions common.
    """
    pairs = [[x.as_integer_ratio() for x in p] for p in points]
    den = max(d for row in pairs for _, d in row)
    return [[n * (den // d) for n, d in row] for row in pairs]


@lru_cache(maxsize=1 << 18)
def _exact_orient(a, b, c, d) -> int:
    q = _ints((a, b, c, d))
    u = [q[1][m] - q[0][m] for m in range(3)]
    v = [q[2][m] - q[0][m] for m in range(3)]
    w = [q[3][m] - q[0][m] for m in range(3)]
    det = (w[0] * (u[1] * v[2] - u[2] * v[1]) + w[1] * (u[2] * v[0] - u[0] * v[2])
           + w[2] * (u[0] * v[1] - u[1] * v[0]))
    return (det > 0) - (det < 0)


def orient_many(arr: np.ndarray, i: int, j: int, k: int, idx: np.ndarray) -> np.ndarray:
    """:func:`orient` of the triangle ``i, j, k`` against every point of ``idx``.

    The same filter as the scalar version, evaluated for all points at once;
    the few points whose float sign is uncertain are decided exactly.
    """
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        return np.empty(0, dtype=np.int8)
    p0 = arr[i]
    u = arr[j] - p0
    v = arr[k] - p0
    w = arr[idx] - p0
    cr = np.cross(u, v)
    det = w @ cr
    perm = np.abs(w) @ (np.abs(u[[1, 2, 0]] * v[[2, 0, 1]]) + np.abs(u[[2, 0, 1]] * v[[1, 2, 0]]))
    sign = np.sign(det).astype(np.int8)
    for t in np.nonzero(np.abs(det) <= _ORIENT_BOUND * perm)[0]:
        sign[t] = _exact_orient(tuple(p0), tuple(arr[j]), tuple(arr[k]), tuple(arr[idx[t]]))
    return sign


# --------------------------------------------------------------------------
# two dimensions: coplanar arrangements
# --------------------------------------------------------------------------

def _axis(pts, tri) -> int:
    """The coordinate to drop so that triangle ``tri`` keeps its area (exactly).

    The normal's components are computed exactly, so a triangle that looks
    perpendicular to an axis in floating point is judged by its true normal.
    """
    a, b, c = (pts[m] for m in tri)
    q = [[Fraction(x) for x in p] for p in (a, b, c)]
    u = [q[1][m] - q[0][m] for m in range(3)]
    v = [q[2][m] - q[0][m] for m in range(3)]
    n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    return max(range(3), key=lambda m: abs(n[m]))


_UV = ((1, 2), (2, 0), (0, 1))


def _o2(a, b, c, ax: int) -> int:
    """Orientation of three points projected along axis ``ax`` (exact)."""
    s, t = _UV[ax]
    d1 = (b[s] - a[s]) * (c[t] - a[t])
    d2 = (b[t] - a[t]) * (c[s] - a[s])
    det = d1 - d2
    if abs(det) > _ORIENT2_BOUND * (abs(d1) + abs(d2)):
        return 1 if det > 0 else -1
    fa, fb, fc = (r[:2] for r in _ints([(p[s], p[t], 0.0) for p in (a, b, c)]))
    det = (fb[0] - fa[0]) * (fc[1] - fa[1]) - (fb[1] - fa[1]) * (fc[0] - fa[0])
    return (det > 0) - (det < 0)


def _on_segment(p, q, r) -> bool:
    """Collinear ``r`` lies on the closed segment ``p q`` (compares coordinates)."""
    return all(min(p[m], q[m]) <= r[m] <= max(p[m], q[m]) for m in range(3))


def _seg_seg_2d(p, q, r, s, ax: int) -> bool:
    """Closed segments ``pq`` and ``rs`` meet, in the plane seen along ``ax``."""
    o1, o2 = _o2(p, q, r, ax), _o2(p, q, s, ax)
    o3, o4 = _o2(r, s, p, ax), _o2(r, s, q, ax)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    return ((o1 == 0 and _on_segment(p, q, r)) or (o2 == 0 and _on_segment(p, q, s))
            or (o3 == 0 and _on_segment(r, s, p)) or (o4 == 0 and _on_segment(r, s, q)))


def _in_tri_2d(p, a, b, c, ax: int) -> bool:
    """Point ``p`` in the closed triangle ``abc`` (all coplanar)."""
    t = _o2(a, b, c, ax)
    if t == 0:
        return False
    return (_o2(a, b, p, ax) * t >= 0 and _o2(b, c, p, ax) * t >= 0
            and _o2(c, a, p, ax) * t >= 0)


def _tri_tri_2d(A, B, ax: int) -> bool:
    """Two coplanar closed triangles (coordinate triples) meet."""
    for m in range(3):
        for n in range(3):
            if _seg_seg_2d(A[m], A[(m + 1) % 3], B[n], B[(n + 1) % 3], ax):
                return True
    return (_in_tri_2d(A[0], *B, ax) or _in_tri_2d(B[0], *A, ax))


def _in_cone(v, c, d, x, ax: int) -> bool:
    """``x`` lies in the closed planar wedge at ``v`` spanned by ``c`` and ``d``."""
    s = _o2(v, c, d, ax)
    return _o2(v, c, x, ax) * s >= 0 and _o2(v, x, d, ax) * s >= 0


# --------------------------------------------------------------------------
# three dimensions
# --------------------------------------------------------------------------

def seg_tri(pts, p: int, q: int, tri) -> bool:
    """The closed segment ``p q`` meets the closed triangle ``tri``."""
    a, b, c = tri
    sp, sq = orient(pts, a, b, c, p), orient(pts, a, b, c, q)
    if sp * sq > 0:
        return False
    if sp == 0 and sq == 0:                      # in the plane of the triangle
        ax = _axis(pts, tri)
        P, Q = pts[p], pts[q]
        A, B, C = pts[a], pts[b], pts[c]
        return (_in_tri_2d(P, A, B, C, ax) or _in_tri_2d(Q, A, B, C, ax)
                or _seg_seg_2d(P, Q, A, B, ax) or _seg_seg_2d(P, Q, B, C, ax)
                or _seg_seg_2d(P, Q, C, A, ax))
    s = (orient(pts, p, q, a, b), orient(pts, p, q, b, c), orient(pts, p, q, c, a))
    return not (max(s) > 0 and min(s) < 0)


def improper(pts, t1, t2) -> bool:
    """Do the triangles ``t1`` and ``t2`` meet in more than their common vertices?

    Two faces of a conforming mesh intersect in exactly the convex hull of the
    vertices they share (nothing, a vertex, an edge, or the whole face when
    they are the same triangle). Everything else is *improper*: a crossing, a
    vertex of one on the other, or two coplanar faces overlapping.
    """
    shared = [v for v in t1 if v in t2]
    ns = len(shared)
    if ns == 3:
        return False
    coplanar = all(orient(pts, t2[0], t2[1], t2[2], v) == 0 for v in t1)
    if ns == 2:
        if not coplanar:
            return False
        u, v = shared
        p = next(m for m in t1 if m not in shared)
        q = next(m for m in t2 if m not in shared)
        ax = _axis(pts, t1)
        return _o2(pts[u], pts[v], pts[p], ax) * _o2(pts[u], pts[v], pts[q], ax) > 0
    if ns == 1:
        v = shared[0]
        a, b = (m for m in t1 if m != v)
        c, d = (m for m in t2 if m != v)
        if coplanar:
            ax = _axis(pts, t1)
            V = pts[v]
            return (_in_cone(V, pts[c], pts[d], pts[a], ax)
                    or _in_cone(V, pts[c], pts[d], pts[b], ax)
                    or _in_cone(V, pts[a], pts[b], pts[c], ax)
                    or _in_cone(V, pts[a], pts[b], pts[d], ax))
        return seg_tri(pts, a, b, t2) or seg_tri(pts, c, d, t1)
    if coplanar:
        return _tri_tri_2d([pts[m] for m in t1], [pts[m] for m in t2], _axis(pts, t1))
    for m in range(3):
        if seg_tri(pts, t1[m], t1[(m + 1) % 3], t2):
            return True
        if seg_tri(pts, t2[m], t2[(m + 1) % 3], t1):
            return True
    return False
