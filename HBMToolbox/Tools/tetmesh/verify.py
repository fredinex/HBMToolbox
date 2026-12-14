"""Check a tetrahedral mesh against the hull it was made for, whoever made it.

The mesher is the part that can be wrong, so its result is not judged by
anything it computed itself. :func:`verify_tets` takes only the prepared hull
(triangles wound outward), the points and the tets, and decides four things
from those alone:

1. **Boundary fidelity** -- the tet faces that occur exactly once are the hull
   triangles, as a set and with the same winding (a cyclic permutation is the
   same triangle); optionally the boundary points are exactly the coordinates
   the deck had.
2. **Connectivity** -- every interior face belongs to exactly two tets that
   walk it in opposite directions; no face belongs to three or more.
3. **Geometry** -- four distinct nodes and a positive signed volume in the
   LS-DYNA convention, decided by an orientation test that is exact.
4. **Volume fill** -- the tet volumes add up to the volume the hull encloses.

Together these exclude overlapping tets: with every interior face shared by
two oppositely wound, positively oriented tets, the tets form a closed
pseudo-manifold whose boundary is the hull, so the signed count of tets
covering a point is constant off the faces; positive orientation makes it
non-negative and the volume sum then forces it to be exactly one. An explicit
search for overlaps stays available as :func:`overlapping_tets`, for finding a
fault rather than for the verdict.

Tet convention: a tet ``[p0, p1, p2, p3]`` is valid when
``((p1 - p0) x (p2 - p0)) . (p3 - p0) > 0``. Its outward faces are then
``(0,2,1) (0,1,3) (1,2,3) (0,3,2)``; those are the windings the connectivity
and boundary checks compare.

From step 3 on the mesher aims at a smallest dihedral angle. The hull is fixed,
so a tet whose small angle the hull itself forces cannot be blamed on the
mesher; :func:`constrained_tets` holds the one rule that tells the two kinds
apart (see its docstring), and ``verify_tets(..., constrained=True)`` applies
it: free tets below the limit fail, constrained ones are reported separately
with the shell ids that cause them.

Only numpy (and :mod:`fractions` for the rare exact decision) is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from HBMToolbox._arrays import sorted_unique

from ._quality import dihedral_cosines

#: The faces of a tet as local node triples, each wound so that the right-hand
#: normal points out of a tet that is valid in the convention above.
_FACES = np.array([(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)])

#: Pairs of faces; any two faces of a tet share exactly one edge, so these six
#: are the six dihedral angles.
_FACE_PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]

_EPS = float(np.finfo(np.float64).eps)

#: Shewchuk's error bound for a float orient3d on the rounded edge vectors, as
#: a multiple of the permanent of the 3x3 determinant, doubled for margin: a
#: determinant larger than this has the sign it shows.
_ORIENT_BOUND = 2.0 * (7.0 + 56.0 * _EPS / 2.0) * (_EPS / 2.0)

#: Indices that fit three to a signed 64 bit key (21 bits each).
_PACK_LIMIT = 1 << 21


# --------------------------------------------------------------------------
# Result types
# --------------------------------------------------------------------------

@dataclass
class CheckResult:
    """The outcome of one check, with the numbers and the offending items.

    ``items`` maps a name to an index array -- tet indices, triangle indices,
    point indices, or ``(n, 2)`` rows of tet pairs -- so a caller can
    highlight exactly what failed; ``values`` holds the matching measurements
    (a volume or an angle per offending tet) where there are any.
    """

    name: str
    passed: bool
    message: str
    numbers: dict = field(default_factory=dict)
    items: dict = field(default_factory=dict)
    values: dict = field(default_factory=dict)


@dataclass
class TetReport:
    """Everything :func:`verify_tets` found.

    ``checks`` holds, in order: ``boundary``, ``connectivity``, ``geometry``,
    ``volume`` and, only when asked for, ``max_volume`` and ``min_dihedral``.
    The quality figures are always filled in (``nan`` for an empty mesh):
    dihedral angles in degrees, volumes signed, and the characteristic length
    of a tet defined as its smallest altitude (three times its volume over its
    largest face area) -- the shortest distance a wave must cross inside it,
    hence what bounds a stable time step; the *smallest* over all tets is
    reported, with the tet that has it.
    """

    checks: dict[str, CheckResult]
    n_points: int
    n_tets: int
    min_dihedral: float = float("nan")
    max_dihedral: float = float("nan")
    min_volume: float = float("nan")
    max_volume: float = float("nan")
    min_length: float = float("nan")
    #: Where each extreme sits: the tet index per figure, keyed
    #: ``min_dihedral``, ``max_dihedral``, ``min_volume``, ``max_volume`` and
    #: ``min_length``.
    extreme_tets: dict = field(default_factory=dict)
    #: Optional point index -> node id map, used to label items in the text.
    node_ids: np.ndarray | None = None
    #: The tets checked (a reference, not a copy), for the labels above.
    tets: np.ndarray | None = field(default=None, repr=False)
    #: With ``constrained=True`` and a ``min_dihedral``: the tets below the
    #: limit that the hull forces (see :func:`constrained_tets`).
    constrained: ConstrainedTets | None = None

    @property
    def ok(self) -> bool:
        """True only if every check that was run passed."""
        return all(c.passed for c in self.checks.values())

    def __getitem__(self, name: str) -> CheckResult:
        return self.checks[name]

    def text(self, limit: int = 8) -> str:
        """A readable summary; at most *limit* offending items per check."""
        lines = [f"Tet mesh check: {'OK' if self.ok else 'FAILED'} "
                 f"({self.n_tets} tets, {self.n_points} points)"]
        for c in self.checks.values():
            lines.append(f"  [{'pass' if c.passed else 'FAIL'}] {c.name}: "
                         f"{c.message}")
            if c.passed:
                continue
            for key, idx in c.items.items():
                idx = np.asarray(idx)
                if not idx.size:
                    continue
                vals = c.values.get(key)
                shown = []
                for n in range(min(limit, len(idx))):
                    one = idx[n]
                    label = (f"{one.tolist()}" if idx.ndim > 1
                             else f"{int(one)}")
                    if (self.node_ids is not None and self.tets is not None
                            and key.startswith("tets") and idx.ndim == 1):
                        # node ids are what the user can look up in the deck
                        label += " nodes " + str(
                            self.node_ids[self.tets[int(one)]].tolist())
                    if vals is not None:
                        label += f" ({float(vals[n]):.6g})"
                    shown.append(label)
                more = f" ... (+{len(idx) - limit})" if len(idx) > limit else ""
                lines.append(f"      {key}: {', '.join(shown)}{more}")
        lines.append(
            f"  dihedral {self.min_dihedral:.3f} .. {self.max_dihedral:.3f} "
            f"deg, volume {self.min_volume:.6g} .. {self.max_volume:.6g}, "
            f"smallest characteristic length {self.min_length:.6g}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Face keys
# --------------------------------------------------------------------------

def _row_ids(blocks: list[np.ndarray], n: int) -> list[np.ndarray]:
    """One int64 per row such that equal rows (also across blocks) are equal.

    Three indices below 2**21 pack into one integer, which is what makes
    sorting and matching millions of faces a plain 1-D sort. Larger meshes
    fall back to ranking the rows jointly with ``lexsort``.
    """
    if n < _PACK_LIMIT:
        return [(b[:, 0] << 42) | (b[:, 1] << 21) | b[:, 2] for b in blocks]
    sizes = [len(b) for b in blocks]
    rows = np.concatenate(blocks)
    order = np.lexsort(rows.T[::-1])
    srt = rows[order]
    new = np.empty(len(rows), np.int64)
    new[:1] = 0
    new[1:] = (srt[1:] != srt[:-1]).any(axis=1)
    rank = np.empty(len(rows), np.int64)
    rank[order] = np.cumsum(new)
    return np.split(rank, np.cumsum(sizes)[:-1])


def _canonical(rows: np.ndarray) -> np.ndarray:
    """Each triple rotated to start at its smallest index.

    Two oriented triangles are the same winding exactly when their canonical
    triples are equal; the reverse winding gives a different triple.
    """
    start = np.argmin(rows, axis=1)
    cols = (start[:, None] + np.arange(3)) % 3
    return np.take_along_axis(rows, cols, axis=1)


def _in(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Whether each id of *a* occurs in *b*."""
    members = sorted_unique(b)
    if not members.size:
        return np.zeros(a.shape, bool)
    at = np.minimum(np.searchsorted(members, a), members.size - 1)
    return members[at] == a


# --------------------------------------------------------------------------
# Orientation
# --------------------------------------------------------------------------

def _exact_sign(p: np.ndarray) -> int:
    """Sign of the orientation determinant of four points, exactly.

    Every float is a rational number, so the determinant is computed in
    :class:`~fractions.Fraction` from the stored values with no rounding at
    all; this is the decision the deck's solver sees, since the deck stores
    the same values.
    """
    q = [[Fraction(float(x)) for x in row] for row in p]
    a = [q[1][k] - q[0][k] for k in range(3)]
    b = [q[2][k] - q[0][k] for k in range(3)]
    c = [q[3][k] - q[0][k] for k in range(3)]
    det = (c[0] * (a[1] * b[2] - a[2] * b[1])
           + c[1] * (a[2] * b[0] - a[0] * b[2])
           + c[2] * (a[0] * b[1] - a[1] * b[0]))
    return (det > 0) - (det < 0)


def _orientation(points: np.ndarray, tets: np.ndarray):
    """``(det, sign)`` per tet: the float determinant and the exact sign.

    The float determinant of ``a=p1-p0, b=p2-p0, c=p3-p0`` is
    ``c . (a x b)``; where its magnitude is within the error bound of the
    float evaluation the sign is recomputed exactly -- a few tets in a real
    mesh, so the Python loop costs nothing.
    """
    p = points[tets]
    a = p[:, 1] - p[:, 0]
    b = p[:, 2] - p[:, 0]
    c = p[:, 3] - p[:, 0]
    det = (c[:, 0] * (a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1])
           + c[:, 1] * (a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2])
           + c[:, 2] * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))
    perm = (np.abs(c[:, 0]) * (np.abs(a[:, 1] * b[:, 2]) + np.abs(a[:, 2] * b[:, 1]))
            + np.abs(c[:, 1]) * (np.abs(a[:, 2] * b[:, 0]) + np.abs(a[:, 0] * b[:, 2]))
            + np.abs(c[:, 2]) * (np.abs(a[:, 0] * b[:, 1]) + np.abs(a[:, 1] * b[:, 0])))
    sign = np.sign(det).astype(np.int8)
    for t in np.nonzero(np.abs(det) <= _ORIENT_BOUND * perm)[0]:
        sign[t] = _exact_sign(p[t])
    return det, sign


# --------------------------------------------------------------------------
# Quality figures
# --------------------------------------------------------------------------

def _quality(points: np.ndarray, tets: np.ndarray, det: np.ndarray):
    """Dihedral angles (min, max per tet, degrees) and smallest altitude.

    The outward face normals of a tet are taken from its geometry (flipped
    for an inverted tet) so that the angles of a mis-oriented tet are still
    the angles of the body it occupies. A zero-area face makes the angles of
    that tet undefined; they are reported as 0, the worst value, so such a
    tet can never pass an angle limit.
    """
    p = points[tets]
    nrm = np.empty((len(tets), 4, 3))
    for f, (i, j, k) in enumerate(_FACES):
        nrm[:, f] = np.cross(p[:, j] - p[:, i], p[:, k] - p[:, i])
    nrm *= np.where(det < 0, -1.0, 1.0)[:, None, None]
    norm = np.linalg.norm(nrm, axis=2)
    lo = np.full(len(tets), np.inf)
    hi = np.full(len(tets), -np.inf)
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, j in _FACE_PAIRS:
            cos = -(nrm[:, i] * nrm[:, j]).sum(axis=1) / (norm[:, i] * norm[:, j])
            ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
            ang = np.where(np.isnan(ang), 0.0, ang)
            lo = np.minimum(lo, ang)
            hi = np.maximum(hi, ang)
        # |det| = 6 V, norm = 2 A: altitude 3 V / A = |det| / norm.
        length = np.abs(det) / norm.max(axis=1)
    return lo, hi, np.where(np.isnan(length), 0.0, length)


# --------------------------------------------------------------------------
# Free and constrained tets
# --------------------------------------------------------------------------

def dihedral_table(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """``(m, 6)`` dihedral angles in degrees, one per pair of faces of each tet.

    The columns follow the face pairs ``(0,1) (0,2) (0,3) (1,2) (1,3) (2,3)``
    of the outward faces; two faces of a tet share one edge, so column ``c`` is
    the angle at that edge. Orientation does not matter (the normals are
    flipped for an inverted tet); a zero-area face gives 0 for its angles.
    """
    tets = np.asarray(tets, dtype=np.int64).reshape(-1, 4)
    if not len(tets):
        return np.empty((0, 6))
    return np.degrees(np.arccos(dihedral_cosines(np.asarray(points, dtype=np.float64)[tets])))


#: The edge (as two local node indices) at which the faces of each column of
#: :func:`dihedral_table` meet.
_PAIR_EDGE = [tuple(sorted(set(_FACES[i]) & set(_FACES[j]))) for i, j in _FACE_PAIRS]


@dataclass
class ConstrainedTets:
    """The tets below an angle limit, split into forced and free ones.

    ``constrained`` / ``free`` are tet indices (disjoint, together every tet
    whose smallest dihedral angle is below ``limit``); ``angles`` the smallest
    dihedral angle of each constrained tet. For each constrained tet,
    ``causes`` is ``"edge"`` or ``"face"`` (see :func:`constrained_tets`),
    ``triangles`` the hull triangle rows that force it and ``shell_ids`` the
    ids of the shells they came from (sorted, without duplicates).
    """

    limit: float
    constrained: np.ndarray
    free: np.ndarray
    angles: np.ndarray
    causes: list
    triangles: list
    shell_ids: list


def radius_edge_ratio(p: np.ndarray) -> np.ndarray:
    """Circumradius over shortest edge of each tet ``p`` of shape ``(k, 4, 3)``.

    Infinite for a flat tet. The ratio is small for every well-shaped tet
    (0.61 for the regular one) and large for needles, caps and slivers' flat
    relatives; a sliver itself can have a small ratio, which is why the
    dihedral angle is judged separately.
    """
    a, b, c = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
    det = np.einsum("ij,ij->i", c, np.cross(a, b))
    num = (np.einsum("ij,ij->i", a, a)[:, None] * np.cross(b, c)
           + np.einsum("ij,ij->i", b, b)[:, None] * np.cross(c, a)
           + np.einsum("ij,ij->i", c, c)[:, None] * np.cross(a, b))
    with np.errstate(divide="ignore", invalid="ignore"):
        radius = np.linalg.norm(num, axis=1) / (2.0 * np.abs(det))
        edges = np.stack([np.linalg.norm(p[:, j] - p[:, i], axis=1)
                          for i, j in _FACE_EDGES], axis=1)
        out = radius / edges.min(axis=1)
    return np.where(np.isfinite(out), out, np.inf)


def _hull_wedge(pts, tri, rows) -> float:
    """Interior dihedral angle (degrees) of the hull at the edge of two triangles.

    ``rows`` are the two triangle rows sharing the edge; they walk it in
    opposite directions. With outward normals ``nA`` (the triangle that walks
    the edge ``u -> v``) and ``nB`` the turn from ``nA`` to ``nB`` about ``u -> v``
    is positive at a convex edge, and the angle inside the body is 180 deg minus
    that turn: 90 for a cube edge, 180 for a flat one, above 180 for a reflex one.
    """
    first, second = rows
    a, b, c = pts[tri[first]]
    na = np.cross(b - a, c - a)
    a, b, c = pts[tri[second]]
    nb = np.cross(b - a, c - a)
    shared = [v for v in tri[first] if v in tri[second]]
    u, v = shared
    # direction of the shared edge as the first triangle walks it
    ring = list(tri[first])
    i = ring.index(u)
    if ring[(i + 1) % 3] != v:
        u, v = v, u
    e = pts[v] - pts[u]
    e /= np.linalg.norm(e)
    turn = np.arctan2(e @ np.cross(na, nb), na @ nb)
    return 180.0 - float(np.degrees(turn))


def _thickness(pts, tri, row) -> float:
    """How far the body extends inward from hull triangle ``row`` (an estimate).

    Rays go inward along the normal from the centroid and from three points
    half way to the corners; each hits the hull somewhere (a closed hull), and
    the largest hit distance is returned. The maximum, not the minimum, so that
    a nearby bump or a neighbouring part does not make the body look thinner
    than it is: the estimate errs towards calling a tet free.
    """
    a, b, c = pts[tri[row]]
    n = np.cross(b - a, c - a)
    area2 = np.linalg.norm(n)
    if area2 == 0.0:
        return 0.0
    n /= area2
    d = -n
    g = (a + b + c) / 3.0
    corners = pts[tri]                                  # (k, 3, 3)
    e1 = corners[:, 1] - corners[:, 0]
    e2 = corners[:, 2] - corners[:, 0]
    pv = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    ok = np.abs(det) > 1e-14 * (np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1))
    ok[row] = False
    scale = float(np.linalg.norm(corners.reshape(-1, 3).max(axis=0)
                                 - corners.reshape(-1, 3).min(axis=0)))
    best = 0.0
    for o in (g, (g + a) / 2.0, (g + b) / 2.0, (g + c) / 2.0):
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / det
            tv = o - corners[:, 0]
            u = np.einsum("ij,ij->i", tv, pv) * inv
            qv = np.cross(tv, e1)
            v = (qv @ d) * inv
            t = np.einsum("ij,ij->i", e2, qv) * inv
        with np.errstate(invalid="ignore"):
            hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9 * scale)
        if hit.any():
            best = max(best, float(t[hit].min()))
    return best if best > 0.0 else float("inf")


def _reach(corners: np.ndarray, height: float, radius_edge: float = 2.0) -> float:
    """Best smallest dihedral angle a well-shaped tet on a triangle can have.

    ``corners`` is the triangle (3, 3); the apex is searched over the points
    above it up to ``height`` (inward distance) that give a tet with a
    radius-edge ratio of at most ``radius_edge``; the tet's smallest dihedral
    angle (degrees) is maximised by a coarse grid followed by repeated
    refinement around the six best cells. 0 if no such tet exists (the
    triangle itself is too ill-shaped). Shape only: the triangle is scaled to
    unit longest edge first.
    """
    a, b, c = corners
    e1 = b - a
    length = max(np.linalg.norm(e1), np.linalg.norm(c - a), np.linalg.norm(c - b))
    if length == 0.0:
        return 0.0
    n = np.cross(b - a, c - a)
    if np.linalg.norm(n) <= 1e-14 * length * length:
        return 0.0
    ex = e1 / np.linalg.norm(e1)
    ez = n / np.linalg.norm(n)
    ey = np.cross(ez, ex)
    tri2 = np.array([[0.0, 0.0], [np.linalg.norm(e1) / length, 0.0],
                     [((c - a) @ ex) / length, ((c - a) @ ey) / length]])
    base = np.zeros((3, 3))
    base[:, :2] = tri2
    # A tet's circumsphere contains the circumcircle of its face and its shortest
    # edge is at most the face's, so its radius-edge ratio is at least the
    # triangle's own: a triangle that fails the bound has no good tet at all.
    sides = [np.linalg.norm(tri2[i] - tri2[j]) for i, j in ((0, 1), (1, 2), (2, 0))]
    area2 = abs((tri2[1, 0] - tri2[0, 0]) * (tri2[2, 1] - tri2[0, 1])
                - (tri2[1, 1] - tri2[0, 1]) * (tri2[2, 0] - tri2[0, 0]))
    if min(sides) * area2 == 0.0 or sides[0] * sides[1] * sides[2] / (2.0 * area2) \
            > radius_edge * min(sides):
        return 0.0
    top = min(height / length, 1.5)
    lo = np.array([tri2[:, 0].min() - 0.5, tri2[:, 1].min() - 0.5, 0.0])
    hi = np.array([tri2[:, 0].max() + 0.5, tri2[:, 1].max() + 0.5, top])

    def score(w: np.ndarray) -> np.ndarray:
        """Smallest dihedral angle of the tet on the triangle for each apex.

        Apexes whose tet is not well shaped (radius-edge ratio above the bound)
        score -1: they are not the alternative a mesher is asked for.
        """
        pts = np.concatenate([np.broadcast_to(base, (len(w), 3, 3)), w[:, None, :]], axis=1)
        flat = pts.reshape(-1, 3)
        # dihedral_table does not care how the corners are ordered
        val = dihedral_table(flat, np.arange(len(flat)).reshape(-1, 4)).min(axis=1)
        return np.where(radius_edge_ratio(pts) <= radius_edge, val, -1.0)

    axes = [np.linspace(lo[0], hi[0], 17), np.linspace(lo[1], hi[1], 17),
            np.linspace(0.0, top, 14)[1:]]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    val = score(grid)
    keep = np.argsort(val)[-6:]
    centres, best = grid[keep], float(val.max())
    step = np.array([(hi[0] - lo[0]) / 16, (hi[1] - lo[1]) / 16, top / 13])
    offsets = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"),
                       axis=-1).reshape(-1, 3)
    for _ in range(7):
        cand = (centres[:, None, :] + offsets[None] * step * 0.6).reshape(-1, 3)
        cand = cand[cand[:, 2] > 0.0]
        cand[:, 2] = np.minimum(cand[:, 2], top)
        val = score(cand)
        keep = np.argsort(val)[-6:]
        centres = cand[keep]
        best = max(best, float(val.max()))
        step = step * 0.5
    return max(best, 0.0)


def constrained_tets(boundary_triangles, points, tets, min_dihedral, *,
                     radius_edge=2.0, shell_ids=None, table=None,
                     cache=None) -> ConstrainedTets:
    """Which tets below ``min_dihedral`` does the fixed hull force?

    The hull is given and may not be changed, so some small angles are not the
    mesher's fault. The rule, applied to every tet whose smallest dihedral angle
    is below the limit, is: **the tet is constrained if the hull alone makes the
    limit unreachable for every tet at one of its hull features**. Two features
    qualify:

    * ``"edge"`` -- the tet has a dihedral angle below the limit at an edge that
      is a hull edge (two hull triangles meet there), and the hull's own interior
      angle at that edge is below the limit. All tets around that edge together
      fill that wedge, so each has an angle at the edge smaller than the wedge.
      This is the case the plan names: two neighbouring shell faces meeting at a
      sharp crease. The causing shells are the two triangles'.
    * ``"face"`` -- a face of the tet is a hull triangle ``T`` and the best smallest
      dihedral angle that a *well-shaped* tet (radius-edge ratio at most
      ``radius_edge``) standing on ``T`` can have is below the limit. That best
      value ("reach") is found by searching the apex over the half-space above
      ``T``, but only up to the body's thickness behind ``T`` (rays inward from
      the triangle, hit distance), because the apex of a tet of the body cannot
      lie beyond the other side of the body. Only well-shaped alternatives
      count because a tet may have a large smallest angle and still be a cap or
      needle (a tiny edge next to a vertex of the triangle, one dihedral near
      180 deg): a mesher is asked for elements with a bounded radius-edge ratio,
      and such a tet is not the alternative. A thin or pointed triangle then
      has no good tet (its reach is 0, the radius-edge ratio of any tet on it
      is at least the triangle's own), and a large triangle on a body much
      thinner than the triangle (a plate) has only flat ones. The causing shell
      is the triangle's.

    Both are bounds on what is possible at the feature, not on what one mesher
    achieved, hence the independent check applies the same rule to any mesh. The
    thickness is an estimate (see :func:`_thickness`), erring towards "free": a
    tet that the rule calls free is always one a mesher could in principle have
    to answer for, a constrained one is not blamed. Free tets below the limit
    are returned in ``free``. ``shell_ids`` (one per triangle) names the causing
    shells, the row numbers stand in if it is missing; ``table`` is the
    :func:`dihedral_table` if the caller has it already, and ``cache`` a dict
    that keeps the (expensive) reach of each hull triangle between calls on
    meshes of the same hull and ``radius_edge``.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    tets = np.asarray(tets, dtype=np.int64).reshape(-1, 4)
    tri = np.asarray(boundary_triangles, dtype=np.int64).reshape(-1, 3)
    shells = (np.arange(len(tri)) if shell_ids is None
              else np.asarray(shell_ids, dtype=np.int64))
    if table is None:
        table = dihedral_table(pts, tets)
    low = table.min(axis=1) if len(table) else np.empty(0)
    bad = np.flatnonzero(low < min_dihedral)
    hull_edge: dict = {}
    hull_face: dict = {}
    if len(bad):
        for r, (a, b, c) in enumerate(tri.tolist()):
            hull_face[tuple(sorted((a, b, c)))] = r
            for u, v in ((a, b), (b, c), (c, a)):
                hull_edge.setdefault((u, v) if u < v else (v, u), []).append(r)
    wedge: dict = {}
    reach: dict = {} if cache is None else cache
    con, angles, causes, rows_of, shell_of, free = [], [], [], [], [], []
    for i in bad.tolist():
        t = tets[i].tolist()
        found: dict = {}                              # row -> cause
        for col in np.flatnonzero(table[i] < min_dihedral).tolist():
            u, v = (t[m] for m in _PAIR_EDGE[col])
            key = (u, v) if u < v else (v, u)
            rows = hull_edge.get(key, ())
            if len(rows) != 2:
                continue
            if key not in wedge:
                wedge[key] = _hull_wedge(pts, tri, rows)
            if wedge[key] < min_dihedral:
                for r in rows:
                    found.setdefault(r, "edge")
        for f in _FACES:
            r = hull_face.get(tuple(sorted(t[m] for m in f)))
            if r is None or r in found:
                continue
            if r not in reach:
                reach[r] = _reach(pts[tri[r]], _thickness(pts, tri, r), radius_edge)
            if reach[r] < min_dihedral:
                found[r] = "face"
        if found:
            con.append(i)
            angles.append(float(low[i]))
            rows = sorted(found)
            rows_of.append(tuple(rows))
            causes.append("edge" if "edge" in found.values() else "face")
            shell_of.append(tuple(sorted({int(shells[r]) for r in rows})))
        else:
            free.append(i)
    return ConstrainedTets(float(min_dihedral), np.array(con, dtype=np.int64),
                           np.array(free, dtype=np.int64), np.array(angles),
                           causes, rows_of, shell_of)


# --------------------------------------------------------------------------
# The checks
# --------------------------------------------------------------------------

def verify_tets(boundary_triangles, points, tets, *, node_ids=None,
                boundary_coords=None, volume_tolerance=None,
                max_volume=None, min_dihedral=None, constrained=False,
                radius_edge=2.0, shell_ids=None) -> TetReport:
    """Verify tets *tets* of *points* against the hull *boundary_triangles*.

    ``boundary_triangles`` (k, 3) are point indices wound outward (right-hand
    normal out of the body); ``points`` (n, 3) float; ``tets`` (m, 4) point
    indices in the LS-DYNA order described in the module docstring.

    ``boundary_coords`` (optional) is the coordinates the boundary points must
    have exactly: one row per point that occurs in ``boundary_triangles``, in
    ascending point-index order. ``node_ids`` (optional, length n) only
    labels items in :meth:`TetReport.text`.

    The volume check compares the sum of the tet volumes with the volume
    enclosed by the hull (divergence theorem on the outward triangles) within
    ``volume_tolerance``. The default is ``16 * eps * sqrt(N) * L**3`` with
    *eps* the float64 epsilon, *N* the larger of tet and triangle count and
    *L* the largest bounding-box side: both sums are of terms up to ``L**3``
    each carrying an error of about *eps* of that, accumulated randomly.
    Coordinates are shifted to the bounding-box centre before multiplying, so
    a small body far from the origin loses nothing to cancellation.

    ``max_volume`` and ``min_dihedral`` (degrees) are optional limits; every
    tet beyond one is listed with its value. The report is ``ok`` only if the
    four checks and the given limits pass.

    With ``constrained=True`` the angle limit separates the tets below it into
    *free* and *constrained* ones by :func:`constrained_tets`: only the free
    ones fail the ``min_dihedral`` check; the constrained ones are listed by the
    ``constrained`` check (always passing, with the causing shell id of each in
    ``items["shell_ids"]``) and in ``report.constrained``. ``radius_edge`` is the
    bound for the alternative tets of the face rule; ``shell_ids`` (one per
    hull triangle) names the shells; without it the triangle row numbers stand
    in. The default (``False``) is the plain check: every tet counts.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    tets = np.asarray(tets, dtype=np.int64).reshape(-1, 4)
    tri = np.asarray(boundary_triangles, dtype=np.int64).reshape(-1, 3)
    n = len(points)
    if not np.isfinite(points).all():
        raise ValueError("points contain NaN or infinity")
    for name, arr in (("tets", tets), ("boundary_triangles", tri)):
        if arr.size and (arr.min() < 0 or arr.max() >= n):
            raise ValueError(f"{name} refer to points outside 0..{n - 1}")
    m = len(tets)
    nid = None if node_ids is None else np.asarray(node_ids)

    checks: dict[str, CheckResult] = {}
    det, sign = _orientation(points, tets) if m else (
        np.empty(0), np.empty(0, np.int8))

    # ---- faces: sorted keys find shared faces, canonical keys the winding.
    faces = tets[:, _FACES].reshape(-1, 3)
    s_ids, c_ids, b_s, b_c = _row_ids(
        [np.sort(faces, axis=1), _canonical(faces), np.sort(tri, axis=1), _canonical(tri)], n)
    order = np.argsort(s_ids, kind="stable")
    ss = s_ids[order]
    if len(ss):
        brk = np.flatnonzero(np.concatenate(([True], ss[1:] != ss[:-1], [True])))
        counts = np.diff(brk)
        starts = brk[:-1]
    else:
        counts = starts = np.empty(0, np.int64)
    per_face = np.empty(len(ss), np.int64)
    per_face[order] = np.repeat(counts, counts)
    once = np.flatnonzero(per_face == 1)

    checks["boundary"] = _check_boundary(
        tri, points, once, s_ids, c_ids, b_s, b_c, boundary_coords)

    # ---- connectivity
    many = starts[counts >= 3]
    pair = starts[counts == 2]
    same = c_ids[order[pair]] == c_ids[order[pair + 1]]
    bad_pairs = np.stack([order[pair][same] // 4, order[pair + 1][same] // 4],
                         axis=1) if pair.size else np.empty((0, 2), np.int64)
    multi_tets = sorted_unique(np.flatnonzero(per_face >= 3) // 4)
    conn_ok = not len(many) and not len(bad_pairs)
    checks["connectivity"] = CheckResult(
        "connectivity", conn_ok,
        (f"{len(pair)} interior faces, each in two tets with opposite winding"
         if conn_ok else
         f"{len(many)} faces in 3 or more tets, {len(bad_pairs)} interior "
         f"faces with the same winding in both tets"),
        {"interior_faces": int(len(pair) - len(bad_pairs)),
         "faces_in_3_or_more_tets": int(len(many)),
         "same_winding_faces": int(len(bad_pairs))},
        {"tets_with_overshared_faces": multi_tets,
         "tet_pairs_same_winding": bad_pairs})

    # ---- geometry
    t = tets
    distinct = ((t[:, 0] != t[:, 1]) & (t[:, 0] != t[:, 2]) & (t[:, 0] != t[:, 3])
                & (t[:, 1] != t[:, 2]) & (t[:, 1] != t[:, 3]) & (t[:, 2] != t[:, 3]))
    inverted = np.flatnonzero(distinct & (sign < 0))
    flat = np.flatnonzero(distinct & (sign == 0))
    repeated = np.flatnonzero(~distinct)
    geo_ok = not (len(inverted) or len(flat) or len(repeated))
    checks["geometry"] = CheckResult(
        "geometry", geo_ok,
        (f"all {m} tets have four distinct nodes and positive volume"
         if geo_ok else
         f"{len(repeated)} with repeated nodes, {len(inverted)} inverted, "
         f"{len(flat)} flat (exactly zero volume)"),
        {"repeated_nodes": int(len(repeated)), "inverted": int(len(inverted)),
         "flat": int(len(flat))},
        {"tets_repeated_nodes": repeated, "tets_inverted": inverted,
         "tets_flat": flat})

    # ---- volume fill
    checks["volume"] = _check_volume(points, tets, tri, det, volume_tolerance)

    # ---- quality figures and optional limits
    report = TetReport(checks, n, m, node_ids=nid, tets=tets)
    if m:
        lo, hi, length = _quality(points, tets, det)
        vol = det / 6.0
        for key, arr, f in (("min_dihedral", lo, np.argmin),
                            ("max_dihedral", hi, np.argmax),
                            ("min_volume", vol, np.argmin),
                            ("max_volume", vol, np.argmax),
                            ("min_length", length, np.argmin)):
            at = int(f(arr))
            setattr(report, key, float(arr[at]))
            report.extreme_tets[key] = at
        if max_volume is not None:
            bad = np.flatnonzero(vol > max_volume)
            checks["max_volume"] = CheckResult(
                "max_volume", not len(bad),
                f"{len(bad)} tets above {max_volume:g} (largest "
                f"{report.max_volume:.6g})",
                {"limit": float(max_volume), "violations": int(len(bad))},
                {"tets": bad}, {"tets": vol[bad]})
        if min_dihedral is not None:
            bad = np.flatnonzero(lo < min_dihedral)
            if constrained:
                con = constrained_tets(tri, points, tets, min_dihedral,
                                       radius_edge=radius_edge, shell_ids=shell_ids)
                report.constrained = con
                bad = con.free
                free_lo = lo[~np.isin(np.arange(m), con.constrained)]
                smallest = float(free_lo.min()) if len(free_lo) else float("nan")
                checks["constrained"] = CheckResult(
                    "constrained", True,
                    f"{len(con.constrained)} tets below {min_dihedral:g} deg "
                    f"forced by the hull (smallest {float(con.angles.min()):.4g})"
                    if len(con.constrained) else
                    f"no tet below {min_dihedral:g} deg is forced by the hull",
                    {"limit": float(min_dihedral),
                     "tets": int(len(con.constrained))},
                    {"tets": con.constrained,
                     "shell_ids": np.array([s[0] for s in con.shell_ids],
                                           dtype=np.int64)},
                    {"tets": con.angles})
            else:
                smallest = report.min_dihedral
            checks["min_dihedral"] = CheckResult(
                "min_dihedral", not len(bad),
                f"{len(bad)} {'free ' if constrained else ''}tets with a "
                f"dihedral angle below {min_dihedral:g} deg "
                f"(smallest {smallest:.4g})",
                {"limit": float(min_dihedral), "violations": int(len(bad))},
                {"tets": bad}, {"tets": lo[bad]})
    else:
        for name, lim in (("max_volume", max_volume),
                          ("min_dihedral", min_dihedral)):
            if lim is not None:
                checks[name] = CheckResult(name, True, "no tets",
                                           {"limit": float(lim)})
    return report


def _check_boundary(tri, points, once, s_ids, c_ids, b_s, b_c, boundary_coords) -> CheckResult:
    """Boundary fidelity: single-use tet faces against the hull triangles."""
    o_s, o_c = s_ids[once], c_ids[once]
    # Triangles of the hull with no matching tet face, tet faces that are on
    # the boundary but not in the hull, and matching faces wound the wrong way.
    present = _in(b_s, o_s)
    missing = np.flatnonzero(~present)
    extra = ~_in(o_s, b_s)
    extra_faces = once[extra]
    wrong = np.flatnonzero(present & ~_in(b_c, o_c))
    dup = int(len(b_s) - len(sorted_unique(b_s)))
    coord_bad = np.empty(0, np.int64)
    if boundary_coords is not None:
        bidx = sorted_unique(tri)
        want = np.asarray(boundary_coords, dtype=np.float64).reshape(-1, 3)
        if len(want) != len(bidx):
            raise ValueError(
                f"boundary_coords has {len(want)} rows, the boundary uses "
                f"{len(bidx)} points")
        coord_bad = bidx[(points[bidx] != want).any(axis=1)]
    ok = not (len(missing) or len(extra_faces) or len(wrong) or dup
              or len(coord_bad))
    msg = (f"{len(tri)} hull triangles reproduced as tet faces with the same "
           f"winding" if ok else
           f"{len(missing)} hull triangles without a tet face, "
           f"{len(extra_faces)} boundary tet faces not in the hull, "
           f"{len(wrong)} with wrong winding, {dup} duplicate hull "
           f"triangles, {len(coord_bad)} boundary points moved")
    return CheckResult(
        "boundary", ok, msg,
        {"hull_triangles": int(len(tri)), "boundary_faces": int(len(once)),
         "missing": int(len(missing)), "extra": int(len(extra_faces)),
         "wrong_winding": int(len(wrong)), "duplicate_triangles": dup,
         "moved_points": int(len(coord_bad))},
        {"triangles_missing": missing, "triangles_wrong_winding": wrong,
         "tets_extra_faces": sorted_unique(extra_faces // 4)
         if len(extra_faces) else np.empty(0, np.int64),
         "points_moved": coord_bad})


def _check_volume(points, tets, tri, det, tolerance) -> CheckResult:
    """Volume fill: the sum of tet volumes against the hull's volume."""
    if not len(points):
        return CheckResult("volume", True, "no points")
    referenced = np.zeros(len(points), dtype=bool)
    referenced[tets] = True
    referenced[tri] = True
    used = points if referenced.all() or not referenced.any() else points[referenced]
    lo, hi = used.min(axis=0), used.max(axis=0)
    centre = lo + (hi - lo) / 2.0
    size = float((hi - lo).max())
    t = points[tri] - centre
    hull = float(np.einsum("ij,ij->i", t[:, 0],
                           np.cross(t[:, 1], t[:, 2])).sum() / 6.0) \
        if len(tri) else 0.0
    total = float(det.sum() / 6.0)
    if tolerance is None:
        tolerance = (16.0 * _EPS * np.sqrt(max(len(tets), len(tri), 1))
                     * size ** 3)
    diff = total - hull
    ok = abs(diff) <= tolerance
    return CheckResult(
        "volume", bool(ok),
        f"tets {total:.9g}, hull {hull:.9g}, difference {diff:.3g} "
        f"(tolerance {tolerance:.3g})",
        {"tet_volume": total, "hull_volume": hull, "difference": diff,
         "tolerance": float(tolerance)})


# --------------------------------------------------------------------------
# Overlap search (debugging aid)
# --------------------------------------------------------------------------

def overlapping_tets(points, tets, *, chunk: int = 200_000) -> np.ndarray:
    """Pairs of tets whose interiors overlap, as an ``(n, 2)`` index array.

    Not part of the default checks (see the module docstring for why the four
    checks already exclude overlaps); it is for locating the fault when they
    fail. A uniform grid with cells about the size of the median tet finds the
    candidate pairs without comparing all of them, then a separating-axis
    test (the 8 face normals and the 36 edge cross products) decides each
    one. Tets that merely touch in a vertex, edge or face are not overlaps.
    A mesh with a few tets far larger than the rest makes many grid entries
    for those tets; that costs memory, not correctness.
    """
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    tets = np.asarray(tets, dtype=np.int64).reshape(-1, 4)
    m = len(tets)
    if m < 2:
        return np.empty((0, 2), np.int64)
    p = points[tets]
    lo, hi = p.min(axis=1), p.max(axis=1)
    origin = lo.min(axis=0)
    scale = float((hi.max(axis=0) - origin).max()) or 1.0
    cell = max(2.0 * float(np.median((hi - lo).max(axis=1))), scale * 1e-6)
    i0 = np.floor((lo - origin) / cell).astype(np.int64)
    i1 = np.floor((hi - origin) / cell).astype(np.int64)
    span = i1 - i0 + 1
    dim = i1.max(axis=0) + 1
    cell_of, tet_of = [], []
    for dx in range(int(span[:, 0].max())):
        for dy in range(int(span[:, 1].max())):
            for dz in range(int(span[:, 2].max())):
                keep = (dx < span[:, 0]) & (dy < span[:, 1]) & (dz < span[:, 2])
                t = np.flatnonzero(keep)
                c = (((i0[t, 0] + dx) * dim[1] + i0[t, 1] + dy) * dim[2]
                     + i0[t, 2] + dz)
                cell_of.append(c)
                tet_of.append(t)
    cell_of = np.concatenate(cell_of)
    tet_of = np.concatenate(tet_of)
    order = np.argsort(cell_of, kind="stable")
    cell_of, tet_of = cell_of[order], tet_of[order]
    found = []
    k = 1
    while True:
        same = cell_of[:-k] == cell_of[k:] if len(cell_of) > k else None
        if same is None or not same.any():
            break
        found.append(tet_of[:-k][same] * m + tet_of[k:][same])
        k += 1
    if not found:
        return np.empty((0, 2), np.int64)
    key = sorted_unique(np.concatenate(found))
    a, b = key // m, key % m
    a, b = np.minimum(a, b), np.maximum(a, b)
    near = ((lo[a] < hi[b]) & (lo[b] < hi[a])).all(axis=1)
    a, b = a[near], b[near]
    keep = np.empty(len(a), bool)
    for s in range(0, len(a), chunk):
        keep[s:s + chunk] = _sat_overlap(p[a[s:s + chunk]], p[b[s:s + chunk]])
    return np.stack([a[keep], b[keep]], axis=1)


def _sat_axes(pa: np.ndarray, pb: np.ndarray):
    """Yield the face normals and the edge cross products one at a time."""
    for p in (pa, pb):
        for i, j, k in _FACES:
            yield np.cross(p[:, j] - p[:, i], p[:, k] - p[:, i])
    edges_a = [pa[:, j] - pa[:, i] for i, j in _FACE_EDGES]
    edges_b = [pb[:, j] - pb[:, i] for i, j in _FACE_EDGES]
    for ea in edges_a:
        for eb in edges_b:
            yield np.cross(ea, eb)


def _sat_overlap(pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
    """Whether tet pairs ``pa[i]``, ``pb[i]`` overlap in volume (SAT)."""
    # Derive axes from each tet at its own scale, so a small tet's normals
    # remain usable when the other tet is much larger.
    local_tets = []
    for p in (pa, pb):
        local = p - p[:, :1]
        size = np.abs(local).max(axis=(1, 2), keepdims=True)
        local_tets.append(local / np.where(size > 0, size, 1.0))
    origin = pa[:, :1]
    pa, pb = pa - origin, pb - origin
    hi = np.maximum(pa.max(axis=1), pb.max(axis=1))
    lo = np.minimum(pa.min(axis=1), pb.min(axis=1))
    ext = (hi - lo).max(axis=1)
    scale = np.where(ext > 0, ext, 1.0)[:, None, None]
    pa, pb = pa / scale, pb / scale
    overlap = np.ones(len(pa), bool)
    tol = 64.0 * _EPS
    for ax in _sat_axes(*local_tets):
        norm = np.linalg.norm(ax, axis=1)
        # An axis from parallel edges is (nearly) zero: it says nothing.
        ok = norm > 1e-10
        ax = ax / np.where(ok, norm, 1.0)[:, None]
        ra = np.einsum("ijk,ik->ij", pa, ax)
        rb = np.einsum("ijk,ik->ij", pb, ax)
        apart = ((ra.max(axis=1) <= rb.min(axis=1) + tol)
                 | (rb.max(axis=1) <= ra.min(axis=1) + tol))
        overlap &= ~(apart & ok)
        if not overlap.any():
            break
    return overlap


#: The six edges of a tet as local node pairs.
_FACE_EDGES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
