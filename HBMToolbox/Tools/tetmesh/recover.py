"""Boundary-conforming tetrahedralization of a prepared hull (prototype).

:func:`tetrahedralize` fills the volume bounded by a :class:`~.hull.PreparedHull`
with tetrahedra whose boundary is *exactly* the hull's triangles: no triangle
is split, no node is added on the skin, the input points keep their order and
coordinates. Points may only be added in the interior (Steiner points); a
polyhedron such as Schönhardt's cannot be filled without one.

The method, in the order it runs:

1. **Start.** A Delaunay tetrahedralization of the hull points together with
   eight far "box" points (scipy / Qhull). The box closes the mesh: every hull
   triangle then has a tet on both sides, so no triangle sits on the convex
   hull of the point set where it could clash with a coplanar hull facet.
   Qhull on cospherical grids (every cube!) returns zero-volume tets; they are
   found with an exact orientation test and removed again by re-filling the
   tets around one of their edges.
2. **Recovery.** A hull triangle missing in the start mesh is recovered by
   *cavity re-tetrahedralization*: all tets whose faces cross or overlap it are
   deleted, and the hole -- bounded by the faces of the deleted tets that
   border kept tets, plus the missing triangle once from each side, plus every
   already recovered hull triangle that lay inside the hole -- is filled again
   by an advancing front. The front picks for a face the vertex that makes the
   Delaunay-like tet (smallest circumsphere height) and accepts it only if it is
   exactly positive, contains no other front vertex and its new faces do not
   cut the front. Hull triangles that are in the mesh are never given up: they
   are either on the hole's boundary or are re-created as faces of the filling.
   When no vertex of the hole can serve any front face, an interior point is
   inserted (a candidate that passes the same exact tests), as long as the
   budget ``max_steiner`` allows; otherwise :class:`RecoveryError` names the
   shell ids of the triangles still missing.
3. **Classification.** The tets outside are those reached from the box points
   without crossing a hull triangle; the rest is the body. Steiner points that
   ended up outside are dropped.

Flips (2-3, 3-2, edge removal) are not used: the cavity fill covers what they
cover (a 2-2 flip on a cube face is a cavity of two tets) and also the cases
they cannot, at the price of a larger work area per recovered triangle.

Everything geometric is decided by the exact predicates of
:mod:`._recover_predicates`; the result is meant to be checked by
:func:`~.verify.verify_tets`, never by this module's own bookkeeping.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from ._clock import over
from ._recover_predicates import improper, orient, orient_many
from .hull import PreparedHull

__all__ = ["RecoveryError", "TetResult", "tetrahedralize"]

logger = logging.getLogger(__name__)

#: The faces of a tet ``(v0, v1, v2, v3)`` that has positive orientation, each
#: wound so that the fourth vertex lies on the side the right-hand normal points
#: to (looking *into* the tet). The reversed windings are its outward faces.
_INWARD = ((0, 1, 2), (0, 3, 1), (1, 3, 2), (0, 2, 3))

#: Edges of a tet as local index pairs.
_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

#: How many layers of neighbouring tets a hole may be enlarged by before an
#: interior point is inserted instead.
_LAYERS = 2

#: Distance of the far "box" points from the hull, in half-extents of the hull.
_BOX = 3.0


class RecoveryError(RuntimeError):
    """The tetrahedralization could not be completed.

    ``reason`` says why in a sentence (the stage, the budget), ``shell_ids``
    are the ids of the shell elements whose triangles are still missing from
    the mesh (sorted, without duplicates) and ``triangles`` the same as row
    indices into the prepared hull.
    """

    def __init__(self, reason: str, shell_ids=(), triangles=()):
        self.reason = reason
        self.shell_ids = tuple(int(s) for s in shell_ids)
        self.triangles = tuple(int(t) for t in triangles)
        text = reason
        if self.shell_ids:
            shown = ", ".join(str(s) for s in self.shell_ids[:8])
            more = f", ... ({len(self.shell_ids)} in all)" if len(self.shell_ids) > 8 else ""
            text += f" [open shells {shown}{more}]"
        super().__init__(text)


@dataclass
class TetResult:
    """A boundary-conforming tetrahedralization.

    ``points`` begins with the hull points exactly as given (same order, same
    coordinates) followed by the Steiner points; ``tets`` are point indices in
    the LS-DYNA convention (positive ``((p1-p0) x (p2-p0)) . (p3-p0)``);
    ``steiner`` is the number of added points; ``recovered`` and ``required``
    count the hull triangles that are faces of the mesh (all of them on
    success) and that had to be; ``stats`` holds the counters of the run
    (``missing_start``, ``cavities``, ``flat_start`` ...).
    """

    points: np.ndarray
    tets: np.ndarray
    steiner: int
    recovered: int
    required: int
    stats: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# the mesh under construction
# --------------------------------------------------------------------------

def _canon(a: int, b: int, c: int) -> tuple:
    """A triangle's winding with the smallest index first (cyclic normal form)."""
    if a <= b and a <= c:
        return (a, b, c)
    if b <= c:
        return (b, c, a)
    return (c, a, b)


def _inward(t) -> list[tuple]:
    return [(t[i], t[j], t[k]) for i, j, k in _INWARD]


_OUT_OF_TIME = ("the time allowed was over before the start mesh was made "
                "(slow where many nodes lie on regular circles or grids); allow "
                "more, or give the hull fewer elements")


class OutOfTime(RecoveryError):
    """The time allowed was over before the hull's triangles were all in the mesh."""


class _Mesh:
    """Tets by id, with the face and vertex indices recovery needs.

    ``faces`` maps a sorted vertex triple to the ids of the tets that have it,
    ``vtets`` a vertex to its tets. A tet is stored in positive combinatorial
    orientation: valid in the LS-DYNA sense wherever it is not flat.
    """

    def __init__(self, points):
        self.pts = [tuple(float(c) for c in p) for p in points]
        self.tets: dict[int, tuple] = {}
        self.faces: dict[tuple, list[int]] = {}
        self.vtets: dict[int, set] = defaultdict(set)
        self._next = 0
        self._arr = None

    def arr(self) -> np.ndarray:
        if self._arr is None or len(self._arr) != len(self.pts):
            self._arr = np.array(self.pts, dtype=np.float64).reshape(-1, 3)
        return self._arr

    def add_point(self, p) -> int:
        self.pts.append(tuple(float(c) for c in p))
        return len(self.pts) - 1

    def add(self, t) -> int:
        tid = self._next
        self._next += 1
        t = tuple(int(v) for v in t)
        self.tets[tid] = t
        for f in _inward(t):
            self.faces.setdefault(tuple(sorted(f)), []).append(tid)
        for v in t:
            self.vtets[v].add(tid)
        return tid

    def remove(self, tid: int) -> None:
        t = self.tets.pop(tid)
        for f in _inward(t):
            key = tuple(sorted(f))
            lst = self.faces[key]
            lst.remove(tid)
            if not lst:
                del self.faces[key]
        for v in t:
            self.vtets[v].discard(tid)

    def bbox_tets(self, lo: np.ndarray, hi: np.ndarray) -> list[int]:
        """Ids of the tets whose bounding box meets the box ``lo .. hi``."""
        if not self.tets:
            return []
        ids = np.fromiter(self.tets.keys(), dtype=np.int64, count=len(self.tets))
        conn = np.array(list(self.tets.values()), dtype=np.int64)
        p = self.arr()[conn]
        keep = (p.min(axis=1) <= hi).all(axis=1) & (p.max(axis=1) >= lo).all(axis=1)
        return [int(i) for i in ids[keep]]


# --------------------------------------------------------------------------
# the cavity fill
# --------------------------------------------------------------------------

class _Stuck(Exception):
    """The front cannot be advanced (``reason`` says why)."""


_M64 = (1 << 64) - 1

#: The seed of the permutation that orders a cavity's removed tets (see ``_Recovery._refill``).
_CAVITY_SEED = 7


def _seed_state(seed: int) -> list:
    return [((seed * 0x9E3779B97F4A7C15) & _M64) | 1]


def _permutation(state: list, n: int) -> list[int]:
    """A shuffle of ``range(n)`` (Fisher-Yates over xorshift64*; the compiled fill's too)."""
    order = list(range(n))
    s = state[0]
    for i in range(n - 1, 0, -1):
        s ^= s >> 12
        s ^= (s << 25) & _M64
        s ^= s >> 27
        j = ((s * 0x2545F4914F6CDD1D) & _M64) % (i + 1)
        order[i], order[j] = order[j], order[i]
    state[0] = s
    return order


def _dot3(u, v):
    """Dot product over the last axis, summed in a fixed order (no BLAS: the compiled fill
    reproduces these floats bit for bit, which decides ties between candidates)."""
    return u[..., 0] * v[..., 0] + u[..., 1] * v[..., 1] + u[..., 2] * v[..., 2]


def _cross3(u, v):
    return np.stack([u[..., 1] * v[..., 2] - u[..., 2] * v[..., 1],
                     u[..., 2] * v[..., 0] - u[..., 0] * v[..., 2],
                     u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]], axis=-1)


class _Filler:
    """Fill a closed front of oriented faces with tets, by advancing it.

    ``front`` holds triangles wound so that their right-hand normal points into
    the region still to fill. A tet built on a front face removes that face and
    adds its other three faces (wound outward from the tet, i.e. into what is
    left), or removes a front face it coincides with. The region is done when
    the front is empty.
    """

    def __init__(self, rec: _Recovery, faces, *, steiner: bool, mode: str = "small"):
        self.rec = rec
        self.mode = mode
        # an own generator, so that the compiled fill can draw the very same orders
        self.rng = _seed_state(int(mode[4:]) if mode.startswith("rand") else 0)
        self.seq: dict[tuple, int] = {}
        self.counter = 0
        self.mesh = rec.mesh
        self.front: dict[tuple, int] = defaultdict(int)
        for f in faces:
            self.front[_canon(*f)] += 1
            self._stamp(_canon(*f))
        self.steiner = steiner
        self.stuck: set = set()
        self.tets: list[tuple] = []
        self.points: list[int] = []

    # -- helpers -----------------------------------------------------------

    def _stamp(self, key):
        self.counter += 1
        self.seq[key] = self.counter

    def _arrays(self):
        keys = [k for k, c in self.front.items() if c > 0]
        idx = np.array(keys, dtype=np.int64).reshape(-1, 3)
        p = self.mesh.arr()[idx]
        return keys, idx, p.min(axis=1), p.max(axis=1), np.unique(idx)

    def _dec(self, key):
        self.front[key] -= 1
        if self.front[key] == 0:
            del self.front[key]

    def _candidates(self, face, verts: np.ndarray) -> np.ndarray:
        """Vertices on the positive side of ``face``, the Delaunay-like first.

        The tet over a face whose circumsphere contains no other candidate is
        the one whose sphere centre is lowest along the face normal; that height
        orders the candidates (floating point is enough: it only sets the order
        in which exact tests are tried).
        """
        x, y, z = face
        arr = self.mesh.arr()
        sign = orient_many(arr, x, y, z, verts)
        cand = verts[sign > 0]
        if cand.size == 0:
            return cand
        x0 = arr[x]
        a, b = arr[y] - x0, arr[z] - x0
        c = arr[cand] - x0
        axb = _cross3(a, b)
        det = _dot3(c, axb)
        nn = _dot3(axb, axb)
        num = (_dot3(a, a) * _dot3(_cross3(b, c), axb) + _dot3(b, b) * _dot3(_cross3(c, a), axb)
               + _dot3(c, c) * nn)
        with np.errstate(divide="ignore", invalid="ignore"):
            h = num / (2.0 * det * np.sqrt(nn))
        h = np.where(np.isfinite(h), h, np.inf)
        return cand[np.argsort(h, kind="stable")]

    def _check(self, face, w, arrays):
        """The new front bookkeeping for the tet ``face + w``, or ``None``.

        Returns ``(consumed, added)`` -- front keys the tet cancels and the
        triangles (wound outward from the tet) it adds -- if the tet is
        positive, holds no other front vertex, does not cut the front and does
        not duplicate a front face; ``None`` otherwise.
        """
        pts = self.mesh.pts
        x, y, z = face
        if w in face or orient(pts, x, y, z, w) <= 0:
            return None
        keys, idx, lo, hi, verts = arrays
        tet = (x, y, z, w)
        inward = _inward(tet)
        others = verts[~np.isin(verts, tet)]
        if others.size:
            arr = self.mesh.arr()
            inside = np.ones(others.size, dtype=bool)
            for f in inward:
                inside &= orient_many(arr, f[0], f[1], f[2], others) >= 0
            if inside.any():
                return None
        consumed, added = [], []
        for f in inward[1:]:
            key = _canon(*f)
            if self.front.get(key, 0) > 0:
                consumed.append(key)
                continue
            rev = _canon(f[2], f[1], f[0])
            if self.front.get(rev, 0) > 0:
                return None
            added.append((f[2], f[1], f[0]))
        arr = self.mesh.arr()
        for tri in added:
            p = arr[list(tri)]
            near = np.nonzero((lo <= p.max(axis=0)).all(axis=1)
                              & (hi >= p.min(axis=0)).all(axis=1))[0]
            for i in near:
                if improper(pts, tri, tuple(int(v) for v in idx[i])):
                    return None
        return consumed, added

    def _commit(self, face, w, consumed, added):
        self._dec(_canon(*face))
        for key in consumed:
            self._dec(key)
        for tri in added:
            self.front[_canon(*tri)] += 1
            self._stamp(_canon(*tri))
        self.tets.append((face[0], face[1], face[2], w))

    # -- the loop ----------------------------------------------------------

    def run(self) -> list[tuple]:
        """Fill the region; return the new tets (raises :class:`_Stuck`)."""
        limit = 50 * len(self.front) + 2000
        steps = 0
        while self.front:
            steps += 1
            if steps > limit:
                raise _Stuck("no convergence while filling a cavity")
            arrays = self._arrays()
            keys, idx, _, _, verts = arrays
            arr = self.mesh.arr()
            cr = _cross3(arr[idx[:, 1]] - arr[idx[:, 0]], arr[idx[:, 2]] - arr[idx[:, 0]])
            area = np.sqrt(_dot3(cr, cr))
            if self.mode == "small":
                order = np.argsort(area, kind="stable")
            elif self.mode == "large":
                order = np.argsort(-area, kind="stable")
            elif self.mode == "last":
                order = np.argsort([-self.seq.get(k, 0) for k in keys], kind="stable")
            else:
                order = _permutation(self.rng, len(keys))
            # faces that found no tet are tried again only when the others are
            # done: re-testing them after every step would cost more than the
            # whole fill
            fresh = [i for i in order if keys[i] not in self.stuck]
            retry = [i for i in order if keys[i] in self.stuck]
            done = False
            for group in (fresh, retry):
                for i in group:
                    self.rec.in_time()
                    face = keys[i]
                    for w in self._candidates(face, verts):
                        res = self._check(face, int(w), arrays)
                        if res is not None:
                            self._commit(face, int(w), *res)
                            self.stuck.discard(face)
                            done = True
                            break
                    if done:
                        break
                    self.stuck.add(face)
                if done:
                    break
            if not done:
                self._insert_steiner(keys, idx, area, order, arrays)
                self.stuck.clear()
        return self.tets

    def _insert_steiner(self, keys, idx, area, order, arrays):
        """No front vertex serves any face: add an interior point that does."""
        rec = self.rec
        if not self.steiner:
            raise _Stuck("no valid tet for the front and no Steiner point allowed")
        arr = self.mesh.arr()
        centre = np.zeros(3)
        for v in arrays[4]:               # summed one by one: the compiled fill does the same
            centre = centre + arr[v]
        centre = centre / len(arrays[4])
        budget_hit = False
        for i in order:
            face = keys[i]
            f = arr[list(face)]
            fc = (f[0] + f[1] + f[2]) / 3.0
            n = _cross3(f[1] - f[0], f[2] - f[0])
            n = n / np.sqrt(_dot3(n, n))

            def _len(u, v):
                d = u - v
                return float(np.sqrt(_dot3(d, d)))
            h = (_len(f[0], f[1]) + _len(f[1], f[2]) + _len(f[2], f[0])) / 3.0
            spots = [centre, 0.5 * (centre + fc), fc + 0.8 * h * n, fc + 0.4 * h * n,
                     fc + 1.6 * h * n]
            for p in spots:
                w = self.mesh.add_point(p)
                res = self._check(face, w, arrays) if self._side_ok(face, w) else None
                if res is None:
                    self.mesh.pts.pop()
                    self.mesh._arr = None
                    continue
                inside = rec.is_inside(np.asarray(p))
                if not rec.steiner_allowed(inside):
                    budget_hit = True
                    self.mesh.pts.pop()
                    self.mesh._arr = None
                    continue
                rec.steiner_added(inside)
                self.points.append(w)
                self._commit(face, w, *res)
                return
        if budget_hit:
            raise _Stuck("the Steiner point budget is exhausted")
        raise _Stuck("no interior point found that serves a front face")

    def _side_ok(self, face, w) -> bool:
        return orient(self.mesh.pts, face[0], face[1], face[2], w) > 0


# --------------------------------------------------------------------------
# the recovery driver
# --------------------------------------------------------------------------

class _Recovery:
    """State of one :func:`tetrahedralize` run."""

    def __init__(self, prep: PreparedHull, max_steiner, seeds=None, deadline=None):
        #: ``time.perf_counter()`` after which :meth:`in_time` raises (None: never).
        self.deadline = deadline
        self.prep = prep
        self.n = len(prep.points)
        self.seeds = (np.empty((0, 3)) if seeds is None
                      else np.asarray(seeds, dtype=np.float64).reshape(-1, 3))
        self.tri = np.asarray(prep.tri_index, dtype=np.int64).reshape(-1, 3)
        self.max_steiner = max_steiner
        self.stats = defaultdict(int)
        self.hull_oriented = {tuple(sorted(int(v) for v in t)): tuple(int(v) for v in t)
                              for t in self.tri}
        self.steiner_inside = 0
        self.steiner_outside = 0
        self.inside_cache: dict = {}

    # -- Steiner accounting ------------------------------------------------

    def in_time(self) -> None:
        if over(self.deadline):
            raise OutOfTime(_OUT_OF_TIME)

    def is_inside(self, p: np.ndarray) -> bool:
        """Is the point inside the hull? Crossing parity of a fixed skew ray."""
        tri = self.mesh_points[self.tri]
        d = np.array([0.3713, 0.5241, 0.7655])
        d /= np.linalg.norm(d)
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        e1, e2 = b - a, c - a
        pv = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, pv)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / det
            tv = p - a
            u = np.einsum("ij,ij->i", tv, pv) * inv
            qv = np.cross(tv, e1)
            v = (qv @ d) * inv
            t = np.einsum("ij,ij->i", e2, qv) * inv
        hit = (np.abs(det) > 1e-14) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        return bool(hit.sum() % 2)

    def steiner_allowed(self, inside: bool) -> bool:
        if inside:
            return self.max_steiner is None or self.steiner_inside < self.max_steiner
        return self.steiner_outside < 10 * self.n + 100

    def steiner_added(self, inside: bool) -> None:
        if inside:
            self.steiner_inside += 1
        else:
            self.steiner_outside += 1
        self.stats["steiner_inserted"] += 1

    # -- start -------------------------------------------------------------

    def start_arrays(self):
        """The points of the start mesh (hull, seeds, box) and its Delaunay simplices."""
        from scipy.spatial import Delaunay

        pts = np.asarray(self.prep.points, dtype=np.float64).reshape(-1, 3)
        self.mesh_points = pts
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        centre, half = 0.5 * (lo + hi), 0.5 * float((hi - lo).max())
        if half <= 0:
            raise RecoveryError("the hull has no extent")
        rng = np.random.default_rng(12345)
        corners = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)],
                           dtype=float)
        # a generic box: no two of its faces are exactly coplanar-cocircular
        box = centre + _BOX * half * (corners + 0.07 * rng.standard_normal(corners.shape))
        allp = np.vstack([pts, self.seeds, box])
        first_box = self.n + len(self.seeds)
        self.box = set(range(first_box, first_box + 8))
        self.first_box = first_box
        simp = Delaunay(allp).simplices.astype(np.int64)
        # a seed Qhull leaves out (a duplicate) is harmless; a hull point is not
        unused = sorted((set(range(self.n)) | self.box) - set(simp.ravel().tolist()))
        if unused:
            raise RecoveryError(f"Delaunay start dropped {len(unused)} point(s): "
                                f"{unused[:6]}")
        return allp, simp

    def start(self):
        allp, simp = self.start_arrays()
        self.mesh = _Mesh(allp)
        self.stats["tets_start"] = len(simp)
        self._load(simp)

    def _load(self, simp: np.ndarray) -> None:
        """Orient the Qhull tets; tets of volume zero get their sense from neighbours."""
        pts = self.mesh.pts
        sign = np.array([orient(pts, *map(int, s)) for s in simp])
        tets = [list(map(int, s)) for s in simp]
        for t, s in zip(tets, sign, strict=True):
            if s < 0:
                t[2], t[3] = t[3], t[2]
        flat = [i for i in range(len(tets)) if sign[i] == 0]
        self.stats["flat_start"] = len(flat)
        if flat:
            self._orient_flat(tets, set(flat))
        for t in tets:
            self.mesh.add(t)
        self._check_closed()
        self._repair_flat()

    @staticmethod
    def _orient_flat(tets, flat: set) -> None:
        """Give every zero-volume tet the sense that glues to its neighbours."""
        owner: dict = defaultdict(list)
        for i, t in enumerate(tets):
            for f in _inward(t):
                owner[tuple(sorted(f))].append(i)
        todo = set(flat)
        known = set(range(len(tets))) - flat
        queue = list(known)
        while queue and todo:
            i = queue.pop()
            for f in _inward(tets[i]):
                for j in owner[tuple(sorted(f))]:
                    if j not in todo:
                        continue
                    # the neighbour must walk this face the other way round: its
                    # *inward* face equals this tet's *outward* one
                    want = _canon(f[2], f[1], f[0])
                    t = tets[j]
                    if not any(_canon(*g) == want for g in _inward(t)):
                        t[2], t[3] = t[3], t[2]
                        if not any(_canon(*g) == want for g in _inward(t)):
                            raise RecoveryError("Delaunay start is not a consistent complex")
                    todo.discard(j)
                    queue.append(j)
        if todo:
            raise RecoveryError("Delaunay start has zero-volume tets without neighbours")

    def _check_closed(self) -> None:
        oriented: dict = defaultdict(int)
        for t in self.mesh.tets.values():
            for f in _inward(t):
                oriented[_canon(*f)] += 1
        for key, c in oriented.items():
            rev = _canon(key[2], key[1], key[0])
            if oriented.get(rev, 0) != c and not self._is_boundary(key):
                raise RecoveryError("Delaunay start has a face without a partner")

    def _is_boundary(self, key) -> bool:
        return all(v in self.box for v in key)

    def _repair_flat(self) -> None:
        """Replace every zero-volume tet by re-filling the tets around an edge of it."""
        mesh, pts = self.mesh, self.mesh.pts
        for _ in range(10 * len(mesh.tets) + 10):
            flat = [tid for tid, t in mesh.tets.items() if orient(pts, *t) == 0]
            if not flat:
                return
            tid = flat[0]
            t = mesh.tets[tid]
            edges = sorted((tuple(sorted((t[i], t[j]))) for i, j in _EDGES),
                           key=lambda e: len(mesh.vtets[e[0]] & mesh.vtets[e[1]]))
            for u, v in edges:
                ring = mesh.vtets[u] & mesh.vtets[v]
                if self._refill(ring, [], steiner=False):
                    self.stats["flat_repaired"] += 1
                    break
            else:
                raise RecoveryError("could not remove a zero-volume tet of the start mesh")
        raise RecoveryError("zero-volume tets of the start mesh keep coming back")

    # -- cavities ----------------------------------------------------------

    def _refill(self, removed, extra_front, *, steiner: bool) -> bool:
        """Delete the tets ``removed`` and fill the hole with ``extra_front`` inside.

        Returns ``False`` and leaves the mesh untouched if the hole cannot be
        filled: without added points when ``steiner`` is false (in several
        orders of the front), with them when it is true.
        """
        mesh = self.mesh
        # the front's order is fixed by the ids alone: the sorted ids, shuffled by the permutation
        # of the cavity's size that the compiled recovery draws too. It decides which of several
        # equal fills is found. Shuffled (seeds 1, 2, 3 and 7 alike), the gap hull of the tests
        # reaches 7 deg with either refinement; plainly sorted, the Python refinement stops at 6.7
        removed = sorted(set(removed))
        removed = [removed[i] for i in _permutation(_seed_state(_CAVITY_SEED), len(removed))]
        count: dict = defaultdict(int)
        front = []
        for tid in removed:
            for f in _inward(mesh.tets[tid]):
                count[tuple(sorted(f))] += 1
        for tid in removed:
            for f in _inward(mesh.tets[tid]):
                key = tuple(sorted(f))
                if count[key] == 1:
                    front.append(f)
                elif count[key] == 2 and key in self.hull_oriented:
                    # a recovered hull triangle inside the hole: it stays a face
                    # of the filling, once from each side
                    front.append(f)
        front.extend(extra_front)
        npts = len(mesh.pts)
        counters = (self.steiner_inside, self.steiner_outside)
        # Without an added point first, in several front orders (a dead end of
        # one order is often no dead end of another); a Steiner point only when
        # every order fails.
        if steiner:
            plans = [("small", True)]
        else:
            plans = [(m, False) for m in ("small", "last", "rand1")]
        new = None
        for mode, allow in plans:
            filler = _Filler(self, front, steiner=allow, mode=mode)
            try:
                new = filler.run()
                break
            except _Stuck as err:
                del mesh.pts[npts:]
                mesh._arr = None
                self.last_reason = str(err)
                self.steiner_inside, self.steiner_outside = counters
        if new is None:
            return False
        for tid in removed:
            mesh.remove(tid)
        for t in new:
            mesh.add(t)
        return True

    def missing(self) -> list[int]:
        faces = self.mesh.faces
        return [i for i, t in enumerate(self.tri)
                if tuple(sorted(int(v) for v in t)) not in faces]

    def _hit(self, t) -> set:
        """Ids of the tets that must go for the triangle ``t`` to become a face."""
        mesh = self.mesh
        p = mesh.arr()[list(t)]
        cand = mesh.bbox_tets(p.min(axis=0), p.max(axis=0))
        return {tid for tid in cand
                if any(improper(mesh.pts, f, t) for f in _inward(mesh.tets[tid]))}

    def _grow(self, tets, layers: int) -> set:
        """``tets`` plus the tets around them, ``layers`` times over.

        A hole bounded by the neighbours as they happen to be may have no fill
        without an added point although a larger one has (a prism whose three
        side diagonals chase each other round cannot be split, a cube with the
        same diagonals can be, through the tets next door).
        """
        out = set(tets)
        for _ in range(layers):
            for tid in list(out):
                for f in _inward(self.mesh.tets[tid]):
                    out.update(self.mesh.faces[tuple(sorted(f))])
        return out

    def recover(self) -> None:
        """Recover every missing hull triangle, interfering ones together.

        Triangles that would delete a common tet (two diagonals of one cube
        face, the faces around a reflex edge) are recovered in one cavity: the
        hole then has all of them as constraints at once and the fill does not
        have to invent the faces between them.
        """
        mesh = self.mesh
        todo = self.missing()
        self.stats["missing_start"] = len(todo)
        for i in todo:
            t = tuple(int(v) for v in self.tri[i])
            if tuple(sorted(t)) in mesh.faces:
                continue
            hit = self._hit(t)
            if not hit:
                raise RecoveryError("missing triangle crosses no tet", self._shells([i]), [i])
            group = [i]
            grown = True
            while grown:
                grown = False
                for j in self.missing():
                    if j in group:
                        continue
                    hj = self._hit(tuple(int(v) for v in self.tri[j]))
                    if hj & hit:
                        hit |= hj
                        group.append(j)
                        grown = True
            self.stats["cavities"] += 1
            self.stats["cavity_tets"] += len(hit)
            self.stats["group_max"] = max(self.stats["group_max"], len(group))

            def both(rows):
                out = []
                for r in rows:
                    u = tuple(int(v) for v in self.tri[r])
                    out += [u, (u[2], u[1], u[0])]
                return out
            single = self._hit(t) if len(group) > 1 else hit
            attempts = [(group, hit, 0, False)]
            if len(group) > 1:
                attempts.append(([i], single, 0, False))
            attempts += [(group, hit, k, False) for k in range(1, _LAYERS + 1)]
            attempts.append((group, hit, 0, True))
            for rows, tets, layers, steiner in attempts:
                if self._refill(self._grow(tets, layers), both(rows), steiner=steiner):
                    if layers:
                        self.stats["grown"] += 1
                    break
            else:
                open_ = self.missing()
                raise RecoveryError(
                    f"hull triangle {i} could not be recovered: {self.last_reason}",
                    self._shells(open_), open_)

    def _shells(self, rows) -> list[int]:
        return sorted({int(self.prep.shell_ids[r]) for r in rows})

    # -- classification ----------------------------------------------------

    def classify(self) -> list[tuple]:
        """The tets inside the hull, reached from no box point without a hull face."""
        mesh = self.mesh
        hull = set(self.hull_oriented)
        outside = {tid for tid, t in mesh.tets.items() if any(v in self.box for v in t)}
        queue = list(outside)
        while queue:
            tid = queue.pop()
            for f in _inward(mesh.tets[tid]):
                key = tuple(sorted(f))
                if key in hull:
                    continue
                for other in mesh.faces[key]:
                    if other not in outside:
                        outside.add(other)
                        queue.append(other)
        return [mesh.tets[tid] for tid in sorted(mesh.tets) if tid not in outside]


# --------------------------------------------------------------------------
# the two implementations
# --------------------------------------------------------------------------

@dataclass
class _Done:
    """What an implementation hands to :func:`tetrahedralize`: the mesh after recovery."""

    points: np.ndarray        # every point of the mesh: hull, seeds, box, added
    inside: np.ndarray        # (k, 4) the tets inside the hull
    stats: dict
    steiner_outside: int
    missing: int              # hull triangles still not faces
    box: set


def _attempt_python(prepared: PreparedHull, max_steiner, seeds, deadline) -> _Done:
    rec = _Recovery(prepared, max_steiner, seeds, deadline)
    rec.start()
    rec.recover()
    inside = rec.classify()
    return _Done(np.array(rec.mesh.pts, dtype=np.float64).reshape(-1, 3),
                 np.array(inside, dtype=np.int64).reshape(-1, 4), dict(rec.stats),
                 rec.steiner_outside, len(rec.missing()), rec.box)


def _rust_module():
    """The compiled extension if it has the recovery, else ``None``."""
    try:
        from HBMToolbox.DynaParser import _dynaparser_rs as mod
    except ImportError:
        return None
    return mod if hasattr(mod, "recover_tets") else None


def _backend(backend: str | None):
    """The extension module to recover with, or ``None`` for the Python implementation."""
    if backend not in (None, "python", "rust", "rust:strict"):
        raise ValueError(f"unknown backend {backend!r} (None, 'python', 'rust', 'rust:strict')")
    if backend == "python":
        return None
    mod = _rust_module()
    if backend == "rust:strict" and mod is None:
        raise RuntimeError("the compiled boundary recovery is not available "
                           "(build it with DynaParser/_rust/build.sh)")
    return mod


def _attempt_rust(rs, prepared: PreparedHull, max_steiner, seeds, deadline) -> _Done:
    """:func:`_attempt_python` by the compiled implementation (the Delaunay start stays here)."""
    rec = _Recovery(prepared, max_steiner, seeds, deadline)
    allp, simp = rec.start_arrays()
    tri = np.ascontiguousarray(rec.tri, dtype=np.int64)

    def tick() -> bool:
        return over(deadline)

    status, pts, inside, stats, steiner_outside, reason, rows = rs.recover_tets(
        np.ascontiguousarray(allp, dtype=np.float64), rec.n, rec.first_box,
        np.ascontiguousarray(simp, dtype=np.int64), tri, tick,
        max_steiner=None if max_steiner is None else int(max_steiner))
    if status == "time":
        raise OutOfTime(_OUT_OF_TIME)
    if status == "error":
        raise RecoveryError(reason, rec._shells(rows) if len(rows) else (), rows)
    stats = dict(stats)
    stats["backend"] = "rust"
    return _Done(pts, inside, stats, int(steiner_outside), 0, rec.box)


def tetrahedralize(prepared: PreparedHull, *, max_steiner: int | None = None,
                   check: bool = False, seeds=None,
                   max_seconds: float | None = None, backend: str | None = None) -> TetResult:
    """Fill the volume of ``prepared`` with tets that conform to its triangles.

    ``max_steiner`` caps the number of interior points that may be added (``None``
    for no cap, ``0`` for none at all): a hull that needs more raises
    :class:`RecoveryError` with the shell ids of the triangles left open. With
    ``check=True`` the result is run through :func:`~.verify.verify_tets` and a
    failed check raises :class:`RecoveryError` too -- a safety net, not a
    substitute for verifying the result independently. ``seeds`` ``(m, 3)`` are
    interior points that join the Delaunay start (see
    :func:`~._offset_seed.offset_seeds`): they come back after the hull points
    as part of the ``steiner`` points (each one that the mesh uses), and they
    do not count against ``max_steiner``. If the recovery fails with them, it
    is run again without (``stats["seeds_rejected"]`` says how many were left out).
    After ``max_seconds`` it gives up with :class:`OutOfTime`: a start mesh that is
    half done is no mesh.

    ``backend`` chooses the implementation: ``None`` the compiled one when the extension has
    it and Python otherwise, ``"python"`` the Python one (the reference), ``"rust"`` like
    ``None``, ``"rust:strict"`` the compiled one or an error. Short of ``"rust:strict"``, a
    fault in the compiled code (a Rust panic) is logged and the run is done again in Python;
    an exception raised by the caller's progress (a cancel) is passed on. The two follow the
    same algorithm but do not give bit-identical meshes (the Delaunay start is the same; the
    order of equal candidates in a cavity fill and its random order differ);
    ``stats["backend"]`` is ``"rust"`` for the compiled one.
    """
    t0 = time.perf_counter()
    deadline = None if max_seconds is None else t0 + max_seconds
    rs = _backend(backend)

    def attempt(seeds_) -> _Done:
        nonlocal rs
        if rs is not None:
            try:
                return _attempt_rust(rs, prepared, max_steiner, seeds_, deadline)
            except BaseException as exc:
                # a Rust panic is a BaseException; a cancel raised by the progress or a strict
                # run is not swallowed
                if type(exc).__name__ != "PanicException" or backend == "rust:strict":
                    raise
                logger.warning("compiled boundary recovery failed (%s); recovering in Python",
                               exc)
                rs = None
        return _attempt_python(prepared, max_steiner, seeds_, deadline)

    n_seeds = 0 if seeds is None else len(np.asarray(seeds).reshape(-1, 3))
    rejected = 0
    try:
        done = attempt(seeds)
    except RecoveryError as exc:
        if not n_seeds or isinstance(exc, OutOfTime):
            raise
        # seeds are a help, never a requirement: without them the hull alone decides
        rejected = n_seeds
        done = attempt(None)
    n = len(prepared.points)
    used = np.unique(done.inside)
    if used.size < n or (n and not np.array_equal(used[:n], np.arange(n))):
        lost = sorted(set(range(n)) - set(used.tolist()))
        raise RecoveryError(f"{len(lost)} hull point(s) are not part of the volume: "
                            f"{lost[:6]}", ())
    is_box = np.zeros(len(done.points), dtype=bool)
    is_box[sorted(done.box)] = True
    kept = used[(used >= n) & ~is_box[used]]
    remap = np.arange(len(done.points), dtype=np.int64)
    remap[kept] = n + np.arange(len(kept))
    tets = remap[done.inside].reshape(-1, 4)
    points = np.vstack([np.asarray(prepared.points, dtype=np.float64).reshape(-1, 3),
                        done.points[kept].reshape(-1, 3)])
    tri = np.asarray(prepared.tri_index, dtype=np.int64).reshape(-1, 3)
    stats = dict(done.stats)
    stats["steiner_outside_dropped"] = done.steiner_outside
    stats["seeds_rejected"] = rejected
    stats["seconds"] = time.perf_counter() - t0
    result = TetResult(points=points, tets=tets, steiner=len(kept),
                       recovered=len(tri) - done.missing, required=len(tri), stats=stats)
    if check:
        from .verify import verify_tets

        rep = verify_tets(tri, points, tets,
                          boundary_coords=np.asarray(prepared.points)[np.unique(tri)])
        if not rep.ok:
            raise RecoveryError("the result fails verification:\n" + rep.text())
    return result
