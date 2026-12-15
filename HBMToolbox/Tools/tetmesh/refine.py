"""Size and quality refinement of a boundary-conforming tet mesh.

:func:`refine` takes the :class:`~.hull.PreparedHull` and the
:class:`~.recover.TetResult` of :func:`~.recover.tetrahedralize` and improves the
mesh without ever touching the hull: its triangles stay faces of the mesh, its
points keep their coordinates and their place at the start of the point list,
and no point is added on the skin (the plan forbids splitting shells). Only
interior points are inserted, moved, merged away and, by the flips, left unused.

The aim is the two limits the user states: no free tet above ``max_volume`` and
none with a smallest dihedral angle below ``min_dihedral``. (An earlier version
steered by the radius-edge ratio and judged every insertion by a ratio guard;
most insertions were refused and a flat tet, whose circumsphere is meaningless,
was never cured. Shape is now judged by the angle alone.) The phases:

1. **Improvement** (:mod:`._refine_improve`, :mod:`._refine_cavity`). Every move
   is accepted only if the smallest dihedral angle among the tets it touches
   strictly rises, and every new tet is exactly positive, so the sorted list of
   angles of the mesh improves lexicographically. In the order tried for a bad
   tet: edge removal (at its smallest and its flattest angles), 2 -> 3 flips,
   smoothing of its free nodes (max-min optimisation by linear programming),
   collapsing a free node into a neighbour, then the moves that need room:
   a *wedge* node (a flat tet's flattest edge is divided by a node below it,
   then flips and edge removals repair around it, the whole compound move
   undone by the mesh's journal if the angle did not rise), re-triangulating
   a cavity of up to 24 tets by the Delaunay mesh of its nodes, a node at the
   ideal apex over a face, and a node placed in a star-shaped cavity by
   max-min optimisation. The first three are cheap and run on every pass; the
   rest only for tets the cheap ones left under the limit and once per
   neighbourhood (a memo keyed to what changed around the tet).
2. **Size.** A *sizing function* starts at the mean edge length of the hull
   triangles at each hull node and grows inward with rate ``growth`` per unit
   of distance (``s(x) = min_v h_v + (growth - 1) |x - v|``), capped by the
   edge of a regular tet of volume ``max_volume``. A tet is too big when its
   volume exceeds ``volume_factor`` regular tets of the local size or
   ``max_volume``. It is split by the best of: its circumcentre (if it is a tet
   of reasonable shape), the midpoints of its three longest splittable edges;
   best means the largest smallest dihedral angle of the tets created, and a
   split that would leave less than ``split_floor`` times the angle limit
   (or less than 0.7 of what the cavity had) is refused. There is no spacing
   or ratio guard: a node too near another makes thin tets, which the angle
   test refuses. The insertion runs in waves; the tets a wave creates are
   improved before the next judges them.
0. **Offset seeds** (:func:`mesh_hull`, :mod:`._offset_seed`). Before the
   recovery, one point per hull node is put about half a local edge length
   under the skin (rules for thin regions, sharp edges, spacing and a safety
   fallback in that module), and joins the Delaunay start. Tets of four hull
   nodes across nearly flat skin, which none of the moves below can cure, then
   do not form. On the anatomical parts measured this was the difference
   between 10 deg reached in seconds and 3 to 8 deg left.
3. An optional **seed** lattice (:mod:`._refine_seed`, ``Tuning.seed``) fills the
   interior before anything else; it did not pay off on the test hulls and is
   off by default.

Which tets below ``min_dihedral`` are the hull's doing, not the mesher's, is
decided by :func:`~.verify.constrained_tets` -- the same rule the independent
verifier applies; the improvement phase leaves those alone and the result
reports them separately with the shell ids that cause them.

The run stops with one of four reasons (``RefineResult.stop_reason``):
``"converged"`` (nothing is oversized and no free tet is below the angle
limit), ``"point_budget"`` (``max_points`` interior points were added),
``"no_progress"`` (the remaining bad tets could not be improved by any move) or
``"time_limit"`` (``max_seconds``).

**Two implementations.** The code of this module and of ``_refine_*.py`` / ``_quality.py`` is
the reference. The same algorithm is compiled in the Rust extension (``DynaParser/_rust/src/
tetmesh``, entry point ``refine_tets``) and used by default when the extension is built
(``backend`` of :func:`refine` and :func:`mesh_hull`). The compiled one differs in what the
Python one leaves to chance (the order of equal candidates, the linear-programme solver, the
Delaunay mesh of a cavity), in not letting a merging move create a tet above ``max_volume``
that the tets it replaces did not have, and in repeating a run that ends in ``no_progress``
with another order (``Tuning.restarts``). The surface remeshing, the offset seeds and the
boundary recovery are Python in both.
"""

from __future__ import annotations

import heapq
import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np

from ._clock import over, phase
from ._offset_seed import offset_seeds
from ._quality import tet_min_dihedral
from ._recover_predicates import orient_pts
from ._refine_cavity import (
    MIN_GAIN,
    best_collapse,
    grow_cavity,
    insert_apex,
    insert_in_cavity,
    insert_remeshed,
    remesh_cavity,
    star_cavity,
    star_min,
)
from ._refine_improve import (
    edge_removal,
    edge_ring,
    face_flip,
    smooth_vertex,
    tet_edges,
    tet_faces,
)
from ._refine_mesh import Mesh, tet_info
from ._refine_seed import seed_points
from .hull import PreparedHull
from .recover import TetResult, tetrahedralize
from .verify import _PAIR_EDGE, ConstrainedTets, constrained_tets, dihedral_table

logger = logging.getLogger(__name__)

__all__ = ["RefineResult", "Tuning", "mesh_hull", "refine"]

@dataclass(frozen=True)
class Tuning:
    """The heuristic constants of the refinement, gathered so that they can be varied.

    ``volume_factor``: a tet is too big for the sizing field when its volume
    exceeds this multiple of the volume of a regular tet of the local size
    ``s`` (2.25 equals an edge of 1.31 s on a regular tet, the former
    circumradius test of 0.8 s). Volume rather than edge length, because a flat
    sliver with long edges has no volume to cut and would be split over and
    over for nothing. ``split_floor``: a point inserted for size may leave
    tets with a smallest dihedral angle of at least this fraction of the angle
    limit (or what the cavity had, if that was lower); the improvement phase
    takes over from there. ``goal``: tets up to this multiple of the angle
    limit are worked on, so that the result does not sit exactly on the limit.
    ``cavity_levels``: the sizes of the cavities tried for a node placed to
    raise a tet's angle (face neighbours, theirs, ...). ``rounds``: waves
    of insertion for size, each followed by improvement. ``deep_early``: allow the
    expensive moves (new nodes, cavities) in those early passes too.
    ``remesh_recover``: where the Delaunay mesh of a cavity misses a boundary
    triangle, let the mesher's recovery fill the cavity (about a hundred times
    slower per attempt; on the calcaneus it halves the free tets left below the
    limit at three times the run time). ``seed``: start by
    filling the interior with a lattice of points (:mod:`._refine_seed`).
    ``offset``: used by :func:`mesh_hull` only (:func:`refine` takes an
    existing mesh): when positive, an offset layer of seeds under the skin
    (:mod:`._offset_seed`: depth ``offset`` local edge lengths, one seed per hull
    node, or per triangle with ``offset_mode="face"``; ``offset_clear``,
    ``offset_gap``, ``offset_min_depth`` and ``offset_min_thickness`` are its safety
    constants) joins the
    hull nodes in the Delaunay start, which keeps the flat tets of four hull
    nodes from forming at all. Inserted after the recovery instead, the same
    points did much worse (they swallow only the flat tets whose circumspheres
    they happen to lie in). ``offset=0`` switches the layer off.
    ``core``: also :func:`mesh_hull` only: when positive, a *length*; the start gets a
    lattice of points so far apart inside the offset layer too (:mod:`._refine_seed`),
    shaken a little. For a mesh of one size throughout: splitting the long tets of an
    empty interior until they are small takes far longer and leaves some.
    ``restarts``, ``restart_budget``: the compiled implementation only. Where a run ends with
    ``no_progress`` (the moves are stuck, which on the hard hulls depends on the order the bad
    tets were taken in), it is repeated from the start mesh up to ``restarts`` times with the
    order of near-equal tets changed, and the best result is kept; this costs as much as the
    first run each time, so it is not done when that took more than ``restart_budget`` seconds.
    """

    volume_factor: float = 2.25
    split_floor: float = 0.3
    goal: float = 1.1
    cavity_levels: tuple = (1, 2, 3)
    rounds: int = 12
    seed: bool = False
    deep_early: bool = True
    remesh_recover: bool = False
    seed_spacing: float = 0.85
    seed_skin: float = 0.6
    seed_gap: float = 0.7
    offset: float = 0.5
    offset_mode: str = "node"
    offset_clear: float = 0.7
    offset_gap: float = 0.5
    offset_min_depth: float = 0.75
    offset_min_thickness: float = 1.0
    core: float = 0.0
    restarts: int = 6
    restart_budget: float = 20.0


@dataclass
class RefineResult:
    """A refined mesh with its figures.

    ``points`` begins with the input points exactly as given (hull points, then
    any Steiner points of the recovery) followed by the points added here;
    ``tets`` are point indices in the LS-DYNA convention. ``added`` is the
    number of points this run added. The angle figures are in degrees and
    separate the tets the hull forces (``constrained``) from the free ones;
    ``free_below`` counts free tets still below ``min_dihedral`` (zero when the
    mesh meets the limit), ``oversized`` the tets above ``max_volume``.
    ``constrained`` carries the forced tets with their causing shell ids.
    ``stop_reason`` is one of ``converged``, ``point_budget``, ``no_progress``,
    ``time_limit`` and ``message`` says in a sentence what is left.
    """

    points: np.ndarray
    tets: np.ndarray
    added: int
    min_dihedral: float
    max_dihedral: float
    min_dihedral_free: float
    max_dihedral_free: float
    min_dihedral_constrained: float
    max_dihedral_constrained: float
    max_volume: float
    free_below: int
    oversized: int
    constrained: ConstrainedTets
    stop_reason: str
    message: str
    seconds: float
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Every free tet meets the angle limit and none is above the volume limit."""
        return self.free_below == 0 and self.oversized == 0


class _Sizing:
    """The sizing field: hull edge length growing inward, capped by the volume."""

    def __init__(self, points: np.ndarray, tri: np.ndarray, growth: float, max_volume):
        from scipy.spatial import cKDTree

        ids = np.unique(tri)
        total = np.zeros(len(points))
        count = np.zeros(len(points))
        for i, j in ((0, 1), (1, 2), (2, 0)):
            length = np.linalg.norm(points[tri[:, i]] - points[tri[:, j]], axis=1)
            for col in (i, j):
                np.add.at(total, tri[:, col], length)
                np.add.at(count, tri[:, col], 1.0)
        self.h = total[ids] / count[ids]
        self.tree = cKDTree(points[ids])
        self.k = min(12, len(ids))
        self.g = max(growth - 1.0, 0.0)
        self.cap = (math.inf if max_volume is None
                    else (6.0 * math.sqrt(2.0) * max_volume) ** (1 / 3))

    def at(self, p) -> float:
        d, i = self.tree.query(p, k=self.k)
        d, i = np.atleast_1d(d), np.atleast_1d(i)
        return float(min(self.cap, (self.h[i] + self.g * d).min()))

    def at_many(self, pts: np.ndarray) -> np.ndarray:
        """The field at each of ``pts`` ``(m, 3)``."""
        d, i = self.tree.query(pts, k=self.k)
        d, i = d.reshape(len(pts), -1), i.reshape(len(pts), -1)
        return np.minimum(self.cap, (self.h[i] + self.g * d).min(axis=1))


class _Refiner:
    """State of one :func:`refine` run."""

    def __init__(self, prep: PreparedHull, res: TetResult, *, max_volume, min_dihedral,
                 radius_edge, growth, max_points, max_seconds, tuning: Tuning):
        self.prep = prep
        self.tri = np.asarray(prep.tri_index, dtype=np.int64).reshape(-1, 3)
        self.mesh = Mesh(res.points, res.tets)
        self.n_input = len(res.points)
        self.fixed = np.zeros(self.n_input, bool)
        self.fixed[:len(prep.points)] = True
        self.fixed[self.tri.ravel()] = True
        self.max_volume = max_volume
        self.limit = float(min_dihedral)
        self.rho_max = float(radius_edge)
        self.max_points = max_points
        self.tune = tuning
        self.deadline = None if max_seconds is None else time.perf_counter() + max_seconds
        pts = np.asarray(prep.points, dtype=np.float64).reshape(-1, 3)
        self.size = _Sizing(pts, self.tri, growth, max_volume)
        # the edges of hull triangles can never be split
        self.hull_edges = {(min(a, b), max(a, b)) for t in self.tri.tolist()
                           for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
        self.stats = {"inserted": 0, "unrefined": 0, "edge_removals": 0, "face_flips": 0,
                      "smoothed": 0, "sweeps": 0, "collapses": 0, "cavity_tries": 0,
                      "cavity_inserts": 0, "size_inserts": 0}
        self.smooth_memo: dict = {}
        self.remesh_memo: set = set()
        self.deep = True
        self.failed: set = set()
        self.reach: dict = {}
        self.stop = None

    # -- helpers ------------------------------------------------------------

    def out_of_time(self) -> bool:
        return over(self.deadline)

    def hull_edge(self, u: int, v: int) -> bool:
        """Is edge ``u v`` an edge of a hull triangle (it cannot be split)?"""
        return (u, v) in self.hull_edges if u < v else (v, u) in self.hull_edges

    def interior_edges(self, t):
        """The edges of tet ``t`` that may be split, longest first, as ``(length, u, v)``."""
        pl = self.mesh.pl
        return sorted(((math.dist(pl[t[i]], pl[t[j]]), t[i], t[j])
                       for i in range(4) for j in range(i + 1, 4)
                       if not self.hull_edge(t[i], t[j])), reverse=True)

    def badness_of(self, t, info) -> float:
        """How far past its size limits a tet is: above 1 means it is to be split.

        The limits are the volume cap and the sizing field (volume against
        ``volume_factor`` times that of a regular tet of the local size at the
        centroid). Shape is not judged here: a tet that is badly shaped but not
        too big is the business of the improvement phase, whose figure of merit
        is the dihedral angle the user asked for.
        """
        vol = info[5]
        b = 0.0 if self.max_volume is None else vol / self.max_volume
        pl = self.mesh.pl
        g = [sum(pl[v][m] for v in t) / 4.0 for m in range(3)]
        s = self.size.at(g)
        return max(b, vol * 6.0 * math.sqrt(2.0) / (self.tune.volume_factor * s ** 3))

    def badness(self, tid: int) -> float:
        return self.badness_of(self.mesh.tets[tid], self.mesh.info[tid])

    # -- phase 1: insertion for size ------------------------------------------

    def reject(self, why: str) -> None:
        self.stats["rejected_" + why] = self.stats.get("rejected_" + why, 0) + 1

    def candidate(self, how, tid: int, floor: float):
        """Build the insertion ``how`` for tet ``tid`` without committing it.

        Returns ``(angle, cav, new, infos, p)`` -- the smallest dihedral angle
        among the new tets, the tets to remove, the tets to add with their
        infos and the point -- or ``(why, ...)`` with a string reason of
        refusal (``"cavity"``: no valid cavity, ``"volume"``: a new tet is not
        positive or the volumes do not add up, ``"angle"``: the new tets are
        worse than ``floor``). The point is appended to the mesh only while the
        tets are measured and is gone again on return; it has index
        ``len(mesh.pl)``, which the new tets use, so committing a candidate is
        adding the point again.
        """
        mesh = self.mesh
        pl = mesh.pl
        idx = len(pl)
        if how[0] == "point":
            p = how[1]
            got = mesh.cavity(p, tid)
            if got is None:
                return "cavity", None, None, None, None
            cav, boundary = got
            new = [(f[0], f[1], f[2], idx) for f in boundary]
        else:
            got = edge_ring(mesh, how[1], how[2], 40)
            if got is None:
                return "cavity", None, None, None, None
            cav = got[0]
            p = tuple((pl[how[1]][m] + pl[how[2]][m]) / 2.0 for m in range(3))
            new = []
            for c in cav:
                old = mesh.tets[c]
                new.append(tuple(idx if w == how[1] else w for w in old))
                new.append(tuple(idx if w == how[2] else w for w in old))
        mesh.add_point(p)
        try:
            infos = [tet_info(pl, n) for n in new]
            old_vol = sum(mesh.info[c][5] for c in cav)
            if min(i[5] for i in infos) <= 0.0 or abs(
                    sum(i[5] for i in infos) - old_vol) > 1e-9 * abs(old_vol):
                return "volume", None, None, None, None
            if how[0] == "edge" and any(orient_pts(*[pl[w] for w in n]) <= 0 for n in new):
                return "volume", None, None, None, None
            angle = min(tet_min_dihedral(*[pl[w] for w in n]) for n in new)
            old = min(tet_min_dihedral(*[pl[w] for w in mesh.tets[c]]) for c in cav)
            if angle < min(0.7 * old, floor):
                return "angle", None, None, None, None
        finally:
            mesh.drop_last_point()
        return angle, cav, new, infos, p

    def insert_for(self, tid: int) -> list[int] | None:
        """Insert a point to split the too big tet ``tid``; the new tets' ids, or ``None``.

        Candidates are the circumcentre (only for a tet of reasonable shape:
        that of a flat tet is far away and outside the body) and the midpoints
        of its three longest splittable edges. Each is built, as a Delaunay-style
        cavity or as the split of the edge's tets, and the one that leaves the
        best smallest dihedral angle wins; a candidate that would leave an angle
        below ``split_floor`` times the limit (or below what the cavity had) is
        refused. There is no spacing rule and no ratio guard: a point too near a
        node makes thin tets, which the angle test already refuses, and what
        is left slightly poor is repaired by the improvement phase.
        """
        mesh = self.mesh
        t = mesh.tets[tid]
        cx, cy, cz, r2, rho, _ = mesh.info[tid]
        tries = []
        if 0.0 < r2 < 1e30 and rho <= 2.0 * self.rho_max:
            tries.append(("point", (cx, cy, cz)))
        tries += [("edge", u, v) for _, u, v in self.interior_edges(t)[:3]]
        floor = self.tune.split_floor * self.limit
        best = None
        for how in tries:
            got = self.candidate(how, tid, floor)
            if isinstance(got[0], str):
                self.reject(got[0])
            elif best is None or got[0] > best[0]:
                best = got
        if best is None:
            return None
        _, cav, new, infos, p = best
        mesh.add_point(p)
        self.stats["inserted"] += 1
        self.stats["size_inserts"] += 1
        return mesh.replace(cav, new, infos)

    def seed(self) -> int:
        """Insert the lattice seeds (:mod:`._refine_seed`) Delaunay style; how many went in.

        Each seed is inserted into the cavity of the tets around it, found by
        walking from a tet at the nearest existing node; a seed whose cavity
        cannot be built (outside, or on the skin after all) is skipped. No tet
        is judged: the lattice decides where the points are, the improvement
        phase repairs what the insertion leaves.
        """
        from scipy.spatial import cKDTree

        mesh = self.mesh
        pts = np.asarray(self.prep.points, dtype=np.float64).reshape(-1, 3)
        seeds = seed_points(pts, self.tri, self.size, mesh.array(),
                            spacing=self.tune.seed_spacing, skin=self.tune.seed_skin,
                            gap=self.tune.seed_gap)
        self.stats["seeds"] = len(seeds)
        if not len(seeds):
            return 0
        tree = cKDTree(mesh.array())
        done = 0
        for n, p in enumerate(seeds):
            if self.max_points is not None and self.stats["inserted"] >= self.max_points:
                self.stop = "point_budget"
                break
            if n % 64 == 0 and self.out_of_time():
                self.stop = "time_limit"
                break
            v = int(tree.query(p)[1])
            tid = next(iter(mesh.vtets[v]), None)
            if tid is None:
                continue
            q = (float(p[0]), float(p[1]), float(p[2]))
            got = mesh.cavity(q, tid)
            if got is None:
                self.reject("seed")
                continue
            cav, boundary = got
            idx = mesh.add_point(q)
            mesh.replace(cav, [(f[0], f[1], f[2], idx) for f in boundary])
            self.stats["inserted"] += 1
            done += 1
        self.stats["seeded"] = done
        return done

    def grow(self) -> bool:
        """One wave of insertion for the tets that are too big now; did it insert any?

        The tets a wave creates are not split in the same wave: they are first
        improved (the caller sweeps), because splitting the children of a
        sliver gives more slivers, and only then judged again.
        """
        heap = [(-self.badness(tid), tid) for tid in self.mesh.tets]
        heap = [h for h in heap if -h[0] > 1.0]
        heapq.heapify(heap)
        count = 0
        start = self.stats["inserted"]
        while heap:
            _, tid = heapq.heappop(heap)
            if tid not in self.mesh.tets or tid in self.failed:
                continue
            if self.max_points is not None and self.stats["inserted"] >= self.max_points:
                self.stop = "point_budget"
                break
            count += 1
            if count % 64 == 0 and self.out_of_time():
                self.stop = "time_limit"
                break
            made = self.insert_for(tid)
            if made is None:
                self.failed.add(tid)
                continue
        self.stats["unrefined"] = len([t for t in self.failed if t in self.mesh.tets])
        return self.stats["inserted"] > start

    # -- phase 2: slivers -----------------------------------------------------

    def classify(self):
        """``(tids, conn, table, cons)`` of the present mesh."""
        mesh = self.mesh
        tids = np.fromiter(mesh.tets, dtype=np.int64, count=len(mesh.tets))
        conn = np.array([mesh.tets[t] for t in tids], dtype=np.int64).reshape(-1, 4)
        arr = mesh.array()
        table, cons = _classify_arrays(self.prep, self.tri, arr, conn, self.limit, self.rho_max,
                                       self.reach)
        return tids, conn, table, cons

    def improve_tet(self, tid: int) -> bool:
        """Try every move on tet ``tid`` until one raises the smallest angle around it.

        Cheap moves first (edge removal at the smallest angles, 2 -> 3 flips,
        smoothing of the free corners), then the ones that change the vertex
        set: collapsing a free corner into a neighbour, and last a new node in
        a cavity grown around the tet (the tet, its face neighbours, theirs).
        """
        mesh = self.mesh
        t = mesh.tets[tid]
        ang = dihedral_table(mesh.array(), np.array([t]))[0]
        order = np.argsort(ang)
        for col in order:
            if 1.5 * self.limit < ang[col] < 150.0:
                continue
            u, v = (t[m] for m in _PAIR_EDGE[col])
            if edge_removal(mesh, u, v) is not None:
                self.stats["edge_removals"] += 1
                return True
        for kk in tet_faces(t):
            if face_flip(mesh, tid, kk) is not None:
                self.stats["face_flips"] += 1
                return True
        free = [v for v in t if not (v < len(self.fixed) and self.fixed[v])]
        for v in free:
            if smooth_vertex(mesh, v, memo=self.smooth_memo):
                self.stats["smoothed"] += 1
                return True
        for v in free:
            if best_collapse(mesh, v, max_volume=self.max_volume) is not None:
                self.stats["collapses"] += 1
                return True
        if self.deep and float(ang.min()) < self.limit and (
                self.wedge_move(tid) or self.cavity_insert(tid)):
            return True
        return False

    def cheap_moves(self, tid: int, limit: float) -> bool:
        """Edge removal at the smallest and largest angles and 2 -> 3 flips on tet ``tid``."""
        mesh = self.mesh
        t = mesh.tets[tid]
        ang = dihedral_table(mesh.array(), np.array([t]))[0]
        for col in np.argsort(ang):
            if limit < ang[col] < 150.0:
                continue
            u, v = (t[m] for m in _PAIR_EDGE[col])
            if edge_removal(mesh, u, v) is not None:
                return True
        for kk in tet_faces(t):
            if face_flip(mesh, tid, kk) is not None:
                return True
        return False

    def local_improve(self, verts, rounds: int = 12) -> None:
        """Cheap moves on the worst tets at ``verts`` until none helps (a few rounds)."""
        mesh = self.mesh
        pl = mesh.pl
        for _ in range(rounds):
            tids = {tid for v in verts for tid in mesh.vtets[v]}
            worst = sorted((tet_min_dihedral(*[pl[w] for w in mesh.tets[tid]]), tid)
                            for tid in tids)
            for ang, tid in worst[:6]:
                if ang >= 1.5 * self.limit:
                    return
                if tid in mesh.tets and self.cheap_moves(tid, self.limit * 1.5):
                    break
            else:
                return

    def wedge_move(self, tid: int) -> bool:
        """Cure a flat tet by a node below its flattest edge, then repair around the node.

        A tet whose four nodes are nearly coplanar has two dihedral angles near
        180 deg (at its two diagonals). The wedge at such an edge is divided
        by a node placed under the edge's midpoint along the bisector of the
        two faces (on either side, at 0.35 to 0.8 of the edge's length), which
        turns the one flat tet into two tets that stand on the faces, once the
        flat tet is flipped away. The insertion itself is the ordinary
        Delaunay-style cavity, which leaves the flat tet where it is; the
        compound move therefore inserts, then runs the cheap moves (edge removal,
        2 -> 3 flips) on the tets around the new node and the flat tet's nodes,
        and keeps the result only if the smallest angle among the tets it
        created exceeds that of the tets it replaced; otherwise the whole
        change is rolled back.
        """
        mesh = self.mesh
        if self.max_points is not None and self.stats["inserted"] >= self.max_points:
            return False
        pl = mesh.pl
        t = mesh.tets[tid]
        ang = dihedral_table(mesh.array(), np.array([t]))[0]
        for col in np.argsort(-ang):
            if ang[col] < 140.0:
                break
            u, v = (t[m] for m in _PAIR_EDGE[col])
            c, d = (w for w in t if w != u and w != v)
            pu, pv = np.array(pl[u]), np.array(pl[v])
            n1 = _inward_normal(pl, u, v, c, d)
            n2 = _inward_normal(pl, u, v, d, c)
            bis = n1 + n2
            if not np.linalg.norm(bis) > 1e-12:
                continue
            bis /= np.linalg.norm(bis)
            length = float(np.linalg.norm(pu - pv))
            for side in (1.0, -1.0):
                for h in (0.5, 0.35, 0.8):
                    p = (pu + pv) / 2.0 + side * bis * (h * length)
                    if self.try_wedge(tid, tuple(float(x) for x in p), (u, v, c, d)):
                        return True
        return False

    def try_wedge(self, tid: int, p, verts) -> bool:
        mesh = self.mesh
        mesh.begin()
        got = mesh.cavity(p, tid)
        if got is None:
            mesh.commit()
            return False
        cav, boundary = got
        idx = mesh.add_point(p)
        mesh.replace(cav, [(f[0], f[1], f[2], idx) for f in boundary])
        self.local_improve(list(verts) + [idx])
        before = min(tet_min_dihedral(*[mesh.pl[w] for w in o])
                     for o in mesh.removed_originals())
        alive = mesh.added_alive()
        after = min(tet_min_dihedral(*[mesh.pl[w] for w in mesh.tets[a]]) for a in alive)
        if after > before + MIN_GAIN and idx < len(mesh.pl) and mesh.vtets[idx]:
            mesh.commit()
            self.stats["inserted"] += 1
            self.stats["wedge_inserts"] = self.stats.get("wedge_inserts", 0) + 1
            return True
        mesh.rollback()
        return False

    def cavity_insert(self, tid: int) -> bool:
        """Last resorts for a tet below the limit, cheapest first.

        1. Re-triangulate a cavity grown around the tet by the mesher's own
           constrained Delaunay recovery, as it is and with one more node at
           each of a few places (the centroids of the cavity's tets, the
           kernel centre, midpoints of the tet's edges).
        2. A node at the ideal apex over a face (:func:`insert_apex`).
        3. A node placed in a star-shaped cavity to maximise the smallest angle.

        Each is accepted only if the smallest angle among the tets it creates
        exceeds that of the tets it replaces.
        """
        mesh = self.mesh
        if self.max_points is not None and self.stats["inserted"] >= self.max_points:
            return False
        pl = mesh.pl
        t = mesh.tets[tid]
        self.stats["cavity_tries"] += 1
        sig = (tid, tuple(mesh.touch[v] for v in t))
        if sig in self.remesh_memo:
            return self.cavity_places(tid)
        self.remesh_memo.add(sig)
        # a bigger cavity first without a node of its own, by the Delaunay mesh of the
        # cavity's nodes (and where that misses a boundary triangle, by the
        # mesher's recovery), then smaller ones with one more node
        for level in self.tune.cavity_levels + (self.tune.cavity_levels[-1] + 1,):
            cav = grow_cavity(mesh, tid, level)
            if len(cav) > 24:
                break
            old = star_min(mesh, cav)
            got = remesh_cavity(mesh, cav, (), self.tune.remesh_recover)
            if got is None:
                continue
            coords = list(pl) + got[1]
            if min(tet_min_dihedral(*[coords[x] for x in n]) for n in got[0]) > old + MIN_GAIN:
                if insert_remeshed(mesh, cav, (), old, self.tune.remesh_recover) is not None:
                    self.stats["remeshed"] = self.stats.get("remeshed", 0) + 1
                    return True
        for level in self.tune.cavity_levels[:2]:
            cav = grow_cavity(mesh, tid, level)
            if len(cav) > 10:
                break
            old = star_min(mesh, cav)
            seeds = [(tuple(np.mean([pl[w] for w in mesh.tets[x]], axis=0).tolist()),)
                     for x in cav]
            got = star_cavity(mesh, cav)
            if got is not None:
                seeds.append((tuple(got[1].tolist()),))
            seeds += [(tuple(((np.array(pl[a]) + np.array(pl[b])) / 2).tolist()),)
                      for a, b in tet_edges(t)]
            best = None
            for sd in seeds:
                got = remesh_cavity(mesh, cav, sd)
                if got is None:
                    continue
                coords = list(pl) + got[1]
                val = min(tet_min_dihedral(*[coords[x] for x in n]) for n in got[0])
                if best is None or val > best[0]:
                    best = (val, sd)
            if best is not None and best[0] > old + MIN_GAIN:
                if insert_remeshed(mesh, cav, best[1], old) is not None:
                    self.stats["inserted"] += len(best[1])
                    self.stats["remeshed"] = self.stats.get("remeshed", 0) + 1
                    return True
        return self.cavity_places(tid)

    def cavity_places(self, tid: int) -> bool:
        """A node at the ideal apex over a face, or placed in a star-shaped cavity."""
        mesh = self.mesh
        if insert_apex(mesh, tid) is not None:
            self.stats["inserted"] += 1
            self.stats["apex_inserts"] = self.stats.get("apex_inserts", 0) + 1
            return True
        for level in self.tune.cavity_levels:
            cav = grow_cavity(mesh, tid, level)
            if insert_in_cavity(mesh, cav) is not None:
                self.stats["inserted"] += 1
                self.stats["cavity_inserts"] += 1
                return True
        return False

    def sweeps(self, max_sweeps: int = 30) -> None:
        """Repeat improvement passes over the free tets below the goal angle."""
        mesh = self.mesh
        best, stall = None, 0
        for _ in range(max_sweeps):
            if self.out_of_time():
                self.stop = "time_limit"
                return
            tids, conn, table, cons = self.classify()
            low = table.min(axis=1)
            forced = np.zeros(len(tids), bool)
            forced[cons.constrained] = True
            work = np.flatnonzero((low < self.limit * self.tune.goal) & ~forced)
            if not len(work):
                return
            # splitting a sliver can leave new mediocre tets that are split in turn:
            # stop when the number of free tets below the limit stops falling
            count = len(cons.free)
            if best is None or count < best:
                best, stall = count, 0
            else:
                stall += 1
                if stall >= 4:
                    return
            self.stats["sweeps"] += 1
            progress = False
            for n, k in enumerate(work[np.argsort(low[work])]):
                tid = int(tids[k])
                if n % 8 == 0 and self.out_of_time():
                    self.stop = "time_limit"
                    return
                if tid in mesh.tets and self.improve_tet(tid):
                    progress = True
            if not progress:
                return

    # -- the result -----------------------------------------------------------

    def finish(self, t0: float) -> RefineResult:
        tids, conn, table, cons = self.classify()
        return _result(self.mesh.array(), conn, table, cons, limit=self.limit,
                       max_volume=self.max_volume, max_points=self.max_points, stop=self.stop,
                       stats=self.stats, added=len(self.mesh.pl) - self.n_input, t0=t0)


def _classify_arrays(prep, tri, arr, conn, limit, rho_max, reach):
    """``(table, constrained)`` of the mesh ``arr``, ``conn``."""
    table = dihedral_table(arr, conn)
    cons = constrained_tets(tri, arr, conn, limit, radius_edge=rho_max,
                            shell_ids=prep.shell_ids, table=table, cache=reach)
    return table, cons


def _result(arr, conn, table, cons, *, limit, max_volume, max_points, stop, stats, added, t0):
    """The :class:`RefineResult` of a finished run (the Python and the Rust one alike)."""
    low = table.min(axis=1) if len(table) else np.empty(0)
    high = table.max(axis=1) if len(table) else np.empty(0)
    forced = np.zeros(len(conn), bool)
    forced[cons.constrained] = True

    def span(values, mask):
        sel = values[mask]
        return float(sel.min()) if len(sel) else float("nan"), \
            float(sel.max()) if len(sel) else float("nan")

    lo_free, _ = span(low, ~forced)
    _, hi_free = span(high, ~forced)
    lo_con, _ = span(low, forced)
    _, hi_con = span(high, forced)
    p = arr[conn]
    vol = np.einsum("ij,ij->i", p[:, 3] - p[:, 0],
                    np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])) / 6.0
    max_vol = float(vol.max()) if len(vol) else float("nan")
    oversized = int((vol > max_volume).sum()) if max_volume is not None else 0
    free_below = len(cons.free)
    unrefined = stats["unrefined"]
    if stop == "point_budget":
        msg = (f"point budget of {max_points} reached; {free_below} free tets below "
               f"{limit:g} deg, {oversized} above the volume limit remain")
    elif stop == "time_limit":
        msg = f"time limit reached; {free_below} free tets below {limit:g} deg remain"
    elif free_below == 0 and oversized == 0:
        stop, msg = "converged", (
            f"all free tets reach {limit:g} deg"
            + (f" ({len(cons.constrained)} constrained by the hull)" if len(cons.constrained)
               else ""))
    else:
        stop = "no_progress"
        msg = (f"no move improves the remaining tets: {free_below} free tets below "
               f"{limit:g} deg (smallest {lo_free:.3g}), {oversized} above the volume "
               f"limit, {unrefined} bad tets where no point could be placed")
    stats = dict(stats)
    stats["tets"] = len(conn)
    return RefineResult(
        points=arr.copy(), tets=conn.copy(), added=added,
        min_dihedral=float(low.min()) if len(low) else float("nan"),
        max_dihedral=float(high.max()) if len(high) else float("nan"),
        min_dihedral_free=lo_free, max_dihedral_free=hi_free,
        min_dihedral_constrained=lo_con, max_dihedral_constrained=hi_con,
        max_volume=max_vol, free_below=free_below, oversized=oversized,
        constrained=cons, stop_reason=stop, message=msg,
        seconds=time.perf_counter() - t0, stats=stats)


def _rust_module():
    """The compiled extension if it has the refinement, else ``None``."""
    try:
        from HBMToolbox.DynaParser import _dynaparser_rs as mod
    except ImportError:
        return None
    return mod if hasattr(mod, "refine_tets") else None


def _backend(backend: str | None, tune: Tuning):
    """The extension module to refine with, or ``None`` for the Python implementation."""
    if backend not in (None, "python", "rust", "rust:strict"):
        raise ValueError(f"unknown backend {backend!r} (None, 'python', 'rust', 'rust:strict')")
    if backend == "python":
        return None
    mod = _rust_module()
    unsupported = ("the seed lattice (Tuning.seed)" if tune.seed else
                   "the recovery inside cavities (Tuning.remesh_recover)"
                   if tune.remesh_recover else None)
    if backend == "rust:strict":
        if mod is None:
            raise RuntimeError("the compiled tet refinement is not available "
                               "(build it with DynaParser/_rust/build.sh)")
        if unsupported:
            raise RuntimeError(f"the compiled tet refinement does not support {unsupported}")
    return None if unsupported else mod


def _refine_rust_once(rs, prepared, result, *, max_volume, min_dihedral, radius_edge, growth,
                      max_points, max_seconds, tune: Tuning, t0: float,
                      variant: int = 0) -> RefineResult:
    """:func:`refine` by the compiled implementation; the result is built here, as in Python."""
    tri = np.asarray(prepared.tri_index, dtype=np.int64).reshape(-1, 3)
    points = np.ascontiguousarray(result.points, dtype=np.float64).reshape(-1, 3)
    tets = np.ascontiguousarray(result.tets, dtype=np.int64).reshape(-1, 4)
    hull = np.ascontiguousarray(prepared.points, dtype=np.float64).reshape(-1, 3)
    deadline = None if max_seconds is None else time.perf_counter() + max_seconds
    limit = float(min_dihedral)
    reach: dict = {}

    def tick() -> bool:
        return over(deadline)

    def constrain(pts, conn, table):
        cons = constrained_tets(tri, pts, conn, limit, radius_edge=radius_edge,
                                shell_ids=prepared.shell_ids, table=table, cache=reach)
        mask = np.zeros(len(conn), bool)
        mask[cons.constrained] = True
        return mask

    pts, conn, stats, stop = rs.refine_tets(
        points, tets, np.ascontiguousarray(tri), hull, tick, constrain,
        max_volume=None if max_volume is None else float(max_volume), min_dihedral=limit,
        radius_edge=float(radius_edge), growth=float(growth),
        max_points=None if max_points is None else int(max_points),
        volume_factor=tune.volume_factor, split_floor=tune.split_floor, goal=tune.goal,
        cavity_levels=[int(v) for v in tune.cavity_levels], rounds=tune.rounds,
        deep_early=tune.deep_early, variant=variant)
    table, cons = _classify_arrays(prepared, tri, pts, conn, limit, radius_edge, reach)
    stats = dict(stats)
    stats["backend"] = "rust"
    return _result(pts, conn, table, cons, limit=limit, max_volume=max_volume,
                   max_points=max_points, stop=stop, stats=stats,
                   added=len(pts) - len(points), t0=t0)


def _refine_rust(rs, prepared, result, *, t0: float, max_seconds, tune: Tuning,
                 **kw) -> RefineResult:
    """:func:`_refine_rust_once`, repeated with another order when the moves got stuck."""
    deadline = None if max_seconds is None else t0 + max_seconds

    def one(variant: int) -> RefineResult:
        left = None if deadline is None else max(0.0, deadline - time.perf_counter())
        return _refine_rust_once(rs, prepared, result, t0=t0, max_seconds=left, tune=tune,
                                 variant=variant, **kw)

    best = one(0)
    first = best.seconds
    tried = 0

    def rank(r):
        return (r.free_below + r.oversized, -r.min_dihedral_free)

    while (not best.ok and best.stop_reason == "no_progress" and tried < tune.restarts
           and first <= tune.restart_budget):
        tried += 1
        got = one(tried)
        if got.stop_reason == "time_limit" and not got.ok:
            break
        if got.ok or rank(got) < rank(best):
            best = got
    best.stats["restarts"] = tried
    best.seconds = time.perf_counter() - t0
    return best


def _inward_normal(pl, u, v, c, d):
    """Unit normal of the face ``u v c`` pointing to the side of ``d`` (into the tet)."""
    a, b, x, y = (np.array(pl[w]) for w in (u, v, c, d))
    n = np.cross(b - a, x - a)
    length = float(np.linalg.norm(n))
    if length == 0.0:
        return np.zeros(3)
    n /= length
    return n if float(n @ (y - a)) >= 0.0 else -n


def refine(prepared: PreparedHull, result: TetResult, *, max_volume: float | None = None,
           min_dihedral: float = 10.0, radius_edge: float = 2.0, growth: float = 1.3,
           max_points: int | None = None, max_seconds: float | None = None,
           tuning: Tuning | None = None, backend: str | None = None) -> RefineResult:
    """Refine the tets of ``result`` for size and quality; the hull stays as it is.

    ``max_volume`` is the largest tet volume wanted (model length unit cubed;
    ``None``: no cap, the sizing field alone decides), ``min_dihedral`` the
    smallest dihedral angle in degrees wanted of the free tets, ``radius_edge``
    the radius-edge ratio that decides which hull-bound tets count as
    constrained (see :func:`~.verify.constrained_tets`), ``growth`` the rate at
    which the sizing field grows inward from the hull's edge length (1.3: the
    allowed edge length grows by 0.3 per unit of distance from the hull).
    ``max_points`` caps the number of interior points this run adds,
    ``max_seconds`` its time, ``tuning`` the heuristic constants (:class:`Tuning`).
    ``backend`` chooses the implementation: ``None`` the compiled one when the extension has
    it (and the tuning is one it supports) and Python otherwise, ``"python"`` the Python one
    (the reference), ``"rust"`` like ``None``, ``"rust:strict"`` the compiled one or an
    error. Short of ``"rust:strict"``, a fault in the compiled code is logged and the run is
    done again in Python. The two follow the same algorithm and acceptance rules but do not
    give bit-identical meshes.

    The hull points come back unchanged and first in ``points``; no point is
    added on the hull. The result never claims more than it has: ``ok`` is
    false and ``stop_reason`` / ``message`` say what remains when a limit could
    not be met. See the module docstring for the method and for the meaning of
    the stop reasons.
    """
    t0 = time.perf_counter()
    tune = Tuning() if tuning is None else tuning
    rs = _backend(backend, tune)
    if rs is not None:
        try:
            return _refine_rust(rs, prepared, result, max_volume=max_volume,
                                min_dihedral=min_dihedral, radius_edge=radius_edge,
                                growth=growth, max_points=max_points, max_seconds=max_seconds,
                                tune=tune, t0=t0)
        except BaseException as exc:
            # A fault of the compiled code (a Rust panic, which Python sees as a
            # BaseException) falls back to the reference, as the parser's does; a
            # cancellation raised by the caller's progress, or a strict run, does not.
            if type(exc).__name__ != "PanicException" or backend == "rust:strict":
                raise
            logger.warning("compiled tet refinement failed (%s); refining in Python", exc)
            if max_seconds is not None:
                max_seconds = max(0.0, max_seconds - (time.perf_counter() - t0))
    ref = _Refiner(prepared, result, max_volume=max_volume, min_dihedral=min_dihedral,
                   radius_edge=radius_edge, growth=growth, max_points=max_points,
                   max_seconds=max_seconds, tuning=tune)
    if tune.seed:
        ref.seed()
    # the expensive moves (cavities, new nodes) only in the last passes: while the
    # mesh is still being grown most of its bad tets are cured by the cheap ones
    ref.deep = tune.deep_early
    if ref.stop is None:
        ref.sweeps()                  # flips first: a start mesh is mostly slivers
    for _ in range(tune.rounds):
        if ref.stop is not None:
            break
        grown = ref.grow()
        if not grown:
            break
        if ref.stop is None:
            ref.sweeps(4)
    ref.deep = True
    settled = False
    for _ in range(3):
        if ref.stop is not None:
            break
        ref.sweeps()
        if ref.stop is None and not ref.grow():     # what the repairs made too big
            settled = True
            break
    if ref.stop is None and not settled:
        ref.sweeps()
    return ref.finish(t0)


class _Uniform:
    """A sizing field that is the same everywhere, as :func:`seed_points` asks one."""

    g = 0.0

    def __init__(self, size: float) -> None:
        self.cap = size

    def at_many(self, pts) -> np.ndarray:
        return np.full(len(pts), self.cap)


def _with_core(prepared: PreparedHull, seeds, tune: Tuning,
               backend: str | None = None) -> np.ndarray:
    """``seeds`` and a lattice of points through the rest of the body."""
    seeds = np.empty((0, 3)) if seeds is None else seeds
    core = seed_points(prepared.points, prepared.tri_index, _Uniform(tune.core),
                       np.concatenate([prepared.points, seeds]), spacing=1.0,
                       skin=tune.seed_skin, gap=tune.seed_gap, backend=backend)
    # a perfect lattice has many nodes on one sphere, which makes flat tets
    shake = np.random.default_rng(20261211).uniform(-0.05, 0.05, core.shape)
    return np.concatenate([seeds, core + shake * tune.core])


def mesh_hull(prepared: PreparedHull, *, max_volume: float | None = None,
              min_dihedral: float = 10.0, radius_edge: float = 2.0, growth: float = 1.3,
              max_points: int | None = None, max_seconds: float | None = None,
              max_steiner: int | None = None, tuning: Tuning | None = None,
              backend: str | None = None) -> RefineResult:
    """The whole mesher: offset seeds, boundary-conforming Delaunay, refinement.

    ``tuning.offset`` (0.5 by default, 0 for none) decides the offset layer of
    seeds under the skin that joins the start mesh (see :class:`Tuning`); the
    other arguments are those of :func:`refine` (``max_seconds`` is for the
    whole run: the refinement gets what the recovery leaves of it, and a recovery that
    uses it up raises :class:`~.recover.OutOfTime`) and of :func:`~.recover.tetrahedralize`
    (``max_steiner``). The points of the result are the hull points, then the
    seeds and the recovery's interior points, then those the refinement added;
    ``stats`` has the figures of the seeding and the recovery (``seeds``,
    ``seeds_rejected``, ``recovery_seconds``) and ``seconds`` covers the whole run.
    ``backend`` is that of :func:`refine` and of :func:`~.recover.tetrahedralize` (the
    recovery, the refinement; the seeding is Python in any case).
    """
    t0 = time.perf_counter()
    tune = Tuning() if tuning is None else tuning
    seeds = None
    if tune.offset > 0.0:
        seeds = offset_seeds(prepared.points, prepared.tri_index, alpha=tune.offset,
                             mode=tune.offset_mode, clear=tune.offset_clear,
                             gap=tune.offset_gap, min_depth=tune.offset_min_depth,
                             min_thickness=tune.offset_min_thickness, backend=backend)
    if tune.core > 0.0:
        seeds = _with_core(prepared, seeds, tune, backend)
    left = None if max_seconds is None else max_seconds - (time.perf_counter() - t0)
    start = tetrahedralize(prepared, max_steiner=max_steiner, seeds=seeds, max_seconds=left,
                           backend=backend)
    t1 = time.perf_counter()
    if max_seconds is not None:
        max_seconds = max(0.0, max_seconds - (t1 - t0))
    phase("Improving the tets")
    res = refine(prepared, start, max_volume=max_volume, min_dihedral=min_dihedral,
                 radius_edge=radius_edge, growth=growth, max_points=max_points,
                 max_seconds=max_seconds, tuning=tune, backend=backend)
    res.stats["seeds"] = 0 if seeds is None else len(seeds)
    res.stats["seeds_rejected"] = start.stats.get("seeds_rejected", 0)
    res.stats["recovery_seconds"] = t1 - t0
    res.seconds = time.perf_counter() - t0
    return res
