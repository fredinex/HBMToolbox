"""The mesh the refinement works on: tets, faces, vertex stars, circumspheres.

Refinement changes the mesh locally and constantly: it deletes a cavity of tets
and fills it again around a new point, replaces the tets around an edge, moves
a vertex. What it needs from the data structure is therefore not speed of
bulk operations but cheap local access: the tets at a vertex, the tets across a
face, the circumsphere of a tet. :class:`Mesh` keeps exactly those, in plain
Python containers (dicts and sets of small tuples), which is what the plan's
estimate of "a few thousand points per second" refers to and what a compiled
port replaces by index arrays.

A tet is a tuple of four point indices, always in the LS-DYNA orientation
(``orient(p0, p1, p2, p3) > 0``, decided exactly before it is stored), so a
face is "inward" or "outward" without looking at coordinates. The hull is not
stored as extra geometry: a face of the mesh that belongs to one tet only *is* a
hull triangle (the mesh is closed against the outside), and nothing here ever
removes such a face from a tet, which is how the boundary stays intact.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from ._recover_predicates import orient_pts

#: The faces of a positively oriented tet, each wound so that the fourth node is
#: on the side the right-hand normal points to (looking into the tet).
INWARD = ((0, 1, 2), (0, 3, 1), (1, 3, 2), (0, 2, 3))

#: Local index pairs of the six edges.
EDGES = tuple(combinations(range(4), 2))


def key(a: int, b: int, c: int) -> tuple:
    """A face's key: its three nodes sorted."""
    if a > b:
        a, b = b, a
    if b > c:
        b, c = c, b
        if a > b:
            a, b = b, a
    return (a, b, c)


def tet_info(pl, t) -> tuple:
    """``(cx, cy, cz, r2, rho, vol)`` of tet ``t``: circumsphere, radius-edge ratio, volume.

    Plain floating point: the circumsphere only guides which tets a new point
    disturbs (a wrong answer costs a larger or smaller cavity, never a wrong
    mesh, because the cavity is checked exactly afterwards). A flat tet has
    ``r2 = 0`` so that no point is ever "inside" it, and ``rho = inf``.
    """
    a, b, c, d = pl[t[0]], pl[t[1]], pl[t[2]], pl[t[3]]
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    wx, wy, wz = d[0] - a[0], d[1] - a[1], d[2] - a[2]
    cxx, cxy, cxz = vy * wz - vz * wy, vz * wx - vx * wz, vx * wy - vy * wx   # v x w
    det = ux * cxx + uy * cxy + uz * cxz
    if det <= 0.0:
        return (a[0], a[1], a[2], 0.0, math.inf, det / 6.0)
    uu = ux * ux + uy * uy + uz * uz
    vv = vx * vx + vy * vy + vz * vz
    ww = wx * wx + wy * wy + wz * wz
    # u x v and w x u
    uvx, uvy, uvz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    wux, wuy, wuz = wy * uz - wz * uy, wz * ux - wx * uz, wx * uy - wy * ux
    k = 0.5 / det
    ox = (uu * cxx + vv * wux + ww * uvx) * k
    oy = (uu * cxy + vv * wuy + ww * uvy) * k
    oz = (uu * cxz + vv * wuz + ww * uvz) * k
    r2 = ox * ox + oy * oy + oz * oz
    e2 = min(uu, vv, ww,
             (vx - ux) ** 2 + (vy - uy) ** 2 + (vz - uz) ** 2,
             (wx - ux) ** 2 + (wy - uy) ** 2 + (wz - uz) ** 2,
             (wx - vx) ** 2 + (wy - vy) ** 2 + (wz - vz) ** 2)
    rho = math.sqrt(r2 / e2) if e2 > 0.0 else math.inf
    return (a[0] + ox, a[1] + oy, a[2] + oz, r2, rho, det / 6.0)


class Mesh:
    """Tets by id with face, vertex-star and circumsphere indices.

    ``faces`` maps a sorted node triple to the ids of the tets that have it
    (two for an interior face, one for a hull triangle), ``vtets[v]`` is the set
    of tets at node ``v``, ``info[tid]`` the :func:`tet_info` of the tet. Points
    are a list of coordinate tuples, so adding one is cheap; :meth:`array`
    gives a numpy copy for the bulk steps and is rebuilt only when points
    changed. ``touch[v]`` is a clock value that changes whenever a tet at ``v``
    is added, removed or moved, so a move that failed at ``v`` is not tried
    again until something around ``v`` has changed.
    """

    def __init__(self, points, tets):
        self.pl: list[tuple] = [tuple(float(c) for c in p) for p in points]
        self.tets: dict[int, tuple] = {}
        self.faces: dict[tuple, list[int]] = {}
        self.vtets: list[set] = [set() for _ in self.pl]
        self.info: dict[int, tuple] = {}
        self.touch: list[int] = [0] * len(self.pl)
        self._clock = 0
        self._next = 0
        self._journal: list | None = None
        self._arr: np.ndarray | None = None
        for t in tets:
            self.add(tuple(int(v) for v in t))

    # -- points -------------------------------------------------------------

    def add_point(self, p) -> int:
        if self._journal is not None:
            self._journal.append(("pt",))
        self.pl.append((float(p[0]), float(p[1]), float(p[2])))
        self.vtets.append(set())
        self.touch.append(0)
        self._arr = None
        return len(self.pl) - 1

    def drop_last_point(self) -> None:
        """Undo :meth:`add_point` for a point no tet uses (yet)."""
        if self._journal is not None:
            self._journal.append(("droppt", self.pl[-1]))
        self.pl.pop()
        self.vtets.pop()
        self.touch.pop()
        self._arr = None

    def move_point(self, v: int, p) -> None:
        """Move node ``v`` (the caller has checked every tet at it stays valid)."""
        if self._journal is not None:
            self._journal.append(("move", v, self.pl[v]))
        self.pl[v] = (float(p[0]), float(p[1]), float(p[2]))
        self._arr = None
        self._clock += 1
        for tid in self.vtets[v]:
            self.info[tid] = tet_info(self.pl, self.tets[tid])
            for w in self.tets[tid]:
                self.touch[w] = self._clock

    def array(self) -> np.ndarray:
        if self._arr is None or len(self._arr) != len(self.pl):
            self._arr = np.array(self.pl, dtype=np.float64).reshape(-1, 3)
        return self._arr

    # -- tets ---------------------------------------------------------------

    def add(self, t: tuple, info: tuple | None = None) -> int:
        tid = self._next
        self._next += 1
        if self._journal is not None:
            self._journal.append(("add", tid))
        return self._insert(tid, t, info)

    def _insert(self, tid: int, t: tuple, info: tuple | None) -> int:
        self.tets[tid] = t
        self.info[tid] = tet_info(self.pl, t) if info is None else info
        for i, j, k in INWARD:
            self.faces.setdefault(key(t[i], t[j], t[k]), []).append(tid)
        self._clock += 1
        for v in t:
            self.vtets[v].add(tid)
            self.touch[v] = self._clock
        return tid

    def remove(self, tid: int) -> None:
        t = self.tets.pop(tid)
        if self._journal is not None:
            self._journal.append(("remove", tid, t, self.info[tid]))
        del self.info[tid]
        for i, j, k in INWARD:
            kk = key(t[i], t[j], t[k])
            lst = self.faces[kk]
            lst.remove(tid)
            if not lst:
                del self.faces[kk]
        self._clock += 1
        for v in t:
            self.vtets[v].discard(tid)
            self.touch[v] = self._clock

    # -- transactions -------------------------------------------------------

    def begin(self) -> None:
        """Start recording changes so that a compound move can be undone as a whole."""
        self._journal = []
        self._mark = self._next

    def removed_originals(self) -> list:
        """The tets (as node tuples) that existed at :meth:`begin` and are gone now."""
        return [rec[2] for rec in self._journal if rec[0] == "remove" and rec[1] < self._mark]

    def added_alive(self) -> list:
        """The ids of the tets added since :meth:`begin` that are still present."""
        return [tid for tid in self.tets if tid >= self._mark]

    def commit(self) -> None:
        self._journal = None

    def rollback(self) -> None:
        """Undo everything since :meth:`begin`, tets, points and moves alike."""
        log, self._journal = self._journal, None
        for rec in reversed(log):
            if rec[0] == "add":
                if rec[1] in self.tets:
                    self.remove(rec[1])
            elif rec[0] == "remove":
                self._insert(rec[1], rec[2], rec[3])
            elif rec[0] == "pt":
                self.drop_last_point()
            elif rec[0] == "droppt":
                self.add_point(rec[1])
            elif rec[0] == "move":
                self.move_point(rec[1], rec[2])

    def across(self, tid: int, kk: tuple) -> int | None:
        """The tet on the other side of face ``kk`` of ``tid``; ``None`` at the hull."""
        lst = self.faces[kk]
        if len(lst) == 1:
            return None
        return lst[1] if lst[0] == tid else lst[0]

    def is_hull_face(self, kk: tuple) -> bool:
        return len(self.faces[kk]) == 1

    # -- cavities -----------------------------------------------------------

    def cavity(self, p, seed: int, cap: int = 400):
        """The tets to delete for a new point ``p`` and the faces of the hole.

        The mesh is only *constrained* Delaunay (the recovery fills holes by an
        advancing front, and hull triangles are walls), so "every tet whose
        circumsphere holds ``p``" is not a usable cavity: on a hull with a thin
        part it is nearly the whole mesh, and ``p`` does not see the far side of a
        wall. The cavity is therefore built so that it is star-shaped around
        ``p`` at every step:

        1. walk from ``seed`` to the tet that contains ``p`` (crossing the face
           ``p`` lies beyond), and add every tet that contains ``p`` in its closed
           volume (more than one when ``p`` is on a face or an edge);
        2. add a neighbour across a visible face when ``p`` is in its circumsphere
           *and* ``p`` sees its other three faces from inside, so the hole stays
           star-shaped.

        All orientation tests are exact. ``None`` if the walk leaves the body
        (``p`` is outside, a hull triangle is crossed), ends in a loop, or if
        ``p`` lies on a hull triangle or edge (the new tet there would be flat),
        or the cavity exceeds ``cap`` tets. Otherwise ``(tets, faces)`` with the
        faces wound inward: the tet ``face + p`` is positive.
        """
        pl = self.pl
        tets = self.tets

        def sides(tid):
            t = tets[tid]
            return [(key(t[i], t[j], t[k]),
                     orient_pts(pl[t[i]], pl[t[j]], pl[t[k]], p)) for i, j, k in INWARD]

        cur = seed
        seen: dict = {}
        for _ in range(4000):
            neg = [kk for kk, s in sides(cur) if s < 0]
            if not neg:
                break
            seen[cur] = seen.get(cur, 0) + 1
            nxt = self.across(cur, neg[seen[cur] % len(neg)])
            if nxt is None:
                return None
            cur = nxt
        else:
            return None
        cav = {cur}
        stack = [cur]
        while stack:
            tid = stack.pop()
            for kk, s in sides(tid):
                if s != 0:
                    continue
                other = self.across(tid, kk)
                if other is None or other in cav:
                    continue
                if all(s2 >= 0 for _, s2 in sides(other)):
                    cav.add(other)
                    stack.append(other)
        stack = list(cav)
        px, py, pz = p
        while stack:
            tid = stack.pop()
            t = tets[tid]
            for i, j, k in INWARD:
                kk = key(t[i], t[j], t[k])
                other = self.across(tid, kk)
                if other is None or other in cav:
                    continue
                cx, cy, cz, r2, _, _ = self.info[other]
                if (px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2 >= r2 * (1.0 - 1e-10):
                    continue
                if all(s2 > 0 for k2, s2 in sides(other) if k2 != kk):
                    cav.add(other)
                    stack.append(other)
                    if len(cav) > cap:
                        return None
        boundary = []
        for tid in cav:
            t = tets[tid]
            for i, j, k in INWARD:
                kk = key(t[i], t[j], t[k])
                other = self.across(tid, kk)
                if other is not None and other in cav:
                    continue
                if orient_pts(pl[t[i]], pl[t[j]], pl[t[k]], p) <= 0:
                    return None
                boundary.append((t[i], t[j], t[k]))
        return cav, boundary

    def replace(self, remove, new_tets, infos=None) -> list[int]:
        """Delete tets ``remove`` and add ``new_tets``; the ids of the new ones."""
        for tid in remove:
            self.remove(tid)
        if infos is None:
            return [self.add(t) for t in new_tets]
        return [self.add(t, i) for t, i in zip(new_tets, infos, strict=True)]
