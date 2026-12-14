"""A closed surface meshed anew, in triangles of a given size.

The tets of a body take their size from its skin, so a body that is to have elements of
5 mm needs a skin of 5 mm triangles first. :func:`remesh_surface` makes one from any closed
triangle surface -- fine, coarse or uneven -- by repeating four local steps until the edges
are about as long as asked for:

* edges longer than 4/3 of the size are split, edges shorter than 4/5 of it collapsed,
* an edge is flipped when that raises the smallest angle beside it,
* every node moves towards the middle of its neighbours and back onto the given surface.

Edges where the given surface turns by more than ``feature_angle`` are *features* (the rim
of a tube, the edges of a block). They stay: their nodes move along them only, and their
corners not at all. Where a surface bends so much that elements of the size would cut its
shape off, they come out smaller: neighbouring triangles turn by no more than 50 degrees.

The nodes keep clear of regular grids and rings: while they are smoothed they are also moved
a little at random (the same way every time). A perfect pattern has many nodes on one
sphere, and the tet mesher then has to choose among equals, which is slow and may fail.

Nodes lie on the given surface (chords between them do not, as with any mesh of a curved
body); :class:`SurfaceMesh` says by how much the volume changed. The result is a closed
surface again, but a thin wall meshed much coarser than it is thick can run into itself:
the caller checks for that (:func:`~.fill.compute_fill` does).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import numpy as np

from ._clock import over

__all__ = ["SurfaceMesh", "remesh_surface"]

logger = logging.getLogger(__name__)

_LONG, _SHORT = 4 / 3, 4 / 5
#: Cosine of the largest turn between neighbouring triangles a step may make.
_TURN = math.cos(math.radians(50.0))
#: How far nodes are moved at random along the surface while it is smoothed, in sizes: in
#: the first half of the rounds and in the second.
_SHAKE = 0.15, 0.04
#: Feature lines that end in the open and are shorter than this many sizes are bumps.
_STUB = 3.0


@dataclass
class SurfaceMesh:
    """A closed triangle surface: ``points`` ``(n, 3)``, ``tri`` ``(m, 3)`` indices, wound
    outward. ``size`` is what was asked for, ``given`` the volume the given surface holds."""

    points: np.ndarray
    tri: np.ndarray
    size: float
    given: float

    @property
    def volume(self) -> float:
        return _volume(self.points, self.tri)

    def edge_lengths(self) -> np.ndarray:
        """Length of every edge, each once."""
        e = _edges(self.tri)
        return np.linalg.norm(self.points[e[:, 0]] - self.points[e[:, 1]], axis=1)

    def min_angles(self) -> np.ndarray:
        """Smallest angle of every triangle, in degrees."""
        x = self.points[self.tri]
        out = np.full(len(x), 180.0)
        for k in range(3):
            u, v = x[:, (k + 1) % 3] - x[:, k], x[:, (k + 2) % 3] - x[:, k]
            cross = np.linalg.norm(np.cross(u, v), axis=1)
            out = np.minimum(out, np.degrees(np.arctan2(cross, (u * v).sum(1))))
        return out

    def text(self) -> str:
        e = self.edge_lengths()
        return (f"surface mesh of size {self.size:g}: {len(self.tri)} triangles, edges "
                f"{e.min():.3g} to {e.max():.3g} (median {np.median(e):.3g}), smallest angle "
                f"{self.min_angles().min():.0f} deg, volume {self.volume:.6g} "
                f"({self.volume / self.given - 1:+.2%} against the given surface)")


def remesh_surface(points, tri, size: float, *, feature_angle: float = 40.0,
                   rounds: int = 6, max_seconds: float | None = None,
                   backend: str | None = None) -> SurfaceMesh:
    """Mesh the closed surface ``tri`` over ``points`` anew with edges of about ``size``.

    ``tri`` is closed and consistently wound outward (:func:`~.hull.prepare` gives such).
    ``feature_angle``: edges turning by more than this, in degrees, are kept as they run.
    Raises ``TimeoutError`` after ``max_seconds``.
    ``backend`` chooses the implementation: ``None`` the compiled one when the extension has
    it and Python otherwise, ``"python"`` the Python one (the reference), ``"rust"`` like
    ``None``, ``"rust:strict"`` the compiled one or an error. Short of ``"rust:strict"``, a
    fault in the compiled code is logged and the run is done again in Python. The two follow
    the same algorithm and acceptance rules; they differ only in the random shake of the
    nodes, so the meshes are alike but not identical.

    Examples
    --------
    >>> cube = np.array([[i & 1, i >> 1 & 1, i >> 2] for i in range(8)], float) * 10
    >>> tri = [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
    ...        [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]]
    >>> mesh = remesh_surface(cube, tri, 2.5)
    >>> round(mesh.volume, 6), bool(np.isclose(np.median(mesh.edge_lengths()), mesh.size, rtol=0.1))
    (1000.0, True)
    """
    t0 = time.perf_counter()
    size = float(size)
    if not (size > 0 and math.isfinite(size)):
        raise ValueError("size must be a positive length")
    rs = _backend(backend)
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    tri = np.asarray(tri, dtype=np.int64).reshape(-1, 3)
    if not len(tri):
        raise ValueError("the surface has no triangles")
    used, tri = np.unique(tri, return_inverse=True)
    if used[0] < 0 or used[-1] >= len(points):
        raise ValueError("a triangle names a point that is not there")
    points, tri = points[used], tri.reshape(-1, 3)
    if not np.isfinite(points).all():
        raise ValueError("surface points must be finite")
    given = _volume(points, tri)
    centre = points.mean(axis=0)
    if rs is not None:
        try:
            out, faces = _remesh_rust(rs, points - centre, tri, size, feature_angle, rounds,
                                      max_seconds)
            return SurfaceMesh(out + centre, faces, size, given)
        except BaseException as exc:
            # a fault of the compiled code (a Rust panic) falls back to the reference; a
            # cancellation raised by the caller's progress, a timeout or a strict run does not
            if type(exc).__name__ != "PanicException" or backend == "rust:strict":
                raise
            logger.warning("compiled surface remeshing failed (%s); remeshing in Python", exc)
            if max_seconds is not None:
                max_seconds = max(0.0, max_seconds - (time.perf_counter() - t0))
    limit = None if max_seconds is None else time.perf_counter() + max_seconds
    work = _Remesher(points - centre, tri, size, feature_angle, limit)
    work.split()                       # flat pieces of the given surface: still exactly it
    work.take_reference()
    for k in range(rounds):
        work.split()
        work.collapse()
        work.flip()
        work.smooth(_SHAKE[0] if k < rounds // 2 else _SHAKE[1])
    work.flip()
    out, faces = work.result()
    return SurfaceMesh(out + centre, faces, size, given)


def _backend(backend: str | None):
    """The extension module to remesh with, or ``None`` for the Python implementation."""
    if backend not in (None, "python", "rust", "rust:strict"):
        raise ValueError(f"unknown backend {backend!r} (None, 'python', 'rust', 'rust:strict')")
    if backend == "python":
        return None
    try:
        from HBMToolbox.DynaParser import _dynaparser_rs as mod
    except ImportError:
        mod = None
    if mod is not None and not hasattr(mod, "remesh_surface"):
        mod = None
    if mod is None and backend == "rust:strict":
        raise RuntimeError("the compiled surface remeshing is not available "
                           "(build it with DynaParser/_rust/build.sh)")
    return mod


def _remesh_rust(rs, points, tri, size, feature_angle, rounds, max_seconds):
    """The remeshing by the compiled implementation. The features of the given surface are
    found here (as the Python one does); the rest is done there."""
    limit = None if max_seconds is None else time.perf_counter() + max_seconds
    feat = object.__new__(_Remesher)
    feat.size = size
    feat.features(points, tri, feature_angle)
    n = len(points)
    line = np.array([(u, v, k) for (u, v), k in feat.line.items()], dtype=np.int64).reshape(-1, 3)
    corner = np.zeros(n, dtype=bool)
    corner[list(feat.corner)] = True
    nodes = np.array(list(feat.along), dtype=np.int64)
    sizes = np.array([len(feat.along[v]) for v in nodes.tolist()], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    adj = np.array([w for v in nodes.tolist() for w in feat.along[v]], dtype=np.int64)
    patch = np.array([feat.patch[t] for t in range(len(tri))], dtype=np.int64)

    def tick() -> bool:
        return over(limit)

    pts, faces = rs.remesh_surface(
        np.ascontiguousarray(points), np.ascontiguousarray(tri), patch, line, corner, nodes,
        off, adj, tick, size=size, rounds=int(rounds))
    return pts, faces


# ------------------------------------------------------------------------------------------
# arrays
# ------------------------------------------------------------------------------------------

def _volume(points, tri) -> float:
    x = points[tri] - points[tri[0, 0]] if len(tri) else np.zeros((0, 3, 3))
    return float((x[:, 0] * np.cross(x[:, 1], x[:, 2])).sum() / 6.0)


def _edges(tri) -> np.ndarray:
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0)


def _edge_pairs(tri):
    """The edges of a closed surface and the two triangles beside each."""
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(tri)), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, owner = e[order], owner[order]
    if len(e) % 2 or not (e[::2] == e[1::2]).all() or (e[2::2] == e[:-2:2]).all(1).any():
        raise ValueError("the surface is not closed: every edge needs two triangles")
    return e[::2], owner[::2], owner[1::2]


def _normals(points, tri) -> np.ndarray:
    n = np.cross(points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def _feet(p, a, b, c) -> np.ndarray:
    """The point of triangle ``a b c`` closest to ``p``, row by row (broadcasting)."""
    ab, ac, ap = b - a, c - a, p - a
    d = lambda x, y: (x * y).sum(-1)                                        # noqa: E731
    d00, d01, d11, d20, d21 = d(ab, ab), d(ab, ac), d(ac, ac), d(ap, ab), d(ap, ac)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-300)
    v, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    best = a + v[..., None] * ab + w[..., None] * ac
    outside = (v < 0) | (w < 0) | (v + w > 1)
    dist = np.where(outside, np.inf, d(p - best, p - best))
    for s, e in ((a, b), (b, c), (c, a)):
        foot = _on_segment(p, s, e)
        far = d(p - foot, p - foot)
        closer = far < dist
        best = np.where(closer[..., None], foot, best)
        dist = np.where(closer, far, dist)
    return best


def _on_segment(p, a, b) -> np.ndarray:
    ab = b - a
    t = ((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-300)
    return a + np.clip(t, 0.0, 1.0)[..., None] * ab


# ------------------------------------------------------------------------------------------
# a triangle in plain floats (the local steps look at a handful at a time)
# ------------------------------------------------------------------------------------------

def _unit(a, b, c):
    """Unit normal and shape (1 for an equilateral triangle, 0 for a flat one)."""
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    x, y, z = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    twice = math.sqrt(x * x + y * y + z * z)
    wx, wy, wz = vx - ux, vy - uy, vz - uz
    total = (ux * ux + uy * uy + uz * uz + vx * vx + vy * vy + vz * vz
             + wx * wx + wy * wy + wz * wz)
    if twice <= 1e-12 * total:
        return (0.0, 0.0, 0.0), 0.0
    return (x / twice, y / twice, z / twice), 2 * math.sqrt(3) * twice / total


def _dot(u, v) -> float:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def _key(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


class _Remesher:
    """The surface while it changes: triangles by id, the triangles around each node,
    the smooth patch each triangle lies in and the feature line each feature edge is on."""

    def __init__(self, points, tri, size, feature_angle, limit) -> None:
        self.size = size
        self.limit = limit
        self.rng = np.random.default_rng(20261211)
        self.p = [tuple(x) for x in points.tolist()]
        self.tri = dict(enumerate(map(tuple, tri.tolist())))
        self.next = len(self.tri)
        self.star: list[set] = [set() for _ in self.p]
        for t, corners in self.tri.items():
            for v in corners:
                self.star[v].add(t)
        self.features(points, tri, feature_angle)

    def features(self, points, tri, feature_angle) -> None:
        """Find the smooth patches, the feature lines and their corners of the given surface."""
        edges, one, two = _edge_pairs(tri)
        normals = _normals(points, tri)
        turn = (normals[one] * normals[two]).sum(1)
        sharp = turn < math.cos(math.radians(feature_angle))
        sharp = self._without_stubs(points, edges, sharp)
        self._name_patches(len(tri), one[~sharp], two[~sharp])
        self._name_lines(points, edges[sharp], feature_angle)

    # -- features --------------------------------------------------------------------

    def _without_stubs(self, points, edges, sharp) -> np.ndarray:
        """Drop feature lines that end in the open after a short way."""
        sharp = sharp.copy()
        for _ in range(20):
            rows = np.flatnonzero(sharp)
            degree = np.bincount(edges[rows].ravel(), minlength=len(points))
            drop = []
            for line in _chains(edges[rows], degree != 2):
                ends = degree[edges[rows[line]].ravel()]
                length = np.linalg.norm(np.diff(points[edges[rows[line]]], axis=1), axis=2)
                if (ends == 1).any() and length.sum() < _STUB * self.size:
                    drop += rows[line].tolist()
            if not drop:
                break
            sharp[drop] = False
        return sharp

    def _name_patches(self, n: int, one, two) -> None:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        graph = coo_matrix((np.ones(len(one)), (one, two)), shape=(n, n))
        self.patch = dict(enumerate(connected_components(graph, directed=False)[1].tolist()))

    def _name_lines(self, points, edges, angle) -> None:
        degree = np.bincount(edges.ravel(), minlength=len(points))
        self.along: dict[int, list] = {}             # node -> its neighbours on a line
        for u, v in edges.tolist():
            self.along.setdefault(u, []).append(v)
            self.along.setdefault(v, []).append(u)
        corner = (degree != 2) & (degree != 0)
        for v, beside in self.along.items():
            if not corner[v]:
                a, b = points[v] - points[beside[0]], points[beside[1]] - points[v]
                cos = a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-300)
                corner[v] = cos < math.cos(math.radians(angle))
        self.corner = set(np.flatnonzero(corner).tolist())
        self.line: dict[tuple, int] = {}             # feature edge -> number of its line
        for k, rows in enumerate(_chains(edges, corner)):
            for u, v in edges[rows].tolist():
                self.line[_key(u, v)] = k

    def take_reference(self) -> None:
        """Keep the surface as it is now: what the nodes are put back onto."""
        from scipy.spatial import cKDTree

        ids = list(self.tri)
        p, tri = np.array(self.p), np.array([self.tri[t] for t in ids])
        patch = np.array([self.patch[t] for t in ids])
        normal = _normals(p, tri)
        self.ref = {}
        for k in range(patch.max() + 1):
            rows = patch == k
            x = p[tri[rows]]
            self.ref[k] = (cKDTree(x.mean(axis=1)), x, normal[rows])
        lines: dict[int, list] = {}
        for (u, v), k in self.line.items():
            lines.setdefault(k, []).append((self.p[u], self.p[v]))
        self.ref_line = {k: np.array(x) for k, x in lines.items()}

    # -- looking ----------------------------------------------------------------------

    def in_time(self) -> None:
        if over(self.limit):
            raise TimeoutError("the time allowed was over while the surface was meshed")

    def edges_by_length(self):
        """Every edge with its length, as lists."""
        p = np.array(self.p)
        e = _edges(np.array(list(self.tri.values())))
        return e, np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)

    def length(self, u: int, v: int) -> float:
        return math.dist(self.p[u], self.p[v])

    def beside(self, u: int, v: int) -> list[int]:
        return sorted(self.star[u] & self.star[v])

    def others(self, v: int) -> set[int]:
        return {w for t in self.star[v] for w in self.tri[t]} - {v}

    def turns(self, tids, normal: dict) -> float:
        """Smallest cosine between a triangle of ``tids`` and its neighbours across an edge
        that is no feature; ``normal`` has the normals of those about to change."""
        worst = 1.0
        for t in tids:
            a, b, c = self.tri[t]
            mine = normal.get(t) or _unit(self.p[a], self.p[b], self.p[c])[0]
            for u, v in ((a, b), (b, c), (c, a)):
                if _key(u, v) in self.line:
                    continue
                for o in self.star[u] & self.star[v]:
                    if o != t:
                        theirs = normal.get(o) or _unit(*(self.p[w] for w in self.tri[o]))[0]
                        worst = min(worst, _dot(mine, theirs))
        return worst

    # -- changing ---------------------------------------------------------------------

    def replace(self, t: int, corners) -> None:
        for v in self.tri[t]:
            self.star[v].discard(t)
        self.tri[t] = corners
        for v in corners:
            self.star[v].add(t)

    def split(self) -> None:
        for _ in range(60):
            edges, length = self.edges_by_length()
            rows = np.flatnonzero(length > _LONG * self.size)
            if not len(rows):
                return
            self.in_time()
            for u, v in edges[rows[np.argsort(-length[rows], kind="stable")]].tolist():
                # an edge beside a longer one waits: splitting it first makes slivers
                pair = self.beside(u, v)
                mine = self.length(u, v)
                if any(self.length(w, x) > mine * (1 + 1e-9)
                       for t in pair for w in self.tri[t] if w != u and w != v for x in (u, v)):
                    continue
                self.split_edge(u, v, pair)

    def split_edge(self, u: int, v: int, pair) -> None:
        m = len(self.p)
        self.p.append(tuple(0.5 * (a + b) for a, b in zip(self.p[u], self.p[v], strict=True)))
        self.star.append(set())
        for t in pair:
            old = self.tri[t]
            self.replace(t, tuple(m if w == v else w for w in old))
            self.tri[self.next] = new = tuple(m if w == u else w for w in old)
            self.patch[self.next] = self.patch[t]
            for w in new:
                self.star[w].add(self.next)
            self.next += 1
        k = self.line.pop(_key(u, v), None)
        if k is not None:
            self.line[_key(u, m)] = self.line[_key(m, v)] = k
            self.along[m] = [u, v]
            self.along[u] = [m if w == v else w for w in self.along[u]]
            self.along[v] = [m if w == u else w for w in self.along[v]]

    def collapse(self) -> None:
        edges, length = self.edges_by_length()
        rows = np.flatnonzero(length < _SHORT * self.size)
        for n, (u, v) in enumerate(edges[rows[np.argsort(length[rows], kind="stable")]].tolist()):
            if n % 256 == 0:
                self.in_time()
            if not self.star[u] or not self.star[v] or len(self.star[u] & self.star[v]) != 2 \
                    or self.length(u, v) >= _SHORT * self.size:
                continue
            for gone, kept in ((u, v), (v, u)):
                if self.collapse_into(gone, kept):
                    break

    def collapse_into(self, gone: int, kept: int) -> bool:
        """Take node ``gone`` out by pulling it into ``kept``, if the surface bears it."""
        if gone in self.corner:
            return False
        on_line = gone in self.along
        if on_line and _key(gone, kept) not in self.line:
            return False                              # it would leave its feature line
        pair = self.star[gone] & self.star[kept]
        if len(self.others(gone) & self.others(kept)) != 2 or len(self.tri) <= 4:
            return False
        spot = self.p[kept]
        if not on_line and kept not in self.along:
            spot = tuple(0.5 * (a + b) for a, b in zip(self.p[gone], spot, strict=True))
        changed = self.star[gone] ^ self.star[kept]
        if spot is self.p[kept]:
            changed = self.star[gone] - pair
        normal, before, after = {}, 1.0, 1.0
        for t in changed:
            old = self.tri[t]
            was, shape = _unit(*(self.p[w] for w in old))
            now, new = _unit(*(spot if w == gone or w == kept else self.p[w] for w in old))
            for w in old:
                if w != gone and w != kept and math.dist(spot, self.p[w]) > _LONG * self.size:
                    return False
            if _dot(was, now) < _TURN:
                return False
            normal[t] = now
            before, after = min(before, shape), min(after, new)
        if after < 0.3 and after < before:
            return False
        third = None
        if on_line:
            # the line must not be cut short: a ring keeps its shape
            third = next((w for w in self.along[gone] if w != kept), None)
            ahead = [w for w in self.along[kept] if w != gone]
            if third is None or third in ahead or _key(third, kept) in self.line:
                return False
            if kept not in self.corner and not self.bends_little(third, kept, ahead):
                return False
            if third not in self.corner and not self.bends_little(
                    kept, third, [w for w in self.along[third] if w != gone]):
                return False

        worst = self.turns(changed | pair, {})
        saved = [(t, self.tri[t]) for t in self.star[gone]]
        patches = {t: self.patch[t] for t in pair}
        lines = None
        here = self.p[kept]
        for t in pair:
            for w in self.tri[t]:
                self.star[w].discard(t)
            del self.tri[t], self.patch[t]
        for t in list(self.star[gone]):
            self.replace(t, tuple(kept if w == gone else w for w in self.tri[t]))
        self.p[kept] = spot
        if on_line:
            k = self.line.pop(_key(gone, kept))
            del self.line[_key(gone, third)]
            self.line[_key(kept, third)] = k
            lines = (k, self.along.pop(gone), self.along[kept], self.along[third])
            self.along[kept] = [third if w == gone else w for w in self.along[kept]]
            self.along[third] = [kept if w == gone else w for w in self.along[third]]
        if self.turns(changed, normal) >= min(_TURN, worst - 1e-9):
            return True
        # no: put everything back
        self.p[kept] = here
        for t, corners in saved:
            if t in self.tri:
                self.replace(t, corners)
            else:
                self.tri[t], self.patch[t] = corners, patches[t]
                for w in corners:
                    self.star[w].add(t)
        if lines is not None:
            k, self.along[gone], self.along[kept], self.along[third] = lines
            del self.line[_key(kept, third)]
            self.line[_key(gone, kept)] = self.line[_key(gone, third)] = k
        return False

    def bends_little(self, a: int, mid: int, ahead) -> bool:
        """Whether a feature line coming from ``a`` runs on over ``mid`` without a sharp turn."""
        for b in ahead:
            u = [y - x for x, y in zip(self.p[a], self.p[mid], strict=True)]
            v = [y - x for x, y in zip(self.p[mid], self.p[b], strict=True)]
            if _dot(u, v) < _TURN * math.sqrt(_dot(u, u) * _dot(v, v)):
                return False
        return True

    def flip(self) -> None:
        for _ in range(3):
            self.in_time()
            count = 0
            near: set[int] = set()                    # nodes of triangles flipped just now
            for (u, v), better in zip(*self.flips(), strict=True):
                if not better and not (u in near and v in near):
                    continue
                if _key(u, v) not in self.line:
                    around = self.others_beside(u, v)
                    if self.flip_edge(u, v):
                        near.update((u, v, *around))
                        count += 1
            if not count:
                return

    def others_beside(self, u: int, v: int) -> set[int]:
        return {w for t in self.star[u] & self.star[v] for w in self.tri[t]} - {u, v}

    def flips(self) -> tuple[list, list]:
        """Every edge, and whether a flip raises the smallest angle beside it: worked out for
        all at once, as few do."""
        tri = np.array(list(self.tri.values()))
        edges, one, two = _edge_pairs(tri)
        p = np.array(self.p)
        a, b = (tri[t].sum(axis=1) - edges.sum(axis=1) for t in (one, two))
        pu, pv, pa, pb = p[edges[:, 0]], p[edges[:, 1]], p[a], p[b]
        now = np.minimum(_least_angles(pu, pv, pa), _least_angles(pu, pv, pb))
        then = np.minimum(_least_angles(pu, pa, pb), _least_angles(pv, pa, pb))
        return edges.tolist(), (then > now).tolist()

    def flip_edge(self, u: int, v: int) -> bool:
        pair = self.beside(u, v)
        if len(pair) != 2:
            return False
        s, t = pair
        corners = self.tri[s]
        k = corners.index(u)
        if corners[(k + 1) % 3] != v:                 # s runs u -> v, t the other way
            s, t = t, s
        a = next(w for w in self.tri[s] if w != u and w != v)
        b = next(w for w in self.tri[t] if w != u and w != v)
        if a == b or self.star[a] & self.star[b]:
            return False
        pu, pv, pa, pb = self.p[u], self.p[v], self.p[a], self.p[b]
        if _smallest_angle(pu, pb, pa, pv) <= _smallest_angle(pu, pv, pa, pb, beside=True) + 1e-6:
            return False
        n1, _ = _unit(pu, pv, pa)
        n2, _ = _unit(pv, pu, pb)
        m1, q1 = _unit(pu, pb, pa)
        m2, q2 = _unit(pb, pv, pa)
        flat = _dot(n1, n2)
        if min(q1, q2) <= 0 or _dot(m1, m2) < min(_TURN, flat) or min(
                _dot(m, n) for m in (m1, m2) for n in (n1, n2)) < min(_TURN, flat):
            return False
        normal = {s: m1, t: m2}
        before = self.turns(pair, {})
        old = self.tri[s], self.tri[t]
        self.replace(s, (u, b, a))
        self.replace(t, (b, v, a))
        if self.turns(pair, normal) < min(_TURN, before - 1e-9):
            self.replace(s, old[0])
            self.replace(t, old[1])
            return False
        return True

    def smooth(self, shake: float) -> None:
        self.in_time()
        ids = list(self.tri)
        p, tri = np.array(self.p), np.array([self.tri[t] for t in ids])
        normal = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
        area = np.linalg.norm(normal, axis=1)
        mid, weight, up = np.zeros_like(p), np.zeros(len(p)), np.zeros_like(p)
        for k in range(3):
            np.add.at(mid, tri[:, k], area[:, None] * p[tri].mean(axis=1))
            np.add.at(weight, tri[:, k], area)
            np.add.at(up, tri[:, k], normal)
        up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-300)
        patch_of = np.full(len(p), -1)
        patch_of[tri.ravel()] = np.repeat([self.patch[t] for t in ids], 3)
        patch_of[list(self.along)] = -1

        goal = p.copy()
        noise = self.rng.uniform(-shake, shake, p.shape) * self.size
        for k, (tree, x, ref_normal) in self.ref.items():
            rows = np.flatnonzero(patch_of == k)
            if len(rows):
                move = mid[rows] / weight[rows, None] + noise[rows] - p[rows]
                move -= (move * up[rows]).sum(1, keepdims=True) * up[rows]
                goal[rows] = _back(tree, x, ref_normal, p[rows] + move, up[rows])
        lines: dict[int, list] = {}
        for v, beside in self.along.items():
            if v not in self.corner and self.star[v]:
                lines.setdefault(self.line[_key(v, beside[0])], []).append(v)
        for k, nodes in lines.items():
            a, b = (p[[self.along[v][j] for v in nodes]] for j in (0, 1))
            seg = self.ref_line[k]
            want = (0.5 * (a + b) + noise[nodes])[:, None]
            feet = _on_segment(want, seg[None, :, 0], seg[None, :, 1])
            far = ((feet - want) ** 2).sum(-1)
            goal[nodes] = feet[np.arange(len(nodes)), far.argmin(axis=1)]

        for v in np.flatnonzero((goal != p).any(axis=1)).tolist():
            self.move(v, goal[v])

    def move(self, v: int, goal) -> None:
        """Move a node to ``goal``, or half way, unless a triangle folds or gets worse."""
        star = self.star[v]
        here = self.p[v]
        old = {t: _unit(*(self.p[w] for w in self.tri[t])) for t in star}
        least = min((q for _, q in old.values()), default=0.0)
        worst = None
        for part in (1.0, 0.5):
            if part == 1.0:
                spot = tuple(float(x) for x in goal)
            elif v in self.along:
                return                                # half way is off a bent line
            else:
                spot = tuple(0.5 * (a + b) for a, b in zip(here, spot, strict=True))
            normal, good = {}, True
            for t in star:
                n, q = _unit(*(spot if w == v else self.p[w] for w in self.tri[t]))
                if _dot(n, old[t][0]) < _TURN or q < min(least, 0.5):
                    good = False
                    break
                normal[t] = n
            if not good:
                continue
            if worst is None:
                worst = self.turns(star, {})
            self.p[v] = spot
            if self.turns(star, normal) >= min(_TURN, worst - 1e-9):
                return
            self.p[v] = here

    def result(self):
        tri = np.array(list(self.tri.values()), dtype=np.int64)
        used, tri = np.unique(tri, return_inverse=True)
        return np.array(self.p)[used], tri.reshape(-1, 3)


def _chains(edges, stop) -> list[np.ndarray]:
    """Rows of ``edges`` by the line they form; a line ends at nodes where ``stop``."""
    if not len(edges):
        return []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    rows = np.repeat(np.arange(len(edges)), 2)
    nodes = edges.ravel()
    go = ~stop[nodes]
    n = len(edges)
    graph = coo_matrix((np.ones(go.sum()), (rows[go], n + nodes[go])),
                       shape=(n + len(stop),) * 2)
    label = connected_components(graph, directed=False)[1][:n]
    order = np.argsort(label, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(label[order])) + 1)


def _back(tree, x, normal, p, up) -> np.ndarray:
    """``p`` onto the triangles ``x``: the closest foot on one that faces the way ``up`` does,
    so that a node does not jump through a thin wall."""
    k = min(16, len(x))
    near = tree.query(p, k=k)[1].reshape(len(p), k)
    corners = x[near]
    feet = _feet(p[:, None], corners[:, :, 0], corners[:, :, 1], corners[:, :, 2])
    far = ((feet - p[:, None]) ** 2).sum(-1)
    away = (normal[near] * up[:, None]).sum(-1) < 0.3
    far = np.where(away, far + 1e6 * (far.max() + 1e-300), far)
    return feet[np.arange(len(p)), far.argmin(axis=1)]


def _least_angles(a, b, c) -> np.ndarray:
    """Smallest angle of each triangle, as minus its cosine (:func:`_smallest_angle`)."""
    out = np.full(len(a), 1.0)
    for o, p, q in ((a, b, c), (b, c, a), (c, a, b)):
        u, v = p - o, q - o
        size = np.sqrt(np.maximum((u * u).sum(1) * (v * v).sum(1), 1e-300))
        out = np.minimum(out, -(u * v).sum(1) / size)
    return out


def _smallest_angle(a, b, c, d, beside: bool = False) -> float:
    """Smallest angle (as minus its cosine) of triangles ``a b c`` and ``b d c``, or with
    ``beside`` of ``a b c`` and ``b a d``."""
    least = 1.0
    for x, y, z in ((a, b, c), (b, a, d) if beside else (b, d, c)):
        for o, p, q in ((x, y, z), (y, z, x), (z, x, y)):
            u = (p[0] - o[0], p[1] - o[1], p[2] - o[2])
            v = (q[0] - o[0], q[1] - o[1], q[2] - o[2])
            least = min(least, -_dot(u, v) / math.sqrt(max(_dot(u, u) * _dot(v, v), 1e-300)))
    return least
