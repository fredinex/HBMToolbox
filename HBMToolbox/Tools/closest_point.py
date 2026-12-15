"""The closest point on a triangulated surface to each of a set of points.

Replaces a ``vtkCellLocator`` for exactly one question -- "where does this
point land on that mesh, and perpendicular to which face" -- which is all
a node projection ever asked one. Two passes, the way the library's
own :mod:`HBMToolbox.GlView.surface` is one real algorithm rather than a
framework: a :class:`~scipy.spatial.cKDTree` over triangle *centres* finds a
handful of candidates fast, and the exact point-on-triangle geometry
(Ericson, *Real-Time Collision Detection*, 5.1.5) is checked only against
those, not against the whole mesh.

The candidate radius is provably enough to have caught the true nearest
triangle: a triangle can be no closer to a point than its centroid distance
minus its own *reach* -- the farthest any of its three corners sits from that
centroid, an upper bound on how far the triangle strays from it -- so a ball
of the nearest centroid's distance plus the *widest* reach in the whole mesh
around the query point cannot exclude the winner. Simple and correct rather
than tight: one very large triangle among many small ones pulls every query's
candidate set wider than it needs to be, which is a performance question, not
a correctness one. Most points are settled sooner: their few nearest centres are
tried for all points at once, and a point whose best foot is nearer than any
other triangle can come needs no ball at all (:meth:`SurfaceLocator.nearest`).

:func:`nearest_on_surface` answers the geometry question alone (a foot, its
triangle, the distance); :func:`project_onto_surface` is Node Project's own
question -- "move this point onto the surface, offset along the surface's own
normal, on the side it started on" -- the same one
a projection of points once asked of VTK.
"""

from __future__ import annotations

import itertools

import numpy as np

#: Point-triangle pairs worked on at once when a point needs its whole ball.
_PAIRS = 2_000_000


def triangle_normals(vertices, triangles) -> np.ndarray:
    """Unit normal per row of *triangles*, from the corners' cross product.

    A degenerate triangle (zero area) gets the zero vector rather than a
    ``NaN``-poisoned one -- there is no face to be perpendicular to, and a
    caller asking what to do about that is better served by a vector that
    contributes nothing than by one that turns every sum touching it into
    ``NaN``.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    a, b, c = (vertices[triangles[:, 0]], vertices[triangles[:, 1]],
              vertices[triangles[:, 2]])
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return np.divide(n, length, out=np.zeros_like(n), where=length > 0)


def _closest_on_triangles(p, a, b, c) -> np.ndarray:
    """The closest point on each of a batch of triangles to the one point *p*
    (or to the point of its row, ``p`` an ``(n, 3)`` array).

    Ericson's seven-region method, vectorised over the triangle axis: the
    regions partition the plane the triangle spans, and are visited in the
    same order the scalar algorithm's early returns would, each one claiming
    only the rows nothing earlier already has.
    """
    ab, ac, ap = b - a, c - a, p - a
    n = a.shape[0]
    out = np.empty((n, 3), dtype=np.float64)
    remaining = np.ones(n, dtype=bool)

    def claim(mask, value: np.ndarray) -> None:
        """*value* is ``(n, 3)``, one candidate point per row -- only the
        rows both *mask* and still-``remaining`` are written."""
        nonlocal remaining
        take = remaining & mask
        out[take] = value[take]
        remaining &= ~take

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    claim((d1 <= 0) & (d2 <= 0), a)                     # vertex A

    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    claim((d3 >= 0) & (d4 <= d3), b)                    # vertex B

    vc = d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(remaining, d1 / (d1 - d3), 0.0)
    claim((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + v[:, None] * ab)   # edge AB

    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    claim((d6 >= 0) & (d5 <= d6), c)                    # vertex C

    vb = d5 * d2 - d1 * d6
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(remaining, d2 / (d2 - d6), 0.0)
    claim((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + w[:, None] * ac)   # edge AC

    va = d3 * d6 - d5 * d4
    e43, e56 = d4 - d3, d5 - d6
    with np.errstate(divide="ignore", invalid="ignore"):
        w2 = np.where(remaining, e43 / (e43 + e56), 0.0)
    claim((va <= 0) & (e43 >= 0) & (e56 >= 0), b + w2[:, None] * (c - b))  # edge BC

    if remaining.any():                                  # the face interior
        denom = va + vb + vc
        with np.errstate(divide="ignore", invalid="ignore"):
            v2 = np.where(remaining, vb / denom, 0.0)
            w3 = np.where(remaining, vc / denom, 0.0)
        claim(remaining, a + v2[:, None] * ab + w3[:, None] * ac)

    return out


class SurfaceLocator:
    """A triangulated surface prepared once for many closest-point questions.

    The candidate search's tree over triangle centres, the widest reach and the
    face normals are built here and not per call: a caller that asks again and
    again of the same surface -- a smoothing sweep putting its nodes back on
    it, iteration after iteration -- would otherwise rebuild all three every
    time, which on a body-sized base part is the whole of the cost.
    """

    def __init__(self, vertices, triangles, *, backend: str | None = None) -> None:
        from scipy.spatial import cKDTree

        if backend not in (None, "python", "rust"):
            raise ValueError(f"unknown backend {backend!r} (None, 'python', 'rust')")
        self._backend = backend
        self._rust_surface = None

        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
        if self.triangles.shape[0] == 0:
            raise ValueError("the surface has no triangles to project onto")
        a, b, c = (self.vertices[self.triangles[:, 0]],
                   self.vertices[self.triangles[:, 1]],
                   self.vertices[self.triangles[:, 2]])
        self._corners = (a, b, c)
        centroids = (a + b + c) / 3.0
        reach = np.maximum.reduce([np.linalg.norm(a - centroids, axis=1),
                                  np.linalg.norm(b - centroids, axis=1),
                                  np.linalg.norm(c - centroids, axis=1)])
        # See the module docstring: nearest-centroid distance plus the widest
        # reach in the mesh is a provable, if not tight, bound on how far a
        # candidate search has to reach.
        self._widest = float(reach.max())
        self._tree = cKDTree(centroids)
        self.normals = triangle_normals(self.vertices, self.triangles)

    def nearest(self, points):
        """``(feet, triangle_ids, distances)`` -- see :func:`nearest_on_surface`.

        The nearest few triangle centres of every point are tried at once; a point
        whose best foot is nearer than any triangle beyond them can come (the
        farthest of them minus the widest reach) is settled. The others try more
        centres, and the last few the whole ball of :meth:`_one`. Of triangles
        equally near, the lowest index wins.

        With the compiled extension (the default, ``backend`` ``"rust"`` insists on it) the
        same question is answered by a bounding-volume hierarchy in Rust, with the same
        point-triangle test and tie rule; ``backend="python"`` keeps the code below.
        """
        points = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if self._backend != "python":
            surface = self._compiled()
            if surface is not None:
                return surface.nearest(np.ascontiguousarray(points))
        n = points.shape[0]
        feet = np.empty((n, 3), dtype=np.float64)
        triangle_ids = np.empty(n, dtype=np.int64)
        distances = np.empty(n, dtype=np.float64)
        n_tri = len(self.triangles)
        todo = np.arange(n)
        k = min(8, n_tri)
        while len(todo) and k <= 32:
            done = self._batch(points, todo, k, n_tri, feet, triangle_ids, distances)
            todo = todo[~done]
            if k == n_tri:
                break
            k = min(4 * k, n_tri)
        if len(todo):
            self._balls(points, todo, feet, triangle_ids, distances)
        return feet, triangle_ids, distances

    def _compiled(self):
        """The compiled structure of this surface (made once), or ``None`` without the extension."""
        if self._rust_surface is None:
            try:
                from HBMToolbox.DynaParser import _dynaparser_rs as mod
            except ImportError:
                mod = None
            if mod is None or not hasattr(mod, "GridSurface"):
                if self._backend == "rust":
                    raise RuntimeError("the compiled closest-point search is not available "
                                       "(build it with DynaParser/_rust/build.sh)")
                return None
            self._rust_surface = mod.GridSurface(np.ascontiguousarray(self.vertices),
                                                 np.ascontiguousarray(self.triangles))
        return self._rust_surface

    def _balls(self, points, rows, feet, triangle_ids, distances) -> None:
        """Settle ``rows`` from every triangle in the provable ball, in chunks of
        about :data:`_PAIRS` point-triangle pairs."""
        a, b, c = self._corners
        nearest_centroid, _ = self._tree.query(points[rows], k=1)
        balls = self._tree.query_ball_point(points[rows], nearest_centroid + self._widest,
                                            return_sorted=True)
        sizes = np.fromiter((len(x) for x in balls), dtype=np.int64, count=len(rows))
        lo = 0
        while lo < len(rows):
            hi = lo + max(1, int(np.searchsorted(np.cumsum(sizes[lo:]), _PAIRS)))
            hi = min(hi, len(rows))
            idx = np.fromiter(itertools.chain.from_iterable(balls[lo:hi]), dtype=np.int64,
                              count=int(sizes[lo:hi].sum()))
            seg = np.repeat(np.arange(hi - lo), sizes[lo:hi])
            p = points[rows[lo:hi]][seg]
            with np.errstate(invalid="ignore", divide="ignore"):
                foot = _closest_on_triangles(p, a[idx], b[idx], c[idx])
            d = np.linalg.norm(foot - p, axis=1)
            d = np.where(np.isfinite(d), d, np.inf)
            # per point: the nearest, of equals the lowest index (the ball is sorted)
            pick = np.lexsort((d, seg))
            pick = pick[np.r_[True, seg[pick][1:] != seg[pick][:-1]]]
            take = rows[lo:hi][seg[pick]]
            feet[take], triangle_ids[take], distances[take] = foot[pick], idx[pick], d[pick]
            for i in np.flatnonzero(~np.isfinite(d[pick])).tolist():
                at = int(take[i])
                feet[at], triangle_ids[at], distances[at] = self._one(points[at])
            lo = hi

    def _batch(self, points, rows, k, n_tri, feet, triangle_ids, distances) -> np.ndarray:
        """Settle ``rows`` from their ``k`` nearest centres where that is provably
        enough; returns the mask of those settled."""
        a, b, c = self._corners
        reach, idx = self._tree.query(points[rows], k=k)
        reach, idx = reach.reshape(len(rows), k), idx.reshape(len(rows), k)
        idx = np.sort(idx, axis=1)                   # ties go to the lowest index
        flat = idx.ravel()
        p = np.repeat(points[rows], k, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            foot = _closest_on_triangles(p, a[flat], b[flat], c[flat])
        d = np.linalg.norm(foot - p, axis=1).reshape(len(rows), k)
        d = np.where(np.isfinite(d), d, np.inf)
        best = np.argmin(d, axis=1)
        best_d = d[np.arange(len(rows)), best]
        settled = np.isfinite(best_d)
        if k < n_tri:
            # strictly nearer than anything beyond: no tie with an unseen triangle
            settled &= best_d < reach[:, -1] - self._widest
        take = rows[settled]
        pick = np.flatnonzero(settled) * k + best[settled]
        feet[take] = foot[pick]
        triangle_ids[take] = flat[pick]
        distances[take] = best_d[settled]
        return settled

    def _one(self, point):
        """``(foot, triangle id, distance)`` of one point, from every triangle whose
        centre lies within the provable radius."""
        a, b, c = self._corners
        nearest_centroid, _ = self._tree.query(point, k=1)
        idx = np.sort(np.asarray(self._tree.query_ball_point(
            point, nearest_centroid + self._widest), dtype=np.int64))
        with np.errstate(invalid="ignore", divide="ignore"):
            foot = _closest_on_triangles(point, a[idx], b[idx], c[idx])
        d = np.linalg.norm(foot - point, axis=1)
        # A triangle with no area (a collapsed shell, three nodes on a
        # line) comes out of the region test as NaN. Its edges belong to
        # its neighbours, so it is simply not a candidate -- and where
        # every candidate is one, the nearest of their corners is the
        # answer rather than NaN.
        finite = np.isfinite(d)
        if not finite.any():
            corners = np.stack([a[idx], b[idx], c[idx]], axis=1).reshape(-1, 3)
            dc = np.linalg.norm(corners - point, axis=1)
            k = int(np.argmin(dc))
            return corners[k], idx[k // 3], dc[k]
        d = np.where(finite, d, np.inf)
        best = int(np.argmin(d))
        return foot[best], idx[best], d[best]

    def project(self, points, *, offset: float = 0.0):
        """``(projected, triangle_ids)`` -- see :func:`project_onto_surface`."""
        points = np.atleast_2d(np.asarray(points, dtype=np.float64))
        feet, triangle_ids, _ = self.nearest(points)
        normals = self.normals[triangle_ids]
        side = np.einsum("ij,ij->i", points - feet, normals)
        sign = np.where(side >= 0, 1.0, -1.0)
        return feet + (offset * sign)[:, None] * normals, triangle_ids


def nearest_on_surface(vertices, triangles, points):
    """The closest point on the surface ``vertices[triangles]`` to each row
    of *points*.

    Returns ``(feet, triangle_ids, distances)``: *feet* is ``(n, 3)``, the
    nearest point itself; *triangle_ids* says which row of *triangles* it
    landed on; *distances* is how far it was. Raises :class:`ValueError` for
    a surface with no triangles at all -- there is nowhere for a point to go.
    Asking the same surface more than once: :class:`SurfaceLocator`.
    """
    return SurfaceLocator(vertices, triangles).nearest(points)


def project_onto_surface(vertices, triangles, points, *, offset: float = 0.0):
    """Perpendicular projection of each point onto the surface, offset along
    the landing triangle's own normal, towards the side the point started on.

    Returns ``(projected, triangle_ids)`` -- what Node Project answered through
    a ``vtkCellLocator`` and ``vtkPolyDataNormals`` before, from one call over
    plain arrays. Asking the same surface more than once:
    :class:`SurfaceLocator`.
    """
    return SurfaceLocator(vertices, triangles).project(points, offset=offset)
