"""An inward offset layer of seed points under the hull.

The Delaunay start mesh joins hull nodes only to hull nodes. Where the skin is
nearly flat, two neighbouring hull triangles that are almost coplanar (an edge
wedge of 165 to 176 deg) give a tet of four hull nodes that is flat, and no
local move cures it: its neighbours are flat as well, its nodes cannot move and
the room a good tet needs is occupied by the flat ones. Such a tet is not forced
by the hull: a node about half an edge length below the wedge makes two tets
that stand on the hull triangles at about 50 deg.

So the points are put there *before* the tets are made. One seed lies under
each hull node (``mode="node"``) or under each hull triangle (``"face"``), at a
depth ``alpha`` times the local edge length, on the inward normal, and joins the
Delaunay construction with the hull nodes. The rules that keep a seed harmless:

* The normal at a node is the angle-weighted mean of the unit normals of its
  triangles. At a sharp edge or corner its length ``r`` (1 on a plane, below 1
  where the skin bends) is less than one, and the seed goes ``depth / r`` along
  it, which is the point whose distance to each of the neighbouring faces is
  ``depth`` (for a bend that is symmetric); ``r`` is clamped to at least 0.5.
* A thin region gets no seeds. The thickness of the body along the normal is
  measured by a ray; where it is less than ``min_thickness`` local edge lengths
  (a plate, a blade, a fold) the seed is dropped whatever its depth: a layer of
  seeds a fraction of an edge length under a skin whose triangles are longer than
  the body is thick makes thin tets between the seeds and the far wall, and the
  ordinary mesh with the moves of the refinement does better there (measured on
  a plate 0.65 edge lengths thick).
* A seed must lie strictly inside the body and keep ``clear * depth`` from every
  hull triangle (not only its own: a pocket or a spike is where another part of
  the skin is near). If it does not, the seed goes to the middle of the thickness
  along the normal, and failing that its depth is shortened in steps; either way
  not below ``min_depth`` times the full depth. If nothing fits the seed is
  dropped.
* Seeds that are too near each other (nearer than ``gap`` times the local
  length) are thinned out greedily, deepest seeds first, ties by the order of
  the hull points: the result depends on the hull and the constants, not on the
  order in which triangles are listed.

Distances are exact point-triangle distances; whether a point is inside is
decided by the crossing parity of a ray (see :mod:`._refine_seed`).
"""

from __future__ import annotations

import itertools

import numpy as np

from ._refine_seed import inside_body, surface_distance

#: Depth of a seed in local edge lengths.
ALPHA = 0.5
#: A seed keeps this fraction of its depth from every hull triangle.
CLEAR = 0.7
#: The shortest depth tried, as a fraction of the full depth.
MIN_DEPTH = 0.75
#: Where the body is thinner than this many local edge lengths there are no seeds.
MIN_THICKNESS = 1.0
#: Seeds nearer than this fraction of the local length are thinned.
GAP = 0.5
#: A seed is moved by up to this fraction of its depth in each coordinate, by a
#: fixed pseudo-random sequence: on a regular skin the offset layer is a regular
#: lattice, whose cospherical points make Delaunay tets of zero volume.
JITTER = 0.05

_SHRINK = (1.0, 0.85, 0.7, 0.57, 0.45)


def triangle_geometry(points: np.ndarray, tri: np.ndarray):
    """Unit normals ``(m, 3)`` (right-hand rule of the winding) and corner angles ``(m, 3)``."""
    a, b, c = points[tri[:, 0]], points[tri[:, 1]], points[tri[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    n = n / np.where(ln > 0.0, ln, 1.0)[:, None]
    ang = np.empty((len(tri), 3))
    for k, (p, q, r) in enumerate(((a, b, c), (b, c, a), (c, a, b))):
        u, v = q - p, r - p
        cos = np.einsum("ij,ij->i", u, v) / np.maximum(
            np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-300)
        ang[:, k] = np.arccos(np.clip(cos, -1.0, 1.0))
    return n, ang


def _mean_edge(points: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Mean length of the three edges of each triangle."""
    t = points[tri]
    return (np.linalg.norm(t[:, 1] - t[:, 0], axis=1) + np.linalg.norm(t[:, 2] - t[:, 1], axis=1)
            + np.linalg.norm(t[:, 0] - t[:, 2], axis=1)) / 3.0


def _candidates(points: np.ndarray, tri: np.ndarray, mode: str):
    """``(base, direction, length, r, key)`` of every possible seed.

    ``base`` is the node or triangle centre the seed hangs under, ``direction``
    the inward unit direction, ``length`` the local edge length, ``r`` the
    flatness of the normal (1 for a triangle) and ``key`` the node or triangle
    index, for tie-breaking.
    """
    n, ang = triangle_geometry(points, tri)
    edge = _mean_edge(points, tri)
    area_ok = np.linalg.norm(np.cross(points[tri[:, 1]] - points[tri[:, 0]],
                                      points[tri[:, 2]] - points[tri[:, 0]]), axis=1) > 0.0
    if mode == "face":
        rows = np.flatnonzero(area_ok)
        return (points[tri[rows]].mean(axis=1), -n[rows], edge[rows], np.ones(len(rows)), rows)
    nodes = np.unique(tri[area_ok])
    slot = np.full(int(tri.max()) + 1, -1, dtype=np.int64)
    slot[nodes] = np.arange(len(nodes))
    acc = np.zeros((len(nodes), 3))
    wsum = np.zeros(len(nodes))
    length = np.zeros(len(nodes))
    count = np.zeros(len(nodes))
    for k in range(3):
        s = slot[tri[area_ok, k]]
        np.add.at(acc, s, n[area_ok] * ang[area_ok, k][:, None])
        np.add.at(wsum, s, ang[area_ok, k])
        np.add.at(length, s, edge[area_ok])
        np.add.at(count, s, 1.0)
    mean = acc / np.maximum(wsum, 1e-300)[:, None]
    r = np.linalg.norm(mean, axis=1)
    ok = r > 1e-9
    return (points[nodes[ok]], -mean[ok] / r[ok][:, None],
            (length / np.maximum(count, 1.0))[ok], r[ok], nodes[ok])


def _thickness(base: np.ndarray, direction: np.ndarray, tri_pts: np.ndarray, tmin: np.ndarray,
               cap: np.ndarray | None = None, pairs: int = 2_000_000) -> np.ndarray:
    """Distance along each ray ``base + t * direction`` to its first triangle past ``tmin``.

    With ``cap``, a ray only looks as far as its cap: a first hit beyond it comes back as
    ``inf``. Only the triangles near the ray's reach are then tried (a k-d tree over their
    centres), not all of them -- the difference between linear and quadratic in the size of
    the hull. ``direction`` is a unit vector. Worked on in batches of about ``pairs``
    ray-triangle pairs.
    """
    v0 = tri_pts[:, 0]
    e1 = tri_pts[:, 1] - v0
    e2 = tri_pts[:, 2] - v0
    scale = 1e-14 * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    out = np.full(len(base), np.inf)
    if cap is None:
        step = max(1, pairs // max(len(tri_pts), 1))
        rows = (np.repeat(np.arange(s, min(s + step, len(base))), len(tri_pts))
                for s in range(0, len(base), step))
        tris = (np.tile(np.arange(len(tri_pts)), min(step, len(base) - s))
                for s in range(0, len(base), step))
        limit = np.full(len(base), np.inf)
    else:
        from scipy.spatial import cKDTree

        centre = tri_pts.mean(axis=1)
        reach = float(np.linalg.norm(tri_pts - centre[:, None], axis=2).max())
        balls = cKDTree(centre).query_ball_point(base, cap + reach)
        sizes = np.fromiter((len(b) for b in balls), dtype=np.int64, count=len(base))
        ends = np.cumsum(sizes)
        rows, tris, lo = [], [], 0
        while lo < len(base):
            hi = max(lo + 1, int(np.searchsorted(ends, (ends[lo - 1] if lo else 0) + pairs)))
            hi = min(hi, len(base))
            rows.append(np.repeat(np.arange(lo, hi), sizes[lo:hi]))
            tris.append(np.fromiter(itertools.chain.from_iterable(balls[lo:hi]),
                                    dtype=np.int64, count=int(sizes[lo:hi].sum())))
            lo = hi
        limit = cap
    for ray, k in zip(rows, tris, strict=True):
        if not len(ray):
            continue
        o, d = base[ray], direction[ray]
        a, b = e1[k], e2[k]
        pv = np.cross(d, b)
        det = np.einsum("ij,ij->i", a, pv)
        ok = np.abs(det) > scale[k]
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - v0[k]
        u = np.einsum("ij,ij->i", tv, pv) * inv
        qv = np.cross(tv, a)
        v = np.einsum("ij,ij->i", d, qv) * inv
        t = np.einsum("ij,ij->i", b, qv) * inv
        hit = (ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > tmin[ray])
               & (t <= limit[ray]))
        np.minimum.at(out, ray[hit], t[hit])
    return out


def offset_seeds(points: np.ndarray, tri: np.ndarray, *, alpha: float = ALPHA, mode: str = "node",
                 clear: float = CLEAR, min_depth: float = MIN_DEPTH, gap: float = GAP,
                 min_thickness: float = MIN_THICKNESS, jitter: float = JITTER,
                 backend: str | None = None) -> np.ndarray:
    """Seed points ``(m, 3)`` strictly inside the hull, one offset layer under the skin.

    ``points``/``tri`` are the hull's points and oriented triangles (outward
    normals). ``alpha`` is the depth in local edge lengths (``<= 0``: none),
    ``mode`` ``"node"`` or ``"face"``; ``clear``, ``min_depth``, ``gap`` and
    ``min_thickness`` are the safety constants described in the module
    docstring, ``jitter`` the size of the final pseudo-random displacement. The
    result is deterministic and does not depend on the order of the triangles. ``backend``
    is that of :func:`~._refine_seed.inside_body`.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    tri = np.asarray(tri, dtype=np.int64).reshape(-1, 3)
    if alpha <= 0.0 or not len(tri):
        return np.empty((0, 3))
    if mode not in ("node", "face"):
        raise ValueError("mode must be 'node' or 'face'")
    base, direction, length, r, key = _candidates(points, tri, mode)
    if not len(base):
        return np.empty((0, 3))
    r = np.maximum(r, 0.5)
    tri_pts = points[tri]
    reach = alpha * float(length.max()) / float(r.min()) * 1.01
    depth = np.zeros(len(base))
    seeds = np.zeros((len(base), 3))
    todo = np.arange(len(base))

    def attempt(idx: np.ndarray, shrink: np.ndarray) -> None:
        nonlocal todo
        d = alpha * length[idx] * shrink
        p = base[idx] + direction[idx] * (d / r[idx])[:, None]
        good = (inside_body(p, tri_pts, backend=backend)
                & (surface_distance(p, tri_pts, reach, backend=backend) >= clear * d))
        depth[idx[good]] = shrink[good]
        seeds[idx[good]] = p[good]
        todo = np.setdiff1d(todo, idx[good], assume_unique=True)

    # how thick the body is matters only up to where it decides something: below
    # min_thickness edges a seed is dropped, below 2 alpha / r edges it goes at half depth
    cap = np.maximum(min_thickness, 2.0 * alpha / r) * length * 1.001
    thick_all = _thickness(base, direction, tri_pts, 1e-7 * length, cap)
    todo = todo[thick_all >= min_thickness * length]
    attempt(todo, np.ones(len(todo)))
    if len(todo):
        # the full depth does not fit: half the thickness along the normal instead
        mid = r[todo] * thick_all[todo] / 2.0 / (alpha * length[todo])
        sel = (mid >= min_depth) & (mid < 1.0)
        if sel.any():
            attempt(todo[sel], mid[sel])
    for shrink in _SHRINK[1:]:
        if shrink < min_depth - 1e-12 or not len(todo):
            break
        attempt(todo, np.full(len(todo), shrink))
    kept = depth > 0.0
    if not kept.any():
        return np.empty((0, 3))
    seeds, depth, length, key = seeds[kept], depth[kept], length[kept], key[kept]
    # thin out: deepest first (full depth is the best placed), ties by hull order
    order = np.lexsort((key, -depth))
    seeds, length, depth = seeds[order], length[order], depth[order]
    keep = _independent(seeds, gap * length)
    seeds, move = seeds[keep], (alpha * length * depth)[keep]
    if jitter > 0.0:
        rng = np.random.default_rng(20241201)
        seeds = seeds + rng.uniform(-1.0, 1.0, seeds.shape) * (jitter * move)[:, None]
    return seeds


def _independent(points: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """Indices of a greedy subset in which no point is within ``radius`` of an earlier kept one."""
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    alive = np.ones(len(points), bool)
    keep = []
    for i in range(len(points)):
        if not alive[i]:
            continue
        keep.append(i)
        for j in tree.query_ball_point(points[i], max(float(radius[i]), 0.0)):
            if j > i:
                alive[j] = False
    return np.array(keep, dtype=np.int64)
