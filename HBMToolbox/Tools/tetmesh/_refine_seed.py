"""Interior seed points: a well-spaced lattice that follows the sizing field.

The mesh recovery connects the hull nodes among themselves, so a start mesh is
made of tets whose four nodes all lie on the skin: where the skin is nearly
flat they are flat slivers, and no local move gets rid of them, because the
nodes are fixed and the volume a flat tet occupies has no room for a new one.
Refining by splitting the tets that are too big does not help either (the
sliver is not big), and splitting edges of slivers makes more slivers.

What does help is to put points where a good mesh has them *before* judging
any tet: a body-centred-cubic lattice, whose Delaunay tets are the best that
space-filling tets can be, at the spacing the sizing field asks for, kept
away from the skin (its triangles, not only its nodes) by a fraction of the
local size so that the first layer of tets under a triangle stands on it
instead of lying flat. Each point is then
inserted Delaunay style (the cavity machinery of :class:`~._refine_mesh.Mesh`),
which swallows the flat tets whose circumspheres contain it.

The spacing follows the field in levels of a factor of root two (the lattice
of level ``k`` has nearest-neighbour distance ``d0 / sqrt(2)**k``); a point of
level ``k`` is used where the field asks for a spacing between ``d_k`` and
``sqrt(2) d_k``, so the lattice is coarse where the field is and fine where it
is (near small hull triangles), with the abrupt change at a level boundary
left to flips and smoothing. A point must also keep ``0.7 s`` from every
earlier one. Whether a point lies inside the body is decided by casting a ray
through the hull triangles.
"""

from __future__ import annotations

import math

import numpy as np

#: A seed keeps this fraction of the local size from the skin.
SKIN_DISTANCE = 0.6

#: Lattice spacing as a fraction of the local size (the lattice's tets come out
#: about 1.1 times the volume of a regular tet of that edge, so this keeps them
#: under the volume the field allows).
SPACING = 0.85

#: A seed keeps this fraction of the local size from every earlier seed.
MIN_GAP = 0.7

#: Most lattice points generated for one level (a guard against a field that
#: asks for a fine lattice over a large box).
MAX_CANDIDATES = 3_000_000


#: The ray of :func:`inside_body`; the compiled version casts the same one.
_RAY = np.array([0.5612984, 0.3141592, 0.7654321])
_RAY /= np.linalg.norm(_RAY)


def _rust_module(backend: str | None):
    """The extension module with the seed queries, ``None`` for the Python ones.

    ``backend`` is that of :func:`~.refine.refine`: ``"python"`` keeps the NumPy code,
    ``"rust:strict"`` insists on the compiled one, otherwise it is used when it is there.
    """
    if backend not in (None, "python", "rust", "rust:strict"):
        raise ValueError(f"unknown backend {backend!r} (None, 'python', 'rust', 'rust:strict')")
    if backend == "python":
        return None
    try:
        from HBMToolbox.DynaParser import _dynaparser_rs as mod
    except ImportError:
        mod = None
    if mod is not None and hasattr(mod, "seed_inside"):
        return mod
    if backend == "rust:strict":
        raise RuntimeError("the compiled seed queries are not available "
                           "(build it with DynaParser/_rust/build.sh)")
    return None


def inside_body(points: np.ndarray, tri_pts: np.ndarray, chunk: int = 2000, *,
                backend: str | None = None) -> np.ndarray:
    """Is each of ``points`` inside the closed surface of triangles ``tri_pts`` ``(m, 3, 3)``?

    Parity of the crossings of a ray in a fixed, skew direction (Moller-Trumbore
    against the triangles near the ray, in chunks of points). A point that happens to lie on
    a triangle's edge or plane in the ray's way counts as it falls; seeds are
    kept far from the skin, so such a point is thrown away by the distance rule
    anyway, and a miscount would only lose or add one seed. The compiled version (``backend``,
    see :func:`_rust_module`) counts the same crossings with a bounding-volume hierarchy.
    """
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=float).reshape(-1, 3)
    out = np.zeros(len(points), bool)
    if not len(points) or not len(tri_pts):
        return out
    rs = _rust_module(backend)
    if rs is not None:
        return rs.seed_inside(np.ascontiguousarray(points),
                              np.ascontiguousarray(tri_pts, dtype=np.float64).reshape(-1, 3), _RAY)
    d = _RAY
    v0 = tri_pts[:, 0]
    e1 = tri_pts[:, 1] - v0
    e2 = tri_pts[:, 2] - v0
    pv = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    ok = np.abs(det) > 1e-14 * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    # seen along the ray a point can only be hit by the triangles around it: those whose
    # centre is no farther away, in that view, than the widest triangle reaches
    across = np.linalg.svd(d[None])[2][1:].T
    flat = tri_pts @ across
    centre = flat.mean(axis=1)
    reach = float(np.linalg.norm(flat - centre[:, None], axis=2).max()) * (1 + 1e-9)
    tree = cKDTree(centre)
    for s in range(0, len(points), chunk):
        near = tree.query_ball_point(points[s:s + chunk] @ across, reach)
        owner = np.repeat(np.arange(len(near)), [len(x) for x in near])
        if not len(owner):
            continue
        m = np.concatenate([np.asarray(x, dtype=np.int64) for x in near])
        tv = points[s + owner] - v0[m]
        u = np.einsum("ij,ij->i", tv, pv[m]) * inv[m]
        qv = np.cross(tv, e1[m])
        v = qv @ d * inv[m]
        t = np.einsum("ij,ij->i", e2[m], qv) * inv[m]
        hit = ok[m] & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        out[s:s + chunk] = np.bincount(owner[hit], minlength=len(near)) % 2 == 1
    return out


def surface_distance(points: np.ndarray, tri_pts: np.ndarray, reach: float, *,
                     backend: str | None = None) -> np.ndarray:
    """Distance of each of ``points`` to the nearest triangle, where that is below ``reach``.

    Points that have no triangle within ``reach`` get ``inf``. Only the triangles
    whose centroid lies within ``reach`` plus their own radius of a point are
    measured (a k-d tree on the centroids), with the exact closest-point
    construction for a point and a triangle. The compiled version (``backend``) asks the
    nearest triangle of a hierarchy instead, and gives ``inf`` for every distance of
    ``reach`` or more (the Python one may give the distance it found, which is then not below
    ``reach`` either).
    """
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=float).reshape(-1, 3)
    rs = _rust_module(backend)
    if rs is not None and len(points) and len(tri_pts):
        return rs.seed_distance(np.ascontiguousarray(points),
                                np.ascontiguousarray(tri_pts, dtype=np.float64).reshape(-1, 3),
                                float(reach))
    centroid = tri_pts.mean(axis=1)
    radius = np.linalg.norm(tri_pts - centroid[:, None], axis=2).max(axis=1)
    tree = cKDTree(centroid)
    out = np.full(len(points), np.inf)
    lists = tree.query_ball_point(points, reach + float(radius.max()))
    owner = np.repeat(np.arange(len(points)), [len(x) for x in lists])
    if not len(owner):
        return out
    tri_idx = np.concatenate([np.asarray(x, dtype=np.int64) for x in lists])
    d = _point_triangle(points[owner], tri_pts[tri_idx])
    np.minimum.at(out, owner, d)
    return out


def _point_triangle(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Distance from each point ``p`` ``(n, 3)`` to its triangle ``t`` ``(n, 3, 3)`` (Ericson)."""
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = 1.0 / (va + vb + vc)
        v_face, w_face = vb * denom, vc * denom
        # the edges and corners, by the usual case analysis, as clamped parameters
        u_ab = np.clip(d1 / (d1 - d3), 0.0, 1.0)
        u_ac = np.clip(d2 / (d2 - d6), 0.0, 1.0)
        u_bc = np.clip((d4 - d3) / ((d4 - d3) + (d5 - d6)), 0.0, 1.0)
    q_face = a + ab * v_face[:, None] + ac * w_face[:, None]
    q_ab = a + ab * u_ab[:, None]
    q_ac = a + ac * u_ac[:, None]
    q_bc = b + (c - b) * u_bc[:, None]
    inside = (va >= 0) & (vb >= 0) & (vc >= 0)
    cands = [np.where(inside[:, None], q_face, q_ab), q_ac, q_bc, a, b, c]
    best = np.full(len(p), np.inf)
    for q in cands:
        best = np.minimum(best, np.linalg.norm(p - np.nan_to_num(q, nan=1e300), axis=1))
    return best


def bcc_lattice(lo: np.ndarray, hi: np.ndarray, spacing: float) -> np.ndarray:
    """Body-centred cubic points in the box ``lo .. hi``, nearest neighbours ``spacing`` apart."""
    a = 2.0 * spacing / math.sqrt(3.0)                                  # cubic cell side
    n = np.maximum(np.ceil((hi - lo) / a).astype(int) + 1, 1)
    axes = [lo[m] + a * np.arange(n[m]) for m in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return np.concatenate([grid, grid + a / 2.0])


def seed_points(hull_points: np.ndarray, tri: np.ndarray, size, existing: np.ndarray, *,
                spacing: float = SPACING, skin: float = SKIN_DISTANCE,
                gap: float = MIN_GAP, backend: str | None = None) -> np.ndarray:
    """Seed points ``(m, 3)`` inside the hull, coarse levels first.

    ``size`` is the :class:`~.refine._Sizing` (``at_many`` gives the field,
    ``g`` its growth and ``cap`` its upper bound), ``existing`` the points of
    the mesh before seeding (hull nodes included). The target spacing at a
    point is ``spacing * size``; level ``k`` has the lattice spacing
    ``d0 / sqrt(2)**k`` and serves the points whose target lies in
    ``[d_k, sqrt(2) d_k)`` (level 0: everything above ``d0``). ``spacing``,
    ``skin`` and ``gap`` replace the module constants of the same meaning; ``backend`` is
    that of :func:`inside_body`.
    """
    from scipy.spatial import cKDTree

    tri_pts = hull_points[tri]
    nodes = hull_points[np.unique(tri)]
    lo, hi = nodes.min(axis=0), nodes.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    h_nodes = size.at_many(nodes)
    ratio = math.sqrt(2.0)
    top = float(h_nodes.max()) + size.g * 0.5 * diag
    d0 = spacing * min(size.cap, top)
    d_min = spacing * float(h_nodes.min()) * 0.7
    all_points = np.asarray(existing, dtype=float)
    tree_all = cKDTree(all_points)
    kept = []
    d, level = d0, 0
    while d >= d_min and level < 40:
        upper = ratio * d if level else math.inf
        # where this level is wanted: target spacing (spacing * s) within [d, upper); that
        # is near the hull nodes whose own target is below `upper`, out to the
        # distance over which the field rises to it
        near = spacing * h_nodes < upper
        if near.any():
            if size.g > 0.0:
                reach = (min(upper, 1e30) / spacing - float(h_nodes[near].min())) / size.g
            else:
                reach = diag
            reach = min(reach, diag)
            sub = nodes[near]
            box_lo = np.maximum(sub.min(axis=0) - reach, lo)
            box_hi = np.minimum(sub.max(axis=0) + reach, hi)
            a = 2.0 * d / math.sqrt(3.0)
            if 2.0 * float(np.prod(np.maximum((box_hi - box_lo) / a, 1.0))) <= MAX_CANDIDATES:
                cand = bcc_lattice(box_lo, box_hi, d)
                target = spacing * size.at_many(cand)
                sel = (target >= d) & (target < upper)
                cand, target = cand[sel], target[sel]
                # the cheap filters first, the gap to earlier points on what is left of the box
                if len(cand):
                    inside = inside_body(cand, tri_pts, backend=backend)
                    cand, target = cand[inside], target[inside]
                if len(cand):
                    want = skin * target / spacing
                    near = surface_distance(cand, tri_pts, float(want.max()), backend=backend)
                    keep = near >= want
                    cand, target = cand[keep], target[keep]
                if len(cand):
                    cand = cand[tree_all.query(cand, workers=-1)[0] >= gap * target / spacing]
                if len(cand):
                    order = np.lexsort((cand[:, 2], cand[:, 1], cand[:, 0]))
                    cand = cand[order]
                    kept.append(cand)
                    all_points = np.concatenate([all_points, cand])
                    tree_all = cKDTree(all_points)
        level += 1
        d /= ratio
    return np.concatenate(kept) if kept else np.empty((0, 3))
