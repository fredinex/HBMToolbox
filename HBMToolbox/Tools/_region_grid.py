"""A region on the overlay grid with several cuts (:func:`._regions.mesh_regions`).

One grid fits one cut: :func:`.gridmesh._region_overlay` turns the grid to the cut and keeps
its core a column over the cut's core. With several cuts at angles to each other (a branch,
a bent neck), the region is meshed in a warped space instead, in which every cut is a plane
of the one grid:

1. Near each cut the warp is a similarity -- a turn by a right angle or none (whichever bends
   the region least), and a scale that makes the cut's core cells the first cut's size --
   in a ball round the cut's section. In between, the turn and the scale are spread over the
   region harmonically (on tetrahedra of it, :mod:`.tetmesh`), and the warp is the field
   whose gradient is closest to them (a Poisson problem). The other cuts are placed first
   where the warp takes them on its own, then moved by less than a cell onto the grid.
2. In the warped region the grid is filled and pillowed as for one cut, with a column over
   every cut's core; the pillow nodes there are the cut's nodes. Beside a column only what
   lies under the cut's cap is kept clear, so a body that goes on beside a cut (a branch's
   crotch) keeps its grid there.
3. The mesh is smoothed there, taken back through the warp (the tetrahedra's barycentric
   coordinates), smoothed again in the body, and the cuts' nodes are put back bit for bit.
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .gridmesh import GridMeshError
from .tetmesh._clock import phase

#: The turns by right angles: the grid directions a cut's own frame may be turned onto.
_CUBE = [m for m in (np.diag(s) @ np.eye(3)[list(p)]
                     for p in itertools.permutations(range(3))
                     for s in itertools.product((1, -1), repeat=3))
         if np.linalg.det(m) > 0]
#: The settings tried for the cuts beyond the first: ``(column, grow)`` -- the layers the
#: core keeps to the cut's column and those over which it may then widen. The first cut's
#: come from :data:`.gridmesh._CUT_TRIES`. A short column suits a cut near a branch.
_SIDE_TRIES = ((1, 0), (2, 0), (1, 2), (2, 3), (4, 6))
#: The first cut's settings tried: the first two of :data:`.gridmesh._CUT_TRIES` and its
#: short columns (the last two), for a body that narrows over the cut.
_MAIN_TRIES = (0, 1, -2, -1)
#: Turns beyond this angle from the first cut's frame are not tried, nor more than
#: :data:`_TURNS_PER_CUT` per cut (the nearest).
_TURN_LIMIT = 80.0
_TURNS_PER_CUT = 3


def _frame(shared, inward):
    """The rows: the cut's core ``nx`` direction, the third, and ``inward`` (into the
    region)."""
    e3 = inward / np.linalg.norm(inward)
    axis = shared.axis - (shared.axis @ e3) * e3
    axis /= np.linalg.norm(axis)
    return np.stack([axis, np.cross(e3, axis), e3])


class _Body:
    """The region's tetrahedra and what every warp of it shares."""

    def __init__(self, points, triangles, size):
        from .tetmesh.fill import compute_body

        got = compute_body(points, triangles, size)
        V = np.asarray(got.points, dtype=float)
        tets = np.asarray(got.tets, dtype=np.int64)
        G, vol = _gradients(V, tets)
        flip = vol < 0
        tets[flip] = tets[flip][:, [0, 2, 1, 3]]
        self.V, self.tets = V, tets
        self.G, self.vol = _gradients(V, tets)
        K = np.einsum("t,tia,tib->tab", self.vol, self.G, self.G)
        rows = np.repeat(tets, 4, axis=1).ravel()
        cols = np.tile(tets, (1, 4)).ravel()
        self.K = sp.csr_matrix((K.ravel(), (rows, cols)), shape=(len(V), len(V)))
        self.tree = cKDTree(V[tets].mean(axis=1))


def _gradients(V, tets):
    """Per tetrahedron the gradients ``(T, 3, 4)`` of its linear shape functions (column
    ``a`` is corner ``a``'s), and its signed volume."""
    X = V[tets]
    E = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=1)
    vol = np.linalg.det(E) / 6.0
    g = np.transpose(np.linalg.inv(E), (0, 2, 1))          # rows: gradients of l1, l2, l3
    G = np.concatenate([-g.sum(axis=1, keepdims=True), g], axis=1)
    return np.transpose(G, (0, 2, 1)), vol


def _dirichlet(K, b, fixed, values):
    """``K x = b`` with ``x[fixed] = values``."""
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    x = np.zeros((K.shape[0], b.shape[1]))
    x[fixed] = values
    rhs = b[free] - K[free][:, fixed] @ values
    x[free] = spla.splu(K[free][:, free].tocsc()).solve(rhs)
    return x


def _locate(V, tets, tree, points, k=24):
    """The tetrahedron of ``V`` each point lies in (or the one it is least outside of) and
    its barycentric coordinates there."""
    _, cand = tree.query(points, k=min(k, len(tets)))
    X = V[tets[cand]]
    E = np.stack([X[..., 1, :] - X[..., 0, :], X[..., 2, :] - X[..., 0, :],
                  X[..., 3, :] - X[..., 0, :]], axis=-1)
    lam = np.linalg.solve(E, (points[:, None, :] - X[..., 0, :])[..., None])[..., 0]
    bary = np.concatenate([1 - lam.sum(axis=-1, keepdims=True), lam], axis=-1)
    best = bary.min(axis=-1).argmax(axis=1)
    rows = np.arange(len(points))
    return cand[rows, best], bary[rows, best]


class _Warp:
    """The warp of :mod:`this module <._region_grid>`: ``A[c] x + t[c]`` in each cut's
    zone (:meth:`_Layout.zones`); only the zones ``fix`` (all by default) placed, the
    others where the warp takes them (:attr:`placed`)."""

    def __init__(self, body: _Body, A, t, zones, fix=None):
        V, tets = body.V, body.tets
        self.body = body
        A, t = np.asarray(A), np.asarray(t)
        zone = _in_zones(V, zones)
        fixed = np.flatnonzero(zone.any(axis=1))
        which = zone[fixed].argmax(axis=1)
        scale = np.cbrt(np.linalg.det(A))
        turn = A / scale[:, None, None]
        logs = np.c_[Rotation.from_matrix(turn @ turn[0].T).as_rotvec(), np.log(scale)]
        n = len(V)
        field = _dirichlet(body.K, np.zeros((n, 4)), fixed, logs[which])[tets].mean(axis=1)
        M = (Rotation.from_rotvec(field[:, :3]).as_matrix() @ turn[0]) \
            * np.exp(field[:, 3])[:, None, None]
        b = np.zeros((n, 3))
        np.add.at(b, tets.ravel(),
                  np.einsum("t,tia,tki->tak", body.vol, body.G, M).reshape(-1, 3))
        target = np.einsum("nij,nj->ni", A[which], V[fixed]) + t[which]
        if fix is not None:
            keep = np.isin(which, fix)
            fixed, which, target = fixed[keep], which[keep], target[keep]
        self.W = _dirichlet(body.K, b, fixed, target)
        #: per ball, the translation that fits where the warp took it
        self.placed = np.array([(self.W[zone[:, c]] - V[zone[:, c]] @ A[c].T).mean(axis=0)
                                if zone[:, c].any() else t[c] for c in range(len(A))])
        self.tree = cKDTree(self.W[tets].mean(axis=1))

    def __call__(self, x):
        body = self.body
        tet, bary = _locate(body.V, body.tets, body.tree, np.asarray(x, dtype=float))
        return np.einsum("pa,pak->pk", bary, self.W[body.tets[tet]])

    def back(self, y):
        body = self.body
        tet, bary = _locate(self.W, body.tets, self.tree, np.asarray(y, dtype=float))
        return np.einsum("pa,pak->pk", bary, body.V[body.tets[tet]])

    def distortion(self):
        """``(smallest det / largest stretch cubed, largest stretch ratio)`` over the
        tetrahedra."""
        body = self.body
        X, Y = body.V[body.tets], self.W[body.tets]
        E = np.stack([X[:, i] - X[:, 0] for i in (1, 2, 3)], axis=-1)
        F = np.stack([Y[:, i] - Y[:, 0] for i in (1, 2, 3)], axis=-1) @ np.linalg.inv(E)
        sv = np.linalg.svd(F, compute_uv=False)
        return (float((np.linalg.det(F) / sv[:, 0] ** 3).min()),
                float((sv[:, 0] / sv[:, 2]).max()))


class _Layout:
    """What a try needs of the cuts: frames, cell sizes, sections' balls."""

    def __init__(self, cuts):
        self.cuts = cuts
        self.frames = [_frame(shared, inward) for shared, inward, _ in cuts]
        self.cells, self.centres, self.radii = [], [], []
        for (shared, _inward, loop), F in zip(cuts, self.frames, strict=True):
            nx, ny = shared.nx, shared.ny
            core = (shared.points[:(nx + 1) * (ny + 1)] @ F.T).reshape(nx + 1, ny + 1, 3)
            self.cells.append(0.5 * (
                np.linalg.norm(core[-1, :, :2] - core[0, :, :2], axis=1).mean() / nx
                + np.linalg.norm(core[:, -1, :2] - core[:, 0, :2], axis=1).mean() / ny))
            centre = shared.points.mean(axis=0)
            self.centres.append(centre)
            self.radii.append(float(np.linalg.norm(loop - centre, axis=1).max()))

    def maps(self, turns):
        """``A`` per cut: its frame turned by ``turns`` and scaled to the first's cells."""
        return [self.cells[0] / self.cells[k] * q @ F
                for k, (q, F) in enumerate(zip(turns, self.frames, strict=True))]

    def zones(self, h, gap, columns):
        """Where the warp keeps each cut's similarity: a cylinder on its section, a little
        wider, as deep as the column over it and a cell more -- ``(centre, inward, radius,
        depth)`` each."""
        return [(self.centres[k], self.frames[k][2], 1.1 * self.radii[k],
                 (gap + columns[k] + 1) * h * self.cells[k] / self.cells[0])
                for k in range(len(self.cuts))]


def _in_zones(points, zones):
    """``(n, zones)``: which zone each point is in -- of two, the one whose cut is
    nearer."""
    depth = np.full((len(points), len(zones)), np.inf)
    for c, (centre, inward, radius, deep) in enumerate(zones):
        rel = points - centre
        along = rel @ inward
        lateral = np.linalg.norm(rel - along[:, None] * inward, axis=1)
        inside = (along >= -0.1 * deep) & (along <= deep) & (lateral <= radius)
        depth[inside, c] = along[inside] / deep
    out = np.zeros(depth.shape, dtype=bool)
    hit = np.isfinite(depth).any(axis=1)
    out[np.flatnonzero(hit), depth[hit].argmin(axis=1)] = True
    return out


def _turns(body, layout, h, gap, columns):
    """The turn per cut that bends the region least (the first cut's is none)."""
    F0 = layout.frames[0]
    options = []
    for F in layout.frames[1:]:
        near = sorted(((np.degrees(Rotation.from_matrix(q @ F @ F0.T).magnitude()), i)
                       for i, q in enumerate(_CUBE)), key=lambda a: a[0])
        options.append([_CUBE[i] for angle, i in near if angle < _TURN_LIMIT]
                       [:_TURNS_PER_CUT] or [_CUBE[near[0][1]]])
    zones = layout.zones(h, gap, columns)
    best = None
    for combo in itertools.product(*options):
        turns = [np.eye(3), *combo]
        A = layout.maps(turns)
        t = [F0 @ c - a @ c for a, c in zip(A, layout.centres, strict=True)]
        warp = _Warp(body, A, t, zones, fix=[0])
        low, ratio = warp.distortion()
        rank = (low > 0.05, -ratio)
        if best is None or rank > best[0]:
            best = (rank, turns)
    return best[1]


def region_overlay(points, triangles, size, cuts, smooth, shape, max_seconds, t0,
                   engine=None):
    """The closed hull ``points``, ``triangles`` meshed on the overlay grid so that its
    nodes on each cut are that cut's, bit for bit: ``(SolidMesh, kinds, notes)``.
    ``cuts``: ``(shared, inward, loop)`` each -- the cut's laid out nodes
    (:class:`._regions._Shared`), the normal into the region, its section loop. The first
    cut sets the grid (each other in turn when that does not do); settings are tried until
    no element is below :data:`.gridmesh.TARGET_JACOBIAN`, and the best is kept."""
    from . import gridmesh as gm

    phase("Filling the region with tetrahedra for its warp")
    try:
        body = _Body(points, triangles, size)
    except ValueError as exc:                      # the tetrahedra could not be made
        raise GridMeshError(f"a region with several cuts could not be warped: {exc}") \
            from None
    best, tried = None, 0
    # the largest cut sets the grid; each other cut in turn as well (the grid then lies
    # otherwise in the region's warped space), setting by setting
    layouts = [_Layout([cuts[m], *cuts[:m], *cuts[m + 1:]]) for m in range(len(cuts))]
    turns = [None] * len(cuts)
    for gap, fit, column, grow in (gm._CUT_TRIES[i] for i in _MAIN_TRIES):
        for main, layout in enumerate(layouts):
            h = min(size, fit * layout.cells[0])
            for side_column, side_grow in _SIDE_TRIES:
                if max_seconds is not None and time.perf_counter() - t0 > max_seconds \
                        and best:
                    break
                columns = [column] + [side_column] * (len(cuts) - 1)
                grows = [grow] + [side_grow] * (len(cuts) - 1)
                if turns[main] is None:
                    phase("Turning the cuts onto the grid")
                    turns[main] = _turns(body, layout, h, gap, columns)
                tried += 1
                phase(f"Meshing the warped region ({tried})")
                got = _attempt(gm, body, layout, points, triangles, h, gap, columns, grows,
                               turns[main], smooth, shape, max_seconds, t0, engine)
                if got is None:
                    continue
                mesh, kind, sj = got
                rank = (-int((sj <= 0).sum()), -int((sj < gm.TARGET_JACOBIAN).sum()),
                        float(sj.min()))
                if best is None or rank > best[0]:
                    best = (rank, mesh, kind)
                if rank[1] == 0:
                    break
            if best is not None and best[0][1] == 0:
                break
        if best is not None and best[0][1] == 0:
            break
    if best is None:
        raise GridMeshError("a region with several cuts could not be meshed on the overlay "
                            "grid: the body is too thin at a cut for the size, or the cuts "
                            "lie too close")
    notes = [f"{len(cuts)} cuts on a warped grid"] + \
        ([f"{tried} settings tried"] if tried > 1 else [])
    return best[1], best[2], notes


def _attempt(gm, body, layout, points, triangles, h, gap, columns, grows, turns, smooth,
             shape, max_seconds, t0, engine):
    from ._sweep_ogrid import _topology
    from .closest_point import SurfaceLocator

    cuts = layout.cuts
    F0 = layout.frames[0]
    A = layout.maps(turns)
    zones = layout.zones(h, gap, columns)
    t = [F0 @ c - a @ c for a, c in zip(A, layout.centres, strict=True)]
    # where the warp takes the other cuts when only the first is held
    t = [t[0], *_Warp(body, A, t, zones, fix=[0]).placed[1:]]
    # the grid's origin: the first cut's column corner, as gridmesh._cut_attempt has it
    first = cuts[0][0]
    x0 = first.points @ A[0].T + t[0]
    core0 = x0[:(first.nx + 1) * (first.ny + 1)].reshape(first.nx + 1, first.ny + 1, 3)
    origin = np.array([core0[..., 0].mean() - first.nx * h / 2,
                       core0[..., 1].mean() - first.ny * h / 2,
                       float(x0[:, 2].mean()) + gap * h])
    # each cut's column: its corner node, the grid directions of its core's i, j and inward
    plan = []
    for k, (shared, _inward, _loop) in enumerate(cuts):
        nx, ny = shared.nx, shared.ny
        x = shared.points @ A[k].T + t[k]
        core = x[:(nx + 1) * (ny + 1)].reshape(nx + 1, ny + 1, 3)
        D = np.round(turns[k] @ np.array([0.0, 0.0, 1.0]))
        Ai, Bi = (_axis_of(v) for v in (core[-1].mean(axis=0) - core[0].mean(axis=0),
                                         core[:, -1].mean(axis=0) - core[:, 0].mean(axis=0)))
        corner = core.reshape(-1, 3).mean(axis=0) - (nx * Ai + ny * Bi) * h / 2
        corner = corner - ((corner - x.mean(axis=0)) @ D) * D + gap * h * D
        idx = np.round((corner - origin) / h)
        if k:
            t[k] = t[k] + origin + idx * h - corner         # onto the grid
        plan.append((idx.astype(np.int64), Ai.astype(np.int64), Bi.astype(np.int64),
                     D.astype(np.int64)))
    warp = _Warp(body, A, t, zones)
    p = warp(points)
    lat = gm._Lattice(p, triangles, h, 0.3, origin)
    at = -lat.shift
    score = lat.cells(None, [], [])
    occ = score >= lat.margin
    frozen = np.zeros_like(occ)
    index = np.stack(np.meshgrid(*(np.arange(n) for n in occ.shape), indexing="ij"), axis=-1)
    centre_of = origin + (index - 1 - at + 0.5) * h          # a padded cell's centre
    for k, (idx, Ai, Bi, D) in enumerate(plan):
        nx, ny = cuts[k][0].nx, cuts[k][0].ny
        base = origin + idx * h
        rel = centre_of - base
        along = rel @ D / h                                  # cells into the region
        u, v = rel @ Ai / h, rel @ Bi / h
        off = np.maximum(np.ceil(np.maximum(np.maximum(-u, u - nx), 0) - 1e-9),
                         np.ceil(np.maximum(np.maximum(-v, v - ny), 0) - 1e-9))
        # under the cut's cap: inside its loop as the warp takes it, or within a cell of it
        loop = warp(cuts[k][2])
        reach = _outside(u, v, (loop - base) @ Ai / h, (loop - base) @ Bi / h)
        height = max(1, columns[k])
        behind = (reach <= 1.0) & (along < height) & (along > -4)
        occ[behind] = False
        frozen[behind] = True
        column = (off == 0) & (along > 0) & (along < height)
        if (score[column] < 0).any():
            return None                                      # the column leaves the body
        occ[column] = True
        for m in range(1, grows[k] + 1):
            wide = (reach <= 1.0 + m) & (along > height - 1 + m) & (along < height + m) \
                & (off > m)
            occ[wide] = False
            score[wide] = -1.0
    occ = gm._repair_fine(occ, score, frozen, lat.margin)
    if occ is None:
        return None
    pillow = gm._Pillow(lat, p, triangles)
    layers = pillow.build(occ)
    sx, sy, sz = lat.shape
    cell = np.argwhere(occ) - 1
    lin = (cell[:, None, :] + gm._CORNERS[None]) @ np.array([sy * sz, sz, 1])
    used = np.zeros(sx * sy * sz, dtype=bool)
    used[lin.ravel()] = True
    newid = np.cumsum(used) - 1
    pil = np.full(len(layers.points), -1, dtype=np.int64)
    pil[layers.inner.ravel()] = layers.outer.ravel()

    def onto(node):
        if (node < 0).any() or (node >= np.array(lat.shape)).any():
            return -1
        lin_node = (node[0] * sy + node[1]) * sz + node[2]
        return pil[newid[lin_node]] if used[lin_node] else -1

    target, warped, exact = [], [], []
    for k, (idx, Ai, Bi, D) in enumerate(plan):
        shared = cuts[k][0]
        nx, ny, r = shared.nx, shared.ny, shared.radial
        x = shared.points @ A[k].T + t[k]
        rim, _ = _topology(nx, ny, r)
        for ig in range(nx + 1):
            for jg in range(ny + 1):
                target.append(onto(at + idx + ig * Ai + jg * Bi))
                warped.append(x[ig * (ny + 1) + jg])
                exact.append(shared.points[ig * (ny + 1) + jg])
        for lev in range(1, r + 1):
            for m, node in enumerate(rim):
                ig, jg = divmod(int(node), ny + 1)
                q = (nx + 1) * (ny + 1) + (lev - 1) * len(rim) + m
                target.append(onto(at + idx + ig * Ai + jg * Bi + lev * D))
                warped.append(x[q])
                exact.append(shared.points[q])
    target = np.asarray(target)
    if (target < 0).any() or len(np.unique(target)) != len(target):
        return None
    exact = np.asarray(exact)
    layers.points[target] = np.asarray(warped)
    fixed = np.zeros(len(layers.points), dtype=bool)
    fixed[target] = True
    phase("Smoothing the warped region")
    smoother, layers = gm._smoothed(layers, pillow.locator, False, smooth, shape, max_seconds,
                                    t0, engine=engine, fixed=fixed, slide=gm._CUT_SLIDE)
    phase("Taking the region back through the warp")
    layers.points = warp.back(smoother.points)
    layers.points[target] = exact
    smoother, layers = gm._smoothed(layers, SurfaceLocator(points, triangles), False, smooth,
                                    shape, max_seconds, t0, engine=engine, fixed=fixed,
                                    slide=gm._CUT_SLIDE)
    q = smoother.points
    q[target] = exact                                        # bit for bit the cuts' nodes
    sj = gm._quality(q[smoother.cells], smoother.kind)
    return gm.SolidMesh(q, smoother.cells), smoother.kind, sj


def _axis_of(v):
    """The grid direction (a signed unit axis) nearest ``v``."""
    a = int(np.argmax(np.abs(v)))
    out = np.zeros(3)
    out[a] = np.sign(v[a])
    return out


def _outside(u, v, lu, lv):
    """How far the points ``(u, v)`` lie outside the polygon ``(lu, lv)``: 0 inside."""
    shape = u.shape
    q = np.stack([u.ravel(), v.ravel()], axis=1)
    poly = np.stack([lu, lv], axis=1)
    a, b = poly, np.roll(poly, -1, axis=0)
    out = np.full(len(q), np.inf)
    inside = np.zeros(len(q), dtype=bool)
    for i in range(len(a)):
        d = b[i] - a[i]
        s = np.clip(((q - a[i]) @ d) / max(float(d @ d), 1e-30), 0.0, 1.0)
        out = np.minimum(out, np.linalg.norm(q - a[i] - s[:, None] * d, axis=1))
        # even-odd: the edges a ray to +u from the point crosses
        span = (a[i, 1] > q[:, 1]) != (b[i, 1] > q[:, 1])
        if d[1] != 0:
            at = a[i, 0] + (q[:, 1] - a[i, 1]) * d[0] / d[1]
            inside ^= span & (q[:, 0] < at)
    out[inside] = 0.0
    return out.reshape(shape)
