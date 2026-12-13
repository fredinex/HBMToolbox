"""A closed triangle hull cut into regions at planes, each region a closed hull again.

The cut through one loop of a plane's section: the triangles that loop crosses are split
at it, the hull falls into the two sides of the loop, and each side is closed by the plane
polygon the loop bounds (its *cap*). Regions keep, per triangle, which cut made it (0 for
the hull's own surface), so the caps of later meshing steps are known.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .gridmesh import GridMeshError


@dataclass
class Region:
    """A closed hull: ``points`` ``(n, 3)``, ``triangles`` ``(m, 3)`` wound outward, and per
    triangle ``tag``: 0 on the original surface, ``k`` on the cap of cut ``k`` (from 1)."""

    points: np.ndarray
    triangles: np.ndarray
    tag: np.ndarray
    cuts: list[int] = field(default_factory=list)

    def cap(self, cut: int) -> np.ndarray:
        """Rows of the triangles of the cap of ``cut``."""
        return np.flatnonzero(self.tag == cut)


@dataclass
class Cut:
    """A plane through ``point`` with unit ``normal``; ``loop`` ``(k, 3)`` the section the
    regions share, wound about ``normal``."""

    point: np.ndarray
    normal: np.ndarray
    loop: np.ndarray | None = None


def split(points, triangles, cuts) -> tuple[list[Region], list[Cut]]:
    """The regions of the closed hull ``points``, ``triangles`` cut at ``cuts``: pairs
    ``(point, normal)``, each through the section loop round ``point`` (or the nearest to
    it). A cut must not cross the cap of an earlier one."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    regions = [Region(points, triangles, np.zeros(len(triangles), dtype=np.int64))]
    done = []
    for k, (point, normal) in enumerate(cuts, start=1):
        point = np.asarray(point, dtype=float)
        normal = np.asarray(normal, dtype=float)
        length = np.linalg.norm(normal)
        if not length > 0:
            raise GridMeshError(f"cut {k} has no normal")
        normal = normal / length
        found = None
        for r, region in enumerate(regions):
            loop = _loop(region, point, normal)
            if loop is not None and (found is None or loop[0] < found[1][0]):
                found = (r, loop)
        if found is None:
            raise GridMeshError(f"the plane of cut {k} does not cut the body")
        r, (_, edges, d) = found
        if (regions[r].tag[_faces_of(regions[r], edges)] != 0).any():
            raise GridMeshError(f"cut {k} crosses the cap of an earlier cut")
        below, above, loop = _cut(regions[r], edges, d, normal, k)
        below.cuts = [*regions[r].cuts, k]
        above.cuts = [*regions[r].cuts, k]
        # an earlier cap stays with the side that holds it
        for side in (below, above):
            side.cuts = [c for c in side.cuts if (side.tag == c).any()]
        regions[r:r + 1] = [below, above]
        done.append(Cut(point, normal, loop))
    return regions, done


def _edges(tri):
    raw = tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, inverse = np.unique(np.sort(raw, axis=1), axis=0, return_inverse=True)
    return edges, inverse.reshape(-1, 3)


def _signed(points, point, normal):
    d = (points - point) @ normal
    scale = max(float(np.ptp(points, axis=0).max()), 1.0)
    # a vertex on the plane counts as above it: no edge is cut at an end point
    d[np.abs(d) <= 1e-12 * scale] = 1e-12 * scale
    return d


def _loop(region, point, normal, edges=None):
    """``(distance, crossed edge rows in order, signed distances)`` of the section loop
    of ``region`` round ``point``, or None when the plane misses it. ``edges``: the
    region's :func:`_edges`, when known."""
    from ._sweep_sections import _cycles

    d = _signed(region.points, point, normal)
    edges, face_edges = _edges(region.triangles) if edges is None else edges
    crossed = (d[edges[:, 0]] > 0) != (d[edges[:, 1]] > 0)
    if not crossed.any():
        return None
    flag = crossed[face_edges]
    two = flag.sum(axis=1) == 2
    segments = face_edges[two][flag[two]].reshape(-1, 2)
    best = None
    for loop in _cycles(segments):
        a, b = edges[loop].T
        t = d[a] / (d[a] - d[b])
        q = region.points[a] + t[:, None] * (region.points[b] - region.points[a])
        inside = _winds(q, point, normal)
        gap = 0.0 if inside else float(np.linalg.norm(q - point, axis=1).min())
        if best is None or gap < best[0]:
            best = (gap, loop)
    return best[0], best[1], d


def _winds(loop, point, normal) -> bool:
    a = loop - point
    b = np.roll(a, -1, axis=0)
    turns = np.arctan2(np.cross(a, b) @ normal, np.einsum("ij,ij->i", a, b))
    return abs(turns.sum()) > np.pi


def _faces_of(region, loop_edges):
    edges, face_edges = _edges(region.triangles)
    hit = np.zeros(len(edges), dtype=bool)
    hit[loop_edges] = True
    return np.flatnonzero(hit[face_edges].any(axis=1))


def _cut(region, loop_edges, d, normal, k):
    """The two closed sides of ``region`` cut along the edges ``loop_edges`` (in order)."""
    points, tri = region.points, region.triangles
    edges, face_edges = _edges(tri)
    a, b = edges[loop_edges].T
    t = d[a] / (d[a] - d[b])
    new = points[a] + t[:, None] * (points[b] - points[a])
    # a crossing on a corner (the plane through a node) is that corner: no point on top
    # of it, and the triangles that would have no area are left out below
    length = np.linalg.norm(points[b] - points[a], axis=1)
    near = 1e-9 * max(float(np.ptp(points, axis=0).max()), 1.0)
    at_a, at_b = t * length <= near, (1 - t) * length <= near
    at_b &= ~at_a
    fresh = ~(at_a | at_b)
    ids = np.empty(len(loop_edges), dtype=np.int64)
    ids[at_a], ids[at_b] = a[at_a], b[at_b]
    ids[fresh] = len(points) + np.arange(int(fresh.sum()))
    vid = np.full(len(edges), -1, dtype=np.int64)
    vid[loop_edges] = ids
    pts = np.vstack([points, new[fresh]])
    above = d > 0
    out_tri, out_tag = [], []
    for f in range(len(tri)):
        e = face_edges[f]
        if (vid[e] < 0).all():
            out_tri.append(tri[f])
            out_tag.append(region.tag[f])
            continue
        v = tri[f]
        # the vertex alone on its side first, keeping the winding
        side = above[v]
        lone = int(np.argmax(side) if side.sum() == 1 else np.argmin(side))
        v0, v1, v2 = np.roll(v, -lone)
        p01 = vid[_edge_row(edges, v0, v1)]
        p20 = vid[_edge_row(edges, v2, v0)]
        if p01 < 0 or p20 < 0:
            raise GridMeshError("a triangle is cut by the section loop on one edge only")
        for piece in ((v0, p01, p20), (p01, v1, v2), (p01, v2, p20)):
            if len(set(piece)) == 3:
                out_tri.append(piece)
                out_tag.append(region.tag[f])
    out_tri = np.asarray(out_tri, dtype=np.int64)
    out_tag = np.asarray(out_tag, dtype=np.int64)
    loop_ids = ids[ids != np.roll(ids, 1)] if len(np.unique(ids)) > 1 else ids[:1]
    # the sides: triangles joined across edges that are not on the loop
    side = _sides(out_tri, loop_ids)
    up = np.zeros(len(pts), dtype=bool)
    up[:len(points)] = above
    lone_vertex = np.where(np.isin(out_tri, loop_ids), -1, out_tri)
    first = lone_vertex.max(axis=1)
    label_up = {int(s): bool(up[first[side == s][0]]) for s in np.unique(side)}
    if len(label_up) != 2 or len(set(label_up.values())) != 2:
        raise GridMeshError("the cut does not part the body in two at its section")
    cap = loop_ids[_cap(pts[loop_ids], normal)]
    out = []
    for s, is_up in label_up.items():
        rows = side == s
        t_side, g_side = out_tri[rows], out_tag[rows]
        c = cap if _wound_against(t_side, cap) else cap[:, ::-1]
        t_all = np.vstack([t_side, c])
        g_all = np.concatenate([g_side, np.full(len(c), k)])
        used = np.unique(t_all)
        remap = np.full(len(pts), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        out.append((is_up, Region(pts[used], remap[t_all], g_all)))
    out.sort(key=lambda r: r[0])
    return out[0][1], out[1][1], pts[loop_ids]


def _edge_row(edges, u, v):
    lo, hi = min(u, v), max(u, v)
    i = np.searchsorted(edges[:, 0], lo)
    j = i + np.searchsorted(edges[i:, 0], lo, side="right")
    return i + int(np.flatnonzero(edges[i:j, 1] == hi)[0])


def _sides(tri, loop_ids):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    raw = tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    key = np.sort(raw, axis=1)
    on_loop = np.isin(key, loop_ids).all(axis=1)
    face = np.repeat(np.arange(len(tri)), 3)
    keep = ~on_loop
    edges, inverse = np.unique(key[keep], axis=0, return_inverse=True)
    f = face[keep]
    order = np.argsort(inverse, kind="stable")
    inv, f = inverse[order], f[order]
    pair = np.flatnonzero(inv[1:] == inv[:-1])
    graph = coo_matrix((np.ones(len(pair)), (f[pair], f[pair + 1])),
                       shape=(len(tri), len(tri)))
    return connected_components(graph, directed=False)[1]


def _wound_against(side, cap) -> bool:
    """Whether the cap's triangles use the loop's edges the other way round from the side's
    (as a closed, consistently wound hull needs)."""
    s = {tuple(e) for e in side[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2).tolist()}
    for e in cap[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2).tolist():
        if tuple(e) in s:
            return False
        if tuple(e[::-1]) in s:
            return True
    raise GridMeshError("the cap does not meet its side")


def _cap(loop, normal) -> np.ndarray:
    """Triangles ``(k - 2, 3)`` of the plane polygon ``loop`` (ear clipping), indices into
    ``loop`` and wound about ``normal``."""
    u = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    xy = (loop - loop.mean(axis=0)) @ np.stack([u, v]).T
    order = list(range(len(loop)))
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    if area < 0:
        order.reverse()
    out = []
    guard = 0
    while len(order) > 3 and guard < 10 * len(loop) ** 2:
        guard += 1
        n = len(order)
        best = None
        for i in range(n):
            a, b, c = order[i - 1], order[i], order[(i + 1) % n]
            pa, pb, pc = xy[a], xy[b], xy[c]
            turn = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
            if turn <= 0:
                continue
            others = xy[[o for o in order if o not in (a, b, c)]]
            if len(others) and _inside_triangle(others, pa, pb, pc).any():
                continue
            # the ear with the best-shaped triangle first
            e = np.linalg.norm([pb - pa, pc - pb, pa - pc], axis=1)
            quality = turn / (e ** 2).sum()
            if best is None or quality > best[0]:
                best = (quality, i)
        if best is None:
            raise GridMeshError("a cut's section cannot be closed (self-intersecting outline)")
        i = best[1]
        out.append((order[i - 1], order[i], order[(i + 1) % len(order)]))
        del order[i]
    out.append(tuple(order))
    return np.asarray(out, dtype=np.int64)


def _inside_triangle(p, a, b, c):
    def side(p, u, v):
        return (v[0] - u[0]) * (p[:, 1] - u[1]) - (v[1] - u[1]) * (p[:, 0] - u[0])
    return (side(p, a, b) >= 0) & (side(p, b, c) >= 0) & (side(p, c, a) >= 0)


@dataclass
class _Shared:
    """The nodes of a cut both its regions use: ``points`` laid out as ``layout`` (a
    :class:`._sweep_ogrid.Sweep` of one section), ``normal`` and ``axis`` its frame."""

    points: np.ndarray
    nx: int
    ny: int
    radial: int
    normal: np.ndarray
    axis: np.ndarray


def mesh_regions(points, triangles, size, cuts, methods=None, *, smooth=60, shape=10,
                 max_seconds=None, engine=None):
    """The body meshed by regions (:func:`.gridmesh.compute_body` with ``cuts``).

    The cuts part the closed hull into regions (:func:`split`). A region between two cuts is
    swept from one to the other (:func:`._sweep_ogrid.loft`); one with a single cut, a
    branched end, is meshed on the overlay grid (:func:`.gridmesh._region_overlay`).
    ``methods`` ``{region: "sweep" | "overlay"}`` (regions numbered from 1 in the order the
    cuts leave them) chooses otherwise. Sweeps come first and
    their end sections are the nodes on their cuts; a cut between two overlay regions gets
    its own (:func:`._sweep_ogrid.interface`). Each overlay region then takes its cut's
    nodes as they are, so the regions share them: one mesh, no ties.

    Swept regions that meet are swept one after the other along their chain, each taking
    the nodes of the cut it shares with the one before.

    An overlay region with several cuts (a branch) is meshed on a warped grid
    (:mod:`._region_grid`). A swept region lies between two cuts.
    """
    from . import gridmesh as gm
    from ._sweep_ogrid import interface
    from .blockmesh import SolidMesh
    from .closest_point import SurfaceLocator
    from .tetmesh._clock import phase

    t0 = time.perf_counter()
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    triangles = gm._oriented(points, np.asarray(triangles, dtype=np.int64).reshape(-1, 3))
    size = float(size)
    phase("Cutting the body into regions")
    regions, done = split(points, triangles, cuts)
    methods = dict(methods or {})
    kinds, chosen = [], set(methods)
    for i, region in enumerate(regions):
        kind = methods.pop(i + 1, "sweep" if len(region.cuts) == 2 else "overlay")
        if kind not in ("sweep", "overlay"):
            raise GridMeshError(f"region {i + 1}: the method is 'sweep' or 'overlay'")
        if kind == "sweep" and len(region.cuts) != 2:
            raise GridMeshError(f"region {i + 1} has {len(region.cuts)} cut(s); a swept region "
                                "lies between two")
        kinds.append(kind)
    if methods:
        raise GridMeshError(f"there is no region {min(methods)}: the cuts make "
                            f"{len(regions)}")
    shared, parts, notes = {}, [], []
    for i in _chained([i for i, kind in enumerate(kinds) if kind == "sweep"], regions):
        region = regions[i]
        phase(f"Sweeping region {i + 1} of {len(regions)}")
        first, last = region.cuts
        # a cut shared with a sweep done already: its nodes, as they are
        fixed = {end: (shared[k].points, (shared[k].nx, shared[k].ny, shared[k].radial))
                 for k, end in ((first, 0), (last, -1)) if k in shared}
        try:
            got = gm._sweep(region.points, region.triangles, size,
                            (region.cap(first), region.cap(last)), t0, interface=True,
                            fixed=fixed)
        except GridMeshError as exc:
            if i + 1 in chosen:
                raise GridMeshError(f"region {i + 1} cannot be swept: {exc}") from None
            # not a tube between its cuts (a branch, say): the overlay grid takes it
            kinds[i] = "overlay"
            notes.append(f"region {i + 1}: not swept ({exc})")
            continue
        mesh = got.mesh
        layout = mesh.sweep
        for k, end in ((first, 0), (last, -1)):
            _, normal, axis = layout.frames[end]
            shared[k] = _Shared(layout.section(mesh.points, end), layout.nx, layout.ny,
                                layout.radial, normal, axis)
        parts.append((mesh, np.full(len(mesh.cells), gm._HEX)))
        notes.append(f"region {i + 1}: swept, {len(mesh.cells)} hexahedra "
                     f"({layout.nx} x {layout.ny} core, {layout.radial} ring)")
    for k, cut in enumerate(done, start=1):
        if k not in shared:
            nodes, layout = interface(cut.loop, size)
            _, normal, axis = layout.frames[0]
            shared[k] = _Shared(nodes, layout.nx, layout.ny, layout.radial, normal, axis)
    for i, (region, kind) in enumerate(zip(regions, kinds, strict=True)):
        if kind != "overlay":
            continue
        phase(f"Meshing region {i + 1} of {len(regions)} on the overlay grid")
        mine = []
        for k in region.cuts:
            cut = done[k - 1]
            mine.append((shared[k], _inward(region, k, cut.normal), cut.loop))
        if len(mine) == 1:
            mesh, kind_of, more = gm._region_overlay(
                region.points, region.triangles, size, mine[0][0], mine[0][1], smooth,
                shape, max_seconds, t0, engine)
        else:
            from ._region_grid import region_overlay

            # the largest section sets the grid
            mine.sort(key=lambda c: -len(c[0].points))
            mesh, kind_of, more = region_overlay(
                region.points, region.triangles, size, mine, smooth, shape, max_seconds,
                t0, engine)
        parts.append((mesh, kind_of))
        notes.append(f"region {i + 1}: overlay grid, {len(mesh.cells)} elements"
                     + (f" ({'; '.join(more)})" if more else ""))
    phase("Joining the regions")
    allpoints = np.vstack([m.points for m, _ in parts])
    offsets = np.cumsum([0] + [len(m.points) for m, _ in parts])
    cells = np.vstack([m.cells + o for (m, _), o in zip(parts, offsets, strict=False)])
    kind = np.concatenate([k for _, k in parts])
    unique, inverse = np.unique(allpoints, axis=0, return_inverse=True)
    cells = inverse.ravel()[cells]
    whole = SolidMesh(unique, cells)
    notes.append(f"{len(allpoints) - len(unique)} nodes shared on {len(done)} cut(s)")
    sj = gm._quality(unique[cells], kind)
    deviation = gm._distances(SurfaceLocator(points, triangles),
                              unique[whole.skin()].mean(axis=1))
    report = gm._mesh_report(whole, sj, kind, gm._volumes(unique, cells), deviation, size, 0,
                             0, gm._signed_volume(points, triangles), size, notes, [],
                             time.perf_counter() - t0, regions=len(regions))
    shared_line = report.repairs[-1:]
    report.parts = sorted(report.repairs[:-1], key=lambda t: int(t.split()[1].rstrip(":")))
    report.parts += shared_line
    report.repairs = []
    return gm.GridMesh(whole, report)


def _inward(region, k, normal):
    """The cut ``k``'s normal turned into ``region``: against its cap's outward winding."""
    tri = region.points[region.triangles[region.cap(k)]]
    out = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).sum(axis=0)
    return -normal if float(out @ normal) > 0 else normal


def _chained(sweeps, regions):
    """The swept regions ``sweeps`` in an order in which each shares at most one cut with
    those before it: along each chain of sweeps that meet, from one end."""
    left, order = list(sweeps), []
    while left:
        # a chain's end: a sweep that meets at most one other still left
        def meets(i):
            return [j for j in left if j != i and set(regions[i].cuts) & set(regions[j].cuts)]
        at = next((i for i in left if len(meets(i)) <= 1), left[0])
        while at is not None:
            left.remove(at)
            order.append(at)
            ahead = meets(at)
            at = ahead[0] if ahead else None
    return order


def across(points, triangles, point) -> tuple[np.ndarray, np.ndarray]:
    """A cut across the body at ``point`` (e.g. a picked surface node): ``(centre,
    normal)``. From the point a ray goes into the body to the surface opposite; through
    the middle of it the plane of the smallest section that goes round that middle, in
    any direction, is taken, and then turned a little more and moved through its section's
    centre while that makes the section smaller."""
    from .gridmesh import _oriented

    points = np.asarray(points, dtype=float).reshape(-1, 3)
    triangles = _oriented(points, np.asarray(triangles, dtype=np.int64).reshape(-1, 3))
    region = Region(points, triangles, np.zeros(len(triangles), dtype=np.int64))
    edges = _edges(triangles)
    middle = _middle(points, triangles, np.asarray(point, dtype=float))
    best = None
    for n in _directions(160):
        got = _section_through(region, middle, n, edges, around=True)
        if got is not None and (best is None or got[0] < best[0]):
            best = got
    if best is None:
        raise GridMeshError("no plane through the point cuts the body round it")
    for spread in np.radians([8.0, 3.0, 1.0]):
        axis = best[1]
        u = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        for turn in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            n = np.cos(spread) * axis + np.sin(spread) * (np.cos(turn) * u + np.sin(turn) * v)
            got = _section_through(region, best[2], n, edges, around=True)
            if got is not None and got[0] < best[0]:
                best = got
    return best[2], best[1]


def _directions(count):
    """``count`` directions spread evenly over a half sphere."""
    k = np.arange(count) + 0.5
    z = k / count
    turn = np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(turn), r * np.sin(turn), z], axis=1)


def _middle(points, triangles, point):
    """The middle of the ray from the surface point ``point`` into the body to the surface
    opposite (the point itself when the ray finds none)."""
    tri = points[triangles]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nearest = np.argsort(np.linalg.norm(tri.mean(axis=1) - point, axis=1))[:6]
    inward = -normals[nearest].sum(axis=0)
    if not np.linalg.norm(inward) > 0:
        return point
    inward /= np.linalg.norm(inward)
    # Moeller-Trumbore against every triangle
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    p = np.cross(inward, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = point - tri[:, 0]
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ inward) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    scale = float(np.ptp(points, axis=0).max())
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6 * scale)
    if not hit.any():
        return point
    return point + 0.5 * float(t[hit].min()) * inward


def _section_through(region, point, normal, edges, around=False):
    """``(area, normal, centre)`` of the section loop of the plane through ``point`` with
    ``normal`` that holds the point (or passes nearest to it; with ``around`` only one that
    holds it)."""
    got = _loop(region, point, normal, edges)
    if got is None or (around and got[0] > 0):
        return None
    _, loop, d = got
    a, b = edges[0][loop].T
    t = d[a] / (d[a] - d[b])
    q = region.points[a] + t[:, None] * (region.points[b] - region.points[a])
    origin = q.mean(axis=0)
    cross = np.cross(q - origin, np.roll(q, -1, axis=0) - origin)
    area = 0.5 * abs(float(cross.sum(axis=0) @ normal))
    weights = cross @ normal
    centre = origin + ((q - origin + np.roll(q, -1, axis=0) - origin) * weights[:, None]).sum(
        axis=0) / (3 * weights.sum())
    return area, normal / np.linalg.norm(normal), centre
