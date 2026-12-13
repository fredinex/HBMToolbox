"""Conforming quadrilateral O-grids swept between ordered sections of one body."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .blockmesh import SolidMesh, _scaled_jacobians, _volumes
from .gridmesh import GridMeshError
from .tetmesh._clock import over

# The output connectivity alone takes 320 MB at five million hexahedra.
_MAX_CELLS = 5_000_000
_CORE_SCALE = 0.6
#: The core of a section shared with an overlay grid region, against its corner rays.
_INTERFACE_CORE = 0.9
_DIAGONALS = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


@dataclass
class _Section:
    loop: np.ndarray
    centre: np.ndarray
    arc: np.ndarray
    starts: np.ndarray
    sides: np.ndarray
    radius: float

    def boundary(self, divisions):
        """Equally spaced along each of the four arcs, with the corner at its start."""
        s = np.concatenate([at + length * np.arange(n) / n
                            for at, length, n in zip(self.starts, self.sides, divisions,
                                                     strict=True)]) % self.arc[-1]
        i = np.minimum(np.searchsorted(self.arc, s, side="right") - 1, len(self.loop) - 1)
        w = ((s - self.arc[i]) / (self.arc[i + 1] - self.arc[i]))[:, None]
        return self.loop[i] + w * (self.loop[(i + 1) % len(self.loop)] - self.loop[i])


def _section(loop, previous):
    loop = np.asarray(loop, dtype=np.float64)
    # Plane cuts through vertices can contain two consecutive copies of the vertex.
    loop = loop[np.any(loop != np.roll(loop, 1, axis=0), axis=1)]
    if len(loop) < 3:
        raise GridMeshError("a sweep section needs at least three distinct points")
    local = loop - loop[0]
    following = np.roll(local, -1, axis=0)
    area_vec = np.cross(local, following).sum(axis=0)
    area2 = np.linalg.norm(area_vec)
    if not area2 > 0:
        raise GridMeshError("a sweep section has zero area")
    normal = area_vec / area2
    weight = np.cross(local, following) @ normal
    centre = (weight[:, None] * (local + following)).sum(axis=0) / (3.0 * area2)

    if previous is None:
        axis = np.eye(3)[np.argmin(np.abs(normal))]
        axis = axis - (axis @ normal) * normal
    else:
        # Parallel transport by the shortest rotation carrying the old normal to the new.
        old, axis = previous
        cosine = np.dot(old, normal)
        if cosine <= -1.0 + 1e-8:
            raise GridMeshError("adjacent sweep sections face in opposite directions")
        axis = axis - (axis @ normal) * (old + normal) / (1.0 + cosine)
    axis /= np.linalg.norm(axis)
    basis = np.stack([axis, np.cross(normal, axis)])
    xy = (local - centre) @ basis.T
    end = np.roll(xy, -1, axis=0)
    weight = _cross(xy, end)
    if (weight < -1e-11 * area2).any() or np.linalg.norm(xy, axis=1).min() == 0:
        raise GridMeshError("a sweep section is not star-shaped about its area centroid")

    # The second area moment of triangles (0, xy, end), independent of how each outline
    # edge was subdivided. Its square root adapts the corner rays to elongated sections.
    moment = sum((v.T * weight) @ v for v in (xy, end, xy + end)) / (12 * area2)
    values, vectors = np.linalg.eigh(moment)
    if values[0] <= 0:
        raise GridMeshError("a sweep section has collapsed across its width")
    if previous is None and values[1] > 1.05 * values[0]:
        along = vectors[:, 1]
        if along[np.argmax(np.abs(along))] < 0:
            along = -along
        turn = np.array([along, [-along[1], along[0]]])
        basis = turn @ basis
        xy, end, vectors = xy @ turn.T, end @ turn.T, turn @ vectors
    rays = _DIAGONALS @ ((vectors * np.sqrt(values)) @ vectors.T)
    delta = np.roll(loop, -1, axis=0) - loop
    lengths = np.linalg.norm(delta, axis=1)
    arc = np.r_[0., lengths.cumsum()]

    # Intersect the four rays with the polygon. Angular intervals find the owning edge;
    # the interpolation itself is linear along that edge, including on coarse sections.
    rotation = np.arctan2(np.maximum(weight, 0), (xy * end).sum(axis=1))
    angles = np.r_[0., rotation.cumsum()]
    initial = np.arctan2(xy[0, 1], xy[0, 0])
    target = (np.arctan2(rays[:, 1], rays[:, 0]) - initial) % (2 * np.pi)
    edge = np.clip(np.searchsorted(angles, target, side="right") - 1, 0, len(loop) - 1)
    start_side, end_side = _cross(xy[edge], rays), _cross(end[edge], rays)
    denom = start_side - end_side
    fraction = np.divide(start_side, denom, out=np.zeros(4), where=denom != 0)
    starts = arc[edge] + np.clip(fraction, 0, 1) * lengths[edge]

    # A rectangle retains its four geometric corners, including when its faces were
    # triangulated with intermediate collinear vertices at unrelated positions.
    units = delta / lengths[:, None]
    corners = np.flatnonzero((units * np.roll(units, 1, axis=0)).sum(axis=1) < 1 - 1e-8)
    if len(corners) == 4:
        candidates = np.stack([np.roll(arc[corners], -k) for k in range(4)])
        diff = (candidates - starts + 0.5 * arc[-1]) % arc[-1] - 0.5 * arc[-1]
        starts = candidates[np.argmin((diff * diff).sum(axis=1))]
    sides = (np.roll(starts, -1) - starts) % arc[-1]
    if sides.min() <= 0 or not np.isclose(sides.sum(), arc[-1]):
        raise GridMeshError("the four sweep block corners do not enclose one section")
    return (_Section(loop, centre + loop[0], arc, starts, sides, area2 / arc[-1]),
            (normal, basis[0]))


@dataclass
class Sweep:
    """The layout of a swept mesh: a core of ``nx`` by ``ny`` quads and ``radial`` rings,
    ``n`` nodes per section (the core's ``(nx + 1) * (ny + 1)`` row by row along ``nx``,
    then the rings from the inside out, each starting at the core's corner 0); per section
    its ``(centre, normal, axis)``: the normal along the sweep and the core's ``nx``
    direction."""

    nx: int
    ny: int
    radial: int
    n: int
    frames: list

    def section(self, points, k) -> np.ndarray:
        """The nodes ``(n, 3)`` of section ``k`` (negative from the end) of ``points``."""
        k = k % len(self.frames)
        return points[k * self.n:(k + 1) * self.n]


def _topology(nx, ny, radial):
    ids = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    core = np.stack([ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], -1)
    rim = np.r_[ids[:-1, 0], ids[-1, :-1], ids[:0:-1, -1], ids[0, :0:-1]]
    rings = ids.size + np.arange(radial * len(rim)).reshape(radial, -1)
    levels = np.vstack([rim, rings])
    inner, outer = levels[:-1], levels[1:]
    annulus = np.stack([inner, outer, np.roll(outer, -1, axis=1),
                        np.roll(inner, -1, axis=1)], axis=-1)
    return rim, np.vstack([core.reshape(-1, 4), annulus.reshape(-1, 4)])


def _counts(sections, size):
    """Elements along the two side pairs of the core and across the ring.

    The widest section gets edges of about ``size`` round its outline; the others,
    which share the topology, get proportionally smaller ones (the stations along
    the body are spaced to match, see :func:`._sweep_sections.sections`). The core
    takes the sections' typical aspect, and the ring as many layers as fit into
    the part of the widest section outside the core.
    """
    if not size > 0 or not np.isfinite(size):
        raise GridMeshError("the sweep size must be positive and finite")
    perimeter = np.array([s.arc[-1] for s in sections])
    widest = sections[int(np.argmax(perimeter))]
    if perimeter.max() > 4 * _MAX_CELLS * size:
        raise GridMeshError("too many sweep elements at this size; use a larger element size")
    around = max(8, 2 * round(perimeter.max() / (2 * size)))
    share = np.median([(s.sides[0] + s.sides[2]) / s.arc[-1] for s in sections])
    nx = int(np.clip(round(share * around / 2), 2, around / 2 - 2))
    ny = around // 2 - nx
    edge = widest.arc[-1] / around
    radial = max(1, round((1 - _CORE_SCALE) * widest.radius / edge))
    return nx, ny, radial


def _smoothed(points, faces, n_boundary, order=None):
    """Each section's inner nodes as the average of their neighbours, the outline fixed.

    The exact solution of the graph Laplacian (Tutte's embedding) cannot fold a
    convex section and spreads the core and ring evenly; it is linear in the
    outline, so neighbouring sections, whose outlines differ little, stay alike.
    Where a section is not convex and the solution would fold an element, the
    straight placement is kept for that section. ``order``: the nodes that take part, the
    free ones first and the ``n_boundary`` fixed ones last (default: all, in their order).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu

    idx = np.arange(points.shape[1]) if order is None else np.asarray(order)
    n = len(idx)
    inner = n - n_boundary
    local = np.full(points.shape[1], -1, dtype=np.int64)
    local[idx] = np.arange(n)
    edges = np.concatenate([local[faces][:, [k, (k + 1) % 4]] for k in range(4)])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    a, b = edges.T
    adj = coo_matrix((np.ones(2 * len(edges)), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    degree = np.asarray(adj.sum(axis=1)).ravel()
    lap = (coo_matrix((degree, (np.arange(n), np.arange(n))), shape=(n, n)) - adj).tocsc()
    smooth = points.copy()
    if inner > 0:
        solve = splu(lap[:inner, :inner].tocsc())
        fixed = points[:, idx[inner:]].transpose(1, 0, 2).reshape(n_boundary, -1)
        rhs = -(lap[:inner, inner:] @ fixed)
        smooth[:, idx[:inner]] = solve.solve(rhs).reshape(inner, len(points), 3).transpose(1, 0, 2)
    for k in range(len(points)):
        over(None)
        if not _area_signs(smooth[k], faces) and _area_signs(points[k], faces):
            smooth[k] = points[k]
    return smooth


def _area_signs(points, faces):
    """Whether every quad of a planar section turns the same way as the section."""
    q = points[faces]
    normal = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    total = normal.sum(axis=0)
    corner = np.cross(np.roll(q, -1, axis=1) - q, np.roll(q, 1, axis=1) - q)
    return bool(((corner @ total) < 0).all())


def _interface_counts(sections, size):
    """The layout of a sweep whose ends are shared with regions meshed on the overlay grid:
    one ring round a wide core whose cells are about ``size``, as that grid's core and
    pillow layer meet the plane of a cut (:func:`.gridmesh._region_overlay`)."""
    if not size > 0 or not np.isfinite(size):
        raise GridMeshError("the sweep size must be positive and finite")
    widest = sections[int(np.argmax([s.arc[-1] for s in sections]))]
    # the core spans the corner rays at the section's diagonals, a quarter outline ~ 0.785 D
    width = _INTERFACE_CORE * np.sqrt(0.5) / 0.785 * 0.5 * (widest.sides[:2] + widest.sides[2:])
    nx, ny = (max(2, round(float(w) / size)) for w in width)
    return nx, ny, 1


def _place(sections, nx, ny, radial, interface):
    """The nodes ``(sections, n, 3)`` of every section and the quads ``faces`` of one."""
    rim, faces = _topology(nx, ny, radial)
    corners = np.array([0, nx, nx + ny, 2 * nx + ny])
    u = np.linspace(0, 1, nx + 1)[:, None, None]
    v = np.linspace(0, 1, ny + 1)[None, :, None]
    t = np.linspace(0, 1, radial + 1)[1:, None, None]
    n = (nx + 1) * (ny + 1) + len(rim) * radial
    scale = _INTERFACE_CORE if interface else _CORE_SCALE
    points = np.empty((len(sections), n, 3))
    for k, s in enumerate(sections):
        over(None)
        boundary = s.boundary([nx, ny, nx, ny])
        a, b, c, d = (boundary[corners] - s.centre) * scale
        core = ((1 - u) * ((1 - v) * a + v * d) + u * ((1 - v) * b + v * c))
        core = core.reshape(-1, 3) + s.centre
        points[k, :len(core)] = core
        rings = core[rim] + t * (boundary - core[rim])
        rings[-1] = boundary
        points[k, len(core):] = rings.reshape(-1, 3)
    if interface:
        # the core's rim stays where the corner rays put it (an overlay grid's core column
        # meets it); its inside evened out
        points = _smoothed(points, faces[:nx * ny], (nx + 1) * (ny + 1) - (nx - 1) * (ny - 1),
                           order=_rim_last(nx, ny))
    else:
        points = _smoothed(points, faces, len(rim))
    return points, faces, n


def _rim_last(nx, ny):
    """The core's nodes, its inner ones first and its rim last."""
    ids = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    inner = ids[1:-1, 1:-1].ravel()
    return np.concatenate([inner, np.setdiff1d(ids.ravel(), inner)])


def _frames(contours):
    frame = None
    sections, frames = [], []
    for loop in contours:
        over(None)
        section, frame = _section(loop, frame)
        sections.append(section)
        frames.append(frame)
    return sections, frames


def interface(loop, size):
    """The nodes ``(n, 3)`` and :class:`Sweep` layout of the plane section ``loop`` alone,
    laid out as a sweep's end shared with an overlay grid region is."""
    sections, frames = _frames([loop])
    nx, ny, radial = _interface_counts(sections, size)
    points, _, n = _place(sections, nx, ny, radial, True)
    s = sections[0]
    return points[0], Sweep(nx, ny, radial, n, [(s.centre, frames[0][0], frames[0][1])])


def _params(nx, ny, radial):
    """Each node of a section's layout as a point of a plane in which the layout's
    symmetries are the square's: the core ``(i - nx/2, j - ny/2)``, ring ``r`` its rim
    scaled by ``r + 1``."""
    i, j = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), indexing="ij")
    core = np.stack([i.ravel() - nx / 2, j.ravel() - ny / 2], axis=1)
    rim, _ = _topology(nx, ny, radial)
    rings = [core[rim] * (r + 1) for r in range(1, radial + 1)]
    return np.vstack([core, *rings])


def _adopt(placed, layout, given, given_layout):
    """How the nodes ``given`` of a section laid out as ``given_layout`` (nx, ny, radial)
    are the nodes ``placed`` of ``layout``: ``(order, error)`` with ``given[order]`` the
    nodes in ``placed``'s order, by the symmetry of the two layouts that moves them least;
    None when the layouts differ."""
    (nx, ny, radial), (gx, gy, gr) = layout, given_layout
    if radial != gr or sorted((nx, ny)) != sorted((gx, gy)):
        return None
    mine, theirs = _params(nx, ny, radial), _params(gx, gy, gr)
    key = {tuple(np.round(p * 2).astype(int)): k for k, p in enumerate(theirs)}
    best = None
    for swap in ((False, True) if nx == ny else ((nx != gx),)):
        q = mine[:, ::-1] if swap else mine
        for flip in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            order = np.array([key[tuple(np.round(p * flip * 2).astype(int))] for p in q])
            error = float(np.linalg.norm(placed - given[order], axis=1).max())
            if best is None or error < best[1]:
                best = (order, error)
    return best


def loft(contours, size, *, interface=False, ends=None) -> SolidMesh:
    """Connect ordered contour polygons with a square core and surrounding rings.

    Each loop winds along the sweep. The first section sets the frame, carried forward
    by parallel transport. Arclength sampling starts at four transported corner rays,
    so a change of first vertex or surface triangulation does not rotate later layers.
    ``interface``: the ends are shared with overlay grid regions (one ring, a wide core of
    cells about ``size``, see :func:`_interface_counts`). ``ends``: ``{0 or -1: (nodes,
    (nx, ny, radial))}``, an end section laid out already (another sweep's, on the same
    loop): the sweep takes that layout and those nodes there.
    """
    if len(contours) < 2:
        raise GridMeshError("a sweep needs at least two sections")
    sections, frames = _frames(contours)
    ends = dict(ends or {})
    if ends:
        layouts = {layout for _, layout in ends.values()}
        nx, ny, radial = next(iter(layouts))
        tries = [(nx, ny, radial)] + ([(ny, nx, radial)] if nx != ny else [])
    else:
        tries = [(_interface_counts if interface else _counts)(sections, size)]
    best = None
    for nx, ny, radial in tries:
        count = (len(sections) - 1) * (nx * ny + radial * 2 * (nx + ny))
        if count > _MAX_CELLS:
            raise GridMeshError(f"the sweep needs {count} elements; use a larger element size")
        points, faces, n = _place(sections, nx, ny, radial, interface)
        orders, error = {}, 0.0
        for end, (nodes, layout) in ends.items():
            got = _adopt(points[end], (nx, ny, radial), np.asarray(nodes, float), layout)
            if got is None:
                raise GridMeshError("the two ends of the sweep are laid out differently")
            orders[end], error = got[0], max(error, got[1])
        if best is None or error < best[0]:
            best = (error, nx, ny, radial, count, points, faces, n, orders)
    _, nx, ny, radial, count, points, faces, n, orders = best
    for end, order in orders.items():
        points[end] = np.asarray(ends[end][0], float)[order]
    points = points.reshape(-1, 3)
    cells = np.empty((count, 8), dtype=np.int64)
    for k in range(len(sections) - 1):
        layer = cells[k * len(faces):(k + 1) * len(faces)]
        layer[:, :4] = k * n + faces
        layer[:, 4:] = (k + 1) * n + faces
        for offset in range(0, len(layer), 8192):
            over(None)
            batch = layer[offset:offset + 8192]
            if not ((_scaled_jacobians(points, batch) > 0).all()
                    and (_volumes(points, batch) > 0).all()):
                raise GridMeshError(f"the sweep folds between sections {k + 1} and {k + 2}; "
                                    "check the ends and reduce the element size")
    mesh = SolidMesh(points, cells)
    #: what a region meshed next to an end takes over (see :class:`Sweep`)
    mesh.sweep = Sweep(nx, ny, radial, n, [(s.centre, f[0], f[1]) for s, f in
                                           zip(sections, frames, strict=True)])
    return mesh
