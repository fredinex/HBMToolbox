"""Cross sections of a closed, unbranched surface between two planar caps."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from .gridmesh import GridMeshError
from .tetmesh._clock import over, phase

#: Spacing along the body against the edges round a section (narrower sections only).
_ALONG = 1.5
#: Growth of the spacing along the body from one layer to the next, at most.
_GROWTH = 1.25


def _face_rows(rows, n, label):
    rows = np.asarray(rows)
    if rows.dtype == bool and rows.shape == (n,):
        rows = np.flatnonzero(rows)
    if rows.ndim == 0:
        rows = rows.reshape(1)
    if (rows.ndim != 1 or not rows.size or rows.dtype.kind not in "iu"
            or rows.min() < 0 or rows.max() >= n):
        raise GridMeshError(f"the {label} cap needs valid triangle row indices")
    return np.unique(rows)


def _cycles(segments):
    """Walk degree-two components of an undirected collection of segments."""
    adjacent = {}
    for a, b in segments.tolist():
        adjacent.setdefault(a, []).append(b)
        adjacent.setdefault(b, []).append(a)
    if any(len(neighbours) != 2 for neighbours in adjacent.values()):
        raise GridMeshError("a sweep contour is open or branches")
    loops = []
    while adjacent:
        start = next(iter(adjacent))
        previous, current = -1, start
        path = []
        while current in adjacent:
            path.append(current)
            a, b = adjacent.pop(current)
            previous, current = current, b if a == previous else a
        if current != start or len(path) < 3:
            raise GridMeshError("a sweep contour does not form a simple closed loop")
        loops.append(np.asarray(path, dtype=np.intp))
    return loops


def _centroid(loop):
    """Area centroid of the loop projected into its vector-area plane, lifted to 3D."""
    origin = loop[0]
    a = loop - origin
    b = np.roll(a, -1, axis=0)
    cross = np.cross(a, b)
    normal = cross.sum(axis=0)
    norm = np.linalg.norm(normal)
    if norm <= 32 * np.finfo(float).eps * np.ptp(loop, axis=0).max() ** 2:
        raise GridMeshError("a sweep contour has zero area")
    normal /= norm
    weights = cross @ normal
    centre = origin + (weights[:, None] * (a + b)).sum(axis=0) / (3 * weights.sum())
    return centre, normal


def _cap(points, faces, label):
    nodes, local = np.unique(faces, return_inverse=True)
    corners = local.reshape(-1, 3)
    raw = corners[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(raw, axis=1), return_counts=True, axis=0)
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(nodes), len(nodes)))
    rims = _cycles(edges[counts == 1])
    if (len(rims) != 1 or len(nodes) - len(edges) + len(faces) != 1 or (counts > 2).any()
            or connected_components(graph, directed=False, return_labels=False) != 1):
        raise GridMeshError(f"the {label} cap must be a connected disk with one boundary")
    rim = nodes[rims[0]]
    centre, normal = _centroid(points[rim])
    q = points[nodes] - centre
    tolerance = max(1e-5 * np.ptp(q, axis=0).max(),
                    32 * np.finfo(float).eps * np.abs(points[nodes]).max())
    if np.max(np.abs(q @ normal)) > tolerance:
        raise GridMeshError(f"the {label} cap must be planar")
    return rim, centre


class _Surface:
    """Triangle-edge incidence shared by scalar contours and spatial plane cuts."""

    def __init__(self, points, tri):
        self.points = points
        self.tri = tri
        raw = tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        self.edges, inverse = np.unique(np.sort(raw, axis=1), axis=0, return_inverse=True)
        self.face_edges = inverse.reshape(-1, 3)

    def cut(self, values):
        """Loops at zero of a piecewise-linear vertex field; points lie on input edges."""
        positive = values >= 0
        flag = positive[self.edges[:, 0]] != positive[self.edges[:, 1]]
        crossed = flag[self.face_edges]
        segments = self.face_edges[crossed].reshape(-1, 2)
        loops = []
        for loop in _cycles(segments):
            a, b = self.edges[loop].T
            t = values[a] / (values[a] - values[b])
            q = self.points[a] + t[:, None] * (self.points[b] - self.points[a])
            # A plane through a mesh vertex can put several consecutive edges there.
            length = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
            q = q[length > 32 * np.finfo(float).eps * np.ptp(q, axis=0).max()]
            if len(q) >= 3:
                loops.append(q)
        return loops


def _distance_field(surface, rims):
    """Fractional surface distance between end rims, used only to trace a centreline."""
    points, edges = surface.points, surface.edges
    a, b = edges.T
    weights = np.linalg.norm(points[a] - points[b], axis=1)
    graph = coo_matrix((weights, (a, b)), shape=(len(points), len(points))).tocsr()
    distances = []
    for rim in rims:
        over(None)
        distances.append(dijkstra(graph, directed=False, indices=rim, min_only=True))
    start, end = distances
    used = np.unique(edges)
    if not (np.isfinite(start[used]) & np.isfinite(end[used])).all():
        raise GridMeshError("the side surface must connect both caps in one piece")
    total = start[used] + end[used]
    if np.any(total <= 0):
        raise GridMeshError("the sweep caps must be separated")
    values = np.zeros(len(points))
    values[used] = start[used] / total
    return values, np.median(start[rims[1]])


def _layers(length, size):
    ratio = length / size
    if not np.isfinite(ratio) or ratio > 100_000:
        raise GridMeshError("the sweep needs more than 100,000 layers; use a larger size")
    return max(1, round(float(ratio)))


def _perimeter(loop):
    return float(np.linalg.norm(loop - np.roll(loop, 1, axis=0), axis=1).sum())


def _stations(arc, perimeter, size):
    """Positions along the centreline ``arc`` for the sections.

    All sections share the topology of the widest, whose outline gets edges of
    about ``size``. A narrower section gets proportionally shorter edges, and the
    spacing along the body follows them, up to ``size``: a thin end is not made
    of flat elements. The spacing changes by at most :data:`_GROWTH` per layer.
    """
    local = np.minimum(size, _ALONG * size * perimeter / perimeter.max())
    # Limit the change in spacing from one place to the next: |d local / d arc| <= growth.
    for _ in range(2):
        for i in range(1, len(local)):
            local[i] = min(local[i], local[i - 1] + (_GROWTH - 1) * (arc[i] - arc[i - 1]))
        local = local[::-1]
        arc = arc[-1] - arc[::-1]
    density = 1 / local
    count = np.r_[0.0, np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(arc))]
    layers = _layers(count[-1], 1.0)
    return np.interp(np.linspace(0, count[-1], layers + 1), count, arc)


def _encloses(loop, point, normal):
    """Whether a plane contour winds around the guide point."""
    a = loop - point
    b = np.roll(a, -1, axis=0)
    turns = np.arctan2(np.cross(a, b) @ normal, np.einsum("ij,ij->i", a, b))
    return abs(turns.sum()) > np.pi


def sections(points, triangles, start_faces, end_faces, size):
    """Ordered surface polygons, one per transverse station including the two ends.

    End selections are triangle row indices or boolean face masks. The side's
    intrinsic distance field gives guide loops even for a curved tube. Their
    centroids are resampled in arc length, then each section is cut in the plane
    perpendicular to the local path. All polygons wind along the sweep.
    """
    points = np.asarray(points, dtype=float)
    tri = np.asarray(triangles, dtype=np.intp)
    if not np.isfinite(size) or size <= 0:
        raise GridMeshError("sweep element size must be positive and finite")
    phase("Finding the sweep end contours")
    first = _face_rows(start_faces, len(tri), "start")
    last = _face_rows(end_faces, len(tri), "end")
    if np.intersect1d(tri[first], tri[last]).size:
        raise GridMeshError("the two sweep caps must be disjoint")
    rim0, centre0 = _cap(points, tri[first], "start")
    rim1, centre1 = _cap(points, tri[last], "end")
    side_rows = np.ones(len(tri), dtype=bool)
    side_rows[first] = side_rows[last] = False
    side = _Surface(points, tri[side_rows])
    phase("Tracing the centreline between the end contours")
    field, estimate = _distance_field(side, (rim0, rim1))
    guide, perimeter = [centre0], [_perimeter(points[rim0])]
    for level in np.linspace(0, 1, max(9, 2 * _layers(estimate, size) + 1))[1:-1]:
        over(None)
        loops = side.cut(field - level)
        if len(loops) != 1:
            raise GridMeshError("the sweep guide splits; select one unbranched body")
        guide.append(_centroid(loops[0])[0])
        perimeter.append(_perimeter(loops[0]))
    guide = np.array([*guide, centre1])
    perimeter = np.array([*perimeter, _perimeter(points[rim1])])
    # Suppress the small changes in tangent due to triangle diagonals.
    guide[1:-1] = (guide[:-2] + 2 * guide[1:-1] + guide[2:]) / 4
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(guide, axis=0), axis=1))]
    if np.any(np.diff(arc) <= 0):
        raise GridMeshError("the sweep centreline has coincident stations")
    stations = _stations(arc, perimeter, size)
    centres = np.column_stack([np.interp(stations, arc, x) for x in guide.T])
    loops = [points[rim0]]
    phase("Cutting transverse sweep sections")
    # Cutting the closed shell also closes incidental contours through another
    # arm of a tight bend. Only the contour containing this station belongs here.
    shell = _Surface(points, tri)
    # Near a cap the cutting planes turn from the cap's plane to the centreline's normal
    # plane, over about a diameter: a cap at a slant to the centreline would otherwise be
    # crossed by the first planes inside the body.
    ends = []
    for rim, at, inward in ((rim0, 0.0, centres[1] - centres[0]),
                            (rim1, stations[-1], centres[-1] - centres[-2])):
        normal = _centroid(points[rim])[1]
        ends.append((normal if normal @ inward > 0 else -normal, at,
                     _perimeter(points[rim]) / np.pi))
    for i in range(1, len(centres) - 1):
        over(None)
        tangent = centres[i + 1] - centres[i - 1]
        magnitude = np.linalg.norm(tangent)
        if magnitude == 0:
            raise GridMeshError("the sweep centreline reverses direction")
        tangent /= magnitude
        for normal, at, reach in ends:
            weight = max(0.0, 1.0 - abs(stations[i] - at) / reach) ** 2
            tangent = (1 - weight) * tangent + weight * normal
        tangent /= np.linalg.norm(tangent)
        contours = shell.cut((points - centres[i]) @ tangent)
        here = [q for q in contours if _encloses(q, centres[i], tangent)]
        if len(here) != 1:
            raise GridMeshError(f"sweep section {i} has no unique contour around its centre")
        loops.append(here[0])
    loops.append(points[rim1])
    for i, loop in enumerate(loops):
        _, normal = _centroid(loop)
        step = centres[min(i + 1, len(centres) - 1)] - centres[max(i - 1, 0)]
        if normal @ step < 0:
            loops[i] = loop[::-1]
    return loops
