"""Build hexahedral and shell meshes from numbers: faces of quads, swept into solids.

For bodies one can describe -- beams, plates with holes, tubes, impactors -- as opposed to
a surface one has (that is :mod:`.tetmesh`'s). Three steps:

1. A :class:`FaceMesh` of quads, with triangles where the outline asks for them:
   :func:`grid`, :func:`patch` (four boundary curves), :func:`ring` (between two curves),
   :func:`fill_outline` (any outline, with holes).
2. Sweep it: :func:`extrude` or :func:`revolve`. A quad becomes a hexahedron, a triangle a
   pentahedron. :func:`bridge` fills the space between two surfaces, a spoke between hub and
   rim; :func:`join` fuses several blocks where their nodes meet.
3. :func:`add_mesh` checks the :class:`SolidMesh` and writes it into a deck; with ``onto`` it
   shares the nodes of parts that are there already.

Walls are a :class:`ShellMesh`: a line swept by :func:`extrude_line` (a tube), or some of a
body's outer faces (:meth:`SolidMesh.patch`), written by :func:`add_shells`.

Examples
--------
A plate 100 x 60 x 10 with a hole, 3 elements through the thickness:

>>> from HBMToolbox.DynaParser import Deck
>>> face = fill_outline(rectangle(100, 60), holes=[circle(20, (50, 30), size=5)], size=5)
>>> plate = extrude(face, 10, layers=3)
>>> plate.check().ok
True
>>> deck = Deck()
>>> _ = deck.add_material_elastic(1)
>>> report = add_mesh(deck, plate, material=1, title="plate")
>>> deck.part_element_family(report.part)
'solid'
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ._faces import _compact, _solid_faces
from ._matching import matched, normal
from ._newmesh import (
    InsertError,
    InsertReport,
    as_written,
    free_faces,
    insert_solids,
    meet,
    on_edges,
)

__all__ = ["FaceMesh", "MeshCheck", "ShellMesh", "SolidMesh", "add_mesh", "add_shells",
           "bridge", "circle", "extrude", "extrude_line", "fill_outline", "grid", "i_section",
           "join", "patch", "rectangle", "revolve", "ring", "section_face"]

#: Nodes closer than this fraction of the mesh's size are one node.
_SAME = 1e-7
#: A solid corner with a scaled Jacobian at or below this fails the check.
MIN_JACOBIAN = 0.1


# ------------------------------------------------------------------------------------------
# meshes
# ------------------------------------------------------------------------------------------

@dataclass
class FaceMesh:
    """Quads and triangles in a plane: ``points`` ``(n, 2)``, ``faces`` ``(m, 4)`` indices,
    a triangle with its last node repeated. All wound counter-clockwise."""

    points: np.ndarray
    faces: np.ndarray

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=float).reshape(-1, 2)
        self.faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 4)
        turned = _face_areas(self.points, self.faces) < 0
        tri = self.faces[:, 2] == self.faces[:, 3]
        self.faces[turned & ~tri] = self.faces[turned & ~tri][:, [0, 3, 2, 1]]
        self.faces[turned & tri] = self.faces[turned & tri][:, [0, 2, 1, 1]]

    @property
    def triangles(self) -> int:
        return int((self.faces[:, 2] == self.faces[:, 3]).sum())

    @property
    def area(self) -> float:
        return float(_face_areas(self.points, self.faces).sum())

    def moved(self, dx: float = 0.0, dy: float = 0.0) -> FaceMesh:
        return FaceMesh(self.points + [dx, dy], self.faces)


@dataclass
class MeshCheck:
    """What :meth:`SolidMesh.check` found; ``ok`` when there is no finding."""

    hexas: int
    pentas: int
    others: int
    volume: float
    min_jacobian: float
    pieces: int
    findings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.findings

    def text(self) -> str:
        shapes = [f"{n} {name}" for n, name in ((self.hexas, "hexahedra"),
                                                (self.pentas, "pentahedra"),
                                                (self.others, "other")) if n]
        lines = [f"{', '.join(shapes)}; volume {self.volume:.6g}, smallest scaled Jacobian "
                 f"{self.min_jacobian:.2f}, {self.pieces} connected piece(s)"]
        return "\n".join(lines + [f"NOT OK -- {f}" for f in self.findings])


@dataclass
class SolidMesh:
    """Solids: ``points`` ``(n, 3)`` and ``cells`` ``(m, 8)`` indices as LS-DYNA writes them
    (a pentahedron ``N1 N2 N3 N4 N5 N5 N6 N6``)."""

    points: np.ndarray
    cells: np.ndarray

    def moved(self, offset) -> SolidMesh:
        return SolidMesh(self.points + np.asarray(offset, dtype=float), self.cells)

    def along(self, axis: str) -> SolidMesh:
        """Turned so that what was z points along ``axis`` (``"x"``, ``"y"``, ``"z"``); the
        face's two directions become the next two axes in turn (for ``"x"``: y, z)."""
        return SolidMesh(_along(self.points, axis), self.cells)

    def skin(self) -> np.ndarray:
        """The outer faces, ``(m, 4)`` indices into ``points`` (a triangle with its last one
        repeated): the surface to fill with tets instead, ``tetmesh.compute_body``."""
        return free_faces(_compact(_solid_faces(self.cells + 1))) - 1

    def patch(self, where) -> ShellMesh:
        """Those outer faces for which ``where(centres, normals)`` is true -- two ``(m, 3)``
        arrays, the normals of unit length and outward, to a mask: what a :func:`bridge` starts
        from, or a wall of shells on the body."""
        faces = self.skin()
        p = self.points[faces]
        out = _face_normals(p)
        tri = faces[:, 2] == faces[:, 3]
        middle = np.where(tri[:, None], p[:, :3].mean(axis=1), p.mean(axis=1))
        size = np.linalg.norm(out, axis=1, keepdims=True)
        mask = np.asarray(where(middle, out / np.where(size > 0, size, 1)), dtype=bool)
        if mask.shape != (len(faces),):
            raise ValueError("where(centres, normals) has to say yes or no for every face")
        if not mask.any():
            raise ValueError("no outer face of the mesh is in the patch")
        return ShellMesh(*_compacted(self.points, faces[mask]))

    def check(self) -> MeshCheck:
        """Volumes, corner angles, and whether the blocks really are connected."""
        distinct = _distinct(self.cells)
        jac = _scaled_jacobians(self.points, self.cells)
        volumes = _volumes(self.points, self.cells)
        out = MeshCheck(int((distinct == 8).sum()), int((distinct == 6).sum()),
                        int(((distinct != 8) & (distinct != 6)).sum()), float(volumes.sum()),
                        float(jac.min(initial=1.0)), _pieces(self.cells, len(self.points)))
        add = out.findings.append
        if not len(self.cells):
            add("the mesh has no element")
            return out
        if (volumes <= 0).any():
            add(f"{int((volumes <= 0).sum())} element(s) without positive volume")
        if out.min_jacobian <= MIN_JACOBIAN:
            add(f"{int((jac <= MIN_JACOBIAN).sum())} element(s) with a corner nearly flat or "
                f"folded (scaled Jacobian {MIN_JACOBIAN} or less)")
        hanging = _hanging(self.points, self.cells)
        if hanging:
            add(f"{hanging} node(s) lie on another element's free edge without being part of "
                "it: blocks that touch but are not connected")
        return out


@dataclass
class ShellMesh:
    """Quads and triangles in space: ``points`` ``(n, 3)``, ``faces`` ``(m, 4)`` indices, a
    triangle with its last node repeated."""

    points: np.ndarray
    faces: np.ndarray

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=float).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 4)

    def moved(self, offset) -> ShellMesh:
        return ShellMesh(self.points + np.asarray(offset, dtype=float), self.faces)

    def along(self, axis: str) -> ShellMesh:
        """Turned so that what was z points along ``axis``, as :meth:`SolidMesh.along`."""
        return ShellMesh(_along(self.points, axis), self.faces)

    def check(self) -> list[str]:
        """What is wrong with the mesh, in words; empty when nothing is."""
        if not len(self.faces):
            return ["the mesh has no element"]
        found = []
        bad = int((_corner_sines(self.points, self.faces) <= MIN_JACOBIAN).sum())
        if bad:
            found.append(f"{bad} element(s) with a corner nearly flat or folded")
        loose = len(on_edges(self.points, self.faces))
        if loose:
            found.append(f"{loose} node(s) lie on another element's edge without being part of "
                         "it: walls that touch but are not connected")
        return found


# ------------------------------------------------------------------------------------------
# outlines: closed polygons, (k, 2), the first point not repeated
# ------------------------------------------------------------------------------------------

def rectangle(width: float, height: float, corner=(0.0, 0.0)) -> np.ndarray:
    """A rectangle from its lower left ``corner``."""
    x, y = corner
    return np.array([[x, y], [x + width, y], [x + width, y + height], [x, y + height]],
                    dtype=float)


def circle(diameter: float, centre=(0.0, 0.0), size: float | None = None) -> np.ndarray:
    """A circle as a polygon with edges of about ``size`` (a multiple of 4 of them, 24 without
    it, never fewer than 12)."""
    n = 24 if size is None else max(12, 4 * round(math.pi * diameter / size / 4))
    t = 2 * np.pi * np.arange(n) / n
    return np.asarray(centre, dtype=float) + diameter / 2 * np.stack([np.cos(t), np.sin(t)], 1)


def i_section(height: float, width: float, web: float, flange: float, radius: float = 0.0,
              size: float | None = None) -> np.ndarray:
    """The outline of an I-beam about its centre: depth ``height`` in y, ``width`` in x, the
    ``web`` and ``flange`` thickness and the fillets' ``radius``."""
    x, y = web / 2, height / 2 - flange
    if min(height, width, web, flange) <= 0 or radius < 0 or y <= radius \
            or x + radius >= width / 2:
        raise ValueError("no such I-section: the web, flanges and fillets do not fit into "
                         f"{height} x {width}")
    n = 1 if not radius else max(2, round(math.pi * radius / 2 / (size or radius / 2)))
    t = np.pi - np.linspace(0, np.pi / 2, n + 1)
    fillet = (np.stack([x + radius + radius * np.cos(t), y - radius + radius * np.sin(t)], 1)
              if radius else np.array([[x, y]]))          # web -> flange, upper right
    quarter = np.concatenate([fillet, [[width / 2, y], [width / 2, height / 2]]])
    right = np.concatenate([quarter[::-1] * [1, -1], quarter])          # lower to upper right
    return np.concatenate([right, -right])


def section_face(shape, size: float, holes=()) -> FaceMesh:
    """The meshed face of a section given as plain data.

    ``shape``: a list of points, or a dict with one of ``rectangle: [width, height]``,
    ``circle: diameter``, ``tube: [outer, inner diameter]``, ``i_section: [height, width,
    web, flange, radius]`` -- those about the origin. ``holes``: ``[x, y, diameter]`` each.
    """
    cuts = []
    for hole in holes:
        x, y, diameter = (float(v) for v in hole)
        cuts.append(circle(diameter, (x, y), size))
    if not isinstance(shape, dict):
        return fill_outline(shape, size, cuts)
    if len(shape) != 1:
        raise ValueError("a section is one shape: rectangle, circle, tube or i_section")
    (kind, value), = shape.items()
    values = [float(v) for v in np.atleast_1d(value)]
    known = {"rectangle": (2, 2), "circle": (1, 1), "tube": (2, 2), "i_section": (4, 5)}
    if kind not in known:
        raise ValueError(f"unknown shape {kind!r}: rectangle, circle, tube or i_section")
    if not known[kind][0] <= len(values) <= known[kind][1] or min(values[:4]) <= 0:
        raise ValueError(f"wrong values for {kind}: {value}")
    if kind == "tube":
        outer, inner = values
        if inner >= outer or cuts:
            raise ValueError("a tube is [outer, inner diameter], the outer larger, without "
                             "further holes")
        outside = circle(outer, size=size)
        return ring(outside * (inner / outer), outside,
                    max(1, round((outer - inner) / 2 / size)))
    if kind == "rectangle":
        outline = rectangle(*values, (-values[0] / 2, -values[1] / 2))
    elif kind == "circle":
        outline = circle(*values, size=size)
    else:
        outline = i_section(*values, size=size)
    return fill_outline(outline, size, cuts)


# ------------------------------------------------------------------------------------------
# faces
# ------------------------------------------------------------------------------------------

def grid(x, y) -> FaceMesh:
    """Quads over the coordinates ``x`` by ``y`` (increasing)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return _structured(np.stack(np.meshgrid(x, y, indexing="ij"), -1))


def patch(bottom, top, left, right) -> FaceMesh:
    """Quads between four curves (``(k, 2)`` points each): ``bottom`` and ``top`` run the same
    way with equally many points, so do ``left`` and ``right``, from bottom to top."""
    bottom, top, left, right = (np.asarray(c, dtype=float) for c in (bottom, top, left, right))
    if len(bottom) != len(top) or len(left) != len(right):
        raise ValueError("opposite curves of a patch need equally many points")
    origin = bottom[0].copy()
    bottom, top, left, right = (curve - origin for curve in (bottom, top, left, right))
    span = np.ptp(np.concatenate([bottom, top, left, right]), axis=0)
    tolerance = 1e-8 + 8 * np.finfo(float).eps * span
    ends = ((bottom[0], left[0]), (bottom[-1], right[0]), (top[0], left[-1]),
            (top[-1], right[-1]))
    if any(not (np.abs(a - b) <= tolerance).all() for a, b in ends):
        raise ValueError("the curves of a patch do not meet at its corners")
    u = np.linspace(0, 1, len(bottom))[:, None, None]
    v = np.linspace(0, 1, len(left))[None, :, None]
    return _structured((1 - v) * bottom[:, None] + v * top[:, None]
                       + (1 - u) * left[None] + u * right[None]
                       - (1 - u) * (1 - v) * bottom[0] - u * (1 - v) * bottom[-1]
                       - (1 - u) * v * top[0] - u * v * top[-1] + origin)


def ring(inner, outer, layers: int) -> FaceMesh:
    """Quads between two closed outlines with equally many points, matched in order."""
    inner, outer = np.asarray(inner, dtype=float), np.asarray(outer, dtype=float)
    if inner.shape != outer.shape:
        raise ValueError("the two outlines of a ring need equally many points")
    t = np.linspace(0, 1, int(layers) + 1)[None, :, None]
    block = inner[:, None] * (1 - t) + outer[:, None] * t
    return join(_structured(np.concatenate([block, block[:1]])))


def fill_outline(outline, size: float, holes=()) -> FaceMesh:
    """Fill a closed outline, less its holes, with quads of about ``size`` and as few
    triangles as the shape allows.

    ``outline`` and each of ``holes`` are closed polygons (:func:`rectangle`, :func:`circle`,
    :func:`i_section` or points); long edges are divided, short ones kept. A rectangle comes
    out as a plain grid. A wall gets one element per ``size`` of its thickness: for bending,
    choose a third of the thinnest wall or less.
    """
    from scipy.spatial import Delaunay, cKDTree

    size = float(size)
    if not size > 0:
        raise ValueError("size must be positive")
    boundary = _loop(outline)
    origin = boundary[0]
    loops = [_divided(boundary - origin, size)]
    loops += [_divided(_loop(h) - origin, size)[::-1] for h in holes]  # body on the left
    want = sum(_area(lp) for lp in loops)
    for hole in loops[1:]:
        if not _inside(hole, loops[:1]).all():
            raise ValueError("a hole reaches outside the outline")
    if want <= 0:
        raise ValueError("the holes leave nothing of the outline")

    for _ in range(12):
        edge = np.concatenate(loops)
        ends = np.concatenate([np.roll(lp, -1, 0) for lp in loops])
        inner = _interior(loops, edge, ends, size)
        points = np.concatenate([edge, inner])
        tri = Delaunay(points).simplices
        a, b, c = (points[tri[:, k]] for k in range(3))
        twice = _cross(b - a, c - a)
        tri = tri[(np.abs(twice) > 1e-9 * size * size) & _inside((a + b + c) / 3, loops)]
        lost = _missing_edges(tri, loops)
        if not any(len(m) for m in lost):
            break
        loops = [_split(lp, m) for lp, m in zip(loops, lost, strict=True)]
    else:
        raise ValueError("the outline could not be meshed: it crosses itself, or parts of it "
                         f"are far closer together than size {size}")
    faces = _paired(points, tri)
    points = _smoothed(points, faces, len(edge))
    used, faces = np.unique(faces, return_inverse=True)
    mesh = FaceMesh(points[used], faces.reshape(-1, 4))
    if not math.isclose(mesh.area, want, rel_tol=1e-6):
        raise ValueError("the outline could not be meshed: does it cross itself or a hole?")
    mesh.points += origin
    if len(cKDTree(mesh.points).query_pairs(1e-6 * size)):
        raise ValueError("the outline touches itself or a hole")
    return mesh


# ------------------------------------------------------------------------------------------
# solids
# ------------------------------------------------------------------------------------------

def extrude(face: FaceMesh, length, layers: int | None = None) -> SolidMesh:
    """Sweep ``face`` along z from 0 to ``length`` in ``layers``; or give the z of every layer
    as a list for ``length``. Quads make hexahedra, triangles pentahedra."""
    z = _levels(length, layers)
    n = len(face.points)
    points = np.column_stack([np.tile(face.points, (len(z), 1)), np.repeat(z, n)])
    return SolidMesh(points, _swept(points, face.faces, [(k * n, (k + 1) * n)
                                                         for k in range(len(z) - 1)]))


def revolve(face: FaceMesh, angle: float = 360.0, segments: int = 36) -> SolidMesh:
    """Turn ``face`` about its own y axis, which becomes z: x is the radius, from 0 on.

    Elements with an edge on the axis become pentahedra. A quad that touches the axis with
    one corner only has no such shape and is refused.
    """
    x = face.points[:, 0]
    span = float(np.ptp(face.points, axis=0).max())
    if x.min() < -_SAME * span:
        raise ValueError("a face to revolve lies at x >= 0: x is the radius")
    if not 0 < angle <= 360 or segments < (3 if angle == 360 else 1):
        raise ValueError("revolve by an angle up to 360 degrees, in 3 segments or more for a "
                         "full turn")
    on_axis = x <= _SAME * span
    quads = face.faces[face.faces[:, 2] != face.faces[:, 3]]
    if (on_axis[quads].sum(axis=1) == 1).any():
        raise ValueError("a quad touches the axis with one corner only: put an edge on the "
                         "axis, or leave a hole")
    full = angle == 360
    turns = np.deg2rad(angle) * np.arange(segments + (not full)) / segments
    n = len(face.points)
    r = np.where(on_axis, 0.0, x)
    points = np.concatenate([np.column_stack([r * math.cos(t), r * math.sin(t),
                                              face.points[:, 1]]) for t in turns])
    steps = [(k * n, (k + 1) % len(turns) * n) for k in range(segments)]
    same = np.arange(len(points))
    same[np.tile(on_axis, len(turns))] = np.tile(np.flatnonzero(on_axis), len(turns))
    return SolidMesh(*_compacted(points, _swept(points, face.faces, steps, same)))


def extrude_line(line, length, layers: int | None = None, *, closed: bool = True) -> ShellMesh:
    """Sweep a line of ``(u, v)`` points along z into a wall of shells, the line's points its
    nodes: a tube from a :func:`circle`, or with ``closed=False`` an open profile. ``length``
    and ``layers`` as for :func:`extrude`. The normals of a closed outline point outward.

    >>> tube = extrude_line(circle(30, size=5), 100, layers=20)
    >>> len(tube.faces), tube.check()
    (400, [])
    """
    line = _loop(line) if closed else np.asarray(line, dtype=float).reshape(-1, 2)
    if len(line) < (3 if closed else 2):
        raise ValueError("a line needs two points, a closed one three")
    z = _levels(length, layers)
    n = len(line)
    a = np.arange(n if closed else n - 1)
    side = np.stack([a, (a + 1) % n, (a + 1) % n + n, a + n], axis=1)
    return ShellMesh(np.column_stack([np.tile(line, (len(z), 1)), np.repeat(z, n)]),
                     np.concatenate([side + k * n for k in range(len(z) - 1)]))


def bridge(one: ShellMesh, two: ShellMesh, layers: int | None = None, *, bend: float = 1.0,
           middle: float = 1.0) -> SolidMesh:
    """Solids between two surfaces: every quad of ``one`` is swept to its partner in ``two``.

    The two are patches of the same layout -- 4 x 8 quads each, say -- whose sizes, shapes and
    numbering may differ, and whose normals face the bridge, as those of a body's outer faces
    do; :meth:`SolidMesh.patch` takes them off bodies, and the nodes at
    both ends are the patches' own, so :func:`join` or ``add_mesh(..., onto=...)`` connects
    the bridge to those bodies. A layout that fits in one way only, a filled circle's, has
    to be turned alike at both ends, or the bridge twists (``check`` finds what folds).

    ``layers``: elements along the way; default: about as long as the patches' are. ``bend``:
    1 leaves and meets the surfaces square to them, in a curve; 0 goes straight. ``middle``
    scales the cross-section half way: 0.7 gives a waist.
    """
    a, b = one.points, two.points
    b = b[matched(a, b, one.faces, two.faces)]
    way = b.mean(axis=0) - a.mean(axis=0)
    span = float(np.linalg.norm(way))
    if not span > 0:
        raise ValueError("the two patches are at the same place")
    if layers is None:
        edge = np.concatenate([np.linalg.norm(x[one.faces[:, k]] - x[one.faces[:, (k + 1) % 4]],
                                              axis=1) for x in (a, b) for k in range(4)])
        layers = max(1, round(span / float(np.median(edge[edge > 0]))))
    if int(layers) < 1 or not middle > 0:
        raise ValueError("a bridge needs a layer or more and a middle above 0")
    start, end = normal(a, one.faces), -normal(two.points, two.faces)
    for which, along in (("first", start), ("second", end)):
        if along @ way < -0.5 * span:
            raise ValueError(f"the {which} patch looks away from the other one: take the side of "
                             "the body that faces it, or turn the patch's faces round")
    # A cubic from a to b for every node. Its direction at the ends: the node's own straight way,
    # or the patches' normals; its speed there the one that makes a part of a circle of a turn,
    # so that the inner and the outer side of a bend stay apart.
    t = np.linspace(0.0, 1.0, int(layers) + 1)[:, None, None]
    turn = math.acos(float(np.clip(start @ end, -1, 1)))
    speed = np.linalg.norm(b - a, axis=1, keepdims=True) / math.cos(turn / 4) ** 2
    leave = bend * speed * start + (1 - bend) * (b - a)
    arrive = bend * speed * end + (1 - bend) * (b - a)
    points = (a + (b - a) * (3 * t**2 - 2 * t**3) + (t**3 - 2 * t**2 + t) * leave
              + (t**3 - t**2) * arrive)
    centre = points.mean(axis=1, keepdims=True)
    points = centre + (points - centre) * (1 + (middle - 1) * np.sin(np.pi * t) ** 2)
    n = len(a)
    points = points.reshape(-1, 3)
    return SolidMesh(points, _swept(points, one.faces, [(k * n, (k + 1) * n)
                                                        for k in range(int(layers))]))


def join(*meshes):
    """One mesh of several, all faces, all solids or all shells: nodes at one place are fused."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if not meshes or len({type(m) for m in meshes}) != 1:
        raise ValueError("join takes faces, solids or shells, not a mixture")
    name = "cells" if isinstance(meshes[0], SolidMesh) else "faces"
    starts = np.cumsum([0] + [len(m.points) for m in meshes])
    points = np.concatenate([m.points for m in meshes])
    cells = np.concatenate([getattr(m, name) + s for m, s in
                            zip(meshes, starts[:-1], strict=True)])
    tol = _SAME * float(np.ptp(points, axis=0).max())
    pairs = cKDTree(points).query_pairs(tol, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(points),) * 2)
    _, label = connected_components(graph, directed=False)
    _, first = np.unique(label, return_index=True)
    merged = first[label][cells]
    if (_distinct(merged) != _distinct(cells)).any():
        raise ValueError("an element is smaller than the distance at which nodes are fused")
    used, index = np.unique(merged, return_inverse=True)
    return type(meshes[0])(points[used], index.reshape(cells.shape))


def add_mesh(deck, mesh: SolidMesh, part: int | None = None, *, material: int | None = None,
             title: str | None = None, elform: int = 1, include=None,
             onto=None, ids_from=None) -> InsertReport:
    """Write ``mesh`` into ``deck`` as new nodes and solids; return what was added.

    ``part``: an existing solid part, or None for a new one with ``material``, ``title`` and a
    section of ``elform``. ``include``: the file for it (default: the part's, else the
    master). The mesh is checked as the cards will hold it; ``ValueError``, with the deck
    as it was, when it fails (:meth:`SolidMesh.check`) or the target does not fit. The new
    nodes are the mesh's own -- unless ``onto`` names parts of the deck (an id or several): where
    the mesh stands on their nodes it uses those, and is refused where it only touches them.
    ``ids_from``: where the new node and element ids begin (:func:`._newmesh.insert_solids`).
    """
    mesh = SolidMesh(as_written(mesh.points), mesh.cells)
    found = mesh.check()
    if not found.ok:
        raise InsertError("the mesh did not pass its check:\n" + found.text())
    points, cells, shared = (mesh.points, mesh.cells, None) if onto is None else \
        meet(deck, mesh.points, mesh.cells, mesh.skin(), onto)
    report = insert_solids(deck, points, cells, part, shared=shared, material=material,
                           title=title, elform=elform, include=include, ids_from=ids_from)
    if found.pentas:
        report.notes.append(f"{found.pentas} pentahedra: ESORT = 1 on *CONTROL_SOLID gives "
                            "them their own element formulation")
    if elform == 1 and report.new_part:
        report.notes.append("ELFORM 1 (one point) needs hourglass control, *HOURGLASS")
    return report


def add_shells(deck, mesh: ShellMesh, part: int | None = None, *, material: int | None = None,
               thickness: float | None = None, title: str | None = None, elform: int = 16,
               include=None, onto=None, ids_from=None) -> InsertReport:
    """Write ``mesh`` into ``deck`` as new nodes and shells; return what was added.

    As :func:`add_mesh`, ``onto`` included: a tube given the part it is plugged into shares that
    part's nodes. A new part needs ``material`` and ``thickness``.
    """
    mesh = ShellMesh(as_written(mesh.points), np.asarray(mesh.faces, dtype=np.int64))
    found = mesh.check()
    if found:
        raise InsertError("the mesh did not pass its check:\n" + "\n".join(found))
    if part is not None and thickness is not None:
        raise InsertError(f"the thickness is for a new part; part {part} keeps its section's")
    if part is None and not (thickness is not None and thickness > 0):
        raise InsertError("a new shell part needs a thickness above 0")
    points, faces, shared = (mesh.points, mesh.faces, None) if onto is None else \
        meet(deck, mesh.points, mesh.faces, mesh.faces, onto)
    return insert_solids(deck, points, faces, part, shared=shared, material=material,
                         title=title, elform=elform, include=include, family="shell",
                         thickness=thickness, ids_from=ids_from)


# ------------------------------------------------------------------------------------------
# sweeping
# ------------------------------------------------------------------------------------------

def _structured(block: np.ndarray) -> FaceMesh:
    """The quads of a ``(nu, nv, 2)`` block of points."""
    nu, nv = block.shape[:2]
    if nu < 2 or nv < 2:
        raise ValueError("a block needs at least two points each way")
    q = np.arange(nu * nv).reshape(nu, nv)
    return FaceMesh(block.reshape(-1, 2), np.stack(
        [q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]], -1).reshape(-1, 4))


def _swept(points, faces, steps, same=None) -> np.ndarray:
    """The cells between copies of ``faces``: ``steps`` are the (from, to) index offsets.
    ``same``: the index each point stands for (points on an axis are one)."""
    same = np.arange(len(points)) if same is None else same
    tri = faces[:, 2] == faces[:, 3]
    out = []
    for low, high in steps:
        q0, q1 = same[faces[~tri] + low], same[faces[~tri] + high]
        shut = q0 == q1                                      # corners on the axis
        whole = ~shut.any(axis=1)
        out.append(np.hstack([q0[whole], q1[whole]]))
        for k in range(4):                                   # the edge k, k+1 is on it
            row = shut[:, k] & shut[:, (k + 1) % 4] & ~whole
            a, b, c, d = (np.roll(q0[row], -k, 1).T)         # a, b on the axis
            c1, d1 = np.roll(q1[row], -k, 1).T[2:]
            out.append(_penta((a, d, d1), (b, c, c1)))
        t0, t1 = same[faces[tri][:, :3] + low], same[faces[tri][:, :3] + high]
        shut = t0 == t1
        whole = ~shut.any(axis=1)
        out.append(_penta(tuple(t0[whole].T), tuple(t1[whole].T)))
        for k in range(3):
            a, b, c = np.roll(t0, -k, 1).T
            b1, c1 = np.roll(t1, -k, 1).T[1:]
            here = np.roll(shut, -k, 1)
            row = here[:, 0] & here[:, 1]                    # an edge on it: a tetrahedron
            out.append(np.stack([a, b, c, c1, c1, c1, c1, c1], 1)[row])
            row = here[:, 0] & ~here[:, 1] & ~here[:, 2]     # a corner: a pyramid
            out.append(np.stack([b, c, c1, b1, a, a, a, a], 1)[row])
    cells = np.concatenate(out)
    wrong = _volumes(points, cells) < 0
    cells[wrong] = _mirrored(cells[wrong])
    return cells


def _penta(one, two) -> np.ndarray:
    """Pentahedra between the triangles ``one`` and ``two``, in LS-DYNA's layout."""
    a, b, c = one
    a1, b1, c1 = two
    return np.stack([b, a, a1, b1, c, c, c1, c1], 1)


def _mirrored(cells: np.ndarray) -> np.ndarray:
    """The same cells with the opposite orientation, each still in its own layout."""
    out = cells[:, [0, 3, 2, 1, 4, 7, 6, 5]]                  # hexahedron, pyramid
    penta = (cells[:, 4] == cells[:, 5]) & (cells[:, 6] == cells[:, 7]) \
        & (cells[:, 5] != cells[:, 6])
    out[penta] = cells[penta][:, [3, 2, 1, 0, 6, 6, 4, 4]]
    tet = cells[:, 3] == cells[:, 4]
    out[tet] = cells[tet][:, [0, 2, 1, 3, 3, 3, 3, 3]]
    return out


def _levels(length, layers) -> np.ndarray:
    z = (np.linspace(0.0, float(length), int(layers or 1) + 1) if np.ndim(length) == 0
         else np.asarray(length, dtype=float))
    if len(z) < 2 or not (np.diff(z) > 0).all():
        raise ValueError("an extrusion needs increasing positions and a positive length")
    return z


def _along(points, axis: str) -> np.ndarray:
    order = {"x": [2, 0, 1], "y": [1, 2, 0], "z": [0, 1, 2]}.get(str(axis).lower())
    if order is None:
        raise ValueError(f"axis is 'x', 'y' or 'z', not {axis!r}")
    return points[:, order]


def _compacted(points, cells) -> tuple[np.ndarray, np.ndarray]:
    used, index = np.unique(cells, return_inverse=True)
    return points[used], index.reshape(cells.shape)


# ------------------------------------------------------------------------------------------
# measuring
# ------------------------------------------------------------------------------------------

def _distinct(cells: np.ndarray) -> np.ndarray:
    return 1 + (np.diff(np.sort(cells, axis=1), axis=1) != 0).sum(axis=1)


def _volumes(points, cells) -> np.ndarray:
    """Signed volumes, by the faces' triangles (a quad about its centre)."""
    if not len(cells):
        return np.zeros(0)
    faces, owner = _solid_faces(cells + 1, with_owner=True)
    p = points[faces - 1] - points[cells[:, 0]][owner][:, None]
    # The sum of the four triangle normals is the cross product of the
    # diagonals. Any point in the plane gives the same result for a triangle.
    parts = np.einsum("ij,ij->i", p.mean(axis=1), _face_normals(p))
    return np.bincount(owner, weights=parts / 6, minlength=len(cells))


def _scaled_jacobians(points, cells) -> np.ndarray:
    """The worst corner of every element: 1 for a cube or a prism on an equilateral triangle."""
    out = np.ones(len(cells))
    shape = _distinct(cells)
    hexa = ((0, 1, 3, 4), (1, 2, 0, 5), (2, 3, 1, 6), (3, 0, 2, 7),
            (4, 7, 5, 0), (5, 4, 6, 1), (6, 5, 7, 2), (7, 6, 4, 3))
    # corner, its two neighbours in the triangle, the one across
    penta = ((0, 4, 1, 3), (1, 0, 4, 2), (4, 1, 0, 6), (3, 2, 6, 0), (2, 6, 3, 1), (6, 3, 2, 4))
    for corners, count, full in ((hexa, 8, 1.0), (penta, 6, math.sqrt(0.75))):
        rows = np.flatnonzero(shape == count)
        p = points[cells[rows]]
        for at, u, v, w in corners:
            e = [p[:, k] - p[:, at] for k in (u, v, w)]
            size = np.prod([np.linalg.norm(x, axis=1) for x in e], axis=0)
            det = np.einsum("ij,ij->i", np.cross(e[0], e[1]), e[2])
            out[rows] = np.minimum(out[rows], det / np.where(size > 0, size, 1) / full)
    return out


def _pieces(cells, n: int) -> int:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a = np.repeat(cells[:, 0], cells.shape[1])
    graph = coo_matrix((np.ones(len(a)), (a, cells.ravel())), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    return len(np.unique(label[cells[:, 0]]))


def _hanging(points, cells) -> int:
    """How many free-surface nodes lie on a free edge (its ends included) they are no part of."""
    return len(on_edges(points, free_faces(_compact(_solid_faces(cells + 1))) - 1))


def _face_normals(p) -> np.ndarray:
    """Twice-area normals of ``(m, 4, 3)`` quads; of a triangle (last corner repeated) alike."""
    return np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])


def _corner_sines(points, faces) -> np.ndarray:
    """The worst corner of every quad and triangle in space: the sine of its angle, negative
    where the face folds back on itself."""
    p = points[faces]
    up = _face_normals(p)
    size = np.linalg.norm(up, axis=1, keepdims=True)
    up = up / np.where(size > 0, size, 1)
    out = np.where(size[:, 0] > 0, 1.0, 0.0)
    for count, rows in ((4, faces[:, 2] != faces[:, 3]), (3, faces[:, 2] == faces[:, 3])):
        for k in range(count):
            u = p[rows, (k + 1) % count] - p[rows, k]
            v = p[rows, (k - 1) % count] - p[rows, k]
            both = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
            sine = np.einsum("ij,ij->i", np.cross(u, v), up[rows]) / np.where(both > 0, both, 1)
            out[rows] = np.minimum(out[rows], sine)
    return out


# ------------------------------------------------------------------------------------------
# filling an outline
# ------------------------------------------------------------------------------------------

def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _area(loop) -> float:
    local = loop[1:] - loop[0]
    return float(_cross(local[:-1], local[1:]).sum() / 2)


def _face_areas(points, faces) -> np.ndarray:
    p = points[faces]
    return _cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]) / 2


def _loop(outline) -> np.ndarray:
    """A clean counter-clockwise loop."""
    loop = np.asarray(outline, dtype=float).reshape(-1, 2)
    if len(loop) < 3 or not np.isfinite(loop).all():
        raise ValueError("an outline needs three points or more")
    if (np.abs(loop[0] - loop[-1]) <= 1e-8 + 8 * np.finfo(float).eps * np.ptp(loop, axis=0)).all():
        loop = loop[:-1]
    if len(loop) < 3:
        raise ValueError("an outline needs three points or more")
    if (np.linalg.norm(np.roll(loop, -1, 0) - loop, axis=1) == 0).any():
        raise ValueError("an outline repeats a point")
    area = _area(loop)
    if area == 0:
        raise ValueError("an outline encloses nothing")
    return loop if area > 0 else loop[::-1]


def _divided(loop, size: float) -> np.ndarray:
    out = []
    for a, b in zip(loop, np.roll(loop, -1, 0), strict=True):
        n = max(1, round(float(np.linalg.norm(b - a)) / size))
        out.append(a + (b - a) * np.arange(n)[:, None] / n)
    return np.concatenate(out)


def _split(loop, where) -> np.ndarray:
    """``loop`` with the edges from the points ``where`` halved."""
    nxt = np.roll(loop, -1, 0)
    return np.insert(loop, np.asarray(where, dtype=int) + 1, (loop + nxt)[where] / 2, axis=0) \
        if len(where) else loop


def _inside(points, loops) -> np.ndarray:
    """Which points lie inside, by the crossings of a ray with all the loops."""
    odd = np.zeros(len(points), dtype=bool)
    x, y = points[:, 0], points[:, 1]
    for loop in loops:
        for (ax, ay), (bx, by) in zip(loop, np.roll(loop, -1, 0), strict=True):
            if ay != by:
                odd ^= ((ay > y) != (by > y)) & (x < ax + (y - ay) * (bx - ax) / (by - ay))
    return odd


def _clearance(points, a, b) -> np.ndarray:
    """Distance of each point to the nearest of the segments ``a`` - ``b``."""
    best = np.full(len(points), np.inf)
    for p, q in zip(a, b, strict=True):
        d = q - p
        t = np.clip((points - p) @ d / (d @ d), 0, 1)
        best = np.minimum(best, np.linalg.norm(points - p - t[:, None] * d, axis=1))
    return best


def _interior(loops, a, b, size: float) -> np.ndarray:
    """Points to mesh with: a row beside every boundary, then a grid in what is left."""
    rows = []
    for loop in loops:
        back, ahead = loop - np.roll(loop, 1, 0), np.roll(loop, -1, 0) - loop
        back /= np.linalg.norm(back, axis=1)[:, None]
        ahead /= np.linalg.norm(ahead, axis=1)[:, None]
        n0, n1 = (np.stack([-t[:, 1], t[:, 0]], 1) for t in (back, ahead))     # inward
        mid = n0 + n1
        mid /= np.maximum((mid * n0).sum(1), 0.5)[:, None]                     # mitred
        rows.append(loop + size * mid)
    lo, hi = loops[0].min(0), loops[0].max(0)
    n = np.maximum(1, np.round((hi - lo) / size)).astype(int)
    gx, gy = (np.linspace(lo[k], hi[k], n[k] + 1) for k in range(2))
    rows.append(np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2))
    points = np.concatenate(rows)
    points = points[_inside(points, loops)]
    points = points[_clearance(points, a, b) > 0.6 * size]
    kept, cells = [], {}                                     # first come, first served
    gap = 0.7 * size
    for p in points:
        i, j = int(p[0] // gap), int(p[1] // gap)
        near = (q for k in range(i - 1, i + 2) for m in range(j - 1, j + 2)
                for q in cells.get((k, m), ()))
        if all(math.dist(p, q) > gap for q in near):
            cells.setdefault((i, j), []).append(p)
            kept.append(p)
    return np.array(kept).reshape(-1, 2)


def _missing_edges(tri, loops) -> list[np.ndarray]:
    """Per loop, the points whose edge to the next one no triangle has."""
    have = {frozenset(e) for t in tri.tolist() for e in ((t[0], t[1]), (t[1], t[2]),
                                                         (t[2], t[0]))}
    out, start = [], 0
    for loop in loops:
        n = len(loop)
        out.append(np.array([k for k in range(n)
                             if frozenset((start + k, start + (k + 1) % n)) not in have],
                            dtype=int))
        start += n
    return out


def _paired(points, tri) -> np.ndarray:
    """Triangles fused two by two into quads, the squarest first."""
    a, b, c = (points[tri[:, k]] for k in range(3))
    turned = _cross(b - a, c - a) < 0
    tri = np.where(turned[:, None], tri[:, [0, 2, 1]], tri)
    owner: dict = {}
    options = []
    for t, (i, j, k) in enumerate(tri.tolist()):
        for u, v, w in ((i, j, k), (j, k, i), (k, i, j)):
            if (v, u) in owner:
                s, x = owner[(v, u)]
                options.append((s, t, (w, u, x, v)))           # w-u-x-v: u-v is the diagonal
            owner[(u, v)] = (t, w)
    taken = np.zeros(len(tri), dtype=bool)
    quads = []
    if options:
        corners = points[np.array([q for _, _, q in options])]
        fit = _squareness(corners)
        for n in np.argsort(-np.round(fit, 6), kind="stable"):
            s, t, quad = options[n]
            if fit[n] < 0.35:
                break
            if not (taken[s] or taken[t]):
                taken[s] = taken[t] = True
                quads.append(quad)
    rest = tri[~taken]
    return np.concatenate([np.array(quads, dtype=np.int64).reshape(-1, 4),
                           np.column_stack([rest, rest[:, 2]])])


def _squareness(p) -> np.ndarray:
    """Of quads ``(n, 4, 2)``: 1 for four right angles, 0 and less once one is 0 or 180."""
    worst = np.zeros(len(p))
    for k in range(4):
        u, v = p[:, (k + 1) % 4] - p[:, k], p[:, k - 1] - p[:, k]
        angle = np.arctan2(_cross(u, v), (u * v).sum(1))
        worst = np.maximum(worst, np.abs(angle - np.pi / 2))
    return 1 - worst / (np.pi / 2)


def _quality(points, faces) -> np.ndarray:
    """Per face, 1 at best and 0 when a corner is flat -- quads and triangles alike."""
    tri = faces[:, 2] == faces[:, 3]
    out = _squareness(points[faces])
    p = points[faces[tri][:, :3]]
    sines = [_cross(p[:, (k + 1) % 3] - p[:, k], p[:, k - 1] - p[:, k])
             / np.linalg.norm(p[:, (k + 1) % 3] - p[:, k], axis=1)
             / np.linalg.norm(p[:, k - 1] - p[:, k], axis=1) for k in range(3)]
    out[tri] = np.min(sines, axis=0) / math.sqrt(0.75)
    return out


def _smoothed(points, faces, fixed: int, rounds: int = 8) -> np.ndarray:
    """Interior nodes towards the middle of their neighbours, where that helps the worst
    element around them."""
    points = points.copy()
    around: dict[int, list[int]] = {}
    beside: dict[int, set[int]] = {}
    for f, face in enumerate(faces.tolist()):
        ring_ = list(dict.fromkeys(face))
        for k, n in enumerate(ring_):
            around.setdefault(n, []).append(f)
            beside.setdefault(n, set()).update((ring_[k - 1], ring_[(k + 1) % len(ring_)]))
    quality = _quality(points, faces)
    for _ in range(rounds):
        moved = False
        for n in range(fixed, len(points)):
            if n not in around:
                continue
            rows = around[n]
            if quality[rows].min() > 0.95:
                continue
            old = points[n].copy()
            points[n] = points[sorted(beside[n])].mean(axis=0)
            new = _quality(points, faces[rows])
            if new.min() > quality[rows].min() + 1e-6:
                quality[rows] = new
                moved = True
            else:
                points[n] = old
        if not moved:
            break
    return points
