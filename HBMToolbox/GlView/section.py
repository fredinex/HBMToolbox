"""A cut through the model along a global axis: what the plane meets, and how
it is drawn.

A viewer's cross section. The plane is ``x[axis] = offset``; :func:`cut` (and
:class:`Cutter`, which keeps what does not change from one cut to the next)
works it out from the cells of a :class:`~.model.Model`, with numpy and nothing
else, and :class:`~.section_layer.SectionLayer` draws it:

  * **A solid** the plane passes through leaves a polygon: the points where the
    plane crosses its edges, in order round their centre, as a fan of
    triangles. A cut through a convex cell is convex, so the order round the
    centre is the polygon's order -- and an element distorted enough to break
    that is one the model check has something to say about.
  * **A shell** leaves a segment (two, across a warped quadrilateral).
  * A beam or a bare node leaves a point at most and is not drawn.

Every triangle and segment keeps the cell it came from, and the layer reads
that cell's colour and flags from the scene's own buffers. So a cut face is the
part's colour, a fringe's colour, highlighted with the part, gone with the part
when it is hidden -- none of which costs a new cut. Only the plane moving, or
the nodes (a d3plot's states, a preview), does.

A cut can also be **bound to the mesh** (:meth:`Cutter.lagrange`, a
:class:`LagrangeSection`): placed once in a reference -- the undeformed model --
it keeps each of its points as a share of an element edge, and is put on the
nodes wherever they move. A plane fixed in space (:meth:`Cutter.cut`) is the
Euler cut, the body moving through it.

A node exactly on the plane counts as being on its positive side, so that a
polygon is never given the same corner twice by two of its edges.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .model import CORNERS, HEXAHEDRON, PYRAMID, QUAD, TETRA, TRIANGLE, WEDGE, Model

#: The edges of each shape, as pairs of its own corners -- VTK's numbering, as
#: :data:`.surface._FACES` has it.
_EDGES: dict[int, tuple[tuple[int, int], ...]] = {
    TETRA: ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)),
    PYRAMID: ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)),
    WEDGE: ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)),
    HEXAHEDRON: ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                 (0, 4), (1, 5), (2, 6), (3, 7)),
    TRIANGLE: ((0, 1), (1, 2), (2, 0)),
    QUAD: ((0, 1), (1, 2), (2, 3), (3, 0)),
}
_SOLIDS = (TETRA, PYRAMID, WEDGE, HEXAHEDRON)

#: How far the nodes may move along the axis -- a share of the model's length
#: -- before a :class:`Cutter` measures every cell's extent again.
DRIFT = 0.02
_SHELLS = (TRIANGLE, QUAD)

AXES = "xyz"


@dataclass
class Section:
    """What one plane cuts: triangles and segments in world coordinates, each
    with the cell it came from."""

    axis: int = 0
    offset: float = 0.0
    #: ``(3k, 3)``: the cut faces of the solids, three points a triangle.
    tris: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    tri_cell: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    #: ``(2m, 3)``: the outlines of those faces, two points a segment -- the
    #: element mesh on the cut.
    outline: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    outline_cell: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    #: ``(2s, 3)``: the shells' cuts, two points a segment.
    segments: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    segment_cell: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    #: The cells the plane passes through, solids and shells.
    cells: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))

    @property
    def empty(self) -> bool:
        return self.tris.size == 0 and self.segments.size == 0

    @property
    def nbytes(self) -> int:
        return sum(getattr(self, name).nbytes for name in (
            "tris", "tri_cell", "outline", "outline_cell", "segments",
            "segment_cell", "cells"))

    def compact(self) -> Section:
        """The same cut in half the memory -- float32 points, int32 cells --
        for keeping many of them (:class:`SectionFrames`)."""
        def points(a):
            return np.ascontiguousarray(a, dtype=np.float32)

        def ids(a):
            return np.ascontiguousarray(a, dtype=np.int32)

        return Section(self.axis, self.offset, points(self.tris), ids(self.tri_cell),
                       points(self.outline), ids(self.outline_cell),
                       points(self.segments), ids(self.segment_cell), ids(self.cells))


class Cutter:
    """:func:`cut` for one model, keeping what the next cut can reuse.

    Each shape's cells and their corners are gathered once; each cell's extent
    along an axis once per axis. Moving the plane then costs a comparison per
    cell and the work on the cells it meets -- a thin band of a body model --
    which is what lets a slider drag it.

    **Nodes that move** (a d3plot's states, a drag) are read afresh on every
    cut, and do not cost a new measure of every cell: the extents keep the
    coordinates they were measured from, a cut asks how far any node has moved
    along the axis since (:data:`DRIFT` of the model's length at most), widens
    the extents by that and tests only the cells it then reaches against where
    their nodes are now. More drift than that, and the extents are measured
    again. :meth:`moved` forces that.
    """

    def __init__(self, model: Model, *, like: Cutter | None = None) -> None:
        self.model = model
        #: ``like``: another cutter of the same model, whose gathered cells are
        #: shared (they never change) -- a cutter for another thread.
        self._groups: list[tuple[int, np.ndarray, np.ndarray]] | None = (
            like._shape_groups() if like is not None else None)
        #: Per axis: the coordinates measured from, their length, and each
        #: group's extents.
        self._extent: dict[int, tuple[np.ndarray, float,
                                      list[tuple[np.ndarray, np.ndarray]]]] = {}

    def moved(self) -> None:
        """Measure every extent again at the next cut, whatever the drift."""
        self._extent.clear()

    def _shape_groups(self) -> list[tuple[int, np.ndarray, np.ndarray]]:
        """``(shape, cells, corners)`` per shape the plane can cut: the cell
        indices and their ``(c, n)`` point indices."""
        if self._groups is None:
            model = self.model
            self._groups = []
            for shape in _SOLIDS + _SHELLS:
                cells = np.flatnonzero(model.types == shape)
                if cells.size == 0:
                    continue
                n = CORNERS[shape]
                starts = model.offsets[cells]
                corners = model.conn[starts[:, None] + np.arange(n)]
                self._groups.append((shape, cells, corners))
        return self._groups

    def _extents(self, axis: int, coord: np.ndarray
                 ) -> tuple[float, list[tuple[np.ndarray, np.ndarray]]]:
        """``(drift, extents)``: each group's extents along *axis*, and how far
        any node may have moved out of them since they were measured."""
        known = self._extent.get(axis)
        if known is not None and known[0].shape == coord.shape:
            ref, length, extents = known
            drift = float(np.abs(coord - ref).max()) if coord.size else 0.0
            if drift <= DRIFT * length:
                return drift, extents
        extents = [_corner_extremes(coord, corners)
                   for _shape, _cells, corners in self._shape_groups()]
        length = float(coord.max() - coord.min()) if coord.size else 0.0
        self._extent[axis] = (coord.copy(), length, extents)
        return 0.0, extents

    def cut(self, axis: int, offset: float, points=None) -> Section:
        """What the plane ``x[axis] = offset`` cuts out of the model -- out of
        it standing at *points* (``(n, 3)``, the model's rows) when given."""
        return self._cut(axis, offset, points, carry=False)

    def lagrange(self, axis: int, offset: float, reference=None) -> LagrangeSection:
        """The plane ``x[axis] = offset`` through the model standing at
        *reference* (``(n, 3)``; the model's points when ``None``), bound to
        its mesh: :meth:`LagrangeSection.at` puts the same cut on the nodes
        wherever they have moved to."""
        section = self._cut(axis, offset, reference, carry=True)
        return LagrangeSection.from_carried(section)

    def _cut(self, axis: int, offset: float, points, *, carry: bool) -> Section:
        """:meth:`cut`; with *carry* each point has three more columns, the
        two point rows of the edge it lies on and how far along it (``t``)."""
        if axis not in (0, 1, 2):
            raise ValueError(f"axis {axis!r}: 0, 1 or 2 (x, y, z)")
        offset = float(offset)
        points = self.model.points if points is None else points
        parts: dict[str, list[np.ndarray]] = {
            key: [] for key in ("tris", "tri_cell", "outline", "outline_cell",
                                "segments", "segment_cell", "cells")}
        coord = points[:, axis]
        drift, extents = self._extents(axis, coord)
        for (shape, cells, corners), (low, high) in zip(
                self._shape_groups(), extents, strict=True):
            # Strictly below on one corner, on or above on another.
            hit = np.flatnonzero((low - drift < offset) & (high + drift >= offset))
            if drift > 0.0 and hit.size:
                # Reached through the drift: kept if the nodes now say so too.
                low_now, high_now = _corner_extremes(coord, corners[hit])
                hit = hit[(low_now < offset) & (high_now >= offset)]
            if not hit.size:
                continue
            cut_cells, cut_corners = cells[hit], corners[hit]
            parts["cells"].append(cut_cells)
            crossing = _crossings(points, cut_corners, _EDGES[shape], axis, offset,
                                  carry=carry)
            if shape in _SOLIDS:
                _polygons(crossing, cut_cells, axis, parts)
            else:
                _segments(crossing, cut_cells, parts)

        width = 6 if carry else 3

        def joined(key: str, width: int | None) -> np.ndarray:
            if parts[key]:
                return np.concatenate(parts[key])
            return np.empty((0, width)) if width else np.empty(0, np.int64)

        return Section(axis=axis, offset=offset,
                       tris=joined("tris", width), tri_cell=joined("tri_cell", None),
                       outline=joined("outline", width),
                       outline_cell=joined("outline_cell", None),
                       segments=joined("segments", width),
                       segment_cell=joined("segment_cell", None),
                       cells=joined("cells", None))


def _corner_extremes(coord: np.ndarray, corners: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's lowest and highest corner along one axis: ``coord`` at
    ``corners`` (``(c, n)`` point indices), reduced over the row.

    A corner column at a time rather than ``coord[corners].min(axis=1)``: a
    reduction over a row of three to eight values is numpy's slow case, and
    the gather it needs is a ``(c, n)`` temporary. Measured on THUMS AM50
    (1.9 million cells), 160 ms the one way and 43 ms this -- and it is paid
    every few states of an animation that moves the body past :data:`DRIFT`,
    which is where playing with a cross section stuttered.
    """
    low = coord[corners[:, 0]]
    high = low.copy()
    for column in range(1, corners.shape[1]):
        values = coord[corners[:, column]]
        np.minimum(low, values, out=low)
        np.maximum(high, values, out=high)
    return low, high


def cut(model: Model, axis: int, offset: float) -> Section:
    """What the plane ``x[axis] = offset`` cuts out of *model* (once; a
    :class:`Cutter` for a plane that moves)."""
    return Cutter(model).cut(axis, offset)


def _crossings(points, corners, edges, axis, offset, *, carry=False):
    """``(where, mask)``: for each cell and edge the point the plane crosses it
    at, ``(c, e, 3)``, and whether it does, ``(c, e)``. With *carry*,
    ``where`` is ``(c, e, 6)``: the point, then the edge's two point rows and
    ``t`` along it -- what puts the same point on the nodes moved
    (:class:`LagrangeSection`). Rows travel as float64, exact to 2**53."""
    edges = np.asarray(edges)
    ia = corners[:, edges[:, 0]]                       # (c, e)
    ib = corners[:, edges[:, 1]]
    a = points[ia]                                     # (c, e, 3)
    b = points[ib]
    da = a[..., axis] - offset
    db = b[..., axis] - offset
    mask = (da >= 0) != (db >= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(mask, da / (da - db), 0.0)
    where = a + t[..., None] * (b - a)
    where[..., axis] = offset                          # on the plane, exactly
    if carry:
        where = np.concatenate([where, ia[..., None].astype(np.float64),
                                ib[..., None].astype(np.float64), t[..., None]],
                               axis=-1)
    return where, mask


def _polygons(crossing, cells, axis, parts) -> None:
    """The solids' cut faces: each cell's crossings in order round their
    centre, fanned into triangles, with the polygon's outline."""
    where, mask = crossing
    count = mask.sum(axis=1)
    keep = count >= 3
    where, mask, count, cells = where[keep], mask[keep], count[keep], cells[keep]
    if cells.size == 0:
        return
    xyz = where[..., :3]                               # past it: carried along
    centre = (xyz * mask[..., None]).sum(axis=1) / count[:, None]
    u, v = [k for k in range(3) if k != axis]
    rel = xyz - centre[:, None, :]
    angle = np.where(mask, np.arctan2(rel[..., v], rel[..., u]), np.inf)
    order = np.argsort(angle, axis=1)                  # the crossings first
    ring = np.take_along_axis(where, order[..., None], axis=1)
    rows = np.arange(cells.size)
    for j in range(1, ring.shape[1] - 1):
        has = count > j + 1
        if not has.any():
            break
        r = rows[has]
        tri = np.stack([ring[r, 0], ring[r, j], ring[r, j + 1]], axis=1)
        parts["tris"].append(tri.reshape(-1, ring.shape[2]))
        parts["tri_cell"].append(cells[r])
    for j in range(ring.shape[1]):
        has = count > j
        if not has.any():
            break
        r = rows[has]
        nxt = np.where(j + 1 < count[r], j + 1, 0)
        seg = np.stack([ring[r, j], ring[r, nxt]], axis=1)
        parts["outline"].append(seg.reshape(-1, ring.shape[2]))
        parts["outline_cell"].append(cells[r])


def _segments(crossing, cells, parts) -> None:
    """The shells' cuts: the crossings two by two in the order of the edges --
    one segment, or two across a quadrilateral warped through the plane."""
    where, mask = crossing
    count = mask.sum(axis=1)
    order = np.argsort(~mask, axis=1, kind="stable")   # the crossings first
    ring = np.take_along_axis(where, order[..., None], axis=1)
    for first in (0, 2):
        has = count >= first + 2
        if not has.any():
            continue
        seg = np.stack([ring[has, first], ring[has, first + 1]], axis=1)
        parts["segments"].append(seg.reshape(-1, ring.shape[2]))
        parts["segment_cell"].append(cells[has])


@dataclass
class _Bound:
    """Points on edges of the mesh: each between two point rows, ``t`` along."""

    a: np.ndarray
    b: np.ndarray
    t: np.ndarray

    @classmethod
    def of(cls, carried: np.ndarray) -> _Bound:
        return cls(carried[:, 3].astype(np.int64), carried[:, 4].astype(np.int64),
                   np.ascontiguousarray(carried[:, 5]))

    def at(self, points: np.ndarray) -> np.ndarray:
        if self.t.size == 0:
            return np.empty((0, 3))
        pa = points[self.a]
        return pa + self.t[:, None] * (points[self.b] - pa)


@dataclass
class LagrangeSection:
    """A cut bound to the mesh (:meth:`Cutter.lagrange`): the plane through
    the model where it stood once -- the undeformed model, say -- and from
    then on the same material surface, wherever the nodes move.

    Every point of the cut lies on an element edge at a fixed share ``t`` of
    it, so the cut at other points is the same triangles and segments, each
    corner put back at that share of the same edge: one gather and a
    multiply, no search -- far cheaper than cutting a state afresh (an Euler
    cut, fixed in space). The cut stays whole however far the body moves; it
    is no longer flat once the elements it runs through have deformed.
    """

    axis: int
    offset: float
    tris: _Bound
    tri_cell: np.ndarray
    outline: _Bound
    outline_cell: np.ndarray
    segments: _Bound
    segment_cell: np.ndarray
    cells: np.ndarray

    @classmethod
    def from_carried(cls, section: Section) -> LagrangeSection:
        return cls(section.axis, section.offset, _Bound.of(section.tris),
                   section.tri_cell, _Bound.of(section.outline), section.outline_cell,
                   _Bound.of(section.segments), section.segment_cell, section.cells)

    @property
    def empty(self) -> bool:
        return self.tris.t.size == 0 and self.segments.t.size == 0

    def at(self, points: np.ndarray) -> Section:
        """The cut on the nodes standing at *points* (``(n, 3)``, the model's rows)."""
        return Section(self.axis, self.offset, self.tris.at(points), self.tri_cell,
                       self.outline.at(points), self.outline_cell,
                       self.segments.at(points), self.segment_cell, self.cells)


class SectionFrames:
    """One plane's cuts through every state of an animation, worked out ahead
    on a thread of their own and kept.

    ``frame_of(state)`` answers the model's points at a state, ``(n, 3)`` in
    :attr:`Model.points` order -- called on the thread, so it must not hand
    out a buffer someone else writes. The cuts are kept compact
    (:meth:`Section.compact`) up to ``budget`` bytes; :meth:`get` answers a
    kept one, or ``None`` for one not cut yet -- the caller then cuts it
    itself. :meth:`follow` says which state is on screen, so the thread cuts
    on from just after it.
    """

    #: What a set of kept cuts may take, bytes.
    BUDGET = 512 << 20

    def __init__(self, cutter: Cutter, frame_of: Callable[[int], np.ndarray],
                 n_states: int, axis: int, offset: float, *,
                 budget: int | None = None) -> None:
        self.axis, self.offset = int(axis), float(offset)
        self.n_states = int(n_states)
        self._frame_of = frame_of
        self._cutter = Cutter(cutter.model, like=cutter)   # its own extents
        self._budget = self.BUDGET if budget is None else int(budget)
        self._cuts: list[Section | None] = [None] * self.n_states
        self._nbytes = 0
        self._cursor = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: BaseException | None = None

    def matches(self, axis: int, offset: float) -> bool:
        return self.axis == int(axis) and self.offset == float(offset)

    @property
    def kept(self) -> int:
        return sum(cut is not None for cut in self._cuts)

    @property
    def working(self) -> bool:
        """Whether cuts are still being worked out: the thread is running.
        False once every state is cut, the budget is spent, it failed or was
        stopped -- a state not cut by then never will be."""
        thread = self._thread
        return thread is not None and thread.is_alive() and not self._stop.is_set()

    def get(self, state) -> Section | None:
        if state is None or not 0 <= int(state) < self.n_states:
            return None
        return self._cuts[int(state)]

    def follow(self, state: int) -> None:
        if self.n_states:
            self._cursor = (int(state) + 1) % self.n_states

    def start(self) -> None:
        if self._thread is None and self.n_states:
            self._thread = threading.Thread(target=self._run, name="section-frames",
                                            daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def wait(self, timeout: float | None = None) -> bool:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
            return not thread.is_alive()
        return True

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                state = next((s % self.n_states
                              for s in range(self._cursor, self._cursor + self.n_states)
                              if self._cuts[s % self.n_states] is None), None)
                if state is None:
                    return
                cut = self._cutter.cut(self.axis, self.offset,
                                       self._frame_of(state)).compact()
                if self._nbytes + cut.nbytes > self._budget:
                    return
                self._cuts[state] = cut
                self._nbytes += cut.nbytes
        except BaseException as exc:  # noqa: BLE001 -- kept for the caller to report
            self.error = exc
