"""The visible skin of a cell soup: which triangles are worth drawing.

This is what ``vtkGeometryFilter`` did, and the one piece of real algorithm in
the viewer. A solid mesh is mostly interior -- a brain of 117k hexahedra has
about 700k faces of which perhaps 30k are on the outside -- so drawing the
cells themselves would spend nearly all of the frame on surfaces nobody can
see.

Two rules decide what survives:

  * A face shared by two volume cells is interior and goes. Faces are compared
    as node *sets*: a hexahedron and a wedge meeting along a quadrilateral are
    the same face however either one numbers it.
  * Shells are already surfaces and are always kept -- including a shell lying
    on a solid's face, which is a real modelling idiom (a skin over a volume)
    and not a duplicate to be removed.

Such a shell and the face under it are drawn on the same nodes, so they must
come out as the very same triangles, or the depth test takes one or the other
in patches. Every quadrilateral is therefore split along the diagonal through
its smallest point index, and every triangle lists its points in ascending
order (the renderer is two-sided, so the winding is free): two faces over the
same four nodes give identical triangles at identical depths, and the one drawn
first wins all of them. The shells are drawn first -- within a part, and the
parts with shells before the others -- so it is the skin that is seen.

**The comparison runs per part, never across the model.** Two parts that touch
share their common faces, and dropping those as "interior" would mean blanking
one part exposed nothing behind it but a hole. Per part is also what makes the
work parallel and keeps each sort small.

A beam, a spring or a bare node has no face to be interior to anything, so neither rule
has anything to say about it -- it is carried straight through into
:attr:`Surface.lines` / :attr:`Surface.verts` and drawn as what it is.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .._arrays import sorted_unique
from .model import (
    HEXAHEDRON,
    LINE,
    PYRAMID,
    QUAD,
    SPRING,
    TETRA,
    TRIANGLE,
    VERTEX,
    WEDGE,
    Model,
)

log = logging.getLogger(__name__)

#: The faces of each volume shape, as indices into its own connectivity. VTK's
#: numbering, to match the cell-type vocabulary in :mod:`.model` -- boundary
#: detection only cares about the node *set*, so the winding within a face is
#: free, and the shader turns normals to face the viewer anyway (a deck's shell
#: normals are not consistently oriented either).
_FACES: dict[int, tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]] = {
    # shape: (triangular faces, quadrilateral faces)
    TETRA: (((0, 1, 3), (1, 2, 3), (2, 0, 3), (0, 2, 1)), ()),
    PYRAMID: (((0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)), ((0, 3, 2, 1),)),
    WEDGE: (((0, 1, 2), (3, 5, 4)), ((0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5))),
    HEXAHEDRON: ((), ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
                      (0, 3, 2, 1), (4, 5, 6, 7))),
}


def _quad_tris(quads: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The two triangles of each of ``quads`` ``(n, 4)``, split along the
    diagonal through its smallest point index -- the same pair for any two
    quads over the same four nodes, whichever corner each starts at and
    whichever way it runs (see the module docstring)."""
    a, b, c, d = (quads[:, i] for i in range(4))
    low = quads.min(axis=1)
    across = (a == low) | (c == low)                  # diagonal a-c, else b-d
    first = np.where(across[:, None], np.column_stack([a, b, c]),
                     np.column_stack([a, b, d]))
    second = np.where(across[:, None], np.column_stack([a, c, d]),
                      np.column_stack([b, c, d]))
    return first, second


def _canonical(tris: np.ndarray) -> np.ndarray:
    """``tris`` with each triangle's points in ascending order: the same
    triangle, rasterised the same way, whichever cell it came from."""
    return np.sort(tris, axis=1).astype(np.int32, copy=False)


@dataclass
class Surface:
    """Draw-ready triangles, and the way back from a triangle to the deck.

    ``tri_cell`` is the whole of the mapping back: a picked triangle names a
    cell, and the cell arrays on :class:`~.model.Model` name its element id,
    its part and its family. Nothing else needs to be carried per triangle,
    which is why the vertex format stays at "position plus cell index".

    Each part's triangles are kept separately as well as concatenated, so that
    hiding elements can re-extract the parts it touched and leave the rest
    alone -- see :meth:`rebuild`.
    """

    tris: np.ndarray = field(
        default_factory=lambda: np.empty((0, 3), np.int32))
    tri_cell: np.ndarray = field(
        default_factory=lambda: np.empty(0, np.int32))
    #: ``{pid: (first triangle, last + 1)}``. Triangles are laid out part by
    #: part, so a part is a contiguous run -- which is what lets a rubber-band
    #: selection reject a whole part by its bounding box before it looks at a
    #: single node (the prefilter that decides whether a drag over one arm
    #: costs the arm or the model).
    part_range: dict[int, tuple[int, int]] = field(default_factory=dict)

    #: The element edges of the drawn faces, as pairs of point indices. The
    #: mesh the deck has, not the triangulation made of it -- see
    #: :func:`_edges`.
    edges: np.ndarray = field(
        default_factory=lambda: np.empty((0, 2), np.int32))
    #: The cell each edge belongs to, as :attr:`tri_cell` is for triangles --
    #: so that a pass over the lines can ask what a pass over the faces asks:
    #: is this cell hidden, is it ghosted, is it picked out. An edge between
    #: two cells is kept once and owned by the first of them, which is enough
    #: for every question of that shape.
    edge_cell: np.ndarray = field(
        default_factory=lambda: np.empty(0, np.int32))

    #: Beam and discrete elements, as pairs of point indices -- passed
    #: through untouched rather than extracted: a line has no faces to be
    #: interior to, so there is nothing here for :func:`_boundary` to do.
    lines: np.ndarray = field(
        default_factory=lambda: np.empty((0, 2), np.int32))
    #: The cell each line belongs to, one entry per row of :attr:`lines`.
    line_cell: np.ndarray = field(
        default_factory=lambda: np.empty(0, np.int32))

    #: Bare-node cells -- a point cloud rather than a mesh -- as point
    #: indices, one per drawn vertex. What a d3plot with no drawable mesh at
    #: all is shown as: every node its own cell (see :data:`.model.NODE`).
    verts: np.ndarray = field(
        default_factory=lambda: np.empty(0, np.int32))
    #: The cell each vertex belongs to, one entry per row of :attr:`verts`.
    vert_cell: np.ndarray = field(
        default_factory=lambda: np.empty(0, np.int32))

    #: ``{pid: (tris, tri_cell, edges, edge_cell, lines, line_cell, verts,
    #: vert_cell)}``, before concatenation.
    parts: dict[int, tuple[np.ndarray, ...]] = field(default_factory=dict)
    #: ``{pid: cell indices}``, so a rebuild need not search for them again.
    part_cells: dict[int, np.ndarray] = field(default_factory=dict)
    #: The parts with shells, laid out before the others: a skin drawn first
    #: wins the depth of the solid face it lies on (see the module docstring).
    shelled: set[int] = field(default_factory=set)
    #: How many of :attr:`tris` -- the leading ones -- are those parts'. A
    #: translucent pass draws them *last*, so a skin blends over the face it
    #: lies on rather than under it.
    shelled_tris: int = 0
    #: ``{pid: surface}`` of each part with nothing blanked, kept from the
    #: first time it was worked out. Showing a part's elements again is the
    #: common way back to it, and extracting a body's worth of parts again
    #: costs what the load did; this costs the arrays it already had.
    whole: dict[int, tuple[np.ndarray, ...]] = field(default_factory=dict)

    @property
    def n_tris(self) -> int:
        return int(self.tris.shape[0])

    @property
    def n_lines(self) -> int:
        return int(self.lines.shape[0])

    @property
    def n_verts(self) -> int:
        return int(self.verts.shape[0])

    def points_used(self) -> np.ndarray:
        """The point indices the surface stands on, sorted and unique.

        The candidates for node picking: a node buried inside a solid is not
        on any drawn triangle and must not be pickable, or a click on the skin
        answers with a node somewhere behind it. A beam's or a bare node's own
        points count too -- drawn is drawn, whatever shape it is drawn as.
        """
        blocks = [a.ravel() for a in (self.tris, self.lines, self.verts) if a.size]
        return sorted_unique(np.concatenate(blocks)) if blocks else np.empty(0, np.int32)

    @property
    def n_edges(self) -> int:
        return int(self.edges.shape[0])

    def assemble(self) -> None:
        """Concatenate the per-part triangles and refresh :attr:`part_range`."""
        tris, owners, edges, edge_owners, at = [], [], [], [], 0
        lines, line_owners, verts, vert_owners = [], [], [], []
        self.part_range = {}
        self.shelled_tris = 0
        ordered = sorted(self.parts.items(), key=lambda item: item[0] not in self.shelled)
        for pid, (part_tris, part_owner, part_edges, part_edge_owner,
                  part_lines, part_line_owner, part_verts, part_vert_owner) in ordered:
            if part_edges.shape[0]:
                edges.append(part_edges)
                edge_owners.append(part_edge_owner)
            if part_lines.shape[0]:
                lines.append(part_lines)
                line_owners.append(part_line_owner)
            if part_verts.shape[0]:
                verts.append(part_verts)
                vert_owners.append(part_vert_owner)
            if part_tris.shape[0] == 0:
                continue
            tris.append(part_tris)
            owners.append(part_owner)
            self.part_range[int(pid)] = (at, at + part_tris.shape[0])
            at += part_tris.shape[0]
            if pid in self.shelled:
                self.shelled_tris = at
        self.tris = (np.concatenate(tris) if tris
                     else np.empty((0, 3), np.int32))
        self.tri_cell = (np.concatenate(owners) if owners
                         else np.empty(0, np.int32))
        # Not de-duplicated across parts: two parts that touch each draw the
        # edge between them, which is right -- hide one and the other's
        # outline has to stay.
        self.edges = (np.concatenate(edges) if edges
                      else np.empty((0, 2), np.int32))
        self.edge_cell = (np.concatenate(edge_owners) if edge_owners
                          else np.empty(0, np.int32))
        self.lines = (np.concatenate(lines) if lines
                     else np.empty((0, 2), np.int32))
        self.line_cell = (np.concatenate(line_owners) if line_owners
                          else np.empty(0, np.int32))
        self.verts = (np.concatenate(verts) if verts
                      else np.empty(0, np.int32))
        self.vert_cell = (np.concatenate(vert_owners) if vert_owners
                          else np.empty(0, np.int32))

    def rebuild(self, model: Model, visible: np.ndarray, pids) -> None:
        """Re-extract *pids* with the hidden cells treated as absent.

        This is what makes blanking honest. The faces between two cells of one
        part are interior and are not drawn -- but the moment one of the two
        is hidden, the other's face is on the outside and has to appear, or a
        part with elements taken out of it is a hollow shell that one can see
        straight through. Here the volume is never thrown away either, and the surface
        is simply worked out again for the part that changed.

        Only the parts named are redone, and the rest are memcpy'd back into
        place: a click hides one part's worth, and a rubber band over a
        shoulder should not cost the whole body.
        """
        for pid in pids:
            pid = int(pid)
            cells = self.part_cells.get(pid)
            if cells is None:
                continue
            shown = visible[cells]
            if shown.all():
                if pid not in self.whole:
                    self.whole[pid] = _part_surface(model, cells)
                self.parts[pid] = self.whole[pid]
            else:
                self.parts[pid] = _part_surface(model, cells[shown])
        self.assemble()

    def forget(self, pids) -> None:
        """Drop the kept whole surface of *pids* -- their cells were edited."""
        for pid in pids:
            self.whole.pop(int(pid), None)


def _boundary(faces: np.ndarray, owner: np.ndarray):
    """The rows of *faces* that occur exactly once, with their owning cells.

    Sorted within each row first, so the same face written by two cells in two
    orders compares equal, then lexicographically over the whole block. A run
    of length one is a boundary face; anything occurring twice or more is
    interior and goes -- three or more only happens in a broken mesh, and
    dropping those too is the right answer for a picture.

    ``np.lexsort`` rather than ``np.unique(axis=0)``: unique's structured-array
    path allocates several times the block, and a whole-body model makes
    twelve million faces.
    """
    if faces.shape[0] == 0:
        return faces, owner
    key = np.sort(faces, axis=1)
    # lexsort takes its *last* key as primary, so the columns go in reversed.
    order = np.lexsort(key.T[::-1])
    ordered = key[order]
    eq = (ordered[1:] == ordered[:-1]).all(axis=1)
    alone = np.empty(ordered.shape[0], bool)
    alone[0] = True
    alone[1:] = ~eq
    alone[:-1] &= ~eq
    # `faces[order[alone]]`, not `faces[order][alone]`: the second spelling
    # builds a permuted copy of the whole block and only then throws most of
    # it away, and the block is the largest array this module ever holds --
    # a whole-body model makes twelve million faces, which is a hundred
    # megabytes of transient on top of a peak that is already the load's.
    kept = order[alone]
    return faces[kept], owner[kept]


def _cell_block(model: Model, cells: np.ndarray) -> np.ndarray:
    """``(n, corners)`` connectivity of *cells*, which must share one shape.

    Every cell of one shape has the same width, so the ragged ``offsets`` /
    ``conn`` pair flattens into a rectangle with one fancy-index -- no Python
    loop over cells anywhere in this module. Callers pass a non-empty block.
    """
    width = int(model.offsets[cells[0] + 1] - model.offsets[cells[0]])
    starts = model.offsets[cells]
    idx = starts[:, None] + np.arange(width, dtype=np.int64)[None, :]
    return model.conn[idx]


def _faces_of(model: Model, cells: np.ndarray, shape: int, corners: int):
    """``(faces, owning cells)`` of one shape's faces with *corners* corners."""
    tri_faces, quad_faces = _FACES[shape]
    table = tri_faces if corners == 3 else quad_faces
    if not table or cells.size == 0:
        return (np.empty((0, corners), np.int32), np.empty(0, np.int32))
    block = _cell_block(model, cells)
    picks = np.asarray(table, np.int64)                 # (f, corners)
    faces = block[:, picks.ravel()].reshape(-1, corners)
    owner = np.repeat(cells, len(table))
    # `copy=False` on the faces: `model.conn` is already int32, so the cast is
    # a no-op that would otherwise copy the whole face block. The owners are
    # cell indices and genuinely int64, so that one narrows.
    return faces.astype(np.int32, copy=False), owner.astype(np.int32)


def _part_surface(model: Model, cells: np.ndarray):
    """``(tris, tri_cell, edges, edge_cell, lines, line_cell, verts,
    vert_cell)`` for the cells of one part."""
    types = model.types[cells]
    tris: list[np.ndarray] = []
    owners: list[np.ndarray] = []
    faces_drawn: list[np.ndarray] = []      # whole faces, for the element edges
    faces_owner: list[np.ndarray] = []      # and whose faces they are

    # Beams and bare nodes pass straight through: neither has a face to be
    # interior to another cell's, so there is no boundary test to run and no
    # element edge to derive -- the cell *is* the line, or the point.
    # A spring (a discrete element) is a line here too: the coils are drawn
    # on the card, between the same two points (see `.scene`).
    line_cells = cells[(types == LINE) | (types == SPRING)]
    lines = (_cell_block(model, line_cells).astype(np.int32)
            if line_cells.size else np.empty((0, 2), np.int32))
    line_owner = line_cells.astype(np.int32)

    vert_cells = cells[types == VERTEX]
    verts = (_cell_block(model, vert_cells)[:, 0].astype(np.int32)
            if vert_cells.size else np.empty(0, np.int32))
    vert_owner = vert_cells.astype(np.int32)

    # Shells first: they are the surface, and they take no part in the
    # interior test -- a skin shell lying on a solid's face must survive, and
    # so must the solid face under it.
    for shape in (TRIANGLE, QUAD):
        block_cells = cells[types == shape]
        if block_cells.size == 0:
            continue
        block = _cell_block(model, block_cells)
        faces_drawn.append(block.astype(np.int32))
        faces_owner.append(block_cells.astype(np.int32))
        if shape == TRIANGLE:
            tris.append(block.astype(np.int32))
            owners.append(block_cells.astype(np.int32))
        else:
            tris.extend(_quad_tris(block))
            owners.append(block_cells.astype(np.int32))
            owners.append(block_cells.astype(np.int32))

    # Volume cells: collect every face of the same corner count into one block
    # so faces of different shapes -- a wedge's quad against a hexahedron's --
    # are compared against each other, then keep what occurs once.
    for corners in (3, 4):
        blocks, block_owners = [], []
        for shape in (TETRA, PYRAMID, WEDGE, HEXAHEDRON):
            block_cells = cells[types == shape]
            if block_cells.size == 0:
                continue
            faces, owner = _faces_of(model, block_cells, shape, corners)
            if faces.shape[0]:
                blocks.append(faces)
                block_owners.append(owner)
        if not blocks:
            continue
        faces, owner = _boundary(np.concatenate(blocks),
                                 np.concatenate(block_owners))
        faces_drawn.append(faces)
        faces_owner.append(owner)
        if corners == 3:
            tris.append(faces)
            owners.append(owner)
        else:
            tris.extend(_quad_tris(faces))
            owners.append(owner)
            owners.append(owner)
            # The diagonal introduced here is not an element edge, which
            # is why the edges below are taken from `faces_drawn` -- the
            # faces as the deck has them -- and not from these triangles.

    # `_edges` is safe on an empty `faces_drawn` (a part with no shells or
    # solids among *cells* -- all of it beams, say) and answers empty arrays,
    # which is what a line or a point has anyway: no element edge of its own.
    edges, edge_cell = _edges(faces_drawn, faces_owner)
    if tris:
        tris_out, owners_out = _canonical(np.concatenate(tris)), np.concatenate(owners)
    else:
        tris_out, owners_out = np.empty((0, 3), np.int32), np.empty(0, np.int32)
    return (tris_out, owners_out, edges, edge_cell,
            lines, line_owner, verts, vert_owner)


def outline(model: Model, cells) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(tris, segments, verts)`` -- the hull of *cells*, as point indices.

    What a set of cells looks like from outside: their boundary faces as
    triangles ``(k, 3)``, their element edges and beams/springs as segments
    ``(m, 2)``, and their bare points ``(n,)``. A single solid buried in a part
    gives all of its faces, a whole part only its skin -- the faces two of the
    cells share are inside. For a mark drawn over the model rather than into
    it (a found element seen through the parts in front of it).
    """
    cells = np.asarray(cells, np.int64).ravel()
    if cells.size == 0:
        return (np.empty((0, 3), np.int32), np.empty((0, 2), np.int32),
                np.empty(0, np.int32))
    tris, _owner, edges, _edge_cell, lines, _line_cell, verts, _vc = \
        _part_surface(model, cells)
    return tris, np.concatenate([edges, lines]).astype(np.int32), verts


def solid_faces(model: Model, tris, tri_cell) -> list[tuple[int, np.ndarray]]:
    """``[(cell, corners)]`` -- the faces of volume cells the triangles lie on.

    *tris* ``(k, 3)`` are point indices of drawn triangles and *tri_cell*
    their cells (a :class:`Surface`'s ``tris`` / ``tri_cell``, or rows of
    them). Each triangle of a solid is matched to the face of its cell that
    holds its three points, so a quadrilateral face comes back once, as its
    four corners, however many of its triangles were given; a shell's or a
    beam's triangle names no face and is left out. Distinct faces, in the
    order their first triangle came.

    The corners run so that the face's normal points out of its cell (away
    from the cell's middle), whatever way the deck numbered the element: a
    shell put on the face looks outward. A degenerate face (a hexahedron
    collapsed to a wedge repeats a node) keeps its distinct corners, and one
    left with fewer than three is no face.
    """
    tris = np.asarray(tris, np.int64).reshape(-1, 3)
    tri_cell = np.asarray(tri_cell, np.int64).ravel()
    found_cell, found_first, found_corners = [], [], []
    types = model.types[tri_cell] if tri_cell.size else np.empty(0, np.int64)
    for shape in (TETRA, PYRAMID, WEDGE, HEXAHEDRON):
        chosen = np.flatnonzero(types == shape)
        if not chosen.size:
            continue
        cells = tri_cell[chosen]
        block = _cell_block(model, cells).astype(np.int64)
        tri_faces, quad_faces = _FACES[shape]
        table = (*tri_faces, *quad_faces)
        found = np.full(len(chosen), -1, np.int64)
        for f, face in enumerate(table):
            corners = block[:, list(face)]
            holds = np.ones(len(chosen), bool)
            for k in range(3):
                holds &= (corners == tris[chosen, k][:, None]).any(axis=1)
            found[(found < 0) & holds] = f
        hit = found >= 0
        if not hit.any():
            continue
        # One face per (cell, face): the first triangle on it stands for it.
        key = cells[hit] * len(table) + found[hit]
        _keys, first = np.unique(key, return_index=True)
        rows = np.sort(np.flatnonzero(hit)[first])       # sorted: searched below
        middle = model.points[block[rows]].mean(axis=1)    # the cell's middle
        for f in sorted_unique(found[rows]).tolist():
            at = rows[found[rows] == f]
            corners = block[at][:, list(table[f])]
            mid = middle[np.searchsorted(rows, at)]
            _add_faces(model, cells[at], chosen[at], corners, mid,
                       found_cell, found_first, found_corners)
    if not found_cell:
        return []
    cell = np.concatenate(found_cell)
    first = np.concatenate(found_first)
    corners = [c for block in found_corners for c in block]
    return [(int(cell[i]), corners[i]) for i in np.argsort(first, kind="stable").tolist()]


def _add_faces(model: Model, cells, firsts, corners, middle, out_cell, out_first,
               out_corners) -> None:
    """Faces of one kind ``(k, c)`` into the lists :func:`solid_faces` gathers:
    turned to point out of their cells (away from ``middle``), a degenerate
    face reduced to its distinct corners (fewer than three: none)."""
    distinct = np.ones(len(corners), bool)
    c = corners.shape[1]
    for i in range(c):
        for j in range(i + 1, c):
            distinct &= corners[:, i] != corners[:, j]
    plain = np.flatnonzero(distinct)
    if plain.size:
        faces = corners[plain]
        p = model.points[faces]
        nxt = np.roll(p, -1, axis=1)
        normal = np.stack([((p[..., 1] - nxt[..., 1]) * (p[..., 2] + nxt[..., 2])).sum(1),
                           ((p[..., 2] - nxt[..., 2]) * (p[..., 0] + nxt[..., 0])).sum(1),
                           ((p[..., 0] - nxt[..., 0]) * (p[..., 1] + nxt[..., 1])).sum(1)],
                          axis=1)
        inward = np.einsum("ij,ij->i", normal, p.mean(axis=1) - middle[plain]) < 0.0
        faces = np.where(inward[:, None], faces[:, ::-1], faces)
        out_cell.append(cells[plain])
        out_first.append(firsts[plain])
        out_corners.append(list(faces))
    for i in np.flatnonzero(~distinct).tolist():           # rare: a collapsed element
        kept = []
        for point in corners[i].tolist():
            if point not in kept:
                kept.append(point)
        if len(kept) < 3:
            continue
        face = np.asarray(kept, np.int64)
        if _face_normal(model.points[face]) @ (model.points[face].mean(axis=0)
                                               - middle[i]) < 0.0:
            face = face[::-1].copy()
        out_cell.append(cells[i:i + 1])
        out_first.append(firsts[i:i + 1])
        out_corners.append([face])


def _face_normal(points: np.ndarray) -> np.ndarray:
    """Newell's normal of a polygon -- the right way round for a warped
    quadrilateral too, where one triangle's cross product may not be."""
    shifted = np.roll(points, -1, axis=0)
    return np.array([
        ((points[:, 1] - shifted[:, 1]) * (points[:, 2] + shifted[:, 2])).sum(),
        ((points[:, 2] - shifted[:, 2]) * (points[:, 0] + shifted[:, 0])).sum(),
        ((points[:, 0] - shifted[:, 0]) * (points[:, 1] + shifted[:, 1])).sum(),
    ])


def face_normals(model: Model, tris, tri_cell, points=None):
    """``(oriented, centres, normals, sizes)`` -- which way drawn faces look.

    *tris* ``(k, 3)`` / *tri_cell* ``(k,)`` are drawn triangles and their cells
    (rows of a :class:`Surface`, whose triangles list their points in ascending
    order and so say nothing of a side). *points* are the coordinates to use,
    :attr:`Model.points` when not given.

    A shell's triangle is turned to the shell's own normal -- the right-hand
    rule over its nodes in the deck's order (Newell's, so a warped quad too);
    a solid's to point out of its cell, away from the cell's middle -- the
    face's outward normal, whatever way the element is numbered. Triangles of
    beams and anything else are left out.

    - *oriented* ``(k', 3)``: the kept triangles, each wound so that its
      right-hand normal is the face's (its front is the positive side);
    - *centres* / *normals* ``(n, 3)``: one per element face -- a shell, or one
      face of a solid, however many triangles it was drawn as -- the
      area-weighted middle and the unit normal;
    - *sizes* ``(n,)``: the square root of each face's area, a length to scale
      an arrow by.
    """
    pts = model.points if points is None else np.asarray(points, np.float64)
    tris = np.asarray(tris, np.int64).reshape(-1, 3)
    tri_cell = np.asarray(tri_cell, np.int64).ravel()
    empty = (np.empty((0, 3), np.int64), np.empty((0, 3)), np.empty((0, 3)), np.empty(0))
    if not len(tris):
        return empty
    types = model.types[tri_cell]
    keep = np.zeros(len(tris), bool)
    flip = np.zeros(len(tris), bool)
    key = np.zeros(len(tris), np.int64)
    p = pts[tris]
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    for shape in (TRIANGLE, QUAD):
        chosen = np.flatnonzero(types == shape)
        if not chosen.size:
            continue
        block = _cell_block(model, tri_cell[chosen])
        q = pts[block]
        nxt = np.roll(q, -1, axis=1)
        own = np.stack([((q[..., 1] - nxt[..., 1]) * (q[..., 2] + nxt[..., 2])).sum(1),
                        ((q[..., 2] - nxt[..., 2]) * (q[..., 0] + nxt[..., 0])).sum(1),
                        ((q[..., 0] - nxt[..., 0]) * (q[..., 1] + nxt[..., 1])).sum(1)],
                       axis=1)
        flip[chosen] = np.einsum("ij,ij->i", cross[chosen], own) < 0.0
        keep[chosen] = True
        key[chosen] = tri_cell[chosen] * 8 + 7
    for shape in (TETRA, PYRAMID, WEDGE, HEXAHEDRON):
        chosen = np.flatnonzero(types == shape)
        if not chosen.size:
            continue
        block = _cell_block(model, tri_cell[chosen]).astype(np.int64)
        tri_faces, quad_faces = _FACES[shape]
        found = np.full(len(chosen), -1, np.int64)
        for f, face in enumerate((*tri_faces, *quad_faces)):
            corners = block[:, list(face)]
            holds = np.ones(len(chosen), bool)
            for k in range(3):
                holds &= (corners == tris[chosen, k][:, None]).any(axis=1)
            found[(found < 0) & holds] = f
        middle = pts[block].mean(axis=1)
        out = p[chosen].mean(axis=1) - middle
        flip[chosen] = np.einsum("ij,ij->i", cross[chosen], out) < 0.0
        keep[chosen] = True
        key[chosen] = tri_cell[chosen] * 8 + np.where(found >= 0, found, 6)
    rows = np.flatnonzero(keep)
    if not rows.size:
        return empty
    oriented = np.where(flip[rows, None], tris[rows][:, ::-1], tris[rows])
    cross = np.where(flip[rows, None], -cross[rows], cross[rows])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    centroid = p[rows].mean(axis=1)
    order = np.argsort(key[rows], kind="stable")
    k = key[rows][order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    normal = np.add.reduceat(cross[order], starts, axis=0)
    weight = np.add.reduceat(area[order], starts)
    centre = np.add.reduceat(centroid[order] * area[order, None], starts, axis=0)
    centre /= np.where(weight > 0.0, weight, 1.0)[:, None]
    length = np.linalg.norm(normal, axis=1)
    good = length > 0.0
    normal = normal[good] / length[good, None]
    return oriented, centre[good], normal, np.sqrt(weight[good])


def element_mesh(model: Model, cells) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(tris, segments, nodes)`` -- every face, edge and node of *cells*.

    Unlike :func:`outline` nothing is taken away where two of the cells meet:
    a face two solids share is drawn (once per solid), every element edge is
    there, inside the set or not, and *nodes* are all the distinct points the
    cells are built on. For a few selected elements drawn see-through over the
    model, so each one's whole mesh shows. Faces as triangles ``(k, 3)`` (a
    quadrilateral split in two, its diagonal no segment), element edges and
    beams/springs as segments ``(m, 2)``, all as point indices.
    """
    cells = np.asarray(cells, np.int64).ravel()
    empty = (np.empty((0, 3), np.int32), np.empty((0, 2), np.int32),
             np.empty(0, np.int32))
    if cells.size == 0:
        return empty
    types = model.types[cells]
    tris: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    for shape in (TRIANGLE, QUAD):
        chosen = cells[types == shape]
        if chosen.size:
            block = _cell_block(model, chosen).astype(np.int32)
            faces.append(block)
            tris.extend([block] if shape == TRIANGLE else _quad_tris(block))
    for shape in (TETRA, PYRAMID, WEDGE, HEXAHEDRON):
        chosen = cells[types == shape]
        for corners in (3, 4):
            block, _owner = _faces_of(model, chosen, shape, corners)
            if block.shape[0]:
                faces.append(block)
                tris.extend([block] if corners == 3 else _quad_tris(block))
    edges, _owner = _edges(faces, [np.zeros(len(f), np.int32) for f in faces])
    line_cells = cells[(types == LINE) | (types == SPRING)]
    if line_cells.size:
        edges = np.concatenate([edges, _cell_block(model, line_cells).astype(np.int32)])
    starts, stops = model.offsets[cells], model.offsets[cells + 1]
    nodes = sorted_unique(np.concatenate([model.conn[a:b] for a, b in zip(
        starts.tolist(), stops.tolist(), strict=True)])).astype(np.int32)
    tris_out = (np.concatenate(tris).astype(np.int32) if tris else empty[0])
    return tris_out, edges.astype(np.int32), nodes


def _carried(old_model: Model, old_surface: Surface, model: Model, pid: int, cells):
    """Part ``pid``'s whole surface from the old model's, its cells renumbered
    to ``cells`` -- or ``None`` when the part is not what it was there: other
    elements, kinds or corners (both models over the same points)."""
    old = old_surface.whole.get(pid) if old_surface is not None else None
    old_cells = old_surface.part_cells.get(pid) if old_surface is not None else None
    if old is None or old_cells is None or len(old_cells) != len(cells):
        return None
    if not (np.array_equal(old_model.cell_eid[old_cells], model.cell_eid[cells])
            and np.array_equal(old_model.types[old_cells], model.types[cells])):
        return None
    old_width = old_model.offsets[old_cells + 1] - old_model.offsets[old_cells]
    width = model.offsets[cells + 1] - model.offsets[cells]
    if not np.array_equal(old_width, width):
        return None
    if not np.array_equal(_gather(old_model, old_cells, old_width),
                          _gather(model, cells, width)):
        return None
    # ``old_cells`` ascend (a stable sort of cell indices): an owner's place in
    # them is its place in ``cells``.
    def renumber(owner):
        return cells[np.searchsorted(old_cells, owner)].astype(owner.dtype, copy=False)

    tris, tri_cell, edges, edge_cell, lines, line_cell, verts, vert_cell = old
    return (tris, renumber(tri_cell), edges, renumber(edge_cell),
            lines, renumber(line_cell), verts, renumber(vert_cell))


def _gather(model: Model, cells, width) -> np.ndarray:
    """The connectivity of ``cells`` (``width`` corners each) in one run."""
    if len(cells) and int(cells[-1]) - int(cells[0]) == len(cells) - 1:
        # One run of cells (a part read from a block of its own): one slice.
        return model.conn[model.offsets[cells[0]]:model.offsets[cells[-1] + 1]]
    starts = np.repeat(model.offsets[cells], width)
    within = np.arange(int(width.sum())) - np.repeat(np.cumsum(width) - width, width)
    return model.conn[starts + within]


def _edges(faces: list[np.ndarray], owners: list[np.ndarray]):
    """``(edges, edge_cell)`` -- the distinct element edges of the drawn faces.

    Every face contributes the ring of its own corners -- three for a
    triangle, four for a quadrilateral -- so what is drawn is the mesh the
    deck has, not the triangulation this module made of it. The diagonal that
    splits a quadrilateral into two triangles is nowhere in the model and
    drawing it would show a mesh of twice as many elements as there are.

    Shared edges are collapsed, so two neighbouring elements draw the line
    between them once rather than twice. The survivor keeps the cell of
    whichever face came first, which is enough for every question a pass over
    the lines asks -- hidden, ghosted, picked out are all properties the two
    neighbours share whenever the edge between them is drawn at all.
    """
    pairs, pair_owner = [], []
    for block, owner in zip(faces, owners, strict=True):
        if block.shape[0] == 0:
            continue
        corners = block.shape[1]
        for corner in range(corners):
            pairs.append(np.column_stack([block[:, corner],
                                          block[:, (corner + 1) % corners]]))
            pair_owner.append(owner)
    if not pairs:
        return np.empty((0, 2), np.int32), np.empty(0, np.int32)
    # Sorted within the pair, so an edge written a-b by one element and b-a by
    # its neighbour is one edge and not two.
    both = np.sort(np.concatenate(pairs), axis=1)
    owner = np.concatenate(pair_owner)
    order = np.lexsort((both[:, 1], both[:, 0]))
    both, owner = both[order], owner[order]
    keep = np.empty(both.shape[0], bool)
    keep[0] = True
    keep[1:] = (both[1:] != both[:-1]).any(axis=1)
    return (np.ascontiguousarray(both[keep], np.int32),
            np.ascontiguousarray(owner[keep], np.int32))


#: How many parts it takes before :func:`extract` works them out on threads.
_THREADED_FROM = 32


def extract(model: Model, visible: np.ndarray | None = None, *,
            reuse: tuple | None = None) -> Surface:
    """The drawable surface of *model*, part by part.

    *visible* is an optional per-cell mask; cells it excludes are treated as
    if the deck did not have them, which is what turns blanking into a
    surface that is still closed (:meth:`Surface.rebuild`).

    *reuse* is ``(old model, its surface)`` for a model built again after an
    edit (shells added to one part, say): a part whose elements, kinds and
    corners are what they were takes its old whole surface, its cells
    renumbered, instead of being worked out again -- over a body most of the
    work. Only with the points as they were (the same node ids, in order);
    otherwise, and for every part that changed, the surface is extracted.
    """
    out = Surface()
    if model.n_cells == 0:
        return out

    # Cells sorted by part, so each part is a contiguous run and the loop
    # below is a slice rather than a mask over the whole model per part.
    order = np.argsort(model.cell_pid, kind="stable")
    pids = model.cell_pid[order]
    starts = np.searchsorted(pids, model.part_ids, side="left")
    stops = np.searchsorted(pids, model.part_ids, side="right")

    old_model, old_surface = reuse if reuse is not None else (None, None)
    if old_model is not None and not np.array_equal(old_model.node_ids, model.node_ids):
        old_model = None                     # other points: nothing carries over
    runs = []
    for pid, start, stop in zip(model.part_ids, starts, stops, strict=True):
        cells = order[start:stop].astype(np.int64)
        out.part_cells[int(pid)] = cells
        if np.isin(model.types[cells], (TRIANGLE, QUAD)).any():
            out.shelled.add(int(pid))
        whole = visible is None or visible[cells].all()
        if whole and old_model is not None:
            kept = _carried(old_model, old_surface, model, int(pid), cells)
            if kept is not None:
                out.parts[int(pid)] = out.whole[int(pid)] = kept
                continue
        runs.append((int(pid), whole, cells if whole else cells[visible[cells]]))

    # Parts are independent, and the work is sorting in numpy, which lets go
    # of the GIL: a few threads take a body's 1159 parts from 1.7 s to 0.5 s.
    # More than that is memory bandwidth, not cores -- and for a criterion
    # page's four parts, or a node cloud's one, starting threads costs more
    # than it saves.
    def work(run):
        return _part_surface(model, run[2])

    if len(runs) >= _THREADED_FROM:
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
            made = list(pool.map(work, runs))
    else:
        made = [work(run) for run in runs]
    for (pid, whole, _cells), part in zip(runs, made, strict=True):
        out.parts[pid] = part
        if whole:
            out.whole[pid] = part
    if reuse is not None:
        # In the model's order of parts, carried or not: the same layout a
        # fresh extraction makes.
        out.parts = {int(pid): out.parts[int(pid)] for pid in model.part_ids
                     if int(pid) in out.parts}

    out.assemble()
    log.info("%s: %d triangles from %d cells", model.name, out.n_tris, model.n_cells)
    return out
