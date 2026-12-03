"""A parsed deck turned into the flat numpy arrays a renderer can upload.

No VTK, no toolkit: this module knows :mod:`HBMToolbox.DynaParser` and numpy,
and it hands back a :class:`Model` of plain arrays. Everything downstream --
surface extraction, the GL buffers, picking -- reads those arrays and never the
deck again, which is what lets the parse run in a worker thread while the
window stays live.

The vocabulary of cell shapes is VTK's numbering (``1`` vertex, ``3`` line,
``5`` triangle, ``9`` quad, ``10`` tetrahedron, ...). Not because VTK is used
-- it is not, anywhere in this repository -- but because those numbers are
stable and documented, and they let the surface extraction be checked against
``vtkGeometryFilter`` without a translation table while VTK was still here.
"""

from __future__ import annotations

import colorsys
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .._arrays import sorted_unique

log = logging.getLogger(__name__)

# Cell shapes, in VTK's numbering (see the module docstring for why).
VERTEX = 1
LINE = 3
#: A two-node cell drawn as a spring rather than a straight line -- a
#: ``*ELEMENT_DISCRETE``, so that it is never taken for a beam. VTK's number
#: for a poly-line, which is what the spring is drawn as; its corners are
#: still just the element's two nodes, and the coils are made on the card
#: (see :mod:`.scene`).
SPRING = 4
TRIANGLE = 5
QUAD = 9
TETRA = 10
HEXAHEDRON = 12
WEDGE = 13
PYRAMID = 14

#: Corner count per shape, for the extraction to size its face tables by.
#: VERTEX and LINE have none of their own -- they carry no face -- but a
#: uniform table is what lets :class:`Builder` and :class:`_Cells` reshape any
#: block the same way, so they are sized here like everything else.
CORNERS = {VERTEX: 1, LINE: 2, SPRING: 2, TRIANGLE: 3, QUAD: 4, TETRA: 4, PYRAMID: 5,
          WEDGE: 6, HEXAHEDRON: 8}

# Element families. An element's identity in LS-DYNA is (family, id) -- ids may
# repeat across families -- so a picked cell reports both.
SHELL = 0
SOLID = 1
TSHELL = 2
BEAM = 3
#: Not a deck family -- a cell of a model built for a point cloud rather than
#: parsed from a deck (a d3plot with no drawable mesh, say), where every
#: "element" is one node and there is no ``*ELEMENT_*`` card behind it.
NODE = 4
DISCRETE = 5
FAMILY_NAME = {SHELL: "shell", SOLID: "solid", TSHELL: "tshell", BEAM: "beam",
              NODE: "node", DISCRETE: "discrete"}

#: Solid shapes by their number of *distinct* nodes, with the connectivity
#: columns that carry them. LS-DYNA writes every solid on eight columns and
#: repeats nodes to degenerate the shape: a tet as ``n1 n2 n3 n4 n4 n4 n4 n4``,
#: a pyramid as ``n1..n5 n5 n5 n5``, a pentahedron as ``n1 n2 n3 n3 n5 n6 n7
#: n7``. Reading a 6-node pentahedron as a hexahedron draws it degenerate.
#: The pentahedron's columns here are that one layout's; LS-DYNA's own,
#: ``n1 n2 n3 n4 n5 n5 n6 n6``, and any other are read by
#: :func:`_wedge_columns` instead.
#:
#: Taken from an earlier VTK-based viewer (``_SOLID_SHAPES``),
#: where it was under test -- the deck convention is the
#: same one whoever reads it.
_SOLID_SHAPES: dict[int, tuple[int, tuple[int, ...]]] = {
    4: (TETRA, (0, 1, 2, 4)),
    5: (PYRAMID, (0, 1, 2, 3, 4)),
    6: (WEDGE, (0, 1, 2, 4, 5, 6)),
    8: (HEXAHEDRON, (0, 1, 2, 3, 4, 5, 6, 7)),
}


@dataclass
class Model:
    """One deck's drawable geometry, as flat arrays.

    The cells are a "cell soup": ``offsets[i]:offsets[i + 1]`` indexes into
    ``conn`` for cell *i*, and ``conn`` holds *point indices* -- rows of
    :attr:`points` -- not node ids. Node ids are one lookup away in
    :attr:`node_ids`, and are kept out of the connectivity on purpose: the
    renderer indexes vertices, and a deck whose ``*NODE`` ids are sparse (they
    usually are) would otherwise need a dictionary per triangle.
    """

    name: str = ""
    path: str = ""

    node_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    #: (N, 3) float64. Kept double here and narrowed to float32 on upload:
    #: a body model sits hundreds of millimetres off the origin and is
    #: measured in tenths, which float32 can hold but not to spare.
    points: np.ndarray = field(default_factory=lambda: np.empty((0, 3), np.float64))

    offsets: np.ndarray = field(default_factory=lambda: np.zeros(1, np.int64))
    conn: np.ndarray = field(default_factory=lambda: np.empty(0, np.int32))
    types: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint8))

    cell_pid: np.ndarray = field(default_factory=lambda: np.empty(0, np.int32))
    cell_eid: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    cell_family: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint8))

    part_ids: list[int] = field(default_factory=list)
    part_rgb: dict[int, tuple[int, int, int]] = field(default_factory=dict)
    part_name: dict[int, str] = field(default_factory=dict)

    #: What was read but could not be drawn, in words, for the status bar.
    notes: list[str] = field(default_factory=list)
    #: Parts a caller asked :func:`build` for that the deck does not have.
    missing_parts: list[int] = field(default_factory=list)

    @property
    def n_cells(self) -> int:
        return int(self.types.size)

    @property
    def n_nodes(self) -> int:
        return int(self.points.shape[0])

    def bounds(self, cells=None) -> np.ndarray:
        """``(2, 3)`` of ``[[xmin, ymin, zmin], [xmax, ymax, zmax]]``.

        Over the points the cells actually stand on, which is what the camera
        should frame -- or over those of *cells* only (an index array or a
        boolean mask), to frame what is being shown. An empty model, or an
        empty choice, answers the whole model or a unit box rather than
        infinities, so a caller never has to special-case the framing.
        """
        if self.points.size == 0:
            return np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        if cells is not None:
            cells = np.asarray(cells)
            index = np.flatnonzero(cells) if cells.dtype == bool else cells.astype(np.intp)
            # Every cell is every point: build() keeps only the points cells use.
            if 0 < index.size < self.n_cells:
                starts, ends = self.offsets[index], self.offsets[index + 1]
                lengths = ends - starts
                flat = (np.repeat(starts, lengths) + np.arange(lengths.sum())
                        - np.repeat(np.cumsum(lengths) - lengths, lengths))
                # A mask, not np.unique: the extremes need no sorting, and on a
                # body model the sort of ten million indices was most of the cost.
                used = np.zeros(self.n_nodes, bool)
                used[self.conn[flat]] = True
                return _extremes(self.points[used])
        return _extremes(self.points)

    def adjacent_cells(self, cells, links=None, *, split: bool = False):
        """``(n_cells,)`` bool -- the cells that share a node with *cells*
        (an index array or a boolean mask) and are not among them.

        One ring of neighbours: run it again on the union for the next.
        ``links`` -- ``(k, 2)`` point indices that count as one node, either
        way round (a tied contact's node and the corners it is tied to): a
        cell on the far end of a link is a neighbour as well.

        ``split``: ``(neighbours, through links)`` -- the second the ones only
        a link reaches, no shared node.
        """
        cells = np.asarray(cells)
        chosen = np.zeros(self.n_cells, bool)
        if cells.dtype == bool:
            chosen[:] = cells
        else:
            chosen[cells.astype(np.intp)] = True
        if not chosen.any() or self.conn.size == 0:
            none = np.zeros(self.n_cells, bool)
            return (none, none.copy()) if split else none
        index = np.flatnonzero(chosen)
        starts, ends = self.offsets[index], self.offsets[index + 1]
        lengths = ends - starts
        flat = (np.repeat(starts, lengths) + np.arange(lengths.sum())
                - np.repeat(np.cumsum(lengths) - lengths, lengths))
        used = np.zeros(self.n_nodes, bool)
        used[self.conn[flat]] = True
        linked = np.zeros(0, np.intp)
        if links is not None and len(links):
            links = np.asarray(links, np.intp).reshape(-1, 2)
            reached = used[links]
            linked = np.concatenate([links[reached[:, 0], 1], links[reached[:, 1], 0]])
            linked = linked[~used[linked]]           # only what no shared node has
        starts = self.offsets[:-1].astype(np.intp)
        # Per cell, whether any of its corners is used: an "or" over each cell's
        # slice of conn (reduceat over the starts; a cell is never empty).
        touches = np.logical_or.reduceat(used[self.conn], starts) & ~chosen
        if not linked.size:
            return (touches, np.zeros(self.n_cells, bool)) if split else touches
        far = np.zeros(self.n_nodes, bool)
        far[linked] = True
        through = np.logical_or.reduceat(far[self.conn], starts) & ~chosen & ~touches
        return (touches | through, through) if split else touches | through

    #: What a cell whose part has no colour is drawn in. A grey that is
    #: plainly not a part colour, so that a deck with a hole in its palette
    #: looks like one rather than like two parts that share a colour.
    UNCOLOURED = (0.55 * 255, 0.55 * 255, 0.58 * 255)

    def cell_rgb(self) -> np.ndarray:
        """``(n_cells, 3)`` uint8 -- every cell in its part's colour.

        A cell whose part is not in :attr:`part_rgb` is drawn in
        :attr:`UNCOLOURED`. :func:`build` fills the palette for every part it
        keeps, so that does not arise from a deck -- but a :class:`Model`
        assembled by hand (a test, a future d3plot reader) is not obliged to,
        and the lookup below cannot tell a missing part from a present one
        without being asked to.
        """
        out = np.empty((self.n_cells, 3), np.uint8)
        if self.n_cells == 0:
            return out
        if not self.part_rgb:
            out[:] = np.asarray(self.UNCOLOURED, np.uint8)
            return out
        pids = np.fromiter(self.part_rgb, dtype=np.int64, count=len(self.part_rgb))
        rgb = np.array([self.part_rgb[int(p)] for p in pids], dtype=np.uint8)
        order = np.argsort(pids)
        pids, rgb = pids[order], rgb[order]
        # One sorted lookup rather than a `cell_pid == pid` scan per part: the
        # loop is O(parts x cells), and a whole-body model is 2000+ parts over
        # seven-figure cell counts.
        pos = np.clip(np.searchsorted(pids, self.cell_pid), 0, pids.size - 1)
        out[:] = rgb[pos]
        # searchsorted answers where a pid *would* go, so a part that is not
        # in the palette comes back wearing its neighbour's colour rather than
        # failing. The same verification `_Cells._point_index` does for nodes,
        # and for the same reason: a silent near-miss is worse than a miss.
        missing = pids[pos] != self.cell_pid
        if missing.any():
            out[missing] = np.asarray(self.UNCOLOURED, np.uint8)
        return out


def _extremes(points: np.ndarray) -> np.ndarray:
    """``(2, 3)`` min and max of ``(n, 3)`` *points*, a column at a time:
    numpy's ``min(axis=0)`` over so narrow an array is eight times slower, and
    a d3plot playing asks for it every frame."""
    return np.array([[points[:, k].min() for k in range(3)],
                     [points[:, k].max() for k in range(3)]], dtype=np.float64)


# --------------------------------------------------------------------------- #
# Part colours
# --------------------------------------------------------------------------- #

def _fallback_rgb(index: int) -> tuple[int, int, int]:
    """A distinct colour for the *index*-th uncoloured part.

    Hues walk by the golden angle, so parts that are next to each other in the
    deck -- which is usually next to each other in the body -- come out far
    apart on the wheel. Flat grey for all of them was the alternative and is
    wrong here: the whole point of colouring by part is telling parts apart.
    """
    hue = (index * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.45, 0.80)
    return int(r * 255), int(g * 255), int(b * 255)


def part_materials(deck) -> dict[int, int]:
    """``{pid: key}`` for colouring by material: parts with one key share a colour.

    The key is the part's MID; a ``*PART_COMPOSITE`` gets a negative key of its
    own per distinct layer stack, so two laminates alike share a colour and a
    laminate never borrows the colour of its first layer's material.
    """
    stacks: dict[tuple, int] = {}
    out: dict[int, int] = {}
    ident = _id_resolver(deck)
    for part in getattr(deck, "parts", ()):
        pid = ident(part.values.get("pid"))
        if pid is None:
            continue
        if getattr(part, "plies", None) is not None:
            out[pid] = stacks.setdefault(part.material_ids, -1 - len(stacks))
        else:
            out[pid] = ident(part.values.get("mid")) or 0
    return out


def _id_resolver(deck):
    """``value -> int | None``: an id field's value as an id -- a ``&parameter``
    by the id it stands for (``Deck.resolve_id``) where ``deck`` can resolve."""
    resolve = getattr(deck, "resolve_id", None)
    if resolve is not None:
        return resolve
    def plain(value):
        if value is None or isinstance(value, bool):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    return plain


def part_colors(deck) -> tuple[dict[int, tuple[int, int, int]], dict[int, str]]:
    """``({pid: rgb}, {pid: title})`` for every ``*PART`` in *deck*.

    PRIMER writes a part's colour as a ``$PR_PART_COL`` comment beside the
    keyword, which the parser keeps on ``PartKeyword.color``. Codes that carry
    no explicit RGB -- "colour by model", "by include", "by section" -- and
    parts PRIMER never coloured fall back to :func:`_fallback_rgb`, by the
    part's place among *all* the parts: counted among the uncoloured ones only,
    colouring one part (the viewer's part menu saves its colour) moved the
    colour of every uncoloured part after it.
    """
    from HBMToolbox.DynaParser.keywords.part import PartKeyword
    from HBMToolbox.Tools.primer_color import primer_color_to_rgb

    colors: dict[int, tuple[int, int, int]] = {}
    names: dict[int, str] = {}
    place = -1
    ident = _id_resolver(deck)
    for keyword in getattr(deck, "keywords", ()):
        if not isinstance(keyword, PartKeyword):
            continue
        pid = ident(keyword.values.get("pid"))          # a &parameter by its value
        if pid is None:
            continue
        place += 1
        names[pid] = (keyword.title or "").strip()
        rgb = None
        if keyword.color is not None:
            try:
                rgb = tuple(primer_color_to_rgb(keyword.color))
            except (ValueError, TypeError):
                rgb = None              # an indexed or colour-by-label code
        if rgb is None:
            rgb = _fallback_rgb(place)
        colors[pid] = rgb
    return colors, names


def fallback_colors(deck) -> dict[int, tuple[int, int, int]]:
    """``{pid: rgb}``: the colour :func:`part_colors` gives each ``*PART`` of
    *deck* when it has no ``$PR_PART_COL`` -- by its place among all the parts,
    so it does not change when other parts' codes do."""
    from HBMToolbox.DynaParser.keywords.part import PartKeyword

    pids = (keyword.values.get("pid") for keyword in getattr(deck, "keywords", ())
            if isinstance(keyword, PartKeyword))
    return {int(pid): _fallback_rgb(place)
            for place, pid in enumerate(pid for pid in pids if pid is not None)}


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #

class Builder:
    """Assemble a :class:`Model` out of blocks of cells, one shape at a time.

    The door into this module for anything that is not a keyword deck -- a
    d3plot, a mesh another tool built, a test that wants four hexahedra and no
    parser. :func:`build` uses it too, with a node-id lookup in front.

    Connectivity here is *point indices* -- rows of ``points`` -- and not node
    ids, which is the one thing to get right: node ids are what a deck writes
    and are usually sparse, point indices are what a renderer indexes. Pass
    ``node_ids`` if the cells should be able to say which node they stand on;
    without it the points are numbered from one and say so.

    Cells are added in blocks of a single shape, because that is how a mesh
    arrives and because a block is one array operation::

        builder = Builder(points)
        builder.add(HEXAHEDRON, conn, part_id=1)
        builder.add(QUAD, skin, part_id=2, family=SHELL)
        model = builder.finish(name="brain")
    """

    def __init__(self, points, node_ids=None) -> None:
        self.points = np.ascontiguousarray(points, np.float64).reshape(-1, 3)
        self.node_ids = (np.arange(1, len(self.points) + 1, dtype=np.int64)
                         if node_ids is None
                         else np.ascontiguousarray(node_ids, np.int64))
        if self.node_ids.size != self.points.shape[0]:
            raise ValueError(f"{self.node_ids.size} node ids for "
                             f"{self.points.shape[0]} points")
        self._conn: list[np.ndarray] = []
        self._counts: list[np.ndarray] = []
        self._types: list[np.ndarray] = []
        self._pids: list[np.ndarray] = []
        self._eids: list[np.ndarray] = []
        self._families: list[np.ndarray] = []
        self._next_eid = 1

    def add(self, shape: int, conn, *, part_id: int = 1, part_ids=None,
            element_ids=None, family: int = SOLID) -> None:
        """One block of *shape* cells, as ``(n, corners)`` point indices.

        *part_ids* gives a part per cell where they differ; *part_id* is the
        one they share otherwise. *element_ids* likewise, and left out they are
        numbered on from the last block -- a mesh with no ids of its own still
        has to be able to say which element was picked.
        """
        conn = np.ascontiguousarray(conn, np.int32).reshape(-1, CORNERS[shape])
        rows = conn.shape[0]
        if rows == 0:
            return
        if conn.min() < 0 or conn.max() >= self.points.shape[0]:
            raise ValueError(f"connectivity indexes points outside "
                             f"0..{self.points.shape[0] - 1}")
        pids = (np.full(rows, int(part_id), np.int32) if part_ids is None
                else np.ascontiguousarray(part_ids, np.int32).reshape(rows))
        if element_ids is None:
            eids = np.arange(self._next_eid, self._next_eid + rows, dtype=np.int64)
            self._next_eid += rows
        else:
            eids = np.ascontiguousarray(element_ids, np.int64).reshape(rows)
        self._conn.append(conn.ravel())
        self._counts.append(np.full(rows, conn.shape[1], np.int64))
        self._types.append(np.full(rows, shape, np.uint8))
        self._pids.append(pids)
        self._eids.append(eids)
        self._families.append(np.full(rows, int(family), np.uint8))

    def finish(self, name: str = "", path: str = "", *, colors=None,
               names=None) -> Model:
        """The :class:`Model` the blocks add up to, points and colours and all.

        Parts with no colour given are coloured by :func:`_fallback_rgb`, so
        that a caller who does not care about colour still gets parts that can
        be told apart -- which is the whole point of colouring by part.
        """
        model = Model(name=name, path=path)
        self._fill(model)
        if model.n_cells == 0:
            model.notes.append("no cells were added")
            return model
        model.points = self.points
        model.node_ids = self.node_ids
        model.part_ids = sorted_unique(model.cell_pid).tolist()           # sorted, Python ints
        given = dict(colors or {})
        for n, pid in enumerate(pid for pid in model.part_ids if pid not in given):
            given[pid] = _fallback_rgb(len(colors or {}) + n)
        model.part_rgb = {pid: tuple(given[pid]) for pid in model.part_ids}
        model.part_name = {pid: (names or {}).get(pid, "") for pid in model.part_ids}
        return model

    def _fill(self, model: Model) -> None:
        if not self._types:
            return
        counts = np.concatenate(self._counts)
        model.conn = np.concatenate(self._conn)
        model.offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        model.types = np.concatenate(self._types)
        model.cell_pid = np.concatenate(self._pids)
        model.cell_eid = np.concatenate(self._eids)
        model.cell_family = np.concatenate(self._families)


class _Cells:
    """The same accumulation as :class:`Builder`, over a deck's *node ids*.

    Not built on it, and the reason is the points: a deck's connectivity is
    node ids -- sparse, in no particular order -- and which points survive is
    not known until every element block has been read, because :func:`build`
    keeps only the ones the drawn cells stand on. A ``Builder`` is handed its
    points up front. The overlap is a dozen lines of list-appending; sharing
    them would cost an abstraction over the one thing the two do differently.
    """

    def __init__(self, node_ids: np.ndarray) -> None:
        self._node_ids = node_ids
        # Sorted once for the whole deck, not per element block: a large model
        # has hundreds of *ELEMENT_* blocks, and this is an O(n log n) sort
        # over the entire node table.
        # Ascending ids (a deck written in order, a d3plot's mesh) are their
        # own sorted copy: no argsort, no gather, no second lookup per block.
        self._ascending = bool(node_ids.size < 2 or (node_ids[1:] > node_ids[:-1]).all())
        # Ascending with no gap (ids == first + arange): the position is a
        # subtraction.
        self._dense = bool(self._ascending and node_ids.size
                           and int(node_ids[-1]) - int(node_ids[0]) == node_ids.size - 1)
        self._first = int(node_ids[0]) if node_ids.size else 0
        if self._ascending:
            self._sort_idx = None
            self._sorted = node_ids
        else:
            self._sort_idx = np.argsort(node_ids)
            self._sorted = node_ids[self._sort_idx]
        self._conn: list[np.ndarray] = []
        self._counts: list[np.ndarray] = []
        self._types: list[np.ndarray] = []
        self._pids: list[np.ndarray] = []
        self._eids: list[np.ndarray] = []
        self._families: list[np.ndarray] = []
        self.dropped = 0

    def _point_index(self, conn: np.ndarray):
        """``(point indices, per-row all-found mask)`` for a block of node ids.

        The deck's node order is not sorted in general, so the map goes through
        the sorted copy: ``_sort_idx`` takes a rank back to the position in
        ``node_ids``, and that is a *different* array from the inverse
        permutation as soon as ``*NODE`` is not ascending -- using the inverse
        draws elements on other nodes' coordinates.
        """
        flat = conn.ravel()
        if self._sorted.size == 0:
            return (np.zeros(conn.shape, np.int64),
                    np.zeros(conn.shape[0], bool))
        if self._dense:
            pos = flat.astype(np.int64, copy=False) - self._first
            found = (pos >= 0) & (pos < self._sorted.size)
            idx = np.clip(pos, 0, self._sorted.size - 1)
            return idx.reshape(conn.shape), found.reshape(conn.shape).all(axis=1)
        pos = np.clip(np.searchsorted(self._sorted, flat), 0, self._sorted.size - 1)
        if self._ascending:
            idx = pos
            found = self._sorted[pos] == flat
        else:
            idx = self._sort_idx[pos]
            found = self._node_ids[idx] == flat
        return idx.reshape(conn.shape), found.reshape(conn.shape).all(axis=1)

    def add(self, shape: int, family: int, conn, pids, eids) -> None:
        idx, ok = self._point_index(np.asarray(conn))
        if not ok.all():
            # A node the deck never defines has no point to stand on, and
            # searchsorted would hand back a neighbour's and stretch the
            # element to it.
            self.dropped += int((~ok).sum())
            idx, pids, eids = idx[ok], np.asarray(pids)[ok], np.asarray(eids)[ok]
        rows, width = idx.shape
        if rows == 0:
            return
        self._conn.append(idx.ravel().astype(np.int32))
        self._counts.append(np.full(rows, width, np.int64))
        self._types.append(np.full(rows, shape, np.uint8))
        self._pids.append(np.asarray(pids, np.int32))
        self._eids.append(np.asarray(eids, np.int64))
        self._families.append(np.full(rows, family, np.uint8))

    def finish(self, model: Model) -> None:
        if not self._types:
            return
        counts = np.concatenate(self._counts)
        model.conn = np.concatenate(self._conn)
        model.offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        model.types = np.concatenate(self._types)
        model.cell_pid = np.concatenate(self._pids)
        model.cell_eid = np.concatenate(self._eids)
        model.cell_family = np.concatenate(self._families)


def _shell_is_quad(conn: np.ndarray) -> np.ndarray:
    """Which rows of a shell block (``N1..N4`` first) are quadrilaterals.

    Against every corner, not only N3: the convention is to repeat N3, but a
    deck that repeats another corner writes a quadrilateral with a doubled
    corner -- two triangles of which one has no area, drawn and pickable and
    standing for an element that is not there.
    """
    return ((conn[:, 3] != 0)
            & (conn[:, 3] != conn[:, 2])
            & (conn[:, 3] != conn[:, 1])
            & (conn[:, 3] != conn[:, 0]))


#: The hexahedron's opposite faces, in LS-DYNA's (and VTK's) corner order, each
#: pair listed so that corner ``k`` of one is joined to corner ``k`` of the
#: other by an edge of the element.
_OPPOSITE_FACES = (((0, 1, 5, 4), (3, 2, 6, 7)),
                   ((1, 2, 6, 5), (0, 3, 7, 4)),
                   ((0, 3, 2, 1), (4, 7, 6, 5)))


def _wedge_columns(row) -> tuple[int, ...] | None:
    """The six columns a pentahedron written as ``row`` (eight node ids) is drawn
    from, in VTK's wedge order -- or ``None`` when the row is no pentahedron.

    A pentahedron is a hexahedron with one edge collapsed on two opposite faces,
    which become its triangular ends. Where that edge lies is the writer's
    choice -- LS-DYNA's own ``n1 n2 n3 n4 n5 n5 n6 n6`` folds the top face,
    pre-processors' ``n1 n2 n3 n3 n4 n5 n6 n6`` the sides -- so it is looked
    for: the pair of opposite faces that each keep three distinct nodes, the
    same three corner positions on both. Their corners, matched by the
    element's edges between them, are the two triangles.
    """
    row = [int(n) for n in row[:8]]
    prism = _SOLID_SHAPES[6][1]
    if row[3] == row[2] and row[7] == row[6] and len({row[c] for c in prism}) == 6:
        return prism                              # the table's own layout, as it was
    for one, two in _OPPOSITE_FACES:
        keep = [k for k in range(4) if row[one[k]] not in [row[one[j]] for j in range(k)]]
        twin = [k for k in range(4) if row[two[k]] not in [row[two[j]] for j in range(k)]]
        if len(keep) == 3 and keep == twin:
            columns = tuple(one[k] for k in keep) + tuple(two[k] for k in keep)
            if len({row[c] for c in columns}) == 6:
                return columns
    return None


def _repeat_pattern(conn: np.ndarray) -> np.ndarray:
    """Per row, which column first holds each column's node: rows that repeat
    their nodes in the same places share a pattern."""
    first = np.tile(np.arange(conn.shape[1]), (len(conn), 1))
    for j in range(conn.shape[1] - 1, 0, -1):
        for i in range(j - 1, -1, -1):
            same = conn[:, j] == conn[:, i]
            first[same, j] = i
    return first


def _distinct_nodes(conn: np.ndarray) -> np.ndarray:
    """How many different nodes each row of a solid block names."""
    return 1 + np.count_nonzero(np.diff(np.sort(conn, axis=1), axis=1), axis=1)


def row_corners(family: str, nodes) -> tuple[int, list[int]] | None:
    """``(shape, corner node ids)`` this reader draws one element row as.

    *family* is the deck's element kind (``"shell"``, ``"solid"``,
    ``"beam"``, ``"discrete"``) and *nodes* the row's node columns in order. The same rules
    :func:`build` applies to a whole block, for a caller that has edited one
    element and wants to patch its cell rather than read the deck again.
    ``None`` for a row this reader would not draw.
    """
    nodes = [int(n) for n in nodes]
    if family == "beam" and len(nodes) >= 2:
        return LINE, nodes[:2]
    if family == "discrete" and len(nodes) >= 2:
        return SPRING, nodes[:2]
    if family == "shell" and len(nodes) >= 3:
        row = np.array([(nodes + [0])[:4]])
        return (QUAD, nodes[:4]) if _shell_is_quad(row)[0] else (TRIANGLE, nodes[:3])
    if family == "solid" and len(nodes) >= 8:
        count = int(_distinct_nodes(np.array([nodes[:8]]))[0])
        found = _SOLID_SHAPES.get(count)
        if found is None:
            return None
        shape, columns = found
        if count == 6:
            columns = _wedge_columns(nodes)
            if columns is None:
                return None
        return shape, [nodes[c] for c in columns]
    return None


def _add_shells(cells: _Cells, conn, pids, eids) -> None:
    """Split a shell block into quads and triangles.

    LS-DYNA degenerates a shell to a triangle by repeating N3 into N4, not by
    zeroing it -- the same convention the solid path goes to some trouble to
    read. Both spellings occur, so both are triangles; taking the repeated one
    as a quad builds a quad with a doubled corner.
    """
    is_quad = _shell_is_quad(conn)
    if is_quad.any():
        cells.add(QUAD, SHELL, conn[is_quad, :4], pids[is_quad], eids[is_quad])
    if (~is_quad).any():
        cells.add(TRIANGLE, SHELL, conn[~is_quad, :3], pids[~is_quad], eids[~is_quad])


def _add_solids(cells: _Cells, family: int, conn, pids, eids) -> list[str]:
    """Split a solid (or thick-shell) block by its distinct-node count."""
    notes = []
    n_unique = _distinct_nodes(conn)
    odd = ~np.isin(n_unique, list(_SOLID_SHAPES))
    for count, (shape, columns) in _SOLID_SHAPES.items():
        block = n_unique == count
        if not block.any():
            continue
        if count != 6:
            cells.add(shape, family, conn[block][:, list(columns)],
                      pids[block], eids[block])
            continue
        # Pentahedra: the columns follow where the row repeats its nodes, which
        # is one layout per writer -- worked out once for each.
        rows = np.flatnonzero(block)
        patterns, which = np.unique(_repeat_pattern(conn[rows, :8]), axis=0,
                                    return_inverse=True)
        for k in range(len(patterns)):
            group = rows[which.ravel() == k]
            wedge = _wedge_columns(conn[group[0]])
            if wedge is None:
                odd[group] = True
                continue
            cells.add(shape, family, conn[group][:, list(wedge)], pids[group], eids[group])
    if odd.any():
        notes.append(f"{int(odd.sum())} element(s) with an unsupported node "
                     f"count are not drawn")
    return notes


def build(deck, name: str = "", path: str = "", part_ids=None) -> Model:
    """A :class:`Model` of *deck*'s shells, solids, thick shells, beams and
    discrete elements.

    *part_ids* keeps only the parts it names. That is not a convenience: a
    criterion shows the brain, not the body, and turning a whole-body deck
    into cells to then draw a hundredth of it is the difference between a view
    that opens and one that is waited for. Parts asked for and not found are
    reported in :attr:`Model.missing_parts` rather than raised over -- an
    include that was not loaded is a thing to say, not a thing to stop for.

    Toolkit-free and window-free by design: this is the expensive half of
    opening a file, and it runs in a worker while the frame stays responsive.
    """
    from HBMToolbox.DynaParser.keywords.element import (
        ElementBeamKeyword,
        ElementDiscreteKeyword,
        ElementShellKeyword,
        ElementSolidKeyword,
        ElementTshellKeyword,
    )
    from HBMToolbox.DynaParser.model.geometry import Geometry

    model = Model(name=name or Path(path).name, path=path)
    wanted = None if part_ids is None else sorted_unique(np.asarray(part_ids, np.int64))
    seen: set[int] = set()
    node_ids, coords = Geometry(deck).node_coordinate_table()
    if len(node_ids) == 0:
        model.notes.append("the deck defines no nodes")
        return model

    cells = _Cells(np.asarray(node_ids, np.int64))
    for keyword in deck.keywords:
        family = (SHELL if isinstance(keyword, ElementShellKeyword) else
                  SOLID if isinstance(keyword, ElementSolidKeyword) else
                  TSHELL if isinstance(keyword, ElementTshellKeyword) else
                  BEAM if isinstance(keyword, ElementBeamKeyword) else
                  DISCRETE if isinstance(keyword, ElementDiscreteKeyword) else None)
        if family is None:
            continue
        conn = keyword.connectivity
        if len(conn) == 0:
            continue
        pids = keyword.table.column("pid")
        eids = keyword.table.column("eid")
        if wanted is not None:
            # Filtered here rather than after the fact: the cells that are not
            # wanted are never turned into point indices, never sorted for the
            # boundary test and never uploaded.
            keep = np.isin(np.asarray(pids, np.int64), wanted)
            if not keep.any():
                continue
            conn, pids, eids = (np.asarray(conn)[keep], np.asarray(pids)[keep],
                                np.asarray(eids)[keep])
        seen.update(int(p) for p in sorted_unique(np.asarray(pids)))
        if family is SHELL:
            _add_shells(cells, conn, pids, eids)
        elif family is BEAM:
            # N1, N2 -- the third column is the (optional) orientation node,
            # not a corner, and drawing to it would stretch the line off the
            # element's own two ends.
            cells.add(LINE, BEAM, conn[:, :2], pids, eids)
        elif family is DISCRETE:
            # N1, N2 as a beam's, drawn as a spring so the two never look
            # alike. A spring between coincident nodes has no length to coil
            # along and draws nothing, but it is still a cell, still counted.
            cells.add(SPRING, DISCRETE, conn[:, :2], pids, eids)
        else:
            # A thick shell's card is the solid's, and its shape follows from
            # the same distinct-node count -- an 8-node tshell is a hexahedron
            # to look at, whatever *SECTION_TSHELL makes of it.
            model.notes.extend(_add_solids(cells, family, conn, pids, eids))

    cells.finish(model)
    if wanted is not None:
        model.missing_parts = [int(p) for p in wanted.tolist() if int(p) not in seen]
        if model.missing_parts:
            model.notes.append(
                f"{len(model.missing_parts)} part(s) asked for are not in the "
                f"deck: {', '.join(str(p) for p in model.missing_parts[:8])}"
                + (" …" if len(model.missing_parts) > 8 else ""))
    if cells.dropped:
        model.notes.append(f"{cells.dropped} element(s) reference nodes the "
                           f"deck does not define and are not drawn")
    if model.n_cells == 0:
        model.notes.append("the deck has no shells, solids, thick shells, beams "
                           "or discrete elements")
        return model

    # Keep only the points the drawn cells stand on, and renumber into them. A
    # deck carries nodes for elements this viewer does not draw (seatbelts,
    # mass) and for nothing at all; framing the camera on all of
    # them would pull it back past what is on screen.
    # A mask, not np.unique: the indices are bounded by the node count, so the
    # sorted distinct set is one scatter and a flatnonzero (6.3M indices on a
    # million-node model: 0.30 s with np.unique, 0.02 s with the mask).
    in_use = np.zeros(len(node_ids), bool)
    in_use[model.conn] = True
    used = np.flatnonzero(in_use)
    remap = np.empty(len(node_ids), np.int32)
    remap[used] = np.arange(used.size, dtype=np.int32)
    model.conn = remap[model.conn]
    model.points = np.ascontiguousarray(coords[used], dtype=np.float64)
    model.node_ids = np.ascontiguousarray(np.asarray(node_ids)[used], dtype=np.int64)

    colors, names = part_colors(deck)
    model.part_ids = sorted_unique(model.cell_pid).tolist()           # sorted, Python ints
    model.part_name = {pid: names.get(pid, "") for pid in model.part_ids}
    # Parts with elements but no *PART keyword do happen in a broken deck; they
    # get a colour rather than a KeyError, and are counted in the notes.
    orphans = [pid for pid in model.part_ids if pid not in colors]
    for n, pid in enumerate(orphans):
        colors[pid] = _fallback_rgb(len(colors) + n)
    if orphans:
        model.notes.append(f"{len(orphans)} part(s) have elements but no *PART")
    model.part_rgb = {pid: colors[pid] for pid in model.part_ids}

    for note in model.notes:
        log.warning("%s: %s", model.name, note)
    return model


def read(path: str, part_ids=None) -> Model:
    """Parse the deck at *path* and build its :class:`Model`.

    *part_ids* is :func:`build`'s, and means the same thing: read the deck,
    draw only those parts.
    """
    from HBMToolbox import DynaParser

    deck = DynaParser.read(path)
    return build(deck, name=Path(path).name, path=path, part_ids=part_ids)


def concat(models, part_keys=None, name: str = "", path: str = "") -> Model:
    """One :class:`Model` of several, side by side -- several decks in one view.

    The points and cells of each model follow those of the one before, its
    connectivity shifted onto its own rows of points, so ``cells`` and
    ``points`` of the *i*-th model start where the earlier ones' counts add up
    to. No point is shared between two models, even where two nodes have the
    same id: the decks are independent, and so are their meshes.

    *part_keys* gives, per model, ``{pid: key}``: the part number its cells
    carry in the result (:attr:`Model.cell_pid`, and the keys of
    :attr:`Model.part_rgb` / :attr:`Model.part_name`). Two decks often both
    have a part 1, and the renderer tells parts apart by that number alone, so
    a caller showing them side by side gives one of them another number; a
    pid not in the mapping keeps its own. Without it every pid is kept, and
    parts of the same number in two models become one part.
    """
    models = list(models)
    keys = list(part_keys) if part_keys is not None else [{}] * len(models)
    if len(keys) != len(models):
        raise ValueError(f"{len(keys)} part key maps for {len(models)} models")
    out = Model(name=name, path=path)
    if not models:
        return out
    point_base = 0
    conn_base = 0
    offsets, conn, cell_pid = [np.zeros(1, np.int64)], [], []
    for model, mapping in zip(models, keys, strict=True):
        offsets.append(model.offsets[1:].astype(np.int64) + conn_base)
        conn.append(model.conn.astype(np.int64) + point_base)
        pids = model.cell_pid
        if mapping and pids.size:
            table = np.array(sorted(mapping), dtype=np.int64)
            values = np.array([mapping[int(p)] for p in table], dtype=np.int64)
            pos = np.clip(np.searchsorted(table, pids), 0, table.size - 1)
            pids = np.where(table[pos] == pids, values[pos], pids)
        cell_pid.append(np.asarray(pids))
        for pid in model.part_ids:
            key = int(mapping.get(int(pid), pid))
            out.part_rgb[key] = model.part_rgb.get(pid, out.part_rgb.get(key))
            out.part_name[key] = model.part_name.get(pid, "")
        out.notes.extend(model.notes)
        point_base += model.n_nodes
        conn_base += int(model.conn.size)
    out.node_ids = np.concatenate([np.asarray(m.node_ids, np.int64) for m in models])
    out.points = np.concatenate([np.asarray(m.points, np.float64).reshape(-1, 3)
                                 for m in models])
    out.offsets = np.concatenate(offsets)
    if point_base > np.iinfo(np.int32).max:
        raise ValueError(f"{point_base} points are more than one model can index")
    out.conn = np.concatenate(conn).astype(np.int32)
    out.types = np.concatenate([m.types for m in models])
    out.cell_pid = np.concatenate(cell_pid).astype(np.int32)
    out.cell_eid = np.concatenate([np.asarray(m.cell_eid, np.int64) for m in models])
    out.cell_family = np.concatenate([m.cell_family for m in models])
    out.part_ids = sorted(out.part_rgb)
    out.part_rgb = {key: rgb for key, rgb in out.part_rgb.items() if rgb is not None}
    return out
