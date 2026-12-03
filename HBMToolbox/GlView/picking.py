"""What is under the cursor, and what is inside a dragged box.

Two mechanisms, deliberately, because the two questions are not the same one.

**A click asks the GPU.** The scene draws a pass in which every fragment writes
the primitive it belongs to -- a face's triangle, a beam's line, a bare node's
dot -- and one pixel is read back. The answer is the
front-most visible thing at that pixel, exactly and with no tolerance to tune,
and it costs a pass and four bytes. It replaces ``vtkCellPicker``,
``vtkPropPicker`` and ``vtkHardwareSelector`` at once.

**A dragged box asks the coordinates.** Every surface node of every visible
cell is projected through the same camera matrix and tested against the box, so
a rubber band *reaches through* the model: a part behind the one facing the
camera is caught as well, on purpose: a pixel-based selection hides the top
layer only, which is not what anybody dragging a box over a shoulder means. An element
counts when any one of its nodes lands inside.

The two answers therefore differ at a box the size of a click, and that is
correct rather than a wrinkle: a click means "this one", a box means
"everything in here".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._arrays import sorted_unique
from .model import FAMILY_NAME, SHELL, SOLID

#: What a pick can be asked about.
TARGETS = ("node", "element", "shell", "solid", "part")

_FAMILY_OF_TARGET = {"shell": SHELL, "solid": SOLID}


@dataclass
class Hit:
    """One thing under the cursor, named every way it can be named."""

    #: The id-pass primitive that was hit -- a triangle, a beam's line or a
    #: bare node's point, in :meth:`.scene.Scene.triangle_ids`' one id space.
    primitive: int
    cell: int
    element_id: int
    part_id: int
    family: int
    part_name: str = ""
    node_id: int | None = None
    node_index: int | None = None

    @property
    def family_name(self) -> str:
        return FAMILY_NAME.get(int(self.family), "element")

    def describe(self, target: str = "element") -> str:
        """One line for the status bar, saying what *target* makes of this."""
        part = f"part {self.part_id}"
        if self.part_name:
            part += f" ({self.part_name})"
        if target == "node":
            return (f"node {self.node_id}    on {self.family_name} "
                    f"{self.element_id}    {part}")
        if target == "part":
            return part
        return f"{self.family_name} {self.element_id}    {part}"

    def matches(self, target: str) -> bool:
        """Whether this hit is the kind of thing *target* asks for."""
        wanted = _FAMILY_OF_TARGET.get(target)
        return wanted is None or int(self.family) == wanted


class Picker:
    """Answers about a :class:`~.scene.Scene`, in window pixel coordinates."""

    def __init__(self, scene) -> None:
        self.scene = scene
        #: ``(surface, pairs, consistent)``: which triangles of the surface share
        #: an edge, built once per surface (:meth:`surface_patch`).
        self._adjacency = None

    # -- a click ---------------------------------------------------------- #

    def at(self, x: int, y: int, width: int, height: int,
           radius: int = 3) -> Hit | None:
        """The front-most visible thing at (*x*, *y*), or ``None``.

        *radius* widens the read to a small square around the cursor and takes
        the nearest hit in it, so that a click a pixel off the edge of a thin
        shell still lands on it. Zero is an exact pixel.
        """
        model = self.scene.model
        surface = self.scene.surface
        if model is None or surface is None or (
                surface.n_tris + surface.n_lines + surface.n_verts == 0):
            return None
        # Clipped to the window here, where the cursor's place in the result
        # is still known. Letting the scene clamp the box instead moved its
        # left or top edge without shrinking it, so within *radius* pixels of
        # an edge the read covered the wrong pixels and "nearest to the
        # cursor" below was measured from somewhere the cursor was not.
        x0, y0 = max(0, x - radius), max(0, y - radius)
        x1, y1 = min(width, x + radius + 1), min(height, y + radius + 1)
        if x1 <= x0 or y1 <= y0:
            return None                       # the cursor is off the viewport
        ids = self.scene.triangle_ids(width, height,
                                      box=(x0, y0, x1 - x0, y1 - y0))
        if ids.size == 0:
            return None
        hits = np.argwhere(ids >= 0)
        if hits.size == 0:
            return None
        # Nearest to the cursor, in the read's own row/column coordinates.
        centre = np.array([y - y0, x - x0])
        nearest = hits[np.argmin(np.abs(hits - centre).sum(axis=1))]
        primitive = int(ids[nearest[0], nearest[1]])
        return self._hit(primitive, x, y, width, height)

    def _primitive(self, primitive: int) -> tuple[int, np.ndarray]:
        """``(cell, corner point indices)`` of one id-pass primitive."""
        surface = self.scene.surface
        if primitive < surface.n_tris:
            return int(surface.tri_cell[primitive]), surface.tris[primitive]
        primitive -= surface.n_tris
        if primitive < surface.n_lines:
            return int(surface.line_cell[primitive]), surface.lines[primitive]
        primitive -= surface.n_lines
        if primitive < surface.n_verts:
            return (int(surface.vert_cell[primitive]),
                    np.atleast_1d(surface.verts[primitive]))
        primitive -= surface.n_verts             # the wire view's edges
        return int(surface.edge_cell[primitive]), surface.edges[primitive]

    def _hit(self, primitive: int, x: int, y: int, width: int, height: int) -> Hit:
        model = self.scene.model
        cell, corners = self._primitive(primitive)
        hit = Hit(primitive=primitive, cell=cell,
                  element_id=int(model.cell_eid[cell]),
                  part_id=int(model.cell_pid[cell]),
                  family=int(model.cell_family[cell]),
                  part_name=model.part_name.get(int(model.cell_pid[cell]), ""))
        # The node is the nearest corner of what was hit -- the face (or the
        # beam, or the dot) is visible, so its corners are the nodes a reader
        # can mean.
        px, py, _ = self.scene.camera.project(model.points[corners], width, height)
        nearest = int(np.argmin((px - x) ** 2 + (py - y) ** 2))
        hit.node_index = int(corners[nearest])
        hit.node_id = int(model.node_ids[hit.node_index])
        return hit

    # -- a dragged box ---------------------------------------------------- #

    def points_in_box(self, box, width: int, height: int) -> np.ndarray | None:
        """Mask over the model's points: which project into *box*.

        Reaches through the model on purpose -- see the module docstring.
        Points behind the camera or outside the depth range are not in the
        view at all and are dropped.
        """
        model = self.scene.model
        if model is None or model.n_nodes == 0:
            return None
        x, y, w, h = box
        px, py, depth = self.scene.camera.project(model.points, width, height)
        return ((np.abs(depth) <= 1.0)
                & (px >= x) & (px <= x + w) & (py >= y) & (py <= y + h))

    def cells_in_box(self, box, width: int, height: int,
                     target: str = "element") -> np.ndarray:
        """Cells actually on screen with at least one node inside *box*.

        ``(x, y, w, h)`` in window pixels. Only cells that are drawn are
        returned -- neither blanked nor belonging to a hidden part -- so a box
        over something invisible selects nothing, which is what makes "hide"
        repeatable.
        """
        model = self.scene.model
        inside = self.points_in_box(box, width, height)
        if model is None or inside is None or not inside.any():
            return np.empty(0, np.int64)
        # One reduction over the ragged connectivity: does each cell touch a
        # point inside the box? reduceat needs a start per cell, which the
        # offsets already are.
        hit = np.logical_or.reduceat(inside[model.conn], model.offsets[:-1])
        hit &= self.scene.drawn()
        family = _FAMILY_OF_TARGET.get(target)
        if family is not None:
            hit &= model.cell_family == family
        return np.flatnonzero(hit)

    def parts_in_box(self, box, width: int, height: int) -> np.ndarray:
        """The part ids with any geometry inside *box*."""
        model = self.scene.model
        cells = self.cells_in_box(box, width, height)
        if model is None or cells.size == 0:
            return np.empty(0, np.int64)
        return sorted_unique(model.cell_pid[cells])

    def nodes_in_box(self, box, width: int, height: int) -> np.ndarray:
        """The node ids inside *box* that belong to something actually drawn."""
        model = self.scene.model
        surface = self.scene.surface
        inside = self.points_in_box(box, width, height)
        if model is None or surface is None or inside is None:
            return np.empty(0, np.int64)
        # Only nodes on the drawn skin of a cell that is actually on screen: a
        # node buried inside a solid, or one whose part is hidden, is not
        # something the reader can see to mean.
        #
        # Indexed with the mask rather than asked with `np.isin` against the
        # drawn cell *indices*: isin sorts and binary-searches, this is one
        # gather, and the two answer the same thing -- three times the speed
        # over a model's worth of triangles.
        drawn = self.scene.drawn()
        if not drawn.any():
            return np.empty(0, np.int64)
        blocks = [corners[drawn[owner]].ravel()
                  for corners, owner in ((surface.tris, surface.tri_cell),
                                         (surface.lines, surface.line_cell),
                                         (surface.verts, surface.vert_cell))
                  if owner.size]
        if not blocks:
            return np.empty(0, np.int64)
        points = sorted_unique(np.concatenate(blocks))
        points = points[inside[points]]
        return model.node_ids[points]

    # -- a smooth patch of the surface ------------------------------------ #

    def surface_patch(self, hit: Hit, angle: float = 20.0, *,
                      from_seed: bool = False, same_part: bool = True) -> np.ndarray:
        """The model points of the smooth patch of the drawn surface *hit* is
        on -- :meth:`patch_triangles`' triangles, as their sorted points."""
        reached = self.patch_triangles(hit, angle, from_seed=from_seed, same_part=same_part)
        if reached is None:
            return np.array([] if hit.node_index is None else [hit.node_index], np.int64)
        return sorted_unique(self.scene.surface.tris[reached])

    def patch_triangles(self, hit: Hit, angle: float = 20.0, *,
                        from_seed: bool = False, same_part: bool = True):
        """The triangles of the smooth patch of the drawn surface *hit* is on.

        Grown from the face that was hit over the faces that share an edge with
        it, as long as two neighbours meet at no sharper angle than *angle*
        degrees between their normals -- so it follows a gently curved surface
        and stops at a crease, as ``smoothMesh``'s seed region does. With
        *from_seed* each face is measured against the face that was hit instead:
        a flat patch, a cap of a curved one. *same_part* keeps it to the hit's
        part. The two halves of a quadrilateral always belong together, however
        warped it is.

        Only what is drawn takes part -- neither a hidden part nor a blanked
        element. A bool mask over the surface's triangles, or ``None`` for a
        hit on a beam or a bare node (no face to grow from).
        """
        scene, surface, model = self.scene, self.scene.surface, self.scene.model
        seed = self._seed_triangle(hit)
        if seed is None:
            return None
        # Kept to the hit's part, the work is that part's: its run of triangles
        # (parts are laid out one after another) and its own element edges, the
        # neighbours among them worked out once per part and surface. Over a
        # whole body that is the difference between a fraction of a second per
        # click and a few milliseconds.
        lo, hi = 0, len(surface.tris)
        if same_part:
            pid = int(model.cell_pid[surface.tri_cell[seed]])
            span = surface.part_range.get(pid)
            if span is not None and span[0] <= seed < span[1] and pid in surface.parts:
                lo, hi = span
        pairs, consistent, diagonal = self._triangle_pairs(lo, hi)
        seed -= lo
        tris = surface.tris[lo:hi]
        p = model.points[tris]
        normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
        cell = surface.tri_cell[lo:hi]
        usable = scene.drawn()[cell]
        if same_part:
            usable &= model.cell_pid[cell] == model.cell_pid[cell[seed]]
        limit = np.cos(np.radians(float(angle)))
        a, b = pairs[:, 0], pairs[:, 1]
        keep = usable[a] & usable[b]
        if from_seed:
            # Against the hit face, either way round: a shell's winding says
            # nothing about which side is meant.
            usable &= np.abs(normal @ normal[seed]) >= limit - 1e-12
            keep &= usable[a] & usable[b]
        else:
            # Two neighbours wound alike pass their shared edge in opposite
            # directions; one wound the other way round has its normal turned.
            dot = np.einsum("ij,ij->i", normal[a], normal[b])
            dot = np.where(consistent, dot, -dot)
            keep &= (dot >= limit - 1e-12) | diagonal
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        n = len(tris)
        graph = coo_matrix((np.ones(int(keep.sum()), np.int8), (a[keep], b[keep])),
                           shape=(n, n))
        _count, label = connected_components(graph, directed=False)
        local = (label == label[seed]) & usable
        local[seed] = True
        if lo == 0 and hi == len(surface.tris):
            return local
        reached = np.zeros(len(surface.tris), bool)
        reached[lo:hi] = local
        return reached

    def _seed_triangle(self, hit: Hit) -> int | None:
        """The triangle a hit is on -- for an edge of the wire view, one of the
        faces it bounds -- or ``None`` (a beam, a bare node)."""
        surface = self.scene.surface
        primitive = int(hit.primitive)
        if primitive < surface.n_tris:
            return primitive
        edge = primitive - surface.n_tris - surface.n_lines - surface.n_verts
        if not 0 <= edge < surface.n_edges:
            return None
        ends = surface.edges[edge]
        on = np.flatnonzero((surface.tris == ends[0]).any(axis=1)
                            & (surface.tris == ends[1]).any(axis=1))
        return int(on[0]) if on.size else None

    def _triangle_pairs(self, lo: int = 0, hi: int | None = None
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(pairs, consistent, diagonal)``: the triangles that share an edge,
        ``(P, 2)``, whether each pair is wound alike, and whether the edge is a
        quadrilateral's diagonal (no element edge: its two halves) -- among the
        triangles ``lo:hi`` (a part's run; numbered from ``lo``), or all of
        them. Topology only, so kept for the surface, per run; a re-extraction
        (blanking, an edit) brings a new surface and new ones."""
        surface = self.scene.surface
        hi = len(surface.tris) if hi is None else hi
        cached = self._adjacency
        if cached is None or cached[0] is not surface or cached[1] != surface.n_tris:
            cached = self._adjacency = (surface, surface.n_tris, {})
        known = cached[2].get((lo, hi))
        if known is not None:
            return known
        tris = surface.tris[lo:hi].astype(np.int64)
        n = len(tris)
        start = tris.ravel()
        end = tris[:, [1, 2, 0]].ravel()
        owner = np.repeat(np.arange(n), 3)
        low, high = np.minimum(start, end), np.maximum(start, end)
        span = int(max(tris.max(initial=0), surface.edges.max(initial=0))) + 1   # any edge fits
        key = low * span + high
        order = np.argsort(key, kind="stable")
        key, owner, start = key[order], owner[order], start[order]
        same = np.flatnonzero(key[1:] == key[:-1])        # consecutive sharers of an edge
        pairs = np.column_stack([owner[same], owner[same + 1]])
        consistent = start[same] != start[same + 1]       # opposite ways round
        edges = self._run_edges(lo, hi).astype(np.int64)
        element = edges.min(axis=1) * span + edges.max(axis=1)
        diagonal = ~np.isin(key[same], element)
        cached[2][(lo, hi)] = pairs, consistent, diagonal
        return pairs, consistent, diagonal

    def _run_edges(self, lo: int, hi: int) -> np.ndarray:
        """The element edges the triangles ``lo:hi`` may share: the part's own
        when the run is a part's, else every edge of the surface."""
        surface = self.scene.surface
        if lo != 0 or hi != len(surface.tris):
            for pid, span in surface.part_range.items():
                if span == (lo, hi) and pid in surface.parts:
                    return surface.parts[pid][2]
        return surface.edges

    # -- the faces of solids ---------------------------------------------- #

    def faces_at(self, hit: Hit, angle: float | None = None) -> list:
        """The solid faces a click on *hit* means: the one face hit, or with
        *angle* (degrees) the smooth patch it is on, grown up to the edges
        sharper than that (:meth:`patch_triangles`) -- edge detection.

        ``[(cell, corners)]`` as :func:`.surface.solid_faces` has them, corners
        outward; empty for a hit on a shell, a beam or a node.
        """
        from .surface import solid_faces

        surface = self.scene.surface
        if angle is None:
            seed = self._seed_triangle(hit)
            chosen = np.array([] if seed is None else [seed], np.int64)
        else:
            reached = self.patch_triangles(hit, float(angle))
            chosen = np.array([], np.int64) if reached is None else np.flatnonzero(reached)
        if not chosen.size:
            return []
        return solid_faces(self.scene.model, surface.tris[chosen], surface.tri_cell[chosen])

    def faces_in_box(self, box, width: int, height: int) -> list:
        """The drawn solid faces inside *box* (every corner in it) that face
        the eye -- the ones a box over a body means, not those on its far side.
        ``[(cell, corners)]``, corners outward."""
        from .surface import solid_faces

        model, surface = self.scene.model, self.scene.surface
        if model is None or surface is None or model.n_nodes == 0 or not surface.n_tris:
            return []
        # One projection of every point serves the box and the facing test.
        x, y, w, h = box
        px, py, depth = self.scene.camera.project(model.points, width, height)
        inside = ((np.abs(depth) <= 1.0)
                  & (px >= x) & (px <= x + w) & (py >= y) & (py <= y + h))
        tris, cells = surface.tris, surface.tri_cell
        chosen = np.flatnonzero(inside[tris].all(axis=1) & self.scene.drawn()[cells])
        faces = solid_faces(model, tris[chosen], cells[chosen])
        if not faces:
            return []
        facing = np.zeros(len(faces), bool)
        sizes = np.array([len(corners) for _cell, corners in faces])
        for size in sorted_unique(sizes).tolist():
            at = np.flatnonzero(sizes == size)
            corners = np.stack([faces[i][1] for i in at.tolist()])
            facing[at] = _wound_clockwise(px[corners], py[corners])
        return [face for face, keep in zip(faces, facing.tolist(), strict=True) if keep]

    # -- turning an answer into cells to act on --------------------------- #

    def cells_of(self, hit: Hit, target: str) -> np.ndarray:
        """Which cells *target* means, given *hit*.

        A part means all of its cells; everything else means the one cell. It
        is the difference between "hide this element" and "hide what it is
        part of", and it is the only place that difference lives.
        """
        if target == "part":
            return self.scene.cells_of_part(hit.part_id)
        return np.array([hit.cell], np.int64)


def _wound_clockwise(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per row of screen corners ``(n, c)``: whether the polygon runs clockwise
    on the screen, whose y axis runs down -- a face with its corners outward
    that is turned to the eye."""
    return (x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y).sum(axis=1) < 0.0
