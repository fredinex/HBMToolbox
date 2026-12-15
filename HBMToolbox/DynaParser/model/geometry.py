"""Numerical / mesh evaluation: nodal transforms and derived quantities.

A :class:`Geometry` operates on a deck's mesh. It provides vectorised geometric
operators on the nodal coordinate arrays (translate / scale / rotate / transform,
optionally restricted to a selection of node ids) plus derived quantities
(element centroid / area / volume, part mass, bounding box, mesh stats).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..._arrays import in_sorted
from ..._arrays import sorted_unique as _sorted_unique
from ..keywords.element import (
    ElementBeamKeyword,
    ElementDiscreteKeyword,
    ElementShellKeyword,
    ElementSolidKeyword,
    ElementTshellKeyword,
    _ElementKeyword,
)
from ..keywords.node import NodeKeyword
from ..keywords.section import SectionShellKeyword
from .primer import move_tree

#: What a mirrored copy's ids are offset by where its file has no label range.
_LEGACY_MIRROR_OFFSET = 100_000_000

if TYPE_CHECKING:
    from .deck import Deck


def sorted_unique(node_ids) -> np.ndarray:
    """``node_ids`` as a sorted array without repeats. An array that is that
    already -- what ``selection_nodes`` returns -- is told apart in a millisecond,
    where ``np.unique`` over half a million ids takes a tenth of a second."""
    ids = (node_ids if isinstance(node_ids, np.ndarray)
           else np.asarray(list(node_ids))).astype(np.int64, copy=False).ravel()
    if len(ids) < 2 or bool((ids[1:] > ids[:-1]).all()):
        return ids
    return _sorted_unique(ids)          # a sort, not numpy 2's hash (see there)


#: The largest node id a membership table is built for (one byte per id); beyond
#: it a binary search over the sorted ids does the same without the table.
_TABLE_LIMIT = 100_000_000


def membership(ids: np.ndarray):
    """A function ``values -> bool array`` saying which of ``values`` are in
    ``ids`` (any order) -- built once, asked per element block.

    ``np.isin`` sorts the ids it is given on *every* call, and a human body model
    has two thousand element blocks: asked of a whole-model selection that is
    minutes. A table indexed by node id, or a binary search over the ids sorted
    once, costs the block and nothing else.
    """
    sorted_ids = np.asarray(ids)
    if not len(sorted_ids):
        return lambda values: np.zeros(np.shape(values), dtype=bool)
    low, top = int(sorted_ids.min()), int(sorted_ids.max())
    if 0 <= low and top < _TABLE_LIMIT:      # a table needs the ids in no order
        table = np.zeros(top + 1, dtype=bool)
        table[sorted_ids] = True
        return lambda values: (values >= 0) & (values <= top) & table[np.clip(values, 0, top)]
    sorted_ids = np.sort(sorted_ids)
    last = len(sorted_ids) - 1

    def by_search(values):
        return sorted_ids[np.minimum(np.searchsorted(sorted_ids, values), last)] == values

    return by_search


def rotation_matrix(axis, angle: float) -> np.ndarray:
    """Return the 3x3 rotation matrix for ``angle`` (radians) about ``axis``."""
    axis = np.asarray(axis, dtype=np.float64)
    if axis.shape != (3,) or not np.isfinite(axis).all():
        raise ValueError(f"rotation axis must be three finite numbers: {axis.tolist()}")
    length = np.linalg.norm(axis)
    if length == 0.0:
        raise ValueError("rotation axis must not be the zero vector")
    axis = axis / length
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    cc = 1.0 - c
    return np.array([
        [c + x * x * cc, x * y * cc - z * s, x * z * cc + y * s],
        [y * x * cc + z * s, c + y * y * cc, y * z * cc - x * s],
        [z * x * cc - y * s, z * y * cc + x * s, c + z * z * cc],
    ])


_AXIS: dict[str, int] = {"x": 0, "y": 1, "z": 2}


#: Where each of a flipped shell's eight slots takes its node from. A quad
#: reverses its ring, N1 fixed, and the mid-side nodes follow their edges: the
#: edge N1-N2 carried N5 and is now the last, so N5..N8 become N8..N5. A
#: triangle (N4 = N3, or 0) swaps N2 and N3 and keeps the repeated corner; a
#: six-node one (N1, N2, N3, N3, N4, N5, N6, N6) reverses its three mid-side
#: nodes the same way and repeats the last.
_QUAD_ORDER = np.array([0, 3, 2, 1, 7, 6, 5, 4])
_TRI_ORDER = np.array([0, 2, 1, 1, 6, 5, 4, 4])


def _shell_flip_order(conn: np.ndarray) -> np.ndarray:
    """``(M, 8)`` source slot per flipped slot; -1 where the slot stays zero."""
    n = np.asarray(conn, dtype=np.int64)
    if n.shape[1] < 8:
        n = np.pad(n, ((0, 0), (0, 8 - n.shape[1])))
    n3, n4 = n[:, 2], n[:, 3]
    tri = (n4 == 0) | (n4 == n3)
    order = np.where(tri[:, None], _TRI_ORDER, _QUAD_ORDER)
    order[tri & (n4 == 0), 3] = -1                   # a triangle written N4 = 0
    order[tri & (n[:, 7] == 0), 7] = -1              # ...or without the repeat
    return order


def _permute(values: np.ndarray, order: np.ndarray) -> np.ndarray:
    out = np.take_along_axis(values, np.clip(order, 0, None), axis=1)
    out[order < 0] = 0
    return out


def flip_shell(conn: np.ndarray) -> np.ndarray:
    """Reverse shell winding to restore outward normals after reflection.

    Operates on a whole ``(M, 8)`` connectivity block. Quad
    ``[n1,n2,n3,n4,n5,n6,n7,n8]`` → ``[n1,n4,n3,n2,n8,n7,n6,n5]``; a triangle
    (``n4`` == ``n3`` or 0) → ``[n1,n3,n2,(n2|0),…]``, a six-node one's mid-side
    nodes reversed with it. The repeated-node conventions are kept.
    """
    n = np.asarray(conn, dtype=np.int64)
    return _permute(n, _shell_flip_order(n)[:, :n.shape[1]])


def flip_shell_nodal(conn: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Permute per-node shell values (e.g. ``THIC1..THIC4``) like :func:`flip_shell`.

    ``conn`` is the *original* (un-flipped) ``(M, >=4)`` connectivity used to tell
    quads from triangles; ``values`` is the matching ``(M, 4)`` per-node block.
    Quad → ``[v1,v4,v3,v2]``; triangle → ``[v1,v3,v2,(v2|0)]``.
    """
    v = np.asarray(values, dtype=np.float64)
    return _permute(v, _shell_flip_order(conn)[:, :4])


def flip_shell_midside(conn: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Permute the mid-side nodes' values (``THIC5..THIC8``) like :func:`flip_shell`."""
    v = np.asarray(values, dtype=np.float64)
    order = _shell_flip_order(conn)[:, 4:]
    return _permute(v, np.where(order < 0, -1, order - 4))


def flip_tshell(conn: np.ndarray) -> np.ndarray:
    """Reverse a thick shell's winding, face by face, after reflection.

    Bottom (N1..N4) and top (N5..N8) are each flipped like a shell's corners,
    so the bottom face stays the bottom -- which keeps a ``_BETA`` angle and a
    ``_COMPOSITE`` stack meaning what they did. A prism's repeated corner
    (N4 = N3, N8 = N7) stays where the element expects it.
    """
    n = np.asarray(conn, dtype=np.int64)
    out = n.copy()
    for face in (slice(0, 4), slice(4, 8)):
        order = _shell_flip_order(n[:, face])[:, :4]
        out[:, face] = _permute(n[:, face], order)
    return out


def flip_solid(conn: np.ndarray) -> np.ndarray:
    """Reverse solid connectivity to restore a positive Jacobian after reflection.

    Operates on a whole ``(M, 8)`` connectivity block. A tet (<=4 unique non-zero
    nodes, stored as a degenerate hex) swaps ``n2`` <-> ``n3``; a hex reverses each
    face ring → ``[n4,n3,n2,n1, n8,n7,n6,n5]``.

    A block of the two-card layout with N9 / N10 is ``(M, 10)``: its rows with
    either of them set are 10-node tets, whose corner swap ``n2`` <-> ``n3`` also
    swaps the mid-edge nodes that lay on the edges it exchanged (Manual Vol. I R16,
    Figure 19-31: n5 = 1-2, n6 = 2-3, n7 = 3-1, n8 = 2-4, n9 = 3-4, n10 = 1-4).
    Other rows take the 8-node rule.
    """
    n = np.asarray(conn, dtype=np.int64)
    if n.shape[1] > 8:
        quadratic = (n[:, 8:] != 0).any(axis=1)
        out = np.zeros_like(n)
        out[:, :8] = flip_solid(n[:, :8])
        if quadratic.any():
            q = n[quadratic]
            # corners 1,3,2,4; the mids follow their edges: 5<->7, 8<->9, 6 and 10 stay
            out[quadratic] = q[:, [0, 2, 1, 3, 6, 5, 4, 8, 7, 9]]
        return out
    s = np.sort(n, axis=1)
    distinct = 1 + (np.diff(s, axis=1) != 0).sum(axis=1)
    tet = (distinct - (s[:, 0] == 0)) <= 4
    out = n.copy()
    if tet.any():
        # The corners are the distinct non-zero nodes in the order they first
        # appear -- whichever positions repeat: N1 N2 N3 N4 N4 N4 N4 N4, or
        # N1 N2 N3 N3 N4 N4 N4 N4 as some pre-processors write it, whose
        # position 4 is a repeat of N3 (taking it for the fourth corner lost
        # N4). [A,B,C,D] -> [A,C,B,D,D,D,D,D].
        t = n[tet]
        repeats = t[:, :, None] == t[:, None, :]
        first = ~(repeats & np.triu(np.ones((t.shape[1],) * 2, dtype=bool), 1)).any(axis=1)
        first &= t != 0
        rank = np.cumsum(first, axis=1)                  # 1.. at each first sight
        corners = np.zeros((len(t), 4), dtype=t.dtype)
        rows, cols = np.nonzero(first & (rank <= 4))
        corners[rows, rank[rows, cols] - 1] = t[rows, cols]
        # fewer than four distinct nodes (a degenerate element): the last repeats
        for k in range(1, 4):
            corners[:, k] = np.where(corners[:, k] == 0, corners[:, k - 1], corners[:, k])
        out[tet, 0] = corners[:, 0]
        out[tet, 1] = corners[:, 2]
        out[tet, 2] = corners[:, 1]
        out[tet, 3:8] = corners[:, 3][:, None]
    hexa = ~tet
    if hexa.any():                                   # hex ring reversal
        out[hexa, 0:4] = n[hexa][:, 3::-1]
        out[hexa, 4:8] = n[hexa][:, 7:3:-1]
    return out


#: The six edges of a tetrahedron, as corner pairs.
_TET_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))

#: Keast's degree-3 rule on the reference tetrahedron (volume 1/6): the centroid
#: with weight -2/15, and the four points of barycentric (1/2, 1/6, 1/6, 1/6)
#: with 3/40 each.
_KEAST3 = (np.array([[0.25] * 4] + [[0.5 if i == j else 1.0 / 6.0 for i in range(4)]
                                     for j in range(4)]),
           np.array([-2.0 / 15.0] + [3.0 / 40.0] * 4))


def _tet10_volumes(pts: np.ndarray) -> np.ndarray:
    """Volumes of ten-node tetrahedra, ``pts`` ``(M, 10, 3)`` (corners first).

    The volume of the quadratic map is the integral of its Jacobian
    determinant, a cubic in the barycentric coordinates: Keast's degree-3 rule
    is exact for it. The mid-edge nodes are matched to the edges by geometry
    (the nearest edge midpoint, see :meth:`Geometry.solid_volumes`).
    """
    import logging

    corner, mids = pts[:, :4], pts[:, 4:]
    centres = np.stack([0.5 * (corner[:, a] + corner[:, b]) for a, b in _TET_EDGES],
                       axis=1)                                     # (M, 6, 3)
    dist = np.linalg.norm(mids[:, :, None, :] - centres[:, None, :, :], axis=3)
    edge_of = dist.argmin(axis=2)                                  # mid -> edge
    good = (np.sort(edge_of, axis=1) == np.arange(6)).all(axis=1)
    volumes = _tet_volumes(corner)
    if not good.all():
        logging.getLogger(__name__).warning(
            "%d ten-node tet(s) whose mid-edge nodes do not sit one on each edge: "
            "their corners' volume is taken", int((~good).sum()))
    if not good.any():
        return volumes
    # mid node on edge e, in edge order
    order = np.argsort(edge_of[good], axis=1)
    on_edge = np.take_along_axis(mids[good], order[:, :, None], axis=1)
    x = np.concatenate([corner[good], on_edge], axis=1)            # (G, 10, 3)
    # d(barycentric L1..L4)/d(xi, eta, zeta), L1 = 1 - xi - eta - zeta
    dl = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                   [0.0, 0.0, 1.0]])
    points, weights = _KEAST3
    total = np.zeros(len(x))
    for lam, w in zip(points, weights, strict=True):
        grad = np.empty((10, 3))
        for i in range(4):                                         # L(2L - 1)
            grad[i] = (4.0 * lam[i] - 1.0) * dl[i]
        for k, (a, b) in enumerate(_TET_EDGES):                    # 4 La Lb
            grad[4 + k] = 4.0 * (lam[a] * dl[b] + lam[b] * dl[a])
        jac = np.einsum("mnd,nk->mdk", x, grad)
        total += w * np.linalg.det(jac)
    volumes[good] = np.abs(total)
    return volumes


def _refuse_taken(what: str, new_ids, taken, id_offset) -> None:
    """Raise if any of ``new_ids`` is in ``taken`` or repeats -- before a mirrored
    copy changes anything."""
    new_ids = np.asarray(new_ids, dtype=np.int64)
    if not len(new_ids):
        return
    hit = new_ids[in_sorted(new_ids, sorted_unique(np.asarray(taken, dtype=np.int64)))]
    if not len(hit):
        ordered = np.sort(new_ids)
        repeat = ordered[1:][ordered[1:] == ordered[:-1]]
        if not len(repeat):
            return
        hit = repeat
    how = (f"id_offset={id_offset}" if id_offset is not None
           else "the ids the copies were given")
    raise ValueError(
        f"mirror: {what} id {int(hit[0])} of the copy is taken already "
        f"({len(hit)} such id(s), from {how}); nothing was changed -- pass an "
        f"id_offset past the model's highest id")


def _grown(body, new: dict):
    """``body`` with the rows ``new`` (``{column: values}``) appended."""
    from ..core.table import TableBody

    columns = {name: np.concatenate([col, np.asarray(new[name], dtype=col.dtype)])
               for name, col in body.columns.items()}
    n = len(next(iter(new.values()))) if new else 0
    return TableBody(body.fields, columns, len(body) + n)


def _mirrored_option_rows(kw, conn, rows, ax: int, remap, copy: bool):
    """``(attr, table, {column: values})`` for the mirror images of ``rows``.

    What each option card of an element block holds once its element is
    reflected across the plane normal to axis ``ax``: nodal values permuted
    with the flipped winding, global vectors with that component negated,
    node ids through ``remap``, and everything else -- angles, offsets along
    the (flipped, so mirrored) normal, sections, ids of other kinds -- as it
    was. ``conn`` is the rows' original connectivity. Shared by the in-place
    mirror, which writes the values back over the rows, and the duplicate
    (``copy``), which appends them.
    """
    letter = "xyz"[ax]

    def taken(body):
        return {name: np.asarray(col)[rows] for name, col in body.columns.items()}

    if isinstance(kw, ElementShellKeyword):
        for attr, body in kw.option_tables().items():
            new = taken(body)
            if attr == "thickness":
                thick = np.column_stack([new[f"thic{i}"] for i in range(1, 5)])
                thick = flip_shell_nodal(conn, thick)
                new.update({f"thic{i}": thick[:, i - 1] for i in range(1, 5)})
            elif attr == "thickness_midside":
                thick = np.column_stack([new[f"thic{i}"] for i in range(5, 9)])
                thick = flip_shell_midside(conn, thick)
                new.update({f"thic{i}": thick[:, i - 5] for i in range(5, 9)})
            elif attr == "scalar_nodes" and copy:
                # A copy needs scalar nodes of its own; 0 has LS-DYNA create them.
                new.update({f"ns{i}": np.zeros(len(rows), dtype=np.int64)
                            for i in range(1, 5)})
            yield attr, body, new
    elif isinstance(kw, ElementBeamKeyword):
        for _option, attr, _fields in kw.option_cards:
            body = getattr(kw, attr)
            new = taken(body)
            if attr == "offset":
                for end in (1, 2):
                    new[f"w{letter}{end}"] = -np.asarray(new[f"w{letter}{end}"])
            elif attr == "orientation":
                new[f"v{letter}"] = -np.asarray(new[f"v{letter}"])
            elif attr == "elbow":
                new["mn"] = remap(np.asarray(new["mn"], dtype=np.int64))
            yield attr, body, new
    elif isinstance(kw, ElementSolidKeyword) and (kw.ortho is not None
                                                  or kw.scalar_nodes is not None):
        if kw.scalar_nodes is not None:
            new = taken(kw.scalar_nodes)
            if copy:                # a copy needs scalar nodes of its own
                new.update({f"ns{i}": np.zeros(len(rows), dtype=np.int64) for i in range(1, 9)})
            yield "scalar_nodes", kw.scalar_nodes, new
        if kw.ortho is None:
            return
        new = taken(kw.ortho)
        # A2 = A3 = 0 makes A1 the angle BETA, which stays as it is (the thick
        # shell's BETA does too); otherwise a and v are global vectors.
        vector = (np.asarray(new["a2"]) != 0) | (np.asarray(new["a3"]) != 0)
        a = np.asarray(new[f"a{ax + 1}"])
        new[f"a{ax + 1}"] = np.where(vector, -a, a)
        new[f"d{ax + 1}"] = -np.asarray(new[f"d{ax + 1}"])
        yield "ortho", kw.ortho, new
    elif isinstance(kw, ElementTshellKeyword) and getattr(kw, "beta", None) is not None:
        yield "beta", kw.beta, taken(kw.beta)
    elif isinstance(kw, ElementDiscreteKeyword) and kw.lco is not None:
        yield "lco", kw.lco, taken(kw.lco)          # curves: nothing to reflect


# 5-tetrahedron decomposition of a hexahedron (0-based node indices).
_HEX_TETS = ((0, 1, 3, 4), (1, 2, 3, 6), (1, 4, 5, 6), (3, 4, 6, 7), (1, 3, 4, 6))


def _tet_volumes(points: np.ndarray) -> np.ndarray:
    """Volumes of ``M`` tetrahedra given vertices of shape ``(M, 4, 3)``."""
    v1 = points[:, 1] - points[:, 0]
    v2 = points[:, 2] - points[:, 0]
    v3 = points[:, 3] - points[:, 0]
    return np.abs(np.einsum("ij,ij->i", v1, np.cross(v2, v3))) / 6.0


def _hex_volumes(points: np.ndarray) -> np.ndarray:
    """Volumes of ``M`` hexahedra ``(M, 8, 3)`` via the 5-tet decomposition."""
    total = np.zeros(len(points))
    for a, b, c, d in _HEX_TETS:
        v1 = points[:, b] - points[:, a]
        v2 = points[:, c] - points[:, a]
        v3 = points[:, d] - points[:, a]
        total += np.abs(np.einsum("ij,ij->i", v1, np.cross(v2, v3))) / 6.0
    return total


class Geometry:
    """Mesh evaluation and in-place geometric transforms over a deck."""

    def __init__(self, deck: Deck) -> None:
        self.deck = deck
        self.graph = deck.graph

    # -- node access ------------------------------------------------------
    def _node_keywords(self) -> list[NodeKeyword]:
        return [kw for kw in self.deck.keywords if isinstance(kw, NodeKeyword)]

    def node_ids(self) -> np.ndarray:
        """All node ids in the deck as a single array."""
        parts = [kw.ids for kw in self._node_keywords()]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

    def _apply(self, fn, node_ids) -> None:
        """Apply ``fn: (M,3)->(M,3)`` to selected nodes (all if ``node_ids`` None)."""
        wanted = None if node_ids is None else sorted_unique(node_ids)
        contains = None if wanted is None else membership(wanted)
        for kw in self._node_keywords():
            if not len(kw.table):
                continue
            xyz = kw.coordinates
            if wanted is None:
                kw.set_coordinates(fn(xyz))
            else:
                mask = contains(np.asarray(kw.ids))
                if mask.any():
                    xyz[mask] = fn(xyz[mask])
                    kw.set_coordinates(xyz)

    #: The global vectors an element block may carry, by keyword class:
    #: ``(attribute, (component names, ...))`` per option table.
    _VECTOR_CARDS = (
        (ElementSolidKeyword, (("ortho", (("a1", "a2", "a3"), ("d1", "d2", "d3"))),)),
        (ElementBeamKeyword, (("offset", (("wx1", "wy1", "wz1"), ("wx2", "wy2", "wz2"))),
                              ("orientation", (("vx", "vy", "vz"),)))),
    )

    def _vector_rows(self, linear: np.ndarray, node_ids) -> list:
        """What :meth:`_turn_vectors` will turn: ``(keyword, attribute, groups,
        rows)`` per option table, for the elements whose (non-zero) nodes all move
        -- as :meth:`mirror` decides it.

        Asked *before* the nodes move, so a vector it cannot turn -- a component
        given as a ``&PARAMETER`` -- refuses the whole step (``ValueError``)
        instead of leaving the nodes moved and the vectors not.
        """
        if np.array_equal(linear, np.eye(3)):
            return []
        selected = None
        plan = []
        for kw in self.deck.keywords:
            cards = next((cards for cls, cards in self._VECTOR_CARDS
                          if isinstance(kw, cls)), ())
            cards = [(attr, groups) for attr, groups in cards
                     if getattr(kw, attr, None) is not None]
            if not cards or not len(kw.table):
                continue
            if node_ids is None:
                rows = np.arange(len(kw.table))
            else:
                if selected is None:
                    selected = sorted_unique(node_ids)
                conn = np.asarray(kw.connectivity)
                rows = np.flatnonzero((in_sorted(conn, selected) | (conn == 0)).all(axis=1)
                                      & (conn != 0).any(axis=1))
                if not len(rows):
                    continue
            for attr, groups in cards:
                body = getattr(kw, attr)
                for names in groups:
                    for name in names:
                        col = body.column(name)
                        if not np.issubdtype(col.dtype, np.number):
                            ref = next(v for v in col[rows] if not isinstance(v, (int, float)))
                            raise ValueError(
                                f"{kw.name}: {name.upper()} is {getattr(ref, 'raw', ref)!r}, "
                                "a parameter -- its vector cannot be turned with the nodes; "
                                "nothing was moved")
                plan.append((kw, attr, groups, rows))
        return plan

    @staticmethod
    def _turn_vectors(linear: np.ndarray, plan: list, saved: list | None = None) -> int:
        """Apply ``linear`` (3x3) to the global vectors :meth:`_vector_rows` found.

        A beam's ``_OFFSET`` (one vector per end) and ``_ORIENTATION`` vector and a
        solid's ``_ORTHO`` vectors *a* and *v* are global components, so they turn
        with the nodes. A BETA angle (A2 = A3 = 0) is relative to the element and
        stays; a vector turned exactly onto the x axis gets a tiny A2, or it
        would read back as a BETA.

        Returns the number of option tables' rows turned (a beam with both cards
        counts twice). The tables replaced go to ``saved`` as ``(keyword,
        attribute, table)``, which is how a caller takes the step back.
        """
        from ..core.table import TableBody

        turned = 0
        for kw, attr, groups, rows in plan:
            body = getattr(kw, attr)
            columns = dict(body.columns)
            for names in groups:
                vec = np.column_stack([columns[n][rows] for n in names])
                beta = np.zeros(len(rows), dtype=bool)
                if names[0] == "a1":
                    beta = (vec[:, 1] == 0) & (vec[:, 2] == 0)
                out = np.where(beta[:, None], vec, vec @ linear.T)
                if names[0] == "a1":
                    onto_x = ~beta & (out[:, 1] == 0) & (out[:, 2] == 0)
                    out[onto_x, 1] = 1e-12 * np.abs(out[onto_x, 0])
                for i, n in enumerate(names):
                    col = columns[n].copy()
                    col[rows] = out[:, i]
                    columns[n] = col
            if saved is not None:
                saved.append((kw, attr, body))
            setattr(kw, attr, TableBody(body.fields, columns, len(body)))
            turned += len(rows)
        return turned

    # -- transforms -------------------------------------------------------
    def translate(self, offset, node_ids=None) -> None:
        """Translate selected nodes by ``offset`` (a 3-vector).

        Without ``node_ids`` the whole model moves, and the PRIMER tree with it
        (:func:`~.primer.move_tree`); with them only those nodes move and the
        tree stays -- the caller moved part of the model, and the positioner does
        its own bookkeeping.
        """
        offset = np.asarray(offset, dtype=np.float64)
        self._apply(lambda p: p + offset, node_ids)
        if node_ids is None:
            move_tree(self.deck, np.eye(3), offset)

    def scale(self, factor, center=(0.0, 0.0, 0.0), node_ids=None) -> None:
        """Scale selected nodes about ``center`` (scalar or per-axis factor).

        The global vectors elements carry (beam ``_OFFSET`` / ``_ORIENTATION``,
        solid ``_ORTHO``) are scaled along, which turns them when the factors
        differ per axis. Without ``node_ids`` the PRIMER tree is scaled with the
        model (:func:`~.primer.move_tree`); with them it stays.
        """
        factor = np.asarray(factor, dtype=np.float64)
        center = np.asarray(center, dtype=np.float64)
        linear = np.diag(np.broadcast_to(factor, 3))
        plan = self._vector_rows(linear, node_ids)
        self._apply(lambda p: (p - center) * factor + center, node_ids)
        self._turn_vectors(linear, plan)
        if node_ids is None:
            move_tree(self.deck, linear, center - linear @ center)

    def rotate(self, angle=None, axis=None, matrix=None, center=(0.0, 0.0, 0.0),
               node_ids=None) -> None:
        """Rotate selected nodes about ``center`` by a 3x3 matrix or axis+angle.

        The global vectors elements carry (beam ``_OFFSET`` / ``_ORIENTATION``,
        solid ``_ORTHO``) turn with them. Without ``node_ids`` the PRIMER tree
        turns with the model (:func:`~.primer.move_tree`); with them it stays.
        """
        if matrix is None and not np.isfinite(angle):
            # Not in rotation_matrix: orientation.rotation builds a matrix from a
            # NaN entry on purpose and has orient() refuse it, naming the entry.
            raise ValueError(f"rotation angle is NaN or infinite: {angle}")
        rot = np.asarray(matrix, dtype=np.float64) if matrix is not None \
            else rotation_matrix(axis, angle)
        center = np.asarray(center, dtype=np.float64)
        plan = self._vector_rows(rot, node_ids)
        self._apply(lambda p: (p - center) @ rot.T + center, node_ids)
        self._turn_vectors(rot, plan)
        if node_ids is None:
            move_tree(self.deck, rot, center - rot @ center)

    def transform(self, matrix, node_ids=None, *, saved: list | None = None) -> int:
        """Apply a general 4x4 affine transform to selected nodes.

        Its 3x3 part also acts on the global vectors elements carry (beam
        ``_OFFSET`` / ``_ORIENTATION``, solid ``_ORTHO``); returns how many such
        rows it turned, and ``saved`` collects the tables they replaced (see
        :meth:`_turn_vectors`). A vector given as a ``&PARAMETER`` cannot be
        turned: ``ValueError``, before anything moved.

        Without ``node_ids`` the whole model moves and the PRIMER tree with it
        (:func:`~.primer.move_tree`); with them it stays, as the caller moved
        only part of the model.
        """
        m = np.asarray(matrix, dtype=np.float64)
        plan = self._vector_rows(m[:3, :3], node_ids)
        self._apply(lambda p: p @ m[:3, :3].T + m[:3, 3], node_ids)
        turned = self._turn_vectors(m[:3, :3], plan, saved)
        if node_ids is None:
            move_tree(self.deck, m[:3, :3], m[:3, 3])
        return turned

    def mirror(self, axis: str, plane: float = 0.0, node_ids=None,
               keep_original: bool = False, id_offset: int | None = None,
               merge_tol: float = 1e-6) -> None:
        """Mirror selected nodes across a coordinate plane, flipping element winding.

        Reflects the coordinates about the plane ``<axis> = plane`` (``axis`` is
        ``"x"`` / ``"y"`` / ``"z"``, the axis normal to the plane) **and** reverses
        the connectivity of the reflected shell and solid elements so their normals
        / Jacobians stay valid -- the difference between this and a plain ``scale``
        by ``-1``. Thick shells flip face by face, mid-side nodes follow their
        edges, and what the option cards hold follows the geometry: nodal
        thicknesses are permuted with their nodes, and a beam's OFFSET and
        ORIENTATION vectors -- global components -- are reflected.

        ``keep_original`` chooses what happens to the source mesh:

        * ``False`` (default) -- transform in place; node and element ids are
          unchanged (the original geometry is *replaced* by its mirror image).
        * ``True`` -- keep the originals and add a reflected *duplicate*: the
          selected nodes and their shell/solid/beam/mass/discrete elements are
          copied with ids offset by ``id_offset`` (nodes within ``merge_tol`` of
          the plane are shared, not duplicated), giving a symmetric mesh. Without
          ``id_offset`` the copies take new ids the way an added item does
          (:class:`~.labels.IdAllocator`): inside the label range of the file
          they are added to (``$PR_MIN_LABEL`` ...), and where that file has
          none, the originals' ids + 100 000 000 as before. A
          copied shell's ``_DOF`` scalar nodes are left 0, which LS-DYNA fills
          in; a ``_WARPAGE`` beam's are required and live in ``*NODE_SCALAR``,
          which this cannot copy, so duplicating one raises ``ValueError``
          before anything is changed.

        With ``node_ids`` given, only those nodes are reflected/duplicated and only
        elements whose nodes are all selected are flipped/duplicated. This is a
        geometry-only operation (it does not touch sets, contacts or part cards).

        The PRIMER tree follows an in-place mirror of the whole model (no
        ``node_ids``; :func:`~.primer.move_tree`); it stays with ``node_ids``,
        and with ``keep_original=True``, where the original still stands.
        """
        ax = _AXIS[axis.lower()]
        plane = float(plane)
        if keep_original:
            self._mirror_duplicate(ax, plane, node_ids,
                                   None if id_offset is None else int(id_offset),
                                   float(merge_tol))
            return

        def reflect(p: np.ndarray) -> np.ndarray:
            out = np.array(p, dtype=np.float64)
            out[:, ax] = 2.0 * plane - out[:, ax]
            return out

        self._apply(reflect, node_ids)
        self._flip_elements(node_ids, ax)
        if node_ids is None:
            linear = np.eye(3)
            linear[ax, ax] = -1.0
            shift = np.zeros(3)
            shift[ax] = 2.0 * plane
            move_tree(self.deck, linear, shift)

    def _mirror_duplicate(self, ax, plane, node_ids, id_offset, merge_tol) -> None:
        """Append a reflected copy of the selected nodes/elements (ids +offset)."""
        from ..core.table import TableBody
        from ..keywords.element import ElementMassKeyword

        nids, xyz = self.node_coordinate_table()
        all_nids = nids
        if node_ids is not None:
            keep = np.isin(nids, np.asarray(list(node_ids), dtype=np.int64))
            nids, xyz = nids[keep], xyz[keep]
        if not len(nids):
            return

        for kw in self.deck.keywords:
            if isinstance(kw, ElementBeamKeyword) and getattr(kw, "warpage", None) is not None:
                conn = np.asarray(kw.connectivity)
                if len(conn) and (np.isin(conn, nids) | (conn == 0)).all(axis=1).any():
                    raise ValueError(
                        f"{kw.name}: a mirrored copy of a WARPAGE beam needs scalar "
                        f"nodes of its own (*NODE_SCALAR), which mirror cannot create")

        on_plane = np.abs(xyz[:, ax] - plane) <= merge_tol
        refl = xyz.copy()
        refl[:, ax] = 2.0 * plane - refl[:, ax]
        off = ~on_plane
        allocators = None
        if id_offset is None:
            # ids from the files' label ranges where they have one, else as before
            from .labels import IdAllocators
            allocators = IdAllocators(self.deck)
            node_file = next((kw.source_include for kw in self.deck.keywords
                              if isinstance(kw, NodeKeyword)), None)
            if self.deck.label_range("node", node_file) is None:
                new_ids = np.where(on_plane, nids, nids + _LEGACY_MIRROR_OFFSET)
            else:
                new_ids = nids.copy()
                new_ids[off] = allocators("node", node_file).take(int(off.sum()))
        else:
            new_ids = np.where(on_plane, nids, nids + id_offset)  # on-plane -> shared
        _refuse_taken("node", new_ids[off], all_nids, id_offset)

        order = np.argsort(nids)                                # searchsorted needs asc
        keys = nids[order]
        vals = new_ids[order]
        selected = keys

        def remap(block: np.ndarray) -> np.ndarray:
            pos = np.clip(np.searchsorted(keys, block), 0, len(keys) - 1)
            hit = keys[pos] == block
            return np.where(hit, vals[pos], block)

        flips = {ElementShellKeyword: flip_shell, ElementSolidKeyword: flip_solid,
                 ElementTshellKeyword: flip_tshell}
        etypes = (ElementShellKeyword, ElementSolidKeyword, ElementTshellKeyword,
                  ElementBeamKeyword, ElementMassKeyword, ElementDiscreteKeyword)
        # Every copy is planned -- and its ids checked -- before anything is
        # changed: a copy that took an id already in use (an explicit offset onto
        # the next node, say) made two nodes or elements of one id, apart.
        plans = []
        for kw in list(self.deck.keywords):
            if not isinstance(kw, etypes):
                continue
            conn = np.asarray(kw.connectivity)
            if not len(conn):
                continue
            inside = (in_sorted(conn, selected) | (conn == 0)).all(axis=1)
            if not inside.any():
                continue
            idx = np.nonzero(inside)[0]
            flip = flips.get(type(kw))
            flipped = flip(conn[idx]) if flip is not None else conn[idx]
            mapped = remap(flipped)
            keep = ~(mapped == flipped).all(axis=1)             # drop on-plane elements
            if not keep.any():
                continue
            idx, mapped = idx[keep], mapped[keep]
            old = np.asarray(kw.ids)[idx]
            if allocators is None:
                eids = old + id_offset
            elif self.deck.label_range("element", kw.source_include) is None:
                eids = old + _LEGACY_MIRROR_OFFSET
            else:
                eids = np.asarray(allocators("element", kw.source_include)
                                  .take(len(idx)), dtype=np.int64)
            plans.append((kw, conn, idx, mapped, eids))
        # element ids are unique per family (a shell and a solid may share one)
        for family in {type(kw) for kw, *_ in plans}:
            taken = [np.asarray(k.ids) for k in self.deck.keywords
                     if type(k) is family and len(k.table)]
            new = np.concatenate([e for kw, *_r, e in plans if type(kw) is family])
            _refuse_taken(f"{family.__name__} element", new,
                          np.concatenate(taken) if taken else np.zeros(0, np.int64),
                          id_offset)

        if off.any():
            self.deck._append_node_columns(new_ids[off], refl[off, 0], refl[off, 1],
                                           refl[off, 2])
        for kw, conn, idx, mapped, eids in plans:
            node_fields = kw.NODE_FIELDS
            eid_name = kw.FIELDS[0].name
            new_cols = {}
            for f in kw.FIELDS:
                if f.name == eid_name:
                    new_cols[f.name] = eids
                elif f.name in node_fields:
                    new_cols[f.name] = mapped[:, node_fields.index(f.name)]
                else:
                    new_cols[f.name] = np.asarray(kw.table.column(f.name))[idx]
            merged = {f.name: np.concatenate(
                [kw.table.columns[f.name],
                 np.asarray(new_cols[f.name], dtype=kw.table.columns[f.name].dtype)])
                for f in kw.FIELDS}
            grew_from = len(kw.table)
            kw.table = TableBody(kw.FIELDS, merged, grew_from + len(idx))
            for attr, body, new in _mirrored_option_rows(kw, conn[idx], idx, ax, remap,
                                                         copy=True):
                setattr(kw, attr, _grown(body, new))
            if getattr(kw, "plies", None) is not None:
                # A mirrored copy keeps its stack in order: the flipped winding
                # points its normal at the mirror image of the original's, so
                # the bottom ply is still at the bottom. The angles go as they
                # are, like the _THICKNESS BETA.
                kw.append_plies(idx)
            # The rows went straight into the block, so the deck's own element
            # bookkeeping never saw them.
            self.deck._rows_appended(kw, grew_from)

    def _flip_elements(self, node_ids, ax: int) -> None:
        """Reverse shell/thick-shell/solid winding for the reflected elements, and
        carry their option cards along (in place)."""
        from ..core.table import TableBody

        flips = {ElementShellKeyword: flip_shell, ElementSolidKeyword: flip_solid,
                 ElementTshellKeyword: flip_tshell}
        selected = (None if node_ids is None
                    else sorted_unique(np.asarray(list(node_ids), dtype=np.int64)))
        for kw in self.deck.keywords:
            flip = flips.get(type(kw))
            if flip is None and not isinstance(kw, ElementBeamKeyword):
                continue
            conn = np.asarray(kw.connectivity)
            if not len(conn):
                continue
            if selected is None:                # whole block (the common full mirror)
                mask = np.ones(len(conn), dtype=bool)
            else:  # flip only elements whose (non-zero) nodes were all reflected
                mask = (in_sorted(conn, selected) | (conn == 0)).all(axis=1)
                if not mask.any():
                    continue
            if flip is not None:
                new_conn = conn.copy()
                new_conn[mask] = flip(conn[mask])
                cols = {f.name: kw.table.columns[f.name] for f in kw.FIELDS}
                for i, name in enumerate(kw.NODE_FIELDS):
                    cols[name] = new_conn[:, i].astype(kw.table.columns[name].dtype)
                kw.table = TableBody(kw.FIELDS, cols, len(kw.table))
            rows = np.flatnonzero(mask)
            # The nodes themselves were reflected in place: nothing to remap.
            for attr, body, new in _mirrored_option_rows(kw, conn[rows], rows, ax,
                                                         remap=lambda ids: ids,
                                                         copy=False):
                columns = {name: col.copy() for name, col in body.columns.items()}
                for name, values in new.items():
                    columns[name][rows] = np.asarray(values, dtype=columns[name].dtype)
                setattr(kw, attr, TableBody(body.fields, columns, len(body)))
        self.deck._graphs_changed("connectivity")   # winding only, no id moved

    def node_coordinate_table(self) -> tuple[np.ndarray, np.ndarray]:
        """All node ids and coordinates as ``(N,)`` int and ``(N, 3)`` float arrays."""
        kws = [kw for kw in self._node_keywords() if len(kw.table)]
        if not kws:
            return np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.float64)
        ids = np.concatenate([kw.ids for kw in kws])
        xyz = np.concatenate([kw.coordinates for kw in kws])
        return ids, xyz

    def coordinates_of(self, node_ids, *, missing: str = "raise"):
        """The ``(M, 3)`` coordinates of ``node_ids``, in the order given.

        The bulk **read** counterpart of :meth:`overlay`: one vectorised lookup
        instead of a Python loop over :meth:`.ModelGraph.node_coordinates` (~12x
        faster on 100k nodes, and it is the shape most callers actually want).

        Parameters
        ----------
        node_ids : array_like of int
            The ids to look up, in the order the result should have.
        missing : {'raise', 'nan', 'mask'}
            What to do about ids the deck has no ``*NODE`` for: ``'raise'``
            (default) raises :class:`KeyError`; ``'nan'`` fills their rows with
            ``NaN``; ``'mask'`` returns ``(coords, found)`` with a ``(M,)`` boolean
            mask, the NaN rows flagged ``False``.

        Examples
        --------
        >>> from HBMToolbox.DynaParser import Deck
        >>> deck = Deck()
        >>> _ = deck.add_nodes({1: [0, 0, 0], 2: [1, 0, 0], 3: [1, 1, 0]})
        >>> deck.geometry.coordinates_of([3, 1]).tolist()
        [[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
        """
        if missing not in ("raise", "nan", "mask"):
            raise ValueError(f"missing must be 'raise', 'nan' or 'mask', got {missing!r}")
        wanted = np.asarray(node_ids, dtype=np.int64).ravel()
        out = np.full((len(wanted), 3), np.nan, dtype=np.float64)
        found = np.zeros(len(wanted), dtype=bool)
        if len(wanted):
            # The ids asked for are sorted and each *NODE block's ids looked up in
            # them, not the model's sorted to look the few up in: on a body model
            # (two million nodes in a hundred blocks) sorting those was 0.12 s a
            # call, and a drag, Node Edit's click or an orient asks several times.
            # The answer is the same: an id in two blocks has the first block's.
            unique = sorted_unique(wanted)
            xyz = np.full((len(unique), 3), np.nan, dtype=np.float64)
            have = np.zeros(len(unique), dtype=bool)
            for kw in self._node_keywords():
                if not len(kw.table):
                    continue
                nid = kw.ids
                pos = np.minimum(np.searchsorted(unique, nid), len(unique) - 1)
                rows = np.flatnonzero(unique[pos] == nid)
                if not len(rows):
                    continue
                at = pos[rows]
                first = np.ones(len(at), dtype=bool)  # an id twice in one block: its first row
                if len(at) > 1:
                    order = np.argsort(at, kind="stable")
                    repeat = np.zeros(len(at), dtype=bool)
                    repeat[order[1:]] = at[order[1:]] == at[order[:-1]]
                    first = ~repeat
                take = first & ~have[at]               # an earlier block has it already
                rows, at = rows[take], at[take]
                if not len(rows):
                    continue
                cols = kw.table.columns
                for axis, name in enumerate(("x", "y", "z")):
                    xyz[at, axis] = np.asarray(cols[name], dtype=np.float64)[rows]
                have[at] = True
            index = np.searchsorted(unique, wanted)
            found = have[index]
            out[found] = xyz[index[found]]

        if missing == "mask":
            return out, found
        if missing == "raise" and not found.all():
            absent = wanted[~found]
            raise KeyError(
                f"{len(absent)} node id(s) have no coordinates in the deck: "
                f"{absent[:10].tolist()}{' ...' if len(absent) > 10 else ''}")
        return out

    def overlay(self, ids, xyz=None, node_ids=None) -> int:
        """Overwrite nodal coordinates from another coordinate set, matched by node id.

        Stamps a deformed state from elsewhere onto this model: only nodes present in
        both this deck and the source are moved. Fully vectorised (no per-node Python
        loop), so it scales to large models. Returns the number of nodes moved.

        Call it either with aligned arrays -- ``overlay(ids, xyz)`` where ``ids`` is
        ``(M,)`` and ``xyz`` is ``(M, 3)`` (e.g. from another deck's
        :meth:`node_coordinate_table`) -- or with a mapping --
        ``overlay({node_id: [x, y, z], ...})``. With ``node_ids`` the update is
        further restricted to those ids.
        """
        if xyz is None:                                  # mapping form
            mapping = ids
            ids = np.fromiter((int(k) for k in mapping), dtype=np.int64,
                              count=len(mapping))
            xyz = (np.array(list(mapping.values()), dtype=np.float64).reshape(-1, 3)
                   if mapping else np.empty((0, 3), dtype=np.float64))
        else:
            ids = np.asarray(ids, dtype=np.int64).ravel()
            xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        if node_ids is not None:
            keep = np.isin(ids, np.fromiter((int(n) for n in node_ids), dtype=np.int64))
            ids, xyz = ids[keep], xyz[keep]
        if not len(ids):
            return 0
        order = np.argsort(ids, kind="stable")           # for searchsorted lookup
        ids, xyz = ids[order], xyz[order]

        moved = 0
        for kw in self._node_keywords():
            if not len(kw.table):
                continue
            nid = kw.ids
            pos = np.clip(np.searchsorted(ids, nid), 0, len(ids) - 1)
            found = ids[pos] == nid
            if found.any():
                coords = kw.coordinates
                coords[found] = xyz[pos[found]]
                kw.set_coordinates(coords)
                moved += int(found.sum())
        return moved

    # -- derived quantities ----------------------------------------------
    def _points(self, node_ids: list[int]) -> np.ndarray:
        return self.coordinates_of(node_ids)

    def element_centroid(self, eid: int) -> np.ndarray:
        """Centroid (mean of node coordinates) of element ``eid``."""
        return self._points(self.graph.element_nodes(eid)).mean(axis=0)

    def shell_area(self, eid: int) -> float:
        """Area of a triangular or quadrilateral shell element.

        One element of :meth:`shell_areas`, which is the one to call for more
        than a few: each call here looks the whole node table up again.
        """
        return float(self.shell_areas([eid])[0])

    def shell_areas(self, eids) -> np.ndarray:
        """Areas of many shell elements at once, aligned to ``eids``.

        From the four corner nodes ``n1..n4`` -- the midside nodes of an 8-node
        shell are not corners -- as half the magnitude of the cross product of
        the diagonals. A triangle is written with ``n4 = n3`` (or ``n4`` left
        zero), and the same formula then gives its area exactly, so the two
        shapes need no separate path.
        """
        conn = self._gather_connectivity(eids, "shell", 4)
        if not len(conn):
            return np.zeros(0)
        conn[:, 3] = np.where(conn[:, 3] == 0, conn[:, 2], conn[:, 3])
        pts = self._node_points(conn)
        return 0.5 * np.linalg.norm(
            np.cross(pts[:, 2] - pts[:, 0], pts[:, 3] - pts[:, 1]), axis=1)

    def solid_volume(self, eid: int) -> float:
        """Volume of one solid element; see :meth:`solid_volumes` for the
        shapes, and for more than a few elements."""
        return float(self.solid_volumes([eid])[0])

    def _gather_connectivity(self, eids, kind: str, width: int) -> np.ndarray:
        """``(len(eids), width)`` node ids of the elements ``eids`` of *kind*.

        Row by row out of each element keyword (``rows_connectivity``) rather
        than through ``connectivity``, which builds the keyword's whole
        ``(N, k)`` block -- a hundred megabytes on a million solids -- to take
        a few rows of it.
        """
        eids = np.asarray([int(e) for e in eids], dtype=np.int64)
        conn = np.zeros((len(eids), width), dtype=np.int64)
        blocks, block, row = self.graph._element_loc.locate(kind, eids)
        missing = np.flatnonzero(block < 0)
        if len(missing):
            raise KeyError((kind, int(eids[missing[0]])))
        for b in sorted_unique(block).tolist():
            at = np.flatnonzero(block == b)
            got = blocks[b].rows_connectivity(row[at])[:, :width]
            conn[at, :got.shape[1]] = got          # a narrower block: the rest 0
        return conn

    def _node_points(self, conn: np.ndarray) -> np.ndarray:
        """Coordinates of every node id in *conn*, shaped ``conn.shape + (3,)``.

        One lookup for the lot. Indexing with ``order[pos]`` and not
        ``node_xyz[order][pos]``: the latter permutes the whole model's
        coordinate table into a fresh array before taking the few rows wanted,
        which on a human model is tens of megabytes copied per call -- and this
        is called per state in a CSDM sweep. An undefined node id would
        otherwise land on a neighbour's coordinates and quietly produce a wrong
        answer, so it raises.
        """
        node_ids, node_xyz = self._node_table()
        flat = conn.reshape(-1)
        if not len(node_ids):
            raise ValueError("the deck has no *NODE, so no element geometry is defined")
        order = np.argsort(node_ids)
        pos = np.clip(np.searchsorted(node_ids[order], flat), 0, len(node_ids) - 1)
        rows = order[pos]
        missing = node_ids[rows] != flat
        if missing.any():
            raise KeyError(
                f"element connectivity references {int(missing.sum())} node id(s) "
                f"with no *NODE definition (e.g. {int(flat[missing][0])})")
        return node_xyz[rows].reshape(conn.shape + (3,))

    def solid_volumes(self, eids) -> np.ndarray:
        """Volumes of many solid elements at once (vectorised, fast).

        LS-DYNA writes every solid as eight nodes and a lower-order shape as a
        hexahedron with repeated nodes, so the shape is read off how many of the
        eight are distinct:

        * **4** -- a tetrahedron, whichever positions repeat
          (``N1 N2 N3 N4 N4 N4 N4 N4`` as LS-DYNA writes it, or
          ``N1 N2 N3 N3 N4 N4 N4 N4`` as some pre-processors do): its four
          distinct nodes, in the order they first appear.
        * **5** -- a pyramid (``N1 N2 N3 N4 N5 N5 N5 N5``), **6** -- a pentahedron
          (``N1 N2 N3 N4 N5 N5 N6 N6``, or ``N1 N2 N3 N3 N4 N5 N6 N6``), and
          **8** -- a hexahedron: the hexahedron's 5-tetrahedron decomposition,
          in which the collapsed corners make some pieces vanish and the rest
          tile the pyramid or prism exactly.

        A **ten-node tetrahedron** (N9 / N10 set, the two-card layout) is
        integrated over its quadratic geometry, so a curved edge counts: the
        Jacobian of the quadratic map is a cubic, which a degree-3 rule
        integrates exactly (a straight-edged one gives its corners' volume). Each
        mid-edge node is put on the edge whose midpoint is nearest to it, so the
        result does not hang on a mid-node numbering; where that is no one-to-one
        assignment (a mesh too distorted to tell), the four corners' volume is
        taken -- an approximation, said in a warning.

        Any other count is not a shape LS-DYNA defines, and raises rather than
        returning a volume nobody could say the meaning of. A tetrahedron cannot
        go through the decomposition: with four corners collapsed onto one,
        every piece of it vanishes.

        The pyramid and the pentahedron used to raise, for the whole selection:
        one wedge anywhere in a brain mesh took CSDM down with it. The result is
        aligned to ``eids``.
        """
        eids = [int(e) for e in eids]
        if not eids:
            return np.zeros(0)
        conn10 = self._gather_connectivity(eids, "solid", 10)
        # A ten-node tet (N9 / N10 set) is told apart before the row is cut to
        # eight: its first eight are four corners and four mid-edge nodes, which
        # read as a hexahedron (a straight unit tet came out 12.5% short).
        quadratic = (conn10[:, 8:] != 0).any(axis=1)
        volumes = np.zeros(len(eids))
        if quadratic.any():
            volumes[quadratic] = _tet10_volumes(self._node_points(conn10[quadratic]))
        if quadratic.all():
            return volumes
        linear = ~quadratic
        conn = conn10[linear, :8]

        pts = self._node_points(conn)

        # Which of the eight positions hold a node not seen earlier in the row:
        # its count is the shape, and for a tetrahedron its positions are the
        # four corners.
        repeats = conn[:, :, None] == conn[:, None, :]          # [i, k, j]
        earlier = np.triu(np.ones((8, 8), dtype=bool), 1)       # k < j
        first = ~(repeats & earlier).any(axis=1)
        n_unique = first.sum(axis=1)
        is_tet = n_unique == 4
        is_hex = np.isin(n_unique, (5, 6, 8))
        if not np.all(is_tet | is_hex):
            bad = int(n_unique[~(is_tet | is_hex)][0])
            raise ValueError(f"unsupported solid with {bad} unique nodes "
                             "(LS-DYNA defines 4, 5, 6 and 8)")

        part = np.zeros(len(conn))
        if is_tet.any():
            corners = np.nonzero(first[is_tet])[1].reshape(-1, 4)
            part[is_tet] = _tet_volumes(
                np.take_along_axis(pts[is_tet], corners[:, :, None], axis=1))
        if is_hex.any():
            part[is_hex] = _hex_volumes(pts[is_hex])
        volumes[linear] = part
        return volumes

    def _node_table(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(ids, coords)`` arrays over all nodes of the deck."""
        ids, coords = [], []
        for kw in self._node_keywords():
            if len(kw.table):
                ids.append(np.asarray(kw.ids))
                coords.append(np.asarray(kw.coordinates))
        if not ids:
            raise ValueError("deck has no nodes")
        return np.concatenate(ids), np.vstack(coords)

    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(min_xyz, max_xyz)`` over all nodes."""
        coords = [kw.coordinates for kw in self._node_keywords() if len(kw.table)]
        if not coords:
            raise ValueError("deck has no nodes")
        allc = np.vstack(coords)
        return allc.min(axis=0), allc.max(axis=0)

    def elements_of_part(self, pid: int) -> list[tuple[_ElementKeyword, int]]:
        """Return ``(keyword, row)`` for every element belonging to part ``pid``."""
        out: list[tuple[_ElementKeyword, int]] = []
        for kw in self.deck.keywords:
            if isinstance(kw, _ElementKeyword) and "pid" in {f.name for f in kw.FIELDS}:
                rows = np.nonzero(kw.table.column("pid") == pid)[0]
                out.extend((kw, int(r)) for r in rows)
        return out

    def element_ids_of_part(self, pid: int) -> np.ndarray:
        """The ids of every element of part ``pid``, as one int64 array.

        The same ids in the same order as ``[kw.ids[row] for kw, row in
        elements_of_part(pid)]`` (keywords in deck order, rows ascending), but
        chosen with a mask on each keyword's ``pid`` column instead of a Python
        tuple and an ``int(...)`` per element -- 205 000 of them for a brain.
        """
        out = []
        for kw in self.deck.keywords:
            if isinstance(kw, _ElementKeyword) and "pid" in {f.name for f in kw.FIELDS}:
                rows = np.nonzero(kw.table.column("pid") == pid)[0]
                if rows.size:
                    out.append(np.asarray(kw.ids)[rows].astype(np.int64, copy=False))
        return np.concatenate(out) if out else np.empty(0, dtype=np.int64)

    def part_mass(self, pid: int) -> float:
        """Approximate mass of part ``pid`` (solids: vol*rho; shells: area*t*rho)."""
        material = self.graph.material_of_part(pid)
        rho = float(material["ro"]) if material is not None and material.get("ro") else 0.0
        section = self.graph.section_of_part(pid)
        thickness = float(section["t1"]) if isinstance(section, SectionShellKeyword) \
            and section.get("t1") else 0.0

        # In bulk, one lookup of the node table for all of them. Element by
        # element, each looked the whole table up again: 80 s for a part of
        # 3 600 solids in a model of a million nodes.
        solids, shells = [], []
        for kw, row in self.elements_of_part(pid):
            if isinstance(kw, ElementSolidKeyword):
                solids.append(int(kw.ids[row]))
            elif isinstance(kw, ElementShellKeyword):
                shells.append(int(kw.ids[row]))
        total = 0.0
        if solids:
            total += float(self.solid_volumes(solids).sum()) * rho
        if shells:
            total += float(self.shell_areas(shells).sum()) * thickness * rho
        return total

    def stats(self) -> dict:
        """Summary mesh statistics."""
        n_nodes = sum(len(kw.table) for kw in self._node_keywords())
        n_elem = sum(len(kw.table) for kw in self.deck.keywords
                     if isinstance(kw, _ElementKeyword))
        out = {"nodes": n_nodes, "elements": n_elem}
        if n_nodes:
            lo, hi = self.bounding_box()
            out["bounding_box"] = (lo.tolist(), hi.tolist())
        return out
