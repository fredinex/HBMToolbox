"""Putting a mesh made from numbers into a deck -- the part the meshers share.

:mod:`.tetmesh.fill` and :mod:`.blockmesh` make points and cells; what it takes to
write them is the same for both and is here: the file they go to, ids from its label
range, a part and section of their own or an existing one that fits, and the deck as
it was when anything goes wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._faces import _compact, _face_keys, _solid_faces, solid_corners


class InsertError(ValueError):
    """The mesh may not go into the deck; the deck is as it was."""


@dataclass
class InsertReport:
    """What was put into the deck."""

    part: int
    section: int | None
    new_part: bool
    node_ids: np.ndarray
    element_ids: np.ndarray
    include: str | None
    notes: list[str] = field(default_factory=list)
    family: str = "solid"
    #: Nodes the deck had already, which the new elements use (``onto=``).
    shared_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def text(self) -> str:
        where = f", in {self.include}" if self.include else ""
        made = (f"new part {self.part} (section {self.section})" if self.new_part
                else f"part {self.part}")
        nodes = f" (ids {_span(self.node_ids)})" if len(self.node_ids) else ""
        if len(self.shared_ids):
            nodes += f", {len(self.shared_ids)} shared with parts it joins"
        lines = [f"{made}: {len(self.element_ids)} {self.family}(s) "
                 f"(ids {_span(self.element_ids)}), "
                 f"{len(self.node_ids)} new node(s){nodes}{where}"]
        return "\n".join(lines + [f"note: {n}" for n in self.notes])


def _span(ids) -> str:
    return f"{int(min(ids))} to {int(max(ids))}"


def as_written(points) -> np.ndarray:
    """``points`` as a ``*NODE`` card holds them: formatted to its columns and read back.

    The standard 16 columns, whatever the file's format: what fits them, the wider
    columns of a long-format file hold exactly too.

    Examples
    --------
    >>> as_written([[1 / 3, 0.5, -1e-20 / 3]]).tolist()
    [[0.33333333333333, 0.5, -3.333333333e-21]]
    """
    from ..DynaParser.core.table import TableBody
    from ..DynaParser.io.formats import format_mode
    from ..DynaParser.keywords.node import NodeKeyword

    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(points):
        return points.copy()
    with format_mode("standard"):
        fields = NodeKeyword.FIELDS[1:4]
        table = TableBody.from_columns(fields, dict(zip("xyz", points.T, strict=True)))
        back = TableBody.parse(fields, table.write(fields))
    return np.column_stack([back.column(c) for c in "xyz"])


def resolve_include(deck, include):
    """The include file ``include`` names (a name, an IncludeFile or None)."""
    from ..DynaParser.model.labels import _resolve_include

    try:
        return _resolve_include(deck, include)
    except KeyError as exc:
        raise InsertError(exc.args[0]) from None


def insert_solids(deck, points, cells, part: int | None = None, *, shared=None,
                  material: int | None = None, title: str | None = None, elform: int = 1,
                  include=None, beside: int | None = None, family: str = "solid",
                  thickness: float | None = None, ids_from=None) -> InsertReport:
    """Write ``cells`` (``(m, 4)`` tets or ``(m, 8)``, indices) over ``points`` -- or, with
    ``family`` ``"shell"``, ``(m, 4)`` shells, a new section with ``thickness``.

    ``shared``: node ids of the first ``len(shared)`` points, which the deck has
    already; the rest are new. ``part``: an existing solid part, or None for a new one
    with ``material``, ``title`` and a section of ``elform``. ``include``: the file it all
    goes to; by default the file of ``part``, else of the part ``beside``. Everything is
    checked before the first change; a failure while writing puts the deck back.
    ``ids_from``: where the new ids begin -- one number for nodes and elements
    alike (``12_000_000``) or ``{"node": ..., "element": ...}``; the lowest free ids from
    there on are taken, ids in use stepped over.
    """
    shared = np.zeros(0, dtype=np.int64) if shared is None else np.asarray(shared, np.int64)
    part = None if part is None else int(part)
    include = check_target(deck, part, material=material, title=title, include=include,
                           beside=beside, family=family)

    starts = id_starts(ids_from)
    undo = _Snapshot(deck)
    try:
        section, new = None, part is None
        if new:
            part, section = _new_part(deck, include, int(material), title, elform, family,
                                      thickness)
        fresh = np.asarray(points, dtype=np.float64)[len(shared):]
        nids = np.asarray(deck.get_new_ids("node", len(fresh), include, start=starts["node"]),
                          dtype=np.int64)
        if len(fresh):
            deck._append_node_columns(nids, *fresh.T, include=include)
        eids = np.asarray(deck.get_new_ids("element", len(cells), include,
                                           start=starts["element"]), dtype=np.int64)
        deck.add_element_arrays(family, eids, np.full(len(eids), part),
                                np.concatenate([shared, nids])[cells], include=include)
    except BaseException:
        undo.restore()
        raise
    return InsertReport(part, section, new, nids, eids, getattr(include, "filename", None),
                        family=family, shared_ids=shared)


def id_starts(ids_from) -> dict:
    """``{"node": start or None, "element": start or None}`` from an ``ids_from`` (None, one
    number for both, or such a dict)."""
    if ids_from is None:
        return {"node": None, "element": None}
    if isinstance(ids_from, dict):
        wrong = set(ids_from) - {"node", "element"}
        if wrong:
            raise InsertError(f"ids_from names node and element starts, not {sorted(wrong)}")
        return {k: None if ids_from.get(k) is None else int(ids_from[k])
                for k in ("node", "element")}
    return {"node": int(ids_from), "element": int(ids_from)}


def check_target(deck, part: int | None, *, material=None, title=None, include=None,
                 beside: int | None = None, family: str = "solid"):
    """Raise :class:`InsertError` if :func:`insert_solids` would refuse this target;
    return the include file it would write to. Worth asking before a long meshing."""
    if part is not None:
        part = int(part)
        if material is not None or title is not None:
            raise InsertError(f"material and title are for a new part; part {part} keeps "
                              "its own")
        _require_family(deck, part, family)
    elif material is None:
        raise InsertError("a new part needs a material: pass the id of one in the deck")
    elif deck.material(int(material)) is None:
        raise InsertError(f"the deck has no material {material}")
    return _target_file(deck, include, part if part is not None else beside)


def _require_family(deck, part: int, wanted: str) -> None:
    if deck.part(part) is None:
        raise InsertError(f"the deck has no part {part}")
    family = deck.part_element_family(part)
    if family != wanted:
        raise InsertError(f"part {part} is not a {wanted} part (its section makes it "
                          f"{family or 'nothing the deck defines'}); name a {wanted} part, or "
                          "none for a new one")


def _target_file(deck, include, beside: int | None):
    if include is not None:
        include = resolve_include(deck, include)
    elif beside is not None:
        include = getattr(deck.part(beside), "source_include", None)
    elif deck.includes is not None:
        include = deck.includes.master
    frame = getattr(include, "frame", None)
    if frame is not None and (frame.matrix is not None or frame.has_unit_factors):
        raise InsertError(f"{include.filename} comes in through an *INCLUDE_TRANSFORM that "
                          "moves or scales it: new nodes would be written back through the "
                          "inverse, not as checked. Name another file with include=")
    return include


def _new_part(deck, include, material: int, title: str | None, elform: int,
              family: str = "solid", thickness: float | None = None) -> tuple[int, int]:
    pid = deck.get_new_part_id(include)
    secid = deck.get_new_section_id(include)
    title = title or f"part {pid}"
    if family == "shell":
        section = deck.add_shell_section(secid, title)
        section.nip = 5
        section.t1 = section.t2 = section.t3 = section.t4 = float(thickness)
    else:
        section = deck.add_solid_section(secid, title)
    section.elform = elform
    card = deck.add_part(pid, title, secid=secid, mid=material)
    if include is not None:
        deck.move(section, include)
        deck.move(card, include)
    return pid, secid


# ------------------------------------------------------------------------------------------
# meeting what the deck has
# ------------------------------------------------------------------------------------------

def free_faces(faces) -> np.ndarray:
    """Those of ``faces`` (ids from 1, a triangle with its last repeated) no other one covers."""
    _, index, count = np.unique(_face_keys(faces), axis=0, return_index=True,
                                return_counts=True)
    return faces[np.sort(index[count == 1])]


def on_edges(points, faces) -> np.ndarray:
    """The nodes of ``faces`` (indices) that lie on an edge, its ends included, of one of them
    without being a node of that edge: where meshes touch and are not connected."""
    from scipy.spatial import cKDTree

    edges = np.sort(np.concatenate([faces[:, [k, (k + 1) % 4]] for k in range(4)]), axis=1)
    edges = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0)
    nodes = np.unique(faces)
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    length = np.linalg.norm(b - a, axis=1)
    near = cKDTree(points[nodes]).query_ball_point((a + b) / 2, length / 2 * (1 + 1e-4))
    edge = np.repeat(np.arange(len(edges)), [len(x) for x in near])
    node = nodes[np.concatenate([np.asarray(x, dtype=np.int64) for x in near])]
    other = (node != edges[edge, 0]) & (node != edges[edge, 1])
    edge, node = edge[other], node[other]
    along = (b - a)[edge] / length[edge][:, None]
    rel = points[node] - a[edge]
    off = np.linalg.norm(rel - np.einsum("ij,ij->i", rel, along)[:, None] * along, axis=1)
    return np.unique(node[off < 1e-4 * length[edge]])


def meet(deck, points, cells, faces, parts):
    """A mesh's points ordered for :func:`insert_solids`, those first that stand on a node of
    ``parts``: ``(points, cells, shared node ids)``.

    A point stands on a node within a hundredth of the mesh's shortest edge, and takes its
    place. ``faces``: the mesh's outer faces. :class:`InsertError` when no point does, when
    the mesh touches the parts elsewhere without sharing the node there, or when it lies on
    elements that are there.
    """
    from scipy.spatial import cKDTree

    parts = [int(p) for p in np.atleast_1d(parts)]
    missing = [p for p in parts if deck.part(p) is None]
    if missing:
        raise InsertError(f"the deck has no part {missing[0]} to join the mesh onto")
    ids, theirs, of_solid = _surface_of(deck, parts)
    if not len(ids):
        raise InsertError("the parts to join the mesh onto have no shells or solids")
    xyz = deck.geometry.coordinates_of(ids)
    corners = points[faces]
    edge = np.concatenate([np.linalg.norm(corners[:, k] - corners[:, (k + 1) % 4], axis=1)
                           for k in range(4)])
    reach = 0.01 * float(edge[edge > 0].min())
    far, at = cKDTree(xyz).query(points)
    held = far <= reach
    where = "part " + ", ".join(map(str, parts))
    if not held.any():
        raise InsertError(f"no node of the mesh stands on a node of {where}: the nearest is "
                          f"{float(far.min()):.4g} away")
    if len(np.unique(at[held])) < held.sum():
        raise InsertError(f"several nodes of the mesh stand on one node of {where}")
    used = np.unique(faces)
    mine = used[~held[used]]
    others = np.setdiff1d(np.arange(len(ids)), at[held])
    loose = np.concatenate([points[mine][_lies_on(points[mine], xyz, theirs, reach)],
                            xyz[others][_lies_on(xyz[others], points, faces, reach)]])
    if len(loose):
        place = ", ".join(f"{x:.4g}" for x in loose[0])
        raise InsertError(f"the mesh meets {where} at {int(held.sum())} node(s), but at "
                          f"{len(loose)} more it only touches, the first at ({place}): give "
                          "both the same divisions there")
    twice = _on_top(np.where(held, at, -1)[faces], theirs, of_solid, cells.shape[1] == 8)
    if twice:
        raise InsertError(f"the mesh lies on elements of {where} that are there already: "
                          f"{twice} face(s) are the same, on the same side")
    order = np.concatenate([np.flatnonzero(held), np.flatnonzero(~held)])
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    placed = np.where(held[:, None], xyz[at], points)
    return placed[order], rank[cells], ids[at[held]]


def _on_top(mine, theirs, of_solid, solid: bool) -> int:
    """How many faces ``mine`` (as indices of their nodes, -1: none) are one of ``theirs`` of
    the same kind of element -- of solids, with the body on the same side of it."""
    mine, theirs = mine[(mine >= 0).all(axis=1)], theirs[of_solid == solid]
    if not len(mine) or not len(theirs):
        return 0
    if solid:                                   # the smallest first, the way round kept
        mine, theirs = _from_smallest(mine), _from_smallest(theirs)
    else:
        mine, theirs = _face_keys(mine + 1), _face_keys(theirs + 1)
    _, count = np.unique(np.concatenate([np.unique(mine, axis=0), np.unique(theirs, axis=0)]),
                         axis=0, return_counts=True)
    return int((count > 1).sum())


def _from_smallest(faces) -> np.ndarray:
    size = np.where(faces[:, 2] == faces[:, 3], 3, 4)[:, None]
    turn = (np.arange(4) + faces.argmin(axis=1)[:, None]) % size
    return np.where(np.arange(4) < size, np.take_along_axis(faces, turn, axis=1), -1)


def _lies_on(points, vertices, faces, reach: float) -> np.ndarray:
    """Which of ``points`` are within ``reach`` of the surface ``vertices[faces]``."""
    from .closest_point import nearest_on_surface

    out = np.zeros(len(points), dtype=bool)
    low, high = vertices[faces].min(axis=(0, 1)) - reach, vertices[faces].max(axis=(0, 1)) + reach
    near = np.flatnonzero(((points >= low) & (points <= high)).all(axis=1))
    if len(near):
        tri = np.concatenate([faces[:, [0, 1, 2]], faces[faces[:, 2] != faces[:, 3]][:, [0, 2, 3]]])
        out[near] = nearest_on_surface(vertices, tri, points[near])[2] <= reach
    return out


def _surface_of(deck, parts) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The free faces of the solids and the shells of ``parts``: ``(node ids, faces, whether
    a face is a solid's)``, the faces as indices into the ids."""
    solids, shells = [np.zeros((0, 8), np.int64)], [np.zeros((0, 4), np.int64)]
    index = deck.graph._part_rows
    for pid in parts:
        for kw, rows in index.get(pid, ()):
            name, conn = kw.name.upper(), kw.rows_connectivity(rows)
            if name.startswith("*ELEMENT_SOLID"):
                solids.append(solid_corners(conn))
            elif name.startswith("*ELEMENT_SHELL"):
                shells.append(np.asarray(conn, dtype=np.int64)[:, :4])
    solids, shells = np.concatenate(solids), np.concatenate(shells)
    faces = [_compact(shells)]
    if len(solids):
        faces.append(free_faces(_compact(_solid_faces(solids))))
    of_solid = np.arange(sum(map(len, faces))) >= len(faces[0])
    faces = np.concatenate(faces)
    ids, local = np.unique(faces, return_inverse=True)
    return ids, local.reshape(-1, 4), of_solid


class _Snapshot:
    """The node, shell and solid blocks of a deck as they are, to go back to.

    Appending gives a block a new table and leaves the old one alone, so keeping
    the old ones costs nothing.
    """

    _ATTRS = ("table", "original_coords", "ortho")

    def __init__(self, deck) -> None:
        from ..DynaParser.keywords.element import ElementShellKeyword, ElementSolidKeyword
        from ..DynaParser.keywords.node import NodeKeyword

        self.deck = deck
        self.before = {id(kw) for kw in deck.keywords}
        self.blocks = [(kw, {a: getattr(kw, a) for a in self._ATTRS if hasattr(kw, a)})
                       for kw in deck.keywords
                       if isinstance(kw, (NodeKeyword, ElementShellKeyword,
                                          ElementSolidKeyword))]

    def restore(self) -> None:
        for kw in [k for k in self.deck.keywords if id(k) not in self.before]:
            self.deck.remove(kw)
        for kw, state in self.blocks:
            for name, value in state.items():
                setattr(kw, name, value)
        self.deck.invalidate_graph()
