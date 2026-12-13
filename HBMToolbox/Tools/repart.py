"""Mesh a solid part anew, in place: in tetrahedra, or in hexahedra (pentahedra where needed).

The part's free surface is the body to fill; the old elements go, the new ones take the
part's id, so its material, its contacts and what names the part stay as they were.
:func:`compute_remesh` meshes and checks, changing nothing; :meth:`PartRemesh.apply` writes;
:func:`remesh_part` does both.

What touches the part decides what can be done:

* **Tetrahedra on the surface as it is** (``elements="tetra"``, ``surface="keep"``): the
  surface nodes stay, only the inside is new. Shells on the surface (a capsule, a coat),
  neighbours sharing nodes, node sets on the surface: all keep what they hold.
* **A new surface** (``"tetra"`` with ``surface="remesh"``, and always ``"hexa"``): every
  node of the part is new. Shells lying on the surface -- of other parts, all their nodes
  surface nodes -- are made anew from the new outer faces (``shells="rebuild"``, the
  default), wound as they were. Anything else using the part's nodes (a neighbour's solids,
  a beam, a spring) would hang in the air: it is reported, and :meth:`PartRemesh.apply`
  refuses -- unless ``neighbours="tie"``: then those elements keep the old nodes they
  use, and a ``*CONTACT_TIED_NODES_TO_SURFACE_OFFSET`` (for shells
  ``*CONTACT_TIED_SHELL_EDGE_TO_SURFACE_OFFSET``) ties the nodes to the new outer faces.
  A shell part only partly on the surface is kept whole and tied, not made anew in pieces;
  ``shells="keep"`` ties the shells on the surface too.
* Either way, the old nodes and elements that go must not be named elsewhere -- a node
  set, a segment set, a history output, an element set: such places are reported, and
  :meth:`PartRemesh.apply` refuses unless ``force=True`` (they are left dangling, for
  ``deck.validate()`` to name).

Where the section's element formulation does not fit the new elements (a hexahedron
formulation for tets or the other way round), the part gets a copy of its section with one
that does (``elform``; by default 13 for tets, 1 for hexahedra); the old section stays.

Examples
--------
>>> from HBMToolbox.Tools.repart import compute_remesh            # doctest: +SKIP
>>> plan = compute_remesh(deck, 1001, 5.0, elements="hexa")       # doctest: +SKIP
>>> print(plan.text())                                            # doctest: +SKIP
>>> report = plan.apply(deck)                                     # doctest: +SKIP
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .._arrays import in_sorted, sorted_unique
from ._faces import _compact, _face_keys, _row_keys, _solid_faces, solid_corners
from ._newmesh import InsertError, as_written, free_faces, id_starts, insert_solids
from .tetmesh._clock import reporting

#: Element formulations of ``*SECTION_SOLID`` for four-node (and ten-node) tetrahedra.
TET_FORMS = frozenset({4, 10, 13, 16, 17, 41, 43})
#: The formulation a remeshed part gets when its own does not fit the new elements.
DEFAULT_ELFORM = {"tetra": 13, "hexa": 1}


class RemeshError(InsertError):
    """The part cannot be meshed anew as asked; the deck is as it was."""


@dataclass
class Coat:
    """Shells of another part on the remeshed surface, to be made anew."""

    part: int
    old_ids: np.ndarray                 #: the shells that go
    faces: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.int64))
    #: the new shells, ``(k, 4)`` indices into :attr:`PartRemesh.points`


@dataclass
class PartRemesh:
    """A part meshed anew, checked, not yet in the deck (see :func:`compute_remesh`)."""

    part: int
    elements: str
    size: float
    surface: str
    points: np.ndarray                  #: ``(n, 3)``: first the kept nodes (``shared``)
    cells: np.ndarray                   #: ``(m, 4)`` tets or ``(m, 8)`` hexahedra/pentahedra
    shared: np.ndarray                  #: node ids of the first ``len(shared)`` points
    old_elements: np.ndarray            #: the part's solids that go
    old_nodes: np.ndarray               #: the nodes that go
    coats: list[Coat]
    attached: list[str]                 #: other elements that use nodes that go
    tied: dict                          #: ``{"shell": ids, "other": ids}``: nodes to tie
    references: list                    #: places naming nodes or elements that go
    sound: bool                         #: valid elements (positive volume, conforming)
    ok: bool                            #: and the quality asked for
    quality: str                        #: the mesher's own report
    include: object = None
    notes: list[str] = field(default_factory=list)
    #: The :class:`~.gridmesh.GridMesh` the hexahedra came from (``None`` for tets).
    grid: object = None

    @property
    def min_jacobian(self) -> float | None:
        """The smallest scaled Jacobian of the hexahedra and pentahedra (``None`` for tets)."""
        return None if self.grid is None else float(self.grid.report.min_jacobian)

    def scaled_jacobians(self) -> np.ndarray | None:
        """Each new hexahedron's or pentahedron's scaled Jacobian, in the order of
        :attr:`cells` (``None`` for tets)."""
        return None if self.grid is None else self.grid.scaled_jacobians()

    def stale(self, deck) -> bool:
        """Whether the part's solids in ``deck`` are not the ones meshed anew any more."""
        if deck.part(self.part) is None:
            return True
        now = _part_solids(deck, self.part)[1]
        return not np.array_equal(np.sort(now), np.sort(self.old_elements))

    @property
    def counts(self) -> dict[str, int]:
        """New elements by shape."""
        if self.cells.shape[1] == 4:
            return {"tetrahedra": len(self.cells)}
        c = self.cells
        penta = (c[:, 4] == c[:, 5]) & (c[:, 6] == c[:, 7]) & (c[:, 4] != c[:, 6])
        distinct = 1 + (np.diff(np.sort(c, axis=1), axis=1) != 0).sum(axis=1)
        tet = distinct == 4
        pyramid = distinct == 5
        out = {"hexahedra": int((distinct == 8).sum()), "pentahedra": int((penta & ~tet).sum())}
        if pyramid.any():
            out["pyramids"] = int(pyramid.sum())
        if tet.any():
            out["tetrahedra"] = int(tet.sum())
        return out

    def text(self) -> str:
        made = ", ".join(f"{n} {k}" for k, n in self.counts.items() if n)
        kept = (f"surface kept ({len(self.shared)} nodes)" if len(self.shared)
                else "surface meshed anew")
        lines = [f"part {self.part}: {len(self.old_elements)} solids -> {made} "
                 f"(size {self.size:g}); {kept}; {len(self.old_nodes)} old node(s) go",
                 self.quality]
        for coat in self.coats:
            lines.append(f"shells of part {coat.part} on the surface: {len(coat.old_ids)} "
                         f"-> {len(coat.faces)}, made anew from the new outer faces")
        for kind, ids_ in self.tied.items():
            if len(ids_):
                what = "shells" if kind == "shell" else "other elements"
                lines.append(f"{len(ids_)} node(s) of {what} keep their place, tied to the "
                             "new outer faces")
        lines += [f"BLOCKS: {a} (neighbours='tie' ties them)" for a in self.attached]
        if self.references:
            lines.append(f"BLOCKS: {len(self.references)} place(s) name nodes or elements "
                         "that go: " + "; ".join(f"{r.owner} {r.where}"
                                                 for r in self.references[:6]))
        if not self.sound:
            lines.append("BLOCKS: the new mesh has invalid elements")
        elif not self.ok:
            lines.append("the new mesh misses the quality asked for (accept_quality=True "
                         "takes it)")
        lines += [f"note: {n}" for n in self.notes]
        return "\n".join(lines)

    def apply(self, deck, *, accept_quality: bool = False, force: bool = False,
              elform: int | None = None, ids_from=None) -> RemeshReport:
        """Replace the part's elements in ``deck`` by the new mesh; return what was done.

        ``accept_quality`` takes a sound mesh that misses the quality asked for; ``force``
        leaves places that name removed nodes or elements dangling (never elements that
        would lose their nodes: :attr:`attached`). ``elform`` the formulation of a new
        section, where one is needed. ``ids_from`` where the new node and element ids begin
        (one number for both, or ``{"node": ..., "element": ...}``): the lowest free ones from
        there on, the new coat shells' too. :class:`RemeshError` with the deck as it was when
        anything does not fit.
        """
        if not self.sound or not (self.ok or accept_quality):
            raise RemeshError("the new mesh may not be taken:\n" + self.text())
        if self.attached:
            raise RemeshError("other elements use nodes that would go:\n"
                              + "\n".join(self.attached))
        if self.references and not force:
            raise RemeshError("places name nodes or elements that would go (force=True "
                              "leaves them dangling):\n" + self.text())
        if self.stale(deck):
            raise RemeshError(f"part {self.part} has changed since it was meshed; compute "
                              "it again")
        undo = _State(deck)
        try:
            return self._write(deck, elform, ids_from)
        except BaseException:
            undo.restore()
            raise

    def _write(self, deck, elform, ids_from) -> RemeshReport:
        report = RemeshReport(part=self.part, removed_elements=len(self.old_elements),
                              counts=self.counts, notes=list(self.notes))
        report.section = _fit_section(deck, self.part, self.elements, elform, report)
        _drop_elements(deck, {"solid": self.old_elements,
                              "shell": np.concatenate([c.old_ids for c in self.coats]
                                                      or [np.zeros(0, np.int64)])})
        done = insert_solids(deck, self.points, self.cells, self.part, shared=self.shared,
                             include=self.include, ids_from=ids_from)
        report.added_elements = len(done.element_ids)
        report.added_nodes = len(done.node_ids)
        node_of = np.concatenate([self.shared, done.node_ids])
        for coat in self.coats:
            include = getattr(deck.part(coat.part), "source_include", None)
            eids = np.asarray(deck.get_new_ids("element", len(coat.faces), include,
                                               start=id_starts(ids_from)["element"]),
                              dtype=np.int64)
            deck.add_element_arrays("shell", eids, np.full(len(eids), coat.part),
                                    node_of[coat.faces], include=include)
            report.coats[coat.part] = (len(coat.old_ids), len(eids))
        if any(len(v) for v in self.tied.values()):
            report.ties = _tie(deck, self.part, node_of[_outer_faces(self.cells)], self.tied,
                               self.include)
        report.removed_nodes = _drop_nodes(deck, self.old_nodes)
        _drop_empty(deck)
        deck.invalidate_graph()
        if self.cells.shape[1] == 8 and report.counts.get("pentahedra"):
            report.notes.append("pentahedra: ESORT = 1 on *CONTROL_SOLID gives them their "
                                "own element formulation")
        return report


@dataclass
class RemeshReport:
    """What :meth:`PartRemesh.apply` did."""

    part: int
    removed_elements: int = 0
    added_elements: int = 0
    removed_nodes: int = 0
    added_nodes: int = 0
    counts: dict = field(default_factory=dict)
    section: str = ""
    coats: dict = field(default_factory=dict)       #: shell part -> (old, new) count
    ties: list[str] = field(default_factory=list)   #: the contacts and sets made
    notes: list[str] = field(default_factory=list)

    def text(self) -> str:
        made = ", ".join(f"{n} {k}" for k, n in self.counts.items() if n)
        lines = [f"part {self.part}: {self.removed_elements} solids removed, {made} added; "
                 f"nodes -{self.removed_nodes} +{self.added_nodes}"]
        if self.section:
            lines.append(self.section)
        lines += [f"shells of part {p}: {a} -> {b}" for p, (a, b) in self.coats.items()]
        lines += [f"tie: {t}" for t in self.ties]
        return "\n".join(lines + [f"note: {n}" for n in self.notes])


def compute_remesh(deck, part: int, size: float, *, elements: str = "tetra",
                   surface: str | None = None, shells: str = "rebuild",
                   neighbours: str = "refuse",
                   min_dihedral: float = 10.0, growth: float = 1.3,
                   max_seconds: float | None = None, progress=None, sweep_faces=None,
                   **options) -> PartRemesh:
    """Mesh solid part ``part`` anew with elements of edge length about ``size``; change
    nothing (see the module docstring).

    Parameters
    ----------
    elements : str
        ``"tetra"`` or ``"hexa"`` (hexahedra, pentahedra where the body asks for them).
    surface : str, optional
        ``"keep"`` (tetra only: the surface nodes stay) or ``"remesh"``; by default keep
        for tetra, remesh for hexa.
    shells : str
        ``"rebuild"``: shells of other parts lying on the surface are made anew on the new
        one; ``"keep"``: they stay where they are (tied, with ``neighbours="tie"``, when
        the surface is meshed anew).
    neighbours : str
        What happens to other elements using nodes that go: ``"refuse"`` (reported,
        :meth:`PartRemesh.apply` refuses) or ``"tie"`` (they keep those nodes, which are tied
        to the new surface).
    min_dihedral, growth : float
        Of the tet mesher (:mod:`.tetmesh`).
    max_seconds : float, optional
        Time for the meshing.
    progress : callable, optional
        ``progress(text)`` is told what the mesher is doing; what it raises ends the meshing
        (and comes out of this function).
    sweep_faces : pair of face collections, optional
        Start and end caps for a hexahedral sweep. Each face is named by its three
        or four corner node IDs on the free surface of the part, in any order.
        Use either this option or ``sweep_ends`` with triangle rows from :func:`part_surface`.
    options
        Passed on to the hexahedron mesher (:func:`.gridmesh.compute_body`, e.g. ``frame``).
    """
    if elements not in ("tetra", "hexa"):
        raise ValueError("elements is 'tetra' or 'hexa'")
    if sweep_faces is not None:
        if elements != "hexa":
            raise RemeshError("sweep faces require hexahedral elements")
        if options.get("sweep_ends") is not None:
            raise RemeshError("provide sweep_faces or sweep_ends, not both")
    surface = surface or ("keep" if elements == "tetra" else "remesh")
    if surface not in ("keep", "remesh"):
        raise ValueError("surface is 'keep' or 'remesh'")
    if surface == "keep" and elements == "hexa":
        raise ValueError("hexahedra cannot keep a triangulated surface: surface='remesh'")
    if shells not in ("rebuild", "keep"):
        raise ValueError("shells is 'rebuild' or 'keep'")
    if neighbours not in ("refuse", "tie"):
        raise ValueError("neighbours is 'refuse' or 'tie'")
    if not size or size <= 0:
        raise ValueError("size must be positive")
    part = int(part)
    if deck.part(part) is None:
        raise RemeshError(f"the deck has no part {part}")
    conn, eids = _part_solids(deck, part)
    if not len(eids):
        raise RemeshError(f"part {part} has no solid elements to mesh anew")

    faces = _free_surface_faces(conn)
    prepared = _surface(deck, part, faces)
    if sweep_faces is not None:
        options["sweep_ends"] = _sweep_triangle_rows(faces, prepared.shell_ids, sweep_faces)
    part_nodes = sorted_unique(conn[conn != 0])
    surf_nodes = np.asarray(prepared.node_ids, dtype=np.int64)
    keep = surface == "keep"
    going = np.setdiff1d(part_nodes, surf_nodes, assume_unique=True) if keep else part_nodes

    coats, users = _neighbours(deck, part, part_nodes, surf_nodes,
                               rebuild=shells == "rebuild" and not keep)
    attached, tied = [], {}
    for kind in ("shell", "other"):
        held = [nodes[in_sorted(nodes, going)] for _, k, nodes in users if k == kind]
        tied[kind] = sorted_unique(np.concatenate(held)) if held else np.zeros(0, np.int64)
    if neighbours == "tie":
        going = np.setdiff1d(going, np.concatenate(list(tied.values())), assume_unique=True)
    else:
        attached = [f"{label} use(s) nodes of part {part} that go" for label, _, nodes in users
                    if in_sorted(nodes, going).any()]
        tied = {k: np.zeros(0, np.int64) for k in tied}

    gone_shells = (np.concatenate([c.old_ids for c in coats]) if coats
                   else np.zeros(0, np.int64))
    references = _references(deck, going, eids, gone_shells)
    notes = []

    grid = None
    with reporting(progress):
        if elements == "tetra":
            points, cells, shared, sound, ok, quality = _tets(
                prepared, size, keep, min_dihedral, growth, max_seconds)
        else:
            points, cells, shared, sound, ok, quality, grid = _hexes(prepared, size,
                                                                     max_seconds, options)
    for coat in coats:
        coat.faces = _coat_faces(deck, coat, part, conn, points, cells)
    if len(references) and not keep and elements == "tetra":
        notes.append("surface='keep' keeps the surface nodes, and what names them")
    return PartRemesh(part=part, elements=elements, size=float(size), surface=surface,
                      points=points, cells=cells, shared=shared, old_elements=eids,
                      old_nodes=going, coats=coats, attached=attached, tied=tied,
                      references=references, sound=sound, ok=ok, quality=quality,
                      include=getattr(deck.part(part), "source_include", None), notes=notes,
                      grid=grid)


def part_surface(deck, part: int) -> tuple[np.ndarray, np.ndarray]:
    """The free surface of solid part ``part``, as :func:`compute_remesh` meshes it: points
    ``(n, 3)`` and outward triangles ``(m, 3)`` (e.g. for :func:`.gridmesh.suggest_size`).
    :class:`RemeshError` when the part has no solids or its surface is not closed."""
    part = int(part)
    if deck.part(part) is None:
        raise RemeshError(f"the deck has no part {part}")
    conn, eids = _part_solids(deck, part)
    if not len(eids):
        raise RemeshError(f"part {part} has no solid elements")
    prepared = _surface(deck, part, _free_surface_faces(conn))
    return np.asarray(prepared.points, float), np.asarray(prepared.tri_index, np.int64)


def remesh_part(deck, part: int, size: float, *, accept_quality: bool = False,
                force: bool = False, elform: int | None = None, ids_from=None,
                **options) -> RemeshReport:
    """:func:`compute_remesh` (which takes ``options``) and :meth:`PartRemesh.apply`."""
    return compute_remesh(deck, part, size, **options).apply(
        deck, accept_quality=accept_quality, force=force, elform=elform, ids_from=ids_from)


# ------------------------------------------------------------------------------------------
# reading the part
# ------------------------------------------------------------------------------------------

def _part_solids(deck, part: int) -> tuple[np.ndarray, np.ndarray]:
    """``(connectivity (m, 8), element ids)`` of the part's solids; :class:`RemeshError`
    for any other element in it."""
    from ..DynaParser.keywords.element import ElementSolidKeyword

    conn, eids = [np.zeros((0, 8), np.int64)], [np.zeros(0, np.int64)]
    for kw, rows in deck.graph._part_rows.get(part, ()):
        if not isinstance(kw, ElementSolidKeyword):
            raise RemeshError(f"part {part} holds {kw.name} elements: only solids are meshed "
                              "anew")
        conn.append(solid_corners(kw.rows_connectivity(rows)))
        eids.append(np.asarray(kw.ids[rows], dtype=np.int64))
    return np.concatenate(conn), np.concatenate(eids)


def _free_surface_faces(conn):
    return free_faces(_compact(_solid_faces(conn)))


def _sweep_triangle_rows(faces, triangle_face_ids, caps):
    """Translate corner node IDs to the prepared triangle rows of each cap."""
    try:
        start, end = caps
    except (TypeError, ValueError):
        raise RemeshError("select a start cap and an end cap for the sweep") from None
    face_ids = {tuple(sorted(set(face))): i for i, face in enumerate(faces.tolist(), 1)}
    rows = []
    for cap, label in ((start, "start"), (end, "end")):
        selected = set()
        try:
            selections = iter(cap)
        except TypeError:
            raise RemeshError(f"select the outer faces of the {label} cap") from None
        for face in selections:
            nodes = np.asarray(face)
            if nodes.shape not in ((3,), (4,)) or nodes.dtype.kind not in "iu":
                raise RemeshError(f"each {label} cap face needs three or four corner node IDs")
            key = tuple(sorted(set(nodes.tolist())))
            face_id = face_ids.get(key)
            if face_id is None:
                raise RemeshError(f"a {label} cap face does not belong to the part's free surface")
            selected.add(face_id)
        if not selected:
            raise RemeshError(f"select the outer faces of the {label} cap")
        rows.append(np.flatnonzero(np.isin(triangle_face_ids, list(selected))))
    return tuple(rows)


def _surface(deck, part: int, faces):
    """The part's free surface as a closed, outward-wound hull."""
    from .tetmesh.fill import _closed
    from .tetmesh.hull import Hull

    ids, local = np.unique(faces, return_inverse=True)
    coords, found = deck.geometry.coordinates_of(ids, missing="mask")
    if not found.all():
        raise RemeshError(f"part {part}: {int((~found).sum())} surface node(s) are not in the "
                          "deck")
    hull = Hull(node_ids=ids, points=np.asarray(coords, dtype=float),
                faces=local.reshape(-1, 4), shell_ids=np.arange(1, len(faces) + 1),
                part_ids=np.full(len(faces), part, dtype=np.int64))
    try:
        return _closed(hull, f"the surface of part {part} is no closed hull")
    except ValueError as exc:
        raise RemeshError(str(exc)) from None


def _neighbours(deck, part, part_nodes, surf_nodes, *, rebuild: bool):
    """Shell parts lying wholly on the surface, to be made anew (:class:`Coat` each), and the
    other elements using the part's nodes: ``(label, "shell" | "other", nodes)``."""
    from ..DynaParser.keywords.element import ElementShellKeyword, _ElementKeyword

    on_surface: dict[int, list] = {}
    partly: set[int] = set()
    found = []                                  # (kw, pid, kind, rows' connectivity)
    for kw in deck.keywords:
        if not (isinstance(kw, _ElementKeyword) and len(kw.table)):
            continue
        conn = np.asarray(kw.connectivity, dtype=np.int64)
        pids = (np.asarray(kw.table.column("pid"), dtype=np.int64)
                if "pid" in kw.table.columns else np.zeros(len(conn), np.int64))
        uses = (in_sorted(conn, part_nodes) & (conn != 0)).any(axis=1) & (pids != part)
        if not uses.any():
            continue
        shell = isinstance(kw, ElementShellKeyword)
        rows = np.flatnonzero(uses)
        on = ((conn[rows] == 0) | in_sorted(conn[rows], surf_nodes)).all(axis=1)
        for pid in sorted_unique(pids[rows]).tolist():
            mine = pids[rows] == pid
            if shell and on[mine].all():
                on_surface.setdefault(pid, []).append(np.asarray(kw.ids)[rows[mine]])
            elif shell:
                partly.add(pid)
            found.append((kw, pid, "shell" if shell else "other", conn[rows[mine]]))
    coats = [Coat(pid, np.concatenate(ids_)) for pid, ids_ in sorted(on_surface.items())
             if rebuild and pid not in partly]
    made_anew = {c.part for c in coats}
    users: dict = {}
    for kw, pid, kind, conn in found:
        if kind == "shell" and pid in made_anew:
            continue
        nodes = conn[(conn != 0) & in_sorted(conn, part_nodes)]
        users.setdefault((f"{kw.name} of part {pid}", kind), []).append(nodes)
    return coats, [(label, kind, sorted_unique(np.concatenate(n)))
                   for (label, kind), n in users.items()]


def _references(deck, nodes, solids, shells) -> list:
    """Places other than the elements themselves that name nodes or elements that go."""
    from ..DynaParser.keywords.element import _ElementKeyword
    from ..DynaParser.model import ids as _ids

    out = []
    for kind, wanted in ((_ids.NODE, nodes), (_ids.ELEMENT, np.concatenate([solids, shells]))):
        if not len(wanted):
            continue
        found = _ids.find_references(deck.keywords, kind, wanted.tolist())
        out += [r for r in found.references if not isinstance(r.keyword, _ElementKeyword)]
    return out


# ------------------------------------------------------------------------------------------
# meshing
# ------------------------------------------------------------------------------------------

def _tets(prepared, size, keep, min_dihedral, growth, max_seconds):
    from .tetmesh.fill import FillError, _fill

    try:
        fill = _fill(prepared, None if keep else size, None, min_dihedral, growth,
                     max_seconds, inner=size if keep else None)
    except FillError as exc:
        raise RemeshError(str(exc)) from None
    shared = (np.asarray(prepared.node_ids, dtype=np.int64) if keep
              else np.zeros(0, np.int64))
    return (fill.points, np.asarray(fill.tets, dtype=np.int64), shared, fill.sound, fill.ok,
            fill.text())


def _hexes(prepared, size, max_seconds, options):
    from . import gridmesh

    options = {"frame": "principal", **options}
    try:
        grid = gridmesh.compute_body(prepared.points, prepared.tri_index, size,
                                     max_seconds=max_seconds, **options)
    except ValueError as exc:
        raise RemeshError(str(exc)) from None
    mesh = grid.mesh
    found = type(mesh)(as_written(mesh.points), mesh.cells).check()
    return (mesh.points, np.asarray(mesh.cells, dtype=np.int64), np.zeros(0, np.int64),
            bool(found.ok), bool(grid.ok), grid.text(), grid)


def _outer_faces(cells) -> np.ndarray:
    """The outer faces of ``cells`` (tets or eight-node solids), ``(k, 4)`` indices, outward,
    a triangle with its last one repeated."""
    cells = np.asarray(cells, dtype=np.int64)
    if cells.shape[1] == 4:
        cells = np.concatenate([cells, np.repeat(cells[:, 3:], 4, axis=1)], axis=1)
    return free_faces(_compact(_solid_faces(cells + 1))) - 1


def _coat_faces(deck, coat: Coat, part, conn, points, cells) -> np.ndarray:
    """The new outer faces that take the place of ``coat``'s shells, wound as they were: those
    whose centre lies nearest to a face the shells covered, and which face the same way."""
    from .closest_point import nearest_on_surface

    old = free_faces(_compact(_solid_faces(conn)))           # node ids, outward
    ids = sorted_unique(old.ravel())
    xyz = deck.geometry.coordinates_of(ids)
    at = np.searchsorted(ids, old)
    shells = _compact(_shell_rows(deck, coat.old_ids))
    key_old, key_sh = _row_keys(_face_keys(old)), _row_keys(_face_keys(shells))
    covered = np.isin(key_old, key_sh)
    n_old = _unit(_normals(xyz[at]))
    # the way the shells were wound: with the outward faces, or against them
    sh_ids = sorted_unique(shells.ravel())
    n_sh = _normals(deck.geometry.coordinates_of(sh_ids)[np.searchsorted(sh_ids, shells)])
    order = np.argsort(key_old)
    pos = order[np.clip(np.searchsorted(key_old[order], key_sh), 0, len(order) - 1)]
    same = key_old[pos] == key_sh
    outward = np.einsum("ij,ij->i", n_old[pos[same]], n_sh[same]).sum() >= 0

    tri_of = np.concatenate([np.arange(len(old)), np.flatnonzero(old[:, 2] != old[:, 3])])
    tri = np.concatenate([at[:, [0, 1, 2]], at[old[:, 2] != old[:, 3]][:, [0, 2, 3]]])
    new = _outer_faces(cells)
    p = points[new]
    mid = np.where((new[:, 2] == new[:, 3])[:, None], p[:, :3].mean(axis=1), p.mean(axis=1))
    face = tri_of[nearest_on_surface(xyz, tri, mid)[1]]
    facing = np.einsum("ij,ij->i", _unit(_normals(p)), n_old[face]) > 0.5
    faces = new[covered[face] & facing]
    if not outward:
        faces = np.where((faces[:, 2] == faces[:, 3])[:, None], faces[:, [0, 2, 1, 1]],
                         faces[:, [0, 3, 2, 1]])
    return faces


def _unit(v) -> np.ndarray:
    size = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(size > 0, size, 1.0)


def _shell_rows(deck, eids) -> np.ndarray:
    from ..DynaParser.keywords.element import ElementShellKeyword

    wanted = sorted_unique(eids)
    out = []
    for kw in deck.keywords:
        if isinstance(kw, ElementShellKeyword) and len(kw.table):
            hit = in_sorted(np.asarray(kw.ids, dtype=np.int64), wanted)
            if hit.any():
                out.append(np.asarray(kw.connectivity, dtype=np.int64)[hit][:, :4])
    return np.concatenate(out) if out else np.zeros((0, 4), np.int64)


def _normals(p) -> np.ndarray:
    """Newell normals of ``(k, 4, 3)`` faces (a triangle's repeated corner adds nothing)."""
    nxt = np.roll(p, -1, axis=1)
    return np.stack([((p[..., 1] - nxt[..., 1]) * (p[..., 2] + nxt[..., 2])).sum(1),
                     ((p[..., 2] - nxt[..., 2]) * (p[..., 0] + nxt[..., 0])).sum(1),
                     ((p[..., 0] - nxt[..., 0]) * (p[..., 1] + nxt[..., 1])).sum(1)], axis=1)


# ------------------------------------------------------------------------------------------
# writing
# ------------------------------------------------------------------------------------------

def _tie(deck, part: int, faces, tied: dict, include) -> list[str]:
    """Tie the ``tied`` nodes to ``faces`` (node ids, ``(k, 4)``) of ``part``: a segment set,
    a node set per kind, a contact each; say what was made."""
    from .. import DynaParser

    seg = deck.get_new_set_id("segment", include)
    lines = ["*KEYWORD", "*SET_SEGMENT_TITLE", f"new surface of part {part}", f"{seg:10d}"]
    lines += ["".join(f"{int(n):10d}" for n in row) for row in faces]
    made = [f"*SET_SEGMENT {seg}: {len(faces)} outer face(s) of part {part}"]
    kinds = [(k, c) for k, c in (("shell", "SHELL_EDGE"), ("other", "NODES"))
             if len(tied.get(k, ()))]
    cids = deck.get_new_ids("contact", len(kinds), include)
    sids = deck.get_new_ids("node_set", len(kinds), include)
    for (kind, contact), cid, sid in zip(kinds, cids, sids, strict=True):
        nodes = tied[kind]
        what = "shell nodes" if kind == "shell" else "nodes"
        lines += ["*SET_NODE_LIST_TITLE", f"{what} tied to part {part}", f"{sid:10d}"]
        lines += ["".join(f"{int(n):10d}" for n in nodes[i:i + 8])
                  for i in range(0, len(nodes), 8)]
        name = f"*CONTACT_TIED_{contact}_TO_SURFACE_OFFSET"
        lines += [name + "_ID", f"{cid:10d}tie to remeshed part {part}",
                  f"{sid:10d}{seg:10d}{4:10d}{0:10d}"]
        made.append(f"{name} {cid}: {len(nodes)} node(s) (*SET_NODE {sid}) to "
                    f"*SET_SEGMENT {seg}")
    new = DynaParser.read_string("\n".join(lines + ["*END", ""]))
    for kw in new.keywords:
        if kw.name.upper() in ("*KEYWORD", "*END"):
            continue
        deck.add(kw)
        if include is not None:
            deck.move(kw, include)
    return made


def _fit_section(deck, part: int, elements: str, elform, report) -> str:
    """Give ``part`` a section whose formulation fits ``elements``; say what was done."""
    card = deck.part(part)
    secid = card["secid"]
    section = deck.solid_section(secid)
    has = None if section is None else section["elform"]
    tet = has in TET_FORMS
    if section is not None and (tet if elements == "tetra" else not tet) and elform is None:
        return ""
    want = int(elform if elform is not None else DEFAULT_ELFORM[elements])
    if has == want:
        return ""
    include = getattr(card, "source_include", None)
    new_id = deck.get_new_section_id(include)
    title = getattr(section, "title", None) or f"part {part}"
    copy_ = deck.add_solid_section(new_id, title)
    if section is not None:
        for name, value in section.values.items():
            if name != "secid":
                copy_.values[name] = value
    copy_.elform = want
    if include is not None:
        deck.move(copy_, include)
    card.secid = new_id
    return (f"part {part} gets section {new_id}, a copy of {secid} with ELFORM {want} "
            f"(was {has}); section {secid} stays")


def _drop_elements(deck, gone: dict) -> None:
    """Take the rows of the elements ``gone`` (family -> ids) out of their blocks."""
    from ..DynaParser.keywords.element import ElementShellKeyword, ElementSolidKeyword
    from ..DynaParser.model.reduce import _subset_element

    for kw in list(deck.keywords):
        family = ("solid" if isinstance(kw, ElementSolidKeyword)
                  else "shell" if isinstance(kw, ElementShellKeyword) else None)
        if family is None or not len(kw.table) or not len(gone.get(family, ())):
            continue
        hit = in_sorted(np.asarray(kw.ids, dtype=np.int64), sorted_unique(gone[family]))
        if hit.any():
            kept = _subset_element(kw, ~hit)
            for attr, value in vars(kept).items():
                setattr(kw, attr, value)


def _drop_nodes(deck, nodes) -> int:
    """Take ``nodes`` out of the ``*NODE`` blocks; return how many went."""
    from ..DynaParser.keywords.node import NodeKeyword
    from ..DynaParser.model.reduce import _subset_table

    if not len(nodes):
        return 0
    wanted, count = sorted_unique(nodes), 0
    for kw in deck.keywords:
        if isinstance(kw, NodeKeyword) and len(kw.table):
            hit = in_sorted(np.asarray(kw.table.column("nid"), dtype=np.int64), wanted)
            if hit.any():
                count += int(hit.sum())
                kw.table = _subset_table(kw.table, ~hit)
    return count


def _drop_empty(deck) -> None:
    from ..DynaParser.keywords.element import ElementShellKeyword, ElementSolidKeyword
    from ..DynaParser.keywords.node import NodeKeyword

    for kw in list(deck.keywords):
        if (isinstance(kw, (NodeKeyword, ElementShellKeyword, ElementSolidKeyword))
                and not len(kw.table)):
            deck.remove(kw)


class _State:
    """Everything :meth:`PartRemesh.apply` may change, to go back to: the node and element
    blocks' attributes, the part and section cards, the list of keywords."""

    def __init__(self, deck) -> None:
        from ..DynaParser.keywords.element import _ElementKeyword
        from ..DynaParser.keywords.node import NodeKeyword
        from ..DynaParser.keywords.part import PartKeyword

        self.deck = deck
        self.keywords = list(deck.keywords)
        self.saved = [(kw, dict(vars(kw))) for kw in deck.keywords
                      if isinstance(kw, (NodeKeyword, _ElementKeyword))]
        self.saved += [(kw, {"values": dict(kw.values)}) for kw in deck.keywords
                       if isinstance(kw, PartKeyword)]

    def restore(self) -> None:
        for kw in [k for k in self.deck.keywords if all(k is not o for o in self.keywords)]:
            self.deck.remove(kw)
        for kw, state in self.saved:
            for name, value in state.items():
                setattr(kw, name, value)
        self.deck.invalidate_graph()
