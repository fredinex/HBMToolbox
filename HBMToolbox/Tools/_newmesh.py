"""Putting a solid mesh made from numbers into a deck -- the part the meshers share.

:mod:`.tetmesh.fill` and :mod:`.blockmesh` make points and cells; what it takes to
write them is the same for both and is here: the file they go to, ids from its label
range, a part and section of their own or an existing one that fits, and the deck as
it was when anything goes wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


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

    def text(self) -> str:
        where = f", in {self.include}" if self.include else ""
        made = (f"new part {self.part} (section {self.section})" if self.new_part
                else f"part {self.part}")
        nodes = f" (ids {_span(self.node_ids)})" if len(self.node_ids) else ""
        lines = [f"{made}: {len(self.element_ids)} solid(s) (ids {_span(self.element_ids)}), "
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
                  include=None, beside: int | None = None) -> InsertReport:
    """Write ``cells`` (``(m, 4)`` tets or ``(m, 8)``, indices) over ``points``.

    ``shared``: node ids of the first ``len(shared)`` points, which the deck has
    already; the rest are new. ``part``: an existing solid part, or None for a new one
    with ``material``, ``title`` and a section of ``elform``. ``include``: the file it all
    goes to; by default the file of ``part``, else of the part ``beside``. Everything is
    checked before the first change; a failure while writing puts the deck back.
    """
    shared = np.zeros(0, dtype=np.int64) if shared is None else np.asarray(shared, np.int64)
    part = None if part is None else int(part)
    include = check_target(deck, part, material=material, title=title, include=include,
                           beside=beside)

    undo = _Snapshot(deck)
    try:
        section, new = None, part is None
        if new:
            part, section = _new_part(deck, include, int(material), title, elform)
        fresh = np.asarray(points, dtype=np.float64)[len(shared):]
        nids = np.asarray(deck.get_new_ids("node", len(fresh), include), dtype=np.int64)
        if len(fresh):
            deck._append_node_columns(nids, *fresh.T, include=include)
        eids = np.asarray(deck.get_new_ids("element", len(cells), include), dtype=np.int64)
        deck.add_element_arrays("solid", eids, np.full(len(eids), part),
                                np.concatenate([shared, nids])[cells], include=include)
    except BaseException:
        undo.restore()
        raise
    return InsertReport(part, section, new, nids, eids, getattr(include, "filename", None))


def check_target(deck, part: int | None, *, material=None, title=None, include=None,
                 beside: int | None = None):
    """Raise :class:`InsertError` if :func:`insert_solids` would refuse this target;
    return the include file it would write to. Worth asking before a long meshing."""
    if part is not None:
        part = int(part)
        if material is not None or title is not None:
            raise InsertError(f"material and title are for a new part; part {part} keeps "
                              "its own")
        _require_solid(deck, part)
    elif material is None:
        raise InsertError("a new part needs a material: pass the id of one in the deck")
    elif deck.material(int(material)) is None:
        raise InsertError(f"the deck has no material {material}")
    return _target_file(deck, include, part if part is not None else beside)


def _require_solid(deck, part: int) -> None:
    if deck.part(part) is None:
        raise InsertError(f"the deck has no part {part}")
    family = deck.part_element_family(part)
    if family != "solid":
        raise InsertError(f"part {part} is not a solid part (its section makes it "
                          f"{family or 'nothing the deck defines'}); name a solid part, or "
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


def _new_part(deck, include, material: int, title: str | None,
              elform: int) -> tuple[int, int]:
    pid = deck.get_new_part_id(include)
    secid = deck.get_new_section_id(include)
    title = title or f"part {pid}"
    section = deck.add_solid_section(secid, title)
    section.elform = elform
    card = deck.add_part(pid, title, secid=secid, mid=material)
    if include is not None:
        deck.move(section, include)
        deck.move(card, include)
    return pid, secid


class _Snapshot:
    """The node and solid blocks of a deck as they are, to go back to.

    Appending gives a block a new table and leaves the old one alone, so keeping
    the old ones costs nothing.
    """

    _ATTRS = ("table", "original_coords", "ortho")

    def __init__(self, deck) -> None:
        from ..DynaParser.keywords.element import ElementSolidKeyword
        from ..DynaParser.keywords.node import NodeKeyword

        self.deck = deck
        self.before = {id(kw) for kw in deck.keywords}
        self.blocks = [(kw, {a: getattr(kw, a) for a in self._ATTRS if hasattr(kw, a)})
                       for kw in deck.keywords
                       if isinstance(kw, (NodeKeyword, ElementSolidKeyword))]

    def restore(self) -> None:
        for kw in [k for k in self.deck.keywords if id(k) not in self.before]:
            self.deck.remove(kw)
        for kw, state in self.blocks:
            for name, value in state.items():
                setattr(kw, name, value)
        self.deck.invalidate_graph()
