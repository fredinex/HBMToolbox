"""The ``*BOUNDARY_*`` keywords.

Implemented:

* ``*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY`` -- a header card (``BPFGID, LCIDF,
  DEATHD, IBRTH``) followed by a node table (``NID, X, Y, Z, LCID, DEATH``; with
  ``IBRTH = 1`` also ``BIRTH``, and ``DEATH`` and ``BIRTH`` are eight wide).
* ``*BOUNDARY_PRESCRIBED_MOTION`` with options ``_NODE`` / ``_SET`` / ``_RIGID``
  (OPTION1) and ``_ID`` (OPTION2). Card 1 (``TYPEID, DOF, VAD, LCID, SF, VID,
  DEATH, BIRTH``) is parsed; any further cards (the optional OFFSET card expected
  when ``|DOF|`` is 9/10/11 or ``VAD == 4``) are preserved verbatim.
* ``*BOUNDARY_SPC`` with options ``_NODE`` / ``_SET`` (OPTION1) and ``_ID``
  (OPTION3) -- one constraint per row (``NID/NSID, CID, DOFX..DOFRZ``).

The ``_ID`` option prepends an ``ID, HEADING`` card; the heading text is kept
verbatim so it round-trips exactly. Variants not listed above (e.g. the
``_BIRTH_DEATH`` SPC option or the IGA / ``SET_BOX`` motion options) are not
modelled; like any unsupported keyword they are collected
(``deck.unsupported_names()``) but not written back.
"""

from __future__ import annotations

from ..core.card import Card
from ..core.field import Field, layout_value, number
from ..core.keyword import FieldAccess, Keyword
from ..core.registry import register
from ..core.table import TableBody
from ..io import formats


@register
class BoundaryPrescribedFinalGeometryKeyword(FieldAccess, Keyword):
    """``*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY`` -- prescribed final nodal positions.

    A single header card defines the set id and default load curve / death time;
    each following node card gives a node's final ``X, Y, Z`` plus an optional
    per-node load curve and death time. With ``IBRTH = 1`` (card 2b) the node
    card has a birth time too, after a death time that is then eight wide.

    Examples
    --------
    >>> kw = BoundaryPrescribedFinalGeometryKeyword.from_block(
    ...     "*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY",
    ...     "*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY",
    ...     ["         1         7",
    ...      "     101             1.5             2.5             0.0"])
    >>> kw.bpfgid, kw.lcidf
    (1, 7)
    >>> kw.nodes.column("nid").tolist(), kw.nodes.column("x").tolist()
    ([101], [1.5])
    """
    #: One row per node, each its own entity; the keyword's id is its header.
    compare_collections = {"nodes": "keyed:nid"}

    @property
    def id_value(self):
        """The keyword's id: the pool a node row is compared in."""
        return self.values.get("bpfgid")

    keyword = "*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY"
    identity_fields = ("bpfgid",)
    HEADER = Card(
        Field("bpfgid", int, 10),
        Field("lcidf", int, 10),
        Field("deathd", float, 10),
        Field("ibrth", int, 10),
    )
    NODE_FIELDS = [
        Field("nid", int, 8),
        Field("x", float, 16),
        Field("y", float, 16),
        Field("z", float, 16),
        Field("lcid", int, 8),
        Field("death", float, 16),
    ]
    #: Card 2b (``IBRTH = 1``): ``DEATH`` and ``BIRTH`` share the last sixteen columns.
    NODE_FIELDS_BIRTH = [
        Field("nid", int, 8),
        Field("x", float, 16),
        Field("y", float, 16),
        Field("z", float, 16),
        Field("lcid", int, 8),
        Field("death", float, 8),
        Field("birth", float, 8),
    ]
    #: nid + the first coordinate are always written; trailing zero columns drop.
    NODE_MIN_KEEP = 2

    def __init__(self, name: str, values: dict[str, object], nodes: TableBody) -> None:
        super().__init__(name)
        self.values = dict(values)
        self.nodes = nodes

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        values = cls.HEADER.parse(data[0]) if data else cls.HEADER.parse("")
        birth = values.get("ibrth") == 1
        nodes = TableBody.parse(cls.NODE_FIELDS_BIRTH if birth else cls.NODE_FIELDS,
                                data[1:])
        return cls(name, values, nodes)

    def _node_fields_to_write(self) -> list[Field]:
        fields = self.nodes.fields
        end = len(fields)
        while end > self.NODE_MIN_KEEP:
            col = self.nodes.column(fields[end - 1].name)
            if col.dtype != object and not col.any():
                end -= 1
            else:
                break
        return fields[:end]

    def write(self) -> list[str]:
        return [
            self.name,
            self.HEADER.format(self.values),
            *self.nodes.write(self._node_fields_to_write()),
        ]


class _BoundaryIdKeyword(FieldAccess, Keyword):
    """Shared ``_ID`` (ID + heading) handling for the boundary keywords."""

    def __init__(self, name, values, id_value=None, heading="") -> None:
        super().__init__(name)
        self.values = dict(values)
        self.id_value = id_value
        self.heading = heading

    @property
    def has_id_option(self) -> bool:
        """True when the ``_ID`` option (leading ID + heading card) is present."""
        return self.name.upper().endswith("_ID")

    def _id_lines(self) -> list[str]:
        return [formats.format_id_card(self.id_value, self.heading)] if self.has_id_option else []


@register
class BoundaryPrescribedMotionKeyword(_BoundaryIdKeyword):
    """``*BOUNDARY_PRESCRIBED_MOTION_{NODE,SET,RIGID,RIGID_LOCAL}{,_ID}``.

    An imposed nodal or rigid-body motion. Card 1 is ``TYPEID, DOF, VAD, LCID,
    SF, VID, DEATH, BIRTH``; the offset card after it (``OFFSET1, OFFSET2, LRB,
    NODE1, NODE2``) is the one LS-DYNA expects when ``|DOF|`` is 9, 10 or 11 --
    a motion about an axis offset from the node -- or when ``VAD`` is 4, a
    displacement measured relative to a lead rigid body. Both offsets are
    *lengths*, so a deck that carried them through a unit conversion untouched
    had its axis in the wrong place.

    Whether that card is there follows from card 1, which is read first, so it
    is not guesswork: a deck that writes it anyway under some other DOF still
    round-trips, through :attr:`extra`.

    The other OPTION1 variants (``SET_BOX``, ``SET_LINE``, the IGA ``*_UVW`` and
    ``FACE_XYZ`` forms) each add a card of their own and are not modelled; they
    are reported as unsupported rather than half-read.

    Examples
    --------
    >>> kw = BoundaryPrescribedMotionKeyword.from_block(
    ...     "*BOUNDARY_PRESCRIBED_MOTION_NODE",
    ...     "*BOUNDARY_PRESCRIBED_MOTION_NODE",
    ...     ["       101         3         0         8       1.0"])
    >>> kw.typeid, kw.dof, kw.lcid, kw.sf
    (101, 3, 8, 1.0)
    >>> kw.write()[1]
    '       101         3         0         8       1.0'
    """
    #: Lines the class does not model, kept as text, in card order.
    compare_collections = {"extra": "position"}

    keyword = "*BOUNDARY_PRESCRIBED_MOTION_NODE"
    #: LCID is the load curve it follows -- shared by any number of motions.
    identity_fields = ()
    aliases = [
        "*BOUNDARY_PRESCRIBED_MOTION_SET",
        "*BOUNDARY_PRESCRIBED_MOTION_RIGID",
        # Same cards as RIGID; it prescribes the motion in the body's own
        # local system instead of the global one.
        "*BOUNDARY_PRESCRIBED_MOTION_RIGID_LOCAL",
        "*BOUNDARY_PRESCRIBED_MOTION_NODE_ID",
        "*BOUNDARY_PRESCRIBED_MOTION_SET_ID",
        "*BOUNDARY_PRESCRIBED_MOTION_RIGID_ID",
        "*BOUNDARY_PRESCRIBED_MOTION_RIGID_LOCAL_ID",
    ]
    CARD1 = Card(
        Field("typeid", int, 10),
        Field("dof", int, 10),
        Field("vad", int, 10),
        Field("lcid", int, 10),
        Field("sf", float, 10),
        Field("vid", int, 10),
        Field("death", float, 10),
        Field("birth", float, 10),
    )
    #: The offset card. ``number`` for the three ids, as elsewhere: the manual
    #: types them I and decks write ``0.0`` into them.
    OFFSET_CARD = Card(
        Field("offset1", float, 10),
        Field("offset2", float, 10),
        Field("lrb", number, 10),
        Field("node1", number, 10),
        Field("node2", number, 10),
    )

    def __init__(self, name, values, id_value=None, heading="", extra=None,
                 has_offset: bool = False) -> None:
        super().__init__(name, values, id_value, heading)
        self.extra = list(extra or [])
        #: Whether the offset card was read (and is therefore written back).
        self.has_offset = bool(has_offset)

    @staticmethod
    def _wants_offset(values: dict) -> bool:
        """Whether card 1 calls for the offset card after it."""
        def whole(name):
            try:
                return int(layout_value(values.get(name)))   # &parameter resolved
            except (TypeError, ValueError):
                return None                 # blank, or a parameter that does not resolve
        return abs(whole("dof") or 0) in (9, 10, 11) or whole("vad") == 4

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        index = 0
        id_value, heading = None, ""
        if name.upper().endswith("_ID"):
            if index < len(data):
                id_value, heading = formats.parse_id_card(data[index])
            index += 1
        values = cls.CARD1.parse(data[index]) if index < len(data) else cls.CARD1.parse("")
        index += 1
        has_offset = cls._wants_offset(values) and index < len(data)
        if has_offset:
            values.update(cls.OFFSET_CARD.parse(data[index]))
            index += 1
        return cls(name, values, id_value, heading, data[index:], has_offset)

    def write(self) -> list[str]:
        lines = [self.name, *self._id_lines(), self.CARD1.format(self.values)]
        if self.has_offset:
            lines.append(self.OFFSET_CARD.format(self.values))
        return [*lines, *self.extra]


@register
class BoundarySpcKeyword(_BoundaryIdKeyword):
    """``*BOUNDARY_SPC_{NODE,SET}{,_ID}`` -- nodal single-point constraints.

    One constraint per row (``NID/NSID, CID, DOFX, DOFY, DOFZ, DOFRX, DOFRY,
    DOFRZ``), so several constraints may share one keyword block. With ``_ID`` a
    leading ``ID, HEADING`` card applies to the whole block.

    Examples
    --------
    >>> kw = BoundarySpcKeyword.from_block(
    ...     "*BOUNDARY_SPC_NODE", "*BOUNDARY_SPC_NODE",
    ...     ["         6         0         1         1         1         1         1         1",
    ...      "       542         0         0         1         0         1         0         1"])
    >>> kw.rows.column("nid").tolist()
    [6, 542]
    >>> kw.rows.column("dofx").tolist()
    [1, 0]
    """

    keyword = "*BOUNDARY_SPC_NODE"
    #: One constraint per row, each carrying its node: how the rows are divided
    #: into blocks is layout.
    compare_collections = {"rows": "keyed:nid"}
    compare_set_columns = {"nid": "nsid"}
    aliases = [
        "*BOUNDARY_SPC_SET",
        "*BOUNDARY_SPC_NODE_ID",
        "*BOUNDARY_SPC_SET_ID",
    ]
    FIELDS = [
        Field("nid", int, 10),
        Field("cid", int, 10),
        Field("dofx", int, 10),
        Field("dofy", int, 10),
        Field("dofz", int, 10),
        Field("dofrx", int, 10),
        Field("dofry", int, 10),
        Field("dofrz", int, 10),
    ]

    def __init__(self, name, rows: TableBody, id_value=None, heading="") -> None:
        super().__init__(name, {}, id_value, heading)
        self.rows = rows

    @property
    def is_set(self) -> bool:
        """True for the ``_SET`` option (``NID`` is then a node-set id)."""
        return "_SET" in self.name.upper()

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        index = 0
        id_value, heading = None, ""
        if name.upper().endswith("_ID"):
            if index < len(data):
                id_value, heading = formats.parse_id_card(data[index])
            index += 1
        rows = TableBody.parse(cls.FIELDS, data[index:])
        return cls(name, rows, id_value, heading)

    def write(self) -> list[str]:
        return [self.name, *self._id_lines(), *self.rows.write(self.FIELDS)]
