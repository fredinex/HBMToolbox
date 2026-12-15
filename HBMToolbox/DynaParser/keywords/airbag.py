"""The ``*AIRBAG_*`` keywords.

Implemented: ``*AIRBAG_SIMPLE_AIRBAG_MODEL`` (+ the ``_ID`` option). The shared
"core" Card 1 (``SID, SIDTYP, RBID, VSCA, PSCA, VINI, MWD, SPSF``) is parsed into
named fields; the remaining cards (the RBID-dependent Card 2 group and the model
Cards 3/4) are preserved verbatim, since which of them appear depends on field
values (``RBID``, ``CV``).

Also implemented: ``*AIRBAG_REFERENCE_GEOMETRY`` and its ``_BIRTH`` / ``_RDT`` /
``_ID`` options -- the unstretched reference configuration of a folded bag, given
as ``*NODE``-style reference coordinates.

Also implemented: ``*AIRBAG_SHELL_REFERENCE_GEOMETRY`` and its ``_RDT`` / ``_ID``
options -- the same idea given per shell (``EID, PID, N1..N4``) instead of per
node.
"""

from __future__ import annotations

import numpy as np

from ..core.card import Card
from ..core.cards import Cards
from ..core.field import Field, layout_value, number
from ..core.keyword import Keyword
from ..core.registry import register, register_family
from ..core.table import TableBody


def _is_negative(value) -> bool:
    """Whether ``RBID`` asks for the sensor cards rather than a subroutine."""
    try:
        return int(layout_value(value)) < 0     # a &parameter resolved while read
    except (TypeError, ValueError):
        return False                    # blank, or a parameter that does not resolve


@register
class AirbagSimpleAirbagModel(Keyword):
    """``*AIRBAG_SIMPLE_AIRBAG_MODEL`` (+ ``_ID``) -- a simple uniform-pressure airbag.

    With the ``_ID`` option a leading card carries the airbag id ``ABID`` (cols
    1-10) and a heading (A70).

    Cards 1, 3 and 4 are parsed into :attr:`values`. Card 3 is the gas -- the
    heat capacities, the input temperature, the exit hole, and the ambient
    pressure and density -- which is most of what a unit conversion has to
    reach in an airbag; kept verbatim it was silently left in the units the
    deck came in.

    Card 2 is the inflator, and its shape follows ``RBID``.

    For ``RBID`` < 0 it is the three sensor cards, and they are fields: the
    accelerations, the velocity change and the displacement increment that set
    the inflator off, plus how long the acceleration has to be exceeded for.
    Every one of those carries a unit, so a deck that kept them verbatim went
    through a unit conversion with its trigger still in the old system --
    and a bag at the wrong threshold does not fire late, it fires or it does
    not.

    For ``RBID`` > 0 it is a user subroutine's N constants, five to a card, and
    they stay verbatim in :attr:`inflator`. Their number varies and nothing
    here can say what any of them means; what it can do is count the lines,
    which is what card 3 needs to be found at all.

    Card 4 follows ``CV``: the full gas card when ``CV`` is zero, and the
    single ``LOU`` when it is not (the manual's 4a / 4b).
    """
    #: Trailing cards the class does not model: tokens, in card order.
    compare_collections = {"extra": "position"}

    keyword = "*AIRBAG_SIMPLE_AIRBAG_MODEL"
    aliases = ["*AIRBAG_SIMPLE_AIRBAG_MODEL_ID"]
    CARD1 = Card(
        Field("sid", int, 10),
        Field("sidtyp", int, 10),
        Field("rbid", int, 10),
        Field("vsca", float, 10),
        Field("psca", float, 10),
        Field("vini", float, 10),
        Field("mwd", float, 10),
        Field("spsf", float, 10),
    )

    #: Card 3 -- the gas. Always present.
    CARD3 = Card(
        Field("cv", float, 10),
        Field("cp", float, 10),
        Field("t", float, 10),
        Field("lcid", number, 10),
        Field("mu", float, 10),
        Field("area", float, 10),
        Field("pe", float, 10),
        Field("ro", float, 10),
    )
    #: Card 4a -- read when ``CV`` is zero: the gas is given by its molar
    #: constants instead of by its heat capacities.
    CARD4A = Card(
        Field("lou", number, 10),
        Field("t_ext", float, 10),
        Field("a", float, 10),
        Field("b", float, 10),
        Field("mw", float, 10),
        Field("gasc", float, 10),
    )
    #: Card 4b -- read when ``CV`` is not zero.
    CARD4B = Card(Field("lou", number, 10))
    #: Cards 2b.1 - 2b.3, read when ``RBID`` < 0: what the inflator waits for.
    SENSOR_CARDS = (
        Card(Field("ax", float, 10), Field("ay", float, 10),
             Field("az", float, 10), Field("amag", float, 10),
             Field("tdur", float, 10)),
        Card(Field("dvx", float, 10), Field("dvy", float, 10),
             Field("dvz", float, 10), Field("dvmag", float, 10)),
        Card(Field("ux", float, 10), Field("uy", float, 10),
             Field("uz", float, 10), Field("umag", float, 10)),
    )

    def __init__(self, name, values, abid=None, heading=None, extra=None,
                 inflator=None) -> None:
        super().__init__(name)
        self.values = dict(values)
        self.abid = abid
        self.heading = heading
        #: Card 2, whatever shape ``RBID`` gave it, kept as it was written.
        self.inflator = (inflator if isinstance(inflator, Cards)
                         else Cards.parse(inflator or []))
        self.extra = extra if isinstance(extra, Cards) else Cards.parse(extra or [])

    def __getitem__(self, key: str) -> object:
        return self.values[key]

    @property
    def is_id(self) -> bool:
        """True when the ``_ID`` option (ABID + heading card) is present."""
        return self.name.upper().endswith("_ID")

    @staticmethod
    def _inflator_lines(rbid, data, index: int) -> int:
        """How many card-2 lines ``RBID`` calls for, from *index*.

        Counted rather than parsed: what is on them is a user subroutine's
        arguments or an inflator's kinematics, and neither is this library's
        to name. But card 3 sits after them, so the count has to be right or
        the gas card is read out of a vector.
        """
        try:
            rbid = int(rbid)
        except (TypeError, ValueError):
            return 0                    # a parameter reference: nothing to count
        if rbid > 0:
            # Card 2a is N, then N constants five to a card.
            head = data[index] if index < len(data) else ""
            try:
                count = int(head[:10].strip() or 0)
            except ValueError:
                count = 0
            return 1 + max(0, -(-count // 5))
        return 0                        # RBID < 0 is read as fields, not counted

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        index = 0
        abid = heading = None
        if name.upper().endswith("_ID"):
            line = data[index] if index < len(data) else ""
            ab = line[:10].strip()
            abid = int(ab) if ab else None
            heading = line[10:].rstrip()
            index += 1
        values = cls.CARD1.parse(data[index]) if index < len(data) else cls.CARD1.parse("")
        index += 1

        span = cls._inflator_lines(values.get("rbid"), data, index)
        inflator = data[index:index + span]
        index += span
        if _is_negative(values.get("rbid")):
            for card in cls.SENSOR_CARDS:
                values.update(card.parse(data[index] if index < len(data) else ""))
                index += 1

        if index < len(data):
            values.update(cls.CARD3.parse(data[index]))
            index += 1
            card4 = cls.CARD4A if not values.get("cv") else cls.CARD4B
            if index < len(data):
                values.update(card4.parse(data[index]))
                index += 1
        return cls(name, values, abid, heading, data[index:], inflator)

    def write(self) -> list[str]:
        lines = [self.name]
        if self.is_id:
            ab = "" if self.abid is None else f"{self.abid:10d}"
            lines.append(f"{ab}{self.heading or ''}".rstrip())
        lines.append(self.CARD1.format(self.values))
        lines.extend(self.inflator.write())
        if _is_negative(self.values.get("rbid")):
            for card in self.SENSOR_CARDS:
                lines.append(card.format(self.values))
        # Card 3 is required, so it is written whenever anything of it is
        # known -- a bag read without one had none, and gains none here.
        if any(self.values.get(f.name) is not None for f in self.CARD3.fields):
            lines.append(self.CARD3.format(self.values))
            card4 = self.CARD4A if not self.values.get("cv") else self.CARD4B
            if any(self.values.get(f.name) is not None for f in card4.fields):
                lines.append(card4.format(self.values))
        lines.extend(self.extra.write())
        return lines


@register
@register_family("*AIRBAG_REFERENCE_GEOMETRY_")
class AirbagReferenceGeometryKeyword(Keyword):
    """``*AIRBAG_REFERENCE_GEOMETRY`` (+ ``_BIRTH`` / ``_RDT`` / ``_ID``).

    The unstretched reference configuration of an airbag: since the stresses
    depend only on the deformation gradient, giving the *unfolded* geometry here
    means the distortions of the folded input mesh do not affect the inflated
    shape. The body is a list of ``NID, X, Y, Z`` cards in ``*NODE`` layout
    (I8 + 3xE16), one per node whose reference position differs from its ``*NODE``
    position, read up to the next ``*`` keyword.

    The three keyword options each change the block:

    ``_ID``
        adds a leading card ``ID, SX, SY, SZ, NIDO, IOUT`` (scale factors per
        direction, origin node and an output flag), parsed into :attr:`values`.
    ``_BIRTH``
        adds a leading card carrying :attr:`birth`, the time before which the
        reference geometry is not used.
    ``_RDT``
        a flag only (no card): base the time step on the reference geometry.

    When both are present the ID card precedes the birth card, matching the
    manual's card order.

    Examples
    --------
    >>> from HBMToolbox.DynaParser import read_string
    >>> deck = read_string(
    ...     "*KEYWORD\\n*AIRBAG_REFERENCE_GEOMETRY\\n"
    ...     "       1             1.0             0.0             0.0\\n*END\\n")
    >>> rg = deck.filter("*AIRBAG_REFERENCE_GEOMETRY")[0]
    >>> rg.reference_nodes()[0]
    (1, 1.0, 0.0, 0.0)
    """
    #: One row per node; pooled over the blocks (a node's reference position).
    compare_collections = {"rows": "keyed:nid"}

    @property
    def id_value(self):
        """The ``_ID`` option's id (``None`` without it): the pool a row is compared in."""
        return self.values.get("id")

    keyword = "*AIRBAG_REFERENCE_GEOMETRY"
    LIST_TRUNCATES_ON_BLANK = True  # one node per line; a blank truncates the list

    #: Leading card for the ``_ID`` option. SX/SY/SZ default to 1.0 and IOUT to 0;
    #: a blank NIDO means "the first NID in this keyword" (resolved by LS-DYNA).
    ID_CARD = Card(
        Field("id", int, 10),
        Field("sx", float, 10, default=1.0),
        Field("sy", float, 10, default=1.0),
        Field("sz", float, 10, default=1.0),
        Field("nido", int, 10),
        Field("iout", int, 10, default=0),
    )
    #: Leading card for the ``_BIRTH`` option.
    BIRTH_CARD = Card(Field("birth", float, 10, default=0.0))
    #: Node cards -- the ``*NODE`` layout (the manual's "format 2").
    FIELDS = [Field("nid", int, 8), Field("x", float, 16),
              Field("y", float, 16), Field("z", float, 16)]

    def __init__(self, name: str, rows: TableBody | None = None, values=None,
                 birth: float | None = None) -> None:
        super().__init__(name)
        if rows is None:
            rows = TableBody(self.FIELDS, {
                "nid": np.array([], dtype=np.int64),
                "x": np.array([], dtype=np.float64),
                "y": np.array([], dtype=np.float64),
                "z": np.array([], dtype=np.float64)}, 0)
        self.rows = rows
        self.values = dict(values or {})
        self.birth = birth

    def __getitem__(self, key: str) -> object:
        return self.values[key]

    @property
    def is_id(self) -> bool:
        """True when the ``_ID`` option (leading ID/scale card) is present."""
        return "_ID" in self._options

    @property
    def is_birth(self) -> bool:
        """True when the ``_BIRTH`` option (leading birth-time card) is present."""
        return "_BIRTH" in self._options

    @property
    def is_rdt(self) -> bool:
        """True when the ``_RDT`` option is present (a flag; it adds no card)."""
        return "_RDT" in self._options

    @property
    def _options(self) -> str:
        """The option suffix of the name, e.g. ``"_BIRTH_RDT"`` (upper case)."""
        return self.name.upper()[len(self.keyword):]

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        upper = name.upper()
        index = 0
        values: dict[str, object] = {}
        birth: float | None = None
        # Card order per the manual: the ID card first, then the birth card.
        if "_ID" in upper[len(cls.keyword):]:
            values = cls.ID_CARD.parse(data[index] if index < len(data) else "")
            index += 1
        if "_BIRTH" in upper[len(cls.keyword):]:
            line = data[index] if index < len(data) else ""
            birth = cls.BIRTH_CARD.parse(line)["birth"]
            index += 1
        return cls(name, TableBody.parse(cls.FIELDS, data[index:]), values, birth)

    def reference_nodes(self) -> list[tuple[int, float, float, float]]:
        """The reference positions as ``[(nid, x, y, z), ...]``."""
        cols = self.rows.columns
        return [(int(cols["nid"][i]), float(cols["x"][i]),
                 float(cols["y"][i]), float(cols["z"][i]))
                for i in range(len(self.rows))]

    def add_reference_node(self, nid: int, x: float, y: float,
                           z: float) -> AirbagReferenceGeometryKeyword:
        """Append one reference node ``(nid, x, y, z)``; chainable.

        Adding many nodes? Use :meth:`add_reference_nodes` -- this one grows the
        columns per call, so a loop over it is quadratic.
        """
        return self.add_reference_nodes([nid], [x], [y], [z])

    def add_reference_nodes(self, nid, x, y, z) -> AirbagReferenceGeometryKeyword:
        """Append many reference nodes at once from four equal-length sequences.

        One concatenate per column, so this costs a single copy of the table
        instead of one per node -- the difference between milliseconds and
        seconds once a bag's reference mesh reaches tens of thousands of nodes.
        Chainable.
        """
        self.rows = self.rows.appended({
            "nid": np.asarray(nid, dtype=np.int64).ravel(),
            "x": np.asarray(x, dtype=np.float64).ravel(),
            "y": np.asarray(y, dtype=np.float64).ravel(),
            "z": np.asarray(z, dtype=np.float64).ravel()})
        return self

    def write(self) -> list[str]:
        lines = [self.name]
        if self.is_id:
            lines.append(self.ID_CARD.format(self.values))
        if self.is_birth:
            lines.append(self.BIRTH_CARD.format({"birth": self.birth}))
        lines.extend(self.rows.write(self.FIELDS))
        return lines


@register
@register_family("*AIRBAG_SHELL_REFERENCE_GEOMETRY_")
class AirbagShellReferenceGeometryKeyword(Keyword):
    """``*AIRBAG_SHELL_REFERENCE_GEOMETRY`` (+ ``_RDT`` / ``_ID``, either order).

    The reference geometry of an airbag given per shell: each row ``EID, PID,
    N1..N4`` names a ``*ELEMENT_SHELL`` (``EID``) and the four nodes whose
    ``*NODE`` / ``*AIRBAG_REFERENCE_GEOMETRY`` positions are its unstretched
    shape. ``PID`` is not used by LS-DYNA (0 or blank is fine). Read up to the
    next ``*`` keyword.

    The rows are *not* elements of the model -- they only point at shells that
    ``*ELEMENT_SHELL`` defines -- so this is a plain keyword with a table and not
    an ``_ElementKeyword``: it adds nothing to element lookups, counts or the
    viewer, and a shell id appearing here is a reference, not a duplicate.

    ``_ID``
        adds a leading card ``ID, SX, SY, SZ, NID, IOUT``, that of
        :class:`AirbagReferenceGeometryKeyword` with the origin node named
        ``NID`` (parsed into :attr:`values`; blank means the first node of this
        keyword).
    ``_RDT``
        a flag only (no card): base the time step on the reference geometry.

    Examples
    --------
    >>> from HBMToolbox.DynaParser import read_string
    >>> deck = read_string(
    ...     "*KEYWORD\\n*AIRBAG_SHELL_REFERENCE_GEOMETRY\\n"
    ...     "       1       0       1       2       3       4\\n*END\\n")
    >>> deck.filter("*AIRBAG_SHELL_REFERENCE_GEOMETRY")[0].reference_shells()[0]
    (1, 0, 1, 2, 3, 4)
    """
    #: One row per shell; pooled over the blocks (a shell's reference nodes).
    compare_collections = {"rows": "keyed:eid"}

    keyword = "*AIRBAG_SHELL_REFERENCE_GEOMETRY"
    LIST_TRUNCATES_ON_BLANK = True  # one shell per line; a blank truncates the list

    #: The ``_ID`` card: the sibling's, except that the manual names the origin
    #: node ``NID`` here and ``NIDO`` there.
    ID_CARD = Card(
        Field("id", int, 10),
        Field("sx", float, 10, default=1.0),
        Field("sy", float, 10, default=1.0),
        Field("sz", float, 10, default=1.0),
        Field("nid", int, 10),
        Field("iout", int, 10, default=0),
    )
    #: Shell cards -- the ``*ELEMENT_SHELL`` layout (I8 each, 10-column format).
    FIELDS = [Field("eid", int, 8), Field("pid", int, 8),
              Field("n1", int, 8), Field("n2", int, 8),
              Field("n3", int, 8), Field("n4", int, 8)]

    @property
    def id_value(self):
        """The ``_ID`` option's id (``None`` without it): the pool a row is compared in."""
        return self.values.get("id")

    def __init__(self, name: str, rows: TableBody | None = None, values=None) -> None:
        super().__init__(name)
        if rows is None:
            rows = TableBody(self.FIELDS, {
                f.name: np.array([], dtype=np.int64) for f in self.FIELDS}, 0)
        self.rows = rows
        self.values = dict(values or {})

    def __getitem__(self, key: str) -> object:
        return self.values[key]

    @property
    def is_id(self) -> bool:
        """True when the ``_ID`` option (leading ID/scale card) is present."""
        return "_ID" in self._options

    @property
    def is_rdt(self) -> bool:
        """True when the ``_RDT`` option is present (a flag; it adds no card)."""
        return "_RDT" in self._options

    @property
    def _options(self) -> str:
        """The option suffix of the name, e.g. ``"_RDT_ID"`` (upper case)."""
        return self.name.upper()[len(self.keyword):]

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        values: dict[str, object] = {}
        index = 0
        if "_ID" in name.upper()[len(cls.keyword):]:
            values = cls.ID_CARD.parse(data[0] if data else "")
            index = 1
        return cls(name, TableBody.parse(cls.FIELDS, data[index:]), values)

    def reference_shells(self) -> list[tuple[int, int, int, int, int, int]]:
        """The rows as ``[(eid, pid, n1, n2, n3, n4), ...]``."""
        cols = self.rows.columns
        return [tuple(int(cols[f.name][i]) for f in self.FIELDS)
                for i in range(len(self.rows))]

    def add_reference_shells(self, eid, pid, n1, n2, n3, n4
                             ) -> AirbagShellReferenceGeometryKeyword:
        """Append many shells at once from six equal-length sequences; chainable.

        One concatenate per column, so a bag of tens of thousands of shells costs
        a single copy of the table rather than one per shell.
        """
        self.rows = self.rows.appended({
            name: np.asarray(col, dtype=np.int64).ravel()
            for name, col in zip(("eid", "pid", "n1", "n2", "n3", "n4"),
                                 (eid, pid, n1, n2, n3, n4), strict=True)})
        return self

    def add_reference_shell(self, eid: int, pid: int, n1: int, n2: int, n3: int,
                            n4: int) -> AirbagShellReferenceGeometryKeyword:
        """Append one shell; chainable. For many, use :meth:`add_reference_shells`."""
        return self.add_reference_shells([eid], [pid], [n1], [n2], [n3], [n4])

    def write(self) -> list[str]:
        lines = [self.name]
        if self.is_id:
            lines.append(self.ID_CARD.format(self.values))
        lines.extend(self.rows.write(self.FIELDS))
        return lines
