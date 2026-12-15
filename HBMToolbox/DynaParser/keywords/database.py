"""The ``*DATABASE_*`` keywords.

The ASCII time-history outputs (``*DATABASE_GLSTAT``, ``*DATABASE_ELOUT``, ...)
all share one card: ``DT, BINARY, LCUR, IOOPT, OPTION1..OPTION4`` (``OPTION1`` is
``F/I``, so it keeps its int-or-real form). ``*DATABASE_FORMAT`` is separate
(``IFORM, IBINARY``).
"""

from __future__ import annotations

from ..core.card import Card
from ..core.cards import Cards
from ..core.field import Field, ParameterRef, number
from ..core.keyword import Keyword
from ..core.registry import register
from ..core.structured import CardKeyword
from ..io import formats

_HIST_WIDTH = 10
_HIST_PER_LINE = 8


def _history_id(token: str) -> int | ParameterRef:
    """An id of a history card: an integer, or a ``&parameter`` reference
    (``&N_ClL``) kept as written.

    >>> _history_id("  &N_ClL"), _history_id("  12")
    (ParameterRef(name='N_ClL', raw='&N_ClL'), 12)
    """
    return Field("id", int).parse(token)


def _history_id_text(value, width: int) -> str:
    """``value`` in ``width`` columns: an id right-aligned, a ``&parameter``
    left-aligned (as every reference is written, see :meth:`Field.format`).

    >>> _history_id_text(ParameterRef("N_ClL", "&N_ClL"), 10), _history_id_text(12, 10)
    ('&N_ClL    ', '        12')
    """
    if isinstance(value, ParameterRef):
        return f"{value.raw:<{width}}"
    return f"{int(value):{width}d}"


def _history_data_lines(body_lines) -> list[str]:
    """The payload lines of a ``*DATABASE_HISTORY_*`` block.

    The one-card-per-record layouts read their body the same way -- to the next
    keyword, skipping blanks and ``$`` comments -- so they share this one filter.
    ``*DATABASE_HISTORY_NODE_LOCAL_ID`` is the exception and pairs its cards with
    :meth:`_DatabaseHistoryLocalId._pair_lines` instead.
    """
    return [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]


#: The 17 ASCII-output options sharing the layout below; the first is the
#: registered ``keyword`` and the rest are aliases handled by the same class.
_ASCII_OPTIONS = [
    "*DATABASE_ABSTAT", "*DATABASE_BNDOUT",
    "*DATABASE_CURVOUT", "*DATABASE_DEFORC", "*DATABASE_ELOUT", "*DATABASE_GLSTAT",
    "*DATABASE_JNTFORC", "*DATABASE_MATSUM", "*DATABASE_NCFORC", "*DATABASE_NODFOR",
    "*DATABASE_NODOUT", "*DATABASE_RBDOUT", "*DATABASE_RCFORC", "*DATABASE_RWFORC",
    "*DATABASE_SBTOUT", "*DATABASE_SECFORC", "*DATABASE_SLEOUT", "*DATABASE_SPCFORC",
    "*DATABASE_SWFORC",
]


@register
class DatabaseAsciiKeyword(CardKeyword):
    """A ``*DATABASE_<OPTION>`` ASCII time-history output request.

    One card: output interval ``DT``, ``BINARY`` flag, ``LCUR`` (curve giving the
    interval), ``IOOPT`` and four ``OPTION``/rate-filter fields. ``OPTION1`` may
    be real or integer depending on the database type, so it keeps whichever form
    the deck used.
    """

    keyword = _ASCII_OPTIONS[0]
    aliases = _ASCII_OPTIONS[1:]
    GROUPABLE = False
    CARDS = [
        Card(
            Field("dt", float, 10),
            Field("binary", int, 10),
            Field("lcur", int, 10),
            Field("ioopt", int, 10),
            Field("option1", number, 10),
            Field("option2", int, 10),
            Field("option3", int, 10),
            Field("option4", int, 10),
        ),
    ]


@register
class DatabaseFormatKeyword(CardKeyword):
    """``*DATABASE_FORMAT`` -- binary output format (IFORM, IBINARY)."""

    keyword = "*DATABASE_FORMAT"
    GROUPABLE = False
    CARDS = [Card(Field("iform", int, 10), Field("ibinary", int, 10))]


class _DatabaseCrossSectionKeyword(Keyword):
    """Base for ``*DATABASE_CROSS_SECTION_{PLANE,SET}`` (+ optional ``_ID``).

    With the ``_ID`` option a leading card carries the cross-section id ``CSID``
    (cols 1-10) and a heading (A70). The remaining option cards are parsed into
    named fields (:attr:`values`).

    One section per card set, for as many as the block holds: LS-DYNA reads
    sets until the next ``*``, and without the ``_ID`` option a section *is*
    its position among them -- which is what ``secforc`` reports it under, and
    what a ``*MAT_SPOTWELD`` or a Tibia Index names to find it. Read as a
    single section, every one after the first was dropped on read, and the
    sections after it moved up into ids that were not theirs.
    """

    CARDS: list[Card] = []
    #: Written back under one keyword line, which is how they arrive.
    GROUPABLE = True

    @classmethod
    def _cards_per_section(cls, name: str) -> int:
        """How many lines one section takes: its cards, plus the ID card."""
        return len(cls.CARDS) + name.upper().endswith("_ID")

    @classmethod
    def read_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        step = cls._cards_per_section(name)
        if not data or step <= 0:
            return [cls.from_block(keyword_line, name, data)]
        return [cls.from_block(keyword_line, name, data[at:at + step])
                for at in range(0, len(data), step)]

    def __init__(self, name, values, csid=None, heading=None) -> None:
        super().__init__(name)
        self.values = dict(values)
        self.csid = csid
        self.heading = heading

    def __getitem__(self, key: str) -> object:
        return self.values[key]

    def __setitem__(self, key: str, value: object) -> None:
        self.values[key] = value

    @property
    def is_id(self) -> bool:
        """True when the ``_ID`` option (CSID + heading card) is present."""
        return self.name.upper().endswith("_ID")

    @classmethod
    def option_suffixes(cls) -> list[str]:
        """Name-gated option suffixes (for an editor's toggle buttons).

        One: ``_ID``, which prefixes the option cards with the cross-section id
        and its heading. It is not in ``OPTION_CARDS`` because that card is not
        parsed field-by-field -- :meth:`from_block` reads it into :attr:`csid`
        and :attr:`heading` -- so it has to be named here to be offered.
        """
        return ["_ID"]

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        index = 0
        csid = heading = None
        if name.upper().endswith("_ID"):
            line = data[index] if index < len(data) else ""
            cs = line[:10].strip()
            csid = int(cs) if cs else None
            heading = line[10:].rstrip()
            index += 1
        values: dict[str, object] = {}
        for card in cls.CARDS:
            line = data[index] if index < len(data) else ""
            values.update(card.parse(line))
            index += 1
        return cls(name, values, csid, heading)

    def write(self) -> list[str]:
        lines = [self.name]
        if self.is_id:
            cs = "" if self.csid is None else f"{self.csid:10d}"
            lines.append(f"{cs}{self.heading or ''}".rstrip())
        for card in self.CARDS:
            lines.append(card.format(self.values))
        return lines


class _DatabaseCard1Keyword(Keyword):
    """A ``*DATABASE_*`` keyword whose first card is parsed into named fields
    (:attr:`values`) with any further cards kept verbatim (:attr:`extra`)."""

    CARD1: Card

    def __init__(self, name, values, extra=None) -> None:
        super().__init__(name)
        self.values = dict(values)
        self.extra = extra if isinstance(extra, Cards) else Cards.parse(extra or [])

    def __getitem__(self, key: str) -> object:
        return self.values[key]

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        values = cls.CARD1.parse(data[0]) if data else cls.CARD1.parse("")
        return cls(name, values, data[1:])

    def write(self) -> list[str]:
        return [self.name, self.CARD1.format(self.values), *self.extra.write()]


@register
class DatabaseBinaryD3plot(_DatabaseCard1Keyword):
    """``*DATABASE_BINARY_D3PLOT`` -- d3plot output (further cards kept verbatim)."""
    compare_collections = {"extra": "position"}

    keyword = "*DATABASE_BINARY_D3PLOT"
    #: A run setting although PSETID names a part set (see ``merge.is_model_wide``).
    MODEL_WIDE = True
    identity_fields = ()                 # CID is a coordinate system it refers to
    CARD1 = Card(
        Field("dt", number, 10),    # DT/CYCL (F/I)
        Field("lcdt", int, 10),     # LCDT/NR
        Field("beam", int, 10),
        Field("npltc", int, 10),
        Field("psetid", int, 10),
        Field("cid", int, 10),
        Field("nskip", int, 10),
    )


@register
class DatabaseBinaryIntfor(DatabaseBinaryD3plot):
    """``*DATABASE_BINARY_INTFOR`` -- contact interface database (same Card 1)."""
    compare_collections = {"extra": "position"}

    keyword = "*DATABASE_BINARY_INTFOR"
    aliases: list[str] = []


_EXTENT_CARD1 = Card(
    Field("neiph", int, 10), Field("neips", int, 10), Field("maxint", int, 10),
    Field("strflg", int, 10), Field("sigflg", int, 10), Field("epsflg", int, 10),
    Field("rltflg", int, 10), Field("engflg", int, 10),
)


@register
class DatabaseExtentBinary(_DatabaseCard1Keyword):
    """``*DATABASE_EXTENT_BINARY`` -- d3plot content (Cards 2-4 kept verbatim)."""
    compare_collections = {"extra": "position"}

    keyword = "*DATABASE_EXTENT_BINARY"
    CARD1 = _EXTENT_CARD1


@register
class DatabaseExtentD3part(_DatabaseCard1Keyword):
    """``*DATABASE_EXTENT_D3PART`` -- d3part content (further cards kept verbatim)."""
    compare_collections = {"extra": "position"}

    keyword = "*DATABASE_EXTENT_D3PART"
    CARD1 = _EXTENT_CARD1


class _DatabaseHistoryList(Keyword):
    """``*DATABASE_HISTORY_*`` / ``*_SET`` -- a flat list of entity (or set) ids.

    The ids (nodes, elements, or set ids for the ``_SET`` forms) are written eight
    per card (I10), terminated by the next keyword. Stored as :attr:`ids`.

    This is the manual's Case I: every option that carries neither ``ID`` nor
    ``LOCAL`` (``*DATABASE_HISTORY_NODE``, ``_SHELL``, ``_SOLID``, ``_BEAM``,
    ``_DISCRETE`` and their ``_SET`` forms).
    """
    #: The requested ids, in output order: order counts, an inserted id is one difference.
    compare_collections = {"ids": "sequence"}
    #: Each block adds its ids to the output: two blocks are one list.
    compare_pool = "ids"

    LIST_TRUNCATES_ON_BLANK = True  # read to the next keyword; a blank truncates it

    def __init__(self, name: str, ids) -> None:
        super().__init__(name)
        self.ids = list(ids)

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = _history_data_lines(body_lines)
        width = formats.eff_width(_HIST_WIDTH)
        ids: list[int] = []
        for line in data:
            for raw in formats.split_card(line, width, _HIST_PER_LINE):
                token = raw.strip()
                if token:
                    ids.append(_history_id(token))
        return cls(name, ids)

    def write(self) -> list[str]:
        lines = [self.name]
        width = formats.eff_width(_HIST_WIDTH)
        for start in range(0, len(self.ids), _HIST_PER_LINE):
            chunk = self.ids[start:start + _HIST_PER_LINE]
            lines.append("".join(_history_id_text(v, width) for v in chunk))
        return lines


class _DatabaseHistoryId(Keyword):
    """``*DATABASE_HISTORY_*_ID`` -- one ``(id, heading)`` per card (ID I10 + A70).

    Each entity gets a descriptive heading written into ``d3hsp``/``nodout``/
    ``elout``. Stored as :attr:`entries`, a list of ``(id, heading)`` pairs.

    This is the manual's Case II: the ``ID`` option without ``LOCAL``
    (``*DATABASE_HISTORY_NODE_ID``, ``_SHELL_ID``, ``_SOLID_ID``, ``_BEAM_ID``,
    ``_DISCRETE_ID``).
    """
    compare_collections = {"entries": "sequence"}
    #: Each block adds its entries to the output: two blocks are one list.
    compare_pool = "entries"

    LIST_TRUNCATES_ON_BLANK = True  # read to the next keyword; a blank truncates it

    def __init__(self, name: str, entries) -> None:
        super().__init__(name)
        self.entries = list(entries)

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = _history_data_lines(body_lines)
        width = formats.eff_width(_HIST_WIDTH)
        entries: list[tuple[int, str]] = []
        for line in data:
            id_text = line[:width].strip()
            if not id_text:
                continue
            entries.append((_history_id(id_text), line[width:].rstrip()))
        return cls(name, entries)

    def write(self) -> list[str]:
        lines = [self.name]
        width = formats.eff_width(_HIST_WIDTH)
        for ident, heading in self.entries:
            lines.append(f"{_history_id_text(ident, width)}{heading}".rstrip())
        return lines


class _DatabaseHistoryLocal(Keyword):
    """``*DATABASE_HISTORY_NODE_LOCAL`` / ``_NODE_SET_LOCAL`` -- nodal output in a
    local system.

    The manual's Case III card 1c: ``ID, CID, REF, HFO``, four I10 fields, one
    card per node (or per node set). ``CID`` is the ``*DEFINE_COORDINATE_*`` the
    nodout output is written in, ``REF`` selects how that system follows the
    model (0 fixed, 1 projected, 2 attached to the system's first node) and
    ``HFO`` also writes the node to ``nodouthf``. Stored as :attr:`entries`, a
    list of ``(id, cid, ref, hfo)`` tuples.

    Only ``NODE`` has ``LOCAL`` forms -- there is no ``*DATABASE_HISTORY_SHELL_-
    LOCAL`` or ``_SOLID_LOCAL`` -- because the option chooses a coordinate system
    for *nodal* output.
    """
    compare_collections = {"entries": "sequence"}
    #: Each block adds its entries to the output: two blocks are one list.
    compare_pool = "entries"

    LIST_TRUNCATES_ON_BLANK = True  # read to the next keyword; a blank truncates it

    #: Card 1c's fields, in order. All I10, all defaulting to 0 when left off.
    LOCAL_FIELDS = ("id", "cid", "ref", "hfo")

    def __init__(self, name: str, entries) -> None:
        super().__init__(name)
        self.entries = [tuple(record) for record in entries]

    @classmethod
    def _read_local(cls, line: str) -> tuple[int, ...]:
        """Card 1c as ``(id, cid, ref, hfo)``; fields left off the card read 0."""
        width = formats.eff_width(_HIST_WIDTH)
        count = len(cls.LOCAL_FIELDS)
        raw = (formats.split_card(line, width, count) + [""] * count)[:count]
        return tuple(_history_id(token) if token.strip() else 0 for token in raw)

    @staticmethod
    def _write_local(record) -> str:
        """Card 1c for one ``(id, cid, ref, hfo)`` record.

        All four fields are written even when trailing ones are zero: they are
        flags, not an optional card, so an explicit 0 says what the deck means.
        """
        width = formats.eff_width(_HIST_WIDTH)
        return "".join(_history_id_text(v, width) for v in record)

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        return cls(name, [cls._read_local(line)
                          for line in _history_data_lines(body_lines)])

    def write(self) -> list[str]:
        return [self.name, *(self._write_local(record) for record in self.entries)]


class _DatabaseHistoryLocalId(_DatabaseHistoryLocal):
    """``*DATABASE_HISTORY_NODE_LOCAL_ID`` -- card 1c plus a heading card.

    Combining ``LOCAL`` with ``ID`` makes each node a *pair* of cards: card 1c
    (``ID, CID, REF, HFO``) and then card 1c.1, which holds nothing but the
    ``A70`` heading. Stored as :attr:`entries`, a list of
    ``(id, cid, ref, hfo, heading)`` tuples -- the same records as
    :class:`_DatabaseHistoryLocal` with the heading appended.

    A trailing card 1c without its heading is read as an empty heading rather
    than dropped, so a truncated block still round-trips the nodes it does name.
    """

    @classmethod
    def _pair_lines(cls, body_lines) -> list[str]:
        """The block's cards, keeping a blank heading card but not block padding.

        This layout is the one that cannot just drop blank lines the way
        :func:`_history_data_lines` does. A heading card may legitimately be
        empty, and dropping it would pair every card 1c after it with the wrong
        heading -- writing such a record out and reading it back would land the
        headings one record off (and hit a heading where an id belongs). So only
        ``$`` comments go, plus the blank lines padding the end of the block.
        """
        lines = [ln for ln in body_lines if not ln.lstrip().startswith("$")]
        while lines and not lines[-1].strip():
            lines.pop()
        return lines

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = cls._pair_lines(body_lines)
        entries = []
        # Card 1c and card 1c.1 alternate, so the block is walked two lines at a
        # time -- the heading is a whole card of its own, not a field of card 1c.
        for i in range(0, len(data), 2):
            heading = data[i + 1].rstrip() if i + 1 < len(data) else ""
            entries.append((*cls._read_local(data[i]), heading))
        return cls(name, entries)

    def write(self) -> list[str]:
        lines = [self.name]
        for record in self.entries:
            lines.append(self._write_local(record[:-1]))
            lines.append(record[-1].rstrip())
        return lines


# The NODE / SHELL / SOLID / BEAM / DISCRETE options of *DATABASE_HISTORY_OPTION.
# Each option picks one of the three card layouts above, so the classes are one
# line each. LOCAL is a NODE-only option (it names the coordinate system nodal
# output is written in); the element options have the plain, _ID and _SET forms
# only.
@register
class DatabaseHistoryNode(_DatabaseHistoryList):
    """``*DATABASE_HISTORY_NODE`` -- node ids for nodout/d3thdt output."""

    keyword = "*DATABASE_HISTORY_NODE"


@register
class DatabaseHistoryNodeId(_DatabaseHistoryId):
    """``*DATABASE_HISTORY_NODE_ID`` -- node ids (each with a heading) for nodout."""

    keyword = "*DATABASE_HISTORY_NODE_ID"


@register
class DatabaseHistoryNodeLocal(_DatabaseHistoryLocal):
    """``*DATABASE_HISTORY_NODE_LOCAL`` -- nodout output in a local system."""

    keyword = "*DATABASE_HISTORY_NODE_LOCAL"


@register
class DatabaseHistoryNodeLocalId(_DatabaseHistoryLocalId):
    """``*DATABASE_HISTORY_NODE_LOCAL_ID`` -- as ``_LOCAL``, plus a heading card."""

    keyword = "*DATABASE_HISTORY_NODE_LOCAL_ID"


@register
class DatabaseHistoryNodeSet(_DatabaseHistoryList):
    """``*DATABASE_HISTORY_NODE_SET`` -- node-set ids for nodout/d3thdt output."""

    keyword = "*DATABASE_HISTORY_NODE_SET"


@register
class DatabaseHistoryNodeSetLocal(_DatabaseHistoryLocal):
    """``*DATABASE_HISTORY_NODE_SET_LOCAL`` -- node sets output in a local system."""

    keyword = "*DATABASE_HISTORY_NODE_SET_LOCAL"


@register
class DatabaseHistoryShell(_DatabaseHistoryList):
    """``*DATABASE_HISTORY_SHELL`` -- shell ids for elout/d3thdt output."""

    keyword = "*DATABASE_HISTORY_SHELL"


@register
class DatabaseHistoryShellId(_DatabaseHistoryId):
    """``*DATABASE_HISTORY_SHELL_ID`` -- shell ids (each with a heading) for elout."""

    keyword = "*DATABASE_HISTORY_SHELL_ID"


@register
class DatabaseHistoryShellSet(_DatabaseHistoryList):
    """``*DATABASE_HISTORY_SHELL_SET`` -- shell-set ids for elout/d3thdt output."""

    keyword = "*DATABASE_HISTORY_SHELL_SET"


@register
class DatabaseHistorySolid(_DatabaseHistoryList):
    """``*DATABASE_HISTORY_SOLID`` -- solid ids for elout/d3thdt output."""

    keyword = "*DATABASE_HISTORY_SOLID"


@register
class DatabaseHistorySolidId(_DatabaseHistoryId):
    """``*DATABASE_HISTORY_SOLID_ID`` -- solid ids (each with a heading) for elout."""

    keyword = "*DATABASE_HISTORY_SOLID_ID"


@register
class DatabaseHistorySolidSet(_DatabaseHistoryList):
    """``*DATABASE_HISTORY_SOLID_SET`` -- solid-set ids for elout/d3thdt output."""

    keyword = "*DATABASE_HISTORY_SOLID_SET"


@register
class DatabaseHistoryBeam(_DatabaseHistoryList):
    """``*DATABASE_HISTORY_BEAM`` -- beam ids for elout/d3thdt output."""

    keyword = "*DATABASE_HISTORY_BEAM"


@register
class DatabaseHistoryBeamId(_DatabaseHistoryId):
    """``*DATABASE_HISTORY_BEAM_ID`` -- beam ids (each with a heading) for elout."""

    keyword = "*DATABASE_HISTORY_BEAM_ID"


@register
class DatabaseHistoryBeamSet(_DatabaseHistoryList):
    """``*DATABASE_HISTORY_BEAM_SET`` -- beam-set ids for elout/d3thdt output."""

    keyword = "*DATABASE_HISTORY_BEAM_SET"


@register
class DatabaseHistoryDiscrete(_DatabaseHistoryList):
    """``*DATABASE_HISTORY_DISCRETE`` -- discrete-element ids for deforc output."""

    keyword = "*DATABASE_HISTORY_DISCRETE"


@register
class DatabaseHistoryDiscreteId(_DatabaseHistoryId):
    """``*DATABASE_HISTORY_DISCRETE_ID`` -- discrete ids (each with a heading) for deforc."""

    keyword = "*DATABASE_HISTORY_DISCRETE_ID"


@register
class DatabaseHistoryDiscreteSet(_DatabaseHistoryList):
    """``*DATABASE_HISTORY_DISCRETE_SET`` -- discrete-set ids for deforc output."""

    keyword = "*DATABASE_HISTORY_DISCRETE_SET"


@register
class DatabaseCrossSectionPlane(_DatabaseCrossSectionKeyword):
    """``*DATABASE_CROSS_SECTION_PLANE`` (+ ``_ID``) -- section from a cutting plane."""

    keyword = "*DATABASE_CROSS_SECTION_PLANE"
    aliases = ["*DATABASE_CROSS_SECTION_PLANE_ID"]
    CARDS = [
        Card(
            Field("psid", int, 10),
            Field("xct", float, 10), Field("yct", float, 10), Field("zct", float, 10),
            Field("xch", float, 10), Field("ych", float, 10), Field("zch", float, 10),
            Field("radius", float, 10),
        ),
        Card(
            Field("xhev", float, 10), Field("yhev", float, 10), Field("zhev", float, 10),
            Field("lenl", float, 10), Field("lenm", float, 10),
            # ``number``: the manual types these I, and a deck that writes the
            # flags as "0.0" would otherwise have them written back as "0".
            Field("id", number, 10), Field("itype", number, 10),
        ),
    ]


@register
class DatabaseCrossSectionSet(_DatabaseCrossSectionKeyword):
    """``*DATABASE_CROSS_SECTION_SET`` (+ ``_ID``) -- section from node/element sets."""

    keyword = "*DATABASE_CROSS_SECTION_SET"
    aliases = ["*DATABASE_CROSS_SECTION_SET_ID"]
    CARDS = [
        Card(
            Field("nsid", int, 10), Field("hsid", int, 10), Field("bsid", int, 10),
            Field("ssid", int, 10), Field("tsid", int, 10), Field("dsid", int, 10),
            Field("id", int, 10), Field("itype", int, 10),
        ),
    ]
