"""``*DEFINE_TABLE`` and the rest of the table family (planning section 6b).

Every form is a header carrying ``TBID`` -- plus ``SFA`` / ``OFFA``, which scale
the table's own column as ``SFA x (value + OFFA)`` -- followed by one row per
sampled value. What each value is *filed against* is the whole of the difference
between them:

* ``*DEFINE_TABLE`` -- nothing. The curve for a value is the next
  ``*DEFINE_CURVE`` in the file, matched by position, and LS-DYNA requires those
  curves to follow the table unbroken. This module models that relationship
  rather than the position: a table **owns** the curves that follow it, each
  entry is a ``(value, curve_id)`` pair, and on write the owned curves are
  emitted right after the table (never in the generic ``*DEFINE_CURVE`` slot).
* ``*DEFINE_TABLE_2D`` -- a curve id per row, so the curves may sit anywhere in
  the deck and be shared between tables. Nothing is owned and nothing is moved.
* ``*DEFINE_TABLE_3D``, and ``*DEFINE_TABLE_4D`` through ``_9D`` -- a *table* id
  per row, one dimension down: how a family of curves is indexed by two
  parameters and more (temperature over strain rate over strain).
* ``*DEFINE_TABLE_COMPACT`` -- the same multi-dimensional table written flat,
  one ordinate with its NVAR abscissa values per row. LS-DYNA expands it into
  the ``_{X}D`` nest on read; this reads it as the card stands, which is what a
  round-trip needs.
* ``*DEFINE_TABLE_MATRIX`` -- a ``*DEFINE_TABLE`` whose numbers live in a
  comma-separated file beside the deck. That file is **not** read here: the
  keyword carries its name, the matrix shape and the row / column scales, and
  the data stays where the solver picks it up.

All of them share one id space with ``*DEFINE_CURVE`` and ``*DEFINE_FUNCTION``
("functions, tables and load curves may not share common IDs"), which is why
every form answers to :attr:`TableKeyword.tbid` and is indexed by it in
:attr:`~HBMToolbox.DynaParser.model.graph.ModelGraph.curves` -- and why the ids
in a ``_2D`` or ``_3D`` row resolve against that same index.
"""

from __future__ import annotations

import re

from ..core.card import Card
from ..core.field import Field, whole
from ..core.keyword import FieldAccess, Keyword
from ..core.registry import register
from ..core.structured import CardKeyword
from ..core.table import TableBody
from .define import DefineCurveKeyword, split_titled

#: The header every value-per-row table form carries: its id, and the scale and
#: offset applied to its own column (``SFA x (value + OFFA)``, as on a curve).
_TABLE_HEADER = Card(Field("tbid", int, 10), Field("sfa", float, 10),
                     Field("offa", float, 10))


def _gap(tag: str) -> Field:
    """The unused first column of a continuation card -- always written blank."""
    return Field(f"_r_{tag}", str, 10, reserved=True)



def _table_value(value):
    """A table's abscissa value: a float, or a ``&parameter`` reference kept."""
    from ..core.field import ParameterRef

    return value if isinstance(value, ParameterRef) else float(value)

class TableKeyword(Keyword):
    """Base for every ``*DEFINE_TABLE*`` form: a keyword known by its ``TBID``.

    It exists so the rest of the library can ask "is this a table, and what is
    its id" without listing the five forms -- the model graph indexes tables into
    the curve id space, the unit conversion resolves a table from the field that
    references it, and both would otherwise carry a tuple of classes that a new
    form has to be remembered into.
    """

    #: The field carrying the table's own id, the way ``ID_FIELD`` names a
    #: ``*DEFINE_FUNCTION``'s -- both are read by the graph's curve index.
    ID_FIELD = "tbid"

    @property
    def tbid(self) -> object:
        """The table id, from whichever card storage this form keeps it in."""
        store = getattr(self, "header", None)
        if not isinstance(store, dict):
            store = getattr(self, "values", None)
        return store.get(self.ID_FIELD) if isinstance(store, dict) else None


@register
class DefineTableKeyword(TableKeyword):
    """``*DEFINE_TABLE`` -- abscissa values, each paired with a load curve.

    The curves are matched to the values by position and are *owned* by the
    table: they are taken out of the deck's curve list on read
    (:func:`~HBMToolbox.DynaParser.keywords.define_table.couple_tables`) and
    written back out immediately after the table, in entry order, because that
    is where LS-DYNA insists on finding them.
    """
    #: Abscissa values and the owned curves, matched by position, in ascending order.
    compare_collections = {"values": "sequence", "curves": "sequence"}

    keyword = "*DEFINE_TABLE"
    HAS_TITLE_OPTION = True
    LIST_TRUNCATES_ON_BLANK = True  # value list read to next keyword; a blank truncates it
    HEADER = _TABLE_HEADER
    VALUE = Field("value", float, 20)

    def __init__(self, name, header, values, title=None, curves=None) -> None:
        super().__init__(name)
        self.header = dict(header)
        # A value may be a ``&parameter`` (a strain rate set per load case):
        # kept as written, like any field.
        self.values: list = [_table_value(v) for v in values]
        self.curves: list[DefineCurveKeyword] = list(curves or [])
        self.title = title

    @property
    def entries(self) -> list[tuple[float, object]]:
        """The ``(value, curve_id)`` pairs (curve_id is None if uncoupled)."""
        return [
            (value, self.curves[i].lcid if i < len(self.curves) else None)
            for i, value in enumerate(self.values)
        ]

    def add_entry(self, value: float, curve: DefineCurveKeyword) -> None:
        """Append a ``(value, curve)`` entry; the curve is owned by the table."""
        self.values.append(_table_value(value))
        self.curves.append(curve)

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        title, data = split_titled(name, body_lines, cls.HAS_TITLE_OPTION)
        header = cls.HEADER.parse(data[0]) if data else cls.HEADER.parse("")
        values = [cls.VALUE.parse(line) for line in data[1:]]
        return cls(name, header, values, title)

    def write(self) -> list[str]:
        lines = [self.name]
        if self.title is not None:
            lines.append(self.title)
        lines.append(self.HEADER.format(self.header))
        lines.extend(self.VALUE.format(value).rstrip() for value in self.values)
        for curve in self.curves:  # owned curves follow the table, in order
            lines.extend(curve.write())
        return lines


class _ValueIdTableKeyword(TableKeyword):
    """A table whose rows pair a ``VALUE`` with the id it is filed against.

    ``*DEFINE_TABLE_2D`` names a curve, ``*DEFINE_TABLE_3D`` (and ``_{X}D``) a
    table one dimension down; the card is the same and so is everything here.
    The ids are answered through :attr:`curve_refs` -- the protocol a
    ``*DEFINE_CURVE_FUNCTION`` uses for the references buried in its expression
    -- because they live in a table column rather than in a card field, and so
    would be invisible to a pass that only scans ``values``. Answering it is what
    gets these tables resolved, reduced and checked for dangling ids without any
    of those passes naming the class.
    """
    #: (value, id) rows in ascending value order.
    compare_collections = {"rows": "sequence"}

    HAS_TITLE_OPTION = True
    #: The rows are read to the next keyword, so a stray blank line truncates them.
    LIST_TRUNCATES_ON_BLANK = True
    HEADER = _TABLE_HEADER
    #: The row card, in the 20-column fields a curve's points use.
    ROW_FIELDS: list[Field] = []
    #: The row field holding the id (``curveid`` / ``tableid``).
    REF_FIELD = ""

    def __init__(self, name, header, rows: TableBody, title=None) -> None:
        super().__init__(name)
        self.header = dict(header)
        self.rows = rows
        self.title = title

    @property
    def values(self) -> list[float]:
        """The values the rows file their ids under, in row order."""
        return self.rows.column("value").tolist()

    @property
    def curve_refs(self) -> list[object]:
        """The curve / table ids this table names, in row order.

        Named for the protocol rather than for this keyword: the model graph
        resolves the same attribute on a ``*DEFINE_CURVE_FUNCTION``, so an id
        written in a table column is followed, reduced and reported dangling by
        the passes that already exist.
        """
        return self.rows.column(self.REF_FIELD).tolist()

    @property
    def entries(self) -> list[tuple[float, object]]:
        """The ``(value, id)`` pairs, in row order."""
        return list(zip(self.values, self.curve_refs, strict=True))

    def add_entry(self, value: float, ref) -> None:
        """Append a ``(value, id)`` row. ``ref`` is an id, a curve or a table."""
        target = ref
        if isinstance(ref, Keyword):
            target = getattr(ref, "lcid", None)
            if target is None:
                target = getattr(ref, "tbid", None)
        self.rows = self.rows.appended({"value": [float(value)],
                                        self.REF_FIELD: [int(target)]})

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        title, data = split_titled(name, body_lines, cls.HAS_TITLE_OPTION)
        header = cls.HEADER.parse(data[0]) if data else cls.HEADER.parse("")
        return cls(name, header, TableBody.parse(cls.ROW_FIELDS, data[1:]), title)

    def write(self) -> list[str]:
        lines = [self.name]
        if self.title is not None:
            lines.append(self.title)
        lines.append(self.HEADER.format(self.header))
        lines.extend(self.rows.write(self.ROW_FIELDS))
        return lines


@register
class DefineTable2DKeyword(_ValueIdTableKeyword):
    """``*DEFINE_TABLE_2D`` -- each value filed against a curve *id*.

    The difference from ``*DEFINE_TABLE`` is ownership: the curve is named, not
    positional, so it may be defined anywhere in the deck and referenced by
    several tables. Nothing is consumed out of the deck's curve list and nothing
    is written back inside the table.

    Examples
    --------
    >>> kw = DefineTable2DKeyword.from_block(
    ...     "*DEFINE_TABLE_2D", "*DEFINE_TABLE_2D",
    ...     ["       900       1.0       0.0",
    ...      "                 0.0                 100",
    ...      "                 1.0                 200"])
    >>> kw.tbid, kw.entries
    (900, [(0.0, 100), (1.0, 200)])
    >>> kw.write()[2]
    '                 0.0                 100'
    """

    keyword = "*DEFINE_TABLE_2D"
    ROW_FIELDS = [Field("value", float, 20), Field("curveid", int, 20)]
    REF_FIELD = "curveid"


@register
class DefineTable3DKeyword(_ValueIdTableKeyword):
    """``*DEFINE_TABLE_3D`` and ``*DEFINE_TABLE_{4..9}D`` -- values filed against tables.

    One class for all of them because the card is one card: the manual's
    ``*DEFINE_TABLE_{X}D`` says it "works in the same way as
    ``*DEFINE_TABLE_3D``, but with a higher dimensionality", and the only thing
    the name adds is how many parameters the nest below indexes
    (:attr:`dimension`). Each row names a table one dimension down -- a ``_4D``
    names ``_3D`` tables, a ``_3D`` names plain ``*DEFINE_TABLE`` tables -- and
    may live anywhere in the deck.

    Examples
    --------
    >>> kw = DefineTable3DKeyword.from_block(
    ...     "*DEFINE_TABLE_4D", "*DEFINE_TABLE_4D",
    ...     ["     10000",
    ...      "                80.0                1000",
    ...      "               200.0                2000"])
    >>> kw.dimension, kw.tbid, kw.curve_refs
    (4, 10000, [1000, 2000])
    """

    keyword = "*DEFINE_TABLE_3D"
    aliases = [f"*DEFINE_TABLE_{n}D" for n in range(4, 10)]
    ROW_FIELDS = [Field("value", float, 20), Field("tableid", int, 20)]
    REF_FIELD = "tableid"
    #: The X in ``*DEFINE_TABLE_XD``, wherever the name still carries it.
    _DIMENSION = re.compile(r"\*DEFINE_TABLE_(\d)D", re.IGNORECASE)

    @property
    def dimension(self) -> int | None:
        """How many parameters the nest under this table indexes (3 for ``_3D``)."""
        match = self._DIMENSION.search(self.name)
        return int(match.group(1)) if match else None


@register
class DefineTableCompactKeyword(FieldAccess, TableKeyword):
    """``*DEFINE_TABLE_COMPACT`` -- a multi-dimensional table written flat.

    One row per ordinate value, carrying the NVAR abscissa values it belongs to
    (``O1, A1.1 ... A1.NVAR``), instead of the nest of ``_{X}D`` tables, tables
    and curves the same data needs in the other forms -- LS-DYNA builds exactly
    that nest out of it on read. Three optional cards, each switched on by a flag
    on card 1, come between the header and the rows: the history-variable numbers
    (``MATHIS``), the per-variable discretisation / extrapolation / interpolation
    digits (``INEXETC``) and the scale factors (``ISCALE``). Above seven
    variables each of those cards -- and every row -- is continued on a second
    card holding variables 8 and 9. So the card count follows NVAR and the flags
    rather than the keyword name, which is why this class parses itself instead
    of declaring a fixed sequence of cards.

    A blank abscissa column is kept blank. The manual lets one be left undefined
    (dropping a history variable out of the table), and writing back the zero it
    is not would file every row under a variable value of zero -- a different
    table that reads as the same one.

    Examples
    --------
    >>> kw = DefineTableCompactKeyword.from_block(
    ...     "*DEFINE_TABLE_COMPACT", "*DEFINE_TABLE_COMPACT",
    ...     ["     10000         2       201",
    ...      "     360.0       0.0       0.0",
    ...      "     570.0       0.3       0.0",
    ...      "     470.0       0.0     100.0"])
    >>> kw.tbid, kw.nvar, kw.lcint, len(kw.points)
    (10000, 2, 201, 3)
    >>> kw.points.column("a2").tolist()
    [0.0, 0.0, 100.0]
    >>> kw.write()[1]
    '     10000         2       201'
    """
    compare_collections = {"points": "sequence"}

    keyword = "*DEFINE_TABLE_COMPACT"
    HAS_TITLE_OPTION = True
    #: The point rows are read to the next keyword; a blank line truncates them.
    LIST_TRUNCATES_ON_BLANK = True
    CARD1 = Card(Field("tbid", int, 10), Field("nvar", int, 10), Field("lcint", int, 10),
                 Field("mathis", int, 10), Field("inexetc", int, 10),
                 Field("iscale", int, 10))
    HISTORY = Card(_gap("his"), *(Field(f"his{i}", int, 10) for i in range(1, 8)))
    HISTORY_WIDE = Card(_gap("his2"), Field("his8", int, 10), Field("his9", int, 10))
    SETTINGS = Card(_gap("ixe"), *(Field(f"ixe{i}", int, 10) for i in range(1, 8)))
    SETTINGS_WIDE = Card(_gap("ixe2"), Field("ixe8", int, 10), Field("ixe9", int, 10))
    SCALING = Card(Field("sfo", float, 10),
                   *(Field(f"sfa{i}", float, 10) for i in range(1, 8)))
    SCALING_WIDE = Card(_gap("sfa"), Field("sfa8", float, 10), Field("sfa9", float, 10))
    POINT = Card(Field("o", float, 10), *(Field(f"a{i}", float, 10) for i in range(1, 8)))
    POINT_WIDE = Card(_gap("pt"), Field("a8", float, 10), Field("a9", float, 10))
    #: The point table's columns -- the ordinate, then every abscissa variable.
    POINT_FIELDS = [Field("o", float, 10),
                    *(Field(f"a{i}", float, 10) for i in range(1, 10))]
    #: ``(flag, card, continuation)`` per optional card, in the order they are read.
    OPTIONAL_CARDS = (("mathis", HISTORY, HISTORY_WIDE),
                      ("inexetc", SETTINGS, SETTINGS_WIDE),
                      ("iscale", SCALING, SCALING_WIDE))

    def __init__(self, name, values, points: TableBody, title=None) -> None:
        super().__init__(name)
        self.values = dict(values)
        self.points = points
        self.title = title

    @property
    def variables(self) -> int | None:
        """NVAR -- the abscissa variables per row (None if it is a ``&parameter``)."""
        return whole(self.values.get("nvar"))

    @property
    def is_wide(self) -> bool:
        """Whether NVAR > 7, so the optional cards are continued on a second card."""
        nvar = self.variables
        return nvar is not None and nvar > 7

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        title, data = split_titled(name, body_lines, cls.HAS_TITLE_OPTION)
        values = cls.CARD1.parse(data[0]) if data else cls.CARD1.parse("")
        index = 1
        nvar = whole(values.get("nvar"))
        wide = nvar is not None and nvar > 7
        for flag, card, continuation in cls.OPTIONAL_CARDS:
            if whole(values.get(flag)) != 1:
                continue
            if index < len(data):
                values.update(card.parse(data[index]))
                index += 1
            if wide and index < len(data):
                values.update(continuation.parse(data[index]))
                index += 1
        # A point row's ordinate is always given, and a continuation card starts
        # with the blank column that carries no ordinate -- so the rows are split
        # on what is written rather than on NVAR, which may be a &parameter.
        rows: list[dict] = []
        for line in data[index:]:
            row = cls.POINT.parse(line)
            if row.get("o") is None and rows:
                rows[-1].update(cls.POINT_WIDE.parse(line))
            else:
                rows.append(row)
        points = TableBody.from_columns(
            cls.POINT_FIELDS,
            {f.name: [row.get(f.name) for row in rows] for f in cls.POINT_FIELDS})
        return cls(name, values, points, title)

    def write(self) -> list[str]:
        lines = [self.name]
        if self.title is not None:
            lines.append(self.title)
        lines.append(self.CARD1.format(self.values))
        wide = self.is_wide
        for flag, card, continuation in self.OPTIONAL_CARDS:
            if whole(self.values.get(flag)) != 1:
                continue
            lines.append(card.format(self.values))
            if wide:
                lines.append(continuation.format(self.values))
        if not wide:
            lines.extend(self.points.write(self.POINT.fields))
            return lines
        columns = self.points.columns
        for index in range(len(self.points)):
            row = {name: column[index] for name, column in columns.items()}
            lines.append(self.POINT.format(row))
            lines.append(self.POINT_WIDE.format(row))
        return lines


@register
class DefineTableMatrixKeyword(CardKeyword, TableKeyword):
    """``*DEFINE_TABLE_MATRIX`` -- a table read from a comma-separated file.

    Card 1 names the file, card 2 states the matrix shape and how its numbers are
    scaled and offset (row and column headers and the values themselves, each
    ``S x (value + O)`` as everywhere else). A negative NROW transposes it, which
    swaps which axis becomes the table's values and which its curves'.

    The file is not read here. It is the solver's input, may not be beside the
    deck this library was pointed at, and reading it would turn one keyword into
    a table plus a family of curves that the deck does not contain -- so the
    ``filename`` field is carried as written and the numbers stay in the file.

    Examples
    --------
    >>> kw = DefineTableMatrixKeyword.from_block(
    ...     "*DEFINE_TABLE_MATRIX", "*DEFINE_TABLE_MATRIX",
    ...     ["      1000file.txt", "        -4         5"])
    >>> kw.tbid, kw.filename, kw.nrow, kw.ncol, kw.transposed
    (1000, 'file.txt', -4, 5, True)
    """

    keyword = "*DEFINE_TABLE_MATRIX"
    GROUPABLE = False            # one per keyword line: see the note in define.py
    HAS_TITLE_OPTION = True
    CARDS = [
        Card(Field("tbid", int, 10), Field("filename", str, 70)),
        Card(Field("nrow", int, 10), Field("ncol", int, 10),
             Field("srow", float, 10), Field("scol", float, 10),
             Field("sval", float, 10), Field("orow", float, 10),
             Field("ocol", float, 10), Field("oval", float, 10)),
    ]

    @property
    def transposed(self) -> bool:
        """Whether NROW is negative, which swaps rows and columns on read."""
        nrow = whole(self.values.get("nrow"))
        return nrow is not None and nrow < 0


def couple_tables(deck) -> None:
    """Attach the curves following each ``*DEFINE_TABLE`` to that table.

    Consumes the consecutive ``*DEFINE_CURVE`` keywords immediately after each
    table (one per table value), removing them from the deck and its include
    files so they are emitted only as part of the table. Only the plain
    ``*DEFINE_TABLE`` does this: every other form of the family names its curves
    or sub-tables by id, so nothing there is positional and nothing is consumed.
    """
    kept = []
    keywords = deck.keywords
    i = 0
    while i < len(keywords):
        kw = keywords[i]
        if type(kw) is DefineTableKeyword and not kw.curves:
            needed = len(kw.values)
            curves = []
            j = i + 1
            while j < len(keywords) and len(curves) < needed \
                    and isinstance(keywords[j], DefineCurveKeyword):
                curves.append(keywords[j])
                j += 1
            kw.curves = curves
            for curve in curves:
                src = curve.source_include
                if src is not None and curve in src.keywords:
                    src.keywords.remove(curve)
            kept.append(kw)
            i = j
        else:
            kept.append(kw)
            i += 1
    deck.keywords = kept
