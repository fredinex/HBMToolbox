"""The ``*ELEMENT_*`` keywords (columnar connectivity).

Each element keyword stores its cards in a :class:`~HBMToolbox.DynaParser.core.table.TableBody`.
Trailing node columns that are zero for every element are dropped on write, so a
4-node ``*ELEMENT_SHELL`` (N5-N8 unused) round-trips without padding.

Implemented here: ``*ELEMENT_SOLID`` (+ ``_ORTHO``), ``*ELEMENT_TSHELL`` (+ ``_BETA``,
``_COMPOSITE``), ``*ELEMENT_SHELL`` (+ ``_THICKNESS``, ``_BETA``, ``_MCID``,
``_OFFSET``, ``_DOF``, ``_SHL4_TO_SHL8`` in any combination, or
``_COMPOSITE`` / ``_COMPOSITE_LONG``),
``*ELEMENT_BEAM`` with all of its option cards (``_THICKNESS``, ``_SECTION``,
``_SCALAR`` / ``_SCALR``, ``_PID``, ``_OFFSET``, ``_ORIENTATION``, ``_WARPAGE``,
``_ELBOW``, in any combination), ``*ELEMENT_BEAM_PULLEY``, ``*ELEMENT_DISCRETE``
(+ ``_LCO``),
``*ELEMENT_MASS`` (+ ``_NODE_SET`` / ``_PART``), ``*ELEMENT_INERTIA``
(+ ``_OFFSET``), ``*ELEMENT_PLOTEL`` and the seat-belt family -- the belt element
itself and its five devices (``_ACCELEROMETER``, ``_PRETENSIONER``,
``_RETRACTOR``, ``_SENSOR``, ``_SLIPRING``).

An option that adds a card *per element* (the beam's, the shell's)
interleaves it with the connectivity, so such a block is read and written a row
at a time rather than through the bulk path. ``_COMPOSITE`` goes further: each
element carries its *own* ply stack, of a length stated nowhere -- see
:class:`_CompositePlies`.
"""

from __future__ import annotations

import numpy as np

from ..core.card import Card
from ..core.field import Field, number
from ..core.keyword import FieldAccess, Keyword
from ..core.registry import register
from ..core.structured import CardKeyword
from ..core.table import TableBody, as_lines
from ..io import formats


class _ElementKeyword(Keyword):
    """Shared columnar storage for element keywords.

    Subclasses set ``keyword``, ``FIELDS``, ``MIN_KEEP`` (number of leading
    fields always written) and ``NODE_FIELDS`` (the connectivity columns).
    """

    FIELDS: list[Field] = []
    MIN_KEEP: int = 0
    NODE_FIELDS: list[str] = []
    GROUPABLE = True
    ACCEPTS_RAW = True  # bulk: read_block takes the raw block bytes (Rust path)
    LIST_TRUNCATES_ON_BLANK = True  # one element per line; a blank truncates the list

    def __init__(self, name: str, table: TableBody) -> None:
        super().__init__(name)
        self.table = table

    @classmethod
    def from_block(cls, keyword_line: str, name: str, body_lines: list[str]) -> _ElementKeyword:
        return cls(name, TableBody.parse(cls.FIELDS, body_lines))

    @classmethod
    def family(cls) -> str:
        """Short element-family label -- ``"shell"``, ``"solid"``, ``"beam"``, ...

        An element's identity in LS-DYNA is ``(family, id)``: ids may repeat across
        families (a shell and a solid can both be element 5), so the family is what
        tells them apart. Derived from the class, so ``*ELEMENT_SHELL`` and
        ``*ELEMENT_SHELL_THICKNESS`` -- the same class -- share the family ``shell``.
        A classmethod so a caller holding only the keyword *class* (not an instance)
        can still name the family it locates.
        """
        return cls.__name__.removeprefix("Element").removesuffix("Keyword").lower()

    @property
    def kind(self) -> str:
        """This element's family label; see :meth:`family`."""
        return self.family()

    @property
    def ids(self) -> np.ndarray:
        """Element ids as an ``(N,)`` array."""
        return self.table.column(self.FIELDS[0].name)

    @property
    def connectivity(self) -> np.ndarray:
        """Node ids as an ``(N, k)`` array (the element's node columns).

        Built on each access: ``np.column_stack`` allocates and fills the whole
        ``(N, k)`` block, which on a million-element solid part is a hundred
        megabytes a call. Worth it to read the block, or a good share of it, at
        once -- but not to reach one element. Use :meth:`row_nodes` for that, and
        :meth:`rows_connectivity` for a selection of rows.
        """
        cols = [self.table.column(name) for name in self.NODE_FIELDS]
        return np.column_stack(cols) if cols else np.empty((len(self.table), 0), dtype=np.int64)

    def row_nodes(self, row: int) -> list[int]:
        """Node ids of the element in ``row``, zero padding dropped.

        Reads that one row out of each node column, where :attr:`connectivity`
        would first build the whole block's matrix to index a single line of it.
        The cost is the element's own node count rather than the block's, which is
        what a by-id lookup (:meth:`Deck.get_shell` and the rest of that family)
        should cost.
        """
        table = self.table
        nodes = [int(table.column(name)[row]) for name in self.NODE_FIELDS]
        return [n for n in nodes if n != 0]

    def rows_connectivity(self, rows: np.ndarray) -> np.ndarray:
        """Connectivity of ``rows`` as an ``(len(rows), k)`` array.

        Gathers the selected rows column by column, so the working set is the
        selection and not the block it comes from -- the difference between a
        part's own elements and every element beside them, for the part-scoped
        queries in :mod:`~HBMToolbox.DynaParser.model.graph`.
        """
        cols = [self.table.column(name)[rows] for name in self.NODE_FIELDS]
        return np.column_stack(cols) if cols else np.empty((len(rows), 0), dtype=np.int64)

    def _fields_to_write(self) -> list[Field]:
        end = len(self.FIELDS)
        while end > self.MIN_KEEP:
            column = self.table.column(self.FIELDS[end - 1].name)
            if np.issubdtype(column.dtype, np.number) and not column.any():
                end -= 1
            else:
                break
        return self.FIELDS[:end]

    def write(self) -> list[str]:
        if len(self.table) == 0:
            return [self.name]
        return [self.name, *self.table.write(self._fields_to_write())]

    def write_body_text(self) -> str | None:
        """This block's cards as one string, for the writer's bulk path.

        ``None`` means "no fast path here" -- the writer then renders the block
        line by line as usual. See :meth:`TableBody.write_text`.
        """
        if len(self.table) == 0:
            return None
        return self.table.write_text(self._fields_to_write())


def _check_interleaved(name: str, lines: int, step: int, cards) -> None:
    """Raise when an interleaved block does not hold whole elements.

    A keyword option that adds a card *per element* pairs its rows with the
    connectivity by position, so a block cut off mid-element cannot be written
    back at all -- the missing card can be neither invented nor dropped without
    losing the element. Said here, while the file and the line are still known,
    rather than by the writer much later with nothing to point at: a field that
    will not parse is already refused this way, and a card that is not there is
    the same kind of broken input.
    """
    if step > 1 and lines % step:
        raise ValueError(
            f"{step} cards per element ({', '.join(cards)}) but the block holds "
            f"{lines}, which is {lines % step} card(s) short of a whole element")


def _first_data_line(body) -> str | None:
    """The first line of a block that is neither blank nor a ``$`` comment.

    Walks a raw-bytes body (the Rust read path) line by line without decoding or
    splitting the rest of it, so asking the question of a million-element block
    costs one line.
    """
    if isinstance(body, (bytes, bytearray)):
        pos, size = 0, len(body)
        while pos <= size:
            end = body.find(b"\n", pos)
            if end < 0:
                end = size
            line = bytes(body[pos:end]).decode("utf-8")
            if line.strip() and not line.lstrip().startswith("$"):
                return line
            pos = end + 1
        return None
    for line in body:
        if line.strip() and not line.lstrip().startswith("$"):
            return line
    return None


#: A ``_COMPOSITE`` card: two plies, MID / THICK / B each, the fourth column
#: blank -- which is how a ply card is told from an element's (R16 19-101).
_PLY_CARD = Card(Field("mid1", int, 10), Field("thick1", float, 10), Field("b1", float, 10),
                 Field("_gap", float, 10, reserved=True),
                 Field("mid2", int, 10), Field("thick2", float, 10), Field("b2", float, 10))
#: A ``_COMPOSITE_LONG`` card: one ply, with a ply id for post-processing.
_PLY_CARD_LONG = Card(Field("mid1", int, 10), Field("thick1", float, 10),
                      Field("b1", float, 10), Field("_gap", float, 10, reserved=True),
                      Field("plyid1", int, 10))


def _is_ply_card(line: str) -> bool:
    """Whether a card of a ``_COMPOSITE`` block is a ply card, not an element's.

    The manual's rule: "The fourth field must be zero or blank to be
    interpreted as a [ply] card". On an element card columns 31-40 hold the end
    of N2 and all of N3, which a shell or thick shell always has -- so the
    test cannot misfire on a well-formed element. Free format reads the fourth
    token instead.
    """
    if "," in line:
        tokens = line.split(",")
        fourth = tokens[3] if len(tokens) > 3 else ""
    else:
        fourth = line[30:40]
    fourth = fourth.strip()
    if not fourth:
        return True
    try:
        return float(fourth) == 0.0
    except ValueError:                  # "12      34": the tail of N2 and N3
        return False


class _CompositePlies:
    """The ``_COMPOSITE`` option shared by ``*ELEMENT_SHELL`` and ``*ELEMENT_TSHELL``.

    Every element carries its own through-thickness stack -- one ply per
    integration point, bottom-most first, as many as the element's cards hold
    ("the number of plies varies from element to element"). That is not a
    column of the connectivity table, so the stacks are one flat
    :attr:`plies` table (``mid``, ``thick``, ``b``, and ``plyid`` for the
    shell's ``_LONG`` form) with :attr:`ply_offsets` saying where each
    element's run starts: element ``row``'s plies are rows
    ``ply_offsets[row]:ply_offsets[row + 1]``. The connectivity stays in
    :attr:`table`, so everything that reads an element block reads this one.

    ``MID = -1`` with zero thickness is the manual's placeholder for a ply
    missing from this element; it is kept as written and names no material.
    A ply whose three fields are all blank is not a ply: a two-ply card whose
    second half is empty holds one.
    """

    PLY_FIELDS = [Field("mid", int, 10), Field("thick", float, 10), Field("b", float, 10)]
    PLY_FIELDS_LONG = [*PLY_FIELDS, Field("plyid", int, 10)]

    #: Set by the subclass's ``__init__``.
    plies: TableBody | None
    ply_offsets: np.ndarray | None

    @property
    def is_composite(self) -> bool:
        return "_COMPOSITE" in self.name.upper()

    @property
    def is_long(self) -> bool:
        return "_COMPOSITE_LONG" in self.name.upper()

    @classmethod
    def _read_composite(cls, name, body_lines):
        """``(connectivity, plies, offsets)`` out of a ``_COMPOSITE`` block."""
        lines = [ln for ln in as_lines(body_lines)
                 if ln.strip() and not ln.lstrip().startswith("$")]
        long = "_COMPOSITE_LONG" in name.upper()
        card, slots = (_PLY_CARD_LONG, (1,)) if long else (_PLY_CARD, (1, 2))
        fields = cls.PLY_FIELDS_LONG if long else cls.PLY_FIELDS
        conn: list[str] = []
        counts: list[int] = []
        plies: dict[str, list] = {f.name: [] for f in fields}
        for line in lines:
            if not _is_ply_card(line):
                conn.append(line)
                counts.append(0)
                continue
            if not conn:
                raise ValueError(f"{name}: a ply card before the first element")
            values = card.parse(line)
            for i in slots:
                ply = {f.name: values.get(f"{f.name}{i}") for f in fields}
                if i > 1 and not any(ply[k] for k in ("mid", "thick", "b")):
                    continue                    # the empty second half of a card
                for f in fields:
                    default = 0 if f.ftype is int else 0.0
                    plies[f.name].append(default if ply[f.name] is None else ply[f.name])
                counts[-1] += 1
        offsets = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)]).astype(np.int64)
        return (TableBody.parse(cls.FIELDS, conn),
                TableBody.from_columns(fields, plies), offsets)

    def _write_composite(self) -> list[str]:
        offsets = self.ply_offsets
        if offsets is None or self.plies is None or len(offsets) != len(self.table) + 1 \
                or int(offsets[-1]) != len(self.plies):
            raise ValueError(f"{self.name}: the ply stacks do not match the "
                             f"{len(self.table)} elements (ply_offsets out of step)")
        card, step = (_PLY_CARD_LONG, 1) if self.is_long else (_PLY_CARD, 2)
        columns = self.plies.columns
        names = [f.name for f in self.plies.fields]
        lines = [self.name]
        for row, conn in enumerate(self.table.write(self._fields_to_write())):
            lines.append(conn)
            lo, hi = int(offsets[row]), int(offsets[row + 1])
            for start in range(lo, hi, step):
                values = {f"{name}{k}": columns[name][p]
                          for k, p in enumerate(range(start, min(start + step, hi)), 1)
                          for name in names}
                lines.append(card.format(values))
        return lines

    # -- reading the stacks -------------------------------------------------------
    def plies_of(self, row: int) -> list[dict]:
        """Element ``row``'s plies, bottom-most first, as ``{field: value}`` dicts."""
        if self.plies is None:
            return []
        lo, hi = int(self.ply_offsets[row]), int(self.ply_offsets[row + 1])
        columns = self.plies.columns
        return [{name: columns[name][p].item() if hasattr(columns[name][p], "item")
                 else columns[name][p] for name in columns} for p in range(lo, hi)]

    @property
    def ply_rows(self) -> np.ndarray:
        """The element row each ply belongs to -- the ``(P,)`` companion of :attr:`plies`."""
        counts = np.diff(self.ply_offsets)
        return np.repeat(np.arange(len(counts)), counts)

    def ply_sum(self, weights=None) -> np.ndarray:
        """Per element, the sum over its plies of ``thick x weights`` (``(N,)``).

        With no weights, the laminate thickness -- which for a composite shell
        *is* the shell's thickness ("the summation of the integration point
        thicknesses"). With a per-ply density, its mass per unit area.
        """
        thick = np.asarray(self.plies.column("thick"), dtype=np.float64)
        if weights is not None:
            thick = thick * np.asarray(weights, dtype=np.float64)
        return np.bincount(self.ply_rows, weights=thick, minlength=len(self.table))

    # -- keeping the stacks in step with the rows --------------------------------
    def select_plies(self, rows) -> tuple[TableBody, np.ndarray]:
        """``(plies, offsets)`` for the elements ``rows``, in that order."""
        rows = np.asarray(rows, dtype=np.int64)
        counts = np.diff(self.ply_offsets)[rows]
        starts = self.ply_offsets[:-1][rows]
        total = int(counts.sum())
        within = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        gather = np.repeat(starts, counts) + within
        columns = {name: col[gather] for name, col in self.plies.columns.items()}
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        return TableBody(self.plies.fields, columns, total), offsets

    def append_plies(self, rows) -> None:
        """Copy the stacks of ``rows`` onto the end, for rows just appended as copies."""
        extra, extra_offsets = self.select_plies(rows)
        columns = {name: np.concatenate([col, extra.columns[name]])
                   for name, col in self.plies.columns.items()}
        self.plies = TableBody(self.plies.fields, columns, len(self.plies) + len(extra))
        self.ply_offsets = np.concatenate(
            [self.ply_offsets, self.ply_offsets[-1] + extra_offsets[1:]])


def _nodes(count: int) -> list[Field]:
    return [Field(f"n{i}", int, 8) for i in range(1, count + 1)]


@register
class ElementSolidKeyword(_ElementKeyword):
    """``*ELEMENT_SOLID`` (+ ``_ORTHO``), in either of its two card layouts.

    The manual's standard (Manual Vol. I R16, ``*ELEMENT_SOLID``) is *two* cards
    per element: card 1 EID, PID; card 2 N1..N10 (all I8). The one-card layout
    EID, PID, N1..N8 is the obsolete 940-970 form, still accepted for 4-8 node
    elements and by far the commonest in human body models. A block is read in
    the layout its first data line shows -- a line carrying only EID and PID
    opens a two-card block -- and :attr:`two_card` records it so the block is
    written back the way it came; new keywords are one-card.

    A two-card block whose N9 or N10 is non-zero (a 10-node tetrahedron) has
    ten node columns, ``n1``..``n10``, on this instance (:attr:`FIELDS`,
    :attr:`NODE_FIELDS`), so renumbering and the geometry queries see those
    nodes too; every other block keeps the eight of the class.

    ``_ORTHO`` follows each element with two more cards giving its own material
    directions: A1..A3, the vector *a* -- or, when A2 and A3 are both zero, A1
    alone as the angle BETA -- and D1..D3, the vector *v* that spans the a-b
    plane with it. Both are read into the one row-parallel table :attr:`ortho`
    (``a1``..``a3``, ``d1``..``d3``), ``None`` without the option. ``_DOF``
    adds a last card of up to eight scalar nodes (NS1..NS8, in the columns of
    N3..N10), read into :attr:`scalar_nodes` (``ns1``..``ns8``), ``None``
    without the option; it follows the ``_ORTHO`` cards whatever order the
    options are named in. The higher-order solids (N11 and up) and the other
    options are not modelled; such a keyword is kept verbatim.

    Examples
    --------
    >>> kw = ElementSolidKeyword.from_block("*ELEMENT_SOLID_ORTHO", "*ELEMENT_SOLID_ORTHO",
    ...     ["       1       1       1       2       3       4       5       6       7       8",
    ...      "             1.0             0.0             0.0",
    ...      "             0.0             1.0             0.0"])
    >>> kw.ids.tolist(), kw.ortho.column("a1").tolist(), kw.ortho.column("d2").tolist()
    ([1], [1.0], [1.0])

    The two-card layout, here a 10-node tetrahedron:

    >>> kw = ElementSolidKeyword.from_block("*ELEMENT_SOLID", "*ELEMENT_SOLID",
    ...     ["       7       3",
    ...      "       1       2       3       4       4       4       4       4       9      10"])
    >>> kw.two_card, kw.connectivity.shape, kw.row_nodes(0)
    (True, (1, 10), [1, 2, 3, 4, 4, 4, 4, 4, 9, 10])
    >>> [len(line) for line in kw.write()[1:]]
    [16, 80]
    """

    keyword = "*ELEMENT_SOLID"
    aliases = ["*ELEMENT_SOLID_ORTHO"]
    FIELDS = [Field("eid", int, 8), Field("pid", int, 8), *_nodes(8)]
    MIN_KEEP = len(FIELDS)  # solids keep all node slots (tets repeat nodes)
    NODE_FIELDS = [f"n{i}" for i in range(1, 9)]
    #: The columns of a block with N9 / N10 (a 10-node tetrahedron).
    FIELDS_10 = [*FIELDS, *_nodes(10)[8:]]
    #: The two ``_ORTHO`` cards: the vector a (or BETA in A1), the vector v.
    ORTHO_A_FIELDS = [Field(f"a{i}", float, 16) for i in range(1, 4)]
    ORTHO_D_FIELDS = [Field(f"d{i}", float, 16) for i in range(1, 4)]
    ORTHO_FIELDS = ORTHO_A_FIELDS + ORTHO_D_FIELDS
    #: The ``_DOF`` card: NS1..NS8 behind two blank columns (declared text, as
    #: the shell's, so the numeric fast writer does not print them as 0).
    DOF_FIELDS = [Field("blank1", str, 8, reserved=True),
                  Field("blank2", str, 8, reserved=True),
                  *(Field(f"ns{i}", int, 8) for i in range(1, 9))]
    #: The option tokens the registry resolves against this class, in any order.
    OPTIONS = ("_ORTHO", "_DOF")

    def __init__(self, name, table, ortho=None, two_card=False, scalar_nodes=None) -> None:
        super().__init__(name, table)
        #: Whether the block is the manual's two-card layout (EID, PID / N1..N10),
        #: and so written back as one. A block with ten node columns always is.
        self.two_card = two_card
        if "n9" in table.columns:
            # N9 / N10 are data here: this block's connectivity is (N, 10).
            self.FIELDS = self.FIELDS_10
            self.NODE_FIELDS = [f.name for f in self.FIELDS_10[2:]]
            self.MIN_KEEP = len(self.FIELDS_10)
            self.two_card = True
        #: The per-element material directions, when ``_ORTHO`` is used.
        self.ortho = ortho
        if ortho is None and self.is_ortho:
            self.ortho = TableBody.from_columns(
                self.ORTHO_FIELDS, {f.name: [0.0] * len(table) for f in self.ORTHO_FIELDS})
        #: The per-element scalar nodes, when ``_DOF`` is used (0: LS-DYNA makes them).
        self.scalar_nodes = scalar_nodes
        if scalar_nodes is None and self.is_dof:
            blank = [""] * len(table)
            self.scalar_nodes = TableBody.from_columns(
                self.DOF_FIELDS, {f.name: ([0] * len(table) if f.ftype is int else blank)
                                  for f in self.DOF_FIELDS})

    @property
    def is_ortho(self) -> bool:
        return "_ORTHO" in self.name.upper()

    @property
    def is_dof(self) -> bool:
        return "_DOF" in self.name.upper()

    @classmethod
    def _is_card1(cls, line: str) -> bool:
        """Whether a data line carries EID and PID and nothing else.

        Fixed format: nothing but blanks after the first two fields' columns (at
        the widths of the active format, so ``+`` works); free format: at most
        two non-empty values. An inline ``$`` comment is not content.
        """
        line = formats.strip_comment(line)
        if "," in line:
            return sum(1 for token in formats.split_free(line) if token) <= 2
        return not line[2 * cls.FIELDS[0].width:].strip()

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        ortho = "_ORTHO" in name.upper()
        first = _first_data_line(body_lines)
        if first is not None and cls._is_card1(first):
            return cls._read_two_card(name, body_lines, ortho)
        dof = "_DOF" in name.upper()
        if not ortho and not dof:
            return cls(name, TableBody.parse(cls.FIELDS, body_lines))
        body_lines = as_lines(body_lines)
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        step = 1 + (2 if ortho else 0) + (1 if dof else 0)
        cards = ("connectivity", *(("a", "v") if ortho else ()),
                 *(("scalar nodes",) if dof else ()))
        _check_interleaved(name, len(data), step, cards)
        conn = TableBody.parse(cls.FIELDS, data[0::step])
        directions = cls._ortho_table(data[1::step], data[2::step], len(conn)) if ortho else None
        scalars = TableBody.parse(cls.DOF_FIELDS, data[step - 1::step]) if dof else None
        return cls(name, conn, directions, scalar_nodes=scalars)

    @classmethod
    def _ortho_table(cls, a_lines, d_lines, n) -> TableBody:
        a = TableBody.parse(cls.ORTHO_A_FIELDS, a_lines)
        d = TableBody.parse(cls.ORTHO_D_FIELDS, d_lines)
        return TableBody(cls.ORTHO_FIELDS, {**a.columns, **d.columns}, n)

    @classmethod
    def _read_two_card(cls, name, body_lines, ortho: bool):
        """A block of EID, PID / N1..N10 cards (and the two ``_ORTHO`` cards).

        The lines are dealt into one group per card and each group goes through
        :meth:`TableBody.parse` -- the Rust column parser where it is active --
        as one-card blocks do. Every card 1 is checked to be EID / PID only: a
        node list in its place means the block is not a whole number of
        two-card elements, and reading on would pair EIDs with node ids.
        """
        body_lines = as_lines(body_lines)
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        dof = "_DOF" in name.upper()
        step = 2 + (2 if ortho else 0) + (1 if dof else 0)
        cards = ("EID/PID", "N1..N10") + (("a", "v") if ortho else ()) + \
            (("scalar nodes",) if dof else ())
        _check_interleaved(name, len(data), step, cards)
        for index, line in enumerate(data[0::step], 1):
            if not cls._is_card1(line):
                raise ValueError(
                    f"{name} is in the two-card layout (its first element is EID, PID "
                    f"only), but the card 1 of element {index} holds more than EID and "
                    f"PID: {line.strip()[:60]!r}")
        head = TableBody.parse(cls.FIELDS[:2], data[0::step])
        nodes = TableBody.parse(cls.FIELDS_10[2:], data[1::step])
        wide = bool(nodes.column("n9").any() or nodes.column("n10").any())
        fields = cls.FIELDS_10 if wide else cls.FIELDS
        columns = {**head.columns, **{f.name: nodes.columns[f.name] for f in fields[2:]}}
        table = TableBody(fields, columns, len(head))
        directions = cls._ortho_table(data[2::step], data[3::step], len(head)) if ortho else None
        scalars = TableBody.parse(cls.DOF_FIELDS, data[step - 1::step]) if dof else None
        return cls(name, table, directions, two_card=True, scalar_nodes=scalars)

    # -- the option table, kept in step with the rows ---------------------------
    def option_tables(self) -> dict[str, TableBody]:
        """The ``_ORTHO`` and ``_DOF`` tables by attribute (none without the options)."""
        tables = {}
        if self.ortho is not None:
            tables["ortho"] = self.ortho
        if self.scalar_nodes is not None:
            tables["scalar_nodes"] = self.scalar_nodes
        return tables

    def sync_option_rows(self) -> None:
        """Pad :attr:`ortho` to :attr:`table` with zero rows (BETA 0: no rotation)."""
        short = len(self.table) - len(self.ortho) if self.ortho is not None else 0
        if short > 0:
            self.ortho = self.ortho.appended({"a1": [0.0] * short})
        short = len(self.table) - len(self.scalar_nodes) if self.scalar_nodes is not None else 0
        if short > 0:
            self.scalar_nodes = self.scalar_nodes.appended({"ns1": [0] * short})

    @property
    def layout_key(self):
        # The reader decides one-card or two-card per block from its first data
        # line, so the two must not share a keyword line.
        return self.two_card

    def write_body_text(self) -> str | None:
        # _ORTHO and the two-card layout interleave several cards per element:
        # no bulk path for them.
        if self.ortho is not None or self.scalar_nodes is not None or self.two_card:
            return None
        return super().write_body_text()

    def write(self) -> list[str]:
        if (self.ortho is None and self.scalar_nodes is None and not self.two_card) \
                or len(self.table) == 0:
            return super().write()
        if self.two_card:
            cards = [self.table.write(self.FIELDS[:2]), self.table.write(self.FIELDS[2:])]
        else:
            cards = [self.table.write(self._fields_to_write())]
        if self.ortho is not None:
            cards += [self.ortho.write(self.ORTHO_A_FIELDS), self.ortho.write(self.ORTHO_D_FIELDS)]
        if self.scalar_nodes is not None:
            cards.append(self.scalar_nodes.write(self.DOF_FIELDS))
        lines = [self.name]
        for element in zip(*cards, strict=True):
            lines += element
        return lines


@register
class ElementTshellKeyword(_CompositePlies, _ElementKeyword):
    """``*ELEMENT_TSHELL`` (+ ``_BETA`` option) -- EID, PID, N1..N8 (all I8).

    An eight-node thick shell: four nodes on the bottom face and four on the
    top. Its card is the solid's, but it is *not* a solid -- ids may repeat
    across families, and its formulation (``*SECTION_TSHELL`` ELFORM) decides
    whether it behaves as an extruded thin shell or a layered solid. Widely
    used in human body models for cartilage and other thin soft tissue, where a
    shell has no thickness to give and a solid is too stiff in bending.

    ``_BETA`` interleaves one card per element carrying the orthotropic base
    offset angle, the way ``*ELEMENT_SHELL_THICKNESS`` interleaves its
    thicknesses. ``_COMPOSITE`` follows each element with its own ply stack
    (see :class:`_CompositePlies`); the thick shell's plies are scaled to the
    distance between its faces, so their THICKs are proportions here.

    Examples
    --------
    >>> kw = ElementTshellKeyword.from_block("*ELEMENT_TSHELL", "*ELEMENT_TSHELL",
    ...     ["       1       1       1       2       3       4       5       6       7       8"])
    >>> kw.ids.tolist(), kw.kind
    ([1], 'tshell')
    """

    keyword = "*ELEMENT_TSHELL"
    aliases = ["*ELEMENT_TSHELL_BETA", "*ELEMENT_TSHELL_COMPOSITE"]
    FIELDS = [Field("eid", int, 8), Field("pid", int, 8), *_nodes(8)]
    MIN_KEEP = len(FIELDS)   # an 8-node element: every slot is a real node
    NODE_FIELDS = [f"n{i}" for i in range(1, 9)]
    #: The ``_BETA`` card: the angle sits in the *tenth* column, so the nine
    #: ahead of it are declared reserved -- kept for alignment, always written
    #: blank (Manual Vol. I R16, 19-140).
    BETA_FIELDS = [Field(f"blank{i}", float, 8, reserved=True) for i in range(1, 10)] + \
        [Field("beta", float, 8)]

    def __init__(self, name, table, beta=None, plies=None, ply_offsets=None) -> None:
        super().__init__(name, table)
        #: The per-element material angles, when the ``_BETA`` option is used.
        self.beta = beta
        #: The ply stacks, when ``_COMPOSITE`` is used (see :class:`_CompositePlies`).
        self.plies = plies
        self.ply_offsets = ply_offsets

    @property
    def is_beta(self) -> bool:
        return "_BETA" in self.name.upper()

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        if "_COMPOSITE" in name.upper():
            conn, plies, offsets = cls._read_composite(name, body_lines)
            return cls(name, conn, plies=plies, ply_offsets=offsets)
        if "_BETA" not in name.upper():
            return cls(name, TableBody.parse(cls.FIELDS, body_lines))
        body_lines = as_lines(body_lines)
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        _check_interleaved(name, len(data), 2, ("connectivity", "beta"))
        conn = TableBody.parse(cls.FIELDS, data[0::2])
        beta = TableBody.parse(cls.BETA_FIELDS, data[1::2])
        return cls(name, conn, beta)

    def write_body_text(self) -> str | None:
        # The _BETA / _COMPOSITE forms' rows are not the table's rows: no bulk
        # path for them.
        if self.is_beta or self.is_composite:
            return None
        return super().write_body_text()

    def write(self) -> list[str]:
        if len(self.table) == 0:
            return [self.name]
        if self.is_composite:
            return self._write_composite()
        if not self.is_beta:
            return [self.name, *self.table.write(self._fields_to_write())]
        lines = [self.name]
        for conn, angle in zip(self.table.write(self._fields_to_write()),
                               self.beta.write(self.BETA_FIELDS), strict=True):
            lines.append(conn)
            lines.append(angle)
        return lines


@register
class ElementShellKeyword(_CompositePlies, _ElementKeyword):
    """``*ELEMENT_SHELL`` and its options (Manual Vol. I R16, 19-98).

    Every option but the composite ones adds cards *per element*, interleaved
    with the connectivity in the order the manual numbers them, and they stack
    (``*ELEMENT_SHELL_THICKNESS_OFFSET``). Each is parsed into a row-parallel
    table of its own:

    ================ ======================= ==============================================
    Option           Attribute               Card
    ================ ======================= ==============================================
    THICKNESS, BETA  ``thickness``           THIC1..THIC4, BETA -- nodal thicknesses and
                                             the material angle
    MCID             ``thickness``           THIC1..THIC4, MCID -- the angle's place holds
                                             a coordinate system id instead
    (the above)      ``thickness_midside``   THIC5..THIC8, read only after an element with
                                             mid-side nodes (N5..N8); ``None`` when no
                                             element of the block has them
    OFFSET           ``offset``              OFFSET, the reference surface's distance from
                                             the nodes along the normal
    DOF              ``scalar_nodes``        NS1..NS4, the scalar nodes of a type 25/26
                                             shell, in the columns of N1..N4
    SHL4_TO_SHL8     --                      no card: LS-DYNA adds the mid-side nodes
    ================ ======================= ==============================================

    THICKNESS and BETA share their card and differ in what a zero angle means
    (with BETA it overrides the material's, with THICKNESS it does not), which
    the keyword name carries through a round trip. BETA and MCID name the same
    field and cannot be stacked. An option the keyword does not carry leaves its
    attribute ``None``.

    ``_COMPOSITE`` (two plies a card) and ``_COMPOSITE_LONG`` (one ply and its
    PLYID a card) follow each element with its own ply stack instead -- see
    :class:`_CompositePlies`. The shell's thickness is then the sum of its
    plies'. They are not stacked with the options above: where a ply stack
    would sit against an offset card the manual does not say, so such a block
    stays unsupported and is kept verbatim.

    Examples
    --------
    >>> kw = ElementShellKeyword.from_block("*ELEMENT_SHELL", "*ELEMENT_SHELL",
    ...     ["       1       1       1       2       3       4"])
    >>> kw.ids.tolist(), kw.connectivity.tolist()
    ([1], [[1, 2, 3, 4, 0, 0, 0, 0]])
    >>> kw.write()
    ['*ELEMENT_SHELL', '       1       1       1       2       3       4']
    >>> stacked = ElementShellKeyword.from_block(
    ...     "*ELEMENT_SHELL_THICKNESS_OFFSET", "*ELEMENT_SHELL_THICKNESS_OFFSET",
    ...     ["       1       1       1       2       3       4",
    ...      "             1.5             1.5             1.5             1.5",
    ...      "            0.75"])
    >>> stacked.offset.column("offset").tolist()
    [0.75]
    """

    keyword = "*ELEMENT_SHELL"
    aliases = ["*ELEMENT_SHELL_THICKNESS", "*ELEMENT_SHELL_COMPOSITE",
               "*ELEMENT_SHELL_COMPOSITE_LONG"]
    FIELDS = [Field("eid", int, 8), Field("pid", int, 8), *_nodes(8)]
    MIN_KEEP = 6  # eid, pid, n1..n4 always written
    NODE_FIELDS = [f"n{i}" for i in range(1, 9)]
    #: Card 2 for THICKNESS and BETA.
    THICKNESS_FIELDS = [Field(f"thic{i}", float, 16) for i in range(1, 5)] + \
        [Field("beta", float, 16)]
    #: Card 2 for MCID: the fifth field is a ``*DEFINE_COORDINATE`` id.
    MCID_FIELDS = [Field(f"thic{i}", float, 16) for i in range(1, 5)] + \
        [Field("mcid", int, 16)]
    #: Card 3: the mid-side nodes' thicknesses. "This line may be left blank,
    #: but cannot be omitted" -- after an element with N5..N8, and only there.
    MIDSIDE_FIELDS = [Field(f"thic{i}", float, 16) for i in range(5, 9)]
    #: Card 4.
    OFFSET_FIELDS = [Field("offset", float, 16)]
    #: "BETA ... If blank, the default is set to zero"; MCID 0 is no system, the
    #: OFFSET card's default row 0. (A blank THIC is the section's thickness:
    #: the comparison reads it there.)
    compare_defaults = {"beta": 0.0, "mcid": 0, "offset": 0.0}
    #: Card 5: NS1..NS4 sit under N1..N4, behind two blank I8 columns --
    #: declared text, because the numeric fast writer would print them as 0.
    DOF_FIELDS = [Field("blank1", str, 8, reserved=True),
                  Field("blank2", str, 8, reserved=True),
                  *(Field(f"ns{i}", int, 8) for i in range(1, 5))]
    #: The option tokens the registry resolves against this class, in any order
    #: and combination. The composite forms are aliases, not options: they do
    #: not stack with these.
    OPTIONS = ("_THICKNESS", "_BETA", "_MCID", "_OFFSET", "_DOF", "_SHL4_TO_SHL8")
    #: Every row-parallel option table, in card order.
    OPTION_TABLES = ("thickness", "thickness_midside", "offset", "scalar_nodes")

    def __init__(self, name, table, thickness=None, plies=None, ply_offsets=None,
                 *, thickness_midside=None, offset=None, scalar_nodes=None) -> None:
        super().__init__(name, table)
        self.thickness = thickness
        self.thickness_midside = thickness_midside
        self.offset = offset
        self.scalar_nodes = scalar_nodes
        #: The ply stacks, when ``_COMPOSITE`` is used (see :class:`_CompositePlies`).
        self.plies = plies
        self.ply_offsets = ply_offsets

    # -- which options --------------------------------------------------------
    @staticmethod
    def _has(name: str, option: str) -> bool:
        return f"_{option}" in name.upper()

    @property
    def is_thickness(self) -> bool:
        """Whether the block carries card 2 -- THICKNESS, BETA or MCID, all of
        which hold THIC1..THIC4."""
        return self._card2_fields(self.name) is not None

    @property
    def is_beta(self) -> bool:
        return self._has(self.name, "BETA")

    @property
    def is_mcid(self) -> bool:
        return self._has(self.name, "MCID")

    @property
    def is_offset(self) -> bool:
        return self._has(self.name, "OFFSET")

    @property
    def is_dof(self) -> bool:
        return self._has(self.name, "DOF")

    @property
    def is_shl4_to_shl8(self) -> bool:
        return self._has(self.name, "SHL4_TO_SHL8")

    @classmethod
    def options_supported(cls, name: str) -> bool:
        """Whether the registry should resolve ``name`` here: not a composite
        form stacked with another option, and not BETA with MCID."""
        if cls._has(name, "COMPOSITE"):
            return False
        return not (cls._has(name, "BETA") and cls._has(name, "MCID"))

    @classmethod
    def _card2_fields(cls, name: str):
        """Card 2's fields for ``name``, or ``None`` when it has no card 2."""
        if cls._has(name, "COMPOSITE"):
            return None
        mcid = cls._has(name, "MCID")
        if mcid and cls._has(name, "BETA"):
            raise ValueError(f"{name}: BETA and MCID are the same field of the "
                             f"thickness card and cannot be stacked")
        if mcid:
            return cls.MCID_FIELDS
        if cls._has(name, "THICKNESS") or cls._has(name, "BETA"):
            return cls.THICKNESS_FIELDS
        return None

    @classmethod
    def _cards(cls, name: str) -> list[tuple[str, list[Field]]]:
        """``(attribute, fields)`` of the fixed per-element cards, in card order.

        Card 3 is not among them: whether it follows depends on the element.
        """
        cards = []
        card2 = cls._card2_fields(name)
        if card2 is not None:
            cards.append(("thickness", card2))
        if not cls._has(name, "COMPOSITE"):
            if cls._has(name, "OFFSET"):
                cards.append(("offset", cls.OFFSET_FIELDS))
            if cls._has(name, "DOF"):
                cards.append(("scalar_nodes", cls.DOF_FIELDS))
        return cards

    # -- reading --------------------------------------------------------------
    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        if cls._has(name, "COMPOSITE"):
            conn, plies, offsets = cls._read_composite(name, body_lines)
            return cls(name, conn, plies=plies, ply_offsets=offsets)
        cards = cls._cards(name)
        if not cards:
            return cls(name, TableBody.parse(cls.FIELDS, body_lines))
        # Interleaved cards are sliced by row, which needs str lines (the Rust
        # read path may hand the plain form its raw bytes).
        body_lines = as_lines(body_lines)
        fast = cls._read_fixed_step(name, body_lines, cards)
        if fast is not None:
            return fast
        conn, option_lines, midside, _blanks = cls._walk(name, body_lines, cards)
        table = TableBody.parse(cls.FIELDS, conn)
        options = {attr: TableBody.parse(fields, option_lines[attr])
                   for attr, fields in cards}
        if midside:
            # Card by card: a blank card 3 is a row of zeros, which a table
            # parse would drop and so put every card after it one row early.
            card = Card(*cls.MIDSIDE_FIELDS)
            columns = {f.name: np.zeros(len(table), dtype=np.float64)
                       for f in cls.MIDSIDE_FIELDS}
            for row, line in midside.items():
                if line:
                    for key, value in card.parse(line).items():
                        columns[key][row] = value or 0.0
            options["thickness_midside"] = TableBody(cls.MIDSIDE_FIELDS, columns,
                                                     len(table))
        return cls(name, table, **options)

    @classmethod
    def _read_fixed_step(cls, name, body_lines, cards):
        """The block read as a fixed number of cards per element, or ``None``.

        Right whenever no element has mid-side nodes, which is every HBM shell
        block there is -- and cheap, where the walk parses element by element.
        If one does have them, its card 3 shifts every element after it; the
        first such element is still read in step, so finding its N5..N8 is what
        says the fixed step was wrong, never a misread further down.
        """
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        step = 1 + len(cards)
        if len(data) % step:
            if not cls._card2_fields(name):
                _check_interleaved(name, len(data), step,
                                   ("connectivity", *(a for a, _f in cards)))
            return None
        try:
            table = TableBody.parse(cls.FIELDS, data[0::step])
        except ValueError:
            return None
        if cls._midside_rows(table).size:
            return None
        options = {attr: TableBody.parse(fields, data[index + 1::step])
                   for index, (attr, fields) in enumerate(cards)}
        return cls(name, table, **options)

    @classmethod
    def _midside_rows(cls, table: TableBody) -> np.ndarray:
        """Rows whose element has any of N5..N8."""
        mid = np.zeros(len(table), dtype=bool)
        for i in range(5, 9):
            mid |= np.asarray(table.column(f"n{i}")) != 0
        return np.flatnonzero(mid)

    @classmethod
    def _walk(cls, name, body_lines, cards):
        """Split an option block element by element.

        Returns ``(connectivity, {attr: lines}, {row: card 3 line}, blanks)``,
        ``blanks`` being the indices into *body_lines* of blank lines that are a
        card 3 -- legitimate there, where anywhere else in an element list a
        blank line ends it. Other blank lines and comments are passed over, as
        the fixed-step read does.
        """
        conn_card = Card(*cls.FIELDS)
        card2 = cls._card2_fields(name) is not None
        conn: list[str] = []
        option_lines: dict[str, list[str]] = {attr: [] for attr, _f in cards}
        midside: dict[int, str] = {}
        blanks: set[int] = set()
        lines = list(enumerate(body_lines))
        i = 0

        def next_card(allow_blank=False):
            nonlocal i
            while i < len(lines):
                index, line = lines[i]
                i += 1
                if line.lstrip().startswith("$"):
                    continue
                if line.strip() or allow_blank:
                    return index, line
            return None

        while True:
            found = next_card()
            if found is None:
                break
            _index, line = found
            conn.append(line)
            row = len(conn) - 1
            for attr, _fields in cards:
                card = next_card()
                if card is None:
                    labels = ", ".join(("connectivity", *(a for a, _f in cards)))
                    raise ValueError(
                        f"{1 + len(cards)} cards per element ({labels}) but "
                        f"element {row + 1} of the block is missing its {attr} card")
                option_lines[attr].append(card[1])
                if attr == "thickness" and card2:
                    values = conn_card.parse(line)
                    if any(values.get(f"n{k}") for k in range(5, 9)):
                        mid = next_card(allow_blank=True)
                        if mid is None:
                            raise ValueError(
                                f"{name}: element {row + 1} has mid-side nodes but "
                                f"no second thickness card")
                        if not mid[1].strip():
                            blanks.add(mid[0])
                        midside[row] = mid[1] if mid[1].strip() else ""
        return conn, option_lines, midside, blanks

    @classmethod
    def required_blank_lines(cls, name: str, body_lines: list[str]) -> set[int]:
        """Indices of blank lines in the body that are cards, not list ends."""
        cards = cls._cards(name)
        if cls._card2_fields(name) is None:
            return set()
        try:
            return cls._walk(name, body_lines, cards)[3]
        except ValueError:
            return set()

    # -- the option tables, kept in step with the rows ------------------------
    def option_tables(self) -> dict[str, TableBody]:
        """Every per-element option table this block holds, by attribute."""
        return {attr: getattr(self, attr) for attr in self.OPTION_TABLES
                if getattr(self, attr, None) is not None}

    def sync_option_rows(self) -> None:
        """Pad every option table that lags :attr:`table` with default rows.

        What a row appended without option values gets -- a blank card, which
        for every one of them means "not overridden".
        """
        n = len(self.table)
        for attr, body in self.option_tables().items():
            short = n - len(body)
            if short > 0:
                field = next(f for f in body.fields if not f.reserved)
                setattr(self, attr, body.appended({field.name: [field.ftype(0)] * short}))

    # -- writing --------------------------------------------------------------
    def write_body_text(self) -> str | None:
        # An option form interleaves cards per element, so its rows are not the
        # table's rows: no bulk path for it.
        if self._cards(self.name) or self.is_composite:
            return None
        return super().write_body_text()

    def write(self) -> list[str]:
        if len(self.table) == 0:
            return [self.name]
        if self.is_composite:
            return self._write_composite()
        cards = self._cards(self.name)
        if not cards:
            return [self.name, *self.table.write(self._fields_to_write())]
        columns = [self.table.write(self._fields_to_write())]
        for attr, fields in cards:
            body = getattr(self, attr)
            if body is None or len(body) != len(self.table):
                raise ValueError(f"{self.name}: the {attr} cards do not match the "
                                 f"{len(self.table)} elements")
            columns.append(body.write(fields))
        midside_rows = set(self._midside_rows(self.table).tolist()) \
            if self._card2_fields(self.name) is not None else set()
        midside_lines = None
        if midside_rows and self.thickness_midside is not None:
            if len(self.thickness_midside) != len(self.table):
                raise ValueError(f"{self.name}: the mid-side thickness cards do "
                                 f"not match the {len(self.table)} elements")
            midside_lines = self.thickness_midside.write(self.MIDSIDE_FIELDS)
        blank_midside = Card(*self.MIDSIDE_FIELDS).format(
            {f.name: 0.0 for f in self.MIDSIDE_FIELDS})
        lines = [self.name]
        for row, element in enumerate(zip(*columns, strict=True)):
            lines.append(element[0])
            for k, card in enumerate(element[1:]):
                lines.append(card)
                if k == 0 and row in midside_rows:
                    lines.append(midside_lines[row] if midside_lines is not None
                                 else blank_midside)
        return lines


@register
class ElementBeamKeyword(_ElementKeyword):
    """``*ELEMENT_BEAM`` -- EID, PID, N1, N2, N3, RT1, RR1, RT2, RR2, LOCAL (all I8).

    ``N1``/``N2`` are the end nodes and ``N3`` the (optional) orientation node;
    ``RT1``/``RR1``/``RT2``/``RR2`` are the end-release flags and ``LOCAL`` the
    coordinate option. :attr:`connectivity` returns ``(N1, N2, N3)``. Trailing
    all-zero columns (a beam without orientation node, releases or local flag)
    are dropped on write, so a plain two-node beam round-trips to ``EID PID N1
    N2``.

    Each keyword option adds **one card per element**, interleaved with the
    connectivity the way ``*ELEMENT_SHELL_THICKNESS`` interleaves its
    thicknesses, and LS-DYNA allows several at once
    (``*ELEMENT_BEAM_THICKNESS_OFFSET``). Each option's cards are parsed into a
    columnar table of their own, named after the option:

    ============= ================= ==================================================
    Option        Attribute         Card
    ============= ================= ==================================================
    THICKNESS     ``thickness``     PARM1..PARM5 -- what they *mean* follows the beam
                                    type (a thickness, an area, a volume, an inertia)
    SECTION       ``section``       STYPE + D1..D6, a standard resultant cross section
    SCALAR        ``scalar``        VOL, INER, CID, DOFN1, DOFN2 (``*MAT_146``)
    SCALR         ``scalr``         VOL, INER, CID1, CID2, DOFNS (``*MAT_146``)
    PID           ``weld_parts``    PID1, PID2 -- the parts a type 9 spot weld ties
    OFFSET        ``offset``        WX1..WZ2, an offset vector per end node
    ORIENTATION   ``orientation``   VX, VY, VZ -- a virtual third node, so N3 is blank
    WARPAGE       ``warpage``       SN1, SN2, the scalar nodes carrying the warpage DOF
    ELBOW         ``elbow``         MN, the middle node of the (beta) elbow element
    ============= ================= ==================================================

    An option the keyword does not carry leaves its attribute ``None``, so a
    plain ``*ELEMENT_BEAM`` is exactly what it was.

    Examples
    --------
    >>> kw = ElementBeamKeyword.from_block("*ELEMENT_BEAM", "*ELEMENT_BEAM",
    ...     ["       1       1       1       2       3"])
    >>> kw.ids.tolist(), kw.connectivity.tolist()
    ([1], [[1, 2, 3]])
    >>> kw.write()
    ['*ELEMENT_BEAM', '       1       1       1       2       3']
    >>> offset = ElementBeamKeyword.from_block(
    ...     "*ELEMENT_BEAM_OFFSET", "*ELEMENT_BEAM_OFFSET",
    ...     ["       1       1       1       2",
    ...      "       0.0       0.0       2.5       0.0       0.0       2.5"])
    >>> offset.offset.column("wz1").tolist()
    [2.5]
    >>> offset.write()[2]
    '       0.0       0.0       2.5       0.0       0.0       2.5'
    """

    keyword = "*ELEMENT_BEAM"
    FIELDS = [
        Field("eid", int, 8),
        Field("pid", int, 8),
        Field("n1", int, 8),
        Field("n2", int, 8),
        Field("n3", int, 8),
        Field("rt1", int, 8),
        Field("rr1", int, 8),
        Field("rt2", int, 8),
        Field("rr2", int, 8),
        Field("local", int, 8),
    ]
    MIN_KEEP = 4  # eid, pid, n1, n2 always written
    NODE_FIELDS = ["n1", "n2", "n3"]
    #: ``(option, attribute, fields)`` per option card, in the order the manual
    #: lists them -- which is the order they are written in when a keyword
    #: carries more than one. The first four are alternatives to each other
    #: (they all override the ``*SECTION_BEAM`` data), but nothing here has to
    #: enforce that: a deck states what it states, and an option it did not name
    #: has no card to read.
    OPTION_CARDS = (
        ("THICKNESS", "thickness", [Field(f"parm{i}", float, 16) for i in range(1, 6)]),
        ("SECTION", "section", [Field("stype", str, 10),
                                *(Field(f"d{i}", float, 10) for i in range(1, 7))]),
        ("SCALAR", "scalar", [Field("vol", float, 16), Field("iner", float, 16),
                              Field("cid", int, 16), Field("dofn1", int, 16),
                              Field("dofn2", int, 16)]),
        ("SCALR", "scalr", [Field("vol", float, 16), Field("iner", float, 16),
                            Field("cid1", int, 16), Field("cid2", int, 16),
                            Field("dofns", int, 16)]),
        ("PID", "weld_parts", [Field("pid1", int, 8), Field("pid2", int, 8)]),
        ("OFFSET", "offset", [Field(f"w{axis}{end}", float, 10)
                              for end in (1, 2) for axis in ("x", "y", "z")]),
        ("ORIENTATION", "orientation", [Field("vx", float, 10), Field("vy", float, 10),
                                        Field("vz", float, 10)]),
        ("WARPAGE", "warpage", [Field("sn1", int, 10), Field("sn2", int, 10)]),
        ("ELBOW", "elbow", [Field("mn", int, 10)]),
    )
    #: The option tokens the registry resolves against this class, in any order
    #: and any combination (``*ELEMENT_BEAM_THICKNESS_OFFSET``). Spelled with
    #: the leading underscore the registry matches on.
    OPTIONS = tuple(f"_{option}" for option, _attr, _fields in OPTION_CARDS)

    def __init__(self, name: str, table: TableBody, options: dict | None = None) -> None:
        super().__init__(name, table)
        options = dict(options or {})
        for _option, attr, _fields in self.OPTION_CARDS:
            setattr(self, attr, options.get(attr))

    @classmethod
    def _option_cards(cls, name: str) -> list[tuple[str, str, list[Field]]]:
        """The option cards ``name`` carries, in the order they are written."""
        upper = name.upper()
        return [entry for entry in cls.OPTION_CARDS if f"_{entry[0]}" in upper]

    @property
    def option_cards(self) -> list[tuple[str, str, list[Field]]]:
        """This keyword's option cards -- ``[]`` for a plain ``*ELEMENT_BEAM``."""
        return self._option_cards(self.name)

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        cards = cls._option_cards(name)
        if not cards:
            return cls(name, TableBody.parse(cls.FIELDS, body_lines))
        # Interleaved: one connectivity card per element, then one card per
        # active option. Slicing by row needs str lines (the Rust read path may
        # hand the plain form its raw bytes).
        body_lines = as_lines(body_lines)
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        step = 1 + len(cards)
        _check_interleaved(name, len(data), step,
                           ("connectivity", *(option for option, _a, _f in cards)))
        table = TableBody.parse(cls.FIELDS, data[0::step])
        options = {attr: TableBody.parse(fields, data[index + 1::step])
                   for index, (_option, attr, fields) in enumerate(cards)}
        return cls(name, table, options)

    def write_body_text(self) -> str | None:
        # An option form interleaves a card per element, so its rows are not the
        # table's rows: no bulk path for it.
        return None if self.option_cards else super().write_body_text()

    def write(self) -> list[str]:
        cards = self.option_cards
        if not cards or len(self.table) == 0:
            return super().write()
        rows = [self.table.write(self._fields_to_write())]
        rows += [getattr(self, attr).write(fields)
                 for _option, attr, fields in cards]
        lines = [self.name]
        for element in zip(*rows, strict=True):
            lines.extend(element)
        return lines


@register
class ElementBeamPulleyKeyword(CardKeyword):
    """``*ELEMENT_BEAM_PULLEY`` -- a pulley two truss or cable beams slide through.

    The two elements meet at a node coincident with the pulley node ``PNID``, and
    unstretched length is passed from one to the other so the belt or cable slips
    round the corner instead of being stretched over it. The friction is the
    slip-ring form -- ``FD`` with an optional static ``FS`` and a decay constant
    ``DC`` that takes one to the other with relative velocity -- and ``LMIN`` is
    the length below which the element is remeshed through the pulley.

    ``BID1`` / ``BID2`` given as zero asks LS-DYNA to find the adjacent beams
    itself.

    Examples
    --------
    >>> kw = ElementBeamPulleyKeyword.from_block(
    ...     "*ELEMENT_BEAM_PULLEY", "*ELEMENT_BEAM_PULLEY",
    ...     ["         3        11        12       501       0.2"])
    >>> kw.puid, kw.bid1, kw.pnid, kw.fd
    (3, 11, 501, 0.2)
    """

    keyword = "*ELEMENT_BEAM_PULLEY"
    CARDS = [
        Card(
            Field("puid", int, 10),
            Field("bid1", int, 10),
            Field("bid2", int, 10),
            Field("pnid", int, 10),
            Field("fd", float, 10),
            Field("fs", float, 10),
            Field("lmin", float, 10),
            Field("dc", float, 10),
        )
    ]


@register
class ElementMassKeyword(_ElementKeyword):
    """``*ELEMENT_MASS`` -- EID, NID, MASS (F16), PID (a lumped mass on a node)."""

    keyword = "*ELEMENT_MASS"
    FIELDS = [
        Field("eid", int, 8),
        Field("nid", int, 8),
        Field("mass", float, 16),
        Field("pid", int, 8),
    ]
    MIN_KEEP = len(FIELDS)
    NODE_FIELDS = ["nid"]


@register
class ElementMassNodeSetKeyword(_ElementKeyword):
    """``*ELEMENT_MASS_NODE_SET`` -- a lumped mass distributed over a node set.

    Same card as ``*ELEMENT_MASS`` but the second field is a node-*set* id
    (``*SET_NODE``), so the mass is shared over the set's nodes. It carries no node
    connectivity (``NODE_FIELDS`` empty) -- the id is a set, not a node -- so mesh
    tools (e.g. graph part meshing) do not mistake it for a node.

    Examples
    --------
    >>> kw = ElementMassNodeSetKeyword.from_block(
    ...     "*ELEMENT_MASS_NODE_SET", "*ELEMENT_MASS_NODE_SET",
    ...     ["       1     100             2.5       9"])
    >>> kw.ids.tolist(), kw.table.column("nsid").tolist()
    ([1], [100])
    """

    keyword = "*ELEMENT_MASS_NODE_SET"
    FIELDS = [
        Field("eid", int, 8),
        Field("nsid", int, 8),
        Field("mass", float, 16),
        Field("pid", int, 8),
    ]
    MIN_KEEP = len(FIELDS)
    NODE_FIELDS: list[str] = []          # nsid is a node-set id, not a node


@register
class ElementMassPartKeyword(CardKeyword):
    """``*ELEMENT_MASS_PART`` (+ ``_SET``) -- non-structural mass added to a part.

    Distributes added mass over all nodes of a part ``ID`` (or part-set id with the
    ``_SET`` option). ``ADDMASS`` adds mass directly; ``FINMASS`` instead gives the
    target total mass (the structural mass is subtracted). ``LCID`` optionally
    scales the added mass over time and ``MWD`` selects area/volume- vs
    mass-weighted distribution.

    Examples
    --------
    >>> kw = ElementMassPartKeyword.from_block(
    ...     "*ELEMENT_MASS_PART", "*ELEMENT_MASS_PART",
    ...     ["       3             0.5"])
    >>> kw.id, kw.addmass
    (3, 0.5)
    """

    keyword = "*ELEMENT_MASS_PART"
    aliases = ["*ELEMENT_MASS_PART_SET"]
    CARDS = [
        Card(
            Field("id", int, 8),
            Field("addmass", float, 16),
            Field("finmass", float, 16),
            Field("lcid", int, 16),
            Field("mwd", int, 8),
        )
    ]

    @property
    def is_set(self) -> bool:
        """True for the ``_SET`` option (``ID`` is then a part-set id)."""
        return "_SET" in self.name.upper()


@register
class ElementInertiaKeyword(CardKeyword):
    """``*ELEMENT_INERTIA`` (+ ``_OFFSET``) -- a lumped inertia, and optionally a mass.

    Card 1 names the node it is assigned to and the coordinate system its tensor
    is given in (``CSID`` zero means the global one, and any other value means
    the tensor is read as *principal* moments in that system, which is why
    ``IXY`` / ``IXZ`` / ``IYZ`` are then ignored). Card 2 is the tensor and the
    optional mass. The ``_OFFSET`` option adds a third card putting both at a
    distance from the node rather than on it.

    What it adds is added *to* what the mesh already contributes -- it is not a
    replacement for element mass, which is why a model can carry both and why
    :class:`~HBMToolbox.Tools.mass.MassProperties` has to count it separately.

    Examples
    --------
    >>> kw = ElementInertiaKeyword.from_block(
    ...     "*ELEMENT_INERTIA_OFFSET", "*ELEMENT_INERTIA_OFFSET",
    ...     ["       7     101       0",
    ...      "     150.0       0.0       0.0     200.0       0.0     250.0       2.5",
    ...      "       0.0      10.0       0.0"])
    >>> kw.eid, kw.nid, kw.mass, kw.y_off
    (7, 101, 2.5, 10.0)
    """

    keyword = "*ELEMENT_INERTIA"
    aliases = ["*ELEMENT_INERTIA_OFFSET"]
    CARDS = [
        Card(Field("eid", int, 8), Field("nid", int, 8), Field("csid", int, 8)),
        Card(
            Field("ixx", float, 10),
            Field("ixy", float, 10),
            Field("ixz", float, 10),
            Field("iyy", float, 10),
            Field("iyz", float, 10),
            Field("izz", float, 10),
            Field("mass", float, 10),
        ),
    ]
    #: The ``_OFFSET`` card: where the inertia sits relative to its node.
    OFFSET_CARD = Card(Field("x_off", float, 10), Field("y_off", float, 10),
                       Field("z_off", float, 10))

    @classmethod
    def _cards_for(cls, name: str) -> list[Card]:
        if "_OFFSET" in name.upper():
            return [*cls.CARDS, cls.OFFSET_CARD]
        return cls.CARDS


@register
class ElementSeatbeltKeyword(_ElementKeyword):
    """``*ELEMENT_SEATBELT`` -- a seat-belt element.

    EID, PID, N1, N2, SBRID (all I8), SLEN (F16 initial slack length), N3, N4
    (I8). ``N1``/``N2`` are the belt-element end nodes; ``SBRID`` is an optional
    ``*ELEMENT_SEATBELT_RETRACTOR`` id. When both ``N3`` and ``N4`` are given the
    element is a 4-node *shell* seat belt (thickness from ``*SECTION_SHELL``),
    otherwise a 2-node belt. :attr:`connectivity` returns the four node columns
    ``(N1, N2, N3, N4)`` (``N3``/``N4`` are ``0`` for a 2-node belt). Trailing
    all-zero columns (no retractor / slack / shell nodes) are dropped on write, so
    a plain belt round-trips to ``EID PID N1 N2``.
    """

    keyword = "*ELEMENT_SEATBELT"
    FIELDS = [
        Field("eid", int, 8),
        Field("pid", int, 8),
        Field("n1", int, 8),
        Field("n2", int, 8),
        Field("sbrid", int, 8),
        Field("slen", float, 16),
        Field("n3", int, 8),
        Field("n4", int, 8),
    ]
    MIN_KEEP = 4  # eid, pid, n1, n2 always written
    NODE_FIELDS = ["n1", "n2", "n3", "n4"]


@register
class ElementSeatbeltAccelerometer(_ElementKeyword):
    """``*ELEMENT_SEATBELT_ACCELEROMETER`` -- an accelerometer on a rigid body.

    SBACID, NID1, NID2, NID3, IGRAV, INTOPT (all I8) and an optional added MASS
    (F16). Despite the name an accelerometer need not belong to a seatbelt; the
    three nodes define its local frame. ``ids`` returns the accelerometer ids and
    ``connectivity`` the three node ids.
    """

    keyword = "*ELEMENT_SEATBELT_ACCELEROMETER"
    # 10-column fields (LS-DYNA default), NOT the 8-column mesh format used by
    # *ELEMENT_SOLID/_SHELL: these low-volume "device" cards use I10/F10.
    FIELDS = [
        Field("sbacid", int, 10),
        Field("nid1", int, 10),
        Field("nid2", int, 10),
        Field("nid3", int, 10),
        Field("igrav", int, 10),
        Field("intopt", int, 10),
        Field("mass", float, 10),
    ]
    MIN_KEEP = 4  # sbacid + the three nodes always written
    NODE_FIELDS = ["nid1", "nid2", "nid3"]


@register
class ElementPlotelKeyword(_ElementKeyword):
    """``*ELEMENT_PLOTEL`` -- a null beam for visualization (EID, N1, N2; all I8).

    A PLOTEL connects two nodes purely for display and carries no part field
    (LS-DYNA assigns part 10000000), so unlike the other element keywords it has no
    ``pid`` column -- the model graph's part queries skip it. :attr:`connectivity`
    returns ``(N1, N2)``.

    Examples
    --------
    >>> kw = ElementPlotelKeyword.from_block("*ELEMENT_PLOTEL", "*ELEMENT_PLOTEL",
    ...     ["       1       3       7"])
    >>> kw.ids.tolist(), kw.connectivity.tolist()
    ([1], [[3, 7]])
    >>> kw.write()
    ['*ELEMENT_PLOTEL', '       1       3       7']
    """

    keyword = "*ELEMENT_PLOTEL"
    FIELDS = [Field("eid", int, 8), Field("n1", int, 8), Field("n2", int, 8)]
    MIN_KEEP = len(FIELDS)
    NODE_FIELDS = ["n1", "n2"]


@register
class ElementDiscreteKeyword(_ElementKeyword):
    """``*ELEMENT_DISCRETE`` -- EID, PID, N1, N2, VID, S (F16), PF, OFFSET (F16).

    The ``_LCO`` option (R16 19-31) adds one card per element, LCID and LCIDDR
    (I10 each): curves that ramp the initial OFFSET in over time -- and, with
    LCIDDR, during dynamic relaxation -- instead of imposing it at once. LCID
    overrides OFFSET. The cards are interleaved with the elements and kept as a
    table of their own, :attr:`lco`, row for row with :attr:`table`; a plain
    ``*ELEMENT_DISCRETE`` has ``lco`` ``None``.

    Examples
    --------
    >>> kw = ElementDiscreteKeyword.from_block(
    ...     "*ELEMENT_DISCRETE_LCO", "*ELEMENT_DISCRETE_LCO",
    ...     ["       1       5       1       2       0             1.0       0             0.0",
    ...      "        12        13"])
    >>> kw.connectivity.tolist(), kw.lco.column("lcid").tolist()
    ([[1, 2]], [12])
    >>> kw.write()[2]
    '        12        13'
    """

    keyword = "*ELEMENT_DISCRETE"
    FIELDS = [
        Field("eid", int, 8),
        Field("pid", int, 8),
        Field("n1", int, 8),
        Field("n2", int, 8),
        Field("vid", int, 8),
        Field("s", float, 16),
        Field("pf", int, 8),
        Field("offset", float, 16),
    ]
    MIN_KEEP = len(FIELDS)
    NODE_FIELDS = ["n1", "n2"]
    #: The ``_LCO`` card: the offset curve, and the one for dynamic relaxation.
    LCO_FIELDS = [Field("lcid", int, 10), Field("lciddr", int, 10)]
    OPTIONS = ("_LCO",)

    def __init__(self, name: str, table: TableBody, lco: TableBody | None = None) -> None:
        super().__init__(name, table)
        self.lco = lco
        if lco is None and self.has_lco:            # built in code: blank curves
            self.lco = TableBody.from_columns(
                self.LCO_FIELDS, {f.name: np.zeros(len(table), dtype=np.int64)
                                  for f in self.LCO_FIELDS})

    @property
    def has_lco(self) -> bool:
        """Whether this block carries the ``_LCO`` card per element."""
        return "_LCO" in self.name.upper()

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        if "_LCO" not in name.upper():
            return cls(name, TableBody.parse(cls.FIELDS, body_lines))
        # Interleaved: the element card, then its LCO card. Slicing by row needs
        # str lines (the Rust read path may hand the plain form its raw bytes).
        data = [ln for ln in as_lines(body_lines)
                if ln.strip() and not ln.lstrip().startswith("$")]
        _check_interleaved(name, len(data), 2, ("element", "LCO"))
        return cls(name, TableBody.parse(cls.FIELDS, data[0::2]),
                   TableBody.parse(cls.LCO_FIELDS, data[1::2]))

    def option_tables(self) -> dict[str, TableBody]:
        """The per-element option table this block holds (``{"lco": ...}``)."""
        return {} if self.lco is None else {"lco": self.lco}

    def write_body_text(self) -> str | None:
        # _LCO interleaves a card per element: no bulk path for it.
        return None if self.lco is not None else super().write_body_text()

    def write(self) -> list[str]:
        if self.lco is None or len(self.table) == 0:
            return super().write()
        lines = [self.name]
        for element, lco in zip(self.table.write(self._fields_to_write()),
                                self.lco.write(self.LCO_FIELDS), strict=True):
            lines += [element, lco]
        return lines


# --- seat-belt control "elements" (card-based, not connectivity) ------------- #


@register
class ElementSeatbeltSensorKeyword(FieldAccess, Keyword):
    """``*ELEMENT_SEATBELT_SENSOR`` -- what fires a pretensioner or a retractor.

    Card 1 is the sensor's id, its type and whether it may trigger during
    dynamic relaxation. Card 2 is *which* card the type asks for, and the five
    are different questions rather than variants of one: an acceleration at a
    node held over a time (1), a retractor's pull-out *rate* held over a time
    (2), a time (3), a distance between two nodes leaving a band (4), or a
    retractor's pull-out leaving one (5).

    Because the second card follows the type rather than the keyword name, this
    keyword reads itself: the fields of the card the type does not select are
    simply absent, and several sensors may share one block.

    Examples
    --------
    >>> kws = ElementSeatbeltSensorKeyword.read_block(
    ...     "*ELEMENT_SEATBELT_SENSOR", "*ELEMENT_SEATBELT_SENSOR",
    ...     ["         1         1         0",
    ...      "       101         3       5.0     0.001",
    ...      "         2         3",
    ...      "      0.02"])
    >>> [(kw.sbsid, kw.sbstyp) for kw in kws]
    [(1, 1), (2, 3)]
    >>> kws[0].nid, kws[0].acc, kws[1].time
    (101, 5.0, 0.02)
    """

    keyword = "*ELEMENT_SEATBELT_SENSOR"
    GROUPABLE = True
    CARD1 = Card(Field("sbsid", int, 10), Field("sbstyp", int, 10),
                 Field("sbsfl", int, 10))
    #: SBSTYP -> the card it asks for. A type this table does not know reads as
    #: no second card, which leaves the next sensor's card 1 where it belongs
    #: rather than one line out.
    TYPE_CARDS = {
        1: Card(Field("nid", int, 10), Field("dof", int, 10),
                Field("acc", float, 10), Field("atime", float, 10)),
        2: Card(Field("sbrid", int, 10), Field("pulrat", float, 10),
                Field("pultim", float, 10)),
        3: Card(Field("time", float, 10)),
        4: Card(Field("nid1", int, 10), Field("nid2", int, 10),
                Field("dmx", float, 10), Field("dmn", float, 10)),
        5: Card(Field("sbrid", int, 10), Field("pulmx", float, 10),
                Field("pulmn", float, 10)),
    }

    def __init__(self, name: str, values: dict) -> None:
        super().__init__(name)
        self.values = dict(values)

    @classmethod
    def _type_card(cls, sbstyp: object) -> Card | None:
        """The card SBSTYP asks for, or None for a type (or blank) with no card."""
        return cls.TYPE_CARDS.get(sbstyp) if isinstance(sbstyp, int) else None

    @classmethod
    def read_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        out, index = [], 0
        while index < len(data):
            values = cls.CARD1.parse(data[index])
            index += 1
            card = cls._type_card(values.get("sbstyp"))
            if card is not None:
                if index >= len(data):
                    # SBSTYP asked for a second card that is not there. Skipping it
                    # (as this used to) reads as a sensor with no second card at
                    # all -- indistinguishable from a type this table does not
                    # know -- and a write-back then invents nothing had been lost.
                    raise ValueError(
                        f"SBSID {values.get('sbsid')} (type {values.get('sbstyp')}) "
                        "asks for a second card that is not there; the type on "
                        "card 1 is what says whether one follows")
                values.update(card.parse(data[index]))
                index += 1
            out.append(cls(name, values))
        return out or [cls(name, cls.CARD1.parse(""))]

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        return cls.read_block(keyword_line, name, body_lines)[0]

    def write(self) -> list[str]:
        lines = [self.name, self.CARD1.format(self.values)]
        card = self._type_card(self.values.get("sbstyp"))
        if card is not None:
            lines.append(card.format(self.values))
        return lines


@register
class ElementSeatbeltRetractorKeyword(CardKeyword):
    """``*ELEMENT_SEATBELT_RETRACTOR`` -- a seat-belt retractor.

    Card 1 identifies the retractor (SBRID), its trigger node (SBRNID), the fed
    belt element (SBID) and up to four trigger sensors (SID1..SID4, DSID). Card 2
    is the pay-out behaviour (TDEL, PULL, the loading/unloading curves LLCID /
    ULCID, LFED, LCFL, FLOPT). Load-curve fields are ``number`` typed.
    """

    keyword = "*ELEMENT_SEATBELT_RETRACTOR"
    GROUPABLE = False
    CARDS = [
        Card(Field("sbrid", int, 10), Field("sbrnid", int, 10), Field("sbid", int, 10),
             Field("sid1", int, 10), Field("sid2", int, 10), Field("sid3", int, 10),
             Field("sid4", int, 10), Field("dsid", int, 10)),
        Card(Field("tdel", float, 10), Field("pull", float, 10), Field("llcid", number, 10),
             Field("ulcid", number, 10), Field("lfed", float, 10), Field("lcfl", number, 10),
             Field("flopt", number, 10)),
    ]


@register
class ElementSeatbeltPretensionerKeyword(CardKeyword):
    """``*ELEMENT_SEATBELT_PRETENSIONER`` -- a seat-belt pretensioner.

    Card 1: the pretensioner id (SBPRID), its type (SBPRTY) and up to four trigger
    sensors (SBSID1..SBSID4). Card 2: the retractor/curve it acts on (SBRID, TIME,
    PTLCID) and its force limits (LMTFRC, LMTPIN). PTLCID is ``number`` typed.
    """

    keyword = "*ELEMENT_SEATBELT_PRETENSIONER"
    GROUPABLE = False
    CARDS = [
        Card(Field("sbprid", int, 10), Field("sbprty", int, 10), Field("sbsid1", int, 10),
             Field("sbsid2", int, 10), Field("sbsid3", int, 10), Field("sbsid4", int, 10)),
        Card(Field("sbrid", int, 10), Field("time", float, 10), Field("ptlcid", number, 10),
             Field("lmtfrc", float, 10), Field("lmtpin", float, 10)),
    ]


@register
class ElementSeatbeltSlipringKeyword(CardKeyword):
    """``*ELEMENT_SEATBELT_SLIPRING`` -- a seat-belt slip ring.

    Card 1 (SBSRID, the two belt elements SBID1 / SBID2, the friction FC and node
    SBRNID, LTIME, FCS, ONID) is required; card 2 (the loading/unloading friction
    model K, FUNCID, DIRECT, DC, LCNFFD, LCNFFS) is optional and is read/written
    only when present, so a plain slip ring round-trips as a single card.
    """

    keyword = "*ELEMENT_SEATBELT_SLIPRING"
    GROUPABLE = False
    #: A blank LTIME is 1e20 (never released), not zero.
    compare_defaults = {"ltime": 1e20}
    CARDS = [
        Card(Field("sbsrid", int, 10), Field("sbid1", int, 10), Field("sbid2", int, 10),
             Field("fc", float, 10), Field("sbrnid", int, 10), Field("ltime", float, 10),
             Field("fcs", float, 10), Field("onid", int, 10)),
    ]
    CARD2 = Card(
        Field("k", float, 10), Field("funcid", number, 10), Field("direct", int, 10),
        Field("dc", float, 10), Field("_r4", float, 10, reserved=True),
        Field("lcnffd", number, 10),
        Field("lcnffs", number, 10))

    @classmethod
    def read_block(cls, keyword_line, name, body_lines):
        """Every slip ring of the block: a block may hold any number of them.

        Card 2 is optional per slip ring, so where one ring ends is told by the
        card itself: card 1's fifth field is SBRNID, the slip ring node, which
        every ring needs, and card 2's fifth column is unused -- a blank or zero
        there makes the line a card 2.
        """
        data = [ln for ln in as_lines(body_lines)
                if ln.strip() and not ln.lstrip().startswith("$")]
        records: list[list[str]] = []
        for line in data:
            if records and len(records[-1]) == 1 and cls._is_card2(line):
                records[-1].append(line)
            else:
                records.append([line])
        return [cls.from_block(keyword_line, name, record) for record in records] or \
            [cls.from_block(keyword_line, name, [])]

    @classmethod
    def _is_card2(cls, line: str) -> bool:
        fifth = cls.CARDS[0].parse(line).get("sbrnid")
        return not fifth

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        values = cls.CARDS[0].parse(data[0] if data else "")
        keyword = cls(name, values)
        if len(data) > 1:
            keyword.values.update(cls.CARD2.parse(data[1]))
            keyword.card2 = True
        return keyword

    #: Whether card 2 is written: kept when it was read, even all zeros, so a
    #: block reads back the way it was written.
    card2 = False

    def _has_card2(self) -> bool:
        return self.card2 or any(self.values.get(f.name) not in (None, 0, 0.0)
                                 for f in self.CARD2.fields)

    def write(self) -> list[str]:
        lines = [self.name, self.CARDS[0].format(self.values)]
        if self._has_card2():
            lines.append(self.CARD2.format(self.values))
        return lines
