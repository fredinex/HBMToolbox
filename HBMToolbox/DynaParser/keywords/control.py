"""Control / global keywords.

Besides the trivial markers (``*KEYWORD``, ``*END``, ``*TITLE``) this module
implements a set of ``*CONTROL_*`` keywords.

Each ``*CONTROL_*`` keyword has one or more required leading cards followed by
optional trailing cards. The card *contents* are preserved verbatim (the fields
vary in width and include reserved blank columns from card to card, so they are
not split into named fields here). On write the optional cards follow the
LS-DYNA convention: an optional card is emitted only if it has a non-zero /
non-blank entry, and whenever a later optional card is written every preceding
optional card is written too (cards are positional and may not have gaps).
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from ..core.card import Card
from ..core.cards import Cards
from ..core.field import Field, number
from ..core.generic import RawBlockKeyword
from ..core.keyword import Keyword
from ..core.registry import register, register_family


def _cf(*names: str) -> Card:
    """A control card of width-10 ``number`` fields (int-or-real, format-preserving)."""
    return Card(*(Field(n, number, 10) for n in names))


class _CardValues:
    """A live ``{field: value}`` view over a control keyword's verbatim ``cards``.

    Addressed through the keyword's :attr:`_ControlKeyword.CARDS` field schema, so
    the editors can read/write named fields while the card storage (and its exact
    round-trip formatting) stays. Columns not covered by ``CARDS`` are preserved.
    """

    def __init__(self, kw: _ControlKeyword) -> None:
        self._kw = kw
        self._pos: dict[str, tuple[int, int]] = {}
        for ci, card in enumerate(kw.CARDS):
            for fj, field in enumerate(card.fields):
                self._pos[field.name] = (ci, fj)

    def get(self, name, default=None):
        loc = self._pos.get(name)
        if loc is None:
            return default
        ci, fj = loc
        rows = self._kw.cards.rows
        if ci < len(rows) and fj < len(rows[ci]) and rows[ci][fj] is not None:
            return rows[ci][fj]
        return default

    def __getitem__(self, name):
        return self.get(name)

    def __setitem__(self, name, value) -> None:
        if name not in self._pos:
            raise KeyError(f"{self._kw.name} has no field {name!r}; "
                           f"fields: {', '.join(self._pos)}")
        self.update({name: value})

    def __contains__(self, name) -> bool:
        return name in self._pos

    # Mapping protocol -- so ``dict(kw.values)`` yields a plain snapshot (the
    # editors take a carry-over copy this way).
    def keys(self):
        return self._pos.keys()

    def __iter__(self):
        return iter(self._pos)

    def __len__(self) -> int:
        return len(self._pos)

    def items(self):
        return [(name, self.get(name)) for name in self._pos]

    def values(self):  # noqa: A003 -- mapping method name
        return [self.get(name) for name in self._pos]

    def update(self, new) -> None:
        merged = {name: self.get(name) for name in self._pos}
        for key, value in new.items():
            if key in self._pos:
                merged[key] = value
        rows = self._kw.cards.rows
        for ci, card in enumerate(self._kw.CARDS):
            n = len(card.fields)
            row = [merged.get(f.name) for f in card.fields]
            row += rows[ci][n:] if ci < len(rows) else []   # keep unmodeled columns
            while row and row[-1] is None:                   # drop trailing blanks
                row.pop()
            if ci < len(rows):
                rows[ci] = row
            else:
                rows.append(row)


# The id registry reads a keyword's ``values`` as a mapping (``isinstance`` of
# ``Mapping``); this view is one without being a ``dict``.
Mapping.register(_CardValues)


@register
class KeywordMarker(RawBlockKeyword):
    """``*KEYWORD`` -- start-of-deck marker.

    Its options are kept as read -- a memory size, ``NCPU=`` -- except the two
    that say what format the cards below it are in: ``LONG=`` and ``I10=`` are
    written as the deck is being written (:func:`~..io.formats.active_mode`).
    Kept verbatim, a deck set to I10 or LONG after it was read (a merge whose
    ids no longer fit eight columns) came out in wide columns under a line
    announcing standard ones, and could not be read back.
    """

    keyword = "*KEYWORD"

    def write(self) -> list[str]:
        from ..io import formats

        mode = formats.active_mode()
        tokens = [t for t in _FORMAT_OPTION.sub(" ", self.keyword_line).split()]
        head, rest = tokens[:1] or ["*KEYWORD"], tokens[1:]
        keep_short = re.search(r"\bLONG\s*=\s*S\b", self.keyword_line, re.IGNORECASE)
        wanted = {"long": ["LONG=K"] if re.search(r"\bLONG\s*=\s*K\b", self.keyword_line,
                                                   re.IGNORECASE) else ["LONG=Y"],
                  "i10": ["I10=Y"]}.get(mode, ["LONG=S"] if keep_short else [])
        return [" ".join([*head, *rest, *wanted]), *self.body_lines]


#: ``LONG=...`` / ``I10=...`` on a ``*KEYWORD`` line (spaces around ``=`` allowed).
_FORMAT_OPTION = re.compile(r"\b(LONG|I10)\s*=\s*[A-Z]+", re.IGNORECASE)


@register
class EndMarker(RawBlockKeyword):
    """``*END`` -- end-of-input marker."""

    keyword = "*END"


@register
class TitleMarker(RawBlockKeyword):
    """``*TITLE`` -- model title (single heading line, preserved verbatim)."""

    keyword = "*TITLE"


@register
@register_family("*COMMENT")
class CommentKeyword(RawBlockKeyword):
    """``*COMMENT`` -- a commented-out keyword card, preserved verbatim.

    Preprocessors (e.g. Oasys PRIMER) comment a keyword card out by prefixing its
    line with ``*COMMENT`` on the *same line* -- ``*CONTACT_TIED_SHELL_...`` becomes
    ``*COMMENT*CONTACT_TIED_SHELL_...``. The whole card (that line plus all its data
    lines, up to the next keyword) is then a comment: LS-DYNA and preprocessors skip
    it, so it is *not* added to the model as live data. This keyword keeps the block
    verbatim and writes it back unchanged, so the commented-out card is not lost.

    The family prefix ``*COMMENT`` matches both the bare ``*COMMENT`` (a free-text
    comment block) and any glued ``*COMMENT*<KEYWORD>`` form.

    ``OPAQUE_VALUES`` says what a unit conversion owes such a block. Nothing in
    it is scaled -- LS-DYNA does not act on it, and neither should a conversion
    -- but that is exactly why it has to be *named*. A commented-out
    ``*SECTION_SHELL`` still holds a thickness, and it will be in the old units
    on the day somebody uncomments it; a free-text block reading "units of this
    model are mks" is a claim the conversion has just made false. So the block
    is reported as unread rather than walked past as a keyword with no fields,
    which would let the report call the deck complete.

    Examples
    --------
    >>> kw = CommentKeyword.from_block(
    ...     "*COMMENT*CONTACT_TIED_SURFACE_TO_SURFACE",
    ...     "*COMMENT*CONTACT_TIED_SURFACE_TO_SURFACE", ["         1         2"])
    >>> kw.write()
    ['*COMMENT*CONTACT_TIED_SURFACE_TO_SURFACE', '         1         2']
    """

    keyword = "*COMMENT"
    OPAQUE_VALUES = True


def _row_has_value(row: list) -> bool:
    """Whether a typed card row carries a non-zero / non-blank entry.

    A row whose every column is blank (None) or a numeric zero has no value; any
    non-zero number, parameter reference or text token counts.
    """
    for token in row:
        if token is None:
            continue
        if isinstance(token, (int, float)) and not isinstance(token, bool):
            if token != 0:
                return True
        else:                       # ParameterRef or a text token (a flag/name)
            return True
    return False


class _ControlKeyword(Keyword):
    """Base for ``*CONTROL_*`` keywords with required + optional cards.

    Subclasses set :attr:`keyword` and :attr:`REQUIRED` (the number of leading
    cards always written). Cards are stored verbatim in :attr:`cards`.
    """

    #: Number of leading cards that are always written (the rest are optional).
    REQUIRED = 1

    #: One per model: a later block replaces an earlier one.
    compare_singleton = True

    #: Optional field schema (list of :class:`Card`) enabling the field editor.
    #: Empty by default -> the keyword is edited as verbatim text; subclasses that
    #: set it get named-field editing over the same verbatim ``cards`` storage.
    CARDS: list = []

    #: ``{card index: base column width}`` of the cards not 10 wide.
    ROW_WIDTHS: dict = {}

    def __init__(self, name: str, cards) -> None:
        super().__init__(name)
        #: The control cards parsed into typed rows (see ``core.cards.Cards``).
        self.cards = (cards if isinstance(cards, Cards)
                      else Cards.parse(cards, self.ROW_WIDTHS))
        # The widths belong to the keyword: a Cards built elsewhere has none
        self.cards.widths = {**self.ROW_WIDTHS, **self.cards.widths}

    @property
    def values(self) -> _CardValues:
        """A live named-field view over :attr:`cards` (uses :attr:`CARDS`)."""
        return _CardValues(self)

    @classmethod
    def _field_names(cls) -> frozenset:
        names = cls.__dict__.get("_FIELD_NAMES")
        if names is None:
            names = frozenset(f.name for card in cls.CARDS for f in card.fields)
            cls._FIELD_NAMES = names
        return names

    # ``kw.endtim = 0.15`` reads and writes the card field, as ``part.secid`` and
    # ``mat.ro`` do -- without this it quietly set a Python attribute and the
    # deck kept its old value.
    def __getattr__(self, name):
        if not name.startswith("_") and name in type(self)._field_names():
            return self.values.get(name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __setattr__(self, name, value) -> None:
        if (not name.startswith("_") and name not in ("name", "cards")
                and name in type(self)._field_names()):
            self.values.update({name: value})
            return
        super().__setattr__(name, value)

    @classmethod
    def from_block(cls, keyword_line: str, name: str, body_lines: list[str]) -> _ControlKeyword:
        # A blank line is a card (all its defaults), as LS-DYNA reads it: dropping
        # it moved the cards after it up one place. Trailing blank lines are none.
        data = [ln for ln in body_lines if not ln.lstrip().startswith("$")]
        while data and not data[-1].strip():
            data.pop()
        return cls(name, data)

    def write(self) -> list[str]:
        rows = self.cards.rows
        required, optional = rows[: self.REQUIRED], rows[self.REQUIRED :]
        last = max((i for i, row in enumerate(optional) if _row_has_value(row)),
                   default=-1)
        return [self.name, *Cards(required + optional[: last + 1], self.cards.widths).write()]


@register
class ControlAccuracy(_ControlKeyword):
    """``*CONTROL_ACCURACY`` (one card: OSU, INN, PIDOSU, IACC, EXACC, SRTFLG)."""

    keyword = "*CONTROL_ACCURACY"
    #: A run setting although PIDOSU names a part set (see ``merge.is_model_wide``).
    MODEL_WIDE = True
    CARDS = [_cf("osu", "inn", "pidosu", "iacc", "exacc", "srtflg")]


@register
class ControlBulkViscosity(_ControlKeyword):
    """``*CONTROL_BULK_VISCOSITY`` (one card: Q1, Q2, TYPE, BTYPE, TSTYPE)."""

    keyword = "*CONTROL_BULK_VISCOSITY"
    CARDS = [_cf("q1", "q2", "type", "btype", "tstype")]


@register
class ControlContact(_ControlKeyword):
    """``*CONTROL_CONTACT`` (cards 1-2 required, cards 3-7 optional)."""

    keyword = "*CONTROL_CONTACT"
    REQUIRED = 2
    CARDS = [
        _cf("slsfac", "rwpnal", "islchk", "shlthk", "penopt", "thkchg", "orien", "enmass"),
        _cf("usrstr", "usrfrc", "nsbcs", "interm", "xpene", "ssthk", "ecdt", "tiedprj"),
    ]


@register
class ControlDynamicRelaxation(_ControlKeyword):
    """``*CONTROL_DYNAMIC_RELAXATION`` (one card: NRCYCK, DRTOL, DRFCTR, ...)."""

    keyword = "*CONTROL_DYNAMIC_RELAXATION"
    CARDS = [_cf("nrcyck", "drtol", "drfctr", "drterm", "tssfdr",
                 "irelal", "edttl", "idrflg")]


@register
class ControlEnergy(_ControlKeyword):
    """``*CONTROL_ENERGY`` (one card: HGEN, RWEN, SLNTEN, RYLEN, ...)."""

    keyword = "*CONTROL_ENERGY"
    CARDS = [_cf("hgen", "rwen", "slnten", "rylen", "irgen")]


@register
class ControlHourglass(_ControlKeyword):
    """``*CONTROL_HOURGLASS`` (one card: IHQ, QH)."""

    keyword = "*CONTROL_HOURGLASS"
    CARDS = [_cf("ihq", "qh")]


@register
class ControlMat(_ControlKeyword):
    """``*CONTROL_MAT`` (one card: MAEF, UMCHK, OLDINTP).

    Global material-model controls: ``MAEF`` (=1 switches off all
    ``*MAT_ADD_EROSION`` / ``*MAT_ADD_DAMAGE_DIEM`` / ``*MAT_ADD_DAMAGE_GISSMO``
    globally), ``UMCHK`` (user-material check) and ``OLDINTP`` (old ``*MAT_024``
    table-interpolation behaviour).
    """

    keyword = "*CONTROL_MAT"
    CARDS = [_cf("maef", "umchk", "oldintp")]


@register
class ControlMppIoLstcReduce(_ControlKeyword):
    """``*CONTROL_MPP_IO_LSTC_REDUCE`` -- flag only (no parameters)."""

    keyword = "*CONTROL_MPP_IO_LSTC_REDUCE"
    REQUIRED = 0


@register
class ControlMppIoNobeamout(_ControlKeyword):
    """``*CONTROL_MPP_IO_NOBEAMOUT`` -- flag only (no parameters)."""

    keyword = "*CONTROL_MPP_IO_NOBEAMOUT"
    REQUIRED = 0


@register
class ControlMppIoNodump(_ControlKeyword):
    """``*CONTROL_MPP_IO_NODUMP`` -- flag only (no parameters)."""

    keyword = "*CONTROL_MPP_IO_NODUMP"
    REQUIRED = 0


@register
class ControlMppIoNod3dump(_ControlKeyword):
    """``*CONTROL_MPP_IO_NOD3DUMP`` -- flag only (no parameters): no ``d3dump``
    restart files are written."""

    keyword = "*CONTROL_MPP_IO_NOD3DUMP"
    REQUIRED = 0


@register
class ControlMppIoNofull(_ControlKeyword):
    """``*CONTROL_MPP_IO_NOFULL`` -- flag only (no parameters).

    Its mere presence suppresses the full-deck restart files ``d3full`` and
    ``runfull``.
    """

    keyword = "*CONTROL_MPP_IO_NOFULL"
    REQUIRED = 0


@register
class ControlMppDecompositionTransformation(Keyword):
    """``*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION`` -- decomposition transforms.

    The body is an arbitrary-length list of transformation operations, read up to
    the next ``*`` keyword. Each operation is one card -- ``TYPE`` (A10) plus
    ``V1``..``V6`` -- and, for the four types that use all nine parameters
    (:data:`TWO_CARD_TYPES`), a second card carrying ``V7``..``V9``.

    ``TYPE`` is one of ``RX``/``RY``/``RZ`` (rotation about an axis, angle in
    ``V1``), ``SX``/``SY``/``SZ`` (scaling, magnitude in ``V1``; the remaining
    parameters are ignored for these six), or ``VEC3``/``C2R``/``S2R``/``MAT``,
    which use ``V1``..``V9``. See Appendix O of the MPP user guide for the
    per-type meaning.

    Operations are kept as a list of ``{field: value}`` dicts in
    :attr:`transformations`, so the count is not fixed by the layout.

    Examples
    --------
    >>> kw = ControlMppDecompositionTransformation.from_block(
    ...     "*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION",
    ...     "*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION",
    ...     ["RX              45.0"])
    >>> kw.transformations[0]["type"], kw.transformations[0]["v1"]
    ('RX', 45.0)
    """
    #: The transformations are applied one after the other: order is meaning.
    compare_collections = {"transformations": "position"}

    keyword = "*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION"
    #: The operation list runs to the next keyword, so a stray blank line inside
    #: it truncates the list for LS-DYNA (lint flags that).
    LIST_TRUNCATES_ON_BLANK = True
    CARD1 = Card(Field("type", str, 10),
                 *(Field(f"v{i}", float, 10) for i in range(1, 7)))
    CARD2 = Card(*(Field(f"v{i}", float, 10) for i in range(7, 10)))
    #: TYPE values whose operation carries the second (V7..V9) card.
    TWO_CARD_TYPES = frozenset({"VEC3", "C2R", "S2R", "MAT"})

    def __init__(self, name: str, transformations=None) -> None:
        super().__init__(name)
        self.transformations = [dict(t) for t in (transformations or [])]

    @staticmethod
    def _type_of(values: dict) -> str:
        """The uppercased TYPE token of one operation ("" when blank)."""
        return str(values.get("type") or "").strip().upper()

    @classmethod
    def _has_second_card(cls, values: dict) -> bool:
        return cls._type_of(values) in cls.TWO_CARD_TYPES

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        transformations = []
        index = 0
        while index < len(data):
            values = cls.CARD1.parse(data[index])
            index += 1
            # The second card belongs to this operation only for the four types
            # that use V7..V9; for the others the next line is a new operation.
            if cls._has_second_card(values) and index < len(data):
                values.update(cls.CARD2.parse(data[index]))
                index += 1
            transformations.append(values)
        return cls(name, transformations)

    def add_transformation(self, type: str, *values: float
                           ) -> ControlMppDecompositionTransformation:
        """Append one operation: ``type`` plus up to nine ``V`` values; chainable.

        Values past ``V6`` are only written for the types that carry the second
        card, matching how the block is read back.
        """
        entry: dict[str, object] = {"type": str(type).upper()}
        for i, value in enumerate(values[:9], start=1):
            entry[f"v{i}"] = float(value)
        self.transformations.append(entry)
        return self

    def write(self) -> list[str]:
        lines = [self.name]
        for values in self.transformations:
            lines.append(self.CARD1.format(values))
            if self._has_second_card(values):
                # zero_blank: for these types LS-DYNA requires the card, so an
                # operation that carries no V7..V9 (a deck that omitted it, or one
                # built by hand) must still emit a real card. Without this it would
                # render as an EMPTY line -- and a blank line terminates this
                # keyword's operation list, silently dropping everything after it.
                lines.append(self.CARD2.format(values, zero_blank=True))
        return lines


@register
class ControlRequireRevision(Keyword):
    """``*CONTROL_REQUIRE_REVISION`` -- the oldest LS-DYNA allowed to run the deck.

    Any number of cards, read up to the next ``*`` keyword: ``RELEASE`` (A10, a
    string such as ``R6.1`` or ``R13.0``), ``SVNREV`` and ``GITREV`` (I10, the
    minimum SVN / git revision within that release). A card with ``RELEASE``
    blank admits any executable that split from the trunk after the revision
    given. Each card is one ``{field: value}`` dict in :attr:`revisions`.

    Examples
    --------
    >>> kw = ControlRequireRevision.from_block(
    ...     "*CONTROL_REQUIRE_REVISION", "*CONTROL_REQUIRE_REVISION",
    ...     ["R6.1           79315", "               78304"])
    >>> [(r["release"], r["svnrev"]) for r in kw.revisions]
    [('R6.1', 79315), (None, 78304)]
    """
    #: One requirement per entry, in the order written.
    compare_collections = {"revisions": "position"}

    keyword = "*CONTROL_REQUIRE_REVISION"
    #: The card list runs to the next keyword, so a stray blank line inside it
    #: truncates the list for LS-DYNA (lint flags that).
    LIST_TRUNCATES_ON_BLANK = True
    CARD = Card(Field("release", str, 10), Field("svnrev", int, 10),
                Field("gitrev", int, 10))

    def __init__(self, name: str = "*CONTROL_REQUIRE_REVISION", revisions=None) -> None:
        super().__init__(name)
        self.revisions = [dict(r) for r in (revisions or [])]

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        return cls(name, [cls.CARD.parse(line) for line in data])

    def add_revision(self, release: str | None = None, svnrev: int | None = None,
                     gitrev: int | None = None) -> ControlRequireRevision:
        """Append one requirement; chainable. ``release=None`` means any branch."""
        self.revisions.append({"release": release, "svnrev": svnrev, "gitrev": gitrev})
        return self

    def write(self) -> list[str]:
        # zero_blank: a card with nothing on it would be an empty line, and an
        # empty line ends the list -- dropping every card after it.
        return [self.name, *(self.CARD.format(r, zero_blank=True) for r in self.revisions)]


@register
class ControlCoupling(_ControlKeyword):
    """``*CONTROL_COUPLING`` (one card: UNLENG, UNTIME, UNFORC, ...)."""

    keyword = "*CONTROL_COUPLING"
    CARDS = [_cf("unleng", "untime", "unforc", "timidl", "flipx", "flipy", "flipz", "subcyl")]


@register
class ControlOutput(_ControlKeyword):
    """``*CONTROL_OUTPUT`` (card 1 required, cards 2-6 optional)."""

    keyword = "*CONTROL_OUTPUT"
    CARDS = [_cf("npopt", "neecho", "nrefup", "iaccop", "opifs", "ipnint",
                 "ikedit", "iflush")]


@register
class ControlParallel(_ControlKeyword):
    """``*CONTROL_PARALLEL`` (one card: NCPU, NUMRHS, CONST, PARA)."""

    keyword = "*CONTROL_PARALLEL"
    CARDS = [_cf("ncpu", "numrhs", "const", "para")]


@register
class ControlRigid(_ControlKeyword):
    """``*CONTROL_RIGID`` (card 1 required, remaining cards optional)."""

    keyword = "*CONTROL_RIGID"
    #: Card 1 named; the later cards (NORBIC, GJADSTF, ...) stay as read.
    CARDS = [_cf("lmf", "jntf", "orthmd", "partm", "sparse", "metalf", "plotel", "rbsms")]


@register
class ControlShell(_ControlKeyword):
    """``*CONTROL_SHELL`` (card 1 required, cards 2-5 optional)."""

    keyword = "*CONTROL_SHELL"
    CARDS = [_cf("wrpang", "esort", "irnxx", "istupd", "theory", "bwc", "miter", "proj")]


@register
class ControlSolid(_ControlKeyword):
    """``*CONTROL_SOLID`` (card 1 required, cards 2-3 optional)."""

    keyword = "*CONTROL_SOLID"
    #: Card 1 named; card 2 (PM1..PM10, eight wide) and card 3 (TET13V, RINRT,
    #: COHEQC) stay as read.
    CARDS = [_cf("esort", "fmatrx", "niptets", "swlocl", "psfail", "t10jtol", "icoh",
                 "tet13k")]
    ROW_WIDTHS = {1: 8}


@register
class ControlSolution(_ControlKeyword):
    """``*CONTROL_SOLUTION`` (one card: SOLN, NLQ, ISNAN, ...)."""

    keyword = "*CONTROL_SOLUTION"
    CARDS = [_cf("soln", "nlq", "isnan", "lcint", "lcacc", "ncdcf", "nocopy")]


@register
class ControlTermination(_ControlKeyword):
    """``*CONTROL_TERMINATION`` (one card: ENDTIM, ENDCYC, DTMIN, ...)."""

    keyword = "*CONTROL_TERMINATION"
    CARDS = [_cf("endtim", "endcyc", "dtmin", "endeng", "endmas", "nosol")]


@register
class ControlTimestep(_ControlKeyword):
    """``*CONTROL_TIMESTEP`` (card 1 required, cards 2-3 optional).

    Card 2 is the mass scaling's: DT2MSF (DT2MS as a factor of the initial
    step), DT2MSLC (DT2MS by a load curve over time), IMSCL (the parts mass
    scaled selectively), RMSCL, EMSCL and IHDO; its columns 4 and 5 are unused.
    Card 3 is kept as written.
    """

    keyword = "*CONTROL_TIMESTEP"
    CARDS = [_cf("dtinit", "tssfac", "isdo", "tslimt", "dt2ms", "lctm", "erode", "ms1st"),
             _cf("dt2msf", "dt2mslc", "imscl", "unused_c4", "unused_c5", "rmscl", "emscl",
                 "ihdo")]
