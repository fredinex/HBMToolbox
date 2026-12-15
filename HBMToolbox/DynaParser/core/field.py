"""Field descriptor for declarative keyword card layouts.

A :class:`Field` describes one column of a card: its name, value type, column
width and default. It parses a raw column string into a typed value and formats
a value back into a column. Any column whose text is a parameter reference
(``&name``) is parsed into a :class:`ParameterRef` rather than a number, so the
reference text is preserved and resolved lazily (see the params package).
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from ..io import formats

# Fortran-style float without an exponent letter, e.g. "1.0-3" meaning 1.0e-3.
_FORTRAN_EXP = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d+)$")

# A token that is a plain integer (no decimal point or exponent).
_INT_TOKEN = re.compile(r"^[+-]?\d+$")


class number:
    """Marker ``ftype`` for a column that may be an integer *or* a real.

    A token written without a decimal point or exponent is parsed (and written
    back) as ``int``; anything else as ``float``. Used for fields whose meaning
    switches type, e.g. ``*MAT_RIGID`` card 3 ``"LCO or A1"`` (an integer
    coordinate-system id or a real axis component). Not instantiated -- it is
    only used as a sentinel type in :class:`Field`.
    """


@dataclass(frozen=True)
class ParameterRef:
    """A reference to an LS-DYNA parameter, e.g. the field text ``&rho``.

    Attributes
    ----------
    name : str
        The parameter name without the leading ``&``.
    raw : str
        The original field text including the ``&`` (preserved for writing).
    """

    name: str
    raw: str

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.raw

    @property
    def sign(self) -> int:
        """-1 for a negated reference (``-&lc``), else 1.

        The field keeps the sign in :attr:`raw` only; a reference is resolved
        by :attr:`name`, so whatever resolves one has to put the sign back
        (:meth:`~HBMToolbox.DynaParser.params.table.ParameterTable.resolve_ref`).
        """
        return -1 if self.raw.lstrip().startswith("-") else 1


def parse_float(token: str) -> float:
    """Parse an LS-DYNA float, tolerating Fortran exponent quirks.

    Handles ``D``/``d`` exponent markers and exponents written without an ``E``
    (e.g. ``1.0-3``).

    Examples
    --------
    >>> parse_float("1.5")
    1.5
    >>> parse_float("1.0-3")
    0.001
    >>> parse_float("2.5D2")
    250.0
    """
    token = token.strip().replace("D", "E").replace("d", "e")
    try:
        return float(token)
    except ValueError:
        match = _FORTRAN_EXP.match(token)
        if match:
            return float(f"{match.group(1)}e{match.group(2)}")
        raise


#: How a ``&parameter`` in a field that decides a card layout -- a count
#: (NIP), an option flag (ICOMP, FLAG), a formulation (FORM) -- is resolved
#: while a deck is read, written or converted; None outside of those.
_LAYOUT_RESOLVER: ContextVar = ContextVar("layout_resolver", default=None)


@contextmanager
def layout_parameters(resolve):
    """Resolve ``&parameter`` values in layout decisions through ``resolve``
    (``ParameterRef -> value``) for the duration: LS-DYNA reads the cards a
    parametrized NIP or FORM asks for, and so must the reader and the writer.
    A value that does not resolve stays a reference, as before."""
    token = _LAYOUT_RESOLVER.set(resolve)
    try:
        yield
    finally:
        _LAYOUT_RESOLVER.reset(token)


def layout_value(value: object) -> object:
    """``value``, a ``&parameter`` resolved when a layout resolver is active
    (:func:`layout_parameters`) and it resolves to a number."""
    if not isinstance(value, ParameterRef):
        return value
    resolve = _LAYOUT_RESOLVER.get()
    if resolve is None:
        return value
    try:
        resolved = resolve(value)
    except Exception:  # noqa: BLE001 -- undefined, cyclic: stays a reference
        return value
    return resolved if isinstance(resolved, (int, float)) and not isinstance(resolved, bool) \
        else value


def whole(value: object, default: int | None = None) -> int | None:
    """A card value as a plain int, or ``default`` when it is blank, text or a
    ``&parameter`` -- a parameter resolved while a deck is read or written
    (:func:`layout_parameters`), so a parametrized count is still a count.

    Examples
    --------
    >>> whole(3), whole(None), whole(None, 0)
    (3, None, 0)
    """
    value = layout_value(value)
    try:
        return int(value)                     # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


class Field:
    """One column of a card layout.

    Parameters
    ----------
    name : str
        Field name (used for attribute/dict access on the keyword).
    ftype : type
        ``int``, ``float`` or ``str``.
    width : int
        Column width in fixed format.
    default : object, optional
        Value used when the column is blank.
    doc : str, optional
        One-line description (surfaced in documentation).
    reserved : bool, optional
        Mark an unused gap in a card layout (LS-DYNA's blank columns). The column
        keeps the layout aligned and is still parsed, but it is always *written*
        blank -- a deck that filled the gap with zeros does not make them ours.
    """

    def __init__(self, name: str, ftype: type = str, width: int = formats.DEFAULT_WIDTH,
                 default: object = None, doc: str = "", reserved: bool = False) -> None:
        self.name = name
        self.ftype = ftype
        self.base_width = width
        self.default = default
        self.doc = doc
        self.reserved = reserved

    @property
    def width(self) -> int:
        """Effective column width under the active input format (see
        :func:`~HBMToolbox.DynaParser.io.formats.eff_width`)."""
        return formats.eff_width(self.base_width, text=self.ftype is str)

    def parse(self, raw: str) -> object:
        """Parse a raw column string into a typed value or :class:`ParameterRef`.

        Examples
        --------
        >>> Field("nid", int).parse("      42")
        42
        >>> Field("x", float).parse("   1.5  ")
        1.5
        >>> Field("rho", float).parse("&dens")
        ParameterRef(name='dens', raw='&dens')
        >>> Field("lcid", number).parse("   -&act")        # signed parameter ref
        ParameterRef(name='act', raw='-&act')
        >>> Field("lco", number).parse("       7")          # integer form kept
        7
        >>> Field("a1", number).parse("     1.5")           # real form kept
        1.5
        """
        token = raw.strip()
        # An inline "$" comment after the value ("1$ pelvis"): a numeric field
        # cannot hold a "$", so everything from it on is a comment. Character
        # fields (titles, names, aliases) keep theirs -- see formats.strip_comment.
        if "$" in token and self.ftype is not str:
            token = formats.strip_comment(token).strip()
        if token == "":
            return self.default
        # A parameter reference, optionally with a leading sign (e.g. a load-curve
        # id written as a negated reference, ``-&lc``). The sign is kept in raw.
        core = token[1:] if token[:1] in "+-" else token
        if core.startswith("&"):
            return ParameterRef(name=core[1:], raw=token)
        if self.ftype is int:
            # Some preprocessors write integer flags in float form ("0.0"); read
            # the value through the float parser and truncate, as LS-DYNA does.
            try:
                return int(token)
            except ValueError:
                return int(parse_float(token))
        if self.ftype is float:
            return parse_float(token)
        if self.ftype is number:
            # int when written without a decimal point/exponent, else float;
            # the written form is thus preserved on round-trip.
            return int(token) if _INT_TOKEN.match(token) else parse_float(token)
        return token

    def format(self, value: object, width: int | None = None) -> str:
        """Format a value into a fixed-width column.

        Examples
        --------
        >>> Field("nid", int).format(42)
        '      42'
        >>> Field("rho", float).format(ParameterRef("dens", "&dens"))
        '&dens   '
        >>> Field("_r4", float, reserved=True).format(0.0)   # unused gap: blank
        '        '
        >>> try:
        ...     Field("nid", int, 8).format(123456789)
        ... except formats.FieldOverflowError as exc:
        ...     print(exc)
        123456789 needs 9 columns, the field has 8 (field 'nid')
        >>> try:
        ...     Field("lcid", int, 8).format(ParameterRef("very_long", "&very_long"))
        ... except formats.FieldOverflowError as exc:
        ...     print(exc)
        &very_long needs 10 columns, the field has 8 (field 'lcid')

        Raises
        ------
        ~HBMToolbox.DynaParser.io.formats.FieldWriteError
            If an integer or a ``*PARAMETER`` reference is wider than the column,
            or a real is ``nan``/``inf`` -- any of which would make LS-DYNA
            misread the card (see
            :func:`~HBMToolbox.DynaParser.io.formats.format_fixed`).
        """
        width = self.width if width is None else width
        if self.reserved:                    # an unused gap is never written
            return " " * width
        if isinstance(value, ParameterRef):
            # A reference too wide for its column shifts every following field of
            # the line, exactly as an over-wide integer does -- and LS-DYNA's own
            # limit (7 characters, so "&name" fits I8) says a deck should not
            # contain one. Refused rather than written, like every other value
            # that cannot fit; see io.formats.
            if len(value.raw) > width:
                raise formats.FieldOverflowError(
                    f"{value.raw} needs {len(value.raw)} columns, the field has "
                    f"{width}", value=value, width=width, field=self.name)
            # Left-justified, whatever the column holds: a reference is a name
            # (LS-DYNA reads "&name" anywhere in its columns).
            return value.raw.ljust(width)
        # Character fields are left-justified (the LS-DYNA convention for
        # alphanumeric entries: titles, *MAT_RIGID's ALIAS, sensor type names);
        # numbers stay right-justified.
        if self.ftype is str and isinstance(value, str):
            return value.ljust(width)
        # Passing the name only labels a FieldOverflowError / NonFiniteValueError.
        return formats.format_fixed(value, width, self.name)

    def zero_value(self) -> object:
        """The explicit zero written for this column when a card must not be blank.

        ``0`` for integer / ``number`` columns, ``0.0`` for reals, and ``None``
        (left blank) for text and reserved columns -- used to fill an otherwise-empty
        card line.
        """
        if self.reserved:
            return None
        if self.ftype is float:
            return 0.0
        if self.ftype is int or self.ftype is number:
            return 0
        return None


#: A column that reads as a number: an integer, a real, or a Fortran real
#: without its ``E`` (``1.0-3``).
_NUMERIC_TOKEN = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+|[+-]\d+)?$")


class Word(Field):
    """A column that holds a word or a number -- the manual's ``A/I``, ``I/A``, ``A/F``.

    A token written as a whole number is read (and written back) as an ``int``,
    one written as a real as a ``float``, anything else as the text it is: a
    sensor's ``LAYER`` is ``TOP`` or the number of an integration point, a
    miscellaneous sensor's ``I1`` a node id or a component word. A text value is
    written left-justified and a number right-justified, so a deck comes back as
    it was written. A ``&parameter`` stays a :class:`ParameterRef`.

    Examples
    --------
    >>> Word("layer").parse("       TOP"), Word("layer").parse("         3")
    ('TOP', 3)
    >>> Word("defcv").parse("LASTSTEP"), Word("defcv").parse("     0.5")
    ('LASTSTEP', 0.5)
    >>> Word("layer").format("TOP"), Word("layer").format(3)
    ('TOP       ', '         3')
    """

    def __init__(self, name: str, width: int = 10,
                 default: object = None, doc: str = "") -> None:
        super().__init__(name, str, width, default, doc)

    def parse(self, raw: str) -> object:
        value = super().parse(raw)
        if isinstance(value, str) and _NUMERIC_TOKEN.match(value):
            return int(value) if _INT_TOKEN.match(value) else parse_float(value)
        return value
