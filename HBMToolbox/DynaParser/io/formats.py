"""Fixed-width and free-format field helpers for LS-DYNA cards.

LS-DYNA card data is written either in fixed-width columns (the default: ten
fields of eight columns each, 80 columns per line) or in free format with
comma-separated values. The helpers here split a raw card line into field
strings and format values back into columns.
"""

from __future__ import annotations

import contextvars
import math

DEFAULT_WIDTH = 8
LONG_WIDTH = 20
DEFAULT_FIELDS = 10


class FieldWriteError(ValueError):
    """A value that cannot be written into its fixed-width column.

    Raised instead of writing a line LS-DYNA (and our own reader) would misread.
    The two concrete cases are :class:`FieldOverflowError` and
    :class:`NonFiniteValueError`. Attributes are filled in as they become known:
    the formatter knows the value and the column width, the caller adds the field
    name and, on a bulk table, the row.
    """

    def __init__(self, reason: str, *, value: object = None, width: int | None = None,
                 field: str | None = None, row: int | None = None) -> None:
        self.reason = reason
        self.value = value
        self.width = width
        self.field = field
        self.row = row
        super().__init__(reason)

    def __str__(self) -> str:
        where = []
        if self.field is not None:
            where.append(f"field {self.field!r}")
        if self.row is not None:
            where.append(f"row {self.row + 1}")   # 1-based, as a deck is read
        return f"{self.reason} ({', '.join(where)})" if where else self.reason


class FieldOverflowError(FieldWriteError):
    """An integer needs more columns than its field has.

    LS-DYNA reads fixed-format cards by column, so an over-wide id does not just
    look wrong -- it pushes every following field of the line out of place.
    """


class NonFiniteValueError(FieldWriteError):
    """A ``nan`` or ``inf`` reached a real column.

    LS-DYNA has no such literal; a degenerate morph / kriging result would
    otherwise be written out as ``nan`` and read back without complaint.
    """


# The input format a card is read or written in -- LS-DYNA Vol I, "Long Format
# Input" and "I10 Format Input" (Getting Started):
#
# * ``"standard"`` -- the widths the keyword classes declare.
# * ``"long"`` -- ``*KEYWORD LONG=Y``/``K``, or ``+`` after one keyword: every
#   field of 20 characters or fewer becomes 20, except that an A20 becomes
#   A40, and an alphanumeric field wider than 20 becomes A160. ``*NODE`` is
#   then (I20, 3F20, 2I20) and a heading (A70 or A80) is A160.
# * ``"i10"`` -- ``*KEYWORD I10=Y``, or ``%`` after one keyword: the 8-wide
#   fields become 10 and nothing else moves; ``*NODE`` is (I10, 3F16, 2I10).
#
# LONG used to double every width. That is right for the 10- and 80-wide
# fields and wrong for the rest -- *NODE and every *ELEMENT_* came out as I16
# and F32, which LS-DYNA does not read, and headings as A140.
FORMAT_MODES = ("standard", "long", "i10")
_mode: contextvars.ContextVar[str] = contextvars.ContextVar("format_mode",
                                                            default="standard")
#: The mode an enclosing ``*INCLUDE +``/``-``/``%`` (or a keyword's own suffix)
#: put a card in, where that is not the deck's own; ``None`` otherwise. What a
#: keyword read inside it records, so it is written back in the same format.
_override: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "format_override", default=None)

#: The keyword-line suffixes that set the format of one keyword (or, after
#: ``*INCLUDE``, of the whole included file), and back.
SUFFIX_MODES = {"+": "long", "-": "standard", "%": "i10"}
MODE_SUFFIXES = {mode: suffix for suffix, mode in SUFFIX_MODES.items()}


def eff_width(base: int, text: bool = False) -> int:
    """The column width a field of ``base`` characters has in the active format.

    *text* says the field is alphanumeric, which only LONG format asks: an A20
    becomes A40 there where a 20-wide number stays 20.

    Examples
    --------
    >>> with format_mode("long"):
    ...     eff_width(8), eff_width(16), eff_width(20, text=True), eff_width(70, text=True)
    (20, 20, 40, 160)
    >>> with format_mode("i10"):
    ...     eff_width(8), eff_width(16)
    (10, 16)
    """
    mode = _mode.get()
    if mode == "long":
        if base > 20:
            return 160
        return 40 if text and base == 20 else 20
    if mode == "i10":
        return 10 if base == 8 else base
    return base


def active_mode() -> str:
    """The format cards are read and written in right now."""
    return _mode.get()


def override_mode() -> str | None:
    """The mode a suffix put the current card in, or ``None`` (the deck's)."""
    return _override.get()


class format_mode:
    """Context manager: read and write cards in *mode* (see :data:`FORMAT_MODES`).

    *override* marks a mode that is not the deck's own -- a keyword suffix or an
    ``*INCLUDE`` suffix -- so what is read inside it can remember it
    (:func:`override_mode`).
    """

    def __init__(self, mode: str, override: bool = False) -> None:
        if mode not in FORMAT_MODES:
            raise ValueError(f"unknown format mode {mode!r}; use one of {FORMAT_MODES}")
        self.mode = mode
        self.override = override
        self._tokens: tuple = ()

    def __enter__(self) -> format_mode:
        tokens = [_mode.set(self.mode)]
        if self.override:
            tokens.append(_override.set(self.mode))
        self._tokens = tuple(tokens)
        return self

    def __exit__(self, *exc) -> None:
        _mode.reset(self._tokens[0])
        if len(self._tokens) > 1:
            _override.reset(self._tokens[1])


class long_format(format_mode):
    """Context manager activating LONG-format field widths."""

    def __init__(self) -> None:
        super().__init__("long")


def deck_mode(long: str | None, i10: bool = False) -> str:
    """The format a deck's ``*KEYWORD`` line puts its cards in.

    ``LONG=Y`` and ``LONG=K`` read long input; ``LONG=S`` *reads standard* input
    (it only makes LS-DYNA's own structured output long) -- the manual's three
    options, where this used to read long for all of them. ``I10=Y`` is I10.
    Used for writing as well: the deck is written back under the same
    ``*KEYWORD`` line, so it has to be in the format that line announces.
    """
    if long in ("Y", "K"):
        return "long"
    return "i10" if i10 else "standard"


def suffix_mode(keyword_line: str) -> str | None:
    """The mode a ``+``, ``-`` or ``%`` after the keyword name asks for, or None.

    Examples
    --------
    >>> suffix_mode("*NODE +"), suffix_mode("*NODE%"), suffix_mode("*INCLUDE -")
    ('long', 'i10', 'standard')
    >>> suffix_mode("*NODE"), suffix_mode("*KEYWORD LONG=Y")
    (None, None)
    """
    tokens = keyword_line.split()
    if not tokens:
        return None
    if len(tokens) > 1 and tokens[1] in SUFFIX_MODES:
        return SUFFIX_MODES[tokens[1]]
    head = tokens[0]
    if len(head) > 1 and head[-1] in SUFFIX_MODES:
        return SUFFIX_MODES[head[-1]]
    return None


def is_free_format(line: str) -> bool:
    """Return whether a data line uses comma-separated (free) format.

    Parameters
    ----------
    line : str
        A single card line (without the trailing newline).

    Returns
    -------
    bool

    Examples
    --------
    >>> is_free_format("1, 0.0, 0.0, 0.0")
    True
    >>> is_free_format("       1     0.0")
    False
    """
    return "," in line


def strip_comment(line: str) -> str:
    """Return ``line`` without a trailing ``$`` comment.

    A ``$`` in column one starts a comment *line* (dropped when a block's body is
    read). Preprocessors -- PRIMER and LS-PrePost especially -- also write
    explanatory comments *after* a card's fields, sometimes with no space before
    the ``$``, which turns the last value into ``"1$"``. Cutting there is safe
    only where a ``$`` cannot be data: numeric fields and the hand-tokenised
    PRIMER / ``*GROUP`` cards. Titles, names and file paths keep theirs.

    Examples
    --------
    >>> strip_comment("         1         2$ nparts, nsets")
    '         1         2'
    >>> strip_comment("       1$")
    '       1'
    >>> strip_comment("       1       2")
    '       1       2'
    """
    return line.split("$", 1)[0]


def split_tokens(line: str) -> list[str]:
    """Whitespace-separated fields of a card line, trailing comment removed.

    Examples
    --------
    >>> split_tokens("   1   2$ a comment")
    ['1', '2']
    >>> split_tokens("$ only a comment")
    []
    """
    return strip_comment(line).split()


def split_fixed(line: str, width: int = DEFAULT_WIDTH, count: int = DEFAULT_FIELDS) -> list[str]:
    """Split a fixed-width card line into ``count`` raw field strings.

    Fields beyond the end of the line are returned as empty strings, so the
    result always has ``count`` elements. Field contents are returned verbatim
    (not stripped) to preserve formatting.

    Examples
    --------
    >>> split_fixed("       1       2", width=8, count=3)
    ['       1', '       2', '']
    """
    line = line.rstrip("\n")
    return [line[i * width:(i + 1) * width] for i in range(count)]


def split_free(line: str) -> list[str]:
    """Split a free-format (comma-separated) card line into stripped tokens.

    Examples
    --------
    >>> split_free("1, 2.0,3 ")
    ['1', '2.0', '3']
    """
    return [token.strip() for token in line.rstrip("\n").split(",")]


def split_card(line: str, width: int = DEFAULT_WIDTH,
               count: int = DEFAULT_FIELDS) -> list[str]:
    """A card line's raw fields, fixed-width or comma-separated as it is written.

    An id list (a set's, a history's) may be written either way, as any card;
    a free line gives as many fields as it has.

    Examples
    --------
    >>> split_card("1,2, 3", width=10, count=8)
    ['1', '2', '3']
    >>> split_card("         1         2", width=10, count=3)
    ['         1', '         2', '']
    """
    if is_free_format(line):
        return split_free(line)
    return split_fixed(line, width, count)


def parse_id_card(line: str, width: int = 10) -> tuple[int | None, str]:
    """Split an ``ID, HEADING`` card into ``(id, heading)``.

    ``ID`` occupies the first column (I10 by default); the rest of the line is
    the heading, kept verbatim (only trailing blanks dropped) so free text
    round-trips.

    Examples
    --------
    >>> parse_id_card("         7my load  ")
    (7, 'my load')
    """
    width = eff_width(width)
    token = line[:width].strip()
    return (int(token) if token else None), line[width:].rstrip()


def format_id_card(id_value: int | None, heading: str, width: int = 10) -> str:
    """Render an ``ID, HEADING`` card back to one line (the inverse of :func:`parse_id_card`)."""
    width = eff_width(width)
    head = " " * width if id_value is None else f"{int(id_value):>{width}d}"
    return (head + (heading or "")).rstrip()


def format_fixed(value: object, width: int = DEFAULT_WIDTH,
                 field: str | None = None) -> str:
    """Right-justify a single value into a fixed-width column.

    A value of ``None`` renders as blanks. An integer that does not fit raises
    :class:`FieldOverflowError` rather than shifting every following column of
    the line (reals are re-fitted instead; see :func:`fit_float`). Over-wide
    *text* is still returned unchanged -- a long title spills into no data.
    ``field`` only labels the error.

    Examples
    --------
    >>> format_fixed(1, 8)
    '       1'
    >>> format_fixed(None, 4)
    '    '
    >>> try:
    ...     format_fixed(123456789, 8, field="nid")
    ... except FieldOverflowError as exc:
    ...     print(exc)
    123456789 needs 9 columns, the field has 8 (field 'nid')
    """
    if value is None:
        text = ""
    elif isinstance(value, float):  # numpy float64 is a subclass of float
        text = fit_float(float(value), width, field)
    else:
        text = str(value)
        if len(text) > width and hasattr(value, "__index__"):
            raise FieldOverflowError(
                f"{text} needs {len(text)} columns, the field has {width}",
                value=value, width=width, field=field)
    return text.rjust(width)


def check_int_width(value: int, width: int, field: str | None = None,
                    row: int | None = None) -> None:
    """Raise :class:`FieldOverflowError` if ``value`` does not fit ``width`` columns.

    The bare check, for callers that format the column themselves (the numpy and
    Rust bulk-table paths). ``field`` and ``row`` only locate the error.

    Examples
    --------
    >>> check_int_width(12345678, 8)
    >>> try:
    ...     check_int_width(-12345678, 8, field="nid", row=41)
    ... except FieldOverflowError as exc:
    ...     print(exc)
    -12345678 needs 9 columns, the field has 8 (field 'nid', row 42)
    """
    digits = len(str(int(value)))
    if digits > width:
        raise FieldOverflowError(
            f"{value} needs {digits} columns, the field has {width}",
            value=value, width=width, field=field, row=row)


def check_finite(value: float, width: int | None = None, field: str | None = None,
                 row: int | None = None) -> None:
    """Raise :class:`NonFiniteValueError` if ``value`` is ``nan`` or ``inf``.

    Examples
    --------
    >>> check_finite(1.5)
    >>> try:
    ...     check_finite(float("inf"), field="x", row=8841)
    ... except NonFiniteValueError as exc:
    ...     print(exc)
    non-finite value inf (field 'x', row 8842)
    """
    if not math.isfinite(value):
        raise NonFiniteValueError(f"non-finite value {value}",
                                  value=value, width=width, field=field, row=row)


def _still_a_real(text: str, width: int) -> str | None:
    """*text* as something that reads as a real, or None if it cannot.

    ``format(1e9, ".10g")`` is ``"1000000000"``: the right number, written as
    an integer. In a fixed-format real column LS-DYNA reads it back as the
    real it is, but nothing else about the deck says so -- a reader, a diff
    and the next tool along all see an integer, and a specific heat of
    ``1000000000`` beside a mass of ``1000000000`` is a column nobody can
    tell apart.

    So a decimal point is put back where the column has room for one, and
    where it has not the caller's next (shorter) candidate is asked for
    instead -- which is scientific notation, and unambiguous by construction.

    Examples
    --------
    >>> _still_a_real("1000000000", 12)
    '1000000000.'
    >>> _still_a_real("1000000000", 10) is None
    True
    >>> _still_a_real("2500.0", 10)      # already a real: untouched
    '2500.0'
    >>> _still_a_real("1e+09", 10)       # an exponent says it too
    '1e+09'
    """
    if "." in text or "e" in text or "E" in text:
        return text
    return f"{text}." if len(text) < width else None


def fit_float(value: float, width: int, field: str | None = None) -> str:
    """Format a float to fit within ``width`` columns without losing alignment.

    The plain shortest repr is used when it already fits (so typical values are
    unchanged); otherwise the precision is reduced (falling back to scientific
    notation) until the text fits. ``nan`` / ``inf`` raise
    :class:`NonFiniteValueError` -- they would fit the column happily and be
    read back as a number, but LS-DYNA has no such literal. ``field`` only
    labels the error.

    What comes out always reads as a real. Reducing the precision of a large
    round number lands on an integer literal -- ``1e9`` at ten columns is
    ``1000000000`` -- and a real column that says integer is a column the next
    reader has to guess about (see :func:`_still_a_real`).

    Examples
    --------
    >>> fit_float(1.0, 16)
    '1.0'
    >>> fit_float(210000.0, 10)
    '210000.0'
    >>> fit_float(7e8, 10)          # 700000000.0 is a column too wide
    '700000000.'
    >>> fit_float(1e9, 10)          # ... and no room even for the point
    '1e+09'
    >>> len(fit_float(123456789.123456789, 10)) <= 10
    True
    >>> len(fit_float(1.2345678901234e-12, 10)) <= 10
    True
    >>> try:
    ...     fit_float(float("nan"), 16, field="x")
    ... except NonFiniteValueError as exc:
    ...     print(exc)
    non-finite value nan (field 'x')

    A value no rounding can squeeze into the column raises rather than returning
    text that would push every following field of the line out of place:

    >>> try:
    ...     fit_float(-1.5e-300, 4, field="x")
    ... except FieldOverflowError as exc:
    ...     print(exc)
    -2e-300 needs 7 columns, the field has 4 (field 'x')
    """
    check_finite(value, width, field)
    text = repr(value)
    if len(text) <= width:
        return text
    for precision in range(min(width, 17), 0, -1):
        candidate = _still_a_real(format(value, f".{precision}g"), width)
        if candidate is not None and len(candidate) <= width:
            return candidate
    # Nothing fits. Every other over-wide value in this module raises rather than
    # silently shifting the rest of the line, and so does this one -- returning
    # the shortest form regardless of width was the one path back to the
    # misalignment the checks above exist to prevent.
    shortest = format(value, ".1g")
    raise FieldOverflowError(
        f"{shortest} needs {len(shortest)} columns, the field has {width}",
        value=value, width=width, field=field)
