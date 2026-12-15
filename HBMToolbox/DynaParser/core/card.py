"""Card: an ordered group of fields forming one logical card line.

A :class:`Card` parses a single data line into a mapping of field name to typed
value, and formats such a mapping back into a fixed-width line. Repeatable and
optional card groups (``CardGroup``) and the columnar bulk-data body
(``TableBody``) build on this and arrive with the mesh keywords.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar

from ..io import formats
from .field import Field

#: While :func:`trace_cards` runs: the list every card line written is noted in,
#: as ``(line, fields)`` -- so a reader of a block's text can tell which field
#: stands in which columns (:mod:`~HBMToolbox.DynaParser.textindex`).
_TRACE: ContextVar[list | None] = ContextVar("card_trace", default=None)


@contextlib.contextmanager
def trace_cards():
    """Note every card and table line written inside the block.

    Yields the list ``(line, fields)`` pairs are appended to, in the order the
    lines are written (``fields`` the :class:`Field` objects left to right).
    The bulk tables' Rust text path is skipped meanwhile, so their rows are
    noted too.

    >>> card = Card(Field("nid", int), Field("x", float))
    >>> with trace_cards() as lines:
    ...     _ = card.format({"nid": 1, "x": 2.0})
    >>> [(line, [f.name for f in fields]) for line, fields in lines]
    [('       1     2.0', ['nid', 'x'])]
    """
    lines: list = []
    token = _TRACE.set(lines)
    try:
        yield lines
    finally:
        _TRACE.reset(token)


def tracing() -> list | None:
    """The list :func:`trace_cards` notes lines in, or ``None`` outside it."""
    return _TRACE.get()


def note_lines(lines, fields) -> None:
    """Note ``lines`` as written with ``fields`` (left to right), for a writer
    that formats its lines itself rather than through :meth:`Card.format`;
    nothing outside :func:`trace_cards`."""
    trace = _TRACE.get()
    if trace is not None:
        trace.extend((line, tuple(fields)) for line in lines)


class Card:
    """An ordered sequence of :class:`Field` objects = one card line.

    Parameters
    ----------
    *fields : Field
        The fields, left to right.

    Examples
    --------
    >>> card = Card(Field("nid", int), Field("x", float), Field("y", float))
    >>> values = card.parse("       1     1.0     2.0")
    >>> values["nid"], values["x"], values["y"]
    (1, 1.0, 2.0)
    >>> card.format(values)
    '       1     1.0     2.0'
    """

    def __init__(self, *fields: Field) -> None:
        self.fields = list(fields)

    def raw_columns(self, line: str, free: bool | None = None) -> list[str]:
        """The raw text of each field's column, one string per field.

        What :meth:`parse` reads before it types anything. Exposed because the
        *written form* of a column carries information the parsed value does not:
        an integer column written ``100.0`` is a real that has been read as an
        integer, which is how a data card passes for a card 1 (see
        :meth:`~HBMToolbox.DynaParser.core.structured.LayoutKeyword.read_block`).

        Examples
        --------
        >>> from HBMToolbox.DynaParser.core.field import Field
        >>> Card(Field("pid", int), Field("secid", int)).raw_columns("       1       2")
        ['       1', '       2']
        """
        if "$" in line:
            line = formats.strip_comment(line)
        free = formats.is_free_format(line) if free is None else free
        if free:
            tokens = formats.split_free(line)
            return [tokens[i] if i < len(tokens) else "" for i in range(len(self.fields))]
        # Walk the column offsets once (each field width fetched a single time)
        # rather than re-summing preceding widths per field -- the previous
        # ``_start(i)`` form was O(fields^2) and dominated large reads.
        raw = []
        start = 0
        for field in self.fields:
            width = field.width
            raw.append(line[start:start + width])
            start += width
        return raw

    def parse_columns(self, raw: list[str]) -> dict[str, object]:
        """Type the columns :meth:`raw_columns` returned into ``{field: value}``.

        Split out so a caller that needs the raw text *and* the typed values --
        ``LayoutKeyword.read_block``, which asks whether a card was written like
        a card 1 -- walks the columns once rather than twice.
        """
        return {f.name: f.parse(raw[i]) for i, f in enumerate(self.fields)}

    def parse(self, line: str, free: bool | None = None) -> dict[str, object]:
        """Parse a card line into a ``{field_name: value}`` dict.

        A ``$`` comment written after (or into) the fields is cut off the line
        first: the fields are columns, so the comment would otherwise spill from
        the one it starts in across every column after it -- and its text could
        even make the line look free format. A title or heading is not a card and
        keeps its ``$`` (see :func:`~HBMToolbox.DynaParser.io.formats.strip_comment`).

        Examples
        --------
        >>> from HBMToolbox.DynaParser.core.field import Field
        >>> card = Card(Field("pid", int), Field("secid", int))
        >>> card.parse("       1       2$ pelvis, left")
        {'pid': 1, 'secid': 2}
        """
        return self.parse_columns(self.raw_columns(line, free))

    def format(self, values: dict[str, object], free: bool = False,
               zero_blank: bool = False) -> str:
        """Format a ``{field_name: value}`` dict into a card line.

        When ``zero_blank`` is set and the card would otherwise render as a blank
        line (every field empty), it is filled with zeros instead -- ``0`` for
        integer columns, ``0.0`` for reals -- so an emitted card never leaves an
        empty line. Used by keywords (e.g. materials) whose cards are mandatory.
        """
        if free:
            line = ",".join(f.format(values.get(f.name)).strip() for f in self.fields)
        else:
            line = "".join(f.format(values.get(f.name)) for f in self.fields)
            if zero_blank and not line.strip():       # an otherwise-empty card line
                line = "".join(f.format(f.zero_value()) for f in self.fields)
            line = line.rstrip()
        trace = _TRACE.get()
        if trace is not None:
            trace.append((line, self.fields))
        return line
