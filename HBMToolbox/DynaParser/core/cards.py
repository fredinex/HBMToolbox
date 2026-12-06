"""Typed representation of otherwise-unmodeled fixed-width cards.

A keyword may carry trailing cards it does not break into named fields (e.g. the
optional cards of a material). Rather than keeping them as opaque text,
:class:`Cards` parses each column into a typed token -- an ``int`` (integral
token), ``float`` (real token), :class:`~HBMToolbox.DynaParser.core.field.ParameterRef`
(``&name``) or ``str`` (anything else); a blank column is kept as ``None``. On
write each token is reformatted into its column, so the cards round-trip on the
*value* level: a real may be re-rendered (``7.85e-9`` -> ``7.85e-09``) while
integers, parameter references and strings are preserved. Individual entries can
be read and edited (``cards[row][col] = ...``), which is what lets scripts modify
values that live on a card the keyword does not otherwise model.
"""

from __future__ import annotations

from ..io import formats
from .field import Field, number

#: A single field parsed/formatted with the ``number`` policy (int when written
#: without a decimal/exponent, else float; ``&name`` -> ParameterRef).
_TOKEN = Field("token", number, 10)


def _parse_token(raw: str):
    """Parse one column to int / float / :class:`ParameterRef` / str, or None if blank."""
    if raw.strip() == "":
        return None
    try:
        return _TOKEN.parse(raw)
    except ValueError:
        return raw.strip()        # non-numeric (a flag/name): keep as text


def _format_token(token, width: int) -> str:
    if token is None:
        return " " * width
    if isinstance(token, str):
        return token.rjust(width)
    return _TOKEN.format(token, width)   # int / float / ParameterRef


class Cards:
    """A list of typed card rows (``rows[i][j]`` is one column's typed value)."""

    #: Column width in characters (doubled under LONG format via ``eff_width``).
    BASE_WIDTH = 10

    def __init__(self, rows=None, widths=None) -> None:
        self.rows: list[list] = [list(r) for r in (rows or [])]
        #: ``{row index: base column width}`` for rows not :attr:`BASE_WIDTH`
        #: wide (an 8-wide card among 10-wide ones); the format mode applies.
        self.widths: dict[int, int] = dict(widths or {})

    def _width(self, row: int) -> int:
        return formats.eff_width(self.widths.get(row, self.BASE_WIDTH))

    @classmethod
    def parse(cls, lines, widths=None) -> Cards:
        """Parse raw card lines into typed rows (trailing blank columns dropped).

        *widths* maps a row index to its base column width where that is not
        :attr:`BASE_WIDTH`; the rows keep it for :meth:`write`.
        """
        out = cls(None, widths)
        for index, line in enumerate(lines):
            if formats.is_free_format(line):
                tokens = [_parse_token(t) for t in formats.split_free(line)]
            else:
                width = out._width(index)
                tokens = [_parse_token(line[i:i + width])
                          for i in range(0, len(line), width)]
            while tokens and tokens[-1] is None:   # trailing blanks carry no value
                tokens.pop()
            out.rows.append(tokens)
        return out

    def write(self) -> list[str]:
        """Reformat the typed rows back to fixed-width card lines."""
        lines = []
        for i, row in enumerate(self.rows):
            width = self._width(i)
            lines.append("".join(_format_token(t, width) for t in row).rstrip())
        return lines

    def tokens(self):
        """Yield every non-blank token across all rows (for reference scans)."""
        for row in self.rows:
            for token in row:
                if token is not None:
                    yield token

    def __bool__(self) -> bool:
        return bool(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def __eq__(self, other) -> bool:
        return isinstance(other, Cards) and self.rows == other.rows

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Cards({self.rows!r})"
