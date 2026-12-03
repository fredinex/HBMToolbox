"""The ``*PARAMETER`` and ``*PARAMETER_EXPRESSION`` keywords.

Each definition is a type flag (``R``/``I``/``C``) immediately followed by the
parameter name, then a value (``*PARAMETER``) or an expression
(``*PARAMETER_EXPRESSION``). In fixed format the name occupies a 10-column field
(type flag in column 1) and the value the next 10 columns; ``*PARAMETER`` may
pack several pairs across a line. The deck aggregates every parameter keyword
into a single :class:`~HBMToolbox.DynaParser.params.table.ParameterTable`.
"""

from __future__ import annotations

from dataclasses import replace

from ..core.keyword import Keyword
from ..core.registry import register
from ..io import formats
from ..params.table import Parameter

_FIELD = 10  # *PARAMETER uses 10-column fields.


def _split_def(name_field: str) -> tuple[str, str]:
    """Split a ``Rname`` style field into ``(type_flag, name)``."""
    token = name_field.strip()
    return token[0].upper(), token[1:].strip()


def _split_free_expression(line: str) -> tuple[str, str] | None:
    """``(name_field, expression)`` of a free-format expression line, or ``None``
    when the line is in fixed format.

    An expression may hold commas of its own -- ``max(1,2)`` -- so a comma in
    the line does not make it free format, and splitting at every comma cut
    the expression and mangled the name (``Ra        max(1,2)`` became
    parameter ``a        max(1``). Free format is a name and a comma first:
    one token, no blanks, no parenthesis; the expression is everything after
    that comma, its own commas included.

    >>> _split_free_expression("Ra,max(1,2)")
    ('Ra', 'max(1,2)')
    >>> _split_free_expression("Ra        max(1,2)") is None
    True
    """
    head, comma, rest = line.partition(",")
    name = head.strip()
    if not comma or not name or "(" in name or any(c.isspace() for c in name):
        return None
    return name, rest.strip()


def _expression_lines(expression: str, width: int) -> list[str]:
    """``expression`` in lines of at most ``width`` characters, broken at
    blanks: what does not fit on the definition's card goes on continuation
    lines, the name field left blank. A single word longer than ``width``
    keeps its own line.

    >>> _expression_lines("10 + (&a * 1) + (&b * 2)", 16)
    ['10 + (&a * 1) +', '(&b * 2)']
    >>> _expression_lines("rho/2", 70)
    ['rho/2']
    """
    if len(expression) <= width:
        return [expression]                # as written, its blanks included
    lines: list[str] = []
    current = ""
    for word in expression.split():
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    lines.append(current)
    return lines


class _ParameterBase(Keyword):
    """Shared parsing/writing for the parameter keywords."""

    is_expression = False
    #: Merge consecutive same-name blocks on write, so a deck that carries
    #: several ``*PARAMETER`` (or ``*PARAMETER_EXPRESSION``) blocks -- e.g. one
    #: per include file -- emits a single block of each on flat output. They
    #: sort into two distinct adjacent groups (see registry.export_rank), so a
    #: literal block and an expression block never merge into one another.
    GROUPABLE = True

    def __init__(self, name: str, entries: list[Parameter]) -> None:
        super().__init__(name)
        self.entries = entries

    @classmethod
    def from_block(cls, keyword_line: str, name: str, body_lines: list[str]) -> _ParameterBase:
        entries: list[Parameter] = []
        field = formats.eff_width(_FIELD)
        for line in body_lines:
            if line.lstrip().startswith("$") or line.strip() == "":
                continue
            if (cls.is_expression and entries and not line[:field].strip()
                    and "," not in line[:field]):
                # A continuation line: the name field blank, the text goes on
                # with the expression above it -- a long expression broken
                # after an operator (``10 + (&a * 1) +`` / ``(&b * 2)``).
                last = entries[-1]
                entries[-1] = replace(last, raw=f"{last.raw} {line.strip()}".strip())
                continue
            entries.extend(cls._parse_line(line))
        return cls(name, entries)

    @classmethod
    def _parse_line(cls, line: str) -> list[Parameter]:
        field = formats.eff_width(_FIELD)
        if cls.is_expression:
            free = _split_free_expression(line)
            if free is not None:
                return [cls._make(*free)]
        elif formats.is_free_format(line):
            tokens = formats.split_free(line)
            # strict=False: an odd token count means a trailing name with no
            # value, which the `if nf` filter below is meant to drop.
            pairs = zip(tokens[0::2], tokens[1::2], strict=False)
            return [cls._make(nf, val) for nf, val in pairs if nf]
        if cls.is_expression:
            # One definition per line: name in the first field, expression is the rest.
            name_field, value = line[:field], line[field:].strip()
            return [cls._make(name_field, value)] if name_field.strip() else []
        # *PARAMETER: pack (name, value) pairs across the line.
        out: list[Parameter] = []
        for start in range(0, len(line), 2 * field):
            name_field = line[start:start + field]
            value = line[start + field:start + 2 * field].strip()
            if name_field.strip():
                out.append(cls._make(name_field, value))
        return out

    @classmethod
    def _make(cls, name_field: str, value: str) -> Parameter:
        ptype, pname = _split_def(name_field)
        return Parameter(pname, ptype, value, is_expression=cls.is_expression)

    def write(self) -> list[str]:
        field = formats.eff_width(_FIELD)
        lines = [self.name]
        for entry in self.entries:
            name_field = f"{entry.ptype}{entry.name}".ljust(field)
            if self.is_expression:
                first, *more = _expression_lines(entry.raw, 7 * field)  # the card's A70
                lines.append(f"{name_field}{first}".rstrip())
                lines.extend(f"{'':{field}}{text}" for text in more)
            elif len(name_field) > field or len(entry.raw.strip()) > field:
                # A value (or name) wider than its ten columns would run into
                # the next field and come back cut: ``-7.737452E-05`` read as
                # ``-7.737452E``. Free format has no columns to overflow.
                lines.append(f"{entry.ptype}{entry.name},{entry.raw.strip()}")
            else:
                lines.append(f"{name_field}{entry.raw.rjust(field)}".rstrip())
        return lines


@register
class ParameterKeyword(_ParameterBase):
    """``*PARAMETER`` -- literal parameter definitions.

    Examples
    --------
    >>> kw = ParameterKeyword.from_block("*PARAMETER", "*PARAMETER",
    ...                                  ["Rrho         7.85e-9"])
    >>> kw.entries[0].name, kw.entries[0].ptype, kw.entries[0].raw
    ('rho', 'R', '7.85e-9')
    >>> kw.write()
    ['*PARAMETER', 'Rrho         7.85e-9']
    """

    keyword = "*PARAMETER"
    is_expression = False


@register
class ParameterExpressionKeyword(_ParameterBase):
    """``*PARAMETER_EXPRESSION`` -- parameter definitions given as expressions."""

    keyword = "*PARAMETER_EXPRESSION"
    is_expression = True
