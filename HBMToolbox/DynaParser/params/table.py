"""The parameter lookup table for ``*PARAMETER`` / ``*PARAMETER_EXPRESSION``.

Parameters are read into a :class:`ParameterTable` and resolved lazily. The
keyword fields that reference them keep their ``&name`` text (a
:class:`~HBMToolbox.DynaParser.core.field.ParameterRef`); callers resolve a value on demand via
:meth:`ParameterTable.resolve` or :meth:`ParameterTable.resolve_ref`. References
are never substituted back into the keywords.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..core.field import ParameterRef, parse_float
from .expression import ExpressionError, safe_eval


@dataclass
class Parameter:
    """A single parameter definition.

    Attributes
    ----------
    name : str
        Parameter name (without the ``&`` or ``%`` sigil).
    ptype : str
        Type flag: ``"R"`` (real), ``"I"`` (integer) or ``"C"`` (character).
    raw : str
        The literal value text, or the expression text if ``is_expression``.
    is_expression : bool
        Whether ``raw`` is an expression to evaluate.
    """

    name: str
    ptype: str
    raw: str
    is_expression: bool = False


class ParameterTable:
    """A collection of parameters with lazy, cached resolution.

    Examples
    --------
    >>> table = ParameterTable()
    >>> table.add(Parameter("k", "R", "2.0"))
    >>> table.add(Parameter("k2", "R", "k*100", is_expression=True))
    >>> table.resolve("k2")
    200.0
    >>> table.add(Parameter("n", "I", "a/2", is_expression=True))
    >>> table.add(Parameter("a", "I", "5"))
    >>> table.resolve("n")          # integer parameter truncates
    2
    """

    def __init__(self) -> None:
        self._params: dict[str, Parameter] = {}
        self._cache: dict[str, object] = {}

    def add(self, parameter: Parameter) -> None:
        """Add (or replace) a parameter definition."""
        self._params[parameter.name] = parameter
        self._cache.clear()

    def __contains__(self, name: str) -> bool:
        return name in self._params

    def names(self) -> list[str]:
        """Return the sorted parameter names."""
        return sorted(self._params)

    def resolve(self, name: str) -> object:
        """Resolve a parameter to its typed value, evaluating expressions.

        Raises
        ------
        KeyError
            If ``name`` is not defined.
        ExpressionError
            If an expression is invalid or the parameter graph has a cycle.
        """
        return self._resolve(name, frozenset())

    def resolve_ref(self, value: object) -> object:
        """Resolve a :class:`ParameterRef` to its value; pass other values through.

        A negated reference (``-&a``) resolves to the negated value: the field
        keeps the sign in the reference's text, and the name alone would give
        ``+a``. A character parameter has no sign to take and is returned as is.

        >>> table = ParameterTable()
        >>> table.add(Parameter("a", "R", "5"))
        >>> table.resolve_ref(ParameterRef("a", "-&a"))
        -5.0
        """
        if isinstance(value, ParameterRef):
            resolved = self.resolve(value.name)
            if value.sign < 0 and isinstance(resolved, (int, float)):
                return -resolved
            return resolved
        return value

    def _resolve(self, name: str, stack: frozenset[str]) -> object:
        if name in self._cache:
            return self._cache[name]
        if name not in self._params:
            raise KeyError(name)
        if name in stack:
            raise ExpressionError(f"cyclic parameter reference involving {name!r}")
        param = self._params[name]
        if param.is_expression:
            value: object = safe_eval(param.raw, _LazyNames(self, stack | {name}))
            if param.ptype == "I":
                value = int(value)
        elif param.ptype == "I":
            value = _parse_int(param.raw)
        elif param.ptype == "R":
            # LS-DYNA's own number syntax: "1.0D-3", "1.0-3" (parse_float).
            value = parse_float(param.raw)
        else:
            value = param.raw
        self._cache[name] = value
        return value


def _parse_int(text: str) -> int:
    """An integer parameter's value: "5", or a number in float form ("5.0",
    "5.0D0") truncated, as an integer field is read (``Field.parse``)."""
    try:
        return int(text)
    except ValueError:
        return int(parse_float(text))


class _LazyNames(Mapping):
    """Mapping view that resolves parameter names on demand (for expressions)."""

    def __init__(self, table: ParameterTable, stack: frozenset[str]) -> None:
        self._table = table
        self._stack = stack

    def __contains__(self, key: object) -> bool:
        return key in self._table._params

    def __getitem__(self, key: str) -> object:
        if key not in self._table._params:
            raise KeyError(key)
        return self._table._resolve(key, self._stack)

    def __iter__(self):
        return iter(self._table._params)

    def __len__(self) -> int:
        return len(self._table._params)
