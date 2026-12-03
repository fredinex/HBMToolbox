"""Building blocks for ``compare_default_rules`` (defaults that depend on other values).

A rule is ``rule(values, name) -> default | None`` (see
:attr:`~HBMToolbox.DynaParser.core.keyword.Keyword.compare_default_rules`);
``values`` is the keyword's ``{field name: value}``. These are the shapes the
manual's tables use most -- ``Default: T1`` (the value of another field) and
``Default: 4 for ELFORM 7`` (a value for some values of another field). A
rule says nothing (``None``) when it cannot tell, and the comparison then falls
back to the field's static default, if there is one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable


def _number(value):
    """``value`` if it is a plain number (not a bool, a blank, a ``&parameter``), else ``None``."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        return value if float(value) == float(value) and not isinstance(value, str) else None
    except (TypeError, ValueError):
        return None


def same_as(other: str, fallback: float | None = None) -> Callable:
    """The default is the value of field ``other`` (``Default: T1``).

    A blank ``other`` gives ``fallback`` (its own default) when that is given.
    """
    def rule(values: dict, name: str):
        value = values.get(other)
        if value is None or (isinstance(value, str) and not value.strip()):
            return fallback
        return _number(value)
    return rule


def when(field: str, options: Iterable, default) -> Callable:
    """``default`` while ``field`` is one of ``options`` (``4 (default for ELFORM 7)``).

    Otherwise no claim.
    """
    options = tuple(options)

    def rule(values: dict, name: str):
        value = _number(values.get(field))
        return default if value is not None and value in options else None
    return rule


def divided(field: str, divisor: float, unless: str | None = None) -> Callable:
    """The default is ``field / divisor`` (``Default = SIGY / 200``).

    Not claimed when ``unless`` is a field that is set (non-zero): the value the
    manual means is then taken from elsewhere (a curve).
    """
    def rule(values: dict, name: str):
        value = _number(values.get(field))
        if value is None:
            return None
        if unless is not None:
            other = values.get(unless)
            if other is not None and not (isinstance(other, (int, float)) and other == 0):
                return None
        return value / divisor
    return rule
