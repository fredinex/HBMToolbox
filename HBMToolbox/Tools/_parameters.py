"""Numeric reads of keyword fields with ``&parameter`` references resolved.

The parser keeps a field written ``&name`` as a
:class:`~HBMToolbox.DynaParser.core.field.ParameterRef`, and a table column that
holds one is an object column, so ``float()`` / numpy arithmetic on the raw field
fails. The tools that measure a deck read through :class:`ParameterReader`
instead; the keywords themselves are never changed.
"""

from __future__ import annotations

import numpy as np

from ..DynaParser import Deck
from ..DynaParser.core.field import ParameterRef


class ParameterReader:
    """Numeric reads of keyword fields, a ``&parameter`` resolved.

    The parser keeps a field written ``&name`` as a
    :class:`~HBMToolbox.DynaParser.core.field.ParameterRef` (and a table column
    holding one is an object column), so arithmetic on a raw field fails. The
    reader resolves against the deck's ``*PARAMETER`` table, which it builds
    once (``deck.parameters`` is rebuilt on every access). A value that cannot
    be resolved -- an undefined name, a bad expression, a character parameter --
    is *missing* (``None``; NaN in a float column, 0 in an integer one) rather
    than an error, and its name is kept in :attr:`unresolved` for :meth:`notes`,
    so a caller can leave out what it could not measure and say so.
    """

    def __init__(self, deck: Deck) -> None:
        self._table = deck.parameters
        #: ``name -> why`` for every parameter that could not be resolved.
        self.unresolved: dict[str, str] = {}

    def number(self, value) -> float | None:
        """``value`` as a float; ``None`` for a blank or an unresolvable one."""
        if value is None:
            return None
        if isinstance(value, ParameterRef):
            ref = value
            try:
                value = self._table.resolve_ref(ref)
            except KeyError:
                self.unresolved.setdefault(ref.name, "is not defined")
                return None
            except Exception:        # noqa: BLE001 -- bad expression, cycle
                self.unresolved.setdefault(ref.name, "cannot be evaluated")
                return None
            if isinstance(value, str):
                self.unresolved.setdefault(ref.name, "is a character parameter, not a number")
                return None
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            return None
        return float(value)

    def integer(self, value) -> int | None:
        """``value`` as an int; ``None`` for a blank or an unresolvable one."""
        num = self.number(value)
        return None if num is None or num != num else int(round(num))

    def column(self, table, name: str, *, ints: bool = False) -> np.ndarray:
        """Column ``name`` of ``table`` as a float array (``ints``: int64), the
        references of an object column resolved; NaN (0 for ``ints``) where one
        cannot be. A plain numeric column is returned as it is."""
        col = table.column(name)
        if col.dtype != object:
            return col
        # A blank beside a reference is what it is in a numeric column, 0 --
        # not a value that failed to resolve (NaN), which would leave out the
        # element whose blank THIC means "the section's thickness".
        values = [0.0 if v is None else self.number(v) for v in col.tolist()]
        if ints:
            return np.array([0 if v is None or v != v else int(round(v)) for v in values],
                            dtype=np.int64)
        return np.array([np.nan if v is None else v for v in values], dtype=float)

    def notes(self) -> list[str]:
        """One line per parameter that could not be resolved."""
        return [f"parameter &{name} {why}; what reads it is left out"
                for name, why in self.unresolved.items()]


def int_column(deck: Deck, table, name: str) -> np.ndarray:
    """Column ``name`` of ``table`` as int64, a ``&parameter`` in it resolved
    (0 where it cannot be). A plain integer column costs nothing: the reader --
    and with it the deck's parameter table -- is only built for an object column."""
    col = table.column(name)
    if col.dtype != object:
        return np.asarray(col, dtype=np.int64)
    return ParameterReader(deck).column(table, name, ints=True)
