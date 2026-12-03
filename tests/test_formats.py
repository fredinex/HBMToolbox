"""Field formatting: fitting floats, and refusing values a column cannot hold."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.io.formats import FieldOverflowError, NonFiniteValueError, fit_float


@pytest.mark.parametrize("value", [1.0, 0.0, 210000.0, 7.85e-9, -1.0 / 3.0,
                                   123456789.123456789, 1.2345678901234e-12, 9.999e30])
def test_fit_float_never_exceeds_width(value: float) -> None:
    for width in (8, 10, 16):
        assert len(fit_float(value, width)) <= width


def test_typical_values_unchanged() -> None:
    # Values that already fit keep their plain repr (no corpus churn).
    assert fit_float(1.0, 16) == "1.0"
    assert fit_float(210000.0, 10) == "210000.0"


def test_wide_coordinate_keeps_alignment() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n*END\n"
    )
    deck.filter("*NODE")[0].set_coordinates(
        np.array([[1.0 / 3.0, 123456789.123456789, 0.0]])
    )
    line = next(ln for ln in deck.write_string().splitlines() if ln.startswith("       1"))
    # 8-col id + three 16-col coordinate fields, no overflow.
    assert len(line) == 8 + 3 * 16


# --- values that cannot be written into their column ------------------------
#
# Both cases used to be written out silently: an over-wide integer shifted every
# following field of the line (and read back with a misleading float error), and
# a nan/inf coordinate round-tripped as a number LS-DYNA will not accept.

_ONE_NODE = ("*KEYWORD\n*NODE\n"
             "       1             0.0             0.0             0.0\n*END\n")


def _node_deck():
    return DynaParser.read_string(_ONE_NODE)


def test_id_wider_than_its_column_raises_instead_of_shifting_the_line() -> None:
    deck = _node_deck()
    deck.filter("*NODE")[0].table.columns["nid"][0] = 123456789   # 9 digits, 8-wide
    with pytest.raises(FieldOverflowError) as excinfo:
        deck.write_string()
    assert excinfo.value.field == "nid"
    assert excinfo.value.row == 0
    assert excinfo.value.width == 8


def test_id_at_the_column_limit_still_writes() -> None:
    # The HBM id blocks sit at 10M-19M -- 8 digits, exactly at the limit. They
    # must not trip the new check.
    deck = _node_deck()
    deck.filter("*NODE")[0].table.columns["nid"][0] = 19999999
    line = next(ln for ln in deck.write_string().splitlines() if ln.startswith("1999"))
    assert line[:8] == "19999999"
    assert len(line) == 8 + 3 * 16


def test_negative_id_counts_its_sign() -> None:
    deck = _node_deck()
    deck.filter("*NODE")[0].table.columns["nid"][0] = -12345678   # 9 columns with sign
    with pytest.raises(FieldOverflowError):
        deck.write_string()


def test_long_format_widths_are_honoured_by_the_check() -> None:
    # Under LONG=Y the NID field is 20 wide, so a 9-digit id is fine there.
    deck = DynaParser.read_string(
        "*KEYWORD LONG=Y\n*NODE\n"
        + "1".rjust(20) + "0.0".rjust(20) * 3 + "\n*END\n")
    deck.filter("*NODE")[0].table.columns["nid"][0] = 123456789
    assert "123456789" in deck.write_string()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")],
                         ids=["nan", "inf", "-inf"])
def test_non_finite_coordinate_raises(bad: float) -> None:
    deck = _node_deck()
    deck.filter("*NODE")[0].set_coordinates(np.array([[bad, 0.0, 0.0]]))
    with pytest.raises(NonFiniteValueError) as excinfo:
        deck.write_string()
    assert excinfo.value.field == "x"
    assert excinfo.value.row == 0


def test_non_finite_never_reaches_the_deck_text() -> None:
    # The failure this guards: written as "nan", read back without complaint.
    deck = _node_deck()
    deck.filter("*NODE")[0].set_coordinates(np.array([[0.0, float("nan"), 0.0]]))
    with pytest.raises(NonFiniteValueError):
        text = deck.write_string()
        assert "nan" not in text          # unreachable; states the invariant


def test_a_float_no_rounding_fits_raises_rather_than_overflowing() -> None:
    # The last resort returned format(value, ".1g") regardless of width, which is
    # the one path in this module back to the column misalignment it exists to
    # prevent. Only reachable on a field narrower than 8 columns.
    with pytest.raises(FieldOverflowError, match="needs 7 columns"):
        fit_float(-1.5e-300, 4, field="x")


def test_ordinary_values_still_fit_as_before() -> None:
    assert fit_float(1.0, 16) == "1.0"
    assert fit_float(210000.0, 10) == "210000.0"
    assert len(fit_float(1.2345678901234e-12, 10)) <= 10


def test_a_real_column_is_never_written_as_an_integer() -> None:
    """Reducing the precision of a large round number lands on an integer.

    ``repr(1e9)`` is twelve characters, so a ten-column field falls back to
    ``%g`` -- which gives ``1000000000``: the right number, written as an
    integer. LS-DYNA reads it back as the real it is, but nothing else about
    the deck says so: a reader, a diff and the next tool along all see an
    integer, and a specific heat of ``1000000000`` beside a mass of
    ``1000000000`` is a column nobody can tell apart.
    """
    for value, width in ((1e9, 10), (7e8, 10), (1.01325e8, 10), (1e15, 12),
                         (123456789.0, 10), (2.5e9, 11)):
        text = fit_float(value, width)
        assert len(text) <= width, (value, width, text)
        assert "." in text or "e" in text or "E" in text, (value, width, text)
        assert float(text) == pytest.approx(value, rel=1e-9)

    # The point goes back where the column has room; where it has not, the
    # shorter scientific form is taken instead.
    assert fit_float(7e8, 10) == "700000000."
    assert fit_float(1e9, 10) == "1e+09"
    # A value whose repr already fits is untouched, which is nearly all of them.
    assert fit_float(210000.0, 10) == "210000.0"
    assert fit_float(0.3, 10) == "0.3"
