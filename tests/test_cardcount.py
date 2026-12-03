"""HBMToolbox.Tools.CardCountCheck -- doubts about a value-derived card count."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools import CardCountCheck


def _c(*values, width: int = 10) -> str:
    """One card of fixed-width fields; an empty string leaves a column blank."""
    return "".join(f"{value:>{width}}" for value in values).rstrip() + "\n"


def test_a_clean_deck_reports_nothing() -> None:
    src = ("*KEYWORD\n*INITIAL_STRESS_SOLID\n"
           + _c(17, 2) + _c(100.0, 20.0, 30.0, 0.0, 0.0, 0.0, 0.015)
           + _c(110.0, 22.0, 33.0, 0.0, 0.0, 0.0, 0.016)
           + "*END\n")
    report = CardCountCheck(DynaParser.read_string(src)).run()
    assert report.ok
    # Clean *and* complete: NHISV/NTHINT/NTHHSV/IALEGP are unbounded on this
    # class, but this deck leaves them blank -- there is nothing to range-check,
    # so nothing went unchecked and the report must not claim otherwise.
    assert report.complete
    assert "OK" in report.summary()


def test_an_unbounded_field_in_use_is_declared_unchecked() -> None:
    """NHISV has no defensible bound (user materials declare it in the hundreds),
    so a deck that actually uses it gets a clean ``ok`` but not ``complete`` --
    the value was never range-checked and the report has to say so.
    """
    src = ("*KEYWORD\n*INITIAL_STRESS_SOLID\n"
           + _c(17, 1, 6, 1)                                # nint 1, nhisv 6, large
           + _c(100.0, 20.0, 30.0, 0.0, 0.0, width=16)
           + _c(0.0, 0.015, 1.0, 2.0, 3.0, width=16)
           + _c(4.0, 5.0, 6.0, width=16)
           + "*END\n")
    report = CardCountCheck(DynaParser.read_string(src)).run()
    assert report.ok
    assert not report.complete
    assert any("NHISV" in skip.what for skip in report.skipped)


def test_a_whole_numbered_data_card_that_could_not_be_a_card_1_is_not_doubted() -> None:
    """An ``*INTEGRATION_SHELL`` point at ``s = -1`` of weight ``1`` carries no
    decimal anywhere and is perfectly ordinary. Read as a card 1 it would give
    ESOP 11, outside its documented 0/1 -- so it could not be a stolen card 1,
    and doubting it would be a false positive on a valid deck.
    """
    src = ("*KEYWORD\n*INTEGRATION_SHELL\n" + _c(7, 2)
           + _c(-1, 1, 11) + _c(1, 1, 12)
           + "*END\n")
    report = CardCountCheck(DynaParser.read_string(src)).run()
    assert report.ok, [str(d) for d in report.doubts]


def test_a_stolen_card_1_is_reported() -> None:
    """The silent misparse: a count that overshoots by exactly the next
    element's card count. Nothing raises while reading, but the absorbed line
    is exactly what this check exists to name.
    """
    src = ("*KEYWORD\n*INITIAL_STRESS_SOLID\n" + _c(17, 3)
           + _c(100.0, 20.0, 30.0, 0.0, 0.0, 0.0, 0.015)
           + _c(18, 1) + _c(200.0, 40.0, 60.0, 0.0, 0.0, 0.0, 0.03)
           + _c(19, 1) + _c(300.0, 50.0, 70.0, 0.0, 0.0, 0.0, 0.04)
           + "*END\n")
    deck = DynaParser.read_string(src)
    report = CardCountCheck(deck).run()
    assert not report.ok
    assert len(report.doubts) == 1
    doubt = report.doubts[0]
    assert doubt.keyword == "*INITIAL_STRESS_SOLID"
    assert doubt.label == "EID 17"
    assert "18" in doubt.raw
    assert doubt.where.endswith(":2")               # the block's card-1 line


def test_a_zero_written_as_a_real_is_not_a_doubt() -> None:
    """An integer flag written ``0.0`` is a known preprocessor quirk, not a doubt.

    Only a *nonzero* value written with a decimal point is evidence; see
    ``LayoutKeyword._card1_doubts``. Card 1 here is EID 17, NINT 1, NHISV blank,
    LARGE ``0.0`` -- LARGE is the only column with a decimal point, and it is
    zero, so nothing should be flagged.
    """
    src = ("*KEYWORD\n*INITIAL_STRESS_SOLID\n"
           + _c(17, 1, "", "0.0")
           + _c(100.0, 20.0, 30.0, 0.0, 0.0, 0.0, 0.015)
           + "*END\n")
    report = CardCountCheck(DynaParser.read_string(src)).run()
    assert not report.doubts


def test_esop_equally_spaced_leaves_nothing_to_doubt() -> None:
    """``*INTEGRATION_SHELL`` with ``ESOP = 1`` has no point cards at all -- an
    empty ``layout()`` must not be flagged for want of data to check.
    """
    src = "*KEYWORD\n*INTEGRATION_SHELL\n" + _c(7, 0, 1) + "*END\n"
    report = CardCountCheck(DynaParser.read_string(src)).run()
    assert report.ok


def test_an_out_of_range_flag_is_a_doubt_even_when_written_as_an_integer() -> None:
    """``Bound`` catches what the textual signal cannot: a value written as a
    plain whole number but outside its documented range (``NAXES`` is 0 or 12).
    """
    src = ("*KEYWORD\n*INITIAL_STRESS_BEAM\n"
           + _c(17, 0, 1, 0, 0, 0, 7)            # naxes = 7: neither 0 nor 12
           + _c(100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.015)
           + "*END\n")
    report = CardCountCheck(DynaParser.read_string(src)).run()
    assert len(report.doubts) == 1
    assert "NAXES" in report.doubts[0].why


def test_the_seatbelt_sensor_no_longer_silently_drops_a_missing_card() -> None:
    """A type-1 sensor asks for a second card; truncated, it used to be skipped
    rather than refused, so a write-back invented a card the deck never had.
    """
    src = "*KEYWORD\n*ELEMENT_SEATBELT_SENSOR\n" + _c(1, 1, 0) + "*END\n"
    with pytest.raises(ValueError, match="asks for a second card"):
        DynaParser.read_string(src)
