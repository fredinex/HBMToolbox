"""*CONTROL_SOLID / _RIGID / _SOLUTION / _PARALLEL / _COUPLING: card 1 named.

The cards stay stored as read; the names are a schema over them, so a deck
round-trips byte for byte, a later card without names is kept, and setting a
field changes that column only.
"""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser

DECK = """*KEYWORD
*CONTROL_SOLID
         1         0         4         2         0       1.0
       1       2       3       4       5       6       7       8       9      10
*CONTROL_RIGID
         0         0         0         0         0         0         0         0
*CONTROL_SOLUTION
         0         0         1
*CONTROL_PARALLEL
         4         0         1
*CONTROL_COUPLING
    1000.0       1.0    1000.0
*END
"""


@pytest.fixture
def deck():
    return DynaParser.read_string(DECK)


def _kw(deck, name):
    return next(k for k in deck.keywords if k.name.upper() == name)


def test_the_deck_round_trips_unchanged(deck) -> None:
    out = [line for kw in deck.keywords for line in kw.write()]
    assert out == [line.rstrip() for line in DECK.strip().splitlines()]


@pytest.mark.parametrize("name, field, value", [
    ("*CONTROL_SOLID", "niptets", 4), ("*CONTROL_SOLID", "t10jtol", 1.0),
    ("*CONTROL_RIGID", "plotel", 0), ("*CONTROL_SOLUTION", "isnan", 1),
    ("*CONTROL_PARALLEL", "ncpu", 4), ("*CONTROL_COUPLING", "unforc", 1000.0),
])
def test_card_one_reads_by_name(deck, name, field, value) -> None:
    assert getattr(_kw(deck, name), field) == value


def test_a_set_field_changes_its_column_and_keeps_the_rest(deck) -> None:
    solid = _kw(deck, "*CONTROL_SOLID")
    solid.niptets = 1
    lines = solid.write()
    assert lines[1] == "         1         0         1         2         0       1.0"
    assert lines[2].split() == [str(i) for i in range(1, 11)]       # card 2 as read


def test_control_solid_card_2_is_eight_wide(deck) -> None:
    """PM1..PM10 are ten 8-wide fields: read as 10-wide they ran together."""
    solid = _kw(deck, "*CONTROL_SOLID")
    assert solid.cards.rows[1] == list(range(1, 11))
    assert solid.write()[2] == "".join(f"{i:8d}" for i in range(1, 11))


@pytest.mark.parametrize("card2", ["", "  "])
def test_a_blank_card_keeps_the_cards_after_it_in_place(card2) -> None:
    """A blank line is a card of defaults (LS-DYNA): card 3 stays card 3."""
    deck = DynaParser.read_string(
        f"*KEYWORD\n*CONTROL_SOLID\n         1\n{card2}\n         1         2\n\n*END\n")
    solid = _kw(deck, "*CONTROL_SOLID")
    assert solid.cards.rows == [[1], [], [1, 2]]
    assert solid.write()[1:] == ["         1", "", "         1         2"]
    again = DynaParser.read_string("*KEYWORD\n" + "\n".join(solid.write()) + "\n*END\n")
    assert _kw(again, "*CONTROL_SOLID").cards.rows == [[1], [], [1, 2]]


def test_unit_conversion_keeps_control_solid_cards_2_and_3() -> None:
    from HBMToolbox.Tools.units import convert_deck

    deck = DynaParser.read_string(
        "*KEYWORD\n*CONTROL_SOLID\n         1\n\n         1         2\n*END\n")
    convert_deck(deck, "kg-mm-ms", "kg-m-s")
    assert _kw(deck, "*CONTROL_SOLID").write()[1:] == ["         1", "",
                                                      "         1         2"]


def test_control_solid_built_from_cards_writes_card_2_eight_wide() -> None:
    from HBMToolbox.DynaParser.core.cards import Cards
    from HBMToolbox.DynaParser.keywords.control import ControlSolid

    solid = ControlSolid("*CONTROL_SOLID", Cards([[1], [1, 2, 3]]))
    assert solid.write()[2] == "       1       2       3"
