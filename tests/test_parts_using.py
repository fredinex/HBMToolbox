"""``Deck.parts_using``: the parts whose ``*PART`` names a section, material or
hourglass -- what an editor's Only / Hide / Show button acts on."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser

from test_part_composite import _DECK as _COMPOSITE

#: Parts 1 and 2 share section 5 and hourglass 9; part 3 names its section and
#: material through parameters (&sec = 5, &mat = 8).
_DECK = """\
*KEYWORD
*PARAMETER
I sec              5I mat              8
*PART
one
         1         5         7                   9
*PART
two
         2         5         8                   9
*PART
three
         3      &sec      &mat
*END
"""


@pytest.fixture
def deck():
    return DynaParser.read_string(_DECK)


def test_parts_by_section_material_and_hourglass(deck):
    assert deck.parts_using("section", 5) == [1, 2, 3]
    assert deck.parts_using("material", 8) == [2, 3]
    assert deck.parts_using("material", 7) == [1]
    assert deck.parts_using("hourglass", 9) == [1, 2]


def test_a_parameter_is_resolved_on_either_side(deck):
    assert deck.parts_using("material", "&mat") == [2, 3]
    assert deck.parts_using("section", "&sec") == [1, 2, 3]


def test_nothing_uses_an_unknown_id(deck):
    assert deck.parts_using("section", 99) == []
    assert deck.parts_using("material", "&nosuch") == []
    assert deck.parts_using("hourglass", None) == []


def test_a_composite_part_uses_its_layers_materials():
    deck = DynaParser.read_string(_COMPOSITE)
    assert deck.parts_using("material", 1) == [1, 2]
    assert deck.parts_using("material", 3) == [2]
    assert deck.parts_using("section", 1) == [1]


def test_an_unknown_kind_is_refused(deck):
    with pytest.raises(ValueError, match="kind must be one of"):
        deck.parts_using("curve", 1)
