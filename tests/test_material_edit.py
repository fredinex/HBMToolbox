"""Tools.set_material_value: the change goes to the parts named, and to no other."""

from __future__ import annotations

import math

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools import set_material_value

_DECK = """*KEYWORD
*SECTION_SHELL
         1         2
       1.0       1.0       1.0       1.0
*MAT_ELASTIC
         7   7.85e-9  210000.0       0.3
*MAT_ADD_EROSION
         7
*MAT_ELASTIC
         9   1.00e-9     100.0       0.4
*PART
left
         1         1         7
*PART
right
         2         1         7
*PART
alone
         3         1         9
*END
"""


@pytest.fixture
def deck():
    return DynaParser.read_string(_DECK)


def test_a_material_of_its_own_changes_in_place(deck):
    edit = set_material_value(deck, [3], "e", factor=2.0)
    assert deck.part(3).mid == 9 and deck.material(9).e == 200.0
    assert [(c.mid, c.old, c.new, c.copied_from) for c in edit.changes] == [(9, 100.0, 200.0, None)]
    assert len(deck.materials) == 2


def test_a_shared_material_is_copied_for_the_parts_named(deck):
    edit = set_material_value(deck, [2], "ro", value=1e-9)
    assert deck.part(1).mid == 7 and deck.material(7).ro == 7.85e-9
    assert deck.part(2).mid == 10 and deck.material(10).ro == 1e-9
    assert deck.material(10).e == 210000.0
    # the erosion card goes with the copy
    assert sorted(kw.mid for kw in deck.filter("*MAT_ADD_EROSION")) == [7, 10]
    assert "a copy of material 7, which part(s) 1 keep unchanged" in edit.text()


def test_every_user_named_changes_the_card_itself(deck):
    set_material_value(deck, [1, 2], "pr", value=0.49)
    assert deck.material(7).pr == 0.49 and len(deck.materials) == 2


def test_nothing_changes_on_a_bad_request(deck):
    with pytest.raises(KeyError, match="no \\*PART with id 4"):
        set_material_value(deck, [2, 4], "ro", factor=2)
    with pytest.raises(KeyError, match="has no field 'rho'"):
        set_material_value(deck, [2], "rho", factor=2)
    with pytest.raises(ValueError, match="either factor or value"):
        set_material_value(deck, [2], "ro")
    assert deck.part(2).mid == 7 and math.isclose(deck.material(7).ro, 7.85e-9)
    assert len(deck.materials) == 2
