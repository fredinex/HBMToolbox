"""HBMToolbox.Tools.fields -- a value per element, for render / show fringes."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.DynaParser import read_string
from HBMToolbox.GlView import field as field_mod
from HBMToolbox.GlView import model as model_mod
from HBMToolbox.Tools import ElementField, change_field, element_field

_DECK = """*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
       5             2.0             0.0             0.0
       6             2.0             1.0             0.0
       7             0.0             0.0             1.0
       8             1.0             0.0             1.0
       9             1.0             1.0             1.0
      10             0.0             1.0             1.0
*ELEMENT_SHELL
       1       5       1       2       3       4
       2       6       2       5       6       3
*ELEMENT_SOLID
       1       7       1       2       3       4       7       8       9      10
*SECTION_SHELL
         2         2       0.0         3
       1.5       1.5       1.5       1.5
*SECTION_SHELL
         3         2       0.0         3
       T3        T3        T3        T3
*PART
thin
         5         2
*PART
thick
         6         3
*SECTION_SOLID
         4
*PART
block
         7         4
*END
"""


def _deck(t3: float = 2.5):
    return read_string(_DECK.replace("T3        T3        T3        T3",
                                     f"       {t3}       {t3}       {t3}       {t3}"))


def test_the_thickness_field_is_the_shells_own_thickness():
    field = element_field(_deck(), "thickness")
    eids, values = field.families["shell"]
    assert dict(zip(eids.tolist(), values.tolist(), strict=True)) == {1: 1.5, 2: 2.5}
    assert "solid" not in field.families
    assert field.range() == (1.5, 2.5)
    assert "shell thickness [length]: 1.5 to 2.5 over 2 shell" in field.summary()


def test_a_change_field_is_the_difference_element_by_element():
    change = change_field(_deck(2.5), _deck(3.0), "thickness")
    eids, values = change.families["shell"]
    assert dict(zip(eids.tolist(), values.tolist(), strict=True)) == {1: 0.0, 2: 0.5}
    assert change.name == "thickness change"


def test_a_field_saves_and_loads(tmp_path):
    field = ElementField("mass", "t", {"solid": ([7, 3], [0.1, 0.2]), "shell": ([1], [np.nan])})
    path = field.save(tmp_path / "f")
    assert path.suffix == ".npz" and path.is_absolute()
    back = ElementField.load(path)
    assert (back.name, back.unit) == ("mass", "t")
    assert back.families["solid"][0].tolist() == [7, 3]
    assert np.isnan(back.families["shell"][1][0])


def test_a_field_refuses_what_it_cannot_hold():
    with pytest.raises(ValueError, match="unknown element family"):
        ElementField("x", "", {"brick": ([1], [1.0])})
    with pytest.raises(ValueError, match="2 element ids for 1 values"):
        ElementField("x", "", {"shell": ([1, 2], [1.0])})
    with pytest.raises(ValueError, match="unknown quantity"):
        element_field(_deck(), "stiffness")


def test_values_land_on_the_cells_by_family_and_id():
    deck = _deck()
    model = model_mod.build(deck)
    # Shell 1 and solid 1 share the id: the family keeps them apart.
    values = field_mod.per_cell(model, {"shell": ([1, 2], [1.5, 2.5]), "solid": ([1], [9.0])})
    by_cell = {(model_mod.FAMILY_NAME[int(f)], int(e)): v
               for f, e, v in zip(model.cell_family, model.cell_eid, values, strict=True)}
    assert by_cell == {("shell", 1): 1.5, ("shell", 2): 2.5, ("solid", 1): 9.0}
    only = field_mod.per_cell(model, {"shell": ([1], [1.5])})
    assert np.isnan(only).sum() == 2


def test_minus_pairs_a_repeated_id_as_before():
    from HBMToolbox.Tools import ElementField

    # a deck with shell 2 twice (two includes): the pairing must not go wrong
    a = ElementField("a", "", {"shell": ([1, 2, 2, 3], [10.0, 20.0, 21.0, 30.0])})
    b = ElementField("b", "", {"shell": ([3, 2, 1], [3.0, 2.0, 1.0])})
    eids, values = a.minus(b).families["shell"]
    assert list(eids) == [1, 2, 3]
    assert values[0] == 9.0 and values[2] == 27.0 and values[1] in (18.0, 19.0)
    eids, values = b.minus(a).families["shell"]          # and without repeats
    assert list(eids) == [1, 2, 3] and values[0] == -9.0


def test_minus_keeps_the_pairing_for_the_next_call():
    from HBMToolbox.Tools import ElementField

    pairs: dict = {}
    a = ElementField("a", "", {"shell": ([3, 1, 2], [30.0, 10.0, 20.0])})
    b = ElementField("b", "", {"shell": ([2, 3, 4], [2.0, 3.0, 4.0])})
    first = a.minus(b, pairs=pairs).families["shell"]
    assert list(first[0]) == [2, 3] and list(first[1]) == [18.0, 27.0]
    kept = pairs["shell"]
    a2 = ElementField("a", "", {"shell": ([3, 1, 2], [31.0, 11.0, 21.0])})
    again = a2.minus(b, pairs=pairs).families["shell"]
    assert pairs["shell"] is kept and list(again[1]) == [19.0, 28.0]
    c = ElementField("c", "", {"shell": ([1, 2], [1.0, 2.0])})           # other ids:
    assert list(a.minus(c, pairs=pairs).families["shell"][0]) == [1, 2]  # paired anew
    assert pairs["shell"] is not kept
