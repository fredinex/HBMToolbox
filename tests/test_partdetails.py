"""part_details: one part's keyword, mesh, section, material, hourglass and mass."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.DynaParser import read_string
from HBMToolbox.Tools import part_details
from HBMToolbox.Tools.materials import SYSTEMS
from HBMToolbox.Tools.partdetails import _mass_text, _section_lines

_DECK = """*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             2.0             0.0             0.0
       3             2.0             1.0             0.0
       4             0.0             1.0             0.0
       5             0.0             0.0             3.0
       6             2.0             0.0             3.0
       7             2.0             1.0             3.0
       8             0.0             1.0             3.0
*ELEMENT_SOLID
       1       1       1       2       3       4       5       6       7       8
*ELEMENT_SHELL
       2       2       1       2       3       4
*PART
block
         1         1         1                   7
*PART
skin
         2         2         2
*SECTION_SOLID_TITLE
solid one
         1         2
*SECTION_SHELL
         2        16       1.0         0       0.0         0         0
       0.5       0.5       0.5       0.5
*MAT_ELASTIC_TITLE
steel-ish
         1       2.0  200000.0       0.3
*MAT_ELASTIC
         2       1.0     100.0       0.4
*HOURGLASS
         7         4
*END
"""


def test_a_solid_part_with_its_titled_section_material_hourglass_and_mass():
    d = part_details(read_string(_DECK), 1)
    assert (d.pid, d.title, d.keyword) == (1, "block", "*PART")
    assert d.elements == {"*ELEMENT_SOLID": 1} and d.n_elements == 1 and d.n_nodes == 8
    np.testing.assert_allclose(d.bounds, [[0, 0, 0], [2, 1, 3]])
    assert (d.secid, d.section, d.section_title) == (1, "*SECTION_SOLID", "solid one")
    assert d.section_values == {"elform": 2}
    assert d.materials == [(1, "*MAT_ELASTIC", "steel-ish")]
    assert d.material_values == {"ro": 2.0, "e": 200000.0, "pr": 0.3}
    assert (d.hgid, d.hourglass) == (7, 4)
    assert d.mass.mass == pytest.approx(12.0) and d.mass_complete   # 2 * 6
    np.testing.assert_allclose(d.mass.cog, [1.0, 0.5, 1.5])
    rows = dict(d.rows())
    assert rows["Section"] == "*SECTION_SOLID 1 'solid one'"
    assert rows["Elements"] == "1 (1 solid)" and rows["Size"] == "2 x 1 x 3"
    assert rows["Hourglass"] == "HGID 7, IHQ 4" and rows["Mass"] == "12"


def test_a_shell_parts_four_equal_thicknesses_are_one():
    d = part_details(read_string(_DECK), 2, mass=False)
    assert d.mass is None and d.hgid is None
    rows = d.rows()
    assert ("T", "0.5") in rows and ("ELFORM", "16") in rows
    assert not any(label == "T1" for label, _v in rows)
    assert ("Mass", "not weighed") in rows
    assert _section_lines({"elform": 2, "t1": 1, "t2": 2, "t3": 1, "t4": 1}) == [
        ("ELFORM", "2"), ("T1", "1"), ("T2", "2"), ("T3", "1"), ("T4", "1")]


def test_a_part_the_deck_does_not_define_is_a_key_error():
    with pytest.raises(KeyError):
        part_details(read_string(_DECK), 99)


def test_a_mass_in_a_named_system_is_also_said_in_g_or_kg():
    assert _mass_text(7.28876e-06, SYSTEMS["t-mm-s"]) == "7.28876e-06 t (7.29 g)"
    assert _mass_text(77.0, SYSTEMS["kg-mm-ms"]) == "77 kg (77 kg)"
    assert _mass_text(0.5, None) == "0.5"
    assert "Density" in dict(part_details(read_string(_DECK), 1).rows())


def test_ids_written_as_parameters_are_resolved_and_named() -> None:
    """PID, SECID and MID as &parameters: the part is found by its number,
    and the section and material are shown by number and name."""
    text = (_DECK.replace("*NODE", "*PARAMETER\nI pb      1\nI sb      1\nI mb      1\n*NODE", 1)
            .replace("block\n         1         1         1",
                     "block\n       &pb       &sb       &mb")
            .replace("solid one\n         1", "solid one\n       &sb")
            .replace("steel-ish\n         1", "steel-ish\n       &mb"))
    deck = read_string(text)
    assert deck.resolve_id(deck.parts[0].values["pid"]) == 1
    assert 1 in deck.get_parts()
    details = part_details(deck, 1)
    assert details.secid == "1 (&sb)"
    assert details.materials[0][0] == "1 (&mb)" and details.materials[0][1] == "*MAT_ELASTIC"
    assert details.mass is not None and details.mass.mass > 0.0


def test_combined_rows_add_the_parts_up() -> None:
    from HBMToolbox.Tools import combined_rows

    deck = read_string(_DECK)
    details = [part_details(deck, 1), part_details(deck, 2)]
    rows = dict(combined_rows(details, n_nodes=8))
    assert rows["Parts"] == "2" and rows["Elements"] == "2 (1 shell, 1 solid)"
    assert rows["Nodes"] == "8" and rows["Size"] == "2 x 1 x 3"
    shell = details[1].mass.mass
    assert rows["Mass"] == f"{12.0 + shell:.6g}"
    unweighed = dict(combined_rows([part_details(deck, 1, mass=False)]))
    assert unweighed["Mass"] == "not weighed" and "Nodes" not in unweighed
