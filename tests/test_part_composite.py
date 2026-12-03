"""``*PART_COMPOSITE``: a part whose shells are a stack of layers, and every tool
that looks at parts treating it as one."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from HBMToolbox import DynaParser, Tools
from HBMToolbox.DynaParser.core.registry import resolve
from HBMToolbox.DynaParser.keywords.part import PartCompositeKeyword, PartKeyword
from HBMToolbox.DynaParser.model import ids

#: Part 1 is a plain shell (section 1, material 1); part 2 a two-material
#: laminate on four unit quads (0.5 of material 1 at 45 deg, 0.7 of material 2
#: at -45 deg, 0.3 of material 3); materials 1 and 2 are shared between them.
_DECK = """\
*KEYWORD
*PART
plain
         1         1         1
*SECTION_SHELL
         1         2
       1.0       1.0       1.0       1.0
*PART_COMPOSITE
laminate
         2         2       1.0       0.0     0.001
         1       0.5      45.0         0         2       0.7     -45.0         0
         3       0.3       0.0         0
*MAT_ELASTIC
         1    1.0e-9  210000.0       0.3
         2    2.0e-9   70000.0       0.3
         3    4.0e-9    3000.0       0.3
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             2.0             0.0             0.0
       4             0.0             1.0             0.0
       5             1.0             1.0             0.0
       6             2.0             1.0             0.0
       7             0.0             2.0             0.0
       8             1.0             2.0             0.0
       9             2.0             2.0             0.0
      10             5.0             0.0             0.0
      11             6.0             0.0             0.0
      12             6.0             1.0             0.0
      13             5.0             1.0             0.0
*ELEMENT_SHELL
       1       2       1       2       5       4
       2       2       2       3       6       5
       3       2       4       5       8       7
       4       2       5       6       9       8
       5       1      10      11      12      13
*END
"""

_THICK = """\
*KEYWORD
*PART_COMPOSITE_TSHELL_LONG_CONTACT
thick laminate
OPTCARD          103
         4         5       1.0                             0                   1
       0.2       0.1
         1       1.0      30.0         0        11       0.5
        -1       0.0       0.0         0        12
*PART_COMPOSITE_IGA_SHELL
iga
         5         1       1.0       0.0                   2
         1       0.4       0.0         0
*MAT_ELASTIC
         1    1.0e-9  210000.0       0.3
*END
"""


@pytest.fixture
def deck():
    return DynaParser.read_string(_DECK)


# -- the keyword -------------------------------------------------------------------- #

def test_every_option_resolves_to_the_composite_and_plain_parts_stay_parts():
    for name in ("*PART_COMPOSITE", "*PART_COMPOSITE_TSHELL", "*PART_COMPOSITE_LONG",
                 "*PART_COMPOSITE_IGA_SHELL_LONG_CONTACT", "*PART_COMPOSITE_CONTACT"):
        assert resolve(name)[0] is PartCompositeKeyword, name
    for name in ("*PART", "*PART_INERTIA", "*PART_CONTACT", "*PART_INERTIA_CONTACT"):
        assert resolve(name)[0] is PartKeyword, name


def test_a_composite_part_is_a_part_with_layers(deck):
    assert not deck.unsupported_names
    part = deck.part(2)
    assert isinstance(part, PartCompositeKeyword) and part.title == "laminate"
    assert sorted(p.pid for p in deck.parts) == [1, 2]
    assert part.thickness == pytest.approx(1.5)
    assert part.material_ids == (1, 2, 3)
    assert part.values["marea"] == pytest.approx(0.001)
    assert part.plies.column("b").tolist() == [45.0, -45.0, 0.0]
    # no section, no single material -- and none can be set by mistake
    assert part.mid is None and part.secid is None and part["mid"] is None
    with pytest.raises(AttributeError):
        part.mid = 7
    assert deck.part(1).material_ids == (1,)


def test_the_options_read_and_write_back():
    deck = DynaParser.read_string(_THICK)
    thick, iga = deck.part(4), deck.part(5)
    assert thick.is_tshell and thick.is_long and thick.is_contact and thick.optcard
    assert thick.values["irpl"] == 103 and thick.values["tshear"] == 1
    assert thick.values["fs"] == pytest.approx(0.2)
    assert thick.plies.column("plyid").tolist() == [11, 12]
    assert thick.material_ids == (1,)                  # MID -1: a missing ply, no material
    assert iga.is_iga and iga.values["irl"] == 2 and iga.thickness == pytest.approx(0.4)
    again = DynaParser.read_string(deck.write_string())
    assert deck.compare(again).equal, str(deck.compare(again))
    assert again.part(4).optcard and again.part(4).plies.column("mid").tolist() == [1, -1]


def test_a_round_trip_keeps_every_layer(deck):
    text = deck.write_string()
    assert "*PART_COMPOSITE" in text and "laminate" in text
    again = DynaParser.read_string(text)
    assert deck.compare(again).equal
    assert DynaParser.changed_files(deck, again).equal


# -- ids, references, removal --------------------------------------------------------- #

def test_renumbering_materials_renumbers_the_layers(deck):
    ids.remap_ids(deck.keywords, ids.offset(100), kinds={ids.MATERIAL})
    deck.invalidate_graph()
    assert deck.part(2).material_ids == (101, 102, 103)
    assert deck.part(1).mid == 101
    assert not deck.graph.dangling_references()


def test_a_layer_naming_no_material_is_dangling(deck):
    deck.part(2).plies.columns["mid"][1] = 99
    deck.invalidate_graph()
    found = [(d.category, d.referrer, d.kind, d.missing_id)
             for d in deck.graph.dangling_references()]
    assert found == [("part", 2, "material", 99)]


def test_removing_a_part_keeps_what_the_laminate_still_uses(deck):
    deck.remove_parts([1])
    assert deck.material(1) is not None                 # layer 1 of part 2 uses it
    deck.remove_parts([2])
    assert all(deck.material(m) is None for m in (1, 2, 3))


def test_extracting_the_laminate_keeps_its_layer_materials(deck):
    small = deck.reduce(parts=[2])
    assert [p.pid for p in small.parts] == [2]
    assert all(small.material(m) is not None for m in (1, 2, 3))


def test_changed_files_sees_a_layer(deck):
    other = copy.deepcopy(deck)
    other.part(2).plies.columns["thick"][0] = 0.6
    assert DynaParser.changed_files(deck, other).kinds == {"*PART_COMPOSITE"}


# -- the tools -------------------------------------------------------------------------- #

def test_mass_is_the_sum_of_the_layers(deck):
    report = Tools.MassProperties(deck).run()
    area = 4.0
    laminate = area * (0.5 * 1.0e-9 + 0.7 * 2.0e-9 + 0.3 * 4.0e-9 + 0.001)
    assert report.parts[2].mass == pytest.approx(laminate)
    assert report.parts[1].mass == pytest.approx(1.0 * 1.0 * 1.0e-9)


def test_the_shell_thickness_is_the_laminates(deck):
    eids, thick = Tools.ShellThickness(deck).of_elements()
    by_eid = dict(zip(eids.tolist(), thick.tolist(), strict=True))
    assert by_eid[1] == pytest.approx(1.5) and by_eid[5] == pytest.approx(1.0)
    assert Tools.section_thickness(deck, 2) == pytest.approx((1.5,) * 4)


def test_scaling_the_thickness_scales_the_layers(deck):
    result = Tools.scale_shell_thickness(deck, {2: 2.0})
    assert result.scaled == [2] and not result.failed
    assert deck.part(2).plies.column("thick").tolist() == pytest.approx([1.0, 1.4, 0.6])
    assert deck.part(2).thickness == pytest.approx(3.0)
    assert "_THICKNESS" not in deck.write_string()      # no per-element thickness made


def test_the_summary_lists_the_layer_materials(deck):
    text = Tools.summarize(deck).text()
    line = next(ln for ln in text.splitlines() if "laminate" in ln)
    assert "composite, mat 1 MAT_ELASTIC, 2 MAT_ELASTIC, 3 MAT_ELASTIC" in line


def test_a_unit_conversion_converts_the_layers(deck):
    from HBMToolbox.Tools.units.convert import UnitConverter

    UnitConverter(deck, "t-mm-s", "kg-m-s").run()
    part = deck.part(2)
    assert part.plies.column("thick").tolist() == pytest.approx([5e-4, 7e-4, 3e-4])
    assert part.plies.column("b").tolist() == [45.0, -45.0, 0.0]     # angles stay
    assert part.values["marea"] == pytest.approx(0.001 * 1e3 / 1e-6)     # t/mm2 -> kg/m2


def test_check_names_the_laminate_for_its_layers_and_their_materials(deck):
    after = copy.deepcopy(deck)
    after.part(2).plies.columns["thick"][2] = 0.4
    after.material(3).values["e"] = 4000.0
    report = Tools.ChangeCheck(deck, after, audits=()).run()
    assert set(report.parts) == {2}
    cards = " ".join(report.parts[2].cards)
    assert "*PART_COMPOSITE 2" in cards and "*MAT_ELASTIC 3" in cards


def test_a_material_value_is_not_set_on_a_laminate_without_saying_which_layer(deck):
    with pytest.raises(ValueError, match="PART_COMPOSITE.*which layer"):
        Tools.set_material_value(deck, [2], "ro", factor=1.1)


def test_a_material_shared_with_a_laminate_is_copied_first(deck):
    edit = Tools.set_material_value(deck, [1], "ro", factor=2.0)
    change = edit.changes[0]
    assert change.copied_from == 1 and 2 in change.left_with
    assert deck.material(1).values["ro"] == pytest.approx(1.0e-9)    # the laminate's


def test_colouring_by_material_gives_a_laminate_a_key_of_its_own(deck):
    from HBMToolbox.GlView.model import part_materials

    keys = part_materials(deck)
    assert keys[1] == 1 and keys[2] < 0
    twin = copy.deepcopy(deck)
    assert part_materials(twin)[2] == keys[2]
    assert np.isfinite(keys[2])
