"""*ELEMENT_SHELL's per-element option cards, alone and stacked (Manual R16, 19-98)."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.core.registry import resolve
from HBMToolbox.DynaParser.keywords.element import ElementShellKeyword
from HBMToolbox.DynaParser.lint import find_stray_empty_lines
from HBMToolbox.DynaParser.model import ids

_QUAD = "       1       7       1       2       3       4\n"
_QUAD8 = "       1       7       1       2       3       4      11      12      13      14\n"
_THIC = "             1.0             1.1             1.2             1.3            30.0\n"
_MID = "             2.5             2.6             2.7             2.8\n"
_OFFSET = "            0.75\n"
_DOF = "                     101     102     103     104\n"


def _deck(*blocks: str):
    return DynaParser.read_string("*KEYWORD\n" + "".join(blocks) + "*END\n")


def _block(deck, name: str):
    return next(kw for kw in deck.keywords if kw.name == name)


def _nodes(*nids) -> str:
    return "*NODE\n" + "".join(f"{n:>8}{float(n):>16}{float(n % 3):>16}{0.0:>16}\n"
                               for n in nids)


# -- resolution --------------------------------------------------------------------
@pytest.mark.parametrize("name", [
    "*ELEMENT_SHELL_OFFSET", "*ELEMENT_SHELL_DOF", "*ELEMENT_SHELL_BETA",
    "*ELEMENT_SHELL_MCID", "*ELEMENT_SHELL_SHL4_TO_SHL8",
    "*ELEMENT_SHELL_THICKNESS_OFFSET", "*ELEMENT_SHELL_OFFSET_THICKNESS",
    "*ELEMENT_SHELL_BETA_OFFSET_DOF", "*ELEMENT_SHELL_MCID_SHL4_TO_SHL8"])
def test_every_option_and_stack_resolves_to_the_shell(name) -> None:
    assert resolve(name)[0] is ElementShellKeyword


@pytest.mark.parametrize("name", ["*ELEMENT_SHELL_BETA_MCID",
                                  "*ELEMENT_SHELL_COMPOSITE_OFFSET",
                                  "*ELEMENT_SHELL_COMPOSITE_LONG_THICKNESS"])
def test_combinations_the_manual_does_not_define_stay_verbatim(name) -> None:
    # BETA and MCID are one field; where a ply stack sits against an offset
    # card the manual does not say. Read as a composite, the offset card would
    # pass for a ply card -- so neither resolves, and the block is kept as text.
    assert resolve(name)[0] is None
    deck = _deck(name + "\n" + _QUAD + _OFFSET)
    assert not [kw for kw in deck.keywords if isinstance(kw, ElementShellKeyword)]


# -- reading and writing -----------------------------------------------------------------
@pytest.mark.parametrize("block", [
    "*ELEMENT_SHELL_OFFSET\n" + _QUAD + _OFFSET,
    "*ELEMENT_SHELL_DOF\n" + _QUAD + _DOF,
    "*ELEMENT_SHELL_BETA\n" + _QUAD + _THIC,
    "*ELEMENT_SHELL_THICKNESS_OFFSET_DOF\n" + _QUAD + _THIC + _OFFSET + _DOF,
    "*ELEMENT_SHELL_SHL4_TO_SHL8\n" + _QUAD,
    "*ELEMENT_SHELL_THICKNESS\n" + _QUAD8 + _THIC + _MID,
    "*ELEMENT_SHELL_BETA_OFFSET\n" + _QUAD8 + _THIC + _MID + _OFFSET,
])
def test_an_option_block_round_trips_card_for_card(block) -> None:
    kw = _block(_deck(block), block.split("\n")[0])
    assert kw.write() == block.rstrip("\n").split("\n")


def test_stacked_cards_are_read_in_the_manuals_order_whatever_the_names() -> None:
    kw = _block(_deck("*ELEMENT_SHELL_DOF_OFFSET_THICKNESS\n" + _QUAD + _THIC + _OFFSET
                      + _DOF), "*ELEMENT_SHELL_DOF_OFFSET_THICKNESS")
    assert kw.thickness.column("thic2").tolist() == [1.1]
    assert kw.thickness.column("beta").tolist() == [30.0]
    assert kw.offset.column("offset").tolist() == [0.75]
    assert [kw.scalar_nodes.column(f"ns{i}")[0] for i in range(1, 5)] == [101, 102, 103, 104]
    assert kw.thickness_midside is None


def test_mcid_puts_a_coordinate_id_where_beta_would_be() -> None:
    kw = _block(_deck("*ELEMENT_SHELL_MCID\n" + _QUAD
                      + "             1.0             1.0             1.0             1.0"
                        "               9\n"), "*ELEMENT_SHELL_MCID")
    assert kw.is_mcid and kw.is_thickness
    assert kw.thickness.column("mcid").tolist() == [9]


def test_an_eight_node_shell_reads_its_second_thickness_card() -> None:
    # Only the element with mid-side nodes has card 3; before, the fixed two
    # cards an element took the second element for a thickness card.
    kw = _block(_deck("*ELEMENT_SHELL_THICKNESS\n" + _QUAD8 + _THIC + _MID
                      + "       2       7       2       5       6       3\n" + _THIC),
                "*ELEMENT_SHELL_THICKNESS")
    assert kw.ids.tolist() == [1, 2]
    assert kw.thickness_midside.column("thic6").tolist() == [2.6, 0.0]
    assert kw.row_nodes(1) == [2, 5, 6, 3]


def test_a_blank_second_thickness_card_is_a_card_and_not_the_end_of_the_list() -> None:
    text = ("*KEYWORD\n*ELEMENT_SHELL_THICKNESS_OFFSET\n" + _QUAD8 + _THIC + "\n" + _OFFSET
            + "       2       7       2       5       6       3\n" + _THIC + _OFFSET
            + "*END\n")
    kw = _block(DynaParser.read_string(text), "*ELEMENT_SHELL_THICKNESS_OFFSET")
    assert kw.offset.column("offset").tolist() == [0.75, 0.75]
    assert kw.thickness_midside.column("thic5").tolist() == [0.0, 0.0]
    assert find_stray_empty_lines(text) == []
    # ... where a blank anywhere else still is.
    assert find_stray_empty_lines(text.replace(_OFFSET + "       2", _OFFSET + "\n       2"))


def test_an_eight_node_shell_appended_without_its_card_gets_a_zero_one() -> None:
    kw = _block(_deck("*ELEMENT_SHELL_THICKNESS\n" + _QUAD + _THIC), "*ELEMENT_SHELL_THICKNESS")
    kw.table = kw.table.appended({"eid": [2], "pid": [7], "n1": [1], "n2": [2], "n3": [3],
                                  "n4": [4], "n5": [11], "n6": [12], "n7": [13], "n8": [14]})
    kw.thickness = kw.thickness.appended({"thic1": [2.0]})
    assert kw.write()[-1].split() == ["0.0"] * 4


def test_a_block_missing_a_card_is_refused() -> None:
    with pytest.raises(ValueError, match="cards per element"):
        _deck("*ELEMENT_SHELL_OFFSET_DOF\n" + _QUAD + _OFFSET + _DOF + _QUAD.replace(" 1 ", " 2 ")
              + _OFFSET)


# -- ids ---------------------------------------------------------------------------------
def test_the_scalar_nodes_and_the_mcid_are_references() -> None:
    deck = _deck(_nodes(1, 2, 3, 4, 101, 102),
                 "*ELEMENT_SHELL_MCID_DOF\n" + _QUAD
                 + "             1.0             1.0             1.0             1.0"
                   "               9\n" + _DOF)
    dangling = {(d.kind, d.missing_id) for d in deck.validate().dangling}
    assert {(ids.NODE, 103), (ids.NODE, 104), (ids.COORDINATE, 9)} <= dangling
    assert (ids.NODE, 101) not in dangling
    ids.remap_ids(deck.keywords, ids.offset(1000))
    kw = _block(deck, "*ELEMENT_SHELL_MCID_DOF")
    assert kw.scalar_nodes.column("ns1").tolist() == [1101]
    assert kw.thickness.column("mcid").tolist() == [1009]


# -- keeping the cards in step -------------------------------------------------------------
def _plate(block: str):
    return _deck(_nodes(1, 2, 3, 4, 5, 6),
                 "*PART\nplate\n" + f"{7:>10}{1:>10}{5:>10}\n",
                 "*SECTION_SHELL\n" + f"{1:>10}\n" + f"{2.0:>10}\n",
                 f"*MAT_ELASTIC\n{5:>10}{1.0:>10}{1000.0:>10}{0.3:>10}\n", block)


_TWO = ("*ELEMENT_SHELL_THICKNESS_OFFSET\n" + _QUAD + _THIC + _OFFSET
        + "       2       7       2       5       6       3\n"
        + "             3.0             3.0             3.0             3.0\n"
        + "            -0.5\n")


def test_a_reduction_keeps_each_kept_elements_cards() -> None:
    sub = _plate(_TWO).reduce(shells=[2])
    kw = _block(sub, "*ELEMENT_SHELL_THICKNESS_OFFSET")
    assert kw.ids.tolist() == [2]
    assert kw.offset.column("offset").tolist() == [-0.5]
    assert kw.thickness.column("thic1").tolist() == [3.0]
    kw.write()


def test_a_mirrored_copy_takes_its_cards_along() -> None:
    deck = _plate(_TWO)
    deck.mirror("x", plane=-1.0, keep_original=True, id_offset=100)
    kw = _block(deck, "*ELEMENT_SHELL_THICKNESS_OFFSET")
    assert kw.ids.tolist() == [1, 2, 101, 102]
    assert kw.offset.column("offset").tolist() == [0.75, -0.5, 0.75, -0.5]
    assert kw.thickness.column("thic2").tolist() == [1.1, 3.0, 1.3, 3.0]   # flipped
    kw.write()


def test_a_shell_added_to_an_option_block_gets_blank_cards() -> None:
    deck = _plate("*ELEMENT_SHELL_THICKNESS\n" + _QUAD8 + _THIC + _MID)
    deck.add_element_shell(3, 7, [1, 2, 5, 6], thickness=1.5)
    kw = _block(deck, "*ELEMENT_SHELL_THICKNESS")
    assert len(kw.thickness_midside) == 2
    assert kw.write()[-1].split() == ["1.5"] * 4 + ["0.0"]


def test_compare_sees_a_changed_offset() -> None:
    from HBMToolbox.DynaParser.compare import compare

    changed = _TWO.replace("            -0.5", "            -0.6")
    diff = compare(_plate(_TWO), _plate(changed))
    assert not diff.equal


def test_a_unit_conversion_scales_the_offset_and_every_thickness() -> None:
    from HBMToolbox.Tools.units import convert_deck

    deck = _deck("*ELEMENT_SHELL_BETA_OFFSET\n" + _QUAD8 + _THIC + _MID + _OFFSET)
    report = convert_deck(deck, "t-mm-s", "kg-m-s")
    assert not [s for s in report.skipped if "ELEMENT" in s.what]
    kw = _block(deck, "*ELEMENT_SHELL_BETA_OFFSET")
    assert kw.offset.column("offset").tolist() == pytest.approx([7.5e-4])
    assert kw.thickness_midside.column("thic8").tolist() == pytest.approx([2.8e-3])
    assert kw.thickness.column("beta").tolist() == [30.0]


def test_the_thickness_tools_read_a_beta_card_with_the_section_behind_zeros() -> None:
    from HBMToolbox.Tools import ShellThickness

    deck = _plate("*ELEMENT_SHELL_BETA\n" + _QUAD
                  + "             0.0             0.0             0.0             0.0"
                    "            30.0\n")
    assert np.allclose(ShellThickness(deck).of_nodes([1, 3]), 2.0)
