"""*ELEMENT_SHELL_COMPOSITE (+ _LONG) and *ELEMENT_TSHELL_COMPOSITE: per-element ply stacks."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.keywords.element import ElementShellKeyword, ElementTshellKeyword
from HBMToolbox.DynaParser.model import ids
from HBMToolbox.Tools import MassProperties, ShellThickness

# Element 1: three plies (two cards, the second half-empty); element 2: a missing
# ply (MID -1, zero thickness) and one real one.
_SHELL = (
    "*ELEMENT_SHELL_COMPOSITE\n"
    "       1       7       1       2       3       4\n"
    "         5       0.1      45.0                   6       0.2     -45.0\n"
    "         5      0.15       0.0\n"
    "       2       7       2       5       6       3\n"
    "        -1       0.0       0.0                   5       0.3      90.0\n")
_LONG = (
    "*ELEMENT_SHELL_COMPOSITE_LONG\n"
    "      20       7       1       2       3       4\n"
    "         5       0.1      45.0                 101\n"
    "         6       0.1     -45.0                 102\n")
_TSHELL = (
    "*ELEMENT_TSHELL_COMPOSITE\n"
    "      10       8       1       2       3       4       5       6       7       8\n"
    "         5       1.0       0.0                   6       2.0      30.0\n")


def _deck(*blocks: str):
    return DynaParser.read_string("*KEYWORD\n" + "".join(blocks) + "*END\n")


def _block(deck, name: str):
    return next(kw for kw in deck.keywords if kw.name == name)


# -- reading and writing -------------------------------------------------------
@pytest.mark.parametrize("block", [_SHELL, _LONG, _TSHELL])
def test_a_composite_block_round_trips_card_for_card(block) -> None:
    kw = _block(_deck(block), block.split("\n")[0])
    assert kw.write() == block.rstrip("\n").split("\n")


def test_each_element_reads_its_own_stack() -> None:
    kw = _block(_deck(_SHELL), "*ELEMENT_SHELL_COMPOSITE")
    assert isinstance(kw, ElementShellKeyword) and kw.kind == "shell"
    assert kw.ids.tolist() == [1, 2]
    assert kw.ply_offsets.tolist() == [0, 3, 5]
    assert [p["mid"] for p in kw.plies_of(0)] == [5, 6, 5]
    assert kw.plies_of(1)[0] == {"mid": -1, "thick": 0.0, "b": 0.0}
    assert kw.ply_sum().tolist() == pytest.approx([0.45, 0.3])
    assert kw.row_nodes(1) == [2, 5, 6, 3]              # connectivity as usual


def test_the_long_form_carries_a_ply_id_and_one_ply_a_card() -> None:
    kw = _block(_deck(_LONG), "*ELEMENT_SHELL_COMPOSITE_LONG")
    assert kw.is_long
    assert [(p["mid"], p["plyid"]) for p in kw.plies_of(0)] == [(5, 101), (6, 102)]


def test_the_thick_shell_form_is_the_thick_shell_family() -> None:
    kw = _block(_deck(_TSHELL), "*ELEMENT_TSHELL_COMPOSITE")
    assert isinstance(kw, ElementTshellKeyword) and kw.kind == "tshell"
    assert kw.row_nodes(0) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert [p["b"] for p in kw.plies_of(0)] == [0.0, 30.0]


def test_free_format_ply_cards_are_told_apart_by_their_fourth_field() -> None:
    deck = _deck("*ELEMENT_SHELL_COMPOSITE\n1,7,1,2,3,4\n5,0.1,45.0,,6,0.2,-45.0\n"
                 "2,7,2,5,6,3\n5,0.3,0.0,0\n")
    kw = _block(deck, "*ELEMENT_SHELL_COMPOSITE")
    assert kw.ids.tolist() == [1, 2]
    assert kw.ply_offsets.tolist() == [0, 2, 3]


def test_a_ply_card_before_any_element_is_refused() -> None:
    with pytest.raises(ValueError, match="before the first element"):
        ElementShellKeyword.from_block(
            "*ELEMENT_SHELL_COMPOSITE", "*ELEMENT_SHELL_COMPOSITE",
            ["         5       0.1      45.0"])


def test_a_file_read_takes_the_same_path(tmp_path) -> None:
    path = tmp_path / "composite.k"
    path.write_text("*KEYWORD\n" + _SHELL + _TSHELL + "*END\n")
    deck = DynaParser.read(str(path))
    assert _block(deck, "*ELEMENT_SHELL_COMPOSITE").ply_offsets.tolist() == [0, 3, 5]
    assert _block(deck, "*ELEMENT_TSHELL_COMPOSITE").ply_offsets.tolist() == [0, 2]


def test_stacks_out_of_step_with_the_elements_are_refused_on_write() -> None:
    kw = _block(_deck(_SHELL), "*ELEMENT_SHELL_COMPOSITE")
    kw.ply_offsets = kw.ply_offsets[:-1]
    with pytest.raises(ValueError, match="out of step"):
        kw.write()


# -- the ply materials are references ----------------------------------------------
def _materials(*mids) -> str:
    return "".join(f"*MAT_ELASTIC\n{m:>10}{1.0:>10}{1000.0:>10}{0.3:>10}\n" for m in mids)


def test_a_ply_material_the_deck_lacks_is_dangling_and_minus_one_is_not() -> None:
    deck = _deck(_materials(5), _SHELL)
    assert [(d.kind, d.missing_id) for d in deck.validate().dangling
            if d.kind == ids.MATERIAL] == [(ids.MATERIAL, 6)]


def test_a_renumber_moves_the_ply_materials_and_keeps_the_placeholder() -> None:
    deck = _deck(_SHELL)
    ids.remap_ids(deck.keywords, ids.offset(1000))
    kw = _block(deck, "*ELEMENT_SHELL_COMPOSITE")
    assert kw.plies.column("mid").tolist() == [1005, 1006, 1005, -1, 1005]


def test_a_reduction_keeps_each_kept_elements_stack() -> None:
    deck = _deck("*NODE\n" + "".join(f"{n:>8}{float(n):>16}{0.0:>16}{0.0:>16}\n"
                                     for n in range(1, 7)),
                 "*PART\nlaminate\n" + f"{7:>10}{1:>10}{5:>10}\n",
                 "*SECTION_SHELL\n" + f"{1:>10}\n" + f"{1.0:>10}\n",
                 _materials(5, 6), _SHELL)
    sub = deck.reduce(shells=[2])
    kw = _block(sub, "*ELEMENT_SHELL_COMPOSITE")
    assert kw.ids.tolist() == [2]
    assert kw.ply_offsets.tolist() == [0, 2]
    assert kw.plies.column("mid").tolist() == [-1, 5]
    assert set(sub.graph.materials) == {5}          # 6 was only in element 1's stack


# -- thickness and mass follow the plies -----------------------------------------------
def _plate(stack: str, ro6: float = 2.0):
    """One unit-square composite shell whose part's section says 9.0 thick."""
    return _deck("*NODE\n" + "".join(f"{n:>8}{x:>16}{y:>16}{0.0:>16}\n" for n, x, y in
                                     ((1, 0.0, 0.0), (2, 1.0, 0.0), (3, 1.0, 1.0),
                                      (4, 0.0, 1.0))),
                 "*PART\nlaminate\n" + f"{7:>10}{1:>10}{5:>10}\n",
                 "*SECTION_SHELL\n" + f"{1:>10}\n" + "".join(f"{9.0:>10}" for _ in range(4))
                 + "\n",
                 f"*MAT_ELASTIC\n{5:>10}{1.0:>10}{1000.0:>10}{0.3:>10}\n"
                 f"*MAT_ELASTIC\n{6:>10}{ro6:>10}{1000.0:>10}{0.3:>10}\n",
                 "*ELEMENT_SHELL_COMPOSITE\n       1       7       1       2       3       4\n"
                 + stack)


def test_the_shell_thickness_is_the_sum_of_its_plies() -> None:
    deck = _plate("         5       0.1       0.0                   6       0.3       0.0\n")
    assert ShellThickness(deck).of_nodes([1, 3]).tolist() == pytest.approx([0.4, 0.4])


def test_the_mass_takes_each_plys_own_density() -> None:
    deck = _plate("         5       0.1       0.0                   6       0.3       0.0\n"
                  "        -1       0.0       0.0\n")
    report = MassProperties(deck).run()
    assert report.complete
    assert np.isclose(report.total.mass, 1.0 * 0.1 + 2.0 * 0.3)   # not rho(5) x 9.0


def test_a_mirrored_copy_takes_its_stack_along() -> None:
    deck = _plate("         5       0.1       0.0                   6       0.3       0.0\n")
    deck.mirror("x", plane=-1.0, keep_original=True, id_offset=100)
    kw = _block(deck, "*ELEMENT_SHELL_COMPOSITE")
    assert kw.ids.tolist() == [1, 101]
    assert kw.ply_offsets.tolist() == [0, 2, 4]
    assert kw.plies.column("mid").tolist() == [5, 6, 5, 6]
    kw.write()                                          # still in step


def test_a_unit_conversion_scales_the_ply_thicknesses_not_the_angles() -> None:
    from HBMToolbox.Tools.units import convert_deck

    deck = _deck(_SHELL)
    report = convert_deck(deck, "t-mm-s", "kg-m-s")
    assert not [s for s in report.skipped if "ELEMENT" in s.what]
    kw = _block(deck, "*ELEMENT_SHELL_COMPOSITE")
    assert kw.plies.column("thick").tolist() == pytest.approx([1e-4, 2e-4, 1.5e-4, 0.0, 3e-4])
    assert kw.plies.column("b").tolist() == [45.0, -45.0, 0.0, 0.0, 90.0]
    assert kw.plies.column("mid").tolist() == [5, 6, 5, -1, 5]
