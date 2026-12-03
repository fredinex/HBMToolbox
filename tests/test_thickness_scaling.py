"""HBMToolbox.Tools.scale_shell_thickness -- per-part shell thickness in a whole deck."""

from __future__ import annotations

import numpy as np
from HBMToolbox import DynaParser
from HBMToolbox.Tools import ChangeCheck, ShellThickness, scale_shell_thickness

_NODES = ("*NODE\n"
          "       1             0.0             0.0             0.0\n"
          "       2             1.0             0.0             0.0\n"
          "       3             1.0             1.0             0.0\n"
          "       4             0.0             1.0             0.0\n"
          "       5             2.0             0.0             0.0\n"
          "       6             2.0             1.0             0.0\n")
# Parts 5 and 6 share section 2 and one plain block.
_SHARED = ("*SECTION_SHELL\n         2         2\n       1.5       1.5       1.5       1.5\n"
           "*MAT_ELASTIC\n         1   7.85e-9  210000.0       0.3\n"
           "*PART\nleft\n         5         2         1\n"
           "*PART\nright\n         6         2         1\n"
           "*ELEMENT_SHELL\n"
           "       1       5       1       2       3       4\n"
           "       2       6       2       5       6       3\n")


def _deck(*blocks: str):
    return DynaParser.read_string("*KEYWORD\n" + _NODES + "".join(blocks) + "*END\n")


def _thick(deck, eid: int) -> list[float]:
    for kw in deck.filter("*ELEMENT_SHELL_THICKNESS"):
        rows = np.flatnonzero(np.asarray(kw.table.column("eid")) == eid)
        if len(rows):
            return [float(kw.thickness.column(f"thic{j}")[rows[0]]) for j in range(1, 5)]
    return []


def test_a_shared_block_and_section_are_split_not_changed():
    before, deck = _deck(_SHARED), _deck(_SHARED)
    report = scale_shell_thickness(deck, {5: 2.0})
    assert report.ok and report.converted == [5] and report.split == 1
    assert _thick(deck, 1) == [3.0] * 4
    assert _thick(deck, 2) == []                          # part 6: still plain
    assert deck.shell_section(2).t1 == 1.5                # the section: untouched
    check = ChangeCheck(before, DynaParser.read_string(deck.write_string())).run()
    assert list(check.parts) == [5]


def test_the_whole_block_is_converted_in_place_when_it_is_all_asked_for():
    deck = _deck(_SHARED)
    report = scale_shell_thickness(deck, {5: 2.0, 6: 0.5})
    assert report.converted == [5, 6] and report.split == 0
    assert (_thick(deck, 1), _thick(deck, 2)) == ([3.0] * 4, [0.75] * 4)
    assert len(deck.filter("*ELEMENT_SHELL_THICKNESS")) == 1


def test_nodal_thickness_is_scaled_and_a_zero_takes_the_section():
    deck = _deck("*SECTION_SHELL\n         2         2\n       1.5\n"
                 "*PART\nleft\n         5         2         1\n"
                 "*PART\nright\n         6         2         1\n"
                 "*ELEMENT_SHELL_THICKNESS\n"
                 "       1       5       1       2       3       4\n"
                 "             1.0             0.0             1.0             1.0\n"
                 "       2       6       2       5       6       3\n"
                 "             0.0             0.0             0.0             0.0\n")
    report = scale_shell_thickness(deck, {5: 2.0})
    assert report.scaled == [5] and report.converted == []
    assert _thick(deck, 1) == [2.0, 3.0, 2.0, 2.0]        # the zero was the section's 1.5
    assert _thick(deck, 2) == [0.0] * 4                   # part 6's zeros stay zeros


def test_composite_plies_are_scaled_for_the_asked_for_part_only():
    deck = _deck("*PART\ncomp\n         7         2         1\n"
                 "*PART\nother\n         8         2         1\n"
                 "*SECTION_SHELL\n         2         2\n       1.0\n"
                 "*ELEMENT_SHELL_COMPOSITE\n"
                 "       1       7       1       2       3       4\n"
                 "         5       0.1      45.0                   6       0.2     -45.0\n"
                 "       2       8       2       5       6       3\n"
                 "         5       0.3      90.0\n")
    report = scale_shell_thickness(deck, {7: 3.0})
    assert report.scaled == [7]
    kw = deck.filter("*ELEMENT_SHELL_COMPOSITE")[0]
    assert np.allclose(kw.ply_sum(), [0.9, 0.3])


def test_parts_that_cannot_be_scaled_are_named():
    deck = _deck("*SECTION_SHELL\n         3         2\n       0.0\n"
                 "*PART\nno thickness\n         9         3         1\n"
                 "*ELEMENT_SHELL\n       1       9       1       2       3       4\n")
    report = scale_shell_thickness(deck, {9: 2.0, 42: 2.0})
    assert not report.ok
    assert report.failed == {
        9: "plain *ELEMENT_SHELL and no usable *SECTION_SHELL thickness to convert from",
        42: "no shell elements"}
    assert "part 42 NOT scaled: no shell elements" in report.summary()
    assert deck.filter("*ELEMENT_SHELL_THICKNESS") == []


def test_node_thickness_overrides_are_noted_and_win():
    deck = _deck(_SHARED, "*NODE_THICKNESS\n       1       9.0\n")
    report = scale_shell_thickness(deck, {5: 2.0})
    assert report.ok and any("*NODE_THICKNESS" in n for n in report.notes)
    assert ShellThickness(deck).of_node(1) == 9.0
    assert np.isclose(ShellThickness(deck).of_node(2), (3.0 + 1.5) / 2)


def test_the_split_block_stays_in_its_include_file(tmp_path):
    (tmp_path / "mesh.k").write_text("*KEYWORD\n" + _NODES + _SHARED + "*END\n")
    (tmp_path / "main.k").write_text("*KEYWORD\n*INCLUDE\nmesh.k\n*END\n")
    deck = DynaParser.read(tmp_path / "main.k")
    scale_shell_thickness(deck, {6: 1.2})
    deck.write_structured(tmp_path / "out")
    assert "*ELEMENT_SHELL_THICKNESS" in (tmp_path / "out" / "mesh.k").read_text()
    assert "*ELEMENT_SHELL" not in (tmp_path / "out" / "main.k").read_text()
    back = DynaParser.read(tmp_path / "out" / "main.k")
    assert np.allclose(_thick(back, 2), [1.8] * 4)
