"""HBMToolbox.Tools.ShellThickness -- section / element / nodal thickness resolution."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.DynaParser import read_string
from HBMToolbox.Tools import ShellThickness

_NODES = ("*NODE\n"
          "       1             0.0             0.0             0.0\n"
          "       2             1.0             0.0             0.0\n"
          "       3             1.0             1.0             0.0\n"
          "       4             0.0             1.0             0.0\n"
          "     100             2.0             0.0             0.0\n"
          "     101             2.0             1.0             0.0\n")


def test_section_thickness_per_node() -> None:
    deck = read_string(
        "*KEYWORD\n" + _NODES +
        "*ELEMENT_SHELL\n       1       5       1       2       3       4\n"
        "*SECTION_SHELL\n         2         2       0.0         3\n"
        "       1.5       1.5       1.5       1.5\n"
        "*PART\np\n         5         2\n*END\n")
    st = ShellThickness(deck)
    for n in (1, 2, 3, 4):
        assert np.isclose(st.of_node(n), 1.5)


def test_element_thickness_overrides_section_and_shared_nodes_average() -> None:
    deck = read_string(
        "*KEYWORD\n" + _NODES +
        "*ELEMENT_SHELL\n       1       5       1       2       3       4\n"
        "*ELEMENT_SHELL_THICKNESS\n       2       5       2     100     101       3\n"
        "             3.0             3.0             3.0             3.0             0.0\n"
        "*SECTION_SHELL\n         2         2       0.0         3\n"
        "       1.5       1.5       1.5       1.5\n"
        "*PART\np\n         5         2\n*END\n")
    st = ShellThickness(deck)
    assert np.isclose(st.of_node(1), 1.5)               # only element 1 (section)
    assert np.isclose(st.of_node(2), 2.25)              # mean of 1.5 and 3.0
    assert np.isclose(st.of_node(101), 3.0)             # only element 2 (thickness card)


def test_node_thickness_override_plain_and_generate() -> None:
    # *NODE_THICKNESS_GENERATE ignores THK: the nodes between ID1 and ID2 get a
    # linear distribution between the thicknesses the two ends have of their own.
    deck = read_string(
        "*KEYWORD\n" + _NODES +
        "*ELEMENT_SHELL\n       1       5       1       2       3       4\n"
        "*SECTION_SHELL\n         2         2       0.0         3\n"
        "       1.5       1.5       1.5       1.5\n"
        "*PART\np\n         5         2\n"
        "*NODE_THICKNESS_GENERATE\n         1       7.0         4         1\n"
        "*NODE_THICKNESS\n         1       2.0\n         4       5.0\n*END\n")
    st = ShellThickness(deck)
    assert [st.of_node(n) for n in (1, 2, 3, 4)] == pytest.approx([2.0, 3.0, 4.0, 5.0])
    assert st.notes == []


def test_a_generate_row_without_ends_is_not_applied_and_said_so() -> None:
    deck = read_string(
        "*KEYWORD\n" + _NODES +
        "*ELEMENT_SHELL\n       1       5       1       2       3       4\n"
        "*SECTION_SHELL\n         2         2       0.0         3\n"
        "       1.5       1.5       1.5       1.5\n"
        "*PART\np\n         5         2\n"
        "*NODE_THICKNESS_GENERATE\n         2       7.0         4         1\n*END\n")
    st = ShellThickness(deck)
    assert st.of_node(3) == pytest.approx(1.5)
    assert "an end has no thickness of its own" in st.notes[0]


def test_set_generate_pairs_the_two_sets_member_by_member() -> None:
    # The manual's own example: sets 100 = (1, 15, 39) at 2.0 and 200 = (7, 21, 45)
    # at 5.0, generate with INC 2 -> node 3 gets 3.0, node 5 gets 4.0, and so on.
    nodes = "".join(f"{n:8d}{float(n):16.1f}{0.0:16.1f}{0.0:16.1f}\n"
                    for n in (1, 3, 5, 7, 15, 17, 19, 21, 39, 41, 43, 45))
    deck = read_string(
        "*KEYWORD\n*NODE\n" + nodes +
        "*SET_NODE_LIST\n       100\n         1        15        39\n"
        "*SET_NODE_LIST\n       200\n         7        21        45\n"
        "*NODE_THICKNESS_SET\n       100       2.0\n"
        "*NODE_THICKNESS_SET\n       200       5.0\n"
        "*NODE_THICKNESS_SET_GENERATE\n       100                 200         2\n*END\n")
    st = ShellThickness(deck)
    assert st.node_thickness == pytest.approx({1: 2.0, 3: 3.0, 5: 4.0, 7: 5.0,
                                               15: 2.0, 17: 3.0, 19: 4.0, 21: 5.0,
                                               39: 2.0, 41: 3.0, 43: 4.0, 45: 5.0})


def test_thkscl_scales_element_thicknesses_too() -> None:
    # *SECTION_SHELL Card 4d: "Shell thicknesses for all elements of this section
    # including those with thickness specified using *ELEMENT_SHELL_THICKNESS are
    # scaled by THKSCL." A zero slot takes the (scaled) section thickness.
    deck = read_string(
        "*KEYWORD\n" + _NODES +
        "*ELEMENT_SHELL_THICKNESS\n       2       5       2     100     101       3\n"
        "             3.0             3.0             3.0             0.0             0.0\n"
        "*SECTION_SHELL_MISC\n         2         2       0.0         3\n"
        "       1.5       1.5       1.5       1.5\n"
        "       2.0\n"
        "*PART\np\n         5         2\n*END\n")
    eids, thickness = ShellThickness(deck).of_elements()
    assert thickness.tolist() == pytest.approx([(6.0 * 3 + 3.0) / 4])


def test_thkscl_scales_section_thickness() -> None:
    deck = read_string(
        "*KEYWORD\n" + _NODES +
        "*ELEMENT_SHELL\n       1       5       1       2       3       4\n"
        "*SECTION_SHELL_MISC\n         2         2       0.0         3\n"
        "       2.0       2.0       2.0       2.0\n"
        "       0.5\n"                                    # THKSCL = 0.5
        "*PART\np\n         5         2\n*END\n")
    st = ShellThickness(deck)
    assert np.isclose(st.of_node(1), 1.0)               # 2.0 * 0.5


def test_an_unresolved_node_is_not_a_zero_thick_one() -> None:
    # Both come back as 0.0 -- the mask is the only thing that tells them apart,
    # and a caller that divides on the thickness (the penetration half-gap) has to
    # ask, or it reads "nothing known" as "flush".
    deck = read_string(
        "*KEYWORD\n" + _NODES +
        "*ELEMENT_SHELL\n       1       5       1       2       3       4\n"
        "*SECTION_SHELL\n         2         2       0.0         3\n"
        "       1.5       1.5       1.5       1.5\n"
        "*PART\np\n         5         2\n"
        "*NODE_THICKNESS\n         1       0.0\n*END\n")
    st = ShellThickness(deck)
    thickness, resolved = st.of_nodes_resolved([1, 2, 100])
    assert np.allclose(thickness, [0.0, 1.5, 0.0])
    assert resolved.tolist() == [True, True, False]     # node 1 states its zero
    assert np.allclose(st.of_nodes([1, 2, 100]), thickness)


def test_a_part_whose_section_carries_no_thickness_leaves_its_nodes_unresolved() -> None:
    # A shell whose *SECTION_SHELL* has T1..T4 = 0 contributes nothing, so its
    # nodes never enter the index -- the same "no answer", reached the other way.
    deck = read_string(
        "*KEYWORD\n" + _NODES +
        "*ELEMENT_SHELL\n       1       5       1       2       3       4\n"
        "*SECTION_SHELL\n         2         2       0.0         3\n"
        "       0.0       0.0       0.0       0.0\n"
        "*PART\np\n         5         2\n*END\n")
    st = ShellThickness(deck)
    assert not ShellThickness(deck).of_nodes_resolved([1, 2, 3, 4])[1].any()
    assert np.allclose(st.of_nodes([1, 2, 3, 4]), 0.0)


def test_each_element_keeps_its_own_thickness() -> None:
    # The node means blur the step between the two elements (2.25 at the shared
    # nodes); per element each keeps its own, and a node override counts in.
    deck = read_string(
        "*KEYWORD\n" + _NODES +
        "*ELEMENT_SHELL\n       1       5       1       2       3       4\n"
        "*ELEMENT_SHELL_THICKNESS\n       2       5       2     100     101       3\n"
        "             3.0             3.0             3.0             3.0             0.0\n"
        "*SECTION_SHELL\n         2         2       0.0         3\n"
        "       1.5       1.5       1.5       1.5\n"
        "*PART\np\n         5         2\n"
        "*NODE_THICKNESS\n       100       5.0\n*END\n")
    eids, thickness = ShellThickness(deck).of_elements()
    assert dict(zip(eids.tolist(), thickness.tolist(), strict=True)) == {
        1: 1.5, 2: (3.0 * 3 + 5.0) / 4}


def test_a_triangle_has_three_thicknesses() -> None:
    # N4 = N3: THIC4 is not a thickness, and 0 there must not pull in the section's.
    deck = read_string(
        "*KEYWORD\n" + _NODES +
        "*ELEMENT_SHELL_THICKNESS\n       2       5       2     100     101     101\n"
        "             3.0             3.0             3.0             0.0             0.0\n"
        "*SECTION_SHELL\n         2         2       0.0         3\n"
        "       1.5       1.5       1.5       1.5\n"
        "*PART\np\n         5         2\n*END\n")
    st = ShellThickness(deck)
    assert st.of_elements()[1].tolist() == pytest.approx([3.0])
    assert st.of_node(101) == pytest.approx(3.0)


def _parameter_thickness_deck(drop: str = ""):
    lines = ("Rt        1.5", "Rscl      2.0", "Rthk      3.0", "Rnthk     -2.0")
    defs = "".join(f"{line}\n" for line in lines
                   if line[1:].split()[0] != drop)
    return read_string(
        "*KEYWORD\n*PARAMETER\n" + defs + _NODES +
        "*ELEMENT_SHELL_THICKNESS\n       1       1       1       2       3       4\n"
        + f"{'&thk':>16}" * 4 + "\n"
        "*ELEMENT_SHELL\n       2       2       2     100     101       3\n"
        "*SECTION_SHELL_MISC\n         1         2       0.0         3\n"
        + f"{'&t':>10}" * 4 + f"\n{'&scl':>10}\n"
        "*PART\np\n         1         1\n*PART\nq\n         2         1\n"
        "*NODE_THICKNESS\n" + f"{4:>10}{'-&nthk':>10}\n*END\n")


def test_parameters_in_section_element_and_node_thickness() -> None:
    from HBMToolbox.DynaParser.core.field import ParameterRef
    deck = _parameter_thickness_deck()
    section = next(k for k in deck.keywords if k.name.startswith("*SECTION_SHELL"))
    assert isinstance(section.get("t1"), ParameterRef)
    shell = next(k for k in deck.keywords if getattr(k, "thickness", None) is not None)
    assert shell.thickness.column("thic1").dtype == object
    st = ShellThickness(deck)
    eids, thickness = st.of_elements()
    # element 1: THIC 3.0 x THKSCL 2 = 6, node 4 overridden by -&nthk = 2; element 2: 1.5 x 2
    assert dict(zip(eids.tolist(), thickness.tolist(), strict=True)) == pytest.approx(
        {1: (6.0 * 3 + 2.0) / 4, 2: 3.0})
    assert not st.notes


@pytest.mark.parametrize("drop", ["t", "scl", "thk"])
def test_an_undefined_parameter_leaves_its_thickness_unresolved_and_said(drop) -> None:
    st = ShellThickness(_parameter_thickness_deck(drop))
    assert len([n for n in st.notes if f"&{drop} " in n]) == 1
    eids, thickness = st.of_elements()
    by_eid = dict(zip(eids.tolist(), thickness.tolist(), strict=True))
    if drop == "thk":       # element 1 has no thickness of its own, only node 4's override
        assert by_eid[1] == pytest.approx(2.0) and by_eid[2] == pytest.approx(3.0)
    else:
        assert np.isnan(by_eid[2])


def test_each_element_says_where_its_thickness_comes_from() -> None:
    from HBMToolbox.Tools.thickness import SOURCES
    deck = read_string(
        "*KEYWORD\n" + _NODES +
        "       5             3.0             0.0             0.0\n"
        "       6             3.0             1.0             0.0\n"
        "*ELEMENT_SHELL\n       1       5       1       2       3       4\n"
        "*ELEMENT_SHELL_THICKNESS\n       2       5       2     100     101       3\n"
        "             3.0             3.0             3.0             3.0             0.0\n"
        "       3       5     100       5       6     101\n"
        "             0.0             0.0             0.0             0.0             0.0\n"
        "*ELEMENT_SHELL\n       4       7     100       5       6     101\n"
        "*SECTION_SHELL\n         2         2       0.0         3\n"
        "       1.5       1.5       1.5       1.5\n"
        "*SECTION_SHELL\n         3         2       0.0         3\n"
        "       0.0       0.0       0.0       0.0\n"
        "*PART\np\n         5         2\n"
        "*PART\nq\n         7         3\n"
        "*NODE_THICKNESS\n         4       5.0\n*END\n")
    st = ShellThickness(deck)
    eids, codes = st.element_sources()
    eids2, thk = st.of_elements()
    assert list(eids) == list(eids2)
    by = {int(e): SOURCES[c] for e, c in zip(eids, codes, strict=True)}
    assert by == {1: "node",          # the section's, but node 4 is set
                  2: "element", 3: "section",          # an all-zero row: the section
                  4: "none"}                           # a section of zero
    t = dict(zip(eids.tolist(), thk.tolist(), strict=True))
    assert t[2] == pytest.approx(3.0) and t[3] == pytest.approx(1.5) and np.isnan(t[4])
