"""The PRIMER assembly tree as a kinematic structure (Tools.positioning.tree).

Topology (parents, children, roots, order, depth), the hinge records, and the
node ownership -- including the two awkward cases the positioner must not guess
about: a node two assemblies claim, and a node no assembly claims.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools.positioning import AssemblyTree, owned_coordinates

# A strip of four quads along X. Parts 1/2/3 are a chain that shares its
# interface nodes (3,4 between parts 1 and 2; 5,6 between parts 2 and 3); part 9
# is off on its own and belongs to no assembly.
_NODES = {1: (0.0, 0.0, 0.0), 2: (0.0, 1.0, 0.0), 3: (1.0, 0.0, 0.0), 4: (1.0, 1.0, 0.0),
          5: (2.0, 0.0, 0.0), 6: (2.0, 1.0, 0.0), 7: (3.0, 0.0, 0.0), 8: (3.0, 1.0, 0.0),
          9: (0.0, 3.0, 0.0), 10: (1.0, 3.0, 0.0), 11: (1.0, 4.0, 0.0), 12: (0.0, 4.0, 0.0)}
_SHELLS = {1: (1, (1, 3, 4, 2)), 2: (2, (3, 5, 6, 4)),
           3: (3, (5, 7, 8, 6)), 4: (9, (9, 10, 11, 12))}


def _mesh() -> str:
    """The *NODE / *ELEMENT_SHELL / *PART part of the deck."""
    nodes = "\n".join(f"{nid:8d}{x:16.6f}{y:16.6f}{z:16.6f}"
                      for nid, (x, y, z) in _NODES.items())
    shells = "\n".join(f"{eid:8d}{pid:8d}" + "".join(f"{n:8d}" for n in conn)
                       for eid, (pid, conn) in _SHELLS.items())
    parts = "".join(f"*PART\npart {pid}\n{pid:10d}{1:10d}{1:10d}\n" for pid in (1, 2, 3, 9))
    return (f"*KEYWORD\n*NODE\n{nodes}\n*ELEMENT_SHELL\n{shells}\n{parts}"
            f"*SECTION_SHELL\n{1:10d}{2:10d}\n{1.0:10.3f}\n"
            f"*MAT_ELASTIC\n{1:10d}{7.85e-9:10.3e}{210000.0:10.1f}{0.3:10.3f}\n")


def _tree(assemblies: str, *, mesh: str | None = None, dummies: int = 1) -> str:
    """A deck: the mesh, then one or more dummy frames holding ``assemblies``."""
    body = ""
    for label in range(1, dummies + 1):
        body += (f"*DUMMY_START\n{label:10d}Dummy {label}\n"
                 f"*H_POINT\n{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}\n"
                 f"{assemblies}*DUMMY_END\n")
    return (mesh if mesh is not None else _mesh()) + "*END\n" + body


def _assembly(label: int, title: str, *, parts=(), set_parts=(), set_nodes=(),
              children=(), locked: int = 0) -> str:
    """One *ASSEMBLY card. ``children`` rows are ``(child, jstf, node_a, dofs, node_b)``."""
    counts = [len(set_parts), len(parts), len(children), len(set_nodes),
              int(locked), 0, 0, 0]
    last = max((i for i, v in enumerate(counts) if v), default=0)
    lines = [f"{label:10d}{title}", "".join(f"{v:10d}" for v in counts[:last + 1])]
    for group in (set_parts, parts, set_nodes):
        for start in range(0, len(group), 8):
            lines.append("".join(f"{v:10d}" for v in group[start:start + 8]))
    for row in children:
        lines.append("".join(f"{v:10d}" for v in row))
    return "*ASSEMBLY\n" + "\n".join(lines) + "\n"


# A1 -> A2 about node 3 (all three axes), A2 -> A3 about the axis 5-6 (HINGE).
_CHAIN = (_assembly(1, "Pelvis", parts=(1,), children=((2, 0, 3, 123),))
          + _assembly(2, "Femur", parts=(2,), children=((3, 0, 5, -2, 6),))
          + _assembly(3, "Tibia", parts=(3,)))


def _chain_tree() -> AssemblyTree:
    return AssemblyTree(DynaParser.read_string(_tree(_CHAIN)))


# -- topology ---------------------------------------------------------------

def test_topology_of_a_chain() -> None:
    tree = _chain_tree()
    assert sorted(tree.assemblies) == [1, 2, 3]
    assert tree.roots == [1]
    assert tree.order() == [1, 2, 3]
    assert tree.children(1) == [2] and tree.children(3) == []
    assert tree.parent(1) is None and tree.parent(3) == 2
    assert [tree.depth(label) for label in (1, 2, 3)] == [0, 1, 2]
    assert len(tree) == 3


def test_links_carry_the_hinge_record() -> None:
    tree = _chain_tree()
    hip = tree.link_to(2)
    assert (hip.parent, hip.child) == (1, 2)
    assert (hip.pivot_node, hip.dofs, hip.axis_node) == (3, 123, None)
    assert hip.jstf is None and hip.soft is None

    knee = tree.link_to(3)
    assert (knee.pivot_node, knee.dofs, knee.axis_node) == (5, -2, 6)
    assert str(knee) == "assembly 3 <- 2"
    assert tree.link_to(1) is None


def test_root_assembly_named_on_h_point_comes_first() -> None:
    # two roots; *H_POINT names the second one, so it leads.
    assemblies = _assembly(1, "One", parts=(1,)) + _assembly(2, "Two", parts=(2,))
    text = _tree(assemblies).replace(
        f"*H_POINT\n{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}\n",
        f"*H_POINT\n{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}{2:10d}\n")
    tree = AssemblyTree(DynaParser.read_string(text))
    assert tree.roots == [2, 1]


def _with_root(assemblies: str, root=None) -> AssemblyTree:
    """A tree whose ``*H_POINT`` names ``root`` (omitted when ``None``)."""
    text = _tree(assemblies)
    if root is not None:
        text = text.replace(f"*H_POINT\n{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}\n",
                            f"*H_POINT\n{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}{root:10d}\n")
    return AssemblyTree(DynaParser.read_string(text))


_PARENTLESS = (_assembly(7, "Seven", parts=(1,), children=((9, 0, 3, 123),))
               + _assembly(3, "Three", parts=(2,))
               + _assembly(5, "Five", parts=(3,))
               + _assembly(9, "Nine", parts=(9,)))


def test_the_lowest_numbered_parentless_assembly_leads_by_default() -> None:
    # the manual: "assigned automatically to the lowest numbered assembly that
    # has no parent" -- not the first one on the card
    tree = _with_root(_PARENTLESS)
    assert tree.roots == [3, 5, 7]
    assert tree.order()[0] == 3


@pytest.mark.parametrize("named", [0, 99, 9])       # 0, absent, and a child
def test_an_unusable_root_assembly_falls_back_to_the_lowest(named) -> None:
    assert _with_root(_PARENTLESS, named).roots == [3, 5, 7]


def test_a_valid_named_root_leads_and_the_rest_ascend() -> None:
    tree = _with_root(_PARENTLESS, 7)
    assert tree.roots == [7, 3, 5]
    assert tree.order()[0] == 7


def test_the_solver_takes_its_roots_from_the_tree() -> None:
    from HBMToolbox.Tools.positioning import Kinematics

    kin = Kinematics(_with_root(_PARENTLESS), free_root=False)
    assert kin.roots == [3, 5, 7] and kin.order[0] == 3


def test_soft_stop_angles_are_read_onto_the_link() -> None:
    child = "".join(f"{v:10d}" for v in (2, 0, 3, 123, 0, 1))
    soft = "".join(f"{v:10.1f}" for v in (-30.0, 30.0, -10.0, 10.0, 0.0, 0.0))
    assemblies = ("*ASSEMBLY\n" + f"{1:10d}Pelvis\n" + f"{0:10d}{1:10d}{1:10d}\n"
                  + f"{1:10d}\n" + child + "\n" + soft + "\n"
                  + _assembly(2, "Femur", parts=(2,)))
    tree = AssemblyTree(DynaParser.read_string(_tree(assemblies)))
    assert tree.link_to(2).soft == (-30.0, 30.0, -10.0, 10.0, 0.0, 0.0)


# -- ownership --------------------------------------------------------------

def test_shared_nodes_go_to_the_deeper_assembly() -> None:
    tree = _chain_tree()
    assert tree.nodes_of(1).tolist() == [1, 2]          # 3, 4 went to the femur
    assert tree.nodes_of(2).tolist() == [3, 4]          # 5, 6 went to the tibia
    assert tree.nodes_of(3).tolist() == [5, 6, 7, 8]
    assert tree.owned_nodes().tolist() == [1, 2, 3, 4, 5, 6, 7, 8]


def test_owner_lookup_and_unowned_nodes() -> None:
    tree = _chain_tree()
    assert tree.owner_of([1, 3, 5, 9, 999]).tolist() == [1, 2, 3, 0, 0]
    assert tree.unowned_nodes().tolist() == [9, 10, 11, 12]


def test_conflicts_are_recorded_not_silently_resolved() -> None:
    tree = _chain_tree()
    assert tree.conflicts == [(3, [1, 2]), (4, [1, 2]), (5, [2, 3]), (6, [2, 3])]


def test_part_sets_and_node_sets_expand() -> None:
    mesh = _mesh() + (f"*SET_PART_LIST\n{7:10d}\n{1:10d}{2:10d}\n"
                      f"*SET_NODE_LIST\n{8:10d}\n{11:10d}{12:10d}\n")
    assemblies = (_assembly(1, "Body", set_parts=(7,), set_nodes=(8,))
                  + _assembly(2, "Leg", parts=(3,)))
    tree = AssemblyTree(DynaParser.read_string(_tree(assemblies, mesh=mesh)))
    assert tree.part_ids(1) == [1, 2]
    # parts 1 + 2 give nodes 1-6; the node set adds two of part 9's nodes.
    assert tree.nodes_of(1).tolist() == [1, 2, 3, 4, 5, 6, 11, 12]
    assert tree.unowned_nodes().tolist() == [9, 10]


def test_undefined_sets_are_skipped_not_raised() -> None:
    assemblies = _assembly(1, "Body", set_parts=(77,), set_nodes=(88,), parts=(1,))
    tree = AssemblyTree(DynaParser.read_string(_tree(assemblies)))
    assert tree.nodes_of(1).tolist() == [1, 2, 3, 4]
    why = [s.why for s in tree.skips()]
    assert "*SET_PART 77 is not defined" in why
    assert "*SET_NODE 88 is not defined" in why


def test_a_claimed_node_the_deck_does_not_define_is_counted() -> None:
    # owned_coordinates() can only move what has a coordinate; a stale node-set
    # member is dropped there, and skips() is where that drop is said out loud.
    mesh = _mesh() + f"*SET_NODE_LIST\n{8:10d}\n{11:10d}{999:10d}\n"
    tree = AssemblyTree(DynaParser.read_string(_tree(
        _assembly(1, "Body", parts=(1,), set_nodes=(8,)), mesh=mesh)))
    assert tree.undefined_nodes().tolist() == [999]
    assert 999 not in tree.unowned_nodes()
    skip = [s for s in tree.skips() if "not defined (not moved)" in s.why]
    assert [s.what for s in skip] == ["1 node(s)"]
    ids, _owners, _xyz = owned_coordinates(tree.deck, tree)
    assert 999 not in ids and 11 in ids


# -- the tree that is not one -----------------------------------------------

def test_second_parent_is_reported_as_a_mechanism_loop() -> None:
    assemblies = (_assembly(1, "One", parts=(1,), children=((3, 0, 3, 123),))
                  + _assembly(2, "Two", parts=(2,), children=((3, 0, 5, 123),))
                  + _assembly(3, "Three", parts=(3,)))
    tree = AssemblyTree(DynaParser.read_string(_tree(assemblies)))
    assert tree.parents(3) == [1, 2] and tree.parent(3) == 1
    assert [str(link) for link in tree.extra_links] == ["assembly 3 <- 2"]
    assert any("mechanism loop" in s.why for s in tree.skips())
    assert tree.order() == [1, 3, 2]                    # still walkable


def test_a_cycle_is_an_error() -> None:
    assemblies = (_assembly(1, "One", parts=(1,), children=((2, 0, 3, 123),))
                  + _assembly(2, "Two", parts=(2,), children=((1, 0, 5, 123),)))
    with pytest.raises(ValueError, match="cycle"):
        AssemblyTree(DynaParser.read_string(_tree(assemblies)))


def test_child_outside_the_dummy_is_skipped() -> None:
    assemblies = _assembly(1, "One", parts=(1,), children=((42, 0, 3, 123),))
    tree = AssemblyTree(DynaParser.read_string(_tree(assemblies)))
    assert tree.children(1) == []
    assert any("child assembly 42" in s.why for s in tree.skips())


# -- picking the dummy ------------------------------------------------------

def test_a_deck_without_a_tree_is_an_error() -> None:
    with pytest.raises(ValueError, match="no PRIMER tree"):
        AssemblyTree(DynaParser.read_string(_mesh() + "*END\n"))


def test_several_dummies_need_naming() -> None:
    text = _tree(_CHAIN, dummies=2)
    with pytest.raises(ValueError, match="name one with dummy="):
        AssemblyTree(DynaParser.read_string(text))
    tree = AssemblyTree(DynaParser.read_string(text), dummy=2)
    assert tree.dummy.label == 2
    with pytest.raises(ValueError, match="no \\*DUMMY_START with label 7"):
        AssemblyTree(DynaParser.read_string(text), dummy=7)


# -- coverage ---------------------------------------------------------------

def test_skips_and_summary_state_what_was_not_carried() -> None:
    tree = _chain_tree()
    why = [s.why for s in tree.skips()]
    assert "claimed by two assemblies (given to the deeper one)" in why
    assert "carried by no assembly" in why
    assert tree.summary() == ("dummy 1: 3 assemblies, 2 hinges, "
                              "8 node(s) carried, 4 not carried")


def test_ownership_arrays_are_sorted_and_disjoint() -> None:
    tree = _chain_tree()
    owned = np.concatenate([tree.nodes_of(label) for label in tree.order()])
    assert len(np.unique(owned)) == len(owned)          # disjoint
    assert tree.owned_nodes().tolist() == sorted(owned.tolist())


def test_a_large_assembly_label_is_a_name_not_a_size() -> None:
    # PRIMER allows any positive integer as a label. Sizing a lookup table by the
    # largest of them made a two-assembly tree with a nine-digit label allocate
    # eight gigabytes -- which survives on an overcommitting kernel and does not
    # elsewhere. The claim's depth travels with the claim instead.
    label = 999_999_999
    tree = AssemblyTree(DynaParser.read_string(_tree(
        _assembly(1, "root", parts=(1,), children=((label, 0, 3, 123),))
        + _assembly(label, "far", parts=(2,)))))
    assert tree.order() == [1, label]
    assert tree.depth(label) == 1
    # part 2's nodes, including the 3 and 4 it shares with part 1: the deeper
    # assembly still wins them, whatever its label happens to be
    assert tree.nodes_of(label).tolist() == [3, 4, 5, 6]
    assert tree.nodes_of(1).tolist() == [1, 2]


def test_a_gap_is_recorded_once_however_often_it_is_asked_about() -> None:
    tree = AssemblyTree(DynaParser.read_string(_tree(
        _assembly(1, "Body", set_parts=(77,), parts=(1,)))))
    for _ in range(5):
        tree.part_ids(1)
    assert sum("*SET_PART 77" in s.why for s in tree.skips()) == 1


def test_the_conflict_list_is_built_only_when_it_is_asked_for() -> None:
    tree = _chain_tree()
    assert tree._conflicts is None                        # skips() does not need it
    assert any("claimed by two assemblies" in s.why for s in tree.skips())
    assert tree._conflicts is None
    assert len(tree.conflicts) == 4 and tree._conflicts is not None
