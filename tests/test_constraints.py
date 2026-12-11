"""Tools.constraints: what the *CONSTRAINED_ cards tie together."""

from __future__ import annotations

from HBMToolbox.DynaParser import read_string
from HBMToolbox.Tools import constraints

from test_boundary_conditions import NODES


def _card(*values) -> str:
    return "".join(f"{v!s:>10}" for v in values)


def _read(*lines):
    deck = read_string(NODES + "\n".join(lines) + "\n*END\n")
    return constraints.conditions(deck)


def _ties(found):
    return [(c.nodes.tolist(), c.hub.tolist() if c.hub is not None else None) for c in found]


def test_a_nodal_rigid_body_is_tied_to_its_middle_or_its_pnode() -> None:
    found = _read("*CONSTRAINED_NODAL_RIGID_BODY", _card(50, 0, 10),
                  "*CONSTRAINED_NODAL_RIGID_BODY_TITLE", "named", _card(51, 0, 10, 6),
                  "*CONSTRAINED_NODAL_RIGID_BODY", _card(52, 0, 99))
    assert _ties(found) == [([2, 3], [2, 3]), ([2, 3], [6]), ([], [])]
    assert not found[0].body and "2 nodes as one rigid body" in found[0].label
    assert "no node set 99" in found[2].text()


def test_extra_nodes_and_merged_parts() -> None:
    found = _read("*CONSTRAINED_EXTRA_NODES_NODE", _card(1, 6),
                  "*CONSTRAINED_EXTRA_NODES_SET", _card(1, 10),
                  "*CONSTRAINED_RIGID_BODIES", _card(1, 2),
                  "*CONSTRAINED_RIGID_BODIES_SET", _card(1, 20), _card(1, 21))
    assert _ties(found[:3]) == [([6], None), ([2, 3], None), ([2, 3, 5, 6], [1, 2, 3, 4])]
    assert found[1].label == "node set 10 added to part 1"
    assert [c.label for c in found[2:]] == [
        "part 2 merged into part 1", "part 1 merged into part 1", "part 2 merged into part 1",
        "part set 21 merged into part 1"]
    assert found[2].body and "no part set 21" in found[-1].text()


def test_interpolation_of_nodes_and_of_sets() -> None:
    found = _read("*CONSTRAINED_INTERPOLATION", _card(1, 5), _card(1), _card(4), _card(77),
                  "*CONSTRAINED_INTERPOLATION", _card(2, 6, 123, 0, 1), _card(10),
                  "*CONSTRAINED_INTERPOLATION_LOCAL", _card(3, 6), _card(1), _card(9),
                  _card(2), _card(9))
    assert _ties(found) == [([1, 4], [5]), ([2, 3], [6]), ([1, 2], [6])]
    assert "node 77 is not in the deck" in found[0].text()


def test_joints_say_what_they_leave_free() -> None:
    found = _read("*CONSTRAINED_JOINT_SPHERICAL", _card(1, 1),
                  "*CONSTRAINED_JOINT_REVOLUTE", _card(1, 1, 2, 2),
                  "*CONSTRAINED_JOINT_CYLINDRICAL", _card(1, 1, 4, 4),
                  "*CONSTRAINED_JOINT_TRANSLATIONAL", _card(1, 1, 2, 2, 4, 4),
                  "*CONSTRAINED_JOINT_UNIVERSAL", _card(1, 1, 2, 4),
                  "*CONSTRAINED_JOINT_LOCKING", _card(1, 1, 2, 2, 4, 4),
                  "*CONSTRAINED_JOINT_REVOLUTE", _card(1, 1))
    free = [[(m.shape, m.direction.tolist()) for m in c.marks] for c in found]
    x, y = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    assert free[0][0][0] == "ball"
    assert free[1:] == [[("hinge", x)], [("hinge", y), ("slide", y)], [("slide", x)],
                        [("hinge", x), ("hinge", y)], [], []]
    assert "no axis" in found[-1].text()
    assert found[1].nodes.tolist() == [1] and found[1].hub.tolist() == [2]


def test_welds_stiffnesses_and_what_is_not_read() -> None:
    deck = read_string(NODES + "\n".join([
        "*CONSTRAINED_SPOTWELD", _card(1, 2), _card(3, 4),
        "*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED", _card(7, 1, 2),
        "*CONSTRAINED_GLOBAL", _card(1, 2, 3), "*END\n"]))
    found = constraints.conditions(deck)
    assert _ties(found) == [([1], [2]), ([3], [4]), ([1, 2, 3, 4], [2, 3, 5, 6])]
    assert found[2].label == "joint stiffness 7 between parts 1 and 2"
    assert constraints.unread(deck) == ["*CONSTRAINED_GLOBAL"]
    assert all(c.kind == "constrained" and constraints.is_condition(c.keyword) for c in found)
    assert not constraints.is_condition(deck.part(1))
    assert constraints.conditions_of(deck, deck.part(1)) == []
    assert constraints.conditions_of(deck, found[0].keyword)[0].label == "weld of nodes 1 and 2"


def test_the_options_of_rigid_bodies_and_joints_are_read() -> None:
    found = _read("*CONSTRAINED_NODAL_RIGID_BODY_INERTIA", _card(50, 0, 10),
                  _card(0.0, 0.0, 0.0, 2.5, 0), _card(1.0, 0.0, 0.0, 1.0, 0.0, 1.0),
                  _card(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                  "*CONSTRAINED_NODAL_RIGID_BODY_SPC", _card(51, 0, 10), _card(1.0, 111, 111),
                  "*CONSTRAINED_JOINT_REVOLUTE_ID", f"{7:>10}knee", _card(1, 1, 2, 2),
                  "*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED", _card(3, 1, 2, 0, 0, 7),
                  "*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED", _card(4, 1, 2, 0, 0, 8))
    assert found[0].label == "part 50: 2 nodes as one rigid body, mass 2.5 given"
    assert found[1].label.endswith("its centre of mass held")
    assert found[2].label == "revolute joint 7 at node 1" and found[2].marks[0].shape == "hinge"
    assert found[3].label.endswith("at joint 7") and found[3].nodes.tolist() == [1]
    assert found[3].hub is None and not found[3].body
    assert found[4].body and found[4].hub is not None              # joint 8: not in the deck
