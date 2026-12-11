"""Tools.boundary: the nodes and global directions of the boundary and initial conditions;
GlView.symbols: the shapes drawn for them."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.DynaParser import read_string
from HBMToolbox.GlView import symbols
from HBMToolbox.Tools import boundary

NODES = """*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2            10.0             0.0             0.0
       3            10.0            10.0             0.0
       4             0.0            10.0             0.0
       5            20.0             0.0             0.0
       6            20.0            10.0             0.0
*PART
one
         1         1         1
*PART
two
         2         1         2
*SECTION_SHELL
         1         2
       1.0       1.0       1.0       1.0
*MAT_RIGID
         1   7.8E-6     210.0       0.3
       0.0
       0.0
*MAT_RIGID
         2   7.8E-6     210.0       0.3
       0.0
         9
*ELEMENT_SHELL
       1       1       1       2       3       4
       2       2       2       5       6       3
*SET_NODE_LIST
        10
         2         3
*SET_PART_LIST
        20
         1         2
*DEFINE_COORDINATE_SYSTEM
         9       0.0       0.0       0.0       0.0       1.0       0.0
      -1.0       0.0       0.0
*DEFINE_VECTOR
         7       0.0       0.0       0.0       3.0       0.0       4.0
*DEFINE_VECTOR
         8       0.0       0.0       0.0       2.0       0.0       0.0         9
*DEFINE_VECTOR_NODES
        11         1         4
*PARAMETER
R speed        -4.0
"""


def _deck(cards: str = ""):
    return read_string(NODES + cards + "*END\n")


def _one(cards: str):
    found = boundary.conditions(_deck(cards))
    assert len(found) == 1
    return found[0]


def _card(*values) -> str:
    return "".join(f"{v!s:>10}" for v in values) + "\n"


def test_spc_rows_expand_their_sets_and_turn_into_their_system() -> None:
    plain, local = boundary.conditions(_deck(
        "*BOUNDARY_SPC_NODE\n" + _card(1, 0, 1, 0, 1, 0, 1, 0)
        + "*BOUNDARY_SPC_SET\n" + _card(10, 9, 1, 0, 0, 0, 0, 0)))
    assert plain.nodes.tolist() == [1] and plain.label == "node 1: X Z RY fixed"
    assert [m.shape for m in plain.marks] == ["fixed", "fixed", "fixed_turn"]
    assert plain.marks[2].direction.tolist() == [0, 1, 0]
    assert local.nodes.tolist() == [2, 3] and local.row == 0
    assert np.allclose(local.marks[0].direction, [0, 1, 0])       # the system's X is global Y


@pytest.mark.parametrize("dof, vid, direction, shape", [
    (2, 0, (0, 1, 0), "moved"), (7, 0, (0, 0, 1), "turned"),
    (4, 7, (0.6, 0, 0.8), "moved"), (-4, 8, (0, 1, 0), "moved"),
    (8, 11, (0, 1, 0), "turned")])
def test_a_motion_points_along_its_dof(dof, vid, direction, shape) -> None:
    found = _one("*BOUNDARY_PRESCRIBED_MOTION_SET\n" + _card(10, dof, 2, 5, 1.0, vid))
    assert found.nodes.tolist() == [2, 3] and not found.body and not found.notes
    assert found.marks[0].shape == shape
    assert np.allclose(found.marks[0].direction, direction)


def test_a_negative_scale_turns_the_arrow_and_a_blank_one_does_not() -> None:
    back = _one("*BOUNDARY_PRESCRIBED_MOTION_NODE\n" + _card(1, 1, 0, 5, "&speed"))
    assert back.marks[0].direction.tolist() == [-1, 0, 0]
    assert back.label == "node 1: velocity X, curve 5 x -4"
    blank = _one("*BOUNDARY_PRESCRIBED_MOTION_NODE\n" + _card(1, 1, 0, 5))
    assert blank.marks[0].direction.tolist() == [1, 0, 0]


def test_a_rigid_part_is_one_body_and_local_is_its_material_system() -> None:
    body = _one("*BOUNDARY_PRESCRIBED_MOTION_RIGID\n" + _card(1, 3, 2, 5))
    assert body.body and body.nodes.tolist() == [1, 2, 3, 4]
    local = _one("*BOUNDARY_PRESCRIBED_MOTION_RIGID_LOCAL\n" + _card(2, 1, 2, 5))
    assert np.allclose(local.marks[0].direction, [0, 1, 0]) and not local.notes
    unknown = _one("*BOUNDARY_PRESCRIBED_MOTION_RIGID_LOCAL\n" + _card(1, 1, 2, 5))
    assert "principal axes" in unknown.notes[0]


def test_a_motion_about_an_offset_is_tangential() -> None:
    found = _one("*BOUNDARY_PRESCRIBED_MOTION_SET\n" + _card(10, 11, 0, 5, 1.0)
                 + _card(10.0, 5.0))
    assert np.allclose(found.marks[0].direction, [[1, 0, 0], [-1, 0, 0]])


def test_a_rigid_part_turning_about_an_offset_has_one_direction() -> None:
    """One symbol in its middle: a direction per node broke the drawing of all of them."""
    found = _one("*BOUNDARY_PRESCRIBED_MOTION_RIGID\n" + _card(1, 11, 2, 5, 1.0)
                 + _card(-50.0, 0.0))
    direction = found.marks[0].direction
    assert found.body and direction.shape == (3,) and np.linalg.norm(direction) == pytest.approx(1)
    assert direction[2] == 0


def test_initial_velocity_everywhere_but_the_exempted() -> None:
    rest, apart = boundary.conditions(_deck(
        "*INITIAL_VELOCITY\n" + _card(0, 10) + _card(1.0, 0.0, 0.0)
        + _card(0.0, 0.0, 2.0)))
    assert rest.nodes.tolist() == [1, 4, 5, 6] and rest.marks[0].direction.tolist() == [1, 0, 0]
    assert apart.nodes.tolist() == [2, 3] and apart.marks[0].direction.tolist() == [0, 0, 2]


def test_initial_velocity_rows_make_one_condition_per_card() -> None:
    found = _one("*INITIAL_VELOCITY_NODE\n" + _card(1, 1.0, 0.0, 0.0)
                 + _card(5, 0.0, "&speed", 0.0))
    assert found.nodes.tolist() == [1, 5]
    assert found.marks[0].direction.tolist() == [[1, 0, 0], [0, -4, 0]]
    body = _one("*INITIAL_VELOCITY_RIGID_BODY\n" + _card(2, 0.0, 0.0, 3.0, 0.0, 0.0, 1.0))
    assert body.body and [m.shape for m in body.marks] == ["velocity", "spin"]


def test_generation_adds_the_spin_about_its_axis() -> None:
    found = _one("*INITIAL_VELOCITY_GENERATION\n" + _card(20, 1, 2.0, 1.0, 0.0, 0.0)
                 + _card(0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    assert found.nodes.tolist() == [1, 2, 3, 4, 5, 6]
    speeds = dict(zip(found.nodes.tolist(), found.marks[0].direction.tolist(), strict=True))
    assert speeds[1] == [1, 0, 0] and speeds[2] == [1, 20, 0] and speeds[4] == [-19, 0, 0]
    by_nodes = _one("*INITIAL_VELOCITY_GENERATION\n" + _card(1, 2, 1.0)
                    + _card(0.0, 0.0, 0.0, -999, 1, 4))
    assert np.allclose(by_nodes.marks[0].direction[1], [0, 0, -10])      # about +Y


def test_positions_and_states() -> None:
    final = _one("*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY\n" + _card(3, 5)
                 + "       1             0.0             0.0             7.0\n")
    assert final.kind == "motion" and final.marks[0].direction.tolist() == [[0, 0, 7]]
    stress = _one("*INITIAL_STRESS_SHELL\n" + _card(2, 1, 1)
                  + _card(0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert stress.elements[0] == "shell" and stress.elements[1].tolist() == [2]


def test_what_cannot_be_resolved_is_said() -> None:
    found = boundary.conditions(_deck(
        "*BOUNDARY_SPC_SET\n" + _card(99, 0, 1, 1, 1)
        + "*BOUNDARY_SPC_NODE\n" + _card(77, 55, 1, 1, 1)
        + "*BOUNDARY_PRESCRIBED_MOTION_NODE\n" + _card(1, 4, 0, 5, 1.0, 66)))
    assert "no node set 99" in found[0].text()
    assert "node 77 is not in the deck" in found[1].text() and "system 55" in found[1].text()
    assert "no vector 66" in found[2].text() and not found[2].marks


def test_a_keyword_outside_the_deck_is_read_against_it() -> None:
    import copy

    deck = _deck("*BOUNDARY_SPC_SET\n" + _card(10, 0, 1, 1, 1))
    card = copy.deepcopy(deck.filter("*BOUNDARY_SPC")[0])
    card.name = "*BOUNDARY_SPC_NODE"
    assert boundary.is_condition(card)
    assert "node 10 is not in the deck" in boundary.conditions_of(deck, card)[0].text()
    assert not boundary.is_condition(deck.part(1))


@pytest.mark.parametrize("shape", ["arrows", "cones", "turns", "rings"])
def test_symbols_are_turned_and_scaled_at_their_places(shape) -> None:
    draw = getattr(symbols, shape)
    along_z = draw([[0, 0, 0]], [0, 0, 1], 1.0)
    two = draw([[0, 0, 0], [5, 6, 7]], [[0, 0, 1], [3, 0, 0]], [1.0, 2.0]).reshape(2, -1, 3)
    assert len(along_z) % 3 == 0 and np.allclose(two[0], along_z)
    size = np.linalg.norm(along_z, axis=1)
    assert np.allclose(np.linalg.norm(two[1] - [5, 6, 7], axis=1), 2 * size)
    assert np.allclose((two[1] - [5, 6, 7])[:, 0], 2 * along_z[:, 2])   # its axis along +x
    assert len(draw(np.empty((0, 3)), np.empty((0, 3)), 1.0)) == 0


def test_the_head_of_a_turn_goes_right_handed_about_its_direction() -> None:
    corners = symbols.turns([[0, 0, 0]], [0, 0, 1], 1.0).reshape(-1, 3, 3)
    head = corners[-12:]                                    # its fan to the tip, its base
    tip, base = head[0, 0], head[6, 0]
    assert np.isclose(np.linalg.norm(base), 0.5)
    assert np.isclose(np.cross(base, tip - base)[2], 0.5 * 0.36)


def test_spread_and_length() -> None:
    grid = np.array([[x, y, 0.0] for x in range(40) for y in range(40)], dtype=float)
    assert len(symbols.spread(grid, 4.0)) == 100
    assert symbols.symbol_length(grid, 100.0) == pytest.approx(1.5)
    assert symbols.symbol_length(grid[:1], 100.0) == pytest.approx(4.0)
    assert symbols.symbol_length(grid, 1000.0) == pytest.approx(10.0)
