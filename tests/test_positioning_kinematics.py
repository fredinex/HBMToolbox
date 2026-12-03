"""Joints and forward kinematics (Tools.positioning.kinematics / .apply).

The dof codes of the ``*ASSEMBLY`` child row read as rotation axes, the stop
angles read as bounds, the tree walked parents-first, and the mesh moved by the
result -- each checked against what closed-form geometry says the answer is.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools.positioning import (
    AssemblyTree,
    Kinematics,
    assembly_centroid,
    move_rigid,
)
from tests.test_positioning_tree import _assembly, _mesh, _tree


def _kin(assemblies: str, *, mesh: str | None = None, **options):
    """A (tree, kinematics) pair over a deck holding ``assemblies``."""
    deck = DynaParser.read_string(_tree(assemblies, mesh=mesh))
    tree = AssemblyTree(deck)
    return tree, Kinematics(tree, **options)


# A1 (part 1, nodes 1-4) -> A2 (part 2) about node 3 at (1, 0, 0), all three axes.
_HIP = (_assembly(1, "Pelvis", parts=(1,), children=((2, 0, 3, 123),))
        + _assembly(2, "Femur", parts=(2,)))


# -- reading the hinge ------------------------------------------------------

def test_dof_digits_become_axes_in_the_order_given() -> None:
    _, kin = _kin(_assembly(1, "A", parts=(1,), children=((2, 0, 3, 312),))
                  + _assembly(2, "B", parts=(2,)), free_root=False)
    joint = kin.joints[2]
    assert joint.names == ("Z", "X", "Y")
    assert joint.axes.tolist() == [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    assert joint.pivot.tolist() == [1.0, 0.0, 0.0]        # node 3
    assert kin.n_dof == 3
    assert kin.dof_names == ["assembly 2 Z", "assembly 2 X", "assembly 2 Y"]


def test_pin_code_rotates_about_all_three_axes() -> None:
    _, kin = _kin(_assembly(1, "A", parts=(1,), children=((2, 0, 3, -1),))
                  + _assembly(2, "B", parts=(2,)), free_root=False)
    assert kin.joints[2].names == ("X", "Y", "Z")
    assert kin.joints[2].axes.tolist() == np.eye(3).tolist()


def test_hinge_axis_is_the_vector_between_the_two_nodes() -> None:
    # nodes 5 (2,0,0) and 6 (2,1,0): the axis is -Y, normalised.
    _, kin = _kin(_assembly(1, "A", parts=(1,), children=((2, 0, 5, -2, 6),))
                  + _assembly(2, "B", parts=(2,)), free_root=False)
    joint = kin.joints[2]
    assert joint.names == ("hinge",)
    assert joint.axes.tolist() == [[0.0, -1.0, 0.0]]
    assert joint.pivot.tolist() == [2.0, 0.0, 0.0]


def test_second_node_without_a_stiffness_makes_it_a_hinge() -> None:
    # digits 123 but a node_b and no jstf: the manual says the axis is NA - NB.
    _, kin = _kin(_assembly(1, "A", parts=(1,), children=((2, 0, 5, 123, 6),))
                  + _assembly(2, "B", parts=(2,)), free_root=False)
    assert kin.joints[2].names == ("hinge",)


def test_a_row_with_no_dof_code_is_locked() -> None:
    _, kin = _kin(_assembly(1, "A", parts=(1,), children=((2, 0, 3, 0),))
                  + _assembly(2, "B", parts=(2,)), free_root=False)
    assert kin.joints[2].n_dof == 0 and kin.n_dof == 0
    assert str(kin.joints[2]) == "assembly 2 <- 1 (locked)"


def test_an_unknown_dof_code_is_locked_and_reported() -> None:
    _, kin = _kin(_assembly(1, "A", parts=(1,), children=((2, 0, 3, 144),))
                  + _assembly(2, "B", parts=(2,)), free_root=False)
    assert kin.joints[2].n_dof == 0
    assert any("not a permutation of 1/2/3" in s.why for s in kin.skipped)


def test_a_missing_pivot_node_falls_back_to_the_h_point() -> None:
    _, kin = _kin(_assembly(1, "A", parts=(1,), children=((2, 0, 4242, 123),))
                  + _assembly(2, "B", parts=(2,)), free_root=False)
    assert kin.joints[2].pivot.tolist() == [0.0, 0.0, 0.0]
    assert any("4242" in s.why for s in kin.skipped)


# -- limits -----------------------------------------------------------------

def test_soft_angles_bound_the_dofs_and_a_zero_pair_means_unset() -> None:
    child = "".join(f"{v:10d}" for v in (2, 0, 3, 123, 0, 1))
    soft = "".join(f"{v:10.1f}" for v in (-30.0, 45.0, 0.0, 0.0, -5.0, 5.0))
    assemblies = ("*ASSEMBLY\n" + f"{1:10d}A\n" + f"{0:10d}{1:10d}{1:10d}\n"
                  + f"{1:10d}\n" + child + "\n" + soft + "\n"
                  + _assembly(2, "B", parts=(2,)))
    _, kin = _kin(assemblies, free_root=False)
    assert kin.joints[2].limits.tolist() == [[-30.0, 45.0], [-180.0, 180.0], [-5.0, 5.0]]

    _, free = _kin(assemblies, free_root=False, limits="none")
    assert free.joints[2].limits.tolist() == [[-180.0, 180.0]] * 3


def test_true_stop_angles_come_from_the_joint_stiffness() -> None:
    # *CONSTRAINED_JOINT_STIFFNESS_GENERALIZED 9: card 1, then the three cards;
    # the third holds nsaph/psaph, nsat/psat, nsaps/psaps.
    stiffness = ("*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED\n"
                 + f"{9:10d}{1:10d}{2:10d}{0:10d}{0:10d}{0:10d}\n"
                 + f"{0:10d}{0:10d}{0:10d}{0:10d}{0:10d}{0:10d}\n"
                 + "".join(f"{0.0:10.1f}" for _ in range(6)) + "\n"
                 + "".join(f"{v:10.1f}" for v in (-20.0, 60.0, 0.0, 0.0, -1.0, 1.0)) + "\n")
    assemblies = (_assembly(1, "A", parts=(1,), children=((2, 9, 3, 123),))
                  + _assembly(2, "B", parts=(2,)))
    _, kin = _kin(assemblies, mesh=_mesh() + stiffness, free_root=False)
    assert kin.joints[2].limits.tolist() == [[-20.0, 60.0], [-180.0, 180.0], [-1.0, 1.0]]

    lo, hi = kin.bounds()
    assert lo.tolist() == [-20.0, -180.0, -1.0] and hi.tolist() == [60.0, 180.0, 1.0]


def test_the_root_six_are_unbounded() -> None:
    _, kin = _kin(_HIP)
    lo, hi = kin.bounds()
    assert kin.n_dof == 9
    assert lo[:6].tolist() == [-np.inf] * 6 and hi[:6].tolist() == [np.inf] * 6
    assert kin.dof_names[:3] == ["root Tx", "root Ty", "root Tz"]


def test_an_unknown_limit_mode_is_refused() -> None:
    tree = AssemblyTree(DynaParser.read_string(_tree(_HIP)))
    with pytest.raises(ValueError, match="limits must be"):
        Kinematics(tree, limits="hard")


# -- forward kinematics -----------------------------------------------------

def test_rest_posture_moves_nothing() -> None:
    tree, kin = _kin(_HIP)
    posture = kin.forward(kin.zeros())
    for label in (1, 2):
        matrix, offset = posture.transform(label)
        assert np.allclose(matrix, np.eye(3)) and np.allclose(offset, 0.0)


def test_a_single_hinge_turns_the_child_about_the_pivot() -> None:
    tree, kin = _kin(_HIP, free_root=False)
    q = np.zeros(kin.n_dof)
    q[2] = 90.0                                           # the Z dof of assembly 2
    posture = kin.forward(q)

    assert np.allclose(posture.transform(1)[0], np.eye(3))          # parent still
    # node 5 at (2,0,0), pivot at (1,0,0): +90 deg about Z takes it to (1,1,0).
    assert np.allclose(posture.move(2, [[2.0, 0.0, 0.0]]), [[1.0, 1.0, 0.0]])
    # the pivot itself does not move
    assert np.allclose(posture.move(2, [[1.0, 0.0, 0.0]]), [[1.0, 0.0, 0.0]])


def test_a_chain_composes_parent_then_child() -> None:
    # A1 -> A2 about node 3 (1,0,0) Z; A2 -> A3 about node 5 (2,0,0) Z.
    assemblies = (_assembly(1, "A", parts=(1,), children=((2, 0, 3, 3),))
                  + _assembly(2, "B", parts=(2,), children=((3, 0, 5, 3),))
                  + _assembly(3, "C", parts=(3,)))
    tree, kin = _kin(assemblies, free_root=False)
    assert kin.n_dof == 2

    posture = kin.forward([90.0, 90.0])
    # the knee pivot rides the hip rotation: (2,0,0) -> (1,1,0)
    assert np.allclose(posture.move(2, [[2.0, 0.0, 0.0]]), [[1.0, 1.0, 0.0]])
    # node 7 at (3,0,0): hip alone would take it to (1,2,0); the knee then turns
    # it a further 90 deg about the moved pivot (1,1,0) -> (0,1,0).
    assert np.allclose(posture.move(3, [[3.0, 0.0, 0.0]]), [[0.0, 1.0, 0.0]])


def test_root_six_translate_and_rotate_the_whole_dummy() -> None:
    tree, kin = _kin(_HIP)
    q = np.zeros(kin.n_dof)
    q[:3] = [10.0, 0.0, 0.0]
    posture = kin.forward(q)
    assert np.allclose(posture.move(1, [[0.0, 0.0, 0.0]]), [[10.0, 0.0, 0.0]])
    assert np.allclose(posture.move(2, [[2.0, 0.0, 0.0]]), [[12.0, 0.0, 0.0]])

    q = np.zeros(kin.n_dof)
    q[5] = 90.0                                           # root Rz, about the H-point
    posture = kin.forward(q)
    assert np.allclose(posture.move(1, [[1.0, 0.0, 0.0]]), [[0.0, 1.0, 0.0]])


def test_root_base_is_applied_before_the_root_six() -> None:
    tree, kin = _kin(_HIP)
    kin.set_root_base(np.eye(3), [0.0, 0.0, 5.0])
    posture = kin.forward(kin.zeros())
    assert np.allclose(posture.move(1, [[0.0, 0.0, 0.0]]), [[0.0, 0.0, 5.0]])


def test_the_jacobian_data_is_the_axis_and_pivot_in_the_moved_frame() -> None:
    assemblies = (_assembly(1, "A", parts=(1,), children=((2, 0, 3, 3),))
                  + _assembly(2, "B", parts=(2,), children=((3, 0, 5, 1),))
                  + _assembly(3, "C", parts=(3,)))
    tree, kin = _kin(assemblies, free_root=False)
    posture = kin.forward([90.0, 0.0])
    # the knee's X axis has been turned into +Y by the hip, and its pivot moved.
    assert np.allclose(posture.dof_axes[3], [[0.0, 1.0, 0.0]])
    assert np.allclose(posture.dof_pivots[3], [[1.0, 1.0, 0.0]])


def test_a_wrong_length_parameter_vector_is_refused() -> None:
    _, kin = _kin(_HIP, free_root=False)
    with pytest.raises(ValueError, match="this tree has 3 dofs"):
        kin.forward([1.0, 2.0])


def test_the_dummy_axes_come_from_the_h_point_cosines() -> None:
    # cosines swapping X and Y: the "X" dof then turns about global Y.
    rows = "".join(f"{v:20.10f}" for v in (0.0, 1.0, 0.0)) + "\n"
    rows += "".join(f"{v:20.10f}" for v in (1.0, 0.0, 0.0)) + "\n"
    rows += "".join(f"{v:20.10f}" for v in (0.0, 0.0, -1.0)) + "\n"
    text = _tree(_HIP).replace(
        f"*H_POINT\n{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}\n",
        f"*H_POINT\n{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}\n" + rows)
    tree = AssemblyTree(DynaParser.read_string(text))
    kin = Kinematics(tree, free_root=False)
    assert kin.joints[2].axes[0].tolist() == [0.0, 1.0, 0.0]


# -- moving the mesh --------------------------------------------------------

def test_move_rigid_moves_exactly_the_nodes_the_assemblies_carry() -> None:
    deck = DynaParser.read_string(_tree(_HIP))
    tree = AssemblyTree(deck)
    kin = Kinematics(tree, free_root=False)
    q = np.zeros(kin.n_dof)
    q[2] = 90.0                                           # Z of assembly 2

    before = deck.geometry.coordinates_of([1, 2, 3, 4, 5, 6, 9]).copy()
    moved = move_rigid(deck, tree, kin.forward(q))
    after = deck.geometry.coordinates_of([1, 2, 3, 4, 5, 6, 9])

    # assembly 1 keeps nodes 1, 2; the femur owns 3, 4 and turns them about (1,0,0)
    assert np.allclose(after[:2], before[:2])
    assert np.allclose(after[2], [1.0, 0.0, 0.0])         # node 3 is the pivot
    assert np.allclose(after[3], [0.0, 0.0, 0.0])         # node 4 (1,1,0) -> (0,0,0)
    assert np.allclose(after[6], before[6])               # node 9: no assembly
    assert moved == 6                                     # nodes 1-6, not 7-12


def test_move_rigid_can_be_restricted_to_some_assemblies() -> None:
    deck = DynaParser.read_string(_tree(_HIP))
    tree = AssemblyTree(deck)
    kin = Kinematics(tree)
    q = np.zeros(kin.n_dof)
    q[0] = 100.0                                          # root Tx
    assert move_rigid(deck, tree, kin.forward(q), labels=[2]) == 4
    assert deck.geometry.coordinates_of([1])[0].tolist() == [0.0, 0.0, 0.0]
    assert deck.geometry.coordinates_of([3])[0].tolist() == [101.0, 0.0, 0.0]


def test_assembly_centroid_is_the_bounding_box_centre() -> None:
    deck = DynaParser.read_string(_tree(_HIP))
    tree = AssemblyTree(deck)
    # assembly 1 owns nodes 1 (0,0,0) and 2 (0,1,0)
    assert assembly_centroid(deck, tree.nodes_of(1)).tolist() == [0.0, 0.5, 0.0]
    assert assembly_centroid(deck, []).tolist() == [0.0, 0.0, 0.0]


def test_a_backwards_stop_angle_pair_is_reported_not_handed_to_the_solver() -> None:
    # the manual requires the -ve angle to be at most the +ve one; a card with them
    # the other way round otherwise reaches scipy as "each lower bound must be
    # strictly less than each upper bound", which names no card and no axis
    child = "".join(f"{v:10d}" for v in (2, 0, 3, 123, 0, 1))
    soft = "".join(f"{v:10.1f}" for v in (30.0, -30.0, -5.0, 5.0, 0.0, 0.0))
    assemblies = ("*ASSEMBLY\n" + f"{1:10d}A\n" + f"{0:10d}{1:10d}{1:10d}\n"
                  + f"{1:10d}\n" + child + "\n" + soft + "\n"
                  + _assembly(2, "B", parts=(2,)))
    _, kin = _kin(assemblies, free_root=False)
    limits = kin.joints[2].limits.tolist()
    assert limits[0] == [-180.0, 180.0]         # the backwards pair is left free
    assert limits[1] == [-5.0, 5.0]             # the sound one still applies
    assert any("which is empty" in s.why for s in kin.skipped)


# -- an assembly the card marks locked --------------------------------------

def test_a_locked_assembly_takes_the_whole_dummy_off_its_six() -> None:
    """What "the positioner may not move it" has to mean. The six whole-dummy
    degrees of freedom move every assembly there is, so a body that must stay put
    denies them -- asking for free_root=True over a lock is asking for the lock to
    be ignored."""
    locked = (_assembly(1, "Pelvis", parts=(1,), children=((2, 0, 3, 123),),
                        locked=1)
              + _assembly(2, "Femur", parts=(2,)))
    _, kin = _kin(locked, free_root=True)

    assert kin.locked == frozenset({1})
    assert not kin.free_root
    assert kin.n_dof == 3                                # the femur's three, no more
    assert all(label == 2 for label, _ in kin.layout)

    _, free = _kin(_HIP, free_root=True)                 # the same tree, unlocked
    assert free.free_root and free.n_dof == 9


def test_a_locked_assembly_contributes_no_angle_of_its_own() -> None:
    locked = (_assembly(1, "Pelvis", parts=(1,), children=((2, 0, 3, 123),))
              + _assembly(2, "Femur", parts=(2,), children=((3, 0, 5, 123),),
                          locked=1)
              + _assembly(3, "Tibia", parts=(3,)))
    _, kin = _kin(locked, free_root=False)

    assert kin.joints[2].n_dof == 0 and "locked" in str(kin.joints[2])
    assert kin.joints[3].n_dof == 3                      # the knee still turns
    assert kin.n_dof == 3


def test_a_locked_body_hanging_off_a_turning_hinge_is_reported() -> None:
    """Locking a root pins it. Locking something further down does not: its own
    joint is dead, but the hinges above it still carry it along, and that is the
    difference between "not articulated" and "not moved"."""
    locked = (_assembly(1, "Pelvis", parts=(1,), children=((2, 0, 3, 123),))
              + _assembly(2, "Femur", parts=(2,), children=((3, 0, 5, 123),))
              + _assembly(3, "Tibia", parts=(3,), locked=1))
    _, kin = _kin(locked, free_root=False)

    why = [s.why for s in kin.skipped]
    assert any("hinges above it still turn" in w for w in why)
    assert any("assembly 3" in s.what for s in kin.skipped)

    # and nothing is said when the lock really does pin it
    _, root = _kin(_assembly(1, "Pelvis", parts=(1,), locked=1), free_root=True)
    assert root.skipped == []


# -- turning a joint about one axis of either frame ---------------------------

def _stiffness(cida: int = 0, cidb: int = 0) -> str:
    """``*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED`` 9 between parts 1 and 2."""
    return ("*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED\n"
            + f"{9:10d}{1:10d}{2:10d}{cida:10d}{cidb:10d}{0:10d}\n"
            + f"{0:10d}{0:10d}{0:10d}{0:10d}{0:10d}{0:10d}\n"
            + "".join(f"{0.0:10.1f}" for _ in range(6)) + "\n"
            + "".join(f"{0.0:10.1f}" for _ in range(6)) + "\n")


def _about(axis, degrees: float) -> np.ndarray:
    from HBMToolbox.DynaParser.model.geometry import rotation_matrix

    return rotation_matrix(axis, np.deg2rad(degrees))


def test_the_joint_rotation_is_the_one_forward_puts_the_child_in() -> None:
    # intrinsic: the second axis turned by the first angle, the third by both
    _, kin = _kin(_HIP, free_root=False)
    q = np.array([30.0, -40.0, 50.0])
    expected = _about([1, 0, 0], 30) @ _about([0, 1, 0], -40) @ _about([0, 0, 1], 50)
    assert np.allclose(kin.joints[2].rotation(q), expected)
    assert np.allclose(kin.forward(q).transform(2)[0], expected)


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_turning_about_cida_keeps_the_parents_axis(axis: str) -> None:
    _, kin = _kin(_HIP, free_root=False)
    joint = kin.joints[2]
    start = np.array([30.0, -40.0, 50.0])
    turned = joint.turn(start, axis, 25.0, about="cida")
    unit = np.eye(3)["XYZ".index(axis)]
    assert np.allclose(joint.rotation(turned),
                       _about(unit, 25.0) @ joint.rotation(start), atol=1e-9)


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_turning_about_cidb_keeps_the_childs_own_axis(axis: str) -> None:
    # no CIDB on the card: the child's axes are the CIDA ones, carried along
    _, kin = _kin(_HIP, free_root=False)
    joint = kin.joints[2]
    start = np.array([30.0, -40.0, 50.0])
    turned = joint.turn(start, axis, 25.0, about="cidb")
    unit = np.eye(3)["XYZ".index(axis)]
    assert np.allclose(joint.rotation(turned),
                       joint.rotation(start) @ _about(unit, 25.0), atol=1e-9)
    # the child's own axis is where it was: turning about it leaves it alone
    child_axis = joint.rotation(start) @ unit
    assert np.allclose(joint.rotation(turned) @ unit, child_axis, atol=1e-9)


def test_cidb_is_read_from_the_joint_stiffness() -> None:
    # CIDB 7: X along (0,1,0), the XY plane through (-1,0,0) -> Y is -X, Z is +Z
    vector = ("*DEFINE_COORDINATE_VECTOR\n"
              + f"{7:10d}" + "".join(f"{v:10.1f}" for v in (0, 1, 0, -1, 0, 0)) + "\n")
    assemblies = (_assembly(1, "A", parts=(1,), children=((2, 9, 3, 123),))
                  + _assembly(2, "B", parts=(2,)))
    _, kin = _kin(assemblies, mesh=_mesh() + _stiffness(cidb=7) + vector,
                  free_root=False)
    joint = kin.joints[2]
    assert np.allclose(joint.child_frame, [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    assert np.allclose(joint.frame, np.eye(3))            # CIDA is still global

    start = np.array([10.0, 20.0, 30.0])
    turned = joint.turn(start, "X", 15.0, about="cidb")
    assert np.allclose(joint.rotation(turned),
                       joint.rotation(start) @ _about([0, 1, 0], 15.0), atol=1e-9)


def test_an_undefined_cidb_is_reported_and_cida_used() -> None:
    assemblies = (_assembly(1, "A", parts=(1,), children=((2, 9, 3, 123),))
                  + _assembly(2, "B", parts=(2,)))
    _, kin = _kin(assemblies, mesh=_mesh() + _stiffness(cidb=77), free_root=False)
    assert kin.joints[2].child_frame is None
    assert any("CIDB 77" in str(skip) for skip in kin.skipped)


def test_a_large_turn_is_the_same_as_many_small_ones() -> None:
    _, kin = _kin(_HIP, free_root=False)
    joint = kin.joints[2]
    start = np.array([30.0, -40.0, 50.0])
    once = joint.turn(start, "Z", 60.0, about="cidb")
    assert np.allclose(joint.rotation(once),
                       joint.rotation(start) @ _about([0, 0, 1], 60.0), atol=1e-9)


def test_a_turn_stops_at_the_stop_angles() -> None:
    assemblies = (_assembly(1, "A", parts=(1,), children=((2, 0, 3, 3),))
                  + _assembly(2, "B", parts=(2,)))
    _, kin = _kin(assemblies, free_root=False, limits="none")
    joint = kin.joints[2]
    assert joint.turn([170.0], "Z", 30.0, about="cidb").tolist() == [180.0]


def test_a_joint_short_of_three_angles_gets_the_nearest_turn() -> None:
    # X then Y: a turn about the child's Y is the last angle, exactly
    assemblies = (_assembly(1, "A", parts=(1,), children=((2, 0, 3, 12),))
                  + _assembly(2, "B", parts=(2,)))
    _, kin = _kin(assemblies, free_root=False)
    joint = kin.joints[2]
    assert np.allclose(joint.turn([20.0, 10.0], "Y", 5.0, about="cidb"), [20.0, 15.0])
    # ... and about the parent's X it is the first one
    assert np.allclose(joint.turn([20.0, 10.0], "X", 5.0, about="cida"), [25.0, 10.0])


def test_turn_refuses_an_unknown_frame() -> None:
    _, kin = _kin(_HIP, free_root=False)
    with pytest.raises(ValueError, match="cida"):
        kin.joints[2].turn([0.0, 0.0, 0.0], "X", 5.0, about="child")


def test_turn_axes_are_the_axes_turn_turns_about() -> None:
    _, kin = _kin(_HIP, free_root=False)
    q = np.array([30.0, -40.0, 50.0])
    posture = kin.forward(q)
    joint = kin.joints[2]

    pivot, names, axes = kin.turn_axes(posture, 2, about="cida")
    assert np.allclose(pivot, [1.0, 0.0, 0.0]) and names == ("X", "Y", "Z")
    assert np.allclose(axes, np.eye(3))                  # the parent did not move

    _, _, child = kin.turn_axes(posture, 2, about="cidb")
    assert np.allclose(child, joint.rotation(q).T)       # rows: the turned axes
    # and turning about one of them leaves that axis where it is drawn
    turned = joint.turn(q, "Z", 20.0, about="cidb")
    _, _, after = kin.turn_axes(kin.forward(turned), 2, about="cidb")
    assert np.allclose(after[2], child[2], atol=1e-9)


def test_turn_axes_ride_the_parent_and_a_hinge_has_one() -> None:
    # A1 -> A2 about node 3 (1,0,0), Z; A2 -> A3 a hinge through nodes 5 and 6
    assemblies = (_assembly(1, "A", parts=(1,), children=((2, 0, 3, 3),))
                  + _assembly(2, "B", parts=(2,), children=((3, 0, 5, -2, 6),))
                  + _assembly(3, "C", parts=(3,)))
    _, kin = _kin(assemblies, free_root=False)
    posture = kin.forward([90.0, 0.0])
    pivot, names, axes = kin.turn_axes(posture, 3, about="cidb")
    # node 5 (2,0,0) turned 90 deg about Z through (1,0,0); the hinge axis -Y too
    assert np.allclose(pivot, [1.0, 1.0, 0.0])
    assert names == ("hinge",) and np.allclose(axes, [[1.0, 0.0, 0.0]])


def test_turn_axes_of_a_root_is_a_key_error() -> None:
    _, kin = _kin(_HIP, free_root=False)
    with pytest.raises(KeyError):
        kin.turn_axes(kin.forward(kin.zeros()), 1)


@pytest.mark.parametrize("middle", [89.0, 89.9, 90.0])
def test_a_turn_near_the_euler_singularity_does_not_flip_the_limb(middle: float) -> None:
    """Middle angle at ninety degrees: first and last axes coincide. Half a
    degree of drag about the child's X once came back clipped at the angles'
    range -- the limb 42 degrees from where it was asked to be."""
    _, kin = _kin(_HIP, free_root=False, limits="none")
    joint = kin.joints[2]
    start = np.array([10.0, middle, 20.0])
    turned = joint.turn(start, "X", 0.5, about="cidb")
    asked = joint.rotation(start) @ _about([1, 0, 0], 0.5)
    miss = np.degrees(np.linalg.norm(joint.rotation(turned) - asked))
    assert miss < 1.0


def test_damping_leaves_a_well_conditioned_turn_exact() -> None:
    _, kin = _kin(_HIP, free_root=False, limits="none")
    joint = kin.joints[2]
    start = np.array([10.0, 80.0, 20.0])
    turned = joint.turn(start, "X", 0.5, about="cidb")
    asked = joint.rotation(start) @ _about([1, 0, 0], 0.5)
    assert np.allclose(joint.rotation(turned), asked, atol=1e-9)
