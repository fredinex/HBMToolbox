"""Driving reference nodes to targets (Tools.positioning.solve).

The round-trip that matters: pose the tree with known angles through the forward
kinematics, hand a few of the moved node positions back as targets, and see the
solve recover the angles. Then the awkward answers -- a stop angle in the way, a
target out of reach, a reference node nothing carries.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools import TreePositioner
from HBMToolbox.Tools.positioning import AssemblyTree, Kinematics, move_rigid
from tests.test_positioning_tree import _assembly, _tree

# One Z hinge per joint, so an angle is a single number to compare against.
# A1 (nodes 1,2) -> A2 (3,4) about node 3 at (1,0,0) -> A3 (5-8) about node 5 at (2,0,0).
_CHAIN = (_assembly(1, "Pelvis", parts=(1,), children=((2, 0, 3, 3),))
          + _assembly(2, "Femur", parts=(2,), children=((3, 0, 5, 3),))
          + _assembly(3, "Tibia", parts=(3,)))

_LOCKED = (_assembly(1, "Pelvis", parts=(1,), children=((2, 0, 3, 0),))
           + _assembly(2, "Femur", parts=(2,), children=((3, 0, 5, 0),))
           + _assembly(3, "Tibia", parts=(3,)))


def _deck(assemblies: str = _CHAIN, *, mesh: str | None = None):
    return DynaParser.read_string(_tree(assemblies, mesh=mesh))


def _posed(deck, angles, *, free_root=False):
    """Where the nodes end up when the tree is posed with ``angles`` (a copy's answer)."""
    twin = DynaParser.read_string(deck.write_string())
    tree = AssemblyTree(twin)
    kinematics = Kinematics(tree, free_root=free_root)
    move_rigid(twin, tree, kinematics.forward(angles))
    return twin


# -- recovering a known posture ---------------------------------------------

def test_one_hinge_is_recovered_from_one_target() -> None:
    deck = _deck()
    posed = _posed(deck, [30.0, 0.0])
    goal = posed.geometry.coordinates_of([4])[0]          # a node of the femur

    pos = TreePositioner(deck, free_root=False)
    report = pos.add_target(4, goal).solve()

    assert report.ok
    # the damping bias is damping**2 times the arc: far under any physical meaning
    assert report.angles[2] == pytest.approx([30.0], abs=1e-4)
    assert report.residuals[4] < 1e-6


def test_a_chain_of_two_hinges_is_recovered_from_two_targets() -> None:
    deck = _deck()
    posed = _posed(deck, [25.0, -40.0])
    goals = posed.geometry.coordinates_of([4, 7, 8])

    pos = TreePositioner(deck, free_root=False)
    for node, goal in zip([4, 7, 8], goals, strict=True):
        pos.add_target(node, goal)
    report = pos.solve()

    assert report.ok
    assert report.angles[2] == pytest.approx([25.0], abs=1e-4)
    assert report.angles[3] == pytest.approx([-40.0], abs=1e-4)


def test_the_root_carries_the_whole_dummy_onto_its_targets() -> None:
    # every hinge locked: only the six root parameters are left, and three targets
    # from a known rigid move must reproduce it exactly.
    deck = _deck(_LOCKED)
    tree = AssemblyTree(deck)
    kinematics = Kinematics(tree, free_root=True)
    q = np.zeros(kinematics.n_dof)
    q[:3] = [12.0, -3.0, 4.0]
    q[5] = 35.0
    posed = _posed(deck, q, free_root=True)

    nodes = [1, 2, 4, 7]
    pos = TreePositioner(deck, free_root=True)
    pos.targets_from_deck(posed, nodes)
    report = pos.run()

    assert report.ok
    after = deck.geometry.coordinates_of(nodes)
    assert np.allclose(after, posed.geometry.coordinates_of(nodes), atol=1e-8)


def test_run_moves_the_mesh_and_counts_what_it_moved() -> None:
    deck = _deck()
    posed = _posed(deck, [45.0, 0.0])
    pos = TreePositioner(deck, free_root=False, blend=False)
    report = pos.add_target(4, posed.geometry.coordinates_of([4])[0]).run()

    assert report.ok and report.moved == 8                # the eight owned nodes
    assert np.allclose(deck.geometry.coordinates_of([4])[0],
                       posed.geometry.coordinates_of([4])[0], atol=1e-8)
    # with the blend off, a node no assembly carries is left exactly where it was
    assert deck.geometry.coordinates_of([9])[0].tolist() == [0.0, 3.0, 0.0]
    assert report.blended == 0


def test_solving_moves_nothing_until_apply() -> None:
    deck = _deck()
    posed = _posed(deck, [45.0, 0.0])
    pos = TreePositioner(deck, free_root=False)
    report = pos.add_target(4, posed.geometry.coordinates_of([4])[0]).solve()

    assert deck.geometry.coordinates_of([4])[0].tolist() == [1.0, 1.0, 0.0]   # at rest
    assert report.moved == 0
    assert pos.apply(report) == (8, 4)
    assert report.moved == 8 and report.blended == 4


# -- the awkward answers ----------------------------------------------------

def test_a_stop_angle_holds_the_joint_and_says_so() -> None:
    child = "".join(f"{v:10d}" for v in (2, 0, 3, 3, 0, 1))
    soft = "".join(f"{v:10.1f}" for v in (0.0, 0.0, 0.0, 0.0, -10.0, 10.0))
    assemblies = ("*ASSEMBLY\n" + f"{1:10d}Pelvis\n" + f"{0:10d}{1:10d}{1:10d}\n"
                  + f"{1:10d}\n" + child + "\n" + soft + "\n"
                  + _assembly(2, "Femur", parts=(2,)))
    deck = _deck(assemblies)

    # ask for the position 60 degrees would reach; the stop angle is 10.
    reference = _deck(_CHAIN)
    far = _posed(reference, [60.0, 0.0]).geometry.coordinates_of([4])[0]

    pos = TreePositioner(deck, free_root=False, limits="soft")
    report = pos.add_target(4, far).solve()

    assert report.angles[2] == pytest.approx([10.0], abs=1e-6)
    assert not report.ok                                   # the target is out of reach
    assert any("+10 deg" in name for name in report.at_limit)
    assert "at a stop angle" in report.summary()


def test_an_unreachable_target_reports_the_miss_instead_of_raising() -> None:
    deck = _deck()
    pos = TreePositioner(deck, free_root=False)
    report = pos.add_target(4, [50.0, 50.0, 50.0]).solve()

    assert not report.ok
    assert report.residuals[4] > 1.0
    assert report.worst()[0][0] == 4
    assert "MISSED" in report.summary()


def test_a_reference_node_no_assembly_carries_is_refused() -> None:
    pos = TreePositioner(_deck(), free_root=False)
    pos.add_target(9, [0.0, 0.0, 0.0])                    # part 9 is in no assembly
    with pytest.raises(ValueError, match="carried by no assembly"):
        pos.solve()


def test_a_reference_node_the_deck_does_not_define_is_refused() -> None:
    pos = TreePositioner(_deck(), free_root=False)
    pos.add_target(4242, [0.0, 0.0, 0.0])
    with pytest.raises(KeyError, match="4242"):
        pos.solve()


def test_solving_without_targets_is_refused() -> None:
    with pytest.raises(ValueError, match="no targets"):
        TreePositioner(_deck(), free_root=False).solve()


def test_a_tree_with_nothing_free_is_refused() -> None:
    pos = TreePositioner(_deck(_LOCKED), free_root=False)
    pos.add_target(4, [1.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="no free degree of freedom"):
        pos.solve()


def test_a_locked_root_holds_its_nodes_while_the_rest_articulates() -> None:
    """The bug this pins: a locked assembly was written to the card, read back,
    and then ignored -- the solve took its six whole-dummy dofs and moved the
    model bodily onto the target, locked pelvis and all."""
    anchored = (_assembly(1, "Pelvis", parts=(1,), children=((2, 0, 3, 3),),
                          locked=1)
                + _assembly(2, "Femur", parts=(2,), children=((3, 0, 5, 3),))
                + _assembly(3, "Tibia", parts=(3,)))
    deck = _deck(anchored)
    posed = _posed(deck, [30.0, 0.0])
    goal = posed.geometry.coordinates_of([4])[0]          # a node of the femur
    before = deck.geometry.coordinates_of([1, 2]).copy()  # the pelvis's own nodes

    pos = TreePositioner(deck)                            # free_root left at True
    report = pos.add_target(4, goal).run()

    assert report.ok
    assert not pos.kinematics.free_root                   # the lock denied the six
    assert np.allclose(deck.geometry.coordinates_of([1, 2]), before)
    assert report.angles[2] == pytest.approx([30.0], abs=1e-4)


# -- solving again, from where the last one got to ---------------------------

def test_the_reference_is_the_model_the_positioner_was_made_over() -> None:
    """A positioner applied and then asked again must measure against the model it
    was built on, not against the pose it just made -- otherwise the second answer
    is the first one applied twice. What an interactive drag does, many times a
    second."""
    deck = _deck()
    posed = _posed(deck, [30.0, 0.0])
    goal = posed.geometry.coordinates_of([4])[0]

    pos = TreePositioner(deck, free_root=False)
    pos.add_target(4, goal)
    first = pos.run()                                    # solved and applied
    assert first.angles[2] == pytest.approx([30.0], abs=1e-4)

    again = pos.solve()                                  # the deck has moved since
    assert again.angles[2] == pytest.approx([30.0], abs=1e-4)
    assert again.residuals[4] < 1e-6


def test_a_warm_start_carries_on_instead_of_starting_over() -> None:
    deck = _deck()
    posed = _posed(deck, [20.0, 15.0])
    goal = posed.geometry.coordinates_of([7])[0]         # a node of the tibia

    pos = TreePositioner(deck, free_root=False, max_iter=3)
    pos.add_target(7, goal)
    cold = pos.solve()                                   # three iterations, from zero
    warm = pos.solve(start=pos.q)                        # three more, from there
    assert warm.worst_residual < cold.worst_residual
    for _ in range(6):
        warm = pos.solve(start=pos.q)
    assert warm.ok                                       # and it arrives


def test_a_warm_start_leaves_the_whole_dummy_where_it_is() -> None:
    """The Kabsch pre-fit places the dummy before any joint moves, which is right
    for a solve from scratch and wrong for one continuing: it would jump the model
    between two frames of a drag."""
    deck = _deck()
    posed = _posed(deck, np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0]),
                   free_root=True)
    pos = TreePositioner(deck, free_root=True)
    for node in (2, 4, 7):                               # three: enough to fit on
        pos.add_target(node, posed.geometry.coordinates_of([node])[0])
    pos.solve()
    fitted = pos.kinematics._root_base[1].copy()         # what the pre-fit set
    assert np.linalg.norm(fitted) > 0.0

    pos.kinematics.set_root_base(np.eye(3), np.zeros(3))
    pos.solve(start=np.zeros(pos.kinematics.n_dof))
    assert np.allclose(pos.kinematics._root_base[1], 0.0)   # left alone


def test_the_damping_pulls_an_unconstrained_joint_back_to_the_reference() -> None:
    """The default: what the targets leave over is given back to the model as it
    was built. Right for a posture solved from scratch, and the reason a second
    solve continuing from a pose has to say otherwise -- this is the behaviour the
    anchor exists to change."""
    deck = _deck()
    posed = _posed(deck, [0.0, 40.0])                    # the knee alone
    pos = TreePositioner(deck, free_root=False)
    pos.add_target(7, posed.geometry.coordinates_of([7])[0])
    pos.solve()
    q = pos.q.copy()
    assert q == pytest.approx([0.0, 40.0], abs=1e-3)

    # a second solve about a node the knee does not move, driven where it already
    # stands: nothing asks anything of the knee, so the damping unbends it.
    pos.targets = []
    pos.add_target(4, deck.geometry.coordinates_of([4])[0])
    pos.solve(start=q)
    assert abs(pos.q[1]) < 1.0                           # the 40 degrees are gone


def test_the_damping_can_be_measured_from_the_pose_the_solve_starts_in() -> None:
    """With an anchor, "the smallest articulation" is the smallest one *from where
    the model stands*. A session of drags is a sequence of solves, and each one
    after the first should keep the pose already reached: without this, taking hold
    of a second body springs the first one back to rest while you pull it."""
    deck = _deck()
    posed = _posed(deck, [0.0, 40.0])
    pos = TreePositioner(deck, free_root=False)
    pos.add_target(7, posed.geometry.coordinates_of([7])[0])
    pos.solve()
    q = pos.q.copy()

    pos.targets = []
    pos.add_target(4, deck.geometry.coordinates_of([4])[0])
    pos.anchor = q
    report = pos.solve(start=q)
    assert pos.q == pytest.approx(q, abs=1e-3)           # the knee stays bent
    assert report.residuals[4] < 1e-6                    # and the target is met


def test_an_anchor_of_the_wrong_length_is_refused() -> None:
    pos = TreePositioner(_deck(), free_root=False)
    pos.add_target(4, [1.0, 1.0, 0.0])
    pos.anchor = np.zeros(pos.kinematics.n_dof + 1)
    with pytest.raises(ValueError, match="anchor has 3 parameter"):
        pos.solve()


def test_applying_before_solving_is_refused() -> None:
    with pytest.raises(RuntimeError, match="call solve"):
        TreePositioner(_deck(), free_root=False).apply()


# -- the report -------------------------------------------------------------

def test_the_report_states_coverage_as_well_as_success() -> None:
    deck = _deck()
    posed = _posed(deck, [15.0, 0.0])
    pos = TreePositioner(deck, free_root=False, blend=False)
    report = pos.add_target(4, posed.geometry.coordinates_of([4])[0]).run()

    assert report.ok                                       # it hit the target
    assert not report.complete                             # but not everything moved
    why = [s.why for s in report.skipped]
    assert "carried by no assembly" in why
    assert "[" in report.summary() and "skipped" in report.summary()

    lines: list[str] = []
    assert report.warn(lines.append) is True
    assert lines[0] == report.summary()


def test_weights_decide_between_targets_that_disagree() -> None:
    deck = _deck()
    posed = _posed(deck, [40.0, 0.0])
    goal = posed.geometry.coordinates_of([4])[0]

    # two targets on the same node, pulling to different places; the heavier wins.
    pos = TreePositioner(deck, free_root=False)
    pos.add_target(4, goal, weight=1000.0)
    pos.add_target(4, [1.0, 1.0, 0.0], weight=1.0)         # the rest position
    report = pos.solve()
    assert report.angles[2][0] == pytest.approx(40.0, abs=0.1)


def test_the_model_scale_is_the_articulated_bounding_box() -> None:
    pos = TreePositioner(_deck(), free_root=False)
    # the owned nodes span (0,0,0) to (3,1,0)
    assert pos.model_scale() == pytest.approx(np.hypot(3.0, 1.0))


# -- the Jacobian ------------------------------------------------------------

def test_the_analytic_jacobian_matches_finite_differences() -> None:
    """The solve hands scipy a Jacobian it wrote down; if it is wrong, the solver
    still limps to an answer and nothing else notices. So check it against the
    residual it claims to differentiate -- with the root **translated as well as
    turned**, which is where getting the rotation's pivot wrong first shows up.
    """
    assemblies = (_assembly(1, "root", parts=(1,), children=((2, 0, 3, 312),))
                  + _assembly(2, "mid", parts=(2,), children=((3, 0, 5, -2, 6),))
                  + _assembly(3, "tip", parts=(3,)))
    pos = TreePositioner(_deck(assemblies))
    for node, goal in ((4, [0.4, 1.2, -0.3]), (7, [2.5, 0.9, 0.6]), (8, [3.1, 1.4, 0.2])):
        pos.add_target(node, goal)
    residual, jacobian = pos._residual_and_jacobian(*pos._resolve_targets())

    rng = np.random.default_rng(0)
    q = np.empty(pos.kinematics.n_dof)
    q[:3] = rng.uniform(-2.0, 2.0, 3)                     # the root has moved
    q[3:6] = rng.uniform(-30.0, 30.0, 3)                  # ...and turned
    q[6:] = rng.uniform(-40.0, 40.0, pos.kinematics.n_dof - 6)

    analytic = jacobian(q)
    step = 1e-6
    numeric = np.empty_like(analytic)
    for i in range(len(q)):
        up, down = q.copy(), q.copy()
        up[i] += step
        down[i] -= step
        numeric[:, i] = (residual(up) - residual(down)) / (2 * step)

    scale = np.maximum(np.abs(numeric).max(axis=0), 1e-12)
    assert (np.abs(analytic - numeric) / scale).max() < 1e-5


def test_nothing_is_reported_at_a_limit_when_there_are_none() -> None:
    deck = _deck(_CHAIN)
    pos = TreePositioner(deck, free_root=False, limits="none")
    posed = _posed(deck, [10.0, 0.0])
    report = pos.add_target(4, posed.geometry.coordinates_of([4])[0]).solve()
    assert report.at_limit == []                          # nothing is against a stop


# -- the reference table is looked into, so it has to be in order ------------

def _split_mesh() -> str:
    """The same mesh with its nodes in two ``*NODE`` cards, high ids first.

    What any deck with ``*INCLUDE`` looks like: the deck's node table is the
    cards concatenated, so it comes back in card order, which is not id order.
    """
    from tests.test_positioning_tree import _NODES, _SHELLS

    def card(ids):
        rows = "\n".join(f"{nid:8d}{_NODES[nid][0]:16.6f}{_NODES[nid][1]:16.6f}"
                         f"{_NODES[nid][2]:16.6f}" for nid in ids)
        return f"*NODE\n{rows}\n"

    high = [n for n in _NODES if n > 6]
    low = [n for n in _NODES if n <= 6]
    shells = "\n".join(f"{eid:8d}{pid:8d}" + "".join(f"{n:8d}" for n in conn)
                       for eid, (pid, conn) in _SHELLS.items())
    parts = "".join(f"*PART\npart {pid}\n{pid:10d}{1:10d}{1:10d}\n" for pid in (1, 2, 3, 9))
    return (f"*KEYWORD\n{card(high)}{card(low)}*ELEMENT_SHELL\n{shells}\n{parts}"
            f"*SECTION_SHELL\n{1:10d}{2:10d}\n{1.0:10.3f}\n"
            f"*MAT_ELASTIC\n{1:10d}{7.85e-9:10.3e}{210000.0:10.1f}{0.3:10.3f}\n")


def test_a_node_table_out_of_id_order_is_still_read() -> None:
    """The reference nodes are found with a binary search, so the snapshot has to
    be sorted. Unsorted, the search reports them absent -- or worse, hands back a
    neighbour's coordinates and solves for a posture nobody asked for."""
    deck = _deck(_CHAIN, mesh=_split_mesh())
    assert not (np.diff(deck.geometry.node_coordinate_table()[0]) > 0).all()

    # A node of the *first* card: that is where a binary search over the
    # concatenation walks off the end and calls it absent.
    posed = _posed(deck, [0.0, 30.0])
    pos = TreePositioner(deck, free_root=False)
    report = pos.add_target(8, posed.geometry.coordinates_of([8])[0]).run()

    assert report.ok
    assert round(float(report.angles[3][0]), 3) == 30.0
    assert np.allclose(deck.geometry.coordinates_of([8])[0],
                       posed.geometry.coordinates_of([8])[0])


def test_the_model_scale_is_read_from_an_unordered_table_too() -> None:
    """It is the same lookup, and it sets the damping: a scale that falls back to
    1.0 on a model in millimetres charges an angle a thousandth of what it should."""
    ordered = TreePositioner(_deck(_CHAIN), free_root=False)
    split = TreePositioner(_deck(_CHAIN, mesh=_split_mesh()), free_root=False)
    assert split.model_scale() == pytest.approx(ordered.model_scale())
    assert split.model_scale() > 1.0


def test_a_deck_with_a_tree_and_no_nodes_says_so_rather_than_raising() -> None:
    empty = ("*KEYWORD\n*PART\npart 1\n" f"{1:10d}{1:10d}{1:10d}\n"
             f"*SECTION_SHELL\n{1:10d}{2:10d}\n{1.0:10.3f}\n"
             f"*MAT_ELASTIC\n{1:10d}{7.85e-9:10.3e}{210000.0:10.1f}{0.3:10.3f}\n")
    deck = _deck(_CHAIN, mesh=empty)
    pos = TreePositioner(deck, free_root=False)
    with pytest.raises(KeyError, match="not in the deck"):
        pos.add_target(4, [0.0, 1.0, 0.0]).solve()
