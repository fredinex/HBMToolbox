"""The rigid-body solver on a hand-built mechanism -- no deck anywhere."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from HBMToolbox.Tools import rigidbody
from HBMToolbox.Tools.rigidbody import (
    Joint,
    Mechanism,
    RigidBodySolver,
    kabsch,
    transform_by_owner,
)

Z = [0.0, 0.0, 1.0]
TIP = [[2.0, 0.0, 0.0]]          # the end of a two-link arm of unit links


def _arm(limits=(-180.0, 180.0), **kwargs) -> Mechanism:
    """Body 1 (the base) -> body 2 (hinge at the origin) -> body 3 (hinge at x=1)."""
    kwargs.setdefault("free_root", False)
    return Mechanism([Joint.hinge(1, 2, [0, 0, 0], Z, limits=limits),
                      Joint.hinge(2, 3, [1, 0, 0], Z, limits=limits)], **kwargs)


def test_the_package_imports_no_deck_and_no_positioning() -> None:
    for path in Path(rigidbody.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.ImportFrom):
                names = [("." * node.level) + (node.module or "")]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                assert "DynaParser" not in name, (path.name, name)
                assert "positioning" not in name, (path.name, name)
                assert not name.startswith(".."), (path.name, name)


# -- the mechanism -------------------------------------------------------------

def test_a_mechanism_is_built_from_its_joints() -> None:
    arm = _arm()
    assert arm.roots == [1] and arm.order == [1, 2, 3]
    assert arm.parents == {2: 1, 3: 2, 1: None}
    assert arm.n_dof == 2 and arm.free_root is False
    assert arm.dof_names == ["body 2 hinge", "body 3 hinge"]
    assert arm.layout == [(2, 0), (3, 0)]
    assert arm.columns(3).tolist() == [1]
    assert {k: v.tolist() for k, v in arm.influence().items()} == {1: [], 2: [0], 3: [0, 1]}


def test_the_free_root_puts_six_parameters_first() -> None:
    arm = _arm(free_root=True)
    assert arm.n_dof == 8
    assert arm.dof_names[:3] == ["root Tx", "root Ty", "root Tz"]
    low, high = arm.bounds()
    assert np.isinf(low[:6]).all() and low[6] == -180.0 and high[7] == 180.0


def test_forward_kinematics_of_a_two_link_arm() -> None:
    arm = _arm()

    def tip(q1, q2):
        return arm.forward([q1, q2]).move(3, TIP)[0]

    assert np.allclose(tip(0, 0), [2, 0, 0])
    assert np.allclose(tip(90, 0), [0, 2, 0])
    assert np.allclose(tip(0, 90), [1, 1, 0])
    assert np.allclose(tip(90, 90), [-1, 1, 0])
    # the elbow at 30 degrees, the forearm turned back to the x direction
    assert np.allclose(tip(30, -30), [np.cos(np.radians(30)) + 1.0, np.sin(np.radians(30)), 0])


def test_forward_checks_the_length_of_q() -> None:
    with pytest.raises(ValueError, match="this mechanism has 2 dofs"):
        _arm().forward([0.0])


def test_a_free_root_moves_every_body() -> None:
    arm = _arm(free_root=True)
    q = arm.zeros()
    q[:3] = [1.0, 2.0, 3.0]
    assert np.allclose(arm.forward(q).move(3, TIP)[0], [3, 2, 3])
    q = arm.zeros()
    q[5] = 90.0                                  # about Z through the centre (origin)
    assert np.allclose(arm.forward(q).move(3, TIP)[0], [0, 2, 0])


def test_the_root_turns_about_the_centre() -> None:
    arm = Mechanism([Joint.hinge(1, 2, [0, 0, 0], Z)], centre=[1.0, 0.0, 0.0])
    q = arm.zeros()
    q[5] = 90.0
    assert np.allclose(arm.forward(q).move(2, [[2.0, 0.0, 0.0]])[0], [1, 1, 0])


def test_the_parameter_layout_follows_the_given_order() -> None:
    arm = Mechanism([Joint.hinge(1, 2, [0, 0, 0], Z), Joint.hinge(1, 3, [0, 0, 0], Z)],
                    order=[1, 3, 2], free_root=False)
    assert arm.layout == [(3, 0), (2, 0)]


def test_a_ball_joint_applies_its_angles_in_order() -> None:
    ball = Mechanism([Joint.ball(1, 2, [0, 0, 0])], free_root=False)
    assert ball.n_dof == 3
    moved = ball.forward([90.0, 90.0, 0.0]).move(2, [[0.0, 0.0, 1.0]])[0]
    # X by 90 takes z to -y... then the (turned) Y axis, which is the old Z
    expected = ball.joints[2].rotation([90.0, 90.0, 0.0]) @ [0.0, 0.0, 1.0]
    assert np.allclose(moved, expected)
    assert np.allclose(ball.zeros(), 0.0)


def test_a_joint_turns_about_a_frame_axis() -> None:
    joint = Joint.ball(1, 2, [0, 0, 0])
    angles = joint.turn(np.zeros(3), "Z", 30.0)
    assert np.allclose(joint.rotation(angles) @ [1.0, 0.0, 0.0],
                       [np.cos(np.radians(30)), np.sin(np.radians(30)), 0.0])
    with pytest.raises(ValueError, match="about must be"):
        joint.turn(np.zeros(3), "Z", 1.0, about="nope")


def test_turn_axes_follow_the_parent() -> None:
    arm = _arm()
    posture = arm.forward([90.0, 0.0])
    pivot, names, axes = arm.turn_axes(posture, 3)
    assert np.allclose(pivot, [0, 1, 0]) and names == ("hinge",)
    assert np.allclose(axes, [Z])


def test_a_locked_body_has_no_angle_and_pins_the_root() -> None:
    arm = _arm(free_root=True, locked={3})
    assert arm.locked == frozenset({3})
    assert arm.free_root is False                # the lock refused it
    assert arm.joints[3].n_dof == 0
    assert arm.n_dof == 1 and arm.dof_names == ["body 2 hinge"]
    assert any("body 3" in str(note) and "hinges above" in str(note)
               for note in arm.skipped)
    # the locked body is carried along, not articulated
    assert np.allclose(arm.forward([90.0]).move(3, TIP)[0], [0, 2, 0])


def test_a_lock_further_up_leaves_nothing_to_note() -> None:
    arm = _arm(locked={2})
    assert arm.n_dof == 1 and arm.skipped == []


def test_a_mechanism_must_be_a_tree() -> None:
    with pytest.raises(ValueError, match="two parents"):
        Mechanism([Joint.hinge(1, 3, [0, 0, 0], Z), Joint.hinge(2, 3, [0, 0, 0], Z)])
    with pytest.raises(ValueError, match="never placed"):
        Mechanism([Joint.hinge(2, 3, [0, 0, 0], Z), Joint.hinge(3, 2, [0, 0, 0], Z)])


# -- the Jacobian ----------------------------------------------------------------

def test_the_analytic_jacobian_matches_finite_differences() -> None:
    arm = Mechanism([Joint.ball(1, 2, [0, 0, 0]),
                     Joint.hinge(2, 3, [1, 0, 0], [0, 1, 0]),
                     Joint.hinge(2, 4, [0, 1, 0], [1, 0, 0])], centre=[0.5, 0.0, 0.0])
    rest = np.array([[2.0, 0.1, 0.0], [0.3, 1.5, 0.2], [1.0, 0.0, 0.5], [0.0, 0.0, 0.1]])
    owners = [3, 4, 2, 1]
    goal = rest + [[0.2, 0.1, 0.0], [0.0, -0.3, 0.1], [0.4, 0.4, 0.0], [0.1, 0.0, 0.0]]
    residual, jacobian = RigidBodySolver(arm).residual_and_jacobian(
        rest, owners, goal, weights=[1.0, 2.0, 0.5, 1.0])

    rng = np.random.default_rng(1)
    q = np.empty(arm.n_dof)
    q[:3] = rng.uniform(-1.0, 1.0, 3)            # the root has translated...
    q[3:] = rng.uniform(-40.0, 40.0, arm.n_dof - 3)     # ...and everything turned
    analytic = jacobian(q)
    numeric = np.empty_like(analytic)
    for i in range(len(q)):
        up, down = q.copy(), q.copy()
        up[i] += 1e-6
        down[i] -= 1e-6
        numeric[:, i] = (residual(up) - residual(down)) / 2e-6
    scale = np.maximum(np.abs(numeric).max(axis=0), 1e-12)
    assert (np.abs(analytic - numeric) / scale).max() < 1e-5


# -- the solve -------------------------------------------------------------------

def test_a_reachable_target_is_reached() -> None:
    arm = _arm()
    result = RigidBodySolver(arm).solve(TIP, [3], [[1.0, 1.0, 0.0]])
    assert result.ok and result.worst_residual < 1e-3
    assert np.allclose(result.posture.move(3, TIP)[0], [1, 1, 0], atol=1e-3)
    assert set(result.angles) == {2, 3} and result.at_limit == []
    assert result.nfev > 0 and len(result.residuals) == 1


def test_several_points_on_several_bodies() -> None:
    arm = _arm()
    truth = arm.forward([40.0, -25.0])
    rest = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.5, 0.1, 0.0]])
    owners = [2, 3, 3]
    goal = np.vstack([truth.move(o, p[None])[0] for o, p in zip(owners, rest, strict=True)])
    result = RigidBodySolver(arm).solve(rest, owners, goal)
    assert result.ok
    assert np.allclose(result.q, [40.0, -25.0], atol=0.05)


def test_stop_angles_hold_against_an_unreachable_target() -> None:
    arm = _arm(limits=(0.0, 45.0))
    result = RigidBodySolver(arm).solve(TIP, [3], [[0.0, 2.0, 0.0]])
    assert not result.ok and result.worst_residual > 0.1
    assert np.allclose(result.q, [45.0, 45.0], atol=1e-3)
    assert result.at_limit == ["body 2 hinge (+45 deg)", "body 3 hinge (+45 deg)"]
    assert (result.q <= 45.0 + 1e-9).all() and (result.q >= 0.0 - 1e-9).all()


def test_a_stop_at_exactly_zero_does_not_stall_the_reference_start() -> None:
    # scipy sizes the first trust radius from the start's norm; the zero start on a
    # bound used to get 1e-10 and stop after two evaluations.
    arm = _arm(limits=(0.0, 150.0))
    result = RigidBodySolver(arm).solve([[2.0, 0.0, 0.0]], [3], [[1.0, 1.0, 0.0]])
    assert result.ok
    assert np.allclose(result.q, [0.0, 90.0], atol=0.05)


def test_a_second_joint_limited_to_45_reaches_a_target_from_zero() -> None:
    arm = _arm(limits=(0.0, 45.0))
    truth = arm.forward([20.0, 30.0])
    goal = truth.move(3, np.array([[2.0, 0.0, 0.0]]))
    result = RigidBodySolver(arm).solve([[2.0, 0.0, 0.0]], [3], goal)
    assert result.ok
    assert np.allclose(result.q, [20.0, 30.0], atol=0.05)


@pytest.mark.parametrize("start", [[1e-6, 1e-6], [0.0, 1e-9], [3.0, 4.0], [60.0, 10.0]])
def test_any_start_converges_on_a_one_sided_range(start) -> None:
    arm = _arm(limits=(0.0, 150.0))
    result = RigidBodySolver(arm).solve([[2.0, 0.0, 0.0]], [3], [[1.0, 1.0, 0.0]],
                                        start=start)
    assert result.ok
    assert np.allclose(result.q, [0.0, 90.0], atol=0.05)
    assert (result.q >= 0.0).all() and (result.q <= 150.0).all()


def test_a_free_root_reaches_what_a_pinned_one_cannot() -> None:
    goal = [[5.0, 5.0, 5.0]]
    pinned = Mechanism([Joint.hinge(1, 2, [0, 0, 0], Z)], free_root=False)
    free = Mechanism([Joint.hinge(1, 2, [0, 0, 0], Z)], free_root=True)
    assert not RigidBodySolver(pinned).solve([[1.0, 0.0, 0.0]], [2], goal).ok
    assert RigidBodySolver(free).solve([[1.0, 0.0, 0.0]], [2], goal).ok


def test_a_locked_body_stays_articulated_as_it_was() -> None:
    arm = _arm(locked={3})
    result = RigidBodySolver(arm).solve(TIP, [3], [[0.0, 2.0, 0.0]])
    assert result.ok and np.allclose(result.q, [90.0], atol=1e-2)
    assert 3 not in result.angles


def test_a_start_continues_from_a_pose_and_leaves_the_root_alone() -> None:
    mech = Mechanism([Joint.hinge(1, 2, [0, 0, 0], Z)], free_root=True)
    solver = RigidBodySolver(mech)
    rest = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 0.5]])
    goal = rest + [3.0, 0.0, 0.0]
    solver.solve(rest, [2, 2, 2], goal)
    fitted = mech._root_base[1].copy()                   # what the pre-fit set
    assert np.linalg.norm(fitted) > 0.0

    mech.set_root_base(np.eye(3), np.zeros(3))
    warm = solver.solve(rest, [2, 2, 2], goal, start=np.zeros(mech.n_dof))
    assert np.allclose(mech._root_base[1], 0.0)          # no pre-fit with a start
    assert warm.ok


def test_the_anchor_keeps_the_joints_nothing_pulls_on() -> None:
    arm = Mechanism([Joint.hinge(1, 2, [0, 0, 0], Z), Joint.hinge(1, 3, [0, 0, 0], Z)],
                    free_root=False)
    solver = RigidBodySolver(arm, damping=1e-2)
    start = np.array([0.0, 20.0])                        # body 3 was posed earlier
    rest, goal = [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]

    forgotten = solver.solve(rest, [2], goal, start=start)
    kept = solver.solve(rest, [2], goal, start=start, anchor=start)
    assert abs(forgotten.q[1]) < 1.0                     # damping pulled it to rest
    assert kept.q[1] == pytest.approx(20.0, abs=1e-6)
    assert kept.ok and kept.q[0] == pytest.approx(90.0, abs=0.1)
    with pytest.raises(ValueError, match="anchor has 1 parameter"):
        solver.solve(rest, [2], goal, anchor=[0.0])


def test_the_damping_prefers_the_smaller_articulation() -> None:
    # two hinges at one pivot: any split of 90 degrees reaches the goal; the damping
    # picks the even one at the same total
    arm = Mechanism([Joint.hinge(1, 2, [0, 0, 0], Z), Joint.hinge(2, 3, [0, 0, 0], Z)],
                    free_root=False)
    result = RigidBodySolver(arm).solve([[1.0, 0.0, 0.0]], [3], [[0.0, 1.0, 0.0]])
    assert result.ok and result.q.sum() == pytest.approx(90.0, abs=0.05)
    assert result.q[0] == pytest.approx(result.q[1], abs=0.5)


def test_the_kabsch_fit_recovers_a_rigid_motion() -> None:
    rng = np.random.default_rng(3)
    points = rng.normal(size=(12, 3))
    turn = Joint.hinge(0, 1, [0, 0, 0], [1.0, 2.0, 0.5]).axes[0]
    angle = np.radians(70.0)
    skew = np.array([[0, -turn[2], turn[1]], [turn[2], 0, -turn[0]], [-turn[1], turn[0], 0]])
    rotation = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew
    moved = points @ rotation.T + [1.0, -2.0, 0.5]
    matrix, offset = kabsch(points, moved)
    assert np.allclose(matrix, rotation) and np.allclose(offset, [1.0, -2.0, 0.5])
    assert np.isclose(np.linalg.det(matrix), 1.0)


def test_the_prefit_lets_the_root_take_a_large_turn() -> None:
    mech = Mechanism([Joint.hinge(1, 2, [0, 0, 0], Z)], free_root=True)
    rest = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    goal = rest[:, [1, 2, 0]] + [2.0, 0.0, 0.0]          # a 120-degree turn about (1,1,1)
    result = RigidBodySolver(mech).solve(rest, [2] * 4, goal)
    assert result.ok
    assert not np.allclose(mech._root_base[0], np.eye(3))


def test_bad_inputs_are_refused() -> None:
    solver = RigidBodySolver(_arm())
    with pytest.raises(ValueError, match="no points"):
        solver.solve(np.empty((0, 3)), [], np.empty((0, 3)))
    with pytest.raises(ValueError, match="not bodies"):
        solver.solve(TIP, [9], TIP)
    with pytest.raises(ValueError, match="owned by no body"):
        solver.solve(TIP, [0], TIP)
    with pytest.raises(ValueError, match="weight is 0"):
        solver.solve(TIP, [3], TIP, weights=[0.0])
    with pytest.raises(ValueError, match="same length"):
        solver.solve(TIP, [3, 3], TIP)
    pinned = Mechanism([Joint.hinge(1, 2, [0, 0, 0], Z)], free_root=False, locked={2})
    with pytest.raises(ValueError, match="no free degree of freedom"):
        RigidBodySolver(pinned).solve(TIP, [2], TIP)


def test_the_exact_trust_region_solver_agrees() -> None:
    goal = [[1.0, 1.0, 0.0]]
    lsmr = RigidBodySolver(_arm(), tr_solver="lsmr").solve(TIP, [3], goal)
    exact = RigidBodySolver(_arm(), tr_solver="exact").solve(TIP, [3], goal)
    assert lsmr.ok and exact.ok


# -- moving arrays ---------------------------------------------------------------

@pytest.mark.parametrize("owners", [
    [1, 1, 2, 2, 3, 3],                                   # grouped: slices
    [1, 2, 3, 1, 2, 3, 3, 2, 1, 3, 2, 1] * 3,             # interleaved: gather
])
def test_points_are_moved_by_their_owner(owners) -> None:
    arm = _arm()
    posture = arm.forward([30.0, 50.0])
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(len(owners), 3))
    expected = np.vstack([posture.move(o, p[None])[0] for o, p in zip(owners, xyz, strict=True)])
    assert np.allclose(transform_by_owner(posture, np.array(owners), xyz), expected)


def test_an_order_that_puts_a_child_before_its_parent_is_refused() -> None:
    """forward() would place the child on a parent not yet placed -- the identity
    -- and say nothing: refused when the mechanism is built."""
    joints = [Joint.hinge(1, 2, [0, 0, 0], Z), Joint.hinge(2, 3, [1, 0, 0], Z)]
    with pytest.raises(ValueError, match="before its parent"):
        Mechanism(joints, roots=[1], order=[1, 3, 2])
    assert Mechanism(joints, roots=[1], order=[1, 2, 3]).order == [1, 2, 3]


def test_label_zero_is_refused_as_a_body() -> None:
    with pytest.raises(ValueError, match="as a whole"):
        Mechanism([Joint.hinge(0, 1, [0, 0, 0], Z)])


def test_a_start_away_from_the_origin_costs_no_extra_evaluation() -> None:
    """The first-trust-radius guard needs the gradient only for a start close to
    the origin; a start of zeros, or a drag frame carrying on from a pose, pays
    nothing for it."""
    low, high = np.array([0.0, 0.0]), np.array([150.0, 150.0])

    def never(_q):
        raise AssertionError("evaluated")

    for start in ([30.0, 40.0], [149.0, 1.0]):
        shift = RigidBodySolver._trust_shift(np.array(start), low, high, never, never)
        assert not shift.any()
    shift = RigidBodySolver._trust_shift(np.zeros(2), low - 10.0, high, never, never)
    assert not shift.any()                           # zeros, off the stops
    residual, jacobian = RigidBodySolver(_arm(limits=(0.0, 150.0))).residual_and_jacobian(
        TIP, [3], [[1.0, 1.0, 0.0]])
    shift = RigidBodySolver._trust_shift(np.array([1e-6, 0.0]), low, high,
                                         residual, jacobian)
    assert shift.any()                               # the near start is moved
