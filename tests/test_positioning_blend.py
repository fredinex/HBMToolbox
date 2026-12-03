"""Carrying what the assemblies do not (Tools.positioning.apply).

The rigid pass moves an assembly's own nodes and nothing else, which tears the mesh
at every hinge. These check the other half: that the kriging blend carries the
in-between nodes, that it reproduces the rigid motion where a body is, and that it
never disturbs a node an assembly owns.
"""

from __future__ import annotations

import numpy as np
from HBMToolbox import DynaParser
from HBMToolbox.Tools.positioning import (
    AssemblyTree,
    Kinematics,
    move_rigid,
    spread_sample,
)
from HBMToolbox.Tools.positioning.apply import (
    blend_unowned,
    move,
    owned_coordinates,
)
from tests.test_positioning_tree import _assembly, _tree

# Two rigid blocks with a bridge of flesh between them:
#   part 1 (assembly 1): nodes 1-4, x in [0, 1]
#   part 2 (assembly 2): nodes 5-8, x in [2, 3], hinged at node 5 (2, 0, 0)
#   part 3 (no assembly): nodes 3,4 and 5,6 are shared, 9-12 sit between at x = 1.5
_NODES = {1: (0.0, 0.0, 0.0), 2: (0.0, 1.0, 0.0), 3: (1.0, 0.0, 0.0), 4: (1.0, 1.0, 0.0),
          5: (2.0, 0.0, 0.0), 6: (2.0, 1.0, 0.0), 7: (3.0, 0.0, 0.0), 8: (3.0, 1.0, 0.0),
          9: (1.5, 0.0, 0.0), 10: (1.5, 1.0, 0.0),
          11: (1.9, 0.0, 0.0), 12: (1.9, 1.0, 0.0)}
_SHELLS = {1: (1, (1, 3, 4, 2)), 2: (2, (5, 7, 8, 6)),
           3: (3, (3, 9, 10, 4)), 4: (3, (9, 11, 12, 10)), 5: (3, (11, 5, 6, 12))}


def _bridge_mesh() -> str:
    nodes = "\n".join(f"{nid:8d}{x:16.6f}{y:16.6f}{z:16.6f}"
                      for nid, (x, y, z) in _NODES.items())
    shells = "\n".join(f"{eid:8d}{pid:8d}" + "".join(f"{n:8d}" for n in conn)
                       for eid, (pid, conn) in _SHELLS.items())
    parts = "".join(f"*PART\npart {pid}\n{pid:10d}{1:10d}{1:10d}\n" for pid in (1, 2, 3))
    return (f"*KEYWORD\n*NODE\n{nodes}\n*ELEMENT_SHELL\n{shells}\n{parts}"
            f"*SECTION_SHELL\n{1:10d}{2:10d}\n{1.0:10.3f}\n"
            f"*MAT_ELASTIC\n{1:10d}{7.85e-9:10.3e}{210000.0:10.1f}{0.3:10.3f}\n")


_TWO_BLOCKS = (_assembly(1, "Lower", parts=(1,), children=((2, 0, 5, 3),))
               + _assembly(2, "Upper", parts=(2,)))


def _setup(angle: float):
    """The bridge model, posed by ``angle`` degrees at the hinge; returns the pieces."""
    deck = DynaParser.read_string(_tree(_TWO_BLOCKS, mesh=_bridge_mesh()))
    tree = AssemblyTree(deck)
    kinematics = Kinematics(tree, free_root=False)
    return deck, tree, kinematics.forward([angle])


def test_the_rigid_pass_alone_leaves_the_bridge_behind() -> None:
    deck, tree, posture = _setup(90.0)
    assert tree.unowned_nodes().tolist() == [9, 10, 11, 12]

    move_rigid(deck, tree, posture)
    # node 7 (3,0,0) turned about (2,0,0) to (2,1,0); the bridge did not move at all
    assert np.allclose(deck.geometry.coordinates_of([7])[0], [2.0, 1.0, 0.0])
    assert deck.geometry.coordinates_of([11])[0].tolist() == [1.9, 0.0, 0.0]


def test_the_blend_carries_the_bridge_instead_of_leaving_it_behind() -> None:
    deck, tree, posture = _setup(90.0)
    before = deck.geometry.coordinates_of([9, 10, 11, 12])
    rigid, blended = move(deck, tree, posture)
    assert (rigid, blended) == (8, 4)

    displacement = deck.geometry.coordinates_of([9, 10, 11, 12]) - before
    assert (np.linalg.norm(displacement, axis=1) > 0.0).all()
    # and it does not overshoot: nothing moves further than the block it follows.
    # (These four sit close to the hinge at (2,0,0), which barely moves, so the
    # honest statement about them is that they moved and stayed bounded.)
    furthest = np.linalg.norm(posture.move(2, [[3.0, 1.0, 0.0]])[0] - [3.0, 1.0, 0.0])
    assert np.linalg.norm(displacement, axis=1).max() < furthest


def test_a_node_hugging_a_block_follows_that_block() -> None:
    # the attachment property: an unowned node right against an assembly, far from
    # the hinge, must move very nearly as that assembly does -- otherwise the flesh
    # would shear off the bone it lies on.
    hugging = f"{13:8d}{2.99:16.6f}{0.5:16.6f}{0.0:16.6f}\n"
    mesh = _bridge_mesh().replace("*ELEMENT_SHELL", hugging + "*ELEMENT_SHELL", 1)
    deck = DynaParser.read_string(_tree(_TWO_BLOCKS, mesh=mesh))
    tree = AssemblyTree(deck)
    posture = Kinematics(tree, free_root=False).forward([90.0])

    rigid = posture.move(2, [[2.99, 0.5, 0.0]])[0]
    move(deck, tree, posture)
    landed = deck.geometry.coordinates_of([13])[0]

    travelled = np.linalg.norm(rigid - [2.99, 0.5, 0.0])
    assert np.linalg.norm(landed - rigid) < 0.1 * travelled


def test_the_blend_reproduces_a_rigid_body_it_sits_on() -> None:
    # a whole-body move: every control point says the same thing, so the field must
    # hand the unowned nodes exactly that motion, wherever they are.
    deck = DynaParser.read_string(_tree(_TWO_BLOCKS, mesh=_bridge_mesh()))
    tree = AssemblyTree(deck)
    kinematics = Kinematics(tree, free_root=True)
    q = np.zeros(kinematics.n_dof)
    q[:3] = [5.0, -2.0, 1.0]
    posture = kinematics.forward(q)

    before = deck.geometry.coordinates_of([9, 10, 11, 12])
    move(deck, tree, posture)
    after = deck.geometry.coordinates_of([9, 10, 11, 12])
    assert np.allclose(after - before, [5.0, -2.0, 1.0], atol=1e-8)


def test_the_blend_does_not_disturb_a_node_an_assembly_owns() -> None:
    deck, tree, posture = _setup(60.0)
    rigid_only = DynaParser.read_string(deck.write_string())
    move_rigid(rigid_only, AssemblyTree(rigid_only), posture)

    move(deck, tree, posture)
    owned = tree.owned_nodes()
    assert np.allclose(deck.geometry.coordinates_of(owned),
                       rigid_only.geometry.coordinates_of(owned), atol=1e-12)


def test_blending_is_skipped_when_every_node_is_carried() -> None:
    # both parts belong to an assembly and there is no bridge: nothing left to blend
    deck = DynaParser.read_string(_tree(
        _assembly(1, "Lower", parts=(1,), children=((2, 0, 5, 3),))
        + _assembly(2, "Upper", parts=(2, 3)), mesh=_bridge_mesh()))
    tree = AssemblyTree(deck)
    posture = Kinematics(tree, free_root=False).forward([30.0])
    assert not len(tree.unowned_nodes())
    assert move(deck, tree, posture)[1] == 0
    assert blend_unowned(deck, tree, posture) == 0


def test_decimating_the_control_set_still_reproduces_a_rigid_move() -> None:
    deck = DynaParser.read_string(_tree(_TWO_BLOCKS, mesh=_bridge_mesh()))
    tree = AssemblyTree(deck)
    kinematics = Kinematics(tree, free_root=True)
    q = np.zeros(kinematics.n_dof)
    q[0] = 7.0
    before = deck.geometry.coordinates_of([9, 10, 11, 12])
    move(deck, tree, kinematics.forward(q), decimate=1e-6)
    after = deck.geometry.coordinates_of([9, 10, 11, 12])
    assert np.allclose(after - before, [7.0, 0.0, 0.0], atol=1e-6)


# -- the control-point sample -----------------------------------------------

def test_spread_sample_keeps_everything_when_it_is_small_enough() -> None:
    xyz = np.random.default_rng(0).random((10, 3))
    assert spread_sample(xyz, 200).tolist() == list(range(10))


def test_spread_sample_thins_a_dense_cloud_and_spreads_it() -> None:
    grid = np.mgrid[0:10, 0:10, 0:10].reshape(3, -1).T.astype(float)
    keep = spread_sample(grid, 27)
    assert len(keep) <= 27
    picked = grid[keep]
    # it reaches into the far corners rather than clustering at one end
    assert picked.min(axis=0).max() <= 1.0 and picked.max(axis=0).min() >= 6.0
    assert spread_sample(grid, 27).tolist() == keep.tolist()      # deterministic


def test_spread_sample_survives_a_flat_body() -> None:
    flat = np.column_stack([np.linspace(0, 1, 50), np.zeros(50), np.zeros(50)])
    keep = spread_sample(flat, 8)
    assert 0 < len(keep) <= 8


# -- the quality gate -------------------------------------------------------

def test_the_quality_check_is_run_on_request() -> None:
    from HBMToolbox.Tools import TreePositioner

    deck = DynaParser.read_string(_tree(_TWO_BLOCKS, mesh=_bridge_mesh()))
    reference = DynaParser.read_string(_tree(_TWO_BLOCKS, mesh=_bridge_mesh()))
    tree = AssemblyTree(reference)
    posture = Kinematics(tree, free_root=False).forward([20.0])
    move_rigid(reference, tree, posture)

    pos = TreePositioner(deck, free_root=False, check_quality=True)
    report = pos.add_target(7, reference.geometry.coordinates_of([7])[0]).run()
    assert report.quality is not None
    assert "shell" in report.quality.summary()


def test_asking_for_no_control_points_is_refused() -> None:
    # returning everything would be the opposite of what was asked, and on a body
    # it is every node of every assembly in one dense solve
    import pytest
    with pytest.raises(ValueError, match="at least 1 point"):
        spread_sample(np.random.default_rng(0).random((100, 3)), 0)


# -- the two forms of the rigid pass, and the blend asked twice ---------------

def test_the_owned_nodes_move_the_same_however_the_ids_are_ordered() -> None:
    """The rigid pass walks contiguous runs of one owner where the ids are grouped
    -- which they are in every model anyone writes -- and gathers every row's
    transform at once where they are not. The answer is the same either way; only
    the run form's Python loop is not worth taking when there is a run per node."""
    from HBMToolbox.Tools.positioning import transform_by_owner

    deck = DynaParser.read_string(_tree(_TWO_BLOCKS, mesh=_bridge_mesh()))
    tree = AssemblyTree(deck)
    posture = Kinematics(tree, free_root=False).forward([25.0])
    ids, owners, xyz = owned_coordinates(deck, tree)
    assert 1 + int((owners[1:] != owners[:-1]).sum()) < len(owners)   # grouped

    grouped = transform_by_owner(posture, owners, xyz)
    shuffle = np.argsort(-np.arange(len(owners)) % 2, kind="stable")  # interleave them
    mixed = transform_by_owner(posture, owners[shuffle], xyz[shuffle])
    assert np.allclose(mixed, grouped[shuffle])

    one_at_a_time = np.stack([posture.move(int(label), row[None])[0]
                              for label, row in zip(owners, xyz, strict=True)])
    assert np.allclose(grouped, one_at_a_time)


def test_a_blend_asked_twice_answers_as_two_fresh_ones_would() -> None:
    """The control points are where the sampled nodes *are*, so the dual system is
    the same for every posture over the same tree and is factorised once. Held, a
    second posture is a back-substitution -- and must be the same answer."""
    from HBMToolbox.Tools.positioning import UnownedBlend

    kept = DynaParser.read_string(_tree(_TWO_BLOCKS, mesh=_bridge_mesh()))
    tree = AssemblyTree(kept)
    kinematics = Kinematics(tree, free_root=False)
    ids, owners, rest = owned_coordinates(kept, tree)
    by_label = {int(label): rest[owners == label] for label in np.unique(owners)}
    carrier = UnownedBlend(kept, tree, rest=by_label)
    assert len(carrier) == len(ids)                   # a small model: every node drives

    unowned = tree.unowned_nodes()
    at_rest = kept.geometry.coordinates_of(unowned).copy()
    for angle in (10.0, -35.0, 5.0):
        posture = kinematics.forward([angle])
        fresh = DynaParser.read_string(_tree(_TWO_BLOCKS, mesh=_bridge_mesh()))
        assert blend_unowned(fresh, AssemblyTree(fresh), posture) == len(unowned)
        # the field maps rest to posture, so what it is applied to has to be rest
        kept.geometry.overlay(unowned, at_rest)
        assert carrier.carry(posture) == len(unowned)
        assert np.allclose(kept.geometry.coordinates_of(unowned),
                           fresh.geometry.coordinates_of(unowned))


def test_the_blend_can_measure_through_the_mesh_instead_of_across_it() -> None:
    """``distance='edge_graph'`` carries the bridge as the straight-line kernel does
    -- and reproduces the rigid motion where the field sits on a body, which is the
    property the whole blend rests on."""
    deck, tree, posture = _setup(40.0)
    moved, blended = move(deck, tree, posture, distance="edge_graph")
    assert (moved, blended) == (8, 4)
    # node 11 (1.9, 0, 0) sits against the upper block; it must follow it
    assert np.allclose(deck.geometry.coordinates_of([11])[0],
                       posture.move(2, np.array([[1.9, 0.0, 0.0]]))[0], atol=0.05)
    # ...and node 9, out in the flesh, moved but not all the way there
    assert not np.allclose(deck.geometry.coordinates_of([9])[0], [1.5, 0.0, 0.0])


def test_the_edge_graph_blend_reads_the_same_however_late_it_is_built() -> None:
    """The edge graph is weighed by coordinates, so a blend built *after* the rigid
    pass -- which is when an interactive drag builds one -- has to be told where its
    control points were measured, or it builds the graph on the moved mesh and
    attaches every control point to whichever node has drifted nearest."""
    from HBMToolbox.Tools.positioning import UnownedBlend

    # The truth: a blend over a deck that never moves at all, so the graph could
    # only ever have been weighed at rest.
    early_deck, tree, posture = _setup(40.0)
    unowned = tree.unowned_nodes()
    assert blend_unowned(early_deck, tree, posture,
                         distance="edge_graph") == len(unowned)

    late_deck, late_tree, _posture = _setup(40.0)
    _ids, owners, rest = owned_coordinates(late_deck, late_tree)
    by_label = {int(label): rest[owners == label] for label in np.unique(owners)}
    move_rigid(late_deck, late_tree, posture)
    late = UnownedBlend(late_deck, late_tree, rest=by_label, distance="edge_graph")
    assert late.carry(posture) == len(unowned)

    assert np.allclose(late_deck.geometry.coordinates_of(unowned)[0],
                       early_deck.geometry.coordinates_of(unowned)[0], atol=1e-9)


def test_the_edge_graph_blend_spans_every_part_by_default() -> None:
    """The control points are on the assemblies and the field is evaluated on the
    flesh between them, so a graph over the morphed parts alone would not connect
    the two: the default is the whole model."""
    from HBMToolbox.Tools.positioning import UnownedBlend

    deck, tree, _posture = _setup(40.0)
    carrier = UnownedBlend(deck, tree, distance="edge_graph")
    assert carrier._interpolator._distance_name == "edge_graph"
    assert carrier._interpolator._distance_parts == [1, 2, 3]
    assert UnownedBlend(deck, tree)._interpolator._distance_name == "euclidean"


def test_the_edge_graph_blend_survives_a_model_that_is_not_one_piece() -> None:
    """A body model's mesh is rarely one piece -- flesh is tied to bone rather than
    sharing its nodes, and every example model shipped here comes apart into 2 to 18
    edge-connected components. The blend is driven from the assemblies and evaluated
    on the flesh between them, so a pair in two different pieces is the ordinary
    case; it is measured by the straight line rather than ending the blend."""
    from HBMToolbox.Tools import edge_graph_components

    # the bridge model plus an island of flesh that shares no node with it
    nodes = dict(_NODES) | {13: (10.0, 0.0, 0.0), 14: (10.0, 1.0, 0.0),
                            15: (11.0, 0.0, 0.0), 16: (11.0, 1.0, 0.0)}
    shells = dict(_SHELLS) | {6: (4, (13, 15, 16, 14))}
    node_text = "\n".join(f"{nid:8d}{x:16.6f}{y:16.6f}{z:16.6f}"
                           for nid, (x, y, z) in nodes.items())
    shell_text = "\n".join(f"{eid:8d}{pid:8d}" + "".join(f"{n:8d}" for n in conn)
                            for eid, (pid, conn) in shells.items())
    parts = "".join(f"*PART\npart {pid}\n{pid:10d}{1:10d}{1:10d}\n"
                    for pid in (1, 2, 3, 4))
    mesh = (f"*KEYWORD\n*NODE\n{node_text}\n*ELEMENT_SHELL\n{shell_text}\n{parts}"
            f"*SECTION_SHELL\n{1:10d}{2:10d}\n{1.0:10.3f}\n"
            f"*MAT_ELASTIC\n{1:10d}{7.85e-9:10.3e}{210000.0:10.1f}{0.3:10.3f}\n")

    deck = DynaParser.read_string(_tree(_TWO_BLOCKS, mesh=mesh))
    tree = AssemblyTree(deck)
    posture = Kinematics(tree, free_root=False).forward([40.0])

    assert len(edge_graph_components(deck)) == 2        # the model really is in two
    unowned = tree.unowned_nodes()
    assert blend_unowned(deck, tree, posture, distance="edge_graph") == len(unowned)
    assert np.isfinite(deck.geometry.coordinates_of(unowned)).all()
