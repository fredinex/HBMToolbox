"""Moving the bones (Tools.positioning.bones) on the synthetic knee (tests/_anatomy_model.py)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools.positioning import (
    AnatomySpec,
    AssemblyTree,
    Kinematics,
    attach_tree,
    bone_transform,
    discover,
    parse_pose,
    pose_bones,
)
from HBMToolbox.Tools.rigidbody.mechanism import rotation_matrix

sys.path.insert(0, str(Path(__file__).parent))
import _anatomy_model as M  # noqa: E402

PIVOT = np.array([7.0, 0.0, 1.0])
AXIS = np.array([0.0, -1.0, 0.0])                       # node_a - node_b of the knee hinge


@pytest.fixture
def tree_file(tmp_path):
    path = tmp_path / "tree.key"
    path.write_text(M.tree_text())
    return path


def _deck(tree_file, *, tree: bool = True):
    deck = DynaParser.read_string(M.build_model(patella=True))
    if tree:
        attach_tree(deck, tree_file)
    return deck


def _spec(pose=None, followers=None, **extra) -> AnatomySpec:
    d = copy.deepcopy(M.SPEC_PATELLA)
    if pose is not None:
        d["pose"] = pose
    if followers is not None:
        d["follower"] = followers
    d.update(extra)
    return AnatomySpec.from_dict(d)


def _xyz(deck, ids):
    return deck.geometry.coordinates_of(np.asarray(ids, dtype=np.int64))


def _kin(tree_file):
    deck = _deck(tree_file)
    tree = AssemblyTree(deck)
    return tree, Kinematics(tree)


# -- attach_tree ---------------------------------------------------------------------

def test_attach_tree_adds_the_tree(tree_file) -> None:
    deck = DynaParser.read_string(M.build_model(patella=True))
    assert not deck.have_primer_treefile()
    attach_tree(deck, tree_file)
    tree = AssemblyTree(deck)
    assert sorted(tree.assemblies) == [1, 2, 3] and tree.roots == [1]
    assert tree.parent(2) == 1 and tree.parent(3) == 1
    assert "*DUMMY_START" in deck.write_string()


def test_attach_tree_refuses_a_second_tree_and_bad_files(tree_file, tmp_path) -> None:
    deck = _deck(tree_file)
    with pytest.raises(ValueError, match="already carries"):
        attach_tree(deck, tree_file)
    bare = DynaParser.read_string(M.build_model(patella=True))
    with pytest.raises(FileNotFoundError):
        attach_tree(bare, tmp_path / "missing.key")
    empty = tmp_path / "empty.key"
    empty.write_text("*KEYWORD\n*END\n")
    with pytest.raises(ValueError, match="no PRIMER tree"):
        attach_tree(bare, empty)


def test_spec_follower_section_is_validated() -> None:
    spec = _spec(followers=[{"assembly": "Patella", "keep_length": 13}])
    assert spec.followers == [{"assembly": "Patella", "keep_length": 13}]
    with pytest.raises(ValueError, match="missing"):
        _spec(followers=[{"assembly": "Patella"}])
    with pytest.raises(ValueError, match="unknown key"):
        _spec(followers=[{"assembly": 3, "keep_length": 13, "x": 1}])
    with pytest.raises(ValueError, match="array of tables"):
        _spec(followers={"assembly": 3})


# -- pose parsing --------------------------------------------------------------------

def test_pose_keys_by_title_label_and_value_shapes(tree_file) -> None:
    tree, kin = _kin(tree_file)
    col = int(kin.columns(2)[0])
    for pose in ({"Tibia": 30}, {"tibia": 30.0}, {2: 30}, {"2": 30}, {"Tibia": {"hinge": 30}},
                 {"Tibia": {"HINGE": 30}}):
        q, warn = parse_pose(kin, tree, pose)
        assert q[col] == 30.0 and np.count_nonzero(q) == 1 and not warn
    q, _ = parse_pose(kin, tree, None)
    assert not q.any() and len(q) == kin.n_dof


def test_pose_errors_name_the_options(tree_file) -> None:
    tree, kin = _kin(tree_file)
    with pytest.raises(ValueError, match="no assembly titled 'Hip'.*Tibia"):
        parse_pose(kin, tree, {"Hip": 10})
    with pytest.raises(ValueError, match="no assembly with label 9"):
        parse_pose(kin, tree, {9: 10})
    with pytest.raises(ValueError, match=r"no dof 'X'.*\['hinge'\]"):
        parse_pose(kin, tree, {"Tibia": {"X": 10}})
    with pytest.raises(ValueError, match="no free angle"):
        parse_pose(kin, tree, {"Femur": 10})
    with pytest.raises(ValueError, match="angle in degrees"):
        parse_pose(kin, tree, {"Tibia": "ten"})
    with pytest.raises(ValueError, match="listed twice"):
        parse_pose(kin, tree, {"Tibia": 1, 2: 2})


def test_number_for_a_multi_dof_joint_is_refused(tmp_path) -> None:
    from tests.test_positioning_tree import _assembly
    text = ("*DUMMY_START\n         1Leg\n*H_POINT\n" + f"{0.0:10.1f}" * 3 + "\n"
            + _assembly(1, "Femur", parts=(1, 2), children=((2, 0, 95001, 123),))
            + _assembly(2, "Tibia", parts=(3, 4)) + "*DUMMY_END\n")
    f = tmp_path / "ball.key"
    f.write_text(text)
    deck = DynaParser.read_string(M.build_model(patella=True))
    attach_tree(deck, f)
    tree = AssemblyTree(deck)
    kin = Kinematics(tree)
    with pytest.raises(ValueError, match=r"3 dofs \['X', 'Y', 'Z'\]"):
        parse_pose(kin, tree, {"Tibia": 10})
    q, _ = parse_pose(kin, tree, {"Tibia": {"y": 5, "Z": -2}})
    assert q[kin.columns(2)].tolist() == [0.0, 5.0, -2.0]


def test_out_of_bounds_angle_is_kept_and_warned(tree_file) -> None:
    tree, kin = _kin(tree_file)
    kin.joints[2].limits[0] = (-10.0, 20.0)
    q, warn = parse_pose(kin, tree, {"Tibia": 35})
    assert q[kin.columns(2)[0]] == 35.0
    assert len(warn) == 1 and "outside its bounds" in warn[0].why


# -- the bones move ---------------------------------------------------------------------

def test_tibia_turns_about_the_knee_axis_and_soft_tissue_stays(tree_file) -> None:
    deck = _deck(tree_file)
    an = discover(deck, _spec())
    soft = sorted({n for p in (10, 11, 12, 13, 14, 15, 16, 20, 40, 41)
                   for n in deck.graph.part_node_pairs([p])[0]})
    soft_bone_shared = {n for n in soft if n in set(deck.graph.part_node_pairs([3, 4, 1, 2])[0])}
    soft = [n for n in soft if n not in soft_bone_shared]
    before = _xyz(deck, soft)
    tibia_before = _xyz(deck, [M.nid(12, 0, 1), M.nid(9, 1, 0)])
    femur_before = _xyz(deck, [M.nid(3, 0, 1)])

    bp = pose_bones(deck, an, _spec(pose={"Tibia": 40}))

    R = rotation_matrix(AXIS, np.deg2rad(40.0))
    expected = (tibia_before - PIVOT) @ R.T + PIVOT
    np.testing.assert_allclose(_xyz(deck, [M.nid(12, 0, 1), M.nid(9, 1, 0)]), expected,
                               atol=1e-9)
    # a point 5 along +X from the pivot goes to +Z (rotation about -Y)
    assert _xyz(deck, [M.nid(12, 0, 1)])[0, 2] == pytest.approx(1.0 + 5.0 * np.sin(np.deg2rad(40)))
    np.testing.assert_array_equal(_xyz(deck, soft), before)
    np.testing.assert_allclose(_xyz(deck, [M.nid(3, 0, 1)]), femur_before, atol=1e-12)
    assert bp.nodes_moved == sum(bp.bone_nodes.values()) == 116
    assert bp.angles[2].dofs == {"hinge": 40.0} and bp.angles[2].source == "pose"
    assert bp.angles[3].source == "follower" or not bp.followers
    Rt, t = bone_transform(bp, "Tibia cortical")
    np.testing.assert_allclose(Rt, R, atol=1e-12)
    np.testing.assert_allclose(Rt @ PIVOT + t, PIVOT, atol=1e-12)
    Rf, tf = bone_transform(bp, "Femur cortical")
    np.testing.assert_allclose(Rf, np.eye(3), atol=1e-12)
    with pytest.raises(KeyError, match="Nope"):
        bone_transform(bp, "Nope")


def test_zero_pose_moves_nothing(tree_file) -> None:
    deck = _deck(tree_file)
    ids = [M.nid(12, 0, 1), M.nid(15, 0, 5)]
    before = _xyz(deck, ids)
    bp = pose_bones(deck, discover(deck, _spec()), _spec())
    np.testing.assert_allclose(_xyz(deck, ids), before, atol=1e-12)
    assert not bp.warnings and not bp.followers


def test_patella_follower_keeps_the_tendon_length(tree_file) -> None:
    deck = _deck(tree_file)
    spec = _spec(pose={"Tibia": 40},
                 followers=[{"assembly": "Patella", "keep_length": "Patellar tendon"}])
    an = discover(deck, spec)
    att = {a.bone: a.nodes for a in an.attachments if a.part == 13}
    before = [_xyz(deck, att[b]).mean(axis=0) for b in ("Patella", "Tibia cortical")]
    ref = np.linalg.norm(before[0] - before[1])

    bp = pose_bones(deck, an, spec)

    after = [_xyz(deck, att[b]).mean(axis=0) for b in ("Patella", "Tibia cortical")]
    assert np.linalg.norm(after[0] - after[1]) == pytest.approx(ref, rel=1e-6)
    (res,) = bp.followers
    assert res.converged and res.part == 13 and res.assembly == 3
    assert res.achieved_length == pytest.approx(res.reference_length, rel=1e-6)
    assert 0.0 < res.angle < 40.0
    assert bp.angles[3].source == "follower" and bp.angles[3].dofs["hinge"] == res.angle
    # the distance is kept, the orientation is not: in the synthetic knee the short
    # tendon's chord turns by ~90 degrees against both bones, and that is warned
    assert min(res.turn) > 30.0 and bp.to_dict()["followers"][0]["turn"] == list(res.turn)
    (w,) = bp.warnings
    assert w.what == "follower 'Patella'" and "turns" in w.why and "orientation" in w.why
    assert "turns" in bp.summary()


def test_follower_at_rest_does_not_turn(tree_file) -> None:
    deck = _deck(tree_file)
    spec = _spec(pose={"Tibia": 0},
                 followers=[{"assembly": "Patella", "keep_length": "Patellar tendon"}])
    bp = pose_bones(deck, discover(deck, spec), spec)
    (res,) = bp.followers
    assert res.angle == pytest.approx(0.0, abs=1e-9)
    assert max(res.turn) < 1e-6 and not bp.warnings


def test_follower_by_part_id_and_label_and_errors(tree_file) -> None:
    deck = _deck(tree_file)
    an = discover(deck, _spec())
    ok = pose_bones(deck, an, _spec(pose={"Tibia": 20},
                                    followers=[{"assembly": 3, "keep_length": 13}]))
    assert ok.followers[0].part == 13

    def fails(match, **kw):
        d = _deck(tree_file)
        with pytest.raises(ValueError, match=match):
            pose_bones(d, discover(d, _spec()), _spec(**kw))

    fails("not a tendon or ligament",
          followers=[{"assembly": "Patella", "keep_length": 10}])
    fails("no tendon or ligament titled",
          followers=[{"assembly": "Patella", "keep_length": "Nothing"}])
    fails("needs exactly two", followers=[{"assembly": "Patella", "keep_length": 12}])
    fails("no free angle",
          followers=[{"assembly": "Femur", "keep_length": 13}])      # root: no free angle
    fails("both in \\[pose\\]", pose={"Patella": 5},
          followers=[{"assembly": "Patella", "keep_length": 13}])


def test_follower_without_a_root_takes_the_closest_angle_and_warns(tree_file) -> None:
    deck = _deck(tree_file)
    an = discover(deck, _spec())
    # a patella that may only turn within [0, 1] degree cannot keep the tendon length
    import HBMToolbox.Tools.positioning.bones as bones
    orig = bones.Kinematics

    class Tight(orig):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.joints[3].limits[0] = (0.0, 1.0)

    bones.Kinematics = Tight
    try:
        bp = pose_bones(deck, an, _spec(pose={"Tibia": 40}, followers=[
            {"assembly": "Patella", "keep_length": 13}]))
    finally:
        bones.Kinematics = orig
    (res,) = bp.followers
    assert not res.converged and res.angle == pytest.approx(1.0, abs=1e-6)
    assert res.error != 0.0
    assert any("no angle" in w.why for w in bp.warnings)


# -- warnings, flesh, dummy -----------------------------------------------------------------

def test_a_bone_no_assembly_owns_is_reported_and_not_moved(tmp_path) -> None:
    from tests.test_positioning_tree import _assembly
    text = ("*DUMMY_START\n         1Leg\n*H_POINT\n" + f"{0.0:10.1f}" * 3 + "\n"
            + _assembly(1, "Femur", parts=(1, 2), children=((2, 0, 95001, -2, 95002),))
            + _assembly(2, "Tibia", parts=(3, 4)) + "*DUMMY_END\n")
    f = tmp_path / "no_patella.key"
    f.write_text(text)
    deck = DynaParser.read_string(M.build_model(patella=True))
    attach_tree(deck, f)
    ids = [M.nid(14, 0, 5)]
    before = _xyz(deck, ids)
    bp = pose_bones(deck, discover(deck, _spec()), _spec(pose={"Tibia": 30}))
    np.testing.assert_array_equal(_xyz(deck, ids), before)
    assert bp.bone_owner["Patella"] == 0
    assert any("Patella" in w.what and "no assembly owns" in w.why for w in bp.warnings)
    assert bone_transform(bp, "Patella")[1].tolist() == [0.0, 0.0, 0.0]


def test_flesh_nodes_are_counted_per_assembly(tmp_path) -> None:
    from tests.test_positioning_tree import _assembly
    text = ("*DUMMY_START\n         1Leg\n*H_POINT\n" + f"{0.0:10.1f}" * 3 + "\n"
            + _assembly(1, "Femur", parts=(1, 2, 12), children=((2, 0, 95001, -2, 95002),))
            + _assembly(2, "Tibia", parts=(3, 4)) + "*DUMMY_END\n")
    f = tmp_path / "flesh.key"
    f.write_text(text)
    deck = DynaParser.read_string(M.build_model(patella=True))
    attach_tree(deck, f)
    ids = [M.nid(4, 0, 4)]                       # a quadriceps tendon node: not a bone's
    before = _xyz(deck, ids)
    bp = pose_bones(deck, discover(deck, _spec()), _spec())
    assert bp.flesh_nodes[1] > 0 and bp.flesh_nodes[2] == 0
    np.testing.assert_array_equal(_xyz(deck, ids), before)


def test_dummy_selection(tree_file) -> None:
    deck = _deck(tree_file)
    an = discover(deck, _spec())
    bp = pose_bones(deck, an, _spec(tree={"dummy": 1}))
    assert bp.nodes_moved == 116
    deck = _deck(tree_file)
    with pytest.raises(ValueError, match="no \\*DUMMY_START with label 7"):
        pose_bones(deck, an, _spec(), dummy=7)
    with pytest.raises(ValueError, match="no dummy of that title"):
        pose_bones(deck, an, _spec(), dummy="Nobody")
    assert pose_bones(deck, an, _spec(), dummy="leg").nodes_moved == 116


def test_deck_without_a_tree_is_refused(tree_file) -> None:
    deck = _deck(tree_file, tree=False)
    with pytest.raises(ValueError, match="no PRIMER tree"):
        pose_bones(deck, discover(deck, _spec()), _spec())


def test_summary_and_json_round_trip(tree_file) -> None:
    deck = _deck(tree_file)
    spec = _spec(pose={"Tibia": 40},
                 followers=[{"assembly": "Patella", "keep_length": "Patellar tendon"}])
    bp = pose_bones(deck, discover(deck, spec), spec)
    d = bp.to_dict()
    assert json.loads(json.dumps(d)) == d
    assert d["followers"][0]["part"] == 13 and d["nodes_moved"] == 116
    text = bp.summary()
    assert "Tibia: hinge 40" in text and "Patella follows 13 Patellar tendon" in text
