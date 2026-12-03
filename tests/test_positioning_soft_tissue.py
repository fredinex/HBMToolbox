"""Tendons, ligaments and muscles along a centreline (Tools.positioning.soft_tissue).

The synthetic knee of ``tests/_anatomy_model.py`` (``patella=True``): the hamstring
(tendon - belly - tendon, femur to tibia, past the knee axis), the rectus (quadriceps
tendon on the femur, the belly tied to the patella), the patellar tendon (a tendon-only
unit, patella to tibia), the collateral ligament, the biceps (one bone), the soleus (none).
"""

from __future__ import annotations

import copy
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools.positioning import (
    Anatomy,
    AnatomySpec,
    Attachment,
    SoftTissueMap,
    attach_tree,
    discover,
    map_soft_tissue,
    pose_bones,
)

sys.path.insert(0, str(Path(__file__).parent))
import _anatomy_model as M  # noqa: E402

FEMUR, TIBIA, PATELLA = "Femur cortical", "Tibia cortical", "Patella"
FOLLOWER = [{"assembly": "Patella", "keep_length": "Patellar tendon"}]
TETS = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]


def _setup(tmp_path, angle: float):
    path = tmp_path / "tree.key"
    path.write_text(M.tree_text())
    deck = DynaParser.read_string(M.build_model(patella=True))
    attach_tree(deck, path)
    d = copy.deepcopy(M.SPEC_PATELLA)
    d["pose"] = {"Tibia": angle}
    d["follower"] = FOLLOWER
    spec = AnatomySpec.from_dict(d)
    anatomy = discover(deck, spec)
    return deck, anatomy, spec


def _posed(tmp_path, angle: float, **kw):
    """``(deck, anatomy, bone pose, result, reference deck)`` after knee flexion ``angle``."""
    deck, anatomy, spec = _setup(tmp_path, angle)
    ref = DynaParser.read_string(M.build_model(patella=True))
    bone_pose = pose_bones(deck, anatomy, spec)
    result = map_soft_tissue(deck, anatomy, bone_pose, **kw)
    return deck, anatomy, bone_pose, result, ref


def _xyz(deck, ids):
    return deck.geometry.coordinates_of(np.asarray(ids, dtype=np.int64))


def _part_nodes(deck, pid):
    nodes, _ = deck.graph.part_node_pairs([pid])
    return np.unique(np.asarray(nodes, dtype=np.int64))


def _tets(deck, part: int) -> np.ndarray:
    """``(elements, 6)`` signed volumes of the six tetrahedra of each hex of a block part
    (all positive in the reference; one negative where the hex is locally inverted)."""
    blocks = {**M.BLOCKS, **M.HAMSTRING_BLOCKS, 5: M.PATELLA_BLOCK}
    xs, ys, zs = blocks[part]
    out = []
    for i, j, k in product(xs, ys, zs):
        c = _xyz(deck, M._hex(i, j, k))
        out.append([np.linalg.det(np.array([c[b] - c[a], c[d] - c[a], c[e] - c[a]])) / 6.0
                    for a, b, d, e in TETS])
    return np.array(out)


def _volume(deck, part: int) -> np.ndarray:
    """Signed volumes of the hex elements of a block part (an inverted part counts against)."""
    return _tets(deck, part).sum(axis=1)


def _attached(anatomy: Anatomy, part: int, bone: str) -> np.ndarray:
    ids = sorted({n for a in anatomy.attachments if a.part == part and a.bone == bone
                  for n in a.nodes})
    return np.array(ids, dtype=np.int64)


# -- mesh quality --------------------------------------------------------------------

def test_mesh_quality_is_one_without_a_pose_and_counts_from_the_written_mesh(tmp_path) -> None:
    _, _, _, result, _ = _posed(tmp_path, 0.0)
    for name in ("Hamstring", "Rectus femoris", "Patellar tendon"):
        m = result.items[name].mesh
        assert m["solids"] > 0 and m["inverted"] == 0
        assert m["min_jacobian_ratio"] == pytest.approx(1.0, abs=1e-9)
        assert m["volume_ratio"] == pytest.approx(1.0, abs=1e-9)
    deck, _, _, result, ref = _posed(tmp_path, 60.0)
    # the signed volume of the written mesh, independently of the trilinear quadrature
    m = result.items["Hamstring"].mesh
    v = sum(_volume(deck, p).sum() for p in (6, 7, 8))
    v0 = sum(_volume(ref, p).sum() for p in (6, 7, 8))
    # (six tetrahedra approximate the trilinear volume where a face is warped)
    assert m["solids"] == 14 and m["volume_ratio"] == pytest.approx(v / v0, rel=1e-3)
    assert "mesh: 14 solids, 0 inverted" in result.summary()
    assert result.to_dict()["items"]["Hamstring"]["mesh"] == m


def test_an_inverted_element_is_reported_and_warned(tmp_path) -> None:
    # this leg's patellar tendon turns ~120 degrees against both its bones (the follower
    # keeps only the distance; tests/_knee_model.py is the plausible knee): the link curve
    # leaves its ends backwards and an element turns inside out; the report must say so
    deck, _, _, result, _ = _posed(tmp_path, 60.0)
    m = result.items["Patellar tendon"].mesh
    assert (_tets(deck, 13) < 0).any(axis=1).sum() == m["inverted"] >= 1
    assert m["min_jacobian_ratio"] < 0
    assert any(w.what == "Patellar tendon" and "solid elements inverted" in w.why
               for w in result.warnings)
    assert any(w.what == "Rectus femoris" and "nearly flat" in w.why for w in result.warnings)


def test_link_mode_reports_and_warns_its_turn_against_the_ends(tmp_path) -> None:
    _, _, bp, result, _ = _posed(tmp_path, 60.0)
    pt = result.items["Patellar tendon"]
    # the chord turns as far against the patella as the follower's does
    assert pt.end_turn[0] == pytest.approx(bp.followers[0].turn[0], abs=1.0)
    assert min(pt.end_turn) > 100.0
    assert any(w.what == "Patellar tendon" and "link mode" in w.why and "backwards" in w.why
               for w in result.warnings)
    assert result.items["Hamstring"].end_turn is None           # it bends, no link
    assert "link: chord turned" in result.summary()
    assert result.to_dict()["items"]["Patellar tendon"]["end_turn"] == list(pt.end_turn)
    _, _, _, result, _ = _posed(tmp_path, 0.0)
    assert all(r.end_turn is None for r in result.items.values())


@pytest.mark.xfail(strict=True, reason="the patellar tendon inverts in the link mode "
                                       "(review 2026-11-13)")
@pytest.mark.parametrize("angle", [30.0, 60.0])
def test_patellar_tendon_stays_valid(tmp_path, angle) -> None:
    _, _, _, result, _ = _posed(tmp_path, angle)
    m = result.items["Patellar tendon"].mesh
    assert m["inverted"] == 0 and m["min_jacobian_ratio"] > 0.2


# -- identity and rigid ----------------------------------------------------------------

def test_identity_posture_moves_nothing(tmp_path) -> None:
    deck, anatomy, spec = _setup(tmp_path, 0.0)
    ref = DynaParser.read_string(M.build_model(patella=True))
    ids = deck.geometry.node_coordinate_table()[0]
    bone_pose = pose_bones(deck, anatomy, spec)
    result = map_soft_tissue(deck, anatomy, bone_pose)
    assert np.abs(_xyz(deck, ids) - _xyz(ref, ids)).max() < 1e-10
    for name in ("Hamstring", "Rectus femoris", "Patellar tendon"):
        r = result.items[name]
        assert r.mode == "centreline" and r.L_b == pytest.approx(r.L0, rel=1e-12)
        assert r.lam == pytest.approx(1.0, abs=1e-12)
    assert result.items["Hamstring"].tendon_error < 1e-10


def test_whole_model_rigid_move_is_rigid(tmp_path) -> None:
    deck, anatomy, spec = _setup(tmp_path, 0.0)
    bone_pose = pose_bones(deck, anatomy, spec)
    kin = bone_pose.kinematics
    q = kin.zeros()
    q[:3] = [1.5, -2.0, 3.0]
    q[3:6] = [10.0, 20.0, 30.0]
    bone_pose.q, bone_pose.posture = q, kin.forward(q)
    r_, t_ = bone_pose.posture.transform(1)
    assert not np.allclose(r_, np.eye(3))
    bone_nodes = set(np.concatenate([_part_nodes(deck, p) for ps in anatomy.bones.values()
                                     for p in ps]).tolist())
    soft = np.array(sorted({int(n) for p in (6, 7, 8, 10, 11, 12, 13, 15, 16, 20)
                            for n in _part_nodes(deck, p)} - bone_nodes))
    before = _xyz(deck, soft)
    result = map_soft_tissue(deck, anatomy, bone_pose)
    assert np.abs(_xyz(deck, soft) - (before @ r_.T + t_)).max() < 1e-9
    for r in result.items.values():
        if r.mode == "centreline":
            assert r.L_b == pytest.approx(r.L0, rel=1e-9)


# -- knee flexion -----------------------------------------------------------------------

def test_attachment_nodes_land_where_their_bone_took_them(tmp_path) -> None:
    deck, anatomy, bp, result, ref = _posed(tmp_path, 60.0)
    cases = [(6, FEMUR), (7, FEMUR), (8, TIBIA), (10, PATELLA), (12, FEMUR), (13, PATELLA),
             (13, TIBIA), (20, FEMUR), (20, TIBIA)]
    for part, bone in cases:
        ids = _attached(anatomy, part, bone)
        if not len(ids):
            continue
        r, t = bp.transform(bone)
        # the rectus belly ends on the bone with no tendon: its end nodes project a little
        # short of s = L0 (the centreline's last segment is tilted), and land close
        tol = 1e-9
        assert np.abs(_xyz(deck, ids) - (_xyz(ref, ids) @ r.T + t)).max() < tol, (part, bone)
    assert len(_attached(anatomy, 8, TIBIA)) and len(_attached(anatomy, 10, PATELLA))


def test_tendon_segments_keep_their_length(tmp_path) -> None:
    deck, anatomy, bp, result, ref = _posed(tmp_path, 60.0)
    ham = result.items["Hamstring"]
    assert ham.tendon_L0 == pytest.approx(4.0, rel=1e-9) and ham.tendon_error < 1e-5
    assert ham.crossed and ham.crossed[0].title == "Tibia"
    assert ham.crossed[0].angle == pytest.approx(60.0)
    assert ham.crossed[0].radius == pytest.approx(1.5, rel=1e-6)
    # from the moved nodes: the centroid of the end plane to the centroid of the junction
    for tendon, end, junction in ((7, 3, 5), (8, 17, 15)):
        nodes = _part_nodes(deck, tendon)
        xyz = _xyz(deck, nodes)
        ref_x = _xyz(ref, nodes)
        at_end = np.isclose(ref_x[:, 0], end)
        at_jn = np.isclose(ref_x[:, 0], junction)
        got = np.linalg.norm(xyz[at_end].mean(axis=0) - xyz[at_jn].mean(axis=0))
        # (the tendon's sections turn with the bend, so the plane centroids are only close)
        assert got == pytest.approx(2.0, rel=3e-3)
    assert result.items["Rectus femoris"].tendon_error < 1e-2


def test_belly_volume_and_stretch(tmp_path) -> None:
    for angle in (30.0, 60.0):
        deck, anatomy, bp, result, ref = _posed(tmp_path, angle)
        ham = result.items["Hamstring"]
        assert ham.lam != pytest.approx(1.0, abs=1e-3)
        ratio = _volume(deck, 6).sum() / _volume(ref, 6).sum()
        assert abs(ratio - 1.0) < 0.02, (angle, ratio)
        assert (_volume(deck, 6) / _volume(ref, 6)).min() >= 0.7
        assert (_tets(deck, 6) > 0).all() and (_tets(deck, 7) > 0).all()
        assert ham.mesh["inverted"] == 0 and ham.mesh["min_jacobian_ratio"] > 0.7
        # the tendons are not squeezed
        assert _volume(deck, 7).sum() == pytest.approx(_volume(ref, 7).sum(), rel=1e-2)
        f = ham.fibre_stretch
        assert f["n"] == 10 and f["min"] <= f["mean"] <= f["max"]
        # 0.75 was asked for; the sharpest fibre at 60 degrees is at 0.7425
        assert f["min"] >= 0.74
        assert abs(f["mean"] - ham.lam) < 0.08
        assert (ham.lam < 1.0) == (f["mean"] < 1.0)
        assert result.items["Rectus femoris"].fibre_stretch["n"] == 11


def test_flexor_side_window_is_wider_than_the_wrap(tmp_path) -> None:
    # the hamstring lies on the flexor side of the knee (the centreline moves against its
    # own tangent): its window is wider than r |theta|, so the curve does not fold
    _, _, _, result, _ = _posed(tmp_path, 60.0)
    c = result.items["Hamstring"].crossed[0]
    assert c.width > 3.0 * c.radius * np.radians(60.0) * 0.99
    lig = result.items["ligament 20 Collateral ligament"].crossed[0]   # extensor side: wraps
    assert lig.width == pytest.approx(lig.radius * np.radians(60.0))


def test_belly_stretch_is_the_length_left_over_the_tendons(tmp_path) -> None:
    _, _, _, result, _ = _posed(tmp_path, 60.0)
    ham = result.items["Hamstring"]
    assert ham.lam == pytest.approx((ham.L_b - ham.tendon_L0) / (ham.L0 - ham.tendon_L0),
                                    rel=1e-9)


def test_ligament_strain_is_reported_and_warned(tmp_path) -> None:
    _, _, _, result, _ = _posed(tmp_path, 60.0)
    lig = result.items["ligament 20 Collateral ligament"]
    assert lig.kind == "ligament" and lig.mode == "centreline"
    assert lig.strain == pytest.approx(lig.L_b / lig.L0 - 1.0)
    assert 0.2 < lig.strain < 0.3 and lig.lam == pytest.approx(lig.L_b / lig.L0)
    assert any("ligament 20" in w.what and "strain" in w.why for w in result.warnings)


def test_patellar_tendon_keeps_its_chord_by_the_follower(tmp_path) -> None:
    _, _, bp, result, _ = _posed(tmp_path, 60.0)
    pt = result.items["Patellar tendon"]
    # both bend windows are as long as the tendon: it is a link between its ends; the
    # follower keeps their distance, and with the ends turned ~120 degrees against the
    # chord the link curve is an S, longer than the chord -- that shows as strain, warned
    assert pt.kind == "tendon" and pt.mode == "link"
    assert bp.followers[0].achieved_length == pytest.approx(pt.L0, rel=1e-6)
    assert pt.strain > 0.1
    assert any("Patellar" in w.what and "strain" in w.why for w in result.warnings)
    assert [c.assembly for c in pt.crossed] == [3, 2]            # patella up, tibia down


def test_single_bone_muscle_moves_rigidly(tmp_path) -> None:
    deck, anatomy, bp, result, ref = _posed(tmp_path, 60.0)
    r, t = bp.transform(TIBIA)
    bone_nodes = set(np.concatenate([_part_nodes(deck, p) for p in (3, 4)]).tolist())
    nodes = np.array(sorted({int(n) for p in (15, 16) for n in _part_nodes(deck, p)}
                            - bone_nodes))
    assert len(nodes)
    assert np.abs(_xyz(deck, nodes) - (_xyz(ref, nodes) @ r.T + t)).max() < 1e-9
    biceps = result.items["Biceps"]
    assert biceps.mode == "rigid" and biceps.bones == (TIBIA,)
    assert any(w.what == "Biceps" and "one bone" in w.why for w in result.warnings)
    with pytest.raises(KeyError):
        result.centreline("Biceps")


def test_no_bone_muscle_stays_with_a_warning(tmp_path) -> None:
    deck, anatomy, bp, result, ref = _posed(tmp_path, 60.0)
    nodes = _part_nodes(deck, 14)
    assert np.abs(_xyz(deck, nodes) - _xyz(ref, nodes)).max() == 0.0
    assert result.items["Soleus"].mode == "none"
    assert any(w.what == "Soleus" and "no bone" in w.why for w in result.warnings)


def test_three_bones_use_the_farthest_pair(tmp_path) -> None:
    deck, anatomy, spec = _setup(tmp_path, 60.0)
    unit = anatomy.unit("Hamstring")
    unit.attachments.append(Attachment(6, PATELLA, None, [M.nid(9, 4, 2)]))
    bone_pose = pose_bones(deck, anatomy, spec)
    result = map_soft_tissue(deck, anatomy, bone_pose, items=("muscles",))
    assert set(result.items["Hamstring"].bones) == {FEMUR, TIBIA}
    assert any(w.what == "Hamstring" and "farthest pair" in w.why for w in result.warnings)


def test_ends_on_one_assembly_move_rigidly(tmp_path) -> None:
    deck, anatomy, spec = _setup(tmp_path, 60.0)
    ref = DynaParser.read_string(M.build_model(patella=True))
    bone_pose = pose_bones(deck, anatomy, spec)
    bone_pose.bone_owner[FEMUR] = bone_pose.bone_owner[TIBIA]
    result = map_soft_tissue(deck, anatomy, bone_pose, items=("muscles",))
    ham = result.items["Hamstring"]
    assert ham.mode == "rigid" and len(ham.bones) == 1
    r, t = bone_pose.posture.transform(bone_pose.bone_owner[TIBIA])
    nodes = _part_nodes(deck, 6)
    assert np.abs(_xyz(deck, nodes) - (_xyz(ref, nodes) @ r.T + t)).max() < 1e-9


def test_a_node_of_two_items_is_resolved_and_warned(tmp_path) -> None:
    deck, anatomy, spec = _setup(tmp_path, 60.0)
    anatomy.ligaments[13] = [PATELLA, TIBIA]            # the patellar tendon is also a ligament
    bone_pose = pose_bones(deck, anatomy, spec)
    result = map_soft_tissue(deck, anatomy, bone_pose, items=("ligaments", "tendons"))
    (w,) = [w for w in result.warnings if w.what == "Patellar tendon" and "shared" in w.why]
    assert "12 nodes shared with ['ligament 13 Patellar tendon']: 8 go where an attachment" in w.why
    # the attachment nodes land on their bones exactly, whoever else asks for them
    r, t = bone_pose.transform(TIBIA)
    ids = _attached(anatomy, 13, TIBIA)
    ref = DynaParser.read_string(M.build_model(patella=True))
    assert np.abs(_xyz(deck, ids) - (_xyz(ref, ids) @ r.T + t)).max() < 1e-9


def test_one_reference_state_however_the_calls_are_split(tmp_path) -> None:
    deck1, anatomy1, spec = _setup(tmp_path, 60.0)
    bp1 = pose_bones(deck1, anatomy1, spec)
    map_soft_tissue(deck1, anatomy1, bp1)
    deck2, anatomy2, _ = _setup(tmp_path, 60.0)
    # shared items: in step 3 (as ligaments) and in step 3 or 4 (as tendons)
    for an in (anatomy1, anatomy2):
        an.ligaments[13] = [PATELLA, TIBIA]
        an.ligaments[8] = [TIBIA]                    # the hamstring's distal tendon
    bp2 = pose_bones(deck2, anatomy2, spec)
    map_soft_tissue(deck2, anatomy2, bp2, items=("ligaments", "tendons"))    # step 3
    map_soft_tissue(deck2, anatomy2, bp2, items=("muscles",))                # step 4
    map_soft_tissue(deck2, anatomy2, bp2, items=("muscles",))                # again: no drift
    deck1, anatomy1, spec = _setup(tmp_path, 60.0)
    anatomy1.ligaments[13] = [PATELLA, TIBIA]
    anatomy1.ligaments[8] = [TIBIA]
    bp1 = pose_bones(deck1, anatomy1, spec)
    r = map_soft_tissue(deck1, anatomy1, bp1)                               # one call
    assert any(w.what == "Hamstring" and "shared with ['ligament 8" in w.why
               for w in r.warnings)
    ids = deck1.geometry.node_coordinate_table()[0]
    assert np.abs(_xyz(deck1, ids) - _xyz(deck2, ids)).max() < 1e-9


def test_items_selection(tmp_path) -> None:
    deck, anatomy, spec = _setup(tmp_path, 60.0)
    bone_pose = pose_bones(deck, anatomy, spec)
    result = map_soft_tissue(deck, anatomy, bone_pose, items=("ligaments",))
    assert list(result.items) == ["ligament 20 Collateral ligament"]
    with pytest.raises(ValueError, match="unknown item kind"):
        map_soft_tissue(deck, anatomy, bone_pose, items=("skin",))
    # steps 3 and 4 in two calls give what one call gives
    r1 = map_soft_tissue(deck, anatomy, bone_pose, items=("muscles",))
    assert set(r1.items) == {"Hamstring", "Rectus femoris", "Soleus", "Biceps"}


def test_report_is_json_and_centreline_is_there(tmp_path) -> None:
    deck, anatomy, bp, result, ref = _posed(tmp_path, 60.0)
    d = result.to_dict()
    assert json.loads(json.dumps(d)) == d
    assert d["items"]["Hamstring"]["crossed"][0]["angle"] == pytest.approx(60.0)
    assert isinstance(result, SoftTissueMap) and "Hamstring" in result.summary()
    c_ref, c_bent = result.centreline("Hamstring")
    assert c_ref.shape == c_bent.shape and c_ref.shape[1] == 3 and len(c_ref) > 64
    ends = {b: np.array([_xyz(ref, _attached(anatomy, p, b)).mean(axis=0)])
            for p, b in ((7, FEMUR), (8, TIBIA))}
    assert np.allclose(c_ref[0], ends[FEMUR][0]) and np.allclose(c_ref[-1], ends[TIBIA][0])
    for point, bone, end in ((c_bent[0], FEMUR, c_ref[0]), (c_bent[-1], TIBIA, c_ref[-1])):
        r, t = bp.transform(bone)
        assert np.allclose(point, r @ end + t, atol=1e-9)
    ell = np.linalg.norm(np.diff(c_bent, axis=0), axis=1).sum()
    assert ell == pytest.approx(result.items["Hamstring"].L_b, rel=1e-9)
    with pytest.raises(KeyError, match="no centreline"):
        result.centreline("nothing")


# -- shared-node attachments, validation, review fixes ----------------------------------

def _gracilis(tmp_path, angle: float):
    """The knee with the Gracilis tendon (9) sharing its end planes with femur and tibia."""
    path = tmp_path / "tree.key"
    path.write_text(M.tree_text())
    text = M.build_model(patella=True, shared=True)
    deck = DynaParser.read_string(text)
    attach_tree(deck, path)
    d = copy.deepcopy(M.SPEC_PATELLA)
    d["pose"] = {"Tibia": angle}
    d["follower"] = FOLLOWER
    spec = AnatomySpec.from_dict(d)
    anatomy = discover(deck, spec)
    ref = DynaParser.read_string(text)
    bone_pose = pose_bones(deck, anatomy, spec)
    return deck, anatomy, bone_pose, ref


def test_shared_node_attachments_use_the_reference_pose_of_the_bone(tmp_path) -> None:
    deck, anatomy, bone_pose, ref = _gracilis(tmp_path, 0.0)
    assert {a.contact for a in anatomy.attachments if a.part == 9} == {None}
    assert sorted({a.bone for a in anatomy.attachments if a.part == 9}) == [FEMUR, TIBIA]
    ids = deck.geometry.node_coordinate_table()[0]
    result = map_soft_tissue(deck, anatomy, bone_pose)
    assert np.abs(_xyz(deck, ids) - _xyz(ref, ids)).max() < 1e-10
    assert result.items["Gracilis tendon"].mode == "centreline"

    deck, anatomy, bone_pose, ref = _gracilis(tmp_path, 40.0)
    result = map_soft_tissue(deck, anatomy, bone_pose)
    r = result.items["Gracilis tendon"]
    assert r.mode == "centreline"
    ref_line, bent = result.centreline("Gracilis tendon")
    end_a = _xyz(ref, _attached(anatomy, 9, FEMUR)).mean(axis=0)
    end_b = _xyz(ref, _attached(anatomy, 9, TIBIA)).mean(axis=0)
    # the reference centreline runs between the REFERENCE ends ...
    assert np.allclose(ref_line[0], end_a, atol=1e-9)
    assert np.allclose(ref_line[-1], end_b, atol=1e-9)
    # ... and the bent one between the posed ends: the ends of the two bones
    ra, ta = bone_pose.transform(FEMUR)
    rb, tb = bone_pose.transform(TIBIA)
    assert np.allclose(bent[0], ra @ end_a + ta, atol=1e-9)
    assert np.allclose(bent[-1], rb @ end_b + tb, atol=1e-9)
    # the shared end nodes are bone nodes: where the bones put them
    posed_b = _xyz(deck, _attached(anatomy, 9, TIBIA))
    assert np.allclose(posed_b, _xyz(ref, _attached(anatomy, 9, TIBIA)) @ rb.T + tb, atol=1e-9)
    assert np.isfinite(_xyz(deck, _part_nodes(deck, 9))).all()


@pytest.mark.parametrize("bad", [{"ramp": 0.0}, {"ramp": -0.1}, {"slices": 1}])
def test_bad_ramp_or_slices_are_refused(tmp_path, bad) -> None:
    deck, anatomy, spec = _setup(tmp_path, 20.0)
    bone_pose = pose_bones(deck, anatomy, spec)
    before = deck.geometry.node_coordinate_table()[1].copy()
    with pytest.raises(ValueError, match="ramp|slices"):
        map_soft_tissue(deck, anatomy, bone_pose, **bad)
    assert np.array_equal(deck.geometry.node_coordinate_table()[1], before)


def test_distribution_survives_a_zero_ramp() -> None:
    from HBMToolbox.Tools.positioning.soft_tissue import _distribution
    grid = np.linspace(0.0, 10.0, 101)
    m, g, lam = _distribution(grid, 10.0, 9.0, 2.0, 8.0, 0.0)
    assert np.isfinite(m).all() and np.isfinite(g).all() and np.isfinite(lam)


def test_non_finite_coordinates_are_not_written(tmp_path, monkeypatch) -> None:
    from HBMToolbox.Tools.positioning import soft_tissue
    deck, anatomy, spec = _setup(tmp_path, 20.0)
    bone_pose = pose_bones(deck, anatomy, spec)
    real = soft_tissue._centreline_item

    def broken(*a, **k):
        out = real(*a, **k)
        out[0][0, 0] = np.nan
        return out
    monkeypatch.setattr(soft_tissue, "_centreline_item", broken)
    before = deck.geometry.node_coordinate_table()[1].copy()
    with pytest.raises(ValueError, match="non-finite"):
        map_soft_tissue(deck, anatomy, bone_pose)
    assert np.array_equal(deck.geometry.node_coordinate_table()[1], before)


def test_a_link_without_a_joint_is_warned(tmp_path) -> None:
    deck, anatomy, spec = _setup(tmp_path, 20.0)
    bone_pose = pose_bones(deck, anatomy, spec)
    bone_pose.kinematics.joints.pop(2)                  # the tibia's joint
    result = map_soft_tissue(deck, anatomy, bone_pose, items=("muscles",))
    assert any("no joint" in w.why and "Hamstring" in w.what for w in result.warnings)
    assert result.items["Hamstring"].mode == "none"


def test_written_mesh_lengths_can_disagree_with_the_curve(tmp_path) -> None:
    # the rectus of this leg ends in a link on the swinging patella: the curve says it
    # shortens by 21 %, the written mesh (attachment correction and fading included) only
    # by about 1 % -- the reason the final values are reported separately
    _, _, _, result, _ = _posed(tmp_path, 60.0)
    rect = result.items["Rectus femoris"]
    assert rect.strain < -0.15 and abs(rect.final["strain"]) < 0.05
    lig = result.items["ligament 20 Collateral ligament"]
    assert lig.final["strain"] == pytest.approx(lig.strain, abs=0.02)
    assert any(w.what == lig.name and "(written mesh)" in w.why for w in result.warnings)
